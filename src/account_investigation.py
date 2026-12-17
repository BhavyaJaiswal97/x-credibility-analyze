"""Account fraud, rage-bait, disinformation & evidence-graph builder for Trust & Safety review."""

import concurrent.futures
import hashlib
import json
import math
import re
import urllib.parse
from datetime import datetime, timezone

import numpy as np
from sentence_transformers import util

from src.dl_modules import _nli_batch
from src.engagement_farmer import profile_account_engagement_farming
from src.retrieve import (
    clean_social_framing,
    fetch_article_text,
    gather_and_dissect_evidence,
    get_embedder,
)

FRAUD_HYPS = [
    ("crypto_scam", "This post promotes a cryptocurrency giveaway, airdrop, memecoin launch, wallet drain link, or suspicious token investment."),
    ("investment_fraud", "This post promises guaranteed returns, insider stock tips, easy money, or directs people into a private WhatsApp or Telegram trading group."),
    ("phishing_impersonation", "This post impersonates an official brand, bank, regulator, celebrity, or support team, or asks users to verify their account or click an urgent security link."),
    ("giveaway_bait", "This post lures people with a fake cash, prize, or reward giveaway in exchange for liking, reposting, commenting, or clicking a link."),
    ("engagement_begging", "This post explicitly asks for likes, reposts, follow-for-follow, comments like YES or amen, or artificial engagement boosts."),
]

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)
MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{2,20})")
HASHTAG_RE = re.compile(r"(?<![A-Za-z0-9_])#([A-Za-z0-9_]{2,32})")
RAW_IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

CRYPTO_RE = re.compile(
    r"\b(crypto|memecoin|meme\s*coin|airdrop|token\s+launch|presale|pre-sale|"
    r"pump|solana|\$sol|\$btc|\$eth|wallet|seed\s*phrase|ca:|dexscreener|"
    r"usdt|binance|giveaway|claim\s+now|100x|1000x|rug\s*pull)\b",
    re.I,
)
FIN_FRAUD_RE = re.compile(
    r"\b(guaranteed\s+(?:returns?|profit)|assured\s+returns?|sure\s*shot|"
    r"double\s+your\s+(?:money|crypto|income)|insider\s+tips?|risk[- ]free\s+profit|"
    r"stock\s+tips?|whatsapp\s+group|telegram\s+group|vip\s+signals?|"
    r"recovery\s+agent|dm\s+(?:me|for)\s+(?:profit|signals?|tips?)|upi\s+id)\b",
    re.I,
)
PHISH_RE = re.compile(
    r"\b(verify\s+your\s+account|account\s+(?:will\s+be\s+)?suspended|"
    r"copyright\s+(?:violation|infringement)|official\s+support|helpdesk|"
    r"claim\s+(?:your\s+)?reward|dm\s+to\s+claim|kyc\s+update|urgent\s+action)\b",
    re.I,
)
BEG_RE = re.compile(
    r"\b(follow\s+back|f4f|follow\s+for\s+follow|like\s+and\s+(?:rt|retweet|repost)|"
    r"rt\s+to\s+win|comment\s+['\"]?(?:yes|done|me|amen)|drop\s+your\s+(?:wallet|handle)|"
    r"boost\s+this|ratio\s+this|1\s+like\s*=|repost\s+if\s+you\s+agree)\b",
    re.I,
)

FUNNEL_DOMAINS = {
    "t.me", "telegram.me", "telegram.dog", "chat.whatsapp.com", "wa.me",
    "discord.gg", "discord.com",
}
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "shorturl.at",
    "is.gd", "ow.ly", "goo.gl", "t.co", "linktr.ee", "buff.ly",
}
X_HOSTS = {"x.com", "twitter.com", "mobile.twitter.com", "fxtwitter.com", "vxtwitter.com"}

POLICY_CATALOG = {
    "CRYPTO_FINANCIAL_SCAM": {
        "policy": "Financial Scams, Crypto Auto-Lock & Impersonation",
        "severity": "CRITICAL",
        "ref": "X 2026 crypto/memecoin auto-lock safeguards; SEBI closed-group impersonation warnings",
    },
    "IMPERSONATION_PHISHING": {
        "policy": "Deceptive Identities, Phishing & Impersonation",
        "severity": "CRITICAL",
        "ref": "X Platform Authenticity / Impersonation; India IT Amendment Rules 2026 (G.S.R. 120(E))",
    },
    "FALSE_DISINFO": {
        "policy": "Repeated Fact-Checked Misinformation",
        "severity": "HIGH",
        "ref": "Multi-source contradiction / Community Notes & Trust & Safety review",
    },
    "ENGAGEMENT_FARMING": {
        "policy": "Artificial Engagement Farming & Aggregator Bait",
        "severity": "MEDIUM",
        "ref": "X Original Content Rewards (replaced Revenue Sharing Sep 7, 2026)",
    },
    "RAGE_BAIT": {
        "policy": "Provocative Rage-Bait / Conflict Amplification",
        "severity": "MEDIUM",
        "ref": "X deamplification ('freedom of speech, not reach') & Creator Quality standards",
    },
    "SPAM_LINK_FUNNEL": {
        "policy": "Platform Manipulation & Spam (Link/Duplicate Abuse)",
        "severity": "HIGH",
        "ref": "X Platform Manipulation & Spam Policy (repeated links, off-platform funnels, duplicates)",
    },
    "MENTION_HASHTAG_SPAM": {
        "policy": "Unsolicited Mention / Trend-Hijacking Spam",
        "severity": "MEDIUM",
        "ref": "X Platform Manipulation & Spam Policy (community-mention spam & unrelated hashtags)",
    },
}


def _host_of(url):
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _score_factcheck_bundle(bundle):
    contra = bundle.get("contradicting") or []
    supp = bundle.get("supporting") or []
    fc_refuted = any(x.get("stance") == "FACT_CHECK_REFUTED" for x in contra)
    fc_verified = any(x.get("stance") == "FACT_CHECK_VERIFIED" for x in supp)
    if fc_refuted and not fc_verified:
        return 12.0, "FALSE_CLAIM"
    if fc_verified and not fc_refuted:
        return 92.0, "VERIFIED"
    cw = sum(float(x.get("tier_weight", 0.85)) * float(x.get("confidence", 0.5)) for x in contra)
    sw = sum(float(x.get("tier_weight", 0.85)) * float(x.get("confidence", 0.5)) for x in supp)
    if cw + sw == 0:
        return None, "UNVERIFIED"
    if contra and not supp:
        return round(max(8.0, (1.0 - max(float(x.get("confidence", 0.5)) for x in contra)) * 45.0), 1), "CONTRADICTED"
    if supp and not contra:
        return round(min(96.0, 62.0 + max(float(x.get("confidence", 0.5)) for x in supp) * 32.0), 1), "LIKELY_REAL"
    ratio = (sw / (cw + sw)) * 100.0
    if ratio >= 70:
        return round(ratio, 1), "LIKELY_REAL"
    if ratio <= 35:
        return round(ratio, 1), "CONTRADICTED"
    return round(ratio, 1), "DISPUTED"


def _profile_anomalies(handle, user_meta, posts):
    flags = []
    score = 0.0
    meta = user_meta or {}
    pm = meta.get("public_metrics") or {}
    followers = pm.get("followers_count")
    following = pm.get("following_count")
    bio = str(meta.get("bio") or "").strip()
    age_days = meta.get("account_age_days")

    if handle and re.search(r"\d{5,}$", handle):
        flags.append({"code": "ALPHANUMERIC_HANDLE", "severity": "LOW", "detail": f"Handle @{handle} ends with 5+ digits (common in throwaway/automated accounts, though also used by legitimate users)."})
        score += 12.0

    if followers is not None and following is not None:
        ratio = following / max(1, followers)
        if following >= 400 and ratio >= 4.0:
            flags.append({"code": "FOLLOW_CHURN_RATIO", "severity": "MEDIUM", "detail": f"High following/follower ratio ({following:,} following vs {followers:,} followers, {ratio:.1f}x) can indicate follow-churn spam."})
            score += 22.0
        elif followers == 0 and len(posts) >= 3:
            flags.append({"code": "ZERO_FOLLOWER_BLAST", "severity": "MEDIUM", "detail": "Zero followers with repeated broadcast posts."})
            score += 18.0

    has_crypto_or_fin = sum(1 for p in posts if CRYPTO_RE.search(p["text"]) or FIN_FRAUD_RE.search(p["text"]))
    has_funnel = sum(
        1 for p in posts
        if any(_host_of(u) in FUNNEL_DOMAINS for u in URL_RE.findall(p["text"]))
    )

    if age_days is not None and age_days < 30 and (has_crypto_or_fin > 0 or has_funnel > 0):
        flags.append({"code": "YOUNG_SCAM_RISK_ACCOUNT", "severity": "HIGH", "detail": f"Account is {age_days} days old and posts crypto/financial/funnel links."})
        score += 34.0

    if followers is not None and followers >= 10000 and 1 <= has_crypto_or_fin <= 2 and len(posts) >= 5:
        flags.append({"code": "SUDDEN_CRYPTO_PIVOT", "severity": "HIGH", "detail": "High-follower account abruptly posted isolated crypto/memecoin content (consistent with hijacked/compromised accounts under X's 2026 anti-scam checks)."})
        score += 35.0

    if bio and (CRYPTO_RE.search(bio) and FIN_FRAUD_RE.search(bio) or PHISH_RE.search(bio) or any(_host_of(u) in FUNNEL_DOMAINS for u in URL_RE.findall(bio))):
        flags.append({"code": "BIO_SCAM_FUNNEL", "severity": "HIGH", "detail": "Profile bio contains financial/phishing lures or off-platform funnel links."})
        score += 26.0

    return {
        "anomaly_score": round(min(100.0, score), 1),
        "flags": flags,
        "followers": followers,
        "following": following,
        "account_age_days": age_days,
        "bio": bio[:280],
    }


def _fetch_linked_article_safe(url):
    try:
        res = fetch_article_text(url)
        if res and res.get("ok"):
            return {
                "url": url,
                "title": (res.get("title") or "")[:180],
                "description": (res.get("description") or "")[:240],
                "ok": True,
            }
    except Exception:
        pass
    return {"url": url, "title": "", "description": "", "ok": False}


def _count_connected_components(node_ids, edges):
    adj = {n: set() for n in node_ids}
    for e in edges:
        u, v = e["source"], e["target"]
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    seen = set()
    comps = 0
    for n in node_ids:
        if n in seen:
            continue
        comps += 1
        stack = [n]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur] - seen)
    return comps


def _policy_dossier(handle, risk_score, node_triggers, evidence_items, graph_metrics):
    triggered = []
    for code, pids in node_triggers.items():
        if not pids:
            continue
        meta = POLICY_CATALOG.get(code)
        if not meta:
            continue
        triggered.append({
            "code": code,
            "policy": meta["policy"],
            "severity": meta["severity"],
            "reference": meta["ref"],
            "evidence_count": len(pids),
            "post_ids": sorted(set(pids)),
        })

    sev_rank = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}
    triggered.sort(key=lambda x: (sev_rank.get(x["severity"], 0), x["evidence_count"]), reverse=True)

    has_critical = any(t["severity"] == "CRITICAL" for t in triggered)
    has_disinfo = any(t["code"] == "FALSE_DISINFO" and t["evidence_count"] >= 2 for t in triggered)
    if risk_score >= 70.0 or (has_critical and risk_score >= 52.0):
        action = "ESCALATE_TRUST_SAFETY_SUSPENSION_REVIEW"
        summary = "Multiple high-severity fraud, manipulation, or repeated disinfo indicators warrant urgent human Trust & Safety review for temporary lock or suspension."
    elif risk_score >= 50.0 or has_disinfo:
        action = "DEMOTE_AND_MONETIZATION_REVIEW"
        summary = "Recurring rage-bait, spam, or contradicted claims support algorithmic deamplification review, Community Notes tagging, and Original Content Rewards eligibility review."
    elif risk_score >= 30.0:
        action = "WATCHLIST_AND_SOFT_LABEL"
        summary = "Moderate behavioral risk signals detected; monitor additional history and apply context labels only where individual posts violate policy."
    else:
        action = "NO_ACTION_LOW_RISK"
        summary = "Low density of fraud, spam, or rage-bait indicators across the sampled posts."

    canonical = json.dumps({
        "handle": handle,
        "risk_score": risk_score,
        "action": action,
        "triggered": triggered,
        "graph_metrics": graph_metrics,
        "evidence_count": len(evidence_items),
    }, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return {
        "dossier_id": f"TS-{digest[:12].upper()}",
        "sha256_digest": digest,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "recommended_action": action,
        "action_summary": summary,
        "triggered_policies": triggered,
        "human_review_note": (
            "Prepared for human Trust & Safety / moderator review. Automated risk graphs "
            "surface policy-relevant patterns and cannot unilaterally prove intent or trigger account bans."
        ),
    }


def investigate_account(
    username,
    posts,
    nli_pipe,
    news_api_key="",
    factcheck_api_key="",
    select_evidence_fn=None,
    user_meta=None,
    run_fact_check=True,
    fetch_articles=True,
    max_fact_check=5,
):
    handle = (username or "unknown_account").strip().lstrip("@")
    clean_posts = []
    for idx, p in enumerate(posts or []):
        raw_txt = (p.get("text") or "").strip()
        if not raw_txt:
            continue
        clean_posts.append({
            **p,
            "id": str(p.get("id") or (idx + 1)),
            "text": clean_social_framing(raw_txt)[:600],
            "raw_text": raw_txt,
        })
        if len(clean_posts) >= 20:
            break

    if not clean_posts:
        return {
            "username": handle,
            "ok": False,
            "error": "No posts provided for account investigation. Supply at least 1–2 recent posts (or configure X_BEARER_TOKEN).",
        }

    # 1. Extract URLs, domains, mentions, hashtags; optionally fetch external article titles/descriptions
    all_ext_urls = []
    post_meta = []
    domain_counts = {}
    mention_counts = {}
    hashtag_counts = {}
    funnel_domains_seen = set()

    for p in clean_posts:
        urls = URL_RE.findall(p.get("raw_text", ""))
        mentions = sorted({m.lower() for m in MENTION_RE.findall(p["text"])})
        hashtags = sorted({h.lower() for h in HASHTAG_RE.findall(p["text"])})
        domains = []
        for u in urls:
            host = _host_of(u)
            if not host:
                continue
            domains.append((u, host))
            domain_counts[host] = domain_counts.get(host, 0) + 1
            if host in FUNNEL_DOMAINS or RAW_IP_RE.match(host):
                funnel_domains_seen.add(host)
            if host not in X_HOSTS and host not in FUNNEL_DOMAINS and len(all_ext_urls) < 4:
                if u not in all_ext_urls:
                    all_ext_urls.append(u)
        for m in mentions:
            mention_counts[m] = mention_counts.get(m, 0) + 1
        for h in hashtags:
            hashtag_counts[h] = hashtag_counts.get(h, 0) + 1
        post_meta.append({
            "urls": urls,
            "domains": domains,
            "mentions": mentions,
            "hashtags": hashtags,
        })

    fetched_articles = {}
    if fetch_articles and all_ext_urls:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(all_ext_urls))) as ex:
            futs = {u: ex.submit(_fetch_linked_article_safe, u) for u in all_ext_urls}
            for u, fut in futs.items():
                try:
                    fetched_articles[u] = fut.result(timeout=8.0)
                except Exception:
                    continue

    # 2. Batched 3-class DeBERTa fraud/scam entailment over posts (+ linked article context)
    nli_fraud_rows = []
    if nli_pipe is not None:
        pairs = []
        for p, pm in zip(clean_posts, post_meta):
            ctx = p["text"]
            for u, _ in pm["domains"]:
                art = fetched_articles.get(u)
                if art and art.get("title"):
                    ctx += f" | Linked article: {art['title']} {art.get('description', '')}"
            ctx = ctx[:480]
            for _, hyp in FRAUD_HYPS:
                pairs.append((ctx, hyp))
        chunk = 15
        flat_probs = []
        for i in range(0, len(pairs), chunk):
            p3, _, _, ent_idx, _ = _nli_batch(nli_pipe, pairs[i:i + chunk])
            flat_probs.extend([float(r[ent_idx]) for r in p3])
        step = len(FRAUD_HYPS)
        for i in range(len(clean_posts)):
            row = {FRAUD_HYPS[j][0]: round(flat_probs[i * step + j], 3) for j in range(step)}
            nli_fraud_rows.append(row)
    else:
        nli_fraud_rows = [{k: 0.0 for k, _ in FRAUD_HYPS} for _ in clean_posts]

    # 3. Engagement-farming / rage-bait profiling via existing module
    ef_report = profile_account_engagement_farming(clean_posts, nli_pipe, user_meta=user_meta, post_verdicts=None)
    ef_map = {str(x["id"]): x for x in (ef_report.get("post_profiles") or [])}

    # 4. Near-duplicate post similarity graph via cached MiniLM embedder
    duplicate_edges = []
    sim_mat = None
    if len(clean_posts) >= 2:
        try:
            texts = [p["text"][:320] for p in clean_posts]
            embs = get_embedder().encode(texts, convert_to_tensor=True)
            sim_mat = util.cos_sim(embs, embs).cpu().numpy()
            for i in range(len(clean_posts)):
                for j in range(i + 1, len(clean_posts)):
                    sv = float(sim_mat[i, j])
                    if sv >= 0.72:
                        duplicate_edges.append((i, j, round(sv, 3)))
        except Exception:
            sim_mat = None

    # 5. Fact-check up to max_fact_check highest-risk or article-bearing posts
    fact_check_map = {}
    if run_fact_check and select_evidence_fn is not None:
        rank_candidates = []
        for idx, (p, pm, fr) in enumerate(zip(clean_posts, post_meta, nli_fraud_rows)):
            ep = ef_map.get(p["id"], {})
            has_art = any(fetched_articles.get(u, {}).get("ok") for u, _ in pm["domains"])
            priority = (
                max(fr["crypto_scam"], fr["investment_fraud"], fr["phishing_impersonation"]) * 1.3
                + float(ep.get("rage_score", 0.0))
                + (0.45 if has_art else 0.0)
                + (0.25 if len(p["text"].split()) >= 7 else 0.0)
            )
            rank_candidates.append((priority, idx))
        rank_candidates.sort(reverse=True)
        for _, idx in rank_candidates[:max_fact_check]:
            p = clean_posts[idx]
            pm = post_meta[idx]
            query_txt = p["text"]
            for u, _ in pm["domains"]:
                art = fetched_articles.get(u)
                if art and art.get("title"):
                    query_txt = f"{art['title']} {p['text']}"[:450]
                    break
            try:
                bundle = gather_and_dissect_evidence(
                    query_txt,
                    news_api_key,
                    factcheck_api_key,
                    select_evidence_fn,
                    max_fetch=2,
                )
                sc, vd = _score_factcheck_bundle(bundle)
                top_con = (bundle.get("contradicting") or [None])[0]
                top_sup = (bundle.get("supporting") or [None])[0]
                fact_check_map[p["id"]] = {
                    "score": sc,
                    "verdict": vd,
                    "contradicting_count": len(bundle.get("contradicting") or []),
                    "supporting_count": len(bundle.get("supporting") or []),
                    "top_contradiction": top_con,
                    "top_support": top_sup,
                }
            except Exception:
                fact_check_map[p["id"]] = {
                    "score": None,
                    "verdict": "UNVERIFIED",
                    "contradicting_count": 0,
                    "supporting_count": 0,
                    "top_contradiction": None,
                    "top_support": None,
                }

    # 6. Combine per-post risks & assign policy triggers
    node_triggers = {k: [] for k in POLICY_CATALOG.keys()}
    analyzed_posts = []
    fraud_scores = []
    repeated_links = sum(max(0, c - 1) for c in domain_counts.values() if c >= 2)
    mention_spam_posts = 0
    hashtag_spam_posts = 0

    for idx, (p, pm, fr) in enumerate(zip(clean_posts, post_meta, nli_fraud_rows)):
        pid = p["id"]
        txt = p["text"]
        ep = ef_map.get(pid, {})
        fc = fact_check_map.get(pid) or {"score": None, "verdict": "NOT_CHECKED", "contradicting_count": 0, "supporting_count": 0}
        linked_arts = [fetched_articles[u] for u, _ in pm["domains"] if u in fetched_articles]
        art_text = " ".join(f"{a.get('title', '')} {a.get('description', '')}" for a in linked_arts)
        full_txt = f"{txt} {art_text}"

        crypto_hit = bool(CRYPTO_RE.search(full_txt))
        fin_hit = bool(FIN_FRAUD_RE.search(full_txt))
        phish_hit = bool(PHISH_RE.search(full_txt))
        beg_hit = bool(BEG_RE.search(full_txt))
        has_funnel = any(d in FUNNEL_DOMAINS or RAW_IP_RE.match(d) for _, d in pm["domains"])
        has_short = any(d in SHORTENER_DOMAINS for _, d in pm["domains"])

        fraud_prob = max(
            fr["crypto_scam"] + (0.22 if crypto_hit else 0.0),
            fr["investment_fraud"] + (0.26 if fin_hit else 0.0),
            fr["phishing_impersonation"] + (0.26 if phish_hit else 0.0),
            fr["giveaway_bait"] + (0.15 if ("giveaway" in full_txt.lower() or "claim" in full_txt.lower()) else 0.0),
        )
        if has_funnel and (crypto_hit or fin_hit or phish_hit):
            fraud_prob += 0.25
        elif has_funnel:
            fraud_prob += 0.14
        if has_short and (crypto_hit or fin_hit or phish_hit):
            fraud_prob += 0.12
        fraud_prob = round(min(1.0, fraud_prob), 3)
        fraud_scores.append(fraud_prob)

        rage_prob = float(ep.get("rage_score", 0.0))
        engage_beg_prob = round(min(1.0, fr["engagement_begging"] + (0.25 if beg_hit else 0.0)), 3)

        triggers = []
        if (fr["crypto_scam"] >= 0.45 or fr["investment_fraud"] >= 0.45 or fin_hit or (crypto_hit and (has_funnel or has_short or fin_hit))):
            triggers.append("CRYPTO_FINANCIAL_SCAM")
            node_triggers["CRYPTO_FINANCIAL_SCAM"].append(pid)
        if fr["phishing_impersonation"] >= 0.45 or phish_hit:
            triggers.append("IMPERSONATION_PHISHING")
            node_triggers["IMPERSONATION_PHISHING"].append(pid)
        if fc["verdict"] in ("FALSE_CLAIM", "CONTRADICTED"):
            triggers.append("FALSE_DISINFO")
            node_triggers["FALSE_DISINFO"].append(pid)
        if engage_beg_prob >= 0.48 or ep.get("low_context_drop"):
            triggers.append("ENGAGEMENT_FARMING")
            node_triggers["ENGAGEMENT_FARMING"].append(pid)
        if ep.get("flagged_bait") or rage_prob >= 0.50:
            triggers.append("RAGE_BAIT")
            node_triggers["RAGE_BAIT"].append(pid)
        if has_funnel or any(domain_counts.get(d, 0) >= 2 for _, d in pm["domains"]):
            triggers.append("SPAM_LINK_FUNNEL")
            node_triggers["SPAM_LINK_FUNNEL"].append(pid)
        if len(pm["mentions"]) >= 4 or len(pm["hashtags"]) >= 5:
            triggers.append("MENTION_HASHTAG_SPAM")
            node_triggers["MENTION_HASHTAG_SPAM"].append(pid)
            if len(pm["mentions"]) >= 4:
                mention_spam_posts += 1
            if len(pm["hashtags"]) >= 5:
                hashtag_spam_posts += 1

        # Composite per-post risk (0–100)
        fc_penalty = 85.0 if fc["verdict"] in ("FALSE_CLAIM", "CONTRADICTED") else (52.0 if fc["verdict"] == "DISPUTED" else 0.0)
        post_risk = round(min(100.0, max(
            fraud_prob * 100.0,
            rage_prob * 80.0,
            engage_beg_prob * 75.0,
            fc_penalty,
        ) + (8.0 if len(triggers) >= 3 else 0.0)), 1)

        risk_level = "HIGH" if post_risk >= 62 else ("MEDIUM" if post_risk >= 36 else "LOW")

        analyzed_posts.append({
            "id": pid,
            "text": txt,
            "post_risk": post_risk,
            "risk_level": risk_level,
            "fraud_score": fraud_prob,
            "rage_score": round(rage_prob, 3),
            "engagement_beg_score": engage_beg_prob,
            "fraud_breakdown": fr,
            "triggers": triggers,
            "domains": [d for _, d in pm["domains"]],
            "mentions": pm["mentions"],
            "hashtags": pm["hashtags"],
            "linked_articles": [a for a in linked_arts if a.get("ok")],
            "fact_check": fc,
            "reply_quote_to_like": ep.get("reply_quote_to_like"),
        })

    if duplicate_edges:
        dup_pids = {clean_posts[i]["id"] for i, _, _ in duplicate_edges} | {clean_posts[j]["id"] for _, j, _ in duplicate_edges}
        for pid in dup_pids:
            if pid not in node_triggers["SPAM_LINK_FUNNEL"]:
                node_triggers["SPAM_LINK_FUNNEL"].append(pid)

    # 7. Profile anomalies + composite account risk score (0–100, higher = riskier)
    profile_info = _profile_anomalies(handle, user_meta, clean_posts)
    n = len(clean_posts)
    ef_score = float(ef_report["engagement_farming_score"]) if ef_report.get("engagement_farming_score") is not None else float(np.mean([p["rage_score"] * 100.0 for p in analyzed_posts]))
    fraud_account = float(min(100.0, (0.55 * max(fraud_scores) + 0.45 * float(np.mean(fraud_scores))) * 100.0))
    fc_checked = [p["fact_check"]["verdict"] for p in analyzed_posts if p["fact_check"]["verdict"] in ("FALSE_CLAIM", "CONTRADICTED", "DISPUTED", "VERIFIED", "LIKELY_REAL")]
    fc_bad = [v for v in fc_checked if v in ("FALSE_CLAIM", "CONTRADICTED")]
    disinfo_account = (len(fc_bad) / len(fc_checked) * 100.0) if fc_checked else 0.0
    dup_rate = min(1.0, len(duplicate_edges) / max(1.0, n * 0.7))
    spam_graph_score = min(100.0, (
        min(40.0, repeated_links * 14.0)
        + min(35.0, len(funnel_domains_seen) * 20.0)
        + min(30.0, dup_rate * 40.0)
        + min(25.0, (mention_spam_posts + hashtag_spam_posts) * 12.0)
    ))

    # Weighted composite risk (boosts if critical fraud/scam fires decisively)
    weighted_terms = [
        (fraud_account, 0.34 if fraud_account >= 45 else 0.22),
        (ef_score, 0.28),
        (spam_graph_score, 0.20),
        (profile_info["anomaly_score"], 0.14 if profile_info["flags"] else 0.06),
    ]
    if fc_checked:
        weighted_terms.append((disinfo_account, 0.26))
    tw = sum(w for _, w in weighted_terms)
    composite_risk = round(min(100.0, sum(v * w for v, w in weighted_terms) / max(tw, 1e-6)), 1)
    if max(fraud_scores) >= 0.80 and composite_risk < 65.0:
        composite_risk = round(max(composite_risk, 68.0), 1)
    if len(fc_bad) >= 2 and composite_risk < 62.0:
        composite_risk = round(max(composite_risk, 64.0), 1)

    if composite_risk >= 68.0:
        tier = "HIGH_RISK_BAN_REVIEW"
    elif composite_risk >= 46.0:
        tier = "ELEVATED_RISK_ENFORCEMENT"
    elif composite_risk >= 26.0:
        tier = "MODERATE_MONITOR"
    else:
        tier = "LOW_RISK_ACCOUNT"

    # 8. Build explainable Account Evidence Graph DTO
    nodes = [{
        "id": "ACCT",
        "type": "ACCOUNT",
        "label": f"@{handle}",
        "risk": composite_risk,
        "size": 26,
        "meta": {
            "risk_tier": tier,
            "followers": profile_info["followers"],
            "following": profile_info["following"],
            "account_age_days": profile_info["account_age_days"],
            "posts_analyzed": n,
        },
    }]
    edges = []
    node_ids = {"ACCT"}

    def add_node(nid, ntype, label, risk, size, meta):
        if nid not in node_ids:
            node_ids.add(nid)
            nodes.append({"id": nid, "type": ntype, "label": label, "risk": round(float(risk), 1), "size": size, "meta": meta})

    for ap in analyzed_posts:
        p_nid = f"P_{ap['id']}"
        snippet = ap["text"][:44] + ("..." if len(ap["text"]) > 44 else "")
        add_node(p_nid, "POST", f"#{ap['id']}: {snippet}", ap["post_risk"], 12 + int(ap["post_risk"] / 18), {
            "full_text": ap["text"],
            "fraud_score": ap["fraud_score"],
            "rage_score": ap["rage_score"],
            "fact_check": ap["fact_check"]["verdict"],
            "triggers": ap["triggers"],
        })
        edges.append({
            "source": "ACCT",
            "target": p_nid,
            "rel": "POSTED",
            "weight": round(max(0.25, ap["post_risk"] / 100.0), 2),
            "flag": ap["risk_level"] == "HIGH",
        })

        for d in set(ap["domains"]):
            is_funnel = d in FUNNEL_DOMAINS or bool(RAW_IP_RE.match(d))
            rep_c = domain_counts.get(d, 1)
            d_risk = 88.0 if is_funnel else (65.0 if rep_c >= 2 else (45.0 if d in SHORTENER_DOMAINS else 20.0))
            d_nid = f"DOM_{d}"
            add_node(d_nid, "DOMAIN", d, d_risk, 13 + min(8, rep_c * 2), {
                "count": rep_c,
                "is_funnel": is_funnel,
                "is_shortener": d in SHORTENER_DOMAINS,
            })
            edges.append({
                "source": p_nid,
                "target": d_nid,
                "rel": "LINKS_TO",
                "weight": round(min(1.0, d_risk / 100.0), 2),
                "flag": is_funnel or rep_c >= 2,
            })

        for code in ap["triggers"]:
            r_nid = f"POL_{code}"
            sev = POLICY_CATALOG[code]["severity"]
            r_risk = 92.0 if sev == "CRITICAL" else (78.0 if sev == "HIGH" else 58.0)
            add_node(r_nid, "RISK_POLICY", code.replace("_", " "), r_risk, 17, {
                "policy": POLICY_CATALOG[code]["policy"],
                "severity": sev,
                "reference": POLICY_CATALOG[code]["ref"],
            })
            edges.append({
                "source": p_nid,
                "target": r_nid,
                "rel": "TRIGGERS",
                "weight": round(r_risk / 100.0, 2),
                "flag": sev in ("CRITICAL", "HIGH"),
            })

        top_con = ap["fact_check"].get("top_contradiction")
        if top_con and top_con.get("source"):
            s_name = top_con["source"]
            s_nid = f"SRC_{re.sub(r'[^a-z0-9]+', '_', s_name.lower())}"
            add_node(s_nid, "EVIDENCE_SOURCE", s_name[:22], 10.0, 14, {
                "source": s_name,
                "title": top_con.get("title", ""),
                "url": top_con.get("url", ""),
                "stance": top_con.get("stance", ""),
            })
            edges.append({
                "source": p_nid,
                "target": s_nid,
                "rel": "CONTRADICTED_BY",
                "weight": 0.90,
                "flag": True,
            })

        # Add repeated or high-density mentions / hashtags to keep graph readable
        for m in ap["mentions"]:
            if mention_counts.get(m, 0) >= 2 or len(ap["mentions"]) >= 4:
                m_nid = f"MEN_{m}"
                add_node(m_nid, "MENTION", f"@{m}", 55.0 if mention_counts.get(m, 0) >= 2 else 30.0, 10, {"count": mention_counts.get(m, 0)})
                edges.append({"source": p_nid, "target": m_nid, "rel": "TAGS", "weight": 0.45, "flag": mention_counts.get(m, 0) >= 2})

        for h in ap["hashtags"]:
            if hashtag_counts.get(h, 0) >= 2 or len(ap["hashtags"]) >= 5:
                h_nid = f"TAG_{h}"
                add_node(h_nid, "HASHTAG", f"#{h}", 50.0 if hashtag_counts.get(h, 0) >= 2 else 28.0, 10, {"count": hashtag_counts.get(h, 0)})
                edges.append({"source": p_nid, "target": h_nid, "rel": "HASHTAG", "weight": 0.40, "flag": hashtag_counts.get(h, 0) >= 2})

    for i, j, sv in duplicate_edges[:18]:
        edges.append({
            "source": f"P_{clean_posts[i]['id']}",
            "target": f"P_{clean_posts[j]['id']}",
            "rel": "NEAR_DUPLICATE",
            "weight": sv,
            "flag": True,
        })

    # Compute graph metrics
    v_cnt = len(nodes)
    e_cnt = len(edges)
    density = round((2.0 * e_cnt) / (v_cnt * (v_cnt - 1)), 3) if v_cnt > 1 else 0.0
    deg = {nd["id"]: 0 for nd in nodes}
    for e in edges:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
    top_hub_id = max(deg.items(), key=lambda kv: kv[1])[0] if deg else "ACCT"
    flagged_edges = sum(1 for e in edges if e.get("flag"))
    comps = _count_connected_components([nd["id"] for nd in nodes], edges)

    graph_metrics = {
        "node_count": v_cnt,
        "edge_count": e_cnt,
        "density": density,
        "connected_components": comps,
        "flagged_edges": flagged_edges,
        "high_risk_edge_ratio": round(flagged_edges / max(1, e_cnt), 3),
        "max_degree_hub": top_hub_id,
        "max_degree": deg.get(top_hub_id, 0),
        "duplicate_post_pairs": len(duplicate_edges),
        "unique_domains": len(domain_counts),
        "repeated_domains": sum(1 for c in domain_counts.values() if c >= 2),
        "funnel_domains": sorted(funnel_domains_seen),
    }

    dossier = _policy_dossier(handle, composite_risk, node_triggers, analyzed_posts, graph_metrics)

    return {
        "ok": True,
        "username": handle,
        "composite_risk_score": composite_risk,
        "risk_tier": tier,
        "subscores": {
            "fraud_and_scam": round(fraud_account, 1),
            "engagement_farming_rage": round(ef_score, 1),
            "disinfo_history": round(disinfo_account, 1) if fc_checked else None,
            "spam_link_graph": round(spam_graph_score, 1),
            "profile_anomaly": profile_info["anomaly_score"],
        },
        "profile_audit": profile_info,
        "engagement_farming": ef_report,
        "graph": {
            "nodes": nodes,
            "edges": edges,
            "metrics": graph_metrics,
        },
        "policy_dossier": dossier,
        "analyzed_posts": analyzed_posts,
        "duplicate_pairs": [
            {"post_a": clean_posts[i]["id"], "post_b": clean_posts[j]["id"], "similarity": sv}
            for i, j, sv in duplicate_edges[:12]
        ],
        "domain_stats": sorted(
            [{"domain": d, "count": c, "is_funnel": d in FUNNEL_DOMAINS, "is_shortener": d in SHORTENER_DOMAINS}
             for d, c in domain_counts.items()],
            key=lambda x: (1 if x["is_funnel"] else 0, x["count"]),
            reverse=True,
        ),
        "low_sample_warning": n < 5,
    }
