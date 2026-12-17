import math
import os
import re
import threading
from datetime import datetime, timezone

import numpy as np
from sentence_transformers import util

from src.dl_modules import _nli_batch
from src.retrieve import get_embedder

_sent_pipe = None
_lock = threading.Lock()

HYPOTHESES = [
    ("rage_bait", "This social media post is provocative rage-bait meant to anger readers, start arguments, or trigger dogpiling."),
    ("moral_outrage", "This post uses harsh moral condemnation, outrage, or villainizes a group or opponent."),
    ("conflict_prompt", "This post explicitly baits replies or arguments using phrases like who agrees, unpopular opinion, debate me, or why is nobody talking about this."),
    ("low_value_media_bait", "This post drops a sensational clip, link, or teaser with minimal factual detail or context."),
    ("neutral_info", "This post shares calm, informative news, analysis, or everyday updates without trying to provoke a fight."),
]

BAIT_LEXICON = re.compile(
    r"\b(unpopular opinion|hot take|change my mind|ratio|wake up|nobody talks about|"
    r"explain this|thoughts\??|who agrees|disgusting|embarrassing|pathetic|shame on|"
    r"traitors?|destroy(?:ed|s)?|cooked|delusional|copium|clown|brainwashed)\b",
    re.I,
)


def _get_sentiment_pipe():
    global _sent_pipe
    if os.getenv("ENABLE_RAGE_SENTIMENT", "0") != "1":
        return None
    if _sent_pipe is None:
        with _lock:
            if _sent_pipe is None:
                from transformers import pipeline
                _sent_pipe = pipeline(
                    "sentiment-analysis",
                    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                )
    return _sent_pipe


def _parse_ts(val):
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except Exception:
            return None
    return None


def _compute_burstiness(posts):
    ts_list = sorted(t for t in (_parse_ts(p.get("created_at")) for p in posts) if t is not None)
    if len(ts_list) < 3:
        return None
    gaps_min = [(ts_list[i] - ts_list[i - 1]).total_seconds() / 60.0 for i in range(1, len(ts_list))]
    gaps_min = [g for g in gaps_min if g >= 0]
    if len(gaps_min) < 2:
        return None
    arr = np.asarray(gaps_min, dtype=np.float32)
    span_hours = max((ts_list[-1] - ts_list[0]).total_seconds() / 3600.0, 0.25)
    posts_per_day = len(ts_list) / max(span_hours / 24.0, 1.0 / 24.0)
    rapid_frac = float(np.mean(arr <= 15.0))
    burst_risk = float(np.clip(0.55 * rapid_frac + 0.45 * ((posts_per_day - 6.0) / 18.0), 0.0, 1.0))
    return {
        "posts_per_day_est": round(posts_per_day, 2),
        "median_gap_min": round(float(np.median(arr)), 1),
        "rapid_post_fraction": round(rapid_frac, 3),
        "burst_risk": round(burst_risk, 3),
    }


def _compute_ratio_stats(posts):
    ratios = []
    for p in posts:
        pm = p.get("public_metrics") or {}
        replies = pm.get("reply_count")
        likes = pm.get("like_count")
        quotes = pm.get("quote_count") or 0
        if replies is None or likes is None:
            continue
        ratios.append((max(0, int(replies)) + max(0, int(quotes))) / max(1, int(likes)))
    if not ratios:
        return None
    mean_r = float(np.mean(ratios))
    ratioed_frac = float(np.mean([r >= 0.8 for r in ratios]))
    risk = float(np.clip(0.6 * ratioed_frac + 0.4 * ((mean_r - 0.35) / 1.15), 0.0, 1.0))
    return {
        "posts_with_metrics": len(ratios),
        "mean_reply_quote_to_like": round(mean_r, 3),
        "ratioed_fraction": round(ratioed_frac, 3),
        "ratio_risk": round(risk, 3),
    }


def profile_account_engagement_farming(posts, nli_pipe, user_meta=None, post_verdicts=None):
    items = [p for p in (posts or []) if (p.get("text") or "").strip()][:12]
    if len(items) < 2:
        return {
            "sufficient_history": False,
            "posts_profiled": len(items),
            "engagement_farming_score": None,
            "pattern_tier": "INSUFFICIENT_HISTORY",
            "reasons": ["Provide at least 2–5+ posts from the account (5–12 recommended) to detect recurring conflict-farming patterns."],
            "caveat": "Behavioral indicator only; cannot establish personal intent from text alone.",
            "post_profiles": [],
        }

    pairs = []
    for p in items:
        txt = p["text"].strip()[:420]
        for _, hyp in HYPOTHESES:
            pairs.append((txt, hyp))

    probs_all = []
    if nli_pipe is not None:
        chunk_size = 15
        for i in range(0, len(pairs), chunk_size):
            p3, _, _, ent_idx, _ = _nli_batch(nli_pipe, pairs[i:i + chunk_size])
            probs_all.extend([float(row[ent_idx]) for row in p3])

    sent_pipe = _get_sentiment_pipe()
    neg_flags = []
    if sent_pipe is not None:
        try:
            s_out = sent_pipe([p["text"].strip()[:360] for p in items], truncation=True, max_length=256)
            for s in s_out:
                neg_flags.append(str(s.get("label", "")).lower() == "negative")
        except Exception:
            neg_flags = []

    verdict_map = {}
    for v in (post_verdicts or []):
        verdict_map[str(v.get("id", ""))] = v.get("verdict")

    post_profiles = []
    rage_intensities = []
    bait_count = 0
    low_context_drops = 0

    for idx, p in enumerate(items):
        txt = p["text"].strip()
        scores = {}
        if probs_all:
            base = idx * len(HYPOTHESES)
            for j, (name, _) in enumerate(HYPOTHESES):
                scores[name] = round(probs_all[base + j], 3)
        else:
            scores = {name: 0.0 for name, _ in HYPOTHESES}

        lex_hits = len(BAIT_LEXICON.findall(txt))
        lex_boost = min(0.20, lex_hits * 0.08)
        raw_rage = max(scores["rage_bait"], scores["moral_outrage"], scores["conflict_prompt"])
        effective_rage = min(1.0, raw_rage + lex_boost)
        word_count = len(txt.split())
        has_media_or_link = bool(re.search(r"https?://|pic\.twitter|pic\.x\.com", txt, re.I)) or bool(p.get("has_media"))
        is_low_ctx_drop = (scores["low_value_media_bait"] >= 0.45) or (has_media_or_link and word_count <= 14)

        is_bait = (effective_rage >= 0.48) and (effective_rage >= scores["neutral_info"] - 0.05)
        if is_bait:
            bait_count += 1
        if is_low_ctx_drop:
            low_context_drops += 1
        rage_intensities.append(effective_rage)

        pm = p.get("public_metrics") or {}
        r_ratio = None
        if pm.get("reply_count") is not None and pm.get("like_count") is not None:
            r_ratio = round(((pm.get("reply_count") or 0) + (pm.get("quote_count") or 0)) / max(1, pm.get("like_count") or 0), 2)

        post_profiles.append({
            "id": str(p.get("id", idx + 1)),
            "text": txt[:260],
            "rage_score": round(effective_rage, 3),
            "rage_bait": scores["rage_bait"],
            "moral_outrage": scores["moral_outrage"],
            "conflict_prompt": scores["conflict_prompt"],
            "low_value_media_bait": scores["low_value_media_bait"],
            "neutral_info": scores["neutral_info"],
            "flagged_bait": bool(is_bait),
            "low_context_drop": bool(is_low_ctx_drop),
            "negative_sentiment": neg_flags[idx] if idx < len(neg_flags) else None,
            "reply_quote_to_like": r_ratio,
            "fact_check_verdict": verdict_map.get(str(p.get("id", idx + 1))),
        })

    n = len(items)
    bait_rate = bait_count / n
    low_ctx_rate = low_context_drops / n
    mean_rage = float(np.mean(rage_intensities))

    fc_decisive = [v for v in verdict_map.values() if v in ("FALSE_CLAIM", "CONTRADICTED", "DISPUTED", "VERIFIED", "LIKELY_REAL", "CORROBORATED_EVENT")]
    fc_bad = [v for v in fc_decisive if v in ("FALSE_CLAIM", "CONTRADICTED", "DISPUTED")]
    false_or_disputed_rate = (len(fc_bad) / len(fc_decisive)) if fc_decisive else None

    repetition_sim = None
    repetition_risk = None
    if n >= 3:
        try:
            emb = get_embedder().encode([p["text"][:320] for p in items], convert_to_tensor=True)
            mat = util.cos_sim(emb, emb).cpu().numpy()
            upper = mat[np.triu_indices(n, k=1)]
            repetition_sim = round(float(np.mean(upper)), 3)
            if bait_rate >= 0.30:
                repetition_risk = float(np.clip((repetition_sim - 0.25) / 0.45, 0.0, 1.0))
            else:
                repetition_risk = 0.0
        except Exception:
            pass

    ratio_stats = _compute_ratio_stats(items)
    burst_stats = _compute_burstiness(items)
    neg_rate = float(np.mean(neg_flags)) if neg_flags else None

    weighted = [
        (bait_rate, 0.36),
        (mean_rage, 0.24),
        (low_ctx_rate, 0.10),
    ]
    if false_or_disputed_rate is not None:
        weighted.append((false_or_disputed_rate, 0.18))
    if ratio_stats is not None:
        weighted.append((ratio_stats["ratio_risk"], 0.18))
    if burst_stats is not None:
        weighted.append((burst_stats["burst_risk"], 0.08))
    if repetition_risk is not None:
        weighted.append((repetition_risk, 0.08))
    if neg_rate is not None:
        weighted.append((neg_rate, 0.10))

    total_w = sum(w for _, w in weighted)
    score = round(max(0.0, min(100.0, (sum(v * w for v, w in weighted) / max(total_w, 1e-6)) * 100.0)), 1)

    if score >= 62.0 and bait_count >= 2:
        tier = "HIGH_ENGAGEMENT_FARMING_PATTERN"
    elif score >= 38.0:
        tier = "MODERATE_BAIT_PATTERN"
    else:
        tier = "LOW_CONFLICT_HISTORY"

    reasons = [
        f"{bait_count} of {n} analyzed post(s) ({round(bait_rate * 100)}%) showed elevated rage-bait, moral-outrage, or conflict-prompting signals."
    ]
    if low_context_drops > 0:
        reasons.append(f"{low_context_drops} post(s) looked like low-context clip/link drops with minimal factual explanation.")
    if false_or_disputed_rate is not None:
        reasons.append(f"{len(fc_bad)} of {len(fc_decisive)} fact-checked history post(s) came back contradicted or disputed.")
    if ratio_stats is not None:
        reasons.append(
            f"Mean (replies + quotes) / likes ratio across {ratio_stats['posts_with_metrics']} post(s): "
            f"{ratio_stats['mean_reply_quote_to_like']} ({round(ratio_stats['ratioed_fraction'] * 100)}% heavily ratioed >= 0.8)."
        )
    if burst_stats is not None:
        reasons.append(f"Posting cadence estimate: ~{burst_stats['posts_per_day_est']} posts/day (median gap {burst_stats['median_gap_min']} min).")
    if repetition_sim is not None and bait_rate >= 0.30 and repetition_sim >= 0.35:
        reasons.append(f"Recurring theme similarity is elevated ({repetition_sim}), consistent with repeating contentious topics.")
    if n < 5:
        reasons.append(f"Small history sample ({n} posts); add 6–12 recent posts for a more reliable longitudinal profile.")

    account_age_days = None
    if user_meta and user_meta.get("created_at"):
        dt = _parse_ts(user_meta.get("created_at"))
        if dt:
            account_age_days = max(0, (datetime.now(timezone.utc) - dt).days)

    return {
        "sufficient_history": True,
        "low_sample_warning": n < 5,
        "posts_profiled": n,
        "engagement_farming_score": score,
        "pattern_tier": tier,
        "divisive_post_rate": round(bait_rate, 3),
        "mean_rage_intensity": round(mean_rage, 3),
        "low_context_drop_rate": round(low_ctx_rate, 3),
        "fact_check_disputed_rate": round(false_or_disputed_rate, 3) if false_or_disputed_rate is not None else None,
        "negative_sentiment_rate": round(neg_rate, 3) if neg_rate is not None else None,
        "topic_repetition_sim": repetition_sim,
        "ratio_stats": ratio_stats,
        "burst_stats": burst_stats,
        "account_age_days": account_age_days,
        "reasons": reasons,
        "caveat": "Behavioral pattern indicator only: automated scoring estimates observable conflict/bait patterns and cannot prove personal intent or monetization motives. Satire, journalism on sensitive news, and advocacy can raise outrage scores.",
        "post_profiles": sorted(post_profiles, key=lambda x: x["rage_score"], reverse=True),
    }
