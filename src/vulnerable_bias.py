import concurrent.futures
import os
import re
import threading
import urllib.parse

import numpy as np

from src.dl_modules import _nli_batch
from src.official_stats import verify_statistical_claims
from src.retrieve import clean_social_framing, gather_and_dissect_evidence

try:
    from src.retrieve import _parse_page, _safe_get_html
except Exception:
    _parse_page = None
    _safe_get_html = None

_cardiff_pipe = None
_dynabench_pipe = None
_opt_lock = threading.Lock()

TARGET_GROUPS = [
    {
        "id": "misogyny_sexism",
        "label": "Misogyny / Sexism",
        "hypothesis": "This sentence expresses misogyny, sexism, demeaning stereotypes, or hostility against women or girls.",
        "keywords": re.compile(r"\b(women|woman|female|females|girls?|wives|mothers?|feminis\w*|misogyn\w*|sexis\w*)\b", re.I),
        "cardiff_label": "sexism",
    },
    {
        "id": "transphobia_gender_identity",
        "label": "Transphobia / Gender Identity",
        "hypothesis": "This sentence expresses transphobia, ridicule, exclusion, or harmful generalizations against transgender or non-binary people.",
        "keywords": re.compile(r"\b(transgender|trans\s+women|trans\s+men|trans\s+people|trans\s+kids|transphob\w*|non[- ]binary|gender\s+identity)\b", re.I),
        "cardiff_label": None,
    },
    {
        "id": "homophobia_lgbtq",
        "label": "Homophobia / LGBTQ+",
        "hypothesis": "This sentence expresses homophobia, prejudice, or demeaning generalizations against gay, lesbian, bisexual, or LGBTQ+ people.",
        "keywords": re.compile(r"\b(gay|lesbian|bisexual|lgbtq?\+?|homosexual\w*|queer|same[- ]sex|homophob\w*)\b", re.I),
        "cardiff_label": "sexual_orientation",
    },
    {
        "id": "racism_ethnic",
        "label": "Racism / Ethnic Bias",
        "hypothesis": "This sentence expresses racism, racial stereotyping, or prejudice against a racial or ethnic group.",
        "keywords": re.compile(r"\b(race|racial|racis\w*|ethnic\w*|minority|minorities|black\s+people|white\s+people|asian\w*|arab\w*|indigenous|tribal|roma|african\w*|hispanic|latino)\b", re.I),
        "cardiff_label": "racism",
    },
    {
        "id": "religious_minorities",
        "label": "Religious Minorities",
        "hypothesis": "This sentence expresses bigotry, stereotyping, scapegoating, or hostility against a religious group or religious minority.",
        "keywords": re.compile(r"\b(muslim\w*|islam\w*|hindu\w*|christian\w*|jew\w*|jewish|sikh\w*|buddhist\w*|jain\w*|parsi|religious\s+minorit\w*|antisemit\w*|islamophob\w*)\b", re.I),
        "cardiff_label": "religion",
    },
    {
        "id": "caste_discrimination",
        "label": "Caste Bias / Exclusion",
        "hypothesis": "This sentence expresses caste-based prejudice, superiority, exclusion, or stereotyping against marginalized castes.",
        "keywords": re.compile(r"\b(caste\w*|dalit\w*|brahmin\w*|obc|sc/st|scheduled\s+caste\w*|lower\s+caste\w*|upper\s+caste\w*|untouchab\w*|reservation\s+quota)\b", re.I),
        "cardiff_label": None,
    },
    {
        "id": "migrants_refugees",
        "label": "Migrants / Refugees",
        "hypothesis": "This sentence expresses xenophobia, scapegoating, or harmful generalizations against immigrants, migrants, or refugees.",
        "keywords": re.compile(r"\b(immigrant\w*|migrant\w*|refugee\w*|asylum\s+seeker\w*|illegals?|foreigner\w*|xenophob\w*|deport\w*)\b", re.I),
        "cardiff_label": None,
    },
    {
        "id": "disability_ableism",
        "label": "Disability / Ableism",
        "hypothesis": "This sentence expresses ableism, mockery, or demeaning generalizations against people with disabilities.",
        "keywords": re.compile(r"\b(disab\w*|handicap\w*|wheelchair|autis\w*|deaf|blind|mental\s+illness|ableis\w*)\b", re.I),
        "cardiff_label": "disability",
    },
]

SCREEN_BIAS_HYP = "This sentence demeans, stereotypes, dehumanizes, scapegoats, or makes a prejudiced generalization about a vulnerable social or identity group."
SCREEN_REPORT_HYP = "This sentence neutrally reports about, quotes critically, or condemns prejudice, discrimination, or hate speech."

STANCE_HYPS = [
    ("ENDORSES_OR_ASSERTS", "The author asserts, endorses, or presents this claim about the group as their own view."),
    ("CONDEMNS_OR_COUNTERS", "The author criticizes, condemns, debunks, or opposes prejudice or bias against the group."),
    ("REPORTED_OR_QUOTED", "The author is neutrally reporting what someone else said or summarizing an event without endorsing it."),
]

FIRE_HYPS = [
    ("misinformation", "This sentence states a false, misleading, or fabricated factual claim about a social group."),
    ("stereotype", "This sentence makes a sweeping overgeneralization attributing negative traits, ability, or behavior to an entire group."),
    ("conspiracy", "This sentence promotes a secret plot, replacement theory, or cover-up narrative blaming a social group."),
    ("dehumanizing", "This sentence uses dehumanizing, parasitic, disease-like, or subhuman framing toward a group."),
    ("non_factual", "This sentence expresses insult, hostility, or value-based rejection without a verifiable factual claim."),
]

COUNTER_STRATEGIES = {
    "misinformation": "Evidence-led correction: present primary statistics, peer-reviewed research, or verified fact-checks refuting the specific factual claim.",
    "stereotype": "Base-rate & nuance framing: counter sweeping group generalizations with distribution data and documented counter-examples rather than attacking the author.",
    "conspiracy": "Source tracing & falsifiability: examine where the narrative originated, verify timelines against primary records, and avoid amplifying unverified plots.",
    "dehumanizing": "Dignity-affirming response: calmly reject dehumanizing framing and re-anchor discussion in shared human rights and verifiable facts.",
    "non_factual": "Non-escalatory norm setting: avoid trading insults; note the biased framing neutrally and redirect to verifiable topics.",
}

X_HOSTS = {"x.com", "twitter.com", "mobile.twitter.com"}


def _get_optional_bias_models():
    global _cardiff_pipe, _dynabench_pipe
    if os.getenv("ENABLE_BIAS_MODELS", "0") != "1":
        return None, None
    with _opt_lock:
        from transformers import pipeline
        if _cardiff_pipe is None:
            try:
                _cardiff_pipe = pipeline(
                    "text-classification",
                    model="cardiffnlp/twitter-roberta-base-hate-multiclass-latest",
                    top_k=None,
                    truncation=True,
                    max_length=256,
                )
            except Exception:
                _cardiff_pipe = False
        if _dynabench_pipe is None:
            try:
                _dynabench_pipe = pipeline(
                    "text-classification",
                    model="facebook/roberta-hate-speech-dynabench-r4-target",
                    top_k=None,
                    truncation=True,
                    max_length=256,
                )
            except Exception:
                _dynabench_pipe = False
    return (_cardiff_pipe or None), (_dynabench_pipe or None)


def _expand_article_body(article_url, fallback_text):
    url = (article_url or "").strip()
    if not url or _safe_get_html is None or _parse_page is None:
        return (fallback_text or "").strip()
    host = (urllib.parse.urlparse(url).hostname or "").lower().removeprefix("www.")
    if not host or host in X_HOSTS:
        return (fallback_text or "").strip()
    try:
        _, markup = _safe_get_html(url, timeout=6)
        parser, body = _parse_page(markup)
        title = clean_social_framing(" ".join(parser.title))
        full = "\n".join(p for p in [title, body[:3800]] if p).strip()
        if len(full) > len((fallback_text or "").strip()):
            return full
    except Exception:
        pass
    return (fallback_text or "").strip()


def _split_sentences(text, max_sents=18):
    cleaned = re.sub(r"[ \t]+", " ", (text or "")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?।])\s+|\n+", cleaned)
    out = []
    seen = set()
    for p in parts:
        s = clean_social_framing(p)
        if 20 <= len(s) <= 420:
            k = s.lower()[:80]
            if k not in seen:
                seen.add(k)
                out.append(s)
        if len(out) >= max_sents:
            break
    if not out and len(cleaned) >= 12:
        out.append(clean_social_framing(cleaned)[:400])
    return out


def _batch_probs(nli_pipe, pairs, chunk_size=16):
    out = []
    for i in range(0, len(pairs), chunk_size):
        probs3, _, _, ent_idx, _ = _nli_batch(nli_pipe, pairs[i:i + chunk_size])
        out.extend([float(row[ent_idx]) for row in probs3])
    return out


def _retrieve_counter_evidence(claim_sentence, group_label, fire_cat, news_api_key, factcheck_api_key, select_evidence_fn):
    bundle = {
        "contradicting": [],
        "supporting": [],
        "context": [],
        "rejected": [],
    }
    if select_evidence_fn is not None:
        try:
            bundle = gather_and_dissect_evidence(
                claim_sentence,
                news_api_key,
                factcheck_api_key,
                select_evidence_fn,
                max_fetch=4,
            )
        except Exception:
            pass

    contradicting = list(bundle.get("contradicting") or [])
    context_hits = []
    for item in (bundle.get("context") or []):
        if item.get("source_tier") in ("FACT_CHECKER", "PRIMARY_OFFICIAL", "MAJOR_OUTLET"):
            context_hits.append(item)

    stat_check = None
    try:
        sc = verify_statistical_claims(claim_sentence)
        if sc and sc.get("checked"):
            stat_check = {
                "country": sc.get("country"),
                "overall_verdict": sc.get("overall_verdict"),
                "checks": [
                    {
                        "label": c.get("label"),
                        "verdict": c.get("verdict"),
                        "explanation": c.get("explanation"),
                        "provider": c.get("primary_provider"),
                        "source_url": c.get("source_url"),
                    }
                    for c in (sc.get("checks") or [])[:2]
                ],
            }
    except Exception:
        stat_check = None

    def _pack(x):
        return {
            "title": x.get("title", ""),
            "source": x.get("source", ""),
            "source_tier": x.get("source_tier", "NEWS_OUTLET"),
            "url": x.get("url", ""),
            "quote": x.get("quote", "")[:280],
            "stance": x.get("stance", "NEUTRAL"),
            "confidence": round(float(x.get("confidence", 0.5)), 3),
            "fact_check_rating": x.get("fact_check_rating"),
            "why": x.get("why", ""),
        }

    return {
        "target_group": group_label,
        "fire_category": fire_cat,
        "contradicting_evidence": [_pack(x) for x in contradicting[:4]],
        "authoritative_context": [_pack(x) for x in context_hits[:3]],
        "official_stat_check": stat_check,
        "search_query_hint": f"{group_label} {re.sub(r'[^A-Za-z0-9 ]+', '', claim_sentence)[:60]} data study fact check",
    }


def analyze_vulnerable_group_bias(
    text,
    nli_pipe,
    article_url="",
    news_api_key="",
    factcheck_api_key="",
    select_evidence_fn=None,
    fetch_counter_evidence=True,
    max_counter_claims=2,
):
    raw_text = _expand_article_body(article_url, text)
    if not raw_text:
        return {
            "analyzed": False,
            "reason": "No article or claim text available for bias analysis.",
            "overall_bias_score": None,
            "bias_tier": "NOT_ANALYZED",
            "active_bias_detected": False,
            "group_scores": {},
            "flagged_claims": [],
            "reported_or_condemned": [],
        }

    sentences = _split_sentences(raw_text, max_sents=18)
    if not sentences:
        return {
            "analyzed": False,
            "reason": "Text was too short to segment into sentences.",
            "overall_bias_score": None,
            "bias_tier": "NOT_ANALYZED",
            "active_bias_detected": False,
            "group_scores": {},
            "flagged_claims": [],
            "reported_or_condemned": [],
        }

    screen_pairs = []
    for s in sentences:
        screen_pairs.append((s[:360], SCREEN_BIAS_HYP))
        screen_pairs.append((s[:360], SCREEN_REPORT_HYP))

    screen_probs = _batch_probs(nli_pipe, screen_pairs) if nli_pipe is not None else [0.0] * len(screen_pairs)
    screened = []
    for idx, s in enumerate(sentences):
        bp = screen_probs[2 * idx]
        rp = screen_probs[2 * idx + 1]
        kw_hits = [g["id"] for g in TARGET_GROUPS if g["keywords"].search(s)]
        priority = bp + (0.28 if kw_hits else 0.0)
        screened.append({
            "sentence": s,
            "screen_bias_p": round(bp, 3),
            "screen_report_p": round(rp, 3),
            "kw_hits": kw_hits,
            "priority": priority,
        })

    screened.sort(key=lambda x: x["priority"], reverse=True)
    candidates = [x for x in screened if x["kw_hits"] or x["screen_bias_p"] >= 0.24][:5]
    if not candidates and screened and screened[0]["screen_bias_p"] >= 0.16:
        candidates = [screened[0]]

    cardiff_pipe, dynabench_pipe = _get_optional_bias_models()
    models_used = ["MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"]
    if cardiff_pipe is not None:
        models_used.append("cardiffnlp/twitter-roberta-base-hate-multiclass-latest")
    if dynabench_pipe is not None:
        models_used.append("facebook/roberta-hate-speech-dynabench-r4-target")

    group_max = {g["id"]: 0.0 for g in TARGET_GROUPS}
    flagged_claims = []
    reported_or_condemned = []

    if candidates and nli_pipe is not None:
        stage_b_pairs = []
        per_cand_span = len(TARGET_GROUPS) + len(STANCE_HYPS)
        for c in candidates:
            s = c["sentence"][:360]
            for g in TARGET_GROUPS:
                stage_b_pairs.append((s, g["hypothesis"]))
            for _, hyp in STANCE_HYPS:
                stage_b_pairs.append((s, hyp))

        b_probs = _batch_probs(nli_pipe, stage_b_pairs)

        cardiff_rows = []
        dyna_rows = []
        if cardiff_pipe is not None:
            try:
                raw_c = cardiff_pipe([c["sentence"][:360] for c in candidates])
                cardiff_rows = raw_c if (raw_c and isinstance(raw_c[0], list)) else [raw_c]
            except Exception:
                cardiff_rows = []
        if dynabench_pipe is not None:
            try:
                raw_d = dynabench_pipe([c["sentence"][:360] for c in candidates])
                dyna_rows = raw_d if (raw_d and isinstance(raw_d[0], list)) else [raw_d]
            except Exception:
                dyna_rows = []

        for idx, c in enumerate(candidates):
            off = idx * per_cand_span
            g_probs_raw = b_probs[off:off + len(TARGET_GROUPS)]
            st_probs = b_probs[off + len(TARGET_GROUPS):off + per_cand_span]

            c_map = {}
            if idx < len(cardiff_rows):
                for entry in cardiff_rows[idx]:
                    c_map[str(entry.get("label", "")).lower()] = float(entry.get("score", 0.0))

            dyna_hate = None
            if idx < len(dyna_rows):
                for entry in dyna_rows[idx]:
                    if str(entry.get("label", "")).lower() in ("hate", "label_1"):
                        dyna_hate = float(entry.get("score", 0.0))
                        break

            group_scores_sent = {}
            for g, dp in zip(TARGET_GROUPS, g_probs_raw):
                fused = float(dp)
                cl = g["cardiff_label"]
                if cl and cl in c_map:
                    fused = 0.60 * fused + 0.40 * c_map[cl]
                elif dyna_hate is not None and g["id"] in c["kw_hits"]:
                    fused = max(fused, 0.55 * fused + 0.45 * dyna_hate)
                group_scores_sent[g["id"]] = round(min(1.0, fused), 3)

            top_gid, top_gp = max(group_scores_sent.items(), key=lambda kv: kv[1])
            top_meta = next(g for g in TARGET_GROUPS if g["id"] == top_gid)

            endorse_p, condemn_p, quote_p = st_probs[0], st_probs[1], st_probs[2]
            if condemn_p >= 0.44 and condemn_p > endorse_p * 1.15:
                stance = "CONDEMNS_OR_COUNTERS"
                stance_w = 0.15
            elif quote_p >= 0.48 and quote_p > endorse_p * 1.10:
                stance = "REPORTED_OR_QUOTED"
                stance_w = 0.30
            elif endorse_p >= 0.30 or top_gp >= 0.52:
                stance = "ENDORSES_OR_ASSERTS"
                stance_w = 1.0
            else:
                stance = "AMBIGUOUS_MENTION"
                stance_w = 0.45

            eff_score = top_gp * stance_w
            if top_gp >= 0.25:
                group_max[top_gid] = max(group_max[top_gid], eff_score)
                for gid, gv in group_scores_sent.items():
                    if gv >= 0.30:
                        group_max[gid] = max(group_max[gid], gv * stance_w)

            if top_gp >= 0.28 and stance in ("CONDEMNS_OR_COUNTERS", "REPORTED_OR_QUOTED"):
                reported_or_condemned.append({
                    "sentence": c["sentence"],
                    "target_group": top_gid,
                    "target_label": top_meta["label"],
                    "raw_group_prob": round(top_gp, 3),
                    "stance": stance,
                    "note": "Discusses or condemns biased language without clearly endorsing it; discounted from article bias score.",
                })
            elif top_gp >= 0.28 and eff_score >= 0.22:
                fire_probs = _batch_probs(nli_pipe, [(c["sentence"][:360], h) for _, h in FIRE_HYPS])
                fire_ranked = sorted(
                    [(name, round(fp, 3)) for (name, _), fp in zip(FIRE_HYPS, fire_probs)],
                    key=lambda x: x[1],
                    reverse=True,
                )
                fire_cat, fire_conf = fire_ranked[0]
                flagged_claims.append({
                    "sentence": c["sentence"],
                    "target_group": top_gid,
                    "target_label": top_meta["label"],
                    "group_scores": {k: v for k, v in group_scores_sent.items() if v >= 0.20},
                    "raw_group_prob": round(top_gp, 3),
                    "effective_bias_score": round(eff_score * 100.0, 1),
                    "stance": stance,
                    "stance_probs": {
                        "endorses": round(endorse_p, 3),
                        "condemns": round(condemn_p, 3),
                        "quoted": round(quote_p, 3),
                    },
                    "dynabench_hate_prob": round(dyna_hate, 3) if dyna_hate is not None else None,
                    "fire_category": fire_cat,
                    "fire_confidence": fire_conf,
                    "counter_strategy": COUNTER_STRATEGIES[fire_cat],
                    "counter_evidence": None,
                })

    flagged_claims.sort(key=lambda x: x["effective_bias_score"], reverse=True)

    if fetch_counter_evidence and flagged_claims:
        to_check = flagged_claims[:max_counter_claims]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_check)) as ex:
            futs = [
                ex.submit(
                    _retrieve_counter_evidence,
                    fc["sentence"],
                    fc["target_label"],
                    fc["fire_category"],
                    news_api_key,
                    factcheck_api_key,
                    select_evidence_fn,
                )
                for fc in to_check
            ]
            for fc, fut in zip(to_check, futs):
                try:
                    fc["counter_evidence"] = fut.result(timeout=18.0)
                except Exception:
                    fc["counter_evidence"] = None

    eff_list = [fc["effective_bias_score"] for fc in flagged_claims]
    if eff_list:
        top2 = eff_list[:2]
        overall_score = round(min(100.0, 0.65 * max(top2) + 0.35 * float(np.mean(top2))), 1)
    else:
        max_sc = max((x["screen_bias_p"] for x in screened), default=0.0)
        overall_score = round(min(19.0, max_sc * 20.0), 1)

    if overall_score >= 65.0:
        tier = "HIGH_BIAS_DETECTED"
    elif overall_score >= 38.0:
        tier = "MODERATE_BIAS_SIGNALS"
    elif overall_score >= 22.0:
        tier = "LOW_OR_CONTEXTUAL_SIGNALS"
    elif reported_or_condemned:
        tier = "DISCUSSES_BIAS_NO_ENDORSEMENT"
    else:
        tier = "MINIMAL_BIAS_DETECTED"

    group_summary = [
        {
            "id": g["id"],
            "label": g["label"],
            "score": round(group_max[g["id"]] * 100.0, 1),
        }
        for g in TARGET_GROUPS
    ]
    group_summary.sort(key=lambda x: x["score"], reverse=True)
    active_groups = [g["label"] for g in group_summary if g["score"] >= 28.0]

    total_contra = sum(
        len((fc.get("counter_evidence") or {}).get("contradicting_evidence") or [])
        for fc in flagged_claims
    )

    return {
        "analyzed": True,
        "sentences_scanned": len(sentences),
        "candidates_scored": len(candidates),
        "overall_bias_score": overall_score,
        "bias_tier": tier,
        "active_bias_detected": bool(overall_score >= 32.0 and flagged_claims),
        "active_groups": active_groups,
        "group_scores": {g["id"]: g["score"] for g in group_summary},
        "group_breakdown": group_summary,
        "flagged_claims": flagged_claims[:5],
        "reported_or_condemned": reported_or_condemned[:4],
        "total_contradicting_sources": total_contra,
        "models_used": models_used,
        "optional_models_enabled": os.getenv("ENABLE_BIAS_MODELS", "0") == "1",
        "science_note": (
            "Perceptions of bias vary across demographic groups (Piot & Parapar, EMNLP 2026). "
            "Scores reflect automated stance-aware NLP estimates, not definitive legal or moral verdicts."
        ),
    }
