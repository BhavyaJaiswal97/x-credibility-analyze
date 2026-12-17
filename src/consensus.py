import re

import numpy as np
from sentence_transformers import util

from src.dl_modules import _nli_batch
from src.retrieve import get_embedder

DETAIL_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b|\b(?:19|20)\d{2}\b|\b(?:million|billion|trillion|crore|lakh|percent)\b", re.I)


def _split_sents(text):
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if 35 <= len(p.strip()) <= 320]


def _collect_sentences(bundle, max_total=36):
    out = []
    seen_text = set()
    per_source = {}
    buckets = [
        ("supporting", bundle.get("supporting", [])),
        ("contradicting", bundle.get("contradicting", [])),
        ("context", bundle.get("context", [])),
    ]
    for bucket_name, items in buckets:
        for item in items:
            src_disp = (item.get("source") or "Unknown").strip()
            src_key = src_disp.lower()
            tier = item.get("source_tier") or "NEWS_OUTLET"
            tier_w = float(item.get("tier_weight", 0.85))
            url = item.get("url") or ""
            raw_candidates = _split_sents(item.get("quote", "")) + _split_sents(item.get("title", ""))
            for s in raw_candidates:
                if per_source.get(src_key, 0) >= 3:
                    break
                norm = re.sub(r"\W+", " ", s.lower()).strip()[:90]
                if not norm or norm in seen_text:
                    continue
                seen_text.add(norm)
                per_source[src_key] = per_source.get(src_key, 0) + 1
                out.append({
                    "text": s,
                    "source": src_disp,
                    "source_key": src_key,
                    "tier": tier,
                    "tier_weight": tier_w,
                    "url": url,
                    "bucket": bucket_name,
                })
                if len(out) >= max_total:
                    return out
    return out


def extract_consensus_and_disputes(bundle, nli_pipe, sim_threshold=0.62):
    items = _collect_sentences(bundle)
    if len(items) < 2:
        unique_only = [
            {
                "point": x["text"],
                "source": x["source"],
                "url": x["url"],
                "tier": x["tier"],
                "has_numeric_detail": bool(DETAIL_RE.search(x["text"])),
            }
            for x in items
        ]
        return {
            "total_sentences_clustered": len(items),
            "agreed_points": [],
            "contested_points": [],
            "unique_details": unique_only,
            "summary": "Not enough multi-source sentences were retrieved to compute cross-source agreement.",
        }

    embs = get_embedder().encode([x["text"] for x in items], convert_to_tensor=True)
    sim_mat = util.cos_sim(embs, embs).cpu().numpy()

    n = len(items)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sim_mat[i, j] >= sim_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    agreed = []
    contested = []
    unique = []

    for idxs in groups.values():
        by_source = {}
        for i in idxs:
            k = items[i]["source_key"]
            if k not in by_source or items[i]["tier_weight"] > items[by_source[k]]["tier_weight"] or len(items[i]["text"]) > len(items[by_source[k]]["text"]):
                by_source[k] = i
        reps = list(by_source.values())

        if len(reps) == 1:
            it = items[reps[0]]
            unique.append({
                "point": it["text"],
                "source": it["source"],
                "url": it["url"],
                "tier": it["tier"],
                "has_numeric_detail": bool(DETAIL_RE.search(it["text"])),
                "bucket": it["bucket"],
            })
            continue

        avg_sims = {i: float(np.mean([sim_mat[i, j] for j in reps if j != i])) for i in reps}
        medoid = max(reps, key=lambda i: (items[i]["tier_weight"] * 0.25 + avg_sims[i]))
        others = [i for i in reps if i != medoid][:4]

        conflict_found = None
        if nli_pipe is not None and others:
            pairs = [(items[medoid]["text"][:320], items[j]["text"][:320]) for j in others]
            probs3, _, _, _, con_idx = _nli_batch(nli_pipe, pairs)
            for j, p3 in zip(others, probs3):
                con_p = float(p3[con_idx])
                if con_p >= 0.50:
                    conflict_found = (j, round(con_p, 3))
                    break

        sources_list = [
            {"source": items[i]["source"], "url": items[i]["url"], "tier": items[i]["tier"]}
            for i in sorted(reps, key=lambda k: items[k]["tier_weight"], reverse=True)
        ]
        tiers = sorted({items[i]["tier"] for i in reps})
        cross_tier = len(tiers) >= 2
        strength = round(sum(items[i]["tier_weight"] for i in reps), 2)

        if conflict_found is not None:
            opp_idx, con_p = conflict_found
            contested.append({
                "side_a": {
                    "point": items[medoid]["text"],
                    "source": items[medoid]["source"],
                    "url": items[medoid]["url"],
                    "tier": items[medoid]["tier"],
                },
                "side_b": {
                    "point": items[opp_idx]["text"],
                    "source": items[opp_idx]["source"],
                    "url": items[opp_idx]["url"],
                    "tier": items[opp_idx]["tier"],
                },
                "contradiction_conf": con_p,
                "source_count": len(reps),
                "sources": sources_list,
            })
        else:
            agreed.append({
                "point": items[medoid]["text"],
                "source_count": len(reps),
                "tiers": tiers,
                "cross_tier": cross_tier,
                "agreement_strength": strength,
                "sources": sources_list,
                "avg_similarity": round(float(np.mean(list(avg_sims.values()))), 3),
            })

    agreed.sort(key=lambda x: (1 if x["cross_tier"] else 0, x["source_count"], x["agreement_strength"]), reverse=True)
    contested.sort(key=lambda x: (x["contradiction_conf"], x["source_count"]), reverse=True)
    unique.sort(key=lambda x: (1 if x["has_numeric_detail"] else 0, 1 if x["tier"] in ("FACT_CHECKER", "PRIMARY_OFFICIAL") else 0), reverse=True)

    if agreed:
        ct = sum(1 for a in agreed if a["cross_tier"])
        summary = f"Found {len(agreed)} widely agreed point(s) across independent publishers ({ct} spanning multiple authority tiers)"
        if contested:
            summary += f" and {len(contested)} contested point(s)."
        else:
            summary += "."
    elif contested:
        summary = f"Sources diverge on {len(contested)} point(s) without clear multi-publisher consensus."
    else:
        summary = "Retrieved sources cover distinct details rather than converging on repeated consensus statements."

    return {
        "total_sentences_clustered": len(items),
        "agreed_points": agreed[:5],
        "contested_points": contested[:4],
        "unique_details": unique[:5],
        "summary": summary,
    }
