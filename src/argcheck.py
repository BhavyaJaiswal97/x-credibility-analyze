import re

from sentence_transformers import util

from src.dl_modules import _nli_batch
from src.retrieve import extract_keywords, get_embedder


def deduplicate_syndication(items, sim_threshold=0.85):
    if len(items) <= 1:
        return items, []
    embedder = get_embedder()
    texts = [f"{x.get('title', '')}. {x.get('quote', '')}"[:400] for x in items]
    embs = embedder.encode(texts, convert_to_tensor=True)
    sim_mat = util.cos_sim(embs, embs).cpu().tolist()

    n = len(items)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sim_mat[i][j] >= sim_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    representatives = []
    clusters = []
    for idxs in groups.values():
        idxs.sort(key=lambda k: (items[k].get("tier_weight", 0.0), items[k].get("confidence", 0.0)), reverse=True)
        rep = dict(items[idxs[0]])
        rep["syndicated_count"] = len(idxs)
        rep["syndicated_sources"] = [items[k].get("source", "") for k in idxs[1:]]
        representatives.append(rep)
        if len(idxs) > 1:
            clusters.append({
                "primary_source": rep.get("source", ""),
                "copies": rep["syndicated_sources"],
                "size": len(idxs),
            })
    return representatives, clusters


def generate_adversarial_queries(claim_text):
    kw = extract_keywords(claim_text, max_words=5)
    if not kw:
        return []
    core = " ".join(kw)
    has_neg = bool(re.search(r"\b(no|not|never|none|zero|fake|false|hoax|denied)\b", claim_text or "", re.I))
    if has_neg:
        return [f"{core} confirmed OR signed OR official OR authentic"]
    return [f"{core} denied OR false OR misleading OR clarified OR debunked"]


def compute_grounded_extension(nodes, attacks):
    in_set = set()
    out_set = set()
    attackers = {u: set() for u in nodes}
    for src, dst in attacks:
        if src in attackers and dst in attackers:
            attackers[dst].add(src)

    while True:
        new_in = {u for u in nodes if all(a in out_set for a in attackers[u])}
        new_out = {dst for src, dst in attacks if src in new_in}
        if new_in == in_set and new_out == out_set:
            break
        in_set = new_in
        out_set = new_out

    labels = {}
    for u in nodes:
        if u in in_set:
            labels[u] = "IN"
        elif u in out_set:
            labels[u] = "OUT"
        else:
            labels[u] = "UNDECIDED"
    return labels


def evaluate_argumentation_graph(bundle, nli_pipe):
    raw_contra = list(bundle.get("contradicting", []))
    raw_supp = list(bundle.get("supporting", []))
    contra, contra_clusters = deduplicate_syndication(raw_contra)
    supp, supp_clusters = deduplicate_syndication(raw_supp)

    nodes = ["CLAIM"]
    node_meta = {"CLAIM": {"role": "claim", "source": "Input Claim", "tier_weight": 0.0}}
    attacks = []
    attack_log = []

    contra_ids = []
    for i, c in enumerate(contra[:5]):
        nid = f"C{i}"
        contra_ids.append(nid)
        nodes.append(nid)
        node_meta[nid] = {"role": "contradict", "source": c.get("source", ""), "tier_weight": c.get("tier_weight", 0.85), "conf": c.get("confidence", 0.5)}
        attacks.append((nid, "CLAIM"))

    supp_ids = []
    for i, s in enumerate(supp[:5]):
        nid = f"S{i}"
        supp_ids.append(nid)
        nodes.append(nid)
        node_meta[nid] = {"role": "support", "source": s.get("source", ""), "tier_weight": s.get("tier_weight", 0.85), "conf": s.get("confidence", 0.5)}

    pairs = []
    pair_meta = []
    for cid in contra_ids:
        ci = int(cid[1:])
        cq = (contra[ci].get("quote") or contra[ci].get("title") or "")[:360]
        for sid in supp_ids:
            si = int(sid[1:])
            sq = (supp[si].get("quote") or supp[si].get("title") or "")[:360]
            if cq and sq:
                pairs.append((cq, sq))
                pair_meta.append((cid, sid))

    if pairs and nli_pipe is not None:
        probs3, _, _, _, con_idx = _nli_batch(nli_pipe, pairs)
        for (cid, sid), p3 in zip(pair_meta, probs3):
            con_p = float(p3[con_idx])
            if con_p < 0.45:
                continue
            cw = node_meta[cid]["tier_weight"]
            sw = node_meta[sid]["tier_weight"]
            if cw > sw + 0.15:
                attacks.append((cid, sid))
                attack_log.append(f"{node_meta[cid]['source']} defeats {node_meta[sid]['source']} (direct conflict {int(con_p * 100)}%, higher authority)")
            elif sw > cw + 0.15:
                attacks.append((sid, cid))
                attack_log.append(f"{node_meta[sid]['source']} defeats {node_meta[cid]['source']} (direct conflict {int(con_p * 100)}%, higher authority)")
            else:
                attacks.append((cid, sid))
                attacks.append((sid, cid))
                attack_log.append(f"{node_meta[cid]['source']} <-> {node_meta[sid]['source']} mutual conflict ({int(con_p * 100)}%)")
    elif contra_ids and supp_ids:
        for cid in contra_ids:
            for sid in supp_ids:
                cw = node_meta[cid]["tier_weight"]
                sw = node_meta[sid]["tier_weight"]
                if cw > sw + 0.15:
                    attacks.append((cid, sid))
                elif sw > cw + 0.15:
                    attacks.append((sid, cid))
                else:
                    attacks.append((cid, sid))
                    attacks.append((sid, cid))

    if contra_ids and supp_ids and not any((a in contra_ids and b in supp_ids) or (a in supp_ids and b in contra_ids) for a, b in attacks):
        for cid in contra_ids:
            for sid in supp_ids:
                cw = node_meta[cid]["tier_weight"]
                sw = node_meta[sid]["tier_weight"]
                if cw > sw + 0.15:
                    attacks.append((cid, sid))
                elif sw > cw + 0.15:
                    attacks.append((sid, cid))
                else:
                    attacks.append((cid, sid))
                    attacks.append((sid, cid))

    labels = compute_grounded_extension(nodes, attacks)
    active_contra = [cid for cid in contra_ids if labels[cid] == "IN"]
    active_supp = [sid for sid in supp_ids if labels[sid] == "IN"]
    undecided_ev = [k for k in contra_ids + supp_ids if labels[k] == "UNDECIDED"]

    if labels["CLAIM"] == "OUT" and active_contra:
        verdict = "REFUTED"
    elif labels["CLAIM"] == "IN" and active_supp:
        verdict = "SUPPORTED"
    elif undecided_ev or (contra_ids and supp_ids):
        verdict = "DISPUTED"
    else:
        verdict = "NEE"

    return {
        "semantics": "DUNG_GROUNDED_ARGCHECK",
        "claim_status": labels["CLAIM"],
        "verdict": verdict,
        "independent_contradictions": len(contra),
        "independent_supports": len(supp),
        "raw_contradictions": len(raw_contra),
        "raw_supports": len(raw_supp),
        "accepted_attackers": [node_meta[k]["source"] for k in active_contra],
        "accepted_supporters": [node_meta[k]["source"] for k in active_supp],
        "defeated_nodes": [node_meta[k]["source"] for k in contra_ids + supp_ids if labels[k] == "OUT"],
        "undecided_nodes": [node_meta[k]["source"] for k in undecided_ev],
        "inter_source_attacks": attack_log[:6],
        "syndication_clusters": contra_clusters + supp_clusters,
        "adversarial_queries": generate_adversarial_queries(bundle.get("claim_text", "")),
        "dedup_contradicting": contra,
        "dedup_supporting": supp,
    }
