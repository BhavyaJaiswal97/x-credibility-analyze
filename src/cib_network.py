"""Coordinated Inauthentic Behavior (CIB) & astroturf squad detector across multiple accounts."""

import csv
import hashlib
import io
import re
import urllib.parse
from datetime import datetime, timezone

import numpy as np
from sentence_transformers import util

from src.retrieve import get_embedder

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)
RT_RE = re.compile(r"^(?:RT|RP)\s+@([A-Za-z0-9_]{2,20})\s*:", re.I)
REPLY_RE = re.compile(r"^@([A-Za-z0-9_]{2,20})\b")
HASHTAG_RE = re.compile(r"(?<![A-Za-z0-9_])#([A-Za-z0-9_]{2,32})")
TRACK_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "s", "t", "ref"}


def _parse_iso(ts):
    s = (ts or "").strip()
    if not s:
        return None
    for candidate in (s, s.replace("Z", "+00:00")):
        try:
            dt = datetime.fromisoformat(candidate)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except Exception:
            continue
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    return None


def _normalize_url(url):
    try:
        p = urllib.parse.urlparse(url.strip())
        host = (p.hostname or "").lower().removeprefix("www.")
        if not host:
            return ""
        q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query) if k.lower() not in TRACK_PARAMS]
        clean_q = urllib.parse.urlencode(sorted(q))
        path = p.path.rstrip("/")
        return f"{host}{path}" + (f"?{clean_q}" if clean_q else "")
    except Exception:
        return ""


def parse_multi_account_input(raw_text):
    """Accept '@handle | timestamp | text' lines OR CSV with columns account,timestamp,text."""
    txt = (raw_text or "").strip()
    if not txt:
        return []
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return []

    rows = []
    first_low = lines[0].lower()
    if "," in lines[0] and any(k in first_low for k in ("account", "handle", "user", "author")) and "text" in first_low:
        reader = csv.DictReader(io.StringIO(txt))
        for r in reader:
            acc = (r.get("account") or r.get("handle") or r.get("user") or r.get("author") or "").strip().lstrip("@")
            ts = (r.get("timestamp") or r.get("created_at") or r.get("time") or "").strip()
            body = (r.get("text") or r.get("post") or "").strip()
            if acc and body:
                rows.append({"account": acc.lower(), "display": f"@{acc}", "ts": _parse_iso(ts), "raw_ts": ts, "text": body})
        return rows[:120]

    for ln in lines[:120]:
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) >= 3:
            acc = parts[0].lstrip("@")
            ts = parts[1]
            body = " | ".join(parts[2:]).strip()
        elif len(parts) == 2:
            acc = parts[0].lstrip("@")
            ts = ""
            body = parts[1].strip()
        else:
            continue
        if acc and body:
            rows.append({"account": acc.lower(), "display": f"@{acc}", "ts": _parse_iso(ts), "raw_ts": ts, "text": body})
    return rows


def _within_window(t1, t2, window_s):
    if t1 is None or t2 is None:
        return True, None  # allow untimestamped comparison, mark gap=None
    gap = abs((t1 - t2).total_seconds())
    return gap <= window_s, round(gap, 1)


def detect_coordinated_behavior(raw_text, time_window_s=60, sim_threshold=0.80):
    posts = parse_multi_account_input(raw_text)
    accounts = sorted({p["account"] for p in posts})
    if len(accounts) < 2:
        return {
            "ok": False,
            "error": "Provide posts from at least 2 distinct accounts using '@handle | ISO-timestamp | post text' (1 per line) or CSV 'account,timestamp,text'.",
        }

    has_timestamps = any(p["ts"] is not None for p in posts)
    pair_edges = {}  # (a, b, kind) -> {"count": int, "min_gap": float|None, "samples": []}

    def add_edge(a, b, kind, gap, sample):
        if a == b:
            return
        u, v = (a, b) if a < b else (b, a)
        key = (u, v, kind)
        rec = pair_edges.setdefault(key, {"source": f"@{u}", "target": f"@{v}", "kind": kind, "count": 0, "min_gap_s": None, "sample": sample[:120]})
        rec["count"] += 1
        if gap is not None and (rec["min_gap_s"] is None or gap < rec["min_gap_s"]):
            rec["min_gap_s"] = gap

    # Extract normalized features per post
    feats = []
    for p in posts:
        norm_txt = re.sub(r"\W+", " ", URL_RE.sub("", p["text"]).lower()).strip()
        urls = [_normalize_url(u) for u in URL_RE.findall(p["text"])]
        urls = [u for u in urls if u]
        rt_m = RT_RE.match(p["text"])
        rep_m = REPLY_RE.match(p["text"]) if not rt_m else None
        tags = sorted({h.lower() for h in HASHTAG_RE.findall(p["text"])})
        feats.append({
            "norm_txt": norm_txt,
            "urls": set(urls),
            "rt_target": rt_m.group(1).lower() if rt_m else None,
            "reply_target": rep_m.group(1).lower() if rep_m else None,
            "tags": set(tags),
        })

    # Precompute MiniLM embeddings for co-similarity
    sim_mat = None
    try:
        embs = get_embedder().encode([p["text"][:300] for p in posts], convert_to_tensor=True)
        sim_mat = util.cos_sim(embs, embs).cpu().numpy()
    except Exception:
        sim_mat = None

    for i in range(len(posts)):
        for j in range(i + 1, len(posts)):
            a, b = posts[i]["account"], posts[j]["account"]
            if a == b:
                continue
            ok_t, gap = _within_window(posts[i]["ts"], posts[j]["ts"], time_window_s)
            if not ok_t:
                continue
            fi, fj = feats[i], feats[j]
            if fi["norm_txt"] and fi["norm_txt"] == fj["norm_txt"] and len(fi["norm_txt"]) >= 12:
                add_edge(a, b, "co_tweet", gap, posts[i]["text"])
            elif sim_mat is not None and float(sim_mat[i, j]) >= sim_threshold:
                add_edge(a, b, "co_similarity", gap, f"sim={sim_mat[i, j]:.2f}: {posts[i]['text'][:90]}")
            shared_urls = fi["urls"] & fj["urls"]
            for u in shared_urls:
                add_edge(a, b, "co_link", gap, u)
            if fi["rt_target"] and fi["rt_target"] == fj["rt_target"]:
                add_edge(a, b, "co_retweet", gap, f"RT @{fi['rt_target']}")
            if fi["reply_target"] and fi["reply_target"] == fj["reply_target"]:
                add_edge(a, b, "co_reply", gap, f"@{fi['reply_target']}")
            elif len(fi["tags"] & fj["tags"]) >= 2:
                add_edge(a, b, "co_reply", gap, "Shared tags: " + ", ".join(sorted(fi["tags"] & fj["tags"])[:3]))

    # Aggregate undirected account-pair strength & find coordinated squads
    adj = {a: set() for a in accounts}
    acc_strength = {a: 0.0 for a in accounts}
    edges = []
    kind_weights = {"co_tweet": 1.0, "co_retweet": 0.9, "co_link": 0.85, "co_similarity": 0.72, "co_reply": 0.60}
    for rec in pair_edges.values():
        w = round(min(1.0, kind_weights.get(rec["kind"], 0.6) * (1.0 + 0.25 * (rec["count"] - 1))), 2)
        u = rec["source"].lstrip("@")
        v = rec["target"].lstrip("@")
        adj[u].add(v)
        adj[v].add(u)
        acc_strength[u] += w
        acc_strength[v] += w
        edges.append({**rec, "weight": w, "flag": w >= 0.72})

    seen = set()
    squads = []
    for a in accounts:
        if a in seen or not adj[a]:
            continue
        comp = []
        stack = [a]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - seen)
        if len(comp) >= 2:
            squads.append({
                "squad_id": f"SQ-{len(squads) + 1}",
                "size": len(comp),
                "accounts": [f"@{x}" for x in sorted(comp)],
                "internal_edges": sum(1 for e in edges if e["source"].lstrip("@") in comp and e["target"].lstrip("@") in comp),
            })
    squads.sort(key=lambda s: (s["size"], s["internal_edges"]), reverse=True)

    nodes = []
    for a in accounts:
        post_cnt = sum(1 for p in posts if p["account"] == a)
        deg = len(adj[a])
        risk = round(min(100.0, acc_strength[a] * 36.0 + deg * 10.0), 1)
        nodes.append({
            "id": f"@{a}",
            "label": f"@{a}",
            "posts": post_cnt,
            "degree": deg,
            "risk": risk,
        })

    cib_score = round(min(100.0, (len(edges) / max(1, len(accounts))) * 40.0 + (sum(s["size"] for s in squads) / len(accounts)) * 35.0), 1)
    if not has_timestamps:
        cib_score = round(cib_score * 0.75, 1)  # discount when temporal sync cannot be verified

    tier = "HIGH_CIB_SQUAD_RISK" if cib_score >= 65 else ("MODERATE_COORDINATION" if cib_score >= 35 else "LOW_COORDINATION")
    digest = hashlib.sha256(f"{len(accounts)}:{len(edges)}:{cib_score}:{[s['accounts'] for s in squads]}".encode()).hexdigest()

    return {
        "ok": True,
        "posts_analyzed": len(posts),
        "accounts_count": len(accounts),
        "time_window_s": time_window_s,
        "timestamps_present": has_timestamps,
        "cib_risk_score": cib_score,
        "risk_tier": tier,
        "squads": squads,
        "nodes": nodes,
        "edges": edges,
        "edge_breakdown": {k: sum(1 for e in edges if e["kind"] == k) for k in ("co_tweet", "co_similarity", "co_link", "co_retweet", "co_reply")},
        "sha256_digest": digest,
        "caveat": (
            "Coordinated posting alone can reflect legitimate news wire syndication, breaking-news reactions, or activist hashtags; "
            + ("timestamps were missing, so temporal burst confirmation was discounted." if not has_timestamps else f"flagged links fired within a {time_window_s}s window.")
        ),
    }
