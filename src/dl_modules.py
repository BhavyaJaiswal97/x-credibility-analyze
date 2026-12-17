import base64
import io
import os
import re
import threading

import numpy as np
import torch
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import util

_reranker = None
_siglip_model = None
_siglip_processor = None
_minicheck = None
_lock = threading.Lock()

CHECKWORTHY_HYPS = (
    "This text contains a specific verifiable factual claim about events, entities, numbers, or dates.",
    "This text is an opinion, teaser, question, joke, or vague remark without verifiable facts.",
)
SUBJECTIVITY_HYPS = (
    "This text expresses subjective opinion, emotion, bias, or a value judgment.",
    "This text is written in an objective, neutral, factual reporting tone.",
)
MANIPULATION_LABELS = [
    ("sensationalism", "This text uses sensationalism, alarmist wording, or fear-mongering."),
    ("false_urgency", "This text creates false urgency or clickbait pressure."),
    ("loaded_language", "This text uses emotionally loaded or inflammatory language."),
    ("conspiracy_framing", "This text suggests a hidden conspiracy or secret cover-up."),
    ("neutral_reporting", "This text is calm, matter-of-fact news reporting."),
]


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def get_reranker():
    global _reranker
    if os.getenv("ENABLE_RERANKER", "1") != "1":
        return None
    if _reranker is None:
        with _lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder
                _reranker = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L6-v2",
                    activation_fn=torch.nn.Sigmoid(),
                )
    return _reranker


def get_siglip():
    global _siglip_model, _siglip_processor
    if os.getenv("ENABLE_SIGLIP", "1") != "1":
        return None, None
    if _siglip_model is None:
        with _lock:
            if _siglip_model is None:
                from transformers import AutoModel, AutoProcessor
                model_id = "google/siglip-base-patch16-224"
                _siglip_processor = AutoProcessor.from_pretrained(model_id)
                _siglip_model = AutoModel.from_pretrained(model_id)
                _siglip_model.eval()
    return _siglip_model, _siglip_processor


def get_minicheck():
    global _minicheck
    if os.getenv("ENABLE_MINICHECK", "0") != "1":
        return None
    if _minicheck is None:
        with _lock:
            if _minicheck is None:
                from minicheck.minicheck import MiniCheck
                model_name = os.getenv("MINICHECK_MODEL", "roberta-large")
                cache_dir = os.getenv(
                    "MINICHECK_CACHE_DIR",
                    os.path.expanduser("~/.cache/minicheck"),
                )
                _minicheck = MiniCheck(model_name=model_name, cache_dir=cache_dir)
    return _minicheck


def hybrid_rerank_sentences(claim, sentences, embedder, top_k=3, rrf_k=60):
    clean = [s.strip()[:450] for s in sentences if 35 <= len(s.strip()) <= 600]
    if not clean:
        return []

    embs = embedder.encode([claim] + clean, convert_to_tensor=True)
    dense_sims = util.cos_sim(embs[0], embs[1:])[0].tolist()
    dense_order = sorted(range(len(clean)), key=lambda i: dense_sims[i], reverse=True)

    rrf_scores = {i: 0.0 for i in range(len(clean))}
    for rank, idx in enumerate(dense_order):
        rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

    corpus_tokens = [_tokenize(s) for s in clean]
    query_tokens = _tokenize(claim)
    used_bm25 = False
    if query_tokens and any(corpus_tokens):
        safe_corpus = [t if t else ["_"] for t in corpus_tokens]
        bm25 = BM25Okapi(safe_corpus)
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_order = sorted(range(len(clean)), key=lambda i: bm25_scores[i], reverse=True)
        for rank, idx in enumerate(bm25_order):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        used_bm25 = True

    pool_idx = sorted(range(len(clean)), key=lambda i: rrf_scores[i], reverse=True)[: min(4, len(clean))]
    rerank_scores = [None] * len(pool_idx)
    used_ce = False

    try:
        reranker = get_reranker()
        if reranker is not None:
            pairs = [(claim, clean[i]) for i in pool_idx]
            preds = reranker.predict(pairs)
            rerank_scores = [float(p) for p in preds]
            used_ce = True
    except Exception:
        used_ce = False

    method = (
        ("BM25+Dense+RRF+CE" if used_bm25 else "Dense+RRF+CE")
        if used_ce
        else ("BM25+Dense+RRF" if used_bm25 else "Dense")
    )

    items = []
    for pos, idx in enumerate(pool_idx):
        ce = rerank_scores[pos]
        items.append({
            "sentence": clean[idx],
            "dense_sim": round(float(dense_sims[idx]), 3),
            "rrf_score": round(float(rrf_scores[idx]), 4),
            "rerank_score": round(ce, 3) if ce is not None else None,
            "method": method,
        })

    if used_ce:
        items.sort(key=lambda x: (x["rerank_score"] * 0.7 + max(x["dense_sim"], 0.0) * 0.3), reverse=True)
    else:
        items.sort(key=lambda x: (x["rrf_score"], x["dense_sim"]), reverse=True)
    return items[:top_k]


def _nli_batch(nli_pipe, pairs):
    model, tok = nli_pipe.model, nli_pipe.tokenizer
    device = next(model.parameters()).device
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(i for i, v in id2label.items() if "entail" in v)
    con_idx = next(i for i, v in id2label.items() if "contradict" in v)
    enc = tok(
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        padding=True,
        truncation=True,
        max_length=384,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    probs3 = torch.softmax(logits, dim=-1).cpu().tolist()
    ent_con_diff = (logits[:, ent_idx] - logits[:, con_idx]).cpu().tolist()
    ent_con_prob = torch.softmax(logits[:, [ent_idx, con_idx]], dim=-1)[:, 0].cpu().tolist()
    return probs3, ent_con_diff, ent_con_prob, ent_idx, con_idx


def analyze_claim_signals(text, nli_pipe):
    sample = (text or "").strip()[:500]
    if not sample:
        return None
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sample) if len(s.strip()) >= 20][:4] or [sample]
    cw_pairs = []
    for s in sents:
        cw_pairs.extend([(s, CHECKWORTHY_HYPS[0]), (s, CHECKWORTHY_HYPS[1])])
    rest_pairs = [(sample, SUBJECTIVITY_HYPS[0]), (sample, SUBJECTIVITY_HYPS[1])]
    rest_pairs += [(sample, h) for _, h in MANIPULATION_LABELS]
    probs3, diffs, _, ent_idx, _ = _nli_batch(nli_pipe, cw_pairs + rest_pairs)

    cw_prob = max(
        float(torch.softmax(torch.tensor(diffs[2 * i:2 * i + 2]), dim=0)[0].item())
        for i in range(len(sents))
    )

    off = len(cw_pairs)
    subj_logits = torch.tensor(diffs[off:off + 2])
    subj_prob = float(torch.softmax(subj_logits, dim=0)[0].item())

    manip_scores = {}
    for (name, _), p3 in zip(MANIPULATION_LABELS, probs3[off + 2:]):
        manip_scores[name] = round(float(p3[ent_idx]), 3)

    non_neutral = {k: v for k, v in manip_scores.items() if k != "neutral_reporting"}
    top_cue = max(non_neutral.items(), key=lambda kv: kv[1])
    active_cues = [k for k, v in non_neutral.items() if v >= 0.60]

    return {
        "checkworthy_prob": round(cw_prob, 3),
        "is_checkworthy": cw_prob >= 0.45,
        "subjectivity_prob": round(subj_prob, 3),
        "tone": "SUBJECTIVE" if subj_prob >= 0.60 else ("OBJECTIVE" if subj_prob <= 0.40 else "MIXED"),
        "manipulation_scores": manip_scores,
        "top_manipulation_cue": top_cue[0] if top_cue[1] >= 0.55 else "neutral_reporting",
        "active_manipulation_cues": active_cues,
    }


def bidirectional_entailment_score(text_a, text_b, nli_pipe):
    if not text_a or not text_b:
        return 0.0
    probs3, _, _, ent_idx, _ = _nli_batch(
        nli_pipe,
        [(text_a[:450], text_b[:450]), (text_b[:450], text_a[:450])],
    )
    return round(min(float(probs3[0][ent_idx]), float(probs3[1][ent_idx])), 3)


def verify_with_minicheck(doc, claim):
    try:
        scorer = get_minicheck()
        if scorer is None:
            return None
        pred_label, raw_prob, _, _ = scorer.score(docs=[doc[:1500]], claims=[claim[:400]])
        return {
            "supported": bool(int(pred_label[0]) == 1),
            "prob": round(float(raw_prob[0]), 3),
        }
    except Exception:
        return None


def _blur5(gray):
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    p = np.pad(gray, ((0, 0), (2, 2)), mode="edge")
    tmp = sum(k[i] * p[:, i:i + gray.shape[1]] for i in range(5))
    p2 = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
    return sum(k[i] * p2[i:i + gray.shape[0], :] for i in range(5))


def _colorize(arr):
    x = np.clip(arr, 0.0, 1.0)
    r = np.clip(1.6 * x - 0.15, 0.0, 1.0)
    g = np.clip(1.4 - np.abs(2.0 * x - 1.0) * 1.4, 0.0, 1.0)
    b = np.clip(1.15 - 1.45 * x, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def compute_spectral_forensics(image_path):
    try:
        rgb = Image.open(image_path).convert("RGB").resize((256, 256), Image.BILINEAR)
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        gray = (
            0.299 * rgb_np[:, :, 0]
            + 0.587 * rgb_np[:, :, 1]
            + 0.114 * rgb_np[:, :, 2]
        ).astype(np.float32) / 255.0

        f_shift = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.log1p(np.abs(f_shift))

        yy, xx = np.ogrid[:256, :256]
        rad = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
        mid_band = mag[(rad >= 32) & (rad < 77)]
        high_band = mag[rad >= 77]
        hf_ratio = float(np.mean(high_band) / (np.mean(mid_band) + 1e-6))

        non_dc = mag[rad >= 12]
        peak_z = float((np.percentile(non_dc, 99.5) - np.mean(non_dc)) / (np.std(non_dc) + 1e-6))

        a = gray[0::2, 0::2]
        b = gray[0::2, 1::2]
        c = gray[1::2, 0::2]
        d = gray[1::2, 1::2]
        c_h = 0.5 * (a - b + c - d)
        c_v = 0.5 * (a + b - c - d)
        c_d = 0.5 * (a - b - c + d)
        dwt_diag_ratio = float(
            np.mean(np.abs(c_d)) / (np.mean(np.abs(c_h)) + np.mean(np.abs(c_v)) + np.mean(np.abs(c_d)) + 1e-6)
        )

        residual = np.abs(gray - _blur5(gray))
        noise_std = float(np.std(residual))

        hf_anom = float(np.clip((hf_ratio - 0.65) / 0.45, 0.0, 1.0))
        peak_anom = float(np.clip((peak_z - 3.6) / 3.0, 0.0, 1.0))
        dwt_anom = float(np.clip((dwt_diag_ratio - 0.30) / 0.20, 0.0, 1.0))
        smooth_anom = float(np.clip((0.012 - noise_std) / 0.010, 0.0, 1.0))
        heuristic_score = round(0.30 * hf_anom + 0.30 * peak_anom + 0.25 * dwt_anom + 0.15 * smooth_anom, 3)

        mag_norm = (mag - np.min(mag)) / (np.ptp(mag) + 1e-6)
        res_hi = float(np.percentile(residual, 99.0)) + 1e-6
        res_norm = np.clip(residual / res_hi, 0.0, 1.0)

        strip = np.concatenate([rgb_np, _colorize(mag_norm), _colorize(res_norm)], axis=1)
        buf = io.BytesIO()
        Image.fromarray(strip).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "high_freq_ratio": round(hf_ratio, 3),
            "spectral_peak_zscore": round(peak_z, 3),
            "dwt_diag_ratio": round(dwt_diag_ratio, 3),
            "noise_residual_std": round(noise_std, 4),
            "heuristic_spectral_score": heuristic_score,
            "spectrum_png_b64": b64,
            "caveat": "Heuristic spectral indicator; heavy JPEG compression, blur, or resizing can trigger anomalies.",
        }
    except Exception:
        return None


def check_cross_modal_consistency(image_paths, text):
    paths = [p for p in (image_paths or []) if p and os.path.isfile(p)][:4]
    if not paths:
        return None
    try:
        model, processor = get_siglip()
        if model is None or processor is None:
            return None
        imgs = [Image.open(p).convert("RGB") for p in paths]
        out = {}

        if len(imgs) >= 2:
            img_in = processor(images=imgs, return_tensors="pt")
            with torch.no_grad():
                feats = model.get_image_features(**img_in)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            adj = (feats[:-1] * feats[1:]).sum(dim=-1).cpu().tolist()
            min_adj = min(adj)
            out["temporal_consistency"] = {
                "mean_frame_similarity": round(float(sum(adj) / len(adj)), 3),
                "min_frame_similarity": round(float(min_adj), 3),
                "splice_alert": bool(min_adj < 0.65),
                "frames_compared": len(imgs),
            }

        claim = (text or "").strip()[:300]
        if claim:
            foil = "an unrelated generic photograph showing random scenery"
            pair_in = processor(
                text=[claim, foil],
                images=imgs,
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**pair_in).logits_per_image
                sig_probs = torch.sigmoid(logits[:, 0]).cpu().tolist()
                rel_probs = torch.softmax(logits, dim=-1)[:, 0].cpu().tolist()
            mean_rel = float(sum(rel_probs) / len(rel_probs))
            mean_sig = float(sum(sig_probs) / len(sig_probs))
            out["image_text_alignment"] = {
                "mean_sigmoid_prob": round(mean_sig, 4),
                "min_sigmoid_prob": round(float(min(sig_probs)), 4),
                "relative_vs_foil_prob": round(mean_rel, 3),
                "out_of_context_risk": bool(mean_rel < 0.35 and mean_sig < 0.02),
                "note": "Uncalibrated SigLIP alignment signal comparing media against text and a generic foil caption.",
            }
        return out or None
    except Exception:
        return None


def adaptive_modality_fusion(signals):
    active = {
        name: (float(score), float(max(0.05, min(1.0, reliability))))
        for name, (score, reliability) in signals.items()
        if score is not None
    }
    if not active:
        return None, {}
    raw_w = {name: rel for name, (_, rel) in active.items()}
    total_w = sum(raw_w.values())
    norm_w = {name: w / total_w for name, w in raw_w.items()}
    fused = sum(active[name][0] * norm_w[name] for name in active)
    return round(fused, 1), {k: round(v, 3) for k, v in norm_w.items()}
