import base64
import io
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from src.dl_modules import _nli_batch

try:
    import librosa
except Exception:
    librosa = None

MEDIA_TYPES = [
    ("photojournalism", "a candid real-world news photograph captured with a camera"),
    ("ai_generated_art", "an AI-generated synthetic digital image or render"),
    ("edited_screenshot", "a social media post or messaging app screenshot with text"),
    ("meme_or_graphic", "an internet meme or infographic with bold text overlay"),
    ("news_broadcast_frame", "a television news broadcast frame with a lower-third banner"),
    ("studio_portrait", "a clean posed studio portrait photograph"),
]

FAKE_LABELS = ("fake", "deepfake", "spoof", "synthetic", "artificial", "ai")


def _to_b64_png(arr_u8):
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_fake_index(id2label):
    for k, v in (id2label or {}).items():
        if any(tok in str(v).lower() for tok in FAKE_LABELS):
            return int(k)
    return 0


def _smooth_map(mat, k=5):
    t = torch.tensor(mat, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    pad = k // 2
    t = F.avg_pool2d(F.pad(t, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1)
    t = F.avg_pool2d(F.pad(t, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1)
    return t.squeeze().cpu().numpy()


def _normalize_map(mat):
    hi = float(np.percentile(mat, 99.0))
    lo = float(np.percentile(mat, 5.0))
    if hi - lo < 1e-8:
        return np.zeros_like(mat, dtype=np.float32)
    return np.clip((mat - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _peak_region(sal):
    h, w = sal.shape
    quads = {
        "top-left": float(np.mean(sal[: h // 2, : w // 2])),
        "top-right": float(np.mean(sal[: h // 2, w // 2 :])),
        "bottom-left": float(np.mean(sal[h // 2 :, : w // 2])),
        "bottom-right": float(np.mean(sal[h // 2 :, w // 2 :])),
        "center": float(np.mean(sal[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4])),
    }
    return max(quads.items(), key=lambda kv: kv[1])[0]


def image_saliency_attribution(image_path, video_pipe):
    if not image_path or not os.path.isfile(image_path) or video_pipe is None:
        return None
    model = getattr(video_pipe, "model", None)
    proc = getattr(video_pipe, "image_processor", None) or getattr(video_pipe, "feature_extractor", None)
    if model is None or proc is None:
        return None

    try:
        orig_img = Image.open(image_path).convert("RGB")
        fake_idx = _find_fake_index(getattr(model.config, "id2label", {}))
        device = next(model.parameters()).device
        inputs = proc(images=orig_img, return_tensors="pt")
        pv_base = inputs["pixel_values"].to(device)
        method = "input_x_gradient"
        sal = None

        try:
            model.eval()
            model.zero_grad(set_to_none=True)
            pv = pv_base.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                logits = model(pixel_values=pv).logits
                score = logits[0, 0] if logits.shape[-1] == 1 else logits[0, min(fake_idx, logits.shape[-1] - 1)]
                score.backward()
            grad = pv.grad
            if grad is not None:
                raw = (grad * pv).abs().sum(dim=1)[0].detach().cpu().numpy()
                if np.isfinite(raw).all() and float(np.max(raw)) > 1e-8:
                    sal = _normalize_map(_smooth_map(raw, k=7))
            model.zero_grad(set_to_none=True)
        except Exception:
            sal = None

        if sal is None:
            method = "occlusion_4x4"
            _, _, h, w = pv_base.shape
            with torch.no_grad():
                base_logits = model(pixel_values=pv_base).logits
                base_probs = torch.sigmoid(base_logits[0, 0]).item() if base_logits.shape[-1] == 1 else torch.softmax(base_logits, dim=-1)[0, min(fake_idx, base_logits.shape[-1] - 1)].item()
                gh, gw = max(1, h // 4), max(1, w // 4)
                fill = pv_base.mean(dim=(2, 3), keepdim=True)
                masked = pv_base.repeat(16, 1, 1, 1)
                for r in range(4):
                    for c in range(4):
                        masked[r * 4 + c, :, r * gh : (r + 1) * gh, c * gw : (c + 1) * gw] = fill[0]
                m_logits = model(pixel_values=masked).logits
                if m_logits.shape[-1] == 1:
                    m_probs = torch.sigmoid(m_logits[:, 0]).cpu().numpy()
                else:
                    m_probs = torch.softmax(m_logits, dim=-1)[:, min(fake_idx, m_logits.shape[-1] - 1)].cpu().numpy()
            grid = np.maximum(0.0, base_probs - m_probs).reshape(4, 4)
            sal = _normalize_map(
                np.asarray(Image.fromarray((grid * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
            )

        sal_256 = np.asarray(
            Image.fromarray((sal * 255.0).astype(np.uint8)).resize((256, 256), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        orig_256 = np.asarray(orig_img.resize((256, 256), Image.BILINEAR), dtype=np.float32)
        crimson = np.array([184.0, 15.0, 29.0], dtype=np.float32)
        alpha = (np.power(sal_256, 0.85) * 0.72)[:, :, None]
        overlay = np.clip(orig_256 * (1.0 - alpha) + crimson * alpha, 0.0, 255.0).astype(np.uint8)
        strip = np.concatenate([orig_256.astype(np.uint8), overlay], axis=1)

        flat_sorted = np.sort(sal_256.ravel())
        top20 = flat_sorted[int(len(flat_sorted) * 0.80) :]
        conc = float(np.sum(top20) / (np.sum(flat_sorted) + 1e-6))

        return {
            "method": method,
            "focus_region": _peak_region(sal_256),
            "concentration_ratio": round(conc, 3),
            "heatmap_png_b64": _to_b64_png(strip),
            "caveat": "Highlights the pixels most sensitive to the detector's fake score; sensitive regions can reflect compression edges or lighting rather than confirmed manipulation.",
        }
    except Exception:
        return None


def compute_ela_forensics(image_path, quality=90):
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        orig_img = Image.open(image_path).convert("RGB").resize((256, 256), Image.BILINEAR)
        buf = io.BytesIO()
        orig_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        re_img = Image.open(buf).convert("RGB")

        orig_f = np.asarray(orig_img, dtype=np.float32)
        re_f = np.asarray(re_img, dtype=np.float32)
        diff = np.mean(np.abs(orig_f - re_f), axis=2)
        scale = float(np.percentile(diff, 99.5))
        amp = np.clip(diff / (scale if scale > 1e-5 else 1.0), 0.0, 1.0)

        blocks = [
            float(np.mean(diff[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64]))
            for r in range(4)
            for c in range(4)
        ]
        b_arr = np.asarray(blocks, dtype=np.float32)
        cv = float(np.std(b_arr) / (np.mean(b_arr) + 1e-6))
        tamper_risk = float(np.clip((cv - 0.35) / 0.85, 0.0, 1.0))

        r_ch = np.clip(248.0 - 64.0 * amp - 120.0 * np.maximum(0.0, amp - 0.7) / 0.3, 0, 255)
        g_ch = np.clip(246.0 - 231.0 * amp, 0, 255)
        b_ch = np.clip(242.0 - 213.0 * amp, 0, 255)
        ela_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
        strip = np.concatenate([orig_f.astype(np.uint8), ela_rgb], axis=1)

        return {
            "quality": quality,
            "mean_error_level": round(float(np.mean(diff)), 3),
            "block_heterogeneity_cv": round(cv, 3),
            "localized_tamper_risk": round(tamper_risk, 3),
            "ela_png_b64": _to_b64_png(strip),
            "caveat": "ELA compares recompression residuals; screenshots saved repeatedly as PNG/JPEG or sharp high-contrast text naturally glow brighter.",
        }
    except Exception:
        return None


def audio_temporal_spoof_heatmap(wav_path, audio_pipe, win_s=2.0, hop_s=1.0, max_windows=10):
    if not wav_path or not os.path.isfile(wav_path) or audio_pipe is None or librosa is None:
        return None
    try:
        y, sr = librosa.load(wav_path, sr=16000, duration=20.0)
        if y is None or len(y) < sr:
            return None

        win = int(win_s * sr)
        hop = int(hop_s * sr)
        probs = []
        centers = []
        for start in range(0, len(y), hop):
            if len(probs) >= max_windows:
                break
            seg = y[start : start + win]
            if len(seg) < int(0.5 * sr):
                break
            preds = audio_pipe({"raw": seg, "sampling_rate": sr})
            fake_p = next((float(p["score"]) for p in preds if any(tok in str(p.get("label", "")).lower() for tok in FAKE_LABELS)), 0.0)
            probs.append(round(fake_p, 3))
            centers.append(round((start + len(seg) / 2.0) / sr, 2))

        if not probs:
            return None

        dur = len(y) / sr
        max_jump = max((abs(probs[i] - probs[i - 1]) for i in range(1, len(probs))), default=0.0)
        splice_alert = bool(len(probs) >= 2 and max_jump >= 0.35)

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        m_norm = np.clip((mel_db - (-80.0)) / 80.0, 0.0, 1.0)
        m_flip = np.flipud(m_norm)
        m_res = np.asarray(
            Image.fromarray((m_flip * 255.0).astype(np.uint8)).resize((512, 108), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        mel_r = np.clip(248.0 - 220.0 * m_res, 0, 255)
        mel_g = np.clip(246.0 - 230.0 * m_res, 0, 255)
        mel_b = np.clip(242.0 - 226.0 * m_res, 0, 255)
        mel_rgb = np.stack([mel_r, mel_g, mel_b], axis=-1).astype(np.uint8)

        plot = Image.new("RGB", (512, 64), (248, 246, 242))
        draw = ImageDraw.Draw(plot)
        for x in range(0, 512, 14):
            draw.line([(x, 32), (min(511, x + 6), 32)], fill=(180, 174, 165), width=1)
        pts = []
        for t, p in zip(centers, probs):
            px = int(np.clip((t / max(dur, 0.1)) * 496 + 8, 8, 504))
            py = int(np.clip(56 - p * 48, 8, 56))
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=(184, 15, 29), width=3)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(184, 15, 29))

        combined = np.concatenate([mel_rgb, np.asarray(plot, dtype=np.uint8)], axis=0)
        return {
            "duration_s": round(dur, 2),
            "windows": [{"t": t, "fake_prob": p} for t, p in zip(centers, probs)],
            "max_prob": max(probs),
            "min_prob": min(probs),
            "max_window_jump": round(max_jump, 3),
            "partial_splice_alert": splice_alert,
            "spectrogram_png_b64": _to_b64_png(combined),
            "caveat": "Large jumps between 2-second windows can flag partially dubbed/cloned speech, or sudden noise/music transitions.",
        }
    except Exception:
        return None


def nli_token_attribution(claim_text, evidence_quote, nli_pipe, target_stance="CONTRADICTS", max_words=14):
    quote = (evidence_quote or "").strip()[:360]
    claim = (claim_text or "").strip()[:280]
    if not quote or not claim or nli_pipe is None:
        return None
    words = quote.split()
    if len(words) < 3:
        return None

    cand_idx = [i for i, w in enumerate(words) if len(re.sub(r"[^A-Za-z0-9]", "", w)) >= 4 or any(ch.isdigit() for ch in w)]
    seen_w = set()
    picked = []
    for i in cand_idx:
        wl = re.sub(r"[^A-Za-z0-9]", "", words[i]).lower()
        if wl in seen_w:
            continue
        seen_w.add(wl)
        picked.append(i)
        if len(picked) >= max_words:
            break
    if not picked:
        return None

    pairs = [(quote, claim)]
    for i in picked:
        masked = " ".join(w for idx, w in enumerate(words) if idx != i)
        pairs.append((masked, claim))

    probs3, _, _, ent_idx, con_idx = _nli_batch(nli_pipe, pairs)
    t_idx = con_idx if target_stance == "CONTRADICTS" else ent_idx
    base_p = float(probs3[0][t_idx])

    impacts = {}
    for pos, w_idx in enumerate(picked):
        delta = base_p - float(probs3[pos + 1][t_idx])
        impacts[w_idx] = round(delta, 3)

    top_tokens = sorted(
        [{"word": re.sub(r"^[^\w]+|[^\w]+$", "", words[i]), "impact": impacts[i]} for i in picked if impacts[i] > 0.01],
        key=lambda x: x["impact"],
        reverse=True,
    )[:6]

    highlighted = [{"word": w, "impact": impacts.get(i, 0.0)} for i, w in enumerate(words)]
    return {
        "target_stance": target_stance,
        "base_prob": round(base_p, 3),
        "top_tokens": top_tokens,
        "tokens": highlighted,
    }


def nli_template_stability(claim_text, evidence_quote, nli_pipe):
    quote = (evidence_quote or "").strip()[:360]
    claim = (claim_text or "").strip()[:280]
    if not quote or not claim or nli_pipe is None:
        return None
    pairs = [
        (quote, claim),
        (f"Report excerpt: {quote}", f"The following statement holds: {claim}"),
        (f"According to this source, {quote}", f"Therefore, it is true that {claim}"),
    ]
    probs3, _, _, ent_idx, con_idx = _nli_batch(nli_pipe, pairs)
    labels = []
    ent_probs = []
    con_probs = []
    for p3 in probs3:
        ep = float(p3[ent_idx])
        cp = float(p3[con_idx])
        np_ = float(max(0.0, 1.0 - ep - cp))
        ent_probs.append(ep)
        con_probs.append(cp)
        if ep >= cp and ep >= np_:
            labels.append("CORROBORATES")
        elif cp >= ep and cp >= np_:
            labels.append("CONTRADICTS")
        else:
            labels.append("NEUTRAL")

    stable = len(set(labels)) == 1
    spread = round(float(max(np.std(ent_probs), np.std(con_probs))), 3)
    return {
        "stable": stable,
        "labels": labels,
        "prob_std": spread,
        "verdict": "STABLE" if stable else "UNSTABLE_SENSITIVE_TO_PHRASING",
    }


def pairwise_source_stance_matrix(bundle, nli_pipe, max_sources=6):
    if not bundle or nli_pipe is None:
        return None
    seen = set()
    sources = []
    for item in list(bundle.get("supporting", [])) + list(bundle.get("contradicting", [])) + list(bundle.get("context", [])):
        name = (item.get("source") or "").strip()
        quote = (item.get("quote") or item.get("title") or "").strip()[:300]
        if not name or not quote:
            continue
        k = name.lower()
        if k in seen:
            continue
        seen.add(k)
        sources.append({"name": name, "quote": quote})
        if len(sources) >= max_sources:
            break

    n = len(sources)
    if n < 2:
        return None

    coords = []
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            coords.append((i, j))
            pairs.append((sources[i]["quote"], sources[j]["quote"]))

    probs3, _, _, ent_idx, con_idx = _nli_batch(nli_pipe, pairs)
    matrix = [[{"rel": "self" if i == j else "neutral", "conf": 1.0 if i == j else 0.0} for j in range(n)] for i in range(n)]

    agree_count = 0
    conflict_count = 0
    for (i, j), p3 in zip(coords, probs3):
        ep = float(p3[ent_idx])
        cp = float(p3[con_idx])
        if cp >= 0.48 and cp > ep:
            cell = {"rel": "conflict", "conf": round(cp, 2)}
            conflict_count += 1
        elif ep >= 0.48 and ep > cp:
            cell = {"rel": "agree", "conf": round(ep, 2)}
            agree_count += 1
        else:
            cell = {"rel": "neutral", "conf": round(max(0.0, 1.0 - ep - cp), 2)}
        matrix[i][j] = cell
        matrix[j][i] = cell

    return {
        "sources": [s["name"] for s in sources],
        "matrix": matrix,
        "agree_pairs": agree_count,
        "conflict_pairs": conflict_count,
    }


def classify_media_type_siglip(image_path, get_siglip_fn):
    if not image_path or not os.path.isfile(image_path) or get_siglip_fn is None:
        return None
    try:
        model, processor = get_siglip_fn()
        if model is None or processor is None:
            return None
        img = Image.open(image_path).convert("RGB")
        texts = [desc for _, desc in MEDIA_TYPES]
        inputs = processor(text=texts, images=[img], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        ranked = sorted(
            [{"label": name, "prob": round(float(p), 3)} for (name, _), p in zip(MEDIA_TYPES, probs)],
            key=lambda x: x["prob"],
            reverse=True,
        )
        return {
            "top_label": ranked[0]["label"],
            "top_prob": ranked[0]["prob"],
            "distribution": ranked,
            "note": "Relative zero-shot SigLIP probabilities across six common media archetypes.",
        }
    except Exception:
        return None
