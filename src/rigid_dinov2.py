import io
import os
import threading

import numpy as np
import torch
from PIL import Image

_model = None
_processor = None
_lock = threading.Lock()


def _get_dinov2():
    global _model, _processor
    if os.getenv("ENABLE_DINOV2", "0") != "1":
        return None, None
    if _model is None:
        with _lock:
            if _model is None:
                from transformers import AutoImageProcessor, AutoModel
                model_id = os.getenv("DINOV2_MODEL", "facebook/dinov2-small")
                _processor = AutoImageProcessor.from_pretrained(model_id)
                _model = AutoModel.from_pretrained(model_id)
                _model.eval()
    return _model, _processor


def _normalize_jpeg_q95(image_path):
    img = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    norm_img = Image.open(buf).convert("RGB")
    w, h = norm_img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    norm_img = norm_img.crop((left, top, left + side, top + side)).resize((224, 224), Image.BICUBIC)
    return np.asarray(norm_img, dtype=np.float32) / 255.0


def _to_pil(arr01):
    return Image.fromarray(np.clip(arr01 * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _freq_band_perturb(arr01, sigma=0.06, cutoff=0.35, seed=7):
    rng = np.random.default_rng(seed)
    h, w, c = arr01.shape
    yy, xx = np.ogrid[:h, :w]
    rad = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    mask = (rad >= cutoff * min(h, w) / 2.0).astype(np.float32)
    out = np.empty_like(arr01)
    for ch in range(c):
        noise = rng.standard_normal((h, w)).astype(np.float32)
        f_noise = np.fft.fftshift(np.fft.fft2(noise)) * mask
        band = np.fft.ifft2(np.fft.ifftshift(f_noise)).real.astype(np.float32)
        band = band / (np.std(band) + 1e-6)
        out[:, :, ch] = arr01[:, :, ch] + sigma * band
    return np.clip(out, 0.0, 1.0)


def _haar_hf_perturb(arr01, sigma=0.05, seed=11):
    rng = np.random.default_rng(seed)
    out = np.empty_like(arr01)
    for ch in range(arr01.shape[2]):
        x = arr01[:, :, ch]
        a, b = x[0::2, 0::2], x[0::2, 1::2]
        c, d = x[1::2, 0::2], x[1::2, 1::2]
        ll = 0.5 * (a + b + c + d)
        lh = 0.5 * (a - b + c - d) + sigma * rng.standard_normal(ll.shape).astype(np.float32)
        hl = 0.5 * (a + b - c - d) + sigma * rng.standard_normal(ll.shape).astype(np.float32)
        hh = 0.5 * (a - b - c + d) + sigma * rng.standard_normal(ll.shape).astype(np.float32)
        rec = np.empty_like(x)
        rec[0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
        rec[0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
        rec[1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
        rec[1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
        out[:, :, ch] = rec
    return np.clip(out, 0.0, 1.0)


def analyze_dinov2_rigid(image_path, sigma=0.05):
    model, processor = _get_dinov2()
    if model is None or processor is None or not image_path or not os.path.isfile(image_path):
        return None
    try:
        base_arr = _normalize_jpeg_q95(image_path)
        gauss_imgs = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            g = np.clip(base_arr + sigma * rng.standard_normal(base_arr.shape).astype(np.float32), 0.0, 1.0)
            gauss_imgs.append(_to_pil(g))
        freq_img = _to_pil(_freq_band_perturb(base_arr, sigma=0.06, cutoff=0.35, seed=7))
        haar_img = _to_pil(_haar_hf_perturb(base_arr, sigma=0.05, seed=11))

        batch = [_to_pil(base_arr)] + gauss_imgs + [freq_img, haar_img]
        inputs = processor(images=batch, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        last_cls = outputs.last_hidden_state[:, 0]
        mid_idx = min(6, len(outputs.hidden_states) - 2)
        mid_cls = outputs.hidden_states[mid_idx][:, 0]

        def sims(feats):
            ref = feats[0:1].expand(feats.shape[0] - 1, -1)
            return torch.nn.functional.cosine_similarity(ref, feats[1:], dim=-1).cpu().tolist()

        s_last = sims(last_cls)
        s_mid = sims(mid_cls)

        rigid_last = float(sum(s_last[:3]) / 3.0)
        rigid_mid = float(sum(s_mid[:3]) / 3.0)
        freq_last = float(s_last[3])
        haar_last = float(s_last[4])
        combined_sim = 0.45 * rigid_last + 0.25 * rigid_mid + 0.15 * freq_last + 0.15 * haar_last
        instability_score = float(np.clip((0.92 - combined_sim) / 0.30, 0.0, 1.0))

        return {
            "enabled": True,
            "model": os.getenv("DINOV2_MODEL", "facebook/dinov2-small"),
            "jpeg_q95_normalized": True,
            "rigid_gauss_final_sim": round(rigid_last, 4),
            "rigid_gauss_mid_sim": round(rigid_mid, 4),
            "freq_band_sim": round(freq_last, 4),
            "haar_hf_sim": round(haar_last, 4),
            "combined_stability": round(combined_sim, 4),
            "ood_synthetic_risk": round(instability_score, 3),
            "caveat": "Uncalibrated training-free OOD stability indicator (lower cosine similarity suggests higher synthetic risk). Heavy compression or blur can lower stability on real photos.",
        }
    except Exception:
        return None
