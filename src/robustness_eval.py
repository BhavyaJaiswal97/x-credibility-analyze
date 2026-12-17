"""Platform-realistic degradation robustness test (X/WhatsApp JPEG, resize, blur, crop)."""

import io
import os
import tempfile

import numpy as np
from PIL import Image, ImageFilter

from src.provenance_vault import _hamming_hex, compute_perceptual_hashes


def _save_jpeg(img, path, quality):
    img.convert("RGB").save(path, format="JPEG", quality=quality, optimize=True)


def run_platform_robustness_test(image_path, score_image_fn=None):
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        orig = Image.open(image_path).convert("RGB")
        w, h = orig.size
        base_hashes = compute_perceptual_hashes(image_path)
        base_phash = base_hashes["phash"] if base_hashes else None

        transforms = [
            ("original", "Original Upload", orig, None),
            ("jpeg_q50", "X / Web Re-encode (JPEG q=50)", orig, 50),
            (
                "whatsapp_sim",
                "WhatsApp-style (0.5x Resize + JPEG q=30)",
                orig.resize((max(64, w // 2), max(64, h // 2)), Image.BILINEAR),
                30,
            ),
            (
                "blur_sigma12",
                "Screen-photo Blur (Gaussian r=1.2 + q=80)",
                orig.filter(ImageFilter.GaussianBlur(radius=1.2)),
                80,
            ),
            (
                "crop_80",
                "Center Crop 80% + JPEG q=70",
                orig.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9))),
                70,
            ),
        ]

        rows = []
        base_score = None
        base_label = None
        drifts = []
        flips = 0
        phash_dists = []

        with tempfile.TemporaryDirectory(prefix="xrob_") as tmp:
            for tid, label, img_obj, q in transforms:
                out_p = os.path.join(tmp, f"{tid}.jpg")
                if q is None:
                    img_obj.save(out_p, format="PNG")
                    test_path = image_path
                else:
                    _save_jpeg(img_obj, out_p, q)
                    test_path = out_p

                fake_p = None
                if score_image_fn is not None:
                    try:
                        fake_p = round(float(score_image_fn(test_path)), 3)
                    except Exception:
                        fake_p = None

                pred_lbl = ("FAKE" if fake_p >= 0.5 else "REAL") if fake_p is not None else "N/A"
                h_obj = compute_perceptual_hashes(test_path)
                pd_val = _hamming_hex(base_phash, h_obj["phash"]) if (base_phash and h_obj) else None

                if tid == "original":
                    base_score = fake_p
                    base_label = pred_lbl
                    drift = 0.0 if fake_p is not None else None
                    flipped = False
                else:
                    drift = round(abs(fake_p - base_score), 3) if (fake_p is not None and base_score is not None) else None
                    flipped = bool(pred_lbl != base_label and pred_lbl != "N/A" and base_label != "N/A")
                    if drift is not None:
                        drifts.append(drift)
                    if flipped:
                        flips += 1
                    if pd_val is not None:
                        phash_dists.append(pd_val)

                rows.append({
                    "id": tid,
                    "perturbation": label,
                    "fake_prob": fake_p,
                    "verdict": pred_lbl,
                    "score_drift": drift,
                    "flipped": flipped,
                    "phash_hamming": pd_val,
                })

        if drifts:
            mean_drift = float(np.mean(drifts))
            retention = round(max(0.0, min(100.0, (1.0 - mean_drift * 1.4 - flips * 0.12) * 100.0)), 1)
        else:
            retention = None

        return {
            "base_fake_prob": base_score,
            "base_verdict": base_label,
            "flips_under_degradation": flips,
            "mean_score_drift": round(float(np.mean(drifts)), 3) if drifts else None,
            "max_phash_hamming": max(phash_dists) if phash_dists else None,
            "retention_score": retention,
            "tests": rows,
            "caveat": "Evaluates detector stability under social-platform degradation (JPEG, resize, blur, crop); high drift indicates fragility to re-uploaded media.",
        }
    except Exception:
        return None
