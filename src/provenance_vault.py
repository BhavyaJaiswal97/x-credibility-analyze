"""C2PA provenance, EXIF/PNG AI-metadata, perceptual-hash vault, and copy-move forgery forensics."""

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np
from PIL import ExifTags, Image, ImageDraw

try:
    import c2pa
except Exception:
    c2pa = None

try:
    import pdqhash
except Exception:
    pdqhash = None

VAULT_PATH = os.path.expanduser("~/x-credibility-analyzer/data/provenance_vault.sqlite")
_db_lock = threading.Lock()

AI_SOFTWARE_RE = re.compile(
    r"(stable\s*diffusion|automatic1111|comfyui|midjourney|dall[- ]?e|"
    r"firefly|adobe\s*gen|flux|ideogram|leonardo\.ai|runway|sora|kling|pika|"
    r"novelai|invokeai|generated\s+by\s+ai|trainedalgorithmicmedia)",
    re.I,
)
EDIT_SOFTWARE_RE = re.compile(
    r"(photoshop|gimp|lightroom|affinity|snapseed|picsart|canva|pixlr|photopea|facetune|capcut|premiere)",
    re.I,
)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_b64_png(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# 1. C2PA Content Credentials verification
# ---------------------------------------------------------------------------

def verify_c2pa_credentials(file_path):
    if c2pa is None:
        return {
            "library_available": False,
            "present": False,
            "note": "Install c2pa-python for cryptographic Content Credentials verification.",
        }
    if not file_path or not os.path.isfile(file_path):
        return {"library_available": True, "present": False, "note": "File missing."}
    try:
        if hasattr(c2pa, "Reader"):
            try:
                reader = c2pa.Reader(file_path)
            except TypeError:
                reader = c2pa.Reader.from_file(file_path)
            raw = reader.json()
            store = json.loads(raw) if isinstance(raw, str) else (raw or {})
        else:
            return {"library_available": False, "present": False, "note": "Unsupported c2pa API version."}

        active_id = store.get("active_manifest")
        manifests = store.get("manifests") or {}
        active = manifests.get(active_id) if active_id else None
        if not active:
            return {
                "library_available": True,
                "present": False,
                "note": "No C2PA manifest embedded (social platforms often strip manifests during re-encoding).",
            }

        val_status = store.get("validation_status") or []
        errors = [v for v in val_status if "error" in str(v).lower() or "mismatch" in str(v).lower() or "invalid" in str(v).lower()]
        assertions = active.get("assertions") or []
        ai_generated = False
        ai_training_optout = None
        actions = []
        for a in assertions:
            lbl = str(a.get("label") or "")
            data = a.get("data") or {}
            blob = json.dumps(data, default=str).lower()
            if "trainedalgorithmicmedia" in blob or "compositewith" in blob or "ai_generated" in blob:
                ai_generated = True
            if lbl == "c2pa.actions":
                for act in data.get("actions") or []:
                    actions.append(str(act.get("action") or ""))
            if lbl == "c2pa.training-mining":
                entries = data.get("entries") or {}
                train_entry = entries.get("c2pa.ai_training") or {}
                if train_entry.get("use"):
                    ai_training_optout = str(train_entry["use"])

        sig_info = active.get("signature_info") or {}
        return {
            "library_available": True,
            "present": True,
            "valid": len(errors) == 0,
            "validation_errors": errors[:5],
            "issuer": sig_info.get("issuer"),
            "signing_time": sig_info.get("time"),
            "claim_generator": active.get("claim_generator"),
            "ai_generated_declared": ai_generated,
            "ai_training_policy": ai_training_optout,
            "actions": actions[:8],
            "manifest_count": len(manifests),
        }
    except Exception as exc:
        msg = str(exc)
        if "ManifestNotFound" in msg or "no manifest" in msg.lower():
            return {
                "library_available": True,
                "present": False,
                "note": "No C2PA manifest found in file.",
            }
        return {
            "library_available": True,
            "present": False,
            "note": f"C2PA read note: {msg[:140]}",
        }


# ---------------------------------------------------------------------------
# 2. EXIF, PNG text-chunk AI signatures & binary trailing-data check
# ---------------------------------------------------------------------------

def inspect_file_metadata(file_path):
    if not file_path or not os.path.isfile(file_path):
        return None
    flags = []
    exif_summary = {}
    png_text = {}
    trailing_bytes = 0
    ext = os.path.splitext(file_path)[1].lower()

    try:
        raw = open(file_path, "rb").read(2_500_000)
        if ext in (".jpg", ".jpeg"):
            eoi = raw.rfind(b"\xff\xd9")
            if eoi != -1 and (len(raw) - (eoi + 2)) > 64:
                trailing_bytes = len(raw) - (eoi + 2)
                flags.append(f"Found {trailing_bytes} trailing byte(s) after JPEG EOI marker (possible appended data or embedded thumbnail/payload).")
    except Exception:
        pass

    try:
        img = Image.open(file_path)
        exif_raw = img.getexif() if hasattr(img, "getexif") else {}
        if exif_raw:
            inv = ExifTags.TAGS
            for tag_id, val in exif_raw.items():
                name = str(inv.get(tag_id, tag_id))
                if name in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "DateTimeDigitized", "Artist", "ImageDescription", "UserComment"):
                    exif_summary[name] = str(val)[:180]
        else:
            flags.append("No EXIF camera metadata present (common for screenshots, social re-uploads, and AI renders).")

        info = getattr(img, "info", {}) or {}
        for k, v in info.items():
            kl = str(k).lower()
            if kl in ("parameters", "prompt", "workflow", "comment", "description", "software", "author", "source", "dream"):
                png_text[str(k)] = str(v)[:320]

        joined = " ".join(list(exif_summary.values()) + list(png_text.values()))
        ai_hits = sorted({m.group(0) for m in AI_SOFTWARE_RE.finditer(joined)})
        edit_hits = sorted({m.group(0) for m in EDIT_SOFTWARE_RE.finditer(joined)})

        if ai_hits:
            flags.append(f"Metadata contains AI-generation signature(s): {', '.join(ai_hits[:5])}.")
        if edit_hits:
            flags.append(f"Metadata contains editing software tag(s): {', '.join(edit_hits[:5])}.")

        dt_orig = exif_summary.get("DateTimeOriginal")
        dt_mod = exif_summary.get("DateTime")
        if dt_orig and dt_mod and dt_orig[:10] != dt_mod[:10]:
            flags.append(f"Timestamp mismatch: original capture '{dt_orig}' vs modified '{dt_mod}'.")

        risk = 0.0
        if ai_hits:
            risk = max(risk, 0.90)
        if edit_hits:
            risk = max(risk, 0.45)
        if dt_orig and dt_mod and dt_orig[:10] != dt_mod[:10]:
            risk = max(risk, 0.40)
        if trailing_bytes > 512:
            risk = max(risk, 0.35)

        return {
            "format": img.format,
            "dimensions": f"{img.width}x{img.height}",
            "mode": img.mode,
            "exif": exif_summary,
            "embedded_text_keys": list(png_text.keys()),
            "ai_signatures": ai_hits,
            "editor_signatures": edit_hits,
            "trailing_bytes": trailing_bytes,
            "metadata_risk": round(risk, 3),
            "flags": flags,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. Perceptual hashing suite (aHash, dHash, DCT pHash, Haar wHash, opt PDQ)
# ---------------------------------------------------------------------------

def _bits_to_hex(bits):
    arr = np.asarray(bits, dtype=np.uint8).ravel()
    val = 0
    for b in arr:
        val = (val << 1) | int(b & 1)
    width = (len(arr) + 3) // 4
    return f"{val:0{width}x}"


def _hamming_hex(h1, h2):
    if not h1 or not h2 or len(h1) != len(h2):
        return None
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def _dct_matrix(n):
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT32 = _dct_matrix(32)


def compute_perceptual_hashes(image_path):
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        rgb = Image.open(image_path).convert("RGB")
        gray = rgb.convert("L")

        # aHash (64-bit)
        a_arr = np.asarray(gray.resize((8, 8), Image.BILINEAR), dtype=np.float32)
        ahash = _bits_to_hex(a_arr > float(np.mean(a_arr)))

        # dHash (64-bit)
        d_arr = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.float32)
        dhash = _bits_to_hex(d_arr[:, 1:] > d_arr[:, :-1])

        # pHash via orthonormal 2D DCT (64-bit)
        p_arr = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.float32)
        dct = _DCT32 @ p_arr @ _DCT32.T
        low = dct[:8, :8]
        ac_vals = low.ravel()[1:]
        phash = _bits_to_hex(low > float(np.median(ac_vals)))

        # Haar wHash (64-bit)
        w_arr = np.asarray(gray.resize((16, 16), Image.BILINEAR), dtype=np.float32)
        ll = 0.5 * (w_arr[0::2, 0::2] + w_arr[0::2, 1::2] + w_arr[1::2, 0::2] + w_arr[1::2, 1::2])
        whash = _bits_to_hex(ll > float(np.median(ll)))

        pdq_hex = None
        pdq_qual = None
        if pdqhash is not None:
            try:
                rgb_np = np.asarray(rgb, dtype=np.uint8)
                vec, qual = pdqhash.compute(rgb_np)
                pdq_hex = _bits_to_hex(vec)
                pdq_qual = int(qual)
            except Exception:
                pdq_hex = None

        return {
            "sha256": _sha256_file(image_path),
            "ahash": ahash,
            "dhash": dhash,
            "phash": phash,
            "whash": whash,
            "pdq": pdq_hex,
            "pdq_quality": pdq_qual,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 4. Local SQLite Recycled-Media Vault
# ---------------------------------------------------------------------------

def _init_vault():
    os.makedirs(os.path.dirname(VAULT_PATH), exist_ok=True)
    with sqlite3.connect(VAULT_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS media_hashes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT UNIQUE,
                ahash TEXT,
                dhash TEXT,
                phash TEXT,
                whash TEXT,
                pdq TEXT,
                label TEXT,
                claim_preview TEXT,
                verdict TEXT,
                seen_at TEXT
            )
            """
        )
        conn.commit()


def check_and_record_vault(hashes, label="", claim_preview="", verdict="PENDING"):
    if not hashes:
        return None
    with _db_lock:
        _init_vault()
        matches = []
        with sqlite3.connect(VAULT_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT sha256, ahash, dhash, phash, whash, pdq, label, claim_preview, verdict, seen_at "
                "FROM media_hashes ORDER BY id DESC LIMIT 500"
            ).fetchall()
            for r in rows:
                exact = (r["sha256"] == hashes["sha256"])
                p_dist = _hamming_hex(hashes["phash"], r["phash"])
                d_dist = _hamming_hex(hashes["dhash"], r["dhash"])
                pdq_dist = _hamming_hex(hashes["pdq"], r["pdq"]) if (hashes.get("pdq") and r["pdq"]) else None

                is_hit = exact or (p_dist is not None and p_dist <= 10) or (d_dist is not None and d_dist <= 10) or (pdq_dist is not None and pdq_dist <= 31)
                if is_hit:
                    matches.append({
                        "exact_sha256": exact,
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                        "pdq_distance": pdq_dist,
                        "previous_label": r["label"],
                        "previous_claim": r["claim_preview"],
                        "previous_verdict": r["verdict"],
                        "first_seen": r["seen_at"],
                    })

            total_before = len(rows)
            now_iso = datetime.now(timezone.utc).isoformat()[:19]
            conn.execute(
                """
                INSERT OR IGNORE INTO media_hashes
                (sha256, ahash, dhash, phash, whash, pdq, label, claim_preview, verdict, seen_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hashes["sha256"], hashes["ahash"], hashes["dhash"], hashes["phash"],
                    hashes["whash"], hashes.get("pdq"), (label or "")[:120],
                    (claim_preview or "")[:200], (verdict or "PENDING")[:40], now_iso,
                ),
            )
            conn.commit()

        matches.sort(key=lambda m: (0 if m["exact_sha256"] else 1, m["phash_distance"] if m["phash_distance"] is not None else 99))
        return {
            "vault_size": total_before,
            "recycled_hit": len(matches) > 0,
            "matches": matches[:5],
            "note": (
                f"Matched {len(matches)} previously indexed image(s) by cryptographic or perceptual hash."
                if matches
                else "Indexed in local SQLite vault; future cropped or re-compressed copies will trigger a recycled-media alert."
            ),
        }


# ---------------------------------------------------------------------------
# 5. Copy-Move Forgery Block-Matching Detector (pure NumPy + Pillow)
# ---------------------------------------------------------------------------

def detect_copy_move_forgery(image_path, size=256, block=16, stride=8):
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        rgb = Image.open(image_path).convert("RGB").resize((size, size), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0

        feats = []
        coords = []
        half = block // 2
        for y in range(0, size - block + 1, stride):
            for x in range(0, size - block + 1, stride):
                patch = gray[y:y + block, x:x + block]
                sd = float(np.std(patch))
                if sd < 0.045:  # skip flat sky/walls
                    continue
                q1 = float(np.mean(patch[:half, :half]))
                q2 = float(np.mean(patch[:half, half:]))
                q3 = float(np.mean(patch[half:, :half]))
                q4 = float(np.mean(patch[half:, half:]))
                gx = float(np.mean(np.abs(np.diff(patch, axis=1))))
                gy = float(np.mean(np.abs(np.diff(patch, axis=0))))
                feats.append((float(np.mean(patch)), sd, q1, q2, q3, q4, gx, gy))
                coords.append((x, y))

        if len(feats) < 10:
            return {"pairs_found": 0, "copy_move_risk": 0.0, "overlay_png_b64": None, "note": "Insufficient textured blocks for copy-move analysis."}

        f_arr = np.asarray(feats, dtype=np.float32)
        c_arr = np.asarray(coords, dtype=np.int32)
        # Lexicographic sort on quantized features (classic Fridrich-style fast candidate pruning)
        quant = np.round(f_arr * 28.0).astype(np.int32)
        order = np.lexsort(quant.T[::-1])
        f_sorted = f_arr[order]
        c_sorted = c_arr[order]

        shift_buckets = {}
        window = 10
        n = len(order)
        for i in range(n):
            end = min(n, i + window)
            for j in range(i + 1, end):
                if float(np.linalg.norm(f_sorted[i] - f_sorted[j])) > 0.032:
                    continue
                dx = int(c_sorted[j, 0] - c_sorted[i, 0])
                dy = int(c_sorted[j, 1] - c_sorted[i, 1])
                if dx * dx + dy * dy < 32 * 32:  # ignore adjacent overlap
                    continue
                if dx < 0 or (dx == 0 and dy < 0):
                    dx, dy = -dx, -dy
                b_key = (round(dx / 8) * 8, round(dy / 8) * 8)
                shift_buckets.setdefault(b_key, []).append((tuple(c_sorted[i].tolist()), tuple(c_sorted[j].tolist())))

        strong_clusters = [pairs for pairs in shift_buckets.values() if len(pairs) >= 4]
        strong_clusters.sort(key=len, reverse=True)
        matched_pairs = [p for cl in strong_clusters[:3] for p in cl[:24]]

        risk = float(np.clip((len(matched_pairs) - 3) / 14.0, 0.0, 1.0)) if strong_clusters else 0.0
        overlay_b64 = None
        if matched_pairs:
            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            for (x1, y1), (x2, y2) in matched_pairs[:30]:
                cx1, cy1 = x1 + half, y1 + half
                cx2, cy2 = x2 + half, y2 + half
                draw.rectangle((x1, y1, x1 + block, y1 + block), outline=(184, 15, 29), width=1)
                draw.rectangle((x2, y2, x2 + block, y2 + block), outline=(27, 94, 58), width=1)
                draw.line([(cx1, cy1), (cx2, cy2)], fill=(184, 15, 29), width=1)
            canvas = Image.new("RGB", (size * 2, size), (248, 246, 242))
            canvas.paste(rgb, (0, 0))
            canvas.paste(vis, (size, 0))
            overlay_b64 = _to_b64_png(canvas)

        return {
            "clusters_found": len(strong_clusters),
            "pairs_found": len(matched_pairs),
            "copy_move_risk": round(risk, 3),
            "overlay_png_b64": overlay_b64,
            "caveat": "Periodic textures (windows, tiles, fences, repeated logos) can occasionally create parallel shift vectors on authentic photos.",
        }
    except Exception:
        return None


def analyze_provenance_bundle(file_path, is_image=True, claim_preview="", label="", verdict="PENDING"):
    c2pa_res = verify_c2pa_credentials(file_path)
    meta_res = inspect_file_metadata(file_path) if is_image else None
    hashes = compute_perceptual_hashes(file_path) if is_image else None
    vault_res = check_and_record_vault(hashes, label=label, claim_preview=claim_preview, verdict=verdict) if hashes else None
    copy_move = detect_copy_move_forgery(file_path) if is_image else None
    return {
        "c2pa": c2pa_res,
        "metadata": meta_res,
        "hashes": hashes,
        "vault": vault_res,
        "copy_move": copy_move,
    }
