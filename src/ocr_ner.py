import os
import re
import threading

import numpy as np
from PIL import Image

_ocr_reader = None
_ner_pipe = None
_lock = threading.Lock()


def _get_ocr_reader():
    global _ocr_reader
    if os.getenv("ENABLE_OCR", "0") != "1":
        return None
    if _ocr_reader is None:
        with _lock:
            if _ocr_reader is None:
                import easyocr
                _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader


def _get_ner_pipe():
    global _ner_pipe
    if os.getenv("ENABLE_NER", "0") != "1":
        return None
    if _ner_pipe is None:
        with _lock:
            if _ner_pipe is None:
                from transformers import pipeline
                _ner_pipe = pipeline(
                    "ner",
                    model=os.getenv("NER_MODEL", "dslim/bert-base-NER"),
                    aggregation_strategy="simple",
                )
    return _ner_pipe


def extract_ocr_and_chyron(image_paths, is_video=False):
    reader = _get_ocr_reader()
    if reader is None:
        return None
    paths = [p for p in (image_paths or []) if p and os.path.isfile(p)][:3]
    if not paths:
        return None
    lines = []
    confs = []
    seen = set()
    try:
        for p in paths:
            img = Image.open(p).convert("RGB")
            if is_video:
                w, h = img.size
                img = img.crop((0, int(h * 0.68), w, h))
            arr = np.asarray(img)
            results = reader.readtext(arr, detail=1, paragraph=True)
            for item in results:
                txt = re.sub(r"\s+", " ", str(item[1] if len(item) >= 2 else "")).strip()
                conf = float(item[2]) if len(item) >= 3 else 0.5
                if len(txt) < 4:
                    continue
                norm = txt.lower()
                if norm in seen:
                    continue
                seen.add(norm)
                lines.append(txt)
                confs.append(conf)
        if not lines:
            return {"enabled": True, "text": "", "lines": [], "confidence": None, "source": "video_chyron" if is_video else "image_ocr"}
        return {
            "enabled": True,
            "text": " ".join(lines)[:600],
            "lines": lines[:8],
            "confidence": round(float(np.mean(confs)), 3) if confs else None,
            "source": "video_chyron" if is_video else "image_ocr",
        }
    except Exception:
        return None


def build_entity_verification_matrix(claim_text, bundle):
    ner = _get_ner_pipe()
    if ner is None or not (claim_text or "").strip():
        return None
    try:
        raw = ner(claim_text[:500])
        ents = {}
        for r in raw or []:
            word = re.sub(r"\s+", " ", str(r.get("word", "")).replace("##", "")).strip()
            group = str(r.get("entity_group", "MISC"))
            score = float(r.get("score", 0.0))
            if len(word) < 2:
                continue
            k = word.lower()
            if k not in ents or score > ents[k]["score"]:
                ents[k] = {"entity": word, "type": group, "score": round(score, 3)}
        if not ents:
            return None

        rows = []
        for meta in list(ents.values())[:12]:
            pat = re.compile(rf"\b{re.escape(meta['entity'])}\b", re.I)
            sup_srcs = {x.get("source", "") for x in bundle.get("supporting", []) if pat.search(f"{x.get('title', '')} {x.get('quote', '')}")}
            con_srcs = {x.get("source", "") for x in bundle.get("contradicting", []) if pat.search(f"{x.get('title', '')} {x.get('quote', '')}")}
            ctx_srcs = {x.get("source", "") for x in bundle.get("context", []) if pat.search(f"{x.get('title', '')} {x.get('quote', '')}")}
            if sup_srcs and not con_srcs:
                status = "CORROBORATED"
            elif con_srcs and not sup_srcs:
                status = "CONTESTED"
            elif sup_srcs and con_srcs:
                status = "DISPUTED"
            elif ctx_srcs:
                status = "MENTIONED_IN_CONTEXT"
            else:
                status = "UNSEEN_IN_SOURCES"
            rows.append({
                "entity": meta["entity"],
                "type": meta["type"],
                "ner_conf": meta["score"],
                "supporting_count": len(sup_srcs),
                "contradicting_count": len(con_srcs),
                "context_count": len(ctx_srcs),
                "status": status,
            })

        return {
            "enabled": True,
            "model": os.getenv("NER_MODEL", "dslim/bert-base-NER"),
            "entities": rows,
        }
    except Exception:
        return None
