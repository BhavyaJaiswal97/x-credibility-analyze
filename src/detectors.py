import glob

import librosa
import torch
from PIL import Image
from transformers import pipeline

from src.dl_modules import (
    check_cross_modal_consistency,
    compute_spectral_forensics,
    hybrid_rerank_sentences,
    verify_with_minicheck,
)

device = 0 if torch.cuda.is_available() else -1

nli_pipe = pipeline(
    "text-classification",
    model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    device=device,
)

_video_pipe = None
_audio_pipe = None


def _get_video_pipe():
    global _video_pipe
    if _video_pipe is None:
        _video_pipe = pipeline(
            "image-classification",
            model="prithivMLmods/Deep-Fake-Detector-v2-Model",
            device=device,
        )
    return _video_pipe


def _get_audio_pipe():
    global _audio_pipe
    if _audio_pipe is None:
        _audio_pipe = pipeline(
            "audio-classification",
            model="MelodyMachine/Deepfake-audio-detection-V2",
            device=device,
        )
    return _audio_pipe


def check_claim_stance(claim_text, evidence_text):
    if not evidence_text or not claim_text:
        return {"stance": "NEUTRAL", "confidence": 0.5, "fake_prob": 0.5}
    raw = nli_pipe(
        {"text": evidence_text[:900], "text_pair": claim_text[:350]},
        truncation=True,
        max_length=256,
    )
    result = raw[0] if isinstance(raw, list) else raw
    label = result["label"].lower()
    score = float(result["score"])
    if "contradiction" in label:
        return {"stance": "CONTRADICTS", "confidence": round(score, 3), "fake_prob": score}
    if "entailment" in label:
        return {"stance": "CORROBORATES", "confidence": round(score, 3), "fake_prob": 1.0 - score}
    return {"stance": "NEUTRAL", "confidence": round(score, 3), "fake_prob": 0.5}


def select_best_evidence(claim_text, sentences, embedder, max_sentences=3):
    ranked = hybrid_rerank_sentences(claim_text, sentences, embedder, top_k=max_sentences)
    if not ranked:
        return {
            "quote": "",
            "stance": "NEUTRAL",
            "confidence": 0.5,
            "fake_prob": 0.5,
            "sentence_sim": 0.0,
            "rerank_score": None,
            "evidence_method": "None",
            "secondary_check": None,
            "verifier_disagreement": False,
        }

    best = None
    for item in ranked:
        sent = item["sentence"]
        stance_info = check_claim_stance(claim_text, sent)
        cand = {
            "quote": sent,
            "stance": stance_info["stance"],
            "confidence": stance_info["confidence"],
            "fake_prob": stance_info["fake_prob"],
            "sentence_sim": item["dense_sim"],
            "rerank_score": item["rerank_score"],
            "evidence_method": item["method"],
            "secondary_check": None,
            "verifier_disagreement": False,
        }
        if best is None:
            best = cand
            continue
        best_decisive = best["stance"] != "NEUTRAL" and best["confidence"] >= 0.65
        cand_decisive = cand["stance"] != "NEUTRAL" and cand["confidence"] >= 0.65
        if cand_decisive and not best_decisive:
            best = cand
        elif cand_decisive == best_decisive:
            rel_c = cand["rerank_score"] if cand["rerank_score"] is not None else max(cand["sentence_sim"], 0.0)
            rel_b = best["rerank_score"] if best["rerank_score"] is not None else max(best["sentence_sim"], 0.0)
            if cand["confidence"] * (0.6 + 0.4 * rel_c) > best["confidence"] * (0.6 + 0.4 * rel_b):
                best = cand

    mc = verify_with_minicheck(best["quote"], claim_text)
    if mc is not None:
        best["secondary_check"] = mc
        if best["stance"] == "CORROBORATES" and not mc["supported"]:
            best["verifier_disagreement"] = True
            best["confidence"] = round(best["confidence"] * 0.72, 3)
        elif best["stance"] == "CONTRADICTS" and mc["supported"]:
            best["verifier_disagreement"] = True
            best["confidence"] = round(best["confidence"] * 0.72, 3)
        elif best["stance"] == "CORROBORATES" and mc["supported"]:
            best["confidence"] = round(min(0.99, best["confidence"] * 0.6 + mc["prob"] * 0.4), 3)
    return best


def evaluate_text_against_news(post_text, article_text):
    return check_claim_stance(post_text, article_text)["fake_prob"]


def evaluate_image_file(image_path):
    pipe = _get_video_pipe()
    img = Image.open(image_path).convert("RGB")
    preds = pipe(img)
    return float(next((p["score"] for p in preds if "fake" in p["label"].lower()), 0.0))


def evaluate_video_frames(frames_dir):
    frame_paths = sorted(glob.glob(f"{frames_dir}/*.jpg"))[:8]
    if not frame_paths:
        return None
    pipe = _get_video_pipe()
    fake_probs = []
    for fp in frame_paths:
        img = Image.open(fp).convert("RGB")
        preds = pipe(img)
        fake_score = next((p["score"] for p in preds if "fake" in p["label"].lower()), 0.0)
        fake_probs.append(float(fake_score))
    return sum(fake_probs) / len(fake_probs)


def evaluate_audio_file(audio_path):
    try:
        speech, sr = librosa.load(audio_path, sr=16000)
        if speech is None or len(speech) < 1600:
            return None
        preds = _get_audio_pipe()({"raw": speech, "sampling_rate": sr})
        return float(next((p["score"] for p in preds if "fake" in p["label"].lower()), 0.0))
    except Exception:
        return None


def analyze_visual_deep(image_paths, claim_text=""):
    paths = [p for p in (image_paths or []) if p][:4]
    if not paths:
        return None, None
    spectral = compute_spectral_forensics(paths[0])
    cross_modal = check_cross_modal_consistency(paths, claim_text)
    return spectral, cross_modal
