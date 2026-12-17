import math
import os
import re
import threading

import numpy as np
import torch

_model = None
_tok = None
_lock = threading.Lock()


def _get_lm():
    global _model, _tok
    if os.getenv("ENABLE_AI_TEXT_DETECT", "0") != "1":
        return None, None
    if _model is None:
        with _lock:
            if _model is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                model_id = os.getenv("AI_DETECT_MODEL", "distilbert/distilgpt2")
                _tok = AutoTokenizer.from_pretrained(model_id)
                _model = AutoModelForCausalLM.from_pretrained(model_id)
                _model.eval()
    return _model, _tok


def detect_ai_text_curvature(text):
    sample = (text or "").strip()
    if not sample:
        return None
    model, tok = _get_lm()
    if model is None or tok is None:
        return {"enabled": False, "note": "Set ENABLE_AI_TEXT_DETECT=1 to run single-pass Fast-DetectGPT curvature scoring via distilgpt2."}

    enc = tok(sample, return_tensors="pt", truncation=True, max_length=512)
    ids = enc["input_ids"]
    n_tok = int(ids.shape[1])
    if n_tok < 25:
        return {
            "enabled": True,
            "sufficient_length": False,
            "tokens_analyzed": n_tok,
            "note": "Text is shorter than 25 tokens; zero-shot curvature detectors are unreliable on short headlines or captions.",
        }

    with torch.no_grad():
        logits = model(input_ids=ids).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = ids[:, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    probs = torch.exp(log_probs)

    ll = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    mu = (probs * log_probs).sum(dim=-1)
    var = (probs * (log_probs - mu.unsqueeze(-1)) ** 2).sum(dim=-1)

    curvature = float(((ll - mu).sum() / torch.sqrt(var.sum().clamp(min=1e-8))).item())
    ppl = float(torch.exp((-ll.mean()).clamp(max=20.0)).item())

    sents = [len(s.split()) for s in re.split(r"[.!?]+", sample) if len(s.split()) >= 3]
    burstiness = float(np.std(sents) / (np.mean(sents) + 1e-6)) if len(sents) >= 2 else None
    heuristic_ai_prob = 1.0 / (1.0 + math.exp(-(curvature - 1.1) / 0.8))

    return {
        "enabled": True,
        "sufficient_length": True,
        "model": os.getenv("AI_DETECT_MODEL", "distilbert/distilgpt2"),
        "tokens_analyzed": n_tok,
        "curvature_zscore": round(curvature, 3),
        "perplexity": round(ppl, 2),
        "sentence_burstiness": round(burstiness, 3) if burstiness is not None else None,
        "heuristic_ai_prob": round(heuristic_ai_prob, 3),
        "flag": "LIKELY_AI_DRAFTED" if curvature >= 1.9 else ("MIXED_OR_EDITED" if curvature >= 0.8 else "LIKELY_HUMAN"),
        "caveat": "Uncalibrated zero-shot proxy score; short posts, formal wire copy, and heavily edited AI drafts lower detection reliability.",
    }
