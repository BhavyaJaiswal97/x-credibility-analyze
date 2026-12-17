import os
import re
import threading

import numpy as np

from src.dl_modules import _nli_batch

try:
    import librosa
except Exception:
    librosa = None

_whisper_model = None
_text_emo_pipe = None
_audio_emo_pipe = None
_lock = threading.Lock()

PERSUASION_SPECS = [
    (
        "fear_appeal",
        "This text tries to provoke fear, panic, or existential threat.",
        "Fear / Threat Framing",
        "Strong fear reduces careful verification and pushes fast sharing.",
        "Is the threat quantified with verifiable dates, numbers, and an official source?",
    ),
    (
        "scapegoating_villain",
        "This text blames a specific group or enemy as a villain, traitor, or deceiver while portraying another side as innocent victims.",
        "Hero / Villain Scapegoating",
        "Framing complex events as pure villains vs. victims activates tribal bias.",
        "Does an independent source present evidence for both motives and actions?",
    ),
    (
        "false_dichotomy",
        "This text forces an extreme either-or choice and ignores realistic middle-ground options.",
        "False Dilemma (Either-Or)",
        "Cutting off nuance pressures viewers into accepting an extreme conclusion.",
        "What realistic third option or compromise is being left out here?",
    ),
    (
        "conspiracy_deflection",
        "This text claims mainstream sources are hiding the truth or shifts blame to a secret plot.",
        "Conspiracy / Cover-Up Framing",
        "Preemptively discrediting evidence makes claims immune to correction.",
        "What concrete evidence would actually disprove this claim if it were wrong?",
    ),
    (
        "false_authority_bandwagon",
        "This text cites vague unnamed experts or claims everyone already knows something is true.",
        "Vague Authority / Bandwagon",
        "Social proof and unnamed experts mimic credibility without accountability.",
        "Which named person, published study, or document actually made this statement?",
    ),
    (
        "ad_hominem_whataboutism",
        "This text attacks a person's character or distracts with an unrelated accusation instead of answering the fact.",
        "Personal Attack / Deflection",
        "Attacking the messenger diverts attention away from checking the factual claim.",
        "Setting aside who said it, is the core factual statement independently true?",
    ),
]

SENSORY_WORDS = re.compile(
    r"\b(saw|heard|smelled|felt|tasted|shouted|whispered|bright|dark|red|blue|loud|"
    r"cold|hot|smell|smoke|blood|glass|metal|voice|scream|echo|flash|sound)\b", re.I
)
SPATIAL_WORDS = re.compile(
    r"\b(inside|outside|behind|beside|above|below|across|near|north|south|east|west|"
    r"street|road|bridge|building|airport|station|room|floor|border|campus|hall)\b", re.I
)
TEMPORAL_WORDS = re.compile(
    r"\b(today|yesterday|tomorrow|morning|afternoon|evening|night|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|"
    r"june|july|august|september|october|november|december|am|pm|clock|minute|hour)\b", re.I
)
HEDGE_WORDS = re.compile(
    r"\b(maybe|perhaps|supposedly|allegedly|apparently|basically|somehow|sort of|"
    r"kind of|i think|i guess|i believe|probably|might be|could be|rumor|rumour|"
    r"heard that|they say|everyone knows|obviously|literally)\b", re.I
)
FILLER_WORDS = re.compile(r"\b(um+|uh+|er+|ah+|like|you know|i mean|actually)\b", re.I)

TEXT_TO_CANON_EMO = {
    "anger": "anger",
    "disgust": "anger",
    "fear": "anger",
    "joy": "joy",
    "surprise": "joy",
    "sadness": "sadness",
    "neutral": "neutral",
}
AUDIO_TO_CANON_EMO = {
    "ang": "anger",
    "hap": "joy",
    "sad": "sadness",
    "neu": "neutral",
}


def transcribe_with_segments(audio_path):
    global _whisper_model
    if not audio_path or not os.path.isfile(audio_path):
        return {"text": "", "segments": []}
    with _lock:
        if _whisper_model is None:
            import whisper
            _whisper_model = whisper.load_model(os.getenv("WHISPER_MODEL", "tiny"))
        res = _whisper_model.transcribe(audio_path, fp16=False)
    segs = [
        {
            "start": round(float(s.get("start", 0.0)), 2),
            "end": round(float(s.get("end", 0.0)), 2),
            "text": (s.get("text") or "").strip(),
            "no_speech_prob": round(float(s.get("no_speech_prob", 0.0)), 3),
        }
        for s in (res.get("segments") or [])
    ]
    return {"text": (res.get("text") or "").strip(), "segments": segs}


def _get_affect_pipes():
    global _text_emo_pipe, _audio_emo_pipe
    if os.getenv("ENABLE_AFFECT_MODELS", "0") != "1":
        return None, None
    with _lock:
        from transformers import pipeline
        if _text_emo_pipe is None:
            _text_emo_pipe = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
            )
        if _audio_emo_pipe is None:
            _audio_emo_pipe = pipeline(
                "audio-classification",
                model="superb/wav2vec2-base-superb-er",
                top_k=None,
            )
    return _text_emo_pipe, _audio_emo_pipe


def reality_monitoring_profile(text):
    t = (text or "").strip()
    words = re.findall(r"[A-Za-z0-9']+", t)
    n = max(len(words), 1)
    sensory = len(SENSORY_WORDS.findall(t))
    spatial = len(SPATIAL_WORDS.findall(t))
    temporal = len(TEMPORAL_WORDS.findall(t))
    numbers = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", t))
    hedges = len(HEDGE_WORDS.findall(t))
    fillers = len(FILLER_WORDS.findall(t))

    concrete = sensory + spatial + temporal + numbers
    detail_density = concrete / n
    hedge_density = hedges / n
    specificity = float(np.clip(detail_density * 4.5 - hedge_density * 2.5 + 0.35, 0.0, 1.0))

    label = "HIGH_DETAIL" if specificity >= 0.65 else ("MODERATE_DETAIL" if specificity >= 0.38 else "LOW_OR_VAGUE")
    return {
        "word_count": len(words),
        "concrete_cues": {
            "sensory": sensory,
            "spatial": spatial,
            "temporal": temporal,
            "numeric": numbers,
        },
        "hedging_count": hedges,
        "filler_count": fillers,
        "specificity_score": round(specificity, 3),
        "specificity_label": label,
        "science_note": "Reality Monitoring meta-analyses find only a moderate average gap (d ~ 0.54) in detail richness between perceived and imagined accounts; treat this as context, never a lie detector.",
    }


def prosody_and_pacing(wav_path, segments):
    out = {
        "duration_s": None,
        "words_per_sec": None,
        "pause_ratio": None,
        "pitch_std_hz": None,
        "energy_cv": None,
    }
    if segments:
        dur = max(s["end"] for s in segments) - min(s["start"] for s in segments)
        if dur > 0.5:
            speech_t = sum(max(0.0, s["end"] - s["start"]) for s in segments)
            total_w = sum(len(s["text"].split()) for s in segments)
            out["duration_s"] = round(dur, 2)
            out["words_per_sec"] = round(total_w / dur, 2)
            out["pause_ratio"] = round(max(0.0, min(1.0, (dur - speech_t) / dur)), 3)

    if wav_path and os.path.isfile(wav_path) and librosa is not None:
        try:
            y, sr = librosa.load(wav_path, sr=16000, duration=30.0)
            if y is not None and len(y) > 3200:
                rms = librosa.feature.rms(y=y)[0]
                if float(np.mean(rms)) > 1e-5:
                    out["energy_cv"] = round(float(np.std(rms) / np.mean(rms)), 3)
                f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
                voiced = f0[(f0 > 70) & (f0 < 380) & np.isfinite(f0)]
                if len(voiced) > 10:
                    out["pitch_std_hz"] = round(float(np.std(voiced)), 1)
        except Exception:
            pass
    return out


def persuasion_and_prebunking(text, nli_pipe):
    sample = (text or "").strip()[:550]
    if not sample or nli_pipe is None:
        return {"techniques": [], "prebunking_cards": []}
    pairs = [(sample, hyp) for _, hyp, _, _, _ in PERSUASION_SPECS]
    probs3, _, _, ent_idx, _ = _nli_batch(nli_pipe, pairs)

    techniques = []
    cards = []
    for (key, _, label, psych, question), p3 in zip(PERSUASION_SPECS, probs3):
        score = round(float(p3[ent_idx]), 3)
        techniques.append({"id": key, "label": label, "score": score, "triggered": score >= 0.58})
        if score >= 0.58:
            cards.append({
                "id": key,
                "label": label,
                "score": score,
                "psychology": psych,
                "check_question": question,
            })
    techniques.sort(key=lambda x: x["score"], reverse=True)
    cards.sort(key=lambda x: x["score"], reverse=True)
    return {
        "techniques": techniques,
        "prebunking_cards": cards[:3],
        "note": "Inoculation-style cues highlight rhetorical tactics, not factual falsity on their own. Legitimate news can also discuss fear or conflict.",
    }


def affect_congruence(text, wav_path):
    t_pipe, a_pipe = _get_affect_pipes()
    if t_pipe is None or a_pipe is None or not text or not wav_path or not os.path.isfile(wav_path):
        return {"enabled": False, "note": "Set ENABLE_AFFECT_MODELS=1 to download and compare DistilRoBERTa text emotion vs. Wav2Vec2 speech emotion."}
    if librosa is None:
        return None
    try:
        t_raw = t_pipe(text[:450])[0]
        t_top = max(t_raw, key=lambda x: x["score"])
        t_canon = TEXT_TO_CANON_EMO.get(t_top["label"].lower(), "neutral")

        y, sr = librosa.load(wav_path, sr=16000, duration=20.0)
        if y is None or len(y) < 3200:
            return None
        a_raw = a_pipe({"raw": y, "sampling_rate": sr})
        a_top = max(a_raw, key=lambda x: x["score"])
        a_canon = AUDIO_TO_CANON_EMO.get(a_top["label"].lower(), "neutral")

        mismatch = (t_canon != a_canon) and (t_canon != "neutral") and (a_canon != "neutral")
        return {
            "enabled": True,
            "text_emotion": t_top["label"],
            "text_conf": round(float(t_top["score"]), 3),
            "voice_emotion": a_top["label"],
            "voice_conf": round(float(a_top["score"]), 3),
            "congruent": not mismatch,
            "incongruence_alert": mismatch,
            "note": "Contrasts lexical emotion with vocal tone (can reflect sarcasm, staged delivery, or AI dubbing).",
        }
    except Exception:
        return {"enabled": False, "note": "Affect model inference failed or skipped."}


def analyze_interaction_psychology(text, nli_pipe, wav_path=None, segments=None, kinematics=None):
    rm = reality_monitoring_profile(text)
    persuasion = persuasion_and_prebunking(text, nli_pipe)
    prosody = prosody_and_pacing(wav_path, segments or []) if (wav_path or segments) else None
    affect = affect_congruence(text, wav_path) if wav_path else None

    interaction_flags = []
    if kinematics:
        ls = kinematics.get("lip_sync")
        if ls and ls.get("desync_alert"):
            interaction_flags.append(f"Audio–lip movement offset detected (~{ls['estimated_lag_ms']} ms lag, corr {ls['zero_lag_corr']}).")
        bm = kinematics.get("blink_metrics")
        if bm and bm.get("asymmetry_alert"):
            interaction_flags.append(f"Unusual left–right blink asymmetry ({bm['mean_asymmetry']}).")
        hv = kinematics.get("head_pose_vel_p95_deg")
        if hv is not None and hv > 25.0:
            interaction_flags.append(f"Sharp head-pose rotation spike ({hv} deg/frame 95th percentile).")
    if prosody and prosody.get("words_per_sec") and prosody["words_per_sec"] > 3.8:
        interaction_flags.append(f"Very rapid speech pacing ({prosody['words_per_sec']} words/sec), which increases cognitive pressure on listeners.")
    if affect and affect.get("incongruence_alert"):
        interaction_flags.append(
            f"Text–voice emotion mismatch: words sound '{affect['text_emotion']}' while voice sounds '{affect['voice_emotion']}'."
        )

    return {
        "reality_monitoring": rm,
        "prosody": prosody,
        "affect_congruence": affect,
        "persuasion_radar": persuasion,
        "interaction_flags": interaction_flags,
        "myth_buster_note": "Science check: This dashboard intentionally does NOT score gaze aversion, fidgeting, or micro-expressions as 'lies' because psychological research shows no universal Pinocchio's-nose cue.",
    }
