import glob
import os
import shutil
import subprocess
import tempfile

import tweepy
from fastapi import FastAPI, File, Form, UploadFile

from src.conformal import predict_set
from src.detectors import (
    analyze_visual_deep,
    evaluate_audio_file,
    evaluate_image_file,
    evaluate_video_frames,
    nli_pipe,
    select_best_evidence,
)
from src.video_kinematics import analyze_video_kinematics, cv2 as _cv2
from src.interaction_psych import analyze_interaction_psychology, transcribe_with_segments
from src.argcheck import evaluate_argumentation_graph
from src.rigid_dinov2 import analyze_dinov2_rigid
from src.ai_text_detect import detect_ai_text_curvature
from src.official_stats import verify_statistical_claims
from src.detectors import _get_video_pipe, _get_audio_pipe
from src.dl_modules import get_siglip
from src.xai_forensics import (
    audio_temporal_spoof_heatmap,
    classify_media_type_siglip,
    compute_ela_forensics,
    image_saliency_attribution,
    nli_template_stability,
    nli_token_attribution,
    pairwise_source_stance_matrix,
)
from src.ocr_ner import build_entity_verification_matrix, extract_ocr_and_chyron
from src.account_investigation import investigate_account
from src.provenance_vault import analyze_provenance_bundle, c2pa as _c2pa, pdqhash as _pdq
from src.proof_pipeline import run_proof_pipeline
from src.cib_network import detect_coordinated_behavior
from fastapi.responses import FileResponse, JSONResponse
from src.evidential_fusion_net import extract_feature_vectors, predict_evidential
from src.gnn_account_net import score_account_with_gat
from src.robustness_eval import run_platform_robustness_test
from src.vulnerable_bias import analyze_vulnerable_group_bias
from src.dl_modules import (
    adaptive_modality_fusion,
    analyze_claim_signals,
    bidirectional_entailment_score,
)
from src.retrieve import (
    DDGS,
    clean_social_framing,
    fetch_article_text,
    gather_and_dissect_evidence,
    is_teaser_fragment,
    split_into_claims,
    trafilatura,
    transcribe_audio,
)

app = FastAPI(title="Deep-Learning Fact-Check & Forensic Dashboard")

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN", "").strip()
GOOGLE_FACTCHECK_API_KEY = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}


def _evidence_probs(bundle):
    contra = bundle["contradicting"]
    supp = bundle["supporting"]
    fc_refuted = any(x.get("stance") == "FACT_CHECK_REFUTED" for x in contra)
    fc_verified = any(x.get("stance") == "FACT_CHECK_VERIFIED" for x in supp)

    if fc_refuted and not fc_verified:
        return {"REFUTED": 0.92, "NEUTRAL": 0.05, "SUPPORTED": 0.03}
    if fc_verified and not fc_refuted:
        return {"REFUTED": 0.03, "NEUTRAL": 0.05, "SUPPORTED": 0.92}

    c_w = sum(x["tier_weight"] * x["confidence"] for x in contra)
    s_w = sum(x["tier_weight"] * x["confidence"] for x in supp)
    n_w = max(0.35, 0.25 * len(bundle.get("context", []))) if (c_w + s_w) > 0 else 2.0
    total = c_w + s_w + n_w
    return {"REFUTED": c_w / total, "NEUTRAL": n_w / total, "SUPPORTED": s_w / total}


def _asymmetric_dcf_risk(bundle, arg_res, beta=1.90):
    contra = arg_res['dedup_contradicting'] if arg_res else bundle.get('contradicting', [])
    supp = arg_res['dedup_supporting'] if arg_res else bundle.get('supporting', [])
    c_w = sum(x.get('tier_weight', 0.85) * x.get('confidence', 0.5) for x in contra)
    s_w = sum(x.get('tier_weight', 0.85) * x.get('confidence', 0.5) for x in supp)
    if c_w + s_w == 0:
        return None
    return c_w >= beta * max(s_w, 0.35)


def _score_evidence_bucket(bundle):
    contra = bundle["contradicting"]
    supp = bundle["supporting"]
    fc_refuted = any(x.get("stance") == "FACT_CHECK_REFUTED" for x in contra)
    fc_verified = any(x.get("stance") == "FACT_CHECK_VERIFIED" for x in supp)

    if fc_refuted and not fc_verified:
        return 12.0, "FALSE_CLAIM", "HIGH_RISK_DISINFO"
    if fc_verified and not fc_refuted:
        return 92.0, "VERIFIED", "TRUSTED"

    c_weight = sum(x["tier_weight"] * x["confidence"] for x in contra)
    s_weight = sum(x["tier_weight"] * x["confidence"] for x in supp)
    total = c_weight + s_weight

    if total == 0:
        return 50.0, "UNVERIFIED", "INSUFFICIENT_EVIDENCE"

    score = round((s_weight / total) * 100.0, 1)
    if contra and not supp:
        top_conf = max(x["confidence"] for x in contra)
        return round(max(8.0, (1.0 - top_conf) * 45.0), 1), "CONTRADICTED", "HIGH_RISK_DISINFO"
    if supp and not contra:
        top_conf = max(x["confidence"] for x in supp)
        return round(min(96.0, 62.0 + top_conf * 32.0), 1), "LIKELY_REAL", "TRUSTED"
    if score >= 70:
        return score, "LIKELY_REAL", "TRUSTED"
    if score <= 35:
        return score, "CONTRADICTED", "HIGH_RISK_DISINFO"
    return score, "DISPUTED", "MIXED_EVIDENCE"


def _build_reasoning(bundle, teaser_flag, claim_intel, conformal_info, cross_modal, spectral):
    reasons = []
    if teaser_flag:
        reasons.append("Input looks like a post caption or video teaser without a concrete falsifiable assertion.")
    if claim_intel and not claim_intel["is_checkworthy"]:
        reasons.append(
            f"Zero-shot check-worthiness gate flagged low verifiability ({int(claim_intel['checkworthy_prob'] * 100)}%)."
        )
    if claim_intel and claim_intel["active_manipulation_cues"]:
        cues = ", ".join(c.replace("_", " ") for c in claim_intel["active_manipulation_cues"])
        reasons.append(f"Framing analysis detected manipulation cues: {cues}.")

    contra = bundle["contradicting"]
    supp = bundle["supporting"]
    if contra:
        fc_hits = [c for c in contra if c.get("fact_check_rating")]
        if fc_hits:
            reasons.append(
                f"{len(fc_hits)} dedicated fact-check(s) refuted this claim "
                f"(top rating: '{fc_hits[0]['fact_check_rating']}' by {fc_hits[0]['source']})."
            )
        else:
            reasons.append(
                f"{len(contra)} relevant source(s) contained contradicting passages "
                f"(strongest: {contra[0]['source']} at {int(contra[0]['confidence'] * 100)}% confidence)."
            )
        for c in contra:
            for d in c.get("discrepancies", []):
                reasons.append(f"{c['source']}: {d}")
    if supp:
        reasons.append(
            f"{len(supp)} relevant source(s) corroborated this claim "
            f"(strongest: {supp[0]['source']})."
        )
    if not contra and not supp and not teaser_flag:
        reasons.append("No recent, entity-matched source clearly proved or disproved this claim.")
    if conformal_info and conformal_info["abstain_recommended"]:
        tag = "calibrated conformal set" if conformal_info["calibrated"] else "heuristic uncertainty set"
        reasons.append(
            f"Abstention recommended: {tag} is {conformal_info['prediction_set']} "
            f"(entropy {conformal_info['normalized_entropy']})."
        )
    if cross_modal:
        align = cross_modal.get("image_text_alignment")
        if align and align.get("out_of_context_risk"):
            reasons.append("Cross-modal SigLIP check flagged potential out-of-context image/caption mismatch.")
        temp = cross_modal.get("temporal_consistency")
        if temp and temp.get("splice_alert"):
            reasons.append(
                f"Temporal keyframe similarity dipped to {temp['min_frame_similarity']}, indicating a sharp visual cut or splice."
            )
    if spectral and spectral["heuristic_spectral_score"] >= 0.60:
        reasons.append(
            f"Frequency-domain FFT/DWT residual analysis flagged elevated anomaly score ({spectral['heuristic_spectral_score']})."
        )
    if bundle["rejected"]:
        reasons.append(f"Filtered out {len(bundle['rejected'])} low-relevance or stale article(s).")
    return reasons


def _corroborated_event_sources(bundle):
    seen = set()
    hits = []
    for item in bundle.get("context", []):
        if item.get("source_tier") not in ("PRIMARY_OFFICIAL", "MAJOR_OUTLET"):
            continue
        age = item.get("age_days")
        if age is not None and age > 14:
            continue
        if item.get("similarity", 0.0) < 0.50:
            continue
        src = (item.get("source") or "").strip().lower()
        if not src or src in seen:
            continue
        seen.add(src)
        hits.append(item)
    return hits


def _fetch_op_posts(username, manual_posts_text, max_posts=5):
    handle = (username or "").strip().lstrip("@")
    manual_lines = [line.strip() for line in (manual_posts_text or "").splitlines() if line.strip()][:max_posts]

    if manual_lines:
        return {
            "username": handle or "manual_input",
            "source": "manual",
            "note": f"Analyzed {len(manual_lines)} manually pasted post(s).",
            "posts": [{"id": str(i + 1), "text": txt} for i, txt in enumerate(manual_lines)],
        }
    if not handle:
        return None
    if not X_BEARER_TOKEN:
        return {
            "username": handle,
            "source": "unavailable",
            "note": "No X_BEARER_TOKEN set. Paste OP's recent posts in the box to score the account for free.",
            "posts": [],
        }
    try:
        client = tweepy.Client(bearer_token=X_BEARER_TOKEN, wait_on_rate_limit=False)
        user_res = client.get_user(username=handle, user_fields=["created_at", "public_metrics"])
        if not user_res.data:
            return {"username": handle, "source": "x_api", "note": f"Account @{handle} not found.", "posts": []}
        tweets_res = client.get_users_tweets(
            id=user_res.data.id,
            max_results=max(5, min(max_posts, 10)),
            exclude=["retweets"],
        )
        tweets = tweets_res.data or []
        return {
            "username": handle,
            "source": "x_api",
            "note": f"Fetched {len(tweets)} recent post(s) via X API.",
            "posts": [{"id": str(t.id), "text": t.text} for t in tweets[:max_posts]],
        }
    except Exception as exc:
        return {"username": handle, "source": "x_api_error", "note": f"X API failed ({exc}). Paste posts manually.", "posts": []}


def _process_uploaded_media(upload_file: UploadFile, work_dir: str, reference_text: str):
    orig_name = upload_file.filename or "upload"
    ext = os.path.splitext(orig_name)[1].lower()
    saved_path = os.path.join(work_dir, f"input{ext}")
    with open(saved_path, "wb") as out:
        shutil.copyfileobj(upload_file.file, out)

    kinematics = None
    segments = []
    prosody_wav = None
    result = {
        "filename": orig_name,
        "media_type": "unknown",
        "video_fake_prob": None,
        "audio_fake_prob": None,
        "image_fake_prob": None,
        "transcript": "",
        "warning": None,
    }
    spectral = None
    cross_modal = None
    frame_paths = []

    if ext in IMAGE_EXTS:
        result["media_type"] = "image"
        result["image_fake_prob"] = round(evaluate_image_file(saved_path), 3)
        result["robustness_test"] = run_platform_robustness_test(saved_path, evaluate_image_file)
        result["provenance"] = analyze_provenance_bundle(saved_path, is_image=True, claim_preview=reference_text, label=orig_name)
        result["saliency_xai"] = image_saliency_attribution(saved_path, _get_video_pipe())
        result["ela_forensics"] = compute_ela_forensics(saved_path)
        result["siglip_media_type"] = classify_media_type_siglip(saved_path, get_siglip)
        ocr_res = extract_ocr_and_chyron([saved_path], is_video=False)
        if ocr_res:
            result["ocr_extraction"] = ocr_res
            result["ocr_text"] = ocr_res.get("text", "")
        frame_paths = [saved_path]
        spectral, cross_modal = analyze_visual_deep(frame_paths, reference_text)
        d_res = analyze_dinov2_rigid(saved_path)
        if d_res:
            spectral = dict(spectral or {})
            spectral['dinov2_rigid'] = d_res
        return result, spectral, cross_modal, None, [], None

    if ext not in VIDEO_EXTS and ext not in AUDIO_EXTS:
        result["warning"] = f"Unsupported media format: {ext or 'unknown'}."
        return result, None, None, None, [], None
    if not shutil.which("ffmpeg"):
        result["warning"] = "ffmpeg is missing. Run: apt update && apt install -y ffmpeg"
        return result, None, None, None, [], None

    wav_path = os.path.join(work_dir, "audio.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", saved_path, "-vn", "-ar", "16000", "-ac", "1", wav_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000:
        a_prob = evaluate_audio_file(wav_path)
        if a_prob is not None:
            result["audio_fake_prob"] = round(a_prob, 3)
            result["audio_spoof_timeline"] = audio_temporal_spoof_heatmap(wav_path, _get_audio_pipe())
        seg_res = transcribe_with_segments(wav_path)
        result["transcript"] = seg_res["text"]
        segments = seg_res["segments"]
        prosody_wav = wav_path

    if ext in VIDEO_EXTS:
        result["media_type"] = "video"
        frames_dir = os.path.join(work_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", saved_path, "-vf", "fps=1", "-frames:v", "8", f"{frames_dir}/frame_%03d.jpg"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        v_prob = evaluate_video_frames(frames_dir)
        if v_prob is not None:
            result["video_fake_prob"] = round(v_prob, 3)
        frame_paths = sorted(glob.glob(f"{frames_dir}/*.jpg"))[:4]
        if frame_paths:
            result["robustness_test"] = run_platform_robustness_test(frame_paths[0], evaluate_image_file)
        if frame_paths:
            result["provenance"] = analyze_provenance_bundle(frame_paths[0], is_image=True, claim_preview=reference_text, label=orig_name)
        if frame_paths:
            result["saliency_xai"] = image_saliency_attribution(frame_paths[0], _get_video_pipe())
            result["ela_forensics"] = compute_ela_forensics(frame_paths[0])
            result["siglip_media_type"] = classify_media_type_siglip(frame_paths[0], get_siglip)
            ocr_res = extract_ocr_and_chyron(frame_paths[:3], is_video=True)
            if ocr_res:
                result["ocr_extraction"] = ocr_res
                result["ocr_text"] = ocr_res.get("text", "")
        siglip_text = " ".join(p for p in [reference_text, result["transcript"][:200]] if p).strip()
        spectral, cross_modal = analyze_visual_deep(frame_paths, siglip_text)
        if frame_paths:
            d_res = analyze_dinov2_rigid(frame_paths[0])
            if d_res:
                spectral = dict(spectral or {})
                spectral['dinov2_rigid'] = d_res
        kinematics = analyze_video_kinematics(saved_path, wav_path if os.path.exists(wav_path) else None)
    else:
        result["media_type"] = "audio"

    return result, spectral, cross_modal, kinematics, segments, prosody_wav


@app.get("/")
def serve_dashboard():
    return FileResponse("static/index.html")


@app.get("/api/status")
def api_status():
    return {
        "newsapi_configured": bool(NEWS_API_KEY),
        "factcheck_api_configured": bool(GOOGLE_FACTCHECK_API_KEY),
        "x_api_configured": bool(X_BEARER_TOKEN),
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "trafilatura_available": trafilatura is not None,
        "ddgs_available": DDGS is not None,
        "reranker_enabled": os.getenv("ENABLE_RERANKER", "1") == "1",
        "siglip_enabled": os.getenv("ENABLE_SIGLIP", "1") == "1",
        "minicheck_enabled": os.getenv("ENABLE_MINICHECK", "0") == "1",
        "argcheck_enabled": True,
        "vulnerable_bias_enabled": True,
        "bias_models_enabled": os.getenv("ENABLE_BIAS_MODELS", "0") == "1",
        "evidential_net_enabled": os.path.isfile(os.path.expanduser("~/x-credibility-analyzer/models/evicrossmodal_best.pt")),
        "gat_account_enabled": os.path.isfile(os.path.expanduser("~/x-credibility-analyzer/models/gat_account_best.pt")),
        "robustness_test_enabled": True,
        "provenance_vault_enabled": True,
        "c2pa_library_available": _c2pa is not None,
        "pdq_available": _pdq is not None,
        "proof_pipeline_enabled": True,
        "cib_network_enabled": True,
        "account_graph_enabled": True,
        "xai_saliency_enabled": True,
        "ela_enabled": True,
        "audio_timeline_enabled": True,
        "ocr_enabled": os.getenv("ENABLE_OCR", "0") == "1",
        "ner_enabled": os.getenv("ENABLE_NER", "0") == "1",
        "official_stats_enabled": True,
        "mospi_token_configured": bool(os.getenv("MOSPI_API_TOKEN", "").strip()),
        "dinov2_enabled": os.getenv("ENABLE_DINOV2", "0") == "1",
        "ai_text_detect_enabled": os.getenv("ENABLE_AI_TEXT_DETECT", "0") == "1",
        "kinematics_ready": _cv2 is not None,
        "affect_models_enabled": os.getenv("ENABLE_AFFECT_MODELS", "0") == "1",
    }


@app.post("/api/verify-stat")
def api_verify_stat(claim_text: str = Form("")):
    return verify_statistical_claims(claim_text) or {
        "checked": False,
        "reason": "No supported UN/World Bank/WHO/IMF indicator detected in text.",
        "checks": [],
        "overall_verdict": "NO_INDICATOR_MATCH",
        "stat_credibility_score": None,
    }



def _opt_int(raw):
    s = (raw or "").strip().replace(",", "")
    if not s:
        return None
    try:
        return max(0, int(float(s)))
    except ValueError:
        return None


@app.post("/api/investigate-account")
def api_investigate_account(
    op_username: str = Form(""),
    op_posts_text: str = Form(""),
    profile_bio: str = Form(""),
    follower_count: str = Form(""),
    following_count: str = Form(""),
    account_age_days: str = Form(""),
    run_fact_check: str = Form("1"),
):
    fetched = _fetch_op_posts(op_username, op_posts_text, max_posts=20)
    if not fetched:
        return {
            "ok": False,
            "username": (op_username or "").strip().lstrip("@"),
            "error": "Enter an X handle or paste 1–20 recent posts to build the account evidence graph.",
        }
    posts = fetched.get("posts") or []
    user_meta = dict(fetched.get("user_meta") or {})
    if profile_bio.strip():
        user_meta["bio"] = profile_bio.strip()
    pm = dict(user_meta.get("public_metrics") or {})
    fc_val = _opt_int(follower_count)
    fg_val = _opt_int(following_count)
    ag_val = _opt_int(account_age_days)
    if fc_val is not None:
        pm["followers_count"] = fc_val
    if fg_val is not None:
        pm["following_count"] = fg_val
    user_meta["public_metrics"] = pm
    if ag_val is not None:
        user_meta["account_age_days"] = ag_val

    if not posts:
        return {
            "ok": False,
            "username": fetched.get("username"),
            "error": fetched.get("note") or "No posts retrieved for this account.",
            "source": fetched.get("source"),
        }

    res = investigate_account(
        username=fetched.get("username") or op_username,
        posts=posts,
        nli_pipe=nli_pipe,
        news_api_key=NEWS_API_KEY,
        factcheck_api_key=GOOGLE_FACTCHECK_API_KEY,
        select_evidence_fn=select_best_evidence,
        user_meta=user_meta,
        run_fact_check=(run_fact_check == "1"),
        fetch_articles=True,
        max_fact_check=5,
    )
    if res.get("ok") and res.get("graph"):
        res["gnn_analysis"] = score_account_with_gat(res["graph"])
    res["data_source"] = fetched.get("source")
    res["data_note"] = fetched.get("note")
    return res


@app.post("/api/detect-cib")
def api_detect_cib(
    cib_posts_text: str = Form(""),
    time_window_s: str = Form("60"),
):
    try:
        tw = max(10, min(86400, int(float(time_window_s or "60"))))
    except ValueError:
        tw = 60
    return detect_coordinated_behavior(cib_posts_text, time_window_s=tw)



_LAB_REPORTS_DIR = os.path.expanduser("~/x-credibility-analyzer/reports")
_ALLOWED_LAB_PLOTS = {
    "training_curves": "training_curves.png",
    "confusion_matrix": "confusion_matrix.png",
    "calibration_reliability": "calibration_reliability.png",
    "ablation_bar": "ablation_bar.png",
}


@app.get("/api/dl-lab/report")
def api_dl_lab_report():
    rp = os.path.join(_LAB_REPORTS_DIR, "ablation_results.json")
    if not os.path.isfile(rp):
        return {"ready": False, "note": "Run `python train_dl_capstone.py --mode synthetic_demo` to generate checkpoints, ablation metrics, and figures."}
    with open(rp, "r", encoding="utf-8") as f:
        data = __import__("json").load(f)
    data["ready"] = True
    data["plots"] = [k for k, v in _ALLOWED_LAB_PLOTS.items() if os.path.isfile(os.path.join(_LAB_REPORTS_DIR, v))]
    return data


@app.get("/api/dl-lab/plot/{plot_name}")
def api_dl_lab_plot(plot_name: str):
    fname = _ALLOWED_LAB_PLOTS.get(plot_name)
    if not fname:
        return JSONResponse({"error": "Unknown plot"}, status_code=404)
    full = os.path.join(_LAB_REPORTS_DIR, fname)
    if not os.path.isfile(full):
        return JSONResponse({"error": "Plot not generated yet"}, status_code=404)
    return FileResponse(full, media_type="image/png")


@app.post("/api/analyze-bias")
def api_analyze_bias(
    claim_text: str = Form(""),
    article_url: str = Form(""),
):
    raw_txt = claim_text.strip()
    url = article_url.strip()
    if not url and raw_txt.startswith(("http://", "https://")) and len(raw_txt.split()) == 1:
        url = raw_txt
        raw_txt = ""
    if url and not raw_txt:
        fetched = fetch_article_text(url)
        if fetched.get("ok"):
            raw_txt = fetched.get("combined_text", "")
    return analyze_vulnerable_group_bias(
        raw_txt,
        nli_pipe,
        article_url=url,
        news_api_key=NEWS_API_KEY,
        factcheck_api_key=GOOGLE_FACTCHECK_API_KEY,
        select_evidence_fn=select_best_evidence,
        fetch_counter_evidence=True,
    )


@app.post("/api/analyze")
def analyze_submission(
    claim_text: str = Form(""),
    article_url: str = Form(""),
    op_username: str = Form(""),
    op_posts_text: str = Form(""),
    media_file: UploadFile = File(None),
):
    warnings = []
    article_info = None
    media_info = None
    spectral = None
    cross_modal = None
    kinematics = None
    psych_profile = None
    segments = []
    work_dir = None
    raw_claim = claim_text.strip()
    if not article_url.strip() and raw_claim.startswith(("http://", "https://")) and len(raw_claim.split()) == 1:
        article_url = raw_claim
        claim_text = ""

    pre_parts = []
    if claim_text.strip():
        pre_parts.append(clean_social_framing(claim_text))

    try:
        if article_url.strip():
            article_info = fetch_article_text(article_url)
            if article_info.get("ok"):
                extracted_text = article_info["title"] or article_info["combined_text"][:450]
                pre_parts.append(clean_social_framing(extracted_text))
            else:
                warnings.append(article_info["error"])
        if media_file and media_file.filename:
            work_dir = tempfile.mkdtemp(prefix="xcred_")
            media_info, spectral, cross_modal, kinematics, segments, p_wav = _process_uploaded_media(
                media_file, work_dir, " ".join(pre_parts).strip()
            )
            if p_wav or segments:
                ref_txt = " ".join(p for p in (pre_parts + [media_info.get("transcript", "")]) if p).strip()
                psych_profile = analyze_interaction_psychology(ref_txt, nli_pipe, p_wav, segments, kinematics)
            if media_info.get("warning"):
                warnings.append(media_info["warning"])
    finally:
        if work_dir and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)

    claim_parts = list(pre_parts)
    if media_info and media_info.get("transcript"):
        claim_parts.append(media_info["transcript"][:500])
        if media_info and media_info.get("ocr_text"):
            claim_parts.append(media_info["ocr_text"][:450])

    combined_claim = " ".join(p for p in claim_parts if p).strip()
    teaser_flag = is_teaser_fragment(combined_claim) and not (media_info and media_info.get("transcript"))
    claim_intel = analyze_claim_signals(combined_claim, nli_pipe) if combined_claim else None
    if psych_profile is None and combined_claim:
        psych_profile = analyze_interaction_psychology(combined_claim, nli_pipe, None, segments, kinematics)

    arg_res = None
    dinov2_res = None
    ai_text_res = None
    bundle = {
        "contradicting": [],
        "supporting": [],
        "context": [],
        "rejected": [],
        "fact_checks_found": 0,
        "sources_failed": [],
    }
    claim_breakdown = []

    if combined_claim:
        bundle = gather_and_dissect_evidence(
            combined_claim,
            NEWS_API_KEY,
            GOOGLE_FACTCHECK_API_KEY,
            select_best_evidence,
            max_fetch=4,
        )
        if bundle.get("sources_failed"):
            warnings.append("Some retrieval providers failed: " + ", ".join(bundle["sources_failed"]))
        atomic_claims = split_into_claims(combined_claim, max_claims=3)
        for ac in atomic_claims:
            ac_bundle = gather_and_dissect_evidence(
                ac,
                NEWS_API_KEY,
                GOOGLE_FACTCHECK_API_KEY,
                select_best_evidence,
                max_fetch=2,
            ) if (len(atomic_claims) > 1 and os.getenv("DEEP_CLAIM_BREAKDOWN", "0") == "1") else bundle
            ac_score, ac_verdict, _ = _score_evidence_bucket(ac_bundle)
            claim_breakdown.append({
                "claim": ac,
                "score": ac_score,
                "verdict": ac_verdict,
                "contradicting_count": len(ac_bundle["contradicting"]),
                "supporting_count": len(ac_bundle["supporting"]),
                "top_contradiction": ac_bundle["contradicting"][0] if ac_bundle["contradicting"] else None,
                "top_support": ac_bundle["supporting"][0] if ac_bundle["supporting"] else None,
            })

    bundle["claim_text"] = combined_claim
    arg_res = evaluate_argumentation_graph(bundle, nli_pipe) if combined_claim else None
    dcf_refute_ok = _asymmetric_dcf_risk(bundle, arg_res, beta=1.90) if arg_res else False
    ai_text_res = detect_ai_text_curvature(combined_claim) if combined_claim else None
    text_score, text_verdict, text_tier = _score_evidence_bucket(bundle)
    _bias_text = ""
    if article_info and article_info.get("ok"):
        _bias_text = article_info.get("combined_text", "")
    if claim_text.strip():
        _bias_text = (clean_social_framing(claim_text) + "\n" + _bias_text).strip()
    elif not _bias_text:
        _bias_text = combined_claim
    _bias_url = article_url.strip() if (article_info and article_info.get("ok") and not article_info.get("is_x_post")) else ""
    bias_analysis_res = analyze_vulnerable_group_bias(
        _bias_text,
        nli_pipe,
        article_url=_bias_url,
        news_api_key=NEWS_API_KEY,
        factcheck_api_key=GOOGLE_FACTCHECK_API_KEY,
        select_evidence_fn=select_best_evidence,
        fetch_counter_evidence=True,
    ) if _bias_text else None

    proof_pipeline_res = None
    xai_explainability = None
    if combined_claim:
        _top_ev = bundle["contradicting"][0] if bundle.get("contradicting") else (bundle["supporting"][0] if bundle.get("supporting") else None)
        _tok_attr = None
        _tmpl_stab = None
        if _top_ev and _top_ev.get("quote") and _top_ev.get("stance") in ("CONTRADICTS", "CORROBORATES"):
            _tok_attr = nli_token_attribution(combined_claim, _top_ev["quote"], nli_pipe, _top_ev["stance"])
            _tmpl_stab = nli_template_stability(combined_claim, _top_ev["quote"], nli_pipe)
        xai_explainability = {
            "top_source": _top_ev.get("source") if _top_ev else None,
            "nli_token_attribution": _tok_attr,
            "nli_template_stability": _tmpl_stab,
            "stance_matrix": pairwise_source_stance_matrix(bundle, nli_pipe),
            "entity_matrix": build_entity_verification_matrix(combined_claim, bundle),
        }
    official_stats_res = verify_statistical_claims(combined_claim) if combined_claim else None
    if arg_res and (bundle['contradicting'] or bundle['supporting']):
        if arg_res['verdict'] == 'REFUTED' and dcf_refute_ok:
            text_verdict, text_tier = 'CONTRADICTED', 'HIGH_RISK_DISINFO'
        elif arg_res['verdict'] == 'DISPUTED' or (text_verdict in ('CONTRADICTED', 'FALSE_CLAIM') and not dcf_refute_ok):
            text_verdict, text_tier = 'DISPUTED', 'MIXED_EVIDENCE'
            text_score = max(text_score, 42.0)
        elif arg_res['verdict'] == 'SUPPORTED':
            text_verdict, text_tier = 'LIKELY_REAL', 'TRUSTED'

    conformal_info = predict_set(_evidence_probs(bundle)) if combined_claim else None

    mis_score = None
    if bundle["contradicting"] or bundle["supporting"]:
        top_ev = bundle["supporting"][0] if bundle["supporting"] else bundle["contradicting"][0]
        if top_ev.get("quote"):
            mis_score = bidirectional_entailment_score(combined_claim, top_ev["quote"], nli_pipe)

    signals = {}
    has_text_decision = bool(bundle["contradicting"] or bundle["supporting"])
    if official_stats_res and official_stats_res.get("stat_credibility_score") is not None:
        signals["official_un_gov_stats"] = (official_stats_res["stat_credibility_score"], 0.90)
    if has_text_decision and conformal_info:
        rel = max(0.35, 1.0 - conformal_info["normalized_entropy"] * 0.5)
        signals["evidence_nli"] = (text_score, rel)
    if media_info:
        if media_info.get("video_fake_prob") is not None:
            signals["visual_spatial"] = ((1.0 - media_info["video_fake_prob"]) * 100.0, 0.78)
        if media_info.get("image_fake_prob") is not None:
            signals["visual_spatial"] = ((1.0 - media_info["image_fake_prob"]) * 100.0, 0.78)
        if media_info.get("audio_fake_prob") is not None:
            signals["audio_deepfake"] = ((1.0 - media_info["audio_fake_prob"]) * 100.0, 0.72)
    if spectral:
        if "heuristic_spectral_score" in spectral:
            signals["visual_frequency"] = ((1.0 - spectral["heuristic_spectral_score"]) * 100.0, 0.28)
        if spectral.get("dinov2_rigid"):
            signals["dinov2_rigid_ood"] = ((1.0 - spectral["dinov2_rigid"]["ood_synthetic_risk"]) * 100.0, 0.40)
    if kinematics:
        signals["video_movement_physio"] = ((1.0 - kinematics["kinematic_anomaly_score"]) * 100.0, 0.38)
    if cross_modal and cross_modal.get("image_text_alignment"):
        rel_p = cross_modal["image_text_alignment"]["relative_vs_foil_prob"]
        signals["cross_modal_siglip"] = (rel_p * 100.0, 0.42)

    fused_score, modality_weights = adaptive_modality_fusion(signals)
    has_media = any(k in signals for k in ("visual_spatial", "audio_deepfake", "visual_frequency"))

    if teaser_flag and not has_media and not has_text_decision:
        event_hits = _corroborated_event_sources(bundle)
        if len(event_hits) >= 2 and not bundle.get("contradicting"):
            final_score = min(85.0, round(68.0 + len(event_hits) * 4.0, 1))
            verdict = "CORROBORATED_EVENT"
            risk_tier = "EVENT_CONFIRMED_NEEDS_CLIP"
        else:
            final_score = None
            verdict = "NEEDS_VIDEO_OR_QUOTE"
            risk_tier = "NEEDS_CONTEXT"
    elif claim_intel and not claim_intel["is_checkworthy"] and not has_media and not has_text_decision:
        final_score, verdict, risk_tier = None, "LOW_CHECK_WORTHINESS", "NEEDS_CONTEXT"
    elif fused_score is not None:
        final_score = fused_score
        if has_text_decision and not has_media:
            verdict, risk_tier = text_verdict, text_tier
        elif final_score >= 70:
            verdict, risk_tier = ("LIKELY_REAL" if has_text_decision else "AUTHENTIC_MEDIA"), "TRUSTED"
        elif final_score <= 42:
            verdict, risk_tier = ("LIKELY_FAKE" if has_text_decision else "LIKELY_MANIPULATED"), "HIGH_RISK_DISINFO"
        else:
            verdict, risk_tier = ("DISPUTED" if has_text_decision else "SUSPICIOUS_MEDIA"), "MIXED_EVIDENCE"
    else:
        final_score, verdict, risk_tier = text_score, text_verdict, text_tier

    reasoning = _build_reasoning(bundle, teaser_flag, claim_intel, conformal_info, cross_modal, spectral)
    if bias_analysis_res and bias_analysis_res.get("active_bias_detected"):
        _bg = ", ".join(bias_analysis_res.get("active_groups") or []) or "protected group"
        reasoning.append(f"Bias analysis detected elevated framing signals ({bias_analysis_res['overall_bias_score']}/100) involving: {_bg}. See the Bias tab for stance checks and contradicting evidence.")
    if official_stats_res and official_stats_res.get("checked"):
        for sc_item in official_stats_res.get("checks", []):
            reasoning.insert(0, f"[{sc_item['primary_provider']} · {sc_item['verdict']}] {sc_item['explanation']}")
        ov = official_stats_res.get("overall_verdict")
        if ov in ("FAKE_OR_WILDLY_EXAGGERATED_STAT", "EXAGGERATED_STAT", "MISLEADING_STAT") and not has_media:
            verdict = ov
            risk_tier = "HIGH_RISK_DISINFO" if ov == "FAKE_OR_WILDLY_EXAGGERATED_STAT" else "MISLEADING_NUMBERS"
            if final_score is None:
                final_score = official_stats_res.get("stat_credibility_score")
        elif ov == "VERIFIED_STAT" and not has_media and not bundle.get("contradicting"):
            verdict = "VERIFIED_STAT"
            risk_tier = "TRUSTED"
            if final_score is None:
                final_score = official_stats_res.get("stat_credibility_score")
    if verdict == "CORROBORATED_EVENT":
        hits = _corroborated_event_sources(bundle)
        names = ", ".join(h["source"] for h in hits[:4])
        reasoning.insert(0, f"Not false: {len(hits)} recent major/official source(s) ({names}) corroborate this event. Upload the clip or paste the exact quote to check specific claims inside the video.")
    elif verdict == "NEEDS_VIDEO_OR_QUOTE":
        reasoning.insert(0, "Not marked false: this looks like a caption/teaser without a specific claim or enough recent coverage yet.")

    op_data = _fetch_op_posts(op_username, op_posts_text)
    op_report = None
    if op_data:
        post_results = []
        scored_vals = []
        for p in op_data["posts"]:
            p_clean = clean_social_framing(p["text"])
            p_bundle = gather_and_dissect_evidence(
                p_clean,
                NEWS_API_KEY,
                GOOGLE_FACTCHECK_API_KEY,
                select_best_evidence,
                max_fetch=2,
            )
            p_score, p_verdict, _ = _score_evidence_bucket(p_bundle)
            if p_bundle["contradicting"] or p_bundle["supporting"]:
                scored_vals.append(p_score)
            top_ev = (
                p_bundle["contradicting"][0]
                if p_bundle["contradicting"]
                else (p_bundle["supporting"][0] if p_bundle["supporting"] else None)
            )
            post_results.append({
                "id": p["id"],
                "text": p_clean,
                "score": p_score if (p_bundle["contradicting"] or p_bundle["supporting"]) else None,
                "verdict": p_verdict,
                "top_match": top_ev,
            })
        if scored_vals:
            avg_score = round(sum(scored_vals) / len(scored_vals), 1)
            acct_tier = "TRUSTED" if avg_score >= 70 else ("HIGH_RISK_DISINFO" if avg_score <= 40 else "MIXED_EVIDENCE")
        else:
            avg_score, acct_tier = None, "INSUFFICIENT_EVIDENCE"
        op_report = {
            "username": op_data["username"],
            "source": op_data["source"],
            "note": op_data["note"],
            "account_score": avg_score,
            "account_tier": acct_tier,
            "posts_analyzed": len(post_results),
            "post_results": post_results,
        }

    if combined_claim:
        _os_var = locals().get("official_stats_res")
        _ar_var = locals().get("arg_res")
        proof_pipeline_res = run_proof_pipeline(combined_claim, bundle, official_stats=_os_var, arg_res=_ar_var)
    _xt, _xv, _xm, _mk = extract_feature_vectors(
        bundle=bundle,
        official_stats=locals().get("official_stats_res"),
        claim_intel=claim_intel,
        media_info=media_info,
        spectral=spectral,
        cross_modal=cross_modal,
        kinematics=locals().get("kinematics"),
        arg_res=locals().get("arg_res"),
        op_report=op_report,
        conformal=conformal_info,
        text_len=len(combined_claim),
    )
    evidential_fusion_res = predict_evidential(_xt, _xv, _xm, _mk)
    return {
        "claim_analyzed": combined_claim,
        "is_teaser_fragment": teaser_flag,
        "credibility_score": final_score,
        "verdict": verdict,
        "risk_tier": risk_tier,
        "warnings": warnings,
        "reasoning": reasoning,
        "claim_intelligence": claim_intel,
        "mutual_implication_score": mis_score,
        "conformal": conformal_info,
        "modality_weights": modality_weights,
        "media_analysis": media_info,
        "spectral_forensics": spectral,
        "cross_modal": cross_modal,
        "video_kinematics": kinematics,
        "interaction_psychology": psych_profile,
        "contradicting_sources": bundle["contradicting"],
        "supporting_sources": bundle["supporting"],
        "related_context": bundle["context"],
        "rejected_sources": bundle["rejected"],
        "claim_breakdown": claim_breakdown,
        "argumentation_graph": {k: v for k, v in arg_res.items() if not k.startswith("dedup_")} if arg_res else None,
        "ai_text_detection": ai_text_res,
        "asymmetric_dcf_beta": 1.90,
        "official_stats": official_stats_res,
        "xai_explainability": xai_explainability,
        "proof_pipeline": proof_pipeline_res,
        "evidential_fusion": evidential_fusion_res,
        "bias_analysis": bias_analysis_res,
        "op_account": op_report,
    }
