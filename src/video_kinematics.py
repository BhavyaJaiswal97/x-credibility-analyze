import glob
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

try:
    import librosa
except Exception:
    librosa = None

_TASK_PATH = None


def _get_face_task_path():
    global _TASK_PATH
    if _TASK_PATH and os.path.isfile(_TASK_PATH):
        return _TASK_PATH
    from huggingface_hub import hf_hub_download
    _TASK_PATH = hf_hub_download(
        repo_id="litert-community/MediaPipe-FaceLandmarker",
        filename="face_landmarker.task",
    )
    return _TASK_PATH


def _rotation_to_euler_deg(mat):
    m = np.asarray(mat, dtype=np.float32)
    r = m[:3, :3]
    sy = math.sqrt(float(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0]))
    if sy > 1e-6:
        pitch = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(-r[2, 0]), sy)
        roll = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        pitch = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        yaw = math.atan2(float(-r[2, 0]), sy)
        roll = 0.0
    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def _blendshape_map(bs_obj):
    cats = bs_obj.categories if hasattr(bs_obj, "categories") else bs_obj
    return {c.category_name: float(c.score) for c in cats}


def _skin_green_mean(rgb_frame, lms):
    h, w, _ = rgb_frame.shape
    xs = [lm.x for lm in lms]
    ys = [lm.y for lm in lms]
    x0 = max(0, int(min(xs) * w))
    x1 = min(w, int(max(xs) * w))
    y0 = max(0, int(min(ys) * h))
    y1 = min(h, int(max(ys) * h))
    fw, fh = x1 - x0, y1 - y0
    if fw < 20 or fh < 20:
        return None

    rois = [
        rgb_frame[y0 + int(0.10 * fh):y0 + int(0.28 * fh), x0 + int(0.30 * fw):x0 + int(0.70 * fw), 1],
        rgb_frame[y0 + int(0.48 * fh):y0 + int(0.68 * fh), x0 + int(0.15 * fw):x0 + int(0.35 * fw), 1],
        rgb_frame[y0 + int(0.48 * fh):y0 + int(0.68 * fh), x0 + int(0.65 * fw):x0 + int(0.85 * fw), 1],
    ]
    vals = [float(np.mean(r)) for r in rois if r.size > 0]
    return float(np.mean(vals)) if vals else None


def _compute_rppg_metrics(green_series, fps):
    valid = [g for g in green_series if g is not None]
    if len(valid) < int(fps * 4):
        return {
            "available": False,
            "reason": "Need at least ~4 seconds of continuous face frames for rPPG FFT estimation.",
            "estimated_bpm": None,
            "pulse_snr_db": None,
            "anomaly_score": None,
        }
    arr = np.array([g if g is not None else np.nan for g in green_series], dtype=np.float32)
    idx = np.arange(len(arr))
    mask = ~np.isnan(arr)
    arr = np.interp(idx, idx[mask], arr[mask])

    win = max(3, int(fps))
    kernel = np.ones(win, dtype=np.float32) / win
    trend = np.convolve(np.pad(arr, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")
    detrended = (arr - trend) * np.hanning(len(arr))

    freqs = np.fft.rfftfreq(len(detrended), d=1.0 / fps)
    power = np.abs(np.fft.rfft(detrended)) ** 2
    band = (freqs >= 0.7) & (freqs <= 3.5)
    if not np.any(band):
        return {
            "available": False,
            "reason": "Insufficient frequency resolution for pulse band.",
            "estimated_bpm": None,
            "pulse_snr_db": None,
            "anomaly_score": None,
        }
    band_power = power[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_power))
    peak_p = float(band_power[peak_idx])
    noise_p = float(np.median(band_power) + 1e-9)
    snr_db = float(10.0 * math.log10((peak_p + 1e-9) / noise_p))
    bpm = float(band_freqs[peak_idx] * 60.0)
    anom = float(np.clip((5.5 - snr_db) / 5.0, 0.0, 1.0))

    return {
        "available": True,
        "estimated_bpm": round(bpm, 1),
        "pulse_snr_db": round(snr_db, 2),
        "anomaly_score": round(anom, 3),
        "caveat": "Compressed social video and low frame rates weaken skin-pulse signals; use as a supporting indicator only.",
    }


def _compute_audio_envelope(wav_path, n_frames, fps):
    if not wav_path or not os.path.isfile(wav_path) or librosa is None:
        return None
    try:
        y, sr = librosa.load(wav_path, sr=16000)
        if y is None or len(y) < 1600:
            return None
        hop = max(1, int(sr / fps))
        env = []
        for i in range(n_frames):
            seg = y[i * hop:(i + 1) * hop]
            env.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
        arr = np.asarray(env, dtype=np.float32)
        hi = float(np.max(arr))
        if hi > 1e-6:
            arr = arr / hi
        return arr.tolist()
    except Exception:
        return None


def _lip_sync_correlation(jaw_series, audio_env, fps):
    if not audio_env or not jaw_series:
        return None
    valid_idx = [i for i, v in enumerate(jaw_series) if v is not None]
    if len(valid_idx) < 15:
        return None
    jaw = np.array([v if v is not None else np.nan for v in jaw_series], dtype=np.float32)
    idx = np.arange(len(jaw))
    jaw = np.interp(idx, valid_idx, jaw[valid_idx])
    aud = np.asarray(audio_env[:len(jaw)], dtype=np.float32)
    jaw = jaw[:len(aud)]
    if len(jaw) < 15 or float(np.std(jaw)) < 1e-5 or float(np.std(aud)) < 1e-5:
        return None

    j_z = (jaw - np.mean(jaw)) / np.std(jaw)
    a_z = (aud - np.mean(aud)) / np.std(aud)
    max_lag = min(4, len(jaw) // 5)
    best_corr = -2.0
    best_lag = 0
    zero_corr = float(np.mean(j_z * a_z))

    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            c = zero_corr
        elif lag > 0:
            c = float(np.mean(j_z[lag:] * a_z[:-lag]))
        else:
            c = float(np.mean(j_z[:lag] * a_z[-lag:]))
        if c > best_corr:
            best_corr = c
            best_lag = lag

    lag_ms = int(round((best_lag / fps) * 1000))
    sync_risk = float(np.clip((0.35 - max(zero_corr, 0.0)) / 0.35, 0.0, 1.0))
    if abs(lag_ms) >= 200 and best_corr - zero_corr > 0.15:
        sync_risk = max(sync_risk, 0.72)

    return {
        "zero_lag_corr": round(zero_corr, 3),
        "best_corr": round(best_corr, 3),
        "estimated_lag_ms": lag_ms,
        "desync_alert": bool(abs(lag_ms) >= 200 and best_corr - zero_corr > 0.15) or bool(zero_corr < 0.05),
        "anomaly_score": round(sync_risk, 3),
    }


def _count_blinks(left_vals, right_vals, fps):
    peaks = 0
    asym_vals = []
    in_blink = False
    for lv, rv in zip(left_vals, right_vals):
        if lv is None or rv is None:
            continue
        avg = 0.5 * (lv + rv)
        asym_vals.append(abs(lv - rv))
        if avg >= 0.45 and not in_blink:
            peaks += 1
            in_blink = True
        elif avg < 0.30:
            in_blink = False
    dur_min = max(len(left_vals) / (fps * 60.0), 1e-4)
    bpm = peaks / dur_min if len(left_vals) >= fps * 3 else None
    asym_mean = float(np.mean(asym_vals)) if asym_vals else None
    return {
        "blink_count": peaks,
        "blinks_per_min": round(bpm, 1) if bpm is not None else None,
        "mean_asymmetry": round(asym_mean, 3) if asym_mean is not None else None,
        "asymmetry_alert": bool(asym_mean is not None and asym_mean >= 0.18),
    }


def analyze_video_kinematics(video_path, wav_path=None, fps=10, max_seconds=10):
    if cv2 is None or not video_path or not os.path.isfile(video_path) or not shutil.which("ffmpeg"):
        return None

    work_dir = tempfile.mkdtemp(prefix="xkin_")
    try:
        max_frames = int(fps * max_seconds)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", f"fps={fps},scale=320:-2",
                "-frames:v", str(max_frames),
                f"{work_dir}/f_%04d.jpg",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=45,
        )
        paths = sorted(glob.glob(f"{work_dir}/f_*.jpg"))
        if len(paths) < 8:
            return None

        flow_mags = [0.0]
        flow_dirs_std = [0.0]
        border_ratios = [1.0]
        prev_gray = None

        use_mp = os.getenv("ENABLE_MEDIAPIPE", "1") == "1"
        detector = None
        mp_mod = None
        if use_mp:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision
                model_path = _get_face_task_path()
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=model_path),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                    num_faces=1,
                )
                detector = mp_vision.FaceLandmarker.create_from_options(opts)
                mp_mod = mp
            except Exception:
                detector = None

        green_series = []
        jaw_series = []
        blink_l = []
        blink_r = []
        head_vel = [0.0]
        expr_jitter = [0.0]
        prev_euler = None
        prev_expr = None
        faces_detected = 0

        try:
            for idx, fp in enumerate(paths):
                bgr = cv2.imread(fp)
                if bgr is None:
                    continue
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    mean_mag = float(np.mean(mag))
                    flow_mags.append(mean_mag)
                    flow_dirs_std.append(float(np.std(ang[mag > 0.5])) if np.any(mag > 0.5) else 0.0)
                    h, w = mag.shape
                    center = mag[h // 4:(3 * h) // 4, w // 4:(3 * w) // 4]
                    border_mask = np.ones_like(mag, dtype=bool)
                    border_mask[h // 4:(3 * h) // 4, w // 4:(3 * w) // 4] = False
                    c_val = float(np.mean(center))
                    b_val = float(np.mean(mag[border_mask]))
                    border_ratios.append(c_val / (b_val + 0.15))
                prev_gray = gray

                if detector is not None and mp_mod is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
                    ts_ms = int(round((idx * 1000.0) / fps))
                    res = detector.detect_for_video(mp_img, ts_ms)
                    if res.face_landmarks:
                        faces_detected += 1
                        lms = res.face_landmarks[0]
                        green_series.append(_skin_green_mean(rgb, lms))
                        if res.face_blendshapes:
                            bs = _blendshape_map(res.face_blendshapes[0])
                            jaw_series.append(bs.get("jawOpen"))
                            blink_l.append(bs.get("eyeBlinkLeft"))
                            blink_r.append(bs.get("eyeBlinkRight"))
                            vec = np.array([
                                bs.get("jawOpen", 0.0),
                                bs.get("mouthSmileLeft", 0.0),
                                bs.get("mouthSmileRight", 0.0),
                                bs.get("browInnerUp", 0.0),
                                bs.get("eyeSquintLeft", 0.0),
                                bs.get("eyeSquintRight", 0.0),
                            ], dtype=np.float32)
                            if prev_expr is not None:
                                expr_jitter.append(float(np.mean(np.abs(vec - prev_expr))))
                            prev_expr = vec
                        else:
                            jaw_series.append(None)
                            blink_l.append(None)
                            blink_r.append(None)
                        if res.facial_transformation_matrixes:
                            euler = _rotation_to_euler_deg(res.facial_transformation_matrixes[0])
                            if prev_euler is not None:
                                delta = sum(abs(a - b) for a, b in zip(euler, prev_euler))
                                head_vel.append(delta)
                            prev_euler = euler
                    else:
                        green_series.append(None)
                        jaw_series.append(None)
                        blink_l.append(None)
                        blink_r.append(None)
                        prev_euler = None
                        prev_expr = None
        finally:
            if detector is not None:
                detector.close()

        mag_arr = np.asarray(flow_mags, dtype=np.float32)
        jerk = np.abs(np.diff(mag_arr, n=2)) if len(mag_arr) >= 4 else np.array([0.0], dtype=np.float32)
        jerk_p95 = float(np.percentile(jerk, 95))
        jerk_med = float(np.median(jerk) + 1e-4)
        flow_spike_ratio = jerk_p95 / jerk_med
        dir_instability = float(np.mean(flow_dirs_std[1:])) if len(flow_dirs_std) > 1 else 0.0
        border_anom = float(np.percentile(border_ratios[1:], 95)) if len(border_ratios) > 1 else 1.0
        flow_anom = float(
            0.45 * np.clip((flow_spike_ratio - 3.0) / 8.0, 0.0, 1.0)
            + 0.30 * np.clip((dir_instability - 1.35) / 0.85, 0.0, 1.0)
            + 0.25 * np.clip((border_anom - 2.6) / 3.0, 0.0, 1.0)
        )

        audio_env = _compute_audio_envelope(wav_path, len(paths), fps)
        rppg = _compute_rppg_metrics(green_series, fps) if faces_detected >= 8 else None
        lip_sync = _lip_sync_correlation(jaw_series, audio_env, fps) if faces_detected >= 15 else None
        blinks = _count_blinks(blink_l, blink_r, fps) if faces_detected >= 15 else None
        jitter_mean = float(np.mean(expr_jitter[1:])) if len(expr_jitter) > 1 else None
        head_vel_p95 = float(np.percentile(head_vel[1:], 95)) if len(head_vel) > 1 else None

        parts = [("optical_flow", flow_anom, 0.45)]
        if rppg and rppg.get("anomaly_score") is not None:
            parts.append(("rppg_pulse", rppg["anomaly_score"], 0.25))
        if lip_sync and lip_sync.get("anomaly_score") is not None:
            parts.append(("lip_sync", lip_sync["anomaly_score"], 0.35))
        if blinks and blinks.get("asymmetry_alert"):
            parts.append(("blink_asymmetry", 0.70, 0.15))

        w_sum = sum(w for _, _, w in parts)
        kinematic_score = round(sum(s * w for _, s, w in parts) / max(w_sum, 1e-6), 3)

        n_bins = min(len(paths), 40)
        step = max(1, len(paths) // n_bins)
        med_m = float(np.median(mag_arr) + 0.05)
        timeline = []
        for s_idx in range(0, len(paths), step):
            chunk = mag_arr[s_idx:s_idx + step]
            peak_m = float(np.max(chunk)) if len(chunk) else 0.0
            m_norm = float(np.clip(peak_m / (med_m * 4.5), 0.0, 1.0))
            j_val = 0.0
            if s_idx < len(expr_jitter):
                j_val = float(np.clip(max(expr_jitter[s_idx:s_idx + step]) / 0.25, 0.0, 1.0))
            aud_val = 0.0
            if audio_env and s_idx < len(audio_env):
                aud_val = float(np.max(audio_env[s_idx:s_idx + step]))
            jaw_val = 0.0
            jaw_slice = [v for v in jaw_series[s_idx:s_idx + step] if v is not None]
            if jaw_slice:
                jaw_val = float(max(jaw_slice))
            timeline.append({
                "t": round(s_idx / fps, 1),
                "motion_anom": round(max(m_norm, j_val * 0.8), 2),
                "jaw_open": round(jaw_val, 2),
                "audio_rms": round(aud_val, 2),
            })

        return {
            "frames_analyzed": len(paths),
            "fps_sampled": fps,
            "faces_detected": faces_detected,
            "mediapipe_active": detector is None and faces_detected > 0 or faces_detected > 0,
            "optical_flow": {
                "mean_motion": round(float(np.mean(mag_arr)), 3),
                "jerk_spike_ratio": round(flow_spike_ratio, 2),
                "direction_instability": round(dir_instability, 3),
                "center_vs_border_ratio": round(border_anom, 2),
                "anomaly_score": round(flow_anom, 3),
            },
            "rppg": rppg,
            "lip_sync": lip_sync,
            "blink_metrics": blinks,
            "expression_jitter_mean": round(jitter_mean, 4) if jitter_mean is not None else None,
            "head_pose_vel_p95_deg": round(head_vel_p95, 2) if head_vel_p95 is not None else None,
            "kinematic_anomaly_score": kinematic_score,
            "timeline": timeline,
            "caveat": "Motion jitter, low rPPG SNR, and blink variance can also occur in compressed, edited, or low-light real videos.",
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
