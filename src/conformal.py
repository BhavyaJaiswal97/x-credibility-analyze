import json
import math
import os
import sys

CLASSES = ("REFUTED", "NEUTRAL", "SUPPORTED")
DEFAULT_CAL_PATH = os.path.expanduser("~/x-credibility-analyzer/data/conformal_cal.json")


def load_calibration(path=DEFAULT_CAL_PATH):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "q_hat" in data and "alpha" in data and "n_samples" in data:
            return data
    except Exception:
        return None
    return None


def normalize_probs(probs_dict):
    raw = {c: max(0.0, float(probs_dict.get(c, 0.0))) for c in CLASSES}
    s = sum(raw.values())
    if s <= 0:
        return {c: 1.0 / len(CLASSES) for c in CLASSES}
    return {c: v / s for c, v in raw.items()}


def predict_set(probs_dict, alpha=0.10, cal_path=DEFAULT_CAL_PATH):
    probs = normalize_probs(probs_dict)
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs.values()) / math.log(len(CLASSES))
    if abs(entropy) < 1e-9:
        entropy = 0.0
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    margin = ordered[0][1] - ordered[1][1]

    cal = load_calibration(cal_path)
    if cal is not None:
        q_hat = float(cal["q_hat"])
        pred_set = [c for c in CLASSES if (1.0 - probs[c]) <= q_hat]
        if not pred_set:
            pred_set = [ordered[0][0]]
        mode = f"SPLIT_CONFORMAL_LAC_N{cal['n_samples']}"
        calibrated = True
        target_cov = round(1.0 - float(cal["alpha"]), 2)
    else:
        q_hat = 0.45
        pred_set = [c for c in CLASSES if (1.0 - probs[c]) <= q_hat]
        if not pred_set:
            pred_set = [ordered[0][0]]
            if ordered[1][1] >= 0.28:
                pred_set.append(ordered[1][0])
        if entropy >= 0.80:
            pred_set = [c for c in CLASSES if probs[c] >= 0.20]
        mode = "UNWEIGHTED_FALLBACK_HEURISTIC"
        calibrated = False
        target_cov = round(1.0 - alpha, 2)

    abstain = len(pred_set) != 1 or pred_set == ["NEUTRAL"]
    return {
        "prediction_set": pred_set,
        "set_size": len(pred_set),
        "probabilities": {k: round(v, 3) for k, v in probs.items()},
        "normalized_entropy": round(entropy, 3),
        "confidence_margin": round(margin, 3),
        "q_hat": round(q_hat, 3),
        "target_coverage": target_cov,
        "calibrated": calibrated,
        "mode": mode,
        "abstain_recommended": abstain,
    }


def calibrate_from_jsonl(input_path, output_path=DEFAULT_CAL_PATH, alpha=0.10):
    non_conf = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            label = str(row["label"]).upper()
            if label not in CLASSES:
                continue
            probs = normalize_probs(row["probs"])
            non_conf.append(1.0 - probs[label])
    n = len(non_conf)
    if n < 20:
        raise SystemExit(f"Need at least 20 valid labeled rows to calibrate; got {n}.")
    non_conf.sort()
    k = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    q_hat = non_conf[k - 1]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {"alpha": alpha, "q_hat": q_hat, "n_samples": n}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "calibrate":
        raise SystemExit("Usage: python -m src.conformal calibrate <labeled.jsonl> [alpha]")
    a = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10
    result = calibrate_from_jsonl(sys.argv[2], DEFAULT_CAL_PATH, alpha=a)
    print(json.dumps(result, indent=2))
