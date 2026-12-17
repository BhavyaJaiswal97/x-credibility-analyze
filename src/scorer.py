def compute_post_score(text_fake_prob, video_fake_prob=None, audio_fake_prob=None):
    weights = {"text": 0.5}
    scores = {"text": text_fake_prob}

    if video_fake_prob is not None:
        weights["video"] = 0.3
        scores["video"] = video_fake_prob
    if audio_fake_prob is not None:
        weights["audio"] = 0.2
        scores["audio"] = audio_fake_prob

    total_weight = sum(weights.values())
    weighted_fake_risk = sum(scores[k] * weights[k] for k in scores) / total_weight
    authenticity_score = round((1.0 - weighted_fake_risk) * 100, 2)

    if authenticity_score >= 70:
        verdict = "LIKELY_REAL"
    elif authenticity_score >= 40:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LIKELY_FAKE"

    return authenticity_score, verdict

def compute_account_score(post_results):
    if not post_results:
        return 0.0, "INSUFFICIENT_DATA"
    avg_score = round(sum(p["authenticity_score"] for p in post_results) / len(post_results), 2)
    fake_count = sum(1 for p in post_results if p["verdict"] == "LIKELY_FAKE")

    penalty = min(fake_count * 5.0, 25.0)
    final_score = max(0.0, round(avg_score - penalty, 2))

    if final_score >= 75:
        tier = "HIGH_CREDIBILITY"
    elif final_score >= 45:
        tier = "MODERATE_RISK"
    else:
        tier = "HIGH_RISK_DISINFO"

    return final_score, tier
