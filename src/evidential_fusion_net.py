"""Trainable Evidential Gated Cross-Modal Attention Network (PyTorch)."""

import math
import os
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("REAL", "FAKE", "MISLEADING_OOC")
TEXT_DIM = 10
VISUAL_DIM = 8
META_DIM = 8
CHECKPOINT_PATH = os.path.expanduser("~/x-credibility-analyzer/models/evicrossmodal_best.pt")

_cached_model = None
_cached_meta = None
_model_lock = threading.Lock()


def edl_mse_kl_loss(alpha, target_idx, epoch_ratio=1.0, kl_weight=0.25, num_classes=3):
    """Sensoy et al. Dirichlet Bayes-risk MSE + annealed KL divergence to uniform prior."""
    y = F.one_hot(target_idx, num_classes=num_classes).float()
    s = alpha.sum(dim=1, keepdim=True)
    p_hat = alpha / s

    mse_err = ((y - p_hat) ** 2).sum(dim=1)
    mse_var = ((alpha * (s - alpha)) / (s * s * (s + 1.0))).sum(dim=1)
    bayes_mse = (mse_err + mse_var).mean()

    # Remove ground-truth evidence so KL only shrinks misleading class evidence
    alpha_tilde = y + (1.0 - y) * alpha
    sum_tilde = alpha_tilde.sum(dim=1)
    k_tensor = torch.tensor(float(num_classes), device=alpha.device, dtype=alpha.dtype)
    kl = (
        torch.lgamma(sum_tilde)
        - torch.lgamma(k_tensor)
        - torch.lgamma(alpha_tilde).sum(dim=1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(sum_tilde).unsqueeze(1))).sum(dim=1)
    ).mean()

    anneal = min(1.0, max(0.0, float(epoch_ratio)))
    return bayes_mse + (kl_weight * anneal) * kl


class EviCrossModalNet(nn.Module):
    """Missingness-masked cross-modal attention + reliability-gated fusion + Dirichlet head."""

    def __init__(self, text_dim=TEXT_DIM, visual_dim=VISUAL_DIM, meta_dim=META_DIM, d_model=64, num_heads=4, num_classes=3, dropout=0.20):
        super().__init__()
        self.num_classes = num_classes
        self.text_proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.meta_proj = nn.Sequential(nn.Linear(meta_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        self.mod_embed = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

        # Learned reliability gate conditioned on modality token representation
        self.gate_net = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.evidence_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x_text, x_vis, x_meta, mask, return_extras=False):
        """
        mask: float/bool tensor (B, 3) where 1/True = modality PRESENT, 0/False = MISSING.
        """
        t_tok = self.text_proj(x_text)
        v_tok = self.visual_proj(x_vis)
        m_tok = self.meta_proj(x_meta)
        tokens = torch.stack([t_tok, v_tok, m_tok], dim=1) + self.mod_embed  # (B, 3, D)

        present = (mask > 0.5).clone()
        # Prevent NaN if a degenerate sample has zero active modalities
        all_missing = ~present.any(dim=1)
        if all_missing.any():
            present[all_missing, 0] = True
        key_pad_mask = ~present  # PyTorch MHA: True = ignore

        attn_out, attn_weights = self.attn(
            tokens, tokens, tokens,
            key_padding_mask=key_pad_mask,
            need_weights=return_extras,
        )
        h = self.attn_norm(tokens + attn_out)
        h = self.ffn_norm(h + self.ffn(h))

        gate_logits = self.gate_net(h).squeeze(-1)  # (B, 3)
        gate_logits = gate_logits.masked_fill(key_pad_mask, -1e9)
        gates = F.softmax(gate_logits, dim=-1)  # (B, 3)

        fused = (h * gates.unsqueeze(-1)).sum(dim=1)  # (B, D)
        raw_logits = self.evidence_head(fused)
        evidence = F.softplus(raw_logits)
        alpha = evidence + 1.0

        if return_extras:
            return alpha, raw_logits, gates, attn_weights
        return alpha, raw_logits


class AblationBaselineNet(nn.Module):
    """Simple baseline variants for the 5-way capstone ablation study."""

    def __init__(self, mode="concat", text_dim=TEXT_DIM, visual_dim=VISUAL_DIM, meta_dim=META_DIM, hidden=64, num_classes=3, dropout=0.20):
        super().__init__()
        self.mode = mode
        if mode == "text_only":
            in_dim = text_dim
        elif mode == "visual_only":
            in_dim = visual_dim
        else:
            in_dim = text_dim + visual_dim + meta_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x_text, x_vis, x_meta, mask):
        if self.mode == "text_only":
            x = x_text
        elif self.mode == "visual_only":
            x = x_vis
        else:
            x = torch.cat([x_text, x_vis, x_meta], dim=-1)
        return self.net(x)


def extract_feature_vectors(
    bundle=None,
    official_stats=None,
    claim_intel=None,
    media_info=None,
    spectral=None,
    cross_modal=None,
    kinematics=None,
    arg_res=None,
    op_report=None,
    conformal=None,
    text_len=0,
):
    """Pack live pipeline signals into normalized (text, visual, meta, mask) vectors."""
    bundle = bundle or {}
    contra = bundle.get("contradicting") or []
    supp = bundle.get("supporting") or []
    ctx = bundle.get("context") or []

    c_conf = max([float(x.get("confidence", 0.0)) for x in contra], default=0.0)
    s_conf = max([float(x.get("confidence", 0.0)) for x in supp], default=0.0)
    fc_ref = 1.0 if any(x.get("stance") == "FACT_CHECK_REFUTED" for x in contra) else 0.0
    fc_ver = 1.0 if any(x.get("stance") == "FACT_CHECK_VERIFIED" for x in supp) else 0.0
    ci = claim_intel or {}
    subj = float(ci.get("subjectivity_prob", 0.5))
    cw = float(ci.get("checkworthy_prob", 0.5))
    manip = ci.get("manipulation_scores") or {}
    manip_max = max([float(v) for k, v in manip.items() if k != "neutral_reporting"], default=0.0)
    stat_sc = 0.5
    if official_stats and official_stats.get("stat_credibility_score") is not None:
        stat_sc = float(official_stats["stat_credibility_score"]) / 100.0
    arg_ref = 1.0 if (arg_res and arg_res.get("verdict") == "REFUTED") else 0.0
    arg_sup = 1.0 if (arg_res and arg_res.get("verdict") == "SUPPORTED") else 0.0

    text_present = 1.0 if (text_len > 0 or contra or supp or ctx or claim_intel) else 0.0
    x_text = [
        min(1.0, len(contra) / 4.0),
        min(1.0, len(supp) / 4.0),
        c_conf,
        s_conf,
        max(fc_ref, arg_ref),
        max(fc_ver, arg_sup),
        subj,
        cw,
        manip_max,
        stat_sc,
    ]

    mi = media_info or {}
    sp = spectral or {}
    cm = cross_modal or {}
    vk = kinematics or {}
    al = cm.get("image_text_alignment") or {}
    tp = cm.get("temporal_consistency") or {}
    rppg = vk.get("rppg") or {}
    ls = vk.get("lip_sync") or {}

    v_fake = mi.get("video_fake_prob")
    i_fake = mi.get("image_fake_prob")
    a_fake = mi.get("audio_fake_prob")
    vis_fake = float(v_fake if v_fake is not None else (i_fake if i_fake is not None else 0.0))
    freq_anom = float(sp.get("heuristic_spectral_score", 0.0))
    dino_risk = float((sp.get("dinov2_rigid") or {}).get("ood_synthetic_risk", 0.0))
    ela_risk = float((mi.get("ela_forensics") or {}).get("localized_tamper_risk", 0.0))
    kin_anom = float(vk.get("kinematic_anomaly_score", 0.0))
    lip_anom = float(ls.get("anomaly_score", 0.0)) if ls else 0.0
    rppg_anom = float(rppg.get("anomaly_score", 0.0)) if rppg.get("available") else 0.0
    aud_fake = float(a_fake) if a_fake is not None else 0.0

    vis_present = 1.0 if (v_fake is not None or i_fake is not None or a_fake is not None or bool(sp) or bool(vk)) else 0.0
    x_vis = [vis_fake, aud_fake, freq_anom, dino_risk, ela_risk, kin_anom, lip_anom, rppg_anom]

    ooc_risk = 1.0 if al.get("out_of_context_risk") else (1.0 - float(al.get("relative_vs_foil_prob", 0.5)) if al else 0.0)
    splice_risk = 1.0 if tp.get("splice_alert") else 0.0
    pv = mi.get("provenance") or {}
    c2pa_ai = 1.0 if (pv.get("c2pa") or {}).get("ai_generated_declared") else 0.0
    meta_risk = float((pv.get("metadata") or {}).get("metadata_risk", 0.0))
    recycled = 1.0 if (pv.get("vault") or {}).get("recycled_hit") else 0.0
    op_risk = 0.5
    if op_report and op_report.get("account_score") is not None:
        op_risk = 1.0 - float(op_report["account_score"]) / 100.0
    ef_risk = 0.0
    if op_report and (op_report.get("engagement_farming") or {}).get("engagement_farming_score") is not None:
        ef_risk = float(op_report["engagement_farming"]["engagement_farming_score"]) / 100.0
    ent = float((conformal or {}).get("normalized_entropy", 0.5))

    meta_present = 1.0 if (bool(al) or bool(pv) or bool(op_report) or bool(tp)) else 0.0
    x_meta = [ooc_risk, splice_risk, c2pa_ai, meta_risk, recycled, op_risk, ef_risk, ent]

    return (
        np.asarray(x_text, dtype=np.float32),
        np.asarray(x_vis, dtype=np.float32),
        np.asarray(x_meta, dtype=np.float32),
        np.asarray([text_present, vis_present, meta_present], dtype=np.float32),
    )


def _load_checkpoint():
    global _cached_model, _cached_meta
    if not os.path.isfile(CHECKPOINT_PATH):
        return None, None
    with _model_lock:
        if _cached_model is not None:
            return _cached_model, _cached_meta
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        model = EviCrossModalNet(
            text_dim=ckpt.get("text_dim", TEXT_DIM),
            visual_dim=ckpt.get("visual_dim", VISUAL_DIM),
            meta_dim=ckpt.get("meta_dim", META_DIM),
            d_model=ckpt.get("d_model", 64),
            num_heads=ckpt.get("num_heads", 4),
            num_classes=len(CLASSES),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _cached_model = model
        _cached_meta = {
            "temperature": float(ckpt.get("temperature", 1.0)),
            "data_source": ckpt.get("data_source", "synthetic_demo"),
            "val_macro_f1": ckpt.get("val_macro_f1"),
            "trained_at_utc": ckpt.get("trained_at_utc"),
        }
        return _cached_model, _cached_meta


def reload_checkpoint():
    global _cached_model, _cached_meta
    with _model_lock:
        _cached_model = None
        _cached_meta = None
    return _load_checkpoint()


def predict_evidential(x_text, x_vis, x_meta, mask):
    model, meta = _load_checkpoint()
    if model is None:
        return {
            "checkpoint_loaded": False,
            "note": "Run `python train_dl_capstone.py --mode synthetic_demo` (or pass `--dataset-csv`) to train and load EviCrossModalNet.",
        }
    with torch.no_grad():
        t = torch.tensor(x_text, dtype=torch.float32).unsqueeze(0)
        v = torch.tensor(x_vis, dtype=torch.float32).unsqueeze(0)
        m = torch.tensor(x_meta, dtype=torch.float32).unsqueeze(0)
        mk = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        alpha, logits, gates, _ = model(t, v, m, mk, return_extras=True)

        alpha_np = alpha[0].numpy()
        s = float(np.sum(alpha_np))
        k = float(len(CLASSES))
        beliefs = {CLASSES[i]: round(float((alpha_np[i] - 1.0) / s), 4) for i in range(len(CLASSES))}
        expected_p = {CLASSES[i]: round(float(alpha_np[i] / s), 4) for i in range(len(CLASSES))}
        vacuity = round(k / s, 4)

        temp = max(0.25, float(meta["temperature"]))
        cal_probs = F.softmax(logits[0] / temp, dim=-1).numpy()
        cal_dict = {CLASSES[i]: round(float(cal_probs[i]), 4) for i in range(len(CLASSES))}
        pred_idx = int(np.argmax(alpha_np))
        gate_vals = gates[0].numpy()

    return {
        "checkpoint_loaded": True,
        "data_source": meta["data_source"],
        "predicted_class": CLASSES[pred_idx],
        "expected_probs": expected_p,
        "calibrated_probs": cal_dict,
        "belief_masses": beliefs,
        "vacuity_uncertainty": vacuity,
        "dirichlet_strength": round(s, 3),
        "abstain_flag": bool(vacuity >= 0.48),
        "temperature": round(temp, 3),
        "learned_gates": {
            "text": round(float(gate_vals[0]), 3),
            "visual": round(float(gate_vals[1]), 3),
            "meta_provenance": round(float(gate_vals[2]), 3),
        },
        "note": (
            "Weights trained on synthetic demo features — treat as pipeline proof-of-concept until retrained on labeled Fakeddit/FakeNewsNet/local CSV data."
            if meta["data_source"] == "synthetic_demo"
            else "Weights trained on custom labeled dataset CSV."
        ),
    }
