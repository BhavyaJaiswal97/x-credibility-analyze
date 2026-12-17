"""Reproducible PyTorch training, temperature-scaling calibration, 5-way ablation & GAT trainer."""

import argparse
import csv
import json
import math
import os
import random
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.evidential_fusion_net import (
    CLASSES,
    CHECKPOINT_PATH,
    META_DIM,
    TEXT_DIM,
    VISUAL_DIM,
    AblationBaselineNet,
    EviCrossModalNet,
    edl_mse_kl_loss,
)
from src.gnn_account_net import GAT_CHECKPOINT_PATH, NODE_FEAT_DIM, SimpleGATAccountNet

MODELS_DIR = os.path.expanduser("~/x-credibility-analyzer/models")
REPORTS_DIR = os.path.expanduser("~/x-credibility-analyzer/reports")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece_brier(probs, labels, n_bins=10):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)

    ece = 0.0
    bin_accs, bin_confs, bin_edges = [], [], np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if np.any(in_bin):
            ba = float(np.mean(accs[in_bin]))
            bc = float(np.mean(confs[in_bin]))
            ece += (float(np.sum(in_bin)) / len(labels)) * abs(ba - bc)
            bin_accs.append(ba)
            bin_confs.append(bc)
        else:
            bin_accs.append(None)
            bin_confs.append(None)

    y_oh = np.eye(probs.shape[1])[labels]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    return round(ece, 4), round(brier, 4), bin_accs, bin_confs, bin_edges.tolist()


def fit_temperature(val_logits, val_labels):
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    best_t, best_nll = 1.0, 1e9
    for t_cand in np.linspace(0.4, 3.0, 53):
        nll = float(F.cross_entropy(logits_t / float(t_cand), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    return best_t


def make_synthetic_multimodal_data(n=1500, seed=42):
    """Realistic noisy synthetic dataset with modality missingness for pipeline validation."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n)
    x_text = np.zeros((n, TEXT_DIM), dtype=np.float32)
    x_vis = np.zeros((n, VISUAL_DIM), dtype=np.float32)
    x_meta = np.zeros((n, META_DIM), dtype=np.float32)
    mask = np.ones((n, 3), dtype=np.float32)

    for i, y in enumerate(labels):
        if y == 0:  # REAL
            x_text[i] = [0.05, 0.72, 0.12, 0.80, 0.02, 0.65, 0.25, 0.75, 0.15, 0.88]
            x_vis[i] = [0.14, 0.12, 0.22, 0.18, 0.20, 0.15, 0.14, 0.22]
            x_meta[i] = [0.12, 0.05, 0.02, 0.12, 0.03, 0.16, 0.12, 0.18]
        elif y == 1:  # FAKE / SYNTHETIC
            x_text[i] = [0.68, 0.08, 0.78, 0.14, 0.62, 0.02, 0.72, 0.82, 0.68, 0.22]
            x_vis[i] = [0.76, 0.62, 0.66, 0.64, 0.58, 0.60, 0.55, 0.58]
            x_meta[i] = [0.35, 0.28, 0.35, 0.62, 0.22, 0.74, 0.68, 0.32]
        else:  # MISLEADING_OOC (real image/video, deceptive caption/recycled)
            x_text[i] = [0.42, 0.22, 0.56, 0.30, 0.35, 0.04, 0.66, 0.74, 0.58, 0.38]
            x_vis[i] = [0.22, 0.18, 0.28, 0.24, 0.34, 0.25, 0.20, 0.28]
            x_meta[i] = [0.80, 0.58, 0.05, 0.42, 0.72, 0.60, 0.56, 0.48]

        # Add realistic noise & modality missingness
        x_text[i] += rng.normal(0, 0.24, TEXT_DIM)
        x_vis[i] += rng.normal(0, 0.25, VISUAL_DIM)
        x_meta[i] += rng.normal(0, 0.23, META_DIM)
        if rng.random() < 0.28:
            mask[i, 1] = 0.0
            x_vis[i] = 0.0
        if rng.random() < 0.18:
            mask[i, 2] = 0.0
            x_meta[i] = 0.0

    x_text = np.clip(x_text, 0.0, 1.0)
    x_vis = np.clip(x_vis, 0.0, 1.0)
    x_meta = np.clip(x_meta, 0.0, 1.0)
    return x_text, x_vis, x_meta, mask, labels.astype(np.int64)


def load_csv_dataset(csv_path):
    """Load real feature CSV with columns t0..t9, v0..v7, m0..m7, mk0..mk2, label (0/1/2)."""
    xt, xv, xm, mk, ys = [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            xt.append([float(row[f"t{i}"]) for i in range(TEXT_DIM)])
            xv.append([float(row[f"v{i}"]) for i in range(VISUAL_DIM)])
            xm.append([float(row[f"m{i}"]) for i in range(META_DIM)])
            mk.append([float(row[f"mk{i}"]) for i in range(3)])
            ys.append(int(row["label"]))
    return (
        np.asarray(xt, dtype=np.float32),
        np.asarray(xv, dtype=np.float32),
        np.asarray(xm, dtype=np.float32),
        np.asarray(mk, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
    )


def eval_logits_metrics(logits, labels, temp=1.0):
    probs = F.softmax(torch.tensor(logits, dtype=torch.float32) / temp, dim=-1).numpy()
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, average="macro"))
    try:
        auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = None
    ece, brier, _, _, _ = compute_ece_brier(probs, labels)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "macro_auroc": round(auc, 4) if auc is not None else None,
        "ece": ece,
        "brier": brier,
    }, probs, preds


def train_baseline(mode, train_dl, val_tensors, test_tensors, epochs=24, lr=2e-3):
    model = AblationBaselineNet(mode=mode)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best_f1, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for bt, bv, bm, bmk, by in train_dl:
            opt.zero_grad()
            loss = F.cross_entropy(model(bt, bv, bm, bmk), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = model(*val_tensors[:4]).numpy()
            vf1 = f1_score(val_tensors[4].numpy(), np.argmax(vl, axis=1), average="macro")
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tl = model(*test_tensors[:4]).numpy()
    metrics, _, _ = eval_logits_metrics(tl, test_tensors[4].numpy())
    return metrics


def train_evidential(train_dl, val_tensors, test_tensors, epochs=40, lr=2.5e-3):
    model = EviCrossModalNet(d_model=64, num_heads=4, num_classes=3, dropout=0.20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = {"train_loss": [], "val_macro_f1": []}
    best_f1, best_state = -1.0, None

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for bt, bv, bm, bmk, by in train_dl:
            opt.zero_grad()
            alpha, _ = model(bt, bv, bm, bmk)
            loss = edl_mse_kl_loss(alpha, by, epoch_ratio=(ep + 1) / max(1, epochs * 0.7), kl_weight=0.22)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * len(by)
        sched.step()
        ep_loss /= len(train_dl.dataset)
        model.eval()
        with torch.no_grad():
            va, vl = model(*val_tensors[:4])
            vp = va.numpy() / va.numpy().sum(axis=1, keepdims=True)
            vf1 = float(f1_score(val_tensors[4].numpy(), np.argmax(vp, axis=1), average="macro"))
        history["train_loss"].append(round(ep_loss, 4))
        history["val_macro_f1"].append(round(vf1, 4))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va, vl = model(*val_tensors[:4])
        ta, tl = model(*test_tensors[:4])

    temp = fit_temperature(vl.numpy(), val_tensors[4].numpy())
    raw_metrics, raw_probs, raw_preds = eval_logits_metrics(tl.numpy(), test_tensors[4].numpy(), temp=1.0)
    cal_metrics, cal_probs, _ = eval_logits_metrics(tl.numpy(), test_tensors[4].numpy(), temp=temp)

    # Evidential vacuity selective prediction (abstain on highest 15% vacuity)
    s_test = ta.numpy().sum(axis=1)
    vac = 3.0 / s_test
    keep = vac <= np.percentile(vac, 85)
    sel_acc = float(accuracy_score(test_tensors[4].numpy()[keep], raw_preds[keep])) if np.any(keep) else raw_metrics["accuracy"]
    cal_metrics["selective_acc_85cov"] = round(sel_acc, 4)

    return model, history, temp, best_f1, raw_metrics, cal_metrics, raw_probs, cal_probs, test_tensors[4].numpy(), raw_preds


def train_synthetic_gat(data_source="synthetic_demo", epochs=35, seed=42):
    """Train pure-PyTorch SimpleGATAccountNet on synthetic account/spam/clean subgraphs."""
    rng = np.random.default_rng(seed)

    def make_graph(is_bad):
        n = int(rng.integers(5, 11))
        adj = np.eye(n, dtype=np.float32)
        x = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
        x[0, 0] = 1.0  # ACCOUNT root
        x[0, 7] = float(np.clip(rng.normal(0.75 if is_bad else 0.18, 0.16), 0.0, 1.0))
        for i in range(1, n):
            adj[0, i] = 1.0
            adj[i, 0] = 1.0
            ntype = int(rng.choice([1, 2, 3, 4], p=[0.45, 0.25, 0.20, 0.10] if is_bad else [0.65, 0.15, 0.02, 0.18]))
            x[i, ntype] = 1.0
            base_r = 0.72 if (is_bad and ntype in (1, 2, 3)) else 0.20
            x[i, 7] = float(np.clip(rng.normal(base_r, 0.18), 0.0, 1.0))
            x[i, 8] = float(rng.uniform(0.2, 1.0))
            x[i, 9] = 1.0 if (is_bad and ntype == 2 and rng.random() < 0.65) else 0.0
            x[i, 10] = float(np.clip(rng.normal(0.66 if is_bad else 0.14, 0.18), 0.0, 1.0))
            x[i, 11] = float(np.clip(rng.normal(0.60 if is_bad else 0.18, 0.20), 0.0, 1.0))
            if is_bad and i >= 2 and rng.random() < 0.45:
                adj[i, i - 1] = 1.0
                adj[i - 1, i] = 1.0
        return torch.tensor(x), torch.tensor(adj), float(1.0 if is_bad else 0.0)

    train_g = [make_graph(i % 2 == 1) for i in range(220)]
    val_g = [make_graph(i % 2 == 1) for i in range(60)]
    model = SimpleGATAccountNet(in_dim=NODE_FEAT_DIM)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        random.shuffle(train_g)
        model.train()
        for x, adj, y in train_g:
            opt.zero_grad()
            logit, _, _ = model(x, adj, root_idx=0)
            loss = F.binary_cross_entropy_with_logits(logit, torch.tensor(y))
            loss.backward()
            opt.step()
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, adj, y in val_g:
                logit, _, _ = model(x, adj, root_idx=0)
                ps.append(float(torch.sigmoid(logit).item()))
                ys.append(y)
        auc = float(roc_auc_score(ys, ps))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "in_dim": NODE_FEAT_DIM, "data_source": data_source, "val_auc": round(best_auc, 4)}, GAT_CHECKPOINT_PATH)
    return round(best_auc, 4)


def save_plots(history, y_true, y_pred, raw_probs, cal_probs, ablation_rows):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#c8c0b4"})

    # 1. Training curves
    fig, ax1 = plt.subplots(figsize=(7.2, 3.8))
    eps = range(1, len(history["train_loss"]) + 1)
    ax1.plot(eps, history["train_loss"], color="#b80f1d", lw=2, label="EDL Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="#b80f1d")
    ax2 = ax1.twinx()
    ax2.plot(eps, history["val_macro_f1"], color="#121212", lw=2, ls="--", label="Val Macro-F1")
    ax2.set_ylabel("Val Macro-F1", color="#121212")
    ax2.set_ylim(0.0, 1.02)
    fig.suptitle("EviCrossModalNet Training & Validation Curves", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, "training_curves.png"), dpi=140)
    plt.close(fig)

    # 2. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm_norm, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, fontsize=8.5)
    ax.set_yticklabels(CLASSES, fontsize=8.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True Label")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            col = "white" if cm_norm[i, j] > 0.55 else "#121212"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=col, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Test Confusion Matrix (EviCrossModalNet)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=140)
    plt.close(fig)

    # 3. Calibration reliability diagram
    r_ece, _, r_ba, r_bc, edges = compute_ece_brier(raw_probs, y_true, n_bins=8)
    c_ece, _, c_ba, c_bc, _ = compute_ece_brier(cal_probs, y_true, n_bins=8)
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ax.plot([0, 1], [0, 1], "--", color="#6b665f", label="Perfect Calibration")
    rx, ry = zip(*[(c, a) for c, a in zip(r_bc, r_ba) if c is not None])
    cx, cy = zip(*[(c, a) for c, a in zip(c_bc, c_ba) if c is not None])
    ax.plot(rx, ry, "o-", color="#6b665f", label=f"Uncalibrated (ECE={r_ece})")
    ax.plot(cx, cy, "s-", color="#b80f1d", label=f"Temp-Scaled (ECE={c_ece})")
    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Before vs. After Temp Scaling)", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, "calibration_reliability.png"), dpi=140)
    plt.close(fig)

    # 4. Ablation comparison bar chart
    names = [r["model"] for r in ablation_rows]
    f1s = [r["macro_f1"] for r in ablation_rows]
    colors = ["#c8c0b4", "#a89f92", "#6b665f", "#3d3a36", "#b80f1d"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bars = ax.barh(names, f1s, color=colors[:len(names)])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Held-Out Test Macro-F1")
    ax.set_title("5-Way Multimodal Architecture Ablation", fontweight="bold")
    for b, val in zip(bars, f1s):
        ax.text(val + 0.015, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, "ablation_bar.png"), dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["synthetic_demo", "csv"], default="synthetic_demo")
    parser.add_argument("--dataset-csv", default="")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)

    if args.mode == "csv":
        if not args.dataset_csv or not os.path.isfile(args.dataset_csv):
            raise SystemExit("Pass --dataset-csv path/to/data.csv when using --mode csv")
        xt, xv, xm, mk, ys = load_csv_dataset(args.dataset_csv)
        data_source = os.path.basename(args.dataset_csv)
    else:
        xt, xv, xm, mk, ys = make_synthetic_multimodal_data(n=1500, seed=args.seed)
        data_source = "synthetic_demo"

    n = len(ys)
    perm = np.random.default_rng(args.seed).permutation(n)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    def to_t(idxs):
        return (torch.tensor(xt[idxs]), torch.tensor(xv[idxs]), torch.tensor(xm[idxs]), torch.tensor(mk[idxs]), torch.tensor(ys[idxs]))

    tr_t, va_t, te_t = to_t(tr), to_t(va), to_t(te)
    tr_dl = DataLoader(TensorDataset(*tr_t), batch_size=32, shuffle=True)

    # 5-way ablation study
    m_text = train_baseline("text_only", tr_dl, va_t, te_t)
    m_vis = train_baseline("visual_only", tr_dl, va_t, te_t)
    m_cat = train_baseline("concat", tr_dl, va_t, te_t)
    model, hist, temp, best_vf1, m_evi_raw, m_evi_cal, raw_p, cal_p, y_true, y_pred = train_evidential(tr_dl, va_t, te_t, epochs=args.epochs)

    gat_auc = train_synthetic_gat(data_source=data_source, seed=args.seed)

    ablation_rows = [
        {"model": "1. Unimodal Text MLP", **m_text},
        {"model": "2. Unimodal Vision/Freq MLP", **m_vis},
        {"model": "3. Naive Concat MLP", **m_cat},
        {"model": "4. EviCrossModalNet (raw)", **m_evi_raw},
        {"model": "5. EviCrossModalNet + TempCal", **m_evi_cal},
    ]

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "text_dim": TEXT_DIM,
        "visual_dim": VISUAL_DIM,
        "meta_dim": META_DIM,
        "d_model": 64,
        "num_heads": 4,
        "temperature": temp,
        "data_source": data_source,
        "val_macro_f1": round(best_vf1, 4),
        "trained_at_utc": datetime.now(timezone.utc).isoformat()[:19],
    }, CHECKPOINT_PATH)

    save_plots(hist, y_true, y_pred, raw_p, cal_p, ablation_rows)

    report = {
        "data_source": data_source,
        "warning": (
            "Metrics below come from synthetic demo features to validate training, calibration, and ablation code. Re-run with --mode csv --dataset-csv <real_features.csv> for real benchmark claims in a report or viva."
            if data_source == "synthetic_demo"
            else f"Metrics computed on real CSV dataset: {data_source}"
        ),
        "splits": {"train": len(tr), "val": len(va), "test": len(te)},
        "temperature": round(temp, 3),
        "gat_val_auroc": gat_auc,
        "ablation": ablation_rows,
        "history": hist,
        "checkpoints": {
            "evicrossmodal": CHECKPOINT_PATH,
            "gat_account": GAT_CHECKPOINT_PATH,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat()[:19],
    }
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps({k: report[k] for k in ("data_source", "temperature", "gat_val_auroc", "ablation")}, indent=2))
    print(f"\nSaved checkpoints to {MODELS_DIR}/ and plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
