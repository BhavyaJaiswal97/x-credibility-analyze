"""Pure-PyTorch Graph Attention Network (GAT) for account/bot/fraud subgraph scoring."""

import os
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_TYPES = ("ACCOUNT", "POST", "DOMAIN", "RISK_POLICY", "EVIDENCE_SOURCE", "MENTION", "HASHTAG")
NODE_FEAT_DIM = len(NODE_TYPES) + 5  # 12 features per node
GAT_CHECKPOINT_PATH = os.path.expanduser("~/x-credibility-analyzer/models/gat_account_best.pt")

_gat_model = None
_gat_meta = None
_gat_lock = threading.Lock()


class MaskedGATLayer(nn.Module):
    """Multi-head masked graph attention layer in pure PyTorch (CPU-friendly, zero extra C++ deps)."""

    def __init__(self, in_dim, out_dim, num_heads=2, dropout=0.15, concat=True):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.concat = concat
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        # x: (N, F_in), adj: (N, N) binary with self-loops
        n = x.shape[0]
        h = self.W(x).view(n, self.num_heads, self.out_dim)  # (N, H, D)
        src_s = (h * self.a_src.unsqueeze(0)).sum(dim=-1)  # (N, H)
        dst_s = (h * self.a_dst.unsqueeze(0)).sum(dim=-1)  # (N, H)
        e = F.leaky_relu(src_s.unsqueeze(1) + dst_s.unsqueeze(0), negative_slope=0.2)  # (N, N, H)
        mask = (adj > 0.5).unsqueeze(-1)
        e = e.masked_fill(~mask, -1e9)
        alpha = F.softmax(e, dim=1)  # attend over neighbors j (dim=1) for node i
        alpha = self.drop(alpha)
        out = torch.einsum("ijh,jhd->ihd", alpha, h)  # (N, H, D)
        mean_attn = alpha.mean(dim=-1)  # (N, N)
        if self.concat:
            return out.reshape(n, self.num_heads * self.out_dim), mean_attn
        return out.mean(dim=1), mean_attn


class SimpleGATAccountNet(nn.Module):
    """2-layer GAT with account-root + global-mean readout for malicious subgraph detection."""

    def __init__(self, in_dim=NODE_FEAT_DIM, hidden=16, num_heads=2, dropout=0.15):
        super().__init__()
        self.gat1 = MaskedGATLayer(in_dim, hidden, num_heads=num_heads, dropout=dropout, concat=True)
        self.gat2 = MaskedGATLayer(hidden * num_heads, hidden, num_heads=1, dropout=dropout, concat=False)
        self.norm1 = nn.LayerNorm(hidden * num_heads)
        self.cls_head = nn.Sequential(
            nn.Linear(hidden * 2, 24),
            nn.ELU(),
            nn.Linear(24, 1),
        )

    def forward(self, x, adj, root_idx=0):
        h1, a1 = self.gat1(x, adj)
        h1 = F.elu(self.norm1(h1))
        h2, a2 = self.gat2(h1, adj)
        root_h = h2[root_idx]
        mean_h = h2.mean(dim=0)
        logit = self.cls_head(torch.cat([root_h, mean_h], dim=-1)).squeeze(-1)
        return logit, a1, a2


def build_graph_tensors_from_dto(graph_dto):
    nodes = graph_dto.get("nodes") or []
    edges = graph_dto.get("edges") or []
    n = len(nodes)
    if n == 0:
        return None, None, 0, []
    id_to_idx = {nd["id"]: i for i, nd in enumerate(nodes)}
    deg = np.zeros(n, dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)
    for e in edges:
        u = id_to_idx.get(e.get("source"))
        v = id_to_idx.get(e.get("target"))
        if u is None or v is None:
            continue
        adj[u, v] = 1.0
        adj[v, u] = 1.0
        deg[u] += 1.0
        deg[v] += 1.0
    max_deg = max(1.0, float(np.max(deg)))

    feats = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    for i, nd in enumerate(nodes):
        ntype = nd.get("type", "POST")
        if ntype in NODE_TYPES:
            feats[i, NODE_TYPES.index(ntype)] = 1.0
        off = len(NODE_TYPES)
        meta = nd.get("meta") or {}
        feats[i, off + 0] = min(1.0, max(0.0, float(nd.get("risk", 0.0)) / 100.0))
        feats[i, off + 1] = deg[i] / max_deg
        feats[i, off + 2] = 1.0 if meta.get("is_funnel") else 0.0
        feats[i, off + 3] = min(1.0, float(meta.get("fraud_score", 0.0)))
        feats[i, off + 4] = min(1.0, float(meta.get("rage_score", 0.0)))

    root_idx = id_to_idx.get("ACCT", 0)
    return torch.tensor(feats), torch.tensor(adj), root_idx, nodes


def _load_gat():
    global _gat_model, _gat_meta
    if not os.path.isfile(GAT_CHECKPOINT_PATH):
        return None, None
    with _gat_lock:
        if _gat_model is not None:
            return _gat_model, _gat_meta
        ckpt = torch.load(GAT_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        model = SimpleGATAccountNet(in_dim=ckpt.get("in_dim", NODE_FEAT_DIM))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _gat_model = model
        _gat_meta = {"data_source": ckpt.get("data_source", "synthetic_demo"), "val_auc": ckpt.get("val_auc")}
        return _gat_model, _gat_meta


def reload_gat_checkpoint():
    global _gat_model, _gat_meta
    with _gat_lock:
        _gat_model = None
        _gat_meta = None
    return _load_gat()


def score_account_with_gat(graph_dto):
    model, meta = _load_gat()
    if model is None:
        return {
            "checkpoint_loaded": False,
            "note": "Run `python train_dl_capstone.py --mode synthetic_demo` (or train on TwiBot-22 graphs) to enable GAT scoring.",
        }
    x, adj, root_idx, nodes = build_graph_tensors_from_dto(graph_dto)
    if x is None:
        return {"checkpoint_loaded": False, "note": "Empty graph."}
    with torch.no_grad():
        logit, a1, _ = model(x, adj, root_idx=root_idx)
        prob = float(torch.sigmoid(logit).item())
        root_attn = a1[root_idx].numpy()

    ranked = sorted(
        [
            {"node_id": nodes[i]["id"], "label": nodes[i]["label"], "type": nodes[i]["type"], "attention": round(float(root_attn[i]), 3)}
            for i in range(len(nodes)) if i != root_idx
        ],
        key=lambda r: r["attention"],
        reverse=True,
    )[:5]

    return {
        "checkpoint_loaded": True,
        "data_source": meta["data_source"],
        "gat_malicious_prob": round(prob, 4),
        "gat_risk_score": round(prob * 100.0, 1),
        "verdict": "HIGH_RISK_SUBGRAPH" if prob >= 0.65 else ("MODERATE_SUBGRAPH" if prob >= 0.40 else "BENIGN_SUBGRAPH"),
        "top_attention_nodes": ranked,
        "note": (
            "GAT weights trained on synthetic demo subgraphs — retrain on TwiBot-22 / labeled moderation graphs for deployment benchmarks."
            if meta["data_source"] == "synthetic_demo"
            else "GAT weights trained on labeled graph dataset."
        ),
    }
