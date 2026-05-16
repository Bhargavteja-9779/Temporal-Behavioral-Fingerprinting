"""models.py
=========================================================================
All model architectures. Pure-PyTorch (no torch-geometric / DGL) so the
project installs cleanly on macOS / Apple Silicon.

Models:
  1. LogisticRegressionWrapper  (sklearn baseline)
  2. RandomForestWrapper        (sklearn baseline)
  3. MLPClassifier              (PyTorch — static features)
  4. GRUSequenceClassifier      (temporal sequence)
  5. AttnGRUClassifier          (attention-augmented sequence)
  6. TransformerEncoderClassifier
  7. GraphAttentionClassifier   (custom GAT — provenance graph)
  8. SSLBehavioralEncoder       (masked-event self-supervised pretraining
                                 + classifier head for fine-tuning)
=========================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
# =========================================================================
# sklearn wrappers — exposed with a uniform interface
# =========================================================================
class SklearnModelWrapper:
    """Unified wrapper so the training loop can treat all models alike."""
    def __init__(self, model: Any):
        self.model = model
        self.is_torch = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:

        if hasattr(self.model, "predict_proba"):

            prob = self.model.predict_proba(X)[:, 1]

        elif hasattr(self.model, "decision_function"):

            scores = self.model.decision_function(X)

            prob = 1.0 / (1.0 + np.exp(-scores))

        else:

            prob = self.predict(X).astype(float)

    # ---------------------------------------------------------
    # Numerical stability cleanup
    # ---------------------------------------------------------
        prob = np.nan_to_num(
            prob,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

        # Clamp to valid probability range
        prob = np.clip(prob, 0.0, 1.0)

        return prob

def build_logreg(cfg: Dict[str, Any], seed: int) -> SklearnModelWrapper:

    m = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),

        (
            "clf",
            LogisticRegression(
                max_iter=5000,
                solver="saga",
                class_weight="balanced",
                random_state=seed,
                verbose=0,
            ),
        ),
    ])

    return SklearnModelWrapper(m)


def build_random_forest(cfg: Dict[str, Any], seed: int) -> SklearnModelWrapper:
    mc = cfg["models"]["random_forest"]
    m = RandomForestClassifier(
        n_estimators=int(mc.get("n_estimators", 300)),
        max_depth=int(mc.get("max_depth", 16)),
        class_weight=cfg["dataset"].get("class_weighting", "balanced"),
        random_state=seed, n_jobs=-1,
    )
    return SklearnModelWrapper(m)


# =========================================================================
# Torch base class
# =========================================================================
class TorchClassifier(nn.Module):
    """Marker base class with a uniform `forward` returning logits (B, 2)."""
    is_torch = True
    accepts: Tuple[str, ...] = ("static",)  # which inputs this model consumes

    @torch.no_grad()
    def predict_proba(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        logits = self.forward(batch)
        return F.softmax(logits, dim=-1)[:, 1]


# =========================================================================
# (3) MLP — static features only
# =========================================================================
class MLPClassifier(TorchClassifier):
    accepts = ("static",)

    def __init__(self, n_static: int, hidden: List[int], dropout: float = 0.2, n_classes: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        prev = n_static
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["static"])


# =========================================================================
# (4) GRU sequence classifier
# =========================================================================
class GRUSequenceClassifier(TorchClassifier):
    accepts = ("seq_tokens", "seq_event_feat", "phase")

    def __init__(
        self, n_vocab: int, n_event_feat: int, hidden: int = 128,
        num_layers: int = 2, dropout: float = 0.2, n_classes: int = 2,
        emb_dim: int = 32,
    ):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb_dim, padding_idx=0)
        self.phase_emb = nn.Embedding(3, 4)  # 0/1/pad
        in_dim = emb_dim + 4 + n_event_feat
        self.gru = nn.GRU(in_dim, hidden, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes),
        )

    def _encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        tok = batch["seq_tokens"].long()
        phase = batch["phase"].long().clamp(0, 2)
        ev = batch["seq_event_feat"].float()
        x = torch.cat([self.emb(tok), self.phase_emb(phase), ev], dim=-1)
        _, h = self.gru(x)
        return h[-1]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self._encode(batch))


# =========================================================================
# (5) Attention-augmented GRU
# =========================================================================
class AttnGRUClassifier(TorchClassifier):
    accepts = ("seq_tokens", "seq_event_feat", "phase")

    def __init__(
        self, n_vocab: int, n_event_feat: int, hidden: int = 128,
        num_layers: int = 2, dropout: float = 0.2, n_classes: int = 2,
        emb_dim: int = 32,
    ):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb_dim, padding_idx=0)
        self.phase_emb = nn.Embedding(3, 4)
        in_dim = emb_dim + 4 + n_event_feat
        self.gru = nn.GRU(in_dim, hidden, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, bidirectional=True)
        self.attn_q = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2), nn.Dropout(dropout), nn.Linear(hidden * 2, n_classes),
        )
        self.last_attn: Optional[torch.Tensor] = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        tok = batch["seq_tokens"].long()
        phase = batch["phase"].long().clamp(0, 2)
        ev = batch["seq_event_feat"].float()
        x = torch.cat([self.emb(tok), self.phase_emb(phase), ev], dim=-1)
        out, _ = self.gru(x)
        scores = self.attn_q(out).squeeze(-1)
        attn = torch.softmax(scores, dim=-1)
        self.last_attn = attn.detach()
        ctx = (out * attn.unsqueeze(-1)).sum(dim=1)
        return self.head(ctx)


# =========================================================================
# (6) Transformer encoder
# =========================================================================
class TransformerEncoderClassifier(TorchClassifier):
    accepts = ("seq_tokens", "seq_event_feat", "phase")

    def __init__(
        self, n_vocab: int, n_event_feat: int, d_model: int = 128, nhead: int = 4,
        num_layers: int = 3, dropout: float = 0.2, n_classes: int = 2,
        max_len: int = 512,
    ):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d_model - 8 - n_event_feat, padding_idx=0)
        self.phase_emb = nn.Embedding(3, 8)
        self.pos = nn.Parameter(
            torch.randn(1, max_len, d_model) * 0.02
        )
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes),
        )
        self.d_model = d_model

    def _encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        tok = batch["seq_tokens"].long()
        phase = batch["phase"].long().clamp(0, 2)
        ev = batch["seq_event_feat"].float()
        B, L = tok.shape
        x = torch.cat([self.emb(tok), self.phase_emb(phase), ev], dim=-1)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos[:, : x.size(1)]
        x = self.encoder(x)
        return x[:, 0]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self._encode(batch))


# =========================================================================
# (7) Graph Attention Network — custom implementation
# =========================================================================
class GATLayer(nn.Module):
    """Single-head GAT layer for sparse (edge_index, x) batches."""
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.a_src = nn.Parameter(torch.zeros(heads, out_dim))
        self.a_dst = nn.Parameter(torch.zeros(heads, out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """x: (N, in_dim); edge_index: (2, E). Returns (N, heads*out_dim)."""
        N = x.size(0)
        H, D = self.heads, self.out_dim
        Wx = self.W(x).view(N, H, D)
        if edge_index.numel() == 0:
            return Wx.reshape(N, H * D)
        src, dst = edge_index[0], edge_index[1]
        # Attention coefficients per head per edge.
        e_src = (Wx[src] * self.a_src).sum(dim=-1)  # (E, H)
        e_dst = (Wx[dst] * self.a_dst).sum(dim=-1)
        e = F.leaky_relu(e_src + e_dst, negative_slope=0.2)
        # Softmax over edges grouped by destination.
        e = e - e.max()
        e_exp = torch.exp(e)
        denom = torch.zeros(N, H, device=x.device).index_add_(0, dst, e_exp) + 1e-9
        alpha = e_exp / denom[dst]
        alpha = self.drop(alpha)
        msg = Wx[src] * alpha.unsqueeze(-1)
        out = torch.zeros(N, H, D, device=x.device).index_add_(0, dst, msg)
        # Residual on self-loops: include source-of-self contribution.
        out = out + Wx
        return out.reshape(N, H * D)


class GraphAttentionClassifier(TorchClassifier):
    accepts = ("graph",)

    def __init__(
        self, n_node_feat: int, hidden: int = 64, heads: int = 4,
        num_layers: int = 2, dropout: float = 0.2, n_classes: int = 2,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = n_node_feat
        for _ in range(num_layers):
            layers.append(GATLayer(in_dim, hidden, heads=heads, dropout=dropout))
            in_dim = hidden * heads
        self.gat_layers = nn.ModuleList(layers)
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, n_classes),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """batch['graph'] is a list of (edge_index, node_features) tuples,
        already moved to the model device by the dataloader collate fn."""
        graphs = batch["graph"]
        outs = []
        for ei, x in graphs:
            h = x
            for layer in self.gat_layers:
                h = F.gelu(layer(h, ei))
            outs.append(h.mean(dim=0))
        ctx = torch.stack(outs, dim=0)
        return self.head(ctx)


# =========================================================================
# (8) Self-supervised behavioral encoder
# =========================================================================
class SSLBehavioralEncoder(TorchClassifier):
    """Masked-event modeling: predict masked tokens from context.
    During fine-tuning, the encoder is reused with a classification head.
    """
    accepts = ("seq_tokens", "seq_event_feat", "phase")

    def __init__(
        self, n_vocab: int, n_event_feat: int, d_model: int = 128, nhead: int = 4,
        num_layers: int = 3, dropout: float = 0.2, n_classes: int = 2,
        max_len: int = 512, mask_token_id: int = 0,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.mask_token_id = mask_token_id
        emb_dim = d_model - 8 - n_event_feat
        self.emb = nn.Embedding(n_vocab + 1, emb_dim, padding_idx=0)  # +1 for [MASK]
        self.phase_emb = nn.Embedding(3, 8)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        # SSL head: token prediction.
        self.mlm_head = nn.Linear(d_model, n_vocab + 1)
        # Classification head (fine-tune).
        self.clf_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes),
        )
        self.d_model = d_model
        self.MASK = n_vocab  # mask token id at position n_vocab

    def _embed(self, tok: torch.Tensor, phase: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.emb(tok), self.phase_emb(phase.clamp(0, 2)), ev], dim=-1)
        return x

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos[:, : x.size(1)]
        return self.encoder(x)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Classification forward (fine-tune mode)."""
        tok = batch["seq_tokens"].long()
        phase = batch["phase"].long()
        ev = batch["seq_event_feat"].float()
        x = self._embed(tok, phase, ev)
        h = self._backbone(x)
        return self.clf_head(h[:, 0])

    def pretrain_step(
        self, batch: Dict[str, torch.Tensor], mask_ratio: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        tok = batch["seq_tokens"].long()
        phase = batch["phase"].long()
        ev = batch["seq_event_feat"].float()
        B, L = tok.shape
        device = tok.device
        mask = (torch.rand(B, L, device=device) < mask_ratio) & (tok > 0)
        targets = tok.clone()
        tok_in = torch.where(mask, torch.full_like(tok, self.MASK), tok)
        x = self._embed(tok_in, phase, ev)
        h = self._backbone(x)
        # Drop the CLS position for token prediction.
        logits = self.mlm_head(h[:, 1:])  # (B, L, V+1)
        loss = F.cross_entropy(
            logits.reshape(-1, self.n_vocab + 1),
            targets.reshape(-1),
            reduction="none",
        )
        loss = (loss.reshape(B, L) * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            acc = ((preds == targets) & mask).float().sum() / mask.float().sum().clamp_min(1.0)
        return loss, {"mlm_loss": float(loss.item()), "mlm_acc": float(acc.item())}


# =========================================================================
# Model factory
# =========================================================================
def build_model(name: str, cfg: Dict[str, Any], data_meta: Dict[str, Any], seed: int):
    """Construct any model by name. Returns either a SklearnModelWrapper or
    a TorchClassifier instance. Caller is responsible for .to(device)."""
    n_static = int(data_meta["n_static"])
    n_event = int(data_meta["n_event_features"])
    n_node = int(data_meta["n_node_features"])
    n_vocab = max(64, int(data_meta["n_syscall_classes"]))
    max_len = int(data_meta["sequence_length"]) + 1  # +1 for CLS

    if name == "logreg":
        return build_logreg(cfg, seed)
    if name == "random_forest":
        return build_random_forest(cfg, seed)

    mcfg = cfg["models"].get(name, {})
    if name == "mlp":
        return MLPClassifier(
            n_static=n_static,
            hidden=list(mcfg.get("hidden", [256, 128, 64])),
            dropout=float(mcfg.get("dropout", 0.2)),
        )
    if name == "gru":
        return GRUSequenceClassifier(
            n_vocab=n_vocab, n_event_feat=n_event,
            hidden=int(mcfg.get("hidden", 128)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dropout=float(mcfg.get("dropout", 0.2)),
        )
    if name == "attn_gru":
        return AttnGRUClassifier(
            n_vocab=n_vocab, n_event_feat=n_event,
            hidden=int(mcfg.get("hidden", 128)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dropout=float(mcfg.get("dropout", 0.2)),
        )
    if name == "transformer":
        return TransformerEncoderClassifier(
            n_vocab=n_vocab, n_event_feat=n_event,
            d_model=int(mcfg.get("d_model", 128)),
            nhead=int(mcfg.get("nhead", 4)),
            num_layers=int(mcfg.get("num_layers", 3)),
            dropout=float(mcfg.get("dropout", 0.2)),
            max_len=max_len,
        )
    if name == "gat":
        return GraphAttentionClassifier(
            n_node_feat=n_node,
            hidden=int(mcfg.get("hidden", 64)),
            heads=int(mcfg.get("heads", 4)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dropout=float(mcfg.get("dropout", 0.2)),
        )
    if name == "ssl_encoder":
        return SSLBehavioralEncoder(
            n_vocab=n_vocab, n_event_feat=n_event,
            d_model=int(mcfg.get("d_model", 128)),
            nhead=int(mcfg.get("nhead", 4)),
            num_layers=int(mcfg.get("num_layers", 3)),
            dropout=float(mcfg.get("dropout", 0.2)),
            max_len=max_len,
        )
    raise ValueError(f"Unknown model: {name}")


def model_param_count(m) -> int:
    if hasattr(m, "is_torch") and m.is_torch:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    return -1  # sklearn — not reported as a single number


