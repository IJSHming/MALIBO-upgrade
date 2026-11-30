"""Paper-Exact MALIBO Neural Meta-Training Engine (Pan et al., ICML 2024).

Shared cleanly across both 2D (D=18, B737B Plan B) and 3D (D=63, Bahaj 2007 Tidal Turbine):
- LFBOLoss: Eq. (2) & Eq. (6) softplus-stabilized utility-weighted classification loss;
- LatentSpaceRegularizer: Eq. (4) & Appendix C (Eq. 27-29) rank-ordered KS CDF + Frobenius
  covariance alignment toward N(0, I_d) with Monte-Carlo calibrated (lambda_KS, lambda_Cov);
- MALIBOTrainer: Adam(lr=1e-3, no weight_decay), ExponentialLR(0.999), batch_size=256,
  80/20 early stopping up to 2,048 epochs (Appendix G).
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import Dataset

from src.constrained_acquisition import feasible_anchored_lfbo_standardize


@dataclass
class MALIBOTrainConfig:
    lr: float = 1e-3
    lr_decay_factor: float = 0.999
    batch_size: int = 256
    epochs: int = 2048
    reg_lambda: float = 0.1
    gamma: float = 1.0 / 3.0
    early_stopping_patience: int = 80
    seed: int = 42
    device: str = "cuda"


class LFBOLoss(nn.Module):
    """Likelihood-Free Bayesian Optimization utility-weighted classification loss (Eq. 2 & 6)."""

    def forward(self, logits: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        weights = weights.view(-1)
        return (weights * F.softplus(-logits) + F.softplus(logits)).mean()


class LatentSpaceRegularizer(nn.Module):
    """Non-parametric rank-ordered KS + Covariance Gaussian prior regularizer (Eq. 4 & 27-29)."""

    def __init__(self, feature_dim: int = 50):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.register_buffer("identity", torch.eye(self.feature_dim))
        self.lambda_ks: Optional[float] = None
        self.lambda_cov: Optional[float] = None

    def _compute_ks_loss(self, Z: torch.Tensor) -> torch.Tensor:
        T, _ = Z.shape
        z_sorted, _ = torch.sort(Z, dim=0)
        ranks = (torch.arange(1, T + 1, dtype=Z.dtype, device=Z.device) - 0.5) / float(T)
        F_emp = ranks.unsqueeze(1)
        Phi_std = 0.5 * (1.0 + torch.erf(z_sorted * 0.7071067811865475))
        return torch.sum((F_emp - Phi_std) ** 2) / max(T, 1)

    def _compute_cov_loss(self, Z: torch.Tensor) -> torch.Tensor:
        T, d = Z.shape
        Z_centered = Z - Z.mean(dim=0, keepdim=True)
        cov = (Z_centered.T @ Z_centered) / max(T - 1, 1)
        ident = self.identity if (self.identity.shape == cov.shape and self.identity.device == cov.device) else torch.eye(d, dtype=cov.dtype, device=cov.device)
        return torch.sum((cov - ident) ** 2)

    def calibrate_coefficients(self, num_tasks: int, device: torch.device, num_samples: int = 200) -> Tuple[float, float]:
        ks_vals, cov_vals = [], []
        with torch.no_grad():
            for _ in range(max(1, num_samples)):
                Z_prior = torch.randn(num_tasks, self.feature_dim, device=device)
                ks_vals.append(self._compute_ks_loss(Z_prior).item())
                cov_vals.append(self._compute_cov_loss(Z_prior).item())
            base_ks = float(np.mean(ks_vals))
            base_cov = float(np.mean(cov_vals))
            self.lambda_ks = 1.0 / (2.0 * max(base_ks, 1e-6))
            self.lambda_cov = 1.0 / (2.0 * max(base_cov, 1e-6))
        return self.lambda_ks, self.lambda_cov

    def forward(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.lambda_ks is None or self.lambda_cov is None:
            self.calibrate_coefficients(Z.shape[0], Z.device)
        ks_loss = self._compute_ks_loss(Z)
        cov_loss = self._compute_cov_loss(Z)
        return self.lambda_ks * ks_loss + self.lambda_cov * cov_loss, ks_loss, cov_loss


class FlatMALIBODataset(Dataset):
    """Flattened in-memory LFBO meta-dataset with feasible-anchored scale-invariant standardization."""

    def __init__(
        self,
        tasks: List[Dict[str, Any]],
        gamma: float = 1.0 / 3.0,
        y_cap_minimization: float = 10.0,
        feas_y_min_threshold: float = 0.0,
    ):
        self.num_tasks = len(tasks)
        x_list, t_list, w_list = [], [], []
        for t_idx, task in enumerate(tasks):
            X_u = np.asarray(task["X_unit"], dtype=np.float32)
            y_min = np.asarray(task["Y_minimize"], dtype=np.float64)
            c_feas = (y_min < float(feas_y_min_threshold)).astype(np.float64)
            y_norm = feasible_anchored_lfbo_standardize(y_min, c_feas)
            tau = float(np.quantile(y_norm, gamma))
            w = np.maximum(tau - y_norm, 0.0).astype(np.float32)

            x_list.append(torch.from_numpy(X_u))
            t_list.append(torch.full((len(X_u),), t_idx, dtype=torch.long))
            w_list.append(torch.from_numpy(w))

        self.flat_x = torch.cat(x_list, dim=0)
        self.flat_task_idx = torch.cat(t_list, dim=0)
        self.flat_weights = torch.cat(w_list, dim=0)
        self.in_dim = int(self.flat_x.shape[-1])

    def __len__(self) -> int:
        return len(self.flat_x)

    def __getitem__(self, idx: int):
        return self.flat_x[idx], self.flat_task_idx[idx], self.flat_weights[idx]


def _model_forward_logits(model: nn.Module, bx: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
    """Unified forward logit computation for both MALIBOMetaModel2D and MALIBOMetaModel3D."""
    if hasattr(model, "phi_net"):
        return model(bx, task_idx=bt)
    phi, m_phi = model.extract_features(bx)
    z_t = model.task_embeddings[bt]
    return m_phi.squeeze(-1) + torch.sum(phi * z_t, dim=-1)


def train_malibo_model(
    model: nn.Module,
    dataset: FlatMALIBODataset,
    save_path: str,
    config: Optional[MALIBOTrainConfig] = None,
    log_interval: int = 50,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train Paper-Exact MALIBO ResFFN with 80/20 early stopping and save checkpoint."""
    cfg = config if config is not None else MALIBOTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model = model.to(device)
    lfbo_crit = LFBOLoss()
    reg_crit = LatentSpaceRegularizer(feature_dim=model.feature_dim).to(device)
    l_ks, l_cov = reg_crit.calibrate_coefficients(model.num_tasks, device=device, num_samples=200)

    n_total = len(dataset)
    n_val = int(n_total * 0.20)
    n_tr = n_total - n_val
    gen = torch.Generator().manual_seed(cfg.seed)
    perm_all = torch.randperm(n_total, generator=gen)
    tr_idx, va_idx = perm_all[:n_tr], perm_all[n_tr:]

    x_tr = dataset.flat_x[tr_idx].to(device)
    t_tr = dataset.flat_task_idx[tr_idx].to(device)
    w_tr = dataset.flat_weights[tr_idx].to(device)
    x_va = dataset.flat_x[va_idx].to(device)
    t_va = dataset.flat_task_idx[va_idx].to(device)
    w_va = dataset.flat_weights[va_idx].to(device)

    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = ExponentialLR(optimizer, gamma=cfg.lr_decay_factor)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    patience = 0
    t0 = time.time()

    print(
        f">>> [MALIBOTrainer] Device={device} | Tasks={model.num_tasks} | D={dataset.in_dim} | "
        f"Train={n_tr:,} / Val={n_val:,} | l_ks={l_ks:.4f}, l_cov={l_cov:.4f}",
        flush=True,
    )

    bs = cfg.batch_size
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        n_b = 0
        for i in range(0, n_tr, bs):
            ib = perm[i : i + bs]
            optimizer.zero_grad(set_to_none=True)
            logits = _model_forward_logits(model, x_tr[ib], t_tr[ib])
            l_lfbo = lfbo_crit(logits, w_tr[ib])
            l_reg, _, _ = reg_crit(model.task_embeddings)
            loss = l_lfbo + cfg.reg_lambda * l_reg
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_b += 1
        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        n_vb = 0
        with torch.no_grad():
            l_reg_e, ks_e, cov_e = reg_crit(model.task_embeddings)
            for i in range(0, n_val, bs):
                logits_v = _model_forward_logits(model, x_va[i : i + bs], t_va[i : i + bs])
                va_loss_sum += float((lfbo_crit(logits_v, w_va[i : i + bs]) + cfg.reg_lambda * l_reg_e).item())
                n_vb += 1

        avg_tr = tr_loss_sum / max(n_b, 1)
        avg_va = va_loss_sum / max(n_vb, 1)

        if avg_va < best_val - 1e-4:
            best_val = avg_va
            best_epoch = epoch
            patience = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if epoch == 1 or epoch % log_interval == 0 or patience >= cfg.early_stopping_patience:
            print(
                f"    Epoch [{epoch:4d}/{cfg.epochs}] Train={avg_tr:.4f} | Val={avg_va:.4f} (Best={best_val:.4f}@{best_epoch}) "
                f"| KS={ks_e.item():.4f}, Cov={cov_e.item():.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )
        if patience >= cfg.early_stopping_patience:
            print(f">>> Early stopping at epoch {epoch} (best={best_epoch}, val={best_val:.4f})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        z_emb = model.task_embeddings.detach().cpu()
        z_std = float(z_emb.std().item())
        z_mean_abs = float(z_emb.mean(dim=0).abs().mean().item())

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_dim = model.phi_net.hidden_dim if hasattr(model, "phi_net") else model.phi.hidden_dim
    num_layers = len(model.phi_net.res_blocks) if hasattr(model, "phi_net") else len(model.phi.res_blocks)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_tasks": model.num_tasks,
            "feature_dim": model.feature_dim,
            "hidden_dim": hidden_dim,
            "num_hidden_layers": num_layers,
            "in_dim": dataset.in_dim,
            "best_val_loss": float(best_val),
            "best_epoch": int(best_epoch),
            "z_std": z_std,
            "z_mean_abs": z_mean_abs,
            "metadata": metadata or {},
        },
        out_path,
    )
    print(
        f">>> Saved checkpoint to {out_path} | BestVal={best_val:.4f} | z_std={z_std:.4f}, |z_mean|={z_mean_abs:.4f}",
        flush=True,
    )
    return {
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "z_std": z_std,
        "z_mean_abs": z_mean_abs,
    }
