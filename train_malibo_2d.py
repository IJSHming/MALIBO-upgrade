"""2D Plan B 零泄漏离线元数据集采集与 Paper-Exact MALIBO ResFFN 训练脚本。

严格零测试集泄漏协议 (Zero-Leakage Protocol):
- 目标测试基准: Boeing 737 中展段翼型 `b737b`, Re = 5.5e6, alpha = 2.0 deg。
- 离线训练任务池 (250 项任务):
  * 5 种互异训练翼型: naca0012, naca2412, naca4412, naca2415, naca4415 (严格排除 b737b)
  * 10 组雷诺数: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] x 1e6 (严格排除 5.5e6)
  * 5 组迎角: [0.0, 1.5, 3.0, 4.5, 6.0] deg (严格排除 2.0 deg)
  * 所有轨迹均映射至统一 Plan B 18 维无截断 Kulfan CST 超立方体 [0, 1]^18。
- 训练算法: 严格对齐 Pan et al. (ICML 2024) LFBO 交叉熵 + 秩序 KS / Frobenius Cov 隐空间正则化。
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from src.case_2d.airfoil_utils import (
    META_TRAIN_AIRFOILS,
    get_airfoil_theta,
    get_kulfan_bounds,
)
from src.case_2d.evaluator import AerodynamicEvaluator
from src.case_2d.malibo_core import MALIBOMetaModel2D, ResFFNConfig
from src.case_2d.turbo_baselines import TuRBO2DOptimizer
from src.malibo_trainer import FlatMALIBODataset, MALIBOTrainConfig, train_malibo_model

TRAIN_REYNOLDS = [1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7e6, 8e6, 9e6, 10e6]
TRAIN_ALPHAS = [0.0, 1.5, 3.0, 4.5, 6.0]
TEST_AIRFOIL = "b737b"
TEST_RE = 5.5e6
TEST_ALPHA = 2.0


def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _collect_single_task(args: Tuple[int, str, float, float, int, int, int]) -> Dict[str, Any]:
    task_id, af_name, re_val, alpha_val, n_turbo, n_explore, base_seed = args
    seed = base_seed + task_id * 37
    rng = np.random.RandomState(seed)

    lb, ub = get_kulfan_bounds()
    dim_range = ub - lb
    x0 = get_airfoil_theta(af_name)
    ev = AerodynamicEvaluator(reynolds=re_val, alpha=alpha_val)

    # 1. Run TuRBO-1 for dense high-value optimization trajectory
    opt = TuRBO2DOptimizer(
        evaluator=ev,
        x0=x0,
        bounds=(lb, ub),
        max_evals=n_turbo,
        seed=seed,
        n_init=15,
    )
    # Track exact evaluated (x, y) pairs via a lightweight wrapper
    eval_X_u: List[np.ndarray] = []
    eval_Y_min: List[float] = []
    orig_eval = ev.evaluate

    def _recording_eval(x: np.ndarray) -> float:
        x_c = np.clip(x, lb, ub)
        score = orig_eval(x_c)
        u = np.clip((x_c - lb) / (dim_range + 1e-12), 0.0, 1.0)
        eval_X_u.append(u.astype(np.float32))
        eval_Y_min.append(-float(score))
        return score

    ev.evaluate = _recording_eval
    opt.run()

    # 2. Add broad exploration samples across [0, 1]^18 (mix of global uniform & mid-range perturbations)
    u0 = np.clip((x0 - lb) / (dim_range + 1e-12), 0.0, 1.0)
    u_best = np.clip((opt.best_x - lb) / (dim_range + 1e-12), 0.0, 1.0)
    for j in range(n_explore):
        if j < n_explore // 2:
            u = rng.uniform(0.0, 1.0, size=len(x0))
        else:
            center = u_best if (j % 2 == 0) else u0
            u = np.clip(center + rng.normal(0.0, 0.18, size=len(x0)), 0.0, 1.0)
        x_c = lb + u * dim_range
        _recording_eval(x_c)

    return {
        "task_id": task_id,
        "airfoil": af_name,
        "reynolds": re_val,
        "alpha": alpha_val,
        "X_unit": np.asarray(eval_X_u, dtype=np.float32),
        "Y_minimize": np.asarray(eval_Y_min, dtype=np.float64),
        "best_score": float(opt.best_score),
    }


def build_task_grid() -> List[Tuple[int, str, float, float]]:
    tasks = []
    tid = 0
    for af in META_TRAIN_AIRFOILS:
        assert af.lower() != TEST_AIRFOIL, f"Data leakage detected: {af}"
        for re_val in TRAIN_REYNOLDS:
            assert abs(re_val - TEST_RE) > 1e5, f"Data leakage detected: Re={re_val}"
            for alpha_val in TRAIN_ALPHAS:
                assert abs(alpha_val - TEST_ALPHA) > 0.1, f"Data leakage detected: alpha={alpha_val}"
                tasks.append((tid, af, re_val, alpha_val))
                tid += 1
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Train zero-leakage 2D Plan B MALIBO ResFFN")
    parser.add_argument("--n_turbo", type=int, default=160)
    parser.add_argument("--n_explore", type=int, default=40)
    parser.add_argument("--n_workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset_path", type=str, default="data/malibo_2d_dataset.pt")
    parser.add_argument("--save_path", type=str, default="weights/malibo_2d_checkpoint.pt")
    parser.add_argument("--reuse_dataset", action="store_true")
    args = parser.parse_args()

    ds_path = Path(args.dataset_path)
    if args.reuse_dataset and ds_path.exists():
        print(f">>> Loading cached 2D meta-dataset from {ds_path}", flush=True)
        payload = torch.load(ds_path, weights_only=False)
        tasks_data = payload["tasks"]
    else:
        grid = build_task_grid()
        print(
            f">>> Collecting {len(grid)} zero-leakage 2D tasks "
            f"({args.n_turbo} TuRBO + {args.n_explore} explore evals/task) on {args.n_workers} workers...",
            flush=True,
        )
        t0 = time.time()
        worker_args = [
            (tid, af, re_v, al_v, args.n_turbo, args.n_explore, args.seed)
            for (tid, af, re_v, al_v) in grid
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.n_workers, initializer=_worker_init) as pool:
            tasks_data = pool.map(_collect_single_task, worker_args)
        tasks_data.sort(key=lambda d: d["task_id"])
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "tasks": tasks_data,
                "airfoils": list(META_TRAIN_AIRFOILS),
                "reynolds": TRAIN_REYNOLDS,
                "alphas": TRAIN_ALPHAS,
                "excluded_test": {"airfoil": TEST_AIRFOIL, "reynolds": TEST_RE, "alpha": TEST_ALPHA},
            },
            ds_path,
        )
        best_scores = [t["best_score"] for t in tasks_data]
        print(
            f">>> Collected {len(tasks_data)} tasks ({sum(len(t['X_unit']) for t in tasks_data)} pts) "
            f"in {time.time() - t0:.1f}s | task best L/D range=[{min(best_scores):.1f}, {max(best_scores):.1f}]",
            flush=True,
        )

    dataset = FlatMALIBODataset(tasks_data, gamma=1.0 / 3.0, feas_y_min_threshold=5.0)
    model = MALIBOMetaModel2D(
        num_tasks=len(tasks_data),
        config=ResFFNConfig(in_dim=18, hidden_dim=64, num_hidden_layers=4, feature_dim=50),
    )
    train_cfg = MALIBOTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        early_stopping_patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    print(f">>> Training 2D MALIBO ResFFN on {args.device} ({len(dataset)} samples, {len(tasks_data)} tasks)...", flush=True)
    train_malibo_model(
        model=model,
        dataset=dataset,
        save_path=args.save_path,
        config=train_cfg,
        log_interval=50,
        metadata={
            "benchmark": "2D_PlanB_B737B_ZeroLeakage",
            "train_airfoils": list(META_TRAIN_AIRFOILS),
            "train_reynolds": TRAIN_REYNOLDS,
            "train_alphas": TRAIN_ALPHAS,
            "excluded_test": {"airfoil": TEST_AIRFOIL, "reynolds": TEST_RE, "alpha": TEST_ALPHA},
        },
    )


if __name__ == "__main__":
    main()
