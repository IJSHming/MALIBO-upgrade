"""3D Perturbed DTU 10 MW 海上参考风力机 (Madsen et al., 2019) 零泄漏离线元数据集采集与 Paper-Exact MALIBO ResFFN 训练脚本。

严格零测试集泄漏协议 (Zero-Leakage Protocol):
- 目标测试工况 (Madsen et al., 2019 Sect. 5.1 & Table A1):
  V_inf = 8.0 m/s, rpm = 6.69 (TSR = 7.808), pitch = 0.0 deg。
- 离线训练任务池 (100 项多风速/多叶尖速比/多变桨角海上风电 Region 2 工况):
  * 风速 V_inf: [5.00 .. 7.25] U [8.75 .. 11.00] m/s 内 20 档，严格排除 |V - 8.0| < 0.75 m/s
  * 叶尖速比 TSR: [6.6, 7.2, 8.4, 9.0, 9.6] (严格排除 7.81, |TSR - 7.81| >= 0.60)
  * 集体变桨角 pitch_deg: [-3.0, -1.5, +1.5, +3.0, +4.5] deg (严格排除 0.0 deg, |pitch| >= 1.5 deg)
  * 50% 任务从随机可行扰动初始叶片出发，提升 63 维 B-Spline 空间 [0, 1]^63 覆盖度。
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

from src.case_3d.blade_geometry import (
    BASELINE_PITCH_DEG,
    BASELINE_TSR,
    BASELINE_WIND_SPEED,
    BEM_NUM_SECTIONS,
    ROTOR_RADIUS,
)
from src.case_3d.evaluator import WindTurbineBladeEvaluator
from src.case_3d.malibo_core import MALIBOMetaModel3D, ResFFNConfig
from src.case_3d.turbo_baselines import TuRBO3DOptimizer
from src.malibo_trainer import FlatMALIBODataset, MALIBOTrainConfig, train_malibo_model

TRAIN_TSRS = [6.6, 7.2, 8.4, 9.0, 9.6]
TRAIN_PITCHES = [-3.0, -1.5, 1.5, 3.0, 4.5]


def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def build_task_grid(num_tasks: int = 100, seed: int = 2026) -> List[Tuple[int, float, float, float, bool]]:
    # 20 wind speeds strictly excluding [7.26, 8.74] m/s around test V=8.0 m/s
    v_low = np.linspace(5.00, 7.25, 10)
    v_high = np.linspace(8.75, 11.00, 10)
    wind_speeds = [round(float(v), 3) for v in np.concatenate([v_low, v_high])]

    for v in wind_speeds:
        assert abs(v - BASELINE_WIND_SPEED) >= 0.70, f"Leakage on wind speed V={v}"
    for tsr in TRAIN_TSRS:
        assert abs(tsr - BASELINE_TSR) >= 0.55, f"Leakage on TSR={tsr}"
    for pitch in TRAIN_PITCHES:
        assert abs(pitch - BASELINE_PITCH_DEG) >= 1.4, f"Leakage on pitch={pitch}"

    rng = np.random.RandomState(seed)
    selected = []
    tid = 0
    for v in wind_speeds:
        p_perm = rng.permutation(len(TRAIN_PITCHES))
        for j, tsr in enumerate(TRAIN_TSRS):
            pitch = TRAIN_PITCHES[int(p_perm[j])]
            use_perturbed_start = (tid % 2 == 1)
            selected.append((tid, v, float(tsr), float(pitch), use_perturbed_start))
            tid += 1
    return selected[:num_tasks]


def _sample_feasible_start(ev: WindTurbineBladeEvaluator, rng: np.random.RandomState) -> np.ndarray:
    x0 = ev.baseline_x0.copy()
    lb, ub = ev.param_model.get_bounds()
    span = ub - lb
    u0 = (x0 - lb) / (span + 1e-12)
    for _ in range(30):
        u_try = np.clip(u0 + rng.uniform(-0.08, 0.08, size=len(x0)), 0.0, 1.0)
        x_try = lb + u_try * span
        is_fatal, _, metrics = ev.validate_geometry(x_try)
        is_ok, pen, _ = ev.calculate_penalties(metrics)
        if not is_fatal and is_ok and pen == 0.0:
            return x_try
    return x0


def _collect_single_task(args: Tuple[int, float, float, float, bool, int, int, int]) -> Dict[str, Any]:
    task_id, wind_speed, tsr, pitch_deg, use_perturbed_start, n_turbo, n_explore, base_seed = args
    seed = base_seed + task_id * 53
    rng = np.random.RandomState(seed)

    rpm = float((tsr * wind_speed / ROTOR_RADIUS) * 30.0 / np.pi)
    ev = WindTurbineBladeEvaluator(
        wind_speed=wind_speed,
        rpm=rpm,
        pitch_angle_deg=pitch_deg,
        n_bem_stations=BEM_NUM_SECTIONS,
    )
    lb, ub = ev.param_model.get_bounds()
    dim_range = ub - lb
    x_start = _sample_feasible_start(ev, rng) if use_perturbed_start else ev.baseline_x0.copy()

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
    opt = TuRBO3DOptimizer(
        evaluator=ev,
        x0=x_start,
        bounds=(lb, ub),
        max_evals=n_turbo,
        seed=seed,
        n_init=15,
    )
    opt.run()

    u_start = np.clip((x_start - lb) / (dim_range + 1e-12), 0.0, 1.0)
    u_best = np.clip((opt.best_x - lb) / (dim_range + 1e-12), 0.0, 1.0)
    for j in range(n_explore):
        if j < n_explore // 2:
            u = rng.uniform(0.0, 1.0, size=len(x_start))
        else:
            center = u_best if (j % 2 == 0) else u_start
            u = np.clip(center + rng.normal(0.0, 0.16, size=len(x_start)), 0.0, 1.0)
        _recording_eval(lb + u * dim_range)

    return {
        "task_id": task_id,
        "wind_speed": wind_speed,
        "tsr": tsr,
        "rpm": rpm,
        "pitch_deg": pitch_deg,
        "perturbed_start": use_perturbed_start,
        "X_unit": np.asarray(eval_X_u, dtype=np.float32),
        "Y_minimize": np.asarray(eval_Y_min, dtype=np.float64),
        "init_power_kW": float(opt.initial_score),
        "best_power_kW": float(opt.best_score),
    }


def main():
    parser = argparse.ArgumentParser(description="Train zero-leakage 3D Perturbed DTU 10 MW MALIBO ResFFN")
    parser.add_argument("--num_tasks", type=int, default=100)
    parser.add_argument("--n_turbo", type=int, default=160)
    parser.add_argument("--n_explore", type=int, default=40)
    parser.add_argument("--n_workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset_path", type=str, default="data/malibo_3d_dataset.pt")
    parser.add_argument("--save_path", type=str, default="weights/malibo_3d_checkpoint.pt")
    parser.add_argument("--reuse_dataset", action="store_true")
    args = parser.parse_args()

    ds_path = Path(args.dataset_path)
    if args.reuse_dataset and ds_path.exists():
        print(f">>> Loading cached 3D meta-dataset from {ds_path}", flush=True)
        payload = torch.load(ds_path, weights_only=False)
        tasks_data = payload["tasks"]
    else:
        grid = build_task_grid(num_tasks=args.num_tasks, seed=2026)
        print(
            f">>> Collecting {len(grid)} zero-leakage 3D Perturbed DTU 10 MW wind turbine tasks "
            f"({args.n_turbo} TuRBO + {args.n_explore} explore evals/task) on {args.n_workers} workers...",
            flush=True,
        )
        t0 = time.time()
        worker_args = [
            (tid, v, tsr, pitch, pert, args.n_turbo, args.n_explore, args.seed)
            for (tid, v, tsr, pitch, pert) in grid
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.n_workers, initializer=_worker_init) as pool:
            tasks_data = pool.map(_collect_single_task, worker_args)
        tasks_data.sort(key=lambda d: d["task_id"])
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "tasks": tasks_data,
                "train_tsrs": TRAIN_TSRS,
                "train_pitches": TRAIN_PITCHES,
                "excluded_test": {
                    "wind_speed": BASELINE_WIND_SPEED,
                    "tsr": BASELINE_TSR,
                    "pitch_deg": BASELINE_PITCH_DEG,
                },
            },
            ds_path,
        )
        best_pw = [t["best_power_kW"] for t in tasks_data]
        print(
            f">>> Collected {len(tasks_data)} tasks ({sum(len(t['X_unit']) for t in tasks_data)} pts) "
            f"in {time.time() - t0:.1f}s | task best Power range=[{min(best_pw):.1f}, {max(best_pw):.1f}] kW",
            flush=True,
        )

    dataset = FlatMALIBODataset(tasks_data, gamma=1.0 / 3.0, feas_y_min_threshold=0.0)
    model = MALIBOMetaModel3D(
        num_tasks=len(tasks_data),
        config=ResFFNConfig(in_dim=63, hidden_dim=64, num_hidden_layers=4, feature_dim=50),
    )
    train_cfg = MALIBOTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        early_stopping_patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    print(f">>> Training 3D MALIBO ResFFN on {args.device} ({len(dataset)} samples, {len(tasks_data)} tasks)...", flush=True)
    train_malibo_model(
        model=model,
        dataset=dataset,
        save_path=args.save_path,
        config=train_cfg,
        log_interval=50,
        metadata={
            "benchmark": "3D_PerturbedDTU10MW_OffshoreWind_ZeroLeakage",
            "train_tsrs": TRAIN_TSRS,
            "train_pitches": TRAIN_PITCHES,
            "excluded_test": {
                "wind_speed": BASELINE_WIND_SPEED,
                "tsr": BASELINE_TSR,
                "pitch_deg": BASELINE_PITCH_DEG,
            },
        },
    )


if __name__ == "__main__":
    main()
