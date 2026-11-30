"""2D Airfoil 7-Method Main & Ablation Benchmark Runner (Boeing 737B, Re=5.5e6, AoA=2.0 deg, D=18, NFE=300, 10 seeds).

Group 1 (Main Comparison — Baselines vs. Proposed Full Method):
  - Vanilla-TuRBO  (TuRBO-1 baseline, Matérn-5/2 GP)
  - MALIBO         (Paper-Exact MALIBO baseline: global search, fixed gamma=1/3, zero-leakage Plan B checkpoint)
  - LLM-Meta-TuRBO (LLM-guided TuRBO-1 baseline)
  - CoLT-MALIBO    (Full upgraded MALIBO: Obj-TR + Con-TR + LLM)

Group 2 (Ablation Study — Full Method vs. Single-Component Removals):
  - CoLT-MALIBO    (Full)
  - w/o LLM        (Removes LLM offset injection & meta-control)
  - w/o Obj-TR     (Removes TuRBO objective trust-region box)
  - w/o Con-TR     (Removes SCBO Matérn-5/2 constrained feasibility surrogate)

Saves unified 7-method results to `results/ablation_2d_results.json` and `.npz`.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from src.case_2d.airfoil_utils import (
    BASELINE_AIRFOIL_NAME,
    get_b737b_theta,
    get_kulfan_bounds,
    theta_to_coordinates,
)
from src.case_2d.evaluator import AerodynamicEvaluator
from src.case_2d.llm_agent import LLMMALIBO2DAgent
from src.case_2d.malibo_core import load_2d_malibo_model
from src.case_2d.turbo_baselines import LLMMetaTuRBO2DOptimizer, TuRBO2DOptimizer
from src.case_2d.upgraded_malibo import UpgradedMALIBO2DOptimizer

BENCHMARK_SEEDS = [42, 123, 256, 777, 1024, 2024, 3407, 5555, 8888, 9999]
DEFAULT_REYNOLDS = 5.5e6
DEFAULT_ALPHA = 2.0

# MALIBO variants: (use_trust_region, use_llm, use_feas_surrogate, use_gamma_annealing, infeas_failure_weight)
MALIBO_SPECS = {
    "MALIBO":      (False, False, False, False, 1),
    "CoLT-MALIBO": (True,  True,  True,  True,  2),
    "w/o LLM":     (True,  False, True,  True,  2),
    "w/o Obj-TR":  (False, True,  True,  True,  2),
    "w/o Con-TR":  (True,  True,  False, True,  2),
}

METHOD_ORDER = [
    "Vanilla-TuRBO",
    "MALIBO",
    "LLM-Meta-TuRBO",
    "CoLT-MALIBO",
    "w/o LLM",
    "w/o Obj-TR",
    "w/o Con-TR",
]


def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _build_2d_condition(reynolds: float, alpha: float, max_evals: int, seeds: List[int]) -> Dict[str, Any]:
    x0 = get_b737b_theta()
    ev = AerodynamicEvaluator(reynolds=reynolds, alpha=alpha)
    det = ev.evaluate_detailed(x0)
    coords = theta_to_coordinates(x0)
    return {
        "airfoil": BASELINE_AIRFOIL_NAME,
        "airfoil_code": "b737b",
        "reynolds": float(reynolds),
        "alpha": float(alpha),
        "dim": int(len(x0)),
        "max_evals": int(max_evals),
        "n_init": 15,
        "seeds": [int(s) for s in seeds],
        "baseline_ld": float(det["ld"]),
        "baseline_detailed": {
            "cl": float(det["cl"]),
            "cd": float(det["cd"]),
            "cm": float(det["cm"]),
            "t_max": float(det["t_max"]),
            "x_t_max": float(det["x_t_max"]),
            "area": float(det["area"]),
            "is_feasible": bool(det["is_feasible"]),
        },
        "baseline_coordinates": {k: v.tolist() for k, v in coords.items()},
    }


def _run_2d_method_seed(args: Tuple[str, int, float, float, int, str, str, str, str]) -> Dict[str, Any]:
    method, seed, reynolds, alpha, max_evals, ckpt_path, llm_url, llm_model, device_str = args
    evaluator = AerodynamicEvaluator(reynolds=reynolds, alpha=alpha)
    x0 = get_b737b_theta()
    lb, ub = get_kulfan_bounds()

    if method == "Vanilla-TuRBO":
        opt = TuRBO2DOptimizer(
            evaluator=evaluator,
            x0=x0,
            bounds=(lb, ub),
            max_evals=max_evals,
            seed=seed,
            n_init=15,
        )
        return opt.run()

    if method == "LLM-Meta-TuRBO":
        llm_agent = LLMMALIBO2DAgent(base_url=llm_url, model=llm_model, use_trust_region=True)
        opt = LLMMetaTuRBO2DOptimizer(
            evaluator=evaluator,
            x0=x0,
            bounds=(lb, ub),
            max_evals=max_evals,
            seed=seed,
            n_init=15,
            llm_agent=llm_agent,
        )
        return opt.run()

    use_tr, use_llm, use_feas, use_gamma_ann, infeas_w = MALIBO_SPECS[method]
    device = torch.device(device_str)
    meta_model = load_2d_malibo_model(ckpt_path, device=device)
    llm_agent = (
        LLMMALIBO2DAgent(base_url=llm_url, model=llm_model, use_trust_region=use_tr)
        if use_llm
        else None
    )
    opt = UpgradedMALIBO2DOptimizer(
        meta_model=meta_model,
        evaluator=evaluator,
        use_trust_region=use_tr,
        use_llm=use_llm,
        use_feas_surrogate=use_feas,
        use_gamma_annealing=use_gamma_ann,
        infeas_failure_weight=infeas_w,
        x0=x0,
        bounds=(lb, ub),
        max_evals=max_evals,
        seed=seed,
        n_init=15,
        llm_agent=llm_agent,
        device=device,
    )
    return opt.run()


def _save_2d_results(
    results: Dict[str, List[Dict[str, Any]]],
    condition: Dict[str, Any],
    output_json: str,
    output_npz: str,
):
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    m_rows = results.get("MALIBO", [])
    t_rows = results.get("Vanilla-TuRBO", [])
    m_base = float(np.mean([r["best_score"] for r in m_rows])) if m_rows else None
    t_base = float(np.mean([r["best_score"] for r in t_rows])) if t_rows else None

    summary = []
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        sc = np.array([r["best_score"] for r in rows], dtype=np.float64)
        s15 = np.array([r["history"][14] for r in rows], dtype=np.float64)
        feas = sum(1 for r in rows if r.get("detailed", {}).get("is_feasible", True))
        times = [r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r]
        summary.append({
            "method": name,
            "n_seeds": len(rows),
            "step15_mean": float(np.mean(s15)),
            "step15_std": float(np.std(s15)),
            "mean": float(np.mean(sc)),
            "std": float(np.std(sc)),
            "median": float(np.median(sc)),
            "min": float(np.min(sc)),
            "max": float(np.max(sc)),
            "delta_vs_malibo": float(np.mean(sc) - m_base) if m_base is not None else None,
            "delta_vs_turbo": float(np.mean(sc) - t_base) if t_base is not None else None,
            "feasibility_rate": feas / len(rows),
            "mean_elapsed_seconds": float(np.mean(times)) if times else None,
        })

    payload = {
        "condition": condition,
        "summary": summary,
        "results": results,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    npz_dict: Dict[str, Any] = {"seeds": np.array(condition["seeds"])}
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        key = name.lower().replace("/", "").replace(" ", "_").replace("-", "_")
        npz_dict[f"{key}_scores"] = np.array([r["best_score"] for r in rows], dtype=np.float64)
        npz_dict[f"{key}_histories"] = np.array([r["history"] for r in rows], dtype=np.float64)
    np.savez_compressed(output_npz, **npz_dict)


def print_summary(results: Dict[str, List[Dict[str, Any]]], condition: Dict[str, Any]):
    print("\n" + "=" * 120)
    print(
        f" 2D Airfoil 7-Method Summary ({condition['airfoil']}, "
        f"Re={condition['reynolds']:.1e}, AoA={condition['alpha']:.1f} deg, "
        f"Base L/D={condition['baseline_ld']:.2f}, D=18, NFE=300)"
    )
    print("=" * 120)
    print(f"{'Method':<16} | {'Step15':<11} | {'Final Mean ± SD':<17} | {'Median [Min, Max]':<22} | {'Δ vs MALIBO':<14} | {'Δ vs TuRBO':<14} | {'Time':<7}")
    print("-" * 120)
    m_rows = results.get("MALIBO", [])
    t_rows = results.get("Vanilla-TuRBO", [])
    m_base = float(np.mean([r["best_score"] for r in m_rows])) if m_rows else None
    t_base = float(np.mean([r["best_score"] for r in t_rows])) if t_rows else None
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        sc = np.array([r["best_score"] for r in rows])
        s15 = np.array([r["history"][14] for r in rows])
        times = [r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r]
        t_str = f"{np.mean(times):5.1f}s" if times else "  --"
        dm_str = f"{np.mean(sc)-m_base:+6.2f} ({(np.mean(sc)-m_base)/m_base*100:+4.1f}%)" if m_base else "     --"
        dt_str = f"{np.mean(sc)-t_base:+6.2f} ({(np.mean(sc)-t_base)/t_base*100:+4.1f}%)" if t_base else "     --"
        print(
            f"{name:<16} | {np.mean(s15):5.2f}±{np.std(s15):4.2f} | "
            f"{np.mean(sc):6.2f} ± {np.std(sc):5.2f}   | "
            f"{np.median(sc):6.2f} [{np.min(sc):5.1f}, {np.max(sc):5.1f}] | "
            f"{dm_str:<14} | {dt_str:<14} | {t_str}"
        )
    print("=" * 120)


def main():
    parser = argparse.ArgumentParser(description="2D B737B 7-Method Main & Ablation Benchmark")
    parser.add_argument("--reynolds", type=float, default=DEFAULT_REYNOLDS)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--max_evals", type=int, default=300)
    parser.add_argument("--checkpoint", type=str, default="weights/malibo_2d_checkpoint.pt")
    parser.add_argument("--output_json", type=str, default="results/ablation_2d_results.json")
    parser.add_argument("--output_npz", type=str, default="results/ablation_2d_results.npz")
    parser.add_argument("--llm_url", type=str, default="http://127.0.0.1:30000/v1")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen3.8-27B-FP8")
    parser.add_argument("--variants", type=str, default=",".join(METHOD_ORDER))
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in BENCHMARK_SEEDS))
    parser.add_argument("--n_workers", type=int, default=5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--force_rerun", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    condition = _build_2d_condition(args.reynolds, args.alpha, args.max_evals, seeds)

    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHOD_ORDER}
    if not args.force_rerun and os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            prev_blob = json.load(f)
        if prev_blob.get("condition", {}).get("airfoil") == BASELINE_AIRFOIL_NAME:
            prev = prev_blob.get("results", {})
            for m in METHOD_ORDER:
                if m in prev:
                    results[m] = prev[m]

    ctx = mp.get_context("spawn")
    for method in variants:
        if method not in METHOD_ORDER:
            raise ValueError(f"Unknown method: {method}. Expected one of {METHOD_ORDER}")
        existing_seeds = {r["seed"] for r in results[method]}
        pending = [s for s in seeds if s not in existing_seeds]
        print(f"\n>>> [2D {method}] pending seeds ({len(pending)}/{len(seeds)}): {pending}", flush=True)
        if not pending:
            continue

        task_args = [
            (method, s, args.reynolds, args.alpha, args.max_evals, args.checkpoint, args.llm_url, args.llm_model, args.device)
            for s in pending
        ]
        n_proc = min(args.n_workers, len(pending))
        t_var = time.time()
        if n_proc == 1:
            _worker_init()
            for ta in task_args:
                res = _run_2d_method_seed(ta)
                results[method].append(res)
                n_int = len(res.get("interventions", []))
                print(
                    f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.2f} | "
                    f"Best={res['best_score']:.2f} | Feas={res['detailed']['is_feasible']} | "
                    f"Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
                    flush=True,
                )
                results[method].sort(key=lambda r: BENCHMARK_SEEDS.index(r["seed"]) if r["seed"] in BENCHMARK_SEEDS else r["seed"])
                _save_2d_results(results, condition, args.output_json, args.output_npz)
        else:
            with ctx.Pool(processes=n_proc, initializer=_worker_init) as pool:
                for res in pool.imap_unordered(_run_2d_method_seed, task_args):
                    results[method].append(res)
                    n_int = len(res.get("interventions", []))
                    print(
                        f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.2f} | "
                        f"Best={res['best_score']:.2f} | Feas={res['detailed']['is_feasible']} | "
                        f"Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                    results[method].sort(key=lambda r: BENCHMARK_SEEDS.index(r["seed"]) if r["seed"] in BENCHMARK_SEEDS else r["seed"])
                    _save_2d_results(results, condition, args.output_json, args.output_npz)

        sc = [r["best_score"] for r in results[method]]
        print(
            f"<<< [2D {method} DONE in {time.time() - t_var:.1f}s] "
            f"Mean={np.mean(sc):.2f} ± {np.std(sc):.2f} | Med={np.median(sc):.2f} | Max={np.max(sc):.2f}",
            flush=True,
        )

    _save_2d_results(results, condition, args.output_json, args.output_npz)
    print_summary(results, condition)


if __name__ == "__main__":
    main()
