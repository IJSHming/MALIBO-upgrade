"""3D Bahaj (2007) Tidal Turbine 7-Method Main & Ablation Benchmark Runner
(V=1.73 m/s, TSR=5.0, hub_pitch=25.0 deg / tip_pitch=10.0 deg, D=63, NFE=300, 10 seeds).

Group 1 (Main Comparison — Baselines vs. Proposed Full Method):
  - TuRBO          (TuRBO-1 baseline, Matérn-5/2 GP)
  - MALIBO         (Paper-Exact MALIBO baseline: global search, fixed gamma=1/3, zero-leakage Bahaj checkpoint)
  - LLM-Meta-TuRBO (LLM-guided TuRBO-1 baseline)
  - CoLT-MALIBO    (Full upgraded MALIBO: Obj-TR + Con-TR + LLM)

Group 2 (Ablation Study — Full Method vs. Single-Component Removals):
  - CoLT-MALIBO    (Full)
  - w/o LLM        (Removes LLM offset injection & meta-control)
  - w/o Obj-TR     (Removes TuRBO objective trust-region box)
  - w/o Con-TR     (Removes SCBO Matérn-5/2 constrained feasibility surrogate)

Saves unified 7-method results to `results/ablation_3d_results.json` and `.npz`.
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

from src.case_3d.blade_geometry import (
    BASELINE_FLOW_SPEED,
    BASELINE_PITCH_DEG,
    BASELINE_RPM,
    BASELINE_TSR,
    BEM_NUM_SECTIONS,
    HUB_RADIUS,
    NUM_BLADES,
    ROTOR_RADIUS,
    SEAWATER_DENSITY,
    SEAWATER_VISCOSITY,
)
from src.case_3d.evaluator import TidalTurbineBladeEvaluator
from src.case_3d.llm_agent import LLMMALIBO3DAgent
from src.case_3d.malibo_core import load_3d_malibo_model
from src.case_3d.turbo_baselines import LLMMetaTuRBO3DOptimizer, TuRBO3DOptimizer
from src.case_3d.upgraded_malibo import UpgradedMALIBOBladeOptimizer

BENCHMARK_SEEDS = [42, 123, 256, 777, 1024, 2024, 3407, 5555, 8888, 9999]

# MALIBO variants: (use_trust_region, use_llm, use_feas_surrogate, use_gamma_annealing, infeas_failure_weight)
MALIBO_SPECS = {
    "MALIBO":      (False, False, False, False, 1),
    "CoLT-MALIBO": (True,  True,  True,  True,  2),
    "w/o LLM":     (True,  False, True,  True,  2),
    "w/o Obj-TR":  (False, True,  True,  True,  2),
    "w/o Con-TR":  (True,  True,  False, True,  2),
}

METHOD_ORDER = [
    "TuRBO",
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


def _build_3d_metadata(
    flow_speed: float,
    rpm: float,
    pitch_deg: float,
    n_bem: int,
    max_evals: int,
    seeds: List[int],
) -> Dict[str, Any]:
    ev = TidalTurbineBladeEvaluator(
        flow_speed=flow_speed,
        rpm=rpm,
        pitch_angle_deg=pitch_deg,
        n_bem_stations=n_bem,
    )
    det = ev.evaluate_detailed(ev.baseline_x0)
    return {
        "benchmark": "Bahaj2007_TidalTurbine",
        "benchmark_label": "Bahaj et al. (2007) 0.8m 3-Bladed Marine Tidal Turbine",
        "flow_speed": float(flow_speed),
        "tsr": float((rpm * np.pi / 30.0) * ROTOR_RADIUS / flow_speed),
        "rpm": float(rpm),
        "pitch_angle_deg": float(pitch_deg),
        "hub_pitch_deg": float(pitch_deg + 15.0),
        "rotor_radius_m": float(ROTOR_RADIUS),
        "hub_radius_m": float(HUB_RADIUS),
        "num_blades": int(NUM_BLADES),
        "seawater_density": float(SEAWATER_DENSITY),
        "seawater_viscosity": float(SEAWATER_VISCOSITY),
        "n_bem_stations": int(n_bem),
        "dim": int(len(ev.baseline_x0)),
        "max_evals": int(max_evals),
        "n_init": 15,
        "seeds": [int(s) for s in seeds],
        "baseline_power_W": float(det["power_W"]),
        "baseline_thrust_N": float(det["thrust_N"]),
        "max_allowable_thrust_N": float(ev.max_allowable_thrust_N),
        "baseline_Cp": float(det["Cp"]),
        "baseline_Ct": float(det["Ct"]),
        "baseline_detailed": {
            "power_W": float(det["power_W"]),
            "power_kW": float(det["power_kW"]),
            "torque_Nm": float(det["torque_Nm"]),
            "thrust_N": float(det["thrust_N"]),
            "thrust_kN": float(det["thrust_kN"]),
            "Cp": float(det["Cp"]),
            "Ct": float(det["Ct"]),
            "is_feasible": bool(det["is_feasible"]),
            "span_radii": [float(v) for v in det["span_radii"]],
            "span_chord": [float(v) for v in det["span_chord"]],
            "span_twist_deg": [float(v) for v in det["span_twist_deg"]],
            "span_alpha_deg": [float(v) for v in det["span_alpha_deg"]],
            "blade_pitch_deg": float(det["blade_pitch_deg"]),
            "span_effective_pitch_deg": [float(v) for v in det["span_effective_pitch_deg"]],
        },
    }


def _run_3d_method_seed(
    args: Tuple[str, int, float, float, float, int, int, str, str, str, str]
) -> Dict[str, Any]:
    (
        method,
        seed,
        flow_speed,
        rpm,
        pitch_deg,
        n_bem,
        max_evals,
        ckpt_path,
        llm_url,
        llm_model,
        device_str,
    ) = args

    ev = TidalTurbineBladeEvaluator(
        flow_speed=flow_speed,
        rpm=rpm,
        pitch_angle_deg=pitch_deg,
        n_bem_stations=n_bem,
        max_evals=max_evals,
    )
    x0 = ev.baseline_x0

    if method == "TuRBO":
        opt = TuRBO3DOptimizer(
            evaluator=ev,
            x0=x0,
            max_evals=max_evals,
            seed=seed,
            n_init=15,
        )
        return opt.run()

    if method == "LLM-Meta-TuRBO":
        llm_agent = LLMMALIBO3DAgent(base_url=llm_url, model=llm_model, use_trust_region=True)
        opt = LLMMetaTuRBO3DOptimizer(
            evaluator=ev,
            x0=x0,
            max_evals=max_evals,
            seed=seed,
            n_init=15,
            llm_agent=llm_agent,
        )
        return opt.run()

    use_tr, use_llm, use_feas, use_gamma_ann, infeas_w = MALIBO_SPECS[method]
    device = torch.device(device_str)
    meta_model = load_3d_malibo_model(ckpt_path, device=device)
    llm_agent = (
        LLMMALIBO3DAgent(base_url=llm_url, model=llm_model, use_trust_region=use_tr)
        if use_llm
        else None
    )
    opt = UpgradedMALIBOBladeOptimizer(
        meta_model=meta_model,
        evaluator=ev,
        use_trust_region=use_tr,
        use_llm=use_llm,
        use_feas_surrogate=use_feas,
        use_gamma_annealing=use_gamma_ann,
        infeas_failure_weight=infeas_w,
        x0=x0,
        max_evals=max_evals,
        seed=seed,
        n_init=15,
        llm_agent=llm_agent,
        device=device,
    )
    return opt.run()


def _save_3d_results(
    results: Dict[str, List[Dict[str, Any]]],
    metadata: Dict[str, Any],
    output_json: str,
    output_npz: str,
):
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    base_power = float(metadata["baseline_power_W"])
    m_rows = results.get("MALIBO", [])
    t_rows = results.get("TuRBO", [])
    m_base = float(np.mean([r["best_score"] for r in m_rows])) if m_rows else None
    t_base = float(np.mean([r["best_score"] for r in t_rows])) if t_rows else None

    summary = []
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        sc = np.array([r["best_score"] for r in rows], dtype=np.float64)
        s15 = np.array([r["history"][14] for r in rows], dtype=np.float64)
        cps = np.array([r["detailed"]["Cp"] for r in rows], dtype=np.float64)
        thrusts = np.array([r["detailed"]["thrust_N"] for r in rows], dtype=np.float64)
        times = np.array([r["elapsed_seconds"] for r in rows], dtype=np.float64)
        feas = sum(1 for r in rows if r["detailed"].get("is_feasible", False))
        summary.append({
            "method": name,
            "n_seeds": len(rows),
            "step15_mean": float(np.mean(s15)),
            "step15_std": float(np.std(s15)),
            "mean_power_W": float(np.mean(sc)),
            "std_power_W": float(np.std(sc)),
            "median_power_W": float(np.median(sc)),
            "min_power_W": float(np.min(sc)),
            "max_power_W": float(np.max(sc)),
            "gain_vs_baseline_pct": float((np.mean(sc) - base_power) / base_power * 100.0),
            "delta_vs_malibo_W": float(np.mean(sc) - m_base) if m_base is not None else None,
            "delta_vs_turbo_W": float(np.mean(sc) - t_base) if t_base is not None else None,
            "mean_Cp": float(np.mean(cps)),
            "mean_thrust_N": float(np.mean(thrusts)),
            "feasibility_rate": feas / len(rows),
            "mean_elapsed_seconds": float(np.mean(times)),
        })

    payload = {
        "metadata": metadata,
        "summary": summary,
        "results": results,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    npz_dict: Dict[str, Any] = {"seeds": np.array(metadata["seeds"])}
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        key = name.lower().replace("/", "").replace(" ", "_").replace("-", "_")
        npz_dict[f"{key}_scores"] = np.array([r["best_score"] for r in rows], dtype=np.float64)
        npz_dict[f"{key}_histories"] = np.array([r["history"] for r in rows], dtype=np.float64)
        npz_dict[f"{key}_cps"] = np.array([r["detailed"]["Cp"] for r in rows], dtype=np.float64)
        npz_dict[f"{key}_times"] = np.array([r["elapsed_seconds"] for r in rows], dtype=np.float64)
    np.savez_compressed(output_npz, **npz_dict)


def print_summary(results: Dict[str, List[Dict[str, Any]]], metadata: Dict[str, Any]):
    base_power = float(metadata["baseline_power_W"])
    print("\n" + "=" * 128)
    print(
        f" 3D Bahaj (2007) Tidal Turbine 7-Method Summary "
        f"(V={metadata['flow_speed']:.2f} m/s, TSR={metadata['tsr']:.1f}, "
        f"Base={base_power:.2f} W / Cp={metadata['baseline_Cp']:.4f}, T_cap={metadata['max_allowable_thrust_N']:.1f} N, D=63, NFE=300)"
    )
    print("=" * 128)
    print(f"{'Method':<16} | {'Step15 (W)':<13} | {'Power Mean ± SD (W)':<21} | {'Med [Min, Max]':<22} | {'Gain/Base':<10} | {'Mean Cp':<8} | {'Thrust':<8} | {'Time':<7}")
    print("-" * 128)
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        sc = np.array([r["best_score"] for r in rows])
        s15 = np.array([r["history"][14] for r in rows])
        cps = np.array([r["detailed"]["Cp"] for r in rows])
        th = np.array([r["detailed"]["thrust_N"] for r in rows])
        tm = np.array([r["elapsed_seconds"] for r in rows])
        gain = (np.mean(sc) - base_power) / base_power * 100.0
        print(
            f"{name:<16} | {np.mean(s15):6.2f}±{np.std(s15):5.2f} | "
            f"{np.mean(sc):6.2f} ± {np.std(sc):5.2f}       | "
            f"{np.median(sc):6.2f} [{np.min(sc):5.1f},{np.max(sc):5.1f}] | "
            f"{gain:+7.2f}%  | {np.mean(cps):6.4f}  | {np.mean(th):6.1f} N | {np.mean(tm):5.1f}s"
        )
    print("=" * 128)


def main():
    parser = argparse.ArgumentParser(description="3D Bahaj (2007) 7-Method Main & Ablation Benchmark")
    parser.add_argument("--flow_speed", type=float, default=BASELINE_FLOW_SPEED)
    parser.add_argument("--rpm", type=float, default=BASELINE_RPM)
    parser.add_argument("--pitch_deg", type=float, default=BASELINE_PITCH_DEG)
    parser.add_argument("--n_bem", type=int, default=BEM_NUM_SECTIONS)
    parser.add_argument("--max_evals", type=int, default=300)
    parser.add_argument("--checkpoint", type=str, default="weights/malibo_3d_checkpoint.pt")
    parser.add_argument("--output_json", type=str, default="results/ablation_3d_results.json")
    parser.add_argument("--output_npz", type=str, default="results/ablation_3d_results.npz")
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
    metadata = _build_3d_metadata(args.flow_speed, args.rpm, args.pitch_deg, args.n_bem, args.max_evals, seeds)
    baseline_power = float(metadata["baseline_power_W"])

    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHOD_ORDER}
    if not args.force_rerun and os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            prev_blob = json.load(f)
        if prev_blob.get("metadata", {}).get("benchmark") == "Bahaj2007_TidalTurbine":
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
        print(f"\n>>> [3D {method}] pending seeds ({len(pending)}/{len(seeds)}): {pending}", flush=True)
        if not pending:
            continue

        task_args = [
            (
                method, s, args.flow_speed, args.rpm, args.pitch_deg, args.n_bem, args.max_evals,
                args.checkpoint, args.llm_url, args.llm_model, args.device,
            )
            for s in pending
        ]
        n_proc = min(args.n_workers, len(pending))
        t_var = time.time()
        if n_proc == 1:
            _worker_init()
            for ta in task_args:
                res = _run_3d_method_seed(ta)
                results[method].append(res)
                det = res["detailed"]
                n_int = len(res.get("intervention_history", []))
                print(
                    f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.2f} W | "
                    f"Best={res['best_score']:.2f} W (+{(res['best_score']-baseline_power)/baseline_power*100:.2f}%) | "
                    f"Cp={det['Cp']:.4f} | T={det['thrust_N']:.1f} N | Feas={det['is_feasible']} | Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
                    flush=True,
                )
                results[method].sort(key=lambda r: BENCHMARK_SEEDS.index(r["seed"]) if r["seed"] in BENCHMARK_SEEDS else r["seed"])
                _save_3d_results(results, metadata, args.output_json, args.output_npz)
        else:
            with ctx.Pool(processes=n_proc, initializer=_worker_init) as pool:
                for res in pool.imap_unordered(_run_3d_method_seed, task_args):
                    results[method].append(res)
                    det = res["detailed"]
                    n_int = len(res.get("intervention_history", []))
                    print(
                        f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.2f} W | "
                        f"Best={res['best_score']:.2f} W (+{(res['best_score']-baseline_power)/baseline_power*100:.2f}%) | "
                        f"Cp={det['Cp']:.4f} | T={det['thrust_N']:.1f} N | Feas={det['is_feasible']} | Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                    results[method].sort(key=lambda r: BENCHMARK_SEEDS.index(r["seed"]) if r["seed"] in BENCHMARK_SEEDS else r["seed"])
                    _save_3d_results(results, metadata, args.output_json, args.output_npz)

        sc = [r["best_score"] for r in results[method]]
        print(
            f"<<< [3D {method} DONE in {time.time() - t_var:.1f}s] "
            f"Mean={np.mean(sc):.2f} ± {np.std(sc):.2f} W (+{(np.mean(sc)-baseline_power)/baseline_power*100:.2f}%) | "
            f"Med={np.median(sc):.2f} | Max={np.max(sc):.2f}",
            flush=True,
        )

    _save_3d_results(results, metadata, args.output_json, args.output_npz)
    print_summary(results, metadata)


if __name__ == "__main__":
    main()
