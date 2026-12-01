"""3D Perturbed DTU 10 MW Offshore Wind Turbine (Madsen et al., 2019 / IEA Wind Task 37) 7-Method Main & Ablation Benchmark Runner
(V=8.0 m/s, 6.69 rpm / TSR=7.81, pitch=0.0 deg, T<=1.25*T_0, M_bend<=1.20*M_0, D=63, NFE=300, 10 seeds).

Group 1 (Main Comparison — Baselines vs. Proposed Full Method):
  - TuRBO          (TuRBO-1 baseline, Matérn-5/2 GP)
  - MALIBO         (Paper-Exact MALIBO baseline: global search, fixed gamma=1/3, zero-leakage DTU-10MW checkpoint)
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
    AIR_DENSITY,
    AIR_VISCOSITY,
    BASELINE_PITCH_DEG,
    BASELINE_RPM,
    BASELINE_WIND_SPEED,
    BEM_NUM_SECTIONS,
    HUB_RADIUS,
    NUM_BLADES,
    ROTOR_RADIUS,
)
from src.case_3d.evaluator import WindTurbineBladeEvaluator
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
    wind_speed: float,
    rpm: float,
    pitch_deg: float,
    n_bem: int,
    max_evals: int,
    seeds: List[int],
) -> Dict[str, Any]:
    ev = WindTurbineBladeEvaluator(
        wind_speed=wind_speed,
        rpm=rpm,
        pitch_angle_deg=pitch_deg,
        n_bem_stations=n_bem,
    )
    det = ev.evaluate_detailed(ev.baseline_x0)
    return {
        "benchmark": "PerturbedDTU10MW_Madsen2019",
        "benchmark_label": "Perturbed DTU 10 MW Offshore RWT (IEA Wind Task 37 / Madsen et al., 2019)",
        "wind_speed": float(wind_speed),
        "tsr": float((rpm * np.pi / 30.0) * ROTOR_RADIUS / wind_speed),
        "rpm": float(rpm),
        "pitch_angle_deg": float(pitch_deg),
        "rotor_radius_m": float(ROTOR_RADIUS),
        "hub_radius_m": float(HUB_RADIUS),
        "num_blades": int(NUM_BLADES),
        "air_density": float(AIR_DENSITY),
        "air_viscosity": float(AIR_VISCOSITY),
        "n_bem_stations": int(n_bem),
        "dim": int(len(ev.baseline_x0)),
        "max_evals": int(max_evals),
        "n_init": 15,
        "seeds": [int(s) for s in seeds],
        "baseline_power_kW": float(det["power_kW"]),
        "baseline_torque_kNm": float(det["torque_kNm"]),
        "baseline_thrust_kN": float(det["thrust_kN"]),
        "baseline_moment_kNm": float(det["moment_kNm"]),
        "max_allowable_thrust_kN": float(ev.max_allowable_thrust_kN),
        "max_allowable_moment_kNm": float(ev.max_allowable_moment_kNm),
        "baseline_Cp": float(det["Cp"]),
        "baseline_Ct": float(det["Ct"]),
        "baseline_detailed": {
            "power_W": float(det["power_W"]),
            "power_kW": float(det["power_kW"]),
            "torque_Nm": float(det["torque_Nm"]),
            "torque_kNm": float(det["torque_kNm"]),
            "thrust_N": float(det["thrust_N"]),
            "thrust_kN": float(det["thrust_kN"]),
            "moment_Nm": float(det["moment_Nm"]),
            "moment_kNm": float(det["moment_kNm"]),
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
        wind_speed,
        rpm,
        pitch_deg,
        n_bem,
        max_evals,
        ckpt_path,
        llm_url,
        llm_model,
        device_str,
    ) = args

    ev = WindTurbineBladeEvaluator(
        wind_speed=wind_speed,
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
    base_power = float(metadata["baseline_power_kW"])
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
        thrusts = np.array([r["detailed"]["thrust_kN"] for r in rows], dtype=np.float64)
        moments = np.array([r["detailed"]["moment_kNm"] for r in rows], dtype=np.float64)
        times = np.array([r["elapsed_seconds"] for r in rows], dtype=np.float64)
        feas = sum(1 for r in rows if r["detailed"].get("is_feasible", False))
        summary.append({
            "method": name,
            "n_seeds": len(rows),
            "step15_mean": float(np.mean(s15)),
            "step15_std": float(np.std(s15)),
            "mean_power_kW": float(np.mean(sc)),
            "std_power_kW": float(np.std(sc)),
            "median_power_kW": float(np.median(sc)),
            "min_power_kW": float(np.min(sc)),
            "max_power_kW": float(np.max(sc)),
            "gain_vs_baseline_pct": float((np.mean(sc) - base_power) / base_power * 100.0),
            "delta_vs_malibo_kW": float(np.mean(sc) - m_base) if m_base is not None else None,
            "delta_vs_turbo_kW": float(np.mean(sc) - t_base) if t_base is not None else None,
            "mean_Cp": float(np.mean(cps)),
            "mean_thrust_kN": float(np.mean(thrusts)),
            "mean_moment_kNm": float(np.mean(moments)),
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
    base_power = float(metadata["baseline_power_kW"])
    print("\n" + "=" * 138)
    print(
        f" 3D Perturbed DTU 10 MW Offshore RWT 7-Method Summary "
        f"(V={metadata['wind_speed']:.1f} m/s, {metadata['rpm']:.2f} rpm / TSR={metadata['tsr']:.2f}, "
        f"Base={base_power:.1f} kW / Cp={metadata['baseline_Cp']:.4f}, "
        f"T_cap={metadata['max_allowable_thrust_kN']:.1f} kN, M_cap={metadata['max_allowable_moment_kNm']:.1f} kNm, D=63, NFE=300)"
    )
    print("=" * 138)
    print(f"{'Method':<16} | {'Step15 (kW)':<13} | {'Power Mean ± SD (kW)':<21} | {'Med [Min, Max]':<22} | {'Gain/Base':<10} | {'Mean Cp':<8} | {'Thrust':<9} | {'Moment':<10} | {'Time':<6}")
    print("-" * 138)
    for name in METHOD_ORDER:
        rows = results.get(name, [])
        if not rows:
            continue
        sc = np.array([r["best_score"] for r in rows])
        s15 = np.array([r["history"][14] for r in rows])
        cps = np.array([r["detailed"]["Cp"] for r in rows])
        th = np.array([r["detailed"]["thrust_kN"] for r in rows])
        mo = np.array([r["detailed"]["moment_kNm"] for r in rows])
        tm = np.array([r["elapsed_seconds"] for r in rows])
        gain = (np.mean(sc) - base_power) / base_power * 100.0
        print(
            f"{name:<16} | {np.mean(s15):6.1f}±{np.std(s15):5.1f} | "
            f"{np.mean(sc):7.1f} ± {np.std(sc):5.1f}      | "
            f"{np.median(sc):6.1f} [{np.min(sc):6.1f},{np.max(sc):6.1f}] | "
            f"{gain:+7.2f}%  | {np.mean(cps):6.4f}  | {np.mean(th):5.1f} kN | {np.mean(mo):7.1f} kNm | {np.mean(tm):4.1f}s"
        )
    print("=" * 138)


def main():
    parser = argparse.ArgumentParser(description="3D Perturbed DTU 10 MW 7-Method Main & Ablation Benchmark")
    parser.add_argument("--wind_speed", type=float, default=BASELINE_WIND_SPEED)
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
    metadata = _build_3d_metadata(args.wind_speed, args.rpm, args.pitch_deg, args.n_bem, args.max_evals, seeds)
    baseline_power = float(metadata["baseline_power_kW"])

    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHOD_ORDER}
    if not args.force_rerun and os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            prev_blob = json.load(f)
        if prev_blob.get("metadata", {}).get("benchmark") == "PerturbedDTU10MW_Madsen2019":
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
                method, s, args.wind_speed, args.rpm, args.pitch_deg, args.n_bem, args.max_evals,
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
                    f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.1f} kW | "
                    f"Best={res['best_score']:.1f} kW (+{(res['best_score']-baseline_power)/baseline_power*100:.2f}%) | "
                    f"Cp={det['Cp']:.4f} | T={det['thrust_kN']:.1f} kN | M={det['moment_kNm']:.1f} kNm | "
                    f"Feas={det['is_feasible']} | Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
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
                        f"    [{method} Seed {res['seed']:4d}] Step15={res['history'][14]:.1f} kW | "
                        f"Best={res['best_score']:.1f} kW (+{(res['best_score']-baseline_power)/baseline_power*100:.2f}%) | "
                        f"Cp={det['Cp']:.4f} | T={det['thrust_kN']:.1f} kN | M={det['moment_kNm']:.1f} kNm | "
                        f"Feas={det['is_feasible']} | Calls={n_int} | Time={res['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                    results[method].sort(key=lambda r: BENCHMARK_SEEDS.index(r["seed"]) if r["seed"] in BENCHMARK_SEEDS else r["seed"])
                    _save_3d_results(results, metadata, args.output_json, args.output_npz)

        sc = [r["best_score"] for r in results[method]]
        print(
            f"<<< [3D {method} DONE in {time.time() - t_var:.1f}s] "
            f"Mean={np.mean(sc):.1f} ± {np.std(sc):.1f} kW (+{(np.mean(sc)-baseline_power)/baseline_power*100:.2f}%) | "
            f"Med={np.median(sc):.1f} | Max={np.max(sc):.1f}",
            flush=True,
        )

    _save_3d_results(results, metadata, args.output_json, args.output_npz)
    print_summary(results, metadata)


if __name__ == "__main__":
    main()
