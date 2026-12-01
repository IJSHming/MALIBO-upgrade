"""Decoupled 3D Baseline Optimizers (TuRBO-1 and LLM-Meta-TuRBO) for Perturbed DTU 10 MW RWT.

Maintains exact bit-for-bit n_init=15 initialization parity with CoLT-MALIBO and Paper-Exact MALIBO.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from src.case_3d.base_optimizer import BaseBladeOptimizer
from src.case_3d.blade_geometry import unpack_blade_params
from src.case_3d.evaluator import WindTurbineBladeEvaluator
from src.case_3d.llm_agent import LLMMALIBO3DAgent
from src.case_3d.upgraded_malibo import convert_directional_strategy_to_blade_delta


def _matern52(x1: np.ndarray, x2: np.ndarray, lengthscale: float = 0.35) -> np.ndarray:
    dist = cdist(x1 / lengthscale, x2 / lengthscale, metric="euclidean")
    sqrt5 = 2.23606797749979
    return (1.0 + sqrt5 * dist + (5.0 / 3.0) * (dist ** 2)) * np.exp(-sqrt5 * dist)


def _format_3d_result(
    method: str,
    seed: int,
    best_x: np.ndarray,
    best_score: float,
    history: List[float],
    c_feas: List[float],
    n_init: int,
    evaluator: WindTurbineBladeEvaluator,
    elapsed: float,
    interventions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    det = evaluator.evaluate_detailed(best_x)
    post_feas = c_feas[n_init:]
    out: Dict[str, Any] = {
        "method": method,
        "seed": int(seed),
        "best_score": float(best_score),
        "history": [float(v) for v in history],
        "best_x": [float(v) for v in best_x],
        "post_init_feasibility_rate": float(np.mean(post_feas)) if post_feas else 1.0,
        "detailed": {
            "power_W": float(det.get("power_W", 0.0)),
            "power_kW": float(det.get("power_kW", 0.0)),
            "torque_Nm": float(det.get("torque_Nm", 0.0)),
            "torque_kNm": float(det.get("torque_kNm", 0.0)),
            "thrust_N": float(det.get("thrust_N", 0.0)),
            "thrust_kN": float(det.get("thrust_kN", 0.0)),
            "moment_Nm": float(det.get("moment_Nm", 0.0)),
            "moment_kNm": float(det.get("moment_kNm", 0.0)),
            "Cp": float(det.get("Cp", 0.0)),
            "Ct": float(det.get("Ct", 0.0)),
            "is_feasible": bool(det.get("is_feasible", det.get("feasible", False))),
            "total_penalty": float(det.get("total_penalty", 0.0)),
            "span_radii": [float(v) for v in det.get("span_radii", [])],
            "span_chord": [float(v) for v in det.get("span_chord", [])],
            "span_twist_deg": [float(v) for v in det.get("span_twist_deg", [])],
            "span_alpha_deg": [float(v) for v in det.get("span_alpha_deg", [])],
            "blade_pitch_deg": float(det.get("blade_pitch_deg", 0.0)),
            "span_effective_pitch_deg": [float(v) for v in det.get("span_effective_pitch_deg", [])],
        },
        "elapsed_seconds": float(elapsed),
    }
    if interventions is not None:
        out["intervention_history"] = interventions
    return out


class TuRBO3DOptimizer(BaseBladeOptimizer):
    """Exact Vanilla TuRBO-1 baseline (Matérn-5/2 GP + Cholesky Thompson sampling, D=63)."""

    def __init__(
        self,
        evaluator: WindTurbineBladeEvaluator,
        x0: Optional[np.ndarray] = None,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        max_evals: int = 300,
        seed: int = 42,
        n_init: int = 15,
        length_init: float = 0.8,
        length_min: float = 0.5 ** 7,
        length_max: float = 1.6,
        success_tol: int = 3,
        failure_tol: int = 6,
        n_candidates: int = 5000,
    ):
        super().__init__(evaluator, x0, bounds, max_evals, seed)
        self.n_init = int(n_init)
        self.L_init = float(length_init)
        self.L_min = float(length_min)
        self.L_max = float(length_max)
        self.L = float(length_init)
        self.success_tol = int(success_tol)
        self.failure_tol = int(failure_tol)
        self.n_candidates = int(n_candidates)
        self.prob_perturb = min(20.0 / self.dim, 1.0)
        self.n_success = 0
        self.n_failure = 0

    def _adjust_tr(self, improved: bool) -> None:
        if improved:
            self.n_success += 1
            self.n_failure = 0
        else:
            self.n_success = 0
            self.n_failure += 1
        if self.n_success >= self.success_tol:
            self.L = min(self.L * 2.0, self.L_max)
            self.n_success = 0
        elif self.n_failure >= self.failure_tol:
            self.L = self.L / 2.0
            self.n_failure = 0
        if self.L < self.L_min:
            self.L = self.L_init
            self.n_success = 0
            self.n_failure = 0

    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        d = self.dim
        X_train: List[np.ndarray] = []
        Y_train: List[float] = []
        C_feas: List[float] = []

        score0 = self.evaluate_initial()
        u0 = self.to_unit(self.x0)
        X_train.append(u0)
        Y_train.append(score0)
        C_feas.append(1.0 if score0 > 0.0 else 0.0)

        for _ in range(1, self.n_init):
            if self.eval_count >= self.max_evals:
                break
            u_cand = np.clip(u0 + self.rng.uniform(-0.04, 0.04, size=d), 0.0, 1.0)
            score = self.evaluate(self.from_unit(u_cand))
            X_train.append(u_cand)
            Y_train.append(score)
            C_feas.append(1.0 if score > 0.0 else 0.0)

        while self.eval_count < self.max_evals:
            X_arr = np.array(X_train, dtype=np.float64)
            Y_arr = np.array(Y_train, dtype=np.float64)
            Y_gp = np.maximum(Y_arr, -300.0)
            Y_norm = (Y_gp - float(np.mean(Y_gp))) / (float(np.std(Y_gp)) + 1e-8)

            x_best_u = self.to_unit(self.best_x)
            lb_tr = np.clip(x_best_u - self.L / 2.0, 0.0, 1.0)
            ub_tr = np.clip(x_best_u + self.L / 2.0, 0.0, 1.0)

            n_cand = self.n_candidates
            cand_raw = self.rng.uniform(lb_tr, ub_tr, size=(n_cand, d))
            mask = self.rng.rand(n_cand, d) < self.prob_perturb
            mask_all_false = ~np.any(mask, axis=1)
            if np.any(mask_all_false):
                mask[mask_all_false, self.rng.randint(0, d, size=int(np.sum(mask_all_false)))] = True
            candidates = np.where(mask, cand_raw, x_best_u)

            K_train = _matern52(X_arr, X_arr, lengthscale=0.35) + 1e-4 * np.eye(len(X_arr))
            try:
                c_fac = cho_factor(K_train, lower=True)
                alpha_w = cho_solve(c_fac, Y_norm)
                K_ct = _matern52(candidates, X_arr, lengthscale=0.35)
                mu_c = K_ct @ alpha_w
                v = cho_solve(c_fac, K_ct.T)
                sigma_c = np.sqrt(np.maximum(1e-6, 1.0 - np.sum(K_ct.T * v, axis=0)))
                x_next_u = candidates[int(np.argmax(mu_c + sigma_c * self.rng.randn(n_cand)))]
            except Exception:
                x_next_u = candidates[0]

            score_before = self.best_score
            new_score = self.evaluate(self.from_unit(x_next_u))
            X_train.append(x_next_u)
            Y_train.append(new_score)
            C_feas.append(1.0 if new_score > 0.0 else 0.0)
            self._adjust_tr(new_score > score_before + 0.1)

        return _format_3d_result(
            method="TuRBO",
            seed=self.seed,
            best_x=self.best_x,
            best_score=self.best_score,
            history=self.history_best[: self.max_evals],
            c_feas=C_feas,
            n_init=self.n_init,
            evaluator=self.evaluator,
            elapsed=time.time() - t0,
        )


class LLMMetaTuRBO3DOptimizer(BaseBladeOptimizer):
    """Exact Stagnation-Adaptive LLM-Meta-TuRBO baseline (3D Perturbed DTU 10 MW RWT, D=63)."""

    def __init__(
        self,
        evaluator: WindTurbineBladeEvaluator,
        llm_agent: LLMMALIBO3DAgent,
        x0: Optional[np.ndarray] = None,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        max_evals: int = 300,
        seed: int = 42,
        n_init: int = 15,
        length_init: float = 0.8,
        length_min: float = 0.5 ** 7,
        length_max: float = 1.6,
        success_tol: int = 3,
        failure_tol: int = 6,
        n_candidates: int = 5000,
        milestone_steps: Tuple[int, ...] = (16,),
        stag_threshold: int = 10,
        min_intervention_interval: int = 18,
    ):
        super().__init__(evaluator, x0, bounds, max_evals, seed)
        self.n_init = int(n_init)
        self.L_init = float(length_init)
        self.L_min = float(length_min)
        self.L_max = float(length_max)
        self.base_L = float(length_init)
        self.scale_L_mult = 1.0
        self.scale_L_steps_left = 0
        self.L = float(length_init)
        self.success_tol = int(success_tol)
        self.failure_tol = int(failure_tol)
        self.n_candidates = int(n_candidates)
        self.prob_perturb = min(20.0 / self.dim, 1.0)
        self.temperature = 1.0
        self.llm_agent = llm_agent

        self.milestone_steps = set(milestone_steps)
        self.stag_threshold = int(stag_threshold)
        self.min_intervention_interval = int(min_intervention_interval)
        self.last_intervention_step = 0
        self.guide_direction_unit: Optional[np.ndarray] = None
        self.guide_direction_steps_left = 0
        self.intervention_history: List[Dict[str, Any]] = []
        self.n_success = 0
        self.n_failure = 0

    def _adjust_tr(self, improved: bool) -> None:
        if improved:
            self.n_success += 1
            self.n_failure = 0
        else:
            self.n_success = 0
            self.n_failure += 1
        if self.n_success >= self.success_tol:
            self.base_L = min(self.base_L * 2.0, self.L_max)
            self.n_success = 0
        elif self.n_failure >= self.failure_tol:
            self.base_L = self.base_L / 2.0
            self.n_failure = 0
        if self.base_L < self.L_min:
            self.base_L = self.L_init
            self.n_success = 0
            self.n_failure = 0
            self.scale_L_mult = 1.0
            self.scale_L_steps_left = 0
        if self.scale_L_steps_left > 0:
            self.scale_L_steps_left -= 1
            if self.scale_L_steps_left == 0:
                self.scale_L_mult = 1.0
        self.L = float(np.clip(self.base_L * self.scale_L_mult, self.L_min, self.L_max))

    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        d = self.dim
        X_train: List[np.ndarray] = []
        Y_train: List[float] = []
        C_feas: List[float] = []

        score0 = self.evaluate_initial()
        u0 = self.to_unit(self.x0)
        X_train.append(u0)
        Y_train.append(score0)
        C_feas.append(1.0 if score0 > 0.0 else 0.0)

        for _ in range(1, self.n_init):
            if self.eval_count >= self.max_evals:
                break
            u_cand = np.clip(u0 + self.rng.uniform(-0.04, 0.04, size=d), 0.0, 1.0)
            score = self.evaluate(self.from_unit(u_cand))
            X_train.append(u_cand)
            Y_train.append(score)
            C_feas.append(1.0 if score > 0.0 else 0.0)

        while self.eval_count < self.max_evals:
            step = self.eval_count + 1
            score_before = self.best_score

            is_milestone = (step in self.milestone_steps)
            is_stagnation = (
                self.stagnation_counter >= self.stag_threshold
                and (step - self.last_intervention_step) >= self.min_intervention_interval
            )
            if (step <= 180) and (is_milestone or is_stagnation):
                self.last_intervention_step = step
                trigger_reason = "post_init" if (is_milestone and not is_stagnation and step == 16) else "stagnation"
                det = self.evaluator.evaluate_detailed(self.best_x)
                stations = self.evaluator.param_model.get_station_info(self.best_x)
                st_metrics_list = det.get("geom_metrics", {}).get("station_metrics", [])
                span_alpha = det.get("span_alpha_deg", [])
                state_dict = {
                    "step": step,
                    "trigger_reason": trigger_reason,
                    "max_evals": self.max_evals,
                    "budget_left": self.max_evals - self.eval_count,
                    "wind_speed": self.evaluator.wind_speed,
                    "rpm": self.evaluator.rpm,
                    "omega": self.evaluator.omega,
                    "init_power_kW": self.initial_score,
                    "best_power_kW": self.best_score,
                    "best_torque_kNm": det.get("torque_kNm", 0.0),
                    "best_thrust_kN": det.get("thrust_kN", 0.0),
                    "max_allowable_thrust_kN": self.evaluator.max_allowable_thrust_kN,
                    "best_moment_kNm": det.get("moment_kNm", 0.0),
                    "max_allowable_moment_kNm": self.evaluator.max_allowable_moment_kNm,
                    "best_Cp": det.get("Cp", 0.0),
                    "best_Ct": det.get("Ct", 0.0),
                    "stagnation_counter": self.stagnation_counter,
                    "tr_length": self.L,
                    "success_counter": self.n_success,
                    "success_tolerance": self.success_tol,
                    "station_metrics": [
                        {
                            "radius": s["radius"],
                            "chord": s["chord"],
                            "twist": s["twist"],
                            "alpha_deg": float(span_alpha[s["global_idx"]]) if len(span_alpha) > s.get("global_idx", 999) else 0.0,
                            "max_t_rel": st_metrics_list[k].get("max_t_rel", 0.17) if k < len(st_metrics_list) else 0.17,
                        }
                        for k, s in enumerate(stations)
                    ],
                }
                action = self.llm_agent.decide_action(state_dict)
                self.intervention_history.append({
                    "step": step,
                    "trigger_reason": trigger_reason,
                    "action": action,
                })

                self.scale_L_mult = float(action.get("length_scale_factor", 1.0))
                self.scale_L_steps_left = 12
                self.L = float(np.clip(self.base_L * self.scale_L_mult, self.L_min, self.L_max))
                self.prob_perturb = float(action.get("prob_perturb", min(20.0 / d, 1.0)))
                self.temperature = float(action.get("exploration_weight", 1.0))

                delta_dir = convert_directional_strategy_to_blade_delta(action.get("directional_strategy"), dim=d)
                cand_to_eval = None
                if np.linalg.norm(delta_dir) > 1e-8:
                    for s_fac in (1.0, 0.5, 0.25):
                        trial_x = np.clip(self.best_x + s_fac * delta_dir, self.lower_bounds, self.upper_bounds)
                        is_fatal, _, metrics = self.evaluator.validate_geometry(trial_x)
                        is_geom_ok, total_pen, _ = self.evaluator.calculate_penalties(metrics)
                        if not is_fatal and is_geom_ok and total_pen == 0.0:
                            cand_to_eval = trial_x
                            break

                if cand_to_eval is not None:
                    u_best = self.to_unit(self.best_x)
                    u_cand = self.to_unit(cand_to_eval)
                    diff_u = u_cand - u_best
                    norm_u = float(np.linalg.norm(diff_u))
                    if norm_u > 1e-4:
                        self.guide_direction_unit = diff_u / norm_u
                        self.guide_direction_steps_left = 15
                    cand_score = self.evaluate(cand_to_eval)
                    X_train.append(u_cand)
                    Y_train.append(cand_score)
                    C_feas.append(1.0 if cand_score > 0.0 else 0.0)
                    self._adjust_tr(cand_score > score_before + 0.1)
                    if self.eval_count >= self.max_evals:
                        break
                    continue

            X_arr = np.array(X_train, dtype=np.float64)
            Y_arr = np.array(Y_train, dtype=np.float64)
            Y_gp = np.maximum(Y_arr, -300.0)
            Y_norm = (Y_gp - float(np.mean(Y_gp))) / (float(np.std(Y_gp)) + 1e-8)

            x_best_u = self.to_unit(self.best_x)
            lb_tr = np.clip(x_best_u - self.L / 2.0, 0.0, 1.0)
            ub_tr = np.clip(x_best_u + self.L / 2.0, 0.0, 1.0)

            n_cand = self.n_candidates
            cand_raw = self.rng.uniform(lb_tr, ub_tr, size=(n_cand, d))
            mask = self.rng.rand(n_cand, d) < self.prob_perturb
            mask_all_false = ~np.any(mask, axis=1)
            if np.any(mask_all_false):
                mask[mask_all_false, self.rng.randint(0, d, size=int(np.sum(mask_all_false)))] = True
            candidates = np.where(mask, cand_raw, x_best_u)

            if (
                self.guide_direction_unit is not None
                and self.guide_direction_steps_left > 0
                and step <= 195
            ):
                n_dir = min(1500, n_cand // 3)
                step_scale = self.rng.uniform(0.05 * self.L, 0.65 * self.L, size=(n_dir, 1))
                dir_cands = (
                    x_best_u
                    + step_scale * self.guide_direction_unit
                    + self.rng.normal(0.0, 0.03 * self.L, size=(n_dir, d))
                )
                candidates[:n_dir] = np.clip(dir_cands, lb_tr, ub_tr)
                self.guide_direction_steps_left -= 1

            K_train = _matern52(X_arr, X_arr, lengthscale=0.35) + 1e-4 * np.eye(len(X_arr))
            try:
                c_fac = cho_factor(K_train, lower=True)
                alpha_w = cho_solve(c_fac, Y_norm)
                K_ct = _matern52(candidates, X_arr, lengthscale=0.35)
                mu_c = K_ct @ alpha_w
                v = cho_solve(c_fac, K_ct.T)
                sigma_c = np.sqrt(np.maximum(1e-6, 1.0 - np.sum(K_ct.T * v, axis=0)))
                x_next_u = candidates[int(np.argmax(mu_c + (sigma_c * self.temperature) * self.rng.randn(n_cand)))]
            except Exception:
                x_next_u = candidates[0]

            score_before = self.best_score
            new_score = self.evaluate(self.from_unit(x_next_u))
            X_train.append(x_next_u)
            Y_train.append(new_score)
            C_feas.append(1.0 if new_score > 0.0 else 0.0)
            self._adjust_tr(new_score > score_before + 0.1)

        return _format_3d_result(
            method="LLM-Meta-TuRBO",
            seed=self.seed,
            best_x=self.best_x,
            best_score=self.best_score,
            history=self.history_best[: self.max_evals],
            c_feas=C_feas,
            n_init=self.n_init,
            evaluator=self.evaluator,
            elapsed=time.time() - t0,
            interventions=self.intervention_history,
        )
