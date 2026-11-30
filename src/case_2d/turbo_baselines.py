"""Decoupled 2D Baseline Optimizers (TuRBO-1 and LLM-Meta-TuRBO) for Boeing 737B Airfoil Benchmark.

Maintains exact bit-for-bit n_init=15 initialization parity with CoLT-MALIBO and Paper-Exact MALIBO.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from src.case_2d.airfoil_utils import BASELINE_AIRFOIL_NAME, theta_to_coordinates
from src.case_2d.base_optimizer import BaseAirfoilOptimizer
from src.case_2d.evaluator import AerodynamicEvaluator
from src.case_2d.llm_agent import LLMMALIBO2DAgent
from src.case_2d.upgraded_malibo import convert_directional_strategy


def _matern52(x1: np.ndarray, x2: np.ndarray, lengthscale: float = 0.30) -> np.ndarray:
    dist = cdist(x1 / lengthscale, x2 / lengthscale, metric="euclidean")
    sqrt5 = 2.23606797749979
    return (1.0 + sqrt5 * dist + (5.0 / 3.0) * (dist ** 2)) * np.exp(-sqrt5 * dist)


def _format_2d_result(
    method: str,
    seed: int,
    best_x: np.ndarray,
    best_score: float,
    history: List[float],
    c_feas: List[float],
    n_init: int,
    evaluator: AerodynamicEvaluator,
    elapsed: float,
    interventions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    det = evaluator.evaluate_detailed(best_x)
    coords = theta_to_coordinates(best_x)
    post_feas = c_feas[n_init:]
    out: Dict[str, Any] = {
        "method": method,
        "seed": int(seed),
        "best_score": float(best_score),
        "history": [float(v) for v in history],
        "best_x": [float(v) for v in best_x],
        "post_init_feasibility_rate": float(np.mean(post_feas)) if post_feas else 1.0,
        "coordinates": {k: v.tolist() for k, v in coords.items()},
        "detailed": {
            "cl": float(det.get("cl", 0.0)),
            "cd": float(det.get("cd", 0.0)),
            "cm": float(det.get("cm", 0.0)),
            "t_max": float(det.get("t_max", 0.0)),
            "x_t_max": float(det.get("x_t_max", 0.0)),
            "area": float(det.get("area", 0.0)),
            "is_feasible": bool(det.get("is_feasible", True)),
        },
        "elapsed_seconds": float(elapsed),
    }
    if interventions is not None:
        out["interventions"] = interventions
    return out


class TuRBO2DOptimizer(BaseAirfoilOptimizer):
    """Exact Vanilla TuRBO-1 baseline (Matérn-5/2 GP + Cholesky Thompson sampling)."""

    def __init__(
        self,
        evaluator: AerodynamicEvaluator,
        x0: np.ndarray,
        bounds: Tuple[np.ndarray, np.ndarray],
        max_evals: int = 300,
        seed: int = 42,
        n_init: int = 15,
        length_init: float = 0.8,
        length_min: float = 0.5 ** 7,
        length_max: float = 1.6,
        success_tol: int = 3,
        failure_tol: int = 4,
    ):
        super().__init__(evaluator, x0, bounds, max_evals, seed, is_meta=False)
        self.n_init = int(n_init)
        self.L_init = float(length_init)
        self.L_min = float(length_min)
        self.L_max = float(length_max)
        self.base_L = float(length_init)
        self.L = float(length_init)
        self.success_tol = int(success_tol)
        self.failure_tol = int(failure_tol)
        self.n_success = 0
        self.n_failure = 0

    def get_state(self) -> np.ndarray:
        return self.get_base_state()

    def apply_action(self, action: np.ndarray):
        pass

    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        d = len(self.x0)
        dim_range = self.upper_bounds - self.lower_bounds

        def to_unit(x):
            return np.clip((x - self.lower_bounds) / (dim_range + 1e-12), 0.0, 1.0)

        def from_unit(u):
            return np.clip(self.lower_bounds + u * dim_range, self.lower_bounds, self.upper_bounds)

        X_train: List[np.ndarray] = []
        Y_train: List[float] = []
        C_feas: List[float] = []

        score0 = self.evaluate(self.x0)
        self.initial_score = score0
        X_train.append(to_unit(self.x0))
        Y_train.append(score0)
        C_feas.append(1.0 if score0 > -5.0 else 0.0)

        for _ in range(1, self.n_init):
            if self.eval_count >= self.max_evals:
                break
            noise = self.rng.uniform(-0.03, 0.03, size=d)
            x_cand = np.clip(self.x0 + noise, self.lower_bounds, self.upper_bounds)
            score = self.evaluate(x_cand)
            X_train.append(to_unit(x_cand))
            Y_train.append(score)
            C_feas.append(1.0 if score > -5.0 else 0.0)

        while self.eval_count < self.max_evals:
            score_before = self.best_score
            self.L = self.base_L

            X_arr = np.array(X_train, dtype=np.float64)
            Y_arr = np.array(Y_train, dtype=np.float64)
            Y_gp = np.maximum(Y_arr, 0.0)
            y_mean = float(np.mean(Y_gp))
            y_std = max(float(np.std(Y_gp)), 1e-4)
            Y_norm = (Y_gp - y_mean) / y_std

            K = _matern52(X_arr, X_arr, lengthscale=0.30) + 1e-4 * np.eye(len(X_arr))
            try:
                L_chol = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                K += 1e-2 * np.eye(len(X_arr))
                L_chol = np.linalg.cholesky(K)

            z_chol = solve_triangular(L_chol, Y_norm, lower=True)
            alpha = solve_triangular(L_chol.T, z_chol, lower=False)

            x_best_unit = to_unit(self.best_x)
            tr_lb = np.clip(x_best_unit - self.L / 2.0, 0.0, 1.0)
            tr_ub = np.clip(x_best_unit + self.L / 2.0, 0.0, 1.0)

            n_cand = 800
            cand_samples = self.rng.uniform(tr_lb, tr_ub, size=(n_cand, d))
            prob_perturb = min(20.0 / d, 1.0)
            mask = self.rng.rand(n_cand, d) > prob_perturb
            mask[self.rng.rand(n_cand) < 0.1, :] = False
            cand_samples[mask] = np.broadcast_to(x_best_unit, (n_cand, d))[mask]

            K_star = _matern52(cand_samples, X_arr, lengthscale=0.30)
            mu = K_star @ alpha
            v = solve_triangular(L_chol, K_star.T, lower=True)
            sigma = np.sqrt(np.clip(1.0 - np.sum(v ** 2, axis=0), 1e-6, None))

            ts = mu + sigma * self.rng.randn(n_cand)
            next_u = cand_samples[int(np.argmax(ts))]
            new_score = self.evaluate(from_unit(next_u))
            X_train.append(next_u)
            Y_train.append(new_score)
            C_feas.append(1.0 if new_score > -5.0 else 0.0)

            if new_score > score_before + 1e-3:
                self.n_success += 1
                self.n_failure = 0
            else:
                self.n_failure += 1
                self.n_success = 0

            if self.n_success >= self.success_tol:
                self.base_L = min(self.base_L * 2.0, self.L_max)
                self.n_success = 0
            elif self.n_failure >= self.failure_tol:
                self.base_L = self.base_L / 2.0
                if self.base_L < self.L_min * 1.5:
                    self.base_L = self.L_init
                self.n_failure = 0

        while len(self.history_best) < self.max_evals:
            self.history_best.append(self.best_score)

        return _format_2d_result(
            method="Vanilla-TuRBO",
            seed=self.seed,
            best_x=self.best_x,
            best_score=self.best_score,
            history=self.history_best[: self.max_evals],
            c_feas=C_feas,
            n_init=self.n_init,
            evaluator=self.evaluator,
            elapsed=time.time() - t0,
        )


class LLMMetaTuRBO2DOptimizer(BaseAirfoilOptimizer):
    """Exact Stagnation-Adaptive LLM-Meta-TuRBO baseline (2D B737B)."""

    def __init__(
        self,
        evaluator: AerodynamicEvaluator,
        x0: np.ndarray,
        bounds: Tuple[np.ndarray, np.ndarray],
        llm_agent: LLMMALIBO2DAgent,
        airfoil_name: str = BASELINE_AIRFOIL_NAME,
        max_evals: int = 300,
        seed: int = 42,
        n_init: int = 15,
        length_init: float = 0.8,
        length_min: float = 0.5 ** 7,
        length_max: float = 1.6,
        success_tol: int = 3,
        failure_tol: int = 4,
        milestone_steps: Tuple[int, ...] = (16,),
        stag_threshold: int = 10,
        min_intervention_interval: int = 18,
    ):
        super().__init__(evaluator, x0, bounds, max_evals, seed, is_meta=True)
        self.airfoil_name = airfoil_name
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
        self.n_success = 0
        self.n_failure = 0
        self.temperature = 1.0
        self.prob_perturb = min(20.0 / len(self.x0), 1.0)
        self.llm_agent = llm_agent

        self.milestone_steps = set(milestone_steps)
        self.stag_threshold = int(stag_threshold)
        self.min_intervention_interval = int(min_intervention_interval)
        self.last_intervention_step = 0
        self.guide_direction_unit: Optional[np.ndarray] = None
        self.guide_direction_steps_left = 0
        self.intervention_history: List[Dict[str, Any]] = []

    def get_state(self) -> np.ndarray:
        return self.get_base_state()

    def apply_action(self, action: np.ndarray):
        pass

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
            if self.base_L < self.L_min * 1.5:
                self.base_L = self.L_init
                self.scale_L_mult = 1.0
                self.scale_L_steps_left = 0
            self.n_failure = 0
        if self.scale_L_steps_left > 0:
            self.scale_L_steps_left -= 1
            if self.scale_L_steps_left == 0:
                self.scale_L_mult = 1.0
        self.L = float(np.clip(self.base_L * self.scale_L_mult, self.L_min, self.L_max))

    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        d = len(self.x0)
        dim_range = self.upper_bounds - self.lower_bounds

        def to_unit(x):
            return np.clip((x - self.lower_bounds) / (dim_range + 1e-12), 0.0, 1.0)

        def from_unit(u):
            return np.clip(self.lower_bounds + u * dim_range, self.lower_bounds, self.upper_bounds)

        X_train: List[np.ndarray] = []
        Y_train: List[float] = []
        C_feas: List[float] = []

        score0 = self.evaluate(self.x0)
        self.initial_score = score0
        X_train.append(to_unit(self.x0))
        Y_train.append(score0)
        C_feas.append(1.0 if score0 > -5.0 else 0.0)

        for _ in range(1, self.n_init):
            if self.eval_count >= self.max_evals:
                break
            noise = self.rng.uniform(-0.03, 0.03, size=d)
            x_cand = np.clip(self.x0 + noise, self.lower_bounds, self.upper_bounds)
            score = self.evaluate(x_cand)
            X_train.append(to_unit(x_cand))
            Y_train.append(score)
            C_feas.append(1.0 if score > -5.0 else 0.0)

        while self.eval_count < self.max_evals:
            score_before = self.best_score
            step = self.eval_count + 1

            is_milestone = (step in self.milestone_steps)
            is_stagnation = (
                self.stagnation_counter >= self.stag_threshold
                and (step - self.last_intervention_step) >= self.min_intervention_interval
            )
            if (step <= 180) and (is_milestone or is_stagnation):
                self.last_intervention_step = step
                trigger_reason = "post_init" if (is_milestone and not is_stagnation and step == 16) else "stagnation"
                det = self.evaluator.evaluate_detailed(self.best_x)
                state_dict = {
                    "airfoil_name": self.airfoil_name,
                    "reynolds": self.evaluator.Re,
                    "alpha": self.evaluator.alpha,
                    "step": step,
                    "trigger_reason": trigger_reason,
                    "max_evals": self.max_evals,
                    "budget_left": self.max_evals - self.eval_count,
                    "dim": d,
                    "init_ld": self.initial_score,
                    "best_ld": self.best_score,
                    "best_cl": det.get("cl", 0.0),
                    "best_cd": det.get("cd", 0.0),
                    "best_cm": det.get("cm", 0.0),
                    "best_t_max": det.get("t_max", 0.0),
                    "stagnation_count": self.stagnation_counter,
                    "tr_length": self.L,
                    "success_counter": self.n_success,
                    "success_tolerance": self.success_tol,
                }
                action = self.llm_agent.decide_action(state_dict)
                self.intervention_history.append({
                    "step": step,
                    "trigger_reason": trigger_reason,
                    "action": action,
                })
                self.scale_L_mult = float(action["length_scale_factor"])
                self.scale_L_steps_left = 12
                self.L = float(np.clip(self.base_L * self.scale_L_mult, self.L_min, self.L_max))
                self.prob_perturb = float(action["prob_perturb"])
                self.temperature = float(action["exploration_weight"])

                delta_dir = convert_directional_strategy(action.get("directional_strategy"))
                cand_to_eval = None
                if np.linalg.norm(delta_dir) > 1e-8:
                    for s_fac in (1.0, 0.5, 0.25):
                        trial_x = np.clip(self.best_x + s_fac * delta_dir, self.lower_bounds, self.upper_bounds)
                        try:
                            _, k_af = self.evaluator._theta_to_kulfan(trial_x)
                            is_fatal, _, metrics = self.evaluator.validate_geometry(k_af)
                            is_geom_ok, total_penalty, _, _ = self.evaluator.calculate_penalties(metrics)
                            if not is_fatal and is_geom_ok and total_penalty == 0.0:
                                cand_to_eval = trial_x
                                break
                        except Exception:
                            pass

                if cand_to_eval is not None:
                    u_best = to_unit(self.best_x)
                    u_cand = to_unit(cand_to_eval)
                    diff_u = u_cand - u_best
                    norm_u = float(np.linalg.norm(diff_u))
                    if norm_u > 1e-4:
                        self.guide_direction_unit = diff_u / norm_u
                        self.guide_direction_steps_left = 15
                    cand_score = self.evaluate(cand_to_eval)
                    X_train.append(u_cand)
                    Y_train.append(cand_score)
                    C_feas.append(1.0 if cand_score > -5.0 else 0.0)
                    self._adjust_tr(cand_score > score_before + 1e-3)
                    if self.eval_count >= self.max_evals:
                        break
                    continue

            X_arr = np.array(X_train, dtype=np.float64)
            Y_arr = np.array(Y_train, dtype=np.float64)
            Y_gp = np.maximum(Y_arr, 0.0)
            y_mean = float(np.mean(Y_gp))
            y_std = max(float(np.std(Y_gp)), 1e-4)
            Y_norm = (Y_gp - y_mean) / y_std

            K = _matern52(X_arr, X_arr, lengthscale=0.30) + 1e-4 * np.eye(len(X_arr))
            try:
                L_chol = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                K += 1e-2 * np.eye(len(X_arr))
                L_chol = np.linalg.cholesky(K)

            z_chol = solve_triangular(L_chol, Y_norm, lower=True)
            alpha = solve_triangular(L_chol.T, z_chol, lower=False)

            x_best_unit = to_unit(self.best_x)
            tr_lb = np.clip(x_best_unit - self.L / 2.0, 0.0, 1.0)
            tr_ub = np.clip(x_best_unit + self.L / 2.0, 0.0, 1.0)

            n_cand = 800
            cand_samples = self.rng.uniform(tr_lb, tr_ub, size=(n_cand, d))
            mask = self.rng.rand(n_cand, d) > self.prob_perturb
            mask[self.rng.rand(n_cand) < 0.1, :] = False
            cand_samples[mask] = np.broadcast_to(x_best_unit, (n_cand, d))[mask]

            if (
                self.guide_direction_unit is not None
                and self.guide_direction_steps_left > 0
                and step <= 195
            ):
                n_dir = min(240, n_cand // 3)
                drift = self.rng.uniform(0.05 * self.L, 0.65 * self.L, size=(n_dir, 1))
                dir_cands = (
                    x_best_unit
                    + drift * self.guide_direction_unit
                    + self.rng.normal(0.0, 0.03 * self.L, size=(n_dir, d))
                )
                cand_samples[:n_dir] = np.clip(dir_cands, tr_lb, tr_ub)
                self.guide_direction_steps_left -= 1

            K_star = _matern52(cand_samples, X_arr, lengthscale=0.30)
            mu = K_star @ alpha
            v = solve_triangular(L_chol, K_star.T, lower=True)
            sigma = np.sqrt(np.clip(1.0 - np.sum(v ** 2, axis=0), 1e-6, None))

            ts = mu + self.temperature * sigma * self.rng.randn(n_cand)
            next_u = cand_samples[int(np.argmax(ts))]
            new_score = self.evaluate(from_unit(next_u))
            X_train.append(next_u)
            Y_train.append(new_score)
            C_feas.append(1.0 if new_score > -5.0 else 0.0)
            self._adjust_tr(new_score > score_before + 1e-3)

        while len(self.history_best) < self.max_evals:
            self.history_best.append(self.best_score)

        return _format_2d_result(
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
