"""3D 潮流能水轮机叶片高保真水动力与几何约束综合评估器（Bahaj et al., 2007 基准）。

严格对齐 Bahaj, Molland, Chaplin & Batten (2007, Renewable Energy 32(3):407-426):
- 转子: R = 0.400 m (D = 0.800 m), B = 3 叶片, 水动力 NACA 63-8xx 升力段 r in [0.080, 0.400] m (31 全余弦截面);
- 流体介质: 标准海水 (rho = 1025.0 kg/m^3, mu = 1.08e-3 Pa*s);
- 目标测试工况: 来流流速 V_inf = 1.73 m/s, 轮毂安装角 theta_hub = 25.0 deg (叶尖变桨角 pitch_tip = 10.0 deg),
  转速 = 206.5 rpm (TSR = 5.00), 推力约束上限 T <= 1.15 * T_baseline;
- 求解器: 向量化叶素动量理论 (BEM) 耦合 NeuralFoil ('xxxlarge') 水翼极线、Viterna-Corrigan 深失速外推、
  Snel 3D 旋转失速延迟修正、Shen/Prandtl 根尖三维损失修正与 Buhl-Glauert 高推力修正;
- 优化标量目标: 转子水动力功率 Power (单位: W)，任意约束违背严格返回负值 (< 0.0)。
"""

from typing import Any, Dict, List, Optional, Tuple
import aerosandbox as asb
import neuralfoil as nf
import numpy as np

from src.case_3d.blade_geometry import (
    BASELINE_FLOW_SPEED,
    BASELINE_PITCH_DEG,
    BASELINE_RPM,
    BEM_NUM_SECTIONS,
    BLADE_LENGTH,
    BLADE_ROOT_RADIUS,
    DIM,
    HUB_RADIUS,
    NUM_BLADES,
    NUM_STATIONS,
    ROTOR_RADIUS,
    SEAWATER_DENSITY,
    SEAWATER_VISCOSITY,
    get_baseline_blade_params,
    interpolate_blade_span,
    unpack_blade_params,
)
from src.case_3d.parameterizations import BSplineBladeModel


class TidalTurbineBladeEvaluator:
    """Bahaj et al. (2007) 3D 海洋潮流能水轮机叶片综合评估器（主标量输出单位: W）。"""

    def __init__(
        self,
        flow_speed: float = BASELINE_FLOW_SPEED,
        rpm: float = BASELINE_RPM,
        fluid_density: float = SEAWATER_DENSITY,
        viscosity: float = SEAWATER_VISCOSITY,
        n_bem_stations: int = BEM_NUM_SECTIONS,
        penalty_scale: float = 1.0,
        pitch_angle_deg: float = BASELINE_PITCH_DEG,
        max_thrust_ratio: float = 1.15,
        max_evals: Optional[int] = None,
        param_model: Optional[Any] = None,
        # 兼容别名参数
        wind_speed: Optional[float] = None,
    ):
        if wind_speed is not None:
            flow_speed = float(wind_speed)
        self.param_model = BSplineBladeModel() if param_model is None else param_model
        self.flow_speed = float(flow_speed)
        self.wind_speed = self.flow_speed
        self.rpm = float(rpm)
        self.omega = float(rpm * np.pi / 30.0)
        self.fluid_density = float(fluid_density)
        self.air_density = self.fluid_density
        self.viscosity = float(viscosity)
        self.n_bem_stations = int(n_bem_stations)
        self.penalty_scale = float(penalty_scale)
        self.pitch_angle_deg = float(pitch_angle_deg)
        self.pitch_angle_rad = float(np.radians(pitch_angle_deg))
        self.max_thrust_ratio = float(max_thrust_ratio)

        self.max_evals = int(max_evals) if max_evals is not None else None
        self.eval_count = 0

        self.thickness_limits = list(getattr(self.param_model, "thickness_limits", [(0.16, 0.30), (0.11, 0.24), (0.08, 0.20)]))
        self.spar_cap_min_t = list(getattr(self.param_model, "spar_cap_min_t", [0.08, 0.06, 0.045]))
        self.min_le_radii = list(getattr(self.param_model, "min_le_radii", [0.003, 0.003, 0.0025]))

        self.baseline_x0 = self.param_model.get_x0() if self.param_model is not None else get_baseline_blade_params()
        self.dim = self.param_model.dim if self.param_model is not None else DIM

        self._baseline_power_W: Optional[float] = None
        self._baseline_thrust_N: Optional[float] = None
        self._max_allowable_thrust_N: Optional[float] = None
        self._baseline_detailed_cache: Optional[Dict[str, Any]] = None
        self._calibrate_baseline()

    def reset_counter(self) -> None:
        self.eval_count = 0

    def _calibrate_baseline(self) -> None:
        span_data = self.param_model.to_span_data(self.baseline_x0, n_stations=self.n_bem_stations)
        base_bem = self.solve_bem(span_data)
        self._baseline_power_W = float(base_bem["power_W"])
        self._baseline_thrust_N = float(base_bem["thrust_N"])
        self._max_allowable_thrust_N = self._baseline_thrust_N * self.max_thrust_ratio

    def get_baseline_detailed(self) -> Dict[str, Any]:
        if self._baseline_detailed_cache is not None:
            return self._baseline_detailed_cache.copy()
        span_data = self.param_model.to_span_data(self.baseline_x0, n_stations=self.n_bem_stations)
        det = self.solve_bem(span_data)
        _, _, geom_metrics = self.validate_geometry(self.baseline_x0)
        det["geom_metrics"] = geom_metrics
        det["x"] = self.baseline_x0.tolist()
        det["feasible"] = True
        det["is_feasible"] = True
        self._baseline_detailed_cache = det
        return det.copy()

    @property
    def max_allowable_thrust_N(self) -> float:
        if self._max_allowable_thrust_N is None:
            self._calibrate_baseline()
        return float(self._max_allowable_thrust_N)

    @property
    def max_allowable_thrust_kN(self) -> float:
        return self.max_allowable_thrust_N / 1e3

    @staticmethod
    def _dominant_penalty(violation: float, scale: float, base_step: float = 25.0) -> float:
        """平滑有界约束惩罚函数（尺度校准至 Bahaj ~500 W 功率量级）。"""
        if violation <= 0.0:
            return 0.0
        rel = float(violation) / max(float(scale), 1e-8)
        cap = 1.5 * base_step
        return float(cap * np.tanh(1.5 * rel) + 30.0 * rel)

    def validate_geometry(self, x: np.ndarray) -> Tuple[bool, float, Dict[str, Any]]:
        return self.param_model.validate_geometry(x)

    def calculate_penalties(self, geom_metrics: Dict[str, Any]) -> Tuple[bool, float, Dict[str, float]]:
        penalties: Dict[str, float] = {}
        for st_m in geom_metrics.get("station_metrics", []):
            k = st_m["station_idx"]
            idx_lim = min(k, len(self.thickness_limits) - 1)
            t_max = st_m["max_t_rel"]
            t_spar = st_m["t_spar"]
            min_lim, max_lim = self.thickness_limits[idx_lim]
            spar_min = self.spar_cap_min_t[idx_lim]

            if t_max < min_lim:
                penalties[f"st{k+1}_thin"] = self._dominant_penalty(min_lim - t_max, scale=0.03, base_step=20.0)
            elif t_max > max_lim:
                penalties[f"st{k+1}_thick"] = self._dominant_penalty(t_max - max_lim, scale=0.03, base_step=20.0)
            if t_spar < spar_min:
                penalties[f"st{k+1}_spar"] = self._dominant_penalty(spar_min - t_spar, scale=0.03, base_step=20.0)

            min_le = self.min_le_radii[idx_lim]
            le_r = st_m.get("le_radius", min_le)
            if le_r < min_le:
                penalties[f"st{k+1}_sharp_le"] = self._dominant_penalty(min_le - le_r, scale=0.005, base_step=20.0)

            aft_viol = st_m.get("aft_non_mono", 0.0)
            if aft_viol > 0.002:
                penalties[f"st{k+1}_aft_bump"] = self._dominant_penalty(aft_viol, scale=0.005, base_step=15.0)
            crest_viol = st_m.get("crest_non_mono", 0.0)
            if crest_viol > 0.002:
                penalties[f"st{k+1}_crest_dimple"] = self._dominant_penalty(crest_viol, scale=0.005, base_step=15.0)
            wave_viol = st_m.get("waviness", 0.0)
            if wave_viol > 0.001:
                penalties[f"st{k+1}_waviness"] = self._dominant_penalty(wave_viol, scale=0.002, base_step=20.0)

        if geom_metrics.get("min_chord_violation", 0.0) > 0.0:
            penalties["min_chord"] = self._dominant_penalty(geom_metrics["min_chord_violation"], scale=0.004, base_step=25.0)
        if geom_metrics.get("chord_taper_violation", 0.0) > 0.0:
            penalties["chord_taper"] = self._dominant_penalty(geom_metrics["chord_taper_violation"], scale=0.006, base_step=20.0)
        if geom_metrics.get("chord_linear_violation", 0.0) > 0.0:
            penalties["chord_linear"] = self._dominant_penalty(geom_metrics["chord_linear_violation"], scale=0.003, base_step=25.0)
        if geom_metrics.get("twist_monotonicity_violation", 0.0) > 0.0:
            penalties["twist_monotonicity"] = self._dominant_penalty(geom_metrics["twist_monotonicity_violation"], scale=0.5, base_step=20.0)
        if geom_metrics.get("chord_smooth_violation", 0.0) > 0.0:
            penalties["chord_smoothness"] = self._dominant_penalty(geom_metrics["chord_smooth_violation"], scale=0.004, base_step=20.0)
        if geom_metrics.get("twist_smooth_violation", 0.0) > 0.0:
            penalties["twist_smoothness"] = self._dominant_penalty(geom_metrics["twist_smooth_violation"], scale=0.8, base_step=20.0)

        total_penalty = float(sum(penalties.values()))
        return (len(penalties) == 0), total_penalty, penalties

    def validate_physics(self, bem_results: Dict[str, Any]) -> Tuple[bool, float, Dict[str, float]]:
        penalties: Dict[str, float] = {}
        total_penalty = 0.0
        thrust_N = float(bem_results.get("thrust_N", 0.0))
        max_T = self.max_allowable_thrust_N
        if thrust_N > max_T:
            pen_t = self._dominant_penalty(thrust_N - max_T, scale=max(max_T * 0.05, 1.0), base_step=35.0)
            penalties["thrust_overload"] = pen_t
            total_penalty += pen_t

        power_W = float(bem_results.get("power_W", 0.0))
        if power_W <= 0.0 or not np.isfinite(power_W):
            penalties["non_positive_power"] = 200.0
            total_penalty += 200.0

        return (len(penalties) == 0), total_penalty, penalties

    @staticmethod
    def viterna_extrapolate(
        alpha_deg: np.ndarray,
        cl_2d: np.ndarray,
        cd_2d: np.ndarray,
        aspect_ratio: float = 9.0,
        cl_s_pos: Optional[np.ndarray] = None,
        cd_s_pos: Optional[np.ndarray] = None,
        cl_s_neg: Optional[np.ndarray] = None,
        cd_s_neg: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        alpha_rad = np.radians(alpha_deg)
        abs_alpha = np.abs(alpha_deg)
        alpha_s = np.radians(20.0)
        cd_max = np.clip(1.11 + 0.018 * aspect_ratio, 1.30, 2.0)

        cl_s_pos_arr = np.asarray(cl_s_pos, dtype=np.float64) if cl_s_pos is not None else np.full_like(cl_2d, 1.15)
        cd_s_pos_arr = np.asarray(cd_s_pos, dtype=np.float64) if cd_s_pos is not None else np.full_like(cd_2d, 0.20)
        cl_s_neg_arr = np.asarray(cl_s_neg, dtype=np.float64) if cl_s_neg is not None else -cl_s_pos_arr
        cd_s_neg_arr = np.asarray(cd_s_neg, dtype=np.float64) if cd_s_neg is not None else cd_s_pos_arr

        cl_s = np.where(alpha_deg >= 0.0, cl_s_pos_arr, -cl_s_neg_arr)
        cd_s = np.where(alpha_deg >= 0.0, cd_s_pos_arr, cd_s_neg_arr)

        b1 = cd_max
        b2 = (cd_s - cd_max * (np.sin(alpha_s) ** 2)) / np.cos(alpha_s)
        a1 = b1 / 2.0
        a2 = (cl_s - cd_max * np.sin(alpha_s) * np.cos(alpha_s)) * np.sin(alpha_s) / (np.cos(alpha_s) ** 2 + 1e-6)

        abs_sin = np.where(np.abs(np.sin(alpha_rad)) > 1e-4, np.sin(alpha_rad), 1e-4)
        cl_extrap = a1 * np.sin(2.0 * alpha_rad) + a2 * (np.cos(alpha_rad) ** 2) / abs_sin
        cd_extrap = np.maximum(1e-4, b1 * (np.sin(alpha_rad) ** 2) + b2 * np.cos(alpha_rad))

        blend = 1.0 / (1.0 + np.exp(-(abs_alpha - 20.0) / 1.0))
        return (1.0 - blend) * cl_2d + blend * cl_extrap, (1.0 - blend) * cd_2d + blend * cd_extrap

    def solve_bem(self, span_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
        r = span_data["r"]
        dr = span_data["dr"]
        chords = span_data["chord"]
        twists_deg = span_data["twist_deg"]
        twists_rad = span_data["twist_rad"]
        thetas = span_data["kulfan_thetas"]
        N = len(r)

        swept_area = np.pi * (ROTOR_RADIUS ** 2)
        aspect_ratio = float(max(6.0, BLADE_LENGTH / max(float(np.mean(chords)), 1e-4)))
        V_inflow = np.full(N, self.flow_speed, dtype=np.float64)

        c_over_r_eff = np.minimum(chords / np.maximum(r, BLADE_ROOT_RADIUS), 0.8)
        r_frac_span = np.clip((r - BLADE_ROOT_RADIUS) / BLADE_LENGTH, 0.0, 1.0)
        tip_cutoff_3d = np.clip(1.0 - (r_frac_span ** 2), 0.0, 1.0)

        lambda_tip = self.omega * ROTOR_RADIUS / max(self.flow_speed, 1e-4)
        g_tip = float(np.clip(np.exp(-0.125 * (NUM_BLADES * lambda_tip - 21.0)) + 0.1, 0.1, 1.0))

        alpha_grid = np.linspace(-25.0, 35.0, 61)
        n_alpha = len(alpha_grid)
        idx_p20, idx_n20 = 45, 5
        n_cases = N * n_alpha

        upper_w = np.zeros((8, n_cases), dtype=np.float64)
        lower_w = np.zeros((8, n_cases), dtype=np.float64)
        le_w = np.zeros(n_cases, dtype=np.float64)
        te_t = np.zeros(n_cases, dtype=np.float64)
        res_vec = np.zeros(n_cases, dtype=np.float64)

        for k in range(N):
            th = thetas[k]
            V_rel_nom = np.sqrt((V_inflow[k] * 0.75) ** 2 + (self.omega * r[k]) ** 2)
            Re_nom = np.clip(self.fluid_density * V_rel_nom * chords[k] / self.viscosity, 2e4, 2e7)
            s, e = k * n_alpha, (k + 1) * n_alpha
            for i in range(8):
                upper_w[i, s:e] = th[i]
                lower_w[i, s:e] = th[8 + i]
            le_w[s:e] = th[16]
            te_t[s:e] = th[17]
            res_vec[s:e] = Re_nom

        out_nf = nf.get_aero_from_kulfan_parameters(
            {"upper_weights": upper_w, "lower_weights": lower_w, "leading_edge_weight": le_w, "TE_thickness": te_t},
            alpha=np.tile(alpha_grid, N),
            Re=res_vec,
            model_size="xxxlarge",
        )
        cl_tables = out_nf["CL"].reshape(N, n_alpha)
        cd_tables = out_nf["CD"].reshape(N, n_alpha)
        cl_s_pos, cd_s_pos = cl_tables[:, idx_p20], cd_tables[:, idx_p20]
        cl_s_neg, cd_s_neg = cl_tables[:, idx_n20], cd_tables[:, idx_n20]

        a = np.full(N, 0.20, dtype=np.float64)
        a_p = np.full(N, 0.01, dtype=np.float64)
        relaxation = 0.25

        CL_3d = np.zeros(N)
        CD_3d = np.zeros(N)
        V_rel = np.zeros(N)
        phi = np.zeros(N)
        alpha_deg = np.zeros(N)
        C_n = np.zeros(N)
        C_t = np.zeros(N)

        for it in range(40):
            V_a = V_inflow * (1.0 - a)
            V_t = self.omega * r * (1.0 + a_p)
            phi = np.arctan2(V_a, V_t)
            alpha_rad = phi - (twists_rad + self.pitch_angle_rad)
            alpha_deg = np.degrees(alpha_rad)
            V_rel = np.sqrt(V_a ** 2 + V_t ** 2)

            sin_phi_safe = np.maximum(np.sin(phi), 1e-4)
            f_tip = (NUM_BLADES / 2.0) * np.maximum(ROTOR_RADIUS - r, 0.0) / (r * sin_phi_safe)
            F_tip = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-g_tip * f_tip), 0.0, 1.0))
            f_root = (NUM_BLADES / 2.0) * np.maximum(r - HUB_RADIUS, 0.0) / (HUB_RADIUS * sin_phi_safe)
            F_root = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-f_root), 0.0, 1.0))
            F = np.clip(F_tip * F_root, 0.02, 1.0)

            CL_2d = np.array([np.interp(alpha_deg[k], alpha_grid, cl_tables[k]) for k in range(N)])
            CD_2d = np.array([np.interp(alpha_deg[k], alpha_grid, cd_tables[k]) for k in range(N)])
            CL_2d, CD_2d = self.viterna_extrapolate(
                alpha_deg, CL_2d, CD_2d, aspect_ratio=aspect_ratio,
                cl_s_pos=cl_s_pos, cd_s_pos=cd_s_pos, cl_s_neg=cl_s_neg, cd_s_neg=cd_s_neg,
            )

            CL_pot = 2.0 * np.pi * np.sin(alpha_rad)
            delta_CL = np.minimum(3.0 * (c_over_r_eff ** 2) * np.maximum(0.0, CL_pot - CL_2d) * tip_cutoff_3d, 0.5)
            delta_CD = np.maximum(-1.5 * (c_over_r_eff ** 2) * np.maximum(0.0, CD_2d - 0.008) * tip_cutoff_3d, -0.25)

            CL = CL_2d + delta_CL
            CD = np.maximum(1e-4, CD_2d + delta_CD)
            CL_3d, CD_3d = CL, CD

            C_n = CL * np.cos(phi) + CD * np.sin(phi)
            C_t = CL * np.sin(phi) - CD * np.cos(phi)
            solidity = (NUM_BLADES * chords) / (2.0 * np.pi * r)
            C_T_elem = solidity * ((1.0 - a) ** 2) * C_n / (sin_phi_safe ** 2)

            a_new = np.zeros(N, dtype=np.float64)
            for i in range(N):
                if C_n[i] <= 0.0:
                    a_new[i] = 0.0
                elif C_T_elem[i] < 0.96 * F[i]:
                    val = 4.0 * F[i] * (sin_phi_safe[i] ** 2) / (solidity[i] * C_n[i] + 1e-6)
                    a_new[i] = 1.0 / (val + 1.0)
                else:
                    denom = 36.0 * F[i] - 50.0
                    num = 18.0 * F[i] - 20.0 - 3.0 * np.sqrt(
                        max(0.0, C_T_elem[i] * (50.0 - 36.0 * F[i]) + 12.0 * F[i] * (3.0 * F[i] - 4.0))
                    )
                    a_new[i] = num / (denom + 1e-6)
            a_new = np.clip(a_new, 0.0, 0.75)

            denom_ap = 4.0 * F * sin_phi_safe * np.cos(phi) / (solidity * np.maximum(1e-6, C_t)) - 1.0
            a_p_new = np.clip(np.where((C_t > 0.0) & (np.abs(denom_ap) > 1e-5), 1.0 / denom_ap, 0.0), 0.0, 0.35)

            delta_iter = float(np.max(np.abs(a_new - a)))
            a = (1.0 - relaxation) * a + relaxation * a_new
            a_p = (1.0 - relaxation) * a_p + relaxation * a_p_new
            if it >= 6 and delta_iter < 1e-4:
                break

        dQ = 0.5 * self.fluid_density * (V_rel ** 2) * NUM_BLADES * chords * C_t * r * dr
        dFz = 0.5 * self.fluid_density * (V_rel ** 2) * NUM_BLADES * chords * C_n * dr

        torque_Nm = float(np.sum(dQ))
        thrust_N = float(np.sum(dFz))
        power_W = float(torque_Nm * self.omega)

        power_ref = 0.5 * self.fluid_density * (self.flow_speed ** 3) * swept_area
        thrust_ref = 0.5 * self.fluid_density * (self.flow_speed ** 2) * swept_area
        power_W_phys = min(power_W, (16.0 / 27.0) * power_ref)

        return {
            "power_W": power_W_phys,
            "power_kW": power_W_phys / 1e3,
            "torque_Nm": torque_Nm,
            "thrust_N": thrust_N,
            "thrust_kN": thrust_N / 1e3,
            "Cp": float(power_W_phys / max(power_ref, 1e-6)),
            "Ct": float(thrust_N / max(thrust_ref, 1e-6)),
            "span_r": r,
            "span_radii": r,
            "span_chord": chords,
            "span_twist_deg": twists_deg,
            "span_alpha_deg": alpha_deg,
            "blade_pitch_deg": float(self.pitch_angle_deg),
            "span_effective_pitch_deg": twists_deg + self.pitch_angle_deg,
            "span_CL_3d": CL_3d,
            "span_CD_3d": CD_3d,
            "span_axial_a": a,
            "span_tangential_ap": a_p,
        }

    def evaluate(self, x: np.ndarray) -> float:
        """主标量优化目标函数（转子功率 W）。任何不可行解严格返回负值 (< 0.0)。"""
        if self.max_evals is not None and self.eval_count >= self.max_evals:
            raise RuntimeError(
                f"[NFE Budget Violation in TidalBladeEvaluator] eval_count ({self.eval_count}) >= max_evals ({self.max_evals})."
            )
        self.eval_count += 1

        is_fatal, fatal_penalty, geom_metrics = self.validate_geometry(x)
        if is_fatal:
            return -float(max(50.0, fatal_penalty))

        is_geom_feas, geom_pen, _ = self.calculate_penalties(geom_metrics)
        span_data = self.param_model.to_span_data(x, n_stations=self.n_bem_stations)
        bem_res = self.solve_bem(span_data)
        is_phys_feas, phys_pen, _ = self.validate_physics(bem_res)

        if not (is_geom_feas and is_phys_feas):
            return -float(max(20.0, self.penalty_scale * (geom_pen + phys_pen)))
        return float(bem_res["power_W"])

    def evaluate_detailed(self, x: np.ndarray) -> Dict[str, Any]:
        is_fatal, fatal_pen, geom_metrics = self.validate_geometry(x)
        span_data = self.param_model.to_span_data(x, n_stations=self.n_bem_stations)

        if is_fatal:
            pen_val = float(max(50.0, fatal_pen))
            return {
                "feasible": False,
                "is_feasible": False,
                "is_fatal": True,
                "power_W": -pen_val,
                "power_kW": -pen_val / 1e3,
                "raw_power_W": 0.0,
                "torque_Nm": 0.0,
                "thrust_N": 0.0,
                "thrust_kN": 0.0,
                "Cp": 0.0,
                "Ct": 0.0,
                "penalties": {"fatal_geometry": pen_val},
                "total_penalty": pen_val,
                "geom_metrics": geom_metrics,
                "span_radii": [float(v) for v in span_data["r"]],
                "span_chord": [float(v) for v in span_data["chord"]],
                "span_twist_deg": [float(v) for v in span_data["twist_deg"]],
                "span_alpha_deg": [0.0] * len(span_data["r"]),
                "blade_pitch_deg": float(self.pitch_angle_deg),
                "span_effective_pitch_deg": [float(v + self.pitch_angle_deg) for v in span_data["twist_deg"]],
            }

        is_geom_feas, geom_pen, penalties = self.calculate_penalties(geom_metrics)
        bem_res = self.solve_bem(span_data)
        is_phys_feas, phys_pen, phys_penalties = self.validate_physics(bem_res)
        penalties.update(phys_penalties)

        total_pen = float(sum(penalties.values()))
        is_feas = is_geom_feas and is_phys_feas and (len(penalties) == 0)
        raw_p = float(bem_res["power_W"])
        rep_p = raw_p if is_feas else -float(max(20.0, self.penalty_scale * total_pen))

        return {
            "feasible": bool(is_feas),
            "is_feasible": bool(is_feas),
            "is_fatal": False,
            "power_W": float(rep_p),
            "power_kW": float(rep_p) / 1e3,
            "raw_power_W": raw_p,
            "torque_Nm": float(bem_res["torque_Nm"]),
            "thrust_N": float(bem_res["thrust_N"]),
            "thrust_kN": float(bem_res["thrust_kN"]),
            "Cp": float(bem_res["Cp"]),
            "Ct": float(bem_res["Ct"]),
            "penalties": penalties,
            "total_penalty": total_pen,
            "geom_metrics": geom_metrics,
            "span_radii": [float(v) for v in span_data["r"]],
            "span_chord": [float(v) for v in span_data["chord"]],
            "span_twist_deg": [float(v) for v in span_data["twist_deg"]],
            "span_alpha_deg": [float(v) for v in bem_res["span_alpha_deg"]],
            "blade_pitch_deg": float(self.pitch_angle_deg),
            "span_effective_pitch_deg": [float(v) for v in bem_res["span_effective_pitch_deg"]],
            "span_axial_a": [float(v) for v in bem_res.get("span_axial_a", [])],
            "span_tangential_ap": [float(v) for v in bem_res.get("span_tangential_ap", [])],
        }


# 向后兼容别名
WindTurbineBladeEvaluator = TidalTurbineBladeEvaluator
