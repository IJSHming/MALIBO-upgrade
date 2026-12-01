"""3D 海上风力机叶片几何参数化与三维放样工具库（Perturbed DTU 10 MW RWT / IEA Wind Task 37 基准）：

严格对齐 Madsen, Zahle, Sørensen & Martins (2019, Wind Energy Science, 4, 163–192) 与 Bak et al. (2013):
- 转子半径 R = 89.166 m (直径 D = 178.332 m), 叶片数 B = 3 (三叶片上风向海上参考风力机);
- 轮毂中心半径 r_hub = 2.800 m (0.0314R), FFA-W3 气动升力主体段 r in [22.800 m (0.2557R), 89.166 m (1.0000R)],
  净升力展长 L_b = 66.366 m (对应叶片站位 y = r - r_hub in [20.000, 86.366] m);
- 基准空气物性 (Madsen et al. 2019 Table A1): 密度 rho = 1.225 kg/m^3, 动力黏度 mu = 1.784e-5 Pa*s;
- 基准单点优化工况 (Madsen et al. 2019 Sect. 5.1 & Table A1):
  来流风速 V_inf = 8.0 m/s, 转速 = 6.69 rpm (omega = 0.70058 rad/s, TSR = 7.808), 变桨角 pitch = 0.0 deg;
  载荷约束 (对齐 Madsen et al. 2019 Eq. 8 双载荷约束): 推力 T <= 1.25 * T_init, 叶根挥舞弯矩 M_bend <= 1.20 * M_bend_init;
- 展向采用 31 截面全余弦加密离散节点 (Full-Cosine Clustering, 根/尖双端加密), 变桨/放样参考轴 0.35c;
- 3 个核心翼型控制站位布设于升力段头/中/尾 (Root/Mid/Tip, 索引 [0, 15, 30], r = [22.800, 55.983, 89.166] m,
  对应官方 FFA-W3-360 / FFA-W3-270blend / FFA-W3-241), 经保单调三次 PCHIP 样条沿展向 C1 光滑过渡;
- 主设计空间: BSplineBladeModel (D=63: 3 * 17 维闭口尾缘 CST + 6 维弦长 B 样条增量 + 6 维扭角 B 样条增量)。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import aerosandbox as asb
import numpy as np
from scipy.interpolate import PchipInterpolator


# Perturbed DTU 10 MW RWT (Madsen et al. 2019 / IEA Wind Task 37) 官方几何与空气物性常数
ROTOR_RADIUS: float = 89.166          # 转子外半径 R (m), 直径 D = 178.332 m
HUB_FLANGE_RADIUS: float = 2.800      # 轮毂外半径 (m)
HUB_RADIUS: float = 2.800             # 轮毂半径 r_hub (m, 3.14% R)
BLADE_ROOT_RADIUS: float = 22.800     # FFA-W3 气动升力段起始半径 r_root (m, y=20.0 m, 25.57% R)
BLADE_LENGTH: float = ROTOR_RADIUS - BLADE_ROOT_RADIUS  # 66.366 m
HUB_HEIGHT: float = 119.0             # DTU 10 MW 轮毂高度 (m, 均匀入流)
NUM_BLADES: int = 3                   # 叶片数 B = 3
PITCH_AXIS_FRAC: float = 0.35         # 变桨/扭转/放样中心轴位置 (0.35c, Madsen et al. 2019 Sect. 5.2)

# 标准海平面空气物性 (15 degC, Madsen et al. 2019 Table A1)
AIR_DENSITY: float = 1.225            # kg/m^3
AIR_VISCOSITY: float = 1.784e-5       # Pa*s

# 基准测试工况 (Madsen et al. 2019 Sect. 5.1 & Table A1 单点设计工况)
BASELINE_WIND_SPEED: float = 8.0      # m/s
BASELINE_FLOW_SPEED: float = BASELINE_WIND_SPEED  # 兼容别名
BASELINE_RPM: float = 6.69            # rpm
BASELINE_OMEGA: float = BASELINE_RPM * np.pi / 30.0                         # 0.700575 rad/s
BASELINE_TSR: float = BASELINE_OMEGA * ROTOR_RADIUS / BASELINE_WIND_SPEED   # 7.8084
BASELINE_PITCH_DEG: float = 0.0       # deg (零桨距)

# 3 个核心翼型控制站位与 31 全余弦节点
NUM_STATIONS: int = 3
DIM: int = 60
BEM_NUM_SECTIONS: int = 31

_data_dir = Path(__file__).parent.parent.parent / "data" / "baseline_dtu10mw_perturbed"
_npz_path = _data_dir / "baseline_31_sections.npz"

if not _npz_path.exists():
    raise FileNotFoundError(
        f"Missing Perturbed DTU 10 MW baseline dataset: {_npz_path}. "
        "Run data/baseline_dtu10mw_perturbed/build_baseline.py first."
    )

_precomputed = np.load(_npz_path)
BEM_BLSPN: np.ndarray = _precomputed["blspn"]
BEM_SWEEP: np.ndarray = _precomputed["sweep"]
BEM_TWIST: np.ndarray = _precomputed["twist"]
BEM_CHORD: np.ndarray = _precomputed["chord"]
BEM_TC: np.ndarray = _precomputed["tc"]
BEM_AF_IDS: np.ndarray = _precomputed["af_ids"]
BEM_KULFAN_THETAS: np.ndarray = _precomputed["kulfan_thetas"]
BEM_RADII: np.ndarray = _precomputed["radii"]

_bnds = np.zeros(len(BEM_RADII) + 1, dtype=np.float64)
_bnds[0] = BEM_RADII[0]
_bnds[1:-1] = 0.5 * (BEM_RADII[:-1] + BEM_RADII[1:])
_bnds[-1] = BEM_RADII[-1]
BEM_DR: np.ndarray = np.diff(_bnds)

# 3 个核心控制站位索引: r = [22.800 (0.256R), 55.983 (0.628R), 89.166 (1.000R)] m
STATION_INDICES: np.ndarray = np.array([0, 15, 30], dtype=np.int64)
STATION_RADII: np.ndarray = BEM_RADII[STATION_INDICES]
STATION_RADIANS_FRAC: np.ndarray = STATION_RADII / ROTOR_RADIUS

BASELINE_STATION_CHORDS: np.ndarray = BEM_CHORD[STATION_INDICES]
BASELINE_STATION_TWISTS: np.ndarray = BEM_TWIST[STATION_INDICES]
BASELINE_STATION_THETAS: np.ndarray = BEM_KULFAN_THETAS[STATION_INDICES]

_x0_parts: List[float] = []
for _k in range(NUM_STATIONS):
    _x0_parts.extend(BASELINE_STATION_THETAS[_k])
    _x0_parts.append(float(BASELINE_STATION_CHORDS[_k]))
    _x0_parts.append(float(BASELINE_STATION_TWISTS[_k]))

BASELINE_X0: np.ndarray = np.array(_x0_parts, dtype=np.float64)


def make_cosine_radii(n_stations: int) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, np.pi, n_stations, dtype=np.float64)
    r = BLADE_ROOT_RADIUS + BLADE_LENGTH * 0.5 * (1.0 - np.cos(theta))
    bnds = np.zeros(n_stations + 1, dtype=np.float64)
    bnds[0] = r[0]
    bnds[1:-1] = 0.5 * (r[:-1] + r[1:])
    bnds[-1] = r[-1]
    dr = np.diff(bnds)
    return r, dr


def get_baseline_blade_params() -> np.ndarray:
    return BASELINE_X0.copy()


def unpack_blade_params(x: np.ndarray) -> List[Dict[str, Any]]:
    x = np.asarray(x, dtype=np.float64)
    if len(x) != DIM:
        raise ValueError(f"Expected blade parameters vector of dimension {DIM}, got {len(x)}")
    stations = []
    for k in range(NUM_STATIONS):
        idx = k * 20
        sec_theta = x[idx : idx + 18]
        chord = float(x[idx + 18])
        twist = float(x[idx + 19])
        stations.append({
            "station_idx": k,
            "global_idx": int(STATION_INDICES[k]),
            "r_frac": float(STATION_RADIANS_FRAC[k]),
            "radius": float(STATION_RADII[k]),
            "theta": sec_theta,
            "kulfan_dict": {
                "upper_weights": sec_theta[0:8],
                "lower_weights": sec_theta[8:16],
                "leading_edge_weight": float(sec_theta[16]),
                "TE_thickness": float(sec_theta[17]),
            },
            "chord": chord,
            "twist": twist,
        })
    return stations


def get_blade_bounds(x0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    if x0 is None:
        x0 = get_baseline_blade_params()
    lb = np.zeros(DIM, dtype=np.float64)
    ub = np.zeros(DIM, dtype=np.float64)
    chord_bounds = [
        (3.80, 8.20),   # Root (baseline 5.705 m)
        (2.40, 5.20),   # Mid  (baseline 3.723 m)
        (0.30, 1.20),   # Tip  (baseline 0.525 m)
    ]
    twist_bounds = [
        (4.0, 18.0),    # Root (baseline 12.73 deg)
        (-2.0, 11.0),   # Mid  (baseline  5.37 deg)
        (-6.0, 6.0),    # Tip  (baseline  0.00 deg)
    ]
    for k in range(NUM_STATIONS):
        idx = k * 20
        base_sec = x0[idx : idx + 18]
        for j in range(16):
            delta = max(0.35 * abs(float(base_sec[j])), 0.16)
            lb[idx + j] = float(base_sec[j]) - delta
            ub[idx + j] = float(base_sec[j]) + delta
        le_delta = max(0.35 * abs(float(base_sec[16])), 0.12)
        lb[idx + 16] = float(base_sec[16]) - le_delta
        ub[idx + 16] = float(base_sec[16]) + le_delta
        lb[idx + 17] = 0.0
        ub[idx + 17] = 0.005
        lb[idx + 18], ub[idx + 18] = chord_bounds[k]
        lb[idx + 19], ub[idx + 19] = twist_bounds[k]
    return lb, ub


def interpolate_blade_span(
    x: np.ndarray,
    n_stations: int = BEM_NUM_SECTIONS,
) -> Dict[str, np.ndarray]:
    stations = unpack_blade_params(x)
    if n_stations == BEM_NUM_SECTIONS:
        r, dr = BEM_RADII.copy(), BEM_DR.copy()
        ch_base, tw_base, th_base = BEM_CHORD.copy(), BEM_TWIST.copy(), BEM_KULFAN_THETAS.copy()
    else:
        r, dr = make_cosine_radii(n_stations)
        ch_base = PchipInterpolator(BEM_RADII, BEM_CHORD)(r)
        tw_base = PchipInterpolator(BEM_RADII, BEM_TWIST)(r)
        th_base = PchipInterpolator(BEM_RADII, BEM_KULFAN_THETAS, axis=0)(r)

    if np.allclose(x, BASELINE_X0, atol=1e-7):
        return {
            "r": r,
            "dr": dr,
            "chord": ch_base,
            "twist_deg": tw_base,
            "twist_rad": np.radians(tw_base),
            "kulfan_thetas": th_base,
        }

    r_ctrl = STATION_RADII.copy()
    delta_c = np.array([s["chord"] - BASELINE_STATION_CHORDS[k] for k, s in enumerate(stations)])
    delta_tw = np.array([s["twist"] - BASELINE_STATION_TWISTS[k] for k, s in enumerate(stations)])
    chord_span = ch_base + PchipInterpolator(r_ctrl, delta_c)(r)
    twist_span_deg = tw_base + PchipInterpolator(r_ctrl, delta_tw)(r)

    thetas_3 = np.array([s["theta"] for s in stations])
    kulfan_span = th_base + PchipInterpolator(r_ctrl, thetas_3 - BASELINE_STATION_THETAS, axis=0)(r)
    return {
        "r": r,
        "dr": dr,
        "chord": chord_span,
        "twist_deg": twist_span_deg,
        "twist_rad": np.radians(twist_span_deg),
        "kulfan_thetas": kulfan_span,
    }


def loft_blade_3d(
    x: np.ndarray,
    n_span: int = BEM_NUM_SECTIONS,
    n_chord: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(x) == 63:
        from src.case_3d.parameterizations import BSplineBladeModel
        span_data = BSplineBladeModel().to_span_data(x, n_stations=n_span)
    else:
        span_data = interpolate_blade_span(x, n_stations=n_span)

    r_span = span_data["r"]
    chords = span_data["chord"]
    twists_rad = span_data["twist_rad"]
    thetas = span_data["kulfan_thetas"]
    n_actual = len(r_span)

    X_mesh = np.zeros((n_actual, 2 * n_chord), dtype=np.float64)
    Y_mesh = np.zeros((n_actual, 2 * n_chord), dtype=np.float64)
    Z_mesh = np.zeros((n_actual, 2 * n_chord), dtype=np.float64)

    x_c = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_chord)))
    for i in range(n_actual):
        c_i, beta_i, th_i = chords[i], twists_rad[i], thetas[i]
        k_af = asb.KulfanAirfoil(
            upper_weights=th_i[0:8],
            lower_weights=th_i[8:16],
            leading_edge_weight=float(th_i[16]),
            TE_thickness=float(th_i[17]),
        )
        yu = k_af.upper_coordinates(x_c)[:, 1]
        yl = k_af.lower_coordinates(x_c)[:, 1]
        x_sec = np.concatenate([x_c[::-1], x_c])
        y_sec = np.concatenate([yu[::-1], yl])
        x_local = (x_sec - PITCH_AXIS_FRAC) * c_i
        y_local = y_sec * c_i
        cos_b, sin_b = np.cos(beta_i), np.sin(beta_i)
        X_mesh[i, :] = x_local * cos_b - y_local * sin_b
        Y_mesh[i, :] = x_local * sin_b + y_local * cos_b
        Z_mesh[i, :] = r_span[i]
    return X_mesh, Y_mesh, Z_mesh
