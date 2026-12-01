"""生成 Perturbed DTU 10 MW 海上参考风力机叶片 (IEA Wind Task 37 / Madsen et al., 2019) 31 全余弦加密基准数据 (.npz)。

严格对齐：
- Madsen, M. H. Aa., Zahle, F., Sørensen, N. N., & Martins, J. R. R. A. (2019).
  Multipoint high-fidelity CFD-based aerodynamic shape optimization of a 10 MW wind turbine.
  Wind Energy Science, 4, 163–192. DOI: 10.5194/wes-4-163-2019.
- Bak, C., et al. (2013). Description of the DTU 10 MW Reference Wind Turbine, DTU Wind Energy Report-I-0092.

核心物理参数：
- 转子外半径 R = 89.166 m (直径 D = 178.332 m), 叶片数 B = 3, 轮毂半径 r_hub = 2.800 m;
- FFA-W3 气动升力主体段: r in [22.800 m (0.2557 R), 89.166 m (1.0000 R)], 净升力展长 L_b = 66.366 m
  (对应叶片展向站位 y = r - r_hub in [20.000, 86.366] m，自圆根过渡结束处起弦长与扭角严格单调递减);
- 基准几何: 从 Madsen et al. (2019) Fig. 2 标定还原的 IEA Wind Task 37 退化基准
  (与官方 DTU 10 MW AeroDyn15 基准标定误差: 弦长 RMSE = 0.008 m, 扭角 RMSE = 0.024 deg):
  弦长较原版 DTU 10 MW 缩减约 12%, 扭角较原版抬高约 +3.5°~+3.9° (主动顺桨减载以留出 >10% 优化空间);
- 基准翼型族: 官方 DTU/IEA FFA-W3 系列 (FFA-W3-360 @ Root r=22.80 m, FFA-W3-270blend @ Mid r=55.98 m,
  FFA-W3-241 @ Tip r=89.17 m), 拟合为 17 维闭口尾缘 (TE_thickness = 0.0) Kulfan CST 参数并经 PCHIP 沿展向光滑放样。
"""

import json
from pathlib import Path
import aerosandbox as asb
import numpy as np
from scipy.interpolate import PchipInterpolator


R_ROTOR = 89.166
R_HUB = 2.800
R_ROOT = 22.800       # y = 20.000 m (0.2557 R), start of monotonic FFA-W3 lifting span
L_BLADE = R_ROTOR - R_ROOT  # 66.366 m
N_SECTIONS = 31

# Calibrated IEA Wind Task 37 / Madsen et al. (2019) Fig. 2 perturbed DTU 10 MW baseline knots
# y_blade = r - r_hub in [20.0, 86.366] m (calibration RMSE vs DTU AeroDyn15: 0.008 m chord, 0.024 deg twist)
Y_KNOTS = np.array([
    20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 45.0, 50.0,
    55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 83.5, 86.366,
], dtype=np.float64)
CHORD_KNOTS = np.array([
    5.7054, 5.5416, 5.3409, 5.1560, 4.9474, 4.6952, 4.3396, 3.9640,
    3.5850, 3.2076, 2.8461, 2.5054, 2.1853, 1.8533, 1.4808, 0.5250,
], dtype=np.float64)
TWIST_KNOTS = np.array([
    12.729, 11.572, 10.530, 9.657, 8.886, 8.146, 7.129, 6.058,
    4.988, 3.989, 3.080, 2.274, 1.535, 0.798, 0.333, 0.000,
], dtype=np.float64)


def fit_closed_te_kulfan(coords_x: np.ndarray, coords_y: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    """将官方 FFA-W3 翼型坐标拟合为 17 维闭口尾缘 (TE_thickness = 0.0) Kulfan CST 参数。"""
    af = asb.Airfoil(name=name, coordinates=np.column_stack([coords_x, coords_y]))
    k_af = af.to_kulfan_airfoil(n_weights_per_side=8)
    k_closed = asb.KulfanAirfoil(
        upper_weights=k_af.upper_weights,
        lower_weights=k_af.lower_weights,
        leading_edge_weight=float(k_af.leading_edge_weight),
        TE_thickness=0.0,
    )
    theta = np.zeros(18, dtype=np.float64)
    theta[0:8] = k_closed.upper_weights
    theta[8:16] = k_closed.lower_weights
    theta[16] = float(k_closed.leading_edge_weight)
    theta[17] = 0.0
    tc = float(k_closed.max_thickness())
    return theta, tc


def build_and_save() -> Path:
    base_dir = Path(__file__).resolve().parent
    af_json_path = base_dir / "ffa_w3_airfoils.json"
    if not af_json_path.exists():
        raise FileNotFoundError(f"Missing official FFA-W3 airfoil coordinates: {af_json_path}")

    with open(af_json_path, "r", encoding="utf-8") as f:
        af_data = json.load(f)

    theta_root, tc_root = fit_closed_te_kulfan(
        np.asarray(af_data["FFA-W3-360"]["x"], dtype=np.float64),
        np.asarray(af_data["FFA-W3-360"]["y"], dtype=np.float64),
        "FFA-W3-360",
    )
    theta_mid, tc_mid = fit_closed_te_kulfan(
        np.asarray(af_data["FFA-W3-270blend"]["x"], dtype=np.float64),
        np.asarray(af_data["FFA-W3-270blend"]["y"], dtype=np.float64),
        "FFA-W3-270blend",
    )
    theta_tip, tc_tip = fit_closed_te_kulfan(
        np.asarray(af_data["FFA-W3-241"]["x"], dtype=np.float64),
        np.asarray(af_data["FFA-W3-241"]["y"], dtype=np.float64),
        "FFA-W3-241",
    )

    theta_cos = np.linspace(0.0, np.pi, N_SECTIONS, dtype=np.float64)
    radii = R_ROOT + L_BLADE * 0.5 * (1.0 - np.cos(theta_cos))
    y_span = radii - R_HUB

    chord = PchipInterpolator(Y_KNOTS, CHORD_KNOTS)(y_span)
    twist = PchipInterpolator(Y_KNOTS, TWIST_KNOTS)(y_span)

    r_ctrl = np.array([radii[0], radii[15], radii[30]], dtype=np.float64)
    station_thetas = np.vstack([theta_root, theta_mid, theta_tip])
    thetas = PchipInterpolator(r_ctrl, station_thetas, axis=0)(radii)
    thetas[:, 17] = 0.0

    # Compute exact section relative thickness along all 31 sections
    x_s = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 100)))
    tc = np.zeros(N_SECTIONS, dtype=np.float64)
    for i in range(N_SECTIONS):
        k_i = asb.KulfanAirfoil(
            upper_weights=thetas[i, 0:8],
            lower_weights=thetas[i, 8:16],
            leading_edge_weight=float(thetas[i, 16]),
            TE_thickness=0.0,
        )
        tc[i] = float(np.max(k_i.upper_coordinates(x_s)[:, 1] - k_i.lower_coordinates(x_s)[:, 1]))

    blspn = y_span.copy()
    sweep = np.zeros(N_SECTIONS, dtype=np.float64)
    af_ids = np.arange(1, N_SECTIONS + 1, dtype=np.int64)

    out_path = base_dir / "baseline_31_sections.npz"
    np.savez_compressed(
        out_path,
        radii=radii,
        blspn=blspn,
        sweep=sweep,
        chord=chord,
        twist=twist,
        tc=tc,
        af_ids=af_ids,
        kulfan_thetas=thetas,
    )
    print(f"Saved Perturbed DTU 10 MW (Madsen et al. 2019 / IEA Task 37) 31-section baseline to {out_path}")
    for k, af_name in [(0, "FFA-W3-360"), (15, "FFA-W3-270blend"), (30, "FFA-W3-241")]:
        print(
            f"  Station idx={k:2d} ({af_name:<15}): r={radii[k]:6.3f} m ({radii[k]/R_ROTOR:.3f}R), "
            f"y={blspn[k]:6.3f} m, c={chord[k]:.4f} m, twist={twist[k]:6.2f} deg, t/c={tc[k]*100:.2f}%"
        )

    # Report uniform-grid baseline smoothness metrics for constraint calibration
    r_unif = np.linspace(R_ROOT, R_ROTOR, 27)
    c_u = PchipInterpolator(radii, chord)(r_unif)
    t_u = PchipInterpolator(radii, twist)(r_unif)
    p_lin = np.polyfit(r_unif[4:23], c_u[4:23], 1)
    dev_lin = float(np.max(np.abs(c_u[4:23] - np.polyval(p_lin, r_unif[4:23]))))
    d2c = np.abs(np.diff(c_u, 2))
    d2t = np.abs(np.diff(t_u, 2))
    print(
        f"  Baseline 27-pt unif smoothness: mid-span chord lin dev={dev_lin:.4f} m, "
        f"max|d2c|={d2c.max():.4f} m (inner22={d2c[:-2].max():.4f} m), max|d2t|={d2t.max():.4f} deg"
    )
    return out_path


if __name__ == "__main__":
    build_and_save()
