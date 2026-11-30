"""生成 Bahaj et al. (2007) 南安普顿大学 0.8m 三叶片潮流能水轮机 31 全余弦加密基准数据 (.npz)。

严格对齐 Bahaj, Molland, Chaplin & Batten (2007, Renewable Energy, 32(3), 407-426, Table 1):
- 转子直径 D = 0.800 m (R = 0.400 m), 叶片数 B = 3, 轮毂半径 r_hub = 0.050 m;
- 水动力升力段: r in [0.080 m (0.20R), 0.400 m (1.00R)], 净展长 L_b = 0.320 m;
- 弦长 c/R: 0.1250 (0.0500 m) 线性收缩至 0.0500 (0.0200 m);
- 扭角分布: Table 1 精确 17 站位扭角 [15.0° .. 0.0°] (经 C1 保单调 PCHIP 光滑插值至 31 全余弦节点);
- 水翼族: 精确解析 NACA 63-8xx (c_li = 0.8, NACA 63-0xx 厚度分布按 Table 1 精确相对厚度 24.0% -> 12.6% 缩放),
  拟合为 17 维闭口尾缘 (TE_thickness = 0.0) Kulfan CST 参数。
"""

from pathlib import Path
import aerosandbox as asb
import numpy as np
from scipy.interpolate import PchipInterpolator


R_ROTOR = 0.400
R_ROOT = 0.080
R_HUB = 0.050
L_BLADE = R_ROTOR - R_ROOT
N_SECTIONS = 31

# Official Table 1 (Bahaj et al., 2007, Renewable Energy 32(3):407-426)
RF_TABLE = np.linspace(0.20, 1.00, 17, dtype=np.float64)
CR_TABLE = np.array([
    0.1250, 0.1203, 0.1156, 0.1109, 0.1063, 0.1016, 0.0969, 0.0922, 0.0875,
    0.0828, 0.0781, 0.0734, 0.0688, 0.0641, 0.0594, 0.0547, 0.0500,
], dtype=np.float64)
TWIST_TABLE = np.array([
    15.0, 12.1, 9.5, 7.6, 6.1, 4.9, 3.9, 3.1, 2.4,
    1.9, 1.5, 1.2, 0.9, 0.6, 0.4, 0.2, 0.0,
], dtype=np.float64)
TC_TABLE = np.array([
    24.0, 22.5, 20.7, 19.5, 18.7, 18.1, 17.6, 17.1, 16.6,
    16.1, 15.6, 15.1, 14.6, 14.1, 13.6, 13.1, 12.6,
], dtype=np.float64) / 100.0


def build_naca638xx_thetas(tc_array: np.ndarray) -> np.ndarray:
    """基于 NACA 63-0xx 标准对称厚度分布与 c_li=0.8 解析中弧线生成精确闭口尾缘 CST 权重。"""
    af_ref = asb.Airfoil("n63215").to_kulfan_airfoil(n_weights_per_side=8)
    beta = np.linspace(0.0, np.pi, 180)
    x = 0.5 * (1.0 - np.cos(beta))
    yt_unit = 0.5 * (af_ref.upper_coordinates(x)[:, 1] - af_ref.lower_coordinates(x)[:, 1])
    yt_unit = yt_unit / float(np.max(2.0 * yt_unit))

    xs = np.clip(x, 1e-12, 1.0 - 1e-12)
    cli = 0.8
    yc = -(cli / (4.0 * np.pi)) * ((1.0 - xs) * np.log(1.0 - xs) + xs * np.log(xs))
    yc[0] = 0.0
    yc[-1] = 0.0

    thetas = np.zeros((len(tc_array), 18), dtype=np.float64)
    for idx, tc in enumerate(tc_array):
        yt = yt_unit * float(tc)
        yu = yc + yt
        yl = yc - yt
        yu[0] = yl[0] = 0.0
        yu[-1] = yl[-1] = 0.0
        coords = np.vstack([
            np.column_stack([x[::-1], yu[::-1]]),
            np.column_stack([x[1:], yl[1:]]),
        ])
        k_af = asb.Airfoil(coordinates=coords).to_kulfan_airfoil(n_weights_per_side=8)
        thetas[idx, 0:8] = k_af.upper_weights
        thetas[idx, 8:16] = k_af.lower_weights
        thetas[idx, 16] = float(k_af.leading_edge_weight)
        thetas[idx, 17] = 0.0
    return thetas


def build_and_save() -> Path:
    theta_cos = np.linspace(0.0, np.pi, N_SECTIONS, dtype=np.float64)
    radii = R_ROOT + L_BLADE * 0.5 * (1.0 - np.cos(theta_cos))
    rf = radii / R_ROTOR

    chord = PchipInterpolator(RF_TABLE, CR_TABLE * R_ROTOR)(rf)
    twist = PchipInterpolator(RF_TABLE, TWIST_TABLE)(rf)
    tc = PchipInterpolator(RF_TABLE, TC_TABLE)(rf)
    thetas = build_naca638xx_thetas(tc)

    blspn = radii - R_ROOT
    sweep = np.zeros(N_SECTIONS, dtype=np.float64)
    af_ids = np.arange(1, N_SECTIONS + 1, dtype=np.int64)

    out_path = Path(__file__).resolve().parent / "baseline_31_sections.npz"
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
    print(f"Saved Bahaj (2007) 31-section baseline to {out_path}")
    for k in (0, 15, 30):
        print(
            f"  Station idx={k:2d}: r={radii[k]:.4f}m ({rf[k]:.2f}R), "
            f"c={chord[k]:.4f}m, twist={twist[k]:.2f}deg, t/c={tc[k]*100:.1f}%"
        )
    return out_path


if __name__ == "__main__":
    build_and_save()
