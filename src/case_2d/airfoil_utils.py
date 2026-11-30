"""2D 翼型参数化与几何工具库（B737B 现代客机巡航翼型 Plan B 无裁剪统一搜索盒）：

- 目标测试基准翼型: Boeing 737 中段客机翼型 `b737b` (非对称超临界/后加载构型, t_max=12.60%, LE_weight=+0.2364, TE=0.000811);
- 目标测试工况: Re = 5.5 × 10^6, alpha = 2.0 deg (严格留出，绝不出现在 2D MALIBO 离线训练任务中);
- 离线元训练翼型集 (5 种与 b737b 迥异的翼型，严格排除 b737b 实现跨翼型+跨工况双重零泄漏):
  `naca0012`, `naca2412`, `naca4412`, `naca2415`, `naca4415`;
- 统一 18 维 Kulfan 搜索盒 [lb, ub] 完整、无裁剪地包容未裁剪 `b737b` 及全部 5 种训练翼型。
"""

from typing import Dict, Optional, Sequence, Tuple
import aerosandbox as asb
import numpy as np

BASELINE_AIRFOIL_NAME: str = "B737B"
BASELINE_REYNOLDS: float = 5.5e6
BASELINE_ALPHA_DEG: float = 2.0

META_TRAIN_AIRFOILS: Sequence[str] = (
    "naca0012",
    "naca2412",
    "naca4412",
    "naca2415",
    "naca4415",
)


def get_airfoil_theta(airfoil_name: str) -> np.ndarray:
    """获取指定翼型的精确未裁剪 18 维 Kulfan (CST) 参数向量。"""
    af = asb.Airfoil(airfoil_name)
    k_af = af.to_kulfan_airfoil(n_weights_per_side=8)
    return np.concatenate([
        np.asarray(k_af.upper_weights, dtype=np.float64),
        np.asarray(k_af.lower_weights, dtype=np.float64),
        [float(k_af.leading_edge_weight)],
        [float(k_af.TE_thickness)],
    ])


def get_b737b_theta() -> np.ndarray:
    """获取 Boeing 737 中段翼型 `b737b` 的精确未裁剪 18 维 Kulfan (CST) 参数。"""
    return get_airfoil_theta("b737b")


def get_baseline_theta() -> np.ndarray:
    """默认 2D 基准翼型 (`b737b`)。"""
    return get_b737b_theta()


def get_naca0012_theta() -> np.ndarray:
    """辅助函数: 获取 NACA 0012 标准 18 维 Kulfan 参数。"""
    return get_airfoil_theta("naca0012")


_CACHED_BOUNDS: Optional[Tuple[np.ndarray, np.ndarray]] = None


def get_kulfan_bounds(base_theta: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """返回 Plan B 统一 18 维 Kulfan 搜索盒 [lb, ub]。

    设计原则：
    1. 固定全局 [0, 1]^18 <-> [lb, ub] 坐标映射，使离线 5 翼型元训练任务与下游未见 `b737b` 测试任务在
       MALIBO 特征空间 phi(x_unit) 中物理语义 100% 对齐；
    2. 完整无裁剪地包容原始 `b737b` (含 LE_weight=+0.2364, TE_thickness=0.000811) 及全部 5 种离线训练翼型。
    """
    global _CACHED_BOUNDS
    if _CACHED_BOUNDS is not None:
        return _CACHED_BOUNDS[0].copy(), _CACHED_BOUNDS[1].copy()

    th_b737 = get_b737b_theta()
    th_all = np.vstack([th_b737] + [get_airfoil_theta(nm) for nm in META_TRAIN_AIRFOILS])

    lb = np.zeros(18, dtype=np.float64)
    ub = np.zeros(18, dtype=np.float64)

    # 1. 上表面 8 阶 Bernstein 权重 (保留工程下界 >= 0.01)
    lb[0:8] = np.minimum(
        np.maximum(0.01, th_b737[0:8] - 0.18),
        np.maximum(0.01, np.min(th_all[:, 0:8], axis=0) - 0.05),
    )
    ub[0:8] = np.maximum(
        th_b737[0:8] + 0.24,
        np.max(th_all[:, 0:8], axis=0) + 0.08,
    )

    # 2. 下表面 8 阶 Bernstein 权重
    lb[8:16] = np.minimum(
        th_b737[8:16] - 0.24,
        np.min(th_all[:, 8:16], axis=0) - 0.08,
    )
    ub[8:16] = np.maximum(
        np.minimum(0.10, th_b737[8:16] + 0.22),
        np.minimum(0.12, np.max(th_all[:, 8:16], axis=0) + 0.05),
    )

    # 3. 前缘修正权重 (完整无裁剪覆盖 NACA [-0.06..+0.11] 与 B737B [+0.2364])
    lb[16] = -0.10
    ub[16] = 0.35

    # 4. 后缘有限厚度 (完整无裁剪覆盖 B737B 0.000811 与 NACA 0.00255)
    lb[17] = 0.0005
    ub[17] = 0.0060

    _CACHED_BOUNDS = (lb, ub)
    return lb.copy(), ub.copy()


def theta_to_coordinates(theta: np.ndarray, n_points: int = 150) -> Dict[str, np.ndarray]:
    """从 18 维 Kulfan 向量生成余弦加密的上下表面与闭合坐标点集。"""
    theta = np.asarray(theta, dtype=np.float64)
    kulfan_af = asb.KulfanAirfoil(
        upper_weights=theta[0:8],
        lower_weights=theta[8:16],
        leading_edge_weight=float(theta[16]) if len(theta) > 16 else 0.0,
        TE_thickness=float(theta[17]) if len(theta) > 17 else 0.001,
    )
    beta = np.linspace(0.0, np.pi, n_points)
    x = 0.5 * (1.0 - np.cos(beta))
    coords_u = kulfan_af.upper_coordinates(x)
    coords_l = kulfan_af.lower_coordinates(x)
    yu = coords_u[:, 1]
    yl = coords_l[:, 1]
    x_closed = np.concatenate([coords_u[::-1, 0], coords_l[1:, 0]])
    y_closed = np.concatenate([yu[::-1], yl[1:]])
    return {
        "x_upper": x,
        "y_upper": yu,
        "x_lower": x,
        "y_lower": yl,
        "x_closed": x_closed,
        "y_closed": y_closed,
    }
