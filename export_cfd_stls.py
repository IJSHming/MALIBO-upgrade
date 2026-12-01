"""MALIBO-upgrade 高保真水密 CFD STL 表面网格导出脚本（100% 仓库解耦，覆盖论文展示的全部构型）。

在 `cfd_models/` 目录生成供真实 RANS/URANS CFD 验证使用的 100% 水密 (Watertight, Closed 2-Manifold) STL 模型（共 10 个文件）：
1. 2D 强约束翼型算例 (Boeing 737B, c=1.0 m, z in [0, 0.1] m, 保留精确后缘有限厚度 TE_thickness; 与 fig5 完全一致):
   - `airfoil_b737b_baseline.stl`
   - `airfoil_turbo_median.stl`
   - `airfoil_malibo_median.stl`
   - `airfoil_llm_meta_turbo_median.stl`
   - `airfoil_colt_malibo_median.stl`
2. 3D 海上风力机叶片算例 (Perturbed DTU 10 MW RWT / Madsen et al. 2019, r in [22.800, 89.166] m, 0.35c 变桨轴, 闭口尾缘 t_TE=0; 与 fig6 完全一致):
   - `blade_dtu10mw_perturbed_baseline.stl`
   - `blade_turbo_peak.stl`
   - `blade_malibo_peak.stl`
   - `blade_llm_meta_turbo_peak.stl`
   - `blade_colt_malibo_peak.stl`

端盖剖分严格采用逐条带 (strip) 内部三角化算法，保证无论翼型弯度多强均 100% 无自交且法向一致朝外。
"""

import json
import os
from typing import Any, Dict, List

import aerosandbox as asb
import numpy as np
import trimesh

from src.case_2d.airfoil_utils import get_b737b_theta
from src.case_2d.evaluator import AerodynamicEvaluator
from src.case_3d.blade_geometry import (
    AIR_DENSITY,
    AIR_VISCOSITY,
    BASELINE_PITCH_DEG,
    BASELINE_RPM,
    BASELINE_WIND_SPEED,
    BEM_NUM_SECTIONS,
    BLADE_ROOT_RADIUS,
    HUB_RADIUS,
    PITCH_AXIS_FRAC,
    ROTOR_RADIUS,
)
from src.case_3d.parameterizations import BSplineBladeModel


def _triangulate_airfoil_cap(n_chord: int, is_blunt_te: bool, u_idx_fn, l_idx_fn, offset: int, flip: bool) -> List[List[int]]:
    """逐条带 (strip) 精确三角化单个翼型截面端盖，绝对不出现凹多边形自交。"""
    tris: List[List[int]] = []
    tris.append([offset + u_idx_fn(0), offset + l_idx_fn(1), offset + u_idx_fn(1)])
    last_strip_end = n_chord - 1 if is_blunt_te else n_chord - 2
    for i in range(1, last_strip_end):
        u0, u1 = offset + u_idx_fn(i), offset + u_idx_fn(i + 1)
        l0, l1 = offset + l_idx_fn(i), offset + l_idx_fn(i + 1)
        tris.append([l0, l1, u1])
        tris.append([l0, u1, u0])
    if not is_blunt_te:
        tris.append([offset + l_idx_fn(n_chord - 2), offset + u_idx_fn(n_chord - 1), offset + u_idx_fn(n_chord - 2)])
    if flip:
        return [[a, c, b] for a, b, c in tris]
    return tris


def build_2d_airfoil_stl(
    theta: np.ndarray,
    chord: float = 1.0,
    span: float = 0.1,
    n_chord: int = 200,
) -> trimesh.Trimesh:
    """将 18 维 2D Kulfan CST 翼型沿 Z 轴拉伸为 100% 水密 2-Manifold STL 网格。"""
    theta = np.asarray(theta, dtype=np.float64)
    k_af = asb.KulfanAirfoil(
        upper_weights=theta[0:8],
        lower_weights=theta[8:16],
        leading_edge_weight=float(theta[16]),
        TE_thickness=float(theta[17]) if len(theta) > 17 else 0.0,
    )

    beta = np.linspace(0.0, np.pi, n_chord)
    x_c = 0.5 * (1.0 - np.cos(beta))
    yu = k_af.upper_coordinates(x_c)[:, 1]
    yl = k_af.lower_coordinates(x_c)[:, 1]
    yu[0] = 0.0
    yl[0] = 0.0
    is_blunt_te = float(yu[-1] - yl[-1]) > 1e-7

    xp = x_c * chord
    yup = yu * chord
    ylp = yl * chord

    if is_blunt_te:
        n_sec = 2 * n_chord - 1
        sec_xy = np.zeros((n_sec, 2), dtype=np.float64)
        sec_xy[0] = [xp[0], 0.0]
        sec_xy[1:n_chord] = np.column_stack([xp[1:], yup[1:]])
        sec_xy[n_chord:] = np.column_stack([xp[1:], ylp[1:]])

        def u_idx(i: int) -> int:
            return 0 if i == 0 else i

        def l_idx(i: int) -> int:
            return 0 if i == 0 else (n_chord - 1 + i)

        ccw_loop = [0] + [l_idx(i) for i in range(1, n_chord)] + [u_idx(i) for i in range(n_chord - 1, 0, -1)]
    else:
        n_sec = 2 * n_chord - 2
        sec_xy = np.zeros((n_sec, 2), dtype=np.float64)
        sec_xy[0] = [xp[0], 0.0]
        sec_xy[1:n_chord] = np.column_stack([xp[1:], yup[1:]])
        sec_xy[n_chord:] = np.column_stack([xp[1:-1], ylp[1:-1]])

        def u_idx(i: int) -> int:
            return 0 if i == 0 else i

        def l_idx(i: int) -> int:
            if i == 0:
                return 0
            if i == n_chord - 1:
                return n_chord - 1
            return n_chord - 1 + i

        ccw_loop = [0] + [l_idx(i) for i in range(1, n_chord - 1)] + [n_chord - 1] + [u_idx(i) for i in range(n_chord - 2, 0, -1)]

    v_bot = np.column_stack([sec_xy, np.zeros(n_sec)])
    v_top = np.column_stack([sec_xy, np.full(n_sec, span)])
    vertices = np.vstack([v_bot, v_top])
    off = n_sec

    faces: List[List[int]] = []
    m = len(ccw_loop)
    for k in range(m):
        a = ccw_loop[k]
        b = ccw_loop[(k + 1) % m]
        faces.append([a, b, off + b])
        faces.append([a, off + b, off + a])

    faces.extend(_triangulate_airfoil_cap(n_chord, is_blunt_te, u_idx, l_idx, offset=off, flip=False))
    faces.extend(_triangulate_airfoil_cap(n_chord, is_blunt_te, u_idx, l_idx, offset=0, flip=True))

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    assert mesh.is_watertight and mesh.is_volume, "2D 翼型 STL 未通过水密实体检验!"
    return mesh


def build_3d_blade_stl(
    x_vec: np.ndarray,
    model_bs: BSplineBladeModel,
    n_chord: int = 80,
) -> trimesh.Trimesh:
    """将 63 维 B-Spline Perturbed DTU 10 MW 海上风力机叶片放样为 100% 水密 2-Manifold 3D STL 实体网格。

    坐标系规范（对齐 Madsen et al., 2019）：
    - Z 轴: 展向半径 r in [22.800, 89.166] m (31 全余弦加密截面)
    - X 轴: 局部弦向坐标 (0.35c 变桨旋转轴)
    - Y 轴: 局部厚度法向坐标
    - 闭口尖尾缘 (TE_thickness = 0.0)，根/尖端盖采用严格内部逐条带三角化。
    """
    span_data = model_bs.to_span_data(x_vec, n_stations=BEM_NUM_SECTIONS)
    r_span = span_data["r"]
    chords = span_data["chord"]
    twists_rad = span_data["twist_rad"]
    thetas = span_data["kulfan_thetas"]
    n_st = len(r_span)

    beta_c = np.linspace(0.0, np.pi, n_chord)
    x_c = 0.5 * (1.0 - np.cos(beta_c))
    n_sec = 2 * n_chord - 2

    def u_idx(i: int) -> int:
        return 0 if i == 0 else i

    def l_idx(i: int) -> int:
        if i == 0:
            return 0
        if i == n_chord - 1:
            return n_chord - 1
        return n_chord - 1 + i

    ccw_loop = [0] + [l_idx(i) for i in range(1, n_chord - 1)] + [n_chord - 1] + [u_idx(i) for i in range(n_chord - 2, 0, -1)]

    all_verts = []
    for i in range(n_st):
        c_i = float(chords[i])
        beta_i = float(twists_rad[i])
        th_i = thetas[i]
        k_af = asb.KulfanAirfoil(
            upper_weights=th_i[0:8],
            lower_weights=th_i[8:16],
            leading_edge_weight=float(th_i[16]),
            TE_thickness=0.0,
        )
        yu = k_af.upper_coordinates(x_c)[:, 1]
        yl = k_af.lower_coordinates(x_c)[:, 1]
        yu[0], yl[0] = 0.0, 0.0
        te_y = 0.5 * (yu[-1] + yl[-1])
        yu[-1], yl[-1] = te_y, te_y

        sec_x = np.empty(n_sec, dtype=np.float64)
        sec_y = np.empty(n_sec, dtype=np.float64)
        sec_x[0], sec_y[0] = x_c[0], 0.0
        sec_x[1:n_chord], sec_y[1:n_chord] = x_c[1:], yu[1:]
        sec_x[n_chord:], sec_y[n_chord:] = x_c[1:-1], yl[1:-1]

        x_loc = (sec_x - PITCH_AXIS_FRAC) * c_i
        y_loc = sec_y * c_i
        cos_b, sin_b = np.cos(beta_i), np.sin(beta_i)
        xr = x_loc * cos_b - y_loc * sin_b
        yr = x_loc * sin_b + y_loc * cos_b
        zr = np.full(n_sec, float(r_span[i]), dtype=np.float64)
        all_verts.append(np.column_stack([xr, yr, zr]))

    vertices = np.vstack(all_verts)
    faces: List[List[int]] = []

    m = len(ccw_loop)
    for i in range(n_st - 1):
        off0 = i * n_sec
        off1 = (i + 1) * n_sec
        for k in range(m):
            a = ccw_loop[k]
            b = ccw_loop[(k + 1) % m]
            faces.append([off0 + a, off0 + b, off1 + b])
            faces.append([off0 + a, off1 + b, off1 + a])

    faces.extend(_triangulate_airfoil_cap(n_chord, False, u_idx, l_idx, offset=0, flip=True))
    faces.extend(_triangulate_airfoil_cap(n_chord, False, u_idx, l_idx, offset=(n_st - 1) * n_sec, flip=False))

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    assert mesh.is_watertight and mesh.is_volume, "3D 叶片 STL 未通过水密实体检验!"
    return mesh


def main():
    out_dir = "cfd_models"
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".stl"):
            os.remove(os.path.join(out_dir, f))

    with open("results/ablation_2d_results.json", "r", encoding="utf-8") as f:
        d2 = json.load(f)
    with open("results/ablation_3d_results.json", "r", encoding="utf-8") as f:
        d3 = json.load(f)

    # ---------------- 1. 导出 2D 翼型水密 STL（Baseline + Group 1 全部 4 种方法） ----------------
    cond2 = d2["condition"]
    ev2 = AerodynamicEvaluator(reynolds=float(cond2["reynolds"]), alpha=float(cond2["alpha"]))
    x0_2d = get_b737b_theta()
    det0_2d = ev2.evaluate_detailed(x0_2d)

    items_2d = [
        (
            "airfoil_b737b_baseline.stl",
            "基准翼型 Boeing 737B",
            "N/A",
            x0_2d,
            {
                "ld": float(det0_2d["ld"]),
                "cl": float(det0_2d["cl"]),
                "cd": float(det0_2d["cd"]),
                "cm": float(det0_2d["cm"]),
                "t_max": float(det0_2d["t_max"]),
                "te_thickness": float(x0_2d[17]),
            },
        ),
    ]

    method_2d_map = [
        ("Vanilla-TuRBO",  "airfoil_turbo_median.stl",          "TuRBO-1（中位数）"),
        ("MALIBO",         "airfoil_malibo_median.stl",         "MALIBO 原版（中位数）"),
        ("LLM-Meta-TuRBO", "airfoil_llm_meta_turbo_median.stl", "LLM-Meta-TuRBO（中位数）"),
        ("CoLT-MALIBO",    "airfoil_colt_malibo_median.stl",    "CoLT-MALIBO（中位数最优）"),
    ]
    for m_key, fname, desc in method_2d_map:
        runs = d2["results"][m_key]
        scores = np.array([r["best_score"] for r in runs], dtype=np.float64)
        med_row = runs[int(np.argsort(scores)[len(scores) // 2])]
        items_2d.append((
            fname,
            desc,
            str(med_row["seed"]),
            np.array(med_row["best_x"], dtype=np.float64),
            {
                "ld": float(med_row["best_score"]),
                "cl": float(med_row["detailed"]["cl"]),
                "cd": float(med_row["detailed"]["cd"]),
                "cm": float(med_row["detailed"]["cm"]),
                "t_max": float(med_row["detailed"]["t_max"]),
                "te_thickness": float(med_row["best_x"][17]),
            },
        ))

    rows_2d_md = []
    for fname, desc, seed_s, theta, info in items_2d:
        mesh = build_2d_airfoil_stl(theta, chord=1.0, span=0.1, n_chord=200)
        path = os.path.join(out_dir, fname)
        mesh.export(path)
        print(
            f"[2D {desc}] Seed={seed_s} | L/D={info['ld']:.2f} | "
            f"Watertight={mesh.is_watertight} | Vol={mesh.volume:.6f} m^3 | Area={mesh.area:.4f} m^2 -> {path}"
        )
        rows_2d_md.append(
            f"| `{fname}` | {desc} | `{seed_s}` | {info['ld']:.2f} | {info['cl']:.4f} | "
            f"{info['cd']:.5f} | {info['cm']:.4f} | {info['t_max']*100:.2f}% | {info['te_thickness']*100:.3f}% | "
            f"{mesh.is_watertight} | {mesh.volume:.6f} | {mesh.area:.4f} |"
        )

    # ---------------- 2. 导出 3D Perturbed DTU 10 MW 叶片水密 STL（Baseline + Group 1 全部 4 种方法） ----------------
    meta3 = d3["metadata"]
    base_p = float(meta3["baseline_power_kW"])
    wind_v = float(meta3.get("wind_speed", BASELINE_WIND_SPEED))
    rpm_v = float(meta3.get("rpm", BASELINE_RPM))
    pitch_v = float(meta3.get("pitch_angle_deg", BASELINE_PITCH_DEG))
    tsr = float(meta3.get("tsr", 7.81))

    model_bs = BSplineBladeModel()
    x0_3d = model_bs.get_x0()
    base_thrust = float(meta3["baseline_thrust_kN"])
    base_moment = float(meta3["baseline_moment_kNm"])
    max_thrust_lim = float(meta3["max_allowable_thrust_kN"])
    max_moment_lim = float(meta3["max_allowable_moment_kNm"])

    items_3d = [
        (
            "blade_dtu10mw_perturbed_baseline.stl",
            "基准叶片 Perturbed DTU 10 MW (Madsen 2019)",
            "N/A",
            x0_3d,
            base_p,
            base_thrust,
            base_moment,
            float(meta3["baseline_Cp"]),
        ),
    ]
    method_3d_map = [
        ("TuRBO",          "blade_turbo_peak.stl",          "TuRBO-1（峰值）"),
        ("MALIBO",         "blade_malibo_peak.stl",         "MALIBO 原版（峰值）"),
        ("LLM-Meta-TuRBO", "blade_llm_meta_turbo_peak.stl", "LLM-Meta-TuRBO（峰值）"),
        ("CoLT-MALIBO",    "blade_colt_malibo_peak.stl",    "CoLT-MALIBO（峰值最优）"),
    ]
    for m_key, fname, desc in method_3d_map:
        runs = d3["results"][m_key]
        peak_row = max(runs, key=lambda r: r["best_score"])
        items_3d.append((
            fname,
            desc,
            str(peak_row["seed"]),
            np.array(peak_row["best_x"], dtype=np.float64),
            float(peak_row["best_score"]),
            float(peak_row["detailed"]["thrust_kN"]),
            float(peak_row["detailed"]["moment_kNm"]),
            float(peak_row["detailed"]["Cp"]),
        ))

    rows_3d_md = []
    base_vol = None
    for fname, desc, seed_s, x_vec, pwr, thrust, mom, cp in items_3d:
        mesh = build_3d_blade_stl(x_vec, model_bs=model_bs, n_chord=80)
        path = os.path.join(out_dir, fname)
        mesh.export(path)
        if base_vol is None:
            base_vol = float(mesh.volume)
            dv_str = "基准"
        else:
            dv_pct = (mesh.volume - base_vol) / base_vol * 100.0
            dv_str = f"{dv_pct:+.2f}%"
        gain_str = "基准" if seed_s == "N/A" else f"{(pwr - base_p) / base_p * 100.0:+.2f}%"
        print(
            f"[3D {desc}] Seed={seed_s} | P={pwr:.1f} kW ({gain_str}) | T={thrust:.1f} kN | M={mom:.1f} kNm | "
            f"Watertight={mesh.is_watertight} | Vol={mesh.volume:.2f} m^3 ({dv_str}) | Area={mesh.area:.1f} m^2 -> {path}"
        )
        rows_3d_md.append(
            f"| `{fname}` | {desc} | `{seed_s}` | {pwr:.1f} ({gain_str}) | {cp:.4f} | {thrust:.1f} | {mom:.1f} | "
            f"{mesh.is_watertight} | {mesh.volume:.2f} ({dv_str}) | {mesh.area:.1f} |"
        )

    md_lines = [
        "# 高保真 CFD 验证用水密 STL 几何模型清单（MALIBO-upgrade）",
        "",
        "本目录包含论文中所有展示几何形状的 **100% 水密闭合（Watertight, Closed 2-Manifold）** STL 表面实体网格（2D Boeing 737B 翼型 5 个 + 3D Perturbed DTU 10 MW 海上参考风力机叶片 5 个，共 10 个），可直接导入 OpenFOAM (`snappyHexMesh`)、ANSYS Fluent Meshing、ADflow 或 EllipSys3D 开展高保真 RANS/URANS 验证。",
        "",
        "---",
        "",
        "## 1. 2D 强约束翼型算例 STL（与 `figures/fig5_2d_airfoil_shapes` 严格一一对应）",
        "",
        "- **坐标系与拉伸规范**：$X \\in [0.0, 1.0]\\,\\text{m}$（单位弦长 $c = 1.0\\,\\text{m}$），$Y$ 为弯度与厚度法向（保留精确 Kulfan CST 后缘有限厚度 $t_{\\text{TE}}$），$Z \\in [0.0, 0.1]\\,\\text{m}$（展向拉伸 $b = 0.1c$ 适配 2D/对称面 RANS 网格）；上下表面各 200 余弦加密节点，端盖采用精确逐条带内部三角化。",
        f"- **基准工况**：不可压亚声速流，$Re = {float(cond2['reynolds']):.1e}$，$\\alpha = {float(cond2['alpha']):.1f}^\\circ$（海平面标准空气下 $U_\\infty \\approx 80.3\\,\\text{{m/s}}$）。",
        "",
        "| 文件名 | 几何构型 | 对应随机种子 | NeuralFoil $L/D$ | $C_L$ | $C_D$ | $C_M$ | 最大厚度 $t_{\\max}/c$ | 后缘厚度 $t_{\\text{TE}}/c$ | 水密校验 | 体积 ($\\text{m}^3$) | 表面积 ($\\text{m}^2$) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows_2d_md,
        "",
        "### 2D CFD 网格建议",
        "- 建议采用 SST $k$-$\\omega$（推荐耦合 $\\gamma$-$Re_\\theta$ 转捩模型以对齐 NeuralFoil/XFoil 自然转捩物理）；",
        "- 为满足 $y^+ \\le 1$（$Re = 5.5 \\times 10^6,\\, c = 1.0\\,\\text{m}$），首层边界层网格厚度建议取 $y_1 \\approx 4.3 \\times 10^{-6}\\,\\text{m}$（增长率 1.15–1.20，35–45 层），远场半径 $\\ge 20c$，两侧 $z = 0$ 与 $z = 0.1\\,\\text{m}$ 设为 `symmetry` / `empty`。",
        "",
        "---",
        "",
        "## 2. 3D Perturbed DTU 10 MW 海上参考风力机叶片算例 STL（与 `figures/fig6_*` 严格一一对应）",
        "",
        "- **坐标系规范**（严格对齐 Madsen et al., 2019, *Wind Energy Science*, 4, 163–192 & IEA Wind Task 37）：",
        f"  - **Z 轴**：展向半径 $r \\in [{BLADE_ROOT_RADIUS:.3f}, {ROTOR_RADIUS:.3f}]\\,\\text{{m}}$（FFA-W3 升力主体段展长 $L_b = {ROTOR_RADIUS - BLADE_ROOT_RADIUS:.3f}\\,\\text{{m}}$，31 截面全余弦加密放样；转子直径 $D = {2*ROTOR_RADIUS:.3f}\\,\\text{{m}}$，三叶片 $B = 3$，轮毂半径 $r_{{\\text{{hub}}}} = {HUB_RADIUS:.3f}\\,\\text{{m}}$）；",
        f"  - **X 轴**：局部弦向，以 {int(PITCH_AXIS_FRAC*100)}% 弦长处 $(x/c = {PITCH_AXIS_FRAC:.2f})$ 为变桨扭转中心轴；",
        "  - **Y 轴**：翼型厚度法向，采用闭口尖尾缘 ($t_{\\text{TE}} = 0.0$)。",
        f"- **目标验证工况（Madsen et al. 2019 Table A1 单点设计工况）**：来流风速 $V_\\infty = {wind_v:.1f}\\,\\text{{m/s}}$，转速 $\\Omega = {rpm_v:.2f}\\,\\text{{rpm}}$（叶尖速比 $\\lambda = {tsr:.2f}$），集体变桨角 $\\theta_{{\\text{{pitch}}}} = {pitch_v:.1f}^\\circ$，轴向推力上限 $T_{{\\max}} = {max_thrust_lim:.1f}\\,\\text{{kN}}$，单叶片叶根挥舞弯矩上限 $M_{{\\max}} = {max_moment_lim:.1f}\\,\\text{{kN}}\\cdot\\text{{m}}$，海平面标准空气密度 $\\rho = {AIR_DENSITY:.3f}\\,\\text{{kg/m}}^3$，动力黏度 $\\mu = {AIR_VISCOSITY:.3e}\\,\\text{{Pa}}\\cdot\\text{{s}}$。",
        "",
        "| 文件名 | 几何构型 | 对应随机种子 | 气动功率 (kW) | $C_p$ | 轴向推力 (kN) | 叶根弯矩 ($\\text{kN}\\cdot\\text{m}$) | 水密校验 | 实体体积 ($\\text{m}^3$) | 表面积 ($\\text{m}^2$) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows_3d_md,
        "",
        "### 3D 海上风力机 CFD 网格建议（对齐 Madsen et al., 2019 Sect. 4.1）",
        "- 在海平面空气高雷诺数 $Re_c \\approx 8 \\times 10^6\\text{--}1.3 \\times 10^7$（中展 $r = 56\\,\\text{m}$ 处 $V_{\\text{rel}} \\approx 40\\,\\text{m/s},\\, c \\approx 3.7\\,\\text{m}$）全湍流工况下，建议采用全湍流 SST $k$-$\\omega$ 或 Spalart--Allmaras RANS 求解器；",
        "- 为满足 $y^+ \\approx 1$，首层边界层网格高度严格对齐 Madsen et al. (2019) Sect. 4.1 取 $y_1 = 1.0 \\times 10^{-6}\\,\\text{m}$，远场球域半径取 $\\approx 20R$ ($\\approx 1780\\,\\text{m}$)，采用 $120^\\circ$ 单叶片旋转周期计算域（MRF / 共转非惯性系）并沿 $r < 22.8\\,\\text{m}$ 光滑过渡至原版 DTU 10 MW 圆形叶根法兰 ($r_{\\text{hub}} = 2.80\\,\\text{m}$)。",
    ]

    readme_path = os.path.join(out_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"已生成中文 CFD 模型说明文档: {readme_path}")


if __name__ == "__main__":
    main()
