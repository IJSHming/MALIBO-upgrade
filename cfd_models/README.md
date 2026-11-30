# 高保真 CFD 验证用水密 STL 几何模型清单（MALIBO-upgrade）

本目录包含论文中所有展示几何形状的 **100% 水密闭合（Watertight, Closed 2-Manifold）** STL 表面实体网格（2D Boeing 737B 翼型 5 个 + 3D Bahaj 2007 潮流能水轮机叶片 5 个，共 10 个），可直接导入 OpenFOAM (`snappyHexMesh`)、ANSYS Fluent Meshing 或 STAR-CCM+ 开展高保真 RANS/URANS 验证。

---

## 1. 2D 强约束翼型算例 STL（与 `figures/fig5_2d_airfoil_shapes` 严格一一对应）

- **坐标系与拉伸规范**：$X \in [0.0, 1.0]\,\text{m}$（单位弦长 $c = 1.0\,\text{m}$），$Y$ 为弯度与厚度法向（保留精确 Kulfan CST 后缘有限厚度 $t_{\text{TE}}$），$Z \in [0.0, 0.1]\,\text{m}$（展向拉伸 $b = 0.1c$ 适配 2D/对称面 RANS 网格）；上下表面各 200 余弦加密节点，端盖采用精确逐条带内部三角化。
- **基准工况**：不可压亚声速流，$Re = 5.5e+06$，$\alpha = 2.0^\circ$（海平面标准空气下 $U_\infty \approx 80.3\,\text{m/s}$）。

| 文件名 | 几何构型 | 对应随机种子 | NeuralFoil $L/D$ | $C_L$ | $C_D$ | $C_M$ | 最大厚度 $t_{\max}/c$ | 后缘厚度 $t_{\text{TE}}/c$ | 水密校验 | 体积 ($\text{m}^3$) | 表面积 ($\text{m}^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `airfoil_b737b_baseline.stl` | 基准翼型 Boeing 737B | `N/A` | 54.75 | 0.3109 | 0.00568 | -0.0102 | 12.60% | 0.081% | True | 0.008216 | 0.3689 |
| `airfoil_turbo_median.stl` | TuRBO-1（中位数） | `8888` | 188.80 | 0.7614 | 0.00403 | -0.1149 | 13.22% | 0.441% | True | 0.009051 | 0.3860 |
| `airfoil_malibo_median.stl` | MALIBO 原版（中位数） | `3407` | 153.26 | 0.6428 | 0.00419 | -0.0815 | 14.07% | 0.374% | True | 0.009553 | 0.3963 |
| `airfoil_llm_meta_turbo_median.stl` | LLM-Meta-TuRBO（中位数） | `9999` | 206.79 | 0.8094 | 0.00391 | -0.1346 | 14.56% | 0.570% | True | 0.010201 | 0.4099 |
| `airfoil_colt_malibo_median.stl` | CoLT-MALIBO（中位数最优） | `1024` | 232.14 | 0.8985 | 0.00387 | -0.1490 | 12.60% | 0.589% | True | 0.008558 | 0.3766 |

### 2D CFD 网格建议
- 建议采用 SST $k$-$\omega$（推荐耦合 $\gamma$-$Re_\theta$ 转捩模型以对齐 NeuralFoil/XFoil 自然转捩物理）；
- 为满足 $y^+ \le 1$（$Re = 5.5 \times 10^6,\, c = 1.0\,\text{m}$），首层边界层网格厚度建议取 $y_1 \approx 4.3 \times 10^{-6}\,\text{m}$（增长率 1.15–1.20，35–45 层），远场半径 $\ge 20c$，两侧 $z = 0$ 与 $z = 0.1\,\text{m}$ 设为 `symmetry` / `empty`。

---

## 2. 3D Bahaj (2007) 潮流能水轮机叶片算例 STL（与 `figures/fig6_*` 严格一一对应）

- **坐标系规范**（严格对齐 Bahaj et al., 2007, *Renewable Energy*, 32(3), 407–426, Table 1）：
  - **Z 轴**：展向半径 $r \in [0.0800, 0.4000]\,\text{m}$（净水动力升力段展长 $L_b = 0.3200\,\text{m}$，31 截面全余弦加密放样；转子直径 $D = 0.800\,\text{m}$，三叶片 $B = 3$，轮毂半径 $r_{\text{hub}} = 0.0500\,\text{m}$）；
  - **X 轴**：局部弦向，以 30% 弦长处 $(x/c = 0.30)$ 为变桨扭转中心轴；
  - **Y 轴**：水翼厚度法向，采用闭口尖尾缘 ($t_{\text{TE}} = 0.0$)。
- **目标验证工况（抗空化顺桨工况）**：来流海水流速 $V_\infty = 1.73\,\text{m/s}$，转速 $\Omega = 206.50\,\text{rpm}$（叶尖速比 $\lambda = 5.0$），叶根桨距角 $\theta_{\text{hub}} = 25.0^\circ$（叶尖桨距角 $\theta_{\text{tip}} = 10.0^\circ$），轴向推力上限 $T_{\max} = 424.84\,\text{N}$（基准推力 $1.15\times$），海水密度 $\rho = 1025.0\,\text{kg/m}^3$，动力黏度 $\mu = 1.08e-03\,\text{Pa}\cdot\text{s}$。

| 文件名 | 几何构型 | 对应随机种子 | 水动力功率 (W) | $C_p$ | 轴向推力 (N) | 水密校验 | 实体体积 ($\text{cm}^3$) | 表面积 ($\text{cm}^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blade_bahaj_baseline.stl` | 基准叶片 Bahaj (2007) NACA 63-8xx | `N/A` | 459.46 (基准) | 0.3445 | 369.42 | True | 48.72 (基准) | 236.72 |
| `blade_turbo_peak.stl` | TuRBO-1（峰值） | `5555` | 519.87 (+13.15%) | 0.3898 | 424.74 | True | 52.29 (+7.33%) | 251.57 |
| `blade_malibo_peak.stl` | MALIBO 原版（峰值） | `2024` | 477.67 (+3.96%) | 0.3581 | 387.04 | True | 50.38 (+3.41%) | 240.44 |
| `blade_llm_meta_turbo_peak.stl` | LLM-Meta-TuRBO（峰值） | `42` | 521.53 (+13.51%) | 0.3910 | 423.89 | True | 46.45 (-4.66%) | 238.89 |
| `blade_colt_malibo_peak.stl` | CoLT-MALIBO（峰值最优） | `42` | 519.86 (+13.15%) | 0.3898 | 424.72 | True | 52.80 (+8.38%) | 255.34 |

### 3D 潮流能水轮机 CFD 网格建议
- 在海水 $Re_c \approx 1.7 \times 10^5\text{--}2.5 \times 10^5$（中展 $r = 0.24\,\text{m}$ 处 $V_{\text{rel}} \approx 5.5\,\text{m/s},\, c \approx 0.035\,\text{m}$）条件下，为使 SST $k$-$\omega$（建议耦合 $\gamma$-$Re_\theta$ 转捩模型）满足 $y^+ \le 1$，首层棱柱层厚度建议取 $y_1 \approx 3.8 \times 10^{-6}\,\text{m}$ ($3.8\,\mu\text{m}$)，增长率 1.15–1.20，25–35 层；
- 建议采用 $120^\circ$ 单叶片旋转周期计算域（MRF / Sliding Mesh），将叶片绕 $Z$ 轴在 $0.30c$ 处叠加 $\theta_{\text{tip}} = 10.0^\circ$（即叶根 $25.0^\circ$）安装桨距角后装配于 $r_{\text{hub}} = 0.050\,\text{m}$ 轮毂圆柱面。
