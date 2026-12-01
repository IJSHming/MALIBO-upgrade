# 高保真 CFD 验证用水密 STL 几何模型清单（MALIBO-upgrade）

本目录包含论文中所有展示几何形状的 **100% 水密闭合（Watertight, Closed 2-Manifold）** STL 表面实体网格（2D Boeing 737B 翼型 5 个 + 3D Perturbed DTU 10 MW 海上参考风力机叶片 5 个，共 10 个），可直接导入 OpenFOAM (`snappyHexMesh`)、ANSYS Fluent Meshing、ADflow 或 EllipSys3D 开展高保真 RANS/URANS 验证。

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

## 2. 3D Perturbed DTU 10 MW 海上参考风力机叶片算例 STL（与 `figures/fig6_*` 严格一一对应）

- **坐标系规范**（严格对齐 Madsen et al., 2019, *Wind Energy Science*, 4, 163–192 & IEA Wind Task 37）：
  - **Z 轴**：展向半径 $r \in [22.800, 89.166]\,\text{m}$（FFA-W3 升力主体段展长 $L_b = 66.366\,\text{m}$，31 截面全余弦加密放样；转子直径 $D = 178.332\,\text{m}$，三叶片 $B = 3$，轮毂半径 $r_{\text{hub}} = 2.800\,\text{m}$）；
  - **X 轴**：局部弦向，以 35% 弦长处 $(x/c = 0.35)$ 为变桨扭转中心轴；
  - **Y 轴**：翼型厚度法向，采用闭口尖尾缘 ($t_{\text{TE}} = 0.0$)。
- **目标验证工况（Madsen et al. 2019 Table A1 单点设计工况）**：来流风速 $V_\infty = 8.0\,\text{m/s}$，转速 $\Omega = 6.69\,\text{rpm}$（叶尖速比 $\lambda = 7.81$），集体变桨角 $\theta_{\text{pitch}} = 0.0^\circ$，轴向推力上限 $T_{\max} = 649.1\,\text{kN}$，单叶片叶根挥舞弯矩上限 $M_{\max} = 12109.7\,\text{kN}\cdot\text{m}$，海平面标准空气密度 $\rho = 1.225\,\text{kg/m}^3$，动力黏度 $\mu = 1.784e-05\,\text{Pa}\cdot\text{s}$。

| 文件名 | 几何构型 | 对应随机种子 | 气动功率 (kW) | $C_p$ | 轴向推力 (kN) | 叶根弯矩 ($\text{kN}\cdot\text{m}$) | 水密校验 | 实体体积 ($\text{m}^3$) | 表面积 ($\text{m}^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blade_dtu10mw_perturbed_baseline.stl` | 基准叶片 Perturbed DTU 10 MW (Madsen 2019) | `N/A` | 2994.4 (基准) | 0.3823 | 519.3 | 10091.4 | True | 173.95 (基准) | 532.2 |
| `blade_turbo_peak.stl` | TuRBO-1（峰值） | `777` | 3389.2 (+13.18%) | 0.4327 | 635.5 | 12101.0 | True | 157.14 (-9.66%) | 516.6 |
| `blade_malibo_peak.stl` | MALIBO 原版（峰值） | `42` | 3064.1 (+2.33%) | 0.3912 | 536.1 | 10416.2 | True | 168.88 (-2.91%) | 526.9 |
| `blade_llm_meta_turbo_peak.stl` | LLM-Meta-TuRBO（峰值） | `1024` | 3411.2 (+13.92%) | 0.4355 | 642.7 | 12103.1 | True | 216.50 (+24.46%) | 595.4 |
| `blade_colt_malibo_peak.stl` | CoLT-MALIBO（峰值最优） | `3407` | 3412.7 (+13.97%) | 0.4357 | 639.4 | 12097.4 | True | 172.75 (-0.69%) | 545.2 |

### 3D 海上风力机 CFD 网格建议（对齐 Madsen et al., 2019 Sect. 4.1）
- 在海平面空气高雷诺数 $Re_c \approx 8 \times 10^6\text{--}1.3 \times 10^7$（中展 $r = 56\,\text{m}$ 处 $V_{\text{rel}} \approx 40\,\text{m/s},\, c \approx 3.7\,\text{m}$）全湍流工况下，建议采用全湍流 SST $k$-$\omega$ 或 Spalart--Allmaras RANS 求解器；
- 为满足 $y^+ \approx 1$，首层边界层网格高度严格对齐 Madsen et al. (2019) Sect. 4.1 取 $y_1 = 1.0 \times 10^{-6}\,\text{m}$，远场球域半径取 $\approx 20R$ ($\approx 1780\,\text{m}$)，采用 $120^\circ$ 单叶片旋转周期计算域（MRF / 共转非惯性系）并沿 $r < 22.8\,\text{m}$ 光滑过渡至原版 DTU 10 MW 圆形叶根法兰 ($r_{\text{hub}} = 2.80\,\text{m}$)。
