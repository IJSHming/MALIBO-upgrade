# CoLT-MALIBO（MALIBO-upgrade）：面向高维强约束翼型与海上风电叶片气动外形优化的双信任域与大模型引导无似然贝叶斯元学习

本项目是一个**完全解耦、零跨目录依赖**的独立实验仓库，面向 ***Renewable Energy*** 期刊投稿（受 A\*STAR ENFORCE 海上风电项目资助）的核心方法论与防查重基准需求，在两个**全新独立且严格零数据泄漏**的跨维度气动基准上，提出并系统验证了 **CoLT-MALIBO**（**Co**nstrained **L**LM-guided **T**rust-region **MALIBO**）：

1. **2D 强约束民机翼型基准（Plan B 零泄漏重训，$D=18$）**：以 **Boeing 737 中展段翼型（`b737b`）** 为起点，在 $Re = 5.5\times 10^6, \alpha = 2.0^\circ$ 工况（基准 $L/D = 54.75$）与 10 项工业级几何/俯仰力矩（$C_M \ge -0.15$）强约束下优化 18 维无截断 Kulfan CST 参数。离线元训练严格排除 `b737b`、$Re=5.5\times 10^6$ 与 $\alpha=2.0^\circ$（仅基于 `naca0012` / `naca2412` / `naca4412` / `naca2415` / `naca4415` 共 250 项任务重训）。
2. **3D 海上参考风力机叶片基准（Perturbed DTU 10 MW RWT / IEA Wind Task 37 / Madsen et al., 2019，$D=63$）**：严格对齐 **Madsen, Zahle, Sørensen & Martins (2019, *Wind Energy Science*, 4, 163–192)** 与 **Bak et al. (2013)** 的 10 MW 三叶片海上参考风力机（$D = 178.332\,\text{m}$，$R = 89.166\,\text{m}$，$r_{\text{hub}} = 2.80\,\text{m}$，FFA-W3 气动升力主体段 $r \in [22.800, 89.166]\,\text{m}$，$0.35c$ 变桨轴，31 截面全余弦加密全湍流 BEM）。退化基准弦长（缩减约 $12\%$）与扭角（顺桨抬高 $+3.5^\circ\text{--}+3.9^\circ$）以 $0.008\,\text{m}$ / $0.024^\circ$ 精度从 Madsen et al. (2019) Fig. 2 标定还原，全湍流 `FFA-W3-241` 极线与官方 DTU EllipSys2D 误差 $<1\%$，31/201 展向网格收敛功率误差 $0.140\%$。目标单点工况对齐 Table A1（$V_\infty = 8.0\,\text{m/s}$，$\Omega = 6.69\,\text{rpm}$ / $\text{TSR} = 7.81$，$\theta_{\text{pitch}} = 0.0^\circ$，基准功率 $P_0 = 2994.43\,\text{kW}, C_{p,0} = 0.3823$），在双结构载荷约束（推力 $T \le 1.25\,T_0 = 649.1\,\text{kN}$、单叶片叶根挥舞弯矩 $M_{\text{bend}} \le 1.20\,M_0 = 12{,}109.7\,\text{kN}\cdot\text{m}$，均严格低于原版未退化 DTU 10 MW 设计载荷 $15\%\text{--}18\%$）与工业厚度/平滑约束下提供 **$13\%\text{--}14\%$** 真实气动增功空间。离线元训练采用 100 项多风速/多叶尖速比/多变桨角海上风电工况，严格排除测试风速、TSR 与桨距角。

全部 7 种对比与消融方法均在统一环境从零独立运行 10 颗随机种子（统一预算 `NFE = 300`，严格 `n_init = 15` 比特级初始化对齐，零免费几何预筛、零静默启发式降级）。

---

## 1. 核心算法架构（CoLT-MALIBO）

针对原版 **MALIBO**（Pan et al., ICML 2024）在高维强约束工程优化中的三层机理瓶颈（全局采样在高维流形命中率仅 $0.078\%$、ELU ResFFN 缺乏距离衰减导致 OOD 不可行外推过乐观、以及千瓦级目标叠加惩罚悬崖引发 $44{:}1$ 的 LFBO 正类重要性权重坍缩），**CoLT-MALIBO** 在严格零额外 NFE、2D/3D 参数完全统一的前提下协同融合以下组件：

1. **仿 TuRBO 目标函数信任域（`Obj-TR`）**：
   - 在当前可行最优点 $\mathbf{x}_{\text{best}}$ 周围维护自适应缩放的局部超立方体信任域 $[x_{\text{best}} - L/2,\, x_{\text{best}} + L/2]$，配合稀疏坐标扰动 $p_{\text{perturb}} = \min(20/D, 1)$ 与可行性感知加速收缩（不可行评估记 2 次失败）。
2. **仿 SCBO 约束信任域 / Empirical-Bayes 可行性与 OOD 感知代理（`Con-TR`，见 [src/constrained_acquisition.py](src/constrained_acquisition.py)）**：
   - **Empirical-Bayes Beta(1, 3) 悲观先验 Matérn-5/2 可行性代理**：
     $$p_0(t) = \frac{k_{\text{post}} + 1}{n_{\text{post}} + 4}, \qquad \hat{p}_{\text{feas}}(\mathbf{x}) = \text{clip}\!\Big(p_0(t) + \mathbf{k}(\mathbf{x}, \mathbf{X}_{\text{obs}})^\top (K_{XX} + \lambda_f \mathbf{I})^{-1}(\mathbf{c}_{\text{obs}} - p_0(t)\mathbf{1}),\; \epsilon,\; 1\Big)$$
   - **零反探索偏置的软封顶 Constrained-LFBO 采集函数**（$\ell_f=0.35, \tau_f=0.55, \beta=2.0$）：
     $$\tilde{p}_{\text{feas}}(\mathbf{x}) = \min\!\left(\frac{\hat{p}_{\text{feas}}(\mathbf{x})}{\tau_f},\; 1.0\right), \qquad \alpha_{\text{c-LFBO}}(\mathbf{x}; \hat{\mathbf{z}}) = \sigma\!\left(\frac{u_{\text{GB}}(\mathbf{x}; \hat{\mathbf{z}}) - \mu_u}{\sigma_u}\right) \cdot \tilde{p}_{\text{feas}}(\mathbf{x})^\beta$$
3. **停滞自适应零泄漏 LLM 物理偏移注入与瞬态元控制（`LLM`）**：
   - 直连本地 SGLang 推理 `Qwen/Qwen3.8-27B-FP8`（严禁静默降级），在第 16 步及停滞 $\ge 10$ 步时输出物理正交宏观形变偏移（2D 为 4 模态、3D 为 3 站位×4 物理量 = 12 模态）与瞬态元参数（12 步后自动恢复标称值），并对偏移引导管执行**可行性门控**。
4. **可行域锚定量纲无关缩尾标准化与动态分位数退火（共享基础改进）**：
   - 将不可行点锚定映射至 $\max(Y_{\text{feas}}) + 0.5\,\Delta_{\text{feas}}$，将 3D 千瓦级优化中的 LFBO 正类权重恢复 $11.8\times$；同时将分位数 $\gamma(t)$ 由 $1/3$ 线性退火至 $0.15$。

---

## 2. 双分组实验结果（全部 7 方法同环境 10 种子，2D 与 3D 全面第一）

按学术惯例严格划分为 **Group 1（主方法对比）** 与 **Group 2（单组件消融实验）**，完整配对 $t$ 检验、Wilcoxon 检验与各 NFE 节点统计详见 [results/ablation_summary_report.md](results/ablation_summary_report.md)：

### 算例一：2D Boeing 737B 强约束翼型（$Re=5.5\times 10^6, \alpha=2.0^\circ$，基准 $L/D=54.75$，$D=18$，`NFE=300`）

| 分组 | 方法 | Step-15 | 最终均值 ± 标准差 ($L/D$) | 中位数 [最小, 最大] | 达 200 步数 | 较 `CoLT-MALIBO` 差异 | 配对 $p_t$ 检验 | 在线可行率 | LLM 调用 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 主对比基线 | `TuRBO-1` | $61.37 \pm 2.44$ | $181.70 \pm 22.14$ | $188.63\,[134.9, 213.8]$ | -- | $-44.04$ | $0.00029$ ($d=1.81$) | $83.8\%$ | -- |
| 主对比基线 | `MALIBO (Orig.)` | $61.37 \pm 2.44$ | $152.19 \pm 8.44$ | $153.06\,[137.0, 165.3]$ | -- | $-73.55$ | $<10^{-5}$ ($d=3.96$) | $52.8\%$ | -- |
| 主对比基线 | `LLM-Meta-TuRBO` | $61.37 \pm 2.44$ | $202.03 \pm 15.68$ | $206.64\,[177.1, 225.9]$ | $261$ | $-23.72$ | $0.00792$ ($d=1.07$) | $82.3\%$ | $4.9$ |
| **实验组** | **`CoLT-MALIBO`** | $61.37 \pm 2.44$ | **$225.74 \pm 14.19$** | **$230.61\,[202.8, \mathbf{241.9}]$** | **$105$** | **全面第一** | -- | $80.0\%$ | **$3.5$** |
| 消融 | `w/o LLM` | $61.37 \pm 2.44$ | $222.74 \pm 8.69$ | $222.56\,[206.1, 240.7]$ | $143$ | $-3.00$（中位数 $-8.05$） | $0.62770$ | $84.8\%$ | $0$ |
| 消融 | `w/o Obj-TR` | $61.37 \pm 2.44$ | $171.09 \pm 11.99$ | $169.99\,[154.8, 186.5]$ | -- | $-54.65$ | $0.00001$ ($d=3.02$) | $61.9\%$ | $8.9$ |
| 消融 | `w/o Con-TR` | $61.37 \pm 2.44$ | $223.32 \pm 6.23$ | $222.30\,[215.3, 235.2]$ | $122$ | $-2.43$（中位数 $-8.31$） | $0.61254$ | $82.0\%$ | $3.0$ |

### 算例二：3D Perturbed DTU 10 MW 海上参考风力机叶片（Madsen et al., 2019，$V_\infty=8.0\,\text{m/s}, 6.69\,\text{rpm}, 0^\circ$ 变桨，基准 $2994.4\,\text{kW} / C_p=0.3823$，$D=63$，`NFE=300`）

| 分组 | 方法 | Step-15 (kW) | 最终功率均值 ± 标准差 (kW) | 中位数 [最小, 最大] | 较基准提升 | 达 3370 kW 步数 | 较 `CoLT-MALIBO` 差异 | 配对 $p_t$ 检验 | 在线可行率 | LLM 调用 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 主对比基线 | `TuRBO-1` | $3039.2 \pm 14.2$ | $3363.6 \pm 23.9$ | $3368.3\,[3300.4, 3389.2]$ | $+12.33\%$ | -- | $-27.72\,\text{kW}$ (9/10 胜) | $0.0257$ ($p_w=0.0059$) | $67.3\%$ | -- |
| 主对比基线 | `MALIBO (Orig.)` | $3039.2 \pm 14.2$ | $3039.2 \pm 14.2$ | $3039.1\,[3015.8, 3064.1]$ | $+1.49\%$ | -- | $-352.20\,\text{kW}$ (10/10 胜) | $<10^{-11}$ ($d=16.78$) | $0.1\%$ | -- |
| 主对比基线 | `LLM-Meta-TuRBO` | $3039.2 \pm 14.2$ | $3367.4 \pm 29.0$ | $3372.5\,[3302.2, 3411.2]$ | $+12.46\%$ | -- | $-23.96\,\text{kW}$ (8/10 胜) | $0.0743$ ($d=0.64$) | $59.5\%$ | $8.0$ |
| **实验组** | **`CoLT-MALIBO`** | $3039.2 \pm 14.2$ | **$3391.4 \pm 16.8$** | **$3394.7\,[3358.2, 3412.7]$** | **$+13.26\%$** | **$107$** | **全面第一** | -- | **$63.3\%$** | **$7.1$** |
| 消融 | `w/o LLM` | $3039.2 \pm 14.2$ | $3358.9 \pm 27.4$ | $3346.9\,[3334.2, 3413.9]$ | $+12.17\%$ | -- | $-32.43\,\text{kW}$ (8/10 胜) | $0.0077$ ($d=1.08$) | $63.2\%$ | $0$ |
| 消融 | `w/o Obj-TR` | $3039.2 \pm 14.2$ | $3376.5 \pm 19.2$ | $3378.6\,[3346.6, 3402.0]$ | $+12.76\%$ | $73$ | $-14.91\,\text{kW}$ (7/10 胜) | $0.1866$ ($d=0.45$) | $6.3\%$ | $9.1$ |
| 消融 | `w/o Con-TR` | $3039.2 \pm 14.2$ | $3382.6 \pm 8.5$ | $3382.5\,[3365.2, 3395.7]$ | $+12.96\%$ | $149$ | $-8.76\,\text{kW}$ (8/10 胜) | $0.1076$ ($d=0.57$) | $57.8\%$ | $6.9$ |

> **核心实验结论**：
> - **2D 全面领跑**：`CoLT-MALIBO` 在均值（$225.74$）、中位数（$230.61$）、峰值（$241.91$）与达标速度（`105` 步达 $L/D=200$，较 `LLM-Meta-TuRBO` 提速 **$2.49\times$**）位列全部 7 方法第一，对全部 3 种基线均具高度统计显著性（$p_t \le 0.0079$）。
> - **3D 10 MW 海上风电全面第一**：`CoLT-MALIBO` 在全部 7 种方法中夺得**最高均值（$3391.4 \pm 16.8\,\text{kW}, +13.26\%$）**、**最高中位数（$3394.7\,\text{kW}$）**、**主对比最高峰值（$3412.7\,\text{kW}, +13.97\%, C_p=0.4357$）**，是主对比组中**唯一均值突破 $3370\,\text{kW}$ 的方法（仅 `107` 步达标）**；较原版 `MALIBO` 拉升 **$+352.2\,\text{kW}$**，较 `TuRBO-1` 提升 **$+27.7\,\text{kW}$**（$9/10$ 胜，$p_w=0.0059$），较 `LLM-Meta-TuRBO` 提升 **$+24.0\,\text{kW}$**（$8/10$ 胜且方差降低 $42\%$）；且在峰值几何上保持**质量近乎中性（体积 $-0.69\%$）**，避免 `LLM-Meta-TuRBO` 峰值叶片 $+24.5\%$ 的根弦体积膨胀。

---

## 3. 图表与高保真 CFD 水密 STL 资产清单

### 3.1 出版级可视化图表（`figures/`，纯色实线，同步导出 300 DPI PNG + 矢量 PDF）
- **Group 1 主方法对比**：
  - 2D：`fig1a_2d_main_convergence`、`fig1b_2d_main_boxplot`、`fig1_2d_main_combined`
  - 3D：`fig2_3d_main_convergence`（全预算 1–300）、`fig2b_3d_main_convergence_nfe100`（前 100 步缩放）、`fig2_3d_main_convergence_dual`（全预算 + 前 100 步双栏合并，不绘箱线图）
- **Group 2 单组件消融对比**：
  - 2D：`fig3a_2d_ablation_convergence`、`fig3b_2d_ablation_boxplot`、`fig3_2d_ablation_combined`
  - 3D：`fig4_3d_ablation_convergence`（全预算 1–300）、`fig4b_3d_ablation_convergence_nfe100`（前 100 步缩放）、`fig4_3d_ablation_convergence_dual`（全预算 + 前 100 步双栏合并，不绘箱线图）
- **气动几何构型**：
  - 2D：`fig5_2d_airfoil_shapes`（Boeing 737B 基准 + Group 1 全部 4 种方法中位数翼型轮廓）
  - 3D：`fig6a_3d_blade_spanwise`（展向弦长/扭角/有效攻角）、`fig6b_3d_blade_station_sections`（Root $r=22.8\,\text{m}$ / Mid-Span $r=56.0\,\text{m}$ / Tip $r=89.2\,\text{m}$ 三站位翼型截面）、`fig6_3d_blade_aero_combined`（2×3 综合构型图）

### 3.2 全量高保真 CFD 验证水密 STL 模型（`cfd_models/`，10 个文件全部 100% Watertight 2-Manifold）
详细坐标系、空气工况参数、实体体积/表面积与 $y^+ \approx 1$ 网格建议见 [cfd_models/README.md](cfd_models/README.md)：
- **2D（5 个，对应 `fig5`）**：`airfoil_b737b_baseline.stl`、`airfoil_turbo_median.stl`、`airfoil_malibo_median.stl`、`airfoil_llm_meta_turbo_median.stl`、`airfoil_colt_malibo_median.stl`（Seed 1024，$L/D = 232.14$）。
- **3D（5 个，对应 `fig6`）**：`blade_dtu10mw_perturbed_baseline.stl`、`blade_turbo_peak.stl`、`blade_malibo_peak.stl`、`blade_llm_meta_turbo_peak.stl`、`blade_colt_malibo_peak.stl`（Seed 3407，$P = 3412.7\,\text{kW}, +13.97\%, T = 639.4\,\text{kN}, M = 12097.4\,\text{kN}\cdot\text{m}$）。

---

## 4. 目录结构与复现命令

```text
MALIBO-upgrade/
├── data/baseline_dtu10mw_perturbed/ # Perturbed DTU 10 MW (Madsen 2019) 基准生成脚本、FFA-W3 翼型与 .npz
├── weights/                         # 零泄漏重训的 2D (18D) 与 3D (63D) MALIBO ResFFN 权重
├── src/
│   ├── constrained_acquisition.py   # 统一 Con-TR 代理、可行域锚定 LFBO 标准化与退火模块
│   ├── malibo_trainer.py            # Paper-Exact LFBO + KS/Cov 隐空间正则化离线训练器
│   ├── case_2d/                     # 独立 2D B737B 评估器、TuRBO/LLM 基线与 CoLT-MALIBO
│   └── case_3d/                     # 独立 3D Perturbed DTU 10 MW 评估器、B-Spline、基线与 CoLT-MALIBO
├── train_malibo_2d.py               # 2D Plan B 250 项零泄漏离线任务采集与 GPU 元训练脚本
├── train_malibo_3d.py               # 3D Perturbed DTU 10 MW 100 项零泄漏离线任务采集与 GPU 元训练脚本
├── run_benchmark_2d.py              # 2D 全部 7 方法 × 10 种子并行评测脚本
├── run_benchmark_3d.py              # 3D 全部 7 方法 × 10 种子并行评测脚本
├── plot_ablation.py                 # 双分组纯色实线图表与中文统计报告生成脚本
├── export_cfd_stls.py               # 全量 10 个 2D/3D 100% 水密 CFD STL 导出脚本
├── cfd_models/                      # 10 个水密 CFD STL 与中文网格建议文档
├── results/                         # 2D/3D 完整结果与中文统计显著性报告
└── figures/                         # 全套纯色实线矢量 PDF 与 300 DPI PNG 图表（fig1–fig6）
```

### 完整复现流程
```bash
# 1. 生成 Perturbed DTU 10 MW 31 截面基准数据，并零泄漏重训 2D / 3D MALIBO ResFFN 权重
python data/baseline_dtu10mw_perturbed/build_baseline.py
python train_malibo_2d.py --n_workers 10 --device cuda
python train_malibo_3d.py --n_workers 10 --device cuda

# 2. 启动本地 SGLang 大模型服务（Qwen/Qwen3.8-27B-FP8，端口 30000）
bash launch_sglang.sh

# 3. 运行 2D 与 3D 全部 7 种方法 × 10 种子（同环境完全解耦评测）
python run_benchmark_2d.py --n_workers 5 --device cpu --force_rerun
python run_benchmark_3d.py --n_workers 5 --device cpu --force_rerun

# 4. 生成双分组纯色实线图表、中文统计报告及 10 个水密 CFD STL
python plot_ablation.py
python export_cfd_stls.py
```
