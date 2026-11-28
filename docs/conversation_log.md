# `fmmax-btm` 对话记录与研发日志 (Conversation & Engineering Log)

> **更新规则**：每次跨日对话或重要仿真/架构里程碑完成后，按日期（`YYYY-MM-DD`）增量追加当天的对话摘要、设计决策、物理结论、关键数值与代码/图表索引，并同步 `git push` 至 `origin/main`。

---

## 2026-11-27

### 1. 交互式 3D 波导 Ray Tracing 与通用 YAML 几何综合架构
- **用户需求**：
  - 绘制可拖动交互的 3D 波导光线追迹示意图（包含 waveguide substrate、IC、EPE、OC 与光线轨迹），并支持从项目内任意 YAML 配置直接生成交互图（`export_interactive_html`）。
  - 固定 Eyebox 尺寸与位置，从 Eyebox 所有人眼瞳孔位置按完整 FoV 发射视锥，由所有瞳孔锥在波导基底表面的投影并集反推 OC 形状（**删除**丢弃眼盒边缘部分 FoV 以缩小 OC 的简化规则）。
  - 所有三个光栅区（IC / EPE / OC）均布置在波导同一侧（`face: top`），入射光与出射光同侧（`+z`）。
  - 根据 k-space 方向确定 IC fanout 方向，并与 OC 反向 fanout 的交集（直线边界）确定 EPE 形状，实现三区零重叠与 100% 覆盖；同时支持拖拽/调节三区位置、Eyebox 大小与 k-space 方向。
  - 从单绿光扩展至**全彩 RGB 统一 k-space**（三色均严格落在 TIR 环带内），初始验证使用 `n_sub = 2.0`, `n_g = 1.9`。
- **工程落地**：
  - 完成 M1–M5 完整 1D SRG BTM + `fmmax` 1D RCWA 架构（`src/fmmax_btm/`），新增精确直线条带梯度剖分 `_tile_single_linear`（`src/fmmax_btm/geometry/tiling.py`）消除锯齿多边形分裂；添加 `@jax.jit` 编译加速 RCWA（约 20× 提速，`src/fmmax_btm/grating/rcwa1d.py`）；修复 `ExitBeam` 截断丢失问题并验证全套 **27/27 pytest** 通过。
  - 生成交互式 HTML 生成器 `src/fmmax_btm/viz/interactive.py` 与初始全彩草稿配置 `examples/layout_1d_3grating.yaml`。

### 2. 初始 RGB 方案 9 点 Eyebox (Ø3.5 mm) 仿真与光栅形貌诊断
- **用户需求**：在加入相位追踪与 MTF 前，评估当前设计在 Eyebox 9 点瞳孔（Ø3.5 mm）上的 RGB 功率、9 瞳孔 Power over FoV 曲线，以及 IC/EPE/OC 光栅轮廓和梯度分布位置。
- **核心结果**（`examples/layout_1d_3grating.yaml`, `n_sub=2.0, t=0.5 mm, Λ=365 nm @ ±45°`, 3×3 FoV 均值）：
  - **Blue (460 nm)**：均值 `0.0315%`，Eyebox `min/max = 0.001`（右半眼盒几乎熄灭，因 90° 偏转 TE 偶极零点 + 较深 EPE/OC `40→140 nm` 导致蓝光提前耗尽）。
  - **Green (532 nm)**：均值 `0.0289%`，Eyebox `min/max = 0.136`。
  - **Red (630 nm)**：均值 `0.0147%`，Eyebox `min/max = 0.389`（`+10°` 靠近掠射角 `|k|≈1.94` 明显跌落）。
- **梯度结构定位**：梯度仅应用于 **EPE**（沿 `-45°` 深度线性递增）与 **OC**（沿 `+45°` 深度线性递增）；**IC** 为均匀倾斜光栅（Slanted SRG）。

### 3. 开源 1D SRG 全彩波导基准调研与 `fmmax-btm` 复现验证
- **用户需求**：调研高 FoV 与高 Eyebox 均匀度的开源 1D SRG 设计，用本仿真器验证并对比论文结果，同时确认当前运行环境。
- **运行环境澄清**：仿真运行在**远程云端 Linux 虚拟机**（Ubuntu 24.04，2 vCPU Intel Xeon @ 2.30 GHz，7.8 GiB RAM，CPU-only JAX），非用户本地电脑。
- **选定开源基准**：UCF CREOL（Shin-Tson Wu 课题组）2025 年两篇 *Optics Express* 开源论文与代码仓库：
  1. [GPU_ray_tracing_for_waveguide_based_AR_display](https://github.com/yefuzhang/GPU_ray_tracing_for_waveguide_based_AR_display)（*Opt. Express* 33(26), 54305–54319, 2025）
  2. [beam_tracing_method](https://github.com/yefuzhang/beam_tracing_method)（*Opt. Express* 33(16), 34568–34585, 2025）
- **配置落地**：`examples/layout_ucf_oe2025_rgb.yaml`（`n_sub = 1.9`, `t = 0.7 mm`, `RGB = 465/532/630 nm`, `FoV = 18° × 13.5°`, `Eyebox = (28, 0) 12×8 mm @ ER = 20 mm`, `Λ_IC = 0.388 μm @ -38°`, `76°` EPE 偏转避开 90° TE 偶极零点；Slanted IC `-40°, d=320 nm` + 浅线性梯度 EPE `14→30 nm` + OC `18→50 nm`）。
- **验证结果（3×3 FoV × 9 点 Eyebox Ø3.5 mm）**：
  - **Eyebox 均匀度全面跃升**：3×3 FoV 平均 9 点 `min/max` 达到 **Blue `0.580`**（提升 580×）、**Green `0.594`**（提升 4.4×）、**Red `0.561`**（提升 1.44×），按 UCF CIE-Y 亮度口径 `U_EB = 61.1%`。
  - **与 UCF 论文对比**：
    - 论文 1 报告的全 `12×8 mm` Eyebox 效率（GPU: `B 0.293% / G 0.340% / R 0.098%`）与单 Ø3.5 mm 瞳孔存在约 `9.98×` 面积口径差异；按全 Eyebox 换算且消除多边形截断损失后，本方案达到 `B ~0.62% / G ~0.32% / R ~0.049%`，量级与物理规律（左黄右青单板色偏）高度一致。
    - 论文 2 报道的 `18.37%` / `>80%` 为单色、100% IC、无世界侧泄漏、无物理 RCWA 约束的理论帕累托上限。
- **交互图更新**：基于 `examples/layout_ucf_oe2025_rgb.yaml` 生成交互式 3D 光线追迹 HTML，并将周期滑块步进精度细化至 `1 nm`（`src/fmmax_btm/viz/interactive.py`）。

### 4. Eyebox 中心 Ø3.5 mm 瞳孔高分辨率（`< 3 arcmin`）RGB FoV Power Map 与数值伪影排查
- **用户需求**：推送代码至 Git，并绘制 Eyebox 中心 `(28, 0) mm` Ø3.5 mm 瞳孔的高分辨率 RGB FoV 功率图（分辨率 `< 3 arcmin`）。
- **Git 推送**：commit `0c95b2d` 已推送至 `origin/main`（39 个文件，`27/27 pytest` 通过）。两篇论文 PDF 因云端 VM 无法访问本地 `Downloads` 且 Optica PDF 存在反爬验证，待用户上传至聊天窗口后补推至 `docs/references/`。
- **高分辨率求解与两次关键数值修复**：
  - 网格：`401 × 301` 覆盖 `18.0° × 13.5°` FoV → **`0.045° = 2.70 arcmin < 3 arcmin`**（每色 `120,701` 视场点，37 点等面积六边形确定性瞳孔积分，反向 `2×2` 复琼斯多弹跳追迹，并在 `(0°, 0°)` 与严格 Shapely BTM `min_flux_ratio=5e-6` 收敛吻合误差 3%–10%）。
  - **修复 1（中心 `(0°, 0°)` 方形暗洞伪影）**：空气侧 `(s, p)` 偏振基在法向入射 `k_air = 0` 处存在方位角奇异跳变，直接对复矩阵 `J_ic_t1`/`J_oc_t1` 做笛卡尔插值会导致正负相消。改用规范不变的基底相干矩阵 $C_{\mathrm{IC}} = J_{\mathrm{IC}} J_{\mathrm{IC}}^\dagger$ 与出耦探测矩阵 $D_{\mathrm{OC}} = J_{\mathrm{OC}}^\dagger J_{\mathrm{OC}}$ 后彻底消除。
  - **修复 2（蓝/绿图中的微弱 `2.25° × 2.25°` 正方形网格伪影）**：对 `9×7` RCWA LUT（步长 `2.25°`）中的近幺正反射矩阵 `J_r0` 做笛卡尔 `(Re, Im)` 线性插值时，复数弦长略短于圆弧（实测蓝光 `-9° → -6.75°` 间 $\Delta\phi_p = 10.7^\circ$，$|R_{0p}|$ 仅缩小 $\cos(5.35^\circ) \approx 0.9956$，即 `0.44%`）；但蓝光在 `-9°` 靠近临界角处经历约 25 次弹跳，误差经 $|R_0|^{50}$ 放大为 **20% 周期性方格凹陷**。改用极坐标**幅值 + 二维相位解包裹（`|J|, unwrap(angle(J))`）插值**后，方格网格伪影 **100% 消除**，仅保留真实的斜向 `±38°` 出瞳复制条纹（banding）；修正后全 FoV 均值与均匀度：**Blue `0.0682%` (`p10/p90 = 0.41`)、Green `0.0342%` (`p10/p90 = 0.50`)、Red `0.0050%` (`p10/p90 = 0.06`)**。

---

## 待办与后续计划
- [x] 将两篇 UCF *Optics Express* (2025) 论文 PDF 同步入库（已由用户提交于 commit `8308346`）。
- [ ] 推进下一阶段物理建模：相干相位追踪（Phase Tracing）与波前/MTF 计算，或双板全彩 RGB（B+G / R）高效率优化设计。
