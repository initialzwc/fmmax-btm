# fmmax-btm

基于 **`fmmax`（JAX RCWA）** 与 **向量化光束追迹（Beam Tracing Method, BTM）** 的 AR 衍射波导仿真框架。

专为 **Apple Silicon（如 MacBook Pro M5 Max 36GB 统一内存）** 及通用 CPU/GPU 环境设计，**完全不依赖 NVIDIA CUDA**。

## 为什么选择 `fmmax` + `BTM`？

1. **`fmmax` 直接调用官方库，零 CUDA 绑定**：
   * 本项目直接通过 `pip install fmmax` 调用 [`facebookresearch/fmmax`](https://github.com/facebookresearch/fmmax)（或 [`invrs-io/fmmax`](https://github.com/invrs-io/fmmax)），无需手动复制源码。
   * 在 macOS 上推荐设置 `JAX_PLATFORMS=cpu`，让 JAX 底层直接调用 Apple Accelerate (LAPACK) 进行复数矩阵特征值分解，稳定且高速。
2. **光束追迹（BTM）消除蒙特卡洛噪点**：
   * 不再追踪数百万条零面积离散光线，而是追踪带有二维多边形截面的连续光束管（`BeamPolygon`）。
   * 通过 `shapely` 进行精确的二维多边形光栅边界裁剪与 Eyebox 像素交集面积积分，实现**零统计方差（无噪点）**、支持相干叠加与确定性级次分裂。

## 项目结构

```text
fmmax-btm/
├── pyproject.toml
├── requirements.txt
├── src/
│   └── fmmax_btm/
│       ├── __init__.py
│       ├── rcwa_lut.py     # 基于 fmmax 的 1D/2D 光栅 RCWA 复数 Jones LUT 求解器
│       └── btm_tracer.py   # 向量化多边形光束追迹（BTM）核心引擎
└── examples/
    └── run_waveguide_btm.py  # 平板波导（耦入 + 扩瞳/耦出）端到端仿真示例
```

## 快速开始（macOS Apple Silicon / Linux）

### 1. 创建环境并安装依赖

```bash
conda create -n fmmax-btm python=3.12 -y
conda activate fmmax-btm

pip install -r requirements.txt
pip install -e .
```

> 如果希望直接从 GitHub 最新源码安装 `fmmax`：
> `pip install git+https://github.com/facebookresearch/fmmax.git`

### 2. 运行波导 BTM 仿真示例

在 macOS 上建议显式指定 JAX 使用 CPU 后端（调用 Accelerate 加速）：

```bash
JAX_PLATFORMS=cpu python examples/run_waveguide_btm.py
```

运行后将输出：
- `fmmax` 计算得到的光栅衍射效率（TE/TM）
- BTM 追迹出的子光束数量与 Eyebox 总耦出效率
- 生成 Eyebox 照度分布图 `eyebox_irradiance.png`
