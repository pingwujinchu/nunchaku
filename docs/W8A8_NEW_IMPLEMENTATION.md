# W8A8 全新实现文档

## 概述

本文档描述了基于 W4A4 设计模式的全新 W8A8 实现。这是一个完全重写的版本，参照 W4A4 的架构，但针对 8-bit 量化进行了优化。

## 设计原则

### 1. 基于 W4A4 的设计模式
- 使用 Launch 层封装实现
- 支持多种 Epilogue 组合
- 清晰的量化逻辑
- 模块化的内核设计

### 2. 针对 W8A8 的优化
- 使用 `m16n8k32` MMA 指令 (INT8 x INT8 -> INT32)
- 简化了不必要的功能（如 LoRA、FP4）
- 专注于高性能 INT8 GEMM

## 架构设计

### 文件结构

```
src/kernels/zgemm/
├── gemm_w8a8.cuh           - 核心内核实现
├── gemm_w8a8_launch.cuh    - 启动层封装
├── gemm_w8a8.cu            - API 实现
└── gemm_w8a8_test.cu       - 测试套件
```

### 类层次结构

```cpp
GEMMBase<GEMMConfig_W8A8>           // 基类（提供通用功能）
    ↓
GEMM_W8A8<Config>                   // 核心内核实现
    ↓
GEMM_W8A8_Launch<Config>            // 启动层
    ↓
gemm_w8a8() [API]                   // 公共 API
```

## 核心实现

### 1. MMA 指令

使用 CUDA Tensor Core 的 m16n8k32 指令：

```cpp
__device__ __forceinline__ static packed_psum_t mma(
    packed_act_t act,    // INT8 activations
    packed_wgt_t wgt,    // INT8 weights
    packed_psum_t psum   // INT32 accumulator
) {
    // First half: m16n8k32
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(psum.data[0]), ...
        : "r"(act.x), "r"(act.y), ...);
    
    // Second half: m16n8k32
    asm volatile(...);
    
    return psum;
}
```

**特点**：
- 每个指令处理 16x16x32 的矩阵块
- INT8 输入，INT32 输出
- 两条指令完成 16x16x32 的计算

### 2. 量化逻辑

#### 从 FP16/BF16 量化到 INT8

```cpp
__device__ void quantize_w8a8_from_fpsum_warp(
    const packed_fpsum_t (&fpsum)[INSN_K / INSN_N],
    packed_act_t &output,
    half_t *output_scale
) {
    // 1. 重组数据
    // 2. 找到每行的最大值
    // 3. Warp reduce 求最大值
    // 4. 计算 scale = max_abs / 127
    // 5. 量化：q = clamp(round(x / scale), -128, 127)
    // 6. 打包输出
}
```

**关键参数**：
- `QVALUE_MAX = 127.0f` (INT8 范围)
- 对称量化（signed INT8）
- Per-row scaling（每行一个 scale）

#### 从内存量化（Warp 级别）

```cpp
__device__ void quantize_w8a8_warp(
    const half_t *input,      // FP16/BF16 输入
    int stride,               // 行跨度
    packed_act_t &output,     // INT8 输出
    half_t *output_scale,     // Scale 输出
    void *shmem               // 共享内存
) {
    // 1. 加载输入到寄存器
    // 2. 找到每行的最大值
    // 3. Warp reduce
    // 4. 量化并存储到共享内存
    // 5. 使用 ldmatrix 转换为 IMMA 格式
}
```

### 3. Epilogue 支持

#### 默认 Epilogue（EpilogueDefault）
- 直接写出 FP16/BF16 结果
- 支持边界裁剪

#### Bias Epilogue（EpilogueBias）
- 添加 bias
- 可选的 scaling

#### 量化 Epilogue（EpilogueQuantize）
- 将输出量化为 INT8
- 可选的 GELU 激活融合
- Smooth factor 支持

#### Epilogue 组合（EpilogueCombination）
- 通过模板组合多个 epilogue
- 例如：Bias + Quantize

### 4. 计算流程

```cpp
__device__ void compute(
    act_warp A,           // 激活数据
    wgt_warp W,           // 权重数据
    ascale_warp ascale,   // 激活 scale
    wscale_warp wscale,   // 权重 scale
    fpsum_warp &fpsum     // FP16 累加器
) {
    // 1. INT8 MMA -> INT32
    psum_warp psum = ...;
    for (int j = 0; j < WARP_N_TILES; j++) {
        for (int i = 0; i < WARP_M_TILES; i++) {
            psum[i * WARP_N_TILES + j] = mma(A[i], W[j], psum[...]);
        }
    }
    
    // 2. 应用 scale: INT32 -> FP32 -> FP16
    Base::apply_scales<Base::i2f_normal>(
        [&](int i, int j) { return psum[i * WARP_N_TILES + j]; },
        ascale, wscale, fpsum);
}
```

### 5. 主 GEMM 内核

```cpp
template<typename Epilogue>
__device__ void gemm_w8a8_block(...) {
    // 1. 初始化
    // 2. 预取数据（两阶段流水线）
    // 3. 主循环
    for (int k1 = 0; k1 < K / WARP_K; k1 += NUM_STAGES) {
        for (int k2 = 0; k2 < NUM_STAGES; k2++) {
            // 加载下一批数据
            load_act/wgt/ascale/wscale(...)
            
            // 计算当前批
            compute(A[k2], W[k2], ascale[k2], wscale[k2], fpsum);
        }
    }
    
    // 4. Epilogue
    Epilogue()(binfo, fpsum, M, N, K, epilogueArgs);
}
```

## API 参考

### 主要函数

#### `gemm_w8a8`
```cpp
void gemm_w8a8(
    Tensor act,            // [M, K] INT8 激活
    Tensor wgt,            // [N, K] INT8 权重
    Tensor out,            // [M, N] FP16/BF16 输出
    Tensor qout,           // [M, N] INT8 量化输出（可选）
    Tensor ascales,        // [K/32, M] 激活 scales
    Tensor wscales,        // [K/32, N] 权重 scales
    Tensor oscales,        // [N/32, M] 输出 scales（量化时）
    Tensor bias,           // [N] bias（可选）
    Tensor smooth_factor,  // [N] smooth factor（可选）
    bool fuse_gelu,        // 是否融合 GELU
    float alpha            // 权重的全局 scale
);
```

#### `quantize_w8a8_act`
```cpp
void quantize_w8a8_act(
    Tensor input,     // [M, K] FP16/BF16
    Tensor output,    // [M, K] INT8
    Tensor oscales,   // [M] scales
    bool fuse_glu     // 不支持（保留接口兼容性）
);
```

#### `quantize_w8a8_wgt`
```cpp
void quantize_w8a8_wgt(
    Tensor input,     // [N, K] FP16/BF16
    Tensor output,    // [N, K] INT8
    Tensor oscales    // [N] scales
);
```

## 配置参数

### GEMMConfig_W8A8
```cpp
class GEMMConfig_W8A8 {
    static constexpr int BLOCK_M = 256;
    static constexpr int BLOCK_N = 128;
    static constexpr int WARP_SIZE = 32;
    static constexpr int NUM_WARPS = 8;
    
    static constexpr int INSN_M = 16;
    static constexpr int INSN_N = 16;
    static constexpr int INSN_K = 32;  // W8A8 使用 32
    
    using half_t = __nv_bfloat16;  // 或 half
    using half2_t = __nv_bfloat162;
};
```

### 派生参数
```cpp
WARP_M = BLOCK_M / NUM_WARPS = 32
WARP_N = BLOCK_N = 128
WARP_K = INSN_K = 32

WARP_M_TILES = WARP_M / INSN_M = 2
WARP_N_TILES = WARP_N / INSN_N = 8
```

## 内存布局

### 激活张量（Packed）
- Shape: `[M / BLOCK_M, K / WARP_K, NUM_WARPS, WARP_M_TILES, WARP_SIZE]`
- 每个 `uint4` 包含 16 个 INT8 值
- 行优先布局

### 权重张量（Packed）
- Shape: `[N / BLOCK_N, K / WARP_K, WARP_N_TILES, WARP_SIZE]`
- 每个 `uint4` 包含 16 个 INT8 值
- 列优先布局（转置）

### Scales
- **激活 scales**: `[M / BLOCK_M, K / WARP_K, NUM_WARPS, ASCALES_NUM_PACKS, ASCALES_VALID_LANES]`
- **权重 scales**: `[N / BLOCK_N, K / WARP_K, WSCALES_NUM_PACKS, WSCALES_VALID_LANES]`
- FP16/BF16 格式

## 性能优化

### 1. 两阶段流水线
- 隐藏内存延迟
- 预取下一批数据

### 2. Warp 级操作
- 使用 `__shfl_xor_sync` 进行 reduce
- 避免共享内存 bank conflict

### 3. 寄存器优化
- 最小化共享内存使用
- 使用寄存器存储中间结果

### 4. 指令级并行
- MMA 指令与数据加载重叠
- 使用 `#pragma unroll` 展开循环

## 与 W4A4 的区别

| 特性 | W4A4 | W8A8（新实现） |
|------|------|---------------|
| 量化位数 | 4-bit | 8-bit |
| MMA 指令 | m16n8k64 | m16n8k32 |
| INSN_K | 64 | 32 |
| FP4 支持 | ✅ (H100) | ❌ |
| LoRA 支持 | ✅ | ❌ |
| Epilogue | 多种复杂 epilogue | 标准 epilogue |
| 代码复杂度 | 高 | 中等 |
| 精度 | 较低 | 较高 |

## 使用示例

### 基本 GEMM
```python
import torch
import nunchaku._C

M, N, K = 256, 128, 512

# 量化激活和权重
act_q = torch.zeros(M, K, dtype=torch.int8, device='cuda')
act_scales = torch.zeros(M, dtype=torch.float16, device='cuda')
nunchaku._C.quantize_w8a8_act(act_fp16, act_q, act_scales)

wgt_q = torch.zeros(N, K, dtype=torch.int8, device='cuda')
wgt_scales = torch.zeros(N, dtype=torch.float16, device='cuda')
nunchaku._C.quantize_w8a8_wgt(wgt_fp16, wgt_q, wgt_scales)

# GEMM
out = torch.zeros(M, N, dtype=torch.float16, device='cuda')
nunchaku._C.gemm_w8a8(
    act_q, wgt_q, out, None,  # None 表示不量化输出
    act_scales, wgt_scales, None,
    None, None,  # 无 bias 和 smooth_factor
    False, 1.0   # 不融合 GELU，alpha=1.0
)
```

### 带 Bias 和输出量化
```python
# GEMM + Bias + 输出量化
out_q = torch.zeros(M, N, dtype=torch.int8, device='cuda')
out_scales = torch.zeros(M, dtype=torch.float16, device='cuda')
bias = torch.randn(N, dtype=torch.float16, device='cuda')

nunchaku._C.gemm_w8a8(
    act_q, wgt_q, None, out_q,  # 量化输出
    act_scales, wgt_scales, out_scales,
    bias, None,
    False, 1.0
)
```

## 测试

运行测试套件：
```python
import nunchaku._C

# 运行所有测试
nunchaku._C.test_w8a8_full()

# 单独测试
nunchaku._C.test_w8a8_mma()
nunchaku._C.test_w8a8_quantize()
nunchaku._C.test_w8a8_gemm()
```

## 限制和已知问题

1. **不支持 GLU 融合**: `fuse_glu` 参数保留但不实现
2. **固定 block 大小**: 编译时确定，不支持运行时调优
3. **不支持非对称量化**: 仅支持对称 INT8
4. **不支持 LoRA**: 如需 LoRA，请使用 W4A4

## 未来改进

1. 添加 GLU 融合支持
2. 支持动态 block 大小选择
3. 添加非对称量化支持
4. 优化小矩阵性能
5. 添加 FP8 支持（H100）

## 编译

确保 `setup.py` 包含所有文件：
```python
"src/kernels/zgemm/gemm_w8a8.cu",
"src/kernels/zgemm/gemm_w8a8_test.cu",
```

编译：
```bash
python setup.py build_ext --inplace
```

## 性能预期

### A100
- **理论**: 312 TOPS (INT8)
- **实际**: 200-250 TOPS (64-80% 效率)

### H100
- **理论**: 800 TOPS (INT8)
- **实际**: 500-640 TOPS (64-80% 效率)

---

**版本**: 2.0  
**日期**: 2025-10-16  
**基于**: W4A4 设计模式  
**状态**: 完整实现
