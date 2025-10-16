# W8A8 GEMM Implementation for A100 and H100

## Overview

This document describes the W8A8 (8-bit weight, 8-bit activation) GEMM implementation for NVIDIA A100 and H100 GPUs. The implementation is based on the W4A4 reference implementation and uses CUDA Tensor Core instructions for high-performance matrix multiplication.

## Architecture Support

- **Minimum Compute Capability**: SM 7.5 (Turing)
- **Tested Architectures**: 
  - SM 8.0 (A100)
  - SM 9.0 (H100/H100 PCIe)
  - SM 12.0a (H100 SXM)

## Key Features

### 1. Tensor Core MMA Instruction

The implementation uses the `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` PTX instruction, which:
- Performs 16x8x32 matrix multiplication
- Takes INT8 inputs (activations and weights)
- Produces INT32 outputs
- Available since SM 7.5

### 2. Tiling Configuration

```cpp
BLOCK_M = 256    // Block size in M dimension
BLOCK_N = 128    // Block size in N dimension
WARP_SIZE = 32   // Standard CUDA warp size
NUM_WARPS = 8    // Number of warps per thread block

INSN_M = 16      // MMA instruction M dimension
INSN_N = 16      // MMA instruction N dimension  
INSN_K = 32      // MMA instruction K dimension

WARP_M = 32      // Warp tile in M dimension
WARP_N = 128     // Warp tile in N dimension
WARP_K = 32      // Warp tile in K dimension
```

### 3. Quantization

The implementation includes per-row quantization for activations:
- **Activation quantization**: Per-row (M dimension) quantization to INT8
- **Scale computation**: `scale = max_abs(row) / 127`
- **Quantization formula**: `q = clamp(round(x / scale), -128, 127)`

### 4. Epilogue Support

The implementation supports multiple epilogues through the `EpilogueCombination` template:

- **EpilogueDefault**: Standard output writing with optional FP16 clamping
- **EpilogueBias**: Adds bias to output (with optional scaling)
- **EpilogueSilu**: Applies SiLU activation function
- **Custom epilogues**: Can be composed using `EpilogueCombination`

## File Structure

```
src/kernels/zgemm/
├── gemm_w8a8.cu         - Main implementation and API
├── gemm_w8a8.cuh        - Kernel implementations
├── gemm_w8a8_test.cu    - Test suite
├── gemm_base.cuh        - Base classes and configurations
└── zgemm.h              - Public API header
```

## API Reference

### Main Functions

#### `gemm_w8a8`
```cpp
void gemm_w8a8(
    Tensor act,      // [M, K] INT8 quantized activations
    Tensor wgt,      // [N, K] INT8 quantized weights
    Tensor out,      // [M, N] FP16/BF16 output
    Tensor ascales,  // [1, M] FP16/BF16 activation scales
    Tensor wscales,  // [1, N] FP16/BF16 weight scales
    Tensor bias      // [N] FP16/BF16 bias (optional)
);
```

Performs matrix multiplication: `out = (act @ wgt.T) * ascales * wscales + bias`

#### `quantize_w8a8_act`
```cpp
void quantize_w8a8_act(
    Tensor input,     // [M, K] FP16/BF16 input
    Tensor output,    // [M, K] INT8 output
    Tensor oscales,   // [M] FP16/BF16 output scales
    bool fuse_glu     // Whether to fuse GLU activation
);
```

Quantizes activation tensor to INT8 with per-row scaling.

### Test Functions

```cpp
void test_w8a8_mma();           // Test MMA instruction
void test_quantize_w8a8_act();  // Test quantization kernel
void test_gemm_w8a8();          // Test GEMM kernel
void test_w8a8_full();          // Run all tests
```

## Implementation Details

### Memory Layout

#### Activation Tensor (Packed)
- Shape: `[M / BLOCK_M, K / WARP_K, NUM_WARPS, WARP_M_TILES, WARP_SIZE]`
- Each `uint4` contains 16 INT8 values
- Row-major layout within each warp tile

#### Weight Tensor (Packed)
- Shape: `[N / BLOCK_N, K / WARP_K, WARP_N_TILES, WARP_SIZE]`
- Each `uint4` contains 16 INT8 values
- Column-major layout (transposed)

#### Scales
- **Activation scales**: Shape `[M / BLOCK_M, NUM_WARPS, ASCALES_NUM_PACKS, ASCALES_VALID_LANES]`
- **Weight scales**: Shape `[N / BLOCK_N, WSCALES_NUM_PACKS, WSCALES_VALID_LANES]`
- Packed format for efficient broadcast during computation

### Performance Optimizations

1. **Two-stage pipelining**: Overlaps data loading with computation
2. **Register blocking**: Minimizes shared memory usage
3. **Warp-level operations**: Uses `__shfl_xor_sync` for efficient reductions
4. **Fused operations**: Optional GLU activation fusion during quantization

### Differences from W4A4

| Feature | W4A4 | W8A8 |
|---------|------|------|
| Quantization bits | 4-bit | 8-bit |
| MMA instruction | m16n8k64 (INT4) | m16n8k32 (INT8) |
| INSN_K | 64 | 32 |
| Scale granularity | Per 64 elements | Per row |
| FP4 support | Yes (H100) | No |
| Per-channel scales | Yes | No (per-tensor only) |

## Compilation

The w8a8 implementation is automatically compiled when building the nunchaku package:

```bash
python setup.py build_ext --inplace
```

Required CUDA architectures are detected automatically. Minimum NVCC version: 11.0

## Usage Example

```python
import torch
import nunchaku

# Prepare inputs
M, N, K = 256, 128, 512
x = torch.randn(M, K, dtype=torch.float16, device='cuda')
weight = torch.randn(N, K, dtype=torch.float16, device='cuda')

# Quantize activations
x_q = torch.zeros(M, K, dtype=torch.int8, device='cuda')
x_scales = torch.zeros(M, dtype=torch.float16, device='cuda')
nunchaku._C.quantize_w8a8_act(x, x_q, x_scales, False)

# Quantize weights (similar process)
w_q = torch.zeros(N, K, dtype=torch.int8, device='cuda')
w_scales = torch.zeros(N, dtype=torch.float16, device='cuda')
# ... quantization code ...

# Perform GEMM
out = torch.zeros(M, N, dtype=torch.float16, device='cuda')
bias = torch.randn(N, dtype=torch.float16, device='cuda')
nunchaku._C.gemm_w8a8(x_q, w_q, out, x_scales, w_scales, bias)
```

## Limitations and Future Work

### Current Limitations
1. No per-channel quantization for activations (only per-row)
2. No FP8 support (unlike FP4 in W4A4)
3. Fixed block sizes (not tunable at runtime)
4. No support for asymmetric quantization

### Planned Improvements
1. Add per-channel quantization support
2. Implement FP8 kernels for H100
3. Auto-tuning for block sizes
4. Support for mixed-precision accumulation

## References

1. [NVIDIA Tensor Core Programming Guide](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions)
2. [PTX ISA Documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
3. W4A4 reference implementation in `src/kernels/zgemm/gemm_w4a4.cu`

## Contributing

To contribute to the W8A8 implementation:

1. Follow the existing code style and naming conventions
2. Add tests for new features in `gemm_w8a8_test.cu`
3. Update this documentation
4. Ensure compatibility with SM 7.5 and above

## License

See LICENSE.txt in the root directory.
