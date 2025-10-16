#pragma once

#include "gemm_base.cuh"
#include "lora.cuh"

namespace nunchaku::kernels {

template<typename Config>
class GEMM_W8A8;

#ifndef __INTELLISENSE__
template<typename Config>
class GEMM_W8A8 : public GEMMBase<Config> {
#else
template<>
class GEMM_W8A8<GEMMConfig_W8A8> : public GEMMBase<GEMMConfig_W8A8> {
    using Config = GEMMConfig_W8A8;
#endif

public:
    IMPORT_GEMM_BASE(Config);

public:
    // W8A8 uses m16n8k32 MMA instruction (INT8 x INT8 -> INT32)
    // Each INSN processes: 16x16x32 (M x N x K)
    static_assert(INSN_M == 16);
    static_assert(INSN_N == 16);
    static_assert(INSN_K == 32);

    // MMA: INT8 x INT8 -> INT32
    __device__ __forceinline__ static packed_psum_t mma(packed_act_t act, packed_wgt_t wgt, packed_psum_t psum) {
        // First half: m16n8k32
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11, %12, %13};\n"
            : "=r"(psum.data[0]), "=r"(psum.data[1]), "=r"(psum.data[2]), "=r"(psum.data[3])
            : "r"(act.x), "r"(act.y), "r"(act.z), "r"(act.w),
              "r"(wgt.x), "r"(wgt.y),
              "r"(psum.data[0]), "r"(psum.data[1]), "r"(psum.data[2]), "r"(psum.data[3]));
        
        // Second half: m16n8k32
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11, %12, %13};\n"
            : "=r"(psum.data[4]), "=r"(psum.data[5]), "=r"(psum.data[6]), "=r"(psum.data[7])
            : "r"(act.x), "r"(act.y), "r"(act.z), "r"(act.w),
              "r"(wgt.z), "r"(wgt.w),
              "r"(psum.data[4]), "r"(psum.data[5]), "r"(psum.data[6]), "r"(psum.data[7]));
        
        return psum;
    }

    // Quantize from fpsum to INT8 (similar to W4A4 but for 8-bit)
    __device__ __forceinline__ static void 
    quantize_w8a8_from_fpsum_warp(const packed_fpsum_t (&fpsum)[INSN_K / INSN_N],
                                  packed_act_t &output,
                                  half_t *output_scale) {
        const int laneId = threadIdx.x % WARP_SIZE;

        constexpr float QVALUE_MAX = 127.0f;
        constexpr float RECPI_QVALUE_MAX = 1.0f / 127.0f;

        // Reorganize fpsum data: 0 for row 0-7; 1 for row 8-15
        half2_t input[2][INSN_K / INSN_N * 2];

#pragma unroll
        for (int i = 0; i < INSN_K / INSN_N; i++) {
            input[0][i * 2 + 0] = fpsum[i].data[0];
            input[0][i * 2 + 1] = fpsum[i].data[2];
            input[1][i * 2 + 0] = fpsum[i].data[1];
            input[1][i * 2 + 1] = fpsum[i].data[3];
        }

        // Find max value for each 8-row group
        half_t maxvalue[2];
        maxvalue[0] = 0;
        maxvalue[1] = 0;
        
#pragma unroll
        for (int i = 0; i < INSN_K / INSN_N * 2; i++) {
            half2_t abs0 = __habs2(input[0][i]);
            half2_t abs1 = __habs2(input[1][i]);
            maxvalue[0] = __hmax(maxvalue[0], __hmax(abs0.x, abs0.y));
            maxvalue[1] = __hmax(maxvalue[1], __hmax(abs1.x, abs1.y));
        }

        // Warp reduce to find max within quad (4 threads)
#pragma unroll
        for (int mask = 2; mask > 0; mask /= 2) {
            maxvalue[0] = __hmax(maxvalue[0], __shfl_xor_sync(~0, maxvalue[0], mask));
            maxvalue[1] = __hmax(maxvalue[1], __shfl_xor_sync(~0, maxvalue[1], mask));
        }
        
        // Broadcast within quad
        maxvalue[0] = __shfl_sync(~0, maxvalue[0], laneId / 4 * 4);
        maxvalue[1] = __shfl_sync(~0, maxvalue[1], laneId / 4 * 4);

        // Compute scale and reciprocal scale
        float scale[2];
        scale[0] = float(maxvalue[0]) * RECPI_QVALUE_MAX;
        scale[1] = float(maxvalue[1]) * RECPI_QVALUE_MAX;
        
        if (laneId % 4 == 0) {
            output_scale[laneId / 4] = half_t(scale[0]);
            output_scale[laneId / 4 + 8] = half_t(scale[1]);
        }

        float rscale[2];
        rscale[0] = cuda_frcp(scale[0]);
        rscale[1] = cuda_frcp(scale[1]);

        // Quantize to INT8
        uint32_t qpacks[2][INSN_K / INSN_N * 2];
        
#pragma unroll
        for (int i = 0; i < INSN_K / INSN_N * 2; i++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float2 fval = half22float2(input[j][i]) * make_float2(rscale[j], rscale[j]);
                qpacks[j][i] = quantize_float2<8, false>(fval) << (laneId % 4 * 8);
            }
        }

        // Shuffle to combine across quad
#pragma unroll
        for (int mask = 1; mask <= 2; mask *= 2) {
#pragma unroll
            for (int i = 0; i < INSN_K / INSN_N * 2; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    qpacks[j][i] |= __shfl_xor_sync(~0, qpacks[j][i], mask);
                }
            }
        }

        // Output: each lane in quad gets different part
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (laneId % 4 == i) {
                output.x = qpacks[0][0 + i];
                output.y = qpacks[1][0 + i];
                output.z = qpacks[0][4 + i];
                output.w = qpacks[1][4 + i];
            }
        }
    }

    /**
     * Quantize a 16x32 matrix (INSN_M x INSN_K) from FP16/BF16 to INT8
     * Similar to W4A4's quantize_w4a4_warp but for 8-bit
     */
    __device__ __forceinline__ static void
    quantize_w8a8_warp(const half_t *input, int stride, packed_act_t &output, half_t *output_scale, void *shmem) {
        const int laneId = threadIdx.x % WARP_SIZE;

        constexpr int QUANTIZE_BITWIDTH = 8;
        constexpr int QVALUE_MAX = 127;

        // PACK_SIZE for 8-bit: INSN_K / 8 = 32 / 8 = 4
        constexpr int PACK_SIZE = INSN_K / 8;
        constexpr int NUM_PACKS_PER_ROW = INSN_K / PACK_SIZE;
        constexpr int NUM_ROWS_PER_PACKWARP = PACK_SIZE * WARP_SIZE / INSN_K;
        constexpr int NUM_PACKWARPS = INSN_M / NUM_ROWS_PER_PACKWARP;
        using packed_input = std::array<half_t, PACK_SIZE>;

        packed_input packs[NUM_PACKWARPS];

        // Load input
#pragma unroll
        for (int i = 0; i < NUM_PACKWARPS; i++) {
            int rowId = i * NUM_ROWS_PER_PACKWARP + laneId / NUM_PACKS_PER_ROW;
            int colId = laneId % NUM_PACKS_PER_ROW * PACK_SIZE;
            packs[i] = load(reinterpret_cast<const packed_input *>(input + rowId * stride + colId));
        }

        // Find max per row
        half_t maxvalue[NUM_PACKWARPS];
#pragma unroll
        for (int i = 0; i < NUM_PACKWARPS; i++) {
            maxvalue[i] = __habs(packs[i][0]);
#pragma unroll
            for (int j = 1; j < PACK_SIZE; j++) {
                maxvalue[i] = __hmax(maxvalue[i], __habs(packs[i][j]));
            }
        }

        // Warp reduce (max)
#pragma unroll
        for (int mask = NUM_PACKS_PER_ROW / 2; mask > 0; mask /= 2) {
#pragma unroll
            for (int i = 0; i < NUM_PACKWARPS; i++) {
                maxvalue[i] = __hmax(maxvalue[i], __shfl_xor_sync(~0, maxvalue[i], mask));
            }
        }

        // Broadcast max
#pragma unroll
        for (int i = 0; i < NUM_PACKWARPS; i++) {
            maxvalue[i] = __shfl_sync(~0, maxvalue[i], laneId / NUM_PACKS_PER_ROW * NUM_PACKS_PER_ROW);
        }

        // Quantize and store to shared memory
        using matrix_t = uint32_t[INSN_M][NUM_PACKS_PER_ROW];
        matrix_t &mat = *reinterpret_cast<matrix_t *>(shmem);
        
#pragma unroll
        for (int i = 0; i < NUM_PACKWARPS; i++) {
            half_t scale = maxvalue[i] / half_t(QVALUE_MAX);
            half_t rscale = half_t(QVALUE_MAX) / maxvalue[i];
            
            if (laneId % NUM_PACKS_PER_ROW == 0) {
                output_scale[i * NUM_ROWS_PER_PACKWARP + laneId / NUM_PACKS_PER_ROW] = scale;
            }

            uint32_t qpack = 0;
#pragma unroll
            for (int j = 0; j < PACK_SIZE; j += 2) {
                half2_t hval = __hmul2(half2_t(rscale, rscale), half2_t(packs[i][j], packs[i][j + 1]));
                qpack |= quantize_float2<QUANTIZE_BITWIDTH, false>(half22float2(hval)) << (j * QUANTIZE_BITWIDTH);
            }
            mat[i * NUM_ROWS_PER_PACKWARP + laneId / NUM_PACKS_PER_ROW][laneId % NUM_PACKS_PER_ROW] = qpack;
        }
        __syncwarp();

        // Convert to IMMA format using ldmatrix
        int row = laneId % 16;
        int col = laneId / 16 * 4;
        ldmatrix(&mat[row][col], output);

        __syncwarp();
    }

    // Quantize activation kernel
    struct quantize_w8a8_act_kernel {
        static constexpr int MIN_ARCH = std::is_same_v<half_t, __nv_bfloat16> ? 800 : 750;
        
        __device__ void operator()(const half_t *input, packed_act_t *output, packed_ascale_t *oscales, int K) {
            const int laneId = threadIdx.x % WARP_SIZE;
            const int bm = blockIdx.x / (BLOCK_M / WARP_M);
            const int bk = blockIdx.y;
            const int warpId = blockIdx.x % (BLOCK_M / WARP_M);

            const int row = blockIdx.x * WARP_M;
            const int col = blockIdx.y * WARP_K;

            __shared__ alignas(128) half_t oscale_shmem[WARP_M];
            __shared__ alignas(128) uint8_t tmp_shmem[INSN_M * INSN_K / 2];

            for (int tileId = 0; tileId < WARP_M_TILES; tileId++) {
                packed_act_t tmpout;
                
                quantize_w8a8_warp(
                    input + (row + tileId * INSN_M) * K + col,
                    K,
                    tmpout,
                    oscale_shmem + tileId * INSN_M,
                    tmp_shmem);

                store(&output[(((bm * K / WARP_K + bk) * NUM_WARPS + warpId) * WARP_M_TILES + tileId) * WARP_SIZE + laneId],
                      tmpout);
            }

            pack_ascales(oscale_shmem,
                        &oscales[((bm * K / WARP_K + bk) * NUM_WARPS + warpId) * ASCALES_NUM_PACKS * ASCALES_VALID_LANES]);
        }
    };

    // Quantize weight kernel (similar structure)
    struct quantize_w8a8_wgt_kernel {
        static constexpr int MIN_ARCH = std::is_same_v<half_t, __nv_bfloat16> ? 800 : 750;
        
        __device__ void operator()(const half_t *input, packed_wgt_t *output, packed_wscale_t *oscales, int K) {
            const int laneId = threadIdx.x % WARP_SIZE;
            const int bn = blockIdx.x / (BLOCK_N / WARP_N);
            const int bk = blockIdx.y;

            const int col = blockIdx.x * WARP_N;
            const int row = blockIdx.y * WARP_K;

            __shared__ alignas(128) half_t oscale_shmem[WARP_N];
            __shared__ alignas(128) uint8_t tmp_shmem[INSN_M * INSN_K / 2];

            for (int tileId = 0; tileId < WARP_N_TILES; tileId++) {
                packed_wgt_t tmpout;

                quantize_w8a8_warp(
                    input + (col + tileId * INSN_N) * K + row,
                    K,
                    tmpout,
                    oscale_shmem + tileId * INSN_N,
                    tmp_shmem);

                // Transpose for weight
                std::swap(tmpout.y, tmpout.z);

                store(&output[((bn * K / WARP_K + bk) * WARP_N_TILES + tileId) * WARP_SIZE + laneId], tmpout);
            }

            pack_wscales(oscale_shmem, &oscales[(bn * K / WARP_K + bk) * WSCALES_NUM_PACKS * WSCALES_VALID_LANES]);
        }
    };

    // Compute function using MMA
    __device__ __forceinline__ static void 
    compute(act_warp A, wgt_warp W, ascale_warp ascale, wscale_warp wscale, fpsum_warp &fpsum) {
        const int laneId = threadIdx.x % WARP_SIZE;

        // Perform INT8 MMA and accumulate to INT32
        psum_warp psum;
        for (auto &pack : psum) {
            for (int i = 0; i < 8; i++) {
                pack.data[i] = 0;
            }
        }

#pragma unroll
        for (int j = 0; j < WARP_N_TILES; j++) {
#pragma unroll
            for (int i = 0; i < WARP_M_TILES; i++) {
                psum[i * WARP_N_TILES + j] = mma(A[i], W[j], psum[i * WARP_N_TILES + j]);
            }
        }

        // Apply scales: INT32 -> FP32 -> FP16
        // This uses the base class apply_scales function
        Base::template apply_scales<Base::i2f_normal>(
            [&](int i, int j) { return psum[i * WARP_N_TILES + j]; },
            ascale, wscale, fpsum);
    }

    // Main GEMM block kernel
    template<typename Epilogue>
    __device__ __forceinline__ static void 
    gemm_w8a8_block(const BlockInfo binfo,
                    const packed_act_t *act,
                    const packed_wgt_t *wgt,
                    const packed_ascale_t *ascales,
                    const packed_wscale_t *wscales,
                    int M, int N, int K,
                    const typename Epilogue::Arguments &epilogueArgs,
                    bool alwaysfalse) {
        constexpr int NUM_STAGES = 2;

        const int laneId = threadIdx.x % WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;

        act_warp A[NUM_STAGES];
        wgt_warp W[NUM_STAGES];
        ascale_warp ascale[NUM_STAGES];
        wscale_warp wscale[NUM_STAGES];
        fpsum_warp fpsum;

        // Initialize accumulator
        for (auto &pack : fpsum) {
            for (int i = 0; i < 4; i++) {
                pack.data[i].x = 0;
                pack.data[i].y = 0;
            }
        }

        // Prefetch first stages
        for (int k = 0; k < NUM_STAGES - 1; k++) {
            load_act(act, k, K, A[k], true);
            load_wgt(wgt, k, K, W[k], true);
            load_ascale(ascales, k, M, ascale[k], true);
            load_wscale(wscales, k, N, wscale[k], true);
        }

        int dummy = 0;

        // Main loop with pipelining
        for (int k1 = 0; k1 < K / WARP_K; k1 += NUM_STAGES) {
#pragma unroll
            for (int k2 = 0; k2 < NUM_STAGES; k2++) {
                int nextk = k1 + k2 + NUM_STAGES - 1;
                int idx = (k2 + NUM_STAGES - 1) % NUM_STAGES;
                bool pred = nextk < K / WARP_K;
                
                load_act(act, nextk, K, A[idx], pred);
                load_wgt(wgt, nextk, K, W[idx], pred);
                load_ascale(ascales, nextk, M, ascale[idx], pred);
                load_wscale(wscales, nextk, N, wscale[idx], pred);

                compute(A[k2], W[k2], ascale[k2], wscale[k2], fpsum);

                if (alwaysfalse) {
                    dummy = clock();
                }
            }
        }

        unused_var(dummy, alwaysfalse);

        CHECK_NAN(fpsum, "fpsum");

        Epilogue()(binfo, fpsum, M, N, K, epilogueArgs);
    }

    // GEMM kernel wrapper
    template<typename Epilogue>
    struct gemm_w8a8_kernel {
        static constexpr int MIN_ARCH = std::is_same_v<half_t, __nv_bfloat16> ? 800 : 750;
        
        __device__ void operator()(const packed_act_t *act,
                                  const packed_wgt_t *wgt,
                                  const packed_ascale_t *ascales,
                                  const packed_wscale_t *wscales,
                                  int M, int N, int K,
                                  typename Epilogue::Arguments epilogueArgs,
                                  bool swapBlockXY,
                                  bool alwaysfalse) {
            BlockInfo binfo = {
                .bm = (int)blockIdx.x,
                .bn = (int)blockIdx.y,
                .numBlocksM = (int)gridDim.x,
                .numBlocksN = (int)gridDim.y,
            };

            if (swapBlockXY) {
                std::swap(binfo.bm, binfo.bn);
                std::swap(binfo.numBlocksM, binfo.numBlocksN);
            }

            const int bm = binfo.bm;
            const int bn = binfo.bn;

            gemm_w8a8_block<Epilogue>(
                binfo,
                act + bm * (K / WARP_K) * NUM_WARPS * WARP_M_TILES * WARP_SIZE,
                wgt + bn * (K / WARP_K) * WARP_N_TILES * WARP_SIZE,
                ascales + bm * (K / WARP_K) * NUM_WARPS * ASCALES_NUM_PACKS * ASCALES_VALID_LANES,
                wscales + bn * (K / WARP_K) * WSCALES_NUM_PACKS * WSCALES_VALID_LANES,
                M, N, K,
                epilogueArgs,
                alwaysfalse);
        }
    };

    // Quantize epilogue (for output quantization)
    template<bool FUSE_GELU>
    struct EpilogueQuantize {
        struct Arguments {
            packed_act_t *qout;
            packed_ascale_t *oscales;
            half_t shift_value;
            const packed_wscale_t *smooth_factor;
        };

        __device__ __forceinline__ void 
        operator()(const BlockInfo binfo, fpsum_warp fpsum, int M, int N, int K, const Arguments &args) {
            const int laneId = threadIdx.x % WARP_SIZE;
            const int warpId = threadIdx.x / WARP_SIZE;
            const int bm = binfo.bm;
            const int bn = binfo.bn;

            __shared__ half_t oscale_shmem[NUM_WARPS][WARP_M];

            wscale_warp smooth;
            if (args.smooth_factor) {
                load_wscale(args.smooth_factor, 0, N, smooth, true);
            }

            constexpr int NUM_PACKS = INSN_K / INSN_N;
            constexpr int NUM_GROUPS = WARP_N_TILES / NUM_PACKS;

#pragma unroll
            for (int group = 0; group < NUM_GROUPS; group++) {
#pragma unroll
                for (int i = 0; i < WARP_M_TILES; i++) {
                    packed_fpsum_t tmp[NUM_PACKS];

#pragma unroll
                    for (int j = 0; j < NUM_PACKS; j++) {
                        if (args.smooth_factor) {
                            half2_t ws1 = broadcast_wscale(smooth, (group * NUM_PACKS + j) * 4, laneId);
                            half2_t ws2 = broadcast_wscale(smooth, (group * NUM_PACKS + j) * 4 + 2, laneId);
                            
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                half2_t src = fpsum[i * WARP_N_TILES + group * NUM_PACKS + j].data[k];
                                half2_t &dst = tmp[j].data[k];
                                
                                if constexpr (FUSE_GELU) {
                                    dst = gelu_half2(src);
                                } else {
                                    dst = src;
                                }
                                
                                dst = dst + half2_t(args.shift_value, args.shift_value);
                                dst = h2div(dst, (k < 2) ? ws1 : ws2);
                            }
                        } else {
                            tmp[j] = fpsum[i * WARP_N_TILES + group * NUM_PACKS + j];
                            if constexpr (FUSE_GELU) {
#pragma unroll
                                for (int k = 0; k < 4; k++) {
                                    tmp[j].data[k] = gelu_half2(tmp[j].data[k]);
                                }
                            }
                        }
                    }

                    packed_act_t qresult;
                    quantize_w8a8_from_fpsum_warp(tmp, qresult, &oscale_shmem[warpId][i * INSN_M]);
                    store(&args.qout[((group * NUM_WARPS + warpId) * WARP_M_TILES + i) * WARP_SIZE + laneId], qresult);
                }

                __syncwarp();
                pack_ascales(&oscale_shmem[warpId][0],
                           &args.oscales[(group * NUM_WARPS + warpId) * ASCALES_NUM_PACKS * ASCALES_VALID_LANES]);
                __syncwarp();
            }
        }
    };
};

}; // namespace nunchaku::kernels
