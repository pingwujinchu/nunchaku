#pragma once

#include "gemm_w8a8_new.cuh"
#include "epilogues.cuh"

namespace nunchaku::kernels {

template<typename Config>
class GEMM_W8A8_Launch {
    using GEMM = GEMM_W8A8<Config>;
    using Epilogues = Epilogues<Config>;

    using packed_act_t = typename GEMM::packed_act_t;
    using packed_wgt_t = typename GEMM::packed_wgt_t;
    using packed_ascale_t = typename GEMM::packed_ascale_t;
    using packed_wscale_t = typename GEMM::packed_wscale_t;
    using packed_fpsum_t = typename GEMM::packed_fpsum_t;
    using half_t = typename GEMM::half_t;

public:
    // Main GEMM function
    static void gemm_w8a8(
        Tensor act,            // packed act [M, K]
        Tensor wgt,            // packed wgt [N, K]
        Tensor out,            // linear     [M, N]
        Tensor qout,           // packed act [M, N]
        Tensor ascales,        // packed as  [K / 32, M]
        Tensor wscales,        // packed ws  [K / 32, N]
        Tensor oscales,        // packed as  [N / 32, M]
        Tensor bias,           // packed ws  [N]
        Tensor smooth_factor,  // packed ws  [N]
        bool fuse_gelu,
        float alpha) {
        
        int M = act.numel() / act.shape[-1];
        int N = wgt.shape[0];
        int K = act.shape[-1];
        assert(K == wgt.shape[1]);

        int actualM = 0;
        int actualN = 0;
        if (out.valid()) {
            actualM = out.numel() / out.shape[-1];
            actualN = out.shape[-1];
            assert(actualM <= M && M - actualM < GEMM::BLOCK_M);
            assert(actualN <= N && N - actualN < GEMM::BLOCK_N);
        }

        // Lambda for launching kernel with specific epilogue
        auto launch = [&]<typename Epilogue>(typename Epilogue::Arguments args) {
            dim3 grid(M / GEMM::BLOCK_M, N / GEMM::BLOCK_N);
            
            bool swapBlockMN = M > N * 2;
            if (swapBlockMN) {
                std::swap(grid.x, grid.y);
            }

            invoke_kernel<typename GEMM::template gemm_w8a8_kernel<Epilogue>>
                <<<grid, GEMM::WARP_SIZE * GEMM::NUM_WARPS>>>(
                    act.data_ptr<packed_act_t>(),
                    wgt.data_ptr<packed_wgt_t>(),
                    ascales.data_ptr<packed_ascale_t>(),
                    wscales.data_ptr<packed_wscale_t>(),
                    M, N, K,
                    args,
                    swapBlockMN,
                    false);
            checkCUDA(cudaGetLastError());
        };

        // Lambda for adding bias
        auto launch_bias = [&]<typename NextEpilogue>(typename NextEpilogue::Arguments nextArgs) {
            if (!bias.valid()) {
                return launch.template operator()<NextEpilogue>(nextArgs);
            }

            assert(bias.numel() == N);
            
            using Epilogue = typename GEMM::template EpilogueCombination<
                typename GEMM::template EpilogueBias<true, false>,
                NextEpilogue,
                typename GEMM::EpilogueNop>;
            
            return launch.template operator()<Epilogue>({
                typename GEMM::template EpilogueBias<true, false>::Arguments{
                    .bias = bias.data_ptr<packed_wscale_t>(),
                },
                nextArgs,
                {}
            });
        };

        // Choose epilogue based on quantization output
        if (qout.valid()) {
            // Quantize output
            assert(qout.dtype() == Tensor::INT8);
            assert(oscales.valid());
            assert(isTypeMatch<half_t>(oscales.dtype()));

            if (fuse_gelu) {
                using EpilogueQ = typename GEMM::template EpilogueQuantize<true>;
                launch_bias.template operator()<EpilogueQ>(typename EpilogueQ::Arguments{
                    .qout = qout.data_ptr<packed_act_t>(),
                    .oscales = oscales.data_ptr<packed_ascale_t>(),
                    .shift_value = 0,
                    .smooth_factor = smooth_factor.valid() ? smooth_factor.data_ptr<packed_wscale_t>() : nullptr,
                });
            } else {
                using EpilogueQ = typename GEMM::template EpilogueQuantize<false>;
                launch_bias.template operator()<EpilogueQ>(typename EpilogueQ::Arguments{
                    .qout = qout.data_ptr<packed_act_t>(),
                    .oscales = oscales.data_ptr<packed_ascale_t>(),
                    .shift_value = 0,
                    .smooth_factor = smooth_factor.valid() ? smooth_factor.data_ptr<packed_wscale_t>() : nullptr,
                });
            }
        } else {
            // Regular output
            assert(out.valid());
            launch_bias.template operator()<typename GEMM::EpilogueDefault>(
                typename GEMM::EpilogueDefault::Arguments{
                    .out = out.data_ptr<half_t>(),
                    .actualM = actualM,
                    .actualN = actualN,
                });
        }
    }

    // Quantize activation
    static void quantize_w8a8_act(Tensor input, Tensor output, Tensor oscales) {
        int M = input.numel() / input.shape[-1];
        int K = input.shape[-1];

        assert(output.dtype() == Tensor::INT8);
        assert(output.numel() / output.shape[-1] == M);
        assert(output.shape[-1] == K);
        assert(isTypeMatch<half_t>(oscales.dtype()));
        assert(oscales.numel() == M);

        using kernel = typename GEMM::quantize_w8a8_act_kernel;

        dim3 grid(M / GEMM::WARP_M);
        dim3 block(GEMM::WARP_SIZE);

        invoke_kernel<kernel><<<grid, block>>>(
            input.data_ptr<half_t>(),
            output.data_ptr<packed_act_t>(),
            oscales.data_ptr<packed_ascale_t>(),
            K);
        checkCUDA(cudaGetLastError());
    }

    // Quantize weight
    static void quantize_w8a8_wgt(Tensor input, Tensor output, Tensor oscales) {
        int N = input.shape[0];
        int K = input.shape[1];

        assert(output.dtype() == Tensor::INT8);
        assert(isTypeMatch<half_t>(oscales.dtype()));

        using kernel = typename GEMM::quantize_w8a8_wgt_kernel;

        dim3 grid(N / GEMM::WARP_N);
        dim3 block(GEMM::WARP_SIZE);

        invoke_kernel<kernel><<<grid, block>>>(
            input.data_ptr<half_t>(),
            output.data_ptr<packed_wgt_t>(),
            oscales.data_ptr<packed_wscale_t>(),
            K);
        checkCUDA(cudaGetLastError());
    }
};

}; // namespace nunchaku::kernels
