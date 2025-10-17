#pragma once

#include "gemm_w8a8.cuh"
#include "epilogues.cuh"

namespace nunchaku::kernels {

template<typename Config>
class GEMM_W8A8_Launch {
    using GEMM      = GEMM_W8A8;
    using Epilogues = Epilogues<Config>;
    using Lora      = Lora<Config>;

    using packed_act_t    = typename GEMM::packed_act_t;
    using packed_wgt_t    = typename GEMM::packed_wgt_t;
    using packed_ascale_t = typename GEMM::packed_ascale_t;
    using packed_wscale_t = typename GEMM::packed_wscale_t;
    using packed_fpsum_t  = typename GEMM::packed_fpsum_t;
    using half_t          = typename GEMM::half_t;

public:
    static void gemm_w8a8(Tensor act,            // packed act [M, K]
                          Tensor wgt,            // packed act [N, K]
                          Tensor out,            // linear     [M, N]
                          Tensor qout,           // packed act [M, N / 2]
                          Tensor ascales,        // packed as  [1, M]
                          Tensor wscales,        // packed ws  [1, N]
                          Tensor oscales,        // packed as  [N / 64, M]
                          Tensor poolout,        // linear     [M / PoolSize, N]
                          Tensor lora_act_in,    // packed lora_act [M, R]
                          Tensor lora_up,        // packed lora_wgt [N, R]
                          Tensor lora_down,      // packed lora_wgt [N, R]
                          Tensor lora_act_out,   // packed lora_act [M, R]
                          Tensor norm_q,         // linear     [HEAD_DIM]
                          Tensor norm_k,         // linear     [HEAD_DIM]
                          Tensor rotary_emb,     // linear     [M, HEAD_DIM / 2, 2, 2]
                          Tensor bias,           // packed ws  [N]
                          Tensor smooth_factor,  // packed ws  [N], for quantization of the next layer
                          Tensor out_vk,         // linear     [B, num_heads, head_dim + 1, head_dim]
                          Tensor out_linearattn, // linear     [B, (M), N / 3]
                          std::vector<float> lora_scales, // [R / 16]
                          bool fuse_silu,
                          float alpha,
                          Tensor wcscales, // packed ws  [N]
                          Tensor out_q,    // packed attention [B, H, M, D]
                          Tensor out_k,    // packed attention [B, H, M, D]
                          Tensor out_v,    // packed attention [B, H, M, D]
                          int attn_tokens);

    static void quantize_w8a8_act_fuse_lora(Tensor input,
                                            Tensor output,
                                            Tensor oscales,
                                            Tensor lora_down,
                                            Tensor lora_act_out,
                                            Tensor smooth,
                                            bool fuse_glu);

    static void quantize_w8a8_act(Tensor input, Tensor output, Tensor oscales, bool fuse_glu);
};

}; // namespace nunchaku::kernels
