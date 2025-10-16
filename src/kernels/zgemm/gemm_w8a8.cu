#include "zgemm.h"
#include "gemm_w8a8_launch.cuh"

namespace nunchaku::kernels {

// Dispatch to appropriate configuration
template<typename F>
static void invoke_launch(Tensor::ScalarType dtype, F &&launch) {
    if (dtype == Tensor::FP16) {
        launch.template operator()<GEMMConfig_W8A8>();
    } else if (dtype == Tensor::BF16) {
        launch.template operator()<GEMMConfig_W8A8>();
    } else {
        assert(false && "Unsupported dtype for W8A8");
    }
}

void gemm_w8a8(Tensor act,            // packed act [M, K]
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
    
    Tensor::ScalarType dtype = Tensor::INVALID_SCALAR_TYPE;
    
    // Determine dtype from scales
    for (auto tensor : {ascales, wscales, out, bias, smooth_factor}) {
        if (tensor.valid()) {
            assert(dtype == Tensor::INVALID_SCALAR_TYPE || dtype == tensor.dtype());
            dtype = tensor.dtype();
        }
    }

    assert(dtype != Tensor::INVALID_SCALAR_TYPE);

    invoke_launch(dtype, [&]<typename Config>() {
        GEMM_W8A8_Launch<Config>::gemm_w8a8(
            act, wgt, out, qout,
            ascales, wscales, oscales,
            bias, smooth_factor,
            fuse_gelu, alpha);
    });
}

void quantize_w8a8_act(Tensor input, Tensor output, Tensor oscales, bool fuse_glu) {
    assert(!fuse_glu && "GLU fusion not supported in new W8A8 implementation");
    
    Tensor::ScalarType dtype = input.dtype();
    
    invoke_launch(dtype, [&]<typename Config>() {
        GEMM_W8A8_Launch<Config>::quantize_w8a8_act(input, output, oscales);
    });
}

void quantize_w8a8_wgt(Tensor input, Tensor output, Tensor oscales) {
    Tensor::ScalarType dtype = input.dtype();
    
    invoke_launch(dtype, [&]<typename Config>() {
        GEMM_W8A8_Launch<Config>::quantize_w8a8_wgt(input, output, oscales);
    });
}

}; // namespace nunchaku::kernels
