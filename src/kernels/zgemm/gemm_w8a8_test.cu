#include "zgemm.h"
#include "gemm_w8a8_launch.cuh"
#include <cstdio>
#include <vector>

namespace nunchaku::kernels {

// Test MMA instruction
void test_w8a8_mma() {
    using GEMM = GEMM_W8A8<GEMMConfig_W8A8>;
    
    printf("\n=== Testing W8A8 MMA Instruction ===\n");
    
    // Get device properties
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: SM %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        printf("ERROR: W8A8 requires SM 7.5 or higher\n");
        return;
    }
    
    printf("Device supports W8A8 (m16n8k32 INT8 MMA)\n");
    
    // Simple host-side test
    auto test_kernel = []__device__() {
        GEMM::packed_act_t act = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
        GEMM::packed_wgt_t wgt = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
        GEMM::packed_psum_t psum;
        
        for (int i = 0; i < 8; i++) {
            psum.data[i] = 0;
        }
        
        psum = GEMM::mma(act, wgt, psum);
        
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            printf("  MMA result: [%d, %d, %d, %d, %d, %d, %d, %d]\n",
                   psum.data[0], psum.data[1], psum.data[2], psum.data[3],
                   psum.data[4], psum.data[5], psum.data[6], psum.data[7]);
        }
    };
    
    invoke_kernel<decltype(test_kernel)><<<1, 32>>>(test_kernel);
    cudaDeviceSynchronize();
    
    printf("W8A8 MMA test completed!\n");
}

// Test quantization
void test_w8a8_quantize() {
    using GEMM = GEMM_W8A8<GEMMConfig_W8A8>;
    using half_t = typename GEMM::half_t;
    
    printf("\n=== Testing W8A8 Quantization ===\n");
    
    const int M = 256;
    const int K = 512;
    
    printf("Quantizing %dx%d matrix...\n", M, K);
    
    // Allocate memory
    half_t *d_input;
    GEMM::packed_act_t *d_output;
    GEMM::packed_ascale_t *d_scales;
    
    size_t input_size = M * K * sizeof(half_t);
    size_t output_size = (M / GEMM::BLOCK_M) * (K / GEMM::WARP_K) * 
                         GEMM::NUM_WARPS * GEMM::WARP_M_TILES * GEMM::WARP_SIZE * 
                         sizeof(GEMM::packed_act_t);
    size_t scales_size = (M / GEMM::BLOCK_M) * (K / GEMM::WARP_K) * 
                         GEMM::NUM_WARPS * GEMM::ASCALES_NUM_PACKS * 
                         GEMM::ASCALES_VALID_LANES * sizeof(GEMM::packed_ascale_t);
    
    cudaMalloc(&d_input, input_size);
    cudaMalloc(&d_output, output_size);
    cudaMalloc(&d_scales, scales_size);
    
    // Initialize input
    std::vector<half_t> h_input(M * K);
    for (int i = 0; i < M * K; i++) {
        h_input[i] = half_t(((i % 256) - 128) / 10.0f);
    }
    cudaMemcpy(d_input, h_input.data(), input_size, cudaMemcpyHostToDevice);
    
    // Launch quantization kernel
    dim3 grid(M / GEMM::WARP_M);
    dim3 block(GEMM::WARP_SIZE);
    
    printf("Launching quantization kernel: grid=(%d), block=(%d)\n", grid.x, block.x);
    
    invoke_kernel<typename GEMM::quantize_w8a8_act_kernel>
        <<<grid, block>>>(d_input, d_output, d_scales, K);
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Quantization failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("Quantization completed successfully!\n");
        
        // Check scales
        std::vector<GEMM::packed_ascale_t> h_scales(scales_size / sizeof(GEMM::packed_ascale_t));
        cudaMemcpy(h_scales.data(), d_scales, scales_size, cudaMemcpyDeviceToHost);
        
        printf("Sample scales: ");
        for (int i = 0; i < std::min(5, (int)h_scales.size()); i++) {
            printf("%.4f ", float(h_scales[i].data[0].x));
        }
        printf("\n");
    }
    
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_scales);
}

// Test GEMM
void test_w8a8_gemm() {
    using GEMM = GEMM_W8A8<GEMMConfig_W8A8>;
    using half_t = typename GEMM::half_t;
    
    printf("\n=== Testing W8A8 GEMM ===\n");
    
    const int M = 256;
    const int N = 128;
    const int K = 512;
    
    printf("GEMM dimensions: M=%d, N=%d, K=%d\n", M, N, K);
    
    // Allocate memory
    GEMM::packed_act_t *d_act;
    GEMM::packed_wgt_t *d_wgt;
    GEMM::packed_ascale_t *d_ascales;
    GEMM::packed_wscale_t *d_wscales;
    half_t *d_out;
    
    size_t act_size = (M / GEMM::BLOCK_M) * (K / GEMM::WARP_K) * 
                      GEMM::NUM_WARPS * GEMM::WARP_M_TILES * GEMM::WARP_SIZE * 
                      sizeof(GEMM::packed_act_t);
    size_t wgt_size = (N / GEMM::BLOCK_N) * (K / GEMM::WARP_K) * 
                      GEMM::WARP_N_TILES * GEMM::WARP_SIZE * 
                      sizeof(GEMM::packed_wgt_t);
    size_t ascales_size = (M / GEMM::BLOCK_M) * (K / GEMM::WARP_K) * 
                          GEMM::NUM_WARPS * GEMM::ASCALES_NUM_PACKS * 
                          GEMM::ASCALES_VALID_LANES * sizeof(GEMM::packed_ascale_t);
    size_t wscales_size = (N / GEMM::BLOCK_N) * (K / GEMM::WARP_K) * 
                          GEMM::WSCALES_NUM_PACKS * GEMM::WSCALES_VALID_LANES * 
                          sizeof(GEMM::packed_wscale_t);
    size_t out_size = M * N * sizeof(half_t);
    
    cudaMalloc(&d_act, act_size);
    cudaMalloc(&d_wgt, wgt_size);
    cudaMalloc(&d_ascales, ascales_size);
    cudaMalloc(&d_wscales, wscales_size);
    cudaMalloc(&d_out, out_size);
    
    // Initialize with test pattern
    cudaMemset(d_act, 1, act_size);
    cudaMemset(d_wgt, 1, wgt_size);
    
    // Set scales to 1.0
    std::vector<GEMM::packed_ascale_t> h_ascales(ascales_size / sizeof(GEMM::packed_ascale_t));
    std::vector<GEMM::packed_wscale_t> h_wscales(wscales_size / sizeof(GEMM::packed_wscale_t));
    
    for (auto &s : h_ascales) {
        for (int i = 0; i < GEMM::ASCALES_PACK_SIZE / 2; i++) {
            s.data[i] = typename GEMM::half2_t(1.0f, 1.0f);
        }
    }
    for (auto &s : h_wscales) {
        for (int i = 0; i < GEMM::WSCALES_PACK_SIZE / 2; i++) {
            s.data[i] = typename GEMM::half2_t(1.0f, 1.0f);
        }
    }
    
    cudaMemcpy(d_ascales, h_ascales.data(), ascales_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wscales, h_wscales.data(), wscales_size, cudaMemcpyHostToDevice);
    
    // Launch GEMM
    using Epilogue = typename GEMM::EpilogueDefault;
    
    dim3 grid(M / GEMM::BLOCK_M, N / GEMM::BLOCK_N);
    dim3 block(GEMM::WARP_SIZE * GEMM::NUM_WARPS);
    
    printf("Launching GEMM kernel: grid=(%d,%d), block=(%d)\n", grid.x, grid.y, block.x);
    
    typename Epilogue::Arguments epilogue_args{
        .out = d_out,
        .actualM = M,
        .actualN = N,
    };
    
    invoke_kernel<typename GEMM::template gemm_w8a8_kernel<Epilogue>>
        <<<grid, block>>>(d_act, d_wgt, d_ascales, d_wscales, 
                         M, N, K, epilogue_args, false, false);
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: GEMM failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("GEMM completed successfully!\n");
        
        // Check output
        std::vector<half_t> h_out(M * N);
        cudaMemcpy(h_out.data(), d_out, out_size, cudaMemcpyDeviceToHost);
        
        printf("Sample output: ");
        for (int i = 0; i < std::min(10, M * N); i++) {
            printf("%.2f ", float(h_out[i]));
        }
        printf("\n");
    }
    
    cudaFree(d_act);
    cudaFree(d_wgt);
    cudaFree(d_ascales);
    cudaFree(d_wscales);
    cudaFree(d_out);
}

// Run all tests
void test_w8a8_full() {
    printf("\n");
    printf("========================================\n");
    printf("W8A8 GEMM Implementation Test Suite\n");
    printf("(Based on W4A4 Design Pattern)\n");
    printf("========================================\n");
    
    test_w8a8_mma();
    test_w8a8_quantize();
    test_w8a8_gemm();
    
    printf("\n");
    printf("========================================\n");
    printf("All W8A8 tests completed!\n");
    printf("========================================\n");
    printf("\n");
}

}; // namespace nunchaku::kernels
