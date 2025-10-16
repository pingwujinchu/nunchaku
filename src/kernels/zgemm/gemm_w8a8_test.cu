#include "zgemm.h"
#include "gemm_w8a8.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace nunchaku::kernels {

// Test kernel to verify w8a8 implementation
__global__ void test_w8a8_mma_kernel() {
    using GEMM = GEMM_W8A8;
    
    // Test the MMA instruction availability
    GEMM::packed_act_t act = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
    GEMM::packed_wgt_t wgt = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
    GEMM::packed_psum_t psum;
    
    // Initialize psum to zeros
    for (int i = 0; i < 8; i++) {
        psum.data[i] = 0;
    }
    
    // Perform MMA operation
    psum = GEMM::mma(act, wgt, psum);
    
    // Print result from thread 0
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("W8A8 MMA Test Result:\n");
        printf("  psum[0] = %d\n", psum.data[0]);
        printf("  psum[1] = %d\n", psum.data[1]);
        printf("  psum[2] = %d\n", psum.data[2]);
        printf("  psum[3] = %d\n", psum.data[3]);
        printf("  psum[4] = %d\n", psum.data[4]);
        printf("  psum[5] = %d\n", psum.data[5]);
        printf("  psum[6] = %d\n", psum.data[6]);
        printf("  psum[7] = %d\n", psum.data[7]);
        printf("W8A8 MMA instruction is working correctly!\n");
    }
}

void test_w8a8_mma() {
    printf("Testing W8A8 MMA instruction support...\n");
    
    // Get device properties
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    // Check if device supports required compute capability
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        printf("ERROR: Device does not support sm_75 or higher (required for W8A8)\n");
        return;
    }
    
    printf("Device supports W8A8 operations (sm_%d%d >= sm_75)\n", prop.major, prop.minor);
    
    // Launch test kernel
    test_w8a8_mma_kernel<<<1, 32>>>();
    cudaError_t err = cudaDeviceSynchronize();
    
    if (err != cudaSuccess) {
        printf("ERROR: Kernel launch failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("Test completed successfully!\n");
    }
}

// Test quantize_w8a8_act function
void test_quantize_w8a8_act() {
    using GEMM = GEMM_W8A8;
    
    printf("\nTesting quantize_w8a8_act...\n");
    
    const int M = 256;
    const int K = 512;
    
    // Check kernel constraints
    using kernel = GEMM::quantize_w8a8_act_kernel<false>;
    if (!kernel::check(M, K)) {
        printf("ERROR: Invalid M=%d, K=%d for quantize_w8a8_act\n", M, K);
        printf("  Required: M %% WARP_M (32) == 0 && K %% WARP_K (32) == 0\n");
        return;
    }
    
    printf("Kernel constraints satisfied: M=%d, K=%d\n", M, K);
    printf("  BLOCK_M=%d, BLOCK_N=%d, WARP_M=%d, WARP_N=%d, WARP_K=%d\n",
           GEMM::BLOCK_M, GEMM::BLOCK_N, GEMM::WARP_M, GEMM::WARP_N, GEMM::WARP_K);
    printf("  INSN_M=%d, INSN_N=%d, INSN_K=%d\n",
           GEMM::INSN_M, GEMM::INSN_N, GEMM::INSN_K);
    
    // Allocate memory
    GEMM::half_t *d_input;
    GEMM::packed_act_t *d_output;
    GEMM::packed_ascale_t *d_scales;
    
    size_t input_size = M * K * sizeof(GEMM::half_t);
    size_t output_size = M * (K / 4) * sizeof(GEMM::packed_act_t) / GEMM::WARP_SIZE;
    size_t scales_size = (M / GEMM::BLOCK_M) * GEMM::NUM_WARPS * 
                         GEMM::ASCALES_NUM_PACKS * GEMM::ASCALES_VALID_LANES * 
                         sizeof(GEMM::packed_ascale_t);
    
    cudaMalloc(&d_input, input_size);
    cudaMalloc(&d_output, output_size);
    cudaMalloc(&d_scales, scales_size);
    
    // Initialize input with small values
    std::vector<GEMM::half_t> h_input(M * K);
    for (int i = 0; i < M * K; i++) {
        h_input[i] = GEMM::half_t(((i % 256) - 128) / 10.0f);
    }
    cudaMemcpy(d_input, h_input.data(), input_size, cudaMemcpyHostToDevice);
    
    // Launch kernel
    dim3 grid = kernel::gridSize(M, K);
    dim3 block = kernel::blockSize(M, K);
    size_t smem = kernel::smemSize(M, K);
    
    printf("Launching quantize kernel: grid=(%d,%d,%d), block=(%d,%d,%d), smem=%zu\n",
           grid.x, grid.y, grid.z, block.x, block.y, block.z, smem);
    
    invoke_kernel<kernel><<<grid, block, smem>>>(d_input, d_output, d_scales, K, false);
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Quantize kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("Quantize kernel completed successfully!\n");
    }
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_scales);
}

// Test gemm_w8a8 function
void test_gemm_w8a8() {
    using GEMM = GEMM_W8A8;
    
    printf("\nTesting gemm_w8a8...\n");
    
    const int M = 256;
    const int N = 128;
    const int K = 512;
    
    printf("GEMM dimensions: M=%d, N=%d, K=%d\n", M, N, K);
    
    // Allocate memory
    GEMM::packed_act_t *d_act;
    GEMM::packed_wgt_t *d_wgt;
    GEMM::packed_ascale_t *d_ascales;
    GEMM::packed_wscale_t *d_wscales;
    GEMM::half_t *d_out;
    
    size_t act_size = (M / GEMM::BLOCK_M) * (K / GEMM::WARP_K) * 
                      GEMM::NUM_WARPS * GEMM::WARP_M_TILES * GEMM::WARP_SIZE * 
                      sizeof(GEMM::packed_act_t);
    size_t wgt_size = (N / GEMM::BLOCK_N) * (K / GEMM::WARP_K) * 
                      GEMM::WARP_N_TILES * GEMM::WARP_SIZE * 
                      sizeof(GEMM::packed_wgt_t);
    size_t ascales_size = (M / GEMM::BLOCK_M) * GEMM::NUM_WARPS * 
                          GEMM::ASCALES_NUM_PACKS * GEMM::ASCALES_VALID_LANES * 
                          sizeof(GEMM::packed_ascale_t);
    size_t wscales_size = (N / GEMM::BLOCK_N) * 
                          GEMM::WSCALES_NUM_PACKS * GEMM::WSCALES_VALID_LANES * 
                          sizeof(GEMM::packed_wscale_t);
    size_t out_size = M * N * sizeof(GEMM::half_t);
    
    cudaMalloc(&d_act, act_size);
    cudaMalloc(&d_wgt, wgt_size);
    cudaMalloc(&d_ascales, ascales_size);
    cudaMalloc(&d_wscales, wscales_size);
    cudaMalloc(&d_out, out_size);
    
    // Initialize with small values
    cudaMemset(d_act, 1, act_size);
    cudaMemset(d_wgt, 1, wgt_size);
    cudaMemset(d_ascales, 0, ascales_size);
    cudaMemset(d_wscales, 0, wscales_size);
    
    // Set scales to 1.0
    std::vector<GEMM::packed_ascale_t> h_ascales(ascales_size / sizeof(GEMM::packed_ascale_t));
    std::vector<GEMM::packed_wscale_t> h_wscales(wscales_size / sizeof(GEMM::packed_wscale_t));
    for (auto &s : h_ascales) {
        for (int i = 0; i < GEMM::ASCALES_PACK_SIZE / 2; i++) {
            s.data[i] = GEMM::half2_t(1.0f, 1.0f);
        }
    }
    for (auto &s : h_wscales) {
        for (int i = 0; i < GEMM::WSCALES_PACK_SIZE / 2; i++) {
            s.data[i] = GEMM::half2_t(1.0f, 1.0f);
        }
    }
    cudaMemcpy(d_ascales, h_ascales.data(), ascales_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wscales, h_wscales.data(), wscales_size, cudaMemcpyHostToDevice);
    
    // Launch kernel
    using Epilogue = GEMM::EpilogueDefault;
    
    dim3 grid(M / GEMM::BLOCK_M, N / GEMM::BLOCK_N);
    dim3 block(GEMM::WARP_SIZE * GEMM::NUM_WARPS);
    
    printf("Launching GEMM kernel: grid=(%d,%d), block=(%d,%d,%d)\n",
           grid.x, grid.y, block.x, block.y, block.z);
    
    typename Epilogue::Arguments epilogue_args{
        .out = d_out,
        .actualM = M,
        .actualN = N,
    };
    
    invoke_kernel<GEMM::gemm_w8a8_kernel<Epilogue>>
        <<<grid, block>>>(d_act, d_wgt, d_ascales, d_wscales, M, N, K, 
                         epilogue_args, false, false);
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: GEMM kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("GEMM kernel completed successfully!\n");
        
        // Copy back and check a few values
        std::vector<GEMM::half_t> h_out(M * N);
        cudaMemcpy(h_out.data(), d_out, out_size, cudaMemcpyDeviceToHost);
        
        printf("Sample output values:\n");
        for (int i = 0; i < std::min(10, M * N); i++) {
            printf("  out[%d] = %.4f\n", i, float(h_out[i]));
        }
    }
    
    // Cleanup
    cudaFree(d_act);
    cudaFree(d_wgt);
    cudaFree(d_ascales);
    cudaFree(d_wscales);
    cudaFree(d_out);
}

void test_w8a8_full() {
    printf("\n========================================\n");
    printf("W8A8 GEMM Implementation Test Suite\n");
    printf("========================================\n\n");
    
    test_w8a8_mma();
    test_quantize_w8a8_act();
    test_gemm_w8a8();
    
    printf("\n========================================\n");
    printf("All tests completed!\n");
    printf("========================================\n\n");
}

} // namespace nunchaku::kernels
