#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

__global__ void bw_read(const uint4* __restrict__ p, size_t n4, float* out, int reps) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = tid; i < n4; i += stride) {
            uint4 v;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0xdeadbeefu) out[tid] = 1.f;
}

int main() {
    const size_t bytes = (size_t)1536 * 1024 * 1024;  // 1.5 GiB
    uint4* d; float* o;
    cudaMalloc(&d, bytes); cudaMemset(d, 1, bytes);
    cudaMalloc(&o, (size_t)65536 * 4);
    size_t n4 = bytes / 16;
    int grids[] = {128, 256, 640, 1280, 6400, 40000};
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int gi = 0; gi < 6; gi++) {
        int G = grids[gi];
        // warm
        bw_read<<<G, 128>>>(d, n4, o, 1);
        cudaDeviceSynchronize();
        int reps = 4;
        cudaEventRecord(a);
        bw_read<<<G, 128>>>(d, n4, o, reps);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        printf("grid %5d threads 128: %.1f GB/s (%.3f ms per pass)\n", G,
               (double)bytes * reps / (ms * 1e6), ms / reps);
    }
    return 0;
}
