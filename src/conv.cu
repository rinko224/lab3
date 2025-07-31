#include "conv.cuh"

#define a(_n, _x, _y, _c) a[(_n) * H * W * C + (_x) * W * C + (_y) * C + (_c)]
#define w(_k, _x, _y, _c) w[(_k) * R * S * C + (_x) * S * C + (_y) * C + (_c)]
#define b(_n, _x, _y, _k) b[(_n) * H * W * K + (_x) * W * K + (_y) * K + (_k)]

static constexpr int BLOCK = 16;

// INT8
template <>
KernelConfig get_kernel_config<int8_t>() {
    KernelConfig config;
    config.grid = dim3((H + BLOCK- 1) / BLOCK, (W + BLOCK - 1) / BLOCK, N);
    config.block = dim3(BLOCK, BLOCK);
    config.shared_memory_size = 0;  // Use default shared memory size
    return config;
}

template <>
__global__ void conv2d_cuda_kernel<int8_t, int>(const int8_t *__restrict__ a, const int8_t *__restrict__ w, int8_t *__restrict__ b)
{
    const int C_tile = 16;

    const int i_out = blockIdx.x * blockDim.x + threadIdx.x;
    const int j_out = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.z;

    

    const int index_x = threadIdx.x;
    const int index_y = threadIdx.y;

    const int tile_h = BLOCK + R;
    const int tile_w = BLOCK + S;

    int result_acc[128] = {0};

    __shared__ alignas(4) int8_t tile_a_shared[BLOCK + R][BLOCK + S][C_tile];
    __shared__ alignas(4) int8_t tile_w_shared[2][R][S][C_tile];

    for (int c_base = 0; c_base < C; c_base += C_tile) {
        for (int i = index_x; i < tile_h; i += BLOCK) {
            for (int j = index_y; j < tile_w; j += BLOCK) {
                for (int c = 0; c < C_tile; ++c) {
                    int x = blockIdx.x * BLOCK - R / 2 + i;
                    int y = blockIdx.y * BLOCK - S / 2 + j;
                    int c_idx = c_base + c;
                    if (x >= 0 && x < H && y >= 0 && y < W && c_idx < C) {
                        tile_a_shared[i][j][c] = a(n,x,y,c_idx);
                    } else {
                        tile_a_shared[i][j][c] = 0;
                    }
                }
            }
        }

        __syncthreads();

        int thisrun = 0;
        int nextrun = 1;

        if(index_y == 0){
            for (int r = 0; r < R; ++r) {
                for (int s = 0; s < S; ++s) {
                    for (int c = index_x; c < C_tile; c += BLOCK) {
                        int c_idx = c_base + c;
                        if (c_idx < C) {
                            tile_w_shared[thisrun][r][s][c] = w(0,r,s,c_idx);
                        } else {
                            tile_w_shared[thisrun][r][s][c] = 0;
                        }
                    }
                }
            }
        }//第一次加载
        
        __syncthreads();

        for (int k = 0; k < K; ++k) {
            if(index_y == 0 && k < K - 1){
                for (int r = 0; r < R; ++r) {
                    for (int s = 0; s < S; ++s) {
                        for (int c = index_x; c < C_tile; c += BLOCK) {
                            int c_idx = c_base + c;
                            if (c_idx < C) {
                                tile_w_shared[nextrun][r][s][c] = w(k+1,r,s,c_idx);
                            } else {
                                tile_w_shared[nextrun][r][s][c] = 0;
                            }
                        }
                    }
                }
            }

            for (int r = 0; r < R; ++r) {
                for (int s = 0; s < S; ++s) {
                    #pragma unroll
                    for (int c = 0; c < C_tile; c += 4) {
                        int32_t a_packed = *reinterpret_cast<const int32_t*>(&tile_a_shared[index_x + r][index_y + s][c]);
                        int32_t w_packed = *reinterpret_cast<const int32_t*>(&tile_w_shared[thisrun][r][s][c]);
                        result_acc[k] = __dp4a(a_packed, w_packed, result_acc[k]);
                    }
                }
            }
            __syncthreads();
            thisrun ^= 1;
            nextrun ^= 1;
        }
    }
    if (i_out < H && j_out < W){
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            b(n,i_out,j_out,k) = static_cast<int8_t>(result_acc[k]);
        }
    }
}

// HALF
template <>
KernelConfig get_kernel_config<half_t>() {
    KernelConfig config;
    config.grid = dim3((H + BLOCK - 1) / BLOCK, (W + BLOCK - 1) / BLOCK);
    config.block = dim3(BLOCK, BLOCK);
    config.shared_memory_size = 0;  // Use default shared memory size
    return config;
}

template <>
__global__ void conv2d_cuda_kernel<half_t, float>(const half_t *__restrict__ a, const half_t *__restrict__ w,
                                                  half_t *__restrict__ b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < size && j < size) {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                int result = 0;
                for (int c = 0; c < C; ++c) {
                    int x = i - R / 2, y = j - S / 2;
                    for (int r = 0; r < R; ++r) {
                        for (int s = 0; s < S; ++s) {
                            if (!(x < 0 || x >= size || y < 0 || y >= size)) {
                                result += static_cast<int>(a(n, x, y, c)) * static_cast<int>(w(k, r, s, c));
                            }
                            y++;
                        }
                        x++;
                        y -= S;
                    }
                }
                b(n, i, j, k) = static_cast<half_t>(result);
            }
        }
    }
}
