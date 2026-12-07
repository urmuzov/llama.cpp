#include "dsv4-vis-mask.cuh"
#include "convert.cuh"

#define CUDA_DSV4_VIS_MASK_BLOCK_SIZE 256

// grid.x: rows, grid.y: tiles of the row; each thread writes 8 cells (16 or 32 bytes)
template <typename T, bool vec>
static __global__ void dsv4_vis_mask_kernel(
        const int32_t * __restrict__ n_vis, T * __restrict__ dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t s0, const int64_t s1, const int64_t s2,
        const int64_t d1, const int64_t d2, const int64_t d3,
        const int32_t block) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const int32_t nv = n_vis[i1*s0 + i2*s1 + i3*s2];
    T * row = dst + i1*d1 + i2*d2 + i3*d3;

    const int64_t pin = block > 0 && nv > 0 ? (nv - 1)/block : -1;

    const T v_vis  = ggml_cuda_cast<T>(0.0f);
    const T v_hide = block == 0 ? ggml_cuda_cast<T>(-INFINITY) : ggml_cuda_cast<T>(0.0f);
    const T v_pin  = ggml_cuda_cast<T>(sizeof(T) == 2 ? 65504.0f : 1e30f);

    const int64_t c0 = ((int64_t) blockIdx.y*blockDim.x + threadIdx.x)*8;
    if (c0 >= n_kv) {
        return;
    }

    __align__(16) T vals[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int64_t c = c0 + k;
        vals[k] = block == 0 ? (c < nv ? v_vis : v_hide) : (c == pin ? v_pin : v_hide);
    }

    if (vec && c0 + 8 <= n_kv) {
        if constexpr (sizeof(T) == 2) {
            *(int4 *) (row + c0) = *(const int4 *) vals;
        } else {
            ((int4 *) (row + c0))[0] = ((const int4 *) vals)[0];
            ((int4 *) (row + c0))[1] = ((const int4 *) vals)[1];
        }
    } else {
        for (int k = 0; k < 8 && c0 + k < n_kv; ++k) {
            row[c0 + k] = vals[k];
        }
    }
}

template <typename T>
static void dsv4_vis_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int32_t block = ggml_get_op_params_i32(dst, 0);
    const int64_t n_kv  = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && dst->nb[2] % sizeof(T) == 0 && dst->nb[3] % sizeof(T) == 0);

    const bool vec = dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_tiles = (n_kv + 8*CUDA_DSV4_VIS_MASK_BLOCK_SIZE - 1)/(8*CUDA_DSV4_VIS_MASK_BLOCK_SIZE);
    GGML_ASSERT(n_tiles <= 65535);

    const dim3 block_dims(CUDA_DSV4_VIS_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), n_tiles, 1);

    const size_t si = sizeof(int32_t);

    if (vec) {
        dsv4_vis_mask_kernel<T, true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const int32_t *) src0->data, (T *) dst->data, n_kv, dst->ne[1], dst->ne[2],
            src0->nb[0]/si, src0->nb[1]/si, src0->nb[2]/si,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T), block);
    } else {
        dsv4_vis_mask_kernel<T, false><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const int32_t *) src0->data, (T *) dst->data, n_kv, dst->ne[1], dst->ne[2],
            src0->nb[0]/si, src0->nb[1]/si, src0->nb[2]/si,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T), block);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_dsv4_vis_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            dsv4_vis_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            dsv4_vis_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one block per row: copy the window part, fill the compressed part with -inf, then open the visible picks
static __global__ void dsv4_sparse_mask_kernel(
        const half * __restrict__ raw, const int32_t * __restrict__ top_k, const int32_t * __restrict__ n_vis, half * __restrict__ dst,
        const int64_t n_raw, const int64_t n_all, const int64_t n_top,
        const int64_t s_raw, const int64_t s_top, const int64_t s_vis, const int64_t s_dst, const bool vec) {
    const int64_t i = blockIdx.x;
    const half  * r = raw   + i*s_raw;
    const int32_t * t = top_k + i*s_top;
    half * d = dst + i*s_dst;
    const half ninf = __float2half(-INFINITY);

    if (vec && n_raw % 8 == 0) {
        for (int64_t c = threadIdx.x*8; c < n_raw; c += blockDim.x*8) {
            *(int4 *) (d + c) = *(const int4 *) (r + c);
        }
        __align__(16) half v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = ninf;
        }
        const int4 vi = *(const int4 *) v;
        int64_t c0 = n_raw + threadIdx.x*8;
        for (; c0 + 8 <= n_all; c0 += blockDim.x*8) {
            *(int4 *) (d + c0) = vi;
        }
        // tail
        for (int64_t c = n_all - (n_all - n_raw) % 8 + threadIdx.x; c < n_all && (n_all - n_raw) % 8 != 0; c += blockDim.x) {
            if (c >= n_raw) {
                d[c] = ninf;
            }
        }
    } else {
        for (int64_t c = threadIdx.x; c < n_all; c += blockDim.x) {
            d[c] = c < n_raw ? r[c] : ninf;
        }
    }
    __syncthreads();

    const int32_t nv = n_vis[i*s_vis];
    for (int64_t k = threadIdx.x; k < n_top; k += blockDim.x) {
        const int32_t p = t[k];
        if (p >= 0 && p < nv && n_raw + p < n_all) {
            d[n_raw + p] = __float2half(0.0f);
        }
    }
}

void ggml_cuda_op_dsv4_sparse_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * raw   = dst->src[0];
    const ggml_tensor * top_k = dst->src[1];
    const ggml_tensor * n_vis = dst->src[2];

    const bool vec = raw->nb[1] % 16 == 0 && dst->nb[1] % 16 == 0 && (uintptr_t) raw->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0 &&
        (dst->ne[0] - raw->ne[0]) >= 0;
    // the -inf fill starts at n_raw: keep the 16-byte stores aligned
    const bool vec_ok = vec && raw->ne[0] % 8 == 0;

    dsv4_sparse_mask_kernel<<<dst->ne[1], 256, 0, ctx.stream()>>>(
        (const half *) raw->data, (const int32_t *) top_k->data, (const int32_t *) n_vis->data, (half *) dst->data,
        raw->ne[0], dst->ne[0], top_k->ne[0],
        raw->nb[1]/sizeof(half), top_k->nb[1]/sizeof(int32_t), n_vis->nb[0]/sizeof(int32_t), dst->nb[1]/sizeof(half), vec_ok);
    CUDA_CHECK(cudaGetLastError());
}
