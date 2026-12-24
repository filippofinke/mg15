#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;

struct GemmArgs { uint N; uint K; uint T; uint ldy; uint epi; float f0; float f1; uint gps; };

struct MmDesc {
    int m, n, k;
    bool transpose_left, transpose_right, relaxed_precision;
    int mode;
};

extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_i4_f32(thread MmDesc& desc, thread void* left, int left_desc,
                                                              thread void* right, int right_desc,
                                                              thread void* dst, int threads);
extern "C" __attribute__((section("air.externally_defined"))) thread void*
__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(int op, MmDesc desc, thread void* st, uint16_t i,
                                                                    int lt, int rt, int dt);
extern "C" __attribute__((section("air.externally_defined"))) bool
__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(int op, MmDesc desc, thread void* st, uint16_t i,
                                                                 int lt, int rt, int dt, int threads);
extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(int op, MmDesc desc, const thread void* st, uint16_t i,
                                                               thread void* coords, int ct, int threads,
                                                               int lt, int rt, int dt);
extern "C" __attribute__((section("air.externally_defined"))) size_t
__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(int op, MmDesc desc, int lt, int rt, int dt, int threads);
constant constexpr int DT_F16 = 0x10000010, DT_I4 = 0x20000004, DT_F32 = 0x10000020, DT_U16 = 16;

template <int NT, int MT, int SG, int PER>
kernel void gemm6(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                  device const half* Xq [[buffer(2)]], device const float* xsc [[buffer(3)]],
                  device const float* xgs [[buffer(4)]], device float* Y [[buffer(5)]],
                  constant GemmArgs& a [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint3 ngrid [[threadgroups_per_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    static_assert(PER * SG * 32 >= NT * MT, "result capacity below the tile size");
    constexpr int NTH = SG * 32;
    const uint t0 = tg.x * NT, r0 = tg.y * MT;
    const uint G = a.K / 256;
    const bool split = ngrid.z > 1;
    const uint g_beg = tg.z * a.gps, g_end = min(G, g_beg + a.gps);
    auto X = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)Xq, dextents<int32_t, 2>(a.K, a.T));
    MmDesc desc = {NT, MT, 256, false, true, false, 0};
    float st[PER];
    float acc[PER];
    for (int i = 0; i < PER; i++) acc[i] = 0.0f;
    for (uint g = g_beg; g < g_end; g++) {
        auto xs = X.slice(g * 256, t0);
        auto wt = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar*)W + ((ulong)((r0 >> 7) * G + g) << 14) + ((r0 & 127) << 7), dextents<int32_t, 2>(256, MT));
        __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_i4_f32(desc, (thread void*)&xs, 2, (thread void*)&wt, 2, st, NTH);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, desc, st, i, DT_F16, DT_I4, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, desc, st, i, c, DT_U16, NTH, DT_F16, DT_I4, DT_F32);
            uint r = min(r0 + c[0], a.N - 1), t = min(t0 + c[1], a.T - 1);
            half2 sp = S[(ulong)r * G + g];
            float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, desc, st, i, DT_F16, DT_I4, DT_F32);
            acc[i] += float(sp.x) * (v + (float(sp.y) + 8.0f) * xgs[t * G + g]);
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) {
        if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, desc, st, i, DT_F16, DT_I4, DT_F32, NTH)) continue;
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, desc, st, i, c, DT_U16, NTH, DT_F16, DT_I4, DT_F32);
        uint r = r0 + c[0], t = t0 + c[1];
        if (t >= a.T || r >= a.N) continue;
        float v = acc[i] * xsc[t];
        if (split) {
            Y[((ulong)tg.z * a.T + t) * a.N + r] = v;
            continue;
        }
        if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
        Y[(ulong)t * a.ldy + r] = v;
    }
}

template <int NT, int MT, int SG>
kernel void gemm6_cap(device uint* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    MmDesc desc = {NT, MT, 256, false, true, false, 0};
    if (tid == 0) out[0] = (uint)__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(2, desc, DT_F16, DT_I4, DT_F32, SG * 32) / 4;
}

#define GEMM6_INST(NT, MT, SG, PER) \
template [[host_name("gemm6_t" #NT "_r" #MT "_s" #SG)]] kernel void gemm6<NT, MT, SG, PER>( \
    device const uchar*, device const half2*, device const half*, device const float*, device const float*, \
    device float*, constant GemmArgs&, uint3, uint3, uint); \
template [[host_name("gemm6_cap_t" #NT "_r" #MT "_s" #SG)]] kernel void gemm6_cap<NT, MT, SG>(device uint*, uint);
GEMM6_INST(16, 64, 4, 8)
GEMM6_INST(16, 64, 8, 8)
GEMM6_INST(16, 128, 4, 16)
GEMM6_INST(16, 128, 8, 8)
GEMM6_INST(32, 64, 4, 16)
GEMM6_INST(32, 128, 4, 32)
GEMM6_INST(32, 128, 8, 16)
GEMM6_INST(64, 64, 4, 32)
GEMM6_INST(64, 128, 4, 64)
GEMM6_INST(64, 128, 8, 32)

extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_i8_tg_i8_i32(thread MmDesc& desc, thread void* left, thread void* right,
                                                          int right_desc, thread void* dst, int threads);
constant constexpr int DT_I8 = 0x20000008, DT_I32 = 0x20000020;
constant constexpr int P8_NT = 16, P8_MT = 64, P8_KC = 32, P8_BK = 128, P8_STRIDE = 144, P8_CAP = 32;

static inline uint p8_token(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
static inline uint p8_col(uint lane) { return 4 * ((lane & 1) | ((lane >> 2) & 2)); }

template <int SG, int HALF>
kernel void gemm8(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                  device const uchar* Xq [[buffer(2)]], device const float* xsc [[buffer(3)]],
                  device const int* xgs [[buffer(4)]], device float* Y [[buffer(5)]],
                  constant GemmArgs& a [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint3 ngrid [[threadgroups_per_grid]],
                  uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P8_MT * (P8_BK / 32) % (32 * SG) == 0, "the weight unpack does not divide evenly over the threads");
    const uint t0 = (tg.x * SG + sgi) * P8_NT, r0 = tg.y * P8_MT;
    const bool live = t0 < a.T;
    const uint G = a.K / 256;
    const bool split = HALF == 0 && ngrid.z > 1;
    const uint g_beg = HALF == 0 ? tg.z * a.gps : 0, g_end = HALF == 0 ? min(G, g_beg + a.gps) : G;
    MmDesc desc = {P8_NT, P8_MT, P8_KC, false, true, false, 1};
    threadgroup uint4 stage[2][P8_MT * P8_STRIDE / 16];
    int8_t la[P8_NT * P8_KC / 32];
    int st[P8_CAP];
    float acc[P8_CAP];
    #pragma clang loop unroll(full)
    for (int i = 0; i < P8_CAP; i++) {
        acc[i] = 0.0f;
        *(thread int*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, desc, st, i, DT_I8, DT_I8, DT_I32) = 0;
    }
    device const uint2* top = (device const uint2*)(Xq + (ulong)(t0 + p8_token(lane)) * a.K + 2 * p8_col(lane));
    device const uint2* bot = (device const uint2*)(Xq + (ulong)(t0 + p8_token(lane) + 8) * a.K + 2 * p8_col(lane));
    uint chunk = 0;
    for (uint g = g_beg; g < g_end; g++) {
        device const uchar* wp = W + ((ulong)((r0 >> 7) * G + g) << 14) + ((r0 & 127) << 7);
        for (int kb = 0; kb < 256; kb += P8_BK, chunk++) {
            threadgroup uint4* sp = stage[chunk & 1];
            #pragma clang loop unroll(full)
            for (uint it = 0; it < P8_MT * (P8_BK / 32) / (32 * SG); it++) {
                const uint w = tid + it * 32 * SG;
                const uint row = w / (P8_BK / 32), j = w % (P8_BK / 32);
                const uint4 x = *(device const uint4*)(wp + row * 128 + kb / 2 + j * 16) ^ 0x88888888u;
                threadgroup uint4* d = sp + (row * P8_STRIDE + j * 32) / 16;
                d[0] = x & 0x0f0f0f0fu;
                d[1] = (x >> 4) & 0x0f0f0f0fu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!live) continue;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < P8_BK; kk += P8_KC) {
                const uint kbase = (g * 256 + kb + kk) / 8;
                const uint2 xt = top[kbase], xb = bot[kbase];
                const char4 t0v = as_type<char4>(xt.x), t1v = as_type<char4>(xt.y);
                const char4 b0v = as_type<char4>(xb.x), b1v = as_type<char4>(xb.y);
                const int8_t v[16] = {t0v[0], t0v[2], t1v[0], t1v[2], b0v[0], b0v[2], b1v[0], b1v[2],
                                      t0v[1], t0v[3], t1v[1], t1v[3], b0v[1], b0v[3], b1v[1], b1v[3]};
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16; i++)
                    *(thread int8_t*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(0, desc, la, i, DT_I8, DT_I8, DT_I32) = v[i];
                auto wt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
                    (threadgroup int8_t*)sp + kk, dextents<int32_t, 2>(P8_KC, P8_MT), array<int32_t, 2>{1, P8_STRIDE});
                __tensorops_impl_matmul2d_op_run_cooperative_i8_tg_i8_i32(desc, la, (thread void*)&wt, 2, st, 32);
            }
        }
        if (!live) continue;
        #pragma clang loop unroll(full)
        for (int i = 0; i < P8_CAP; i++) {
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, desc, st, i, c, DT_U16, 32, DT_I8, DT_I8, DT_I32);
            const uint r = HALF == 0 ? min(r0 + c[0], a.N - 1) : r0 + c[0], t = HALF == 0 ? min(t0 + c[1], a.T - 1) : t0 + c[1];
            const half2 sc = S[r * G + g];
            thread int* p = (thread int*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, desc, st, i, DT_I8, DT_I8, DT_I32);
            acc[i] += float(sc.x) * (float(*p) + float(sc.y) * float(xgs[t * G + g]));
            *p = 0;
        }
    }
    if (!live) return;
    #pragma clang loop unroll(full)
    for (int i = 0; i < P8_CAP; i++) {
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, desc, st, i, c, DT_U16, 32, DT_I8, DT_I8, DT_I32);
        const uint r = r0 + c[0], t = t0 + c[1];
        if (t >= a.T || r >= a.N) continue;
        float v = acc[i] * xsc[t];
        if (HALF == 1) {
            ((device half*)Y)[(ulong)t * a.ldy + r] = half(clamp(v, -65504.0f, 65504.0f));
            continue;
        }
        if (HALF == 2) {
            Y[(ulong)t * a.ldy + r] = v;
            continue;
        }
        if (split) {
            Y[((ulong)tg.z * a.T + t) * a.N + r] = v;
            continue;
        }
        if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
        Y[(ulong)t * a.ldy + r] = v;
    }
}

kernel void gemm8_check(device uint* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    MmDesc desc = {P8_NT, P8_MT, P8_KC, false, true, false, 1};
    int8_t la[P8_NT * P8_KC / 32];
    bool ok = __tensorops_impl_matmul2d_op_cooperative_tensor_data_size(0, desc, DT_I8, DT_I8, DT_I32, 32) == sizeof(la) &&
              __tensorops_impl_matmul2d_op_cooperative_tensor_data_size(2, desc, DT_I8, DT_I8, DT_I32, 32) == P8_CAP * 4;
    for (int i = 0; i < 16; i++) {
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(0, desc, la, i, c, DT_U16, 32, DT_I8, DT_I8, DT_I32);
        ok = ok && __tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(0, desc, la, i, DT_I8, DT_I8, DT_I32, 32) &&
             c[0] == 16 * ((i >> 3) & 1) + p8_col(lane) + (i & 3) && c[1] == p8_token(lane) + 8 * ((i >> 2) & 1);
    }
    out[lane] = ok ? 1 : 0;
}

template [[host_name("gemm8_s4")]] kernel void gemm8<4, 0>(
    device const uchar*, device const half2*, device const uchar*, device const float*, device const int*,
    device float*, constant GemmArgs&, uint3, uint3, uint, uint, uint);
template [[host_name("gemm8_s4_h")]] kernel void gemm8<4, 1>(
    device const uchar*, device const half2*, device const uchar*, device const float*, device const int*,
    device float*, constant GemmArgs&, uint3, uint3, uint, uint, uint);
template [[host_name("gemm8_s4_p")]] kernel void gemm8<4, 2>(
    device const uchar*, device const half2*, device const uchar*, device const float*, device const int*,
    device float*, constant GemmArgs&, uint3, uint3, uint, uint, uint);

extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(thread MmDesc& desc, thread void* left, int left_desc,
                                                               thread void* right, int right_desc,
                                                               thread void* dst, int threads);

struct AmArgs {
    uint rows; uint rows_pad; uint cols; uint ncols; uint sbase; uint cap; uint pos0; uint window;
    uint heads; uint kv_heads; uint nsplit; uint split; float scale; uint skip;
};

extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_dv_f16_f32(thread MmDesc& desc, thread void* left, int left_desc,
                                                               thread void* right, int right_desc,
                                                               thread void* dst, int threads);

inline int akey(float v) { int b = as_type<int>(v); return b >= 0 ? b : b ^ 0x7fffffff; }
inline float aunkey(int k) { return as_type<float>(k >= 0 ? k : k ^ 0x7fffffff); }

template <int MB, int NB, int SG, int PER>
kernel void attn_f(device const half* Qh [[buffer(0)]], device const half* Kc [[buffer(1)]],
                   device const half* Vc [[buffer(2)]], device float* part [[buffer(3)]],
                   constant AmArgs& a [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    static_assert(PER * SG * 32 >= MB * NB && PER * SG * 32 >= MB * 128, "result capacity below the tile size");
    static_assert(SG * 32 >= MB, "fewer threads than rows");
    constexpr uint D = 128;
    constexpr int NTH = SG * 32;
    constexpr int NONE = -2147483647 - 1;
    constexpr uint G = 16;
    threadgroup half P[MB * NB];
    threadgroup atomic_int top[MB];
    threadgroup float2 fac[MB];
    threadgroup float stepv[MB];
    const uint kh = tg.z, row0 = tg.y * MB;
    MmDesc da = {MB, NB, 128, false, true, false, 0};
    MmDesc db = {MB, 128, NB, false, false, false, 0};
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)Qh + ((ulong)kh * a.rows_pad + row0) * D, dextents<int32_t, 2>(128, MB));
    auto pt = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(NB, MB));
    float st[PER];
    float so[PER];
    float acc[PER];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) acc[i] = 0.0f;
    float ref = -1.0e30f, rsum = 0.0f;
    const uint pos_lo = a.pos0 + row0 / G, pos_hi = a.pos0 + (min(row0 + MB, a.rows) - 1) / G;
    const uint lo_t = (a.window > 0 && pos_lo + 1 > a.window) ? pos_lo + 1 - a.window : 0;
    if (tid < MB) atomic_store_explicit(&top[tid], NONE, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c0 = 0; c0 < a.ncols; c0 += NB) {
        if (a.sbase + c0 > pos_hi || a.sbase + c0 + NB <= lo_t) continue;
        const ulong at = ((ulong)kh * a.cap + (a.sbase + c0) % a.cap) * D;
        auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)Kc + at, dextents<int32_t, 2>(128, NB));
        auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)Vc + at, dextents<int32_t, 2>(128, NB));
        __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(da, (thread void*)&qt, 2, (thread void*)&kt, 2, st, NTH);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, da, st, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, da, st, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            const uint row = row0 + c[1], pos = a.pos0 + row / G, col = a.sbase + c0 + c[0];
            const uint lo = (a.window > 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
            const float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, da, st, i, DT_F16, DT_F16, DT_F32);
            if (row < a.rows && col >= lo && col <= pos) atomic_fetch_max_explicit(&top[c[1]], akey(v * a.scale), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MB) {
            const int best = atomic_load_explicit(&top[tid], memory_order_relaxed);
            atomic_store_explicit(&top[tid], NONE, memory_order_relaxed);
            if (best == NONE) {
                fac[tid] = float2(1.0f, 0.0f);
                stepv[tid] = 0.0f;
            } else {
                const float step = ceil(aunkey(best) * 1.44269504f);
                const float nr = max(ref, step);
                fac[tid] = float2(ldexp(1.0f, int(max(ref - nr, -120.0f))), ldexp(1.0f, int(max(step - nr, -120.0f))));
                stepv[tid] = step;
                ref = nr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, da, st, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, da, st, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            const uint row = row0 + c[1], pos = a.pos0 + row / G, col = a.sbase + c0 + c[0];
            const uint lo = (a.window > 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
            const float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, da, st, i, DT_F16, DT_F16, DT_F32);
            P[c[1] * NB + c[0]] = (row < a.rows && col >= lo && col <= pos) ? half(exp(min(v * a.scale - stepv[c[1]] * 0.693147181f, 0.0f))) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        __tensorops_impl_matmul2d_op_run_cooperative_tg_f16_dv_f16_f32(db, (thread void*)&pt, 2, (thread void*)&vt, 2, so, NTH);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, db, so, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, db, so, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            const float2 f = fac[c[1]];
            acc[i] = acc[i] * f.x + *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, db, so, i, DT_F16, DT_F16, DT_F32) * f.y;
        }
        if (tid < MB) {
            threadgroup half4* p4 = (threadgroup half4*)(P + tid * NB);
            float4 s4 = 0.0f;
            for (int j = 0; j < NB / 4; j++) s4 += float4(p4[j]);
            const float2 f = fac[tid];
            rsum = rsum * f.x + (s4.x + s4.y + s4.z + s4.w) * f.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) {
        if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, db, so, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, db, so, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
        const uint row = row0 + c[1];
        if (row >= a.rows || c[0] >= D) continue;
        const uint bi = row / G, h = kh * G + row % G;
        part[(((ulong)bi * a.heads + h) * a.nsplit + a.split) * (D + 2) + c[0]] = acc[i];
    }
    if (tid < MB && row0 + tid < a.rows) {
        const uint row = row0 + tid, bi = row / G, h = kh * G + row % G;
        device float* out = part + (((ulong)bi * a.heads + h) * a.nsplit + a.split) * (D + 2);
        out[D] = ref * 0.693147181f;
        out[D + 1] = rsum;
    }
}

template [[host_name("attn_f")]] kernel void attn_f<32, 128, 4, 32>(
    device const half*, device const half*, device const half*, device float*, constant AmArgs&, uint3, uint);
