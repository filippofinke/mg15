#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;

struct MmDesc {
    int m, n, k;
    bool transpose_left, transpose_right, relaxed_precision;
    int mode;
};

extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(thread MmDesc& desc, thread void* left, int left_desc,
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
extern "C" __attribute__((section("air.externally_defined"))) void
__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_dv_f16_f32(thread MmDesc& desc, thread void* left, int left_desc,
                                                               thread void* right, int right_desc,
                                                               thread void* dst, int threads);
constant constexpr int DT_F16 = 0x10000010, DT_F32 = 0x10000020, DT_U16 = 16;

inline float vgelu(float x) {
    float z = fabs(x) * 0.70710678118f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float tail = p * exp(-z * z);
    return 0.5f * x * (x < 0.0f ? tail : 2.0f - tail);
}

struct VGemmArgs {
    uint R; uint K; uint T;
    uint ldw; uint ldx; uint ldy;
    uint wz; uint xz; uint yz; uint sz;
    uint epi;
    float acc_scale; float out_scale;
};

constant constexpr uint V_GELU = 1, V_HALF = 2, V_ADD = 4, V_TSCALE = 8, V_BIAS = 16;

inline int vkey(float v) { int b = as_type<int>(v); return b >= 0 ? b : b ^ 0x7fffffff; }
inline float vunkey(int k) { return as_type<float>(k >= 0 ? k : k ^ 0x7fffffff); }

template <int NT, int MT, int SG, int PER>
kernel void vgemm_m(device const half* W [[buffer(0)]], device const half* X [[buffer(1)]],
                    device float* Y [[buffer(2)]], device const float* bias [[buffer(3)]],
                    device float* tscale [[buffer(4)]], constant VGemmArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]]) {
    static_assert(PER * SG * 32 >= NT * MT, "result capacity below the tile size");
    constexpr int NTH = SG * 32;
    const uint t0 = tg.x * NT, r0 = tg.y * MT;
    MmDesc desc = {NT, MT, int(a.K), false, true, false, 0};
    auto lt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)X + (ulong)tg.z * a.xz + (ulong)t0 * a.ldx, dextents<int32_t, 2>(a.K, NT),
        array<int32_t, 2>{1, int(a.ldx)});
    auto rt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)W + (ulong)tg.z * a.wz + (ulong)r0 * a.ldw, dextents<int32_t, 2>(a.K, MT),
        array<int32_t, 2>{1, int(a.ldw)});
    float st[PER];
    __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(desc, (thread void*)&lt, 2, (thread void*)&rt, 2, st, NTH);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) {
        if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, desc, st, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, desc, st, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
        const uint rr = r0 + c[0], tt = t0 + c[1];
        if (tt >= a.T || rr >= a.R) continue;
        float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, desc, st, i, DT_F16, DT_F16, DT_F32);
        v *= a.acc_scale;
        if (a.epi & V_TSCALE) v *= tscale[(ulong)tg.z * a.sz + tt];
        if (a.epi & V_BIAS) v += bias[rr];
        if (a.epi & V_GELU) v = vgelu(v);
        v *= a.out_scale;
        ulong o = (ulong)tg.z * a.yz + (ulong)tt * a.ldy + rr;
        if (a.epi & V_HALF) ((device half*)Y)[o] = half(clamp(v, -65000.0f, 65000.0f));
        else if (a.epi & V_ADD) Y[o] += v;
        else Y[o] = v;
    }
}

template <int NT, int MT, int SG>
kernel void vgemm_m_cap(device uint* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    MmDesc desc = {NT, MT, 1536, false, true, false, 0};
    if (tid == 0) out[0] = (uint)__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(2, desc, DT_F16, DT_F16, DT_F32, SG * 32) / 4;
}

#define VGEMM_M_INST(NT, MT, SG, PER) \
template [[host_name("vgemm_m_t" #NT "_r" #MT "_s" #SG)]] kernel void vgemm_m<NT, MT, SG, PER>( \
    device const half*, device const half*, device float*, device const float*, device float*, \
    constant VGemmArgs&, uint3); \
template [[host_name("vgemm_m_cap_t" #NT "_r" #MT "_s" #SG)]] kernel void vgemm_m_cap<NT, MT, SG>(device uint*, uint);
VGEMM_M_INST(16, 32, 4, 8)
VGEMM_M_INST(32, 32, 4, 8)
VGEMM_M_INST(16, 128, 4, 16)
VGEMM_M_INST(128, 64, 4, 64)

struct VAttnArgs { uint n; uint first; uint nk; uint ldo; };

template <int MB, int SG, int PS, int PO>
kernel void vattn(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                  device const half* V [[buffer(2)]], device half* AO [[buffer(3)]],
                  constant VAttnArgs& a [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int NTH = SG * 32;
    constexpr int NB = 128, D = 96;
    static_assert(PS * NTH >= MB * NB && PO * NTH >= MB * D, "result capacity below the tile size");
    static_assert(NTH >= MB, "fewer threads than rows");
    threadgroup half P[MB * NB];
    threadgroup atomic_int top[MB];
    threadgroup float2 fac[MB];
    threadgroup float stepv[MB];
    threadgroup float rs[MB];
    const uint head = tg.y, row0 = tg.x * MB;
    MmDesc da = {MB, NB, D, false, true, false, 0};
    MmDesc db = {MB, D, NB, false, false, false, 0};
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)Q + ((ulong)head * a.n + a.first + row0) * D, dextents<int32_t, 2>(D, MB));
    auto pt = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(NB, MB));
    float st[PS];
    float so[PO];
    float acc[PO];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PO; i++) acc[i] = 0.0f;
    float ref = -1.0e30f, rsum = 0.0f;
    if (tid < MB) atomic_store_explicit(&top[tid], -2147483647 - 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c0 = 0; c0 < a.nk; c0 += NB) {
        const ulong at = ((ulong)head * a.n + a.first + c0) * D;
        auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)K + at, dextents<int32_t, 2>(D, NB));
        auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)V + at, dextents<int32_t, 2>(D, NB));
        __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(da, (thread void*)&qt, 2, (thread void*)&kt, 2, st, NTH);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PS; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, da, st, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, da, st, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            if (c0 + c[0] >= a.nk) continue;
            float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, da, st, i, DT_F16, DT_F16, DT_F32);
            atomic_fetch_max_explicit(&top[c[1]], vkey(v), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MB) {
            float step = ceil(vunkey(atomic_load_explicit(&top[tid], memory_order_relaxed)) * 1.44269504f);
            atomic_store_explicit(&top[tid], -2147483647 - 1, memory_order_relaxed);
            float nr = max(ref, step);
            fac[tid] = float2(ldexp(1.0f, int(max(ref - nr, -120.0f))), ldexp(1.0f, int(max(step - nr, -120.0f))));
            stepv[tid] = step;
            ref = nr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PS; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, da, st, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, da, st, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            float v = *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, da, st, i, DT_F16, DT_F16, DT_F32);
            P[c[1] * NB + c[0]] = c0 + c[0] < a.nk ? half(exp(min(v - stepv[c[1]] * 0.693147181f, 0.0f))) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        __tensorops_impl_matmul2d_op_run_cooperative_tg_f16_dv_f16_f32(db, (thread void*)&pt, 2, (thread void*)&vt, 2, so, NTH);
        #pragma clang loop unroll(full)
        for (int i = 0; i < PO; i++) {
            if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, db, so, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
            ushort c[2];
            __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, db, so, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
            float2 f = fac[c[1]];
            acc[i] = acc[i] * f.x + *(thread float*)__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(2, db, so, i, DT_F16, DT_F16, DT_F32) * f.y;
        }
        if (tid < MB) {
            threadgroup half4* p4 = (threadgroup half4*)(P + tid * NB);
            float4 s4 = 0.0f;
            for (int j = 0; j < NB / 4; j++) s4 += float4(p4[j]);
            float2 f = fac[tid];
            rsum = rsum * f.x + (s4.x + s4.y + s4.z + s4.w) * f.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < MB) rs[tid] = 1.0f / rsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PO; i++) {
        if (!__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(2, db, so, i, DT_F16, DT_F16, DT_F32, NTH)) continue;
        ushort c[2];
        __tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(2, db, so, i, c, DT_U16, NTH, DT_F16, DT_F16, DT_F32);
        const uint row = row0 + c[1];
        if (row >= a.nk || c[0] >= D) continue;
        AO[(ulong)(a.first + row) * a.ldo + head * D + c[0]] = half(clamp(acc[i] * rs[c[1]], -65000.0f, 65000.0f));
    }
}

template <int MB, int SG>
kernel void vattn_cap(device uint* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    MmDesc da = {MB, 128, 96, false, true, false, 0};
    MmDesc db = {MB, 96, 128, false, false, false, 0};
    if (tid == 0) {
        out[0] = (uint)__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(2, da, DT_F16, DT_F16, DT_F32, SG * 32) / 4;
        out[1] = (uint)__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(2, db, DT_F16, DT_F16, DT_F32, SG * 32) / 4;
    }
}

#define VATTN_INST(MB, SG, PS, PO) \
template [[host_name("vattn_b" #MB)]] kernel void vattn<MB, SG, PS, PO>( \
    device const half*, device const half*, device const half*, device half*, constant VAttnArgs&, uint3, uint); \
template [[host_name("vattn_cap_b" #MB)]] kernel void vattn_cap<MB, SG>(device uint*, uint);
VATTN_INST(32, 4, 32, 24)
VATTN_INST(64, 4, 64, 48)
