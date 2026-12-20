#include <metal_stdlib>
using namespace metal;

inline float vsum(float v, threadgroup float* sh, uint tid, uint nthreads) {
    v = simd_sum(v);
    uint sgi = tid / 32, lane = tid % 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sgi] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (nthreads + 31) / 32;
    float t = (lane < nsg) ? sh[lane] : 0.0f;
    return simd_sum(t);
}

inline float vmaxr(float v, threadgroup float* sh, uint tid, uint nthreads) {
    v = simd_max(v);
    uint sgi = tid / 32, lane = tid % 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sgi] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (nthreads + 31) / 32;
    float t = (lane < nsg) ? sh[lane] : -3.0e38f;
    return simd_max(t);
}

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

template <int NT, int MT>
kernel void vgemm(device const half* W [[buffer(0)]], device const half* X [[buffer(1)]],
                  device float* Y [[buffer(2)]], device const float* bias [[buffer(3)]],
                  device const float* tscale [[buffer(4)]], constant VGemmArgs& a [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]],
                  uint sgi [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int RA = MT / 32;
    threadgroup float Cs[MT * NT];
    const uint t0 = tg.x * NT, r0 = tg.y * MT;
    device const half* w = W + (ulong)tg.z * a.wz + (ulong)(r0 + sgi * 8 * RA) * a.ldw;
    device const half* x = X + (ulong)tg.z * a.xz + (ulong)t0 * a.ldx;
    simdgroup_float8x8 acc[RA][NT / 8];
    for (int i = 0; i < RA; i++)
        for (int j = 0; j < NT / 8; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < a.K; k += 8) {
        simdgroup_half8x8 am[RA];
        for (int i = 0; i < RA; i++) simdgroup_load(am[i], w + (ulong)(i * 8) * a.ldw + k, a.ldw);
        for (int j = 0; j < NT / 8; j++) {
            simdgroup_half8x8 b;
            simdgroup_load(b, x + (ulong)(j * 8) * a.ldx + k, a.ldx, ulong2(0, 0), true);
            for (int i = 0; i < RA; i++) simdgroup_multiply_accumulate(acc[i][j], am[i], b, acc[i][j]);
        }
    }
    for (int i = 0; i < RA; i++)
        for (int j = 0; j < NT / 8; j++)
            simdgroup_store(acc[i][j], Cs + (sgi * 8 * RA + i * 8) * NT + j * 8, NT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < MT * NT; i += 128) {
        uint rr = r0 + i / NT, tt = t0 + i % NT;
        if (tt >= a.T || rr >= a.R) continue;
        float v = Cs[i] * a.acc_scale;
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

#define VGEMM_INST(NT, MT) \
template [[host_name("vgemm_t" #NT "_r" #MT)]] kernel void vgemm<NT, MT>( \
    device const half*, device const half*, device float*, device const float*, device const float*, \
    constant VGemmArgs&, uint3, uint, uint);
VGEMM_INST(16, 32)
VGEMM_INST(32, 32)
VGEMM_INST(16, 128)
VGEMM_INST(32, 128)

struct VNormArgs { uint H; float eps; uint half_out; };

kernel void vlayernorm(device const float* X [[buffer(0)]], device const float* w [[buffer(1)]],
                       device const float* b [[buffer(2)]], device float* Y [[buffer(3)]],
                       constant VNormArgs& a [[buffer(4)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float* x = X + (ulong)t * a.H;
    float s = 0;
    for (uint i = tid; i < a.H; i += nt) s += x[i];
    float mean = vsum(s, sh, tid, nt) / float(a.H);
    float v = 0;
    for (uint i = tid; i < a.H; i += nt) {
        float d = x[i] - mean;
        v += d * d;
    }
    float inv = 1.0f / sqrt(vsum(v, sh, tid, nt) / float(a.H) + a.eps);
    for (uint i = tid; i < a.H; i += nt) {
        float y = (x[i] - mean) * inv * w[i] + b[i];
        ulong o = (ulong)t * a.H + i;
        if (a.half_out) ((device half*)Y)[o] = half(y);
        else Y[o] = y;
    }
}

struct VRopeArgs { uint N; float scale; };

kernel void vrope(device const float* QKV [[buffer(0)]], device const float* cs [[buffer(1)]],
                  device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* Vt [[buffer(4)]],
                  constant VRopeArgs& a [[buffer(5)]], uint3 gid [[thread_position_in_grid]]) {
    uint j = gid.x, h = gid.y, t = gid.z;
    device const float* q = QKV + (ulong)t * 4608 + h * 96;
    float c = cs[(ulong)t * 96 + j], s = cs[(ulong)t * 96 + 48 + j];
    float q0 = q[j], q1 = q[j + 48];
    float k0 = q[1536 + j], k1 = q[1536 + j + 48];
    ulong o = ((ulong)h * a.N + t) * 96;
    Q[o + j] = half((q0 * c - q1 * s) * a.scale);
    Q[o + j + 48] = half((q1 * c + q0 * s) * a.scale);
    K[o + j] = half(k0 * c - k1 * s);
    K[o + j + 48] = half(k1 * c + k0 * s);
    ulong vo = (ulong)h * 96 * a.N;
    Vt[vo + (ulong)j * a.N + t] = half(q[3072 + j]);
    Vt[vo + (ulong)(j + 48) * a.N + t] = half(q[3072 + j + 48]);
}

struct VSoftArgs { uint Nk; uint Nk8; uint sz; uint tile; };

kernel void vsoftmax(device const float* S [[buffer(0)]], device half* P [[buffer(1)]],
                     device float* inv [[buffer(2)]], constant VSoftArgs& a [[buffer(3)]],
                     device const float* top [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float fac[128];
    const uint nt = tpg.x;
    ulong row = ((ulong)tg.y * a.sz + tg.x) * a.Nk8;
    device const float* s = S + row;
    device half* p = P + row;
    device const half* s16 = (device const half*)S + row;
    const uint tiles = a.tile ? (a.Nk + a.tile - 1) / a.tile : 0;
    device const float* off = top + ((ulong)tg.y * a.sz + tg.x) * tiles;
    float m = -3.0e38f;
    if (a.tile) { for (uint k = tid; k < tiles; k += nt) m = max(m, off[k]); }
    else { for (uint k = tid; k < a.Nk; k += nt) m = max(m, s[k]); }
    m = vmaxr(m, sh, tid, nt);
    if (tid < tiles) fac[tid] = ldexp(1.0f, int(max(off[tid] - m, -100.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint k = tid; k < a.Nk; k += nt) {
        half e = a.tile ? half(float(s16[k]) * fac[k / a.tile]) : half(exp(s[k] - m));
        p[k] = e;
        sum += float(e);
    }
    for (uint k = a.Nk + tid; k < a.Nk8; k += nt) p[k] = 0.0h;
    sum = vsum(sum, sh, tid, nt);
    if (tid == 0) inv[(ulong)tg.y * a.sz + tg.x] = 1.0f / sum;
}

kernel void vmerge(device const half* XN [[buffer(0)]], device const uint* src [[buffer(1)]],
                   device half* out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, m = gid.y;
    if (d >= 1536) return;
    for (uint s = 0; s < 4; s++) out[(ulong)m * 6144 + d * 4 + s] = XN[(ulong)src[m * 4 + s] * 1536 + d];
}
