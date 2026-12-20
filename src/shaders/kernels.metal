
#include <metal_stdlib>
using namespace metal;

inline float dot8(uint u, float4 xa, float4 xb) {
    u ^= 0x88888888u;
    float4 lo = float4(as_type<uchar4>(u & 0x0F0F0F0Fu));
    float4 hi = float4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
    return dot(lo, float4(xa.x, xa.z, xb.x, xb.z)) + dot(hi, float4(xa.y, xa.w, xb.y, xb.w));
}

struct MvArgs {
    uint N;
    uint K;
    uint B;
    uint ldx;
    uint ldy;
    uint aux;
    float f0;
    float f1;
};

template <int R, int MAXB, int EPI>
kernel void mv_q4(device const uchar*  W    [[buffer(0)]],
                  device const half2*  S    [[buffer(1)]],
                  device const float*  X    [[buffer(2)]],
                  device float*        Y    [[buffer(3)]],
                  constant MvArgs&     a    [[buffer(4)]],
                  uint tg   [[threadgroup_position_in_grid]],
                  uint sg   [[simdgroup_index_in_threadgroup]],
                  uint nsg  [[simdgroups_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint nrows_out = (EPI == 1) ? a.aux : a.N;
    const uint row0 = (tg * nsg + sg) * R;
    if (row0 >= nrows_out) return;
    const uint G = a.K / 256;
    const uint sub = lane >> 3, ci = lane & 7;
    constexpr int RL = R / 4;
    constexpr int NR = (EPI == 1) ? 2 * RL : RL;

    uint rows[NR];
    device const uchar* base[NR];
    for (int i = 0; i < RL; i++) {
        uint rr = min(row0 + sub + 4 * i, nrows_out - 1);
        rows[i] = rr;
        if (EPI == 1) rows[RL + i] = rr + a.aux;
    }
    for (int i = 0; i < NR; i++)
        base[i] = W + ((ulong)(rows[i] >> 7) * G << 14) + ((rows[i] & 127) << 7) + (ci << 4);
    float acc[NR][MAXB];
    for (int r = 0; r < NR; r++) for (int b = 0; b < MAXB; b++) acc[r][b] = 0.0f;

    for (uint g = 0; g < G; g++) {
        uint4 w[NR];
        half2 sp[NR];
        for (int r = 0; r < NR; r++) {
            w[r] = *((device const uint4*)(base[r] + ((ulong)g << 14)));
            sp[r] = S[rows[r] * G + g];
        }
        for (int b = 0; b < MAXB; b++) {
            if (b >= (int)a.B) break;
            device const float4* xp = (device const float4*)(X + b * a.ldx + g * 256 + ci * 32);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, float4(1.0f));
            for (int r = 0; r < NR; r++) {
                float d = dot8(w[r].x, x0, x1) + dot8(w[r].y, x2, x3) + dot8(w[r].z, x4, x5) + dot8(w[r].w, x6, x7);
                float sc = float(sp[r].x);
                acc[r][b] += sc * d + (sc * float(sp[r].y)) * xs;
            }
        }
    }
    for (int i = 0; i < RL; i++) {
        uint row = row0 + sub + 4 * i;
        for (int b = 0; b < MAXB; b++) {
            if (b >= (int)a.B) break;
            float v = acc[i][b];
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
            if (EPI == 1) {
                float u = acc[RL + i][b];
                u += simd_shuffle_xor(u, 1); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4);
                v = v / (1.0f + exp(-v)) * u;
            } else if (EPI == 2) {
                v = a.f1 * precise::tanh(v * a.f0 / a.f1);
            }
            if (ci == 0 && row < nrows_out) Y[b * a.ldy + row] = v;
        }
    }
}

#define MV_INST(R, MB, E) \
template [[host_name("mv_q4_r" #R "_b" #MB "_e" #E)]] kernel void mv_q4<R, MB, E>( \
    device const uchar*, device const half2*, device const float*, device float*, constant MvArgs&, uint, uint, uint, uint);
#define MV_INST3(R, MB) MV_INST(R, MB, 0) MV_INST(R, MB, 1) MV_INST(R, MB, 2)
MV_INST3(4, 1)
MV_INST3(8, 1)
MV_INST3(16, 1)
MV_INST3(4, 2)
MV_INST3(8, 2)
MV_INST3(4, 4)
MV_INST3(8, 4)
MV_INST3(4, 8)

inline float tg_sum(float v, threadgroup float* sh, uint tid, uint nthreads) {
    v = simd_sum(v);
    uint sgi = tid / 32, lane = tid % 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sgi] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (nthreads + 31) / 32;
    float t = (lane < nsg) ? sh[lane] : 0.0f;
    return simd_sum(t);
}

struct EmbArgs { uint H; float eps; };

kernel void embed_q4(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                     device const uint* toks [[buffer(2)]], device float* X [[buffer(3)]],
                     constant EmbArgs& a [[buffer(4)]],
                     uint tok_i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    uint t = toks[tok_i];
    device const uchar* row = W + (ulong)t * (a.H / 2);
    device const half2* srow = S + (ulong)t * (a.H / 256);
    device float* x = X + tok_i * a.H;
    float ss = 0;
    for (uint i = tid; i < a.H; i += nt) {
        uchar byte = row[i >> 1] ^ 0x88;
        float q = float((i & 1) ? (byte >> 4) : (byte & 15));
        half2 sp = srow[i >> 8];
        float v = (q + float(sp.y)) * float(sp.x);
        x[i] = v;
        ss += v * v;
    }
    if (a.eps < 0.0f) return;
    ss = tg_sum(ss, sh, tid, nt);
    float inv = 1.0f / sqrt(ss / float(a.H) + a.eps);
    for (uint i = tid; i < a.H; i += nt) x[i] *= inv;
}

struct NormArgs { uint H; float eps; };

kernel void rmsnorm(device const float* X [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* Y [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                    uint ti [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float* x = X + ti * a.H;
    device float* y = Y + ti * a.H;
    float ss = 0;
    for (uint i = tid; i < a.H; i += nt) ss += x[i] * x[i];
    ss = tg_sum(ss, sh, tid, nt);
    float inv = 1.0f / sqrt(ss / float(a.H) + a.eps);
    for (uint i = tid; i < a.H; i += nt) y[i] = x[i] * inv * w[i];
}

struct ResArgs { uint H; float s; float eps_post; float eps_next; };

kernel void residual_norm(device const float* Yin [[buffer(0)]], device const float* v [[buffer(1)]],
                          device const float* w_post [[buffer(2)]], device float* X [[buffer(3)]],
                          device const float* w_next [[buffer(4)]], device float* XN [[buffer(5)]],
                          constant ResArgs& a [[buffer(6)]],
                          uint ti [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float* y = Yin + ti * a.H;
    device float* x = X + ti * a.H;
    device float* xn = XN + ti * a.H;
    float vy = 0, yy = 0;
    for (uint i = tid; i < a.H; i += nt) { float yi = y[i]; vy += v[i] * yi; yy += yi * yi; }
    vy = tg_sum(vy, sh, tid, nt);
    yy = tg_sum(yy, sh, tid, nt);
    float c = a.s * vy;
    float ss = 0;
    for (uint i = tid; i < a.H; i += nt) { float yi = y[i] - c * v[i]; ss += yi * yi; }
    ss = tg_sum(ss, sh, tid, nt);
    float inv = 1.0f / sqrt(ss / float(a.H) + a.eps_post);
    float xx = 0;
    for (uint i = tid; i < a.H; i += nt) {
        float yi = y[i] - c * v[i];
        float xi = x[i] + yi * inv * w_post[i];
        x[i] = xi;
        xx += xi * xi;
    }
    xx = tg_sum(xx, sh, tid, nt);
    float inv2 = 1.0f / sqrt(xx / float(a.H) + a.eps_next);
    for (uint i = tid; i < a.H; i += nt) xn[i] = x[i] * inv2 * w_next[i];
}

struct QkvArgs {
    uint heads; uint kv_heads; uint qkvg_ld; uint pos0; uint cap; uint rope; float eps; float qscale; uint has_w;
    uint qh_rows;
};

kernel void qkv_prep(device const float* QKVG [[buffer(0)]], device float* Q [[buffer(1)]],
                     device half* Kc [[buffer(2)]], device half* Vc [[buffer(3)]],
                     device const float* inv_freq [[buffer(4)]], constant QkvArgs& a [[buffer(5)]],
                     device const float* qw [[buffer(6)]], device const float* kw [[buffer(7)]],
                     device half* Qh [[buffer(8)]],
                     uint2 gid [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    const uint D = 128;
    uint h = gid.x, b = gid.y;
    uint pos = a.pos0 + b;
    device const float* row = QKVG + b * a.qkvg_ld;
    uint qd = a.heads * D, kd = a.kv_heads * D;
    if (h >= a.heads + a.kv_heads) {
        uint kh = h - a.heads - a.kv_heads;
        device const float* src = row + qd + kd + kh * D;
        device half* dst = Vc + ((ulong)kh * a.cap + pos % a.cap) * D;
        dst[i] = half(src[i]);
        dst[i + 64] = half(src[i + 64]);
        return;
    }
    bool isq = h < a.heads;
    device const float* src = isq ? row + h * D : row + qd + (h - a.heads) * D;
    float x0 = src[i], x1 = src[i + 64];
    float ss = tg_sum(x0 * x0 + x1 * x1, sh, i, 64);
    float inv = 1.0f / sqrt(ss / float(D) + a.eps);
    x0 *= inv; x1 *= inv;
    if (a.has_w) {
        device const float* nw = isq ? qw : kw;
        x0 *= nw[i]; x1 *= nw[i + 64];
    }
    if (isq) { x0 *= a.qscale; x1 *= a.qscale; }
    if (a.rope) {
        float ang = float(pos) * inv_freq[i];
        float c = precise::cos(ang), s = precise::sin(ang);
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        x0 = r0; x1 = r1;
    }
    if (isq) {
        device float* dst = Q + (b * a.heads + h) * D;
        dst[i] = x0; dst[i + 64] = x1;
        if (a.qh_rows > 0) {
            const uint G = a.heads / a.kv_heads;
            device half* dh = Qh + ((ulong)(h / G) * a.qh_rows + b * G + h % G) * D;
            dh[i] = half(x0); dh[i + 64] = half(x1);
        }
    } else {
        uint kh = h - a.heads;
        device half* dst = Kc + ((ulong)kh * a.cap + pos % a.cap) * D;
        dst[i] = half(x0); dst[i + 64] = half(x1);
    }
}

struct AttnArgs {
    uint heads; uint kv_heads; uint pos0; uint cap; uint window; uint chunk; uint nsplit; float scale;
    uint qkvg_ld; uint gate_off; uint kv_end;
};

constant constexpr uint ATT_CHUNK = 1024;

kernel void attn_decode(device const float* Q [[buffer(0)]], device const half* Kc [[buffer(1)]],
                        device const half* Vc [[buffer(2)]], device float* part [[buffer(3)]],
                        constant AttnArgs& a [[buffer(4)]],
                        uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sc[ATT_CHUNK];
    threadgroup float sh[32];
    threadgroup float4 qsh[128 / 4];
    threadgroup float4 red[8][32];
    const uint D = 128, NT = 256;
    uint h = gid.x, split = gid.y, b = gid.z;
    uint pos = a.pos0 + b;
    uint lo = (a.window > 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    uint hi = a.kv_end > 0 ? a.kv_end : pos + 1;
    uint beg = lo + split * a.chunk;
    device float* out = part + (((ulong)b * a.heads + h) * a.nsplit + split) * (D + 2);
    if (beg >= hi) {
        if (tid < D) out[tid] = 0.0f;
        if (tid == 0) { out[D] = -INFINITY; out[D + 1] = 0.0f; }
        return;
    }
    uint end = min(hi, beg + a.chunk);
    uint n = end - beg;
    uint kh = h / (a.heads / a.kv_heads);
    device const float4* q4 = (device const float4*)(Q + (b * a.heads + h) * D);
    device const half* Kh = Kc + (ulong)kh * a.cap * D;
    device const half* Vh = Vc + (ulong)kh * a.cap * D;

    if (tid < D / 4) qsh[tid] = q4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = tid; j < n; j += NT) {
        uint p = beg + j;
        device const half4* k4 = (device const half4*)(Kh + (ulong)(p % a.cap) * D);
        float s = 0;
        for (uint d = 0; d < D / 4; d++) s += dot(qsh[d], float4(k4[d]));
        s *= a.scale;
        sc[j] = s;
        mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (tid % 32 == 0) sh[tid / 32] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = sh[0];
    for (uint i = 1; i < NT / 32; i++) mx = max(mx, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0;
    for (uint j = tid; j < n; j += NT) { float e = exp(sc[j] - mx); sc[j] = e; l += e; }
    l = tg_sum(l, sh, tid, NT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dg = tid % 32, kg = tid / 32;
    float4 o = 0;
    for (uint j = kg; j < n; j += 8) {
        uint p = beg + j;
        float4 vv = float4(((device const half4*)(Vh + (ulong)(p % a.cap) * D))[dg]);
        o += sc[j] * vv;
    }
    red[kg][dg] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kg == 0) {
        float4 t = red[0][dg];
        for (uint i = 1; i < 8; i++) t += red[i][dg];
        ((device float4*)out)[dg] = t;
        if (dg == 0) { out[D] = mx; out[D + 1] = l; }
    }
}

kernel void attn_combine(device const float* part [[buffer(0)]], device const float* QKVG [[buffer(1)]],
                         device float* O [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint D = 128;
    uint h = gid.x, b = gid.y;
    device const float* p = part + ((ulong)b * a.heads + h) * a.nsplit * (D + 2);
    float M = -INFINITY;
    for (uint s = 0; s < a.nsplit; s++) M = max(M, p[s * (D + 2) + D]);
    float L = 0, o = 0;
    for (uint s = 0; s < a.nsplit; s++) {
        float m = p[s * (D + 2) + D];
        if (m == -INFINITY) continue;
        float w = exp(m - M);
        L += w * p[s * (D + 2) + D + 1];
        o += w * p[s * (D + 2) + d];
    }
    float gate = 1.0f;
    if (a.gate_off > 0) gate = 1.0f / (1.0f + exp(-QKVG[b * a.qkvg_ld + a.gate_off + h * D + d]));
    O[(b * a.heads + h) * D + d] = (o / L) * gate;
}

kernel void residual_norm_q8(device const float* Yin [[buffer(0)]], device const float* v [[buffer(1)]],
                             device const float* w_post [[buffer(2)]], device float* X [[buffer(3)]],
                             device const float* w_next [[buffer(4)]], device char* Xq [[buffer(5)]],
                             constant ResArgs& a [[buffer(6)]], device float* xsc [[buffer(7)]],
                             device int* xgs [[buffer(8)]],
                             uint ti [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float* y = Yin + ti * a.H;
    device float* x = X + ti * a.H;
    float vy = 0, yy = 0;
    for (uint i = tid; i < a.H; i += nt) { float yi = y[i]; vy += v[i] * yi; yy += yi * yi; }
    vy = tg_sum(vy, sh, tid, nt);
    yy = tg_sum(yy, sh, tid, nt);
    float c = a.s * vy;
    float ss = 0;
    for (uint i = tid; i < a.H; i += nt) { float yi = y[i] - c * v[i]; ss += yi * yi; }
    ss = tg_sum(ss, sh, tid, nt);
    float inv = 1.0f / sqrt(ss / float(a.H) + a.eps_post);
    float xx = 0;
    for (uint i = tid; i < a.H; i += nt) {
        float yi = y[i] - c * v[i];
        float xi = x[i] + yi * inv * w_post[i];
        x[i] = xi;
        xx += xi * xi;
    }
    xx = tg_sum(xx, sh, tid, nt);
    float inv2 = 1.0f / sqrt(xx / float(a.H) + a.eps_next);
    float m = 0;
    for (uint i = tid; i < a.H; i += nt) m = max(m, fabs(x[i] * inv2 * w_next[i]));
    m = simd_max(m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid % 32 == 0) sh[tid / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = sh[0];
    for (uint i = 1; i < nt / 32; i++) m = max(m, sh[i]);
    float sc = float(half(max(m / 127.0f, 5.9604645e-8f)));
    float qinv = 1.0f / sc;
    uint G = a.H / 256;
    device char* q = Xq + (ulong)ti * a.H;
    uint sg = tid / 32, lane = tid % 32, nsg = nt / 32;
    for (uint g = sg; g < G; g += nsg) {
        int s = 0;
        for (uint j = lane; j < 256; j += 32) {
            uint i = g * 256 + j;
            float xn = x[i] * inv2 * w_next[i];
            int qi = int(clamp(rint(xn * qinv), -127.0f, 127.0f));
            q[i] = char(qi);
            s += qi;
        }
        s = simd_sum(s);
        if (lane == 0) xgs[ti * G + g] = s;
    }
    if (tid == 0) xsc[ti] = sc;
}

struct QuantArgs { uint K; uint ldx; };

template <int MODE>
kernel void quant_i8(device const float* X [[buffer(0)]], device char* Xq [[buffer(1)]],
                     device float* xsc [[buffer(2)]], device int* xgs [[buffer(3)]],
                     constant QuantArgs& a [[buffer(4)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup int gsum[128];
    device const float* x = X + (ulong)t * a.ldx;
    device const half* xh = (device const half*)X + (ulong)t * a.ldx;
    auto val = [&](uint i) -> float {
        if (MODE == 2) { float g = float(xh[i]), u = float(xh[i + a.K]); return g / (1.0f + exp(-g)) * u; }
        if (MODE == 1) { float g = x[i], u = x[i + a.K]; return g / (1.0f + exp(-g)) * u; }
        return x[i];
    };
    float m = 0;
    for (uint i = tid; i < a.K; i += nt) m = max(m, fabs(val(i)));
    m = simd_max(m);
    if (tid % 32 == 0) sh[tid / 32] = m;
    uint G = a.K / 256;
    for (uint g = tid; g < G; g += nt) gsum[g] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = sh[0];
    for (uint i = 1; i < nt / 32; i++) m = max(m, sh[i]);
    float sc = float(half(max(m / 127.0f, 5.9604645e-8f)));
    float inv = 1.0f / sc;
    device char* q = Xq + (ulong)t * a.K;
    uint sg = tid / 32, lane = tid % 32, nsg = nt / 32;
    for (uint g = sg; g < G; g += nsg) {
        int s = 0;
        for (uint j = lane; j < 256; j += 32) {
            uint i = g * 256 + j;
            int qi = int(clamp(rint(val(i) * inv), -127.0f, 127.0f));
            q[i] = char(qi);
            s += qi;
        }
        s = simd_sum(s);
        if (lane == 0) xgs[t * G + g] = s;
    }
    if (tid == 0) xsc[t] = sc;
}
template <int MODE>
kernel void quant_f16(device const float* X [[buffer(0)]], device half* Xh [[buffer(1)]],
                      device float* xsc [[buffer(2)]], device float* xgs [[buffer(3)]],
                      constant QuantArgs& a [[buffer(4)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float* x = X + (ulong)t * a.ldx;
    auto val = [&](uint i) -> float {
        if (MODE == 1) { float g = x[i], u = x[i + a.K]; return g / (1.0f + exp(-g)) * u; }
        return x[i];
    };
    float m = 0;
    for (uint i = tid; i < a.K; i += nt) m = max(m, fabs(val(i)));
    m = simd_max(m);
    if (tid % 32 == 0) sh[tid / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = sh[0];
    for (uint i = 1; i < nt / 32; i++) m = max(m, sh[i]);
    float sc = exp2(ceil(log2(max(m, 1e-30f)))) / 256.0f;
    float inv = 1.0f / sc;
    uint G = a.K / 256;
    device half* q = Xh + (ulong)t * a.K;
    uint sg = tid / 32, lane = tid % 32, nsg = nt / 32;
    for (uint g = sg; g < G; g += nsg) {
        float s = 0;
        for (uint j = lane; j < 256; j += 32) {
            uint i = g * 256 + j;
            half h = half(val(i) * inv);
            q[i] = h;
            s += float(h);
        }
        s = simd_sum(s);
        if (lane == 0) xgs[t * G + g] = s;
    }
    if (tid == 0) xsc[t] = sc;
}
template [[host_name("quant_f16")]] kernel void quant_f16<0>(device const float*, device half*, device float*, device float*, constant QuantArgs&, uint, uint, uint);
template [[host_name("quant_swiglu_f16")]] kernel void quant_f16<1>(device const float*, device half*, device float*, device float*, constant QuantArgs&, uint, uint, uint);
template [[host_name("quant_i8")]] kernel void quant_i8<0>(device const float*, device char*, device float*, device int*, constant QuantArgs&, uint, uint, uint);
template [[host_name("quant_swiglu_i8")]] kernel void quant_i8<1>(device const float*, device char*, device float*, device int*, constant QuantArgs&, uint, uint, uint);
template [[host_name("quant_swiglu_i8_h")]] kernel void quant_i8<2>(device const float*, device char*, device float*, device int*, constant QuantArgs&, uint, uint, uint);

struct GemmArgs { uint N; uint K; uint T; uint ldy; uint epi; float f0; float f1; uint gps; };

kernel void gemm_reduce(device const float* P [[buffer(0)]], device float* Y [[buffer(1)]],
                        constant GemmArgs& a [[buffer(2)]], constant uint& nsplit [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.x, t = gid.y;
    if (n >= a.N || t >= a.T) return;
    float v = 0;
    for (uint s = 0; s < nsplit; s++) v += P[((ulong)s * a.T + t) * a.N + n];
    if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
    Y[(ulong)t * a.ldy + n] = v;
}
struct CopyArgs { uint H; uint dst_ld; uint dst_off; };
kernel void copy_rows(device const float4* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    if (i * 4 >= a.H) return;
    float4 v = src[(ulong)t * (a.H / 4) + i];
    device float* d = dst + (ulong)t * a.dst_ld + a.dst_off + i * 4;
    d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
}

kernel void argmax_rows(device const float* L [[buffer(0)]], device uint* out [[buffer(1)]],
                        constant uint& V [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const float* l = L + (ulong)row * V;
    float best = -INFINITY; uint idx = 0;
    for (uint i = tid; i < V; i += nt) { float v = l[i]; if (v > best) { best = v; idx = i; } }
    for (uint o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(best, o); uint oi = simd_shuffle_down(idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (tid % 32 == 0) { bv[tid / 32] = best; bi[tid / 32] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < nt / 32; s++) if (bv[s] > best || (bv[s] == best && bi[s] < idx)) { best = bv[s]; idx = bi[s]; }
        out[row] = idx;
    }
}

template <int NT, int MT>
kernel void gemm_sg(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                    device const half* Xh [[buffer(2)]], device const float* xsc [[buffer(3)]],
                    device const float* xgs [[buffer(4)]], device float* Y [[buffer(5)]],
                    constant GemmArgs& a [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint3 ngrid [[threadgroups_per_grid]],
                    uint sgi [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int KS = 8192 / MT;
    constexpr int RA = MT / 32;
    constexpr int TPR = KS / 64;
    threadgroup half Ws[MT * KS];
    threadgroup half Xs[NT * KS];
    threadgroup float Dsc[MT * 8];
    threadgroup float Dso[MT * 8];
    threadgroup float Xg[NT * 8];
    const uint t0 = tg.x * NT, r0 = tg.y * MT;
    const uint G = a.K / 256;
    const bool split = ngrid.z > 1;
    const uint g_beg = tg.z * a.gps, g_end = min(G, g_beg + a.gps);
    simdgroup_float8x8 acc[RA][NT / 8], accg[RA][NT / 8];
    for (int i = 0; i < RA; i++)
        for (int j = 0; j < NT / 8; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint i = tid; i < MT * 8; i += 128) { Dsc[i] = 0.0f; Dso[i] = 0.0f; }
    const uint wrow = tid / TPR, wpart = tid % TPR;
    const uint r = r0 + wrow;
    device const uchar* wbase = W + ((ulong)(r >> 7) * G << 14) + ((r & 127) << 7) + wpart * 32;
    for (uint g = g_beg; g < g_end; g++) {
        for (uint kh = 0; kh < 256 / KS; kh++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const uint4* wp = (device const uint4*)(wbase + ((ulong)g << 14) + kh * (KS / 2));
            uint4 u0 = wp[0], u1 = wp[1];
            uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            threadgroup half4* wd = (threadgroup half4*)(Ws + wrow * KS + wpart * 64);
            for (int j = 0; j < 8; j++) {
                uint u = us[j] ^ 0x88888888u;
                uint lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu;
                half4 l = half4(as_type<uchar4>(lo)), h = half4(as_type<uchar4>(hi));
                wd[j * 2] = half4(l.x, h.x, l.y, h.y);
                wd[j * 2 + 1] = half4(l.z, h.z, l.w, h.w);
            }
            for (uint i = tid; i < NT * (KS / 8); i += 128) {
                uint t = i / (KS / 8), c8 = i % (KS / 8);
                half4 v0 = 0, v1 = 0;
                if (t0 + t < a.T) {
                    device const half4* xp = (device const half4*)(Xh + (ulong)(t0 + t) * a.K + g * 256 + kh * KS + c8 * 8);
                    v0 = xp[0]; v1 = xp[1];
                }
                threadgroup half4* xd = (threadgroup half4*)(Xs + t * KS + c8 * 8);
                xd[0] = v0; xd[1] = v1;
            }
            if (kh == 256 / KS - 1) {
                if (wpart == 0) {
                    half2 sp = S[(ulong)min(r, a.N - 1) * G + g];
                    float sc = float(sp.x);
                    uint d = (wrow >> 3) * 64 + (wrow & 7) * 9;
                    Dsc[d] = sc;
                    Dso[d] = sc * float(sp.y);
                }
                for (uint i = tid; i < NT * 8; i += 128) {
                    uint jb = i / 64, c = i % 8;
                    uint t = t0 + jb * 8 + c;
                    Xg[i] = t < a.T ? xgs[t * G + g] : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < KS; k += 8) {
                simdgroup_half8x8 am[RA];
                for (int i = 0; i < RA; i++) simdgroup_load(am[i], Ws + (sgi * 8 * RA + i * 8) * KS + k, KS);
                for (int j = 0; j < NT / 8; j++) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, Xs + (j * 8) * KS + k, KS, ulong2(0, 0), true);
                    for (int i = 0; i < RA; i++) simdgroup_multiply_accumulate(accg[i][j], am[i], b, accg[i][j]);
                }
            }
        }
        for (int i = 0; i < RA; i++) {
            simdgroup_float8x8 ds, dso;
            simdgroup_load(ds, Dsc + (sgi * RA + i) * 64, 8);
            simdgroup_load(dso, Dso + (sgi * RA + i) * 64, 8);
            for (int j = 0; j < NT / 8; j++) {
                simdgroup_float8x8 xg;
                simdgroup_load(xg, Xg + j * 64, 8);
                simdgroup_multiply_accumulate(acc[i][j], ds, accg[i][j], acc[i][j]);
                simdgroup_multiply_accumulate(acc[i][j], dso, xg, acc[i][j]);
                accg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = (threadgroup float*)Ws;
    for (int i = 0; i < RA; i++)
        for (int j = 0; j < NT / 8; j++)
            simdgroup_store(acc[i][j], Cs + (sgi * 8 * RA + i * 8) * NT + j * 8, NT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < MT * NT; i += 128) {
        uint row = i / NT, t = i % NT;
        uint rr = r0 + row, tt = t0 + t;
        if (tt >= a.T || rr >= a.N) continue;
        float v = Cs[i] * xsc[tt];
        if (split) { Y[((ulong)tg.z * a.T + tt) * a.N + rr] = v; continue; }
        if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
        Y[(ulong)tt * a.ldy + rr] = v;
    }
}
template [[host_name("gemm_sg_t8_r64")]] kernel void gemm_sg<8, 64>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);
template [[host_name("gemm_sg_t16_r64")]] kernel void gemm_sg<16, 64>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);
template [[host_name("gemm_sg_t32_r64")]] kernel void gemm_sg<32, 64>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);
template [[host_name("gemm_sg_t8_r128")]] kernel void gemm_sg<8, 128>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);
template [[host_name("gemm_sg_t16_r128")]] kernel void gemm_sg<16, 128>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);
template [[host_name("gemm_sg_t32_r128")]] kernel void gemm_sg<32, 128>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint);

struct DenseArgs { uint N; uint K; uint T; uint ldx; uint ldy; };
kernel void dense_f16(device const half* W [[buffer(0)]], device const float* X [[buffer(1)]],
                      device float* Y [[buffer(2)]], constant DenseArgs& a [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint n = tg * nsg + sg;
    if (n >= a.N) return;
    device const half4* w = (device const half4*)(W + (ulong)n * a.K);
    float acc[16];
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    for (uint k4 = lane; k4 < a.K / 4; k4 += 32) {
        float4 wv = float4(w[k4]);
        for (uint t = 0; t < 16; t++) {
            if (t >= a.T) break;
            acc[t] += dot(wv, ((device const float4*)(X + (ulong)t * a.ldx))[k4]);
        }
    }
    for (uint t = 0; t < 16; t++) {
        if (t >= a.T) break;
        float v = simd_sum(acc[t]);
        if (lane == 0) Y[(ulong)t * a.ldy + n] = v;
    }
}

struct ConvArgs { uint H; uint T; uint side; uint ldd; };
kernel void dconv(device const float* X [[buffer(0)]], device const float* Dl [[buffer(1)]],
                  device const float* base [[buffer(2)]], device float* Y [[buffer(3)]],
                  constant ConvArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, t = gid.y;
    if (c >= a.H || t >= a.T) return;
    uint G = a.H / 16, g = c / 16;
    device const float* d = Dl + (ulong)t * a.ldd + a.side * 2 * G;
    float v = (base[(a.side * 2) * a.H + c] + d[g]) * X[(ulong)t * a.H + c];
    if (t > 0) v += (base[(a.side * 2 + 1) * a.H + c] + d[G + g]) * X[(ulong)(t - 1) * a.H + c];
    Y[(ulong)t * a.H + c] = v;
}

kernel void add_rows(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    X[i] += Y[i];
}

template <int NT, int RB>
kernel void gemm_rg(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                    device const half* Xh [[buffer(2)]], device const float* xsc [[buffer(3)]],
                    device const float* xgs [[buffer(4)]], device float* Y [[buffer(5)]],
                    constant GemmArgs& a [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint3 ngrid [[threadgroups_per_grid]],
                    uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Xs[256 * NT];
    const uint G = a.K / 256;
    const bool split = ngrid.z > 1;
    const uint g_beg = tg.z * a.gps, g_end = min(G, g_beg + a.gps);
    const uint qid = lane / 4;
    const uint fm = (qid & 4) + ((lane / 2) % 4);
    const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint j = fn / 2;
    const uint rbase = tg.y * (32 * RB) + sgi * (8 * RB);
    float2 acc[RB][NT / 8];
    for (int i = 0; i < RB; i++)
        for (int jt = 0; jt < NT / 8; jt++) acc[i][jt] = 0.0f;
    device const uchar* wrow[RB];
    for (int i = 0; i < RB; i++) {
        uint r = min(rbase + i * 8 + fm, ((a.N + 127) & ~127u) - 1);
        wrow[i] = W + ((ulong)(r >> 7) * G << 14) + ((r & 127) << 7) + j * 32;
    }
    for (uint g = g_beg; g < g_end; g++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint p = tid;
            uint kb = p & 31, jj = p >> 5;
            for (int t = 0; t < NT; t++) {
                half2 v = 0;
                if ((uint)t < a.T) v = *((device const half2*)(Xh + (ulong)t * a.K + g * 256 + 2 * p));
                Xs[kb * 8 * NT + (2 * jj) * NT + t] = v.x;
                Xs[kb * 8 * NT + (2 * jj + 1) * NT + t] = v.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 wv[RB][2];
        for (int i = 0; i < RB; i++) {
            device const uint4* wp = (device const uint4*)(wrow[i] + ((ulong)g << 14));
            wv[i][0] = wp[0] ^ 0x88888888u;
            wv[i][1] = wp[1] ^ 0x88888888u;
        }
        simdgroup_float8x8 accg[RB][NT / 8];
        for (int i = 0; i < RB; i++)
            for (int jt = 0; jt < NT / 8; jt++) accg[i][jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kb = 0; kb < 32; kb++) {
            simdgroup_half8x8 b[NT / 8];
            for (int jt = 0; jt < NT / 8; jt++) simdgroup_load(b[jt], Xs + kb * 8 * NT + jt * 8, NT);
            for (int i = 0; i < RB; i++) {
                uint wd = kb < 16 ? (kb < 8 ? (kb < 4 ? wv[i][0].x : wv[i][0].y) : (kb < 12 ? wv[i][0].z : wv[i][0].w))
                                  : (kb < 24 ? (kb < 20 ? wv[i][1].x : wv[i][1].y) : (kb < 28 ? wv[i][1].z : wv[i][1].w));
                uint by = (wd >> ((kb & 3) * 8)) & 0xFFu;
                simdgroup_half8x8 am;
                thread half* ae = (thread half*)&am.thread_elements();
                ae[0] = half(by & 0xFu);
                ae[1] = half(by >> 4);
                for (int jt = 0; jt < NT / 8; jt++) simdgroup_multiply_accumulate(accg[i][jt], am, b[jt], accg[i][jt]);
            }
        }
        for (int i = 0; i < RB; i++) {
            uint r = min(rbase + i * 8 + fm, a.N - 1);
            half2 sp = S[(ulong)r * G + g];
            float sc = float(sp.x), so = sc * float(sp.y);
            for (int jt = 0; jt < NT / 8; jt++) {
                uint t = jt * 8 + fn;
                float x0 = t < a.T ? xgs[t * G + g] : 0.0f;
                float x1 = t + 1 < a.T ? xgs[(t + 1) * G + g] : 0.0f;
                float2 v = float2(accg[i][jt].thread_elements()[0], accg[i][jt].thread_elements()[1]);
                acc[i][jt] += sc * v + so * float2(x0, x1);
            }
        }
    }
    for (int i = 0; i < RB; i++) {
        uint rr = rbase + i * 8 + fm;
        if (rr >= a.N) continue;
        for (int jt = 0; jt < NT / 8; jt++)
            for (int e = 0; e < 2; e++) {
                uint tt = jt * 8 + fn + e;
                if (tt >= a.T) continue;
                float v = acc[i][jt][e] * xsc[tt];
                if (split) { Y[((ulong)tg.z * a.T + tt) * a.N + rr] = v; continue; }
                if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
                Y[(ulong)tt * a.ldy + rr] = v;
            }
    }
}

#define RG_INST(NT, RB) template [[host_name("gemm_rg_t" #NT "_b" #RB)]] kernel void gemm_rg<NT, RB>(device const uchar*, device const half2*, device const half*, device const float*, device const float*, device float*, constant GemmArgs&, uint3, uint3, uint, uint, uint);
RG_INST(8, 2)
RG_INST(8, 4)
RG_INST(16, 2)
RG_INST(16, 4)

inline half2 nib2(uint u, uint sh) {
    return as_type<half2>(((u >> sh) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
}

inline float doth16(uint u0, half4 a0, half4 b0, uint u1, half4 a1, half4 b1) {
    half2 acc = nib2(u0, 0) * half2(a0.x, b0.x);
    acc = fma(nib2(u0, 4), half2(a0.y, b0.y), acc);
    acc = fma(nib2(u0, 8), half2(a0.z, b0.z), acc);
    acc = fma(nib2(u0, 12), half2(a0.w, b0.w), acc);
    acc = fma(nib2(u1, 0), half2(a1.x, b1.x), acc);
    acc = fma(nib2(u1, 4), half2(a1.y, b1.y), acc);
    acc = fma(nib2(u1, 8), half2(a1.z, b1.z), acc);
    acc = fma(nib2(u1, 12), half2(a1.w, b1.w), acc);
    return float(acc.x) + float(acc.y);
}

inline float doth8(uint u, half4 xa, half4 xb) {
    half4 lo = half4(as_type<uchar4>(u & 0x0F0F0F0Fu));
    half4 hi = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
    return float(dot(lo, half4(xa.x, xa.z, xb.x, xb.z)) + dot(hi, half4(xa.y, xa.w, xb.y, xb.w)));
}

template <int R, int MAXB, int EPI>
kernel void mv_h(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                 device const half* Xh [[buffer(2)]], device float* Y [[buffer(3)]],
                 constant MvArgs& a [[buffer(4)]], device const float* xsc [[buffer(5)]],
                 device const float* xgs [[buffer(6)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint nrows_out = (EPI == 1) ? a.aux : a.N;
    const uint row0 = (tg * nsg + sg) * R;
    if (row0 >= nrows_out) return;
    const uint G = a.K / 256;
    const uint sub = lane >> 3, ci = lane & 7;
    constexpr int RL = R / 4;
    constexpr int NR = (EPI == 1) ? 2 * RL : RL;
    uint rows[NR];
    device const uchar* base[NR];
    for (int i = 0; i < RL; i++) {
        uint rr = min(row0 + sub + 4 * i, nrows_out - 1);
        rows[i] = rr;
        if (EPI == 1) rows[RL + i] = rr + a.aux;
    }
    for (int i = 0; i < NR; i++)
        base[i] = W + ((ulong)(rows[i] >> 7) * G << 14) + ((rows[i] & 127) << 7) + (ci << 4);
    float acc[NR][MAXB];
    for (int r = 0; r < NR; r++) for (int b = 0; b < MAXB; b++) acc[r][b] = 0.0f;
    for (uint g = 0; g < G; g++) {
        uint4 w[NR];
        half2 sp[NR];
        for (int r = 0; r < NR; r++) {
            w[r] = *((device const uint4*)(base[r] + ((ulong)g << 14))) ^ 0x88888888u;
            sp[r] = S[rows[r] * G + g];
        }
        for (int b = 0; b < MAXB; b++) {
            if (b >= (int)a.B) break;
            device const half4* xp = (device const half4*)(Xh + (ulong)b * a.K + g * 256 + ci * 32);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xgs[b * G + g];
            for (int r = 0; r < NR; r++) {
                float d = doth16(w[r].x, x0, x1, w[r].y, x2, x3) + doth16(w[r].z, x4, x5, w[r].w, x6, x7);
                float sc = float(sp[r].x);
                acc[r][b] += sc * d + (sc * float(sp[r].y)) * (ci == 0 ? xs : 0.0f);
            }
        }
    }
    for (int i = 0; i < RL; i++) {
        uint row = row0 + sub + 4 * i;
        for (int b = 0; b < MAXB; b++) {
            if (b >= (int)a.B) break;
            float v = acc[i][b];
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
            v *= xsc[b];
            if (EPI == 1) {
                float u = acc[RL + i][b];
                u += simd_shuffle_xor(u, 1); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4);
                u *= xsc[b];
                v = v / (1.0f + exp(-v)) * u;
            } else if (EPI == 2) {
                v = a.f1 * precise::tanh(v * a.f0 / a.f1);
            }
            if (ci == 0 && row < nrows_out) Y[b * a.ldy + row] = v;
        }
    }
}

#define MVH_INST(R, MB, E) \
template [[host_name("mv_h_r" #R "_b" #MB "_e" #E)]] kernel void mv_h<R, MB, E>( \
    device const uchar*, device const half2*, device const half*, device float*, constant MvArgs&, device const float*, device const float*, uint, uint, uint, uint);
#define MVH_INST3(R, MB) MVH_INST(R, MB, 0) MVH_INST(R, MB, 1) MVH_INST(R, MB, 2)
MVH_INST3(4, 2)
MVH_INST3(8, 2)
MVH_INST3(4, 4)
MVH_INST3(8, 4)
MVH_INST3(4, 8)
MVH_INST3(8, 8)

template <int G>
kernel void attn_gqa(device const float* Q [[buffer(0)]], device const half* Kc [[buffer(1)]],
                     device const half* Vc [[buffer(2)]], device float* part [[buffer(3)]],
                     constant AttnArgs& a [[buffer(4)]],
                     uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128, CH = 256;
    threadgroup float4 qs[G][32];
    threadgroup float sc[G][CH];
    threadgroup float stat[G][3];
    threadgroup float4 red[8][32];
    const uint kh = gid.x, split = gid.y, b = gid.z;
    const uint pos = a.pos0 + b;
    const uint lo = (a.window > 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const uint hi = a.kv_end > 0 ? a.kv_end : pos + 1;
    const uint beg = lo + split * a.chunk;
    if (beg >= hi) {
        for (uint g = 0; g < G; g++) {
            device float* out = part + (((ulong)b * a.heads + kh * G + g) * a.nsplit + split) * (D + 2);
            if (tid < D) out[tid] = 0.0f;
            if (tid == 0) { out[D] = -INFINITY; out[D + 1] = 0.0f; }
        }
        return;
    }
    const uint end = min(hi, beg + a.chunk);
    device const half* Kh = Kc + (ulong)kh * a.cap * D;
    device const half* Vh = Vc + (ulong)kh * a.cap * D;
    device const float4* q4 = (device const float4*)(Q + ((ulong)b * a.heads + kh * G) * D);
    for (uint i = tid; i < G * 32; i += 256) qs[i / 32][i % 32] = q4[i];
    if (tid < G) { stat[tid][0] = -INFINITY; stat[tid][1] = 0.0f; }
    float4 o[G];
    for (int g = 0; g < G; g++) o[g] = 0.0f;
    for (uint c0 = beg; c0 < end; c0 += CH) {
        const uint n = min(end - c0, CH);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) {
            device const half4* k4 = (device const half4*)(Kh + (ulong)((c0 + tid) % a.cap) * D);
            float s[G];
            for (int g = 0; g < G; g++) s[g] = 0.0f;
            for (uint d = 0; d < 32; d++) {
                float4 kv = float4(k4[d]);
                for (int g = 0; g < G; g++) s[g] += dot(qs[g][d], kv);
            }
            for (int g = 0; g < G; g++) sc[g][tid] = s[g] * a.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = sgi; g < G; g += 8) {
            float m = -INFINITY;
            for (uint j = lane; j < n; j += 32) m = max(m, sc[g][j]);
            m = simd_max(m);
            float mo = stat[g][0];
            float mn = max(mo, m);
            float l = 0.0f;
            for (uint j = lane; j < n; j += 32) { float e = exp(sc[g][j] - mn); sc[g][j] = e; l += e; }
            l = simd_sum(l);
            float al = exp(mo - mn);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) { stat[g][0] = mn; stat[g][1] = stat[g][1] * al + l; stat[g][2] = al; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int g = 0; g < G; g++) o[g] *= stat[g][2];
        for (uint j = sgi; j < n; j += 8) {
            float4 v = float4(((device const half4*)(Vh + (ulong)((c0 + j) % a.cap) * D))[lane]);
            for (int g = 0; g < G; g++) o[g] += sc[g][j] * v;
        }
    }
    for (int g = 0; g < G; g++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sgi][lane] = o[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0) {
            float4 t = red[0][lane];
            for (uint i = 1; i < 8; i++) t += red[i][lane];
            device float* out = part + (((ulong)b * a.heads + kh * G + g) * a.nsplit + split) * (D + 2);
            ((device float4*)out)[lane] = t;
            if (lane == 0) { out[D] = stat[g][0]; out[D + 1] = stat[g][1]; }
        }
    }
}

template [[host_name("attn_gqa16")]] kernel void attn_gqa<16>(device const float*, device const half*, device const half*, device float*, constant AttnArgs&, uint3, uint, uint, uint);
