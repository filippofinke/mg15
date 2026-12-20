#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { uint N; uint K; uint T; uint ldy; uint epi; float f0; float f1; uint gps; };

template <int NT, int MT, int SG, typename AT, typename CT>
kernel void gemm2_s4_i8(device const uchar* W [[buffer(0)]], device const half2* S [[buffer(1)]],
                        device const AT* Xq [[buffer(2)]], device const float* xsc [[buffer(3)]],
                        device const CT* xgs [[buffer(4)]], device float* Y [[buffer(5)]],
                        constant GemmArgs& a [[buffer(6)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 ngrid [[threadgroups_per_grid]]) {
    const uint t0 = tg.x * NT, r0 = tg.y * MT;
    const uint G = a.K / 256;
    const bool split = ngrid.z > 1;
    const uint g_beg = tg.z * a.gps, g_end = min(G, g_beg + a.gps);
    auto X = tensor<device AT, dextents<int32_t, 2>, tensor_inline>((device AT*)Xq, dextents<int32_t, 2>(a.K, a.T));
    static_assert(128 % MT == 0, "weight tile must lie inside one 128-row layout tile");
    auto Wt = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>((device uchar*)W, dextents<int32_t, 2>(256, MT));
    constexpr auto desc = matmul2d_descriptor(NT, MT, 256, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto xs0 = X.slice(0, t0);
    auto ws0 = Wt;
    auto cI = op.template get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), CT>();
    auto cF = op.template get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) cF[i] = 0.0f;
    for (uint g = g_beg; g < g_end; g++) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cI.get_capacity(); ++i) if (cI.is_valid_element(i)) cI[i] = 0;
        auto xs = X.slice(g * 256, t0);
        auto wt = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar*)W + ((ulong)((r0 >> 7) * G + g) << 14) + ((r0 & 127) << 7), dextents<int32_t, 2>(256, MT));
        op.run(xs, wt, cI);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
            if (!cF.is_valid_element(i)) continue;
            auto ix = cF.get_multidimensional_index(i);
            uint r = r0 + uint(ix[0]), t = min(t0 + uint(ix[1]), a.T - 1);
            half2 sp = S[(ulong)r * G + g];
            float sc = float(sp.x);
            cF[i] += sc * (float(cI[i]) + (float(sp.y) + 8.0f) * float(xgs[t * G + g]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint r = r0 + uint(ix[0]), t = t0 + uint(ix[1]);
        if (t >= a.T || r >= a.N) continue;
        float v = cF[i] * xsc[t];
        if (split) {
            Y[((ulong)tg.z * a.T + t) * a.N + r] = v;
            continue;
        }
        if (a.epi == 2) v = a.f1 * precise::tanh(v * a.f0 / a.f1);
        Y[(ulong)t * a.ldy + r] = v;
    }
}

#define GEMM2_INSTA(NT, MT, SG, AT, CT, SUF) \
template [[host_name("gemm2_t" #NT "_r" #MT "_s" #SG SUF)]] kernel void gemm2_s4_i8<NT, MT, SG, AT, CT>( \
    device const uchar*, device const half2*, device const AT*, device const float*, device const CT*, \
    device float*, constant GemmArgs&, uint3, uint3);
#define GEMM2_INST(NT, MT, SG) GEMM2_INSTA(NT, MT, SG, int8_t, int, "") GEMM2_INSTA(NT, MT, SG, half, float, "_h")
GEMM2_INST(16, 64, 4)
GEMM2_INST(16, 64, 8)
GEMM2_INST(16, 128, 4)
GEMM2_INST(16, 128, 8)
GEMM2_INST(32, 64, 4)
GEMM2_INST(32, 128, 4)
GEMM2_INST(32, 128, 8)
GEMM2_INST(64, 64, 4)
GEMM2_INST(64, 128, 4)
GEMM2_INST(64, 128, 8)
