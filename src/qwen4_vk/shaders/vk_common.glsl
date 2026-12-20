// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// FROZEN STEP-0 SHARED GLSL 460 COMPUTE HEADER (`src/qwen4_vk/shaders/vk_common.glsl`).
// Bit-exact portable BF16, FP16, OCP FP8 E4M3FN, RotG4-256 sign/codebooks/FWHT256,
// LNORD in-subgroup FWHT512 (0 SMEM), subgroup reductions, and dotPacked4x8EXT helpers.
// Matches `src/qwen4/{q4_quant_dev.cuh,q4_qsa_rotg4.cu,q4_moe_lnord.cu}` bit-for-bit.
#ifndef Q4_VK_COMMON_GLSL
#define Q4_VK_COMMON_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_GOOGLE_include_directive : require

#include "trig.glsl"

// ---- Constants ----------------------------------------------------------------------------------------------------

const float Q4_LNORD_K512 = uintBitsToFloat(0x3d3504f3u);  // 1 / sqrt(512) = 0.044194173824159216
const float Q4_INV_SQRT128 = 0.08838834764831845;
const float Q4_INV_SQRT256 = 0.0625;
const float Q4_INV_SQRT2048 = 0.02209708691207961;

// RotG4-256 4-bit codebooks (exact match to q4_qsa_rotg4.cu:14-21)
const float R4_G4[16] = float[16](
  -2.734375, -2.078125, -1.6171875, -1.2578125, -0.9453125, -0.65625, -0.38671875, -0.126953125,
   0.126953125, 0.38671875, 0.65625, 0.9453125, 1.2578125, 1.6171875, 2.078125, 2.734375
);

const float R4_M4[16] = float[16](
  -15.0 / 5.5, -13.0 / 5.5, -11.0 / 5.5, -9.0 / 5.5, -7.0 / 5.5, -5.0 / 5.5, -3.0 / 5.5, -1.0 / 5.5,
    1.0 / 5.5,   3.0 / 5.5,   5.0 / 5.5,  7.0 / 5.5,  9.0 / 5.5, 11.0 / 5.5, 13.0 / 5.5, 15.0 / 5.5
);

// ---- Non-contracting FP32 Primitives & RNE Integer Rounding -------------------------------------------------------

float q4_add(float a, float b) { precise float y = a + b; return y; }
float q4_sub(float a, float b) { precise float y = a - b; return y; }
float q4_mul(float a, float b) { precise float y = a * b; return y; }

uint64_t q4_rshift_rne(uint64_t x, uint shift) {
  if (shift == 0u) return x;
  uint64_t q = x >> shift;
  uint64_t mask = (uint64_t(1) << shift) - uint64_t(1);
  uint64_t tail = x & mask;
  uint64_t midpoint = uint64_t(1) << (shift - 1u);
  return q + uint64_t(tail > midpoint || (tail == midpoint && (q & uint64_t(1)) != uint64_t(0)));
}

// Matches CUDA __float2int_rn bit-for-bit (invalid/out-of-range -> INT32_MIN).
int q4_rne_i32(float x) {
  uint u = floatBitsToUint(x);
  uint mag = u & 0x7FFFFFFFu;
  int e = int(mag >> 23u) - 127;
  if (e >= 31) return int(0x80000000u);
  if (e < -1) return 0;
  uint m = (mag & 0x7FFFFFu) | 0x800000u;
  uint q = e >= 23 ? (m << uint(e - 23)) : uint(q4_rshift_rne(uint64_t(m), uint(23 - e)));
  return (u >> 31u) != 0u ? -int(q) : int(q);
}

uint q4_significand(uint bits, out int exponent) {
  uint e = bits >> 23u;
  uint m = bits & 0x7FFFFFu;
  if (e != 0u) {
    exponent = int(e) - 127;
    return m | 0x800000u;
  }
  uint shift = 23u - uint(findMSB(m));
  exponent = -126 - int(shift);
  return m << shift;
}

// Correctly rounded binary32 division (matches CUDA __fdiv_rn).
float q4_div_rne(float a, float b) {
  uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
  uint sign = (ua ^ ub) & 0x80000000u;
  uint aa = ua & 0x7FFFFFFFu, bb = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u || bb > 0x7F800000u ||
      (aa == 0u && bb == 0u) || (aa == 0x7F800000u && bb == 0x7F800000u)) {
    return uintBitsToFloat(0x7FC00000u);
  }
  if (aa == 0x7F800000u || bb == 0u) return uintBitsToFloat(sign | 0x7F800000u);
  if (aa == 0u || bb == 0x7F800000u) return uintBitsToFloat(sign);
  int ea, eb;
  uint ma = q4_significand(aa, ea), mb = q4_significand(bb, eb);
  int e = ea - eb;
  if (ma < mb) { ma <<= 1u; e--; }
  if (e > 127) return uintBitsToFloat(sign | 0x7F800000u);
  if (e < -150) return uintBitsToFloat(sign);
  int shift = e < -126 ? e + 149 : 23;
  uint64_t n = uint64_t(ma) << uint(max(shift, 0));
  uint64_t d = uint64_t(mb) << uint(max(-shift, 0));
  uint64_t q = n / d;
  uint64_t rem = n - q * d;
  uint64_t twice = rem << 1u;
  q += uint64_t(twice > d || (twice == d && (q & uint64_t(1)) != uint64_t(0)));
  uint result = uint(q);
  if (e >= -126) result += uint(e + 126) << 23u;
  return uintBitsToFloat(sign | result);
}

// ---- BF16 Conversions (Bit-Exact Match to q4_quant_dev.cuh:67-92) -------------------------------------------------

float bf16_to_f32(uint u) {
  return uintBitsToFloat((u & 0xFFFFu) << 16u);
}

uint f32_to_bf16(float f) {
  uint u = floatBitsToUint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16u) | 0x0040u) & 0xFFFFu;
  return ((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u) & 0xFFFFu;
}

vec2 unpack_bf16x2(uint word) {
  return vec2(bf16_to_f32(word & 0xFFFFu), bf16_to_f32(word >> 16u));
}

uint pack_bf16x2(float lo, float hi) {
  return f32_to_bf16(lo) | (f32_to_bf16(hi) << 16u);
}

// ---- IEEE FP16 Conversions (Bit-Exact RNE, Zero Native F16 Required) ----------------------------------------------

float f16_to_f32(uint bits) {
  uint sign = (bits & 0x8000u) << 16u;
  uint e = (bits >> 10u) & 31u;
  uint m = bits & 1023u;
  if (e == 31u) return uintBitsToFloat(sign | 0x7F800000u | (m << 13u));
  if (e != 0u) return uintBitsToFloat(sign | ((e + 112u) << 23u) | (m << 13u));
  if (m == 0u) return uintBitsToFloat(sign);
  uint top = uint(findMSB(m));
  return uintBitsToFloat(sign | ((top + 103u) << 23u) | ((m << (23u - top)) & 0x7FFFFFu));
}

uint f32_to_f16(float x) {
  uint u = floatBitsToUint(x);
  uint sign = (u >> 16u) & 0x8000u;
  uint mag = u & 0x7FFFFFFFu;
  uint e = mag >> 23u;
  if (e == 255u) return sign | (mag == 0x7F800000u ? 0x7C00u : 0x7E00u);
  if (e > 142u) return sign | 0x7C00u;
  if (e < 102u) return sign;
  uint m = (mag & 0x7FFFFFu) | 0x800000u;
  if (e < 113u) return sign | uint(q4_rshift_rne(uint64_t(m), 126u - e));
  return sign | (((e - 113u) << 10u) + uint(q4_rshift_rne(uint64_t(m), 13u)));
}

float f16_round(float x) {
  return f16_to_f32(f32_to_f16(x));
}

vec2 unpack_f16x2(uint word) {
  return vec2(f16_to_f32(word & 0xFFFFu), f16_to_f32(word >> 16u));
}

// ---- OCP FP8 E4M3FN Conversions (Bit-Exact Match to q4_quant_dev.cuh:113-137 & 627-630) ---------------------------

float e4m3_to_f32(uint b) {
  uint h = ((b & 0x80u) << 8u) | ((b & 0x7Fu) << 7u);
  return f16_to_f32(h) * 256.0;
}

uint f32_to_e4m3(float x) {
  uint u = floatBitsToUint(x);
  uint sign = (u >> 24u) & 0x80u;
  uint abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return sign | 0x7Fu;   // NaN
  if (abs_u >= 0x43E00000u) return sign | 0x7Eu;  // >= 448.0 -> saturate
  if (abs_u >= 0x3C800000u) {
    uint e4 = (abs_u >> 23u) - 120u;
    uint mant = abs_u & 0x7FFFFFu;
    uint val = (e4 << 23u) | mant;
    uint rb = 0x7FFFFu + ((val >> 20u) & 1u);
    uint r = (val + rb) >> 20u;
    if (r > 0x7Eu) r = 0x7Eu;
    return sign | r;
  }
  if (abs_u < 0x3A800000u) return sign;           // < 2^-10 -> +/-0
  uint m = uint(q4_rne_i32(abs(x) * 512.0));
  return sign | m;
}

// ---- RotG4-256 Deterministic Sign & FWHT-256 Helpers (Match q4_qsa_rotg4.cu:23-52) --------------------------------

float q4_kvx_sign(uint d) {
  uint x = d + 1u;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return ((x & 1u) != 0u) ? -1.0 : 1.0;
}

// Opt-in 256-point sign-flipped FWHT (1 KiB Workgroup SMEM, requires 256 threads in workgroup).
// Define `#define Q4_USE_WFWHT256` before `#include "vk_common.glsl"`.
#ifdef Q4_USE_WFWHT256
shared float q4_wfwht256_sh[256];
float wfwht256(float x, uint d, bool inverse) {
  q4_wfwht256_sh[d] = inverse ? x : (x * q4_kvx_sign(d));
  barrier();
  for (uint h = 1u; h < 256u; h <<= 1u) {
    float a = q4_wfwht256_sh[d];
    float b = q4_wfwht256_sh[d ^ h];
    barrier();
    q4_wfwht256_sh[d] = ((d & h) != 0u) ? q4_sub(b, a) : q4_add(a, b);
    barrier();
  }
  float y = q4_wfwht256_sh[d] * Q4_INV_SQRT256;
  if (inverse) y *= q4_kvx_sign(d);
  return y;
}
#endif

// ---- LNORD 512-point In-Subgroup Register FWHT (0 SMEM, Subgroup Size 32, Match q4_moe_lnord.cu:273-294) ----------

void wfwht512(inout float x[16], uint lane) {
  for (uint h = 1u; h < 32u; h <<= 1u) {
    for (int i = 0; i < 16; ++i) {
      float q = subgroupShuffleXor(x[i], h);
      x[i] = ((lane & h) != 0u) ? q4_sub(q, x[i]) : q4_add(x[i], q);
    }
  }
  for (int k = 1; k < 16; k <<= 1) {
    for (int i = 0; i < 16; ++i) {
      if ((i & k) == 0) {
        float a = x[i];
        float b = x[i | k];
        x[i]     = q4_add(a, b);
        x[i | k] = q4_sub(a, b);
      }
    }
  }
}

// Opt-in shared-memory 512-point Sylvester FWHT (2 KiB SMEM, multi-subgroup workgroups).
// Define `#define Q4_USE_SMEM_WFWHT512` before `#include "vk_common.glsl"`.
#ifdef Q4_USE_SMEM_WFWHT512
shared float q4_wfwht512_sh[512];
void wfwht512_smem(uint lane, uint lanes) {
  for (uint h = 1u; h < 512u; h <<= 1u) {
    for (uint pair = lane; pair < 256u; pair += lanes) {
      uint lo = (pair / h) * (h * 2u) + (pair % h);
      float a = q4_wfwht512_sh[lo];
      float b = q4_wfwht512_sh[lo + h];
      q4_wfwht512_sh[lo] = q4_add(a, b);
      q4_wfwht512_sh[lo + h] = q4_sub(a, b);
    }
    barrier();
  }
  for (uint i = lane; i < 512u; i += lanes) {
    q4_wfwht512_sh[i] = q4_mul(q4_wfwht512_sh[i], Q4_LNORD_K512);
  }
  barrier();
}
#endif

// ---- Subgroup Reductions, Integer Dot Product & Activation Helpers ------------------------------------------------

float q4_subgroup_sum(float v) { return subgroupAdd(v); }
float q4_subgroup_max(float v) { return subgroupMax(v); }
uint q4_subgroup_umax(uint v) { return subgroupMax(v); }

// Reserve constant_id = 0 for Q4_USE_DOT4X8 across all Vulkan shaders.
// runtime/pipelines.cpp overrides it for every pipeline in FP32 fallback mode.
layout(constant_id = 0) const uint Q4_USE_DOT4X8 = 1u;

int q4_dot4x8_s8(int a, int b) {
  if (Q4_USE_DOT4X8 != 0u) {
    return dotPacked4x8EXT(a, b);
  }
  // Four signed-byte products sum to at most 65536 in magnitude. All partial
  // sums are exact in FP32; return to integer accumulation after each dot.
  vec4 va = vec4(
      float(bitfieldExtract(a, 0, 8)),
      float(bitfieldExtract(a, 8, 8)),
      float(bitfieldExtract(a, 16, 8)),
      float(bitfieldExtract(a, 24, 8)));
  vec4 vb = vec4(
      float(bitfieldExtract(b, 0, 8)),
      float(bitfieldExtract(b, 8, 8)),
      float(bitfieldExtract(b, 16, 8)),
      float(bitfieldExtract(b, 24, 8)));
  return int(fma(va.x, vb.x, fma(va.y, vb.y, fma(va.z, vb.z, va.w * vb.w))));
}

int q4_dp4a(int a, int b, int acc) {
  return acc + q4_dot4x8_s8(a, b);
}

int q4_dp4a_u(uint a, uint b, int acc) {
  return acc + q4_dot4x8_s8(int(a), int(b));
}

int q4_dp4a_32(uvec4 w0, uvec4 w1, uvec4 x0, uvec4 x1) {
  int d = 0;
  d += q4_dot4x8_s8(int(w0.x), int(x0.x));
  d += q4_dot4x8_s8(int(w0.y), int(x0.y));
  d += q4_dot4x8_s8(int(w0.z), int(x0.z));
  d += q4_dot4x8_s8(int(w0.w), int(x0.w));
  d += q4_dot4x8_s8(int(w1.x), int(x1.x));
  d += q4_dot4x8_s8(int(w1.y), int(x1.y));
  d += q4_dot4x8_s8(int(w1.z), int(x1.z));
  d += q4_dot4x8_s8(int(w1.w), int(x1.w));
  return d;
}

uint q4_funnelshift_r(uint lo, uint hi, uint shift) {
  uint s = shift & 31u;
  return (s != 0u) ? ((lo >> s) | (hi << (32u - s))) : lo;
}

float q4_sigmoid(float x) {
  return 1.0 / (1.0 + exp(-x));
}

float q4_silu(float x) {
  return x / (1.0 + exp(-x));
}

float q4_softplus(float x) {
  return (x > 20.0) ? x : log(1.0 + exp(x));
}

#endif  // Q4_VK_COMMON_GLSL
