// I8-TRUNK-B6 (`--fn-trunk w8i-hc8-head --fn-i8r-rot had128`): the had_128 BLOCK-rotation twins of the rotated
// int8 trunk, in their OWN object so `flashnext_trunk8i` / `flashnext_trunk8i_f1` keep their bytes.
//   fn_i8r_rot_q8_b128                 the producer quant (> 16 rows; `fn_i8r_rot_q8_g2048`'s arguments)
//   fn111i_t8_rq8bw8_n64_m<MR>_ldc     \
//   fn164i_far_rq8bw8_n64_m<MR>_h2048   > B3's rq8 cells with the had_128 block in the prologue (no LDS exchange)
//   fn86i_t8_rq8bw8_sfx_m<MR>_ldc      /
//   fn_gdn_norm_r8b_sig_t256           family 1's GDN-half twin: each 16-lane half wave rotates its own block
// The plain int8-input cells (`fn111i_t8_p8w8_n64_ldc` / `fn164i_far_p8w8_n64_h2048`) are rotation-agnostic
// and stay in `flashnext_trunk8i`.  THE BYTE LAW: == i8tb_ref.py rot_fwht(hb=128) + q8g (+ gemm_ref).
#define I8R_HB 128
#include "flashnext_trunk8i.hip"

union I8Brnq { uint4 u4; __bf16 h[8]; };
// `fn_gdn_norm_r8_sig_t256` (flashnext_trunk8i_f1.hip) line for line up to the bf16 store; then the eight
// stored bf16 values x signs -> i8r::rot8_b128 (thread t = the 128 block t / 16's lane t % 16).
extern "C" __global__ __launch_bounds__(256) void fn_gdn_norm_r8b_sig_t256(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ z, long zs,
    const __bf16 *__restrict__ w, __bf16 *__restrict__ out, signed char *__restrict__ q,
    float *__restrict__ scales, int N, float eps, const float *__restrict__ sg) {
#pragma clang fp contract(fast)
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  x += (long)row * N; z += (long)row * zs; out += (long)row * N;
  q += (long)row * N; scales += (long)row * (N >> 7);
  const int g = tid;
  float sv[8];
  I8Brnq vx, vz, vw;
  vx.u4 = ((const uint4 *)x)[g];
#pragma unroll
  for (int j = 0; j < 8; ++j) sv[j] = (float)vx.h[j];
  float ssq = sv[1] * sv[1];
  ssq = __builtin_fmaf(sv[0], sv[0], ssq);
#pragma unroll
  for (int j = 2; j < 8; ++j) ssq = __builtin_fmaf(sv[j], sv[j], ssq);
  for (int o = 8; o; o >>= 1) ssq += __shfl_xor(ssq, o, 16);
  const float inv = rsqrtf(ssq * (1.f / 128.f) + eps);
  vz.u4 = ((const uint4 *)z)[g];
  vw.u4 = ((const uint4 *)w)[g & 15];
  I8Brnq o;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float zz = (float)vz.h[j];
    const float sgm = 1.f / (1.f + expf(-zz));
    o.h[j] = (__bf16)(((sv[j] * inv) * (float)vw.h[j]) * sgm);
  }
  ((uint4 *)out)[g] = o.u4;
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (float)o.h[j] * sg[g * 8 + j];
  i8r::rot8_b128(v, q + g * 8, scales + (g >> 4));
}
