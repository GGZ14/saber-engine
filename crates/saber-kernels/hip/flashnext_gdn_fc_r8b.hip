// I8-TRUNK-B6 (`--fn-i8r-rot had128`): family 5's had_128 twin in its OWN object (so `flashnext_gdn_fc` keeps its
// bytes; -ffp-contract=off by kbuild's `flashnext_gdn` prefix, as its parent): the fused update + the norm's
// bf16 rows, and each head row's half wave writes that head's had_128-rotated int8 codes + its 1 x 128 scale
// (sgdn_rec.h NQ8 4, i8r::rot8_b128) -- no arrival counter, no last arriver (i8ctr is taken and unused, so the
// argument list is `fn86i_gdn_fused_update_nr8_fc_f16s_w4k128v128_ab1`'s).
#define SGDN_OPT_F16_STREAM 1
#include "sgdn_rec.h"

extern "C" __global__ __launch_bounds__(256) void fn86i_gdn_fused_update_nr8b_fc_f16s_w4k128v128_ab1(
    SGDN_FUSED_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  const sgdn::Nq8Args tail = SGDN_NQ8_ARGS;
  (void)i8ctr;
  sgdn::fused_update<sgdn::kStateF16, true, true, 4>(SGDN_FUSED_ARGS, &tail, i8sg, nullptr);
}

// Recurrent-update had_128 F5 twin for items > FUSED_MAX_ITEMS (b=4..8): keeps all 30 GDN layers
// fused into one norm + had_128 + int8 quant epilogue without a global barrier.
extern "C" __global__ __launch_bounds__(256) void fn86i_gdn_recurrent_nr8b_fc_f16s_k128_v128_ab1_vs1(
    SGDN_REC_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  (void)i8ctr;
  sgdn::recurrent_nq8<sgdn::kStateF16, true, true, 4>(
      SGDN_REC_ARGS, SGDN_NQ8_ARGS, blockIdx.x, blockIdx.y, i8sg);
}
