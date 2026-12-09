// I8-TRUNK-B6 (`--fn-i8r-rot had128`): family 5's had_128 twin in its OWN object (so `flashnext_gdn_fc` keeps its
// bytes; -ffp-contract=off by kbuild's `flashnext_gdn` prefix, as its parent): the fused update + the norm's
// bf16 rows, and each head row's half wave writes that head's had_128-rotated int8 codes + its 1 x 128 scale
// (sgdn_rec.h NQ8 4, i8r::rot8_b128) -- no arrival counter, no last arriver (i8ctr is taken and unused, so the
// argument list is `fn86i_gdn_fused_update_nr8_fc_f16s_w4k128v128_ab1`'s).
#include "sgdn_rec.h"

extern "C" __global__ __launch_bounds__(256) void fn86i_gdn_fused_update_nr8b_fc_f16s_w4k128v128_ab1(
    SGDN_FUSED_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  const sgdn::Nq8Args tail = SGDN_NQ8_ARGS;
  (void)i8ctr;
  sgdn::fused_update<sgdn::kStateF16, true, true, 4>(SGDN_FUSED_ARGS, &tail, i8sg, nullptr);
}
