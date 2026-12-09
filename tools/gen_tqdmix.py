#!/usr/bin/env python3
"""FITQ-I2: derive the GENERIC-BY-CODE expert bodies `crates/saber-kernels/hip/tqdmix.hip` and `tqdmix_back.hip` from
the committed t4 bodies (`tqd4.hip`, tools/gen_tqd4.py; `tqd4_back.hip`, tools/gen_tqd4_back.py) for FITQ-I1's
tag-5 `TqdMix` tier (a FITQ file's routed experts; FITQ by Morrowmake, Apache-2.0, docs/FITQ-IMPORT.md).

Every symbol keeps its name, arguments and grid (the engine loads `tqdmix` / `tqdmix_back` IN PLACE of `tqd4` /
`tqd4_back` on a tag-5 boot). What changes, mechanically:
  - the record layout: gate_up (WOFF 0, SOFF 786,432), down (WOFF 787,712, SOFF 1,180,928) -- record_layout_tqdmix
    at Qwen4's tp2 half; the signs ride the xptr table (sub[5]) as before;
  - each record-reading body reads its projection's code (meta word 3: gu | dn << 8) and unit (meta words 4 / 5)
    from the record, scalar, and runs its t4 tail as a generic lambda instantiated per code (t3 t3p5 t4 t5 t6 =
    idx 2..6; another idx traps): the lane plan = TQD-ADOPT's table form (tools/gen_tqdx.py `plan_row`, byte-exact
    for all 7 codes in its probe), the tile stride = the code's words a tile x 4, the centre = the code's c256, the
    epilogue's unit = the record's (unit / 256 exact, a power-of-two scaling);
  - nothing else: the GEMM order, the epilogue op order, the glue kernels and the fused back half's phases are the
    t4 file's text.
  python3 tools/gen_tqdmix.py          (write)       python3 tools/gen_tqdmix.py --check   (fail if stale)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tqdx as X  # noqa: E402

HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")
CODES = ["t3", "t3p5", "t4", "t5", "t6"]  # meta idx 2..6
IDX0 = 2
FAM = {"sy": "SY", "q2": "Q2"}
META = 787456


def fam(code):
    f, _, _, _, _, fb = X.CODE[code]
    return FAM.get(f) or {2: "Q3F2", 3: "Q3F3", 4: "Q3F4"}[fb]


def mixlib():
    rows = []
    for c in CODES:
        t = []
        for lane in range(32):
            t += X.plan_row(c, lane)
        rows.append("  {" + ", ".join(f"0x{v:X}u" for v in t) + "}")
    spec = "\n".join(
        f"template <> struct MixC<{IDX0 + i}> {{ static constexpr int fam = {fam(c)}, nl = {X.nl(c)}, "
        f"tb = {4 * X.CODE[c][1]}, c256 = {X.CODE[c][2]}; }};  // {c}"
        for i, c in enumerate(CODES))
    return f"""// ---- FITQ-I2: the generic-by-code decode (TQD-ADOPT's lane-plan table form, tools/gen_tqdx.py) ----
enum MixFam {{ SY = 0, Q2 = 1, Q3F2 = 2, Q3F3 = 3, Q3F4 = 4 }};
template <int CD> struct MixC;
{spec}
template <int V> struct MixIC {{ static constexpr int value = V; }};
// lane plans a code (idx 2..6), 20 words a lane: off[6] sh[2] ka[2] kb[2] fsa[2] fma[2] fsb[2] fmb[2]
__device__ const u32 MIX_PLAN[{len(CODES)}][32 * 20] = {{
{(','+chr(10)).join(rows)}
}};
template <int CD>
struct PlanM {{
  u32 off[6], sh[2], ka[2], kb[2], fsa[2], fma[2], fsb[2], fmb[2];
  __device__ __forceinline__ explicit PlanM(int lane) {{
    const u32* r = MIX_PLAN[CD - {IDX0}] + lane * 20;
#pragma unroll
    for (int i = 0; i < 6; i++) off[i] = r[i];
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      sh[j] = r[6 + j]; ka[j] = r[8 + j]; kb[j] = r[10 + j];
      fsa[j] = r[12 + j]; fma[j] = r[14 + j]; fsb[j] = r[16 + j]; fmb[j] = r[18 + j];
    }}
  }}
}};
template <int CD>
__device__ __forceinline__ void ldwm(__amdgpu_buffer_rsrc_t rs, int soff, const PlanM<CD>& P, u32 (&w)[6]) {{
#pragma unroll
  for (int i = 0; i < MixC<CD>::nl; i++) w[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, (int)P.off[i], soff, 0);
}}
__device__ __forceinline__ u32 mix_nib(u32 A) {{ return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu); }}
template <int CD>
__device__ __forceinline__ v2i fragm(const u32 (&w)[6], const PlanM<CD>& P) {{
  constexpr int F = MixC<CD>::fam;
  v2i r;
  if constexpr (F == SY) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]);
      const u32 r1 = x * P.ka[j];
      const u32 m = r1 & 0x87878787u;
      u32 m17;
      asm volatile("v_lshl_add_u32 %0, %1, 4, %1" : "=v"(m17) : "v"(m));
      r[j] = (int)(r1 + m17);
    }}
  }} else if constexpr (F == Q2) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]) & 0x00FFFFFFu;
      const u32 f = (w[4] >> P.fsa[j]) & 0x03030303u;
      r[j] = (int)(mix_nib(x * P.ka[j]) + (f << 2));
    }}
  }} else {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 c = mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu);
      if constexpr (F == Q3F2) {{
        r[j] = (int)(c + (((w[2] >> P.fsa[j]) & 0x03030303u) << 2));
      }} else if constexpr (F == Q3F4) {{
        r[j] = (int)((c << 2) + ((w[2] >> P.fsa[j]) & 0x0F0F0F0Fu) * 3u);
      }} else {{
        const u32 f = ((w[2 + 2 * j] >> P.fsa[j]) & P.fma[j]) | ((w[3 + 2 * j] >> P.fsb[j]) & P.fmb[j]);
        r[j] = (int)((c << 2) + f * 7u);
      }}
    }}
  }}
  return r;
}}
// the record's meta (32 B at {META}): word 3 = gu idx | dn idx << 8 | 0x5D << 24, words 4 / 5 = gu / dn unit bits
template <bool GU>
__device__ __forceinline__ int mix_code(const char* rec) {{
  const u32 c = *(const u32*)(rec + {META}u + 12u);
  return __builtin_amdgcn_readfirstlane((int)(GU ? (c & 0xFFu) : ((c >> 8) & 0xFFu)));
}}
template <bool GU>
__device__ __forceinline__ float mix_ku(const char* rec) {{
  const u32 u = *(const u32*)(rec + {META}u + (GU ? 16u : 20u));
  return __uint_as_float((u32)__builtin_amdgcn_readfirstlane((int)u)) * (1.0f / 256.0f);
}}
// ---- end FITQ-I2 ----

"""


def fn_span(src, name):
    i = src.index(f" void {name}(")
    t = src.rindex("\n", 0, i) + 1
    pt = src.rindex("\n", 0, t - 1) + 1
    if src.startswith("template <", pt):
        t = pt
    b = src.index(") {\n", i) + 2
    d, k = 1, b + 1
    while d:
        if src[k] == "{":
            d += 1
        elif src[k] == "}":
            d -= 1
        k += 1
    return t, b, k  # [t, k) the function; src[b] = its '{'


EPI_CALL = re.compile(r"(\b(?:t4i_epi_l|epi_l|epi)\([^;]*?)\);")


def mix_body(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    head, body = fn[:b - t + 1], fn[b - t + 1:-1]
    gu = "WOFF == 0u"
    pl = "  const Plan4 P(lane);\n"
    assert body.count(pl) == 1, name
    pre, suf = body.split(pl)
    suf = suf.replace("ldw4(", "ldwm<CD>(").replace("frag4(", "fragm<CD>(")
    suf = suf.replace("[3]", "[6]")
    suf = re.sub(r"for \(int i = 0; i < 3; i\+\+\) cw(\[d\])?\[i\] = nw", r"for (int i = 0; i < 6; i++) cw\1[i] = nw", suf)
    assert "[3]" not in suf and "i < 3;" not in suf, name
    out = []
    for ln in suf.split("\n"):
        if "ldwm<CD>(" in ln or "RSRC(" in ln:
            ln = ln.replace(" * 128", " * MixC<CD>::tb")
        out.append(ln)
    suf = EPI_CALL.sub(r"\1, ku_, c256_);", "\n".join(out))
    lam = ("  const int cd_ = mix_code<" + gu + ">(rec);\n"
           "  const float ku_ = mix_ku<" + gu + ">(rec);\n"
           "  auto tail_ = [&](auto cdc_) {\n"
           "    constexpr int CD = decltype(cdc_)::value;\n"
           "    constexpr int c256_ = MixC<CD>::c256;\n"
           "    const PlanM<CD> P(lane);\n"
           + suf.rstrip() + "\n  };\n"
           "  switch (cd_) {\n" + "".join(
               f"    case {IDX0 + i}: tail_(MixIC<{IDX0 + i}>{{}}); break;\n" for i in range(len(CODES)))
           + "    default: __builtin_trap();\n  }\n")
    return src[:t] + head + pre + lam + "}" + src[k:]


def mix_epi_def(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    sig_end = b - t - 2  # ')' before ' {'
    assert fn[sig_end] == ")", name
    fn = fn[:sig_end] + ", const float ku_, const long long c256_" + fn[sig_end:]
    fn = fn.replace("C256", "c256_").replace("KUNIT", "ku_")
    return src[:t] + fn + src[k:]


def derive(src, bodies, epis, gen):
    src = src.replace("#define C256 7296\n", "")
    src = re.sub(r"// the t4 unit[^\n]*\n#define KUNIT [^\n]*\n", "", src)
    assert "#define KUNIT" not in src and "#define C256" not in src
    src = src.replace("__device__ __forceinline__ v8i mmaq(", mixlib() + "__device__ __forceinline__ v8i mmaq(", 1)
    for e in epis:
        src = mix_epi_def(src, e)
    for b in bodies:
        src = mix_body(src, b)
    n1, n2 = src.count("0u, 524288u"), src.count("525568u, 787712u")
    src = src.replace("525568u, 787712u", "787712u, 1180928u").replace("0u, 524288u", "0u, 786432u")
    assert n1 and n2 and "524288u" not in src and "525568u" not in src
    assert "C256" not in src.replace("c256", "") and "KUNIT" not in src
    first = src.index("\n") + 1
    return (f"// GENERATED by tools/gen_tqdmix.py from {gen} -- do not edit. FITQ-I2: the generic-by-code tqd expert "
            "bodies for FITQ's mixed-code tier (tag 5;\n// FITQ by Morrowmake, Apache-2.0; docs/FITQ-IMPORT.md). "
            "The t4 file's text with the code / unit / centre / stride read per record.\n" + src[first:])


def main():
    jobs = [("tqd4.hip", "tqdmix.hip", ["body", "body_pf"], ["epi"]),
            ("tqd4_back.hip", "tqdmix_back.hip", ["t4b_body", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2"],
             ["epi", "epi_l", "t4i_epi_l"])]
    bad = 0
    for a, b, bodies, epis in jobs:
        with open(os.path.join(HIP, a)) as f:
            out = derive(f.read(), bodies, epis, a)
        p = os.path.join(HIP, b)
        if "--check" in sys.argv:
            cur = open(p).read() if os.path.exists(p) else ""
            if cur != out:
                print(f"STALE {b}")
                bad = 1
        else:
            with open(p, "w") as f:
                f.write(out)
            print(f"wrote {p} ({out.count(chr(10))} lines)")
    sys.exit(bad)


if __name__ == "__main__":
    main()
