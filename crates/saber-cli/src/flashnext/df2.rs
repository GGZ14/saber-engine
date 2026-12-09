//! QW4-DFP-A2 (docs/QW4-DFLASH2.md section 4): the incoai Qwen4 DFlash2 drafter ON THE CARD -- the
//! Qwen4 twin of Inkling's `inkling2_df2.rs` (the same op list: the context store fc -> hidden_norm ->
//! each layer's k / v -> k_norm + rope into a 2,048-row ring; the block = [anchor embedding ; the MASK
//! row x 7] through 5 layers of grouped two-tap convs around a symmetric-window attention and the
//! MLP; the head's top 16, the selector's edge scores, the greedy walk) at Qwen4's geometry: hidden
//! 2,048, 16 q / 2 KV heads (GQA 8), FF 6,144, rope theta 1e7, mask 248,077, five taps (19 / 23 / 27 /
//! 31 / 35, shift 1), selector rank 256 / top 16. Kernels `qw4_df2` (`tools/gen_qw4_df2.py`, generated
//! from `ink_df2.hip`), the iu8 projections on INK50's law (`ink_act_q8_b32_v2` + `qw4_df2_i8_w8` on
//! the pack's w8 records), the 27B selector `dflash_selector_score_r256_k16`.
//!
//! Numerics follow the oracle `tools/capture/qw4/qw4df2_oracle.py --quant iu8` (the gate's reference):
//! fc / q / k / v / o / gate / up / down = W8A8 (iu8); the conv kernel projections, the selector's
//! hidden projection and the CONTEXT k / v (the oracle's `kc` / `vc`) unquantized (bf16 weights, f32
//! activations, `qw4_df2_mv_bf16`); the head = the target checkpoint's bf16 `lm_head` (A2's harness
//! form: one card holds the whole vocabulary; round B uses the served W8 head split across ranks). Two
//! documented deviations from the f32 oracle sit in the 27B selector: the hidden projection is rounded
//! to bf16 and the edge dot to bf16 before the unary is added -> a draft can differ at a near-tie.
//!
//! This round is the drafter alone + gate (b) (`saber qw4-df2gate`): the reference taps
//! (`qw4df2_oracle.py rec --taps-out`) are appended up to every anchor and the card's chain-7 drafts
//! compared with `rec --drafts`; the round's device time is measured on a captured graph (b1).

use anyhow::{bail, ensure, Context};
use saber_exec::loader::{FunctionTable, PluginSet};
use saber_exec::LoadCounters;
use saber_hip::{DevicePtr, Event, EventFlags, HipThread, Stream, StreamCaptureMode, StreamFlags};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Qwen4 drafter geometry (checked against the pack's config at load).
pub const D: u64 = 2048;
pub const HQ: u64 = 16;
pub const KVH: u64 = 2;
pub const HD: u64 = 128;
pub const FF: u64 = 6144;
pub const NL: usize = 5;
pub const NTAP: u64 = 5;
pub const CP: u64 = 512;
pub const RANK: u64 = 256;
pub const TOPK: u64 = 16;
pub const BLOCK: u64 = 8;
pub const WINDOW: u64 = 2048;
pub const MASK_ID: u32 = 248_077;
pub const VOCAB: u64 = 248_320;
pub const THETA: f32 = 1e7;
/// The walk's softcap: the drafter has none (`final_logit_softcapping` null); `cap x tanh(s / cap)`
/// at this cap is the identity's order (the walk is an argmax; the oracle's `chain` takes raw scores).
pub const CAP: f32 = 1e6;
/// Context rows a store launch set (the iu8 scratch is sized for it).
pub const APR: u64 = 64;
/// QW4-DFP-B2: the sequences a batched round drafts at once (the serve plane's MAX_SEQS).
pub const MB: u64 = 8;
/// QW4-DFP-B2: the block rows of the widest batched round (the layer scratch is sized for it).
pub const RMAX: u64 = MB * BLOCK;
/// QW4-DFP-B2: the batched round's / append's table bytes: positions [MB] ; slots [MB] ; ptoks
/// [MB][16] ; anchors [MB] ; append positions [APR] ; append slots [APR] (i32 words).
const BTAB: u64 = 4 * (MB + MB + MB * 16 + MB + APR + APR);
/// The plugins the drafter launches.
pub const PLUGINS: [&str; 6] = [
    "qw4_df2",
    "ink_i8",
    "ink_draft",
    "dflash_selector",
    "dflash_head",
    "dflash_topk",
];
/// A2b: the int2 screen's candidates a draft row (FN33's K: `dflash_topk_f32_*_k80`).
pub const SCREEN_K: u64 = 80;
/// A2c: the W8 screen's candidates a row (`qw4_df2_gather128`; the rerank's cap).
pub const W8_SCREEN_K: u64 = 128;
/// A2c: the W8 screen's candidates a 64-column block (16: a block can hold the whole true top 16 --
/// the digit tokens of block 0 overflowed FN33's 8 on ~15 % of rows).
pub const W8_KC: u64 = 16;
/// The int2 scorer's padded rows (one WMMA M tile).
const XR: u64 = saber_kernels::fn33::XROWS as u64;

/// `--head`: the drafter head's form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HeadForm {
    /// A2's control: the bf16 GEMV over the whole vocabulary + `qw4_df2_top16`.
    Bf16,
    /// A2b: FN33's int2 screen (built from the bf16 head at load) -> top 80 -> the EXACT bf16 rerank
    /// (`qw4_df2_rerank16`: each score == the whole-vocab GEMV's bit for bit) -> top 16. A2c: the
    /// screen's recall FAILS (int2 vs exact logits corr 0.85-0.88 = 2-bit / 128-group noise; the true
    /// top 16 sit at int2 ranks into the thousands): kept as the control.
    Int2,
    /// A2c: a W8A8 screen (the head quantized at load by the pack's w8 law, int8 / 32-k bf16 scales;
    /// `ink_act_q8_b32_v2` + `qw4_df2_i8_w8` over the whole vocabulary) -> `qw4_df2_blk8` -> top 80
    /// -> the same exact bf16 rerank -> top 16.
    W8,
}

/// The int2 screen's pack + scratch (A2b).
struct I2 {
    wq: u64,
    s: u64,
    zs: u64,
    xb: u64,
    xs: u64,
    y: u64,
    bmax: u64,
    bidx: u64,
    thresh: u64,
    vals: u64,
    pos: u64,
    cid: u64,
    /// A2c: the W8 screen's head (W8 form; the int2 pack fields are 0 then).
    w8: Option<W>,
}

/// A kernel argument.
#[derive(Debug, Clone, Copy)]
pub enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

/// INK50's wave split for a K (the pack's `iu8` table is checked against it): the largest divisor
/// of K / 128 at or below 16.
pub fn iu8_waves(k: u64) -> u64 {
    let g = (k / 128).max(1);
    (1..=16).rev().find(|d| g % d == 0).unwrap_or(1)
}

fn i(v: u64) -> anyhow::Result<A> {
    Ok(A::I(i32::try_from(v)?))
}

/// One card's HIP state: the stream, the function table, every allocation (kept alive).
pub struct Dev<'h, 'm> {
    pub hip: &'h HipThread,
    pub st: Stream,
    table: FunctionTable<'m>,
    plugin_of: BTreeMap<String, String>,
    mem: Vec<DevicePtr>,
    pub bytes: u64,
    pub launches: u64,
}

impl<'h, 'm> Dev<'h, 'm> {
    pub fn new(hip: &'h HipThread, ps: &'m PluginSet) -> anyhow::Result<Self> {
        let mut plugin_of = BTreeMap::new();
        for p in ps.plugins() {
            for k in &p.manifest.kernel {
                plugin_of.insert(k.name.clone(), p.facts.plugin.clone());
            }
        }
        Ok(Self {
            hip,
            st: hip.create_stream(StreamFlags::NonBlocking)?,
            table: ps.functions(hip)?,
            plugin_of,
            mem: Vec::new(),
            bytes: 0,
            launches: 0,
        })
    }

    /// A zeroed device allocation (256-byte aligned by the runtime); its address.
    pub fn alloc(&mut self, bytes: u64) -> anyhow::Result<u64> {
        let p = self.hip.malloc(bytes.max(256))?;
        self.hip.memset(&p, 0, &self.st)?;
        let a = p.addr().as_u64();
        self.bytes += p.len();
        self.mem.push(p);
        Ok(a)
    }

    fn find(&self, addr: u64, len: u64) -> anyhow::Result<(&DevicePtr, u64)> {
        for d in &self.mem {
            let b = d.addr().as_u64();
            if addr >= b && addr + len <= b + d.len() {
                return Ok((d, addr - b));
            }
        }
        bail!("df2: {addr:#x} (+{len}) in none of the drafter's allocations")
    }

    pub fn write(&self, addr: u64, bytes: &[u8]) -> anyhow::Result<()> {
        let (d, off) = self.find(addr, bytes.len() as u64)?;
        self.hip.memcpy_h2d_at_blocking(d, off, bytes, &self.st)?;
        Ok(())
    }

    pub fn read(&self, addr: u64, len: u64) -> anyhow::Result<Vec<u8>> {
        let (d, off) = self.find(addr, len)?;
        let mut v = vec![0u8; usize::try_from(len)?];
        self.hip.memcpy_d2h_at_blocking(&mut v, d, off, &self.st)?;
        Ok(v)
    }

    /// Upload `bytes` into a fresh allocation.
    pub fn upload(&mut self, bytes: &[u8]) -> anyhow::Result<u64> {
        let a = self.alloc(bytes.len() as u64)?;
        self.write(a, bytes)?;
        Ok(a)
    }

    pub fn launch(
        &mut self,
        sym: &str,
        grid: [u64; 3],
        block: u32,
        args: &[A],
    ) -> anyhow::Result<()> {
        let plugin = self
            .plugin_of
            .get(sym)
            .with_context(|| format!("{sym}: in none of {PLUGINS:?}"))?;
        let (f, d) = self.table.get(plugin, sym).context("table")?;
        let exp: Vec<_> = d
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        ensure!(
            exp.len() == args.len(),
            "{sym}: {} explicit args declared, {} given",
            exp.len(),
            args.len()
        );
        let mut img = vec![0u8; d.kernarg_segment_size as usize];
        for (a, v) in exp.iter().zip(args) {
            let o = a.offset as usize;
            let b: Vec<u8> = match v {
                A::P(x) => x.to_le_bytes().to_vec(),
                A::I(x) => x.to_le_bytes().to_vec(),
                A::L(x) => x.to_le_bytes().to_vec(),
                A::F(x) => x.to_le_bytes().to_vec(),
            };
            ensure!(
                b.len() == a.size as usize && o + b.len() <= img.len(),
                "{sym}: arg {:?} is {} B, given {} B",
                a.name,
                a.size,
                b.len()
            );
            img[o..o + b.len()].copy_from_slice(&b);
        }
        let g = grid.map(|x| u32::try_from(x).expect("grid"));
        self.hip
            .launch(f, g, [block, 1, 1], 0, &self.st, &mut img)?;
        self.launches += 1;
        Ok(())
    }
}

/// A projection weight: bf16 rows `[n, k]` (`sc` 0) or INK14's 8-bit record (int8 codes `[n, k]`
/// at `addr`, bf16 scales `[n, k / 32]` at `sc`) with its iu8 wave split.
#[derive(Debug, Clone, Copy)]
pub struct W {
    pub addr: u64,
    pub sc: u64,
    pub n: u64,
    pub k: u64,
    pub waves: u64,
}

struct Layer {
    ln1: u64,
    ln2: u64,
    qn: u64,
    kn: u64,
    q: W,
    k: W,
    v: W,
    kb: W,
    vb: W,
    o: W,
    gate: W,
    up: W,
    down: W,
    kpa: W,
    kpm: W,
    ba: u64,
    bm: u64,
}

/// The drafter on one card: weights, the context ring, the fixed buffers.
pub struct Df2 {
    l: Vec<Layer>,
    fc: W,
    hn: u64,
    norm: u64,
    hp: W,
    pcb: u64,
    scb: u64,
    head: W,
    i2: Option<I2>,
    /// A2b's layer kernels (`qw4_df2_attn4`, `qw4_df2_mv_ks` for the kernel / selector projections);
    /// false = A2's (`qw4_df2_attn`, `qw4_df2_mv_bf16`), the control.
    pub fast: bool,
    eps: f32,
    // context ring: per layer K, V [WINDOW][KVH * HD] f32 (the current context's)
    kc: Vec<u64>,
    vc: Vec<u64>,
    /// QW4-DFP-B2: per layer the rings of all `nslots` contexts (context s at + s x `cstride`)
    kc0: Vec<u64>,
    vc0: Vec<u64>,
    cstride: u64,
    nslots: u64,
    /// QW4-DFP-B2: the batched round's / append's tables (`BTAB`)
    pub btab: u64,
    /// tap rows staged for a store, [NTAP][APR][D] f32
    pub taps: u64,
    // scratch
    acat: u64,
    ax: u64,
    axn: u64,
    ak: u64,
    av: u64,
    iqa: u64,
    isa: u64,
    /// the block's residual [BLOCK][D] (row 0 = the anchor's embedding, rows 1.. the mask row's)
    pub hres: u64,
    n1: u64,
    ca: u64,
    a: u64,
    q: u64,
    kk: u64,
    vv: u64,
    o: u64,
    t: u64,
    g: u64,
    u: u64,
    out: u64,
    pub lg: u64,
    cand: u64,
    unary: u64,
    hpf: u64,
    hpb: u64,
    pub scores: u64,
    /// [0] = the context store's first position; [1] = the block's anchor position
    pub ppos: u64,
    /// word 0 = the anchor id; the walk's ids in words 1..7, f32 top-1 probabilities in 9..15
    pub ptoks: u64,
    pub mask_row: Vec<u8>,
}

fn manifest(dir: &Path) -> anyhow::Result<Value> {
    Ok(serde_json::from_str(
        &std::fs::read_to_string(dir.join("manifest.json"))
            .with_context(|| format!("{}: no drafter pack manifest", dir.display()))?,
    )?)
}

fn rec_bytes(dir: &Path, man: &Value, name: &str, es: u64) -> anyhow::Result<(Vec<u8>, Vec<u64>)> {
    let r = &man["records"][name];
    let f = r["file"]
        .as_str()
        .with_context(|| format!("pack record {name}"))?;
    let shape: Vec<u64> = r["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let b = std::fs::read(dir.join(f)).with_context(|| format!("{name}: {f}"))?;
    ensure!(
        b.len() as u64 == shape.iter().product::<u64>() * es,
        "{name}: {} B for shape {shape:?}",
        b.len()
    );
    Ok((b, shape))
}

/// A safetensors tensor's bytes (`rows` = an optional row range of a 2-D tensor).
pub fn st_tensor(ck: &Path, name: &str, rows: Option<(u64, u64)>) -> anyhow::Result<Vec<u8>> {
    let idx: Value = serde_json::from_str(&std::fs::read_to_string(
        ck.join("model.safetensors.index.json"),
    )?)?;
    let file = idx["weight_map"][name]
        .as_str()
        .with_context(|| format!("{name}: not in the checkpoint index"))?;
    let mut f = std::fs::File::open(ck.join(file))?;
    let mut h8 = [0u8; 8];
    f.read_exact(&mut h8)?;
    let hl = u64::from_le_bytes(h8);
    let mut hb = vec![0u8; usize::try_from(hl)?];
    f.read_exact(&mut hb)?;
    let h: Value = serde_json::from_slice(&hb)?;
    let t = &h[name];
    ensure!(
        t["dtype"].as_str() == Some("BF16"),
        "{name}: {:?}",
        t["dtype"]
    );
    let off: Vec<u64> = t["data_offsets"]
        .as_array()
        .context("data_offsets")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let shape: Vec<u64> = t["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let (mut a, mut n) = (off[0], off[1] - off[0]);
    if let Some((r0, r1)) = rows {
        ensure!(
            shape.len() == 2 && r1 <= shape[0] && r0 < r1,
            "{name}: rows {r0}..{r1}"
        );
        let rb = shape[1] * 2;
        a += r0 * rb;
        n = (r1 - r0) * rb;
    }
    f.seek(SeekFrom::Start(8 + hl + a))?;
    let mut v = vec![0u8; usize::try_from(n)?];
    f.read_exact(&mut v)?;
    Ok(v)
}

/// Embedding rows as f32 bytes (one header parse, one seek a row).
pub fn embed_rows(ck: &Path, ids: &[u32]) -> anyhow::Result<BTreeMap<u32, Vec<u8>>> {
    let name = "model.language_model.embed_tokens.weight";
    let idx: Value = serde_json::from_str(&std::fs::read_to_string(
        ck.join("model.safetensors.index.json"),
    )?)?;
    let file = idx["weight_map"][name]
        .as_str()
        .context("embedding not in the index")?;
    let mut f = std::fs::File::open(ck.join(file))?;
    let mut h8 = [0u8; 8];
    f.read_exact(&mut h8)?;
    let hl = u64::from_le_bytes(h8);
    let mut hb = vec![0u8; usize::try_from(hl)?];
    f.read_exact(&mut hb)?;
    let h: Value = serde_json::from_slice(&hb)?;
    ensure!(h[name]["dtype"].as_str() == Some("BF16"), "embedding dtype");
    ensure!(
        h[name]["shape"] == serde_json::json!([VOCAB, D]),
        "embedding shape {:?}",
        h[name]["shape"]
    );
    let base = 8
        + hl
        + h[name]["data_offsets"][0]
            .as_u64()
            .context("data_offsets")?;
    let mut out = BTreeMap::new();
    let mut b = vec![0u8; (D * 2) as usize];
    for &id in ids {
        if out.contains_key(&id) {
            continue;
        }
        ensure!(u64::from(id) < VOCAB, "token {id}");
        f.seek(SeekFrom::Start(base + u64::from(id) * D * 2))?;
        f.read_exact(&mut b)?;
        let mut o = Vec::with_capacity(b.len() * 2);
        for c in b.chunks_exact(2) {
            o.extend_from_slice(&[0, 0, c[0], c[1]]);
        }
        out.insert(id, o);
    }
    Ok(out)
}

impl Df2 {
    /// Load the `ink2-dflash2/1` pack (iu8 form) + the target checkpoint's bf16 head and MASK row.
    #[allow(clippy::too_many_lines)]
    pub fn load(
        c: &mut Dev<'_, '_>,
        pack: &Path,
        ck: &Path,
        form: HeadForm,
        nslots: u64,
    ) -> anyhow::Result<Self> {
        let man = manifest(pack)?;
        ensure!(
            man["format"].as_str() == Some(super::df2spec::PACK_FORMAT),
            "{}: not an {} pack",
            pack.display(),
            super::df2spec::PACK_FORMAT
        );
        let geo = super::df2spec::parse_manifest(&man)?;
        ensure!(
            geo.hidden == D
                && geo.heads == HQ
                && geo.kv_heads == KVH
                && geo.head_dim == HD
                && geo.ffn == FF
                && geo.layers == NL as u64
                && geo.taps.len() as u64 == NTAP
                && geo.mask_id == u64::from(MASK_ID)
                && geo.selector_rank == RANK
                && geo.selector_top_k == TOPK
                && geo.window == WINDOW
                && (geo.rope_theta - f64::from(THETA)).abs() < 1.0,
            "drafter geometry {geo:?} is not the Qwen4 runtime's"
        );
        let eps = man["config"]["rms_norm_eps"]
            .as_f64()
            .context("rms_norm_eps")? as f32;
        let iu8 = &man["iu8"];
        ensure!(
            iu8["law"]
                .as_str()
                .is_some_and(|l| l.starts_with("ink50-iu8/1")),
            "pack has no iu8 section"
        );
        let bf = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<W> {
            let (b, s) = rec_bytes(pack, &man, name, 2)?;
            ensure!(s.len() == 2, "{name}: {s:?}");
            Ok(W {
                addr: c.upload(&b)?,
                sc: 0,
                n: s[0],
                k: s[1],
                waves: 0,
            })
        };
        let vec_ = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<u64> {
            let (b, _) = rec_bytes(pack, &man, name, 2)?;
            c.upload(&b)
        };
        let w8 = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<W> {
            let (b, s) = rec_bytes(pack, &man, &format!("{name}.w8"), 1)?;
            let (bs, ss) = rec_bytes(pack, &man, &format!("{name}.w8s"), 2)?;
            ensure!(
                s.len() == 2 && ss == vec![s[0], s[1] / 32],
                "{name}: w8 {s:?} / {ss:?}"
            );
            let waves = iu8["records"][name]["waves"]
                .as_u64()
                .with_context(|| format!("{name}: no iu8 wave split"))?;
            ensure!(waves == iu8_waves(s[1]), "{name}: waves {waves}");
            Ok(W {
                addr: c.upload(&b)?,
                sc: c.upload(&bs)?,
                n: s[0],
                k: s[1],
                waves,
            })
        };
        let mut l = Vec::new();
        for li in 0..NL {
            let p = format!("layers.{li}.");
            let g = |s: &str| format!("{p}{s}");
            l.push(Layer {
                ln1: vec_(c, &g("input_layernorm.weight"))?,
                ln2: vec_(c, &g("post_attention_layernorm.weight"))?,
                qn: vec_(c, &g("self_attn.q_norm.weight"))?,
                kn: vec_(c, &g("self_attn.k_norm.weight"))?,
                q: w8(c, &g("self_attn.q_proj.weight"))?,
                k: w8(c, &g("self_attn.k_proj.weight"))?,
                v: w8(c, &g("self_attn.v_proj.weight"))?,
                kb: bf(c, &g("self_attn.k_proj.weight"))?,
                vb: bf(c, &g("self_attn.v_proj.weight"))?,
                o: w8(c, &g("self_attn.o_proj.weight"))?,
                gate: w8(c, &g("mlp.gate_proj.weight"))?,
                up: w8(c, &g("mlp.up_proj.weight"))?,
                down: w8(c, &g("mlp.down_proj.weight"))?,
                kpa: bf(c, &g("attention_conv.kernel_projection.weight"))?,
                kpm: bf(c, &g("mlp_conv.kernel_projection.weight"))?,
                ba: vec_(c, &g("attention_conv.base_kernel"))?,
                bm: vec_(c, &g("mlp_conv.base_kernel"))?,
            });
            ensure!(
                l[li].kpa.n == CP && l[li].q.n == HQ * HD && l[li].k.n == KVH * HD,
                "layer {li} shapes"
            );
        }
        let fc = w8(c, "fc.weight")?;
        ensure!(fc.k == NTAP * D && fc.n == D, "fc {fc:?}");
        let hn = vec_(c, "hidden_norm.weight")?;
        let norm = vec_(c, "norm.weight")?;
        let hp = bf(c, "candidate_selector.hidden_projection.weight")?;
        let pcb = vec_(c, "candidate_selector.predecessor_codebook")?;
        let scb = vec_(c, "candidate_selector.successor_codebook")?;
        let hb = st_tensor(ck, "lm_head.weight", None)?;
        ensure!(hb.len() as u64 == VOCAB * D * 2, "lm_head {} B", hb.len());
        let head = W {
            addr: c.upload(&hb)?,
            sc: 0,
            n: VOCAB,
            k: D,
            waves: 0,
        };
        let i2 = if form == HeadForm::W8 {
            // A2c: the pack's w8 law (build_ink2_dflash2.py `quant_w8`) on every head row: per 32 k
            // the smallest bf16 scale >= amax / 127, code = round-half-even(w / scale) clamped +-127
            let n = (VOCAB * D) as usize;
            let (mut q, mut sv) = (vec![0u8; n], Vec::with_capacity(n / 32 * 2));
            for (blk, qb) in hb.chunks_exact(64).zip(q.chunks_exact_mut(32)) {
                let w: Vec<f32> = blk
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                    .collect();
                let t = w.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let mut s16 = (t.to_bits() >> 16) as u16;
                if f32::from_bits(u32::from(s16) << 16) < t {
                    s16 += 1;
                }
                let sc = f32::from_bits(u32::from(s16) << 16);
                for (o, &v) in qb.iter_mut().zip(&w) {
                    let c = if sc == 0.0 {
                        0.0
                    } else {
                        (v / sc).round_ties_even().clamp(-127.0, 127.0)
                    };
                    *o = (c as i8) as u8;
                }
                sv.extend_from_slice(&s16.to_le_bytes());
            }
            let nbk = u64::from(saber_kernels::fn33::nblk(VOCAB as u32)) * W8_KC;
            Some(I2 {
                wq: 0,
                s: 0,
                zs: 0,
                xb: 0,
                xs: 0,
                y: 0,
                bmax: c.alloc(RMAX * nbk * 4)?,
                bidx: c.alloc(RMAX * nbk * 4)?,
                thresh: c.alloc(RMAX * 8)?,
                vals: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                pos: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                cid: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                w8: Some(W {
                    addr: c.upload(&q)?,
                    sc: c.upload(&sv)?,
                    n: VOCAB,
                    k: D,
                    waves: iu8_waves(D),
                }),
            })
        } else if form == HeadForm::Int2 {
            // FN33's host law (`fn33::quant_row_at`, asymmetric 2-bit per (row, 128 group)) on every row
            use saber_kernels::fn33::{nblk, ng_at, quant_row_at, row_bytes_at, KC};
            let (ng, rb) = (ng_at(D as usize), row_bytes_at(D as usize));
            let n = VOCAB as usize;
            let (mut wq, mut sv, mut zv) = (
                Vec::with_capacity(n * rb),
                Vec::with_capacity(n * ng * 2),
                Vec::with_capacity(n * ng * 2),
            );
            let mut row = vec![0u16; D as usize];
            for r in 0..n {
                for (j, w) in row.iter_mut().enumerate() {
                    let o = (r * D as usize + j) * 2;
                    *w = u16::from_le_bytes([hb[o], hb[o + 1]]);
                }
                let (q, s_, z) = quant_row_at(&row);
                wq.extend_from_slice(&q);
                sv.extend(s_.iter().flat_map(|v| v.to_le_bytes()));
                zv.extend(z.iter().flat_map(|v| v.to_le_bytes()));
            }
            let nbk = u64::from(nblk(VOCAB as u32) * KC);
            Some(I2 {
                wq: c.upload(&wq)?,
                s: c.upload(&sv)?,
                zs: c.upload(&zv)?,
                xb: c.alloc(XR * D * 2)?,
                xs: c.alloc(XR * ng as u64 * 4)?,
                y: c.alloc(XR * VOCAB * 2)?,
                bmax: c.alloc(XR * nbk * 4)?,
                bidx: c.alloc(XR * nbk * 4)?,
                thresh: c.alloc(BLOCK * 8)?,
                vals: c.alloc(BLOCK * SCREEN_K * 4)?,
                pos: c.alloc(BLOCK * SCREEN_K * 4)?,
                cid: c.alloc(BLOCK * SCREEN_K * 4)?,
                w8: None,
            })
        } else {
            None
        };
        drop(hb);
        let mask_row = embed_rows(ck, &[MASK_ID])?
            .remove(&MASK_ID)
            .context("mask row")?;
        let f = 4u64;
        // QW4-DFP-B2: every layer's rings of all `nslots` contexts in one strided buffer (the
        // batched round's attention / append index a context by its slot table)
        let nslots = nslots.max(1);
        let cstride = WINDOW * KVH * HD * f;
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        for _ in 0..NL {
            kc.push(c.alloc(nslots * cstride)?);
            vc.push(c.alloc(nslots * cstride)?);
        }
        let m = if form == HeadForm::W8 { RMAX } else { BLOCK };
        Ok(Self {
            fc,
            hn,
            norm,
            hp,
            pcb,
            scb,
            head,
            i2,
            fast: true,
            eps,
            kc0: kc.clone(),
            vc0: vc.clone(),
            cstride,
            nslots,
            btab: c.alloc(BTAB)?,
            kc,
            vc,
            taps: c.alloc(NTAP * APR * D * f)?,
            acat: c.alloc(APR * NTAP * D * f)?,
            ax: c.alloc(APR * D * f)?,
            axn: c.alloc(APR * D * f)?,
            ak: c.alloc(APR * KVH * HD * f)?,
            av: c.alloc(APR * KVH * HD * f)?,
            iqa: c.alloc(APR * FF.max(NTAP * D))?,
            isa: c.alloc(APR * FF.max(NTAP * D) / 32 * f)?,
            hres: c.alloc(m * D * f)?,
            n1: c.alloc(m * D * f)?,
            ca: c.alloc(m * CP * f)?,
            a: c.alloc(m * D * f)?,
            q: c.alloc(m * HQ * HD * f)?,
            kk: c.alloc(m * KVH * HD * f)?,
            vv: c.alloc(m * KVH * HD * f)?,
            o: c.alloc(m * HQ * HD * f)?,
            t: c.alloc(m * D * f)?,
            g: c.alloc(m * FF * f)?,
            u: c.alloc(m * FF * f)?,
            out: c.alloc(m * D * f)?,
            lg: c.alloc(m * VOCAB * f)?,
            cand: c.alloc(m * TOPK * 8)?,
            unary: c.alloc(m * TOPK * f)?,
            hpf: c.alloc(m * RANK * f)?,
            hpb: c.alloc(m * RANK * 2)?,
            scores: c.alloc(m * TOPK * TOPK * f)?,
            ppos: c.alloc(64)?,
            ptoks: c.alloc(64)?,
            mask_row,
            l,
        })
    }

    /// `out[m][n] = a[m][k] x w^T` -- bf16 weights on `qw4_df2_mv_bf16`.
    #[allow(clippy::too_many_arguments)]
    fn mv(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        lda: u64,
        m: u64,
        w: &W,
        out: u64,
        ldo: u64,
    ) -> anyhow::Result<()> {
        ensure!(w.sc == 0 && w.k % 256 == 0, "mv {w:?}");
        c.launch(
            "qw4_df2_mv_bf16",
            [w.n.div_ceil(8), m.div_ceil(8), 1],
            256,
            &[
                A::P(a),
                i(lda)?,
                A::P(w.addr),
                i(w.k)?,
                A::P(out),
                i(ldo)?,
                i(m)?,
                i(w.n)?,
            ],
        )
    }

    /// A small-N projection: `qw4_df2_mv_ks` (K split 4 ways) under `fast`, else [`Self::mv`].
    #[allow(clippy::too_many_arguments)]
    fn mvp(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        lda: u64,
        m: u64,
        w: &W,
        out: u64,
        ldo: u64,
    ) -> anyhow::Result<()> {
        if !self.fast {
            return self.mv(c, a, lda, m, w, out, ldo);
        }
        ensure!(w.sc == 0 && w.k % 1024 == 0, "mv_ks {w:?}");
        c.launch(
            "qw4_df2_mv_ks",
            [w.n.div_ceil(2), m.div_ceil(8), 1],
            256,
            &[
                A::P(a),
                i(lda)?,
                A::P(w.addr),
                i(w.k)?,
                A::P(out),
                i(ldo)?,
                i(m)?,
                i(w.n)?,
            ],
        )
    }

    /// INK50's W8A8: the rows' int8 codes a 32-k block once, then `qw4_df2_i8_w8` on each record.
    fn gl(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        m: u64,
        k: u64,
        ws: &[(&W, u64, u64)],
    ) -> anyhow::Result<()> {
        ensure!(
            m <= APR && k % 128 == 0 && k <= FF.max(NTAP * D),
            "iu8: {m} rows (k {k})"
        );
        c.launch(
            "ink_act_q8_b32_v2",
            [(m * (k / 32) * 4).div_ceil(256), 1, 1],
            256,
            &[A::P(a), i(k)?, A::P(self.iqa), A::P(self.isa), i(m)?, i(k)?],
        )?;
        for &(w, out, ldc) in ws {
            ensure!(
                w.sc != 0 && w.k == k && w.addr % 16 == 0,
                "iu8: {w:?} (k {k})"
            );
            // QW4-DFP-B2: past one m-tile the m-adjacent grid (`qw4_df2_i8_w8m`, the same math)
            let (sym, grid) = if m > 16 {
                ("qw4_df2_i8_w8m", [m.div_ceil(16), w.n.div_ceil(16), 1])
            } else {
                ("qw4_df2_i8_w8", [w.n.div_ceil(16), m.div_ceil(16), 1])
            };
            c.launch(
                sym,
                grid,
                u32::try_from(32 * w.waves)?,
                &[
                    A::P(self.iqa),
                    A::P(self.isa),
                    A::P(w.addr),
                    i(k)?,
                    A::P(w.sc),
                    i(k / 32)?,
                    A::P(out),
                    i(ldc)?,
                    i(m)?,
                    i(w.n)?,
                    i(k)?,
                    A::I(0),
                ],
            )?;
        }
        Ok(())
    }

    /// The context store of `m` (<= APR) tap rows staged at `taps` (plane stride APR x D) at
    /// positions ppos[0] + r: fc -> hidden_norm -> per layer K = rope(k_norm(k x)), V = v x (the
    /// unquantized k / v, the oracle's `kc` / `vc`) into the ring.
    pub fn store(&self, c: &mut Dev<'_, '_>, m: u64) -> anyhow::Result<()> {
        self.store_from(c, m, None)
    }

    /// [`Self::store`] whose tap rows come from `src` = (a bf16 [NTAP][rows][D] buffer, rows, row0)
    /// (QW4-DFP-A4: the engine's tap buffer read in place by `qw4_df2_cat5h`, no host stage); `None`
    /// = the f32 rows staged at `taps` (A2's gate, A3's append).
    pub fn store_from(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
    ) -> anyhow::Result<()> {
        self.store_impl(c, m, src, false)
    }

    /// QW4-DFP-B2: the batched append -- the `m` tap rows of `src` (as [`Self::store_from`]), row r
    /// at position `btab` append-position r into context `btab` append-slot r (< 0: skipped; the
    /// rows a verify rejected). Every row's math is [`Self::store_from`]'s (row-independent).
    pub fn store_batch(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
    ) -> anyhow::Result<()> {
        self.store_impl(c, m, src, true)
    }

    fn store_impl(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
        batch: bool,
    ) -> anyhow::Result<()> {
        ensure!((1..=APR).contains(&m), "store of {m} rows");
        // (positions, div, slots, the ring bases, the context stride in floats)
        let (ppos, div, slots, sstride) = if batch {
            (
                self.btab + Self::T_APOS,
                1i32,
                self.btab + Self::T_ASLOT,
                i64::try_from(self.cstride / 4)?,
            )
        } else {
            (self.ppos, 1 << 30, 0, 0)
        };
        let (sym, taps, plane, row0) = match src {
            Some((b, rows, r0)) => ("qw4_df2_cat5h", b, rows * D, r0),
            None => ("qw4_df2_cat5", self.taps, APR * D, 0),
        };
        c.launch(
            sym,
            [m, NTAP * D / 256, 1],
            256,
            &[
                A::P(taps),
                A::L(i64::try_from(plane)?),
                A::I(i32::try_from(row0)?),
                A::P(self.acat),
            ],
        )?;
        self.gl(c, self.acat, m, NTAP * D, &[(&self.fc, self.ax, D)])?;
        c.launch(
            "qw4_df2_rms",
            [m, 1, 1],
            256,
            &[
                A::P(self.ax),
                i(D)?,
                A::P(self.hn),
                A::P(self.axn),
                i(D)?,
                A::F(self.eps),
            ],
        )?;
        let row = KVH * HD;
        for (li, lw) in self.l.iter().enumerate() {
            self.mv(c, self.axn, D, m, &lw.kb, self.ak, row)?;
            self.mv(c, self.axn, D, m, &lw.vb, self.av, row)?;
            c.launch(
                "qw4_df2_hnr",
                [m, KVH, 1],
                64,
                &[
                    A::P(self.ak),
                    i(row)?,
                    A::P(lw.kn),
                    A::P(ppos),
                    A::I(div),
                    A::I(0),
                    A::F(THETA),
                    A::F(self.eps),
                ],
            )?;
            let (kd, vd) = if batch {
                (self.kc0[li], self.vc0[li])
            } else {
                (self.kc[li], self.vc[li])
            };
            for (src, dst) in [(self.ak, kd), (self.av, vd)] {
                c.launch(
                    "qw4_df2_ring",
                    [m, row / 256, 1],
                    256,
                    &[
                        A::P(src),
                        i(row)?,
                        A::P(dst),
                        A::L(sstride),
                        i(row)?,
                        A::P(ppos),
                        A::I(div),
                        A::I(0),
                        A::P(slots),
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// The head of `k` draft rows (`out`): the candidates + unary scores of each row's top 16 into
    /// `cand` / `unary`. `int2` = A2b's screen + exact rerank; else A2's whole-vocab bf16 GEMV.
    pub fn head(&self, c: &mut Dev<'_, '_>, k: u64, int2: bool) -> anyhow::Result<()> {
        if !int2 {
            self.mv(c, self.out, D, k, &self.head, self.lg, VOCAB)?;
            return c.launch(
                "qw4_df2_top16",
                [k, 1, 1],
                256,
                &[
                    A::P(self.lg),
                    i(VOCAB)?,
                    i(VOCAB)?,
                    A::P(0),
                    A::P(self.cand),
                    A::P(self.unary),
                ],
            );
        }
        use saber_kernels::fn33::{nblk, KC};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let nb = u64::from(nblk(VOCAB as u32));
        let nbk = nb * u64::from(KC);
        if let Some(w8) = &h.w8 {
            ensure!(k <= RMAX, "{k} rows past the W8 screen's scratch");
            // A2c: the W8A8 screen's logits into `lg`, then each 64-column block's top 8
            self.gl(c, self.out, k, D, &[(w8, self.lg, VOCAB)])?;
            c.launch(
                "qw4_df2_blk8",
                [nb, k, 1],
                32,
                &[
                    A::P(self.lg),
                    i(VOCAB)?,
                    i(VOCAB)?,
                    i(nb)?,
                    A::P(h.bmax),
                    A::P(h.bidx),
                    i(W8_KC)?,
                ],
            )?;
            return self.screen_tail(c, k, nb * W8_KC);
        }
        ensure!(k <= XR, "{k} rows past the screen's tile");
        self.int2_screen(c, k)?;
        self.screen_tail(c, k, nbk)
    }

    /// A2b's int2 screen of `k` rows: bf16 rows, group sums, the scorer's block top 8 (bmax / bidx).
    fn int2_screen(&self, c: &mut Dev<'_, '_>, k: u64) -> anyhow::Result<()> {
        use saber_kernels::fn33::{nblk, ng_at, row_bytes_at};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let ng = ng_at(D as usize) as u64;
        let nb = u64::from(nblk(VOCAB as u32));
        c.launch(
            "qw4_df2_f2bf",
            [(k * D).div_ceil(256), 1, 1],
            256,
            &[A::P(self.out), A::P(h.xb), i(k * D)?],
        )?;
        c.launch(
            "dflash_head_group_sum_g128",
            [(XR * ng).div_ceil(8), 1, 1],
            256,
            &[A::P(h.xb), A::P(h.xs), i(XR)?, i(D)?, i(ng)?],
        )?;
        c.launch(
            "dflash_draft_head_int2_m16n64x2g128_lx_topk",
            [nb.div_ceil(2), 1, 1],
            128,
            &[
                A::P(h.xb),
                A::P(h.xs),
                A::P(h.wq),
                A::P(h.s),
                A::P(h.zs),
                A::P(h.y),
                A::P(h.bmax),
                A::P(h.bidx),
                i(XR)?,
                i(VOCAB)?,
                i(D)?,
                i(row_bytes_at(D as usize) as u64)?,
                i(ng)?,
                i(ng)?,
                i(nb)?,
            ],
        )
    }

    /// The screen's tail (both forms): the top 80 block maxima -> their columns -> the exact bf16
    /// rerank -> top 16 into `cand` / `unary`.
    fn screen_tail(&self, c: &mut Dev<'_, '_>, k: u64, nbk: u64) -> anyhow::Result<()> {
        let h = self.i2.as_ref().context("the screen is not loaded")?;
        // A2c: the W8 screen keeps 128 candidates (its 80 missed the true top 16 on ~4 % of rows)
        let (kk, gather) = if h.w8.is_some() {
            (W8_SCREEN_K, "qw4_df2_gather128")
        } else {
            (SCREEN_K, "dflash_topk_f32_gather_k80")
        };
        c.launch(
            "dflash_topk_f32_thresh_k80",
            [k, 1, 1],
            1024,
            &[A::P(h.bmax), A::P(h.thresh), i(k)?, i(nbk)?, i(kk)?],
        )?;
        c.launch(
            gather,
            [k, 1, 1],
            1024,
            &[
                A::P(h.bmax),
                A::P(h.thresh),
                A::P(h.vals),
                A::P(h.pos),
                i(k)?,
                i(nbk)?,
                i(kk)?,
            ],
        )?;
        c.launch(
            "dflash_head_cand_gather",
            [(k * kk).div_ceil(256), 1, 1],
            256,
            &[
                A::P(h.bidx),
                A::P(h.pos),
                A::P(h.cid),
                i(k)?,
                i(nbk)?,
                i(kk)?,
            ],
        )?;
        c.launch(
            "qw4_df2_rerank16",
            [k, 1, 1],
            256,
            &[
                A::P(self.out),
                i(D)?,
                A::P(self.head.addr),
                i(D)?,
                A::P(h.cid),
                i(kk)?,
                A::P(self.cand),
                A::P(self.unary),
            ],
        )
    }

    /// A2c diagnostic: the int2 screen's FULL scores (`..._lx`, not `_topk`) of the `k` rows of
    /// `h.xb` (the last int2 [`Self::head`]'s inputs) as f32, rows of VOCAB; + the screen's 80
    /// candidate ids a row.
    fn screen_diag(&self, c: &mut Dev<'_, '_>, k: u64) -> anyhow::Result<(Vec<f32>, Vec<i32>)> {
        use saber_kernels::fn33::{nblk, ng_at, row_bytes_at};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let cid: Vec<i32> = c
            .read(h.cid, k * SCREEN_K * 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let ng = ng_at(D as usize) as u64;
        let nb = u64::from(nblk(VOCAB as u32));
        c.launch(
            "dflash_draft_head_int2_m16n64x2g128_lx",
            [nb.div_ceil(2), 1, 1],
            128,
            &[
                A::P(h.xb),
                A::P(h.xs),
                A::P(h.wq),
                A::P(h.s),
                A::P(h.zs),
                A::P(h.y),
                A::P(h.bmax),
                A::P(h.bidx),
                i(XR)?,
                i(VOCAB)?,
                i(D)?,
                i(row_bytes_at(D as usize) as u64)?,
                i(ng)?,
                i(ng)?,
                i(nb)?,
            ],
        )?;
        let y: Vec<f32> = c
            .read(h.y, k * VOCAB * 2)?
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        Ok((y, cid))
    }

    /// The block pass at b1 (anchor position = ppos[1], anchor id = ptoks[0], `hres` written): the
    /// 7 drafts + their top-1 probabilities into `ptoks`. `marks` = events recorded after the layers
    /// and after the head GEMM (the timing split).
    #[allow(clippy::too_many_lines)]
    pub fn round(
        &self,
        c: &mut Dev<'_, '_>,
        marks: Option<(&Event, &Event)>,
    ) -> anyhow::Result<()> {
        let m = BLOCK;
        let k = BLOCK - 1;
        let pp = self.ppos + 4;
        let (kstride, scale) = (0i64, (HD as f32).powf(-0.5));
        for (li, lw) in self.l.iter().enumerate() {
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln1),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpa, self.ca, CP)?;
            let conv =
                |c: &mut Dev<'_, '_>, x: u64, cf: u64, base: u64, side: i32, out: u64, acc: i32| {
                    c.launch(
                        "qw4_df2_conv",
                        [m, D / 256, 1],
                        256,
                        &[
                            A::P(x),
                            i(D)?,
                            A::P(cf),
                            A::P(base),
                            A::I(side),
                            A::P(out),
                            i(D)?,
                            A::I(acc),
                        ],
                    )
                };
            conv(c, self.n1, self.ca, lw.ba, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[
                    (&lw.q, self.q, HQ * HD),
                    (&lw.k, self.kk, KVH * HD),
                    (&lw.v, self.vv, KVH * HD),
                ],
            )?;
            for (buf, nh, g) in [(self.q, HQ, lw.qn), (self.kk, KVH, lw.kn)] {
                c.launch(
                    "qw4_df2_hnr",
                    [m, nh, 1],
                    64,
                    &[
                        A::P(buf),
                        i(nh * HD)?,
                        A::P(g),
                        A::P(pp),
                        i(BLOCK)?,
                        A::I(0),
                        A::F(THETA),
                        A::F(self.eps),
                    ],
                )?;
            }
            c.launch(
                if self.fast {
                    "qw4_df2_attn4"
                } else {
                    "qw4_df2_attn"
                },
                [m, HQ, 1],
                256,
                &[
                    A::P(self.q),
                    i(HQ * HD)?,
                    A::P(self.kc[li]),
                    A::P(self.vc[li]),
                    A::L(kstride),
                    A::P(self.kk),
                    A::P(self.vv),
                    i(KVH * HD)?,
                    A::P(pp),
                    A::P(0),
                    A::P(self.o),
                    i(HQ * HD)?,
                    A::F(scale),
                ],
            )?;
            self.gl(c, self.o, m, HQ * HD, &[(&lw.o, self.t, D)])?;
            conv(c, self.t, self.ca, lw.ba, 1, self.hres, 1)?;
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln2),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpm, self.ca, CP)?;
            conv(c, self.n1, self.ca, lw.bm, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[(&lw.gate, self.g, FF), (&lw.up, self.u, FF)],
            )?;
            c.launch(
                "ink_dr_silu_mul",
                [256, 1, 1],
                256,
                &[A::P(self.g), A::P(self.u), A::L(i64::try_from(m * FF)?)],
            )?;
            self.gl(c, self.g, m, FF, &[(&lw.down, self.t, D)])?;
            conv(c, self.t, self.ca, lw.bm, 1, self.hres, 1)?;
        }
        // the draft rows 1..7, final norm, head, top 16, the selector, the walk
        c.launch(
            "qw4_df2_rms",
            [k, 1, 1],
            256,
            &[
                A::P(self.hres + D * 4),
                i(D)?,
                A::P(self.norm),
                A::P(self.out),
                i(D)?,
                A::F(self.eps),
            ],
        )?;
        if let Some((e, _)) = marks {
            c.hip.record_event(e, &c.st)?;
        }
        self.head(c, k, self.i2.is_some())?;
        if let Some((_, e)) = marks {
            c.hip.record_event(e, &c.st)?;
        }
        self.mvp(c, self.out, D, k, &self.hp, self.hpf, RANK)?;
        c.launch(
            "qw4_df2_f2bf",
            [(k * RANK).div_ceil(256), 1, 1],
            256,
            &[A::P(self.hpf), A::P(self.hpb), i(k * RANK)?],
        )?;
        c.launch(
            "dflash_selector_score_r256_k16",
            [k, 1, 1],
            32,
            &[
                A::P(self.pcb),
                A::P(self.scb),
                A::P(self.cand),
                A::P(self.ptoks),
                A::P(self.unary),
                A::P(self.hpb),
                A::P(self.scores),
                i(k)?,
                i(k)?,
                i(RANK)?,
                i(TOPK)?,
            ],
        )?;
        c.launch(
            "qw4_df2_walk",
            [1, 1, 1],
            32,
            &[
                A::P(self.scores),
                A::P(self.cand),
                i(k)?,
                A::F(CAP),
                A::P(self.ptoks),
                A::I(16),
            ],
        )
    }
}

impl Df2 {
    /// QW4-DFP-B2 table offsets in `btab` (bytes).
    pub const T_POS: u64 = 0;
    pub const T_SLOT: u64 = 4 * MB;
    pub const T_PTOKS: u64 = 8 * MB;
    pub const T_ANCH: u64 = 4 * (MB + MB + MB * 16);
    pub const T_APOS: u64 = Self::T_ANCH + 4 * MB;
    pub const T_ASLOT: u64 = Self::T_APOS + 4 * APR;

    /// QW4-DFP-B2: the single-sequence paths (`store`, `round`) read / write context `s`.
    pub fn point(&mut self, s: u64) -> anyhow::Result<()> {
        ensure!(s < self.nslots, "df2: context {s} past {}", self.nslots);
        for li in 0..NL {
            self.kc[li] = self.kc0[li] + s * self.cstride;
            self.vc[li] = self.vc0[li] + s * self.cstride;
        }
        Ok(())
    }

    /// QW4-DFP-B2: the batched round of `nseq` sequences (<= `MB`): block rows `hres` [nseq x 8][D]
    /// (each sequence's anchor embedding + 7 MASK rows), the tables in `btab` (positions = each
    /// block's anchor position, slots = each sequence's context, ptoks [s][16] word 0 = the
    /// anchor); the 7 drafts + top-1 probabilities land in ptoks words 1..7 / 9..15. Every row's
    /// math is [`Self::round`]'s: the projections are row-independent, the attention reads the
    /// sequence's own context by its slot, the walk / selector run a block a sequence.
    #[allow(clippy::too_many_lines)]
    pub fn round_b(&self, c: &mut Dev<'_, '_>, nseq: u64) -> anyhow::Result<()> {
        ensure!(
            (1..=MB).contains(&nseq) && self.lg != 0,
            "df2: a batched round of {nseq}"
        );
        let m = nseq * BLOCK;
        let k = BLOCK - 1;
        let rows = nseq * k;
        let (pp, slots, ptoks, anch) = (
            self.btab + Self::T_POS,
            self.btab + Self::T_SLOT,
            self.btab + Self::T_PTOKS,
            self.btab + Self::T_ANCH,
        );
        let scale = (HD as f32).powf(-0.5);
        let sstride = i64::try_from(self.cstride / 4)?;
        for (li, lw) in self.l.iter().enumerate() {
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln1),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpa, self.ca, CP)?;
            let conv =
                |c: &mut Dev<'_, '_>, x: u64, cf: u64, base: u64, side: i32, out: u64, acc: i32| {
                    c.launch(
                        "qw4_df2_conv",
                        [m, D / 256, 1],
                        256,
                        &[
                            A::P(x),
                            i(D)?,
                            A::P(cf),
                            A::P(base),
                            A::I(side),
                            A::P(out),
                            i(D)?,
                            A::I(acc),
                        ],
                    )
                };
            conv(c, self.n1, self.ca, lw.ba, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[
                    (&lw.q, self.q, HQ * HD),
                    (&lw.k, self.kk, KVH * HD),
                    (&lw.v, self.vv, KVH * HD),
                ],
            )?;
            for (buf, nh, g) in [(self.q, HQ, lw.qn), (self.kk, KVH, lw.kn)] {
                c.launch(
                    "qw4_df2_hnr",
                    [m, nh, 1],
                    64,
                    &[
                        A::P(buf),
                        i(nh * HD)?,
                        A::P(g),
                        A::P(pp),
                        i(BLOCK)?,
                        A::I(0),
                        A::F(THETA),
                        A::F(self.eps),
                    ],
                )?;
            }
            ensure!(self.fast, "df2: the batched round runs A2b's layer kernels");
            c.launch(
                "qw4_df2_attn4",
                [m, HQ, 1],
                256,
                &[
                    A::P(self.q),
                    i(HQ * HD)?,
                    A::P(self.kc0[li]),
                    A::P(self.vc0[li]),
                    A::L(sstride),
                    A::P(self.kk),
                    A::P(self.vv),
                    i(KVH * HD)?,
                    A::P(pp),
                    A::P(slots),
                    A::P(self.o),
                    i(HQ * HD)?,
                    A::F(scale),
                ],
            )?;
            self.gl(c, self.o, m, HQ * HD, &[(&lw.o, self.t, D)])?;
            conv(c, self.t, self.ca, lw.ba, 1, self.hres, 1)?;
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln2),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpm, self.ca, CP)?;
            conv(c, self.n1, self.ca, lw.bm, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[(&lw.gate, self.g, FF), (&lw.up, self.u, FF)],
            )?;
            c.launch(
                "ink_dr_silu_mul",
                [256, 1, 1],
                256,
                &[A::P(self.g), A::P(self.u), A::L(i64::try_from(m * FF)?)],
            )?;
            self.gl(c, self.g, m, FF, &[(&lw.down, self.t, D)])?;
            conv(c, self.t, self.ca, lw.bm, 1, self.hres, 1)?;
        }
        // every block's draft rows 1..7 -> `t`, final norm -> `out`
        c.launch(
            "qw4_df2_rows",
            [rows, D / 256, 1],
            256,
            &[A::P(self.hres), A::P(self.t), i(k)?],
        )?;
        c.launch(
            "qw4_df2_rms",
            [rows, 1, 1],
            256,
            &[
                A::P(self.t),
                i(D)?,
                A::P(self.norm),
                A::P(self.out),
                i(D)?,
                A::F(self.eps),
            ],
        )?;
        self.head(c, rows, self.i2.is_some())?;
        self.mvp(c, self.out, D, rows, &self.hp, self.hpf, RANK)?;
        c.launch(
            "qw4_df2_f2bf",
            [(rows * RANK).div_ceil(256), 1, 1],
            256,
            &[A::P(self.hpf), A::P(self.hpb), i(rows * RANK)?],
        )?;
        c.launch(
            "qw4_df2_pick",
            [1, 1, 1],
            64,
            &[A::P(ptoks), A::I(16), A::P(anch), i(nseq)?],
        )?;
        c.launch(
            "dflash_selector_score_r256_k16",
            [rows, 1, 1],
            32,
            &[
                A::P(self.pcb),
                A::P(self.scb),
                A::P(self.cand),
                A::P(anch),
                A::P(self.unary),
                A::P(self.hpb),
                A::P(self.scores),
                i(rows)?,
                i(k)?,
                i(RANK)?,
                i(TOPK)?,
            ],
        )?;
        c.launch(
            "qw4_df2_walk",
            [nseq, 1, 1],
            32,
            &[
                A::P(self.scores),
                A::P(self.cand),
                i(k)?,
                A::F(CAP),
                A::P(ptoks),
                A::I(16),
            ],
        )
    }
}

/// `saber qw4-df2gate`: gate (b) of QW4-DFP-A2 + the drafter round's measured device time.
#[derive(Debug, clap::Args)]
pub struct GateArgs {
    /// The drafter pack (`ink2-dflash2/1`, iu8 section).
    #[arg(long, default_value = "/mnt/nvme/saber-packs/qwen4-dflash2-incoai-w8")]
    pub pack: PathBuf,
    /// The target checkpoint (bf16 `lm_head`, the embedding).
    #[arg(long, default_value = "/mnt/nvme/models/Qwen4-35B-A3B")]
    pub checkpoint: PathBuf,
    /// The oracle's taps (`qw4df2_oracle.py rec --taps-out`: `<pid>.taps.{f32,json}`).
    #[arg(long)]
    pub taps: PathBuf,
    /// The oracle's rec dir (`rec --drafts`: `<pid>.json` with `drafts`).
    #[arg(long)]
    pub rec: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Comma-separated prompt ids (default: every rec file).
    #[arg(long, default_value = "")]
    pub only: String,
    #[arg(long, default_value = "/work/prebuilt/gfx1201")]
    pub prebuilt: PathBuf,
    #[arg(long, default_value = "/opt/rocm/lib/libamdhip64.so.7")]
    pub hip_lib: String,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Timed rounds (captured graph, b1) after the gate; 0 = none.
    #[arg(long, default_value_t = 200)]
    pub time_rounds: u32,
    /// The head's form (A2b: int2 screen + exact rerank; bf16 = A2's whole-vocab GEMV, the control).
    #[arg(long, value_enum, default_value = "w8")]
    pub head: HeadForm,
    /// Anchors a prompt whose int2 top 16 are checked against the whole-vocab bf16 top 16 (ids +
    /// score bits); 0 = none. Screen forms (int2 / w8) only.
    #[arg(long, default_value_t = 40)]
    pub head_check: u32,
    /// A2's layer kernels (`qw4_df2_attn`, `qw4_df2_mv_bf16`): the control of A2b's.
    #[arg(long)]
    pub layers_a2: bool,
    /// A2c: print the int2 screen's full scores vs the exact logits (correlation, the int2 ranks of
    /// the bf16 top 16, screen recall) on the first head-checked anchor of each prompt.
    #[arg(long)]
    pub screen_diag: bool,
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|x| x as u32))
                .collect()
        })
        .unwrap_or_default()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pctl(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Run gate (b).
#[allow(clippy::too_many_lines)]
pub fn gate(a: &GateArgs) -> anyhow::Result<()> {
    std::fs::create_dir_all(&a.out)?;
    let t0 = std::time::Instant::now();
    let hip = HipThread::spawn(&a.hip_lib)?;
    hip.set_device(a.device)?;
    let lc = LoadCounters::new();
    let ps = PluginSet::load_named(&hip, &a.prebuilt, &PLUGINS, &lc)?;
    let mut c = Dev::new(&hip, &ps)?;
    let mut dr = Df2::load(&mut c, &a.pack, &a.checkpoint, a.head, 1)?;
    dr.fast = !a.layers_a2;
    println!(
        "QW4DF2 load: {:.1} s, {:.1} MiB on the card",
        t0.elapsed().as_secs_f64(),
        c.bytes as f64 / 1048576.0
    );
    let mut pids: Vec<String> = if a.only.is_empty() {
        std::fs::read_dir(&a.rec)?
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|n| n.strip_suffix(".json").map(String::from))
            .collect()
    } else {
        a.only.split(',').map(String::from).collect()
    };
    pids.sort();
    let (mut tok_eq, mut tok_n, mut blk_eq, mut blk_n, mut pre_eq) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut hchk_rows, mut hchk_eq) = (0u64, 0u64);
    let mut worst = Vec::new();
    let mut rep = serde_json::Map::new();
    let rows_b = (D * 4) as usize;
    let mut last: Option<(Vec<u8>, u64)> = None;
    for pid in &pids {
        let mut hp_n = 0u64;
        let rec: Value =
            serde_json::from_str(&std::fs::read_to_string(a.rec.join(format!("{pid}.json")))?)?;
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(
            a.taps.join(format!("{pid}.taps.json")),
        )?)?;
        let seq = ids(&rec["seq"]);
        let rows = meta["rows"].as_u64().context("rows")?;
        ensure!(
            meta["planes"].as_u64() == Some(NTAP) && rows as usize == seq.len(),
            "{pid}: taps meta"
        );
        let tb = std::fs::read(a.taps.join(format!("{pid}.taps.f32")))?;
        ensure!(
            tb.len() as u64 == NTAP * rows * D * 4,
            "{pid}: taps {} B",
            tb.len()
        );
        let dm = rec["drafts"]
            .as_object()
            .context("rec has no drafts (rec --drafts)")?;
        let emb = embed_rows(&a.checkpoint, &seq)?;
        let mut ps_: Vec<u64> = dm.keys().filter_map(|k| k.parse().ok()).collect();
        ps_.sort_unstable();
        let mut nctx = 0u64;
        let (mut pe, mut pn) = (0u64, 0u64);
        for &p in &ps_ {
            while nctx < p {
                let t = (p - nctx).min(APR);
                let mut stage = vec![0u8; (NTAP * APR * D * 4) as usize];
                for q in 0..NTAP {
                    let src = ((q * rows + nctx) * D * 4) as usize;
                    let dst = (q * APR * D * 4) as usize;
                    stage[dst..dst + t as usize * rows_b]
                        .copy_from_slice(&tb[src..src + t as usize * rows_b]);
                }
                c.write(dr.taps, &stage)?;
                c.write(dr.ppos, &u32::try_from(nctx)?.to_le_bytes())?;
                dr.store(&mut c, t)?;
                nctx += t;
            }
            let anchor = seq[p as usize];
            let er = emb[&anchor].clone();
            let mut x = er;
            for _ in 1..BLOCK {
                x.extend_from_slice(&dr.mask_row);
            }
            c.write(dr.hres, &x)?;
            let xin = x;
            c.write(dr.ppos + 4, &u32::try_from(p)?.to_le_bytes())?;
            c.write(dr.ptoks, &anchor.to_le_bytes())?;
            dr.round(&mut c, None)?;
            let w = c.read(dr.ptoks, 64)?;
            let d: Vec<u32> = (1..BLOCK as usize)
                .map(|j| u32::from_le_bytes([w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]]))
                .collect();
            let rd = ids(&dm[&p.to_string()]);
            ensure!(rd.len() == 7, "{pid}@{p}: ref drafts {rd:?}");
            let eq = d.iter().zip(&rd).filter(|(x, y)| x == y).count() as u64;
            let pre = d.iter().zip(&rd).take_while(|(x, y)| x == y).count() as u64;
            tok_eq += eq;
            pre_eq += pre;
            tok_n += 7;
            pe += u64::from(d == rd);
            pn += 1;
            if d != rd {
                // the card's own margin at the first differing step: its walk's row (prev) top-1 - top-2
                let j = pre as usize;
                let sc = f32s(&c.read(dr.scores, (BLOCK - 1) * TOPK * TOPK * 4)?);
                let cand: Vec<i64> = c
                    .read(dr.cand, (BLOCK - 1) * TOPK * 8)?
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let prev = if j == 0 {
                    0
                } else {
                    (0..TOPK as usize)
                        .find(|&ci| cand[(j - 1) * 16 + ci] == i64::from(d[j - 1]))
                        .unwrap_or(0)
                };
                let mut row: Vec<f32> = (0..16).map(|ci| sc[(j * 16 + prev) * 16 + ci]).collect();
                row.sort_by(|x, y| y.total_cmp(x));
                let ref_ci = (0..16).find(|&ci| cand[j * 16 + ci] == i64::from(rd[j]));
                let ref_in = ref_ci.is_some();
                // A2b: the card's own score gap between its pick and the ref's token on the same row
                let ref_gap = ref_ci.map(|ci| row[0] - sc[(j * 16 + prev) * 16 + ci]);
                worst.push(
                    serde_json::json!({"pid": pid, "pos": p, "at": j, "card": d, "ref": rd,
                    "card_margin": row[0] - row[1], "ref_tok_in_card_top16": ref_in,
                    "card_gap_to_ref": ref_gap}),
                );
            }
            if a.head != HeadForm::Bf16 && hp_n < u64::from(a.head_check) {
                // the int2 head's top 16 (this round) vs the whole-vocab bf16 GEMV's on the same rows
                let ci2 = c.read(dr.cand, (BLOCK - 1) * TOPK * 8)?;
                let ui2 = c.read(dr.unary, (BLOCK - 1) * TOPK * 4)?;
                let diag = hp_n == 0 && a.screen_diag && a.head == HeadForm::Int2;
                let scr = if diag {
                    Some(dr.screen_diag(&mut c, BLOCK - 1)?)
                } else {
                    None
                };
                dr.head(&mut c, BLOCK - 1, false)?;
                let cbf = c.read(dr.cand, (BLOCK - 1) * TOPK * 8)?;
                let ubf = c.read(dr.unary, (BLOCK - 1) * TOPK * 4)?;
                if let Some((y, cid)) = scr {
                    // A2c: the screen vs the exact logits, row by row (`--screen-diag`)
                    let lg = f32s(&c.read(dr.lg, (BLOCK - 1) * VOCAB * 4)?);
                    let v = VOCAB as usize;
                    for r in 0..(BLOCK - 1) as usize {
                        let (yr, lr) = (&y[r * v..(r + 1) * v], &lg[r * v..(r + 1) * v]);
                        let n = v as f64;
                        let (my, ml) = (
                            yr.iter().map(|&x| f64::from(x)).sum::<f64>() / n,
                            lr.iter().map(|&x| f64::from(x)).sum::<f64>() / n,
                        );
                        let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
                        for (&a_, &b_) in yr.iter().zip(lr) {
                            let (dx, dy) = (f64::from(a_) - my, f64::from(b_) - ml);
                            sxy += dx * dy;
                            sxx += dx * dx;
                            syy += dy * dy;
                        }
                        let corr = sxy / (sxx * syy).sqrt();
                        let mut oi: Vec<usize> = (0..v).collect();
                        oi.sort_by(|&p, &q| yr[q].total_cmp(&yr[p]));
                        let mut rank = vec![0usize; v];
                        for (rk, &id) in oi.iter().enumerate() {
                            rank[id] = rk;
                        }
                        let tops: Vec<i64> = cbf[r * 128..r * 128 + 128]
                            .chunks_exact(8)
                            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        let rk: Vec<usize> = tops.iter().map(|&t| rank[t as usize]).collect();
                        let cr = &cid[r * SCREEN_K as usize..(r + 1) * SCREEN_K as usize];
                        let rec = tops.iter().filter(|&&t| cr.contains(&(t as i32))).count();
                        let y_top: Vec<(usize, f32, f32)> =
                            oi[..4].iter().map(|&id| (id, yr[id], lr[id])).collect();
                        println!(
                            "QW4DF2DIAG row {r}: corr(int2, bf16) {corr:.4}; bf16 top16 int2 ranks {rk:?}; \
                             in screen 80: {rec}/16; int2 top4 (id, int2, bf16) {y_top:?}; \
                             cid[..6] {:?}",
                            &cr[..6]
                        );
                    }
                }
                for r in 0..(BLOCK - 1) as usize {
                    let (a8, b8) = (r * 128, r * 128 + 128);
                    let (a4, b4) = (r * 64, r * 64 + 64);
                    hchk_rows += 1;
                    if ci2[a8..b8] == cbf[a8..b8] && ui2[a4..b4] == ubf[a4..b4] {
                        hchk_eq += 1;
                    } else if a.screen_diag && hchk_rows - hchk_eq <= 6 {
                        // A2c: what differs on a mismatched row (ids / scores)
                        let id = |b: &[u8]| -> Vec<i64> {
                            b.chunks_exact(8)
                                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                                .collect()
                        };
                        println!(
                            "QW4DF2DIFF row {r}: screen {:?} {:?}\n  bf16 {:?} {:?}",
                            id(&ci2[a8..b8]),
                            f32s(&ui2[a4..b4]),
                            id(&cbf[a8..b8]),
                            f32s(&ubf[a4..b4])
                        );
                    }
                }
                hp_n += 1;
            }
            last = Some((xin, p));
        }
        blk_eq += pe;
        blk_n += pn;
        println!(
            "QW4DF2GATE {pid} blocks {pe}/{pn} equal ({:.0} s)",
            t0.elapsed().as_secs_f64()
        );
        rep.insert(
            pid.clone(),
            serde_json::json!({"blocks_equal": pe, "blocks": pn}),
        );
    }
    let frac = tok_eq as f64 / tok_n.max(1) as f64;
    let mut margins: Vec<f64> = worst
        .iter()
        .filter_map(|w| w["card_margin"].as_f64())
        .collect();
    let mmax = margins.iter().copied().fold(0.0f64, f64::max);
    let mp50 = if margins.is_empty() {
        0.0
    } else {
        pctl(&mut margins, 0.5)
    };
    println!(
        "QW4DF2GATE ALL tokens {tok_eq}/{tok_n} = {frac:.4} equal, blocks {blk_eq}/{blk_n}, \
         prefix-equal tokens {pre_eq}/{tok_n}; mismatches {} (card margin p50 {mp50:.4} max {mmax:.4})",
        worst.len()
    );
    println!(
        "QW4DF2HEAD form {:?}: the screened top 16 == the whole-vocab bf16 top 16 (ids + score bits) on {hchk_eq}/{hchk_rows} rows checked",
        a.head
    );
    // ---- timing: the b1 round as one captured graph (the anchor / position of the last block)
    let mut tim = serde_json::Map::new();
    if a.time_rounds > 0 {
        let (x0, p) = last.take().context("no anchor ran")?;
        let ev: Vec<Event> = (0..4)
            .map(|_| hip.create_event(EventFlags::Default))
            .collect::<Result<_, _>>()?;
        // eager split: layers | head GEMM | top16 + selector + walk
        let (mut tl, mut th, mut tt, mut te) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..a.time_rounds.min(100) + 5 {
            c.write(dr.hres, &x0)?;
            hip.record_event(&ev[0], &c.st)?;
            dr.round(&mut c, Some((&ev[1], &ev[2])))?;
            hip.record_event(&ev[3], &c.st)?;
            hip.sync_event(&ev[3])?;
            if r >= 5 {
                let l_ = f64::from(hip.elapsed_ms(&ev[0], &ev[1])?);
                let h_ = f64::from(hip.elapsed_ms(&ev[1], &ev[2])?);
                let s_ = f64::from(hip.elapsed_ms(&ev[2], &ev[3])?);
                tl.push(l_);
                th.push(h_);
                tt.push(s_);
                te.push(l_ + h_ + s_);
            }
        }
        // store of 1..8 rows (the per-commit append), eager
        let mut ts = BTreeMap::new();
        for rows in [1u64, 4, 8] {
            let mut v = Vec::new();
            for r in 0..25 {
                c.write(dr.ppos, &u32::try_from(p)?.to_le_bytes())?;
                hip.record_event(&ev[0], &c.st)?;
                dr.store(&mut c, rows)?;
                hip.record_event(&ev[3], &c.st)?;
                hip.sync_event(&ev[3])?;
                if r >= 5 {
                    v.push(f64::from(hip.elapsed_ms(&ev[0], &ev[3])?));
                }
            }
            ts.insert(rows, pctl(&mut v, 0.5));
        }
        // captured graph of the round
        let lc0 = c.launches;
        hip.begin_capture(&c.st, StreamCaptureMode::ThreadLocal)?;
        dr.round(&mut c, None)?;
        let gr = hip.end_capture(&c.st)?;
        let nodes = c.launches - lc0;
        let ex = hip.instantiate(&gr)?;
        let mut tg = Vec::new();
        for r in 0..a.time_rounds + 10 {
            c.write(dr.hres, &x0)?;
            hip.record_event(&ev[0], &c.st)?;
            hip.graph_launch(&ex, &c.st)?;
            hip.record_event(&ev[3], &c.st)?;
            hip.sync_event(&ev[3])?;
            if r >= 10 {
                tg.push(f64::from(hip.elapsed_ms(&ev[0], &ev[3])?));
            }
        }
        let g50 = pctl(&mut tg, 0.5);
        let (l50, h50, s50, e50) = (
            pctl(&mut tl, 0.5),
            pctl(&mut th, 0.5),
            pctl(&mut tt, 0.5),
            pctl(&mut te, 0.5),
        );
        println!(
            "QW4DF2TIME b1 round (graph, {nodes} launches): p50 {g50:.3} ms (p10 {:.3} p90 {:.3}); eager split p50: \
             layers {l50:.3} + head ({:?}, to its top 16) {h50:.3} + selector/walk {s50:.3} = {e50:.3} ms; \
             store 1 / 4 / 8 rows p50 {:.3} / {:.3} / {:.3} ms (eager)",
            pctl(&mut tg, 0.1),
            pctl(&mut tg, 0.9),
            a.head,
            ts[&1],
            ts[&4],
            ts[&8]
        );
        tim = serde_json::json!({"graph_p50_ms": g50, "graph_p10_ms": pctl(&mut tg, 0.1),
            "graph_p90_ms": pctl(&mut tg, 0.9), "launches": nodes, "eager_layers_p50_ms": l50,
            "head": format!("{:?}", a.head), "eager_head_p50_ms": h50, "eager_tail_p50_ms": s50, "eager_total_p50_ms": e50,
            "store_p50_ms": {"1": ts[&1], "4": ts[&4], "8": ts[&8]}, "anchor_pos": p})
        .as_object()
        .cloned()
        .unwrap_or_default();
    }
    let r = serde_json::json!({"tokens_equal": tok_eq, "tokens": tok_n, "frac": frac,
        "prefix_equal_tokens": pre_eq, "blocks_equal": blk_eq, "blocks": blk_n,
        "mismatch_card_margin_p50": mp50, "mismatch_card_margin_max": mmax,
        "head_check_rows": hchk_rows, "head_check_equal": hchk_eq,
        "timing": tim, "prompts": rep, "mismatch": worst});
    std::fs::write(
        a.out.join("qw4df2gate.json"),
        serde_json::to_string_pretty(&r)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------- QW4-DFP-A3
/// The target embedding's rows read in place (one open file; rows cached as the drafter's f32).
struct EmbRows {
    f: std::fs::File,
    base: u64,
    rows: BTreeMap<u32, Vec<u8>>,
}

impl EmbRows {
    fn open(ck: &Path) -> anyhow::Result<Self> {
        let name = "model.language_model.embed_tokens.weight";
        let idx: Value = serde_json::from_str(&std::fs::read_to_string(
            ck.join("model.safetensors.index.json"),
        )?)?;
        let file = idx["weight_map"][name]
            .as_str()
            .context("embedding not in the index")?;
        let mut f = std::fs::File::open(ck.join(file))?;
        let mut h8 = [0u8; 8];
        f.read_exact(&mut h8)?;
        let hl = u64::from_le_bytes(h8);
        let mut hb = vec![0u8; usize::try_from(hl)?];
        f.read_exact(&mut hb)?;
        let h: Value = serde_json::from_slice(&hb)?;
        ensure!(h[name]["dtype"].as_str() == Some("BF16"), "embedding dtype");
        ensure!(
            h[name]["shape"] == serde_json::json!([VOCAB, D]),
            "embedding shape"
        );
        let base = 8
            + hl
            + h[name]["data_offsets"][0]
                .as_u64()
                .context("data_offsets")?;
        Ok(Self {
            f,
            base,
            rows: BTreeMap::new(),
        })
    }

    fn row(&mut self, id: u32) -> anyhow::Result<&[u8]> {
        if !self.rows.contains_key(&id) {
            ensure!(u64::from(id) < VOCAB, "token {id}");
            let mut b = vec![0u8; (D * 2) as usize];
            self.f
                .seek(SeekFrom::Start(self.base + u64::from(id) * D * 2))?;
            self.f.read_exact(&mut b)?;
            let mut o = Vec::with_capacity(b.len() * 2);
            for c in b.chunks_exact(2) {
                o.extend_from_slice(&[0, 0, c[0], c[1]]);
            }
            self.rows.insert(id, o);
        }
        Ok(&self.rows[&id])
    }
}

/// QW4-DFP-A3: the drafter inside the engine (rank 0): its own stream / table on the rank's HIP
/// thread, the tap buffer the target's layers copy into (`Emitter::df2_tap`), the b1 round as one
/// captured graph.
pub struct Df2Rank<'h> {
    pub c: Dev<'h, 'static>,
    pub dr: Df2,
    /// [NTAP][rows][D] bf16: plane q = tap layer `df2spec::TAP_LAYERS[q]`'s block input, row r = the
    /// pass's row r.
    pub tap: u64,
    pub rows: u64,
    emb: EmbRows,
    /// QW4-DFP-B1/B2: one drafter context a pool slot: `map[pool slot]` = its context in the
    /// strided rings (`Ready` / `Leave` moves trade map entries); the single round's captured graph
    /// a context, the batched round's a sequence count (`bgraphs[n]`, n = 1..=MB)
    map: Vec<usize>,
    graphs: Vec<Option<saber_hip::GraphExec>>,
    bgraphs: Vec<Option<saber_hip::GraphExec>>,
    cur: usize,
    ev: [Event; 2],
    /// the last round's / append's device ms (events on the drafter's stream)
    pub round_dev_ms: f64,
    pub append_dev_ms: f64,
    pub rounds: u64,
    pub appended: u64,
    /// QW4-DFP-B2 self-check (`QW4DFP_B2_CHECK=1`): every batched round re-drafted one sequence at
    /// a time on the single round; (sequences, drafts, drafts equal)
    pub check: Option<(u64, u64, u64)>,
    /// QW4-DFP-B3: an append left in flight (`append_b` with `wait` false): the next host write
    /// to the drafter's tables waits for it first.
    inflight: bool,
}

impl<'h> Df2Rank<'h> {
    /// Load the drafter (the W8 head screen, A2c's gate form) on `hip`'s device.
    pub fn boot(
        hip: &'h HipThread,
        prebuilt: &Path,
        pack: &Path,
        ck: &Path,
        rows: u64,
        slots: usize,
    ) -> anyhow::Result<Self> {
        let t0 = std::time::Instant::now();
        let lc = LoadCounters::new();
        // the plugin set lives for the process (the drafter's table borrows it)
        let ps: &'static PluginSet = Box::leak(Box::new(PluginSet::load_named(
            hip, prebuilt, &PLUGINS, &lc,
        )?));
        let mut c = Dev::new(hip, ps)?;
        let slots = slots.max(1);
        let dr = Df2::load(&mut c, pack, ck, HeadForm::W8, slots as u64)?;
        let tap = c.alloc(NTAP * rows * D * 2)?;
        let ctx_mib = ((slots as u64 - 1) * dr.cstride * 2 * NL as u64) as f64 / 1048576.0;
        let ev = [
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        ];
        println!(
            "fndf2 rank0: drafter resident {:.1} MiB (iu8 layers + W8 head screen + bf16 rerank + \
             the tap buffer {} rows + {} more slot contexts {:.1} MiB) in {:.1} s",
            c.bytes as f64 / 1048576.0,
            rows,
            slots - 1,
            ctx_mib,
            t0.elapsed().as_secs_f64()
        );
        let graphs = (0..slots).map(|_| None).collect();
        Ok(Self {
            c,
            dr,
            tap,
            rows,
            emb: EmbRows::open(ck)?,
            map: (0..slots).collect(),
            graphs,
            bgraphs: (0..=MB).map(|_| None).collect(),
            cur: 0,
            ev,
            round_dev_ms: 0.0,
            append_dev_ms: 0.0,
            rounds: 0,
            appended: 0,
            check: std::env::var("QW4DFP_B2_CHECK")
                .is_ok_and(|v| v == "1")
                .then_some((0, 0, 0)),
            inflight: false,
        })
    }

    /// QW4-DFP-B1: point the drafter at pool slot `s`'s context (its rings + its round graph).
    pub fn select(&mut self, s: usize) -> anyhow::Result<()> {
        ensure!(
            s < self.map.len(),
            "df2: slot {s} past {} contexts",
            self.map.len()
        );
        self.cur = s;
        self.dr.point(self.map[s] as u64)
    }

    /// QW4-DFP-B1: two pool slots traded their sequences (`Ready` / `Leave` moves): their
    /// contexts trade too.
    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.map.len() && b < self.map.len() && a != b {
            self.map.swap(a, b);
            let c = self.map[self.cur] as u64;
            // a context index below `nslots` by construction
            let _ = self.dr.point(c);
        }
    }

    /// Append the taps of the last target pass's rows `r0..r0 + n` (positions `pos0..`) to the
    /// drafter's context. The pass must have finished on the target's stream.
    pub fn append(&mut self, pos0: u64, r0: u64, n: u64) -> anyhow::Result<()> {
        ensure!(r0 + n <= self.rows, "taps {r0}+{n} past {} rows", self.rows);
        self.settle()?;
        let hip = self.c.hip;
        let mut dev = 0.0;
        let mut done = 0u64;
        while done < n {
            let t = (n - done).min(APR);
            self.c
                .write(self.dr.ppos, &u32::try_from(pos0 + done)?.to_le_bytes())?;
            hip.record_event(&self.ev[0], &self.c.st)?;
            // A4: the bf16 taps read in place (A3 staged them through the host, 0.69 ms a step)
            self.dr
                .store_from(&mut self.c, t, Some((self.tap, self.rows, r0 + done)))?;
            hip.record_event(&self.ev[1], &self.c.st)?;
            hip.sync_event(&self.ev[1])?;
            dev += f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
            done += t;
        }
        self.append_dev_ms = dev;
        self.appended += n;
        Ok(())
    }

    /// QW4-DFP-B2: the batched append after a verify of `nrows` rows (<= APR): `e` = (pool slot,
    /// the first row's position, the first verify row, the rows kept); the other rows are skipped.
    pub fn append_b(
        &mut self,
        nrows: u64,
        e: &[(usize, u32, u64, u64)],
        wait: Option<&saber_hip::Stream>,
    ) -> anyhow::Result<()> {
        self.settle()?;
        ensure!(
            (1..=APR).contains(&nrows) && nrows <= self.rows,
            "df2: a batched append of {nrows} rows"
        );
        let mut pos = vec![0i32; APR as usize];
        let mut sl = vec![-1i32; APR as usize];
        let mut kept = 0;
        for &(s, p0, r0, n) in e {
            ensure!(
                r0 + n <= nrows && s < self.map.len(),
                "df2: append {s} {r0}+{n}"
            );
            for j in 0..n {
                let r = (r0 + j) as usize;
                pos[r] = i32::try_from(u64::from(p0) + j)?;
                sl[r] = i32::try_from(self.map[s])?;
            }
            kept += n;
        }
        let b: Vec<u8> = pos
            .iter()
            .chain(&sl)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        self.c.write(self.dr.btab + Df2::T_APOS, &b)?;
        let hip = self.c.hip;
        hip.record_event(&self.ev[0], &self.c.st)?;
        self.dr
            .store_batch(&mut self.c, nrows, Some((self.tap, self.rows, 0)))?;
        hip.record_event(&self.ev[1], &self.c.st)?;
        self.appended += kept;
        if let Some(t) = wait {
            // QW4-DFP-B3: left in flight; the target's stream (its next pass rewrites the taps)
            // waits for it on the card, the host does not
            hip.stream_wait_event(t, &self.ev[1])?;
            self.inflight = true;
            return Ok(());
        }
        hip.sync_event(&self.ev[1])?;
        self.append_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        Ok(())
    }

    /// QW4-DFP-B3: an append left in flight finished (its device ms recorded).
    fn settle(&mut self) -> anyhow::Result<()> {
        if self.inflight {
            let hip = self.c.hip;
            hip.sync_event(&self.ev[1])?;
            self.append_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
            self.inflight = false;
        }
        Ok(())
    }

    /// QW4-DFP-B2: one batched round for `e` = (pool slot, anchor, anchor position), <= MB
    /// sequences: each sequence's 7 drafts (== its own [`Self::draft`]).
    pub fn draft_b(&mut self, e: &[(usize, u32, u64)]) -> anyhow::Result<Vec<Vec<u32>>> {
        self.settle()?;
        let n = e.len();
        ensure!(
            (1..=MB as usize).contains(&n),
            "df2: a batched round of {n}"
        );
        let hip = self.c.hip;
        let mut x = Vec::with_capacity(n * (BLOCK * D * 4) as usize);
        let mut tab = vec![0i32; (Df2::T_ANCH / 4) as usize];
        for (j, &(s, anchor, pos)) in e.iter().enumerate() {
            ensure!(s < self.map.len(), "df2: slot {s}");
            x.extend_from_slice(self.emb.row(anchor)?);
            for _ in 1..BLOCK {
                x.extend_from_slice(&self.dr.mask_row);
            }
            tab[j] = i32::try_from(pos)?;
            tab[MB as usize + j] = i32::try_from(self.map[s])?;
            tab[2 * MB as usize + 16 * j] = anchor as i32;
        }
        self.c.write(self.dr.hres, &x)?;
        let b: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.c.write(self.dr.btab, &b)?;
        if self.bgraphs[n].is_none() {
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr.round_b(&mut self.c, n as u64)?;
            let g = hip.end_capture(&self.c.st)?;
            self.bgraphs[n] = Some(hip.instantiate(&g)?);
        }
        hip.record_event(&self.ev[0], &self.c.st)?;
        hip.graph_launch(
            self.bgraphs[n]
                .as_ref()
                .context("the batched round graph")?,
            &self.c.st,
        )?;
        hip.record_event(&self.ev[1], &self.c.st)?;
        let w = self.c.read(self.dr.btab + Df2::T_PTOKS, 64 * n as u64)?;
        hip.sync_event(&self.ev[1])?;
        self.round_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        self.rounds += 1;
        let out: Vec<Vec<u32>> = (0..n)
            .map(|q| {
                (1..BLOCK as usize)
                    .map(|j| {
                        let o = 64 * q + 4 * j;
                        u32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]])
                    })
                    .collect()
            })
            .collect();
        if self.check.is_some() {
            let cur = self.cur;
            let (mut seqs, mut tot, mut eq) = (0u64, 0u64, 0u64);
            for (j, &(s, anchor, pos)) in e.iter().enumerate() {
                self.select(s)?;
                let v = self.draft(anchor, pos)?;
                let same = v.iter().zip(&out[j]).filter(|(a, b)| a == b).count() as u64;
                if same != v.len() as u64 {
                    println!(
                        "fndf2 b2check MISMATCH: n {n} seq {j} slot {s} pos {pos}: single {v:?} batched {:?}",
                        out[j]
                    );
                }
                seqs += 1;
                tot += v.len() as u64;
                eq += same;
            }
            self.select(cur)?;
            if let Some(c) = self.check.as_mut() {
                c.0 += seqs;
                c.1 += tot;
                c.2 += eq;
                if c.0 % 512 < seqs {
                    println!(
                        "fndf2 b2check: sequences {} drafts equal {} / {}",
                        c.0, c.2, c.1
                    );
                }
            }
        }
        Ok(out)
    }

    /// The block round at `anchor` (position `pos`): the 7 drafts (chain7).
    pub fn draft(&mut self, anchor: u32, pos: u64) -> anyhow::Result<Vec<u32>> {
        self.settle()?;
        let hip = self.c.hip;
        let mut x = self.emb.row(anchor)?.to_vec();
        for _ in 1..BLOCK {
            x.extend_from_slice(&self.dr.mask_row);
        }
        self.c.write(self.dr.hres, &x)?;
        self.c
            .write(self.dr.ppos + 4, &u32::try_from(pos)?.to_le_bytes())?;
        self.c.write(self.dr.ptoks, &anchor.to_le_bytes())?;
        let s = self.map[self.cur];
        if self.graphs[s].is_none() {
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr.round(&mut self.c, None)?;
            let g = hip.end_capture(&self.c.st)?;
            self.graphs[s] = Some(hip.instantiate(&g)?);
        }
        hip.record_event(&self.ev[0], &self.c.st)?;
        hip.graph_launch(
            self.graphs[s].as_ref().context("the round graph")?,
            &self.c.st,
        )?;
        hip.record_event(&self.ev[1], &self.c.st)?;
        let w = self.c.read(self.dr.ptoks, 64)?;
        hip.sync_event(&self.ev[1])?;
        self.round_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        self.rounds += 1;
        Ok((1..BLOCK as usize)
            .map(|j| u32::from_le_bytes([w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runtime's consts are the drafter's checked geometry (A1's flag law / design note).
    #[test]
    fn qw4dfp_a2_consts_are_the_incoai_geometry() {
        assert_eq!(D, 2048);
        assert_eq!(HQ / KVH, 8);
        assert_eq!(CP, 2 * 2 * (D / 16));
        assert_eq!(super::super::df2spec::BLOCK, BLOCK);
        assert_eq!(super::super::df2spec::WINDOW, WINDOW);
        assert_eq!(super::super::df2spec::TAPS.len() as u64, NTAP);
        assert_eq!(PLUGINS[0], "qw4_df2");
    }
}
