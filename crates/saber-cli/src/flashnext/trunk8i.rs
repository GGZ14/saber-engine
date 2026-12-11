//! I8-TRUNK-B2: the rotated int8 trunk overlay (`tools/pack/i8r_pack.py build`) a
//! `--fn-trunk w8i-hc8-head` boot reads beside the base pack: per rank `trunk8i.json` (the index)
//! and `trunk8i.pack` (the bytes). Every record is read whole and its sha256 checked against the
//! index before it is uploaded. Records: `<src>.i8r.w` int8 [N, K_rank] preshuffled like the e4m3
//! trunk (mtp8::preshuffle); `<src>.i8r.ws` f32 [N] row scale (fp16 values); `signs.<grp>` f32
//! [K_rank], the rank's slice of the input group's random signs (`L<l>.gdn.in`, `L<l>.gdn.out`,
//! `L<l>.qsa.in`, `L<l>.qsa.o`, `head.in`).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{ensure, Context};
use saber_kernels::manifest::sha256_hex;
use saber_mem::fitq::FitqFile;

/// The overlay index format the pack tool writes.
pub const FORMAT: &str = "i8tb-trunk8i/1";

/// One rank's overlay: (data offset, length, sha256) by record name, or an in-memory record map
/// built directly from a native FITQ container (Option A zero-repack boot).
#[derive(Debug)]
pub struct Overlay {
    pack: PathBuf,
    recs: HashMap<String, (u64, u64, String)>,
    mem: Option<HashMap<String, Vec<u8>>>,
    pub source_pack: String,
    /// I8-TRUNK-B6: the overlay's rotation (`had2048` when the index predates the field).
    pub rot: String,
}

impl Overlay {
    /// Open `dir/rank<r>/trunk8i.json` (refuses another format).
    ///
    /// # Errors
    /// A missing or malformed index.
    pub fn open(dir: &Path, rank: u32) -> anyhow::Result<Self> {
        let rd = dir.join(format!("rank{rank}"));
        let ip = rd.join("trunk8i.json");
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&ip).with_context(|| format!("--fn-i8r-overlay: {}", ip.display()))?,
        )?;
        ensure!(
            v["format"].as_str() == Some(FORMAT),
            "{}: format {:?} (want {FORMAT})",
            ip.display(),
            v["format"]
        );
        let mut recs = HashMap::new();
        for r in v["records"].as_array().context("records")? {
            let st = &r["storage"];
            recs.insert(
                r["name"].as_str().context("name")?.to_string(),
                (
                    st["data_off"].as_u64().context("data_off")?,
                    st["length"].as_u64().context("length")?,
                    st["sha256"].as_str().context("sha256")?.to_string(),
                ),
            );
        }
        Ok(Self {
            pack: rd.join("trunk8i.pack"),
            recs,
            mem: None,
            source_pack: v["source_pack"].as_str().unwrap_or("").to_string(),
            rot: v["rot"].as_str().unwrap_or("had2048").to_string(),
        })
    }

    /// Option A native FITQ: build rank `rank`'s in-memory `trunk8i` overlay (all target layers'
    /// GDN/QSA projections + shared `lm_head` + input signs) directly from `fitq` in parallel across
    /// CPU threads — zero disk repack. Returns `(overlay, zero_requant_count, total_tensors)`.
    pub fn from_fitq(
        fitq: &Arc<FitqFile>,
        rank: u32,
        rot: &str,
    ) -> anyhow::Result<(Self, usize, usize)> {
        let g = super::boot_geom();
        let nl = g.layers;
        let hk: u32 = match rot {
            "had128" => 128,
            "had2048" => 2048,
            other => anyhow::bail!("trunk8i from_fitq: unsupported rot {other}"),
        };
        let r = rank as usize;
        let kd = (g.gdn_k_heads * g.gdn_k_dim) as usize;
        let vd = (g.gdn_v_heads * g.gdn_v_dim) as usize;
        let h = g.hidden as usize;
        let hkd = kd / 2;
        let hvd = vd / 2;

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let slice_cols = |q: &[u8], n: usize, k: usize, c0: usize, c_len: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * c_len);
            for row in 0..n {
                let a = row * k + c0;
                out.extend_from_slice(&q[a..a + c_len]);
            }
            out
        };

        // Parallelize across layers + lm_head (`nl + 1` work items) on up to 16 worker threads.
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(8);
        let jobs: Vec<i32> = (-1..nl as i32).collect(); // -1 = lm_head, 0..nl = layers
        let chunk_sz = jobs.len().div_ceil(n_workers).max(1);

        type ChunkOut = (Vec<(String, Vec<u8>)>, usize, usize);
        let parts: Vec<anyhow::Result<ChunkOut>> = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk_sz)
                .map(|chunk| {
                    let fq = Arc::clone(fitq);
                    scope.spawn(move || -> anyhow::Result<ChunkOut> {
                        let mut out: Vec<(String, Vec<u8>)> = Vec::new();
                        let mut zr = 0usize;
                        let mut tot = 0usize;
                        for &job in chunk {
                            if job < 0 {
                                // lm_head.weight (col-parallel vocab halves)
                                let (qi, sc, sg, z) =
                                    fq.read_trunk_i8_aligned("lm_head.weight", None, hk)?;
                                zr += usize::from(z);
                                tot += 1;
                                let half_v = sc.len() / 2;
                                let w_half = &qi[r * half_v * h..(r + 1) * half_v * h];
                                out.push((
                                    "lm_head.weight.i8r.w".into(),
                                    super::mtp8::preshuffle(w_half, half_v, h),
                                ));
                                out.push((
                                    "lm_head.weight.i8r.ws".into(),
                                    f32_bytes(&sc[r * half_v..(r + 1) * half_v]),
                                ));
                                out.push(("signs.head.in".into(), f32_bytes(&sg)));
                                continue;
                            }
                            let l = job as u32;
                            let pre = format!("model.language_model.layers.{l}");
                            if l % 4 == 3 {
                                // QSA layer: q/k/v col-parallel, o row-parallel
                                let q_nm = format!("{pre}.self_attn.q_proj.weight");
                                let k_nm = format!("{pre}.self_attn.k_proj.weight");
                                let v_nm = format!("{pre}.self_attn.v_proj.weight");
                                let o_nm = format!("{pre}.self_attn.o_proj.weight");
                                let (qq, qs, sg_in, zq) =
                                    fq.read_trunk_i8_aligned(&q_nm, None, hk)?;
                                let (kq, ks, _, zk) =
                                    fq.read_trunk_i8_aligned(&k_nm, Some(&sg_in), hk)?;
                                let (vq, vs, _, zv) =
                                    fq.read_trunk_i8_aligned(&v_nm, Some(&sg_in), hk)?;
                                zr += usize::from(zq) + usize::from(zk) + usize::from(zv);
                                tot += 3;
                                for (nm, qm, sm) in
                                    [(&q_nm, &qq, &qs), (&k_nm, &kq, &ks), (&v_nm, &vq, &vs)]
                                {
                                    let hn = sm.len() / 2;
                                    let wh = &qm[r * hn * h..(r + 1) * hn * h];
                                    out.push((
                                        format!("{nm}.i8r.w"),
                                        super::mtp8::preshuffle(wh, hn, h),
                                    ));
                                    out.push((
                                        format!("{nm}.i8r.ws"),
                                        f32_bytes(&sm[r * hn..(r + 1) * hn]),
                                    ));
                                }
                                out.push((group_in(l, true), f32_bytes(&sg_in)));
                                let (oq, os, sg_out, zo) =
                                    fq.read_trunk_i8_aligned(&o_nm, None, hk)?;
                                zr += usize::from(zo);
                                tot += 1;
                                let k_full = sg_out.len();
                                let hk_r = k_full / 2;
                                let oh = slice_cols(&oq, os.len(), k_full, r * hk_r, hk_r);
                                out.push((
                                    format!("{o_nm}.i8r.w"),
                                    super::mtp8::preshuffle(&oh, os.len(), hk_r),
                                ));
                                out.push((format!("{o_nm}.i8r.ws"), f32_bytes(&os)));
                                out.push((
                                    group_out(l, true),
                                    f32_bytes(&sg_out[r * hk_r..(r + 1) * hk_r]),
                                ));
                            } else {
                                // GDN layer: fused in_proj_qkv + in_proj_z -> layer.{l}.gdn.in_proj_qkvz.w
                                let qkv_nm = format!("{pre}.linear_attn.in_proj_qkv.weight");
                                let z_nm = format!("{pre}.linear_attn.in_proj_z.weight");
                                let out_nm = format!("{pre}.linear_attn.out_proj.weight");
                                let (qkv_q, qkv_s, sg_in, z1) =
                                    fq.read_trunk_i8_aligned(&qkv_nm, None, hk)?;
                                let (z_q, z_s, _, z2) =
                                    fq.read_trunk_i8_aligned(&z_nm, Some(&sg_in), hk)?;
                                zr += usize::from(z1) + usize::from(z2);
                                tot += 2;
                                let n_half = 2 * hkd + 2 * hvd;
                                let mut qm = Vec::with_capacity(n_half * h);
                                qm.extend_from_slice(&qkv_q[(r * hkd) * h..((r + 1) * hkd) * h]);
                                qm.extend_from_slice(
                                    &qkv_q[(kd + r * hkd) * h..(kd + (r + 1) * hkd) * h],
                                );
                                qm.extend_from_slice(
                                    &qkv_q[(2 * kd + r * hvd) * h..(2 * kd + (r + 1) * hvd) * h],
                                );
                                qm.extend_from_slice(&z_q[(r * hvd) * h..((r + 1) * hvd) * h]);
                                let mut sm = Vec::with_capacity(n_half);
                                sm.extend_from_slice(&qkv_s[r * hkd..(r + 1) * hkd]);
                                sm.extend_from_slice(&qkv_s[kd + r * hkd..kd + (r + 1) * hkd]);
                                sm.extend_from_slice(
                                    &qkv_s[2 * kd + r * hvd..2 * kd + (r + 1) * hvd],
                                );
                                sm.extend_from_slice(&z_s[r * hvd..(r + 1) * hvd]);
                                let src_m = format!("layer.{l}.gdn.in_proj_qkvz.w");
                                out.push((
                                    format!("{src_m}.i8r.w"),
                                    super::mtp8::preshuffle(&qm, n_half, h),
                                ));
                                out.push((format!("{src_m}.i8r.ws"), f32_bytes(&sm)));
                                out.push((group_in(l, false), f32_bytes(&sg_in)));

                                let (oq, os, sg_out, z3) =
                                    fq.read_trunk_i8_aligned(&out_nm, None, hk)?;
                                zr += usize::from(z3);
                                tot += 1;
                                let k_full = sg_out.len();
                                let hk_r = k_full / 2;
                                let oh = slice_cols(&oq, os.len(), k_full, r * hk_r, hk_r);
                                out.push((
                                    format!("{out_nm}.i8r.w"),
                                    super::mtp8::preshuffle(&oh, os.len(), hk_r),
                                ));
                                out.push((format!("{out_nm}.i8r.ws"), f32_bytes(&os)));
                                out.push((
                                    group_out(l, false),
                                    f32_bytes(&sg_out[r * hk_r..(r + 1) * hk_r]),
                                ));
                            }
                        }
                        Ok((out, zr, tot))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("trunk8i from_fitq worker panicked"))
                .collect()
        });

        let mut mem = HashMap::new();
        let mut zero_req = 0usize;
        let mut total_rec = 0usize;
        for res in parts {
            let (kvs, z, t) = res?;
            zero_req += z;
            total_rec += t;
            for (k, v) in kvs {
                mem.insert(k, v);
            }
        }
        Ok((
            Self {
                pack: fitq.path().to_path_buf(),
                recs: HashMap::new(),
                mem: Some(mem),
                source_pack: String::new(),
                rot: rot.to_string(),
            },
            zero_req,
            total_rec,
        ))
    }

    /// The records in the index.
    #[must_use]
    pub fn records(&self) -> usize {
        self.mem
            .as_ref()
            .map_or_else(|| self.recs.len(), HashMap::len)
    }

    /// Whether record `name` is present in the overlay index.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.mem
            .as_ref()
            .map_or_else(|| self.recs.contains_key(name), |m| m.contains_key(name))
    }

    /// A record's bytes, sha256-checked (or served from memory for native FITQ).
    ///
    /// # Errors
    /// A record not in the index, a short read, or a sha256 mismatch.
    pub fn get(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        if let Some(m) = &self.mem {
            return m
                .get(name)
                .cloned()
                .with_context(|| format!("fitq trunk8i overlay: no record {name}"));
        }
        let (off, len, sha) = self
            .recs
            .get(name)
            .with_context(|| format!("--fn-i8r-overlay: no record {name}"))?;
        let f = File::open(&self.pack)?;
        let mut b = vec![0u8; *len as usize];
        f.read_exact_at(&mut b, *off)?;
        ensure!(
            sha256_hex(&b) == *sha,
            "--fn-i8r-overlay: {name} sha256 differs from the index"
        );
        Ok(b)
    }
}

/// The rotation-signs group of a trunk source record (the pack tool's `group_of`).
#[must_use]
pub fn group_in(l: u32, qsa: bool) -> String {
    format!("signs.L{l}.{}.in", if qsa { "qsa" } else { "gdn" })
}

/// The out / o projection's signs group.
#[must_use]
pub fn group_out(l: u32, qsa: bool) -> String {
    if qsa {
        format!("signs.L{l}.qsa.o")
    } else {
        format!("signs.L{l}.gdn.out")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i8tb2_groups_name_the_pack_tools_inputs() {
        assert_eq!(group_in(3, true), "signs.L3.qsa.in");
        assert_eq!(group_in(0, false), "signs.L0.gdn.in");
        assert_eq!(group_out(3, true), "signs.L3.qsa.o");
        assert_eq!(group_out(1, false), "signs.L1.gdn.out");
    }
}
