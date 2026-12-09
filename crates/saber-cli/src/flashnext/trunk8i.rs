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

use anyhow::{ensure, Context};
use saber_kernels::manifest::sha256_hex;

/// The overlay index format the pack tool writes.
pub const FORMAT: &str = "i8tb-trunk8i/1";

/// One rank's overlay: (data offset, length, sha256) by record name.
#[derive(Debug)]
pub struct Overlay {
    pack: PathBuf,
    recs: HashMap<String, (u64, u64, String)>,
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
            source_pack: v["source_pack"].as_str().unwrap_or("").to_string(),
            rot: v["rot"].as_str().unwrap_or("had2048").to_string(),
        })
    }

    /// The records in the index.
    #[must_use]
    pub fn records(&self) -> usize {
        self.recs.len()
    }

    /// A record's bytes, sha256-checked.
    ///
    /// # Errors
    /// A record not in the index, a short read, or a sha256 mismatch.
    pub fn get(&self, name: &str) -> anyhow::Result<Vec<u8>> {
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
