//! Rust Source Code Generators for `state3di_weights.rs` and `blosum.rs`
//! (`pvault_3d_train::codegen`).

use anyhow::Context as _;
use pvault_3d::state3di_weights::{VQVAE_HIDDEN_DIM, VQVAE_LATENT_DIM, VqVaeEncoderWeights};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

const STATE3DI_WEIGHTS_TRAILER: &str = "\
/// 32-byte-aligned column-major (transposed) VQ-VAE encoder weight tables for contiguous SIMD FMA
/// accumulation across the hidden layers (`h1 += x_k * col_k`) and latent layer.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AlignedTransposedVqVaeWeights {
    pub w1: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    pub w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    pub w3: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
}

const _: () = assert!(core::mem::align_of::<AlignedTransposedVqVaeWeights>() == 32);

impl AlignedTransposedVqVaeWeights {
    /// Transposes `VqVaeEncoderWeights` (`w1`, `w2`, `w3`) into contiguous output-lane columns at
    /// compile time (`const fn`) or runtime.
    #[inline]
    #[must_use]
    pub const fn from_weights(weights: &VqVaeEncoderWeights) -> Self {
        let mut w1 = [[0.0f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
        let mut o = 0usize;
        while o < VQVAE_HIDDEN_DIM {
            let mut k = 0usize;
            while k < NUM_3DI_FEATURES {
                w1[k][o] = weights.w1[o][k];
                k += 1;
            }
            o += 1;
        }

        let mut w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        let mut o2 = 0usize;
        while o2 < VQVAE_HIDDEN_DIM {
            let mut k2 = 0usize;
            while k2 < VQVAE_HIDDEN_DIM {
                w2[k2][o2] = weights.w2[o2][k2];
                k2 += 1;
            }
            o2 += 1;
        }

        let mut w3 = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
        let mut o3 = 0usize;
        while o3 < VQVAE_LATENT_DIM {
            let mut k3 = 0usize;
            while k3 < VQVAE_HIDDEN_DIM {
                w3[k3][o3] = weights.w3[o3][k3];
                k3 += 1;
            }
            o3 += 1;
        }

        Self { w1, w2, w3 }
    }
}

/// Compile-time pre-transposed, 32-byte-aligned `.rodata` static for [`DEFAULT_3DI_VQVAE_WEIGHTS`].
pub static DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED: AlignedTransposedVqVaeWeights =
    AlignedTransposedVqVaeWeights::from_weights(&DEFAULT_3DI_VQVAE_WEIGHTS);
";

fn write_header(buf: &mut String) {
    let _ = writeln!(
        buf,
        "//! Static `State3Di-v2` 18-Feature Chiral {VQVAE_LATENT_DIM}D VQ-VAE Encoder Weights (`pvault_3d::state3di_weights`).
//!
//! Architecture & Invariants:
//! - Encapsulates input standardization (`mean`, `inv_std`), two {VQVAE_HIDDEN_DIM}-unit `ReLU` hidden layers
//!   (`18 -> {VQVAE_HIDDEN_DIM} -> {VQVAE_HIDDEN_DIM}`), a {VQVAE_LATENT_DIM}D latent projection (`{VQVAE_HIDDEN_DIM} -> {VQVAE_LATENT_DIM}`), and 20 {VQVAE_LATENT_DIM}D codebook centroids
//!   (`S0..=S19` ordered by `Structural3DiGroup` log-odds equivalence clusters).
//! - 100% first-party weights trained in pure Rust via `pvault train-3di` on zero-leakage
//!   CATH v4.3.0 + Pfam-A + Pfam-Clan remote structural homologs (strictly disjoint from held-out CATH validation).

/// Number of continuous input features in [`super::state3di::Chiral3DiDescriptor`].
pub const NUM_3DI_FEATURES: usize = 18;

/// Width of each hidden `ReLU` layer in the `State3Di-v2` VQ-VAE encoder.
pub const VQVAE_HIDDEN_DIM: usize = {VQVAE_HIDDEN_DIM};

/// Dimensionality of the continuous latent bottleneck space (`R^{VQVAE_LATENT_DIM}`).
pub const VQVAE_LATENT_DIM: usize = {VQVAE_LATENT_DIM};

/// Number of discrete non-unknown `State3Di` codebook centroids (`S0..=S19`).
pub const VQVAE_NUM_CENTROIDS: usize = 20;

/// Static weight tables for the `18 -> {VQVAE_HIDDEN_DIM} -> {VQVAE_HIDDEN_DIM} -> {VQVAE_LATENT_DIM} -> 20 centroids` VQ-VAE encoder.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VqVaeEncoderWeights {{
    pub feature_mean: [f32; NUM_3DI_FEATURES],
    pub feature_inv_std: [f32; NUM_3DI_FEATURES],
    pub w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
    pub b1: [f32; VQVAE_HIDDEN_DIM],
    pub w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    pub b2: [f32; VQVAE_HIDDEN_DIM],
    pub w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
    pub b3: [f32; VQVAE_LATENT_DIM],
    pub centroids: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
}}

impl VqVaeEncoderWeights {{
    /// Returns `true` if and only if every weight, bias, standardization statistic, and centroid
    /// coordinate in this table is finite (`!is_nan() && !is_infinite()`).
    #[must_use]
    pub fn is_all_finite(&self) -> bool {{
        self.feature_mean.iter().all(|v| v.is_finite())
            && self.feature_inv_std.iter().all(|v| v.is_finite())
            && self.w1.iter().flatten().all(|v| v.is_finite())
            && self.b1.iter().all(|v| v.is_finite())
            && self.w2.iter().flatten().all(|v| v.is_finite())
            && self.b2.iter().all(|v| v.is_finite())
            && self.w3.iter().flatten().all(|v| v.is_finite())
            && self.b3.iter().all(|v| v.is_finite())
            && self.centroids.iter().flatten().all(|v| v.is_finite())
    }}
}}

/// Default compiled `State3Di-v2` VQ-VAE encoder weights.
#[expect(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = \"Machine-generated 6-decimal f32 weight tables from pvault train-3di\"
)]
pub const DEFAULT_3DI_VQVAE_WEIGHTS: VqVaeEncoderWeights = VqVaeEncoderWeights {{"
    );
}

fn write_f32_array(buf: &mut String, name: &str, vals: &[f32]) {
    let _ = write!(buf, "    {name}: [");
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            let _ = write!(buf, ", ");
        }
        let _ = write!(buf, "{v:.6}");
    }
    let _ = writeln!(buf, "],");
}

fn write_f32_matrix_2d<const COLS: usize>(buf: &mut String, name: &str, rows: &[[f32; COLS]]) {
    let _ = writeln!(buf, "    {name}: [");
    for row in rows {
        let _ = write!(buf, "        [");
        for (i, &v) in row.iter().enumerate() {
            if i > 0 {
                let _ = write!(buf, ", ");
            }
            let _ = write!(buf, "{v:.6}");
        }
        let _ = writeln!(buf, "],");
    }
    let _ = writeln!(buf, "    ],");
}

/// Renders the complete `crates/3d/src/state3di_weights.rs` Rust source file for `weights`
/// (including `AlignedTransposedVqVaeWeights` and `DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED`).
#[must_use]
pub fn format_state3di_weights_rs(weights: &VqVaeEncoderWeights) -> String {
    let mut out = String::with_capacity(96 * 1024);
    write_header(&mut out);

    write_f32_array(&mut out, "feature_mean", &weights.feature_mean);
    write_f32_array(&mut out, "feature_inv_std", &weights.feature_inv_std);
    write_f32_matrix_2d(&mut out, "w1", &weights.w1);
    write_f32_array(&mut out, "b1", &weights.b1);
    write_f32_matrix_2d(&mut out, "w2", &weights.w2);
    write_f32_array(&mut out, "b2", &weights.b2);
    write_f32_matrix_2d(&mut out, "w3", &weights.w3);
    write_f32_array(&mut out, "b3", &weights.b3);
    write_f32_matrix_2d(&mut out, "centroids", &weights.centroids);

    let _ = writeln!(out, "}};\n");
    out.push_str(STATE3DI_WEIGHTS_TRAILER);
    out
}

/// Formats the `pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = [...];` declaration block for `blosum.rs`.
#[must_use]
pub fn format_foldseek_3di_scores_const(mat: &[[i8; 21]; 21]) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = [");
    for row in mat {
        let _ = write!(out, "    [");
        for (j, &v) in row.iter().enumerate() {
            if j > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "{v}");
        }
        let _ = writeln!(out, "],");
    }
    let _ = write!(out, "];");
    out
}

/// Atomically writes `contents` to `target_path` via a crash-safe sibling temp file
/// (`write_all` + `flush` + `sync_all`), `persist()` (`rename(2)`), and parent directory `sync_all()`.
pub fn atomic_write_file(target_path: &Path, contents: &str) -> anyhow::Result<()> {
    let parent_dir = match target_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("codegen.rs");
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".tmp_{file_name}."))
        .tempfile_in(parent_dir)
        .with_context(|| {
            format!(
                "Failed to create staging temp file in {}",
                parent_dir.display()
            )
        })?;
    tmp.as_file_mut().write_all(contents.as_bytes())?;
    tmp.as_file_mut().flush()?;
    tmp.as_file().sync_all()?;
    tmp.persist(target_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to atomically swap {} -> {}: {}",
            e.file.path().display(),
            target_path.display(),
            e.error
        )
    })?;
    std::fs::File::open(parent_dir)
        .with_context(|| {
            format!(
                "Failed to open parent directory {} for sync_all",
                parent_dir.display()
            )
        })?
        .sync_all()?;
    Ok(())
}

/// Replaces the `pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = ...;` block in `blosum.rs` atomically.
pub fn update_blosum_3di_scores_in_place(
    blosum_rs_path: &Path,
    mat: &[[i8; 21]; 21],
) -> anyhow::Result<()> {
    let existing = std::fs::read_to_string(blosum_rs_path)?;
    let marker_start = "pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] =";
    let marker_end =
        "/// Returns the structural log-odds substitution score between two [`State3Di`] tokens.";
    let Some(start_idx) = existing.find(marker_start) else {
        anyhow::bail!(
            "Could not find '{}' in {}",
            marker_start,
            blosum_rs_path.display()
        );
    };
    let Some(end_idx) = existing[start_idx..].find(marker_end) else {
        anyhow::bail!(
            "Could not find '{}' in {}",
            marker_end,
            blosum_rs_path.display()
        );
    };
    let abs_end = start_idx + end_idx;
    let new_const = format_foldseek_3di_scores_const(mat);
    let updated = format!(
        "{}{}\n\n{}",
        &existing[..start_idx],
        new_const,
        &existing[abs_end..]
    );
    atomic_write_file(blosum_rs_path, &updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::state3di_weights::DEFAULT_3DI_VQVAE_WEIGHTS;

    #[test]
    fn test_format_state3di_weights_rs_includes_transposed_static() {
        let rendered = format_state3di_weights_rs(&DEFAULT_3DI_VQVAE_WEIGHTS);
        assert!(rendered.contains("pub struct AlignedTransposedVqVaeWeights"));
        assert!(rendered.contains("pub static DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED"));
        assert!(rendered.contains(&format!(
            "pub const VQVAE_HIDDEN_DIM: usize = {VQVAE_HIDDEN_DIM};"
        )));
        assert!(rendered.contains(&format!(
            "pub const VQVAE_LATENT_DIM: usize = {VQVAE_LATENT_DIM};"
        )));
    }

    #[test]
    fn test_atomic_write_file_round_trip_and_no_leftover_tmp() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("generated_weights.rs");

        atomic_write_file(&target, "pub const VERSION: u32 = 1;\n").expect("initial atomic write");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read initial"),
            "pub const VERSION: u32 = 1;\n"
        );

        atomic_write_file(&target, "pub const VERSION: u32 = 2;\n")
            .expect("overwrite atomic write");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read overwritten"),
            "pub const VERSION: u32 = 2;\n"
        );

        let entries: Vec<String> = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .map(|entry| {
                entry
                    .expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(entries, vec!["generated_weights.rs".to_owned()]);
    }
}
