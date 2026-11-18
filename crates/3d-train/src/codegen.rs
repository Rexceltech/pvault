//! Rust Source Code Generators for `state3di_weights.rs` and `blosum.rs`
//! (`pvault_storage::p3d::train_3di::codegen`).

use anyhow::Context as _;
use pvault_3d::state3di_weights::VqVaeEncoderWeights;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

const STATE3DI_WEIGHTS_HEADER: &str = "\
//! Static `State3Di-v2` 18-Feature Chiral 4D VQ-VAE Encoder Weights (`pvault_3d::state3di_weights`).
//!
//! Architecture & Invariants:
//! - Encapsulates input standardization (`mean`, `inv_std`), two 16-unit `ReLU` hidden layers
//!   (`18 -> 16 -> 16`), a 4D latent projection (`16 -> 4`), and 20 4D codebook centroids
//!   (`S0..=S19` ordered by `Structural3DiGroup` log-odds equivalence clusters).
//! - 100% first-party weights trained in pure Rust on `afdb_swissprot.p3d` (`CC-BY-4.0`) joined
//!   with `pfam_a_seed.pvault` + `pfam_a_rp35.pvault` + `Pfam-A.clans.tsv.gz` (`CC0-1.0`).

/// Number of continuous input features in [`super::state3di::Chiral3DiDescriptor`].
pub const NUM_3DI_FEATURES: usize = 18;

/// Width of each hidden `ReLU` layer in the `State3Di-v2` VQ-VAE encoder.
pub const VQVAE_HIDDEN_DIM: usize = 16;

/// Dimensionality of the continuous latent bottleneck space (`R^4`).
pub const VQVAE_LATENT_DIM: usize = 4;

/// Number of discrete non-unknown `State3Di` codebook centroids (`S0..=S19`).
pub const VQVAE_NUM_CENTROIDS: usize = 20;

/// Static weight tables for the `18 -> 16 -> 16 -> 4 -> 20 centroids` VQ-VAE encoder.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VqVaeEncoderWeights {
    pub feature_mean: [f32; NUM_3DI_FEATURES],
    pub feature_inv_std: [f32; NUM_3DI_FEATURES],
    pub w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
    pub b1: [f32; VQVAE_HIDDEN_DIM],
    pub w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    pub b2: [f32; VQVAE_HIDDEN_DIM],
    pub w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
    pub b3: [f32; VQVAE_LATENT_DIM],
    pub centroids: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
}

impl VqVaeEncoderWeights {
    /// Returns `true` if and only if every weight, bias, standardization statistic, and 4D centroid
    /// coordinate in this table is finite (`!is_nan() && !is_infinite()`).
    #[must_use]
    pub fn is_all_finite(&self) -> bool {
        self.feature_mean.iter().all(|v| v.is_finite())
            && self.feature_inv_std.iter().all(|v| v.is_finite())
            && self.w1.iter().flatten().all(|v| v.is_finite())
            && self.b1.iter().all(|v| v.is_finite())
            && self.w2.iter().flatten().all(|v| v.is_finite())
            && self.b2.iter().all(|v| v.is_finite())
            && self.w3.iter().flatten().all(|v| v.is_finite())
            && self.b3.iter().all(|v| v.is_finite())
            && self.centroids.iter().flatten().all(|v| v.is_finite())
    }
}

/// Default compiled `State3Di-v2` VQ-VAE encoder weights.
#[expect(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = \"Machine-generated 6-decimal f32 weight tables from pvault train-3di\"
)]
pub const DEFAULT_3DI_VQVAE_WEIGHTS: VqVaeEncoderWeights = VqVaeEncoderWeights {
";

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

/// Renders the complete `crates/3d/src/state3di_weights.rs` Rust source file for `weights`.
#[must_use]
pub fn format_state3di_weights_rs(weights: &VqVaeEncoderWeights) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(STATE3DI_WEIGHTS_HEADER);

    write_f32_array(&mut out, "feature_mean", &weights.feature_mean);
    write_f32_array(&mut out, "feature_inv_std", &weights.feature_inv_std);
    write_f32_matrix_2d(&mut out, "w1", &weights.w1);
    write_f32_array(&mut out, "b1", &weights.b1);
    write_f32_matrix_2d(&mut out, "w2", &weights.w2);
    write_f32_array(&mut out, "b2", &weights.b2);
    write_f32_matrix_2d(&mut out, "w3", &weights.w3);
    write_f32_array(&mut out, "b3", &weights.b3);
    write_f32_matrix_2d(&mut out, "centroids", &weights.centroids);

    let _ = writeln!(out, "}};");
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
