//! Compact Flat-1D CSR 3D Contact Adjacency & Epistasis Noise-Suppression Gating.

use super::MIN_EPISTASIS_SEQ_SEP;
use serde::{Deserialize, Serialize};

/// Pairwise epistasis noise-suppression mode (`1 byte`, non-zero niche, `INV-EPISTASIS-1024-CONTACT-APC-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EpistasisGatingMode {
    /// 3D structure available: pairwise $J_{ij}$ restricted to spatial contacts ($d(C_{\alpha,i}, C_{\alpha,j}) \le 12.0\text{ \AA}$, $|i - j| \ge 3$).
    Contact3dGated = 1,
    /// Sequence-only fallback: pairwise $J_{ij}$ background-subtracted via column-pair APC marginals.
    ApcBackgroundCorrected = 2,
}

const _: () = assert!(core::mem::size_of::<Option<EpistasisGatingMode>>() == 1);

impl EpistasisGatingMode {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Contact3dGated),
            2 => Some(Self::ApcBackgroundCorrected),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contact3dGated => "contact_3d_gated",
            Self::ApcBackgroundCorrected => "apc_background_corrected",
        }
    }
}

/// Compact CSR adjacency list of 3D-contacting centroid columns ($C_\alpha - C_\alpha \le \text{cutoff}$, $|i - j| \ge 3$).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HoistedColumn3dContacts {
    /// CSR row offsets of length `centroid_len + 1`.
    pub offsets: Vec<u32>,
    /// Sorted neighbor column indices `0..centroid_len`.
    pub neighbors: Vec<u16>,
    /// $C_\alpha - C_\alpha$ cutoff in Ångströms (default `12.0`).
    pub cutoff_angstroms: f32,
}

impl HoistedColumn3dContacts {
    /// Builds a symmetric 3D contact CSR from per-column `(x, y, z)` $C_\alpha$ coordinates (`None` for unmodeled columns).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_len is clamped to <= u16::MAX (65535), so column indices fit in u16 and total directed edges <= c_len^2 / 2 < u32::MAX"
    )]
    pub fn from_ca_coords(ca_coords: &[Option<[f32; 3]>], cutoff_angstroms: f32) -> Self {
        let c_len = ca_coords.len().min(usize::from(u16::MAX));
        let coords = &ca_coords[..c_len];
        let cutoff_sq = cutoff_angstroms * cutoff_angstroms;
        let mut degrees = vec![0u32; c_len];
        let mut edges: Vec<(u16, u16)> = Vec::new();
        for (i, maybe_ci) in coords.iter().enumerate() {
            let Some(ci) = *maybe_ci else {
                continue;
            };
            for (j, maybe_cj) in coords.iter().enumerate().skip(i + MIN_EPISTASIS_SEQ_SEP) {
                let Some(cj) = *maybe_cj else {
                    continue;
                };
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let dz = ci[2] - cj[2];
                let d2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
                if d2 <= cutoff_sq {
                    edges.push((i as u16, j as u16));
                    degrees[i] += 1;
                    degrees[j] += 1;
                }
            }
        }
        let mut offsets = Vec::with_capacity(c_len + 1);
        let mut running = 0u32;
        offsets.push(0);
        for deg in &mut degrees {
            let start = running;
            running += *deg;
            *deg = start;
            offsets.push(running);
        }
        let mut neighbors = vec![0u16; running as usize];
        for &(i, j) in &edges {
            let pos_i = degrees[usize::from(i)] as usize;
            degrees[usize::from(i)] += 1;
            neighbors[pos_i] = j;

            let pos_j = degrees[usize::from(j)] as usize;
            degrees[usize::from(j)] += 1;
            neighbors[pos_j] = i;
        }
        Self {
            offsets,
            neighbors,
            cutoff_angstroms,
        }
    }

    /// Builds a symmetric, sorted, deduplicated CSR adjacency table from undirected `(col_i, col_j)`
    /// pairs satisfying `|i - j| >= MIN_EPISTASIS_SEQ_SEP` and `i, j < c_len`.
    #[must_use]
    pub fn from_symmetric_pairs(c_len: usize, pairs: &[(u16, u16)], cutoff_angstroms: f32) -> Self {
        let clamped_len = c_len.min(usize::from(u16::MAX));
        let mut canon_edges: Vec<(u16, u16)> = pairs
            .iter()
            .filter_map(|&(a, b)| {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let lo_u = usize::from(lo);
                let hi_u = usize::from(hi);
                (hi_u < clamped_len && hi_u.saturating_sub(lo_u) >= MIN_EPISTASIS_SEQ_SEP)
                    .then_some((lo, hi))
            })
            .collect();
        canon_edges.sort_unstable();
        canon_edges.dedup();

        let mut degrees = vec![0u32; clamped_len];
        for &(i, j) in &canon_edges {
            degrees[usize::from(i)] += 1;
            degrees[usize::from(j)] += 1;
        }
        let mut offsets = Vec::with_capacity(clamped_len + 1);
        let mut running = 0u32;
        offsets.push(0);
        for deg in &mut degrees {
            let start = running;
            running += *deg;
            *deg = start;
            offsets.push(running);
        }
        let mut neighbors = vec![0u16; running as usize];
        for &(i, j) in &canon_edges {
            let pos_i = degrees[usize::from(i)] as usize;
            degrees[usize::from(i)] += 1;
            neighbors[pos_i] = j;

            let pos_j = degrees[usize::from(j)] as usize;
            degrees[usize::from(j)] += 1;
            neighbors[pos_j] = i;
        }
        Self {
            offsets,
            neighbors,
            cutoff_angstroms,
        }
    }

    /// Builds a symmetric, sorted, deduplicated CSR adjacency table together with a parallel
    /// `edge_weights` vector aligned 1:1 with `neighbors` (deduplicating repeated pairs by keeping
    /// the maximum finite weight).
    #[must_use]
    pub fn from_weighted_symmetric_pairs(
        c_len: usize,
        pairs: &[(u16, u16, f32)],
        cutoff_angstroms: f32,
    ) -> (Self, Vec<f32>) {
        let clamped_len = c_len.min(usize::from(u16::MAX));
        let mut canon_edges: Vec<(u16, u16, f32)> = pairs
            .iter()
            .filter_map(|&(a, b, w)| {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let lo_u = usize::from(lo);
                let hi_u = usize::from(hi);
                (hi_u < clamped_len
                    && hi_u.saturating_sub(lo_u) >= MIN_EPISTASIS_SEQ_SEP
                    && w.is_finite())
                .then_some((lo, hi, w))
            })
            .collect();
        canon_edges.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| b.2.total_cmp(&a.2))
        });
        canon_edges.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

        let mut degrees = vec![0u32; clamped_len];
        for &(i, j, _) in &canon_edges {
            degrees[usize::from(i)] += 1;
            degrees[usize::from(j)] += 1;
        }
        let mut offsets = Vec::with_capacity(clamped_len + 1);
        let mut running = 0u32;
        offsets.push(0);
        for deg in &mut degrees {
            let start = running;
            running += *deg;
            *deg = start;
            offsets.push(running);
        }
        let mut neighbors = vec![0u16; running as usize];
        let mut weights = vec![0.0f32; running as usize];
        for &(i, j, w) in &canon_edges {
            let pos_i = degrees[usize::from(i)] as usize;
            degrees[usize::from(i)] += 1;
            neighbors[pos_i] = j;
            weights[pos_i] = w;

            let pos_j = degrees[usize::from(j)] as usize;
            degrees[usize::from(j)] += 1;
            neighbors[pos_j] = i;
            weights[pos_j] = w;
        }
        (
            Self {
                offsets,
                neighbors,
                cutoff_angstroms,
            },
            weights,
        )
    }

    /// Fail-closed validation of CSR invariants: `offsets.len() == c_len + 1`, `offsets[0] == 0`,
    /// monotonic `offsets`, `offsets[c_len] == neighbors.len()`, every `neighbor < c_len`, and
    /// strictly ascending per-row neighbors.
    pub fn validate(&self, c_len: usize) -> anyhow::Result<()> {
        if self.offsets.len() != c_len + 1 {
            anyhow::bail!(
                "PVEP CSR offsets length mismatch: got {}, expected {}",
                self.offsets.len(),
                c_len + 1
            );
        }
        if self.offsets[0] != 0 {
            anyhow::bail!("PVEP CSR offsets[0] must be 0, got {}", self.offsets[0]);
        }
        let expected_edges = u32::try_from(self.neighbors.len())
            .map_err(|_| anyhow::anyhow!("PVEP CSR neighbor count exceeds u32::MAX"))?;
        if self.offsets[c_len] != expected_edges {
            anyhow::bail!(
                "PVEP CSR offsets[c_len] ({}) != n_contacts ({expected_edges})",
                self.offsets[c_len]
            );
        }
        for row in 0..c_len {
            let start = self.offsets[row] as usize;
            let end = self.offsets[row + 1] as usize;
            if end < start || end > self.neighbors.len() {
                anyhow::bail!(
                    "PVEP CSR row {row} has non-monotonic or out-of-bounds slice [{start}..{end})"
                );
            }
            let mut prev: Option<u16> = None;
            for &nbr in &self.neighbors[start..end] {
                if usize::from(nbr) >= c_len {
                    anyhow::bail!(
                        "PVEP CSR neighbor {nbr} out of bounds for c_len={c_len} in row {row}"
                    );
                }
                if prev.is_some_and(|p| nbr <= p) {
                    anyhow::bail!(
                        "PVEP CSR row {row} neighbors must be strictly ascending (saw {nbr} after {prev:?})"
                    );
                }
                prev = Some(nbr);
            }
        }
        Ok(())
    }

    /// Returns `true` iff `col` participates in at least one verified 3D spatial contact
    /// (`|i - j| >= MIN_EPISTASIS_SEQ_SEP`, $C_\alpha - C_\alpha \le \text{cutoff}$).
    /// Unmodeled IDR columns (absent from the 3D coordinate frame) have CSR degree `0` (`false`)
    /// (`INV-KI08-CONTACT3D-IDR-GATE-2`).
    #[inline]
    #[must_use]
    pub fn has_contacts(&self, col: usize) -> bool {
        self.offsets
            .get(col)
            .zip(self.offsets.get(col + 1))
            .is_some_and(|(&start, &end)| end > start && (end as usize) <= self.neighbors.len())
    }

    /// Counts columns in `0..c_len` that have at least one verified 3D spatial contact in $O(L)$
    /// (`INV-KI08-CONTACT3D-IDR-GATE-2`).
    #[must_use]
    pub fn count_contacting_cols(&self, c_len: usize) -> usize {
        (0..c_len).filter(|&col| self.has_contacts(col)).count()
    }

    #[inline]
    #[must_use]
    pub fn are_contacting(&self, col_a: usize, col_b: usize) -> bool {
        if col_a.abs_diff(col_b) < MIN_EPISTASIS_SEQ_SEP {
            return false;
        }
        let Some(&start) = self.offsets.get(col_a) else {
            return false;
        };
        let Some(&end) = self.offsets.get(col_a + 1) else {
            return false;
        };
        let (s, e) = (start as usize, end as usize);
        if s >= e || e > self.neighbors.len() {
            return false;
        }
        let Ok(target) = u16::try_from(col_b) else {
            return false;
        };
        self.neighbors[s..e].binary_search(&target).is_ok()
    }
}
