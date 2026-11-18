//! Compact Flat-1D CSR 3D Contact Adjacency & Epistasis Noise-Suppression Gating.

use super::MIN_EPISTASIS_SEQ_SEP;
use serde::{Deserialize, Serialize};

/// Pairwise epistasis noise-suppression mode (`1 byte`, non-zero niche, `INV-EPISTASIS-1024-CONTACT-APC-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
