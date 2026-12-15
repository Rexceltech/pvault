//! L1-Resident Direct-Mapped 2-Slot PSSM 3-Mer Banded Diagonal Prefilter
//! (`pvault_core::search::pssm_3mer_prefilter`).
//!
//! Implements the MMseqs2-style profile 3-mer banded diagonal prefilter (Steinegger & Söding
//! 2017, *Nat. Biotechnol.* 35:1026–1028; `INV-TEMPLATE-PSSM-P1D-PASS2`) shared canonically
//! across `.p3d.p1d` template discovery and Pass-2/3 `CentroidArena` homolog prefiltering.

use crate::blosum::BLOSUM62_BG_PROBS;
use crate::packed::unpack_residue_at;
use crate::search::align_dp::QueryPssmProfile;
use crate::simd::{max_u16_64, visit_packed_residue_blocks_5bit};
use crate::types::{CentroidCol0, Residue};

/// L1D-resident (`31.25 KiB`) direct-mapped 2-slot MMseqs2-style PSSM 3-mer banded diagonal
/// prefilter (Steinegger & Söding 2017, *Nat. Biotechnol.* 35:1026–1028).
///
/// Indexes every canonical 20-AA 3-mer (`20^3 = 8,000`) whose composition-biased position-specific
/// PSSM log-odds sum `S(q, a0) + S(q+1, a1) + S(q+2, a2) >= T_3mer`, storing the top-2 distinct
/// query bands `(score_clamped << 6) | ((q_pos >> 3) & 63)` directly in `lut[kmer]` with zero CSR
/// indirection. Uses 8-residue diagonal bands (`pos >> 3`, `64` bins = `512`-residue wrap modulus)
/// plus adjacent-band summation (`bins[d] + bins[(d + 1) & 63]`) so remote alignments with loop
/// indels up to `±15` residues accumulate coherently into a single peak, normalized by exact
/// LUT-derived length background.
#[derive(Clone, Debug)]
pub struct Pssm3MerDiagonalPrefilter {
    /// Direct-mapped top-2 `(score_clamped << 6) | ((q_pos >> 3) & 63)` entries (`0` = empty).
    /// `None` when `pssm.len() < 3` (`0 B` heap allocation).
    lut: Option<Box<[[u16; 2]; Self::SPACE]>>,
    /// LUT-derived background score per 256 target residues in a 2-band window (`1.05 * E[2-band/res]`).
    bg_per_256_res: u32,
    /// Number of non-zero posting entries populated in `lut` (`0..=16_000`).
    populated_postings: u32,
}

const _: () = assert!(core::mem::size_of::<Pssm3MerDiagonalPrefilter>() <= 16);

type TopColAas = ([(u8, i16); Pssm3MerDiagonalPrefilter::MAX_COL_AAS], usize);

#[derive(Copy, Clone, Debug)]
struct Pssm3MerScanState {
    bins: [u16; 64],
    a0_400: usize,
    a1_20: usize,
    valid_run: u8,
    any_hit: bool,
}

impl Pssm3MerScanState {
    #[inline]
    const fn new() -> Self {
        Self {
            bins: [0u16; 64],
            a0_400: 0,
            a1_20: 0,
            valid_run: 0,
            any_hit: false,
        }
    }

    #[inline]
    fn accumulate_kmer(
        bins: &mut [u16; 64],
        lut: &[[u16; 2]; Pssm3MerDiagonalPrefilter::SPACE],
        kmer: usize,
        t_band: usize,
        any_hit: &mut bool,
    ) {
        let pair = lut[kmer];
        let p0 = pair[0];
        if p0 != 0 {
            let d0 = t_band.wrapping_sub(usize::from(p0 & 63)) & 63;
            bins[d0] = bins[d0].saturating_add(p0 >> 6);
            let p1 = pair[1];
            if p1 != 0 {
                let d1 = t_band.wrapping_sub(usize::from(p1 & 63)) & 63;
                bins[d1] = bins[d1].saturating_add(p1 >> 6);
            }
            *any_hit = true;
        }
    }

    #[inline]
    fn push_residue(
        &mut self,
        lut: &[[u16; 2]; Pssm3MerDiagonalPrefilter::SPACE],
        res: Residue,
        t_idx: usize,
    ) {
        let code = res.as_usize();
        if code < 20 {
            if self.valid_run >= 2 {
                let kmer = self.a0_400 + self.a1_20 + code;
                let t_band = (t_idx - 2) >> 3;
                Self::accumulate_kmer(&mut self.bins, lut, kmer, t_band, &mut self.any_hit);
            } else {
                self.valid_run += 1;
            }
            self.a0_400 = self.a1_20 * 20;
            self.a1_20 = code * 20;
        } else {
            self.valid_run = 0;
        }
    }

    /// Branchless-canonical 8-residue block fast path for primed (`base >= 8`, `valid_run >= 2`)
    /// SWAR blocks: eliminates per-residue `code < 20`, `valid_run >= 2`, and `t_band` shift checks.
    #[inline]
    fn push_block8(
        &mut self,
        lut: &[[u16; 2]; Pssm3MerDiagonalPrefilter::SPACE],
        base: u16,
        block: [Residue; 8],
    ) {
        let mut all_canonical = self.valid_run >= 2 && base >= 8;
        for &r in &block {
            all_canonical &= r.as_u8() < 20;
        }
        if all_canonical {
            let band_cur = usize::from(base) >> 3;
            let band_prev = band_cur - 1;
            let mut a0_400 = self.a0_400;
            let mut a1_20 = self.a1_20;
            let mut any_hit = self.any_hit;
            for (k, &res) in block.iter().enumerate() {
                let code = res.as_usize();
                let kmer = a0_400 + a1_20 + code;
                let t_band = if k < 2 { band_prev } else { band_cur };
                Self::accumulate_kmer(&mut self.bins, lut, kmer, t_band, &mut any_hit);
                a0_400 = a1_20 * 20;
                a1_20 = code * 20;
            }
            self.a0_400 = a0_400;
            self.a1_20 = a1_20;
            self.any_hit = any_hit;
        } else {
            let b_usize = usize::from(base);
            for (k, &res) in block.iter().enumerate() {
                self.push_residue(lut, res, b_usize + k);
            }
        }
    }

    #[inline]
    fn finalize(&self, target_len: usize, bg_per_256_res: u32) -> u16 {
        if !self.any_hit {
            return 0;
        }
        let mut adj = [0u16; 64];
        for (d, slot) in adj.iter_mut().enumerate() {
            *slot = self.bins[d].saturating_add(self.bins[(d + 1) & 63]);
        }
        let peak = max_u16_64(&adj);
        let bg = u16::try_from((target_len as u64).saturating_mul(u64::from(bg_per_256_res)) >> 8)
            .unwrap_or(u16::MAX);
        peak.saturating_sub(bg)
    }
}

impl Pssm3MerDiagonalPrefilter {
    /// Total canonical 20-AA 3-mer table size (`20^3 = 8,000`, `31.25 KiB` for `[u16; 2]` slots).
    pub const SPACE: usize = 8_000;
    const MAX_COL_AAS: usize = 7;

    const EMPTY: Self = Self {
        lut: None,
        bg_per_256_res: 0,
        populated_postings: 0,
    };

    #[expect(clippy::cast_possible_truncation, reason = "aa < 20 fits in u8")]
    fn build_top_column_aas(pssm: &QueryPssmProfile) -> Vec<TopColAas> {
        let q_len = pssm.len();
        let comp_bias = pssm.local_comp_bias();
        let mut col_top: Vec<TopColAas> = Vec::with_capacity(q_len);
        for qi in 0..q_len {
            let row = pssm.row(qi);
            let qb = i16::from(comp_bias.get(qi).copied().unwrap_or(0));
            let mut all_aa: [(u8, i16); 20] = [(0, i16::MIN); 20];
            for (aa, slot) in all_aa.iter_mut().enumerate() {
                *slot = (aa as u8, i16::from(row[aa]) + qb);
            }
            all_aa.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let floor = (all_aa[0].1 - 7).max(-2);
            let mut top = [(0u8, i16::MIN); Self::MAX_COL_AAS];
            let mut n = 0usize;
            for &(aa, sc) in all_aa.iter().take(Self::MAX_COL_AAS) {
                if sc >= floor {
                    top[n] = (aa, sc);
                    n += 1;
                }
            }
            col_top.push((top, n));
        }
        col_top
    }

    #[inline]
    fn insert_kmer_posting(slot: &mut [u16; 2], packed: u16, q_band: u16) {
        if packed > slot[0] {
            if (slot[0] & 63) != q_band {
                slot[1] = slot[0];
            }
            slot[0] = packed;
        } else if (slot[0] & 63) != q_band && packed > slot[1] {
            slot[1] = packed;
        }
    }

    fn populate_window_3mers(
        lut: &mut [[u16; 2]; Self::SPACE],
        t0: &[(u8, i16)],
        t1: &[(u8, i16)],
        t2: &[(u8, i16)],
        threshold: i16,
        q_band: u16,
    ) {
        let (Some(first1), Some(first2)) = (t1.first(), t2.first()) else {
            return;
        };
        let max1 = first1.1;
        let max2 = first2.1;
        for &(a0, s0) in t0 {
            if s0 + max1 + max2 < threshold {
                break;
            }
            let base0 = usize::from(a0) * 400;
            for &(a1, s1) in t1 {
                if s0 + s1 + max2 < threshold {
                    break;
                }
                let base01 = base0 + usize::from(a1) * 20;
                for &(a2, s2) in t2 {
                    let tot = s0 + s1 + s2;
                    if tot < threshold {
                        break;
                    }
                    let kmer = base01 + usize::from(a2);
                    let packed = (tot.clamp(1, 255).cast_unsigned() << 6) | q_band;
                    Self::insert_kmer_posting(&mut lut[kmer], packed, q_band);
                }
            }
        }
    }

    /// Computes the exact Robinson & Robinson (1991) background-weighted expected LUT score per
    /// target residue `E_p[S_lut(a0, a1, a2)] = sum_{a0,a1,a2 < 20} p(a0) * p(a1) * p(a2) * (s0 + s1)`
    /// alongside the populated posting count (`0..=16_000`).
    ///
    /// Uses factored nested sums skipping empty LUT entries (`pair[0] == 0`, since `insert_kmer_posting`
    /// always populates slot `0` before slot `1`), replacing the biased uniform `(1/20)^3` assumption
    /// (`LLL` is `5.87x` above uniform and `WWW` is `53.1x` below uniform under Robinson & Robinson `BLOSUM62_BG_PROBS`).
    #[must_use]
    fn compute_rr_expected_score_and_postings(lut: &[[u16; 2]; Self::SPACE]) -> (f64, u32) {
        let mut expected_score_per_res = 0.0f64;
        let mut populated_postings = 0u32;
        for (a0, &p0) in BLOSUM62_BG_PROBS.iter().enumerate().take(20) {
            let mut sum_a1 = 0.0f64;
            let base0 = a0 * 400;
            for (a1, &p1) in BLOSUM62_BG_PROBS.iter().enumerate().take(20) {
                let mut sum_a2 = 0.0f64;
                let row = &lut[base0 + a1 * 20..base0 + a1 * 20 + 20];
                for (&p2, pair) in BLOSUM62_BG_PROBS[..20].iter().zip(row.iter()) {
                    if pair[0] != 0 {
                        let score_sum = u32::from(pair[0] >> 6) + u32::from(pair[1] >> 6);
                        sum_a2 += f64::from(p2) * f64::from(score_sum);
                        populated_postings += 1 + u32::from(pair[1] != 0);
                    }
                }
                if sum_a2 > 0.0 {
                    sum_a1 += f64::from(p1) * sum_a2;
                }
            }
            if sum_a1 > 0.0 {
                expected_score_per_res += f64::from(p0) * sum_a1;
            }
        }
        (expected_score_per_res, populated_postings)
    }

    /// Builds an L1D-resident (`31.25 KiB`) direct-mapped 2-slot PSSM 3-mer diagonal prefilter
    /// from `pssm`, using `pssm.local_comp_bias()` to suppress low-complexity 3-mer spam.
    ///
    /// Queries shorter than 3 residues allocate `0 B` (`is_empty() == true`) and return score `0`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "q_band < 64 fits in u16; expected_score_per_res <= 510.0 so (expected * 8.4).floor().max(16.0) <= 4284.0 fits losslessly in u32"
    )]
    pub fn build(pssm: &QueryPssmProfile) -> Self {
        let q_len = pssm.len();
        if q_len < 3 {
            return Self::EMPTY;
        }
        let Ok(mut lut): Result<Box<[[u16; 2]; Self::SPACE]>, _> =
            vec![[0u16; 2]; Self::SPACE].into_boxed_slice().try_into()
        else {
            return Self::EMPTY;
        };

        let threshold: i16 = if q_len < 80 {
            10
        } else if q_len > 300 {
            13
        } else {
            11
        };
        let col_top = Self::build_top_column_aas(pssm);

        for qi in 0..(q_len - 2) {
            let (t0, n0) = col_top[qi];
            let (t1, n1) = col_top[qi + 1];
            let (t2, n2) = col_top[qi + 2];
            if n0 == 0 || n1 == 0 || n2 == 0 {
                continue;
            }
            let q_band = ((qi >> 3) & 63) as u16;
            Self::populate_window_3mers(
                &mut lut,
                &t0[..n0],
                &t1[..n1],
                &t2[..n2],
                threshold,
                q_band,
            );
        }

        // Exact Robinson-Robinson (1991) expected random 2-band score per 256 target residues:
        // E[score/res in 2 of 64 bins] = E_RR[score/res] * (2 / 64);
        // scale by 1.05 * 256 => (2 / 64) * 1.05 * 256 = 8.4.
        let (expected_score_per_res, populated_postings) =
            Self::compute_rr_expected_score_and_postings(&lut);
        let bg_per_256_res = (expected_score_per_res * 8.4).floor().max(16.0) as u32;

        Self {
            lut: Some(lut),
            bg_per_256_res,
            populated_postings,
        }
    }

    /// Returns `true` when the prefilter was built from a `< 3`-residue profile (`0 B` allocated).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lut.is_none()
    }

    /// Returns `true` when at least one canonical 20-AA 3-mer cleared the biased score threshold
    /// (returns `false` on `< 3`-residue, all-`X`, or composition-suppressed homopolymer profiles).
    #[inline]
    #[must_use]
    pub const fn has_postings(&self) -> bool {
        self.populated_postings > 0
    }

    /// Returns the LUT-derived random 2-band background score per 256 target residues.
    #[inline]
    #[must_use]
    pub const fn bg_per_256_res(&self) -> u32 {
        self.bg_per_256_res
    }

    /// Scores a 5-bit packed sequence directly from `mmap` (`CentroidArena` or `.p3d.p1d`) with
    /// zero heap allocations, returning the length-adjusted indel-tolerant 2-band peak PSSM 3-mer
    /// diagonal score.
    #[inline]
    #[must_use]
    pub fn score_packed_5bit(&self, packed_aa: &[u8], len: u16) -> u16 {
        if len < 3 {
            return 0;
        }
        let Some(lut) = self.lut.as_deref() else {
            return 0;
        };
        let mut state = Pssm3MerScanState::new();
        let tail_start = visit_packed_residue_blocks_5bit(packed_aa, len, |base, block| {
            state.push_block8(lut, base, block);
        });
        for t_idx in tail_start..len {
            let Some(res) = CentroidCol0::new(t_idx).and_then(|p| unpack_residue_at(packed_aa, p))
            else {
                break;
            };
            state.push_residue(lut, res, usize::from(t_idx));
        }
        state.finalize(usize::from(len), self.bg_per_256_res)
    }

    /// Scores an unpacked `&[Residue]` slice with zero heap allocations, returning the exact
    /// bit-identical length-adjusted indel-tolerant 2-band peak PSSM 3-mer diagonal score as
    /// [`Self::score_packed_5bit`].
    #[inline]
    #[must_use]
    pub fn score_residues(&self, residues: &[Residue]) -> u16 {
        if residues.len() < 3 {
            return 0;
        }
        let Some(lut) = self.lut.as_deref() else {
            return 0;
        };
        let mut state = Pssm3MerScanState::new();
        for (t_idx, &res) in residues.iter().enumerate() {
            state.push_residue(lut, res, t_idx);
        }
        state.finalize(residues.len(), self.bg_per_256_res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack_residues_5bit;

    fn deterministic_residues(len: usize, seed: u64, with_ambiguous: bool) -> Vec<Residue> {
        let mut x = seed | 1;
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if with_ambiguous && idx % 37 == 11 {
                let amb = [
                    Residue::X,
                    Residue::B,
                    Residue::Z,
                    Residue::J,
                    Residue::U,
                    Residue::O,
                ][usize::try_from(x % 6).expect("rem < 6")];
                out.push(amb);
            } else {
                out.push(Residue::ALL[usize::try_from(x % 20).expect("rem < 20")]);
            }
        }
        out
    }

    #[test]
    fn test_pssm_3mer_prefilter_packed_vs_unpacked_exact_parity_0_to_2048() {
        // Test across short (< 80), medium (80..=300), and long (> 300, wrapping > 512) queries.
        for &(q_len, q_seed) in &[(2usize, 11u64), (48, 23), (160, 47), (640, 89)] {
            let query = deterministic_residues(q_len, q_seed, true);
            let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
            let prefilter = Pssm3MerDiagonalPrefilter::build(&pssm);
            assert_eq!(prefilter.is_empty(), q_len < 3);

            let lengths = [
                0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 256, 511, 512, 513,
                1024, 2048,
            ];
            for &t_len in &lengths {
                let target = deterministic_residues(t_len, q_seed ^ (t_len as u64 * 0x9E37), true);
                let packed = pack_residues_5bit(&target);
                let len_u16 = u16::try_from(t_len).expect("t_len <= 2048 fits in u16");
                assert_eq!(
                    prefilter.score_packed_5bit(&packed, len_u16),
                    prefilter.score_residues(&target),
                    "packed vs unpacked mismatch for q_len={q_len}, t_len={t_len}"
                );
            }

            // Also verify exact parity on a mutated/indel-shifted homolog of the query itself.
            if q_len >= 48 {
                let mut homolog = Vec::with_capacity(q_len + 12);
                homolog.extend_from_slice(&query[..q_len / 2]);
                homolog.extend_from_slice(&deterministic_residues(7, 999, false));
                homolog.extend_from_slice(&query[q_len / 2..]);
                let packed = pack_residues_5bit(&homolog);
                let len_u16 = u16::try_from(homolog.len()).expect("fits u16");
                let sc_packed = prefilter.score_packed_5bit(&packed, len_u16);
                let sc_unpacked = prefilter.score_residues(&homolog);
                assert_eq!(sc_packed, sc_unpacked);
                assert!(
                    sc_packed > 40,
                    "indel-shifted homolog should score strongly (got {sc_packed})"
                );
            }
        }
    }

    #[test]
    fn test_pssm_3mer_prefilter_discriminates_homolog_and_handles_truncated_and_x() {
        let query = deterministic_residues(120, 0xCAFE_BABE, false);
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let prefilter = Pssm3MerDiagonalPrefilter::build(&pssm);
        assert!(!prefilter.is_empty());
        assert!(prefilter.bg_per_256_res() >= 16);

        // Homolog with ~35% mutations and a 6-residue internal deletion.
        let mut homolog = query.clone();
        for (idx, r) in homolog.iter_mut().enumerate() {
            if idx % 3 == 0 {
                *r = Residue::ALL[(r.as_usize() + 1) % 20];
            }
        }
        homolog.drain(50..56);

        let unrelated = deterministic_residues(120, 0xDEAD_BEEF, false);
        let poly_x = vec![Residue::X; 120];
        let poly_e = vec![Residue::E; 120];

        let sc_homolog = prefilter.score_residues(&homolog);
        let sc_unrelated = prefilter.score_residues(&unrelated);
        let sc_x = prefilter.score_residues(&poly_x);
        let sc_e = prefilter.score_residues(&poly_e);

        assert_eq!(sc_x, 0, "all-X target must score 0");
        assert!(
            sc_homolog > sc_unrelated.saturating_add(30),
            "homolog ({sc_homolog}) must strongly outscore unrelated ({sc_unrelated})"
        );
        assert!(
            sc_homolog > sc_e.saturating_add(30),
            "homolog ({sc_homolog}) must strongly outscore poly-E ({sc_e})"
        );

        // Truncated packed slice must fail closed without panicking.
        let packed = pack_residues_5bit(&homolog);
        let truncated = &packed[..packed.len() / 2];
        let _ = prefilter.score_packed_5bit(
            truncated,
            u16::try_from(homolog.len()).expect("len fits u16"),
        );
    }

    #[test]
    fn test_pssm_3mer_prefilter_has_postings_false_for_short_all_x_and_homopolymers() {
        let short =
            Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(&[
                Residue::A,
                Residue::L,
            ]));
        assert!(short.is_empty());
        assert!(!short.has_postings());

        let all_x = Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(
            &[Residue::X; 40],
        ));
        assert!(!all_x.is_empty());
        assert!(!all_x.has_postings());

        let poly_a = Pssm3MerDiagonalPrefilter::build(
            &QueryPssmProfile::from_query_blosum62_prior(&[Residue::A; 40]),
        );
        assert!(!poly_a.has_postings());

        let poly_e = Pssm3MerDiagonalPrefilter::build(
            &QueryPssmProfile::from_query_blosum62_prior(&[Residue::E; 40]),
        );
        assert!(!poly_e.has_postings());

        let globular =
            Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(
                &deterministic_residues(40, 0x1234, false),
            ));
        assert!(globular.has_postings());
    }

    #[test]
    fn test_pssm_3mer_prefilter_robinson_robinson_background_weights_lll_vs_www() {
        let l_idx = Residue::L.as_usize();
        let w_idx = Residue::W.as_usize();
        let lll_kmer = l_idx * 400 + l_idx * 20 + l_idx;
        let www_kmer = w_idx * 400 + w_idx * 20 + w_idx;
        let packed_score = 20u16 << 6;

        let mut lut_lll: Box<[[u16; 2]; Pssm3MerDiagonalPrefilter::SPACE]> =
            vec![[0u16; 2]; Pssm3MerDiagonalPrefilter::SPACE]
                .into_boxed_slice()
                .try_into()
                .expect("8000-entry LUT");
        lut_lll[lll_kmer][0] = packed_score;
        let (e_lll, cnt_lll) =
            Pssm3MerDiagonalPrefilter::compute_rr_expected_score_and_postings(&lut_lll);

        let mut lut_www: Box<[[u16; 2]; Pssm3MerDiagonalPrefilter::SPACE]> =
            vec![[0u16; 2]; Pssm3MerDiagonalPrefilter::SPACE]
                .into_boxed_slice()
                .try_into()
                .expect("8000-entry LUT");
        lut_www[www_kmer][0] = packed_score;
        let (e_www, cnt_www) =
            Pssm3MerDiagonalPrefilter::compute_rr_expected_score_and_postings(&lut_www);

        assert_eq!(cnt_lll, 1);
        assert_eq!(cnt_www, 1);

        let p_l = f64::from(BLOSUM62_BG_PROBS[l_idx]);
        let p_w = f64::from(BLOSUM62_BG_PROBS[w_idx]);
        let uniform = 1.0 / 8_000.0;
        let expected_lll = 20.0 * p_l * p_l * p_l;
        let expected_www = 20.0 * p_w * p_w * p_w;

        assert!((e_lll - expected_lll).abs() < 1e-12);
        assert!((e_www - expected_www).abs() < 1e-12);

        // Under Robinson & Robinson (1991) BLOSUM62_BG_PROBS, LLL is ~5.87x above uniform (1/20)^3
        // and WWW is ~53.1x below uniform (ratio ~312x).
        let lll_vs_uniform = (p_l * p_l * p_l) / uniform;
        let uniform_vs_www = uniform / (p_w * p_w * p_w);
        assert!(
            lll_vs_uniform > 5.7 && lll_vs_uniform < 6.1,
            "expected LLL ~5.87x above uniform under Robinson & Robinson (1991), got {lll_vs_uniform}"
        );
        assert!(
            uniform_vs_www > 51.0 && uniform_vs_www < 55.0,
            "expected WWW ~53.1x below uniform under Robinson & Robinson (1991), got {uniform_vs_www}"
        );
        assert!(
            (e_lll / e_www - (p_l / p_w).powi(3)).abs() < 1e-6,
            "expected LLL/WWW background ratio == (p_L/p_W)^3"
        );

        // Verify full-profile background calibration on diverse (high-complexity, non-periodic)
        // 240-aa profiles so local composition bias does not suppress postings:
        // - Frequent-residue-rich profile (L,A,G,V,S,E,K,I,D,T): RR bg > 16 and > uniform estimate.
        // - Rare-residue-rich profile (W,C,H,M,Y,F): RR expected score strictly below uniform, and
        //   strictly lower bg_per_256_res than the frequent-residue profile.
        let freq_aas = [
            Residue::L,
            Residue::A,
            Residue::G,
            Residue::V,
            Residue::S,
            Residue::E,
            Residue::K,
            Residue::I,
            Residue::D,
            Residue::T,
        ];
        let rare_aas = [
            Residue::W,
            Residue::C,
            Residue::H,
            Residue::M,
            Residue::Y,
            Residue::F,
        ];
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let q_freq: Vec<Residue> = (0..240)
            .map(|_| {
                let idx = usize::try_from(next_u64() % (freq_aas.len() as u64)).expect("in bounds");
                freq_aas[idx]
            })
            .collect();
        let q_rare: Vec<Residue> = (0..240)
            .map(|_| {
                let idx = usize::try_from(next_u64() % (rare_aas.len() as u64)).expect("in bounds");
                rare_aas[idx]
            })
            .collect();
        let pre_freq =
            Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(&q_freq));
        let pre_rare =
            Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(&q_rare));
        assert!(
            pre_freq.bg_per_256_res() > 16,
            "frequent-residue 240-aa PSSM should exceed the 16-floor (got {})",
            pre_freq.bg_per_256_res()
        );
        assert!(
            pre_freq.bg_per_256_res() > pre_rare.bg_per_256_res(),
            "frequent-residue PSSM bg_per_256_res ({}) must strictly exceed rare-residue PSSM ({})",
            pre_freq.bg_per_256_res(),
            pre_rare.bg_per_256_res()
        );
    }
}
