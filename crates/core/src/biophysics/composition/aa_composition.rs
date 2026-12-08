//! Amino acid composition vector (`AaComposition`), Kyte-Doolittle 19-aa hydropathy windows,
//! Guruprasad (1990) dipeptide instability index, and molecular-weight length bounds.

use super::super::{
    BiophysicsSummaryDto, C_LOG2_C_LUT, C_LOG2_C_LUT_LEN, C_TERM_PKA_COUNT, GURUPRASAD_DIWV_1990,
    KYTE_DOOLITTLE_TENTHS, KYTE_DOOLITTLE_TENTHS_32, KYTE_DOOLITTLE_TM_WINDOW, N_TERM_PKA_COUNT,
    NON_CANONICAL_RESIDUE_MASS_DA, PKA_ARG, PKA_ASP, PKA_C_TERM_F64_LUT, PKA_CYS, PKA_GLU, PKA_HIS,
    PKA_LYS, PKA_N_TERM_F64_LUT, PKA_SEC, PKA_TYR, PYRROLYSINE_RESIDUE_MASS_DA, Q74_ARG, Q74_ASP,
    Q74_CYS, Q74_GLU, Q74_HIS, Q74_LYS, Q74_SEC, Q74_TYR, RESIDUE_AVERAGE_MASS_DA, Residue,
    SELENOCYSTEINE_RESIDUE_MASS_DA, TERMINAL_WATER_MASS_DA, c_term_pka_slot, n_term_pka_slot,
    packed_8x_5bit_has_lane_eq, pka_c_term, pka_n_term, q74_c_term, q74_n_term,
};
use super::terminal::{unpack_tail_w40, visit_packed_5bit_codes};
use super::topology::ConstructTopologyMetrics;
use crate::packed::{packed_5bit_byte_len, unpack_5bit_residue_at};

const KD19_WINDOW_TENTHS_DENOM: f32 = 190.0;
const _: () = assert!(KYTE_DOOLITTLE_TM_WINDOW * 10 == 190);

/// Pace et al. (1995) molar extinction coefficient for Tryptophan at 280 nm ($\text{M}^{-1}\,\text{cm}^{-1}$).
pub const EPS280_TRP: u32 = 5_500;
/// Pace et al. (1995) molar extinction coefficient for Tyrosine at 280 nm ($\text{M}^{-1}\,\text{cm}^{-1}$).
pub const EPS280_TYR: u32 = 1_490;
/// Pace et al. (1995) molar extinction coefficient per Cystine disulfide bond at 280 nm ($\text{M}^{-1}\,\text{cm}^{-1}$).
pub const EPS280_CYSTINE: u32 = 125;

#[inline]
fn accum_packed_w40_bins(bins: &mut [u16; 32], w: u64) {
    bins[(w & 0x1F) as usize] += 1;
    bins[((w >> 5) & 0x1F) as usize] += 1;
    bins[((w >> 10) & 0x1F) as usize] += 1;
    bins[((w >> 15) & 0x1F) as usize] += 1;
    bins[((w >> 20) & 0x1F) as usize] += 1;
    bins[((w >> 25) & 0x1F) as usize] += 1;
    bins[((w >> 30) & 0x1F) as usize] += 1;
    bins[((w >> 35) & 0x1F) as usize] += 1;
}

/// Closed redox convention for Pace et al. (1995) / `ExPASy` `ProtParam` $\text{UV}_{280}$
/// molar and specific extinction calculations (`size_of::<Option<ExtinctionRedoxConvention>>() == 1`,
/// `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExtinctionRedoxConvention {
    /// Oxidized cystine convention (`5500*n_W + 1490*n_Y + 125*floor(n_C / 2)`), matching
    /// `ExPASy` `ProtParam` primary $A_{280}$, [`BiophysicsSummaryDto::a280_01pct`], and `.pvault`
    /// Section 6 `RawSeqBiophys`.
    OxidizedDisulfides = 1,
    /// Reduced free-thiol (`-SH`) convention (`5500*n_W + 1490*n_Y`, zero disulfide contribution),
    /// appropriate for cytosolic/reducing-buffer proteins.
    ReducedThiols = 2,
}

const _: () = assert!(core::mem::size_of::<ExtinctionRedoxConvention>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExtinctionRedoxConvention>>() == 1);

/// Stack-allocated (`48 bytes`), zero-heap-allocation amino acid composition vector tracking
/// canonical 20 AAs, Selenocysteine (`U`), Pyrrolysine (`O`), generic non-canonical/ambiguous
/// codes (`B, Z, J, X`), and 1-byte niche terminal residues (`n_term`, `c_term`) for `ExPASy`
/// `ProtParam` / Bjellqvist (1993, 1994) residue-specific terminal `pKa` titration (`BjellqvistPi-v2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AaComposition {
    pub(in crate::biophysics) counts: [u16; 20],
    pub(in crate::biophysics) sec_count: u16,
    pub(in crate::biophysics) pyl_count: u16,
    pub(in crate::biophysics) non_canonical: u16,
    pub(in crate::biophysics) n_term: Option<Residue>,
    pub(in crate::biophysics) c_term: Option<Residue>,
}

const _: () = assert!(core::mem::size_of::<AaComposition>() == 48);

/// Named bundle returned by [`AaComposition::gravy_entropy_a280_and_mw_with_totals`] replacing an
/// anonymous 4-float tuple (`C4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(in crate::biophysics) struct FusedCompositionMetrics {
    pub gravy: f32,
    pub entropy_bits: f32,
    pub a280_01pct: f32,
    pub mw_da: f32,
}

impl AaComposition {
    pub const EMPTY: Self = Self {
        counts: [0; 20],
        sec_count: 0,
        pyl_count: 0,
        non_canonical: 0,
        n_term: None,
        c_term: None,
    };

    /// Constructs an [`AaComposition`] directly from canonical 20-AA counts and a non-canonical count
    /// (with default unspecified termini `None` -> `pKa_N = 7.50`, `pKa_C = 3.55`).
    #[inline]
    #[must_use]
    pub const fn from_raw_parts(counts: [u16; 20], non_canonical: u16) -> Self {
        Self {
            counts,
            sec_count: 0,
            pyl_count: 0,
            non_canonical,
            n_term: None,
            c_term: None,
        }
    }

    /// Constructs an [`AaComposition`] directly from canonical 20-AA counts, Selenocysteine (`U`) count,
    /// and generic non-canonical count (with default unspecified termini `None`).
    #[inline]
    #[must_use]
    pub const fn from_raw_parts_with_sec(
        counts: [u16; 20],
        sec_count: u16,
        non_canonical: u16,
    ) -> Self {
        Self {
            counts,
            sec_count,
            pyl_count: 0,
            non_canonical,
            n_term: None,
            c_term: None,
        }
    }

    /// Constructs an [`AaComposition`] directly from canonical 20-AA counts, Selenocysteine (`U`) count,
    /// Pyrrolysine (`O`) count, and generic non-canonical count (with default unspecified termini `None`).
    #[inline]
    #[must_use]
    pub const fn from_raw_parts_with_sec_pyl(
        counts: [u16; 20],
        sec_count: u16,
        pyl_count: u16,
        non_canonical: u16,
    ) -> Self {
        Self {
            counts,
            sec_count,
            pyl_count,
            non_canonical,
            n_term: None,
            c_term: None,
        }
    }

    /// Returns the tracked N-terminal residue (`None` if empty or unspecified).
    #[inline]
    #[must_use]
    pub const fn n_term(&self) -> Option<Residue> {
        self.n_term
    }

    /// Returns the tracked C-terminal residue (`None` if empty or unspecified).
    #[inline]
    #[must_use]
    pub const fn c_term(&self) -> Option<Residue> {
        self.c_term
    }

    /// Returns a copy of `self` with explicit terminal residues (`n_term`, `c_term`) set for
    /// `ExPASy` Bjellqvist (1993, 1994) terminal `pKa` evaluation.
    #[inline]
    #[must_use]
    pub const fn with_termini(mut self, n_term: Option<Residue>, c_term: Option<Residue>) -> Self {
        self.n_term = n_term;
        self.c_term = c_term;
        self
    }

    /// Sets the tracked N-terminal and C-terminal residues in place (used by streaming delta decoders).
    #[inline]
    pub const fn set_termini(&mut self, n_term: Option<Residue>, c_term: Option<Residue>) {
        self.n_term = n_term;
        self.c_term = c_term;
    }

    /// Returns a new [`AaComposition`] with a single canonical substitution `wt -> target` applied
    /// in $O(1)$ stack arithmetic (`INV-D2-PROSS-COLLOIDAL-GUARD-6`).
    #[inline]
    #[must_use]
    pub const fn with_substitution(mut self, wt: Residue, target: Residue) -> Self {
        let wt_idx = wt.as_usize();
        let tgt_idx = target.as_usize();
        if wt_idx < 20 && tgt_idx < 20 && wt_idx != tgt_idx && self.counts[wt_idx] > 0 {
            self.counts[wt_idx] -= 1;
            self.counts[tgt_idx] = self.counts[tgt_idx].saturating_add(1);
        }
        self
    }

    /// Returns a new [`AaComposition`] with a position-aware canonical substitution `wt -> target`
    /// at 0-based `pos_0based` inside a slice of length `seq_len`, updating `n_term` when
    /// `pos_0based == 0` and `c_term` when `pos_0based + 1 == seq_len`.
    #[inline]
    #[must_use]
    pub const fn with_substitution_at_pos(
        mut self,
        pos_0based: usize,
        seq_len: usize,
        wt: Residue,
        target: Residue,
    ) -> Self {
        let wt_idx = wt.as_usize();
        let tgt_idx = target.as_usize();
        if wt_idx < 20 && tgt_idx < 20 && wt_idx != tgt_idx && self.counts[wt_idx] > 0 {
            self.counts[wt_idx] -= 1;
            self.counts[tgt_idx] = self.counts[tgt_idx].saturating_add(1);
            if seq_len > 0 {
                if pos_0based == 0 {
                    self.n_term = Some(target);
                }
                if pos_0based + 1 == seq_len {
                    self.c_term = Some(target);
                }
            }
        }
        self
    }

    #[inline]
    pub(in crate::biophysics) fn from_bins_with_termini(
        bins: &[u16; 32],
        n_term: Option<Residue>,
        c_term: Option<Residue>,
    ) -> Self {
        Self::from_bins(bins, n_term, c_term)
    }

    #[inline]
    fn from_bins(bins: &[u16; 32], n_term: Option<Residue>, c_term: Option<Residue>) -> Self {
        let mut counts = [0u16; 20];
        counts.copy_from_slice(&bins[..20]);
        let sec_count = bins[Residue::U.as_usize()];
        let pyl_count = bins[Residue::O.as_usize()];
        let non_canonical = bins[20] + bins[21] + bins[22] + bins[25];
        Self {
            counts,
            sec_count,
            pyl_count,
            non_canonical,
            n_term,
            c_term,
        }
    }

    /// Builds an [`AaComposition`] in a single branchless linear pass over `residues`, recording
    /// exact `(n_term, c_term)` terminal residues for `BjellqvistPi-v2`.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        let n_term = residues.first().copied();
        let c_term = residues.last().copied();
        if u16::try_from(residues.len()).is_ok() {
            let mut bins = [0u16; 32];
            for &r in residues {
                bins[r.as_usize() & 0x1F] += 1;
            }
            return Self::from_bins(&bins, n_term, c_term);
        }
        let mut comp = Self::EMPTY;
        for &r in residues {
            comp.add_residue(r);
        }
        comp.n_term = n_term;
        comp.c_term = c_term;
        comp
    }

    /// Builds an [`AaComposition`] directly from a 5-bit packed residue slice (`0` heap allocations).
    /// Returns `None` if `packed` is shorter than `packed_5bit_byte_len(len)` or contains an invalid 5-bit code.
    #[inline]
    #[must_use]
    pub fn from_packed_5bit(packed: &[u8], len: u16) -> Option<Self> {
        Self::from_packed_5bit_with_max_cys(packed, len, u16::MAX)
    }

    /// Builds an [`AaComposition`] directly from a 5-bit packed residue slice while enforcing an
    /// early-abort upper bound `cys_count <= max_cys`.
    ///
    /// Uses a branchless 32-bin `[u16; 32]` stack histogram (deferring invalid-code `26..=31` and
    /// non-canonical `20..=25` reduction to the end of the sequence) and SWAR 8-lane `Residue::C`
    /// word rejection when `max_cys == 0`.
    #[inline]
    #[must_use]
    pub fn from_packed_5bit_with_max_cys(packed: &[u8], len: u16, max_cys: u16) -> Option<Self> {
        let len_usize = usize::from(len);
        let needed = packed_5bit_byte_len(len_usize);
        if packed.len() < needed {
            return None;
        }
        let mut bins = [0u16; 32];
        let full_groups = len_usize / 8;
        let rem = len_usize % 8;
        let cys_code = Residue::C.as_u8();
        let cys_idx = Residue::C.as_usize();

        if max_cys == u16::MAX {
            for group in 0..full_groups {
                let off = group * 5;
                let b = &packed[off..off + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                accum_packed_w40_bins(&mut bins, w);
            }
        } else {
            for group in 0..full_groups {
                let off = group * 5;
                let b = &packed[off..off + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if max_cys == 0 && packed_8x_5bit_has_lane_eq(w, cys_code) {
                    return None;
                }
                accum_packed_w40_bins(&mut bins, w);
                if bins[cys_idx] > max_cys {
                    return None;
                }
            }
        }

        if rem > 0 {
            let w = unpack_tail_w40(&packed[full_groups * 5..needed], 0);
            for i in 0..rem {
                let code = ((w >> (i * 5)) & 0x1F) as usize;
                bins[code] += 1;
            }
        }

        if (bins[26] | bins[27] | bins[28] | bins[29] | bins[30] | bins[31]) != 0
            || bins[cys_idx] > max_cys
        {
            return None;
        }

        let (n_term, c_term) = if len_usize == 0 {
            (None, None)
        } else {
            (
                unpack_5bit_residue_at(packed, 0),
                unpack_5bit_residue_at(packed, len_usize - 1),
            )
        };

        Some(Self::from_bins(&bins, n_term, c_term))
    }

    /// Increments counts from a validated 32-bin 5-bit code histogram (`bins[26..32] == 0`),
    /// saturating at `u16::MAX`.
    #[inline]
    pub(crate) fn add_code_histogram_u32(&mut self, bins: &[u32; 32]) {
        for (slot, &add) in self.counts.iter_mut().zip(bins[..20].iter()) {
            let clamped = u16::try_from(add).unwrap_or(u16::MAX);
            *slot = slot.saturating_add(clamped);
        }
        let clamped_sec = u16::try_from(bins[Residue::U.as_usize()]).unwrap_or(u16::MAX);
        self.sec_count = self.sec_count.saturating_add(clamped_sec);
        let clamped_pyl = u16::try_from(bins[Residue::O.as_usize()]).unwrap_or(u16::MAX);
        self.pyl_count = self.pyl_count.saturating_add(clamped_pyl);
        let non_canon_add = bins[20] + bins[21] + bins[22] + bins[25];
        let clamped_nc = u16::try_from(non_canon_add).unwrap_or(u16::MAX);
        self.non_canonical = self.non_canonical.saturating_add(clamped_nc);
    }

    /// Increments the count for `r`.
    #[inline]
    pub fn add_residue(&mut self, r: Residue) {
        let idx = r.as_usize();
        if idx < 20 {
            self.counts[idx] = self.counts[idx].saturating_add(1);
        } else if r == Residue::U {
            self.sec_count = self.sec_count.saturating_add(1);
        } else if r == Residue::O {
            self.pyl_count = self.pyl_count.saturating_add(1);
        } else {
            self.non_canonical = self.non_canonical.saturating_add(1);
        }
    }

    /// Decrements the count for `r`.
    #[inline]
    pub fn remove_residue(&mut self, r: Residue) {
        let idx = r.as_usize();
        if idx < 20 {
            self.counts[idx] = self.counts[idx].saturating_sub(1);
        } else if r == Residue::U {
            self.sec_count = self.sec_count.saturating_sub(1);
        } else if r == Residue::O {
            self.pyl_count = self.pyl_count.saturating_sub(1);
        } else {
            self.non_canonical = self.non_canonical.saturating_sub(1);
        }
    }

    /// Applies a single substitution `old_aa -> new_aa` in place.
    #[inline]
    pub fn apply_substitution(&mut self, old_aa: Residue, new_aa: Residue) {
        self.remove_residue(old_aa);
        self.add_residue(new_aa);
    }

    /// Decrements all residues in `deleted_slice` (`OP_DEL` or leading/trailing unaligned spans).
    #[inline]
    pub fn remove_slice(&mut self, deleted_slice: &[Residue]) {
        for &r in deleted_slice {
            self.remove_residue(r);
        }
    }

    /// Returns the raw 20-element canonical count array (`A..=Y`).
    #[inline]
    #[must_use]
    pub const fn canonical_counts(&self) -> &[u16; 20] {
        &self.counts
    }

    /// Returns the total number of canonical residues (`A..=Y`).
    #[inline]
    #[must_use]
    pub fn canonical_len(&self) -> u32 {
        self.counts.iter().map(|&c| u32::from(c)).sum()
    }

    /// Returns the Selenocysteine (`U`) residue count.
    #[inline]
    #[must_use]
    pub const fn sec_count(&self) -> u16 {
        self.sec_count
    }

    /// Returns the Pyrrolysine (`O`) residue count.
    #[inline]
    #[must_use]
    pub const fn pyl_count(&self) -> u16 {
        self.pyl_count
    }

    /// Returns the total sequence length (`canonical + sec_count + pyl_count + non_canonical`).
    #[inline]
    #[must_use]
    pub fn total_len(&self) -> u32 {
        self.canonical_len()
            + u32::from(self.sec_count)
            + u32::from(self.pyl_count)
            + u32::from(self.non_canonical)
    }

    /// Computes the exact order-free permutation-expectation mean-field Guruprasad, Reddy &
    /// Pandit (1990) dipeptide instability index over the $L - 1$ adjacent slots of a uniform
    /// random permutation:
    /// `(10 / L) * [sum_{a != b} (c_a * c_b / L) * DIWV[a][b] + sum_a (c_a * (c_a - 1) / L) * DIWV[a][a]]`
    /// (`0.0` when `L < 2`), matching sequential [`instability_index_residues`] identically on homopolymers.
    ///
    /// For the exact sequential Guruprasad (1990) dipeptide sum `(10 / L) * sum_{i=0..L-2} DIWV[s_i][s_{i+1}]`
    /// when the ordered sequence is available, use [`instability_index_residues`] or [`instability_index_packed_5bit`].
    #[inline]
    #[must_use]
    pub fn instability_index(&self) -> f32 {
        let len = self.canonical_len();
        if len < 2 {
            return 0.0;
        }
        let len_f = len as f32;
        let mut weighted_sum = 0.0f32;
        for (a, &cnt_a) in self.counts.iter().enumerate() {
            if cnt_a == 0 {
                continue;
            }
            let fa = f32::from(cnt_a);
            let row = &GURUPRASAD_DIWV_1990[a];
            let mut inner = 0.0f32;
            for (b, &cnt_b) in self.counts.iter().enumerate() {
                let eff_b = if b == a { cnt_b - 1 } else { cnt_b };
                if eff_b != 0 {
                    inner += f32::from(eff_b) * row[b];
                }
            }
            weighted_sum += fa * (inner / len_f);
        }
        (10.0 / len_f) * weighted_sum
    }

    /// Computes 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`] given only
    /// composition counts and `max_hydro_19` (`INV-BIOPHYS-DTO-COMPLETE`).
    ///
    /// Because Hessa et al. (2007) $\Delta G_{\text{app}}$ transmembrane helix counts require
    /// ordered residue coordinates (not just `max_hydro_19`), `tm_helices` defaults to `0`; use
    /// [`BiophysicsSummaryDto::from_polypeptide`] or [`Self::to_summary_dto_with_topology`] when
    /// ordered construct topology is available.
    #[must_use]
    pub fn to_summary_dto_with_max_hydro_19(&self, max_hydro_19: f32) -> BiophysicsSummaryDto {
        self.to_summary_dto_with_hydro(max_hydro_19, 0)
    }

    /// Computes all 18 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`] given the
    /// sequence-order-dependent `max_hydro_19` peak and exact `tm_helices` count (`INV-BIOPHYS-DTO-COMPLETE`).
    #[must_use]
    pub fn to_summary_dto_with_hydro(
        &self,
        max_hydro_19: f32,
        tm_helices: u8,
    ) -> BiophysicsSummaryDto {
        self.to_summary_dto_with_topology(
            max_hydro_19,
            ConstructTopologyMetrics {
                tm_helices,
                ..ConstructTopologyMetrics::default()
            },
        )
    }

    /// Computes all 18 1D biophysical and construct topology metrics as a serializable [`BiophysicsSummaryDto`]
    /// given `max_hydro_19` and [`ConstructTopologyMetrics`] (`INV-BIOPHYS-DTO-COMPLETE`).
    #[must_use]
    pub fn to_summary_dto_with_topology(
        &self,
        max_hydro_19: f32,
        topo: ConstructTopologyMetrics,
    ) -> BiophysicsSummaryDto {
        let gravy_rounded = (self.gravy() * 1000.0).round() / 1000.0;
        BiophysicsSummaryDto {
            pi: (self.isoelectric_point() * 100.0).round() / 100.0,
            net_charge_ph74: (self.net_charge_ph74() * 100.0).round() / 100.0,
            gravy: gravy_rounded,
            cys_count: self.cys_count(),
            cys_pct: (self.cys_pct() * 100.0).round() / 100.0,
            aromatic_pct: (self.aromatic_pct() * 100.0).round() / 100.0,
            trp_tyr_count: self.trp_tyr_count(),
            seq_entropy: (self.shannon_entropy_bits() * 1000.0).round() / 1000.0,
            mw_da: (self.molecular_weight_da() * 100.0).round() / 100.0,
            aliphatic_index: (self.aliphatic_index() * 100.0).round() / 100.0,
            pro_count: self.pro_count(),
            pro_pct: (self.pro_pct() * 100.0).round() / 100.0,
            a280_01pct: (self.uv280_extinction() * 1000.0).round() / 1000.0,
            fcr: (self.fraction_charged_residues() * 1000.0).round() / 1000.0,
            max_hydro_19: (max_hydro_19 * 1000.0).round() / 1000.0,
            tm_helices: topo.tm_helices,
            has_signal_peptide: topo.has_signal_peptide,
            signal_peptide_provenance: Some(super::topology::SignalPeptideProvenance::Predicted),
            coiled_coils: topo.coiled_coils,
            longest_idr: topo.longest_idr,
        }
    }

    /// Computes net electrostatic charge at an arbitrary `ph`.
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph(&self, ph: f32) -> f32 {
        if self.total_len() == 0 {
            return 0.0;
        }
        self.net_charge_at_ph_including_termini(ph)
    }

    #[inline]
    fn titratable_counts_f32(&self) -> [f32; 8] {
        [
            f32::from(self.counts[Residue::K.as_usize()]),
            f32::from(self.counts[Residue::R.as_usize()]),
            f32::from(self.counts[Residue::H.as_usize()]),
            f32::from(self.counts[Residue::D.as_usize()]),
            f32::from(self.counts[Residue::E.as_usize()]),
            f32::from(self.sec_count),
            f32::from(self.counts[Residue::C.as_usize()]),
            f32::from(self.counts[Residue::Y.as_usize()]),
        ]
    }

    /// Computes backbone free-terminus (`ExPASy` Bjellqvist 1993/1994 residue-specific `N-term` / `C-term`)
    /// plus side-chain Bjellqvist / Huber-Criddle (`U`, `pKa = 5.20`) Henderson-Hasselbalch net charge at `ph`.
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph_including_termini(&self, ph: f32) -> f32 {
        let [n_k, n_r, n_h, n_d, n_e, n_u, n_c, n_y] = self.titratable_counts_f32();
        let pka_n = pka_n_term(self.n_term);
        let pka_c = pka_c_term(self.c_term);

        let pos = (1.0 / (1.0 + 10.0_f32.powf(ph - pka_n)))
            + n_k / (1.0 + 10.0_f32.powf(ph - PKA_LYS))
            + n_r / (1.0 + 10.0_f32.powf(ph - PKA_ARG))
            + n_h / (1.0 + 10.0_f32.powf(ph - PKA_HIS));
        let neg = (1.0 / (1.0 + 10.0_f32.powf(pka_c - ph)))
            + n_d / (1.0 + 10.0_f32.powf(PKA_ASP - ph))
            + n_e / (1.0 + 10.0_f32.powf(PKA_GLU - ph))
            + n_u / (1.0 + 10.0_f32.powf(PKA_SEC - ph))
            + n_c / (1.0 + 10.0_f32.powf(PKA_CYS - ph))
            + n_y / (1.0 + 10.0_f32.powf(PKA_TYR - ph));
        pos - neg
    }

    /// Computes exact IEEE-754 `f64` Bjellqvist (1993, 1994) + Huber-Criddle (`U`, `pKa = 5.20`)
    /// Henderson-Hasselbalch net electrostatic charge at `ph`, always including residue-specific
    /// free N-terminus and C-terminus `pKa`.
    ///
    /// Uses the exact identities `10^(pH - pKa) = 10^pH * 10^(-pKa)` and
    /// `10^(pKa - pH) = 10^pKa * 10^(-pH)` to replace 10 transcendental `powf` evaluations
    /// with 1 `powf` + 1 reciprocal.
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph_f64_including_termini(&self, ph: f64) -> f64 {
        let ten_ph = 10.0_f64.powf(ph);
        self.net_charge_from_ten_ph_f64_including_termini(ten_ph, 1.0 / ten_ph)
    }

    /// Evaluates [`Self::net_charge_at_ph_f64_including_termini`] from precomputed
    /// `(ten_ph, inv_ten_ph) = (10^pH, 10^-pH)` with zero transcendental calls.
    #[inline]
    #[must_use]
    pub fn net_charge_from_ten_ph_f64_including_termini(
        &self,
        ten_ph: f64,
        inv_ten_ph: f64,
    ) -> f64 {
        const INV_TEN_N_TERM: [f64; N_TERM_PKA_COUNT] = [
            3.162_277_660_168_379e-8, // 0: Default 10^-7.50
            1.0e-7,                   // 1: Met     10^-7.00
            3.162_277_660_168_379e-8, // 2: Gly     10^-7.50
            2.570_395_782_768_865e-8, // 3: Ala     10^-7.59
            1.174_897_554_939_53e-7,  // 4: Ser     10^-6.93
            1.513_561_248_436_207e-7, // 5: Thr     10^-6.82
            4.365_158_322_401_665e-9, // 6: Pro     10^-8.36
            3.630_780_547_701_01e-8,  // 7: Val     10^-7.44
            1.995_262_314_968_879e-8, // 8: Glu     10^-7.70
        ];
        const INV_TEN_LYS: f64 = 1.0e-10; // 10^-10.00
        const INV_TEN_ARG: f64 = 1.0e-12; // 10^-12.00
        const INV_TEN_HIS: f64 = 1.047_128_548_050_899_6e-6; // 10^-5.98
        const TEN_C_TERM: [f64; C_TERM_PKA_COUNT] = [
            3.548_133_892_335_753e3, // 0: Default 10^3.55
            3.548_133_892_335_753e4, // 1: Asp     10^4.55
            5.623_413_251_903_491e4, // 2: Glu     10^4.75
        ];
        const TEN_ASP: f64 = 1.122_018_454_301_963_3e4; // 10^4.05
        const TEN_GLU: f64 = 2.818_382_931_264_455e4; // 10^4.45
        const TEN_SEC: f64 = 1.584_893_192_461_114e5; // 10^5.20
        const TEN_CYS: f64 = 1.0e9; // 10^9.00
        const TEN_TYR: f64 = 1.0e10; // 10^10.00

        let inv_ten_n = INV_TEN_N_TERM[n_term_pka_slot(self.n_term)];
        let ten_c = TEN_C_TERM[c_term_pka_slot(self.c_term)];

        let n_k = f64::from(self.counts[Residue::K.as_usize()]);
        let n_r = f64::from(self.counts[Residue::R.as_usize()]);
        let n_h = f64::from(self.counts[Residue::H.as_usize()]);
        let n_d = f64::from(self.counts[Residue::D.as_usize()]);
        let n_e = f64::from(self.counts[Residue::E.as_usize()]);
        let n_u = f64::from(self.sec_count);
        let n_c = f64::from(self.counts[Residue::C.as_usize()]);
        let n_y = f64::from(self.counts[Residue::Y.as_usize()]);

        let pos = (1.0 / (1.0 + ten_ph * inv_ten_n))
            + n_k / (1.0 + ten_ph * INV_TEN_LYS)
            + n_r / (1.0 + ten_ph * INV_TEN_ARG)
            + n_h / (1.0 + ten_ph * INV_TEN_HIS);
        let neg = (1.0 / (1.0 + inv_ten_ph * ten_c))
            + n_d / (1.0 + inv_ten_ph * TEN_ASP)
            + n_e / (1.0 + inv_ten_ph * TEN_GLU)
            + n_u / (1.0 + inv_ten_ph * TEN_SEC)
            + n_c / (1.0 + inv_ten_ph * TEN_CYS)
            + n_y / (1.0 + inv_ten_ph * TEN_TYR);
        pos - neg
    }

    /// Computes exact IEEE-754 `f64` Bjellqvist Henderson-Hasselbalch net electrostatic charge at `ph`
    /// (`0.0` when `self.total_len() == 0`), guaranteeing strict `f64` monotonicity across dense pH grids.
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph_f64(&self, ph: f64) -> f64 {
        if self.total_len() == 0 {
            return 0.0;
        }
        self.net_charge_at_ph_f64_including_termini(ph)
    }

    /// Evaluates the 17-knot exact `f64` Bjellqvist (1993, 1994) + Huber-Criddle (`U`)
    /// Henderson-Hasselbalch net charge across `pH 5.50..=9.50` (`step = 0.25 pH`, `k in 0..17`),
    /// always including residue-specific free N/C-termini via a precomputed knot-weight table
    /// (`0` runtime `powf` calls).
    #[must_use]
    pub fn compute_charge_curve_ph55_95_f64_including_termini(&self) -> [f64; 17] {
        struct KnotWeights {
            n_term: [f64; N_TERM_PKA_COUNT],
            c_term: [f64; C_TERM_PKA_COUNT],
            sidechain: [f64; 8],
        }
        static KNOT_WEIGHTS: std::sync::LazyLock<[KnotWeights; 17]> =
            std::sync::LazyLock::new(|| {
                core::array::from_fn(|k| {
                    let ph_k = 5.50_f64 + 0.25_f64 * (k as f64);
                    KnotWeights {
                        n_term: core::array::from_fn(|i| {
                            1.0 / (1.0 + 10.0_f64.powf(ph_k - PKA_N_TERM_F64_LUT[i]))
                        }),
                        c_term: core::array::from_fn(|j| {
                            1.0 / (1.0 + 10.0_f64.powf(PKA_C_TERM_F64_LUT[j] - ph_k))
                        }),
                        sidechain: [
                            1.0 / (1.0 + 10.0_f64.powf(ph_k - 10.00)),
                            1.0 / (1.0 + 10.0_f64.powf(ph_k - 12.00)),
                            1.0 / (1.0 + 10.0_f64.powf(ph_k - 5.98)),
                            1.0 / (1.0 + 10.0_f64.powf(4.05 - ph_k)),
                            1.0 / (1.0 + 10.0_f64.powf(4.45 - ph_k)),
                            1.0 / (1.0 + 10.0_f64.powf(9.00 - ph_k)),
                            1.0 / (1.0 + 10.0_f64.powf(10.00 - ph_k)),
                            1.0 / (1.0 + 10.0_f64.powf(5.20 - ph_k)),
                        ],
                    }
                })
            });

        let n_slot = n_term_pka_slot(self.n_term);
        let c_slot = c_term_pka_slot(self.c_term);
        let n_k = f64::from(self.counts[Residue::K.as_usize()]);
        let n_r = f64::from(self.counts[Residue::R.as_usize()]);
        let n_h = f64::from(self.counts[Residue::H.as_usize()]);
        let n_d = f64::from(self.counts[Residue::D.as_usize()]);
        let n_e = f64::from(self.counts[Residue::E.as_usize()]);
        let n_u = f64::from(self.sec_count);
        let n_c = f64::from(self.counts[Residue::C.as_usize()]);
        let n_y = f64::from(self.counts[Residue::Y.as_usize()]);
        let weights = &*KNOT_WEIGHTS;

        core::array::from_fn(|k| {
            let w = &weights[k];
            let s = &w.sidechain;
            let pos = w.n_term[n_slot] + n_k * s[0] + n_r * s[1] + n_h * s[2];
            let neg =
                w.c_term[c_slot] + n_d * s[3] + n_e * s[4] + n_c * s[5] + n_y * s[6] + n_u * s[7];
            pos - neg
        })
    }

    /// Evaluates the 17-knot unrounded `f64 -> f32` 1D Bjellqvist titration curve across
    /// `pH 5.50..=9.50` (`step = 0.25 pH`, `k in 0..17`, `[0.0; 17]` when `self.total_len() == 0`).
    #[must_use]
    pub fn compute_charge_curve_ph55_95(&self) -> [f32; 17] {
        if self.total_len() == 0 {
            return [0.0; 17];
        }
        let curve_f64 = self.compute_charge_curve_ph55_95_f64_including_termini();
        core::array::from_fn(|k| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Bounded net charge (|Z| <= 65,536) fits finite IEEE-754 f32 with 0.5 ULP rounding"
            )]
            {
                curve_f64[k] as f32
            }
        })
    }

    /// Returns `(adjusted, clamped_masked)` with `clamped_masked = masked_cys.min(cys_count)`
    /// removed from the titratable Cysteine count while preserving `total_len()` (via neutral
    /// `non_canonical` accounting) so disulfide-bonded and metal-coordinated cysteines do not
    /// artificially deprotonate at alkaline pH (`INV-PI-BINARY-CYS-MASK-1`).
    #[inline]
    #[must_use]
    pub const fn without_titratable_cys(mut self, masked_cys: u16) -> (Self, u16) {
        let cys_idx = Residue::C.as_usize();
        let avail = self.counts[cys_idx];
        let clamped = if masked_cys < avail {
            masked_cys
        } else {
            avail
        };
        self.counts[cys_idx] = avail - clamped;
        self.non_canonical = self.non_canonical.saturating_add(clamped);
        (self, clamped)
    }

    /// Computes net electrostatic charge at physiological $\text{pH } 7.4$ in $O(1)$ without transcendental `powf`.
    #[inline]
    #[must_use]
    pub fn net_charge_ph74(&self) -> f32 {
        self.net_charge_ph74_with_termini(true, true)
    }

    /// Computes net electrostatic charge at physiological $\text{pH } 7.4$ in $O(1)$ with explicit control
    /// over whether free N-terminal (`include_n_term`) and C-terminal (`include_c_term`) backbone charges are included.
    ///
    /// Used when evaluating internal sub-chain halves (e.g. N-to-C 1D charge dipole across a midpoint peptide bond)
    /// so internal cleavage/split boundaries do not receive spurious free-terminus charges.
    #[inline]
    #[must_use]
    pub fn net_charge_ph74_with_termini(&self, include_n_term: bool, include_c_term: bool) -> f32 {
        self.net_charge_ph74_with_total_and_termini(
            self.total_len(),
            include_n_term,
            include_c_term,
        )
    }

    #[inline]
    pub(in crate::biophysics) fn net_charge_ph74_with_total(&self, total_len: u32) -> f32 {
        self.net_charge_ph74_with_total_and_termini(total_len, true, true)
    }

    /// Computes net charge $Z(\text{pH } 7.4)$ given an explicit `total_len` and optional free termini.
    #[inline]
    #[must_use]
    pub fn net_charge_ph74_with_total_and_termini(
        &self,
        total_len: u32,
        include_n_term: bool,
        include_c_term: bool,
    ) -> f32 {
        if total_len == 0 {
            return 0.0;
        }
        let [n_k, n_r, n_h, n_d, n_e, n_u, n_c, n_y] = self.titratable_counts_f32();

        let n_term = if include_n_term {
            q74_n_term(self.n_term)
        } else {
            0.0
        };
        let c_term = if include_c_term {
            q74_c_term(self.c_term)
        } else {
            0.0
        };

        n_term
            + c_term
            + n_k * Q74_LYS
            + n_r * Q74_ARG
            + n_h * Q74_HIS
            + n_d * Q74_ASP
            + n_e * Q74_GLU
            + n_u * Q74_SEC
            + n_c * Q74_CYS
            + n_y * Q74_TYR
    }

    /// Computes theoretical isoelectric point (`pI`) via 12-iteration bisection on $[0.0, 14.0]$.
    #[inline]
    #[must_use]
    pub fn isoelectric_point(&self) -> f32 {
        if self.total_len() == 0 {
            return 7.0;
        }
        let mut lo = 0.0_f32;
        let mut hi = 14.0_f32;
        for _ in 0..12 {
            let mid = f32::midpoint(lo, hi);
            if self.net_charge_at_ph(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f32::midpoint(lo, hi)
    }

    /// Applies [`Self::without_titratable_cys`] for `masked_cys` non-titratable disulfide/metal
    /// cysteines and returns 2-decimal-place rounded `(isoelectric_point, net_charge_ph74)`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide net charge at pH 7.40 (|Z| <= u16::MAX) fits finite IEEE-754 f32 with exact 2dp display rounding"
    )]
    pub fn masked_ph74_pi_and_charge(self, masked_cys: u16) -> (f32, f32) {
        let (masked, _) = self.without_titratable_cys(masked_cys);
        let pi = (masked.isoelectric_point() * 100.0).round() / 100.0;
        let z74 = ((masked.net_charge_at_ph_f64(7.40) as f32) * 100.0).round() / 100.0;
        (pi, z74)
    }

    /// Returns `(sum_tenths, canonical_len)` where `sum_tenths = sum(counts[i] * KYTE_DOOLITTLE_TENTHS[i])`,
    /// computed in a single 20-element integer pass.
    #[inline]
    #[must_use]
    pub const fn gravy_tenths_sum(&self) -> (i32, u32) {
        let mut sum_tenths = 0i32;
        let mut canon = 0u32;
        let mut i = 0usize;
        while i < 20 {
            let cnt = self.counts[i];
            canon += cnt as u32;
            sum_tenths += (cnt as i32) * (KYTE_DOOLITTLE_TENTHS[i] as i32);
            i += 1;
        }
        (sum_tenths, canon)
    }

    /// Computes Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`), dividing by
    /// `total_len()` (treating non-canonical residues such as `U`/`O`/`X` as `0.0` hydropathy,
    /// matching `ExPASy` `ProtParam` and [`max_hydropathy_window_19`]).
    #[inline]
    #[must_use]
    pub fn gravy(&self) -> f32 {
        let (sum_tenths, canon) = self.gravy_tenths_sum();
        let tot = canon
            + u32::from(self.sec_count)
            + u32::from(self.pyl_count)
            + u32::from(self.non_canonical);
        if tot == 0 {
            return 0.0;
        }
        let num = sum_tenths as f32;
        let den = (tot * 10) as f32;
        num / den
    }

    /// Returns raw Cysteine (`C`) residue count.
    #[inline]
    #[must_use]
    pub const fn cys_count(&self) -> u16 {
        self.counts[Residue::C.as_usize()]
    }

    /// Returns Cysteine percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn cys_pct(&self) -> f32 {
        let tot = self.total_len();
        if tot == 0 {
            return 0.0;
        }
        let tot_f = tot as f32;
        (100.0 * f32::from(self.cys_count())) / tot_f
    }

    /// Returns aromatic residue (`F + W + Y`) percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn aromatic_pct(&self) -> f32 {
        self.aromatic_pct_with_total(self.total_len())
    }

    #[inline]
    pub(in crate::biophysics) fn aromatic_pct_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let arom = u32::from(self.counts[Residue::F.as_usize()])
            + u32::from(self.counts[Residue::W.as_usize()])
            + u32::from(self.counts[Residue::Y.as_usize()]);
        let arom_f = arom as f32;
        let tot_f = tot as f32;
        (100.0 * arom_f) / tot_f
    }

    /// Returns Tryptophan + Tyrosine (`W + Y`) residue count for $\text{UV}_{280}$ extinction.
    #[inline]
    #[must_use]
    pub const fn trp_tyr_count(&self) -> u16 {
        self.counts[Residue::W.as_usize()].saturating_add(self.counts[Residue::Y.as_usize()])
    }

    /// Computes 1D amino acid Shannon composition entropy in bits ($0.0..=4.321928$).
    ///
    /// Uses the algebraic identity `(N * log2(N) - sum(c_i * log2(c_i))) / N`
    /// backed by the L1-resident (`16 KiB`) [`C_LOG2_C_LUT`], eliminating all 20 transcendental
    /// `f32::log2` calls and per-residue branches when `canonical_len() < 4096`.
    #[inline]
    #[must_use]
    pub fn shannon_entropy_bits(&self) -> f32 {
        self.shannon_entropy_bits_with_canon(self.canonical_len())
    }

    #[inline]
    pub(in crate::biophysics) fn shannon_entropy_bits_with_canon(&self, canon: u32) -> f32 {
        if canon <= 1 {
            return 0.0;
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let canon_usize = canon as usize;
        let canon_f32 = canon as f32;

        if canon_usize < C_LOG2_C_LUT_LEN {
            let n_log2_n = lut[canon_usize];
            let mut sum_c_log2_c = 0.0_f32;
            for &cnt in &self.counts {
                sum_c_log2_c += lut[usize::from(cnt) & (C_LOG2_C_LUT_LEN - 1)];
            }
            return ((n_log2_n - sum_c_log2_c) / canon_f32).max(0.0);
        }

        let n_log2_n = canon_f32 * canon_f32.log2();
        let mut sum_c_log2_c = 0.0_f32;
        for &cnt in &self.counts {
            let idx = usize::from(cnt);
            if idx < C_LOG2_C_LUT_LEN {
                sum_c_log2_c += lut[idx];
            } else {
                let cf = f32::from(cnt);
                sum_c_log2_c += cf * cf.log2();
            }
        }
        ((n_log2_n - sum_c_log2_c) / canon_f32).max(0.0)
    }

    /// Returns exact directed integer residue-mass bounds `(floor_tenths_da, ceil_tenths_da)`
    /// excluding terminal $\text{H}_2\text{O}$ mass (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
    #[inline]
    #[must_use]
    pub fn residue_mass_tenths_bounds(&self) -> (u32, u32) {
        let non_canon_mass = u32::from(self.non_canonical).saturating_mul(1100);
        let mut floor_sum = non_canon_mass
            .saturating_add(u32::from(self.sec_count).saturating_mul(1500))
            .saturating_add(u32::from(self.pyl_count).saturating_mul(2372));
        let mut ceil_sum = non_canon_mass
            .saturating_add(u32::from(self.sec_count).saturating_mul(1501))
            .saturating_add(u32::from(self.pyl_count).saturating_mul(2374));
        for (i, &cnt) in self.counts.iter().enumerate() {
            if cnt != 0 {
                let c = u32::from(cnt);
                floor_sum = floor_sum.saturating_add(
                    c.saturating_mul(crate::biophysics::RESIDUE_MASS_TENTHS_FLOOR[i]),
                );
                ceil_sum = ceil_sum.saturating_add(
                    c.saturating_mul(crate::biophysics::RESIDUE_MASS_TENTHS_CEIL[i]),
                );
            }
        }
        (floor_sum, ceil_sum)
    }

    /// Computes exact IEEE-754 `f64` reduced average molecular weight in Daltons (`mw_da`) using
    /// the single IUPAC/ExPASy atomic-formula residue-mass SSOT (`INV-W7-6`), eliminating `f32`
    /// summation drift on large polypeptides (`BRCA2`).
    #[inline]
    #[must_use]
    pub fn molecular_weight_da_f64(&self) -> f64 {
        let tot = self.total_len();
        if tot == 0 {
            return 0.0;
        }
        let mut mass = crate::biophysics::exact_mass::TERMINAL_WATER_AVERAGE_MASS_F64
            + f64::from(self.sec_count)
                * crate::biophysics::exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64
            + f64::from(self.pyl_count)
                * crate::biophysics::exact_mass::PYRROLYSINE_AVERAGE_MASS_F64
            + f64::from(self.non_canonical) * f64::from(NON_CANONICAL_RESIDUE_MASS_DA);
        for (i, &cnt) in self.counts.iter().enumerate() {
            mass += f64::from(cnt)
                * crate::biophysics::exact_mass::CANONICAL_RESIDUE_AVERAGE_MASS_F64[i];
        }
        mass
    }

    /// Computes molecular weight in Daltons (`mw_da`) using standard IUPAC average isotopic
    /// residue masses (including exact Selenocysteine `150.0498 Da` and Pyrrolysine `237.30176 Da`)
    /// plus terminal water ($18.01528\text{ Da}$) when `total_len() > 0`.
    #[inline]
    #[must_use]
    pub fn molecular_weight_da(&self) -> f32 {
        self.molecular_weight_da_with_total(self.total_len())
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide average molecular weight <= MAX_SEQ_MW_DA fits finite f32"
    )]
    pub(in crate::biophysics) fn molecular_weight_da_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        self.molecular_weight_da_f64() as f32
    }

    /// Computes Ikai (1980) Aliphatic Index (`aliphatic_index`, thermostability proxy in $[0.0, 390.0]$):
    /// $\text{AI} = \frac{100}{L_{\text{total}}}\left(n_{\text{Ala}} + 2.9\,n_{\text{Val}} + 3.9\,(n_{\text{Ile}} + n_{\text{Leu}})\right)$,
    /// matching `ExPASy` `ProtParam` on sequences containing `U`/`O`/non-canonical residues.
    #[inline]
    #[must_use]
    pub fn aliphatic_index(&self) -> f32 {
        self.aliphatic_index_with_total(self.total_len())
    }

    #[inline]
    pub(in crate::biophysics) fn aliphatic_index_with_total(&self, total_len: u32) -> f32 {
        if total_len == 0 {
            return 0.0;
        }
        let weighted = f32::from(self.counts[Residue::A.as_usize()])
            + 2.9 * f32::from(self.counts[Residue::V.as_usize()])
            + 3.9
                * (f32::from(self.counts[Residue::I.as_usize()])
                    + f32::from(self.counts[Residue::L.as_usize()]));
        let total_f = total_len as f32;
        (100.0 * weighted) / total_f
    }

    /// Returns raw Proline (`P`) residue count.
    #[inline]
    #[must_use]
    pub const fn pro_count(&self) -> u16 {
        self.counts[Residue::P.as_usize()]
    }

    /// Returns Proline percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn pro_pct(&self) -> f32 {
        let tot = self.total_len();
        if tot == 0 {
            return 0.0;
        }
        let tot_f = tot as f32;
        (100.0 * f32::from(self.pro_count())) / tot_f
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280}$ ($\text{M}^{-1}\,\text{cm}^{-1}$) under an explicit
    /// [`ExtinctionRedoxConvention`] (`OxidizedDisulfides` vs. `ReducedThiols`).
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280(&self, redox: ExtinctionRedoxConvention) -> u32 {
        match redox {
            ExtinctionRedoxConvention::OxidizedDisulfides => self.extinction_coeff_280_oxidized(),
            ExtinctionRedoxConvention::ReducedThiols => self.extinction_coeff_280_reduced(),
        }
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` specific $\text{UV}_{280}$ extinction
    /// coefficient $A_{280}^{0.1\%} = \varepsilon_{280} / \text{MW}$ ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$)
    /// under an explicit [`ExtinctionRedoxConvention`].
    #[inline]
    #[must_use]
    pub fn abs_280_1g_per_l(&self, redox: ExtinctionRedoxConvention) -> f32 {
        match redox {
            ExtinctionRedoxConvention::OxidizedDisulfides => self.uv280_extinction(),
            ExtinctionRedoxConvention::ReducedThiols => self.abs_280_1g_per_l_reduced(),
        }
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280,\text{oxidized}} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,\lfloor n_{\text{Cys}} / 2 \rfloor$
    /// ($\text{M}^{-1}\,\text{cm}^{-1}$) assuming all Cysteine pairs form cystine disulfide bonds
    /// ([`ExtinctionRedoxConvention::OxidizedDisulfides`]).
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280_oxidized(&self) -> u32 {
        let n_w = self.counts[Residue::W.as_usize()] as u32;
        let n_y = self.counts[Residue::Y.as_usize()] as u32;
        let n_c_pairs = (self.counts[Residue::C.as_usize()] as u32) / 2;
        n_w * EPS280_TRP + n_y * EPS280_TYR + n_c_pairs * EPS280_CYSTINE
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,n_{\text{SS}}$
    /// ($\text{M}^{-1}\,\text{cm}^{-1}$) using an explicit verified disulfide-bond count
    /// `disulfide_pairs` clamped to $\lfloor n_{\text{Cys}} / 2 \rfloor$ (`INV-TRUST-REDOX-1`).
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280_with_disulfides(&self, disulfide_pairs: u16) -> u32 {
        let n_w = self.counts[Residue::W.as_usize()] as u32;
        let n_y = self.counts[Residue::Y.as_usize()] as u32;
        let max_pairs = (self.counts[Residue::C.as_usize()] as u32) / 2;
        let ss = if (disulfide_pairs as u32) < max_pairs {
            disulfide_pairs as u32
        } else {
            max_pairs
        };
        n_w * EPS280_TRP + n_y * EPS280_TYR + ss * EPS280_CYSTINE
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280,\text{reduced}} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}}$
    /// ($\text{M}^{-1}\,\text{cm}^{-1}$) assuming all Cysteines are reduced (`-SH`, zero disulfide bonds,
    /// [`ExtinctionRedoxConvention::ReducedThiols`]).
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280_reduced(&self) -> u32 {
        let n_w = self.counts[Residue::W.as_usize()] as u32;
        let n_y = self.counts[Residue::Y.as_usize()] as u32;
        n_w * EPS280_TRP + n_y * EPS280_TYR
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` specific $\text{UV}_{280}$ extinction coefficient
    /// $A_{280,\text{reduced}}^{0.1\%} = \varepsilon_{280,\text{reduced}} / \text{MW}$
    /// ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$) assuming all Cysteines are reduced (`-SH`,
    /// [`ExtinctionRedoxConvention::ReducedThiols`]). For the oxidized-cystine primary convention used
    /// by [`BiophysicsSummaryDto::a280_01pct`] and `.pvault` Section 6, see [`Self::uv280_extinction`].
    #[inline]
    #[must_use]
    pub fn abs_280_1g_per_l_reduced(&self) -> f32 {
        let eps = self.extinction_coeff_280_reduced();
        if eps == 0 {
            return 0.0;
        }
        let mw = self.molecular_weight_da();
        if mw <= 0.0 {
            return 0.0;
        }
        let eps_f = eps as f32;
        eps_f / mw
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` oxidized-cystine specific $\text{UV}_{280}$
    /// extinction coefficient $A_{280,\text{oxidized}}^{0.1\%} = \varepsilon_{280,\text{oxidized}} / \text{MW}$
    /// ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$, [`ExtinctionRedoxConvention::OxidizedDisulfides`]),
    /// where $\varepsilon_{280,\text{oxidized}} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,\lfloor n_{\text{Cys}} / 2 \rfloor$.
    ///
    /// Matches [`BiophysicsSummaryDto::a280_01pct`] and `.pvault` Section 6 `RawSeqBiophys`; for reduced
    /// free-thiol (`-SH`) cytosolic extinction, use [`Self::abs_280_1g_per_l_reduced`] or
    /// [`Self::abs_280_1g_per_l`]`(`[`ExtinctionRedoxConvention::ReducedThiols`]`)`.
    #[inline]
    #[must_use]
    pub fn uv280_extinction(&self) -> f32 {
        self.uv280_extinction_with_total(self.total_len())
    }

    #[inline]
    pub(in crate::biophysics) fn uv280_extinction_with_total(&self, tot: u32) -> f32 {
        let n_w = u32::from(self.counts[Residue::W.as_usize()]);
        let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
        let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
        if n_w == 0 && n_y == 0 && n_c_pairs == 0 {
            return 0.0;
        }
        let mw = self.molecular_weight_da_with_total(tot);
        if mw <= 0.0 {
            return 0.0;
        }
        let eps = (EPS280_TRP as f32) * (n_w as f32)
            + (EPS280_TYR as f32) * (n_y as f32)
            + (EPS280_CYSTINE as f32) * (n_c_pairs as f32);
        eps / mw
    }

    /// Fuses the four 20-element `counts` reductions (`GRAVY`, `shannon_entropy_bits`, `uv280_extinction`,
    /// and exact `molecular_weight_da`) into a single pass over `self.counts[0..20]` when `canon_len < 4096`.
    #[inline]
    pub(in crate::biophysics) fn gravy_entropy_a280_and_mw_with_totals(
        &self,
        canon_len: u32,
        total_len: u32,
    ) -> FusedCompositionMetrics {
        let canon_usize = canon_len as usize;
        if canon_usize == 0 || canon_usize >= C_LOG2_C_LUT_LEN {
            let mw_da = self.molecular_weight_da_with_total(total_len);
            let n_w = u32::from(self.counts[Residue::W.as_usize()]);
            let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
            let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
            let a280_01pct =
                if (n_w == 0 && n_y == 0 && n_c_pairs == 0) || total_len == 0 || mw_da <= 0.0 {
                    0.0
                } else {
                    let eps = (EPS280_TRP as f32) * (n_w as f32)
                        + (EPS280_TYR as f32) * (n_y as f32)
                        + (EPS280_CYSTINE as f32) * (n_c_pairs as f32);
                    eps / mw_da
                };
            return FusedCompositionMetrics {
                gravy: self.gravy(),
                entropy_bits: self.shannon_entropy_bits_with_canon(canon_len),
                a280_01pct,
                mw_da,
            };
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let mut sum_tenths = 0i32;
        let mut sum_c_log2_c = 0.0_f32;
        let mut mass = TERMINAL_WATER_MASS_DA
            + f32::from(self.sec_count) * SELENOCYSTEINE_RESIDUE_MASS_DA
            + f32::from(self.pyl_count) * PYRROLYSINE_RESIDUE_MASS_DA
            + f32::from(self.non_canonical) * NON_CANONICAL_RESIDUE_MASS_DA;
        for i in 0..20 {
            let cnt = self.counts[i];
            sum_tenths += i32::from(cnt) * i32::from(KYTE_DOOLITTLE_TENTHS[i]);
            sum_c_log2_c += lut[usize::from(cnt) & (C_LOG2_C_LUT_LEN - 1)];
            mass += f32::from(cnt) * RESIDUE_AVERAGE_MASS_DA[i];
        }
        let canon_f32 = canon_len as f32;
        let gravy = if total_len == 0 {
            0.0
        } else {
            (sum_tenths as f32) / ((total_len as f32) * 10.0)
        };
        let entropy_bits = if canon_len <= 1 {
            0.0
        } else {
            ((lut[canon_usize] - sum_c_log2_c) / canon_f32).max(0.0)
        };
        let n_w = u32::from(self.counts[Residue::W.as_usize()]);
        let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
        let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
        let a280_01pct =
            if (n_w == 0 && n_y == 0 && n_c_pairs == 0) || total_len == 0 || mass <= 0.0 {
                0.0
            } else {
                let eps = (EPS280_TRP as f32) * (n_w as f32)
                    + (EPS280_TYR as f32) * (n_y as f32)
                    + (EPS280_CYSTINE as f32) * (n_c_pairs as f32);
                eps / mass
            };
        FusedCompositionMetrics {
            gravy,
            entropy_bits,
            a280_01pct,
            mw_da: mass,
        }
    }

    /// Computes Das-Pappu fraction of charged residues (`FCR`, $(n_{\text{Asp}} + n_{\text{Glu}} + n_{\text{Lys}} + n_{\text{Arg}}) / L_{\text{total}} \in [0.0, 1.0]$).
    #[inline]
    #[must_use]
    pub fn fraction_charged_residues(&self) -> f32 {
        self.fraction_charged_with_total(self.total_len())
    }

    #[inline]
    pub(in crate::biophysics) fn fraction_charged_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let charged = u32::from(self.counts[Residue::D.as_usize()])
            + u32::from(self.counts[Residue::E.as_usize()])
            + u32::from(self.counts[Residue::K.as_usize()])
            + u32::from(self.counts[Residue::R.as_usize()]);
        let charged_f = charged as f32;
        let tot_f = tot as f32;
        charged_f / tot_f
    }
}

/// Computes the Kyte & Doolittle (1982) peak 19-residue sliding-window average hydropathy
/// ($W = \min(19, L)$) in a single branchless $O(L)$ pass (`0` heap allocations), scoring
/// non-canonical residues (`X`, `B`, `Z`, `J`, `U`, `O`) as `0.0` in place to match
/// [`hydropathy_window_19_at`] and [`compute_hydropathy_window_19_profile`] bit-for-bit
/// (`INV-KD19-INPLACE-PARITY-6`).
#[inline]
#[must_use]
pub fn max_hydropathy_window_19(residues: &[Residue]) -> f32 {
    let n = residues.len();
    if n == 0 {
        return 0.0;
    }
    if n < KYTE_DOOLITTLE_TM_WINDOW {
        let mut window_sum = 0i32;
        for &r in residues {
            window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
        }
        return (window_sum as f32) / window_tenths_denom(n);
    }
    let (head, tail) = residues.split_at(KYTE_DOOLITTLE_TM_WINDOW);
    let mut window_sum = 0i32;
    for &r in head {
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    let mut max_sum_19 = window_sum;
    for (&r_in, &r_out) in tail.iter().zip(residues) {
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[r_in.as_usize() & 0x1F])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[r_out.as_usize() & 0x1F]);
        if window_sum > max_sum_19 {
            max_sum_19 = window_sum;
        }
    }
    (max_sum_19 as f32) / KD19_WINDOW_TENTHS_DENOM
}

/// Computes the Guruprasad, Reddy & Pandit (1990) dipeptide instability index
/// `(10 / L) * sum_{i=0..L-2} DIWV[residues[i]][residues[i + 1]]`
/// across an unpacked `residues` slice (`0.0` when `residues.len() < 2`).
#[inline]
#[must_use]
pub fn instability_index_residues(residues: &[Residue]) -> f32 {
    let n = residues.len();
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for pair in residues.windows(2) {
        let a = pair[0].as_usize();
        let b = pair[1].as_usize();
        if a < 20 && b < 20 {
            sum += GURUPRASAD_DIWV_1990[a][b];
        }
    }
    let n_f = n as f32;
    (10.0 / n_f) * sum
}

/// Computes the Guruprasad, Reddy & Pandit (1990) dipeptide instability index
/// `(10 / L) * sum_{i=0..L-2} DIWV[s_i][s_{i + 1}]`
/// directly from a 5-bit packed sequence of length `seq_len` with zero heap allocations.
#[inline]
#[must_use]
pub fn instability_index_packed_5bit(packed_seq: &[u8], seq_len: usize) -> f32 {
    if seq_len < 2 || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0.0;
    }
    let mut sum = 0.0f32;
    let mut prev_code: Option<usize> = None;

    visit_packed_5bit_codes(packed_seq, seq_len, |_, code| {
        let cur = usize::from(code);
        if let Some(prev) = prev_code
            && prev < 20
            && cur < 20
        {
            sum += GURUPRASAD_DIWV_1990[prev][cur];
        }
        prev_code = Some(cur);
    });

    let len_f = seq_len as f32;
    (10.0 / len_f) * sum
}

#[inline]
fn window_tenths_denom(win_len: usize) -> f32 {
    if win_len >= KYTE_DOOLITTLE_TM_WINDOW {
        KD19_WINDOW_TENTHS_DENOM
    } else {
        f32::from(u16::try_from(win_len.max(1) * 10).unwrap_or(190))
    }
}

#[inline]
fn kd19_window_mean(sum_tenths: i32, denom: f32) -> f32 {
    (sum_tenths as f32) / denom
}

/// Evaluates the clamped 19-residue sliding-window Kyte-Doolittle hydropathy centered at
/// `idx` in `O(1)` (`<= 19` iterations, `0` heap allocations).
///
/// Divides by `(win_len * 10) as f32` where `win_len = residues.len().min(KYTE_DOOLITTLE_TM_WINDOW)`
/// (`190.0` for sequences of length `>= 19`) so short peptides `< 19 aa` are averaged over their
/// actual length while ambiguous (`X`) residues contribute `0.0` to full 19-AA windows.
#[inline]
#[must_use]
pub fn hydropathy_window_19_at(residues: &[Residue], idx: usize) -> f32 {
    let n = residues.len();
    if n == 0 {
        return 0.0;
    }
    let clamped_idx = idx.min(n - 1);
    let win_len = n.min(KYTE_DOOLITTLE_TM_WINDOW);
    let start = clamped_idx.saturating_sub(9).min(n - win_len);
    let end = start + win_len;
    let mut sum_tenths = 0i32;
    for &r in &residues[start..end] {
        sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    kd19_window_mean(sum_tenths, window_tenths_denom(win_len))
}

/// Computes the per-residue clamped 19-residue sliding-window Kyte-Doolittle hydropathy profile
/// across `residues` in a single $O(L)$ sliding-window pass (`1` output allocation).
#[must_use]
pub fn compute_hydropathy_window_19_profile(residues: &[Residue]) -> Vec<f32> {
    let n = residues.len();
    if n == 0 {
        return Vec::new();
    }
    let win_len = n.min(KYTE_DOOLITTLE_TM_WINDOW);
    let denom = window_tenths_denom(win_len);
    let mut sum_tenths = 0i32;
    for &r in &residues[..win_len] {
        sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    let mut out = Vec::with_capacity(n);
    let mut prev_start = 0usize;
    for i in 0..n {
        let start = i.saturating_sub(9).min(n - win_len);
        while prev_start < start {
            let out_idx = residues[prev_start].as_usize() & 0x1F;
            let in_idx = residues[prev_start + win_len].as_usize() & 0x1F;
            sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
                - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
            prev_start += 1;
        }
        out.push(kd19_window_mean(sum_tenths, denom));
    }
    out
}

/// Computes conservative sequence/centroid length bounds `(min_len, max_len)` implied by a
/// molecular weight interval `[min_da, max_da]` in Daltons (`INV-OPT-DOMAIN-BOUNDS`).
///
/// Uses the extremum residue masses ($m_{\text{Gly}} = 57.0\text{ Da}$,
/// $m_{\text{Pyl}} = 237.5\text{ Da}$) plus terminal water ($18.01528\text{ Da}$),
/// scale-safe quantization slack $\epsilon(W) = \max(10.0\text{ Da}, 10^{-4}\cdot |W|)$,
/// and a $\pm 1$ residue integer rounding margin (`INV-PYL-MW-SOUNDNESS-7`).
///
/// Returns `(min_len, max_len)` with `min_len > max_len` (e.g., `(1, 0)`) when the interval
/// is provably unsatisfiable for any protein sequence in `0..=u16::MAX`.
#[must_use]
pub fn inferred_len_bounds_for_mw(min_da: f32, max_da: f32) -> (u16, u16) {
    const MIN_RES_MASS: f32 = 57.0; // Glycine quantized floor
    const MAX_RES_MASS: f32 = 237.5; // Pyrrolysine (237.298 Da) ceiling
    if min_da.is_nan() || max_da.is_nan() || min_da > max_da {
        return (1, 0);
    }
    let eps_max = (1e-4 * max_da.abs()).max(10.0);
    if max_da + eps_max < 0.0 {
        return (1, 0);
    }
    let max_len = if !max_da.is_finite() || max_da >= f32::from(u16::MAX) * MAX_RES_MASS {
        u16::MAX
    } else if max_da + eps_max < TERMINAL_WATER_MASS_DA + MIN_RES_MASS {
        0
    } else {
        let raw_max = ((max_da - TERMINAL_WATER_MASS_DA + eps_max) / MIN_RES_MASS).ceil() + 1.0;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped in [0.0, u16::MAX]"
        )]
        {
            raw_max.clamp(0.0, f32::from(u16::MAX)) as u16
        }
    };

    let eps_min = (1e-4 * min_da.abs()).max(10.0);
    let min_len = if !min_da.is_finite() || min_da - eps_min <= 0.0 {
        0
    } else {
        let net = (min_da - TERMINAL_WATER_MASS_DA - eps_min).max(0.0);
        let raw_min = (net / MAX_RES_MASS).floor() - 1.0;
        if raw_min > f32::from(u16::MAX) {
            return (1, 0);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "verified in [1.0, u16::MAX]"
        )]
        {
            raw_min.max(1.0) as u16
        }
    };
    (min_len, max_len)
}

/// Wootton & Federhen (1993) Shannon sequence entropy threshold (bits) below which a protein
/// query or `.p3d` template is rejected as a zero-complexity homopolymer / cryo-EM poly-`ALA`
/// backbone-only trace (`INV-W4C-POLYALA-ENTROPY-4`).
pub const LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS: f64 = 0.5;

/// Computes exact Wootton & Federhen (1993) Shannon sequence entropy (in bits, `f64`) from a
/// stack-allocated 26-symbol [`Residue`] count histogram (`INV-W4C-POLYALA-ENTROPY-4`).
///
/// Derives exact `total = sum(counts)` in `u64` directly from the histogram so normalization
/// (`sum(p) == 1`) holds by construction and `total <= 26 * u32::MAX < 2^37 < 2^53` fits
/// losslessly in IEEE-754 `f64`. Returns `0.0` for all-zero histograms.
#[must_use]
pub fn shannon_entropy_from_counts(counts: &[u32; Residue::COUNT]) -> f64 {
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return 0.0;
    }
    let inv_n = 1.0_f64 / (total as f64);
    let mut entropy = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = f64::from(c) * inv_n;
            entropy -= p * p.log2();
        }
    }
    entropy.max(0.0)
}

/// Returns `true` iff a 26-symbol [`Residue`] count histogram is empty (`total == 0`) or has
/// Wootton & Federhen (1993) Shannon entropy `< 0.5` bits (`INV-W4C-POLYALA-ENTROPY-4`).
///
/// Exact Schur-concavity fast path: for any normalized distribution (`sum(counts) == N > 0`) with
/// maximum symbol probability `p_max <= 0.88`, binary entropy satisfies
/// `H(p) >= H2(p_max) >= H2(0.88) ~= 0.52936 > 0.5` bits unconditionally, avoiding all
/// `f64::log2` evaluations on normal proteins with `0 ULP` exact parity. Uses exact `u64`
/// arithmetic (`26 * u32::MAX * 100 < 2^44 < u64::MAX`), overflow-free on both 64-bit and `wasm32`.
#[inline]
#[must_use]
pub fn counts_are_low_complexity(counts: &[u32; Residue::COUNT]) -> bool {
    let mut total = 0u64;
    let mut max_count = 0u32;
    for &c in counts {
        total += u64::from(c);
        if c > max_count {
            max_count = c;
        }
    }
    if total == 0 {
        return true;
    }
    if u64::from(max_count) * 100 <= total * 88 {
        return false;
    }
    shannon_entropy_from_counts(counts) < LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS
}

/// Accumulates a 26-symbol [`Residue`] count histogram over `residues` in a single $O(N)$ pass.
#[inline]
#[must_use]
pub fn count_residues_26(residues: &[Residue]) -> [u32; Residue::COUNT] {
    let mut counts = [0u32; Residue::COUNT];
    for &r in residues {
        counts[r.as_usize()] = counts[r.as_usize()].saturating_add(1);
    }
    counts
}

/// Computes Wootton & Federhen (1993) Shannon sequence entropy (in bits, `f64`) over `residues`
/// (all 26 [`Residue`] symbols) in a single $O(N)$ pass with zero heap allocations
/// (`INV-W4C-POLYALA-ENTROPY-4`).
#[must_use]
pub fn shannon_sequence_entropy_bits(residues: &[Residue]) -> f64 {
    if residues.is_empty() {
        return 0.0;
    }
    let counts = count_residues_26(residues);
    shannon_entropy_from_counts(&counts)
}

/// Minimum Wootton & Federhen (1993) Shannon sequence entropy (bits) required for PDB structural
/// template admission (`INV-W7-13`), rejecting degenerate poly-Ala / homopolymer regions while
/// preserving coiled-coils (~3.2–3.8 bits), collagen (~2.5 bits), and globular folds (~3.8–4.2 bits).
pub const TEMPLATE_ADMISSION_MIN_ENTROPY_BITS: f64 = 1.2;

/// Maximum single-residue fractional composition (`65%`) permitted for PDB structural template
/// admission (`INV-W7-13`), rejecting Ala-rich homopolymer fragments (e.g. `1WFB`/`1Y03`) without
/// filtering collagen (`~33%` Gly) or coiled-coils.
pub const TEMPLATE_ADMISSION_MAX_SINGLE_AA_PCT: u64 = 65;

/// Returns `true` iff `residues` (e.g. a full query or an aligned query region) is too
/// low-complexity for structural PDB template / novelty admission (`H < 1.2 bits` OR max single-AA
/// composition `>= 65%`, `INV-W7-13`). Single-pass $O(N)$ stack histogram, zero heap allocations.
#[must_use]
pub fn is_low_complexity_template_region(residues: &[Residue]) -> bool {
    if residues.is_empty() {
        return true;
    }
    let counts = count_residues_26(residues);
    let mut total = 0u64;
    let mut max_count = 0u32;
    for &c in &counts {
        total += u64::from(c);
        if c > max_count {
            max_count = c;
        }
    }
    if total == 0 || u64::from(max_count) * 100 >= total * TEMPLATE_ADMISSION_MAX_SINGLE_AA_PCT {
        return true;
    }
    shannon_entropy_from_counts(&counts) < TEMPLATE_ADMISSION_MIN_ENTROPY_BITS
}

/// Returns `true` iff `residues` is empty or has Wootton & Federhen (1993) Shannon entropy
/// `< 0.5` bits (`INV-W4C-POLYALA-ENTROPY-4`), routed through the exact Schur-concavity fast path.
#[inline]
#[must_use]
pub fn is_low_complexity_sequence(residues: &[Residue]) -> bool {
    if residues.is_empty() {
        return true;
    }
    let counts = count_residues_26(residues);
    counts_are_low_complexity(&counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_helpers::parse_seq as parse_res;

    #[test]
    fn test_short_and_x_masked_hydropathy_window_19_denominator() {
        for len in [1usize, 5, 18] {
            let poly_i = vec![Residue::I; len];
            let at = hydropathy_window_19_at(&poly_i, len / 2);
            assert!(
                (at - 4.5).abs() < 1e-6,
                "Expected pure-I len={len} hydropathy 4.5, got {at}"
            );
            let prof = compute_hydropathy_window_19_profile(&poly_i);
            assert_eq!(prof.len(), len);
            for &v in &prof {
                assert!((v - 4.5).abs() < 1e-6);
            }
        }

        // Short X-containing peptide (< 19 aa) divides by win_len * 10
        let short_xi = parse_res("XXIX");
        let expected_short = 4.5_f32 / 4.0_f32;
        assert!((hydropathy_window_19_at(&short_xi, 1) - expected_short).abs() < 1e-6);
        for v in compute_hydropathy_window_19_profile(&short_xi) {
            assert!((v - expected_short).abs() < 1e-6);
        }

        // >= 19-aa X-masked window preserves 190.0 denominator
        let full_xi = parse_res("XXXXXXXXXIXXXXXXXXX");
        let expected_full = 4.5_f32 / 19.0_f32;
        assert!((hydropathy_window_19_at(&full_xi, 9) - expected_full).abs() < 1e-6);
        for v in compute_hydropathy_window_19_profile(&full_xi) {
            assert!((v - expected_full).abs() < 1e-6);
        }
    }

    #[test]
    fn shannon_entropy_and_schur_concavity_low_complexity_exact_parity() {
        // Empty / all-zero histogram must return 0.0 bits and low-complexity == true
        let empty = [0u32; Residue::COUNT];
        assert_eq!(shannon_entropy_from_counts(&empty), 0.0);
        assert!(counts_are_low_complexity(&empty));
        assert!(is_low_complexity_sequence(&[]));

        // Homopolymer and extreme u32::MAX homopolymer (verifying overflow-free u64 arithmetic)
        let mut max_homo = [0u32; Residue::COUNT];
        max_homo[Residue::A.as_usize()] = u32::MAX;
        assert_eq!(shannon_entropy_from_counts(&max_homo), 0.0);
        assert!(counts_are_low_complexity(&max_homo));

        // Exhaustive boundary check across 80%..=100% dominant symbol (including 88% Schur boundary)
        for dominant in 80u32..=100u32 {
            let mut counts = [0u32; Residue::COUNT];
            counts[Residue::A.as_usize()] = dominant;
            counts[Residue::G.as_usize()] = 100 - dominant;
            let exact =
                shannon_entropy_from_counts(&counts) < LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS;
            assert_eq!(
                counts_are_low_complexity(&counts),
                exact,
                "Schur-concavity fast path must match exact entropy at dominant={dominant}/100"
            );
        }

        // 88% A + 12% G has H2(0.88) ~= 0.52936 > 0.5; 90% A + 10% G has H2(0.90) ~= 0.469 < 0.5
        let mut a88 = vec![Residue::A; 88];
        a88.extend(std::iter::repeat_n(Residue::G, 12));
        assert!(!is_low_complexity_sequence(&a88));
        let mut a90 = vec![Residue::A; 90];
        a90.extend(std::iter::repeat_n(Residue::G, 10));
        assert!(is_low_complexity_sequence(&a90));

        // Extended IUPAC symbols (X, U, O) are preserved in 26-symbol entropy
        let mixed_ext = parse_res("ACDEFGHIKLMNPQRSTVWYBZJUOX");
        let h_ext = shannon_sequence_entropy_bits(&mixed_ext);
        assert!((h_ext - 26.0_f64.log2()).abs() < 1e-12);
        assert!(!is_low_complexity_sequence(&mixed_ext));
    }
}
