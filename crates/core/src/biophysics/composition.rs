//! Amino acid composition, hydropathy window, instability index, and terminal biophysics.

use super::{
    BiophysicsSummaryDto, C_LOG2_C_LUT, C_LOG2_C_LUT_LEN, GURUPRASAD_DIWV_1990,
    KYTE_DOOLITTLE_TENTHS, KYTE_DOOLITTLE_TENTHS_32, KYTE_DOOLITTLE_TM_WINDOW,
    NON_CANONICAL_RESIDUE_MASS_DA, PKA_ARG, PKA_ASP, PKA_C_TERM, PKA_CYS, PKA_GLU, PKA_HIS,
    PKA_LYS, PKA_N_TERM, PKA_TYR, Q74_ARG, Q74_ASP, Q74_C_TERM, Q74_CYS, Q74_GLU, Q74_HIS, Q74_LYS,
    Q74_N_TERM, Q74_SIDECHAIN_32, Q74_TYR, RESIDUE_AVERAGE_MASS_DA, Residue,
    TERMINAL_WATER_MASS_DA, packed_8x_5bit_has_lane_eq,
};
use crate::packed::packed_5bit_byte_len;
use serde::{Deserialize, Serialize};

/// Stack-allocated (`42 bytes`), zero-heap-allocation amino acid composition vector.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AaComposition {
    pub(super) counts: [u16; 20],
    pub(super) non_canonical: u16,
}

impl AaComposition {
    pub const EMPTY: Self = Self {
        counts: [0; 20],
        non_canonical: 0,
    };

    /// Builds an [`AaComposition`] in a single branchless linear pass over `residues`.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        if u16::try_from(residues.len()).is_ok() {
            let mut bins = [0u16; 32];
            for &r in residues {
                bins[r.as_usize() & 0x1F] += 1;
            }
            let mut counts = [0u16; 20];
            counts.copy_from_slice(&bins[..20]);
            let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
            return Self {
                counts,
                non_canonical,
            };
        }
        let mut comp = Self::EMPTY;
        for &r in residues {
            comp.add_residue(r);
        }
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
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                {
                    bins[(w as usize) & 0x1F] += 1;
                    bins[((w >> 5) as usize) & 0x1F] += 1;
                    bins[((w >> 10) as usize) & 0x1F] += 1;
                    bins[((w >> 15) as usize) & 0x1F] += 1;
                    bins[((w >> 20) as usize) & 0x1F] += 1;
                    bins[((w >> 25) as usize) & 0x1F] += 1;
                    bins[((w >> 30) as usize) & 0x1F] += 1;
                    bins[((w >> 35) as usize) & 0x1F] += 1;
                }
            }
        } else {
            for group in 0..full_groups {
                let off = group * 5;
                let b = &packed[off..off + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if max_cys == 0 && packed_8x_5bit_has_lane_eq(w, cys_code) {
                    return None;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                {
                    bins[(w as usize) & 0x1F] += 1;
                    bins[((w >> 5) as usize) & 0x1F] += 1;
                    bins[((w >> 10) as usize) & 0x1F] += 1;
                    bins[((w >> 15) as usize) & 0x1F] += 1;
                    bins[((w >> 20) as usize) & 0x1F] += 1;
                    bins[((w >> 25) as usize) & 0x1F] += 1;
                    bins[((w >> 30) as usize) & 0x1F] += 1;
                    bins[((w >> 35) as usize) & 0x1F] += 1;
                }
                if bins[cys_idx] > max_cys {
                    return None;
                }
            }
        }

        if rem > 0 {
            let tail = &packed[full_groups * 5..needed];
            let mut tail_buf = [0u8; 8];
            tail_buf[..tail.len()].copy_from_slice(tail);
            let w = u64::from_le_bytes(tail_buf);
            for i in 0..rem {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                let code = ((w >> (i * 5)) as usize) & 0x1F;
                bins[code] += 1;
            }
        }

        if (bins[26] | bins[27] | bins[28] | bins[29] | bins[30] | bins[31]) != 0
            || bins[cys_idx] > max_cys
        {
            return None;
        }

        let mut counts = [0u16; 20];
        counts.copy_from_slice(&bins[..20]);
        let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
        Some(Self {
            counts,
            non_canonical,
        })
    }

    /// Increments the count for `r`.
    #[inline]
    pub fn add_residue(&mut self, r: Residue) {
        let idx = r.as_usize();
        if idx < 20 {
            self.counts[idx] = self.counts[idx].saturating_add(1);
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
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < 20 {
            sum += u32::from(self.counts[i]);
            i += 1;
        }
        sum
    }

    /// Returns the total sequence length (`canonical + non_canonical`).
    #[inline]
    #[must_use]
    pub fn total_len(&self) -> u32 {
        self.canonical_len() + u32::from(self.non_canonical)
    }

    /// Computes the order-free bag-of-words mean-field approximation to the Guruprasad, Reddy &
    /// Pandit (1990) dipeptide instability index,
    /// `(10 / L) * sum_{a, b} (counts[a] * counts[b] / L) * DIWV[a][b]`,
    /// when only amino acid composition counts (`AaComposition`) are available (`0.0` when `L < 2`).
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "canonical_len fits in u32 and is used as a continuous normalization denominator"
        )]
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
                if cnt_b != 0 {
                    inner += f32::from(cnt_b) * row[b];
                }
            }
            weighted_sum += fa * (inner / len_f);
        }
        (10.0 / len_f) * weighted_sum
    }

    /// Computes all 18 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`] given the
    /// sequence-order-dependent `max_hydro_19` peak (`INV-BIOPHYS-DTO-COMPLETE`).
    #[must_use]
    pub fn to_summary_dto_with_max_hydro_19(&self, max_hydro_19: f32) -> BiophysicsSummaryDto {
        let tm_helices = u8::from(self.total_len() >= 19 && max_hydro_19 >= 1.6);
        self.to_summary_dto_with_hydro(max_hydro_19, tm_helices)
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
                has_signal_peptide: false,
                signal_peptide_end: 0,
                tm_helices,
                coiled_coils: 0,
                longest_idr: 0,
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
            a280: (self.uv280_extinction() * 1000.0).round() / 1000.0,
            fcr: (self.fraction_charged_residues() * 1000.0).round() / 1000.0,
            max_hydro_19: (max_hydro_19 * 1000.0).round() / 1000.0,
            tm_helices: topo.tm_helices,
            has_signal_peptide: topo.has_signal_peptide,
            coiled_coils: topo.coiled_coils,
            longest_idr: topo.pack_longest_idr_q(),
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

    /// Computes backbone free-terminus (`N-term = 7.50`, `C-term = 3.55`) plus unshifted side-chain
    /// Henderson-Hasselbalch net charge at `ph`, even when all side-chains were partitioned into a
    /// 3D-shifted `PROPKA-lite` list (`self.total_len() == 0`).
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph_including_termini(&self, ph: f32) -> f32 {
        let n_k = f32::from(self.counts[Residue::K.as_usize()]);
        let n_r = f32::from(self.counts[Residue::R.as_usize()]);
        let n_h = f32::from(self.counts[Residue::H.as_usize()]);
        let n_d = f32::from(self.counts[Residue::D.as_usize()]);
        let n_e = f32::from(self.counts[Residue::E.as_usize()]);
        let n_c = f32::from(self.counts[Residue::C.as_usize()]);
        let n_y = f32::from(self.counts[Residue::Y.as_usize()]);

        let pos = (1.0 / (1.0 + 10.0_f32.powf(ph - PKA_N_TERM)))
            + n_k / (1.0 + 10.0_f32.powf(ph - PKA_LYS))
            + n_r / (1.0 + 10.0_f32.powf(ph - PKA_ARG))
            + n_h / (1.0 + 10.0_f32.powf(ph - PKA_HIS));
        let neg = (1.0 / (1.0 + 10.0_f32.powf(PKA_C_TERM - ph)))
            + n_d / (1.0 + 10.0_f32.powf(PKA_ASP - ph))
            + n_e / (1.0 + 10.0_f32.powf(PKA_GLU - ph))
            + n_c / (1.0 + 10.0_f32.powf(PKA_CYS - ph))
            + n_y / (1.0 + 10.0_f32.powf(PKA_TYR - ph));
        pos - neg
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
    pub(super) fn net_charge_ph74_with_total(&self, total_len: u32) -> f32 {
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
        let n_k = f32::from(self.counts[Residue::K.as_usize()]);
        let n_r = f32::from(self.counts[Residue::R.as_usize()]);
        let n_h = f32::from(self.counts[Residue::H.as_usize()]);
        let n_d = f32::from(self.counts[Residue::D.as_usize()]);
        let n_e = f32::from(self.counts[Residue::E.as_usize()]);
        let n_c = f32::from(self.counts[Residue::C.as_usize()]);
        let n_y = f32::from(self.counts[Residue::Y.as_usize()]);

        let n_term = if include_n_term { Q74_N_TERM } else { 0.0 };
        let c_term = if include_c_term { Q74_C_TERM } else { 0.0 };

        n_term
            + c_term
            + n_k * Q74_LYS
            + n_r * Q74_ARG
            + n_h * Q74_HIS
            + n_d * Q74_ASP
            + n_e * Q74_GLU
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

    /// Computes Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`).
    #[inline]
    #[must_use]
    pub fn gravy(&self) -> f32 {
        let (sum_tenths, canon) = self.gravy_tenths_sum();
        if canon == 0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-2_949_075, +2_949_075] and canon * 10 <= 6_553_500 are both exact in 24-bit IEEE-754 f32 significand"
        )]
        {
            (sum_tenths as f32) / ((canon * 10) as f32)
        }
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
        (100.0 * f32::from(self.cys_count())) / (tot as f32)
    }

    /// Returns aromatic residue (`F + W + Y`) percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn aromatic_pct(&self) -> f32 {
        self.aromatic_pct_with_total(self.total_len())
    }

    #[inline]
    pub(super) fn aromatic_pct_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let arom = u32::from(self.counts[Residue::F.as_usize()])
            + u32::from(self.counts[Residue::W.as_usize()])
            + u32::from(self.counts[Residue::Y.as_usize()]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "arom and tot <= 20 * 65,535 fit in f32"
        )]
        {
            (100.0 * (arom as f32)) / (tot as f32)
        }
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
    pub(super) fn shannon_entropy_bits_with_canon(&self, canon: u32) -> f32 {
        if canon <= 1 {
            return 0.0;
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let canon_usize = canon as usize;
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon <= 65,535 * 20 fits in f32"
        )]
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

    /// Computes molecular weight in Daltons (`mw_da`) using standard IUPAC average isotopic
    /// residue masses plus terminal water ($18.01528\text{ Da}$) when `total_len() > 0`.
    #[inline]
    #[must_use]
    pub fn molecular_weight_da(&self) -> f32 {
        self.molecular_weight_da_with_total(self.total_len())
    }

    #[inline]
    pub(super) fn molecular_weight_da_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let mut mass =
            TERMINAL_WATER_MASS_DA + f32::from(self.non_canonical) * NON_CANONICAL_RESIDUE_MASS_DA;
        for (i, &cnt) in self.counts.iter().enumerate() {
            mass += f32::from(cnt) * RESIDUE_AVERAGE_MASS_DA[i];
        }
        mass
    }

    /// Computes Ikai (1980) Aliphatic Index (`aliphatic_index`, thermostability proxy in $[0.0, 390.0]$):
    /// $\text{AI} = \frac{100}{L_{\text{canon}}}\left(n_{\text{Ala}} + 2.9\,n_{\text{Val}} + 3.9\,(n_{\text{Ile}} + n_{\text{Leu}})\right)$.
    #[inline]
    #[must_use]
    pub fn aliphatic_index(&self) -> f32 {
        self.aliphatic_index_with_canon(self.canonical_len())
    }

    #[inline]
    pub(super) fn aliphatic_index_with_canon(&self, canon: u32) -> f32 {
        if canon == 0 {
            return 0.0;
        }
        let weighted = f32::from(self.counts[Residue::A.as_usize()])
            + 2.9 * f32::from(self.counts[Residue::V.as_usize()])
            + 3.9
                * (f32::from(self.counts[Residue::I.as_usize()])
                    + f32::from(self.counts[Residue::L.as_usize()]));
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon <= 20 * 65,535 fits in f32"
        )]
        {
            (100.0 * weighted) / (canon as f32)
        }
    }
}

impl AaComposition {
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
        #[expect(clippy::cast_precision_loss, reason = "tot <= 20 * 65,535 fits in f32")]
        {
            (100.0 * f32::from(self.pro_count())) / (tot as f32)
        }
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280,\text{oxidized}} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,\lfloor n_{\text{Cys}} / 2 \rfloor$
    /// ($\text{M}^{-1}\,\text{cm}^{-1}$) assuming all Cysteine pairs form cystine disulfide bonds.
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280_oxidized(&self) -> u32 {
        let n_w = self.counts[Residue::W.as_usize()] as u32;
        let n_y = self.counts[Residue::Y.as_usize()] as u32;
        let n_c_pairs = (self.counts[Residue::C.as_usize()] as u32) / 2;
        n_w * 5500 + n_y * 1490 + n_c_pairs * 125
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` molar extinction coefficient
    /// $\varepsilon_{280,\text{reduced}} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}}$
    /// ($\text{M}^{-1}\,\text{cm}^{-1}$) assuming all Cysteines are reduced (`-SH`, zero disulfide bonds).
    #[inline]
    #[must_use]
    pub const fn extinction_coeff_280_reduced(&self) -> u32 {
        let n_w = self.counts[Residue::W.as_usize()] as u32;
        let n_y = self.counts[Residue::Y.as_usize()] as u32;
        n_w * 5500 + n_y * 1490
    }

    /// Computes Pace et al. (1995) / `ExPASy` `ProtParam` specific $\text{UV}_{280}$ extinction coefficient
    /// $A_{280,\text{reduced}}^{0.1\%} = \varepsilon_{280,\text{reduced}} / \text{MW}$
    /// ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$) assuming all Cysteines are reduced (`-SH`).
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "eps <= 65,535 * 6,990 fits in f32 within IEEE-754 precision"
        )]
        {
            (eps as f32) / mw
        }
    }

    /// Computes Pace et al. (1995) specific $\text{UV}_{280}$ extinction coefficient
    /// $A_{280}^{0.1\%} = \varepsilon_{280} / \text{MW}$ ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$),
    /// where $\varepsilon_{280} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,\lfloor n_{\text{Cys}} / 2 \rfloor$.
    #[inline]
    #[must_use]
    pub fn uv280_extinction(&self) -> f32 {
        self.uv280_extinction_with_total(self.total_len())
    }

    #[inline]
    pub(super) fn uv280_extinction_with_total(&self, tot: u32) -> f32 {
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "residue counts <= 65,535 fit exactly in f32"
        )]
        let eps = 5500.0 * (n_w as f32) + 1490.0 * (n_y as f32) + 125.0 * (n_c_pairs as f32);
        eps / mw
    }

    /// Fuses the three 20-element `counts` reductions (`GRAVY`, `shannon_entropy_bits`, and `uv280_extinction`
    /// molecular weight denominator) into a single pass over `self.counts[0..20]` when `canon_len < 4096`.
    #[inline]
    pub(super) fn gravy_entropy_and_a280_with_totals(
        &self,
        canon_len: u32,
        total_len: u32,
    ) -> (f32, f32, f32) {
        let canon_usize = canon_len as usize;
        if canon_usize == 0 || canon_usize >= C_LOG2_C_LUT_LEN {
            return (
                self.gravy(),
                self.shannon_entropy_bits_with_canon(canon_len),
                self.uv280_extinction_with_total(total_len),
            );
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let mut sum_tenths = 0i32;
        let mut sum_c_log2_c = 0.0_f32;
        let mut mass =
            TERMINAL_WATER_MASS_DA + f32::from(self.non_canonical) * NON_CANONICAL_RESIDUE_MASS_DA;
        for i in 0..20 {
            let cnt = self.counts[i];
            sum_tenths += i32::from(cnt) * i32::from(KYTE_DOOLITTLE_TENTHS[i]);
            sum_c_log2_c += lut[usize::from(cnt) & (C_LOG2_C_LUT_LEN - 1)];
            mass += f32::from(cnt) * RESIDUE_AVERAGE_MASS_DA[i];
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon_len < 4096 and sum_tenths in [-184_320, 184_320] are exact in f32"
        )]
        let canon_f32 = canon_len as f32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-184_320, 184_320] is exact in f32"
        )]
        let gravy = (sum_tenths as f32) / (canon_f32 * 10.0);
        let entropy_bits = if canon_len <= 1 {
            0.0
        } else {
            ((lut[canon_usize] - sum_c_log2_c) / canon_f32).max(0.0)
        };
        let n_w = u32::from(self.counts[Residue::W.as_usize()]);
        let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
        let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
        let a280 = if (n_w == 0 && n_y == 0 && n_c_pairs == 0) || total_len == 0 || mass <= 0.0 {
            0.0
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "residue counts < 4096 are exact in f32"
            )]
            let eps = 5500.0 * (n_w as f32) + 1490.0 * (n_y as f32) + 125.0 * (n_c_pairs as f32);
            eps / mass
        };
        (gravy, entropy_bits, a280)
    }

    /// Computes Das-Pappu fraction of charged residues (`FCR`, $(n_{\text{Asp}} + n_{\text{Glu}} + n_{\text{Lys}} + n_{\text{Arg}}) / L_{\text{total}} \in [0.0, 1.0]$).
    #[inline]
    #[must_use]
    pub fn fraction_charged_residues(&self) -> f32 {
        self.fraction_charged_with_total(self.total_len())
    }

    #[inline]
    pub(super) fn fraction_charged_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let charged = u32::from(self.counts[Residue::D.as_usize()])
            + u32::from(self.counts[Residue::E.as_usize()])
            + u32::from(self.counts[Residue::K.as_usize()])
            + u32::from(self.counts[Residue::R.as_usize()]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "charged and tot <= 20 * 65,535 fit in f32"
        )]
        {
            (charged as f32) / (tot as f32)
        }
    }
}

/// Computes the Kyte & Doolittle (1982) peak 19-residue sliding-window average hydropathy
/// over canonical residues ($W = \min(19, L_{\text{canon}})$) in a single $O(L)$ pass (`0` heap allocations).
#[inline]
#[must_use]
pub fn max_hydropathy_window_19(residues: &[Residue]) -> f32 {
    let mut canon_len = 0u32;
    let mut window_sum = 0i32;
    let mut max_sum_19 = i32::MIN;

    // Fast path: direct lookback `residues[i - 19]` while all encountered residues are canonical (`idx < 20`).
    let init_limit = residues.len().min(19);
    let mut idx_pos = 0usize;
    while idx_pos < init_limit {
        let r_idx = residues[idx_pos].as_usize();
        if r_idx >= 20 {
            break;
        }
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS[r_idx]);
        canon_len += 1;
        idx_pos += 1;
    }

    if idx_pos == init_limit {
        if canon_len == 19 {
            max_sum_19 = window_sum;
            while idx_pos < residues.len() {
                let in_idx = residues[idx_pos].as_usize();
                if in_idx >= 20 {
                    break;
                }
                let out_idx = residues[idx_pos - 19].as_usize();
                window_sum += i32::from(KYTE_DOOLITTLE_TENTHS[in_idx])
                    - i32::from(KYTE_DOOLITTLE_TENTHS[out_idx]);
                if window_sum > max_sum_19 {
                    max_sum_19 = window_sum;
                }
                canon_len += 1;
                idx_pos += 1;
            }
        }
        if idx_pos == residues.len() {
            if canon_len == 0 {
                return 0.0;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "window_sum and max_sum_19 are <= 855, exact in f32"
            )]
            return if canon_len < 19 {
                (window_sum as f32) / ((canon_len * 10) as f32)
            } else {
                (max_sum_19 as f32) / 190.0
            };
        }
    }

    // Fallback path when a non-canonical residue (`idx >= 20`) is encountered at `idx_pos`:
    // seed the 19-entry circular ring buffer from the preceding canonical prefix (`..idx_pos`)
    // and finish the scan.
    let mut ring = [0i16; 19];
    let mut ring_pos = 0usize;
    if canon_len < 19 {
        for &r in &residues[..idx_pos] {
            ring[ring_pos] = KYTE_DOOLITTLE_TENTHS[r.as_usize()];
            ring_pos += 1;
        }
    } else {
        for &r in &residues[idx_pos - 19..idx_pos] {
            ring[ring_pos] = KYTE_DOOLITTLE_TENTHS[r.as_usize()];
            ring_pos += 1;
        }
        ring_pos = 0;
    }

    for &r in &residues[idx_pos..] {
        let idx = r.as_usize();
        if idx < 20 {
            let kd10 = KYTE_DOOLITTLE_TENTHS[idx];
            if canon_len < 19 {
                ring[ring_pos] = kd10;
                window_sum += i32::from(kd10);
                ring_pos += 1;
                if ring_pos == 19 {
                    ring_pos = 0;
                    max_sum_19 = window_sum;
                }
            } else {
                window_sum += i32::from(kd10) - i32::from(ring[ring_pos]);
                ring[ring_pos] = kd10;
                ring_pos += 1;
                if ring_pos == 19 {
                    ring_pos = 0;
                }
                if window_sum > max_sum_19 {
                    max_sum_19 = window_sum;
                }
            }
            canon_len += 1;
        }
    }

    if canon_len == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "window_sum and max_sum_19 are <= 855, exact in f32"
    )]
    if canon_len < 19 {
        (window_sum as f32) / ((canon_len * 10) as f32)
    } else {
        (max_sum_19 as f32) / 190.0
    }
}

/// Returns the Henderson-Hasselbalch partial electrostatic charge of `res` at physiological
/// $\text{pH } 7.4$ (`[-1.9994, +1.5573]`), including optional N-terminal (`+0.5573`) and
/// C-terminal (`-0.9999`) backbone group contributions.
#[inline]
#[must_use]
pub const fn residue_charge_ph74(res: Residue, is_n_term: bool, is_c_term: bool) -> f32 {
    let sc = match res {
        Residue::K => Q74_LYS,
        Residue::R => Q74_ARG,
        Residue::H => Q74_HIS,
        Residue::D => Q74_ASP,
        Residue::E => Q74_GLU,
        Residue::C => Q74_CYS,
        Residue::Y => Q74_TYR,
        _ => 0.0,
    };
    let n_q = if is_n_term { Q74_N_TERM } else { 0.0 };
    let c_q = if is_c_term { Q74_C_TERM } else { 0.0 };
    sc + n_q + c_q
}

/// Default canonical residue length (`24`) for N/C-terminal biophysical window predicates.
pub const DEFAULT_TERMINAL_WINDOW_LEN: u8 = 24;
/// Minimum supported residue length (`8`) for N/C-terminal biophysical window predicates.
pub const MIN_TERMINAL_WINDOW_LEN: u8 = 8;
/// Maximum supported residue length (`64`) for N/C-terminal biophysical window predicates.
pub const MAX_TERMINAL_WINDOW_LEN: u8 = 64;

/// Closed 2-variant ADT selecting either the N-terminal (`0..W`) or C-terminal (`(L - W)..L`)
/// polypeptide sub-window (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminusKind {
    NTerm = 1,
    CTerm = 2,
}

const _: () = assert!(core::mem::size_of::<TerminusKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminusKind>>() == 1);

/// Closed 2-variant ADT selecting the biophysical metric evaluated over a terminal sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalMetricKind {
    Gravy = 1,
    NetChargePh74 = 2,
}

const _: () = assert!(core::mem::size_of::<TerminalMetricKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminalMetricKind>>() == 1);

/// Cohesive 5-bit packed sequence sub-window descriptor (`[start_0based, start_0based + slice_len)`)
/// inside a packed chain of length `chain_len` (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug)]
pub struct PackedSubwindowSlice<'a> {
    pub packed_seq: &'a [u8],
    pub chain_len: usize,
    pub start_0based: usize,
    pub slice_len: usize,
}

/// Exact biophysical metrics computed on the fly over an N- or C-terminal polypeptide sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminalBiophysMetrics {
    pub gravy: f32,
    pub net_charge_ph7: f32,
}

impl TerminalBiophysMetrics {
    /// Selects the scalar value corresponding to `metric`.
    #[inline]
    #[must_use]
    pub const fn metric_value(self, metric: TerminalMetricKind) -> f32 {
        match metric {
            TerminalMetricKind::Gravy => self.gravy,
            TerminalMetricKind::NetChargePh74 => self.net_charge_ph7,
        }
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of a 5-bit packed sequence
/// (`W = min(window_len as usize, seq_len)`) using bit-shifted 8-residue SWAR unpacking
/// (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_packed(
    packed_seq: &[u8],
    seq_len: usize,
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    if seq_len == 0 || window_len == 0 || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let acc = accum_terminal_window_packed(packed_seq, rel_start, w_len);
    finalize_terminal_metrics(acc, w_len, rel_start, seq_len)
}

pub(super) const TERMINAL_Q74_SCALE: f64 = 8_388_608.0; // 2^23
pub(super) const TERMINAL_KD_BIAS: i32 = 45;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "kd_biased is in 0..=90 and q_biased is in 2652..=16_777_084 (strictly non-negative and < u32::MAX)"
)]
pub(super) const fn build_terminal_biophys_lut_32() -> [u64; 32] {
    let mut lut = [0u64; 32];
    let mut i = 0;
    while i < 32 {
        let kd_biased = (KYTE_DOOLITTLE_TENTHS_32[i] as i32 + TERMINAL_KD_BIAS) as u64;
        let q_biased = ((Q74_SIDECHAIN_32[i] as f64 + 1.0) * TERMINAL_Q74_SCALE + 0.5) as u64;
        lut[i] = (kd_biased << 32) | q_biased;
        i += 1;
    }
    lut
}

/// Combined 64-bit SWAR lookup table packing biased Kyte-Doolittle hydropathy (`kd_tenths + 45` in
/// bits `32..64`) and Q8.23 fixed-point biased side-chain charge (`round((q74 + 1.0) * 2^23)` in
/// bits `0..32`) so each residue accumulates both metrics in a single associative `u64` integer add.
pub(super) const TERMINAL_BIOPHYS_LUT_32: [u64; 32] = build_terminal_biophys_lut_32();

pub(super) const fn build_terminal_biophys_pair_lut_1024() -> [u64; 1024] {
    let mut lut = [0u64; 1024];
    let mut r0 = 0;
    while r0 < 32 {
        let e0 = TERMINAL_BIOPHYS_LUT_32[r0];
        let mut r1 = 0;
        while r1 < 32 {
            lut[r0 | (r1 << 5)] = e0 + TERMINAL_BIOPHYS_LUT_32[r1];
            r1 += 1;
        }
        r0 += 1;
    }
    lut
}

/// 10-bit (2-residue dipeptide) SWAR lookup table (`8 KiB`) mapping `(r0) | (r1 << 5)` to the
/// sum of their packed `(kd_biased << 32) | q_biased` entries, halving LUT loads and shifts per
/// 8-residue (40-bit) word.
pub(super) const TERMINAL_BIOPHYS_PAIR_LUT_1024: [u64; 1024] =
    build_terminal_biophys_pair_lut_1024();

#[inline]
pub(super) fn sum_w40_lut(w: u64) -> u64 {
    let p0 = TERMINAL_BIOPHYS_PAIR_LUT_1024[(w & 0x3FF) as usize];
    let p1 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 10) & 0x3FF) as usize];
    let p2 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 20) & 0x3FF) as usize];
    let p3 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 30) & 0x3FF) as usize];
    (p0 + p1) + (p2 + p3)
}

#[inline]
pub(super) fn unpack_tail_w40(tail_bytes: &[u8], bit_shift: u32) -> u64 {
    let mut tail = [0u8; 8];
    let avail = tail_bytes.len().min(8);
    tail[..avail].copy_from_slice(&tail_bytes[..avail]);
    u64::from_le_bytes(tail) >> bit_shift
}

#[inline]
pub(super) fn sum_3x_w40_lut(w0: u64, w1: u64, w2: u64) -> u64 {
    sum_w40_lut(w0) + sum_w40_lut(w1) + sum_w40_lut(w2)
}

pub(super) fn accum_terminal_window_general(
    packed_seq: &[u8],
    mut byte_idx: usize,
    bit_shift: u32,
    w_len: usize,
) -> u64 {
    let full_blocks = w_len >> 3;
    let rem = w_len & 7;
    let mut acc = 0u64;

    if bit_shift == 0 {
        for s in packed_seq[byte_idx..byte_idx + full_blocks * 5]
            .as_chunks::<5>()
            .0
        {
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
            acc += sum_w40_lut(w40);
        }
        byte_idx += full_blocks * 5;
    } else {
        for _ in 0..full_blocks {
            let s = &packed_seq[byte_idx..byte_idx + 6];
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let hi16 = u16::from_le_bytes([s[4], s[5]]);
            let raw48 = u64::from(lo32) | (u64::from(hi16) << 32);
            acc += sum_w40_lut(raw48 >> bit_shift);
            byte_idx += 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[byte_idx..], bit_shift);
        for _ in 0..rem {
            let idx = (w_rem & 0x1F) as usize;
            acc += TERMINAL_BIOPHYS_LUT_32[idx];
            w_rem >>= 5;
        }
    }
    acc
}

#[inline]
pub(super) fn accum_terminal_window_packed(
    packed_seq: &[u8],
    abs_start: usize,
    w_len: usize,
) -> u64 {
    let bit_pos = abs_start * 5;
    let byte_idx = bit_pos >> 3;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked with 7, so bit_shift is strictly in 0..=7"
    )]
    let bit_shift = (bit_pos & 7) as u32;

    if w_len == 24 {
        let end_byte = (bit_pos + 127) >> 3;
        if let Some(win) = packed_seq.get(byte_idx..end_byte)
            && win.len() >= 15
        {
            let s0 = &win[0..8];
            let s1 = &win[5..13];
            let s2 = &win[win.len() - 8..];
            let w0 = u64::from_le_bytes([s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7]])
                >> bit_shift;
            let w1 = u64::from_le_bytes([s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]])
                >> bit_shift;
            let w2_shift = 24 - ((8 - bit_shift) & 7);
            let w2 = u64::from_le_bytes([s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7]])
                >> w2_shift;
            return sum_3x_w40_lut(w0, w1, w2);
        }
    }

    accum_terminal_window_general(packed_seq, byte_idx, bit_shift, w_len)
}

#[inline]
pub(super) fn finalize_terminal_metrics(
    acc: u64,
    w_len: usize,
    rel_start: usize,
    slice_len: usize,
) -> TerminalBiophysMetrics {
    let term_charge = (if rel_start == 0 {
        f64::from(Q74_N_TERM)
    } else {
        0.0
    }) + (if rel_start + w_len == slice_len {
        f64::from(Q74_C_TERM)
    } else {
        0.0
    });

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        reason = "w_len <= 255, kd_biased sum <= 22_950, and q_biased sum < u32::MAX"
    )]
    let (gravy, net_charge_ph7) = {
        let kd_biased_sum = (acc >> 32) as i32;
        let kd_sum_tenths = kd_biased_sum - TERMINAL_KD_BIAS * (w_len as i32);
        let gravy = (kd_sum_tenths as f32) / ((w_len * 10) as f32);
        let q_biased_sum = (acc & 0xFFFF_FFFF) as u32;
        let sidechain_charge =
            f64::from(q_biased_sum) * (1.0 / TERMINAL_Q74_SCALE) - (w_len as f64);
        let net_charge_ph7 = (term_charge + sidechain_charge) as f32;
        (gravy, net_charge_ph7)
    };

    TerminalBiophysMetrics {
        gravy,
        net_charge_ph7,
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N- or C-terminal sub-window of a 5-bit packed sub-chain slice (`sub`) using
/// bit-shifted 8-residue SWAR unpacking (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_subwindow(
    sub: PackedSubwindowSlice<'_>,
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    if sub.slice_len == 0
        || window_len == 0
        || sub.start_0based.saturating_add(sub.slice_len) > sub.chain_len
        || sub.packed_seq.len() < packed_5bit_byte_len(sub.chain_len)
    {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(sub.slice_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => sub.slice_len - w_len,
    };
    let abs_start = sub.start_0based + rel_start;
    let acc = accum_terminal_window_packed(sub.packed_seq, abs_start, w_len);
    finalize_terminal_metrics(acc, w_len, rel_start, sub.slice_len)
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of an unpacked `Residue`
/// slice (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_residues(
    residues: &[Residue],
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    let seq_len = residues.len();
    if seq_len == 0 || window_len == 0 {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let mut acc = 0u64;
    for &r in &residues[rel_start..rel_start + w_len] {
        acc += TERMINAL_BIOPHYS_LUT_32[r.as_usize() & 0x1F];
    }
    finalize_terminal_metrics(acc, w_len, rel_start, seq_len)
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
    #[expect(
        clippy::cast_precision_loss,
        reason = "sequence length n is used as a continuous normalization denominator in 10.0 / L"
    )]
    {
        (10.0 / (n as f32)) * sum
    }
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
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut sum = 0.0f32;
    let mut prev_code: Option<usize> = None;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let cur = (w40 & 0x1F) as usize;
            if let Some(prev) = prev_code
                && prev < 20
                && cur < 20
            {
                sum += GURUPRASAD_DIWV_1990[prev][cur];
            }
            prev_code = Some(cur);
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let cur = (w_rem & 0x1F) as usize;
            if let Some(prev) = prev_code
                && prev < 20
                && cur < 20
            {
                sum += GURUPRASAD_DIWV_1990[prev][cur];
            }
            prev_code = Some(cur);
            w_rem >>= 5;
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len is used as a continuous normalization denominator in 10.0 / L"
    )]
    {
        (10.0 / (seq_len as f32)) * sum
    }
}

/// Evaluates the clamped 19-residue sliding-window Kyte-Doolittle hydropathy centered at
/// `idx` in `O(1)` (`<= 19` iterations, `0` heap allocations).
///
/// Divides by `(KYTE_DOOLITTLE_TM_WINDOW * 10) as f32` (`190.0`) so ambiguous (`X`) residues
/// contribute `0.0` to the 19-AA window average rather than shrinking the denominator.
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
    #[expect(
        clippy::cast_precision_loss,
        reason = "sum_tenths in [-855, 855] and 190 are exact in f32"
    )]
    {
        (sum_tenths as f32) / ((KYTE_DOOLITTLE_TM_WINDOW * 10) as f32)
    }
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-855, 855] and 190 are exact in f32"
        )]
        let val = (sum_tenths as f32) / ((KYTE_DOOLITTLE_TM_WINDOW * 10) as f32);
        out.push(val);
    }
    out
}

/// Computes conservative sequence/centroid length bounds `(min_len, max_len)` implied by a
/// molecular weight interval `[min_da, max_da]` in Daltons (`INV-OPT-DOMAIN-BOUNDS`).
///
/// Uses the extremum residue masses ($m_{\text{Gly}} = 57.0\text{ Da}$,
/// $m_{\text{Trp}} = 187.8\text{ Da}$) plus terminal water ($18.01528\text{ Da}$),
/// scale-safe quantization slack $\epsilon(W) = \max(10.0\text{ Da}, 10^{-4}\cdot |W|)$,
/// and a $\pm 1$ residue integer rounding margin.
///
/// Returns `(min_len, max_len)` with `min_len > max_len` (e.g., `(1, 0)`) when the interval
/// is provably unsatisfiable for any protein sequence in `0..=u16::MAX`.
#[must_use]
pub fn inferred_len_bounds_for_mw(min_da: f32, max_da: f32) -> (u16, u16) {
    const MIN_RES_MASS: f32 = 57.0; // Glycine quantized floor
    const MAX_RES_MASS: f32 = 187.8; // Tryptophan quantized ceiling
    if min_da.is_nan() || max_da.is_nan() || min_da > max_da {
        return (1, 0);
    }
    let eps_max = (1e-4 * max_da.abs()).max(10.0);
    if max_da + eps_max < 0.0 {
        return (1, 0);
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_max is clamped to [0.0, f32::from(u16::MAX)] before converting to u16"
    )]
    let max_len = if !max_da.is_finite() || max_da >= f32::from(u16::MAX) * MAX_RES_MASS {
        u16::MAX
    } else if max_da + eps_max < TERMINAL_WATER_MASS_DA + MIN_RES_MASS {
        0
    } else {
        let raw_max = ((max_da - TERMINAL_WATER_MASS_DA + eps_max) / MIN_RES_MASS).ceil() + 1.0;
        if raw_max >= f32::from(u16::MAX) {
            u16::MAX
        } else {
            raw_max.max(0.0) as u16
        }
    };

    let eps_min = (1e-4 * min_da.abs()).max(10.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_min is verified <= f32::from(u16::MAX) and clamped >= 1.0 before converting to u16"
    )]
    let min_len = if !min_da.is_finite() || min_da - eps_min <= 0.0 {
        0
    } else {
        let net = (min_da - TERMINAL_WATER_MASS_DA - eps_min).max(0.0);
        let raw_min = (net / MAX_RES_MASS).floor() - 1.0;
        if raw_min > f32::from(u16::MAX) {
            return (1, 0);
        }
        raw_min.max(1.0) as u16
    };
    (min_len, max_len)
}

/// Kyte-Doolittle 19-residue window sum threshold in tenths (`19 * 16 = 304`, mean $\ge 1.60$)
/// for classifying a putative transmembrane helix segment.
pub const KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS: i32 = 304;

/// Minimum full-chain length (`35` aa) required to classify an N-terminal hydrophobic leader (`aa 1..30`)
/// as a cleavable secretory signal peptide rather than a short standalone hydrophobic peptide.
pub const MIN_SIGNAL_PEPTIDE_SEQ_LEN: usize = 35;

/// Canonical 28-residue (`4 × 7` heptad) sliding window width for Lupas `COILS` (`MTIDK`) coiled-coil detection.
pub const COILED_COIL_WINDOW: usize = 28;

/// Scaled integer log-odds threshold (`240`) over a 28-residue (`4`-heptad) window for classifying
/// a Lupas `COILS` (`MTIDK`) coiled-coil segment.
pub const COILED_COIL_28_THRESHOLD: i16 = 240;

/// Canonical 20-residue sliding window width for Wootton-Federhen `SEG` low-complexity / IDR detection.
pub const SEG_IDR_WINDOW: usize = 20;

/// Minimum `Q10` (`1024 × sum(c_a * log2(c_a))`) threshold (`43,457`, corresponding to
/// $H_{20} \le 2.20\text{ bits}$) for classifying a 20-residue window as low-complexity / intrinsically disordered.
pub const SEG20_LOW_COMPLEXITY_SUM_Q10: i32 = 43_457;

/// Cohesive construct-topology evaluation result (`INV-TOPOLOGY-2B-SENTINEL-1`, `INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructTopologyMetrics {
    /// `true` iff a cleavable N-terminal secretory signal peptide (`aa 1..30`, `seq_len >= 35`) is detected.
    pub has_signal_peptide: bool,
    /// 1-based end residue (`10..=30`, or `0` when `has_signal_peptide == false`) of the N-terminal signal peptide.
    pub signal_peptide_end: u8,
    /// Exact non-overlapping 19-residue transmembrane helix count on the mature chain (`signal_peptide_end..seq_len`).
    pub tm_helices: u8,
    /// Exact non-overlapping 28-residue Lupas `COILS` (`MTIDK`) coiled-coil segment count (`0..=255`).
    pub coiled_coils: u8,
    /// Exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG` 20-aa disordered region.
    pub longest_idr: u16,
}

impl ConstructTopologyMetrics {
    /// Packs `(tm_helices, coiled_coils, has_signal_peptide)` into `topology_q: u8` with saturation
    /// sentinels `15` (`tm_helices >= 15`) and `7` (`coiled_coils >= 7`) (`INV-TOPOLOGY-2B-SENTINEL-1`).
    #[inline]
    #[must_use]
    pub const fn pack_topology_q(self) -> u8 {
        crate::types::pack_topology_q(self.tm_helices, self.coiled_coils, self.has_signal_peptide)
    }

    /// Packs `longest_idr` (`u16`) into `longest_idr: u8` with saturation sentinel `255` (`longest_idr >= 255`).
    #[inline]
    #[must_use]
    pub const fn pack_longest_idr_q(self) -> u8 {
        if self.longest_idr >= crate::types::TOPOLOGY_IDR_SENTINEL as u16 {
            crate::types::TOPOLOGY_IDR_SENTINEL
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "longest_idr < 255 guarantees exact fit in u8"
            )]
            let out = self.longest_idr as u8;
            out
        }
    }
}

/// Number of N-terminal residues inspected by the von Heijne tripartite signal peptide scanner (`INV-SP-VON-HEIJNE-AXA-1`).
pub const SP_SCAN_WINDOW: usize = 35;

/// von Heijne (1986) Signal Peptidase I `P1` (`-1`) log-odds weight LUT indexed by 5-bit `Residue` code (`0..32`).
///
/// Positive weights (`> 0`) mark catalytically permitted small neutral side chains in the S1 pocket:
/// `Ala (32) > Gly (24) > Ser (22) > Cys (14) > Thr (12)`; all other codes are forbidden (`-64`).
pub const VON_HEIJNE_MINUS1_WEIGHTS_32: [i8; 32] = [
    32,  // A (0)
    14,  // C (1)
    -64, // D (2)
    -64, // E (3)
    -64, // F (4)
    24,  // G (5)
    -64, // H (6)
    -64, // I (7)
    -64, // K (8)
    -64, // L (9)
    -64, // M (10)
    -64, // N (11)
    -64, // P (12)
    -64, // Q (13)
    -64, // R (14)
    22,  // S (15)
    12,  // T (16)
    -64, // V (17)
    -64, // W (18)
    -64, // Y (19)
    -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64,
];

/// von Heijne (1986) Signal Peptidase I `P3` (`-3`) log-odds weight LUT indexed by 5-bit `Residue` code (`0..32`).
///
/// Positive weights (`> 0`) mark catalytically permitted small neutral or aliphatic residues in the S3 pocket:
/// `Ala (28) > Val (24) > Ser (20) > Thr (18) > Cys (16) > Gly (14) > Ile (10) > Leu (8)`; all other codes are forbidden (`-64`).
pub const VON_HEIJNE_MINUS3_WEIGHTS_32: [i8; 32] = [
    28,  // A (0)
    16,  // C (1)
    -64, // D (2)
    -64, // E (3)
    -64, // F (4)
    14,  // G (5)
    -64, // H (6)
    10,  // I (7)
    -64, // K (8)
    8,   // L (9)
    -64, // M (10)
    -64, // N (11)
    -64, // P (12)
    -64, // Q (13)
    -64, // R (14)
    20,  // S (15)
    18,  // T (16)
    24,  // V (17)
    -64, // W (18)
    -64, // Y (19)
    -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64,
];

#[inline]
const fn is_sp_charged_or_pro_code(code: u8) -> bool {
    matches!(
        code,
        2 | 3 | 8 | 12 | 14 // D, E, K, P, R
    )
}

#[inline]
const fn is_sp_c_region_polar_or_turn_code(code: u8) -> bool {
    matches!(
        code,
        2 | 3 | 5 | 6 | 8 | 11 | 12 | 13 | 14 | 15 | 16 | 19 // D, E, G, H, K, N, P, Q, R, S, T, Y
    )
}

#[inline]
fn is_unbroken_tm_signal_anchor(codes: &[u8; SP_SCAN_WINDOW], h_start: usize) -> bool {
    if h_start + KYTE_DOOLITTLE_TM_WINDOW > SP_SCAN_WINDOW {
        return false;
    }
    let window = &codes[h_start..h_start + KYTE_DOOLITTLE_TM_WINDOW];
    let mut sum19 = 0i32;
    for &c in window {
        if is_sp_charged_or_pro_code(c) || c >= 20 {
            return false;
        }
        sum19 += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(c)]);
    }
    sum19 >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS
        && !window[8..]
            .iter()
            .copied()
            .any(is_sp_c_region_polar_or_turn_code)
}

/// Evaluates the von Heijne tripartite (`n-region`, 8-aa hydrophobic `h-region`, polar `c-region`
/// with `[-3, -1]` `AxA` log-odds weight matrix and `P1' != Pro` gate) signal peptide model on the
/// first 35 residue 5-bit codes (`0..32`) when `seq_len >= MIN_SIGNAL_PEPTIDE_SEQ_LEN` (`35`,
/// `INV-SP-VON-HEIJNE-AXA-1`, `INV-SP-ZERO-ALLOC-2`).
///
/// Returns `Some(cleave_end)` (`10..=34`, 0-based start of mature chain) maximizing the von Heijne
/// cleavage score if a cleavable N-terminal secretory signal peptide is present, or `None` if absent
/// or if the N-terminus is an unbroken transmembrane signal-anchor helix.
#[inline]
#[must_use]
fn signal_peptide_cleavage_from_codes35(codes: &[u8; SP_SCAN_WINDOW]) -> Option<u8> {
    let mut basic_n = 0u8;
    let mut acidic_n = 0u8;
    let mut best_score = i32::MIN;
    let mut best_cleave: Option<u8> = None;

    for h_start in 1usize..=16 {
        let prev = codes[h_start - 1];
        if matches!(prev, 6 | 8 | 14) {
            basic_n += 1;
        } else if matches!(prev, 2 | 3) {
            acidic_n += 1;
        }
        if acidic_n > 1 || basic_n < acidic_n {
            continue;
        }
        let mut h_sum = 0i32;
        let mut h_valid = true;
        for &c in &codes[h_start..h_start + 8] {
            if is_sp_charged_or_pro_code(c) || c >= 20 {
                h_valid = false;
                break;
            }
            h_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(c)]);
        }
        if !h_valid || h_sum < 160 || is_unbroken_tm_signal_anchor(codes, h_start) {
            continue;
        }
        let c_max = (h_start + 16).min(SP_SCAN_WINDOW - 2);
        let mut has_polar_c = false;
        for c_pos in (h_start + 8)..=c_max {
            if is_sp_c_region_polar_or_turn_code(codes[c_pos]) {
                has_polar_c = true;
            }
            if c_pos < h_start + 9 {
                continue;
            }
            let w_m1 = VON_HEIJNE_MINUS1_WEIGHTS_32[usize::from(codes[c_pos] & 0x1F)];
            let w_m3 = VON_HEIJNE_MINUS3_WEIGHTS_32[usize::from(codes[c_pos - 2] & 0x1F)];
            let p2_code = codes[c_pos - 1];
            let p1_prime_code = codes[c_pos + 1];
            if w_m1 <= 0
                || w_m3 <= 0
                || p2_code == 12
                || p1_prime_code == 12
                || (!has_polar_c && !is_sp_c_region_polar_or_turn_code(p1_prime_code))
            {
                continue;
            }
            let local_kd = i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(p2_code & 0x1F)])
                + i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(codes[c_pos] & 0x1F)])
                + i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(p1_prime_code & 0x1F)]);
            if local_kd > 50 {
                continue;
            }
            let turn_start = (c_pos.saturating_sub(6)).max(h_start + 6);
            let has_turn_breaker = codes[turn_start..c_pos - 2]
                .iter()
                .any(|&c| matches!(c, 5 | 12 | 15));
            let turn_bonus = if has_turn_breaker { 6 } else { 0 };
            let n_bonus = i32::from(basic_n.saturating_sub(acidic_n)) * 4;
            let score =
                i32::from(w_m1) + i32::from(w_m3) + turn_bonus + n_bonus + (h_sum - 160) / 8
                    - local_kd / 4;
            if score > best_score {
                best_score = score;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "c_pos <= 33 guarantees c_pos + 1 <= 34 fits in u8"
                )]
                {
                    best_cleave = Some((c_pos + 1) as u8);
                }
            }
        }
    }
    best_cleave
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..35` (`residues.len() >= 35`),
/// returning the 1-based cleavage end offset (`10..=34`, i.e., 0-based start of the mature chain).
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos(residues: &[Residue]) -> Option<u8> {
    if residues.len() < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let mut codes = [0u8; SP_SCAN_WINDOW];
    for (slot, &r) in codes.iter_mut().zip(residues.iter().take(SP_SCAN_WINDOW)) {
        *slot = r.as_u8() & 0x1F;
    }
    signal_peptide_cleavage_from_codes35(&codes)
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..35` (`seq_len >= 35`)
/// directly from a 5-bit packed `.pvpack` sequence slice with zero heap allocations.
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos_packed(packed_seq: &[u8], seq_len: usize) -> Option<u8> {
    if seq_len < MIN_SIGNAL_PEPTIDE_SEQ_LEN || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return None;
    }
    let mut codes = [0u8; SP_SCAN_WINDOW];
    for (blk, chunk) in packed_seq[..20].as_chunks::<5>().0.iter().enumerate() {
        let lo32 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(chunk[4]) << 32);
        let base = blk * 8;
        for k in 0..8 {
            codes[base + k] = (w40 & 0x1F) as u8;
            w40 >>= 5;
        }
    }
    let mut w_tail = unpack_tail_w40(&packed_seq[20..], 0);
    for slot in codes.iter_mut().skip(32) {
        *slot = (w_tail & 0x1F) as u8;
        w_tail >>= 5;
    }
    signal_peptide_cleavage_from_codes35(&codes)
}

#[derive(Copy, Clone)]
struct TmRingState {
    ring: [i16; KYTE_DOOLITTLE_TM_WINDOW],
    ring_pos: usize,
    win_len: u8,
    seq_pos: usize,
    window_sum: i32,
    span_start: usize,
    last_end_pos: usize,
    count: u8,
}

impl TmRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0i16; KYTE_DOOLITTLE_TM_WINDOW],
            ring_pos: 0,
            win_len: 0,
            seq_pos: 0,
            window_sum: 0,
            span_start: 0,
            last_end_pos: 0,
            count: 0,
        }
    }

    #[inline]
    fn record_tm_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end + 1 - KYTE_DOOLITTLE_TM_WINDOW;
        if self.last_end_pos != 0
            && win_start <= self.last_end_pos + 1
            && (win_end - self.span_start + 1) <= 2 * KYTE_DOOLITTLE_TM_WINDOW
        {
            self.last_end_pos = win_end;
        } else {
            self.count = self.count.saturating_add(1);
            self.span_start = win_start;
            self.last_end_pos = win_end;
        }
    }

    #[inline]
    fn step(&mut self, kd10: i16) {
        if usize::from(self.win_len) < KYTE_DOOLITTLE_TM_WINDOW {
            self.ring[self.ring_pos] = kd10;
            self.window_sum += i32::from(kd10);
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == KYTE_DOOLITTLE_TM_WINDOW {
                self.ring_pos = 0;
                if self.window_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
                    self.record_tm_window();
                }
            }
        } else {
            self.window_sum += i32::from(kd10) - i32::from(self.ring[self.ring_pos]);
            self.ring[self.ring_pos] = kd10;
            self.ring_pos += 1;
            if self.ring_pos == KYTE_DOOLITTLE_TM_WINDOW {
                self.ring_pos = 0;
            }
            if self.window_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
                self.record_tm_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Counts continuous merged 19-residue transmembrane helix segments (Kyte-Doolittle mean
/// hydropathy $\ge 1.60$, i.e. 19-residue tenths sum $\ge 304$, splitting helical hairpins $> 38\text{ aa}$)
/// across the mature chain of `residues` (skipping a cleavable N-terminal signal peptide when present)
/// in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn count_tm_helices_19(residues: &[Residue]) -> u8 {
    let start = usize::from(signal_peptide_cleavage_pos(residues).unwrap_or(0));
    count_tm_helices_19_from_slice(&residues[start..])
}

#[inline]
#[must_use]
pub(super) fn count_tm_helices_19_from_slice(mature: &[Residue]) -> u8 {
    if mature.len() < KYTE_DOOLITTLE_TM_WINDOW {
        return 0;
    }
    let mut state = TmRingState::new();
    for &r in mature {
        state.step(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    state.count
}

/// Counts greedy non-overlapping 19-residue transmembrane helix segments (Kyte-Doolittle mean
/// hydropathy $\ge 1.60$, i.e. 19-residue tenths sum $\ge 304$) across the mature chain of a
/// 5-bit packed `.pvpack` residue slice in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed(packed_seq: &[u8], seq_len: usize) -> u8 {
    if seq_len < KYTE_DOOLITTLE_TM_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let sp_end = usize::from(signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0));
    if seq_len.saturating_sub(sp_end) < KYTE_DOOLITTLE_TM_WINDOW {
        return 0;
    }
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut state = TmRingState::new();
    let mut pos = 0usize;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let code = (w40 & 0x1F) as usize;
            if pos >= sp_end {
                state.step(KYTE_DOOLITTLE_TENTHS_32[code]);
            }
            pos += 1;
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let code = (w_rem & 0x1F) as usize;
            if pos >= sp_end {
                state.step(KYTE_DOOLITTLE_TENTHS_32[code]);
            }
            pos += 1;
            w_rem >>= 5;
        }
    }
    state.count
}

/// Scaled Lupas, Van Dyke & Stock (1991) / Lupas (1996) `2.5x` core-weighted `COILS` (`MTIDK`)
/// heptad repeat log-odds matrix (`[a, b, c, d, e, f, g, 0]` per residue `0..32`, `256 bytes` = `4` cache lines,
/// `INV-CC-LUPAS96-CORE-BALANCE-1`).
///
/// Core positions `a` (`0`) and `d` (`3`) carry `2.5x` weight relative to the 5 solvent-exposed positions
/// (`b, c, e, f, g`), strongly favoring branched/aliphatic hydrophobes (`L, I, V, M`), penalizing Alanine (`A`)
/// and charged/helix-breaking residues (`D, E, K, R, G, P`), and bounding the maximum 20-residue solvent sum in
/// a 28-residue window to `<= 212 < 240` (`COILED_COIL_28_THRESHOLD`). Neither transmembrane helices (`LLLL...`),
/// homopolymeric charged IDRs (`EEEE...`), nor monomeric Alanine-core charged helices (`(AEEAKKE)_4`) can cross
/// `COILED_COIL_28_THRESHOLD` without true hydrophobic core residues at `a` and `d`.
pub const LUPAS_MTIDK_LOG_ODDS_32: [[i8; 8]; 32] = [
    [-4, 6, 5, -2, 3, 6, 3, 0],             // A (0)
    [-4, -12, -12, -4, -12, -12, -12, 0],   // C (1)
    [-56, 7, 7, -56, 4, 7, 5, 0],           // D (2)
    [-48, 10, 10, -48, 13, 9, 11, 0],       // E (3)
    [6, -14, -14, 8, -14, -14, -14, 0],     // F (4)
    [-56, -24, -24, -56, -24, -20, -24, 0], // G (5)
    [-16, 3, 3, -16, 3, 3, 3, 0],           // H (6)
    [32, -10, -12, 28, -10, -12, -10, 0],   // I (7)
    [-42, 9, 9, -46, 12, 9, 11, 0],         // K (8)
    [35, -6, -8, 42, -8, -8, -8, 0],        // L (9)
    [22, -4, -6, 24, -4, -6, -6, 0],        // M (10)
    [4, 5, 5, -20, 4, 6, 4, 0],             // N (11)
    [-64, -40, -40, -64, -40, -40, -40, 0], // P (12)
    [-28, 8, 8, -24, 11, 8, 10, 0],         // Q (13)
    [-42, 8, 8, -46, 11, 8, 11, 0],         // R (14)
    [-32, 3, 4, -32, 2, 4, 2, 0],           // S (15)
    [-24, 2, 2, -24, 2, 3, 2, 0],           // T (16)
    [22, -8, -10, 18, -10, -10, -10, 0],    // V (17)
    [-10, -16, -16, -8, -16, -16, -16, 0],  // W (18)
    [10, -12, -12, 12, -12, -10, -12, 0],   // Y (19)
    [-16, -16, -16, -16, -16, -16, -16, 0], // B (20)
    [-16, -16, -16, -16, -16, -16, -16, 0], // J (21)
    [-16, -16, -16, -16, -16, -16, -16, 0], // O (22)
    [-16, -16, -16, -16, -16, -16, -16, 0], // U (23)
    [-16, -16, -16, -16, -16, -16, -16, 0], // X (24)
    [-16, -16, -16, -16, -16, -16, -16, 0], // Z (25)
    [-16, -16, -16, -16, -16, -16, -16, 0], // 26
    [-16, -16, -16, -16, -16, -16, -16, 0], // 27
    [-16, -16, -16, -16, -16, -16, -16, 0], // 28
    [-16, -16, -16, -16, -16, -16, -16, 0], // 29
    [-16, -16, -16, -16, -16, -16, -16, 0], // 30
    [-16, -16, -16, -16, -16, -16, -16, 0], // 31
];

/// Pre-rotated 7-phase lookup table `LUPAS_MTIDK_PHASE_LUT[code][pos_mod7][phase]` (`1,792 bytes`),
/// exploiting $28 \equiv 0 \pmod 7$ so both entering (`i`) and leaving (`i - 28`) residues share
/// `pos_mod7 = i % 7` and update all 7 heptad phases with zero runtime modulo arithmetic.
const LUPAS_MTIDK_PHASE_LUT: [[[i8; 8]; 7]; 32] = {
    let mut table = [[[0i8; 8]; 7]; 32];
    let mut c = 0usize;
    while c < 32 {
        let base = LUPAS_MTIDK_LOG_ODDS_32[c];
        let mut r = 0usize;
        while r < 7 {
            let mut f = 0usize;
            while f < 7 {
                let reg = if r + f >= 7 { r + f - 7 } else { r + f };
                table[c][r][f] = base[reg];
                f += 1;
            }
            r += 1;
        }
        c += 1;
    }
    table
};

#[derive(Copy, Clone)]
struct CoiledCoilRingState {
    ring: [u8; COILED_COIL_WINDOW],
    ring_pos: usize,
    pos_mod7: usize,
    win_len: u8,
    seq_pos: usize,
    last_end_pos: usize,
    phase_sum: [i16; 7],
    count: u8,
}

impl CoiledCoilRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0u8; COILED_COIL_WINDOW],
            ring_pos: 0,
            pos_mod7: 0,
            win_len: 0,
            seq_pos: 0,
            last_end_pos: 0,
            phase_sum: [0i16; 7],
            count: 0,
        }
    }

    #[inline]
    const fn has_active_heptad(&self) -> bool {
        self.phase_sum[0] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[1] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[2] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[3] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[4] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[5] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[6] >= COILED_COIL_28_THRESHOLD
    }

    #[inline]
    fn record_coiled_coil_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end + 1 - COILED_COIL_WINDOW;
        if self.last_end_pos == 0 || win_start > self.last_end_pos + 1 {
            self.count = self.count.saturating_add(1);
        }
        self.last_end_pos = win_end;
    }

    #[inline]
    fn step(&mut self, code: u8) {
        let in_idx = usize::from(code & 0x1F);
        let r = self.pos_mod7;
        self.pos_mod7 = if r == 6 { 0 } else { r + 1 };
        let in_rot = &LUPAS_MTIDK_PHASE_LUT[in_idx][r];

        if usize::from(self.win_len) < COILED_COIL_WINDOW {
            self.ring[self.ring_pos] = code & 0x1F;
            for (sum_slot, &in_v) in self.phase_sum.iter_mut().zip(in_rot.iter()) {
                *sum_slot += i16::from(in_v);
            }
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == COILED_COIL_WINDOW {
                self.ring_pos = 0;
                if self.has_active_heptad() {
                    self.record_coiled_coil_window();
                }
            }
        } else {
            let out_idx = usize::from(self.ring[self.ring_pos]);
            let out_rot = &LUPAS_MTIDK_PHASE_LUT[out_idx][r];
            self.ring[self.ring_pos] = code & 0x1F;
            for ((sum_slot, &in_v), &out_v) in self
                .phase_sum
                .iter_mut()
                .zip(in_rot.iter())
                .zip(out_rot.iter())
            {
                *sum_slot += i16::from(in_v) - i16::from(out_v);
            }
            self.ring_pos += 1;
            if self.ring_pos == COILED_COIL_WINDOW {
                self.ring_pos = 0;
            }
            if self.has_active_heptad() {
                self.record_coiled_coil_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Counts greedy non-overlapping 28-residue (`4`-heptad) Lupas `COILS` (`MTIDK`) coiled-coil
/// segments across `residues` in $O(L)$ with zero heap allocations and zero floating-point ops
/// (`INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[inline]
#[must_use]
pub fn count_coiled_coils_28(residues: &[Residue]) -> u8 {
    if residues.len() < COILED_COIL_WINDOW {
        return 0;
    }
    let mut state = CoiledCoilRingState::new();
    for &r in residues {
        state.step(r.as_u8());
    }
    state.count
}

/// Counts greedy non-overlapping 28-residue (`4`-heptad) Lupas `COILS` (`MTIDK`) coiled-coil
/// segments directly from a 5-bit packed `.pvpack` sequence slice in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn count_coiled_coils_28_packed(packed_seq: &[u8], seq_len: usize) -> u8 {
    if seq_len < COILED_COIL_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut state = CoiledCoilRingState::new();

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let code = (w40 & 0x1F) as u8;
            state.step(code);
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let code = (w_rem & 0x1F) as u8;
            state.step(code);
            w_rem >>= 5;
        }
    }
    state.count
}

/// Precomputed Q10 incremental Shannon entropy deltas `round(1024 * ((c + 1) * log2(c + 1) - c * log2(c)))`
/// for $c \in 0..=20$ inside a 20-residue Wootton-Federhen `SEG` sliding window (`42 bytes`).
pub const SEG20_ENTROPY_DELTA_Q10: [i16; 21] = [
    0, 2048, 2821, 3323, 3696, 3993, 4241, 4453, 4638, 4803, 4950, 5085, 5208, 5322, 5428, 5525,
    5619, 5706, 5788, 5865, 0,
];

#[derive(Copy, Clone)]
struct SegIdrRingState {
    ring: [u8; SEG_IDR_WINDOW],
    counts: [u8; 20],
    ring_pos: usize,
    win_len: u8,
    seq_pos: usize,
    sum_q10: i32,
    active_span_start: usize,
    active_span_end: usize,
    max_idr_len: u16,
}

impl SegIdrRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0u8; SEG_IDR_WINDOW],
            counts: [0u8; 20],
            ring_pos: 0,
            win_len: 0,
            seq_pos: 0,
            sum_q10: 0,
            active_span_start: 0,
            active_span_end: 0,
            max_idr_len: 0,
        }
    }

    #[inline]
    fn record_low_complexity_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end - SEG_IDR_WINDOW;
        if self.active_span_end == 0 || win_start > self.active_span_end {
            self.active_span_start = win_start;
        }
        self.active_span_end = win_end;
        let span_len = (self.active_span_end - self.active_span_start).min(usize::from(u16::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "span_len is clamped to <= u16::MAX"
        )]
        let span_u16 = span_len as u16;
        if span_u16 > self.max_idr_len {
            self.max_idr_len = span_u16;
        }
    }

    #[inline]
    fn step(&mut self, code: u8) {
        let in_idx = usize::from(code & 0x1F);
        if usize::from(self.win_len) < SEG_IDR_WINDOW {
            if in_idx < 20 {
                let c_in = usize::from(self.counts[in_idx]).min(SEG_IDR_WINDOW);
                self.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                self.counts[in_idx] += 1;
            }
            self.ring[self.ring_pos] = code & 0x1F;
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == SEG_IDR_WINDOW {
                self.ring_pos = 0;
                if self.sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 {
                    self.record_low_complexity_window();
                }
            }
        } else {
            let out_idx = usize::from(self.ring[self.ring_pos]);
            self.ring[self.ring_pos] = code & 0x1F;
            self.ring_pos += 1;
            if self.ring_pos == SEG_IDR_WINDOW {
                self.ring_pos = 0;
            }
            if out_idx != in_idx {
                if out_idx < 20 {
                    let c_out = usize::from(self.counts[out_idx]);
                    self.counts[out_idx] = self.counts[out_idx].saturating_sub(1);
                    self.sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
                }
                if in_idx < 20 {
                    let c_in = usize::from(self.counts[in_idx]).min(SEG_IDR_WINDOW);
                    self.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                    self.counts[in_idx] += 1;
                }
            }
            if self.sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 {
                self.record_low_complexity_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Computes the exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region ($H_{20} \le 2.20\text{ bits}$)
/// across the mature chain of `residues` (skipping a cleavable N-terminal signal peptide when present)
/// in $O(L)$ with zero heap allocations and zero floating-point ops (`INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[inline]
#[must_use]
pub fn longest_idr_seg20(residues: &[Residue]) -> u16 {
    let start = usize::from(signal_peptide_cleavage_pos(residues).unwrap_or(0));
    longest_idr_seg20_from_slice(&residues[start..])
}

/// Alias for [`longest_idr_seg20`] evaluating the longest mature-chain Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region across `residues`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_residues(residues: &[Residue]) -> u16 {
    longest_idr_seg20(residues)
}

#[inline]
#[must_use]
pub(super) fn longest_idr_seg20_from_slice(mature: &[Residue]) -> u16 {
    if mature.len() < SEG_IDR_WINDOW {
        return 0;
    }
    let mut state = SegIdrRingState::new();
    for &r in mature {
        state.step(r.as_u8());
    }
    state.max_idr_len
}

/// Computes the exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region ($H_{20} \le 2.20\text{ bits}$)
/// across the mature chain of a 5-bit packed `.pvpack` sequence slice in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed(packed_seq: &[u8], seq_len: usize) -> u16 {
    if seq_len < SEG_IDR_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let sp_end = usize::from(signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0));
    if seq_len.saturating_sub(sp_end) < SEG_IDR_WINDOW {
        return 0;
    }
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut state = SegIdrRingState::new();
    let mut pos = 0usize;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let code = (w40 & 0x1F) as u8;
            if pos >= sp_end {
                state.step(code);
            }
            pos += 1;
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let code = (w_rem & 0x1F) as u8;
            if pos >= sp_end {
                state.step(code);
            }
            pos += 1;
            w_rem >>= 5;
        }
    }
    state.max_idr_len
}

/// Evaluates all four construct-topology sequence properties (`has_signal_peptide`,
/// `signal_peptide_end`, mature-chain `tm_helices`, `coiled_coils`, and `longest_idr`)
/// across `residues` in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn eval_construct_topology_residues(residues: &[Residue]) -> ConstructTopologyMetrics {
    if residues.len() < KYTE_DOOLITTLE_TM_WINDOW {
        return ConstructTopologyMetrics::default();
    }
    let sp_end = signal_peptide_cleavage_pos(residues).unwrap_or(0);
    let mature = &residues[usize::from(sp_end)..];
    let tm_helices = count_tm_helices_19_from_slice(mature);
    let coiled_coils = count_coiled_coils_28(residues);
    let longest_idr = longest_idr_seg20_from_slice(mature);
    ConstructTopologyMetrics {
        has_signal_peptide: sp_end > 0,
        signal_peptide_end: sp_end,
        tm_helices,
        coiled_coils,
        longest_idr,
    }
}

/// Evaluates all four construct-topology sequence properties (`has_signal_peptide`,
/// `signal_peptide_end`, mature-chain `tm_helices`, `coiled_coils`, and `longest_idr`)
/// directly from a 5-bit packed `.pvpack` sequence slice in a single fused $O(L)$ SWAR pass
/// with zero heap allocations.
#[inline]
#[must_use]
pub fn eval_construct_topology_packed(
    packed_seq: &[u8],
    seq_len: usize,
) -> ConstructTopologyMetrics {
    if seq_len < KYTE_DOOLITTLE_TM_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return ConstructTopologyMetrics::default();
    }
    let sp_end = signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0);
    let sp_end_usize = usize::from(sp_end);
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut tm_state = TmRingState::new();
    let mut cc_state = CoiledCoilRingState::new();
    let mut idr_state = SegIdrRingState::new();
    let mut pos = 0usize;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let code = (w40 & 0x1F) as u8;
            if pos >= sp_end_usize {
                tm_state.step(KYTE_DOOLITTLE_TENTHS_32[usize::from(code)]);
                idr_state.step(code);
            }
            cc_state.step(code);
            pos += 1;
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let code = (w_rem & 0x1F) as u8;
            if pos >= sp_end_usize {
                tm_state.step(KYTE_DOOLITTLE_TENTHS_32[usize::from(code)]);
                idr_state.step(code);
            }
            cc_state.step(code);
            pos += 1;
            w_rem >>= 5;
        }
    }

    ConstructTopologyMetrics {
        has_signal_peptide: sp_end > 0,
        signal_peptide_end: sp_end,
        tm_helices: tm_state.count,
        coiled_coils: cc_state.count,
        longest_idr: idr_state.max_idr_len,
    }
}

/// Closed 4-variant classification for 1-based closed `[start_pos, end_pos]` construct topology spans
/// (`size_of::<Option<TopologySpanKind>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TopologySpanKind {
    TransmembraneHelix = 1,
    SignalPeptide = 2,
    CoiledCoil = 3,
    LowComplexityIdr = 4,
}

const _: () = assert!(core::mem::size_of::<TopologySpanKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopologySpanKind>>() == 1);

/// Closed 3-variant Harbury (1993) / Woolfson `LOGICOIL` oligomerization state classification
/// for coiled-coil heptad repeats (`size_of::<Option<CoiledCoilOligomerState>>() == 1`,
/// `INV-CC-HARBURY-OLIGOMER-STUTTER-2`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CoiledCoilOligomerState {
    ParallelDimer = 1,
    Trimer = 2,
    Tetramer = 3,
}

const _: () = assert!(core::mem::size_of::<CoiledCoilOligomerState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoiledCoilOligomerState>>() == 1);

impl CoiledCoilOligomerState {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParallelDimer => "parallel_dimer",
            Self::Trimer => "trimer",
            Self::Tetramer => "tetramer",
        }
    }
}

/// 1-based closed residue interval `[start_pos, end_pos]` merged across adjacent or overlapping
/// windows of the same [`TopologySpanKind`].
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TopologySpanDto {
    pub kind: TopologySpanKind,
    pub start_pos: u16,
    pub end_pos: u16,
    pub peak_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oligomer_state: Option<CoiledCoilOligomerState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heptad_stutters: Option<u8>,
}

/// Closed 2-variant isoelectric precipitation risk classification around physiological/lysis buffer pH 7.4
/// (`size_of::<Option<IsoelectricRiskTier>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum IsoelectricRiskTier {
    #[default]
    Safe = 1,
    CytosolicDeadZone = 2,
}

const _: () = assert!(core::mem::size_of::<IsoelectricRiskTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<IsoelectricRiskTier>>() == 1);

impl IsoelectricRiskTier {
    /// Flags `CytosolicDeadZone` when `pi` falls inside `[6.90, 7.90]` ($\pm 0.5\text{ pH}$ units of pH 7.4).
    #[inline]
    #[must_use]
    pub fn from_pi(pi: f32) -> Self {
        if (6.90..=7.90).contains(&pi) {
            Self::CytosolicDeadZone
        } else {
            Self::Safe
        }
    }
}

/// Deterministic 1-click soluble folded-core crop recommendation and construct topology span audit.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SolubleCoreCropDto {
    pub recommended_start_pos: u16,
    pub recommended_end_pos: u16,
    pub crop_applied: bool,
    pub trimmed_n_term_residues: u16,
    pub trimmed_c_term_residues: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_cleavage_pos: Option<u8>,
    pub isoelectric_risk: IsoelectricRiskTier,
    pub topology_spans: Vec<TopologySpanDto>,
    pub rationale: Vec<String>,
}

impl SolubleCoreCropDto {
    /// Returns the maximum length (in residues) among all `LowComplexityIdr` topology spans
    /// (`SEG20` non-hydrophobic low-complexity $\cup$ `TOP-IDP25` intrinsic disorder propensity,
    /// `INV-IDR-PROPENSITY-SEPARATION-1`).
    #[inline]
    #[must_use]
    pub fn max_idr_span_len(&self) -> u16 {
        self.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
            .map(|s| s.end_pos.saturating_sub(s.start_pos).saturating_add(1))
            .max()
            .unwrap_or(0)
    }

    /// Returns [`Self::max_idr_span_len`] quantized to `u8` with saturation sentinel `255`
    /// (`TOPOLOGY_IDR_SENTINEL`).
    #[inline]
    #[must_use]
    pub fn max_idr_span_len_q(&self) -> u8 {
        let len = self.max_idr_span_len();
        u8::try_from(len).unwrap_or(crate::types::TOPOLOGY_IDR_SENTINEL)
    }

    /// Returns `true` if `recommended_start_pos..=recommended_end_pos` still overlaps any
    /// `TransmembraneHelix` topology span (e.g. when a multi-pass membrane protein lacks a
    /// contiguous $\ge 40\text{ aa}$ soluble domain, `INV-CROP-TM-PARTITION-1`).
    #[inline]
    #[must_use]
    pub fn contains_transmembrane_helix(&self) -> bool {
        self.recommended_start_pos > 0
            && self.recommended_end_pos >= self.recommended_start_pos
            && self.topology_spans.iter().any(|s| {
                s.kind == TopologySpanKind::TransmembraneHelix
                    && s.start_pos <= self.recommended_end_pos
                    && s.end_pos >= self.recommended_start_pos
            })
    }

    /// Returns `true` if the construct contains at least one `TransmembraneHelix` topology span.
    #[inline]
    #[must_use]
    pub fn has_any_transmembrane_span(&self) -> bool {
        self.topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix)
    }

    /// Returns the 1-based closed `[start_pos, end_pos]` coordinates of the primary (highest-scoring,
    /// earliest-start tie-broken) `TransmembraneHelix` span when present (`INV-DIAG-OFFENDING-SPAN-1`).
    #[inline]
    #[must_use]
    pub fn primary_tm_span_1based(&self) -> Option<[u16; 2]> {
        self.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .max_by(|a, b| {
                a.peak_score
                    .total_cmp(&b.peak_score)
                    .then_with(|| b.start_pos.cmp(&a.start_pos))
            })
            .map(|s| [s.start_pos, s.end_pos])
    }

    /// Returns the 1-based closed `[start_pos, end_pos]` coordinates of the longest `LowComplexityIdr`
    /// span (earliest-start tie-broken) when present (`INV-DIAG-OFFENDING-SPAN-1`).
    #[inline]
    #[must_use]
    pub fn longest_idr_span_1based(&self) -> Option<[u16; 2]> {
        self.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
            .max_by_key(|s| {
                (
                    s.end_pos.saturating_sub(s.start_pos),
                    core::cmp::Reverse(s.start_pos),
                )
            })
            .map(|s| [s.start_pos, s.end_pos])
    }

    /// Builds 0-based per-residue boolean exclusion masks (`len == seq_len`) for 3D surface
    /// aggregation/thiol/PROSS/SERp (`surface_exclude_mask`, covering `SignalPeptide` and
    /// `TransmembraneHelix`) and 3D Debye dipole integration (`dipole_exclude_mask`, additionally
    /// covering cationic juxtamembrane stop-transfer flanks and $\ge 25\text{-aa}$ `LowComplexityIdr`
    /// spans, `INV-3D-TOPOLOGY-SURFACE-MASK-1`).
    #[must_use]
    pub fn build_surface_and_dipole_exclusion_masks(
        &self,
        seq_len: usize,
    ) -> (Vec<bool>, Vec<bool>) {
        let mut surface_mask = vec![false; seq_len];
        let mut dipole_mask = vec![false; seq_len];
        for span in &self.topology_spans {
            let start_idx = usize::from(span.start_pos.saturating_sub(1)).min(seq_len);
            let end_idx = usize::from(span.end_pos).min(seq_len);
            if start_idx >= end_idx {
                continue;
            }
            match span.kind {
                TopologySpanKind::SignalPeptide | TopologySpanKind::TransmembraneHelix => {
                    surface_mask[start_idx..end_idx].fill(true);
                    let dipole_end = if span.kind == TopologySpanKind::TransmembraneHelix {
                        end_idx.saturating_add(6).min(seq_len)
                    } else {
                        end_idx
                    };
                    dipole_mask[start_idx..dipole_end].fill(true);
                }
                TopologySpanKind::LowComplexityIdr => {
                    if span
                        .end_pos
                        .saturating_sub(span.start_pos)
                        .saturating_add(1)
                        >= 25
                    {
                        dipole_mask[start_idx..end_idx].fill(true);
                    }
                }
                TopologySpanKind::CoiledCoil => {}
            }
        }
        (surface_mask, dipole_mask)
    }

    /// Builds compartment-aware 0-based `(topology_exclude_mask, dipole_exclude_mask)` (`len == seq_len`,
    /// `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).
    ///
    /// Under soluble intents (`Cytosolic` or `Secreted`), whenever the construct contains $\ge 1$
    /// `TransmembraneHelix` and [`SolubleCoreCropDto`] isolates a non-TM soluble core
    /// (`crop_applied && !contains_transmembrane_helix()`), all positions outside
    /// `recommended_start_pos..=recommended_end_pos` (such as excised post-TM cytosolic/lumenal tails)
    /// are excluded in both masks.
    #[must_use]
    pub fn build_compartment_surface_and_dipole_masks(
        &self,
        seq_len: usize,
        intent: super::developability::ConstructCompartmentIntent,
    ) -> (Vec<bool>, Vec<bool>) {
        let (mut surface_mask, mut dipole_mask) =
            self.build_surface_and_dipole_exclusion_masks(seq_len);
        if intent != super::developability::ConstructCompartmentIntent::Membrane
            && self.has_any_transmembrane_span()
            && self.crop_applied
            && !self.contains_transmembrane_helix()
        {
            let core_start_idx =
                usize::from(self.recommended_start_pos.saturating_sub(1)).min(seq_len);
            let core_end_idx = usize::from(self.recommended_end_pos).min(seq_len);
            surface_mask[..core_start_idx].fill(true);
            dipole_mask[..core_start_idx].fill(true);
            if core_end_idx < seq_len {
                surface_mask[core_end_idx..seq_len].fill(true);
                dipole_mask[core_end_idx..seq_len].fill(true);
            }
        }
        (surface_mask, dipole_mask)
    }

    /// Marks hydrophobic `a` and `d` coiled-coil heptad core positions strictly within intervals
    /// validated as [`TopologySpanKind::CoiledCoil`] by the canonical 28-aa Lupas `MTIDK` predictor
    /// (`INV-OLIGOMER-MASK-CANONICAL-CC-AND-TM-EXEMPT-1`).
    pub fn mark_canonical_coiled_coil_heptad_mask(&self, residues: &[Residue], mask: &mut [bool]) {
        let cap = residues.len().min(mask.len());
        for span in &self.topology_spans {
            if span.kind != TopologySpanKind::CoiledCoil {
                continue;
            }
            let start_idx = usize::from(span.start_pos.saturating_sub(1)).min(cap);
            let end_idx = usize::from(span.end_pos).min(cap);
            if end_idx > start_idx {
                super::developability::mark_coiled_coil_heptad_core_mask(
                    &residues[start_idx..end_idx],
                    &mut mask[start_idx..end_idx],
                );
            }
        }
    }

    /// Returns `true` if 1-based position `pos_1based` falls within a `SignalPeptide` span or within
    /// $\pm 5\text{ aa}$ of any `TransmembraneHelix` span under soluble intents (`Cytosolic` or `Secreted`,
    /// `INV-OLIGOMER-MASK-CANONICAL-CC-AND-TM-EXEMPT-1`).
    #[inline]
    #[must_use]
    pub fn is_soluble_tm_or_leader_exempt(
        &self,
        pos_1based: u16,
        intent: super::developability::ConstructCompartmentIntent,
    ) -> bool {
        if intent == super::developability::ConstructCompartmentIntent::Membrane {
            return false;
        }
        self.topology_spans.iter().any(|span| match span.kind {
            TopologySpanKind::SignalPeptide => {
                pos_1based >= span.start_pos && pos_1based <= span.end_pos
            }
            TopologySpanKind::TransmembraneHelix => {
                pos_1based >= span.start_pos.saturating_sub(5)
                    && pos_1based <= span.end_pos.saturating_add(5)
            }
            TopologySpanKind::CoiledCoil | TopologySpanKind::LowComplexityIdr => false,
        })
    }

    /// Returns `true` if `crop_applied` excises at least one residue belonging to a canonical
    /// [`TopologySpanKind::CoiledCoil`] span.
    #[inline]
    #[must_use]
    pub fn has_excised_coiled_coil_span(&self, seq_len: usize) -> bool {
        if !self.crop_applied || seq_len == 0 {
            return false;
        }
        let end_1based = u16::try_from(seq_len).unwrap_or(u16::MAX);
        self.topology_spans.iter().any(|span| {
            span.kind == TopologySpanKind::CoiledCoil
                && (span.start_pos < self.recommended_start_pos
                    || (span.end_pos > self.recommended_end_pos && span.start_pos <= end_1based))
        })
    }
}

fn push_or_merge_topology_span_with_gap(
    spans: &mut Vec<TopologySpanDto>,
    kind: TopologySpanKind,
    start_pos: u16,
    end_pos: u16,
    score: f32,
    max_gap: u16,
) {
    if let Some(last) = spans.iter_mut().rev().find(|s| s.kind == kind)
        && start_pos <= last.end_pos.saturating_add(max_gap.saturating_add(1))
    {
        last.end_pos = last.end_pos.max(end_pos);
        if score > last.peak_score {
            last.peak_score = score;
        }
        return;
    }
    spans.push(TopologySpanDto {
        kind,
        start_pos,
        end_pos,
        peak_score: score,
        oligomer_state: None,
        heptad_stutters: None,
    });
}

/// Incremental Harbury (1993) / Woolfson `LOGICOIL` `a` and `d` core residue counter
/// across merged coiled-coil windows (`INV-CC-HARBURY-OLIGOMER-STUTTER-2`).
#[derive(Copy, Clone, Default)]
struct CoiledCoilCoreCounts {
    iv_at_a: u16,
    l_at_a: u16,
    n_at_a: u16,
    iv_at_d: u16,
    l_at_d: u16,
}

impl CoiledCoilCoreCounts {
    #[inline]
    fn accumulate_range(
        &mut self,
        residues: &[Residue],
        start_idx: usize,
        end_idx: usize,
        phase: usize,
    ) {
        let clamped_end = end_idx.min(residues.len());
        if start_idx >= clamped_end {
            return;
        }
        for (idx, &r) in residues
            .iter()
            .enumerate()
            .take(clamped_end)
            .skip(start_idx)
        {
            let reg = (idx + phase) % 7;
            let code = r.as_u8() & 0x1F;
            if reg == 0 {
                if code == 7 || code == 17 {
                    self.iv_at_a = self.iv_at_a.saturating_add(1);
                } else if code == 9 {
                    self.l_at_a = self.l_at_a.saturating_add(1);
                } else if code == 11 {
                    self.n_at_a = self.n_at_a.saturating_add(1);
                }
            } else if reg == 3 {
                if code == 7 || code == 17 {
                    self.iv_at_d = self.iv_at_d.saturating_add(1);
                } else if code == 9 {
                    self.l_at_d = self.l_at_d.saturating_add(1);
                }
            }
        }
    }

    #[inline]
    #[must_use]
    const fn classify(self) -> CoiledCoilOligomerState {
        if self.l_at_a > self.l_at_d && self.iv_at_d > self.iv_at_a {
            CoiledCoilOligomerState::Tetramer
        } else if self.iv_at_a >= 2 && self.iv_at_d >= 2 && self.n_at_a == 0 {
            CoiledCoilOligomerState::Trimer
        } else {
            CoiledCoilOligomerState::ParallelDimer
        }
    }
}

fn push_or_merge_tm_topology_span(
    spans: &mut Vec<TopologySpanDto>,
    start_pos: u16,
    end_pos: u16,
    score: f32,
) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "2 * KYTE_DOOLITTLE_TM_WINDOW == 38 fits in u16"
    )]
    let max_single_tm_len = (2 * KYTE_DOOLITTLE_TM_WINDOW) as u16;
    if let Some(last) = spans
        .iter_mut()
        .rev()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        && start_pos <= last.end_pos.saturating_add(1)
        && end_pos.saturating_sub(last.start_pos).saturating_add(1) <= max_single_tm_len
    {
        last.end_pos = last.end_pos.max(end_pos);
        if score > last.peak_score {
            last.peak_score = score;
        }
        return;
    }
    spans.push(TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        start_pos,
        end_pos,
        peak_score: score,
        oligomer_state: None,
        heptad_stutters: None,
    });
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Sequence lengths are bounded to <= u16::MAX and window scores fit in f32"
)]
fn append_tm_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len: usize,
    spans: &mut Vec<TopologySpanDto>,
) {
    if seq_len.saturating_sub(mature_start) < KYTE_DOOLITTLE_TM_WINDOW {
        return;
    }
    let mut kd_sum = 0i32;
    for &r in &residues[mature_start..mature_start + KYTE_DOOLITTLE_TM_WINDOW] {
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(r.as_u8() & 0x1F)]);
    }
    if kd_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
        push_or_merge_tm_topology_span(
            spans,
            (mature_start + 1) as u16,
            (mature_start + KYTE_DOOLITTLE_TM_WINDOW) as u16,
            ((kd_sum as f32) / 190.0 * 100.0).round() / 100.0,
        );
    }
    for i in (mature_start + KYTE_DOOLITTLE_TM_WINDOW)..seq_len {
        let out_r = residues[i - KYTE_DOOLITTLE_TM_WINDOW];
        let in_r = residues[i];
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(in_r.as_u8() & 0x1F)])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(out_r.as_u8() & 0x1F)]);
        if kd_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
            push_or_merge_tm_topology_span(
                spans,
                (i + 2 - KYTE_DOOLITTLE_TM_WINDOW) as u16,
                (i + 1) as u16,
                ((kd_sum as f32) / 190.0 * 100.0).round() / 100.0,
            );
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence lengths are bounded to <= u16::MAX"
)]
fn append_coiled_coil_topology_spans(
    residues: &[Residue],
    seq_len: usize,
    spans: &mut Vec<TopologySpanDto>,
) {
    if seq_len < COILED_COIL_WINDOW {
        return;
    }
    let mut ring = [0u8; COILED_COIL_WINDOW];
    let mut ring_pos = 0usize;
    let mut pos_mod7 = 0usize;
    let mut win_len = 0usize;
    let mut phase_sum = [0i16; 7];
    let mut active_phase = 0usize;
    let mut core_counts = CoiledCoilCoreCounts::default();
    for (idx, &r) in residues[..seq_len].iter().enumerate() {
        let code = r.as_u8() & 0x1F;
        let in_rot = &LUPAS_MTIDK_PHASE_LUT[usize::from(code)][pos_mod7];
        if win_len < COILED_COIL_WINDOW {
            ring[ring_pos] = code;
            for (slot, &v) in phase_sum.iter_mut().zip(in_rot.iter()) {
                *slot += i16::from(v);
            }
            ring_pos += 1;
            win_len += 1;
            if ring_pos == COILED_COIL_WINDOW {
                ring_pos = 0;
            }
        } else {
            let out_code = ring[ring_pos];
            let out_rot = &LUPAS_MTIDK_PHASE_LUT[usize::from(out_code)][pos_mod7];
            ring[ring_pos] = code;
            for ((slot, &in_v), &out_v) in
                phase_sum.iter_mut().zip(in_rot.iter()).zip(out_rot.iter())
            {
                *slot += i16::from(in_v) - i16::from(out_v);
            }
            ring_pos += 1;
            if ring_pos == COILED_COIL_WINDOW {
                ring_pos = 0;
            }
        }
        pos_mod7 = if pos_mod7 == 6 { 0 } else { pos_mod7 + 1 };
        if win_len == COILED_COIL_WINDOW {
            let mut best_phase = 0usize;
            let mut max_p = phase_sum[0];
            for (p, &val) in phase_sum.iter().enumerate().skip(1) {
                if val > max_p {
                    max_p = val;
                    best_phase = p;
                }
            }
            if max_p >= COILED_COIL_28_THRESHOLD {
                let start_pos = (idx + 2 - COILED_COIL_WINDOW) as u16;
                let end_pos = (idx + 1) as u16;
                let score = f32::from(max_p);
                if let Some(last) = spans
                    .iter_mut()
                    .rev()
                    .find(|s| s.kind == TopologySpanKind::CoiledCoil)
                    && start_pos <= last.end_pos.saturating_add(1)
                {
                    if best_phase != active_phase && max_p >= phase_sum[active_phase] + 16 {
                        last.heptad_stutters =
                            Some(last.heptad_stutters.unwrap_or(0).saturating_add(1));
                        active_phase = best_phase;
                    }
                    let prev_end_idx = usize::from(last.end_pos);
                    last.end_pos = last.end_pos.max(end_pos);
                    core_counts.accumulate_range(
                        residues,
                        prev_end_idx,
                        usize::from(last.end_pos),
                        active_phase,
                    );
                    if score > last.peak_score {
                        last.peak_score = score;
                    }
                    last.oligomer_state = Some(core_counts.classify());
                } else {
                    active_phase = best_phase;
                    core_counts = CoiledCoilCoreCounts::default();
                    core_counts.accumulate_range(
                        residues,
                        usize::from(start_pos.saturating_sub(1)),
                        usize::from(end_pos),
                        best_phase,
                    );
                    spans.push(TopologySpanDto {
                        kind: TopologySpanKind::CoiledCoil,
                        start_pos,
                        end_pos,
                        peak_score: score,
                        oligomer_state: Some(core_counts.classify()),
                        heptad_stutters: Some(0),
                    });
                }
            }
        }
    }
}

/// Campen et al. (2008) `TOP-IDP` / Uversky charge-hydropathy intrinsic disorder propensity weights
/// indexed by `Residue::as_u8() & 0x1F` (`INV-IDR-PROPENSITY-SEPARATION-1`).
///
/// Order-promoting core residues (`W, F, Y, C, I, L, M, V`) carry negative weights (`-6..-2`);
/// disorder-promoting coil/proline/polar residues (`P = +4`, `S, T, G, E, Q = +2`, `D, K, R, A = +1`)
/// carry positive weights.
const TOP_IDP_PROPENSITY_WEIGHTS_32: [i8; 32] = [
    1,  // 0: A
    -5, // 1: C
    1,  // 2: D
    2,  // 3: E
    -5, // 4: F
    2,  // 5: G
    0,  // 6: H
    -4, // 7: I
    1,  // 8: K
    -3, // 9: L
    -3, // 10: M
    0,  // 11: N
    4,  // 12: P
    2,  // 13: Q
    1,  // 14: R
    2,  // 15: S
    2,  // 16: T
    -2, // 17: V
    -6, // 18: W
    -4, // 19: Y
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Bitmask of order-promoting hydrophobic/aromatic/cysteine core residues (`C, F, I, L, M, V, W, Y`).
const ORDER_PROMOTING_AA_MASK: u32 =
    (1 << 1) | (1 << 4) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18) | (1 << 19);

/// Bitmask of polar/coil/charged residues (`D, E, G, K, N, P, Q, R, S, T`) for Uversky polar/sticker IDRs.
const POLAR_COIL_CHARGED_AA_MASK: u32 = (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 11)
    | (1 << 12)
    | (1 << 13)
    | (1 << 14)
    | (1 << 15)
    | (1 << 16);

/// Bitmask of strong aliphatic/buried-core residues (`C, I, L, M, V, W`).
const STRONG_ALIPHATIC_CORE_AA_MASK: u32 =
    (1 << 1) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18);

/// Bitmask of helix/strand-breaking residues (`G, P`).
const HELIX_BREAKER_PG_AA_MASK: u32 = (1 << 5) | (1 << 12);

/// Eisenberg et al. (*J. Mol. Biol.* 1984, Table 1) normalized consensus hydrophobicity scale
/// indexed by `Residue::as_u8() & 0x1F` (`INV-WAVE3-POLAR-IDR-HELIX-VETO-4`).
const EISENBERG_1984_CONSENSUS_32: [f32; 32] = [
    0.62,  // 0: A
    0.29,  // 1: C
    -0.90, // 2: D
    -0.74, // 3: E
    1.19,  // 4: F
    0.48,  // 5: G
    -0.40, // 6: H
    1.38,  // 7: I
    -1.50, // 8: K
    1.06,  // 9: L
    0.64,  // 10: M
    -0.78, // 11: N
    0.12,  // 12: P
    -0.85, // 13: Q
    -2.53, // 14: R
    -0.18, // 15: S
    -0.05, // 16: T
    1.08,  // 17: V
    0.81,  // 18: W
    0.26,  // 19: Y
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

const IDR_PROPENSITY_WINDOW: usize = 25;
const IDR_PROPENSITY_THRESHOLD: i32 = 28;
const IDR_MAX_ORDER_RESIDUES: i32 = 5;
const IDR_GAP_BRIDGE_RESIDUES: u16 = 5;
/// Maximum 25-residue Kyte-Doolittle sum in tenths (`<= -0.85` mean KD, Uversky 2000 `h <= 0.405`)
/// for polar/polyampholytic/aromatic-sticker IDRs (`INV-WAVE3-POLAR-IDR-HELIX-VETO-4`).
const POLAR_IDR_MAX_KD_SUM_TENTHS: i32 = -212;
const POLAR_IDR_MIN_POLAR_RESIDUES: i32 = 16;
const POLAR_IDR_MAX_STRONG_ALIPHATIC: i32 = 4;
const POLAR_IDR_MAX_ORDER_RESIDUES: i32 = 7;
const POLAR_IDR_HELIX_VETO_MAX_PG: i32 = 2;
const POLAR_IDR_BETA_VETO_MIN_STRONG_CORE: i32 = 3;
const POLAR_IDR_HELIX_MOMENT_VETO: f32 = 0.30;
/// Maximum 20-residue Kyte-Doolittle sum (in tenths, `< +1.00` mean KD) permitted for a `SEG20`
/// low-complexity window to qualify as a polar/non-hydrophobic IDR rather than a hydrophobic
/// homopolymer (`LLLLLLLL...`).
const SEG20_MAX_HYDROPHOBIC_KD_TENTHS: i32 = 200;

#[inline]
const fn mask_indicator_code(mask: u32, code: usize) -> i32 {
    if code < 20 && ((mask >> code) & 1) != 0 {
        1
    } else {
        0
    }
}

#[inline]
const fn is_order_promoting_code(code: usize) -> i32 {
    mask_indicator_code(ORDER_PROMOTING_AA_MASK, code)
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "k is bounded to 0..25 and IDR_PROPENSITY_WINDOW == 25 fits exactly in f32"
)]
fn eisenberg_moments_25(window: &[Residue]) -> (f32, f32) {
    let step_rad = 100.0_f32.to_radians();
    let mut sum_cos = 0.0_f32;
    let mut sum_sin = 0.0_f32;
    let mut sum_alt_180 = 0.0_f32;
    for (k, &res) in window.iter().take(IDR_PROPENSITY_WINDOW).enumerate() {
        let h = EISENBERG_1984_CONSENSUS_32[usize::from(res.as_u8() & 0x1F)];
        let (sin_k, cos_k) = (step_rad * (k as f32)).sin_cos();
        sum_cos += h * cos_k;
        sum_sin += h * sin_k;
        sum_alt_180 += if (k & 1) == 0 { h } else { -h };
    }
    let inv_len = 1.0_f32 / (IDR_PROPENSITY_WINDOW as f32);
    (
        sum_cos.hypot(sum_sin) * inv_len,
        sum_alt_180.abs() * inv_len,
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Sequence lengths are bounded to <= u16::MAX and entropy fits in f32"
)]
fn append_seg_idr_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len: usize,
    extra_idr_exclusions: &[(u16, u16)],
    spans: &mut Vec<TopologySpanDto>,
) {
    if seq_len.saturating_sub(mature_start) < SEG_IDR_WINDOW {
        return;
    }
    let mut counts = [0u8; 20];
    let mut sum_q10 = 0i32;
    let mut kd_sum = 0i32;
    for &r in &residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        if idx < 20 {
            let c = usize::from(counts[idx]).min(SEG_IDR_WINDOW);
            sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            counts[idx] += 1;
        }
    }
    let mut raw_seg = Vec::new();
    if sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS {
        let h_bits = (4.321_928 - (sum_q10 as f32) / (20.0 * 1024.0)).max(0.0);
        push_or_merge_topology_span_with_gap(
            &mut raw_seg,
            TopologySpanKind::LowComplexityIdr,
            (mature_start + 1) as u16,
            (mature_start + SEG_IDR_WINDOW) as u16,
            (h_bits * 100.0).round() / 100.0,
            0,
        );
    }
    for i in (mature_start + SEG_IDR_WINDOW)..seq_len {
        let out_idx = usize::from(residues[i - SEG_IDR_WINDOW].as_u8() & 0x1F);
        let in_idx = usize::from(residues[i].as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
        if out_idx != in_idx {
            if out_idx < 20 {
                let c_out = usize::from(counts[out_idx]);
                counts[out_idx] = counts[out_idx].saturating_sub(1);
                sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
            }
            if in_idx < 20 {
                let c_in = usize::from(counts[in_idx]).min(SEG_IDR_WINDOW);
                sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                counts[in_idx] += 1;
            }
        }
        if sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS {
            let h_bits = (4.321_928 - (sum_q10 as f32) / (20.0 * 1024.0)).max(0.0);
            push_or_merge_topology_span_with_gap(
                &mut raw_seg,
                TopologySpanKind::LowComplexityIdr,
                (i + 2 - SEG_IDR_WINDOW) as u16,
                (i + 1) as u16,
                (h_bits * 100.0).round() / 100.0,
                0,
            );
        }
    }
    for span in raw_seg {
        push_clipped_idr_span(
            spans,
            extra_idr_exclusions,
            span.start_pos,
            span.end_pos,
            span.peak_score,
        );
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Sequence lengths are bounded to <= u16::MAX and propensity scores fit in f32"
)]
fn append_idr_propensity_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len: usize,
    extra_idr_exclusions: &[(u16, u16)],
    spans: &mut Vec<TopologySpanDto>,
) {
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut prop_sum = 0i32;
    let mut order_cnt = 0i32;
    for &r in &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        let code = usize::from(r.as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[code]);
        order_cnt += is_order_promoting_code(code);
    }
    let mut raw_idr = Vec::new();
    if prop_sum >= IDR_PROPENSITY_THRESHOLD && order_cnt <= IDR_MAX_ORDER_RESIDUES {
        push_or_merge_topology_span_with_gap(
            &mut raw_idr,
            TopologySpanKind::LowComplexityIdr,
            (mature_start + 1) as u16,
            (mature_start + IDR_PROPENSITY_WINDOW) as u16,
            ((prop_sum as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0,
            IDR_GAP_BRIDGE_RESIDUES,
        );
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let out_code = usize::from(residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F);
        let in_code = usize::from(residues[i].as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[in_code])
            - i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[out_code]);
        order_cnt += is_order_promoting_code(in_code) - is_order_promoting_code(out_code);
        if prop_sum >= IDR_PROPENSITY_THRESHOLD && order_cnt <= IDR_MAX_ORDER_RESIDUES {
            push_or_merge_topology_span_with_gap(
                &mut raw_idr,
                TopologySpanKind::LowComplexityIdr,
                (i + 2 - IDR_PROPENSITY_WINDOW) as u16,
                (i + 1) as u16,
                ((prop_sum as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0,
                IDR_GAP_BRIDGE_RESIDUES,
            );
        }
    }
    for span in raw_idr {
        push_clipped_idr_span(
            spans,
            extra_idr_exclusions,
            span.start_pos,
            span.end_pos,
            span.peak_score,
        );
    }
}

#[derive(Copy, Clone, Default)]
struct PolarStickerWindowState {
    kd_sum: i32,
    polar_cnt: i32,
    strong_core_cnt: i32,
    order_cnt: i32,
    pg_cnt: i32,
}

impl PolarStickerWindowState {
    #[inline]
    fn add(&mut self, code: usize, sign: i32) {
        self.kd_sum += sign * i32::from(KYTE_DOOLITTLE_TENTHS_32[code]);
        self.polar_cnt += sign * mask_indicator_code(POLAR_COIL_CHARGED_AA_MASK, code);
        self.strong_core_cnt += sign * mask_indicator_code(STRONG_ALIPHATIC_CORE_AA_MASK, code);
        self.order_cnt += sign * is_order_promoting_code(code);
        self.pg_cnt += sign * mask_indicator_code(HELIX_BREAKER_PG_AA_MASK, code);
    }

    #[inline]
    fn qualifies(self, window: &[Residue]) -> bool {
        if self.kd_sum > POLAR_IDR_MAX_KD_SUM_TENTHS
            || self.polar_cnt < POLAR_IDR_MIN_POLAR_RESIDUES
            || self.strong_core_cnt > POLAR_IDR_MAX_STRONG_ALIPHATIC
            || self.order_cnt > POLAR_IDR_MAX_ORDER_RESIDUES
        {
            return false;
        }
        if self.pg_cnt <= POLAR_IDR_HELIX_VETO_MAX_PG {
            let (mu_helix_100, mu_sheet_180) = eisenberg_moments_25(window);
            if mu_helix_100 >= POLAR_IDR_HELIX_MOMENT_VETO
                || (self.strong_core_cnt >= POLAR_IDR_BETA_VETO_MIN_STRONG_CORE
                    && mu_sheet_180 >= POLAR_IDR_HELIX_MOMENT_VETO)
            {
                return false;
            }
        }
        true
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "polar_cnt is in 0..=25 and fits exactly in f32"
    )]
    fn score(self) -> f32 {
        ((self.polar_cnt as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence lengths are bounded to <= u16::MAX"
)]
fn append_polar_sticker_idr_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len: usize,
    extra_idr_exclusions: &[(u16, u16)],
    spans: &mut Vec<TopologySpanDto>,
) {
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut state = PolarStickerWindowState::default();
    for &r in &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        state.add(usize::from(r.as_u8() & 0x1F), 1);
    }
    let mut raw_idr = Vec::new();
    if state.qualifies(&residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW]) {
        push_or_merge_topology_span_with_gap(
            &mut raw_idr,
            TopologySpanKind::LowComplexityIdr,
            (mature_start + 1) as u16,
            (mature_start + IDR_PROPENSITY_WINDOW) as u16,
            state.score(),
            IDR_GAP_BRIDGE_RESIDUES,
        );
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let win_start = i + 1 - IDR_PROPENSITY_WINDOW;
        state.add(
            usize::from(residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F),
            -1,
        );
        state.add(usize::from(residues[i].as_u8() & 0x1F), 1);
        if state.qualifies(&residues[win_start..=i]) {
            push_or_merge_topology_span_with_gap(
                &mut raw_idr,
                TopologySpanKind::LowComplexityIdr,
                (win_start + 1) as u16,
                (i + 1) as u16,
                state.score(),
                IDR_GAP_BRIDGE_RESIDUES,
            );
        }
    }
    for span in raw_idr {
        push_clipped_idr_span(
            spans,
            extra_idr_exclusions,
            span.start_pos,
            span.end_pos,
            span.peak_score,
        );
    }
}

fn trim_coiled_coil_terminal_pg_overhangs(residues: &[Residue], spans: &mut [TopologySpanDto]) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "COILED_COIL_WINDOW == 28 fits in u16"
    )]
    let min_cc_len = COILED_COIL_WINDOW as u16;
    for span in spans
        .iter_mut()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
    {
        while span
            .end_pos
            .saturating_sub(span.start_pos)
            .saturating_add(1)
            > min_cc_len
        {
            let idx = usize::from(span.start_pos.saturating_sub(1));
            if residues
                .get(idx)
                .is_some_and(|&r| matches!(r, Residue::P | Residue::G))
            {
                span.start_pos = span.start_pos.saturating_add(1);
            } else {
                break;
            }
        }
        while span
            .end_pos
            .saturating_sub(span.start_pos)
            .saturating_add(1)
            > min_cc_len
        {
            let idx = usize::from(span.end_pos.saturating_sub(1));
            if residues
                .get(idx)
                .is_some_and(|&r| matches!(r, Residue::P | Residue::G))
            {
                span.end_pos = span.end_pos.saturating_sub(1);
            } else {
                break;
            }
        }
    }
}

fn push_clipped_idr_span(
    spans: &mut Vec<TopologySpanDto>,
    extra_idr_exclusions: &[(u16, u16)],
    start_pos: u16,
    end_pos: u16,
    score: f32,
) {
    const MIN_IDR_SPAN_LEN_U16: u16 = 20;

    if end_pos.saturating_sub(start_pos).saturating_add(1) < MIN_IDR_SPAN_LEN_U16 {
        return;
    }

    let mut exclusions: Vec<(u16, u16)> = spans
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                TopologySpanKind::TransmembraneHelix | TopologySpanKind::CoiledCoil
            )
        })
        .map(|s| (s.start_pos, s.end_pos))
        .collect();
    exclusions.extend_from_slice(extra_idr_exclusions);

    let mut fragments = vec![(start_pos, end_pos)];
    for &(excl_s, excl_e) in &exclusions {
        let mut next = Vec::with_capacity(fragments.len() + 1);
        for (fs, fe) in fragments {
            if fe < excl_s || fs > excl_e {
                next.push((fs, fe));
                continue;
            }
            if fs < excl_s {
                let left_e = excl_s.saturating_sub(1);
                if left_e >= fs
                    && left_e.saturating_sub(fs).saturating_add(1) >= MIN_IDR_SPAN_LEN_U16
                {
                    next.push((fs, left_e));
                }
            }
            if fe > excl_e {
                let right_s = excl_e.saturating_add(1);
                if fe >= right_s
                    && fe.saturating_sub(right_s).saturating_add(1) >= MIN_IDR_SPAN_LEN_U16
                {
                    next.push((right_s, fe));
                }
            }
        }
        fragments = next;
        if fragments.is_empty() {
            return;
        }
    }

    for (frag_s, frag_e) in fragments {
        if frag_e.saturating_sub(frag_s).saturating_add(1) < MIN_IDR_SPAN_LEN_U16 {
            continue;
        }
        insert_or_bridge_idr_fragment(spans, &exclusions, frag_s, frag_e, score);
    }
}

fn insert_or_bridge_idr_fragment(
    spans: &mut Vec<TopologySpanDto>,
    exclusions: &[(u16, u16)],
    frag_s: u16,
    frag_e: u16,
    score: f32,
) {
    for existing in spans
        .iter_mut()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
        if frag_s <= existing.end_pos.saturating_add(IDR_GAP_BRIDGE_RESIDUES + 1)
            && frag_e.saturating_add(IDR_GAP_BRIDGE_RESIDUES + 1) >= existing.start_pos
        {
            let merged_s = existing.start_pos.min(frag_s);
            let merged_e = existing.end_pos.max(frag_e);
            if !exclusions
                .iter()
                .any(|&(es, ee)| merged_s <= ee && merged_e >= es)
            {
                existing.start_pos = merged_s;
                existing.end_pos = merged_e;
                if score > existing.peak_score {
                    existing.peak_score = score;
                }
                return;
            }
        }
    }
    spans.push(TopologySpanDto {
        kind: TopologySpanKind::LowComplexityIdr,
        start_pos: frag_s,
        end_pos: frag_e,
        peak_score: score,
        oligomer_state: None,
        heptad_stutters: None,
    });
}

/// Closed classification of hard no-cut structural anchors during soluble folded-core cropping
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CoreAnchorKind {
    /// Canonical heptad coiled-coil oligomerization span (`[start_pos, end_pos]`).
    CoiledCoil = 1,
    /// Multi-knuckle structural metal-coordination cluster (`[max(1, s - 6), min(L, e + 6)]`).
    MetalCluster = 2,
    /// Verified 3D structural disulfide bridge (`[max(1, i - 2), min(L, j + 2)]`).
    DisulfideBridge = 3,
}

const _: () = assert!(std::mem::size_of::<Option<CoreAnchorKind>>() == 1);

/// 1-based inclusive `[start_pos, end_pos]` structural core anchor protected from terminal IDR cropping
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProtectedCoreAnchor {
    pub start_pos: u16,
    pub end_pos: u16,
    pub kind: CoreAnchorKind,
    core_start_pos: u16,
    core_end_pos: u16,
}

impl ProtectedCoreAnchor {
    /// Expands a multi-knuckle metal-chelation span `[start_pos, end_pos]` by a `±6 aa` structural cap.
    #[inline]
    #[must_use]
    pub const fn metal_cluster(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        let lo = if start_pos <= end_pos {
            start_pos
        } else {
            end_pos
        };
        let hi = if start_pos <= end_pos {
            end_pos
        } else {
            start_pos
        };
        let core_s = if lo < 1 {
            1
        } else if lo > seq_len {
            seq_len
        } else {
            lo
        };
        let core_e = if hi < 1 {
            1
        } else if hi > seq_len {
            seq_len
        } else {
            hi
        };
        let s = core_s.saturating_sub(6);
        let clamped_s = if s < 1 { 1 } else { s };
        let e = core_e.saturating_add(6);
        let clamped_e = if e > seq_len { seq_len } else { e };
        Self {
            start_pos: clamped_s,
            end_pos: clamped_e,
            kind: CoreAnchorKind::MetalCluster,
            core_start_pos: core_s,
            core_end_pos: core_e,
        }
    }

    /// Expands a 3D structural disulfide bridge `[res_i, res_j]` by a `±2 aa` structural cap.
    #[inline]
    #[must_use]
    pub const fn disulfide_bridge(res_i: u16, res_j: u16, seq_len: u16) -> Self {
        let lo = if res_i <= res_j { res_i } else { res_j };
        let hi = if res_i <= res_j { res_j } else { res_i };
        let core_s = if lo < 1 {
            1
        } else if lo > seq_len {
            seq_len
        } else {
            lo
        };
        let core_e = if hi < 1 {
            1
        } else if hi > seq_len {
            seq_len
        } else {
            hi
        };
        let s = core_s.saturating_sub(2);
        let clamped_s = if s < 1 { 1 } else { s };
        let e = core_e.saturating_add(2);
        let clamped_e = if e > seq_len { seq_len } else { e };
        Self {
            start_pos: clamped_s,
            end_pos: clamped_e,
            kind: CoreAnchorKind::DisulfideBridge,
            core_start_pos: core_s,
            core_end_pos: core_e,
        }
    }
}

fn collect_construct_topology_spans_and_anchors(
    residues: &[Residue],
    sp_end: u8,
    seq_len_u16: u16,
    explicit_anchors: &[ProtectedCoreAnchor],
) -> (Vec<TopologySpanDto>, Vec<ProtectedCoreAnchor>) {
    let mut spans = Vec::new();
    let seq_len = usize::from(seq_len_u16);
    if sp_end > 0 {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::SignalPeptide,
            start_pos: 1,
            end_pos: u16::from(sp_end),
            peak_score: f32::from(sp_end),
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
    let mature_start = usize::from(sp_end).min(seq_len);
    append_tm_topology_spans(residues, mature_start, seq_len, &mut spans);
    append_coiled_coil_topology_spans(residues, seq_len, &mut spans);
    trim_coiled_coil_terminal_pg_overhangs(residues, &mut spans);

    let soluble_anchors =
        filter_soluble_core_anchors(explicit_anchors, &spans, sp_end, seq_len_u16);
    let metal_idr_exclusions: Vec<(u16, u16)> = soluble_anchors
        .iter()
        .filter(|a| a.kind == CoreAnchorKind::MetalCluster)
        .map(|a| (a.start_pos, a.end_pos))
        .collect();

    append_seg_idr_topology_spans(
        residues,
        mature_start,
        seq_len,
        &metal_idr_exclusions,
        &mut spans,
    );
    append_idr_propensity_topology_spans(
        residues,
        mature_start,
        seq_len,
        &metal_idr_exclusions,
        &mut spans,
    );
    append_polar_sticker_idr_topology_spans(
        residues,
        mature_start,
        seq_len,
        &metal_idr_exclusions,
        &mut spans,
    );
    spans.sort_by_key(|s| (s.start_pos, s.end_pos, s.kind as u8));
    (spans, soluble_anchors)
}

fn segment_protected_bounds(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    seg_min: u16,
    seg_max: u16,
) -> Option<(u16, u16)> {
    let mut min_s = u16::MAX;
    let mut max_e = 0u16;
    for cc in topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
    {
        if cc.start_pos >= seg_min && cc.end_pos <= seg_max {
            min_s = min_s.min(cc.start_pos);
            max_e = max_e.max(cc.end_pos);
        }
    }
    for anchor in soluble_anchors {
        if anchor.start_pos >= seg_min && anchor.end_pos <= seg_max {
            min_s = min_s.min(anchor.start_pos);
            max_e = max_e.max(anchor.end_pos);
        }
    }
    (min_s <= max_e).then_some((min_s, max_e))
}

#[inline]
fn has_tm_in_range(topology_spans: &[TopologySpanDto], lo: u16, hi: u16) -> bool {
    lo <= hi
        && topology_spans.iter().any(|s| {
            s.kind == TopologySpanKind::TransmembraneHelix && s.start_pos <= hi && s.end_pos >= lo
        })
}

fn preserve_core_anchor_boundaries(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    seg_bounds: (u16, u16),
    start_pos: &mut u16,
    end_pos: &mut u16,
    rationale: &mut Vec<String>,
) {
    let (seg_min, seg_max) = seg_bounds;
    for cc in topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
    {
        if cc.start_pos < seg_min || cc.end_pos > seg_max {
            continue;
        }
        if *start_pos > cc.start_pos
            && *start_pos <= cc.end_pos
            && !has_tm_in_range(topology_spans, cc.start_pos, start_pos.saturating_sub(1))
        {
            *start_pos = cc.start_pos;
        }
        if *end_pos >= cc.start_pos
            && *end_pos < cc.end_pos
            && !has_tm_in_range(topology_spans, end_pos.saturating_add(1), cc.end_pos)
        {
            *end_pos = cc.end_pos;
        }
        if cc.start_pos >= *start_pos && cc.end_pos <= *end_pos {
            let olig = cc
                .oligomer_state
                .unwrap_or(CoiledCoilOligomerState::ParallelDimer)
                .as_str();
            let stutters = cc.heptad_stutters.unwrap_or(0);
            if stutters > 0 {
                rationale.push(format!(
                    "Retained intact coiled-coil heptad domain (aa {}..{}, {olig}, {stutters} heptad stutter shift(s))",
                    cc.start_pos, cc.end_pos
                ));
            } else {
                rationale.push(format!(
                    "Retained intact coiled-coil heptad domain (aa {}..{}, {olig})",
                    cc.start_pos, cc.end_pos
                ));
            }
        }
    }

    for anchor in soluble_anchors {
        if anchor.start_pos < seg_min || anchor.end_pos > seg_max {
            continue;
        }
        if *start_pos > anchor.start_pos
            && !has_tm_in_range(
                topology_spans,
                anchor.start_pos,
                start_pos.saturating_sub(1),
            )
        {
            *start_pos = anchor.start_pos;
        }
        if *end_pos < anchor.end_pos
            && !has_tm_in_range(topology_spans, end_pos.saturating_add(1), anchor.end_pos)
        {
            *end_pos = anchor.end_pos;
        }
        if anchor.kind == CoreAnchorKind::MetalCluster
            && anchor.start_pos >= *start_pos
            && anchor.end_pos <= *end_pos
        {
            rationale.push(format!(
                "Retained intact structural metal-coordination core (aa {}..{})",
                anchor.start_pos, anchor.end_pos
            ));
        }
    }
}

fn trim_n_terminal_overhangs(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    seg_bounds: &mut (u16, u16),
    crop_bounds: &mut (u16, u16),
    rationale: &mut Vec<String>,
) {
    const MIN_FOLDED_CORE_LEN: u16 = 30;
    const TERMINAL_TRIM_REACH: u16 = 15;

    let mut protected_bounds =
        segment_protected_bounds(topology_spans, soluble_anchors, seg_bounds.0, seg_bounds.1);
    let mut n_reach = TERMINAL_TRIM_REACH;
    while let Some(span) = topology_spans.iter().find(|s| {
        let trim_from = crop_bounds.0.max(s.start_pos);
        matches!(
            s.kind,
            TopologySpanKind::LowComplexityIdr | TopologySpanKind::TransmembraneHelix
        ) && s.start_pos <= crop_bounds.0.saturating_add(n_reach)
            && s.end_pos >= crop_bounds.0
            && (s.kind != TopologySpanKind::LowComplexityIdr
                || protected_bounds.is_none_or(|(min_s, _)| trim_from < min_s))
    }) {
        let trim_from = crop_bounds.0.max(span.start_pos);
        let mut trim_end = span.end_pos;
        if span.kind == TopologySpanKind::LowComplexityIdr
            && let Some((min_s, _)) = protected_bounds
        {
            trim_end = trim_end.min(min_s.saturating_sub(1));
        }
        if trim_end < trim_from {
            break;
        }
        let cand_start = trim_end.saturating_add(1);
        if crop_bounds.1.saturating_sub(cand_start).saturating_add(1) >= MIN_FOLDED_CORE_LEN {
            let label = match span.kind {
                TopologySpanKind::LowComplexityIdr => "N-terminal low-complexity IDR tail",
                TopologySpanKind::TransmembraneHelix => "N-terminal transmembrane anchor",
                _ => "N-terminal segment",
            };
            rationale.push(format!("Trimmed {label} (aa {trim_from}..{trim_end})"));
            crop_bounds.0 = cand_start;
            n_reach = 0;
            if span.kind == TopologySpanKind::TransmembraneHelix {
                seg_bounds.0 = cand_start;
                protected_bounds = segment_protected_bounds(
                    topology_spans,
                    soluble_anchors,
                    seg_bounds.0,
                    seg_bounds.1,
                );
            }
        } else {
            break;
        }
    }
}

fn trim_c_terminal_overhangs(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    seg_bounds: &mut (u16, u16),
    crop_bounds: &mut (u16, u16),
    rationale: &mut Vec<String>,
) {
    const MIN_FOLDED_CORE_LEN: u16 = 30;
    const TERMINAL_TRIM_REACH: u16 = 15;

    let mut protected_bounds =
        segment_protected_bounds(topology_spans, soluble_anchors, seg_bounds.0, seg_bounds.1);
    let mut c_reach = TERMINAL_TRIM_REACH;
    while let Some(span) = topology_spans.iter().rev().find(|s| {
        let trim_to = crop_bounds.1.min(s.end_pos);
        matches!(
            s.kind,
            TopologySpanKind::LowComplexityIdr | TopologySpanKind::TransmembraneHelix
        ) && s.end_pos.saturating_add(c_reach) >= crop_bounds.1
            && s.start_pos <= crop_bounds.1
            && s.start_pos > crop_bounds.0
            && (s.kind != TopologySpanKind::LowComplexityIdr
                || protected_bounds.is_none_or(|(_, max_e)| trim_to > max_e))
    }) {
        let trim_to = crop_bounds.1.min(span.end_pos);
        let mut trim_start = span.start_pos;
        if span.kind == TopologySpanKind::LowComplexityIdr
            && let Some((_, max_e)) = protected_bounds
        {
            trim_start = trim_start.max(max_e.saturating_add(1));
        }
        if trim_start > trim_to || trim_start <= crop_bounds.0 {
            break;
        }
        let cand_end = trim_start.saturating_sub(1);
        if cand_end.saturating_sub(crop_bounds.0).saturating_add(1) >= MIN_FOLDED_CORE_LEN {
            let label = match span.kind {
                TopologySpanKind::LowComplexityIdr => "C-terminal low-complexity IDR tail",
                TopologySpanKind::TransmembraneHelix => "C-terminal transmembrane anchor",
                _ => "C-terminal segment",
            };
            rationale.push(format!("Trimmed {label} (aa {trim_start}..{trim_to})"));
            crop_bounds.1 = cand_end;
            c_reach = 0;
            if span.kind == TopologySpanKind::TransmembraneHelix {
                seg_bounds.1 = cand_end;
                protected_bounds = segment_protected_bounds(
                    topology_spans,
                    soluble_anchors,
                    seg_bounds.0,
                    seg_bounds.1,
                );
            }
        } else {
            break;
        }
    }
}

fn apply_terminal_core_trims(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    start_pos: &mut u16,
    end_pos: &mut u16,
    rationale: &mut Vec<String>,
) {
    let mut seg_bounds = (*start_pos, *end_pos);
    let mut crop_bounds = (*start_pos, *end_pos);
    trim_n_terminal_overhangs(
        topology_spans,
        soluble_anchors,
        &mut seg_bounds,
        &mut crop_bounds,
        rationale,
    );
    trim_c_terminal_overhangs(
        topology_spans,
        soluble_anchors,
        &mut seg_bounds,
        &mut crop_bounds,
        rationale,
    );
    *start_pos = crop_bounds.0;
    *end_pos = crop_bounds.1;
    preserve_core_anchor_boundaries(
        topology_spans,
        soluble_anchors,
        seg_bounds,
        start_pos,
        end_pos,
        rationale,
    );
}

/// When one or more internal `TransmembraneHelix` spans remain inside `[*start_pos, *end_pos]`
/// after terminal trimming (e.g., Type-I single-pass receptors like `DAG1_HUMAN`), partitions
/// the range around internal TM spans, applies terminal IDR trimming to each non-TM segment,
/// and selects the longest contiguous soluble domain ($\ge 40\text{ aa}$, `INV-CROP-TM-PARTITION-1`).
fn partition_around_internal_tm_spans(
    topology_spans: &[TopologySpanDto],
    soluble_anchors: &[ProtectedCoreAnchor],
    seq_len: u16,
    start_pos: &mut u16,
    end_pos: &mut u16,
    rationale: &mut Vec<String>,
) {
    const MIN_PARTITIONED_ECTODOMAIN_LEN: u16 = 40;

    let internal_tms: Vec<&TopologySpanDto> = topology_spans
        .iter()
        .filter(|s| {
            s.kind == TopologySpanKind::TransmembraneHelix
                && s.start_pos <= *end_pos
                && s.end_pos >= *start_pos
        })
        .collect();
    if internal_tms.is_empty() {
        return;
    }

    let mut segments: Vec<(u16, u16)> = Vec::new();
    let mut cursor = *start_pos;
    for tm in &internal_tms {
        if tm.start_pos > cursor {
            segments.push((cursor, tm.start_pos.saturating_sub(1)));
        }
        cursor = tm.end_pos.saturating_add(1);
    }
    if cursor <= *end_pos {
        segments.push((cursor, *end_pos));
    }

    let mut best_seg: Option<(u16, u16, Vec<String>)> = None;
    for (mut seg_s, mut seg_e) in segments {
        if seg_e.saturating_sub(seg_s).saturating_add(1) < MIN_PARTITIONED_ECTODOMAIN_LEN {
            continue;
        }
        let mut seg_rat = Vec::new();
        apply_terminal_core_trims(
            topology_spans,
            soluble_anchors,
            &mut seg_s,
            &mut seg_e,
            &mut seg_rat,
        );
        let seg_len = seg_e.saturating_sub(seg_s).saturating_add(1);
        if seg_len >= MIN_PARTITIONED_ECTODOMAIN_LEN
            && best_seg
                .as_ref()
                .is_none_or(|(bs, be, _)| seg_len > be.saturating_sub(*bs).saturating_add(1))
        {
            best_seg = Some((seg_s, seg_e, seg_rat));
        }
    }

    if let Some((best_s, best_e, seg_rat)) = best_seg {
        let first_tm = internal_tms[0];
        rationale.push(format!(
            "Partitioned around internal transmembrane helix (aa {}..{}) to isolate primary soluble core (aa {best_s}..{best_e})",
            first_tm.start_pos, first_tm.end_pos
        ));
        rationale.extend(seg_rat);
        *start_pos = best_s;
        *end_pos = best_e;
    } else {
        *start_pos = 1;
        *end_pos = seq_len;
        rationale.clear();
        rationale.push(
            "Multi-pass or short transmembrane topology lacks a contiguous >= 40 aa soluble domain; use Membrane/Detergent intent"
                .to_owned(),
        );
    }
}

fn filter_soluble_core_anchors(
    explicit_anchors: &[ProtectedCoreAnchor],
    topology_spans: &[TopologySpanDto],
    sp_end: u8,
    seq_len: u16,
) -> Vec<ProtectedCoreAnchor> {
    let sp_end_u16 = u16::from(sp_end);
    let mut active = Vec::with_capacity(explicit_anchors.len());
    for anchor in explicit_anchors {
        let core_s = anchor.core_start_pos.max(1).min(seq_len);
        let core_e = anchor.core_end_pos.max(1).min(seq_len);
        if core_s > core_e || (sp_end_u16 > 0 && core_s <= sp_end_u16) {
            continue;
        }
        let mut comp_min = sp_end_u16.saturating_add(1).max(1);
        let mut comp_max = seq_len;
        let mut overlaps_tm = false;
        for tm in topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        {
            if core_s <= tm.end_pos && core_e >= tm.start_pos {
                overlaps_tm = true;
                break;
            }
            if tm.end_pos < core_s {
                comp_min = comp_min.max(tm.end_pos.saturating_add(1));
            } else if tm.start_pos > core_e {
                comp_max = comp_max.min(tm.start_pos.saturating_sub(1));
            }
        }
        if overlaps_tm || comp_min > comp_max {
            continue;
        }
        let clamped_s = anchor.start_pos.max(comp_min).min(core_s);
        let clamped_e = anchor.end_pos.min(comp_max).max(core_e);
        active.push(ProtectedCoreAnchor {
            start_pos: clamped_s,
            end_pos: clamped_e,
            kind: anchor.kind,
            core_start_pos: core_s,
            core_end_pos: core_e,
        });
    }
    active.sort_by_key(|a| (a.start_pos, a.end_pos, a.kind as u8));
    active.dedup_by_key(|a| (a.start_pos, a.end_pos, a.kind));
    active
}

/// Computes the deterministic 1-click soluble folded-core crop (`[recommended_start_pos, recommended_end_pos]`),
/// topology span intervals, and pH 7.4 isoelectric dead-zone risk with explicit structural core anchors
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence length is clamped to u16::MAX"
)]
pub fn compute_soluble_core_crop_with_anchors(
    residues: &[Residue],
    explicit_anchors: &[ProtectedCoreAnchor],
) -> SolubleCoreCropDto {
    const MIN_FOLDED_CORE_LEN: u16 = 30;

    let seq_len = residues.len().min(usize::from(u16::MAX)) as u16;
    if seq_len == 0 {
        return SolubleCoreCropDto {
            recommended_start_pos: 0,
            recommended_end_pos: 0,
            crop_applied: false,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            isoelectric_risk: IsoelectricRiskTier::Safe,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
        };
    }

    let comp = AaComposition::from_residues(residues);
    let pi = comp.isoelectric_point();
    let isoelectric_risk = IsoelectricRiskTier::from_pi(pi);
    let sp_cleave = signal_peptide_cleavage_pos(residues);
    let sp_end = sp_cleave.unwrap_or(0);
    let sp_end_u16 = u16::from(sp_end);

    let (topology_spans, soluble_anchors) =
        collect_construct_topology_spans_and_anchors(residues, sp_end, seq_len, explicit_anchors);

    let mut start_pos: u16 = 1;
    let mut end_pos: u16 = seq_len;
    let mut rationale = Vec::new();

    if sp_end > 0 {
        let cand_start = sp_end_u16.saturating_add(1);
        if end_pos.saturating_sub(cand_start).saturating_add(1) >= MIN_FOLDED_CORE_LEN {
            start_pos = cand_start;
            rationale.push(format!(
                "Trimmed N-terminal secretory signal peptide (aa 1..{sp_end})"
            ));
        }
    }

    apply_terminal_core_trims(
        &topology_spans,
        &soluble_anchors,
        &mut start_pos,
        &mut end_pos,
        &mut rationale,
    );
    partition_around_internal_tm_spans(
        &topology_spans,
        &soluble_anchors,
        seq_len,
        &mut start_pos,
        &mut end_pos,
        &mut rationale,
    );

    if isoelectric_risk == IsoelectricRiskTier::CytosolicDeadZone {
        rationale.push(format!(
            "Isoelectric point pI={pi:.2} falls inside cytosolic pH 7.4 dead-zone [6.90, 7.90]; consider solubility tag or buffer pH shift"
        ));
    }

    let trimmed_n = start_pos.saturating_sub(1);
    let trimmed_c = seq_len.saturating_sub(end_pos);
    let crop_applied = trimmed_n > 0 || trimmed_c > 0;

    SolubleCoreCropDto {
        recommended_start_pos: start_pos,
        recommended_end_pos: end_pos,
        crop_applied,
        trimmed_n_term_residues: trimmed_n,
        trimmed_c_term_residues: trimmed_c,
        signal_peptide_cleavage_pos: sp_cleave,
        isoelectric_risk,
        topology_spans,
        rationale,
    }
}

/// Computes the deterministic 1-click soluble folded-core crop (`[recommended_start_pos, recommended_end_pos]`),
/// topology span intervals, and pH 7.4 isoelectric dead-zone risk for an unpacked `residues` slice.
///
/// Automatically extracts 1D curated multi-knuckle structural metal-chelation core anchors via
/// [`crate::prosite::extract_curated_structural_metal_clusters`] (`INV-WAVE4-CORE-ANCHOR-UNION-1`),
/// ensuring 100% parity across Rust CLI, REST, MCP, and `wasm32-unknown-unknown` (`workbench-wasm`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence length is clamped to u16::MAX"
)]
pub fn compute_soluble_core_crop(residues: &[Residue]) -> SolubleCoreCropDto {
    let seq_len = residues.len().min(usize::from(u16::MAX)) as u16;
    if seq_len == 0 {
        return compute_soluble_core_crop_with_anchors(residues, &[]);
    }
    let anchors: Vec<ProtectedCoreAnchor> =
        crate::prosite::extract_curated_structural_metal_clusters(residues)
            .into_iter()
            .map(|span| ProtectedCoreAnchor::metal_cluster(span.start_pos, span.end_pos, seq_len))
            .collect();
    compute_soluble_core_crop_with_anchors(residues, &anchors)
}
