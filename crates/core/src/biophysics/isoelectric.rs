//! Isoelectric point (`pI`) Henderson-Hasselbalch cut-points and `RawSeqBiophys` quantization.

use super::{
    AaComposition, BIOPHYS_ZONE_U8_COLUMN_COUNT, C_TERM_PKA_COUNT, HESSA_CORE_EXTRA_MCAL,
    HESSA_LEN_CORR_FLOOR_MCAL, HESSA_MIN_DG_FLOOR_MCAL, HESSA_SHIFTED_FLOOR_32,
    HESSA_SHIFTED_FLOOR_OFFSET_MIN_MCAL, HESSA_TM_INIT_THRESHOLD_MCAL, HessaTmGate,
    KYTE_DOOLITTLE_TENTHS_32, LazyLock, N_TERM_PKA_COUNT, PKA_ARG, PKA_ASP, PKA_C_TERM_LUT,
    PKA_CYS, PKA_GLU, PKA_HIS, PKA_LYS, PKA_N_TERM_LUT, PKA_SEC, PKA_TYR, RawSeqBiophys,
    RawSeqEntry, Residue, TERMINAL_WATER_MASS_DA, c_term_pka_slot, max_hydropathy_window_19,
    n_term_pka_slot,
};
use crate::types::ClusterBiophysZone;

/// Precomputed Henderson-Hasselbalch cut-point evaluator at a fixed `pH = 14 * k / 4096`
/// supporting `ExPASy` Bjellqvist (1993, 1994) 9-class N-terminal and 3-class C-terminal `pKa`
/// (`112 B` per cut-point, `255 * 112 B = 28.56 KiB` L1d-resident `PI_QUANT_CUTPOINTS`).
///
/// Evaluates `comp.net_charge_at_ph(ph) > 0.0` in $O(1)$ without transcendental `powf` calls:
/// uses a fast 8-term FMA linear form when `|q_approx| > tol`, and falls back to the exact
/// precomputed IEEE-754 division expression when `|q_approx| <= tol` for 100% bit-exact boundary parity.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PiCutPoint {
    pub(super) w_k: f32,
    pub(super) w_r: f32,
    pub(super) w_h: f32,
    pub(super) w_d: f32,
    pub(super) w_e: f32,
    pub(super) w_u: f32,
    pub(super) w_c: f32,
    pub(super) w_y: f32,
    pub(super) p_n_term: [f32; N_TERM_PKA_COUNT],
    pub(super) q_c_term: [f32; C_TERM_PKA_COUNT],
    pub(super) d_k: f32,
    pub(super) d_r: f32,
    pub(super) d_h: f32,
    pub(super) d_d: f32,
    pub(super) d_e: f32,
    pub(super) d_u: f32,
    pub(super) d_c: f32,
    pub(super) d_y: f32,
}

const _: () = assert!(core::mem::size_of::<PiCutPoint>() == 112);

impl PiCutPoint {
    #[must_use]
    pub fn at_ph(ph: f32) -> Self {
        let p_n_term =
            core::array::from_fn(|i| 1.0 / (1.0 + 10.0_f32.powf(ph - PKA_N_TERM_LUT[i])));
        let q_c_term =
            core::array::from_fn(|j| 1.0 / (1.0 + 10.0_f32.powf(PKA_C_TERM_LUT[j] - ph)));
        let d_k = 1.0 + 10.0_f32.powf(ph - PKA_LYS);
        let d_r = 1.0 + 10.0_f32.powf(ph - PKA_ARG);
        let d_h = 1.0 + 10.0_f32.powf(ph - PKA_HIS);
        let d_d = 1.0 + 10.0_f32.powf(PKA_ASP - ph);
        let d_e = 1.0 + 10.0_f32.powf(PKA_GLU - ph);
        let d_u = 1.0 + 10.0_f32.powf(PKA_SEC - ph);
        let d_c = 1.0 + 10.0_f32.powf(PKA_CYS - ph);
        let d_y = 1.0 + 10.0_f32.powf(PKA_TYR - ph);
        Self {
            w_k: 1.0 / d_k,
            w_r: 1.0 / d_r,
            w_h: 1.0 / d_h,
            w_d: -1.0 / d_d,
            w_e: -1.0 / d_e,
            w_u: -1.0 / d_u,
            w_c: -1.0 / d_c,
            w_y: -1.0 / d_y,
            p_n_term,
            q_c_term,
            d_k,
            d_r,
            d_h,
            d_d,
            d_e,
            d_u,
            d_c,
            d_y,
        }
    }

    /// Returns `true` iff `comp.net_charge_at_ph(ph) > 0.0` (assuming `comp.total_len() > 0`).
    #[inline]
    #[must_use]
    pub fn is_net_charge_positive(&self, comp: &AaComposition) -> bool {
        self.is_net_charge_positive_counts(IonizableCountsF32::from_composition(comp))
    }

    #[inline]
    pub(super) fn is_net_charge_positive_counts(&self, ion: IonizableCountsF32) -> bool {
        let p_n = self.p_n_term[usize::from(ion.n_slot.min(8))];
        let q_c = self.q_c_term[usize::from(ion.c_slot.min(2))];
        // Pairwise reduction breaks the 8-deep serial FP dependency chain so dual FMA ports overlap;
        // any result within `[-tol, +tol]` falls through to the exact IEEE-754 division path below.
        let s0 = (p_n - q_c) + ion.n_k * self.w_k;
        let s1 = ion.n_r * self.w_r + ion.n_h * self.w_h;
        let s2 = ion.n_d * self.w_d + ion.n_e * self.w_e;
        let s3 = ion.n_u * self.w_u + ion.n_c * self.w_c;
        let q_approx = ((s0 + s1) + (s2 + s3)) + ion.n_y * self.w_y;
        if q_approx > ion.tol {
            return true;
        }
        if q_approx < -ion.tol {
            return false;
        }
        let pos = p_n + ion.n_k / self.d_k + ion.n_r / self.d_r + ion.n_h / self.d_h;
        let neg = q_c
            + ion.n_d / self.d_d
            + ion.n_e / self.d_e
            + ion.n_u / self.d_u
            + ion.n_c / self.d_c
            + ion.n_y / self.d_y;
        (pos - neg) > 0.0
    }
}

/// Pre-converted `f32` ionizable residue counts, hoisted terminal `pKa` slots, and
/// numerical tolerance hoisted out of `LinearPiPredicate` and `PI_QUANT_CUTPOINTS` scans.
#[derive(Copy, Clone, Debug)]
pub(super) struct IonizableCountsF32 {
    pub(super) n_slot: u8,
    pub(super) c_slot: u8,
    pub(super) n_k: f32,
    pub(super) n_r: f32,
    pub(super) n_h: f32,
    pub(super) n_d: f32,
    pub(super) n_e: f32,
    pub(super) n_u: f32,
    pub(super) n_c: f32,
    pub(super) n_y: f32,
    pub(super) tol: f32,
}

impl IonizableCountsF32 {
    #[inline]
    pub(super) fn from_composition(comp: &AaComposition) -> Self {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "n_term_pka_slot returns 0..=8 and c_term_pka_slot returns 0..=2, both fit in u8"
        )]
        let (n_slot, c_slot) = (
            n_term_pka_slot(comp.n_term) as u8,
            c_term_pka_slot(comp.c_term) as u8,
        );
        let n_k = f32::from(comp.counts[Residue::K.as_usize()]);
        let n_r = f32::from(comp.counts[Residue::R.as_usize()]);
        let n_h = f32::from(comp.counts[Residue::H.as_usize()]);
        let n_d = f32::from(comp.counts[Residue::D.as_usize()]);
        let n_e = f32::from(comp.counts[Residue::E.as_usize()]);
        let n_u = f32::from(comp.sec_count);
        let n_c = f32::from(comp.counts[Residue::C.as_usize()]);
        let n_y = f32::from(comp.counts[Residue::Y.as_usize()]);
        let n_ion = n_k + n_r + n_h + n_d + n_e + n_u + n_c + n_y;
        let tol = 1e-4_f32.max(n_ion * 1e-5);
        Self {
            n_slot,
            c_slot,
            n_k,
            n_r,
            n_h,
            n_d,
            n_e,
            n_u,
            n_c,
            n_y,
            tol,
        }
    }
}

/// Contiguous interval `[k_min, k_max]` of 12-step bisection bins on $[0.0, 14.0]$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct PiBinInterval {
    /// Present when `k_min > 0`: requires `net_charge_at_ph(c_{k_min}) > 0.0`.
    pub(super) lower_cut: Option<PiCutPoint>,
    /// Present when `k_max < 4095`: requires `!(net_charge_at_ph(c_{k_max + 1}) > 0.0)`.
    pub(super) upper_cut: Option<PiCutPoint>,
}

impl PiBinInterval {
    #[inline]
    pub(super) fn matches_non_empty_counts(&self, ion: IonizableCountsF32) -> bool {
        if let Some(ref lo) = self.lower_cut
            && !lo.is_net_charge_positive_counts(ion)
        {
            return false;
        }
        if let Some(ref hi) = self.upper_cut
            && hi.is_net_charge_positive_counts(ion)
        {
            return false;
        }
        true
    }
}

/// Zero-`powf` evaluator for any predicate over `AaComposition::isoelectric_point()` (`INV-PI-MONOTONIC-EQUIVALENCE`).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearPiPredicate {
    pub(super) matches_empty_seq: bool,
    pub(super) intervals: Vec<PiBinInterval>,
    pub(super) all_non_empty_match: bool,
}

impl LinearPiPredicate {
    /// Compiles any boolean predicate `pred(pi)` over the 4,096 discrete 12-step bisection midpoints
    /// `m_k = 14 * (2k + 1) / 8192` (`k in 0..4096`) into a [`LinearPiPredicate`].
    #[must_use]
    pub fn from_predicate<F>(mut pred: F) -> Self
    where
        F: FnMut(f32) -> bool,
    {
        const NUM_BINS: u16 = 4096;
        let matches_empty_seq = pred(7.0);
        let mut intervals = Vec::new();
        let mut cur_start: Option<u16> = None;

        for k in 0..NUM_BINS {
            let mid_ph = (14.0 * f32::from(2 * k + 1)) / 8192.0;
            if pred(mid_ph) {
                if cur_start.is_none() {
                    cur_start = Some(k);
                }
            } else if let Some(k_min) = cur_start.take() {
                let k_max = k - 1;
                intervals.push(Self::build_interval(k_min, k_max));
            }
        }
        let mut all_non_empty_match = false;
        if let Some(k_min) = cur_start {
            let k_max = NUM_BINS - 1;
            if k_min == 0 {
                all_non_empty_match = true;
            }
            intervals.push(Self::build_interval(k_min, k_max));
        }

        Self {
            matches_empty_seq,
            intervals,
            all_non_empty_match,
        }
    }

    pub(super) fn build_interval(k_min: u16, k_max: u16) -> PiBinInterval {
        let lower_cut = (k_min > 0).then(|| {
            let cut_ph = (14.0 * f32::from(k_min)) / 4096.0;
            PiCutPoint::at_ph(cut_ph)
        });
        let upper_cut = (k_max < 4095).then(|| {
            let cut_ph = (14.0 * f32::from(k_max + 1)) / 4096.0;
            PiCutPoint::at_ph(cut_ph)
        });
        PiBinInterval {
            lower_cut,
            upper_cut,
        }
    }

    /// Returns `true` if no sequence (empty or non-empty) can ever satisfy this `pI` predicate.
    #[inline]
    #[must_use]
    pub fn is_always_false(&self) -> bool {
        !self.matches_empty_seq && self.intervals.is_empty()
    }

    /// Returns `true` if every sequence (empty and non-empty) satisfies this `pI` predicate.
    #[inline]
    #[must_use]
    pub const fn is_always_true(&self) -> bool {
        self.matches_empty_seq && self.all_non_empty_match
    }

    /// Evaluates the compiled `pI` predicate on `comp` with zero `powf` calls (`100%` bit-exact with `pred(comp.isoelectric_point())`).
    #[inline]
    #[must_use]
    pub fn matches(&self, comp: &AaComposition) -> bool {
        if comp.total_len() == 0 {
            return self.matches_empty_seq;
        }
        if self.all_non_empty_match {
            return true;
        }
        let ion = IonizableCountsF32::from_composition(comp);
        for iv in &self.intervals {
            if iv.matches_non_empty_counts(ion) {
                return true;
            }
        }
        false
    }
}

/// Precomputed 255 cut-points `pH = 2.025 + 0.05 * q` (`q in 0..255`) for 8-step binary search
/// quantization of `pi_q: u8` (`0..=255`, representing `2.00 + 0.05 * pi_q`) with zero runtime `powf` calls.
static PI_QUANT_CUTPOINTS: LazyLock<[PiCutPoint; 255]> = LazyLock::new(|| {
    core::array::from_fn(|q| {
        let cut_ph = 2.025 + 0.05 * (q as f32);
        PiCutPoint::at_ph(cut_ph)
    })
});

/// Quantizes the Bjellqvist isoelectric point (`pI`) of `comp` at `total_len` into `0..=255`
/// (`2.00 + 0.05 * pi_q`) via the canonical 8-step `PI_QUANT_CUTPOINTS` binary search.
#[inline]
#[must_use]
pub fn quantize_pi_q_with_total(comp: &AaComposition, total_len: u32) -> u8 {
    if total_len == 0 {
        return 100; // 2.00 + 0.05 * 100 = 7.00
    }
    let ion = IonizableCountsF32::from_composition(comp);
    let cutpoints = &*PI_QUANT_CUTPOINTS;
    let mut lo = 0usize;
    let mut hi = 255usize;
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if cutpoints[mid].is_net_charge_positive_counts(ion) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded to 0..=255 by binary search"
    )]
    {
        lo as u8
    }
}

/// Cohesive single-pass composition, 19-aa hydropathy, and sound Hessa TM pre-gate scan output.
#[derive(Copy, Clone, Debug)]
pub(super) struct CompositionHydroScan {
    pub(super) comp: AaComposition,
    pub(super) canon_len: u32,
    pub(super) max_hydro_19: f32,
    pub(super) tm_gate: HessaTmGate,
}

#[inline]
fn scan_composition_short_le19(residues: &[Residue]) -> CompositionHydroScan {
    let mut bins = [0u16; 32];
    let mut window_sum = 0i32;
    let mut hessa_floor_sum = 0i32;
    for (pos, &r) in residues.iter().enumerate() {
        let idx = r.as_usize() & 0x1F;
        bins[idx] += 1;
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        hessa_floor_sum += i32::from(HESSA_MIN_DG_FLOOR_MCAL[idx]);
        if (5..14).contains(&pos) {
            hessa_floor_sum += i32::from(HESSA_CORE_EXTRA_MCAL[idx]);
        }
    }
    let sec_count = bins[Residue::U.as_usize()];
    let pyl_count = bins[Residue::O.as_usize()];
    let non_canonical = bins[20] + bins[21] + bins[22] + bins[25];
    #[expect(
        clippy::cast_possible_truncation,
        reason = "residues.len() <= 19 fits in u32"
    )]
    let canon_len = (residues.len() as u32)
        - u32::from(sec_count)
        - u32::from(pyl_count)
        - u32::from(non_canonical);
    let mut counts = [0u16; 20];
    counts.copy_from_slice(&bins[..20]);
    let max_hydro_19 = if residues.is_empty() {
        0.0
    } else {
        (window_sum as f32) / ((residues.len() * 10) as f32)
    };
    let tm_gate = if residues.len() == 19
        && hessa_floor_sum + HESSA_LEN_CORR_FLOOR_MCAL[0] <= HESSA_TM_INIT_THRESHOLD_MCAL
    {
        HessaTmGate::MayHaveTm
    } else {
        HessaTmGate::ProvenAbsent
    };
    CompositionHydroScan {
        comp: AaComposition {
            counts,
            sec_count,
            pyl_count,
            non_canonical,
            n_term: residues.first().copied(),
            c_term: residues.last().copied(),
        },
        canon_len,
        max_hydro_19,
        tm_gate,
    }
}

/// Scans `residues` in a single pass to populate `(AaComposition, canon_len, max_hydro_19)` and
/// a zero-FN [`HessaTmGate`] using a branchless 32-bin stack histogram (`r.as_usize() & 0x1F`),
/// a zero-bounds-check `tail.iter().zip(residues)` 19-residue Kyte-Doolittle window, and a
/// 4-register shifted-floor Hessa lower bound across all `19..=23`-aa windows (`INV-RM125-4`).
#[inline]
pub(super) fn scan_composition_hydro_and_tm_gate(residues: &[Residue]) -> CompositionHydroScan {
    if residues.len() >= usize::from(u16::MAX) {
        let comp = AaComposition::from_residues(residues);
        let canon_len = comp.canonical_len();
        let max_hydro_19 = max_hydropathy_window_19(residues);
        return CompositionHydroScan {
            comp,
            canon_len,
            max_hydro_19,
            tm_gate: HessaTmGate::MayHaveTm,
        };
    }
    if residues.len() <= 19 {
        return scan_composition_short_le19(residues);
    }

    let mut bins = [0u16; 32];
    let mut window_sum = 0i32;
    let (head, tail) = residues.split_at(19);
    let mut q_in = 0i32;
    let mut core9 = 0i32;
    for (pos, &r) in head.iter().enumerate() {
        let idx = r.as_usize() & 0x1F;
        bins[idx] += 1;
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        q_in += i32::from(HESSA_SHIFTED_FLOOR_32[idx]);
        if (5..14).contains(&pos) {
            core9 += i32::from(HESSA_CORE_EXTRA_MCAL[idx]);
        }
    }
    let mut max_sum_19 = window_sum;
    let mut q_out = 0i32;
    let mut q1 = i32::MIN;
    let mut q2 = i32::MIN;
    let mut q3 = i32::MIN;
    let mut min_shifted_diff = q_in + core9;
    let core_in_slice = &residues[14..];
    let core_out_slice = &residues[5..];
    for (((&r_in, &r_out), &r_cin), &r_cout) in tail
        .iter()
        .zip(residues)
        .zip(core_in_slice)
        .zip(core_out_slice)
    {
        let in_idx = r_in.as_usize() & 0x1F;
        let out_idx = r_out.as_usize() & 0x1F;
        bins[in_idx] += 1;
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
        if window_sum > max_sum_19 {
            max_sum_19 = window_sum;
        }
        let q4 = q3;
        q3 = q2;
        q2 = q1;
        q1 = q_out;
        q_out += i32::from(HESSA_SHIFTED_FLOOR_32[out_idx]);
        q_in += i32::from(HESSA_SHIFTED_FLOOR_32[in_idx]);
        core9 += i32::from(HESSA_CORE_EXTRA_MCAL[r_cin.as_usize() & 0x1F])
            - i32::from(HESSA_CORE_EXTRA_MCAL[r_cout.as_usize() & 0x1F]);
        let max_q_start = q_out.max(q1).max(q2).max(q3).max(q4);
        let diff = (q_in - max_q_start) + core9;
        if diff < min_shifted_diff {
            min_shifted_diff = diff;
        }
    }
    let comp = AaComposition::from_bins_with_termini(
        &bins,
        residues.first().copied(),
        residues.last().copied(),
    );
    #[expect(
        clippy::cast_possible_truncation,
        reason = "residues.len() < u16::MAX fits in u32"
    )]
    let canon_len = (residues.len() as u32)
        - u32::from(comp.sec_count)
        - u32::from(comp.pyl_count)
        - u32::from(comp.non_canonical);
    let max_hydro_19 = (max_sum_19 as f32) / 190.0;
    let tm_gate =
        if min_shifted_diff <= HESSA_TM_INIT_THRESHOLD_MCAL - HESSA_SHIFTED_FLOOR_OFFSET_MIN_MCAL {
            HessaTmGate::MayHaveTm
        } else {
            HessaTmGate::ProvenAbsent
        };
    CompositionHydroScan {
        comp,
        canon_len,
        max_hydro_19,
        tm_gate,
    }
}

/// Scans `residues` to populate `(AaComposition, canon_len, max_hydro_19)` via
/// [`scan_composition_hydro_and_tm_gate`].
#[cfg(test)]
#[inline]
pub(super) fn scan_composition_and_hydro_w19(residues: &[Residue]) -> (AaComposition, u32, f32) {
    let scan = scan_composition_hydro_and_tm_gate(residues);
    (scan.comp, scan.canon_len, scan.max_hydro_19)
}

/// Quantizes a Kyte-Doolittle hydropathy value (`GRAVY` or `MaxHydropathyWindow19`) into a
/// sign-preserving `i8` (`round(val * 25.0)` clamped to `-127..=127`, with non-zero inputs mapped to `!= 0`).
#[inline]
#[must_use]
pub fn quantize_hydropathy_i8(val: f32) -> i8 {
    quantize_i8_sign_preserving(val, 25.0)
}

/// Quantizes a whole-protein pH 7.4 net electrostatic charge into a sign-preserving `i8`
/// (`round(charge * 2.0)` clamped to `-127..=127`, matching `RawSeqBiophys::charge_q`).
#[inline]
#[must_use]
pub fn quantize_net_charge_ph74_i8(comp: &AaComposition, total_len: u32) -> i8 {
    quantize_i8_sign_preserving(comp.net_charge_ph74_with_total(total_len), 2.0)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped to -127..=127 before converting to i8"
)]
pub(super) fn quantize_i8_sign_preserving(val: f32, scale: f32) -> i8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let prod = f64::from(val * scale);
    let q = if prod >= 0.0 {
        (prod + 0.5).min(127.0) as i32
    } else {
        (prod - 0.5).max(-127.0) as i32
    };
    if q == 0 {
        if val < 0.0 { -1 } else { 1 }
    } else {
        q as i8
    }
}

/// Sign-preserving `u8` quantizer (`round(val * scale)` clamped to `1..=max_q` when `val > 0.0`, `0` otherwise).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 1..=max_q (<= 255) before converting to u8"
)]
pub fn quantize_u8_sign_preserving(val: f32, scale: f32, max_q: u8) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let prod = f64::from(val * scale);
    let max_f = f64::from(max_q);
    (prod + 0.5).clamp(1.0, max_f) as u8
}

/// Computes the quantized cluster centroid mean residue mass `mean_res_mass_q: u8`
/// (`round(((centroid_mw - 18.01528) / centroid_len - 57.0) * 1.95)` clamped to `0..=255`).
#[inline]
#[must_use]
pub fn quantize_centroid_mean_res_mass(centroid: &[Residue]) -> u8 {
    if centroid.is_empty() {
        return 103; // ~110 Da default
    }
    let comp = AaComposition::from_residues(centroid);
    let tot = comp.total_len();
    if tot == 0 {
        return 103;
    }
    let mean_mass = ((comp.molecular_weight_da() - TERMINAL_WATER_MASS_DA) / (tot as f32))
        .clamp(57.0, 187.769_23);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0.0, 255.0] before converting to u8"
    )]
    {
        (f64::from((mean_mass - 57.0) * 1.95) + 0.5).clamp(0.0, 255.0) as u8
    }
}

/// Compile-time lookup table mapping `mean_res_mass_q: u8` (`0..=255`) to
/// `57.0 + (f32::from(mean_res_mass_q) / 1.95)` (`INV-BIOPHYS-MW-LUT-ROUND-13`).
pub(super) const MEAN_RES_MASS_DA_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut q = 0usize;
    while q < 256 {
        {
            table[q] = 57.0 + ((q as f32) / 1.95);
        }
        q += 1;
    }
    table
};

/// Computes a member's quantized molecular weight in deca-Daltons (`10 Da` units, `0..=65535`)
/// from its `seq_len` and its cluster's `mean_res_mass_q` (`INV-BIOPHYS-MW-LUT-ROUND-13`).
#[inline]
#[must_use]
pub const fn member_mw_deca_da(seq_len: u16, mean_res_mass_q: u8) -> u16 {
    if seq_len == 0 {
        return 0;
    }
    let mean_mass = MEAN_RES_MASS_DA_LUT[mean_res_mass_q as usize];
    let mw = TERMINAL_WATER_MASS_DA + (seq_len as f32) * mean_mass;
    let deca_da = mw * 0.1;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "deca_da >= 0.0 and Rust float-to-u16 cast saturates to 0..=65535"
    )]
    {
        ((deca_da as f64) + 0.5) as u16
    }
}

/// Computes a member's quantized residue percentage (`0.5%` steps, `0..=200`) from an exact
/// unclamped `u16` residue `count` (e.g., hydrated from `PVOVF1`) and `seq_len`.
#[inline]
#[must_use]
pub fn member_pct_q_exact(count: u16, seq_len: u16) -> u8 {
    if count == 0 || seq_len == 0 {
        return 0;
    }
    let pct = (f32::from(count) * 100.0) / f32::from(seq_len);
    quantize_u8_sign_preserving(pct, 2.0, 200)
}

/// Computes a member's quantized Cysteine percentage (`0.5%` steps, `0..=200`) from its
/// `RawSeqBiophys.cys` count and `seq_len`.
#[inline]
#[must_use]
pub fn member_cys_pct_q(cys: u8, seq_len: u16) -> u8 {
    member_pct_q_exact(u16::from(cys), seq_len)
}

/// Computes a member's quantized Proline percentage (`0.5%` steps, `0..=200`) from its
/// `RawSeqBiophys.pro` count and `seq_len`.
#[inline]
#[must_use]
pub fn member_pro_pct_q(pro: u8, seq_len: u16) -> u8 {
    member_cys_pct_q(pro, seq_len)
}

/// Recovers sound `(min_seq_len, max_seq_len)` cluster bounds in $O(1)$ by inverting
/// [`member_mw_deca_da`] from `min_mw_deca_da`, `max_mw_deca_da`, and `mean_res_mass_q`.
///
/// Because `MEAN_RES_MASS_DA_LUT[q] >= 57.0 Da`, each residue adds $\ge 5.7\text{ deca-Da}$,
/// making `member_mw_deca_da(seq_len, mean_res_mass_q)` strictly injective up to `u16::MAX` saturation.
#[inline]
#[must_use]
pub fn cluster_seq_len_bounds_from_mw(
    min_mw_deca_da: u16,
    max_mw_deca_da: u16,
    mean_res_mass_q: u8,
) -> (u16, u16) {
    let mean_mass = MEAN_RES_MASS_DA_LUT[mean_res_mass_q as usize];
    let min_len = if min_mw_deca_da == 0 {
        0
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative ratio clamped to [1.0, 65535.0] before casting to u16"
        )]
        let approx = (((f32::from(min_mw_deca_da) * 10.0 - TERMINAL_WATER_MASS_DA).max(0.0)
            / mean_mass)
            .round()
            .clamp(1.0, 65535.0)) as u16;
        if member_mw_deca_da(approx, mean_res_mass_q) == min_mw_deca_da {
            approx
        } else {
            approx.saturating_sub(1).max(1)
        }
    };
    let max_len = if mw_deca_exact(max_mw_deca_da).is_none() {
        u16::MAX
    } else if max_mw_deca_da == 0 {
        0
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative ratio clamped to [1.0, 65535.0] before casting to u16"
        )]
        let approx = (((f32::from(max_mw_deca_da) * 10.0 - TERMINAL_WATER_MASS_DA).max(0.0)
            / mean_mass)
            .round()
            .clamp(1.0, 65535.0)) as u16;
        if member_mw_deca_da(approx, mean_res_mass_q) == max_mw_deca_da {
            approx
        } else {
            approx.saturating_add(1)
        }
    };
    (min_len, max_len.max(min_len))
}

/// Computes sound `(min_pro_pct_q, max_pro_pct_q)` bounds (`0..=200`) for a cluster in $O(1)$
/// from its `min_pro`, `max_pro`, `min_mw_deca_da`, `max_mw_deca_da`, and `mean_res_mass_q`.
#[inline]
#[must_use]
pub fn cluster_pro_pct_q_bounds(
    min_pro: u8,
    max_pro: u8,
    min_mw_deca_da: u16,
    max_mw_deca_da: u16,
    mean_res_mass_q: u8,
) -> (u8, u8) {
    if min_pro > max_pro || min_mw_deca_da > max_mw_deca_da {
        return (200, 0);
    }
    let (min_len, max_len) =
        cluster_seq_len_bounds_from_mw(min_mw_deca_da, max_mw_deca_da, mean_res_mass_q);
    let lo_pct_q = if min_pro == 0 || max_len == 0 {
        0
    } else {
        member_pro_pct_q(min_pro, max_len)
    };
    let hi_pct_q = if max_pro == 0 {
        0
    } else if max_pro == BIOPHYS_COUNT_SENTINEL_U8 || min_len == 0 {
        200
    } else {
        member_pro_pct_q(max_pro, min_len)
    };
    (lo_pct_q, hi_pct_q.max(lo_pct_q))
}

/// Saturation sentinel (`255`) for `u8` residue count columns (`RawSeqBiophys::{cys, pro, trp_tyr}`).
pub const BIOPHYS_COUNT_SENTINEL_U8: u8 = u8::MAX;

/// Saturation sentinel (`255`) for `RawSeqBiophys::a280_q` (`>= 5.10`, `A280 * 50`).
pub const BIOPHYS_A280_SENTINEL_U8: u8 = u8::MAX;

/// Saturation sentinel (`65_535`) for deca-Dalton molecular weight (`member_mw_deca_da`, `>= 655_350 Da`).
pub const BIOPHYS_MW_SENTINEL_U16: u16 = u16::MAX;

/// Absolute saturation sentinel (`127`) for `RawSeqBiophys::charge_q` (`|charge_q| >= 127`).
pub const BIOPHYS_CHARGE_ABS_SENTINEL_U8: u8 = 127;

/// Returns `Some(mw_deca_da)` when `mw_deca_da` is exact (below [`BIOPHYS_MW_SENTINEL_U16`]),
/// or `None` when saturated and requiring overflow lookup.
#[inline]
#[must_use]
pub const fn mw_deca_exact(mw_deca_da: u16) -> Option<u16> {
    if mw_deca_da == BIOPHYS_MW_SENTINEL_U16 {
        None
    } else {
        Some(mw_deca_da)
    }
}

impl RawSeqBiophys {
    /// Returns `true` iff bit 7 (`has_signal_peptide`) of `topology_q` is set.
    #[inline]
    #[must_use]
    pub const fn has_signal_peptide(self) -> bool {
        crate::types::unpack_topology_sp(self.topology_q)
    }

    /// Returns `Some(cys)` when exact (`< BIOPHYS_COUNT_SENTINEL_U8`), or `None` when saturated.
    #[inline]
    #[must_use]
    pub const fn cys_exact(self) -> Option<u8> {
        if self.cys == BIOPHYS_COUNT_SENTINEL_U8 {
            None
        } else {
            Some(self.cys)
        }
    }

    /// Returns `Some(pro)` when exact (`< BIOPHYS_COUNT_SENTINEL_U8`), or `None` when saturated.
    #[inline]
    #[must_use]
    pub const fn pro_exact(self) -> Option<u8> {
        if self.pro == BIOPHYS_COUNT_SENTINEL_U8 {
            None
        } else {
            Some(self.pro)
        }
    }

    /// Returns `Some(trp_tyr)` when exact (`< BIOPHYS_COUNT_SENTINEL_U8`), or `None` when saturated.
    #[inline]
    #[must_use]
    pub const fn trp_tyr_exact(self) -> Option<u8> {
        if self.trp_tyr == BIOPHYS_COUNT_SENTINEL_U8 {
            None
        } else {
            Some(self.trp_tyr)
        }
    }

    /// Returns `Some(a280_q)` when exact (`< BIOPHYS_A280_SENTINEL_U8`), or `None` when saturated.
    #[inline]
    #[must_use]
    pub const fn a280_q_exact(self) -> Option<u8> {
        if self.a280_q == BIOPHYS_A280_SENTINEL_U8 {
            None
        } else {
            Some(self.a280_q)
        }
    }

    /// Returns `true` iff `self.cys` hit its saturation sentinel (`BIOPHYS_COUNT_SENTINEL_U8`).
    #[inline]
    #[must_use]
    pub const fn is_cys_saturated(self) -> bool {
        self.cys_exact().is_none()
    }

    /// Returns `true` iff `self.pro` hit its saturation sentinel (`BIOPHYS_COUNT_SENTINEL_U8`).
    #[inline]
    #[must_use]
    pub const fn is_pro_saturated(self) -> bool {
        self.pro_exact().is_none()
    }

    /// Returns `true` iff `self.trp_tyr` hit its saturation sentinel (`BIOPHYS_COUNT_SENTINEL_U8`).
    #[inline]
    #[must_use]
    pub const fn is_trp_tyr_saturated(self) -> bool {
        self.trp_tyr_exact().is_none()
    }

    /// Returns `true` iff `self.a280_q` hit its saturation sentinel (`BIOPHYS_A280_SENTINEL_U8`).
    #[inline]
    #[must_use]
    pub const fn is_a280_saturated(self) -> bool {
        self.a280_q_exact().is_none()
    }

    /// Returns `true` iff `self.charge_q` hit its saturation sentinel (`|charge_q| >= 127`).
    #[inline]
    #[must_use]
    pub const fn is_charge_saturated(self) -> bool {
        self.charge_q.unsigned_abs() >= BIOPHYS_CHARGE_ABS_SENTINEL_U8
    }

    /// Returns `true` iff any of the 8 per-sequence quantized columns (`cys`, `pro`, `trp_tyr`,
    /// `longest_idr`, `a280_q`, `tm_helices`, `coiled_coils`, `charge_q`) hit its saturation sentinel.
    #[inline]
    #[must_use]
    pub const fn has_any_overflow_sentinel(self) -> bool {
        self.is_cys_saturated()
            || self.is_pro_saturated()
            || self.is_trp_tyr_saturated()
            || self.longest_idr == crate::types::TOPOLOGY_IDR_SENTINEL
            || self.is_a280_saturated()
            || crate::types::unpack_topology_tm(self.topology_q)
                == crate::types::TOPOLOGY_TM_SENTINEL
            || crate::types::unpack_topology_cc(self.topology_q)
                == crate::types::TOPOLOGY_CC_SENTINEL
            || self.is_charge_saturated()
    }

    /// Computes the 14-byte [`RawSeqBiophys`] record from a [`crate::types::PolypeptideSlice`]
    /// carrying explicit [`crate::types::SequenceTermini`] provenance (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`):
    /// runs von Heijne `signal_peptide_cleavage_pos` excision **iff** `slice.termini().has_intact_n_term()`.
    #[must_use]
    pub fn from_polypeptide(slice: crate::types::PolypeptideSlice<'_>) -> Self {
        Self::from_polypeptide_with_sp_override(slice, super::SignalPeptideOverride::Predicted)
    }

    /// Computes `(RawSeqBiophys, Option<SeqBiophysOverflow>)` in a single pass with default
    /// predicted signal peptide mode (`INV-OVF-SINGLE-PASS-CAPTURE-2`).
    #[must_use]
    pub fn from_polypeptide_with_overflow(
        slice: crate::types::PolypeptideSlice<'_>,
    ) -> (Self, Option<super::SeqBiophysOverflow>) {
        Self::from_polypeptide_with_sp_override_and_overflow(
            slice,
            super::SignalPeptideOverride::Predicted,
        )
    }

    /// Computes the 14-byte [`RawSeqBiophys`] record from a [`crate::types::PolypeptideSlice`]
    /// honoring an explicit [`super::SignalPeptideOverride`] (used by curated Swiss-Prot `FT SIGNAL`
    /// ingestion). Evaluates Hessa et al. (2007) $\Delta G_{\text{app}}$ TM helices directly without
    /// coupling to the Kyte-Doolittle `max_hydro_19 >= 1.60` heuristic.
    #[must_use]
    pub fn from_polypeptide_with_sp_override(
        slice: crate::types::PolypeptideSlice<'_>,
        sp_override: super::SignalPeptideOverride,
    ) -> Self {
        Self::from_polypeptide_with_sp_override_and_overflow(slice, sp_override).0
    }

    /// Computes both [`RawSeqBiophys`] and sparse [`super::SeqBiophysOverflow`] (returning `None`
    /// when zero saturation sentinels and zero MW overflow bounds are triggered) in a single pass
    /// (`INV-OVF-SINGLE-PASS-CAPTURE-2`, `INV-OVF-MW-SENTINEL-COMPLETENESS-3`, `INV-OVF-HESSA-PR4-PARITY-5`).
    #[must_use]
    pub fn from_polypeptide_with_sp_override_and_overflow(
        slice: crate::types::PolypeptideSlice<'_>,
        sp_override: super::SignalPeptideOverride,
    ) -> (Self, Option<super::SeqBiophysOverflow>) {
        let residues = slice.residues();
        let scan = scan_composition_hydro_and_tm_gate(residues);
        let comp = scan.comp;
        let canon_len = scan.canon_len;
        let max_hydro_19 = scan.max_hydro_19;
        let total_len = canon_len
            + u32::from(comp.sec_count)
            + u32::from(comp.pyl_count)
            + u32::from(comp.non_canonical);
        let exact_cys = comp.cys_count();
        let exact_pro = comp.pro_count();
        let exact_trp_tyr = comp.trp_tyr_count();
        let cys = u8::try_from(exact_cys).unwrap_or(BIOPHYS_COUNT_SENTINEL_U8);
        let pro = u8::try_from(exact_pro).unwrap_or(BIOPHYS_COUNT_SENTINEL_U8);
        let trp_tyr = u8::try_from(exact_trp_tyr).unwrap_or(BIOPHYS_COUNT_SENTINEL_U8);
        let fused = comp.gravy_entropy_a280_and_mw_with_totals(canon_len, total_len);
        let exact_charge = comp.net_charge_ph74_with_total(total_len);
        let charge_q = quantize_i8_sign_preserving(exact_charge, 2.0);
        let a280_q = quantize_u8_sign_preserving(fused.a280_01pct, 50.0, BIOPHYS_A280_SENTINEL_U8);
        let topo = super::eval_construct_topology_residues_with_sp_and_tm_hint(
            slice,
            sp_override,
            scan.tm_gate,
        );
        let topology_q = topo.pack_topology_q();
        let longest_idr_q = topo.pack_longest_idr_q();

        let raw = Self {
            pi_q: quantize_pi_q_with_total(&comp, total_len),
            gravy_q: quantize_i8_sign_preserving(fused.gravy, 25.0),
            charge_q,
            entropy_q: quantize_u8_sign_preserving(fused.entropy_bits, 50.0, 216),
            ai_q: quantize_u8_sign_preserving(comp.aliphatic_index_with_canon(canon_len), 0.5, 195),
            cys,
            pro,
            trp_tyr,
            aromatic_pct_q: quantize_u8_sign_preserving(
                comp.aromatic_pct_with_total(total_len),
                2.0,
                200,
            ),
            fcr_q: quantize_u8_sign_preserving(
                comp.fraction_charged_with_total(total_len),
                200.0,
                200,
            ),
            a280_q,
            max_hydro_19_q: quantize_i8_sign_preserving(max_hydro_19, 25.0),
            topology_q,
            longest_idr: longest_idr_q,
        };

        let seq_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let need_mw = super::mw_seq_len_may_overflow(seq_len_u16);
        if !raw.has_any_overflow_sentinel() && !need_mw {
            return (raw, None);
        }

        let ovf = Self::build_overflow_capture(OverflowCaptureInput {
            raw,
            exact_cys,
            exact_pro,
            exact_trp_tyr,
            topo,
            a280: fused.a280_01pct,
            exact_mw_da_f: fused.mw_da,
            exact_charge,
            need_mw,
        });
        (raw, (!ovf.is_empty()).then_some(ovf))
    }

    #[inline]
    fn build_overflow_capture(input: OverflowCaptureInput) -> super::SeqBiophysOverflow {
        use crate::types::BiophysOverflowTableId as Tbl;
        let raw = input.raw;
        let mut ovf = super::SeqBiophysOverflow::default();
        if raw.is_cys_saturated() {
            ovf.present_mask |= Tbl::Cys.bit();
            ovf.cys = input.exact_cys;
        }
        if raw.is_pro_saturated() {
            ovf.present_mask |= Tbl::Pro.bit();
            ovf.pro = input.exact_pro;
        }
        if raw.is_trp_tyr_saturated() {
            ovf.present_mask |= Tbl::TrpTyr.bit();
            ovf.trp_tyr = input.exact_trp_tyr;
        }
        if raw.longest_idr == crate::types::TOPOLOGY_IDR_SENTINEL {
            ovf.present_mask |= Tbl::LongestIdr.bit();
            ovf.longest_idr = input.topo.longest_idr;
        }
        if raw.is_a280_saturated() {
            ovf.present_mask |= Tbl::A280X100.bit();
            ovf.a280_x100 = super::quantize_a280_x100(input.a280);
        }
        if crate::types::unpack_topology_tm(raw.topology_q) == crate::types::TOPOLOGY_TM_SENTINEL {
            ovf.present_mask |= Tbl::TmHelices.bit();
            ovf.tm_helices = input.topo.tm_helices;
        }
        if crate::types::unpack_topology_cc(raw.topology_q) == crate::types::TOPOLOGY_CC_SENTINEL {
            ovf.present_mask |= Tbl::CoiledCoils.bit();
            ovf.coiled_coils = input.topo.coiled_coils;
        }
        if input.need_mw {
            ovf.present_mask |= Tbl::MwDa.bit();
            ovf.mw_da = super::quantize_mw_da(input.exact_mw_da_f);
        }
        if raw.is_charge_saturated() {
            ovf.present_mask |= Tbl::ChargeX10.bit();
            ovf.charge_x10 = super::quantize_charge_x10(input.exact_charge);
        }
        ovf
    }
}

#[derive(Copy, Clone)]
struct OverflowCaptureInput {
    raw: RawSeqBiophys,
    exact_cys: u16,
    exact_pro: u16,
    exact_trp_tyr: u16,
    topo: super::ConstructTopologyMetrics,
    a280: f32,
    exact_mw_da_f: f32,
    exact_charge: f32,
    need_mw: bool,
}

impl ClusterBiophysZone {
    /// Extracts the 15 `u8` zone column values (`0..=14`, biased `u8` for signed columns)
    /// from a [`RawSeqBiophys`] record and its quantized `cys_pct_q`.
    #[inline]
    #[must_use]
    pub const fn extract_u8_cols(
        raw: &RawSeqBiophys,
        cys_pct_q: u8,
    ) -> [u8; BIOPHYS_ZONE_U8_COLUMN_COUNT] {
        [
            raw.pi_q,
            i8_to_u8_biased(raw.gravy_q),
            i8_to_u8_biased(raw.charge_q),
            raw.entropy_q,
            raw.ai_q,
            raw.cys,
            raw.pro,
            raw.trp_tyr,
            raw.aromatic_pct_q,
            raw.fcr_q,
            raw.a280_q,
            i8_to_u8_biased(raw.max_hydro_19_q),
            cys_pct_q,
            raw.topology_q,
            raw.longest_idr,
        ]
    }

    /// Builds a [`ClusterBiophysZone`] envelope from pre-computed `min_bio` / `max_bio` records,
    /// `min_cys_pct_q` / `max_cys_pct_q`, `min_mw_deca_da` / `max_mw_deca_da`, and `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub const fn from_bounds(
        min_bio: &RawSeqBiophys,
        max_bio: &RawSeqBiophys,
        min_cys_pct_q: u8,
        max_cys_pct_q: u8,
        min_mw_deca_da: u16,
        max_mw_deca_da: u16,
        mean_res_mass_q: u8,
    ) -> Self {
        Self {
            min_cols: Self::extract_u8_cols(min_bio, min_cys_pct_q),
            max_cols: Self::extract_u8_cols(max_bio, max_cys_pct_q),
            min_mw_deca_da,
            max_mw_deca_da,
            mean_res_mass_q,
        }
    }

    /// Builds the [`ClusterBiophysZone`] envelope by folding the exact member-level
    /// quantized values across all members in the cluster (`INV-ZONE-PLANAR-SOA`).
    #[must_use]
    pub fn from_members(
        centroid: &[Residue],
        member_biophys: &[RawSeqBiophys],
        seq_entries: &[RawSeqEntry],
    ) -> Self {
        let mean_res_mass_q = quantize_centroid_mean_res_mass(centroid);
        let Some(&first_bio) = member_biophys.first() else {
            return Self {
                mean_res_mass_q,
                ..Self::default()
            };
        };
        let first_len = seq_entries.first().map_or(0, |e| e.seq_len);
        let first_mw = member_mw_deca_da(first_len, mean_res_mass_q);
        let first_cys_pct = member_cys_pct_q(first_bio.cys, first_len);

        let (min_bio, max_bio) = crate::simd::minmax_raw_seq_biophys(member_biophys);
        let mut min_mw = first_mw;
        let mut max_mw = first_mw;
        let mut min_cys_pct = first_cys_pct;
        let mut max_cys_pct = first_cys_pct;

        for (bio, entry) in member_biophys.iter().zip(seq_entries.iter()).skip(1) {
            let mw = member_mw_deca_da(entry.seq_len, mean_res_mass_q);
            min_mw = min_mw.min(mw);
            max_mw = max_mw.max(mw);
            let cp = member_cys_pct_q(bio.cys, entry.seq_len);
            min_cys_pct = min_cys_pct.min(cp);
            max_cys_pct = max_cys_pct.max(cp);
        }

        Self::from_bounds(
            &min_bio,
            &max_bio,
            min_cys_pct,
            max_cys_pct,
            min_mw,
            max_mw,
            mean_res_mass_q,
        )
    }
}

/// Returns a 256-bit mask `[u64; 4]` with bits `lo..=hi` set to `1` (`lo <= hi`).
#[inline]
#[must_use]
pub(super) const fn bitmask_256_range(lo: u8, hi: u8) -> [u64; 4] {
    let mut mask = [0u64; 4];
    let mut w = 0usize;
    while w < 4 {
        let w_lo = w * 64;
        let w_hi = w_lo + 63;
        if (hi as usize) >= w_lo && (lo as usize) <= w_hi {
            let start = (lo as usize).saturating_sub(w_lo);
            let end = if (hi as usize) < w_hi {
                (hi as usize) - w_lo
            } else {
                63
            };
            let len = end - start + 1;
            let bits = if len == 64 {
                u64::MAX
            } else {
                ((1u64 << len) - 1) << start
            };
            mask[w] = bits;
        }
        w += 1;
    }
    mask
}

#[inline]
#[must_use]
pub const fn i8_to_u8_biased(v: i8) -> u8 {
    v.cast_unsigned() ^ 0x80
}
