//! Compiled 256-bit LUT biophysical predicates and centroid evaluators.

use super::{
    BIOPHYS_COUNT_SENTINEL_U8, BIOPHYS_MW_SENTINEL_U16, BiophysicsColumnId, BiophysicsMetric,
    RawSeqBiophys, SoaBiophysView, ZoneMatch, bitmask_256_range, cluster_pro_pct_q_bounds,
    eval_u8_coupled_lut32_ge_mask64, eval_u8_coupled_lut32_ge_mask64_exact, eval_u8_lut_mask64,
    eval_u8_range_mask64, eval_u8_range_mask64_exact, i8_to_u8_biased, member_mw_deca_da,
    member_pct_q_exact, member_pro_pct_q, mw_deca_exact, mw_seq_len_may_overflow,
    quantize_hydropathy_i8,
};
use crate::types::ClusterBiophysZone;

/// Component-wise bitmasks over `topology_q: u8` (`tm_helices` in `0..=15`, `coiled_coils` in `0..=7`,
/// `has_signal_peptide` in `0..=1`, plus optional non-Cartesian `tm_helices >= 1 || has_signal_peptide`
/// disjunction, `INV-TOPOLOGY-ZONE-COMPONENT-MONOTONIC-3`, `INV-MOTIF-HYDRO19-SPACER-BRIDGE-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TopologyComponentMask {
    /// 16-bit mask over `tm_helices` quantized bins `0..=15` (`15` = saturation sentinel `>= 15`).
    pub tm_mask16: u16,
    /// 8-bit mask over `coiled_coils` quantized bins `0..=7` (`7` = saturation sentinel `>= 7`).
    pub cc_mask8: u8,
    /// 2-bit mask (`0b00..=0b11`) over `has_signal_peptide` (`bit 0 = false`, `bit 1 = true`).
    pub sp_mask2: u8,
    /// When `true`, additionally forbids the joint state `(tm_helices == 0 && !has_signal_peptide)`.
    pub require_sp_or_tm: bool,
}

impl Default for TopologyComponentMask {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

impl TopologyComponentMask {
    /// Unconstrained component mask matching all 256 `topology_q` byte values.
    pub const ALL: Self = Self {
        tm_mask16: u16::MAX,
        cc_mask8: u8::MAX,
        sp_mask2: 0b11,
        require_sp_or_tm: false,
    };

    /// Disjunctive mask requiring `tm_helices >= 1 || has_signal_peptide == true` (`(topology_q & 0x8F) != 0`).
    pub const REQUIRE_SP_OR_TM: Self = Self {
        tm_mask16: u16::MAX,
        cc_mask8: u8::MAX,
        sp_mask2: 0b11,
        require_sp_or_tm: true,
    };

    /// Algebraically simplifies `require_sp_or_tm` whenever Cartesian component masks already
    /// imply or resolve the disjunction (`!sp && (sp || tm>=1) => tm>=1`, `tm==0 && (sp || tm>=1) => sp`).
    #[inline]
    #[must_use]
    pub const fn canonicalize(mut self) -> Self {
        self.sp_mask2 &= 0b11;
        if self.require_sp_or_tm {
            if (self.tm_mask16 & 1) == 0 || (self.sp_mask2 & 1) == 0 {
                self.require_sp_or_tm = false;
            } else if self.sp_mask2 == 0b01 {
                self.tm_mask16 &= !1;
                self.require_sp_or_tm = false;
            } else if self.tm_mask16 == 1 {
                self.sp_mask2 &= !0b01;
                self.require_sp_or_tm = false;
            }
        }
        self
    }

    /// Intersects two component masks (`AND` conjunction) with algebraic canonicalization.
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            tm_mask16: self.tm_mask16 & other.tm_mask16,
            cc_mask8: self.cc_mask8 & other.cc_mask8,
            sp_mask2: self.sp_mask2 & other.sp_mask2 & 0b11,
            require_sp_or_tm: self.require_sp_or_tm || other.require_sp_or_tm,
        }
        .canonicalize()
    }

    /// Expands this component mask into a 256-bit lookup table `([u64; 4], active_bins)`.
    #[inline]
    #[must_use]
    pub const fn to_lut256(self) -> ([u64; 4], u16) {
        let norm = self.canonicalize();
        let mut lut = [0u64; 4];
        let mut active = 0u16;
        let mut b = 0usize;
        while b < 256 {
            let tm = b & 0x0F;
            let cc = (b >> 4) & 0x07;
            let sp = (b >> 7) & 0x01;
            if ((norm.tm_mask16 >> tm) & 1) != 0
                && ((norm.cc_mask8 >> cc) & 1) != 0
                && ((norm.sp_mask2 >> sp) & 1) != 0
                && (!norm.require_sp_or_tm || tm > 0 || sp > 0)
            {
                lut[b >> 6] |= 1u64 << (b & 63);
                active += 1;
            }
            b += 1;
        }
        (lut, active)
    }

    /// Evaluates component-wise cluster zone bounds `(z_min, z_max)` in $O(1)$
    /// (`INV-TOPOLOGY-ZONE-COMPONENT-MONOTONIC-3`, `INV-BIOPHYS-ZONE-MEMBER-SCAN`).
    #[inline]
    #[must_use]
    pub const fn evaluate_zone_bounds(self, z_min: u8, z_max: u8) -> ZoneMatch {
        let norm = self.canonicalize();
        let min_tm = z_min & 0x0F;
        let max_tm = z_max & 0x0F;
        let min_cc = (z_min >> 4) & 0x07;
        let max_cc = (z_max >> 4) & 0x07;
        let min_sp = (z_min >> 7) & 0x01;
        let max_sp = (z_max >> 7) & 0x01;
        if min_tm > max_tm || min_cc > max_cc || min_sp > max_sp {
            return ZoneMatch::NoneMatch;
        }
        if norm.require_sp_or_tm && max_tm == 0 && max_sp == 0 {
            return ZoneMatch::NoneMatch;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "max_tm <= 15 so (1u32 << (max_tm + 1)) - 1 fits in u16; max_cc <= 7 fits in u8"
        )]
        let (tm_range, cc_range) = {
            let tm_r = (((1u32 << (max_tm + 1)) - 1) & !((1u32 << min_tm) - 1)) as u16;
            let cc_r = (((1u16 << (max_cc + 1)) - 1) & !((1u16 << min_cc) - 1)) as u8;
            (tm_r, cc_r)
        };
        let sp_range = ((1u8 << (max_sp + 1)) - 1) & !((1u8 << min_sp) - 1);
        if (norm.tm_mask16 & tm_range) == 0
            || (norm.cc_mask8 & cc_range) == 0
            || (norm.sp_mask2 & sp_range) == 0
        {
            ZoneMatch::NoneMatch
        } else if (tm_range & !norm.tm_mask16) == 0
            && (cc_range & !norm.cc_mask8) == 0
            && (sp_range & !norm.sp_mask2) == 0
            && (!norm.require_sp_or_tm || min_tm >= 1 || min_sp >= 1)
        {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum CompiledBiophysRepr {
    /// 256-bit lookup table over quantized byte index `0..=255`, paired with the pre-resolved
    /// `SoA` column ID, valid domain mask, optional closed contiguous interval `(p_lo, p_hi)`,
    /// pre-widened `SoA` SIMD interval (`INV-SOA-PRECOMPUTED-INTERVAL-1`), and total active
    /// quantized bins (`0..=256`).
    ByteLut {
        lut: [u64; 4],
        domain_mask: [u64; 4],
        single_interval: Option<(u8, u8)>,
        soa_interval: Option<(u8, u8)>,
        active_bins: u16,
        col_id: BiophysicsColumnId,
    },
    /// Sorted, non-overlapping inclusive intervals of deca-Daltons (`0..=65535`) paired with exact
    /// unclamped Dalton intervals (`0..=u32::MAX`) and optional constant verdict across the
    /// `seq_len >= 3,491` (`>= 198,987 Da`) overflow-eligible mass range (`INV-DSL-OVF-MW-TWOWAY-3`).
    MwDecaIntervals {
        deca_ivs: Vec<(u16, u16)>,
        exact_da_ivs: Vec<(u32, u32)>,
        overflow_const_verdict: Option<bool>,
    },
    /// Coupled lower bound on `MaxHydropathyWindow19` (biased `u8` in `1..=255`) indexed by
    /// `TrpTyrCount.min(31)` (`0..=31`).
    CoupledHydro19TrpTyr {
        req_biased_by_wy: [u8; 32],
        active_bins: u16,
    },
    /// Joint 256-bit lookup table and component-wise zone mask over `BiophysicsColumnId::Topology`
    /// (`tm_helices | (coiled_coils << 4) | (has_signal_peptide << 7)`).
    Topology {
        lut: [u64; 4],
        mask: TopologyComponentMask,
        active_bins: u16,
    },
    /// Coupled 256-bit lookup table over `member_pro_pct_q(pro_count, seq_len)` (`0..=200`).
    CoupledProPct {
        lut: [u64; 4],
        domain_mask: [u64; 4],
        single_interval: Option<(u8, u8)>,
        active_bins: u16,
    },
}

/// Lower bound on exact molecular weight in Daltons for any sequence with `seq_len >= 2,762`
/// (`2,762 * 57.0 Da = 157,434 Da`, Glycine floor, `INV-DSL-OVF-MW-TWOWAY-3`, `INV-PYL-MW-SOUNDNESS-7`).
pub const MW_OVERFLOW_MIN_EXACT_DA: u32 = 157_434;

/// Minimum `member_mw_deca_da` possible for any cluster containing a sequence of length `>= 2,762`
/// (`floor(2,762 * 57.0 / 10) = 15,743`, `INV-DSL-OVF-MW-TWOWAY-3`, `INV-PYL-MW-SOUNDNESS-7`).
pub(super) const MW_OVERFLOW_MIN_ZONE_DECA: u16 = 15_743;

/// Returns `Some(true)` if `exact_da_ivs` covers all `157_434..=u32::MAX`, `Some(false)` if
/// `exact_da_ivs` has zero overlap with `157_434..=u32::MAX`, or `None` if mixed across it.
#[must_use]
pub fn mw_overflow_const_verdict(exact_da_ivs: &[(u32, u32)]) -> Option<bool> {
    let mut any_hit = false;
    for &(lo, hi) in exact_da_ivs {
        if hi < MW_OVERFLOW_MIN_EXACT_DA || lo > hi {
            continue;
        }
        any_hit = true;
        if lo <= MW_OVERFLOW_MIN_EXACT_DA && hi == u32::MAX {
            return Some(true);
        }
    }
    if any_hit { None } else { Some(false) }
}

/// Evaluates whether `q` (`0..=200`) matches a `ByteLut` / `CoupledProPct` predicate.
#[inline]
pub(super) const fn pct_lut_contains(
    lut: &[u64; 4],
    single_interval: Option<(u8, u8)>,
    q: u8,
) -> bool {
    if let Some((p_lo, p_hi)) = single_interval {
        q >= p_lo && q <= p_hi
    } else {
        (lut[(q >> 6) as usize] & (1u64 << (q & 63))) != 0
    }
}

/// Returns `true` iff any bin in `q_lo..=200` is active in `lut` / `single_interval`
/// (sound pre-`PVOVF1` sentinel superset for `cys_u8 == 255` / `pro_u8 == 255`).
#[inline]
pub(super) const fn pct_lut_overlaps_ge(
    lut: &[u64; 4],
    single_interval: Option<(u8, u8)>,
    q_lo: u8,
) -> bool {
    if q_lo > 200 {
        return false;
    }
    if let Some((_, p_hi)) = single_interval {
        p_hi >= q_lo
    } else {
        let mask = bitmask_256_range(q_lo, 200);
        ((lut[0] & mask[0]) | (lut[1] & mask[1]) | (lut[2] & mask[2]) | (lut[3] & mask[3])) != 0
    }
}

/// Evaluates a `ProPct` (`is_cys == false`) or `CysPct` (`is_cys == true`) member whose stored
/// residue count saturated at `255`, resolving via `PVOVF1` inline when available or returning a
/// sound `[stored_pct_q..=200]` overlap superset on pre-`PVOVF1` vaults.
#[inline]
pub(super) fn eval_pct_sentinel_member(
    soa: &SoaBiophysView<'_>,
    is_cys: bool,
    seq_idx: usize,
    seq_len: u16,
    stored_pct_q: u8,
    lut: &[u64; 4],
    single_interval: Option<(u8, u8)>,
) -> bool {
    if let Some(ovf) = soa.overflow() {
        let sid_u32 = u32::try_from(seq_idx).unwrap_or(u32::MAX);
        let exact_cnt = if is_cys {
            ovf.lookup_cys(sid_u32)
        } else {
            ovf.lookup_pro(sid_u32)
        };
        let q = exact_cnt.map_or(stored_pct_q, |cnt| member_pct_q_exact(cnt, seq_len));
        return pct_lut_contains(lut, single_interval, q);
    }
    pct_lut_overlaps_ge(lut, single_interval, stored_pct_q)
}

#[derive(Copy, Clone)]
pub(super) struct MwEvalSpec<'a> {
    pub(super) deca_ivs: &'a [(u16, u16)],
    pub(super) exact_da_ivs: &'a [(u32, u32)],
    pub(super) overflow_const_verdict: Option<bool>,
}

impl MwEvalSpec<'_> {
    #[inline]
    pub(super) fn matches_member(
        self,
        soa: &SoaBiophysView<'_>,
        seq_idx: usize,
        seq_len: u16,
        mass_q: u8,
    ) -> bool {
        if mw_seq_len_may_overflow(seq_len) {
            if let Some(ovf) = soa.overflow() {
                if let Some(exact_da) = u32::try_from(seq_idx)
                    .ok()
                    .and_then(|id| ovf.lookup_mw_da(id))
                {
                    return self
                        .exact_da_ivs
                        .iter()
                        .any(|&(lo, hi)| exact_da >= lo && exact_da <= hi);
                }
            } else {
                let mw_deca = member_mw_deca_da(seq_len, mass_q);
                if mw_deca_exact(mw_deca).is_none() {
                    return self.overflow_const_verdict != Some(false);
                }
                return self
                    .deca_ivs
                    .iter()
                    .any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi);
            }
        }
        let mw_deca = member_mw_deca_da(seq_len, mass_q);
        self.deca_ivs
            .iter()
            .any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi)
    }
}

#[inline]
pub(super) const fn widen_soa_u8_interval(
    single_interval: Option<(u8, u8)>,
    dom_lo: u8,
    dom_hi: u8,
) -> Option<(u8, u8)> {
    match single_interval {
        Some((lo, hi)) => {
            let soa_lo = if lo <= dom_lo { 0 } else { lo };
            let soa_hi = if hi >= dom_hi { u8::MAX } else { hi };
            Some((soa_lo, soa_hi))
        }
        None => None,
    }
}

/// Pre-compiled quantized evaluator for a `(BiophysicsMetric, NumericPredicate<f32>)` pair (`INV-BIOPHYS-ZONE-MEMBER-SCAN`).
///
/// Guarantees 100% relational envelope consistency between cluster-level [`ClusterBiophysZone`]
/// classification ([`ZoneMatch`]) and member-level [`RawSeqBiophys`] evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledBiophysPredicate {
    pub(super) metric: BiophysicsMetric,
    pub(super) repr: CompiledBiophysRepr,
}

/// Cohesive 64-sequence SIMD evaluation context over [`SoaBiophysView`], including optional
/// Range A cluster `mean_res_mass_q` resolution and `PVSOA21` `intact_n_term` / `intact_c_term`
/// bit-plane constraints (`INV-TERMINUS-SIMD64-1`).
#[derive(Copy, Clone, Debug)]
pub struct SoaChunk64EvalCtx<'a> {
    pub(super) soa: &'a SoaBiophysView<'a>,
    pub(super) seq_lens: &'a [u16],
    pub(super) base_seq_idx: usize,
    pub(super) n: usize,
    pub(super) cluster_seq_offsets: &'a [u32],
    pub(super) fixed_cluster_mass_q: Option<u8>,
    pub(super) req_intact_n: Option<bool>,
    pub(super) req_intact_c: Option<bool>,
}

impl<'a> SoaChunk64EvalCtx<'a> {
    /// Constructs a 64-sequence evaluation context starting at `base_seq_idx` for up to `count` sequences.
    #[inline]
    #[must_use]
    pub fn new(
        soa: &'a SoaBiophysView<'a>,
        seq_lens: &'a [u16],
        base_seq_idx: usize,
        count: usize,
    ) -> Self {
        Self {
            soa,
            seq_lens,
            base_seq_idx,
            n: count.min(64),
            cluster_seq_offsets: &[],
            fixed_cluster_mass_q: None,
            req_intact_n: None,
            req_intact_c: None,
        }
    }

    /// Attaches Range A `cluster_seq_offsets` for exact cluster `mean_res_mass_q` resolution.
    #[inline]
    #[must_use]
    pub const fn with_clusters(mut self, cluster_seq_offsets: &'a [u32]) -> Self {
        self.cluster_seq_offsets = cluster_seq_offsets;
        self
    }

    /// Fixes a single cluster's `mean_res_mass_q` for intra-cluster evaluation.
    #[inline]
    #[must_use]
    pub const fn with_fixed_cluster_mass_q(mut self, mass_q: u8) -> Self {
        self.fixed_cluster_mass_q = Some(mass_q);
        self
    }

    /// Attaches optional `(req_intact_n, req_intact_c)` terminus bit-plane constraints.
    #[inline]
    #[must_use]
    pub const fn with_termini(
        mut self,
        req_intact_n: Option<bool>,
        req_intact_c: Option<bool>,
    ) -> Self {
        self.req_intact_n = req_intact_n;
        self.req_intact_c = req_intact_c;
        self
    }
}

impl CompiledBiophysPredicate {
    /// Minimum cluster `NoneMatch + AllMatch` ("decided") rate in permille (`150` = `15%`)
    /// required for a non-leading 1D `u8` zone predicate to be evaluated in `evaluate_zone_chunk64`
    /// rather than deferred to the 64-sequence `SoaBiophysView` SIMD pass (`INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    pub const ZONE_BYPASS_DECIDED_PERMILLE_GATE: u16 = 150;

    /// Computes the bitmask of `preds` (`bit i == 1` iff `preds[i]` should be evaluated during
    /// cluster zone pruning) using `stats` (`INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    ///
    /// Predicate `0` (the most selective leading predicate) is always kept active; any non-leading
    /// single-interval `u8` predicate (`i >= 1`) whose estimated cluster `skip + all_match` rate
    /// is `< 15%` (`< 150` permille) has its bit cleared so `evaluate_zone_chunk64` skips loading
    /// `zone_min_cols[col]` and `zone_max_cols[col]` for that column.
    #[inline]
    #[must_use]
    pub fn active_zone_predicate_mask(
        preds: &[Self],
        stats: Option<&crate::column_stats::VaultColumnStats>,
    ) -> u64 {
        let n = preds.len().min(64);
        if n == 0 {
            return 0;
        }
        let mut mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let Some(st) = stats else {
            return mask;
        };
        for (idx, cp) in preds.iter().enumerate().take(n).skip(1) {
            if let CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } = &cp.repr
                && st
                    .estimate_zone_u8_decided_permille(*col_id, *p_lo, *p_hi)
                    .is_some_and(|pm| pm < Self::ZONE_BYPASS_DECIDED_PERMILLE_GATE)
            {
                mask &= !(1u64 << idx);
            }
        }
        mask
    }

    /// Compiles a predicate `pred(f32) -> bool` for `metric` over its quantized representation.
    #[must_use]
    pub fn from_predicate<F>(metric: BiophysicsMetric, mut pred: F) -> Self
    where
        F: FnMut(f32) -> bool,
    {
        if metric == BiophysicsMetric::MolecularWeightDa {
            let mut intervals: Vec<(u16, u16)> = Vec::new();
            let mut cur_start: Option<u16> = None;
            for q in 0..=u16::MAX {
                let da = f32::from(q) * 10.0;
                if pred(da) {
                    if cur_start.is_none() {
                        cur_start = Some(q);
                    }
                } else if let Some(s) = cur_start.take() {
                    intervals.push((s, q - 1));
                }
            }
            if let Some(s) = cur_start {
                intervals.push((s, u16::MAX));
            }
            return Self::from_mw_deca_intervals(intervals);
        }

        let col_id = Self::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();

        let domain_mask = bitmask_256_range(idx_lo, idx_hi);
        let mut lut = [0u64; 4];
        let mut first_one: Option<u8> = None;
        let mut last_one: u8 = 0;
        let mut total_ones: u32 = 0;
        for idx in idx_lo..=idx_hi {
            let val = Self::dequantize_byte_idx(metric, idx);
            if pred(val) {
                lut[(idx >> 6) as usize] |= 1u64 << (idx & 63);
                if first_one.is_none() {
                    first_one = Some(idx);
                }
                last_one = idx;
                total_ones += 1;
            }
        }
        let single_interval = first_one
            .and_then(|lo| (u32::from(last_one - lo) + 1 == total_ones).then_some((lo, last_one)));
        let soa_interval = widen_soa_u8_interval(single_interval, idx_lo, idx_hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "total_ones is bounded by 0..=256, which fits in u16"
        )]
        let active_bins = total_ones as u16;

        if metric == BiophysicsMetric::ProPct {
            return Self {
                metric,
                repr: CompiledBiophysRepr::CoupledProPct {
                    lut,
                    domain_mask,
                    single_interval,
                    active_bins,
                },
            };
        }

        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Maps any of the 15 `1 B/seq` [`BiophysicsMetric`] variants to its [`BiophysicsColumnId`].
    #[inline]
    #[must_use]
    pub const fn u8_column_id(metric: BiophysicsMetric) -> BiophysicsColumnId {
        match metric {
            BiophysicsMetric::IsoelectricPoint => BiophysicsColumnId::IsoelectricPoint,
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            BiophysicsMetric::ShannonEntropyBits => BiophysicsColumnId::ShannonEntropyBits,
            BiophysicsMetric::AliphaticIndex => BiophysicsColumnId::AliphaticIndex,
            BiophysicsMetric::CysCount => BiophysicsColumnId::CysCount,
            BiophysicsMetric::ProCount => BiophysicsColumnId::ProCount,
            BiophysicsMetric::TrpTyrCount => BiophysicsColumnId::TrpTyrCount,
            BiophysicsMetric::AromaticPct => BiophysicsColumnId::AromaticPct,
            BiophysicsMetric::FractionChargedResidues => {
                BiophysicsColumnId::FractionChargedResidues
            }
            BiophysicsMetric::Uv280Extinction => BiophysicsColumnId::Uv280Extinction,
            BiophysicsMetric::MaxHydropathyWindow19 => BiophysicsColumnId::MaxHydropathyWindow19,
            BiophysicsMetric::Topology => BiophysicsColumnId::Topology,
            BiophysicsMetric::LongestIdr => BiophysicsColumnId::LongestIdr,
            BiophysicsMetric::CysPct
            | BiophysicsMetric::ProPct
            | BiophysicsMetric::MolecularWeightDa => BiophysicsColumnId::CysPct,
        }
    }

    /// Constructs a [`CompiledBiophysPredicate`] over `BiophysicsColumnId::Topology` from a
    /// [`TopologyComponentMask`] (algebraically canonicalized for zone/member lockstep).
    #[inline]
    #[must_use]
    pub const fn from_topology_mask(mask: TopologyComponentMask) -> Self {
        let norm = mask.canonicalize();
        let (lut, active_bins) = norm.to_lut256();
        Self {
            metric: BiophysicsMetric::Topology,
            repr: CompiledBiophysRepr::Topology {
                lut,
                mask: norm,
                active_bins,
            },
        }
    }

    /// If `self` is a `BiophysicsMetric::Topology` predicate, intersects its [`TopologyComponentMask`]
    /// with `other_mask` in place and returns `true`.
    #[inline]
    pub fn try_intersect_topology(&mut self, other_mask: TopologyComponentMask) -> bool {
        if let CompiledBiophysRepr::Topology {
            lut,
            mask,
            active_bins,
        } = &mut self.repr
        {
            *mask = mask.intersect(other_mask);
            let (new_lut, new_bins) = mask.to_lut256();
            *lut = new_lut;
            *active_bins = new_bins;
            true
        } else {
            false
        }
    }

    /// Returns the [`TopologyComponentMask`] if this predicate is a `Topology` predicate.
    #[inline]
    #[must_use]
    pub const fn topology_mask(&self) -> Option<TopologyComponentMask> {
        if let CompiledBiophysRepr::Topology { mask, .. } = &self.repr {
            Some(*mask)
        } else {
            None
        }
    }

    /// Constructs a `ByteLut` [`CompiledBiophysPredicate`] over `BiophysicsColumnId::LongestIdr`
    /// from a 256-bit lookup table (`[u64; 4]`).
    #[must_use]
    pub fn from_longest_idr_mask(lut: [u64; 4]) -> Self {
        let col_id = BiophysicsColumnId::LongestIdr;
        let domain_mask = [u64::MAX; 4];
        let mut first_one: Option<u8> = None;
        let mut last_one: u8 = 0;
        let mut total_ones: u32 = 0;
        for idx in 0..=255u8 {
            if (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0 {
                if first_one.is_none() {
                    first_one = Some(idx);
                }
                last_one = idx;
                total_ones += 1;
            }
        }
        let single_interval = first_one
            .and_then(|lo| (u32::from(last_one - lo) + 1 == total_ones).then_some((lo, last_one)));
        let soa_interval = widen_soa_u8_interval(single_interval, 0, 255);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "total_ones is bounded by 0..=256, which fits in u16"
        )]
        let active_bins = total_ones as u16;
        Self {
            metric: BiophysicsMetric::LongestIdr,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `ByteLut` [`CompiledBiophysPredicate`] for a `1 B/seq` `metric` directly from a
    /// positive (`negated = false`) or negated (`negated = true`) inclusive byte interval `interval`
    /// in $O(1)$ without scanning `0..=255` (`INV-U8-BIOPHYS-MONOTONIC-COMPILE`).
    #[must_use]
    pub fn from_u8_interval(
        metric: BiophysicsMetric,
        interval: Option<(u8, u8)>,
        negated: bool,
    ) -> Self {
        let col_id = Self::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();
        let domain_mask = bitmask_256_range(idx_lo, idx_hi);
        let clamped = interval.and_then(|(lo, hi)| {
            let c_lo = lo.max(idx_lo);
            let c_hi = hi.min(idx_hi);
            (c_lo <= c_hi).then_some((c_lo, c_hi))
        });

        let (lut, single_interval, active_bins) = if negated {
            match clamped {
                None => (
                    domain_mask,
                    Some((idx_lo, idx_hi)),
                    u16::from(idx_hi - idx_lo) + 1,
                ),
                Some((lo, hi)) if lo == idx_lo && hi == idx_hi => ([0u64; 4], None, 0),
                Some((lo, hi)) if lo == idx_lo => {
                    let comp_lo = hi + 1;
                    (
                        bitmask_256_range(comp_lo, idx_hi),
                        Some((comp_lo, idx_hi)),
                        u16::from(idx_hi - comp_lo) + 1,
                    )
                }
                Some((lo, hi)) if hi == idx_hi => {
                    let comp_hi = lo - 1;
                    (
                        bitmask_256_range(idx_lo, comp_hi),
                        Some((idx_lo, comp_hi)),
                        u16::from(comp_hi - idx_lo) + 1,
                    )
                }
                Some((lo, hi)) => {
                    let ex = bitmask_256_range(lo, hi);
                    let comp_lut = [
                        domain_mask[0] & !ex[0],
                        domain_mask[1] & !ex[1],
                        domain_mask[2] & !ex[2],
                        domain_mask[3] & !ex[3],
                    ];
                    let active = (u16::from(idx_hi - idx_lo) + 1) - (u16::from(hi - lo) + 1);
                    (comp_lut, None, active)
                }
            }
        } else if let Some((lo, hi)) = clamped {
            (
                bitmask_256_range(lo, hi),
                Some((lo, hi)),
                u16::from(hi - lo) + 1,
            )
        } else {
            ([0u64; 4], None, 0)
        };
        let soa_interval = widen_soa_u8_interval(single_interval, idx_lo, idx_hi);

        if metric == BiophysicsMetric::ProPct {
            return Self {
                metric,
                repr: CompiledBiophysRepr::CoupledProPct {
                    lut,
                    domain_mask,
                    single_interval,
                    active_bins,
                },
            };
        }

        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `ByteLut` (or `CoupledProPct`) [`CompiledBiophysPredicate`] for any `1 B/seq`
    /// `metric` directly from a 256-bit lookup table `lut`, masking to the valid domain and
    /// recomputing `single_interval`, `soa_interval`, and `active_bins` (`INV-DSL-OVF-MIXED-ADAPTIVE-4`).
    #[must_use]
    pub fn from_u8_lut(metric: BiophysicsMetric, raw_lut: [u64; 4]) -> Self {
        let col_id = Self::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();
        let domain_mask = bitmask_256_range(idx_lo, idx_hi);
        let lut = [
            raw_lut[0] & domain_mask[0],
            raw_lut[1] & domain_mask[1],
            raw_lut[2] & domain_mask[2],
            raw_lut[3] & domain_mask[3],
        ];
        let mut first_one: Option<u8> = None;
        let mut last_one: u8 = 0;
        let mut total_ones: u32 = 0;
        for (w, &raw_word) in lut.iter().enumerate() {
            let mut word = raw_word;
            while word != 0 {
                let bit = word.trailing_zeros();
                word &= word - 1;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w * 64 + bit is bounded within 0..=255"
                )]
                let idx = (w as u32 * 64 + bit) as u8;
                if first_one.is_none() {
                    first_one = Some(idx);
                }
                last_one = idx;
                total_ones += 1;
            }
        }
        let single_interval = first_one
            .and_then(|lo| (u32::from(last_one - lo) + 1 == total_ones).then_some((lo, last_one)));
        let soa_interval = widen_soa_u8_interval(single_interval, idx_lo, idx_hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "total_ones is bounded by 0..=256, which fits in u16"
        )]
        let active_bins = total_ones as u16;
        if metric == BiophysicsMetric::ProPct {
            return Self {
                metric,
                repr: CompiledBiophysRepr::CoupledProPct {
                    lut,
                    domain_mask,
                    single_interval,
                    active_bins,
                },
            };
        }
        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Returns the deca-Dalton (`10 Da`) matching intervals if this is a `MolecularWeightDa` predicate.
    #[inline]
    #[must_use]
    pub fn mw_deca_intervals(&self) -> Option<&[(u16, u16)]> {
        match &self.repr {
            CompiledBiophysRepr::MwDecaIntervals { deca_ivs, .. } => Some(deca_ivs.as_slice()),
            _ => None,
        }
    }

    /// Returns the underlying 256-bit LUT (`[u64; 4]`) for `ByteLut`, `CoupledProPct`, or `Topology` predicates.
    #[inline]
    #[must_use]
    pub const fn lut256(&self) -> Option<[u64; 4]> {
        match &self.repr {
            CompiledBiophysRepr::ByteLut { lut, .. }
            | CompiledBiophysRepr::CoupledProPct { lut, .. }
            | CompiledBiophysRepr::Topology { lut, .. } => Some(*lut),
            CompiledBiophysRepr::MwDecaIntervals { .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. } => None,
        }
    }

    /// Compiles a `MolecularWeightDa` predicate directly from positive/negated `[min_da, max_da]`
    /// deca-Dalton intervals in $O(1)$ without iterating `0..=65535`.
    #[must_use]
    pub fn from_mw_deca_intervals(intervals: Vec<(u16, u16)>) -> Self {
        let exact_da_ivs: Vec<(u32, u32)> = intervals
            .iter()
            .filter(|&&(lo, hi)| lo <= hi)
            .map(|&(lo, hi)| {
                let da_lo = u32::from(lo).saturating_mul(10);
                let da_hi = if hi == BIOPHYS_MW_SENTINEL_U16 {
                    u32::MAX
                } else {
                    u32::from(hi).saturating_mul(10).saturating_add(9)
                };
                (da_lo, da_hi)
            })
            .collect();
        let overflow_const_verdict = mw_overflow_const_verdict(&exact_da_ivs);
        Self {
            metric: BiophysicsMetric::MolecularWeightDa,
            repr: CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs: intervals,
                exact_da_ivs,
                overflow_const_verdict,
            },
        }
    }

    /// Compiles a `MolecularWeightDa` predicate with explicit deca-Dalton intervals, exact `u32`
    /// Dalton intervals (`PVOVF1::MwDa`), and constant verdict across `198_987..=u32::MAX`
    /// (`INV-DSL-OVF-MW-TWOWAY-3`).
    #[must_use]
    pub fn from_mw_intervals_with_exact(
        deca_ivs: Vec<(u16, u16)>,
        exact_da_ivs: Vec<(u32, u32)>,
        overflow_const_verdict: Option<bool>,
    ) -> Self {
        Self {
            metric: BiophysicsMetric::MolecularWeightDa,
            repr: CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                exact_da_ivs,
                overflow_const_verdict,
            },
        }
    }

    /// Returns the `(BiophysicsColumnId, min_raw_u8, max_raw_u8)` bounding interval of active
    /// `u8` bins in `0..=255` for a `1 B/seq` `ByteLut` predicate, or `None` if no bin is active
    /// or if this predicate is not a `ByteLut` (`INV-SORT-DOMAIN-SATURATION`).
    #[inline]
    #[must_use]
    pub const fn u8_active_bin_bounds(&self) -> Option<(BiophysicsColumnId, u8, u8)> {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                single_interval: Some((lo, hi)),
                col_id,
                ..
            } => Some((*col_id, *lo, *hi)),
            CompiledBiophysRepr::ByteLut { lut, col_id, .. } => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "trailing_zeros and leading_zeros on u64 are in 0..=64, so word offsets stay in 0..=255"
                )]
                let (min_u8, max_u8) = {
                    let lo = if lut[0] != 0 {
                        lut[0].trailing_zeros() as u8
                    } else if lut[1] != 0 {
                        64 + lut[1].trailing_zeros() as u8
                    } else if lut[2] != 0 {
                        128 + lut[2].trailing_zeros() as u8
                    } else if lut[3] != 0 {
                        192 + lut[3].trailing_zeros() as u8
                    } else {
                        return None;
                    };
                    let hi = if lut[3] != 0 {
                        255 - lut[3].leading_zeros() as u8
                    } else if lut[2] != 0 {
                        191 - lut[2].leading_zeros() as u8
                    } else if lut[1] != 0 {
                        127 - lut[1].leading_zeros() as u8
                    } else {
                        63 - lut[0].leading_zeros() as u8
                    };
                    (lo, hi)
                };
                Some((*col_id, min_u8, max_u8))
            }
            CompiledBiophysRepr::MwDecaIntervals { .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. }
            | CompiledBiophysRepr::Topology { .. }
            | CompiledBiophysRepr::CoupledProPct { .. } => None,
        }
    }

    /// Constructs a `CompiledBiophysPredicate` requiring an unsigned `u8` quantized column bin
    /// `bin >= min_bin` (`min_bin in 0..=max_q`) in $O(1)$ with zero floating-point rounding.
    #[must_use]
    pub const fn from_min_quantized_u8(metric: BiophysicsMetric, min_bin: u8) -> Self {
        let (idx_hi, col_id) = match metric {
            BiophysicsMetric::IsoelectricPoint => (255, BiophysicsColumnId::IsoelectricPoint),
            BiophysicsMetric::ProCount => (255, BiophysicsColumnId::ProCount),
            BiophysicsMetric::TrpTyrCount => (255, BiophysicsColumnId::TrpTyrCount),
            BiophysicsMetric::Uv280Extinction => (255, BiophysicsColumnId::Uv280Extinction),
            BiophysicsMetric::LongestIdr => (255, BiophysicsColumnId::LongestIdr),
            BiophysicsMetric::ShannonEntropyBits => (216, BiophysicsColumnId::ShannonEntropyBits),
            BiophysicsMetric::AliphaticIndex => (195, BiophysicsColumnId::AliphaticIndex),
            BiophysicsMetric::CysPct => (200, BiophysicsColumnId::CysPct),
            BiophysicsMetric::ProPct => (200, BiophysicsColumnId::ProCount),
            BiophysicsMetric::AromaticPct => (200, BiophysicsColumnId::AromaticPct),
            BiophysicsMetric::FractionChargedResidues => {
                (200, BiophysicsColumnId::FractionChargedResidues)
            }
            BiophysicsMetric::CysCount
            | BiophysicsMetric::Gravy
            | BiophysicsMetric::NetChargePh74
            | BiophysicsMetric::MaxHydropathyWindow19
            | BiophysicsMetric::MolecularWeightDa
            | BiophysicsMetric::Topology => (255, BiophysicsColumnId::CysCount),
        };
        let domain_mask = bitmask_256_range(0, idx_hi);
        if min_bin > idx_hi {
            if matches!(metric, BiophysicsMetric::ProPct) {
                return Self {
                    metric,
                    repr: CompiledBiophysRepr::CoupledProPct {
                        lut: [0u64; 4],
                        domain_mask,
                        single_interval: None,
                        active_bins: 0,
                    },
                };
            }
            return Self {
                metric,
                repr: CompiledBiophysRepr::ByteLut {
                    lut: [0u64; 4],
                    domain_mask,
                    single_interval: None,
                    soa_interval: None,
                    active_bins: 0,
                    col_id,
                },
            };
        }
        let lut = bitmask_256_range(min_bin, idx_hi);
        let active_bins = (idx_hi - min_bin) as u16 + 1;
        if matches!(metric, BiophysicsMetric::ProPct) {
            return Self {
                metric,
                repr: CompiledBiophysRepr::CoupledProPct {
                    lut,
                    domain_mask,
                    single_interval: Some((min_bin, idx_hi)),
                    active_bins,
                },
            };
        }
        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval: Some((min_bin, idx_hi)),
                soa_interval: Some((min_bin, u8::MAX)),
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `CompiledBiophysPredicate` requiring a signed `i8` quantized column bin
    /// (`Gravy`, `NetChargePh74`, or `MaxHydropathyWindow19`) `bin in min_bin_i8..=max_bin_i8` in $O(1)$.
    #[must_use]
    pub fn from_i8_range_inclusive(
        metric: BiophysicsMetric,
        min_bin_i8: i8,
        max_bin_i8: i8,
    ) -> Self {
        let interval = (min_bin_i8 <= max_bin_i8 && max_bin_i8 >= -127).then(|| {
            let lo = i8_to_u8_biased(min_bin_i8.max(-127));
            let hi = i8_to_u8_biased(max_bin_i8);
            (lo, hi)
        });
        Self::from_u8_interval(metric, interval, false)
    }

    /// Constructs a `CompiledBiophysPredicate` requiring a signed `i8` quantized column bin
    /// (`Gravy`, `NetChargePh74`, or `MaxHydropathyWindow19`) `bin >= min_bin_i8` in $O(1)$.
    #[must_use]
    pub const fn from_min_quantized_i8(metric: BiophysicsMetric, min_bin_i8: i8) -> Self {
        let col_id = match metric {
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            _ => BiophysicsColumnId::MaxHydropathyWindow19,
        };
        let lo_biased = i8_to_u8_biased(if min_bin_i8 < -127 { -127 } else { min_bin_i8 });
        let soa_lo = if lo_biased <= 1 { 0 } else { lo_biased };
        let domain_mask = bitmask_256_range(1, 255);
        let lut = bitmask_256_range(lo_biased, 255);
        let active_bins = (255 - lo_biased) as u16 + 1;
        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval: Some((lo_biased, 255)),
                soa_interval: Some((soa_lo, u8::MAX)),
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `CompiledBiophysPredicate` enforcing the coupled `(TrpTyrCount, MaxHydropathyWindow19)`
    /// lower bound `max_hydro_19_q >= required_min_hydro_19_q(trp_tyr)` derived from a rigid canonical
    /// motif window (`min_uncond_tenths`, `min_no_wy_tenths`, `max_wy_drop_tenths`).
    #[must_use]
    pub fn from_coupled_hydro19_trp_tyr(
        min_uncond_tenths: i16,
        min_no_wy_tenths: i16,
        max_wy_drop_tenths: i16,
    ) -> Option<Self> {
        if min_uncond_tenths <= 0 && min_no_wy_tenths <= 0 {
            return None;
        }
        if max_wy_drop_tenths <= 0 || min_no_wy_tenths <= min_uncond_tenths {
            if min_uncond_tenths <= 0 {
                return None;
            }
            let q = quantize_hydropathy_i8(f32::from(min_uncond_tenths) / 190.0);
            return (q > 0)
                .then(|| Self::from_min_quantized_i8(BiophysicsMetric::MaxHydropathyWindow19, q));
        }
        let mut req_biased_by_wy = [1u8; 32];
        for (w, slot) in req_biased_by_wy.iter_mut().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "w is bounded by 0..32, which fits in i16 without truncation or sign wrap"
            )]
            let wy_penalty = (w as i16).saturating_mul(max_wy_drop_tenths);
            let tenths = min_uncond_tenths.max(min_no_wy_tenths.saturating_sub(wy_penalty));
            if tenths > 0 {
                let q = quantize_hydropathy_i8(f32::from(tenths) / 190.0);
                if q > 0 {
                    *slot = i8_to_u8_biased(q);
                }
            }
        }
        if req_biased_by_wy[0] <= 1 {
            return None;
        }
        let active_bins = u16::from(255 - req_biased_by_wy[0]) + 1;
        Some(Self {
            metric: BiophysicsMetric::MaxHydropathyWindow19,
            repr: CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy,
                active_bins,
            },
        })
    }

    /// Returns the number of active quantized bins (`0..=256`) matched by this predicate,
    /// used by the query planner to evaluate the most selective predicates first.
    #[inline]
    #[must_use]
    pub fn active_quantized_bins(&self) -> u16 {
        match &self.repr {
            CompiledBiophysRepr::ByteLut { active_bins, .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { active_bins, .. }
            | CompiledBiophysRepr::Topology { active_bins, .. }
            | CompiledBiophysRepr::CoupledProPct { active_bins, .. } => *active_bins,
            CompiledBiophysRepr::MwDecaIntervals { deca_ivs, .. } => {
                let mut total_span: u32 = 0;
                for &(lo, hi) in deca_ivs {
                    if hi >= lo {
                        total_span = total_span.saturating_add(u32::from(hi - lo) + 1);
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "total_span <= 65536 shifted right by 8 is in 0..=256"
                )]
                let bins = (total_span.div_ceil(256)) as u16;
                bins
            }
        }
    }

    /// Estimates the empirical sequence-level survival fraction in permille (`0..=1000`) using
    /// `stats` (`INV-HIST-PRED-ORDER-2`), falling back to `active_quantized_bins()` when `stats`
    /// is `None` or unpopulated.
    #[inline]
    #[must_use]
    pub fn est_survival_permille(
        &self,
        stats: Option<&crate::column_stats::VaultColumnStats>,
    ) -> u16 {
        let bins = self.active_quantized_bins();
        if bins == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "(bins * 1000) / 256 is bounded within 0..=1000 for bins <= 256"
        )]
        let fallback = ((u32::from(bins) * 1000) / 256).max(1) as u16;
        let Some(st) = stats else {
            return fallback;
        };
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let cdf = &st.biophys_cdf[col_id.as_usize()];
                if let Some((lo, hi)) = *single_interval {
                    cdf.range_survival_permille(lo, hi).unwrap_or(fallback)
                } else {
                    cdf.lut_survival_permille(lut).unwrap_or(fallback)
                }
            }
            CompiledBiophysRepr::Topology { lut, .. } => st.biophys_cdf
                [BiophysicsColumnId::Topology.as_usize()]
            .lut_survival_permille(lut)
            .unwrap_or(fallback),
            CompiledBiophysRepr::MwDecaIntervals { deca_ivs, .. } => {
                if deca_ivs.is_empty() {
                    return 0;
                }
                let total = st.mw_deca_cdf.sample_count();
                if total == 0 {
                    return fallback;
                }
                let mut matched: u32 = 0;
                for &(lo, hi) in deca_ivs {
                    if hi >= lo {
                        let b_lo = crate::column_stats::quantize_mw_deca_bin(lo);
                        let b_hi = crate::column_stats::quantize_mw_deca_bin(hi);
                        matched += u32::from(st.mw_deca_cdf.range_count(b_lo, b_hi));
                    }
                }
                let clamped = matched.min(u32::from(total));
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "(clamped * 1000) / total is bounded within 0..=1000"
                )]
                let pm = ((clamped * 1000) / u32::from(total)) as u16;
                pm.max(1)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => st.biophys_cdf[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()]
                .range_survival_permille(req_biased_by_wy[0], u8::MAX)
                .unwrap_or(fallback),
            CompiledBiophysRepr::CoupledProPct { .. } => fallback,
        }
    }

    /// Dequantizes a raw `u8` byte bin `idx` (`0..=255`) for `metric` into its exact `f32` value
    /// using integer-numerator division matching `BiophysicsSummaryDto::from_raw_seq_biophys_quantized`
    /// bit-for-bit (`INV-DSL-F32-EXACT-ORDER-4`).
    #[inline]
    #[must_use]
    pub fn dequantize_byte_idx(metric: BiophysicsMetric, idx: u8) -> f32 {
        match metric {
            BiophysicsMetric::IsoelectricPoint => f32::from(200u16 + 5u16 * u16::from(idx)) / 100.0,
            BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => {
                let q = i16::from(idx) - 128;
                f32::from(q * 40) / 1000.0
            }
            BiophysicsMetric::NetChargePh74 => {
                let q = i16::from(idx) - 128;
                0.5 * f32::from(q)
            }
            BiophysicsMetric::ShannonEntropyBits | BiophysicsMetric::Uv280Extinction => {
                f32::from(u16::from(idx) * 20) / 1000.0
            }
            BiophysicsMetric::AliphaticIndex => 2.0 * f32::from(idx),
            BiophysicsMetric::CysCount
            | BiophysicsMetric::ProCount
            | BiophysicsMetric::TrpTyrCount
            | BiophysicsMetric::Topology
            | BiophysicsMetric::LongestIdr => f32::from(idx),
            BiophysicsMetric::CysPct | BiophysicsMetric::ProPct | BiophysicsMetric::AromaticPct => {
                0.5 * f32::from(idx)
            }
            BiophysicsMetric::FractionChargedResidues => f32::from(u16::from(idx) * 5) / 1000.0,
            BiophysicsMetric::MolecularWeightDa => 0.0,
        }
    }

    /// Returns the underlying [`BiophysicsMetric`].
    #[inline]
    #[must_use]
    pub const fn metric(&self) -> BiophysicsMetric {
        self.metric
    }

    /// Returns `true` if this predicate requires `seq_len` when evaluating individual
    /// members in `SoaBiophysView` (`MolecularWeightDa` or `ProPct`).
    #[inline]
    #[must_use]
    pub const fn needs_seq_len(&self) -> bool {
        matches!(
            self.metric,
            BiophysicsMetric::MolecularWeightDa | BiophysicsMetric::ProPct
        )
    }

    /// Returns `true` if no representable quantized value can ever satisfy this predicate.
    #[inline]
    #[must_use]
    pub fn is_always_false(&self) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut { active_bins, .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { active_bins, .. }
            | CompiledBiophysRepr::Topology { active_bins, .. }
            | CompiledBiophysRepr::CoupledProPct { active_bins, .. } => *active_bins == 0,
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                exact_da_ivs,
                ..
            } => deca_ivs.is_empty() && exact_da_ivs.is_empty(),
        }
    }

    /// Returns `true` if every representable quantized value satisfies this predicate.
    #[inline]
    #[must_use]
    pub fn is_always_true(&self) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut, domain_mask, ..
            }
            | CompiledBiophysRepr::CoupledProPct {
                lut, domain_mask, ..
            } => lut == domain_mask,
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                overflow_const_verdict,
                ..
            } => {
                deca_ivs.len() == 1
                    && deca_ivs[0] == (0, u16::MAX)
                    && *overflow_const_verdict == Some(true)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => req_biased_by_wy[0] <= 1,
            CompiledBiophysRepr::Topology { active_bins, .. } => *active_bins == 256,
        }
    }

    /// Returns the smallest active `u8` quantized bin (`0..=255`) matched by a `ByteLut` predicate,
    /// or `None` if no bin matches or if `self` is not a `ByteLut`.
    #[inline]
    #[must_use]
    pub const fn min_active_u8_bin(&self) -> Option<u8> {
        let (CompiledBiophysRepr::ByteLut { lut, .. }
        | CompiledBiophysRepr::CoupledProPct { lut, .. }) = &self.repr
        else {
            return None;
        };
        let mut w = 0usize;
        while w < 4 {
            let word = lut[w];
            if word != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w * 64 + word.trailing_zeros() is in 0..=255"
                )]
                let idx = (w as u32 * 64 + word.trailing_zeros()) as u8;
                return Some(idx);
            }
            w += 1;
        }
        None
    }

    /// Returns the smallest active signed `i8` quantized bin (`-127..=127`) matched by a signed
    /// `ByteLut` predicate (`Gravy`, `NetChargePh74`, `MaxHydropathyWindow19`).
    #[inline]
    #[must_use]
    pub const fn min_active_i8_bin(&self) -> Option<i8> {
        let Some(biased) = self.min_active_u8_bin() else {
            return None;
        };
        Some((biased ^ 0x80).cast_signed())
    }

    /// Returns the largest active `u8` quantized bin (`0..=255`) matched by a `ByteLut` predicate,
    /// or `None` if no bin matches or if `self` is not a `ByteLut`.
    #[inline]
    #[must_use]
    pub const fn max_active_u8_bin(&self) -> Option<u8> {
        let (CompiledBiophysRepr::ByteLut { lut, .. }
        | CompiledBiophysRepr::CoupledProPct { lut, .. }) = &self.repr
        else {
            return None;
        };
        let mut w = 4usize;
        while w > 0 {
            w -= 1;
            let word = lut[w];
            if word != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w * 64 + word.ilog2() is in 0..=255"
                )]
                let idx = (w as u32 * 64 + word.ilog2()) as u8;
                return Some(idx);
            }
        }
        None
    }

    /// Returns the largest active signed `i8` quantized bin (`-127..=127`) matched by a signed
    /// `ByteLut` predicate (`Gravy`, `NetChargePh74`, `MaxHydropathyWindow19`).
    #[inline]
    #[must_use]
    pub const fn max_active_i8_bin(&self) -> Option<i8> {
        let Some(biased) = self.max_active_u8_bin() else {
            return None;
        };
        Some((biased ^ 0x80).cast_signed())
    }

    /// Classifies a cluster's [`ClusterBiophysZone`] into [`ZoneMatch::AllMatch`],
    /// [`ZoneMatch::NoneMatch`], or [`ZoneMatch::SomeMayMatch`] in $O(1)$.
    #[inline]
    #[must_use]
    pub fn evaluate_zone(&self, zone: &ClusterBiophysZone) -> ZoneMatch {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let col = col_id.as_usize();
                let lo = zone.min_cols[col];
                let hi = if *col_id == BiophysicsColumnId::CysPct
                    && zone.max_cols[BiophysicsColumnId::CysCount.as_usize()]
                        == BIOPHYS_COUNT_SENTINEL_U8
                {
                    200
                } else {
                    zone.max_cols[col]
                };
                if let Some((p_lo, p_hi)) = *single_interval {
                    let lo_i = i32::from(lo);
                    let hi_i = i32::from(hi);
                    let p_lo_i = i32::from(p_lo);
                    let p_hi_i = i32::from(p_hi);
                    if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                        return ZoneMatch::NoneMatch;
                    }
                    return if ((lo_i - p_lo_i) | (p_hi_i - hi_i)) < 0 {
                        ZoneMatch::SomeMayMatch
                    } else {
                        ZoneMatch::AllMatch
                    };
                }
                if lo > hi {
                    return ZoneMatch::NoneMatch;
                }
                Self::evaluate_zone_byte_lut_multirange(lut, lo, hi)
            }
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                overflow_const_verdict,
                ..
            } => {
                if overflow_const_verdict.is_none() && mw_deca_exact(zone.max_mw_deca_da).is_none()
                {
                    return ZoneMatch::SomeMayMatch;
                }
                Self::evaluate_zone_mw_intervals(deca_ivs, zone.min_mw_deca_da, zone.max_mw_deca_da)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => Self::evaluate_zone_coupled_hydro_wy(
                req_biased_by_wy,
                zone.min_cols[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()],
                zone.max_cols[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()],
                zone.min_cols[BiophysicsColumnId::TrpTyrCount.as_usize()],
                zone.max_cols[BiophysicsColumnId::TrpTyrCount.as_usize()],
            ),
            CompiledBiophysRepr::Topology { mask, .. } => {
                let col = BiophysicsColumnId::Topology.as_usize();
                mask.evaluate_zone_bounds(zone.min_cols[col], zone.max_cols[col])
            }
            CompiledBiophysRepr::CoupledProPct {
                lut,
                single_interval,
                ..
            } => {
                let pro_col = BiophysicsColumnId::ProCount.as_usize();
                Self::evaluate_zone_coupled_pro_pct(
                    lut,
                    *single_interval,
                    zone.min_cols[pro_col],
                    zone.max_cols[pro_col],
                    zone.min_mw_deca_da,
                    zone.max_mw_deca_da,
                    zone.mean_res_mass_q,
                )
            }
        }
    }

    #[inline]
    pub(super) fn evaluate_zone_coupled_pro_pct(
        lut: &[u64; 4],
        single_interval: Option<(u8, u8)>,
        min_pro: u8,
        max_pro: u8,
        min_mw_deca_da: u16,
        max_mw_deca_da: u16,
        mean_res_mass_q: u8,
    ) -> ZoneMatch {
        if min_pro > max_pro || min_mw_deca_da > max_mw_deca_da {
            return ZoneMatch::NoneMatch;
        }
        let (lo, hi) = cluster_pro_pct_q_bounds(
            min_pro,
            max_pro,
            min_mw_deca_da,
            max_mw_deca_da,
            mean_res_mass_q,
        );
        if let Some((p_lo, p_hi)) = single_interval {
            let lo_i = i32::from(lo);
            let hi_i = i32::from(hi);
            let p_lo_i = i32::from(p_lo);
            let p_hi_i = i32::from(p_hi);
            if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                return ZoneMatch::NoneMatch;
            }
            return if ((lo_i - p_lo_i) | (p_hi_i - hi_i)) < 0 {
                ZoneMatch::SomeMayMatch
            } else {
                ZoneMatch::AllMatch
            };
        }
        Self::evaluate_zone_byte_lut_multirange(lut, lo, hi)
    }

    #[inline(never)]
    pub(super) fn evaluate_zone_byte_lut_multirange(lut: &[u64; 4], lo: u8, hi: u8) -> ZoneMatch {
        let mask = bitmask_256_range(lo, hi);
        let h0 = lut[0] & mask[0];
        let h1 = lut[1] & mask[1];
        let h2 = lut[2] & mask[2];
        let h3 = lut[3] & mask[3];
        if (h0 | h1 | h2 | h3) == 0 {
            ZoneMatch::NoneMatch
        } else if h0 == mask[0] && h1 == mask[1] && h2 == mask[2] && h3 == mask[3] {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }

    #[inline]
    pub(super) fn evaluate_zone_mw_intervals(
        ivs: &[(u16, u16)],
        z_min: u16,
        z_max: u16,
    ) -> ZoneMatch {
        if z_min > z_max {
            return ZoneMatch::NoneMatch;
        }
        let mut any_overlap = false;
        for &(lo, hi) in ivs {
            if lo <= z_min && z_max <= hi {
                return ZoneMatch::AllMatch;
            }
            if lo <= z_max && hi >= z_min {
                any_overlap = true;
            }
        }
        if any_overlap {
            ZoneMatch::SomeMayMatch
        } else {
            ZoneMatch::NoneMatch
        }
    }

    #[inline]
    pub(super) fn evaluate_zone_coupled_hydro_wy(
        req_biased_by_wy: &[u8; 32],
        lo_hydro: u8,
        hi_hydro: u8,
        lo_wy: u8,
        hi_wy: u8,
    ) -> ZoneMatch {
        if lo_hydro > hi_hydro || lo_wy > hi_wy {
            return ZoneMatch::NoneMatch;
        }
        let min_req = req_biased_by_wy[(hi_wy as usize).min(31)];
        let max_req = req_biased_by_wy[(lo_wy as usize).min(31)];
        if hi_hydro < min_req {
            ZoneMatch::NoneMatch
        } else if lo_hydro >= max_req {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }

    /// Evaluates this predicate on a single sequence's [`RawSeqBiophys`] record in $O(1)$.
    #[inline]
    #[must_use]
    pub fn evaluate_member(&self, raw: &RawSeqBiophys, seq_len: u16, mean_res_mass_q: u8) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                ..
            } => {
                let idx = match self.metric {
                    BiophysicsMetric::IsoelectricPoint => raw.pi_q,
                    BiophysicsMetric::Gravy => i8_to_u8_biased(raw.gravy_q),
                    BiophysicsMetric::NetChargePh74 => i8_to_u8_biased(raw.charge_q),
                    BiophysicsMetric::ShannonEntropyBits => raw.entropy_q,
                    BiophysicsMetric::AliphaticIndex => raw.ai_q,
                    BiophysicsMetric::CysCount => raw.cys,
                    BiophysicsMetric::ProCount => raw.pro,
                    BiophysicsMetric::TrpTyrCount => raw.trp_tyr,
                    BiophysicsMetric::AromaticPct => raw.aromatic_pct_q,
                    BiophysicsMetric::FractionChargedResidues => raw.fcr_q,
                    BiophysicsMetric::Uv280Extinction => raw.a280_q,
                    BiophysicsMetric::MaxHydropathyWindow19 => i8_to_u8_biased(raw.max_hydro_19_q),
                    BiophysicsMetric::CysPct => super::member_cys_pct_q(raw.cys, seq_len),
                    BiophysicsMetric::Topology => raw.topology_q,
                    BiophysicsMetric::LongestIdr => raw.longest_idr,
                    BiophysicsMetric::ProPct | BiophysicsMetric::MolecularWeightDa => {
                        unreachable!()
                    }
                };
                if let Some((p_lo, p_hi)) = *single_interval {
                    idx >= p_lo && idx <= p_hi
                } else {
                    (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0
                }
            }
            CompiledBiophysRepr::Topology { lut, .. } => {
                let idx = raw.topology_q;
                (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0
            }
            CompiledBiophysRepr::CoupledProPct {
                lut,
                single_interval,
                ..
            } => {
                let idx = member_pro_pct_q(raw.pro, seq_len);
                if let Some((p_lo, p_hi)) = *single_interval {
                    idx >= p_lo && idx <= p_hi
                } else {
                    (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0
                }
            }
            CompiledBiophysRepr::MwDecaIntervals { deca_ivs, .. } => {
                let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
                deca_ivs
                    .iter()
                    .any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let idx = i8_to_u8_biased(raw.max_hydro_19_q);
                idx >= req_biased_by_wy[(raw.trp_tyr as usize).min(31)]
            }
        }
    }

    /// Returns the [`BiophysicsColumnId`] backing this predicate in `SoaBiophysView`
    /// (`MeanResidueMass` for `MolecularWeightDa`, which combines `seq_len` and `MeanResidueMass`).
    #[inline]
    #[must_use]
    pub const fn soa_column_id(&self) -> BiophysicsColumnId {
        match self.metric {
            BiophysicsMetric::IsoelectricPoint => BiophysicsColumnId::IsoelectricPoint,
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            BiophysicsMetric::ShannonEntropyBits => BiophysicsColumnId::ShannonEntropyBits,
            BiophysicsMetric::AliphaticIndex => BiophysicsColumnId::AliphaticIndex,
            BiophysicsMetric::CysCount => BiophysicsColumnId::CysCount,
            BiophysicsMetric::ProCount | BiophysicsMetric::ProPct => BiophysicsColumnId::ProCount,
            BiophysicsMetric::TrpTyrCount => BiophysicsColumnId::TrpTyrCount,
            BiophysicsMetric::AromaticPct => BiophysicsColumnId::AromaticPct,
            BiophysicsMetric::FractionChargedResidues => {
                BiophysicsColumnId::FractionChargedResidues
            }
            BiophysicsMetric::Uv280Extinction => BiophysicsColumnId::Uv280Extinction,
            BiophysicsMetric::MaxHydropathyWindow19 => BiophysicsColumnId::MaxHydropathyWindow19,
            BiophysicsMetric::CysPct => BiophysicsColumnId::CysPct,
            BiophysicsMetric::Topology => BiophysicsColumnId::Topology,
            BiophysicsMetric::LongestIdr => BiophysicsColumnId::LongestIdr,
            BiophysicsMetric::MolecularWeightDa => BiophysicsColumnId::MeanResidueMass,
        }
    }

    /// Computes the deduplicated [` crate::types::BiophysColumnMask`] of all `SoaBiophysView`
    /// columns referenced by `preds` in $O(|preds|)$ with zero heap allocation (`INV-MADVISE-ADT-5`).
    #[inline]
    #[must_use]
    pub fn column_mask(preds: &[Self]) -> crate::types::BiophysColumnMask {
        let mut mask = crate::types::BiophysColumnMask::EMPTY;
        for p in preds {
            mask.insert(p.soa_column_id());
            if matches!(p.repr, CompiledBiophysRepr::CoupledHydro19TrpTyr { .. }) {
                mask.insert(BiophysicsColumnId::TrpTyrCount);
            }
        }
        mask
    }

    /// Returns the [`BiophysicsColumnId`] backing this predicate (`None` for `MolecularWeightDa`
    /// and `ProPct`, which combine `seq_len` with `MeanResidueMass` or `ProCount`).
    #[inline]
    #[must_use]
    pub const fn column_id(&self) -> Option<BiophysicsColumnId> {
        match self.metric {
            BiophysicsMetric::IsoelectricPoint => Some(BiophysicsColumnId::IsoelectricPoint),
            BiophysicsMetric::Gravy => Some(BiophysicsColumnId::Gravy),
            BiophysicsMetric::NetChargePh74 => Some(BiophysicsColumnId::NetChargePh74),
            BiophysicsMetric::ShannonEntropyBits => Some(BiophysicsColumnId::ShannonEntropyBits),
            BiophysicsMetric::AliphaticIndex => Some(BiophysicsColumnId::AliphaticIndex),
            BiophysicsMetric::CysCount => Some(BiophysicsColumnId::CysCount),
            BiophysicsMetric::ProCount => Some(BiophysicsColumnId::ProCount),
            BiophysicsMetric::TrpTyrCount => Some(BiophysicsColumnId::TrpTyrCount),
            BiophysicsMetric::AromaticPct => Some(BiophysicsColumnId::AromaticPct),
            BiophysicsMetric::FractionChargedResidues => {
                Some(BiophysicsColumnId::FractionChargedResidues)
            }
            BiophysicsMetric::Uv280Extinction => Some(BiophysicsColumnId::Uv280Extinction),
            BiophysicsMetric::MaxHydropathyWindow19 => {
                Some(BiophysicsColumnId::MaxHydropathyWindow19)
            }
            BiophysicsMetric::CysPct => Some(BiophysicsColumnId::CysPct),
            BiophysicsMetric::Topology => Some(BiophysicsColumnId::Topology),
            BiophysicsMetric::LongestIdr => Some(BiophysicsColumnId::LongestIdr),
            BiophysicsMetric::ProPct | BiophysicsMetric::MolecularWeightDa => None,
        }
    }

    #[inline]
    pub(super) fn evaluate_soa_chunk64_unmasked(
        &self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        base_seq_idx: usize,
        n: usize,
    ) -> u64 {
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.evaluate_soa_chunk64_with_active_mask(
            SoaChunk64EvalCtx {
                soa,
                seq_lens,
                base_seq_idx,
                n,
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: None,
                req_intact_n: None,
                req_intact_c: None,
            },
            valid_mask,
        )
    }

    #[inline]
    pub(super) fn evaluate_soa_chunk64_with_active_mask(
        &self,
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                soa_interval,
                col_id,
                ..
            } => {
                let full_col = ctx.soa.column(*col_id);
                let mut mask = if let Some((soa_lo, soa_hi)) = *soa_interval {
                    if let Some(chunk) = full_col
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>())
                    {
                        eval_u8_range_mask64_exact(chunk, soa_lo, soa_hi)
                    } else {
                        let simd_len = (full_col.len().saturating_sub(ctx.base_seq_idx))
                            .min(ctx.n.next_multiple_of(32).min(64));
                        eval_u8_range_mask64(
                            &full_col[ctx.base_seq_idx..ctx.base_seq_idx + simd_len],
                            soa_lo,
                            soa_hi,
                        )
                    }
                } else {
                    let col_slice = &full_col[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
                    eval_u8_lut_mask64(col_slice, lut)
                };
                if *col_id == BiophysicsColumnId::CysPct
                    && ctx
                        .soa
                        .overflow()
                        .is_none_or(|ovf| !ovf.cys_entries().0.is_empty())
                {
                    Self::patch_cys_pct_sentinels_chunk64(
                        ctx,
                        full_col,
                        lut,
                        *single_interval,
                        active_mask,
                        &mut mask,
                    );
                }
                mask
            }
            CompiledBiophysRepr::Topology { lut, .. } => {
                let full_col = ctx.soa.column(BiophysicsColumnId::Topology);
                let col_slice = &full_col[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
                eval_u8_lut_mask64(col_slice, lut)
            }
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                exact_da_ivs,
                overflow_const_verdict,
            } => Self::evaluate_soa_mw_chunk64(
                MwEvalSpec {
                    deca_ivs,
                    exact_da_ivs,
                    overflow_const_verdict: *overflow_const_verdict,
                },
                ctx,
                active_mask,
            ),
            CompiledBiophysRepr::CoupledProPct {
                lut,
                single_interval,
                ..
            } => Self::evaluate_soa_pro_pct_chunk64(ctx, lut, *single_interval, active_mask),
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let full_hydro = ctx.soa.column(BiophysicsColumnId::MaxHydropathyWindow19);
                let full_wy = ctx.soa.column(BiophysicsColumnId::TrpTyrCount);
                if let (Some(hydro_chunk), Some(wy_chunk)) = (
                    full_hydro
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>()),
                    full_wy
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>()),
                ) {
                    eval_u8_coupled_lut32_ge_mask64_exact(hydro_chunk, wy_chunk, req_biased_by_wy)
                } else {
                    eval_u8_coupled_lut32_ge_mask64(
                        &full_hydro[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n],
                        &full_wy[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n],
                        req_biased_by_wy,
                    )
                }
            }
        }
    }

    #[inline]
    fn patch_cys_pct_sentinels_chunk64(
        ctx: SoaChunk64EvalCtx<'_>,
        full_col: &[u8],
        lut: &[u64; 4],
        single_interval: Option<(u8, u8)>,
        active_mask: u64,
        mask: &mut u64,
    ) {
        let cys_slice = &ctx.soa.column(BiophysicsColumnId::CysCount)
            [ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        let mut sat = eval_u8_range_mask64(
            cys_slice,
            BIOPHYS_COUNT_SENTINEL_U8,
            BIOPHYS_COUNT_SENTINEL_U8,
        ) & active_mask;
        if sat == 0 {
            return;
        }
        let len_slice = &ctx.seq_lens[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        while sat != 0 {
            let i = sat.trailing_zeros() as usize;
            sat &= sat - 1;
            let abs_idx = ctx.base_seq_idx + i;
            if eval_pct_sentinel_member(
                ctx.soa,
                true,
                abs_idx,
                len_slice[i],
                full_col[abs_idx],
                lut,
                single_interval,
            ) {
                *mask |= 1u64 << i;
            } else {
                *mask &= !(1u64 << i);
            }
        }
    }

    #[inline]
    fn evaluate_soa_pro_pct_chunk64(
        ctx: SoaChunk64EvalCtx<'_>,
        lut: &[u64; 4],
        single_interval: Option<(u8, u8)>,
        active_mask: u64,
    ) -> u64 {
        let pro_slice = &ctx.soa.column(BiophysicsColumnId::ProCount)
            [ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        let len_slice = &ctx.seq_lens[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        let mut mask = 0u64;
        let mut rem = active_mask;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let pro = pro_slice[i];
            let seq_len = len_slice[i];
            let matched = if pro == BIOPHYS_COUNT_SENTINEL_U8 {
                eval_pct_sentinel_member(
                    ctx.soa,
                    false,
                    ctx.base_seq_idx + i,
                    seq_len,
                    member_pro_pct_q(pro, seq_len),
                    lut,
                    single_interval,
                )
            } else {
                pct_lut_contains(lut, single_interval, member_pro_pct_q(pro, seq_len))
            };
            if matched {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    #[inline]
    pub(super) fn evaluate_soa_mw_chunk64(
        spec: MwEvalSpec<'_>,
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        let len_slice = &ctx.seq_lens[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        let mut mask = 0u64;
        let mut rem = active_mask;
        if let Some(mass_q) = ctx.fixed_cluster_mass_q {
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if spec.matches_member(ctx.soa, ctx.base_seq_idx + i, len_slice[i], mass_q) {
                    mask |= 1u64 << i;
                }
            }
            return mask;
        }
        let multi_end = ctx.soa.multi_member_seq_end();
        let singleton_mass_col = ctx.soa.singleton_mean_res_mass_col();
        if ctx.base_seq_idx >= multi_end {
            let sing_base = ctx.base_seq_idx - multi_end;
            let mass_slice = &singleton_mass_col[sing_base..sing_base + ctx.n];
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if spec.matches_member(ctx.soa, ctx.base_seq_idx + i, len_slice[i], mass_slice[i]) {
                    mask |= 1u64 << i;
                }
            }
            return mask;
        }
        let cluster_masses = ctx.soa.cluster_mean_res_mass_q();
        let mut c_idx = usize::MAX;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let abs_idx = ctx.base_seq_idx + i;
            let mass_q = if abs_idx >= multi_end {
                singleton_mass_col
                    .get(abs_idx - multi_end)
                    .copied()
                    .unwrap_or(0)
            } else if !ctx.cluster_seq_offsets.is_empty() {
                if c_idx == usize::MAX {
                    c_idx = ctx
                        .cluster_seq_offsets
                        .partition_point(|&off| (off as usize) <= abs_idx)
                        .saturating_sub(1);
                } else {
                    while c_idx + 1 < ctx.cluster_seq_offsets.len()
                        && (ctx.cluster_seq_offsets[c_idx + 1] as usize) <= abs_idx
                    {
                        c_idx += 1;
                    }
                }
                cluster_masses.get(c_idx).copied().unwrap_or(0)
            } else {
                0
            };
            if spec.matches_member(ctx.soa, abs_idx, len_slice[i], mass_q) {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    /// Evaluates this predicate across a slice of up to 64 contiguous sequence entries starting at
    /// `base_seq_idx` in `soa`, returning a `u64` bitmask (`bit k == 1` iff sequence `base_seq_idx + k` matches).
    ///
    /// Uses 32-wide AVX2 (`eval_u8_range_mask64_exact` / `eval_u8_range_mask64`) for single-interval
    /// predicates over any of the 13 direct `1 B/seq` `SoA` columns (including precomputed `CysPct`),
    /// touching only `1 B/seq` instead of `12 B/seq`.
    #[inline]
    #[must_use]
    pub fn evaluate_soa_chunk64(
        &self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.evaluate_soa_chunk64_unmasked(soa, seq_lens, base_seq_idx, n) & valid_mask
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) enum PreboundBytePred<'a> {
    SingleInterval { col: &'a [u8], lo: u8, span: u8 },
    BitLut { col: &'a [u8], lut: [u64; 4] },
}

/// Pre-bound centroid/member biophysics evaluator that resolves `&'a [u8]` column slices once
/// outside hot loops, eliminating per-centroid enum dispatch and 2D column table indexing
/// (`INV-CENTROID-PREBOUND-BIOPHYS-3`).
#[derive(Clone, Debug)]
pub struct CentroidBiophysEvaluator<'a> {
    pub(super) soa: &'a SoaBiophysView<'a>,
    pub(super) num_seqs: usize,
    pub(super) byte_preds: Vec<PreboundBytePred<'a>>,
    pub(super) complex_preds: Vec<&'a CompiledBiophysPredicate>,
}

impl<'a> CentroidBiophysEvaluator<'a> {
    /// Pre-binds `preds` against the planar columns of `soa`.
    #[inline]
    #[must_use]
    pub fn new(soa: &'a SoaBiophysView<'a>, preds: &'a [CompiledBiophysPredicate]) -> Self {
        let mut byte_preds = Vec::with_capacity(preds.len());
        let mut complex_preds = Vec::new();
        for cp in preds {
            match &cp.repr {
                CompiledBiophysRepr::ByteLut {
                    lut,
                    single_interval,
                    col_id,
                    ..
                } => {
                    if *col_id == BiophysicsColumnId::CysPct
                        && soa
                            .overflow()
                            .is_none_or(|ovf| !ovf.cys_entries().0.is_empty())
                    {
                        complex_preds.push(cp);
                    } else {
                        let col = soa.column(*col_id);
                        if let Some((lo, hi)) = *single_interval {
                            byte_preds.push(PreboundBytePred::SingleInterval {
                                col,
                                lo,
                                span: hi.wrapping_sub(lo),
                            });
                        } else {
                            byte_preds.push(PreboundBytePred::BitLut { col, lut: *lut });
                        }
                    }
                }
                CompiledBiophysRepr::Topology { lut, .. } => {
                    let col = soa.column(BiophysicsColumnId::Topology);
                    byte_preds.push(PreboundBytePred::BitLut { col, lut: *lut });
                }
                CompiledBiophysRepr::MwDecaIntervals { .. }
                | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. }
                | CompiledBiophysRepr::CoupledProPct { .. } => {
                    complex_preds.push(cp);
                }
            }
        }
        Self {
            soa,
            num_seqs: soa.num_seqs(),
            byte_preds,
            complex_preds,
        }
    }

    /// Returns `true` if no biophysical predicates are active.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.byte_preds.is_empty() && self.complex_preds.is_empty()
    }

    /// Evaluates all pre-bound predicates for sequence `seq_idx` (`seq_len`), short-circuiting
    /// on the first non-matching column (`INV-BIOPHYS-LAZY-MEAN-MASS`).
    #[inline]
    #[must_use]
    pub fn matches(&self, seq_idx: usize, seq_len: u16) -> bool {
        if !self.matches_byte_preds(seq_idx) {
            return false;
        }
        if !self.complex_preds.is_empty() {
            let mass_q = if seq_idx >= self.soa.multi_member_seq_end() {
                self.soa
                    .singleton_mean_res_mass_col()
                    .get(seq_idx - self.soa.multi_member_seq_end())
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            return self.matches_complex_slow(seq_idx, seq_len, mass_q);
        }
        true
    }

    /// Evaluates all pre-bound predicates for Range A cluster centroid `c_idx` (`seq_idx`, `seq_len`),
    /// resolving `cluster_mean_res_mass_q` lazily only when `complex_preds` is non-empty (`INV-BIOPHYS-LAZY-MEAN-MASS`).
    #[inline]
    #[must_use]
    pub fn matches_cluster_centroid(&self, c_idx: usize, seq_idx: usize, seq_len: u16) -> bool {
        if !self.matches_byte_preds(seq_idx) {
            return false;
        }
        if !self.complex_preds.is_empty() {
            let mass_q = self
                .soa
                .cluster_mean_res_mass_q()
                .get(c_idx)
                .copied()
                .unwrap_or(0);
            return self.matches_complex_slow(seq_idx, seq_len, mass_q);
        }
        true
    }

    /// Evaluates all pre-bound predicates for sequence `seq_idx` (`seq_len`) with explicit `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub fn matches_with_mass(&self, seq_idx: usize, seq_len: u16, mean_res_mass_q: u8) -> bool {
        if !self.matches_byte_preds(seq_idx) {
            return false;
        }
        if !self.complex_preds.is_empty() {
            return self.matches_complex_slow(seq_idx, seq_len, mean_res_mass_q);
        }
        true
    }

    #[inline]
    fn matches_byte_preds(&self, seq_idx: usize) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        for bp in &self.byte_preds {
            match bp {
                PreboundBytePred::SingleInterval { col, lo, span } => {
                    if col[seq_idx].wrapping_sub(*lo) > *span {
                        return false;
                    }
                }
                PreboundBytePred::BitLut { col, lut } => {
                    let val = col[seq_idx];
                    if (lut[(val >> 6) as usize] & (1u64 << (val & 63))) == 0 {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[inline(never)]
    pub(super) fn matches_complex_slow(
        &self,
        seq_idx: usize,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> bool {
        for &cp in &self.complex_preds {
            if !self
                .soa
                .evaluate_member_complex(cp, seq_idx, seq_len, mean_res_mass_q)
            {
                return false;
            }
        }
        true
    }
}
