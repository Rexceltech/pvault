//! Unified Karlin–Altschul E-Value Policy SSOT & Short-Query Range-A Sweep Policy
//! (`pvault_query::reader::search::evalue_policy`).
//!
//! Consolidates all Pass-1, Pass-2/3, A2 orphan-sweep, and `certify_primary_self_skip`
//! E-value thresholds and pre-DP score floors into a single value-type SSOT (`Pass2EValuePolicy`)
//! that guarantees algebraic prefilter-to-gate dominance (`INV-EVALUE-POLICY-DOMINANCE-1`) and
//! strictly monotonic, cliff-free short-query E-value & diagonal-floor tapering across `40..=100 aa`
//! (`INV-SHORT-QUERY-SMOOTH-TAPER-1`).

use super::prefilter::TwilightAcceptancePolicy;
use super::{
    EXCISED_HOST_MAX_E_VALUE, MULTIDOMAIN_UNIT_MAX_E_VALUE, PASS2_DEEP_TWILIGHT_MAX_E_VALUE,
    PASS2_SHORT_QUERY_MAX_E_VALUE, PASS2_TWILIGHT_MAX_E_VALUE,
};
use pvault_core::search::{
    CalibratedKaModel, EValueThreshold, HomologSearchPassMode, min_raw_score_for_e_value_with_model,
};

/// Closed stage discriminator for [`Pass2EValuePolicy`] score-floor and acceptance checks.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum SearchEValueStage {
    Pass1Blosum62,
    Pass2Pssm(TwilightAcceptancePolicy),
}

/// Cohesive per-hit parameters for [`Pass2EValuePolicy::passes_final_e_value_gate`].
#[derive(Copy, Clone, Debug)]
pub(super) struct FinalEValueGateInput {
    pub(super) centroid_len: u16,
    pub(super) ka_e_value: f64,
    pub(super) effective_pct: u8,
    pub(super) pct_id_aligned: u8,
    pub(super) passes_global_cov: bool,
    pub(super) passes_domain_unit: bool,
}

/// Lower query-length anchor (`40 aa`) for smooth short-query E-value and diagonal-floor tapers.
pub(super) const SHORT_QUERY_TAPER_MIN_LEN: usize = 40;

/// Upper query-length anchor (`100 aa`) where all short-query tapers converge continuously to
/// standard long-query thresholds (`0 ms` overhead and strict `1e-3` deep-twilight/A2 caps for `L >= 100`).
pub(super) const SHORT_QUERY_TAPER_MAX_LEN: usize = 100;

/// Shoulder length (`65 aa < 100 aa`) for A2 `OrphanCentroidSweep` hits with `pct_id_aligned >= min_pct_id`
/// under `TwoPassForced | ThreePassIterative`, smoothly log-linearly decaying from `1e-1` at `L <= 65`
/// down to `1e-3` at `L = 100`.
pub(super) const ORPHAN_ALIGNED_PCT_SHOULDER_LEN: usize = 65;

/// Smooth, strictly monotonic log-linear E-value interpolation from `upper_ev` at
/// `query_len <= shoulder_len` down to `lower_ev` at `query_len >= SHORT_QUERY_TAPER_MAX_LEN` (`100`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "query lengths <= 100 fit exactly in f64 mantissa"
)]
pub(super) fn short_query_log_linear_ev_cap_between(
    query_len: usize,
    shoulder_len: usize,
    upper_ev: f64,
    lower_ev: f64,
) -> f64 {
    debug_assert!(shoulder_len < SHORT_QUERY_TAPER_MAX_LEN);
    debug_assert!(upper_ev >= lower_ev && lower_ev > 0.0);
    if query_len <= shoulder_len {
        return upper_ev;
    }
    if query_len >= SHORT_QUERY_TAPER_MAX_LEN {
        return lower_ev;
    }
    let span = (SHORT_QUERY_TAPER_MAX_LEN - shoulder_len) as f64;
    let frac = (query_len - shoulder_len) as f64 / span;
    let log_hi = upper_ev.log10();
    let log_lo = lower_ev.log10();
    10.0_f64.powf(log_hi + (log_lo - log_hi) * frac)
}

/// Log-linear interpolation from `PASS2_TWILIGHT_MAX_E_VALUE` (`1e-1`) at `L <= shoulder_len`
/// down to `PASS2_DEEP_TWILIGHT_MAX_E_VALUE` (`1e-3`) at `L >= SHORT_QUERY_TAPER_MAX_LEN` (`100`),
/// strictly monotonically non-increasing and continuous at both endpoints.
#[inline]
#[must_use]
pub(super) fn short_query_log_linear_ev_cap(query_len: usize, shoulder_len: usize) -> f64 {
    short_query_log_linear_ev_cap_between(
        query_len,
        shoulder_len,
        PASS2_TWILIGHT_MAX_E_VALUE,
        PASS2_DEEP_TWILIGHT_MAX_E_VALUE,
    )
}

/// Single Source of Truth (SSOT) for Karlin–Altschul E-value ceilings and matching pre-DP raw
/// half-bit score floors across Pass 1, Pass 2/3, A2 orphan sweeps, and self-skip certification.
#[derive(Copy, Clone, Debug)]
pub(super) struct Pass2EValuePolicy {
    pub(super) full_query_len: usize,
    pub(super) full_query_len_u16: u16,
    pub(super) min_pct_id: u8,
    pub(super) pass_mode: HomologSearchPassMode,
    pub(super) user_max_e_value: Option<EValueThreshold>,
    pub(super) widened_host_max_e_value: Option<f64>,
    pub(super) native_max_centroid_len: u16,
    pub(super) db_total_residues: u64,
    pub(super) db_num_seqs: u64,
}

impl Pass2EValuePolicy {
    /// Returns `true` iff smooth `40..=100 aa` deep-twilight / A2 short-query E-value relaxation
    /// is enabled (`TwoPassForced | ThreePassIterative`, protected downstream by Lever 1 `qsc`
    /// filtering; disabled on `TwoPassAdaptive` / `SinglePassFast` to preserve strict `1e-3`
    /// specificity on `construct_audit` and default `search_homologs`).
    #[inline]
    #[must_use]
    pub(super) const fn short_query_relaxation_enabled(&self) -> bool {
        matches!(
            self.pass_mode,
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
        )
    }

    #[inline]
    #[must_use]
    const fn is_widened_host(&self, centroid_len: u16) -> Option<f64> {
        if centroid_len > self.native_max_centroid_len {
            self.widened_host_max_e_value
        } else {
            None
        }
    }

    /// Computes the effective A2 `OrphanCentroidSweep` global-coverage E-value ceiling, always
    /// clamped by `user_max_e_value` if specified.
    ///
    /// Under `TwoPassForced | ThreePassIterative`, hits with `pct_id_aligned >= min_pct_id` taper
    /// smoothly from `1e-1` at `L <= 65` down to `EXCISED_HOST_MAX_E_VALUE` (`1e-2`) at `L >= 100`
    /// (aligned with downstream canonical `MMseqs2 --qsc 0.8` + `qsc_gapped >= 0.4` filtering),
    /// while `< min_pct_id`, partial-coverage hits, and all `TwoPassAdaptive | SinglePassFast`
    /// queries remain strictly at `<= 1e-3`.
    #[inline]
    #[must_use]
    fn orphan_global_ev_cap(&self, meets_min_pct_id: bool) -> f64 {
        let base = if self.short_query_relaxation_enabled() {
            if meets_min_pct_id {
                short_query_log_linear_ev_cap_between(
                    self.full_query_len,
                    ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    PASS2_TWILIGHT_MAX_E_VALUE,
                    EXCISED_HOST_MAX_E_VALUE,
                )
            } else {
                short_query_log_linear_ev_cap(self.full_query_len, SHORT_QUERY_TAPER_MIN_LEN)
            }
        } else {
            PASS2_DEEP_TWILIGHT_MAX_E_VALUE
        };
        self.user_max_e_value.map_or(base, |u| u.get().min(base))
    }

    /// Computes the non-orphan Pass-2/3 global-coverage twilight E-value cap when
    /// `user_max_e_value` is `None`.
    #[inline]
    #[must_use]
    fn non_orphan_pass2_global_ev_cap(&self, effective_pct: u8, pct_id_aligned: u8) -> f64 {
        let l = self.full_query_len;
        if pct_id_aligned >= self.min_pct_id {
            if l < SHORT_QUERY_TAPER_MIN_LEN {
                PASS2_SHORT_QUERY_MAX_E_VALUE
            } else {
                PASS2_TWILIGHT_MAX_E_VALUE
            }
        } else if effective_pct >= self.min_pct_id {
            if l < SHORT_QUERY_TAPER_MIN_LEN {
                PASS2_SHORT_QUERY_MAX_E_VALUE
            } else if self.short_query_relaxation_enabled() {
                short_query_log_linear_ev_cap(l, SHORT_QUERY_TAPER_MIN_LEN)
            } else {
                PASS2_DEEP_TWILIGHT_MAX_E_VALUE
            }
        } else if self.short_query_relaxation_enabled() {
            short_query_log_linear_ev_cap(l, SHORT_QUERY_TAPER_MIN_LEN)
        } else {
            PASS2_DEEP_TWILIGHT_MAX_E_VALUE
        }
    }

    /// Exact permissive Karlin–Altschul raw score pre-DP reject floor for `(stage, centroid_len, model)`.
    ///
    /// Guaranteed by construction (`INV-EVALUE-POLICY-DOMINANCE-1`) to never exceed the minimum
    /// raw score accepted by [`Self::passes_final_e_value_gate`] under `model` for any hit at
    /// `(stage, centroid_len)`.
    #[inline]
    #[must_use]
    pub(super) fn prefilter_min_raw_score_with_model(
        &self,
        stage: SearchEValueStage,
        centroid_len: u16,
        model: CalibratedKaModel,
    ) -> i32 {
        if let Some(host_cap) = self.is_widened_host(centroid_len) {
            return min_raw_score_for_e_value_with_model(
                self.full_query_len_u16,
                centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
                host_cap,
                model,
            )
            .max(1);
        }

        match stage {
            SearchEValueStage::Pass1Blosum62 => {
                if let Some(user_ev) = self.user_max_e_value {
                    let floor = min_raw_score_for_e_value_with_model(
                        self.full_query_len_u16,
                        centroid_len,
                        self.db_total_residues,
                        self.db_num_seqs,
                        user_ev.get(),
                        model,
                    );
                    if self.min_pct_id > 0 {
                        floor.max(1)
                    } else {
                        floor
                    }
                } else if self.min_pct_id == 0 {
                    i32::MIN
                } else if self.full_query_len < SHORT_QUERY_TAPER_MIN_LEN {
                    // Preserves unbounded E-value short-peptide (`pct_id_aligned >= 60`) acceptance.
                    1
                } else {
                    min_raw_score_for_e_value_with_model(
                        self.full_query_len_u16,
                        centroid_len,
                        self.db_total_residues,
                        self.db_num_seqs,
                        PASS2_TWILIGHT_MAX_E_VALUE,
                        model,
                    )
                    .max(1)
                }
            }
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep) => {
                // `meets_min_pct_id = true` is the supremum over both identity branches.
                let max_ev = self.orphan_global_ev_cap(true);
                min_raw_score_for_e_value_with_model(
                    self.full_query_len_u16,
                    centroid_len,
                    self.db_total_residues,
                    self.db_num_seqs,
                    max_ev,
                    model,
                )
                .max(1)
            }
            SearchEValueStage::Pass2Pssm(
                TwilightAcceptancePolicy::StrictKmerPrefilter
                | TwilightAcceptancePolicy::PssmShortlistFloor,
            ) => {
                let max_ev = if let Some(user_ev) = self.user_max_e_value {
                    user_ev.get()
                } else if self.full_query_len < SHORT_QUERY_TAPER_MIN_LEN {
                    PASS2_SHORT_QUERY_MAX_E_VALUE
                } else {
                    PASS2_TWILIGHT_MAX_E_VALUE
                };
                min_raw_score_for_e_value_with_model(
                    self.full_query_len_u16,
                    centroid_len,
                    self.db_total_residues,
                    self.db_num_seqs,
                    max_ev,
                    model,
                )
                .max(1)
            }
        }
    }

    /// Exact permissive Karlin–Altschul raw half-bit pre-DP reject floor for `(stage, centroid_len)`
    /// under standard BLOSUM62 `(11, 1)` parameters.
    #[inline]
    #[must_use]
    pub(super) fn prefilter_min_half_bits(
        &self,
        stage: SearchEValueStage,
        centroid_len: u16,
    ) -> i32 {
        self.prefilter_min_raw_score_with_model(
            stage,
            centroid_len,
            CalibratedKaModel::BLOSUM62_GAPPED_11_1,
        )
    }

    /// Evaluates the authoritative final Karlin–Altschul E-value acceptance gate across all stages
    /// using the total 4-tier precedence hierarchy:
    /// 1. Widened excised-domain host containment (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
    /// 2. `Pass1Blosum62` (`user_max_e_value`, `min_pct_id == 0`, `< 40 aa`, `>= 40 aa`).
    /// 3. `Pass2Pssm(OrphanCentroidSweep)` (mode-scoped smooth `40..=100 aa` cap, clamped by `user_max_e_value`).
    /// 4. `Pass2Pssm(StrictKmerPrefilter | PssmShortlistFloor)` (`user_max_e_value`, `!passes_global_cov`, 3-branch global twilight cap).
    #[inline]
    #[must_use]
    pub(super) fn passes_final_e_value_gate(
        &self,
        stage: SearchEValueStage,
        input: &FinalEValueGateInput,
    ) -> bool {
        let valid_ev = input.ka_e_value.is_finite() && input.ka_e_value >= 0.0;
        if let Some(host_cap) = self.is_widened_host(input.centroid_len) {
            let req = if input.passes_global_cov {
                host_cap
            } else {
                host_cap.min(MULTIDOMAIN_UNIT_MAX_E_VALUE)
            };
            return valid_ev && input.ka_e_value <= req;
        }

        match stage {
            SearchEValueStage::Pass1Blosum62 => {
                if let Some(user_ev) = self.user_max_e_value {
                    return valid_ev && input.ka_e_value <= user_ev.get();
                }
                if self.min_pct_id == 0 {
                    return true;
                }
                if !valid_ev {
                    return false;
                }
                if self.full_query_len < SHORT_QUERY_TAPER_MIN_LEN {
                    input.passes_global_cov
                        && (input.ka_e_value <= PASS2_SHORT_QUERY_MAX_E_VALUE
                            || input.pct_id_aligned >= 60)
                } else {
                    (input.passes_global_cov && input.ka_e_value <= PASS2_TWILIGHT_MAX_E_VALUE)
                        || (input.passes_domain_unit
                            && input.ka_e_value <= MULTIDOMAIN_UNIT_MAX_E_VALUE)
                }
            }
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep) => {
                if !valid_ev {
                    return false;
                }
                let base_cap = self.orphan_global_ev_cap(input.pct_id_aligned >= self.min_pct_id);
                let req = if input.passes_global_cov {
                    base_cap
                } else {
                    base_cap.min(MULTIDOMAIN_UNIT_MAX_E_VALUE)
                };
                input.ka_e_value <= req
            }
            SearchEValueStage::Pass2Pssm(
                TwilightAcceptancePolicy::StrictKmerPrefilter
                | TwilightAcceptancePolicy::PssmShortlistFloor,
            ) => {
                if !valid_ev {
                    return false;
                }
                if let Some(user_ev) = self.user_max_e_value {
                    return input.ka_e_value <= user_ev.get();
                }
                if !input.passes_global_cov {
                    return input.ka_e_value <= MULTIDOMAIN_UNIT_MAX_E_VALUE;
                }
                let cap =
                    self.non_orphan_pass2_global_ev_cap(input.effective_pct, input.pct_id_aligned);
                input.ka_e_value <= cap
            }
        }
    }

    /// Helper computing the effective widened-host E-value ceiling (`min(user_max_ev, 1e-2)`).
    #[inline]
    #[must_use]
    pub(super) fn effective_host_cap_for(user_max_e_value: Option<EValueThreshold>) -> f64 {
        user_max_e_value.map_or(EXCISED_HOST_MAX_E_VALUE, |u| {
            u.get().min(EXCISED_HOST_MAX_E_VALUE)
        })
    }
}

/// Closed ADT classifying why (if at all) the A2 PSSM 3-mer `CentroidArena` sweep activates.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum OrphanSweepTrigger {
    Disabled = 0,
    OrphanHitSparse = 1,
    TwilightMemberSparse = 2,
    ShortQueryRemoteBreadthSparse = 3,
}

impl OrphanSweepTrigger {
    #[inline]
    #[must_use]
    pub(super) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

/// Cohesive inputs for [`ShortQuerySweepPolicy::classify_trigger`].
#[derive(Copy, Clone, Debug)]
pub(super) struct OrphanSweepTriggerInput {
    pub(super) query_len: usize,
    pub(super) min_pct_id: u8,
    pub(super) pass_mode: HomologSearchPassMode,
    pub(super) local_hits: usize,
    pub(super) external_seed_count: usize,
    pub(super) total_members: u32,
    pub(super) remote_members: u32,
}

/// Cohesive empirical prefilter policy (short-domain $k$-mer sparsity analog of `blastp-short`)
/// replacing scattered `ORPHAN_FALLBACK_*` constants and governing smooth cliff-free short-query
/// (`40..=100 aa`) Range-A 3-mer triggers and length-scaled `min_diag_floor`
/// (`INV-SHORT-QUERY-SMOOTH-TAPER-1`).
///
/// Short globular domains (`< 100 aa`) emit fewer 7-mer open syncmers than full-length proteins
/// and therefore suffer higher Pass-1/2 seed dropout on remote (`< 45%` ID) homologs; smoothly
/// lowering `min_diag_floor` (`22 -> 16`) and gating a native-length Range-A 3-mer sweep on
/// remote-member breadth recovers remote homologs while keeping `L >= 100` queries at `0 ms`
/// extra cost and skipping already-deep short families.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ShortQuerySweepPolicy {
    pub(super) min_query_len: usize,
    pub(super) max_min_pct_id: u8,
    pub(super) range_a_hit_ceiling: usize,
    pub(super) sparse_member_hit_ceiling: usize,
    pub(super) sparse_member_ceiling: u32,
    pub(super) range_b_hit_ceiling: usize,
    pub(super) short_query_remote_pct_id_cutoff: u8,
    pub(super) short_query_remote_shoulder_len: usize,
    pub(super) short_query_remote_max_members: u32,
    pub(super) short_query_max_total_hits: usize,
    pub(super) short_query_min_diag_floor: u16,
    pub(super) base_min_diag_floor: u16,
}

impl ShortQuerySweepPolicy {
    pub(super) const DEFAULT: Self = Self {
        min_query_len: 20,
        max_min_pct_id: 50,
        range_a_hit_ceiling: 32,
        sparse_member_hit_ceiling: 256,
        sparse_member_ceiling: 3_000,
        range_b_hit_ceiling: 8,
        short_query_remote_pct_id_cutoff: 45,
        short_query_remote_shoulder_len: 60,
        short_query_remote_max_members: 3_000,
        short_query_max_total_hits: 512,
        short_query_min_diag_floor: 16,
        base_min_diag_floor: 22,
    };

    /// Smooth, monotonically non-decreasing integer 3-mer diagonal floor across `40..=100 aa`:
    /// `16` at `L <= 40` tapering linearly to `22` at `L >= 100` (`0` change for `L >= 100`).
    #[inline]
    #[must_use]
    pub(super) const fn min_diag_floor(&self, query_len: usize) -> u16 {
        if query_len <= SHORT_QUERY_TAPER_MIN_LEN {
            return self.short_query_min_diag_floor;
        }
        if query_len >= SHORT_QUERY_TAPER_MAX_LEN {
            return self.base_min_diag_floor;
        }
        let delta = self
            .base_min_diag_floor
            .saturating_sub(self.short_query_min_diag_floor) as usize;
        let span = SHORT_QUERY_TAPER_MAX_LEN - SHORT_QUERY_TAPER_MIN_LEN;
        let step = ((query_len - SHORT_QUERY_TAPER_MIN_LEN) * delta) / span;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "step <= delta <= base_min_diag_floor (22), fits in u16"
        )]
        {
            self.short_query_min_diag_floor + (step as u16)
        }
    }

    /// Smooth, monotonically non-increasing remote-member (`pct_id_aligned < 45%`) breadth ceiling
    /// across `60..=100 aa`: `3,000` for `L <= 60`, linearly tapering to `0` at `L >= 100` (zero
    /// cliff; strictly `0` on all `L >= 100` queries and skips already-deep short families).
    #[inline]
    #[must_use]
    pub(super) const fn short_query_remote_member_ceiling(&self, query_len: usize) -> u32 {
        if query_len >= SHORT_QUERY_TAPER_MAX_LEN {
            return 0;
        }
        if query_len <= self.short_query_remote_shoulder_len {
            return self.short_query_remote_max_members;
        }
        let span = (SHORT_QUERY_TAPER_MAX_LEN - self.short_query_remote_shoulder_len) as u64;
        let rem = (SHORT_QUERY_TAPER_MAX_LEN - query_len) as u64;
        let scaled = (rem * (self.short_query_remote_max_members as u64)) / span;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled <= short_query_remote_max_members (3_000), fits in u32"
        )]
        {
            scaled as u32
        }
    }

    /// Classifies whether and why the A2 PSSM 3-mer `CentroidArena` sweep should trigger.
    #[inline]
    #[must_use]
    pub(super) const fn classify_trigger(
        &self,
        input: &OrphanSweepTriggerInput,
    ) -> OrphanSweepTrigger {
        if matches!(input.pass_mode, HomologSearchPassMode::SinglePassFast)
            || input.query_len < self.min_query_len
            || input.min_pct_id >= self.max_min_pct_id
            || input.external_seed_count >= self.range_a_hit_ceiling
        {
            return OrphanSweepTrigger::Disabled;
        }
        let total_hits = input.local_hits.saturating_add(input.external_seed_count);
        if total_hits < self.range_a_hit_ceiling {
            return OrphanSweepTrigger::OrphanHitSparse;
        }
        let deep_mode = matches!(
            input.pass_mode,
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
        );
        if deep_mode
            && total_hits < self.sparse_member_hit_ceiling
            && input.total_members < self.sparse_member_ceiling
        {
            return OrphanSweepTrigger::TwilightMemberSparse;
        }
        if deep_mode && total_hits < self.short_query_max_total_hits {
            let remote_ceiling = self.short_query_remote_member_ceiling(input.query_len);
            if remote_ceiling > 0 && input.remote_members < remote_ceiling {
                return OrphanSweepTrigger::ShortQueryRemoteBreadthSparse;
            }
        }
        OrphanSweepTrigger::Disabled
    }

    /// Returns `true` iff Range B (singletons) is permitted to run after Range A.
    /// Strictly `false` for [`OrphanSweepTrigger::ShortQueryRemoteBreadthSparse`].
    #[inline]
    #[must_use]
    pub(super) const fn allows_range_b(
        &self,
        trigger: OrphanSweepTrigger,
        total_hits: usize,
    ) -> bool {
        matches!(
            trigger,
            OrphanSweepTrigger::OrphanHitSparse | OrphanSweepTrigger::TwilightMemberSparse
        ) && total_hits < self.range_b_hit_ceiling
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::search::compute_karlin_altschul_stats_with_num_seqs;

    fn make_policy(
        q_len: usize,
        min_pct_id: u8,
        pass_mode: HomologSearchPassMode,
        user_max_ev: Option<f64>,
        widened_host: bool,
    ) -> Pass2EValuePolicy {
        let user_ev = user_max_ev.and_then(EValueThreshold::new);
        Pass2EValuePolicy {
            full_query_len: q_len,
            full_query_len_u16: u16::try_from(q_len).unwrap_or(u16::MAX),
            min_pct_id,
            pass_mode,
            user_max_e_value: user_ev,
            widened_host_max_e_value: widened_host
                .then(|| Pass2EValuePolicy::effective_host_cap_for(user_ev)),
            native_max_centroid_len: if widened_host { 200 } else { u16::MAX },
            db_total_residues: 7_000_000_000,
            db_num_seqs: 20_000_000,
        }
    }

    #[test]
    fn evalue_policy_prefilter_always_dominates_final_gate_across_all_regimes() {
        let stages = [
            SearchEValueStage::Pass1Blosum62,
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::StrictKmerPrefilter),
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::PssmShortlistFloor),
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep),
        ];
        let modes = [
            HomologSearchPassMode::SinglePassFast,
            HomologSearchPassMode::TwoPassAdaptive,
            HomologSearchPassMode::TwoPassForced,
            HomologSearchPassMode::ThreePassIterative,
        ];
        for &q_len in &[15usize, 30, 39, 40, 54, 63, 67, 76, 85, 99, 100, 126, 300] {
            for &min_pct in &[0u8, 20, 40] {
                for &mode in &modes {
                    for &user_ev in &[None, Some(1e-5), Some(1e-2), Some(1.0)] {
                        for &widened in &[false, true] {
                            let policy = make_policy(q_len, min_pct, mode, user_ev, widened);
                            let c_len = if widened { 600u16 } else { 150u16 };
                            for &stage in &stages {
                                let floor = policy.prefilter_min_half_bits(stage, c_len);
                                // Any raw score strictly below `floor` (when floor > 1) MUST fail
                                // `passes_final_e_value_gate` for every valid hit configuration.
                                if floor > 1 {
                                    let below = floor - 1;
                                    let ka = compute_karlin_altschul_stats_with_num_seqs(
                                        below,
                                        policy.full_query_len_u16,
                                        c_len,
                                        policy.db_total_residues,
                                        policy.db_num_seqs,
                                    );
                                    for &eff_pct in &[10u8, 25, 70] {
                                        for &aln_pct in &[10u8, 25, 70] {
                                            for &global_cov in &[false, true] {
                                                for &dom_unit in &[false, true] {
                                                    let accepted = policy
                                                        .passes_final_e_value_gate(
                                                            stage,
                                                            &FinalEValueGateInput {
                                                                centroid_len: c_len,
                                                                ka_e_value: ka.e_value,
                                                                effective_pct: eff_pct,
                                                                pct_id_aligned: aln_pct,
                                                                passes_global_cov: global_cov,
                                                                passes_domain_unit: dom_unit,
                                                            },
                                                        );
                                                    assert!(
                                                        !accepted,
                                                        "INV-3 violation: prefilter floor={floor} rejected score={below} (E={:e}) accepted by stage={stage:?} q_len={q_len} min_pct={min_pct} mode={mode:?} user_ev={user_ev:?} widened={widened} eff={eff_pct} aln={aln_pct} gcov={global_cov} dom={dom_unit}",
                                                        ka.e_value
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn evalue_policy_generalized_taper_and_forced_a2_cap() {
        for &(hi, lo) in &[(1e-2_f64, 1e-3_f64), (1e-1_f64, 1e-2_f64)] {
            let mut prev = f64::INFINITY;
            for l in 1..=200 {
                let cap = short_query_log_linear_ev_cap_between(
                    l,
                    ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    hi,
                    lo,
                );
                assert!(cap <= prev + 1e-15);
                prev = cap;
            }
            assert!(
                (short_query_log_linear_ev_cap_between(
                    ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    hi,
                    lo,
                ) - hi)
                    .abs()
                    < 1e-12
            );
            assert!(
                (short_query_log_linear_ev_cap_between(
                    100,
                    ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    hi,
                    lo,
                ) - lo)
                    .abs()
                    < 1e-12
            );
        }
        // TwoPassForced A2 meets_min_pct_id accepts 5e-3 at L=101 while <min_pct_id rejects >1e-3
        let forced_101 = make_policy(101, 20, HomologSearchPassMode::TwoPassForced, None, false);
        assert!(forced_101.passes_final_e_value_gate(
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep),
            &FinalEValueGateInput {
                centroid_len: 300,
                ka_e_value: 5e-3,
                effective_pct: 25,
                pct_id_aligned: 25,
                passes_global_cov: true,
                passes_domain_unit: false,
            },
        ));
        assert!(!forced_101.passes_final_e_value_gate(
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep),
            &FinalEValueGateInput {
                centroid_len: 300,
                ka_e_value: 5e-3,
                effective_pct: 15,
                pct_id_aligned: 15,
                passes_global_cov: true,
                passes_domain_unit: false,
            },
        ));
    }

    #[test]
    fn evalue_policy_strict_monotonicity_and_two_pass_adaptive_isolation() {
        // Check log-linear taper continuity & monotonicity from L=1..=200
        for &shoulder in &[SHORT_QUERY_TAPER_MIN_LEN, ORPHAN_ALIGNED_PCT_SHOULDER_LEN] {
            let mut prev = f64::INFINITY;
            for l in 1..=200 {
                let cap = short_query_log_linear_ev_cap(l, shoulder);
                assert!(
                    cap <= prev + 1e-15,
                    "taper not monotonic at L={l} shoulder={shoulder}: {cap} > {prev}"
                );
                prev = cap;
            }
            assert!((short_query_log_linear_ev_cap(shoulder, shoulder) - 1e-1).abs() < 1e-12);
            assert!((short_query_log_linear_ev_cap(100, shoulder) - 1e-3).abs() < 1e-12);
            assert!((short_query_log_linear_ev_cap(101, shoulder) - 1e-3).abs() < 1e-12);
        }

        // Verify TwoPassAdaptive stays strictly at 1e-3 for deep-twilight and A2 on L >= 40
        for &l in &[40usize, 54, 63, 67, 76, 85, 100, 150] {
            let adaptive = make_policy(l, 20, HomologSearchPassMode::TwoPassAdaptive, None, false);
            let deep_input = FinalEValueGateInput {
                centroid_len: 120,
                ka_e_value: 2e-3,
                effective_pct: 15,
                pct_id_aligned: 15,
                passes_global_cov: true,
                passes_domain_unit: false,
            };
            assert!(
                !adaptive.passes_final_e_value_gate(
                    SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::PssmShortlistFloor),
                    &deep_input,
                ),
                "TwoPassAdaptive must keep strict 1e-3 deep-twilight cap at L={l}"
            );
            assert!(
                !adaptive.passes_final_e_value_gate(
                    SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep),
                    &FinalEValueGateInput {
                        effective_pct: 30,
                        pct_id_aligned: 30,
                        ..deep_input
                    },
                ),
                "TwoPassAdaptive must keep strict 1e-3 A2 cap at L={l}"
            );
        }

        // Verify explicit user_max_e_value == Some(1e-2) on partial-cov hits is preserved (epistasis_pool)
        let epi = make_policy(
            120,
            20,
            HomologSearchPassMode::TwoPassAdaptive,
            Some(1e-2),
            false,
        );
        let partial = FinalEValueGateInput {
            centroid_len: 120,
            ka_e_value: 5e-3,
            effective_pct: 35,
            pct_id_aligned: 35,
            passes_global_cov: false,
            passes_domain_unit: false,
        };
        assert!(epi.passes_final_e_value_gate(SearchEValueStage::Pass1Blosum62, &partial));
        assert!(epi.passes_final_e_value_gate(
            SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::PssmShortlistFloor),
            &partial,
        ));
        // Non-finite and negative E-values fail closed
        for &bad_ev in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-6] {
            assert!(!epi.passes_final_e_value_gate(
                SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::PssmShortlistFloor),
                &FinalEValueGateInput {
                    ka_e_value: bad_ev,
                    ..partial
                },
            ));
        }
    }

    #[test]
    fn short_query_sweep_policy_monotonic_tapers_and_triggers() {
        let p = ShortQuerySweepPolicy::DEFAULT;
        let mut prev_diag = 0u16;
        let mut prev_rem = u32::MAX;
        for l in 1..=200 {
            let d = p.min_diag_floor(l);
            let r = p.short_query_remote_member_ceiling(l);
            assert!(d >= prev_diag, "min_diag_floor decreased at L={l}");
            assert!(r <= prev_rem, "remote member ceiling increased at L={l}");
            prev_diag = d;
            prev_rem = r;
        }
        assert_eq!(p.min_diag_floor(40), 16);
        assert_eq!(p.min_diag_floor(100), 22);
        assert_eq!(p.min_diag_floor(150), 22);
        assert_eq!(p.short_query_remote_member_ceiling(60), 3_000);
        assert_eq!(p.short_query_remote_member_ceiling(100), 0);
        assert_eq!(p.short_query_remote_member_ceiling(120), 0);

        // Short 76-aa domain query: 50 close clusters with 10,000 members, only 900 remote (<45% ID) members
        let short_dom_trig = p.classify_trigger(&OrphanSweepTriggerInput {
            query_len: 76,
            min_pct_id: 20,
            pass_mode: HomologSearchPassMode::TwoPassForced,
            local_hits: 50,
            external_seed_count: 0,
            total_members: 10_000,
            remote_members: 900,
        });
        assert_eq!(
            short_dom_trig,
            OrphanSweepTrigger::ShortQueryRemoteBreadthSparse
        );
        assert!(
            !p.allows_range_b(short_dom_trig, 0),
            "ShortQueryRemoteBreadthSparse must NEVER trigger Range B singletons"
        );

        // Same query at 100 aa incurs 0 overhead (Disabled)
        let long_trig = p.classify_trigger(&OrphanSweepTriggerInput {
            query_len: 100,
            min_pct_id: 20,
            pass_mode: HomologSearchPassMode::TwoPassForced,
            local_hits: 50,
            external_seed_count: 0,
            total_members: 10_000,
            remote_members: 900,
        });
        assert_eq!(long_trig, OrphanSweepTrigger::Disabled);

        // Already-deep 85-aa short domain (8,000 remote members) skips Range-A sweep at 0 ms
        let deep_trig = p.classify_trigger(&OrphanSweepTriggerInput {
            query_len: 85,
            min_pct_id: 20,
            pass_mode: HomologSearchPassMode::TwoPassForced,
            local_hits: 150,
            external_seed_count: 0,
            total_members: 10_000,
            remote_members: 8_000,
        });
        assert_eq!(deep_trig, OrphanSweepTrigger::Disabled);
    }

    #[test]
    fn ha9_prefilter_dominance_holds_across_calibrated_ka_models() {
        use pvault_core::search::compute_karlin_altschul_stats_with_model;

        let policy = Pass2EValuePolicy {
            full_query_len: 180,
            full_query_len_u16: 180,
            min_pct_id: 25,
            pass_mode: HomologSearchPassMode::TwoPassForced,
            user_max_e_value: None,
            widened_host_max_e_value: None,
            native_max_centroid_len: 360,
            db_total_residues: 100_000_000,
            db_num_seqs: 300_000,
        };
        for model in [
            CalibratedKaModel::BLOSUM62_GAPPED_11_1,
            CalibratedKaModel::BLOSUM62_GAPPED_10_1,
            CalibratedKaModel::BLOSUM62_GAPPED_9_1,
        ] {
            for stage in [
                SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::StrictKmerPrefilter),
                SearchEValueStage::Pass2Pssm(TwilightAcceptancePolicy::OrphanCentroidSweep),
            ] {
                let floor = policy.prefilter_min_raw_score_with_model(stage, 200, model);
                assert!(floor >= 1);
                if floor > 1 {
                    let below = compute_karlin_altschul_stats_with_model(
                        floor - 1,
                        policy.full_query_len_u16,
                        200,
                        policy.db_total_residues,
                        policy.db_num_seqs,
                        model,
                    );
                    assert!(
                        !policy.passes_final_e_value_gate(
                            stage,
                            &FinalEValueGateInput {
                                centroid_len: 200,
                                ka_e_value: below.e_value,
                                effective_pct: 35,
                                pct_id_aligned: 35,
                                passes_global_cov: true,
                                passes_domain_unit: false,
                            }
                        ),
                        "INV-EVALUE-POLICY-DOMINANCE-1 violated for floor-1={} under {model:?} / {stage:?}",
                        floor - 1
                    );
                }
            }
        }
    }
}
