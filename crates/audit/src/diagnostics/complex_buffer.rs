//! Complex Co-Lysis pH Buffer Diagnostics (`pvault_audit::diagnostics::complex_buffer`).
//!
//! Extracted from `multimer_novelty.rs` to establish a clean, file-disjoint seam for complex
//! stoichiometry-aware buffer remediation and cross-referenced `AuditDiagnosticCode` emission.

use super::AuditDiagnosticCode;
pub(crate) use super::one_d_and_topology::reconcile_chain_isoelectric_cross_refs;
use crate::chain_eval::ComplexStoichiometryKind;
use crate::dto::{ChainViabilityDto, ConstructDiagnosticItemDto};
use pvault_core::biophysics::{
    ComplexPhWindowEvaluation, ComplexSubunitTitrationInput, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, EffectiveExpressionHost,
    ISOELECTRIC_CRASH_ABS_Z_FLOOR, ISOELECTRIC_CRASH_PI_MARGIN, IsoelectricBufferAuditDto,
    MIN_NARROW_SAFE_PH_WINDOW_POINTS, MIN_SAFE_PH_WINDOW_POINTS, PH_GRID_IDX_HEPES_74,
    PH_GRID_POINTS, evaluate_complex_colysis_ph_window, evaluate_complex_narrow_colysis_ph_window,
    interpolate_charge_curve_at_grid, ph_at_grid_index, recommend_goods_buffer_for_ph,
};

/// Closed concrete co-lysis pH buffer directive carrying exact safe pH window parameters from
/// [`evaluate_effective_species_colysis`] into [`reconcile_chain_isoelectric_cross_refs`] so
/// multimer `ISOELECTRIC_CRASH_PH74` / `LOW_NET_CHARGE_PH74` remediation prose inlines concrete pH
/// guidance without dangling `COMPLEX_BUFFER_PH_PASS` references (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ComplexBufferDirective {
    AllSafeAtPh74,
    JointSafeWindow {
        ph_min: f32,
        ph_max: f32,
        optimal_ph: f32,
        recommended_buffer: &'static str,
    },
    NarrowWindow {
        ph_min: f32,
        ph_max: f32,
        optimal_ph: f32,
        recommended_buffer: &'static str,
    },
    NoJointSafeWindow,
}

impl ComplexBufferDirective {
    /// Returns the coarse 1-byte [`ComplexBufferOutcome`] discriminant for this directive.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn outcome(self) -> ComplexBufferOutcome {
        match self {
            Self::AllSafeAtPh74 => ComplexBufferOutcome::AllSafeAtPh74,
            Self::JointSafeWindow { .. } => ComplexBufferOutcome::JointSafeWindow,
            Self::NarrowWindow { .. } => ComplexBufferOutcome::NarrowWindow,
            Self::NoJointSafeWindow => ComplexBufferOutcome::NoJointSafeWindow,
        }
    }

    /// Canonical [`AuditDiagnosticCode`] emitted for this complex buffer directive.
    #[inline]
    #[must_use]
    pub(crate) const fn code(self) -> AuditDiagnosticCode {
        match self {
            Self::AllSafeAtPh74 => AuditDiagnosticCode::ComplexBufferPhPass,
            Self::JointSafeWindow { .. } | Self::NoJointSafeWindow => {
                AuditDiagnosticCode::ComplexBufferPhConflict
            }
            Self::NarrowWindow { .. } => AuditDiagnosticCode::ComplexBufferPhNarrowWindow,
        }
    }

    /// Formats the inline complex co-lysis pH supersede clause embedded inside multimer chain
    /// `ISOELECTRIC_CRASH_PH74` / `LOW_NET_CHARGE_PH74` remediation prose (strictly zero `*_PASS`
    /// code references, locked by `COH-NO-DANGLING-PASS-REF`).
    #[must_use]
    pub(crate) fn format_inline_supersede_clause(self) -> String {
        match self {
            Self::AllSafeAtPh74 => {
                "Superseded by complex co-lysis pH evaluation: full assembly clears the pH 7.40 precipitation zone (compatible with HEPES pH 7.40 co-lysis; |7.40 - pI| > 0.50 and |Z| >= 1.50)."
                    .to_owned()
            }
            Self::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
            } => format!(
                "Superseded by complex co-lysis pH directive: co-lyse at pH {optimal_ph:.2} using {recommended_buffer} (joint safe window pH {ph_min:.2}..{ph_max:.2}; see COMPLEX_BUFFER_PH_CONFLICT)."
            ),
            Self::NarrowWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
            } => format!(
                "Superseded by complex co-lysis pH directive: use narrow co-lysis window pH {optimal_ph:.2} ({recommended_buffer}, safe pH {ph_min:.2}..{ph_max:.2}; see COMPLEX_BUFFER_PH_NARROW_WINDOW)."
            ),
            Self::NoJointSafeWindow => {
                "Superseded by complex co-lysis pH directive (no joint >= 0.40 pH safe window in pH 6.00..=8.50; see COMPLEX_BUFFER_PH_CONFLICT)."
                    .to_owned()
            }
        }
    }
}

/// Closed 1-byte classification of a multi-subunit complex's co-lysis pH buffer window
/// (`INV-AUDIT-GOODS-SULFONATE-PH-SOLVER-1`, `INV-W3-1`).
#[cfg(test)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ComplexBufferOutcome {
    AllSafeAtPh74 = 0,
    JointSafeWindow = 1,
    NarrowWindow = 2,
    NoJointSafeWindow = 3,
}

#[cfg(test)]
const _: () = assert!(core::mem::size_of::<ComplexBufferOutcome>() == 1);
#[cfg(test)]
const _: () = assert!(core::mem::size_of::<Option<ComplexBufferOutcome>>() == 1);

#[cfg(test)]
impl ComplexBufferOutcome {
    /// Canonical [`AuditDiagnosticCode`] emitted for this complex buffer outcome.
    #[inline]
    #[must_use]
    pub(crate) const fn code(self) -> AuditDiagnosticCode {
        match self {
            Self::AllSafeAtPh74 => AuditDiagnosticCode::ComplexBufferPhPass,
            Self::JointSafeWindow | Self::NoJointSafeWindow => {
                AuditDiagnosticCode::ComplexBufferPhConflict
            }
            Self::NarrowWindow => AuditDiagnosticCode::ComplexBufferPhNarrowWindow,
        }
    }
}

const MAX_INLINE_OFFENDING_CHAIN_IDS: usize = 8;

/// Formats offending 1-based chain IDs in deterministic ascending order (deduplicated and capped
/// at `8` inline IDs with a `(+N more)` suffix) so complex-level diagnostics self-attribute even
/// when MCP compacts `chains[]` (`INV-W5A-SELF-ATTRIB-1`).
#[must_use]
pub(crate) fn format_offending_chain_ids(raw_ids: &[u32]) -> String {
    use std::fmt::Write as _;

    let mut ids: Vec<u32> = raw_ids.iter().copied().filter(|&id| id > 0).collect();
    if ids.is_empty() {
        return String::new();
    }
    ids.sort_unstable();
    ids.dedup();
    let shown = ids.len().min(MAX_INLINE_OFFENDING_CHAIN_IDS);
    let mut out = String::with_capacity(8 + shown * 5 + 12);
    out.push_str(if ids.len() == 1 { "chain " } else { "chains " });
    for (idx, id) in ids.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "#{id}");
    }
    if ids.len() > shown {
        let _ = write!(out, " (+{} more)", ids.len() - shown);
    }
    out
}

fn collect_crashed_subunit_ids(crashed_ph74_chains: &[usize]) -> Vec<u32> {
    let mut ids: Vec<u32> = crashed_ph74_chains
        .iter()
        .filter_map(|&id| u32::try_from(id).ok().filter(|&v| v > 0))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn build_no_joint_safe_window_diagnostic(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
    policy: crate::dto::AuditPolicyContext,
    crashed_ph74_chains: &[usize],
    min_crashed_subunits: usize,
) -> (ComplexBufferDirective, ConstructDiagnosticItemDto) {
    let crashed_ids_u32 = collect_crashed_subunit_ids(crashed_ph74_chains);
    let crashed_ids = format_offending_chain_ids(&crashed_ids_u32);
    if min_crashed_subunits == 0
        && let Some(narrow) = evaluate_complex_narrow_colysis_ph_window(subunits)
    {
        let directive = ComplexBufferDirective::NarrowWindow {
            ph_min: narrow.ph_min,
            ph_max: narrow.ph_max,
            optimal_ph: narrow.optimal_ph,
            recommended_buffer: narrow.recommended_buffer,
        };
        let id_clause = if crashed_ids.is_empty() {
            String::new()
        } else {
            format!(" ({crashed_ids})")
        };
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            directive.code(),
            format!(
                "{}/{chains_len} complex subunit(s){id_clause} fall inside the pH 7.40 isoelectric precipitation zone, but a working narrow crash-free co-lysis window exists at pH {:.2}..{:.2} (optimal pH {:.2}, {}, min subunit |Z| = {:.2}; 0 simultaneous crashes).",
                crashed_ph74_chains.len(),
                narrow.ph_min,
                narrow.ph_max,
                narrow.optimal_ph,
                narrow.recommended_buffer,
                narrow.min_abs_charge,
            ),
        )
        .with_chain_ids(crashed_ids_u32)
        .with_remediation(format!(
            "Co-lyse and purify complex at pH {:.2} using {} (narrow safe window pH {:.2}..{:.2}; maintain tight ±0.10 pH control) with >= 150-300 mM NaCl.",
            narrow.optimal_ph, narrow.recommended_buffer, narrow.ph_min, narrow.ph_max,
        ));
        return (directive, diag);
    }
    let directive = ComplexBufferDirective::NoJointSafeWindow;
    let crashed_suffix = if crashed_ids.is_empty() {
        String::new()
    } else {
        format!(": {crashed_ids}")
    };
    let (message, remediation) = match stoichiometry {
        ComplexStoichiometryKind::Homomer | ComplexStoichiometryKind::Monomer => {
            let carrier_hint = match (policy.intent, policy.effective_host) {
                (ConstructCompartmentIntent::Cytosolic, EffectiveExpressionHost::EColi) => {
                    "or fuse a charged solubility tag (His6-SUMO / His6-MBP) to shift the monomer pI."
                }
                (ConstructCompartmentIntent::Secreted, EffectiveExpressionHost::EColi) => {
                    "or fuse a periplasmic solubility carrier (e.g., MBP/DsbC periplasmic fusion or charged terminal tag) to shift the monomer pI."
                }
                (ConstructCompartmentIntent::Secreted, _) => {
                    "or fuse a host-compatible charged secretory carrier (e.g., acidic/basic terminal tag or Fc/HSA carrier) to shift the monomer pI."
                }
                _ => {
                    "or fuse a host-compatible charged solubility carrier (e.g., acidic/basic terminal tag) to shift the monomer pI."
                }
            };
            (
                format!(
                    "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 ({}/{chains_len} identical homo-oligomer subunit(s) crash at pH 7.40{crashed_suffix}; min simultaneous crashes = {min_crashed_subunits}).",
                    crashed_ph74_chains.len(),
                ),
                format!(
                    "All homo-oligomer copies share identical titration curves with no >= 0.40 pH safe window in pH 6.00..=8.50; purify as a single species using high ionic strength (300-500 mM NaCl + 5-10% glycerol or 50-200 mM L-Arg/L-Glu osmolytes), shift buffer pH outside 6.0-8.5 if stability permits (e.g., acetate pH 5.0-5.5 or CHES/CAPS pH 9.0), {carrier_hint}"
                ),
            )
        }
        ComplexStoichiometryKind::Heteromer => (
            format!(
                "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 ({}/{chains_len} subunit(s) crash at pH 7.40{crashed_suffix}; min simultaneous crashes = {min_crashed_subunits}).",
                crashed_ph74_chains.len(),
            ),
            "Lyse and IMAC-purify acidic and basic sub-complexes separately in non-chelating Good's alkanesulfonate buffers (MES/MOPS vs. HEPES/EPPS), then reconstitute at high ionic strength (300-500 mM NaCl + 5-10% glycerol)."
                .to_owned(),
        ),
    };
    let diag = ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::BufferAndIsoelectric,
        directive.code(),
        message,
    )
    .with_chain_ids(crashed_ids_u32)
    .with_remediation(remediation);
    (directive, diag)
}

/// Evaluates the joint co-lysis pH window for a multi-subunit complex and returns the structured
/// diagnostic row alongside its closed [`ComplexBufferDirective`].
#[must_use]
pub(crate) fn build_complex_colysis_ph_diagnostic_with_directive(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
    policy: crate::dto::AuditPolicyContext,
) -> (ComplexBufferDirective, ConstructDiagnosticItemDto) {
    match evaluate_complex_colysis_ph_window(subunits) {
        ComplexPhWindowEvaluation::AllSafeAtPh74 => {
            let directive = ComplexBufferDirective::AllSafeAtPh74;
            let diag = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                directive.code(),
                format!(
                    "All {chains_len} complex subunits remain outside the pH 7.40 isoelectric precipitation zone (|7.40 - pI| > 0.50 and |Z| >= 1.50; compatible with HEPES pH 7.4 co-lysis)."
                ),
            );
            (directive, diag)
        }
        ComplexPhWindowEvaluation::JointSafeWindow {
            ph_min,
            ph_max,
            optimal_ph,
            recommended_buffer,
            min_margin_ph: _,
            min_abs_charge,
            crashed_ph74_chains,
        } => {
            let directive = ComplexBufferDirective::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
            };
            let crashed_ids_u32 = collect_crashed_subunit_ids(&crashed_ph74_chains);
            let crashed_ids = format_offending_chain_ids(&crashed_ids_u32);
            let id_clause = if crashed_ids.is_empty() {
                String::new()
            } else {
                format!(" ({crashed_ids})")
            };
            let diag = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                directive.code(),
                format!(
                    "{}/{chains_len} complex subunit(s){id_clause} fall inside the pH 7.40 isoelectric precipitation zone (|pH - pI| <= 0.50 or |Z| < 1.50); joint complex-safe co-lysis window identified at pH {ph_min:.2}..{ph_max:.2} (optimal pH {optimal_ph:.2}, {recommended_buffer}, min subunit |Z| = {min_abs_charge:.2}).",
                    crashed_ph74_chains.len(),
                ),
            )
            .with_chain_ids(crashed_ids_u32)
            .with_remediation(format!(
                "Co-lyse and purify complex at pH {optimal_ph:.2} using {recommended_buffer} (safe window pH {ph_min:.2}..{ph_max:.2}) with >= 150-300 mM NaCl."
            ));
            (directive, diag)
        }
        ComplexPhWindowEvaluation::NoJointSafeWindow {
            crashed_ph74_chains,
            min_crashed_subunits,
        } => build_no_joint_safe_window_diagnostic(
            chains_len,
            subunits,
            stoichiometry,
            policy,
            &crashed_ph74_chains,
            min_crashed_subunits,
        ),
    }
}

/// Test helper returning the coarse 1-byte [`ComplexBufferOutcome`] alongside the diagnostic row.
#[cfg(test)]
#[must_use]
pub(crate) fn build_complex_colysis_ph_diagnostic_with_outcome(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
) -> (ComplexBufferOutcome, ConstructDiagnosticItemDto) {
    let policy = crate::dto::AuditPolicyContext::new(
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::ExpressionHost::Auto,
        false,
        false,
    );
    let (dir, diag) = build_complex_colysis_ph_diagnostic_with_directive(
        chains_len,
        subunits,
        stoichiometry,
        policy,
    );
    (dir.outcome(), diag)
}

/// Convenience wrapper returning only the formatted [`ConstructDiagnosticItemDto`].
#[must_use]
#[cfg(test)]
pub(crate) fn build_complex_colysis_ph_diagnostic(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
) -> ConstructDiagnosticItemDto {
    let policy = crate::dto::AuditPolicyContext::new(
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::ExpressionHost::Auto,
        false,
        false,
    );
    build_complex_colysis_ph_diagnostic_with_directive(chains_len, subunits, stoichiometry, policy)
        .1
}

/// Effective titration species in complex co-lysis pH evaluation, mapping either an individual
/// subunit or a covalently interchain-disulfide-linked heteromer assembly to all constituent
/// 1-based `chain_id`s (`INV-S3A-COV-BUFFER-5`, `INV-W5A-SELF-ATTRIB-1`).
struct EffectiveTitrationSpecies {
    input: ComplexSubunitTitrationInput,
    member_chain_ids: Vec<u32>,
}

#[inline]
fn is_valid_non_zero_finite_curve(curve: &[f32; 17]) -> bool {
    curve.iter().all(|z| z.is_finite()) && curve.iter().any(|&z| z.to_bits().trailing_zeros() < 31)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "pH in [5.00, 10.00] and bounded polypeptide net charge fit finite IEEE-754 f32 with exact 2dp rounding"
)]
fn round_f64_to_f32_2dp(val: f64) -> f32 {
    ((val as f32) * 100.0).round() / 100.0
}

/// Computes the monotonic zero-crossing isoelectric point (`pI`) of a summed covalent assembly
/// 17-knot titration curve (`pH 5.50..=9.50`, step `0.25 pH`) in IEEE-754 `f64`, clamping strictly
/// acidic curves (`Z(5.50) < 0`) to `5.00` and strictly basic curves (`Z(9.50) > 0`) to `10.00`
/// so `[6.00, 8.50] ± 0.50` sweep margins never falsely trigger (`INV-S3A-COV-BUFFER-5`).
fn compute_covalent_assembly_pi(curve: &[f64; 17]) -> f32 {
    if curve[0] <= 0.0 {
        return if curve[0] == 0.0 { 5.50 } else { 5.00 };
    }
    if curve[16] >= 0.0 {
        return if curve[16] == 0.0 { 9.50 } else { 10.00 };
    }
    for k in 0..16 {
        let z0 = curve[k];
        let z1 = curve[k + 1];
        if z0 >= 0.0 && z1 <= 0.0 {
            let denom = z0 - z1;
            let frac = if denom > 0.0 {
                (z0 / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let k_u8 = u8::try_from(k).unwrap_or(0);
            let ph = 5.50_f64 + 0.25_f64 * (f64::from(k_u8) + frac);
            return round_f64_to_f32_2dp(ph);
        }
    }
    7.00
}

/// Sums the 17-knot Bjellqvist titration curves of a covalently interchain-disulfide-linked
/// heteromer group in IEEE-754 `f64` with strict all-or-nothing pre-sum and post-sum validation
/// (`INV-S3A-COV-BUFFER-5`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "summed polypeptide net charge across <= 16 chains fits finite IEEE-754 f32 (verified post-sum with is_finite)"
)]
fn try_sum_covalent_group_audit(
    audits: &[IsoelectricBufferAuditDto],
) -> Option<IsoelectricBufferAuditDto> {
    if audits.len() < 2 {
        return None;
    }
    let mut sum_f64 = [0.0_f64; 17];
    let mut masked_cys_total = 0u16;
    for audit in audits {
        let curve = audit.charge_curve_ph55_95.as_ref()?;
        if !is_valid_non_zero_finite_curve(curve) {
            return None;
        }
        masked_cys_total = masked_cys_total.saturating_add(audit.non_titratable_cys_masked);
        for (dst, &z) in sum_f64.iter_mut().zip(curve.iter()) {
            *dst += f64::from(z);
        }
    }
    let mut sum_f32 = [0.0_f32; 17];
    for (dst, &z) in sum_f32.iter_mut().zip(sum_f64.iter()) {
        *dst = z as f32;
    }
    if !is_valid_non_zero_finite_curve(&sum_f32) {
        return None;
    }
    let active_pi = compute_covalent_assembly_pi(&sum_f64);
    let z74 = round_f64_to_f32_2dp(interpolate_charge_curve_at_grid(
        &sum_f32,
        PH_GRID_IDX_HEPES_74,
    ));
    let mut dto = IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi,
        non_titratable_cys_masked: masked_cys_total,
        net_charge_ph74: z74,
        charge_mes_ph60: round_f64_to_f32_2dp(sum_f64[2]),
        charge_epps_ph85: round_f64_to_f32_2dp(sum_f64[12]),
        n_to_c_charge_dipole_1d: 0.0,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some(sum_f32),
    };
    dto.refresh_precipitation_and_escape_buffers();
    Some(dto)
}

#[inline]
fn matches_ig_domain_token(tok: &str) -> bool {
    let trimmed = tok.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("PF07686")
        || base.eq_ignore_ascii_case("PF07654")
        || base.eq_ignore_ascii_case("PF00047")
        || trimmed.eq_ignore_ascii_case("V-set")
        || trimmed.eq_ignore_ascii_case("C1-set")
        || trimmed.eq_ignore_ascii_case("ig")
}

fn is_ig_domain_label(label: &str) -> bool {
    let trimmed = label.trim();
    if matches_ig_domain_token(trimmed) {
        return true;
    }
    if let Some((_, inner)) = trimmed.split_once('(')
        && let Some(tok) = inner.strip_suffix(')')
    {
        return matches_ig_domain_token(tok);
    }
    false
}

/// Minimum verified 3D quaternary heterodimer interface residues required to treat an
/// immunoglobulin Fab (`VH-CH1` + `VL-CL`) pair as a physical obligate covalent heterodimer when
/// flexible hinge disulfide atoms (`HC C220`/`LC C214`) are unmodeled in crystal coordinates.
const MIN_VERIFIED_FAB_INTERFACE_RESIDUES: u16 = 40;

fn has_canonical_two_domain_ig_fab_architecture(
    dto: &ChainViabilityDto,
    surf: &crate::dto::ChainSurfaceAuditDto,
) -> bool {
    if !(195..=265).contains(&dto.seq_len) || dto.domains.len() != 2 {
        return false;
    }
    let dom0 = dto.domains[0].span;
    let dom1 = dto.domains[1].span;
    if !(80..=145).contains(&dom0.len_u16()) || !(80..=145).contains(&dom1.len_u16()) {
        return false;
    }
    let mut has_dom0_ss = false;
    let mut has_dom1_ss = false;
    for pair in &surf.disulfide_pairs {
        let a = pair.res_i_1based;
        let b = pair.res_j_1based;
        let sep = b.get().saturating_sub(a.get());
        if !(45..=80).contains(&sep) {
            continue;
        }
        if dom0.contains(a) && dom0.contains(b) {
            has_dom0_ss = true;
        } else if dom1.contains(a) && dom1.contains(b) {
            has_dom1_ss = true;
        }
    }
    has_dom0_ss && has_dom1_ss
}

fn has_explicit_ig_authority(
    dto: &ChainViabilityDto,
    diagnostics: &[ConstructDiagnosticItemDto],
) -> bool {
    dto.domains.iter().any(|d| is_ig_domain_label(&d.label))
        || dto.family_name.as_deref().is_some_and(is_ig_domain_label)
        || diagnostics.iter().any(|d| {
            d.chain_id == Some(dto.chain_id)
                && d.code == AuditDiagnosticCode::ProssRescueSkipped
                && d.message.contains("immunoglobulin variable domain")
        })
}

/// Identifies the subset of heteromer subunits that form a covalently interchain-disulfide-linked
/// assembly (`INV-S3A-COV-BUFFER-5`):
/// 1. Direct 3D interchain disulfide evidence (`interchain_disulfide_cysteines_count > 0` on
///    `>= 2` chains).
/// 2. Verified 3D immunoglobulin Fab (`HC + LC`) obligate covalent heterodimer when crystal
///    structures omit flexible C-terminal hinge disulfide atoms (e.g., PDB `1N8Z`): requires
///    `>= 2` heteromer chains each carrying an extensive 3D quaternary interface
///    (`protected_interface_residues_count >= 40`), `>= 2` verified intrachain Ig disulfide pairs,
///    and either authoritative Ig identity (`PF07686`/`PF07654`/`PF00047` or IMGT V-domain) or
///    canonical 2-domain V+C1 Fab disulfide architecture backed by an unpaired hinge/C-terminal
///    cysteine on at least one partner.
fn select_covalent_heteromer_chains<'a>(
    valid_chains: &[&'a ChainViabilityDto],
    diagnostics: &[ConstructDiagnosticItemDto],
) -> Vec<&'a ChainViabilityDto> {
    let direct_ss: Vec<&'a ChainViabilityDto> = valid_chains
        .iter()
        .copied()
        .filter(|dto| {
            dto.surface_audit
                .as_ref()
                .is_some_and(|s| s.interchain_disulfide_cysteines_count > 0)
        })
        .collect();
    if direct_ss.len() >= 2 {
        return direct_ss;
    }

    let mut ig_fab_explicit: Vec<&'a ChainViabilityDto> = Vec::new();
    let mut ig_fab_structural: Vec<&'a ChainViabilityDto> = Vec::new();
    for &dto in valid_chains {
        let Some(surf) = dto.surface_audit.as_ref() else {
            continue;
        };
        if surf.protected_interface_residues_count < MIN_VERIFIED_FAB_INTERFACE_RESIDUES
            || surf.disulfide_pairs_total_count < 2
        {
            continue;
        }
        if has_explicit_ig_authority(dto, diagnostics) {
            ig_fab_explicit.push(dto);
        } else if has_canonical_two_domain_ig_fab_architecture(dto, surf) {
            ig_fab_structural.push(dto);
        }
    }
    if ig_fab_explicit.len() >= 2 {
        return ig_fab_explicit;
    }
    if !ig_fab_structural.is_empty() {
        let mut combined = ig_fab_explicit;
        combined.extend(ig_fab_structural);
        let any_unpaired_hinge_cys = combined.iter().any(|dto| {
            dto.surface_audit
                .as_ref()
                .is_some_and(|s| dto.cys_count > s.disulfide_pairs_total_count.saturating_mul(2))
        });
        if combined.len() >= 2 && any_unpaired_hinge_cys {
            return combined;
        }
    }
    Vec::new()
}

fn build_effective_titration_species(
    valid_chains: &[&ChainViabilityDto],
    stoichiometry: ComplexStoichiometryKind,
    diagnostics: &[ConstructDiagnosticItemDto],
    use_cropped: bool,
) -> (Vec<EffectiveTitrationSpecies>, bool) {
    let resolve_buf = |dto: &ChainViabilityDto| -> Option<IsoelectricBufferAuditDto> {
        if use_cropped {
            dto.cropped_buffer_audit.or(dto.buffer_audit)
        } else {
            dto.buffer_audit
        }
    };
    let build_individual = || -> (Vec<EffectiveTitrationSpecies>, bool) {
        let species = valid_chains
            .iter()
            .filter_map(|dto| {
                let buf = resolve_buf(dto)?;
                let idx = usize::try_from(dto.chain_id).unwrap_or(0);
                Some(EffectiveTitrationSpecies {
                    input: ComplexSubunitTitrationInput::from_buffer_audit(idx, buf),
                    member_chain_ids: vec![dto.chain_id],
                })
            })
            .collect();
        (species, false)
    };
    if stoichiometry != ComplexStoichiometryKind::Heteromer {
        return build_individual();
    }
    let mut cov_chains = select_covalent_heteromer_chains(valid_chains, diagnostics);
    if cov_chains.len() < 2 {
        return build_individual();
    }
    cov_chains.sort_unstable_by_key(|dto| dto.chain_id);
    let mut cov_audits = Vec::with_capacity(cov_chains.len());
    let mut cov_ids = Vec::with_capacity(cov_chains.len());
    for dto in &cov_chains {
        let Some(buf) = resolve_buf(dto) else {
            return build_individual();
        };
        cov_audits.push(buf);
        cov_ids.push(dto.chain_id);
    }
    let Some(summed_audit) = try_sum_covalent_group_audit(&cov_audits) else {
        return build_individual();
    };
    cov_ids.dedup();
    let rep_id = cov_ids.first().copied().unwrap_or(1);
    let mut species = Vec::with_capacity(valid_chains.len().saturating_sub(cov_chains.len()) + 1);
    species.push(EffectiveTitrationSpecies {
        input: ComplexSubunitTitrationInput::from_buffer_audit(
            usize::try_from(rep_id).unwrap_or(0),
            summed_audit,
        ),
        member_chain_ids: cov_ids.clone(),
    });
    for dto in valid_chains {
        if cov_ids.binary_search(&dto.chain_id).is_ok() {
            continue;
        }
        if let Some(buf) = resolve_buf(dto) {
            species.push(EffectiveTitrationSpecies {
                input: ComplexSubunitTitrationInput::from_buffer_audit(
                    usize::try_from(dto.chain_id).unwrap_or(0),
                    buf,
                ),
                member_chain_ids: vec![dto.chain_id],
            });
        }
    }
    (species, true)
}

fn expand_crashed_species_chain_ids(
    species: &[EffectiveTitrationSpecies],
    crashed_reps: &[usize],
) -> Vec<u32> {
    let mut ids = Vec::new();
    for &rep in crashed_reps {
        if let Some(sp) = species.iter().find(|s| s.input.chain_index == rep) {
            ids.extend(sp.member_chain_ids.iter().copied().filter(|&id| id > 0));
        } else if let Ok(id) = u32::try_from(rep)
            && id > 0
        {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[expect(
    clippy::cast_precision_loss,
    reason = "PH_GRID_POINTS <= 51 fits losslessly in IEEE-754 f64"
)]
fn find_best_single_species_ph_run(
    audit: &IsoelectricBufferAuditDto,
    min_points: usize,
) -> Option<(f32, f32, f32, &'static str, f32)> {
    let mut safe = [false; PH_GRID_POINTS];
    let mut charges = [0.0_f64; PH_GRID_POINTS];
    for m in 0..PH_GRID_POINTS {
        safe[m] = !audit.crashes_at_grid(m);
        charges[m] = audit.active_charge_at_grid_f64(m).abs();
    }
    let mut best: Option<(usize, usize, f64)> = None;
    let mut m = 0usize;
    while m < PH_GRID_POINTS {
        if !safe[m] {
            m += 1;
            continue;
        }
        let start = m;
        while m + 1 < PH_GRID_POINTS && safe[m + 1] {
            m += 1;
        }
        let end = m;
        let width = end - start + 1;
        if width >= min_points {
            let mid_ph = f64::midpoint(ph_at_grid_index(start), ph_at_grid_index(end));
            let peak_z = charges[start..=end].iter().copied().fold(0.0_f64, f64::max);
            let rank = (width as f64) * 10.0 + peak_z - 0.5 * (mid_ph - 7.40).abs();
            if best.is_none_or(|(_, _, prev)| rank > prev) {
                best = Some((start, end, rank));
            }
        }
        m += 1;
    }
    let (start, end, _) = best?;
    let mut opt_m = usize::midpoint(start, end);
    let mut best_safety = f64::NEG_INFINITY;
    for (idx, &abs_z) in charges.iter().enumerate().take(end + 1).skip(start) {
        let ph = ph_at_grid_index(idx);
        let margin = (ph - f64::from(audit.active_pi)).abs();
        let safety = (margin / ISOELECTRIC_CRASH_PI_MARGIN)
            .min(abs_z / ISOELECTRIC_CRASH_ABS_Z_FLOOR)
            - 0.08 * (ph - 7.40).abs();
        if safety > best_safety {
            best_safety = safety;
            opt_m = idx;
        }
    }
    let ph_min = round_f64_to_f32_2dp(ph_at_grid_index(start));
    let ph_max = round_f64_to_f32_2dp(ph_at_grid_index(end));
    let optimal_ph = round_f64_to_f32_2dp(ph_at_grid_index(opt_m));
    let min_abs_charge = round_f64_to_f32_2dp(charges[opt_m]);
    Some((
        ph_min,
        ph_max,
        optimal_ph,
        recommend_goods_buffer_for_ph(optimal_ph),
        min_abs_charge,
    ))
}

fn evaluate_single_covalent_assembly_ph_diagnostic(
    chains_len: usize,
    covalent: &EffectiveTitrationSpecies,
) -> (ComplexBufferDirective, ConstructDiagnosticItemDto) {
    let audit = &covalent.input.buffer_audit;
    if !audit.crashes_at_grid(PH_GRID_IDX_HEPES_74) {
        let directive = ComplexBufferDirective::AllSafeAtPh74;
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            directive.code(),
            format!(
                "Covalently inter-chain disulfide-linked {chains_len}-subunit heteromer remains outside the pH 7.40 isoelectric precipitation zone (combined pI = {:.2}, Z(pH 7.40) = {:+.2}; |7.40 - pI| > 0.50 and |Z| >= 1.50; compatible with HEPES pH 7.4 co-lysis).",
                audit.active_pi, audit.net_charge_ph74,
            ),
        );
        return (directive, diag);
    }
    let ids = covalent.member_chain_ids.clone();
    let crashed_ids = format_offending_chain_ids(&ids);
    if let Some((ph_min, ph_max, optimal_ph, buffer, min_abs_z)) =
        find_best_single_species_ph_run(audit, MIN_SAFE_PH_WINDOW_POINTS)
    {
        let directive = ComplexBufferDirective::JointSafeWindow {
            ph_min,
            ph_max,
            optimal_ph,
            recommended_buffer: buffer,
        };
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            directive.code(),
            format!(
                "Covalently inter-chain disulfide-linked heteromer ({crashed_ids}; combined pI = {:.2}, Z(pH 7.40) = {:+.2}) falls inside the pH 7.40 isoelectric precipitation zone; safe co-lysis window identified at pH {ph_min:.2}..{ph_max:.2} (optimal pH {optimal_ph:.2}, {buffer}, assembly |Z| = {min_abs_z:.2}).",
                audit.active_pi, audit.net_charge_ph74,
            ),
        )
        .with_chain_ids(ids)
        .with_remediation(format!(
            "Purify covalent heteromer at pH {optimal_ph:.2} using {buffer} (safe window pH {ph_min:.2}..{ph_max:.2}) with >= 150-300 mM NaCl."
        ));
        return (directive, diag);
    }
    if let Some((ph_min, ph_max, optimal_ph, buffer, min_abs_z)) =
        find_best_single_species_ph_run(audit, MIN_NARROW_SAFE_PH_WINDOW_POINTS)
    {
        let directive = ComplexBufferDirective::NarrowWindow {
            ph_min,
            ph_max,
            optimal_ph,
            recommended_buffer: buffer,
        };
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            directive.code(),
            format!(
                "Covalently inter-chain disulfide-linked heteromer ({crashed_ids}; combined pI = {:.2}, Z(pH 7.40) = {:+.2}) falls inside the pH 7.40 isoelectric precipitation zone, but a working narrow crash-free window exists at pH {ph_min:.2}..{ph_max:.2} (optimal pH {optimal_ph:.2}, {buffer}, assembly |Z| = {min_abs_z:.2}).",
                audit.active_pi, audit.net_charge_ph74,
            ),
        )
        .with_chain_ids(ids)
        .with_remediation(format!(
            "Purify covalent heteromer at pH {optimal_ph:.2} using {buffer} (narrow safe window pH {ph_min:.2}..{ph_max:.2}; maintain tight ±0.10 pH control) with >= 150-300 mM NaCl."
        ));
        return (directive, diag);
    }
    let directive = ComplexBufferDirective::NoJointSafeWindow;
    let diag = ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::BufferAndIsoelectric,
        directive.code(),
        format!(
            "No contiguous >= 0.40 pH safe window in pH 6.00..=8.50 for covalently inter-chain disulfide-linked heteromer ({crashed_ids}; combined pI = {:.2}, Z(pH 7.40) = {:+.2}).",
            audit.active_pi, audit.net_charge_ph74,
        ),
    )
    .with_chain_ids(ids)
    .with_remediation(
        "Use high ionic strength (300-500 mM NaCl + 5-10% glycerol or 50-200 mM L-Arg/L-Glu osmolytes), shift buffer pH outside 6.0-8.5 if stability permits (e.g., acetate pH 5.0-5.5 or CHES/CAPS pH 9.0), or fuse a charged solubility tag to shift the covalent assembly pI."
            .to_owned(),
    );
    (directive, diag)
}

fn evaluate_effective_species_colysis(
    chains_len: usize,
    species: &[EffectiveTitrationSpecies],
    used_covalent_merge: bool,
    stoichiometry: ComplexStoichiometryKind,
    policy: crate::dto::AuditPolicyContext,
) -> (ComplexBufferDirective, ConstructDiagnosticItemDto) {
    if used_covalent_merge && species.len() == 1 {
        return evaluate_single_covalent_assembly_ph_diagnostic(chains_len, &species[0]);
    }
    let subunits: Vec<ComplexSubunitTitrationInput> = species.iter().map(|s| s.input).collect();
    let (directive, mut diag) = build_complex_colysis_ph_diagnostic_with_directive(
        chains_len,
        &subunits,
        stoichiometry,
        policy,
    );
    if used_covalent_merge && !diag.chain_ids.is_empty() {
        let rep_usize: Vec<usize> = diag
            .chain_ids
            .iter()
            .filter_map(|&id| usize::try_from(id).ok())
            .collect();
        let expanded = expand_crashed_species_chain_ids(species, &rep_usize);
        if expanded != diag.chain_ids {
            let old_label = format_offending_chain_ids(&diag.chain_ids);
            let new_label = format_offending_chain_ids(&expanded);
            let old_ratio = format!("{}/{chains_len}", diag.chain_ids.len());
            let new_ratio = format!("{}/{chains_len}", expanded.len());
            diag.message = diag
                .message
                .replacen(&old_ratio, &new_ratio, 1)
                .replacen(&old_label, &new_label, 1);
            diag.chain_ids = expanded;
        }
    }
    (directive, diag)
}

/// Evaluates raw and post-crop complex co-lysis pH diagnostics across valid complex subunits,
/// collapsing covalently interchain-disulfide-linked heteromer assemblies via exact
/// Henderson–Hasselbalch curve linearity (`INV-S3A-COV-BUFFER-5`, `INV-PR3-RW9-INLINE-COLYSIS-PH-6`).
pub(crate) fn evaluate_complex_colysis_ph_diagnostics_with_policy(
    chains: &[ChainViabilityDto],
    stoichiometry: ComplexStoichiometryKind,
    policy: crate::dto::AuditPolicyContext,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    post_crop_diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if chains.len() < 2 {
        return;
    }
    let valid_chains: Vec<&ChainViabilityDto> = chains
        .iter()
        .filter(|dto| dto.buffer_audit.is_some())
        .collect();
    if valid_chains.len() < 2 {
        return;
    }
    let (raw_species, raw_covalent) =
        build_effective_titration_species(&valid_chains, stoichiometry, diagnostics, false);
    let (raw_directive, raw_diag) = evaluate_effective_species_colysis(
        valid_chains.len(),
        &raw_species,
        raw_covalent,
        stoichiometry,
        policy,
    );
    reconcile_chain_isoelectric_cross_refs(diagnostics, raw_directive);

    let any_cropped = valid_chains
        .iter()
        .any(|c| c.cropped_buffer_audit.is_some());
    if !any_cropped {
        diagnostics.push(raw_diag);
        return;
    }

    let (cropped_species, cropped_covalent) =
        build_effective_titration_species(&valid_chains, stoichiometry, diagnostics, true);
    let (cropped_directive, cropped_diag) = evaluate_effective_species_colysis(
        valid_chains.len(),
        &cropped_species,
        cropped_covalent,
        stoichiometry,
        policy,
    );
    reconcile_chain_isoelectric_cross_refs(post_crop_diagnostics, cropped_directive);

    let same_pass_or_skipped = matches!(
        cropped_diag.severity,
        ConstructDiagnosticSeverity::Pass | ConstructDiagnosticSeverity::Skipped
    ) && raw_diag.severity == cropped_diag.severity
        && raw_diag.category == cropped_diag.category
        && raw_diag.code == cropped_diag.code;
    let identical = raw_diag.code == cropped_diag.code
        && raw_diag.severity == cropped_diag.severity
        && raw_diag.message == cropped_diag.message
        && raw_diag.remediation == cropped_diag.remediation;
    diagnostics.push(raw_diag);
    if !identical && !same_pass_or_skipped {
        post_crop_diagnostics.push(cropped_diag);
    }
}

/// Test-only convenience wrapper defaulting to `Cytosolic × Auto`.
#[cfg(test)]
pub(crate) fn evaluate_complex_colysis_ph_diagnostics(
    chains: &[ChainViabilityDto],
    stoichiometry: ComplexStoichiometryKind,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    post_crop_diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let policy = crate::dto::AuditPolicyContext::new(
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::ExpressionHost::Auto,
        false,
        false,
    );
    evaluate_complex_colysis_ph_diagnostics_with_policy(
        chains,
        stoichiometry,
        policy,
        diagnostics,
        post_crop_diagnostics,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dto::{ChainSurfaceAuditDto, ConstructDomainSource, ConstructDomainSpanDto};
    use pvault_3d::DisulfideCysPairDto;
    use pvault_core::biophysics::evaluate_isoelectric_buffer_audit_with_masked_cys;
    use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

    fn make_chain_with_seq(
        chain_id: u32,
        seq: &str,
        masked_cys: u16,
        surf: Option<ChainSurfaceAuditDto>,
    ) -> ChainViabilityDto {
        let residues: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let buf = evaluate_isoelectric_buffer_audit_with_masked_cys(&residues, masked_cys);
        let mut chain =
            super::super::test_stub_chain(chain_id, &format!("chain{chain_id}"), residues.len());
        chain.cys_count =
            u16::try_from(residues.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(0);
        chain.buffer_audit = Some(buf);
        chain.surface_audit = surf;
        chain
    }

    #[test]
    fn covalent_interchain_disulfide_heterodimer_sums_charge_and_clears_ph74_conflict() {
        // Basic HC-like chain (strong positive charge at pH 7.4) + near-neutral LC-like chain
        // (pH 7.4 precipitation crash individually, but covalent sum Z >> +1.50).
        let hc_seq = format!("{}C{}", "AKR".repeat(30), "AG".repeat(15));
        let lc_seq = format!("{}C{}", "ADK".repeat(25), "AEK".repeat(25));
        let hc = make_chain_with_seq(
            1,
            &hc_seq,
            1,
            Some(ChainSurfaceAuditDto {
                interchain_disulfide_cysteines_count: 1,
                ..ChainSurfaceAuditDto::default()
            }),
        );
        let lc = make_chain_with_seq(
            2,
            &lc_seq,
            1,
            Some(ChainSurfaceAuditDto {
                interchain_disulfide_cysteines_count: 1,
                ..ChainSurfaceAuditDto::default()
            }),
        );
        assert!(
            lc.buffer_audit.expect("lc buf").in_precipitation_zone,
            "LC subunit must individually fall in pH 7.4 precipitation zone"
        );

        let mut diags = Vec::new();
        let mut post_diags = Vec::new();
        evaluate_complex_colysis_ph_diagnostics(
            &[hc, lc],
            ComplexStoichiometryKind::Heteromer,
            &mut diags,
            &mut post_diags,
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhPass),
            "Covalent heterodimer clearing pH 7.40 must emit COMPLEX_BUFFER_PH_PASS: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhConflict),
            "Covalent heterodimer clearing pH 7.40 must NOT emit COMPLEX_BUFFER_PH_CONFLICT"
        );
    }

    #[test]
    fn verified_ig_fab_without_modeled_hinge_ss_sums_covalent_assembly() {
        let hc_seq = format!("{}{}", "AKR".repeat(35), "AGS".repeat(38));
        let lc_seq = format!("{}C{}", "ADK".repeat(35), "AEK".repeat(36));
        let make_fab_chain = |id: u32, seq: &str, cys_count: u16| {
            let mut c = make_chain_with_seq(
                id,
                seq,
                4,
                Some(ChainSurfaceAuditDto {
                    disulfide_pairs_total_count: 2,
                    disulfide_pairs: vec![
                        DisulfideCysPairDto {
                            res_i_1based: ConstructPos1::new(22).expect("22"),
                            res_j_1based: ConstructPos1::new(92).expect("92"),
                            cb_distance_a: 3.85,
                            ca_distance_a: 5.40,
                        },
                        DisulfideCysPairDto {
                            res_i_1based: ConstructPos1::new(140).expect("140"),
                            res_j_1based: ConstructPos1::new(200).expect("200"),
                            cb_distance_a: 3.85,
                            ca_distance_a: 5.40,
                        },
                    ],
                    protected_interface_residues_count: 75,
                    ..ChainSurfaceAuditDto::default()
                }),
            );
            c.cys_count = cys_count;
            c.domains = vec![
                ConstructDomainSpanDto {
                    span: ConstructSpan1::from_raw_1based(1, 112).expect("d1"),
                    source: ConstructDomainSource::Domak3d,
                    label: "Domain 1".to_owned(),
                },
                ConstructDomainSpanDto {
                    span: ConstructSpan1::from_raw_1based(116, 214).expect("d2"),
                    source: ConstructDomainSource::Domak3d,
                    label: "Domain 2".to_owned(),
                },
            ];
            c
        };
        let hc = make_fab_chain(1, &hc_seq, 4);
        let lc = make_fab_chain(2, &lc_seq, 5);
        let mut diags = Vec::new();
        let mut post_diags = Vec::new();
        evaluate_complex_colysis_ph_diagnostics(
            &[hc, lc],
            ComplexStoichiometryKind::Heteromer,
            &mut diags,
            &mut post_diags,
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhPass),
            "Verified 3D Ig Fab pair must sum covalent titration curve: {diags:?}"
        );
    }

    #[test]
    fn mixed_covalent_pair_plus_third_chain_expands_constituent_chain_ids_on_crash() {
        // Two near-neutral covalent chains (crash together) + one strongly basic non-covalent chain
        let neu_seq = format!("{}C{}", "ADK".repeat(25), "AEK".repeat(25));
        let basic_seq = "AKR".repeat(35);
        let c1 = make_chain_with_seq(
            1,
            &neu_seq,
            1,
            Some(ChainSurfaceAuditDto {
                interchain_disulfide_cysteines_count: 1,
                ..ChainSurfaceAuditDto::default()
            }),
        );
        let c2 = make_chain_with_seq(
            2,
            &neu_seq,
            1,
            Some(ChainSurfaceAuditDto {
                interchain_disulfide_cysteines_count: 1,
                ..ChainSurfaceAuditDto::default()
            }),
        );
        let c3 = make_chain_with_seq(3, &basic_seq, 0, None);
        let mut diags = Vec::new();
        let mut post_diags = Vec::new();
        evaluate_complex_colysis_ph_diagnostics(
            &[c1, c2, c3],
            ComplexStoichiometryKind::Heteromer,
            &mut diags,
            &mut post_diags,
        );
        let conflict = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::ComplexBufferPhConflict)
            .expect("crashing covalent pair must emit COMPLEX_BUFFER_PH_CONFLICT");
        assert_eq!(
            conflict.chain_ids,
            vec![1, 2],
            "Crashed covalent species must expand all constituent chain IDs"
        );
    }

    #[test]
    fn covalent_curve_summation_fails_closed_on_corrupted_or_zero_cancelled_curve() {
        let a = IsoelectricBufferAuditDto {
            charge_curve_ph55_95: Some([1.0; 17]),
            ..IsoelectricBufferAuditDto::default()
        };
        let b = IsoelectricBufferAuditDto {
            charge_curve_ph55_95: Some([-1.0; 17]),
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(
            try_sum_covalent_group_audit(&[a, b]).is_none(),
            "Exact zero-cancelled curve must fail closed"
        );

        let mut curve = [1.0; 17];
        curve[8] = f32::NAN;
        let nan_audit = IsoelectricBufferAuditDto {
            charge_curve_ph55_95: Some(curve),
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(
            try_sum_covalent_group_audit(&[a, nan_audit]).is_none(),
            "Non-finite curve must fail closed"
        );
    }
}
