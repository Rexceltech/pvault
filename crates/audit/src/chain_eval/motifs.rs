//! Sequence Motif Scanning, 3D Structural Refutation, and Contextual Liability Partitioning.

use super::holo_propagate::{
    VerifiedHoloCofactor, annotation_from_cofactor_hint, annotation_from_verified_3d_code,
    annotation_from_verified_3d_entry, upsert_cofactor_annotation_canonical,
};
use super::{
    ChainHomologyStage2, ChainStructureStage3, PrecomputedChainSpine, SingleChainAuditInput,
};
use crate::dto::{ChainSurfaceAuditDto, CofactorAnnotationDto, CofactorProvenance};
use crate::projection::AtomConstructProjection;
use crate::structural_model::ChainStructuralModel;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    MembraneNTermTopology, Nglyc3dStericEvidence, NglycOccupancyTier, NglycOstSiteInput,
    SolubleCoreCropDto, TopologySpanDto, TopologySpanKind, classify_nglyc_ost_site,
    is_extreme_low_complexity_homopolymer, is_within_tm_clearance_1based,
};
use pvault_core::types::{
    CofactorCode, ConstructPos1, ConstructSpan1, PfamObligateCofactor, PolypeptideSlice, Residue,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Closed 1-byte classifier of protease-cleavage liability motifs (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProteaseLiabilityKind {
    /// Non-protease construct liability motif.
    None = 1,
    /// Endogenous autoproteolytic processing motif (`@sea_autoproteolysis`) at an exposed site (`Warning`).
    EndogenousSea = 2,
    /// Engineered TEV protease site (`@tev_protease`).
    TagProteaseTev = 3,
    /// Engineered HRV-3C / `PreScission` protease site (`@hrv3c_prescission`, `@hrv3c_protease`).
    TagProteaseHrv3c = 4,
    /// Engineered Thrombin protease site (`@thrombin_site`, `@thrombin`).
    TagProteaseThrombin = 5,
}

const _: () = assert!(core::mem::size_of::<ProteaseLiabilityKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProteaseLiabilityKind>>() == 1);

/// Closed 1-byte classifier of engineered tag-cleavage proteases audited for internal cargo
/// collisions (`INV-L1B-1`, aligned bit-for-bit with `coherence.rs` Rule 4).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ActiveTagProtease {
    Tev = 1,
    Hrv3c = 2,
    Thrombin = 3,
}

const _: () = assert!(core::mem::size_of::<ActiveTagProtease>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ActiveTagProtease>>() == 1);

impl ActiveTagProtease {
    #[inline]
    const fn label(self) -> &'static str {
        match self {
            Self::Tev => "TEV",
            Self::Hrv3c => "HRV-3C",
            Self::Thrombin => "Thrombin",
        }
    }

    fn matches_active_site_label(self, active_site: &str) -> bool {
        match self {
            Self::Tev => contains_ascii_word_ci(active_site, "tev"),
            Self::Hrv3c => {
                contains_ascii_ci(active_site, "hrv-3c")
                    || contains_ascii_word_ci(active_site, "hrv3c")
                    || contains_ascii_word_ci(active_site, "prescission")
            }
            Self::Thrombin => contains_ascii_word_ci(active_site, "thrombin"),
        }
    }
}

impl ProteaseLiabilityKind {
    #[inline]
    fn from_handle_tag(handle_tag: &str) -> Self {
        if handle_tag.eq_ignore_ascii_case("sea_autoproteolysis") {
            Self::EndogenousSea
        } else if handle_tag.eq_ignore_ascii_case("tev_protease") {
            Self::TagProteaseTev
        } else if handle_tag.eq_ignore_ascii_case("hrv3c_prescission")
            || handle_tag.eq_ignore_ascii_case("hrv3c_protease")
        {
            Self::TagProteaseHrv3c
        } else if handle_tag.eq_ignore_ascii_case("thrombin_site")
            || handle_tag.eq_ignore_ascii_case("thrombin")
        {
            Self::TagProteaseThrombin
        } else {
            Self::None
        }
    }

    #[inline]
    const fn active_tag_protease(self) -> Option<ActiveTagProtease> {
        match self {
            Self::TagProteaseTev => Some(ActiveTagProtease::Tev),
            Self::TagProteaseHrv3c => Some(ActiveTagProtease::Hrv3c),
            Self::TagProteaseThrombin => Some(ActiveTagProtease::Thrombin),
            Self::None | Self::EndogenousSea => None,
        }
    }
}

fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb)
    })
}

fn contains_ascii_word_ci(haystack: &str, word_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = word_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    for i in 0..=(h.len() - n.len()) {
        let matches_word = h[i..i + n.len()]
            .iter()
            .zip(n.iter())
            .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb);
        if !matches_word {
            continue;
        }
        let left_ok = i == 0 || !h[i - 1].is_ascii_alphanumeric();
        let right_idx = i + n.len();
        let right_ok = right_idx == h.len() || !h[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StructuredLiabilityMotif {
    pub(crate) display: String,
    pub(crate) span: Option<ConstructSpan1>,
    pub(crate) protease_kind: ProteaseLiabilityKind,
    pub(crate) free_dithiol_cx2c: bool,
}

impl StructuredLiabilityMotif {
    #[cfg(test)]
    pub(crate) fn from_parts(handle_tag: &str, name: &str, span: Option<ConstructSpan1>) -> Self {
        Self::from_parts_with_hits(handle_tag, name, span, usize::from(span.is_some()))
    }

    pub(crate) fn from_parts_with_hits(
        handle_tag: &str,
        name: &str,
        span: Option<ConstructSpan1>,
        total_hits: usize,
    ) -> Self {
        let display = match span {
            Some(sp) if total_hits > 1 => format!(
                "@{handle_tag} ({name} [{}..={}] (+{} more))",
                sp.start_1based(),
                sp.end_1based(),
                total_hits - 1
            ),
            Some(sp) => format!(
                "@{handle_tag} ({name} [{}..={}])",
                sp.start_1based(),
                sp.end_1based()
            ),
            None => format!("@{handle_tag} ({name})"),
        };
        Self {
            display,
            span,
            protease_kind: ProteaseLiabilityKind::from_handle_tag(handle_tag),
            free_dithiol_cx2c: handle_tag.eq_ignore_ascii_case("free_dithiol_cx2c"),
        }
    }

    /// Returns `true` iff this motif is a redox-sensitive `@free_dithiol_cx2c` (`CxxC`) hit.
    #[inline]
    #[must_use]
    pub(crate) const fn is_free_dithiol_cx2c(&self) -> bool {
        self.free_dithiol_cx2c
    }

    /// Returns `true` iff this motif is an actionable endogenous autoproteolytic site
    /// (`@sea_autoproteolysis`, emitting `Warning`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_actionable_endogenous_protease(&self) -> bool {
        matches!(self.protease_kind, ProteaseLiabilityKind::EndogenousSea)
    }

    /// Returns the colliding active tag protease label (`"TEV"`, `"HRV-3C"`, or `"Thrombin"`)
    /// iff this motif matches either `n_protease_site` or `c_protease_site` and lies inside
    /// `mature_span` (failing closed when `self.span` or `mature_span` is `None`, matching
    /// `filter_liability_motifs_to_bounds`, Coherence Rule 4, and `INV-AUDIT-PROTEASE-TERM-SPLIT-3`).
    #[must_use]
    pub(crate) fn colliding_active_tag_protease(
        &self,
        n_protease_site: Option<&str>,
        c_protease_site: Option<&str>,
        mature_span: Option<ConstructSpan1>,
    ) -> Option<&'static str> {
        let protease = self.protease_kind.active_tag_protease()?;
        let matches_n = n_protease_site.is_some_and(|s| protease.matches_active_site_label(s));
        let matches_c = c_protease_site.is_some_and(|s| protease.matches_active_site_label(s));
        if !matches_n && !matches_c {
            return None;
        }
        let within_mature = self.span.is_none_or(|sp| {
            mature_span.is_none_or(|ms| {
                sp.start_1based() >= ms.start_1based() && sp.end_1based() <= ms.end_1based()
            })
        });
        within_mature.then_some(protease.label())
    }
}

/// Closed 1-byte biological role classification for an active ER-lumenal `N-{P}-[ST]-{P}`
/// glycosylation sequon (`INV-3`, `size_of::<NglycSiteRole>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum NglycSiteRole {
    /// Ordinary accessible ER-lumenal `N-{P}-[ST]-{P}` sequon (`Info` PTM inventory).
    #[default]
    Standard = 0,
    /// Strictly conserved IgG1/2/3/4 Fc CH2 domain `N297` sequon double-keyed by canonical
    /// `E-[EDQ]-Q-[YF]-N-[ST]-T-[YF]-R` consensus and Ig/C1-set/Fc structural or domain authority
    /// (`Info` PTM inventory).
    ConservedIgGFcCh2N297 = 1,
    /// Secreted Ig Fab variable-domain sequon on an antibody V-domain chain (`Warning`: Fab
    /// antigen-binding / glycan heterogeneity liability).
    IgFabVariableDomain = 2,
}

const _: () = assert!(core::mem::size_of::<NglycSiteRole>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NglycSiteRole>>() == 1);

/// Classified canonical `N-{P}-[ST]-{P}` glycosylation site carrying its published 1D ER OST
/// occupancy tier, closed-form Bayesian posterior (`fuse_nglyc_site_occupancy`), and biological
/// role (`NglycSiteRole`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ClassifiedNglycSite {
    pub(crate) span: ConstructSpan1,
    pub(crate) tier: NglycOccupancyTier,
    pub(crate) posterior: pvault_core::biophysics::NglycBayesianPosterior,
    pub(crate) loop_sidedness_tier: pvault_core::biophysics::BayesianDecisionTier,
    pub(crate) role: NglycSiteRole,
}

impl ClassifiedNglycSite {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn high_occupancy_lumenal(span: ConstructSpan1) -> Self {
        let posterior = pvault_core::biophysics::fuse_nglyc_site_occupancy(
            pvault_core::biophysics::NglycBayesianInput {
                x_res: Residue::A,
                st_res: Residue::T,
                c_term_dist_aa: 100,
                steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
                p_lumenal: 1.0,
                cost_profile: pvault_core::biophysics::DecisionCostProfile::LowCostInfoHint,
            },
        );
        Self {
            span,
            tier: NglycOccupancyTier::HighOccupancy,
            posterior,
            loop_sidedness_tier: pvault_core::biophysics::BayesianDecisionTier::ConfidentPositive,
            role: NglycSiteRole::Standard,
        }
    }
}

pub(crate) struct PartitionedChainMotifs {
    pub(crate) liability_motifs: Vec<StructuredLiabilityMotif>,
    pub(crate) cofactors: Vec<CofactorAnnotationDto>,
    pub(crate) nglyc_sites: Vec<ClassifiedNglycSite>,
}

pub(crate) struct ContextualMotifContext<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) has_signal_peptide: bool,
    pub(crate) sp_cleavage_pos: Option<ConstructPos1>,
    pub(crate) tm_helices: u8,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(crate) target_core_bounds: Option<ConstructSpan1>,
    pub(crate) mature_span: Option<ConstructSpan1>,
    pub(crate) topology_spans: &'a [TopologySpanDto],
    pub(crate) atoms0: Option<&'a [pvault_3d::nerf::BackboneResidueAtoms]>,
    pub(crate) gap_runs: &'a [pvault_3d::PolymerGapRun],
    pub(crate) projection: Option<&'a AtomConstructProjection>,
    pub(crate) states_3di: Option<&'a [pvault_core::types::State3Di]>,
    pub(crate) refuted_3d_metal_spans: &'a [(&'static str, ConstructSpan1)],
    pub(crate) metal_coordinated_residues: &'a [ConstructPos1],
    pub(crate) disulfide_bonded_residues: &'a [ConstructPos1],
    /// Sorted, deduplicated 1-based expressed-frame Cys positions proven covalently disulfide-bridged
    /// or 3D metal-coordinated (untruncated `per_res` + `spine.core.anchors` + interchain + propagated
    /// holo metal Cys, `INV-COF-SSOT-REDOX-3`).
    pub(crate) redox_occupied_cys_1based: &'a [ConstructPos1],
    pub(crate) has_full_cov_exp_pdb: bool,
    pub(crate) verified_3d_cofactors: &'a [CofactorCode],
    pub(crate) pdom_sea_spans: &'a [ConstructSpan1],
    pub(crate) pdom_cofactors: &'a [&'static PfamObligateCofactor],
    pub(crate) has_cytochrome_c_pdom: bool,
}

pub(crate) fn scan_sequence_motifs_with_projected_3di(
    construct_slice: PolypeptideSlice<'_>,
    pre_resolved_3d: Option<&PrecomputedCluster3d>,
    proj: Option<&AtomConstructProjection>,
) -> Vec<pvault_query::prosite::MatchedCatalogMotifDto> {
    let states_3di_slice = pre_resolved_3d.and_then(|p3d| {
        p3d.resolved_3d
            .states_3di
            .as_deref()
            .filter(|s| s.len() == p3d.atoms0.len())
    });
    let mut hits =
        pvault_query::prosite::scan_sequence_motifs(construct_slice, states_3di_slice, false);
    if let Some(p) = proj
        && !p.is_identity
        && states_3di_slice.is_some()
    {
        let mut any_rebased = false;
        hits.retain_mut(|m| {
            if !m.is_3di {
                return true;
            }
            any_rebased = true;
            m.spans = m
                .spans
                .iter()
                .filter_map(|sp| {
                    let s_atom = usize::from(sp.start_1based() - 1);
                    let e_atom = usize::from(sp.end_1based() - 1);
                    let q_start0 = (*p.atom_to_construct.get(s_atom)?)?;
                    let q_end0 = (*p.atom_to_construct.get(e_atom)?)?;
                    if q_end0 < q_start0 {
                        return None;
                    }
                    ConstructSpan1::from_raw_1based(
                        q_start0.to_1based().get(),
                        q_end0.to_1based().get(),
                    )
                })
                .collect();
            !m.spans.is_empty()
        });
        if any_rebased {
            hits.sort_by(|a, b| {
                a.high_frequency
                    .cmp(&b.high_frequency)
                    .then_with(|| (a.source as u8).cmp(&(b.source as u8)))
                    .then_with(|| {
                        let a_start = a
                            .spans
                            .first()
                            .map_or(u16::MAX, ConstructSpan1::start_1based);
                        let b_start = b
                            .spans
                            .first()
                            .map_or(u16::MAX, ConstructSpan1::start_1based);
                        a_start.cmp(&b_start)
                    })
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
    }
    hits
}

fn upsert_cofactor_annotation(
    cofactors: &mut Vec<CofactorAnnotationDto>,
    ann: CofactorAnnotationDto,
) {
    upsert_cofactor_annotation_canonical(cofactors, ann);
}

/// Minimum verified 3D disulfide bridges on a secreted protein (`has_signal_peptide`) to activate
/// the oxidizing-compartment guard against speculative `Geometry3d` metal announcements (`INV-A2-4`).
const OXIDIZING_ECTODOMAIN_MIN_DISULFIDES: u16 = 4;

struct ExtraCofactorMergeCtx<'a> {
    surface_audit: Option<&'a ChainSurfaceAuditDto>,
    has_signal_peptide: bool,
    clade_neff: Option<f32>,
    has_full_cov_resolved_exp_pdb: bool,
}

fn merge_extra_cofactors(
    cofactors: &mut Vec<CofactorAnnotationDto>,
    raw_cofactor_hints: Vec<String>,
    ctx: &ExtraCofactorMergeCtx<'_>,
) {
    for hint in raw_cofactor_hints {
        upsert_cofactor_annotation(
            cofactors,
            annotation_from_cofactor_hint(&hint, CofactorProvenance::Motif1d),
        );
    }
    let has_specific_metal_or_fes = cofactors.iter().any(|c| {
        let l = c.label.to_ascii_lowercase();
        l.contains("fe") || l.contains("zn") || l.contains("zinc") || l.contains("iron")
    });
    let has_pdb_holo_prosthetic_metal_or_redox = cofactors.iter().any(|c| {
        c.provenance == CofactorProvenance::PdbHolo
            && c.cofactor_class == pvault_core::types::CofactorClass::ProstheticMetalOrRedox
    });
    if let Some(s) = ctx.surface_audit
        && s.metal_coordinated_cysteines_count >= 2
        && !has_specific_metal_or_fes
        && !has_pdb_holo_prosthetic_metal_or_redox
        && !ctx.has_full_cov_resolved_exp_pdb
    {
        // Oxidizing-compartment guard (`INV-A2-4`): on disulfide-rich secreted ectodomains
        // (`has_signal_peptide && disulfide_pairs_total_count >= 4`), suppress speculative
        // `Geometry3d` structural metal calls unless backed by a conserved 4-Cys tetrahedral shell.
        let is_disulfide_rich_secreted = ctx.has_signal_peptide
            && s.disulfide_pairs_total_count >= OXIDIZING_ECTODOMAIN_MIN_DISULFIDES;
        let conserved_c4_shell = s.metal_coordinated_cysteines_count >= 4
            && ctx.clade_neff.is_some_and(|n| {
                n.is_finite() && n >= pvault_3d::hse::MSA_METAL_CONSERVATION_MIN_NEFF
            });
        if !is_disulfide_rich_secreted || conserved_c4_shell {
            upsert_cofactor_annotation(
                cofactors,
                annotation_from_cofactor_hint(
                    "Zn2+ / structural metal",
                    CofactorProvenance::Geometry3d,
                ),
            );
        }
    }
}

struct SpineMotifPartitionSpec<'a> {
    spine: &'a PrecomputedChainSpine,
    structural_model: &'a ChainStructuralModel,
    verified_3d_cofactors: &'a [CofactorCode],
    verified_3d_cofactor_spans: &'a [VerifiedHoloCofactor],
    has_full_cov_exp_pdb: bool,
    construct_slice: PolypeptideSlice<'a>,
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    sp_cleavage_pos: Option<ConstructPos1>,
    tm_helices: u8,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    loop_sidedness_posteriors: &'a [pvault_core::biophysics::LoopSidednessPosterior],
    target_core_bounds: Option<ConstructSpan1>,
    mature_span: Option<ConstructSpan1>,
    topology_spans: &'a [TopologySpanDto],
    metal_coordinated_residues: &'a [ConstructPos1],
    disulfide_bonded_residues: &'a [ConstructPos1],
    redox_occupied_cys_1based: &'a [ConstructPos1],
    pdom_sea_spans: &'a [ConstructSpan1],
    pdom_ig_spans: &'a [ConstructSpan1],
    pdom_v_set_spans: &'a [ConstructSpan1],
    pdom_c1_set_spans: &'a [ConstructSpan1],
    pdom_znf_spans: &'a [ConstructSpan1],
    pdom_cofactors: &'a [&'static PfamObligateCofactor],
    has_cytochrome_c_pdom: bool,
    ig_class: super::biology::IgBiologyClass,
}

fn partition_spine_chain_motifs(spec: &SpineMotifPartitionSpec<'_>) -> PartitionedChainMotifs {
    let is_composite = spec.structural_model.is_composite();
    // On composite multi-domain chains, suppress superseded single-template spine coordinates,
    // 3Di states, metal refutations, and Hx3H verifications; per-domain 3D steric evidence is
    // resolved directly through `spec.structural_model` (`Plan §1.3`).
    let pre_resolved_3d = (!is_composite)
        .then_some(spec.spine.pre_resolved_3d.as_deref())
        .flatten();
    let atoms0_slice = pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice());
    let states_3di_slice = pre_resolved_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| pre_resolved_3d.is_some_and(|p3d| s.len() == p3d.atoms0.len()));
    let ctx = ContextualMotifContext {
        construct_slice: spec.construct_slice,
        intent: spec.intent,
        has_signal_peptide: spec.has_signal_peptide,
        sp_cleavage_pos: spec.sp_cleavage_pos,
        tm_helices: spec.tm_helices,
        raw_membrane_n_term_topology: spec.raw_membrane_n_term_topology,
        target_core_bounds: spec.target_core_bounds,
        mature_span: spec.mature_span,
        topology_spans: spec.topology_spans,
        atoms0: atoms0_slice,
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: (!is_composite)
            .then_some(spec.spine.core.projection.as_ref())
            .flatten(),
        states_3di: states_3di_slice,
        refuted_3d_metal_spans: if is_composite {
            &[]
        } else {
            &spec.spine.core.refuted_3d_metal_spans
        },
        metal_coordinated_residues: spec.metal_coordinated_residues,
        disulfide_bonded_residues: spec.disulfide_bonded_residues,
        redox_occupied_cys_1based: spec.redox_occupied_cys_1based,
        has_full_cov_exp_pdb: spec.has_full_cov_exp_pdb,
        verified_3d_cofactors: spec.verified_3d_cofactors,
        pdom_sea_spans: spec.pdom_sea_spans,
        pdom_cofactors: spec.pdom_cofactors,
        has_cytochrome_c_pdom: spec.has_cytochrome_c_pdom,
    };
    let mut out = partition_chain_motifs_with_posteriors_and_extras(
        &spec.spine.matched_motifs,
        &ctx,
        spec.loop_sidedness_posteriors,
        MotifStructuralExtras {
            structural_model: Some(spec.structural_model),
            pdom_ig_spans: spec.pdom_ig_spans,
            pdom_v_set_spans: spec.pdom_v_set_spans,
            pdom_c1_set_spans: spec.pdom_c1_set_spans,
            pdom_znf_spans: spec.pdom_znf_spans,
            ig_class: spec.ig_class,
        },
    );
    if spec.verified_3d_cofactor_spans.is_empty() {
        for &cf in spec.verified_3d_cofactors {
            if let Some(ann) = annotation_from_verified_3d_code(cf) {
                upsert_cofactor_annotation(&mut out.cofactors, ann);
            }
        }
    } else {
        for &entry in spec.verified_3d_cofactor_spans {
            if let Some(ann) = annotation_from_verified_3d_entry(entry) {
                upsert_cofactor_annotation(&mut out.cofactors, ann);
            }
        }
    }
    out
}

pub(super) struct MotifMergePdomInputs<'a> {
    pub(super) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(super) loop_sidedness_posteriors: &'a [pvault_core::biophysics::LoopSidednessPosterior],
    pub(super) pdom_sea_spans: &'a [ConstructSpan1],
    pub(super) pdom_ig_spans: &'a [ConstructSpan1],
    pub(super) pdom_v_set_spans: &'a [ConstructSpan1],
    pub(super) pdom_c1_set_spans: &'a [ConstructSpan1],
    pub(super) pdom_znf_spans: &'a [ConstructSpan1],
    pub(super) pdom_cofactors: &'a [&'static PfamObligateCofactor],
    pub(super) has_cytochrome_c_pdom: bool,
    pub(super) ig_class: super::biology::IgBiologyClass,
}

pub(super) fn partition_and_merge_chain_motifs(
    input: &SingleChainAuditInput<'_>,
    bio: &BiophysicsSummaryDto,
    (soluble_core_crop, cleavage_profile): (&SolubleCoreCropDto, &CleavageMatureProfileDto),
    raw_cofactor_hints: Vec<String>,
    (stage2, stage3): (&ChainHomologyStage2, &ChainStructureStage3),
    pdom: &MotifMergePdomInputs<'_>,
) -> PartitionedChainMotifs {
    let sp_cleavage_pos = soluble_core_crop.signal_peptide_cleavage_pos;
    let model = &stage3.structural_model;
    let active_surface = model.surface_audit.as_ref();
    let metal_coordinated_residues =
        active_surface.map_or(&[][..], |s| s.metal_coordinated_residues.as_slice());

    // Phase 3C (`Plan §1.3`): `ChainStructuralModel` is the exclusive Stage 3 authority for
    // untruncated disulfides, redox-occupied Cys, verified 3D cofactors, and experimental coverage
    // flags — eliminating superseded primary-spine leaks on composite multi-domain chains.
    let mut motifs = partition_spine_chain_motifs(&SpineMotifPartitionSpec {
        spine: input.spine,
        structural_model: model,
        verified_3d_cofactors: &model.verified_3d_cofactors,
        verified_3d_cofactor_spans: &model.verified_3d_cofactor_spans,
        has_full_cov_exp_pdb: model.has_full_cov_exp_pdb,
        construct_slice: input.chain.as_polypeptide_slice(),
        intent: input.query.intent,
        has_signal_peptide: bio.has_signal_peptide,
        sp_cleavage_pos,
        tm_helices: bio.tm_helices,
        raw_membrane_n_term_topology: pdom.raw_membrane_n_term_topology,
        loop_sidedness_posteriors: pdom.loop_sidedness_posteriors,
        target_core_bounds: cleavage_profile.target_core_span,
        mature_span: cleavage_profile.mature_span,
        topology_spans: &soluble_core_crop.topology_spans,
        metal_coordinated_residues,
        disulfide_bonded_residues: &model.disulfide_bonded_cys_1based,
        redox_occupied_cys_1based: &model.redox_occupied_cys_1based,
        pdom_sea_spans: pdom.pdom_sea_spans,
        pdom_ig_spans: pdom.pdom_ig_spans,
        pdom_v_set_spans: pdom.pdom_v_set_spans,
        pdom_c1_set_spans: pdom.pdom_c1_set_spans,
        pdom_znf_spans: pdom.pdom_znf_spans,
        pdom_cofactors: pdom.pdom_cofactors,
        has_cytochrome_c_pdom: pdom.has_cytochrome_c_pdom,
        ig_class: pdom.ig_class,
    });
    merge_extra_cofactors(
        &mut motifs.cofactors,
        raw_cofactor_hints,
        &ExtraCofactorMergeCtx {
            surface_audit: active_surface,
            has_signal_peptide: bio.has_signal_peptide,
            clade_neff: stage2.clade_outcome().neff(),
            has_full_cov_resolved_exp_pdb: model.has_full_cov_resolved_exp_pdb,
        },
    );
    motifs
}

#[inline]
fn is_multi_knuckle_structural_metal_motif_id(id: &str) -> bool {
    matches!(
        id,
        "gata_zinc_finger"
            | "zinc_finger_c2h2"
            | "ring_finger_c3hc4"
            | "phd_zinc_finger"
            | "nuclear_receptor_c4"
            | "fe2s2_ferredoxin"
            | "fe4s4_ferredoxin"
            | "rieske_2fe2s"
            | "rubredoxin_fe_c4"
            | "radical_sam_cxxxcyyc"
            | "nifq_mofes"
    )
}

#[inline]
fn is_nucleotide_ploop_motif(m: &pvault_query::prosite::MatchedCatalogMotifDto) -> bool {
    let id = m.id.as_str();
    let handle = m.handle.as_str();
    id.contains("walker_a")
        || id.contains("kinase_gly")
        || id.contains("protein_kinase_atp")
        || id.contains("p_loop")
        || id.contains("rossmann")
        || handle.contains("walker_a")
        || handle.contains("kinase_gly")
        || handle.contains("protein_kinase_atp")
        || handle.contains("rossmann")
        || matches!(m.secondary_id.as_deref(), Some("PS00017" | "PS00107"))
}

pub(super) fn resolve_mature_post_sp_slice_bounds(
    seq_len: usize,
    sp_cleavage_pos: Option<ConstructPos1>,
    mature_span: Option<ConstructSpan1>,
) -> (usize, usize) {
    let sp_end0 = sp_cleavage_pos
        .map_or(0, |p| usize::from(p.get()))
        .min(seq_len);
    let mat_s0 = mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    let mat_e0 = mature_span.map_or(seq_len, |s| usize::from(s.end_1based()).min(seq_len));
    let s0 = sp_end0.max(mat_s0).min(seq_len);
    let e0 = mat_e0.max(s0).min(seq_len);
    (s0, e0)
}

/// Single-source-of-truth ER-lumenal / extracellular sidedness predicate for full-length
/// 1-based residue positions against sorted full-length `TransmembraneHelix` spans
/// (`INV-W4B-SECRETED-SIDEDNESS-3`).
///
/// Explicitly returns `false` for intramembrane positions inside any `TransmembraneHelix` span
/// (`tm_s <= pos_1based <= tm_e`), and alternates parity across TM crossings anchored to
/// `raw_membrane_n_term_topology` (returns `true` conservatively when `Indeterminate` or `tm_spans`
/// is empty).
#[inline]
#[must_use]
pub(super) fn is_position_lumenal_extracellular(
    pos_1based: u16,
    sorted_tm_spans: &[(u16, u16)],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> bool {
    if sorted_tm_spans
        .iter()
        .any(|&(tm_s, tm_e)| pos_1based >= tm_s && pos_1based <= tm_e)
    {
        return false;
    }
    if sorted_tm_spans.is_empty()
        || raw_membrane_n_term_topology == MembraneNTermTopology::Indeterminate
    {
        return true;
    }
    let seg_idx = sorted_tm_spans
        .iter()
        .filter(|&&(_, tm_e)| tm_e < pos_1based)
        .count();
    match raw_membrane_n_term_topology {
        MembraneNTermTopology::LumenalOrPeriplasmicOutside => seg_idx.is_multiple_of(2),
        MembraneNTermTopology::CytosolicInside => !seg_idx.is_multiple_of(2),
        MembraneNTermTopology::Indeterminate => true,
    }
}

fn resolve_nglyc_loop_sidedness(
    ctx: &ContextualMotifContext<'_>,
    start_1based: u16,
    tm_spans: &[(u16, u16)],
    loop_sidedness_posteriors: &[pvault_core::biophysics::LoopSidednessPosterior],
) -> (f32, pvault_core::biophysics::BayesianDecisionTier) {
    use pvault_core::biophysics::BayesianDecisionTier;

    if ctx.intent == ConstructCompartmentIntent::Cytosolic {
        return (1.0, BayesianDecisionTier::ConfidentPositive);
    }
    if tm_spans.is_empty() {
        return match ctx.intent {
            ConstructCompartmentIntent::Membrane => (0.5, BayesianDecisionTier::AmbiguousAbstain),
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Cytosolic => {
                (1.0, BayesianDecisionTier::ConfidentPositive)
            }
        };
    }
    let loop_idx = tm_spans
        .iter()
        .filter(|&&(_, tm_e)| tm_e < start_1based)
        .count();
    if let Some(lp) = loop_sidedness_posteriors.get(loop_idx) {
        return (lp.p_lumenal, lp.tier);
    }
    if ctx.raw_membrane_n_term_topology == MembraneNTermTopology::Indeterminate {
        return (0.5, BayesianDecisionTier::AmbiguousAbstain);
    }
    if is_position_lumenal_extracellular(start_1based, tm_spans, ctx.raw_membrane_n_term_topology) {
        (1.0, BayesianDecisionTier::ConfidentPositive)
    } else {
        (0.0, BayesianDecisionTier::ConfidentNegative)
    }
}

struct NglycSequonScanEnv<'a> {
    ctx: &'a ContextualMotifContext<'a>,
    loop_sidedness_posteriors: &'a [pvault_core::biophysics::LoopSidednessPosterior],
    structural_model: Option<&'a ChainStructuralModel>,
    pdom_ig_spans: &'a [ConstructSpan1],
    pdom_v_set_spans: &'a [ConstructSpan1],
    pdom_c1_set_spans: &'a [ConstructSpan1],
    imgt_v_windows: &'a [ConstructSpan1],
    ig_class: super::biology::IgBiologyClass,
    tm_spans: &'a [(u16, u16)],
    cargo_c_end_1based: u16,
}

/// Returns `true` iff `residues` at 0-based `asn_q0` matches the strictly conserved IgG1/2/3/4
/// Fc CH2 `N297` flanking consensus `E-[EDQ]-Q-[YF]-N-[ST]-T-[YF]-R` (EU `293..=301`).
#[inline]
#[must_use]
fn matches_igg_fc_ch2_n297_consensus(residues: &[Residue], asn_q0: usize) -> bool {
    if asn_q0 < 4 || asn_q0 + 4 >= residues.len() {
        return false;
    }
    residues[asn_q0 - 4] == Residue::E
        && matches!(residues[asn_q0 - 3], Residue::E | Residue::D | Residue::Q)
        && residues[asn_q0 - 2] == Residue::Q
        && matches!(residues[asn_q0 - 1], Residue::Y | Residue::F)
        && residues[asn_q0] == Residue::N
        && matches!(residues[asn_q0 + 1], Residue::S | Residue::T)
        && residues[asn_q0 + 2] == Residue::T
        && matches!(residues[asn_q0 + 3], Residue::Y | Residue::F)
        && residues[asn_q0 + 4] == Residue::R
}

/// Returns `true` iff `asn_pos_1based` has authoritative Ig / C1-set / Fc corroboration via
/// `IgBiologyClass`, overlapping `.pdom` Ig/C1-set domain, or canonical 3D CH2 intrachain
/// disulfide bracketing (`C261–C321`, `50 <= c_j - c_i <= 70` spanning `asn_pos_1based`, `INV-3`).
fn has_igg_fc_ch2_corroboration(env: &NglycSequonScanEnv<'_>, asn_pos_1based: u16) -> bool {
    if env.ig_class != super::biology::IgBiologyClass::None {
        return true;
    }
    if env
        .pdom_ig_spans
        .iter()
        .any(|sp| asn_pos_1based >= sp.start_1based() && asn_pos_1based <= sp.end_1based())
    {
        return true;
    }
    if let Some(surf) = env.structural_model.and_then(|m| m.surface_audit.as_ref()) {
        let has_ch2_bracket = surf.disulfide_pairs.iter().any(|pair| {
            let ci = pair.res_i_1based.get();
            let cj = pair.res_j_1based.get();
            let sep = cj.saturating_sub(ci);
            ci < asn_pos_1based && asn_pos_1based < cj && (50..=70).contains(&sep)
        });
        if has_ch2_bracket {
            return true;
        }
    }
    false
}

/// Expands IMGT V-domain framework triad spans (`Cys23..=Y[YF]C104`) to cover full FR1 (`-24 aa`
/// upstream) and full VH/VL CDR3+FR4 (`+40 aa` downstream or canonical `[WF]-G-x-G` FR4 J-segment
/// anchor `+10 aa`), strictly clamped before any downstream `PF07654` (`C1-set`) constant domain.
fn expand_imgt_v_domain_windows(
    residues: &[Residue],
    triad_spans: &[ConstructSpan1],
    pdom_c1_set_spans: &[ConstructSpan1],
) -> Vec<ConstructSpan1> {
    const IMGT_FR1_UPSTREAM_AA: u16 = 24;
    const IMGT_CDR3_FR4_MAX_DOWNSTREAM_AA: u16 = 40;
    const IMGT_FR4_TAIL_AFTER_ANCHOR_AA: usize = 10;

    let seq_len = u16::try_from(residues.len()).unwrap_or(u16::MAX);
    if seq_len == 0 {
        return Vec::new();
    }
    let mut windows = Vec::with_capacity(triad_spans.len());
    for &triad in triad_spans {
        let start1 = triad
            .start_1based()
            .saturating_sub(IMGT_FR1_UPSTREAM_AA)
            .max(1);
        let c104_1 = triad.end_1based();
        let default_end1 = c104_1
            .saturating_add(IMGT_CDR3_FR4_MAX_DOWNSTREAM_AA)
            .min(seq_len);
        let scan_s0 = usize::from(c104_1).min(residues.len());
        let scan_e0 = usize::from(default_end1).min(residues.len());
        let mut end1 = default_end1;
        if scan_e0 >= scan_s0.saturating_add(4) {
            for idx in scan_s0..=(scan_e0 - 4) {
                if matches!(residues[idx], Residue::W | Residue::F)
                    && residues[idx + 1] == Residue::G
                    && residues[idx + 3] == Residue::G
                {
                    let fr4_end0 = idx
                        .saturating_add(IMGT_FR4_TAIL_AFTER_ANCHOR_AA)
                        .saturating_add(1)
                        .min(residues.len());
                    end1 = u16::try_from(fr4_end0).unwrap_or(seq_len).min(seq_len);
                    break;
                }
            }
        }
        // Clamp strictly before the earliest downstream PF07654 (C1-set) constant domain.
        for c1 in pdom_c1_set_spans {
            if c1.start_1based() > c104_1 {
                end1 = end1.min(c1.start_1based().saturating_sub(1));
            }
        }
        if let Some(sp) = ConstructSpan1::from_raw_1based(start1, end1.max(c104_1)) {
            windows.push(sp);
        }
    }
    windows
}

fn classify_nglyc_site_role(
    env: &NglycSequonScanEnv<'_>,
    asn_q0: usize,
    cand_span: ConstructSpan1,
) -> NglycSiteRole {
    let asn_pos_1based = cand_span.start_1based();
    if matches_igg_fc_ch2_n297_consensus(env.ctx.construct_slice.residues(), asn_q0)
        && has_igg_fc_ch2_corroboration(env, asn_pos_1based)
    {
        return NglycSiteRole::ConservedIgGFcCh2N297;
    }
    // Strictly require Secreted intent AND explicit antibody V-domain authority so non-antibody
    // PF07686 (V-set) immune receptors (PD-1, PD-L1, CTLA-4, CD4, SIRPα) stay at Info.
    let has_antibody_v_authority =
        env.ig_class.is_canonical_antibody_format() || !env.imgt_v_windows.is_empty();
    if env.ctx.intent == ConstructCompartmentIntent::Secreted
        && has_antibody_v_authority
        && !env
            .pdom_c1_set_spans
            .iter()
            .any(|c1| c1.overlaps(cand_span))
        && (env.pdom_v_set_spans.iter().any(|v| v.overlaps(cand_span))
            || env.imgt_v_windows.iter().any(|v| v.overlaps(cand_span)))
    {
        return NglycSiteRole::IgFabVariableDomain;
    }
    NglycSiteRole::Standard
}

fn evaluate_single_nglyc_sequon(
    env: &NglycSequonScanEnv<'_>,
    asn_q0: usize,
    x_res: Residue,
    st_res: Residue,
    sites: &mut Vec<ClassifiedNglycSite>,
) {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, NglycBayesianInput, fuse_nglyc_site_occupancy,
    };

    let Ok(start_1based) = u16::try_from(asn_q0 + 1) else {
        return;
    };
    let end_1based = start_1based.saturating_add(3);
    let Some(cand_span) = ConstructSpan1::from_raw_1based(start_1based, end_1based) else {
        return;
    };
    let in_sp = env
        .ctx
        .topology_spans
        .iter()
        .any(|sp| sp.kind == TopologySpanKind::SignalPeptide && sp.span.overlaps(cand_span));
    if in_sp || is_within_tm_clearance_1based(start_1based, env.ctx.topology_spans) {
        return;
    }
    let (p_lumenal, loop_sidedness_tier) = resolve_nglyc_loop_sidedness(
        env.ctx,
        start_1based,
        env.tm_spans,
        env.loop_sidedness_posteriors,
    );
    if loop_sidedness_tier == BayesianDecisionTier::ConfidentNegative {
        return;
    }
    let c_term_dist_aa = env.cargo_c_end_1based.saturating_sub(start_1based);
    let tier = classify_nglyc_ost_site(NglycOstSiteInput {
        x_res,
        st_res,
        c_term_dist_aa,
        steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
    });
    let posterior = fuse_nglyc_site_occupancy(NglycBayesianInput {
        x_res,
        st_res,
        c_term_dist_aa,
        steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
        p_lumenal,
        cost_profile: DecisionCostProfile::LowCostInfoHint,
    });
    let role = classify_nglyc_site_role(env, asn_q0, cand_span);
    sites.push(ClassifiedNglycSite {
        span: cand_span,
        tier,
        posterior,
        loop_sidedness_tier,
        role,
    });
}

fn scan_classified_nglyc_sites(
    ctx: &ContextualMotifContext<'_>,
    loop_sidedness_posteriors: &[pvault_core::biophysics::LoopSidednessPosterior],
    extras: MotifStructuralExtras<'_>,
    imgt_v_windows: &[ConstructSpan1],
) -> Vec<ClassifiedNglycSite> {
    let residues = ctx.construct_slice.residues();
    let (mature_s0, mature_e0) =
        resolve_mature_post_sp_slice_bounds(residues.len(), ctx.sp_cleavage_pos, ctx.mature_span);
    let tm_spans = sorted_tm_spans_from_topology(ctx.topology_spans);
    let seq_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
    // INV-W4C-CARGO-NORM-1: compute C-terminal distance relative to tag-stripped cargo boundary.
    let cargo_c_end_1based = ctx
        .target_core_bounds
        .or(ctx.mature_span)
        .map_or(seq_len_u16, |sp| sp.end_1based());
    let env = NglycSequonScanEnv {
        ctx,
        loop_sidedness_posteriors,
        structural_model: extras.structural_model,
        pdom_ig_spans: extras.pdom_ig_spans,
        pdom_v_set_spans: extras.pdom_v_set_spans,
        pdom_c1_set_spans: extras.pdom_c1_set_spans,
        imgt_v_windows,
        ig_class: extras.ig_class,
        tm_spans: &tm_spans,
        cargo_c_end_1based,
    };

    let mut sites = Vec::new();
    for (rel_i, w) in residues[mature_s0..mature_e0].windows(4).enumerate() {
        if w[0] == Residue::N
            && w[1] != Residue::P
            && matches!(w[2], Residue::S | Residue::T)
            && w[3] != Residue::P
        {
            evaluate_single_nglyc_sequon(&env, mature_s0 + rel_i, w[1], w[2], &mut sites);
        }
    }
    sites
}

/// Builds sorted 1-based `(start, end)` `TransmembraneHelix` intervals from `topology_spans`.
fn sorted_tm_spans_from_topology(topology_spans: &[TopologySpanDto]) -> Vec<(u16, u16)> {
    let mut tm_spans: Vec<(u16, u16)> = topology_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix)
        .map(|sp| (sp.span.start_1based(), sp.span.end_1based()))
        .collect();
    tm_spans.sort_unstable();
    tm_spans
}

/// Span-level strictly reducing cytosolic sidedness predicate aligned with
/// `INV-W4B-SECRETED-SIDEDNESS-3` (`INV-APO-OXIDIZING-1`):
/// returns `true` iff `[start_1based..=end_1based]` has zero overlap with any `TransmembraneHelix`
/// span AND both endpoints lie on the cytosolic side (`!is_position_lumenal_extracellular`).
#[inline]
#[must_use]
fn is_span_strictly_reducing_cytosolic(
    start_1based: u16,
    end_1based: u16,
    sorted_tm_spans: &[(u16, u16)],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> bool {
    if sorted_tm_spans
        .iter()
        .any(|&(tm_s, tm_e)| start_1based <= tm_e && end_1based >= tm_s)
    {
        return false;
    }
    !is_position_lumenal_extracellular(start_1based, sorted_tm_spans, raw_membrane_n_term_topology)
        && !is_position_lumenal_extracellular(
            end_1based,
            sorted_tm_spans,
            raw_membrane_n_term_topology,
        )
}

#[inline]
fn is_span_refuted_in_3d(
    refuted_3d_metal_spans: &[(&'static str, ConstructSpan1)],
    motif_id: &str,
    start_pos: u16,
    end_pos: u16,
) -> bool {
    refuted_3d_metal_spans.iter().any(|&(rid, sp)| {
        rid == motif_id && sp.start_1based() <= start_pos && end_pos <= sp.end_1based()
    })
}

/// Scans non-overlapping Lefranc et al. (2003) IMGT V-domain framework triad spans
/// (`Cys23..=Y[YF]C104`, canonical separation bounds `11..=18` aa `Cys23->Trp41(WYQ/WFQ/WVRQ)`
/// and `45..=70` aa `Trp41->Y[YF]C104` aligned with `linkers_orthologs/domains_linkers.rs`).
fn collect_imgt_v_domain_triad_spans(residues: &[Residue]) -> Vec<ConstructSpan1> {
    const IMGT_CDR1_MIN_SEP: usize = 11;
    const IMGT_CDR1_MAX_SEP: usize = 18;
    const IMGT_FR2_TO_FR3_MIN_SEP: usize = 45;
    const IMGT_FR2_TO_FR3_MAX_SEP: usize = 70;
    const MIN_TRIAD_SPAN: usize = IMGT_CDR1_MIN_SEP + IMGT_FR2_TO_FR3_MIN_SEP + 3;

    let n = residues.len();
    if n < MIN_TRIAD_SPAN {
        return Vec::new();
    }
    let matches_fr2_trp41 = |w: usize| -> bool {
        let light = w + 2 < n
            && residues[w] == Residue::W
            && matches!(residues[w + 1], Residue::Y | Residue::F)
            && residues[w + 2] == Residue::Q;
        let heavy = w + 3 < n
            && residues[w] == Residue::W
            && matches!(
                residues[w + 1],
                Residue::V | Residue::F | Residue::I | Residue::L | Residue::M | Residue::Y
            )
            && matches!(
                residues[w + 2],
                Residue::R | Residue::K | Residue::Q | Residue::L
            )
            && residues[w + 3] == Residue::Q;
        light || heavy
    };
    let mut out = Vec::new();
    let mut c1 = 0usize;
    while c1 + MIN_TRIAD_SPAN <= n {
        if residues[c1] != Residue::C {
            c1 += 1;
            continue;
        }
        let w_lo = c1.saturating_add(IMGT_CDR1_MIN_SEP);
        let w_hi = c1
            .saturating_add(IMGT_CDR1_MAX_SEP)
            .min(n.saturating_sub(3));
        let mut matched_end: Option<usize> = None;
        'outer: for w in w_lo..=w_hi {
            if !matches_fr2_trp41(w) {
                continue;
            }
            let y_lo = w.saturating_add(IMGT_FR2_TO_FR3_MIN_SEP);
            let y_hi = w
                .saturating_add(IMGT_FR2_TO_FR3_MAX_SEP)
                .min(n.saturating_sub(3));
            for y in y_lo..=y_hi {
                if residues[y] == Residue::Y
                    && matches!(residues[y + 1], Residue::Y | Residue::F)
                    && residues[y + 2] == Residue::C
                {
                    matched_end = Some(y + 2);
                    break 'outer;
                }
            }
        }
        if let Some(c2) = matched_end {
            if let (Ok(s1), Ok(e1)) = (u16::try_from(c1 + 1), u16::try_from(c2 + 1))
                && let Some(sp) = ConstructSpan1::from_raw_1based(s1, e1)
            {
                out.push(sp);
            }
            c1 = c2 + 1;
        } else {
            c1 += 1;
        }
    }
    out
}

fn append_curated_liability_motifs(
    ctx: &ContextualMotifContext<'_>,
    active_metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
    nglyc_sites: &[ClassifiedNglycSite],
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
) {
    let purely_cytosolic = ctx.intent == ConstructCompartmentIntent::Cytosolic
        && !ctx.has_signal_peptide
        && ctx.tm_helices == 0;

    for hit in pvault_core::prosite::scan_curated_construct_liability_motifs(ctx.construct_slice) {
        if purely_cytosolic && hit.motif_id.is_secretory_compartment_only() {
            continue;
        }
        let prefix = format!("@{} (", hit.motif_id.as_str());
        if liability_motifs
            .iter()
            .any(|m| m.display.starts_with(&prefix))
        {
            continue;
        }
        let mut first_span: Option<ConstructSpan1> = None;
        let mut valid_hits = 0usize;
        for &sp in &hit.spans {
            if let Some(core) = ctx.target_core_bounds
                && (sp.start_1based() < core.start_1based() || sp.end_1based() > core.end_1based())
            {
                continue;
            }
            if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::NLinkedGlycosylation
                && ctx.intent != ConstructCompartmentIntent::Cytosolic
                && !nglyc_sites.iter().any(|s| s.span == sp)
            {
                continue;
            }
            if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::FreeDithiolCx2c {
                let overlaps_metal = active_metal_spans.iter().any(|ms| {
                    ms.all_ligands()
                        .any(|p| p >= sp.start_1based() && p <= sp.end_1based())
                });
                if overlaps_metal {
                    continue;
                }
                // INV-COF-SSOT-REDOX-3: suppress any `CxxC` span whose both thiol endpoints
                // (`start` and `end`) are proven 3D redox-occupied (disulfide-bridged or
                // metal-coordinated) so genuine secondary free `CxxC` sites can still surface.
                let both_cys_occupied = !ctx.redox_occupied_cys_1based.is_empty()
                    && ctx
                        .redox_occupied_cys_1based
                        .binary_search(&sp.start())
                        .is_ok()
                    && ctx
                        .redox_occupied_cys_1based
                        .binary_search(&sp.end())
                        .is_ok();
                if both_cys_occupied {
                    continue;
                }
            }
            if first_span.is_none() {
                first_span = Some(sp);
            }
            valid_hits += 1;
        }
        if let Some(sp) = first_span {
            liability_motifs.push(StructuredLiabilityMotif::from_parts_with_hits(
                hit.motif_id.as_str(),
                hit.name,
                Some(sp),
                valid_hits,
            ));
        }
    }
}

/// Returns the tag-invariant cargo residue slice (`target_core_bounds`, else `mature_span`, else
/// full `construct_slice`) used for Wootton–Federhen SEG low-complexity cofactor gating
/// (`INV-W4B-SEG-GATE-5`).
#[inline]
fn resolve_seg_cargo_slice<'a>(ctx: &ContextualMotifContext<'a>) -> &'a [Residue] {
    let residues = ctx.construct_slice.residues();
    let Some(span) = ctx.target_core_bounds.or(ctx.mature_span) else {
        return residues;
    };
    let s0 = usize::from(span.start_1based().saturating_sub(1)).min(residues.len());
    let e0 = usize::from(span.end_1based()).min(residues.len()).max(s0);
    if e0 > s0 { &residues[s0..e0] } else { residues }
}

#[cfg(test)]
pub(crate) fn partition_chain_motifs(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
) -> PartitionedChainMotifs {
    partition_chain_motifs_with_posteriors(matched_motifs, ctx, &[])
}

/// Single-authority 3D holo cofactor corroboration check (`INV-KI09-FES-LIGATION-GATE-1`):
/// when `candidate_group` is `Some(group)`, requires an exact `CanonicalCofactorGroup` match
/// (preventing cross-group `ProstheticMetalOrRedox` collisions such as `6MO`/`PGD` verifying
/// `PF00384`'s `4Fe-4S cluster`); falls back to `CofactorClass` strictly when `candidate_group`
/// is `None`.
fn has_matching_verified_3d_cofactor(
    verified_3d_cofactors: &[CofactorCode],
    candidate_label: &str,
    candidate_class: pvault_core::types::CofactorClass,
) -> bool {
    let cand_group =
        super::holo_propagate::canonical_cofactor_chemical_group(candidate_label, candidate_class);
    verified_3d_cofactors.iter().any(|c| {
        let c_class = c.classify_cofactor();
        if let Some(group) = cand_group {
            let c_group = c_class.and_then(|cl| {
                super::holo_propagate::canonical_cofactor_chemical_group(c.as_str(), cl)
            });
            c_group == Some(group)
        } else {
            c_class == Some(candidate_class)
        }
    })
}

fn append_bayesian_pdom_cofactors(
    env: &CatalogMotifCollectEnv<'_>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
    use pvault_core::biophysics::{
        ApoDonorShellGeometryGrade, BayesianDecisionTier, CofactorBayesianInput,
        DecisionCostProfile, ExperimentalApoEvidence, PdbHoloHomologEvidence,
        fuse_cofactor_posterior,
    };

    let ctx = env.ctx;
    let mut cached_fe_s_ligation: Option<bool> = None;

    for pfam_cf in ctx.pdom_cofactors {
        let pfam_group = super::holo_propagate::canonical_cofactor_chemical_group(
            pfam_cf.label,
            pfam_cf.cofactor_class,
        );
        let has_matching_holo = has_matching_verified_3d_cofactor(
            ctx.verified_3d_cofactors,
            pfam_cf.label,
            pfam_cf.cofactor_class,
        );
        let mut fe_s_ligation_support = crate::dto::FeSLigationSupport::VerifiedOrMotifSupported;
        if pfam_group == Some(pvault_core::types::CanonicalCofactorGroup::IronSulfur)
            && !has_matching_holo
        {
            let has_fe_s_ligation = *cached_fe_s_ligation.get_or_insert_with(|| {
                !env.seg_low_complexity_cargo
                    && (!env.fe_s_motif_spans.is_empty()
                        || pvault_core::prosite::has_canonical_fe_s_ligation_motif(
                            resolve_seg_cargo_slice(ctx),
                        ))
            });
            if !has_fe_s_ligation {
                // INV-KI09-FES-LIGATION-GATE-1: a full-coverage experimental PDB lacking both 3D
                // Fe-S and any canonical Fe-S Cys/His ligation motif decisively refutes a bare
                // superfamily prior (`TorA` `P33225` / PDB `9H4T`). Without a full-coverage exp
                // PDB, retain the unverified 1D candidate tagged `BareFamilyPriorUnverified` so
                // apo recall stays intact without escalating to `FE_S_CLUSTER_O2_LABILE_WARN`.
                if ctx.has_full_cov_exp_pdb {
                    continue;
                }
                fe_s_ligation_support = crate::dto::FeSLigationSupport::BareFamilyPriorUnverified;
            }
        }
        let apo_ev = if ctx.has_full_cov_exp_pdb && !has_matching_holo {
            ExperimentalApoEvidence {
                apo_hit_count: 1,
                max_seq_identity_pct: 100.0,
            }
        } else {
            ExperimentalApoEvidence::default()
        };
        let posterior = fuse_cofactor_posterior(CofactorBayesianInput {
            pfam_eb_prior: Some(f32::from(pfam_cf.posterior_permille) / 1000.0),
            donor_shell_geometry: ApoDonorShellGeometryGrade::Unavailable,
            pdb_holo: PdbHoloHomologEvidence {
                holo_hit_count: u16::from(has_matching_holo),
                max_seq_identity_pct: if has_matching_holo { 100.0 } else { 0.0 },
            },
            experimental_apo: apo_ev,
            cost_profile: DecisionCostProfile::LowCostInfoHint,
        });
        if posterior.tier == BayesianDecisionTier::ConfidentNegative {
            continue;
        }
        upsert_cofactor_annotation(
            cofactors,
            CofactorAnnotationDto {
                label: pfam_cf.label.to_owned(),
                cofactor_class: pfam_cf.cofactor_class,
                provenance: CofactorProvenance::Motif1d,
                verified_3d: false,
                chain_ids: Vec::new(),
                binding_span: None,
                bayesian_posterior: Some(posterior),
                pdb_holo_occupancy: None,
                fe_s_ligation_support,
            },
        );
    }
}

/// Cohesive supplemental structural & Pfam Ig domain context threaded into motif partitioning
/// without breaking existing [`ContextualMotifContext`] test constructors.
#[derive(Copy, Clone, Default)]
pub(crate) struct MotifStructuralExtras<'a> {
    pub(crate) structural_model: Option<&'a ChainStructuralModel>,
    pub(crate) pdom_ig_spans: &'a [ConstructSpan1],
    pub(crate) pdom_v_set_spans: &'a [ConstructSpan1],
    pub(crate) pdom_c1_set_spans: &'a [ConstructSpan1],
    pub(crate) pdom_znf_spans: &'a [ConstructSpan1],
    pub(crate) ig_class: super::biology::IgBiologyClass,
}

#[cfg(test)]
pub(crate) fn partition_chain_motifs_with_posteriors(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
    loop_sidedness_posteriors: &[pvault_core::biophysics::LoopSidednessPosterior],
) -> PartitionedChainMotifs {
    partition_chain_motifs_with_posteriors_and_extras(
        matched_motifs,
        ctx,
        loop_sidedness_posteriors,
        MotifStructuralExtras::default(),
    )
}

#[inline]
fn is_fe_s_ferredoxin_motif_id(id: &str) -> bool {
    matches!(id, "fe4s4_ferredoxin" | "fe2s2_ferredoxin" | "rieske_2fe2s")
}

/// Pre-collects all Fe-S ferredoxin motif spans across `matched_motifs` and `active_metal_spans`
/// prior to iterating `matched_motifs` so Fe-S vs. C4 `ZnF` mutual exclusion is permutation-invariant.
fn collect_fe_s_motif_spans(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    active_metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
) -> Vec<ConstructSpan1> {
    let mut spans = Vec::new();
    for m in matched_motifs {
        if is_fe_s_ferredoxin_motif_id(m.id.as_str()) {
            spans.extend_from_slice(&m.spans);
        }
    }
    for ms in active_metal_spans {
        if is_fe_s_ferredoxin_motif_id(ms.motif_id)
            && let Some(sp) = ConstructSpan1::from_raw_1based(ms.start_pos, ms.end_pos)
        {
            spans.push(sp);
        }
    }
    spans
}

struct CatalogMotifCollectEnv<'a> {
    ctx: &'a ContextualMotifContext<'a>,
    extras: MotifStructuralExtras<'a>,
    fe_s_motif_spans: &'a [ConstructSpan1],
    seg_low_complexity_cargo: bool,
}

pub(crate) fn partition_chain_motifs_with_posteriors_and_extras(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
    loop_sidedness_posteriors: &[pvault_core::biophysics::LoopSidednessPosterior],
    extras: MotifStructuralExtras<'_>,
) -> PartitionedChainMotifs {
    let _ = ctx.states_3di;
    let mut liability_motifs = Vec::new();
    let mut cofactors = Vec::new();
    let residues = ctx.construct_slice.residues();
    let seg_low_complexity_cargo =
        is_extreme_low_complexity_homopolymer(resolve_seg_cargo_slice(ctx));
    let imgt_v_windows = if ctx.intent == ConstructCompartmentIntent::Secreted {
        let triads = collect_imgt_v_domain_triad_spans(residues);
        expand_imgt_v_domain_windows(residues, &triads, extras.pdom_c1_set_spans)
    } else {
        Vec::new()
    };
    let nglyc_sites =
        scan_classified_nglyc_sites(ctx, loop_sidedness_posteriors, extras, &imgt_v_windows);
    let mut ploop_spans: Vec<[u16; 2]> = Vec::new();

    let active_metal_spans: Vec<pvault_core::prosite::StructuralMetalMotifSpan> =
        pvault_core::prosite::extract_curated_structural_metal_clusters(residues)
            .into_iter()
            .filter(|span| {
                !is_span_refuted_in_3d(
                    ctx.refuted_3d_metal_spans,
                    span.motif_id,
                    span.start_pos,
                    span.end_pos,
                )
            })
            .collect();
    let fe_s_motif_spans = collect_fe_s_motif_spans(matched_motifs, &active_metal_spans);
    let env = CatalogMotifCollectEnv {
        ctx,
        extras,
        fe_s_motif_spans: &fe_s_motif_spans,
        seg_low_complexity_cargo,
    };

    for m in matched_motifs {
        collect_matched_catalog_motif(
            m,
            &env,
            &mut ploop_spans,
            &mut liability_motifs,
            &mut cofactors,
        );
    }

    // INV-D2-PFAM-PDOM-COFACTOR-2: fuse curated obligate prosthetic-cofactor Pfam `.pdom` EB
    // priors with optional experimental-apo negative evidence via `fuse_cofactor_posterior`.
    append_bayesian_pdom_cofactors(&env, &mut cofactors);

    let sorted_tm_spans = if ctx.has_signal_peptide {
        sorted_tm_spans_from_topology(ctx.topology_spans)
    } else {
        Vec::new()
    };
    for span in &active_metal_spans {
        if span.motif_id == "nifq_mofes" {
            let overlaps_metal_geom = ctx
                .metal_coordinated_residues
                .iter()
                .any(|p| p.get() >= span.start_pos && p.get() <= span.end_pos);
            let provenance = if overlaps_metal_geom {
                CofactorProvenance::Geometry3d
            } else {
                if seg_low_complexity_cargo {
                    continue;
                }
                // INV-APO-OXIDIZING-1: suppress uncorroborated Motif1d thiolate clusters outside
                // strictly reducing cytosolic domains on signal-peptide-bearing secretory chains.
                if ctx.has_signal_peptide
                    && !is_span_strictly_reducing_cytosolic(
                        span.start_pos,
                        span.end_pos,
                        &sorted_tm_spans,
                        ctx.raw_membrane_n_term_topology,
                    )
                {
                    continue;
                }
                CofactorProvenance::Motif1d
            };
            upsert_cofactor_annotation(
                &mut cofactors,
                annotation_from_cofactor_hint("NifQ [Mo-3Fe-4S] Cofactor Cluster", provenance),
            );
        }
    }

    append_curated_liability_motifs(
        ctx,
        &active_metal_spans,
        &nglyc_sites,
        &mut liability_motifs,
    );
    append_sea_autoproteolysis_if_eligible(ctx, &ploop_spans, &mut liability_motifs);
    PartitionedChainMotifs {
        liability_motifs,
        cofactors,
        nglyc_sites,
    }
}

fn collect_matched_catalog_motif(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    env: &CatalogMotifCollectEnv<'_>,
    ploop_spans: &mut Vec<[u16; 2]>,
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
    let ctx = env.ctx;
    if is_nucleotide_ploop_motif(m) {
        for sp in &m.spans {
            ploop_spans.push([sp.start_1based(), sp.end_1based()]);
        }
    }
    if matches!(
        m.category,
        pvault_query::prosite::MotifCategory::ConstructLiability
            | pvault_query::prosite::MotifCategory::ProteaseCleavage
    ) {
        // Single `@free_dithiol_cx2c` and `@n_glycosylation` emitter (`INV-COF-SSOT-REDOX-3`):
        // defer both to `append_curated_liability_motifs`.
        if m.id == "free_dithiol_cx2c" || m.id == "n_glycosylation" {
            return;
        }
        let handle_tag = m.handle.strip_prefix('@').unwrap_or(m.handle.as_str());
        let (first_core_span, core_hits) = if m.spans.is_empty() {
            (None, 0usize)
        } else {
            let mut first = None;
            let mut count = 0usize;
            for &sp in &m.spans {
                if ctx.target_core_bounds.is_none_or(|core| {
                    sp.start_1based() >= core.start_1based() && sp.end_1based() <= core.end_1based()
                }) {
                    if first.is_none() {
                        first = Some(sp);
                    }
                    count += 1;
                }
            }
            if first.is_none() {
                return;
            }
            (first, count)
        };
        liability_motifs.push(StructuredLiabilityMotif::from_parts_with_hits(
            handle_tag,
            &m.name,
            first_core_span,
            core_hits,
        ));
    } else if matches!(
        m.category,
        pvault_query::prosite::MotifCategory::CofactorMetal
    ) {
        collect_cofactor_catalog_motif(m, env, cofactors);
    }
}

fn has_strictly_cytosolic_unrefuted_metal_span(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    ctx: &ContextualMotifContext<'_>,
) -> bool {
    let sorted_tm_spans = sorted_tm_spans_from_topology(ctx.topology_spans);
    m.spans.iter().any(|sp| {
        !is_span_refuted_in_3d(
            ctx.refuted_3d_metal_spans,
            m.id.as_str(),
            sp.start_1based(),
            sp.end_1based(),
        ) && is_span_strictly_reducing_cytosolic(
            sp.start_1based(),
            sp.end_1based(),
            &sorted_tm_spans,
            ctx.raw_membrane_n_term_topology,
        )
    })
}

fn is_c4_znf_suppressed_by_fe_s_or_lacks_corroboration(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    env: &CatalogMotifCollectEnv<'_>,
    overlaps_metal_geom: bool,
) -> bool {
    use super::holo_propagate::{CanonicalCofactorGroup, canonical_cofactor_chemical_group};

    let ctx = env.ctx;
    // Mutual exclusion against [4Fe-4S] / [2Fe-2S] / Rieske ferredoxins (e.g. Clostridium ferredoxin):
    let has_fe_s_cluster_evidence = ctx
        .verified_3d_cofactors
        .iter()
        .any(CofactorCode::is_polynuclear_fe_s_cluster)
        || ctx.pdom_cofactors.iter().any(|cf| {
            canonical_cofactor_chemical_group(cf.label, cf.cofactor_class)
                == Some(CanonicalCofactorGroup::IronSulfur)
        })
        || m.spans
            .iter()
            .any(|sp| env.fe_s_motif_spans.iter().any(|fe| fe.overlaps(*sp)));
    if has_fe_s_cluster_evidence {
        return true;
    }
    // Require 3D structural metal geometry OR Pfam zinc-finger/zinc-binding family OR 3D ZN corroboration:
    let has_zn_corroboration = overlaps_metal_geom
        || ctx.verified_3d_cofactors.iter().any(|c| c.as_str() == "ZN")
        || m.spans
            .iter()
            .any(|sp| env.extras.pdom_znf_spans.iter().any(|z| z.overlaps(*sp)))
        || ctx.pdom_cofactors.iter().any(|cf| {
            canonical_cofactor_chemical_group(cf.label, cf.cofactor_class)
                == Some(CanonicalCofactorGroup::Zinc)
        });
    !has_zn_corroboration
}

fn collect_cofactor_catalog_motif(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    env: &CatalogMotifCollectEnv<'_>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
    let ctx = env.ctx;
    let seg_low_complexity_cargo = env.seg_low_complexity_cargo;
    // INV-D1-COFACTOR-SEA-5: retire bare/degenerate non-PROSITE 1D cofactor regexes (including
    // `his_metal_hx3h`, which relies on 3D ZN holo/apo donor-shell detection or Pfam Zn annotation
    // instead) from automatic `COFACTOR_SUPPLEMENTATION_HINT` emission while keeping them intact
    // in `pvault-core::prosite::CURATED_MOTIFS` for explicit Query DSL searches.
    if matches!(
        m.id.as_str(),
        "zinc_hook_cxxc"
            | "radical_sam_cxxxcyyc"
            | "plp_schiff_base_lys"
            | "rossmann_gxggxg"
            | "his_metal_hx3h"
    ) || m.handle == "@his_metal_hx3h"
    {
        return;
    }
    let provenance = if is_multi_knuckle_structural_metal_motif_id(&m.id) {
        if !m.spans.is_empty()
            && m.spans.iter().all(|sp| {
                is_span_refuted_in_3d(
                    ctx.refuted_3d_metal_spans,
                    m.id.as_str(),
                    sp.start_1based(),
                    sp.end_1based(),
                )
            })
        {
            return;
        }
        let overlaps_metal_geom = m.spans.iter().any(|sp| {
            ctx.metal_coordinated_residues
                .iter()
                .any(|p| p.get() >= sp.start_1based() && p.get() <= sp.end_1based())
        });
        if matches!(m.id.as_str(), "gata_zinc_finger" | "nuclear_receptor_c4")
            && is_c4_znf_suppressed_by_fe_s_or_lacks_corroboration(m, env, overlaps_metal_geom)
        {
            return;
        }
        if overlaps_metal_geom {
            CofactorProvenance::Geometry3d
        } else {
            CofactorProvenance::Motif1d
        }
    } else {
        CofactorProvenance::Motif1d
    };
    // INV-W4B-SEG-GATE-5: extreme low-complexity/homopolymer cargo (Wootton & Federhen 1993
    // Shannon entropy < 0.50 bits, e.g. C*80 / His6-TEV-C*80) falls outside the globular-proteome
    // applicability domain of 1D PROSITE cofactor regexes; abstain from uncorroborated Motif1d
    // emissions while preserving verified 3D Geometry3d/PdbHolo cofactors.
    if provenance == CofactorProvenance::Motif1d && seg_low_complexity_cargo {
        return;
    }
    // INV-APO-OXIDIZING-1 (aligned with INV-W4B-SECRETED-SIDEDNESS-3): on signal-peptide-bearing
    // secretory chains, suppress uncorroborated `Motif1d` multi-knuckle thiolate clusters unless at
    // least one unrefuted match span lies strictly in a reducing cytosolic compartment.
    if provenance == CofactorProvenance::Motif1d
        && ctx.has_signal_peptide
        && is_multi_knuckle_structural_metal_motif_id(&m.id)
        && !has_strictly_cytosolic_unrefuted_metal_span(m, ctx)
    {
        return;
    }
    // INV-D2-PROSITE-3D-EXCLUSIVITY-3 & INV-W1B-COFACTOR-MOTIF-7:
    // (1) `heme_c_cxxch` (`PS00190`, bare 5-aa `CxxCH`) requires corroboration by a Pfam c-type
    //     cytochrome domain (`PF00034` / `CL0022`) OR a verified 3D holo porphyrin/heme ligand
    //     (retiring false positives on Cys-rich extracellular domains like `EGFR`), and remains
    //     mutually exclusive with 3D covalent disulfides on either Cys (`s` or `s+3`).
    // (2) Refute 1D `Motif1d` PROSITE cofactor emission when a full-coverage experimental PDB
    //     structure (`is_experimental()`, `>= 70%` mapped) carries zero matching `BioLiP2`
    //     biological ligand of the same `CofactorClass`.
    if m.id == "heme_c_cxxch" || m.secondary_id.as_deref() == Some("PS00190") {
        let has_heme_c_support = ctx.has_cytochrome_c_pdom
            || ctx
                .pdom_cofactors
                .iter()
                .any(|cf| pvault_core::types::is_pfam_cytochrome_c_family(cf.accession))
            || ctx
                .verified_3d_cofactors
                .iter()
                .any(CofactorCode::is_porphyrin_heme);
        if !has_heme_c_support {
            return;
        }
        if !m.spans.is_empty() && !ctx.disulfide_bonded_residues.is_empty() {
            let any_unbridged = m.spans.iter().any(|sp| {
                let c1 = sp.start_1based();
                let c2 = c1.saturating_add(3);
                let c1_ss = ConstructPos1::new(c1)
                    .is_some_and(|p| ctx.disulfide_bonded_residues.binary_search(&p).is_ok());
                let c2_ss = ConstructPos1::new(c2)
                    .is_some_and(|p| ctx.disulfide_bonded_residues.binary_search(&p).is_ok());
                !c1_ss && !c2_ss
            });
            if !any_unbridged {
                return;
            }
        }
    }
    let ann = annotation_from_cofactor_hint(&m.name, provenance);
    // INV-KI09-FES-LIGATION-GATE-1: exempt unrefuted canonical Fe-S catalog motifs
    // (`fe4s4_ferredoxin`, `fe2s2_ferredoxin`, `rieske_2fe2s`, already gated on
    // `!seg_low_complexity_cargo`, `!is_span_refuted_in_3d`, and cytosolic oxidizing guard)
    // from the apo-PDB drop so aerobically stripped true Fe-S enzymes still warn without `.pdom`;
    // for all other Motif1d catalog hits, apply group-exact 3D holo corroboration matching.
    if provenance == CofactorProvenance::Motif1d
        && ctx.has_full_cov_exp_pdb
        && !is_fe_s_ferredoxin_motif_id(m.id.as_str())
        && !has_matching_verified_3d_cofactor(
            ctx.verified_3d_cofactors,
            &ann.label,
            ann.cofactor_class,
        )
    {
        return;
    }
    upsert_cofactor_annotation(cofactors, ann);
}

fn append_sea_autoproteolysis_if_eligible(
    ctx: &ContextualMotifContext<'_>,
    ploop_spans: &[[u16; 2]],
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
) {
    // INV-D1-COFACTOR-SEA-5: require pre-DOMAK `.pdom` Pfam `PF01390` (SEA domain) overlap in
    // addition to secretory/membrane compartment eligibility so bacterial SP+ proteins never emit
    // false `@sea_autoproteolysis` warnings on incidental 5-mer `G-S-[IVL]-[IVL]-[IVLA]` hits.
    if ctx.pdom_sea_spans.is_empty() {
        return;
    }
    let sea_compartment_eligible = ctx.intent == ConstructCompartmentIntent::Secreted
        || ctx.has_signal_peptide
        || ctx.tm_helices > 0;
    if !sea_compartment_eligible {
        return;
    }
    let residues = ctx.construct_slice.residues();
    let mut first_sea_span: Option<ConstructSpan1> = None;
    let mut sea_hits = 0usize;
    for (i, w) in residues.windows(5).enumerate() {
        let is_canonical_sea = w[0] == Residue::G
            && w[1] == Residue::S
            && matches!(w[2], Residue::I | Residue::V | Residue::L)
            && matches!(w[3], Residue::I | Residue::V | Residue::L)
            && matches!(w[4], Residue::I | Residue::V | Residue::L | Residue::A);
        if !is_canonical_sea {
            continue;
        }
        let start_1based = u16::try_from(i + 1).unwrap_or(u16::MAX);
        let end_1based = start_1based.saturating_add(4);
        let Some(sp) = ConstructSpan1::from_raw_1based(start_1based, end_1based) else {
            continue;
        };
        if !ctx.pdom_sea_spans.iter().any(|sea| sea.overlaps(sp)) {
            continue;
        }
        if let Some(core) = ctx.target_core_bounds
            && (start_1based < core.start_1based() || end_1based > core.end_1based())
        {
            continue;
        }
        let overlaps_ploop = ploop_spans
            .iter()
            .any(|&[ps, pe]| ps <= end_1based && pe >= start_1based);
        let helical_cleavage_site = ctx.atoms0.is_some_and(|atoms| {
            let atom_idx_opt = if let Some(proj) = ctx.projection {
                proj.construct_to_atom_usize(i + 1)
            } else {
                (atoms.len() == residues.len()).then_some(i + 1)
            };
            atom_idx_opt.is_some_and(|atom_idx| {
                pvault_3d::is_residue_in_alpha_helix_3d_with_gaps(atoms, atom_idx, ctx.gap_runs)
            })
        });
        if !overlaps_ploop && !helical_cleavage_site {
            if first_sea_span.is_none() {
                first_sea_span = Some(sp);
            }
            sea_hits += 1;
        }
    }
    if let Some(sp) = first_sea_span {
        liability_motifs.push(StructuredLiabilityMotif::from_parts_with_hits(
            "sea_autoproteolysis",
            "SEA-domain Gly|Ser autoproteolysis consensus",
            Some(sp),
            sea_hits,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_surface_audit(disulfides: u16, metal_cys: u16) -> ChainSurfaceAuditDto {
        ChainSurfaceAuditDto {
            max_sap_8a: 0.0,
            folded_surface_residues_count: 100,
            disulfide_pairs: Vec::new(),
            disulfide_pairs_total_count: disulfides,
            interchain_disulfide_cysteines_count: 0,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: metal_cys,
            metal_coordinated_residues: Vec::new(),
            protected_interface_residues_count: 0,
            template_accession: None,
            template_source: None,
            template_coverage_pct: None,
            projected_domains: Vec::new(),
        }
    }

    #[test]
    fn test_oxidizing_compartment_guard_on_speculative_geometry3d_metal() {
        // Disulfide-rich secreted ectodomain (SP + 5 disulfides) with speculative 2-Cys Geometry3d
        // call must NOT announce "Zn2+ / structural metal" without PdbHolo or conserved C4 shell.
        let mut cofactors = Vec::new();
        let sa_spec = make_surface_audit(5, 2);
        merge_extra_cofactors(
            &mut cofactors,
            Vec::new(),
            &ExtraCofactorMergeCtx {
                surface_audit: Some(&sa_spec),
                has_signal_peptide: true,
                clade_neff: Some(5.0),
                has_full_cov_resolved_exp_pdb: false,
            },
        );
        assert!(
            cofactors.is_empty(),
            "Speculative Geometry3d metal on disulfide-rich secreted ectodomain must be suppressed"
        );

        // Conserved 4-Cys tetrahedral shell (Neff >= 20) IS preserved even with signal peptide.
        let sa_c4 = make_surface_audit(4, 4);
        merge_extra_cofactors(
            &mut cofactors,
            Vec::new(),
            &ExtraCofactorMergeCtx {
                surface_audit: Some(&sa_c4),
                has_signal_peptide: true,
                clade_neff: Some(35.0),
                has_full_cov_resolved_exp_pdb: false,
            },
        );
        assert_eq!(cofactors.len(), 1);
        assert_eq!(cofactors[0].provenance, CofactorProvenance::Geometry3d);

        // Cytosolic protein (no signal peptide) with 2-Cys C2H2 zinc finger IS preserved.
        let mut cyto_cofactors = Vec::new();
        merge_extra_cofactors(
            &mut cyto_cofactors,
            Vec::new(),
            &ExtraCofactorMergeCtx {
                surface_audit: Some(&sa_spec),
                has_signal_peptide: false,
                clade_neff: Some(5.0),
                has_full_cov_resolved_exp_pdb: false,
            },
        );
        assert_eq!(cyto_cofactors.len(), 1);
        assert_eq!(cyto_cofactors[0].provenance, CofactorProvenance::Geometry3d);
    }

    #[test]
    fn test_cmm3_single_cys_hx3h_spillover_rejected_and_two_cys_preserved() {
        let mut cofactors_1 = Vec::new();
        let sa_1 = make_surface_audit(0, 1);
        merge_extra_cofactors(
            &mut cofactors_1,
            Vec::new(),
            &ExtraCofactorMergeCtx {
                surface_audit: Some(&sa_1),
                has_signal_peptide: false,
                clade_neff: Some(50.0),
                has_full_cov_resolved_exp_pdb: false,
            },
        );
        assert!(
            cofactors_1.is_empty(),
            "metal_coordinated_cysteines_count == 1 (HxxxH spillover) must NOT emit Zn2+ / structural metal"
        );

        let mut cofactors_2 = Vec::new();
        let sa_2 = make_surface_audit(0, 2);
        merge_extra_cofactors(
            &mut cofactors_2,
            Vec::new(),
            &ExtraCofactorMergeCtx {
                surface_audit: Some(&sa_2),
                has_signal_peptide: false,
                clade_neff: Some(50.0),
                has_full_cov_resolved_exp_pdb: false,
            },
        );
        assert_eq!(cofactors_2.len(), 1);
        assert_eq!(cofactors_2[0].provenance, CofactorProvenance::Geometry3d);
    }

    #[test]
    fn test_apo_oxidizing_1_span_level_cytosolic_sidedness_guard() {
        use pvault_core::prosite::MotifCatalogSource;
        use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCategory};

        static TYPE1_TM: [TopologySpanDto; 1] = [TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: match ConstructSpan1::from_raw_1based(50, 70) {
                Some(s) => s,
                None => unreachable!(),
            },
            peak_score: 2.5,
            heptad_stutters: None,
            oligomer_state: None,
            provenance: None,
        }];

        let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .cycle()
            .take(120)
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();
        let poly = PolypeptideSlice::full_length(&seq);
        let mk_motif = |id: &str, name: &str, s: u16, e: u16| MatchedCatalogMotifDto {
            id: id.to_owned(),
            secondary_id: None,
            handle: format!("@{id}"),
            name: name.to_owned(),
            pattern: String::new(),
            category: MotifCategory::CofactorMetal,
            category_label: "Cofactor/Metal".to_owned(),
            source: MotifCatalogSource::Curated,
            description: String::new(),
            is_3di: false,
            high_frequency: false,
            spans: vec![ConstructSpan1::from_raw_1based(s, e).expect("span")],
        };
        let mk_ctx = |topo_spans: &'static [TopologySpanDto]| ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            has_signal_peptide: true,
            sp_cleavage_pos: None,
            tm_helices: u8::try_from(topo_spans.len()).unwrap_or(0),
            raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            target_core_bounds: None,
            mature_span: None,
            topology_spans: topo_spans,
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
        };

        // 1. Pure secreted SP+ protein (0 TMs): uncorroborated Motif1d suppressed
        let gata_ecto = mk_motif("gata_zinc_finger", "GATA / FCS-Like C4 Zinc Finger", 30, 55);
        assert!(
            partition_chain_motifs(&[gata_ecto], &mk_ctx(&[]))
                .cofactors
                .is_empty()
        );

        // 2. Type-I TM (SP + TM 50..=70, N-term outside): ecto, straddle, intramembrane suppressed;
        //    strictly cytosolic RING (80..=110) preserved.
        let type1_ctx = mk_ctx(&TYPE1_TM);
        for (s, e, desc) in [
            (20, 40, "ectodomain"),
            (60, 85, "TM-straddling"),
            (52, 68, "intramembrane"),
        ] {
            let m = mk_motif("ring_finger_c3hc4", "RING Finger C3HC4 Zinc Finger", s, e);
            assert!(
                partition_chain_motifs(&[m], &type1_ctx)
                    .cofactors
                    .is_empty(),
                "{desc} Motif1d must be suppressed"
            );
        }
        let ring_cyto = mk_motif(
            "ring_finger_c3hc4",
            "RING Finger C3HC4 Zinc Finger",
            80,
            110,
        );
        let preserved = partition_chain_motifs(&[ring_cyto], &type1_ctx);
        assert_eq!(preserved.cofactors.len(), 1);
    }

    #[test]
    fn bayesian_nglyc_respects_loop_sidedness_posteriors_and_disjoint_3d_cofactor_merge() {
        use pvault_core::biophysics::{
            BayesianDecisionTier, EvidenceTrail, LoopSidednessPosterior,
        };

        // 150-aa single-pass membrane protein with two N-X-T sequons:
        // aa 20..22 (loop 0, N-side) and aa 100..102 (loop 1, C-side) across TM 50..70.
        let mut seq = vec![Residue::A; 150];
        seq[19] = Residue::N;
        seq[20] = Residue::G;
        seq[21] = Residue::T;
        seq[99] = Residue::N;
        seq[100] = Residue::G;
        seq[101] = Residue::T;
        let tm = [TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: ConstructSpan1::from_raw_1based(50, 70).expect("valid tm"),
            peak_score: 2.0,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }];
        let ctx = ContextualMotifContext {
            construct_slice: PolypeptideSlice::full_length(&seq),
            intent: ConstructCompartmentIntent::Membrane,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 1,
            raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            target_core_bounds: None,
            mature_span: None,
            topology_spans: &tm,
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
        };
        // Loop 0: AmbiguousAbstain (p=0.50); Loop 1: ConfidentNegative (p=0.05, cytosolic)
        let loop_posts = [
            LoopSidednessPosterior {
                p_lumenal: 0.50,
                log_odds: 0.0,
                tier: BayesianDecisionTier::AmbiguousAbstain,
                evidence_terms: EvidenceTrail::new(),
            },
            LoopSidednessPosterior {
                p_lumenal: 0.05,
                log_odds: -2.94,
                tier: BayesianDecisionTier::ConfidentNegative,
                evidence_terms: EvidenceTrail::new(),
            },
        ];
        let part = partition_chain_motifs_with_posteriors(&[], &ctx, &loop_posts);
        // Loop 1 cytosolic site excluded; Loop 0 uncertain site retained with AmbiguousAbstain
        assert_eq!(part.nglyc_sites.len(), 1);
        assert_eq!(part.nglyc_sites[0].span.start_1based(), 20);
        assert_eq!(
            part.nglyc_sites[0].loop_sidedness_tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
    }
}
