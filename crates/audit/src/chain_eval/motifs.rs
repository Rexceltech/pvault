//! Sequence Motif Scanning, 3D Structural Refutation, and Contextual Liability Partitioning.

use super::holo_propagate::{
    annotation_from_cofactor_hint, annotation_from_observed_holo_ligand,
    annotation_from_verified_3d_code, upsert_cofactor_annotation_canonical,
};
use super::{ChainHomologyStage2, ChainStructureStage3, SingleChainAuditInput};
use crate::dto::{
    ChainSurfaceAuditDto, CofactorAnnotationDto, CofactorEvidenceTier, CofactorProvenance,
};
use crate::projection::AtomConstructProjection;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    MembraneNTermTopology, TopologySpanDto, TopologySpanKind,
    is_extreme_low_complexity_homopolymer,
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
    /// Secretory synthetic/chimeric inter-domain linker Furin/PCSK cleavage site
    /// (`R-x-[RK]-R-{P}`; Duckert et al., 2004; `INV-7`).
    SecretedSyntheticLinkerFurin = 6,
    /// Engineered Factor Xa protease site (`@factor_xa_site`).
    TagProteaseFactorXa = 7,
    /// Engineered Enterokinase protease site (`@enterokinase_site`).
    TagProteaseEnterokinase = 8,
}

const _: () = assert!(core::mem::size_of::<ProteaseLiabilityKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProteaseLiabilityKind>>() == 1);

/// Closed 1-byte classifier of engineered tag-cleavage proteases audited for internal cargo
/// collisions (`INV-L1B-1`, `INV-W11-TAG-PROTEASE-CODE-5`, aligned with `coherence.rs` Rule 4).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ActiveTagProtease {
    Tev = 1,
    Hrv3c = 2,
    Thrombin = 3,
    FactorXa = 4,
    Enterokinase = 5,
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
            Self::FactorXa => "Factor Xa",
            Self::Enterokinase => "Enterokinase",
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
            Self::FactorXa => {
                contains_ascii_ci(active_site, "factor xa")
                    || contains_ascii_word_ci(active_site, "factorxa")
            }
            Self::Enterokinase => contains_ascii_word_ci(active_site, "enterokinase"),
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
        } else if handle_tag.eq_ignore_ascii_case("factor_xa_site")
            || handle_tag.eq_ignore_ascii_case("factor_xa")
        {
            Self::TagProteaseFactorXa
        } else if handle_tag.eq_ignore_ascii_case("enterokinase_site")
            || handle_tag.eq_ignore_ascii_case("enterokinase")
        {
            Self::TagProteaseEnterokinase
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
            Self::TagProteaseFactorXa => Some(ActiveTagProtease::FactorXa),
            Self::TagProteaseEnterokinase => Some(ActiveTagProtease::Enterokinase),
            Self::None | Self::EndogenousSea | Self::SecretedSyntheticLinkerFurin => None,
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
}

impl StructuredLiabilityMotif {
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
        }
    }

    /// Returns `true` iff this motif is an actionable endogenous autoproteolytic site
    /// (`@sea_autoproteolysis`, emitting `Warning`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_actionable_endogenous_protease(&self) -> bool {
        matches!(self.protease_kind, ProteaseLiabilityKind::EndogenousSea)
    }

    /// Returns `true` iff this motif is a secretory synthetic/chimeric inter-domain linker
    /// Furin/PCSK cleavage site (`R-x-[RK]-R-{P}`, emitting `Warning`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_secreted_synthetic_linker_furin(&self) -> bool {
        matches!(
            self.protease_kind,
            ProteaseLiabilityKind::SecretedSyntheticLinkerFurin
        )
    }

    /// Returns the colliding active tag protease label (`"TEV"`, `"HRV-3C"`, `"Thrombin"`,
    /// `"Factor Xa"`, or `"Enterokinase"`) iff this motif matches either `n_protease_site` or
    /// `c_protease_site`, lies inside `mature_span`, and (for Enterokinase `DDDDK`) does not
    /// overlap a detected terminal `FLAG` tag (`DYKDDDDK`; `INV-W11-TAG-PROTEASE-CODE-5`).
    #[must_use]
    pub(crate) fn colliding_active_tag_protease(
        &self,
        n_protease_site: Option<&str>,
        c_protease_site: Option<&str>,
        mature_span: Option<ConstructSpan1>,
        detected_tags: &[pvault_core::biophysics::DetectedTerminalTagDto],
    ) -> Option<&'static str> {
        let protease = self.protease_kind.active_tag_protease()?;
        let matches_n = n_protease_site.is_some_and(|s| protease.matches_active_site_label(s));
        let matches_c = c_protease_site.is_some_and(|s| protease.matches_active_site_label(s));
        if !matches_n && !matches_c {
            return None;
        }
        if protease == ActiveTagProtease::Enterokinase
            && let Some(sp) = self.span
            && detected_tags.iter().any(|t| {
                matches!(
                    t.kind,
                    pvault_core::biophysics::TerminalTagKind::Flag
                        | pvault_core::biophysics::TerminalTagKind::ThreeXFlag
                ) && t.span.overlaps(sp)
            })
        {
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

pub(crate) struct PartitionedChainMotifs {
    pub(crate) liability_motifs: Vec<StructuredLiabilityMotif>,
    pub(crate) cofactors: Vec<CofactorAnnotationDto>,
    pub(crate) nglyc_sequon_spans: Vec<ConstructSpan1>,
}

pub(crate) use crate::structural_model::ExpPdbCoverageAuthority;

pub(crate) struct ContextualMotifContext<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) effective_host: pvault_core::biophysics::EffectiveExpressionHost,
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
    pub(crate) refuted_3d_metal_spans: &'a [(&'static str, ConstructSpan1)],
    pub(crate) metal_coordinated_residues: &'a [ConstructPos1],
    pub(crate) disulfide_bonded_residues: &'a [ConstructPos1],
    /// Sorted, deduplicated 1-based expressed-frame Cys positions proven covalently disulfide-bridged
    /// or 3D metal-coordinated (untruncated `per_res` + `spine.core.anchors` + interchain + propagated
    /// holo metal Cys, `INV-COF-SSOT-REDOX-3`).
    pub(crate) redox_occupied_cys_1based: &'a [ConstructPos1],
    pub(crate) exp_pdb_authority: ExpPdbCoverageAuthority,
    pub(crate) exp_pdb_cofactor_census: super::holo_propagate::ExpPdbCofactorCensusSummary,
    pub(crate) verified_3d_cofactors: &'a [CofactorCode],
    pub(crate) pdom_sea_spans: &'a [ConstructSpan1],
    pub(crate) pdom_znf_spans: &'a [ConstructSpan1],
    pub(crate) pdom_fad_oxidoreductase_spans: &'a [ConstructSpan1],
    pub(crate) pdom_cofactors: &'a [&'static PfamObligateCofactor],
    pub(crate) has_cytochrome_c_pdom: bool,
    pub(crate) has_kinase_domain_pdom: bool,
    pub(crate) pdom_summary: crate::linkers_orthologs::PdomFamilySummary,
    pub(crate) ig_class: super::biology::IgBiologyClass,
    pub(crate) domains: &'a [crate::structural_model::ProjectedDomain3d],
}

/// Suppresses `@myristoylation_n_gly` from construct-audit `matched_motifs` whenever a cleaved
/// N-terminal `Sec/SPI` signal peptide is detected (including MSA-backed `PVTOPO01 v3` calls that
/// 1D `SignalP-HMM` misses; `INV-MYRISTOYL-SP-EXCLUSION-5`). Leaves `@rossmann_gxggxg` and all
/// other catalog motifs strictly unchanged.
pub(crate) fn filter_biophysically_impossible_sp_motifs(
    matched_motifs: &mut Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    has_active_sec_spi: bool,
) {
    if has_active_sec_spi {
        matched_motifs.retain(|m| m.id != "myristoylation_n_gly");
    }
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
        upsert_cofactor_annotation_canonical(
            cofactors,
            annotation_from_cofactor_hint(&hint, CofactorProvenance::Motif1d),
        );
    }
    let has_specific_metal_or_fes = cofactors.iter().any(|c| {
        c.tier.is_biological_cofactor() && {
            let l = c.label.to_ascii_lowercase();
            l.contains("fe") || l.contains("zn") || l.contains("zinc") || l.contains("iron")
        }
    });
    let has_pdb_holo_prosthetic_metal_or_redox = cofactors.iter().any(|c| {
        c.tier.is_prosthetic_or_vetted_metal()
            && c.provenance == CofactorProvenance::PdbHolo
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
            upsert_cofactor_annotation_canonical(
                cofactors,
                annotation_from_cofactor_hint(
                    "Zn2+ / structural metal",
                    CofactorProvenance::Geometry3d,
                ),
            );
        }
    }
}

pub(super) struct MotifMergePdomInputs<'a> {
    pub(super) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(super) pdom_sea_spans: &'a [ConstructSpan1],
    pub(super) pdom_znf_spans: &'a [ConstructSpan1],
    pub(super) pdom_fad_oxidoreductase_spans: &'a [ConstructSpan1],
    pub(super) pdom_cofactors: &'a [&'static PfamObligateCofactor],
    pub(super) has_cytochrome_c_pdom: bool,
    pub(super) has_kinase_domain_pdom: bool,
    pub(super) pdom_summary: crate::linkers_orthologs::PdomFamilySummary,
    pub(super) ig_class: super::biology::IgBiologyClass,
}

pub(super) fn partition_and_merge_chain_motifs(
    input: &SingleChainAuditInput<'_>,
    bio: &BiophysicsSummaryDto,
    (sp_cleavage_pos, topology_spans, cleavage_profile): (
        Option<ConstructPos1>,
        &[TopologySpanDto],
        &CleavageMatureProfileDto,
    ),
    raw_cofactor_hints: Vec<String>,
    (stage2, stage3): (&ChainHomologyStage2, &ChainStructureStage3),
    pdom: &MotifMergePdomInputs<'_>,
) -> PartitionedChainMotifs {
    let model = &stage3.structural_model;
    let active_surface = model.surface_audit.as_ref();
    let metal_coordinated_residues =
        active_surface.map_or(&[][..], |s| s.metal_coordinated_residues.as_slice());
    let is_composite = model.is_composite();
    let pre_resolved_3d = (!is_composite)
        .then_some(input.spine.pre_resolved_3d.as_deref())
        .flatten();
    let ctx = ContextualMotifContext {
        construct_slice: input.chain.as_polypeptide_slice(),
        intent: input.query.intent,
        effective_host: input.query.policy().effective_host,
        has_signal_peptide: bio.has_signal_peptide,
        sp_cleavage_pos,
        tm_helices: bio.tm_helices,
        raw_membrane_n_term_topology: pdom.raw_membrane_n_term_topology,
        target_core_bounds: cleavage_profile.target_core_span,
        mature_span: cleavage_profile.mature_span,
        topology_spans,
        atoms0: pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice()),
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: (!is_composite)
            .then_some(input.spine.core.projection.as_ref())
            .flatten(),
        refuted_3d_metal_spans: if is_composite {
            &[]
        } else {
            &input.spine.core.refuted_3d_metal_spans
        },
        metal_coordinated_residues,
        disulfide_bonded_residues: &model.disulfide_bonded_cys_1based,
        redox_occupied_cys_1based: &model.redox_occupied_cys_1based,
        exp_pdb_authority: model.evidence.exp_pdb_authority,
        exp_pdb_cofactor_census: model.evidence.exp_pdb_cofactor_census,
        verified_3d_cofactors: &model.verified_3d_cofactors,
        pdom_sea_spans: pdom.pdom_sea_spans,
        pdom_znf_spans: pdom.pdom_znf_spans,
        pdom_fad_oxidoreductase_spans: pdom.pdom_fad_oxidoreductase_spans,
        pdom_cofactors: pdom.pdom_cofactors,
        has_cytochrome_c_pdom: pdom.has_cytochrome_c_pdom,
        has_kinase_domain_pdom: pdom.has_kinase_domain_pdom,
        pdom_summary: pdom.pdom_summary,
        ig_class: pdom.ig_class,
        domains: &model.domains,
    };
    let mut motifs = partition_chain_motifs(&input.spine.matched_motifs, &ctx);
    if model.verified_3d_cofactor_spans.is_empty() {
        for &cf in &model.verified_3d_cofactors {
            if let Some(ann) = annotation_from_verified_3d_code(cf) {
                upsert_cofactor_annotation_canonical(&mut motifs.cofactors, ann);
            }
        }
    } else {
        for &entry in &model.verified_3d_cofactor_spans {
            if let Some(ann) = annotation_from_observed_holo_ligand(entry) {
                upsert_cofactor_annotation_canonical(&mut motifs.cofactors, ann);
            }
        }
    }
    merge_extra_cofactors(
        &mut motifs.cofactors,
        raw_cofactor_hints,
        &ExtraCofactorMergeCtx {
            surface_audit: active_surface,
            has_signal_peptide: bio.has_signal_peptide,
            clade_neff: stage2.anchor.clade_outcome().neff(),
            has_full_cov_resolved_exp_pdb: model
                .evidence
                .exp_pdb_authority
                .has_high_res_apo_authority(),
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

fn resolve_mature_post_sp_slice_bounds(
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
    sorted_tm_spans: &[ConstructSpan1],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> bool {
    if sorted_tm_spans
        .iter()
        .any(|sp| pos_1based >= sp.start_1based() && pos_1based <= sp.end_1based())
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
        .filter(|sp| sp.end_1based() < pos_1based)
        .count();
    match raw_membrane_n_term_topology {
        MembraneNTermTopology::LumenalOrPeriplasmicOutside => seg_idx.is_multiple_of(2),
        MembraneNTermTopology::CytosolicInside => !seg_idx.is_multiple_of(2),
        MembraneNTermTopology::Indeterminate => true,
    }
}

/// Scans the mature post-signal-peptide / post-cleavable-tag slice (`mature_s0..mature_e0`) for
/// canonical `N-{P}-[ST]-{P}` N-glycosylation sequons and returns neutral factual 3-residue
/// `[asn, ser_or_thr]` 1-based expressed-construct spans sorted ascending.
pub(crate) fn scan_mature_nglyc_sequon_spans(
    residues: &[Residue],
    sp_cleavage_pos: Option<ConstructPos1>,
    mature_span: Option<ConstructSpan1>,
) -> Vec<ConstructSpan1> {
    let (mature_s0, mature_e0) =
        resolve_mature_post_sp_slice_bounds(residues.len(), sp_cleavage_pos, mature_span);
    if mature_e0.saturating_sub(mature_s0) < 4 {
        return Vec::new();
    }
    let mut spans = Vec::new();
    for (rel_i, w) in residues[mature_s0..mature_e0].windows(4).enumerate() {
        if w[0] == Residue::N
            && w[1] != Residue::P
            && matches!(w[2], Residue::S | Residue::T)
            && w[3] != Residue::P
            && let Ok(start_1based) = u16::try_from(mature_s0 + rel_i + 1)
            && let Some(end_1based) = start_1based.checked_add(2)
            && let Some(sp) = ConstructSpan1::from_raw_1based(start_1based, end_1based)
        {
            spans.push(sp);
        }
    }
    spans
}

/// Builds sorted 1-based `TransmembraneHelix` intervals from `topology_spans`.
/// Shared across `chain_eval/motifs.rs`, `chain_eval/diagnostics_view.rs`, and `chain_eval/mod.rs`.
pub(super) fn sorted_tm_spans_from_topology(
    topology_spans: &[TopologySpanDto],
) -> Vec<ConstructSpan1> {
    let mut tm_spans: Vec<ConstructSpan1> = topology_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix)
        .map(|sp| sp.span)
        .collect();
    tm_spans.sort_unstable_by_key(|sp| (sp.start_1based(), sp.end_1based()));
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
    sorted_tm_spans: &[ConstructSpan1],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> bool {
    if sorted_tm_spans
        .iter()
        .any(|tm| start_1based <= tm.end_1based() && end_1based >= tm.start_1based())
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

/// Returns `true` iff `residues` contains a conserved `IgG` Fc CH2 signature (`F-[LI]-F-P-P-K`
/// covering human `IgG1`–4 `FLFPPK` and murine `IgG1`/2a/2b `FIFPPK` including aglycosylated
/// `N297A/Q` Fc, or 7-aa Kabat/EU `Q-[YF]-N-S-T-[YF]-R` spanning `Q295–R301`), excluding generic
/// 4-mer `N-S-T-[FY]` sequons on non-antibody Ig-CAMs/RTKs (`D6-M3`).
#[inline]
fn has_conserved_igg_ch2_fc_signature(residues: &[Residue]) -> bool {
    let has_flfppk = residues.windows(6).any(|w| {
        w[0] == Residue::F
            && matches!(w[1], Residue::L | Residue::I)
            && w[2] == Residue::F
            && w[3] == Residue::P
            && w[4] == Residue::P
            && w[5] == Residue::K
    });
    if has_flfppk {
        return true;
    }
    residues.windows(7).any(|w| {
        w[0] == Residue::Q
            && matches!(w[1], Residue::Y | Residue::F)
            && w[2] == Residue::N
            && w[3] == Residue::S
            && w[4] == Residue::T
            && matches!(w[5], Residue::Y | Residue::F)
            && w[6] == Residue::R
    })
}

/// Exempts canonical `IgG` inter-heavy-chain core hinge motifs (`CPPC` `IgG1`/`IgG2`/`IgG4`-S228P
/// and `CPSC` `IgG4`) strictly on verified Ig/Fc domain contexts (`FullIgHeavy`, `FabHeavy`, or
/// `OtherIgDomain` corroborated by dual-`C1-set` `PF07654` Fc architecture `c1_set_count >= 2`
/// or a conserved `IgG` CH2 Fc signature), never exempting unrelated secreted non-Ig proteins or
/// single-`C1-set` MHC/β2m/TCR/CD1 chains (`D6-M3`).
#[inline]
fn is_exempt_igg_hinge_cx2c(
    residues: &[Residue],
    span: ConstructSpan1,
    ig_class: super::biology::IgBiologyClass,
    pdom_summary: crate::linkers_orthologs::PdomFamilySummary,
) -> bool {
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based());
    if !matches!(
        residues.get(s0..e0),
        Some([Residue::C, Residue::P, Residue::P | Residue::S, Residue::C])
    ) {
        return false;
    }
    match ig_class {
        super::biology::IgBiologyClass::FullIgHeavy | super::biology::IgBiologyClass::FabHeavy => {
            true
        }
        super::biology::IgBiologyClass::OtherIgDomain => {
            pdom_summary.c1_set_count() >= 2 || has_conserved_igg_ch2_fc_signature(residues)
        }
        super::biology::IgBiologyClass::None
        | super::biology::IgBiologyClass::Vhh
        | super::biology::IgBiologyClass::FabLight
        | super::biology::IgBiologyClass::ScFv => false,
    }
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

fn append_curated_liability_motifs(
    env: &CatalogMotifCollectEnv<'_>,
    active_metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
) {
    let ctx = env.ctx;
    let purely_cytosolic = ctx.intent == ConstructCompartmentIntent::Cytosolic
        && !ctx.has_signal_peptide
        && ctx.tm_helices == 0;

    for hit in pvault_core::prosite::scan_curated_construct_liability_motifs(ctx.construct_slice) {
        // Authoritative N-glycosylation inventory lives exclusively on `nglyc_sequon_spans`
        // (3-aa `N-X-[ST]` spans); never emit duplicate 4-aa `@n_glycosylation` strings.
        if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::NLinkedGlycosylation {
            continue;
        }
        if purely_cytosolic && hit.motif_id.is_secretory_compartment_only() {
            continue;
        }
        // INV-W7-9 & INV-W9-EXPLICIT-HOST-3: gate strictly eukaryotic Golgi/secretory/ECM
        // liability motifs (`@furin_cleavage`, `@c_term_lys_clipping`, `@integrin_rgd`) on an
        // explicit eukaryotic host (`is_eukaryotic()`), never leaking under `Unspecified` or `EColi`.
        if !ctx.effective_host.is_eukaryotic() && hit.motif_id.is_eukaryotic_host_only() {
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
            if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::FreeDithiolCx2c {
                let overlaps_metal = active_metal_spans.iter().any(|ms| {
                    ms.all_ligands()
                        .any(|p| p >= sp.start_1based() && p <= sp.end_1based())
                });
                if overlaps_metal {
                    continue;
                }
                // INV-COF-SSOT-REDOX-3 & INV-W7-9: suppress any `CxxC` span when EITHER endpoint
                // (`start` or `end`) is metal-coordinated (e.g., `FDX1 P10109` `[2Fe-2S]` Cys152
                // adjacent to free Cys155), OR when both thiol endpoints are proven 3D
                // redox-occupied (disulfide-bridged or metal-coordinated).
                let either_cys_metal = !ctx.metal_coordinated_residues.is_empty()
                    && (ctx.metal_coordinated_residues.contains(&sp.start())
                        || ctx.metal_coordinated_residues.contains(&sp.end()));
                if either_cys_metal {
                    continue;
                }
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
                // INV-W8-4 / D6-M3: Exempt canonical IgG inter-heavy-chain core hinge motifs
                // (`CPPC` IgG1/IgG2/IgG4-S228P and `CPSC` IgG4) strictly under corroborated Ig/Fc
                // domain context without suppressing catalytic/free dithiol `CXXC` (`CGPC`, `CAVC`)
                // or unrelated secreted non-Ig proteins carrying `CPPC`/`CPSC`.
                if is_exempt_igg_hinge_cx2c(
                    ctx.construct_slice.residues(),
                    sp,
                    ctx.ig_class,
                    ctx.pdom_summary,
                ) {
                    continue;
                }
            }
            if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::HydrophobicPatch6
                && is_hydrophobic_patch_6_suppressed(sp, env)
            {
                continue;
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

/// Emits species-disjoint obligate prosthetic/folding Pfam `.pdom` Empirical Bayes cofactor
/// priors (`INV-D2-PFAM-PDOM-COFACTOR-2`, `INV-EB-PFAM-1`) gated by experimental 3D refutation:
/// - **Non-covalent prosthetic priors** (`ProstheticMetalOrRedox`, excluding `IronSulfur` and
///   covalent polymer-PTM groups `Plp`/`Biotin`/`Phosphopantetheine`, when `!has_matching_holo`):
///   decisively refuted when the chain has full-coverage experimental PDB authority
///   (`has_full_cov_exp_pdb()`) AND replicated absence across `N >= 3` independent `<= 3.00 Å`
///   non-inhibitor PDB entries in the same-accession census with zero observed valence-vetted holo
///   entries for that cofactor group (`P(0/N | p >= 0.85) <= 0.15^3 = 0.0034`,
///   `INV-W14A-PFAM-EXP-REFUTE-3`, eliminating pseudoenzyme false positives such as `TFRC P02786`
///   `PF04389` `Zn2+`). Preserves substrate-dependent millimolar `FoldingEssentialLigand` cations
///   (`Mg2+`/`Ca2+`), single-crystal apo metalloproteins (`N < 3`), sibling-corroborated holo
///   enzymes (`observed_holo_group_mask`), `> 3.00 Å`/NMR/all-inhibitor structures (`0` high-res
///   non-inhibitor PDBs), and `.p3d`-absent apo-mode recall (`None`).
/// - **`IronSulfur` priors** (`!has_matching_holo`): retains `INV-KI09-FES-LIGATION-GATE-1`
///   (refuting ligation-free pseudoenzymes on `has_full_cov_exp_pdb()`, e.g., `TorA 9H4T`, while
///   preserving canonical Fe-S Cys/His ligation motifs for aerobically stripped `NarG`/`FdnG` and
///   tagging ligation-free apo candidates `BareFamilyPriorUnverified`).
fn append_bayesian_pdom_cofactors(
    env: &CatalogMotifCollectEnv<'_>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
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
                if ctx.exp_pdb_authority.has_full_cov_exp_pdb() {
                    continue;
                }
                fe_s_ligation_support = crate::dto::FeSLigationSupport::BareFamilyPriorUnverified;
            }
        } else if !has_matching_holo
            && pfam_cf.cofactor_class == pvault_core::types::CofactorClass::ProstheticMetalOrRedox
            && ctx.exp_pdb_authority.has_full_cov_exp_pdb()
            && pfam_group.is_some_and(|g| {
                ctx.exp_pdb_cofactor_census
                    .refutes_uncorroborated_prosthetic_group(g)
            })
        {
            // INV-W14A-PFAM-EXP-REFUTE-3: replicated absence across >= 3 independent <= 3.00 Å
            // non-inhibitor PDB entries (0 / N observed, binomial P <= 0.15^3 = 0.0034) of a
            // non-covalent prosthetic metal/redox group decisively refutes a bare 1D Pfam-EB
            // prior (e.g., TFRC P02786 PF04389 Zn2+), even when the primary template itself
            // carries an exogenous small-molecule/peptide ligand (`9GH7_A` `A1ILE` + `CA`).
            continue;
        }
        upsert_cofactor_annotation_canonical(
            cofactors,
            CofactorAnnotationDto {
                label: pfam_cf.label.to_owned(),
                cofactor_class: pfam_cf.cofactor_class,
                tier: CofactorEvidenceTier::FamilyOrSequencePrior,
                provenance: CofactorProvenance::Motif1d,
                verified_3d: false,
                in_primary_template: false,
                pdb_occupancy: None,
                donor_count: None,
                cys_donors: None,
                min_dist_a: None,
                chain_ids: Vec::new(),
                binding_span: None,
                pdb_holo_occupancy: None,
                chemistry: pvault_core::types::RawLigandChemistryDesc::UNKNOWN,
                fe_s_ligation_support,
            },
        );
    }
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
    sorted_tm_spans: &'a [ConstructSpan1],
    fe_s_motif_spans: &'a [ConstructSpan1],
    seg_low_complexity_cargo: bool,
}

/// Returns `true` iff a `.pdom` Pfam domain label corresponds to a canonical eukaryotic/prokaryotic
/// protein kinase catalytic domain (`PF00069` `Pkinase`, `PF07714` `PK_Tyr_Ser-Thr`, or `PF01636`
/// `APH`) gating `PS00107` ATP-binding motif emission (`A2`, `INV-W9B-5`).
#[must_use]
pub(crate) fn is_kinase_pfam_domain_label(label: &str) -> bool {
    label
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            base.eq_ignore_ascii_case("PF00069")
                || base.eq_ignore_ascii_case("PF07714")
                || base.eq_ignore_ascii_case("PF01636")
        })
}

#[inline]
fn is_ps00107_kinase_atp_motif(m: &pvault_query::prosite::MatchedCatalogMotifDto) -> bool {
    m.id == "kinase_gly_loop"
        || m.id.eq_ignore_ascii_case("PS00107")
        || m.secondary_id
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("PS00107"))
}

#[inline]
fn is_active_kinase_catalytic_motif(m: &pvault_query::prosite::MatchedCatalogMotifDto) -> bool {
    matches!(
        m.id.as_str(),
        "kinase_hrd" | "kinase_tyr_hrd" | "kinase_dfg"
    ) || m.id.eq_ignore_ascii_case("PS00108")
        || m.id.eq_ignore_ascii_case("PS00109")
        || m.secondary_id
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("PS00108") || s.eq_ignore_ascii_case("PS00109"))
}

/// Wires PROSITE `PS00107` (`kinase_gly_loop`) into `ReversibleCatalyticSubstrate` `"ATP"`
/// (`CofactorProvenance::Motif1d`) strictly when corroborated by BOTH a canonical protein kinase
/// Pfam domain (`PF00069`/`PF07714`/`PF01636`) AND an active catalytic kinase motif
/// (`HRD`/`PS00108`, `Tyr-HRD`/`PS00109`, or `DFG`), excluding catalytically dead pseudokinases
/// and respecting unoccupied high-resolution experimental apo-PDB authority (`A2`, `INV-W9B-5`).
fn append_active_kinase_atp_cofactor_if_eligible(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    env: &CatalogMotifCollectEnv<'_>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
    let ctx = env.ctx;
    if env.seg_low_complexity_cargo || !ctx.has_kinase_domain_pdom {
        return;
    }
    let Some(ps00107_hit) = matched_motifs
        .iter()
        .find(|m| is_ps00107_kinase_atp_motif(m))
    else {
        return;
    };
    if !matched_motifs.iter().any(is_active_kinase_catalytic_motif) {
        return;
    }
    if ctx.exp_pdb_authority.has_high_res_apo_authority()
        && !has_matching_verified_3d_cofactor(
            ctx.verified_3d_cofactors,
            "ATP",
            pvault_core::types::CofactorClass::ReversibleCatalyticSubstrate,
        )
    {
        return;
    }
    upsert_cofactor_annotation_canonical(
        cofactors,
        CofactorAnnotationDto {
            label: "ATP".to_owned(),
            cofactor_class: pvault_core::types::CofactorClass::ReversibleCatalyticSubstrate,
            tier: CofactorEvidenceTier::FamilyOrSequencePrior,
            provenance: CofactorProvenance::Motif1d,
            verified_3d: false,
            in_primary_template: false,
            pdb_occupancy: None,
            donor_count: None,
            cys_donors: None,
            min_dist_a: None,
            chain_ids: Vec::new(),
            binding_span: ps00107_hit.spans.first().copied(),
            pdb_holo_occupancy: None,
            chemistry: pvault_core::types::RawLigandChemistryDesc::UNKNOWN,
            fe_s_ligation_support: crate::dto::FeSLigationSupport::VerifiedOrMotifSupported,
        },
    );
}

/// Scans mature `N-{P}-[ST]-{P}` sequons for non-cytosolic, non-*E. coli* constructs,
/// unconditionally enforcing Nilsson & von Heijne (1993) / Popov et al. (1997) ER OST TM
/// clearance (`< 14 aa` N-flank, `< 12 aa` C-flank, and intramembrane exclusion) across all
/// TM-bearing chains regardless of orientation indeterminacy (`INV-CRIT5-TM-NGLYC-CLEARANCE-1`)
/// while preserving lumenal/extracellular sidedness filtering when orientation is resolved
/// (`INV-W11-TM-NGLYC-TOPOLOGY-7`).
fn collect_filtered_nglyc_sequon_spans(
    ctx: &ContextualMotifContext<'_>,
    sorted_tm_spans: &[ConstructSpan1],
) -> Vec<ConstructSpan1> {
    if ctx.intent == ConstructCompartmentIntent::Cytosolic || ctx.effective_host.is_ecoli() {
        return Vec::new();
    }
    let mut spans = scan_mature_nglyc_sequon_spans(
        ctx.construct_slice.residues(),
        ctx.sp_cleavage_pos,
        ctx.mature_span,
    );
    if !sorted_tm_spans.is_empty() {
        let filter_lumenal_sidedness =
            ctx.raw_membrane_n_term_topology != MembraneNTermTopology::Indeterminate;
        spans.retain(|sp| {
            let overlaps_tm = sorted_tm_spans.iter().any(|tm| tm.overlaps(*sp));
            let within_ost_clearance = pvault_core::biophysics::is_within_tm_clearance_1based(
                sp.start_1based(),
                ctx.topology_spans,
            );
            !overlaps_tm
                && !within_ost_clearance
                && (!filter_lumenal_sidedness
                    || is_position_lumenal_extracellular(
                        sp.start_1based(),
                        sorted_tm_spans,
                        ctx.raw_membrane_n_term_topology,
                    ))
        });
    }
    spans
}

pub(crate) fn partition_chain_motifs(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
) -> PartitionedChainMotifs {
    let mut liability_motifs = Vec::new();
    let mut cofactors = Vec::new();
    let residues = ctx.construct_slice.residues();
    let seg_low_complexity_cargo =
        is_extreme_low_complexity_homopolymer(resolve_seg_cargo_slice(ctx));
    let sorted_tm_spans = sorted_tm_spans_from_topology(ctx.topology_spans);
    let nglyc_sequon_spans = collect_filtered_nglyc_sequon_spans(ctx, &sorted_tm_spans);
    let mut ploop_spans: Vec<ConstructSpan1> = Vec::new();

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
        sorted_tm_spans: &sorted_tm_spans,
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

    // INV-D2-PFAM-PDOM-COFACTOR-2 & INV-W14A-PFAM-EXP-REFUTE-3: apply curated obligate
    // prosthetic/folding Pfam `.pdom` EB priors gated by ion-resolving experimental 3D authority.
    append_bayesian_pdom_cofactors(&env, &mut cofactors);
    append_active_kinase_atp_cofactor_if_eligible(matched_motifs, &env, &mut cofactors);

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
            upsert_cofactor_annotation_canonical(
                &mut cofactors,
                annotation_from_cofactor_hint("NifQ [Mo-3Fe-4S] Cofactor Cluster", provenance),
            );
        }
    }

    append_curated_liability_motifs(&env, &active_metal_spans, &mut liability_motifs);
    append_sea_autoproteolysis_if_eligible(ctx, &ploop_spans, &mut liability_motifs);
    PartitionedChainMotifs {
        liability_motifs,
        cofactors,
        nglyc_sequon_spans,
    }
}

/// Returns `true` iff a `@hydrophobic_patch_6` 1D match span should be suppressed because it is
/// either (a) part of a confirmed transmembrane helix under `Membrane` intent (`ADRB2` TM4) or
/// (b) verified buried in 3D (`>= 50%` of residues mapped to modeled `ProjectedDomain3d::per_res_hse`
/// with zero `ResidueBurialClass::Surface` residues, e.g., `TorA` `9H4T` `386..=391`) (`P1-4`).
fn is_hydrophobic_patch_6_suppressed(sp: ConstructSpan1, env: &CatalogMotifCollectEnv<'_>) -> bool {
    let ctx = env.ctx;
    if ctx.intent == ConstructCompartmentIntent::Membrane
        && env.sorted_tm_spans.iter().any(|tm| tm.overlaps(sp))
    {
        return true;
    }
    if ctx.domains.is_empty() {
        return false;
    }
    let s0 = usize::from(sp.start_1based().saturating_sub(1));
    let e0 = usize::from(sp.end_1based());
    let span_len = e0.saturating_sub(s0);
    if span_len == 0 {
        return false;
    }
    let mut mapped = 0usize;
    for q0 in s0..e0 {
        let mut hse_opt: Option<u8> = None;
        for dom in ctx.domains {
            if let Some(local_q) = dom.residue_map.construct0_to_local(q0)
                && let Some(a_idx) = dom.projection.construct_to_atom_usize(local_q)
                && let Some(spot) = dom.per_res_hse.get(a_idx)
            {
                hse_opt = Some(spot.hse_up);
                break;
            }
        }
        if let Some(hse_up) = hse_opt {
            mapped += 1;
            if pvault_core::epistasis::ResidueBurialClass::from_hse_up(u16::from(hse_up))
                == pvault_core::epistasis::ResidueBurialClass::Surface
            {
                return false;
            }
        }
    }
    mapped.saturating_mul(2) >= span_len
}

fn collect_matched_catalog_motif(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    env: &CatalogMotifCollectEnv<'_>,
    ploop_spans: &mut Vec<ConstructSpan1>,
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
    cofactors: &mut Vec<CofactorAnnotationDto>,
) {
    let ctx = env.ctx;
    if is_nucleotide_ploop_motif(m) {
        ploop_spans.extend(m.spans.iter().copied());
    }
    if matches!(
        m.category,
        pvault_query::prosite::MotifCategory::ConstructLiability
            | pvault_query::prosite::MotifCategory::ProteaseCleavage
    ) {
        // Single `@free_dithiol_cx2c`, `@n_glycosylation`, and `@hydrophobic_patch_6` emitter
        // (`INV-COF-SSOT-REDOX-3`, `P1-4`): defer all three to `append_curated_liability_motifs`.
        if m.id == "free_dithiol_cx2c" || m.id == "n_glycosylation" || m.id == "hydrophobic_patch_6"
        {
            return;
        }
        if !ctx.effective_host.is_eukaryotic()
            && matches!(
                m.id.as_str(),
                "furin_cleavage" | "furin_linker" | "c_term_lys_clipping" | "integrin_rgd"
            )
        {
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
    sorted_tm_spans: &[ConstructSpan1],
) -> bool {
    m.spans.iter().any(|sp| {
        !is_span_refuted_in_3d(
            ctx.refuted_3d_metal_spans,
            m.id.as_str(),
            sp.start_1based(),
            sp.end_1based(),
        ) && is_span_strictly_reducing_cytosolic(
            sp.start_1based(),
            sp.end_1based(),
            sorted_tm_spans,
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
            .any(|sp| ctx.pdom_znf_spans.iter().any(|z| z.overlaps(*sp)))
        || ctx.pdom_cofactors.iter().any(|cf| {
            canonical_cofactor_chemical_group(cf.label, cf.cofactor_class)
                == Some(CanonicalCofactorGroup::Zinc)
        });
    !has_zn_corroboration
}

/// Canonical FAD-dependent pyridine-nucleotide / flavin oxidoreductase Pfam families that
/// corroborate `@rossmann_gxggxg` into a `"FAD"` prosthetic cofactor call (`INV-B3`), including
/// `PF13738` (`Pyr_redox_3`) and `PF00070` (`Pyr_redox`) which span mixed NAD/FAD superfamilies
/// outside the strict `p_hat >= 0.75` Pfam-EB table.
const FAD_OXIDOREDUCTASE_PFAM_FAMILIES: &[(&str, &str)] = &[
    ("PF00070", "Pyr_redox"),
    ("PF00667", "FAD_binding_1"),
    ("PF00890", "FAD_binding_2"),
    ("PF00941", "FAD_binding_5"),
    ("PF00970", "FAD_binding_6"),
    ("PF01266", "DAO"),
    ("PF01494", "FAD_binding_3"),
    ("PF01565", "FAD_binding_4"),
    ("PF02852", "Pyr_redox_dim"),
    ("PF03441", "FAD_binding_7"),
    ("PF07992", "Pyr_redox_2"),
    ("PF13738", "Pyr_redox_3"),
    ("PF16901", "DAO_C"),
];

pub(super) fn is_fad_oxidoreductase_pfam_domain_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return false;
    }
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '-')
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            FAD_OXIDOREDUCTASE_PFAM_FAMILIES
                .iter()
                .any(|&(acc, short)| {
                    base.eq_ignore_ascii_case(acc) || base.eq_ignore_ascii_case(short)
                })
        })
}

/// Returns `true` iff `@rossmann_gxggxg` overlaps an authoritative `.pdom` FAD oxidoreductase
/// Pfam domain AND is not refuted under unified experimental PDB authority
/// (`INV-W14A-PFAM-EXP-REFUTE-3`, `INV-B3`).
fn is_rossmann_corroborated_by_fad_pfam(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    ctx: &ContextualMotifContext<'_>,
) -> bool {
    use super::holo_propagate::{CanonicalCofactorGroup, canonical_cofactor_chemical_group};

    if m.spans.is_empty() || ctx.pdom_fad_oxidoreductase_spans.is_empty() {
        return false;
    }
    let has_overlapping_fad_domain = ctx
        .pdom_fad_oxidoreductase_spans
        .iter()
        .any(|fad_sp| m.spans.iter().any(|sp| fad_sp.overlaps(*sp)));
    if !has_overlapping_fad_domain {
        return false;
    }
    let has_verified_flavin = ctx.verified_3d_cofactors.iter().any(|c| {
        canonical_cofactor_chemical_group(
            c.as_str(),
            pvault_core::types::CofactorClass::ProstheticMetalOrRedox,
        ) == Some(CanonicalCofactorGroup::Flavin)
    });
    if has_verified_flavin {
        return true;
    }
    if ctx.exp_pdb_authority.has_high_res_apo_authority() {
        return false;
    }
    if ctx.exp_pdb_authority.has_full_cov_exp_pdb()
        && ctx
            .exp_pdb_cofactor_census
            .refutes_uncorroborated_prosthetic_group(CanonicalCofactorGroup::Flavin)
    {
        return false;
    }
    true
}

fn is_heme_c_motif_supported_and_unbridged(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    ctx: &ContextualMotifContext<'_>,
) -> bool {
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
        return false;
    }
    if m.spans.is_empty() || ctx.disulfide_bonded_residues.is_empty() {
        return true;
    }
    m.spans.iter().any(|sp| {
        let c1 = sp.start_1based();
        let c2 = c1.saturating_add(3);
        let c1_ss = ConstructPos1::new(c1)
            .is_some_and(|p| ctx.disulfide_bonded_residues.binary_search(&p).is_ok());
        let c2_ss = ConstructPos1::new(c2)
            .is_some_and(|p| ctx.disulfide_bonded_residues.binary_search(&p).is_ok());
        !c1_ss && !c2_ss
    })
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
    // INV-B3: allow `@rossmann_gxggxg` strictly when corroborated by an overlapping FAD-dependent
    // oxidoreductase Pfam domain (e.g. `PF13738` `Pyr_redox_3`) and unrefuted by experimental PDBs.
    if m.id == "rossmann_gxggxg" {
        if !seg_low_complexity_cargo && is_rossmann_corroborated_by_fad_pfam(m, ctx) {
            upsert_cofactor_annotation_canonical(
                cofactors,
                annotation_from_cofactor_hint("FAD", CofactorProvenance::Motif1d),
            );
        }
        return;
    }
    if matches!(
        m.id.as_str(),
        "zinc_hook_cxxc" | "radical_sam_cxxxcyyc" | "plp_schiff_base_lys" | "his_metal_hx3h"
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
    if provenance == CofactorProvenance::Motif1d && seg_low_complexity_cargo {
        return;
    }
    if provenance == CofactorProvenance::Motif1d
        && ctx.has_signal_peptide
        && is_multi_knuckle_structural_metal_motif_id(&m.id)
        && !has_strictly_cytosolic_unrefuted_metal_span(m, ctx, env.sorted_tm_spans)
    {
        return;
    }
    if (m.id == "heme_c_cxxch" || m.secondary_id.as_deref() == Some("PS00190"))
        && !is_heme_c_motif_supported_and_unbridged(m, ctx)
    {
        return;
    }
    // INV-B3 (`P3-22`): emit taxonomy-neutral `"C4 Zinc Finger (Zn2+)"` with canonical
    // `ProstheticMetalOrRedox` metal class for corroborated `gata_zinc_finger` /
    // `nuclear_receptor_c4` hits — never `"Nuclear Hormone Receptor C4 Finger"` with
    // `SmallMoleculeLigandOrInhibitor` on bacterial/prophage C4 zinc fingers (e.g. `YonO` `O31945`).
    let label_hint = if matches!(m.id.as_str(), "gata_zinc_finger" | "nuclear_receptor_c4") {
        "C4 Zinc Finger (Zn2+)"
    } else {
        m.name.as_str()
    };
    let ann = annotation_from_cofactor_hint(label_hint, provenance);
    if provenance == CofactorProvenance::Motif1d
        && ctx.exp_pdb_authority.has_high_res_apo_authority()
        && !is_fe_s_ferredoxin_motif_id(m.id.as_str())
        && !has_matching_verified_3d_cofactor(
            ctx.verified_3d_cofactors,
            &ann.label,
            ann.cofactor_class,
        )
    {
        return;
    }
    upsert_cofactor_annotation_canonical(cofactors, ann);
}

fn append_sea_autoproteolysis_if_eligible(
    ctx: &ContextualMotifContext<'_>,
    ploop_spans: &[ConstructSpan1],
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
            .any(|sp| sp.start_1based() <= end_1based && sp.end_1based() >= start_1based);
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

/// Returns `true` iff `residues` at `[min(i,j)..=max(i,j)]` (`|i - j| == 5`) matches the canonical
/// Class I pyridine nucleotide-disulfide oxidoreductase active-site hexapeptide
/// `C-[VLI]-N-[VLI]-G-C` (PROSITE `PS00076`; Pai & Schulz 1983, *J. Biol. Chem.* 258:1752–1757;
/// Argyrou & Blanchard 2004, *Prog. Nucleic Acid Res. Mol. Biol.* 78:89–142).
#[inline]
#[must_use]
pub(crate) fn matches_class1_oxidoreductase_cxxxxc_hexapeptide(
    residues: &[Residue],
    res_i_1based: u16,
    res_j_1based: u16,
) -> bool {
    if res_i_1based.abs_diff(res_j_1based) != 5 {
        return false;
    }
    let lo1 = res_i_1based.min(res_j_1based);
    let Some(lo0) = usize::from(lo1).checked_sub(1) else {
        return false;
    };
    let Some(win) = residues.get(lo0..=lo0 + 5) else {
        return false;
    };
    win[0] == Residue::C
        && matches!(win[1], Residue::V | Residue::L | Residue::I)
        && win[2] == Residue::N
        && matches!(win[3], Residue::V | Residue::L | Residue::I)
        && win[4] == Residue::G
        && win[5] == Residue::C
}

/// Maximum C-terminal overhang past a `PF07654` (`C1-set`) Pfam domain span that still encompasses
/// canonical Ig CL/CH1 interchain disulfide cysteines (e.g., kappa `GEC214`, lambda `PTECS`, CH1
/// `SCDKTHTC`).
#[cfg(test)]
const IG_CONSTANT_CTERM_INTERCHAIN_TAIL_AA: u16 = 8;

/// Returns `true` iff `pos_1based` falls within a `PF07654` (`C1-set`) Ig-constant domain span or
/// its `<= 8 aa` C-terminal interchain disulfide tail (`RW-1`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn is_in_ig_constant_or_tail(
    ig_constant_spans: &[ConstructSpan1],
    pos_1based: pvault_core::types::ConstructPos1,
) -> bool {
    let p = pos_1based.get();
    ig_constant_spans.iter().any(|sp| {
        p >= sp.start_1based()
            && p <= sp
                .end_1based()
                .saturating_add(IG_CONSTANT_CTERM_INTERCHAIN_TAIL_AA)
    })
}

/// Minimum and maximum inter-domain gap lengths (`4..=60 aa`) scanned for secretory synthetic or
/// cross-gene chimeric linker Furin/PCSK cleavage sites (`INV-7`, `INV-W2B-FURIN-RETIRE-1`).
const SECRETED_FURIN_LINKER_MIN_LEN: usize = 4;
const SECRETED_FURIN_LINKER_MAX_LEN: usize = 60;

/// Cohesive inputs for [`append_secreted_synthetic_linker_furin_motifs`] (`INV-7`).
pub(super) struct SecretedFurinScanCtx<'a> {
    pub(super) expressed_residues: &'a [Residue],
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) effective_host: pvault_core::biophysics::EffectiveExpressionHost,
    pub(super) domains: &'a [crate::dto::ConstructDomainSpanDto],
    pub(super) projected_domains_3d: &'a [crate::structural_model::ProjectedDomain3d],
    /// Expressed-frame Stage-2 alignment columns (already rebased by `rebase_stage2_and_stage3`
    /// with `0..offset0` `None`-padded for any leading N-terminal built-in fusion tag).
    pub(super) stage2_aligned_query_cols: Option<&'a [Option<pvault_core::types::CentroidCol0>]>,
    /// Detected terminal affinity/fusion tags from `cleavage_profile.detected_tags` (gating
    /// engineered C-terminal tag linker Furin detection).
    pub(super) detected_tags: &'a [pvault_core::biophysics::DetectedTerminalTagDto],
    /// Optional target-core span from `cleavage_profile.target_core_span`.
    pub(super) target_core_span: Option<ConstructSpan1>,
    /// Finalized N-terminal signal-peptide cleavage position (1-based end of cleaved SP) when an
    /// active SP was cleaved (`None` when absent or suppressed by `OrganelleTransitConflict`).
    pub(super) sp_cleavage_pos: Option<pvault_core::types::ConstructPos1>,
    /// `true` iff a canonical engineered expression leader (`IgK`, `pelB`, `OmpA`, `gp67`,
    /// melittin, `MFα`) was recognized on the expressed construct.
    pub(super) has_canonical_leader: bool,
}

fn find_first_secreted_furin_offset_in_gap(
    residues: &[Residue],
    gap_s0: usize,
    gap_e0: usize,
) -> Option<usize> {
    let slice = residues.get(gap_s0..gap_e0)?;
    for i in 0..slice.len().saturating_sub(3) {
        if slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
            && residues
                .get(gap_s0 + i + 4)
                .is_some_and(|&p1_prime| p1_prime != Residue::P)
        {
            return Some(i);
        }
    }
    None
}

/// Returns `true` iff `gap_slice` carries an explicit engineered flexible Gly-Ser / synthetic
/// spacer motif (`INV-7` Gate 1):
/// 1. Matches `contains_core_synthetic_linker_motif` (`GGGGS`/`EAAAK`/`GSAGSA`/`PAPAP`/Whitlow), OR
/// 2. Contains a 4-aa engineered Gly-Ser repeat (`GGGS`, `SGGG`, `GSGS`, `SGSG`), OR
/// 3. Outside the 4-aa Furin core (`furin_rel..furin_rel + 4`), carries `>= 2` non-overlapping
///    `{GG, GS, SG}` repeats AND `>= 60%` `{G, S}` composition among non-Furin residues.
fn has_synthetic_engineered_spacer_motif(gap_slice: &[Residue], furin_rel: usize) -> bool {
    const GS4_PATTERNS: [[Residue; 4]; 4] = [
        [Residue::G, Residue::G, Residue::G, Residue::S],
        [Residue::S, Residue::G, Residue::G, Residue::G],
        [Residue::G, Residue::S, Residue::G, Residue::S],
        [Residue::S, Residue::G, Residue::S, Residue::G],
    ];
    if pvault_core::biophysics::contains_core_synthetic_linker_motif(gap_slice) {
        return true;
    }
    if gap_slice
        .windows(4)
        .any(|w| GS4_PATTERNS.iter().any(|pat| w == pat))
    {
        return true;
    }
    let furin_end = furin_rel.saturating_add(4).min(gap_slice.len());
    let mut non_furin_len = 0usize;
    let mut non_furin_gs = 0usize;
    let mut gs_repeats = 0usize;
    for seg in [&gap_slice[..furin_rel], &gap_slice[furin_end..]] {
        non_furin_len += seg.len();
        non_furin_gs += seg
            .iter()
            .filter(|&&r| matches!(r, Residue::G | Residue::S))
            .count();
        let mut idx = 0usize;
        while idx + 1 < seg.len() {
            let pair = (seg[idx], seg[idx + 1]);
            if matches!(
                pair,
                (Residue::G | Residue::S, Residue::G) | (Residue::G, Residue::S)
            ) {
                gs_repeats += 1;
                idx += 2;
            } else {
                idx += 1;
            }
        }
    }
    non_furin_len > 0
        && gs_repeats >= 2
        && non_furin_gs.saturating_mul(5) >= non_furin_len.saturating_mul(3)
}

fn canonical_uniprot_stem_for_projected_domain(
    dom: &crate::structural_model::ProjectedDomain3d,
) -> Option<String> {
    if let Some(seg) = dom
        .template
        .resolved_3d
        .ref_segments
        .iter()
        .max_by_key(|s| {
            (
                s.is_primary_accession(),
                s.ref_end_1based.saturating_sub(s.ref_start_1based),
            )
        })
        && let Some(stem) =
            pvault_core::types::extract_canonical_uniprot_stem(seg.ref_accession_str())
    {
        return Some(stem.to_owned());
    }
    for raw in [
        dom.template.resolved_3d.secondary_accession.as_deref(),
        dom.template.resolved_3d.primary_accession.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(stem) = pvault_core::types::extract_canonical_uniprot_stem(raw) {
            return Some(stem.to_owned());
        }
    }
    None
}

fn span_overlap_len(a: ConstructSpan1, b: ConstructSpan1) -> usize {
    let lo = a.start_1based().max(b.start_1based());
    let hi = a.end_1based().min(b.end_1based());
    if hi >= lo {
        usize::from(hi - lo) + 1
    } else {
        0
    }
}

fn best_projected_domain_for_span(
    projected: &[crate::structural_model::ProjectedDomain3d],
    span: ConstructSpan1,
) -> Option<&crate::structural_model::ProjectedDomain3d> {
    projected
        .iter()
        .filter_map(|dom| {
            let ov: usize = dom
                .topology
                .segments()
                .iter()
                .map(|&seg| span_overlap_len(seg, span))
                .sum();
            (ov > 0).then_some((ov, dom))
        })
        .max_by_key(|&(ov, _)| ov)
        .map(|(_, dom)| dom)
}

fn single_native_cluster_covers_both_spans(
    aligned_cols: Option<&[Option<pvault_core::types::CentroidCol0>]>,
    left_span: ConstructSpan1,
    right_span: ConstructSpan1,
) -> bool {
    let Some(cols) = aligned_cols else {
        return false;
    };
    let span_half_covered = |sp: ConstructSpan1| {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based());
        let len = e0.saturating_sub(s0);
        if len == 0 {
            return false;
        }
        let aligned = (s0..e0)
            .filter(|&exp_q0| cols.get(exp_q0).is_some_and(Option::is_some))
            .count();
        aligned.saturating_mul(2) >= len
    };
    span_half_covered(left_span) && span_half_covered(right_span)
}

fn has_distinct_gene_chimeric_junction(
    ctx: &SecretedFurinScanCtx<'_>,
    left_span: ConstructSpan1,
    right_span: ConstructSpan1,
) -> bool {
    if ctx.projected_domains_3d.len() < 2
        || single_native_cluster_covers_both_spans(
            ctx.stage2_aligned_query_cols,
            left_span,
            right_span,
        )
    {
        return false;
    }
    let (Some(left_dom), Some(right_dom)) = (
        best_projected_domain_for_span(ctx.projected_domains_3d, left_span),
        best_projected_domain_for_span(ctx.projected_domains_3d, right_span),
    ) else {
        return false;
    };
    if core::ptr::eq(left_dom, right_dom) {
        return false;
    }
    let (Some(left_acc), Some(right_acc)) = (
        canonical_uniprot_stem_for_projected_domain(left_dom),
        canonical_uniprot_stem_for_projected_domain(right_dom),
    ) else {
        return false;
    };
    !left_acc.is_empty() && !right_acc.is_empty() && !left_acc.eq_ignore_ascii_case(&right_acc)
}

fn push_dedup_furin_linker_motif(
    out: &mut Vec<StructuredLiabilityMotif>,
    expressed_residues: &[Residue],
    gap_s0: usize,
    furin_rel: usize,
    origin_label: &str,
) {
    let motif_s0 = gap_s0.saturating_add(furin_rel);
    let motif_e0 = motif_s0.saturating_add(4);
    let Some(span) = pvault_core::types::ConstructSpan0::from_half_open_usize(motif_s0, motif_e0)
        .map(pvault_core::types::ConstructSpan0::to_span1)
    else {
        return;
    };
    if out.iter().any(|m| {
        m.protease_kind == ProteaseLiabilityKind::SecretedSyntheticLinkerFurin
            && m.span == Some(span)
    }) {
        return;
    }
    let motif_seq: String = expressed_residues[motif_s0..motif_e0]
        .iter()
        .map(|r| r.to_char())
        .collect();
    out.push(StructuredLiabilityMotif {
        display: format!(
            "@furin_linker ({motif_seq} in {origin_label} [{}..={}])",
            span.start_1based(),
            span.end_1based()
        ),
        span: Some(span),
        protease_kind: ProteaseLiabilityKind::SecretedSyntheticLinkerFurin,
    });
}

fn resolve_cterm_tag_linker_gap(
    ctx: &SecretedFurinScanCtx<'_>,
    merged_domains: &[ConstructSpan1],
    ctag_start1: u16,
) -> Option<(usize, usize, bool)> {
    let seq_len = ctx.expressed_residues.len();
    let gap_e0 = usize::from(ctag_start1.saturating_sub(1)).min(seq_len);
    if gap_e0 < SECRETED_FURIN_LINKER_MIN_LEN {
        return None;
    }
    let core_end1 = ctx
        .target_core_span
        .map(|sp| sp.end_1based())
        .filter(|&e| e < ctag_start1);
    let domain_end1 = merged_domains
        .iter()
        .filter(|sp| sp.end_1based() < ctag_start1)
        .map(ConstructSpan1::end_1based)
        .max()
        .or_else(|| {
            ctx.projected_domains_3d
                .iter()
                .flat_map(|dom| dom.topology.segments().iter().copied())
                .filter(|sp| sp.end_1based() < ctag_start1)
                .map(|sp| sp.end_1based())
                .max()
        });
    if let Some(dom_end) = domain_end1 {
        let left_end1 = core_end1.map_or(dom_end, |c| dom_end.min(c));
        let gap_s0 = usize::from(left_end1).min(gap_e0);
        return Some((gap_s0, gap_e0, false));
    }
    let aligned_end1 = ctx.stage2_aligned_query_cols.and_then(|cols| {
        (0..gap_e0)
            .rev()
            .find(|&q0| cols.get(q0).is_some_and(Option::is_some))
            .and_then(|q0| u16::try_from(q0 + 1).ok())
    });
    if let Some(al_end) = aligned_end1 {
        let left_end1 = core_end1.map_or(al_end, |c| al_end.min(c));
        let gap_s0 = usize::from(left_end1).min(gap_e0);
        return Some((gap_s0, gap_e0, false));
    }
    let gap_s0 = gap_e0.saturating_sub(SECRETED_FURIN_LINKER_MAX_LEN);
    Some((gap_s0, gap_e0, true))
}

fn append_secreted_cterm_tag_linker_furin(
    ctx: &SecretedFurinScanCtx<'_>,
    merged_domains: &[ConstructSpan1],
    out: &mut Vec<StructuredLiabilityMotif>,
) {
    let Some(ctag_start1) = ctx
        .detected_tags
        .iter()
        .filter(|t| t.terminus == pvault_core::biophysics::TagTerminus::CTerm)
        .map(|t| t.span.start_1based())
        .min()
    else {
        return;
    };
    let Some((gap_s0, gap_e0, require_synthetic_spacer)) =
        resolve_cterm_tag_linker_gap(ctx, merged_domains, ctag_start1)
    else {
        return;
    };
    let gap_len = gap_e0.saturating_sub(gap_s0);
    if !(SECRETED_FURIN_LINKER_MIN_LEN..=SECRETED_FURIN_LINKER_MAX_LEN).contains(&gap_len) {
        return;
    }
    let Some(furin_rel) =
        find_first_secreted_furin_offset_in_gap(ctx.expressed_residues, gap_s0, gap_e0)
    else {
        return;
    };
    let gap_slice = &ctx.expressed_residues[gap_s0..gap_e0];
    let synthetic = has_synthetic_engineered_spacer_motif(gap_slice, furin_rel);
    if require_synthetic_spacer && !synthetic {
        return;
    }
    let motif_s0 = gap_s0 + furin_rel;
    let motif_inside_native_alignment = ctx.stage2_aligned_query_cols.is_some_and(|cols| {
        (motif_s0..motif_s0 + 4).all(|q0| cols.get(q0).is_some_and(Option::is_some))
    });
    let motif_strictly_outside_domains = !merged_domains.iter().any(|sp| {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based());
        motif_s0 < e0 && motif_s0 + 4 > s0
    });
    if !motif_strictly_outside_domains || (motif_inside_native_alignment && !synthetic) {
        return;
    }
    push_dedup_furin_linker_motif(
        out,
        ctx.expressed_residues,
        gap_s0,
        furin_rel,
        "C-terminal tag linker",
    );
}

fn resolve_nterm_sp_linker_gap(
    ctx: &SecretedFurinScanCtx<'_>,
    merged_domains: &[ConstructSpan1],
    sp_end1: u16,
) -> Option<(usize, usize, bool)> {
    let seq_len = ctx.expressed_residues.len();
    let gap_s0 = usize::from(sp_end1).min(seq_len);
    if seq_len.saturating_sub(gap_s0) < SECRETED_FURIN_LINKER_MIN_LEN {
        return None;
    }
    // Inclusive folded-core check at `gap_s0`: if any Pfam/DOMAK domain overlaps `gap_s0`
    // (`s0 <= gap_s0 < e0`) or any 3D-mapped residue lies at `q0 == gap_s0`, there is zero
    // N-terminal post-SP linker gap (never jump past domain 1 into an internal loop).
    if merged_domains.iter().any(|sp| {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based());
        s0 <= gap_s0 && gap_s0 < e0
    }) {
        return None;
    }
    let mut folded_start0 = merged_domains
        .iter()
        .map(|sp| usize::from(sp.start_1based().saturating_sub(1)))
        .find(|&s0| s0 >= gap_s0);
    for dom in ctx.projected_domains_3d {
        for seg in dom.residue_map.segments() {
            let seg_end0 = seg.construct_end0();
            if seg_end0 <= gap_s0 {
                continue;
            }
            let rel_start = gap_s0.saturating_sub(seg.construct_start0);
            for rel in rel_start..seg.len {
                let q0 = seg.construct_start0 + rel;
                if folded_start0.is_some_and(|best| q0 >= best) {
                    break;
                }
                if dom
                    .projection
                    .construct_to_atom_usize(seg.local_start0 + rel)
                    .is_some()
                {
                    if q0 == gap_s0 {
                        return None;
                    }
                    folded_start0 = Some(q0);
                    break;
                }
            }
        }
    }
    match folded_start0 {
        Some(fe0) if fe0 > gap_s0 => Some((gap_s0, fe0.min(seq_len), false)),
        Some(_) => None,
        None => Some((
            gap_s0,
            gap_s0
                .saturating_add(SECRETED_FURIN_LINKER_MAX_LEN)
                .min(seq_len),
            true,
        )),
    }
}

fn append_secreted_nterm_sp_linker_furin(
    ctx: &SecretedFurinScanCtx<'_>,
    merged_domains: &[ConstructSpan1],
    out: &mut Vec<StructuredLiabilityMotif>,
) {
    let Some(sp_pos) = ctx.sp_cleavage_pos else {
        return;
    };
    let Some((gap_s0, gap_e0, require_synthetic_spacer)) =
        resolve_nterm_sp_linker_gap(ctx, merged_domains, sp_pos.get())
    else {
        return;
    };
    let gap_len = gap_e0.saturating_sub(gap_s0);
    if !(SECRETED_FURIN_LINKER_MIN_LEN..=SECRETED_FURIN_LINKER_MAX_LEN).contains(&gap_len) {
        return;
    }
    let Some(furin_rel) =
        find_first_secreted_furin_offset_in_gap(ctx.expressed_residues, gap_s0, gap_e0)
    else {
        return;
    };
    let motif_s0 = gap_s0 + furin_rel;
    let motif_strictly_outside_domains = !merged_domains.iter().any(|sp| {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based());
        motif_s0 < e0 && motif_s0 + 4 > s0
    });
    if !motif_strictly_outside_domains {
        return;
    }
    let gap_slice = &ctx.expressed_residues[gap_s0..gap_e0];
    let synthetic = has_synthetic_engineered_spacer_motif(gap_slice, furin_rel);
    let motif_inside_native_alignment = ctx.stage2_aligned_query_cols.is_some_and(|cols| {
        (motif_s0..motif_s0 + 4).all(|q0| cols.get(q0).is_some_and(Option::is_some))
    });
    let sp_region_aligned = ctx
        .stage2_aligned_query_cols
        .is_some_and(|cols| (0..gap_s0).any(|q0| cols.get(q0).is_some_and(Option::is_some)));
    let engineered_provenance = synthetic
        || (!require_synthetic_spacer
            && !motif_inside_native_alignment
            && (ctx.has_canonical_leader || sp_region_aligned));
    if !engineered_provenance {
        return;
    }
    push_dedup_furin_linker_motif(
        out,
        ctx.expressed_residues,
        gap_s0,
        furin_rel,
        "N-terminal post-SP linker",
    );
}

/// Scans bounded `4..=60 aa` inter-domain gaps, post-SP N-terminal linkers, AND engineered
/// C-terminal tag linkers under `ConstructCompartmentIntent::Secreted` for Duckert et al. (2004)
/// Furin/PCSK cleavage sites (`R-x-[RK]-R-{P}`), deduplicating by `ConstructSpan1` across folded
/// C-terminal fusion tags (`INV-7`, `INV-W2B-FURIN-RETIRE-1`).
pub(super) fn append_secreted_synthetic_linker_furin_motifs(
    ctx: &SecretedFurinScanCtx<'_>,
    out: &mut Vec<StructuredLiabilityMotif>,
) {
    if ctx.intent != ConstructCompartmentIntent::Secreted
        || !ctx.effective_host.is_eukaryotic()
        || ctx.expressed_residues.len() < SECRETED_FURIN_LINKER_MIN_LEN
    {
        return;
    }
    let mut spans: Vec<ConstructSpan1> = ctx.domains.iter().map(|d| d.span).collect();
    spans.sort_unstable_by_key(|sp| (sp.start_1based(), sp.end_1based()));
    let mut merged: Vec<ConstructSpan1> = Vec::with_capacity(spans.len());
    for sp in spans {
        if let Some(prev) = merged.last_mut()
            && sp.start_1based() <= prev.end_1based()
        {
            let hi = prev.end_1based().max(sp.end_1based());
            if let Some(u) = ConstructSpan1::from_raw_1based(prev.start_1based(), hi) {
                *prev = u;
            }
        } else {
            merged.push(sp);
        }
    }
    let seq_len = ctx.expressed_residues.len();
    for pair in merged.windows(2) {
        let left_span = pair[0];
        let right_span = pair[1];
        let gap_s0 = usize::from(left_span.end_1based()).min(seq_len);
        let gap_e0 = usize::from(right_span.start_1based().saturating_sub(1))
            .min(seq_len)
            .max(gap_s0);
        let gap_len = gap_e0.saturating_sub(gap_s0);
        if !(SECRETED_FURIN_LINKER_MIN_LEN..=SECRETED_FURIN_LINKER_MAX_LEN).contains(&gap_len) {
            continue;
        }
        if pvault_core::biophysics::detect_secreted_furin_liability(
            ctx.expressed_residues,
            gap_s0,
            gap_e0,
            ctx.intent,
        )
        .is_none()
        {
            continue;
        }
        let Some(furin_rel) =
            find_first_secreted_furin_offset_in_gap(ctx.expressed_residues, gap_s0, gap_e0)
        else {
            continue;
        };
        let gap_slice = &ctx.expressed_residues[gap_s0..gap_e0];
        let synthetic = has_synthetic_engineered_spacer_motif(gap_slice, furin_rel);
        let chimeric =
            !synthetic && has_distinct_gene_chimeric_junction(ctx, left_span, right_span);
        if !synthetic && !chimeric {
            continue;
        }
        let origin_label = if synthetic {
            "synthetic inter-domain linker"
        } else {
            "chimeric inter-domain junction"
        };
        push_dedup_furin_linker_motif(out, ctx.expressed_residues, gap_s0, furin_rel, origin_label);
    }
    append_secreted_nterm_sp_linker_furin(ctx, &merged, out);
    append_secreted_cterm_tag_linker_furin(ctx, &merged, out);
}

#[cfg(test)]
#[path = "motifs_tests.rs"]
mod tests;
