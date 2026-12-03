use super::super::chain_eval::{
    AuditSuiteRequest, ComplexOptOutCollapseMask, OneDDiagnosticsContext, SliceKind,
    SpCleavedCysAdjustment, VaultDepthClass,
};
use super::super::diagnostics::{AuditedSlice, emit_slice_diagnostics};
use super::super::rescue::build_single_sequence_clade_and_hoisted;
use super::super::*;
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructDiagnosticSeverity};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, ClusterId, ConstructPos1, Residue, TopologyMode,
};
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldFilterMode, ColabFoldSearchMode, ColabFoldTemplateMode,
    MultimerPairCoverage, ParalogPairingStrategy,
};
use pvault_query::reader::{MsaSubsamplingMode, VaultReader};
use pvault_query::service::colabfold::ColabFoldSynthesisOptions;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

pub(crate) fn test_stub_chain(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto::new_stub(
        chain_id,
        None,
        header.to_owned(),
        seq_len,
        ConstructPreFlightStatus::Unverified,
    )
}

pub(super) fn synthesize_colabfold_with_viability<S: pvault_storage::backend::VaultStorage>(
    svc: &pvault_query::service::VaultService<S>,
    fasta_q: &str,
    mode: ColabFoldSearchMode,
    max_seqs: core::num::NonZeroU32,
    pairing_strategy: ParalogPairingStrategy,
) -> anyhow::Result<AuditedColabFoldBundle> {
    let env_mode = if svc.env_vaults().is_empty() || mode == ColabFoldSearchMode::PairedOnly {
        ColabFoldEnvMode::PrimaryOnly
    } else {
        ColabFoldEnvMode::IncludeEnvDb
    };
    svc.synthesize_colabfold_with_viability_options(
        fasta_q,
        ColabFoldSynthesisOptions {
            mode,
            env_mode,
            template_mode: ColabFoldTemplateMode::M8AndCif,
            max_seqs,
            pairing_strategy,
            pair_coverage: MultimerPairCoverage::default(),
            filter_mode: ColabFoldFilterMode::default(),
            subsampling: MsaSubsamplingMode::default(),
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
        },
    )
}

pub(super) fn cpos(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("valid 1-based construct pos")
}

pub(super) fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid 1-based construct span")
}

pub(super) fn make_minimal_chain_dto(residues: &[Residue]) -> ChainViabilityDto {
    let poly = pvault_core::types::PolypeptideSlice::full_length(residues);
    let bio = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly);
    let cleavage_profile = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(
        poly,
        ConstructCompartmentIntent::Cytosolic,
    );
    let buffer_audit = pvault_core::biophysics::evaluate_isoelectric_buffer_audit(residues);
    let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(poly);
    let len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX).max(1);
    ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "TEST_CHAIN".to_owned(),
        seq_len: residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(0.0),
        homolog_count: 0,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: soluble_core_crop.max_idr_span_len(),
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(cleavage_profile.expressed_charge_ph74),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Unverified,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        cleavage_profile: Some(cleavage_profile),
        exact_mass: None,
        buffer_audit: Some(buffer_audit),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(pvault_core::biophysics::evaluate_terminal_boundary_caps(
            poly, 1, len_u16,
        )),
        soluble_core_crop: Some(soluble_core_crop),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

pub(super) fn build_test_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<TestDiagnosticItem> {
    build_test_chain_diagnostics_with_motifs(
        chain,
        intent,
        include_rescue,
        &[],
        nglyc_spans,
        quaternary_interface_mask,
    )
}

pub(super) fn derive_test_biology_class(
    chain: &ChainViabilityDto,
) -> crate::chain_eval::ChainBiologyClass {
    let compartment_flags = crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(
        &chain.compartment_hints,
    );
    crate::chain_eval::ChainBiologyClass {
        topology: crate::chain_eval::ChainTopologyClass::classify(
            &crate::chain_eval::biology::ChainTopologyClassifyInput {
                tm_helices: chain.tm_helices,
                coiled_coils: chain.coiled_coils,
                residues: &[],
                has_omp_beta_barrel_pdom: false,
                has_omp_beta_barrel_3d: false,
                compartment_flags,
            },
        ),
        signal_peptide: crate::chain_eval::ResolvedSignalPeptide::from_cleavage_pos(
            chain
                .has_signal_peptide
                .then_some(chain.signal_peptide_cleavage_pos)
                .flatten(),
        ),
        ig_class: if chain
            .domains
            .iter()
            .any(|d| crate::linkers_orthologs::is_ig_pfam_family_name(&d.label))
        {
            crate::chain_eval::IgBiologyClass::OtherIgDomain
        } else {
            crate::chain_eval::IgBiologyClass::None
        },
        compartment_flags,
        complexity: crate::chain_eval::SequenceComplexityClass::Normal,
        authoritative_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
        taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
    }
}

pub(super) fn build_test_chain_diagnostics_with_motifs(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<TestDiagnosticItem> {
    build_test_chain_diagnostics_with_motifs_and_host(
        chain,
        intent,
        pvault_core::biophysics::ExpressionHost::Auto,
        include_rescue,
        liability_motifs,
        nglyc_spans,
        quaternary_interface_mask,
    )
}

fn derive_test_clade_and_fitness(
    chain: &ChainViabilityDto,
) -> (
    crate::chain_eval::CladeEvalOutcome,
    crate::chain_eval::FitnessEvalOutcome,
) {
    let neff = chain.neff.unwrap_or(0.0);
    if chain.homolog_count >= 2 && neff > 1.5 {
        (
            crate::chain_eval::CladeEvalOutcome::Audited {
                cluster_homologs: chain.homolog_count,
                aligned_homologs: chain.homolog_count,
                neff,
                aligned_pct_id: 95.0,
                aligned_cols: u16::try_from(chain.seq_len).unwrap_or(u16::MAX),
                aligned_span: None,
                unaudited_segments: Vec::new(),
                violations: chain.violations.clone(),
            },
            chain.construct_fitness.clone().map_or(
                crate::chain_eval::FitnessEvalOutcome::NotApplicable,
                crate::chain_eval::FitnessEvalOutcome::scored_from_summary,
            ),
        )
    } else if chain.homolog_count > 0 {
        (
            crate::chain_eval::CladeEvalOutcome::ShallowClade {
                cluster_homologs: chain.homolog_count,
                aligned_homologs: chain.homolog_count,
                neff,
                aligned_pct_id: 95.0,
                reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
            },
            crate::chain_eval::FitnessEvalOutcome::AbstainedShallowClade {
                neff,
                aligned_pct_id: 95.0,
                reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
            },
        )
    } else {
        (
            crate::chain_eval::CladeEvalOutcome::NoCluster,
            crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        )
    }
}

struct TestHostGravyEvalSpec<'a> {
    chain: &'a ChainViabilityDto,
    policy: crate::AuditPolicyContext,
    biology: crate::chain_eval::ChainBiologyClass,
    structural_regime: crate::chain_eval::Structural3dRegime,
    slice_kind: SliceKind,
    one_d_ctx: OneDDiagnosticsContext,
    nglyc_sites: &'a [crate::chain_eval::ClassifiedNglycSite],
}

fn evaluate_test_host_and_gravy_outcomes(
    spec: &TestHostGravyEvalSpec<'_>,
) -> (
    crate::chain_eval::EvaluatedHostCompatibility,
    crate::chain_eval::PositiveGravyOutcome,
) {
    let signal_peptide_order = crate::terminal_arch::TerminalArchitecture::from_chain(
        spec.chain,
        spec.policy,
        spec.biology.topology,
        spec.biology.signal_peptide,
        spec.slice_kind,
    )
    .signal_peptide;
    let host_compatibility = crate::chain_eval::EvaluatedHostCompatibility::evaluate_for_slice(
        crate::chain_eval::HostCompatibilitySliceInput {
            policy: spec.policy,
            signal_peptide_order,
            chain_canonical_leader: spec
                .chain
                .cleavage_profile
                .as_ref()
                .and_then(|cp| cp.canonical_leader),
            preserved_leading_sp: None,
            authoritative_kingdom: spec.biology.authoritative_kingdom,
            nglyc_sites: spec.nglyc_sites,
        },
    );
    let positive_gravy_outcome = crate::chain_eval::PositiveGravyOutcome::evaluate(
        &crate::chain_eval::PositiveGravyEvalInput {
            chain: spec.chain,
            policy: spec.policy,
            biology: spec.biology,
            structural_regime: spec.structural_regime,
            one_d_ctx: spec.one_d_ctx,
        },
    );
    (host_compatibility, positive_gravy_outcome)
}

fn default_test_rescue_outcomes(
    chain: &ChainViabilityDto,
    include_rescue: bool,
) -> (
    crate::chain_eval::RescueTrackOutcome<
        pvault_3d::ProssRescueMutationDto,
        crate::surface_and_rescue::ProssRescueAbstention,
    >,
    crate::chain_eval::RescueTrackOutcome<
        pvault_3d::SerpPatchDto,
        crate::surface_and_rescue::SerpRescueAbstention,
    >,
) {
    if !include_rescue {
        (
            crate::chain_eval::RescueTrackOutcome::NotRequested,
            crate::chain_eval::RescueTrackOutcome::NotRequested,
        )
    } else if chain.surface_audit.is_none() {
        (
            crate::chain_eval::RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
            ),
            crate::chain_eval::RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
            ),
        )
    } else if let Some(ref rescue) = chain.construct_rescue {
        (
            crate::chain_eval::RescueTrackOutcome::from_proposals(
                rescue.pross_rescue_mutations.clone(),
            ),
            crate::chain_eval::RescueTrackOutcome::from_proposals(rescue.serp_patches.clone()),
        )
    } else {
        (
            crate::chain_eval::RescueTrackOutcome::NoneNeeded,
            crate::chain_eval::RescueTrackOutcome::NoneNeeded,
        )
    }
}

pub(super) fn build_test_chain_diagnostics_with_motifs_and_host(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    host: pvault_core::biophysics::ExpressionHost,
    include_rescue: bool,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<TestDiagnosticItem> {
    let (clade_outcome, fitness_outcome) = derive_test_clade_and_fitness(chain);
    let (pross_outcome, serp_outcome) = default_test_rescue_outcomes(chain, include_rescue);
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        intent,
        &chain.cofactors,
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    let crop_decision =
        crate::crop_3d::resolve_intent_crop_decision(chain.crop(), intent, None, None);
    let nglyc_sites: Vec<crate::chain_eval::ClassifiedNglycSite> = nglyc_spans
        .iter()
        .map(|&span| crate::chain_eval::ClassifiedNglycSite::high_occupancy_lumenal(span))
        .collect();
    let policy = crate::AuditPolicyContext::new(intent, host, include_rescue, false);
    let biology = derive_test_biology_class(chain);
    let structural_regime = crate::chain_eval::Structural3dRegime::resolve(
        chain.surface_audit.is_some(),
        chain
            .surface_audit
            .as_ref()
            .map_or(0, |s| s.folded_surface_residues_count),
        crate::chain_eval::DomainCompleteness::NotApplicable,
        None,
    );
    let one_d_ctx = OneDDiagnosticsContext::default();
    let (host_compatibility, positive_gravy_outcome) =
        evaluate_test_host_and_gravy_outcomes(&TestHostGravyEvalSpec {
            chain,
            policy,
            biology,
            structural_regime,
            slice_kind: SliceKind::FullConstruct,
            one_d_ctx,
            nglyc_sites: &nglyc_sites,
        });
    flatten_check_emissions(
        &emit_slice_diagnostics(&AuditedSlice {
            chain,
            slice_kind: SliceKind::FullConstruct,
            vault_depth: VaultDepthClass::CuratedReference,
            chain_kind: crate::chain_eval::EvaluatedChainKind::FullProtein,
            policy,
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            opt_out_collapse_mask: ComplexOptOutCollapseMask::NONE,
            sp_cys_adjustment: &SpCleavedCysAdjustment::None,
            suite: AuditSuiteRequest::default(),
            has_explicit_parent: false,
            structural_regime,
            biology,
            host_compatibility,
            positive_gravy_outcome,
            one_d_ctx,
            post_sp_cys_count: chain.cys_count,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            liability_motifs,
            nglyc_sites: &nglyc_sites,
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::new(
                quaternary_interface_mask,
            ),
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_audit: &crate::chain_eval::OrganelleTargetingAudit::default(),
            clade_outcome: &clade_outcome,
            fitness_outcome: &fitness_outcome,
            pross_outcome: &pross_outcome,
            serp_outcome: &serp_outcome,
            surface_cys_eval: &surface_cys_eval,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linker_eval,
            crop_decision: &crop_decision,
            mpnn_3d_skip: crate::diagnostics::Mpnn3dAuditSkipState::ActiveOrNotApplicable,
        })
        .into_emissions(),
        std::slice::from_ref(chain),
    )
}

/// Test-only helper constructing a [`ChainEvaluatedSummary`] from a synthetic [`ChainViabilityDto`]
/// for Stage-4 multimer pairing & cofactor unit tests (`INV-W4-3`).
pub(super) fn summary_from_test_chain(chain: &ChainViabilityDto) -> crate::ChainEvaluatedSummary {
    let biology = derive_test_biology_class(chain);
    let cleavage_mechanism = chain
        .cleavage_profile
        .as_ref()
        .map_or(pvault_core::biophysics::CleavageMechanism::None, |cp| {
            cp.n_cleavage_mechanism
        });
    let (primary_template_source, primary_template_accession) =
        chain.surface_audit.as_ref().map_or_else(
            || (None, chain.primary_template.clone()),
            |s| (s.template_source, s.template_accession.clone()),
        );
    crate::ChainEvaluatedSummary {
        chain_id: chain.chain_id,
        identical_to_chain_id: chain.identical_to_chain_id,
        seq_len: chain.seq_len,
        has_homologous_cluster: chain.cluster_id.is_some(),
        biology,
        cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        buffer_audit: chain.buffer_audit,
        cropped_buffer_audit: chain.cropped_buffer_audit,
        has_truncated_globular_domain: false,
        organelle_skip: crate::chain_eval::organelle::OrganelleSkipFlags::NONE,
        compartment_hints: chain.compartment_hints.clone(),
        oxidizing_3d_disulfides: crate::multimer::count_oxidizing_3d_disulfides(
            chain.surface_audit.as_ref(),
        ),
        cofactors: chain.cofactors.clone(),
    }
}

pub(crate) fn build_synthetic_precomputed_3d(
    chain_residues: &[Residue],
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    span: Option<CanonicalSpan0>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let mut frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(chain_residues, &atoms0, None)
            .expect("valid cartesian frame");
    frame0.quality_q = vec![88u8; chain_residues.len()];
    let states_3di = Some(pvault_3d::state3di::extract_3di_sequence(&atoms0));
    pvault_query::service::discovery::PrecomputedCluster3d::new(
        chain_residues.to_vec(),
        pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("valid P3dChainId"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: chain_residues.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di,
            span,
            full_chain_len: u16::try_from(chain_residues.len()).ok(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(88),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-Q14118-F1".to_owned()),
            secondary_accession: Some("Q14118".to_owned()),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0,
    )
}

pub(super) fn dag1_human_residues() -> Vec<Residue> {
    const DAG1_HUMAN: &str = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
        "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
        "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
        "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
        "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
        "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
        "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
        "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
        "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
        "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
        "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
        "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
        "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
        "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
        "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
    );
    DAG1_HUMAN.bytes().filter_map(Residue::from_ascii).collect()
}

pub(super) fn make_unconserved_cys_clade(
    seq: &[Residue],
) -> (
    pvault_query::reader::CladeConservationProfile,
    Vec<Option<CentroidCol0>>,
) {
    let columns: Vec<pvault_query::reader::ColumnConservationStats> = seq
        .iter()
        .enumerate()
        .map(|(idx, &r)| {
            let mut counts = [1u32; Residue::COUNT];
            counts[Residue::C.as_usize()] = 1;
            let total: u32 = counts.iter().sum();
            pvault_query::reader::ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(idx).expect("col"),
                &counts,
                total,
                r,
            )
        })
        .collect();
    let clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: ClusterId::ZERO,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 18.0,
        neff_per_sqrt_len: 3.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.to_vec(),
        columns,
    };
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    (clade, aligned_cols)
}

pub(super) struct PartialDomainRescueFixture {
    pub(super) dag1: Vec<Residue>,
    pub(super) partial_seq: Vec<Residue>,
    pub(super) partial_p3d: pvault_query::service::discovery::PrecomputedCluster3d,
    pub(super) full_clade: pvault_query::reader::CladeConservationProfile,
    pub(super) full_hoisted: pvault_core::epistasis::HoistedClusterEpistasisTable,
}

pub(super) fn build_partial_domain_rescue_fixture() -> PartialDomainRescueFixture {
    let dag1 = dag1_human_residues();
    // 500 / 895 = 55.9% coverage: strictly partial (< 90% pI_3D threshold, non-zero offset 29)
    // while exceeding the 50% surface 3D coverage floor (`INV-AUDIT-3D-SURFACE-COVERAGE-FLOOR-1`).
    let partial_seq = dag1[29..529].to_vec();
    let pi = std::f32::consts::PI;
    let helix_angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); partial_seq.len()];
    let partial_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&partial_seq, &helix_angles);
    let mut partial_p3d = build_synthetic_precomputed_3d(
        &partial_seq,
        partial_atoms,
        CanonicalSpan0::from_raw(0, 500),
    );
    partial_p3d.rep_residues.clone_from(&dag1);
    let (_, mut full_hoisted) = build_single_sequence_clade_and_hoisted(&dag1);
    full_hoisted.sampled_rows = 24;
    let cid = ClusterId::new(1).expect("valid cid");
    let full_clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 30,
        total_cluster_seqs: 30,
        neff: 25.0,
        neff_per_sqrt_len: 1.5,
        foldability_tier: pvault_query::reader::FoldabilityTier::InsufficientShallow,
        centroid_residues: dag1.clone(),
        columns: dag1
            .iter()
            .enumerate()
            .map(|(idx, &r)| {
                let mut counts = [0u32; Residue::COUNT];
                counts[r.as_usize()] = 12;
                counts[Residue::E.as_usize()] += 18;
                pvault_query::reader::ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    30,
                    r,
                )
            })
            .collect(),
    };
    PartialDomainRescueFixture {
        dag1,
        partial_seq,
        partial_p3d,
        full_clade,
        full_hoisted,
    }
}

pub(super) fn build_polymorphic_audit_test_service() -> (
    tempfile::TempDir,
    VaultService<LocalMmapStorage>,
    Vec<String>,
) {
    use std::fmt::Write as _;

    let base = b"ACDEFGHIKLMNPQRSTVWYACDE";
    let alt_aas = *b"VLISTNQKREDF";
    let mut seqs = Vec::with_capacity(16);
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PolyAuditFam\n#=GF AC PF09999.1\n");
    for row in 0..16usize {
        let mut s = base.to_vec();
        // Make columns 0..12 polymorphic across members while keeping >= 50% identity for Syncmer/SW homolog hits
        for col in 0..12usize {
            if (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let seq_str = String::from_utf8(s).expect("ascii aa");
        let _ = writeln!(sto, "POLY_{row:02}/1-24 {seq_str}");
        seqs.push(seq_str);
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest polymorphic stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("poly_audit.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    (tmp, VaultService::new(reader), seqs)
}

pub(super) fn place_atom_with_cb(cb: [f32; 3]) -> pvault_3d::nerf::BackboneResidueAtoms {
    pvault_3d::nerf::BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.0, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.0, cb[2]],
        o: [cb[0] + 1.6, cb[1] - 0.2, cb[2]],
        cb,
    }
}

/// Returns a cached 3-residue antiparallel alpha-hairpin turn torsion triple `(phi, psi, omega)`
/// producing compact globular packing (`|i - j| >= 12` Cα contacts `<= 8 Å`, Flory `R_g/N^(1/3) < 2.8 Å`)
/// with valid continuous peptide bonds and lossless `AnchoredTorsionFrame` `NeRF` roundtrip.
pub(super) fn compact_alpha_hairpin_turn() -> [(f32, f32, f32); 3] {
    use pvault_3d::nerf::{dist_sq, synthesize_ideal_backbone};
    use std::sync::OnceLock;

    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let pi = std::f32::consts::PI;
        let probe_res = vec![Residue::A; 53];
        let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
        let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
        let mut best_turn = [base; 3];
        let mut best_contacts = 0usize;
        for &phi1 in &grid {
            for &psi1 in &grid {
                for &phi2 in &grid {
                    for &psi2 in &grid {
                        let mut angles = vec![base; probe_res.len()];
                        angles[25] = (phi1.to_radians(), psi1.to_radians(), pi);
                        angles[26] = (phi2.to_radians(), psi2.to_radians(), pi);
                        angles[27] = (phi1.to_radians(), (-psi2).to_radians(), pi);
                        let cand = synthesize_ideal_backbone(&probe_res, &angles);
                        let mut min_d2 = f32::INFINITY;
                        let mut contacts = 0usize;
                        for i in 2..24 {
                            for j in 29..51 {
                                let d2 = dist_sq(cand[i].ca, cand[j].ca);
                                min_d2 = min_d2.min(d2);
                                if d2 <= 64.0 {
                                    contacts += 1;
                                }
                            }
                        }
                        if min_d2 >= 14.0 && contacts > best_contacts {
                            best_contacts = contacts;
                            best_turn = [angles[25], angles[26], angles[27]];
                            if best_contacts >= 28 {
                                return best_turn;
                            }
                        }
                    }
                }
            }
        }
        best_turn
    })
}

/// Builds a physically continuous, compact multi-helix globular torsion schedule for `len` residues
/// (alternating ~20-aa alpha-helices folded by 3-residue antiparallel hairpin turns).
pub(super) fn compact_globular_torsion_angles(len: usize) -> Vec<(f32, f32, f32)> {
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let mut angles = vec![helix; len];
    if len < 30 {
        return angles;
    }
    let turn = compact_alpha_hairpin_turn();
    // Place an antiparallel 3-residue hairpin turn every ~22 residues (or midpoint for 30..48 aa)
    let stride = if len < 50 { len / 2 } else { 22 };
    let mut pos = stride;
    while pos + 8 < len {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
    angles
}

/// Synthesizes a compact globular multi-helix backbone inside `[core_start0..core_end0_excl)` with
/// extended random-coil tails outside the core so terminal IDRs remain physically solvent-exposed
/// without artificial long-range contacts back into the folded domain.
pub(super) fn synthesize_compact_core_with_extended_tails(
    residues: &[Residue],
    core_start0: usize,
    core_end0_excl: usize,
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
    let n = residues.len();
    let s0 = core_start0.min(n);
    let e0 = core_end0_excl.min(n).max(s0);
    let mut angles = vec![ext; n];
    let core_angles = compact_globular_torsion_angles(e0 - s0);
    angles[s0..e0].copy_from_slice(&core_angles);
    pvault_3d::nerf::synthesize_ideal_backbone(residues, &angles)
}

/// Synthesizes a compact globular multi-helix backbone with genuine `|i - j| >= 12` `< 8 Å`
/// tertiary contacts so `GlobularFoldAuthority` classifies synthetic folded domains cleanly.
pub(super) fn synthesize_compact_globular_backbone(
    residues: &[Residue],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let angles = compact_globular_torsion_angles(residues.len());
    pvault_3d::nerf::synthesize_ideal_backbone(residues, &angles)
}

pub(super) fn build_wave6_p3d_vault_chain(
    accession: &str,
    seq_str: &str,
    core_range_1based: std::ops::RangeInclusive<usize>,
    span_0based: (u16, u16),
) -> (Vec<Residue>, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let full_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let s0 = usize::from(span_0based.0);
    let e0 = s0 + usize::from(span_0based.1);
    let modeled_res = full_res[s0..e0].to_vec();
    let core_s0 = core_range_1based
        .start()
        .saturating_sub(1)
        .saturating_sub(s0);
    let core_e0 = core_range_1based.end().saturating_sub(s0);
    let atoms0 = synthesize_compact_core_with_extended_tails(&modeled_res, core_s0, core_e0);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&modeled_res, &atoms0, None).expect("frame0");
    frame0.quality_q = (0..modeled_res.len())
        .map(|atom_idx| {
            let construct_pos_1b = s0 + atom_idx + 1;
            if core_range_1based.contains(&construct_pos_1b) {
                88u8
            } else {
                32u8
            }
        })
        .collect();
    let states_3di = extract_3di_sequence(&atoms0);
    let input = pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(3702),
        residues: modeled_res,
        span: CanonicalSpan0::from_raw(span_0based.0, span_0based.1).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 32,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    (full_res, input)
}

pub(super) fn scan_and_partition_chain_motifs(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    tm_helices: u8,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
    pre_resolved_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
) -> super::super::chain_eval::PartitionedChainMotifs {
    let full_slice = pvault_core::types::PolypeptideSlice::full_length(residues);
    let spine_core = super::super::surface_and_rescue::PrecomputedChainSpineCore::build(
        full_slice,
        pre_resolved_3d,
    );
    let matched_motifs = super::super::chain_eval::scan_sequence_motifs_with_projected_3di(
        full_slice,
        pre_resolved_3d,
        spine_core.projection.as_ref(),
    );
    let atoms0_slice = pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice());
    let cp = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(full_slice, intent);
    let sp_cleavage_pos = spine_core.soluble_core_crop.signal_peptide_cleavage_pos;
    let ctx = super::super::chain_eval::ContextualMotifContext {
        construct_slice: full_slice,
        intent,
        has_signal_peptide,
        sp_cleavage_pos,
        tm_helices,
        target_core_bounds: cp.target_core_span,
        mature_span: cp.mature_span,
        topology_spans,
        atoms0: atoms0_slice,
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: spine_core.projection.as_ref(),
        refuted_3d_metal_spans: &spine_core.refuted_3d_metal_spans,
        ..super::super::chain_eval::ContextualMotifContext::default()
    };
    let mut out = super::super::chain_eval::partition_chain_motifs(&matched_motifs, &ctx);
    if let Some(p3d) = pre_resolved_3d {
        for &cf in &p3d.resolved_3d.bound_cofactors {
            if let Some(ann) =
                super::super::chain_eval::holo_propagate::annotation_from_verified_3d_code(cf)
                && !out.cofactors.iter().any(|c| c.label == ann.label)
            {
                out.cofactors.push(ann);
            }
        }
    }
    out
}

pub(super) fn evaluate_mature_buffer_and_boundary_caps(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    non_titratable_cys_masked: u16,
) -> (
    pvault_core::biophysics::CleavageMatureProfileDto,
    pvault_core::biophysics::IsoelectricBufferAuditDto,
    pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    pvault_core::biophysics::SolubleCoreCropDto,
) {
    let full_slice = pvault_core::types::PolypeptideSlice::full_length(residues);
    let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(full_slice);
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        super::super::chain_eval::evaluate_mature_buffer_and_boundary_caps_with_fusion(
            full_slice,
            intent,
            pvault_core::biophysics::CleavageEvalOptions {
                sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
                non_titratable_cys_masked,
                ..pvault_core::biophysics::CleavageEvalOptions::default()
            },
            None,
            None,
        );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        soluble_core_crop,
    )
}

// =============================================================================
// Unified Test Fixtures, Builders & Canonical Protein Sequences (PR 5A)
// =============================================================================

pub(super) const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);
pub(super) const CANONICAL_T4L: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILR",
    "NAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDA",
    "YKNL"
);
pub(super) const CANONICAL_MBP: &str = concat!(
    "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
    "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
    "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
    "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
    "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
);
pub(super) const CANONICAL_GST: &str = concat!(
    "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHN",
    "MLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALD",
    "VVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"
);
pub(super) const CANONICAL_SUMO: &str = concat!(
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPED",
    "LDMEDNDIIEAHREQIGG"
);
pub(super) const SYUA_HUMAN_WT: &str = concat!(
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQK",
    "TVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
);
pub(super) const P04002_ANTIFREEZE: &str =
    "MALSLFTVGQLIFLFWTMRITEASPDPAAKAAPAAAAAPAAAAPAAAAPAAAATAAAATAAAATAAAATAAAATAAAKAA";
pub(super) const CANONICAL_CAH2_260: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVV",
    "DVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELM",
    "VDNWRPAQPLKNRQIKASFK"
);
pub(super) const INS_HUMAN_110: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPL",
    "ALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);
pub(super) const KRAS_188: &str = concat!(
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC",
    "VFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLV",
    "REIRKHKEKMSKDGKKKKKKSKTKCVIM"
);
pub(super) const TRASTUZUMAB_VH: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
    "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
);
pub(super) const TRASTUZUMAB_VL: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQP",
    "EDFATYYCQQHYTTPPTFGQGTKVEIK"
);
pub(super) const CAMELID_VHH: &str = concat!(
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVY",
    "LQMNSLKPEDTAVYYCAADRGSYYSDYWGQGTQVTVSS"
);
pub(super) const LYSC_HUMAN_SEQ: &str = concat!(
    "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSR",
    "YWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"
);
pub(super) const UBQ_SEQ: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
pub(super) const HBA_SEQ: &str = concat!(
    "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNAL",
    "SALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
);
pub(super) const HBB_SEQ: &str = concat!(
    "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDN",
    "LKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
);

pub(crate) fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

pub(super) fn nz16(v: u16) -> core::num::NonZeroU16 {
    core::num::NonZeroU16::new(v).expect("non-zero u16")
}

pub(super) fn mutate_ascii(base: &str, subs: &[(usize, u8)]) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &(idx0, aa) in subs {
        bytes[idx0] = aa;
    }
    String::from_utf8(bytes).expect("ascii aa")
}

pub(super) fn topo_span(
    kind: pvault_core::biophysics::TopologySpanKind,
    s: u16,
    e: u16,
    peak_score: f32,
) -> pvault_core::biophysics::TopologySpanDto {
    pvault_core::biophysics::TopologySpanDto {
        kind,
        span: cspan(s, e),
        peak_score,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    }
}

pub(super) fn empty_crop_dto() -> pvault_core::biophysics::SolubleCoreCropDto {
    pvault_core::biophysics::SolubleCoreCropDto {
        recommended_span: None,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    }
}

pub(super) fn make_minimal_report(mut chains: Vec<ChainViabilityDto>) -> ConstructAuditReportDto {
    let mut all_verified = !chains.is_empty();
    for chain in &mut chains {
        if chain.has_verification_coverage() {
            if chain.status == ConstructPreFlightStatus::Unverified {
                chain.status = ConstructPreFlightStatus::NoIssuesFound;
            }
        } else {
            all_verified = false;
        }
    }
    let status = if all_verified {
        ConstructPreFlightStatus::NoIssuesFound
    } else {
        ConstructPreFlightStatus::Unverified
    };
    ConstructAuditReportDto {
        vault: None,
        status,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        skipped_count: 0,
        pass_count: 0,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: pvault_core::biophysics::ExpressionHost::Auto,
        novelty_status: ConstructNoveltyStatus::None,
        paired_species_count: 0,
        operon_pair_count: 0,
        compartment_conflict: false,
        compartment_summary: String::new(),
        cofactors: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        issues: Vec::new(),
        checks: AuditChecksSummaryDto::default(),
        post_crop: None,
        chains,
        batch_leaderboard_meta: None,
        batch_leaderboard: None,
        dms_window: None,
        dna: None,
    }
}

pub(super) fn shift_atoms(
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    dx: [f32; 3],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    atoms
        .iter()
        .map(|a| pvault_3d::nerf::BackboneResidueAtoms {
            n: [a.n[0] + dx[0], a.n[1] + dx[1], a.n[2] + dx[2]],
            ca: [a.ca[0] + dx[0], a.ca[1] + dx[1], a.ca[2] + dx[2]],
            c: [a.c[0] + dx[0], a.c[1] + dx[1], a.c[2] + dx[2]],
            o: [a.o[0] + dx[0], a.o[1] + dx[1], a.o[2] + dx[2]],
            cb: [a.cb[0] + dx[0], a.cb[1] + dx[1], a.cb[2] + dx[2]],
        })
        .collect()
}

pub(super) fn write_tiny_mpnn_model(
    dir: &std::path::Path,
) -> Arc<pvault_query::service::MpnnModelSet> {
    use pvault_3d::mpnn::{
        MPNN_VOCAB_SIZE, MpnnConfig, canonical_tensor_lengths_for_kind, serialize_mpnn_weights,
    };
    let mpnn_dir = dir.join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir mpnn");
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    for &(filename, kind) in &pvault_query::service::CANONICAL_MPNN_BUNDLE_SLOTS {
        let lens = canonical_tensor_lengths_for_kind(cfg, kind);
        let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.01_f32; n]).collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf = serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)")
            .expect("serialize pvmpnn");
        std::fs::write(mpnn_dir.join(filename), buf.as_bytes()).expect("write pvmpnn");
    }
    Arc::new(
        pvault_query::service::MpnnModelSet::discover_from_dir_strict(&mpnn_dir)
            .expect("discover mpnn"),
    )
}

pub(super) fn make_deep_cluster_sto(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    use std::fmt::Write as _;
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"ASTNQDEKRV";
    let base = centroid_seq.as_bytes();
    for row in 1..=24usize {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if *slot == b'C' || protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 3) % 4 == 0 {
                let cand = alts[(col + row) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_HOM_{row:02} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

pub(super) enum TestBackboneGeometry {
    IdealHelix,
    CompactGlobular,
    CustomAtoms(Vec<pvault_3d::nerf::BackboneResidueAtoms>),
}

pub(super) struct TestP3dChainSpec {
    accession: String,
    secondary_accession: Option<String>,
    description: String,
    tax_id: u32,
    residues: Vec<Residue>,
    span: Option<CanonicalSpan0>,
    resolution_a: Option<f32>,
    source: pvault_core::types::StructureSource,
    geometry: TestBackboneGeometry,
    quality_q: u8,
    quality_vec: Option<Vec<u8>>,
    bound_cofactors: Vec<pvault_core::types::CofactorCode>,
    cofactor_contact_positions: Vec<u16>,
}

impl TestP3dChainSpec {
    pub(super) fn new(accession: &str, seq: &str) -> Self {
        Self {
            accession: accession.to_owned(),
            secondary_accession: None,
            description: format!("Synthetic {accession}"),
            tax_id: 9606,
            residues: parse_res(seq),
            span: None,
            resolution_a: Some(1.8),
            source: pvault_core::types::StructureSource::WwPdb,
            geometry: TestBackboneGeometry::CompactGlobular,
            quality_q: 20,
            quality_vec: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    pub(super) fn afdb(accession: &str, seq: &str) -> Self {
        Self {
            resolution_a: None,
            source: pvault_core::types::StructureSource::AfdbSwissProt,
            quality_q: 88,
            ..Self::new(accession, seq)
        }
    }

    pub(super) fn secondary(mut self, acc: &str) -> Self {
        self.secondary_accession = Some(acc.to_owned());
        self
    }

    pub(super) fn description(mut self, desc: &str) -> Self {
        self.description = desc.to_owned();
        self
    }

    pub(super) fn tax_id(mut self, id: u32) -> Self {
        self.tax_id = id;
        self
    }

    pub(super) fn resolution(mut self, r: f32) -> Self {
        self.resolution_a = Some(r);
        self
    }

    pub(super) fn no_resolution(mut self) -> Self {
        self.resolution_a = None;
        self
    }

    pub(super) fn source(mut self, src: pvault_core::types::StructureSource) -> Self {
        self.source = src;
        self
    }

    pub(super) fn geometry(mut self, geom: TestBackboneGeometry) -> Self {
        self.geometry = geom;
        self
    }

    pub(super) fn quality(mut self, q: u8) -> Self {
        self.quality_q = q;
        self
    }

    pub(super) fn quality_vec(mut self, qv: Vec<u8>) -> Self {
        self.quality_vec = Some(qv);
        self
    }

    pub(super) fn span(mut self, start0: u16, len: u16) -> Self {
        self.span = CanonicalSpan0::from_raw(start0, len);
        self
    }

    pub(super) fn cofactors(
        mut self,
        cofactors: Vec<pvault_core::types::CofactorCode>,
        contacts: Vec<u16>,
    ) -> Self {
        self.bound_cofactors = cofactors;
        self.cofactor_contact_positions = contacts;
        self
    }

    pub(super) fn build(self) -> pvault_storage::p3d::P3dChainInput {
        let atoms = match self.geometry {
            TestBackboneGeometry::IdealHelix => {
                let pi = std::f32::consts::PI;
                let angles =
                    vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), pi); self.residues.len()];
                pvault_3d::nerf::synthesize_ideal_backbone(&self.residues, &angles)
            }
            TestBackboneGeometry::CompactGlobular => {
                synthesize_compact_globular_backbone(&self.residues)
            }
            TestBackboneGeometry::CustomAtoms(a) => a,
        };
        let mut frame =
            pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&self.residues, &atoms, None)
                .expect("valid cartesian frame");
        let qv = self
            .quality_vec
            .unwrap_or_else(|| vec![self.quality_q; self.residues.len()]);
        let worst_q = qv.iter().copied().min().unwrap_or(self.quality_q);
        frame.quality_q = qv;
        let len_u16 = u16::try_from(self.residues.len()).expect("len u16");
        pvault_storage::p3d::P3dChainInput {
            accession: self.accession,
            secondary_accession: self.secondary_accession,
            description: self.description,
            tax_id: pvault_core::types::TaxId::new(self.tax_id),
            residues: self.residues,
            span: self
                .span
                .unwrap_or_else(|| CanonicalSpan0::from_raw(0, len_u16).expect("span")),
            resolution: self
                .resolution_a
                .and_then(pvault_core::types::ExperimentalResolution::from_angstroms),
            source: self.source,
            col0_quality_q: self.quality_q,
            col1_worst_quality_q: worst_q,
            states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: self.bound_cofactors,
            cofactor_contact_positions: self.cofactor_contact_positions,
        }
    }
}

pub(super) struct TestVaultHandle {
    pub(super) _tmp: tempfile::TempDir,
    pub(super) service: VaultService<LocalMmapStorage>,
}

impl std::ops::Deref for TestVaultHandle {
    type Target = VaultService<LocalMmapStorage>;

    fn deref(&self) -> &Self::Target {
        &self.service
    }
}

pub(super) struct TestVaultBuilder {
    sto_chunks: Vec<String>,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
    prewarm_p3d_join: bool,
}

impl TestVaultBuilder {
    pub(super) fn new() -> Self {
        Self {
            sto_chunks: Vec::new(),
            p3d_chains: Vec::new(),
            prewarm_p3d_join: true,
        }
    }

    pub(super) fn stockholm(mut self, sto: impl Into<String>) -> Self {
        self.sto_chunks.push(sto.into());
        self
    }

    pub(super) fn single_seq_cluster(mut self, fam_id: &str, acc: &str, seq: &str) -> Self {
        self.sto_chunks.push(format!(
            "# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{acc} {seq}\n//\n"
        ));
        self
    }

    pub(super) fn cluster_with_members(mut self, fam_id: &str, members: &[(&str, &str)]) -> Self {
        use std::fmt::Write as _;
        let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
        for &(acc, seq) in members {
            let _ = writeln!(sto, "{acc} {seq}");
        }
        sto.push_str("//\n");
        self.sto_chunks.push(sto);
        self
    }

    pub(super) fn deep_cluster(
        mut self,
        fam_id: &str,
        centroid_acc: &str,
        centroid_seq: &str,
        protected_cols0: &[usize],
    ) -> Self {
        self.sto_chunks.push(make_deep_cluster_sto(
            fam_id,
            centroid_acc,
            centroid_seq,
            protected_cols0,
        ));
        self
    }

    pub(super) fn p3d_chain(mut self, chain: pvault_storage::p3d::P3dChainInput) -> Self {
        self.p3d_chains.push(chain);
        self
    }

    pub(super) fn p3d_chains(
        mut self,
        chains: impl IntoIterator<Item = pvault_storage::p3d::P3dChainInput>,
    ) -> Self {
        self.p3d_chains.extend(chains);
        self
    }

    pub(super) fn build(self) -> TestVaultHandle {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sto = self.sto_chunks.concat();
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        if !sto.is_empty() {
            parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
                .expect("parse stockholm");
        }
        let vault_path = tmp.path().join("test.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        let service = if self.p3d_chains.is_empty() {
            VaultService::new(reader)
        } else {
            let p3d_path = tmp.path().join("test.p3d");
            let mut p3d_w = pvault_storage::p3d::StructureVaultWriter::new();
            for ch in self.p3d_chains {
                p3d_w.add_chain(ch).expect("add p3d chain");
            }
            p3d_w.finish(&p3d_path).expect("finish p3d");
            let p3d = Arc::new(
                pvault_storage::p3d::StructureVaultReader::open(
                    pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path)
                        .expect("open p3d mmap"),
                )
                .expect("open p3d"),
            );
            let svc = VaultService::new(reader).with_structure_vault(p3d);
            if self.prewarm_p3d_join {
                svc.prewarm_p3d_join_index();
            }
            svc
        };
        TestVaultHandle { _tmp: tmp, service }
    }
}

pub(super) fn has_code(diags: &[TestDiagnosticItem], code: impl Into<TestDiagCode>) -> bool {
    let code = code.into();
    diags.iter().any(|d| d.code == code)
}

pub(super) fn find_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
) -> Option<&TestDiagnosticItem> {
    let code = code.into();
    diags.iter().find(|d| d.code == code)
}

pub(super) fn assert_has_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    ctx: &str,
) {
    let code = code.into();
    assert!(
        has_code(diags, code),
        "{ctx}: expected diagnostic {} in {:?}",
        code.as_str(),
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    ctx: &str,
) {
    let code = code.into();
    assert!(
        !has_code(diags, code),
        "{ctx}: unexpected diagnostic {} in {:?}",
        code.as_str(),
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn assert_coherent(rep: &ConstructAuditReportDto, ctx: &str) {
    let violations = check_report_coherence(rep);
    assert!(
        violations.is_empty(),
        "{ctx}: coherence violations: {violations:?}"
    );
}

pub(super) fn has_issue_sev(
    issues: &[AuditIssueDto],
    code: AuditIssueCode,
    sev: AuditIssueSeverity,
) -> bool {
    issues.iter().any(|i| i.code == code && i.severity == sev)
}

pub(super) fn make_pdb_hit(chain_id: u32, acc: &str, len: u16) -> P3dStructuralSearchHitDto {
    let l = len.max(1);
    P3dStructuralSearchHitDto {
        chain_id,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "desc".to_owned(),
        tax_id: None,
        span_len: l,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 500,
        bit_score: 240.0,
        e_value: 1e-40,
        pct_id_1d: 100,
        pct_id_3di: 95,
        cov_query: 100,
        cov_target: 100,
        query_span: cspan(1, l),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, l).expect("span"),
        aln_len: u32::from(l),
        matches_1d: l,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{l}M"),
        tm_score: 0.95,
        superposed_rmsd_angstroms: Some(0.5),
        lddt: Some(0.95),
        fold_similarity_class: "same_fold".to_owned(),
    }
}

pub(super) fn default_stub_chain(header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: None,
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: None,
        gravy: None,
        cys_count: 0,
        aliphatic_index: None,
        net_charge_ph74: None,
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Unverified,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        cleavage_profile: None,
        exact_mass: None,
        buffer_audit: None,
        cropped_buffer_audit: None,
        boundary_cap_audit: None,
        soluble_core_crop: None,
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

pub(super) fn default_surface_audit() -> ChainSurfaceAuditDto {
    ChainSurfaceAuditDto {
        max_sap_8a: 0.0,
        folded_surface_residues_count: 60,
        disulfide_pairs: Vec::new(),
        disulfide_pairs_total_count: 0,
        interchain_disulfide_cysteines_count: 0,
        exposed_free_cysteines: Vec::new(),
        exposed_free_cysteines_total_count: 0,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        protected_interface_residues_count: 0,
        template_accession: None,
        template_source: None,
        template_coverage_pct: None,
        projected_domains: Vec::new(),
    }
}

pub(super) fn open_sto_vault(sto: &str) -> TestVaultHandle {
    TestVaultBuilder::new().stockholm(sto).build()
}

pub(super) fn open_sto_p3d_vault_unwarmed(
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> TestVaultHandle {
    let mut b = TestVaultBuilder::new()
        .stockholm(sto)
        .p3d_chains(p3d_chains);
    b.prewarm_p3d_join = false;
    b.build()
}

pub(super) fn assert_has_issue(rep: &ConstructAuditReportDto, code: AuditIssueCode, ctx: &str) {
    assert!(
        rep.issues.iter().any(|i| i.code == code),
        "{ctx}: expected issue {} in {:?}",
        code.as_str(),
        rep.issues
            .iter()
            .map(|i| i.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_issue(rep: &ConstructAuditReportDto, code: AuditIssueCode, ctx: &str) {
    assert!(
        !rep.issues.iter().any(|i| i.code == code),
        "{ctx}: unexpected issue {} in {:?}",
        code.as_str(),
        rep.issues
            .iter()
            .map(|i| i.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn has_code_str(diags: &[TestDiagnosticItem], code: &str) -> bool {
    diags.iter().any(|d| d.code.as_str() == code)
}

pub(super) fn assert_has_code_str(diags: &[TestDiagnosticItem], code: &str, ctx: &str) {
    assert!(
        has_code_str(diags, code),
        "{ctx}: expected diagnostic {code} in {:?}",
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_code_str(diags: &[TestDiagnosticItem], code: &str, ctx: &str) {
    assert!(
        !has_code_str(diags, code),
        "{ctx}: unexpected diagnostic {code} in {:?}",
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn audit_fasta(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
) -> ConstructAuditReportDto {
    svc.audit_construct(&ConstructAuditQuery::new(fasta))
        .expect("audit_construct")
}

pub(super) fn audit_with_intent(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    svc.audit_construct(&q).expect("audit_construct")
}

pub(super) fn default_transitive_hit(
    cluster_id: u32,
    len: u16,
) -> pvault_query::reader::TransitiveClusterHit {
    let l = len.max(1);
    pvault_query::reader::TransitiveClusterHit {
        cluster_id: ClusterId::new(cluster_id).expect("cid"),
        centroid_seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
        centroid_len: l,
        member_count: 10,
        alignment_score: 500,
        bit_score: 200.0,
        e_value: 1e-30,
        aln_len: u32::from(l),
        matches_1d: l,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{l}M"),
        cov_query: 100,
        cov_target: 100,
        pct_id_aligned: 100,
        pct_id_to_query: 100,
        core_pct_id: 100,
        query_span: cspan(1, l),
        centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, l).expect("cspan"),
        query_to_centroid: pvault_core::types::SequenceDelta {
            start_pos: 0,
            ops: vec![pvault_core::types::DeltaOp::Match { len: nz16(l) }],
        },
    }
}

pub(super) fn build_service_in_dir(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
    prewarm: bool,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("test.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("test.p3d");
    let mut p3d_w = pvault_storage::p3d::StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_w.add_chain(ch).expect("add p3d chain");
    }
    p3d_w.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"),
        )
        .expect("open p3d"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    if prewarm {
        svc.prewarm_p3d_join_index();
    }
    svc
}

pub(super) fn default_motif_ctx(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
) -> super::super::chain_eval::ContextualMotifContext<'_> {
    super::super::chain_eval::ContextualMotifContext {
        construct_slice,
        intent,
        ..super::super::chain_eval::ContextualMotifContext::default()
    }
}

pub(super) fn has_code_sev(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    sev: ConstructDiagnosticSeverity,
) -> bool {
    let code = code.into();
    diags.iter().any(|d| d.code == code && d.severity == sev)
}

pub(super) fn assert_has_code_sev(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    sev: ConstructDiagnosticSeverity,
    ctx: &str,
) {
    let code = code.into();
    assert!(
        has_code_sev(diags, code, sev),
        "{ctx}: expected ({}, {sev:?}) in {:?}",
        code.as_str(),
        diags
            .iter()
            .map(|d| (d.code.as_str(), d.severity))
            .collect::<Vec<_>>()
    );
}

pub(super) struct TestDiagFixtureSpec<'a> {
    pub(super) chain: &'a ChainViabilityDto,
    pub(super) slice_kind: SliceKind,
    pub(super) vault_name: Option<&'a str>,
    pub(super) chain_kind: crate::chain_eval::EvaluatedChainKind,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) host: pvault_core::biophysics::ExpressionHost,
    pub(super) include_rescue: bool,
    pub(super) stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    pub(super) opt_out_collapse_mask: ComplexOptOutCollapseMask,
    pub(super) suite: AuditSuiteRequest,
    pub(super) has_explicit_parent: bool,
    pub(super) biology: Option<crate::chain_eval::ChainBiologyClass>,
    pub(super) structural_regime: Option<crate::chain_eval::Structural3dRegime>,
    pub(super) one_d_ctx: OneDDiagnosticsContext,
    pub(super) post_sp_cys_count: Option<u16>,
    pub(super) raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    pub(super) liability_motifs: &'a [super::super::chain_eval::StructuredLiabilityMotif],
    pub(super) nglyc_sites: Vec<crate::chain_eval::ClassifiedNglycSite>,
    pub(super) selenocysteine_positions: &'a [ConstructPos1],
    pub(super) pyrrolysine_positions: &'a [ConstructPos1],
    pub(super) quaternary_interface_mask: &'a [bool],
    pub(super) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(super) organelle_audit: crate::chain_eval::OrganelleTargetingAudit,
    pub(super) clade_outcome: Option<crate::chain_eval::CladeEvalOutcome>,
    pub(super) fitness_outcome: Option<crate::chain_eval::FitnessEvalOutcome>,
    pub(super) pross_outcome: Option<
        crate::chain_eval::RescueTrackOutcome<
            pvault_3d::ProssRescueMutationDto,
            crate::surface_and_rescue::ProssRescueAbstention,
        >,
    >,
    pub(super) serp_outcome: Option<
        crate::chain_eval::RescueTrackOutcome<
            pvault_3d::SerpPatchDto,
            crate::surface_and_rescue::SerpRescueAbstention,
        >,
    >,
    pub(super) surface_cys_eval: Option<crate::chain_eval::SurfaceCysEval>,
    pub(super) domain_completeness: crate::chain_eval::DomainCompleteness,
    pub(super) linker_eval: Option<crate::chain_eval::LinkerEvalOutcome>,
    pub(super) crop_decision: Option<crate::chain_eval::outcomes::CropDecision>,
}

impl<'a> TestDiagFixtureSpec<'a> {
    pub(super) fn new(chain: &'a ChainViabilityDto) -> Self {
        Self {
            chain,
            slice_kind: SliceKind::FullConstruct,
            vault_name: None,
            chain_kind: crate::chain_eval::EvaluatedChainKind::FullProtein,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: pvault_core::biophysics::ExpressionHost::Auto,
            include_rescue: false,
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            opt_out_collapse_mask: ComplexOptOutCollapseMask::NONE,
            suite: AuditSuiteRequest::default(),
            has_explicit_parent: false,
            biology: None,
            structural_regime: None,
            one_d_ctx: OneDDiagnosticsContext::default(),
            post_sp_cys_count: None,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            liability_motifs: &[],
            nglyc_sites: Vec::new(),
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            quaternary_interface_mask: &[],
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_audit: crate::chain_eval::OrganelleTargetingAudit::default(),
            clade_outcome: None,
            fitness_outcome: None,
            pross_outcome: None,
            serp_outcome: None,
            surface_cys_eval: None,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: None,
            crop_decision: None,
        }
    }

    pub(super) fn intent(mut self, intent: ConstructCompartmentIntent) -> Self {
        self.intent = intent;
        self
    }

    pub(super) fn host(mut self, host: pvault_core::biophysics::ExpressionHost) -> Self {
        self.host = host;
        self
    }

    pub(super) fn include_rescue(mut self, yes: bool) -> Self {
        self.include_rescue = yes;
        self
    }

    pub(super) fn pyrrolysine(mut self, pos: &'a [ConstructPos1]) -> Self {
        self.pyrrolysine_positions = pos;
        self
    }

    pub(super) fn slice_kind(mut self, kind: SliceKind) -> Self {
        self.slice_kind = kind;
        self
    }

    pub(super) fn vault_name(mut self, name: Option<&'a str>) -> Self {
        self.vault_name = name;
        self
    }

    pub(super) fn chain_kind(mut self, kind: crate::chain_eval::EvaluatedChainKind) -> Self {
        self.chain_kind = kind;
        self
    }

    pub(super) fn opt_out_collapse_mask(mut self, mask: ComplexOptOutCollapseMask) -> Self {
        self.opt_out_collapse_mask = mask;
        self
    }

    pub(super) fn stoichiometry(
        mut self,
        stoich: crate::chain_eval::ComplexStoichiometryKind,
    ) -> Self {
        self.stoichiometry = stoich;
        self
    }

    pub(super) fn has_explicit_parent(mut self, yes: bool) -> Self {
        self.has_explicit_parent = yes;
        self
    }

    pub(super) fn biology(mut self, bio: crate::chain_eval::ChainBiologyClass) -> Self {
        self.biology = Some(bio);
        self
    }

    pub(super) fn structural_regime(
        mut self,
        regime: crate::chain_eval::Structural3dRegime,
    ) -> Self {
        self.structural_regime = Some(regime);
        self
    }

    pub(super) fn one_d_ctx(mut self, ctx: OneDDiagnosticsContext) -> Self {
        self.one_d_ctx = ctx;
        self
    }

    pub(super) fn post_sp_cys(mut self, c: u16) -> Self {
        self.post_sp_cys_count = Some(c);
        self
    }

    pub(super) fn raw_membrane_topo(
        mut self,
        topo: pvault_core::biophysics::MembraneNTermTopology,
    ) -> Self {
        self.raw_membrane_n_term_topology = topo;
        self
    }

    pub(super) fn nglyc_sites(
        mut self,
        sites: Vec<crate::chain_eval::ClassifiedNglycSite>,
    ) -> Self {
        self.nglyc_sites = sites;
        self
    }

    pub(super) fn clade(mut self, c: crate::chain_eval::CladeEvalOutcome) -> Self {
        self.clade_outcome = Some(c);
        self
    }

    pub(super) fn fitness(mut self, f: crate::chain_eval::FitnessEvalOutcome) -> Self {
        self.fitness_outcome = Some(f);
        self
    }

    pub(super) fn pross(
        mut self,
        p: crate::chain_eval::RescueTrackOutcome<
            pvault_3d::ProssRescueMutationDto,
            crate::surface_and_rescue::ProssRescueAbstention,
        >,
    ) -> Self {
        self.pross_outcome = Some(p);
        self
    }

    pub(super) fn serp(
        mut self,
        s: crate::chain_eval::RescueTrackOutcome<
            pvault_3d::SerpPatchDto,
            crate::surface_and_rescue::SerpRescueAbstention,
        >,
    ) -> Self {
        self.serp_outcome = Some(s);
        self
    }

    pub(super) fn surface_cys(mut self, sc: crate::chain_eval::SurfaceCysEval) -> Self {
        self.surface_cys_eval = Some(sc);
        self
    }

    pub(super) fn domain_completeness(mut self, dc: crate::chain_eval::DomainCompleteness) -> Self {
        self.domain_completeness = dc;
        self
    }

    pub(super) fn linker(mut self, l: crate::chain_eval::LinkerEvalOutcome) -> Self {
        self.linker_eval = Some(l);
        self
    }

    pub(super) fn crop_decision(mut self, cd: crate::chain_eval::outcomes::CropDecision) -> Self {
        self.crop_decision = Some(cd);
        self
    }

    fn default_rescue_outcomes(
        &self,
    ) -> (
        crate::chain_eval::RescueTrackOutcome<
            pvault_3d::ProssRescueMutationDto,
            crate::surface_and_rescue::ProssRescueAbstention,
        >,
        crate::chain_eval::RescueTrackOutcome<
            pvault_3d::SerpPatchDto,
            crate::surface_and_rescue::SerpRescueAbstention,
        >,
    ) {
        if !self.include_rescue {
            (
                crate::chain_eval::RescueTrackOutcome::NotRequested,
                crate::chain_eval::RescueTrackOutcome::NotRequested,
            )
        } else if self.chain.surface_audit.is_none() {
            (
                crate::chain_eval::RescueTrackOutcome::Skipped(
                    crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
                ),
                crate::chain_eval::RescueTrackOutcome::Skipped(
                    crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
                ),
            )
        } else if let Some(ref rescue) = self.chain.construct_rescue {
            (
                crate::chain_eval::RescueTrackOutcome::from_proposals(
                    rescue.pross_rescue_mutations.clone(),
                ),
                crate::chain_eval::RescueTrackOutcome::from_proposals(rescue.serp_patches.clone()),
            )
        } else {
            (
                crate::chain_eval::RescueTrackOutcome::NoneNeeded,
                crate::chain_eval::RescueTrackOutcome::NoneNeeded,
            )
        }
    }

    pub(super) fn emit_raw(self) -> Vec<crate::diagnostics::CheckEmission> {
        let (def_pross, def_serp) = self.default_rescue_outcomes();
        let (def_clade, def_fit) = derive_test_clade_and_fitness(self.chain);
        let clade = self.clade_outcome.unwrap_or(def_clade);
        let fitness = self.fitness_outcome.unwrap_or(def_fit);
        let pross = self.pross_outcome.unwrap_or(def_pross);
        let serp = self.serp_outcome.unwrap_or(def_serp);
        let surface_cys = self.surface_cys_eval.unwrap_or_else(|| {
            crate::chain_eval::SurfaceCysEval::from_surface_audit(
                self.chain.surface_audit.as_ref(),
                self.intent,
                &self.chain.cofactors,
            )
        });
        let linker = self.linker_eval.unwrap_or_else(|| {
            crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
                &self.chain.domains,
                self.chain.inter_domain_linkers.clone(),
            )
        });
        let crop_dec = self.crop_decision.unwrap_or_else(|| {
            self.chain
                .soluble_core_crop
                .as_ref()
                .map_or(crate::chain_eval::CropDecision::NotNeeded, |crop| {
                    crate::crop_3d::resolve_intent_crop_decision(crop, self.intent, None, None)
                })
        });
        let policy =
            crate::AuditPolicyContext::new(self.intent, self.host, self.include_rescue, false);
        let structural_regime = self.structural_regime.unwrap_or_else(|| {
            crate::chain_eval::Structural3dRegime::resolve(
                self.chain.surface_audit.is_some(),
                self.chain
                    .surface_audit
                    .as_ref()
                    .map_or(0, |s| s.folded_surface_residues_count),
                self.domain_completeness,
                None,
            )
        });
        let biology = self
            .biology
            .unwrap_or_else(|| derive_test_biology_class(self.chain));
        let (host_compatibility, positive_gravy_outcome) =
            evaluate_test_host_and_gravy_outcomes(&TestHostGravyEvalSpec {
                chain: self.chain,
                policy,
                biology,
                structural_regime,
                slice_kind: self.slice_kind,
                one_d_ctx: self.one_d_ctx,
                nglyc_sites: &self.nglyc_sites,
            });
        emit_slice_diagnostics(&AuditedSlice {
            chain: self.chain,
            slice_kind: self.slice_kind,
            vault_depth: VaultDepthClass::classify_name(self.vault_name).unwrap_or_default(),
            chain_kind: self.chain_kind,
            policy,
            stoichiometry: self.stoichiometry,
            opt_out_collapse_mask: self.opt_out_collapse_mask,
            sp_cys_adjustment: &SpCleavedCysAdjustment::None,
            suite: self.suite,
            has_explicit_parent: self.has_explicit_parent,
            structural_regime,
            biology,
            host_compatibility,
            positive_gravy_outcome,
            one_d_ctx: self.one_d_ctx,
            post_sp_cys_count: self.post_sp_cys_count.unwrap_or(self.chain.cys_count),
            raw_membrane_n_term_topology: self.raw_membrane_n_term_topology,
            liability_motifs: self.liability_motifs,
            nglyc_sites: &self.nglyc_sites,
            selenocysteine_positions: self.selenocysteine_positions,
            pyrrolysine_positions: self.pyrrolysine_positions,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::new(
                self.quaternary_interface_mask,
            ),
            bayesian_evidence: self.bayesian_evidence,
            organelle_audit: &self.organelle_audit,
            clade_outcome: &clade,
            fitness_outcome: &fitness,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surface_cys,
            domain_completeness: self.domain_completeness,
            linker_eval: &linker,
            crop_decision: &crop_dec,
            mpnn_3d_skip: crate::diagnostics::Mpnn3dAuditSkipState::ActiveOrNotApplicable,
        })
        .into_emissions()
    }

    pub(super) fn emit(self) -> Vec<TestDiagnosticItem> {
        let chain = self.chain;
        let raw = self.emit_raw();
        flatten_check_emissions(&raw, std::slice::from_ref(chain))
    }
}

// ============================================================================
// Relocated 3D Surface & Rescue Unit-Test Harnesses (from `rescue.rs` & `surface_and_rescue.rs`)
// ============================================================================

pub(crate) fn clone_p3d_for_test(
    p: &pvault_query::service::discovery::PrecomputedCluster3d,
) -> std::sync::Arc<pvault_query::service::discovery::PrecomputedCluster3d> {
    std::sync::Arc::new(pvault_query::service::discovery::PrecomputedCluster3d::new(
        p.rep_residues.clone(),
        p.resolved_3d.clone(),
        p.atoms0.clone(),
    ))
}

#[derive(Default)]
pub(crate) struct Chain3dSurfaceAndContacts {
    pub(crate) surface_audit: Option<crate::dto::ChainSurfaceAuditDto>,
    pub(crate) domain_completeness: crate::chain_eval::DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) cached_active_hse: Option<Vec<pvault_3d::ResidueSpatialHotspot>>,
    pub(crate) construct_topo_mask: pvault_core::types::FrameMask<pvault_core::types::Construct>,
    pub(crate) atom_topo_mask: pvault_core::types::FrameMask<pvault_core::types::ModelAtom>,
    pub(crate) projection: Option<crate::projection::AtomConstructProjection>,
}

pub(crate) struct RescueEval3dContext<'a> {
    pub(crate) precomputed_3d: Option<&'a pvault_query::service::discovery::PrecomputedCluster3d>,
    pub(crate) cached_active_hse: Option<&'a [pvault_3d::ResidueSpatialHotspot]>,
    pub(crate) projection: Option<&'a crate::projection::AtomConstructProjection>,
    pub(crate) quaternary_interface_mask:
        Option<pvault_core::types::FrameMaskRef<'a, pvault_core::types::Construct>>,
    pub(crate) cofactor_pocket_mask:
        Option<pvault_core::types::FrameMaskRef<'a, pvault_core::types::Construct>>,
    pub(crate) construct_topology_exclude_mask:
        Option<pvault_core::types::FrameMaskRef<'a, pvault_core::types::Construct>>,
    pub(crate) atom_topology_exclude_mask:
        Option<pvault_core::types::FrameMaskRef<'a, pvault_core::types::ModelAtom>>,
    pub(crate) metal_coordinated_construct_positions: Option<&'a [ConstructPos1]>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(crate) active_vault_name: Option<&'a str>,
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

pub(crate) struct StandaloneRescueInput<'a> {
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(crate) precomputed_3d: Option<&'a pvault_query::service::discovery::PrecomputedCluster3d>,
    pub(crate) surf_ctx: &'a Chain3dSurfaceAndContacts,
    pub(crate) quaternary_interface_mask: &'a [bool],
    pub(crate) cofactor_pocket_mask: &'a [bool],
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

struct TestRescueSurfaceInputs<'a> {
    per_res_hse: Vec<pvault_3d::ResidueSpatialHotspot>,
    proj: crate::projection::AtomConstructProjection,
    construct_topo: pvault_core::types::FrameMaskRef<'a, pvault_core::types::Construct>,
    atom_topo: pvault_core::types::FrameMask<pvault_core::types::ModelAtom>,
    metal_pos: &'a [ConstructPos1],
    masked_cys: u16,
}

fn resolve_test_rescue_surface_inputs<'a>(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_residues: &[Residue],
    ctx_3d: &'a RescueEval3dContext<'a>,
    fallback_surf: Option<&'a Chain3dSurfaceAndContacts>,
) -> TestRescueSurfaceInputs<'a> {
    if let Some(fb) = fallback_surf {
        TestRescueSurfaceInputs {
            per_res_hse: fb.cached_active_hse.clone().unwrap_or_default(),
            proj: fb.projection.clone().unwrap_or_else(|| {
                crate::projection::AtomConstructProjection::build(p3d_ctx, construct_residues)
            }),
            construct_topo: fb.construct_topo_mask.as_ref(),
            atom_topo: fb.atom_topo_mask.clone(),
            metal_pos: fb
                .surface_audit
                .as_ref()
                .map_or(&[][..], |s| s.metal_coordinated_residues.as_slice()),
            masked_cys: fb.raw_non_titratable_cys_masked,
        }
    } else {
        TestRescueSurfaceInputs {
            per_res_hse: ctx_3d.cached_active_hse.unwrap_or(&[]).to_vec(),
            proj: ctx_3d.projection.cloned().unwrap_or_else(|| {
                crate::projection::AtomConstructProjection::build(p3d_ctx, construct_residues)
            }),
            construct_topo: ctx_3d
                .construct_topology_exclude_mask
                .unwrap_or(pvault_core::types::FrameMaskRef::new(&[])),
            atom_topo: pvault_core::types::FrameMask::from_vec(
                ctx_3d
                    .atom_topology_exclude_mask
                    .map_or(&[][..], pvault_core::types::FrameMaskRef::as_bool_slice)
                    .to_vec(),
            ),
            metal_pos: ctx_3d.metal_coordinated_construct_positions.unwrap_or(&[]),
            masked_cys: ctx_3d.raw_non_titratable_cys_masked,
        }
    }
}

fn build_test_single_domain_projected_3d(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_len: usize,
    surf: TestRescueSurfaceInputs<'_>,
    fallback_surf: Option<&Chain3dSurfaceAndContacts>,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
) -> crate::structural_model::ProjectedDomain3d {
    let topology = crate::structural_model::DomainTopologySpan::from_segments_0based(
        &[(0, construct_len)],
        construct_len,
    )
    .unwrap_or_else(|| {
        crate::structural_model::DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, 1).unwrap_or_else(|| unreachable!()),
        )
    });
    crate::structural_model::ProjectedDomain3d {
        topology,
        residue_map: crate::structural_model::DomainResidueMap::identity(construct_len),
        template: clone_p3d_for_test(p3d_ctx),
        projection: surf.proj,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: surf.per_res_hse,
        max_sap_8a: fallback_surf
            .and_then(|fb| fb.surface_audit.as_ref())
            .map_or(0.0, |s| s.max_sap_8a),
        atom_topo_mask: surf.atom_topo,
        fold_authority: fold_authority
            .unwrap_or(crate::crop_3d::GlobularFoldAuthority::GlobularCompact),
    }
}

fn evaluate_single_domain_rescue_for_test(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    evo: Option<(
        &pvault_query::reader::CladeConservationProfile,
        &pvault_query::reader::HoistedClusterEpistasisTable,
    )>,
    ctx_3d: &RescueEval3dContext<'_>,
    caps: (usize, usize),
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (
    pvault_query::service::ConstructRescueReportDto,
    Option<crate::rescue::ProssRescueAbstention>,
    Option<crate::rescue::SerpRescueAbstention>,
) {
    use crate::chain_eval::RescueTrackOutcome;
    use crate::rescue::{
        ProssRescueAbstention, RescueEligibility, SerpRescueAbstention, UnifiedRescueCtx,
        evaluate_unified_domains_rescue_tracks, no_3d_rescue_report, rescue_outcomes_to_report_dto,
    };
    use crate::structural_model::DomainEvoView;
    use pvault_core::types::FrameMaskRef;

    let Some(p3d_ctx) = ctx_3d.precomputed_3d else {
        return (
            no_3d_rescue_report(),
            Some(ProssRescueAbstention::NoLinked3d),
            Some(SerpRescueAbstention::NoLinked3d),
        );
    };
    let construct_residues = construct_slice.residues();
    let fallback_surf = (ctx_3d.cached_active_hse.is_none()
        || ctx_3d.projection.is_none()
        || ctx_3d.construct_topology_exclude_mask.is_none()
        || ctx_3d.atom_topology_exclude_mask.is_none())
    .then(|| {
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(p3d_ctx),
            construct_slice,
            ctx_3d.intent,
            ctx_3d
                .quaternary_interface_mask
                .map_or(&[], FrameMaskRef::as_bool_slice),
        )
    });
    let surf = resolve_test_rescue_surface_inputs(
        p3d_ctx,
        construct_residues,
        ctx_3d,
        fallback_surf.as_ref(),
    );
    let construct_topo = surf.construct_topo;
    let metal_pos = surf.metal_pos;
    let masked_cys = surf.masked_cys;
    let domain = build_test_single_domain_projected_3d(
        p3d_ctx,
        construct_residues.len(),
        surf,
        fallback_surf.as_ref(),
        ctx_3d.fold_authority,
    );
    let evo_view = evo.map(|(clade_profile, hoisted)| DomainEvoView {
        clade_profile,
        hoisted,
        aligned_cols: None,
    });
    let evaluated = [(domain, evo_view)];
    let rescue_eligibility = if ctx_3d.intent == ConstructCompartmentIntent::Membrane {
        RescueEligibility::AbstainedMembraneIntent
    } else {
        RescueEligibility::Eligible
    };
    let (pross_out, serp_out, meta) = evaluate_unified_domains_rescue_tracks(
        &UnifiedRescueCtx {
            rescue_eligibility,
            intent: ctx_3d.intent,
            vault_name: ctx_3d.active_vault_name,
            rescue_caps: caps,
            antibody_ig_v: ctx_3d.antibody_ig_v,
            topology_class: ctx_3d.topology_class,
            construct_residues,
            evaluated_domains: &evaluated,
            quaternary_interface_mask: ctx_3d
                .quaternary_interface_mask
                .unwrap_or(FrameMaskRef::new(&[])),
            merged_cofactor_pocket_mask: ctx_3d
                .cofactor_pocket_mask
                .unwrap_or(FrameMaskRef::new(&[])),
            full_topo_mask: construct_topo,
            merged_metal_positions: metal_pos,
            raw_non_titratable_cys_masked: masked_cys,
            mpnn_models: ctx_3d.mpnn_models,
        },
        mpnn_cache,
    );
    let pross_abs = match &pross_out {
        RescueTrackOutcome::Skipped(a) => Some(*a),
        _ => None,
    };
    let serp_abs = match &serp_out {
        RescueTrackOutcome::Skipped(a) => Some(*a),
        _ => None,
    };
    (
        rescue_outcomes_to_report_dto(pross_out, serp_out, meta),
        pross_abs,
        serp_abs,
    )
}

pub(crate) fn evaluate_standalone_3d_rescue_without_cluster(
    construct_residues: &[Residue],
    intent: ConstructCompartmentIntent,
    precomputed_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
    surf_ctx: &Chain3dSurfaceAndContacts,
    quaternary_interface_mask: &[bool],
    cofactor_pocket_mask: &[bool],
) -> pvault_query::service::ConstructRescueReportDto {
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    evaluate_standalone_3d_rescue_without_cluster_with_abstention(
        &StandaloneRescueInput {
            construct_residues,
            intent,
            fold_authority: None,
            antibody_ig_v: false,
            topology_class: crate::chain_eval::ChainTopologyClass::Globular,
            precomputed_3d,
            surf_ctx,
            quaternary_interface_mask,
            cofactor_pocket_mask,
            mpnn_models: None,
        },
        &mut mpnn_cache,
    )
    .0
}

pub(crate) fn evaluate_standalone_3d_rescue_without_cluster_with_abstention(
    inp: &StandaloneRescueInput<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (
    pvault_query::service::ConstructRescueReportDto,
    Option<crate::rescue::ProssRescueAbstention>,
    Option<crate::rescue::SerpRescueAbstention>,
) {
    use crate::rescue::{ProssRescueAbstention, SerpRescueAbstention, no_3d_rescue_report};
    use pvault_core::types::{FrameMaskRef, PolypeptideSlice};

    let (Some(p3d_ctx), Some(hse_slice)) = (
        inp.precomputed_3d,
        inp.surf_ctx.cached_active_hse.as_deref(),
    ) else {
        return (
            no_3d_rescue_report(),
            Some(ProssRescueAbstention::NoLinked3d),
            Some(SerpRescueAbstention::NoLinked3d),
        );
    };
    evaluate_single_domain_rescue_for_test(
        PolypeptideSlice::full_length(inp.construct_residues),
        None,
        &RescueEval3dContext {
            precomputed_3d: Some(p3d_ctx),
            cached_active_hse: Some(hse_slice),
            projection: inp.surf_ctx.projection.as_ref(),
            quaternary_interface_mask: Some(FrameMaskRef::new(inp.quaternary_interface_mask)),
            cofactor_pocket_mask: Some(FrameMaskRef::new(inp.cofactor_pocket_mask)),
            construct_topology_exclude_mask: Some(inp.surf_ctx.construct_topo_mask.as_ref()),
            atom_topology_exclude_mask: Some(inp.surf_ctx.atom_topo_mask.as_ref()),
            metal_coordinated_construct_positions: inp
                .surf_ctx
                .surface_audit
                .as_ref()
                .map(|s| s.metal_coordinated_residues.as_slice()),
            intent: inp.intent,
            fold_authority: inp.fold_authority,
            raw_non_titratable_cys_masked: inp.surf_ctx.raw_non_titratable_cys_masked,
            antibody_ig_v: inp.antibody_ig_v,
            topology_class: inp.topology_class,
            active_vault_name: None,
            mpnn_models: inp.mpnn_models,
        },
        (8, 4),
        mpnn_cache,
    )
}

fn build_test_surface_eval_masks(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    spine_core: &crate::surface_and_rescue::PrecomputedChainSpineCore,
) -> (
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    crate::surface_and_rescue::ChainSpanBounds,
    bool,
) {
    let seq_len = construct_slice.residues().len();
    let active_crop = &spine_core.soluble_core_crop;
    let cleavage_opts = pvault_core::biophysics::CleavageEvalOptions {
        sp_override: spine_core.sp_override,
        ..pvault_core::biophysics::CleavageEvalOptions::default()
    };
    let cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        construct_slice,
        intent,
        cleavage_opts,
    );
    let topo_class = crate::rescue::classify_crop_tm_topology(
        active_crop,
        spine_core.membrane_slabs_3d.has_omp_beta_barrel_3d,
    );
    let has_sp = active_crop.signal_peptide_cleavage_pos.is_some();
    let (full_topo_mask, full_dipole_mask) =
        crate::surface_and_rescue::build_surface_and_dipole_masks_for_bounds(
            active_crop,
            seq_len,
            intent,
            topo_class,
            crate::chain_eval::SurfaceEvalBounds::from_has_signal_peptide(has_sp),
        );
    let (full_sp_tm_mask, _) = active_crop.build_surface_and_dipole_exclusion_masks(seq_len);
    let bounds = crate::surface_and_rescue::resolve_chain_span_bounds_from_stage1(
        construct_slice,
        &cleavage,
        active_crop,
        intent,
        cleavage_opts,
    );
    (
        full_topo_mask,
        full_dipole_mask,
        full_sp_tm_mask,
        bounds,
        has_sp,
    )
}

impl<S: pvault_storage::backend::VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn evaluate_construct_rescue_report_with_3d(
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        clade_profile: &pvault_query::reader::CladeConservationProfile,
        hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
    ) -> pvault_query::service::ConstructRescueReportDto {
        Self::evaluate_construct_rescue_report_with_3d_and_abstention(
            construct_slice,
            clade_profile,
            hoisted,
            ctx_3d,
            caps,
        )
        .0
    }

    pub(crate) fn evaluate_construct_rescue_report_with_3d_and_abstention(
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        clade_profile: &pvault_query::reader::CladeConservationProfile,
        hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
    ) -> (
        pvault_query::service::ConstructRescueReportDto,
        Option<crate::rescue::ProssRescueAbstention>,
        Option<crate::rescue::SerpRescueAbstention>,
    ) {
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        evaluate_single_domain_rescue_for_test(
            construct_slice,
            Some((clade_profile, hoisted)),
            ctx_3d,
            caps,
            &mut mpnn_cache,
        )
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts(
        precomputed_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let spine_core = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
            construct_slice,
            Some(p3d_ctx),
        );
        Self::compute_chain_3d_surface_and_contacts_with_spine(
            Some(p3d_ctx),
            construct_slice,
            intent,
            &spine_core,
            quaternary_interface_mask,
        )
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts_with_spine(
        precomputed_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        spine_core: &crate::surface_and_rescue::PrecomputedChainSpineCore,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        use crate::chain_eval::{DomainCompleteness, PrecomputedChainSpine};
        use crate::projection::AtomConstructProjection;
        use crate::structural_model::{
            AdmittedDomainTemplate, DomainResidueMap, DomainTopologySpan,
        };
        use crate::surface_and_rescue::{
            Domain3dEvalAccumulators, PdomBoundsPresence, UnifiedWindowEvalShared,
            evaluate_single_admitted_domain,
        };
        use pvault_core::types::FrameMask;
        use std::sync::Arc;

        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let construct_residues = construct_slice.residues();
        let seq_len = construct_residues.len();
        let proj = spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, construct_residues));
        if !proj.has_sufficient_surface_3d_coverage(p3d_ctx, construct_residues) {
            return Chain3dSurfaceAndContacts::default();
        }
        let Some(topology) = DomainTopologySpan::from_segments_0based(&[(0, seq_len)], seq_len)
        else {
            return Chain3dSurfaceAndContacts::default();
        };
        let (full_topo_mask, full_dipole_mask, full_sp_tm_mask, bounds, has_sp) =
            build_test_surface_eval_masks(construct_slice, intent, spine_core);
        let active_crop = &spine_core.soluble_core_crop;
        let p3d_arc = clone_p3d_for_test(p3d_ctx);
        let mut spine = PrecomputedChainSpine::empty_short_circuit(seq_len);
        spine.pre_resolved_3d = Some(Arc::clone(&p3d_arc));
        spine.core = spine_core.clone();
        spine.quaternary_interface_mask = FrameMask::from_vec(quaternary_interface_mask.to_vec());
        let shared = UnifiedWindowEvalShared {
            construct_residues,
            spine: &spine,
            full_topo_mask: &full_topo_mask,
            full_dipole_mask: &full_dipole_mask,
            full_sp_tm_mask: &full_sp_tm_mask,
            labeled_domains: &[],
            pdom_bounds: PdomBoundsPresence::Absent,
            is_composite_windows: false,
            bounds,
            intent,
            has_signal_peptide: has_sp,
            collect_raw_tail: active_crop.crop_applied
                && intent != ConstructCompartmentIntent::Membrane
                && !active_crop.has_any_transmembrane_span(),
            single_track_fold_authority: None,
        };
        let dom = AdmittedDomainTemplate {
            topology,
            residue_map: DomainResidueMap::identity(seq_len),
            p3d: p3d_arc,
            proj,
            afdb_disorder_track: spine_core.afdb_disorder_track.clone(),
            holo: None,
            provenance_segments: Vec::new(),
            evo: None,
            surface_eligible: true,
            from_primary_spine: true,
        };
        let mut acc = Domain3dEvalAccumulators::for_spine(
            &spine,
            false,
            seq_len,
            DomainCompleteness::NotApplicable,
        );
        let no_reader: Option<&pvault_storage::p3d::StructureVaultReader<LocalMmapStorage>> = None;
        let step = evaluate_single_admitted_domain(no_reader, dom, &shared, &mut acc);
        let surface_audit = std::mem::take(&mut acc.surf_acc)
            .finalize_with_single_meta(step.single_meta.as_ref().map(|(a, c)| (a.as_ref(), *c)));
        Chain3dSurfaceAndContacts {
            surface_audit: Some(surface_audit),
            domain_completeness: acc.domain_completeness,
            raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
            cached_active_hse: Some(step.projected.per_res_hse),
            construct_topo_mask: FrameMask::from_vec(full_topo_mask),
            atom_topo_mask: step.projected.atom_topo_mask,
            projection: Some(step.projected.projection),
        }
    }
}

pub(crate) fn make_synthetic_p3d_with_quality(
    res: &[Residue],
    source: pvault_core::types::StructureSource,
    acc: &str,
    quality_q: Vec<u8>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let n = res.len();
    let atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let x = (i as f32) * 3.8;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, -1.5, 0.0],
            }
        })
        .collect();
    let mut state0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(res, &atoms0, None)
        .expect("valid synthetic frame");
    state0.quality_q = quality_q;
    pvault_query::service::discovery::PrecomputedCluster3d::new(
        res.to_vec(),
        pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("valid P3dChainId"),
            },
            structure_source: Some(source),
            license: None,
            chain_residues: res.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: None,
            full_chain_len: u16::try_from(n).ok(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: None,
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some(acc.to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0,
    )
}

pub(crate) fn make_synthetic_p3d_with_ref_segments(
    residues: Vec<Residue>,
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    ref_segments: Vec<pvault_core::types::RawRefSeqSegment>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let len = residues.len();
    let len_u16 = u16::try_from(len).expect("u16");
    let mut frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)
        .expect("valid frame");
    frame.quality_q = vec![20u8; len];
    let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
        source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
            chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
        },
        structure_source: Some(pvault_core::types::StructureSource::WwPdb),
        license: None,
        chain_residues: residues.clone(),
        ensemble: pvault_storage::p3d::StoredEnsemble3D {
            state0: frame,
            variant_deltas: Vec::new(),
        },
        states_3di: Some(pvault_3d::state3di::extract_3di_sequence(&atoms0)),
        span: CanonicalSpan0::from_raw(0, len_u16),
        full_chain_len: Some(len_u16),
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        ref_segments,
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(1.5),
        primary_accession: Some("2QLE_B".to_owned()),
        secondary_accession: Some("P42212".to_owned()),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    pvault_query::service::discovery::PrecomputedCluster3d::new(residues, resolved, atoms0)
}

pub(crate) fn make_dssp(
    states: Vec<pvault_core::types::SecondaryStructure>,
) -> pvault_3d::dssp::DsspAssignment {
    pvault_3d::dssp::DsspAssignment {
        states,
        helix_pct: 0.0,
        sheet_pct: 0.0,
        coil_pct: 0.0,
    }
}

pub(crate) fn make_backbone_atom(
    n: [f32; 3],
    ca: [f32; 3],
    c: [f32; 3],
    o: [f32; 3],
) -> pvault_3d::nerf::BackboneResidueAtoms {
    pvault_3d::nerf::BackboneResidueAtoms {
        n,
        ca,
        c,
        o,
        cb: [ca[0], ca[1], ca[2] + 1.5],
    }
}

pub(crate) fn make_surface_audit(
    disulfides: u16,
    metal_cys: u16,
) -> crate::dto::ChainSurfaceAuditDto {
    crate::dto::ChainSurfaceAuditDto {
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

pub(crate) fn make_projected_domain(
    acc: &str,
    secondary_acc: Option<&str>,
    template_seq: &str,
    construct_res: &[Residue],
    s1: u16,
    e1: u16,
) -> (
    crate::dto::ProjectedDomainTemplateDto,
    crate::structural_model::ProjectedDomain3d,
) {
    let t_res = parse_res(template_seq);
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); t_res.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&t_res, &angles);
    let mut frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&t_res, &atoms, None).expect("frame");
    frame.quality_q = vec![20; t_res.len()];
    let len_u16 = u16::try_from(t_res.len()).expect("u16");
    let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
        source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
            chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
        },
        structure_source: Some(pvault_core::types::StructureSource::WwPdb),
        license: None,
        chain_residues: t_res.clone(),
        ensemble: pvault_storage::p3d::StoredEnsemble3D {
            state0: frame,
            variant_deltas: Vec::new(),
        },
        states_3di: Some(pvault_3d::state3di::extract_3di_sequence(&atoms)),
        span: CanonicalSpan0::from_raw(0, len_u16),
        full_chain_len: Some(len_u16),
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(1.8),
        primary_accession: Some(acc.to_owned()),
        secondary_accession: secondary_acc.map(str::to_owned),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    let p3d = std::sync::Arc::new(pvault_query::service::discovery::PrecomputedCluster3d::new(
        t_res, resolved, atoms,
    ));
    let s0 = usize::from(s1 - 1);
    let e0 = usize::from(e1);
    let rmap = crate::structural_model::DomainResidueMap::contiguous(s0, e0);
    let local_slice = rmap.extract_residues(construct_res);
    let proj = crate::projection::AtomConstructProjection::build(&p3d, &local_slice);
    let span = ConstructSpan1::from_raw_1based(s1, e1).expect("span");
    let dto = crate::dto::ProjectedDomainTemplateDto {
        query_span: span,
        template_accession: acc.to_owned(),
        template_source: Some(pvault_core::types::StructureSource::WwPdb),
        identity_pct: 99,
        mapped_residues: u16::try_from(e0 - s0).unwrap_or(u16::MAX),
    };
    let topology = crate::structural_model::DomainTopologySpan::from_segments_0based(
        &[(s0, e0)],
        construct_res.len(),
    )
    .expect("topology");
    let domain_3d = crate::structural_model::ProjectedDomain3d {
        topology,
        residue_map: rmap,
        template: p3d,
        projection: proj,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        provenance_segments: vec![dto.clone()],
        per_res_hse: Vec::new(),
        max_sap_8a: 0.0,
        atom_topo_mask: pvault_core::types::FrameMask::from_vec(vec![false; len_u16 as usize]),
        fold_authority: crate::crop_3d::GlobularFoldAuthority::GlobularCompact,
    };
    (dto, domain_3d)
}

// ============================================================================
// Test-Only Convenience Builders & Migrated Shim Helpers (`Lane 9`)
// ============================================================================

impl crate::dto::ChainViabilityDto {
    #[must_use]
    pub(crate) fn cp(&self) -> &pvault_core::biophysics::CleavageMatureProfileDto {
        self.cleavage_profile
            .as_ref()
            .expect("cleavage_profile present on valid chain")
    }

    #[must_use]
    pub(crate) fn buf(&self) -> &pvault_core::biophysics::IsoelectricBufferAuditDto {
        self.buffer_audit
            .as_ref()
            .expect("buffer_audit present on valid chain")
    }

    #[must_use]
    pub(crate) fn crop(&self) -> &pvault_core::biophysics::SolubleCoreCropDto {
        self.soluble_core_crop
            .as_ref()
            .expect("soluble_core_crop present on valid chain")
    }
}

impl crate::dto::AuditPolicyContext {
    #[inline]
    #[must_use]
    pub(crate) const fn for_intent(intent: ConstructCompartmentIntent) -> Self {
        Self::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        )
    }
}

impl crate::chain_eval::frames::PreparedChainState {
    #[must_use]
    pub(crate) fn from_raw_short_peptide(chain: pvault_query::colabfold::ParsedFastaChain) -> Self {
        Self::ShortPeptide1d(Box::new(
            crate::chain_eval::frames::ValidPreparedChain::from_raw(chain),
        ))
    }

    #[must_use]
    pub(crate) fn short_circuited(
        chain: pvault_query::colabfold::ParsedFastaChain,
        reason: crate::chain_eval::ShortCircuitReason,
    ) -> Self {
        Self::ShortCircuited {
            expressed_chain: chain,
            reason,
        }
    }
}

impl crate::chain_eval::frames::TargetCoreView<'_> {
    #[inline]
    #[must_use]
    pub(crate) fn target_core_span(self) -> pvault_core::types::ConstructSpan1 {
        let (s0, e0) = self.bounds_0based();
        pvault_core::types::ConstructSpan1::from_raw_1based(
            u16::try_from(s0.saturating_add(1)).expect("s1 u16"),
            u16::try_from(e0).expect("e1 u16"),
        )
        .expect("non-empty target core span")
    }
}

impl crate::chain_eval::StructuredLiabilityMotif {
    pub(crate) fn from_parts(
        handle_tag: &str,
        name: &str,
        span: Option<pvault_core::types::ConstructSpan1>,
    ) -> Self {
        Self::from_parts_with_hits(handle_tag, name, span, usize::from(span.is_some()))
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_free_dithiol_cx2c(&self) -> bool {
        self.display.starts_with("@free_dithiol_cx2c")
    }
}

impl crate::chain_eval::ClassifiedNglycSite {
    #[must_use]
    pub(crate) fn high_occupancy_lumenal(span: pvault_core::types::ConstructSpan1) -> Self {
        let posterior = pvault_core::biophysics::fuse_nglyc_site_occupancy(
            pvault_core::biophysics::NglycBayesianInput {
                x_res: Residue::A,
                st_res: Residue::T,
                c_term_dist_aa: 100,
                steric_3d: pvault_core::biophysics::Nglyc3dStericEvidence::Unmodeled1d,
                p_lumenal: 1.0,
                cost_profile: pvault_core::biophysics::DecisionCostProfile::LowCostInfoHint,
            },
        );
        Self {
            span,
            tier: pvault_core::biophysics::NglycOccupancyTier::HighOccupancy,
            posterior,
            loop_sidedness_tier: pvault_core::biophysics::BayesianDecisionTier::ConfidentPositive,
            role: crate::chain_eval::NglycSiteRole::Standard,
        }
    }
}

impl Default for crate::chain_eval::ContextualMotifContext<'_> {
    fn default() -> Self {
        Self {
            construct_slice: pvault_core::types::PolypeptideSlice::full_length(&[]),
            intent: ConstructCompartmentIntent::Cytosolic,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            loop_sidedness_posteriors: &[],
            target_core_bounds: None,
            mature_span: None,
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            structural_model: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[],
            pdom_ig_spans: &[],
            pdom_v_set_spans: &[],
            pdom_c1_set_spans: &[],
            pdom_znf_spans: &[],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            ig_class: crate::chain_eval::IgBiologyClass::None,
        }
    }
}

impl Default for crate::chain_eval::ChainStructureStage3 {
    fn default() -> Self {
        Self {
            structural_model: crate::structural_model::ChainStructuralModel::default(),
            soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(
                pvault_core::types::PolypeptideSlice::full_length(&[]),
            ),
            crop_abstention_reason: None,
            final_pdom: crate::linkers_orthologs::PreDomakPdomResult::default(),
            pross_outcome: crate::chain_eval::RescueTrackOutcome::default(),
            serp_outcome: crate::chain_eval::RescueTrackOutcome::default(),
            rescue_meta: None,
            stage3_compartment_flags: crate::chain_eval::biology::CompartmentHintFlags::default(),
        }
    }
}

impl Default for crate::chain_eval::ResolvedClusterAnchor {
    fn default() -> Self {
        Self::UnmatchedOrphan {
            annotations: crate::linkers_orthologs::ChainVaultAnnotations::default(),
            clade_outcome: crate::chain_eval::CladeEvalOutcome::NoCluster,
        }
    }
}

impl crate::chain_eval::FitnessEvalOutcome {
    #[inline]
    #[must_use]
    pub(crate) fn scored_from_summary_with_anchor(
        summary: pvault_core::epistasis::ConstructFitnessSummary,
        reference: crate::chain_eval::ReferenceAnchor,
    ) -> Self {
        let fallback_cols = match summary.fitness_scope {
            Some(pvault_core::epistasis::FitnessScope::DomainScoped { scored_span, .. }) => {
                scored_span.len_u16()
            }
            _ => 0,
        };
        Self::scored_with_aligned_cols(summary, reference, fallback_cols)
    }

    #[inline]
    #[must_use]
    pub(crate) fn scored_from_summary(
        summary: pvault_core::epistasis::ConstructFitnessSummary,
    ) -> Self {
        let reference =
            if summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly) {
                crate::chain_eval::ReferenceAnchor::StructureTemplate {
                    template_acc: summary.reference_accession.clone(),
                }
            } else {
                crate::chain_eval::ReferenceAnchor::ExplicitClusterCentroid {
                    centroid_acc: summary.reference_accession.clone(),
                }
            };
        Self::scored_from_summary_with_anchor(summary, reference)
    }
}

impl crate::chain_eval::SurfaceCysEval {
    #[must_use]
    pub(crate) fn from_surface_audit_with_coverage(
        surf: Option<&crate::dto::ChainSurfaceAuditDto>,
        intent: ConstructCompartmentIntent,
        cofactors: &[crate::dto::CofactorAnnotationDto],
        interchain_disulfide_coverage: crate::chain_eval::InterchainDisulfideCoverage,
    ) -> Self {
        Self::from_surface_audit_with_context(
            surf,
            &crate::chain_eval::SurfaceCysEvalContext {
                intent,
                cofactors,
                interchain_disulfide_coverage,
                ig_class: crate::chain_eval::IgBiologyClass::None,
                copy_stoichiometry: crate::chain_eval::ChainCopyStoichiometry::SingleCopy,
                expressed_residues: &[],
                putative_lowres_conserved_disulfides: &[],
                active_slice_span: None,
                monomeric_exposed_cys_1based: &[],
                low_plddt_exposed_cys_1based: &[],
                ig_constant_spans: &[],
                unmodeled_secreted_cys_guard: crate::chain_eval::UnmodeledSecretedCysGuard::None,
            },
        )
    }

    #[must_use]
    pub(crate) fn from_surface_audit(
        surf: Option<&crate::dto::ChainSurfaceAuditDto>,
        intent: ConstructCompartmentIntent,
        cofactors: &[crate::dto::CofactorAnnotationDto],
    ) -> Self {
        Self::from_surface_audit_with_coverage(
            surf,
            intent,
            cofactors,
            crate::chain_eval::InterchainDisulfideCoverage::MonomerNotApplicable,
        )
    }
}

impl crate::surface_and_rescue::PrecomputedChainSpineCore {
    pub(crate) fn build(
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
    ) -> Self {
        let direct_holo = pre_resolved_3d.map(|p3d_ctx| {
            validate_holo_chain_cofactors(p3d_ctx, construct_slice.residues(), false)
        });
        Self::build_with_spec(crate::surface_and_rescue::SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d,
            afdb_disorder_track: None,
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            propagated_metal_cys_construct_indices: &[],
            vetted_cofactor_contacts: direct_holo.as_ref().map_or(
                crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
                |h| h.vetted_construct_contacts.as_ref(),
            ),
            vetted_primary_atom_contacts: direct_holo.as_ref().map_or(
                crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
                |h| h.vetted_primary_atom_contacts.as_ref(),
            ),
            direct_primary_verified_cofactors: direct_holo
                .as_ref()
                .map_or(&[][..], |h| h.direct_primary_verified_cofactors.as_slice()),
        })
    }
}

impl crate::surface_and_rescue::CompositeSurfaceAccumulator {
    pub(crate) fn finalize(self) -> crate::dto::ChainSurfaceAuditDto {
        self.finalize_with_single_meta(None)
    }
}

impl crate::linkers_orthologs::PdomFamilySummary {
    #[must_use]
    pub(crate) fn from_ig_counts(
        has_ig_domain: bool,
        has_non_ig_domain: bool,
        v_set_count: u8,
        c1_set_count: u8,
    ) -> Self {
        let mut s = Self::default();
        for _ in 0..v_set_count {
            s.record_family_name("V-set");
        }
        for _ in 0..c1_set_count {
            s.record_family_name("C1-set");
        }
        if has_ig_domain && v_set_count == 0 && c1_set_count == 0 {
            s.record_family_name("Ig");
        }
        if has_non_ig_domain {
            s.record_family_name("Pkinase");
        }
        s
    }
}

impl crate::variants::VariantProtectedCys<'static> {
    pub(crate) const NONE: Self = Self {
        ig_class: crate::chain_eval::IgBiologyClass::None,
        putative_lowres_conserved_disulfides: &[],
        monomeric_secreted_protected_cys: &[],
    };
}

impl crate::rescue::ColloidalChargeGuard {
    #[must_use]
    pub(crate) fn new(wt_slice: &[Residue], masked_cys: u16) -> Option<Self> {
        Self::new_in_frame(
            crate::rescue::ColloidalSliceFrame::full(wt_slice),
            masked_cys,
        )
    }

    pub(crate) fn try_accept_substitutions(&mut self, subs: &[(Residue, Residue)]) -> bool {
        let positioned: Vec<crate::rescue::PositionedSub> = subs
            .iter()
            .map(|&(wt, target)| crate::rescue::PositionedSub {
                pos_1based: None,
                wt,
                target,
            })
            .collect();
        self.try_accept_positioned_substitutions(&positioned)
    }
}

impl<F: Copy> crate::projection::AtomConstructProjection<F> {
    #[must_use]
    pub(crate) fn identity(len: usize) -> Self {
        Self::from_offset(len, len, 0, 0, len)
    }
}

impl crate::sibling_assembly::SequenceEquivalencePartition {
    #[must_use]
    pub(crate) fn from_parsed_chains(chains: &[pvault_query::colabfold::ParsedFastaChain]) -> Self {
        let keys: Vec<&[Residue]> = chains.iter().map(|c| c.residues.as_slice()).collect();
        Self::from_key_slices(&keys)
    }
}

impl crate::structural_model::DomainTopologySpan {
    #[inline]
    #[must_use]
    pub(crate) fn is_discontinuous(&self) -> bool {
        matches!(self, Self::Discontinuous(_))
    }

    #[inline]
    #[must_use]
    pub(crate) fn envelope(&self) -> pvault_core::types::ConstructSpan1 {
        match self {
            Self::Contiguous(sp) => *sp,
            Self::Discontinuous(segs) => {
                let first = segs[0];
                let last = segs[segs.len() - 1];
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    first.start_1based(),
                    last.end_1based(),
                )
                .unwrap_or(first)
            }
        }
    }
}

impl crate::structural_model::DomainResidueMap {
    #[inline]
    #[must_use]
    pub(crate) fn is_contiguous(&self) -> bool {
        self.segments().len() <= 1
    }
}

impl<'a> crate::chain_eval::Tm3dChainEvalCache<'a> {
    pub(crate) fn build(
        residues: &[Residue],
        tm_spans: &'a [pvault_core::biophysics::TopologySpanDto],
        spine: &'a crate::chain_eval::PrecomputedChainSpine,
    ) -> Self {
        Self::build_owned(residues, tm_spans.to_vec(), spine)
    }
}

impl<S: pvault_storage::backend::VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn evaluate_stage5_pdb_novelty(
        parsed_chains: &[pvault_query::colabfold::ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<
            &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        >,
    ) -> crate::multimer::PdbNoveltyEvaluation {
        let total_submitted_chains = parsed_chains.len().max(per_chain_hits.num_chains());
        let tax_opt = p3d_opt.and_then(|p| p.metadata().taxonomy().map(Arc::as_ref));
        Self::evaluate_stage5_pdb_novelty_with_chain_ids(
            parsed_chains,
            per_chain_hits,
            p3d_opt,
            tax_opt,
            None,
            total_submitted_chains,
        )
    }

    pub(crate) fn evaluate_optional_batch_and_dms(
        residues: crate::chain_eval::BatchDmsResidues<'_>,
        hoisted: Option<&pvault_core::epistasis::HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        vault_depth: VaultDepthClass,
        mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
        mpnn_handoff: Option<&mut crate::chain_eval::mpnn::PrimaryChainMpnnHandoff>,
    ) -> anyhow::Result<crate::chain_eval::BatchAndDmsEvalOutcome> {
        Self::evaluate_optional_batch_and_dms_with_cofactor_locks(
            residues,
            None,
            hoisted,
            primary_chain,
            query,
            vault_depth,
            crate::chain_eval::BatchDmsMpnnInput {
                models: mpnn_models,
                handoff: mpnn_handoff,
            },
        )
    }

    pub(crate) fn evaluate_cluster_3d_surface_and_crop_for_test(
        self,
        req: &crate::surface_and_rescue::Cluster3dConstructEvalRequest<'_>,
    ) -> (
        Option<crate::dto::ChainSurfaceAuditDto>,
        pvault_core::biophysics::SolubleCoreCropDto,
    ) {
        let construct_slice =
            self.resolve_cluster_construct_slice(req.cluster_id, req.construct_residues);
        let resolved_templates = self.resolve_primary_and_disorder_3d_templates(
            &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
                header: "",
                construct_slice,
                sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
                target_cid: Some(req.cluster_id),
                exact_member_anchor: None,
                structural_hits: &[],
                monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
            },
        );
        let Some(p3d_ctx_arc) = resolved_templates.primary_3d else {
            let spine_core = crate::surface_and_rescue::PrecomputedChainSpineCore::build_with_spec(
                crate::surface_and_rescue::SpineCoreBuildSpec {
                    construct_slice,
                    pre_resolved_3d: None,
                    afdb_disorder_track: None,
                    sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
                    propagated_metal_cys_construct_indices: &[],
                    vetted_cofactor_contacts:
                        crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
                    vetted_primary_atom_contacts:
                        crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
                    direct_primary_verified_cofactors: &[],
                },
            );
            return (None, spine_core.soluble_core_crop);
        };
        let seq_len = req.construct_residues.len();
        let has_sp = pvault_core::biophysics::has_construct_signal_peptide(
            construct_slice,
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
        );
        let (spine, admitted) = self.build_cluster_spine_and_admitted(
            req,
            construct_slice,
            p3d_ctx_arc,
            resolved_templates.afdb_disorder_track,
            has_sp,
        );
        let soluble_core_crop = spine.core.soluble_core_crop.clone();
        let resolved_3d_mask =
            crate::structural_model::ChainStructuralModel::compute_resolved_3d_mask(
                &admitted, seq_len,
            );
        let cleavage_opts = pvault_core::biophysics::CleavageEvalOptions {
            sp_override: spine.core.sp_override,
            ..pvault_core::biophysics::CleavageEvalOptions::default()
        };
        let cargo_cleavage_profile =
            pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
                construct_slice,
                req.intent,
                cleavage_opts,
            );
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::with_p3d_and_policy(
            self.0.structure_vault().cloned(),
            self.active_taxonomy_arc(),
            pvault_query::service::structure3d::AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let unified = self.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &crate::surface_and_rescue::UnifiedDomain3dEvalInput {
                construct_slice,
                intent: req.intent,
                include_rescue: false,
                vault_name: None,
                rescue_caps: (8, 4),
                spine: &spine,
                cargo_cleavage_profile: &cargo_cleavage_profile,
                cleavage_opts,
                active_crop: &soluble_core_crop,
                has_signal_peptide: has_sp,
                antibody_ig_v: crate::linkers_orthologs::has_imgt_v_domain_framework_triad(
                    req.construct_residues,
                ),
                topology_class: crate::rescue::classify_crop_tm_topology(
                    &soluble_core_crop,
                    spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d,
                ),
                labeled_domains: &[],
                pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
                resolved_3d_mask,
                single_track_fold_authority: None,
                suite: AuditSuiteRequest::StandardOnly,
            },
            &mut mpnn_cache,
        );
        (unified.structural_model.surface_audit, soluble_core_crop)
    }
}

pub(crate) fn validate_holo_chain_cofactors(
    holo_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
) -> crate::chain_eval::holo_propagate::ValidatedHoloCofactorResult {
    crate::chain_eval::holo_propagate::validate_holo_chain_cofactors_filtered(
        holo_ctx,
        None,
        construct_residues,
        is_propagated_template,
        crate::chain_eval::holo_propagate::HoloValidationFilter::default(),
        None,
    )
}

pub(crate) fn validate_holo_chain_cofactors_with_gsh_guard(
    holo_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
    gsh_guard: crate::chain_eval::holo_propagate::GshRedoxGuard,
) -> crate::chain_eval::holo_propagate::ValidatedHoloCofactorResult {
    crate::chain_eval::holo_propagate::validate_holo_chain_cofactors_filtered(
        holo_ctx,
        None,
        construct_residues,
        is_propagated_template,
        crate::chain_eval::holo_propagate::HoloValidationFilter {
            gsh_guard,
            ..crate::chain_eval::holo_propagate::HoloValidationFilter::default()
        },
        None,
    )
}

pub(crate) fn accept_propagated_holo_candidate(
    holo_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_primary_apo_exp: bool,
    seen_metal_pdb4s: &mut Vec<(pvault_core::types::CofactorCode, [u8; 4])>,
) -> Option<crate::chain_eval::holo_propagate::ValidatedHoloCofactorResult> {
    crate::chain_eval::holo_propagate::accept_propagated_holo_candidate_with_consensus(
        holo_ctx,
        None,
        construct_residues,
        is_primary_apo_exp,
        crate::chain_eval::holo_propagate::HoloValidationFilter::default(),
        None,
        seen_metal_pdb4s,
    )
}

pub(crate) fn corroborate_tm_spans_with_3d(
    residues: &[Residue],
    crop: &pvault_core::biophysics::SolubleCoreCropDto,
    has_signal_peptide: bool,
    primary: Option<crate::chain_eval::spine::Tm3dTemplateTrack<'_>>,
    afdb_fallback: Option<crate::chain_eval::spine::Tm3dTemplateTrack<'_>>,
) -> crate::chain_eval::spine::Tm3dCorroborationOutcome {
    let slabs = crate::chain_eval::spine::DualTrackMembraneSlabs3d::build(
        primary.map(|t| (t, None)),
        afdb_fallback.map(|t| (t, None)),
    );
    crate::chain_eval::spine::corroborate_tm_spans_with_cached_slabs(
        residues,
        crop,
        has_signal_peptide,
        &slabs,
        primary,
        afdb_fallback,
    )
}

pub(crate) fn collect_unscored_out_of_domain_positions(
    mature: crate::chain_eval::frames::TargetCoreView<'_>,
    parent_residues: &[Residue],
    scored_span: pvault_core::types::ConstructSpan1,
) -> Vec<ConstructPos1> {
    crate::chain_eval::partition_parent_mutations_by_scored_span(
        mature.residues(),
        mature.bounds_0based().0,
        parent_residues,
        scored_span,
        crate::chain_eval::InitiatorMet1Exemption::None,
    )
    .unscored_positions
}

pub(crate) fn compute_aligned_span_and_unaudited_segments(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
) -> (
    Option<pvault_core::types::ConstructSpan1>,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    crate::chain_eval::compute_aligned_span_and_unaudited_segments_with_topology(
        residues,
        mature_bounds,
        covered_intervals,
        None,
    )
}

pub(crate) fn compute_domain_cover_windows(
    cover: &[&pvault_query::reader::TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    crate::chain_eval::compute_domain_cover_topologies(cover, seq_len)
        .into_iter()
        .map(|(topo, map)| {
            if let Some(first) = map.segments().first()
                && let Some(last) = map.segments().last()
            {
                (first.construct_start0, last.construct_end0())
            } else {
                let env = topo.envelope();
                let s0 = usize::from(env.start_1based().saturating_sub(1)).min(seq_len);
                let e0 = usize::from(env.end_1based()).min(seq_len).max(s0);
                (s0, e0)
            }
        })
        .collect()
}

pub(crate) fn is_authoritative_ig_domain_chain(
    pdom_has_ig_domain: bool,
    domains: &[crate::dto::ConstructDomainSpanDto],
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    residues: &[Residue],
) -> bool {
    crate::linkers_orthologs::classify_ig_biology_class(
        &crate::linkers_orthologs::IgClassifyInput {
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::from_ig_counts(
                pdom_has_ig_domain,
                false,
                0,
                0,
            ),
            domains,
            matched_motifs,
            residues,
            annotation_cues: &[],
        },
    )
    .is_antibody_ig_v()
}

pub(crate) fn is_authoritative_ig_domain_chain_with_cues(
    pdom_has_ig_domain: bool,
    domains: &[crate::dto::ConstructDomainSpanDto],
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    residues: &[Residue],
    annotation_cues: &[Option<&str>],
) -> bool {
    crate::linkers_orthologs::classify_ig_biology_class(
        &crate::linkers_orthologs::IgClassifyInput {
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::from_ig_counts(
                pdom_has_ig_domain,
                false,
                0,
                0,
            ),
            domains,
            matched_motifs,
            residues,
            annotation_cues,
        },
    )
    .is_antibody_ig_v()
}

pub(crate) fn has_multimer_compartment_conflict(chains: &[ChainViabilityDto]) -> bool {
    let mut has_intracellular = false;
    let mut has_extracellular = false;
    for chain in chains {
        match crate::multimer::classify_chain_conflict_compartment(chain) {
            crate::multimer::ChainConflictCompartment::PureIntracellular => {
                has_intracellular = true;
            }
            crate::multimer::ChainConflictCompartment::PureExtracellular => {
                has_extracellular = true;
            }
            crate::multimer::ChainConflictCompartment::Abstain => {}
        }
    }
    has_intracellular && has_extracellular
}

pub(crate) fn synthesize_chain_variant_panel(
    raw_residues: &[Residue],
    chain: &ChainViabilityDto,
) -> Vec<crate::dto::SynthesizedConstructVariantDto> {
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return Vec::new();
    };
    let decision = crate::crop_3d::resolve_intent_crop_decision(
        crop,
        ConstructCompartmentIntent::Cytosolic,
        None,
        None,
    );
    crate::variants::synthesize_variant_panel(&crate::variants::VariantSynthesisContext {
        raw_residues,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: crop,
        crop_decision: &decision,
        surface_audit: chain.surface_audit.as_ref(),
        construct_rescue: chain.construct_rescue.as_ref(),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        protected_cys: crate::variants::VariantProtectedCys::default(),
    })
}

pub(crate) fn dedup_post_crop_against_raw(
    raw: &[crate::diagnostics::CheckEmission],
    full_post_crop: Vec<crate::diagnostics::CheckEmission>,
) -> crate::diagnostics::PostCropDedupResult {
    crate::diagnostics::dedup_post_crop_with_policy(
        raw,
        full_post_crop,
        crate::diagnostics::DedupAnchorPolicy::RequireAnchorForPerChain,
    )
}

pub(crate) const fn classify_disulfide_pair(
    res_i_1based: u16,
    res_j_1based: u16,
) -> crate::chain_eval::outcomes::DisulfideClass {
    crate::chain_eval::outcomes::classify_disulfide_pair_with_context(
        res_i_1based,
        res_j_1based,
        crate::chain_eval::outcomes::DisulfideRedoxContext::Standard,
    )
}

pub(crate) fn evaluate_cropped_cleavage_and_dssp_cap(
    raw_slice: pvault_core::types::PolypeptideSlice<'_>,
    cropped_poly: pvault_core::types::PolypeptideSlice<'_>,
    crop_bounds: (usize, usize),
    intent: ConstructCompartmentIntent,
    cleavage_and_refs: (
        pvault_core::biophysics::CleavageEvalOptions,
        Option<pvault_core::biophysics::BuiltInFusionTagHit>,
        Option<&[Residue]>,
    ),
    non_titratable_cys_masked: u16,
    dssp_boundary_ctx: Option<&mut crate::chain_eval::DsspChainBoundaryCtx<'_>>,
) -> (
    pvault_core::biophysics::CleavageMatureProfileDto,
    pvault_core::biophysics::TerminalBoundaryCapAuditDto,
) {
    crate::chain_eval::evaluate_cropped_cleavage_and_dssp_cap_with_precomputed(
        (raw_slice, cropped_poly, crop_bounds),
        intent,
        cleavage_and_refs,
        non_titratable_cys_masked,
        None,
        dssp_boundary_ctx,
    )
}

pub(crate) fn run_4layer_confirmed_3d_idr_for_test(
    seq: &[Residue],
    base_crop: &pvault_core::biophysics::SolubleCoreCropDto,
    p3d_ctx: pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &crate::projection::AtomConstructProjection,
) -> (
    pvault_core::biophysics::SolubleCoreCropDto,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    let mut spine = crate::chain_eval::PrecomputedChainSpine::empty_short_circuit(seq.len());
    spine.pre_resolved_3d = Some(Arc::new(p3d_ctx));
    spine.core = crate::surface_and_rescue::PrecomputedChainSpineCore {
        projection: Some(proj.clone()),
        ..crate::surface_and_rescue::PrecomputedChainSpineCore::empty_short_circuit()
    };
    let slice = pvault_core::types::PolypeptideSlice::full_length(seq);
    let cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        slice,
        ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::CleavageEvalOptions::default(),
    );
    let out =
        crate::crop_3d::resolve_4layer_3d_soluble_core_crop(&crate::crop_3d::FourLayerCropInput {
            construct_slice: slice,
            intent: ConstructCompartmentIntent::Cytosolic,
            requested_host: pvault_core::biophysics::ExpressionHost::Auto,
            taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
            topology_class: crate::chain_eval::ChainTopologyClass::Globular,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            has_signal_peptide: false,
            base_crop: base_crop.clone(),
            pre_abstention_reason: None,
            spine: &spine,
            admitted_domains: &[],
            clade_profile: None,
            aligned_query_cols: None,
            cargo_cleavage_profile: &cleavage,
        });
    let confirmed: Vec<pvault_core::types::ConstructSpan1> = out
        .crop
        .topology_spans
        .iter()
        .filter(|s| {
            s.kind == pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                && s.provenance
                    == Some(pvault_core::biophysics::DisorderSpanProvenance::Confirmed3d)
        })
        .map(|s| s.span)
        .collect();
    (out.crop, confirmed)
}
