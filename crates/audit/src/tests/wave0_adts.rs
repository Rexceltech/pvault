//! Wave 0 Internal ADT & Phase-Boundary Seam Regression Tests (`INV-W0-1` .. `INV-W0-6`).

use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, CladeAlignmentStats,
    CladeEvalOutcome, ExpressedPolypeptide, FitnessEvalOutcome, LinkerEvalOutcome, MatureCargoView,
    RescueTrackOutcome, ResolvedSignalPeptide, SurfaceCysEval,
};
use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::super::*;
use super::fixtures::*;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticSeverity,
    MembraneNTermTopology, SignalPeptideProvenance, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile,
};
use pvault_core::types::{CentroidCol1, EntropyBin, PolypeptideSlice, Residue, TopologyMode};
use pvault_query::reader::{VaultReader, ViolationSeverityTier};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

#[test]
fn wave0_frames_mature_cargo_view_cleavage_and_post_sp() {
    let empty: Vec<Residue> = Vec::new();
    let empty_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&empty));
    assert!(
        MatureCargoView::from_cleavage_profile(empty_exp, &CleavageMatureProfileDto::default())
            .is_none()
    );

    let tagged_str =
        "MGSSHHHHHHSSGENLYFQGMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let tagged = parse_res(tagged_str);
    let tagged_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&tagged));
    let cp_tagged = evaluate_cleavage_and_mature_profile(
        tagged_exp.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
    );
    let mature_tagged =
        MatureCargoView::from_cleavage_profile(tagged_exp, &cp_tagged).expect("tagged mature view");
    assert!(mature_tagged.is_tag_shifted());
    assert!(mature_tagged.expressed_span().start_1based() > 1);
    assert_eq!(mature_tagged.len(), usize::from(cp_tagged.mature_len));

    let untagged = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let untagged_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&untagged));
    let cp_untagged = evaluate_cleavage_and_mature_profile(
        untagged_exp.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
    );
    let mature_untagged = MatureCargoView::from_cleavage_profile(untagged_exp, &cp_untagged)
        .expect("untagged mature view");
    assert!(!mature_untagged.is_tag_shifted());
    assert_eq!(
        mature_untagged.post_sp_residues(ResolvedSignalPeptide::None),
        untagged.as_slice()
    );
    assert_eq!(
        mature_untagged.post_sp_residues(ResolvedSignalPeptide::SuppressedCytoplasmic {
            raw_cleavage_pos: cpos(18),
        }),
        untagged.as_slice(),
        "SuppressedCytoplasmic must never trim mature residues"
    );
    assert_eq!(
        mature_untagged.post_sp_residues(ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(18),
            provenance: SignalPeptideProvenance::Predicted,
        }),
        &untagged[18..],
        "Active SP must trim up to cleavage_pos"
    );

    let mut zero_len_cp = cp_untagged;
    zero_len_cp.mature_len = 0;
    zero_len_cp.mature_span = None;
    let cys_rich = parse_res("MCCCENLYFQGCCCAAACCC");
    let cys_rich_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&cys_rich));
    let empty_view = MatureCargoView::from_cleavage_profile(cys_rich_exp, &zero_len_cp);
    assert!(empty_view.is_none());
    assert_eq!(
        crate::chain_eval::count_post_sp_mature_cysteines(
            empty_view,
            ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
        ),
        0,
        "mature_len == 0 / mature_span == None must yield 0 post-SP mature cysteines (never raw fallback)"
    );
}

#[test]
fn wave0_biology_sp_provenance_parity_predicted_curated_and_cropped() -> anyhow::Result<()> {
    // Predicted-negative chain on uncurated vault must preserve `Some(Predicted)` wire provenance
    // (`INV-SP-VONHEIJNE86-CURATED-1`), while `SuppressedCytoplasmic` yields `None`.
    let (_tmp, svc) = build_uncurated_gpx1_vault()?;
    let plain_fasta = ">NON_SP\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let rep_plain = svc.audit_construct(&ConstructAuditQuery::new(plain_fasta))?;
    assert!(!rep_plain.chains[0].has_signal_peptide);
    assert_eq!(
        rep_plain.chains[0].signal_peptide_provenance,
        Some(SignalPeptideProvenance::Predicted),
        "Predicted-negative chain on uncurated vault must retain Some(Predicted) provenance"
    );

    let gpx_fasta = format!(">GPX1_HUMAN\n{GPX1_LIKE_SEQ}");
    let rep_gpx = svc.audit_construct(&ConstructAuditQuery::new(&gpx_fasta))?;
    assert!(!rep_gpx.chains[0].has_signal_peptide);
    assert_eq!(
        rep_gpx.chains[0].signal_peptide_provenance, None,
        "SuppressedCytoplasmic must emit None provenance"
    );

    // Absent(Curated) and cropped-off Active SP preserve their provenance cleanly.
    let cur_neg =
        ResolvedSignalPeptide::from_raw_flags(false, None, Some(SignalPeptideProvenance::Curated));
    assert_eq!(
        cur_neg,
        ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Curated)
    );
    assert_eq!(cur_neg.provenance(), Some(SignalPeptideProvenance::Curated));
    let cropped_off = ResolvedSignalPeptide::Active {
        cleavage_pos: cpos(18),
        provenance: SignalPeptideProvenance::Predicted,
    }
    .for_cropped_span(cspan(19, 100));
    assert_eq!(
        cropped_off,
        ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted)
    );
    assert_eq!(
        cropped_off.provenance(),
        Some(SignalPeptideProvenance::Predicted)
    );
    Ok(())
}

struct Wave0DiagFixture<'a> {
    chain: &'a ChainViabilityDto,
    vault_name: Option<&'a str>,
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    post_sp_cys_count: u16,
    clade_outcome: &'a CladeEvalOutcome,
    pross_outcome: &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    surface_cys_eval: &'a SurfaceCysEval,
    linker_eval: &'a LinkerEvalOutcome,
}

fn run_wave0_diags(f: &Wave0DiagFixture<'_>) -> Vec<ConstructDiagnosticItemDto> {
    run_wave0_diags_with_fitness(f, &FitnessEvalOutcome::NotApplicable)
}

fn run_wave0_diags_with_fitness(
    f: &Wave0DiagFixture<'_>,
    fitness_outcome: &FitnessEvalOutcome,
) -> Vec<ConstructDiagnosticItemDto> {
    emit_slice_diagnostics(&AuditedSlice {
        chain: f.chain,
        vault_name: f.vault_name,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            f.intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: f.biology,
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: f.post_sp_cys_count,
        clade_outcome: f.clade_outcome,
        fitness_outcome,
        pross_outcome: f.pross_outcome,
        serp_outcome: f.serp_outcome,
        surface_cys_eval: f.surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: f.linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

const GPX1_LIKE_SEQ: &str = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";

fn build_uncurated_gpx1_vault()
-> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
    let gpx1_res = parse_res(GPX1_LIKE_SEQ);
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("uncurated_gpx1.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let member_seq: Vec<Residue> = gpx1_res
        .iter()
        .map(|&r| if r == Residue::U { Residue::X } else { r })
        .collect();
    let len_u16 = u16::try_from(member_seq.len()).expect("len");
    writer.add_cluster(IngestCluster {
        family_accession: "PF00255".to_owned(),
        family_id_name: "GSHPx".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; member_seq.len()],
        centroid: member_seq,
        members: vec![IngestMember::centroid(
            "GPX1_HUMAN".to_owned(),
            "Glutathione peroxidase 1 [SUBCELL=Cytoplasm]".to_owned(),
            None,
            len_u16,
        )],
    })?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    Ok((tmp, VaultService::new(reader)))
}

#[test]
fn wave0_biology_upstream_suppressed_cytoplasmic_sp_prevents_crop_and_variants()
-> anyhow::Result<()> {
    // GPX1-like cytoplasmic sequence whose poly-Ala/Leu N-terminus triggers 1D von Heijne SP
    // prediction on uncurated vaults (`INV-1B-5`, `INV-W0-2`).
    let gpx1_res = parse_res(GPX1_LIKE_SEQ);
    let raw_1d_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&gpx1_res));
    assert!(
        raw_1d_crop.signal_peptide_cleavage_pos.is_some(),
        "Precondition: raw 1D von Heijne predictor must detect a false-positive SP on GPX1-like N-terminus"
    );

    let (_tmp, svc) = build_uncurated_gpx1_vault()?;

    // 1. Native cytoplasmic GPX1 under Cytosolic intent: upstream `SuppressedCytoplasmic` must
    //    clear has_signal_peptide, cleavage_pos, soluble_core_crop SP trim, and warning!
    let native_fasta = format!(">GPX1_HUMAN\n{GPX1_LIKE_SEQ}");
    let mut q_native = ConstructAuditQuery::new(&native_fasta);
    q_native.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_native = svc.audit_construct(&q_native)?;
    let ch_native = &rep_native.chains[0];
    assert!(!ch_native.has_signal_peptide);
    assert_eq!(ch_native.signal_peptide_cleavage_pos, None);
    assert!(
        ch_native
            .soluble_core_crop
            .as_ref()
            .is_none_or(|c| c.signal_peptide_cleavage_pos.is_none())
    );
    assert!(
        ch_native
            .soluble_core_crop
            .as_ref()
            .is_none_or(|c| c.recommended_span.is_none_or(|sp| sp.start_1based() == 1)),
        "SuppressedCytoplasmic must NOT crop N-term 1..18: {:?}",
        ch_native.soluble_core_crop
    );
    assert!(
        !rep_native
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
    );
    assert!(
        rep_native
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS")
    );
    assert!(
        !ch_native
            .recommended_variants
            .iter()
            .any(|v| v.variant_id == "soluble_core_crop"),
        "SuppressedCytoplasmic must NOT recommend an SP-trim soluble_core_crop variant: {:?}",
        ch_native.recommended_variants
    );

    // 2. Exogenous SP fused ahead of the same cytosolic core must NOT be suppressed.
    let exog_fasta = format!(">SP_GPX1\nMRSLLILVLCFLPLAALG{GPX1_LIKE_SEQ}");
    let mut q_exog = ConstructAuditQuery::new(&exog_fasta);
    q_exog.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_exog = svc.audit_construct(&q_exog)?;
    assert!(
        rep_exog.chains[0].has_signal_peptide
            && rep_exog.chains[0].signal_peptide_cleavage_pos.is_some(),
        "Exogenous SP fused onto GPX1 must remain active"
    );
    assert!(
        rep_exog
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "Exogenous SP fused onto GPX1 must emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    Ok(())
}

#[test]
fn wave0_biology_topology_and_antibody_ig_v_single_authority() {
    let classify_basic = |tm_helices, has_omp_beta_barrel_pdom, compartment_hints: &[String]| {
        ChainTopologyClass::classify(&crate::chain_eval::biology::ChainTopologyClassifyInput {
            tm_helices,
            coiled_coils: 0,
            residues: &[],
            has_omp_beta_barrel_pdom,
            compartment_hints,
        })
    };
    assert_eq!(classify_basic(0, false, &[]), ChainTopologyClass::Globular);
    assert_eq!(
        classify_basic(1, false, &[]),
        ChainTopologyClass::SinglePassTm
    );
    assert_eq!(
        classify_basic(7, false, &[]),
        ChainTopologyClass::MultiPassTm
    );
    assert_eq!(
        classify_basic(0, true, &[]),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
    assert_eq!(
        classify_basic(0, false, &["cell_outer_membrane".to_owned()]),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );

    let gpx1_res = parse_res(GPX1_LIKE_SEQ);
    let mut ig_chain = make_minimal_chain_dto(&gpx1_res);
    ig_chain.backup_orthologs = vec![OrthologBackupDto {
        seq_id: 1,
        accession: "ORTH_IG".to_owned(),
        taxon_label: "Homo sapiens".to_owned(),
        seq_len: 120,
        pct_id_to_centroid: 90,
        pct_id_to_query: Some(85),
        tm_helices: 0,
        gravy: -0.3,
        cys_count: 2,
        aliphatic_index: 70.0,
        sequence: Some("A".repeat(120)),
    }];
    let clade = CladeEvalOutcome::NoCluster;
    let pross_off = RescueTrackOutcome::NotRequested;
    let serp_off = RescueTrackOutcome::NotRequested;
    let surf_skip = SurfaceCysEval::Skipped;
    let lnk_unann = LinkerEvalOutcome::Unannotated;
    let ig_diags = run_wave0_diags(&Wave0DiagFixture {
        chain: &ig_chain,
        vault_name: None,
        intent: ConstructCompartmentIntent::Secreted,
        biology: ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: ResolvedSignalPeptide::None,
            ig_class: crate::chain_eval::IgBiologyClass::Vhh,
        },
        post_sp_cys_count: 2,
        clade_outcome: &clade,
        pross_outcome: &pross_off,
        serp_outcome: &serp_off,
        surface_cys_eval: &surf_skip,
        linker_eval: &lnk_unann,
    });
    assert!(
        !ig_diags
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE"),
        "antibody_ig_v == true must veto backup ortholog diagnostics via single-authority ChainBiologyClass"
    );
}

#[test]
fn wave0_outcomes_clade_unaligned_mismatch_never_carries_violations() {
    let fake_violation = ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(12).expect("12"),
        query_pos_1based: Some(cpos(12)),
        conserved_residue: "H".to_owned(),
        actual_residue: Some("A".to_owned()),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.05,
        clade_occupancy: 0.99,
        in_cofactor_contact: true,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };

    // UnalignedMismatch (< 15% identity or NaN) discards violations at construction time.
    for (aligned_cols, aligned_pct_id) in [(18usize, 8.2_f32), (0, 99.0), (40, f32::NAN)] {
        let outcome = CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols,
                aligned_pct_id,
                cluster_homologs: 50,
                aligned_homologs: 50,
                aligned_neff: 30.0,
            },
            vec![fake_violation.clone()],
        );
        assert!(matches!(
            outcome,
            CladeEvalOutcome::UnalignedMismatch { .. }
        ));
        assert!(outcome.violations().is_empty());
    }

    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch = make_minimal_chain_dto(&seq);
    ch.violations = vec![fake_violation];
    let pross_off = RescueTrackOutcome::NotRequested;
    let serp_off = RescueTrackOutcome::NotRequested;
    let surf_skip = SurfaceCysEval::Skipped;
    let lnk_unann = LinkerEvalOutcome::Unannotated;
    let unaligned = CladeEvalOutcome::UnalignedMismatch {
        aligned_cols: 12,
        aligned_pct_id: 9.4,
    };
    let d_unaligned = run_wave0_diags(&Wave0DiagFixture {
        chain: &ch,
        vault_name: Some("sprot2503"),
        intent: ConstructCompartmentIntent::Cytosolic,
        biology: ChainBiologyClass::default(),
        post_sp_cys_count: 0,
        clade_outcome: &unaligned,
        pross_outcome: &pross_off,
        serp_outcome: &serp_off,
        surface_cys_eval: &surf_skip,
        linker_eval: &lnk_unann,
    });
    assert!(
        !d_unaligned
            .iter()
            .any(|d| d.code.as_str() == "ULTRACONSERVED_VIOLATION")
    );
    assert!(
        d_unaligned
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED")
    );
}

#[test]
fn wave0_outcomes_cropped_low_diversity_preserves_reconciled_cluster_homologs() {
    let fake_violation = ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(12).expect("12"),
        query_pos_1based: Some(cpos(12)),
        conserved_residue: "H".to_owned(),
        actual_residue: Some("A".to_owned()),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.05,
        clade_occupancy: 0.99,
        in_cofactor_contact: true,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };
    // Multi-sequence identical-clade (aligned_homologs >= 2, neff <= 1.5): preserves violations
    // while forcing fitness abstention, reconciles vault homolog count on Evaluated, and carries
    // that reconciled cluster_homologs across the CroppedCore downgrade to ShallowClade.
    let mut low_div_viol = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 40,
            aligned_pct_id: 97.5,
            cluster_homologs: 3,
            aligned_homologs: 3,
            aligned_neff: 1.0,
        },
        vec![fake_violation],
    );
    let reconciled_fit = low_div_viol.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable);
    low_div_viol.reconcile_vault_homolog_count(23);
    assert!(matches!(
        low_div_viol,
        CladeEvalOutcome::Audited {
            cluster_homologs: 23,
            aligned_homologs: 3,
            ..
        }
    ));
    assert!(matches!(
        reconciled_fit,
        FitnessEvalOutcome::AbstainedShallowClade { .. }
    ));
    assert_eq!(low_div_viol.violations().len(), 1);
    assert!(matches!(
        low_div_viol.for_cropped_span(cspan(20, 40)),
        CladeEvalOutcome::ShallowClade {
            cluster_homologs: 23,
            aligned_homologs: 3,
            ..
        }
    ));
}

#[test]
fn wave0_outcomes_shallow_homolog_reconciliation_and_low_coverage_fitness() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch = make_minimal_chain_dto(&seq);
    let pross_off = RescueTrackOutcome::NotRequested;
    let serp_off = RescueTrackOutcome::NotRequested;
    let surf_skip = SurfaceCysEval::Skipped;
    let lnk_unann = LinkerEvalOutcome::Unannotated;

    // 1. INS_A multi-cluster singleton reconciliation: 23 matched vault homologs vs 1 aligned homolog.
    let mut shallow = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 21,
            aligned_pct_id: 100.0,
            cluster_homologs: 1,
            aligned_homologs: 1,
            aligned_neff: 1.0,
        },
        Vec::new(),
    );
    let shallow_fit = shallow.reconcile_msa_fitness(FitnessEvalOutcome::AbstainedShallowClade {
        neff: 1.0,
        aligned_pct_id: 100.0,
        reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
    });
    shallow.reconcile_vault_homolog_count(23);
    let d_shallow = run_wave0_diags_with_fitness(
        &Wave0DiagFixture {
            chain: &ch,
            vault_name: Some("uniref30_2601"),
            intent: ConstructCompartmentIntent::Cytosolic,
            biology: ChainBiologyClass::default(),
            post_sp_cys_count: 0,
            clade_outcome: &shallow,
            pross_outcome: &pross_off,
            serp_outcome: &serp_off,
            surface_cys_eval: &surf_skip,
            linker_eval: &lnk_unann,
        },
        &shallow_fit,
    );
    let skip_msg = &d_shallow
        .iter()
        .find(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED")
        .expect("CLADE_CONSERVATION_SKIPPED")
        .message;
    assert!(
        skip_msg.contains("1 aligned homolog(s)")
            && skip_msg.contains("aligned Neff = 1.0")
            && skip_msg.contains("23 matched cluster/vault homolog(s)"),
        "ShallowClade must distinguish primary aligned homologs from vault/cluster homologs: {skip_msg}"
    );
    assert!(
        d_shallow
            .iter()
            .any(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
    );

    // 2. FitnessEvalOutcome::AbstainedLowCoverage renders cleanly.
    let low_cov = CladeEvalOutcome::Audited {
        cluster_homologs: 40,
        aligned_homologs: 40,
        neff: 25.0,
        aligned_pct_id: 95.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        violations: Vec::new(),
    };
    let low_cov_fit = FitnessEvalOutcome::AbstainedLowCoverage {
        aligned_cov_pct: 42.5,
        reference: crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("P04637".to_owned()),
        },
    };
    let d_low_cov = run_wave0_diags_with_fitness(
        &Wave0DiagFixture {
            chain: &ch,
            vault_name: Some("sprot2503"),
            intent: ConstructCompartmentIntent::Cytosolic,
            biology: ChainBiologyClass::default(),
            post_sp_cys_count: 0,
            clade_outcome: &low_cov,
            pross_outcome: &pross_off,
            serp_outcome: &serp_off,
            surface_cys_eval: &surf_skip,
            linker_eval: &lnk_unann,
        },
        &low_cov_fit,
    );
    let cov_msg = &d_low_cov
        .iter()
        .find(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
        .expect("EPISTASIS_FITNESS_SKIPPED for low coverage")
        .message;
    assert!(cov_msg.contains("42.5%") && cov_msg.contains("P04637"));
}

#[test]
fn wave0_outcomes_linker_filtered_out_and_rescue_nonempty_invariants() {
    let domains_gap15 = vec![
        ConstructDomainSpanDto {
            span: cspan(36, 58),
            source: ConstructDomainSource::PfamPdom,
            label: "DomB".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(5, 20),
            source: ConstructDomainSource::PfamPdom,
            label: "DomA".to_owned(),
        },
    ];
    let linker_filtered = LinkerEvalOutcome::from_domains_and_linkers(&domains_gap15, Vec::new());
    assert!(matches!(
        linker_filtered,
        LinkerEvalOutcome::FilteredOut {
            domain_count: 2,
            max_gap_aa: 15
        }
    ));
    let domains_adj = vec![
        ConstructDomainSpanDto {
            span: cspan(5, 20),
            source: ConstructDomainSource::PfamPdom,
            label: "DomA".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(23, 50),
            source: ConstructDomainSource::PfamPdom,
            label: "DomB".to_owned(),
        },
    ];
    assert!(matches!(
        LinkerEvalOutcome::from_domains_and_linkers(&domains_adj, Vec::new()),
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count: 2 }
    ));
    // Nested/encompassing overlapping domains [1..=200, 10..=50, 80..=150] have 0 true union gap.
    let domains_nested = vec![
        ConstructDomainSpanDto {
            span: cspan(80, 150),
            source: ConstructDomainSource::PfamPdom,
            label: "InnerB".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(1, 200),
            source: ConstructDomainSource::PfamPdom,
            label: "Outer".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(10, 50),
            source: ConstructDomainSource::PfamPdom,
            label: "InnerA".to_owned(),
        },
    ];
    assert!(matches!(
        LinkerEvalOutcome::from_domains_and_linkers(&domains_nested, Vec::new()),
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count: 3 }
    ));

    let pross_empty: RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention> =
        RescueTrackOutcome::from_proposals(Vec::new());
    let serp_empty: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention> =
        RescueTrackOutcome::from_proposals(Vec::new());
    assert_eq!(pross_empty, RescueTrackOutcome::NoneNeeded);
    assert_eq!(serp_empty, RescueTrackOutcome::NoneNeeded);
}

#[test]
fn wave0_outcomes_surface_cys_suppressed_count_and_diagnostics_rendering() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch = make_minimal_chain_dto(&seq);

    // ADRB2 Membrane intent with 3 exposed free Cys -> SurfaceCysEval suppresses them and
    // SURFACE_3D_AND_CYS_PASS reports exact suppressed count (never hardcoding "0 exposed free Cys").
    ch.surface_audit = Some(ChainSurfaceAuditDto {
        exposed_free_cysteines: [10u16, 25, 40]
            .into_iter()
            .map(|pos| pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(pos),
                hse_up: 4,
                coord_8a: 6,
            })
            .collect(),
        exposed_free_cysteines_total_count: 3,
        disulfide_pairs_total_count: 2,
        buried_free_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let surf_mem = SurfaceCysEval::from_surface_audit(
        ch.surface_audit.as_ref(),
        ConstructCompartmentIntent::Membrane,
        &[],
    );
    assert!(matches!(
        &surf_mem,
        SurfaceCysEval::Audited {
            actionable_exposed_free_cys,
            suppressed_exposed_free_cys_count: 3,
            ..
        } if actionable_exposed_free_cys.is_empty()
    ));

    let linker_filtered = LinkerEvalOutcome::FilteredOut {
        domain_count: 2,
        max_gap_aa: 15,
    };
    let pross_empty = RescueTrackOutcome::NoneNeeded;
    let serp_empty = RescueTrackOutcome::NoneNeeded;
    let clade = CladeEvalOutcome::NoCluster;
    let diags = run_wave0_diags(&Wave0DiagFixture {
        chain: &ch,
        vault_name: None,
        intent: ConstructCompartmentIntent::Membrane,
        biology: ChainBiologyClass::default(),
        post_sp_cys_count: 8,
        clade_outcome: &clade,
        pross_outcome: &pross_empty,
        serp_outcome: &serp_empty,
        surface_cys_eval: &surf_mem,
        linker_eval: &linker_filtered,
    });
    let pass_msg = &diags
        .iter()
        .find(|d| d.code.as_str() == "SURFACE_3D_AND_CYS_PASS")
        .expect("SURFACE_3D_AND_CYS_PASS")
        .message;
    assert!(
        pass_msg.contains(
            "0 actionable exposed free Cys; 3 membrane/intent-suppressed exposed free Cys"
        ) && !pass_msg.contains("(0 exposed free Cys,"),
        "ADRB2 Membrane PASS must report suppressed Cys count truthfully: {pass_msg}"
    );
    let linker_msg = &diags
        .iter()
        .find(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("INTER_DOMAIN_LINKER_SKIPPED")
        .message;
    assert!(
        linker_msg.contains("max inter-domain gap = 15 aa")
            && !linker_msg.contains("no inter-domain linker gap >= 4 aa"),
        "FilteredOut linker diagnostic must not falsely claim gap < 4 aa: {linker_msg}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "PROSS_SERP_RESCUE_NONE_NEEDED"
                && d.severity == ConstructDiagnosticSeverity::Pass),
        "(NoneNeeded, NoneNeeded) must emit PROSS_SERP_RESCUE_NONE_NEEDED"
    );
}
