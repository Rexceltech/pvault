//! Regression & invariant tests for Wave 2 PR 4 (`wave2-pr4-template-disulfide-hygiene`):
//! 1. Unified `.p3d` template resolver (`INV-TEMPLATE-UNIFIED-RESOLVER-1`): raw + SP-mature
//!    `BySeqHash` probing, resolution-preferring `UniqueSeqCandidateBuffer` dedup, and all-class
//!    distinct-`P3dChainId` rank-0 short-circuiting.
//! 2. Conservative low-res / homolog conserved disulfide guard (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`):
//!    deep-clade & `PF07686`/`PF07654` suppression of `EXPOSED_FREE_CYSTEINE_3D`, `Info:
//!    PUTATIVE_CONSERVED_DISULFIDE_LOWRES`, zero covalent fabrication, `ChainStructuralModel`
//!    rebasing, handshake-lemma parity, `>= 17` exposed-Cys non-truncation, and high-res/shallow abstention.
//! 3. Wet-lab hygiene fixes:
//!    - #2a: `IgG1` `H1L1` `cys_scrubbed` hinge-Cys exclusion + Coherence Rule 32 (`COH-HINGE-CYS-SCRUB-1`),
//!    - #2b: N-degron-aware `MISSING_INITIATOR_MET` remediation across all 13 Varshavsky Arg/N-degron
//!      residues + `Pro` + eukaryotic `Gly` + Coherence Rule 33 (`COH-MISSING-MET-SUMO-1`),
//!    - Non-canonical HRV-3C (`LEVLFQ|AP` & `LEVLFQ|P`) blocked protease diagnostics across cassettes
//!      and large built-in fusions (`INV-HRV3C-NONCANONICAL-P1P2-BLOCK-5`).

use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass,
    CladeEvalOutcome, CropDecision, DomainCompleteness, FitnessEvalOutcome, IgBiologyClass,
    InterchainDisulfideCoverage, LinkerEvalOutcome, ResolvedSignalPeptide, SurfaceCysEval,
    SurfaceCysEvalContext,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, ChainDiagnosticsInput, OneDDiagnosticsContext,
    OrthologComplexContext, build_single_chain_diagnostics,
};
use crate::dto::{
    AuditChecksSummaryDto, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext,
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto, ConstructNoveltyStatus,
    SynthesizedConstructVariantDto, VariantMutationDto,
};
use crate::linkers_orthologs::LabeledDomainSpan;
use crate::projection::AtomConstructProjection;
use crate::structural_model::ChainStructuralModel;
use crate::surface_and_rescue::{
    MsaAtomConservationCtx, PutativeConservedDisulfidePair, PutativeLowResDisulfideInput,
    detect_putative_lowres_conserved_disulfides,
};
use crate::terminal_arch::TerminalArchitecture;
use crate::variants::{
    VariantProtectedCys, VariantSynthesisContext, synthesize_variant_panel_with_protected_cys,
};
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::{CysRedoxState, ExposedFreeCysDto, ResidueSpatialHotspot};
use pvault_core::biophysics::{
    CleavageEvalOptions, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    ExpressionHost, MembraneNTermTopology, SolubleCoreCropDto,
    evaluate_cleavage_and_mature_profile, evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CentroidCol0, ConstructPos1, ConstructSpan1, FrameMaskRef, LogoResidueCount, P3dChainId,
    PolypeptideSlice, RawP3dChainEntry, Residue, SequenceTermini, StructureSource,
};
use pvault_query::reader::{CladeConservationProfile, ColumnConservationStats, FoldabilityTier};
use pvault_query::service::colabfold::template_resolver::{
    SeqHashProbePolicy, UniqueSeqCandidateBuffer,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::p3d::{
    EnsembleResolutionSource, P3dSourceFilter, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
};
use std::collections::BTreeMap;

fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("valid 1-based pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid 1-based span")
}

fn make_chain_dto(chain_id: u32, header: &str, seq: &[Residue]) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len: seq.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: None,
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: None,
        gravy: None,
        cys_count: u16::try_from(seq.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(0),
        aliphatic_index: None,
        net_charge_ph74: None,
        protein_sol_score: None,
        primary_template: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: None,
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

fn make_minimal_report(
    chain: ChainViabilityDto,
    issues: Vec<AuditIssueDto>,
    host: ExpressionHost,
) -> ConstructAuditReportDto {
    ConstructAuditReportDto {
        vault: Some("sprot2503".to_owned()),
        status: ConstructPreFlightStatus::Warning,
        intent: ConstructCompartmentIntent::Cytosolic,
        host,
        novelty_status: ConstructNoveltyStatus::NovelMonomer,
        chains: vec![chain],
        issues,
        checks: AuditChecksSummaryDto::default(),
        ..ConstructAuditReportDto::default()
    }
}

fn empty_crop() -> SolubleCoreCropDto {
    SolubleCoreCropDto {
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

fn make_clade_profile(
    len: usize,
    neff: f32,
    conserved_cys_indices: &[usize],
    non_gap_count: u32,
) -> (CladeConservationProfile, Vec<Option<CentroidCol0>>) {
    let mut columns = Vec::with_capacity(len);
    let mut aligned = Vec::with_capacity(len);
    for i in 0..len {
        let mut aa_frequencies = [0.0f32; 20];
        let (dom, entropy) = if conserved_cys_indices.contains(&i) {
            aa_frequencies[Residue::C.as_usize()] = 0.98;
            aa_frequencies[Residue::S.as_usize()] = 0.02;
            (Residue::C, 0.14)
        } else {
            aa_frequencies[Residue::A.as_usize()] = 0.25;
            aa_frequencies[Residue::S.as_usize()] = 0.25;
            aa_frequencies[Residue::G.as_usize()] = 0.25;
            aa_frequencies[Residue::D.as_usize()] = 0.25;
            (Residue::A, 2.0)
        };
        columns.push(ColumnConservationStats {
            col_idx: CentroidCol0::new(u16::try_from(i).expect("col")).expect("valid col"),
            dominant_residue: dom,
            non_gap_count,
            occupancy: 0.95,
            shannon_entropy_bits: entropy,
            smoothed_entropy_bits: entropy,
            info_content_bits: 4.32 - entropy,
            top_residues: [LogoResidueCount {
                residue: dom,
                count: non_gap_count,
            }; 4],
            aa_frequencies,
            dms_delta_e: [0.0; 20],
        });
        aligned.push(CentroidCol0::new(u16::try_from(i).expect("col")));
    }
    let centroid_residues: Vec<Residue> = columns.iter().map(|c| c.dominant_residue).collect();
    (
        CladeConservationProfile {
            cluster_id: pvault_core::types::ClusterId::new(1).expect("cid"),
            matched_seq_count: non_gap_count,
            total_cluster_seqs: non_gap_count,
            neff,
            neff_per_sqrt_len: neff / (len.max(1) as f32).sqrt(),
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues,
            columns,
        },
        aligned,
    )
}

fn make_synthetic_p3d_with_two_cys_at_distance(
    len: usize,
    cys_i: usize,
    cys_j: usize,
    ca_dist_a: f32,
    resolution_angstroms: Option<f32>,
    template_residues: Vec<Residue>,
) -> PrecomputedCluster3d {
    use core::f32::consts::PI;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); len];
    let mut atoms0: Vec<BackboneResidueAtoms> =
        synthesize_ideal_backbone(&template_residues, &angles);
    // Position Cys_i at origin and Cys_j at `(ca_dist_a, 0, 0)` with divergent Cβ (> 6.5 Å) so we
    // explicitly verify the Cα–Cα <= 7.5 Å branch without triggering strict covalent S-S (< 6.5 Å).
    atoms0[cys_i].ca = [0.0, 0.0, 0.0];
    atoms0[cys_i].n = [-1.45, 0.0, 0.0];
    atoms0[cys_i].c = [0.5, 1.4, 0.0];
    atoms0[cys_i].cb = [0.0, -1.5, -1.0];

    atoms0[cys_j].ca = [ca_dist_a, 0.0, 0.0];
    atoms0[cys_j].n = [ca_dist_a + 1.45, 0.0, 0.0];
    atoms0[cys_j].c = [ca_dist_a - 0.5, 1.4, 0.0];
    atoms0[cys_j].cb = [ca_dist_a, 1.5, 1.0];

    let state0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&template_residues, &atoms0, None)
            .expect("valid state0");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(1).expect("cid"),
        },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: template_residues.clone(),
        ensemble: StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: None,
        full_chain_len: Some(u16::try_from(len).expect("len")),
        termini: SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: None,
        resolution_angstroms,
        primary_accession: Some("7CZQ_K".to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    PrecomputedCluster3d {
        rep_residues: template_residues,
        resolved_3d,
        atoms0,
    }
}

fn make_per_res_spots(
    len: usize,
    exposed_cys: &[usize],
    buried_cys: &[usize],
) -> Vec<ResidueSpatialHotspot> {
    (0..len)
        .map(|i| ResidueSpatialHotspot {
            residue_idx: u16::try_from(i).expect("res idx"),
            hse_up: if exposed_cys.contains(&i) { 4 } else { 18 },
            hse_down: 10,
            coord_8a: 6,
            coord_10a: 10,
            shannon_entropy_bits: 1.5,
            contact_entropy_8a: 1.5,
            sap_8a: 0.2,
            cys_redox_state: if exposed_cys.contains(&i) {
                Some(CysRedoxState::ExposedFreeThiol)
            } else if buried_cys.contains(&i) {
                Some(CysRedoxState::BuriedFreeThiol)
            } else {
                None
            },
            quadrant: pvault_3d::HotspotQuadrant::BuriedCore,
        })
        .collect()
}

#[test]
fn wave2_pr4_req1_unified_resolver_sp_policy_and_dedup_order() {
    // 1. Short sequence / zero override abstains cleanly without panic.
    let short = parse_res("MKVLLLLLLLLLLAAA");
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: None,
        }
        .resolve_sp_mature_cut(&short),
        None
    );
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: Some(5),
        }
        .resolve_sp_mature_cut(&short),
        None,
        "cut=5 leaves only 11 < 16 mature aa, must abstain"
    );

    // 2. Valid explicit SP cut leaving >= 16 aa resolves cleanly.
    let sp_fab = parse_res(
        "METDTLLLWVLLLWVPGSTGDIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSG",
    );
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: Some(20),
        }
        .resolve_sp_mature_cut(&sp_fab),
        Some(20)
    );
    assert_eq!(
        SeqHashProbePolicy::RawOnly.resolve_sp_mature_cut(&sp_fab),
        None
    );

    // 3. UniqueSeqCandidateBuffer deterministically tie-breaks equal resolution by ascending cid.
    let chains = vec![
        RawP3dChainEntry {
            seq_hash64: 0xCAFE_BABE,
            first_conf_id: 0,
            span_start: 0,
            span_len: 214,
        };
        6
    ];
    let mut buf = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 2);
    buf.push(P3dChainId::new(5).expect("cid5"));
    buf.push(P3dChainId::new(2).expect("cid2"));
    buf.push(P3dChainId::new(4).expect("cid4"));
    let out = buf.finalize(1);
    assert_eq!(
        out,
        vec![P3dChainId::new(2).expect("cid2")],
        "Equal-resolution identical-sequence entries must deterministically elect lowest P3dChainId"
    );
}

#[test]
fn wave2_pr4_req1_multimer_all_class_rank0_short_circuit_blocks_partial_and_monomer_decoys() {
    use crate::multimer::{ClassPdbRepRank, has_all_class_distinct_rank0_stem};

    let mk_rank = |cluster_rank: u16, chain_id: u32| ClassPdbRepRank {
        cluster_rank,
        inv_in_assembly1: core::cmp::Reverse(true),
        inv_span_len: core::cmp::Reverse(214),
        resolution_nulls_last: 180,
        chain_id,
    };
    let stem_1n8z = *b"1N8Z";
    let cid_a = P3dChainId::new(10).expect("a");
    let cid_b = P3dChainId::new(11).expect("b");
    let cid_c = P3dChainId::new(12).expect("c");

    // 1. 2-class heteromer with distinct rank-0 chains -> short-circuits cleanly.
    let mut cls0 = BTreeMap::new();
    cls0.insert(stem_1n8z, (mk_rank(0, 10), cid_a));
    let mut cls1 = BTreeMap::new();
    cls1.insert(stem_1n8z, (mk_rank(0, 11), cid_b));
    assert!(has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1.clone()
    ]));

    // 2. 2-class paralogous monomer decoy (both map to SAME cid_a) -> MUST NOT short-circuit!
    let mut cls1_same = BTreeMap::new();
    cls1_same.insert(stem_1n8z, (mk_rank(0, 10), cid_a));
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1_same
    ]));

    // 3. Homolog rank-1 germline hit in cls1 -> MUST NOT short-circuit!
    let mut cls1_homolog = BTreeMap::new();
    cls1_homolog.insert(stem_1n8z, (mk_rank(1, 11), cid_b));
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1_homolog
    ]));

    // 4. 3-class heteromer where only 2 of 3 classes share rank-0 1N8Z -> MUST NOT short-circuit!
    let cls2_empty: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1.clone(),
        cls2_empty
    ]));

    // 5. 3-class heteromer where all 3 classes have distinct rank-0 chains -> short-circuits!
    let mut cls2 = BTreeMap::new();
    cls2.insert(stem_1n8z, (mk_rank(0, 12), cid_c));
    assert!(has_all_class_distinct_rank0_stem(&[cls0, cls1, cls2]));
}

#[test]
fn wave2_pr4_req2_lowres_conserved_disulfide_guard_positive_negative_rebase_and_truncation() {
    let len = 110usize;
    let cys_i = 22usize;
    let cys_j = 87usize;
    let mut seq = vec![Residue::A; len];
    seq[cys_i] = Residue::C;
    seq[cys_j] = Residue::C;
    let topo_mask = vec![false; len];
    let iface_mask = vec![false; len];
    let per_res = make_per_res_spots(len, &[cys_i, cys_j], &[]);

    // 1. Positive: 3.0 A low-res template + deep clade (Neff = 25.0, non_gap = 20, cys = 98%)
    let lowres_p3d =
        make_synthetic_p3d_with_two_cys_at_distance(len, cys_i, cys_j, 7.0, Some(3.0), seq.clone());
    let proj = AtomConstructProjection::build(&lowres_p3d, &seq);
    let (deep_prof, aligned_cols) = make_clade_profile(len, 25.0, &[cys_i, cys_j], 20);
    let pairs = detect_putative_lowres_conserved_disulfides(&PutativeLowResDisulfideInput {
        p3d_ctx: &lowres_p3d,
        local_residues: &seq,
        proj: &proj,
        per_res: &per_res,
        atom_topo_mask: &topo_mask,
        atom_interface_mask: &iface_mask,
        disulfide_register_untrusted_mask: None,
        msa_conservation: Some(MsaAtomConservationCtx {
            clade_profile: &deep_prof,
            aligned_query_cols: &aligned_cols,
        }),
        labeled_domains: &[],
        residue_map: None,
    });
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].res_i_1based, cpos(23));
    assert_eq!(pairs[0].res_j_1based, cpos(88));
    assert!(pairs[0].res_i_exposed && pairs[0].res_j_exposed);

    // 2. Positive via canonical Ig-fold PF07686 without MSA clade profile (|88-23| = 65 >= 40)
    let ig_dom = vec![LabeledDomainSpan {
        span: [1, 108],
        family_name: Some("PF07686 (V-set)".to_owned()),
    }];
    let ig_pairs = detect_putative_lowres_conserved_disulfides(&PutativeLowResDisulfideInput {
        p3d_ctx: &lowres_p3d,
        local_residues: &seq,
        proj: &proj,
        per_res: &per_res,
        atom_topo_mask: &topo_mask,
        atom_interface_mask: &iface_mask,
        disulfide_register_untrusted_mask: None,
        msa_conservation: None,
        labeled_domains: &ig_dom,
        residue_map: None,
    });
    assert_eq!(ig_pairs.len(), 1);

    // 3. Negative (abstention): high-res exact crystal (1.8 A, 100% ID) MUST abstain!
    let hires_p3d =
        make_synthetic_p3d_with_two_cys_at_distance(len, cys_i, cys_j, 7.0, Some(1.8), seq.clone());
    let hires_proj = AtomConstructProjection::build(&hires_p3d, &seq);
    assert!(
        detect_putative_lowres_conserved_disulfides(&PutativeLowResDisulfideInput {
            p3d_ctx: &hires_p3d,
            local_residues: &seq,
            proj: &hires_proj,
            per_res: &per_res,
            atom_topo_mask: &topo_mask,
            atom_interface_mask: &iface_mask,
            disulfide_register_untrusted_mask: None,
            msa_conservation: Some(MsaAtomConservationCtx {
                clade_profile: &deep_prof,
                aligned_query_cols: &aligned_cols,
            }),
            labeled_domains: &ig_dom,
            residue_map: None,
        })
        .is_empty(),
        "High-res exact crystal (1.8 A, 100% ID) must NEVER suppress genuine exposed free Cys"
    );

    // 4. Negative (abstention): shallow redundant clade (non_gap=5, Neff=1.5 < 5.0) MUST abstain!
    let (shallow_prof, shallow_cols) = make_clade_profile(len, 1.5, &[cys_i, cys_j], 5);
    let mut base_in = PutativeLowResDisulfideInput {
        p3d_ctx: &lowres_p3d,
        local_residues: &seq,
        proj: &proj,
        per_res: &per_res,
        atom_topo_mask: &topo_mask,
        atom_interface_mask: &iface_mask,
        disulfide_register_untrusted_mask: None,
        msa_conservation: Some(MsaAtomConservationCtx {
            clade_profile: &shallow_prof,
            aligned_query_cols: &shallow_cols,
        }),
        labeled_domains: &[],
        residue_map: None,
    };
    assert!(
        detect_putative_lowres_conserved_disulfides(&base_in).is_empty(),
        "Shallow clade (Neff=1.5 < CLADE_MIN_NEFF=5.0) must fail closed"
    );

    // 5. Negative: untrusted register mask excludes pair cleanly.
    let mut untrusted = vec![false; len];
    untrusted[cys_i] = true;
    base_in.disulfide_register_untrusted_mask = Some(&untrusted);
    base_in.msa_conservation = Some(MsaAtomConservationCtx {
        clade_profile: &deep_prof,
        aligned_query_cols: &aligned_cols,
    });
    base_in.labeled_domains = &ig_dom;
    assert!(detect_putative_lowres_conserved_disulfides(&base_in).is_empty());
}

fn build_secreted_surface_diags(
    chain: &ChainViabilityDto,
    eval: &SurfaceCysEval,
    post_sp_cys_count: u16,
) -> Vec<crate::dto::ConstructDiagnosticItemDto> {
    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain,
        vault_name: Some("sprot2503"),
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: ChainBiologyClass::default(),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        pross_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        serp_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        surface_cys_eval: eval,
        domain_completeness: DomainCompleteness::Complete,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        one_d_ctx: OneDDiagnosticsContext::default(),
        is_cropped_slice: false,
        raw_has_native_leading_sp: false,
        suite_flags: AuditSuiteRequestFlags::default(),
    })
}

#[test]
fn wave2_pr4_req2_lowres_disulfide_rebase_diagnostics_and_truncation_safety() {
    let len = 110usize;
    let mut seq = vec![Residue::A; len];
    seq[22] = Residue::C;
    seq[87] = Residue::C;
    let pairs = vec![PutativeConservedDisulfidePair {
        res_i_1based: cpos(23),
        res_j_1based: cpos(88),
        ca_dist_a: 7.0,
        cb_dist_a: 5.8,
        res_i_exposed: true,
        res_j_exposed: true,
    }];

    // 1. ChainStructuralModel rebase on N-term fusion (+50).
    let mut model = ChainStructuralModel {
        putative_lowres_conserved_disulfides: pairs.clone(),
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(50, len + 50);
    assert_eq!(
        model.putative_lowres_conserved_disulfides[0].res_i_1based,
        cpos(73)
    );
    assert_eq!(
        model.putative_lowres_conserved_disulfides[0].res_j_1based,
        cpos(138)
    );

    // 2. Diagnostics + honest covalent wire + handshake-lemma parity.
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(23),
                hse_up: 4,
                coord_8a: 6,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(88),
                hse_up: 4,
                coord_8a: 6,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        disulfide_pairs: Vec::new(),
        disulfide_pairs_total_count: 0,
        ..ChainSurfaceAuditDto::default()
    };
    let mut chain = make_chain_dto(1, "NOVEL_FAB_LOWRES", &seq);
    chain.surface_audit = Some(surf.clone());
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &pairs,
            active_slice_span: None,
        },
    );
    let diags = build_secreted_surface_diags(&chain, &eval, 2);
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d),
        "Putative conserved low-res disulfide pair must suppress EXPOSED_FREE_CYSTEINE_3D"
    );
    let put_diag = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::PutativeConservedDisulfideLowres)
        .expect("PUTATIVE_CONSERVED_DISULFIDE_LOWRES Info must be emitted");
    assert_eq!(put_diag.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        put_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("rather than mutating to Ser/Ala"))
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::OddCysteineCountSecreted),
        "Handshake-lemma parity must remain conserved when putative disulfide suppresses EXPOSED_FREE_CYSTEINE_3D"
    );
    assert!(
        chain
            .surface_audit
            .as_ref()
            .expect("surf")
            .disulfide_pairs
            .is_empty(),
        "Must never fabricate covalent bonds inside disulfide_pairs"
    );
}

#[test]
fn wave2_pr4_req2_lowres_disulfide_dto_truncation_preserves_17th_exposed_cys() {
    let seq = vec![Residue::A; 110];
    // >= 17 exposed Cys DTO truncation safety: 8 putative pairs cover all 16 preview slots,
    // leaving 1 genuine untruncated exposed free Cys (#17) that MUST still emit EXPOSED_FREE_CYSTEINE_3D!
    let preview_16: Vec<ExposedFreeCysDto> = (1u16..=16)
        .map(|p| ExposedFreeCysDto {
            residue_1based: cpos(p * 5),
            hse_up: 4,
            coord_8a: 5,
        })
        .collect();
    let putative_8_pairs: Vec<PutativeConservedDisulfidePair> = (0u16..8)
        .map(|k| PutativeConservedDisulfidePair {
            res_i_1based: cpos((2 * k + 1) * 5),
            res_j_1based: cpos((2 * k + 2) * 5),
            ca_dist_a: 6.9,
            cb_dist_a: 5.5,
            res_i_exposed: true,
            res_j_exposed: true,
        })
        .collect();
    let trunc_surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: preview_16,
        exposed_free_cysteines_total_count: 17,
        ..ChainSurfaceAuditDto::default()
    };
    let trunc_eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&trunc_surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &putative_8_pairs,
            active_slice_span: None,
        },
    );
    let mut trunc_chain = make_chain_dto(1, "CYS_RICH_17", &seq);
    trunc_chain.surface_audit = Some(trunc_surf);
    let trunc_diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &trunc_chain,
        vault_name: Some("sprot2503"),
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: ChainBiologyClass::default(),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count: 17,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        pross_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        serp_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        surface_cys_eval: &trunc_eval,
        domain_completeness: DomainCompleteness::Complete,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        one_d_ctx: OneDDiagnosticsContext::default(),
        is_cropped_slice: false,
        raw_has_native_leading_sp: false,
        suite_flags: AuditSuiteRequestFlags::default(),
    });
    let trunc_warn = trunc_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("17th untruncated exposed Cys must STILL emit EXPOSED_FREE_CYSTEINE_3D");
    assert!(trunc_warn.span.is_none());
    assert!(
        !trunc_warn.message.contains("[ (+"),
        "Empty preview must never format malformed '[ (+N more)]': {}",
        trunc_warn.message
    );
}

fn synth_igg1_hc_panel(
    header: &str,
    hc: &[Residue],
    crop: &SolubleCoreCropDto,
    surf: &ChainSurfaceAuditDto,
    prof: &CladeConservationProfile,
    aligned_cols: &[Option<CentroidCol0>],
) -> Vec<SynthesizedConstructVariantDto> {
    synthesize_variant_panel_with_protected_cys(
        &VariantSynthesisContext {
            header,
            raw_residues: hc,
            raw_termini: SequenceTermini::BOTH_INTACT,
            intent: ConstructCompartmentIntent::Secreted,
            soluble_core_crop: crop,
            crop_decision: &CropDecision::NotNeeded,
            surface_audit: Some(surf),
            construct_rescue: None,
            clade_profile: Some(prof),
            aligned_query_cols: Some(aligned_cols),
            quaternary_interface_mask: FrameMaskRef::empty(),
            cofactor_pocket_mask: FrameMaskRef::empty(),
            include_mutagenic_rescue: true,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            authoritative_baseline_verdict: None,
            cleaved_mature_span: None,
        },
        VariantProtectedCys {
            ig_class: IgBiologyClass::FullIgHeavy,
            putative_lowres_conserved_disulfides: &[],
        },
    )
}

#[test]
fn wave2_pr4_req3a_igg1_h1l1_cys_scrubbed_excludes_hinge_cys_and_coherence_rule32() {
    // Construct a 450-aa IgG1 heavy chain with native CPPC core hinge at 1-based 226..=229
    // plus an unrelated unconserved exposed free Cys at position 50.
    let mut hc = vec![Residue::A; 450];
    for (i, slot) in hc.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => Residue::D,
            1 => Residue::K,
            2 => Residue::S,
            3 => Residue::G,
            _ => Residue::E,
        };
    }
    hc[49] = Residue::C; // non-hinge free Cys50
    hc[225] = Residue::C; // hinge Cys226
    hc[226] = Residue::P;
    hc[227] = Residue::P;
    hc[228] = Residue::C; // hinge Cys229

    // Clade profile where BOTH hinge Cys226/229 and Cys50 look unconserved (freq < 0.50, H > 1.2)
    // so only `VariantProtectedCys` protects the native hinge!
    let (prof, aligned_cols) = make_clade_profile(450, 25.0, &[], 20);
    let crop = empty_crop();
    let surf_hinge_only = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(226),
                hse_up: 3,
                coord_8a: 4,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(229),
                hse_up: 3,
                coord_8a: 4,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        ..ChainSurfaceAuditDto::default()
    };
    let panel_hinge_only = synth_igg1_hc_panel(
        "IGG1_HC_H1L1",
        &hc,
        &crop,
        &surf_hinge_only,
        &prof,
        &aligned_cols,
    );
    assert!(
        !panel_hinge_only
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed"),
        "H1L1 IgG1 heavy chain with ONLY native hinge Cys exposed must never emit cys_scrubbed"
    );

    // Mixed case: Cys50 (non-hinge) + Cys226/229 (hinge) -> scrubs ONLY Cys50!
    let mut surf_mixed = surf_hinge_only;
    surf_mixed.exposed_free_cysteines.insert(
        0,
        ExposedFreeCysDto {
            residue_1based: cpos(50),
            hse_up: 3,
            coord_8a: 4,
        },
    );
    surf_mixed.exposed_free_cysteines_total_count = 3;
    let panel_mixed = synth_igg1_hc_panel(
        "IGG1_HC_H1L1_MIXED",
        &hc,
        &crop,
        &surf_mixed,
        &prof,
        &aligned_cols,
    );
    let scrubbed = panel_mixed
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("Mixed IgG1 chain must scrub non-hinge Cys50");
    assert_eq!(scrubbed.mutations_applied.len(), 1);
    assert_eq!(scrubbed.mutations_applied[0].expressed_pos, cpos(50));
}

#[test]
fn wave2_pr4_req3a_coherence_rule32_catches_hinge_cys_scrubbed_violation() {
    let mut hc = vec![Residue::A; 450];
    hc[225] = Residue::C;
    hc[226] = Residue::P;
    hc[227] = Residue::P;
    hc[228] = Residue::C;
    let mut bad_chain = make_chain_dto(1, "IGG1_HC_BAD", &hc);
    bad_chain
        .recommended_variants
        .push(SynthesizedConstructVariantDto {
            variant_id: "cys_scrubbed".to_owned(),
            label: "Free-Cys Scrubbed".to_owned(),
            rationale: "test".to_owned(),
            crop_span: cspan(1, 450),
            mature_span: Some(cspan(1, 450)),
            mutations_applied: vec![VariantMutationDto {
                expressed_pos: cpos(226),
                wt: Residue::C,
                alt: Residue::S,
            }],
            mutation_count: 1,
            predicted_delta_sap_8a: 0.0,
            mw_da: 49_000.0,
            isoelectric_point: 8.2,
            net_charge_ph74: 4.0,
            gravy: -0.4,
            delta_gravy: 0.0,
            remaining_exposed_free_cys: 1,
            sequence: None,
            fasta_snippet: None,
        });
    let hinge_issue = AuditIssueDto {
        severity: AuditIssueSeverity::Warning,
        category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
        chain_id: Some(1),
        chain_ids: Vec::new(),
        span: Some(cspan(226, 226)),
        code: AuditDiagnosticCode::ExposedFreeCysteine3d,
        message: "2 unpaired solvent-exposed IgG heavy-chain core-hinge C-x(2)-C cysteine(s) detected in single-copy stoichiometry [Cys226, Cys229].".to_owned(),
        remediation: Some("Submit full native IgG H2L2 stoichiometry (2x heavy chain + 2x light chain) to audit physiological HC-HC hinge disulfide pairing rather than mutating native hinge cysteines to Ser/Ala.".to_owned()),
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    };
    let bad_report = make_minimal_report(bad_chain, vec![hinge_issue], ExpressionHost::Mammalian);
    let violations = check_report_coherence(&bad_report);
    assert!(
        violations
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys),
        "Coherence Rule 32 must reject cys_scrubbed touching protected native hinge Cys226"
    );
}

#[test]
fn wave2_pr4_req3b_missing_initiator_met_n_degron_reconciliation_and_coherence_rule33() {
    let tail = "EEGKLVWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKVNYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAATMENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQT";

    // Test all 13 Varshavsky Arg/N-degron residues + P + eukaryotic G across EColi, Mammalian, Yeast.
    for expr_host in [
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Yeast,
    ] {
        let host = expr_host.resolve_effective(ConstructCompartmentIntent::Cytosolic);
        for first_ch in [
            'R', 'K', 'H', 'L', 'F', 'W', 'Y', 'I', 'D', 'E', 'N', 'Q', 'C', 'P', 'G',
        ] {
            let seq = parse_res(&format!("{first_ch}{tail}"));
            let cp = evaluate_cleavage_and_mature_profile(
                PolypeptideSlice::full_length(&seq),
                ConstructCompartmentIntent::Cytosolic,
            );
            let mut chain = make_chain_dto(1, &format!("MATURE_{first_ch}"), &seq);
            chain.cleavage_profile = Some(cp);
            let policy = AuditPolicyContext::new(
                ConstructCompartmentIntent::Cytosolic,
                expr_host,
                false,
                false,
            );
            let diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
                chain: &chain,
                vault_name: Some("sprot2503"),
                execution_mode: ChainAuditExecutionMode::FullProtein,
                policy,
                stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
                ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
                biology: ChainBiologyClass::default(),
                liability_motifs: &[],
                nglyc_sites: &[],
                selenocysteine_positions: &[],
                raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
                quaternary_interface_mask: FrameMaskRef::empty(),
                post_sp_cys_count: 0,
                clade_outcome: &CladeEvalOutcome::NoCluster,
                fitness_outcome: &FitnessEvalOutcome::NotApplicable,
                pross_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
                serp_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
                surface_cys_eval: &SurfaceCysEval::Skipped,
                domain_completeness: DomainCompleteness::NotApplicable,
                linker_eval: &LinkerEvalOutcome::Unannotated,
                crop_decision: &CropDecision::NotNeeded,
                one_d_ctx: OneDDiagnosticsContext::default(),
                is_cropped_slice: false,
                raw_has_native_leading_sp: false,
                suite_flags: AuditSuiteRequestFlags::default(),
            });
            let met_diag = diags
                .iter()
                .find(|d| d.code == AuditDiagnosticCode::MissingInitiatorMet)
                .expect("MISSING_INITIATOR_MET must be emitted");
            let rem = met_diag.remediation.as_deref().unwrap_or("");
            if first_ch != 'G' || !host.is_ecoli() {
                assert!(
                    !rem.to_ascii_lowercase().contains("sumo"),
                    "Host {host:?} first='{first_ch}': MISSING_INITIATOR_MET must NOT recommend SUMO: {rem}"
                );
            }
            let issues: Vec<AuditIssueDto> = diags
                .into_iter()
                .filter_map(|d| {
                    let severity = match d.severity {
                        ConstructDiagnosticSeverity::Error => AuditIssueSeverity::Error,
                        ConstructDiagnosticSeverity::Warning => AuditIssueSeverity::Warning,
                        ConstructDiagnosticSeverity::Info => AuditIssueSeverity::Info,
                        ConstructDiagnosticSeverity::Pass
                        | ConstructDiagnosticSeverity::Skipped => {
                            return None;
                        }
                    };
                    Some(AuditIssueDto {
                        severity,
                        category: d.category,
                        chain_id: d.chain_id,
                        chain_ids: d.chain_ids,
                        span: d.span,
                        code: d.code,
                        message: d.message,
                        remediation: d.remediation,
                        action_kind: d.action_kind,
                        action_payload: d.action_payload,
                        posterior_probability: d.posterior_probability,
                        evidence_terms: d.evidence_terms,
                    })
                })
                .collect();
            let rep = make_minimal_report(chain, issues, expr_host);
            let coh = check_report_coherence(&rep);
            assert!(
                coh.is_empty(),
                "Host {host:?} first='{first_ch}' coherence violations: {coh:?}"
            );
        }
    }
}

#[test]
fn wave2_pr4_req3b_coherence_rule33_catches_sumo_contradiction() {
    let tail = "EEGKLVWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKVNYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAATMENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQT";
    let mbp_k = parse_res(&format!("K{tail}"));
    let mut bad_chain = make_chain_dto(1, "MBP_K_BAD", &mbp_k);
    bad_chain.cleavage_profile = Some(evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&mbp_k),
        ConstructCompartmentIntent::Cytosolic,
    ));
    let bad_rep = make_minimal_report(
        bad_chain,
        vec![AuditIssueDto {
            severity: AuditIssueSeverity::Info,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_id: Some(1),
            chain_ids: Vec::new(),
            span: Some(cspan(1, 1)),
            code: AuditDiagnosticCode::MissingInitiatorMet,
            message: "Un-tagged cytosolic insert begins with 'K'".to_owned(),
            remediation: Some(
                "Prepend initiator Met1 (or subclone behind an N-terminal His6-TEV / His6-SUMO vector tag)."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        }],
        ExpressionHost::EColi,
    );
    assert!(
        check_report_coherence(&bad_rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::MissingMetSumoNDegronContradiction)
    );
}

#[test]
fn wave2_pr4_req3c_noncanonical_hrv3c_levlfq_ap_cassette_and_builtin_fusion() {
    const GST_REF: &str = "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHNMLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALDVVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK";
    let cargo = "DEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLKSEKTAYIAKQRQISFVKSHFSRQLEERLGL";
    // 1. Short N-terminal His6-LEVLFQ|AP-Cargo emits BLOCKED_PROTEASE_CLEAVAGE_SITE Warning
    let seq_ap = parse_res(&format!("MGSSHHHHHHSSGLEVLFQAP{cargo}"));
    let cp_ap = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&seq_ap),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(cp_ap.cleavage_pos.is_none());
    assert_eq!(cp_ap.blocked_protease_sites.len(), 1);
    assert_eq!(cp_ap.blocked_protease_sites[0].p1_prime, Residue::A);
    let mut chain_ap = make_chain_dto(1, "HIS_3C_AP", &seq_ap);
    chain_ap.cleavage_profile = Some(cp_ap);
    let arch = TerminalArchitecture::from_chain(
        &chain_ap,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        ChainAuditExecutionMode::FullProtein,
        ChainTopologyClass::Globular,
        ResolvedSignalPeptide::None,
        false,
        false,
    );
    let mut diags = Vec::new();
    arch.append_blocked_protease_diagnostics(&chain_ap, &mut diags);
    let blk = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
        .expect("LEVLFQ|AP must emit BLOCKED_PROTEASE_CLEAVAGE_SITE");
    assert_eq!(blk.severity, ConstructDiagnosticSeverity::Warning);
    assert!(blk.message.contains("Cordingley et al., 1990"));
    assert!(
        blk.remediation
            .as_deref()
            .is_some_and(|r| r.contains("LEVLFQ|GP"))
    );

    // 2. Built-in GST-LEVLFQ|AP-Cargo also detects blocked HRV-3C without false-firing on canonical GST-LEVLFQ|GP
    let gst_ap = parse_res(&format!("{GST_REF}LEVLFQAP{cargo}"));
    let cp_gst_ap = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&gst_ap),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert_eq!(
        cp_gst_ap.blocked_protease_sites.len(),
        1,
        "GST-LEVLFQ|AP-Cargo must surface blocked HRV-3C site"
    );
    assert_eq!(cp_gst_ap.blocked_protease_sites[0].p1_prime, Residue::A);

    let gst_gp = parse_res(&format!("{GST_REF}LEVLFQGP{cargo}"));
    let cp_gst_gp = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&gst_gp),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert!(
        cp_gst_gp.blocked_protease_sites.is_empty(),
        "Canonical GST-LEVLFQ|GP-Cargo must NOT trigger blocked protease"
    );
    let _ = CleavageMatureProfileDto::default();
}
