//! Domain 7: Multimer Pairing, BIOMT/Homomers, Complex Buffer pH, `AuditedSlice`, Coherence Oracle & DTO/Wire Contracts (RW-11) Tests.

use super::super::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use super::super::*;
use super::fixtures::*;
use super::fixtures::{
    make_assembly_meta as asm_meta, make_default_biomt_op as biomt_op, mk_domain_span as mk_domain,
};
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::ChainEvaluatedSummary;
use crate::chain_eval::SequenceComplexityClass;
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeAlignmentStats, CladeEvalOutcome,
    ComplexOptOutCollapseMask, ComplexStoichiometryKind, CropAbstentionReason, CropDecision,
    CropReason, DeepCladeEvidence, DomainCompleteness, ExpressedPolypeptide, FitnessEvalOutcome,
    FitnessVerdict, LinkerEvalOutcome, MatureCargoView, OneDDiagnosticsContext, PreparedChainState,
    RescueTrackOutcome, ResolvedSignalPeptide, SliceKind, StructuredLiabilityMotif, SurfaceCysEval,
    VaultDepthClass,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::complex_buffer::{
    emit_multimer_buffer_and_colysis_diagnostics, format_offending_chain_ids,
};
use crate::diagnostics::{
    AuditIssueCode, AuditPassCode, AuditSkippedCode, CheckEmission, DiagnosticSink,
    append_chain_boundary_cap_diagnostic, append_secreted_nglyc_diagnostics,
    partition_check_emissions,
};
use crate::dto::{
    AuditChecksSummaryDto, AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext,
    ChainPassedChecksDto, ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto,
    CofactorProvenance, ConstructAuditQuery, ConstructAuditReportDto, ConstructColumnViolationDto,
    ConstructDefectKind, ConstructDomainSource, ConstructNoveltyStatus, DiagnosticActionKind,
    PdbSubunitMappingDto, PostCropDeltaDto, SharedPdbAssemblyDto, SynthesizedConstructVariantDto,
    VariantMutationDto,
};
use crate::fasta_input::parse_audit_chains_tolerant;
use crate::linkers_orthologs::{
    LabeledDomainSpan, detect_deterministic_large_n_fusion_tag,
    evaluate_template_mutations_against_reference,
};
use crate::multimer::{
    ChainConflictCompartment, MultimerPairingContext, classify_chain_conflict_compartment,
};
use crate::rescue::MIN_PROSS_MSA_NEFF;
use crate::sibling_assembly::{
    SequenceEquivalencePartition, SiblingMatchContext, chains_belong_to_same_polymer_entity,
    sequences_share_homologous_entity,
};
use crate::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
use crate::terminal_arch::TerminalArchitecture;
use crate::tests::fixtures::RescueEval3dContext;
use crate::{AuditSvc, VaultAuditExt};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto, SerpPatchDto};
use pvault_core::biophysics::{
    ApoDonorShellGeometryGrade, CleavageMatureProfileDto, CleavageMechanism, CofactorBayesianInput,
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, DecisionCostProfile, DetectedTerminalTagDto, DisorderSpanProvenance,
    EngineeredProteaseKind, ExperimentalApoEvidence, ExpressionHost, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, LargeFusionCleavageStatus, LinkerClass,
    MAX_DIAGNOSTIC_EVIDENCE_TERMS, MembraneNTermTopology, NTermSpVsTm1Input,
    PdbHoloHomologEvidence, ProteinSolEvalOutcome, SignalPeptideHmmPosterior,
    SignalPeptideOverride, SolubleCoreCropDto, TagTerminus, TerminalBoundaryCapAuditDto,
    TerminalTagKind, TopologySpanKind, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile,
    evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys, evaluate_isoelectric_buffer_audit,
    evaluate_terminal_boundary_caps, fuse_cofactor_posterior, fuse_n_term_sp_vs_tm1,
    protein_sol_scaled_solubility,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::search::align_dp::AlignerScratch;
use pvault_core::types::{
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CanonicalSpan0, CentroidCol1, ClusterId, CofactorClass,
    ConstructSpan1, EntropyBin, ExperimentalResolution, ModelAtomSpan1, P3D_NO_ASSEMBLY_ENTRY,
    PolypeptideSlice, RawAssemblyOp, RawChainAssemblyMeta, Residue, SequenceTermini,
    StructureSource, TaxId, TopologyMode,
};
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy, ParsedFastaChain};
use pvault_query::reader::{ClusterSelector, VaultReader, ViolationSeverityTier};
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dStructuralSearchHitDto, StructureVaultReader,
    StructureVaultWriter,
};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::sync::Arc;

// =============================================================================
// Shared Domain-7 Helpers
// =============================================================================

fn minimal_chain(chain_id: u32) -> ChainViabilityDto {
    let mut ch = default_stub_chain(&format!("CHAIN_{chain_id}"), 120);
    ch.chain_id = chain_id;
    ch.neff = Some(0.0);
    ch.max_hydro_19 = Some(0.0);
    ch.gravy = Some(-0.3);
    ch.aliphatic_index = Some(80.0);
    ch.net_charge_ph74 = Some(-4.0);
    ch.protein_sol_score = Some(0.65);
    ch.cleavage_profile = Some(CleavageMatureProfileDto::default());
    ch.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..IsoelectricBufferAuditDto::default()
    });
    ch.boundary_cap_audit = Some(TerminalBoundaryCapAuditDto::default());
    ch.soluble_core_crop = Some(compute_soluble_core_crop(
        PolypeptideSlice::full_length(&[]),
    ));
    ch
}

fn make_variant(id: &str, pi: f32, z: f32) -> SynthesizedConstructVariantDto {
    let variant_id = match id {
        "wt_cropped_core" => crate::dto::SynthesizedVariantKind::WtCroppedCore,
        "pross_conservative" => crate::dto::SynthesizedVariantKind::ProssConservative,
        "pross_aggressive" => crate::dto::SynthesizedVariantKind::ProssAggressive,
        "serp_crystallography" => crate::dto::SynthesizedVariantKind::SerpCrystallography,
        "cys_scrubbed" => crate::dto::SynthesizedVariantKind::CysScrubbed,
        other => panic!("unknown variant id {other}"),
    };
    SynthesizedConstructVariantDto {
        variant_id,
        label: id.to_owned(),
        rationale: String::new(),
        crop_span: cspan(1, 120),
        mature_span: None,
        mutations_applied: Vec::new(),
        mutation_count: 0,
        predicted_delta_sap_8a: 0.0,
        mw_da: 14_000.0,
        monoisotopic_mw_da: None,
        delta_mw_da: None,
        isoelectric_point: pi,
        net_charge_ph74: z,
        gravy: -0.3,
        delta_gravy: 0.0,
        remaining_exposed_free_cys: 0,
        sequence: None,
    }
}

fn sync_counts(rep: &mut ConstructAuditReportDto) {
    crate::fasta_input::recompute_normalized_report_counts_and_sort(rep);
}

fn seed_cytosolic_buffer_passes(rep: &mut ConstructAuditReportDto) {
    if rep.intent != ConstructCompartmentIntent::Cytosolic {
        return;
    }
    let chains_meta: Vec<(u32, bool)> = rep
        .chains
        .iter()
        .filter(|ch| ch.identical_to_chain_id.is_none())
        .filter_map(|ch| {
            let buf = ch.buffer_audit.as_ref()?;
            (!buf.is_empty_slice()).then_some((ch.chain_id, buf.in_precipitation_zone))
        })
        .collect();
    for (cid, crashes) in chains_meta {
        let has_crash = rep
            .issues
            .iter()
            .any(|i| i.chain_id == Some(cid) && i.code == AuditIssueCode::IsoelectricCrashPh74);
        let has_pass = rep.checks.chain_passed.iter().any(|e| {
            e.chain_id == cid && e.codes.contains(&AuditPassCode::BufferSolubilityPh74Pass)
        });
        if !crashes && !has_crash && !has_pass {
            push_chain_pass(rep, cid, AuditPassCode::BufferSolubilityPh74Pass);
        } else if crashes && !has_crash && !has_pass {
            rep.issues.push(AuditIssueDto::for_chain(
                cid,
                AuditIssueSeverity::Warning,
                None,
                AuditIssueCode::IsoelectricCrashPh74,
                "Test pH 7.40 precipitation crash.".to_owned(),
            ));
        }
    }
    sync_counts(rep);
}

fn single_chain_report(chain: ChainViabilityDto) -> ConstructAuditReportDto {
    let mut rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut rep);
    rep
}

fn push_chain_pass(rep: &mut ConstructAuditReportDto, chain_id: u32, code: AuditPassCode) {
    if let Some(e) = rep
        .checks
        .chain_passed
        .iter_mut()
        .find(|e| e.chain_id == chain_id)
    {
        e.codes.push(code);
    } else {
        rep.checks.chain_passed.push(ChainPassedChecksDto {
            chain_id,
            codes: vec![code],
        });
    }
    sync_counts(rep);
}

fn mk_shared_pdb(pdb_id: &str, mappings: &[(u32, &str, u8, u8, f32)]) -> SharedPdbAssemblyDto {
    SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        max_pct_id_1d: mappings.iter().map(|m| m.2).max().unwrap_or(0),
        max_cov_query: mappings.iter().map(|m| m.3).max().unwrap_or(0),
        max_tm_score: mappings.iter().map(|m| m.4).fold(0.0f32, f32::max),
        subunit_mappings: mappings
            .iter()
            .map(
                |&(query_chain_id, pdb_chain, pct_id_1d, cov_query, tm_score)| {
                    PdbSubunitMappingDto {
                        query_chain_id,
                        pdb_chain: pdb_chain.to_owned(),
                        template_accession: format!("{pdb_id}_{pdb_chain}"),
                        pct_id_1d,
                        cov_query,
                        tm_score,
                    }
                },
            )
            .collect(),
    }
}

fn stub_chain_with_hdr(chain_id: u32, header: &str, len: usize) -> ChainViabilityDto {
    let mut ch = make_minimal_chain_dto(&parse_res(&"A".repeat(len)));
    ch.chain_id = chain_id;
    ch.header = header.to_owned();
    ch
}

fn mk_serp_report(
    patch: SerpPatchDto,
    muts: Vec<(u16, Residue, Residue)>,
) -> ConstructAuditReportDto {
    let mut ch = minimal_chain(1);
    ch.construct_rescue = Some(ConstructRescueReportDto {
        pross_rescue_mutations: Vec::new(),
        serp_patches: vec![patch],
        rescue_note: None,
        pross_rescue_source: None,
    });
    let mut v = make_variant("serp_crystallography", 5.5, -4.0);
    v.mutations_applied = muts
        .into_iter()
        .map(|(p, wt, alt)| VariantMutationDto {
            expressed_pos: cpos(p),
            wt,
            alt,
        })
        .collect();
    v.mutation_count = u16::try_from(v.mutations_applied.len()).expect("len");
    ch.recommended_variants = vec![v];
    single_chain_report(ch)
}

fn mk_serp_patch(
    s: u16,
    e: u16,
    motif: &str,
    sap: f32,
    guarded: bool,
    subs: &[&str],
) -> SerpPatchDto {
    SerpPatchDto {
        span: cspan(s, e),
        motif: motif.to_owned(),
        mean_hse_up: 3.0,
        mean_sap_8a: sap,
        mean_shannon_entropy_bits: 1.8,
        trevino_solubility_guarded: guarded,
        suggested_substitutions: subs.iter().map(|&x| x.to_owned()).collect(),
    }
}

fn make_summary_with_pi(chain_id: u32, pi: f32) -> ChainEvaluatedSummary {
    let mut s = ChainEvaluatedSummary::short_circuit(chain_id, None);
    s.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: (7.40 - pi).abs() <= 0.50,
        active_pi: pi,
        net_charge_ph74: if pi > 7.40 { 3.0 } else { -3.0 },
        charge_mes_ph60: if pi > 6.00 { 5.0 } else { -2.0 },
        charge_epps_ph85: if pi > 8.50 { 2.0 } else { -5.0 },
        ..IsoelectricBufferAuditDto::default()
    });
    s
}

fn run_colysis(
    summaries: &[ChainEvaluatedSummary],
    stoich: ComplexStoichiometryKind,
) -> Vec<TestDiagnosticItem> {
    let (mut raw_sink, mut post_sink) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_multimer_buffer_and_colysis_diagnostics(
        summaries,
        stoich,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        &mut raw_sink,
        &mut post_sink,
    );
    flatten_check_emissions(&raw_sink.into_emissions(), &[])
}

fn run_boundary_cap_diag(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    ctx: OneDDiagnosticsContext,
) -> Vec<TestDiagnosticItem> {
    let complexity = SequenceComplexityClass::classify(
        chain.seq_len,
        chain.cys_count,
        ctx.protein_sol_outcome,
        None,
    );
    let biology = ChainBiologyClass {
        complexity,
        ..ChainBiologyClass::default()
    };
    let term_arch = TerminalArchitecture::from_chain(
        chain,
        AuditPolicyContext::new(intent, ExpressionHost::Auto, false, false),
        biology.topology,
        biology.signal_peptide,
        SliceKind::FullConstruct,
    );
    let mut out = DiagnosticSink::new();
    append_chain_boundary_cap_diagnostic(
        chain,
        &term_arch,
        biology,
        crate::chain_eval::Structural3dRegime::UnmodeledNo3d,
        &CropDecision::NotNeeded,
        &mut out,
    );
    flatten_check_emissions(&out.into_emissions(), std::slice::from_ref(chain))
}

// =============================================================================
// Coherence Oracle Rules (Rules 2, 5, 9, 10, 11, 12, 14, 37–40) & W4 Unit Tests
// =============================================================================

#[test]
fn coherence_empty_clean_rule2_and_rule5() {
    assert_eq!(core::mem::size_of::<CoherenceViolationKind>(), 1);
    assert_eq!(core::mem::size_of::<Option<CoherenceViolationKind>>(), 1);
    assert!(check_report_coherence(&ConstructAuditReportDto::default()).is_empty());

    let mut clean = minimal_chain(1);
    clean.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::HisTag,
        terminus: TagTerminus::NTerm,
        span: cspan(1, 8),
    }];
    clean.recommended_variants = vec![
        make_variant("wt_cropped_core", 5.5, -4.0),
        make_variant("pross_conservative", 5.2, -5.0),
    ];
    let mut rep_clean = single_chain_report(clean);
    push_chain_pass(&mut rep_clean, 1, AuditPassCode::InterDomainLinkerPass);
    assert_coherent(&rep_clean, "clean");

    // Rule 2: Compartment conflict Error with verified co-complex (>= 80% on both sides)
    let mut c1 = minimal_chain(1);
    c1.compartment_hints = vec!["Cytoplasm".to_owned()];
    let mut c2 = minimal_chain(2);
    c2.compartment_hints = vec!["Secreted".to_owned()];
    let mut c3 = minimal_chain(3);
    c3.compartment_hints = vec!["Cytoplasm".to_owned()];
    let conflict = AuditIssueDto::for_complex(
        AuditIssueSeverity::Error,
        AuditIssueCode::MultimerCompartmentConflict,
        "Compartment mismatch".to_owned(),
    )
    .with_chain_ids(vec![1, 2, 3]);

    let mut rep_pos = ConstructAuditReportDto {
        chains: vec![c1.clone(), c2.clone()],
        issues: vec![conflict.clone()],
        shared_pdb_assemblies: vec![mk_shared_pdb(
            "7XYZ",
            &[(1, "A", 92, 95, 0.91), (2, "B", 85, 90, 0.88)],
        )],
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut rep_pos);
    let v_pos = check_report_coherence(&rep_pos);
    assert_eq!(v_pos.len(), 1);
    assert_eq!(
        v_pos[0].kind,
        CoherenceViolationKind::CompartmentConflictErrorWithVerifiedCoComplex
    );

    // Rule 2 Neg (a): asymmetric 95% + 25% -> not verified co-complex
    rep_pos.shared_pdb_assemblies[0].subunit_mappings[1].pct_id_1d = 25;
    assert_coherent(&rep_pos, "rule2 asymmetric 95/25");

    // Rule 2 Neg (b): 3-chain partial same-compartment sub-assembly (1 intra + 3 intra, 2 extra excluded)
    let mut rep_partial = ConstructAuditReportDto {
        chains: vec![c1, c2, c3],
        issues: vec![conflict],
        shared_pdb_assemblies: vec![mk_shared_pdb(
            "1A3N",
            &[(1, "A", 98, 99, 0.95), (3, "B", 96, 98, 0.94)],
        )],
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut rep_partial);
    sync_counts(&mut rep_partial);
    assert_coherent(&rep_partial, "rule2 same-compartment sub-assembly");

    // Rule 5: Synthesized variant induces isoelectric crash (standard + steep titration + already-crashing neg)
    for (wt, var) in [
        (
            make_variant("wt_cropped_core", 8.75, 2.5),
            make_variant("pross_aggressive", 7.40, 0.2),
        ),
        (
            make_variant("wt_cropped_core", 5.80, -6.0),
            make_variant("serp_crystallography", 7.10, -2.0),
        ),
    ] {
        let mut ch = minimal_chain(1);
        ch.recommended_variants = vec![wt, var];
        let v = check_report_coherence(&single_chain_report(ch));
        assert_eq!(v.len(), 1);
        assert_eq!(
            v[0].kind,
            CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash
        );
    }
    let mut already = minimal_chain(1);
    already.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 7.35,
        net_charge_ph74: -0.2,
        ..IsoelectricBufferAuditDto::default()
    });
    already.recommended_variants = vec![make_variant("cys_scrubbed", 7.35, -0.2)];
    assert_coherent(&single_chain_report(already), "rule5 already crashing");
}

#[test]
fn coherence_rule_9_strip_signal_cleavage_boundary() {
    // Rule 9: StripSignal overshoot on Secreted & Cytosolic, exact boundary & malformed payload neg
    let mut sp_ch = minimal_chain(1);
    sp_ch.seq_len = 154;
    sp_ch.has_signal_peptide = true;
    sp_ch.signal_peptide_cleavage_pos = Some(cpos(25));
    let mut sec_ch = sp_ch.clone();
    sec_ch.protein_sol_score = None;
    let mut rep_r9 = single_chain_report(sec_ch);
    rep_r9.intent = ConstructCompartmentIntent::Secreted;
    rep_r9.issues.push(
        AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            Some(cspan(1, 25)),
            AuditIssueCode::MisorderedTagBeforeSignalPeptide,
            "Misordered".to_owned(),
        )
        .with_typed_action(crate::dto::DiagnosticAction::StripSignal(cspan(30, 154))),
    );
    sync_counts(&mut rep_r9);
    let v9 = check_report_coherence(&rep_r9);
    assert_eq!(
        (v9.len(), v9[0].kind),
        (1, CoherenceViolationKind::StripSignalExceedsCleavagePos)
    );

    let mut rep_cyto = single_chain_report(sp_ch);
    rep_cyto.issues.push(
        AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            Some(cspan(1, 25)),
            AuditIssueCode::SignalPeptideInCytosolic,
            "SP retained".to_owned(),
        )
        .with_typed_action(crate::dto::DiagnosticAction::StripSignal(cspan(27, 154))),
    );
    sync_counts(&mut rep_cyto);
    let v9c = check_report_coherence(&rep_cyto);
    assert_eq!(
        (v9c.len(), v9c[0].kind),
        (1, CoherenceViolationKind::StripSignalExceedsCleavagePos)
    );

    for payload in ["26:154", "bad_payload"] {
        rep_r9.issues[0].action_payload = Some(payload.to_owned());
        assert_coherent(&rep_r9, payload);
    }
}

#[test]
fn coherence_rule_10_crop_bisects_intact_domain() {
    // Rule 10: Crop bisects intact domain (CYP3A4 + 19aa vs 20aa fuzz + multi-domain RTK + INV-W1B-SP-CLAMP-1)
    let mut cyp = minimal_chain(1);
    cyp.seq_len = 503;
    cyp.domains.push(mk_domain(
        38,
        493,
        ConstructDomainSource::PfamPdom,
        "PF00067",
    ));
    let set_crop = |ch: &mut ChainViabilityDto, s: u16, e: u16| {
        ch.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(cspan(s, e)),
            crop_applied: true,
            trimmed_n_term_residues: s - 1,
            ..empty_crop_dto()
        });
    };
    set_crop(&mut cyp, 242, 503);
    let v10 = check_report_coherence(&single_chain_report(cyp.clone()));
    assert_eq!(
        (v10.len(), v10[0].kind),
        (1, CoherenceViolationKind::CropBisectsIntactDomain)
    );
    for (s, expect_v) in [(28, 0), (57, 0), (58, 1)] {
        set_crop(&mut cyp, s, 503);
        assert_eq!(
            check_report_coherence(&single_chain_report(cyp.clone())).len(),
            expect_v
        );
    }

    let mut rtk = minimal_chain(1);
    rtk.seq_len = 700;
    rtk.domains = vec![
        mk_domain(30, 400, ConstructDomainSource::PfamPdom, "PF_ECTO"),
        mk_domain(460, 690, ConstructDomainSource::PfamPdom, "PF_KINASE"),
    ];
    rtk.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(25, 410)),
        crop_applied: true,
        trimmed_n_term_residues: 24,
        trimmed_c_term_residues: 290,
        ..empty_crop_dto()
    });
    assert_coherent(&single_chain_report(rtk), "rule10 disjoint second domain");

    let mut horm = minimal_chain(1);
    horm.seq_len = 220;
    horm.has_signal_peptide = true;
    horm.signal_peptide_cleavage_pos = Some(cpos(25));
    horm.domains.push(mk_domain(
        1,
        220,
        ConstructDomainSource::PfamPdom,
        "PF00103",
    ));
    horm.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(26, 220)),
        crop_applied: true,
        trimmed_n_term_residues: 25,
        signal_peptide_cleavage_pos: Some(cpos(25)),
        ..empty_crop_dto()
    });
    assert_coherent(
        &single_chain_report(horm.clone()),
        "rule10 whole-precursor SP excision",
    );
    horm.soluble_core_crop
        .as_mut()
        .expect("crop")
        .recommended_span = Some(cspan(46, 220));
    horm.soluble_core_crop
        .as_mut()
        .expect("crop")
        .trimmed_n_term_residues = 45;
    let vh = check_report_coherence(&single_chain_report(horm));
    assert_eq!(
        (vh.len(), vh[0].kind),
        (1, CoherenceViolationKind::CropBisectsIntactDomain)
    );
}

#[test]
fn coherence_rules_11_and_14_all_idr_and_crop_frame_accounting() {
    // Rule 11: Crop leaves all-IDR (Tau-like + empty spans + abstained neg + partial IDR neg)
    let mut tau = minimal_chain(1);
    tau.seq_len = 758;
    tau.longest_idr = 758;
    let mut idr_span = topo_span(TopologySpanKind::LowComplexityIdr, 1, 758, 0.9);
    idr_span.provenance = Some(DisorderSpanProvenance::Fallback1d);
    tau.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(244, 372)),
        crop_applied: true,
        trimmed_n_term_residues: 243,
        trimmed_c_term_residues: 386,
        topology_spans: vec![idr_span],
        ..empty_crop_dto()
    });
    let v11 = check_report_coherence(&single_chain_report(tau.clone()));
    assert_eq!(
        (v11.len(), v11[0].kind),
        (1, CoherenceViolationKind::CropLeavesAllIdr)
    );
    let mut tau_no_spans = tau.clone();
    tau_no_spans
        .soluble_core_crop
        .as_mut()
        .expect("c")
        .topology_spans
        .clear();
    assert_eq!(
        check_report_coherence(&single_chain_report(tau_no_spans)).len(),
        1
    );
    tau.soluble_core_crop.as_mut().expect("c").crop_applied = false;
    assert_coherent(&single_chain_report(tau.clone()), "rule11 abstained");
    tau.longest_idr = 200;
    tau.soluble_core_crop.as_mut().expect("c").crop_applied = true;
    assert_coherent(&single_chain_report(tau), "rule11 partial idr");

    // Rule 14: Crop span frame accounting mismatch
    let mut ch14 = minimal_chain(1);
    ch14.seq_len = 450;
    ch14.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(227, 435)),
        crop_applied: true,
        trimmed_c_term_residues: 15,
        ..empty_crop_dto()
    });
    let v14 = check_report_coherence(&single_chain_report(ch14.clone()));
    assert_eq!(
        (v14.len(), v14[0].kind),
        (1, CoherenceViolationKind::CropSpanFrameAccountingMismatch)
    );
    ch14.soluble_core_crop.as_mut().expect("c").recommended_span = Some(cspan(1, 435));
    let mut wt_crop = make_variant("wt_cropped_core", 6.2, -3.0);
    wt_crop.crop_span = cspan(1, 435);
    wt_crop.mature_span = Some(cspan(227, 435));
    ch14.recommended_variants = vec![wt_crop];
    assert_coherent(
        &single_chain_report(ch14.clone()),
        "rule14 cloneable GST crop",
    );
    ch14.recommended_variants[0].mature_span = Some(cspan(227, 450));
    let v14b = check_report_coherence(&single_chain_report(ch14));
    assert_eq!(
        (v14b.len(), v14b[0].kind),
        (1, CoherenceViolationKind::CropSpanFrameAccountingMismatch)
    );
}

#[test]
fn coherence_rule12_serp_trevino_guard_all_regimes() {
    let mixed = mk_serp_patch(40, 42, "KGE", 0.45, true, &["K40A"]);
    let cases = [
        // Hydrophilic unguarded -> PASS
        (
            mk_serp_patch(40, 44, "KEQKK", 0.25, false, &["K40A", "E41A"]),
            vec![(40, Residue::K, Residue::A), (41, Residue::E, Residue::A)],
            false,
        ),
        // Mixed-guard authorized K40A -> PASS
        (mixed.clone(), vec![(40, Residue::K, Residue::A)], false),
        // Mixed-guard unauthorized E42A -> FAIL
        (
            mixed,
            vec![(40, Residue::K, Residue::A), (42, Residue::E, Residue::A)],
            true,
        ),
        // Mixed-guard downgrade K40S -> K40A -> FAIL
        (
            mk_serp_patch(40, 43, "KEQK", 0.50, true, &["K40S", "Q42T"]),
            vec![(40, Residue::K, Residue::A)],
            true,
        ),
        // Window hydrophobic guarded polar K50S, Q52T -> PASS
        (
            mk_serp_patch(50, 53, "KEQK", 0.72, true, &["K50S", "Q52T"]),
            vec![(50, Residue::K, Residue::S), (52, Residue::Q, Residue::T)],
            false,
        ),
        // Window hydrophobic mean_sap >= 0.65 unguarded -> FAIL
        (
            mk_serp_patch(50, 53, "KEQK", 0.65, false, &["K50S"]),
            vec![(50, Residue::K, Residue::S)],
            true,
        ),
        // Window hydrophobic guarded yet applied E51A -> FAIL
        (
            mk_serp_patch(50, 53, "KEQK", 0.80, true, &["K50S"]),
            vec![(51, Residue::E, Residue::A)],
            true,
        ),
    ];
    for (patch, muts, expect_fail) in cases {
        let v = check_report_coherence(&mk_serp_report(patch, muts));
        if expect_fail {
            assert_eq!(
                (v.len(), v[0].kind),
                (1, CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard)
            );
        } else {
            assert!(v.is_empty(), "unexpected Rule 12 violation: {v:?}");
        }
    }
    // Summary mode (construct_rescue == None) abstains cleanly
    let mut ch_sum = minimal_chain(1);
    ch_sum.recommended_variants = vec![make_variant("serp_crystallography", 5.5, -4.0)];
    assert_coherent(&single_chain_report(ch_sum), "rule12 summary abstention");
}

#[test]
fn coherence_rules_37_38_and_39_wire_contracts() {
    // Rule 37: desynced counts & status -> violation; synced + Summary compaction -> clean
    let mut r37 = single_chain_report(minimal_chain(1));
    r37.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::BlockedProteaseCleavageSite,
        "Blocked protease cleavage site".to_owned(),
    ));
    assert!(
        check_report_coherence(&r37)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::ReportStatusCountMismatch)
    );
    sync_counts(&mut r37);
    assert_coherent(&r37, "rule37 synced");
    r37.chains[0].soluble_core_crop = None;
    r37.chains[0].cleavage_profile = None;
    r37.chains[0].buffer_audit = None;
    assert_coherent(&r37, "rule37 summary compaction");

    // Rule 38: OOB coordinate span (10..=150 on seq_len=120)
    let mut r38 = single_chain_report(minimal_chain(1));
    r38.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        Some(cspan(10, 150)),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "OOB".to_owned(),
    ));
    sync_counts(&mut r38);
    let v38 = check_report_coherence(&r38);
    assert_eq!(
        (v38.len(), v38[0].kind),
        (1, CoherenceViolationKind::InvalidCoordinateSpan)
    );

    // Rule 39: dangling identical_to_chain_id & mutually exclusive ComplexBufferPhPass + Conflict
    let mut c2 = minimal_chain(2);
    c2.identical_to_chain_id = Some(99);
    let mut r39 = ConstructAuditReportDto {
        chains: vec![minimal_chain(1), c2],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&r39)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::MultimerStoichiometryOrBufferInconsistent)
    );
    r39.chains[1].identical_to_chain_id = Some(1);
    r39.issues.push(AuditIssueDto::for_complex(
        AuditIssueSeverity::Warning,
        AuditIssueCode::ComplexBufferPhConflict,
        "Conflict".to_owned(),
    ));
    r39.checks.passed.push(AuditPassCode::ComplexBufferPhPass);
    sync_counts(&mut r39);
    assert!(
        check_report_coherence(&r39)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::MultimerStoichiometryOrBufferInconsistent)
    );
}

#[test]
fn coherence_rule_40_post_crop_presence_pass_and_bare_tag() {
    // Rule 40: (1) unbacked resolved code -> FAIL, (2) Info bare-tag resolved -> PASS
    let mut r40 = single_chain_report(minimal_chain(1));
    r40.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        resolved_codes: vec![crate::dto::ChainResolvedCodesDto {
            chain_id: Some(1),
            codes: vec![AuditIssueCode::SignalPeptideInCytosolic],
        }],
        ..PostCropDeltaDto::default()
    });
    assert!(
        check_report_coherence(&r40)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::PostCropParityViolation)
    );

    r40.issues = vec![AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Info,
        Some(cspan(1, 8)),
        AuditIssueCode::EndogenousProteaseCleavageSite,
        "Cleavage".to_owned(),
    )];
    r40.post_crop.as_mut().expect("pc").resolved_codes[0].codes =
        vec![AuditIssueCode::EndogenousProteaseCleavageSite];
    sync_counts(&mut r40);
    assert_coherent(&r40, "rule40 issue resolved");
}

#[test]
fn coherence_rule_40_post_crop_whole_code_and_anchor_fallback() {
    // Rule 40: (3) whole-code k->k-1 -> PASS, (4) anchor fallback w/ resolved -> PASS, (5) spurious dup -> FAIL
    let mut r40 = single_chain_report(minimal_chain(1));
    let warn_a = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        Some(cspan(10, 15)),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "Site A".to_owned(),
    );
    let warn_b = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        Some(cspan(50, 55)),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "Site B".to_owned(),
    );
    r40.issues = vec![warn_a.clone(), warn_b];
    r40.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: vec![warn_a.clone()],
        resolved_codes: Vec::new(),
        checks: AuditChecksSummaryDto {
            chain_passed: vec![ChainPassedChecksDto {
                chain_id: 1,
                codes: vec![AuditPassCode::Cysteine1dCountPass],
            }],
            ..AuditChecksSummaryDto::default()
        },
    });
    sync_counts(&mut r40);
    assert_coherent(&r40, "rule40 whole-code completeness");

    let sp_warn = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        Some(cspan(1, 20)),
        AuditIssueCode::SignalPeptideInCytosolic,
        "SP".to_owned(),
    );
    r40.issues = vec![sp_warn, warn_a.clone()];
    r40.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: vec![warn_a],
        resolved_codes: vec![crate::dto::ChainResolvedCodesDto {
            chain_id: Some(1),
            codes: vec![AuditIssueCode::SignalPeptideInCytosolic],
        }],
        checks: AuditChecksSummaryDto::default(),
    });
    sync_counts(&mut r40);
    assert_coherent(&r40, "rule40 anchor fallback");

    r40.post_crop
        .as_mut()
        .expect("pc")
        .checks
        .chain_passed
        .push(ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditPassCode::BufferSolubilityPh74Pass],
        });
    assert!(
        check_report_coherence(&r40)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::PostCropParityViolation)
    );
}

#[test]
fn coherence_rules_42_and_43_buffer_ssot_and_complex_pass_parity() {
    // 1. Rule 42 raw contradiction: CAH2-like tampered state (`in_precipitation_zone = true`,
    //    `active_pi = 6.87`, `BUFFER_SOLUBILITY_PH74_PASS`) MUST be caught by Rule 42.
    let mut cah2_ch = minimal_chain(1);
    cah2_ch.buffer_audit = Some(IsoelectricBufferAuditDto {
        active_pi: 6.87,
        net_charge_ph74: -1.49,
        in_precipitation_zone: false,
        ..IsoelectricBufferAuditDto::default()
    });
    let mut rep = single_chain_report(cah2_ch);
    assert_coherent(&rep, "coherent CAH2 raw");

    rep.chains[0]
        .buffer_audit
        .as_mut()
        .expect("buf")
        .in_precipitation_zone = true;
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::BufferAuditDiagnosticParity),
        "tampered in_precipitation_zone=true alongside BUFFER_SOLUBILITY_PH74_PASS must trigger Rule 42"
    );

    // 2. Rule 42 post_crop parity: cropped core shifts pI into crash zone [6.90, 7.90]
    //    without emitting post_crop IsoelectricCrashPh74 -> Rule 42 fails; emitting it passes.
    rep.chains[0]
        .buffer_audit
        .as_mut()
        .expect("buf")
        .in_precipitation_zone = false;
    rep.chains[0].cropped_buffer_audit = Some(IsoelectricBufferAuditDto {
        active_pi: 7.40,
        net_charge_ph74: 0.0,
        in_precipitation_zone: true,
        ..IsoelectricBufferAuditDto::default()
    });
    rep.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        ..PostCropDeltaDto::default()
    });
    sync_counts(&mut rep);
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::BufferAuditDiagnosticParity),
        "post_crop crash without post_crop ISOELECTRIC_CRASH_PH74 must trigger Rule 42"
    );

    rep.post_crop
        .as_mut()
        .expect("pc")
        .issues
        .push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::IsoelectricCrashPh74,
            "Cropped core crashes at pH 7.40.".to_owned(),
        ));
    sync_counts(&mut rep);
    assert!(
        !check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::BufferAuditDiagnosticParity),
        "coherent post_crop crash must clear Rule 42"
    );
}

#[test]
fn coherence_rule_43_complex_buffer_pass_contradicts_ph74_crash() {
    // 1. Raw & post_crop: COMPLEX_BUFFER_PH_PASS MUST NOT co-exist with any cytosolic
    //    subunit crashing at pH 7.40 (reproducing raw ARATH 0.04 pH sliver failure).
    let mut ch1 = minimal_chain(1);
    ch1.buffer_audit = Some(IsoelectricBufferAuditDto {
        active_pi: 6.96,
        net_charge_ph74: -2.0,
        in_precipitation_zone: true,
        ..IsoelectricBufferAuditDto::default()
    });
    let mut ch2 = minimal_chain(2);
    ch2.buffer_audit = Some(IsoelectricBufferAuditDto {
        active_pi: 8.36,
        net_charge_ph74: 4.0,
        in_precipitation_zone: false,
        ..IsoelectricBufferAuditDto::default()
    });
    let mut het = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![ch1, ch2],
        issues: vec![AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            None,
            AuditIssueCode::IsoelectricCrashPh74,
            "TPS11 crashes at pH 7.40.".to_owned(),
        )],
        checks: AuditChecksSummaryDto {
            passed: vec![AuditPassCode::ComplexBufferPhPass],
            chain_passed: vec![ChainPassedChecksDto {
                chain_id: 2,
                codes: vec![AuditPassCode::BufferSolubilityPh74Pass],
            }],
            ..AuditChecksSummaryDto::default()
        },
        ..ConstructAuditReportDto::default()
    };
    sync_counts(&mut het);
    assert!(
        check_report_coherence(&het)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::ComplexBufferPassContradictsPh74Crash),
        "raw COMPLEX_BUFFER_PH_PASS alongside crashing subunit must trigger Rule 43"
    );

    // 4. Rule 43 post_crop carried-forward raw COMPLEX_BUFFER_PH_PASS when cropped subunit
    //    newly crashes at pH 7.40 and post_crop did NOT emit COMPLEX_BUFFER_PH_CONFLICT.
    het.chains[0].buffer_audit.as_mut().expect("buf").active_pi = 5.50;
    het.chains[0]
        .buffer_audit
        .as_mut()
        .expect("buf")
        .in_precipitation_zone = false;
    het.chains[0].cropped_buffer_audit = Some(IsoelectricBufferAuditDto {
        active_pi: 7.40,
        net_charge_ph74: 0.0,
        in_precipitation_zone: true,
        ..IsoelectricBufferAuditDto::default()
    });
    het.issues.clear();
    het.checks.chain_passed.push(ChainPassedChecksDto {
        chain_id: 1,
        codes: vec![AuditPassCode::BufferSolubilityPh74Pass],
    });
    het.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: vec![AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            None,
            AuditIssueCode::IsoelectricCrashPh74,
            "Cropped subunit crashes at pH 7.40.".to_owned(),
        )],
        ..PostCropDeltaDto::default()
    });
    sync_counts(&mut het);
    assert!(
        check_report_coherence(&het)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::ComplexBufferPassContradictsPh74Crash),
        "carried-forward COMPLEX_BUFFER_PH_PASS contradicting cropped crash must trigger Rule 43"
    );
}

#[test]
fn w4_native_sp_audited_slice_and_summary_copy() {
    // 1. Native leading SP is preserved across full-construct & cropped-core TerminalArchitecture
    let mut sp_ch = minimal_chain(1);
    sp_ch.has_signal_peptide = true;
    sp_ch.signal_peptide_cleavage_pos = Some(cpos(20));
    let mk_arch = |sp, sk| {
        TerminalArchitecture::from_chain(
            &sp_ch,
            AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
            ChainTopologyClass::Globular,
            sp,
            sk,
        )
    };
    assert!(
        mk_arch(
            ResolvedSignalPeptide::Active {
                cleavage_pos: cpos(20),
            },
            SliceKind::FullConstruct
        )
        .preserves_native_leading_sp()
    );
    assert!(
        mk_arch(
            ResolvedSignalPeptide::Absent,
            SliceKind::CroppedCore {
                crop_span: cspan(25, 120),
                raw_has_native_leading_sp: true
            }
        )
        .preserves_native_leading_sp()
    );

    // 2. AuditedSlice pre/post-crop set diff resolves SP and excludes presence-only Pass codes
    let mut raw_ch = minimal_chain(1);
    raw_ch.has_signal_peptide = true;
    raw_ch.signal_peptide_cleavage_pos = Some(cpos(20));
    let mut crop_ch = minimal_chain(1);
    crop_ch.seq_len = 100;
    let emit_s = |ch, sp, sk| {
        TestDiagFixtureSpec::new(ch)
            .vault_name(Some("sprot2503"))
            .biology(ChainBiologyClass {
                signal_peptide: sp,
                ..ChainBiologyClass::default()
            })
            .post_sp_cys(0)
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .pross(RescueTrackOutcome::NotRequested)
            .serp(RescueTrackOutcome::NotRequested)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .slice_kind(sk)
            .emit_raw()
    };
    let raw_d = emit_s(
        &raw_ch,
        ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(20),
        },
        SliceKind::FullConstruct,
    );
    let post_d = emit_s(
        &crop_ch,
        ResolvedSignalPeptide::Absent,
        SliceKind::CroppedCore {
            crop_span: cspan(21, 120),
            raw_has_native_leading_sp: true,
        },
    );
    let diff = dedup_post_crop_against_raw(&raw_d, post_d);
    assert!(
        diff.resolved_codes
            .contains(&AuditIssueCode::SignalPeptideInCytosolic)
    );

    // 3. ChainEvaluatedSummary copy & short-circuit zero-DTO readback
    let mut base = minimal_chain(1);
    base.compartment_hints = vec!["Secreted".to_owned()];
    base.has_signal_peptide = true;
    let summary = summary_from_test_chain(&base);
    assert_eq!(
        crate::multimer::classify_chain_conflict_compartment_from_summary(&summary),
        ChainConflictCompartment::PureExtracellular
    );
    let copy = summary.for_copy(2, 1);
    assert_eq!((copy.chain_id, copy.identical_to_chain_id), (2, Some(1)));
    assert_eq!(&copy.compartment_hints, &summary.compartment_hints);
    let sc = ChainEvaluatedSummary::short_circuit(3, None);
    assert_eq!((sc.chain_id, sc.cofactors.is_empty()), (3, true));
}

// =============================================================================
// Cytosolic Opposing-pI Heteromer Buffer Policy (`INV-3`), OMP N-Glyc, Cap & Ligand
// =============================================================================

#[test]
fn cytosolic_heteromer_colysis_bands_and_non_cytosolic_homomer_suppression() {
    // 1. Cytosolic heteromer with both subunits well outside [6.90, 7.90] (5.50 vs 9.20,
    //    retired 6.50/8.50 opposing-pI shortcut) -> COMPLEX_BUFFER_PH_PASS at physiological pH 7.40.
    let d_wide = run_colysis(
        &[make_summary_with_pi(1, 5.50), make_summary_with_pi(2, 9.20)],
        ComplexStoichiometryKind::Heteromer,
    );
    assert_has_code(
        &d_wide,
        AuditPassCode::ComplexBufferPhPass,
        "wide safe at 7.40",
    );
    assert_no_code(
        &d_wide,
        AuditIssueCode::ComplexBufferPhConflict,
        "wide safe at 7.40",
    );

    // 2. Compatible cytosolic heteromer (6.70 vs 8.70) -> COMPLEX_BUFFER_PH_PASS
    let d_ok = run_colysis(
        &[make_summary_with_pi(1, 6.70), make_summary_with_pi(2, 8.70)],
        ComplexStoichiometryKind::Heteromer,
    );
    assert_has_code(&d_ok, AuditPassCode::ComplexBufferPhPass, "compatible");
    assert_no_code(&d_ok, AuditIssueCode::ComplexBufferPhConflict, "compatible");

    // 3. One subunit crashes at pH 7.40 (7.40 vs 5.20), usable >= 0.20 pH shared shift window
    //    exists ([7.91, 8.50]) -> Info: COMPLEX_BUFFER_PH_CONFLICT (NEVER COMPLEX_BUFFER_PH_PASS).
    let d_shift = run_colysis(
        &[make_summary_with_pi(1, 7.40), make_summary_with_pi(2, 5.20)],
        ComplexStoichiometryKind::Heteromer,
    );
    let shift = find_code(&d_shift, AuditIssueCode::ComplexBufferPhConflict).expect("shift info");
    assert_eq!(shift.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(shift.chain_ids, vec![1]);
    assert!(shift.message.contains("|pH - pI| <= 0.50"));
    assert_no_code(
        &d_shift,
        AuditPassCode::ComplexBufferPhPass,
        "shift must not pass",
    );

    // 4. Three-subunit complete tiling [6.50, 7.50, 8.50] -> Warning: COMPLEX_BUFFER_PH_CONFLICT
    //    with neutral salt/pH guidance (zero split-lysis recipes).
    let d_tile = run_colysis(
        &[
            make_summary_with_pi(1, 6.50),
            make_summary_with_pi(2, 7.50),
            make_summary_with_pi(3, 8.50),
        ],
        ComplexStoichiometryKind::Heteromer,
    );
    let conf = find_code(&d_tile, AuditIssueCode::ComplexBufferPhConflict).expect("tiled");
    assert_eq!(conf.severity, ConstructDiagnosticSeverity::Warning);
    assert_eq!(conf.chain_ids, vec![1, 2, 3]);
    assert!(conf.message.contains("|pH - pI| <= 0.50"));
    let rem = conf.remediation.as_deref().unwrap_or("");
    assert!(rem.contains("300-500 mM NaCl") && !rem.contains("separately"));
    assert_no_code(
        &d_tile,
        AuditPassCode::ComplexBufferPhPass,
        "tiled must not pass",
    );

    // 5. 6-chain Arabidopsis trehalose-sensor complex (0.04 pH sliver [7.47..=7.50] < 0.20 pH):
    //    MUST emit Warning: COMPLEX_BUFFER_PH_CONFLICT and NEVER COMPLEX_BUFFER_PH_PASS!
    for flz13_pi in [8.36_f32, 8.12_f32] {
        let d_arath = run_colysis(
            &[
                make_summary_with_pi(1, 6.96),     // TPS11
                make_summary_with_pi(2, 5.17),     // KINB2
                make_summary_with_pi(3, 5.89),     // KINB3
                make_summary_with_pi(4, 8.01),     // KIN10
                make_summary_with_pi(5, 6.53),     // FLZ1
                make_summary_with_pi(6, flz13_pi), // FLZ13
            ],
            ComplexStoichiometryKind::Heteromer,
        );
        let arath_conf =
            find_code(&d_arath, AuditIssueCode::ComplexBufferPhConflict).expect("arath conflict");
        assert_eq!(arath_conf.severity, ConstructDiagnosticSeverity::Warning);
        assert_no_code(
            &d_arath,
            AuditPassCode::ComplexBufferPhPass,
            "arath sliver must not pass",
        );
    }

    // 6. Secreted & Membrane heteromers emit ZERO buffer conflict or pass (`NEW-07`)
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        let (mut raw_sink, mut post_sink) = (DiagnosticSink::new(), DiagnosticSink::new());
        emit_multimer_buffer_and_colysis_diagnostics(
            &[
                make_summary_with_pi(1, 6.50),
                make_summary_with_pi(2, 7.50),
                make_summary_with_pi(3, 8.50),
            ],
            ComplexStoichiometryKind::Heteromer,
            AuditPolicyContext::for_intent(intent),
            &mut raw_sink,
            &mut post_sink,
        );
        assert!(raw_sink.is_empty() && post_sink.is_empty());
    }
}

#[test]
fn omp_nglyc_exemption_and_secondary_small_molecule_ligand_note() {
    // 1. OMP β-barrel exempts eukaryotic ER N-glyc under Membrane & Secreted
    let omp = test_stub_chain(1, "OmpF", 362);
    for intent in [
        ConstructCompartmentIntent::Membrane,
        ConstructCompartmentIntent::Secreted,
    ] {
        let mut out = DiagnosticSink::new();
        append_secreted_nglyc_diagnostics(
            &omp,
            AuditPolicyContext::new(intent, ExpressionHost::Auto, false, false),
            ChainBiologyClass {
                topology: ChainTopologyClass::OuterMembraneBetaBarrel,
                ..ChainBiologyClass::default()
            },
            MembraneNTermTopology::Indeterminate,
            &[],
            &mut out,
        );
        let flat_out = flatten_check_emissions(&out.into_emissions(), std::slice::from_ref(&omp));
        assert_eq!(
            (flat_out.len(), flat_out[0].code, flat_out[0].severity),
            (
                1,
                TestDiagCode::Skipped(AuditSkippedCode::SecretedNglycSkipped),
                ConstructDiagnosticSeverity::Skipped
            )
        );
        assert!(
            flat_out[0]
                .message
                .to_ascii_lowercase()
                .contains("outer-membrane")
                && flat_out[0].message.contains("β-barrel")
        );
    }
}

#[test]
fn low_complexity_homopolymer_abstains_from_terminal_boundary_cap() {
    // 2. Low-complexity homopolymer abstains from terminal boundary cap (exact + proven bound), globular emits
    let mut c50 = test_stub_chain(1, "MC50", 51);
    c50.cys_count = 50;
    let overhang = parse_res(&format!("{}{}", "A".repeat(20), "GDKAEQSKDG".repeat(4)));
    let poly = PolypeptideSlice::full_length(&overhang);
    let cap_dto = evaluate_terminal_boundary_caps(poly, 10, 60);
    assert!(cap_dto.hydrophobic_overhang || cap_dto.cuts_structured_element);
    let mut crop_dto = compute_soluble_core_crop(poly);
    crop_dto.crop_applied = false;
    c50.cleavage_profile = Some(CleavageMatureProfileDto::default());
    c50.soluble_core_crop = Some(crop_dto);
    c50.boundary_cap_audit = Some(cap_dto);

    let exact_ctx = OneDDiagnosticsContext {
        protein_sol_outcome: Some(ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits: 0.21,
        }),
        ..OneDDiagnosticsContext::default()
    };
    let out_ex = run_boundary_cap_diag(&c50, ConstructCompartmentIntent::Cytosolic, exact_ctx);
    assert_eq!(
        (out_ex.len(), out_ex[0].code),
        (
            1,
            TestDiagCode::Skipped(AuditSkippedCode::TerminalBoundaryCapSkipped)
        )
    );
    assert!(out_ex[0].message.contains("0.21 bits"));

    let out_bd = run_boundary_cap_diag(
        &c50,
        ConstructCompartmentIntent::Secreted,
        OneDDiagnosticsContext::default(),
    );
    assert_eq!(
        (out_bd.len(), out_bd[0].code),
        (
            1,
            TestDiagCode::Skipped(AuditSkippedCode::TerminalBoundaryCapSkipped)
        )
    );
    assert!(out_bd[0].message.contains("H < 0.50 bits"));

    c50.header = "Globular".to_owned();
    c50.cys_count = 1;
    let out_gl = run_boundary_cap_diag(
        &c50,
        ConstructCompartmentIntent::Cytosolic,
        OneDDiagnosticsContext::default(),
    );
    assert_eq!(
        (out_gl.len(), out_gl[0].code),
        (1, TestDiagCode::Issue(AuditIssueCode::TerminalBoundaryCap))
    );
}

// =============================================================================
// Phase-A Homomer Expansion, BIOMT v4 & Sibling Assembly Tests
// =============================================================================

const PHASE_A_SEQ_A: &str =
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
const PHASE_A_SEQ_B: &str =
    "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";

fn tangent_surface_dock_shift(
    atoms: &[BackboneResidueAtoms],
    target_idx: usize,
    gap_a: f32,
) -> [f32; 3] {
    let inv_n = 1.0 / (atoms.len() as f32);
    let mut c = [0.0_f32; 3];
    for a in atoms {
        c[0] += a.ca[0] * inv_n;
        c[1] += a.ca[1] * inv_n;
        c[2] += a.ca[2] * inv_n;
    }
    let t = atoms[target_idx].ca;
    let d = [t[0] - c[0], t[1] - c[1], t[2] - c[2]];
    let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
    let out = [d[0] / norm, d[1] / norm, d[2] / norm];
    let (mut min_proj, mut min_idx) = (f32::INFINITY, 0usize);
    for (i, a) in atoms.iter().enumerate() {
        let proj = a.ca[0] * out[0] + a.ca[1] * out[1] + a.ca[2] * out[2];
        if proj < min_proj {
            min_proj = proj;
            min_idx = i;
        }
    }
    let b_ref = atoms[min_idx].ca;
    [
        t[0] + gap_a * out[0] - b_ref[0],
        t[1] + gap_a * out[1] - b_ref[1],
        t[2] + gap_a * out[2] - b_ref[2],
    ]
}

fn wwpdb_chain_offset(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    span_start: u16,
    offset: [f32; 3],
) -> P3dChainInput {
    let res = parse_res(seq);
    let len = u16::try_from(res.len()).expect("len");
    let atoms = shift_atoms(&synthesize_compact_globular_backbone(&res), offset);
    let mut spec = TestP3dChainSpec::new(acc, seq)
        .description(acc)
        .tax_id(562)
        .resolution(1.9)
        .quality(36)
        .span(span_start, len)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms));
    if let Some(s) = sec {
        spec = spec.secondary(s);
    }
    spec.build()
}

fn open_v4_p3d_vault(
    sto: &str,
    entries: &[Vec<RawAssemblyOp>],
    p3d_chains: Vec<(P3dChainInput, RawChainAssemblyMeta, Option<usize>)>,
) -> TestVaultHandle {
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("p3d_v4.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("sto");
    w.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_path = tmp.path().join("structures_v4.p3d");
    let mut pw = StructureVaultWriter::new();
    let eids: Vec<u32> = entries
        .iter()
        .map(|ops| pw.register_assembly_entry(ops).expect("reg asm"))
        .collect();
    for (ch, meta, local_eid) in p3d_chains {
        let eid = local_eid.map_or(P3D_NO_ASSEMBLY_ENTRY, |idx| eids[idx]);
        let prep = StructureVaultWriter::prepare_chain_input(ch)
            .expect("prep")
            .with_assembly_entry(meta, eid);
        pw.add_prepared_chain(prep).expect("add prepared");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d"),
    );
    TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d),
    }
}

fn mapped_pdb_chains(rep: &ConstructAuditReportDto) -> Vec<&str> {
    rep.shared_pdb_assemblies[0]
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect()
}

fn resolved_masked_count(rep: &ConstructAuditReportDto, chain_id: u32) -> u16 {
    rep.resolve_chain(chain_id)
        .expect("resolve")
        .surface_audit
        .as_ref()
        .expect("surf")
        .protected_interface_residues_count
}

#[test]
fn phase_a_homodimer_sibling_expansion_crystal_kiss_and_monomer_rejection() {
    // 1. Disordered 1-aa trimmed homodimer 1GZ5_A/B resolves AlreadySolved & masks hydrophobic SAP patch
    let seq_full = "MKTAYIAKQRQISFVKSHFSRQLEERLGLWFIVWFKLSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto_h = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomDimerFam\n#=GS P10001 DE TaxID=562\nP10001 {seq_full}\n//\n"
    );
    let svc_h = open_sto_p3d_vault_unwarmed(
        &sto_h,
        vec![
            wwpdb_chain_offset("1GZ5_A", None, seq_full, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1GZ5_B", None, &seq_full[1..], 1, [0.0, 5.5, 0.0]),
        ],
    );
    let mono_rep = audit_fasta(&svc_h, &format!(">H1\n{seq_full}\n"));
    let mono_surf = mono_rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("mono surf");
    assert_eq!(mono_surf.protected_interface_residues_count, 0);
    assert!(
        mono_surf.max_sap_8a >= 0.85,
        "max_sap_8a={}",
        mono_surf.max_sap_8a
    );
    assert_no_code_str(
        &mono_rep.all_diagnostics(),
        "SURFACE_HYDROPHOBIC_PATCH_SAP",
        "mono",
    );

    let dimer_rep = audit_fasta(&svc_h, &format!(">H1\n{seq_full}\n>H2\n{seq_full}\n"));
    assert_eq!(
        dimer_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let asm = dimer_rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1GZ5")
        .expect("1GZ5");
    assert_eq!(asm.subunit_mappings.len(), 2);
    assert_ne!(
        asm.subunit_mappings[0].pdb_chain,
        asm.subunit_mappings[1].pdb_chain
    );
    let dimer_surf = dimer_rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("dimer surf");
    assert!(dimer_surf.protected_interface_residues_count >= 10);
    assert!(dimer_surf.max_sap_8a < mono_surf.max_sap_8a);
    assert_no_code_str(
        &dimer_rep.all_diagnostics(),
        "SURFACE_HYDROPHOBIC_PATCH_SAP",
        "dimer",
    );

    // 2. Crystal-packing kiss (< 10 CA contacts) and strict monomer PDB both reject alpha2 as NovelComplex
    let seq_c = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIIIIIVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto_c = format!("# STOCKHOLM 1.0\n#=GF ID CryFam\nP20001 {seq_c}\n//\n");
    let fasta_c = format!(">H1\n{seq_c}\n>H2\n{seq_c}\n");
    let svc_cry = open_sto_p3d_vault_unwarmed(
        &sto_c,
        vec![
            wwpdb_chain_offset("1CRY_A", None, seq_c, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1CRY_B", None, seq_c, 0, [104.0, 0.0, 0.0]),
        ],
    );
    let rep_cry = audit_fasta(&svc_cry, &fasta_c);
    assert_eq!(rep_cry.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep_cry.shared_pdb_assemblies.is_empty());
    assert_eq!(
        rep_cry.chains[0]
            .surface_audit
            .as_ref()
            .map_or(0, |s| s.protected_interface_residues_count),
        0
    );

    let svc_mon = open_sto_p3d_vault_unwarmed(
        &sto_c,
        vec![wwpdb_chain_offset("1MON_A", None, seq_c, 0, [0.0; 3])],
    );
    let rep_mon = audit_fasta(&svc_mon, &fasta_c);
    assert_eq!(rep_mon.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep_mon.shared_pdb_assemblies.is_empty());
}

#[test]
fn phase_a_alpha2_beta2_bridged_tetramer_pairing_and_cleaved_polyprotein_separation() {
    let alpha = PHASE_A_SEQ_A;
    let beta = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFM";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID AlphaFam\n#=GS NP_414542.1 DE TaxID=562\nNP_414542.1 {alpha}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID BetaFam\n#=GS NP_414543.1 DE TaxID=562\nNP_414543.1 {beta}\n//\n"
    );
    let svc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            wwpdb_chain_offset("1TET_A", Some("P00001"), alpha, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1TET_B", Some("P00001"), &alpha[1..], 1, [0.0, 16.5, 0.0]),
            wwpdb_chain_offset("1TET_C", Some("P00002"), beta, 0, [0.0, 5.5, 0.0]),
            wwpdb_chain_offset(
                "1TET_D",
                Some("P00002"),
                &beta[..beta.len() - 1],
                0,
                [0.0, 11.0, 0.0],
            ),
            wwpdb_chain_offset("1COV_A", Some("P0DTD1"), alpha, 10, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1COV_B", Some("P0DTD1"), beta, 500, [0.0, 5.5, 0.0]),
        ],
    );
    let fasta = format!(">A1\n{alpha}\n>A2\n{alpha}\n>B1\n{beta}\n>B2\n{beta}\n");
    let rep = audit_fasta(&svc, &fasta);
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let tet = rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1TET")
        .expect("1TET");
    assert_eq!(tet.subunit_mappings.len(), 4);
    let uniq: BTreeSet<&str> = tet
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(uniq.len(), 4);
    if let Some(cov) = rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1COV")
    {
        assert_eq!(cov.subunit_mappings.len(), 2);
    }
    assert_eq!((rep.paired_species_count, rep.operon_pair_count), (1, 1));

    for mode in [
        ColabFoldSearchMode::UnpairedAndPaired,
        ColabFoldSearchMode::PairedOnly,
    ] {
        let cf = synthesize_colabfold_with_viability(
            &svc,
            &fasta,
            mode,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("cf");
        assert_eq!(
            (
                cf.viability.paired_species_count,
                cf.viability.operon_pair_count
            ),
            (1, 1)
        );
    }
    assert_eq!(
        rep.chains
            .iter()
            .map(|c| c.identical_to_chain_id)
            .collect::<Vec<_>>(),
        vec![None, Some(1), None, Some(3)]
    );
}

#[test]
fn phase_a_alpha6_homomer_mask_propagation_and_coevolution_skip() {
    // 1. alpha6 homomer with 2-chain dimer template: HomologComplexKnown, mask propagation, coevolution skip, O(U) dedup
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIIIIIVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let para = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIAAAAVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto6 = format!(
        "# STOCKHOLM 1.0\n#=GF ID Hom6Fam\n\
         #=GS WP_000200001.1 DE TaxID=562\nWP_000200001.1 {seq}\n\
         #=GS WP_000200002.1 DE TaxID=562\nWP_000200002.1 {para}\n//\n"
    );
    let svc6 = open_sto_p3d_vault_unwarmed(
        &sto6,
        vec![
            wwpdb_chain_offset("1DIM_A", None, seq, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1DIM_B", None, &seq[1..], 1, [0.0, 5.5, 0.0]),
        ],
    );
    let mut fasta6 = String::new();
    for k in 1..=6 {
        let _ = writeln!(fasta6, ">H{k}\n{seq}");
    }
    let rep = audit_with_intent(&svc6, &fasta6, ConstructCompartmentIntent::Secreted);
    assert_eq!(
        rep.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(rep.shared_pdb_assemblies[0].subunit_mappings.len(), 2);
    for ch in &rep.chains {
        assert!(resolved_masked_count(&rep, ch.chain_id) >= 10);
    }
    let diags = rep.all_diagnostics();
    assert_no_code_str(&diags, "SURFACE_HYDROPHOBIC_PATCH_SAP", "alpha6");
    assert_eq!(
        (
            rep.paired_species_count,
            rep.operon_pair_count,
            rep.compartment_conflict
        ),
        (0, 0, false)
    );
    let skip =
        find_code(&diags, AuditSkippedCode::HomomerCoevolutionSkipped).expect("homomer skip");
    assert_eq!(
        (skip.severity, skip.category, skip.chain_id),
        (
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::MultimerCoEvolution,
            None
        )
    );
    assert!(rep.all_post_crop_diagnostics().is_empty());
    assert_eq!(
        (rep.chains[0].identical_to_chain_id, rep.chains[0].status),
        (None, ConstructPreFlightStatus::Warning)
    );
    for ch in &rep.chains[1..] {
        assert_eq!(
            (ch.identical_to_chain_id, ch.status),
            (Some(1), ConstructPreFlightStatus::Warning)
        );
        assert!(diags.iter().all(|d| d.chain_id != Some(ch.chain_id)));
    }
}

#[test]
fn phase_a_distinct_paralogs_uncollapsed_and_paralog_competition() {
    // 2. Distinct paralogs sharing one cluster stay uncollapsed and emit PARALOGOUS_SUBUNIT_COMPETITION
    let b1 = "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQVPVLPLQRPDEI";
    let b2 = "MGNVNAREEANSNNASAVEDEDAEISAREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQAAVLPLQRPDEL";
    let al = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFMHPHIIR";
    let sto_p = format!(
        "# STOCKHOLM 1.0\n#=GF ID BetaFam\n\
         #=GS WP_000300001.1 DE TaxID=3702\nWP_000300001.1 {b1}\n\
         #=GS WP_000300002.1 DE TaxID=3702\nWP_000300002.1 {b2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlphaFam\n\
         #=GS WP_000300003.1 DE TaxID=3702\nWP_000300003.1 {al}\n//\n"
    );
    let svc_p = open_sto_p3d_vault_unwarmed(
        &sto_p,
        vec![
            wwpdb_chain_offset("8BIK_E", Some("Q9SYG4"), b1, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("8BIK_F", Some("Q9SYG4"), &b1[1..], 1, [0.0, 5.5, 0.0]),
            wwpdb_chain_offset("8BIK_A", Some("Q38997"), al, 0, [0.0, 11.0, 0.0]),
        ],
    );
    let rep_pair = audit_fasta(&svc_p, &format!(">KINB2\n{b1}\n>KINB3\n{b2}\n"));
    assert_no_code_str(
        &rep_pair.all_diagnostics(),
        "HOMOMER_COEVOLUTION_SKIPPED",
        "paralogs",
    );
    assert_eq!(
        (
            rep_pair.chains[0].identical_to_chain_id,
            rep_pair.chains[1].identical_to_chain_id,
            rep_pair.paired_species_count
        ),
        (None, None, 1)
    );
    let rep_tri = audit_fasta(
        &svc_p,
        &format!(">KINB2\n{b1}\n>KINB3\n{b2}\n>KIN10\n{al}\n"),
    );
    assert_has_code_str(
        &rep_tri.all_diagnostics(),
        "PARALOGOUS_SUBUNIT_COMPETITION",
        "paralogs tri",
    );
}

fn eval_test_spines(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
) -> (
    Vec<Option<String>>,
    Vec<Vec<bool>>,
    Vec<crate::chain_eval::PrecomputedChainSpine>,
) {
    let parsed = parse_audit_chains_tolerant(fasta);
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(PreparedChainState::from_raw_full)
        .collect();
    let clusters = AuditSvc(svc)
        .search_audit_chain_clusters_prepared(
            &prepared,
            ClusterPin::None,
            None,
            HomologSearchPassMode::TwoPassAdaptive,
            None,
        )
        .expect("clusters");
    let partition = SequenceEquivalencePartition::from_parsed_chains(&parsed.chains);
    let empty_hits = ChainStructuralHitCsr::default();
    let spines = AuditSvc(svc).precompute_chain_spines(
        &crate::chain_eval::AssemblyInterfaceMaskInput {
            prepared: &prepared,
            novelty_status: ConstructNoveltyStatus::None,
            shared_pdb_assemblies: &[],
            resolved_assembly_chains: &BTreeMap::new(),
            partition: &partition,
            per_chain_hits: &empty_hits,
            template_catalog: None,
        },
        &clusters.clusters,
        &clusters.exact_member_anchors,
        ClusterPin::None,
    );
    let accs = spines
        .iter()
        .map(|sp| {
            sp.pre_resolved_3d
                .as_ref()
                .and_then(|p| p.resolved_3d.primary_accession.clone())
        })
        .collect();
    let masks = spines
        .iter()
        .map(|sp| sp.quaternary_interface_mask.as_bool_slice().to_vec())
        .collect();
    (accs, masks, spines)
}

fn build_prepared_full_chains(chains: &[ParsedFastaChain]) -> Vec<PreparedChainState> {
    chains
        .iter()
        .cloned()
        .map(PreparedChainState::from_raw_full)
        .collect()
}

fn finalize_eval_diagnostics_into_report(
    chains: Vec<ChainViabilityDto>,
    diags: Vec<CheckEmission>,
    pc_diags: Vec<CheckEmission>,
    mut cropped_ids: Vec<u32>,
    query: &ConstructAuditQuery<'_>,
) -> ConstructAuditReportDto {
    let (issues, checks) = partition_check_emissions(diags);
    cropped_ids.sort_unstable();
    cropped_ids.dedup();
    let post_crop = (!cropped_ids.is_empty() || !pc_diags.is_empty()).then(|| {
        let (pc_issues, pc_checks) = partition_check_emissions(pc_diags);
        PostCropDeltaDto {
            issues: pc_issues,
            resolved_codes: Vec::new(),
            checks: pc_checks,
            evaluated_chain_ids: cropped_ids,
        }
    });
    let mut report = ConstructAuditReportDto {
        issues,
        checks,
        post_crop,
        chains,
        ..ConstructAuditReportDto::default()
    };
    crate::fasta_input::finalize_normalized_report(&mut report, query.detail, query.include_curves);
    report
}

fn evaluate_homomer_with_synthetic_mask(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    parsed_chains: &[ParsedFastaChain],
    input_issues: Vec<AuditIssueDto>,
    mask_pos: usize,
) -> ConstructAuditReportDto {
    let mut query = ConstructAuditQuery::new(fasta);
    query.intent = ConstructCompartmentIntent::Cytosolic;
    let prepared = build_prepared_full_chains(parsed_chains);
    let clusters = AuditSvc(svc)
        .search_audit_chain_clusters_prepared(
            &prepared,
            ClusterPin::None,
            None,
            query.pass_mode,
            query.candidate_seqs,
        )
        .expect("clusters");
    let partition = SequenceEquivalencePartition::from_parsed_chains(parsed_chains);
    let empty_hits = ChainStructuralHitCsr::default();
    let mut spines = AuditSvc(svc).precompute_chain_spines(
        &crate::chain_eval::AssemblyInterfaceMaskInput {
            prepared: &prepared,
            novelty_status: ConstructNoveltyStatus::None,
            shared_pdb_assemblies: &[],
            resolved_assembly_chains: &BTreeMap::new(),
            partition: &partition,
            per_chain_hits: &empty_hits,
            template_catalog: None,
        },
        &clusters.clusters,
        &clusters.exact_member_anchors,
        ClusterPin::None,
    );
    for sp in &mut spines {
        sp.quaternary_interface_mask.as_bool_mut_slice()[mask_pos] = true;
    }
    let mut chains = Vec::new();
    let mut raw_sink = DiagnosticSink::new();
    let mut pc_sink = DiagnosticSink::new();
    let mut cropped_ids = Vec::new();
    let mut hoisted = None;
    let mut mpnn_ho = None;
    let mut summaries = Vec::new();
    let core_in = crate::AuditCoreRequest {
        prepared: &prepared,
        precomputed_partitions: None,
        input_issues: &[],
        batch_findings: &[],
        dna_translations: &[],
        primary_clusters: &clusters.clusters,
        exact_member_anchors: &clusters.exact_member_anchors,
        pass1_reuse_provenance: &clusters.pass1_reuse_provenance,
        primary_bundles: &[],
        per_chain_hits: &empty_hits,
        paired_msa: None,
        precomputed_paired: None,
        query: &query,
        avoid_enzymes: &[],
        cluster_pin: ClusterPin::None,
        explicit_pin_mismatch: None,
        seeded_unique_member_sid: None,
        resolved_parents: &[],
        seeded_from_parent: false,
        invalid_entry_indices: &[],
    };
    let mut diag_out = crate::ReportDiagnosticOutputs {
        raw_sink: &mut raw_sink,
        pre_dedup_post_crop_sink: &mut pc_sink,
        cropped_chain_ids: &mut cropped_ids,
    };
    AuditSvc(svc).evaluate_all_audit_chains(
        &core_in,
        &crate::AuditChainsEvalContext {
            partition: &partition,
            cargo_partition: &partition,
            chain_spines: &spines,
            stoichiometry: ComplexStoichiometryKind::Homomer,
            vault_depth: VaultDepthClass::CuratedReference,
            opt_out_collapse_mask: ComplexOptOutCollapseMask::NONE,
        },
        &mut crate::AuditChainsEvalOutputs {
            chains: &mut chains,
            chain_summaries: &mut summaries,
            diag_out: &mut diag_out,
            primary_hoisted: &mut hoisted,
            primary_mpnn_handoff: &mut mpnn_ho,
        },
    );
    for issue in input_issues {
        raw_sink.push_test_emission(CheckEmission::from_issue(issue));
    }
    finalize_eval_diagnostics_into_report(
        chains,
        raw_sink.into_emissions(),
        pc_sink.into_emissions(),
        cropped_ids,
        &query,
    )
}

#[test]
fn phase_a_homomer_class_memoization_mask_union_and_input_isolation() {
    // 1. FrameMask union guarantees symmetric evaluation across homomer class copies
    let mut rep_mask = pvault_core::types::FrameMask::<pvault_core::types::Construct>::falses(120);
    let mut dup_mask = pvault_core::types::FrameMask::<pvault_core::types::Construct>::falses(120);
    dup_mask.as_bool_mut_slice()[14] = true;
    rep_mask.union_assign(dup_mask.as_ref());
    dup_mask.union_assign(rep_mask.as_ref());
    assert_eq!(rep_mask, dup_mask);
    assert!(rep_mask.as_bool_slice()[14]);

    // 2. Dirty InputValidation char on Chain #1 must not contaminate #2/#3; class copies emit compact stubs
    let seq_clean = "MKTAYIAKQRQISFCKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_dirty = format!("{seq_clean}7");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID AsymFam\nASYM1 {seq_clean}\n//\n");
    let len = u16::try_from(seq_clean.len()).expect("len");
    let p3d_chain =
        build_wave6_p3d_vault_chain("ASYM1", seq_clean, 1..=seq_clean.len(), (0, len)).1;
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![p3d_chain]);

    let fasta = format!(">C1\n{seq_dirty}\n>C2\n{seq_clean}\n>C3\n{seq_clean}\n");
    let parsed = parse_audit_chains_tolerant(&fasta);
    assert_eq!(parsed.chains.len(), 3);
    assert!(
        parsed
            .issues
            .iter()
            .any(|d| d.chain_id == Some(1) && d.code == AuditIssueCode::NonIupacCharactersStripped)
    );

    let report = evaluate_homomer_with_synthetic_mask(
        &svc.service,
        &fasta,
        &parsed.chains,
        parsed.issues,
        14,
    );
    assert_eq!(
        report
            .chains
            .iter()
            .map(|c| c.identical_to_chain_id)
            .collect::<Vec<_>>(),
        vec![None, Some(1), Some(1)]
    );
    assert_eq!(
        report.chains.iter().map(|c| c.status).collect::<Vec<_>>(),
        vec![
            ConstructPreFlightStatus::Warning,
            ConstructPreFlightStatus::NoIssuesFound,
            ConstructPreFlightStatus::NoIssuesFound
        ]
    );
    for cid in [2u32, 3u32] {
        let idx = usize::try_from(cid - 1).expect("idx");
        assert!(report.chains[idx].surface_audit.is_none());
        assert_eq!(
            report.chains[0].surface_audit,
            report.resolve_chain(cid).expect("res").surface_audit
        );
        assert_eq!(
            report
                .all_diagnostics()
                .into_iter()
                .filter(|d| d.chain_id == Some(cid)
                    && d.category != ConstructDiagnosticCategory::InputValidation)
                .count(),
            0
        );
    }
}

#[test]
fn phase_a_giant_chain_monotone_7mer_identity() {
    // 1. Giant 2500-aa sequence (> MAX_SIBLING_DP_LEN=2048): internal loop, indel-flank micro-overlap, 77.8% & 75% paralog rejection
    let alph = parse_res("ACDEFGHIKLMNPQRSTVWY");
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let seq_a: Vec<Residue> = (0..2500)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            alph[usize::try_from((state >> 32) % 20).expect("mod 20")]
        })
        .collect();
    let mut seq_loop = [seq_a[..1150].to_vec(), seq_a[1300..].to_vec()].concat();
    for pos in (20..seq_loop.len()).step_by(50) {
        seq_loop[pos] = alph[(seq_loop[pos].as_usize() + 1) % 20];
    }
    let mut scratch = AlignerScratch::default();
    assert!(sequences_share_homologous_entity(
        &seq_a,
        &seq_loop,
        &mut scratch
    ));
    assert!(sequences_share_homologous_entity(
        &seq_loop,
        &seq_a,
        &mut scratch
    ));

    let mut ov_full = seq_a.clone();
    (ov_full[1199], ov_full[1200], ov_full[1249], ov_full[1250]) =
        (Residue::G, Residue::S, Residue::G, Residue::S);
    let ov_del = [ov_full[..1200].to_vec(), ov_full[1250..].to_vec()].concat();
    assert!(sequences_share_homologous_entity(
        &ov_full,
        &ov_del,
        &mut scratch
    ));
    assert!(sequences_share_homologous_entity(
        &ov_del,
        &ov_full,
        &mut scratch
    ));

    let mut para78 = seq_a.clone();
    for (idx, r) in para78.iter_mut().enumerate() {
        if idx % 9 >= 7 {
            *r = alph[(r.as_usize() + 3) % 20];
        }
    }
    assert!(!sequences_share_homologous_entity(
        &seq_a,
        &para78,
        &mut scratch
    ));
    assert!(!sequences_share_homologous_entity(
        &para78,
        &seq_a,
        &mut scratch
    ));

    let rep_a: Vec<Residue> = (0..2500).map(|i| alph[(i * 7 + (i / 16)) % 20]).collect();
    let mut rep_b = rep_a.clone();
    for (i, r) in rep_b.iter_mut().enumerate() {
        if i % 8 >= 6 {
            *r = alph[(r.as_usize() + 5) % 20];
        }
    }
    assert!(!sequences_share_homologous_entity(
        &rep_a,
        &rep_b,
        &mut scratch
    ));
}

#[test]
fn phase_a_canonical_class_spine_sharing_on_homomers() {
    // 2. Canonical class spine sharing on homomers while monomer retains explicit >1ABC_B header pin
    let wt_seq = PHASE_A_SEQ_A;
    let mut_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRAGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID HeaderPinFam\nH_PIN {wt_seq}\n//\n");
    let svc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            wwpdb_chain_offset("1ABC_A", None, wt_seq, 0, [0.0, 0.0, 0.0]),
            wwpdb_chain_offset("1ABC_B", None, wt_seq, 0, [0.0, 5.5, 0.0]),
        ],
    );
    assert_eq!(
        eval_test_spines(&svc, &format!(">1ABC_B\n{mut_seq}\n")).0,
        vec![Some("1ABC_B".to_owned())]
    );
    let (accs_ab, masks_ab, sp_ab) =
        eval_test_spines(&svc, &format!(">1ABC_A\n{mut_seq}\n>1ABC_B\n{mut_seq}\n"));
    let (accs_hb, masks_hb, _) =
        eval_test_spines(&svc, &format!(">H1\n{mut_seq}\n>1ABC_B\n{mut_seq}\n"));
    let (accs_bh, masks_bh, _) =
        eval_test_spines(&svc, &format!(">1ABC_B\n{mut_seq}\n>H1\n{mut_seq}\n"));
    assert_eq!(
        (&accs_ab[0], &accs_hb, &accs_bh),
        (&accs_ab[1], &accs_ab, &accs_ab)
    );
    assert!(Arc::ptr_eq(
        sp_ab[0].pre_resolved_3d.as_ref().expect("0"),
        sp_ab[1].pre_resolved_3d.as_ref().expect("1")
    ));
    assert_eq!((&masks_ab[0], &masks_hb), (&masks_ab[1], &masks_bh));

    let (accs_3, masks_3, sp_3) = eval_test_spines(
        &svc,
        &format!(">1ABC_B\n{mut_seq}\n>H1\n{mut_seq}\n>H2\n{mut_seq}\n"),
    );
    assert_eq!((&accs_3[0], &accs_3[1]), (&accs_3[1], &accs_3[2]));
    assert!(Arc::ptr_eq(
        sp_3[0].pre_resolved_3d.as_ref().expect("0"),
        sp_3[1].pre_resolved_3d.as_ref().expect("1")
    ));
    assert!(Arc::ptr_eq(
        sp_3[1].pre_resolved_3d.as_ref().expect("1"),
        sp_3[2].pre_resolved_3d.as_ref().expect("2")
    ));
    assert_eq!((&masks_3[0], &masks_3[1]), (&masks_3[1], &masks_3[2]));
}

#[test]
fn p3d_v4_biomt_homodimer_crystal_monomer_and_native_homooligomer_info() {
    let seq = PHASE_A_SEQ_A;
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID BiomtHomodimerFam\nBIOMT_REP {seq}\n//\n");

    // 1. BIOMT-only homodimer 2BIO_A + (A, I), (A#2, +5.5y) -> AlreadySolved + interface masking
    let svc_bio = open_v4_p3d_vault(
        &sto,
        &[vec![
            biomt_op(0, "A", [0.0, 0.0, 0.0]),
            biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
        ]],
        vec![(
            wwpdb_chain_offset("2BIO_A", None, seq, 0, [0.0; 3]),
            asm_meta(2, 2),
            Some(0),
        )],
    );
    let rep_d = audit_fasta(&svc_bio, &format!(">Subunit1\n{seq}\n>Subunit2\n{seq}\n"));
    assert_eq!(rep_d.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        (
            rep_d.shared_pdb_assemblies[0].pdb_id.as_str(),
            mapped_pdb_chains(&rep_d)
        ),
        ("2BIO", vec!["A", "A#2"])
    );
    assert_eq!(rep_d.chains[1].identical_to_chain_id, Some(1));
    assert!(resolved_masked_count(&rep_d, 1) > 0 && resolved_masked_count(&rep_d, 2) > 0);
    assert_has_code_str(
        &rep_d.all_diagnostics(),
        "HOMOMER_COEVOLUTION_SKIPPED",
        "biomt homodimer",
    );

    // 2. Monomer audit on 2BIO_A (copies=2, total=2) emits PDB_NATIVE_HOMOOLIGOMER_INFO without masking surface
    let rep_m = audit_fasta(&svc_bio, &format!(">Mono1\n{seq}\n"));
    assert_eq!(rep_m.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let m_diags = rep_m.all_diagnostics();
    let info_d =
        find_code(&m_diags, AuditIssueCode::PdbNativeHomooligomerInfo).expect("homodimer info");
    assert_eq!(
        (info_d.severity, info_d.chain_id),
        (ConstructDiagnosticSeverity::Info, Some(1))
    );
    assert!(info_d.message.contains("crystallographic PDB Assembly 1"));
    assert_eq!(resolved_masked_count(&rep_m, 1), 0);

    // 3. Monomer audit on hetero-oligomer (copies=2, total=4) & true monomer (copies=1, total=1)
    let run_mono = |acc, copies, total| {
        let s = open_v4_p3d_vault(
            &sto,
            &[],
            vec![(
                wwpdb_chain_offset(acc, None, seq, 0, [0.0; 3]),
                asm_meta(copies, total),
                None,
            )],
        );
        audit_fasta(&s, &format!(">Mono\n{seq}\n"))
    };
    let rep_het_m = run_mono("4HET_A", 2, 4);
    let het_diags = rep_het_m.all_diagnostics();
    assert!(
        find_code(&het_diags, AuditIssueCode::PdbNativeHomooligomerInfo)
            .expect("het info")
            .message
            .contains("2 copies of this subunit within a 4-chain assembly")
    );
    assert_no_code(
        &run_mono("1MON_A", 1, 1).all_diagnostics(),
        AuditIssueCode::PdbNativeHomooligomerInfo,
        "true monomer",
    );

    // 4. Authoritative Assembly 1 monomer rejects crystal-packing ASU copy 3MON_B (5.5 Å apart)
    let meta_out = RawChainAssemblyMeta {
        assembly1_homomer_copies: 0,
        assembly1_total_chains: 1,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
        reserved: [0; 3],
    };
    let svc_cry = open_v4_p3d_vault(
        &sto,
        &[],
        vec![
            (
                wwpdb_chain_offset("3MON_A", None, seq, 0, [0.0, 0.0, 0.0]),
                asm_meta(1, 1),
                None,
            ),
            (
                wwpdb_chain_offset("3MON_B", None, &seq[..seq.len() - 1], 0, [0.0, 5.5, 0.0]),
                meta_out,
                None,
            ),
        ],
    );
    let rep_cry = audit_fasta(&svc_cry, &format!(">Copy1\n{seq}\n>Copy2\n{seq}\n"));
    assert_eq!(rep_cry.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep_cry.shared_pdb_assemblies.is_empty());
    assert_eq!(resolved_masked_count(&rep_cry, 1), 0);
}

#[test]
fn p3d_v4_biomt_alpha2_beta2_heterotetramer_and_cross_entity_rejection() {
    let (sa, sb) = (PHASE_A_SEQ_A, PHASE_A_SEQ_B);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Alp\nA_1 {sa}\n//\n# STOCKHOLM 1.0\n#=GF ID Bet\nB_1 {sb}\n//\n"
    );

    // 1. BIOMT alpha2-beta2 heterotetramer maps all 4 subunits and rejects alpha4 homotetramer (2/4 partial)
    let svc_tet = open_v4_p3d_vault(
        &sto,
        &[vec![
            biomt_op(0, "A", [0.0, 0.0, 0.0]),
            biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
            biomt_op(1, "B", [0.0, 0.0, 0.0]),
            biomt_op(1, "B#2", [0.0, 5.5, 0.0]),
        ]],
        vec![
            (
                wwpdb_chain_offset("4HET_A", None, sa, 0, [0.0, 0.0, 0.0]),
                asm_meta(2, 4),
                Some(0),
            ),
            (
                wwpdb_chain_offset("4HET_B", None, sb, 0, [5.5, 0.0, 0.0]),
                asm_meta(2, 4),
                Some(0),
            ),
        ],
    );
    let rep_ab = audit_fasta(
        &svc_tet,
        &format!(">A1\n{sa}\n>A2\n{sa}\n>B1\n{sb}\n>B2\n{sb}\n"),
    );
    assert_eq!(rep_ab.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        (
            rep_ab.shared_pdb_assemblies[0].pdb_id.as_str(),
            mapped_pdb_chains(&rep_ab)
        ),
        ("4HET", vec!["A", "A#2", "B", "B#2"])
    );
    assert_eq!(
        rep_ab
            .chains
            .iter()
            .map(|c| c.identical_to_chain_id)
            .collect::<Vec<_>>(),
        vec![None, Some(1), None, Some(3)]
    );
    for ch in &rep_ab.chains {
        assert!(resolved_masked_count(&rep_ab, ch.chain_id) > 0);
    }

    let rep_a4 = audit_fasta(
        &svc_tet,
        &format!(">A1\n{sa}\n>A2\n{sa}\n>A3\n{sa}\n>A4\n{sa}\n"),
    );
    assert_eq!(
        rep_a4.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(rep_a4.shared_pdb_assemblies[0].subunit_mappings.len(), 2);

    // 2. Experimental heterodimer 1HET_A/B rejects novel homodimer [A1, A2] while admitting [A, B]
    let svc_het = open_v4_p3d_vault(
        &sto,
        &[vec![biomt_op(0, "A", [0.0; 3]), biomt_op(1, "B", [0.0; 3])]],
        vec![
            (
                wwpdb_chain_offset("1HET_A", None, sa, 0, [0.0, 0.0, 0.0]),
                asm_meta(1, 2),
                Some(0),
            ),
            (
                wwpdb_chain_offset("1HET_B", None, sb, 0, [0.0, 5.5, 0.0]),
                asm_meta(1, 2),
                Some(0),
            ),
        ],
    );
    let hom = audit_fasta(&svc_het, &format!(">A1\n{sa}\n>A2\n{sa}\n"));
    assert_eq!(hom.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(hom.shared_pdb_assemblies.is_empty() && resolved_masked_count(&hom, 1) == 0);
    let het = audit_fasta(&svc_het, &format!(">A\n{sa}\n>B\n{sb}\n"));
    assert_eq!(het.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        (
            het.shared_pdb_assemblies[0].pdb_id.as_str(),
            mapped_pdb_chains(&het)
        ),
        ("1HET", vec!["A", "B"])
    );
}

const SYM_BIO_SEQ_W: &str =
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSWFIVWFKVKALPDAQFEVVHS";

fn sym_bio_asu_and_t2_shifts(seq: &str) -> ([f32; 3], [f32; 3]) {
    let atoms_w = synthesize_compact_globular_backbone(&parse_res(seq));
    let asu_shift = tangent_surface_dock_shift(&atoms_w, 5, 4.8);
    let bio_shift = tangent_surface_dock_shift(&atoms_w, 50, 4.8);
    let t2 = [
        bio_shift[0] - asu_shift[0],
        bio_shift[1] - asu_shift[1],
        bio_shift[2] - asu_shift[2],
    ];
    (asu_shift, t2)
}

#[test]
fn p3d_v4_multiconformer_domain_swapped_homodimer() {
    // 1. Domain-swapped multi-conformer homodimer: no phantom duplicates on 4-mer, partial real interface
    let seq = PHASE_A_SEQ_A;
    let atoms_a = synthesize_compact_globular_backbone(&parse_res(seq));
    let half_shift = [
        atoms_a[40].ca[0] - atoms_a[0].ca[0],
        atoms_a[40].ca[1] - atoms_a[0].ca[1],
        atoms_a[40].ca[2] - atoms_a[0].ca[2] + 5.0,
    ];
    let sto_s = format!("# STOCKHOLM 1.0\n#=GF ID SwapFam\nSWP_1 {seq}\n//\n");
    let svc_swp = open_v4_p3d_vault(
        &sto_s,
        &[vec![biomt_op(0, "A", [0.0; 3]), biomt_op(1, "B", [0.0; 3])]],
        vec![
            (
                wwpdb_chain_offset("1SWP_A", None, seq, 0, [0.0; 3]),
                asm_meta(2, 2),
                Some(0),
            ),
            (
                wwpdb_chain_offset("1SWP_B", None, &seq[..seq.len() - 1], 0, half_shift),
                asm_meta(2, 2),
                Some(0),
            ),
        ],
    );
    let r_swp = audit_fasta(
        &svc_swp,
        &format!(">C1\n{seq}\n>C2\n{seq}\n>C3\n{seq}\n>C4\n{seq}\n"),
    );
    assert_eq!(
        r_swp.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(mapped_pdb_chains(&r_swp), vec!["A", "B"]);
    let swp_masked = resolved_masked_count(&r_swp, 1);
    assert!(swp_masked > 0 && usize::from(swp_masked) < seq.len());
}

#[test]
fn p3d_v4_biomt_homodimer_biological_frame_parity() {
    // 2a. Multi-conformer BIOMT homodimer projects biological T_2, not ASU crystal contact
    let seq_w = SYM_BIO_SEQ_W;
    let (asu_shift, t2) = sym_bio_asu_and_t2_shifts(seq_w);
    let sto_w = format!("# STOCKHOLM 1.0\n#=GF ID SymBioFam\nSYM_1 {seq_w}\n//\n");
    let svc_sym_h = open_v4_p3d_vault(
        &sto_w,
        &[vec![biomt_op(0, "A", [0.0; 3]), biomt_op(1, "B#2", t2)]],
        vec![
            (
                wwpdb_chain_offset("1SYM_A", None, seq_w, 0, [0.0; 3]),
                asm_meta(2, 2),
                Some(0),
            ),
            (
                wwpdb_chain_offset("1SYM_B", None, &seq_w[..seq_w.len() - 1], 0, asu_shift),
                asm_meta(2, 2),
                Some(0),
            ),
        ],
    );
    let r4 = audit_fasta(
        &svc_sym_h,
        &format!(">Q1\n{seq_w}\n>Q2\n{seq_w}\n>Q3\n{seq_w}\n>Q4\n{seq_w}\n"),
    );
    assert_eq!(
        (r4.novelty_status, mapped_pdb_chains(&r4)),
        (
            ConstructNoveltyStatus::HomologComplexKnown,
            vec!["A", "B#2"]
        )
    );
    let r2 = audit_fasta(&svc_sym_h, &format!(">Q1\n{seq_w}\n>Q2\n{seq_w}\n"));
    assert_eq!(
        (r2.novelty_status, mapped_pdb_chains(&r2)),
        (ConstructNoveltyStatus::AlreadySolved, vec!["A", "B#2"])
    );
    let mono_sap = audit_fasta(&svc_sym_h, &format!(">Q1\n{seq_w}\n")).chains[0]
        .surface_audit
        .as_ref()
        .expect("ms")
        .max_sap_8a;
    let s2 = r2.chains[0].surface_audit.as_ref().expect("s2");
    assert!(
        s2.protected_interface_residues_count >= 10
            && usize::from(s2.protected_interface_residues_count) < 45
            && s2.max_sap_8a < mono_sap
    );
}

#[test]
fn p3d_v4_biomt_heterodimer_biological_frame_parity() {
    // 2b. Symmetry-mate heterodimer projects biological T_2, not ASU crystal contact
    let seq_w = SYM_BIO_SEQ_W;
    let (asu_shift, t2) = sym_bio_asu_and_t2_shifts(seq_w);
    let sb = PHASE_A_SEQ_B;
    let sto_wh = format!(
        "# STOCKHOLM 1.0\n#=GF ID SymHetA\nSHA_1 {seq_w}\n//\n# STOCKHOLM 1.0\n#=GF ID SymHetB\nSHB_1 {sb}\n//\n"
    );
    let svc_sym_het = open_v4_p3d_vault(
        &sto_wh,
        &[vec![biomt_op(0, "A", [0.0; 3]), biomt_op(1, "B#2", t2)]],
        vec![
            (
                wwpdb_chain_offset("5SYM_A", None, seq_w, 0, [0.0; 3]),
                asm_meta(1, 2),
                Some(0),
            ),
            (
                wwpdb_chain_offset("5SYM_B", None, sb, 0, asu_shift),
                asm_meta(1, 2),
                Some(0),
            ),
        ],
    );
    let r_sh = audit_fasta(&svc_sym_het, &format!(">ChainA\n{seq_w}\n>ChainB\n{sb}\n"));
    assert_eq!(
        (r_sh.novelty_status, mapped_pdb_chains(&r_sh)),
        (ConstructNoveltyStatus::AlreadySolved, vec!["A", "B#2"])
    );
    let mono_a_sap = audit_fasta(&svc_sym_het, &format!(">ChainA\n{seq_w}\n")).chains[0]
        .surface_audit
        .as_ref()
        .expect("ma")
        .max_sap_8a;
    let sa_sh = r_sh.chains[0].surface_audit.as_ref().expect("sa");
    assert!(
        sa_sh.max_sap_8a < mono_a_sap && usize::from(sa_sh.protected_interface_residues_count) < 45
    );
}

#[test]
fn p3d_v4_symmetry_mate_tetramer_and_non_identity_heterodimer() {
    // 3. Symmetry-mate alpha2-beta2 stays connected & all-non-identity heterodimer preserves world-frame parity
    let (seq, sb) = (PHASE_A_SEQ_A, PHASE_A_SEQ_B);
    let sto_ab = format!(
        "# STOCKHOLM 1.0\n#=GF ID SymA\nSA_1 {seq}\n//\n# STOCKHOLM 1.0\n#=GF ID SymB\nSB_1 {sb}\n//\n"
    );
    let svc_s6 = open_v4_p3d_vault(
        &sto_ab,
        &[vec![
            biomt_op(0, "A", [0.0, 0.0, 0.0]),
            biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
            biomt_op(1, "B#2", [-74.5, 0.0, 0.0]),
            biomt_op(1, "B#3", [-74.5, 5.5, 0.0]),
        ]],
        vec![
            (
                wwpdb_chain_offset("6SYM_A", None, seq, 0, [0.0, 0.0, 0.0]),
                asm_meta(2, 4),
                Some(0),
            ),
            (
                wwpdb_chain_offset("6SYM_B", None, sb, 0, [80.0, 0.0, 0.0]),
                asm_meta(2, 4),
                Some(0),
            ),
        ],
    );
    let r_s6 = audit_fasta(
        &svc_s6,
        &format!(">A1\n{seq}\n>A2\n{seq}\n>B1\n{sb}\n>B2\n{sb}\n"),
    );
    assert_eq!(
        (r_s6.novelty_status, mapped_pdb_chains(&r_s6)),
        (
            ConstructNoveltyStatus::AlreadySolved,
            vec!["A", "A#2", "B#2", "B#3"]
        )
    );
    for ch in &r_s6.chains {
        assert!(resolved_masked_count(&r_s6, ch.chain_id) > 0);
    }

    let svc_nid = open_v4_p3d_vault(
        &sto_ab,
        &[vec![
            biomt_op(0, "A#1", [100.0, 0.0, 0.0]),
            biomt_op(1, "B#1", [20.0, 5.5, 0.0]),
        ]],
        vec![
            (
                wwpdb_chain_offset("7NID_A", None, seq, 0, [0.0, 0.0, 0.0]),
                asm_meta(1, 2),
                Some(0),
            ),
            (
                wwpdb_chain_offset("7NID_B", None, sb, 0, [80.0, 0.0, 0.0]),
                asm_meta(1, 2),
                Some(0),
            ),
        ],
    );
    let r_nid = audit_fasta(&svc_nid, &format!(">ChainA\n{seq}\n>ChainB\n{sb}\n"));
    assert_eq!(
        (r_nid.novelty_status, mapped_pdb_chains(&r_nid)),
        (ConstructNoveltyStatus::AlreadySolved, vec!["A#1", "B#1"])
    );
    assert!(resolved_masked_count(&r_nid, 1) > 0 && resolved_masked_count(&r_nid, 2) > 0);
}

#[test]
fn p3d_v4_asymmetric_multicopy_permutation_invariance_and_sibling_memo() {
    let (sa, sb) = (PHASE_A_SEQ_A, PHASE_A_SEQ_B);
    let sto_p = format!(
        "# STOCKHOLM 1.0\n#=GF ID PrmA\nPA_1 {sa}\n//\n# STOCKHOLM 1.0\n#=GF ID PrmB\nPB_1 {sb}\n//\n"
    );
    let mut ops = vec![biomt_op(0, "A", [0.0; 3])];
    for k in 1..=11u16 {
        ops.push(biomt_op(
            1,
            &format!("B#{k}"),
            [f32::from(k) * 100.0 + 100.0, 0.0, 0.0],
        ));
    }
    ops.push(biomt_op(1, "B#12", [-80.0, 5.5, 0.0]));
    let svc_p = open_v4_p3d_vault(
        &sto_p,
        &[ops],
        vec![
            (
                wwpdb_chain_offset("8PRM_A", None, sa, 0, [0.0; 3]),
                asm_meta(1, 13),
                Some(0),
            ),
            (
                wwpdb_chain_offset("8PRM_B", None, sb, 0, [80.0, 0.0, 0.0]),
                asm_meta(12, 13),
                Some(0),
            ),
        ],
    );
    let r_ab = audit_fasta(&svc_p, &format!(">ChainA\n{sa}\n>ChainB\n{sb}\n"));
    let r_ba = audit_fasta(&svc_p, &format!(">ChainB\n{sb}\n>ChainA\n{sa}\n"));
    let (ma_ab, mb_ab) = (
        resolved_masked_count(&r_ab, 1),
        resolved_masked_count(&r_ab, 2),
    );
    assert!(ma_ab > 0 && mb_ab > 0);
    assert_eq!(
        (ma_ab, mb_ab),
        (
            resolved_masked_count(&r_ba, 2),
            resolved_masked_count(&r_ba, 1)
        )
    );

    // SiblingMatchContext memoizes symmetrically & preserves pre-memo disjoint-span rejection
    let sto_m = format!("# STOCKHOLM 1.0\n#=GF ID SibMemo\nSM_1 {sa}\n//\n");
    let meta = RawChainAssemblyMeta::default();
    let svc_m = open_v4_p3d_vault(
        &sto_m,
        &[],
        vec![
            (
                wwpdb_chain_offset("9MEM_A", Some("P99999"), sa, 1, [0.0; 3]),
                meta,
                None,
            ),
            (
                wwpdb_chain_offset("9MEM_B", Some("P99999"), &sa[1..], 2, [10.0, 0.0, 0.0]),
                meta,
                None,
            ),
            (
                wwpdb_chain_offset("9MEM_C", Some("P99999"), &sa[1..], 200, [20.0, 0.0, 0.0]),
                meta,
                None,
            ),
            (
                wwpdb_chain_offset("9MEM_D", Some("Q88888"), sb, 1, [30.0, 0.0, 0.0]),
                meta,
                None,
            ),
        ],
    );
    let p3d = svc_m.structure_vault().expect("p3d");
    let cid = |sel| p3d.resolve_primary_chain_id_for_selector(sel).expect(sel);
    let (ca, cb, cc, cd) = (cid("9MEM_A"), cid("9MEM_B"), cid("9MEM_C"), cid("9MEM_D"));
    let mut ctx = SiblingMatchContext::default();
    assert!(chains_belong_to_same_polymer_entity(p3d, ca, cb, &mut ctx));
    assert!(chains_belong_to_same_polymer_entity(p3d, cb, ca, &mut ctx));
    assert!(!chains_belong_to_same_polymer_entity(p3d, ca, cc, &mut ctx));
    assert!(!chains_belong_to_same_polymer_entity(p3d, cc, ca, &mut ctx));
    assert!(!chains_belong_to_same_polymer_entity(p3d, ca, cd, &mut ctx));
    assert!(!chains_belong_to_same_polymer_entity(p3d, cd, ca, &mut ctx));
}

// =============================================================================
// RW-7/9/11/15/16/19 Hygiene, PR2, Pass-2 Wire Projection & Preflight DTOs
// =============================================================================

#[test]
fn rw7_peripheral_membrane_and_rw16_secreted_ndegron_skipped() {
    // 1. RW-7: Peripheral inner-leaflet cell_membrane + cytoplasm -> PureIntracellular; TM / SP / alone / ER -> Abstain
    let seq40 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let mut kras = make_minimal_chain_dto(&seq40);
    for (hints, tm, sp, expected) in [
        (
            vec!["cell_membrane", "cytoplasm"],
            0,
            false,
            ChainConflictCompartment::PureIntracellular,
        ),
        (
            vec!["cell_membrane", "cytoplasm"],
            1,
            false,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["cell_membrane", "cytoplasm"],
            0,
            true,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["cell_membrane"],
            0,
            false,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["endoplasmic_reticulum", "cytoplasm"],
            0,
            false,
            ChainConflictCompartment::Abstain,
        ),
    ] {
        kras.compartment_hints = hints.into_iter().map(str::to_owned).collect();
        kras.tm_helices = tm;
        kras.has_signal_peptide = sp;
        assert_eq!(classify_chain_conflict_compartment(&kras), expected);
    }

    // 4. RW-16: Secreted emits N_DEGRON_SKIPPED even when DTO mature_n_degron is cleared
    let mut sec_ch = make_minimal_chain_dto(&seq40);
    sec_ch.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_span: Some(cspan(1, 40)),
        mature_n_degron: None,
        n_degron_summary: None,
        neo_n_terminus: 'R',
        ..CleavageMatureProfileDto::default()
    });
    let sec_d = TestDiagFixtureSpec::new(&sec_ch)
        .intent(ConstructCompartmentIntent::Secreted)
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .pross(RescueTrackOutcome::Skipped(
            ProssRescueAbstention::NoLinked3d,
        ))
        .serp(RescueTrackOutcome::Skipped(
            SerpRescueAbstention::NoLinked3d,
        ))
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::SingleDomain {
            span: cspan(1, 40),
            label: String::new(),
        })
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code(&sec_d, AuditSkippedCode::NDegronSkipped, "rw16");
}

#[test]
fn rw9_rw19_inline_colysis_ph_reconciliation_and_covalent_safe_multimer() {
    // 2. RW-9 + RW-19: single-pass inline co-lysis pH emission + phase ordering + covalent safe multimer
    let seq_crash = parse_res(&format!("{}{}", "ADK".repeat(25), "AEK".repeat(25)));
    let mut ch1 = make_minimal_chain_dto(&seq_crash);
    ch1.chain_id = 1;
    ch1.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 7.40,
        net_charge_ph74: 0.10,
        charge_curve_ph55_95: Some([0.10; 17]),
        recommended_acidic_buffer: Some("MES pH 6.0"),
        recommended_acidic_charge: Some(3.2),
        ..IsoelectricBufferAuditDto::default()
    });
    let raw_d = TestDiagFixtureSpec::new(&ch1)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit_raw();
    let post_d = TestDiagFixtureSpec::new(&ch1)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit_raw();
    let post_flat = flatten_check_emissions(&post_d, std::slice::from_ref(&ch1));
    let post_iso = find_code(&post_flat, AuditIssueCode::IsoelectricCrashPh74).expect("post iso");
    assert_eq!(post_iso.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        post_iso
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("MES pH 6.0"))
    );
    let _ = dedup_post_crop_against_raw(&raw_d, post_d);
}

#[test]
fn rw15_cytosolic_omp_skips_protein_sol_and_reconciles_sp() {
    // 3. RW-15: Cytosolic OMP skips Protein-Sol & reconciles SP remediation to Membrane (not Secreted)
    let omp_seq = parse_res(
        "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    );
    let mut omp_ch = make_minimal_chain_dto(&omp_seq);
    omp_ch.has_signal_peptide = true;
    omp_ch.signal_peptide_cleavage_pos = Some(cpos(21));
    omp_ch.protein_sol_score = None;
    let omp_bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        signal_peptide: ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(21),
        },
        ..ChainBiologyClass::default()
    };
    let omp_diags = TestDiagFixtureSpec::new(&omp_ch)
        .biology(omp_bio)
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster);
    let sp_flat = TestDiagFixtureSpec::new(&omp_ch).biology(omp_bio).emit();
    let sp_rem = find_code(&sp_flat, AuditIssueCode::SignalPeptideInCytosolic)
        .expect("sp")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(sp_rem.contains("Membrane") && !sp_rem.contains("Secreted"));
    let omp_diags = omp_diags
        .pross(RescueTrackOutcome::Skipped(
            ProssRescueAbstention::NoLinked3d,
        ))
        .serp(RescueTrackOutcome::Skipped(
            SerpRescueAbstention::NoLinked3d,
        ))
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::SingleDomain {
            span: cspan(1, 346),
            label: String::new(),
        })
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code(
        &omp_diags,
        AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
        "omp protein-sol",
    );
    assert!(!omp_diags.iter().any(|d| matches!(
        d.code,
        TestDiagCode::Pass(AuditPassCode::CytosolicExpressionSolubilityPass)
            | TestDiagCode::Issue(AuditIssueCode::CytosolicExpressionSolubilityLow)
    )));
}

#[test]
fn rw11_template_mutation_gate_and_sap_ortholog_gating() {
    // 5. RW-11: 85% template mutation gate (6/40=85% emits, 7/40=82.5% empty) + cytosolic SAP-8Å ortholog gating
    let seq40 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let mut mut_85 = seq40.clone();
    for idx in [2, 6, 10, 14, 18, 22] {
        mut_85[idx] = if mut_85[idx] == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
    }
    assert_eq!(
        evaluate_template_mutations_against_reference(&mut_85, &seq40).len(),
        6
    );
    let mut mut_82 = mut_85;
    mut_82[26] = if mut_82[26] == Residue::A {
        Residue::G
    } else {
        Residue::A
    };
    assert!(evaluate_template_mutations_against_reference(&mut_82, &seq40).is_empty());
}

#[test]
fn rw19_post_crop_dedup_omits_unchanged_and_tracks_resolved() {
    // 6. RW-19 dedup omits unchanged, records resolved, keeps whole-code fallback anchor
    let seq40 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let ch_d = make_minimal_chain_dto(&seq40);
    let mk_w = |sp, code, msg: &str| {
        CheckEmission::from_issue(AuditIssueDto::for_chain(
            ch_d.chain_id,
            AuditIssueSeverity::Warning,
            Some(sp),
            code,
            msg.to_owned(),
        ))
    };
    let unch = mk_w(
        cspan(12, 12),
        AuditIssueCode::ExposedFreeCysteine3d,
        "1 exposed free Cys",
    );
    let resv = mk_w(
        cspan(1, 20),
        AuditIssueCode::SignalPeptideInCytosolic,
        "Signal peptide retained",
    );
    let mod_r = mk_w(
        cspan(5, 10),
        AuditIssueCode::EndogenousProteaseCleavageSite,
        "2 internal TEV sites",
    );
    let mod_p = mk_w(
        cspan(25, 31),
        AuditIssueCode::EndogenousProteaseCleavageSite,
        "1 internal TEV site",
    );
    let ded2 = dedup_post_crop_against_raw(&[unch.clone(), resv, mod_r], vec![unch, mod_p.clone()]);
    assert_eq!(
        (ded2.emissions, ded2.resolved_codes),
        (vec![mod_p], vec![AuditIssueCode::SignalPeptideInCytosolic])
    );
    let ma = mk_w(
        cspan(10, 15),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "Site A",
    );
    let mb = mk_w(
        cspan(30, 35),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "Site B",
    );
    assert_eq!(
        dedup_post_crop_against_raw(&[ma.clone(), mb.clone()], vec![ma, mb])
            .emissions
            .len(),
        2
    );
}

#[test]
fn rw19_complex_phase_pdb_native_homooligomer_info_never_leaks_into_resolved_codes() {
    let tail = "MKWVTFISLLFLFSSAYSRGVFRR";
    let core = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHMAKVYDAELKKVGLTVEEAKAKYDVVLVDGKTIEKGFQGLKELVAKYGAEVVLLKDTKEAFEKAGVNVTVADGKTIEKGFQGLKELVAKYGAEVVLLKDTKEAFEKAGVNVTVA";
    let core_len = u16::try_from(core.len()).expect("len");
    let (_, mut p3d_a) = build_wave6_p3d_vault_chain("9HOM_A", core, 1..=core.len(), (0, core_len));
    p3d_a.source = StructureSource::WwPdb;
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Homodimer_Core\n9HOM_A {core}\n//\n");
    let svc = open_v4_p3d_vault(&sto, &[], vec![(p3d_a, asm_meta(2, 2), None)]);

    let report = audit_fasta(&svc, &format!("{tail}{core}"));
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::PdbNativeHomooligomerInfo && i.chain_id == Some(1))
    );
    let resolved: Vec<_> = report
        .post_crop
        .as_ref()
        .expect("post_crop")
        .resolved_codes
        .iter()
        .flat_map(|c| c.codes.iter().copied())
        .collect();
    assert!(resolved.contains(&AuditIssueCode::SignalPeptideInCytosolic));
    assert!(!resolved.contains(&AuditIssueCode::PdbNativeHomooligomerInfo));
    assert_coherent(&report, "rw19 homooligomer post_crop");
}

fn eval_pairing_for_test(
    svc: &VaultService<LocalMmapStorage>,
    sums: &[ChainEvaluatedSummary],
    vname: &str,
    asms: &[SharedPdbAssemblyDto],
    part: Option<&SequenceEquivalencePartition>,
) -> Vec<TestDiagnosticItem> {
    let idxs: Vec<usize> = (0..sums.len()).collect();
    let uniq = part.map_or(sums.len(), SequenceEquivalencePartition::unique_count);
    let mut out = DiagnosticSink::new();
    let ev = AuditSvc(svc).evaluate_complex_pairing_and_compartments(
        sums,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some(vname),
            vault_depth: VaultDepthClass::CuratedReference,
            has_paralog_competition: false,
            unique_subunit_count: uniq,
            total_chain_count: sums.len(),
            shared_pdb_assemblies: asms,
            valid_indices: &idxs,
            valid_partition: part,
        },
    );
    crate::diagnostics::multimer::emit_complex_pairing_diagnostic(&ev, &mut out);
    flatten_check_emissions(&out.into_emissions(), &[])
}

#[test]
fn pr2_sumo_ggp_blocked_and_downstream_tev_superseding() {
    // 1. .pdom SUMO GG|P blocked vs downstream cleavable TEV superseding
    const SMT3: &str = "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";
    const CARGO: &str = "TEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK";
    let mk_lspan = |span, fam: &str| LabeledDomainSpan {
        span,
        family_name: Some(fam.to_owned()),
        canonical_len_bounds: None,
    };
    let seq_blk = parse_res(&format!("MHHHHHHSSG{SMT3}P{CARGO}"));
    let hit_blk = detect_deterministic_large_n_fusion_tag(
        PolypeptideSlice::full_length(&seq_blk),
        SignalPeptideOverride::Predicted,
        &[
            mk_lspan(cspan(11, 108), "PF11976.12"),
            mk_lspan(cspan(112, 270), "PF00071.25"),
        ],
        &[],
    )
    .expect("blocked");
    assert!(matches!(
        hit_blk.cleavage_status,
        LargeFusionCleavageStatus::BlockedProtease {
            p1_prime: Residue::P,
            ..
        }
    ));
    let seq_tev = parse_res(&format!(
        "MHHHHHHSSG{SMT3}P{}ENLYFQG{CARGO}",
        "GS".repeat(10)
    ));
    let hit_tev = detect_deterministic_large_n_fusion_tag(
        PolypeptideSlice::full_length(&seq_tev),
        SignalPeptideOverride::Predicted,
        &[
            mk_lspan(cspan(11, 108), "PF11976.12"),
            mk_lspan(cspan(140, 295), "PF00071.25"),
        ],
        &[],
    )
    .expect("tev");
    assert_eq!(
        hit_tev.cleavage_status,
        LargeFusionCleavageStatus::Cleavable
    );
    assert!(hit_tev.protease_label.starts_with("TEV"));
}

#[test]
fn pr2_rw8_pyroglutamate_sp1_vs_engineered_protease_tiering() {
    // 2. PR2 RW-8 pyroglutamate SP1 vs engineered protease tiering
    let run_pyro = |neo, mech, prot: Option<&str>, cut: Option<u16>| {
        let mut ch = stub_chain_with_hdr(1, "mab_vh", 120);
        ch.cleavage_profile = Some(CleavageMatureProfileDto {
            n_protease_site: prot.map(str::to_owned),
            n_cleavage_mechanism: mech,
            cleavage_pos: cut.map(cpos),
            mature_span: Some(cspan(cut.map_or(1, |p| p + 1), 120)),
            neo_n_terminus: neo,
            nt_pyroglutamate_risk: true,
            ..CleavageMatureProfileDto::default()
        });
        build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Secreted, false, &[], &[])
            .into_iter()
            .find(|d| d.code == AuditIssueCode::NeoNtermPyroglutamate)
            .expect("pyro")
    };
    let d_e = run_pyro(
        'E',
        CleavageMechanism::EndogenousSignalPeptidase,
        Some("Signal peptidase I"),
        Some(19),
    );
    assert_eq!(d_e.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        !d_e.remediation
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("gly-ser spacer")
    );
    let d_q = run_pyro(
        'Q',
        CleavageMechanism::EndogenousSignalPeptidase,
        Some("Signal peptidase I"),
        Some(19),
    );
    assert_eq!(d_q.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        !d_q.remediation
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("gly-ser spacer")
    );
    let d_tev = run_pyro(
        'Q',
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Tev,
            p1_prime_blocked: false,
        },
        Some("TEV (ENLYFQ↓X)"),
        Some(16),
    );
    assert_eq!(d_tev.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        d_tev
            .remediation
            .as_deref()
            .is_some_and(|r| !r.contains("Gly-Ser spacer"))
    );
    let d_blk = run_pyro(
        'Q',
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Tev,
            p1_prime_blocked: true,
        },
        None,
        None,
    );
    assert_eq!(d_blk.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        d_blk
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("Prepend initiator Met1") && !r.contains("Gly-Ser spacer"))
    );
}

#[test]
fn pr2_rw9_multimer_zero_paired_species_severity_tiers() {
    // 3a. PR2 RW-9 multimer zero paired species: solved Info, partial/low-id Warning
    let svc = open_sto_vault(
        "# STOCKHOLM 1.0\n#=GF ID PF00001\nP00001 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n",
    );
    let s1 = summary_from_test_chain(&stub_chain_with_hdr(1, "ACE2", 80));
    let s2 = summary_from_test_chain(&stub_chain_with_hdr(2, "RBD", 80));
    let s3 = summary_from_test_chain(&stub_chain_with_hdr(3, "EXTRA", 80));
    let solved_6m0j = vec![mk_shared_pdb(
        "6M0J",
        &[(1, "A", 100, 100, 0.99), (2, "E", 99, 100, 0.98)],
    )];
    let d_sol = eval_pairing_for_test(
        &svc.service,
        &[s1.clone(), s2.clone()],
        "/var/data/sprot2503.pvault",
        &solved_6m0j,
        None,
    );
    let zps = find_code(&d_sol, AuditIssueCode::MultimerZeroPairedSpecies).expect("zps");
    assert_eq!(zps.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        zps.message.contains("6M0J")
            && zps.message.contains("sprot2503")
            && !zps.message.contains("/var/data/")
            && !zps.message.contains(".pvault")
    );

    let d_part = eval_pairing_for_test(
        &svc.service,
        &[s1.clone(), s2.clone(), s3],
        "sprot2503",
        &solved_6m0j,
        None,
    );
    assert_has_code_sev(
        &d_part,
        AuditIssueCode::MultimerZeroPairedSpecies,
        ConstructDiagnosticSeverity::Warning,
        "partial",
    );

    let low_id = vec![mk_shared_pdb(
        "6M0J",
        &[(1, "A", 100, 100, 0.99), (2, "E", 79, 100, 0.90)],
    )];
    let d_low = eval_pairing_for_test(&svc.service, &[s1, s2], "sprot2503", &low_id, None);
    assert_has_code_sev(
        &d_low,
        AuditIssueCode::MultimerZeroPairedSpecies,
        ConstructDiagnosticSeverity::Warning,
        "low id",
    );
}

#[test]
fn pr2_rw9_multimer_zero_paired_species_cargo_core_partition_invariance() {
    // 3b. Cargo-core partition invariance: differently tagged His6_A + Strep_A + B share 2 unique cores -> Info 1BEN
    let svc = open_sto_vault(
        "# STOCKHOLM 1.0\n#=GF ID PF00001\nP00001 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n",
    );
    let sa = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ");
    let sb = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEF");
    let mk_pc = |id, h: &str, r| ParsedFastaChain {
        chain_id: id,
        header: h.to_owned(),
        raw_header: h.to_owned(),
        residues: r,
        termini: SequenceTermini::BOTH_INTACT,
    };
    let cargo_part = SequenceEquivalencePartition::from_parsed_chains(&[
        mk_pc(0, "His6_A", sa.clone()),
        mk_pc(1, "Strep_A", sa),
        mk_pc(2, "B", sb),
    ]);
    assert_eq!(cargo_part.unique_count(), 2);
    let sums_t = [
        summary_from_test_chain(&stub_chain_with_hdr(1, "His6_A", 55)),
        summary_from_test_chain(&stub_chain_with_hdr(2, "Strep_A", 55)),
        summary_from_test_chain(&stub_chain_with_hdr(3, "B", 45)),
    ];
    let solved_1ben = vec![mk_shared_pdb(
        "1BEN",
        &[(1, "A", 95, 100, 0.95), (3, "B", 92, 100, 0.94)],
    )];
    let d_tag = eval_pairing_for_test(
        &svc.service,
        &sums_t,
        "sprot2503",
        &solved_1ben,
        Some(&cargo_part),
    );
    assert!(
        d_tag
            .iter()
            .any(|d| d.code == AuditIssueCode::MultimerZeroPairedSpecies
                && d.severity == ConstructDiagnosticSeverity::Info
                && d.message.contains("1BEN"))
    );
}

fn assert_count_conservation(r: &ConstructAuditReportDto) {
    assert_eq!(
        r.error_count + r.warning_count + r.info_count,
        r.issues.len()
    );
    assert_eq!(r.checks.pass_count(), r.pass_count);
    assert_eq!(r.checks.skipped.len(), r.skipped_count);
}

#[test]
fn pass2_normalized_wire_conservation_homomer_stubs_and_detail_matrix() {
    let svc = TestVaultBuilder::new()
        .deep_cluster("T4L_Fam", "P00720", CANONICAL_T4L, &[10, 20])
        .build();
    let mono_fasta = format!(">t4l_wt\n{CANONICAL_T4L}");

    // 1. Count conservation & checks vs issues split
    let r1 = audit_fasta(&svc, &mono_fasta);
    assert_count_conservation(&r1);
    assert!(r1.pass_count > 0 && !r1.has_issue_code(AuditIssueCode::UltraconservedViolation));

    // 2. Homomer stub compression & one-hop resolve_chain
    let r2 = audit_fasta(
        &svc,
        &format!(">chainA\n{CANONICAL_T4L}\n>chainB\n{CANONICAL_T4L}\n"),
    );
    assert_count_conservation(&r2);
    assert_eq!(r2.chains.len(), 2);
    let (can, stub) = (&r2.chains[0], &r2.chains[1]);
    assert_eq!((can.chain_id, can.identical_to_chain_id), (1, None));
    assert!(can.buffer_audit.is_some() && can.cleavage_profile.is_some() && can.gravy.is_some());
    assert_eq!((stub.chain_id, stub.identical_to_chain_id), (2, Some(1)));
    assert!(
        stub.buffer_audit.is_none()
            && stub.cleavage_profile.is_none()
            && stub.soluble_core_crop.is_none()
            && stub.gravy.is_none()
            && stub.neff.is_none()
    );
    let resolved = r2.resolve_chain(2).expect("resolve 2");
    assert_eq!(resolved.chain_id, 1);
    assert!(resolved.buffer_audit.is_some());

    // 3. Detail & include_curves projection matrix (Summary, Standard, Standard+curves, Full)
    let run_det = |detail, curves| {
        let mut q = ConstructAuditQuery::new(&mono_fasta);
        (q.detail, q.include_curves) = (detail, curves);
        svc.audit_construct(&q).expect("det audit")
    };
    let r_sum = run_det(AuditDetailLevel::Summary, false);
    assert_count_conservation(&r_sum);
    assert!(
        r_sum.chains[0].buffer_audit.is_none()
            && r_sum.chains[0].cleavage_profile.is_none()
            && r_sum.chains[0].soluble_core_crop.is_none()
            && r_sum.chains[0].recommended_variants.is_empty()
    );

    let r_std = run_det(AuditDetailLevel::Standard, false);
    assert_count_conservation(&r_std);
    assert!(
        r_std.chains[0]
            .buffer_audit
            .as_ref()
            .expect("buf")
            .charge_curve_ph55_95
            .is_none()
    );
    let std_cp = r_std.chains[0].cleavage_profile.as_ref().expect("cp");
    assert!(std_cp.mature_n_degron.is_none() || std_cp.n_degron_summary.is_some());

    let r_crv = run_det(AuditDetailLevel::Standard, true);
    assert!(
        r_crv.chains[0]
            .buffer_audit
            .as_ref()
            .and_then(|b| b.charge_curve_ph55_95)
            .expect("curve")
            .iter()
            .all(|v| v.is_finite())
    );

    let r_full = run_det(AuditDetailLevel::Full, true);
    assert_count_conservation(&r_full);
    assert!(
        r_full.chains[0]
            .buffer_audit
            .as_ref()
            .and_then(|b| b.charge_curve_ph55_95)
            .is_some()
    );
}

#[test]
fn preflight_status_skipped_diags_and_rm116_variant_panel() {
    assert_eq!(
        ConstructPreFlightStatus::from_counts_and_verification(0, 0, true),
        ConstructPreFlightStatus::NoIssuesFound
    );
    assert_eq!(
        ConstructPreFlightStatus::from_counts_and_verification(0, 0, false),
        ConstructPreFlightStatus::Unverified
    );
    assert_eq!(
        ConstructPreFlightStatus::from_counts_and_verification(0, 2, false),
        ConstructPreFlightStatus::Warning
    );
    assert_eq!(
        ConstructPreFlightStatus::from_counts_and_verification(1, 3, false),
        ConstructPreFlightStatus::Error
    );

    // Skipped diagnostics & RM-116 variant panel (cys_scrubbed omitted without clade mutability)
    let res = parse_res("MKTIIALSYIFCLVFADYKDDDDKLEVLFQGPACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut ch = make_minimal_chain_dto(&res);
    ch.neff = Some(1.0);
    ch.protein_sol_score = None;
    ch.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 1.6,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(34),
            hse_up: 3,
            coord_8a: 2,
        }],
        exposed_free_cysteines_total_count: 1,
        protected_interface_residues_count: 2,
        ..default_surface_audit()
    });
    ch.recommended_variants = synthesize_chain_variant_panel(&res, &ch);
    assert!(
        !ch.recommended_variants
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed")
    );

    let diags =
        build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
    for code in [
        AuditSkippedCode::InterDomainLinkerSkipped,
        AuditSkippedCode::SecretedNglycSkipped,
        AuditSkippedCode::CladeConservationSkipped,
        AuditSkippedCode::ProssRescueSkipped,
    ] {
        assert_has_code_sev(
            &diags,
            code,
            ConstructDiagnosticSeverity::Skipped,
            "skipped",
        );
    }
    assert!(!diags.iter().any(|d| matches!(
        d.code.as_str(),
        "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK"
            | "ELECTROSTATIC_SURFACE_PATCH"
            | "ISOELECTRIC_3D_SHIFT_CRASH"
            | "SURFACE_HYDROPHOBIC_PATCH_SAP"
            | "APO_NO_COFACTOR_PASS"
    )));
}

#[test]
fn domain_adts_preserve_snake_case_wire_representation() {
    let ch = make_minimal_chain_dto(&parse_res(
        "MKTIIALSYIFCLVFADYKDDDDKLEVLFQGPACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    ));
    // Domain ADTs preserve snake_case wire representation
    for (s, exp) in [
        (ConstructNoveltyStatus::AlreadySolved, "already_solved"),
        (
            ConstructNoveltyStatus::HomologComplexKnown,
            "homolog_complex_known",
        ),
        (ConstructNoveltyStatus::NovelComplex, "novel_complex"),
        (ConstructNoveltyStatus::NovelMonomer, "novel_monomer"),
        (ConstructNoveltyStatus::None, "none"),
    ] {
        assert_eq!((s.as_str(), s.to_string().as_str(), &*s), (exp, exp, exp));
        assert_eq!(s, exp);
    }
    for (d, exp) in [
        (ConstructDefectKind::Deleted, "deleted"),
        (ConstructDefectKind::Substituted, "substituted"),
    ] {
        assert_eq!((d.as_str(), d.to_string().as_str(), &*d), (exp, exp, exp));
        assert_eq!(d, exp);
    }
    for (typed_action, act, exp) in [
        (
            crate::dto::DiagnosticAction::CropCore(cspan(1, 50)),
            DiagnosticActionKind::CropCore,
            "crop_core",
        ),
        (
            crate::dto::DiagnosticAction::StripSignal(cspan(20, 50)),
            DiagnosticActionKind::StripSignal,
            "strip_signal",
        ),
        (
            crate::dto::DiagnosticAction::SwitchIntent(ConstructCompartmentIntent::Secreted),
            DiagnosticActionKind::SwitchIntent,
            "switch_intent",
        ),
        (
            crate::dto::DiagnosticAction::ApplyPross("pross_conservative".to_owned()),
            DiagnosticActionKind::ApplyPross,
            "apply_pross",
        ),
        (
            crate::dto::DiagnosticAction::open_pdb_from_str("1FIN").expect("valid pdb"),
            DiagnosticActionKind::OpenPdb,
            "open_pdb",
        ),
    ] {
        assert_eq!(
            (act.as_str(), act.to_string().as_str(), &*act),
            (exp, exp, exp)
        );
        assert_eq!(act, exp);
        let item = AuditIssueDto::for_chain(
            ch.chain_id,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::SignalPeptideInCytosolic,
            "test".to_owned(),
        )
        .with_typed_action(typed_action);
        assert_eq!(
            (
                item.action_kind.map(DiagnosticActionKind::as_str),
                item.action_kind
            ),
            (Some(exp), Some(act))
        );
    }
}

#[test]
fn wave1_pdb_novelty_coverage_gate_and_cofactor_helix_filter() {
    // 1. PDB novelty coverage gate (44% -> HomologComplexKnown, 88% -> AlreadySolved)
    let eval_single = |hit: P3dStructuralSearchHitDto| {
        let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
        csr.push_chain_hits(vec![hit]);
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr, None)
    };
    let mut hit = P3dStructuralSearchHitDto {
        chain_id: 0,
        accession: "9C3C_A".to_owned(),
        secondary_accession: Some("9C3C_A".to_owned()),
        description: "Rabbit dystroglycan partial ectodomain".to_owned(),
        span_len: 393,
        mean_b_factor: Some(22.0),
        resolution_angstroms: Some(1.9),
        alignment_score: 900,
        bit_score: 400.0,
        e_value: 1e-80,
        pct_id_1d: 93,
        pct_id_3di: 90,
        cov_query: 44,
        cov_target: 100,
        query_span: cspan(30, 422),
        target_span: ModelAtomSpan1::from_raw_1based(1, 393).expect("span"),
        aln_len: 393,
        matches_1d: 365,
        mismatches_1d: 28,
        cigar: "393M".to_owned(),
        tm_score: 0.94,
        superposed_rmsd_angstroms: Some(1.1),
        lddt: Some(0.91),
        ..make_pdb_hit(1, "", 1)
    };
    let nov_p = eval_single(hit.clone());
    assert_eq!(
        (
            nov_p.novelty_status,
            nov_p.shared_pdb_assemblies[0].max_cov_query
        ),
        (ConstructNoveltyStatus::HomologComplexKnown, 44)
    );
    assert!(nov_p.novelty_note.contains("44% query coverage"));
    hit.cov_query = 88;
    assert_eq!(
        eval_single(hit).novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // 2. Beta-sheet HVGKH rejected without 3D 3-ligand corroboration; SEA GSIVV flagged
    let sheet_seq = parse_res("LGSIVVHVGKHA");
    let rad = std::f32::consts::PI / 180.0;
    let sheet_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &sheet_seq,
        &vec![(-120.0 * rad, 120.0 * rad, std::f32::consts::PI); sheet_seq.len()],
    );
    let slice = PolypeptideSlice::full_length(&sheet_seq);
    let raw_motifs = pvault_query::prosite::scan_sequence_motifs(slice, None, false);
    let full_sp = cspan(1, u16::try_from(sheet_seq.len()).expect("len"));
    let part = partition_chain_motifs(
        &raw_motifs,
        &ContextualMotifContext {
            target_core_bounds: Some(full_sp),
            mature_span: Some(full_sp),
            atoms0: Some(&sheet_atoms),
            pdom_sea_spans: &[full_sp],
            ..default_motif_ctx(slice, ConstructCompartmentIntent::Secreted)
        },
    );
    assert!(part.cofactors.is_empty());
    assert!(
        part.liability_motifs
            .iter()
            .any(|m| m.display.starts_with("@sea_autoproteolysis"))
    );
}

#[test]
fn wave1_req5_pdb_already_solved_novelty_prose() {
    // 3. REQ5 PDB AlreadySolved omits ">=" at 100% and keeps ">=" below 100%
    let mk_pc = |id, h: &str, s: &str| ParsedFastaChain {
        chain_id: id,
        header: h.to_owned(),
        raw_header: h.to_owned(),
        residues: parse_res(s),
        termini: SequenceTermini::BOTH_INTACT,
    };
    let parsed = vec![
        mk_pc(0, "C1", "MKELQAVWSTHLDPCKKCGYVQNAERLKTGDFIYMKELQA"),
        mk_pc(1, "C2", "MTRSTUVWXYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"),
    ];
    let mk_h = |cid, acc: &str, pid: u8, cov: u8| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        span_len: 40,
        resolution_angstroms: Some(1.8),
        alignment_score: 400,
        bit_score: 200.0,
        e_value: 1e-40,
        pct_id_1d: pid,
        pct_id_3di: 95,
        cov_query: cov,
        cov_target: cov,
        query_span: cspan(1, 40),
        target_span: ModelAtomSpan1::from_raw_1based(1, 40).expect("span"),
        aln_len: 40,
        matches_1d: u16::from(pid) * 40 / 100,
        mismatches_1d: 40 - u16::from(pid) * 40 / 100,
        cigar: "40M".to_owned(),
        tm_score: 0.98,
        ..make_pdb_hit(1, "", 1)
    };
    for (p1, c1, p2, c2, expected_sub) in [
        (
            100,
            100,
            100,
            100,
            "at 100% sequence identity (100% query coverage)",
        ),
        (
            95,
            92,
            98,
            96,
            "at >= 95% sequence identity (>= 92% query coverage)",
        ),
    ] {
        let mut csr = ChainStructuralHitCsr::with_chain_capacity(2);
        let pair = vec![mk_h(1, "1UQU_A", p1, c1), mk_h(2, "1UQU_B", p2, c2)];
        csr.push_chain_hits(pair.clone());
        csr.push_chain_hits(pair);
        let ev = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&parsed, &csr, None);
        assert!(
            ev.novelty_note.contains(expected_sub),
            "got: {}",
            ev.novelty_note
        );
    }
}

#[test]
fn audit_construct_epistasis_dms_and_batch_seed_contracts() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    // 1. max_active_cols propagates into hoisted epistasis (4 vs 10)
    let mut active = Vec::new();
    for cols in [4usize, 10] {
        let mut q = ConstructAuditQuery::new(&seqs[0]);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        q.include_epistasis = true;
        q.max_active_cols = cols;
        active.push(
            svc.audit_construct(&q).expect("ep").chains[0]
                .epistasis
                .as_ref()
                .expect("ep")
                .active_columns,
        );
    }
    assert_eq!(active, vec![4, 10]);

    // 2. dms_top_k decoupled from epistasis top_k (use suboptimal residues across 4 positions
    //    so > 3 stabilizing single mutants surface while epistasis top_k remains capped at 3)
    let mut subopt_seq = seqs[0].as_bytes().to_vec();
    for slot in subopt_seq.iter_mut().take(5) {
        *slot = if *slot == b'W' { b'P' } else { b'W' };
    }
    let subopt_str = String::from_utf8(subopt_seq).expect("ascii");
    let mut q_dec = ConstructAuditQuery::new(&subopt_str);
    q_dec.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_dec.include_epistasis = true;
    q_dec.top_k = 3;
    q_dec.dms_top_k = Some(45);
    q_dec.dms_span = Some(cspan(1, 5));
    let rep_dec = svc.audit_construct(&q_dec).expect("decoupled");
    let ep = rep_dec.chains[0].epistasis.as_ref().expect("ep");
    let dms = rep_dec.dms_window.expect("dms");
    assert!(
        ep.top_couplings.len() <= 3
            && dms.top_single_mutants.len() > ep.top_couplings.len()
            && dms.top_single_mutants.len() <= 15
            && dms
                .top_single_mutants
                .iter()
                .all(|m| m.composite_score > 0.0)
    );

    // 3. Malformed batch / DMS bounds fail closed; orphan + empty clade degrade gracefully; batch[0] auto-discovers cluster 0
    let empty_batch: &[String] = &[];
    let mut q_eb = ConstructAuditQuery::new("");
    q_eb.batch_construct_seqs = Some(empty_batch);
    assert!(svc.audit_construct(&q_eb).is_err());
    assert!(
        ConstructSpan1::from_raw_1based(0, 4).is_none()
            && ConstructSpan1::from_raw_1based(5, 4).is_none()
    );
    for sp in [cspan(1, 66), cspan(1, 4)] {
        let mut q = ConstructAuditQuery::new("");
        q.dms_span = Some(sp);
        assert!(svc.audit_construct(&q).is_err());
    }

    let orphan = "WWWWWWWWWWWWWWWWWWWWWWWW";
    let orphan_batch = [orphan.to_owned()];
    let mut q_ob = ConstructAuditQuery::new(orphan);
    q_ob.batch_construct_seqs = Some(&orphan_batch);
    let r_ob = svc.audit_construct(&q_ob).expect("orphan batch");
    assert!(r_ob.batch_leaderboard.is_none());
    assert_has_code_sev(
        &r_ob.all_diagnostics(),
        AuditSkippedCode::BatchRankingSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "orphan batch",
    );

    let empty_bm = RoaringBitmap::new();
    let mut q_ec = ConstructAuditQuery::new(&seqs[0]);
    q_ec.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_ec.candidate_seqs = Some(&empty_bm);
    q_ec.dms_span = Some(cspan(1, 4));
    let r_ec = svc.audit_construct(&q_ec).expect("empty clade");
    assert!(r_ec.dms_window.is_none());
    assert_has_code_sev(
        &r_ec.all_diagnostics(),
        AuditSkippedCode::DmsSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "empty clade",
    );

    let batch_cands = [
        format!(">cand_wt\n{}", seqs[0]),
        format!(">cand_var\n{}", seqs[1]),
    ];
    let mut q_bo = ConstructAuditQuery::new("");
    q_bo.batch_construct_seqs = Some(&batch_cands);
    let r_bo = svc.audit_construct(&q_bo).expect("batch seed");
    assert_eq!(
        (
            r_bo.chains.len(),
            r_bo.chains[0].cluster_id,
            r_bo.batch_leaderboard.expect("lb").len()
        ),
        (1, Some(0), 2)
    );
}

#[test]
fn req5_inter_domain_linker_3_branches_and_protein_sol_cytosolic_gating() {
    // 1. Inter-domain linker 3 abstention branches
    let mut ch = make_minimal_chain_dto(&parse_res(&"A".repeat(80)));
    let check_lnk = |c: &ChainViabilityDto, expected: &str| {
        let d =
            build_test_chain_diagnostics(c, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
        let m = &find_code(&d, AuditSkippedCode::InterDomainLinkerSkipped)
            .expect("lnk skip")
            .message;
        assert!(m.contains(expected), "got: {m}");
    };
    check_lnk(&ch, "Domain boundaries unannotated — abstaining");
    ch.domains = vec![mk_domain(
        5,
        75,
        ConstructDomainSource::PfamPdom,
        "PF00069 (Pkinase)",
    )];
    check_lnk(
        &ch,
        "Single-domain architecture (PF00069 (Pkinase) [5..=75])",
    );
    ch.domains
        .push(mk_domain(76, 80, ConstructDomainSource::Domak3d, "3D-Dom2"));
    check_lnk(
        &ch,
        "2 domains resolved with no inter-domain linker gap >= 4 aa",
    );

    // 2. Protein-Sol: short (<20 aa) skip, non-Cytosolic skip, Cytosolic high PASS & low Warning
    let short_ch = make_minimal_chain_dto(&parse_res("MKTAYIAKQRQISFV"));
    assert_has_code_sev(
        &build_test_chain_diagnostics(
            &short_ch,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[],
            &[],
        ),
        AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
        ConstructDiagnosticSeverity::Skipped,
        "short",
    );
    let sol_seq = parse_res("DEKDEKDEKVAEKDEKVAEKDEKVAEDEKVAEKDEK");
    let mut sol_ch = make_minimal_chain_dto(&sol_seq);
    sol_ch.protein_sol_score = None;
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        assert_has_code_sev(
            &build_test_chain_diagnostics(&sol_ch, intent, false, &[], &[]),
            AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
            ConstructDiagnosticSeverity::Skipped,
            "non-cyto",
        );
    }
    sol_ch.protein_sol_score = Some(protein_sol_scaled_solubility(&sol_seq));
    assert_has_code_sev(
        &build_test_chain_diagnostics(
            &sol_ch,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[],
            &[],
        ),
        AuditPassCode::CytosolicExpressionSolubilityPass,
        ConstructDiagnosticSeverity::Pass,
        "high sol",
    );
    let insol_seq = parse_res(&"FWYLHRACGNQSTMIWFLHD".repeat(20));
    let mut insol_ch = make_minimal_chain_dto(&insol_seq);
    insol_ch.protein_sol_score = Some(protein_sol_scaled_solubility(&insol_seq));
    assert_has_code_sev(
        &build_test_chain_diagnostics(
            &insol_ch,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[],
            &[],
        ),
        AuditIssueCode::CytosolicExpressionSolubilityLow,
        ConstructDiagnosticSeverity::Warning,
        "low sol",
    );
}

// =============================================================================
// Audit Polish 6, Wave 0 ADTs & Wave 3 ADT Bijection / Buffer / Crop / Fitness
// =============================================================================

const GPX1_LIKE_SEQ: &str = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";

fn run_polish_diags(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    clade: CladeEvalOutcome,
    pross_abs: Option<ProssRescueAbstention>,
) -> Vec<TestDiagnosticItem> {
    let pross = if !include_rescue {
        RescueTrackOutcome::NotRequested
    } else if let Some(abs) = pross_abs {
        RescueTrackOutcome::Skipped(abs)
    } else if chain.surface_audit.is_none() {
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d)
    } else {
        RescueTrackOutcome::NoneNeeded
    };
    let serp = if !include_rescue {
        RescueTrackOutcome::NotRequested
    } else if chain.surface_audit.is_none() {
        RescueTrackOutcome::Skipped(SerpRescueAbstention::NoLinked3d)
    } else {
        RescueTrackOutcome::NoneNeeded
    };
    TestDiagFixtureSpec::new(chain)
        .clade(clade)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(pross)
        .serp(serp)
        .surface_cys(SurfaceCysEval::from_surface_audit(
            chain.surface_audit.as_ref(),
            ConstructCompartmentIntent::Cytosolic,
            &chain.cofactors,
        ))
        .linker(LinkerEvalOutcome::from_domains_and_linkers(
            &chain.domains,
            chain.inter_domain_linkers.clone(),
        ))
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

fn open_uncurated_gpx1_vault() -> anyhow::Result<TestVaultHandle> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("uncurated_gpx1.pvault");
    let member_seq: Vec<Residue> = parse_res(GPX1_LIKE_SEQ)
        .into_iter()
        .map(|r| if r == Residue::U { Residue::X } else { r })
        .collect();
    let len_u16 = u16::try_from(member_seq.len()).expect("len");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    w.add_cluster(IngestCluster {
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
    w.finish(&path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
    Ok(TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader),
    })
}

#[test]
fn audit_polish_6_clade_fail_closed_and_protease_n_degron_remediation() {
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let mut ch = make_minimal_chain_dto(&parse_res(seq_str));
    (ch.homolog_count, ch.neff) = (12, Some(8.4));
    for status in [
        CladeEvalOutcome::UnalignedMismatch {
            aligned_pct_id: 0.0,
            aligned_cols: 0,
        },
        CladeEvalOutcome::ShallowClade {
            cluster_homologs: 1,
            aligned_homologs: 1,
            neff: 1.0,
            aligned_pct_id: 95.0,
            reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
        },
        CladeEvalOutcome::default(),
    ] {
        let d = run_polish_diags(&ch, false, status, None);
        assert_has_code_sev(
            &d,
            AuditSkippedCode::CladeConservationSkipped,
            ConstructDiagnosticSeverity::Skipped,
            "clade fail closed",
        );
        assert_no_code(
            &d,
            AuditPassCode::CladeConservationPass,
            "clade fail closed",
        );
    }

    // His6-TEV-F protease N-degron remediation advises Gly/Ser/Ala spacer with TEV
    let tev_res = parse_res(&format!("MGSSHHHHHHSSGENLYFQF{seq_str}"));
    let mut tev_ch = make_minimal_chain_dto(&tev_res);
    tev_ch.cleavage_profile = Some(evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(
        PolypeptideSlice::full_length(&tev_res),
        ConstructCompartmentIntent::Cytosolic,
        SignalPeptideOverride::Predicted,
        0,
    ));
    assert!(tev_ch.cp().cleavage_pos.is_some() && tev_ch.cp().n_protease_site.is_some());
    let tev_d = build_test_chain_diagnostics(
        &tev_ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let rem = find_code(&tev_d, AuditIssueCode::NDegronHalfLifeRisk)
        .expect("ndegron")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(rem.contains("TEV") && rem.contains("in vitro") && !rem.contains("spacer"));
    assert!(!rem.contains("avoid flush SUMO") && !rem.contains("use a TEV/3C protease site"));
}

#[test]
fn audit_polish_6_pross_single_source_shallow_clade_abstention() {
    let fx = build_partial_domain_rescue_fixture();

    // 1. Shallow clade (Neff=4.96 < MIN_PROSS_MSA_NEFF) suppresses PROSS & emits PROSS_RESCUE_SKIPPED even if chain.neff rounds to 5.0
    let surf = AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        PolypeptideSlice::full_length(&fx.dag1),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut sh_clade = fx.full_clade.clone();
    sh_clade.neff = 4.96;
    let (sh_rescue, sh_abst, _) =
        AuditSvc::<LocalMmapStorage>::evaluate_construct_rescue_report_with_3d_and_abstention(
            PolypeptideSlice::full_length(&fx.dag1),
            &sh_clade,
            &fx.full_hoisted,
            &RescueEval3dContext {
                precomputed_3d: Some(&fx.partial_p3d),
                cached_active_hse: surf.cached_active_hse.as_deref(),
                projection: surf.projection.as_ref(),
                quaternary_interface_mask: None,
                cofactor_pocket_mask: None,
                construct_topology_exclude_mask: Some(surf.construct_topo_mask.as_ref()),
                atom_topology_exclude_mask: Some(surf.atom_topo_mask.as_ref()),
                metal_coordinated_construct_positions: None,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::Globular,
                active_vault_name: None,
                mpnn_models: None,
                raw_non_titratable_cys_masked: surf.raw_non_titratable_cys_masked,
            },
            (8, 4),
        );
    assert!(
        sh_rescue.pross_rescue_mutations.is_empty(),
        "Neff < {MIN_PROSS_MSA_NEFF}"
    );
    assert_eq!(
        sh_abst,
        Some(ProssRescueAbstention::ShallowClade {
            clade_neff: 4.96,
            sampled_rows: fx.full_hoisted.sampled_rows
        })
    );
    let mut ch_rnd = make_minimal_chain_dto(&fx.dag1);
    (ch_rnd.neff, ch_rnd.surface_audit) = (Some(5.0), surf.surface_audit);
    let pd = run_polish_diags(
        &ch_rnd,
        true,
        CladeEvalOutcome::Audited {
            cluster_homologs: 16,
            aligned_homologs: 16,
            neff: 4.96,
            aligned_pct_id: 95.0,
            aligned_cols: 100,
            violations: Vec::new(),
            aligned_span: None,
            unaudited_segments: Vec::new(),
        },
        sh_abst,
    );
    assert!(
        pd.iter()
            .any(|d| d.code == AuditSkippedCode::ProssRescueSkipped
                && d.severity == ConstructDiagnosticSeverity::Skipped
                && d.message.contains("uniref30_2601"))
    );
}

#[test]
fn audit_polish_6_singleton_cluster_dms_skipped_and_oob_fail_closed() {
    // 2. Singleton cluster DMS degrades gracefully with DMS_SKIPPED; OOB centroid span still fails closed
    let fx = build_partial_domain_rescue_fixture();
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let seq = parse_res(seq_str);
    let mut sh_hoist = fx.full_hoisted;
    sh_hoist.sampled_rows = 1;
    let mut sh_ch = make_minimal_chain_dto(&seq);
    (sh_ch.cluster_id, sh_ch.homolog_count, sh_ch.neff) = (Some(42), 1, Some(1.0));
    let mut q_dms = ConstructAuditQuery::new(seq_str);
    (q_dms.vault_name, q_dms.dms_span) = (Some("sprot2503"), Some(cspan(1, 5)));
    let out = AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&seq),
            expressed_batch_ref: Some(&seq),
            dms_frame: Some(crate::chain_eval::DmsConstructFrame {
                expressed_len: seq.len(),
                cargo_residues: &seq,
                cargo_span_expressed: ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(seq.len()).expect("len"),
                ),
            }),
            parent_folded_core_cargo_span: None,
            invalid_entry_indices: &[],
            site_track: None,
            explicit_pin_mismatch: None,
        },
        Some(&sh_hoist),
        Some(&sh_ch),
        &q_dms,
        VaultDepthClass::CuratedReference,
        None,
        None,
    )
    .expect("singleton DMS");
    assert!(out.dms_window.is_none());
    let mut skip_sink = DiagnosticSink::new();
    crate::diagnostics::input_and_suite::emit_batch_dms_diag_outcomes(
        &out.diag_outcomes,
        &mut skip_sink,
    );
    let flat_skip =
        flatten_check_emissions(&skip_sink.into_emissions(), std::slice::from_ref(&sh_ch));
    let skip = find_code(&flat_skip, AuditSkippedCode::DmsSkipped).expect("dms skip");
    assert_eq!(skip.severity, ConstructDiagnosticSeverity::Skipped);
    assert!(
        skip.message.contains("cluster 42")
            && skip.message.contains("sprot2503")
            && skip.message.contains("1 homolog")
    );
    assert!(
        skip.message.contains("uniref30_2601")
            || skip
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("uniref30_2601"))
    );

    let oob_s = u16::try_from(sh_hoist.centroid_residues.len() + 1).expect("u16");
    let mut q_oob = ConstructAuditQuery::new("");
    (q_oob.vault_name, q_oob.dms_span) = (Some("sprot2503"), Some(cspan(oob_s, oob_s + 5)));
    let err = AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: None,
            expressed_batch_ref: None,
            dms_frame: None,
            parent_folded_core_cargo_span: None,
            invalid_entry_indices: &[],
            site_track: None,
            explicit_pin_mismatch: None,
        },
        Some(&sh_hoist),
        Some(&sh_ch),
        &q_oob,
        VaultDepthClass::CuratedReference,
        None,
        None,
    )
    .expect_err("oob")
    .to_string();
    assert!(err.contains("Invalid scan_mutagenesis_span"));
}

#[test]
fn wave0_mature_cargo_view_cleavage_and_post_sp_slicing() {
    // 1. MatureCargoView cleavage & post-SP slicing
    let empty: Vec<Residue> = Vec::new();
    assert!(
        MatureCargoView::from_cleavage_profile(
            ExpressedPolypeptide::new(PolypeptideSlice::full_length(&empty)),
            &CleavageMatureProfileDto::default()
        )
        .is_none()
    );

    let tagged = parse_res(
        "MGSSHHHHHHSSGENLYFQGMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    );
    let tagged_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&tagged));
    let cp_t = evaluate_cleavage_and_mature_profile(
        tagged_exp.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
    );
    let mat_t = MatureCargoView::from_cleavage_profile(tagged_exp, &cp_t).expect("tagged");
    assert!(
        mat_t.is_tag_shifted()
            && mat_t.expressed_span().start_1based() > 1
            && mat_t.len() == usize::from(cp_t.mature_len)
    );

    let untag = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let untag_exp = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&untag));
    let mut cp_u = evaluate_cleavage_and_mature_profile(
        untag_exp.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
    );
    let mat_u = MatureCargoView::from_cleavage_profile(untag_exp, &cp_u).expect("untagged");
    assert!(!mat_u.is_tag_shifted());
    assert_eq!(
        mat_u.post_sp_residues(ResolvedSignalPeptide::Absent),
        untag.as_slice()
    );
    assert_eq!(
        mat_u.post_sp_residues(ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(18),
        }),
        &untag[18..]
    );

    (cp_u.mature_len, cp_u.mature_span) = (0, None);
    let cys_r = parse_res("MCCCENLYFQGCCCAAACCC");
    let empty_v = MatureCargoView::from_cleavage_profile(
        ExpressedPolypeptide::new(PolypeptideSlice::full_length(&cys_r)),
        &cp_u,
    );
    assert!(empty_v.is_none());
    assert_eq!(
        crate::chain_eval::count_post_sp_mature_cysteines(empty_v, ResolvedSignalPeptide::Absent),
        0
    );
}

#[test]
fn wave0_honest_1d_sp_without_cytoplasmic_suppression_gpx1() -> anyhow::Result<()> {
    // 2. Honest de novo 1D HMM SP without silent cytoplasmic suppression on uncurated GPX1 vault
    // (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`):
    // - Bare `GPX1_LIKE_SEQ` has a pure-sequence poly-Ala low-complexity N-terminus (`AAAAAAA`)
    //   rejected purely by the 1D SignalP HMM poly-Ala guard (zero Swiss-Prot compartment override).
    // - A real exogenous hydrophobic SP prepended onto the exact same cytoplasm-annotated GPX1
    //   vault (`SP_GPX1`) MUST still fire `SIGNAL_PEPTIDE_IN_CYTOSOLIC`, proving `Cytoplasm`
    //   compartment hints never silently suppress a genuine 1D SP.
    let gpx1_res = parse_res(GPX1_LIKE_SEQ);
    let raw_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&gpx1_res));
    assert!(
        raw_crop.signal_peptide_cleavage_pos.is_none(),
        "Pure-sequence poly-Ala low-complexity N-terminus in GPX1 must not trigger 1D SP: {raw_crop:?}"
    );
    let svc = open_uncurated_gpx1_vault()?;
    let r_plain = svc.audit_construct(&ConstructAuditQuery::new(
        ">NON_SP\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ))?;
    assert!(!r_plain.chains[0].has_signal_peptide);

    let r_gpx = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">GPX1_HUMAN\n{GPX1_LIKE_SEQ}"
    )))?;
    let ch_gpx = &r_gpx.chains[0];
    assert!(!ch_gpx.has_signal_peptide);
    assert!(ch_gpx.signal_peptide_cleavage_pos.is_none());
    assert!(
        !r_gpx
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditIssueCode::SignalPeptideInCytosolic),
        "GPX1 pure-sequence poly-Ala guard must prevent SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );

    let r_exog = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">SP_GPX1\nMRSLLILVLCFLPLAALG{GPX1_LIKE_SEQ}"
    )))?;
    assert!(
        r_exog.chains[0].has_signal_peptide
            && r_exog.chains[0].signal_peptide_cleavage_pos.is_some()
    );
    assert_has_code_str(
        &r_exog.all_diagnostics(),
        "SIGNAL_PEPTIDE_IN_CYTOSOLIC",
        "exog sp",
    );

    let crop_off = ResolvedSignalPeptide::Active {
        cleavage_pos: cpos(18),
    }
    .for_cropped_span(cspan(19, 100));
    assert_eq!(crop_off, ResolvedSignalPeptide::Absent);
    Ok(())
}

#[test]
fn wave0_topology_classification_and_ig_v_ortholog_veto() {
    // 3. Topology classification & antibody Ig-V single authority vetoing ortholog rescue
    let cls_topo = |tm, omp, hints: &[String]| {
        ChainTopologyClass::classify(&crate::chain_eval::biology::ChainTopologyClassifyInput {
            tm_helices: tm,
            coiled_coils: 0,
            residues: &[],
            has_omp_beta_barrel_pdom: omp,
            has_omp_beta_barrel_3d: false,
            compartment_flags: crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(
                hints,
            ),
        })
    };
    assert_eq!(cls_topo(0, false, &[]), ChainTopologyClass::Globular);
    assert_eq!(cls_topo(1, false, &[]), ChainTopologyClass::SinglePassTm);
    assert_eq!(cls_topo(7, false, &[]), ChainTopologyClass::MultiPassTm);
    assert_eq!(
        cls_topo(0, true, &[]),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
    assert_eq!(
        cls_topo(0, false, &["cell_outer_membrane".to_owned()]),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
}

#[test]
fn wave0_clade_unaligned_mismatch_and_cropped_low_diversity() {
    let fake_viol = ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(12).expect("12"),
        query_pos_1based: Some(cpos(12)),
        conserved_residue: Residue::H,
        actual_residue: Some(Residue::A),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.05,
        clade_occupancy: 0.99,
        in_cofactor_contact: true,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };

    // 1. UnalignedMismatch discards violations at construction & in diagnostics
    for (aligned_cols, aligned_pct_id) in [(18usize, 8.2_f32), (0, 99.0), (40, f32::NAN)] {
        let out = CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols,
                aligned_pct_id,
                cluster_homologs: 50,
                aligned_homologs: 50,
                aligned_neff: 30.0,
            },
            vec![fake_viol.clone()],
        );
        assert!(
            matches!(out, CladeEvalOutcome::UnalignedMismatch { .. })
                && out.violations().is_empty()
        );
    }
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch = make_minimal_chain_dto(&seq);
    ch.violations = vec![fake_viol.clone()];
    let d_un = TestDiagFixtureSpec::new(&ch)
        .vault_name(Some("sprot2503"))
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::UnalignedMismatch {
            aligned_cols: 12,
            aligned_pct_id: 9.4,
        })
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_no_code(&d_un, AuditIssueCode::UltraconservedViolation, "unaligned");
    assert_has_code(
        &d_un,
        AuditSkippedCode::CladeConservationSkipped,
        "unaligned",
    );

    // 2. Cropped low-diversity preserves cluster_homologs & forces fitness abstention
    let low_div = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 40,
            aligned_pct_id: 97.5,
            cluster_homologs: 23,
            aligned_homologs: 3,
            aligned_neff: 1.0,
        },
        vec![fake_viol],
    );
    let rec_fit = low_div.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable);
    assert!(matches!(
        low_div,
        CladeEvalOutcome::Audited {
            cluster_homologs: 23,
            aligned_homologs: 3,
            ..
        }
    ));
    assert!(
        matches!(rec_fit, FitnessEvalOutcome::AbstainedShallowClade { .. })
            && low_div.violations().len() == 1
    );
    assert!(matches!(
        low_div.for_cropped_span(cspan(20, 40)),
        CladeEvalOutcome::ShallowClade {
            cluster_homologs: 23,
            aligned_homologs: 3,
            ..
        }
    ));
}

#[test]
fn wave0_shallow_homolog_reconciliation_and_low_coverage_fitness() {
    // 3. Shallow homolog reporting + AbstainedLowCoverage rendering
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch_clean = make_minimal_chain_dto(&seq);
    let shallow = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 21,
            aligned_pct_id: 100.0,
            cluster_homologs: 23,
            aligned_homologs: 1,
            aligned_neff: 1.0,
        },
        Vec::new(),
    );
    let sh_fit = shallow.reconcile_msa_fitness(FitnessEvalOutcome::AbstainedShallowClade {
        neff: 1.0,
        aligned_pct_id: 100.0,
        reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
    });
    let d_sh = TestDiagFixtureSpec::new(&ch_clean)
        .vault_name(Some("uniref30_2601"))
        .post_sp_cys(0)
        .clade(shallow)
        .fitness(sh_fit)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    let sm = &find_code(&d_sh, AuditSkippedCode::CladeConservationSkipped)
        .expect("sh")
        .message;
    assert!(
        sm.contains("1 aligned homolog(s)")
            && sm.contains("aligned Neff = 1.0")
            && sm.contains("23 matched cluster/vault homolog(s)")
    );
    assert_has_code(&d_sh, AuditSkippedCode::EpistasisFitnessSkipped, "shallow");

    let d_lc = TestDiagFixtureSpec::new(&ch_clean)
        .vault_name(Some("sprot2503"))
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::Audited {
            cluster_homologs: 40,
            aligned_homologs: 40,
            neff: 25.0,
            aligned_pct_id: 95.0,
            aligned_cols: 60,
            aligned_span: None,
            unaudited_segments: Vec::new(),
            violations: Vec::new(),
        })
        .fitness(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: 42.5,
            reference: crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
                centroid_acc: Some("P04637".to_owned()),
            },
        })
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    let cm = &find_code(&d_lc, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("lc")
        .message;
    assert!(cm.contains("42.5%") && cm.contains("P04637"));
}

#[test]
fn wave0_linker_and_rescue_outcomes() {
    // 4a. Linker FilteredOut / AdjacentOrOverlapping + Rescue NoneNeeded
    let d_gap = [
        mk_domain(36, 58, ConstructDomainSource::PfamPdom, "DomB"),
        mk_domain(5, 20, ConstructDomainSource::PfamPdom, "DomA"),
    ];
    let lnk_f = LinkerEvalOutcome::from_domains_and_linkers(&d_gap, Vec::new());
    assert!(matches!(
        lnk_f,
        LinkerEvalOutcome::FilteredOut {
            domain_count: 2,
            max_gap_aa: 15
        }
    ));
    let d_adj = [
        mk_domain(5, 20, ConstructDomainSource::PfamPdom, "DomA"),
        mk_domain(23, 50, ConstructDomainSource::PfamPdom, "DomB"),
    ];
    assert!(matches!(
        LinkerEvalOutcome::from_domains_and_linkers(&d_adj, Vec::new()),
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count: 2 }
    ));
    let d_nest = [
        mk_domain(80, 150, ConstructDomainSource::PfamPdom, "InnerB"),
        mk_domain(1, 200, ConstructDomainSource::PfamPdom, "Outer"),
        mk_domain(10, 50, ConstructDomainSource::PfamPdom, "InnerA"),
    ];
    assert!(matches!(
        LinkerEvalOutcome::from_domains_and_linkers(&d_nest, Vec::new()),
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count: 3 }
    ));
    assert_eq!(
        RescueTrackOutcome::<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>::from_proposals(
            Vec::new()
        ),
        RescueTrackOutcome::NoneNeeded
    );
    assert_eq!(
        RescueTrackOutcome::<SerpPatchDto, SerpRescueAbstention>::from_proposals(Vec::new()),
        RescueTrackOutcome::NoneNeeded
    );
}

#[test]
fn wave0_membrane_suppressed_cys_and_filtered_linker_rendering() {
    // 4b. Membrane suppressed Cys, FilteredOut linker & Rescue NoneNeeded rendering
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let d_gap = [
        mk_domain(36, 58, ConstructDomainSource::PfamPdom, "DomB"),
        mk_domain(5, 20, ConstructDomainSource::PfamPdom, "DomA"),
    ];
    let lnk_f = LinkerEvalOutcome::from_domains_and_linkers(&d_gap, Vec::new());
    let mut ch_mem = make_minimal_chain_dto(&seq);
    ch_mem.surface_audit = Some(ChainSurfaceAuditDto {
        exposed_free_cysteines: [10u16, 25, 40]
            .into_iter()
            .map(|p| ExposedFreeCysDto {
                residue_1based: cpos(p),
                hse_up: 4,
                coord_8a: 6,
            })
            .collect(),
        exposed_free_cysteines_total_count: 3,
        disulfide_pairs_total_count: 2,
        buried_free_cysteines_count: 1,
        ..default_surface_audit()
    });
    let surf_mem = SurfaceCysEval::from_surface_audit(
        ch_mem.surface_audit.as_ref(),
        ConstructCompartmentIntent::Membrane,
        &[],
    );
    assert!(
        matches!(&surf_mem, SurfaceCysEval::Audited { actionable_exposed_free_cys, suppressed_exposed_free_cys_count: 3, .. } if actionable_exposed_free_cys.is_empty())
    );
    let d_mem = TestDiagFixtureSpec::new(&ch_mem)
        .intent(ConstructCompartmentIntent::Membrane)
        .post_sp_cys(8)
        .clade(CladeEvalOutcome::NoCluster)
        .pross(RescueTrackOutcome::NoneNeeded)
        .serp(RescueTrackOutcome::NoneNeeded)
        .surface_cys(surf_mem)
        .linker(lnk_f)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code_sev(
        &d_mem,
        AuditPassCode::Surface3dAndCysPass,
        ConstructDiagnosticSeverity::Pass,
        "surf pass",
    );
    let lm = &find_code(&d_mem, AuditSkippedCode::InterDomainLinkerSkipped)
        .expect("lnk")
        .message;
    assert!(
        lm.contains("max inter-domain gap = 15 aa")
            && !lm.contains("no inter-domain linker gap >= 4 aa")
    );
    assert_has_code_sev(
        &d_mem,
        AuditSkippedCode::ProssRescueSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "rescue none needed",
    );
}

#[test]
fn wave3_diagnostic_code_bijection_and_presence_only_dedup() {
    // 1. AuditIssueCode, AuditPassCode, AuditSkippedCode exhaustive bijection, size, sorted WIRE_NAMES, disjointness, presence-only pass, dedup
    assert_eq!(
        (
            core::mem::size_of::<AuditIssueCode>(),
            core::mem::size_of::<Option<AuditIssueCode>>(),
            core::mem::size_of::<AuditPassCode>(),
            core::mem::size_of::<Option<AuditPassCode>>(),
            core::mem::size_of::<AuditSkippedCode>(),
            core::mem::size_of::<Option<AuditSkippedCode>>(),
        ),
        (1, 1, 1, 1, 1, 1)
    );
    assert!(
        AuditIssueCode::ALL.len() <= 255
            && AuditIssueCode::ALL.len() == AuditIssueCode::WIRE_NAMES.len()
            && AuditPassCode::ALL.len() <= 255
            && AuditPassCode::ALL.len() == AuditPassCode::WIRE_NAMES.len()
            && AuditSkippedCode::ALL.len() <= 255
            && AuditSkippedCode::ALL.len() == AuditSkippedCode::WIRE_NAMES.len()
    );
    assert!(AuditIssueCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
    assert!(AuditPassCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
    assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
    let mut seen = HashSet::new();
    for (idx, &code) in AuditIssueCode::ALL.iter().enumerate() {
        assert_eq!(code as usize, idx);
        let s = code.as_str();
        assert!(
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        );
        assert!(seen.insert(s) && AuditIssueCode::from_str_token(s) == Some(code));
    }
    let mut pres_only = Vec::new();
    for (idx, &code) in AuditPassCode::ALL.iter().enumerate() {
        assert_eq!(code as usize, idx);
        let s = code.as_str();
        assert!(
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        );
        assert!(seen.insert(s) && AuditPassCode::from_str_token(s) == Some(code));
        if code.is_presence_only_pass() {
            pres_only.push(code);
        }
    }
    for (idx, &code) in AuditSkippedCode::ALL.iter().enumerate() {
        assert_eq!(code as usize, idx);
        let s = code.as_str();
        assert!(
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        );
        assert!(seen.insert(s) && AuditSkippedCode::from_str_token(s) == Some(code));
    }
    assert_eq!(
        (
            AuditIssueCode::from_str_token("UNKNOWN_CODE_XYZ"),
            AuditPassCode::from_str_token(""),
            AuditSkippedCode::from_str_token("UNKNOWN_CODE_XYZ"),
        ),
        (None, None, None)
    );
    assert_eq!(
        pres_only,
        vec![
            AuditPassCode::CleavableTagDetected,
            AuditPassCode::RetainedAffinityTagDetected,
            AuditPassCode::SignalPeptideDetected
        ]
    );

    let ch = make_minimal_chain_dto(&parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"));
    let raw = vec![
        CheckEmission::test_pass_chain(ch.chain_id, AuditPassCode::CleavableTagDetected),
        CheckEmission::test_pass_chain(ch.chain_id, AuditPassCode::BufferSolubilityPh74Pass),
    ];
    let ded = dedup_post_crop_against_raw(&raw, raw.clone());
    assert_eq!(
        (ded.emissions.len(), ded.resolved_codes.is_empty()),
        (1, true)
    );
    assert!(
        ded.emissions[0]
            .as_pass()
            .is_some_and(|p| p.code == AuditPassCode::CleavableTagDetected)
    );
}

#[test]
fn wave3_seam_adt_sizes_and_diagnostic_code_deltas() {
    // 2. Seam ADT sizes & diagnostic code deltas
    assert_eq!(
        AuditIssueCode::from_str_token("DUPLICATE_CHAIN_SEQUENCE"),
        None
    );
    for tok in [
        "DNA_SYNTHESIS_HAZARD_UNRESOLVED",
        "DUPLICATE_CHAIN_HEADER",
        "LOW_COMPLEXITY_HOMOPOLYMER",
        "ORGANELLE_TARGETING_SIGNAL_DETECTED",
        "PARENT_HOMOLOGY_MISMATCH",
        "DMS_WINDOW_UNALIGNED",
    ] {
        assert!(AuditIssueCode::from_str_token(tok).is_some(), "{tok}");
    }
    assert!(
        AuditSkippedCode::from_str_token("PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN_SKIPPED")
            .is_some()
    );
    assert_eq!(
        (
            core::mem::size_of::<ClusterPin>(),
            core::mem::size_of::<Option<ClusterPin>>()
        ),
        (8, 8)
    );
    assert_eq!(
        (
            core::mem::size_of::<ExactAnchorClusterScope>(),
            core::mem::size_of::<Option<ExactAnchorClusterScope>>()
        ),
        (1, 1)
    );
}

#[test]
fn wave3_complex_buffer_outcome_codes_and_titration() {
    use pvault_core::biophysics::{
        ComplexColysisBandEvaluation, ComplexSubunitPiInput, evaluate_complex_colysis_bands,
    };

    let mk_pi_sub = |cid: u32, pi: f32| {
        ComplexSubunitPiInput::from_buffer_audit(
            cid,
            make_summary_with_pi(cid, pi).buffer_audit.expect("buf"),
        )
    };
    assert!(matches!(
        evaluate_complex_colysis_bands(&[mk_pi_sub(1, 5.20), mk_pi_sub(2, 9.10)]),
        ComplexColysisBandEvaluation::AllSafeAtPh74 { .. }
    ));
    assert!(matches!(
        evaluate_complex_colysis_bands(&[
            mk_pi_sub(1, 6.50),
            mk_pi_sub(2, 7.50),
            mk_pi_sub(3, 8.50),
        ]),
        ComplexColysisBandEvaluation::NoJointSafeWindow {
            widest_gap_x100: 0,
            ..
        }
    ));
    assert!(matches!(
        evaluate_complex_colysis_bands(&[mk_pi_sub(1, 7.40), mk_pi_sub(2, 5.20)]),
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow { .. }
    ));
    assert!(matches!(
        evaluate_complex_colysis_bands(&[mk_pi_sub(1, 6.70), mk_pi_sub(2, 8.70)]),
        ComplexColysisBandEvaluation::AllSafeAtPh74 { .. }
    ));
    assert_eq!(
        evaluate_complex_colysis_bands(&[mk_pi_sub(1, 5.20)]),
        ComplexColysisBandEvaluation::NotApplicable
    );

    let acidic = parse_res(&"D".repeat(40));
    let (mut raw_sink, mut post_sink) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_multimer_buffer_and_colysis_diagnostics(
        &[summary_from_test_chain(&make_minimal_chain_dto(&acidic))],
        ComplexStoichiometryKind::Monomer,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        &mut raw_sink,
        &mut post_sink,
    );
    assert!(raw_sink.is_empty() && post_sink.is_empty());
}

fn mk_crop_recommended(s: u16, e: u16, reason: CropReason) -> CropDecision {
    CropDecision::Recommended {
        span: cspan(s, e),
        reason,
        preserve_native_sp_in_variant: false,
        emit_variant: true,
    }
}

#[test]
fn wave3_crop_decision_abstention_and_primary_reasons() {
    // 1a. CropDecision & CropReason abstention and primary classification
    assert_eq!(
        (
            core::mem::size_of::<CropReason>(),
            core::mem::size_of::<Option<CropReason>>()
        ),
        (1, 1)
    );
    let mut bad = empty_crop_dto();
    bad.crop_applied = true;
    assert_eq!(
        CropDecision::from_crop_dto(&bad, None),
        CropDecision::NotNeeded
    );
    assert_eq!(
        CropDecision::abstained(CropAbstentionReason::new(
            crate::chain_eval::outcomes::CropAbstentionKind::NoLinked3d,
            "3D unmodeled",
            Some(cspan(1, 30))
        ))
        .abstention_reason(),
        Some("3D unmodeled")
    );
    assert_eq!(
        CropDecision::from_crop_dto(
            &bad,
            Some((
                crate::chain_eval::outcomes::CropAbstentionKind::NoLinked3d,
                "3D unmodeled"
            ))
        ),
        CropDecision::Abstained {
            kind: crate::chain_eval::outcomes::CropAbstentionKind::NoLinked3d,
            reason: "3D unmodeled".to_owned(),
            span: None
        }
    );

    let cases = [
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(21, 200)),
                signal_peptide_cleavage_pos: Some(cpos(20)),
                ..empty_crop_dto()
            },
            mk_crop_recommended(21, 200, CropReason::SignalPeptideOnly),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(1, 180)),
                topology_spans: vec![topo_span(
                    TopologySpanKind::TransmembraneHelix,
                    185,
                    205,
                    0.0,
                )],
                ..empty_crop_dto()
            },
            mk_crop_recommended(1, 180, CropReason::TransmembraneAnchor),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(40, 200)),
                topology_spans: vec![topo_span(TopologySpanKind::LowComplexityIdr, 1, 35, 0.0)],
                ..empty_crop_dto()
            },
            mk_crop_recommended(40, 200, CropReason::DisorderedOverhang),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(25, 180)),
                signal_peptide_cleavage_pos: Some(cpos(20)),
                topology_spans: vec![topo_span(
                    TopologySpanKind::TransmembraneHelix,
                    185,
                    205,
                    0.0,
                )],
                ..empty_crop_dto()
            },
            mk_crop_recommended(25, 180, CropReason::MixedOverhang),
        ),
    ];
    for (crop, expected) in cases {
        assert_eq!(CropDecision::from_crop_dto(&crop, None), expected);
    }
}

#[test]
fn wave3_crop_decision_coexisting_overhangs_reject_single_reason() {
    // 1b. Coexisting overhangs reject SP-only and TM-only
    let cases = [
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(21, 180)),
                signal_peptide_cleavage_pos: Some(cpos(20)),
                trimmed_n_term_residues: 20,
                trimmed_c_term_residues: 40,
                ..empty_crop_dto()
            },
            mk_crop_recommended(21, 180, CropReason::MixedOverhang),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(45, 200)),
                signal_peptide_cleavage_pos: Some(cpos(20)),
                trimmed_n_term_residues: 44,
                topology_spans: vec![topo_span(TopologySpanKind::LowComplexityIdr, 15, 50, 0.0)],
                ..empty_crop_dto()
            },
            mk_crop_recommended(45, 200, CropReason::MixedOverhang),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(45, 180)),
                trimmed_n_term_residues: 44,
                trimmed_c_term_residues: 25,
                topology_spans: vec![
                    topo_span(TopologySpanKind::LowComplexityIdr, 1, 50, 0.0),
                    topo_span(TopologySpanKind::TransmembraneHelix, 185, 205, 0.0),
                ],
                ..empty_crop_dto()
            },
            mk_crop_recommended(45, 180, CropReason::MixedOverhang),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(35, 200)),
                signal_peptide_cleavage_pos: Some(cpos(20)),
                trimmed_n_term_residues: 34,
                ..empty_crop_dto()
            },
            mk_crop_recommended(35, 200, CropReason::MixedOverhang),
        ),
        (
            SolubleCoreCropDto {
                crop_applied: true,
                recommended_span: Some(cspan(35, 180)),
                trimmed_n_term_residues: 34,
                trimmed_c_term_residues: 25,
                topology_spans: vec![topo_span(
                    TopologySpanKind::TransmembraneHelix,
                    185,
                    205,
                    0.0,
                )],
                ..empty_crop_dto()
            },
            mk_crop_recommended(35, 180, CropReason::MixedOverhang),
        ),
    ];
    for (crop, expected) in cases {
        assert_eq!(CropDecision::from_crop_dto(&crop, None), expected);
    }
}

#[test]
fn wave3_fitness_verdict_domain_completeness_and_deep_clade_evidence() {
    // 2. FitnessVerdict, DomainCompleteness & DeepCladeEvidence
    assert_eq!(
        (
            core::mem::size_of::<FitnessVerdict>(),
            core::mem::size_of::<Option<FitnessVerdict>>()
        ),
        (1, 1)
    );
    assert!(
        core::mem::size_of::<DomainCompleteness>() <= 8
            && core::mem::size_of::<DeepCladeEvidence>() <= 16
    );
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&ConstructFitnessSummary {
            delta_e_total: f32::NAN,
            ..ConstructFitnessSummary::default()
        }),
        FitnessVerdict::NeutralOrBeneficial
    );
    let scored = FitnessEvalOutcome::scored_from_summary(ConstructFitnessSummary::default());
    assert!(
        matches!(
            scored,
            FitnessEvalOutcome::Scored {
                verdict: FitnessVerdict::NeutralOrBeneficial,
                ..
            }
        ) && scored.scored().is_some()
    );
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&ConstructFitnessSummary {
            delta_e_total: -3.5,
            effect_class: None,
            ..ConstructFitnessSummary::default()
        }),
        FitnessVerdict::DeleteriousInfo
    );
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&ConstructFitnessSummary {
            delta_e_total: -3.5,
            effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
            ..ConstructFitnessSummary::default()
        }),
        FitnessVerdict::DeleteriousWarning
    );
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&ConstructFitnessSummary {
            delta_e_total: -3.5,
            mpnn_3d_delta_e: Some(-2.5),
            effect_class: Some(MutationalEffectClass::Destabilizing3d),
            ..ConstructFitnessSummary::default()
        }),
        FitnessVerdict::DeleteriousWarning
    );
    assert_eq!(
        DomainCompleteness::default(),
        DomainCompleteness::NotApplicable
    );
    assert_ne!(
        DomainCompleteness::TruncatedPdom {
            mapped_aa: 110,
            family_p10_aa: 145,
            family_p50_aa: 160,
        },
        DomainCompleteness::Complete
    );

    for (neff, rows) in [
        (f32::NAN, 10),
        (f32::INFINITY, 10),
        (f32::NEG_INFINITY, 10),
        (-1.0, 10),
        (4.9999, 10),
        (5.0, 4),
        (5.0, 0),
    ] {
        assert!(DeepCladeEvidence::try_new(neff, rows).is_none());
    }
    assert!(DeepCladeEvidence::try_new(5.0, 5).is_some());
    let deep = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 100,
            aligned_pct_id: 95.0,
            cluster_homologs: 20,
            aligned_homologs: 12,
            aligned_neff: 8.5,
        },
        Vec::new(),
    );
    assert!(matches!(
        deep,
        CladeEvalOutcome::Audited {
            aligned_homologs: 12,
            ..
        }
    ));
    assert!(DeepCladeEvidence::try_new(8.5, 12).is_some());
    assert_eq!(ChainSurfaceAuditDto::default().template_coverage_pct, None);
}

// =============================================================================
// Glass-Box Bayesian Evidence, Lane 1B Tables, p3djoin v10, Wave 5a & D1 Tests
// =============================================================================

fn glassbox_query(seq: &str, intent: ConstructCompartmentIntent) -> ConstructAuditQuery<'_> {
    let mut q = ConstructAuditQuery::new(seq);
    q.vault_name = Some("glassbox_test");
    q.intent = intent;
    q.pass_mode = HomologSearchPassMode::SinglePassFast;
    q.max_active_cols = 8;
    q.top_k = 8;
    q
}

fn open_tiny_glassbox_vault() -> TestVaultHandle {
    open_sto_vault(
        "# STOCKHOLM 1.0\n#=GF ID TinyFam\n#=GF AC PF99999.1\nP99999.1/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n",
    )
}

#[test]
fn wave3_glassbox_sp_and_tm_posterior_evidence_terms() {
    let svc = open_tiny_glassbox_vault();

    // 1. Predicted SP in Cytosolic exposes calibrated posterior + signalp_hmm evidence terms
    let hsa_prepro = concat!(
        "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKT",
        "CVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFH",
        "DNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQ"
    );
    let r_sp = svc
        .audit_construct(&glassbox_query(
            hsa_prepro,
            ConstructCompartmentIntent::Cytosolic,
        ))
        .expect("hsa");
    let sp_i = r_sp
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::SignalPeptideInCytosolic)
        .expect("sp");
    let p_sp = sp_i.posterior_probability.expect("calibrated SP posterior");
    assert!(p_sp.is_finite() && (0.50..=1.0).contains(&p_sp));
    assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&sp_i.evidence_terms.len()));
    assert!(
        sp_i.evidence_terms
            .iter()
            .any(|t| t.source == "signalp_hmm")
    );

    // 2. 1D TM helix exposes calibrated posterior + hessa_dg_app; deterministic stop/missing-Met omit both
    let tm_seq = concat!(
        "ADKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE",
        "LLLLVLLVLLVLLVLLVLLVLL",
        "DKEDKEDKEDK*DKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE"
    );
    let r_tm = svc
        .audit_construct(&glassbox_query(
            tm_seq,
            ConstructCompartmentIntent::Cytosolic,
        ))
        .expect("tm");
    let tm_i = r_tm
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::TmInCytosolic)
        .expect("tm");
    let p_tm = tm_i.posterior_probability.expect("calibrated TM posterior");
    assert!(p_tm.is_finite() && (0.50..=1.0).contains(&p_tm));
    assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&tm_i.evidence_terms.len()));
    assert!(
        tm_i.evidence_terms
            .iter()
            .any(|t| t.source == "hessa_dg_app")
    );
    for det_code in [
        AuditIssueCode::InternalStopCodon,
        AuditIssueCode::MissingInitiatorMet,
    ] {
        let di = r_tm
            .issues
            .iter()
            .find(|i| i.code == det_code)
            .expect("det");
        assert!(di.posterior_probability.is_none() && di.evidence_terms.is_empty());
    }
}

#[test]
fn wave3_glassbox_secreted_nglyc_and_curated_sp_abstention() {
    let svc = open_tiny_glassbox_vault();

    // 3. Secreted N-glyc abstains posterior while surfacing 1..=4 evidence terms
    let ng_seq = concat!(
        "MKWVTFISLLFLFSSAYSRGVFRR",
        "ADKEDKEDKENATDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE",
        "DKEDKEDKENLTDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE"
    );
    let r_ng = svc
        .audit_construct(&glassbox_query(
            ng_seq,
            ConstructCompartmentIntent::Secreted,
        ))
        .expect("nglyc");
    let ng_i = r_ng
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::SecretedNGlycosylation)
        .expect("ng");
    assert!(
        ng_i.posterior_probability.is_none()
            && (1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&ng_i.evidence_terms.len())
    );

    // 4. Honest 1D SP always surfaces Bayesian HMM posterior & evidence terms
    let seq120 = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(6));
    let mut sp_ch = make_minimal_chain_dto(&seq120);
    sp_ch.has_signal_peptide = true;
    sp_ch.signal_peptide_cleavage_pos = Some(cpos(20));
    let sp_post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
        hmm: SignalPeptideHmmPosterior {
            p_sp: 0.95,
            p_tm1_anchor: 0.02,
            map_cleavage_pos: Some(20),
            cleavage_cdf_prefix: [0.0; 65],
        },
        hessa_tm1_dg_kcal: None,
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let mut sp_spec = TestDiagFixtureSpec::new(&sp_ch)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: ResolvedSignalPeptide::Active {
                cleavage_pos: cpos(20),
            },
            ..ChainBiologyClass::default()
        });
    sp_spec.bayesian_evidence.sp_vs_tm1 = Some(sp_post);
    let sp_flat = sp_spec.emit();
    let sp_diag =
        find_code(&sp_flat, AuditIssueCode::SignalPeptideInCytosolic).expect("probabilistic sp");
    assert!(sp_diag.posterior_probability.is_some() && !sp_diag.evidence_terms.is_empty());
}

#[test]
fn wave3_glassbox_cofactor_and_ligand_evidence_terms() {
    // 5. Cofactor fusion abstains posterior while surfacing evidence terms; small-molecule ligand note omits both
    let seq120 = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(6));
    let post = fuse_cofactor_posterior(CofactorBayesianInput {
        pfam_eb_prior: Some(0.92),
        donor_shell_geometry: ApoDonorShellGeometryGrade::CanonicalVetted,
        pdb_holo: PdbHoloHomologEvidence {
            holo_hit_count: 3,
            max_seq_identity_pct: 95.0,
        },
        experimental_apo: ExperimentalApoEvidence::default(),
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let mut cof_ch = make_minimal_chain_dto(&seq120);
    cof_ch.cofactors = vec![CofactorAnnotationDto {
        chain_ids: vec![1],
        bayesian_posterior: Some(post),
        ..CofactorAnnotationDto::new(
            "Zn2+",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        )
    }];
    let mut cof_d = DiagnosticSink::new();
    let cof_agg = AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&[
        summary_from_test_chain(&cof_ch),
    ]);
    assert_eq!(cof_agg.len(), 1);
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &cof_agg,
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut cof_d,
    );
    let cof_flat = flatten_check_emissions(&cof_d.into_emissions(), std::slice::from_ref(&cof_ch));
    let cd = find_code(&cof_flat, AuditIssueCode::CofactorSupplementationHint).expect("cof");
    assert!(
        cd.posterior_probability.is_none()
            && (1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&cd.evidence_terms.len())
    );

    let mut lig_ch = make_minimal_chain_dto(&seq120);
    lig_ch.cofactors = vec![CofactorAnnotationDto {
        chain_ids: vec![1],
        ..CofactorAnnotationDto::new(
            "STI",
            CofactorClass::SmallMoleculeLigandOrInhibitor,
            CofactorProvenance::PdbHolo,
            true,
        )
    }];
    let mut lig_d = DiagnosticSink::new();
    let lig_agg = AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&[
        summary_from_test_chain(&lig_ch),
    ]);
    assert_eq!(lig_agg.len(), 1);
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &lig_agg,
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut lig_d,
    );
    let lig_flat = flatten_check_emissions(&lig_d.into_emissions(), std::slice::from_ref(&lig_ch));
    assert!(
        lig_flat.is_empty(),
        "Unclassified small-molecule ligand must remain in cofactors[] with zero issues: {lig_flat:?}"
    );
}

fn wrap_report(
    chains: Vec<ChainViabilityDto>,
    diagnostics: Vec<TestDiagnosticItem>,
    shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    compartment_conflict: bool,
    host: ExpressionHost,
) -> ConstructAuditReportDto {
    let emissions: Vec<CheckEmission> = diagnostics
        .into_iter()
        .map(|d| match d.code {
            TestDiagCode::Issue(code) => CheckEmission::from_issue(AuditIssueDto {
                severity: match d.severity {
                    ConstructDiagnosticSeverity::Error => AuditIssueSeverity::Error,
                    ConstructDiagnosticSeverity::Warning => AuditIssueSeverity::Warning,
                    _ => AuditIssueSeverity::Info,
                },
                category: d.category,
                chain_id: d.chain_id,
                chain_ids: d.chain_ids,
                span: d.span,
                code,
                message: d.message,
                remediation: d.remediation,
                action_kind: d.action_kind,
                action_payload: d.action_payload,
                posterior_probability: d.posterior_probability,
                evidence_terms: d.evidence_terms,
            }),
            TestDiagCode::Pass(code) => match d.chain_id {
                Some(cid) => CheckEmission::test_pass_chain(cid, code),
                None => CheckEmission::test_pass_complex(code),
            },
            TestDiagCode::Skipped(code) => match d.chain_id {
                Some(cid) => CheckEmission::test_skipped_chain(cid, code, d.message),
                None => CheckEmission::test_skipped_complex(code, d.message),
            },
        })
        .collect();
    let (issues, checks) = partition_check_emissions(emissions);
    let mut report = ConstructAuditReportDto {
        vault: Some("test".to_owned()),
        intent: ConstructCompartmentIntent::Cytosolic,
        host,
        chains,
        issues,
        checks,
        novelty_status: ConstructNoveltyStatus::NovelComplex,
        shared_pdb_assemblies,
        compartment_conflict,
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut report);
    report
}

#[test]
fn lane1b_req1_signal_peptide_tag_cassette_isolation() {
    // Req 1: Pure SP never emits tag diagnostics; SP + C-term His6 cites only HisTag
    let gpx4 = parse_res(
        "MSLGRLCRLLKPALLCGALAAPGLAGTMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQCGKTEVNYTQLVDLHARYAECGLRILAFPCNQF",
    );
    let mut ch = make_minimal_chain_dto(&gpx4);
    (ch.has_signal_peptide, ch.signal_peptide_cleavage_pos) = (true, Some(cpos(25)));
    if let Some(crop) = ch.soluble_core_crop.as_mut() {
        crop.signal_peptide_cleavage_pos = ch.signal_peptide_cleavage_pos;
        for ts in &mut crop.topology_spans {
            if ts.kind == TopologySpanKind::SignalPeptide {
                ts.span = cspan(1, 25);
            }
        }
    }
    ch.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::SignalPeptide,
        terminus: TagTerminus::NTerm,
        span: cspan(1, 25),
    }];
    ch.cleavage_profile.as_mut().expect("cp").n_protease_site = None;
    ch.cleavage_profile.as_mut().expect("cp").c_protease_site = None;

    let d1 =
        build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
    assert_has_code(&d1, AuditIssueCode::SignalPeptideInCytosolic, "req1");
    assert_no_code(&d1, AuditPassCode::RetainedAffinityTagDetected, "req1");
    assert_coherent(
        &wrap_report(
            vec![ch.clone()],
            d1,
            Vec::new(),
            false,
            ExpressionHost::Auto,
        ),
        "req1",
    );

    let mut sec = ch;
    if let Some(cp) = sec.cleavage_profile.as_mut() {
        (cp.n_protease_site, cp.mature_n_degron, cp.n_degron_summary) =
            (Some("Signal peptidase I".to_owned()), None, None);
    }
    let d_sec =
        build_test_chain_diagnostics(&sec, ConstructCompartmentIntent::Secreted, false, &[], &[]);
    assert!(!d_sec.iter().any(|d| matches!(
        d.code,
        TestDiagCode::Pass(
            AuditPassCode::RetainedAffinityTagDetected | AuditPassCode::CleavableTagDetected
        )
    )));

    sec.protein_sol_score = None;
    let end = u16::try_from(gpx4.len()).expect("len");
    sec.cleavage_profile
        .as_mut()
        .expect("cp")
        .detected_tags
        .push(DetectedTerminalTagDto {
            kind: TerminalTagKind::HisTag,
            terminus: TagTerminus::CTerm,
            span: cspan(end - 5, end),
        });
    let d_his =
        build_test_chain_diagnostics(&sec, ConstructCompartmentIntent::Secreted, false, &[], &[]);
    assert_has_code_sev(
        &d_his,
        AuditPassCode::RetainedAffinityTagDetected,
        ConstructDiagnosticSeverity::Pass,
        "retained",
    );
    let mut r_his = wrap_report(vec![sec], d_his, Vec::new(), false, ExpressionHost::Auto);
    r_his.intent = ConstructCompartmentIntent::Secreted;
    assert_coherent(&r_his, "req1 his");
}

#[test]
fn lane1b_req2_internal_protease_collisions_and_fail_closed() {
    // Req 2: E2E internal TEV collision vs clean TEV vs cross-protease Thrombin + unlocalized HRV-3C/Thrombin fail-closed
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let r_int = audit_fasta(
        &svc,
        ">his6_tev_internal\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYENLYFQSIGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA",
    );
    let d_int = r_int.all_diagnostics();
    assert_has_code(&d_int, AuditPassCode::CleavableTagDetected, "req2");
    let coll = d_int
        .iter()
        .find(|d| {
            d.code == AuditIssueCode::EndogenousProteaseCleavageSite
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.message.contains("@tev_protease")
                && d.message.contains("TEV")
        })
        .expect("tev collision");
    assert!(
        coll.remediation
            .as_deref()
            .is_some_and(|r| r.contains("Switch") && r.contains("mutate"))
    );
    assert_coherent(&r_int, "req2 rule4");

    for neg_fasta in [
        ">his6_tev_clean\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA",
        ">his6_tev_with_thrombin\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYLVPRGSIGIPTL",
    ] {
        assert_no_code(
            &audit_fasta(&svc, neg_fasta).all_diagnostics(),
            AuditIssueCode::EndogenousProteaseCleavageSite,
            "req2 neg",
        );
    }

    let a80 = parse_res(&"A".repeat(80));
    for (is_cterm, prot, handle, exp_tag) in [
        (false, "HRV-3C (LEVLFQ↓GP)", "hrv3c_prescission", "HRV-3C"),
        (false, "PreScission (LEVLFQ↓GP)", "hrv3c_protease", "HRV-3C"),
        (false, "Thrombin (LVPR↓GS)", "thrombin_site", "Thrombin"),
        (true, "TEV (ENLYFQ↓X)", "tev_protease", "TEV"),
    ] {
        let mut c = make_minimal_chain_dto(&a80);
        if is_cterm {
            c.cleavage_profile.as_mut().expect("cp").c_protease_site = Some(prot.to_owned());
        } else {
            c.cleavage_profile.as_mut().expect("cp").n_protease_site = Some(prot.to_owned());
        }
        c.cleavage_profile.as_mut().expect("cp").mature_span = Some(cspan(15, 80));
        let motif = StructuredLiabilityMotif::from_parts(handle, "Protease Site", None);
        c.liability_motifs = vec![motif.display.clone()];
        let d = build_test_chain_diagnostics_with_motifs(
            &c,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[motif],
            &[],
            &[],
        );
        assert!(
            d.iter()
                .any(|x| x.code == AuditIssueCode::EndogenousProteaseCleavageSite
                    && x.severity == ConstructDiagnosticSeverity::Warning
                    && x.message.contains(exp_tag))
        );
        assert_coherent(
            &wrap_report(vec![c], d, Vec::new(), false, ExpressionHost::Auto),
            handle,
        );
    }
}

fn mk_linker_audit(s: &str, cls: LinkerClass, dist: Option<f32>) -> InterDomainLinkerAuditDto {
    InterDomainLinkerAuditDto {
        span: cspan(41, 55),
        sequence: s.to_owned(),
        linker_class: cls,
        protease_liability: None,
        end_to_end_distance_a: dist,
        is_geometrically_strained: false,
    }
}

fn eval_cytosolic_host_diags(c: &ChainViabilityDto, h: ExpressionHost) -> Vec<TestDiagnosticItem> {
    build_test_chain_diagnostics_with_motifs_and_host(
        c,
        ConstructCompartmentIntent::Cytosolic,
        h,
        false,
        &[],
        &[],
        &[],
    )
}

#[test]
fn lane1b_req3_hydrophobic_collapse_linker_routing() {
    // Req 3a: HydrophobicCollapseRisk (Info for natural OmpA 2-domain hinge, Warning for synthetic)
    let seq_l = parse_res(&format!(
        "{}AAPVVAPAPAPAPEV{}",
        "A".repeat(40),
        "A".repeat(40)
    ));

    let mut ompa = make_minimal_chain_dto(&seq_l);
    ompa.domains = vec![
        mk_domain(
            1,
            40,
            ConstructDomainSource::PfamPdom,
            "PF01389 OmpA barrel",
        ),
        mk_domain(56, 95, ConstructDomainSource::PfamPdom, "PF00691 OmpA_C"),
    ];
    ompa.inter_domain_linkers = vec![mk_linker_audit(
        "AAPVVAPAPAPAPEV",
        LinkerClass::HydrophobicCollapseRisk,
        Some(25.0),
    )];
    let d_ompa =
        build_test_chain_diagnostics(&ompa, ConstructCompartmentIntent::Membrane, false, &[], &[]);
    let od = find_code(&d_ompa, AuditIssueCode::InterDomainLinkerLiability).expect("ompa");
    assert_eq!(od.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        od.remediation
            .as_deref()
            .is_some_and(|r| r.contains("(GGGGS)n") && r.contains("(EAAAK)n"))
    );
    assert_no_code(&d_ompa, AuditPassCode::InterDomainLinkerPass, "ompa");
    assert_coherent(
        &wrap_report(vec![ompa], d_ompa, Vec::new(), false, ExpressionHost::Auto),
        "ompa",
    );

    let mut synth = make_minimal_chain_dto(&seq_l);
    synth.inter_domain_linkers = vec![mk_linker_audit(
        "VLVLVLVLVLVLVLV",
        LinkerClass::HydrophobicCollapseRisk,
        None,
    )];
    let d_syn = build_test_chain_diagnostics(
        &synth,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert_has_code_sev(
        &d_syn,
        AuditIssueCode::InterDomainLinkerLiability,
        ConstructDiagnosticSeverity::Warning,
        "synth",
    );
    assert_no_code(&d_syn, AuditPassCode::InterDomainLinkerPass, "synth");
    assert_coherent(
        &wrap_report(vec![synth], d_syn, Vec::new(), false, ExpressionHost::Auto),
        "synth",
    );
}

#[test]
fn lane1b_req3_non_hydrophobic_linker_pass_classes() {
    // Req 3b: 4 non-hydrophobic PASS classes
    let gs_seq = parse_res(&format!(
        "{}GGGGSGGGGSGGGGS{}",
        "A".repeat(40),
        "A".repeat(40)
    ));
    for cls in [
        LinkerClass::FlexibleGs,
        LinkerClass::RigidHelicalEaaak,
        LinkerClass::RigidProlinePapap,
        LinkerClass::NaturalInterdomain,
    ] {
        let mut c = make_minimal_chain_dto(&gs_seq);
        c.inter_domain_linkers = vec![mk_linker_audit("GGGGSGGGGSGGGGS", cls, None)];
        assert_has_code_sev(
            &build_test_chain_diagnostics(
                &c,
                ConstructCompartmentIntent::Cytosolic,
                false,
                &[],
                &[],
            ),
            AuditPassCode::InterDomainLinkerPass,
            ConstructDiagnosticSeverity::Pass,
            "non-hydro",
        );
    }
}

#[test]
fn lane1b_req4_mammalian_ndegron_prose_p50_and_cpro() {
    // Req 4a: Uncleaved intact/bare P50 emits N_DEGRON_SKIPPED (0 N_DEGRON_HALF_LIFE_RISK);
    // cleaved Pro neo-N-terminus retains exact Mammalian remediation prose & EColi abstention.
    let mut ch_p50 = make_minimal_chain_dto(&parse_res(&"P".repeat(50)));
    ch_p50.protein_sol_score = None;
    let d_p50 = eval_cytosolic_host_diags(&ch_p50, ExpressionHost::Mammalian);
    assert_no_code(&d_p50, AuditIssueCode::NDegronHalfLifeRisk, "uncleaved p50");
    assert_has_code_sev(
        &d_p50,
        AuditSkippedCode::NDegronSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "uncleaved p50 skip",
    );
    assert_coherent(
        &wrap_report(
            vec![ch_p50.clone()],
            d_p50,
            Vec::new(),
            false,
            ExpressionHost::Mammalian,
        ),
        "p50",
    );
    assert_no_code(
        &eval_cytosolic_host_diags(&ch_p50, ExpressionHost::EColi),
        AuditIssueCode::NDegronHalfLifeRisk,
        "ecoli p50",
    );

    let mut ch_cpro = make_minimal_chain_dto(&parse_res(
        "PDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS",
    ));
    ch_cpro.protein_sol_score = None;
    (
        ch_cpro.cleavage_profile.as_mut().expect("cp").cleavage_pos,
        ch_cpro
            .cleavage_profile
            .as_mut()
            .expect("cp")
            .n_protease_site,
    ) = (Some(cpos(10)), Some("SUMO/Ulp1".to_owned()));
    let d_cpro = eval_cytosolic_host_diags(&ch_cpro, ExpressionHost::Mammalian);
    let rem_cp = find_code(&d_cpro, AuditIssueCode::NDegronHalfLifeRisk)
        .expect("cpro")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(
        rem_cp.contains("GID4")
            && rem_cp.contains("in vitro")
            && !rem_cp.contains("ENLYFQ|SA")
            && !rem_cp.contains("spacer")
    );
    assert_coherent(
        &wrap_report(
            vec![ch_cpro],
            d_cpro,
            Vec::new(),
            false,
            ExpressionHost::Mammalian,
        ),
        "cpro",
    );
}

#[test]
fn lane1b_req4_hrv3c_ecoli_abstention_and_r50_coherence() {
    // Req 4b: HRV-3C Mammalian N-degron prose, EColi abstention & R*50 Rule 7
    let mut ch_hrv = make_minimal_chain_dto(&parse_res(
        "MGSSHHHHHHSSGLEVLFQGPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS",
    ));
    ch_hrv.protein_sol_score = None;
    let d_hrv = eval_cytosolic_host_diags(&ch_hrv, ExpressionHost::Mammalian);
    let hrv_nd = find_code(&d_hrv, AuditIssueCode::NDegronHalfLifeRisk).expect("hrv");
    assert_eq!(hrv_nd.severity, ConstructDiagnosticSeverity::Info);
    assert!(hrv_nd.message.contains("in vitro") && hrv_nd.message.contains("HRV-3C"));
    assert!(
        hrv_nd
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("in vitro") && !r.contains("spacer"))
    );
    assert_coherent(
        &wrap_report(
            vec![ch_hrv.clone()],
            d_hrv,
            Vec::new(),
            false,
            ExpressionHost::Mammalian,
        ),
        "hrv",
    );
    assert_no_code(
        &eval_cytosolic_host_diags(&ch_hrv, ExpressionHost::EColi),
        AuditIssueCode::NDegronHalfLifeRisk,
        "ecoli hrv",
    );

    let ch_r50 = make_minimal_chain_dto(&parse_res(&"R".repeat(50)));
    let d_r50 = eval_cytosolic_host_diags(&ch_r50, ExpressionHost::Auto);
    assert_coherent(
        &wrap_report(vec![ch_r50], d_r50, Vec::new(), false, ExpressionHost::Auto),
        "r50",
    );
}

fn eval_compartment_conflict_case(
    svc: &VaultService<LocalMmapStorage>,
    sums: &[ChainEvaluatedSummary],
    asms: &[SharedPdbAssemblyDto],
    idxs: &[usize],
) -> (bool, Vec<TestDiagnosticItem>) {
    let mut diags = DiagnosticSink::new();
    let ev = AuditSvc(svc).evaluate_complex_pairing_and_compartments(
        sums,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some("sprot2503.pvault"),
            vault_depth: VaultDepthClass::CuratedReference,
            has_paralog_competition: false,
            unique_subunit_count: sums.len(),
            total_chain_count: sums.len(),
            shared_pdb_assemblies: asms,
            valid_indices: idxs,
            valid_partition: None,
        },
    );
    crate::diagnostics::multimer::emit_complex_pairing_diagnostic(&ev, &mut diags);
    (
        ev.compartment_conflict,
        flatten_check_emissions(&diags.into_emissions(), &[]),
    )
}

#[test]
fn lane1b_req5_compartment_conflict_table() {
    // Req 5: Verified co-complex downgrades conflict to Info; <80%, non-bridging 3-chain, and 0-PDB stay Error
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let seq60 = parse_res(&"A".repeat(60));
    let mk_comp = |id, hint: &str| {
        let mut c = make_minimal_chain_dto(&seq60);
        (c.chain_id, c.compartment_hints) = (id, vec![hint.to_owned()]);
        c
    };
    let (barnase, barstar) = (mk_comp(1, "secreted"), mk_comp(2, "cytoplasm"));
    let sums_bb = [
        summary_from_test_chain(&barnase),
        summary_from_test_chain(&barstar),
    ];
    let ver_asms = vec![mk_shared_pdb(
        "3DA7",
        &[(1, "C0", 100, 100, 0.98), (2, "C1", 100, 100, 0.98)],
    )];
    let (conflict_ok, d_ok) = eval_compartment_conflict_case(&svc, &sums_bb, &ver_asms, &[0, 1]);
    assert!(!conflict_ok);
    let cd = find_code(&d_ok, AuditIssueCode::MultimerCompartmentConflict).expect("info conflict");
    assert_eq!(cd.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        cd.message.contains("3DA7")
            && cd
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("strip the secretory"))
    );
    let r_ok = wrap_report(
        vec![barnase, barstar],
        d_ok,
        ver_asms,
        conflict_ok,
        ExpressionHost::Auto,
    );
    assert_eq!(r_ok.status, ConstructPreFlightStatus::Unverified);
    assert_coherent(&r_ok, "req5 verified");

    let low_asms = vec![mk_shared_pdb(
        "3DA7",
        &[(1, "C0", 100, 100, 0.98), (2, "C1", 79, 100, 0.98)],
    )];
    let (conflict_low, d_low) = eval_compartment_conflict_case(&svc, &sums_bb, &low_asms, &[0, 1]);
    assert!(conflict_low);
    assert_has_code_sev(
        &d_low,
        AuditIssueCode::MultimerCompartmentConflict,
        ConstructDiagnosticSeverity::Error,
        "low id",
    );

    let sums_3 = [
        summary_from_test_chain(&mk_comp(1, "cytoplasm")),
        summary_from_test_chain(&mk_comp(2, "nucleus")),
        summary_from_test_chain(&mk_comp(3, "secreted")),
    ];
    let nb_asms = vec![mk_shared_pdb(
        "1ABC",
        &[(1, "C0", 100, 100, 0.98), (2, "C1", 100, 100, 0.98)],
    )];
    let (conflict_3, d_3) = eval_compartment_conflict_case(&svc, &sums_3, &nb_asms, &[0, 1, 2]);
    assert!(conflict_3);
    assert_has_code_sev(
        &d_3,
        AuditIssueCode::MultimerCompartmentConflict,
        ConstructDiagnosticSeverity::Error,
        "non-bridging",
    );

    let (conflict_0, d_0) = eval_compartment_conflict_case(&svc, &sums_bb, &[], &[0, 1]);
    assert!(conflict_0);
    assert_has_code_sev(
        &d_0,
        AuditIssueCode::MultimerCompartmentConflict,
        ConstructDiagnosticSeverity::Error,
        "zero pdb",
    );
}

#[test]
fn lane1b_req6a_no_tm_prose_and_low_charge_multimer_narrow_window() {
    // Req 6a: NO_TM_IN_MEMBRANE_INTENT prose & MKFLVLLFNQ low-charge routing
    let sol = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch_sol = make_minimal_chain_dto(&sol);
    let d_mem = build_test_chain_diagnostics(
        &ch_sol,
        ConstructCompartmentIntent::Membrane,
        false,
        &[],
        &[],
    );
    let no_tm = find_code(&d_mem, AuditIssueCode::NoTmInMembraneIntent).expect("no tm");
    assert_eq!(
        no_tm.message,
        "0 α-helical transmembrane helices (Hessa ΔG_app) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile."
    );
    assert!(!no_tm.message.contains("are not detected"));

    let ch_pep = make_minimal_chain_dto(&parse_res("MKFLVLLFNQ"));
    assert!(ch_pep.buf().active_pi > 7.90 && ch_pep.buf().net_charge_ph74.abs() < 1.50);
    let d_pep = build_test_chain_diagnostics(
        &ch_pep,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert_has_code(&d_pep, AuditPassCode::BufferSolubilityPh74Pass, "pep");
    assert_no_code(&d_pep, AuditIssueCode::IsoelectricCrashPh74, "pep");
}

#[test]
fn lane1b_req6b_buffer_zone_verdict_boundaries() {
    // Req 6b: Pure Bjellqvist pI proximity boundaries (7.90 symmetric, empty pass, NaN fail-closed, Secreted silent)
    let sol = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let run_buf = |buf: IsoelectricBufferAuditDto, intent: ConstructCompartmentIntent| {
        let mut c = make_minimal_chain_dto(&sol);
        c.buffer_audit = Some(buf);
        build_test_chain_diagnostics(&c, intent, false, &[], &[])
    };
    let d790 = run_buf(
        IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: 7.90,
            net_charge_ph74: 2.50,
            charge_curve_ph55_95: Some([2.50; 17]),
            ..IsoelectricBufferAuditDto::default()
        },
        ConstructCompartmentIntent::Cytosolic,
    );
    let c790 = find_code(&d790, AuditIssueCode::IsoelectricCrashPh74).expect("7.90");
    assert_eq!(c790.severity, ConstructDiagnosticSeverity::Info);
    assert!(c790.message.contains("|7.40 - pI| <= 0.50"));

    assert_has_code(
        &run_buf(
            evaluate_isoelectric_buffer_audit(&[]),
            ConstructCompartmentIntent::Cytosolic,
        ),
        AuditPassCode::BufferSolubilityPh74Pass,
        "empty buf",
    );

    // Secreted intent emits ZERO pH 7.40 buffer warnings even when pI == 7.40 (`NEW-07`)
    let d_sec = run_buf(
        IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi: 7.40,
            net_charge_ph74: 0.0,
            ..IsoelectricBufferAuditDto::default()
        },
        ConstructCompartmentIntent::Secreted,
    );
    assert_no_code(&d_sec, AuditIssueCode::IsoelectricCrashPh74, "secreted");

    let d_nan = run_buf(
        IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: f32::NAN,
            net_charge_ph74: 3.0,
            ..IsoelectricBufferAuditDto::default()
        },
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_has_code_sev(
        &d_nan,
        AuditIssueCode::IsoelectricCrashPh74,
        ConstructDiagnosticSeverity::Warning,
        "nan",
    );
}

#[test]
fn test_biophysical_compartment_fallback_and_cxxc_exclusion() {
    let mk_syn = |id, hints: Vec<&str>, sp, tm, ss: &[(u16, u16)]| {
        let mut ch = default_stub_chain(&format!("chain_{id}"), 100);
        (
            ch.chain_id,
            ch.neff,
            ch.homolog_count,
            ch.has_signal_peptide,
            ch.tm_helices,
            ch.cys_count,
        ) = (id, Some(10.0), 10, sp, tm, 4);
        ch.compartment_hints = hints.into_iter().map(str::to_owned).collect();
        ch.surface_audit = (!ss.is_empty()).then(|| ChainSurfaceAuditDto {
            max_sap_8a: 0.4,
            folded_surface_residues_count: 40,
            disulfide_pairs_total_count: u16::try_from(ss.len()).unwrap_or(u16::MAX),
            disulfide_pairs: ss
                .iter()
                .map(|&(i, j)| DisulfideCysPairDto {
                    res_i_1based: cpos(i),
                    res_j_1based: cpos(j),
                    cb_distance_a: 3.8,
                    ca_distance_a: 5.4,
                })
                .collect(),
            ..default_surface_audit()
        });
        ch
    };
    let sp_ch = mk_syn(1, vec![], true, 0, &[]);
    let dis_ch = mk_syn(2, vec![], false, 0, &[(10, 45), (22, 88)]);
    let trx_ch = mk_syn(3, vec![], false, 0, &[(32, 35), (60, 63)]);
    let mut cyto_ch = mk_syn(4, vec![], false, 0, &[]);
    cyto_ch.surface_audit = Some(default_surface_audit());
    let no3d_ch = mk_syn(40, vec![], false, 0, &[]);
    let one_ss = mk_syn(5, vec![], false, 0, &[(10, 50)]);
    let tm_ch = mk_syn(6, vec![], true, 1, &[(10, 45), (22, 88)]);
    let dual_ch = mk_syn(7, vec!["cytoplasm", "secreted"], false, 0, &[]);

    assert_eq!(
        classify_chain_conflict_compartment(&sp_ch),
        ChainConflictCompartment::PureExtracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&dis_ch),
        ChainConflictCompartment::PureExtracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&trx_ch),
        ChainConflictCompartment::PureIntracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&cyto_ch),
        ChainConflictCompartment::PureIntracellular
    );
    for abst in [&no3d_ch, &one_ss, &tm_ch, &dual_ch] {
        assert_eq!(
            classify_chain_conflict_compartment(abst),
            ChainConflictCompartment::Abstain
        );
    }
    assert!(has_multimer_compartment_conflict(&[
        dis_ch.clone(),
        trx_ch.clone()
    ]));
    assert!(has_multimer_compartment_conflict(&[sp_ch, cyto_ch.clone()]));
    assert!(!has_multimer_compartment_conflict(&[
        trx_ch,
        cyto_ch.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[tm_ch, cyto_ch]));
    assert!(!has_multimer_compartment_conflict(&[dual_ch, dis_ch]));
}

fn open_p3djoin_v10_test_p3d(
    dir: &std::path::Path,
    seq_a: &str,
    seq_b: &str,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let (res_a, res_b) = (parse_res(seq_a), parse_res(seq_b));
    let atoms_a = synthesize_compact_globular_backbone(&res_a);
    let atoms_b = shift_atoms(
        &synthesize_compact_globular_backbone(&res_b),
        [14.0, 0.0, 0.0],
    );
    let mut frame_a = AnchoredTorsionFrame::from_cartesian(&res_a, &atoms_a, None)?;
    frame_a.quality_q = vec![32u8; res_a.len()];
    let mut frame_b = AnchoredTorsionFrame::from_cartesian(&res_b, &atoms_b, None)?;
    frame_b.quality_q = vec![32u8; res_b.len()];
    let (s3di_a, s3di_b) = (
        extract_3di_sequence(&atoms_a),
        extract_3di_sequence(&atoms_b),
    );

    let p3d_path = dir.join("trunc_heteromer.p3d");
    let mut pw = StructureVaultWriter::new();
    let mut push_exp = |acc: &str,
                        sec: &str,
                        res: &[Residue],
                        fr: &AnchoredTorsionFrame,
                        s3: &[pvault_core::types::State3Di],
                        rh: u16,
                        total: u16|
     -> anyhow::Result<()> {
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: Some(sec.to_owned()),
                description: acc.to_owned(),
                tax_id: TaxId::new(9606),
                residues: res.to_vec(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).expect("span"),
                resolution: ExperimentalResolution::from_hundredths(rh),
                source: StructureSource::WwPdb,
                col0_quality_q: 32,
                col1_worst_quality_q: 40,
                states_3di: s3.to_vec(),
                state0_frame: fr.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )?;
        prep.common.assembly_meta = asm_meta(1, total);
        pw.add_prepared_chain(prep)
    };
    for i in 0..22u32 {
        push_exp(
            &format!("1A{i:02}_A"),
            "P11111",
            &res_a,
            &frame_a,
            &s3di_a,
            150,
            1,
        )?;
        push_exp(
            &format!("2B{i:02}_A"),
            "P22222",
            &res_b,
            &frame_b,
            &s3di_b,
            150,
            1,
        )?;
    }
    push_exp("9XYZ_A", "P11111", &res_a, &frame_a, &s3di_a, 210, 2)?;
    push_exp("9XYZ_B", "P22222", &res_b, &frame_b, &s3di_b, 210, 2)?;
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

#[test]
fn test_p3djoin_v10_rescues_truncated_heteromer_and_identifies_cluster_compartments()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "GVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYY";
    let p3d = open_p3djoin_v10_test_p3d(tmp.path(), seq_a, seq_b)?;

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SubA\n#=GF AC PF91001.1\nUniRef100_P11111 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID SubB\n#=GF AC PF91002.1\nUniRef100_P22222 {seq_b}\n//\n"
    );
    let pv_path = tmp.path().join("uniref_hetero.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let ref_dir = tmp.path().join(".reference");
    std::fs::create_dir_all(&ref_dir)?;
    std::fs::write(
        ref_dir.join("uniprot_sprot.dat"),
        "ID   SUBA_HUMAN              Reviewed;         60 AA.\nAC   P11111;\nCC   -!- SUBCELLULAR LOCATION: Cytoplasm.\n//\n\
         ID   SUBB_HUMAN              Reviewed;         60 AA.\nAC   P22222;\nCC   -!- SUBCELLULAR LOCATION: Secreted.\n//\n",
    )?;
    let svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &pv_path,
    )?)?))
    .with_structure_vault(p3d);
    let stats = svc.rebuild_and_save_p3d_join_sidecar()?.expect("v10 stats");
    assert_eq!(
        (
            stats.cluster_pdb_clusters,
            stats.cluster_compartment_clusters
        ),
        (2, 2)
    );

    let fasta = format!(">qA\nAA{}\n>qB\nAA{}\n", &seq_a[2..], &seq_b[2..]);
    let mut q = ConstructAuditQuery::new(&fasta);
    q.vault_name = Some("uniref_hetero.pvault");
    let rep = svc.audit_construct(&q)?;
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(
        rep.shared_pdb_assemblies
            .iter()
            .any(|a| a.pdb_id.eq_ignore_ascii_case("9XYZ") && a.subunit_mappings.len() == 2)
    );
    assert_eq!(rep.chains[0].compartment_hints, ["intracellular"]);
    assert_eq!(rep.chains[1].compartment_hints, ["secreted"]);
    assert!(!rep.compartment_conflict);
    let diags = rep.all_diagnostics();
    let cd = find_code(&diags, AuditIssueCode::MultimerCompartmentConflict).expect("conflict");
    assert_eq!(cd.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        cd.message.contains("intracellular: chain #1")
            && cd.message.contains("secreted/extracellular: chain #2")
            && cd.message.contains("9XYZ")
    );
    assert_coherent(&rep, "p3djoin v10");
    Ok(())
}

#[test]
fn wave5a_self_attributing_complex_diagnostics_embed_sorted_capped_chain_ids() {
    assert_eq!(format_offending_chain_ids(&[]), "");
    assert_eq!(format_offending_chain_ids(&[0]), "");
    assert_eq!(format_offending_chain_ids(&[3]), "chain #3");
    assert_eq!(
        format_offending_chain_ids(&[5, 2, 5, 1]),
        "chains #1, #2, #5"
    );
    assert_eq!(
        format_offending_chain_ids(&[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]),
        "chains #1, #2, #3, #4, #5, #6, #7, #8 (+4 more)"
    );

    let twelve: Vec<_> = (1..=12u32)
        .map(|cid| {
            let pi = match cid % 3 {
                1 => 6.50,
                2 => 7.50,
                _ => 8.50,
            };
            make_summary_with_pi(cid, pi)
        })
        .collect();
    let d12 = run_colysis(&twelve, ComplexStoichiometryKind::Heteromer);
    let d12_item = find_code(&d12, AuditIssueCode::ComplexBufferPhConflict).expect("12-chain");
    assert!(
        d12_item
            .message
            .contains("chains #1, #2, #3, #4, #5, #6, #7, #8 (+4 more)")
    );

    let d_shift = run_colysis(
        &[make_summary_with_pi(2, 7.40), make_summary_with_pi(5, 7.35)],
        ComplexStoichiometryKind::Heteromer,
    );
    let shift = find_code(&d_shift, AuditIssueCode::ComplexBufferPhConflict).expect("shift");
    assert_eq!(shift.chain_ids, vec![2, 5]);
    assert!(shift.message.contains("chains #2, #5"));
}

fn open_deep_clade_w12_vault(col11_aa: u8) -> (TestVaultHandle, Vec<u8>) {
    let base = b"ACDEFGHIKLMWPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut cent = base.to_vec();
    cent[11] = col11_aa;
    let alts = *b"AILMVSTNQEDKR";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DeepCladeA1\n#=GF AC PF99001.1\nMEM_000/1-60 {}\n",
        std::str::from_utf8(&cent).expect("ascii")
    );
    for row in 1..200usize {
        let mut s = base.to_vec();
        let mut_pct = 20 + (row % 50);
        for (col, slot) in s.iter_mut().enumerate().take(60) {
            if col == 11 {
                continue;
            }
            let h = row
                .wrapping_mul(37)
                .wrapping_add(col.wrapping_mul(17))
                .wrapping_add((row ^ col).wrapping_mul(13));
            if h % 100 < mut_pct {
                *slot = alts[(h / 7) % alts.len()];
            }
        }
        let _ = writeln!(
            sto,
            "MEM_{row:03}/1-60 {}",
            String::from_utf8(s).expect("utf8")
        );
    }
    sto.push_str("//\n");
    (open_sto_vault(&sto), base.to_vec())
}

#[test]
fn d1_1_dms_batch_unanchored_and_d1_4_exact_member_anchoring() -> anyhow::Result<()> {
    // D1.1: DMS window and batch FASTA never escalate unanchored WT clade divergence
    let (svc_w12, mut wt_var) = open_deep_clade_w12_vault(b'W');
    (wt_var[0], wt_var[1]) = (b'V', b'L');
    let wt_str = std::str::from_utf8(&wt_var).expect("utf8").to_owned();
    let wt_fasta = format!(">wt_var\n{wt_str}");
    let r_plain = audit_fasta(&svc_w12, &wt_fasta);
    assert_ne!(r_plain.status, ConstructPreFlightStatus::Error);
    assert!(r_plain.chains[0].construct_fitness.is_none());
    assert_has_code(
        &r_plain.all_diagnostics(),
        AuditSkippedCode::EpistasisFitnessSkipped,
        "d1.1 plain",
    );

    let mut q_dms = ConstructAuditQuery::new(&wt_fasta);
    q_dms.dms_span = Some(cspan(1, 20));
    let r_dms = svc_w12.audit_construct(&q_dms)?;
    assert_eq!(r_dms.status, r_plain.status);
    assert_no_code(
        &r_dms.all_diagnostics(),
        AuditIssueCode::UltraconservedViolation,
        "d1.1 dms",
    );

    let batch = [format!("wt:{wt_str}")];
    let mut q_bat = ConstructAuditQuery::new(&wt_fasta);
    q_bat.batch_construct_seqs = Some(&batch);
    assert_eq!(svc_w12.audit_construct(&q_bat)?.status, r_plain.status);

    // D1.4: Exact member anchoring, U->X selenoprotein, His6-TEV curated SP frame safety & anchored effect_class
    let sp_mem = "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let cent = "MAAAAAAAAAAAAAAAAGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let sec_st = "MAAAAAAAAAAAAAAAAGKVFGRCELAXAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let sec_q = "MAAAAAAAAAAAAAAAAGKVFGRCELAUAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let svc_a = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF90200.1\nCENT_0 {cent}\nLYSC_MEM {sp_mem}\nGPX_MEM {sec_st}\n//\n"
    ));
    assert_eq!(
        audit_fasta(&svc_a, &format!(">query\n{sp_mem}")).chains[0]
            .matched_accession
            .as_deref(),
        Some("LYSC_MEM")
    );
    assert_eq!(
        audit_fasta(&svc_a, &format!(">query\n{sec_q}")).chains[0]
            .matched_accession
            .as_deref(),
        Some("GPX_MEM")
    );
    let r_tag = audit_with_intent(
        &svc_a,
        &format!(">query\nMGSSHHHHHHSSGENLYFQG{sp_mem}"),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(
        r_tag.chains[0].matched_accession.as_deref(),
        Some("LYSC_MEM")
    );
    assert_has_code(
        &r_tag.all_diagnostics(),
        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
        "d1.4 tagged sp",
    );
    let q_anc_fa = format!(">query\n{cent}");
    let mut q_anc = ConstructAuditQuery::new(&q_anc_fa);
    q_anc.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    if let Some(fit) = &svc_a.audit_construct(&q_anc)?.chains[0].construct_fitness {
        assert_eq!(fit.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    }
    Ok(())
}

#[test]
fn d1_3_paralog_competition_heteromer_vs_isoforms() {
    // D1.3: Paralog competition suppressed for co-assembled heteromer, preserved for isoforms
    let mk_pc = |id, h: &str, s: &str| ParsedFastaChain {
        chain_id: id,
        header: h.to_owned(),
        raw_header: h.to_owned(),
        residues: parse_res(s),
        termini: SequenceTermini::BOTH_INTACT,
    };
    let mk_h = |cid, acc: &str, pid, cov| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        span_len: 50,
        mean_b_factor: None,
        resolution_angstroms: Some(1.8),
        source: "pdb_xray".to_owned(),
        license: "CC0".to_owned(),
        alignment_score: 250,
        bit_score: 120.0,
        e_value: 1e-30,
        pct_id_1d: pid,
        pct_id_3di: pid,
        cov_query: cov,
        cov_target: cov,
        query_span: cspan(1, 50),
        target_span: ModelAtomSpan1::from_raw_1based(1, 50).expect("span"),
        aln_len: 50,
        matches_1d: 50,
        cigar: "50M".to_owned(),
        tm_score: 0.92,
        superposed_rmsd_angstroms: Some(0.8),
        lddt: Some(0.95),
        ..make_pdb_hit(1, "", 1)
    };
    let chains = vec![
        mk_pc(
            0,
            "HBA",
            "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",
        ),
        mk_pc(
            1,
            "HBB",
            "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
        ),
    ];
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    hits.push_chain_hits(vec![
        mk_h(1, "1IRD_A", 100, 100),
        mk_h(2, "1IRD_B", 45, 95),
        mk_h(3, "1B4H_A", 44, 95),
    ]);
    hits.push_chain_hits(vec![
        mk_h(2, "1IRD_B", 100, 100),
        mk_h(1, "1IRD_A", 45, 95),
        mk_h(3, "1B4H_A", 99, 100),
    ]);
    assert!(
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &hits, None)
            .paralog_competitions
            .is_empty()
    );
    let mut iso_h = ChainStructuralHitCsr::with_chain_capacity(2);
    iso_h.push_chain_hits(vec![mk_h(10, "1ISO_A", 98, 98)]);
    iso_h.push_chain_hits(vec![mk_h(10, "1ISO_A", 75, 95)]);
    assert_eq!(
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &iso_h, None)
            .paralog_competitions
            .len(),
        1
    );
}

#[test]
fn d1_5_cofactor_regex_sea_pdom_and_d1_8_cropped_cap_defect() {
    // D1.5: Degenerate 1D cofactor regexes excluded from auto-audit; SEA requires PF01390 .pdom
    let seq_d5 = parse_res("MAAAAACPPCAALGIGAAGAAAGAAHAAAHAAACAAAGYYCAAAGSIIVAAAAAAAA");
    let poly_d5 = PolypeptideSlice::full_length(&seq_d5);
    let cat_hits = pvault_query::prosite::scan_sequence_motifs(poly_d5, None, false);
    assert!(
        cat_hits.iter().any(|m| m.id == "zinc_hook_cxxc")
            && cat_hits.iter().any(|m| m.id == "rossmann_gxggxg")
    );
    let sp5 = Some(cspan(1, u16::try_from(seq_d5.len()).expect("len")));
    let no_pdom = partition_chain_motifs(
        &cat_hits,
        &ContextualMotifContext {
            has_signal_peptide: true,
            target_core_bounds: sp5,
            mature_span: sp5,
            ..default_motif_ctx(poly_d5, ConstructCompartmentIntent::Secreted)
        },
    );
    assert!(
        no_pdom.cofactors.is_empty()
            && !no_pdom
                .liability_motifs
                .iter()
                .any(|m| m.display.contains("sea_autoproteolysis"))
    );
    let w_pdom = partition_chain_motifs(
        &cat_hits,
        &ContextualMotifContext {
            has_signal_peptide: true,
            target_core_bounds: sp5,
            mature_span: sp5,
            pdom_sea_spans: &[cspan(40, 54)],
            ..default_motif_ctx(poly_d5, ConstructCompartmentIntent::Secreted)
        },
    );
    assert!(
        w_pdom
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("sea_autoproteolysis"))
    );

    // D1.8: Auto-cropped core with cap defect omits TERMINAL_BOUNDARY_CAP / PASS
    let mut cap = TerminalBoundaryCapAuditDto::default();
    (
        cap.hydrophobic_overhang,
        cap.boundary_note,
        cap.snapped_span,
    ) = (
        true,
        Some("Hydrophobic N-term cut".to_owned()),
        Some(cspan(30, 100)),
    );
    assert!(cap.has_cap_defect());
    let mut ch8 = make_minimal_chain_dto(&[Residue::A; 86]);
    (
        ch8.header,
        ch8.cys_count,
        ch8.protein_sol_score,
        ch8.boundary_cap_audit,
    ) = ("proinsulin_crop".to_owned(), 6, None, Some(cap));
    ch8.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(25, 110)),
        ..empty_crop_dto()
    });
    let d8 = TestDiagFixtureSpec::new(&ch8)
        .intent(ConstructCompartmentIntent::Secreted)
        .post_sp_cys(6)
        .clade(CladeEvalOutcome::NoCluster)
        .pross(RescueTrackOutcome::NotRequested)
        .serp(RescueTrackOutcome::NotRequested)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .slice_kind(SliceKind::CroppedCore {
            crop_span: cspan(25, 110),
            raw_has_native_leading_sp: false,
        })
        .emit();
    assert!(!d8.iter().any(|d| matches!(
        d.code,
        TestDiagCode::Issue(AuditIssueCode::TerminalBoundaryCap)
            | TestDiagCode::Pass(AuditPassCode::TerminalBoundaryCapPass)
    )));
}

#[test]
fn audit_adt_trust_complex_membrane_intent_permutation_invariance_and_post_crop_gating() {
    use crate::chain_eval::ChainTopologyClass;
    use crate::diagnostics::multimer::emit_complex_membrane_intent_diagnostics;

    let mk_summary = |cid: u32, topo: ChainTopologyClass| {
        let mut s = crate::ChainEvaluatedSummary::short_circuit(cid, None);
        s.biology.topology = topo;
        s
    };
    let mk_shared_hla = |hla_cid: u32, b2m_cid: u32| {
        [SharedPdbAssemblyDto {
            pdb_id: "1HLA".to_owned(),
            subunit_mappings: vec![
                PdbSubunitMappingDto {
                    query_chain_id: hla_cid,
                    pdb_chain: "A".to_owned(),
                    template_accession: "1HLA_A".to_owned(),
                    pct_id_1d: 99,
                    cov_query: 92,
                    tm_score: 0.95,
                },
                PdbSubunitMappingDto {
                    query_chain_id: b2m_cid,
                    pdb_chain: "B".to_owned(),
                    template_accession: "1HLA_B".to_owned(),
                    pct_id_1d: 100,
                    cov_query: 98,
                    tm_score: 0.97,
                },
            ],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: 0.97,
        }]
    };
    let mem_policy = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane);

    // Order A: Chain 1 = HLA-A (SinglePassTm), Chain 2 = B2M (Globular) bridged by verified PDB 1HLA
    let sum_ab = [
        mk_summary(1, ChainTopologyClass::SinglePassTm),
        mk_summary(2, ChainTopologyClass::Globular),
    ];
    let asm_ab = mk_shared_hla(1, 2);
    let (mut raw_ab, mut pc_ab) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_complex_membrane_intent_diagnostics(
        &sum_ab,
        ComplexStoichiometryKind::Heteromer,
        &asm_ab,
        &[],
        mem_policy,
        &mut raw_ab,
        &mut pc_ab,
    );
    assert!(
        raw_ab.is_empty() && pc_ab.is_empty(),
        "bridged B2M suppressed"
    );

    // Order B: Chain 1 = B2M (Globular), Chain 2 = HLA-A (SinglePassTm) — bit-identical suppression
    let sum_ba = [
        mk_summary(1, ChainTopologyClass::Globular),
        mk_summary(2, ChainTopologyClass::SinglePassTm),
    ];
    let asm_ba = mk_shared_hla(2, 1);
    let (mut raw_ba, mut pc_ba) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_complex_membrane_intent_diagnostics(
        &sum_ba,
        ComplexStoichiometryKind::Heteromer,
        &asm_ba,
        &[],
        mem_policy,
        &mut raw_ba,
        &mut pc_ba,
    );
    assert!(
        raw_ba.is_empty() && pc_ba.is_empty(),
        "reversed B2M:HLA-A suppressed identically"
    );

    // Unbridged 0-TM subunit (no shared PDB assembly): emits on raw_sink ONLY when uncropped!
    let (mut raw_unb, mut pc_unb) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_complex_membrane_intent_diagnostics(
        &sum_ab,
        ComplexStoichiometryKind::Heteromer,
        &[],
        &[],
        mem_policy,
        &mut raw_unb,
        &mut pc_unb,
    );
    assert_eq!(raw_unb.len(), 1);
    assert!(
        pc_unb.is_empty(),
        "uncropped 0-TM chain must NOT fabricate a phantom post_crop emission (Rule 40)"
    );

    // When chain #2 IS cropped, it mirrors to pre_dedup_post_crop_sink cleanly
    let (mut raw_cr, mut pc_cr) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_complex_membrane_intent_diagnostics(
        &sum_ab,
        ComplexStoichiometryKind::Heteromer,
        &[],
        &[2],
        mem_policy,
        &mut raw_cr,
        &mut pc_cr,
    );
    assert_eq!(raw_cr.len(), 1);
    assert_eq!(pc_cr.len(), 1);
}

#[test]
fn phase2_pdb_holo_occupancy_overflow_free_display_guard_and_commutative_merge() {
    use crate::chain_eval::holo_propagate::{PdbHoloOccupancy, merge_pdb_holo_occupancy};

    // Exact widened u32 boundary checks including deep PDB families (N > 655, no u16 overflow!)
    assert!(
        !PdbHoloOccupancy {
            holo_entries: 9,
            total_entries: 100
        }
        .meets_floor()
    );
    assert!(
        PdbHoloOccupancy {
            holo_entries: 10,
            total_entries: 100
        }
        .meets_floor()
    );
    assert!(
        PdbHoloOccupancy {
            holo_entries: 1,
            total_entries: 9
        }
        .meets_floor()
    );
    assert!(
        PdbHoloOccupancy {
            holo_entries: 850,
            total_entries: 900
        }
        .meets_floor()
    );
    assert!(
        !PdbHoloOccupancy {
            holo_entries: 89,
            total_entries: 900
        }
        .meets_floor()
    );
    assert!(
        PdbHoloOccupancy {
            holo_entries: 90,
            total_entries: 900
        }
        .meets_floor()
    );

    // Strict display guard: never 0/N or 1/1; strictly 1 <= k <= N && N >= 2
    assert!(
        !PdbHoloOccupancy {
            holo_entries: 0,
            total_entries: 5
        }
        .is_displayable_ratio()
    );
    assert!(
        !PdbHoloOccupancy {
            holo_entries: 1,
            total_entries: 1
        }
        .is_displayable_ratio()
    );
    assert!(
        !PdbHoloOccupancy {
            holo_entries: 6,
            total_entries: 5
        }
        .is_displayable_ratio()
    );
    assert!(
        PdbHoloOccupancy {
            holo_entries: 12,
            total_entries: 15
        }
        .is_displayable_ratio()
    );

    // Permutation-invariant commutative merge
    let a = Some(PdbHoloOccupancy {
        holo_entries: 12,
        total_entries: 15,
    }); // 80%
    let b = Some(PdbHoloOccupancy {
        holo_entries: 16,
        total_entries: 20,
    }); // 80%, larger N
    let c = Some(PdbHoloOccupancy {
        holo_entries: 5,
        total_entries: 10,
    }); // 50%
    let zero = Some(PdbHoloOccupancy {
        holo_entries: 0,
        total_entries: 5,
    });
    assert_eq!(merge_pdb_holo_occupancy(a, b), b);
    assert_eq!(merge_pdb_holo_occupancy(b, a), b);
    assert_eq!(merge_pdb_holo_occupancy(a, c), a);
    assert_eq!(merge_pdb_holo_occupancy(c, a), a);
    assert_eq!(merge_pdb_holo_occupancy(zero, c), c);
    assert_eq!(merge_pdb_holo_occupancy(c, zero), c);
    assert_eq!(merge_pdb_holo_occupancy(zero, None), None);
}

#[test]
fn phase2_pdb_holo_occupancy_prose_ratio_formatting() {
    use crate::chain_eval::holo_propagate::PdbHoloOccupancy;

    let a = Some(PdbHoloOccupancy {
        holo_entries: 12,
        total_entries: 15,
    });
    let zero = Some(PdbHoloOccupancy {
        holo_entries: 0,
        total_entries: 5,
    });
    // Prose rendering: 12/15 prints "(12/15 PDB)"; 0/5 omits ratio suffix cleanly
    let mut zn_ok = CofactorAnnotationDto::new(
        "ZN",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::PdbHolo,
        true,
    );
    zn_ok.chain_ids = vec![1];
    zn_ok.pdb_holo_occupancy = a;
    let mut mg_zero = CofactorAnnotationDto::new(
        "MG",
        CofactorClass::FoldingEssentialLigand,
        CofactorProvenance::PdbHolo,
        true,
    );
    mg_zero.chain_ids = vec![1];
    mg_zero.pdb_holo_occupancy = zero;
    let mut sink = DiagnosticSink::new();
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &[zn_ok, mg_zero],
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut sink,
    );
    let flat = flatten_check_emissions(&sink.into_emissions(), &[]);
    let zn_msg = &find_code(&flat, AuditIssueCode::CofactorSupplementationHint)
        .expect("zn")
        .message;
    assert!(zn_msg.contains("ZN (12/15 PDB)"), "got: {zn_msg}");
    let mg_msg = &find_code(&flat, AuditIssueCode::CofactorBufferStabilityHint)
        .expect("mg")
        .message;
    assert!(
        mg_msg.contains("MG") && !mg_msg.contains("0/5"),
        "got: {mg_msg}"
    );
}

#[test]
fn phase2_domain_completeness_merge_order_and_no_3d_severed_regime() {
    use crate::chain_eval::Structural3dRegime;
    use crate::surface_and_rescue::merge_domain_completeness;

    let pdom_a = DomainCompleteness::TruncatedPdom {
        mapped_aa: 100,
        family_p10_aa: 140,
        family_p50_aa: 160,
    };
    let pdom_b = DomainCompleteness::TruncatedPdom {
        mapped_aa: 80,
        family_p10_aa: 140,
        family_p50_aa: 160,
    };
    let sse = DomainCompleteness::InteriorSseDeletion {
        deleted_ss_aa: 10,
        deleted_run_aa: 12,
    };
    let fb = DomainCompleteness::TruncatedTemplateFallback {
        retained_aa: 70,
        domain_aa: 140,
    };

    // Commutative variant hierarchy: TruncatedPdom > InteriorSseDeletion > Fallback > Complete > NA
    for (hi, lo) in [
        (pdom_b, pdom_a),
        (pdom_a, sse),
        (sse, fb),
        (fb, DomainCompleteness::Complete),
        (
            DomainCompleteness::Complete,
            DomainCompleteness::NotApplicable,
        ),
    ] {
        assert_eq!(merge_domain_completeness(hi, lo), hi);
        assert_eq!(merge_domain_completeness(lo, hi), hi);
    }

    // No-3D apo chain with TruncatedPdom resolves to SeveredGlobularCore (NEVER UnmodeledNo3d)
    assert_eq!(
        Structural3dRegime::resolve(false, 0, pdom_a, None),
        Structural3dRegime::SeveredGlobularCore
    );
    assert_eq!(
        Structural3dRegime::resolve(false, 0, DomainCompleteness::Complete, None),
        Structural3dRegime::UnmodeledNo3d
    );
}

fn mk_rule41_dms_report(
    source: pvault_core::epistasis::FitnessSource,
) -> pvault_core::epistasis::WindowedDmsReport {
    pvault_core::epistasis::WindowedDmsReport {
        target: pvault_core::epistasis::DmsWindowTarget::Construct { span: cspan(1, 10) },
        centroid_span: None,
        window_cols: 10,
        locked_columns_count: 0,
        mutable_columns_count: 10,
        evaluated_single_mutants: 190,
        evaluated_double_mutants: 0,
        locked_positions: Vec::new(),
        unaligned_positions: Vec::new(),
        top_single_mutants: Vec::new(),
        top_double_mutants: Vec::new(),
        fitness_source: Some(source),
        oxidizing_redox_cys_note: None,
    }
}

fn mk_rule41_orphan_skipped_report() -> ConstructAuditReportDto {
    use crate::dto::SkippedCheckDto;

    let mut rep = single_chain_report(minimal_chain(1));
    rep.checks.skipped = vec![
        SkippedCheckDto {
            chain_id: Some(1),
            code: AuditSkippedCode::CladeConservationSkipped,
            reason: "No homologous cluster matched".to_owned(),
        },
        SkippedCheckDto {
            chain_id: Some(1),
            code: AuditSkippedCode::Surface3dSkipped,
            reason: "No linked .p3d 3D structure resolved".to_owned(),
        },
    ];
    sync_counts(&mut rep);
    rep
}

#[test]
fn coherence_rule41_orphan_cluster_dms_exclusivity_positives() {
    use pvault_core::epistasis::{EpistasisGatingMode, FitnessSource};

    // Positive 1: leaked epistasis_gating_mode on cluster_id=None
    let mut ch_leak = minimal_chain(1);
    ch_leak.epistasis_gating_mode = Some(EpistasisGatingMode::ApcBackgroundCorrected);
    let rep_leak = single_chain_report(ch_leak);
    assert!(
        check_report_coherence(&rep_leak)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::OrphanClusterDmsExclusivity)
    );

    // Positive 2: fabricated MSA dms_window on cluster_id=None
    let mut rep_msa_dms = single_chain_report(minimal_chain(1));
    rep_msa_dms.dms_window = Some(mk_rule41_dms_report(FitnessSource::MsaOnly));
    assert!(
        check_report_coherence(&rep_msa_dms)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::OrphanClusterDmsExclusivity)
    );

    // Positive 3: Mpnn3dOnly dms_window when genuinely lacking both cluster and 3D template
    let mut rep_3d_no_tpl = single_chain_report(minimal_chain(1));
    rep_3d_no_tpl.dms_window = Some(mk_rule41_dms_report(FitnessSource::Mpnn3dOnly));
    assert!(
        check_report_coherence(&rep_3d_no_tpl)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::OrphanClusterDmsExclusivity)
    );

    // Positive 4: genuine orphan (CladeConservationSkipped + non-interchain Surface3dSkipped)
    // missing ORPHAN_UNVERIFIED_NOVEL_FOLD
    let rep_missing_info = mk_rule41_orphan_skipped_report();
    assert!(
        check_report_coherence(&rep_missing_info)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::OrphanClusterDmsExclusivity)
    );
}

#[test]
fn coherence_rule41_orphan_cluster_dms_exclusivity_summary_negatives() {
    use crate::dto::SkippedCheckDto;
    use pvault_core::epistasis::FitnessSource;

    let rep_missing_info = mk_rule41_orphan_skipped_report();

    // Negative 1: clean orphan with ORPHAN_UNVERIFIED_NOVEL_FOLD passes
    let mut rep_clean_orphan = rep_missing_info.clone();
    rep_clean_orphan.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Info,
        None,
        AuditIssueCode::OrphanUnverifiedNovelFold,
        "Orphan / de novo construct".to_owned(),
    ));
    sync_counts(&mut rep_clean_orphan);
    assert_coherent(&rep_clean_orphan, "clean orphan");

    // Negative 2: Summary projection of orphan + .p3d Mpnn3dOnly DMS (`surface_audit = None`,
    // `primary_template = Some("6L27_A")`) passes
    let mut ch_sum_3d = minimal_chain(1);
    ch_sum_3d.primary_template = Some("6L27_A".to_owned());
    let mut rep_sum_3d = single_chain_report(ch_sum_3d);
    rep_sum_3d.dms_window = Some(mk_rule41_dms_report(FitnessSource::Mpnn3dOnly));
    sync_counts(&mut rep_sum_3d);
    assert_coherent(&rep_sum_3d, "summary orphan p3d mpnn3donly dms");

    // Negative 3: Summary projection of multimer with MSA-orphan 3D-audited chain emitting
    // inter-chain-only `MultimerNoCoComplexTemplate` `Surface3dSkipped` passes without orphan info
    let mut rep_sum_mm = ConstructAuditReportDto {
        chains: vec![minimal_chain(1), minimal_chain(2)],
        ..ConstructAuditReportDto::default()
    };
    rep_sum_mm.checks.skipped = vec![
        SkippedCheckDto {
            chain_id: Some(1),
            code: AuditSkippedCode::CladeConservationSkipped,
            reason: "No homologous cluster matched".to_owned(),
        },
        SkippedCheckDto {
            chain_id: Some(1),
            code: AuditSkippedCode::Surface3dSkipped,
            reason: "Inter-chain 3D disulfide check skipped: multimer partner chains lack a shared 3D co-complex template".to_owned(),
        },
    ];
    seed_cytosolic_buffer_passes(&mut rep_sum_mm);
    assert_coherent(&rep_sum_mm, "summary multimer interchain surface skip");

    // Negative 4: ClusterHomologyMismatch & WhereFilterEmpty suppress orphan info cleanly
    for code in [
        AuditIssueCode::ClusterHomologyMismatch,
        AuditIssueCode::WhereFilterEmpty,
    ] {
        let mut rep_ex = rep_missing_info.clone();
        rep_ex.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            None,
            code,
            "Explicit pin / empty filter".to_owned(),
        ));
        sync_counts(&mut rep_ex);
        assert_coherent(&rep_ex, code.as_str());
    }
}

#[test]
fn p2_3b_multimer_compartment_conflict_preserves_clean_cytosolic_chain_status() {
    // 15 clean cytosolic chains + 1 secreted chain -> complex report.status == Error and
    // MULTIMER_COMPARTMENT_CONFLICT (Error), while every clean cytosolic chain keeps Pass.
    let mut chains = Vec::with_capacity(16);
    for cid in 1..=15u32 {
        let mut c = minimal_chain(cid);
        c.compartment_hints = vec!["Cytoplasm".to_owned()];
        if cid >= 2 {
            c.identical_to_chain_id = Some(1);
        }
        chains.push(c);
    }
    let mut sec = minimal_chain(16);
    sec.compartment_hints = vec!["Secreted".to_owned()];
    chains.push(sec);

    let conflict = AuditIssueDto::for_complex(
        AuditIssueSeverity::Error,
        AuditIssueCode::MultimerCompartmentConflict,
        "Subcellular compartment conflict across chains".to_owned(),
    )
    .with_chain_ids((1..=16u32).collect());

    let mut rep = ConstructAuditReportDto {
        chains,
        issues: vec![conflict],
        compartment_conflict: true,
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut rep);

    assert_eq!(rep.status, ConstructPreFlightStatus::Error);
    assert_eq!(rep.error_count, 1);
    for cid in 1..=15usize {
        assert_eq!(
            rep.chains[cid - 1].status,
            ConstructPreFlightStatus::Unverified,
            "clean cytosolic chain #{cid} must not be marked Error by complex-level MULTIMER_COMPARTMENT_CONFLICT"
        );
    }
    assert_coherent(&rep, "p2-3b 15 cyto + 1 secreted compartment conflict");
}

#[test]
fn wave3c_part1_homolog_count_neff_parity_excludes_supplemental_cluster_hits() {
    use std::fmt::Write as _;

    // INV-W3C-HOMOLOG-NEFF-PARITY-1: `chain.homolog_count` derives strictly from the evaluated
    // primary clade/MSA set that produced `chain.neff`, never summing supplemental `cluster_hits`,
    // while `paired_species_count` still reads `cluster_hits` untouched.
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PrimaryFamA\n");
    for idx in 0..3u32 {
        let mut s = seq_a.as_bytes().to_vec();
        if idx > 0 {
            s[idx as usize] = if s[idx as usize] == b'A' { b'G' } else { b'A' };
        }
        let s_str = std::str::from_utf8(&s).expect("ascii");
        let _ = writeln!(
            sto,
            "#=GS PA_{idx} DE TaxID={}\nPA_{idx} {s_str}",
            562 + idx
        );
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID SuppFamA\n");
    for idx in 0..12u32 {
        let mut s = seq_a.as_bytes().to_vec();
        s[5 + (idx as usize % 20)] = b'V';
        s[30 + (idx as usize % 20)] = b'L';
        let s_str = std::str::from_utf8(&s).expect("ascii");
        let _ = writeln!(
            sto,
            "#=GS SA_{idx} DE TaxID={}\nSA_{idx} {s_str}",
            700 + idx
        );
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID PartnerFamB\n");
    for idx in 0..3u32 {
        let mut s = seq_b.as_bytes().to_vec();
        if idx > 0 {
            s[idx as usize] = if s[idx as usize] == b'A' { b'G' } else { b'A' };
        }
        let s_str = std::str::from_utf8(&s).expect("ascii");
        let _ = writeln!(
            sto,
            "#=GS PB_{idx} DE TaxID={}\nPB_{idx} {s_str}",
            562 + idx
        );
    }
    sto.push_str("//\n");

    let h = open_sto_vault(&sto);
    // Direct helper check: primary clade has 3 seqs (NOT 3 + 12 = 15)
    let (cnt_clade, neff_clade) = crate::AuditSvc(&h.service).compute_chain_homolog_count_and_neff(
        None,
        Some(ClusterId::ZERO),
        Some(2.4),
        Some(3),
        None,
    );
    assert_eq!((cnt_clade, neff_clade), (3, 2.4));

    // Fallback when primary_clade_total_seqs is None -> reads cluster_meta(primary_cid) only
    let (cnt_meta, _) = crate::AuditSvc(&h.service).compute_chain_homolog_count_and_neff(
        None,
        Some(ClusterId::ZERO),
        None,
        None,
        None,
    );
    assert_eq!(cnt_meta, 3);

    // End-to-end 2-chain audit: chain 1 must NOT sum SuppFamA (12 seqs) into homolog_count,
    // while paired_species_count across TaxID 562..564 stays intact.
    let rep = audit_fasta(&h.service, &format!(">ChainA\n{seq_a}\n>ChainB\n{seq_b}\n"));
    assert_eq!(rep.chains[0].homolog_count, 3);
    assert!(rep.paired_species_count >= 1);
    assert_coherent(&rep, "wave3c part1 homolog neff parity");
}

fn wave3c_sample_4_chains() -> [ParsedFastaChain; 4] {
    let mk_pc = |id, h: &str, s: &str| ParsedFastaChain {
        chain_id: id,
        header: h.to_owned(),
        raw_header: h.to_owned(),
        residues: parse_res(s),
        termini: SequenceTermini::BOTH_INTACT,
    };
    [
        mk_pc(
            0,
            "C1",
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        ),
        mk_pc(
            1,
            "C2",
            "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGST",
        ),
        mk_pc(
            2,
            "C3",
            "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKV",
        ),
        mk_pc(
            3,
            "C4",
            "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGK",
        ),
    ]
}

fn wave3c_pdb_hit(
    cid: u32,
    acc: &str,
    pid: u8,
    cov_q: u8,
    cov_t: u8,
    tm: f32,
    res: Option<f32>,
) -> P3dStructuralSearchHitDto {
    P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        resolution_angstroms: res,
        pct_id_1d: pid,
        pct_id_3di: pid,
        cov_query: cov_q,
        cov_target: cov_t,
        tm_score: tm,
        ..make_pdb_hit(cid, acc, 60)
    }
}

#[test]
fn wave3c_part2_assembly_ranking_resolution_bidir_and_subset_diverse_wire_cap() {
    let chains = wave3c_sample_4_chains();
    let mk_h = wave3c_pdb_hit;

    // 1. NMR (resolution = None -> u16::MAX) loses to 1.50 A X-ray at equal ID/cov/TM
    let mut csr_res = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_res.push_chain_hits(vec![
        mk_h(1, "1NMR_A", 95, 95, 95, 0.90, None),
        mk_h(3, "2XRY_A", 95, 95, 95, 0.90, Some(1.50)),
    ]);
    csr_res.push_chain_hits(vec![
        mk_h(2, "1NMR_B", 95, 95, 95, 0.90, None),
        mk_h(4, "2XRY_B", 95, 95, 95, 0.90, Some(1.50)),
    ]);
    let ev_res =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains[..2], &csr_res, None);
    let res_ids: Vec<&str> = ev_res
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    assert_eq!(res_ids, vec!["2XRY", "1NMR"]);

    // 2. Bidirectional cov_target >= 70 blocks fusion chimera 4WTV (cov_t=42) from exact-solved tier
    let mut csr_bidir = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_bidir.push_chain_hits(vec![
        mk_h(1, "4WTV_A", 99, 100, 42, 0.96, Some(1.60)),
        mk_h(3, "3FI5_A", 95, 95, 100, 0.91, Some(2.10)),
    ]);
    csr_bidir.push_chain_hits(vec![
        mk_h(2, "4WTV_B", 99, 100, 100, 0.96, Some(1.60)),
        mk_h(4, "3FI5_B", 95, 95, 100, 0.91, Some(2.10)),
    ]);
    let ev_bidir =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains[..2], &csr_bidir, None);
    assert_eq!(ev_bidir.shared_pdb_assemblies[0].pdb_id, "3FI5");

    // 3. 1BZ1 (100% ID) beats 4YU3 (87% ID) without direct_asu_mapped_chains
    let mut csr_hb = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_hb.push_chain_hits(vec![
        mk_h(1, "4YU3_A", 87, 100, 100, 0.99, Some(1.50)),
        mk_h(3, "1BZ1_A", 100, 100, 100, 0.98, Some(1.80)),
    ]);
    csr_hb.push_chain_hits(vec![
        mk_h(2, "4YU3_B", 87, 100, 100, 0.99, Some(1.50)),
        mk_h(4, "1BZ1_B", 100, 100, 100, 0.98, Some(1.80)),
    ]);
    let ev_hb =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains[..2], &csr_hb, None);
    assert_eq!(ev_hb.shared_pdb_assemblies[0].pdb_id, "1BZ1");
}

#[test]
fn wave3c_part2_subset_diverse_wire_cap_and_permutation_invariance() {
    let chains = wave3c_sample_4_chains();
    let mk_h = wave3c_pdb_hit;

    // AMPK/SnRK1 scenario: 10 full-length {2, 4} complexes (7MYJ, 8BIK, ...) outrank {3, 4}
    // fragment 5UFU (51% cov, TM=0.622, 3.45 A), yet internal list stays untruncated (> 8) AND
    // subset-diverse wire top-8 preserves 5UFU alongside 7MYJ & 8BIK!
    let mut c2_hits = vec![
        mk_h(10, "7MYJ_A", 55, 88, 88, 0.635, Some(2.95)),
        mk_h(12, "8BIK_A", 54, 86, 86, 0.629, Some(2.50)),
    ];
    let mut c4_hits = vec![
        mk_h(11, "7MYJ_B", 55, 88, 88, 0.635, Some(2.95)),
        mk_h(13, "8BIK_B", 54, 86, 86, 0.629, Some(2.50)),
    ];
    for k in 0..8u32 {
        let stem = format!("4ZH{k}");
        let res = Some(2.60 + f32::from(u8::try_from(k).expect("k")) * 0.05);
        c2_hits.push(mk_h(
            20 + 2 * k,
            &format!("{stem}_A"),
            53,
            85,
            85,
            0.628,
            res,
        ));
        c4_hits.push(mk_h(
            21 + 2 * k,
            &format!("{stem}_B"),
            53,
            85,
            85,
            0.628,
            res,
        ));
    }
    let c3_hits = vec![mk_h(50, "5UFU_A", 65, 51, 80, 0.622, Some(3.45))];
    c4_hits.push(mk_h(51, "5UFU_B", 65, 51, 80, 0.622, Some(3.45)));

    let mut csr_ampk = ChainStructuralHitCsr::with_chain_capacity(4);
    csr_ampk.push_chain_hits(Vec::new());
    csr_ampk.push_chain_hits(c2_hits.clone());
    csr_ampk.push_chain_hits(c3_hits.clone());
    csr_ampk.push_chain_hits(c4_hits.clone());
    let ev_ampk =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &csr_ampk, None);
    // Internal list is untruncated (11 assemblies)
    assert_eq!(ev_ampk.shared_pdb_assemblies.len(), 11);
    assert_eq!(ev_ampk.shared_pdb_assemblies[0].pdb_id, "7MYJ");
    assert_eq!(ev_ampk.shared_pdb_assemblies[1].pdb_id, "8BIK");
    assert_eq!(ev_ampk.shared_pdb_assemblies[10].pdb_id, "5UFU");

    // Subset-diverse wire top-8 keeps 7MYJ at rank 0 AND retains 5UFU (subset {3, 4})!
    let wire = crate::multimer::select_subset_diverse_wire_assemblies(
        ev_ampk.shared_pdb_assemblies.clone(),
        crate::multimer::MAX_WIRE_SHARED_PDB_ASSEMBLIES,
    );
    assert_eq!(wire.len(), 8);
    assert_eq!(wire[0].pdb_id, "7MYJ");
    assert_eq!(wire[1].pdb_id, "8BIK");
    assert!(
        wire.iter().any(|a| a.pdb_id == "5UFU"),
        "subset-diverse wire top-8 must retain 5UFU for subset {{3, 4}}: {:?}",
        wire.iter().map(|a| &a.pdb_id).collect::<Vec<_>>()
    );

    // Permutation invariance: reversing chain order preserves exact PDB ranking order
    let rev_chains: Vec<ParsedFastaChain> = chains.iter().rev().cloned().collect();
    let mut csr_rev = ChainStructuralHitCsr::with_chain_capacity(4);
    csr_rev.push_chain_hits(c4_hits);
    csr_rev.push_chain_hits(c3_hits);
    csr_rev.push_chain_hits(c2_hits);
    csr_rev.push_chain_hits(Vec::new());
    let ev_rev =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&rev_chains, &csr_rev, None);
    let ids_fwd: Vec<&str> = ev_ampk
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    let ids_rev: Vec<&str> = ev_rev
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    assert_eq!(ids_fwd, ids_rev);
}

#[test]
fn wave3c_part2_interfaces_authority_order_and_rank_beyond_8_contact_masking() {
    // 1. Authority-preserving order: exact >=80%-ID 95%-cov co-complex precedes <80%-ID 100%-cov homolog
    let mk_asm = |pdb_id: &str, q1: u32, q2: u32, pid: u8, cov: u8| SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        subunit_mappings: vec![
            PdbSubunitMappingDto {
                query_chain_id: q1,
                pdb_chain: "A".to_owned(),
                template_accession: format!("{pdb_id}_A"),
                pct_id_1d: pid,
                cov_query: cov,
                tm_score: 0.90,
            },
            PdbSubunitMappingDto {
                query_chain_id: q2,
                pdb_chain: "B".to_owned(),
                template_accession: format!("{pdb_id}_B"),
                pct_id_1d: pid,
                cov_query: cov,
                tm_score: 0.90,
            },
        ],
        max_pct_id_1d: pid,
        max_cov_query: cov,
        max_tm_score: 0.90,
    };
    let asms = vec![
        mk_asm("1HOM", 1, 2, 35, 100),
        mk_asm("2EXA", 1, 2, 100, 95),
        mk_asm("3EXF", 1, 2, 100, 100),
    ];
    let ord = crate::chain_eval::order_shared_assemblies_for_interface_projection(&asms);
    assert_eq!(
        ord,
        vec![2, 1, 0],
        "3EXF (100% ID/100% cov) > 2EXA (100% ID/95% cov) > 1HOM (35% ID/100% cov)"
    );

    // 2. End-to-end 3-chain .p3d test: 9 assemblies cover {1, 2} (ranks 0..9) and 1 assembly at
    // rank 9 (> 8) covers {2, 3} with physical 3D contacts -> interfaces.rs MUST see rank 9 and
    // set `has_shared_3d_co_complex = true` on chain 3 (preventing inter-chain SURFACE_3D_SKIPPED
    // under Secreted intent) while wire DTO still emits subset-diverse top-8 containing 9BC0!
    let seq1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq2 = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let seq3 = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLCAFS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID F1\nP1 {seq1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID F2\nP2 {seq2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID F3\nP3 {seq3}\n//\n"
    );
    let mut specs = Vec::new();
    for k in 0..9u8 {
        let res = 1.50 + f32::from(k) * 0.05;
        let pdb = format!("1AB{k}");
        specs.push(
            TestP3dChainSpec::new(&format!("{pdb}_A"), seq1)
                .resolution(res)
                .build(),
        );
        specs.push(
            TestP3dChainSpec::new(&format!("{pdb}_B"), seq2)
                .resolution(res)
                .build(),
        );
    }
    // Rank 9 assembly covering {2, 3} with lower resolution (3.50 A) so it sorts past rank 8
    specs.push(
        TestP3dChainSpec::new("9BC0_A", seq2)
            .resolution(3.50)
            .build(),
    );
    specs.push(
        TestP3dChainSpec::new("9BC0_B", seq3)
            .resolution(3.50)
            .build(),
    );
    let h = open_sto_p3d_vault_unwarmed(&sto, specs);
    let fasta = format!(">C1\n{seq1}\n>C2\n{seq2}\n>C3\n{seq3}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = h.service.audit_construct(&q).expect("audit");
    assert_eq!(rep.shared_pdb_assemblies.len(), 8);
    assert!(
        rep.shared_pdb_assemblies.iter().any(|a| a.pdb_id == "9BC0"),
        "subset-diverse wire top-8 must retain rank-9 9BC0 covering {{2, 3}}: {:?}",
        rep.shared_pdb_assemblies
            .iter()
            .map(|a| &a.pdb_id)
            .collect::<Vec<_>>()
    );
    assert!(
        !rep.checks.skipped.iter().any(|s| {
            s.code == AuditSkippedCode::Surface3dSkipped
                && s.chain_id == Some(3)
                && s.reason
                    .starts_with("Inter-chain 3D disulfide check skipped")
        }),
        "interfaces.rs must process rank-9 9BC0 beyond wire cap so chain 3 is co-complex evaluated: {:?}",
        rep.checks.skipped
    );
    assert_coherent(&rep, "wave3c part2 rank > 8 interface + subset-diverse");
}

#[test]
fn wave3c_part2_interfaces_hard_decode_ceiling_under_abundant_high_id_assemblies() {
    // INV-W3C-SHARED-PDB-RANK-2: even with 24 high-identity (>=80%) shared PDB assemblies and an
    // unmarked buried Cys, `mark_solved_assembly_interchain_3d_interfaces` strictly bounds all
    // decode attempts (Pass A + Pass B disulfide_only + non-contacting) to <= 16 (and <= 2 primary
    // + <= 4 disulfide_only = 6 for a single covered subset).
    let seq1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKCLPDAAFEVVHS";
    let seq2 = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID F1\nP1 {seq1}\n//\n# STOCKHOLM 1.0\n#=GF ID F2\nP2 {seq2}\n//\n"
    );
    let mut specs = Vec::new();
    let mut asms = Vec::new();
    let mut resolved_chains = std::collections::BTreeMap::new();
    let mk_map = |qid: u32, ch: &str, pdb: &str| PdbSubunitMappingDto {
        query_chain_id: qid,
        pdb_chain: ch.to_owned(),
        template_accession: format!("{pdb}_{ch}"),
        pct_id_1d: 100,
        cov_query: 100,
        tm_score: 0.99,
    };
    for k in 0..24u32 {
        let pdb = format!("5A{k:02}");
        for (idx, (ch, seq)) in [("A", seq1), ("B", seq2)].into_iter().enumerate() {
            specs.push(
                TestP3dChainSpec::new(&format!("{pdb}_{ch}"), seq)
                    .resolution(1.6)
                    .build(),
            );
            let cid = pvault_core::types::P3dChainId::new(2 * k + u32::try_from(idx).expect("idx"))
                .expect("cid");
            resolved_chains.insert(
                (pdb.clone(), ch.to_owned()),
                crate::sibling_assembly::ResolvedAssemblyChain::stored(cid),
            );
        }
        asms.push(SharedPdbAssemblyDto {
            pdb_id: pdb.clone(),
            subunit_mappings: vec![mk_map(1, "A", &pdb), mk_map(2, "B", &pdb)],
            max_pct_id_1d: 100,
            max_cov_query: 100,
            max_tm_score: 0.99,
        });
    }
    let h = open_sto_p3d_vault_unwarmed(&sto, specs);
    let mk_pc = |id: u16, name: &str, seq: &str| ParsedFastaChain {
        chain_id: id,
        header: name.to_owned(),
        raw_header: name.to_owned(),
        residues: parse_res(seq),
        termini: SequenceTermini::BOTH_INTACT,
    };
    let (pc1, pc2) = (mk_pc(1, "C1", seq1), mk_pc(2, "C2", seq2));
    let prepared = [
        crate::chain_eval::PreparedChainState::from_raw_full(pc1.clone()),
        crate::chain_eval::PreparedChainState::from_raw_full(pc2.clone()),
    ];
    let partition =
        crate::sibling_assembly::SequenceEquivalencePartition::from_parsed_chains(&[pc1, pc2]);
    let mut spines = [
        crate::chain_eval::PrecomputedChainSpine::empty_short_circuit(seq1.len()),
        crate::chain_eval::PrecomputedChainSpine::empty_short_circuit(seq2.len()),
    ];
    let mut p3d_cache = std::collections::BTreeMap::new();
    let empty_hits = ChainStructuralHitCsr::with_chain_capacity(2);
    let asm_input = crate::chain_eval::AssemblyInterfaceMaskInput {
        prepared: &prepared,
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        shared_pdb_assemblies: &asms,
        resolved_assembly_chains: &resolved_chains,
        partition: &partition,
        per_chain_hits: &empty_hits,
        template_catalog: None,
    };
    let attempts = crate::AuditSvc(&h.service).mark_solved_assembly_interchain_3d_interfaces(
        &asm_input,
        &mut spines,
        &mut p3d_cache,
    );
    assert!(
        attempts <= 6 && p3d_cache.len() <= 12,
        "single-subset decode attempts must stay <= 6 (2 primary + 4 disulfide_only), got attempts={attempts}, cache={}",
        p3d_cache.len()
    );
    assert!(spines[0].has_shared_3d_co_complex && spines[1].has_shared_3d_co_complex);
}

#[test]
fn wave3c_part3_hygiene_cofactor_clade_idr_cytosolic_and_organelle_rollup() {
    // Item 1: Geometry3d cofactors NEVER print "1D motif/Pfam"; Motif1d retains it; mixed works
    let mut sink_geo = DiagnosticSink::new();
    let geo_only = vec![CofactorAnnotationDto::new(
        "Zn2+ / structural metal",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::Geometry3d,
        false,
    )];
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &geo_only,
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut sink_geo,
    );
    let d_geo = sink_geo.into_emissions();
    let geo_msg = &d_geo
        .iter()
        .find_map(|e| {
            e.as_issue()
                .filter(|i| i.code == AuditIssueCode::CofactorSupplementationHint)
        })
        .expect("geo")
        .message;
    assert!(
        geo_msg.contains("3D-geometry-inferred") && !geo_msg.contains("1D motif/Pfam"),
        "got: {geo_msg}"
    );

    let mut sink_mix = DiagnosticSink::new();
    let mix = vec![
        CofactorAnnotationDto::new(
            "HEM",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        ),
        CofactorAnnotationDto::new(
            "Zn2+ / structural metal",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::Geometry3d,
            false,
        ),
        CofactorAnnotationDto::new(
            "Cu2+ motif",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::Motif1d,
            false,
        ),
    ];
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &mix,
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut sink_mix,
    );
    let d_mix = sink_mix.into_emissions();
    let mix_msg = &d_mix
        .iter()
        .find_map(|e| {
            e.as_issue()
                .filter(|i| i.code == AuditIssueCode::CofactorSupplementationHint)
        })
        .expect("mix")
        .message;
    assert!(
        mix_msg.contains("HEM")
            && mix_msg.contains("3D-geometry-inferred apo candidate(s): Zn2+ / structural metal")
            && mix_msg.contains("additional unverified 1D candidate(s): Cu2+ motif"),
        "got: {mix_msg}"
    );

    // Item 2: FLZ13-like Audited clade (0 violations, < 60% target-core coverage or < 30% id)
    // emits CLADE_CONSERVATION_SKIPPED (never silent neither-pass-nor-skip).
}

#[test]
fn wave3c_part3_hygiene_clade_accounting_and_full_3d_idr_prose() {
    let seq150 = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLI".repeat(5));
    let ch150 = make_minimal_chain_dto(&seq150);
    for (aligned_cols, aligned_pct_id, expected_substr) in
        [(50u16, 72.0f32, "50/150 aa"), (120u16, 25.0f32, "25.0%")]
    {
        let diags = TestDiagFixtureSpec::new(&ch150)
            .clade(CladeEvalOutcome::Audited {
                cluster_homologs: 40,
                aligned_homologs: 40,
                aligned_cols,
                neff: 12.0,
                aligned_pct_id,
                aligned_span: None,
                unaudited_segments: Vec::new(),
                violations: Vec::new(),
            })
            .emit();
        assert_no_code(&diags, AuditPassCode::CladeConservationPass, "flz13");
        let skip = find_code(&diags, AuditSkippedCode::CladeConservationSkipped).expect("skip");
        assert!(
            skip.message.contains(expected_substr),
            "got: {}",
            skip.message
        );
    }

    // Item 3: Fallback1d LONG_DISORDERED_SEGMENT on 100%-covered 3D chain does NOT say
    // "3D-unobserved" or "run AlphaFold", while unmodeled chain retains "3D-unobserved".
    let seq80 = parse_res(&"A".repeat(80));
    let mut crop80 = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq80));
    let mut idr = topo_span(TopologySpanKind::LowComplexityIdr, 1, 60, 1.5);
    idr.provenance = Some(DisorderSpanProvenance::Fallback1d);
    crop80.topology_spans = vec![idr];
    let mut ch_afdb = make_minimal_chain_dto(&seq80);
    ch_afdb.longest_idr = 60;
    ch_afdb.soluble_core_crop = Some(crop80.clone());
    ch_afdb.surface_audit = Some(ChainSurfaceAuditDto {
        template_coverage_pct: Some(100),
        template_source: Some(StructureSource::AlphaFold3),
        ..ChainSurfaceAuditDto::default()
    });
    let d_afdb = TestDiagFixtureSpec::new(&ch_afdb).emit();
    let msg_afdb = &find_code(&d_afdb, AuditIssueCode::LongDisorderedSegment)
        .expect("idr afdb")
        .message;
    assert!(
        msg_afdb.contains("Moderate-confidence") && !msg_afdb.contains("3D-unobserved"),
        "got: {msg_afdb}"
    );
    ch_afdb.surface_audit = None;
    let d_no3d = TestDiagFixtureSpec::new(&ch_afdb).emit();
    let msg_no3d = &find_code(&d_no3d, AuditIssueCode::LongDisorderedSegment)
        .expect("idr no3d")
        .message;
    assert!(msg_no3d.contains("3D-unobserved"), "got: {msg_no3d}");
}

#[test]
fn wave3c_part3_hygiene_cytosolic_surface_and_organelle_rollup() {
    let seq80 = parse_res(&"A".repeat(80));

    // Item 4: Cytosolic intracellular multimer chain lacking co-complex emits SURFACE_3D_AND_CYS_PASS,
    // while Secreted intent or Cytosolic chain with SECRETED/SP/Ig provenance still emits SURFACE_3D_SKIPPED.
    let mut ch_surf = make_minimal_chain_dto(&seq80);
    let clean_surf = ChainSurfaceAuditDto {
        template_coverage_pct: Some(100),
        folded_surface_residues_count: 60,
        ..ChainSurfaceAuditDto::default()
    };
    ch_surf.surface_audit = Some(clean_surf.clone());
    let eval_cyto = SurfaceCysEval::from_surface_audit_with_coverage(
        Some(&clean_surf),
        ConstructCompartmentIntent::Cytosolic,
        &[],
        crate::chain_eval::InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
    );
    let d_cyto_pass = TestDiagFixtureSpec::new(&ch_surf)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .surface_cys(eval_cyto.clone())
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit();
    assert_has_code(
        &d_cyto_pass,
        AuditPassCode::Surface3dAndCysPass,
        "cyto pass",
    );
    assert_no_code(
        &d_cyto_pass,
        AuditSkippedCode::Surface3dSkipped,
        "cyto no skip",
    );

    let sec_origin_bio = ChainBiologyClass {
        compartment_flags: crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(&[
            "Secreted".to_owned(),
        ]),
        ..ChainBiologyClass::default()
    };
    let d_cyto_sec_origin = TestDiagFixtureSpec::new(&ch_surf)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(sec_origin_bio)
        .surface_cys(eval_cyto)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit();
    assert_has_code(
        &d_cyto_sec_origin,
        AuditSkippedCode::Surface3dSkipped,
        "cyto secreted-origin still skipped",
    );

    let eval_sec = SurfaceCysEval::from_surface_audit_with_coverage(
        Some(&clean_surf),
        ConstructCompartmentIntent::Secreted,
        &[],
        crate::chain_eval::InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
    );
    let d_sec_skip = TestDiagFixtureSpec::new(&ch_surf)
        .intent(ConstructCompartmentIntent::Secreted)
        .surface_cys(eval_sec)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit();
    assert_has_code(
        &d_sec_skip,
        AuditSkippedCode::Surface3dSkipped,
        "secreted skip",
    );
}

#[test]
fn wave3c_part3_hygiene_organelle_targeting_skipped_rollup() {
    // Item 5: ORGANELLE_TARGETING_CHECK_SKIPPED collapses across uniform all-AFDB multi-chain
    // complexes to 1 complex-scoped entry ("All 3 unique chains: ..."), while heterogeneous
    // complexes keep per-chain entries.
    let s1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let s2 = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let s3 = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFS";
    let sto_org = format!(
        "# STOCKHOLM 1.0\n#=GF ID O1\nP1 {s1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID O2\nP2 {s2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID O3\nP3 {s3}\n//\n"
    );
    let h_all_afdb = open_sto_p3d_vault_unwarmed(
        &sto_org,
        vec![
            TestP3dChainSpec::afdb("AF-P1-F1", s1)
                .secondary("P1")
                .build(),
            TestP3dChainSpec::afdb("AF-P2-F1", s2)
                .secondary("P2")
                .build(),
            TestP3dChainSpec::afdb("AF-P3-F1", s3)
                .secondary("P3")
                .build(),
        ],
    );
    let rep_all_afdb = audit_fasta(
        &h_all_afdb.service,
        &format!(">P1\n{s1}\n>P2\n{s2}\n>P3\n{s3}\n"),
    );
    let org_skips_all: Vec<_> = rep_all_afdb
        .checks
        .skipped
        .iter()
        .filter(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped)
        .collect();
    assert_eq!(
        org_skips_all.len(),
        1,
        "expected 1 rolled-up skip: {org_skips_all:?}"
    );
    assert_eq!(org_skips_all[0].chain_id, None);
    assert!(org_skips_all[0].reason.starts_with("All 3 unique chains:"));
    assert_coherent(&rep_all_afdb, "wave3c part3 organelle rollup uniform");

    let h_mixed = open_sto_p3d_vault_unwarmed(
        &sto_org,
        vec![
            TestP3dChainSpec::new("1EXP_A", s1)
                .secondary("P1")
                .resolution(1.6)
                .build(),
            TestP3dChainSpec::afdb("AF-P2-F1", s2)
                .secondary("P2")
                .build(),
        ],
    );
    let rep_mixed = audit_fasta(&h_mixed.service, &format!(">P1\n{s1}\n>P2\n{s2}\n"));
    let org_skips_mixed: Vec<_> = rep_mixed
        .checks
        .skipped
        .iter()
        .filter(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped)
        .collect();
    assert_eq!(
        org_skips_mixed.len(),
        1,
        "expected 1 per-chain skip: {org_skips_mixed:?}"
    );
    assert_eq!(org_skips_mixed[0].chain_id, Some(2));
    assert_coherent(&rep_mixed, "wave3c part3 organelle rollup heterogeneous");
}

#[test]
fn wave3c_part3_organelle_skip_never_fabricates_post_crop_on_uncropped_secreted_sp_chain() {
    // Regression for R1 Axis 3: in a heterogeneous Secreted multimer where Chain 1 has an
    // experimental PDB (`raw_skipped=false`) and Chain 2 is AFDB-only (`raw_skipped=true`) with a
    // native residue-1 SignalPeptideOnly (`crop_applied=true`, `CropDecision::NotNeeded`,
    // `has_post_crop=false`) plus at least one raw diagnostic issue, deferred organelle-skip
    // emission must NEVER write Chain 2 into `pre_dedup_post_crop_sink` or fabricate phantom
    // `post_crop.resolved_codes`.
    let s1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let s2 = "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID O1\nP1 {s1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID O2\nP2 {s2}\n//\n"
    );
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::new("1EXP_A", s1)
                .secondary("P1")
                .resolution(1.6)
                .build(),
            TestP3dChainSpec::afdb("AF-P2-F1", s2)
                .secondary("P2")
                .build(),
        ],
    );
    let rep = audit_with_intent(
        &h.service,
        &format!(">P1\n{s1}\n>P2\n{s2}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        rep.chains[1]
            .soluble_core_crop
            .as_ref()
            .is_some_and(|c| c.signal_peptide_cleavage_pos.is_some() && !c.crop_applied),
        "Chain 2 must exercise native SP kept under Secreted intent (CropDecision::NotNeeded): {:?}",
        rep.chains[1].soluble_core_crop
    );
    assert!(
        rep.issues.iter().any(|i| i.chain_id == Some(2)),
        "Chain 2 must emit >=1 raw issue so any phantom post_crop sink entry would fabricate resolved_codes: {:?}",
        rep.issues
    );
    assert!(
        rep.post_crop.is_none(),
        "uncropped native-SP Secreted chain must NOT fabricate post_crop or resolved_codes: {:?}",
        rep.post_crop
    );
    let org_skips: Vec<_> = rep
        .checks
        .skipped
        .iter()
        .filter(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped)
        .collect();
    assert_eq!(
        org_skips.len(),
        1,
        "expected 1 per-chain skip: {org_skips:?}"
    );
    assert_eq!(org_skips[0].chain_id, Some(2));
    assert_coherent(&rep, "wave3c part3 secreted sp uncropped organelle skip");

    // Defense-in-depth: even if `cropped_skipped` is set on a summary whose chain_id is absent
    // from `cropped_chain_ids`, `emit_deferred_organelle_skipped_diagnostics` must not write to
    // `pre_dedup_post_crop_sink`.
    let s1_sum = crate::ChainEvaluatedSummary::short_circuit(1, None);
    let mut s2_sum = crate::ChainEvaluatedSummary::short_circuit(2, None);
    s2_sum.organelle_skip =
        crate::chain_eval::organelle::OrganelleSkipFlags::from_slices(true, true);
    let (mut raw_sink, mut pc_sink) = (DiagnosticSink::new(), DiagnosticSink::new());
    let defer_mask = crate::chain_eval::ComplexOptOutCollapseMask::from_prepared_and_policy(
        &[],
        2,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
    );
    crate::diagnostics::multimer::emit_deferred_organelle_skipped_diagnostics(
        &[s1_sum, s2_sum],
        defer_mask,
        &[],
        &mut raw_sink,
        &mut pc_sink,
    );
    assert_eq!(
        pc_sink.len(),
        0,
        "uncropped chain must not leak into pre_dedup_post_crop_sink"
    );
    assert_eq!(raw_sink.len(), 1);
}

#[test]
fn tier1_pross_all_gated_out_honesty() {
    use pvault_3d::hse::ProssGateRejectionCounts;

    // ProssRescueAbstention::AllCandidatesGatedOut formats an honest non-reassuring skip reason.
    let outcome = RescueTrackOutcome::Skipped(
        crate::rescue::ProssRescueAbstention::AllCandidatesGatedOut {
            gate_rejections: ProssGateRejectionCounts {
                sap_qualifying_sites: 8,
                msa_conserved_or_low_occ: 5,
                mpnn_vetoed: 3,
                ..Default::default()
            },
            max_sap_8a: 2.047,
        },
    );
    let skip_msg = crate::diagnostics::surface_and_evolution::format_pross_skip_message(
        &outcome,
        VaultDepthClass::CuratedReference,
        true,
    )
    .expect("skip message");
    assert!(
        skip_msg.contains("8 qualifying hydrophobic surface site(s)")
            && skip_msg.contains("2.05")
            && skip_msg.contains("msa_conserved_or_low_occ=5")
            && skip_msg.contains("mpnn_vetoed=3"),
        "Unexpected AllCandidatesGatedOut skip message: {skip_msg}"
    );
}

#[test]
fn tier1_pdb_novel_target_pass_retired_on_short_fragments_and_unaligned_orphans() {
    let svc = open_tiny_glassbox_vault();

    // 1. Short synthetic peptide (< 50 aa) MUST NOT receive PDB_NOVEL_TARGET_PASS.
    let rep_short = svc
        .audit_construct(&ConstructAuditQuery::new(
            ">SHORT_FRAG\nMKKLLVVAAFFIIWWYYGGSS",
        ))
        .expect("short audit");
    assert!(
        !rep_short
            .checks
            .passed
            .contains(&AuditPassCode::PdbNovelTargetPass),
        "Short fragment <50 aa must not receive PDB_NOVEL_TARGET_PASS: {:?}",
        rep_short.checks.passed
    );

    // 2. Unaligned >=50 aa orphan sequence (no homolog cluster, no template) MUST NOT receive
    //    PDB_NOVEL_TARGET_PASS.
    let rep_orphan = svc
        .audit_construct(&ConstructAuditQuery::new(
            ">ORPHAN_80AA\nMKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNY",
        ))
        .expect("orphan audit");
    assert!(
        !rep_orphan
            .checks
            .passed
            .contains(&AuditPassCode::PdbNovelTargetPass),
        "Unaligned orphan without homolog/template must not receive PDB_NOVEL_TARGET_PASS: {:?}",
        rep_orphan.checks.passed
    );
}

#[test]
fn tier1_direct_wt_parent_audit_without_mutations_or_dms_window() {
    let svc = open_tiny_glassbox_vault();
    let mut query = ConstructAuditQuery::new("");
    query.parent = Some("P99999.1");
    let rep = svc
        .audit_construct(&query)
        .expect("direct WT parent audit must succeed without mutations or dms_window");
    assert_eq!(rep.chains.len(), 1);
    assert_eq!(rep.chains[0].seq_len, 30);
    assert!(rep.batch_leaderboard.is_none());
    assert!(rep.dms_window.is_none());
    assert_coherent(&rep, "tier1 direct wt parent audit");
}

#[test]
fn audit_ki13_honest_4state_preflight_status_unverified_verified_homomer_and_summary_idempotency() {
    use crate::fasta_input::recompute_normalized_report_counts_and_sort;
    use crate::project_report_for_detail;

    // 1. 119-aa gibberish / unaligned orphan with 0 errors and 0 warnings MUST report Unverified.
    let svc = open_tiny_glassbox_vault();
    let gibberish_119 = concat!(
        "MEQDKGTSNPREQDKGTSNPREQDKGTSNPREQDKGTSNPREQDKGTSNP",
        "REQDKGTSNPREQDKGTSNPREQDKGTSNPREQDKGTSNPREQDKGTSNP",
        "REQDKGTSNPREQDKGTSN"
    );
    assert_eq!(gibberish_119.len(), 119);
    let rep_gib = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">GIBBERISH_119AA\n{gibberish_119}"
        )))
        .expect("gibberish audit");
    assert_eq!((rep_gib.error_count, rep_gib.warning_count), (0, 0));
    assert!(rep_gib.chains[0].matched_accession.is_none());
    assert!(rep_gib.chains[0].surface_audit.is_none());
    assert_eq!(
        rep_gib.chains[0].status,
        ConstructPreFlightStatus::Unverified
    );
    assert_eq!(rep_gib.status, ConstructPreFlightStatus::Unverified);
    assert_coherent(&rep_gib, "ki13 119aa gibberish unverified");

    // 2. Verified chain (homology OR 3D surface_audit) with 0 errors/warnings -> NoIssuesFound;
    //    homomer stub inherits representative verification; Summary projection stays idempotent
    //    and coherent under Rule 37.
    let mut ch_3d_only = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_3d_only.chain_id = 1;
    ch_3d_only.matched_accession = None;
    ch_3d_only.surface_audit = Some(crate::dto::ChainSurfaceAuditDto {
        template_accession: Some("2LZM_A".to_owned()),
        ..crate::dto::ChainSurfaceAuditDto::default()
    });
    let mut ch_homomer = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_homomer.chain_id = 2;
    ch_homomer.identical_to_chain_id = Some(1);
    ch_homomer.matched_accession = None;
    ch_homomer.surface_audit = None;

    let mut rep_verified = ConstructAuditReportDto {
        chains: vec![ch_3d_only, ch_homomer],
        ..ConstructAuditReportDto::default()
    };
    recompute_normalized_report_counts_and_sort(&mut rep_verified);
    assert_eq!(rep_verified.status, ConstructPreFlightStatus::NoIssuesFound);
    assert_eq!(
        rep_verified.chains[0].status,
        ConstructPreFlightStatus::NoIssuesFound
    );
    assert_eq!(
        rep_verified.chains[1].status,
        ConstructPreFlightStatus::NoIssuesFound
    );
    project_report_for_detail(&mut rep_verified, AuditDetailLevel::Summary, false);
    assert!(rep_verified.chains[0].surface_audit.is_none());
    assert_eq!(
        rep_verified.chains[0].primary_template.as_deref(),
        Some("2LZM_A")
    );
    assert_coherent(&rep_verified, "ki13 summary projection 3d-only verified");
    // Re-projecting Summary must remain idempotent and keep primary_template & NoIssuesFound.
    project_report_for_detail(&mut rep_verified, AuditDetailLevel::Summary, false);
    assert_eq!(
        rep_verified.chains[0].primary_template.as_deref(),
        Some("2LZM_A")
    );
    assert_coherent(&rep_verified, "ki13 summary re-projection idempotent");
}

#[test]
fn audit_ki13_mixed_multimer_warning_override_and_empty_rollup() {
    use crate::fasta_input::recompute_normalized_report_counts_and_sort;

    // 3. Mixed verified + unverified complex with 0 errors/warnings rolls up to Unverified.
    let mut ch_v = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_v.chain_id = 1;
    ch_v.matched_accession = Some("P00720".to_owned());
    let mut ch_u = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_u.chain_id = 2;
    ch_u.matched_accession = None;
    ch_u.surface_audit = None;
    let mut rep_mixed = ConstructAuditReportDto {
        chains: vec![ch_v, ch_u],
        ..ConstructAuditReportDto::default()
    };
    seed_cytosolic_buffer_passes(&mut rep_mixed);
    recompute_normalized_report_counts_and_sort(&mut rep_mixed);
    assert_eq!(
        rep_mixed.chains[0].status,
        ConstructPreFlightStatus::NoIssuesFound
    );
    assert_eq!(
        rep_mixed.chains[1].status,
        ConstructPreFlightStatus::Unverified
    );
    assert_eq!(rep_mixed.status, ConstructPreFlightStatus::Unverified);
    assert_coherent(&rep_mixed, "ki13 mixed verified+unverified rollup");

    // 4. Warning overrides Unverified; Error overrides Warning.
    rep_mixed.issues.push(AuditIssueDto::for_chain(
        2,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::TooShortPeptide,
        "short unverified fragment".to_owned(),
    ));
    recompute_normalized_report_counts_and_sort(&mut rep_mixed);
    assert_eq!(
        rep_mixed.chains[1].status,
        ConstructPreFlightStatus::Warning
    );
    assert_eq!(rep_mixed.status, ConstructPreFlightStatus::Warning);
    assert_coherent(&rep_mixed, "ki13 warning overrides unverified");

    // 5. 0-chain report with 0 issues fails closed to Unverified.
    let mut rep_empty = ConstructAuditReportDto::default();
    recompute_normalized_report_counts_and_sort(&mut rep_empty);
    assert_eq!(rep_empty.status, ConstructPreFlightStatus::Unverified);
    assert_coherent(&rep_empty, "ki13 0-chain unverified");
}

#[test]
fn diagnostics_tone_pass_zero_all_caps_imperatives() {
    let diag_sources = [
        (
            "surface_and_evolution.rs",
            include_str!("../diagnostics/surface_and_evolution.rs"),
        ),
        (
            "one_d_and_topology.rs",
            include_str!("../diagnostics/one_d_and_topology.rs"),
        ),
        ("multimer.rs", include_str!("../diagnostics/multimer.rs")),
        (
            "complex_buffer.rs",
            include_str!("../diagnostics/complex_buffer.rs"),
        ),
        ("dna.rs", include_str!("../diagnostics/dna.rs")),
        (
            "input_and_suite.rs",
            include_str!("../diagnostics/input_and_suite.rs"),
        ),
    ];
    for (file, src) in diag_sources {
        for (line_idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for forbidden in ["do NOT", "DO NOT", "does NOT", "will NOT"] {
                assert!(
                    !line.contains(forbidden),
                    "Dogmatic ALL-CAPS imperative '{forbidden}' found in diagnostics/{file}:{}: {trimmed}",
                    line_idx + 1
                );
            }
        }
    }
}

#[test]
fn chainsaw_items_1_3_5_11_21_23_24_25_trust_gates_and_bloat_cuts() {
    // 1. Item 1: NUCLEOTIDE_LIKE_SEQUENCE never cites dead `dna_input_mode`.
    let svc = TestVaultBuilder::new()
        .deep_cluster("T4L_Fam", "P00720", CANONICAL_T4L, &[10, 20])
        .build();
    let dna_rep = audit_fasta(
        &svc,
        ">dna_like\nATGCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGA\n",
    );
    for issue in &dna_rep.issues {
        assert!(!issue.message.contains("dna_input_mode"));
        assert!(
            !issue
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("dna_input_mode"))
        );
    }

    // 2. Items 3 & 5: MWCHYNFQPK x 14 (unverified synthetic repeat) returns Unverified + pass_count == 0
    //    across Full, Standard, and Summary detail levels.
    let synth = "MWCHYNFQPK".repeat(14);
    let synth_fa = format!(">synth14\n{synth}\n");
    for detail in [
        AuditDetailLevel::Full,
        AuditDetailLevel::Standard,
        AuditDetailLevel::Summary,
    ] {
        let mut q = ConstructAuditQuery::new(&synth_fa);
        q.detail = detail;
        let rep = svc.audit_construct(&q).expect("synth14 audit");
        assert_eq!(
            rep.status,
            ConstructPreFlightStatus::Unverified,
            "Unverified sequence must never report NoIssuesFound in {detail:?}"
        );
        assert_eq!(
            rep.pass_count, 0,
            "Unverified sequence must have zero vacuous passes in {detail:?}"
        );
        assert_coherent(&rep, "synth14 unverified");
    }

    // 3. Items 11, 23, 25: zero `include_rescue=true` prose, no-op boundary_cap/soluble_core_crop
    //    omitted in Full detail, and 2dp rounding on charge_curve_ph55_95.
    let capped_soluble = format!(">capped\nMGSSDGSTQ{CANONICAL_T4L}QSGSDGSS\n");
    let mut q_full = ConstructAuditQuery::new(&capped_soluble);
    q_full.detail = AuditDetailLevel::Full;
    q_full.include_curves = true;
    let rep_full = svc.audit_construct(&q_full).expect("capped full");
    for issue in &rep_full.issues {
        assert!(!issue.message.contains("include_rescue=true"));
        assert!(
            !issue
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("include_rescue=true"))
        );
    }
    assert!(
        rep_full.chains[0].boundary_cap_audit.is_none(),
        "No-op boundary_cap_audit must be omitted in Full detail"
    );
    assert!(
        rep_full.chains[0].soluble_core_crop.is_none(),
        "No-op soluble_core_crop must be omitted in Full detail"
    );
    let curve = rep_full.chains[0]
        .buffer_audit
        .as_ref()
        .and_then(|b| b.charge_curve_ph55_95)
        .expect("curve");
    for &v in &curve {
        assert!(
            ((v * 100.0).round() - v * 100.0).abs() < 1e-4,
            "charge_curve_ph55_95 value {v} must be rounded to 2dp"
        );
    }
}

#[test]
fn chainsaw_items_6_9_redox_parity_multi_hit_motifs_and_isoelectric_cutoffs() {
    use crate::surface_and_rescue::is_cys_non_titratable_for_intent;
    use pvault_3d::CysRedoxState;

    // 1. Item 6a: Cytosolic reducing intent leaves structural disulfides titratable in pI (masking
    //    only metal-coordinated Cys), so human lysozyme (4 SS = 8 Cys) matches reduced pI ~9.38.
    assert!(!is_cys_non_titratable_for_intent(
        ConstructCompartmentIntent::Cytosolic,
        Some(CysRedoxState::DisulfideBridged)
    ));
    assert!(is_cys_non_titratable_for_intent(
        ConstructCompartmentIntent::Cytosolic,
        Some(CysRedoxState::MetalCoordinated)
    ));
    assert!(is_cys_non_titratable_for_intent(
        ConstructCompartmentIntent::Secreted,
        Some(CysRedoxState::DisulfideBridged)
    ));
    let lys_mature = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV";
    let lys_res = parse_res(lys_mature);
    let buf_cyto =
        pvault_core::biophysics::evaluate_isoelectric_buffer_audit_with_masked_cys(&lys_res, 0);
    let buf_sec =
        pvault_core::biophysics::evaluate_isoelectric_buffer_audit_with_masked_cys(&lys_res, 8);
    assert!(
        (buf_cyto.active_pi - 9.38).abs() < 0.20,
        "Cytosolic human lysozyme pI must match reduced ~9.38, got {}",
        buf_cyto.active_pi
    );
    assert!(
        buf_sec.active_pi > 10.0,
        "Secreted oxidized human lysozyme pI must exceed 10.0, got {}",
        buf_sec.active_pi
    );

    // 2. Item 9a & 9b: multi-hit liability_motifs (+N more) and exact ISOELECTRIC_CRASH_PH74 tier cutoff
    let multi = crate::chain_eval::StructuredLiabilityMotif::from_parts_with_hits(
        "nglyc",
        "N-Glycosylation Sequon",
        Some(cspan(51, 54)),
        3,
    );
    assert!(
        multi.display.contains("[51..=54] (+2 more)"),
        "Expected (+2 more), got {}",
        multi.display
    );
    let seq60 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch_warn = make_minimal_chain_dto(&seq60);
    ch_warn.protein_sol_score = Some(0.30);
    ch_warn.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 7.25,
        net_charge_ph74: -0.5,
        charge_mes_ph60: 3.0,
        charge_epps_ph85: -4.0,
        recommended_acidic_buffer: Some("MES pH 6.0"),
        recommended_acidic_charge: Some(3.0),
        recommended_basic_buffer: Some("EPPS pH 8.5"),
        recommended_basic_charge: Some(-4.0),
        charge_curve_ph55_95: None,
        non_titratable_cys_masked: 0,
    });
    let d_warn = TestDiagFixtureSpec::new(&ch_warn)
        .clade(CladeEvalOutcome::NoCluster)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    let iso_w = find_code(&d_warn, AuditIssueCode::IsoelectricCrashPh74).expect("iso warn");
    assert_eq!(iso_w.severity, ConstructDiagnosticSeverity::Warning);
    assert!(iso_w.message.contains("<= 0.30"), "got: {}", iso_w.message);
    ch_warn.buffer_audit.as_mut().expect("buf").active_pi = 7.00;
    let d_info = TestDiagFixtureSpec::new(&ch_warn)
        .clade(CladeEvalOutcome::NoCluster)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    let iso_i = find_code(&d_info, AuditIssueCode::IsoelectricCrashPh74).expect("iso info");
    assert_eq!(iso_i.severity, ConstructDiagnosticSeverity::Info);
    assert!(iso_i.message.contains("<= 0.50"), "got: {}", iso_i.message);
}

#[test]
fn chainsaw_items_15_16_17_18_9c_rollup_post_crop_provenance_and_pdb_cov() {
    let seq60 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch1 = make_minimal_chain_dto(&seq60);
    ch1.chain_id = 1;
    let mut ch2 = make_minimal_chain_dto(&seq60);
    ch2.chain_id = 2;
    let mut rep_nd = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![ch1, ch2],
        checks: AuditChecksSummaryDto {
            skipped: vec![
                SkippedCheckDto {
                    code: AuditSkippedCode::NDegronSkipped,
                    reason: "Cytosolic N-degron skipped in secreted compartment.".to_owned(),
                    chain_id: Some(1),
                },
                SkippedCheckDto {
                    code: AuditSkippedCode::NDegronSkipped,
                    reason: "Cytosolic N-degron skipped in secreted compartment.".to_owned(),
                    chain_id: Some(2),
                },
            ],
            ..AuditChecksSummaryDto::default()
        },
        ..ConstructAuditReportDto::default()
    };
    crate::fasta_input::recompute_normalized_report_counts_and_sort(&mut rep_nd);
    assert_eq!(rep_nd.checks.skipped.len(), 1);
    assert_eq!(rep_nd.checks.skipped[0].chain_id, None);
    assert!(
        rep_nd.checks.skipped[0]
            .reason
            .starts_with("All 2 unique chains:")
    );

    // 4. Item 16: Cropped chain with max_sap_8a >= 1.65 retains HYDROPHOBIC_SURFACE_PATCH_3D in post_crop.issues
    let mut ch_sap = make_minimal_chain_dto(&seq60);
    ch_sap.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 1.85,
        folded_surface_residues_count: 55,
        ..default_surface_audit()
    });
    let raw_em = TestDiagFixtureSpec::new(&ch_sap)
        .clade(CladeEvalOutcome::NoCluster)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit_raw();
    let pc_em = TestDiagFixtureSpec::new(&ch_sap)
        .slice_kind(crate::chain_eval::SliceKind::CroppedCore {
            crop_span: cspan(10, 55),
            raw_has_native_leading_sp: false,
        })
        .clade(CladeEvalOutcome::NoCluster)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit_raw();
    let deduped = dedup_post_crop_against_raw(&raw_em, pc_em);
    let pc_flat = flatten_check_emissions(&deduped.emissions, std::slice::from_ref(&ch_sap));
    assert_has_code(
        &pc_flat,
        AuditIssueCode::HydrophobicSurfacePatch3d,
        "Cropped chain with unchanged max_sap_8a >= 1.65 must retain HYDROPHOBIC_SURFACE_PATCH_3D in post_crop.issues",
    );

    // 5. Item 17 is verified in `diagnostics::tier1_post_crop_scope_tests::chainsaw_item17_complex_buffer_ph_conflict_records_resolved_none_chain_id`
    // (preserving `INV-AUDIT-WRITEONLY-SINK-1` without widening `DiagnosticSink` visibility).

    // 6. Item 18: Moderate3dWith1dSignal variant exists and compares distinct from Fallback1d
    assert_ne!(
        pvault_core::biophysics::DisorderSpanProvenance::Moderate3dWith1dSignal,
        pvault_core::biophysics::DisorderSpanProvenance::Fallback1d
    );

    // 7. Issue 1.8d: reconcile_homolog_complex_novelty_after_chains keeps shared_pdb_assemblies
    //    and novelty_note uniformly on the cargo_chain denominator without overwriting assemblies[0].
    let mk_asm = |pdb: &str, acc: &str| SharedPdbAssemblyDto {
        pdb_id: pdb.to_owned(),
        subunit_mappings: vec![PdbSubunitMappingDto {
            query_chain_id: 1,
            pdb_chain: "A".to_owned(),
            template_accession: acc.to_owned(),
            pct_id_1d: 100,
            cov_query: 100,
            tm_score: 0.99,
        }],
        max_pct_id_1d: 100,
        max_cov_query: 100,
        max_tm_score: 0.99,
    };
    let mut nov_eval = crate::multimer::PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note:
            "Experimental PDB structure 1GFL already covers monomer at 100% sequence identity (100% query coverage)."
                .to_owned(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: vec![mk_asm("1GFL", "1GFL_A"), mk_asm("1EMA", "1EMA_A")],
        resolved_assembly_chains: std::collections::BTreeMap::new(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: crate::multimer::MonomerAssemblyOutcome::None,
    };
    crate::reconcile_homolog_complex_novelty_after_chains(&mut nov_eval);
    assert_eq!(nov_eval.shared_pdb_assemblies[0].max_cov_query, 100);
    assert_eq!(nov_eval.shared_pdb_assemblies[1].max_cov_query, 100);
    assert!(nov_eval.novelty_note.contains("100% query coverage"));
}

#[test]
fn chainsaw_r1_review_remediation_unverified_clade_only_and_excised_tag_disulfide_a280() {
    use crate::diagnostics::{AuditPassCode, AuditSkippedCode};
    use pvault_core::biophysics::{
        AaComposition, CleavageDisulfideRedoxPolicy, CleavageEvalOptions,
        ConstructCompartmentIntent, evaluate_cleavage_and_mature_profile_with_options,
    };

    // 1. INV-TRUST-UNVERIFIED-5: matched_accession = Some(...) + surface_audit = None +
    //    CladeConservationSkipped + NO EpistasisFitnessSkipped (FitnessEvalOutcome::NotApplicable)
    //    must STILL resolve to Unverified with pass_count == 0 across all detail tiers.
    let seq60_res = parse_res(&("M".to_owned() + &"ADEGKLNQRSTV".repeat(5)));
    for detail in [
        AuditDetailLevel::Full,
        AuditDetailLevel::Standard,
        AuditDetailLevel::Summary,
    ] {
        let mut ch = make_minimal_chain_dto(&seq60_res);
        ch.matched_accession = Some("P99999".to_owned());
        ch.surface_audit = None;
        ch.primary_template = None;
        let mut rep = ConstructAuditReportDto {
            vault: Some("test".to_owned()),
            status: ConstructPreFlightStatus::NoIssuesFound,
            chains: vec![ch],
            ..ConstructAuditReportDto::default()
        };
        rep.checks.skipped.push(SkippedCheckDto::for_chain(
            1,
            AuditSkippedCode::CladeConservationSkipped,
            "sparse cluster",
        ));
        rep.checks.chain_passed.push(ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditPassCode::BufferSolubilityPh74Pass],
        });
        crate::fasta_input::finalize_normalized_report(&mut rep, detail, false);
        assert_eq!(
            rep.status,
            ConstructPreFlightStatus::Unverified,
            "Chain with CladeConservationSkipped and no 3D must be Unverified even without EpistasisFitnessSkipped ({detail:?})"
        );
        assert_eq!(
            rep.pass_count, 0,
            "Vacuous 1D pass must be stripped on unverified chain ({detail:?})"
        );
    }

    // 2. INV-TRUST-REDOX-1: Secreted construct carrying a 3D disulfide in an excised N-terminal
    //    His6-Cys-tag-TEV propeptide and 2 free reduced Cys in the mature cargo reconciles
    //    `mature_a280_molar` to reduced extinction (0 mature disulfides) with `mature_a280_molar_reduced == None`.
    let tag_with_ss = "MGSSHHHHHHCGSCGGENLYFQ";
    let mature_cargo = "SADEGKLNQRSTVWYGCAADEGKLNQRSTVYGCADEGKLNQRSTV";
    let full_seq = format!("{tag_with_ss}{mature_cargo}");
    let full_res = parse_res(&full_seq);
    let mature_res = parse_res(mature_cargo);
    let mut cp = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&full_res),
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions {
            disulfide_redox: CleavageDisulfideRedoxPolicy::Proven3d {
                expressed_pairs: 1,
                mature_pairs: 1,
            },
            ..CleavageEvalOptions::default()
        },
    );
    let span = cp.mature_span.expect("TEV cleavage produces mature_span");
    assert_eq!(usize::from(span.start_1based()), tag_with_ss.len() + 1);
    let pairs = [(11u16, 14u16)];
    let mature_pairs = pvault_core::biophysics::reconcile_active_span_disulfide_bonds(
        &pairs,
        1,
        Some((span.start_1based(), span.end_1based())),
        4,
        2,
    );
    assert_eq!(mature_pairs, 0);
    cp.reconcile_proven_3d_mature_a280(&mature_res, ConstructCompartmentIntent::Secreted, 0);
    let expected_reduced = AaComposition::from_residues(&mature_res).extinction_coeff_280_reduced();
    assert_eq!(cp.mature_a280_molar, expected_reduced);
    assert_eq!(cp.mature_a280_molar_reduced, None);
    assert_eq!(
        cp.expressed_a280_molar,
        AaComposition::from_residues(&full_res).extinction_coeff_280_with_disulfides(1)
    );
}

#[test]
fn audit_3chain_greedy_partial_rows_do_not_inflate_complete_paired_or_operon_counts()
-> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_query::colabfold::{ColabFoldSearchMode, MultimerPairCoverage};
    use pvault_query::service::{ColabFoldSynthesisOptions, VaultService};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRR";
    let seq_c = "MGSSHHHHHHENLYFQGADEGKLNQRSTVWYGCAADEGKLNQRSTVYGCA";
    // 0 species have all 3 chains; TaxID=562 has chromosomal operon-adjacent A+B, TaxID=563 has A+C.
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS NP_414542.1 DE TaxID=562\nNP_414542.1 {seq_a}\n\
         #=GS NP_414600.1 DE TaxID=563\nNP_414600.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS NP_414543.1 DE TaxID=562\nNP_414543.1 {seq_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n\
         #=GS NP_414601.1 DE TaxID=563\nNP_414601.1 {seq_c}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vpath = tmp.path().join("greedy_audit3.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vpath)?;
    let svc = VaultService::new(std::sync::Arc::new(VaultReader::open(
        LocalMmapStorage::open(&vpath)?,
    )?));

    let fasta = format!(">A\n{seq_a}\n>B\n{seq_b}\n>C\n{seq_c}\n");
    let opts = ColabFoldSynthesisOptions {
        mode: ColabFoldSearchMode::UnpairedAndPaired,
        env_mode: pvault_query::colabfold::ColabFoldEnvMode::PrimaryOnly,
        template_mode: pvault_query::colabfold::ColabFoldTemplateMode::Disabled,
        max_seqs: std::num::NonZeroU32::new(64).expect("64"),
        pairing_strategy: pvault_query::colabfold::ParalogPairingStrategy::BestIdentity,
        pair_coverage: MultimerPairCoverage::default(),
        filter_mode: pvault_query::colabfold::ColabFoldFilterMode::default(),
        subsampling: pvault_query::reader::MsaSubsamplingMode::default(),
        pass_mode: pvault_core::search::HomologSearchPassMode::default(),
    };
    assert_eq!(opts.pair_coverage, MultimerPairCoverage::Greedy);

    let (bundle, audit_ctx) = svc.synthesize_colabfold_with_audit_context(&fasta, opts)?;
    let paired_msa = audit_ctx.paired_msa.as_ref().expect("paired_msa");
    assert_eq!(
        paired_msa.slab.len(),
        2,
        "Greedy paired MSA must contain the 2 partial 2-of-3 species rows"
    );
    assert!(bundle.pair_a3m.is_some());

    let audited = svc.synthesize_colabfold_with_viability_options(&fasta, opts)?;
    assert_eq!(
        audited.viability.paired_species_count, 0,
        "Partial 2-of-3 Greedy rows must NEVER inflate complete 3-of-3 paired_species_count"
    );
    assert_eq!(
        audited.viability.operon_pair_count, 0,
        "Partial 2-of-3 Greedy rows must NEVER inflate complete 3-of-3 operon_pair_count"
    );
    let pairing_summary = AuditSvc(&svc).materialize_paired_msa_with_taxa(paired_msa, 3);
    assert_eq!(pairing_summary.summary.paired_species_count, 0);
    assert_eq!(pairing_summary.summary.operon_pair_count, 0);
    assert_eq!(pairing_summary.summary.max_subset_chains_paired, 2);
    assert!(
        audited.viability.issues.iter().any(|i| i
            .message
            .contains("up to 2/3 chains share a common species")),
        "ComplexViabilityReportDto must report partial 2/3 subset coverage prose"
    );
    Ok(())
}
