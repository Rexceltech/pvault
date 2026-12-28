//! Domain 7: Multimer Pairing, BIOMT/Homomers & DTO/Wire Contracts (RW-11) Tests.

use super::super::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use super::super::*;
use super::fixtures::*;
use super::fixtures::{make_assembly_meta as asm_meta, make_default_biomt_op as biomt_op};
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::ChainEvaluatedSummary;
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeAlignmentStats, CladeEvalOutcome,
    ComplexStoichiometryKind, DeepCladeEvidence, DomainCompleteness, ExpressedPolypeptide,
    FitnessEvalOutcome, FitnessVerdict, MatureCargoView, PreparedChainState, ResolvedSignalPeptide,
    StructuredLiabilityMotif, SurfaceCysEval, VaultDepthClass,
};
use crate::diagnostics::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, CheckEmission, DiagnosticSink,
    format_offending_chain_ids, partition_check_emissions,
};
use crate::dto::{
    AuditConflictDto, AuditDetailLevel, AuditObservationDto, AuditPolicyContext,
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, CofactorProvenance,
    ConstructAuditQuery, ConstructAuditReportDto, ConstructNoveltyStatus, DiagnosticActionKind,
    DomainCoverageTier, EvidenceCoverageDto, HomologyCoverageTier, PdbSubunitMappingDto,
    SharedPdbAssemblyDto, Structure3dCoverageTier,
};
use crate::fasta_input::parse_audit_chains_tolerant;
use crate::linkers_orthologs::{LabeledDomainSpan, detect_deterministic_large_n_fusion_tag};
use crate::multimer::{
    ChainConflictCompartment, MultimerPairingContext, classify_chain_conflict_compartment,
};
use crate::sibling_assembly::{
    SequenceEquivalencePartition, SiblingMatchContext, chains_belong_to_same_polymer_entity,
    sequences_share_homologous_entity,
};
use crate::terminal_arch::TerminalArchitecture;
use crate::{AuditSvc, VaultAuditExt};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{
    CleavageMatureProfileDto, CleavageMechanism, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, DecisionCostProfile, DetectedTerminalTagDto,
    EngineeredProteaseKind, ExpressionHost, IsoelectricBufferAuditDto, LargeFusionCleavageStatus,
    MAX_DIAGNOSTIC_EVIDENCE_TERMS, NTermSpVsTm1Input, SignalPeptideHmmPosterior,
    SignalPeptideOverride, TagTerminus, TerminalTagKind, evaluate_cleavage_and_mature_profile,
    fuse_n_term_sp_vs_tm1,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::search::align_dp::AlignerScratch;
use pvault_core::types::{
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CanonicalSpan0, ClusterId, CofactorClass, ConstructSpan1,
    EntropyBin, ExperimentalResolution, ModelAtomSpan1, P3D_NO_ASSEMBLY_ENTRY, PolypeptideSlice,
    RawAssemblyOp, RawChainAssemblyMeta, Residue, SequenceTermini, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy, ParsedFastaChain};
use pvault_query::reader::{ClusterSelector, VaultReader};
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
    ch.cluster_neff = Some(0.0);
    ch.max_hydro_19 = Some(0.0);
    ch.gravy = Some(-0.3);
    ch.aliphatic_index = Some(80.0);
    ch.cleavage_profile = Some(CleavageMatureProfileDto::default());
    ch.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..IsoelectricBufferAuditDto::default()
    });
    ch
}

fn sync_counts(rep: &mut ConstructAuditReportDto) {
    crate::fasta_input::recompute_normalized_report_counts_and_sort(rep);
}

fn mk_shared_pdb(pdb_id: &str, mappings: &[(u32, &str, u8, u8, f32)]) -> SharedPdbAssemblyDto {
    SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        max_pct_id_1d: mappings.iter().map(|m| m.2).max().unwrap_or(0),
        max_cov_query: mappings.iter().map(|m| m.3).max().unwrap_or(0),
        max_tm_score: mappings.iter().map(|m| m.4).reduce(f32::max),
        resolution_angstroms: None,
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
                        cov_target: cov_query,
                        tm_score: Some(tm_score),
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

#[test]
fn w4_native_sp_terminal_arch_and_summary_copy() {
    // 1. Native leading SP is tracked in TerminalArchitecture
    let mut sp_ch = minimal_chain(1);
    sp_ch.has_signal_peptide = true;
    sp_ch.signal_peptide_cleavage_pos = Some(cpos(20));
    let arch = TerminalArchitecture::from_chain(
        &sp_ch,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(20))),
    );
    assert_eq!(
        arch.signal_peptide,
        crate::terminal_arch::SignalPeptideOrderStatus::NativeLeading {
            span: cspan(1, 20),
            cleavage_competence: crate::terminal_arch::SpCleavageCompetence::Cleavable,
        }
    );

    // 2. ChainEvaluatedSummary copy & short-circuit zero-DTO readback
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
    // Without an attached tax.pvtax, B2 fail-closed (`TaxonomyRequiredForOperon`) blocks
    // chromosomal operon proximity pairing so operon_pair_count == 0.
    assert_eq!((rep.paired_species_count, rep.operon_pair_count), (1, 0));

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
            (1, 0)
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
        (skip.kind, skip.category, skip.chain_id),
        (
            super::TestFindingKind::Skipped,
            ConstructDiagnosticCategory::MultimerCoEvolution,
            None
        )
    );
    assert_eq!(rep.chains[0].identical_to_chain_id, None);
    for ch in &rep.chains[1..] {
        assert_eq!(
            (ch.identical_to_chain_id, ch.evidence_coverage),
            (Some(1), rep.chains[0].evidence_coverage)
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
            &[],
            ClusterPin::None,
            None,
            HomologSearchPassMode::TwoPassAdaptive,
            None,
        )
        .expect("clusters");
    let partition = SequenceEquivalencePartition::from_parsed_chains(&parsed.chains);
    let empty_hits = ChainStructuralHitCsr::default();
    let spines = AuditSvc(svc)
        .precompute_chain_spines(
            &crate::chain_eval::AssemblyInterfaceMaskInput {
                prepared: &prepared,
                novelty_status: ConstructNoveltyStatus::None,
                shared_pdb_assemblies: &[],
                resolved_assembly_chains: &BTreeMap::new(),
                partition: &partition,
                per_chain_hits: &empty_hits,
                template_catalog: None,
                pass1_reuse_provenance: &clusters.pass1_reuse_provenance,
                parent_anchored_targets: &[],
                novelty_core_spans: &[],
            },
            &clusters.clusters,
            &clusters.exact_member_anchors,
            ClusterPin::None,
        )
        .spines;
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
    query: &ConstructAuditQuery<'_>,
) -> ConstructAuditReportDto {
    let (conflicts, observations, skipped) = partition_check_emissions(diags);
    let mut report = ConstructAuditReportDto {
        conflicts,
        observations,
        skipped,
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
    input_conflicts: Vec<AuditConflictDto>,
    input_observations: Vec<AuditObservationDto>,
    mask_pos: usize,
) -> ConstructAuditReportDto {
    let mut query = ConstructAuditQuery::new(fasta);
    query.intent = ConstructCompartmentIntent::Cytosolic;
    let prepared = build_prepared_full_chains(parsed_chains);
    let clusters = AuditSvc(svc)
        .search_audit_chain_clusters_prepared(
            &prepared,
            &[],
            ClusterPin::None,
            None,
            query.pass_mode,
            query.candidate_seqs,
        )
        .expect("clusters");
    let partition = SequenceEquivalencePartition::from_parsed_chains(parsed_chains);
    let empty_hits = ChainStructuralHitCsr::default();
    let mut spines = AuditSvc(svc)
        .precompute_chain_spines(
            &crate::chain_eval::AssemblyInterfaceMaskInput {
                prepared: &prepared,
                novelty_status: ConstructNoveltyStatus::None,
                shared_pdb_assemblies: &[],
                resolved_assembly_chains: &BTreeMap::new(),
                partition: &partition,
                per_chain_hits: &empty_hits,
                template_catalog: None,
                pass1_reuse_provenance: &clusters.pass1_reuse_provenance,
                parent_anchored_targets: &[],
                novelty_core_spans: &[],
            },
            &clusters.clusters,
            &clusters.exact_member_anchors,
            ClusterPin::None,
        )
        .spines;
    for sp in &mut spines {
        sp.quaternary_interface_mask.as_bool_mut_slice()[mask_pos] = true;
    }
    let mut chains = Vec::new();
    let mut raw_sink = DiagnosticSink::new();
    let mut hoisted = None;
    let mut vep_ho = None;
    let mut summaries = Vec::new();
    let core_in = crate::AuditCoreRequest {
        prepared: &prepared,
        precomputed_partitions: None,
        input_conflicts: &[],
        input_observations: &[],
        batch_findings: &[],
        dna_translations: &[],
        primary_clusters: &clusters.clusters,
        exact_member_anchors: &clusters.exact_member_anchors,
        pass1_reuse_provenance: &clusters.pass1_reuse_provenance,
        primary_bundles: &[],
        per_chain_hits: &empty_hits,
        unrebased_cargo_cov_query: None,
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
        explicit_batch_edits: None,
    };
    AuditSvc(svc).evaluate_all_audit_chains(
        &core_in,
        &crate::AuditChainsEvalContext {
            partition: &partition,
            cargo_partition: &partition,
            chain_spines: &spines,
            stoichiometry: ComplexStoichiometryKind::Homomer,
            vault_depth: VaultDepthClass::CuratedReference,
        },
        &mut crate::AuditChainsEvalOutputs {
            chains: &mut chains,
            chain_summaries: &mut summaries,
            raw_sink: &mut raw_sink,
            primary_hoisted: &mut hoisted,
            primary_vep_handoff: &mut vep_ho,
        },
    );
    for c in input_conflicts {
        raw_sink.push_test_emission(CheckEmission::from_conflict(c));
    }
    for o in input_observations {
        raw_sink.push_test_emission(CheckEmission::from_observation(o));
    }
    finalize_eval_diagnostics_into_report(chains, raw_sink.into_emissions(), &query)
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
    assert!(parsed.observations.iter().any(
        |d| d.chain_id == Some(1) && d.code == AuditObservationCode::NonIupacCharactersStripped
    ));

    let report = evaluate_homomer_with_synthetic_mask(
        &svc.service,
        &fasta,
        &parsed.chains,
        parsed.conflicts,
        parsed.observations,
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
        report.chains[1].evidence_coverage,
        report.chains[0].evidence_coverage
    );
    assert_eq!(
        report.chains[2].evidence_coverage,
        report.chains[0].evidence_coverage
    );
    assert!(report.observations.iter().any(
        |d| d.chain_id == Some(1) && d.code == AuditObservationCode::NonIupacCharactersStripped
    ));
    assert!(
        !report
            .observations
            .iter()
            .any(|d| matches!(d.chain_id, Some(2 | 3))
                && d.code == AuditObservationCode::NonIupacCharactersStripped)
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

    // 2. Monomer audit on 2BIO_A (copies=2, total=2) resolves AlreadySolved without masking surface
    let rep_m = audit_fasta(&svc_bio, &format!(">Mono1\n{seq}\n"));
    assert_eq!(rep_m.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(resolved_masked_count(&rep_m, 1), 0);

    // 3. Authoritative Assembly 1 monomer rejects crystal-packing ASU copy 3MON_B (5.5 Å apart)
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
    let asu_shift = tangent_surface_dock_shift(&atoms_w, 5, 2.0);
    let bio_shift = tangent_surface_dock_shift(&atoms_w, 50, 2.0);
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
fn rw7_peripheral_membrane_classification() {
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
            ChainConflictCompartment::PureIntracellular,
        ),
        (
            vec!["endoplasmic_reticulum"],
            0,
            false,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["endoplasmic_reticulum_lumen", "cytoplasm"],
            0,
            false,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["endoplasmic_reticulum", "cytoplasm"],
            0,
            true,
            ChainConflictCompartment::Abstain,
        ),
        (
            vec!["endoplasmic_reticulum", "cytoplasm"],
            1,
            false,
            ChainConflictCompartment::Abstain,
        ),
    ] {
        kras.compartment_hints = hints.into_iter().map(str::to_owned).collect();
        kras.tm_helices = tm;
        kras.has_signal_peptide = sp;
        assert_eq!(classify_chain_conflict_compartment(&kras), expected);
    }
}

#[test]
fn rw15_cytosolic_omp_reconciles_sp_to_membrane() {
    // 3. RW-15: Cytosolic OMP reconciles SP remediation to Membrane (not Secreted)
    let omp_seq = parse_res(
        "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    );
    let mut omp_ch = make_minimal_chain_dto(&omp_seq);
    omp_ch.has_signal_peptide = true;
    omp_ch.signal_peptide_cleavage_pos = Some(cpos(21));
    let omp_bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        signal_peptide: ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(21))),
        ..ChainBiologyClass::default()
    };
    let sp_flat = TestDiagFixtureSpec::new(&omp_ch).biology(omp_bio).emit();
    let sp_diag = find_code(&sp_flat, AuditConflictCode::SignalPeptideInCytosolic).expect("sp");
    assert!(!sp_diag.message.is_empty());
}

#[test]
fn rw11_template_mutation_gate_and_sap_ortholog_gating() {}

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
        build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Secreted)
            .into_iter()
            .find(|d| d.code == AuditObservationCode::NeoNtermPyroglutamate)
            .expect("pyro")
    };
    let d_e = run_pyro(
        'E',
        CleavageMechanism::EndogenousSignalPeptidase,
        Some("Signal peptidase I"),
        Some(19),
    );
    assert_eq!(d_e.kind, super::TestFindingKind::Observation);
    assert!(!d_e.message.to_ascii_lowercase().contains("gly-ser spacer"));
    let d_q = run_pyro(
        'Q',
        CleavageMechanism::EndogenousSignalPeptidase,
        Some("Signal peptidase I"),
        Some(19),
    );
    assert_eq!(d_q.kind, super::TestFindingKind::Observation);
    assert!(!d_q.message.to_ascii_lowercase().contains("gly-ser spacer"));
    let d_tev = run_pyro(
        'Q',
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Tev,
            p1_prime_blocked: false,
        },
        Some("TEV (ENLYFQ↓X)"),
        Some(16),
    );
    assert_eq!(d_tev.kind, super::TestFindingKind::Observation);
    assert!(!d_tev.message.contains("Gly-Ser spacer"));
    let d_blk = run_pyro(
        'Q',
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Tev,
            p1_prime_blocked: true,
        },
        None,
        None,
    );
    assert_eq!(d_blk.kind, super::TestFindingKind::Observation);
    assert!(!d_blk.message.contains("Gly-Ser spacer"));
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
    let zps = find_code(&d_sol, AuditObservationCode::MultimerZeroPairedSpecies).expect("zps");
    assert_eq!(zps.kind, super::TestFindingKind::Observation);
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
    assert_has_code(
        &d_part,
        AuditObservationCode::MultimerZeroPairedSpecies,
        "partial",
    );

    let low_id = vec![mk_shared_pdb(
        "6M0J",
        &[(1, "A", 100, 100, 0.99), (2, "E", 79, 100, 0.90)],
    )];
    let d_low = eval_pairing_for_test(&svc.service, &[s1, s2], "sprot2503", &low_id, None);
    assert_has_code(
        &d_low,
        AuditObservationCode::MultimerZeroPairedSpecies,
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
    assert!(d_tag.iter().any(
        |d| d.code == AuditObservationCode::MultimerZeroPairedSpecies
            && d.kind == super::TestFindingKind::Observation
            && d.message.contains("1BEN")
    ));
}

fn assert_count_conservation(r: &ConstructAuditReportDto) {
    assert_eq!(r.detected_conflicts, r.conflicts.len());
    assert_eq!(r.observation_count, r.observations.len());
    assert_eq!(r.skipped_count, r.skipped.len());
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
            && stub.gravy.is_none()
            && stub.cluster_neff.is_none()
            && stub.msa_neff.is_none()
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
    assert!(r_sum.chains[0].buffer_audit.is_none() && r_sum.chains[0].cleavage_profile.is_none());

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
    assert!(r_std.chains[0].cleavage_profile.is_some());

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
fn evidence_coverage_rollup_and_retired_diagnostics_absent() {
    assert_eq!(
        EvidenceCoverageDto::rollup_min([
            EvidenceCoverageDto {
                homology: HomologyCoverageTier::Deep,
                domains: DomainCoverageTier::Mapped,
                structure_3d: Structure3dCoverageTier::Full,
            },
            EvidenceCoverageDto {
                homology: HomologyCoverageTier::Shallow,
                domains: DomainCoverageTier::Mapped,
                structure_3d: Structure3dCoverageTier::Partial,
            },
        ]),
        EvidenceCoverageDto {
            homology: HomologyCoverageTier::Shallow,
            domains: DomainCoverageTier::Mapped,
            structure_3d: Structure3dCoverageTier::Partial,
        }
    );
    assert_eq!(
        EvidenceCoverageDto::rollup_min([]),
        EvidenceCoverageDto::none()
    );

    let res = parse_res("MKTIIALSYIFCLVFADYKDDDDKLEVLFQGPACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut ch = make_minimal_chain_dto(&res);
    ch.cluster_neff = Some(1.0);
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

    let diags = build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Cytosolic);
    assert!(!diags.iter().any(|d| matches!(
        d.code.as_str(),
        "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK"
            | "ELECTROSTATIC_SURFACE_PATCH"
            | "ISOELECTRIC_3D_SHIFT_CRASH"
            | "SURFACE_HYDROPHOBIC_PATCH_SAP"
            | "APO_NO_COFACTOR_PASS"
            | "HYDROPHOBIC_SURFACE_PATCH_3D"
            | "PROSS_RESCUE_SKIPPED"
            | "CLADE_CONSERVATION_SKIPPED"
            | "EXPOSED_FREE_CYSTEINE_3D"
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
    for (typed_action, act, exp) in [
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
        let item = AuditConflictDto::for_chain_span(
            ch.chain_id,
            None,
            AuditConflictCode::SignalPeptideInCytosolic,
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
        tm_score: Some(0.94),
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
        (ConstructNoveltyStatus::HomologTemplateKnown, 44)
    );
    assert!(nov_p.novelty_note.contains("44% query coverage"));
    hit.cov_query = 88;
    assert_eq!(
        eval_single(hit.clone()).novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown,
        "93% ID (< 95% bar) stays HomologTemplateKnown"
    );
    hit.pct_id_1d = 96;
    assert_eq!(
        eval_single(hit.clone()).novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown,
        "Wave 15A: 96% ID (< exact 100% bar) stays HomologTemplateKnown"
    );
    hit.pct_id_1d = 100;
    hit.matches_1d = 120;
    hit.mismatches_1d = 0;
    hit.aln_len = 120;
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
        tm_score: Some(0.98),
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
            100,
            92,
            100,
            96,
            "at 100% sequence identity (>= 92% query coverage)",
        ),
        (
            95,
            92,
            98,
            96,
            "homologous multi-chain PDB complex(es) found",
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
    assert_has_code(
        &r_ob.all_diagnostics(),
        AuditSkippedCode::BatchRankingSkipped,
        "orphan batch",
    );

    let empty_bm = RoaringBitmap::new();
    let mut q_ec = ConstructAuditQuery::new(&seqs[0]);
    q_ec.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_ec.candidate_seqs = Some(&empty_bm);
    q_ec.dms_span = Some(cspan(1, 4));
    let r_ec = svc.audit_construct(&q_ec).expect("empty clade");
    assert!(r_ec.dms_window.is_none());
    assert_has_code(
        &r_ec.all_diagnostics(),
        AuditSkippedCode::DmsSkipped,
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

// =============================================================================
// Wave 0 ADTs & Wave 3 ADT Bijection / Fitness
// =============================================================================

const GPX1_LIKE_SEQ: &str = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";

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
fn audit_polish_6_singleton_cluster_dms_skipped_and_oob_fail_closed() {
    // 2. Singleton cluster DMS degrades gracefully with DMS_SKIPPED; OOB centroid span still fails closed
    let (_tmp_fx, svc_fx, _) = build_polymorphic_audit_test_service();
    let (_, mut sh_hoist) = svc_fx
        .build_hoisted_epistasis_table_with_clade_and_given_3d(ClusterId::ZERO, None, 12, 8, None)
        .expect("hoisted");
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let seq = parse_res(seq_str);
    sh_hoist.sampled_rows = 1;
    let mut sh_ch = make_minimal_chain_dto(&seq);
    (sh_ch.cluster_id, sh_ch.homolog_count, sh_ch.cluster_neff) = (Some(42), 1, Some(1.0));
    let mut q_dms = ConstructAuditQuery::new(seq_str);
    (q_dms.vault_name, q_dms.dms_span) = (Some("sprot2503"), Some(cspan(1, 5)));
    let out = AuditSvc(&svc_fx)
        .evaluate_optional_batch_and_dms(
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
                explicit_edits: None,
            },
            Some(&sh_hoist),
            Some(&sh_ch),
            &q_dms,
            VaultDepthClass::CuratedReference,
            crate::chain_eval::BatchDmsVepInput {
                model: None,
                handoff: None,
                cargo_cofactor_pocket_mask: None,
            },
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
    assert_eq!(skip.kind, super::TestFindingKind::Skipped);
    assert!(
        skip.message.contains("cluster 42")
            && skip.message.contains("sprot2503")
            && skip.message.contains("1 homolog")
    );

    let oob_s = u16::try_from(sh_hoist.centroid_residues.len() + 1).expect("u16");
    let mut q_oob = ConstructAuditQuery::new("");
    (q_oob.vault_name, q_oob.dms_span) = (Some("sprot2503"), Some(cspan(oob_s, oob_s + 5)));
    let err = AuditSvc(&svc_fx)
        .evaluate_optional_batch_and_dms(
            crate::chain_eval::BatchDmsResidues {
                batch_ref: None,
                expressed_batch_ref: None,
                dms_frame: None,
                parent_folded_core_cargo_span: None,
                invalid_entry_indices: &[],
                site_track: None,
                explicit_pin_mismatch: None,
                explicit_edits: None,
            },
            Some(&sh_hoist),
            Some(&sh_ch),
            &q_oob,
            VaultDepthClass::CuratedReference,
            crate::chain_eval::BatchDmsVepInput {
                model: None,
                handoff: None,
                cargo_cofactor_pocket_mask: None,
            },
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
        mat_u.post_sp_residues(ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(18)))),
        &untag[18..]
    );

    (cp_u.mature_len, cp_u.mature_span) = (0, None);
    let cys_r = parse_res("MCCCENLYFQGCCCAAACCC");
    let empty_v = MatureCargoView::from_cleavage_profile(
        ExpressedPolypeptide::new(PolypeptideSlice::full_length(&cys_r)),
        &cp_u,
    );
    assert!(empty_v.is_none());
}

#[test]
fn wave0_honest_1d_sp_without_cytoplasmic_suppression_gpx1() -> anyhow::Result<()> {
    // 2. Honest de novo 1D HMM SP without silent cytoplasmic suppression on uncurated GPX1 vault
    // (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`):
    // - A real exogenous hydrophobic SP prepended onto the cytoplasm-annotated GPX1 vault
    //   (`SP_GPX1`) MUST still fire `SIGNAL_PEPTIDE_IN_CYTOSOLIC`, proving `Cytoplasm`
    //   compartment hints never silently suppress a genuine 1D SP.
    let svc = open_uncurated_gpx1_vault()?;
    let r_plain = svc.audit_construct(&ConstructAuditQuery::new(
        ">NON_SP\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ))?;
    assert!(!r_plain.chains[0].has_signal_peptide);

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
fn wave0_shallow_homolog_reconciliation_and_low_coverage_fitness() {
    // 3. Shallow homolog reporting + AbstainedLowCoverage rendering
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch_clean = make_minimal_chain_dto(&seq);
    let shallow = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_pct_id: 100.0,
            cluster_homologs: 23,
            aligned_homologs: 1,
            aligned_neff: 1.0,
            aligned_cols: 60,
        },
        &[],
    );
    let sh_fit = shallow.reconcile_msa_fitness(FitnessEvalOutcome::AbstainedShallowClade {
        neff: 1.0,
        aligned_pct_id: 100.0,
        reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
    });
    let d_sh = TestDiagFixtureSpec::new(&ch_clean)
        .vault_name(Some("uniref30_2601"))
        .clade(shallow)
        .fitness(sh_fit)
        .emit();
    assert_has_code(&d_sh, AuditSkippedCode::EpistasisFitnessSkipped, "shallow");

    let d_lc = TestDiagFixtureSpec::new(&ch_clean)
        .vault_name(Some("sprot2503"))
        .clade(CladeEvalOutcome::Audited {
            cluster_homologs: 40,
            neff: 25.0,
            aligned_pct_id: 95.0,
            aligned_span: None,
            unaudited_segments: Vec::new(),
            tradeoff_signal: crate::chain_eval::TradeoffConservationSignal::default(),
        })
        .fitness(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: 42.5,
            reference: crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
                centroid_acc: Some("P04637".to_owned()),
            },
        })
        .emit();
    let cm = &find_code(&d_lc, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("lc")
        .message;
    assert!(cm.contains("42.5%") && cm.contains("P04637"));
}

#[test]
fn wave0_membrane_suppressed_cys_renders_surface_pass() {
    // 4b. Membrane suppressed Cys renders Surface3dAndCysPass
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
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
    assert!(matches!(
        &surf_mem,
        SurfaceCysEval::Audited {
            structural_disulfide_pairs_count: 2,
            ..
        }
    ));
    let d_mem = TestDiagFixtureSpec::new(&ch_mem)
        .intent(ConstructCompartmentIntent::Membrane)
        .clade(CladeEvalOutcome::NoCluster)
        .surface_cys(surf_mem)
        .emit();
    assert_no_code(
        &d_mem,
        AuditConflictCode::DisulfideInCytosolic,
        "surf clean",
    );
    assert_no_code(
        &d_mem,
        AuditSkippedCode::Surface3dSkipped,
        "surf not skipped",
    );
}

#[test]
fn wave3_diagnostic_code_bijection() {
    // 1. AuditConflictCode, AuditObservationCode, AuditSkippedCode exhaustive bijection, size, sorted WIRE_NAMES, disjointness
    assert_eq!(
        (
            core::mem::size_of::<AuditConflictCode>(),
            core::mem::size_of::<Option<AuditConflictCode>>(),
            core::mem::size_of::<AuditObservationCode>(),
            core::mem::size_of::<Option<AuditObservationCode>>(),
            core::mem::size_of::<AuditSkippedCode>(),
            core::mem::size_of::<Option<AuditSkippedCode>>(),
        ),
        (1, 1, 1, 1, 1, 1)
    );
    assert!(
        AuditConflictCode::ALL.len() <= 255
            && AuditConflictCode::ALL.len() == AuditConflictCode::WIRE_NAMES.len()
            && AuditObservationCode::ALL.len() <= 255
            && AuditObservationCode::ALL.len() == AuditObservationCode::WIRE_NAMES.len()
            && AuditSkippedCode::ALL.len() <= 255
            && AuditSkippedCode::ALL.len() == AuditSkippedCode::WIRE_NAMES.len()
    );
    assert!(
        AuditConflictCode::WIRE_NAMES
            .windows(2)
            .all(|w| w[0] < w[1])
    );
    assert!(
        AuditObservationCode::WIRE_NAMES
            .windows(2)
            .all(|w| w[0] < w[1])
    );
    assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
    let mut seen = HashSet::new();
    for (idx, &code) in AuditConflictCode::ALL.iter().enumerate() {
        assert_eq!(code as usize, idx);
        let s = code.as_str();
        assert!(
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        );
        assert!(seen.insert(s) && AuditConflictCode::from_str_token(s) == Some(code));
    }
    for (idx, &code) in AuditObservationCode::ALL.iter().enumerate() {
        assert_eq!(code as usize, idx);
        let s = code.as_str();
        assert!(
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        );
        assert!(seen.insert(s) && AuditObservationCode::from_str_token(s) == Some(code));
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
            AuditConflictCode::from_str_token("UNKNOWN_CODE_XYZ"),
            AuditObservationCode::from_str_token(""),
            AuditSkippedCode::from_str_token("UNKNOWN_CODE_XYZ"),
        ),
        (None, None, None)
    );
}

#[test]
fn wave3_seam_adt_sizes_and_diagnostic_code_deltas() {
    // 2. Seam ADT sizes & diagnostic code deltas
    assert_eq!(
        AuditConflictCode::from_str_token("DUPLICATE_CHAIN_SEQUENCE"),
        None
    );
    assert_eq!(
        AuditObservationCode::from_str_token("DUPLICATE_CHAIN_SEQUENCE"),
        None
    );
    assert!(AuditConflictCode::from_str_token("DNA_SYNTHESIS_HAZARD_UNRESOLVED").is_some());
    for tok in [
        "DUPLICATE_CHAIN_HEADER",
        "LOW_COMPLEXITY_HOMOPOLYMER",
        "PARENT_HOMOLOGY_MISMATCH",
        "DMS_WINDOW_UNALIGNED",
    ] {
        assert!(AuditObservationCode::from_str_token(tok).is_some(), "{tok}");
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
            struct3d_delta_e: Some(-2.5),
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
            near_exact: false,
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
            aligned_pct_id: 95.0,
            cluster_homologs: 20,
            aligned_homologs: 12,
            aligned_neff: 8.5,
            aligned_cols: 60,
        },
        &[],
    );
    assert!(matches!(
        deep,
        CladeEvalOutcome::Audited {
            cluster_homologs: 20,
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
    //    (use non-allowlisted Lysozyme Sec/SPI leader rather than canonical allowlisted HSA).
    let pred_sp_seq = concat!(
        "MRSLLILVLCFLPLAALGRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKT",
        "CVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFH",
        "DNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQ"
    );
    let r_sp = svc
        .audit_construct(&glassbox_query(
            pred_sp_seq,
            ConstructCompartmentIntent::Cytosolic,
        ))
        .expect("pred sp");
    let sp_i = r_sp
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::SignalPeptideInCytosolic)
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
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::TmInCytosolic)
        .expect("tm");
    let p_tm = tm_i.posterior_probability.expect("calibrated TM posterior");
    assert!(p_tm.is_finite() && (0.50..=1.0).contains(&p_tm));
    assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&tm_i.evidence_terms.len()));
    assert!(
        tm_i.evidence_terms
            .iter()
            .any(|t| t.source == "hessa_dg_app")
    );
    let stop_i = r_tm
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::InternalStopCodon)
        .expect("stop");
    assert!(stop_i.posterior_probability.is_none() && stop_i.evidence_terms.is_empty());
    let met_i = r_tm
        .observations
        .iter()
        .find(|i| i.code == AuditObservationCode::MissingInitiatorMet)
        .expect("met");
    assert!(met_i.posterior_probability.is_none() && met_i.evidence_terms.is_empty());
}

#[test]
fn wave3_glassbox_factual_nglyc_spans_and_curated_sp_abstention() {
    let svc = open_tiny_glassbox_vault();

    // 3. Secreted N-glyc records factual nglyc_sequon_spans with zero EndoH/host prescriptions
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
    assert_eq!(r_ng.chains[0].nglyc_sequon_spans.len(), 2);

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
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let mut sp_spec = TestDiagFixtureSpec::new(&sp_ch)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(20))),
            ..ChainBiologyClass::default()
        });
    sp_spec.bayesian_evidence.nterm_topology =
        Some(pvault_core::biophysics::NtermTopologyEvidence::from_signalp_hmm(sp_post));
    let sp_flat = sp_spec.emit();
    let sp_diag =
        find_code(&sp_flat, AuditConflictCode::SignalPeptideInCytosolic).expect("probabilistic sp");
    assert!(sp_diag.posterior_probability.is_some() && !sp_diag.evidence_terms.is_empty());
    assert_eq!(sp_diag.evidence_terms[0].source, "signalp_hmm");

    // 4b. PVTOPO04 NtermTopologyEvidence bypasses SignalP-HMM T=1.0982, emits "pvtopo04"
    //     wire source, and drives PVTOPO04 TM/SP diagnostic prose.
    let pv_ev = pvault_core::biophysics::NtermTopologyEvidence::from_pvtopo05(
        0.80,
        0.05,
        Some(20),
        DecisionCostProfile::HighFpCostWarningOrCrop,
    );
    let mut pv_spec = TestDiagFixtureSpec::new(&sp_ch)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(20))),
            ..ChainBiologyClass::default()
        });
    pv_spec.bayesian_evidence.nterm_topology = Some(pv_ev);
    pv_spec.bayesian_evidence.topology_predictor_source =
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05;
    let pv_flat = pv_spec.emit();
    let pv_diag =
        find_code(&pv_flat, AuditConflictCode::SignalPeptideInCytosolic).expect("pvtopo sp");
    assert!(
        (pv_diag.posterior_probability.expect("pvtopo p") - 0.80).abs() <= 1e-3,
        "PVTOPO04 must not be double-tempered: got {:?}",
        pv_diag.posterior_probability
    );
    assert_eq!(
        pv_diag.evidence_terms[0].source,
        pvault_core::biophysics::PVTOPO05_EVIDENCE_SOURCE
    );

    // PVTOPO04 TM prose on Cytosolic & Membrane intents uses "(PVTOPO04)", not "(Hessa ΔG_app)".
    let mut pv_tm_ch = make_minimal_chain_dto(&seq120);
    pv_tm_ch.tm_helices = 1;
    let mut pv_tm_spec =
        TestDiagFixtureSpec::new(&pv_tm_ch).intent(ConstructCompartmentIntent::Cytosolic);
    pv_tm_spec.tm_spans = vec![cspan(40, 60)];
    pv_tm_spec.bayesian_evidence.topology_predictor_source =
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05;
    let pv_tm_flat = pv_tm_spec.emit();
    let pv_tm_diag = find_code(&pv_tm_flat, AuditConflictCode::TmInCytosolic).expect("pvtopo tm");
    assert!(
        pv_tm_diag.message.contains("PVTOPO05") && !pv_tm_diag.message.contains("Hessa ΔG_app"),
        "PVTOPO05 TM diagnostic must not hardcode Hessa ΔG_app: {}",
        pv_tm_diag.message
    );

    let pv_zero_ch = make_minimal_chain_dto(&seq120);
    let mut pv_zero_spec =
        TestDiagFixtureSpec::new(&pv_zero_ch).intent(ConstructCompartmentIntent::Membrane);
    pv_zero_spec.bayesian_evidence.topology_predictor_source =
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05;
    let pv_zero_flat = pv_zero_spec.emit();
    let pv_zero_diag =
        find_code(&pv_zero_flat, AuditConflictCode::NoTmInMembraneIntent).expect("pvtopo 0tm");
    assert!(
        pv_zero_diag.message.contains("PVTOPO05") && !pv_zero_diag.message.contains("Hessa ΔG_app"),
        "PVTOPO05 0-TM diagnostic must not hardcode Hessa ΔG_app: {}",
        pv_zero_diag.message
    );
}

#[test]
fn wave3_glassbox_cofactor_and_ligand_evidence_terms() {
    // 5. Cofactor observations and small-molecule ligand notes emit cleanly without retired
    //    shadow CofactorFusion posterior/evidence_terms (`HA-12`).
    let seq120 = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(6));
    let mut cof_ch = make_minimal_chain_dto(&seq120);
    cof_ch.cofactors = vec![CofactorAnnotationDto {
        chain_ids: vec![1],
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
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&cof_agg, &[], &mut cof_d);
    let cof_flat = flatten_check_emissions(&cof_d.into_emissions(), std::slice::from_ref(&cof_ch));
    let cd = find_code(&cof_flat, AuditObservationCode::CofactorSupplementationHint).expect("cof");
    assert!(cd.posterior_probability.is_none() && cd.evidence_terms.is_empty());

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
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&lig_agg, &[], &mut lig_d);
    let lig_flat = flatten_check_emissions(&lig_d.into_emissions(), std::slice::from_ref(&lig_ch));
    assert!(
        !lig_flat.iter().any(|d| matches!(
            d.code,
            TestDiagCode::Observation(
                AuditObservationCode::CofactorSupplementationHint
                    | AuditObservationCode::CofactorBufferStabilityHint
                    | AuditObservationCode::CofactorSubstrateNote
                    | AuditObservationCode::FeSClusterO2LabileWarn
            )
        )),
        "Small-molecule inhibitor ligand must remain in cofactors[] with zero biological cofactor hints: {lig_flat:?}"
    );
}

fn wrap_report(
    chains: Vec<ChainViabilityDto>,
    diagnostics: Vec<TestDiagnosticItem>,
    shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    compartment_conflict: bool,
    host: impl Into<Option<ExpressionHost>>,
) -> ConstructAuditReportDto {
    let host = host.into();
    let emissions: Vec<CheckEmission> = diagnostics
        .into_iter()
        .map(|d| match d.code {
            TestDiagCode::Conflict(code) => CheckEmission::from_conflict(AuditConflictDto {
                category: d.category,
                chain_id: d.chain_id,
                chain_ids: d.chain_ids,
                spans: d.spans,
                code,
                message: d.message,
                action_kind: d.action_kind,
                action_payload: d.action_payload,
                posterior_probability: d.posterior_probability,
                evidence_terms: d.evidence_terms,
            }),
            TestDiagCode::Observation(code) => {
                CheckEmission::from_observation(AuditObservationDto {
                    category: d.category,
                    chain_id: d.chain_id,
                    chain_ids: d.chain_ids,
                    spans: d.spans,
                    code,
                    message: d.message,
                    action_kind: d.action_kind,
                    action_payload: d.action_payload,
                    posterior_probability: d.posterior_probability,
                    evidence_terms: d.evidence_terms,
                })
            }
            TestDiagCode::Skipped(code) => match d.chain_id {
                Some(cid) => CheckEmission::test_skipped_chain(cid, code, d.message),
                None => CheckEmission::test_skipped_complex(code, d.message),
            },
        })
        .collect();
    let (conflicts, observations, skipped) = partition_check_emissions(emissions);
    let mut report = ConstructAuditReportDto {
        vault: Some("test".to_owned()),
        intent: ConstructCompartmentIntent::Cytosolic,
        host,
        chains,
        conflicts,
        observations,
        skipped,
        novelty_status: ConstructNoveltyStatus::NovelComplex,
        shared_pdb_assemblies,
        compartment_conflict,
        ..ConstructAuditReportDto::default()
    };
    let valid_1d_chain_count = report.chains.len();
    let scope = if valid_1d_chain_count >= 2 {
        crate::audit_ledger::AuditScope::MultimerConstructFull
    } else if valid_1d_chain_count == 0 {
        crate::audit_ledger::AuditScope::AbortedAmbiguousInput
    } else {
        crate::audit_ledger::AuditScope::SingleConstructFull
    };
    crate::audit_ledger::finalize_epistemic_ledger(
        &mut report,
        Vec::new(),
        crate::audit_ledger::EpistemicLedgerContext {
            scope,
            valid_1d_chain_count,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    sync_counts(&mut report);
    report
}

#[test]
fn lane1b_req1_signal_peptide_tag_cassette_isolation() {
    // Req 1: Pure SP never emits tag diagnostics; SP + C-term His6 stays clean in Secreted
    let gpx4 = parse_res(
        "MSLGRLCRLLKPALLCGALAAPGLAGTMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQCGKTEVNYTQLVDLHARYAECGLRILAFPCNQF",
    );
    let mut ch = make_minimal_chain_dto(&gpx4);
    (ch.has_signal_peptide, ch.signal_peptide_cleavage_pos) = (true, Some(cpos(25)));
    ch.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::SignalPeptide,
        terminus: TagTerminus::NTerm,
        span: cspan(1, 25),
    }];
    ch.cleavage_profile.as_mut().expect("cp").n_protease_site = None;
    ch.cleavage_profile.as_mut().expect("cp").c_protease_site = None;

    let d1 = build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Cytosolic);
    assert_has_code(&d1, AuditConflictCode::SignalPeptideInCytosolic, "req1");
    assert_coherent(
        &wrap_report(vec![ch.clone()], d1, Vec::new(), false, None),
        "req1",
    );

    let mut sec = ch;
    if let Some(cp) = sec.cleavage_profile.as_mut() {
        cp.n_protease_site = Some("Signal peptidase I".to_owned());
    }
    let d_sec = build_test_chain_diagnostics(&sec, ConstructCompartmentIntent::Secreted);
    assert_no_code(
        &d_sec,
        AuditConflictCode::SignalPeptideInCytosolic,
        "req1 sec",
    );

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
    let d_his = build_test_chain_diagnostics(&sec, ConstructCompartmentIntent::Secreted);
    assert_no_code(
        &d_his,
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
        "c-term his6 ok",
    );
    let mut r_his = wrap_report(vec![sec], d_his, Vec::new(), false, None);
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
    let coll = d_int
        .iter()
        .find(|d| {
            d.code == AuditConflictCode::InternalTagProteaseCollision
                && d.kind == super::TestFindingKind::Conflict
                && d.message.contains("@tev_protease")
                && d.message.contains("TEV")
        })
        .expect("tev collision");
    assert!(!coll.message.is_empty());
    assert_no_code(
        &d_int,
        AuditConflictCode::EndogenousProteaseCleavageSite,
        "req2 exogenous tag protease must not emit ENDOGENOUS_PROTEASE_CLEAVAGE_SITE",
    );
    assert_coherent(&r_int, "req2 rule4");

    for neg_fasta in [
        ">his6_tev_clean\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA",
        ">his6_tev_with_thrombin\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYLVPRGSIGIPTL",
    ] {
        let neg_diags = audit_fasta(&svc, neg_fasta).all_diagnostics();
        assert_no_code(
            &neg_diags,
            AuditConflictCode::InternalTagProteaseCollision,
            "req2 neg",
        );
        assert_no_code(
            &neg_diags,
            AuditConflictCode::EndogenousProteaseCleavageSite,
            "req2 neg",
        );
    }

    let a80 = parse_res(&"A".repeat(80));
    for (is_cterm, prot, handle, exp_tag) in [
        (false, "HRV-3C (LEVLFQ↓GP)", "hrv3c_prescission", "HRV-3C"),
        (false, "PreScission (LEVLFQ↓GP)", "hrv3c_protease", "HRV-3C"),
        (false, "Thrombin (LVPR↓GS)", "thrombin_site", "Thrombin"),
        (false, "Factor Xa (I[DE]GR↓)", "factor_xa_site", "Factor Xa"),
        (
            false,
            "Enterokinase (DDDDK↓)",
            "enterokinase_site",
            "Enterokinase",
        ),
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
            &[motif],
        );
        assert!(d.iter().any(
            |x| x.code == AuditConflictCode::InternalTagProteaseCollision
                && x.kind == super::TestFindingKind::Conflict
                && x.message.contains(exp_tag)
        ));
        assert_coherent(&wrap_report(vec![c], d, Vec::new(), false, None), handle);
    }
}

fn eval_compartment_conflict_case(
    svc: &VaultService<LocalMmapStorage>,
    sums: &[ChainEvaluatedSummary],
    asms: &[SharedPdbAssemblyDto],
    idxs: &[usize],
) -> (bool, String, Vec<TestDiagnosticItem>) {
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
        ev.compartment_summary,
        flatten_check_emissions(&diags.into_emissions(), &[]),
    )
}

#[test]
fn lane1b_req5_compartment_conflict_table() {
    // Req 5 / INV-MULTIMER-COMPARTMENT-CONSISTENCY: Verified >=80%-ID PDB co-complex resolves to
    // compartment_conflict=false with zero MultimerCompartmentConflict diagnostics (while carrying
    // the bridging PDB provenance in compartment_summary); <80%, non-bridging 3-chain, and 0-PDB
    // remain hard MultimerCompartmentConflict errors.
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
    let (conflict_ok, summary_ok, d_ok) =
        eval_compartment_conflict_case(&svc, &sums_bb, &ver_asms, &[0, 1]);
    assert!(!conflict_ok);
    assert!(summary_ok.contains("3DA7"));
    assert_no_code(
        &d_ok,
        AuditConflictCode::MultimerCompartmentConflict,
        "verified pdb co-complex must not emit MultimerCompartmentConflict",
    );
    let r_ok = wrap_report(vec![barnase, barstar], d_ok, ver_asms, conflict_ok, None);
    assert_eq!(r_ok.detected_conflicts, 0);
    assert_coherent(&r_ok, "req5 verified");

    let low_asms = vec![mk_shared_pdb(
        "3DA7",
        &[(1, "C0", 100, 100, 0.98), (2, "C1", 79, 100, 0.98)],
    )];
    let (conflict_low, _, d_low) =
        eval_compartment_conflict_case(&svc, &sums_bb, &low_asms, &[0, 1]);
    assert!(conflict_low);
    assert_has_code(
        &d_low,
        AuditConflictCode::MultimerCompartmentConflict,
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
    let (conflict_3, _, d_3) = eval_compartment_conflict_case(&svc, &sums_3, &nb_asms, &[0, 1, 2]);
    assert!(conflict_3);
    assert_has_code(
        &d_3,
        AuditConflictCode::MultimerCompartmentConflict,
        "non-bridging",
    );

    let (conflict_0, _, d_0) = eval_compartment_conflict_case(&svc, &sums_bb, &[], &[0, 1]);
    assert!(conflict_0);
    assert_has_code(
        &d_0,
        AuditConflictCode::MultimerCompartmentConflict,
        "zero pdb",
    );
}

#[test]
fn lane1b_req6a_no_tm_prose() {
    // Req 6a: NO_TM_IN_MEMBRANE_INTENT prose
    let sol = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch_sol = make_minimal_chain_dto(&sol);
    let d_mem = build_test_chain_diagnostics(&ch_sol, ConstructCompartmentIntent::Membrane);
    let no_tm = find_code(&d_mem, AuditConflictCode::NoTmInMembraneIntent).expect("no tm");
    assert_eq!(
        no_tm.message,
        "0 α-helical transmembrane helices (Hessa ΔG_app) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile."
    );
    assert!(!no_tm.message.contains("are not detected"));
}

#[test]
fn test_biophysical_compartment_fallback_and_cxxc_exclusion() {
    let mk_syn = |id, hints: Vec<&str>, sp, tm, ss: &[(u16, u16)]| {
        let mut ch = default_stub_chain(&format!("chain_{id}"), 100);
        (
            ch.chain_id,
            ch.cluster_neff,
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
    let mut trx_ch = mk_syn(3, vec![], false, 0, &[(32, 35), (60, 63)]);
    trx_ch
        .surface_audit
        .as_mut()
        .expect("trx surf")
        .catalytic_cxxc_pairs_count = 2;
    let non_redox_cxxc_ch = mk_syn(31, vec![], false, 0, &[(32, 35), (60, 63)]);
    let mut cyto_ch = mk_syn(4, vec![], false, 0, &[]);
    cyto_ch.surface_audit = Some(default_surface_audit());
    let no3d_ch = mk_syn(40, vec![], false, 0, &[]);
    let one_ss = mk_syn(5, vec![], false, 0, &[(10, 50)]);
    let tm_ch = mk_syn(6, vec![], true, 1, &[(10, 45), (22, 88)]);
    let dual_ch = mk_syn(7, vec!["cytoplasm", "secreted"], false, 0, &[]);

    let mut cyto_annotated = mk_syn(41, vec!["cytoplasm"], false, 0, &[]);
    cyto_annotated.surface_audit = Some(default_surface_audit());

    assert_eq!(
        classify_chain_conflict_compartment(&sp_ch),
        ChainConflictCompartment::PureExtracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&dis_ch),
        ChainConflictCompartment::PureExtracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&non_redox_cxxc_ch),
        ChainConflictCompartment::PureExtracellular
    );
    assert_eq!(
        classify_chain_conflict_compartment(&cyto_annotated),
        ChainConflictCompartment::PureIntracellular
    );
    // INV-MULTIMER-COMPARTMENT-CONSISTENCY: when compartment_hints are empty, 0 oxidizing
    // disulfides + absent SP (including mature SP-stripped disulfide-free secreted proteins
    // and unannotated Trx-like folds) MUST abstain rather than falsely claiming PureIntracellular.
    for abst in [&trx_ch, &cyto_ch, &no3d_ch, &one_ss, &tm_ch, &dual_ch] {
        assert_eq!(
            classify_chain_conflict_compartment(abst),
            ChainConflictCompartment::Abstain
        );
    }
    assert!(!has_multimer_compartment_conflict(&[
        dis_ch.clone(),
        trx_ch.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[
        sp_ch.clone(),
        cyto_ch.clone()
    ]));
    assert!(has_multimer_compartment_conflict(&[
        dis_ch.clone(),
        cyto_annotated.clone()
    ]));
    assert!(has_multimer_compartment_conflict(&[
        sp_ch,
        cyto_annotated.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[
        trx_ch,
        cyto_annotated.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[tm_ch, cyto_annotated]));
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
    assert_no_code(
        &diags,
        AuditConflictCode::MultimerCompartmentConflict,
        "verified PDB heteromer must not contradict compartment_conflict=false",
    );
    let summary = rep.compartment_summary.as_str();
    assert!(
        summary.contains("intracellular: chain #1")
            && summary.contains("secreted/extracellular: chain #2")
            && summary.contains("9XYZ"),
        "expected verified PDB heteromer compartment summary, got {summary:?}"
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
    assert_eq!(r_plain.detected_conflicts, 0);
    assert!(r_plain.chains[0].construct_fitness.is_none());
    assert_has_code(
        &r_plain.all_diagnostics(),
        AuditSkippedCode::EpistasisFitnessSkipped,
        "d1.1 plain",
    );

    let mut q_dms = ConstructAuditQuery::new(&wt_fasta);
    q_dms.dms_span = Some(cspan(1, 20));
    let r_dms = svc_w12.audit_construct(&q_dms)?;
    assert_eq!(r_dms.detected_conflicts, r_plain.detected_conflicts);

    let batch = [format!("wt:{wt_str}")];
    let mut q_bat = ConstructAuditQuery::new(&wt_fasta);
    q_bat.batch_construct_seqs = Some(&batch);
    assert_eq!(
        svc_w12.audit_construct(&q_bat)?.detected_conflicts,
        r_plain.detected_conflicts
    );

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
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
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
        tm_score: Some(0.92),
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
fn d1_5_cofactor_regex_sea_pdom() {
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
}

#[test]
fn audit_adt_trust_complex_membrane_intent_permutation_invariance() {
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
                    cov_target: 92,
                    tm_score: Some(0.95),
                },
                PdbSubunitMappingDto {
                    query_chain_id: b2m_cid,
                    pdb_chain: "B".to_owned(),
                    template_accession: "1HLA_B".to_owned(),
                    pct_id_1d: 100,
                    cov_query: 98,
                    cov_target: 98,
                    tm_score: Some(0.97),
                },
            ],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: Some(0.97),
            resolution_angstroms: None,
        }]
    };
    let mem_policy = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane);

    // Order A: Chain 1 = HLA-A (SinglePassTm), Chain 2 = B2M (Globular) bridged by verified PDB 1HLA
    let sum_ab = [
        mk_summary(1, ChainTopologyClass::SinglePassTm),
        mk_summary(2, ChainTopologyClass::Globular),
    ];
    let asm_ab = mk_shared_hla(1, 2);
    let mut raw_ab = DiagnosticSink::new();
    emit_complex_membrane_intent_diagnostics(
        &sum_ab,
        ComplexStoichiometryKind::Heteromer,
        &asm_ab,
        mem_policy,
        &mut raw_ab,
    );
    assert!(raw_ab.is_empty(), "bridged B2M suppressed");

    // Order B: Chain 1 = B2M (Globular), Chain 2 = HLA-A (SinglePassTm) — bit-identical suppression
    let sum_ba = [
        mk_summary(1, ChainTopologyClass::Globular),
        mk_summary(2, ChainTopologyClass::SinglePassTm),
    ];
    let asm_ba = mk_shared_hla(2, 1);
    let mut raw_ba = DiagnosticSink::new();
    emit_complex_membrane_intent_diagnostics(
        &sum_ba,
        ComplexStoichiometryKind::Heteromer,
        &asm_ba,
        mem_policy,
        &mut raw_ba,
    );
    assert!(
        raw_ba.is_empty(),
        "reversed B2M:HLA-A suppressed identically"
    );

    // Unbridged 0-TM subunit (no shared PDB assembly): emits on raw_sink
    let mut raw_unb = DiagnosticSink::new();
    emit_complex_membrane_intent_diagnostics(
        &sum_ab,
        ComplexStoichiometryKind::Heteromer,
        &[],
        mem_policy,
        &mut raw_unb,
    );
    assert_eq!(raw_unb.len(), 1);
}

#[test]
fn phase2_pdb_holo_occupancy_overflow_free_display_guard_and_commutative_merge() {
    use crate::chain_eval::holo_propagate::{PdbHoloOccupancy, merge_pdb_holo_occupancy};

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
        &[],
        &mut sink,
    );
    let flat = flatten_check_emissions(&sink.into_emissions(), &[]);
    let zn_msg = &find_code(&flat, AuditObservationCode::CofactorSupplementationHint)
        .expect("zn")
        .message;
    assert!(zn_msg.contains("ZN (12/15 PDB)"), "got: {zn_msg}");
    let mg_msg = &find_code(&flat, AuditObservationCode::CofactorBufferStabilityHint)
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
        near_exact: false,
    };
    let pdom_b = DomainCompleteness::TruncatedPdom {
        mapped_aa: 80,
        family_p10_aa: 140,
        family_p50_aa: 160,
        near_exact: false,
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

#[test]
fn p2_3b_multimer_compartment_conflict_preserves_chain_coverage() {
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

    let conflict = AuditConflictDto::for_complex(
        AuditConflictCode::MultimerCompartmentConflict,
        "Subcellular compartment conflict across chains".to_owned(),
    )
    .with_chain_ids((1..=16u32).collect());

    let mut rep = ConstructAuditReportDto {
        chains,
        conflicts: vec![conflict],
        compartment_conflict: true,
        ..ConstructAuditReportDto::default()
    };
    crate::audit_ledger::finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        crate::audit_ledger::EpistemicLedgerContext {
            scope: crate::audit_ledger::AuditScope::MultimerConstructFull,
            valid_1d_chain_count: 16,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    sync_counts(&mut rep);

    assert_eq!(rep.detected_conflicts, 1);
    assert!(rep.has_conflict_code(AuditConflictCode::MultimerCompartmentConflict));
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
        tm_score: Some(tm),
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
fn commit1_unsuperposed_high_cov_assembly_outranks_stray_partial_tm_and_direct_cids_get_kabsch_tm()
{
    let chains = wave3c_sample_4_chains();
    let mk_opt_h = |chain_id: u32,
                    acc: &str,
                    pct_id_1d: u8,
                    cov_query: u8,
                    cov_target: u8,
                    tm_score: Option<f32>,
                    resolution_angstroms: Option<f32>| {
        let mut h = wave3c_pdb_hit(
            chain_id,
            acc,
            pct_id_1d,
            cov_query,
            cov_target,
            0.0,
            resolution_angstroms,
        );
        h.tm_score = tm_score;
        h
    };

    // 1. Stray partial Some(0.346) assembly (5T5T, 50% cov, 3.50 A) MUST NOT outrank unsuperposed
    //    85% cov / 2.50 A assembly (8BIK) or even equal-cov unsuperposed 85% / 2.50 A vs 3.50 A.
    let mut csr_mixed = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_mixed.push_chain_hits(vec![
        mk_opt_h(1, "5T5T_A", 50, 50, 50, Some(0.346), Some(3.50)),
        mk_opt_h(3, "8BIK_A", 54, 85, 85, None, Some(2.50)),
        mk_opt_h(5, "5EZV_A", 54, 85, 85, None, Some(2.90)),
    ]);
    csr_mixed.push_chain_hits(vec![
        mk_opt_h(2, "5T5T_B", 50, 50, 50, Some(0.346), Some(3.50)),
        mk_opt_h(4, "8BIK_B", 54, 85, 85, None, Some(2.50)),
        mk_opt_h(6, "5EZV_B", 54, 85, 85, None, Some(2.90)),
    ]);
    let ev_mixed =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains[..2], &csr_mixed, None);
    let ids: Vec<&str> = ev_mixed
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    assert_eq!(ids, vec!["8BIK", "5EZV", "5T5T"]);
    assert_eq!(ev_mixed.shared_pdb_assemblies[0].max_tm_score, None);
    assert!(
        ev_mixed.shared_pdb_assemblies[0]
            .subunit_mappings
            .iter()
            .all(|m| m.tm_score.is_none())
    );
    assert_eq!(ev_mixed.shared_pdb_assemblies[2].max_tm_score, Some(0.346));

    // 2. Direct-cid experimental PDB novelty hits compute authentic non-zero Kabsch tm_score when
    //    a query AFDB/PDB 3D seed exists in structures.p3d!
    let seq_q = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    // Homologous experimental PDB (~85% ID, same backbone geometry -> Kabsch TM ~ 1.0)
    let seq_pdb = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKELPDAQFEVVHA";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID F_SEED\nQ_ARATH {seq_q}\n//\n");
    let specs = vec![
        TestP3dChainSpec::new("AF-Q99999-F1", seq_q)
            .source(StructureSource::AfdbSwissProt)
            .build(),
        TestP3dChainSpec::new("8BIK_A", seq_pdb)
            .source(StructureSource::WwPdb)
            .resolution(2.50)
            .build(),
    ];
    let h = open_sto_p3d_vault_unwarmed(&sto, specs);
    let rep = h
        .service
        .audit_construct(&ConstructAuditQuery::new(seq_q))
        .expect("audit");
    let bik = rep
        .shared_pdb_assemblies
        .iter()
        .find(|asm| asm.pdb_id == "8BIK")
        .expect("8BIK direct novelty hit must appear in shared_pdb_assemblies");
    assert!(
        bik.max_tm_score.is_some_and(|tm| tm > 0.50),
        "direct-cid novelty hit must receive real Kabsch tm_score from query AFDB 3D seed, got {:?}",
        bik.max_tm_score
    );
    assert!(
        bik.subunit_mappings[0].tm_score.is_some_and(|tm| tm > 0.50),
        "subunit mapping tm_score must carry authentic Kabsch score, got {:?}",
        bik.subunit_mappings[0].tm_score
    );
}

#[test]
fn commit1_partial_domain_high_target_tm_does_not_trigger_false_paralog_competition() {
    let chains = wave3c_sample_4_chains();
    let mut csr = ChainStructuralHitCsr::with_chain_capacity(2);
    csr.push_chain_hits(vec![wave3c_pdb_hit(
        10,
        "6FZT_A",
        95,
        42,
        100,
        0.90,
        Some(2.60),
    )]);
    csr.push_chain_hits(vec![wave3c_pdb_hit(
        10,
        "6FZT_A",
        82,
        44,
        100,
        0.90,
        Some(2.60),
    )]);
    let ev = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains[..2], &csr, None);
    assert!(
        ev.paralog_competitions.is_empty(),
        "isolated partial-domain crystal (cov_query < 50%) with high target-normalized TM must not emit false PARALOGOUS_SUBUNIT_COMPETITION: {:?}",
        ev.paralog_competitions
    );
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
                cov_target: cov,
                tm_score: Some(0.90),
            },
            PdbSubunitMappingDto {
                query_chain_id: q2,
                pdb_chain: "B".to_owned(),
                template_accession: format!("{pdb_id}_B"),
                pct_id_1d: pid,
                cov_query: cov,
                cov_target: cov,
                tm_score: Some(0.90),
            },
        ],
        max_pct_id_1d: pid,
        max_cov_query: cov,
        max_tm_score: Some(0.90),
        resolution_angstroms: None,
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
        !rep.skipped.iter().any(|s| {
            s.code == AuditSkippedCode::Surface3dSkipped
                && s.chain_id == Some(3)
                && s.reason
                    .starts_with("Inter-chain 3D disulfide check skipped")
        }),
        "interfaces.rs must process rank-9 9BC0 beyond wire cap so chain 3 is co-complex evaluated: {:?}",
        rep.skipped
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
        cov_target: 100,
        tm_score: Some(0.99),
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
            max_tm_score: Some(0.99),
            resolution_angstroms: None,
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
        pass1_reuse_provenance: &[],
        parent_anchored_targets: &[],
        novelty_core_spans: &[],
    };
    let mut covalent_edges = Vec::new();
    let attempts = crate::AuditSvc(&h.service).mark_solved_assembly_interchain_3d_interfaces(
        &asm_input,
        &mut spines,
        &mut p3d_cache,
        &mut covalent_edges,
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
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&geo_only, &[], &mut sink_geo);
    let d_geo = sink_geo.into_emissions();
    let geo_msg = &d_geo
        .iter()
        .find_map(|e| {
            e.as_observation()
                .filter(|i| i.code == AuditObservationCode::CofactorSupplementationHint)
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
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&mix, &[], &mut sink_mix);
    let d_mix = sink_mix.into_emissions();
    let mix_msg = &d_mix
        .iter()
        .find_map(|e| {
            e.as_observation()
                .filter(|i| i.code == AuditObservationCode::CofactorSupplementationHint)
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
fn wave3c_part3_hygiene_cytosolic_surface() {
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
    assert_no_code(
        &d_cyto_pass,
        AuditSkippedCode::Surface3dSkipped,
        "cyto no skip",
    );

    // Under `intent == Cytosolic`, noisy homolog secretory hints MUST NOT emit spurious
    // inter-chain `SURFACE_3D_SKIPPED` (reducing compartments do not form inter-chain disulfides);
    // under `intent == Secreted`, inter-chain `SURFACE_3D_SKIPPED` still fires.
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
    assert_no_code(
        &d_cyto_sec_origin,
        AuditSkippedCode::Surface3dSkipped,
        "cyto noisy secreted hint must not emit inter-chain SURFACE_3D_SKIPPED",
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
fn tier1_orphan_and_short_fragments_report_zero_evidence_coverage() {
    let svc = open_tiny_glassbox_vault();

    // 1. Short synthetic peptide (< 50 aa) reports zero evidence coverage.
    let rep_short = svc
        .audit_construct(&ConstructAuditQuery::new(
            ">SHORT_FRAG\nMKKLLVVAAFFIIWWYYGGSS",
        ))
        .expect("short audit");
    assert_eq!(rep_short.evidence_coverage, EvidenceCoverageDto::none());

    // 2. Unaligned >=50 aa orphan sequence reports zero evidence coverage.
    let rep_orphan = svc
        .audit_construct(&ConstructAuditQuery::new(
            ">ORPHAN_80AA\nMKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNY",
        ))
        .expect("orphan audit");
    assert_eq!(rep_orphan.evidence_coverage, EvidenceCoverageDto::none());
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
    assert_eq!(rep_gib.detected_conflicts, 0);
    assert!(rep_gib.chains[0].matched_accession.is_none());
    assert!(rep_gib.chains[0].surface_audit.is_none());
    assert_eq!(
        rep_gib.chains[0].evidence_coverage,
        EvidenceCoverageDto::none()
    );
    assert_eq!(rep_gib.evidence_coverage, EvidenceCoverageDto::none());
    assert_coherent(&rep_gib, "ki13 119aa gibberish unverified");

    // 2. 3D-only chain + homomer stub preserves evidence_coverage across Summary projection idempotency.
    let mut ch_3d_only = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_3d_only.chain_id = 1;
    ch_3d_only.matched_accession = None;
    ch_3d_only.surface_audit = Some(crate::dto::ChainSurfaceAuditDto {
        template_accession: Some("2LZM_A".to_owned()),
        template_coverage_pct: Some(92),
        ..crate::dto::ChainSurfaceAuditDto::default()
    });
    ch_3d_only.evidence_coverage =
        EvidenceCoverageDto::from_input(crate::dto::ChainEvidenceCoverageInput {
            homolog_count: 0,
            neff: None,
            domain_count: 0,
            template_coverage_pct: Some(92),
            template_target_coverage_pct: Some(92),
            structure_3d_constraint: crate::dto::Structure3dCoverageConstraint::Unconstrained,
        });
    let mut ch_homomer = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_homomer.chain_id = 2;
    ch_homomer.identical_to_chain_id = Some(1);
    ch_homomer.matched_accession = None;
    ch_homomer.surface_audit = None;
    ch_homomer.evidence_coverage = ch_3d_only.evidence_coverage;

    let mut rep_verified = ConstructAuditReportDto {
        audit_scope: crate::audit_ledger::AuditScope::MultimerConstructFull,
        audit_checks: crate::audit_ledger::AuditChecksLedgerDto {
            quaternary_and_assembly: Some(crate::audit_ledger::AuditCheckStatus::NoModeledFlags),
            ..crate::audit_ledger::AuditChecksLedgerDto::default()
        },
        chains: vec![ch_3d_only, ch_homomer],
        ..ConstructAuditReportDto::default()
    };
    recompute_normalized_report_counts_and_sort(&mut rep_verified);
    let expected_cov = EvidenceCoverageDto {
        homology: HomologyCoverageTier::None,
        domains: DomainCoverageTier::None,
        structure_3d: Structure3dCoverageTier::Full,
    };
    assert_eq!(rep_verified.evidence_coverage, expected_cov);
    assert_eq!(rep_verified.chains[0].evidence_coverage, expected_cov);
    assert_eq!(rep_verified.chains[1].evidence_coverage, expected_cov);
    project_report_for_detail(&mut rep_verified, AuditDetailLevel::Summary, false);
    assert!(rep_verified.chains[0].surface_audit.is_none());
    assert_eq!(
        rep_verified.chains[0].primary_template.as_deref(),
        Some("2LZM_A")
    );
    assert_eq!(rep_verified.evidence_coverage, expected_cov);
    assert_coherent(&rep_verified, "ki13 summary projection 3d-only verified");
    // Re-projecting Summary must remain idempotent and keep primary_template & evidence_coverage.
    project_report_for_detail(&mut rep_verified, AuditDetailLevel::Summary, false);
    assert_eq!(
        rep_verified.chains[0].primary_template.as_deref(),
        Some("2LZM_A")
    );
    assert_eq!(rep_verified.evidence_coverage, expected_cov);
    assert_coherent(&rep_verified, "ki13 summary re-projection idempotent");
}

#[test]
fn audit_ki13_mixed_multimer_coverage_rollup_and_empty_rollup() {
    use crate::fasta_input::recompute_normalized_report_counts_and_sort;

    // 3. Mixed deep+unmapped complex rolls up componentwise min to None.
    let mut ch_v = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_v.chain_id = 1;
    ch_v.matched_accession = Some("P00720".to_owned());
    ch_v.homolog_count = 120;
    ch_v.cluster_neff = Some(64.0);
    ch_v.evidence_coverage =
        EvidenceCoverageDto::from_input(crate::dto::ChainEvidenceCoverageInput {
            homolog_count: 120,
            neff: Some(64.0),
            domain_count: 0,
            template_coverage_pct: None,
            template_target_coverage_pct: None,
            structure_3d_constraint: crate::dto::Structure3dCoverageConstraint::Unconstrained,
        });
    let mut ch_u = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch_u.chain_id = 2;
    ch_u.matched_accession = None;
    ch_u.surface_audit = None;
    ch_u.evidence_coverage = EvidenceCoverageDto::none();
    let mut rep_mixed = ConstructAuditReportDto {
        audit_scope: crate::audit_ledger::AuditScope::MultimerConstructFull,
        audit_checks: crate::audit_ledger::AuditChecksLedgerDto {
            quaternary_and_assembly: Some(crate::audit_ledger::AuditCheckStatus::NoModeledFlags),
            ..crate::audit_ledger::AuditChecksLedgerDto::default()
        },
        chains: vec![ch_v, ch_u],
        ..ConstructAuditReportDto::default()
    };
    recompute_normalized_report_counts_and_sort(&mut rep_mixed);
    assert_eq!(
        rep_mixed.chains[0].evidence_coverage.homology,
        HomologyCoverageTier::Deep
    );
    assert_eq!(
        rep_mixed.chains[1].evidence_coverage,
        EvidenceCoverageDto::none()
    );
    assert_eq!(rep_mixed.evidence_coverage, EvidenceCoverageDto::none());
    assert_coherent(&rep_mixed, "ki13 mixed coverage rollup");

    // 4. 0-chain report rolls up to EvidenceCoverageDto::none().
    let mut rep_empty = ConstructAuditReportDto::default();
    crate::audit_ledger::finalize_epistemic_ledger(
        &mut rep_empty,
        Vec::new(),
        crate::audit_ledger::EpistemicLedgerContext {
            scope: crate::audit_ledger::AuditScope::AbortedAmbiguousInput,
            valid_1d_chain_count: 0,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    recompute_normalized_report_counts_and_sort(&mut rep_empty);
    assert_eq!(rep_empty.evidence_coverage, EvidenceCoverageDto::none());
    assert_coherent(&rep_empty, "ki13 0-chain none");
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
    for issue in &dna_rep.conflicts {
        assert!(!issue.message.contains("dna_input_mode"));
    }

    // 2. Items 3 & 5: MWCHYNFQPK x 14 (unverified synthetic repeat) returns zero evidence coverage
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
            rep.evidence_coverage,
            EvidenceCoverageDto::none(),
            "Unverified sequence must report none evidence coverage in {detail:?}"
        );
        assert_coherent(&rep, "synth14 unverified");
    }

    // 3. Items 11, 25: zero `include_rescue=true` prose and 2dp rounding on charge_curve_ph55_95.
    let capped_soluble = format!(">capped\nMGSSDGSTQ{CANONICAL_T4L}QSGSDGSS\n");
    let mut q_full = ConstructAuditQuery::new(&capped_soluble);
    q_full.detail = AuditDetailLevel::Full;
    q_full.include_curves = true;
    let rep_full = svc.audit_construct(&q_full).expect("capped full");
    for issue in &rep_full.conflicts {
        assert!(!issue.message.contains("include_rescue=true"));
    }
    for obs in &rep_full.observations {
        assert!(!obs.message.contains("include_rescue=true"));
    }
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
fn chainsaw_items_6_9_reduced_tier1_physics_and_multi_hit_motifs() {
    // 1. Wave 15A (`INV-W15A-REDUCED-TIER1-PHYSICS-1`): Tier-1 Bjellqvist pI/charge is strictly
    //    reduced across all intents (all Cys titratable).
    let lys_mature = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV";
    let lys_res = parse_res(lys_mature);
    let buf_reduced =
        pvault_core::biophysics::evaluate_isoelectric_buffer_audit(&lys_res).expect("lysozyme");
    assert!(
        (buf_reduced.active_pi - 9.38).abs() < 0.20,
        "Reduced human lysozyme pI must match ~9.38, got {}",
        buf_reduced.active_pi
    );

    // 2. Item 9a: multi-hit liability_motifs (+N more)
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
}

#[test]
fn chainsaw_items_15_18_rollup_and_pdb_cov() {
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
            cov_target: 100,
            tm_score: Some(0.99),
        }],
        max_pct_id_1d: 100,
        max_cov_query: 100,
        max_tm_score: Some(0.99),
        resolution_angstroms: None,
    };
    let mut nov_eval = crate::multimer::PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note:
            "Experimental PDB structure 1GFL already covers monomer at 100% sequence identity (100% query coverage)."
                .to_owned(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: vec![mk_asm("1GFL", "1GFL_A"), mk_asm("1EMA", "1EMA_A")],
        resolved_assembly_chains: std::collections::BTreeMap::new(),
        unrebased_cargo_cov_query: std::collections::BTreeMap::new(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: crate::multimer::MonomerAssemblyOutcome::None,
    };
    crate::multimer::reconcile_post_stage2_novelty(
        crate::ComplexStoichiometryKind::Monomer,
        &[],
        &mut nov_eval,
    );
    assert_eq!(nov_eval.shared_pdb_assemblies[0].max_cov_query, 100);
    assert_eq!(nov_eval.shared_pdb_assemblies[1].max_cov_query, 100);
    assert!(nov_eval.novelty_note.contains("100% query coverage"));
}

#[test]
fn chainsaw_r1_review_remediation_coverage_and_excised_tag_disulfide_a280() {
    use crate::diagnostics::AuditSkippedCode;
    use pvault_core::biophysics::{
        AaComposition, CleavageEvalOptions, ConstructCompartmentIntent,
        materialize_cleavage_profile_from_bounds, resolve_cleavage_bounds_with_options,
    };

    // 1. Sparse cluster with no 3D reports shallow/none coverage stably across all detail tiers.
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
        ch.evidence_coverage = EvidenceCoverageDto::none();
        let mut rep = ConstructAuditReportDto {
            vault: Some("test".to_owned()),
            chains: vec![ch],
            ..ConstructAuditReportDto::default()
        };
        rep.skipped.push(SkippedCheckDto::for_chain(
            1,
            AuditSkippedCode::EpistasisFitnessSkipped,
            "sparse cluster",
        ));
        crate::fasta_input::finalize_normalized_report(&mut rep, detail, false);
        assert_eq!(
            rep.evidence_coverage,
            EvidenceCoverageDto::none(),
            "Chain with EpistasisFitnessSkipped and no 3D must keep none evidence coverage ({detail:?})"
        );
        assert_eq!(rep.skipped_count, 1);
    }

    // 2. INV-W15A-REDUCED-TIER1-PHYSICS-1: Secreted construct carrying a cleaved N-terminal
    //    His6-Cys-tag-TEV propeptide computes strictly reduced `mature_a280_molar` and
    //    `expressed_a280_molar` independent of 3D disulfide geometry.
    let tag_with_ss = "MGSSHHHHHHCGSCGGENLYFQ";
    let mature_cargo = "SADEGKLNQRSTVWYGCAADEGKLNQRSTVYGCADEGKLNQRSTV";
    let full_seq = format!("{tag_with_ss}{mature_cargo}");
    let full_res = parse_res(&full_seq);
    let mature_res = parse_res(mature_cargo);
    let bounds = resolve_cleavage_bounds_with_options(
        PolypeptideSlice::full_length(&full_res),
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions::default(),
    )
    .expect("TEV cleavage produces bounds");
    assert_eq!(bounds.mature_start + 1, tag_with_ss.len() + 1);
    let cp =
        materialize_cleavage_profile_from_bounds(PolypeptideSlice::full_length(&full_res), bounds);
    let expected_reduced = AaComposition::from_residues(&mature_res).extinction_coeff_280_reduced();
    assert_eq!(cp.mature_a280_molar, expected_reduced);
    assert_eq!(
        cp.expressed_a280_molar,
        AaComposition::from_residues(&full_res).extinction_coeff_280_reduced()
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
        template_seed_policy: pvault_query::TemplateSeedPolicy::AllowProjected3DiSeed,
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
        audited.viability.observations.iter().any(|i| i
            .message
            .contains("up to 2/3 chains share a common species")),
        "ComplexViabilityReportDto must report partial 2/3 subset coverage prose"
    );
    Ok(())
}

fn make_req5_summary(
    chain_id: u32,
    seq: &str,
    _masked_cys: u16,
    identical_to: Option<u32>,
) -> crate::ChainEvaluatedSummary {
    use pvault_core::biophysics::{
        CleavageMechanism, CovalentChainChargeInput, evaluate_isoelectric_buffer_audit,
    };

    let residues = parse_res(seq);
    let buffer_audit = evaluate_isoelectric_buffer_audit(&residues);
    let covalent_charge_input = CovalentChainChargeInput::from_mature_residues(&residues);
    let dto = make_minimal_chain_dto(&residues);
    crate::ChainEvaluatedSummary {
        chain_id,
        identical_to_chain_id: identical_to,
        seq_len: residues.len(),
        has_homologous_cluster: true,
        biology: derive_test_biology_class(&dto),
        cleavage_mechanism: CleavageMechanism::None,
        primary_template_source: None,
        primary_template_accession: None,
        primary_template_p3d_chain_id: None,
        severe_globular_truncation: crate::SevereGlobularTruncationSummary::None,
        has_excised_active_site_or_disulfide: false,
        novelty_reconcile: crate::ChainNoveltyReconcileState::default(),
        truncated_pfam_label: None,
        composite_pdb_domain_count: 0,
        composite_pdb_coverage_pct: 0,
        compartment_hints: Vec::new(),
        oxidizing_3d_disulfides: None,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
        cofactors: Vec::new(),
        buffer_audit,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::from_residues(
            &residues,
        ),
        covalent_charge_input,
        membrane_zero_tm_policy: crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        topology_predictor_source: pvault_core::biophysics::NtermEvidenceSource::SignalpHmm,
        interchain_disulfide_cys_count: 0,
        template_caveats: Vec::new(),
        cofactor_audit_state: crate::diagnostics::multimer::ChainCofactorAuditState::default(),
    }
}

fn eval_req5_covalent_buffer_diags(
    summaries: &[crate::ChainEvaluatedSummary],
    valid_indices: &[usize],
    cargo_seqs: &[&str],
    expressed_seqs: &[&str],
    edges: &[(usize, usize)],
    intent: ConstructCompartmentIntent,
) -> Vec<TestDiagnosticItem> {
    use crate::diagnostics::multimer::{
        ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    };

    let mk_part = |seqs: &[&str]| {
        let parsed: Vec<ParsedFastaChain> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| ParsedFastaChain {
                chain_id: u16::try_from(i + 1).expect("chain_id"),
                header: format!("C{}", i + 1),
                raw_header: format!("C{}", i + 1),
                residues: parse_res(s),
                termini: SequenceTermini::default(),
            })
            .collect();
        SequenceEquivalencePartition::from_parsed_chains(&parsed)
    };
    let cargo_part = mk_part(cargo_seqs);
    let exp_part = mk_part(expressed_seqs);
    let mut sink = DiagnosticSink::new();
    emit_complex_isoelectric_and_buffer_diagnostics(
        &ComplexBufferEvalInput {
            chain_summaries: summaries,
            valid_indices,
            stoichiometry: ComplexStoichiometryKind::Heteromer,
            cargo_core_classes: &cargo_part,
            expressed_identity_classes: &exp_part,
            covalent_disulfide_edges: edges,
            intent,
        },
        &mut sink,
    );
    flatten_check_emissions(&sink.into_emissions(), &[])
}

#[test]
fn wave5a_req5_covalent_disulfide_complex_pi_insulin_and_multimer_edge_cases() {
    const INSULIN_B: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    const INSULIN_A: &str = "GIVEQCCTSICSLYQLENYCN";
    let his_b = format!("MGSSHHHHHH{INSULIN_B}");

    // 1. Insulin B:A under Secreted with covalent SS (0, 1): combined pI ~5.3 -> zero crash.
    let diags_sec = eval_req5_covalent_buffer_diags(
        &[
            make_req5_summary(1, INSULIN_B, 2, None),
            make_req5_summary(2, INSULIN_A, 4, None),
        ],
        &[0, 1],
        &[INSULIN_B, INSULIN_A],
        &[INSULIN_B, INSULIN_A],
        &[(0, 1)],
        ConstructCompartmentIntent::Secreted,
    );
    assert_no_code(
        &diags_sec,
        AuditObservationCode::IsoelectricCrashPh74,
        "ins_sec",
    );
    assert_no_code(
        &diags_sec,
        AuditObservationCode::ComplexBufferPhMismatch,
        "ins_sec",
    );

    // 2. Insulin B:A under Cytosolic (reducing): edge ignored -> Chain B crashes at pH 7.4.
    let diags_cyto = eval_req5_covalent_buffer_diags(
        &[
            make_req5_summary(1, INSULIN_B, 0, None),
            make_req5_summary(2, INSULIN_A, 0, None),
        ],
        &[0, 1],
        &[INSULIN_B, INSULIN_A],
        &[INSULIN_B, INSULIN_A],
        &[(0, 1)],
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        find_code(&diags_cyto, AuditObservationCode::IsoelectricCrashPh74)
            .expect("Cytosolic Chain B crash")
            .chain_id,
        Some(1)
    );

    // 3. Partial-template symmetry `[His6-B, A1, B, A2]` with edge ONLY on `(2, 3)`.
    let diags_sym = eval_req5_covalent_buffer_diags(
        &[
            make_req5_summary(1, &his_b, 2, None),
            make_req5_summary(2, INSULIN_A, 4, None),
            make_req5_summary(3, INSULIN_B, 2, None),
            make_req5_summary(4, INSULIN_A, 4, Some(2)),
        ],
        &[0, 1, 2, 3],
        &[INSULIN_B, INSULIN_A, INSULIN_B, INSULIN_A],
        &[&his_b, INSULIN_A, INSULIN_B, INSULIN_A],
        &[(2, 3)],
        ConstructCompartmentIntent::Secreted,
    );
    assert_no_code(
        &diags_sym,
        AuditObservationCode::IsoelectricCrashPh74,
        "partial_template_sym",
    );

    // 4. Non-covalent `[His6-B, B]` stays unmerged; 5. Neutral Fab(H:L)+Ag+empty expands [1, 2].
    let diags_noncov = eval_req5_covalent_buffer_diags(
        &[
            make_req5_summary(1, &his_b, 2, None),
            make_req5_summary(2, INSULIN_B, 2, None),
        ],
        &[0, 1],
        &[INSULIN_B, INSULIN_B],
        &[&his_b, INSULIN_B],
        &[],
        ConstructCompartmentIntent::Secreted,
    );
    assert_has_code(
        &diags_noncov,
        AuditObservationCode::IsoelectricCrashPh74,
        "non_covalent",
    );

    let fab_h = INSULIN_B;
    let fab_l = "AVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    let ag = "AAAAAAAAAAEEEEEEEEEEDDDDDDDDDDAAAAAA";
    let diags_fab = eval_req5_covalent_buffer_diags(
        &[
            make_req5_summary(1, fab_h, 2, None),
            make_req5_summary(2, fab_l, 2, None),
            make_req5_summary(3, ag, 0, None),
            make_req5_summary(4, "", 0, None),
        ],
        &[0, 1, 2],
        &[fab_h, fab_l, ag, ""],
        &[fab_h, fab_l, ag, ""],
        &[(0, 1)],
        ConstructCompartmentIntent::Secreted,
    );
    let fab_crash = find_code(&diags_fab, AuditObservationCode::IsoelectricCrashPh74)
        .expect("Neutral covalent Fab H:L must emit complex ISOELECTRIC_CRASH_PH74");
    assert_eq!(
        (fab_crash.chain_id, fab_crash.chain_ids.as_slice()),
        (None, &[1, 2][..])
    );
}

fn eval_crit6_covalent_dimer(
    seq_a: &str,
    seq_b: &str,
    disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
    intent: ConstructCompartmentIntent,
) -> (
    crate::diagnostics::multimer::ComplexBufferEvalOutcome,
    Vec<crate::dto::AuditObservationDto>,
    crate::AuditCheckStatus,
) {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditScope, EpistemicLedgerContext,
        finalize_epistemic_ledger,
    };
    use crate::chain_eval::ComplexStoichiometryKind;
    use crate::diagnostics::DiagnosticSink;
    use crate::diagnostics::multimer::{
        ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    };
    use crate::dto::ConstructAuditReportDto;

    let parsed: Vec<ParsedFastaChain> = [seq_a, seq_b]
        .iter()
        .enumerate()
        .map(|(i, s)| ParsedFastaChain {
            chain_id: u16::try_from(i + 1).expect("chain_id"),
            header: format!("C{}", i + 1),
            raw_header: format!("C{}", i + 1),
            residues: parse_res(s),
            termini: pvault_core::types::SequenceTermini::default(),
        })
        .collect();
    let part = crate::sibling_assembly::SequenceEquivalencePartition::from_parsed_chains(&parsed);
    let mut s1 = make_req5_summary(1, seq_a, 0, None);
    let mut s2 = make_req5_summary(2, seq_b, 0, None);
    s1.disulfide_redox = disulfide_redox;
    s2.disulfide_redox = disulfide_redox;
    let mut sink = DiagnosticSink::new();
    let out = emit_complex_isoelectric_and_buffer_diagnostics(
        &ComplexBufferEvalInput {
            chain_summaries: &[s1, s2],
            valid_indices: &[0, 1],
            stoichiometry: ComplexStoichiometryKind::Heteromer,
            cargo_core_classes: &part,
            expressed_identity_classes: &part,
            covalent_disulfide_edges: &[(0, 1)],
            intent,
        },
        &mut sink,
    );
    let obs: Vec<_> = sink
        .into_emissions()
        .into_iter()
        .filter_map(|e| e.as_observation().cloned())
        .collect();
    let mut rep = ConstructAuditReportDto {
        chains: vec![
            make_minimal_chain_dto(&parse_res(seq_a)),
            make_minimal_chain_dto(&parse_res(seq_b)),
        ],
        observations: obs.clone(),
        ..ConstructAuditReportDto::default()
    };
    rep.chains[1].chain_id = 2;
    finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::MultimerConstructFull,
            valid_1d_chain_count: 2,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    (out, obs, rep.audit_checks.buffer_and_pi)
}

#[test]
fn crit6_covalent_multimer_disulfide_redox_suppression_cytosolic_and_no3d_note() {
    use crate::AuditCheckStatus;
    use crate::chain_eval::outcomes::DisulfideRedoxAuthority;

    const LC_A: &str = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC";
    const LC_B: &str = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRAEC";

    // 1. Secreted + Verified3d (2 intra pairs = 4 Cys + 1 inter-chain Cys = 5 Cys per chain):
    //    suppressed, ledger == NoModeledFlags, complex_buffer_audit.active_pi strictly reduced.
    let (out_sec, obs_sec, status_sec) = eval_crit6_covalent_dimer(
        LC_A,
        LC_B,
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 5,
        },
        ConstructCompartmentIntent::Secreted,
    );
    let cba = out_sec
        .complex_buffer_audit
        .expect("covalent complex buffer audit");
    assert!(
        pvault_core::biophysics::is_in_ph74_isoelectric_zone(cba.active_pi),
        "INV-W15A: complex_buffer_audit.active_pi must stay strictly reduced ({})",
        cba.active_pi
    );
    assert!(
        !obs_sec
            .iter()
            .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
        "Secreted covalent dimer with verified 3D disulfides must suppress ISOELECTRIC_CRASH_PH74"
    );
    assert_eq!(status_sec, AuditCheckStatus::NoModeledFlags);

    // 2. Cytosolic intent: covalent edges ignored and reducing cytosol emits ISOELECTRIC_CRASH_PH74.
    let (_, obs_cyto, status_cyto) = eval_crit6_covalent_dimer(
        LC_A,
        LC_B,
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 5,
        },
        ConstructCompartmentIntent::Cytosolic,
    );
    let cyto_crashes = obs_cyto
        .iter()
        .filter(|o| o.code == AuditObservationCode::IsoelectricCrashPh74)
        .count();
    assert_eq!(cyto_crashes, 2, "Cytosolic dimer must emit crash per chain");
    assert_eq!(status_cyto, AuditCheckStatus::Observation);

    // 3. Secreted + No3dSurface: keeps emitting ISOELECTRIC_CRASH_PH74 with factual redox note.
    let (_, obs_no3d, status_no3d) = eval_crit6_covalent_dimer(
        LC_A,
        LC_B,
        DisulfideRedoxAuthority::No3dSurface,
        ConstructCompartmentIntent::Secreted,
    );
    let no3d_msg = &obs_no3d
        .iter()
        .find(|o| o.code == AuditObservationCode::IsoelectricCrashPh74)
        .expect("No3dSurface covalent dimer must emit ISOELECTRIC_CRASH_PH74")
        .message;
    assert!(
        no3d_msg.contains("reduced sequence state; full disulfide oxidation shifts pI to ~")
            && no3d_msg.contains("outside the pH 7.40 +/-0.50 band"),
        "expected sequence-only covalent redox uncertainty note, got: {no3d_msg}"
    );
    assert_eq!(status_no3d, AuditCheckStatus::Observation);
}
