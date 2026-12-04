//! Domain 5: Multi-Domain Chimeras (RW-2), `.pdom`, `ChainStructuralModel` (RW-6), 3D Projection, Templates & Linkers Tests.

use std::fmt::Write as _;
use std::sync::Arc;

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DisorderSpanProvenance, ExpressionHost, MembraneNTermTopology,
    SignalPeptideOverride, TopologySpanKind, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::epistasis::BatchRankingMode;
use pvault_core::prosite::{MotifCatalogSource, MotifCategory};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, CentroidCol1, ClusterId, CofactorCode, Construct, ConstructPos0,
    ConstructSpan1, DeltaOp, EntropyBin, ExperimentalResolution, FrameMask, FrameMaskRef,
    ModelAtomIdx0, P3dChainId, PolymerGapRun, PolypeptideSlice, Residue, SeqId, SequenceDelta,
    SequenceTermini, StructureSource, SubRank, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::prosite::MatchedCatalogMotifDto;
use pvault_query::reader::search::GiantQueryBudgetTier;
use pvault_query::reader::{TransitiveClusterHit, ViolationSeverityTier};
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{ConstructRescueReportDto, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{EnsembleResolutionSource, P3dChainInput, P3dStructuralSearchHitDto};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use roaring::RoaringBitmap;

use super::super::*;
use super::fixtures::{
    CANONICAL_EGFP, CANONICAL_SUMO, INS_HUMAN_110, P04002_ANTIFREEZE, SYUA_HUMAN_WT,
    TRASTUZUMAB_VH, TRASTUZUMAB_VL, TestBackboneGeometry, TestDiagFixtureSpec, TestP3dChainSpec,
    TestP3dChainSpecExt, TestVaultHandle, assert_coherent, assert_has_code_sev,
    assert_has_code_str, assert_no_code, assert_no_code_str, audit_fasta, audit_with_intent,
    build_polymorphic_audit_test_service, build_synthetic_precomputed_3d,
    build_test_chain_diagnostics, build_wave6_p3d_vault_chain, compact_alpha_hairpin_turn, cpos,
    cspan, default_stub_chain, default_transitive_hit, derive_test_biology_class,
    is_authoritative_ig_domain_chain, make_deep_cluster_sto, make_minimal_chain_dto,
    make_minimal_report, make_pdb_hit, mutate_ascii, nz16, open_sto_p3d_vault_unwarmed,
    open_sto_vault, parse_res, place_atom_with_cb, shift_atoms,
    synthesize_colabfold_with_viability, synthesize_compact_globular_backbone, topo_span,
};
use super::{TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    shannon_sequence_entropy_bits,
};
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeAlignmentStats, CladeEvalOutcome,
    ComplexStoichiometryKind, DomainCompleteness, FitnessEvalOutcome, PrecomputedChainSpine,
    PreparedChainState, RescueTrackOutcome, ResolvedSignalPeptide,
    aligned_intervals_from_cols_with_map,
    compute_aligned_span_and_unaudited_segments_with_topology, compute_domain_cover_topologies,
    extract_effective_domain_topology, find_uncovered_domain_segments,
    select_non_overlapping_domain_cover,
};
use crate::crop_3d::{
    FourLayerCropInput, GlobularFoldAuthority, resolve_4layer_3d_soluble_core_crop,
};
use crate::linkers_orthologs::{
    LabeledDomainSpan, detect_deterministic_large_n_fusion_tag,
    evaluate_3d_anchored_inter_domain_linkers, extract_canonical_uniprot_stem,
    has_imgt_v_domain_framework_triad, is_ig_pfam_family_name, is_pure_cytoplasm_compartment_hint,
    normalize_non_overlapping_labeled_domains,
};
use crate::multimer::{classify_chain_conflict_compartment, passes_monomer_pdb_novelty_floor};
use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, DisulfideLocalRegisterCtx,
    build_atom_evolutionary_priors_with_input, has_clean_5col_window_with_map,
};
use crate::structural_model::{
    AdmittedDomainTemplate, ChainStructuralModel, DomainEvoView, DomainResidueMap,
    DomainTopologySpan, WindowHoloVetting,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, CompositeSurfaceAccumulator, DualTrackTemplateResolveSpec,
    PrecomputedChainSpineCore, SpineCoreBuildSpec, UnifiedDomain3dEvalInput,
    UnifiedDomain3dOutcome,
};

// --- Composite 3D Surface Accumulator & .p3d.p1d Fallback ---

fn mk_domain(
    start: u16,
    end: u16,
    acc: &str,
    src: Option<StructureSource>,
    id_pct: u8,
    mapped: u16,
) -> ProjectedDomainTemplateDto {
    ProjectedDomainTemplateDto {
        query_span: cspan(start, end),
        template_accession: acc.to_owned(),
        template_source: src,
        identity_pct: id_pct,
        mapped_residues: mapped,
    }
}

#[test]
fn composite_surface_accumulator_selects_primary_template_deterministically() {
    let dom_a = mk_domain(1, 120, "2LZM_A", Some(StructureSource::WwPdb), 92, 110);
    let dom_b = mk_domain(130, 260, "1EMA_A", Some(StructureSource::WwPdb), 98, 110);
    let dom_c = mk_domain(
        270,
        340,
        "AF_DOM3",
        Some(StructureSource::AfdbSwissProt),
        99,
        65,
    );
    let (map_a, map_b, map_c) = (
        DomainResidueMap::contiguous(0, 120),
        DomainResidueMap::contiguous(129, 260),
        DomainResidueMap::contiguous(269, 340),
    );

    let mut acc1 = CompositeSurfaceAccumulator::default();
    for (m, d) in [(&map_a, &dom_a), (&map_b, &dom_b), (&map_c, &dom_c)] {
        acc1.push_window_surface(ChainSurfaceAuditDto::default(), m, std::slice::from_ref(d));
    }
    let surf1 = acc1.finalize();

    let mut acc2 = CompositeSurfaceAccumulator::default();
    for (m, d) in [(&map_c, dom_c), (&map_b, dom_b), (&map_a, dom_a)] {
        acc2.push_window_surface(ChainSurfaceAuditDto::default(), m, &[d]);
    }
    let surf2 = acc2.finalize();

    assert_eq!(surf1.template_accession.as_deref(), Some("1EMA_A"));
    assert_eq!(surf1.template_source, Some(StructureSource::WwPdb));
    assert_eq!(
        (surf2.template_accession, surf2.template_source),
        (surf1.template_accession, surf1.template_source)
    );

    let mut acc_unk = CompositeSurfaceAccumulator::default();
    acc_unk.push_window_surface(
        ChainSurfaceAuditDto::default(),
        &DomainResidueMap::contiguous(0, 80),
        &[mk_domain(1, 80, "unknown", None, 80, 75)],
    );
    let surf_unk = acc_unk.finalize();
    assert_eq!(
        (surf_unk.template_accession, surf_unk.template_source),
        (None, None)
    );
}

fn mutate_to_identity(src: &[Residue], target_id_pct: usize) -> Vec<Residue> {
    const ALT: [Residue; 6] = [
        Residue::D,
        Residue::E,
        Residue::K,
        Residue::N,
        Residue::Q,
        Residue::T,
    ];
    let keep = (src.len() * target_id_pct) / 100;
    let mut out = src.to_vec();
    for (i, slot) in out.iter_mut().enumerate().skip(keep) {
        let mut pick = ALT[i % ALT.len()];
        if pick == *slot {
            pick = ALT[(i + 1) % ALT.len()];
        }
        *slot = pick;
    }
    out
}

fn res_to_string(res: &[Residue]) -> String {
    res.iter().map(|r| r.to_char()).collect()
}

fn composite_vault(
    cluster_acc: &str,
    cluster_seq: &str,
    chains: Vec<P3dChainInput>,
) -> TestVaultHandle {
    open_sto_p3d_vault_unwarmed(
        &format!("# STOCKHOLM 1.0\n#=GF ID CompFam\n{cluster_acc} {cluster_seq}\n//\n"),
        chains,
    )
}

#[test]
fn composite_p1d_fallback_upgrades_holo_pdb_and_preserves_zn() {
    // 60%-id apo AFDB upgrades to 100%-id holo PDB 7U5X_A and preserves Zn
    const CAH2_DOM: &str = "MSHHWGYGKHNGPHHHHKDFHIAKGERQSPVDIDHTAKYDPSLKPLSVSYDQATSLRILN";
    let dom_res = parse_res(CAH2_DOM);
    let gorgo_str = res_to_string(&mutate_to_identity(&dom_res, 60));
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let h1 = composite_vault(
        "sp|Q7M316|CAH1_GORGO",
        &gorgo_str,
        vec![
            TestP3dChainSpec::afdb("AF-Q7M316-F1", &gorgo_str)
                .secondary("Q7M316")
                .quality(92)
                .geometry(TestBackboneGeometry::IdealHelix)
                .build(),
            TestP3dChainSpec::new("7U5X_A", CAH2_DOM)
                .secondary("P00918")
                .resolution(1.5)
                .quality(18)
                .geometry(TestBackboneGeometry::IdealHelix)
                .cofactors(vec![zn], vec![13, 14, 15, 16])
                .build(),
        ],
    );
    let audit1 = crate::AuditSvc(&h1.service);
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(dom_res.len());
    let id_map = DomainResidueMap::identity(dom_res.len());
    let best = audit1
        .resolve_window_best_match(
            &dom_res,
            &id_map,
            ClusterId::ZERO,
            &empty_spine,
            pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        )
        .expect("7U5X_A");
    assert_eq!(
        (
            best.3[0].template_accession.as_str(),
            best.3[0].template_source
        ),
        ("7U5X_A", Some(StructureSource::WwPdb))
    );
    assert!(
        best.3[0].identity_pct >= 95
            && best.0.resolved_3d.bound_cofactors.contains(&zn)
            && best.1.is_none()
    );
    let holo = audit1.resolve_window_holo_vetting(
        best.0.as_ref(),
        best.1.as_ref().map(|t| t.p3d.as_ref()),
        &dom_res,
        &id_map,
        dom_res.len(),
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(false),
    );
    assert!(holo.verified_cofactors.contains(&zn));
}

#[test]
fn composite_p1d_fallback_promotes_afdb_disorder_and_never_regresses() {
    // 95%-id AFDB + 100%-id PDB promotes AFDB to disorder track; + 45%-id PDB retains AFDB
    const DOM_SEQ: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom2 = parse_res(DOM_SEQ);
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(dom2.len());
    let id_map = DomainResidueMap::identity(dom2.len());
    let afdb_95_str = res_to_string(&mutate_to_identity(&dom2, 95));
    let pdb_45_str = res_to_string(&mutate_to_identity(&dom2, 45));
    let mk_af95 = || {
        TestP3dChainSpec::afdb("AF-P11111-F1", &afdb_95_str)
            .secondary("P11111")
            .quality(94)
            .geometry(TestBackboneGeometry::IdealHelix)
            .build()
    };

    let h2 = composite_vault(
        "sp|P11111|TEST_HI",
        &afdb_95_str,
        vec![
            mk_af95(),
            TestP3dChainSpec::new("8ABC_A", DOM_SEQ)
                .secondary("P22222")
                .resolution(1.8)
                .quality(20)
                .geometry(TestBackboneGeometry::IdealHelix)
                .build(),
        ],
    );
    let best2 = crate::AuditSvc(&h2.service)
        .resolve_window_best_match(
            &dom2,
            &id_map,
            ClusterId::ZERO,
            &empty_spine,
            pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        )
        .expect("8ABC_A");
    assert_eq!(
        (
            best2.3[0].template_accession.as_str(),
            best2.3[0].template_source
        ),
        ("8ABC_A", Some(StructureSource::WwPdb))
    );
    assert_eq!(
        best2
            .1
            .as_ref()
            .expect("disorder")
            .p3d
            .resolved_3d
            .primary_accession
            .as_deref(),
        Some("AF-P11111-F1")
    );

    let h3 = composite_vault(
        "sp|P11111|TEST_HI",
        &afdb_95_str,
        vec![
            mk_af95(),
            TestP3dChainSpec::new("9DIST_A", &pdb_45_str)
                .secondary("P33333")
                .resolution(1.9)
                .quality(20)
                .geometry(TestBackboneGeometry::IdealHelix)
                .build(),
        ],
    );
    let best3 = crate::AuditSvc(&h3.service)
        .resolve_window_best_match(
            &dom2,
            &id_map,
            ClusterId::ZERO,
            &empty_spine,
            pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        )
        .expect("AFDB retained");
    assert_eq!(
        (
            best3.3[0].template_accession.as_str(),
            best3.3[0].template_source
        ),
        ("AF-P11111-F1", Some(StructureSource::AfdbSwissProt))
    );
}

// --- DOMAK 3D Segmentation, Novelty, Operon Proximity & Batch Gates ---

fn build_multiglobule_p3d_chain(
    accession: &str,
    num_globules: usize,
    experimental_wwpdb: bool,
) -> (String, P3dChainInput) {
    let pi = std::f32::consts::PI;
    let turn = compact_alpha_hairpin_turn();
    let helix = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
    let globule_motif = "AEKLAEKLQRAEKLAEKLQRAEKLA";
    let mut seq_str = String::from("M");
    let mut angles = Vec::new();
    for g in 0..num_globules {
        if g > 0 {
            seq_str.push_str("GSAGSTGS");
            angles.extend(std::iter::repeat_n(ext, 8));
        } else {
            angles.push(helix);
        }
        for hp in 0..2 {
            if hp > 0 {
                seq_str.push_str("GSA");
                angles.extend_from_slice(&turn);
            }
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
            seq_str.push_str("GSA");
            angles.extend_from_slice(&turn);
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
        }
    }
    let residues = parse_res(&seq_str);
    assert_eq!(residues.len(), angles.len());
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let spec = if experimental_wwpdb {
        TestP3dChainSpec::new(accession, &seq_str)
            .resolution(1.8)
            .quality(36)
    } else {
        TestP3dChainSpec::afdb(accession, &seq_str).quality(90)
    };
    let input = spec
        .secondary(accession)
        .tax_id(3702)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    (seq_str, input)
}

#[test]
fn wave6_domak_2_and_3_globule_segmentation_and_unannotated_abstention() {
    let (seq_2_af, p3d_2_af) = build_multiglobule_p3d_chain("DOM2AF", 2, false);
    let (seq_2_exp, p3d_2_exp) = build_multiglobule_p3d_chain("1EXP_A", 2, true);
    let (seq_3_af, p3d_3_af) = build_multiglobule_p3d_chain("DOM3AF", 3, false);
    let single_rod_seq = format!("M{}", "AEKLAEKLQR".repeat(24));
    let rod_len = u16::try_from(single_rod_seq.len()).expect("rod len");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Dom2Af\nDOM2AF {seq_2_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom2Exp\n1EXP_A {seq_2_exp}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom3Af\nDOM3AF {seq_3_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID SingleRod\nROD241 {single_rod_seq}\n//\n"
    );
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            p3d_2_af,
            p3d_2_exp,
            p3d_3_af,
            build_wave6_p3d_vault_chain(
                "ROD241",
                &single_rod_seq,
                1..=single_rod_seq.len(),
                (0, rod_len),
            )
            .1,
        ],
    );

    let rep_2af = audit_fasta(&h.service, &format!(">DOM2AF\n{seq_2_af}"));
    assert_eq!(rep_2af.chains[0].inter_domain_linkers.len(), 1);
    let lnk = &rep_2af.chains[0].inter_domain_linkers[0];
    assert!(lnk.span.start_1based() <= 114 && lnk.span.end_1based() >= 115);

    let rep_2exp = audit_fasta(&h.service, &format!(">1EXP_A\n{seq_2_exp}"));
    assert_eq!(rep_2exp.chains[0].inter_domain_linkers.len(), 1);

    let rep_3af = audit_fasta(&h.service, &format!(">DOM3AF\n{seq_3_af}"));
    assert_eq!(rep_3af.chains[0].inter_domain_linkers.len(), 2);
    assert!(
        rep_3af.chains[0].inter_domain_linkers[0].span.end_1based() < 135
            && rep_3af.chains[0].inter_domain_linkers[1]
                .span
                .start_1based()
                > 205
    );

    let rep_rod = audit_fasta(&h.service, &format!(">ROD241\n{single_rod_seq}"));
    assert!(rep_rod.chains[0].inter_domain_linkers.is_empty());
    let skip_diag = rep_rod
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditSkippedCode::InterDomainLinkerSkipped)
        .expect("skip");
    assert!(
        skip_diag
            .message
            .contains("Domain boundaries unannotated — abstaining")
            && !skip_diag.message.contains("Single-domain construct")
    );

    let rep_synth = audit_fasta(
        &h.service,
        "MKTAYIAKQRQISFVKSHFSRQLEERGGGGSGGGGSGGGGSALPDAQFEVVHSLAKWKRQTLGQH",
    );
    assert!(!rep_synth.chains[0].inter_domain_linkers.is_empty());
}

struct Wave6SeqHashFixture {
    handle: TestVaultHandle,
    hom_seq: &'static str,
    beta1: &'static str,
    beta2: &'static str,
    alpha: &'static str,
}

fn build_wave6_seqhash64_fixture() -> Wave6SeqHashFixture {
    let hom_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR";
    let beta1 = "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQVPVLPLQRPDEI";
    let beta2 = "MGNVNAREEANSNNASAVEDEDAEISAREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQAAVLPLQRPDEL";
    let alpha = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFMHPHIIR";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomFam\nHOM1 {hom_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID BetaFam\nBETA1 {beta1}\nBETA2 {beta2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlphaFam\nALPHA1 {alpha}\n//\n"
    );
    let mk_wwpdb = |acc: &str, s: &str| {
        let mut inp = build_wave6_p3d_vault_chain(
            acc,
            s,
            1..=s.len(),
            (0, u16::try_from(s.len()).expect("len")),
        )
        .1;
        inp.source = StructureSource::WwPdb;
        inp.resolution = ExperimentalResolution::from_angstroms(2.0);
        inp.tax_id = TaxId::new(3702);
        inp
    };
    let handle = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            mk_wwpdb("1HOM_A", hom_seq),
            mk_wwpdb("1HOM_B", hom_seq),
            mk_wwpdb("8BIK_E", beta1),
            mk_wwpdb("8BIK_A", alpha),
        ],
    );
    Wave6SeqHashFixture {
        handle,
        hom_seq,
        beta1,
        beta2,
        alpha,
    }
}

#[test]
fn wave6_p3d_seqhash64_homodimer_copy_multiplicity_and_colabfold() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let fx = build_wave6_seqhash64_fixture();
    let hom_fasta = format!(">H1\n{}\n>H2\n{}\n", fx.hom_seq, fx.hom_seq);
    let rep_hom = audit_fasta(&fx.handle.service, &hom_fasta);
    assert_eq!(
        rep_hom.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let hom_asm = rep_hom
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1HOM")
        .expect("1HOM");
    assert_eq!(
        (
            hom_asm.subunit_mappings.len(),
            hom_asm.subunit_mappings[0].query_chain_id,
            hom_asm.subunit_mappings[1].query_chain_id
        ),
        (2, 1, 2)
    );
    assert_ne!(
        hom_asm.subunit_mappings[0].pdb_chain,
        hom_asm.subunit_mappings[1].pdb_chain
    );
    assert_no_code_str(
        &rep_hom.all_diagnostics(),
        "PARALOGOUS_SUBUNIT_COMPETITION",
        "homodimer",
    );
    let cf_hom = synthesize_colabfold_with_viability(
        &fx.handle.service,
        &hom_fasta,
        ColabFoldSearchMode::UnpairedAndPaired,
        NonZeroU32::new(64).expect("64"),
        ParalogPairingStrategy::BestIdentity,
    )
    .expect("cf_hom");
    assert_eq!(
        cf_hom.viability.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
}

#[test]
fn wave6_p3d_seqhash64_heteroparalog_permutation_invariance() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let fx = build_wave6_seqhash64_fixture();
    let fasta_fwd = format!(
        ">KINB2\n{}\n>KINB3\n{}\n>KIN10\n{}\n",
        fx.beta1, fx.beta2, fx.alpha
    );
    let fasta_rev = format!(
        ">KINB3\n{}\n>KINB2\n{}\n>KIN10\n{}\n",
        fx.beta2, fx.beta1, fx.alpha
    );
    let (rep_fwd, rep_rev) = (
        audit_fasta(&fx.handle.service, &fasta_fwd),
        audit_fasta(&fx.handle.service, &fasta_rev),
    );
    let asm_fwd = rep_fwd
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("fwd");
    let asm_rev = rep_rev
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("rev");
    assert_eq!(
        (
            asm_fwd.subunit_mappings.len(),
            asm_rev.subunit_mappings.len(),
            asm_fwd.max_pct_id_1d
        ),
        (2, 2, asm_rev.max_pct_id_1d)
    );
    assert!(
        asm_fwd
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 1 && m.pdb_chain == "E")
    );
    assert!(
        asm_rev
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 2 && m.pdb_chain == "E")
    );
    let comp: Vec<_> = rep_fwd
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code == AuditIssueCode::ParalogousSubunitCompetition)
        .collect();
    assert_eq!(comp.len(), 1);
    assert!(comp[0].message.contains("Chain #1") && comp[0].message.contains("Chain #2"));
    let cf_fwd = synthesize_colabfold_with_viability(
        &fx.handle.service,
        &fasta_fwd,
        ColabFoldSearchMode::UnpairedAndPaired,
        NonZeroU32::new(64).expect("64"),
        ParalogPairingStrategy::BestIdentity,
    )
    .expect("cf_fwd");
    assert_has_code_str(
        &cf_fwd.viability.all_diagnostics(),
        "PARALOGOUS_SUBUNIT_COMPETITION",
        "cf_fwd",
    );
}

#[test]
fn wave6_uniprot_header_lookup_sv_glued_suffix_ox_species_credit_and_uniref_prose() {
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let seq_c = "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\nUniRef100_Q9ZV48 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GS UniRef100_Q38997 DE TaxID=3702\nUniRef100_Q38997 {seq_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n#=GS UniRef100_P99999 DE TaxID=9606\nUniRef100_P99999 {seq_c}\n//\n"
    );
    let h = open_sto_vault(&sto);

    let fasta_pair = format!(
        ">sp|Q9ZV48|TPS11_ARATH Trehalose synthase OX=3702 GN=TPS11 PE=1 SV=1_cytosolic component\n{seq_a}\n\
         >sp|Q38997|KIN10_ARATH SnRK1 alpha1 OX=3702 GN=KIN10 PE=1 SV=2_catalytic subunit\n{seq_b}\n"
    );
    let mut q_pair = ConstructAuditQuery::new(&fasta_pair);
    q_pair.vault_name = Some("uniref30_2601.pvault");
    let rep_pair = h.service.audit_construct(&q_pair).expect("pair");
    assert_eq!(
        (
            rep_pair.chains[0].matched_accession.as_deref(),
            rep_pair.paired_species_count
        ),
        (Some("UniRef100_Q9ZV48"), 1)
    );
    assert_no_code_str(
        &rep_pair.all_diagnostics(),
        "MULTIMER_ZERO_PAIRED_SPECIES",
        "paired",
    );

    let seq_c_mut = format!("MWWWWW{}", &seq_c[6..]);
    let fasta_3 = format!(
        "{fasta_pair}>sp|P00001|UNPAIRED_ECOLI Unpaired OX=562 SV=1_extra_note\n{seq_c_mut}\n"
    );
    let mut q_3 = ConstructAuditQuery::new(&fasta_3);
    q_3.vault_name = Some("uniref30_2601.pvault");
    let rep_3 = h.service.audit_construct(&q_3).expect("3-chain");
    assert_eq!(rep_3.paired_species_count, 0);
    let zero_diag = rep_3
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditIssueCode::MultimerZeroPairedSpecies)
        .expect("zero");
    let rem = zero_diag.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("e.g., UniRef30")
            && rem.contains("uniref30_2601")
            && !rem.contains(".pvault")
    );
}

#[test]
fn schematic_template_mutations_and_domain_bounds_gate() {
    use crate::linkers_orthologs::{
        LabeledDomainSpan, evaluate_template_mutations_against_reference,
        normalize_non_overlapping_labeled_domains,
    };

    let wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAP";
    let h = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF99001.1\nP99999_HUMAN/1-35 {wt}\n//\n"
    ));

    let (orig1_b, orig2_b) = (wt.as_bytes()[4], wt.as_bytes()[12]);
    let (alt1_b, alt2_b) = (
        if orig1_b == b'A' { b'G' } else { b'A' },
        if orig2_b == b'A' { b'G' } else { b'A' },
    );
    let (orig1, orig2, alt1, alt2) = (
        char::from(orig1_b),
        char::from(orig2_b),
        char::from(alt1_b),
        char::from(alt2_b),
    );
    let mut_seq = mutate_ascii(wt, &[(4, alt1_b), (12, alt2_b)]);
    let rep = audit_fasta(&h.service, &format!(">P99999_HUMAN mut\n{mut_seq}"));
    assert!(rep.chains[0].template_mutations.is_empty());

    let (wt_res, mut_res) = (parse_res(wt), parse_res(&mut_seq));
    let muts = evaluate_template_mutations_against_reference(&mut_res, &wt_res);
    assert_eq!(muts.len(), 2);
    assert_eq!(
        (
            muts[0].pos_1based,
            muts[0].ref_residue,
            muts[0].alt_residue,
            muts[0].hgvs_short.as_str()
        ),
        (cpos(5), orig1, alt1, format!("{orig1}5{alt1}").as_str())
    );
    assert_eq!(
        (muts[1].pos_1based, muts[1].hgvs_short.as_str()),
        (cpos(13), format!("{orig2}13{alt2}").as_str())
    );

    let many_subs: Vec<_> = (0..9)
        .map(|i| (i, if wt.as_bytes()[i] == b'A' { b'G' } else { b'A' }))
        .collect();
    let many_res = parse_res(&mutate_ascii(wt, &many_subs));
    assert!(evaluate_template_mutations_against_reference(&many_res, &wt_res).is_empty());

    let norm = normalize_non_overlapping_labeled_domains(
        vec![cspan(25, 40), cspan(1, 20), cspan(15, 30), cspan(50, 999)]
            .into_iter()
            .map(|span| LabeledDomainSpan {
                span,
                family_name: None,
                canonical_len_bounds: None,
            })
            .collect(),
        60,
    );
    assert_eq!(
        norm.into_iter().map(|d| d.span).collect::<Vec<_>>(),
        vec![cspan(1, 20), cspan(25, 40), cspan(50, 60)]
    );
}

#[test]
fn batch4_multimer_already_solved_requires_all_subunits_and_operon_ignores_raw_seq_id() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let mk_h = |chain_id: u32, acc: &str, pct: u8, cov: u8| P3dStructuralSearchHitDto {
        pct_id_1d: pct,
        pct_id_3di: pct,
        cov_query: cov,
        cov_target: cov,
        matches_1d: u16::from(pct),
        bit_score: 200.0,
        tm_score: 0.85,
        superposed_rmsd_angstroms: Some(1.5),
        lddt: Some(0.85),
        ..make_pdb_hit(chain_id, acc, 100)
    };
    let chains = vec![
        ParsedFastaChain {
            chain_id: 1,
            header: "Q1".to_owned(),
            raw_header: "Q1".to_owned(),
            residues: parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK"),
            termini: SequenceTermini::default(),
        },
        ParsedFastaChain {
            chain_id: 2,
            header: "Q2".to_owned(),
            raw_header: "Q2".to_owned(),
            residues: parse_res("MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPK"),
            termini: SequenceTermini::default(),
        },
    ];
    let mut csr1 = ChainStructuralHitCsr::with_chain_capacity(2);
    csr1.push_chain_hits(vec![mk_h(1, "1XYZ_A", 95, 95)]);
    csr1.push_chain_hits(vec![mk_h(2, "1XYZ_B", 25, 30)]);
    assert_eq!(
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &csr1, None)
            .novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );

    let mut csr2 = ChainStructuralHitCsr::with_chain_capacity(2);
    csr2.push_chain_hits(vec![mk_h(1, "1XYZ_A", 95, 95), mk_h(3, "2XYZ_A", 88, 88)]);
    csr2.push_chain_hits(vec![mk_h(2, "1XYZ_B", 25, 30), mk_h(4, "2XYZ_B", 85, 85)]);
    let eval2 =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &csr2, None);
    assert_eq!(
        (
            eval2.novelty_status,
            eval2.shared_pdb_assemblies[0].pdb_id.as_str()
        ),
        (ConstructNoveltyStatus::AlreadySolved, "2XYZ")
    );

    // Operon proximity ignores raw adjacent SeqIds when RefSeq serials are distant
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Fam1\n#=GS WP_012345678.1 DE TaxID=562\nWP_012345678.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Fam2\n#=GS WP_099999999.1 DE TaxID=562\nWP_099999999.1 {seq_b}\n//\n"
    );
    let h = open_sto_vault(&sto);
    let fasta = format!(">Q1\n{seq_a}\n>Q2\n{seq_b}\n");
    let rep = audit_fasta(&h.service, &fasta);
    assert_eq!((rep.paired_species_count, rep.operon_pair_count), (1, 0));
    let cf = synthesize_colabfold_with_viability(
        &h.service,
        &fasta,
        ColabFoldSearchMode::UnpairedAndPaired,
        NonZeroU32::new(16).expect("16"),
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

// --- Multidomain Chimera Topology, ResidueMap, Disulfide Gating & Rebase ---

fn make_chimera_hit(
    cluster_id: u32,
    start_1: u16,
    end_1: u16,
    start_pos: u16,
    ops: Vec<DeltaOp>,
) -> TransitiveClusterHit {
    let span_len = end_1.saturating_sub(start_1).saturating_add(1);
    TransitiveClusterHit {
        centroid_seq_id: SeqId::new(cluster_id.saturating_add(1)).expect("sid"),
        pct_id_to_query: 90,
        pct_id_aligned: 90,
        core_pct_id: 90,
        cov_query: 80,
        cov_target: 80,
        query_span: cspan(start_1, end_1),
        cigar: format!("{span_len}="),
        query_to_centroid: SequenceDelta { start_pos, ops },
        ..default_transitive_hit(cluster_id, span_len)
    }
}

fn make_proj_from_pairs(
    atoms_len: usize,
    construct_len: usize,
    pairs: &[(usize, usize)],
) -> AtomConstructProjection {
    let (mut atom_to_construct, mut construct_to_atom) =
        (vec![None; atoms_len], vec![None; construct_len]);
    for &(a, q) in pairs {
        (atom_to_construct[a], construct_to_atom[q]) = (
            ConstructPos0::try_from_usize(q),
            ModelAtomIdx0::try_from_usize(a),
        );
    }
    AtomConstructProjection {
        atom_to_construct,
        construct_to_atom,
        is_identity: false,
    }
}

fn minimal_chain_report(seq_len: usize) -> ConstructAuditReportDto {
    make_minimal_report(vec![default_stub_chain("TEST_CHIMERA", seq_len)])
}

#[test]
fn test_domain_topology_extraction_monomer_and_discontinuous_cover() {
    // 1. Monomer fast path (< 45 aa query insertions) -> Contiguous
    let mono = make_chimera_hit(
        1,
        1,
        200,
        0,
        vec![
            DeltaOp::Match { len: nz16(100) },
            DeltaOp::Delete { len: nz16(12) },
            DeltaOp::Match { len: nz16(88) },
        ],
    );
    let mono_topo = extract_effective_domain_topology(&mono, 200);
    assert!(!mono_topo.is_discontinuous() && mono_topo.segments() == [cspan(1, 200)]);

    // 2. ADRB2-T4L: strip interior micro-islands -> Discontinuous([1..=230, 391..=492]) + T4L cover
    let adrb2_hit = make_chimera_hit(
        2,
        1,
        492,
        0,
        vec![
            DeltaOp::Match { len: nz16(230) },
            DeltaOp::Delete { len: nz16(35) },
            DeltaOp::Match { len: nz16(8) },
            DeltaOp::Delete { len: nz16(42) },
            DeltaOp::Match { len: nz16(3) },
            DeltaOp::Delete { len: nz16(30) },
            DeltaOp::Match { len: nz16(11) },
            DeltaOp::Delete { len: nz16(31) },
            DeltaOp::Match { len: nz16(102) },
        ],
    );
    let adrb2_topo = extract_effective_domain_topology(&adrb2_hit, 492);
    assert!(
        adrb2_topo.is_discontinuous() && adrb2_topo.segments() == [cspan(1, 230), cspan(391, 492)]
    );
    assert_eq!(
        find_uncovered_domain_segments(&[&adrb2_hit], 492, 45, 3),
        vec![(230, 390)]
    );
    let t4l_hit = make_chimera_hit(3, 231, 390, 230, vec![DeltaOp::Match { len: nz16(160) }]);
    assert_eq!(
        select_non_overlapping_domain_cover(&[adrb2_hit, t4l_hit], 492).len(),
        2
    );
}

#[test]
fn test_domain_topology_extraction_terminal_and_sub_twilight() {
    // GFP-KRAS terminal 1M dots stripped; legitimate 12-aa terminal helix (< 25 aa gap) preserved
    let gfp_noisy = make_chimera_hit(
        4,
        1,
        346,
        0,
        vec![
            DeltaOp::Match { len: nz16(247) },
            DeltaOp::Delete { len: nz16(50) },
            DeltaOp::Match { len: nz16(1) },
            DeltaOp::Delete { len: nz16(47) },
            DeltaOp::Match { len: nz16(1) },
        ],
    );
    let gfp_topo = extract_effective_domain_topology(&gfp_noisy, 421);
    assert!(!gfp_topo.is_discontinuous() && gfp_topo.segments() == [cspan(1, 247)]);
    assert_eq!(
        find_uncovered_domain_segments(&[&gfp_noisy], 421, 45, 3),
        vec![(247, 421)]
    );

    let term_helix = make_chimera_hit(
        5,
        1,
        177,
        0,
        vec![
            DeltaOp::Match { len: nz16(150) },
            DeltaOp::Delete { len: nz16(15) },
            DeltaOp::Match { len: nz16(12) },
        ],
    );
    let term_topo = extract_effective_domain_topology(&term_helix, 177);
    assert!(!term_topo.is_discontinuous() && term_topo.segments()[0].end_1based() == 177);

    // Sub-twilight SW over-extension stripped vs uniform 20% remote homolog preserved
    let sub_tw = make_chimera_hit(
        6,
        1,
        404,
        0,
        vec![
            DeltaOp::Match { len: nz16(243) },
            DeltaOp::Delete { len: nz16(18) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 10],
            },
            DeltaOp::Delete { len: nz16(19) },
            DeltaOp::Match { len: nz16(12) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 90],
            },
            DeltaOp::Delete { len: nz16(12) },
        ],
    );
    let trimmed = extract_effective_domain_topology(&sub_tw, 421);
    assert!(!trimmed.is_discontinuous() && trimmed.segments() == [cspan(1, 243)]);

    let remote = make_chimera_hit(
        7,
        1,
        360,
        0,
        vec![
            DeltaOp::Match { len: nz16(30) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 120],
            },
            DeltaOp::Delete { len: nz16(50) },
            DeltaOp::Match { len: nz16(30) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 130],
            },
        ],
    );
    let remote_topo = extract_effective_domain_topology(&remote, 360);
    assert!(remote_topo.is_discontinuous() && remote_topo.segments().len() == 2);
}

#[test]
fn test_domain_topology_extraction_midpoint_and_pdom_clamping() {
    // Global flattened midpoint clamping + .pdom 4-aa boundary touch clamping
    let adrb2_c = make_chimera_hit(
        10,
        1,
        492,
        0,
        vec![
            DeltaOp::Match { len: nz16(230) },
            DeltaOp::Delete { len: nz16(152) },
            DeltaOp::Match { len: nz16(110) },
        ],
    );
    let t4l_c = make_chimera_hit(11, 230, 389, 229, vec![DeltaOp::Match { len: nz16(160) }]);
    let topos = compute_domain_cover_topologies(&[&adrb2_c, &t4l_c], 492);
    assert!(topos.len() == 2 && topos[0].0.is_discontinuous() && !topos[1].0.is_discontinuous());
    let mut flat: Vec<_> = topos
        .iter()
        .flat_map(|(_, m)| {
            m.segments()
                .iter()
                .map(|s| (s.construct_start0, s.construct_end0()))
        })
        .collect();
    flat.sort_unstable();
    assert!(flat.len() == 3 && flat.windows(2).all(|p| p[0].1 <= p[1].0));

    let norm = normalize_non_overlapping_labeled_domains(
        vec![
            LabeledDomainSpan {
                span: cspan(1, 238),
                family_name: Some("PF01353".to_owned()),
                canonical_len_bounds: None,
            },
            LabeledDomainSpan {
                span: cspan(235, 402),
                family_name: Some("PF00071".to_owned()),
                canonical_len_bounds: None,
            },
        ],
        421,
    );
    assert_eq!(norm.len(), 2);
    assert_eq!(
        (
            norm[0].family_name.as_deref(),
            norm[1].family_name.as_deref()
        ),
        (Some("PF01353"), Some("PF00071"))
    );
    assert!(norm[0].span.end_1based() < norm[1].span.start_1based());
}

#[test]
fn test_domain_residue_map_totality_and_excision_seam() {
    // Discontinuous map bijection, excision seam, span split, 5-col window, intervals
    let map = DomainResidueMap::from_segments_0based(&[(10, 60), (220, 270)], 300);
    assert!(map.domain_len() == 100 && !map.is_contiguous());
    for l0 in 0..100 {
        let q0 = map.local_to_construct0(l0).expect("q0");
        assert_eq!(map.construct0_to_local(q0), Some(l0));
    }
    assert_eq!(map.construct0_to_local(100), None);
    assert!(
        map.are_contiguous_in_construct(45, 49)
            && map.are_contiguous_in_construct(50, 54)
            && !map.are_contiguous_in_construct(48, 52)
    );
    assert_eq!(
        map.project_local_span_to_construct_segments(cspan(41, 60), 300),
        vec![cspan(51, 60), cspan(221, 230)]
    );
    let col_map: Vec<Option<usize>> = (0..100).map(Some).collect();
    assert!(has_clean_5col_window_with_map(&col_map, 25, Some(&map)).is_some());
    assert!(
        has_clean_5col_window_with_map(&col_map, 49, Some(&map)).is_none()
            && has_clean_5col_window_with_map(&col_map, 50, Some(&map)).is_none()
    );
    let cols: Vec<Option<CentroidCol0>> = (0..100).map(CentroidCol0::try_from_usize).collect();
    assert_eq!(
        aligned_intervals_from_cols_with_map(Some(&cols), &map, 45),
        vec![(10, 60), (220, 270)]
    );
}

#[test]
fn test_local_register_disulfide_gating_identity_flank_and_indel() {
    // Local-register disulfide gating: identity, 40% vs 30% flank, indel
    let seq20 = [Residue::A; 20];
    assert!(
        AtomConstructProjection::<Construct>::identity(20).has_confident_disulfide_local_register(
            10,
            10,
            DisulfideLocalRegisterCtx {
                template_residues: &seq20,
                construct_residues: &seq20,
                canon_gaps: &[],
                modeled_q_bounds: (0, 19),
                seg_q_bounds: (0, 20),
            },
        )
    );

    let (mut tmpl, mut query) = ([Residue::A; 25], [Residue::L; 25]);
    (tmpl[12], query[12]) = (Residue::C, Residue::C);
    for idx in [8, 9, 14, 15] {
        query[idx] = Residue::A;
    }
    let proj = make_proj_from_pairs(25, 25, &(0..25).map(|i| (i, i)).collect::<Vec<_>>());
    assert!(proj.has_confident_disulfide_local_register(
        12,
        12,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl,
            construct_residues: &query,
            canon_gaps: &[],
            modeled_q_bounds: (0, 24),
            seg_q_bounds: (0, 25),
        },
    ));
    query[15] = Residue::L;
    assert!(!proj.has_confident_disulfide_local_register(
        12,
        12,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl,
            construct_residues: &query,
            canon_gaps: &[],
            modeled_q_bounds: (0, 24),
            seg_q_bounds: (0, 25),
        },
    ));

    let (tmpl_i, query_i) = ([Residue::A; 24], [Residue::A; 25]);
    let indel_pairs: Vec<_> = (0..12)
        .map(|i| (i, i))
        .chain((12..24).map(|i| (i, i + 1)))
        .collect();
    assert!(
        !make_proj_from_pairs(24, 25, &indel_pairs).has_confident_disulfide_local_register(
            12,
            13,
            DisulfideLocalRegisterCtx {
                template_residues: &tmpl_i,
                construct_residues: &query_i,
                canon_gaps: &[],
                modeled_q_bounds: (0, 24),
                seg_q_bounds: (0, 25),
            },
        )
    );
}

#[test]
fn test_local_register_disulfide_gating_crystal_gap_and_unmodeled_tag() {
    let tmpl_i = [Residue::A; 24];
    let seq20 = [Residue::A; 20];
    let gap_runs = [PolymerGapRun {
        atom_idx: 12,
        missing_residues: 3,
    }];
    let crystal_pairs: Vec<_> = (0..12)
        .map(|i| (i, i))
        .chain((12..24).map(|i| (i, i + 3)))
        .collect();
    assert!(
        make_proj_from_pairs(24, 27, &crystal_pairs).has_confident_disulfide_local_register(
            12,
            15,
            DisulfideLocalRegisterCtx {
                template_residues: &tmpl_i,
                construct_residues: &[Residue::A; 27],
                canon_gaps: &gap_runs,
                modeled_q_bounds: (0, 26),
                seg_q_bounds: (0, 27),
            },
        )
    );

    let tagged_pairs: Vec<_> = (0..20).map(|i| (i, i + 10)).collect();
    assert!(
        make_proj_from_pairs(20, 30, &tagged_pairs).has_confident_disulfide_local_register(
            0,
            10,
            DisulfideLocalRegisterCtx {
                template_residues: &seq20,
                construct_residues: &[Residue::A; 30],
                canon_gaps: &[],
                modeled_q_bounds: (10, 29),
                seg_q_bounds: (0, 30),
            },
        )
    );
}

#[test]
fn test_coherence_rule38_projected_domains_and_enum_niche() {
    assert_eq!(
        (
            core::mem::size_of::<CoherenceViolationKind>(),
            core::mem::size_of::<Option<CoherenceViolationKind>>()
        ),
        (1, 1)
    );

    let mut rep = minimal_chain_report(421);
    rep.chains[0].surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("2QLE_B+9IAY_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(92),
        buried_free_cysteines_count: 4,
        exposed_free_cysteines_total_count: 1,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(370),
            hse_up: 3,
            coord_8a: 5,
        }],
        disulfide_pairs_total_count: 1,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(48),
            res_j_1based: cpos(70),
            cb_distance_a: 3.9,
            ca_distance_a: 5.4,
        }],
        projected_domains: vec![
            mk_domain(1, 238, "2QLE_B", Some(StructureSource::WwPdb), 99, 229),
            mk_domain(254, 421, "9IAY_A", Some(StructureSource::WwPdb), 99, 161),
        ],
        ..ChainSurfaceAuditDto::default()
    });
    rep.status = ConstructPreFlightStatus::NoIssuesFound;
    rep.chains[0].status = ConstructPreFlightStatus::NoIssuesFound;
    assert_coherent(&rep, "valid_composite");
    rep.chains[0]
        .surface_audit
        .as_mut()
        .expect("sa")
        .projected_domains[1]
        .query_span = cspan(254, 450);
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::InvalidCoordinateSpan)
    );
}

fn make_projected_dom_fixture(
    tpl: &Arc<PrecomputedCluster3d>,
    cargo_len: usize,
    s0: usize,
    e0: usize,
    acc: &str,
) -> crate::structural_model::ProjectedDomain3d {
    use crate::chain_eval::holo_propagate::VettedCofactorContactsBuf;
    use crate::structural_model::ProjectedDomain3d;
    use pvault_core::types::ModelAtom;

    let map = DomainResidueMap::from_segments_0based(&[(s0, e0)], cargo_len);
    let topo = map.to_topology_span(cargo_len).expect("topo");
    let span = match topo {
        DomainTopologySpan::Contiguous(sp) => sp,
        DomainTopologySpan::Discontinuous(ref segs) => segs[0],
    };
    ProjectedDomain3d {
        topology: topo,
        residue_map: map,
        template: Arc::clone(tpl),
        projection: AtomConstructProjection {
            construct_to_atom: vec![None; e0 - s0],
            atom_to_construct: vec![None; 20],
            is_identity: false,
        },
        vetted_cofactor_contacts: VettedCofactorContactsBuf::default(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: vec![s0 + 2],
        provenance_segments: vec![ProjectedDomainTemplateDto {
            query_span: span,
            template_accession: acc.to_owned(),
            template_source: Some(StructureSource::WwPdb),
            mapped_residues: 90,
            identity_pct: 95,
        }],
        per_res_hse: Vec::new(),
        max_sap_8a: 0.0,
        atom_topo_mask: FrameMask::<ModelAtom>::from_vec(vec![false; 20]),
        fold_authority: GlobularFoldAuthority::GlobularCompact,
    }
}

fn build_composite_rebase_fixture(cargo_len: usize) -> ChainStructuralModel {
    let dom_seq = [Residue::A; 20];
    let deg = std::f32::consts::PI / 180.0;
    let atoms = synthesize_ideal_backbone(
        &dom_seq,
        &[(-57.0 * deg, -47.0 * deg, std::f32::consts::PI); 20],
    );
    let tpl = Arc::new(build_synthetic_precomputed_3d(&dom_seq, atoms, None));
    let dom_a = make_projected_dom_fixture(&tpl, cargo_len, 0, 100, "6L27_A");
    let dom_b = make_projected_dom_fixture(&tpl, cargo_len, 115, 215, "9IAY_A");
    let mut pocket_vec = vec![false; cargo_len];
    pocket_vec[125] = true;
    ChainStructuralModel {
        surface_audit: Some(ChainSurfaceAuditDto {
            max_sap_8a: 0.45,
            folded_surface_residues_count: 140,
            disulfide_pairs: vec![DisulfideCysPairDto {
                res_i_1based: cpos(20),
                res_j_1based: cpos(75),
                cb_distance_a: 3.9,
                ca_distance_a: 5.4,
            }],
            disulfide_pairs_total_count: 1,
            exposed_free_cysteines: vec![ExposedFreeCysDto {
                residue_1based: cpos(130),
                hse_up: 3,
                coord_8a: 5,
            }],
            exposed_free_cysteines_total_count: 1,
            metal_coordinated_cysteines_count: 1,
            metal_coordinated_residues: vec![cpos(160)],
            template_accession: Some("6L27_A+9IAY_A".to_owned()),
            template_source: Some(StructureSource::WwPdb),
            template_coverage_pct: Some(90),
            projected_domains: vec![
                dom_a.provenance_segments[0].clone(),
                dom_b.provenance_segments[0].clone(),
            ],
            ..ChainSurfaceAuditDto::default()
        }),
        domains: vec![dom_a, dom_b],
        cofactor_pocket_mask: FrameMask::from_vec(pocket_vec),
        disulfide_bonded_cys_1based: vec![cpos(20), cpos(75)],
        redox_occupied_cys_1based: vec![cpos(20), cpos(75), cpos(160)],
        raw_tail_exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(218),
            hse_up: 2,
            coord_8a: 4,
        }],
        ..ChainStructuralModel::default()
    }
}

#[test]
fn test_structural_model_composite_rebase_and_coherence() {
    let (cargo_len, offset0) = (220usize, 40usize);
    let expressed_len = cargo_len + offset0;
    let mut model = build_composite_rebase_fixture(cargo_len);
    model.rebase_construct_positions(offset0, expressed_len);

    assert_eq!(
        (
            model.domains[0].provenance_segments[0].query_span,
            model.domains[1].provenance_segments[0].query_span
        ),
        (cspan(41, 140), cspan(156, 255))
    );
    assert_eq!(
        (
            &model.domains[0].propagated_metal_cys_construct_indices,
            &model.domains[1].propagated_metal_cys_construct_indices
        ),
        (&vec![42], &vec![157])
    );
    assert_eq!(
        (
            &model.disulfide_bonded_cys_1based,
            &model.redox_occupied_cys_1based
        ),
        (
            &vec![cpos(60), cpos(115)],
            &vec![cpos(60), cpos(115), cpos(200)]
        )
    );
    assert_eq!(
        (
            model.raw_tail_exposed_free_cysteines.len(),
            model.raw_tail_exposed_free_cysteines[0].residue_1based
        ),
        (1, cpos(258))
    );
    assert!(
        model.cofactor_pocket_mask.as_bool_slice().len() == expressed_len
            && model.cofactor_pocket_mask.as_bool_slice()[165]
            && !model.cofactor_pocket_mask.as_bool_slice()[125]
    );

    let surf = model.surface_audit.expect("rebased");
    assert_eq!(
        (
            surf.disulfide_pairs.len(),
            surf.disulfide_pairs[0].res_i_1based,
            surf.disulfide_pairs[0].res_j_1based,
            surf.disulfide_pairs_total_count
        ),
        (1, cpos(60), cpos(115), 1)
    );
    assert_eq!(
        (
            surf.exposed_free_cysteines.len(),
            surf.exposed_free_cysteines[0].residue_1based,
            surf.exposed_free_cysteines_total_count
        ),
        (1, cpos(170), 1)
    );
    assert_eq!(
        (
            &surf.metal_coordinated_residues,
            surf.projected_domains[0].query_span,
            surf.projected_domains[1].query_span
        ),
        (&vec![cpos(200)], cspan(41, 140), cspan(156, 255))
    );
    let mut rep2 = minimal_chain_report(expressed_len);
    rep2.chains[0].surface_audit = Some(surf);
    rep2.status = ConstructPreFlightStatus::NoIssuesFound;
    rep2.chains[0].status = ConstructPreFlightStatus::NoIssuesFound;
    assert_coherent(&rep2, "rebased_composite");
}

// --- PR1: 3D Template Authority, Stage-5 Promotion & Asymmetric Homomers ---

const VHH_BASE_110: &str = concat!(
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYY",
    "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADKGRYWGQGTQV"
);
const FAB_H_105: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY",
    "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFC"
);
const FAB_L_105: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPS",
    "RFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVC"
);

fn p3d_chain_with_anchors(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    res_a: Option<f32>,
    atoms: &[BackboneResidueAtoms],
    extra_anchors: &[u16],
) -> P3dChainInput {
    let residues = parse_res(seq);
    assert_eq!(residues.len(), atoms.len());
    let mut frame0 = AnchoredTorsionFrame::from_cartesian_with_gaps_and_anchors(
        &residues,
        atoms,
        None,
        &[],
        extra_anchors,
    )
    .expect("frame");
    frame0.quality_q = vec![88u8; atoms.len()];
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: acc.to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, u16::try_from(atoms.len()).expect("len")).expect("span"),
        resolution: res_a.and_then(ExperimentalResolution::from_angstroms),
        source: StructureSource::WwPdb,
        col0_quality_q: 88,
        col1_worst_quality_q: 88,
        states_3di: extract_3di_sequence(atoms),
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn mk_hit(
    chain_id: u32,
    acc: &str,
    pct_id_1d: u8,
    cov_query: u8,
    aln_len: u32,
    tm_score: f32,
) -> P3dStructuralSearchHitDto {
    let end1 = u16::try_from(aln_len.clamp(1, u32::from(u16::MAX))).unwrap_or(100);
    P3dStructuralSearchHitDto {
        secondary_accession: None,
        mean_plddt: Some(88),
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        license: "CC0-1.0".to_owned(),
        bit_score: 250.0,
        e_value: 1e-30,
        pct_id_1d,
        pct_id_3di: 80,
        cov_query,
        cov_target: cov_query,
        aln_len,
        tm_score,
        superposed_rmsd_angstroms: Some(1.0),
        ..make_pdb_hit(chain_id, acc, end1)
    }
}

fn place_residue_at(ca: [f32; 3], flip_y: bool) -> BackboneResidueAtoms {
    let s = if flip_y { -1.0_f32 } else { 1.0_f32 };
    BackboneResidueAtoms {
        n: [ca[0] - 1.2 * s, ca[1] - 0.8 * s, ca[2]],
        ca,
        c: [ca[0] + 1.2 * s, ca[1] - 0.8 * s, ca[2]],
        o: [ca[0] + 1.4 * s, ca[1] - 2.0 * s, ca[2] - 0.1],
        cb: [ca[0], ca[1] + 0.88 * s, ca[2] + 1.25],
    }
}

fn make_cys_pair_atoms(
    seq: &str,
    c1_idx0: usize,
    c2_idx0: usize,
    close: bool,
) -> Vec<BackboneResidueAtoms> {
    let mut atoms = synthesize_compact_globular_backbone(&parse_res(seq));
    let (p1, p2) = if close {
        ([0.0, 0.0, 0.0], [0.0, 5.2, 0.0])
    } else {
        ([-35.0, 0.0, 0.0], [35.0, 0.0, 0.0])
    };
    (atoms[c1_idx0], atoms[c2_idx0]) = (place_residue_at(p1, false), place_residue_at(p2, true));
    atoms
}

fn run_core_audit(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
    per_chain_hits: &ChainStructuralHitCsr,
    cluster_pin: ClusterPin,
) -> ConstructAuditReportDto {
    let parsed = parse_audit_chains_tolerant(fasta);
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    let prepared = crate::AuditSvc(svc)
        .prepare_chain_states_for_audit(&parsed, cluster_pin, None, None)
        .expect("prep");
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters_prepared(&prepared, cluster_pin, None, q.pass_mode, None)
        .expect("search");
    crate::AuditSvc(svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            precomputed_partitions: None,
            input_issues: &[],
            batch_findings: &[],
            dna_translations: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            pass1_reuse_provenance: &search.pass1_reuse_provenance,
            primary_bundles: &[],
            per_chain_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            avoid_enzymes: &[],
            cluster_pin,
            explicit_pin_mismatch: None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
            invalid_entry_indices: &[],
        })
        .expect("audit core")
}

#[test]
fn pr1_req1_multimer_already_solved_promotes_cocomplex_template_and_interchain_disulfide() {
    let sto = format!(
        "{}{}",
        make_deep_cluster_sto("FAB_H_FAM", "FAB_H", FAB_H_105, &[]),
        make_deep_cluster_sto("FAB_L_FAM", "FAB_L", FAB_L_105, &[])
    );
    let lc_trunc = &FAB_L_105[..104];
    let mut atoms_h = synthesize_compact_globular_backbone(&parse_res(FAB_H_105));
    let mut atoms_l = shift_atoms(
        &synthesize_compact_globular_backbone(&parse_res(FAB_L_105)),
        [0.0, 5.0, 0.0],
    );
    (atoms_h[104], atoms_l[104]) = (
        place_residue_at([0.0, 0.0, 0.0], false),
        place_residue_at([0.0, 5.2, 0.0], true),
    );
    let atoms_6k0y = synthesize_compact_globular_backbone(&parse_res(lc_trunc));

    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            p3d_chain_with_anchors(
                "6K0Y_B",
                Some("FAB_L"),
                lc_trunc,
                Some(1.2),
                &atoms_6k0y,
                &[],
            ),
            p3d_chain_with_anchors(
                "5DK3_H",
                Some("FAB_H"),
                FAB_H_105,
                Some(2.5),
                &atoms_h,
                &[104],
            ),
            p3d_chain_with_anchors(
                "5DK3_L",
                Some("FAB_L"),
                FAB_L_105,
                Some(2.5),
                &atoms_l,
                &[104],
            ),
        ],
    );
    let p3d = h.service.structure_vault().expect("p3d");
    let cid = |sel: &str| {
        p3d.resolve_primary_chain_id_for_selector(sel)
            .expect(sel)
            .get()
    };
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    hits.push_chain_hits(vec![mk_hit(cid("5DK3_H"), "5DK3_H", 100, 100, 105, 0.96)]);
    hits.push_chain_hits(vec![
        mk_hit(cid("6K0Y_B"), "6K0Y_B", 100, 99, 104, 0.96),
        mk_hit(cid("5DK3_L"), "5DK3_L", 100, 100, 105, 0.96),
    ]);

    let rep = run_core_audit(
        &h.service,
        &format!(">FAB_H\n{FAB_H_105}\n>FAB_L\n{FAB_L_105}\n"),
        ConstructCompartmentIntent::Secreted,
        &hits,
        ClusterPin::None,
    );
    assert_eq!(
        (
            rep.novelty_status,
            rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str())
        ),
        (ConstructNoveltyStatus::AlreadySolved, Some("5DK3"))
    );
    let lc_surf = rep.chains[1].surface_audit.as_ref().expect("lc_surf");
    assert_eq!(lc_surf.template_accession.as_deref(), Some("5DK3_L"));
    assert!(
        lc_surf.interchain_disulfide_cysteines_count >= 1
            && !rep.has_issue_code(AuditIssueCode::OddCysteineCountSecreted)
    );
    let lc_mass = rep.chains[1].exact_mass.as_ref().expect("lc_exact_mass");
    let lc_note = lc_mass
        .interchain_disulfide_mass_note
        .as_deref()
        .expect("inter-chain disulfide mass caveat note must be populated on 5DK3_L");
    assert!(lc_note.contains("intra-chain disulfides only"));
    assert!(lc_note.contains("-1.008 Da"));
    assert!(lc_note.contains("+62.5 M^-1 cm^-1"));
    assert_coherent(&rep, "reconciled_multimer");
}

fn build_pr1_monomer_pin_fixture() -> (TestVaultHandle, ChainStructuralHitCsr) {
    let sto = make_deep_cluster_sto("VHH_FAM", "VHH_Q", VHH_BASE_110, &[]);
    let cys: Vec<usize> = VHH_BASE_110
        .bytes()
        .enumerate()
        .filter_map(|(i, b)| (b == b'C').then_some(i))
        .collect();
    assert_eq!(cys.len(), 2);
    let anchors = [
        u16::try_from(cys[0]).expect("u16"),
        u16::try_from(cys[1]).expect("u16"),
    ];
    let seq_6y0e = mutate_ascii(VHH_BASE_110, &[(5, b'D'), (6, b'N')]);

    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            p3d_chain_with_anchors(
                "6Y0E_B",
                Some("VHH_Q"),
                &seq_6y0e,
                Some(1.2),
                &make_cys_pair_atoms(&seq_6y0e, cys[0], cys[1], false),
                &anchors,
            ),
            p3d_chain_with_anchors(
                "3K1K_A",
                Some("VHH_Q"),
                VHH_BASE_110,
                Some(2.2),
                &make_cys_pair_atoms(VHH_BASE_110, cys[0], cys[1], true),
                &anchors,
            ),
        ],
    );
    let cid_3k1k = h
        .service
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("3K1K_A")
        .expect("3K1K_A")
        .get();
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(1);
    hits.push_chain_hits(vec![mk_hit(cid_3k1k, "3K1K_A", 100, 100, 110, 0.98)]);
    (h, hits)
}

#[test]
fn pr1_req1_monomer_already_solved_promotes_exact_template_and_preserves_pins() {
    let (h, hits) = build_pr1_monomer_pin_fixture();
    let fasta = format!(">VHH_Q\n{VHH_BASE_110}\n");
    let rep = run_core_audit(
        &h.service,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::None,
    );
    let surf = rep.chains[0].surface_audit.as_ref().expect("surf");
    assert_eq!(
        (rep.novelty_status, surf.template_accession.as_deref()),
        (ConstructNoveltyStatus::AlreadySolved, Some("3K1K_A"))
    );
    assert!(
        surf.disulfide_pairs_total_count >= 1
            && rep.has_issue_code(AuditIssueCode::DisulfideInCytosolic)
    );
    assert_coherent(&rep, "reconciled_monomer");

    let rep_pinned = run_core_audit(
        &h.service,
        &format!(">6Y0E_B\n{VHH_BASE_110}\n"),
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::None,
    );
    assert_eq!(
        rep_pinned.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("6Y0E_B")
    );
    assert_coherent(&rep_pinned, "pinned");

    let forced_cid = ClusterId::new(rep.chains[0].cluster_id.expect("cid")).expect("valid");
    let rep_forced = run_core_audit(
        &h.service,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::UserExplicit(forced_cid),
    );
    // Own-cluster explicit pin still reconciles exact-WT monomer to solved 3K1K_A template (Item 7)
    assert_eq!(
        rep_forced.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("3K1K_A")
    );
    assert!(check_report_coherence(&rep_forced).is_empty());

    let rep_suite = run_core_audit(
        &h.service,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::AutoSeededForSuite(forced_cid),
    );
    assert_eq!(
        rep_suite.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("3K1K_A")
    );
    assert_coherent(&rep_suite, "suite_pin");
}

#[test]
fn pr1_req2_zero_cov_query_rejected_and_req3_cterm_nterm_rebase() {
    let (z1, z2) = (
        mk_hit(1, "1ABC_A", 35, 0, 50, 0.65),
        mk_hit(2, "2DEF_A", 80, 0, 30, 0.42),
    );
    assert!(!passes_monomer_pdb_novelty_floor(&z1) && !passes_monomer_pdb_novelty_floor(&z2));
    let mut mono_csr = ChainStructuralHitCsr::with_chain_capacity(1);
    mono_csr.push_chain_hits(vec![z1, z2]);
    let mono_eval =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &mono_csr, None);
    assert!(
        mono_eval.novelty_status == ConstructNoveltyStatus::NovelMonomer
            && mono_eval.shared_pdb_assemblies.is_empty()
    );

    let mut multi_csr = ChainStructuralHitCsr::with_chain_capacity(2);
    multi_csr.push_chain_hits(vec![mk_hit(1, "1ABC_A", 95, 0, 40, 0.72)]);
    multi_csr.push_chain_hits(vec![mk_hit(2, "1ABC_B", 95, 0, 40, 0.72)]);
    let multi_eval =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &multi_csr, None);
    assert!(
        multi_eval.novelty_status == ConstructNoveltyStatus::NovelComplex
            && multi_eval.shared_pdb_assemblies.is_empty()
    );
    assert!(passes_monomer_pdb_novelty_floor(&mk_hit(
        3, "3GHI_A", 40, 1, 50, 0.58
    )));

    let mut pocket = vec![false; 80];
    (pocket[10], pocket[42]) = (true, true);
    let mut model = ChainStructuralModel {
        cofactor_pocket_mask: FrameMask::<Construct>::from_vec(pocket),
        disulfide_bonded_cys_1based: vec![cpos(15), cpos(55)],
        redox_occupied_cys_1based: vec![cpos(15), cpos(55)],
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(0, 180);
    assert!(
        model.cofactor_pocket_mask.as_bool_slice().len() == 180
            && model.cofactor_pocket_mask.as_bool_slice()[10]
            && model.cofactor_pocket_mask.as_bool_slice()[42]
            && !model.cofactor_pocket_mask.as_bool_slice()[150]
    );
    assert_eq!(model.redox_occupied_cys_1based, vec![cpos(15), cpos(55)]);

    model.rebase_construct_positions(25, 205);
    assert!(
        model.cofactor_pocket_mask.as_bool_slice().len() == 205
            && !model.cofactor_pocket_mask.as_bool_slice()[10]
            && model.cofactor_pocket_mask.as_bool_slice()[35]
            && model.cofactor_pocket_mask.as_bool_slice()[67]
    );
    assert_eq!(model.redox_occupied_cys_1based, vec![cpos(40), cpos(80)]);
    assert!(model.primary_template().is_none());
}

#[test]
fn pr1_req1_asymmetric_homomer_and_differently_tagged_copies_permutation_invariance() {
    let sto = make_deep_cluster_sto("HOM_FAM", "HOM_Q", FAB_L_105, &[]);
    let seq_6k0y = mutate_ascii(&FAB_L_105[..101], &[(3, b'A'), (4, b'E')]);
    let seq_5dk3_a = &FAB_L_105[..80];
    let atoms_5dk3_b = shift_atoms(
        &synthesize_compact_globular_backbone(&parse_res(FAB_L_105)),
        [0.0, 5.0, 0.0],
    );
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::new("6K0Y_A", &seq_6k0y)
                .secondary("HOM_Q")
                .resolution(1.2)
                .quality(88)
                .build(),
            TestP3dChainSpec::new("5DK3_A", seq_5dk3_a)
                .secondary("HOM_Q")
                .resolution(2.5)
                .quality(88)
                .build(),
            TestP3dChainSpec::new("5DK3_B", FAB_L_105)
                .secondary("HOM_Q")
                .resolution(2.5)
                .quality(88)
                .geometry(TestBackboneGeometry::CustomAtoms(atoms_5dk3_b))
                .build(),
        ],
    );
    let p3d = h.service.structure_vault().expect("p3d");
    let cid = |sel: &str| {
        p3d.resolve_primary_chain_id_for_selector(sel)
            .expect(sel)
            .get()
    };
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    let per_chain = vec![
        mk_hit(cid("5DK3_A"), "5DK3_A", 100, 76, 80, 0.90),
        mk_hit(cid("5DK3_B"), "5DK3_B", 100, 100, 105, 0.96),
    ];
    hits.push_chain_hits(per_chain.clone());
    hits.push_chain_hits(per_chain);

    for fasta in [
        format!(">HOM_1\n{FAB_L_105}\n>HOM_2\n{FAB_L_105}\n"),
        format!(">HOM_2\n{FAB_L_105}\n>HOM_1\n{FAB_L_105}\n"),
    ] {
        let rep = run_core_audit(
            &h.service,
            &fasta,
            ConstructCompartmentIntent::Secreted,
            &hits,
            ClusterPin::None,
        );
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        assert_eq!(
            rep.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some("5DK3_B")
        );
        assert_eq!(rep.chains[1].identical_to_chain_id, Some(1));
        assert_coherent(&rep, "asymmetric_homomer");
    }

    let tagged_l = format!("MGSSHHHHHHSSGENLYFQG{FAB_L_105}");
    for fasta in [
        format!(">HIS_L\n{tagged_l}\n>BARE_L\n{FAB_L_105}\n"),
        format!(">BARE_L\n{FAB_L_105}\n>HIS_L\n{tagged_l}\n"),
    ] {
        let rep = run_core_audit(
            &h.service,
            &fasta,
            ConstructCompartmentIntent::Secreted,
            &hits,
            ClusterPin::None,
        );
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        for ch in &rep.chains {
            assert_eq!(
                ch.surface_audit
                    .as_ref()
                    .and_then(|s| s.template_accession.as_deref()),
                Some("5DK3_B")
            );
        }
        assert_coherent(&rep, "tagged_homomer");
    }
}

// --- W3: Producer Spine, Bimodal Trim, 4-Layer Crop & N=1 Merge ---

fn build_hit_with_ops(
    ops: Vec<DeltaOp>,
    start_1based: u16,
    end_1based: u16,
) -> TransitiveClusterHit {
    let len = end_1based.saturating_sub(start_1based).saturating_add(1);
    TransitiveClusterHit {
        bit_score: 250.0,
        e_value: 1e-60,
        pct_id_to_query: 55,
        pct_id_aligned: 55,
        core_pct_id: 55,
        query_span: cspan(start_1based, end_1based),
        member_count: 20,
        matches_1d: len / 2,
        mismatches_1d: len / 2,
        cigar: String::new(),
        query_to_centroid: SequenceDelta {
            start_pos: start_1based.saturating_sub(1),
            ops,
        },
        ..default_transitive_hit(1, len)
    }
}

fn push_periodic_id_ops(ops: &mut Vec<DeltaOp>, len: usize, match_every: usize) {
    let mut i = 0usize;
    while i < len {
        let is_match = i.is_multiple_of(match_every);
        let mut run = 1usize;
        while i + run < len && (i + run).is_multiple_of(match_every) == is_match {
            run += 1;
        }
        if is_match {
            ops.push(DeltaOp::Match {
                len: nz16(u16::try_from(run).expect("run")),
            });
        } else {
            ops.push(DeltaOp::Substitute {
                ranks: vec![SubRank::from_u8(1).expect("sr"); run],
            });
        }
        i += run;
    }
}

fn build_synthetic_p3d(
    residues: &[Residue],
    quality_q: Vec<u8>,
    source: StructureSource,
    acc: &str,
) -> Arc<PrecomputedCluster3d> {
    let n = residues.len();
    let deg = core::f32::consts::PI / 180.0;
    let mut atoms = synthesize_ideal_backbone(
        residues,
        &vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); n],
    );
    for (idx, atom) in atoms.iter_mut().enumerate() {
        atom.ca = if quality_q.get(idx).copied().unwrap_or(0) >= 70 {
            [
                ((idx % 4) as f32) * 4.5,
                (((idx / 4) % 5) as f32) * 4.5,
                ((idx / 20) as f32) * 4.5,
            ]
        } else {
            [100.0 + (idx as f32) * 3.8, 0.0, 0.0]
        };
    }
    let mut pre = build_synthetic_precomputed_3d(residues, atoms, None);
    pre.resolved_3d.ensemble.state0.quality_q = quality_q;
    pre.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
        chain_id: P3dChainId::new(0).expect("cid"),
    };
    pre.resolved_3d.structure_source = Some(source);
    pre.resolved_3d.states_3di = None;
    pre.resolved_3d.mean_plddt = Some(85);
    pre.resolved_3d.resolution_angstroms = (source == StructureSource::WwPdb).then_some(1.8);
    pre.resolved_3d.primary_accession = Some(acc.to_owned());
    pre.resolved_3d.secondary_accession = None;
    Arc::new(pre)
}

#[test]
fn w3_rw2_bimodal_trim_and_exact_set_difference_unaudited_segments() {
    let mut ops_fwd = vec![DeltaOp::Match { len: nz16(238) }];
    push_periodic_id_ops(&mut ops_fwd, 260, 6);
    let hit_fwd = build_hit_with_ops(ops_fwd, 1, 498);
    let topo_fwd = extract_effective_domain_topology(&hit_fwd, 498);
    let spans_fwd = topo_fwd.segments();
    assert!(
        spans_fwd.len() == 1
            && spans_fwd[0].start_1based() == 1
            && (235..=245).contains(&spans_fwd[0].end_1based())
    );

    let mut ops_rev = Vec::new();
    push_periodic_id_ops(&mut ops_rev, 260, 6);
    ops_rev.push(DeltaOp::Match { len: nz16(238) });
    let hit_rev = build_hit_with_ops(ops_rev, 1, 498);
    let topo_rev = extract_effective_domain_topology(&hit_rev, 498);
    let spans_rev = topo_rev.segments();
    assert!(
        spans_rev.len() == 1
            && spans_rev[0].end_1based() == 498
            && (254..=264).contains(&spans_rev[0].start_1based())
    );

    let mut ops_z_fwd = vec![DeltaOp::Match { len: nz16(160) }];
    push_periodic_id_ops(&mut ops_z_fwd, 160, 4);
    let mut ops_z_rev = ops_z_fwd.clone();
    ops_z_rev.reverse();
    let sf = extract_effective_domain_topology(&build_hit_with_ops(ops_z_fwd, 1, 320), 320)
        .segments()[0];
    let sr = extract_effective_domain_topology(&build_hit_with_ops(ops_z_rev, 1, 320), 320)
        .segments()[0];
    assert_eq!(
        (sf.start_1based(), sf.end_1based()),
        (321 - sr.end_1based(), 321 - sr.start_1based())
    );

    let mut ops_uniform = Vec::new();
    push_periodic_id_ops(&mut ops_uniform, 300, 3);
    assert_eq!(
        extract_effective_domain_topology(&build_hit_with_ops(ops_uniform, 1, 300), 300).segments(),
        &[cspan(1, 300)]
    );

    let ops_ins = vec![
        DeltaOp::Match { len: nz16(230) },
        DeltaOp::Delete { len: nz16(238) },
        DeltaOp::Match { len: nz16(75) },
    ];
    assert_eq!(
        extract_effective_domain_topology(&build_hit_with_ops(ops_ins, 1, 543), 543).segments(),
        &[cspan(1, 230), cspan(469, 543)]
    );

    // Exact set-difference unaudited segments with Stage-1 IDR filtering
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK".repeat(5));
    let (aligned_span, unaudited) = compute_aligned_span_and_unaudited_segments_with_topology(
        &seq,
        None,
        &[(0, 100), (200, 300)],
        Some(&[]),
    );
    assert_eq!(
        (aligned_span, unaudited),
        (Some(cspan(1, 300)), vec![cspan(101, 200)])
    );
    let idr_span = topo_span(TopologySpanKind::LowComplexityIdr, 1, 60, 0.95);
    assert!(
        compute_aligned_span_and_unaudited_segments_with_topology(
            &seq,
            None,
            &[(60, seq.len())],
            Some(&[idr_span])
        )
        .1
        .is_empty()
    );
}

#[test]
fn w3_rw6_resolved_3d_mask_excludes_afdb_disorder_track_and_rebases_cleanly() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK".repeat(2));
    let pdb_p3d = build_synthetic_p3d(
        &seq[20..120],
        vec![20u8; 100],
        StructureSource::WwPdb,
        "1MAT_A",
    );
    let afdb_p3d = build_synthetic_p3d(
        &seq,
        vec![92u8; 120],
        StructureSource::AfdbSwissProt,
        "AF-MAT",
    );
    let (pdb_proj, afdb_proj) = (
        AtomConstructProjection::build(&pdb_p3d, &seq),
        AtomConstructProjection::build(&afdb_p3d, &seq),
    );
    let dom = AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(cspan(1, 120)),
        residue_map: DomainResidueMap::identity(120),
        p3d: pdb_p3d,
        afdb_disorder_track: Some(AfdbDisorderTrack {
            p3d: afdb_p3d,
            projection: afdb_proj,
        }),
        proj: pdb_proj,
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: true,
    };
    let mask = ChainStructuralModel::compute_resolved_3d_mask(&[dom], 120);
    assert!(
        mask.as_bool_slice()[..20].iter().all(|&b| !b)
            && mask.as_bool_slice()[20..120].iter().all(|&b| b)
    );

    let mut model = ChainStructuralModel {
        resolved_3d_mask: mask.clone(),
        cofactor_pocket_mask: FrameMask::from_vec((0..120).map(|i| i == 50).collect()),
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(15, 140);
    assert!(
        model.resolved_3d_mask.len() == 140
            && !model.resolved_3d_mask.as_bool_slice()[34]
            && model.resolved_3d_mask.as_bool_slice()[35]
            && model.cofactor_pocket_mask.as_bool_slice()[65]
    );

    let mut model_c = ChainStructuralModel {
        resolved_3d_mask: mask,
        cofactor_pocket_mask: FrameMask::from_vec((0..120).map(|i| i == 50).collect()),
        ..ChainStructuralModel::default()
    };
    model_c.rebase_construct_positions(0, 150);
    assert!(
        model_c.resolved_3d_mask.len() == 150
            && model_c.cofactor_pocket_mask.len() == 150
            && !model_c.resolved_3d_mask.as_bool_slice()[120]
    );
}

#[test]
fn w3_rw6_composite_2domain_crop_uses_unioned_masks_and_stage31_holo_isolation() {
    let idr = "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQ";
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHAAVKLVAA";
    let dom_b = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFAA";
    let seq = parse_res(&format!("{idr}{dom_a}GGGGSGGGGS{dom_b}{idr}"));
    assert_eq!(seq.len(), 270);
    let poly = PolypeptideSlice::full_length(&seq);

    let (mut q1, mut q2) = (vec![32u8; 130], vec![32u8; 130]);
    q1[35..130].fill(92);
    q2[0..95].fill(92);
    let p3d_1 = build_synthetic_p3d(&seq[0..130], q1, StructureSource::AlphaFold3, "AF-DOM1");
    let p3d_2 = build_synthetic_p3d(&seq[140..270], q2, StructureSource::AlphaFold3, "AF-DOM2");

    let mut spine = PrecomputedChainSpine::empty_short_circuit(270);
    spine.cofactor_pocket_mask.as_bool_mut_slice()[4] = true;
    let mut base_crop = compute_soluble_core_crop(poly);
    for (s, e) in [(1u16, 35u16), (236, 270)] {
        base_crop
            .topology_spans
            .push(topo_span(TopologySpanKind::LowComplexityIdr, s, e, 0.95));
    }
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );

    let mut local_cof_2 = vec![false; 130];
    local_cof_2[110] = true;
    let holo_2 = WindowHoloVetting {
        verified_cofactors: Vec::new(),
        construct_verified_cofactor_spans: Vec::new(),
        local_cofactor_pocket_mask: local_cof_2,
        construct_vetted_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        local_propagated_metal_cys: Vec::new(),
        construct_propagated_metal_cys: Vec::new(),
    };
    let admitted = vec![
        AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(1, 130)),
            residue_map: DomainResidueMap::contiguous(0, 130),
            p3d: p3d_1,
            afdb_disorder_track: None,
            proj: AtomConstructProjection::identity(130),
            provenance_segments: Vec::new(),
            evo: None,
            holo: None,
            from_primary_spine: false,
            surface_eligible: true,
        },
        AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(141, 270)),
            residue_map: DomainResidueMap::contiguous(140, 270),
            p3d: p3d_2,
            afdb_disorder_track: None,
            proj: AtomConstructProjection::identity(130),
            provenance_segments: Vec::new(),
            evo: None,
            holo: Some(holo_2),
            from_primary_spine: false,
            surface_eligible: true,
        },
    ];
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop,
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &admitted,
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cleavage,
    });
    assert!(out.crop.crop_applied);
    let rec = out.crop.recommended_span.expect("rec");
    assert!((25..=35).contains(&rec.start_1based()) && rec.end_1based() >= 251);
}

#[test]
fn w3_rw12_neff_floor_invariants() {
    let viol = ConstructColumnViolationDto {
        query_pos_1based: Some(cpos(10)),
        centroid_col_1based: CentroidCol1::new(10).expect("col1"),
        conserved_residue: Residue::H,
        actual_residue: Some(Residue::A),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.0,
        clade_occupancy: 1.0,
        in_cofactor_contact: false,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };
    for bad_neff in [0.0_f32, -5.0, f32::NAN, f32::INFINITY] {
        let outcome = CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols: 100,
                aligned_pct_id: 95.0,
                cluster_homologs: 20,
                aligned_homologs: 20,
                aligned_neff: bad_neff,
            },
            vec![viol.clone()],
        );
        match &outcome {
            CladeEvalOutcome::Audited { neff, .. }
            | CladeEvalOutcome::ShallowClade { neff, .. } => {
                assert!(neff.is_finite() && *neff >= 1.0);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(outcome.neff().is_some_and(|n| n.is_finite() && n >= 1.0));
    }
    assert_eq!(
        (
            CladeEvalOutcome::NoCluster.neff(),
            CladeEvalOutcome::EmptyWhereFilter.neff()
        ),
        (None, None)
    );
}

fn open_tiny_n1_vault() -> (TestVaultHandle, Vec<Residue>) {
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq = parse_res(seq_str);
    let h = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID Tiny\nTINY_1/1-60 {seq_str}\n//\n"
    ));
    (h, seq)
}

#[test]
fn w3_unified_n1_partial_surface_abstains_and_preserves_cofactors() {
    let (h, seq) = open_tiny_n1_vault();
    let audit = crate::AuditSvc(&h.service);
    let poly = PolypeptideSlice::full_length(&seq);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mut spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    (
        spine.verified_3d_cofactors,
        spine.propagated_metal_cys_construct_indices,
        spine.core,
    ) = (
        vec![zn],
        vec![10],
        PrecomputedChainSpineCore::empty_short_circuit(),
    );

    let p3d_part =
        build_synthetic_p3d(&seq[..20], vec![90u8; 20], StructureSource::WwPdb, "1TIN_A");
    let proj_part = AtomConstructProjection::build(&p3d_part, &seq);
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let out_part = audit.evaluate_chain_domains_surface_and_rescue(
        vec![AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(1, 60)),
            residue_map: DomainResidueMap::identity(60),
            p3d: p3d_part,
            afdb_disorder_track: None,
            proj: proj_part,
            provenance_segments: Vec::new(),
            evo: None,
            holo: None,
            from_primary_spine: true,
            surface_eligible: false,
        }],
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: true,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask: FrameMask::falses(seq.len()),
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::default(),
        },
        &mut mpnn_cache,
    );
    assert!(
        out_part.structural_model.surface_audit.is_none()
            && out_part
                .structural_model
                .resolved_3d_mask
                .as_bool_slice()
                .iter()
                .all(|&b| !b)
    );
    assert_eq!(
        (
            &out_part.structural_model.verified_3d_cofactors,
            &out_part.structural_model.redox_occupied_cys_1based
        ),
        (&vec![zn], &vec![cpos(11)])
    );
    assert_eq!(
        out_part.pross_outcome,
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d)
    );
}

#[test]
fn w3_unified_n1_valid_surface_populates_template_without_projected_domains() {
    let (h, seq) = open_tiny_n1_vault();
    let audit = crate::AuditSvc(&h.service);
    let poly = PolypeptideSlice::full_length(&seq);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let p3d_full = build_synthetic_p3d(&seq, vec![92u8; 60], StructureSource::WwPdb, "2FUL_A");
    let (clade_1, hoisted_1) = crate::rescue::build_single_sequence_clade_and_hoisted(&seq);
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let out_full = audit.evaluate_chain_domains_surface_and_rescue(
        vec![AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(1, 60)),
            residue_map: DomainResidueMap::identity(60),
            p3d: p3d_full,
            afdb_disorder_track: None,
            proj: AtomConstructProjection::identity(60),
            provenance_segments: Vec::new(),
            evo: Some(DomainEvoView {
                clade_profile: &clade_1,
                hoisted: &hoisted_1,
                aligned_cols: None,
            }),
            holo: None,
            from_primary_spine: true,
            surface_eligible: true,
        }],
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: false,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &PrecomputedChainSpine::empty_short_circuit(seq.len()),
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask: FrameMask::from_vec(vec![true; seq.len()]),
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::default(),
        },
        &mut mpnn_cache,
    );
    let surf = out_full.structural_model.surface_audit.expect("N=1 surf");
    assert!(surf.projected_domains.is_empty());
    assert_eq!(
        (
            surf.template_accession.as_deref(),
            surf.template_source,
            surf.template_coverage_pct
        ),
        (Some("2FUL_A"), Some(StructureSource::WwPdb), Some(100))
    );
}

// --- Wave 1B: .pdom Fallback, Ig Veto, 3D DSSP Linkers, Monomer Floor & Hygiene ---

fn build_ideal_alpha_helix_segment(
    len: usize,
    origin: [f32; 3],
    axis: [f32; 3],
) -> Vec<BackboneResidueAtoms> {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let up = if ax[2].abs() < 0.9 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let ur = cross(ax, up);
    let un = (ur[0] * ur[0] + ur[1] * ur[1] + ur[2] * ur[2]).sqrt();
    let bu = [ur[0] / un, ur[1] / un, ur[2] / un];
    let bv = cross(ax, bu);
    let (radius, rise, step_rad) = (2.30_f32, 1.50_f32, 100.0_f32.to_radians());
    let pt_at = |s: f32, r: f32| {
        let (st, ct) = (s * step_rad).sin_cos();
        [
            origin[0] + ax[0] * (s * rise) + r * (ct * bu[0] + st * bv[0]),
            origin[1] + ax[1] * (s * rise) + r * (ct * bu[1] + st * bv[1]),
            origin[2] + ax[2] * (s * rise) + r * (ct * bu[2] + st * bv[2]),
        ]
    };
    (0..len)
        .map(|idx| {
            let s = idx as f32;
            let (ca, c_atom) = (pt_at(s, radius), pt_at(s + 0.35, radius));
            BackboneResidueAtoms {
                n: pt_at(s - 0.35, radius),
                ca,
                c: c_atom,
                o: [
                    c_atom[0] + ax[0] * 1.23,
                    c_atom[1] + ax[1] * 1.23,
                    c_atom[2] + ax[2] * 1.23,
                ],
                cb: pt_at(s, radius + 1.52),
            }
        })
        .collect()
}

fn build_extended_coil_segment(
    len: usize,
    start: [f32; 3],
    step: [f32; 3],
) -> Vec<BackboneResidueAtoms> {
    (0..len)
        .map(|i| {
            let t = i as f32;
            let ca = [
                start[0] + t * step[0],
                start[1] + t * step[1],
                start[2] + t * step[2],
            ];
            BackboneResidueAtoms {
                n: [ca[0] - 1.2, ca[1] + 0.5, ca[2]],
                ca,
                c: [ca[0] + 1.2, ca[1] - 0.5, ca[2]],
                o: [ca[0] + 1.2, ca[1] - 1.7, ca[2]],
                cb: [ca[0], ca[1], ca[2] + 1.5],
            }
        })
        .collect()
}

fn build_packed_hairpin_domain_24(origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let mut atoms = build_ideal_alpha_helix_segment(12, origin, [1.0, 0.0, 0.0]);
    atoms.extend(build_ideal_alpha_helix_segment(
        12,
        [origin[0] + 16.5, origin[1] + 5.5, origin[2]],
        [-1.0, 0.0, 0.0],
    ));
    atoms
}

fn wave1b_diags(
    ch: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    bio: ChainBiologyClass,
    post_sp_cys: u16,
    include_rescue: bool,
) -> Vec<TestDiagnosticItem> {
    TestDiagFixtureSpec::new(ch)
        .intent(intent)
        .biology(bio)
        .post_sp_cys(post_sp_cys)
        .include_rescue(include_rescue)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .domain_completeness(DomainCompleteness::NotApplicable)
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

const WAVE1B_SEQ_2DOM: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQGGGGSGGGGSDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHYLAGKD";

fn build_wave1b_pdom_reader(
    dir: &std::path::Path,
    seq: &[Residue],
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    let dom_path = dir.join("pfam_dom.pvault");
    let mut dw = VaultWriter::new(TopologyMode::Monolithic);
    for (ac, id, range, s1, e1) in [
        ("PF00001", "DomA", 0..45, 1u16, 45u16),
        ("PF00002", "DomB", 54..100, 55, 100),
    ] {
        let l = u16::try_from(range.len()).expect("l");
        dw.add_cluster(IngestCluster {
            family_accession: ac.to_owned(),
            family_id_name: id.to_owned(),
            col_entropy_bins: vec![EntropyBin::Low; range.len()],
            centroid: seq[range].to_vec(),
            members: vec![
                IngestMember::centroid(format!("P11111/{s1}-{e1}"), id.to_owned(), None, l),
                IngestMember::aligned_member(
                    format!("P22222/{s1}-{e1}"),
                    id.to_owned(),
                    None,
                    l,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        })?;
    }
    dw.finish(&dom_path)?;
    Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &dom_path,
    )?)?))
}

#[test]
fn wave1b_req1_pdom_uniref30_tier2_sibling_fallback() -> anyhow::Result<()> {
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef100_P01857"),
        Some("P01857")
    );
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef30_A0A0B4J1X5"),
        Some("A0A0B4J1X5")
    );
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef100_UPI0001234567"),
        None
    );
    assert!(
        pvault_core::types::ReferenceAccessionTier::classify(Some("UniRef100_UPI0001234567"))
            == pvault_core::types::ReferenceAccessionTier::UniParcUpi
            && pvault_core::types::ReferenceAccessionTier::classify(Some("UniRef100_P01857"))
                != pvault_core::types::ReferenceAccessionTier::UniParcUpi
    );

    let tmp = tempfile::tempdir()?;
    let seq = parse_res(WAVE1B_SEQ_2DOM);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_wave1b_pdom_reader(tmp.path(), &seq)?;

    // Tier-2 canonical UniProtKB sibling past 45 UPI siblings rescues both .pdom domains
    let v1_path = tmp.path().join("uniref_sib.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    let mut members1 = vec![IngestMember::centroid(
        "UniRef100_UPI0000000001".to_owned(),
        "UPI".to_owned(),
        None,
        len_u16,
    )];
    for k in 2..=46u32 {
        members1.push(IngestMember::aligned_member(
            format!("UniRef100_UPI000000{k:04}"),
            "UPI".to_owned(),
            None,
            len_u16,
            95,
            95,
            SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        ));
    }
    members1.push(IngestMember::aligned_member(
        "UniRef100_P11111".to_owned(),
        "UniProt".to_owned(),
        None,
        len_u16,
        60,
        90,
        SequenceDelta {
            start_pos: 0,
            ops: Vec::new(),
        },
    ));
    w1.add_cluster(IngestCluster {
        family_accession: "UR00001".to_owned(),
        family_id_name: "UpiCluster".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq.len()],
        centroid: seq,
        members: members1,
    })?;
    w1.finish(&v1_path)?;
    let svc1 = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &v1_path,
    )?)?))
    .with_domain_vaults(vec![dom_reader]);
    let rep1 = svc1.audit_construct(&ConstructAuditQuery::new(&format!(
        ">Q1\n{WAVE1B_SEQ_2DOM}"
    )))?;
    assert_eq!(
        (
            rep1.chains[0].domains.len(),
            rep1.chains[0].domains[0].source
        ),
        (2, ConstructDomainSource::PfamPdom)
    );
    Ok(())
}

#[test]
fn wave1b_req1_pdom_secondary_uniprot_centroid_fallback() -> anyhow::Result<()> {
    // Secondary homologous cluster centroid rescues .pdom when primary cluster is UPI-only
    let tmp = tempfile::tempdir()?;
    let seq = parse_res(WAVE1B_SEQ_2DOM);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_wave1b_pdom_reader(tmp.path(), &seq)?;

    let mut seq_mut = seq.clone();
    (seq_mut[10], seq_mut[11]) = (Residue::A, Residue::A);
    let v2_path = tmp.path().join("uniref_sec.pvault");
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    w2.add_cluster(IngestCluster {
        family_accession: "UR00010".to_owned(),
        family_id_name: "OnlyUpi".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq.len()],
        centroid: seq,
        members: vec![IngestMember::centroid(
            "UniRef100_UPI0009990001".to_owned(),
            "UPI".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w2.add_cluster(IngestCluster {
        family_accession: "UR00011".to_owned(),
        family_id_name: "SecUniProt".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq_mut.len()],
        centroid: seq_mut,
        members: vec![IngestMember::centroid(
            "UniRef100_P22222".to_owned(),
            "Sec".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w2.finish(&v2_path)?;
    let svc2 = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &v2_path,
    )?)?))
    .with_domain_vaults(vec![dom_reader]);
    let rep2 = svc2.audit_construct(&ConstructAuditQuery::new(&format!(
        ">Q2\n{WAVE1B_SEQ_2DOM}"
    )))?;
    assert_eq!(rep2.chains[0].domains.len(), 2);
    Ok(())
}

#[test]
fn phase3a_non_uniparc_primary_centroid_recovers_pdom_from_secondary_homolog_and_rejects_weak_hit()
-> anyhow::Result<()> {
    // INV-P3A-PDOM-HOMOLOG-PROJ-1: When the primary matched cluster centroid is NOT UniParc
    // (e.g., PDB chain `1MBP_A` or an unmapped TrEMBL accession) and has no `.pdom` stem of its
    // own, secondary qualifying homologous cluster hits (`e_value <= 1e-3`, `pct_id >= 35`,
    // `cov_query >= 60`) recover and project `.pdom` spans onto construct coordinates.
    let tmp = tempfile::tempdir()?;
    let seq = parse_res(WAVE1B_SEQ_2DOM);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_wave1b_pdom_reader(tmp.path(), &seq)?;

    let mut seq_homolog = seq.clone();
    (seq_homolog[10], seq_homolog[11]) = (Residue::A, Residue::A);
    let mut seq_weak = vec![Residue::A; seq.len()];
    for (i, r) in seq_weak.iter_mut().enumerate() {
        *r = match i % 5 {
            0 => Residue::E,
            1 => Residue::K,
            2 => Residue::R,
            3 => Residue::Q,
            _ => Residue::D,
        };
    }

    // 1. Non-UniParc primary centroid (`1MBP_A`) + qualifying secondary homolog (`UniRef100_P22222`)
    let v_ok_path = tmp.path().join("non_upi_primary_ok.pvault");
    let mut w_ok = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    w_ok.add_cluster(IngestCluster {
        family_accession: "UR_PDB_01".to_owned(),
        family_id_name: "PdbCentroidNoPdom".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq.len()],
        centroid: seq.clone(),
        members: vec![IngestMember::centroid(
            "1MBP_A".to_owned(),
            "PDB chain without pdom stem".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w_ok.add_cluster(IngestCluster {
        family_accession: "UR_SEC_02".to_owned(),
        family_id_name: "SecHomologWithPdom".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq_homolog.len()],
        centroid: seq_homolog,
        members: vec![IngestMember::centroid(
            "UniRef100_P22222".to_owned(),
            "Homolog with pdom".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w_ok.finish(&v_ok_path)?;
    let svc_ok = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &v_ok_path,
    )?)?))
    .with_domain_vaults(vec![dom_reader.clone()]);
    let rep_ok = svc_ok.audit_construct(&ConstructAuditQuery::new(&format!(
        ">M_CLEAVED_QUERY\n{WAVE1B_SEQ_2DOM}"
    )))?;
    assert_eq!(
        rep_ok.chains[0].domains.len(),
        2,
        "non-UniParc primary centroid must recover .pdom domains via qualifying secondary homolog"
    );
    assert!(
        rep_ok.chains[0]
            .domains
            .iter()
            .all(|d| d.source == ConstructDomainSource::PfamPdom)
    );

    // 2. Unrelated / de novo-like query must NOT receive false `.pdom` domains from secondary vault
    let weak_str: String = seq_weak.iter().map(|r| r.to_char()).collect();
    let rep_weak = svc_ok.audit_construct(&ConstructAuditQuery::new(&format!(
        ">DENOVO_UNRELATED\n{weak_str}"
    )))?;
    assert!(
        rep_weak.chains[0]
            .domains
            .iter()
            .all(|d| d.source != ConstructDomainSource::PfamPdom),
        "unrelated sequence must never receive false .pdom spans: {:?}",
        rep_weak.chains[0].domains
    );
    Ok(())
}

#[test]
fn phase3a_one_member_upi_fusion_flood_does_not_starve_canonical_pdom_recovery()
-> anyhow::Result<()> {
    // Twelve 1-member synthetic `UPI` fusion clusters ahead of a canonical UniProtKB homolog
    // must NOT starve `MAX_SECONDARY_HOMOLOG_PDOM_HITS` (mirrors `M + MBP[26:]` on `uniref30_2601`).
    let tmp = tempfile::tempdir()?;
    let seq = parse_res(WAVE1B_SEQ_2DOM);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_wave1b_pdom_reader(tmp.path(), &seq)?;
    let v_flood_path = tmp.path().join("upi_flood_pdom.pvault");
    let mut w_flood = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    for i in 0..12u32 {
        let mut s = seq.clone();
        s[20 + (i as usize)] = if s[20 + (i as usize)] == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
        w_flood.add_cluster(IngestCluster {
            family_accession: format!("UR_UPI_FLOOD_{i:02}"),
            family_id_name: format!("UpiFusion_{i:02}"),
            col_entropy_bins: vec![EntropyBin::Low; s.len()],
            centroid: s,
            members: vec![IngestMember::centroid(
                format!("UniRef100_UPI000999{i:04}"),
                "1-member PDB fusion".to_owned(),
                None,
                len_u16,
            )],
        })?;
    }
    let mut seq_homolog2 = seq.clone();
    (seq_homolog2[10], seq_homolog2[11], seq_homolog2[12]) = (Residue::A, Residue::A, Residue::A);
    w_flood.add_cluster(IngestCluster {
        family_accession: "UR_CANON_12".to_owned(),
        family_id_name: "CanonicalHomologWithPdom".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq_homolog2.len()],
        centroid: seq_homolog2,
        members: vec![IngestMember::centroid(
            "UniRef100_P22222".to_owned(),
            "Canonical homolog with pdom".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w_flood.finish(&v_flood_path)?;
    let svc_flood = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &v_flood_path,
    )?)?))
    .with_domain_vaults(vec![dom_reader]);
    let rep_flood = svc_flood.audit_construct(&ConstructAuditQuery::new(&format!(
        ">FLOOD_QUERY\n{WAVE1B_SEQ_2DOM}"
    )))?;
    assert_eq!(
        rep_flood.chains[0].domains.len(),
        2,
        "1-member UPI fusion flood must not starve Pass-1 canonical UniProtKB .pdom recovery"
    );
    Ok(())
}

#[test]
fn wave1b_req2_authoritative_ig_veto_predicates() {
    for tok in [
        "PF07686",
        "PF07686.24",
        "PF07686 (V-set)",
        "V-set",
        "PF07654",
        "C1-set",
        "PF00047",
        "ig",
    ] {
        assert!(is_ig_pfam_family_name(tok), "{tok}");
    }
    for non_ig in ["PF00106", "FabI", "adh_short", "PF00959 (Phage_lysozyme)"] {
        assert!(!is_ig_pfam_family_name(non_ig), "{non_ig}");
    }
    for s in [
        TRASTUZUMAB_VH,
        TRASTUZUMAB_VL,
        "DIVMTQSPLSLPVTPGEPASISCRSSQSLLHSNGYNYLDWYLQKPGQSPQLLIYLGSNRASGVPDRFSGSGSGTDFTLKISRVEAEDVGVYYCMQALQTPWTFGQGTKVEIK",
        "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNNKNYLAWYQQKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPLTFGGGTKVEIK",
    ] {
        assert!(has_imgt_v_domain_framework_triad(&parse_res(s)));
    }
    let dummy_seq = [Residue::A; 80];
    let domak_domains = [
        ConstructDomainSpanDto {
            span: cspan(1, 35),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 1".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(45, 80),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 2".to_owned(),
        },
    ];
    assert!(is_authoritative_ig_domain_chain(
        true,
        &domak_domains,
        &[],
        &dummy_seq
    ));
    let ps00290 = [MatchedCatalogMotifDto {
        handle: "@PS00290".to_owned(),
        id: "PS00290".to_owned(),
        secondary_id: Some("IG_MHC".to_owned()),
        name: "Immunoglobulins and MHC".to_owned(),
        pattern: "[FY]-{L}-C-{PGAD}-[VA]-{LC}-H".to_owned(),
        category: MotifCategory::PrositeOfficial,
        category_label: "PROSITE".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: "Immunoglobulins and MHC signature".to_owned(),
        is_3di: false,
        high_frequency: false,
        spans: vec![cspan(10, 16)],
    }];
    assert!(is_authoritative_ig_domain_chain(
        false,
        &domak_domains,
        &ps00290,
        &dummy_seq
    ));
}

#[test]
fn wave1b_req3_3d_dssp_linker_tightening_strained_relaxed_and_gggs() {
    use pvault_core::biophysics::LinkerClass;

    // Strained vs relaxed 2-aa GS linker + 4-aa GGGS upgrade in-place
    let seq_2aa = parse_res(&format!("{}GS{}", "A".repeat(23), "A".repeat(23)));
    let wide_spans = [cspan(1, 14), cspan(35, 48)];
    let mut atoms_str = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_str.extend(build_packed_hairpin_domain_24([40.0, 0.0, 0.0]));
    let p3d_str = build_synthetic_precomputed_3d(&seq_2aa, atoms_str, None);
    let l_str = evaluate_3d_anchored_inter_domain_linkers(
        &seq_2aa,
        &wide_spans,
        Some((
            &p3d_str,
            &AtomConstructProjection::build(&p3d_str, &seq_2aa),
        )),
        ConstructCompartmentIntent::Secreted,
        &[],
    );
    assert!(
        l_str.len() == 1
            && l_str[0].sequence == "GS"
            && l_str[0].linker_class == LinkerClass::FlexibleGs
            && l_str[0].is_geometrically_strained
    );

    let mut atoms_rel = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_rel.extend(build_packed_hairpin_domain_24([0.0, 11.5, 4.0]));
    let ca_a = atoms_rel[22].ca;
    atoms_rel[25].ca = [ca_a[0] + 4.5, ca_a[1], ca_a[2]];
    let p3d_rel = build_synthetic_precomputed_3d(&seq_2aa, atoms_rel, None);
    let l_rel = evaluate_3d_anchored_inter_domain_linkers(
        &seq_2aa,
        &wide_spans,
        Some((
            &p3d_rel,
            &AtomConstructProjection::build(&p3d_rel, &seq_2aa),
        )),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_rel.len() == 1
            && l_rel[0].linker_class == LinkerClass::FlexibleGs
            && !l_rel[0].is_geometrically_strained
    );

    let seq_4aa = parse_res(&format!("{}GGGS{}", "A".repeat(23), "A".repeat(23)));
    let mut atoms_4aa = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_4aa.extend(build_extended_coil_segment(
        2,
        [20.0, 5.5, 0.0],
        [8.0, 0.0, 0.0],
    ));
    atoms_4aa.extend(build_packed_hairpin_domain_24([50.0, 0.0, 0.0]));
    let p3d_4aa = build_synthetic_precomputed_3d(&seq_4aa, atoms_4aa, None);
    let l_4aa = evaluate_3d_anchored_inter_domain_linkers(
        &seq_4aa,
        &[cspan(1, 14), cspan(37, 50)],
        Some((
            &p3d_4aa,
            &AtomConstructProjection::build(&p3d_4aa, &seq_4aa),
        )),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_4aa.len() == 1
            && l_4aa[0].sequence == "GGGS"
            && l_4aa[0].linker_class == LinkerClass::FlexibleGs
            && l_4aa[0].is_geometrically_strained
    );
}

#[test]
fn wave1b_req3_natural_connector_and_polymer_gap_delta_loop() {
    use pvault_core::biophysics::LinkerClass;

    // 1. Natural connector KVDKQ remains unstrained
    let seq_nat = parse_res(&format!("{}KVDKQ{}", "A".repeat(24), "A".repeat(24)));
    let mut atoms_nat = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_nat.extend(build_extended_coil_segment(
        5,
        [40.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ));
    atoms_nat.extend(build_ideal_alpha_helix_segment(
        24,
        [70.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_nat = build_synthetic_precomputed_3d(&seq_nat, atoms_nat, None);
    let l_nat = evaluate_3d_anchored_inter_domain_linkers(
        &seq_nat,
        &[cspan(1, 20), cspan(34, 53)],
        Some((
            &p3d_nat,
            &AtomConstructProjection::build(&p3d_nat, &seq_nat),
        )),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_nat.len() == 1
            && l_nat[0].linker_class == LinkerClass::NaturalInterdomain
            && !l_nat[0].is_geometrically_strained
    );

    // 2. PolymerGapRun Δloop strain + non-monotone guard
    let seq_dloop = parse_res(&format!("{}VLVLGSLV{}", "A".repeat(24), "A".repeat(24)));
    let mut atoms_dl = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_dl.extend(build_ideal_alpha_helix_segment(
        24,
        [75.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let mut p3d_dl = build_synthetic_precomputed_3d(&[Residue::A; 48], atoms_dl, None);
    p3d_dl.resolved_3d.ensemble.state0.gap_runs = vec![PolymerGapRun::new(24, 15)];
    let pairs_dl: Vec<_> = (0..24)
        .map(|i| (i, i))
        .chain((0..24).map(|i| (24 + i, 32 + i)))
        .collect();
    let proj_dl = make_proj_from_pairs(48, seq_dloop.len(), &pairs_dl);
    let spans_dl = [cspan(1, 24), cspan(33, 56)];
    let l_dl = evaluate_3d_anchored_inter_domain_linkers(
        &seq_dloop,
        &spans_dl,
        Some((&p3d_dl, &proj_dl)),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_dl.len() == 1
            && l_dl[0].linker_class == LinkerClass::HydrophobicCollapseRisk
            && l_dl[0].is_geometrically_strained
    );

    let mut proj_rev = proj_dl;
    (
        proj_rev.construct_to_atom[23],
        proj_rev.construct_to_atom[32],
    ) = (ModelAtomIdx0::new(40), ModelAtomIdx0::new(10));
    assert!(
        evaluate_3d_anchored_inter_domain_linkers(
            &seq_dloop,
            &spans_dl,
            Some((&p3d_dl, &proj_rev)),
            ConstructCompartmentIntent::Cytosolic,
            &[],
        )
        .iter()
        .all(|l| !l.is_geometrically_strained)
    );
}

#[test]
fn wave1b_req3_nan_anchors_and_solvent_exposed_eaaak_symmetry() {
    use pvault_core::biophysics::LinkerClass;

    let seq_2aa = parse_res(&format!("{}GS{}", "A".repeat(24), "A".repeat(24)));
    let mut atoms_nan = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_nan.extend(build_extended_coil_segment(
        2,
        [40.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ));
    atoms_nan.extend(build_ideal_alpha_helix_segment(
        24,
        [70.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_ref = build_synthetic_precomputed_3d(&seq_2aa, atoms_nan.clone(), None);
    let proj_2aa = AtomConstructProjection::build(&p3d_ref, &seq_2aa);
    atoms_nan[23].ca[0] = f32::NAN;
    let p3d_nan = build_synthetic_precomputed_3d(&seq_2aa, atoms_nan, None);
    assert!(
        evaluate_3d_anchored_inter_domain_linkers(
            &seq_2aa,
            &[cspan(1, 18), cspan(33, 50)],
            Some((&p3d_nan, &proj_2aa)),
            ConstructCompartmentIntent::Cytosolic,
            &[],
        )
        .iter()
        .all(|l| !l.is_geometrically_strained)
    );

    let seq_eaaak = parse_res(&format!("{}EAAAKEAAAK{}", "A".repeat(20), "A".repeat(20)));
    let p3d_eaaak = build_synthetic_precomputed_3d(
        &seq_eaaak,
        build_ideal_alpha_helix_segment(50, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        None,
    );
    let l_eaaak = evaluate_3d_anchored_inter_domain_linkers(
        &seq_eaaak,
        &[cspan(1, 20), cspan(31, 50)],
        Some((
            &p3d_eaaak,
            &AtomConstructProjection::build(&p3d_eaaak, &seq_eaaak),
        )),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_eaaak
            .iter()
            .any(|l| l.linker_class == LinkerClass::RigidHelicalEaaak
                && l.sequence.contains("EAAAK"))
    );

    let seq_asym = parse_res(&format!("{}EAAAKEAAAKGG{}", "A".repeat(20), "A".repeat(20)));
    let mut atoms_asym = build_ideal_alpha_helix_segment(30, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_asym.extend(build_extended_coil_segment(
        2,
        [46.0, 0.0, 0.0],
        [3.8, 0.0, 0.0],
    ));
    atoms_asym.extend(build_ideal_alpha_helix_segment(
        20,
        [54.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_asym = build_synthetic_precomputed_3d(&seq_asym, atoms_asym, None);
    let l_asym = evaluate_3d_anchored_inter_domain_linkers(
        &seq_asym,
        &[cspan(1, 20), cspan(33, 52)],
        Some((
            &p3d_asym,
            &AtomConstructProjection::build(&p3d_asym, &seq_asym),
        )),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(
        l_asym
            .iter()
            .any(|l| l.linker_class == LinkerClass::RigidHelicalEaaak
                && l.sequence.contains("EAAAKEAAAK"))
    );
}

fn assert_short_peptide_boundary_cap_guards() {
    for len in [1usize, 5] {
        let ch = make_minimal_chain_dto(&vec![Residue::M; len]);
        let diags = wave1b_diags(
            &ch,
            ConstructCompartmentIntent::Cytosolic,
            derive_test_biology_class(&ch),
            ch.cys_count,
            false,
        );
        assert_has_code_sev(
            &diags,
            AuditSkippedCode::TerminalBoundaryCapSkipped,
            ConstructDiagnosticSeverity::Skipped,
            "short",
        );
        assert_no_code(&diags, AuditPassCode::TerminalBoundaryCapPass, "short");
    }
    let ch6 = make_minimal_chain_dto(&parse_res("MGGGGG"));
    let diags6 = wave1b_diags(
        &ch6,
        ConstructCompartmentIntent::Cytosolic,
        derive_test_biology_class(&ch6),
        ch6.cys_count,
        false,
    );
    assert_no_code(
        &diags6,
        AuditSkippedCode::TerminalBoundaryCapSkipped,
        "len6",
    );
}

#[test]
fn wave1b_req4_monomer_pdb_novelty_floor_and_short_peptide_guards() {
    let mono_eval = |hits: Vec<P3dStructuralSearchHitDto>| {
        let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
        csr.push_chain_hits(hits);
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr, None)
    };
    let (b1, b2, b3) = (
        mk_hit(1, "2J9U_A", 37, 37, 10, 0.343),
        mk_hit(1, "4V7R_A", 20, 40, 40, 0.351),
        mk_hit(1, "9NAN_A", 25, 60, 50, f32::NAN),
    );
    assert!(
        !passes_monomer_pdb_novelty_floor(&b1)
            && !passes_monomer_pdb_novelty_floor(&b2)
            && !passes_monomer_pdb_novelty_floor(&b3)
    );
    let eb = mono_eval(vec![b1, b2, b3]);
    assert!(
        eb.novelty_status == ConstructNoveltyStatus::NovelMonomer
            && eb.shared_pdb_assemblies.is_empty()
    );

    let (gtm, gkn, gsol) = (
        mk_hit(1, "1ABC_A", 22, 65, 35, 0.55),
        mk_hit(1, "1INS_A", 58, 70, 24, 0.42),
        mk_hit(1, "2SOL_A", 92, 90, 16, 0.40),
    );
    assert!(
        passes_monomer_pdb_novelty_floor(&gtm)
            && passes_monomer_pdb_novelty_floor(&gkn)
            && passes_monomer_pdb_novelty_floor(&gsol)
    );
    assert_eq!(
        mono_eval(vec![gtm]).novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(
        mono_eval(vec![gkn]).novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(
        mono_eval(vec![gsol]).novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    let short_chain = vec![ParsedFastaChain {
        chain_id: 1,
        header: "pep1".to_owned(),
        raw_header: "pep1".to_owned(),
        residues: vec![Residue::M],
        termini: SequenceTermini::default(),
    }];
    let mut csr_empty = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_empty.push_chain_hits(Vec::new());
    let eval_skip = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
        &short_chain,
        &csr_empty,
        None,
        None,
        &[PreparedChainState::from_raw_short_peptide(
            short_chain[0].clone(),
        )],
    );
    assert_eq!(eval_skip.novelty_status, ConstructNoveltyStatus::None);
    let mut skip_sink = crate::diagnostics::DiagnosticSink::new();
    crate::diagnostics::multimer::emit_pdb_novelty_and_assembly_diagnostics(
        &eval_skip,
        false,
        &mut skip_sink,
    );
    assert_has_code_sev(
        &flatten_check_emissions(&skip_sink.into_emissions(), &[]),
        AuditSkippedCode::PdbNoveltySkipped,
        ConstructDiagnosticSeverity::Skipped,
        "short_pep",
    );
    assert_short_peptide_boundary_cap_guards();
}

#[test]
fn wave1b_req5_gpx1_cytoplasmic_sp_suppression_and_exogenous_warning() {
    assert!(is_pure_cytoplasm_compartment_hint(
        &["Cytoplasm".to_owned()]
    ));
    assert!(!is_pure_cytoplasm_compartment_hint(&[
        "Cytoplasm".to_owned(),
        "Secreted".to_owned()
    ]));
    let gpx1_native = parse_res(
        "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVR",
    );
    let mut ch_gpx = make_minimal_chain_dto(&gpx1_native);
    (
        ch_gpx.has_signal_peptide,
        ch_gpx.signal_peptide_cleavage_pos,
    ) = (false, None);
    ch_gpx.compartment_hints = vec!["Cytoplasm".to_owned()];
    let mut bio_absent = derive_test_biology_class(&ch_gpx);
    bio_absent.signal_peptide = ResolvedSignalPeptide::Absent;
    assert_no_code_str(
        &wave1b_diags(
            &ch_gpx,
            ConstructCompartmentIntent::Cytosolic,
            bio_absent,
            ch_gpx.cys_count,
            false,
        ),
        "SIGNAL_PEPTIDE_IN_CYTOSOLIC",
        "gpx1",
    );

    (
        ch_gpx.has_signal_peptide,
        ch_gpx.signal_peptide_cleavage_pos,
    ) = (true, Some(cpos(20)));
    assert_has_code_str(
        &wave1b_diags(
            &ch_gpx,
            ConstructCompartmentIntent::Cytosolic,
            derive_test_biology_class(&ch_gpx),
            ch_gpx.cys_count,
            false,
        ),
        "SIGNAL_PEPTIDE_IN_CYTOSOLIC",
        "exog",
    );
}

#[test]
fn wave1b_req5_where_filter_empty_and_rescue_none_needed() -> anyhow::Result<()> {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let empty_bm = RoaringBitmap::new();
    let mut q_empty = ConstructAuditQuery::new(
        ">Q\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS",
    );
    q_empty.candidate_seqs = Some(&empty_bm);
    let d_emp = svc.audit_construct(&q_empty)?.all_diagnostics();
    let wf = d_emp
        .iter()
        .find(|d| d.code == AuditIssueCode::WhereFilterEmpty)
        .expect("where_empty");
    assert_eq!(
        (wf.severity, wf.category),
        (
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::EvolutionaryEpistasis
        )
    );
    assert_no_code_str(&d_emp, "CLADE_CONSERVATION_SKIPPED", "where_empty");

    let base_seq = [Residue::A; 40];
    let mut ch_resc = make_minimal_chain_dto(&base_seq);
    ch_resc.surface_audit = Some(ChainSurfaceAuditDto::default());
    ch_resc.construct_rescue = Some(ConstructRescueReportDto {
        pross_rescue_mutations: Vec::new(),
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    });
    assert_has_code_sev(
        &wave1b_diags(
            &ch_resc,
            ConstructCompartmentIntent::Cytosolic,
            derive_test_biology_class(&ch_resc),
            ch_resc.cys_count,
            true,
        ),
        AuditSkippedCode::ProssRescueSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "none_needed",
    );
    Ok(())
}

#[test]
fn wave1b_req5_unmodeled_cys_parity_and_interchain_disulfide_accounting() {
    // Unmodeled-Cys parity (4 cases)
    let base_seq = [Residue::A; 40];
    let mut ch_cys = make_minimal_chain_dto(&base_seq);
    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 2,
        ..super::fixtures::default_surface_audit()
    });
    let d_odd = wave1b_diags(
        &ch_cys,
        ConstructCompartmentIntent::Secreted,
        derive_test_biology_class(&ch_cys),
        5,
        false,
    );
    assert_has_code_sev(
        &d_odd,
        AuditIssueCode::OddCysteineCountSecreted,
        ConstructDiagnosticSeverity::Warning,
        "odd5",
    );
    assert_no_code_str(&d_odd, "SURFACE_3D_AND_CYS_PASS", "odd5");

    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..super::fixtures::default_surface_audit()
    });
    let d_even = wave1b_diags(
        &ch_cys,
        ConstructCompartmentIntent::Secreted,
        derive_test_biology_class(&ch_cys),
        3,
        false,
    );
    assert_no_code_str(&d_even, "ODD_CYSTEINE_COUNT_SECRETED", "fab_even");
    assert_has_code_str(&d_even, "SURFACE_3D_AND_CYS_PASS", "fab_even");

    let d_fodd = wave1b_diags(
        &ch_cys,
        ConstructCompartmentIntent::Secreted,
        derive_test_biology_class(&ch_cys),
        2,
        false,
    );
    assert_has_code_sev(
        &d_fodd,
        AuditIssueCode::OddCysteineCountSecreted,
        ConstructDiagnosticSeverity::Warning,
        "fab_odd",
    );
    assert_no_code_str(&d_fodd, "SURFACE_3D_AND_CYS_PASS", "fab_odd");

    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 2,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(10),
            hse_up: 5,
            coord_8a: 8,
        }],
        exposed_free_cysteines_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let d_split = wave1b_diags(
        &ch_cys,
        ConstructCompartmentIntent::Secreted,
        derive_test_biology_class(&ch_cys),
        6,
        false,
    );
    assert_has_code_str(&d_split, "EXPOSED_FREE_CYSTEINE_3D", "split");
    assert_no_code_str(&d_split, "ODD_CYSTEINE_COUNT_SECRETED", "split");
}

// --- Wave 2A: Multidomain Cover, Pass-2 Rescaling & Composite Dual-Track ---

fn cover_hit(
    cid: u32,
    q_start: u16,
    q_end: u16,
    score: i32,
    bit_score: f32,
) -> TransitiveClusterHit {
    let span_len = q_end.saturating_sub(q_start).saturating_add(1);
    TransitiveClusterHit {
        centroid_seq_id: SeqId::new(cid).expect("sid"),
        alignment_score: score,
        bit_score,
        e_value: 1.0e-20,
        pct_id_to_query: 90,
        pct_id_aligned: 95,
        core_pct_id: 95,
        cov_query: 90,
        cov_target: 95,
        query_span: cspan(q_start, q_end),
        member_count: 4,
        cigar: format!("{span_len}="),
        query_to_centroid: SequenceDelta {
            start_pos: q_start.saturating_sub(1),
            ops: Vec::new(),
        },
        ..default_transitive_hit(cid, span_len)
    }
}

fn synth_domain_seq(seed: u64, len: usize, alphabet: &[u8]) -> String {
    let mut x = seed;
    let mut out = String::with_capacity(len);
    let mod_n = u64::try_from(alphabet.len()).expect("len");
    for _ in 0..len {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(char::from(
            alphabet[usize::try_from((x >> 33) % mod_n).expect("idx")],
        ));
    }
    out
}

fn mutate_positions(base: &str, positions: &[usize], alt: char) -> String {
    let mut chars: Vec<char> = base.chars().collect();
    for &p in positions {
        if let Some(slot) = chars.get_mut(p) {
            *slot = if *slot == alt { 'A' } else { alt };
        }
    }
    chars.into_iter().collect()
}

fn place_compact_3his_zn_pocket(
    atoms: &mut [BackboneResidueAtoms],
    i0: usize,
    i1: usize,
    i2: usize,
) {
    (atoms[i0], atoms[i1], atoms[i2]) = (
        place_atom_with_cb([2.0, 0.0, 0.0]),
        place_atom_with_cb([-2.0, 2.5, 0.0]),
        place_atom_with_cb([0.0, -2.5, 2.0]),
    );
}

#[test]
fn wave2a_find_uncovered_domain_segments_edge_cases() {
    assert_eq!(
        find_uncovered_domain_segments(&[], 200, 45, 2),
        vec![(0, 200)]
    );
    assert!(find_uncovered_domain_segments(&[], 44, 45, 2).is_empty());
    assert!(find_uncovered_domain_segments(&[], 0, 45, 2).is_empty());
    assert!(find_uncovered_domain_segments(&[], 200, 45, 0).is_empty());

    let full = cover_hit(0, 1, 238, 900, 350.0);
    assert!(find_uncovered_domain_segments(&[&full], 238, 45, 2).is_empty());
    assert!(
        find_uncovered_domain_segments(&[&cover_hit(0, 44, 200, 800, 300.0)], 244, 45, 2)
            .is_empty()
    );
    assert_eq!(
        find_uncovered_domain_segments(&[&full], 513, 45, 2),
        vec![(238, 513)]
    );

    let mid = cover_hit(0, 61, 160, 500, 200.0);
    assert_eq!(
        find_uncovered_domain_segments(&[&mid], 250, 45, 2),
        vec![(160, 250), (0, 60)]
    );
    assert_eq!(
        find_uncovered_domain_segments(&[&mid], 220, 45, 2),
        vec![(0, 60), (160, 220)]
    );

    let (h1, h2, h3) = (
        cover_hit(0, 51, 100, 300, 120.0),
        cover_hit(1, 145, 200, 300, 120.0),
        cover_hit(2, 281, 330, 300, 120.0),
    );
    assert_eq!(
        find_uncovered_domain_segments(&[&h1, &h2, &h3], 380, 45, 2),
        vec![(200, 280), (0, 50)]
    );
    let (oa, ob, cl) = (
        cover_hit(0, 10, 100, 400, 150.0),
        cover_hit(1, 95, 210, 350, 130.0),
        cover_hit(2, 260, 600, 300, 110.0),
    );
    assert_eq!(
        find_uncovered_domain_segments(&[&oa, &ob, &cl], 300, 45, 2),
        vec![(210, 259)]
    );
    assert!(
        crate::chain_eval::collect_pass1_cover_indices_and_uncovered(
            std::slice::from_ref(&full),
            238
        )
        .is_none()
    );
    assert!(
        crate::chain_eval::collect_pass1_cover_indices_and_uncovered(
            std::slice::from_ref(&full),
            99
        )
        .is_none()
    );
}

#[test]
fn flank_overhang_uses_interval_union_without_double_counting_overlapping_spans() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSMKTAYIAKQRQISFVKSHFSRQLEERLG"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    assert_eq!(seq.len(), 100);
    let span = |s: u16, e: u16, kind: pvault_core::biophysics::TopologySpanKind| {
        pvault_core::biophysics::TopologySpanDto {
            kind,
            span: ConstructSpan1::from_raw_1based(s, e).expect("valid span"),
            peak_score: 1.0,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }
    };
    // Three overlapping spans covering the exact same 50 aa [1..=50] sum to 150 aa naively,
    // but their exact set-union is 50 / 100 = 50% (< 70%).
    let overlapping = vec![
        span(
            1,
            50,
            pvault_core::biophysics::TopologySpanKind::SignalPeptide,
        ),
        span(
            1,
            50,
            pvault_core::biophysics::TopologySpanKind::LowComplexityIdr,
        ),
        span(
            1,
            50,
            pvault_core::biophysics::TopologySpanKind::TransmembraneHelix,
        ),
    ];
    assert!(
        !crate::chain_eval::is_flank_idr_or_sp_tm_overhang(&seq, 0, 100, &overlapping),
        "overlapping SP+IDR+TM spans on [1..=50] cover only 50% by interval union and must not double-count"
    );
    // Extending the union to 70 aa [1..=70] crosses the >= 70% threshold.
    let mut union_70 = overlapping;
    union_70.push(span(
        40,
        70,
        pvault_core::biophysics::TopologySpanKind::LowComplexityIdr,
    ));
    assert!(crate::chain_eval::is_flank_idr_or_sp_tm_overhang(
        &seq, 0, 100, &union_70
    ));
}

#[test]
fn wave2a_pass2_e_value_rescaling_and_superseding_merge() {
    let mut pssm = cover_hit(7, 1, 120, 9999, 62.5);
    pssm.e_value = rescale_pass2_e_value_for_full_query_len(62.5, 160, 120, 50_000_000, 100_000);
    let seg_ev = pssm.e_value;
    let rebased = rebase_and_gate_pass2_hit(pssm, 240, 500, (50_000_000, 100_000)).expect("pass2");
    assert_eq!(
        (
            rebased.query_span,
            rebased.query_to_centroid.start_pos,
            rebased.cov_query
        ),
        (cspan(241, 360), 240, 24)
    );
    assert!(
        (rebased.bit_score - 62.5).abs() < 1.0e-6
            && rebased.e_value >= seg_ev
            && rebased.e_value <= 1.0e-3
    );

    assert!(
        rebase_and_gate_pass2_hit(
            cover_hit(8, 1, 120, 400, 120.0),
            400,
            500,
            (50_000_000, 100_000)
        )
        .is_none()
    );
    assert!(
        rebase_and_gate_pass2_hit(
            cover_hit(9, 1, 60, 40, 22.0),
            100,
            300,
            (50_000_000, 100_000)
        )
        .is_none()
    );
    assert!(
        rebase_and_gate_pass2_hit(
            cover_hit(10, 1, 25, 200, 80.0),
            100,
            300,
            (50_000_000, 100_000)
        )
        .is_none()
    );

    let mut matched = vec![
        cover_hit(1, 1, 238, 1200, 460.0),
        cover_hit(2, 220, 480, 180, 65.0),
        cover_hit(10, 1, 235, 1100, 420.0),
    ];
    merge_pass2_domain_hits(
        &mut matched,
        &[0],
        vec![cover_hit(2, 254, 513, 1050, 410.0)],
    );
    assert_eq!(
        (
            matched[0].cluster_id,
            matched[1].cluster_id,
            matched[1].query_span,
            matched[2].cluster_id
        ),
        (
            ClusterId::new(1).expect("1"),
            ClusterId::new(2).expect("2"),
            cspan(254, 513),
            ClusterId::new(10).expect("10")
        ),
    );
    assert_eq!(
        matched
            .iter()
            .filter(|h| h.cluster_id == ClusterId::new(2).expect("2"))
            .count(),
        1
    );
}

fn build_wave2a_top32_chimera_vault() -> (TestVaultHandle, String, String) {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let dom_a = synth_domain_seq(0x000A_11CE_0001, 130, SAFE_AA);
    let dom_b = mutate_ascii(
        &synth_domain_seq(0xB0B0_0002, 120, SAFE_AA),
        &[(30, b'H'), (50, b'H'), (70, b'H')],
    );

    let mut sto = String::new();
    for k in 0..40usize {
        let s0 = if k == 0 {
            dom_a.clone()
        } else {
            mutate_positions(&dom_a, &[k % 120], 'A')
        };
        let s1 = mutate_positions(&s0, &[(k + 7) % 120, (k + 19) % 120], 'V');
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID DomA_{k}\n#=GF AC PF92001.1\nP10{:03}_HUMAN/1-130 {s0}\nP10{:03}_MOUSE/1-130 {s1}\n//",
            k + 1,
            k + 1
        );
    }
    let dom_b_sib = mutate_positions(&dom_b, &[10, 20, 85], 'L');
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID DomB_CAH2\n#=GF AC PF92002.1\nP20001_HUMAN/1-120 {dom_b}\nP20001_MOUSE/1-120 {dom_b_sib}\n//"
    );

    let mut dom_b_holo_atoms = synthesize_compact_globular_backbone(&parse_res(&dom_b));
    place_compact_3his_zn_pocket(&mut dom_b_holo_atoms, 30, 50, 70);
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::new("1DMA_A", &dom_a)
                .secondary("P10001")
                .resolution(1.6)
                .quality(20)
                .build(),
            TestP3dChainSpec::afdb("AF-P20001-F1", &dom_b)
                .secondary("P20001")
                .quality(92)
                .build(),
            TestP3dChainSpec::new("2CAH_A", &dom_b)
                .secondary("P20001")
                .resolution(1.4)
                .quality(18)
                .geometry(TestBackboneGeometry::CustomAtoms(dom_b_holo_atoms))
                .cofactors(vec![zn], vec![30, 50, 70])
                .build(),
        ],
    );
    (h, dom_a, dom_b)
}

#[test]
fn wave2a_chimera_top32_saturation_pass2_discovers_domain_b_composite_3d_zn_and_linker() {
    let (h, dom_a, dom_b) = build_wave2a_top32_chimera_vault();
    let rep = audit_fasta(
        &h.service,
        &format!(">chimera_domA_domB\n{dom_a}GGGGSGGGGSGGGGS{dom_b}"),
    );
    let ch = &rep.chains[0];
    let surf = ch.surface_audit.as_ref().expect("composite surf");
    assert_eq!(
        (
            surf.projected_domains.len(),
            surf.projected_domains[0].template_accession.as_str(),
            surf.projected_domains[1].template_accession.as_str()
        ),
        (2, "1DMA_A", "2CAH_A")
    );
    assert_has_code_sev(
        &rep.all_diagnostics(),
        AuditIssueCode::MultidomainComposite3dProjection,
        ConstructDiagnosticSeverity::Info,
        "composite",
    );
    assert!(
        ch.cofactors
            .iter()
            .any(|c| c.provenance == CofactorProvenance::PdbHolo
                && c.label.eq_ignore_ascii_case("ZN")
                && c.verified_3d)
    );
    assert_eq!(ch.domains.len(), 2);
    assert!(
        ch.inter_domain_linkers
            .iter()
            .any(|lnk| lnk.sequence.contains("GGGGS"))
    );

    let mono_rep = audit_fasta(&h.service, &format!(">monomer_domA\n{dom_a}"));
    assert!(
        mono_rep.chains[0]
            .surface_audit
            .as_ref()
            .is_some_and(|s| s.projected_domains.is_empty())
    );

    let tail_rep = audit_fasta(
        &h.service,
        &format!(">monomer_plus_60aa_tail\n{dom_a}{}", "GGGGS".repeat(12)),
    );
    assert!(
        tail_rep.chains[0]
            .surface_audit
            .as_ref()
            .is_none_or(|s| s.projected_domains.is_empty())
            && tail_rep.chains[0].domains.len() <= 1
    );
}

fn eval_composite_with_poisoned_spine(
    svc: &VaultService<LocalMmapStorage>,
    seq: &[Residue],
    cover: &[&TransitiveClusterHit],
    superseded_p3d: &Arc<PrecomputedCluster3d>,
    stu: CofactorCode,
) -> UnifiedDomain3dOutcome {
    let mut poisoned_mask = vec![false; seq.len()];
    poisoned_mask[5..=7].fill(true);
    let mut spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    spine.pre_resolved_3d = Some(Arc::clone(superseded_p3d));
    spine.cofactor_pocket_mask = FrameMask::from_vec(poisoned_mask);
    spine.verified_3d_cofactors = vec![stu];

    let poly = PolypeptideSlice::full_length(seq);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let topos = compute_domain_cover_topologies(cover, seq.len());
    let segments: Vec<_> = cover
        .iter()
        .zip(topos)
        .enumerate()
        .map(
            |(idx, (&hit, (topology, residue_map)))| crate::chain_eval::DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: idx == 0,
                label: format!("dom_{idx}"),
            },
        )
        .collect();
    let audit = crate::AuditSvc(svc);
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    let admitted = audit
        .try_admit_composite_3d_domains(
            seq,
            &segments,
            &spine,
            &stage2,
            crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                false,
            ),
            pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        )
        .expect("admitted");
    let resolved_3d_mask = ChainStructuralModel::compute_resolved_3d_mask(&admitted, seq.len());
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    audit.evaluate_chain_domains_surface_and_rescue(
        admitted,
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: true,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask,
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::default(),
        },
        &mut mpnn_cache,
    )
}

fn build_wave2a_dual_track_chimera_vault()
-> (TestVaultHandle, String, String, CofactorCode, CofactorCode) {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let dom_a = mutate_ascii(
        &synth_domain_seq(0xCAFE_1001, 160, SAFE_AA),
        &[(30, b'H'), (50, b'H'), (70, b'H')],
    );
    let dom_b = mutate_ascii(
        &synth_domain_seq(0xDEAD_2002, 120, SAFE_AA),
        &[
            (20, b'K'),
            (21, b'K'),
            (22, b'K'),
            (60, b'K'),
            (61, b'K'),
            (62, b'K'),
        ],
    );
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\nP30001_HUMAN/1-160 {dom_a}\n//\n# STOCKHOLM 1.0\n#=GF ID DomB\nP30002_HUMAN/1-120 {dom_b}\n//\n"
    );
    let (zn, stu) = (
        CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
        CofactorCode::from_ascii_trimmed("STU").expect("STU"),
    );

    let mut atoms_a_low = synthesize_compact_globular_backbone(&parse_res(&dom_a[..155]));
    (atoms_a_low[5], atoms_a_low[6], atoms_a_low[7]) = (
        place_atom_with_cb([25.0, 0.0, 0.0]),
        place_atom_with_cb([27.0, 1.0, 0.0]),
        place_atom_with_cb([26.0, -1.0, 1.0]),
    );
    let mut atoms_a_hi = synthesize_compact_globular_backbone(&parse_res(&dom_a[..135]));
    place_compact_3his_zn_pocket(&mut atoms_a_hi, 30, 50, 70);
    let pi = std::f32::consts::PI;
    let atoms_b_ext = synthesize_ideal_backbone(
        &parse_res(&dom_b),
        &[(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); 120],
    );

    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::afdb("AF-P30001-F1", &dom_a)
                .secondary("P30001")
                .quality(90)
                .build(),
            TestP3dChainSpec::new("3LOW_A", &dom_a[..155])
                .secondary("P30001")
                .resolution(3.2)
                .quality(45)
                .geometry(TestBackboneGeometry::CustomAtoms(atoms_a_low))
                .cofactors(vec![stu], vec![5, 6, 7])
                .build(),
            TestP3dChainSpec::new("1HZN_A", &dom_a[..135])
                .secondary("P30001")
                .resolution(1.4)
                .quality(16)
                .geometry(TestBackboneGeometry::CustomAtoms(atoms_a_hi))
                .cofactors(vec![zn], vec![30, 50, 70])
                .build(),
            TestP3dChainSpec::afdb("AF-P30002-F1", &dom_b)
                .secondary("P30002")
                .quality(40)
                .geometry(TestBackboneGeometry::CustomAtoms(atoms_b_ext))
                .build(),
            TestP3dChainSpec::new("2FIB_A", &dom_b)
                .secondary("P30002")
                .resolution(1.6)
                .quality(18)
                .build(),
        ],
    );
    (h, dom_a, dom_b, zn, stu)
}

fn assert_projected_domain_pair(sa: &ChainSurfaceAuditDto, expected: [&str; 2]) {
    assert_eq!(
        (
            sa.projected_domains.len(),
            sa.projected_domains[0].template_accession.as_str(),
            sa.projected_domains[1].template_accession.as_str()
        ),
        (2, expected[0], expected[1])
    );
}

#[test]
fn wave2a_composite_3d_domain_frame_dual_track_and_permutation_invariance() {
    let (h, dom_a, dom_b, zn, stu) = build_wave2a_dual_track_chimera_vault();
    let (ab_res, ba_res) = (
        parse_res(&format!("{dom_a}GGGGSGGGGSGGGGS{dom_b}")),
        parse_res(&format!("{dom_b}GGGGSGGGGSGGGGS{dom_a}")),
    );
    let superseded = Arc::new(
        h.service
            .load_canonical_p3d_chain_as_precomputed("3LOW_A")
            .expect("3LOW_A"),
    );
    let out_ab = eval_composite_with_poisoned_spine(
        &h.service,
        &ab_res,
        &[
            &cover_hit(0, 1, 160, 800, 310.0),
            &cover_hit(1, 176, 295, 600, 240.0),
        ],
        &superseded,
        stu,
    );
    let out_ba = eval_composite_with_poisoned_spine(
        &h.service,
        &ba_res,
        &[
            &cover_hit(1, 1, 120, 600, 240.0),
            &cover_hit(0, 136, 295, 800, 310.0),
        ],
        &superseded,
        stu,
    );

    let (sa_ab, sa_ba) = (
        out_ab.structural_model.surface_audit.as_ref().expect("ab"),
        out_ba.structural_model.surface_audit.as_ref().expect("ba"),
    );
    assert_projected_domain_pair(sa_ab, ["1HZN_A", "2FIB_A"]);
    assert_projected_domain_pair(sa_ba, ["2FIB_A", "1HZN_A"]);
    assert_eq!(
        (
            &out_ab.structural_model.verified_3d_cofactors,
            &out_ba.structural_model.verified_3d_cofactors
        ),
        (&vec![zn], &vec![zn])
    );
    assert!(
        out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[5..=7]
            .iter()
            .all(|&b| !b)
    );
    assert!(
        out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[5..=7]
            .iter()
            .all(|&b| !b)
    );
    assert!(
        [30, 50, 70]
            .iter()
            .all(|&i| out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[i])
    );
    assert!(
        [165, 185, 205]
            .iter()
            .all(|&i| out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[i])
    );
    assert!(
        out_ba
            .serp_outcome
            .proposals()
            .iter()
            .all(|p| p.span.start_1based() > 120)
    );
}

// --- Wave 2B: Dual-Track Templates, NMR Promotion & Stage-5 Fallback ---

const HIS6_BEFORE_SP_INS_123: &str = concat!(
    "MGSSHHHHHHSSGMALWMRLLPLLALLALWGPDPAAA",
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);

fn single_chain_p3d_vault(acc: &str, seq: &str, chains: Vec<P3dChainInput>) -> TestVaultHandle {
    open_sto_p3d_vault_unwarmed(
        &format!("# STOCKHOLM 1.0\n#=GF ID Wave2bFam\n{acc} {seq}\n//\n"),
        chains,
    )
}

fn place_disulfide_pair(atoms: &mut [BackboneResidueAtoms], i: usize, j: usize, base: [f32; 3]) {
    let (ca_i, ca_j) = (base, [base[0] + 5.4, base[1], base[2]]);
    atoms[i] = BackboneResidueAtoms {
        n: [ca_i[0] - 1.2, ca_i[1] - 0.8, ca_i[2]],
        ca: ca_i,
        c: [ca_i[0] - 0.4, ca_i[1] + 1.4, ca_i[2]],
        o: [ca_i[0] - 0.8, ca_i[1] + 2.4, ca_i[2]],
        cb: [base[0] + 0.8, base[1] + 1.2, base[2]],
    };
    atoms[j] = BackboneResidueAtoms {
        n: [ca_j[0] + 1.2, ca_j[1] - 0.8, ca_j[2]],
        ca: ca_j,
        c: [ca_j[0] + 0.4, ca_j[1] + 1.4, ca_j[2]],
        o: [ca_j[0] + 0.8, ca_j[1] + 2.4, ca_j[2]],
        cb: [base[0] + 4.6, base[1] + 1.2, base[2]],
    };
}

fn lookup_p3d_chain_id(svc: &VaultService<LocalMmapStorage>, acc: &str) -> u32 {
    svc.structure_vault()
        .expect("p3d")
        .resolve_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(acc))
        .first()
        .expect(acc)
        .get()
}

fn stage5_hit(
    svc: &VaultService<LocalMmapStorage>,
    acc: &str,
    source: &str,
    res: Option<f32>,
    pct_cov: (u8, u8),
    q_span: (u16, u16),
    span_len: u16,
) -> P3dStructuralSearchHitDto {
    P3dStructuralSearchHitDto {
        secondary_accession: None,
        description: String::new(),
        resolution_angstroms: res,
        source: source.to_owned(),
        bit_score: 150.0,
        e_value: 1e-20,
        pct_id_1d: pct_cov.0,
        pct_id_3di: pct_cov.0,
        cov_query: pct_cov.1,
        cov_target: 100,
        query_span: cspan(q_span.0, q_span.1),
        tm_score: 0.92,
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.9),
        fold_similarity_class: String::new(),
        ..make_pdb_hit(lookup_p3d_chain_id(svc, acc), acc, span_len)
    }
}

#[test]
fn one_mutation_stability_prefers_xray_nmr_and_highres_experimental_over_afdb() {
    let wt_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE",
        "RVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDL"
    );
    let pdb_mut_str = mutate_ascii(wt_str, &[(70, b'A')]);
    let query_mut_str = mutate_ascii(wt_str, &[(25, b'A')]);
    let check = |acc: &str, chains: Vec<P3dChainInput>, expected: &str| {
        let h = single_chain_p3d_vault(acc, wt_str, chains);
        for (hdr, seq) in [
            ("WT_TEM1", wt_str),
            ("TEM1_S70A_dead", query_mut_str.as_str()),
        ] {
            let rep = audit_fasta(&h.service, &format!(">{hdr}\n{seq}"));
            assert_eq!(
                rep.chains[0]
                    .surface_audit
                    .as_ref()
                    .and_then(|s| s.template_accession.as_deref()),
                Some(expected),
                "{hdr}"
            );
        }
    };

    check(
        "P62593",
        vec![
            TestP3dChainSpec::afdb("AF-P62593-F1", wt_str)
                .quality(94)
                .build(),
            TestP3dChainSpec::new("1BTL_A", &pdb_mut_str)
                .secondary("P62593")
                .resolution(1.80)
                .quality(36)
                .build(),
        ],
        "1BTL_A",
    );
    check(
        "P62594",
        vec![
            TestP3dChainSpec::afdb("AF-P62594-F1", wt_str)
                .secondary("P62594")
                .quality(94)
                .build(),
            TestP3dChainSpec::new("2NMR_A", &pdb_mut_str)
                .secondary("P62594")
                .no_resolution()
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
        ],
        "2NMR_A",
    );
    check(
        "P62595",
        vec![
            TestP3dChainSpec::new("3LOW_A", wt_str)
                .secondary("P62595")
                .resolution(3.20)
                .quality(60)
                .build(),
            TestP3dChainSpec::new("1HIR_A", &pdb_mut_str)
                .secondary("P62595")
                .resolution(1.60)
                .quality(28)
                .build(),
        ],
        "1HIR_A",
    );
}

#[test]
fn preproinsulin_and_canonical_123aa_his6_before_sp_ins_prefer_nmr_2kqp_and_preserve_all_3_disulfides()
 {
    let ins_res = parse_res(INS_HUMAN_110);
    assert_eq!(
        (ins_res.len(), parse_res(HIS6_BEFORE_SP_INS_123).len()),
        (110, 123)
    );
    let proins_str = &INS_HUMAN_110[24..110];

    let mut afdb_atoms = synthesize_compact_globular_backbone(&ins_res);
    for (k, &c_idx) in [30usize, 42, 95, 108].iter().enumerate() {
        afdb_atoms[c_idx] = place_atom_with_cb([80.0 + (k as f32) * 25.0, 80.0, 0.0]);
    }
    place_disulfide_pair(&mut afdb_atoms, 94, 99, [40.0, 40.0, 0.0]);
    let mut afdb_plddt = vec![42u8; 110];
    afdb_plddt[24..54].fill(78);
    afdb_plddt[89..110].fill(78);

    let mut nmr_atoms = synthesize_compact_globular_backbone(&ins_res[24..110]);
    place_disulfide_pair(&mut nmr_atoms, 6, 71, [0.0, 40.0, 0.0]);
    place_disulfide_pair(&mut nmr_atoms, 18, 84, [20.0, 40.0, 0.0]);
    place_disulfide_pair(&mut nmr_atoms, 70, 75, [40.0, 40.0, 0.0]);

    let h = single_chain_p3d_vault(
        "P01308",
        INS_HUMAN_110,
        vec![
            TestP3dChainSpec::afdb("AF-P01308-F1", INS_HUMAN_110)
                .secondary("P01308")
                .quality(58)
                .quality_vec(afdb_plddt)
                .geometry(TestBackboneGeometry::CustomAtoms(afdb_atoms))
                .build(),
            TestP3dChainSpec::new("2KQP_A", proins_str)
                .secondary("P01308")
                .span(24, 86)
                .no_resolution()
                .quality(0)
                .quality_vec(Vec::new())
                .geometry(TestBackboneGeometry::CustomAtoms(nmr_atoms))
                .build(),
        ],
    );
    for (hdr, seq) in [
        ("INS_HUMAN", INS_HUMAN_110),
        ("His6_before_SP_INS", HIS6_BEFORE_SP_INS_123),
    ] {
        let rep = audit_with_intent(
            &h.service,
            &format!(">{hdr}\n{seq}"),
            ConstructCompartmentIntent::Secreted,
        );
        let surf = rep.chains[0].surface_audit.as_ref().expect("surf");
        assert_eq!(
            (
                surf.template_accession.as_deref(),
                surf.disulfide_pairs_total_count,
                surf.exposed_free_cysteines_total_count
            ),
            (Some("2KQP_A"), 3, 0)
        );
    }
    let (ce_surf, _) = crate::AuditSvc(&h.service).evaluate_cluster_3d_surface_and_crop_for_test(
        &Cluster3dConstructEvalRequest {
            cluster_id: ClusterId::new(0).expect("cid0"),
            construct_residues: &ins_res,
            intent: ConstructCompartmentIntent::Secreted,
            rescue_spec: None,
        },
    );
    let csurf = ce_surf.expect("cluster surf");
    assert_eq!(
        (
            csurf.template_accession.as_deref(),
            csurf.disulfide_pairs_total_count
        ),
        (Some("2KQP_A"), 3)
    );
}

#[test]
fn post_sp_mature_coverage_redundant_wwpdb_presort_and_explicit_header_pins() {
    let construct_res = parse_res(HIS6_BEFORE_SP_INS_123);
    let tag_only = construct_res[..65].to_vec();
    let tag_p3d = build_synthetic_precomputed_3d(
        &tag_only,
        synthesize_compact_globular_backbone(&tag_only),
        None,
    );
    let proj = AtomConstructProjection::<Construct>::build(&tag_p3d, &construct_res);
    let cov =
        proj.projected_identity_and_coverage(tag_p3d.active_3d_residues(), &construct_res, 65);
    assert!(cov.raw_cov_pct >= 50 && cov.mature_cov_pct == 0);
    assert_eq!(
        proj.projected_identity_and_coverage(tag_p3d.active_3d_residues(), &construct_res, 999)
            .mature_cov_pct,
        0
    );

    let wt_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let mut chains = vec![
        TestP3dChainSpec::afdb("AF-P77777-F1", wt_str)
            .secondary("P77777")
            .quality(94)
            .build(),
    ];
    chains.extend((0..10u8).map(|i| {
        TestP3dChainSpec::new(&format!("4LO{i}_A"), wt_str)
            .secondary("P77777")
            .resolution(3.40)
            .quality(70)
            .build()
    }));
    chains.push(
        TestP3dChainSpec::new("1BST_A", wt_str)
            .secondary("P77777")
            .resolution(1.50)
            .quality(24)
            .build(),
    );
    let h1 = single_chain_p3d_vault("P77777", wt_str, chains);
    assert_eq!(
        audit_fasta(&h1.service, &format!(">REDUNDANT\n{wt_str}")).chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("1BST_A")
    );

    let h2 = single_chain_p3d_vault(
        "P88888",
        wt_str,
        vec![
            TestP3dChainSpec::afdb("AF-P88888-F1", wt_str)
                .secondary("P88888")
                .quality(95)
                .build(),
            TestP3dChainSpec::new("1PIN_A", wt_str)
                .secondary("P88888")
                .resolution(1.70)
                .quality(30)
                .build(),
            TestP3dChainSpec::new("2NMR_A", wt_str)
                .secondary("P88888")
                .no_resolution()
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
        ],
    );
    let tpl_of = |fasta: &str| -> Vec<Option<String>> {
        let rep = audit_fasta(&h2.service, fasta);
        rep.chains
            .iter()
            .map(|c| {
                rep.resolve_chain(c.chain_id)
                    .and_then(|r| r.surface_audit.as_ref())
                    .and_then(|s| s.template_accession.clone())
            })
            .collect()
    };
    assert_eq!(
        tpl_of(&format!(">AF-P88888-F1\n{wt_str}")),
        vec![Some("AF-P88888-F1".to_owned())]
    );
    assert_eq!(
        tpl_of(&format!(">2NMR_A\n{wt_str}")),
        vec![Some("2NMR_A".to_owned())]
    );
    assert_eq!(
        tpl_of(&format!(">AF-P88888-F1\n{wt_str}\n>WT\n{wt_str}")),
        vec![Some("1PIN_A".to_owned()), Some("1PIN_A".to_owned())]
    );
    assert_eq!(
        tpl_of(&format!(">WT\n{wt_str}\n>AF-P88888-F1\n{wt_str}")),
        vec![Some("1PIN_A".to_owned()), Some("1PIN_A".to_owned())]
    );
}

#[test]
fn dual_track_pdb_disulfides_and_afdb_tail_cropping() {
    let n_tail = "GGGGSGGGGSGGGGSGGGGSGGGGSGGGG";
    let core_str = mutate_ascii(
        concat!(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
            "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE",
            "RVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQ"
        ),
        &[
            (15, b'C'),
            (45, b'C'),
            (75, b'C'),
            (105, b'C'),
            (130, b'C'),
            (155, b'C'),
        ],
    );
    let full_str = format!("{n_tail}{core_str}PEDSQEPKSEDSQEPKSEDSQEPKSEDSQE");
    let full_res = parse_res(&full_str);

    let mut pdb_atoms = synthesize_compact_globular_backbone(&full_res[29..200]);
    place_disulfide_pair(&mut pdb_atoms, 15, 45, [0.0, 50.0, 0.0]);
    place_disulfide_pair(&mut pdb_atoms, 75, 105, [20.0, 50.0, 0.0]);
    place_disulfide_pair(&mut pdb_atoms, 130, 155, [40.0, 50.0, 0.0]);
    let pdb_chain = TestP3dChainSpec::new("4COR_A", &core_str)
        .secondary("P55501")
        .span(29, 171)
        .resolution(1.85)
        .quality(34)
        .geometry(TestBackboneGeometry::CustomAtoms(pdb_atoms))
        .cofactors(
            vec![CofactorCode::from_ascii_const(b"ATP")],
            vec![10, 11, 12],
        )
        .build();

    let mut afdb_atoms = synthesize_compact_globular_backbone(&full_res);
    for (k, atom) in afdb_atoms[..29].iter_mut().enumerate() {
        *atom = place_atom_with_cb([-120.0 + (k as f32) * 3.8, -80.0, -80.0]);
    }
    for (k, atom) in afdb_atoms[200..].iter_mut().enumerate() {
        *atom = place_atom_with_cb([120.0 + (k as f32) * 3.8, 80.0, 80.0]);
    }
    for (k, &c_idx) in [44usize, 74, 104, 134, 159, 184].iter().enumerate() {
        afdb_atoms[c_idx] = place_atom_with_cb([0.0, 140.0 + (k as f32) * 20.0, 0.0]);
    }
    let mut afdb_q = vec![32u8; 230];
    afdb_q[29..200].fill(92);
    let afdb_chain = TestP3dChainSpec::afdb("AF-P55501-F1", &full_str)
        .secondary("P55501")
        .quality(76)
        .quality_vec(afdb_q)
        .geometry(TestBackboneGeometry::CustomAtoms(afdb_atoms))
        .build();

    let h = single_chain_p3d_vault("P55501", &full_str, vec![afdb_chain, pdb_chain]);
    let rep = audit_fasta(&h.service, &format!(">DUAL_TRACK\n{full_str}"));
    let ch = &rep.chains[0];
    let surf = ch.surface_audit.as_ref().expect("surf");
    assert_eq!(
        (
            surf.template_accession.as_deref(),
            surf.template_source.map(StructureSource::as_str),
            surf.disulfide_pairs_total_count
        ),
        (Some("4COR_A"), Some("pdb100"), 3)
    );
    assert!(
        ch.crop().crop_applied
            && ch.crop().trimmed_n_term_residues >= 15
            && ch.crop().trimmed_c_term_residues >= 15
    );
    let rec = ch.crop().recommended_span.expect("rec");
    assert!(rec.start_1based() <= 38 && rec.end_1based() >= 190);
    assert!(
        ch.crop()
            .topology_spans
            .iter()
            .any(|sp| sp.kind == TopologySpanKind::LowComplexityIdr
                && sp.provenance == Some(DisorderSpanProvenance::Confirmed3d))
    );
}

#[test]
fn dual_track_reconciled_fold_authority_prevents_split_brain() {
    use core::f32::consts::PI;

    let seq_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let res = parse_res(seq_str);
    let poly = PolypeptideSlice::full_length(&res);
    let mut pdb_primary =
        build_synthetic_precomputed_3d(&res, synthesize_compact_globular_backbone(&res), None);
    (
        pdb_primary.resolved_3d.structure_source,
        pdb_primary.resolved_3d.ensemble.state0.quality_q,
    ) = (Some(StructureSource::WwPdb), vec![34u8; res.len()]);
    let ext_atoms = synthesize_ideal_backbone(
        &res,
        &vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()],
    );
    let mut distorted_afdb = build_synthetic_precomputed_3d(&res, ext_atoms, None);
    (
        distorted_afdb.resolved_3d.structure_source,
        distorted_afdb.resolved_3d.ensemble.state0.quality_q,
    ) = (Some(StructureSource::AfdbSwissProt), vec![60u8; res.len()]);
    let afdb_proj = AtomConstructProjection::build(&distorted_afdb, &res);
    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: poly,
        pre_resolved_3d: Some(&pdb_primary),
        afdb_disorder_track: Some(AfdbDisorderTrack {
            p3d: Arc::new(distorted_afdb),
            projection: afdb_proj,
        }),
        sp_override: SignalPeptideOverride::Predicted,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(
        ),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
        direct_primary_verified_cofactors: &[],
    });
    let mut spine = PrecomputedChainSpine::empty_short_circuit(res.len());
    (spine.pre_resolved_3d, spine.core) = (Some(Arc::new(pdb_primary)), core);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: compute_soluble_core_crop(poly),
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cleavage,
    });
    assert_eq!(
        out.fold_authority,
        Some(GlobularFoldAuthority::NonGlobularExtended)
    );
    assert_eq!(
        crate::crop_3d::classify_3d_fold_authority(
            spine.core.afdb_disorder_track.as_ref().map_or_else(
                || spine.pre_resolved_3d.as_deref().expect("pdb"),
                |t| t.p3d.as_ref(),
            )
        ),
        GlobularFoldAuthority::NonGlobularExtended,
    );
}

const DUAL_TRACK_SEQ_120: &str = concat!(
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
);

#[test]
fn dual_track_afdb_primary_and_distant_afdb_abstention() {
    let res = parse_res(DUAL_TRACK_SEQ_120);
    let poly = PolypeptideSlice::full_length(&res);

    // AFDB primary -> zero-overhead (no disorder track); distant AFDB -> abstains
    let h_af = single_chain_p3d_vault(
        "P44401",
        DUAL_TRACK_SEQ_120,
        vec![
            TestP3dChainSpec::afdb("AF-P44401-F1", DUAL_TRACK_SEQ_120)
                .secondary("P44401")
                .quality(92)
                .build(),
        ],
    );
    let r_af = crate::AuditSvc(&h_af.service).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">AF_ONLY",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &[],
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert!(r_af.primary_3d.is_some() && r_af.afdb_disorder_track.is_none());

    let distant_str: String = DUAL_TRACK_SEQ_120
        .bytes()
        .enumerate()
        .map(|(i, b)| {
            if i < 30 {
                if b == b'A' { 'G' } else { 'A' }
            } else {
                char::from(b)
            }
        })
        .collect();
    let h_dist = single_chain_p3d_vault(
        "P44402",
        DUAL_TRACK_SEQ_120,
        vec![
            TestP3dChainSpec::new("2EXP_A", DUAL_TRACK_SEQ_120)
                .secondary("P44402")
                .no_resolution()
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
            TestP3dChainSpec::afdb("AF-P44402-F1", &distant_str)
                .secondary("P44402")
                .quality(90)
                .build(),
        ],
    );
    let r_dist = crate::AuditSvc(&h_dist.service).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">DISTANT",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &[],
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        r_dist
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2EXP_A")
    );
    assert!(r_dist.afdb_disorder_track.is_none());
}

#[test]
fn dual_track_stage5_fallback_prefers_full_length_afdb_over_distant_or_partial_pdb() {
    let res = parse_res(DUAL_TRACK_SEQ_120);
    let poly = PolypeptideSlice::full_length(&res);

    // Stage-5 fallback prefers full-length AFDB over distant (53%) or partial (52%) experimental hit
    let dist_exp = mutate_positions(DUAL_TRACK_SEQ_120, &(0..56).collect::<Vec<_>>(), 'G');
    let afdb_99 = mutate_ascii(DUAL_TRACK_SEQ_120, &[(10, b'S')]);
    let h_s5 = single_chain_p3d_vault(
        "UNRELATED",
        "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
        vec![
            TestP3dChainSpec::new("1DST_A", &dist_exp)
                .resolution(1.5)
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
            TestP3dChainSpec::new("1PRT_A", &DUAL_TRACK_SEQ_120[..63])
                .resolution(1.5)
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
            TestP3dChainSpec::afdb("AF-STAGE5-F1", &afdb_99)
                .quality(92)
                .build(),
        ],
    );
    let hits_s5 = vec![
        stage5_hit(
            &h_s5.service,
            "1DST_A",
            "wwpdb",
            Some(1.5),
            (53, 100),
            (1, 120),
            120,
        ),
        stage5_hit(
            &h_s5.service,
            "1PRT_A",
            "wwpdb",
            Some(1.5),
            (100, 52),
            (1, 63),
            63,
        ),
        stage5_hit(
            &h_s5.service,
            "AF-STAGE5-F1",
            "afdb_swissprot",
            None,
            (99, 100),
            (1, 120),
            120,
        ),
    ];
    let r_s5 = crate::AuditSvc(&h_s5.service).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">NOVEL_STAGE5_QUERY",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: None,
            exact_member_anchor: None,
            structural_hits: &hits_s5,
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        r_s5.primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("AF-STAGE5-F1")
    );
    assert!(r_s5.afdb_disorder_track.is_none());
}

#[test]
fn dual_track_gapped_projection_defeats_inflated_query_span() {
    // Exact post-load projection defeats inflated query_span (1GAP_A vs 2KQP_A)
    let mut ins_mut = parse_res(INS_HUMAN_110);
    ins_mut[50] = Residue::S;
    let h_gap = single_chain_p3d_vault(
        "UNRELATED",
        "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
        vec![
            TestP3dChainSpec::new("1GAP_A", &INS_HUMAN_110[..61])
                .resolution(1.5)
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
            TestP3dChainSpec::new("2KQP_A", &INS_HUMAN_110[24..])
                .span(24, 86)
                .no_resolution()
                .quality(0)
                .quality_vec(Vec::new())
                .build(),
        ],
    );
    let hits_gap = vec![
        stage5_hit(
            &h_gap.service,
            "1GAP_A",
            "wwpdb",
            Some(1.5),
            (98, 55),
            (1, 110),
            61,
        ),
        stage5_hit(
            &h_gap.service,
            "2KQP_A",
            "wwpdb",
            None,
            (98, 78),
            (25, 110),
            86,
        ),
    ];
    let r_gap = crate::AuditSvc(&h_gap.service).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">PREPROINSULIN_STAGE5_GAPPED",
            construct_slice: PolypeptideSlice::full_length(&ins_mut),
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: None,
            exact_member_anchor: None,
            structural_hits: &hits_gap,
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        r_gap
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2KQP_A")
    );
}

#[test]
fn dual_track_chimeric_by_accession_fusions_never_starve_stage5_nmr() {
    // 10 chimeric ByAccession fusions never starve certified Stage-5 NMR 2KQP_A
    let chim_seq = "KTEWDMQRYN".repeat(12);
    let mut chim_chains = vec![
        TestP3dChainSpec::afdb("AF-P01308-F1", INS_HUMAN_110)
            .secondary("P01308")
            .quality(85)
            .build(),
        TestP3dChainSpec::new("2KQP_A", &INS_HUMAN_110[24..])
            .secondary("P01308")
            .span(24, 86)
            .no_resolution()
            .quality(0)
            .quality_vec(Vec::new())
            .build(),
    ];
    chim_chains.extend((0..10).map(|i| {
        TestP3dChainSpec::new(&format!("1CH{i}_A"), &chim_seq)
            .secondary("P01308")
            .resolution(1.50)
            .quality(25)
            .build()
    }));
    let h_chim = single_chain_p3d_vault("P01308", INS_HUMAN_110, chim_chains);
    let hits_chim = vec![stage5_hit(
        &h_chim.service,
        "2KQP_A",
        "wwpdb",
        None,
        (100, 78),
        (25, 110),
        86,
    )];
    let ins_res = parse_res(INS_HUMAN_110);
    let r_chim = crate::AuditSvc(&h_chim.service).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">INS_HUMAN",
            construct_slice: PolypeptideSlice::full_length(&ins_res),
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &hits_chim,
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        r_chim
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2KQP_A")
    );
    assert_eq!(
        r_chim.afdb_disorder_track.as_ref().and_then(|t| t
            .p3d
            .resolved_3d
            .primary_accession
            .as_deref()),
        Some("AF-P01308-F1")
    );
}

// --- Wave 3 PR8: Long-Sequence DP Budgets & Giant Chimera Recall ---

fn deterministic_protein_seq(len: usize, mut rng: u64) -> String {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        out.push(char::from(AA[usize::try_from(rng % 20).expect("mod 20")]));
    }
    out
}

#[test]
fn giant_query_budget_tier_and_audit_pass2_flank_policy_invariants() {
    for (lens, exp_tier, p1_two, p2_two) in [
        (
            [1usize, 384, 1_024, 1_610, 2_048].as_slice(),
            GiantQueryBudgetTier::StandardLe2048,
            4_096,
            8_192,
        ),
        (
            [2_049, 2_081, 3_142, 4_096].as_slice(),
            GiantQueryBudgetTier::Long2049To4096,
            512,
            1_024,
        ),
        (
            [4_097, 8_192, 16_384].as_slice(),
            GiantQueryBudgetTier::UltraLongGt4096,
            256,
            512,
        ),
    ] {
        for &len in lens {
            let tier = GiantQueryBudgetTier::from_query_len(len);
            assert_eq!(tier, exp_tier);
            assert_eq!(tier.pass1_cap(HomologSearchPassMode::SinglePassFast), 256);
            assert_eq!(
                tier.pass1_cap(HomologSearchPassMode::TwoPassAdaptive),
                p1_two
            );
            assert_eq!(
                tier.pass2_sparse_cap(HomologSearchPassMode::TwoPassAdaptive),
                p2_two
            );
        }
    }

    let std_pol = AuditPass2FlankPolicy::from_query_len(2_048);
    assert!(!std_pol.requires_significant_pass1_hit() && std_pol.max_secondary_flanks() == 3);
    assert_eq!(
        std_pol.effective_segment_pass_mode(2_500, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::TwoPassAdaptive
    );

    let giant_pol = AuditPass2FlankPolicy::from_query_len(3_142);
    assert!(giant_pol.requires_significant_pass1_hit() && giant_pol.max_secondary_flanks() == 2);
    assert_eq!(
        giant_pol.effective_segment_pass_mode(300, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::TwoPassAdaptive
    );
    assert_eq!(
        giant_pol.effective_segment_pass_mode(2_500, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::SinglePassFast
    );

    let ultra_pol = AuditPass2FlankPolicy::from_query_len(16_384);
    assert!(ultra_pol.requires_significant_pass1_hit() && ultra_pol.max_secondary_flanks() == 1);

    let mk_s = |bit_score: f32, e_value: f64| TransitiveClusterHit {
        bit_score,
        e_value,
        ..default_transitive_hit(0, 100)
    };
    assert!(!has_significant_pass1_hit(&[]));
    for (bs, ev) in [
        (29.9, 1e-6),
        (45.0, 2e-3),
        (f32::NAN, 1e-9),
        (80.0, f64::INFINITY),
    ] {
        assert!(!has_significant_pass1_hit(&[mk_s(bs, ev)]));
    }
    assert!(has_significant_pass1_hit(&[mk_s(30.0, 1e-3)]));
}

#[test]
fn giant_3144aa_homolog_and_uncovered_16384aa_and_chimera_recall_end_to_end() {
    let htt_3144 = deterministic_protein_seq(3_144, 0x1122_3344_5566_7788);
    let dom_a_2100 = deterministic_protein_seq(2_100, 0xCAFE_BABE_1234_5678);
    let dom_b_240 = deterministic_protein_seq(240, 0xDEAD_BEEF_9988_7766);
    let mut sto = String::new();
    for (idx, (acc, seq)) in [
        ("P42858_SYNTH", &htt_3144),
        ("GIANT_DOM_A", &dom_a_2100),
        ("CARGO_DOM_B", &dom_b_240),
    ]
    .into_iter()
    .enumerate()
    {
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID FAM_{idx}\n#=GF AC PF99{idx:03}.1\n{acc} {seq}\n//"
        );
    }
    let h = open_sto_vault(&sto);

    let htt_mut = mutate_ascii(
        &htt_3144,
        &[(
            500,
            if htt_3144.as_bytes()[500] == b'A' {
                b'G'
            } else {
                b'A'
            },
        )],
    );
    let htt_fa = format!(">HTT_MUT\n{htt_mut}\n");
    let htt_rep = h
        .service
        .audit_construct(&ConstructAuditQuery::new(&htt_fa).with_vault_name("test"))
        .expect("htt");
    assert_eq!(
        (
            htt_rep.chains.len(),
            htt_rep.chains[0].matched_accession.as_deref()
        ),
        (1, Some("P42858_SYNTH"))
    );

    let rnd_fa = format!(
        ">RND_2081\n{}\n",
        deterministic_protein_seq(2_081, 0x9E37_79B9_7F4A_7C15)
    );
    let rnd_rep = h
        .service
        .audit_construct(&ConstructAuditQuery::new(&rnd_fa).with_vault_name("test"))
        .expect("rnd");
    assert!(rnd_rep.chains[0].matched_accession.is_none());

    let syn_fa = format!(
        ">SYN_16384\n{}\n",
        deterministic_protein_seq(16_384, 0x517C_C1B7_2722_0A95)
    );
    let syn_rep = h
        .service
        .audit_construct(&ConstructAuditQuery::new(&syn_fa).with_vault_name("test"))
        .expect("syn");
    assert!(syn_rep.chains[0].seq_len == 16_384 && syn_rep.chains[0].matched_accession.is_none());

    let chim_res = parse_res(&format!("{dom_a_2100}GGGGSGGGGSGGGGSGGGGS{dom_b_240}"));
    let (hits, _, _) = AuditSvc(&h.service).search_single_audit_chain_clusters(
        &chim_res,
        false,
        None,
        None,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert!(
        hits.iter()
            .any(|x| x.cluster_id == ClusterId::new(1).expect("c1"))
    );
    assert!(
        hits.iter()
            .any(|x| x.cluster_id == ClusterId::new(2).expect("c2"))
    );
}

// --- Wave 4C: Cargo Normalization, Unified Template Catalog & Low-Complexity Guard ---

const FUSION_TRAP_CTAIL_71: &str =
    "MRTVKLDQPHWFYCASMNPQWERTYASDFGHKLMNLKHGFDSAYTREWQPGHIKLMNPQRSTVWYACDEFG";
const SRC_LIKE_120: &str = concat!(
    "MGSSKSKPKDPSQRRRSLEPPDSTHHGGFPASQTPNKTAAPDTHRTPSRSFGTVATEPKLFGGFNTSDTVTSPQRAGPLA",
    "GGVTTFVALYDYESRTETDLSFKKGERLQIVNNTEGDW"
);
const FAB_H_115: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
    "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTL"
);
const FAB_L_110: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQP",
    "EDFATYYCQQHYTTPPTFGQGTKVEIKRTV"
);
const UNRELATED_FAM_A_90: &str = concat!(
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "MVLSPADKTNVKAA"
);
const UNRELATED_FAM_B_90: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRL"
);
const UNRELATED_FAM_C_90: &str = concat!(
    "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLD",
    "NLKGTFATLS"
);

fn exp_p3d(acc: &str, sec: &str, seq: &str, res_a: f32, dy: f32) -> P3dChainInput {
    let mut sp = TestP3dChainSpec::new(acc, seq)
        .secondary(sec)
        .resolution(res_a)
        .quality(20);
    if dy.abs() > f32::EPSILON {
        let atoms = shift_atoms(
            &synthesize_compact_globular_backbone(&parse_res(seq)),
            [0.0, dy, 0.0],
        );
        sp = sp.geometry(TestBackboneGeometry::CustomAtoms(atoms));
    }
    sp.build()
}

fn run_core_audit_with_hits(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    per_chain_hits: &ChainStructuralHitCsr,
) -> ConstructAuditReportDto {
    let parsed = parse_audit_chains_tolerant(fasta);
    let q = ConstructAuditQuery::new(fasta);
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(PreparedChainState::from_raw_full)
        .collect();
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters_prepared(&prepared, ClusterPin::None, None, q.pass_mode, None)
        .expect("search");
    crate::AuditSvc(svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            precomputed_partitions: None,
            input_issues: &[],
            batch_findings: &[],
            dna_translations: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            pass1_reuse_provenance: &search.pass1_reuse_provenance,
            primary_bundles: &[],
            per_chain_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            avoid_enzymes: &[],
            cluster_pin: ClusterPin::None,
            explicit_pin_mismatch: None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
            invalid_entry_indices: &[],
        })
        .expect("core report")
}

fn build_gfp_six_variant_vault(his6_tev: &str, cterm_tev: &str) -> TestVaultHandle {
    let gfp_fusion_trap = format!(
        "MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}{}",
        &FUSION_TRAP_CTAIL_71[..70]
    );
    let syua_prot: Vec<usize> = (SYUA_HUMAN_WT.len() - 4..SYUA_HUMAN_WT.len()).collect();
    let sto = format!(
        "{}{}{}",
        make_deep_cluster_sto("GFP_WT", "P42212", CANONICAL_EGFP, &[64, 65, 66]),
        make_deep_cluster_sto("GFP_FUSION_TRAP", "TRAP_GFP", &gfp_fusion_trap, &[]),
        make_deep_cluster_sto("SYUA_FAM", "SYUA_HUMAN", SYUA_HUMAN_WT, &syua_prot),
    );
    open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            exp_p3d("8SMU_D", "P42212", CANONICAL_EGFP, 1.4, 0.0),
            TestP3dChainSpec::new("4GF6_B", his6_tev)
                .secondary("4GF6_B")
                .resolution(1.2)
                .quality(20)
                .cofactors(
                    vec![CofactorCode::from_ascii_const(b"CA")],
                    vec![40, 41, 42, 43],
                )
                .build(),
            exp_p3d("2HFC_A", "2HFC_A", cterm_tev, 1.2, 0.0),
        ],
    )
}

#[test]
fn wave4c_req1_gfp_six_variant_cargo_invariance_and_native_epea() {
    let his6_tev = format!("MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}");
    let his6_3c = format!("MGSSHHHHHHSSGLEVLFQGP{CANONICAL_EGFP}");
    let his6_sumo = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}{CANONICAL_EGFP}");
    let cterm_tev = format!("{CANONICAL_EGFP}ENLYFQGHHHHHH");
    let gfp_epea = format!("{CANONICAL_EGFP}EPEA");
    let h = build_gfp_six_variant_vault(&his6_tev, &cterm_tev);

    let mut base_cid = None;
    for (name, seq) in [
        ("WT_GFP", CANONICAL_EGFP.to_owned()),
        ("His6_TEV_GFP", his6_tev),
        ("His6_3C_GFP", his6_3c),
        ("His6_SUMO_GFP", his6_sumo),
        ("GFP_Cterm_TEV_His6", cterm_tev),
        ("GFP_EPEA", gfp_epea),
    ] {
        let rep = audit_fasta(&h.service, &format!(">{name}\n{seq}"));
        let ch = &rep.chains[0];
        if let Some(exp) = base_cid {
            assert_eq!(ch.cluster_id, Some(exp), "{name}");
        } else {
            assert!(ch.cluster_id.is_some());
            base_cid = ch.cluster_id;
        }
        assert_eq!(
            ch.surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some("8SMU_D"),
            "{name}"
        );
        assert!(
            ch.cofactors.is_empty() && rep.cofactors.is_empty(),
            "{name}"
        );
        if name == "GFP_EPEA" {
            assert!(
                ch.cp()
                    .detected_tags
                    .iter()
                    .any(|t| t.display_string().contains("C-tag"))
            );
        }
    }
    for (name, seq) in [
        ("SYUA_WT", SYUA_HUMAN_WT.to_owned()),
        ("SYUA_A53T", mutate_ascii(SYUA_HUMAN_WT, &[(52, b'T')])),
    ] {
        let rep = audit_fasta(&h.service, &format!(">{name}\n{seq}"));
        assert!(
            !rep.chains[0]
                .cp()
                .detected_tags
                .iter()
                .any(|t| t.display_string().contains("C-tag")),
            "{name}"
        );
    }
}

#[test]
fn wave4c_req1_mixed_tag_and_sp_permutation_invariance() {
    // Mixed tag+SP permutation invariance
    let sp_wt = format!("MYRMQLLSCIALSLALVTNS{CANONICAL_EGFP}");
    let sp_tag = format!("MGSSHHHHHHSSGENLYFQG{sp_wt}");
    let h_sp = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("SP_CARGO", "SP_WT", &sp_wt, &[]),
        vec![exp_p3d("7SP1_A", "SP_WT", CANONICAL_EGFP, 1.6, 0.0)],
    );
    let rep_ab = audit_with_intent(
        &h_sp.service,
        &format!(">WT_SP\n{sp_wt}\n>TAG_SP\n{sp_tag}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    let rep_ba = audit_with_intent(
        &h_sp.service,
        &format!(">TAG_SP\n{sp_tag}\n>WT_SP\n{sp_wt}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    for r in [&rep_ab, &rep_ba] {
        assert_eq!(
            r.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some("7SP1_A")
        );
        assert_eq!(
            r.chains[1]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some("7SP1_A")
        );
    }
    assert!(rep_ab.all_diagnostics().iter().any(
        |d| d.chain_id == Some(2) && d.code == AuditIssueCode::MisorderedTagBeforeSignalPeptide
    ));
    assert!(rep_ba.all_diagnostics().iter().any(
        |d| d.chain_id == Some(1) && d.code == AuditIssueCode::MisorderedTagBeforeSignalPeptide
    ));
}

#[test]
fn wave4c_req1_cold_modal_batch_parent_anchoring() {
    let gfp_trap = format!(
        "MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}{}",
        &FUSION_TRAP_CTAIL_71[..70]
    );
    let sto_cold = format!(
        "{}{}",
        make_deep_cluster_sto("GFP_WT", "P42212", CANONICAL_EGFP, &[63, 64, 65, 66]),
        make_deep_cluster_sto("GFP_FUSION_TRAP", "TRAP_GFP", &gfp_trap, &[])
    );
    let h_cold = open_sto_vault(&sto_cold);
    assert_eq!(CANONICAL_EGFP.as_bytes()[66], b'Y');
    let gfp_y67a = mutate_ascii(CANONICAL_EGFP, &[(66, b'A')]);
    let gfp_l65s66 = mutate_ascii(CANONICAL_EGFP, &[(64, b'L'), (65, b'S')]);
    let batch_seqs = vec![
        format!("His6_TEV_WT:MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}"),
        format!("His6_TEV_Y67A:MGSSHHHHHHSSGENLYFQG{gfp_y67a}"),
        format!("His6_TEV_L65_S66:MGSSHHHHHHSSGENLYFQG{gfp_l65s66}"),
    ];
    let mut cold_q = ConstructAuditQuery::new("");
    cold_q.batch_construct_seqs = Some(&batch_seqs);
    let cold_rep = h_cold.service.audit_construct(&cold_q).expect("cold");
    assert_eq!(
        cold_rep.chains[0].matched_accession.as_deref(),
        Some("P42212")
    );
    let lb = cold_rep.batch_leaderboard.as_ref().expect("lb");
    let wt_row = lb
        .iter()
        .find(|e| e.construct_label == "His6_TEV_WT")
        .expect("wt");
    let y_row = lb
        .iter()
        .find(|e| e.construct_label == "His6_TEV_Y67A")
        .expect("y67a");
    assert_eq!(
        (
            cold_rep
                .batch_leaderboard_meta
                .as_ref()
                .map(|m| m.ranking_mode),
            wt_row.top_defect.as_deref()
        ),
        (Some(BatchRankingMode::ParentAnchored), Some("WT"))
    );
    assert!(
        y_row
            .top_defect
            .as_deref()
            .unwrap_or("")
            .starts_with("Y87A (")
    );
}

#[test]
fn wave4c_req1_batch_overhang_del_ins_and_piecewise_insertion() {
    // Overhang + DEL/INS + piecewise p>0 insertion
    let gfp_y67a = mutate_ascii(CANONICAL_EGFP, &[(66, b'A')]);
    let long_cent = format!("{CANONICAL_EGFP}{FUSION_TRAP_CTAIL_71}");
    let h_over = open_sto_vault(&make_deep_cluster_sto(
        "GFP_LONG_CENTROID",
        "LONG_GFP",
        &long_cent,
        &[66, 100, 101, 102],
    ));
    let gfp_del3 = format!("{}{}", &CANONICAL_EGFP[..100], &CANONICAL_EGFP[103..]);
    let gfp_ins2 = format!("{}GG{}", &CANONICAL_EGFP[..100], &CANONICAL_EGFP[100..]);
    let over_batch = vec![
        format!("WT:MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}"),
        format!("Y67A:MGSSHHHHHHSSGENLYFQG{gfp_y67a}"),
        format!("DEL3:MGSSHHHHHHSSGENLYFQG{gfp_del3}"),
        format!("INS2:MGSSHHHHHHSSGENLYFQG{gfp_ins2}"),
    ];
    let parent_fasta = format!(">Parent\nMGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}");
    let mut over_q = ConstructAuditQuery::new(&parent_fasta);
    over_q.batch_construct_seqs = Some(&over_batch);
    let over_lb = h_over
        .service
        .audit_construct(&over_q)
        .expect("over")
        .batch_leaderboard
        .expect("lb");
    let def = |lbl: &str| {
        over_lb
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
            .top_defect
            .as_deref()
            .unwrap_or("")
    };
    assert_eq!(def("WT"), "WT");
    assert!(
        def("Y67A").starts_with("Y87A (")
            && def("DEL3").starts_with("DEL ")
            && def("INS2").starts_with("INS ")
    );

    let gfp_ins4 = format!("{}GGGG{}", &CANONICAL_EGFP[..100], &CANONICAL_EGFP[100..]);
    let ins_batch = vec![
        format!("ParentIns2:{gfp_ins2}"),
        format!("CandIns4:{gfp_ins4}"),
    ];
    let ins_fa = format!(">ParentIns2\n{gfp_ins2}");
    let mut ins_q = ConstructAuditQuery::new(&ins_fa);
    ins_q.batch_construct_seqs = Some(&ins_batch);
    let ins_lb = h_over
        .service
        .audit_construct(&ins_q)
        .expect("ins")
        .batch_leaderboard
        .expect("lb");
    assert_eq!(
        ins_lb
            .iter()
            .find(|e| e.construct_label == "ParentIns2")
            .expect("p")
            .top_defect
            .as_deref(),
        Some("WT")
    );
    assert!(
        ins_lb
            .iter()
            .find(|e| e.construct_label == "CandIns4")
            .expect("c")
            .top_defect
            .as_deref()
            .unwrap_or("")
            .contains("+2 (-2.00)")
    );
}

#[test]
fn wave4c_req1_heterogeneous_batch_family_warning_thresholds() {
    // Heterogeneous batch warning threshold (3/4, 1/4 protein, 1/4 DNA warn; 0-outlier clean)
    let h_het = open_sto_vault(&make_deep_cluster_sto(
        "GFP_WT",
        "P42212",
        CANONICAL_EGFP,
        &[],
    ));
    let (v1, v2) = (
        mutate_ascii(CANONICAL_EGFP, &[(10, b'A')]),
        mutate_ascii(CANONICAL_EGFP, &[(20, b'A')]),
    );
    let gfp_fasta = format!(">GFP\n{CANONICAL_EGFP}");
    let has_het_warn = |batch: &[String]| {
        let mut q = ConstructAuditQuery::new(&gfp_fasta);
        q.batch_construct_seqs = Some(batch);
        h_het
            .service
            .audit_construct(&q)
            .expect("het")
            .all_diagnostics()
            .iter()
            .any(|d| {
                d.code == AuditIssueCode::BatchHeterogeneousFamiliesWarn
                    && d.severity == ConstructDiagnosticSeverity::Warning
                    && d.chain_id.is_none()
            })
    };
    assert!(has_het_warn(&[
        format!("GFP:{CANONICAL_EGFP}"),
        format!("A:{UNRELATED_FAM_A_90}"),
        format!("B:{UNRELATED_FAM_B_90}"),
        format!("C:{UNRELATED_FAM_C_90}")
    ]));
    assert!(has_het_warn(&[
        format!("WT:{CANONICAL_EGFP}"),
        format!("V1:{v1}"),
        format!("V2:{v2}"),
        format!("OUT:{UNRELATED_FAM_A_90}")
    ]));
    assert!(has_het_warn(&[
        format!("WT:{CANONICAL_EGFP}"),
        format!("V1:{v1}"),
        format!("V2:{v2}"),
        "DNA:ATGCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG".to_owned()
    ]));
    assert!(!has_het_warn(&[
        format!("WT:{CANONICAL_EGFP}"),
        format!("V1:{v1}"),
        format!("V2:{v2}")
    ]));
}

#[test]
fn wave4c_req2_unified_template_catalog_monomer_and_partial_coverage() {
    // 1. Monomer: stale homolog 3VS2_A upgraded by catalog 100% 2SRC_A -> AlreadySolved + cov 100%
    let h_mono = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("SRC_FAM", "SRC_HUMAN", SRC_LIKE_120, &[]),
        vec![
            exp_p3d(
                "3VS2_A",
                "3VS2_A",
                &mutate_ascii(SRC_LIKE_120, &[(0, b'A'), (1, b'A'), (2, b'A')]),
                2.2,
                0.0,
            ),
            exp_p3d("2SRC_A", "SRC_HUMAN", SRC_LIKE_120, 1.5, 0.0),
        ],
    );
    let cid_3vs2 = h_mono
        .service
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("3VS2_A")
        .expect("3VS2")
        .get();
    let mut hits_m = ChainStructuralHitCsr::with_chain_capacity(1);
    hits_m.push_chain_hits(vec![mk_hit(cid_3vs2, "3VS2_A", 62, 90, 110, 0.80)]);
    let rep_m = run_core_audit_with_hits(
        &h_mono.service,
        &format!(">SRC_HUMAN\n{SRC_LIKE_120}\n"),
        &hits_m,
    );
    let surf_m = rep_m.chains[0].surface_audit.as_ref().expect("surf");
    assert_eq!(
        (
            surf_m.template_accession.as_deref(),
            surf_m.template_coverage_pct,
            rep_m.novelty_status
        ),
        (
            Some("2SRC_A"),
            Some(100),
            ConstructNoveltyStatus::AlreadySolved
        )
    );
    assert_eq!(
        rep_m
            .shared_pdb_assemblies
            .first()
            .map(|a| a.pdb_id.as_str()),
        Some("2SRC")
    );

    // 2. Partial-coverage template (~56% aligned) reports template_coverage_pct in 54..=58
    let part_tpl = &CANONICAL_EGFP[..134];
    let part_seq = format!("{part_tpl}{FUSION_TRAP_CTAIL_71}QWRTYIPASDFGHKLCVBNMQWERTYIPASDFGH");
    assert_eq!(part_seq.len(), 239);
    let h_part = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("CPGFP_FAM", "CPGFP_1", part_tpl, &[]),
        vec![exp_p3d("4CPG_A", "CPGFP_1", part_tpl, 1.7, 0.0)],
    );
    let cov = audit_fasta(&h_part.service, &format!(">cpGFP_partial\n{part_seq}")).chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_coverage_pct)
        .expect("cov");
    assert!((54..=58).contains(&cov), "got {cov}");
}

#[test]
fn wave4c_req2_unified_template_catalog_multimer_permutation_invariance() {
    // Multimer 1N8Z permutation invariance ([H, L] and [L, H])
    let sto_fab = format!(
        "{}{}",
        make_deep_cluster_sto("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        make_deep_cluster_sto("FAB_L_FAM", "FAB_L", FAB_L_110, &[])
    );
    let h_fab = open_sto_p3d_vault_unwarmed(
        &sto_fab,
        vec![
            exp_p3d(
                "5A16_H",
                "5A16_H",
                &mutate_ascii(FAB_H_115, &[(0, b'A'), (1, b'A'), (2, b'A')]),
                2.4,
                0.0,
            ),
            exp_p3d(
                "5A16_L",
                "5A16_L",
                &mutate_ascii(FAB_L_110, &[(0, b'A'), (1, b'A'), (2, b'A')]),
                2.4,
                5.5,
            ),
            exp_p3d("1N8Z_B", "FAB_H", FAB_H_115, 1.8, 0.0),
            exp_p3d("1N8Z_A", "FAB_L", FAB_L_110, 1.8, 5.0),
        ],
    );
    let p3d_f = h_fab.service.structure_vault().expect("p3d");
    let (cid_h, cid_l) = (
        p3d_f
            .resolve_primary_chain_id_for_selector("5A16_H")
            .expect("H")
            .get(),
        p3d_f
            .resolve_primary_chain_id_for_selector("5A16_L")
            .expect("L")
            .get(),
    );
    for (fasta, h0, h1) in [
        (
            format!(">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n"),
            mk_hit(cid_h, "5A16_H", 57, 92, 108, 0.82),
            mk_hit(cid_l, "5A16_L", 64, 92, 104, 0.84),
        ),
        (
            format!(">FAB_L\n{FAB_L_110}\n>FAB_H\n{FAB_H_115}\n"),
            mk_hit(cid_l, "5A16_L", 64, 92, 104, 0.84),
            mk_hit(cid_h, "5A16_H", 57, 92, 108, 0.82),
        ),
    ] {
        let mut stale = ChainStructuralHitCsr::with_chain_capacity(2);
        stale.push_chain_hits(vec![h0]);
        stale.push_chain_hits(vec![h1]);
        let rep = run_core_audit_with_hits(&h_fab.service, &fasta, &stale);
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        let top = rep.shared_pdb_assemblies.first().expect("1N8Z");
        assert_eq!(
            (top.pdb_id.as_str(), top.subunit_mappings.len()),
            ("1N8Z", 2)
        );
    }
}

#[test]
fn wave4c_req3_shannon_entropy_and_poly_ala_cryo_em_guard() {
    let poly_a = parse_res(&"A".repeat(200));
    assert!(
        (shannon_sequence_entropy_bits(&poly_a) - 0.0).abs() < 1e-12
            && is_low_complexity_sequence(&poly_a)
    );
    let a90 = parse_res(&format!("{}{}", "A".repeat(90), "G".repeat(10)));
    assert!(shannon_sequence_entropy_bits(&a90) < 0.5 && is_low_complexity_sequence(&a90));
    let a88 = parse_res(&format!("{}{}", "A".repeat(88), "G".repeat(12)));
    assert!(shannon_sequence_entropy_bits(&a88) > 0.5 && !is_low_complexity_sequence(&a88));
    let ag = parse_res(&"AG".repeat(50));
    assert!(
        (shannon_sequence_entropy_bits(&ag) - 1.0).abs() < 1e-9 && !is_low_complexity_sequence(&ag)
    );
    let p04002 = parse_res(P04002_ANTIFREEZE);
    assert!(shannon_sequence_entropy_bits(&p04002) > 2.0 && !is_low_complexity_sequence(&p04002));

    let a200 = "A".repeat(200);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID PolyAlaFam\n7AM2_UA {a200}\n//\n# STOCKHOLM 1.0\n#=GF ID Antifreeze\nP04002 {P04002_ANTIFREEZE}\n//\n"
    );
    let (_, mut poly_ala) = build_wave6_p3d_vault_chain("7AM2_UA", &a200, 1..=200, (0, 200));
    (
        poly_ala.bound_cofactors,
        poly_ala.cofactor_contact_positions,
    ) = (
        vec![CofactorCode::from_ascii_const(b"MG")],
        (20..30).collect(),
    );
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            poly_ala,
            exp_p3d("1WFA_A", "P04002", P04002_ANTIFREEZE, 1.5, 0.0),
            exp_p3d(
                "9OK1_A",
                "9OK1_A",
                &format!("{}{}", &SRC_LIKE_120[..80], "X".repeat(20)),
                2.0,
                0.0,
            ),
        ],
    );
    let p3d = h.service.structure_vault().expect("p3d");
    assert!(is_unmodeled_or_low_complexity_p3d_chain_packed(
        p3d,
        p3d.resolve_primary_chain_id_for_selector("7AM2_UA")
            .expect("7AM2")
    ));
    assert!(!is_unmodeled_or_low_complexity_p3d_chain_packed(
        p3d,
        p3d.resolve_primary_chain_id_for_selector("1WFA_A")
            .expect("1WFA")
    ));
    assert!(!is_unmodeled_or_low_complexity_p3d_chain_packed(
        p3d,
        p3d.resolve_primary_chain_id_for_selector("9OK1_A")
            .expect("9OK1")
    ));

    let rep_a = audit_fasta(&h.service, &format!(">poly_ala_200\n{a200}"));
    assert!(
        rep_a.chains[0].surface_audit.is_none()
            && rep_a.novelty_status == ConstructNoveltyStatus::NovelMonomer
            && rep_a.shared_pdb_assemblies.is_empty()
            && rep_a.cofactors.is_empty()
    );
    assert_no_code_str(&rep_a.all_diagnostics(), "PDB_ALREADY_SOLVED", "a200");
    assert_no_code_str(&rep_a.all_diagnostics(), "TERMINAL_BOUNDARY_CAP", "a200");

    let rep_afp = audit_fasta(&h.service, &format!(">P04002\n{P04002_ANTIFREEZE}"));
    assert_eq!(
        (
            rep_afp.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            rep_afp.novelty_status
        ),
        (Some("1WFA_A"), ConstructNoveltyStatus::AlreadySolved)
    );
}

fn src_paralog_75() -> String {
    let mut b = SRC_LIKE_120.as_bytes().to_vec();
    for (idx, slot) in b.iter_mut().enumerate() {
        if idx % 4 == 0 {
            *slot = if *slot == b'L' { b'V' } else { b'L' };
        }
    }
    String::from_utf8(b).expect("ascii")
}

fn afdb_src_chain() -> P3dChainInput {
    TestP3dChainSpec::new("AF-P12931-F1", SRC_LIKE_120)
        .secondary("SRC_HUMAN")
        .source(StructureSource::AfdbSwissProt)
        .no_resolution()
        .quality(95)
        .build()
}

fn resolve_catalog_primary_accs(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    cid_1aaa: u32,
) -> Vec<Option<String>> {
    let parsed = parse_audit_chains_tolerant(fasta);
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(PreparedChainState::from_raw_full)
        .collect();
    let cargo_chains: Vec<_> = prepared.iter().map(|p| p.cargo_chain().clone()).collect();
    let cargo_partition =
        crate::sibling_assembly::SequenceEquivalencePartition::from_parsed_chains(&cargo_chains);
    let q = ConstructAuditQuery::new(fasta);
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters_prepared(&prepared, ClusterPin::None, None, q.pass_mode, None)
        .expect("search");
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(cargo_chains.len());
    for _ in 0..cargo_chains.len() {
        hits.push_chain_hits(vec![mk_hit(cid_1aaa, "1AAA_A", 99, 100, 120, 0.98)]);
    }
    crate::AuditSvc(svc)
        .resolve_chain_template_catalog(&crate::chain_eval::frames::TemplateCatalogBuildInput {
            prepared: &prepared,
            cargo_chains: &cargo_chains,
            cargo_partition: &cargo_partition,
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            per_chain_hits: &hits,
            cluster_pin: ClusterPin::None,
        })
        .entries
        .iter()
        .map(|e| {
            e.as_ref()
                .and_then(|x| x.dual_track.primary_3d.as_deref())
                .and_then(|p| p.resolved_3d.primary_accession.clone())
        })
        .collect()
}

#[test]
fn wave4c_r1_cross_header_catalog_reuse_and_mixed_cryoem_stem_filtering() {
    let q_seq = mutate_ascii(SRC_LIKE_120, &[(10, b'W'), (20, b'W')]);
    let tpl_a = mutate_ascii(SRC_LIKE_120, &[(10, b'W')]);
    let h = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("SRC_CHDR", "SRC_CHDR", SRC_LIKE_120, &[]),
        vec![
            exp_p3d("1AAA_A", "SRC_CHDR", &tpl_a, 2.2, 0.0),
            exp_p3d("2BBB_A", "P99999", &tpl_a, 1.4, 0.0),
        ],
    );
    let cid = h
        .service
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("1AAA_A")
        .expect("1AAA")
        .get();
    assert_eq!(
        resolve_catalog_primary_accs(&h.service, &format!(">P99999\n{q_seq}\n"), cid),
        vec![Some("2BBB_A".to_owned())]
    );
    assert_eq!(
        resolve_catalog_primary_accs(
            &h.service,
            &format!(">CustomQuery\n{q_seq}\n>P99999\n{q_seq}\n"),
            cid
        ),
        vec![Some("1AAA_A".to_owned()), Some("1AAA_A".to_owned())],
    );

    // Mixed cryo-EM stem filters 200-aa poly-Ala sibling 7AM2_UA while preserving 7AM2_A + 7AM2_B
    let sto_fab = format!(
        "{}{}",
        make_deep_cluster_sto("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        make_deep_cluster_sto("FAB_L_FAM", "FAB_L", FAB_L_110, &[])
    );
    let a200 = "A".repeat(200);
    let h_mix = open_sto_p3d_vault_unwarmed(
        &sto_fab,
        vec![
            exp_p3d("7AM2_A", "FAB_H", FAB_H_115, 2.0, 0.0),
            exp_p3d("7AM2_B", "FAB_L", FAB_L_110, 2.0, 5.0),
            build_wave6_p3d_vault_chain("7AM2_UA", &a200, 1..=200, (0, 200)).1,
        ],
    );
    let rep = audit_fasta(
        &h_mix.service,
        &format!(">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n"),
    );
    let top = rep.shared_pdb_assemblies.first().expect("7AM2");
    assert_eq!(
        (
            rep.novelty_status,
            top.pdb_id.as_str(),
            top.subunit_mappings.len()
        ),
        (ConstructNoveltyStatus::AlreadySolved, "7AM2", 2)
    );
    assert!(
        top.subunit_mappings
            .iter()
            .all(|m| m.template_accession != "7AM2_UA")
    );
}

#[test]
fn wave4c_r1_heteromer_monomer_hits_and_afdb_primary_promote_catalog_pdb() {
    let sto_fab = format!(
        "{}{}",
        make_deep_cluster_sto("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        make_deep_cluster_sto("FAB_L_FAM", "FAB_L", FAB_L_110, &[])
    );
    let h_het = open_sto_p3d_vault_unwarmed(
        &sto_fab,
        vec![
            exp_p3d("1MON_A", "1MON_A", FAB_H_115, 1.2, 0.0),
            exp_p3d("2MON_A", "2MON_A", FAB_L_110, 1.2, 0.0),
            exp_p3d("1N8Z_B", "FAB_H", FAB_H_115, 1.8, 0.0),
            exp_p3d("1N8Z_A", "FAB_L", FAB_L_110, 1.8, 5.0),
        ],
    );
    let p3d_h = h_het.service.structure_vault().expect("p3d");
    let mut mono_hits = ChainStructuralHitCsr::with_chain_capacity(2);
    mono_hits.push_chain_hits(vec![mk_hit(
        p3d_h
            .resolve_primary_chain_id_for_selector("1MON_A")
            .expect("1MON")
            .get(),
        "1MON_A",
        100,
        100,
        115,
        0.99,
    )]);
    mono_hits.push_chain_hits(vec![mk_hit(
        p3d_h
            .resolve_primary_chain_id_for_selector("2MON_A")
            .expect("2MON")
            .get(),
        "2MON_A",
        100,
        100,
        110,
        0.99,
    )]);
    let rep_h = run_core_audit_with_hits(
        &h_het.service,
        &format!(">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n"),
        &mono_hits,
    );
    let top_h = rep_h.shared_pdb_assemblies.first().expect("1N8Z");
    assert_eq!(
        (
            rep_h.novelty_status,
            top_h.pdb_id.as_str(),
            top_h.subunit_mappings.len()
        ),
        (ConstructNoveltyStatus::AlreadySolved, "1N8Z", 2)
    );

    // AFDB primary monomer with stale homolog hit still promotes catalog 2SRC
    let h_af = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("SRC_AFDB", "SRC_HUMAN", SRC_LIKE_120, &[]),
        vec![
            afdb_src_chain(),
            exp_p3d(
                "3VS2_A",
                "3VS2_A",
                &mutate_ascii(SRC_LIKE_120, &[(0, b'A'), (1, b'A'), (2, b'A')]),
                2.2,
                0.0,
            ),
            exp_p3d("2SRC_A", "SRC_HUMAN", SRC_LIKE_120, 1.5, 0.0),
        ],
    );
    let cid_3vs2 = h_af
        .service
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("3VS2_A")
        .expect("3VS2")
        .get();
    let mut stale = ChainStructuralHitCsr::with_chain_capacity(1);
    stale.push_chain_hits(vec![mk_hit(cid_3vs2, "3VS2_A", 62, 90, 110, 0.80)]);
    let rep_af = run_core_audit_with_hits(
        &h_af.service,
        &format!(">AF-P12931-F1\n{SRC_LIKE_120}\n"),
        &stale,
    );
    assert_eq!(
        rep_af.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("AF-P12931-F1")
    );
    assert_eq!(
        (
            rep_af.novelty_status,
            rep_af
                .shared_pdb_assemblies
                .first()
                .map(|a| a.pdb_id.as_str())
        ),
        (ConstructNoveltyStatus::AlreadySolved, Some("2SRC"))
    );
}

#[test]
fn wave4c_r2_homodimer_and_close_paralog_monomer_hit_still_discover_dimers() {
    let paralog_75 = src_paralog_75();
    let sto = format!(
        "{}{}",
        make_deep_cluster_sto("SRC_WT", "SRC_WT", SRC_LIKE_120, &[]),
        make_deep_cluster_sto("SRC_PAR", "SRC_PAR", &paralog_75, &[])
    );
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            exp_p3d("1MON_A", "1MON_A", SRC_LIKE_120, 1.2, 0.0),
            exp_p3d("2DIM_A", "SRC_WT", SRC_LIKE_120, 1.6, 0.0),
            exp_p3d("2DIM_B", "SRC_WT", SRC_LIKE_120, 1.6, 5.0),
            exp_p3d("3HET_A", "SRC_WT", SRC_LIKE_120, 1.6, 0.0),
            exp_p3d("3HET_B", "SRC_PAR", &paralog_75, 1.6, 5.0),
        ],
    );
    let cid_1mon = h
        .service
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("1MON_A")
        .expect("1MON")
        .get();
    for (case, fasta, pid2, exp_pdb) in [
        (
            "homodimer",
            format!(">WT_1\n{SRC_LIKE_120}\n>WT_2\n{SRC_LIKE_120}\n"),
            100u8,
            "2DIM",
        ),
        (
            "paralog_heterodimer",
            format!(">WT\n{SRC_LIKE_120}\n>PAR\n{paralog_75}\n"),
            96u8,
            "3HET",
        ),
    ] {
        let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
        hits.push_chain_hits(vec![mk_hit(cid_1mon, "1MON_A", 100, 100, 118, 0.99)]);
        hits.push_chain_hits(vec![mk_hit(cid_1mon, "1MON_A", pid2, 100, 118, 0.99)]);
        let rep = run_core_audit_with_hits(&h.service, &fasta, &hits);
        let top = rep.shared_pdb_assemblies.first().expect(case);
        assert_eq!(
            (
                rep.novelty_status,
                top.pdb_id.as_str(),
                top.subunit_mappings.len()
            ),
            (ConstructNoveltyStatus::AlreadySolved, exp_pdb, 2),
            "{case}"
        );
    }
}

#[test]
fn wave4c_r3_monomer_afdb_and_unmodeled_cryoem_hits_never_short_circuit_clean_catalog_pdb() {
    let x_tail = "X".repeat(40);
    let h_mono = open_sto_p3d_vault_unwarmed(
        &make_deep_cluster_sto("SRC_AFDB", "SRC_HUMAN", SRC_LIKE_120, &[]),
        vec![
            afdb_src_chain(),
            exp_p3d(
                "9BAD_A",
                "9BAD_A",
                &format!("{SRC_LIKE_120}{x_tail}"),
                3.6,
                0.0,
            ),
            exp_p3d("2SRC_A", "SRC_HUMAN", SRC_LIKE_120, 1.5, 0.0),
        ],
    );
    let p3d_m = h_mono.service.structure_vault().expect("p3d");
    let cid_af = p3d_m
        .resolve_primary_chain_id_for_selector("AF-P12931-F1")
        .expect("AF")
        .get();
    let cid_bad = p3d_m
        .resolve_primary_chain_id_for_selector("9BAD_A")
        .expect("9BAD")
        .get();
    let fasta_m = format!(">AF-P12931-F1\n{SRC_LIKE_120}\n");
    for (case, hits) in [
        (
            "afdb_only",
            vec![mk_hit(cid_af, "AF-P12931-F1", 100, 100, 120, 0.99)],
        ),
        (
            "unmodeled_x_only",
            vec![mk_hit(cid_bad, "9BAD_A", 100, 100, 120, 0.99)],
        ),
        (
            "both",
            vec![
                mk_hit(cid_af, "AF-P12931-F1", 100, 100, 120, 0.99),
                mk_hit(cid_bad, "9BAD_A", 100, 100, 120, 0.99),
            ],
        ),
    ] {
        let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
        csr.push_chain_hits(hits);
        let rep = run_core_audit_with_hits(&h_mono.service, &fasta_m, &csr);
        assert_eq!(
            (
                rep.novelty_status,
                rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str())
            ),
            (ConstructNoveltyStatus::AlreadySolved, Some("2SRC")),
            "{case}"
        );
    }
}

#[test]
fn wave4c_r3_heterodimer_unmodeled_cryoem_hits_still_discover_clean_catalog_pdb() {
    // Heterodimer with >20% X cryo-EM hits still discovers clean 3HET
    let x_tail = "X".repeat(40);
    let paralog_75 = src_paralog_75();
    let sto_h = format!(
        "{}{}",
        make_deep_cluster_sto("SRC_WT", "SRC_WT", SRC_LIKE_120, &[]),
        make_deep_cluster_sto("SRC_PAR", "SRC_PAR", &paralog_75, &[])
    );
    let h_het = open_sto_p3d_vault_unwarmed(
        &sto_h,
        vec![
            exp_p3d(
                "9BAD_A",
                "9BAD_A",
                &format!("{SRC_LIKE_120}{x_tail}"),
                3.6,
                0.0,
            ),
            exp_p3d(
                "9BAD_B",
                "9BAD_B",
                &format!("{paralog_75}{x_tail}"),
                3.6,
                5.0,
            ),
            exp_p3d("3HET_A", "SRC_WT", SRC_LIKE_120, 1.6, 0.0),
            exp_p3d("3HET_B", "SRC_PAR", &paralog_75, 1.6, 5.0),
        ],
    );
    let p3d_h = h_het.service.structure_vault().expect("p3d");
    let mut bad_csr = ChainStructuralHitCsr::with_chain_capacity(2);
    bad_csr.push_chain_hits(vec![mk_hit(
        p3d_h
            .resolve_primary_chain_id_for_selector("9BAD_A")
            .expect("A")
            .get(),
        "9BAD_A",
        100,
        100,
        120,
        0.99,
    )]);
    bad_csr.push_chain_hits(vec![mk_hit(
        p3d_h
            .resolve_primary_chain_id_for_selector("9BAD_B")
            .expect("B")
            .get(),
        "9BAD_B",
        100,
        100,
        120,
        0.99,
    )]);
    let rep_h = run_core_audit_with_hits(
        &h_het.service,
        &format!(">WT\n{SRC_LIKE_120}\n>PAR\n{paralog_75}\n"),
        &bad_csr,
    );
    let top_h = rep_h.shared_pdb_assemblies.first().expect("3HET");
    assert_eq!(
        (
            rep_h.novelty_status,
            top_h.pdb_id.as_str(),
            top_h.subunit_mappings.len()
        ),
        (ConstructNoveltyStatus::AlreadySolved, "3HET", 2)
    );
}

#[test]
fn commit11_his_tev_and_sumo_tagged_wt_batch_zero_penalty_and_chains0_anchor() {
    let his_tev_gfp = format!("MGSSHHHHHHSSGENLYFQG{CANONICAL_EGFP}");
    let his_sumo_gfp = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}{CANONICAL_EGFP}");
    let gfp_y67a = mutate_ascii(CANONICAL_EGFP, &[(66, b'A')]);
    let h = open_sto_vault(&make_deep_cluster_sto(
        "GFP_TAGGED_CENT",
        "PDB_HIS_GFP",
        &his_tev_gfp,
        &[86],
    ));
    let batch = vec![
        format!("WT_GFP:{CANONICAL_EGFP}"),
        format!("Y67A:{gfp_y67a}"),
        format!("His6_TEV_GFP:{his_tev_gfp}"),
        format!("His6_SUMO_GFP:{his_sumo_gfp}"),
    ];
    for (mode, fasta) in [
        ("warm", format!(">WT_GFP\n{CANONICAL_EGFP}")),
        ("cold", String::new()),
    ] {
        let mut q = ConstructAuditQuery::new(&fasta);
        q.batch_construct_seqs = Some(&batch);
        let lb = h
            .service
            .audit_construct(&q)
            .expect(mode)
            .batch_leaderboard
            .expect("lb");
        for lbl in ["WT_GFP", "His6_TEV_GFP", "His6_SUMO_GFP"] {
            let row = lb.iter().find(|e| e.construct_label == lbl).expect(lbl);
            assert_eq!(row.mutated_sites, 0, "{mode} {lbl}");
            assert!(
                row.msa_delta_e.is_some_and(|v| v.abs() < 1e-4),
                "{mode} {lbl} dlo={:?}",
                row.msa_delta_e
            );
            if mode == "warm" {
                assert_eq!(row.top_defect.as_deref(), Some("WT"), "{lbl}");
            }
        }
    }

    // INV-BATCH-ANCHOR-2: cold batch preserves chains[0] on construct_seqs[0] when in modal cluster
    let h_cold = open_sto_vault(&make_deep_cluster_sto(
        "GFP_WT",
        "P42212",
        CANONICAL_EGFP,
        &[66],
    ));
    let user_mut = mutate_ascii(CANONICAL_EGFP, &[(10, b'A'), (11, b'A')]);
    let cold_batch = vec![
        format!(">user_parent_anchor\n{user_mut}"),
        format!(">closer_centroid_variant\n{CANONICAL_EGFP}"),
        format!(">his_tev_user_parent\nMGSSHHHHHHSSGENLYFQG{user_mut}"),
    ];
    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&cold_batch);
    assert_eq!(
        h_cold
            .service
            .audit_construct(&q_cold)
            .expect("cold")
            .chains[0]
            .header,
        "user_parent_anchor"
    );
}

#[test]
fn commit11_dms_cofactor_pocket_lock_propagates_across_bare_and_tagged_frames() {
    // 14/17 (~82%) His conservation: passes 3D holo pocket validation but below pure-MSA ultraconservation
    let wt_zn = mutate_ascii(CANONICAL_EGFP, &[(49, b'H'), (51, b'H'), (53, b'H')]);
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID ZN_ENZYME\nP00918 {wt_zn}\n");
    let alts = b"DEKRNQSTAVIL";
    for row in 1..=16usize {
        let mut s = wt_zn.as_bytes().to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if matches!(col, 49 | 51 | 53) {
                if row <= 3 {
                    *slot = b'Q';
                }
                continue;
            }
            if (col + row * 7) % 19 == 0 {
                let cand = alts[(col + row) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let _ = writeln!(
            sto,
            "ZN_HOM_{row:02} {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    sto.push_str("//\n");

    let holo_chain = TestP3dChainSpec::new("9ZNA_A", &wt_zn)
        .secondary("P00918")
        .resolution(1.5)
        .quality(20)
        .cofactors(
            vec![CofactorCode::from_ascii_const(b"ZN")],
            vec![49, 51, 53],
        )
        .build();
    let h_holo = open_sto_p3d_vault_unwarmed(&sto, vec![holo_chain]);
    let h_apo = open_sto_vault(&sto);

    let run_dms = |svc: &VaultService<LocalMmapStorage>, fasta: &str, pos: u16| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.dms_span = ConstructSpan1::from_raw_1based(pos, pos);
        svc.audit_construct(&q)
            .expect("dms")
            .dms_window
            .expect("dms_window")
    };

    let dms_apo = run_dms(&h_apo.service, &format!(">ZN_APO\n{wt_zn}"), 50);
    assert_eq!(dms_apo.locked_columns_count, 0);
    assert!(dms_apo.top_single_mutants.iter().all(|m| !m.ultraconserved));

    let dms_holo = run_dms(&h_holo.service, &format!(">ZN_HOLO\n{wt_zn}"), 50);
    assert_eq!(
        (
            dms_holo.window_cols,
            dms_holo.locked_columns_count,
            dms_holo.mutable_columns_count
        ),
        (1, 1, 0)
    );
    assert_eq!(dms_holo.locked_positions, vec![50]);
    assert!(dms_holo.top_single_mutants.is_empty());

    // His6-TEV-tagged (+20 aa shift): pos 50 sits at expressed pos 70
    let dms_tag = run_dms(
        &h_holo.service,
        &format!(">HIS_TEV_ZN\nMGSSHHHHHHSSGENLYFQG{wt_zn}"),
        70,
    );
    assert_eq!(
        (dms_tag.locked_columns_count, dms_tag.mutable_columns_count),
        (1, 0)
    );
    assert_eq!(dms_tag.locked_positions, vec![70]);
    assert!(dms_tag.top_single_mutants.is_empty());
}

// --- Wave D3: Inter-chain Disulfide, Domain2 Offset Protection, Large N-Fusion & Exact Probes ---

#[test]
fn d3_1_interchain_disulfide_cytosolic_warning_compartment_and_homomer_mask_union() {
    let seq = parse_res(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH",
    );
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.25,
        folded_surface_residues_count: 60,
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let diags = TestDiagFixtureSpec::new(&chain)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .biology(derive_test_biology_class(&chain))
        .post_sp_cys(chain.cys_count)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .domain_completeness(DomainCompleteness::NotApplicable)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    let ss = diags
        .iter()
        .find(|d| d.code == AuditIssueCode::DisulfideInCytosolic)
        .expect("ss");
    assert_eq!(ss.severity, ConstructDiagnosticSeverity::Warning);
    assert!(ss.message.contains("inter-chain"), "msg={}", ss.message);

    let comp_with = classify_chain_conflict_compartment(&chain);
    if let Some(ref mut surf) = chain.surface_audit {
        surf.interchain_disulfide_cysteines_count = 0;
    }
    assert_ne!(comp_with, classify_chain_conflict_compartment(&chain));

    // Unconditional class mask union propagates asymmetric interchain disulfide mask across homomer copies
    let mut mask_a = FrameMask::<pvault_core::types::Construct>::falses(64);
    let mut mask_b = FrameMask::<pvault_core::types::Construct>::falses(64);
    mask_b.as_bool_mut_slice()[10] = true;
    assert_ne!(mask_a, mask_b);
    mask_a.union_assign(mask_b.as_ref());
    assert!(mask_a == mask_b && mask_a.as_bool_slice()[10]);
}

#[test]
fn d3_4_domain2_offset_protection_and_composite_info_diagnostic() {
    let win_seq = vec![Residue::K; 40];
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..40)
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    let p3d = build_synthetic_precomputed_3d(&win_seq, atoms, None);
    let (clade, hoisted) = crate::rescue::build_single_sequence_clade_and_hoisted(&win_seq);

    let (mut full_iface, mut full_pocket, mut full_topo) =
        (vec![false; 140], vec![false; 140], vec![false; 140]);
    (full_iface[105], full_pocket[110], full_topo[115]) = (true, true, true);
    let metal_pos = [cpos(121)];
    let dom_map = crate::structural_model::DomainResidueMap::contiguous(100, 100 + win_seq.len());
    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &win_seq,
        construct_residues: &win_seq,
        residue_map: Some(&dom_map),
        clade_profile: &clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: Some(FrameMaskRef::new(&full_iface)),
        cofactor_pocket_mask: Some(FrameMaskRef::new(&full_pocket)),
        construct_topology_exclude_mask: Some(FrameMaskRef::new(&full_topo)),
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: Some(&metal_pos),
    });
    assert_eq!(
        (priors[0].construct_pos, priors[5].construct_pos),
        (Some(cpos(101)), Some(cpos(106)))
    );
    for idx in [5, 10, 15, 20] {
        assert!(priors[idx].is_protected_site, "atom {idx}");
    }
    assert!(!priors[1].is_protected_site && !priors[25].is_protected_site);

    let mut chain = make_minimal_chain_dto(&win_seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.5,
        folded_surface_residues_count: 35,
        projected_domains: vec![
            mk_domain(1, 20, "2LZM_A", Some(StructureSource::WwPdb), 99, 20),
            mk_domain(21, 40, "1EMA_A", Some(StructureSource::WwPdb), 98, 20),
        ],
        ..ChainSurfaceAuditDto::default()
    });
    let diags = build_test_chain_diagnostics(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(diags.iter().any(|d| {
        d.code == AuditIssueCode::MultidomainComposite3dProjection
            && d.severity == ConstructDiagnosticSeverity::Info
            && d.message.contains("2LZM_A")
            && d.message.contains("1EMA_A")
    }));
}

#[test]
fn d3_5_deterministic_large_n_fusion_tag_detection_and_zero_native_fp() {
    use pvault_core::biophysics::TerminalTagKind as TK;
    let cargo =
        "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVY";
    let sumo_prefix = "MGSSHHHHHHSSGLVPRGSHMSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";
    let lspan = |s: u16, e: u16, name: &str| LabeledDomainSpan {
        span: cspan(s, e),
        family_name: Some(name.to_owned()),
        canonical_len_bounds: None,
    };
    let detect = |seq: &str, pdom: &[LabeledDomainSpan]| {
        let res = parse_res(seq);
        detect_deterministic_large_n_fusion_tag(
            PolypeptideSlice::full_length(&res),
            SignalPeptideOverride::Predicted,
            pdom,
            &[],
        )
    };

    // Positive: His6-SUMO-T4L, MBP-TEV-cargo, GST-3C-cargo
    let sumo_hit = detect(
        &format!("{sumo_prefix}{cargo}"),
        &[
            lspan(21, 118, "PF11976 (Rad60-SLD)"),
            lspan(120, 200, "PF00959 (Phage_lysozyme)"),
        ],
    )
    .expect("sumo");
    assert_eq!(
        (sumo_hit.kind, sumo_hit.scissile_cut),
        (TK::Sumo, sumo_prefix.len())
    );

    let mbp_hit = detect(
        &format!("{}GGGGSENLYFQG{cargo}", "A".repeat(360)),
        &[
            lspan(1, 360, "PF01547 (SBP_bac_1)"),
            lspan(375, 455, "PF01353 (GFP)"),
        ],
    )
    .expect("mbp");
    assert_eq!(
        (mbp_hit.kind, mbp_hit.protease_label, mbp_hit.scissile_cut),
        (TK::Mbp, "TEV (ENLYFQ↓X)", 371)
    );

    let gst_hit = detect(
        &format!("{}GGGGSLEVLFQGP{cargo}", "A".repeat(215)),
        &[
            lspan(1, 80, "PF02798 (GST_N)"),
            lspan(88, 215, "PF00043 (GST_C)"),
            lspan(230, 310, "PF01353 (GFP)"),
        ],
    )
    .expect("gst");
    assert_eq!(
        (gst_hit.kind, gst_hit.protease_label),
        (TK::Gst, "HRV-3C (LEVLFQ↓GP)")
    );

    // Negative controls: native MalE, native SUMO1 (<30 aa tail), polyubiquitin (LRLRGG)
    assert!(detect(&"A".repeat(380), &[lspan(1, 360, "PF01547 (SBP_bac_1)")]).is_none());
    assert!(
        detect(
            &format!("{sumo_prefix}HSVY"),
            &[lspan(21, 118, "PF11976 (Rad60-SLD)")]
        )
        .is_none()
    );
    let ub_prefix = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    assert!(
        detect(
            &format!("{ub_prefix}{cargo}"),
            &[lspan(1, 76, "PF00240 (ubiquitin)")]
        )
        .is_none()
    );
}

#[test]
fn d3_6_exact_probe_variants_distinguish_verbatim_cterm_and_nterm_frames() {
    type Svc<'a> = crate::AuditSvc<'a, LocalMmapStorage>;
    let wt = parse_res(SYUA_HUMAN_WT);
    assert_eq!(
        Svc::build_exact_probe_variants(&wt, false)[0].0,
        ExactMemberMatchFrame::FullLengthVerbatim
    );
    let his_c = parse_res(&format!("{SYUA_HUMAN_WT}HHHHHH"));
    assert!(
        Svc::build_exact_probe_variants(&his_c, false)
            .iter()
            .any(|(f, s)| *f == ExactMemberMatchFrame::CTermCassetteStripped && *s == wt)
    );
    let tev_n = parse_res(&format!("MGSSHHHHHHSSGENLYFQG{SYUA_HUMAN_WT}"));
    assert!(
        Svc::build_exact_probe_variants(&tev_n, false)
            .iter()
            .any(|(f, _)| *f == ExactMemberMatchFrame::NTermCassetteShifted)
    );
}

#[test]
fn audit_ki06_afdb_primary_hands_off_secondary_mature_pdb_and_prefers_mature_coverage() {
    const CTP_52: &str = "MAATTTTMMGMATTFVPKPQAPPMMAALPSNTGRSLFGLKTGSRGGRMTMAA";
    const MATURE_95: &str = "YKVTLVTPTGNVEFQCPDDVYILDAAEEEGIDLPYSCRAGSCSSCAGKLKTGSLNQDDQSFLDDDQIDEGWVLTCAAYPVSDVTIETHKEEELTA";
    let precursor = format!("{CTP_52}{MATURE_95}");
    let mut mature_99id = MATURE_95.as_bytes().to_vec();
    mature_99id[10] = b'A';
    let mature_99id_str = String::from_utf8(mature_99id).expect("ascii");
    let mut afdb_q = vec![35u8; CTP_52.len()];
    afdb_q.extend(vec![92u8; MATURE_95.len()]);
    let sto = make_deep_cluster_sto("FER1_FAM", "P00221", &precursor, &[]);
    let chimera_seq = format!("{}M{}", "G".repeat(40), &FAB_H_115[..100]);

    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::afdb("AF-P00221-F1", &precursor)
                .secondary("P00221")
                .quality(92)
                .quality_vec(afdb_q)
                .build(),
            exp_p3d("9CH1_A", "P00221", &chimera_seq, 1.4, 0.0),
            exp_p3d("9CH2_A", "P00221", &chimera_seq, 1.5, 0.0),
            exp_p3d("9CH3_A", "P00221", &chimera_seq, 1.6, 0.0),
            exp_p3d("9CH4_A", "P00221", &chimera_seq, 1.7, 0.0),
            exp_p3d("9FRG_A", "P00221", &MATURE_95[50..95], 1.2, 0.0),
            exp_p3d("9GYR_A", "9GYR_A", &mature_99id_str, 1.8, 0.0),
        ],
    );
    let p3d = h.service.structure_vault().expect("p3d");
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(1);
    hits.push_chain_hits(vec![
        mk_hit(
            p3d.resolve_primary_chain_id_for_selector("9FRG_A")
                .expect("9FRG_A")
                .get(),
            "9FRG_A",
            100,
            30,
            45,
            0.70,
        ),
        mk_hit(
            p3d.resolve_primary_chain_id_for_selector("9GYR_A")
                .expect("9GYR_A")
                .get(),
            "9GYR_A",
            99,
            64,
            95,
            0.88,
        ),
    ]);
    let prec_res = parse_res(&precursor);
    let dual = crate::AuditSvc(&h.service).resolve_primary_and_disorder_3d_templates(
        &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
            header: "AF-P00221-F1",
            construct_slice: PolypeptideSlice::full_length(&prec_res),
            sp_override: SignalPeptideOverride::curated_flag(false),
            target_cid: Some(ClusterId::ZERO),
            exact_member_anchor: None,
            structural_hits: hits.hits_for_chain(0),
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        dual.primary_3d
            .as_deref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("AF-P00221-F1")
    );
    assert_eq!(
        dual.secondary_experimental_ref.as_ref().and_then(|s| s
            .p3d
            .resolved_3d
            .primary_accession
            .as_deref()),
        Some("9GYR_A")
    );
    let rep = run_core_audit_with_hits(&h.service, &format!(">AF-P00221-F1\n{precursor}\n"), &hits);
    assert!(
        !rep.checks
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped)
    );
    assert!(
        rep.issues
            .iter()
            .any(|i| i.code == AuditIssueCode::OrganelleTargetingSignalDetected)
    );
}

#[test]
fn audit_ki06_afdb_primary_sub40_secondary_pdb_still_emits_organelle_skipped() {
    const CTP_52: &str = "MAATTTTMMGMATTFVPKPQAPPMMAALPSNTGRSLFGLKTGSRGGRMTMAA";
    const MATURE_95: &str = "YKVTLVTPTGNVEFQCPDDVYILDAAEEEGIDLPYSCRAGSCSSCAGKLKTGSLNQDDQSFLDDDQIDEGWVLTCAAYPVSDVTIETHKEEELTA";
    let precursor = format!("{CTP_52}{MATURE_95}");
    let mut afdb_q = vec![35u8; CTP_52.len()];
    afdb_q.extend(vec![92u8; MATURE_95.len()]);
    let sto = make_deep_cluster_sto("FER1_FAM", "P00221", &precursor, &[]);
    let h_short = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::afdb("AF-P00221-F1", &precursor)
                .secondary("P00221")
                .quality(92)
                .quality_vec(afdb_q)
                .build(),
            exp_p3d("9SHT_A", "P00221", &MATURE_95[..35], 1.5, 0.0),
        ],
    );
    let empty_hits = ChainStructuralHitCsr::with_chain_capacity(1);
    let rep_short = run_core_audit_with_hits(
        &h_short.service,
        &format!(">AF-P00221-F1\n{precursor}\n"),
        &empty_hits,
    );
    assert!(
        rep_short
            .checks
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped)
    );
}

#[test]
fn audit_ki06_sub50_coverage_mature_pdb_decoded_in_primary_promotion_is_not_blacklisted() {
    // 160-aa precursor: 85-aa CTP + 75-aa mature core.
    // AFDB primary has 92% identity (<98% tier) across all 160 aa.
    // Experimental PDB (`9SUB_A`) has 82-aa span (75-aa mature core matching at 100% ID + 7-aa
    // mismatched C-terminal expression tag -> `span_len = 82 >= 50%` so `lb_key < bk` causes
    // primary promotion to decode it, then `aligned_pairs = 75 < 80` = 46.8% < 50% fails
    // `meets_construct_homology`). Primary promotion must cache it instead of blacklisting it!
    const CTP_85: &str =
        "MAATTTTMMGMATTFVPKPQAPPMMAALPSNTGRSLFGLKTGSRGGRMTMAASSTTTSSAAAPPPSSSTTTAAARRSSSTTTAAA";
    const MATURE_75: &str =
        "YKVTLVTPTGNVEFQCPDDVYILDAAEEEGIDLPYSCRAGSCSSCAGKLKTGSLNQDDQSFLDDDQIDEGWVLTC";
    let precursor = format!("{CTP_85}{MATURE_75}");
    // Slightly divergent full-length AFDB (92% id) so unpinned `9SUB_A` (optimistic 100% id,
    // span_len = 82 -> lb_eff_cov = 51%) enters `promote_best_experimental_candidate` and gets
    // decoded before failing `< 50%` actual query coverage!
    let mut afdb_bytes = precursor.as_bytes().to_vec();
    for i in (5..precursor.len()).step_by(12) {
        afdb_bytes[i] = if afdb_bytes[i] == b'A' { b'G' } else { b'A' };
    }
    let afdb_seq = String::from_utf8(afdb_bytes).expect("ascii");
    let pdb_seq = format!("{MATURE_75}WWWWWWW");
    let mut afdb_q = vec![35u8; CTP_85.len()];
    afdb_q.extend(vec![92u8; MATURE_75.len()]);

    let sto = make_deep_cluster_sto("FER1_LONG_CTP", "P00222", &precursor, &[]);
    let h = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            TestP3dChainSpec::afdb("AF-P00222-F1", &afdb_seq)
                .secondary("P00222")
                .quality(92)
                .quality_vec(afdb_q)
                .build(),
            exp_p3d("9SUB_A", "P00222", &pdb_seq, 1.6, 0.0),
        ],
    );
    let prec_res = parse_res(&precursor);
    let dual = crate::AuditSvc(&h.service).resolve_primary_and_disorder_3d_templates(
        &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
            header: "P00222",
            construct_slice: PolypeptideSlice::full_length(&prec_res),
            sp_override: SignalPeptideOverride::curated_flag(false),
            target_cid: Some(ClusterId::ZERO),
            exact_member_anchor: None,
            structural_hits: &[],
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        dual.primary_3d
            .as_deref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("AF-P00222-F1"),
        "Primary must stay AFDB when experimental PDB fails 50% query coverage"
    );
    assert_eq!(
        dual.secondary_experimental_ref.as_ref().and_then(|s| s
            .p3d
            .resolved_3d
            .primary_accession
            .as_deref()),
        Some("9SUB_A"),
        "Sub-50%-coverage mature PDB decoded during primary promotion must be cached, not blacklisted"
    );

    let empty_hits = ChainStructuralHitCsr::with_chain_capacity(1);
    let rep = run_core_audit_with_hits(&h.service, &format!(">P00222\n{precursor}\n"), &empty_hits);
    assert!(
        !rep.checks
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped),
        "Cached sub-50%-coverage mature PDB must prevent ORGANELLE_TARGETING_CHECK_SKIPPED: {:?}",
        rep.checks.skipped
    );
    assert!(
        rep.issues
            .iter()
            .any(|i| i.code == AuditIssueCode::OrganelleTargetingSignalDetected),
        "Cached sub-50%-coverage mature PDB must corroborate 85-aa CTP detection: {:?}",
        rep.issues
    );
}

fn build_w3b_large_tps11_test_vault() -> (TestVaultHandle, String) {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let centroid_seq = synth_domain_seq(0x5450_5331_3101, 240, SAFE_AA);
    // TPS11 target (`UniRef100_Q9ZV48`) differs from centroid at 25% of positions in 4-aa patches
    // (preserving 12-aa conserved motif blocks for blind-header syncmer seeding while staying at
    // 75% < 90% centroid identity, and living at offset >= 1,200 rather than the centroid slot!).
    let tps11_muts: Vec<usize> = (0..240).filter(|&i| (i % 16) < 4).collect();
    let tps11_seq = mutate_positions(&centroid_seq, &tps11_muts, 'Y');

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID TPS_LARGE\n#=GF AC PF93011.1\n");
    let _ = writeln!(sto, "UniRef100_UPI00293E6258/1-240 {centroid_seq}");
    // 650 UniParc exact-length decoys around centroid_seq ahead of Q9ZV48 (> old 512 Band-1 cap!).
    for i in 1..=650usize {
        let mut pos = vec![(i * 3) % 240, (i * 7 + 1) % 240, (i * 11 + 2) % 240];
        for p in (0..240).step_by(5) {
            pos.push((p + (i % 5)) % 240);
        }
        let decoy = mutate_positions(&centroid_seq, &pos, 'V');
        let _ = writeln!(sto, "UniRef100_UPI000001{i:04}/1-240 {decoy}");
    }
    // 550 TrEMBL decoys around centroid_seq before offset 1,201.
    for i in 1..=550usize {
        let pos: Vec<usize> = (0..240).step_by(6).map(|p| (p + (i % 6)) % 240).collect();
        let decoy = mutate_positions(&centroid_seq, &pos, 'L');
        let _ = writeln!(sto, "UniRef100_A0A000{i:04}/1-240 {decoy}");
    }
    // Offset +1,201: Reviewed Swiss-Prot target (`Q9ZV48`)!
    let _ = writeln!(sto, "UniRef100_Q9ZV48 {tps11_seq}");
    // 303 genuinely diverse homologs (~50-65% identity -> Neff >> 1.5) -> total 1,505 members
    // (> 1,024 SampledRowBitmask stride).
    for i in 1..=303usize {
        let mut bytes = centroid_seq.as_bytes().to_vec();
        let mut h = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        for (idx, b) in bytes.iter_mut().enumerate() {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            // Mutate ~45% of non-conserved positions so Neff_80 is high while pos 120 stays WT.
            if idx != 120 && (h & 7) < 4 {
                *b = SAFE_AA[(usize::try_from(h >> 8).unwrap_or(0) + idx) % SAFE_AA.len()];
            }
        }
        let mem = String::from_utf8(bytes).expect("ascii");
        let _ = writeln!(sto, "UniRef100_A0A009{i:04}/1-240 {mem}");
    }
    sto.push_str("//\n");
    (open_sto_p3d_vault_unwarmed(&sto, Vec::new()), tps11_seq)
}

#[test]
fn w3b_large_cluster_blind_header_band1_starvation_free_and_tenant_isolation() {
    use pvault_core::types::SeqId;
    use roaring::RoaringBitmap;

    let (h, tps11_seq) = build_w3b_large_tps11_test_vault();
    let run_epi = |fasta: &str, cands: Option<&RoaringBitmap>| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.include_epistasis = true;
        q.candidate_seqs = cands;
        h.service.audit_construct(&q).expect("audit_construct")
    };

    // 1. Blind WT (`>q1`): Band-1 starvation-free scan + pinned_seq_id recovers Q9ZV48 + fitness.
    let rep_wt = run_epi(&format!(">q1\n{tps11_seq}\n"), None);
    assert_coherent(&rep_wt, "W3B blind WT Q9ZV48");
    let ch_wt = &rep_wt.chains[0];
    let fit_wt = ch_wt
        .construct_fitness
        .as_ref()
        .expect("blind WT in 1,505-member cluster must produce construct_fitness");
    assert_eq!(
        fit_wt.reference_accession.as_deref(),
        Some("UniRef100_Q9ZV48")
    );
    assert!(
        fit_wt.reference_pct_id >= 99.9,
        "expected ~100% WT identity, got {}",
        fit_wt.reference_pct_id
    );

    // 2. Blind 1-aa mutant (`>q2`): recovers Q9ZV48 beyond offset 1,200 + evaluates mutation.
    let mut mut_bytes = tps11_seq.as_bytes().to_vec();
    mut_bytes[120] = if mut_bytes[120] == b'W' { b'G' } else { b'W' };
    let tps11_1mut = String::from_utf8(mut_bytes).expect("ascii");
    let rep_mut = run_epi(&format!(">q2\n{tps11_1mut}\n"), None);
    assert_coherent(&rep_mut, "W3B blind 1-aa mutant Q9ZV48");
    let fit_mut = rep_mut.chains[0]
        .construct_fitness
        .as_ref()
        .expect("blind 1-aa mutant in 1,505-member cluster must produce construct_fitness");
    assert_eq!(
        fit_mut.reference_accession.as_deref(),
        Some("UniRef100_Q9ZV48")
    );
    assert!(
        fit_mut.reference_pct_id > 99.0 && fit_mut.reference_pct_id < 100.0,
        "expected ~99.6% 1-aa mutant identity, got {}",
        fit_mut.reference_pct_id
    );
    assert!(
        fit_mut.mutated_positions >= 1,
        "1-aa mutant must evaluate >= 1 mutation against Q9ZV48"
    );

    // 3. Header-hinted fast-path (`>Q9ZV48`): matches same parent & fitness cleanly.
    let rep_hint = run_epi(&format!(">Q9ZV48\n{tps11_seq}\n"), None);
    assert_coherent(&rep_hint, "W3B header-hinted Q9ZV48");
    assert_eq!(
        rep_hint.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.reference_accession.as_deref()),
        Some("UniRef100_Q9ZV48")
    );

    // 4. Tenant/`WHERE` isolation: excluding Q9ZV48's SeqId (and passing empty bitmap) MUST NEVER
    //    leak Q9ZV48 into reference_accession or matched_accession!
    let total_seqs = u32::try_from(h.service.reader().index_view().header().num_seqs).expect("u32");
    let q9zv48_sid = (0..total_seqs)
        .find(|&sid| {
            SeqId::new(sid).is_some_and(|id| {
                h.service
                    .reader()
                    .metadata()
                    .get_accession(id)
                    .is_ok_and(|acc| acc.starts_with("UniRef100_Q9ZV48"))
            })
        })
        .expect("Q9ZV48 seq_id in vault");
    assert!(
        q9zv48_sid >= 1_200,
        "UniRef100_Q9ZV48 must live beyond offset 1,200 (not centroid 0), got {q9zv48_sid}"
    );
    let mut allowed = RoaringBitmap::new();
    for sid in 0..total_seqs {
        if sid != q9zv48_sid {
            allowed.insert(sid);
        }
    }
    let rep_excl = run_epi(&format!(">Q9ZV48\n{tps11_seq}\n"), Some(&allowed));
    assert_coherent(&rep_excl, "W3B tenant exclusion");
    assert_ne!(
        rep_excl.chains[0].matched_accession.as_deref(),
        Some("UniRef100_Q9ZV48")
    );
    assert_ne!(
        rep_excl.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.reference_accession.as_deref()),
        Some("UniRef100_Q9ZV48")
    );

    let empty_bm = RoaringBitmap::new();
    let rep_empty = run_epi(&format!(">Q9ZV48\n{tps11_seq}\n"), Some(&empty_bm));
    assert_coherent(&rep_empty, "W3B empty tenant bitmap");
    assert!(rep_empty.chains[0].matched_accession.is_none());
    assert!(rep_empty.chains[0].construct_fitness.is_none());
}

#[test]
fn w3b_multidomain_negative_controls_chimera_short_centroid_and_tandem_repeat() {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let dom_a = synth_domain_seq(0xD0A0_0001, 130, SAFE_AA);
    let dom_b = synth_domain_seq(0xD0B0_0002, 120, SAFE_AA);
    let linker = "GGGGSGGGGSGGGGS";

    let mut sto = String::new();
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID DomA_Clust\n#=GF AC PF93101.1"
    );
    let _ = writeln!(sto, "P93101_HUMAN/1-130 {dom_a}");
    for i in 1..=20usize {
        let m = mutate_positions(&dom_a, &[i * 3 % 130, (i * 7 + 5) % 130], 'V');
        let _ = writeln!(sto, "P93101_M{i:02}/1-130 {m}");
    }
    sto.push_str("//\n");

    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID DomB_Clust\n#=GF AC PF93102.1"
    );
    let _ = writeln!(sto, "P93102_HUMAN/1-120 {dom_b}");
    for i in 1..=20usize {
        let m = mutate_positions(&dom_b, &[i * 5 % 120, (i * 11 + 3) % 120], 'L');
        let _ = writeln!(sto, "P93102_M{i:02}/1-120 {m}");
    }
    sto.push_str("//\n");

    let h = open_sto_p3d_vault_unwarmed(&sto, Vec::new());

    // 1. Cross-cluster synthetic chimera (`DomA-(GGGGS)3-DomB`) MUST stay on multi-domain cover.
    let chimera = format!("{dom_a}{linker}{dom_b}");
    let rep_chim = audit_fasta(&h.service, &format!(">GFP_CAH2_CHIMERA\n{chimera}\n"));
    assert_coherent(&rep_chim, "W3B cross-cluster chimera");
    assert!(
        rep_chim.chains[0].domains.len() >= 2,
        "Cross-cluster chimera must stay on multi-domain cover (got {} domains)",
        rep_chim.chains[0].domains.len()
    );

    // 2. Tandem repeat (`DomA_WT-(GGGGS)3-DomA_MUT`) targeting ONE single-domain cluster:
    //    centroid_len = 130 < 75% * 275 -> MUST NOT collapse into single-cluster parent!
    let dom_a_mut = mutate_positions(&dom_a, &[20, 60, 100], 'W');
    let tandem = format!("{dom_a}{linker}{dom_a_mut}");
    let rep_tan = audit_fasta(&h.service, &format!(">TANDEM_REPEAT\n{tandem}\n"));
    assert_coherent(&rep_tan, "W3B tandem repeat");
    assert!(
        rep_tan.chains[0].domains.len() >= 2,
        "Tandem repeat must stay on multi-domain cover (got {} domains)",
        rep_tan.chains[0].domains.len()
    );
}

fn build_w3b_tenant_iso_vault() -> (TestVaultHandle, String) {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let centroid = synth_domain_seq(0xCE17_0001, 140, SAFE_AA);
    let near_member = mutate_positions(&centroid, &[15, 70, 110], 'W');
    let other_dom = synth_domain_seq(0x074E_0002, 140, SAFE_AA);

    let mut sto = String::new();
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID TenantIso_Clust\n#=GF AC PF93201.1"
    );
    let _ = writeln!(sto, "UniRef100_UPI00293E6258 {centroid}");
    let _ = writeln!(sto, "UniRef100_P93201 {near_member}");
    // 40 diverse background homologs (~25% mutated on rotating columns so `centroid` is the exact
    // 75%-majority columnwise consensus and unique medoid while `Neff >> 1.5`).
    for i in 1..=40usize {
        let mut s: Vec<u8> = centroid.as_bytes().to_vec();
        for (pos, aa) in s.iter_mut().enumerate() {
            if (pos + i) % 4 == 0 && pos != 15 && pos != 70 && pos != 110 {
                let idx = (i * 5 + pos * 3) % SAFE_AA.len();
                let alt = SAFE_AA[idx];
                *aa = if alt == *aa {
                    SAFE_AA[(idx + 1) % SAFE_AA.len()]
                } else {
                    alt
                };
            }
        }
        let seq_s = String::from_utf8(s).expect("utf8");
        let _ = writeln!(sto, "UniRef100_A0A93201{i:02} {seq_s}");
    }
    sto.push_str("//\n");
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID OtherTenant_Clust\n#=GF AC PF93202.1"
    );
    let _ = writeln!(sto, "UniRef100_P93202 {other_dom}");
    sto.push_str("//\n");

    (open_sto_p3d_vault_unwarmed(&sto, Vec::new()), centroid)
}

#[test]
fn w3b_tenant_filter_excluding_centroid_blocks_preemption_and_accession_leak() {
    let (h, centroid) = build_w3b_tenant_iso_vault();
    let view = h.service.reader().index_view();
    let meta = h.service.reader().metadata();
    let total_seqs = u32::try_from(view.header().num_seqs).expect("u32");
    let cid0 = ClusterId::new(0).expect("cluster 0");
    let centroid_sid = view.cluster_meta(cid0).expect("cluster 0").first_seq_id;
    let centroid_acc = meta
        .get_accession(SeqId::new(centroid_sid).expect("sid"))
        .expect("centroid acc");
    let find_sid = |prefix: &str| {
        (0..total_seqs)
            .find(|&sid| {
                SeqId::new(sid)
                    .is_some_and(|id| meta.get_accession(id).is_ok_and(|a| a.starts_with(prefix)))
            })
            .expect("expected accession in synthetic vault")
    };
    let p93201_sid = find_sid("UniRef100_P93201");
    let other_sid = find_sid("UniRef100_P93202");
    assert_eq!(centroid_acc, "UniRef100_UPI00293E6258");
    assert_ne!(p93201_sid, centroid_sid);

    let fasta = format!(">query\n{centroid}\n");
    let run = |bm: &RoaringBitmap, pin: Option<ClusterId>| {
        let mut q = ConstructAuditQuery::new(&fasta);
        q.include_epistasis = true;
        q.candidate_seqs = Some(bm);
        q.cluster_selector = pin.map(pvault_query::reader::ClusterSelector::ById);
        h.service.audit_construct(&q).expect("audit ok")
    };

    // Case A: Centroid excluded, near (>=90%) member P93201 + distant members allowed.
    let mut bm_with_near = RoaringBitmap::new();
    for sid in view.cluster_meta(cid0).expect("c0").seq_id_range() {
        if sid != centroid_sid {
            bm_with_near.insert(sid);
        }
    }
    let rep_a = run(&bm_with_near, Some(cid0));
    assert_coherent(&rep_a, "W3B excluded centroid with allowed near member");
    assert_ne!(
        rep_a.chains[0].matched_accession.as_deref(),
        Some(centroid_acc.as_str())
    );
    let fit_a = rep_a.chains[0]
        .construct_fitness
        .as_ref()
        .expect("allowed P93201 must anchor fitness");
    assert_eq!(
        fit_a.reference_accession.as_deref(),
        Some("UniRef100_P93201")
    );

    // Case B: Centroid AND P93201 excluded; only distant (<85%) members allowed.
    let mut bm_distant_only = bm_with_near;
    bm_distant_only.remove(p93201_sid);
    let rep_b = run(&bm_distant_only, Some(cid0));
    assert_coherent(&rep_b, "W3B excluded centroid distant-only");
    assert_ne!(
        rep_b.chains[0].matched_accession.as_deref(),
        Some(centroid_acc.as_str())
    );
    assert!(
        rep_b.chains[0].construct_fitness.is_none(),
        "excluded centroid must never supply a >=90% ΔE baseline when no allowed member qualifies"
    );

    // Case C: Explicit cluster 0 pin + disjoint non-empty bitmap (only cluster 1 member allowed).
    let mut bm_disjoint = RoaringBitmap::new();
    bm_disjoint.insert(other_sid);
    let rep_c = run(&bm_disjoint, Some(cid0));
    assert_coherent(&rep_c, "W3B explicit pin + disjoint tenant bitmap");
    assert!(rep_c.chains[0].matched_seq_id.is_none());
    assert!(rep_c.chains[0].matched_accession.is_none());
    assert!(rep_c.chains[0].construct_fitness.is_none());
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Ki11aFixtureProfile {
    ApoMonomerVsCrossSpecies,
    StandaloneCrossSpeciesVsFusionMonomer,
    HoloCrossSpeciesVsApoMonomer,
}

struct Ki11aChainSpec {
    acc: &'static str,
    tax: u32,
    res_h: u16,
    total_chains: u16,
    eid: Option<u32>,
    use_fusion: bool,
    cofs: Vec<pvault_core::types::CofactorCode>,
}

fn ki11a_profile_chain_specs(profile: Ki11aFixtureProfile, eid_cross: u32) -> Vec<Ki11aChainSpec> {
    use pvault_core::types::CofactorCode;
    let spec = |acc, tax, res_h, total_chains, eid, use_fusion, cofs| Ki11aChainSpec {
        acc,
        tax,
        res_h,
        total_chains,
        eid,
        use_fusion,
        cofs,
    };
    match profile {
        Ki11aFixtureProfile::ApoMonomerVsCrossSpecies => vec![
            spec("9Q0C_A", 562, 178, 2, Some(eid_cross), false, Vec::new()),
            spec("9Q0C_B", 1901, 178, 2, Some(eid_cross), false, Vec::new()),
            spec("1XPB_A", 562, 190, 1, None, false, Vec::new()),
            spec("3LOW_A", 562, 350, 1, None, false, Vec::new()),
        ],
        Ki11aFixtureProfile::StandaloneCrossSpeciesVsFusionMonomer => vec![
            spec("9Q0C_A", 562, 178, 2, Some(eid_cross), false, Vec::new()),
            spec("9Q0C_B", 1901, 178, 2, Some(eid_cross), false, Vec::new()),
            spec("4FUS_A", 562, 185, 1, None, true, Vec::new()),
        ],
        Ki11aFixtureProfile::HoloCrossSpeciesVsApoMonomer => vec![
            spec(
                "5HOL_A",
                562,
                185,
                2,
                Some(eid_cross),
                false,
                vec![CofactorCode::from_ascii_const(b"NAD")],
            ),
            spec("5HOL_B", 1901, 185, 2, Some(eid_cross), false, Vec::new()),
            spec("1XPB_A", 562, 190, 1, None, false, Vec::new()),
        ],
    }
}

fn build_ki11a_lockstep_vault(
    dir: &std::path::Path,
    tem1_seq: &str,
    profile: Ki11aFixtureProfile,
) -> (
    Vec<Residue>,
    Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
    TestVaultHandle,
) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
        CHAIN_ASM_FLAG_IN_ASSEMBLY1, ExperimentalResolution, RawAssemblyOp, RawChainAssemblyMeta,
        TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let seq = parse_res(tem1_seq);
    let mk_frame = |s: &[Residue]| {
        let torsions = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            s.len()
        ];
        let atoms = synthesize_ideal_backbone(s, &torsions);
        (
            AnchoredTorsionFrame::from_cartesian(s, &atoms, None).expect("frame"),
            extract_3di_sequence(&atoms),
        )
    };
    let (state0, states_3di) = mk_frame(&seq);
    let mut fusion_seq = seq.clone();
    fusion_seq.extend(std::iter::repeat_n(Residue::A, 220));
    let (fusion_state0, fusion_3di) = mk_frame(&fusion_seq);

    let p3d_path = dir.join("ki11a_lockstep.p3d");
    let mk_op = |source_chain_id: u32, tx: f32, label: &str| RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [tx, 0.0, 0.0],
        source_chain_id,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label(label),
        flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
        assembly_id: 1,
        reserved: [0; 6],
    };
    let mut pw = StructureVaultWriter::new();
    let eid_cross = pw
        .register_assembly_entry(&[mk_op(0, 0.0, "A"), mk_op(1, 5.5, "B")])
        .expect("eid");
    let asm_flags = CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1;
    for s in ki11a_profile_chain_specs(profile, eid_cross) {
        let (c_seq, c_state0, c_3di) = if s.use_fusion {
            (&fusion_seq, &fusion_state0, &fusion_3di)
        } else {
            (&seq, &state0, &states_3di)
        };
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: s.acc.to_owned(),
                secondary_accession: Some("P62593".to_owned()),
                description: s.acc.to_owned(),
                tax_id: TaxId::new(s.tax),
                residues: c_seq.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(c_seq.len()).expect("len"))
                    .expect("span"),
                resolution: ExperimentalResolution::from_hundredths(s.res_h),
                source: StructureSource::WwPdb,
                col0_quality_q: 36,
                col1_worst_quality_q: 44,
                states_3di: c_3di.clone(),
                state0_frame: c_state0.clone(),
                variants: Vec::new(),
                bound_cofactors: s.cofs,
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )
        .expect("prep");
        prep.common.assembly_meta = RawChainAssemblyMeta {
            assembly1_homomer_copies: 1,
            assembly1_total_chains: s.total_chains,
            flags: asm_flags,
            reserved: [0; 3],
        };
        if let Some(eid) = s.eid {
            prep.common.assembly_entry_id = eid;
        }
        pw.add_prepared_chain(prep).expect("add");
    }
    pw.finish(&p3d_path).expect("finish");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open"))
            .expect("p3d"),
    );
    let sto = make_deep_cluster_sto("TEM1_FAM", "P62593", tem1_seq, &[]);
    let mut h = crate::tests::fixtures::TestVaultBuilder::new()
        .stockholm(&sto)
        .build();
    h.service = h.service.with_structure_vault(Arc::clone(&p3d_reader));
    (seq, p3d_reader, h)
}

#[test]
fn ki11a_monomer_phase_a_stage5_phase_c_lockstep_prefers_monomer_over_cross_species() {
    const TEM1_LIKE: &str = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
        "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let (seq, p3d_reader, h) = build_ki11a_lockstep_vault(
        tmp.path(),
        TEM1_LIKE,
        Ki11aFixtureProfile::ApoMonomerVsCrossSpecies,
    );
    let svc = &h.service;

    let hits = vec![
        stage5_hit(
            svc,
            "9Q0C_A",
            "wwpdb",
            Some(1.78),
            (100, 100),
            (1, 120),
            120,
        ),
        stage5_hit(
            svc,
            "1XPB_A",
            "wwpdb",
            Some(1.90),
            (100, 100),
            (1, 120),
            120,
        ),
    ];

    // 1. Phase-A DualTrackTemplateResolveSpec: PreferSameSpeciesOrMonomer picks 1XPB_A, Neutral picks 9Q0C_A.
    let poly = PolypeptideSlice::full_length(&seq);
    let r_mono = crate::AuditSvc(svc).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">TEM1",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: Some(ClusterId::ZERO),
            exact_member_anchor: None,
            structural_hits: &hits,
            monomer_pref:
                pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        },
    );
    assert_eq!(
        r_mono
            .primary_3d
            .as_deref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("1XPB_A")
    );
    let r_neut = crate::AuditSvc(svc).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">TEM1",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: Some(ClusterId::ZERO),
            exact_member_anchor: None,
            structural_hits: &hits,
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        },
    );
    assert_eq!(
        r_neut
            .primary_3d
            .as_deref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("9Q0C_A")
    );

    // 2. Stage-5 monomer novelty ranking puts 1XPB_A first even when 9Q0C_A precedes it.
    let ranked = crate::multimer::rank_monomer_pdb_novelty_hit_indices(
        &hits,
        Some(p3d_reader.as_ref()),
        None,
        pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        false,
    );
    assert_eq!(ranked, vec![1, 0]);

    // 3. Full single-chain audit locks Stage-5 shared_pdb_assemblies[0] AND Phase-C primary surface onto 1XPB.
    let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
    csr.push_chain_hits(hits);
    let rep = run_core_audit_with_hits(svc, &format!(">TEM1\n{TEM1_LIKE}\n"), &csr);
    assert_eq!(
        rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
        Some("1XPB"),
        "Stage-5 monomer novelty must select clean monomer 1XPB"
    );
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("1XPB_A"),
        "Phase-C primary 3D must stay locked on clean monomer 1XPB_A (no overwrite to 9Q0C_A)"
    );
}

fn rank_monomer_hits_prefer_clean(
    hits: &[P3dStructuralSearchHitDto],
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) -> Vec<usize> {
    crate::multimer::rank_monomer_pdb_novelty_hit_indices(
        hits,
        Some(p3d),
        None,
        pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        false,
    )
}

#[test]
fn ki11a_stage5_monomer_novelty_rank_preserves_identity_coverage_and_resolution_tiers() {
    const TEM1_LIKE: &str = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
        "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let (_seq, p3d_reader, h) = build_ki11a_lockstep_vault(
        tmp.path(),
        TEM1_LIKE,
        Ki11aFixtureProfile::ApoMonomerVsCrossSpecies,
    );
    let svc = &h.service;

    // 1. Identity-tier dominance: 90% ID cross-species beats 75% ID monomer & preserves AlreadySolved.
    let id_hits = vec![
        stage5_hit(svc, "1XPB_A", "wwpdb", Some(1.90), (75, 95), (1, 114), 120),
        stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (90, 95), (1, 114), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&id_hits, &p3d_reader),
        vec![1, 0]
    );
    let mut id_csr = ChainStructuralHitCsr::with_chain_capacity(1);
    id_csr.push_chain_hits(id_hits);
    let id_rep = run_core_audit_with_hits(svc, &format!(">TEM1\n{TEM1_LIKE}\n"), &id_csr);
    assert_eq!(id_rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        id_rep
            .shared_pdb_assemblies
            .first()
            .map(|a| a.pdb_id.as_str()),
        Some("9Q0C")
    );

    // 2. Resolution-tier dominance: 1.78 A cross-species beats 3.50 A monomer.
    let res_hits = vec![
        stage5_hit(svc, "3LOW_A", "wwpdb", Some(3.50), (90, 95), (1, 114), 120),
        stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (90, 95), (1, 114), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&res_hits, &p3d_reader),
        vec![1, 0]
    );

    // 3. Coverage-tier dominance: FoldedCoreComplete (>= 70%) beats SubstantialDomain (60%).
    let cov_hits = vec![
        stage5_hit(svc, "1XPB_A", "wwpdb", Some(1.90), (98, 60), (1, 72), 120),
        stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (98, 75), (1, 90), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&cov_hits, &p3d_reader),
        vec![1, 0]
    );

    // 4. Non-solved tier dominance: 95% ID cross-species beats 42% ID monomer.
    let nonsolved_hits = vec![
        stage5_hit(svc, "1XPB_A", "wwpdb", Some(1.90), (42, 40), (1, 48), 120),
        stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (95, 75), (1, 90), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&nonsolved_hits, &p3d_reader),
        vec![1, 0]
    );

    // 5. Equal-tier preference: clean monomer still beats cross-species crystal.
    let eq_hits = vec![
        stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (99, 98), (1, 118), 120),
        stage5_hit(svc, "1XPB_A", "wwpdb", Some(1.90), (99, 98), (1, 118), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&eq_hits, &p3d_reader),
        vec![1, 0]
    );
}

#[test]
fn ki11a_stage5_and_phase_c_preserve_standalone_over_fusion_monomer() {
    const TEM1_LIKE: &str = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
        "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let (_seq, p3d_reader, h) = build_ki11a_lockstep_vault(
        tmp.path(),
        TEM1_LIKE,
        Ki11aFixtureProfile::StandaloneCrossSpeciesVsFusionMonomer,
    );
    let svc = &h.service;
    let mut fusion_hit = stage5_hit(svc, "4FUS_A", "wwpdb", Some(1.85), (99, 98), (1, 118), 340);
    fusion_hit.cov_target = 35;
    let standalone_hit = stage5_hit(svc, "9Q0C_A", "wwpdb", Some(1.78), (99, 98), (1, 118), 120);
    let hits = vec![fusion_hit, standalone_hit];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&hits, &p3d_reader),
        vec![1, 0]
    );

    let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
    csr.push_chain_hits(hits);
    let rep = run_core_audit_with_hits(svc, &format!(">TEM1\n{TEM1_LIKE}\n"), &csr);
    assert_eq!(
        rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
        Some("9Q0C")
    );
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("9Q0C_A"),
        "Phase-C must not overwrite standalone 9Q0C_A with fusion-host monomer 4FUS_A"
    );
}

#[test]
fn ki11a_stage5_and_phase_c_preserve_physiological_holo_over_apo_monomer() {
    const TEM1_LIKE: &str = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
        "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let (_seq, p3d_reader, h) = build_ki11a_lockstep_vault(
        tmp.path(),
        TEM1_LIKE,
        Ki11aFixtureProfile::HoloCrossSpeciesVsApoMonomer,
    );
    let svc = &h.service;
    let hits = vec![
        stage5_hit(svc, "1XPB_A", "wwpdb", Some(1.90), (99, 98), (1, 118), 120),
        stage5_hit(svc, "5HOL_A", "wwpdb", Some(1.85), (99, 98), (1, 118), 120),
    ];
    assert_eq!(
        rank_monomer_hits_prefer_clean(&hits, &p3d_reader),
        vec![1, 0]
    );

    let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
    csr.push_chain_hits(hits);
    let rep = run_core_audit_with_hits(svc, &format!(">TEM1\n{TEM1_LIKE}\n"), &csr);
    assert_eq!(
        rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
        Some("5HOL")
    );
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("5HOL_A"),
        "Phase-C must keep physiological organic holo 5HOL_A over apo monomer 1XPB_A"
    );
}

#[test]
fn issue_1_8a_unadmitted_p3d_surface_ineligible_abstains_no_linked_3d_not_lacks_folded_core() {
    let seq_str = format!(
        "{}{}",
        "GSGQSGSQSG".repeat(5),
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK"
    );
    let seq = parse_res(&seq_str);
    let poly = PolypeptideSlice::full_length(&seq);
    let base_crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );

    // 20-aa annotated predicted template fails Stage-3.1 surface coverage (`surface_eligible: false`).
    let p3d_short = build_synthetic_p3d(
        &seq[50..70],
        vec![90u8; 20],
        StructureSource::AlphaFold3,
        "AF-SHORT-F1",
    );
    let proj_short = AtomConstructProjection::build(&p3d_short, &seq);
    assert!(
        !proj_short.has_sufficient_surface_3d_coverage(&p3d_short, &seq),
        "20-aa template must fail surface_eligible on 125-aa construct"
    );
    let mut spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    spine.pre_resolved_3d = Some(Arc::clone(&p3d_short));
    spine.core = PrecomputedChainSpineCore::build(poly, Some(p3d_short.as_ref()));

    let mk_ineligible = || AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(cspan(1, u16::try_from(seq.len()).expect("u16"))),
        residue_map: DomainResidueMap::identity(seq.len()),
        p3d: Arc::clone(&p3d_short),
        afdb_disorder_track: None,
        proj: proj_short.clone(),
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: false,
    };

    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[mk_ineligible()],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cleavage,
    });
    assert!(out.fold_authority.is_none());
    let (kind, msg) = out
        .abstention
        .as_ref()
        .expect("terminal IDR with unadmitted 3D must abstain");
    assert_eq!(
        *kind,
        crate::chain_eval::outcomes::CropAbstentionKind::NoLinked3d,
        "Unadmitted surface_eligible==false template must emit NoLinked3d, not LacksFoldedCore30 (got: {msg})"
    );
    assert!(
        !msg.contains("3D model lacks a >= 30 aa structured folded core"),
        "Abstention wording must not claim a 3D model was loaded: {msg}"
    );

    // Stage 3.3 confirms surface_audit == None & primary_template == None (SURFACE_3D_SKIPPED).
    let h = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID Short\nSHORT/1-{} {seq_str}\n//\n",
        seq_str.len()
    ));
    let audit = AuditSvc(&h.service);
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let unified = audit.evaluate_chain_domains_surface_and_rescue(
        vec![mk_ineligible()],
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: false,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &out.crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask: FrameMask::falses(seq.len()),
            single_track_fold_authority: out.fold_authority,
            suite: crate::chain_eval::AuditSuiteRequest::StandardOnly,
        },
        &mut mpnn_cache,
    );
    assert!(unified.structural_model.surface_audit.is_none());
    assert!(unified.structural_model.domains.is_empty());
}

#[test]
fn issue_1_8d_small_tag_already_solved_coverage_denominator_parity() {
    const CARGO_120: &str = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
        "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP"
    );
    const SMALL_TAG_PREFIX: &str = "MGSSHHHHHHENLYFQS";
    let tagged_seq = format!("{SMALL_TAG_PREFIX}{CARGO_120}");

    let tmp = tempfile::tempdir().expect("tempdir");
    let (_seq, _p3d_reader, h) = build_ki11a_lockstep_vault(
        tmp.path(),
        CARGO_120,
        Ki11aFixtureProfile::HoloCrossSpeciesVsApoMonomer,
    );
    let svc = &h.service;
    let hits = vec![
        stage5_hit(
            svc,
            "1XPB_A",
            "wwpdb",
            Some(1.90),
            (100, 100),
            (1, 120),
            120,
        ),
        stage5_hit(
            svc,
            "5HOL_A",
            "wwpdb",
            Some(1.85),
            (100, 100),
            (1, 120),
            120,
        ),
    ];
    let mut csr = ChainStructuralHitCsr::with_chain_capacity(1);
    csr.push_chain_hits(hits);
    let rep = run_core_audit_with_hits(svc, &format!(">His6_TEV_Cargo\n{tagged_seq}\n"), &csr);

    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(
        rep.shared_pdb_assemblies.len() >= 2,
        "Expected >= 2 shared PDB hits, got {}",
        rep.shared_pdb_assemblies.len()
    );
    assert_eq!(
        rep.shared_pdb_assemblies[0].max_cov_query, 100,
        "assemblies[0] must remain on cargo_chain denominator (100%), not overwritten to eval_chain"
    );
    assert_eq!(rep.shared_pdb_assemblies[1].max_cov_query, 100);
    let novelty_issue = rep
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::PdbAlreadySolved)
        .expect("AlreadySolved novelty diagnostic must be emitted");
    assert!(
        novelty_issue.message.contains("100% query coverage"),
        "novelty_note must agree with assemblies[0..]: {}",
        novelty_issue.message
    );
    let surf_cov = rep.chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_coverage_pct)
        .expect("surface_audit template_coverage_pct");
    assert!(
        surf_cov < 100,
        "small-tag eval_chain surface_audit coverage ({surf_cov}%) must be < 100% to verify non-overwrite"
    );
    assert_coherent(&rep, "issue_1_8d_small_tag_already_solved");
}
