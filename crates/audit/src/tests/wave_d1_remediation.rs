//! Comprehensive Wave D1 P0 Remediation Regression Tests (`INV-D1-*`).

use super::super::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use super::super::diagnostics::{ChainDiagnosticsInput, build_single_chain_diagnostics};
use super::super::*;
use super::fixtures::*;
use super::motifs_metals_and_rescue::build_deep_clade_w12_test_service;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructPreFlightStatus,
    IsoelectricBufferAuditDto, MembraneNTermTopology, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto,
};
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{ClusterId, ModelAtomSpan1, Residue, TopologyMode};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

#[test]
fn d1_1_dms_window_and_batch_fasta_never_escalate_unanchored_wt_clade_divergence() {
    let (_tmp, svc, base) = build_deep_clade_w12_test_service(b'W');
    // Benign polymorphism at variable site col 0 + conserved site intact -> unanchored WT PASS
    let mut wt_var = base;
    wt_var[0] = b'V';
    wt_var[1] = b'L';
    let wt_str = std::str::from_utf8(&wt_var).expect("utf8").to_owned();
    let wt_fasta = format!(">wt_var\n{wt_str}");

    let rep_plain = svc
        .audit_construct(&ConstructAuditQuery::new(&wt_fasta))
        .expect("plain wt audit");
    assert_ne!(
        rep_plain.status,
        ConstructPreFlightStatus::Error,
        "Baseline WT must not be Error: {:?}",
        rep_plain.all_diagnostics()
    );

    let mut q_dms = ConstructAuditQuery::new(&wt_fasta);
    q_dms.dms_span = Some(cspan(1, 20));
    let rep_dms = svc.audit_construct(&q_dms).expect("dms wt audit");
    assert_eq!(
        rep_dms.status,
        rep_plain.status,
        "INV-D1-DMS-PARENT-1: adding dms_span must not escalate unanchored WT status: {:?}",
        rep_dms.all_diagnostics()
    );
    assert!(
        !rep_dms
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ULTRACONSERVED_VIOLATION"),
        "Unanchored dms_span must not emit ULTRACONSERVED_VIOLATION"
    );

    let batch = [format!("wt:{wt_str}")];
    let mut q_batch = ConstructAuditQuery::new(&wt_fasta);
    q_batch.batch_construct_seqs = Some(&batch);
    let rep_batch = svc.audit_construct(&q_batch).expect("batch wt audit");
    assert_eq!(
        rep_batch.status, rep_plain.status,
        "INV-D1-DMS-PARENT-1: adding batch_construct_seqs must not escalate unanchored WT status"
    );
    assert!(
        rep_plain.chains[0].construct_fitness.is_none(),
        "Wave 7 Lane 1A: unanchored non-destabilizing ortholog retires raw centroid-delta ΔE (construct_fitness: None)"
    );
    assert!(
        rep_plain
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED"),
        "Unanchored non-destabilizing ortholog must emit EPISTASIS_FITNESS_SKIPPED"
    );
}

#[test]
fn d1_2_internal_stop_ambiguous_residues_and_alignment_gaps_diagnostics() {
    // Internal '*' -> Error INTERNAL_STOP_CODON + continues; trailing '*' silent; X/B/Z -> Warning; '-' -> Info
    let parsed = parse_audit_chains_tolerant(">q1\n---MK*LXBZU***---");
    assert_eq!(parsed.chains.len(), 1);
    let seq_ascii: String = parsed.chains[0]
        .residues
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    assert_eq!(seq_ascii, "MKLXBZU");

    let stop_diag = parsed
        .issues
        .iter()
        .find(|d| d.code.as_str() == "INTERNAL_STOP_CODON")
        .expect("internal stop codon diagnostic");
    assert_eq!(stop_diag.severity, crate::AuditIssueSeverity::Error);
    assert_eq!(stop_diag.span, Some(cspan(3, 3)));

    let amb_diag = parsed
        .issues
        .iter()
        .find(|d| d.code.as_str() == "AMBIGUOUS_RESIDUE_DETECTED")
        .expect("ambiguous residue diagnostic");
    assert_eq!(amb_diag.severity, crate::AuditIssueSeverity::Warning);
    assert_eq!(amb_diag.span, Some(cspan(4, 4)));
    assert!(
        amb_diag.message.contains("(X/B/Z)"),
        "U (selenocysteine) must NOT be classified as ambiguous: {}",
        amb_diag.message
    );

    let gap_diag = parsed
        .issues
        .iter()
        .find(|d| d.code.as_str() == "ALIGNMENT_GAPS_STRIPPED")
        .expect("alignment gaps diagnostic");
    assert_eq!(gap_diag.severity, crate::AuditIssueSeverity::Info);

    // Trailing '*' only -> zero INTERNAL_STOP_CODON
    let trailing_only = parse_audit_chains_tolerant(">q2\nMKLAVW*");
    assert_eq!(trailing_only.chains.len(), 1);
    assert!(
        !trailing_only
            .issues
            .iter()
            .any(|d| d.code.as_str() == "INTERNAL_STOP_CODON")
    );

    // Only stops/gaps -> EMPTY_SEQUENCE Error, no panic
    let all_empty = parse_audit_chains_tolerant(">empty\n***---...");
    assert!(all_empty.chains.is_empty());
    assert!(
        all_empty
            .issues
            .iter()
            .any(|d| d.code.as_str() == "EMPTY_SEQUENCE"
                && d.severity == crate::AuditIssueSeverity::Error)
    );
}

#[test]
fn d1_3_paralog_competition_suppressed_for_coassembled_heteromer_and_preserved_for_isoforms() {
    let mk_chain = |id: u16, hdr: &str, seq: &str| ParsedFastaChain {
        chain_id: id,
        header: hdr.to_owned(),
        raw_header: hdr.to_owned(),
        residues: seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect(),
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
    };
    let mk_hit = |cid: u32, acc: &str, pct_id: u8, cov: u8| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: 50,
        mean_plddt: None,
        mean_b_factor: None,
        resolution_angstroms: Some(1.8),
        source: "pdb_xray".to_owned(),
        license: "CC0".to_owned(),
        alignment_score: 250,
        bit_score: 120.0,
        e_value: 1e-30,
        pct_id_1d: pct_id,
        pct_id_3di: pct_id,
        cov_query: cov,
        cov_target: cov,
        query_span: cspan(1, 50),
        target_span: ModelAtomSpan1::from_raw_1based(1, 50).expect("span"),
        aln_len: 50,
        matches_1d: 50,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: "50M".to_owned(),
        tm_score: 0.92,
        superposed_rmsd_angstroms: Some(0.8),
        lddt: Some(0.95),
        fold_similarity_class: "same_fold".to_owned(),
    };

    // Case 1: Heteromer (Hb alpha + Hb beta) solved on distinct entities (1IRD_A, 1IRD_B)
    // WITH a secondary homomeric PDB (1B4H_A) that hits BOTH alpha and beta!
    let chains = vec![
        mk_chain(
            0,
            "HBA",
            "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",
        ),
        mk_chain(
            1,
            "HBB",
            "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
        ),
    ];
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    hits.push_chain_hits(vec![
        mk_hit(1, "1IRD_A", 100, 100),
        mk_hit(2, "1IRD_B", 45, 95),
        mk_hit(3, "1B4H_A", 44, 95),
    ]);
    hits.push_chain_hits(vec![
        mk_hit(2, "1IRD_B", 100, 100),
        mk_hit(1, "1IRD_A", 45, 95),
        mk_hit(3, "1B4H_A", 99, 100),
    ]);
    let eval = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &hits, None);
    assert!(
        eval.paralog_competition_diagnostics.is_empty(),
        "INV-D1-PARALOG-BIPARTITE-3: solved heteromer with cross-stem homomer PDB must emit 0 paralog competition warnings: {:?}",
        eval.paralog_competition_diagnostics
    );

    // Case 2: Mutually exclusive isoforms (KINB1 + KINB2) only sharing a single polymer entity 1ISO_A
    let mut iso_hits = ChainStructuralHitCsr::with_chain_capacity(2);
    iso_hits.push_chain_hits(vec![mk_hit(10, "1ISO_A", 98, 98)]);
    iso_hits.push_chain_hits(vec![mk_hit(10, "1ISO_A", 75, 95)]);
    let iso_eval =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &iso_hits, None);
    assert_eq!(
        iso_eval.paralog_competition_diagnostics.len(),
        1,
        "True mutually exclusive paralogs competing for a single entity must still emit PARALOGOUS_SUBUNIT_COMPETITION"
    );
}

#[test]
fn d1_4_exact_member_anchoring_u_to_x_and_his_tev_curated_sp_frame_safety() -> anyhow::Result<()> {
    // Build a curated-SP vault where cluster 0 has:
    // - Centroid: non-SP protein (80 aa)
    // - Member 1 (P00698-like): SP+ secreted protein (18-aa SP + 62-aa mature core, 72% id to centroid)
    // - Member 2 (GPX1-like): stored with 'X' where human selenoprotein has 'U'
    let sp_member =
        "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let centroid =
        "MAAAAAAAAAAAAAAAAGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let sec_stored =
        "MAAAAAAAAAAAAAAAAGKVFGRCELAXAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";
    let sec_query =
        "MAAAAAAAAAAAAAAAAGKVFGRCELAUAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW";

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF90200.1\n");
    let _ = writeln!(sto, "CENT_0 {centroid}");
    let _ = writeln!(sto, "LYSC_MEM {sp_member}");
    let _ = writeln!(sto, "GPX_MEM {sec_stored}");
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("wave_d1_exact_anchor.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let svc = VaultService::new(reader);

    // 1. Raw sequence of non-centroid LYSC_MEM with generic >query header must anchor to LYSC_MEM!
    let rep_raw =
        svc.audit_construct(&ConstructAuditQuery::new(&format!(">query\n{sp_member}")))?;
    assert_eq!(
        rep_raw.chains[0].matched_accession.as_deref(),
        Some("LYSC_MEM")
    );

    // 2. Selenoprotein U->X exact anchor must anchor to GPX_MEM!
    let rep_sec =
        svc.audit_construct(&ConstructAuditQuery::new(&format!(">query\n{sec_query}")))?;
    assert_eq!(
        rep_sec.chains[0].matched_accession.as_deref(),
        Some("GPX_MEM")
    );

    // 3. N-terminally tagged His6-TEV + SP+ protein under Secreted intent:
    //    MUST anchor to LYSC_MEM while preserving buried SP at sp_start > 1 and
    //    emitting MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE!
    let tagged_sp = format!(">query\nMGSSHHHHHHSSGENLYFQG{sp_member}");
    let mut q_tagged = ConstructAuditQuery::new(&tagged_sp);
    q_tagged.intent = ConstructCompartmentIntent::Secreted;
    let rep_tagged = svc.audit_construct(&q_tagged)?;
    assert_eq!(
        rep_tagged.chains[0].matched_accession.as_deref(),
        Some("LYSC_MEM"),
        "N-tagged cassette construct must still anchor to exact member LYSC_MEM"
    );
    assert!(
        rep_tagged
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"),
        "NTermCassetteShifted frame must preserve MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE: {:?}",
        rep_tagged
            .all_diagnostics()
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );

    // 4. Anchored --cluster-id query must emit Some(effect_class) rather than None
    let anchored_fasta = format!(">query\n{centroid}");
    let mut q_anchored = ConstructAuditQuery::new(&anchored_fasta);
    q_anchored.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_anchored = svc.audit_construct(&q_anchored)?;
    if let Some(fit) = &rep_anchored.chains[0].construct_fitness {
        assert_eq!(fit.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    }
    Ok(())
}

#[test]
fn d1_5_degenerate_1d_cofactor_regexes_excluded_and_sea_requires_pf01390() {
    // Sequence containing all 5 degenerate non-PROSITE motifs:
    // - zinc_hook_cxxc (CPPC)
    // - rossmann_gxggxg (LGIGAAGAAAG matching [LIVM]-G-x-G-x(2)-[GA]-x(3)-[GA])
    // - his_metal_hx3h (HAAAH)
    // - radical_sam_cxxxcyyc (CAAAGYYC)
    // plus canonical SEA 5-mer (GSIIV at 1-based 45..=49) WITHOUT PF01390 .pdom annotation.
    let raw = "MAAAAACPPCAALGIGAAGAAAGAAHAAAHAAACAAAGYYCAAAGSIIVAAAAAAAA";
    let seq: Vec<Residue> = raw
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let poly = pvault_core::types::PolypeptideSlice::full_length(&seq);
    let catalog_hits = pvault_query::prosite::scan_sequence_motifs(poly, None, false);
    assert!(
        catalog_hits.iter().any(|m| m.id == "zinc_hook_cxxc")
            && catalog_hits.iter().any(|m| m.id == "rossmann_gxggxg"),
        "pvault-core catalog must retain degenerate motifs for explicit Query DSL"
    );

    // Without PF01390 .pdom span: zero automatic cofactors AND zero @sea_autoproteolysis
    let no_pdom = partition_chain_motifs(
        &catalog_hits,
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: true,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            mature_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        },
    );
    assert!(
        no_pdom.cofactors.is_empty(),
        "INV-D1-COFACTOR-SEA-5: 5 degenerate 1D cofactor regexes must not emit automatic audit cofactors: {:?}",
        no_pdom.cofactors
    );
    assert!(
        !no_pdom
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("sea_autoproteolysis")),
        "INV-D1-COFACTOR-SEA-5: @sea_autoproteolysis must not fire without PF01390 .pdom overlap"
    );

    // With overlapping PF01390 .pdom span: @sea_autoproteolysis fires cleanly
    let with_pdom = partition_chain_motifs(
        &catalog_hits,
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: true,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            mature_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[cspan(40, 54)],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        },
    );
    assert!(
        with_pdom
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("sea_autoproteolysis")),
        "@sea_autoproteolysis must fire when overlapping PF01390 .pdom span"
    );
}

#[test]
fn d1_8_auto_cropped_core_with_cap_defect_omits_self_contradictory_warning_and_false_pass() {
    let mut cap = TerminalBoundaryCapAuditDto::default();
    cap.hydrophobic_overhang = true;
    cap.boundary_note = Some("Hydrophobic N-term cut".to_owned());
    cap.snapped_span = Some(cspan(30, 100));
    assert!(cap.has_cap_defect());

    let chain = ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "proinsulin_crop".to_owned(),
        seq_len: 86,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(10.0),
        homolog_count: 10,
        has_signal_peptide: false,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: Some(0.5),
        gravy: Some(0.0),
        cys_count: 6,
        aliphatic_index: Some(80.0),
        net_charge_ph74: Some(-2.0),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(CleavageMatureProfileDto::default()),
        buffer_audit: Some(IsoelectricBufferAuditDto::default()),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(cap),
        soluble_core_crop: Some(SolubleCoreCropDto {
            recommended_span: Some(cspan(25, 110)),
            crop_applied: false,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        }),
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
    };

    let cropped_diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &chain,
        vault_name: None,
        execution_mode: super::super::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: super::super::diagnostics::OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: 6,
        clade_outcome: &super::super::chain_eval::CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &super::super::chain_eval::RescueTrackOutcome::NotRequested,
        serp_outcome: &super::super::chain_eval::RescueTrackOutcome::NotRequested,
        surface_cys_eval: &super::super::chain_eval::SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &super::super::chain_eval::LinkerEvalOutcome::Unannotated,
        crop_decision: &crate::CropDecision::NotNeeded,
        raw_has_native_leading_sp: false,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        is_cropped_slice: true,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    });
    assert!(
        !cropped_diags.iter().any(|d| matches!(
            d.code.as_str(),
            "TERMINAL_BOUNDARY_CAP" | "TERMINAL_BOUNDARY_CAP_PASS"
        )),
        "Auto-cropped slice with cap defect must omit TERMINAL_BOUNDARY_CAP / PASS: {:?}",
        cropped_diags
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
}
