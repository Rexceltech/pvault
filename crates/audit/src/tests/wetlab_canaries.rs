//! Permanent Wet-Lab Canary & Metamorphic Suite (`INV-SEAM-1` .. `INV-SEAM-7`,
//! `P0-5`, `P0-6`, `P1-4`, `P1-5`, `P2-4`, `P2-8`).

use super::super::*;
use super::fixtures::*;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    TagTerminus, TerminalTagKind,
};
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, ConstructPos1, ExperimentalResolution, Residue, StructureSource,
    TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

const LYSOZYME_SP: &str = "MRSLLILVLCFLPLAALG";
const MATURE_LYSOZYME: &str = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";
const EGFP_CORE: &str = "SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK";
const TRASTUZUMAB_SCFV: &str = concat!(
    "MEVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
    "GGGGSGGGGSGGGGS",
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
);
const BUILTIN_MBP_PREFIX: &str = concat!(
    "MKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKVNYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAATMENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQT",
    "GGGGSENLYFQG"
);

fn parse_canary_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn build_single_cluster_audit_service(
    dir: &std::path::Path,
    id: &str,
    seq: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID {id}_Fam\n{id} {seq}\n//\n");
    let vault_path = dir.join("canary.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let mut svc = VaultService::new(reader);
    if !p3d_chains.is_empty() {
        let p3d_path = dir.join("canary.p3d");
        let mut pw = StructureVaultWriter::new();
        for ch in p3d_chains {
            pw.add_chain(ch).expect("add p3d chain");
        }
        pw.finish(&p3d_path).expect("finish p3d");
        let pr = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
                .expect("p3d reader"),
        );
        svc = svc.with_structure_vault(pr);
    }
    svc
}

fn make_canary_p3d_chain(
    acc: &str,
    seq: &str,
    res_a: f32,
    offset: [f32; 3],
    cofactors: Vec<CofactorCode>,
    pocket_idx: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_canary_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    for a in &mut atoms {
        for coord in [&mut a.n, &mut a.ca, &mut a.c, &mut a.cb] {
            coord[0] += offset[0];
            coord[1] += offset[1];
            coord[2] += offset[2];
        }
    }
    let mut frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)
        .expect("nerf frame");
    frame.quality_q = vec![20u8; residues.len()];
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let span_len = u16::try_from(residues.len()).expect("span_len");
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: acc.to_owned(),
        tax_id: TaxId::new(562),
        residues,
        span: CanonicalSpan0::from_raw(0, span_len).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(res_a),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: pocket_idx,
    }
}

#[test]
fn canary_p0_5_misordered_tags_and_fusions_before_signal_peptide_vs_valid_sp_before_tag() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "LYSC", MATURE_LYSOZYME, Vec::new());

    for (label, prefix) in [
        ("MHHHHHH-SP", format!("MHHHHHH{LYSOZYME_SP}")),
        ("MGSSHHHHHHSSG-SP", format!("MGSSHHHHHHSSG{LYSOZYME_SP}")),
        ("MBP-TEV-SP", format!("{BUILTIN_MBP_PREFIX}{LYSOZYME_SP}")),
    ] {
        let fasta = format!(">{label}\n{prefix}{MATURE_LYSOZYME}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        let rep = svc.audit_construct(&q).expect("audit misordered");

        let misordered = rep
            .all_diagnostics()
            .into_iter()
            .find(|d| d.code == AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide)
            .unwrap_or_else(|| {
                panic!(
                    "{label} must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE, got: {:?}",
                    rep.all_diagnostics()
                        .iter()
                        .map(|d| (d.code, d.severity))
                        .collect::<Vec<_>>()
                )
            });
        assert_eq!(misordered.severity, ConstructDiagnosticSeverity::Warning);
        assert!(
            !rep.all_diagnostics()
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::CleavableTagDetected),
            "{label} must NOT emit contradictory CLEAVABLE_TAG_DETECTED"
        );
        let cp = rep.chains[0].cp();
        assert!(
            cp.detected_tags
                .iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide),
            "{label} detected_tags must include SignalPeptide: {:?}",
            cp.detected_tags
        );
        for i in 0..cp.detected_tags.len() {
            for j in (i + 1)..cp.detected_tags.len() {
                let a = cp.detected_tags[i].span;
                let b = cp.detected_tags[j].span;
                assert!(
                    a.end_1based() < b.start_1based() || b.end_1based() < a.start_1based(),
                    "{label} detected_tags must not overlap: {:?} vs {:?}",
                    cp.detected_tags[i],
                    cp.detected_tags[j]
                );
            }
        }
    }

    let valid_fasta = format!(">SP_HIS6_LYSC\n{LYSOZYME_SP}HHHHHH{MATURE_LYSOZYME}\n");
    let mut q_valid = ConstructAuditQuery::new(&valid_fasta);
    q_valid.intent = ConstructCompartmentIntent::Secreted;
    let rep_valid = svc.audit_construct(&q_valid).expect("audit valid sp-tag");
    assert!(
        rep_valid.all_diagnostics().iter().any(|d| {
            d.code == AuditDiagnosticCode::SignalPeptideDetected
                && d.severity == ConstructDiagnosticSeverity::Pass
        }),
        "Valid SP-His6-Lysozyme must emit SIGNAL_PEPTIDE_DETECTED Pass"
    );
    assert!(
        !rep_valid
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide),
        "Valid SP-His6-Lysozyme must NOT emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"
    );
}

#[test]
fn canary_p1_4_blocked_protease_cleavage_site_p1_prime_pro_and_negative_controls() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "GFP", EGFP_CORE, Vec::new());

    let blocked_fasta = format!(">HIS_TEV_PRO_GFP\nMGSSHHHHHHSSGENLYFQP{EGFP_CORE}\n");
    let rep_blocked = svc
        .audit_construct(&ConstructAuditQuery::new(&blocked_fasta))
        .expect("audit blocked tev");
    let cp = rep_blocked.chains[0].cp();
    assert!(
        cp.protease_site.is_none(),
        "Blocked ENLYFQ|P must NOT produce cleavable protease_site"
    );
    assert_eq!(cp.blocked_protease_sites.len(), 1);
    assert_eq!(cp.blocked_protease_sites[0].p1_prime, Residue::P);
    assert_eq!(
        cp.blocked_protease_sites[0].motif_span,
        cspan(14, 19),
        "TEV recognition core ENLYFQ must span 14..=19 (P1' Pro is pos 20)"
    );
    let diag = rep_blocked
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
        .expect("must emit BLOCKED_PROTEASE_CLEAVAGE_SITE");
    assert_eq!(diag.severity, ConstructDiagnosticSeverity::Warning);
    assert_eq!(diag.span, Some(cspan(14, 19)));
    assert!(
        diag.message.contains("position 20"),
        "Diagnostic message must report exact P1' Pro position 20 (not P2' 21): {}",
        diag.message
    );
    assert!(
        diag.remediation.as_deref().is_some_and(
            |r| r.contains("position 20") && (r.contains("P1'") || r.contains("spacer"))
        ),
        "Remediation must provide exact P1'-Pro position 20 spacer guidance: {:?}",
        diag.remediation
    );
    assert!(
        !rep_blocked
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::RetainedAffinityTagDetected),
        "Blocked cleavage must not double-warn with RETAINED_AFFINITY_TAG_DETECTED"
    );

    let cleavable_fasta = format!(">HIS_TEV_SER_GFP\nMGSSHHHHHHSSGENLYFQ{EGFP_CORE}\n");
    let rep_clear = svc
        .audit_construct(&ConstructAuditQuery::new(&cleavable_fasta))
        .expect("audit cleavable tev");
    assert!(rep_clear.chains[0].cp().protease_site.is_some());
    assert!(rep_clear.chains[0].cp().blocked_protease_sites.is_empty());
    assert!(
        !rep_clear
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
    );

    let internal_seq = format!(
        "{}IEGRP{}ENLYFQP{}",
        &EGFP_CORE[..80],
        &EGFP_CORE[80..150],
        &EGFP_CORE[150..]
    );
    let rep_internal = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">INTERNAL_CTRL\n{internal_seq}\n"
        )))
        .expect("audit internal motif control");
    assert!(
        rep_internal.chains[0]
            .cp()
            .blocked_protease_sites
            .is_empty(),
        "Internal core IEGRP/ENLYFQP must never false-fire as terminal blocked protease site"
    );
    assert!(
        !rep_internal
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
    );
}

#[test]
fn canary_p2_8_flag_tag_atomic_span_excludes_enterokinase_and_preserves_target_nterm_s() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "GFP", EGFP_CORE, Vec::new());

    let flag_fasta = format!(">FLAG_GFP\nMDYKDDDDK{EGFP_CORE}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&flag_fasta))
        .expect("audit FLAG-GFP");
    let cp = rep.chains[0].cp();
    assert!(
        cp.detected_tags.iter().any(|t| {
            t.kind == TerminalTagKind::Flag
                && t.terminus == TagTerminus::NTerm
                && t.span == cspan(2, 9)
        }),
        "FLAG must be detected as atomic span 2..=9: {:?}",
        cp.detected_tags
    );
    assert!(
        cp.protease_site.is_none(),
        "FLAG internal DDDDK must NOT fire Enterokinase cleavage: {:?}",
        cp.protease_site
    );
    assert!(
        cp.blocked_protease_sites.is_empty(),
        "FLAG internal DDDDK must NOT fire blocked Enterokinase"
    );
    assert_eq!(
        cp.target_core_span
            .expect("FLAG construct must have target_core_span")
            .start_1based(),
        10,
        "Single target N-term Ser at pos 10 must NOT be eaten as spacer: {cp:?}"
    );

    let ek_blocked_fasta = format!(">EK_PRO_GFP\nMDDDDKP{EGFP_CORE}\n");
    let rep_ek = svc
        .audit_construct(&ConstructAuditQuery::new(&ek_blocked_fasta))
        .expect("audit EK blocked");
    assert_eq!(
        rep_ek.chains[0].cp().blocked_protease_sites.len(),
        1,
        "Standalone MDDDDK|P must emit blocked Enterokinase site"
    );
    assert_eq!(
        rep_ek.chains[0].cp().blocked_protease_sites[0].motif_span,
        cspan(2, 6),
        "Enterokinase core DDDDK must span 2..=6 (P1' Pro is pos 7)"
    );
    let ek_diag = rep_ek
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
        .expect("MDDDDK|P must emit BLOCKED_PROTEASE_CLEAVAGE_SITE");
    assert!(
        ek_diag.message.contains("position 7"),
        "Enterokinase blocked message must report exact P1' Pro position 7: {}",
        ek_diag.message
    );
}

#[test]
fn canary_p1_5_missing_signal_peptide_in_secreted_info_and_cropped_sp_suppression() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "SCFV", TRASTUZUMAB_SCFV, Vec::new());

    let fasta = format!(">TRASTUZUMAB_SCFV\n{TRASTUZUMAB_SCFV}\n");
    let mut q_sec = ConstructAuditQuery::new(&fasta);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc.audit_construct(&q_sec).expect("audit scfv secreted");
    let missing_sp = rep_sec
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
        .expect("Secreted mature scFv must emit MISSING_SIGNAL_PEPTIDE_IN_SECRETED");
    assert_eq!(missing_sp.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(missing_sp.action_kind, None);

    let rep_cyto = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit scfv cytosolic");
    assert!(
        !rep_cyto
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
    );

    let mut ecto_chain = make_minimal_chain_dto(&parse_canary_res(MATURE_LYSOZYME));
    ecto_chain.has_signal_peptide = false;
    ecto_chain.signal_peptide_cleavage_pos = None;
    let clade = crate::chain_eval::CladeEvalOutcome::NoCluster;
    let pross = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let serp = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let surf = crate::chain_eval::SurfaceCysEval::Skipped;
    let linkers = crate::chain_eval::LinkerEvalOutcome::Unannotated;
    let post_diags =
        crate::diagnostics::emit_slice_diagnostics(&crate::diagnostics::AuditedSlice {
            chain: &ecto_chain,
            vault_name: None,
            execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Secreted,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
            biology: derive_test_biology_class(&ecto_chain),
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: ecto_chain.cys_count,
            clade_outcome: &clade,
            fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surf,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linkers,
            crop_decision: &CropDecision::NotNeeded,
            suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
            slice_kind: crate::diagnostics::SliceKind::CroppedCore {
                crop_span: ecto_chain
                    .soluble_core_crop
                    .as_ref()
                    .and_then(|c| c.recommended_span)
                    .unwrap_or_else(|| {
                        cspan(1, u16::try_from(ecto_chain.seq_len.max(1)).expect("u16"))
                    }),
                raw_has_native_leading_sp: true,
            },
            pyrrolysine_positions: &[],
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
            one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
        });
    assert!(
        !post_diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted),
        "Cropped slice with raw_has_native_leading_sp must suppress MISSING_SIGNAL_PEPTIDE_IN_SECRETED"
    );
}

fn build_homomer_symmetry_canary_service(
    dir: &std::path::Path,
    seq_a: &str,
    seq_b: &str,
) -> VaultService<LocalMmapStorage> {
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let amp = CofactorCode::from_ascii_const(b"AMP");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomA\nHOMA_1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID HomB\nHOMB_1 {seq_b}\n//\n"
    );
    let vault_path = dir.join("homomer.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );

    let p3d_path = dir.join("homomer.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(make_canary_p3d_chain(
        "11AS_A",
        seq_a,
        2.0,
        [0.0, 0.0, 0.0],
        vec![zn],
        vec![10, 12],
    ))
    .expect("11AS_A");
    pw.add_chain(make_canary_p3d_chain(
        "12AS_A",
        seq_a,
        1.5,
        [0.0, 5.2, 0.0],
        vec![zn, amp],
        vec![10, 12, 20],
    ))
    .expect("12AS_A");
    pw.add_chain(make_canary_p3d_chain(
        "22BB_A",
        seq_b,
        1.8,
        [12.0, 0.0, 0.0],
        vec![zn],
        vec![15],
    ))
    .expect("22BB_A");
    pw.finish(&p3d_path).expect("finish p3d");
    let pr = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(pr)
}

#[test]
fn canary_p0_6_homomer_symmetry_mixed_headers_and_hetero_fusion_separation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLCEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let mut seq_b_bytes = seq_a.as_bytes().to_vec();
    for (i, b) in seq_b_bytes.iter_mut().enumerate() {
        if i % 3 == 0 {
            *b = if *b == b'A' { b'E' } else { b'A' };
        }
    }
    let seq_b = String::from_utf8(seq_b_bytes).expect("utf8");
    let svc = build_homomer_symmetry_canary_service(tmp.path(), seq_a, &seq_b);

    let fasta_ab = format!(">11AS_A\n{seq_a}\n>12AS_A\n{seq_a}\n");
    let fasta_ba = format!(">12AS_A\n{seq_a}\n>11AS_A\n{seq_a}\n");
    let mut q_ab = ConstructAuditQuery::new(&fasta_ab);
    q_ab.include_rescue = true;
    let mut q_ba = ConstructAuditQuery::new(&fasta_ba);
    q_ba.include_rescue = true;
    let rep_ab = svc.audit_construct(&q_ab).expect("ab");
    let rep_ba = svc.audit_construct(&q_ba).expect("ba");

    assert_eq!(rep_ab.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_ab.chains[1].identical_to_chain_id, Some(1));
    assert!(rep_ab.chains[1].surface_audit.is_none());
    assert!(rep_ab.chains[1].recommended_variants.is_empty());
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ab.resolve_chain(2).expect("resolve #2").surface_audit
    );
    assert_eq!(
        rep_ab.chains[0].cofactors,
        rep_ab.resolve_chain(2).expect("resolve #2").cofactors
    );
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ba.chains[0].surface_audit
    );
    assert_eq!(rep_ab.chains[0].cofactors, rep_ba.chains[0].cofactors);
    assert_eq!(
        rep_ab.chains[0].recommended_variants.len(),
        rep_ba.chains[0].recommended_variants.len()
    );

    let fasta_a2b2 = format!(">A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n>B2\n{seq_b}\n");
    let rep_a2b2 = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_a2b2))
        .expect("a2b2");
    assert_eq!(rep_a2b2.chains[2].identical_to_chain_id, Some(1));
    assert_eq!(rep_a2b2.chains[3].identical_to_chain_id, Some(2));
    assert_eq!(
        rep_a2b2.chains[0].surface_audit,
        rep_a2b2
            .resolve_chain(3)
            .expect("resolve chain #3")
            .surface_audit
    );
    assert_eq!(
        rep_a2b2.chains[1].surface_audit,
        rep_a2b2
            .resolve_chain(4)
            .expect("resolve chain #4")
            .surface_audit
    );

    let fasta_het_fusion = format!(">MBP_A\n{BUILTIN_MBP_PREFIX}{seq_a}\n>BARE_A\n{seq_a}\n");
    let rep_hf = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_het_fusion))
        .expect("het fusion");
    assert_eq!(rep_hf.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_hf.chains[1].identical_to_chain_id, None);
    assert_ne!(rep_hf.chains[0].seq_len, rep_hf.chains[1].seq_len);
}

fn make_canary_crop_rescue_fixture() -> pvault_query::service::ConstructRescueReportDto {
    pvault_query::service::ConstructRescueReportDto {
        pross_rescue_mutations: vec![pvault_3d::ProssRescueMutationDto {
            position_1based: cpos(31),
            wt_aa: 'F',
            target_aa: 'Y',
            wt_sap_8a: 1.4,
            predicted_delta_sap_8a: -0.6,
            pssm_log2_odds: Some(1.5),
            homolog_freq_pct: Some(55),
            shannon_entropy_bits: Some(1.5),
            mpnn_ddg_log_odds: None,
        }],
        serp_patches: vec![pvault_3d::SerpPatchDto {
            span: cspan(68, 71),
            motif: "EEKK".to_owned(),
            suggested_substitutions: vec!["E68A".to_owned(), "K70A".to_owned()],
            mean_hse_up: 2.0,
            mean_sap_8a: 0.2,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: false,
        }],
        pross_rescue_source: None,
        rescue_note: None,
    }
}

#[test]
fn canary_p2_4_cropped_variant_mutations_strictly_full_expressed_1based() {
    let tail_25 = "MGSQEPGSQEPGSQEPGSQEPGSQE";
    let core_90 = "AKCDEFGHIDLMNPQESTVWYADCDEFGHIDLMNPQESTVWYEEKKDDGGSSVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGED";
    let raw = parse_canary_res(&format!("{tail_25}{core_90}"));
    assert_eq!(raw.len(), 115);

    let mut crop = pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(&raw),
    );
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(26, 115));
    crop.trimmed_n_term_residues = 25;
    crop.trimmed_c_term_residues = 0;

    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![pvault_3d::ExposedFreeCysDto {
            residue_1based: cpos(28),
            hse_up: 2,
            coord_8a: 2,
        }],
        exposed_free_cysteines_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    };
    let rescue = make_canary_crop_rescue_fixture();
    let (clade, aligned_cols) = make_unconserved_cys_clade(&raw);
    let crop_decision = crate::crop_3d::resolve_intent_crop_decision(
        &crop,
        ConstructCompartmentIntent::Cytosolic,
        None,
        None,
    );
    let panel = crate::variants::synthesize_variant_panel_with_context(
        &crate::variants::VariantSynthesisContext {
            header: "CROP_CANARY",
            raw_residues: &raw,
            raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            intent: ConstructCompartmentIntent::Cytosolic,
            soluble_core_crop: &crop,
            surface_audit: Some(&surf),
            construct_rescue: Some(&rescue),
            clade_profile: Some(&clade),
            aligned_query_cols: Some(&aligned_cols),
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
            include_mutagenic_rescue: true,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            authoritative_baseline_verdict: None,
            cleaved_mature_span: None,
            crop_decision: &crop_decision,
        },
    );

    for vid in ["cys_scrubbed", "pross_conservative", "serp_crystallography"] {
        let var = panel
            .iter()
            .find(|v| v.variant_id == vid)
            .unwrap_or_else(|| panic!("expected {vid} variant"));
        assert_eq!(var.crop_span, cspan(26, 115));
        assert!(!var.mutations_applied.is_empty());
        for m in &var.mutations_applied {
            let p = usize::from(m.expressed_pos.get());
            assert!(
                (26..=115).contains(&p),
                "{vid} mutation {m} must use full expressed 1-based coords in 26..=115"
            );
            assert_eq!(
                raw[p - 1],
                m.wt,
                "{vid} mutation {m} wt must match raw_residues[{}]",
                p - 1
            );
            let local_idx = p - 26;
            assert_eq!(
                var.sequence
                    .as_deref()
                    .expect("variant sequence")
                    .as_bytes()[local_idx],
                m.alt.to_ascii_upper(),
                "{vid} mutation {m} alt must match cropped sequence[{local_idx}]"
            );
        }
    }
}

#[test]
fn canary_wire_adt_types_and_complex_chain_ids() {
    let diag = ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Warning,
        category: ConstructDiagnosticCategory::BufferAndIsoelectric,
        chain_id: None,
        chain_ids: vec![1, 3],
        chain_header: None,
        span: Some(cspan(1, 50)),
        code: AuditDiagnosticCode::ComplexBufferPhConflict,
        message: "Buffer conflict".to_owned(),
        remediation: Some("Use pH 8.5".to_owned()),
        action_kind: Some(DiagnosticActionKind::CropCore),
        action_payload: Some("1:50".to_owned()),
        posterior_probability: None,
        evidence_terms: Vec::new(),
    };
    assert_eq!(diag.code.as_str(), "COMPLEX_BUFFER_PH_CONFLICT");
    assert_eq!(
        diag.action_kind.map(DiagnosticActionKind::as_str),
        Some("crop_core")
    );
    assert_eq!(diag.chain_ids, vec![1, 3]);

    let mut_dto = VariantMutationDto {
        expressed_pos: ConstructPos1::new(42).expect("42"),
        wt: Residue::C,
        alt: Residue::S,
    };
    assert_eq!(mut_dto.to_string(), "C42S");
    assert_eq!(mut_dto.to_hgvs_short(), "C42S");
}

fn make_test_template_hit(
    acc: &str,
    cov_q: u8,
    pct_id: u8,
    aln_len: u32,
    bit_score: f32,
    tm: f32,
    span_len: u16,
) -> pvault_storage::p3d::P3dStructuralSearchHitDto {
    use pvault_core::types::{ConstructSpan1, ModelAtomSpan1};
    let end_u16 = u16::try_from(aln_len.max(1)).expect("aln_len");
    pvault_storage::p3d::P3dStructuralSearchHitDto {
        chain_id: 1,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: Some(9606),
        span_len,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: "CC0-1.0".to_owned(),
        alignment_score: 50,
        bit_score,
        e_value: 1e-3,
        pct_id_1d: pct_id,
        pct_id_3di: 20,
        cov_query: cov_q,
        cov_target: 10,
        query_span: ConstructSpan1::from_raw_1based(1, end_u16).expect("qspan"),
        target_span: ModelAtomSpan1::from_raw_1based(1, end_u16).expect("tspan"),
        aln_len,
        matches_1d: 10,
        mismatches_1d: 10,
        gap_opens: 0,
        cigar: String::new(),
        tm_score: tm,
        superposed_rmsd_angstroms: Some(3.5),
        lddt: Some(0.5),
        fold_similarity_class: "homologous".to_owned(),
    }
}

#[test]
fn canary_p0_1_template_bit_score_floor_and_no_spurious_multimer_cocomplex() {
    use pvault_query::service::colabfold::{min_template_hit_bit_score, passes_template_hit_gate};

    // Spurious 6XRE-like local alignment (25% cov, 18% id, 35 aa, bit_score 18.0 << b_min) MUST FAIL.
    let spurious_6xre = make_test_template_hit("6XRE_A", 25, 18, 35, 18.0, 0.22, 1467);
    assert!(min_template_hit_bit_score(&spurious_6xre) >= 30.0);
    assert!(
        !passes_template_hit_gate(&spurious_6xre),
        "P0-1: random local alignment against giant complex must be rejected by bit_score floor"
    );

    // Genuine remote homolog (45% cov, 22% id, 90 aa, bit_score 52.0 >= b_min) MUST PASS.
    let remote_homolog = make_test_template_hit("1N8Z_A", 45, 22, 90, 52.0, 0.62, 214);
    assert!(
        passes_template_hit_gate(&remote_homolog),
        "P0-1: genuine remote homolog must pass bit_score floor"
    );

    // Short solved PDB peptide (18 aa, 85% id, 90% cov, bit_score 34.0) MUST PASS short branch.
    let short_peptide = make_test_template_hit("1INS_A", 90, 85, 18, 34.0, 0.70, 21);
    assert!(
        passes_template_hit_gate(&short_peptide),
        "P0-1: solved 18-aa peptide must pass high-id short peptide branch"
    );

    // 2. Metamorphic multimer check: adding unrelated chains (GFP + SYUA-like) alongside a
    //    disordered P53-like chain must NOT hallucinate a shared co-complex or suppress P53 warnings.
    let p53_like = format!(
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP{}",
        "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
    );
    let syua_like = "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA";
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "GFP", EGFP_CORE, Vec::new());

    let mono_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P53\n{p53_like}\n")))
        .expect("mono p53");
    let multi_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">P53\n{p53_like}\n>GFP\n{EGFP_CORE}\n>SYUA\n{syua_like}\n"
        )))
        .expect("multi unrelated");
    assert!(
        multi_rep.shared_pdb_assemblies.is_empty(),
        "P0-1: unrelated P53+GFP+SYUA must never hallucinate a shared co-complex"
    );
    let mono_p53_codes: std::collections::BTreeSet<AuditDiagnosticCode> = mono_rep
        .all_diagnostics()
        .into_iter()
        .filter(|d| {
            d.chain_id == Some(1)
                && matches!(
                    d.severity,
                    ConstructDiagnosticSeverity::Warning | ConstructDiagnosticSeverity::Error
                )
        })
        .map(|d| d.code)
        .collect();
    let multi_p53_codes: std::collections::BTreeSet<AuditDiagnosticCode> = multi_rep
        .all_diagnostics()
        .into_iter()
        .filter(|d| {
            d.chain_id == Some(1)
                && matches!(
                    d.severity,
                    ConstructDiagnosticSeverity::Warning | ConstructDiagnosticSeverity::Error
                )
        })
        .map(|d| d.code)
        .collect();
    for code in &mono_p53_codes {
        assert!(
            multi_p53_codes.contains(code),
            "P0-1 metamorphic violation: adding unrelated GFP+SYUA suppressed P53 warning {code:?}"
        );
    }
}

#[test]
fn canary_p0_2_and_p1_2_fitness_lockstep_and_wt_conservative_demotion() {
    use pvault_core::epistasis::MutationalEffectClass;
    use std::fmt::Write as _;

    let wt_base = "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ";
    assert_eq!(wt_base.as_bytes()[9], b'H');
    assert_eq!(wt_base.as_bytes()[10], b'V');
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID Cah2Fam\n#=GF AC PF99018.1\n");
    let alts = *b"AEKDSTQNRG";
    // Member 0 is exact WT centroid; members 1..=59 diversify ~30% of non-active-site positions
    // so effective depth Neff >= 50 (H_smooth <= 0.25 bits, matching real CAH2 Neff ~ 50) while
    // keeping col 10 (H) and col 11 (V) 100% conserved.
    let _ = writeln!(sto, "CAH2_00 {wt_base}");
    for i in 1..60 {
        let mut seq = wt_base.as_bytes().to_vec();
        for k in 0..18 {
            let pos = 18 + ((i * 11 + k * 5 + (i / 3) * 3) % (wt_base.len() - 18));
            seq[pos] = alts[(i * 3 + k * 7) % alts.len()];
        }
        let s = String::from_utf8(seq).expect("utf8");
        let _ = writeln!(sto, "CAH2_{i:02} {s}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("cah2.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. P0-2: Active-site knockout H10A with EXPLICIT cluster_id pinned MUST stay Destabilizing
    //    and emit EVOLUTIONARY_FITNESS_DESTABILIZING with "Parent-anchored" wording.
    let mut h10a = wt_base.as_bytes().to_vec();
    h10a[9] = b'A';
    let h10a_fasta = format!(">CAH2_H10A\n{}\n", String::from_utf8(h10a).expect("utf8"));
    let mut q_anchored = ConstructAuditQuery::new(&h10a_fasta);
    q_anchored.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        pvault_core::types::ClusterId::ZERO,
    ));
    let rep_anchored = svc.audit_construct(&q_anchored).expect("anchored H10A");
    assert_eq!(
        rep_anchored.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Destabilizing),
        "P0-2: pinned cluster_id on H=0.00 knockout must lockstep effect_class to Destabilizing"
    );
    let fit_diag = rep_anchored
        .all_diagnostics().into_iter().find(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing)
        .expect(
            "P0-2: pinned cluster_id on H=0.00 knockout must emit EVOLUTIONARY_FITNESS_DESTABILIZING",
        );
    assert!(
        fit_diag.message.contains("Parent-anchored"),
        "Anchored fitness diagnostic should state Parent-anchored: {}",
        fit_diag.message
    );

    // 2. P1-2: Unanchored conservative WT substitution V11M (BLOSUM62(V, M) = +1 > 0) must emit
    //    CONSERVED_CLADE_DIVERGENCE_INFO (Info), NEVER CONSERVED_COLUMN_VIOLATION (Warning).
    let mut v11m = wt_base.as_bytes().to_vec();
    v11m[10] = b'M';
    let v11m_fasta = format!(">WT_V11M\n{}\n", String::from_utf8(v11m).expect("utf8"));
    let rep_cons = svc
        .audit_construct(&ConstructAuditQuery::new(&v11m_fasta))
        .expect("unanchored V11M");
    assert!(
        !rep_cons
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ConservedColumnViolation),
        "P1-2: unanchored conservative BLOSUM62>0 substitution V11M must NOT emit Warning CONSERVED_COLUMN_VIOLATION"
    );
    assert!(
        rep_cons.all_diagnostics().iter().any(|d| {
            d.code == AuditDiagnosticCode::ConservedCladeDivergenceInfo
                && d.severity == ConstructDiagnosticSeverity::Info
        }),
        "P1-2: unanchored conservative substitution should emit Info CONSERVED_CLADE_DIVERGENCE_INFO"
    );
}

fn build_clade_only_diagnostics(
    chain: &ChainViabilityDto,
    clade_outcome: &crate::chain_eval::CladeEvalOutcome,
    fitness_outcome: &crate::chain_eval::FitnessEvalOutcome,
) -> Vec<ConstructDiagnosticItemDto> {
    crate::diagnostics::emit_slice_diagnostics(&crate::diagnostics::AuditedSlice {
        chain,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome,
        fitness_outcome,
        pross_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        serp_outcome: &crate::chain_eval::RescueTrackOutcome::NotRequested,
        surface_cys_eval: &crate::chain_eval::SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &crate::chain_eval::LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

fn make_test_ultra_violation(
    pos1: u16,
    conserved: &str,
    actual: &str,
    h: f32,
    in_cofactor: bool,
) -> ConstructColumnViolationDto {
    ConstructColumnViolationDto {
        centroid_col_1based: pvault_core::types::CentroidCol1::new(pos1).expect("col1"),
        conserved_residue: conserved.to_owned(),
        shannon_entropy_bits: h,
        clade_occupancy: 0.98,
        in_cofactor_contact: in_cofactor,
        defect_kind: ConstructDefectKind::Substituted,
        query_pos_1based: Some(cpos(pos1)),
        actual_residue: Some(actual.to_owned()),
        severity_tier: pvault_query::reader::ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    }
}

#[test]
fn canary_p0_2_and_p2_1_entropy_sort_and_reference_anchor_prose() {
    use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};

    let wt_base = "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ";
    let chain = make_minimal_chain_dto(&parse_canary_res(wt_base));
    let v_high_h = make_test_ultra_violation(5, "V", "I", 0.81, false);
    let v_zero_h = make_test_ultra_violation(10, "H", "A", 0.0, true);
    let clade = crate::chain_eval::CladeEvalOutcome::Audited {
        violations: vec![v_high_h, v_zero_h],
        cluster_homologs: 20,
        aligned_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 95.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let clade_fitness = crate::chain_eval::FitnessEvalOutcome::AbstainedLowCoverage {
        aligned_cov_pct: 60.8,
        reference: crate::chain_eval::ReferenceAnchor::MatchedClusterMember {
            member_acc: Some("UniRef100_P04637".to_owned()),
            centroid_acc: Some("UniRef100_Q99999".to_owned()),
            explicit_cluster: false,
        },
    };
    let diags = build_clade_only_diagnostics(&chain, &clade, &clade_fitness);
    let ultra = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::UltraconservedViolation)
        .expect("ultraconserved diagnostic");
    assert_eq!(
        ultra.span,
        Some(cspan(10, 10)),
        "P0-2: H=0.00 active-site violation A10 must be the primary span (not H=0.81 I5)"
    );
    assert!(
        ultra.message.contains("A10 != consensus 'H'")
            && ultra.message.contains("H = 0.00 bits")
            && ultra.message.contains("(+1 more)"),
        "P0-2: H=0.00 active-site violation A10!=H must lead ahead of H=0.81 I5!=V: {}",
        ultra.message
    );
    let cov_diag = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
        .expect("low coverage skipped diagnostic");
    assert!(
        cov_diag
            .message
            .contains("cluster centroid 'UniRef100_Q99999' (matched member 'UniRef100_P04637')")
            && !cov_diag
                .message
                .contains("cluster centroid 'UniRef100_P04637'"),
        "P2-1: MatchedClusterMember must never be mislabeled as cluster centroid: {}",
        cov_diag.message
    );

    let unanchored_clade = crate::chain_eval::CladeEvalOutcome::Audited {
        violations: Vec::new(),
        cluster_homologs: 20,
        aligned_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 98.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let unanchored_fitness = crate::chain_eval::FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: -4.2,
            delta_e_epistatic: 0.0,
            delta_e_total: -4.2,
            effect_class: Some(MutationalEffectClass::Destabilizing),
            reference_accession: Some("CAH2_00".to_owned()),
            reference_pct_id: 98.0,
            mpnn_3d_delta_e: None,
            fitness_source: None,
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("CAH2_00".to_owned()),
        },
    );
    let unanchored_diags =
        build_clade_only_diagnostics(&chain, &unanchored_clade, &unanchored_fitness);
    let unanch_fit = unanchored_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing)
        .expect("unanchored fitness destabilizing");
    assert!(
        !unanch_fit.message.contains("Parent-anchored"),
        "P0-2: unanchored fitness diagnostic must NOT say 'Parent-anchored': {}",
        unanch_fit.message
    );
}

fn build_chimeric_p3d_canary_service(
    dir: &std::path::Path,
    query_60: &str,
) -> VaultService<LocalMmapStorage> {
    use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment};

    let fusion_40 = "AEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAA";
    let chimeric_100 = format!("{query_60}{fusion_40}");
    let residues_100 = parse_canary_res(&chimeric_100);
    let angles = vec![(-1.047f32, -0.785f32, core::f32::consts::PI); residues_100.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues_100, &angles);
    let mut frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues_100, &atoms, None)
            .expect("nerf");
    frame.quality_q = vec![20u8; residues_100.len()];
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);

    let raw_chain = P3dChainInput {
        accession: "6HUT_A".to_owned(),
        secondary_accession: Some("P42212".to_owned()),
        description: "Chimeric GFP-cytochrome fusion".to_owned(),
        tax_id: TaxId::new(6100),
        residues: residues_100,
        span: CanonicalSpan0::from_raw(0, 100).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: vec![CofactorCode::from_ascii_const(b"HEM")],
        cofactor_contact_positions: vec![72, 73, 74, 75, 76, 77],
    };
    let prepared = StructureVaultWriter::prepare_chain_input(raw_chain)
        .expect("prepare chimeric")
        .with_ref_segments(vec![
            RawRefSeqSegment {
                ref_accession: RawRefSeqSegment::encode_ref_accession("P42212").expect("P42212"),
                chain_atom_start: 0,
                chain_atom_end: 60,
                ref_start_1based: 1,
                ref_end_1based: 60,
                flags: REF_SEG_FLAG_PRIMARY_ACC,
                reserved: [0; 7],
            },
            RawRefSeqSegment {
                ref_accession: RawRefSeqSegment::encode_ref_accession("P99999").expect("P99999"),
                chain_atom_start: 60,
                chain_atom_end: 100,
                ref_start_1based: 1,
                ref_end_1based: 40,
                flags: 0,
                reserved: [0; 7],
            },
        ]);
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GfpChim\nP42212 {query_60}\n//\n");
    let vault_path = dir.join("chim.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&vault_path).expect("finish vault");
    let vr = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_path = dir.join("chim.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_prepared_chain(prepared).expect("add prepared");
    pw.finish(&p3d_path).expect("finish p3d");
    let pr = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(vr).with_structure_vault(pr)
}

#[test]
fn canary_p1_1_and_p1_3_chimeric_pv3dref1_cofactor_and_terminus_cap_isolation() {
    // 60-aa hydrophilic-capped protein (no 1D hydrophobic stub at N/C) fused in 6HUT_A to a
    // 40-aa heterologous alpha-helix carrying HEM.
    let query_60 = "MDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTGGEDGS";
    assert_eq!(query_60.len(), 60);
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_chimeric_p3d_canary_service(tmp.path(), query_60);

    // 1. Full-length query matching P42212 (0..60):
    //    - P1-1: MUST NOT inherit HEM from heterologous fusion segment P99999.
    //    - P1-3: MUST NOT emit false TERMINAL_BOUNDARY_CAP for the heterologous C-term fusion helix.
    let rep_full = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">WT_GFP60\n{query_60}\n"
        )))
        .expect("audit full query");
    assert!(
        !rep_full.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("HEM") || c.label.to_ascii_lowercase().contains("heme")),
        "P1-1: chimeric PV3DREF1 scoping must exclude HEM from heterologous partner segment: {:?}",
        rep_full.chains[0].cofactors
    );
    assert!(
        !rep_full
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCap),
        "P1-3: chimeric fusion overhang helix must suppress false TERMINAL_BOUNDARY_CAP: {:?}",
        rep_full
            .all_diagnostics()
            .iter()
            .map(|d| (d.code, &d.message))
            .collect::<Vec<_>>()
    );

    // 2. Genuine intra-domain truncation of P42212 (0..45, cutting inside the same ref_accession helix):
    //    - P1-3: MUST STILL emit TERMINAL_BOUNDARY_CAP!
    let trunc_45 = &query_60[..45];
    let rep_trunc = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">TRUNC_GFP45\n{trunc_45}\n"
        )))
        .expect("audit truncated query");
    assert!(
        rep_trunc
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCap),
        "P1-3: genuine intra-domain helix truncation inside P42212 must still fire TERMINAL_BOUNDARY_CAP"
    );
}

#[test]
fn canary_p1_1_gtp_requires_pocket_localized_gtpase_motif_not_spcas9_like_pocket() {
    let gtp = CofactorCode::from_ascii_const(b"GTP");

    // 1. SpCas9-like non-GTPase sequence (no Walker-A, Tubulin, or G4 motif near pocket 15..=22):
    let non_gtpase_seq = "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLFDSGETAEATRLKRTARRRYTRRKNRICYLQEIFSNEM";
    let tmp1 = tempfile::tempdir().expect("tmp1");
    let svc_non = build_single_cluster_audit_service(
        tmp1.path(),
        "CAS9",
        non_gtpase_seq,
        vec![make_canary_p3d_chain(
            "4OO8_A",
            non_gtpase_seq,
            2.0,
            [0.0, 0.0, 0.0],
            vec![gtp],
            vec![15, 16, 17, 18, 19, 20],
        )],
    );
    let rep_non = svc_non
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">SPCAS9_LIKE\n{non_gtpase_seq}\n"
        )))
        .expect("audit non-gtpase");
    assert!(
        !rep_non.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("GTP")),
        "P1-1: non-GTPase pocket lacking Walker-A/Tubulin/G4 motif must NOT inherit GTP: {:?}",
        rep_non.chains[0].cofactors
    );

    // 2. Canonical Ras-like GTPase carrying PROSITE PS00017 Walker-A `GAGGVGKS` at 0-based 9..17
    //    overlapping the 3D pocket contacts at 10..=16:
    let gtpase_seq = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSF";
    let tmp2 = tempfile::tempdir().expect("tmp2");
    let svc_gtp = build_single_cluster_audit_service(
        tmp2.path(),
        "HRAS",
        gtpase_seq,
        vec![make_canary_p3d_chain(
            "5P21_A",
            gtpase_seq,
            1.5,
            [0.0, 0.0, 0.0],
            vec![gtp],
            vec![10, 11, 12, 13, 14, 15, 16],
        )],
    );
    let rep_gtp = svc_gtp
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">HRAS_WT\n{gtpase_seq}\n"
        )))
        .expect("audit gtpase");
    assert!(
        rep_gtp.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("GTP")),
        "P1-1: canonical Walker-A GTPase pocket MUST retain GTP: {:?}",
        rep_gtp.chains[0].cofactors
    );
}

#[test]
fn canary_p1_6_p2_2_p2_6_p2_7_m_dna_putative_pocket_synthetic_linker_and_ultra_short_peptide() {
    use pvault_core::biophysics::{
        CoreAnchorKind, ProtectedCoreAnchor, compute_soluble_core_crop_with_anchors,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_single_cluster_audit_service(tmp.path(), "GFP", EGFP_CORE, Vec::new());

    // 1. P1-6: M-prefixed 48-bp DNA must emit NUCLEOTIDE_LIKE_SEQUENCE Error and short-circuit.
    let m_dna = "MATGCGTACGTACGTTAGCTAGCTAGCATGCGTACGTACGTTAGCTAG";
    let rep_dna = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">M_DNA\n{m_dna}\n")))
        .expect("audit M-DNA");
    assert!(
        rep_dna
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::NucleotideLikeSequence
                && d.severity == ConstructDiagnosticSeverity::Error),
        "P1-6: M-prefixed DNA must emit NUCLEOTIDE_LIKE_SEQUENCE Error"
    );

    // 2. P2-2: Both PutativePocketAnchor AND MetalCluster on an untagged, uncropped construct
    //    (`crop_applied == false`) must NOT emit "Retained intact structural metal-coordination core".
    let raw_gfp = parse_canary_res(EGFP_CORE);
    let seq_len_u16 = u16::try_from(raw_gfp.len()).expect("len");
    let putative_anchor = ProtectedCoreAnchor::putative_pocket(10, 40, seq_len_u16);
    assert_eq!(putative_anchor.kind, CoreAnchorKind::PutativePocketAnchor);
    for anchor in [
        putative_anchor,
        ProtectedCoreAnchor::metal_cluster(10, 40, seq_len_u16),
    ] {
        let crop = compute_soluble_core_crop_with_anchors(
            pvault_core::types::PolypeptideSlice::full_length(&raw_gfp),
            &[anchor],
        );
        assert!(!crop.crop_applied);
        assert!(
            !crop
                .rationale
                .iter()
                .any(|r| r.contains("structural metal-coordination core")),
            "P2-2: uncropped {:?} anchor must NOT emit verified metal-coordination rationale: {:?}",
            anchor.kind,
            crop.rationale
        );
    }

    // 3. P2-6: Pure synthetic linker M(GGGGS)x20 with 0 domains must emit INTER_DOMAIN_LINKER_SKIPPED
    //    and NEVER INTER_DOMAIN_LINKER_LIABILITY.
    let pure_linker = format!("M{}", "GGGGS".repeat(20));
    let rep_linker = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">PURE_LINKER\n{pure_linker}\n"
        )))
        .expect("audit pure linker");
    assert!(
        !rep_linker
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::InterDomainLinkerLiability),
        "P2-6: pure M(GGGGS)x20 linker must NOT emit INTER_DOMAIN_LINKER_LIABILITY"
    );
    assert!(
        rep_linker
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::InterDomainLinkerSkipped),
        "P2-6: pure M(GGGGS)x20 linker must emit INTER_DOMAIN_LINKER_SKIPPED"
    );

    // 4. P2-7: Ultra-short 7-aa peptide emits TOO_SHORT_PEPTIDE (Warning) & short-circuits;
    //    precedence: AmbiguousResidueSequence > TooShortPeptide.
    let rep_short = svc
        .audit_construct(&ConstructAuditQuery::new(">PEPTIDE7\nMDYKDDD\n"))
        .expect("audit 7-aa peptide");
    let short_diag = rep_short
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::TooShortPeptide)
        .expect("P2-7: 7-aa peptide must emit TOO_SHORT_PEPTIDE");
    assert_eq!(short_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        !rep_short
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TmInCytosolic
                || d.code == AuditDiagnosticCode::BufferSolubilityPh74Pass),
        "P2-7: ultra-short peptide must short-circuit globular buffer/topology diagnostics"
    );

    let rep_ambig_short = svc
        .audit_construct(&ConstructAuditQuery::new(">AMBIG7\nXXXXXXX\n"))
        .expect("audit 7-aa ambiguous");
    assert!(
        rep_ambig_short
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::AmbiguousResidueSequence),
        "P2-7 precedence: XXXXXXX must emit AMBIGUOUS_RESIDUE_SEQUENCE"
    );
    assert!(
        !rep_ambig_short
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TooShortPeptide),
        "P2-7 precedence: AmbiguousResidueSequence must supersede TooShortPeptide"
    );
}
