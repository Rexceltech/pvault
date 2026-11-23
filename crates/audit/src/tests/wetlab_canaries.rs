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
            .diagnostics
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide)
            .unwrap_or_else(|| {
                panic!(
                    "{label} must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE, got: {:?}",
                    rep.diagnostics
                        .iter()
                        .map(|d| (d.code, d.severity))
                        .collect::<Vec<_>>()
                )
            });
        assert_eq!(misordered.severity, ConstructDiagnosticSeverity::Warning);
        assert!(
            !rep.diagnostics
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::CleavableTagDetected),
            "{label} must NOT emit contradictory CLEAVABLE_TAG_DETECTED"
        );
        let cp = &rep.chains[0].cleavage_profile;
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
        rep_valid.diagnostics.iter().any(|d| {
            d.code == AuditDiagnosticCode::SignalPeptideDetected
                && d.severity == ConstructDiagnosticSeverity::Pass
        }),
        "Valid SP-His6-Lysozyme must emit SIGNAL_PEPTIDE_DETECTED Pass"
    );
    assert!(
        !rep_valid
            .diagnostics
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
    let cp = &rep_blocked.chains[0].cleavage_profile;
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
        .diagnostics
        .iter()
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
            .diagnostics
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::RetainedAffinityTagDetected),
        "Blocked cleavage must not double-warn with RETAINED_AFFINITY_TAG_DETECTED"
    );

    let cleavable_fasta = format!(">HIS_TEV_SER_GFP\nMGSSHHHHHHSSGENLYFQ{EGFP_CORE}\n");
    let rep_clear = svc
        .audit_construct(&ConstructAuditQuery::new(&cleavable_fasta))
        .expect("audit cleavable tev");
    assert!(rep_clear.chains[0].cleavage_profile.protease_site.is_some());
    assert!(
        rep_clear.chains[0]
            .cleavage_profile
            .blocked_protease_sites
            .is_empty()
    );
    assert!(
        !rep_clear
            .diagnostics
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
            .cleavage_profile
            .blocked_protease_sites
            .is_empty(),
        "Internal core IEGRP/ENLYFQP must never false-fire as terminal blocked protease site"
    );
    assert!(
        !rep_internal
            .diagnostics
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
    let cp = &rep.chains[0].cleavage_profile;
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
        rep_ek.chains[0]
            .cleavage_profile
            .blocked_protease_sites
            .len(),
        1,
        "Standalone MDDDDK|P must emit blocked Enterokinase site"
    );
    assert_eq!(
        rep_ek.chains[0].cleavage_profile.blocked_protease_sites[0].motif_span,
        cspan(2, 6),
        "Enterokinase core DDDDK must span 2..=6 (P1' Pro is pos 7)"
    );
    let ek_diag = rep_ek
        .diagnostics
        .iter()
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
        .diagnostics
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
        .expect("Secreted mature scFv must emit MISSING_SIGNAL_PEPTIDE_IN_SECRETED");
    assert_eq!(missing_sp.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(missing_sp.action_kind, None);

    let rep_cyto = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit scfv cytosolic");
    assert!(
        !rep_cyto
            .diagnostics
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
    let post_diags = crate::diagnostics::build_single_chain_diagnostics(
        &crate::diagnostics::ChainDiagnosticsInput {
            chain: &ecto_chain,
            vault_name: None,
            execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            intent: ConstructCompartmentIntent::Secreted,
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
            biology: derive_test_biology_class(&ecto_chain),
            liability_motifs: &[],
            nglyc_spans: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: ecto_chain.cys_count,
            clade_outcome: &clade,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surf,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linkers,
            crop_decision: &CropDecision::NotNeeded,
            raw_has_native_leading_sp: true,
            is_cropped_slice: true,
            one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
        },
    );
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
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ab.chains[1].surface_audit
    );
    assert_eq!(rep_ab.chains[0].cofactors, rep_ab.chains[1].cofactors);
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ba.chains[0].surface_audit
    );
    assert_eq!(rep_ab.chains[0].cofactors, rep_ba.chains[0].cofactors);
    assert_eq!(
        rep_ab.chains[0].recommended_variants.len(),
        rep_ab.chains[1].recommended_variants.len()
    );
    for (v0, v1) in rep_ab.chains[0]
        .recommended_variants
        .iter()
        .zip(&rep_ab.chains[1].recommended_variants)
    {
        assert_eq!(v0.variant_id, v1.variant_id);
        assert_eq!(v0.sequence, v1.sequence);
        assert_eq!(v0.mutations_applied, v1.mutations_applied);
        assert!(
            v1.fasta_snippet.starts_with(">12AS_A|"),
            "Copy FASTA snippet header must be restamped to copy header: {}",
            v1.fasta_snippet
        );
    }

    let fasta_a2b2 = format!(">A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n>B2\n{seq_b}\n");
    let rep_a2b2 = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_a2b2))
        .expect("a2b2");
    assert_eq!(
        rep_a2b2.chains[0].surface_audit,
        rep_a2b2.chains[2].surface_audit
    );
    assert_eq!(
        rep_a2b2.chains[1].surface_audit,
        rep_a2b2.chains[3].surface_audit
    );
    assert_eq!(rep_a2b2.chains[2].identical_to_chain_id, Some(1));
    assert_eq!(rep_a2b2.chains[3].identical_to_chain_id, Some(2));

    let fasta_het_fusion = format!(">MBP_A\n{BUILTIN_MBP_PREFIX}{seq_a}\n>BARE_A\n{seq_a}\n");
    let rep_hf = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_het_fusion))
        .expect("het fusion");
    assert_eq!(rep_hf.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_hf.chains[1].identical_to_chain_id, None);
    assert_ne!(rep_hf.chains[0].seq_len, rep_hf.chains[1].seq_len);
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
    let rescue = pvault_query::service::ConstructRescueReportDto {
        n_degron_audit: pvault_core::biophysics::evaluate_n_degron_audit(&raw),
        pross_rescue_mutations: vec![pvault_3d::ProssRescueMutationDto {
            position_1based: cpos(31),
            wt_aa: 'F',
            target_aa: 'Y',
            wt_sap_8a: 1.4,
            predicted_delta_sap_8a: -0.6,
            pssm_log2_odds: 1.5,
            homolog_freq_pct: 55,
            shannon_entropy_bits: 1.5,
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
        rescue_note: None,
    };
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
                var.sequence.as_bytes()[local_idx],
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
