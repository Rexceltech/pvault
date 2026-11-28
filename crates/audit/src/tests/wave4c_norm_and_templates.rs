//! Wave 4C verification suite (`audit-wave4c-norm-templates`):
//! 1. Unified pre-search tag & protease normalization (`INV-W4C-CARGO-NORM-1`) — GFP 6-variant
//!    cargo-invariance, native `SYUA_HUMAN` `EPEA` preservation, and mixed-tag SP permutation
//!    invariance.
//! 2. Cold modal batch seeding, parent-relative `top_defect` re-anchoring (substitutions,
//!    deletions, piecewise $p=0$ vs $p>0$ insertions), & `BATCH_HETEROGENEOUS_FAMILIES_WARN`
//!    (`INV-W4C-BATCH-PARENT-DEFECT-2`).
//! 3. Unified `ResolvedTemplateCatalog` sharing `surface_audit` and `shared_pdb_assemblies`
//!    novelty for monomers (`2SRC`) & multimers (`1N8Z`, permutation-invariant) plus
//!    `ChainSurfaceAuditDto.template_coverage_pct` (`INV-W4C-TEMPLATE-CATALOG-3`).
//! 4. Wootton & Federhen (1993) Shannon entropy poly-`ALA` cryo-EM guard (`INV-W4C-POLYALA-ENTROPY-4`).

use super::super::chain_eval::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    shannon_sequence_entropy_bits,
};
use super::super::*;
use super::fixtures::{build_wave6_p3d_vault_chain, synthesize_compact_globular_backbone};
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::ConstructDiagnosticSeverity;
use pvault_core::epistasis::BatchRankingMode;
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, ConstructSpan1, ExperimentalResolution, ModelAtomSpan1, Residue,
    StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dStructuralSearchHitDto, StructureVaultReader,
    StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

/// *S. cerevisiae* Smt3 / SUMO (`Q12306`, 98 aa).
const CANONICAL_SUMO: &str = "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";

/// Canonical WT/eGFP sequence (239 aa; `Y67` 1-based / index 66 is chromophore Tyr).
const CANONICAL_GFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

/// Human alpha-synuclein (`SYUA_HUMAN`, 140 aa, native conserved C-terminal `EPEA`).
const SYUA_HUMAN_WT: &str = concat!(
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQK",
    "TVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
);

/// Winter flounder Type I antifreeze protein (`P04002`, Ala-rich natural helix, `H > 2.0` bits).
const P04002_ANTIFREEZE: &str =
    "MALSLFTVGQLIFLFWTMRITEASPDPAAKAAPAAAAAPAAAAPAAAAPAAAATAAAATAAAATAAAATAAAATAAAKAA";

/// Synthetic 71-aa unrelated fusion C-terminal tail used to test fusion-trap seeding and overhang re-anchoring.
const FUSION_TRAP_CTAIL_71: &str =
    "MRTVKLDQPHWFYCASMNPQWERTYASDFGHKLMNLKHGFDSAYTREWQPGHIKLMNPQRSTVWYACDEFG";

/// Distinct unrelated 120-aa protein families for heterogeneous batch & multimer fixtures.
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

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn mutate_ascii(base: &str, muts: &[(usize, u8)]) -> String {
    let mut b = base.as_bytes().to_vec();
    for &(pos0, aa) in muts {
        b[pos0] = aa;
    }
    String::from_utf8(b).expect("ascii")
}

fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    use std::fmt::Write as _;
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base_bytes = centroid_seq.as_bytes();
    for row in 1..=16usize {
        let mut s = base_bytes.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 7) % 19 == 0 {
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

fn build_service_with_sto_and_p3d(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("wave4c.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave4c.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

fn make_experimental_p3d_chain(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    resolution_a: f32,
    translation: [f32; 3],
    cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    for a in &mut atoms {
        for atom in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            atom[0] += translation[0];
            atom[1] += translation[1];
            atom[2] += translation[2];
        }
    }
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");
    frame.quality_q = vec![20u8; residues.len()];
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: format!("Experimental {acc}"),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len u16"))
            .expect("span"),
        resolution: ExperimentalResolution::from_angstroms(resolution_a),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: cofactor_contacts,
    }
}

fn mk_homolog_hit(
    chain_id: u32,
    accession: &str,
    pct_id_1d: u8,
    cov_query: u8,
    aln_len: u32,
    tm_score: f32,
) -> P3dStructuralSearchHitDto {
    let end_u16 = u16::try_from(aln_len.clamp(1, u32::from(u16::MAX))).expect("end");
    P3dStructuralSearchHitDto {
        chain_id,
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: format!("Homolog {accession}"),
        tax_id: None,
        span_len: end_u16,
        mean_plddt: None,
        mean_b_factor: Some(25.0),
        resolution_angstroms: Some(2.2),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 180,
        bit_score: 90.0,
        e_value: 1e-9,
        pct_id_1d,
        pct_id_3di: pct_id_1d,
        cov_query,
        cov_target: cov_query,
        query_span: ConstructSpan1::from_raw_1based(1, end_u16).expect("qspan"),
        target_span: ModelAtomSpan1::from_raw_1based(1, end_u16).expect("tspan"),
        aln_len,
        matches_1d: u16::try_from((aln_len * u32::from(pct_id_1d)) / 100).unwrap_or(0),
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{aln_len}M"),
        tm_score,
        superposed_rmsd_angstroms: Some(1.8),
        lddt: Some(0.72),
        fold_similarity_class: "same_fold".to_owned(),
    }
}

fn assert_native_syua_epea_preserved(svc: &VaultService<LocalMmapStorage>) {
    let syua_a53t = mutate_ascii(SYUA_HUMAN_WT, &[(52, b'T')]);
    for (name, seq) in [
        ("SYUA_WT", SYUA_HUMAN_WT.to_owned()),
        ("SYUA_A53T", syua_a53t),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{name}\n{seq}")))
            .expect("audit syua");
        let ch = &rep.chains[0];
        assert!(
            !ch.cp()
                .detected_tags
                .iter()
                .any(|t| t.display_string().contains("C-tag")),
            "native {name} must suppress false C-tag detection (got {:?})",
            ch.cp().detected_tags
        );
    }
}

#[test]
fn wave4c_req1_gfp_six_variant_cargo_invariance_and_native_epea_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gfp_fusion_trap = format!(
        "MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}{}",
        &FUSION_TRAP_CTAIL_71[..70]
    );
    let syua_protected: Vec<usize> = (SYUA_HUMAN_WT.len() - 4..SYUA_HUMAN_WT.len()).collect();
    let sto = format!(
        "{}{}{}",
        build_deep_stockholm_cluster("GFP_WT", "P42212", CANONICAL_GFP, &[64, 65, 66]),
        build_deep_stockholm_cluster("GFP_FUSION_TRAP", "TRAP_GFP", &gfp_fusion_trap, &[]),
        build_deep_stockholm_cluster("SYUA_FAM", "SYUA_HUMAN", SYUA_HUMAN_WT, &syua_protected),
    );

    let his6_tev_gfp = format!("MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}");
    let his6_3c_gfp = format!("MGSSHHHHHHSSGLEVLFQGP{CANONICAL_GFP}");
    let his6_sumo_gfp = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}{CANONICAL_GFP}");
    let gfp_cterm_tev_his6 = format!("{CANONICAL_GFP}ENLYFQGHHHHHH");
    let gfp_epea = format!("{CANONICAL_GFP}EPEA");

    let p3d_chains = vec![
        // Clean WT GFP template (expected winner across ALL 6 variants).
        make_experimental_p3d_chain(
            "8SMU_D",
            Some("P42212"),
            CANONICAL_GFP,
            1.4,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        // Tagged GFP template carrying a spurious Ca2+ ion (must NEVER be picked for His6-TEV-GFP).
        make_experimental_p3d_chain(
            "4GF6_B",
            Some("4GF6_B"),
            &his6_tev_gfp,
            1.2,
            [0.0, 0.0, 0.0],
            vec![CofactorCode::from_ascii_const(b"CA")],
            vec![40, 41, 42, 43],
        ),
        // C-tagged GFP decoy template (must NEVER be picked for GFP-TEV-His6).
        make_experimental_p3d_chain(
            "2HFC_A",
            Some("2HFC_A"),
            &gfp_cterm_tev_his6,
            1.2,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);

    let variants = [
        ("WT_GFP", CANONICAL_GFP.to_owned()),
        ("His6_TEV_GFP", his6_tev_gfp),
        ("His6_3C_GFP", his6_3c_gfp),
        ("His6_SUMO_GFP", his6_sumo_gfp),
        ("GFP_Cterm_TEV_His6", gfp_cterm_tev_his6),
        ("GFP_EPEA", gfp_epea),
    ];

    let mut baseline_cluster: Option<u32> = None;
    for (name, seq) in &variants {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{name}\n{seq}")))
            .expect("audit gfp variant");
        let ch = &rep.chains[0];
        if let Some(exp_cid) = baseline_cluster {
            assert_eq!(
                ch.cluster_id,
                Some(exp_cid),
                "variant {name} must seed the exact same cluster_id as untagged WT GFP"
            );
        } else {
            assert!(ch.cluster_id.is_some(), "WT GFP must resolve a cluster");
            baseline_cluster = ch.cluster_id;
        }
        let tpl = ch
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref());
        assert_eq!(
            tpl,
            Some("8SMU_D"),
            "variant {name} must pick cargo-invariant 8SMU_D (got {tpl:?})"
        );
        assert!(
            ch.cofactors.is_empty() && rep.cofactors.is_empty(),
            "variant {name} must NOT hallucinate phantom CA cofactor (got {:?})",
            ch.cofactors
        );
        if *name == "GFP_EPEA" {
            assert!(
                ch.cp()
                    .detected_tags
                    .iter()
                    .any(|t| t.display_string().contains("C-tag")),
                "engineered GFP_EPEA must retain C-tag detection in cleavage_profile (got {:?})",
                ch.cp().detected_tags
            );
        }
    }

    assert_native_syua_epea_preserved(&svc);
}

#[test]
fn wave4c_req1_mixed_tag_sp_permutation_invariance() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 20-aa canonical hIL-2 signal peptide + mature GFP cargo.
    let sp_wt = format!("MYRMQLLSCIALSLALVTNS{CANONICAL_GFP}");
    let sp_tagged = format!("MGSSHHHHHHSSGENLYFQG{sp_wt}");
    let sto = build_deep_stockholm_cluster("SP_CARGO", "SP_WT", &sp_wt, &[]);
    let p3d_chains = vec![make_experimental_p3d_chain(
        "7SP1_A",
        Some("SP_WT"),
        CANONICAL_GFP,
        1.6,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    )];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);

    let fasta_ab = format!(">WT_SP\n{sp_wt}\n>TAG_SP\n{sp_tagged}\n");
    let fasta_ba = format!(">TAG_SP\n{sp_tagged}\n>WT_SP\n{sp_wt}\n");
    let mut q_ab = ConstructAuditQuery::new(&fasta_ab);
    q_ab.intent = pvault_core::biophysics::ConstructCompartmentIntent::Secreted;
    let mut q_ba = ConstructAuditQuery::new(&fasta_ba);
    q_ba.intent = pvault_core::biophysics::ConstructCompartmentIntent::Secreted;
    let rep_ab = svc.audit_construct(&q_ab).expect("audit AB");
    let rep_ba = svc.audit_construct(&q_ba).expect("audit BA");

    let tpl_ab_wt = rep_ab.chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    let tpl_ab_tag = rep_ab.chains[1]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    let tpl_ba_tag = rep_ba.chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    let tpl_ba_wt = rep_ba.chains[1]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    assert_eq!(tpl_ab_wt, Some("7SP1_A"));
    assert_eq!(tpl_ab_tag, Some("7SP1_A"));
    assert_eq!(tpl_ba_wt, Some("7SP1_A"));
    assert_eq!(tpl_ba_tag, Some("7SP1_A"));

    assert!(
        rep_ab
            .all_diagnostics()
            .iter()
            .any(|d| d.chain_id == Some(2)
                && d.code.as_str() == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"),
        "TAG_SP at chain 2 must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"
    );
    assert!(
        rep_ba
            .all_diagnostics()
            .iter()
            .any(|d| d.chain_id == Some(1)
                && d.code.as_str() == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"),
        "TAG_SP at chain 1 must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"
    );
}

#[test]
fn wave4c_req1_cold_modal_batch_seeding_and_parent_relative_top_defect() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Cluster 0: clean WT GFP (239 aa). Cluster 1: 329-aa His6-TEV-GFP + 70-aa fusion trap.
    let gfp_fusion_trap = format!(
        "MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}{}",
        &FUSION_TRAP_CTAIL_71[..70]
    );
    let sto_cold = format!(
        "{}{}",
        build_deep_stockholm_cluster("GFP_WT", "P42212", CANONICAL_GFP, &[63, 64, 65, 66]),
        build_deep_stockholm_cluster("GFP_FUSION_TRAP", "TRAP_GFP", &gfp_fusion_trap, &[]),
    );
    let svc_cold = build_service_with_sto_and_p3d(tmp.path(), &sto_cold, Vec::new());

    // Position 67 (index 66) in CANONICAL_GFP is 'Y' (`TTLTYGVQ...`).
    assert_eq!(CANONICAL_GFP.as_bytes()[66], b'Y');
    let gfp_y67a = mutate_ascii(CANONICAL_GFP, &[(66, b'A')]);
    let gfp_f65l_t66s = mutate_ascii(CANONICAL_GFP, &[(64, b'L'), (65, b'S')]);
    let batch_seqs = vec![
        format!("His6_TEV_WT:MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}"),
        format!("His6_TEV_Y67A:MGSSHHHHHHSSGENLYFQG{gfp_y67a}"),
        format!("His6_TEV_L65_S66:MGSSHHHHHHSSGENLYFQG{gfp_f65l_t66s}"),
    ];
    let mut cold_q = ConstructAuditQuery::new("");
    cold_q.batch_construct_seqs = Some(&batch_seqs);
    let cold_rep = svc_cold.audit_construct(&cold_q).expect("cold batch audit");
    assert_eq!(
        cold_rep.chains[0].matched_accession.as_deref(),
        Some("P42212"),
        "cold His6-TEV batch must seed WT GFP cluster P42212, NOT 329-aa fusion trap"
    );
    let lb = cold_rep
        .batch_leaderboard
        .as_ref()
        .expect("cold batch leaderboard");
    let wt_row = lb
        .iter()
        .find(|e| e.construct_label == "His6_TEV_WT")
        .expect("wt row");
    let y67a_row = lb
        .iter()
        .find(|e| e.construct_label == "His6_TEV_Y67A")
        .expect("y67a row");
    assert_eq!(wt_row.ranking_mode, BatchRankingMode::ParentAnchored);
    assert_eq!(wt_row.top_defect, "WT");
    assert!(
        y67a_row.top_defect.starts_with("Y87A ("),
        "His6_TEV_Y67A top_defect must report Y87A in submitted construct coords (got '{}')",
        y67a_row.top_defect
    );
}

#[test]
fn wave4c_req1_parent_relative_top_defect_overhang_del_ins_and_piecewise() {
    // Centroid has a +71 aa C-terminal overhang beyond WT GFP; parent-anchored mode must
    // ignore the constant centroid overhang and report WT / Y87A / internal DEL / INS relative to parent.
    let tmp_over = tempfile::tempdir().expect("tempdir overhang");
    let long_centroid = format!("{CANONICAL_GFP}{FUSION_TRAP_CTAIL_71}");
    let sto_over = build_deep_stockholm_cluster(
        "GFP_LONG_CENTROID",
        "LONG_GFP",
        &long_centroid,
        &[66, 100, 101, 102],
    );
    let svc_over = build_service_with_sto_and_p3d(tmp_over.path(), &sto_over, Vec::new());

    let gfp_y67a = mutate_ascii(CANONICAL_GFP, &[(66, b'A')]);
    let gfp_del3 = format!("{}{}", &CANONICAL_GFP[..100], &CANONICAL_GFP[103..]);
    let gfp_ins2 = format!("{}GG{}", &CANONICAL_GFP[..100], &CANONICAL_GFP[100..]);
    let over_batch = vec![
        format!("WT:MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}"),
        format!("Y67A:MGSSHHHHHHSSGENLYFQG{gfp_y67a}"),
        format!("DEL3:MGSSHHHHHHSSGENLYFQG{gfp_del3}"),
        format!("INS2:MGSSHHHHHHSSGENLYFQG{gfp_ins2}"),
    ];
    let parent_fasta = format!(">Parent\nMGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}");
    let mut over_q = ConstructAuditQuery::new(&parent_fasta);
    over_q.batch_construct_seqs = Some(&over_batch);
    let over_rep = svc_over.audit_construct(&over_q).expect("overhang audit");
    let over_lb = over_rep.batch_leaderboard.as_ref().expect("overhang lb");
    let find_defect = |lbl: &str| {
        over_lb
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect("row")
            .top_defect
            .as_str()
    };
    assert_eq!(find_defect("WT"), "WT");
    assert!(
        find_defect("Y67A").starts_with("Y87A ("),
        "Y67A must not be drowned out by +71 aa centroid overhang (got '{}')",
        find_defect("Y67A")
    );
    assert!(
        find_defect("DEL3").starts_with("DEL "),
        "DEL3 relative to parent must report DEL (got '{}')",
        find_defect("DEL3")
    );
    assert!(
        find_defect("INS2").starts_with("INS "),
        "INS2 relative to parent must report INS (got '{}')",
        find_defect("INS2")
    );

    // Piecewise insertion (p > 0): parent already has 2-aa insertion, candidate extends to 4-aa.
    let gfp_ins4 = format!("{}GGGG{}", &CANONICAL_GFP[..100], &CANONICAL_GFP[100..]);
    let p_gt_0_batch = vec![
        format!("ParentIns2:{gfp_ins2}"),
        format!("CandIns4:{gfp_ins4}"),
    ];
    let parent_ins2_fasta = format!(">ParentIns2\n{gfp_ins2}");
    let mut ins_q = ConstructAuditQuery::new(&parent_ins2_fasta);
    ins_q.batch_construct_seqs = Some(&p_gt_0_batch);
    let ins_rep = svc_over.audit_construct(&ins_q).expect("p>0 ins audit");
    let ins_lb = ins_rep.batch_leaderboard.as_ref().expect("p>0 lb");
    let p_row = ins_lb
        .iter()
        .find(|e| e.construct_label == "ParentIns2")
        .expect("p row");
    let c_row = ins_lb
        .iter()
        .find(|e| e.construct_label == "CandIns4")
        .expect("c row");
    assert_eq!(p_row.top_defect, "WT");
    assert!(
        c_row.top_defect.contains("+2 (-2.00)"),
        "piecewise p>0 insertion (c=4, p=2) must score exact incremental -2.00 bits (got '{}')",
        c_row.top_defect
    );
}

#[test]
fn wave4c_req1_heterogeneous_batch_warning_threshold() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("GFP_WT", "P42212", CANONICAL_GFP, &[]);
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, Vec::new());

    // 3/4 unaligned outliers -> MUST emit BATCH_HETEROGENEOUS_FAMILIES_WARN.
    let hetero_batch = vec![
        format!("GFP:{CANONICAL_GFP}"),
        format!("FAM_A:{UNRELATED_FAM_A_90}"),
        format!("FAM_B:{UNRELATED_FAM_B_90}"),
        format!("FAM_C:{UNRELATED_FAM_C_90}"),
    ];
    let gfp_fasta = format!(">GFP\n{CANONICAL_GFP}");
    let mut q_hetero = ConstructAuditQuery::new(&gfp_fasta);
    q_hetero.batch_construct_seqs = Some(&hetero_batch);
    let rep_hetero = svc.audit_construct(&q_hetero).expect("hetero audit");
    assert!(
        rep_hetero.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "BATCH_HETEROGENEOUS_FAMILIES_WARN"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.chain_id.is_none()
        }),
        "3/4 outlier batch must emit complex-level Warning BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );

    // INV-BATCH-OUTLIER-WARN-3: even 1/4 unrelated protein or DNA outlier -> MUST emit warning!
    let gfp_v1 = mutate_ascii(CANONICAL_GFP, &[(10, b'A')]);
    let gfp_v2 = mutate_ascii(CANONICAL_GFP, &[(20, b'A')]);
    let one_protein_outlier = vec![
        format!("GFP_WT:{CANONICAL_GFP}"),
        format!("GFP_V1:{gfp_v1}"),
        format!("GFP_V2:{gfp_v2}"),
        format!("OUTLIER:{UNRELATED_FAM_A_90}"),
    ];
    let mut q_one_prot = ConstructAuditQuery::new(&gfp_fasta);
    q_one_prot.batch_construct_seqs = Some(&one_protein_outlier);
    let rep_one_prot = svc.audit_construct(&q_one_prot).expect("1/4 prot outlier");
    assert!(
        rep_one_prot.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "BATCH_HETEROGENEOUS_FAMILIES_WARN"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.chain_id.is_none()
        }),
        "1/4 unrelated protein outlier batch must emit BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );

    let one_dna_outlier = vec![
        format!("GFP_WT:{CANONICAL_GFP}"),
        format!("GFP_V1:{gfp_v1}"),
        format!("GFP_V2:{gfp_v2}"),
        "DNA:ATGCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG".to_owned(),
    ];
    let mut q_one_dna = ConstructAuditQuery::new(&gfp_fasta);
    q_one_dna.batch_construct_seqs = Some(&one_dna_outlier);
    let rep_one_dna = svc.audit_construct(&q_one_dna).expect("1/4 dna outlier");
    assert!(
        rep_one_dna.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "BATCH_HETEROGENEOUS_FAMILIES_WARN"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.chain_id.is_none()
        }),
        "1/4 accidental DNA outlier batch must emit BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );

    // Clean 0-outlier homologous panel -> MUST NOT emit BATCH_HETEROGENEOUS_FAMILIES_WARN.
    let clean_batch = vec![
        format!("GFP_WT:{CANONICAL_GFP}"),
        format!("GFP_V1:{gfp_v1}"),
        format!("GFP_V2:{gfp_v2}"),
    ];
    let mut q_clean = ConstructAuditQuery::new(&gfp_fasta);
    q_clean.batch_construct_seqs = Some(&clean_batch);
    let rep_clean = svc.audit_construct(&q_clean).expect("clean batch");
    assert!(
        !rep_clean
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "BATCH_HETEROGENEOUS_FAMILIES_WARN"),
        "0-outlier homologous batch must NOT emit BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );
}

#[test]
fn wave4c_req2_unified_template_catalog_monomer_multimer_and_coverage_pct() {
    // Subtest A: Monomer — per_chain_hits misses 2SRC_A (only sees 62% 3VS2_A), yet catalog
    // resolves 100% 2SRC_A and unions it into shared_pdb_assemblies -> AlreadySolved + coverage 100%.
    let tmp_mono = tempfile::tempdir().expect("tempdir mono");
    let sto_mono = build_deep_stockholm_cluster("SRC_FAM", "SRC_HUMAN", SRC_LIKE_120, &[]);
    let p3d_mono = vec![
        make_experimental_p3d_chain(
            "3VS2_A",
            Some("3VS2_A"),
            &mutate_ascii(SRC_LIKE_120, &[(0, b'A'), (1, b'A'), (2, b'A')]),
            2.2,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2SRC_A",
            Some("SRC_HUMAN"),
            SRC_LIKE_120,
            1.5,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc_mono = build_service_with_sto_and_p3d(tmp_mono.path(), &sto_mono, p3d_mono);
    let fasta_mono = format!(">SRC_HUMAN\n{SRC_LIKE_120}\n");
    let parsed_mono = parse_audit_chains_tolerant(&fasta_mono);
    let query_mono = ConstructAuditQuery::new(&fasta_mono);
    let search_mono = crate::AuditSvc(&svc_mono)
        .search_audit_chain_clusters(
            &parsed_mono.chains,
            &[],
            ClusterPin::None,
            None,
            query_mono.pass_mode,
            None,
        )
        .expect("search mono");
    let cid_3vs2 = svc_mono
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("3VS2_A")
        .expect("3VS2_A cid")
        .get();
    let mut stale_hits_mono = ChainStructuralHitCsr::with_chain_capacity(1);
    stale_hits_mono.push_chain_hits(vec![mk_homolog_hit(cid_3vs2, "3VS2_A", 62, 90, 110, 0.80)]);
    let prepared_mono: Vec<_> = parsed_mono
        .chains
        .iter()
        .cloned()
        .map(|c| {
            crate::chain_eval::frames::PreparedChain::from_raw(
                c,
                crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            )
        })
        .collect();
    let rep_mono = crate::AuditSvc(&svc_mono)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared_mono,
            extra_input_issues: &[],
            primary_clusters: &search_mono.clusters,
            exact_member_anchors: &search_mono.exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits: &stale_hits_mono,
            paired_msa: None,
            precomputed_paired: None,
            query: &query_mono,
            cluster_pin: ClusterPin::None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
        })
        .expect("core mono report");
    let mono_surf = rep_mono.chains[0]
        .surface_audit
        .as_ref()
        .expect("mono surf");
    assert_eq!(mono_surf.template_accession.as_deref(), Some("2SRC_A"));
    assert_eq!(mono_surf.template_coverage_pct, Some(100));
    assert_eq!(
        rep_mono.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    assert_eq!(
        rep_mono
            .shared_pdb_assemblies
            .first()
            .map(|a| a.pdb_id.as_str()),
        Some("2SRC")
    );
}

fn build_fab_1n8z_multimer_fixture(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let sto_multi = format!(
        "{}{}",
        build_deep_stockholm_cluster("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        build_deep_stockholm_cluster("FAB_L_FAM", "FAB_L", FAB_L_110, &[]),
    );
    let p3d_multi = vec![
        make_experimental_p3d_chain(
            "5A16_H",
            Some("5A16_H"),
            &mutate_ascii(FAB_H_115, &[(0, b'A'), (1, b'A'), (2, b'A')]),
            2.4,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "5A16_L",
            Some("5A16_L"),
            &mutate_ascii(FAB_L_110, &[(0, b'A'), (1, b'A'), (2, b'A')]),
            2.4,
            [0.0, 5.5, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "1N8Z_B",
            Some("FAB_H"),
            FAB_H_115,
            1.8,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "1N8Z_A",
            Some("FAB_L"),
            FAB_L_110,
            1.8,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    build_service_with_sto_and_p3d(dir, &sto_multi, p3d_multi)
}

#[test]
fn wave4c_req2_unified_template_catalog_multimer_1n8z_permutation_invariance() {
    // Multimer (Fab_H + Fab_L) — per_chain_hits initially holds only 5A16 homologs,
    // while .p3d holds co-complex 1N8Z_A (Fab_L) + 1N8Z_B (Fab_H) within < 6 Å contact distance.
    // Verify BOTH [H, L] and [L, H] discover 1N8Z (2/2 AlreadySolved) identically.
    let tmp_multi = tempfile::tempdir().expect("tempdir multi");
    let svc_multi = build_fab_1n8z_multimer_fixture(tmp_multi.path());
    let p3d_m = svc_multi.structure_vault().expect("p3d multi");
    let cid_5a16_h = p3d_m
        .resolve_primary_chain_id_for_selector("5A16_H")
        .expect("5A16_H cid")
        .get();
    let cid_5a16_l = p3d_m
        .resolve_primary_chain_id_for_selector("5A16_L")
        .expect("5A16_L cid")
        .get();
    for (fasta, hit0, hit1) in [
        (
            format!(">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n"),
            mk_homolog_hit(cid_5a16_h, "5A16_H", 57, 92, 108, 0.82),
            mk_homolog_hit(cid_5a16_l, "5A16_L", 64, 92, 104, 0.84),
        ),
        (
            format!(">FAB_L\n{FAB_L_110}\n>FAB_H\n{FAB_H_115}\n"),
            mk_homolog_hit(cid_5a16_l, "5A16_L", 64, 92, 104, 0.84),
            mk_homolog_hit(cid_5a16_h, "5A16_H", 57, 92, 108, 0.82),
        ),
    ] {
        let parsed = parse_audit_chains_tolerant(&fasta);
        let q = ConstructAuditQuery::new(&fasta);
        let search = crate::AuditSvc(&svc_multi)
            .search_audit_chain_clusters(
                &parsed.chains,
                &[],
                ClusterPin::None,
                None,
                q.pass_mode,
                None,
            )
            .expect("search multi");
        let mut stale = ChainStructuralHitCsr::with_chain_capacity(2);
        stale.push_chain_hits(vec![hit0]);
        stale.push_chain_hits(vec![hit1]);
        let prepared: Vec<_> = parsed
            .chains
            .iter()
            .cloned()
            .map(|c| {
                crate::chain_eval::frames::PreparedChain::from_raw(
                    c,
                    crate::chain_eval::ChainAuditExecutionMode::FullProtein,
                )
            })
            .collect();
        let rep = crate::AuditSvc(&svc_multi)
            .build_construct_audit_report_core(crate::AuditCoreRequest {
                prepared: &prepared,
                extra_input_issues: &[],
                primary_clusters: &search.clusters,
                exact_member_anchors: &search.exact_member_anchors,
                primary_bundles: &[],
                per_chain_hits: &stale,
                paired_msa: None,
                precomputed_paired: None,
                query: &q,
                cluster_pin: ClusterPin::None,
                seeded_unique_member_sid: None,
                resolved_parents: &[],
                seeded_from_parent: false,
            })
            .expect("core multi report");
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        let top_asm = rep
            .shared_pdb_assemblies
            .first()
            .expect("1N8Z shared assembly");
        assert_eq!(top_asm.pdb_id, "1N8Z");
        assert_eq!(top_asm.subunit_mappings.len(), 2);
    }
}

#[test]
fn wave4c_req2_partial_coverage_template_coverage_pct() {
    // Partial-coverage template (~56% aligned) populates template_coverage_pct ~56.
    let tmp_part = tempfile::tempdir().expect("tempdir partial");
    let partial_template = &CANONICAL_GFP[..134]; // 134 / 239 = 56.06%
    let tail_105 = concat!(
        "MRTVKLDQPHWFYCASMNPQWERTYASDFGHKLMNLKHGFDSAYTREWQPGHIKLMNPQRSTVWYACDEFG",
        "QWRTYIPASDFGHKLCVBNMQWERTYIPASDFGH"
    );
    let partial_construct = format!("{partial_template}{tail_105}");
    assert_eq!(partial_construct.len(), 239);
    let sto_part = build_deep_stockholm_cluster("CPGFP_FAM", "CPGFP_1", partial_template, &[]);
    let p3d_part = vec![make_experimental_p3d_chain(
        "4CPG_A",
        Some("CPGFP_1"),
        partial_template,
        1.7,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    )];
    let svc_part = build_service_with_sto_and_p3d(tmp_part.path(), &sto_part, p3d_part);
    let rep_part = svc_part
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">cpGFP_partial\n{partial_construct}"
        )))
        .expect("partial audit");
    let cov = rep_part.chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_coverage_pct)
        .expect("template_coverage_pct must be populated");
    assert!(
        (54..=58).contains(&cov),
        "partial 134/239 construct must report template_coverage_pct in 54..=58 (got {cov})"
    );
}

#[test]
fn wave4c_req3_shannon_entropy_unit_bounds() {
    let poly_a = parse_res(&"A".repeat(200));
    assert!((shannon_sequence_entropy_bits(&poly_a) - 0.0).abs() < 1e-12);
    assert!(is_low_complexity_sequence(&poly_a));

    let a90_g10 = parse_res(&format!("{}{}", "A".repeat(90), "G".repeat(10)));
    assert!(
        shannon_sequence_entropy_bits(&a90_g10) < 0.5,
        "90% A + 10% G must have H < 0.5 bits (~0.469)"
    );
    assert!(is_low_complexity_sequence(&a90_g10));

    let a88_g12 = parse_res(&format!("{}{}", "A".repeat(88), "G".repeat(12)));
    assert!(
        shannon_sequence_entropy_bits(&a88_g12) > 0.5,
        "88% A + 12% G must have H > 0.5 bits (~0.529)"
    );
    assert!(!is_low_complexity_sequence(&a88_g12));

    let ag_rep = parse_res(&"AG".repeat(50));
    assert!((shannon_sequence_entropy_bits(&ag_rep) - 1.0).abs() < 1e-9);
    assert!(!is_low_complexity_sequence(&ag_rep));

    let p04002 = parse_res(P04002_ANTIFREEZE);
    assert!(
        shannon_sequence_entropy_bits(&p04002) > 2.0,
        "P04002 antifreeze must have H > 2.0 bits"
    );
    assert!(!is_low_complexity_sequence(&p04002));
}

#[test]
fn wave4c_req3_poly_ala_cryo_em_guard_and_true_negatives() {
    // End-to-end A*200 against cryo-EM poly-Ala trace 7AM2_UA carrying bound MG cofactor.
    let tmp = tempfile::tempdir().expect("tempdir polyala");
    let a200 = "A".repeat(200);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID PolyAlaFam\n7AM2_UA {a200}\n//\n# STOCKHOLM 1.0\n#=GF ID Antifreeze\nP04002 {P04002_ANTIFREEZE}\n//\n"
    );
    let (_, mut poly_ala_chain) = build_wave6_p3d_vault_chain("7AM2_UA", &a200, 1..=200, (0, 200));
    poly_ala_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"MG")];
    poly_ala_chain.cofactor_contact_positions = (20..30).collect();

    let p04002_chain = make_experimental_p3d_chain(
        "1WFA_A",
        Some("P04002"),
        P04002_ANTIFREEZE,
        1.5,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    );

    // 20% X globular template (`9OK1_A`-style boundary: <= 20% X and H > 0.5 must remain accepted).
    let globular_20pct_x = format!("{}{}", &SRC_LIKE_120[..80], "X".repeat(20));
    let ok_x_chain = make_experimental_p3d_chain(
        "9OK1_A",
        Some("9OK1_A"),
        &globular_20pct_x,
        2.0,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    );

    let svc = build_service_with_sto_and_p3d(
        tmp.path(),
        &sto,
        vec![poly_ala_chain, p04002_chain, ok_x_chain],
    );
    let p3d = svc.structure_vault().expect("p3d");
    let cid_7am2 = p3d
        .resolve_primary_chain_id_for_selector("7AM2_UA")
        .expect("7AM2_UA cid");
    let cid_1wfa = p3d
        .resolve_primary_chain_id_for_selector("1WFA_A")
        .expect("1WFA_A cid");
    let cid_9ok1 = p3d
        .resolve_primary_chain_id_for_selector("9OK1_A")
        .expect("9OK1_A cid");
    assert!(
        is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid_7am2),
        "7AM2_UA poly-Ala trace must be rejected by packed low-complexity guard"
    );
    assert!(
        !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid_1wfa),
        "P04002 antifreeze 1WFA_A must be accepted"
    );
    assert!(
        !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid_9ok1),
        "9OK1_A (20% X, globular) must be accepted"
    );

    let rep_a200 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">poly_ala_200\n{a200}")))
        .expect("audit A*200");
    assert!(
        rep_a200.chains[0].surface_audit.is_none(),
        "A*200 must NOT attach cryo-EM poly-Ala template 7AM2_UA"
    );
    assert_eq!(
        rep_a200.novelty_status,
        ConstructNoveltyStatus::NovelMonomer
    );
    assert!(rep_a200.shared_pdb_assemblies.is_empty());
    assert!(rep_a200.cofactors.is_empty() && rep_a200.chains[0].cofactors.is_empty());
    assert!(
        !rep_a200
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "PDB_ALREADY_SOLVED"
                || d.code.as_str() == "TERMINAL_BOUNDARY_CAP"),
        "A*200 must emit neither PDB_ALREADY_SOLVED nor TERMINAL_BOUNDARY_CAP (got {:?})",
        rep_a200
            .all_diagnostics()
            .iter()
            .map(|d| &d.code)
            .collect::<Vec<_>>()
    );

    // True negative: P04002 antifreeze protein still attaches 1WFA_A cleanly.
    let rep_afp = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">P04002\n{P04002_ANTIFREEZE}"
        )))
        .expect("audit P04002");
    assert_eq!(
        rep_afp.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("1WFA_A")
    );
    assert_eq!(
        rep_afp.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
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
        .map(|c| {
            crate::chain_eval::frames::PreparedChain::from_raw(
                c,
                crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            )
        })
        .collect();
    let cargo_chains: Vec<_> = prepared.iter().map(|p| p.cargo_chain.clone()).collect();
    let cargo_partition =
        crate::sibling_assembly::SequenceEquivalencePartition::from_parsed_chains(&cargo_chains);
    let q = ConstructAuditQuery::new(fasta);
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters(
            &cargo_chains,
            &[],
            ClusterPin::None,
            None,
            q.pass_mode,
            None,
        )
        .expect("search");
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(cargo_chains.len());
    for _ in 0..cargo_chains.len() {
        hits.push_chain_hits(vec![mk_homolog_hit(cid_1aaa, "1AAA_A", 99, 100, 120, 0.98)]);
    }
    let catalog = crate::AuditSvc(svc).resolve_chain_template_catalog(
        &crate::chain_eval::frames::TemplateCatalogBuildInput {
            prepared: &prepared,
            cargo_chains: &cargo_chains,
            cargo_partition: &cargo_partition,
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            per_chain_hits: &hits,
            cluster_pin: ClusterPin::None,
        },
    );
    catalog
        .entries
        .iter()
        .map(|e| {
            e.as_ref()
                .and_then(|entry| entry.dual_track.primary_3d.as_deref())
                .and_then(|p| p.resolved_3d.primary_accession.clone())
        })
        .collect()
}

#[test]
fn wave4c_r1_cross_header_catalog_reuse_preserves_accession_resolution() {
    let tmp = tempfile::tempdir().expect("tempdir cross-hdr");
    let q_seq = mutate_ascii(SRC_LIKE_120, &[(10, b'W'), (20, b'W')]);
    let tpl_a_seq = mutate_ascii(SRC_LIKE_120, &[(10, b'W')]);
    let sto = build_deep_stockholm_cluster("SRC_CHDR", "SRC_CHDR", SRC_LIKE_120, &[]);
    let p3d_chains = vec![
        make_experimental_p3d_chain(
            "1AAA_A",
            Some("SRC_CHDR"),
            &tpl_a_seq,
            2.2,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2BBB_A",
            Some("P99999"),
            &tpl_a_seq,
            1.4,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);
    let cid_1aaa = svc
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("1AAA_A")
        .expect("1AAA_A")
        .get();

    // 1. Single-copy class preserves explicit UniProt accession header promotion (>P99999 -> 2BBB_A).
    let mono_accs = resolve_catalog_primary_accs(&svc, &format!(">P99999\n{q_seq}\n"), cid_1aaa);
    assert_eq!(
        mono_accs,
        vec![Some("2BBB_A".to_owned())],
        "Single-copy chain with UniProt accession header >P99999 must preserve 2BBB_A resolution"
    );

    // 2. Multi-copy homomer class [>CustomQuery, >P99999] evaluates header-agnostically per
    //    SubunitEquivalenceClass (INV-SEAM-5 / P0-6) so both identical copies share one template!
    let hom_accs = resolve_catalog_primary_accs(
        &svc,
        &format!(">CustomQuery\n{q_seq}\n>P99999\n{q_seq}\n"),
        cid_1aaa,
    );
    assert_eq!(
        hom_accs,
        vec![Some("1AAA_A".to_owned()), Some("1AAA_A".to_owned())],
        "Identical multi-copy homomer chains must share one header-agnostic canonical template (INV-SEAM-5)"
    );
}

fn build_heteromer_monomer_only_fixture(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        build_deep_stockholm_cluster("FAB_L_FAM", "FAB_L", FAB_L_110, &[]),
    );
    let p3d_chains = vec![
        make_experimental_p3d_chain(
            "1MON_A",
            Some("1MON_A"),
            FAB_H_115,
            1.2,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2MON_A",
            Some("2MON_A"),
            FAB_L_110,
            1.2,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "1N8Z_B",
            Some("FAB_H"),
            FAB_H_115,
            1.8,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "1N8Z_A",
            Some("FAB_L"),
            FAB_L_110,
            1.8,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    build_service_with_sto_and_p3d(dir, &sto, p3d_chains)
}

#[test]
fn wave4c_r1_heteromer_separate_monomer_hits_still_discovers_cocomplex_1n8z() {
    let tmp = tempfile::tempdir().expect("tempdir hetero-monos");
    let svc = build_heteromer_monomer_only_fixture(tmp.path());
    let p3d = svc.structure_vault().expect("p3d");
    let cid_1mon = p3d
        .resolve_primary_chain_id_for_selector("1MON_A")
        .expect("1MON_A")
        .get();
    let cid_2mon = p3d
        .resolve_primary_chain_id_for_selector("2MON_A")
        .expect("2MON_A")
        .get();
    let fasta = format!(">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n");
    let parsed = parse_audit_chains_tolerant(&fasta);
    let q = ConstructAuditQuery::new(&fasta);
    let search = crate::AuditSvc(&svc)
        .search_audit_chain_clusters(
            &parsed.chains,
            &[],
            ClusterPin::None,
            None,
            q.pass_mode,
            None,
        )
        .expect("search");
    let mut monomer_only_hits = ChainStructuralHitCsr::with_chain_capacity(2);
    monomer_only_hits.push_chain_hits(vec![mk_homolog_hit(
        cid_1mon, "1MON_A", 100, 100, 115, 0.99,
    )]);
    monomer_only_hits.push_chain_hits(vec![mk_homolog_hit(
        cid_2mon, "2MON_A", 100, 100, 110, 0.99,
    )]);
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(|c| {
            crate::chain_eval::frames::PreparedChain::from_raw(
                c,
                crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            )
        })
        .collect();
    let rep = crate::AuditSvc(&svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            extra_input_issues: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits: &monomer_only_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            cluster_pin: ClusterPin::None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
        })
        .expect("core report");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top_asm = rep
        .shared_pdb_assemblies
        .first()
        .expect("shared 1N8Z assembly");
    assert_eq!(top_asm.pdb_id, "1N8Z");
    assert_eq!(top_asm.subunit_mappings.len(), 2);
}

#[test]
fn wave4c_r1_mixed_cryoem_stem_filters_poly_ala_sibling_preserving_valid_chains() {
    // Mixed PDB entry `7AM2` contains valid `7AM2_A` (Fab_H) + `7AM2_B` (Fab_L) alongside a
    // longer 200-aa poly-Ala backbone trace `7AM2_UA` -> `collect_unique_entity_stem_cids` /
    // `upsert_class_pdb_rep` must reject `7AM2_UA` and preserve `7AM2_A` + `7AM2_B`.
    let tmp = tempfile::tempdir().expect("tempdir mixed-7am2");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("FAB_H_FAM", "FAB_H", FAB_H_115, &[]),
        build_deep_stockholm_cluster("FAB_L_FAM", "FAB_L", FAB_L_110, &[]),
    );
    let a200 = "A".repeat(200);
    let p3d_chains = vec![
        make_experimental_p3d_chain(
            "7AM2_A",
            Some("FAB_H"),
            FAB_H_115,
            2.0,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "7AM2_B",
            Some("FAB_L"),
            FAB_L_110,
            2.0,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        build_wave6_p3d_vault_chain("7AM2_UA", &a200, 1..=200, (0, 200)).1,
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">FAB_H\n{FAB_H_115}\n>FAB_L\n{FAB_L_110}\n"
        )))
        .expect("audit mixed 7AM2");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top_asm = rep.shared_pdb_assemblies.first().expect("7AM2 assembly");
    assert_eq!(top_asm.pdb_id, "7AM2");
    assert_eq!(top_asm.subunit_mappings.len(), 2);
    assert!(
        top_asm
            .subunit_mappings
            .iter()
            .all(|m| m.template_accession != "7AM2_UA"),
        "poly-Ala trace 7AM2_UA must never appear in subunit_mappings: {:?}",
        top_asm.subunit_mappings
    );
}

#[test]
fn wave4c_r1_afdb_primary_monomer_with_homolog_hit_promotes_catalog_pdb() {
    let tmp = tempfile::tempdir().expect("tempdir afdb-mono");
    let sto = build_deep_stockholm_cluster("SRC_AFDB", "SRC_HUMAN", SRC_LIKE_120, &[]);
    let mut afdb_chain = make_experimental_p3d_chain(
        "AF-P12931-F1",
        Some("SRC_HUMAN"),
        SRC_LIKE_120,
        1.5,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    );
    afdb_chain.source = StructureSource::AfdbSwissProt;
    afdb_chain.resolution = None;
    afdb_chain.col0_quality_q = 95;
    afdb_chain.col1_worst_quality_q = 95;
    let p3d_chains = vec![
        afdb_chain,
        make_experimental_p3d_chain(
            "3VS2_A",
            Some("3VS2_A"),
            &mutate_ascii(SRC_LIKE_120, &[(0, b'A'), (1, b'A'), (2, b'A')]),
            2.2,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2SRC_A",
            Some("SRC_HUMAN"),
            SRC_LIKE_120,
            1.5,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);
    let cid_3vs2 = svc
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("3VS2_A")
        .expect("3VS2_A")
        .get();
    let fasta = format!(">AF-P12931-F1\n{SRC_LIKE_120}\n");
    let parsed = parse_audit_chains_tolerant(&fasta);
    let q = ConstructAuditQuery::new(&fasta);
    let search = crate::AuditSvc(&svc)
        .search_audit_chain_clusters(
            &parsed.chains,
            &[],
            ClusterPin::None,
            None,
            q.pass_mode,
            None,
        )
        .expect("search");
    let mut stale_hits = ChainStructuralHitCsr::with_chain_capacity(1);
    stale_hits.push_chain_hits(vec![mk_homolog_hit(cid_3vs2, "3VS2_A", 62, 90, 110, 0.80)]);
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(|c| {
            crate::chain_eval::frames::PreparedChain::from_raw(
                c,
                crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            )
        })
        .collect();
    let rep = crate::AuditSvc(&svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            extra_input_issues: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits: &stale_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            cluster_pin: ClusterPin::None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
        })
        .expect("core report");
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("AF-P12931-F1")
    );
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
        Some("2SRC")
    );
}

fn build_2dim_monomer_collision_fixture(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let mut paralog_bytes = SRC_LIKE_120.as_bytes().to_vec();
    for (idx, b) in paralog_bytes.iter_mut().enumerate() {
        if idx % 4 == 0 {
            *b = if *b == b'L' { b'V' } else { b'L' };
        }
    }
    let paralog_75 = String::from_utf8(paralog_bytes).expect("ascii");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("SRC_WT", "SRC_WT", SRC_LIKE_120, &[]),
        build_deep_stockholm_cluster("SRC_PAR", "SRC_PAR", &paralog_75, &[]),
    );
    let p3d_chains = vec![
        make_experimental_p3d_chain(
            "1MON_A",
            Some("1MON_A"),
            SRC_LIKE_120,
            1.2,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2DIM_A",
            Some("SRC_WT"),
            SRC_LIKE_120,
            1.6,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2DIM_B",
            Some("SRC_WT"),
            SRC_LIKE_120,
            1.6,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "3HET_A",
            Some("SRC_WT"),
            SRC_LIKE_120,
            1.6,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "3HET_B",
            Some("SRC_PAR"),
            &paralog_75,
            1.6,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    build_service_with_sto_and_p3d(dir, &sto, p3d_chains)
}

#[test]
fn wave4c_r2_homodimer_and_close_paralog_monomer_hit_still_discover_dimers() {
    let tmp = tempfile::tempdir().expect("tempdir r2-2dim");
    let svc = build_2dim_monomer_collision_fixture(tmp.path());
    let cid_1mon = svc
        .structure_vault()
        .expect("p3d")
        .resolve_primary_chain_id_for_selector("1MON_A")
        .expect("1MON_A")
        .get();
    let mut paralog_bytes = SRC_LIKE_120.as_bytes().to_vec();
    for (idx, b) in paralog_bytes.iter_mut().enumerate() {
        if idx % 4 == 0 {
            *b = if *b == b'L' { b'V' } else { b'L' };
        }
    }
    let paralog_75 = String::from_utf8(paralog_bytes).expect("ascii");
    let cases = [
        (
            "homodimer",
            format!(">WT_1\n{SRC_LIKE_120}\n>WT_2\n{SRC_LIKE_120}\n"),
            100u8,
            "2DIM",
        ),
        (
            "single_chain_collision_heterodimer",
            format!(">WT\n{SRC_LIKE_120}\n>PAR\n{paralog_75}\n"),
            96u8,
            "3HET",
        ),
    ];
    for (case_name, fasta, second_pct_id, expected_pdb) in cases {
        let parsed = parse_audit_chains_tolerant(&fasta);
        let q = ConstructAuditQuery::new(&fasta);
        let search = crate::AuditSvc(&svc)
            .search_audit_chain_clusters(
                &parsed.chains,
                &[],
                ClusterPin::None,
                None,
                q.pass_mode,
                None,
            )
            .expect("search");
        let mut mono_only_hits = ChainStructuralHitCsr::with_chain_capacity(2);
        mono_only_hits.push_chain_hits(vec![mk_homolog_hit(
            cid_1mon, "1MON_A", 100, 100, 118, 0.99,
        )]);
        mono_only_hits.push_chain_hits(vec![mk_homolog_hit(
            cid_1mon,
            "1MON_A",
            second_pct_id,
            100,
            118,
            0.99,
        )]);
        let prepared: Vec<_> = parsed
            .chains
            .iter()
            .cloned()
            .map(|c| {
                crate::chain_eval::frames::PreparedChain::from_raw(
                    c,
                    crate::chain_eval::ChainAuditExecutionMode::FullProtein,
                )
            })
            .collect();
        let rep = crate::AuditSvc(&svc)
            .build_construct_audit_report_core(crate::AuditCoreRequest {
                prepared: &prepared,
                extra_input_issues: &[],
                primary_clusters: &search.clusters,
                exact_member_anchors: &search.exact_member_anchors,
                primary_bundles: &[],
                per_chain_hits: &mono_only_hits,
                paired_msa: None,
                precomputed_paired: None,
                query: &q,
                cluster_pin: ClusterPin::None,
                seeded_unique_member_sid: None,
                resolved_parents: &[],
                seeded_from_parent: false,
            })
            .expect("core report");
        assert_eq!(
            rep.novelty_status,
            ConstructNoveltyStatus::AlreadySolved,
            "{case_name} must discover {expected_pdb} as AlreadySolved instead of short-circuiting on 1MON_A"
        );
        let top_asm = rep
            .shared_pdb_assemblies
            .first()
            .expect("shared dimer assembly");
        assert_eq!(
            top_asm.pdb_id, expected_pdb,
            "{case_name} must rank {expected_pdb} #1"
        );
        assert_eq!(top_asm.subunit_mappings.len(), 2);
    }
}

fn run_core_audit_with_hits(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    per_chain_hits: &ChainStructuralHitCsr,
) -> crate::dto::ConstructAuditReportDto {
    let parsed = parse_audit_chains_tolerant(fasta);
    let q = ConstructAuditQuery::new(fasta);
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters(
            &parsed.chains,
            &[],
            ClusterPin::None,
            None,
            q.pass_mode,
            None,
        )
        .expect("search");
    let prepared: Vec<_> = parsed
        .chains
        .iter()
        .cloned()
        .map(|c| {
            crate::chain_eval::frames::PreparedChain::from_raw(
                c,
                crate::chain_eval::ChainAuditExecutionMode::FullProtein,
            )
        })
        .collect();
    crate::AuditSvc(svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            extra_input_issues: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            cluster_pin: ClusterPin::None,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
        })
        .expect("core report")
}

#[test]
fn wave4c_r3_afdb_and_unmodeled_cryoem_hits_never_short_circuit_monomer_catalog_pdb() {
    let tmp = tempfile::tempdir().expect("tempdir r3-mono");
    let sto = build_deep_stockholm_cluster("SRC_AFDB", "SRC_HUMAN", SRC_LIKE_120, &[]);
    let mut afdb_chain = make_experimental_p3d_chain(
        "AF-P12931-F1",
        Some("SRC_HUMAN"),
        SRC_LIKE_120,
        1.5,
        [0.0; 3],
        Vec::new(),
        Vec::new(),
    );
    afdb_chain.source = StructureSource::AfdbSwissProt;
    afdb_chain.resolution = None;
    afdb_chain.col0_quality_q = 95;
    afdb_chain.col1_worst_quality_q = 95;
    let x_tailed_src = format!("{SRC_LIKE_120}{}", "X".repeat(40));
    let p3d_chains = vec![
        afdb_chain,
        make_experimental_p3d_chain(
            "9BAD_A",
            Some("9BAD_A"),
            &x_tailed_src,
            3.6,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "2SRC_A",
            Some("SRC_HUMAN"),
            SRC_LIKE_120,
            1.5,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);
    let p3d = svc.structure_vault().expect("p3d");
    let cid_afdb = p3d
        .resolve_primary_chain_id_for_selector("AF-P12931-F1")
        .expect("AF-P12931-F1")
        .get();
    let cid_9bad = p3d
        .resolve_primary_chain_id_for_selector("9BAD_A")
        .expect("9BAD_A")
        .get();
    let fasta = format!(">AF-P12931-F1\n{SRC_LIKE_120}\n");
    let polluted_hit_sets = [
        (
            "afdb_only",
            vec![mk_homolog_hit(
                cid_afdb,
                "AF-P12931-F1",
                100,
                100,
                120,
                0.99,
            )],
        ),
        (
            "unmodeled_25pct_x_only",
            vec![mk_homolog_hit(cid_9bad, "9BAD_A", 100, 100, 120, 0.99)],
        ),
        (
            "both_afdb_and_unmodeled_x",
            vec![
                mk_homolog_hit(cid_afdb, "AF-P12931-F1", 100, 100, 120, 0.99),
                mk_homolog_hit(cid_9bad, "9BAD_A", 100, 100, 120, 0.99),
            ],
        ),
    ];
    for (case_name, hits) in polluted_hit_sets {
        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(1);
        per_chain_hits.push_chain_hits(hits);
        let rep = run_core_audit_with_hits(&svc, &fasta, &per_chain_hits);
        assert_eq!(
            rep.novelty_status,
            ConstructNoveltyStatus::AlreadySolved,
            "{case_name}: AFDB / >20% X hit must never suppress 2SRC promotion"
        );
        assert_eq!(
            rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
            Some("2SRC"),
            "{case_name}: clean experimental 2SRC must rank #1"
        );
    }
}

#[test]
fn wave4c_r3_unmodeled_cryoem_dimer_never_short_circuits_clean_heterodimer_catalog() {
    let tmp = tempfile::tempdir().expect("tempdir r3-hetero");
    let mut paralog_bytes = SRC_LIKE_120.as_bytes().to_vec();
    for (idx, b) in paralog_bytes.iter_mut().enumerate() {
        if idx % 4 == 0 {
            *b = if *b == b'L' { b'V' } else { b'L' };
        }
    }
    let paralog_75 = String::from_utf8(paralog_bytes).expect("ascii");
    let x_tail = "X".repeat(40);
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("SRC_WT", "SRC_WT", SRC_LIKE_120, &[]),
        build_deep_stockholm_cluster("SRC_PAR", "SRC_PAR", &paralog_75, &[]),
    );
    let p3d_chains = vec![
        make_experimental_p3d_chain(
            "9BAD_A",
            Some("9BAD_A"),
            &format!("{SRC_LIKE_120}{x_tail}"),
            3.6,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "9BAD_B",
            Some("9BAD_B"),
            &format!("{paralog_75}{x_tail}"),
            3.6,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "3HET_A",
            Some("SRC_WT"),
            SRC_LIKE_120,
            1.6,
            [0.0; 3],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_p3d_chain(
            "3HET_B",
            Some("SRC_PAR"),
            &paralog_75,
            1.6,
            [0.0, 5.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto, p3d_chains);
    let p3d = svc.structure_vault().expect("p3d");
    let cid_bad_a = p3d
        .resolve_primary_chain_id_for_selector("9BAD_A")
        .expect("9BAD_A")
        .get();
    let cid_bad_b = p3d
        .resolve_primary_chain_id_for_selector("9BAD_B")
        .expect("9BAD_B")
        .get();
    let fasta = format!(">WT\n{SRC_LIKE_120}\n>PAR\n{paralog_75}\n");
    let mut bad_only_hits = ChainStructuralHitCsr::with_chain_capacity(2);
    bad_only_hits.push_chain_hits(vec![mk_homolog_hit(
        cid_bad_a, "9BAD_A", 100, 100, 120, 0.99,
    )]);
    bad_only_hits.push_chain_hits(vec![mk_homolog_hit(
        cid_bad_b, "9BAD_B", 100, 100, 120, 0.99,
    )]);
    let rep = run_core_audit_with_hits(&svc, &fasta, &bad_only_hits);
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top_asm = rep.shared_pdb_assemblies.first().expect("clean 3HET");
    assert_eq!(top_asm.pdb_id, "3HET");
    assert_eq!(top_asm.subunit_mappings.len(), 2);
}

#[test]
fn commit11_his_tev_and_sumo_tagged_wt_batch_zero_penalty_and_chains0_anchor() {
    // 1. Even when a PDB-derived cluster centroid carries an N-terminal His6-TEV tag,
    //    `His6-TEV-GFP` and `His6-SUMO-GFP` in a bare-WT-anchored batch MUST peel to WT GFP
    //    with `mutated_sites == 0`, `delta_log_odds ≈ 0.0`, and `top_defect == "WT"`.
    let tmp = tempfile::tempdir().expect("tempdir commit11 batch");
    let his_tev_gfp = format!("MGSSHHHHHHSSGENLYFQG{CANONICAL_GFP}");
    let his_sumo_gfp = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}{CANONICAL_GFP}");
    let gfp_y67a = mutate_ascii(CANONICAL_GFP, &[(66, b'A')]);
    let sto_tagged_cent =
        build_deep_stockholm_cluster("GFP_TAGGED_CENT", "PDB_HIS_GFP", &his_tev_gfp, &[86]);
    let svc = build_service_with_sto_and_p3d(tmp.path(), &sto_tagged_cent, Vec::new());

    let batch = vec![
        format!("WT_GFP:{CANONICAL_GFP}"),
        format!("Y67A:{gfp_y67a}"),
        format!("His6_TEV_GFP:{his_tev_gfp}"),
        format!("His6_SUMO_GFP:{his_sumo_gfp}"),
    ];
    let wt_fasta = format!(">WT_GFP\n{CANONICAL_GFP}");
    let mut q = ConstructAuditQuery::new(&wt_fasta);
    q.batch_construct_seqs = Some(&batch);
    let rep = svc.audit_construct(&q).expect("tagged batch audit");
    let lb = rep.batch_leaderboard.as_ref().expect("leaderboard");
    for lbl in ["WT_GFP", "His6_TEV_GFP", "His6_SUMO_GFP"] {
        let row = lb
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect("tagged row");
        assert_eq!(
            row.mutated_sites, 0,
            "{lbl} must have 0 mutated_sites vs bare WT parent (got {})",
            row.mutated_sites
        );
        assert!(
            row.delta_log_odds.abs() < 1e-4,
            "{lbl} must incur 0 tag deletion penalty (got {})",
            row.delta_log_odds
        );
        assert_eq!(row.top_defect, "WT", "{lbl} top_defect must be WT");
    }

    // 1b. Cold-batch mode (`fasta_or_seq == ""`) against the SAME PDB-contaminated His6-TEV
    //     centroid must ALSO peel His6-TEV-GFP cleanly with 0 mutated_sites and delta_log_odds ≈ 0!
    let mut q_tagged_cold = ConstructAuditQuery::new("");
    q_tagged_cold.batch_construct_seqs = Some(&batch);
    let rep_tagged_cold = svc
        .audit_construct(&q_tagged_cold)
        .expect("cold tagged batch");
    let lb_cold = rep_tagged_cold
        .batch_leaderboard
        .as_ref()
        .expect("cold leaderboard");
    for lbl in ["WT_GFP", "His6_TEV_GFP", "His6_SUMO_GFP"] {
        let row = lb_cold
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect("cold tagged row");
        assert_eq!(
            row.mutated_sites, 0,
            "cold-batch {lbl} vs His6-TEV centroid must have 0 mutated_sites (got {})",
            row.mutated_sites
        );
        assert!(
            row.delta_log_odds.abs() < 1e-4,
            "cold-batch {lbl} vs His6-TEV centroid must incur 0 tag penalty (got {})",
            row.delta_log_odds
        );
    }

    // 2. INV-BATCH-ANCHOR-2: In cold batch mode (`fasta_or_seq == ""`), when `construct_seqs[0]`
    //    belongs to the winning modal cluster, `chains[0]` MUST stay anchored on `construct_seqs[0]`
    //    even if a later candidate (`construct_seqs[1]`) has higher identity to the cluster centroid.
    let tmp_cold = tempfile::tempdir().expect("tempdir commit11 cold");
    let sto_clean = build_deep_stockholm_cluster("GFP_WT", "P42212", CANONICAL_GFP, &[66]);
    let svc_cold = build_service_with_sto_and_p3d(tmp_cold.path(), &sto_clean, Vec::new());
    let user_parent_mut = mutate_ascii(CANONICAL_GFP, &[(10, b'A'), (11, b'A')]);
    let cold_batch = vec![
        format!(">user_parent_anchor\n{user_parent_mut}"),
        format!(">closer_centroid_variant\n{CANONICAL_GFP}"),
        format!(">his_tev_user_parent\nMGSSHHHHHHSSGENLYFQG{user_parent_mut}"),
    ];
    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&cold_batch);
    let rep_cold = svc_cold.audit_construct(&q_cold).expect("cold anchor");
    assert_eq!(
        rep_cold.chains[0].header, "user_parent_anchor",
        "cold batch must preserve chains[0] anchored on construct_seqs[0] when it belongs to modal cluster"
    );
}

#[test]
fn commit11_dms_cofactor_pocket_lock_propagates_across_bare_and_tagged_frames() {
    use std::fmt::Write as _;

    // Realistic CAH2-like Zn2+ triad (`H50/H52/H54`, 0-based `49/51/53`) conserved in 14/17
    // (~82%) homologs: high enough to pass 3D holo pocket validation, yet below pure-MSA
    // ultraconservation (`INV-DMS-COFACTOR-LOCK-1`).
    let tmp = tempfile::tempdir().expect("tempdir commit11 dms lock");
    let wt_zn = mutate_ascii(CANONICAL_GFP, &[(49, b'H'), (51, b'H'), (53, b'H')]);
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID ZN_ENZYME\nP00918 {wt_zn}\n");
    let alts = b"DEKRNQSTAVIL";
    let base_bytes = wt_zn.as_bytes();
    for row in 1..=16usize {
        let mut s = base_bytes.to_vec();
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
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "ZN_HOM_{row:02} {s_str}");
    }
    sto.push_str("//\n");

    let holo_chain = make_experimental_p3d_chain(
        "9ZNA_A",
        Some("P00918"),
        &wt_zn,
        1.5,
        [0.0, 0.0, 0.0],
        vec![CofactorCode::from_ascii_const(b"ZN")],
        vec![49, 51, 53],
    );
    let svc_holo = build_service_with_sto_and_p3d(tmp.path(), &sto, vec![holo_chain]);
    let svc_apo = build_service_with_sto_and_p3d(tmp.path(), &sto, Vec::new());

    // 1. Apo construct: position 50 is NOT locked by MSA alone -> locked_columns_count == 0.
    let apo_fasta = format!(">ZN_APO\n{wt_zn}");
    let mut q_apo = ConstructAuditQuery::new(&apo_fasta);
    q_apo.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(50, 50);
    let rep_apo = svc_apo.audit_construct(&q_apo).expect("apo dms");
    let dms_apo = rep_apo.dms_window.as_ref().expect("apo dms_window");
    assert_eq!(dms_apo.locked_columns_count, 0);
    assert!(
        dms_apo.top_single_mutants.iter().all(|m| !m.ultraconserved),
        "apo column 50 must not be locked"
    );

    // 2. Holo bare construct: verified 3D ZN contact at pos 50 locks DMS column 50!
    let holo_fasta = format!(">ZN_HOLO\n{wt_zn}");
    let mut q_holo = ConstructAuditQuery::new(&holo_fasta);
    q_holo.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(50, 50);
    let rep_holo = svc_holo.audit_construct(&q_holo).expect("holo dms");
    let dms_holo = rep_holo.dms_window.as_ref().expect("holo dms_window");
    assert_eq!(dms_holo.window_cols, 1);
    assert_eq!(dms_holo.locked_columns_count, 1);
    assert_eq!(dms_holo.mutable_columns_count, 0);
    assert_eq!(
        dms_holo.locked_columns_hex.as_deref(),
        Some("0x0000000000000001")
    );
    assert!(
        dms_holo.top_single_mutants.is_empty(),
        "INV-DMS-LOCKED-FILTER-4: 100%-locked verified 3D cofactor-contact window must emit empty top_single_mutants: {:?}",
        dms_holo.top_single_mutants
    );

    // 3. Holo His6-TEV-tagged construct (+20 aa shift): pos 50 sits at expressed pos 70!
    let tagged_seq = format!("MGSSHHHHHHSSGENLYFQG{wt_zn}");
    let tag_fasta = format!(">HIS_TEV_ZN\n{tagged_seq}");
    let mut q_tag = ConstructAuditQuery::new(&tag_fasta);
    q_tag.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(70, 70);
    let rep_tag = svc_holo.audit_construct(&q_tag).expect("tagged holo dms");
    let dms_tag = rep_tag.dms_window.as_ref().expect("tagged dms_window");
    assert_eq!(dms_tag.locked_columns_count, 1);
    assert_eq!(dms_tag.mutable_columns_count, 0);
    assert_eq!(
        dms_tag.locked_columns_hex.as_deref(),
        Some("0x0000000000000001")
    );
    assert!(
        dms_tag.top_single_mutants.is_empty(),
        "INV-DMS-LOCKED-FILTER-4: tagged expressed pos 70 inherits verified 3D cofactor lock and excludes locked mutants cleanly: {:?}",
        dms_tag.top_single_mutants
    );
}
