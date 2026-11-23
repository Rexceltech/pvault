//! Wave 1 Lane A (`audit-wave1-lane-a`) verification suite:
//! 1. Information-theoretic nucleotide detector (`INV-W1A-NT-INFO-1`).
//! 2. 3-layer `X`/UNK guard (`INV-W1A-X-GUARD-3LAYER-2`).
//! 3. Iterative N-terminal cleavage peel (`INV-W1A-ITERATIVE-N-PEEL-3`).
//! 4. Conserved-terminus `C-tag` (`EPEA`) guard (`INV-W1A-CONSERVED-CTAG-4`).
//! 5. Robust modal-cluster cold batch seeding (`INV-W1A-MODAL-BATCH-SEED-5`).
//! 6. Parser hygiene — Unicode scalar counts & non-colliding `EMPTY_SEQUENCE` labels (`INV-W1A-PARSER-HYGIENE-6`).

use super::super::*;
use super::fixtures::build_wave6_p3d_vault_chain;
use pvault_core::biophysics::{ConstructDiagnosticSeverity, ConstructPreFlightStatus};
use pvault_core::types::{ClusterId, CofactorCode, ConstructPos1, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

const CANONICAL_SUMO: &str = "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";

const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

const SYUA_HUMAN_WT: &str = concat!(
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQK",
    "TVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
);

/// Winter flounder Type I antifreeze protein (`P04002`, Ala/Thr-rich helix).
const P04002_ANTIFREEZE: &str =
    "MALSLFTVGQLIFLFWTMRITEASPDPAAKAAPAAAAAPAAAAPAAAAPAAAATAAAATAAAATAAAATAAAATAAAKAA";

fn build_service_with_stockholm_and_p3d(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("wave1a.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave1a.p3d");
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

fn mutate_ascii_seq(seq: &str, muts: &[(usize, u8)]) -> String {
    let mut bytes = seq.as_bytes().to_vec();
    for &(idx0, aa) in muts {
        bytes[idx0] = aa;
    }
    String::from_utf8(bytes).expect("ascii")
}

#[test]
fn wave1a_req1_information_theoretic_nucleotide_detector() {
    let has_nt_error = |fasta: &str| {
        parse_audit_chains_tolerant(fasta)
            .diagnostics
            .iter()
            .any(|d| {
                d.code.as_str() == "NUCLEOTIDE_LIKE_SEQUENCE"
                    && d.severity == ConstructDiagnosticSeverity::Error
            })
    };

    // True positives: 18-bp DNA, 39-bp DNA, 39-bp RNA, and 50-bp DNA with a single N wildcard
    assert!(
        has_nt_error(">dna_18\nATGGCCATTGTAATGGGC"),
        "18-bp DNA must be flagged NUCLEOTIDE_LIKE_SEQUENCE"
    );
    assert!(
        has_nt_error(">dna_39\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"),
        "39-bp DNA must be flagged NUCLEOTIDE_LIKE_SEQUENCE"
    );
    assert!(
        has_nt_error(">rna_39\nAUGGCCAUUGUAAUGGGCCGCUGAAAGGGUGCCCGAUAG"),
        "39-bp RNA must be flagged NUCLEOTIDE_LIKE_SEQUENCE"
    );
    assert!(
        has_nt_error(">dna_50_with_n\nATGGCCATTGTAATGGGCCGCTGNAAAGGGTGCCCGATAGATGGCCATTG"),
        "50-bp DNA with 1 N must be flagged NUCLEOTIDE_LIKE_SEQUENCE"
    );

    // True negatives: homopolymers, 2-letter repeats, poly-Asn, P04002 antifreeze, short (< 30 aa)
    // Met-initiated Ala/Gly/Thr/Cys peptides, genuine long Met-initiated proteins with non-NT AAs,
    // and < 15-bp strings.
    // True positive (`INV-P1-6-M-PREFIX-NT`): long (>= 30 aa) Met-prefixed balanced DNA (`M` + 100% ACGT).
    let poly_c = "C".repeat(100);
    let poly_g = "G".repeat(100);
    let repeat_ag = "AG".repeat(50);
    let poly_n = "N".repeat(50);
    let met_short = "MAAAGTGCAATAAAGTGCAAT";
    let met_long_protein = format!("M{}", "AGTGCAATCSG".repeat(6));
    let met_long_dna = format!("M{}", "AGTGCAATCCG".repeat(6));

    assert!(
        !has_nt_error(&format!(">poly_c\n{poly_c}")),
        "100x C must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">poly_g\n{poly_g}")),
        "100x G must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">repeat_ag\n{repeat_ag}")),
        "2-letter AG repeat (H = 1.0 bit) must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">poly_n\n{poly_n}")),
        "50x N (poly-Asn) must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">P04002\n{P04002_ANTIFREEZE}")),
        "P04002 antifreeze protein must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">met_short\n{met_short}")),
        "Met-initiated short (< 30 aa) Ala/Gly/Thr peptide must NOT be flagged as DNA"
    );
    assert!(
        !has_nt_error(&format!(">met_long_protein\n{met_long_protein}")),
        "Met-initiated long protein with non-NT Ser residues (< 98% ACGT) must NOT be flagged as DNA"
    );
    assert!(
        has_nt_error(&format!(">met_long_dna\n{met_long_dna}")),
        "Met-prefixed long (>= 30 aa) balanced ACGT DNA must be flagged NUCLEOTIDE_LIKE_SEQUENCE (P1-6)"
    );
    assert!(
        !has_nt_error(">short_14\nATGGCCATTGTAAT"),
        "14-bp string (< 15) must NOT be flagged as DNA"
    );
}

#[test]
fn wave1a_req2_three_layer_x_unk_guard_blocks_poly_unk_and_cofactor_hallucination() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Build a synthetic cryo-EM poly-UNK chain (`7VD5_1`-style) carrying a bound CLA cofactor
    let poly_x_60 = "X".repeat(60);
    let (_, mut unk_chain) = build_wave6_p3d_vault_chain("7VD5_1", &poly_x_60, 1..=60, (0, 60));
    unk_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"CLA")];
    unk_chain.cofactor_contact_positions = (10..20).collect();

    // Also build a 100-aa canonical protein with two candidate `.p3d` chains:
    //   - `9BAD_A` has 21 X residues (`21% > 20%`, MUST be rejected)
    //   - `9OK1_A` has 20 X residues (`20% <= 20%`, MUST be accepted)
    let prot_100 = &CANONICAL_EGFP[..100];
    let seq_21_x = format!("{}{}", "X".repeat(21), &prot_100[21..]);
    let seq_20_x = format!("{}{}", "X".repeat(20), &prot_100[20..]);
    let (_, bad_21_chain) = build_wave6_p3d_vault_chain("9BAD_A", &seq_21_x, 1..=100, (0, 100));
    let (_, ok_20_chain) = build_wave6_p3d_vault_chain("9OK1_A", &seq_20_x, 1..=100, (0, 100));

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GFP_Dom\nP42212 {prot_100}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Unk_Trap\n7VD5_1 {poly_x_60}\n//\n"
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, vec![unk_chain, bad_21_chain]);

    // 1. Layer 1 + Layer 2 + Layer 3: 30x X must error, short-circuit cleanly, and NEVER match
    //    `7VD5_1` or hallucinate Chlorophyll A (`CLA`).
    let poly_x_30 = "X".repeat(30);
    let x_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">poly_x\n{poly_x_30}")))
        .expect("audit 30x X");
    assert_eq!(x_rep.status, ConstructPreFlightStatus::Error);
    assert_eq!(x_rep.chains.len(), 1);
    assert!(
        x_rep
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "AMBIGUOUS_RESIDUE_SEQUENCE"
                && d.severity == ConstructDiagnosticSeverity::Error),
        "30x X must emit AMBIGUOUS_RESIDUE_SEQUENCE Error: {:?}",
        x_rep.diagnostics
    );
    let x_ch = &x_rep.chains[0];
    assert_eq!(x_ch.matched_accession, None);
    assert!(
        x_ch.surface_audit.is_none(),
        "30x X must never attach a 3D template"
    );
    assert!(
        x_ch.cofactors.is_empty() && x_rep.cofactors.is_empty(),
        "30x X must never hallucinate CLA cofactors: {:?}",
        x_ch.cofactors
    );
    assert_eq!(
        x_ch.cleavage_profile.mature_n_degron.recommendation,
        "Skipped: sequence contains excessive ambiguous residues (X/B/Z/J/O)."
    );
    assert!(!format!("{x_rep:?}").contains('\0'));

    // 2. Boundary check on `< 15` canonical residues when `len >= 15 && ambiguous_count > 0`
    let fourteen_a_one_x = format!("{}X", "A".repeat(14));
    let p_err = parse_audit_chains_tolerant(&format!(">len15_14canon\n{fourteen_a_one_x}"));
    assert!(
        p_err
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "AMBIGUOUS_RESIDUE_SEQUENCE"
                && d.severity == ConstructDiagnosticSeverity::Error),
        "14 canonical + 1 X (len=15) must emit AMBIGUOUS_RESIDUE_SEQUENCE Error"
    );
    let fifteen_a_one_x = format!("{}X", "A".repeat(15));
    let p_warn = parse_audit_chains_tolerant(&format!(">len16_15canon\n{fifteen_a_one_x}"));
    assert!(
        p_warn
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "AMBIGUOUS_RESIDUE_DETECTED"
                && d.severity == ConstructDiagnosticSeverity::Warning)
            && !p_warn
                .diagnostics
                .iter()
                .any(|d| d.code.as_str() == "AMBIGUOUS_RESIDUE_SEQUENCE"),
        "15 canonical + 1 X (len=16) must stay Warning AMBIGUOUS_RESIDUE_DETECTED"
    );

    // 3. Layer 3 `.p3d` > 20% X rejection: pinned `9BAD_A` (21% X) MUST be rejected
    let rep_21 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">9BAD_A\n{prot_100}")))
        .expect("audit with 21% X pinned template");
    assert!(
        rep_21.chains[0].surface_audit.is_none(),
        "21% X .p3d template must be rejected by Layer 3 (> 20% X guard)"
    );

    // Exact 20% X (`9OK1_A`, 20/100 X) MUST be accepted
    let tmp_ok = tempfile::tempdir().expect("tempdir ok");
    let svc_ok = build_service_with_stockholm_and_p3d(tmp_ok.path(), &sto, vec![ok_20_chain]);
    let rep_20 = svc_ok
        .audit_construct(&ConstructAuditQuery::new(&format!(">9OK1_A\n{prot_100}")))
        .expect("audit with 20% X pinned template");
    assert!(
        rep_20.chains[0].surface_audit.is_some(),
        "20% X .p3d template (<= 20% boundary) must be accepted"
    );

    // 4. Mixed valid protein + poly-X multimer: valid protein audits cleanly while poly-X short-circuits
    let mixed_fasta = format!(">valid_gfp\n{prot_100}\n>junk_x\n{poly_x_30}");
    let mixed_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&mixed_fasta))
        .expect("audit mixed valid + poly-X");
    assert_eq!(mixed_rep.chains.len(), 2);
    assert_eq!(
        mixed_rep.chains[0].matched_accession.as_deref(),
        Some("P42212")
    );
    assert_eq!(mixed_rep.chains[1].matched_accession, None);
    assert!(mixed_rep.chains[1].cofactors.is_empty());
}

#[test]
fn wave1a_req3_iterative_n_terminal_cleavage_peel_his6_sumo_tev_gfp() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_Fam\nP42212 {CANONICAL_EGFP}\n//\n");
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // Exact 118-aa His6-SUMO prefix (`20-aa His6 leader + 98-aa SUMO ending in ...REQIGG` at pos 118)
    // followed immediately by `ENLYFQG` (`119..=125`) and `GFP` (`126..`).
    let his_sumo_prefix = format!("MGSSHHHHHHSSGLVPRGSH{CANONICAL_SUMO}");
    assert_eq!(his_sumo_prefix.len(), 118);
    let construct = format!("{his_sumo_prefix}ENLYFQG{CANONICAL_EGFP}");

    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&construct))
        .expect("audit His6-SUMO-TEV-GFP");
    assert_eq!(rep.chains.len(), 1);
    let ch = &rep.chains[0];
    let cp = &ch.cleavage_profile;

    assert_eq!(ch.matched_accession.as_deref(), Some("P42212"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
            && cp
                .detected_tags
                .iter()
                .any(|t| t.display_string() == "N-term SUMO"),
        "Both N-term His-tag and N-term SUMO must be recorded: {:?}",
        cp.detected_tags
    );
    assert_eq!(
        cp.protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)")
    );
    assert_eq!(cp.cleavage_pos.map(ConstructPos1::get), Some(124));
    assert_eq!(
        cp.mature_span.map(|s| s.start_1based()),
        Some(125),
        "mature_span must start at TEV P1' Gly125 (not Glu119)"
    );
    assert_eq!(
        cp.target_core_span.map(|s| s.start_1based()),
        Some(126),
        "target_core_span must start at GFP Met126"
    );
    assert_eq!(cp.neo_n_terminus, 'G');
    assert!(!cp.nt_pyroglutamate_risk);
    assert!(
        !rep.diagnostics
            .iter()
            .any(|d| d.code.as_str() == "NEO_NTERM_PYROGLUTAMATE"),
        "Must not emit false NEO_NTERM_PYROGLUTAMATE on E119: {:?}",
        rep.diagnostics.iter().map(|d| &d.code).collect::<Vec<_>>()
    );
    assert!(
        !rep.diagnostics
            .iter()
            .any(|d| d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
                && d.severity == ConstructDiagnosticSeverity::Warning),
        "Must not emit false N_DEGRON_HALF_LIFE_RISK Warning on EN: {:?}",
        rep.diagnostics
            .iter()
            .map(|d| (&d.code, d.severity))
            .collect::<Vec<_>>()
    );
}

#[test]
fn wave1a_req4_conserved_cterm_ctag_guard_syua_wt_a53t_vs_engineered_gfp_epea() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Diverged ortholog centroid (`uniref30`-style, 8 internal substitutions + native `...DPEA`
    //    3/4 = 75% C-terminal conservation) so NEITHER `SYUA_HUMAN` WT nor `SYUA A53T` gets
    //    `ExactMemberMatchFrame::FullLengthVerbatim`.
    let syua_ortholog_centroid = mutate_ascii_seq(
        SYUA_HUMAN_WT,
        &[
            (10, b'R'),
            (20, b'S'),
            (35, b'A'),
            (50, b'Q'),
            (70, b'A'),
            (95, b'N'),
            (110, b'D'),
            (136, b'D'), // EPEA -> DPEA (3/4 = 75% aligned flush identity)
        ],
    );
    let syua_a53t = mutate_ascii_seq(SYUA_HUMAN_WT, &[(52, b'T')]);

    // 2. GFP cluster with 10 members: centroid + 8 native `...LYK` members + 1 recombinant
    //    contaminant ending in `...LYKEPEA` (1/10 = 10% < 50% consensus).
    let gfp_epea = format!("{CANONICAL_EGFP}EPEA");
    let mut gfp_sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_Fam\nP42212 {CANONICAL_EGFP}----\n");
    for i in 1..=8 {
        let mut_gfp = mutate_ascii_seq(CANONICAL_EGFP, &[(10 + i * 5, b'A')]);
        let _ = std::fmt::Write::write_fmt(&mut gfp_sto, format_args!("GFP_M{i} {mut_gfp}----\n"));
    }
    let _ = std::fmt::Write::write_fmt(&mut gfp_sto, format_args!("GFP_CONTAM {gfp_epea}\n//\n"));

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Synuclein_UniRef\nSYUA_ORTH {syua_ortholog_centroid}\n//\n{gfp_sto}"
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // SYUA WT against diverged ortholog centroid suppresses C-term C-tag
    let rep_wt = svc
        .audit_construct(&ConstructAuditQuery::new(SYUA_HUMAN_WT))
        .expect("audit SYUA WT");
    assert!(
        !rep_wt.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag"),
        "SYUA WT on diverged ortholog centroid must suppress C-term C-tag: {:?}",
        rep_wt.chains[0].cleavage_profile.detected_tags
    );

    // SYUA A53T mutant against diverged ortholog centroid suppresses C-term C-tag
    let rep_a53t = svc
        .audit_construct(&ConstructAuditQuery::new(&syua_a53t))
        .expect("audit SYUA A53T");
    assert!(
        !rep_a53t.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag"),
        "SYUA A53T must suppress C-term C-tag: {:?}",
        rep_a53t.chains[0].cleavage_profile.detected_tags
    );

    // Engineered GFP-EPEA MUST still detect C-term C-tag despite single contaminant in cluster
    let rep_gfp = svc
        .audit_construct(&ConstructAuditQuery::new(&gfp_epea))
        .expect("audit GFP-EPEA");
    assert!(
        rep_gfp.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag"),
        "Engineered GFP-EPEA must still detect C-term C-tag: {:?}",
        rep_gfp.chains[0].cleavage_profile.detected_tags
    );

    // 3. C-extended centroid (`SYUA + 3-aa tail`) with majority (>= 50%) native EPEA members
    let tmp_ext = tempfile::tempdir().expect("tempdir ext");
    let syua_ext = format!("{SYUA_HUMAN_WT}GGG");
    let syua_m1 = mutate_ascii_seq(SYUA_HUMAN_WT, &[(15, b'A')]);
    let syua_m2 = mutate_ascii_seq(SYUA_HUMAN_WT, &[(25, b'S')]);
    let sto_ext = format!(
        "# STOCKHOLM 1.0\n#=GF ID Synuclein_Ext\n\
         SYUA_EXT {syua_ext}\n\
         SYUA_M1 {syua_m1}---\n\
         SYUA_M2 {syua_m2}---\n//\n"
    );
    let svc_ext = build_service_with_stockholm_and_p3d(tmp_ext.path(), &sto_ext, Vec::new());
    let rep_ext = svc_ext
        .audit_construct(&ConstructAuditQuery::new(&syua_a53t))
        .expect("audit SYUA A53T against C-extended centroid");
    assert!(
        !rep_ext.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag"),
        "Majority EPEA cluster members must suppress C-term C-tag even when centroid is C-extended: {:?}",
        rep_ext.chains[0].cleavage_profile.detected_tags
    );
}

#[test]
fn wave1a_req5_modal_cluster_cold_batch_seeding_and_explicit_cluster_preservation() {
    let tmp = tempfile::tempdir().expect("tempdir");

    let fam_a_wt = CANONICAL_EGFP;
    let fam_a_m1 = mutate_ascii_seq(fam_a_wt, &[(20, b'A')]);
    let fam_a_m2 = mutate_ascii_seq(fam_a_wt, &[(40, b'A'), (60, b'A')]);
    let fam_a_m3 = mutate_ascii_seq(fam_a_wt, &[(80, b'A'), (100, b'A'), (120, b'A')]);

    let fam_b_wt = SYUA_HUMAN_WT;
    let fam_b_m1 = mutate_ascii_seq(fam_b_wt, &[(12, b'A')]);
    let fam_b_m2 = mutate_ascii_seq(fam_b_wt, &[(24, b'A')]);

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA_GFP\n\
         A_WT {fam_a_wt}\nA_M1 {fam_a_m1}\nA_M2 {fam_a_m2}\nA_M3 {fam_a_m3}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB_SYUA\n\
         B_WT {fam_b_wt}\nB_M1 {fam_b_m1}\nB_M2 {fam_b_m2}\n//\n"
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // Outlier de-novo sequence at index 0 + single FamB contaminant + 3 FamA variants (with highest-id at index 3)
    let outlier = "W".repeat(80);
    let batch = [
        format!(">denovo_outlier\n{outlier}"),
        format!(">famB_single\n{fam_b_wt}"),
        format!(">famA_triple_mut\n{fam_a_m3}"),
        format!(">famA_best_wt\n{fam_a_wt}"),
        format!(">famA_single_mut\n{fam_a_m1}"),
    ];
    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&batch);
    let rep = svc
        .audit_construct(&q_cold)
        .expect("cold modal batch seeding must recover FamA despite outlier at index 0");

    assert_eq!(rep.chains.len(), 1);
    assert_eq!(
        rep.chains[0].cluster_id,
        Some(0),
        "Modal cluster FamA (3 votes) must beat FamB (1 vote) and de-novo outlier (0 votes)"
    );
    assert_eq!(
        rep.chains[0].header, "famA_best_wt",
        "chains[0] must use highest-identity submitted batch construct label, NOT cluster_0_centroid"
    );
    assert_eq!(rep.chains[0].seq_len, fam_a_wt.len());
    let lb = rep
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard must be populated");
    assert_eq!(lb.len(), 5);

    // Explicit `cluster_selector` + empty `fasta_or_seq` must preserve `cluster_<id>_centroid` seeding
    let mut q_explicit = ConstructAuditQuery::new("");
    q_explicit.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(1).expect("cid 1")));
    let rep_explicit = svc
        .audit_construct(&q_explicit)
        .expect("explicit cluster_id + empty fasta must seed centroid");
    assert_eq!(rep_explicit.chains.len(), 1);
    assert_eq!(rep_explicit.chains[0].header, "cluster_1_centroid");
    assert_eq!(rep_explicit.chains[0].cluster_id, Some(1));
}

#[test]
fn wave1a_req6_parser_hygiene_unicode_scalar_count_and_non_colliding_empty_record() {
    // 1. Unicode scalar counting: `123🧬` is 4 scalar values (NOT 7 UTF-8 bytes)
    let parsed_uni = parse_audit_chains_tolerant(">uni_chain\n123🧬MKLAFVGSTWY");
    assert_eq!(parsed_uni.chains.len(), 1);
    let stripped_diag = parsed_uni
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "NON_IUPAC_CHARACTERS_STRIPPED")
        .expect("NON_IUPAC_CHARACTERS_STRIPPED diagnostic");
    assert!(
        stripped_diag
            .message
            .contains("Ignored 4 non-canonical character(s)"),
        "123🧬 must report 4 stripped Unicode scalar characters, got: {}",
        stripped_diag.message
    );

    // 2. Mixed empty + valid FASTA records: non-colliding record label
    let parsed_mixed = parse_audit_chains_tolerant(">empty_first\n\n>valid_second\nMKLAFVGSTWY");
    assert_eq!(parsed_mixed.chains.len(), 1);
    assert_eq!(parsed_mixed.chains[0].header, "valid_second");
    assert_eq!(parsed_mixed.chains[0].chain_id, 0);
    let empty_diag = parsed_mixed
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "EMPTY_SEQUENCE")
        .expect("EMPTY_SEQUENCE diagnostic");
    assert_eq!(empty_diag.chain_id, None);
    assert_eq!(empty_diag.chain_header.as_deref(), Some("empty_first"));
    assert_eq!(
        empty_diag.message,
        "FASTA record #1 ('empty_first') contains zero canonical amino acid residues."
    );
}
