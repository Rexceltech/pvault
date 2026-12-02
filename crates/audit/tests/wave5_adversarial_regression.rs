//! Wave 5B self-contained cross-lane integration regression suite for `pvault-audit`.
//!
//! Locks down Wave 3–4 cross-lane interactions end-to-end through the public
//! `VaultService::audit_construct` API using purely synthetic in-tempdir `.pvault` / `.p3d`
//! vaults (zero dependency on production `/data/*.pvault` corpora):
//! 1. 4-tag cargo normalization (`WT`, `His6-TEV`, `His6-SUMO`, `C-TEV-His6`) + parent-anchored
//!    and unanchored buried-core ΔE sabotage sensitivity vs. WT specificity.
//! 2. 3D DOMAK bisected globular domain detection (`TRUNCATED_GLOBULAR_DOMAIN`) vs. intact domain.
//! 3. Intent-safe `Secreted`/`Membrane` cropping (no SP-only crop, native SP retention on Type-I
//!    TM excision, `Membrane` TM preservation) + rescue variant composition onto recommended crop.
//! 4. Wootton–Federhen SEG entropy gate (`A*80`, `G*60`, `C*80`, `His6-TEV-C*80`), poly-`ALA`
//!    cryo-EM template rejection, and `Q*50` / `His6-TEV-Q*50` expressed-frame `POLY_GLN_AMYLOID_RISK`.
//! 5. Unified `ResolvedTemplateCatalog` (`AlreadySolved` + `surface_audit.template_coverage_pct`)
//!    on neutral-header monomers and heterodimers (permutation-invariant).
//! 6. 12-copy flat-titration homomer `COMPLEX_BUFFER_PH_CONFLICT` homomer-safe remediation and
//!    12-chain `MULTIMER_COMPARTMENT_CONFLICT` (`Error`).

#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{
    CofactorProvenance, ConstructAuditQuery, ConstructNoveltyStatus, VaultAuditExt,
    check_report_coherence,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructPreFlightStatus, TopologySpanKind,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, ConstructSpan1, ExperimentalResolution, Residue,
    StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, OnceLock};

const HIS6_TEV_PREFIX: &str = "MGSSHHHHHHSSGENLYFQG";
const HIS6_SUMO_PREFIX: &str = concat!(
    "MGSSHHHHHHSSG",
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG"
);
const C_TEV_HIS6_SUFFIX: &str = "ENLYFQGHHHHHH";

/// Canonical GFP-like 239-aa sequence (distinct acidic pI ~5.67, buffer-clear at pH 7.4).
const CANONICAL_GFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

/// Human Ubiquitin monomer (76 aa, flat Bjellqvist titration curve across pH 6.00..=8.50).
const UBQ_MONOMER_76: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

/// Clean von Heijne 20-aa eukaryotic signal peptide (Ala-X-Ala cleavage after pos 20).
const SIGNAL_PEPTIDE_20: &str = "MKWVTFISLLFLFSSAYSAQ";

/// Clean 22-aa Hessa hydrophobic transmembrane alpha-helix (`DeltaG_app << 0`).
const HESSA_TM_22: &str = "IIVLLVLLVLLVLLVLLVLLII";

/// Compact 110-aa Fab light chain & 115-aa Fab heavy chain for neutral-header heteromer tests.
const FAB_L_110: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQP",
    "EDFATYYCQQHYTTPPTFGQGTKVEIKRTV"
);
const FAB_H_115: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
    "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTL"
);

/// Compact 120-aa Src-like monomer sequence.
const SRC_LIKE_120: &str = concat!(
    "MGSSKSKPKDPSQRRRSLEPPDSTHHGGFPASQTPNKTAAPDTHRTPSRSFGTVATEPKLFGGFNTSDTVTSPQRAGPLA",
    "GGVTTFVALYDYESRTETDLSFKKGERLQIVNNTEGDW"
);

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn compact_alpha_hairpin_turn() -> [(f32, f32, f32); 3] {
    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let pi = std::f32::consts::PI;
        let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
        let dummy = vec![Residue::A; 54];
        let mut best_contacts = 0usize;
        let mut best_turn = [
            (-90.0_f32.to_radians(), 120.0_f32.to_radians(), pi),
            (60.0_f32.to_radians(), 30.0_f32.to_radians(), pi),
            (-100.0_f32.to_radians(), 130.0_f32.to_radians(), pi),
        ];
        for phi1 in [-120_i32, -80, 60] {
            for psi1 in [-30_i32, 90, 140] {
                for phi2 in [-100_i32, 60, 90] {
                    for psi2 in [-30_i32, 30, 120] {
                        let mut angles = vec![helix; 54];
                        angles[25] = ((phi1 as f32).to_radians(), (psi1 as f32).to_radians(), pi);
                        angles[26] = ((phi2 as f32).to_radians(), (psi2 as f32).to_radians(), pi);
                        angles[27] = (-90.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
                        let atoms = synthesize_ideal_backbone(&dummy, &angles);
                        let mut contacts = 0usize;
                        let mut min_d2 = f32::MAX;
                        for i in 0..24 {
                            for j in 30..54 {
                                let dx = atoms[i].ca[0] - atoms[j].ca[0];
                                let dy = atoms[i].ca[1] - atoms[j].ca[1];
                                let dz = atoms[i].ca[2] - atoms[j].ca[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                min_d2 = min_d2.min(d2);
                                if d2 <= 64.0 {
                                    contacts += 1;
                                }
                            }
                        }
                        if min_d2 >= 14.0 && contacts > best_contacts {
                            best_contacts = contacts;
                            best_turn = [angles[25], angles[26], angles[27]];
                            if best_contacts >= 28 {
                                return best_turn;
                            }
                        }
                    }
                }
            }
        }
        best_turn
    })
}

fn compact_globular_angles(len: usize) -> Vec<(f32, f32, f32)> {
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let mut angles = vec![helix; len];
    if len < 30 {
        return angles;
    }
    let turn = compact_alpha_hairpin_turn();
    let stride = if len < 50 { len / 2 } else { 22 };
    let mut pos = stride;
    while pos + 8 < len {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
    angles
}

fn synthesize_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let angles = compact_globular_angles(residues.len());
    synthesize_ideal_backbone(residues, &angles)
}

fn synthesize_core_with_extended_tails(
    residues: &[Residue],
    core_s0: usize,
    core_e0: usize,
) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
    let n = residues.len();
    let s0 = core_s0.min(n);
    let e0 = core_e0.min(n).max(s0);
    let mut angles = vec![ext; n];
    let core_angles = compact_globular_angles(e0 - s0);
    angles[s0..e0].copy_from_slice(&core_angles);
    synthesize_ideal_backbone(residues, &angles)
}

fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base = centroid_seq.as_bytes();
    for row in 1..=20usize {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 7) % 17 == 0 {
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

fn make_experimental_chain(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    translation: [f32; 3],
    cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let mut atoms = synthesize_globular_backbone(&residues);
    for a in &mut atoms {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += translation[0];
            pt[1] += translation[1];
            pt[2] += translation[2];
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
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
            .expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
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

fn make_afdb_core_tail_chain(
    acc: &str,
    seq: &str,
    core_start_1based: usize,
    core_end_1based: usize,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let s0 = core_start_1based.saturating_sub(1);
    let e0 = core_end_1based.min(residues.len());
    let atoms = synthesize_core_with_extended_tails(&residues, s0, e0);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");
    frame.quality_q = (0..residues.len())
        .map(|i| if i >= s0 && i < e0 { 90u8 } else { 32u8 })
        .collect();
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: format!("AFDB {acc}"),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
            .expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 80,
        col1_worst_quality_q: 32,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_synthetic_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("wave5.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave5.p3d");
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

#[test]
fn wave5_crosslane_4tag_normalization_and_parent_anchored_sabotage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("GFP_FAM", "P42212", CANONICAL_GFP, &[56, 64, 65, 66]);
    let p3d = vec![make_experimental_chain(
        "1GFL_A",
        Some("P42212"),
        CANONICAL_GFP,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    )];
    let svc = build_synthetic_service(dir.path(), &sto, p3d);

    let variants = [
        ("WT", CANONICAL_GFP.to_owned()),
        ("His6-TEV", format!("{HIS6_TEV_PREFIX}{CANONICAL_GFP}")),
        ("His6-SUMO", format!("{HIS6_SUMO_PREFIX}{CANONICAL_GFP}")),
        ("C-TEV-His6", format!("{CANONICAL_GFP}{C_TEV_HIS6_SUFFIX}")),
    ];

    let mut base_cid = None;
    let mut base_tpl = None;
    for (name, seq) in &variants {
        let fasta = format!(">query\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.include_epistasis = true;
        let rep = svc.audit_construct(&q).expect("audit tagged variant");
        let ch = &rep.chains[0];
        let tpl = ch
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.clone());
        if let Some(cid) = base_cid {
            assert_eq!(ch.cluster_id, Some(cid), "{name}: cluster_id parity");
            assert_eq!(tpl, base_tpl, "{name}: template_accession parity");
        } else {
            let cid = ch
                .cluster_id
                .expect("WT baseline must resolve synthetic GFP_FAM cluster");
            assert_eq!(
                tpl.as_deref(),
                Some("1GFL_A"),
                "WT baseline must resolve synthetic 1GFL_A template"
            );
            base_cid = Some(cid);
            base_tpl = tpl;
        }
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"),
            "{name}: WT must never emit EVOLUTIONARY_FITNESS_DESTABILIZING"
        );
    }

    // Sabotaged core/chromophore mutant (parent-anchored explicit cluster_selector) MUST escalate!
    let mut sab = CANONICAL_GFP.as_bytes().to_vec();
    sab[56] = b'P';
    sab[64] = b'P';
    sab[65] = b'P';
    sab[66] = b'P';
    let sab_str = String::from_utf8(sab).expect("ascii");
    let sab_fasta = format!(">query\n{sab_str}\n");
    let mut sab_q = ConstructAuditQuery::new(&sab_fasta);
    sab_q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    sab_q.include_epistasis = true;
    let sab_rep = svc.audit_construct(&sab_q).expect("sabotage audit");
    assert_ne!(sab_rep.status, ConstructPreFlightStatus::NoIssuesFound);
    assert!(
        sab_rep.issues.iter().any(|d| {
            d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"
                || d.code.as_str() == "ULTRACONSERVED_VIOLATION"
        }),
        "Sabotaged core mutant must emit fitness/conservation violation: {:?}",
        sab_rep
            .issues
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
}

fn build_dense_globular_lobe(n: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    // Compact Greek-key / barrel-like 3D core where N-half and C-half pack tightly against each
    // other (abundant cross-half Cα <= 8 Å contacts so bisecting 1..70 severs the hydrophobic core).
    let mut atoms = Vec::with_capacity(n);
    let side = 5usize;
    for i in 0..n {
        let raw_layer = i / (side * side);
        let layer = if raw_layer >= 3 {
            5usize.saturating_sub(raw_layer)
        } else {
            raw_layer
        };
        let rem = i % (side * side);
        let row = rem / side;
        let col = rem % side;
        let x_idx = if row.is_multiple_of(2) {
            col
        } else {
            side - 1 - col
        };
        let half_shift = if raw_layer >= 3 { 2.0 } else { 0.0 };
        let ca = [
            origin[0] + (x_idx as f32) * 3.8 + half_shift,
            origin[1] + (row as f32) * 4.0 + half_shift,
            origin[2] + (layer as f32) * 4.2,
        ];
        atoms.push(BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1] + 0.8, ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
            o: [ca[0] + 1.8, ca[1] + 1.6, ca[2]],
            cb: [ca[0], ca[1] - 1.4, ca[2] + 0.5],
        });
    }
    atoms
}

#[test]
fn wave5_crosslane_domak_bisection_vs_intact_globular_domain() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lobe_seq = &CANONICAL_GFP[..140];
    let sto = build_deep_stockholm_cluster("LOBE_DOM", "P42212", lobe_seq, &[]);
    let residues = parse_res(lobe_seq);
    let atoms = build_dense_globular_lobe(residues.len(), [0.0, 0.0, 0.0]);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");
    frame.quality_q = vec![92u8; residues.len()];
    let p3d = vec![P3dChainInput {
        accession: "P42212".to_owned(),
        secondary_accession: Some("P42212".to_owned()),
        description: "Dense globular 140-aa lobe".to_owned(),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
            .expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 92,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }];
    let svc = build_synthetic_service(dir.path(), &sto, p3d);

    let full_fasta = format!(">query\n{lobe_seq}\n");
    let full_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&full_fasta))
        .expect("full audit");
    assert!(
        !full_rep
            .issues
            .iter()
            .any(|d| d.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN"),
        "Intact globular domain must not emit TRUNCATED_GLOBULAR_DOMAIN"
    );

    let half_seq = &lobe_seq[..70];
    let half_fasta = format!(">query\n{half_seq}\n");
    let half_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&half_fasta))
        .expect("bisected audit");
    assert_ne!(
        half_rep.status,
        ConstructPreFlightStatus::NoIssuesFound,
        "half_rep issues: {:?}, surface: {:?}",
        half_rep
            .issues
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>(),
        half_rep.chains[0]
            .surface_audit
            .as_ref()
            .map(|s| (&s.template_accession, s.template_coverage_pct))
    );
    assert!(
        half_rep
            .issues
            .iter()
            .any(|d| d.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN"),
        "50%-bisected globular domain must emit TRUNCATED_GLOBULAR_DOMAIN: {:?}",
        half_rep
            .issues
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn wave5_crosslane_intent_safe_crop_and_rescue_composition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sp_only_seq = format!("{SIGNAL_PEPTIDE_20}{}", &CANONICAL_GFP[..110]);
    let disordered_tail = "GSGSGGSGGSGSGGSGGSGSGGSGGSGSGGSGGSGSGGSGGSGSGGSGGSGSGGSGGSG";
    let type1_seq = format!(
        "{SIGNAL_PEPTIDE_20}{}{HESSA_TM_22}{disordered_tail}",
        &CANONICAL_GFP[..120]
    );
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("SP_ONLY", "Q90001", &sp_only_seq, &[]),
        build_deep_stockholm_cluster("TYPE1_REC", "Q90002", &type1_seq, &[]),
    );
    let p3d = vec![
        make_afdb_core_tail_chain("Q90001", &sp_only_seq, 21, sp_only_seq.len()),
        make_afdb_core_tail_chain("Q90002", &type1_seq, 21, 140),
    ];
    let svc = build_synthetic_service(dir.path(), &sto, p3d);

    // 1. SP-only secreted protein must NOT emit spurious SP-only soluble core crop.
    let sp_fasta = format!(">query\n{sp_only_seq}\n");
    let mut sp_q = ConstructAuditQuery::new(&sp_fasta);
    sp_q.intent = ConstructCompartmentIntent::Secreted;
    let sp_rep = svc.audit_construct(&sp_q).expect("sp-only secreted audit");
    assert!(
        !sp_rep.chains[0]
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .crop_applied,
        "Secreted SP-only construct must NOT trigger soluble core crop"
    );

    // 2. Type-I SP+TM+disordered-tail under Secreted intent crops TM/tail while keeping native SP
    //    in cloneable wt_cropped_core and composing rescue variants strictly within the crop span.
    let t1_fasta = format!(">query\n{type1_seq}\n");
    let mut t1_q = ConstructAuditQuery::new(&t1_fasta);
    t1_q.intent = ConstructCompartmentIntent::Secreted;
    t1_q.include_rescue = true;
    t1_q.detail = pvault_audit::AuditDetailLevel::Full;
    let t1_rep = svc.audit_construct(&t1_q).expect("type1 secreted audit");
    let ch = &t1_rep.chains[0];
    assert!(
        ch.soluble_core_crop.as_ref().expect("crop").crop_applied,
        "Type-I receptor should crop TM/tail"
    );
    let wt_crop = ch
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core variant emitted");
    assert_eq!(
        wt_crop.crop_span.start_1based(),
        1,
        "Secreted Type-I crop variant must retain native N-terminal SP starting at pos 1"
    );
    assert!(
        wt_crop
            .sequence
            .as_deref()
            .is_some_and(|s| s.starts_with(SIGNAL_PEPTIDE_20)),
        "Secreted Type-I crop variant sequence must start with native signal peptide"
    );
    for v in &ch.recommended_variants {
        assert_eq!(
            v.crop_span, wt_crop.crop_span,
            "All rescue variants ({}) must compose onto the recommended crop span",
            v.variant_id
        );
    }

    // 3. Membrane intent on Type-I receptor preserves TM helix cleanly without excising it.
    let mut mem_q = ConstructAuditQuery::new(&t1_fasta);
    mem_q.intent = ConstructCompartmentIntent::Membrane;
    let mem_rep = svc.audit_construct(&mem_q).expect("type1 membrane audit");
    let mem_ch = &mem_rep.chains[0];
    if mem_ch
        .soluble_core_crop
        .as_ref()
        .expect("crop")
        .crop_applied
    {
        let rec = mem_ch
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .recommended_span
            .expect("recommended span when crop_applied");
        for tm in mem_ch
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        {
            assert!(
                tm.span.start_1based() >= rec.start_1based()
                    && tm.span.end_1based() <= rec.end_1based(),
                "Membrane crop {:?} must preserve TM helix {:?}",
                rec,
                tm.span
            );
        }
    }
}

#[test]
fn wave5_crosslane_seg_homopolymers_polyq_and_polyala_guard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let poly_ala = "A".repeat(80);
    let sto = build_deep_stockholm_cluster("NORMAL_FAM", "P42212", CANONICAL_GFP, &[]);
    let p3d = vec![make_experimental_chain(
        "9ALA_A",
        None,
        &poly_ala,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    )];
    let svc = build_synthetic_service(dir.path(), &sto, p3d);

    // 1. Q*50 & His6-TEV-Q*50 emit POLY_GLN_AMYLOID_RISK (expressed-frame rebased) + Protein-Sol abstention.
    let q50 = "Q".repeat(50);
    let q50_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">query\n{q50}\n")))
        .expect("Q50 audit");
    assert!(q50_rep.chains[0].protein_sol_score.is_none());
    assert!(
        q50_rep
            .checks
            .skipped
            .iter()
            .any(|d| d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED")
    );
    assert!(
        q50_rep
            .issues
            .iter()
            .any(|d| d.code.as_str() == "POLY_GLN_AMYLOID_RISK")
    );

    let tagged_q50 = format!("{HIS6_TEV_PREFIX}{q50}");
    let tq50_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">query\n{tagged_q50}\n"
        )))
        .expect("tagged Q50 audit");
    let poly_q_diag = tq50_rep
        .issues
        .iter()
        .find(|d| d.code.as_str() == "POLY_GLN_AMYLOID_RISK")
        .expect("tagged Q50 POLY_GLN_AMYLOID_RISK");
    let expected_start = u16::try_from(HIS6_TEV_PREFIX.len() + 1).expect("u16");
    let expected_end = u16::try_from(HIS6_TEV_PREFIX.len() + 50).expect("u16");
    assert_eq!(
        poly_q_diag.span,
        ConstructSpan1::from_raw_1based(expected_start, expected_end),
        "POLY_GLN_AMYLOID_RISK span must be rebased to expressed coordinates"
    );

    // 2. A*80, G*60, C*80, His6-TEV-C*80 abstain on Protein-Sol, emit 0 Motif1d cofactors,
    //    and A*80 rejects the cryo-EM poly-ALA .p3d template.
    for (name, seq) in [
        ("A80", poly_ala),
        ("G60", "G".repeat(60)),
        ("C80", "C".repeat(80)),
        (
            "His6-TEV-C80",
            format!("{HIS6_TEV_PREFIX}{}", "C".repeat(80)),
        ),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">query\n{seq}\n")))
            .expect("homopolymer audit");
        assert!(
            rep.chains[0].protein_sol_score.is_none(),
            "{name}: Protein-Sol must abstain"
        );
        assert!(
            rep.checks
                .skipped
                .iter()
                .any(|d| d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"),
            "{name}: must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"
        );
        assert!(
            rep.cofactors
                .iter()
                .chain(rep.chains[0].cofactors.iter())
                .all(|c| c.provenance != CofactorProvenance::Motif1d),
            "{name}: must emit zero spurious 1D cofactors"
        );
        if name == "A80" {
            assert!(
                rep.chains[0].surface_audit.is_none(),
                "A*80 must reject low-complexity poly-ALA cryo-EM template"
            );
        }
    }
}

#[test]
fn wave5_crosslane_resolved_template_catalog_novelty_and_coverage_pct() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "{}{}{}",
        build_deep_stockholm_cluster("SRC_FAM", "P12931", SRC_LIKE_120, &[]),
        build_deep_stockholm_cluster("FAB_L_FAM", "Q8FAB1", FAB_L_110, &[]),
        build_deep_stockholm_cluster("FAB_H_FAM", "Q8FAB2", FAB_H_115, &[]),
    );
    let p3d = vec![
        make_experimental_chain(
            "2SRC_A",
            Some("P12931"),
            SRC_LIKE_120,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_chain(
            "1N8Z_A",
            Some("Q8FAB1"),
            FAB_L_110,
            [0.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_chain(
            "1N8Z_B",
            Some("Q8FAB2"),
            FAB_H_115,
            [5.0, 0.0, 0.0],
            Vec::new(),
            Vec::new(),
        ),
    ];
    let svc = build_synthetic_service(dir.path(), &sto, p3d);

    // Monomer neutral >query -> AlreadySolved + template_coverage_pct >= 90
    let mono_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">query\n{SRC_LIKE_120}\n"
        )))
        .expect("monomer audit");
    assert!(
        check_report_coherence(&mono_rep).is_empty(),
        "monomer coherence violations: {:?}",
        check_report_coherence(&mono_rep)
    );
    assert_eq!(
        mono_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    assert!(
        mono_rep
            .shared_pdb_assemblies
            .iter()
            .any(|a| a.pdb_id == "2SRC")
    );
    assert!(
        mono_rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_coverage_pct)
            .is_some_and(|cov| cov >= 90)
    );

    // Heteromer neutral >chain_1 / >chain_2 (both permutations [L, H] and [H, L])
    for fasta in [
        format!(">chain_1\n{FAB_L_110}\n>chain_2\n{FAB_H_115}\n"),
        format!(">chain_1\n{FAB_H_115}\n>chain_2\n{FAB_L_110}\n"),
    ] {
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        let rep = svc.audit_construct(&q).expect("heteromer audit");
        assert!(
            check_report_coherence(&rep).is_empty(),
            "heteromer coherence violations: {:?}",
            check_report_coherence(&rep)
        );
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        assert!(
            rep.shared_pdb_assemblies
                .iter()
                .any(|a| a.pdb_id == "1N8Z" && a.subunit_mappings.len() == 2)
        );
        for ch in &rep.chains {
            assert!(
                ch.surface_audit
                    .as_ref()
                    .and_then(|s| s.template_coverage_pct)
                    .is_some_and(|cov| cov >= 90),
                "Each Fab chain must report consistent template_coverage_pct >= 90"
            );
        }
    }
}

#[test]
fn wave5_crosslane_12chain_homomer_buffer_and_compartment_conflict() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("UBQ_FAM", "P0CG48", UBQ_MONOMER_76, &[]),
        build_deep_stockholm_cluster("GFP_FAM", "P42212", CANONICAL_GFP, &[]),
    );
    let gfp_p3d = make_experimental_chain(
        "1GFL_A",
        Some("P42212"),
        CANONICAL_GFP,
        [0.0, 0.0, 0.0],
        Vec::new(),
        Vec::new(),
    );
    let svc = build_synthetic_service(dir.path(), &sto, vec![gfp_p3d]);

    // 1. 12-copy flat-titration homomer MUST NOT emit COMPLEX_BUFFER_PH_CONFLICT (`INV-3`).
    let mut homomer_fasta = String::new();
    for i in 1..=12 {
        let _ = writeln!(homomer_fasta, ">ubq_{i}\n{UBQ_MONOMER_76}");
    }
    let hom_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&homomer_fasta))
        .expect("12x homomer audit");
    assert!(
        check_report_coherence(&hom_rep).is_empty(),
        "12x homomer coherence violations: {:?}",
        check_report_coherence(&hom_rep)
    );
    assert!(
        !hom_rep
            .issues
            .iter()
            .any(|d| d.code.as_str() == "COMPLEX_BUFFER_PH_CONFLICT"),
        "12x homomer must NEVER emit COMPLEX_BUFFER_PH_CONFLICT"
    );

    // 2. 12-chain complex (11 cytosolic + 1 SP+ secreted chain) -> MULTIMER_COMPARTMENT_CONFLICT Error
    let secreted_chain = format!("{SIGNAL_PEPTIDE_20}{}", &CANONICAL_GFP[..100]);
    let mut mixed_fasta = String::new();
    for i in 1..=11 {
        let _ = writeln!(mixed_fasta, ">cyto_{i}\n{CANONICAL_GFP}");
    }
    let _ = writeln!(mixed_fasta, ">sec_12\n{secreted_chain}");
    let mixed_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&mixed_fasta))
        .expect("12-chain mixed compartment audit");
    assert!(
        check_report_coherence(&mixed_rep).is_empty(),
        "12-chain mixed compartment coherence violations: {:?}",
        check_report_coherence(&mixed_rep)
    );
    assert!(mixed_rep.compartment_conflict);
    assert_eq!(mixed_rep.status, ConstructPreFlightStatus::Error);
    assert!(
        mixed_rep.issues.iter().any(|d| {
            d.code.as_str() == "MULTIMER_COMPARTMENT_CONFLICT"
                && d.severity == pvault_audit::AuditIssueSeverity::Error
        }),
        "11 cytosolic + 1 secreted chain must emit MULTIMER_COMPARTMENT_CONFLICT at Error severity"
    );
}

const HBA_WT_142: &str = concat!(
    "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPN",
    "ALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
);
const INS_PRECURSOR_110: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQ",
    "PLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);
const INS_B_30: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
const INS_A_21: &str = "GIVEQCCTSICSLYQLENYCN";
const T4L_WT_164: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGI",
    "LRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTG",
    "TWDAYKNL"
);

fn build_wave2_canary_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    use pvault_core::types::{DatasetProvenance, ProvenancePreset, VaultEntityKind};

    let primary_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HbaClust\nUniRef100_G8ZF31 {HBA_WT_142}\nUniRef100_A0A1234567 {HBA_WT_142}\nUniRef100_P69905 {HBA_WT_142}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID InsClust\nP01308 {INS_PRECURSOR_110}\n//\n\
         {}{}{}",
        build_deep_stockholm_cluster("T4L_FAM", "P00720", T4L_WT_164, &[]),
        build_deep_stockholm_cluster("UBQ_FAM", "P0CG48", UBQ_MONOMER_76, &[]),
        build_deep_stockholm_cluster("GFP_W2_FAM", "P42212", CANONICAL_GFP, &[]),
    );
    let mut pfam_sto = String::from("# STOCKHOLM 1.0\n#=GF ID Globin\n#=GF AC PF00042.27\n");
    let part_aligned = format!(
        "{}{}{}",
        "-".repeat(21),
        &HBA_WT_142[26..102],
        "-".repeat(35)
    );
    let _ = writeln!(pfam_sto, "A0A1234567.1/27-102 {part_aligned}");
    let _ = writeln!(pfam_sto, "P69905.2/6-137 {}", &HBA_WT_142[5..137]);
    for i in 0..8usize {
        let _ = writeln!(pfam_sto, "Q9HBA{i}.1/6-137 {}", &HBA_WT_142[5..137]);
    }
    pfam_sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID Insulin\n#=GF AC PF00049.25\n");
    for i in 0..8usize {
        let _ = writeln!(
            pfam_sto,
            "Q9INS{i}.1/25-108 {}",
            &INS_PRECURSOR_110[24..108]
        );
    }
    let _ = writeln!(pfam_sto, "P01308.1/25-108 {}", &INS_PRECURSOR_110[24..108]);
    pfam_sto.push_str("//\n");

    let mut ins_b_p3d =
        make_experimental_chain("1BEN_B", Some("P01308"), INS_B_30, [0.0; 3], vec![], vec![]);
    ins_b_p3d.span = CanonicalSpan0::from_raw(24, u16::try_from(INS_B_30.len()).unwrap()).unwrap();
    let mut ins_a_p3d = make_experimental_chain(
        "1BEN_A",
        Some("P01308"),
        INS_A_21,
        [12.0, 0.0, 0.0],
        vec![],
        vec![],
    );
    ins_a_p3d.span = CanonicalSpan0::from_raw(89, u16::try_from(INS_A_21.len()).unwrap()).unwrap();
    let p3d_chains = vec![
        make_experimental_chain(
            "7K4M_C",
            Some("P69905"),
            HBA_WT_142,
            [0.0; 3],
            vec![],
            vec![],
        ),
        ins_b_p3d,
        ins_a_p3d,
        make_experimental_chain(
            "5JDT_A",
            Some("P00720"),
            T4L_WT_164,
            [0.0; 3],
            vec![],
            vec![],
        ),
        make_experimental_chain(
            "6Q00_A",
            Some("P0CG48"),
            UBQ_MONOMER_76,
            [0.0; 3],
            vec![],
            vec![],
        ),
        make_experimental_chain(
            "2QLE_B",
            Some("P42212"),
            CANONICAL_GFP,
            [0.0; 3],
            vec![],
            vec![],
        ),
    ];

    let pfam_path = dir.join("pfam_w2.pvault");
    let mut dw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::PfamA,
            "37.0",
        ));
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| dw.add_cluster(c)).unwrap();
    dw.finish(&pfam_path).unwrap();
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap());
    build_synthetic_service(dir, &primary_sto, p3d_chains).with_domain_vault(pfam_reader)
}

#[test]
fn wave2_real_protein_p0_2_hba_p1_3_insulin_and_p2_1_repeats() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_wave2_canary_service(dir.path());

    // P0-2: HBA_V11I recovers full PF00042 [6..=137], 0 TRUNCATED_GLOBULAR_DOMAIN, AlreadySolved
    let mut hba_v11i = HBA_WT_142.as_bytes().to_vec();
    hba_v11i[10] = b'I';
    let hba_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">hba_v11i\n{}",
            String::from_utf8(hba_v11i).unwrap()
        )))
        .unwrap();
    assert!(check_report_coherence(&hba_rep).is_empty());
    assert!(
        !hba_rep
            .issues
            .iter()
            .any(|i| i.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN")
    );
    assert_eq!(
        hba_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // P1-3: Mature two-chain Insulin (1BEN_B + 1BEN_A, Secreted) -> 0 TRUNCATED_GLOBULAR_DOMAIN
    let ins_fasta = format!(">B\n{INS_B_30}\n>A\n{INS_A_21}\n");
    let mut ins_q = ConstructAuditQuery::new(&ins_fasta);
    ins_q.intent = ConstructCompartmentIntent::Secreted;
    let ins_rep = svc.audit_construct(&ins_q).unwrap();
    assert!(check_report_coherence(&ins_rep).is_empty());
    assert!(
        !ins_rep
            .issues
            .iter()
            .any(|i| i.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN")
    );
    assert_eq!(
        ins_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // P2-1: Domainless (GGGGS)20 and (EAAAK)20 emit Warning LOW_COMPLEXITY_HOMOPOLYMER & psol == None
    for (lbl, rep_seq) in [
        ("g4s20", format!("M{}", "GGGGS".repeat(20))),
        ("eaaak20", format!("M{}", "EAAAK".repeat(20))),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{lbl}\n{rep_seq}")))
            .unwrap();
        assert!(check_report_coherence(&rep).is_empty(), "{lbl}");
        assert!(
            rep.issues.iter().any(|i| {
                i.code.as_str() == "LOW_COMPLEXITY_HOMOPOLYMER"
                    && i.severity == pvault_audit::AuditIssueSeverity::Warning
            }),
            "{lbl} must warn LOW_COMPLEXITY_HOMOPOLYMER"
        );
        assert!(rep.chains[0].protein_sol_score.is_none());
    }
}

#[test]
fn wave2_real_protein_p1_5_gfp_nchop20_and_composite_furin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_wave2_canary_service(dir.path());

    // P1-5: M + GFP[20:] chops packed N-terminal secondary structure -> Warning TERMINAL_BOUNDARY_CAP
    let gfp_n20 = format!(">gfp_n20\nM{}", &CANONICAL_GFP[20..]);
    let gfp_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&gfp_n20))
        .unwrap();
    assert!(check_report_coherence(&gfp_rep).is_empty());
    assert!(
        gfp_rep.issues.iter().any(|i| {
            i.code.as_str() == "TERMINAL_BOUNDARY_CAP"
                && i.severity == pvault_audit::AuditIssueSeverity::Warning
        }),
        "GFP N-chop 20 must emit Warning TERMINAL_BOUNDARY_CAP: {:?}",
        gfp_rep.issues
    );

    // AUDIT-KI-04 Part 1: T4L-KRRKRR-UBQ warns under Secreted, abstains under Cytosolic & KRRKRP
    let furin_sec_fasta = format!(">chim\n{T4L_WT_164}KRRKRR{UBQ_MONOMER_76}");
    let mut furin_sec_q = ConstructAuditQuery::new(&furin_sec_fasta);
    furin_sec_q.intent = ConstructCompartmentIntent::Secreted;
    let furin_sec = svc.audit_construct(&furin_sec_q).unwrap();
    assert!(check_report_coherence(&furin_sec).is_empty());
    assert!(
        furin_sec.issues.iter().any(|i| {
            i.code.as_str() == "INTER_DOMAIN_LINKER_LIABILITY"
                && i.severity == pvault_audit::AuditIssueSeverity::Warning
        }),
        "T4L-KRRKRR-UBQ (Secreted) must emit Warning INTER_DOMAIN_LINKER_LIABILITY: {:?}",
        furin_sec.issues
    );
    let furin_cyt = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">chim_cyt\n{T4L_WT_164}KRRKRR{UBQ_MONOMER_76}"
        )))
        .unwrap();
    assert!(
        !furin_cyt
            .issues
            .iter()
            .any(|i| i.code.as_str() == "INTER_DOMAIN_LINKER_LIABILITY"),
        "Cytosolic T4L-KRRKRR-UBQ must NOT warn INTER_DOMAIN_LINKER_LIABILITY"
    );
    let furin_pro_fasta = format!(">chim_pro\n{T4L_WT_164}KRRKRP{UBQ_MONOMER_76}");
    let mut furin_pro_q = ConstructAuditQuery::new(&furin_pro_fasta);
    furin_pro_q.intent = ConstructCompartmentIntent::Secreted;
    let furin_pro = svc.audit_construct(&furin_pro_q).unwrap();
    assert!(
        !furin_pro
            .issues
            .iter()
            .any(|i| i.code.as_str() == "INTER_DOMAIN_LINKER_LIABILITY"),
        "P1'=Pro (KRRKRP) must NOT warn INTER_DOMAIN_LINKER_LIABILITY"
    );
}
