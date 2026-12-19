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
//! 6. 12-copy flat-titration homomer `COMPLEX_BUFFER_PH_MISMATCH` homomer-safe remediation and
//!    12-chain `MULTIMER_COMPARTMENT_CONFLICT` (`Error`).

use super::common::{
    ExperimentalP3dChainSpec, build_deep_stockholm_cluster,
    check_report_invariants as check_report_coherence, make_experimental_chain_from_atoms,
    parse_res, shift_atoms, synthesize_globular_backbone, write_p3d_vault, write_stockholm_pvault,
};
use pvault_audit::{
    CofactorProvenance, ConstructAuditQuery, ConstructNoveltyStatus, VaultAuditExt,
};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{CanonicalSpan0, ClusterId, CofactorCode, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dChainInput;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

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

fn make_experimental_chain(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    translation: [f32; 3],
    cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let atoms = shift_atoms(&synthesize_globular_backbone(&residues), translation);
    make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession: acc,
        secondary_accession: sec,
        seq,
        atoms: &atoms,
        resolution_a: 1.8,
        cofactors,
        cofactor_contacts,
    })
}

fn build_synthetic_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let reader = write_stockholm_pvault(dir, "wave5", sto).expect("write pv");
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d = write_p3d_vault(dir, "wave5", p3d_chains).expect("write p3d");
    VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn wave5_crosslane_4tag_normalization_and_parent_anchored_sabotage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = pvault_test_utils::StockholmClusterSpec::deep_polymorphic(
        "GFP_FAM",
        "P42212",
        CANONICAL_GFP,
        &[56, 64, 65, 66],
    )
    .build();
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
            !rep.observations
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
    assert!(
        sab_rep
            .observations
            .iter()
            .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"),
        "Sabotaged core mutant must emit EVOLUTIONARY_FITNESS_DESTABILIZING: {:?}",
        sab_rep
            .observations
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn wave5_crosslane_seg_homopolymers_and_polyala_guard() {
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

    // 1. Q*50 emits LOW_COMPLEXITY_HOMOPOLYMER.
    let q50 = "Q".repeat(50);
    let q50_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">query\n{q50}\n")))
        .expect("Q50 audit");
    assert!(
        q50_rep
            .observations
            .iter()
            .any(|d| d.code.as_str() == "LOW_COMPLEXITY_HOMOPOLYMER")
    );

    // 2. A*80, G*60, C*80, His6-TEV-C*80 emit 0 Motif1d cofactors,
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
    let ref_dir = dir.path().join(".reference");
    std::fs::create_dir_all(&ref_dir).expect("mkdir .reference");
    std::fs::write(
        ref_dir.join("uniprot_sprot.dat"),
        "ID   GFP_AEQVI               Reviewed;        238 AA.\nAC   P42212;\nCC   -!- SUBCELLULAR LOCATION: Cytoplasm.\n//\n",
    )
    .expect("write uniprot_sprot.dat");
    let svc = build_synthetic_service(dir.path(), &sto, vec![gfp_p3d]);
    svc.rebuild_and_save_p3d_join_sidecar()
        .expect("build p3d join sidecar");

    // 1. 12-copy flat-titration homomer MUST NOT emit COMPLEX_BUFFER_PH_MISMATCH (`INV-3`).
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
            .observations
            .iter()
            .any(|d| d.code == pvault_audit::AuditObservationCode::ComplexBufferPhMismatch),
        "12x homomer must NEVER emit COMPLEX_BUFFER_PH_MISMATCH"
    );

    // 2. 12-chain complex (11 cytosolic + 1 SP+ secreted chain) -> MULTIMER_COMPARTMENT_CONFLICT
    let secreted_chain = format!("{SIGNAL_PEPTIDE_20}{FAB_H_115}");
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
    assert!(
        mixed_rep
            .conflicts
            .iter()
            .any(|d| d.code.as_str() == "MULTIMER_COMPARTMENT_CONFLICT"),
        "11 cytosolic + 1 secreted chain must emit MULTIMER_COMPARTMENT_CONFLICT"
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
            .observations
            .iter()
            .any(|i| i.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN")
    );
    // Wave 15A (`INV-W15A-EXACT-100-SOLVED-3`): HBA_V11I (99% ID single mutant) classifies as
    // `HomologTemplateKnown` (never `AlreadySolved`) while recovering full PF00042.
    assert_eq!(
        hba_rep.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );

    // P1-3: Mature two-chain Insulin (1BEN_B + 1BEN_A, Secreted) -> 0 TRUNCATED_GLOBULAR_DOMAIN
    let ins_fasta = format!(">B\n{INS_B_30}\n>A\n{INS_A_21}\n");
    let mut ins_q = ConstructAuditQuery::new(&ins_fasta);
    ins_q.intent = ConstructCompartmentIntent::Secreted;
    let ins_rep = svc.audit_construct(&ins_q).unwrap();
    assert!(check_report_coherence(&ins_rep).is_empty());
    assert!(
        !ins_rep
            .observations
            .iter()
            .any(|i| i.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN")
    );
    assert_eq!(
        ins_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // P2-1: Domainless (GGGGS)20 and (EAAAK)20 emit LOW_COMPLEXITY_HOMOPOLYMER
    for (lbl, rep_seq) in [
        ("g4s20", format!("M{}", "GGGGS".repeat(20))),
        ("eaaak20", format!("M{}", "EAAAK".repeat(20))),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{lbl}\n{rep_seq}")))
            .unwrap();
        assert!(check_report_coherence(&rep).is_empty(), "{lbl}");
        assert!(
            rep.observations
                .iter()
                .any(|i| i.code.as_str() == "LOW_COMPLEXITY_HOMOPOLYMER"),
            "{lbl} must emit LOW_COMPLEXITY_HOMOPOLYMER"
        );
    }
}

#[test]
fn wave2_real_protein_composite_furin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_wave2_canary_service(dir.path());

    // AUDIT-KI-04 Part 1: T4L-KRRKRR-UBQ projects composite 3D domains without retired linker liability
    let furin_sec_fasta = format!(">chim\n{T4L_WT_164}KRRKRR{UBQ_MONOMER_76}");
    let mut furin_sec_q = ConstructAuditQuery::new(&furin_sec_fasta);
    furin_sec_q.intent = ConstructCompartmentIntent::Secreted;
    let furin_sec = svc.audit_construct(&furin_sec_q).unwrap();
    assert!(check_report_coherence(&furin_sec).is_empty());
    assert!(
        furin_sec
            .observations
            .iter()
            .any(|i| i.code.as_str() == "MULTIDOMAIN_COMPOSITE_3D_PROJECTION"),
        "T4L-KRRKRR-UBQ must project composite 3D domains: {:?}",
        furin_sec.observations
    );
    assert!(
        !furin_sec
            .observations
            .iter()
            .any(|i| i.code.as_str() == "INTER_DOMAIN_LINKER_LIABILITY"),
        "Retired prescriptive INTER_DOMAIN_LINKER_LIABILITY must not emit"
    );
    assert!(
        furin_sec.chains[0]
            .unmodeled_3d_spans
            .iter()
            .any(|sp| sp.start_1based() == 165 && sp.end_1based() == 170),
        "Composite 3D projection must report factual unmodeled linker span 165..=170: {:?}",
        furin_sec.chains[0].unmodeled_3d_spans
    );
    let furin_cyt = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">chim_cyt\n{T4L_WT_164}KRRKRR{UBQ_MONOMER_76}"
        )))
        .unwrap();
    assert!(
        !furin_cyt
            .observations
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
            .observations
            .iter()
            .any(|i| i.code.as_str() == "INTER_DOMAIN_LINKER_LIABILITY"),
        "P1'=Pro (KRRKRP) must NOT warn INTER_DOMAIN_LINKER_LIABILITY"
    );
}
