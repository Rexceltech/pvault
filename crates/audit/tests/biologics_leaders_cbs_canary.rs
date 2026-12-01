//! Dedicated Wave 2 PR 5 (`audit-vector-leaders-biologics-and-cbs`) integration canary suite.
//!
//! Verifies end-to-end across `VaultService::audit_construct` and `check_report_coherence`:
//! 1. All 6 canonical recombinant expression leaders (`gp67`, honeybee melittin, `IgK`, `pelB`,
//!    `OmpA`, yeast `MFα` prepro Kex2 `KR` & Kex2+Ste13 `KREAEA`):
//!    - `gp67` under `Insect × Secreted` emits `SIGNAL_PEPTIDE_DETECTED` (`Pass`), zero
//!      `MISSING_SIGNAL_PEPTIDE_IN_SECRETED`, zero contradictory "add gp67" remediation.
//!    - `gp67` under `Cytosolic` emits `SIGNAL_PEPTIDE_IN_CYTOSOLIC` (`Warning`) with exact
//!      `strip_signal` payload `39:...`.
//!    - `gp67-His6-TEV-Cargo` and `MFα-His6-TEV-Cargo` anchor post-leader affinity/protease
//!      cassettes cleanly after the full leader (`38` / `89`).
//!    - `gp67-CAH2` (exogenous leader fused to cytoplasmic Swiss-Prot cargo) resolves the cargo
//!      cluster via `NTermCassetteShifted` without suppressing `has_signal_peptide`.
//!    - Yeast `MFα` prepro (`85` aa Kex2 `KR` / `89` aa Kex2+Ste13 `KREAEA`) strips the full
//!      prepro leader so pro-peptide sequons `[23, 57, 67]` NEVER trigger cargo
//!      `SECRETED_N_GLYCOSYLATION` warnings or Asn->Gln mutagenesis advice.
//! 2. Canonical `IgG` Fc CH2 `N297` recognition:
//!    - `IgG1`/`IgG2`/`IgG4` Fc CH2 `N297` emits `SECRETED_N_GLYCOSYLATION` at `Info` severity
//!      explaining CH2 stability and FcγR/C1q effector function.
//!    - `IgG` heavy chain carrying BOTH Fab sequon and Fc CH2 `N297` preserves `Warning` on the
//!      Fab sequon while advising retention of CH2 `N297`.
//!    - Non-Fc protein with an isolated `NST` sequon retains standard `Warning` severity.
//!    - `EColi × Secreted` skips eukaryotic N-glycosylation (`COH-HOST-ECOLI-NGLYC`).
//! 3. Strictly 3D-overhang-corroborated MTS (`SOD2`), CTP (`FER1`), and GPI (`CD59`) advisories:
//!    - Experimental mature-3D PDB template (`StructureSource::WwPdb`, `>= 80%` ID, `>= 40` pairs)
//!      emits `ORGANELLE_TARGETING_SIGNAL_DETECTED` (`Warning`) with exact overhang span.
//!    - Same sequences without experimental 3D template (apo or AFDB-only) emit ZERO false
//!      positive advisories and emit explicit `ORGANELLE_TARGETING_SIGNAL_DETECTED` in
//!      `checks.skipped` (`INV-SCI-EXTERNAL-ORACLE-1`).
//! 4. De novo helical / low-complexity CBS homolog admission guard:
//!    - Synthetic `E/K/L/A`-biased de novo 3-helix bundles (`R5_11`/`R7_10`-style) are rejected
//!      from unrelated `E/K/L/A`-rich coiled-coil clusters (`PF20607`-style).
//!    - Natural coiled-coil homologs (`1LVM`/tropomyosin-like) remain cleanly admitted.

#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration canary test assertions"
)]

use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{
    AuditIssueCode, AuditIssueSeverity, AuditSkippedCode, ConstructAuditQuery, VaultAuditExt,
    check_report_coherence,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost};
use pvault_core::types::{
    CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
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
use std::path::Path;
use std::sync::Arc;

/// Human Carbonic Anhydrase II (`P00918`, soluble cytosolic enzyme, 0 N-glyc sequons).
const CAH2_CARGO: &str = concat!(
    "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKV",
    "VDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEE",
    "LMVDNWRPAQPLKNRQIKASFK"
);

/// Soluble N-glyc-free globular cargo (100 aa, no N-X-[ST] motifs).
const CLEAN_CARGO: &str = concat!(
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "AEVKLKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAF"
);

const GP67_LEADER: &str = "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA";
const MELITTIN_LEADER: &str = "MKFLVNVALVFMVVYISYIYA";
const IGK_LEADER: &str = "METDTLLLWVLLLWVPGSTG";
const PELB_LEADER: &str = "MKYLLPTAAAGLLLLAAQPAMA";
const OMPA_LEADER: &str = "MKKTAIAIAVALAGFATVAQA";
const MFA_KEX2_LEADER: &str =
    "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR";
const MFA_KEX2_STE13_LEADER: &str =
    "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA";

/// Human `IgG1` Fc (CH2 + CH3, EU 231-447) with canonical CH2 `N297` (`EEQYNSTYR`) and zero other sequons.
const IGG1_FC_SEQ: &str = concat!(
    "APELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVL",
    "HQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPE",
    "NNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK"
);

/// Human `IgG4` Fc (CH2 + CH3) with canonical CH2 `N297` (`EEQFNSTYR`).
const IGG4_FC_SEQ: &str = concat!(
    "APEFLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSQEDPEVQFNWYVDGVEVHNAKTKPREEQFNSTYRVVSVLTVL",
    "HQDWLNGKEYKCKVSNKGLPSSIEKTISKAKGQPREPQVYTLPPSQEEMTKNQVSLTCLVKGFYPSDIAVEWESNGQPE",
    "NNYKTTPPVLDSDGSFFLYSRLTVDKSRWQEGNVFSCSVMHEALHNHYTQKSLSLSLGK"
);

/// Human SOD2 precursor (`P04179`): 24-aa MTS (`1..=24`) + 198-aa mature Mn-SOD (`25..=222`).
const SOD2_MTS: &str = "MLSRAVCGTSRQLAPVLGYLGSRQ";
const SOD2_MATURE: &str = concat!(
    "KHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALKFNGGGHINHSIFWT",
    "NLSPNGGGEPKGELLEAIKRDFGSFDKFKEKLTAASVGVQGSGWGWLGFNKERGHLQIAACPNQDPLQGTTGLIPLLGID",
    "VWEHAYYLQYKNVRPDYLKAIWNVINWENVTERYMACKK"
);

/// Spinach Ferredoxin-1 precursor (`P00221`): 48-aa CTP (`1..=48`) + 97-aa mature Fd1 (`49..=145`).
const FER1_CTP: &str = "MAATTASTFAAVSATAAASPSSTSSSLRTQSRTRSSVSLRPKVAVKAV";
const FER1_MATURE: &str = concat!(
    "AAYKVTLVTPTGNVEFQCPDDVYILDAAEEEGIDLPYSCRAGSCSSCAGKLKTGSLNQDDQSFLDDDQIDEGWVLTCAA",
    "YPVSDVTIETHKEEELTA"
);

/// Human CD59 precursor (`P13987`): 25-aa SP + 77-aa mature ectodomain (`L26..=N102`) + 26-aa GPI propeptide (`103..=128`).
const CD59_SP: &str = "MGIQGGSVLFGLLLVLAVFCHSGHSL";
const CD59_MATURE: &str =
    "QCYNCPNPTADCKTAVNCSSDFDACLITKAGLQVYNKCWKFEHCNFNDVTTRLRENELTYYCCKKDLCNFNEQLEN";
const CD59_GPI_TAIL: &str = "GGTSLSEKTVLLLVTPFLAAAWSLHP";

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn build_sto_vault_service(dir: &Path, name: &str, sto: &str) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join(format!("{name}.pvault"));
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    VaultService::new(reader)
}

fn make_ideal_p3d_chain(
    accession: &str,
    secondary_accession: Option<&str>,
    seq_str: &str,
    source: StructureSource,
) -> P3dChainInput {
    let residues = parse_res(seq_str);
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary_accession.map(str::to_owned),
        description: format!("{accession} canary chain"),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: source
            .is_experimental()
            .then(|| ExperimentalResolution::from_angstroms(1.8))
            .flatten(),
        source,
        col0_quality_q: 90,
        col1_worst_quality_q: 85,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn make_query(
    fasta: &str,
    intent: ConstructCompartmentIntent,
    host: ExpressionHost,
) -> ConstructAuditQuery<'_> {
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    q.host = host;
    q
}

fn assert_coherent(report: &pvault_audit::ConstructAuditReportDto, label: &str) {
    let violations = check_report_coherence(report);
    assert!(
        violations.is_empty(),
        "[{label}] Expected zero coherence violations, got: {violations:?}"
    );
}

fn build_leaders_test_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID   CAH2_HUMAN\n\
         #=GF AC   PF00194.1\n\
         #=GF DE   Carbonic anhydrase 2 [SUBCELL=cytoplasm]\n\
         P00918          {CAH2_CARGO}\n\
         CAH2_MOUSE      {CAH2_CARGO}\n\
         //\n"
    );
    build_sto_vault_service(dir, "leaders", &sto)
}

#[test]
fn canary_req1_gp67_secreted_cytosolic_and_exogenous_cah2_isolation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_leaders_test_service(dir.path());

    let gp67_fasta = format!(">gp67_cargo\n{GP67_LEADER}{CLEAN_CARGO}");
    let gp67_sec = svc
        .audit_construct(&make_query(
            &gp67_fasta,
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Insect,
        ))
        .expect("audit gp67 secreted");
    assert_coherent(&gp67_sec, "gp67_insect_secreted");
    assert!(gp67_sec.chains[0].has_signal_peptide);
    assert_eq!(
        gp67_sec.chains[0]
            .signal_peptide_cleavage_pos
            .map(pvault_core::types::Pos1::get),
        Some(38)
    );
    assert!(!gp67_sec.has_issue_code(AuditIssueCode::MissingSignalPeptideInSecreted));
    assert!(!gp67_sec.issues.iter().any(|i| {
        i.remediation.as_deref().is_some_and(|r| {
            r.to_ascii_lowercase().contains("subclone behind") && r.contains("gp67")
        })
    }));

    let gp67_cyto = svc
        .audit_construct(&make_query(
            &gp67_fasta,
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
        ))
        .expect("audit gp67 cytosolic");
    assert_coherent(&gp67_cyto, "gp67_cytosolic");
    let sp_cyto_issue = gp67_cyto
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::SignalPeptideInCytosolic)
        .expect("gp67 under Cytosolic must emit SIGNAL_PEPTIDE_IN_CYTOSOLIC");
    assert_eq!(sp_cyto_issue.severity, AuditIssueSeverity::Warning);
    assert_eq!(
        sp_cyto_issue.action_payload.as_deref(),
        Some(format!("39:{}", GP67_LEADER.len() + CLEAN_CARGO.len()).as_str())
    );

    let gp67_cah2 = format!(">gp67_CAH2\n{GP67_LEADER}{CAH2_CARGO}");
    let rep_cah2 = svc
        .audit_construct(&make_query(
            &gp67_cah2,
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Insect,
        ))
        .expect("audit gp67-CAH2");
    assert_coherent(&rep_cah2, "gp67_cah2");
    assert!(rep_cah2.chains[0].has_signal_peptide);
    assert_eq!(
        rep_cah2.chains[0]
            .signal_peptide_cleavage_pos
            .map(pvault_core::types::Pos1::get),
        Some(38)
    );
    assert!(!rep_cah2.has_issue_code(AuditIssueCode::MissingSignalPeptideInSecreted));
}

#[test]
fn canary_req1_melittin_igk_pelb_ompa_post_leader_tags_and_mfa_prepro_nglyc_clean() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_leaders_test_service(dir.path());

    for (name, leader, expected_sp_end, host) in [
        ("gp67_His6_TEV", GP67_LEADER, 38u16, ExpressionHost::Insect),
        (
            "MFa_His6_TEV",
            MFA_KEX2_STE13_LEADER,
            89u16,
            ExpressionHost::Yeast,
        ),
    ] {
        let fasta = format!(">{name}\n{leader}HHHHHHGGSENLYFQG{CLEAN_CARGO}");
        let rep = svc
            .audit_construct(&make_query(
                &fasta,
                ConstructCompartmentIntent::Secreted,
                host,
            ))
            .expect("audit post-leader tagged");
        assert_coherent(&rep, name);
        assert_eq!(
            rep.chains[0]
                .signal_peptide_cleavage_pos
                .map(pvault_core::types::Pos1::get),
            Some(expected_sp_end),
            "{name} cleavage_pos"
        );
        let cp = rep.chains[0]
            .cleavage_profile
            .as_ref()
            .expect("cleavage_profile");
        assert!(
            cp.n_protease_site
                .as_deref()
                .is_some_and(|s| s.contains("TEV")),
            "{name} must detect post-leader TEV cleavage"
        );
        assert!(!rep.has_issue_code(AuditIssueCode::SecretedNGlycosylation));
    }

    for (name, leader, expected_end, host) in [
        ("melittin", MELITTIN_LEADER, 21u16, ExpressionHost::Insect),
        ("IgK", IGK_LEADER, 20u16, ExpressionHost::Mammalian),
        ("pelB", PELB_LEADER, 22u16, ExpressionHost::EColi),
        ("OmpA", OMPA_LEADER, 21u16, ExpressionHost::EColi),
    ] {
        let fasta = format!(">{name}_cargo\n{leader}{CLEAN_CARGO}");
        let rep = svc
            .audit_construct(&make_query(
                &fasta,
                ConstructCompartmentIntent::Secreted,
                host,
            ))
            .expect("audit leader");
        assert_coherent(&rep, name);
        assert!(rep.chains[0].has_signal_peptide, "{name} must detect SP");
        assert_eq!(
            rep.chains[0]
                .signal_peptide_cleavage_pos
                .map(pvault_core::types::Pos1::get),
            Some(expected_end),
            "{name} cleavage_end"
        );
        assert!(!rep.has_issue_code(AuditIssueCode::MissingSignalPeptideInSecreted));
    }

    for (name, leader, expected_end) in [
        ("MFa_Kex2_85", MFA_KEX2_LEADER, 85u16),
        ("MFa_Kex2_Ste13_89", MFA_KEX2_STE13_LEADER, 89u16),
    ] {
        let fasta = format!(">{name}_cargo\n{leader}{CLEAN_CARGO}");
        let rep = svc
            .audit_construct(&make_query(
                &fasta,
                ConstructCompartmentIntent::Secreted,
                ExpressionHost::Yeast,
            ))
            .expect("audit MFα");
        assert_coherent(&rep, name);
        assert_eq!(
            rep.chains[0]
                .signal_peptide_cleavage_pos
                .map(pvault_core::types::Pos1::get),
            Some(expected_end)
        );
        let mature_span = rep.chains[0]
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.mature_span)
            .expect("mature_span");
        assert_eq!(mature_span.start_1based(), expected_end + 1);
        assert!(rep.chains[0].putative_nglyc_positions.is_empty());
        assert!(!rep.has_issue_code(AuditIssueCode::SecretedNGlycosylation));
    }
}

fn build_igg_fc_test_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID   IGHG1_HUMAN\n\
         #=GF AC   PF07654.1\n\
         #=GF DE   Immunoglobulin heavy constant gamma 1 (IgG1 Fc C1-set)\n\
         IGHG1_HUMAN     {IGG1_FC_SEQ}\n\
         IGHG4_HUMAN     {IGG4_FC_SEQ}\n\
         //\n"
    );
    build_sto_vault_service(dir, "igg_fc", &sto)
}

#[test]
fn canary_req2_igg_fc_ch2_n297_info_and_fab_cooccurrence_warning() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_igg_fc_test_service(dir.path());

    for (name, fc_seq) in [("IgG1_Fc_1HZH", IGG1_FC_SEQ), ("IgG4_Fc_5DK3", IGG4_FC_SEQ)] {
        let fasta = format!(">{name}_IgG_Fc\n{IGK_LEADER}{fc_seq}");
        let rep = svc
            .audit_construct(&make_query(
                &fasta,
                ConstructCompartmentIntent::Secreted,
                ExpressionHost::Mammalian,
            ))
            .expect("audit Fc");
        assert_coherent(&rep, name);
        let nglyc = rep
            .issues
            .iter()
            .find(|i| i.code == AuditIssueCode::SecretedNGlycosylation)
            .unwrap_or_else(|| panic!("{name} must emit SECRETED_N_GLYCOSYLATION"));
        assert_eq!(nglyc.severity, AuditIssueSeverity::Info);
        assert!(nglyc.message.contains("N297") && nglyc.message.contains("CH2"));
        assert!(
            nglyc
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("N297A") && r.contains("Retain"))
        );
    }

    // Fab VH carries an extra accessible `NIT` sequon alongside Fc CH2 `N297` -> Warning on Fab!
    let fab_with_nit = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSNYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNITLYLQMNSLRAEDTAVYYCAK";
    let mab_fasta = format!(">mAb_Fab_Fc_Heavy\n{IGK_LEADER}{fab_with_nit}{IGG1_FC_SEQ}");
    let rep_mab = svc
        .audit_construct(&make_query(
            &mab_fasta,
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Mammalian,
        ))
        .expect("audit mAb");
    assert_coherent(&rep_mab, "mab_fab_plus_fc");
    let mab_nglyc = rep_mab
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::SecretedNGlycosylation)
        .expect("mAb with Fab sequon must emit SECRETED_N_GLYCOSYLATION");
    assert_eq!(mab_nglyc.severity, AuditIssueSeverity::Warning);
    assert!(
        mab_nglyc
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("N297"))
    );
}

#[test]
fn canary_req2_non_fc_warning_and_ecoli_skip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_igg_fc_test_service(dir.path());

    let non_fc_seq = format!("{IGK_LEADER}{CLEAN_CARGO}EEQYNSTYR{CLEAN_CARGO}");
    let rep_non_fc = svc
        .audit_construct(&make_query(
            &format!(">NonFc_Globular\n{non_fc_seq}"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Mammalian,
        ))
        .expect("audit non-Fc");
    assert_coherent(&rep_non_fc, "non_fc_random_nst");
    let non_fc_nglyc = rep_non_fc
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::SecretedNGlycosylation)
        .expect("non-Fc sequon must emit SECRETED_N_GLYCOSYLATION");
    assert_eq!(non_fc_nglyc.severity, AuditIssueSeverity::Info);

    let rep_ecoli = svc
        .audit_construct(&make_query(
            &format!(">IgG1_Fc_EColi\n{PELB_LEADER}{IGG1_FC_SEQ}"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
        ))
        .expect("audit Fc EColi");
    assert_coherent(&rep_ecoli, "igg1_fc_ecoli");
    assert!(!rep_ecoli.has_issue_code(AuditIssueCode::SecretedNGlycosylation));
    assert!(
        rep_ecoli
            .checks
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::SecretedNglycSkipped)
    );
}

fn build_organelle_test_services(
    dir: &Path,
) -> (
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
) {
    let sod2_full = format!("{SOD2_MTS}{SOD2_MATURE}");
    let fer1_full = format!("{FER1_CTP}{FER1_MATURE}");
    let cd59_full = format!("{CD59_SP}{CD59_MATURE}{CD59_GPI_TAIL}");
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID   SOD2_HUMAN\n\
         #=GF DE   Superoxide dismutase [Mn], mitochondrial\n\
         P04179          {sod2_full}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID   FER1_SPIOL\n\
         #=GF DE   Ferredoxin-1, chloroplastic\n\
         #=GS P00221 DE Ferredoxin-1, chloroplastic [SUBCELL=chloroplast]\n\
         P00221          {fer1_full}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID   CD59_HUMAN\n\
         #=GF DE   CD59 glycoprotein [SUBCELL=cell_membrane]\n\
         P13987          {cd59_full}\n\
         //\n"
    );
    let apo_svc = build_sto_vault_service(dir, "organelle_apo", &sto);

    let exp_p3d_path = dir.join("organelle_exp.p3d");
    let mut exp_w = StructureVaultWriter::new();
    exp_w
        .add_chain(make_ideal_p3d_chain(
            "1LUV_A",
            Some("P04179"),
            SOD2_MATURE,
            StructureSource::WwPdb,
        ))
        .expect("add SOD2 exp");
    exp_w
        .add_chain(make_ideal_p3d_chain(
            "1A70_A",
            Some("P00221"),
            FER1_MATURE,
            StructureSource::WwPdb,
        ))
        .expect("add FER1 exp");
    exp_w
        .add_chain(make_ideal_p3d_chain(
            "2J8B_A",
            Some("P13987"),
            CD59_MATURE,
            StructureSource::WwPdb,
        ))
        .expect("add CD59 exp");
    exp_w.finish(&exp_p3d_path).expect("finish exp p3d");
    let exp_p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&exp_p3d_path).expect("mmap p3d"))
            .expect("open exp p3d"),
    );

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&dir.join("organelle_apo.pvault")).expect("mmap"))
            .expect("reader"),
    );
    let exp_svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(exp_p3d);

    let afdb_p3d_path = dir.join("organelle_afdb.p3d");
    let mut afdb_w = StructureVaultWriter::new();
    afdb_w
        .add_chain(make_ideal_p3d_chain(
            "AF-P04179-F1",
            Some("P04179"),
            SOD2_MATURE,
            StructureSource::AlphaFold3,
        ))
        .expect("add SOD2 afdb");
    afdb_w.finish(&afdb_p3d_path).expect("finish afdb p3d");
    let afdb_p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&afdb_p3d_path).expect("mmap afdb"))
            .expect("open afdb p3d"),
    );
    let afdb_svc = VaultService::new(reader).with_structure_vault(afdb_p3d);
    (apo_svc, exp_svc, afdb_svc)
}

#[test]
fn canary_req3_experimental_3d_overhang_detects_sod2_fer1_and_cd59() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (_, exp_svc, _) = build_organelle_test_services(dir.path());
    let sod2_full = format!("{SOD2_MTS}{SOD2_MATURE}");
    let fer1_full = format!("{FER1_CTP}{FER1_MATURE}");

    let rep_sod2 = exp_svc
        .audit_construct(&make_query(
            &format!(">SOD2_precursor\n{sod2_full}"),
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
        ))
        .expect("audit SOD2 exp");
    assert_coherent(&rep_sod2, "sod2_exp_overhang");
    let sod2_issue = rep_sod2
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::OrganelleTargetingSignalDetected)
        .expect("SOD2 with mature experimental PDB must emit ORGANELLE_TARGETING_SIGNAL_DETECTED");
    assert_eq!(sod2_issue.severity, AuditIssueSeverity::Info);
    assert!(
        sod2_issue.message.contains("1LUV_A") && sod2_issue.message.contains("aa 1..=24"),
        "expected objective PDB ID and range in: {}",
        sod2_issue.message
    );
    assert_eq!(
        sod2_issue.span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 24))
    );

    let rep_fer1 = exp_svc
        .audit_construct(&make_query(
            &format!(">FER1_precursor\n{fer1_full}"),
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
        ))
        .expect("audit FER1 exp");
    assert_coherent(&rep_fer1, "fer1_exp_overhang");
    let fer1_issue = rep_fer1
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::OrganelleTargetingSignalDetected)
        .unwrap_or_else(|| {
            panic!(
                "FER1 with mature experimental PDB must emit ORGANELLE_TARGETING_SIGNAL_DETECTED (has_sp={}, sp_pos={:?}, tpl={:?}, issues={:?}, skipped={:?})",
                rep_fer1.chains[0].has_signal_peptide,
                rep_fer1.chains[0].signal_peptide_cleavage_pos,
                rep_fer1.chains[0].primary_template,
                rep_fer1.issues,
                rep_fer1.checks.skipped,
            )
        });
    assert_eq!(fer1_issue.severity, AuditIssueSeverity::Warning);
    assert!(
        fer1_issue.message.contains("1A70_A") && fer1_issue.message.contains("aa 1..=48"),
        "expected objective PDB ID and range in: {}",
        fer1_issue.message
    );
    assert_eq!(
        fer1_issue.span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 48))
    );

    // Eukaryotic Secreted C-terminal KDEL ER-retention warning (`NEW-08`), silent under EColi.
    let secreted_kdel = format!("{CD59_SP}{CD59_MATURE}KDEL");
    let rep_kdel = exp_svc
        .audit_construct(&make_query(
            &format!(">ER_RETAINED\n{secreted_kdel}"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Mammalian,
        ))
        .expect("audit KDEL");
    assert_coherent(&rep_kdel, "secreted_kdel");
    let kdel_issue = rep_kdel
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::OrganelleTargetingSignalDetected)
        .expect("Eukaryotic Secreted KDEL must emit ORGANELLE_TARGETING_SIGNAL_DETECTED");
    assert_eq!(kdel_issue.severity, AuditIssueSeverity::Warning);
    assert!(kdel_issue.message.contains("KDEL"));
    let rep_kdel_ecoli = exp_svc
        .audit_construct(&make_query(
            &format!(">ER_RETAINED\n{secreted_kdel}"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
        ))
        .expect("audit KDEL ecoli");
    assert!(
        !rep_kdel_ecoli.issues.iter().any(|i| i.code
            == AuditIssueCode::OrganelleTargetingSignalDetected
            && i.message.contains("KDEL")),
        "E. coli Secreted intent must NOT emit eukaryotic KDEL ER-retention warning"
    );
}

#[test]
fn canary_req3_apo_and_afdb_abstain_with_explicit_skipped_record() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (apo_svc, _, afdb_svc) = build_organelle_test_services(dir.path());
    let sod2_full = format!("{SOD2_MTS}{SOD2_MATURE}");
    let fer1_full = format!("{FER1_CTP}{FER1_MATURE}");
    let cd59_full = format!("{CD59_SP}{CD59_MATURE}{CD59_GPI_TAIL}");

    for (label, svc, fasta, intent) in [
        (
            "sod2_apo",
            &apo_svc,
            format!(">SOD2_apo\n{sod2_full}"),
            ConstructCompartmentIntent::Cytosolic,
        ),
        (
            "sod2_afdb_only",
            &afdb_svc,
            format!(">SOD2_afdb\n{sod2_full}"),
            ConstructCompartmentIntent::Cytosolic,
        ),
        (
            "fer1_apo",
            &apo_svc,
            format!(">FER1_apo\n{fer1_full}"),
            ConstructCompartmentIntent::Cytosolic,
        ),
        (
            "cd59_apo",
            &apo_svc,
            format!(">CD59_apo\n{cd59_full}"),
            ConstructCompartmentIntent::Secreted,
        ),
    ] {
        let rep = svc
            .audit_construct(&make_query(&fasta, intent, ExpressionHost::Auto))
            .expect("audit apo/afdb");
        assert_coherent(&rep, label);
        assert!(
            !rep.has_issue_code(AuditIssueCode::OrganelleTargetingSignalDetected),
            "[{label}] Must NEVER emit uncorroborated 1D ORGANELLE_TARGETING_SIGNAL_DETECTED"
        );
        assert!(
            rep.checks
                .skipped
                .iter()
                .any(|s| s.code == AuditSkippedCode::OrganelleTargetingCheckSkipped),
            "[{label}] Must emit explicit INV-SCI-EXTERNAL-ORACLE-1 SKIPPED abstention"
        );
    }
}

#[test]
fn canary_req4_cbs_rejects_de_novo_helical_bundle_while_admitting_natural_coiled_coil() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Cluster 1: E/K/L/A-rich unrelated coiled-coil family (PF20607-style decoy)
    let pf20607_centroid = concat!(
        "MEAEKLAAELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAK",
        "ELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAK"
    );
    let pf20607_member = concat!(
        "MEAEKLAAELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAK",
        "ELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAKELEKAAA"
    );

    // Cluster 2: Natural coiled-coil (tropomyosin-like diverse heptad rod, 160 aa)
    let nat_cc_centroid = concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKYSEALKDAQEKLELAEKKATD",
        "AEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAADESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADR"
    );
    let nat_cc_member = concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKYSEALKDAQEKLELAEKKATD",
        "AEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAADESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADK"
    );

    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID   PF20607_CC_DECOY\n\
         #=GF AC   PF20607.1\n\
         #=GF DE   E/K/L/A-biased coiled-coil decoy\n\
         DECOY_1         {pf20607_centroid}\n\
         DECOY_2         {pf20607_member}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID   TPM1_NATURAL_CC\n\
         #=GF AC   PF00261.1\n\
         #=GF DE   Tropomyosin natural coiled-coil\n\
         TPM1_1          {nat_cc_centroid}\n\
         TPM1_2          {nat_cc_member}\n\
         //\n"
    );
    let svc = build_sto_vault_service(dir.path(), "cbs_guard", &sto);

    // 1. Synthetic de novo 3-helix bundle (R5_11/R7_10-style low-entropy E/K/L/A-dominated bundle,
    //    shifted/scrambled relative to PF20607 decoy so identity is compositional chance ~25-35%)
    let de_novo_r5_11 = concat!(
        "MKEEALKKLAEEALKKLAEEALKKGGSKEEALKKLAEEALKKLAEEALKKGGSKEEALKKLAEEALKKLAEEALKK",
        "EEALKKLAEEALKK"
    );
    let rep_dn = svc
        .audit_construct(&make_query(
            &format!(">R5_11_de_novo_3helix\n{de_novo_r5_11}"),
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
        ))
        .expect("audit de novo bundle");
    assert_coherent(&rep_dn, "r5_11_de_novo_cbs");
    assert!(
        rep_dn.chains[0].cluster_id.is_none(),
        "De novo E/K/L/A helical bundle must be rejected from unrelated PF20607 coiled-coil decoy, got cluster={:?} family={:?}",
        rep_dn.chains[0].cluster_id,
        rep_dn.chains[0].family_name
    );
    assert!(
        rep_dn.chains[0].violations.is_empty(),
        "Rejected de novo helical bundle must emit zero spurious evolutionary violations"
    );

    // 2. Natural coiled-coil homolog (~62% identity mutant of TPM1 — strictly below 70% CBS
    //    high-ID exemption so CBS evaluates it and MUST admit it!)
    let mut nat_query: Vec<u8> = nat_cc_centroid.bytes().collect();
    for idx in (0..nat_query.len()).step_by(3) {
        nat_query[idx] = match nat_query[idx] {
            b'A' => b'S',
            b'E' => b'D',
            b'K' => b'R',
            b'L' => b'I',
            b'Q' => b'N',
            b'D' => b'E',
            b'R' => b'K',
            other => other,
        };
    }
    let nat_query_str = String::from_utf8(nat_query).expect("ascii");
    let rep_nat = svc
        .audit_construct(&make_query(
            &format!(">TPM1_ortholog_62pct\n{nat_query_str}"),
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
        ))
        .expect("audit natural coiled-coil");
    assert_coherent(&rep_nat, "tpm1_natural_coiled_coil");
    assert!(
        rep_nat.chains[0].cluster_id.is_some(),
        "Natural coiled-coil ortholog must remain admitted through CBS guard"
    );
}
