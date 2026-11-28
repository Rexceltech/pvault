//! Wave 1 PR 4 self-contained integration canary suite (`pvault-audit`).
//!
//! Locks down all 7 requirements end-to-end through the public `VaultService::audit_construct`
//! and `pvault_core::biophysics` APIs using purely synthetic in-tempdir `.pvault` / `.p3d` vaults:
//! 1. `BTN` off ungated fast-path (Trastuzumab LC / `LEAKV` negative; BCCP `AMKM` / `PS00188` /
//!    `AviTag` / Streptavidin `PF01382` positive).
//! 2. mTOR per-chain `(chain_id, ligand_code)` holo cofactor deduplication while retaining all
//!    validated spatial clusters in `cofactor_pocket_mask`.
//! 3. Bare & 3D `HxxxH` retirement (zero duplicate alongside 3D `ZN`).
//! 4. Clostridium `[4Fe-4S]` ferredoxin vs. `GATA`/`NHR` C4 gating & Pfam/3D corroboration.
//! 5. `@furin_dibasic` folded Ig/Fab & buried scissile-bond (`HSE-up > 12`) demotion to `Info`,
//!    unmodeled `P1'` fail-open to `Warning`, and actionable-first multi-site selection.
//! 6. `LOW_COMPLEXITY_HOMOPOLYMER` across `C*50`, `K*80`, `E*80`, `W*60`, `His6-TEV-W*60`, and
//!    `His6-MBP-W*16` for all compartment intents (`Cytosolic`/`Secreted`/`Membrane`) while
//!    sparing `His6`/`His8` tags and `(GGGGS)x3` linkers.
//! 7. `DUPLICATE_CHAIN_HEADER` (`Warning`) for non-identical sequences sharing a FASTA header vs.
//!    silent admission of identical homomers.
//! 8. Order-invariant 7..=9 aa multimer peptide (`pMHC` `GILGFVFTL`) admission, invalid-partner
//!    rejection, and truthful `PDB_ALREADY_SOLVED` / `HomologComplexKnown` chain-count prose.
//! 9. Finding #2 low-res disulfide `&& -> ||` conjunction (`Cα=6.0 Å, Cβ=7.1 Å` p53 Cys135–Cys275)
//!    and cytosolic non-Ig gating vs. secreted true-positive preservation.
//! 10. Bug M1 `IsoelectricBufferAuditDto::strip_titration_curves()` invariance & `NaN` fail-closed.

#![expect(clippy::expect_used, reason = "Integration canary assertions")]

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{
    AuditDiagnosticCode, AuditIssueSeverity, CofactorProvenance, ConstructAuditQuery,
    ConstructAuditReportDto, ConstructNoveltyStatus, VaultAuditExt, check_report_coherence,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructPreFlightStatus, IsoelectricBufferAuditDto,
    evaluate_isoelectric_buffer_audit,
};
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, EntropyBin, ExperimentalResolution, Residue, StructureSource,
    TaxId, TopologyMode, VaultEntityKind,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, OnceLock};

const HIS6_TEV_PREFIX: &str = "MGSSHHHHHHSSGENLYFQG";
const SIGNAL_PEPTIDE_20: &str = "MKWVTFISLLFLFSSAYSAQ";

const CANONICAL_GFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

/// Trastuzumab kappa light chain variable domain (110 aa, canonical IMGT V-domain).
const TRASTUZUMAB_LC_110: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQP",
    "EDFATYYCQQHYTTPPTFGQGTKVEIKRTV"
);

/// Human `IgG1` b12-like kappa light chain with CDR-L1 `RSRRV` inside canonical IMGT `C23..W41..YYC88`.
const IGG1_B12_LC_FURIN: &str = concat!(
    "EIVLTQSPGTLSLSPGERATLSCRASQRSRRVLAWYQQKPGQAPRLLIYGASSRATGIPDRFSGSGSGTDFTLTISRLEP",
    "EDFAVYYCQQYGSSPLTFGGGTKVEIKRTV"
);

/// Compact 115-aa Fab heavy chain partner.
const FAB_H_115: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
    "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTL"
);

/// HLA-A*02:01-like 110-aa globular heavy chain for pMHC multimer canaries.
const HLA_HEAVY_110: &str = concat!(
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGT",
    "LRGYYNQSEAGSHTVQRMYGCDVGSDWRFL"
);

/// Human beta-2-microglobulin (99 aa) for pMHC multimer canaries.
const B2M_99: &str = concat!(
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYAC",
    "RVNHVTLSQPKIVKWDRDM"
);

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn assert_coherent(label: &str, rep: &ConstructAuditReportDto) {
    let violations = check_report_coherence(rep);
    assert!(
        violations.is_empty(),
        "{label}: coherence violations: {violations:?}"
    );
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

fn synthesize_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let mut angles = vec![helix; residues.len()];
    if residues.len() >= 30 {
        let turn = compact_alpha_hairpin_turn();
        let stride = if residues.len() < 50 {
            residues.len() / 2
        } else {
            22
        };
        let mut pos = stride;
        while pos + 8 < residues.len() {
            angles[pos] = turn[0];
            angles[pos + 1] = turn[1];
            angles[pos + 2] = turn[2];
            pos += stride + 3;
        }
    }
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
    atoms: &[BackboneResidueAtoms],
    resolution_a: f32,
    cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, atoms, None).expect("valid frame");
    frame.quality_q = vec![20u8; residues.len()];
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: format!("Experimental {acc}"),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
            .expect("span"),
        resolution: ExperimentalResolution::from_angstroms(resolution_a),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: extract_3di_sequence(atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: cofactor_contacts,
    }
}

fn build_service_with_pdom(
    dir: &Path,
    stockholm: &str,
    p3d_chains: Vec<P3dChainInput>,
    pdom_entries: &[(&str, &str, &str, &str)],
) -> VaultService<LocalMmapStorage> {
    let pv_path = dir.join("canary.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| vw.add_cluster(c))
        .expect("stockholm");
    vw.finish(&pv_path).expect("finish pvault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("open pvault")).expect("reader"),
    );
    let mut svc = VaultService::new(reader);
    if !p3d_chains.is_empty() {
        let p3d_path = dir.join("canary.p3d");
        let mut pw = StructureVaultWriter::new();
        for ch in p3d_chains {
            pw.add_chain(ch).expect("add p3d chain");
        }
        pw.finish(&p3d_path).expect("finish p3d");
        let p3d_reader = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
                .expect("p3d reader"),
        );
        svc = svc.with_structure_vault(p3d_reader);
    }
    if !pdom_entries.is_empty() {
        let pfam_path = dir.join("pfam_a.pvault");
        let mut pfam_w = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice)
            .with_spool_dir(dir);
        for &(fam_ac, fam_id, member_acc, seq_str) in pdom_entries {
            let slice = parse_res(seq_str);
            let len_u16 = u16::try_from(slice.len()).expect("len");
            pfam_w
                .add_cluster_with_tiers(
                    IngestCluster {
                        family_accession: fam_ac.to_owned(),
                        family_id_name: fam_id.to_owned(),
                        centroid: slice.clone(),
                        col_entropy_bins: vec![EntropyBin::Conserved; slice.len()],
                        members: vec![IngestMember::centroid(
                            member_acc.to_owned(),
                            fam_id.to_owned(),
                            TaxId::new(9606),
                            len_u16,
                        )],
                    },
                    &[1u8],
                )
                .expect("add pdom cluster");
        }
        pfam_w.finish(&pfam_path).expect("finish pdom");
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("open pfam"))
                .expect("pfam reader"),
        );
        svc = svc.with_domain_vaults(vec![pfam_reader]);
    }
    svc
}

fn has_cofactor_code(rep: &ConstructAuditReportDto, code_upper: &str) -> bool {
    rep.chains[0]
        .cofactors
        .iter()
        .chain(rep.cofactors.iter())
        .any(|c| c.label.to_ascii_uppercase().contains(code_upper))
}

fn ccd(s: &str) -> CofactorCode {
    CofactorCode::from_ascii_trimmed(s).expect("valid ccd")
}

fn make_two_btn_templates(
    pdb_a: &str,
    pdb_b: &str,
    sec: &str,
    seq: &str,
    contacts: Vec<u16>,
) -> Vec<P3dChainInput> {
    let atoms = synthesize_globular_backbone(&parse_res(seq));
    vec![
        make_experimental_chain(
            pdb_a,
            Some(sec),
            seq,
            &atoms,
            1.8,
            vec![ccd("BTN")],
            contacts.clone(),
        ),
        make_experimental_chain(
            pdb_b,
            Some(sec),
            seq,
            &atoms,
            1.9,
            vec![ccd("BTN")],
            contacts,
        ),
    ]
}

// ============================================================================
// Canary 1: Requirement 1 — Biotin (BTN) fast-path gating
// ============================================================================

#[test]
fn canary_req1_biotin_gating_rejects_trastuzumab_and_leakv_and_preserves_canonical_targets() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Negative 1: Trastuzumab kappa LC (`R8_05`).
    // Negative 2: Generic helical protein with `LEAKV` / `IEAKV` (no `M-K` dipeptide!).
    let leakv_seq = concat!(
        "MKVLIFWAGSTNQLDEAKVLEAKVAGSTNQLDIEAKVAGSTNQLDEAKVAGSTNQLDKVLIFWAGSTNQLD",
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATY"
    );
    // Positive 1: BCCP containing canonical `AMKM` / `PS00188` (`VEVMKM`).
    let bccp_seq = concat!(
        "MKVLIFWAGSTNQLDVEVMKMMNQSTAVILDEKRNQSTAVILDEKRNQSTAVILDEKRNQSTAVILDEKR",
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATY"
    );
    // Positive 2: Engineered BirA `AviTag` (`GLNDIFEAQKIEWHE`) embedded inside the construct core.
    let avitag_seq = format!(
        "{}GLNDIFEAQKIEWHE{}",
        &CANONICAL_GFP[..30],
        &CANONICAL_GFP[45..110]
    );
    // Positive 3: Streptavidin (no `AMKM` / `AviTag`, corroborated via `.pdom` `PF01382` Avidin).
    let strep_seq = concat!(
        "DPSKDSKAQVSAAEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSG",
        "TALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS"
    );

    let sto = format!(
        "{}{}{}{}{}",
        build_deep_stockholm_cluster("TRAST_LC", "Q8TRA1", TRASTUZUMAB_LC_110, &[]),
        build_deep_stockholm_cluster("LEAKV_NEG", "Q8LEA1", leakv_seq, &[]),
        build_deep_stockholm_cluster("BCCP_POS", "Q8BCC1", bccp_seq, &[]),
        build_deep_stockholm_cluster("AVITAG_POS", "Q8AVI1", &avitag_seq, &[]),
        build_deep_stockholm_cluster("STREP_POS", "P22629", strep_seq, &[]),
    );
    let mut p3d = Vec::new();
    p3d.extend(make_two_btn_templates(
        "1N8Z_A",
        "1FVD_A",
        "Q8TRA1",
        TRASTUZUMAB_LC_110,
        vec![25, 26, 27, 28],
    ));
    p3d.extend(make_two_btn_templates(
        "2LEA_A",
        "3LEA_A",
        "Q8LEA1",
        leakv_seq,
        vec![20, 21, 22, 23],
    ));
    p3d.extend(make_two_btn_templates(
        "1BDO_A",
        "2BDO_A",
        "Q8BCC1",
        bccp_seq,
        vec![16, 17, 18, 19],
    ));
    p3d.extend(make_two_btn_templates(
        "1AVI_A",
        "2AVI_A",
        "Q8AVI1",
        &avitag_seq,
        vec![35, 36, 37, 38],
    ));
    p3d.extend(make_two_btn_templates(
        "1STP_A",
        "2STP_A",
        "P22629",
        strep_seq,
        vec![25, 26, 27, 28],
    ));
    let svc = build_service_with_pdom(
        dir.path(),
        &sto,
        p3d,
        &[("PF01382.22", "Avidin", "P22629/10-120", &strep_seq[9..120])],
    );

    for (label, seq, expect_btn) in [
        ("Trastuzumab LC (R8_05)", TRASTUZUMAB_LC_110, false),
        ("Generic helical LEAKV/IEAKV", leakv_seq, false),
        ("BCCP AMKM/VEVMKM", bccp_seq, true),
        ("AviTag fusion", avitag_seq.as_str(), true),
        ("Streptavidin PF01382", strep_seq, true),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">q\n{seq}\n")))
            .expect("audit");
        assert_coherent(label, &rep);
        assert_eq!(
            has_cofactor_code(&rep, "BTN"),
            expect_btn,
            "{label}: unexpected BTN cofactor state, got {:?}",
            rep.chains[0].cofactors
        );
    }
}

// ============================================================================
// Canary 2: Requirement 1 — mTOR per-chain holo cofactor dedup + pocket mask
// ============================================================================

#[test]
fn canary_req1_mtor_per_chain_dedup_retains_single_anp_ihp_and_protects_all_clusters() {
    let dir = tempfile::tempdir().expect("tempdir");
    // 150-aa extended helix with exposed Cys inside 3 widely separated spatial pockets (>35 A apart).
    let mut seq_bytes = b"AEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAKAEAAK"
        .to_vec();
    for c_idx in [12usize, 72, 132] {
        seq_bytes[c_idx] = b'C';
    }
    let mtor_seq = String::from_utf8(seq_bytes).expect("utf8");
    let residues = parse_res(&mtor_seq);
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let atoms = synthesize_ideal_backbone(&residues, &vec![helix; residues.len()]);
    let contacts: Vec<u16> = vec![11, 12, 13, 14, 71, 72, 73, 74, 131, 132, 133, 134];

    // Leave Cys at 12, 72, 132 unconserved in the clade so Cys-scrub WOULD mutate them unless
    // `cofactor_pocket_mask` protects all 3 disjoint spatial cofactor clusters!
    let sto = build_deep_stockholm_cluster("MTOR_FAM", "P42345", &mtor_seq, &[]);
    let p3d = vec![
        make_experimental_chain(
            "4JSP_A",
            Some("P42345"),
            &mtor_seq,
            &atoms,
            2.1,
            vec![ccd("ANP"), ccd("IHP")],
            contacts.clone(),
        ),
        make_experimental_chain(
            "5FLC_A",
            Some("P42345"),
            &mtor_seq,
            &atoms,
            2.2,
            vec![ccd("ANP"), ccd("IHP")],
            contacts,
        ),
    ];
    let svc = build_service_with_pdom(dir.path(), &sto, p3d, &[]);
    let fasta = format!(">mTOR\n{mtor_seq}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_rescue = true;
    q.detail = pvault_audit::AuditDetailLevel::Full;
    let rep = svc.audit_construct(&q).expect("mTOR audit");
    assert_coherent("mTOR R5_08", &rep);

    let chain_anp = rep.chains[0]
        .cofactors
        .iter()
        .filter(|c| c.label.to_ascii_uppercase().contains("ANP"))
        .count();
    let chain_ihp = rep.chains[0]
        .cofactors
        .iter()
        .filter(|c| c.label.to_ascii_uppercase().contains("IHP"))
        .count();
    let report_anp = rep
        .cofactors
        .iter()
        .filter(|c| c.label.to_ascii_uppercase().contains("ANP"))
        .count();
    let report_ihp = rep
        .cofactors
        .iter()
        .filter(|c| c.label.to_ascii_uppercase().contains("IHP"))
        .count();
    assert_eq!(
        (chain_anp, chain_ihp, report_anp, report_ihp),
        (1, 1, 1, 1),
        "mTOR must deduplicate ANP and IHP to strictly 1 entry each per chain: {:?}",
        rep.chains[0].cofactors
    );
    let protected_1based: [u16; 12] = [12, 13, 14, 15, 72, 73, 74, 75, 132, 133, 134, 135];
    for variant in &rep.chains[0].recommended_variants {
        for m in &variant.mutations_applied {
            assert!(
                !protected_1based.contains(&m.expressed_pos.get()),
                "Rescue variant mutated pocket residue {} inside one of the 3 cofactor clusters: {:?}",
                m.expressed_pos.get(),
                variant
            );
        }
    }
}

// ============================================================================
// Canary 3: Requirement 2 — Retire bare & 3D HxxxH duplicate alongside 3D ZN
// ============================================================================

#[test]
fn canary_req2_hx3h_retired_no_duplicate_alongside_3d_zn() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Embed `HEAAH` (`HxxxH` at 0-based 40..=44) + nearby metal donor `E` at 47 & `H` at 48.
    let hx3h_seq = format!(
        "{}HEAAHAAEHD{}",
        &CANONICAL_GFP[..40],
        &CANONICAL_GFP[50..110]
    );
    let sto = build_deep_stockholm_cluster("HX3H_FAM", "Q9HXH1", &hx3h_seq, &[40, 44, 47, 48]);

    // 1. Bare 1D (no .p3d): zero metal cofactors emitted.
    let bare_svc = build_service_with_pdom(dir.path(), &sto, Vec::new(), &[]);
    let bare_rep = bare_svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">bare\n{hx3h_seq}\n")))
        .expect("bare hx3h");
    assert_coherent("bare HxxxH", &bare_rep);
    assert!(
        bare_rep.chains[0].cofactors.is_empty(),
        "Bare 1D HxxxH must be retired: {:?}",
        bare_rep.chains[0].cofactors
    );

    // 2. With 3D holo ZN template (0-based donor contacts H40, H44, E47, H48): strictly 1 PdbHolo ZN.
    let dir2 = tempfile::tempdir().expect("tempdir2");
    let atoms = synthesize_globular_backbone(&parse_res(&hx3h_seq));
    let p3d = vec![
        make_experimental_chain(
            "1ZNH_A",
            Some("Q9HXH1"),
            &hx3h_seq,
            &atoms,
            1.8,
            vec![ccd("ZN")],
            vec![40, 44, 47, 48],
        ),
        make_experimental_chain(
            "2ZNH_A",
            Some("Q9HXH1"),
            &hx3h_seq,
            &atoms,
            1.9,
            vec![ccd("ZN")],
            vec![40, 44, 47, 48],
        ),
    ];
    let holo_svc = build_service_with_pdom(dir2.path(), &sto, p3d, &[]);
    let holo_rep = holo_svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">holo\n{hx3h_seq}\n")))
        .expect("holo hx3h");
    assert_coherent("holo ZN + HxxxH", &holo_rep);
    assert!(
        holo_rep.chains[0]
            .cofactors
            .iter()
            .all(|c| c.provenance != CofactorProvenance::Motif1d),
        "HxxxH must never emit a Motif1d duplicate alongside 3D ZN: {:?}",
        holo_rep.chains[0].cofactors
    );
    assert!(
        has_cofactor_code(&holo_rep, "ZN"),
        "3D holo ZN must be preserved: {:?}",
        holo_rep.chains[0].cofactors
    );
}

// ============================================================================
// Canary 4: Requirement 2 — Clostridium [4Fe-4S] ferredoxin vs. GATA / NHR C4
// ============================================================================

#[test]
fn canary_req2_ferredoxin_suppresses_gata_and_bare_gata_nhr_require_corroboration() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Sequence matching BOTH `[4Fe-4S]` (`CIACGACKPECP`) AND `GATA` (`CxxC` + 17 aa + `CxxC`).
    let ferredoxin_seq = concat!(
        "MAYVINDSGACIACGACKPECPVNCIQEGSICIDCGSCASVCPVGAPNPED",
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEG"
    );
    // Bare GATA (`CxxC` + 17 aa + `CxxC`) without any Fe-S motif, Pfam, or 3D ZN.
    let bare_gata_seq = concat!(
        "MVSKGEELFTGVVPILVELDCKACGSTNQLDEAKVAGSTNQCQAC",
        "DGDVNGHKFSVSGEGEGDATYGKLTLKFI"
    );
    // Bare NHR (`CxxC` + 13 aa + `CxxC`) without Pfam or 3D ZN.
    let bare_nhr_seq = concat!(
        "MVSKGEELFTGVVPILVELDCKACGSTNQLDEAKVAGCQAC",
        "DGDVNGHKFSVSGEGEGDATYGKLTLKFI"
    );

    let sto = format!(
        "{}{}{}",
        build_deep_stockholm_cluster("FER_FAM", "P00195", ferredoxin_seq, &[]),
        build_deep_stockholm_cluster("GATA_FAM", "Q9GAT1", bare_gata_seq, &[]),
        build_deep_stockholm_cluster("NHR_FAM", "Q9NHR1", bare_nhr_seq, &[]),
    );
    let svc_no_pdom = build_service_with_pdom(dir.path(), &sto, Vec::new(), &[]);

    // 1. Clostridium ferredoxin: emits Fe-S, NEVER misfires GATA / NHR ZnF!
    let fer_rep = svc_no_pdom
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ferredoxin\n{ferredoxin_seq}\n"
        )))
        .expect("ferredoxin");
    assert_coherent("Clostridium ferredoxin R3_04", &fer_rep);
    assert!(
        fer_rep.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("Fe-S") || c.label.contains("4Fe-4S")),
        "Ferredoxin must preserve Fe-S cofactor: {:?}",
        fer_rep.chains[0].cofactors
    );
    assert!(
        !fer_rep.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("GATA") || c.label.contains("Zinc")),
        "Ferredoxin must NOT misfire GATA/NHR ZnF: {:?}",
        fer_rep.chains[0].cofactors
    );

    // 2. Bare uncorroborated GATA & NHR must abstain.
    for (label, seq) in [("bare GATA", bare_gata_seq), ("bare NHR", bare_nhr_seq)] {
        let rep = svc_no_pdom
            .audit_construct(&ConstructAuditQuery::new(&format!(">q\n{seq}\n")))
            .expect("bare c4");
        assert_coherent(label, &rep);
        assert!(
            rep.chains[0].cofactors.is_empty(),
            "{label} without Pfam/3D corroboration must abstain: {:?}",
            rep.chains[0].cofactors
        );
    }

    // 3. Pfam-corroborated GATA (`PF00320`) preserves GATA ZnF cofactor.
    let dir2 = tempfile::tempdir().expect("tempdir2");
    let svc_pdom = build_service_with_pdom(
        dir2.path(),
        &sto,
        Vec::new(),
        &[("PF00320.30", "GATA", "Q9GAT1/15-55", &bare_gata_seq[14..55])],
    );
    let pdom_rep = svc_pdom
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">gata_pdom\n{bare_gata_seq}\n"
        )))
        .expect("pdom gata");
    assert_coherent("Pfam-corroborated GATA", &pdom_rep);
    assert!(
        pdom_rep.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("GATA") || c.label.contains("Zinc")),
        "Pfam PF00320 GATA must preserve ZnF cofactor: {:?}",
        pdom_rep.chains[0].cofactors
    );
}

// ============================================================================
// Canary 5: Requirement 2 — @furin_dibasic Ig demotion, burial, fail-open & multi-site
// ============================================================================

fn build_buried_coil_furin_atoms(seq: &[Residue], p1_idx: usize) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    // Extended coil angles (outside alpha-helix / beta-sheet DSSP H-bond geometry).
    let coil = (-75.0_f32.to_radians(), 145.0_f32.to_radians(), pi);
    let mut atoms = synthesize_ideal_backbone(seq, &vec![coil; seq.len()]);
    let p1 = atoms[p1_idx];
    let p1_prime = atoms[p1_idx + 1];

    let unit_frame = |a: BackboneResidueAtoms| -> ([f32; 3], [f32; 3], [f32; 3]) {
        let u = [a.cb[0] - a.ca[0], a.cb[1] - a.ca[1], a.cb[2] - a.ca[2]];
        let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-4);
        let ux = [u[0] / norm, u[1] / norm, u[2] / norm];
        let ref_v = if ux[0].abs() < 0.8 {
            [1.0_f32, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let bx = [
            ux[1] * ref_v[2] - ux[2] * ref_v[1],
            ux[2] * ref_v[0] - ux[0] * ref_v[2],
            ux[0] * ref_v[1] - ux[1] * ref_v[0],
        ];
        let bn = (bx[0] * bx[0] + bx[1] * bx[1] + bx[2] * bx[2])
            .sqrt()
            .max(1e-4);
        let bx = [bx[0] / bn, bx[1] / bn, bx[2] / bn];
        let by = [
            ux[1] * bx[2] - ux[2] * bx[1],
            ux[2] * bx[0] - ux[0] * bx[2],
            ux[0] * bx[1] - ux[1] * bx[0],
        ];
        (ux, bx, by)
    };
    let (u1, b1x, b1y) = unit_frame(p1);
    let (u2, b2x, b2y) = unit_frame(p1_prime);

    // Place 18 neighbors in P1's upper hemisphere (`idx < p1_idx - 5`, preserved even in the
    // truncated partial template `..=p1_idx`) and 18 neighbors in P1''s upper hemisphere
    // (`idx > p1_idx + 5`), spaced >= 3.8 A apart so each residue stays anchored cleanly.
    let mut placed_p1 = 0usize;
    let mut placed_p1p = 0usize;
    for (idx, atom) in atoms.iter_mut().enumerate() {
        let (center, ux, bx, by, slot) = if idx + 5 < p1_idx && placed_p1 < 18 {
            let s = placed_p1;
            placed_p1 += 1;
            (p1.ca, u1, b1x, b1y, s)
        } else if idx > p1_idx + 5 && placed_p1p < 18 {
            let s = placed_p1p;
            placed_p1p += 1;
            (p1_prime.ca, u2, b2x, b2y, s)
        } else {
            continue;
        };
        let ring = (slot / 6) as f32;
        let angle = ((slot % 6) as f32) * (2.0 * pi / 6.0) + ring * 0.5;
        let h = 4.2 + ring * 2.1;
        let r = 3.8 + (slot % 2) as f32 * 1.4;
        let target = [
            center[0] + ux[0] * h + (bx[0] * angle.cos() + by[0] * angle.sin()) * r,
            center[1] + ux[1] * h + (bx[1] * angle.cos() + by[1] * angle.sin()) * r,
            center[2] + ux[2] * h + (bx[2] * angle.cos() + by[2] * angle.sin()) * r,
        ];
        let shift = [
            target[0] - atom.ca[0],
            target[1] - atom.ca[1],
            target[2] - atom.ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms
}

#[test]
fn canary_req2_furin_dibasic_ig_demotion_burial_fail_open_and_multi_site() {
    let dir = tempfile::tempdir().expect("tempdir");
    // 1. Folded IgG1 b12 kappa LC CDR-L1 `RSRRV` (`R2_01`/`R2_02`).
    let b12_sp = format!("{SIGNAL_PEPTIDE_20}{IGG1_B12_LC_FURIN}");
    // 2. Multi-site Ig-linker fusion: folded IgG1 b12 CDR-L1 `RSRRV` + exposed linker `RAKR`.
    let ig_linker = format!("{b12_sp}GGGGSGGGGSRAKRGGGGSGGGGS");
    // 3. Non-Ig coil with buried scissile bond (`RAKR` at 1-based 31..=34, P1=R34 idx 33, P1'=S35 idx 34).
    let non_ig_core = format!(
        "{SIGNAL_PEPTIDE_20}AGSTNQLDEKRAKRSAGSTNQLDEKAGSTNQLDEKAGSTNQLDEKAGSTNQLDEKAGSTNQLDEK"
    );
    let non_ig_res = parse_res(&non_ig_core);
    let buried_atoms = build_buried_coil_furin_atoms(&non_ig_res, 33);
    // Partial template truncating right after P1 (idx 33, len 34) so P1' (idx 34) is UNMODELED!
    let partial_seq = &non_ig_core[..34];
    let partial_atoms = buried_atoms[..34].to_vec();

    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("B12_FAM", "Q9B120", &b12_sp, &[]),
        build_deep_stockholm_cluster("FUR_COIL", "Q9FUR1", &non_ig_core, &[]),
    );
    let p3d_full = vec![make_experimental_chain(
        "1FUR_A",
        Some("Q9FUR1"),
        &non_ig_core,
        &buried_atoms,
        1.8,
        Vec::new(),
        Vec::new(),
    )];
    let svc_full = build_service_with_pdom(dir.path(), &sto, p3d_full, &[]);

    let run_sec = |svc: &VaultService<LocalMmapStorage>, seq: &str| {
        let fasta = format!(">q\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        svc.audit_construct(&q).expect("secreted audit")
    };

    // 1. IgG1 b12 CDR-L1 -> demoted to Info.
    let b12_rep = run_sec(&svc_full, &b12_sp);
    assert_coherent("IgG1 b12 CDR-L1", &b12_rep);
    let b12_furin = b12_rep
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite)
        .expect("IgG1 b12 should emit EndogenousProteaseCleavageSite at Info");
    assert_eq!(b12_furin.severity, AuditIssueSeverity::Info);

    // 2. Multi-site Ig + exposed linker `RAKR` -> Warning pointing at the linker site!
    let fusion_rep = run_sec(&svc_full, &ig_linker);
    assert_coherent("Ig-linker multi-site Furin", &fusion_rep);
    let fusion_furin = fusion_rep
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite)
        .expect("Ig-linker fusion should emit EndogenousProteaseCleavageSite");
    assert_eq!(fusion_furin.severity, AuditIssueSeverity::Warning);
    assert!(
        fusion_furin.span.is_some_and(|s| s.start_1based() > 130),
        "Multi-site Furin must select exposed linker RAKR over folded CDR-L1: {:?}",
        fusion_furin.span
    );

    // 3. Buried 3D scissile bond (both P1 & P1' HSE-up > 12) -> Info.
    let buried_rep = run_sec(&svc_full, &non_ig_core);
    assert_coherent("Buried 3D scissile Furin", &buried_rep);
    let buried_furin = buried_rep
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite)
        .expect("Buried coil Furin should emit at Info");
    assert_eq!(buried_furin.severity, AuditIssueSeverity::Info);

    // 4. Partial 3D template (P1 buried, P1' unmodeled) -> fails open to Warning!
    let dir2 = tempfile::tempdir().expect("tempdir2");
    let p3d_part = vec![make_experimental_chain(
        "2FUR_A",
        Some("Q9FUR1"),
        partial_seq,
        &partial_atoms,
        1.8,
        Vec::new(),
        Vec::new(),
    )];
    let svc_part = build_service_with_pdom(dir2.path(), &sto, p3d_part, &[]);
    let part_rep = run_sec(&svc_part, &non_ig_core);
    assert_coherent("Partial 3D unmodeled P1' fail-open", &part_rep);
    let part_furin = part_rep
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite)
        .expect("Unmodeled P1' must fail open to Warning");
    assert_eq!(part_furin.severity, AuditIssueSeverity::Warning);
}

// ============================================================================
// Canary 6: Requirement 3 — Homopolymer & Aromatic Guard across all intents
// ============================================================================

#[test]
fn canary_req3_homopolymer_guard_all_intents_and_his_tag_negative_controls() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("GFP_FAM", "P42212", CANONICAL_GFP, &[]);
    let svc = build_service_with_pdom(dir.path(), &sto, Vec::new(), &[]);

    let tagged_w60 = format!("{HIS6_TEV_PREFIX}{}", "W".repeat(60));
    let mbp_w16 = format!(
        "{HIS6_TEV_PREFIX}{}{}",
        &CANONICAL_GFP[..120],
        "W".repeat(16)
    );
    let positives = [
        ("C*50", "C".repeat(50)),
        ("K*80", "K".repeat(80)),
        ("E*80", "E".repeat(80)),
        ("W*60", "W".repeat(60)),
        ("His6-TEV-W*60", tagged_w60),
        ("His6-MBP-W*16", mbp_w16),
    ];
    for (name, seq) in &positives {
        for intent in [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let fasta = format!(">q\n{seq}\n");
            let mut q = ConstructAuditQuery::new(&fasta);
            q.intent = intent;
            let rep = svc.audit_construct(&q).expect("homopolymer audit");
            assert_coherent(&format!("{name} ({intent:?})"), &rep);
            let homo_hits: Vec<_> = rep
                .issues
                .iter()
                .filter(|d| d.code == AuditDiagnosticCode::LowComplexityHomopolymer)
                .collect();
            assert_eq!(
                homo_hits.len(),
                1,
                "{name} ({intent:?}): expected strictly 1 LOW_COMPLEXITY_HOMOPOLYMER, got {homo_hits:?}"
            );
            assert_eq!(homo_hits[0].severity, AuditIssueSeverity::Warning);
            assert_ne!(
                rep.status,
                ConstructPreFlightStatus::Pass,
                "{name} ({intent:?}): extreme homopolymer must NOT pass"
            );
            assert!(
                !rep.checks
                    .passed
                    .iter()
                    .any(|p| p.as_str() == "GLOBULAR_ORDER_AND_HYDROPATHY_PASS"),
                "{name} ({intent:?}): must NOT emit GLOBULAR_ORDER_AND_HYDROPATHY_PASS"
            );
        }
    }

    // Negative controls: His6/His8 tags and (GGGGS)x3 linker on globular GFP must NOT fire.
    for (name, seq) in [
        ("His6-GFP", format!("MHHHHHHGGS{CANONICAL_GFP}")),
        ("His8-GFP", format!("MHHHHHHHHGGS{CANONICAL_GFP}")),
        ("GFP-(GGGGS)x3", format!("{CANONICAL_GFP}GGGGSGGGGSGGGGS")),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">q\n{seq}\n")))
            .expect("neg control");
        assert_coherent(name, &rep);
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::LowComplexityHomopolymer),
            "{name}: benign tag/linker must NOT emit LOW_COMPLEXITY_HOMOPOLYMER"
        );
    }
}

// ============================================================================
// Canary 7: Requirement 3 — Duplicate Non-Identical FASTA Header Warning
// ============================================================================

#[test]
fn canary_req3_duplicate_chain_header_non_identical_warns_and_homodimer_silent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("FAB_L", "Q8FAB1", TRASTUZUMAB_LC_110, &[]),
        build_deep_stockholm_cluster("FAB_H", "Q8FAB2", FAB_H_115, &[]),
    );
    let svc = build_service_with_pdom(dir.path(), &sto, Vec::new(), &[]);

    // 1. S1_04: duplicate `>ChainA` with DIFFERENT sequences -> DUPLICATE_CHAIN_HEADER Warning.
    let conflict_fasta = format!(">ChainA\n{TRASTUZUMAB_LC_110}\n>ChainA\n{FAB_H_115}\n");
    let conflict_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&conflict_fasta))
        .expect("dup header conflict");
    assert_coherent("S1_04 duplicate header conflict", &conflict_rep);
    let dup = conflict_rep
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::DuplicateChainHeader)
        .expect("must emit DUPLICATE_CHAIN_HEADER");
    assert_eq!(dup.severity, AuditIssueSeverity::Warning);

    // 2. Identical homodimer sharing `>ChainA` -> silent (0 DUPLICATE_CHAIN_HEADER).
    let homodimer_fasta = format!(">ChainA\n{TRASTUZUMAB_LC_110}\n>ChainA\n{TRASTUZUMAB_LC_110}\n");
    let homo_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&homodimer_fasta))
        .expect("homodimer");
    assert_coherent("identical homodimer header", &homo_rep);
    assert!(
        !homo_rep
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::DuplicateChainHeader),
        "Identical homodimer copies sharing a header must NOT emit DUPLICATE_CHAIN_HEADER"
    );
}

// ============================================================================
// Canary 8: Requirement 3 — 7..=9 aa pMHC Peptide Admission & Novelty Prose
// ============================================================================

fn build_pmhc_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("HLA_FAM", "P01892", HLA_HEAVY_110, &[]),
        build_deep_stockholm_cluster("B2M_FAM", "P61769", B2M_99, &[]),
    );
    let hla_atoms = synthesize_globular_backbone(&parse_res(HLA_HEAVY_110));
    let mut b2m_atoms = synthesize_globular_backbone(&parse_res(B2M_99));
    for a in &mut b2m_atoms {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += 5.0;
        }
    }
    let p3d = vec![
        make_experimental_chain(
            "1HHK_A",
            Some("P01892"),
            HLA_HEAVY_110,
            &hla_atoms,
            1.9,
            Vec::new(),
            Vec::new(),
        ),
        make_experimental_chain(
            "1HHK_B",
            Some("P61769"),
            B2M_99,
            &b2m_atoms,
            1.9,
            Vec::new(),
            Vec::new(),
        ),
    ];
    build_service_with_pdom(dir, &sto, p3d, &[])
}

#[test]
fn canary_req3_pmhc_9mer_admission_order_invariance_and_truthful_novelty_prose() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_pmhc_service(dir.path());

    // 1. 3-chain pMHC in BOTH orders: 9-aa `GILGFVFTL` admitted, 3 chains, HomologComplexKnown "2/3".
    for (label, fasta) in [
        (
            "pMHC [HLA, B2M, Pep]",
            format!(">HLA\n{HLA_HEAVY_110}\n>B2M\n{B2M_99}\n>Pep\nGILGFVFTL\n"),
        ),
        (
            "pMHC [Pep, HLA, B2M]",
            format!(">Pep\nGILGFVFTL\n>HLA\n{HLA_HEAVY_110}\n>B2M\n{B2M_99}\n"),
        ),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&fasta))
            .expect("pMHC audit");
        assert_coherent(label, &rep);
        assert_eq!(
            rep.chains.len(),
            3,
            "{label}: all 3 chains must be retained"
        );
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::TooShortPeptide),
            "{label}: 9-aa MHC-I peptide must NOT emit TooShortPeptide"
        );
        assert_eq!(
            rep.novelty_status,
            ConstructNoveltyStatus::HomologComplexKnown,
            "{label}: 2/3 matched PDB must be HomologComplexKnown, not AlreadySolved"
        );
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.message.contains("spans all 2 chains")),
            "{label}: must NEVER falsely claim 'spans all 2 chains' on a 3-chain submission: {:?}",
            rep.issues
        );
    }

    // 2. Monomer 9-aa & [Pep, DNA] still emit TooShortPeptide.
    let mono_pep = svc
        .audit_construct(&ConstructAuditQuery::new(">Pep\nGILGFVFTL\n"))
        .expect("mono pep");
    assert_coherent("monomer 9-aa peptide", &mono_pep);
    assert!(
        mono_pep
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TooShortPeptide)
    );
    let dna_partner = format!(">Pep\nGILGFVFTL\n>DNA\n{}\n", "ATGGCTAGC".repeat(12));
    let pep_dna = svc
        .audit_construct(&ConstructAuditQuery::new(&dna_partner))
        .expect("pep + dna");
    assert_coherent("[Pep, DNA] short-peptide guard", &pep_dna);
    assert!(
        pep_dna
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TooShortPeptide)
    );

    // 3. [DNA, HLA, B2M] preserves AlreadySolved (`INV-AUDIT-SHORT-CIRCUIT-5`) with truthful "2/3 submitted chains".
    let dna_2prot = format!(
        ">DNA\n{}\n>HLA\n{HLA_HEAVY_110}\n>B2M\n{B2M_99}\n",
        "ATGGCTAGC".repeat(12)
    );
    let rep_sc = svc
        .audit_construct(&ConstructAuditQuery::new(&dna_2prot))
        .expect("DNA + HLA + B2M");
    assert_coherent("[DNA, HLA, B2M] novelty prose", &rep_sc);
    assert_eq!(rep_sc.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let solved_diag = rep_sc
        .issues
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::PdbAlreadySolved)
        .expect("must emit PdbAlreadySolved");
    assert!(
        solved_diag.message.contains("2/3 submitted chains")
            && !solved_diag.message.contains("spans all 2 chains"),
        "Prose must honestly state 2/3 submitted chains: {}",
        solved_diag.message
    );
}

// ============================================================================
// Canary 9: Requirement 4 — Finding #2 Low-Res Disulfide Conjunction & Cytosolic p53
// ============================================================================

fn orient_ideal_cys_at(ca_target: [f32; 3], cb_dir_target: [f32; 3]) -> BackboneResidueAtoms {
    let pi = std::f32::consts::PI;
    let unit = synthesize_ideal_backbone(
        &[Residue::C],
        &[(-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi)],
    )[0];
    let norm3 = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
    let basis = |d: [f32; 3]| -> ([f32; 3], [f32; 3], [f32; 3]) {
        let e1 = norm3(d);
        let r = if e1[0].abs() < 0.8 {
            [1.0_f32, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e2 = norm3(cross(e1, r));
        let e3 = cross(e1, e2);
        (e1, e2, e3)
    };
    let (s1, s2, s3) = basis([
        unit.cb[0] - unit.ca[0],
        unit.cb[1] - unit.ca[1],
        unit.cb[2] - unit.ca[2],
    ]);
    let (t1, t2, t3) = basis(cb_dir_target);
    let xform = |p: [f32; 3]| -> [f32; 3] {
        let rel = [p[0] - unit.ca[0], p[1] - unit.ca[1], p[2] - unit.ca[2]];
        let c1 = dot(rel, s1);
        let c2 = dot(rel, s2);
        let c3 = dot(rel, s3);
        [
            ca_target[0] + c1 * t1[0] + c2 * t2[0] + c3 * t3[0],
            ca_target[1] + c1 * t1[1] + c2 * t2[1] + c3 * t3[1],
            ca_target[2] + c1 * t1[2] + c2 * t2[2] + c3 * t3[2],
        ]
    };
    BackboneResidueAtoms {
        n: xform(unit.n),
        ca: ca_target,
        c: xform(unit.c),
        o: xform(unit.o),
        cb: xform(unit.cb),
    }
}

fn build_two_cys_lowres_atoms(
    seq: &[Residue],
    cys_i: usize,
    cys_j: usize,
    ca_dist: f32,
    cb_dist: f32,
) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
    let mut atoms = synthesize_ideal_backbone(seq, &vec![ext; seq.len()]);
    // Place non-Cys atoms far away (`y >= 28 A`) so both Cys are surface-exposed AND preceded by
    // polymer gaps that force `AnchoredTorsionFrame` to store exact `(n, ca, c)` anchors!
    for (idx, a) in atoms.iter_mut().enumerate() {
        let x = idx as f32 * 3.8;
        let y = 28.0 + (idx % 3) as f32;
        let shift = [x - a.ca[0], y - a.ca[1], -a.ca[2]];
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    // Orient ideal tetrahedral L-Cys frames so NeRF round-trip preserves exact Ca-Ca and Cb-Cb!
    let dx = ((ca_dist - cb_dist) / (2.0 * 1.52)).clamp(-0.98, 0.98);
    let dy = (1.0 - dx * dx).max(0.01).sqrt();
    atoms[cys_i] = orient_ideal_cys_at([0.0, 0.0, 0.0], [dx, -dy, 0.0]);
    atoms[cys_j] = orient_ideal_cys_at([ca_dist, 0.0, 0.0], [-dx, -dy, 0.0]);
    atoms
}

fn build_diverse_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVILGPFYHW";
    let base = centroid_seq.as_bytes();
    for row in 1..=20usize {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if protected_cols0.contains(&col) {
                continue;
            }
            if (col * 5 + row * 3) % 3 == 0 {
                let cand = alts[(col * 7 + row * 11) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_DIV_{row:02} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

fn audit_lowres_two_cys_case(
    pdb_acc: &str,
    uniprot_acc: &str,
    seq: &str,
    cys_pair: (usize, usize),
    dists: (f32, f32),
    intent: ConstructCompartmentIntent,
) -> ConstructAuditReportDto {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto =
        build_diverse_stockholm_cluster("LOWRES_SS", uniprot_acc, seq, &[cys_pair.0, cys_pair.1]);
    let res = parse_res(seq);
    let atoms = build_two_cys_lowres_atoms(&res, cys_pair.0, cys_pair.1, dists.0, dists.1);
    let svc = build_service_with_pdom(
        dir.path(),
        &sto,
        vec![make_experimental_chain(
            pdb_acc,
            Some(uniprot_acc),
            seq,
            &atoms,
            3.0,
            Vec::new(),
            Vec::new(),
        )],
        &[],
    );
    let fasta = format!(">q\n{seq}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.intent = intent;
    svc.audit_construct(&q).expect("lowres audit")
}

#[test]
fn canary_req4_finding2_lowres_disulfide_p53_conjunction_and_cytosolic_gate() {
    let mut base_bytes = b"MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFIATTGKLPAPWPTLVTTLTYGVQAFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVK"
        .to_vec();
    base_bytes[22] = b'C';
    base_bytes[87] = b'C';
    let p53_like = String::from_utf8(base_bytes).expect("utf8");
    let sec_like = format!("{SIGNAL_PEPTIDE_20}{p53_like}");

    // 1. Cytosolic p53 Cys135-Cys275 geometry (`Ca=6.0 A, Cb=7.1 A`) -> NOT suppressed!
    let rep_div = audit_lowres_two_cys_case(
        "1TUP_A",
        "P04637",
        &p53_like,
        (22, 87),
        (6.0, 7.1),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_coherent("p53 Ca=6.0 Cb=7.1", &rep_div);
    assert!(
        !rep_div
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::PutativeConservedDisulfideLowres),
        "p53 Ca=6.0/Cb=7.1 MUST NOT emit PUTATIVE_CONSERVED_DISULFIDE_LOWRES"
    );
    assert_eq!(
        rep_div.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface")
            .exposed_free_cysteines_total_count,
        2,
        "Both exposed free cysteines must remain reported on cytosolic p53"
    );

    // 2. Cytosolic non-Ig even with tight `Ca=6.0, Cb=5.0` -> still abstains!
    let rep_cyto = audit_lowres_two_cys_case(
        "2TUP_A",
        "P04637",
        &p53_like,
        (22, 87),
        (6.0, 5.0),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_coherent("cytosolic non-Ig Ca=6.0 Cb=5.0", &rep_cyto);
    assert!(
        !rep_cyto
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::PutativeConservedDisulfideLowres),
        "Cytosolic non-Ig pair must not emit PUTATIVE_CONSERVED_DISULFIDE_LOWRES"
    );

    // 3. True secreted SP+ low-res disulfide (`Ca=7.0, Cb=5.0`) -> detected!
    let rep_sec = audit_lowres_two_cys_case(
        "3SEC_A",
        "Q9SEC1",
        &sec_like,
        (42, 107),
        (7.0, 5.0),
        ConstructCompartmentIntent::Secreted,
    );
    assert_coherent("secreted true low-res disulfide", &rep_sec);
    assert!(
        rep_sec
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::PutativeConservedDisulfideLowres),
        "True secreted low-res disulfide (Ca=7.0, Cb=5.0) must still be detected"
    );
}

// ============================================================================
// Canary 10: Requirement 6 — Bug M1 `strip_titration_curves()` Invariance
// ============================================================================

#[test]
fn canary_req6_m1_isoelectric_buffer_strip_titration_curves_invariance() {
    // 1. Populated crashing construct (`pI ~ 7.4`, `|z(7.4)| < 2.0`).
    let crash_res = parse_res(&format!("M{}{}", "K".repeat(4), "D".repeat(4)));
    let mut crash_dto = evaluate_isoelectric_buffer_audit(&crash_res);
    let before_crash = crash_dto.crashes_1d_at_ph74();
    assert!(
        before_crash,
        "Expected neutral construct to crash at pH 7.4"
    );
    crash_dto.strip_titration_curves();
    assert_eq!(
        crash_dto.crashes_1d_at_ph74(),
        before_crash,
        "strip_titration_curves() must preserve crashes_1d_at_ph74() == true"
    );

    // 2. Populated clear construct (acidic GFP).
    let safe_res = parse_res(CANONICAL_GFP);
    let mut safe_dto = evaluate_isoelectric_buffer_audit(&safe_res);
    let before_safe = safe_dto.crashes_1d_at_ph74();
    assert!(!before_safe, "Expected acidic GFP to be buffer-clear");
    safe_dto.strip_titration_curves();
    assert_eq!(safe_dto.crashes_1d_at_ph74(), before_safe);

    // 3. Empty & default DTOs remain non-crashing before and after strip.
    let mut empty_dto = evaluate_isoelectric_buffer_audit(&[]);
    assert!(!empty_dto.crashes_1d_at_ph74());
    empty_dto.strip_titration_curves();
    assert!(!empty_dto.crashes_1d_at_ph74());
    assert!(!IsoelectricBufferAuditDto::default().crashes_1d_at_ph74());

    // 4. Stripped DTO with `active_pi = NaN` fails closed (`crashes_1d_at_ph74() == true`).
    let nan_pi = IsoelectricBufferAuditDto {
        active_pi: f32::NAN,
        ..IsoelectricBufferAuditDto::default()
    };
    assert!(
        nan_pi.crashes_1d_at_ph74(),
        "Non-finite active_pi on stripped DTO must fail closed"
    );
}
