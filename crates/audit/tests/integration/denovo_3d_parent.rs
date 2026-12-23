//! End-to-End De Novo 3D Parent (`.pdb`/`.cif` / `@s_<16-hex>`) & Zero-Fallthrough `ParentInputKind`
//! Integration Tests (`pvault_audit::tests::denovo_3d_parent`).

use pvault_3d::nerf::synthesize_ideal_backbone;
use pvault_3d::pdb_ingest::parse_inline_structure_chains;
use pvault_audit::{
    AuditObservationCode, ConstructAuditQuery, ParentInputKind, Structure3dCoverageTier,
    VaultAuditExt,
};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
use pvault_core::epistasis::{BatchVariantStatus, FitnessSource};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ConstructSpan1, Residue, TopologyMode};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::VaultReader;
use pvault_query::service::{
    CANONICAL_VEP_MODEL_FILENAME, MappedPvvepModel, StagedStructureBundle, StagedStructureResolver,
    VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

/// 60-aa synthetic de novo alpha-helical bundle sequence guaranteed to have ZERO homologs in our
/// unrelated test vault.
const DENOVO_CHAIN_A: &str = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTAEELAKKVKEILKKLGVEVKA";
/// 48-aa distinct partner chain B for multi-chain de novo tests.
const DENOVO_CHAIN_B: &str = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAEELAKKVKE";
/// Completely unrelated vault sequence (poly-proline / aromatic mock family).
const UNRELATED_VAULT_SEQ: &str = "WWWWPPPPYYYYFFFFWWWWPPPPYYYYFFFFWWWWPPPPYYYYFFFFWWWWPPPPYYYY";

fn three_letter(r: Residue) -> &'static str {
    match r.to_ascii_upper() {
        b'A' => "ALA",
        b'C' => "CYS",
        b'D' => "ASP",
        b'E' => "GLU",
        b'F' => "PHE",
        b'G' => "GLY",
        b'H' => "HIS",
        b'I' => "ILE",
        b'K' => "LYS",
        b'L' => "LEU",
        b'M' => "MET",
        b'N' => "ASN",
        b'P' => "PRO",
        b'Q' => "GLN",
        b'R' => "ARG",
        b'S' => "SER",
        b'T' => "THR",
        b'V' => "VAL",
        b'W' => "TRP",
        b'Y' => "TYR",
        _ => "UNK",
    }
}

fn build_synthetic_pdb(header: &str, chains: &[(char, &str, f32)]) -> String {
    let mut out = String::from(header);
    let mut serial = 1usize;
    for (chain_id, seq, bf) in chains {
        let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
            let rn = three_letter(*res);
            let rs = idx + 1;
            for (aname, elem, xyz) in [
                (" N  ", "N", bb.n),
                (" CA ", "C", bb.ca),
                (" C  ", "C", bb.c),
                (" O  ", "O", bb.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:5} {aname} {rn} {chain_id}{rs:4}    {:8.3}{:8.3}{:8.3}  1.00{:6.2}           {elem}",
                    xyz[0], xyz[1], xyz[2], bf
                );
                serial += 1;
            }
        }
        let _ = writeln!(out, "TER");
    }
    out.push_str("END\n");
    out
}

fn build_synthetic_cif(chain_id: &str, seq: &str) -> String {
    let mut out = String::from(
        "data_denovo_design\n\
         _struct.title 'AlphaFold de novo design'\n\
         loop_\n\
         _atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n\
         _atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n\
         _atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n\
         _atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let mut serial = 1usize;
    for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
        let rn = three_letter(*res);
        let rs = idx + 1;
        for (aname, elem, xyz) in [
            ("N", "N", bb.n),
            ("CA", "C", bb.ca),
            ("C", "C", bb.c),
            ("O", "O", bb.o),
        ] {
            let _ = writeln!(
                out,
                "ATOM {serial} {elem} {aname} {rn} {chain_id} {rs} {:.3} {:.3} {:.3} 1.00 92.00 {chain_id} 1",
                xyz[0], xyz[1], xyz[2]
            );
            serial += 1;
        }
    }
    out
}

fn build_unrelated_vault_service_without_p3d(dir: &Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID   UNREL\n#=GF AC   PF99999\nUNREL_CENT/1-{} {UNRELATED_VAULT_SEQ}\nUNREL_M01/1-{} {UNRELATED_VAULT_SEQ}\n//\n",
        UNRELATED_VAULT_SEQ.len(),
        UNRELATED_VAULT_SEQ.len()
    );
    let vault_path = dir.join("unrelated.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&vault_path).expect("write vault");
    let storage = LocalMmapStorage::open(&vault_path).expect("open storage");
    let reader = Arc::new(VaultReader::open(storage).expect("open reader"));

    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    let vep_path = models_dir.join(CANONICAL_VEP_MODEL_FILENAME);
    std::fs::write(&vep_path, buf.as_bytes()).expect("write pvvep08");
    let vep = Arc::new(MappedPvvepModel::open(&vep_path).expect("open pvvep08"));

    // Intentionally NO .p3d structure vault attached (`structure_vault == None`)!
    VaultService::new(reader).with_vep_model(vep)
}

fn mutate_positions(seq: &str, subs: &[(usize, char)]) -> String {
    let mut chars: Vec<char> = seq.chars().collect();
    for &(pos1, new_aa) in subs {
        chars[pos1 - 1] = new_aa;
    }
    chars.into_iter().collect()
}

fn base_audit_query<'a>(
    fasta_or_seq: &'a str,
    parent: Option<&'a str>,
    parent_chain: Option<&'a str>,
) -> ConstructAuditQuery<'a> {
    ConstructAuditQuery {
        vault_name: Some("unrelated"),
        fasta_or_seq,
        cluster_selector: None,
        parent,
        parent_chain,
        staged_structure_resolver: None,
        candidate_seqs: None,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: None,
        pairing_strategy: ParalogPairingStrategy::BestIdentity,
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        max_active_cols: ConstructAuditQuery::DEFAULT_MAX_ACTIVE_COLS,
        top_k: 16,
        dms_top_k: None,
        include_epistasis: true,
        detail: pvault_audit::AuditDetailLevel::Full,
        include_curves: false,
        batch_construct_seqs: None,
        mutations: None,
        dms_span: None,
        dna_input_mode: pvault_core::dna::DnaInputMode::Off,
        emit_dna: pvault_audit::DnaEmitMode::Off,
        avoid_enzymes: None,
        mass_spec: None,
    }
}

struct MockStagedResolver {
    bundles: HashMap<String, Arc<StagedStructureBundle>>,
}

impl StagedStructureResolver for MockStagedResolver {
    fn resolve_staged_structure(&self, handle: &str) -> anyhow::Result<Arc<StagedStructureBundle>> {
        self.bundles
            .get(handle)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Unknown staged structure handle '{handle}'"))
    }
}

#[test]
fn parent_input_kind_is_strictly_disjoint_and_zero_fallthrough() {
    assert!(matches!(
        ParentInputKind::classify("@s_0123456789abcdef#B"),
        ParentInputKind::StagedHandle("@s_0123456789abcdef#B")
    ));
    assert!(matches!(
        ParentInputKind::classify("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n"),
        ParentInputKind::InlineStructureText(_)
    ));
    assert!(matches!(
        ParentInputKind::classify(">wt\nMKTAYIAKQRQISFVKSHFSRQLEE"),
        ParentInputKind::InlineFasta(_)
    ));
    assert!(matches!(
        ParentInputKind::classify("designs/rfdiff_01.pdb#A"),
        ParentInputKind::LocalStructurePath {
            path: "designs/rfdiff_01.pdb",
            chain: Some("A")
        }
    ));
    // Vault domain slice MUST NOT be misclassified as a local file path!
    assert!(matches!(
        ParentInputKind::classify("P00533/1-120"),
        ParentInputKind::SingleTokenAccession("P00533/1-120")
    ));
    assert!(matches!(
        ParentInputKind::classify("1QYS_A"),
        ParentInputKind::SingleTokenAccession("1QYS_A")
    ));
    assert!(matches!(
        ParentInputKind::classify(&format!("{DENOVO_CHAIN_A}:{DENOVO_CHAIN_B}")),
        ParentInputKind::BareRawSequence(_)
    ));

    // Zero-fallthrough verification against live audit_construct:
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());

    // 1. Unknown @s_ handle with no resolver fails closed (never falls through to accession).
    let err_staged = svc
        .audit_construct(&base_audit_query("", Some("@s_0123456789abcdef"), None))
        .unwrap_err();
    assert!(
        err_staged.to_string().contains("@s_0123456789abcdef"),
        "expected staged-handle failure, got: {err_staged}"
    );

    // 2. Local file path on core/server surface fails closed pre-dispatch with clear hint.
    let err_path = svc
        .audit_construct(&base_audit_query("", Some("./missing_design.pdb"), None))
        .unwrap_err();
    assert!(
        err_path.to_string().contains("/api/v1/structures/stage"),
        "expected server-path fail-closed hint, got: {err_path}"
    );
}

#[test]
fn denovo_pdb_and_cif_parent_runs_full_pvvep3d_only_audit_without_vault_homologs_or_p3d() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());
    let pdb = build_synthetic_pdb(
        "TITLE     ALPHAFOLD DE NOVO BUNDLE\n",
        &[('A', DENOVO_CHAIN_A, 92.0)],
    );
    let cif = build_synthetic_cif("A", DENOVO_CHAIN_A);

    // (a) parent alone seeds primary chain directly from PDB + runs 3D surface audit
    let report_wt = svc
        .audit_construct(&base_audit_query("", Some(&pdb), None))
        .expect("parent-only de novo PDB audit");
    assert_eq!(report_wt.chains.len(), 1);
    assert_eq!(report_wt.chains[0].seq_len, DENOVO_CHAIN_A.len());
    assert_eq!(
        report_wt.chains[0].evidence_coverage.structure_3d,
        Structure3dCoverageTier::Full
    );
    assert!(
        report_wt.chains[0].surface_audit.is_some(),
        "3D surface/SAP/redox audit must run on inline de novo PDB without .p3d"
    );

    // (b) parent + sequence (< 10% mutated -> Pvvep3dOnly finite delta_e) on BOTH PDB and mmCIF
    let single_mut = mutate_positions(DENOVO_CHAIN_A, &[(10, 'P'), (25, 'W')]);
    for (label, struct_text) in [("pdb", &pdb), ("cif", &cif)] {
        let rep = svc
            .audit_construct(&base_audit_query(&single_mut, Some(struct_text), None))
            .unwrap_or_else(|e| panic!("{label} mutant audit failed: {e}"));
        let fit = rep.chains[0]
            .construct_fitness
            .as_ref()
            .expect("construct_fitness present");
        assert_eq!(
            fit.fitness_source,
            Some(FitnessSource::Pvvep3dOnly),
            "{label}: expected Pvvep3dOnly"
        );
        assert!(
            fit.delta_e_total.is_finite(),
            "{label}: expected finite delta_e_total"
        );
    }

    // (c) cropped/mature verbatim WT sub-slice (cargo_res == parent_slice) stays anchored
    let cropped_wt = &DENOVO_CHAIN_A[5..55];
    let rep_crop = svc
        .audit_construct(&base_audit_query(cropped_wt, Some(&pdb), None))
        .expect("cropped WT sub-slice audit");
    assert!(
        rep_crop.chains[0].surface_audit.is_some(),
        "verbatim cropped WT sub-slice must remain anchored to inline 3D parent"
    );

    // (d) monotonic AbstainedLowIdentity at ~80% identity AND < 50% divergence (INV-VEP-3D-ONLY-FLOOR-FAILCLOSED-6)
    let mut_80 = mutate_positions(
        DENOVO_CHAIN_A,
        &[
            (3, 'P'),
            (7, 'W'),
            (11, 'C'),
            (15, 'P'),
            (19, 'W'),
            (23, 'C'),
            (27, 'P'),
            (31, 'W'),
            (35, 'C'),
            (39, 'P'),
            (43, 'W'),
            (47, 'C'),
        ],
    );
    let rep_80 = svc
        .audit_construct(&base_audit_query(&mut_80, Some(&pdb), None))
        .expect("~80% diverged mutant audit");
    assert!(
        rep_80.chains[0].construct_fitness.is_none(),
        "~80% identity must abstain from Pvvep3dOnly scoring (construct_fitness == None)"
    );
    assert!(
        rep_80
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::ParentHomologyMismatch),
        "expected ParentHomologyMismatch abstention observation at ~80% identity, got: {:?}",
        rep_80.observations
    );

    // < 50% divergence (35 substitutions out of 60 -> ~41% identity) must ALSO abstain monotonically!
    let mut_40_subs: Vec<(usize, char)> = (1..=35).map(|p| (p, 'Y')).collect();
    let mut_40 = mutate_positions(DENOVO_CHAIN_A, &mut_40_subs);
    let rep_40 = svc
        .audit_construct(&base_audit_query(&mut_40, Some(&pdb), None))
        .expect("<50% diverged query audit");
    assert!(
        rep_40.chains[0].construct_fitness.is_none(),
        "<50% diverged query must abstain monotonically"
    );
    assert!(
        rep_40
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::ParentHomologyMismatch),
        "expected ParentHomologyMismatch abstention observation at <50% identity, got: {:?}",
        rep_40.observations
    );
}

#[test]
fn denovo_pdb_parent_supports_mutations_batch_and_dms_without_vault_homologs_or_p3d() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());
    let pdb = build_synthetic_pdb(
        "TITLE     ALPHAFOLD DE NOVO BUNDLE\n",
        &[('A', DENOVO_CHAIN_A, 92.0)],
    );

    // (f) mutations batch mode with inline PDB parent (pos 10='V', pos 15='E', pos 20='L')
    let muts = vec!["V01=V10A".to_owned(), "V02=E15A:L20A".to_owned()];
    let mut q_muts = base_audit_query("", Some(&pdb), None);
    q_muts.mutations = Some(&muts);
    let rep_muts = svc
        .audit_construct(&q_muts)
        .expect("de novo PDB parent + mutations batch");
    let lb = rep_muts
        .batch_leaderboard
        .as_ref()
        .expect("batch_leaderboard present");
    assert_eq!(lb.len(), 2);
    assert!(
        lb.iter().all(|e| {
            e.status == BatchVariantStatus::Scored && e.composite_score.is_some_and(f32::is_finite)
        }),
        "all mutations scored against de novo PDB backbone: {lb:?}"
    );

    // (g) batch_construct_seqs mode with inline PDB parent
    let batch_seqs = vec![
        format!("V1:{}", mutate_positions(DENOVO_CHAIN_A, &[(12, 'A')])),
        format!("V2:{}", mutate_positions(DENOVO_CHAIN_A, &[(18, 'G')])),
    ];
    let mut q_batch = base_audit_query("", Some(&pdb), None);
    q_batch.batch_construct_seqs = Some(&batch_seqs);
    let rep_batch = svc
        .audit_construct(&q_batch)
        .expect("de novo PDB parent + batch_construct_seqs");
    let lb_batch = rep_batch
        .batch_leaderboard
        .as_ref()
        .expect("batch_leaderboard present");
    assert_eq!(lb_batch.len(), 2);

    // (h) dms_span mode with inline PDB parent
    let mut q_dms = base_audit_query("", Some(&pdb), None);
    q_dms.dms_span = Some(ConstructSpan1::from_raw_1based(10, 15).expect("valid span"));
    let rep_dms = svc
        .audit_construct(&q_dms)
        .expect("de novo PDB parent + dms_span");
    let dms = rep_dms.dms_window.as_ref().expect("dms_window present");
    assert!(
        !dms.top_single_mutants.is_empty(),
        "DMS window on de novo PDB must score single mutants"
    );
}

#[test]
fn multichain_pdb_parent_selection_rules_and_max_audit_chains_cap() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());

    // Multi-chain heterodimer PDB (A + B)
    let dimer_pdb = build_synthetic_pdb(
        "TITLE     DE NOVO HETERODIMER\n",
        &[('A', DENOVO_CHAIN_A, 90.0), ('B', DENOVO_CHAIN_B, 88.0)],
    );

    // Rule 1: Explicit parent_chain selects exact chain
    let rep_b = svc
        .audit_construct(&base_audit_query("", Some(&dimer_pdb), Some("B")))
        .expect("explicit parent_chain B");
    assert_eq!(rep_b.chains.len(), 1);
    assert_eq!(rep_b.chains[0].seq_len, DENOVO_CHAIN_B.len());

    let err_missing_chain = svc
        .audit_construct(&base_audit_query("", Some(&dimer_pdb), Some("Z")))
        .unwrap_err();
    assert!(err_missing_chain.to_string().contains('A'));
    assert!(err_missing_chain.to_string().contains('B'));

    // Rule 2: 2-chain query FASTA binds 1:1 against 2-chain PDB
    let multimer_fasta = format!(
        ">cA\n{}\n>cB\n{}",
        mutate_positions(DENOVO_CHAIN_A, &[(10, 'A')]),
        mutate_positions(DENOVO_CHAIN_B, &[(8, 'A')])
    );
    let rep_multi = svc
        .audit_construct(&base_audit_query(&multimer_fasta, Some(&dimer_pdb), None))
        .expect("1:1 multimer binding");
    assert_eq!(rep_multi.chains.len(), 2);

    // Rule 3: Single-chain query auto-matches unambiguous chain with >= 75% cov & >= 80% id,
    // immune to a short 100%-id fragment chain!
    let short_frag = &DENOVO_CHAIN_A[0..15];
    let frag_and_full_pdb = build_synthetic_pdb(
        "TITLE     FULL PLUS SHORT FRAGMENT\n",
        &[('F', short_frag, 90.0), ('A', DENOVO_CHAIN_A, 92.0)],
    );
    let mut_a = mutate_positions(DENOVO_CHAIN_A, &[(20, 'G')]);
    let rep_auto = svc
        .audit_construct(&base_audit_query(&mut_a, Some(&frag_and_full_pdb), None))
        .expect("auto-match ignores short 100%-id fragment and picks full chain A");
    assert_eq!(rep_auto.chains.len(), 1);
    assert_eq!(
        rep_auto.chains[0]
            .construct_fitness
            .as_ref()
            .expect("fitness")
            .fitness_source,
        Some(FitnessSource::Pvvep3dOnly)
    );

    // Rule 3 ambiguous homodimer fails closed listing available chains
    let homodimer_pdb = build_synthetic_pdb(
        "TITLE     HOMODIMER\n",
        &[('A', DENOVO_CHAIN_A, 90.0), ('B', DENOVO_CHAIN_A, 90.0)],
    );
    let err_ambig = svc
        .audit_construct(&base_audit_query(&mut_a, Some(&homodimer_pdb), None))
        .unwrap_err();
    assert!(
        err_ambig.to_string().contains("ambiguous")
            || err_ambig.to_string().contains("parent_chain"),
        "expected ambiguity fail-closed error, got: {err_ambig}"
    );

    // Rule 4: Parent-only with > 16 chains fails closed with MAX_AUDIT_CHAINS hint
    let chain_labels: Vec<char> = "ABCDEFGHIJKLMNOPQ".chars().collect();
    let specs: Vec<(char, &str, f32)> = chain_labels
        .iter()
        .map(|&c| (c, DENOVO_CHAIN_B, 85.0))
        .collect();
    let big_pdb = build_synthetic_pdb("TITLE     17-MER\n", &specs);
    let err_cap = svc
        .audit_construct(&base_audit_query("", Some(&big_pdb), None))
        .unwrap_err();
    assert!(
        err_cap.to_string().contains("16"),
        "expected MAX_AUDIT_CHAINS=16 cap error, got: {err_cap}"
    );

    // StagedStructureResolver integration via @s_<16-hex>#B
    let parsed_dimer = parse_inline_structure_chains(&dimer_pdb, Some("dimer.pdb")).expect("parse");
    let bundle = Arc::new(StagedStructureBundle::from_parsed_inline(&parsed_dimer));
    let mut map = HashMap::new();
    map.insert("@s_0123456789abcdef".to_owned(), bundle);
    let resolver = MockStagedResolver { bundles: map };
    let mut q_staged = base_audit_query("", Some("@s_0123456789abcdef#B"), None);
    q_staged.staged_structure_resolver = Some(&resolver);
    let rep_staged = svc.audit_construct(&q_staged).expect("staged @s_#B audit");
    assert_eq!(rep_staged.chains.len(), 1);
    assert_eq!(rep_staged.chains[0].seq_len, DENOVO_CHAIN_B.len());
}

fn build_shifted_synthetic_pdb(header: &str, chains: &[(char, &str, [f32; 3], f32)]) -> String {
    let mut out = String::from(header);
    let mut serial = 1usize;
    for &(chain_id, seq, shift, bf) in chains {
        let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
            let rn = three_letter(*res);
            let rs = idx + 1;
            for (aname, elem, xyz) in [
                (" N  ", "N", bb.n),
                (" CA ", "C", bb.ca),
                (" C  ", "C", bb.c),
                (" O  ", "O", bb.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:5} {aname} {rn} {chain_id}{rs:4}    {:8.3}{:8.3}{:8.3}  1.00{:6.2}           {elem}",
                    xyz[0] + shift[0],
                    xyz[1] + shift[1],
                    xyz[2] + shift[2],
                    bf
                );
                serial += 1;
            }
        }
        let _ = writeln!(out, "TER");
    }
    out.push_str("END\n");
    out
}

const EXP_PDB_HDR: &str =
    "EXPDTA    X-RAY DIFFRACTION\nREMARK   2 RESOLUTION.    1.85 ANGSTROMS.\n";

fn chain0_de_and_iface(rep: &pvault_audit::ConstructAuditReportDto) -> (u32, u16) {
    let de_bits = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("chain 0 fitness")
        .delta_e_total
        .to_bits();
    let iface = rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("chain 0 surf")
        .protected_interface_residues_count;
    (de_bits, iface)
}

#[test]
fn multichain_inline_and_staged_rules_1_3_pvvep_and_surface_audit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());

    let mono_pdb =
        build_shifted_synthetic_pdb(EXP_PDB_HDR, &[('A', DENOVO_CHAIN_A, [0.0, 0.0, 0.0], 20.0)]);
    let contact_pdb = build_shifted_synthetic_pdb(
        EXP_PDB_HDR,
        &[
            ('A', DENOVO_CHAIN_A, [0.0, 0.0, 0.0], 20.0),
            ('B', DENOVO_CHAIN_B, [5.5, 0.0, 0.0], 20.0),
        ],
    );
    let distant_pdb = build_shifted_synthetic_pdb(
        EXP_PDB_HDR,
        &[
            ('A', DENOVO_CHAIN_A, [0.0, 0.0, 0.0], 20.0),
            ('B', DENOVO_CHAIN_B, [120.0, 0.0, 0.0], 20.0),
        ],
    );
    // Interior E5W substitution: under `SyntheticPvvep08Spec::default()` (`0.05/sqrt(d)` random
    // MPNN weights superimposed on `Struct3dTowerV4` query-only MJ/helix skips), E5W preserves a
    // clean non-zero partner-message delta above `f32` ULP rounding.
    let mut_a = mutate_positions(DENOVO_CHAIN_A, &[(5, 'W')]);

    // Monomer baseline vs. distant non-contacting partner (120 A): bit-identical PVVEP, 0 interface.
    let (mono_bits, mono_iface) = chain0_de_and_iface(
        &svc.audit_construct(&base_audit_query(&mut_a, Some(&mono_pdb), None))
            .expect("monomer audit"),
    );
    let (dist_bits, dist_iface) = chain0_de_and_iface(
        &svc.audit_construct(&base_audit_query(&mut_a, Some(&distant_pdb), Some("A")))
            .expect("distant partner audit"),
    );
    assert_eq!(mono_iface, 0);
    assert_eq!(dist_iface, 0);
    assert_eq!(mono_bits, dist_bits);

    // Rule 1 (explicit parent_chain=A), Rule 3 (auto-match), & staged @s_<hex>#A:
    let (r1_bits, r1_iface) = chain0_de_and_iface(
        &svc.audit_construct(&base_audit_query(&mut_a, Some(&contact_pdb), Some("A")))
            .expect("rule 1"),
    );
    assert_ne!(mono_bits, r1_bits);
    assert!(r1_iface > 0);

    let (r3_bits, r3_iface) = chain0_de_and_iface(
        &svc.audit_construct(&base_audit_query(&mut_a, Some(&contact_pdb), None))
            .expect("rule 3"),
    );
    assert_eq!(r3_bits, r1_bits);
    assert!(r3_iface > 0);

    let parsed_contact =
        parse_inline_structure_chains(&contact_pdb, Some("boltz_complex.pdb")).expect("parse");
    let bundle = Arc::new(StagedStructureBundle::from_parsed_inline(&parsed_contact));
    let mut map = HashMap::new();
    map.insert("@s_abcdef0123456789".to_owned(), bundle);
    let resolver = MockStagedResolver { bundles: map };
    let mut q_staged = base_audit_query(&mut_a, Some("@s_abcdef0123456789#A"), None);
    q_staged.staged_structure_resolver = Some(&resolver);
    let (staged_bits, staged_iface) =
        chain0_de_and_iface(&svc.audit_construct(&q_staged).expect("staged rule 1"));
    assert_eq!(staged_bits, r1_bits);
    assert!(staged_iface > 0);
}

#[test]
fn multichain_inline_rules_2_4_heterodimer_and_homodimer() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());

    let contact_pdb = build_shifted_synthetic_pdb(
        EXP_PDB_HDR,
        &[
            ('A', DENOVO_CHAIN_A, [0.0, 0.0, 0.0], 20.0),
            ('B', DENOVO_CHAIN_B, [5.5, 0.0, 0.0], 20.0),
        ],
    );
    let homodimer_pdb = build_shifted_synthetic_pdb(
        EXP_PDB_HDR,
        &[
            ('A', DENOVO_CHAIN_A, [0.0, 0.0, 0.0], 20.0),
            ('B', DENOVO_CHAIN_A, [5.5, 0.0, 0.0], 20.0),
        ],
    );
    let mut_a = mutate_positions(DENOVO_CHAIN_A, &[(15, 'W')]);
    let mut_b = mutate_positions(DENOVO_CHAIN_B, &[(15, 'W')]);

    let rep_r1 = svc
        .audit_construct(&base_audit_query(&mut_a, Some(&contact_pdb), Some("A")))
        .expect("rule 1 ref");
    let r1_de = rep_r1.chains[0]
        .construct_fitness
        .as_ref()
        .expect("r1 fitness")
        .delta_e_total;

    // Rule 2 (N:N multimer FASTA): both chains get partner PVVEP + interface protection.
    let multimer_fasta = format!(">cA\n{mut_a}\n>cB\n{mut_b}");
    let rep_r2 = svc
        .audit_construct(&base_audit_query(&multimer_fasta, Some(&contact_pdb), None))
        .expect("rule 2 multimer");
    assert_eq!(rep_r2.chains.len(), 2);
    assert_eq!(
        rep_r2.chains[0]
            .construct_fitness
            .as_ref()
            .expect("r2 chain A fitness")
            .delta_e_total
            .to_bits(),
        r1_de.to_bits()
    );
    assert!(
        rep_r2.chains[0]
            .surface_audit
            .as_ref()
            .expect("r2 A surf")
            .protected_interface_residues_count
            > 0
            && rep_r2.chains[1]
                .surface_audit
                .as_ref()
                .expect("r2 B surf")
                .protected_interface_residues_count
                > 0
    );

    // Rule 4 (parent-only on contacting homodimer): SpineClassKey preserves distinct chain coords.
    let rep_homo_r4 = svc
        .audit_construct(&base_audit_query("", Some(&homodimer_pdb), None))
        .expect("rule 4 homodimer");
    assert_eq!(rep_homo_r4.chains.len(), 2);
    assert!(
        rep_homo_r4.chains[0]
            .surface_audit
            .as_ref()
            .expect("homodimer surf")
            .protected_interface_residues_count
            > 0
    );
}

fn build_boltz_cys_cif(seq_a: &str, seq_b: &str, plddt_a: f32, plddt_b: f32) -> String {
    let mut out = String::from(
        "data_boltz_model_0\n\
         _struct.title 'Boltz-2 predicted heterodimer complex'\n\
         loop_\n\
         _atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n\
         _atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n\
         _atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n\
         _atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let mut serial = 1usize;
    for (cid, seq, shift, plddt) in [
        ("A", seq_a, [0.0f32, 0.0, 0.0], plddt_a),
        ("B", seq_b, [3.9f32, 0.0, 0.0], plddt_b),
    ] {
        let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
            let rn = three_letter(*res);
            let rs = idx + 1;
            for (aname, elem, xyz) in [
                ("N", "N", bb.n),
                ("CA", "C", bb.ca),
                ("C", "C", bb.c),
                ("O", "O", bb.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM {serial} {elem} {aname} {rn} {cid} {rs} {:.3} {:.3} {:.3} 1.00 {plddt:.2} {cid} 1",
                    xyz[0] + shift[0],
                    xyz[1] + shift[1],
                    xyz[2] + shift[2]
                );
                serial += 1;
            }
        }
    }
    out
}

#[test]
fn non_pdb_id_boltz_af3_complex_spine_interface_disulfide_and_plddt_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_unrelated_vault_service_without_p3d(tmp.path());

    let seq_a_cys = mutate_positions(DENOVO_CHAIN_A, &[(15, 'C')]);
    let seq_b_cys = mutate_positions(DENOVO_CHAIN_B, &[(15, 'C')]);

    // 1. High-pLDDT (90.0) Boltz-2 complex: non-PDB-ID chains pair via SameFrameBundleId!
    let high_cif = build_boltz_cys_cif(&seq_a_cys, &seq_b_cys, 90.0, 90.0);
    let mut q_high = base_audit_query("", Some(&high_cif), None);
    q_high.intent = ConstructCompartmentIntent::Secreted;
    let rep_high = svc
        .audit_construct(&q_high)
        .expect("high-pLDDT boltz complex");
    assert_eq!(rep_high.chains.len(), 2);
    let surf_a_high = rep_high.chains[0].surface_audit.as_ref().expect("surf A");
    let surf_b_high = rep_high.chains[1].surface_audit.as_ref().expect("surf B");
    assert!(
        surf_a_high.protected_interface_residues_count > 0
            && surf_b_high.protected_interface_residues_count > 0
    );
    assert!(
        surf_a_high.interchain_disulfide_cysteines_count > 0
            && surf_b_high.interchain_disulfide_cysteines_count > 0
    );
    assert!(!rep_high.covalent_complex_components.is_empty());

    // 2. Disordered partner chain B (pLDDT = 35.0 < 50): 0 false interfaces & 0 false disulfides!
    let low_cif = build_boltz_cys_cif(&seq_a_cys, &seq_b_cys, 90.0, 35.0);
    let mut q_low = base_audit_query("", Some(&low_cif), None);
    q_low.intent = ConstructCompartmentIntent::Secreted;
    let rep_low = svc
        .audit_construct(&q_low)
        .expect("low-pLDDT boltz complex");
    let surf_a_low = rep_low.chains[0]
        .surface_audit
        .as_ref()
        .expect("surf A low");
    assert_eq!(surf_a_low.protected_interface_residues_count, 0);
    assert_eq!(surf_a_low.interchain_disulfide_cysteines_count, 0);
    assert!(rep_low.covalent_complex_components.is_empty());
}
