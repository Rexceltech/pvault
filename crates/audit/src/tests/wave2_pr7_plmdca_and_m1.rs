//! Wave 2 PR 7 regression suite:
//! - Requirement 1 (`INV-PLMDCA-LAZY-GATE-1`): lazy `plmDCA` gating across default/abstaining
//!   audits, `ContactMfDcaOnly` unanchored `include_epistasis`, single-chain & multi-domain
//!   Condition (c)/(d) lazy upgrades, 3D contact `distance_angstroms` preservation, and fail-closed
//!   fallback on shallow clades.
//! - Requirement 3 (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`): synthetic cloning initiator `Met1`
//!   exemption for subcloned cytosolic internal domains (`"M" + domain`) vs. full-length
//!   `--parent` and clade centroids across MSA, `MsaPlusMpnn3d`, `Mpnn3dOnly`, and multi-domain
//!   chimeras, plus all negative controls (anchor precedence, `mat_s0 > 0`, `ref_pos0 == 0`,
//!   non-Met, N-terminal mismatch cluster, and shallow `< 25 aa` truncation).

use crate::chain_eval::mpnn::{
    ChainMpnnCache, Mpnn3dOnlyEvalInput, try_evaluate_mpnn_3d_only_fitness_outcome,
};
use crate::chain_eval::{
    CachedDomainTableEntry, DomainCoverSegment, DomainTableCacheRequest, FitnessEvalOutcome,
    InitiatorMet1Exemption, SegmentPass2PolicyCtx, detect_synthetic_initiator_m1_vs_ref,
    initial_primary_pool_pass2_policy, is_segment_non_globular_idr_or_sp_overhang,
    pre_reduce_multidomain_cluster_plans, resolve_segment_pool_pass2_policy,
};
use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{ResolvedParentChain, ResolvedParentSource};
use crate::structural_model::{DomainResidueMap, DomainTopologySpan};
use crate::{ConstructAuditQuery, VaultAuditExt};
use pvault_3d::mpnn::{
    MPNN_VOCAB_SIZE, MpnnConfig, MpnnModelKind, format::canonical_tensor_lengths,
    serialize_mpnn_weights,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::epistasis::{
    EpistasisGatingMode, FitnessSource, MutationalEffectClass, PottsSolvePolicy, PottsSolverRegime,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, ConstructSpan1, ExperimentalResolution, P3dChainId, Residue,
    SequenceTermini, StructureSource, TaxId, TopologyMode,
};
use pvault_ingest::parse_stockholm_stream;
use pvault_query::service::discovery::{HoistedEpistasisBuildOptions, PrecomputedCluster3d};
use pvault_query::service::{
    EpistasisPoolPass2Policy, MpnnModelSet, PROTEIN_MPNN_WEIGHTS_FILENAME, VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, ResolvedSequenceEnsemble3D,
    StoredEnsemble3D, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid AA"))
        .collect()
}

fn make_diverse_seq(len: usize, seed: u64) -> String {
    const ALPH: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut out = String::with_capacity(len);
    for i in 0..len {
        let mix = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .rotate_left(19);
        let idx = usize::try_from(mix % 20).unwrap_or(0);
        out.push(ALPH[idx] as char);
    }
    out
}

/// Builds a deep Stockholm family (`Neff >= 80`) where each homolog mutates a staggered 25%
/// subset of non-conserved columns (`(p + h) % 4 == 0`), guaranteeing:
/// 1. `centroid` matches the exact column consensus at 100% of positions (`medoid_idx == 0`),
/// 2. every pair of sequences has `<= 75% < 80%` Ekeberg identity (`Neff == n_homologs + 1`),
/// 3. `conserved_cols` remain 100% invariant (`H_smooth < 0.1 bits`).
fn build_deep_plmdca_stockholm(
    fam_id: &str,
    fam_ac: &str,
    centroid: &str,
    conserved_cols: &[usize],
    n_homologs: usize,
) -> String {
    const ALPH: &[u8] = b"ADEFGHIKLMNPQRSTVWY";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC {fam_ac}\n");
    let _ = writeln!(sto, "{fam_id}_CENTROID {centroid}");
    let bytes = centroid.as_bytes();
    for h in 0..n_homologs {
        let mut row = bytes.to_vec();
        let mut state = (h as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (p, slot) in row.iter_mut().enumerate() {
            if conserved_cols.contains(&p) || (p + h) % 4 != 0 {
                continue;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let idx = usize::try_from(state % (ALPH.len() as u64)).unwrap_or(0);
            let mut aa = ALPH[idx];
            if aa == *slot {
                aa = ALPH[(idx + 1) % ALPH.len()];
            }
            *slot = aa;
        }
        let s = std::str::from_utf8(&row).expect("utf8");
        let _ = writeln!(sto, "{fam_id}_H{h:03}/1-{} {s}", row.len());
    }
    sto.push_str("//\n");
    sto
}

fn build_synthetic_p3d_chain(acc: &str, seq: &[Residue]) -> P3dChainInput {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
    let mut frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame0");
    frame.quality_q = vec![92u8; seq.len()];
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: format!("Synthetic 3D template {acc}"),
        tax_id: TaxId::new(9606),
        residues: seq.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
        source: StructureSource::WwPdb,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_precomputed_p3d(acc: &str, seq: &[Residue]) -> PrecomputedCluster3d {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame0");
    frame0.quality_q = vec![92u8; seq.len()];
    PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::WwPdb),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")),
            full_chain_len: u16::try_from(seq.len()).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: None,
            mean_b_factor: Some(18.0),
            resolution_angstroms: Some(1.8),
            primary_accession: Some(acc.to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
}

fn write_tiny_mpnn_model(dir: &Path) -> Arc<MpnnModelSet> {
    let mpnn_dir = dir.join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir mpnn");
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let lens = canonical_tensor_lengths(cfg);
    let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.01_f32; n]).collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let buf = serialize_mpnn_weights(cfg, MpnnModelKind::ProteinMpnn, &refs, "MIT License (test)")
        .expect("serialize pvmpnn");
    std::fs::write(mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME), buf.as_bytes())
        .expect("write pvmpnn");
    Arc::new(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("discover mpnn"))
}

fn build_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
    mpnn_models: Option<Arc<MpnnModelSet>>,
) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("pr7.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open"),
    );
    let mut svc = VaultService::new(reader);
    if !p3d_chains.is_empty() {
        let p3d_path = dir.join("pr7.p3d");
        let mut pw = StructureVaultWriter::new();
        for ch in p3d_chains {
            pw.add_chain(ch).expect("add p3d chain");
        }
        pw.finish(&p3d_path).expect("finish p3d");
        let p3d_reader = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
                .expect("open p3d"),
        );
        svc = svc.with_structure_vault(p3d_reader);
    }
    if let Some(m) = mpnn_models {
        svc = svc.with_mpnn_models(m);
    }
    svc
}

#[test]
fn test_lazy_plmdca_policy_skip_mfdca_and_lossless_upgrade_with_3d_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let centroid = make_diverse_seq(96, 0x1010_2020);
    let centroid_res = parse_res(&centroid);
    let sto = build_deep_plmdca_stockholm("DEEP_DOM", "PF99001", &centroid, &[15, 30, 45, 60], 110);
    let p3d = build_precomputed_p3d("DEEP_DOM_CENTROID", &centroid_res);
    let svc = build_service(dir.path(), &sto, Vec::new(), None);
    let cid_deep = ClusterId::new(0).expect("cid 0");

    let (clade_skip, mut tbl_skip) = svc
        .build_hoisted_epistasis_table_with_options(
            cid_deep,
            HoistedEpistasisBuildOptions {
                max_active_cols: 48,
                top_k: 16,
                precomputed_3d: Some(&p3d),
                potts_policy: PottsSolvePolicy::Skip,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
        .expect("skip build");
    let (clade_mfdca, mut tbl_mfdca) = svc
        .build_hoisted_epistasis_table_with_options(
            cid_deep,
            HoistedEpistasisBuildOptions {
                max_active_cols: 48,
                top_k: 16,
                precomputed_3d: Some(&p3d),
                potts_policy: PottsSolvePolicy::ContactMfDcaOnly,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
        .expect("mfdca build");
    let (clade_eager, tbl_eager) = svc
        .build_hoisted_epistasis_table_with_options(
            cid_deep,
            HoistedEpistasisBuildOptions {
                max_active_cols: 48,
                top_k: 16,
                precomputed_3d: Some(&p3d),
                potts_policy: PottsSolvePolicy::GenerativePlmDca,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
        .expect("eager plmdca build");

    assert!(
        clade_eager.neff >= 64.0,
        "fixture must exceed Neff>=64 threshold, got {}",
        clade_eager.neff
    );
    assert_eq!(clade_skip.neff, clade_eager.neff);
    assert_eq!(clade_mfdca.neff, clade_eager.neff);
    assert!(tbl_skip.potts_model().is_none());
    assert_eq!(tbl_mfdca.potts_regime(), PottsSolverRegime::DualWoodbury);
    assert_eq!(
        tbl_eager.potts_regime(),
        PottsSolverRegime::AsymmetricPlmDca
    );
    assert_eq!(tbl_eager.gating_mode, EpistasisGatingMode::Contact3dGated);
    assert!(
        !tbl_mfdca.epistasis_report.top_couplings.is_empty(),
        "ContactMfDcaOnly must still surface direct contacts for unanchored include_epistasis"
    );

    // Lossless lazy upgrade from both Skip and ContactMfDcaOnly must match eager plmDCA bit-for-bit,
    // including 3D distance annotations and gating mode!
    assert!(svc.upgrade_hoisted_table_to_plmdca_with_3d(&mut tbl_skip, 16, Some(&p3d)));
    assert!(svc.upgrade_hoisted_table_to_plmdca_with_3d(&mut tbl_mfdca, 16, Some(&p3d)));
    assert_eq!(tbl_skip.potts_regime(), PottsSolverRegime::AsymmetricPlmDca);
    assert_eq!(
        tbl_mfdca.potts_regime(),
        PottsSolverRegime::AsymmetricPlmDca
    );
    assert_eq!(tbl_skip.gating_mode, tbl_eager.gating_mode);
    assert_eq!(tbl_mfdca.gating_mode, tbl_eager.gating_mode);
    assert_eq!(tbl_skip.potts_model(), tbl_eager.potts_model());
    assert_eq!(tbl_mfdca.potts_model(), tbl_eager.potts_model());
    assert_eq!(
        tbl_skip.epistasis_report.top_couplings,
        tbl_eager.epistasis_report.top_couplings
    );
    assert_eq!(
        tbl_mfdca.epistasis_report.top_couplings,
        tbl_eager.epistasis_report.top_couplings
    );
    assert!(
        tbl_skip
            .epistasis_report
            .top_couplings
            .iter()
            .any(|c| c.distance_angstroms.is_some()),
        "lazy upgrade with 3D must preserve distance_angstroms"
    );
}

#[test]
fn test_lazy_plmdca_shallow_upgrade_abstains_without_dropping_3d_gating() {
    let dir = tempfile::tempdir().expect("tempdir");
    let centroid = make_diverse_seq(96, 0x1010_2020);
    let centroid_res = parse_res(&centroid);
    let sto = build_deep_plmdca_stockholm("SHALLOW_DOM", "PF99002", &centroid, &[15, 30], 8);
    let p3d = build_precomputed_p3d("SHALLOW_DOM_CENTROID", &centroid_res);
    let svc = build_service(dir.path(), &sto, Vec::new(), None);
    let cid_shallow = ClusterId::new(0).expect("cid 0");
    let (_clade_sh, mut tbl_shallow) = svc
        .build_hoisted_epistasis_table_with_options(
            cid_shallow,
            HoistedEpistasisBuildOptions {
                max_active_cols: 48,
                top_k: 16,
                precomputed_3d: Some(&p3d),
                potts_policy: PottsSolvePolicy::Skip,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
        .expect("shallow build");
    assert_eq!(tbl_shallow.gating_mode, EpistasisGatingMode::Contact3dGated);
    assert!(!tbl_shallow.try_upgrade_potts_from_bitmasks_for_lazy_plmdca(16));
    assert_eq!(tbl_shallow.gating_mode, EpistasisGatingMode::Contact3dGated);
}

#[test]
fn test_lazy_plmdca_audit_triggers_and_multidomain_domain2_knockout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut dom1_bytes = make_diverse_seq(90, 0x2222_3333).into_bytes();
    let mut dom2_bytes = make_diverse_seq(90, 0x4444_5555).into_bytes();
    dom1_bytes[40] = b'W';
    dom2_bytes[40] = b'W';
    let dom1 = std::str::from_utf8(&dom1_bytes).expect("utf8").to_owned();
    let dom2 = std::str::from_utf8(&dom2_bytes).expect("utf8").to_owned();
    let mut sto = build_deep_plmdca_stockholm("DOM_ONE", "PF99101", &dom1, &[20, 40, 60], 110);
    sto.push_str(&build_deep_plmdca_stockholm(
        "DOM_TWO",
        "PF99102",
        &dom2,
        &[20, 40, 60],
        110,
    ));
    let p3d_d1 = build_synthetic_p3d_chain("DOM_ONE_CENTROID", &parse_res(&dom1));
    let svc = build_service(dir.path(), &sto, vec![p3d_d1], None);

    // 1. Unanchored WT default audit, unanchored include_epistasis, --cluster-id, batch, DMS, rescue
    let fasta_wt = format!(">WT_DOM1\n{dom1}\n");
    let rep_def = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_wt))
        .expect("default audit");
    assert_eq!(rep_def.chains.len(), 1);
    assert!(rep_def.chains[0].epistasis.is_none());

    let mut q_epi = ConstructAuditQuery::new(&fasta_wt);
    q_epi.include_epistasis = true;
    let rep_epi = svc.audit_construct(&q_epi).expect("epistasis audit");
    assert!(
        rep_epi.chains[0].epistasis.is_some(),
        "include_epistasis=true must still populate epistasis report"
    );

    let mut q_cid = ConstructAuditQuery::new(&fasta_wt);
    q_cid.cluster_selector = Some(pvault_query::reader::ClusterSelector::ByFamily("PF99101"));
    let rep_cid = svc.audit_construct(&q_cid).expect("cluster_selector audit");
    assert!(rep_cid.chains[0].construct_fitness.is_some());

    let mut dom1_var = dom1.as_bytes().to_vec();
    dom1_var[40] = b'D';
    let var_str = std::str::from_utf8(&dom1_var).expect("utf8").to_owned();
    let batch = vec![dom1.clone(), var_str.clone()];
    let mut q_batch = ConstructAuditQuery::new(&fasta_wt);
    q_batch.batch_construct_seqs = Some(&batch);
    let rep_batch = svc.audit_construct(&q_batch).expect("batch audit");
    assert_eq!(
        rep_batch.batch_leaderboard.as_ref().map(Vec::len),
        Some(2),
        "batch_construct_seqs must still score full leaderboard"
    );

    let mut q_dms = ConstructAuditQuery::new(&fasta_wt);
    q_dms.dms_span = ConstructSpan1::from_raw_1based(35, 45);
    let rep_dms = svc.audit_construct(&q_dms).expect("dms audit");
    assert!(rep_dms.dms_window.is_some());

    let mut q_rescue = ConstructAuditQuery::new(&fasta_wt);
    q_rescue.include_rescue = true;
    let rep_rescue = svc.audit_construct(&q_rescue).expect("rescue audit");
    assert_eq!(rep_rescue.chains.len(), 1);

    // 2. Single-chain Condition (d): unanchored active-site knockout on conserved col 40
    let fasta_ko = format!(">KO_DOM1\n{var_str}\n");
    let rep_ko = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_ko))
        .expect("single knockout");
    let fit_ko = rep_ko.chains[0]
        .construct_fitness
        .as_ref()
        .expect("Condition (d) knockout must score fitness");
    assert_eq!(fit_ko.mutated_positions, 1);
    assert_eq!(
        fit_ko.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );

    // 3. Multi-domain Condition (d): WT Domain 1 + linker + Domain 2 with conserved col 40 knockout
    let mut dom2_ko = dom2.as_bytes().to_vec();
    dom2_ko[40] = b'D';
    let linker = "GGGGSGGGGSGGGGS";
    let chimera = format!(
        ">CHIMERA_D2_KO\n{dom1}{linker}{}\n",
        std::str::from_utf8(&dom2_ko).expect("utf8")
    );
    let rep_multi = svc
        .audit_construct(&ConstructAuditQuery::new(&chimera))
        .expect("multidomain knockout");
    let fit_multi = rep_multi.chains[0]
        .construct_fitness
        .as_ref()
        .expect("multi-domain Condition (d) Domain-2 knockout must score fitness");
    assert!(
        fit_multi.mutated_positions >= 1,
        "multi-domain knockout must capture Domain-2 mutation"
    );
    assert_eq!(
        fit_multi.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );
    assert!(
        rep_multi.has_code(AuditDiagnosticCode::EvolutionaryFitnessDestabilizing),
        "multi-domain Domain-2 knockout must emit EVOLUTIONARY_FITNESS_DESTABILIZING"
    );
}

fn build_kinase_m1_fixture(
    dir: &Path,
) -> (
    String,
    Vec<Residue>,
    VaultService<LocalMmapStorage>,
    Arc<MpnnModelSet>,
) {
    let mut parent_bytes = make_diverse_seq(180, 0x7777_1111).into_bytes();
    parent_bytes[0] = b'A';
    parent_bytes[10] = b'D';
    parent_bytes[50] = b'E';
    let parent_str = std::str::from_utf8(&parent_bytes).expect("utf8").to_owned();
    let parent_res = parse_res(&parent_str);
    let sto = build_deep_plmdca_stockholm("KINASE_FL", "PF99201", &parent_str, &[50, 71, 96], 80);
    let p3d_chain = build_synthetic_p3d_chain("KINASE_FL_CENTROID", &parent_res);
    let mpnn = write_tiny_mpnn_model(dir);
    let svc = build_service(dir, &sto, vec![p3d_chain], Some(Arc::clone(&mpnn)));
    (parent_str, parent_res, svc, mpnn)
}

#[test]
fn test_synthetic_m1_subcloned_wt_and_mpnn_3d_only_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (parent_str, parent_res, svc, mpnn) = build_kinase_m1_fixture(dir.path());
    let subcloned_wt = format!("M{}", &parent_str[51..]);
    let subcloned_wt_res = parse_res(&subcloned_wt);
    let fasta_sub_wt = format!(">SUBCLONED_WT\n{subcloned_wt}\n");

    let mut q_wt = ConstructAuditQuery::new(&fasta_sub_wt);
    q_wt.parent = Some(parent_str.as_str());
    let rep_wt = svc.audit_construct(&q_wt).expect("subcloned WT audit");
    let fit_wt = rep_wt.chains[0]
        .construct_fitness
        .as_ref()
        .expect("explicit parent fitness");
    assert_eq!(fit_wt.mutated_positions, 0);
    assert!(fit_wt.delta_e_total.abs() < 1e-5);
    assert_eq!(
        fit_wt.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(fit_wt.unscored_out_of_domain_positions.is_empty());
    assert!(rep_wt.chains[0].violations.is_empty());

    let mut q_wt_mpnn = ConstructAuditQuery::new(&fasta_sub_wt);
    q_wt_mpnn.parent = Some(parent_str.as_str());
    q_wt_mpnn.include_epistasis = true;
    let rep_wt_mpnn = svc
        .audit_construct(&q_wt_mpnn)
        .expect("subcloned WT MsaPlusMpnn3d");
    let fit_wt_mpnn = rep_wt_mpnn.chains[0]
        .construct_fitness
        .as_ref()
        .expect("MsaPlusMpnn3d fitness");
    assert_eq!(fit_wt_mpnn.mutated_positions, 0);
    assert!(fit_wt_mpnn.delta_e_total.abs() < 1e-5);
    assert_eq!(
        fit_wt_mpnn.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );

    let p3d_pre = build_precomputed_p3d("KINASE_FL_3D", &parent_res);
    let resolved_parent = ResolvedParentChain {
        label: "KINASE_FL".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "KINASE_FL".to_owned(),
        },
        residues: parent_res,
    };
    let mut mpnn_cache = ChainMpnnCache::default();
    let mpnn_only = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &subcloned_wt_res,
            mature_start_offset0: 0,
            p3d: &p3d_pre,
            mpnn_models: &mpnn,
            explicit_parent: Some(&resolved_parent),
            explicit_cluster_selector: false,
        },
        &mut mpnn_cache,
    )
    .expect("Mpnn3dOnly outcome");
    let FitnessEvalOutcome::Scored {
        summary: mpnn_fit, ..
    } = mpnn_only
    else {
        panic!("expected Scored Mpnn3dOnly outcome, got {mpnn_only:?}");
    };
    assert_eq!(mpnn_fit.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    assert_eq!(mpnn_fit.mutated_positions, 0);
    assert!(mpnn_fit.delta_e_total.abs() < 1e-5);
    assert_eq!(
        mpnn_fit.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(mpnn_fit.unscored_out_of_domain_positions.is_empty());
}

#[test]
fn test_synthetic_m1_subcloned_double_mutant_and_shallow_truncation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (parent_str, _parent_res, svc, _mpnn) = build_kinase_m1_fixture(dir.path());
    let mut sub_mut_bytes = format!("M{}", &parent_str[51..]).into_bytes();
    sub_mut_bytes[21] = if sub_mut_bytes[21] == b'P' {
        b'W'
    } else {
        b'P'
    };
    sub_mut_bytes[46] = if sub_mut_bytes[46] == b'P' {
        b'W'
    } else {
        b'P'
    };
    let fasta_sub_mut = format!(
        ">SUBCLONED_2MUT\n{}\n",
        std::str::from_utf8(&sub_mut_bytes).expect("utf8")
    );
    let mut q_mut = ConstructAuditQuery::new(&fasta_sub_mut);
    q_mut.parent = Some(parent_str.as_str());
    let rep_mut = svc.audit_construct(&q_mut).expect("subcloned 2-mut audit");
    let fit_mut = rep_mut.chains[0]
        .construct_fitness
        .as_ref()
        .unwrap_or_else(|| {
            panic!(
                "expected 2-mut fitness; issues={:?}, checks={:?}",
                rep_mut.issues, rep_mut.checks
            )
        });
    assert_eq!(
        fit_mut.mutated_positions, 2,
        "subcloned domain with 2 real mutations must report exact 2 mutations (never 3 with E51M)"
    );
    assert!(
        !rep_mut.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based.is_some_and(|p| p.get() == 1)),
        "position 1 (synthetic Met1) must never emit a conserved-column violation"
    );

    let shallow_sub = format!("M{}", &parent_str[11..]);
    let fasta_shallow = format!(">SHALLOW_SUB\n{shallow_sub}\n");
    let mut q_shallow = ConstructAuditQuery::new(&fasta_shallow);
    q_shallow.parent = Some(parent_str.as_str());
    let rep_shallow = svc
        .audit_construct(&q_shallow)
        .expect("shallow subcloned audit");
    let fit_shallow = rep_shallow.chains[0]
        .construct_fitness
        .as_ref()
        .expect("shallow fitness");
    assert_eq!(fit_shallow.mutated_positions, 0);
    assert!(
        rep_shallow.chains[0].violations.is_empty(),
        "shallow ref_pos0=10 subcloned M+domain must emit 0 false N-terminal Deleted violations, got {:?}",
        rep_shallow.chains[0].violations
    );
}

#[test]
fn test_synthetic_m1_negative_controls_anchor_precedence_and_multidomain_clade() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut full_bytes = make_diverse_seq(170, 0x8888_2222).into_bytes();
    full_bytes[0] = b'A';
    full_bytes[50] = b'E';
    let full_str = std::str::from_utf8(&full_bytes).expect("utf8").to_owned();
    let full_res = parse_res(&full_str);

    // Direct helper positive controls: Case B (BLOSUM62(M,E) < 0, EGFR E711M) AND Case A (BLOSUM62(M,L) > 0, p53 L93M)
    let sub_wt_res = parse_res(&format!("M{}", &full_str[51..]));
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_wt_res, &full_res, true),
        InitiatorMet1Exemption::ExemptLeadingMet1
    );
    let mut full_l50_bytes = full_bytes.clone();
    full_l50_bytes[50] = b'L';
    let full_l50_res = parse_res(std::str::from_utf8(&full_l50_bytes).expect("utf8"));
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_wt_res, &full_l50_res, true),
        InitiatorMet1Exemption::ExemptLeadingMet1
    );
    // Negative control A: cleaved / tagged (`starts_at_expressed_pos0 == false`) -> NEVER exempt!
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_wt_res, &full_res, false),
        InitiatorMet1Exemption::None
    );
    // Negative control B: full-length N-terminus (`ref_pos0 == 0`) -> NEVER exempt!
    let mut fl_m1 = full_bytes.clone();
    fl_m1[0] = b'M';
    let fl_m1_res = parse_res(std::str::from_utf8(&fl_m1).expect("utf8"));
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&fl_m1_res, &full_res, true),
        InitiatorMet1Exemption::None
    );
    // Negative control C: non-Met leading residue `"A" + parent[51..]` -> NEVER exempt!
    let sub_a_res = parse_res(&format!("A{}", &full_str[51..]));
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_a_res, &full_res, true),
        InitiatorMet1Exemption::None
    );
    // Negative control D: N-terminal mismatch cluster (`"M"` + 5 mismatches + domain) -> NEVER exempt!
    let mut noisy = format!("M{}", &full_str[51..]).into_bytes();
    for slot in noisy.iter_mut().take(6).skip(1) {
        *slot = if *slot == b'P' { b'W' } else { b'P' };
    }
    let noisy_res = parse_res(std::str::from_utf8(&noisy).expect("utf8"));
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&noisy_res, &full_res, true),
        InitiatorMet1Exemption::None
    );

    // Audit-level anchor-precedence test:
    // Cluster centroid is full-length (`full_str`, so query aligns at internal col 50),
    // while explicit `--parent` is ALREADY subcloned (`"E" + full_str[51..]`, so query M1 aligns at
    // explicit-parent `ref_pos0 == 0`!). Strict anchor precedence MUST NOT exempt M1!
    let dom2 = make_diverse_seq(90, 0x9999_3333);
    let mut sto = build_deep_plmdca_stockholm("ANC_PREC", "PF99301", &full_str, &[50], 80);
    sto.push_str(&build_deep_plmdca_stockholm(
        "DOM_TWO",
        "PF99302",
        &dom2,
        &[25],
        80,
    ));
    let svc = build_service(dir.path(), &sto, Vec::new(), None);
    let subcloned_parent = format!("E{}", &full_str[51..]);
    let fasta_sub = format!(">SUB_VS_SUBPARENT\nM{}\n", &full_str[51..]);
    let mut q_prec = ConstructAuditQuery::new(&fasta_sub);
    q_prec.parent = Some(subcloned_parent.as_str());
    let rep_prec = svc
        .audit_construct(&q_prec)
        .expect("anchor precedence audit");
    let fit_prec = rep_prec.chains[0]
        .construct_fitness
        .as_ref()
        .expect("explicit subcloned parent fitness");
    assert_eq!(
        fit_prec.mutated_positions, 1,
        "explicit subcloned parent starts at ref_pos0 == 0, so E1M MUST be scored (no centroid leakage!)"
    );

    // Unanchored clade-only `"M" + domain` against full-length centroid -> 0 violations at pos 1!
    let rep_clade = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_sub))
        .expect("unanchored clade M+domain");
    assert!(
        !rep_clade.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based.is_some_and(|p| p.get() == 1)),
        "unanchored clade M+domain must exempt synthetic M1 at position 1; violations={:?}, issues={:?}",
        rep_clade.chains[0].violations,
        rep_clade.issues
    );

    // Multi-domain clade-anchored `"M" + domain1 + linker + domain2`: position 1 must not violate!
    let chimera_m1 = format!(">CHIMERA_M1\nM{}GGGGSGGGGSGGGGS{dom2}\n", &full_str[51..]);
    let rep_chim = svc
        .audit_construct(&ConstructAuditQuery::new(&chimera_m1))
        .expect("multidomain clade M1");
    assert!(
        !rep_chim.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based.is_some_and(|p| p.get() == 1)),
        "multi-domain clade M+domain1 must exempt synthetic M1 at position 1"
    );
}

#[test]
fn test_pool_pass2_policy_matrix_and_lazy_topo() {
    let seq = make_diverse_seq(180, 0x7777_8888);
    let residues = parse_res(&seq);
    let fasta = format!(">POLY\n{seq}\n");
    let parent = ResolvedParentChain {
        label: "PARENT".to_owned(),
        residues: residues.clone(),
        source: ResolvedParentSource::P3dTemplate {
            chain_id: P3dChainId::new(0).expect("p3d cid"),
            accession: "PARENT".to_owned(),
        },
    };
    let map_long = DomainResidueMap::contiguous(60, 140);
    let map_short = DomainResidueMap::contiguous(0, 35);
    let map_tag_only = DomainResidueMap::contiguous(0, 50);

    // 1. Default pre-flight audit -> Pass1Only for primary & secondary; lazy topo never computed.
    let q_def = ConstructAuditQuery::new(&fasta);
    let ctx_def = SegmentPass2PolicyCtx {
        chain_residues: &residues,
        query: &q_def,
        explicit_parent: None,
        mature_bounds: Some((0, 180)),
    };
    let mut lazy_topo = None;
    assert_eq!(
        initial_primary_pool_pass2_policy(&q_def, None),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_def, &map_long, true, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_def, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(
        lazy_topo.is_none(),
        "default pre-flight audit must never compute topology spans"
    );

    // 2. Batch/DMS-only -> FullAdaptive on primary, Pass1Only on secondary; lazy topo never computed.
    let mut q_dms = ConstructAuditQuery::new(&fasta);
    q_dms.dms_span = ConstructSpan1::from_raw_1based(1, 10);
    let ctx_dms = SegmentPass2PolicyCtx {
        chain_residues: &residues,
        query: &q_dms,
        explicit_parent: None,
        mature_bounds: Some((0, 180)),
    };
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_dms, &map_long, true, &mut lazy_topo),
        EpistasisPoolPass2Policy::FullAdaptive
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_dms, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(lazy_topo.is_none());

    // 3. Deep audit (include_epistasis / explicit_parent): short & non-mature skip Pass-2 without
    //    computing topo; >= 45 aa mature globular secondary computes lazy topo once -> FullAdaptive.
    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let ctx_epi = SegmentPass2PolicyCtx {
        chain_residues: &residues,
        query: &q_epi,
        explicit_parent: Some(&parent),
        mature_bounds: Some((45, 180)),
    };
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_short, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_tag_only, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(lazy_topo.is_none());
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::FullAdaptive
    );
    assert!(lazy_topo.is_some());
}

#[test]
fn test_pool_pass2_idr_sp_interval_union_and_tm_preservation() {
    let residues = parse_res(&make_diverse_seq(120, 0x7777_8888));
    let map_55 = DomainResidueMap::contiguous(0, 55);
    let make_topo = |kind, s1, e1, peak_score| pvault_core::biophysics::TopologySpanDto {
        kind,
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        peak_score,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    };
    let sp_span = make_topo(
        pvault_core::biophysics::TopologySpanKind::SignalPeptide,
        1,
        22,
        0.9,
    );
    let idr_overlap = make_topo(
        pvault_core::biophysics::TopologySpanKind::LowComplexityIdr,
        1,
        22,
        0.9,
    );
    let tm_full = make_topo(
        pvault_core::biophysics::TopologySpanKind::TransmembraneHelix,
        1,
        55,
        0.95,
    );
    // Raw sum = 22 + 22 = 44/55 = 80% >= 70%, but true set-union = 22/55 = 40% < 70%.
    assert!(
        !is_segment_non_globular_idr_or_sp_overhang(&residues, &map_55, &[sp_span, idr_overlap]),
        "overlapping SP+IDR spans must use exact interval union (40% < 70%), not raw sum (80%)"
    );
    assert!(
        !is_segment_non_globular_idr_or_sp_overhang(&residues, &map_55, &[idr_overlap, sp_span]),
        "interval-union coverage must be invariant to topology_spans order"
    );
    assert!(
        !is_segment_non_globular_idr_or_sp_overhang(&residues, &map_55, &[tm_full]),
        "TransmembraneHelix must NOT be downgraded to Pass1Only (preserves CFTR/ABCA4/EGFR/ADRB2)"
    );
    let idr_dominant = make_topo(
        pvault_core::biophysics::TopologySpanKind::LowComplexityIdr,
        1,
        45,
        0.95,
    );
    assert!(is_segment_non_globular_idr_or_sp_overhang(
        &residues,
        &map_55,
        &[idr_dominant]
    ));
}

#[test]
fn test_pool_pass2_pre_reduction_permutation_invariance() {
    fn mk_seg<'a>(
        hit: &'a pvault_query::reader::TransitiveClusterHit,
        s0: usize,
        e0: usize,
        lbl: &str,
    ) -> DomainCoverSegment<'a> {
        DomainCoverSegment {
            hit,
            topology: DomainTopologySpan::Contiguous(hit.query_span),
            residue_map: DomainResidueMap::contiguous(s0, e0),
            is_primary: false,
            label: lbl.to_owned(),
        }
    }

    let seq = make_diverse_seq(200, 0x5555_6666);
    let residues = parse_res(&seq);
    let fasta = format!(">REPEAT\n{seq}\n");
    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let ctx = SegmentPass2PolicyCtx {
        chain_residues: &residues,
        query: &q_epi,
        explicit_parent: None,
        mature_bounds: Some((0, 200)),
    };
    let cid_shared = ClusterId::new(7).expect("cid 7");
    let make_hit = |cid: ClusterId, s1: u16, e1: u16| {
        let span_len = e1 - s1 + 1;
        pvault_query::reader::TransitiveClusterHit {
            cluster_id: cid,
            centroid_seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            alignment_score: 100,
            bit_score: 60.0,
            e_value: 1e-12,
            pct_id_to_query: 80,
            pct_id_aligned: 80,
            core_pct_id: 80,
            cov_query: 40,
            cov_target: 90,
            query_span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, span_len)
                .expect("cspan"),
            centroid_len: span_len,
            member_count: 10,
            aln_len: u32::from(span_len),
            matches_1d: span_len,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: format!("{span_len}="),
            query_to_centroid: pvault_core::types::SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        }
    };
    let hit_short = make_hit(cid_shared, 1, 30);
    let hit_long = make_hit(cid_shared, 61, 140);
    let plans_short_first = pre_reduce_multidomain_cluster_plans(
        &ctx,
        true,
        &[
            mk_seg(&hit_short, 0, 30, "SHORT"),
            mk_seg(&hit_long, 60, 140, "LONG"),
        ],
    );
    let plans_long_first = pre_reduce_multidomain_cluster_plans(
        &ctx,
        true,
        &[
            mk_seg(&hit_long, 60, 140, "LONG"),
            mk_seg(&hit_short, 0, 30, "SHORT"),
        ],
    );
    assert_eq!(plans_short_first.len(), 1);
    assert_eq!(plans_short_first, plans_long_first);
    assert_eq!(
        plans_short_first[0].pass2_policy,
        EpistasisPoolPass2Policy::FullAdaptive
    );
}

#[test]
fn test_ensure_domain_table_cached_defensive_three_field_lattice_join() {
    let dir = tempfile::tempdir().expect("tempdir");
    let centroid = make_diverse_seq(96, 0x1010_2020);
    let centroid_res = parse_res(&centroid);
    let fasta = format!(">CACHE\n{centroid}\n");
    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let sto = build_deep_plmdca_stockholm("CACHE_DOM", "PF99009", &centroid, &[15, 30, 45], 110);
    let p3d = build_precomputed_p3d("CACHE_DOM_CENTROID", &centroid_res);
    let svc = build_service(dir.path(), &sto, Vec::new(), None);
    let cid = ClusterId::new(0).expect("cid 0");
    let audit_svc = crate::AuditSvc(&svc);
    let mut cache: Vec<CachedDomainTableEntry> = Vec::new();

    let idx0 = audit_svc
        .ensure_domain_table_cached(
            &mut cache,
            &DomainTableCacheRequest {
                cluster_id: cid,
                query: &q_epi,
                pre_resolved_3d: Some(&p3d),
                use_primary_3d: false,
                potts_policy: PottsSolvePolicy::Skip,
                pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
            },
        )
        .expect("initial cache entry");
    assert_eq!(idx0, 0);
    assert!(!cache[0].use_primary_3d);
    assert_eq!(cache[0].potts_policy, PottsSolvePolicy::Skip);
    assert_eq!(cache[0].pass2_policy, EpistasisPoolPass2Policy::Pass1Only);

    let idx1 = audit_svc
        .ensure_domain_table_cached(
            &mut cache,
            &DomainTableCacheRequest {
                cluster_id: cid,
                query: &q_epi,
                pre_resolved_3d: Some(&p3d),
                use_primary_3d: true,
                potts_policy: PottsSolvePolicy::ContactMfDcaOnly,
                pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
            },
        )
        .expect("upgraded cache entry");
    assert_eq!(idx1, 0);
    assert_eq!(cache.len(), 1);
    assert!(cache[0].use_primary_3d);
    assert_eq!(cache[0].potts_policy, PottsSolvePolicy::ContactMfDcaOnly);
    assert_eq!(
        cache[0].pass2_policy,
        EpistasisPoolPass2Policy::FullAdaptive
    );
    assert_eq!(
        cache[0].hoisted.potts_regime(),
        PottsSolverRegime::DualWoodbury
    );

    let idx2 = audit_svc
        .ensure_domain_table_cached(
            &mut cache,
            &DomainTableCacheRequest {
                cluster_id: cid,
                query: &q_epi,
                pre_resolved_3d: Some(&p3d),
                use_primary_3d: false,
                potts_policy: PottsSolvePolicy::Skip,
                pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
            },
        )
        .expect("weaker request served from upgraded cache");
    assert_eq!(idx2, 0);
    assert_eq!(cache.len(), 1);
    assert!(cache[0].use_primary_3d);
    assert_eq!(cache[0].potts_policy, PottsSolvePolicy::ContactMfDcaOnly);
    assert_eq!(
        cache[0].pass2_policy,
        EpistasisPoolPass2Policy::FullAdaptive
    );
}
