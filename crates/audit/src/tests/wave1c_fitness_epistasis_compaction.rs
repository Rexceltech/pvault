//! Wave 1 Lane C Regression Tests (`INV-W1C-1` .. `INV-W1C-8`):
//! 1. Mature-cargo (`MatureCargoView`) & `>= 75.0%` coverage gating for `construct_fitness`
//!    (including `His6-TEV-SYUA`, `GFP-(GGGGS)3-CAH2` 1-domain match, mixed deep+shallow
//!    2-domain chimera, isolated domain vs. full-length centroid, and `mature_len == 0`).
//! 2. 15-aa high-identity (`>= 80%` id, `>= 90%` cov) experimental PDB 3D surface floor
//!    (mature 21-aa Insulin A-chain with disulfides vs. AFDB / low-ID / low-cov / 14-aa controls).
//! 3. Explicit DMS abstention notes (`DMS_WINDOW_UNALIGNED` and `DMS_EPISTASIS_NO_ACTIVE_PAIRS`).
//! 4. Cross-chain uniform opt-out `Skipped` collapsing with exact `skipped_count` parity.

use super::super::diagnostics::collapse_uniform_opt_out_skipped_diagnostics;
use super::super::*;
use super::fixtures::*;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, ExperimentalResolution, Residue, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn build_deep_family_sto(
    id: &str,
    ac: &str,
    centroid_acc: &str,
    centroid: &str,
    member_count: usize,
) -> String {
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID {id}\n#=GF AC {ac}\n{centroid_acc} {centroid}\n");
    let base = centroid.as_bytes();
    let alts = *b"AVLISTNQ";
    let mut_count = (base.len() / 6).max(6);
    for m in 1..member_count {
        let mut s = base.to_vec();
        // Introduce ~16% phylogenetic divergence in staggered positions so Neff >> 1.5.
        for k in 0..mut_count {
            let idx = (m * 7 + k * 5) % s.len();
            let cand = alts[(m + k) % alts.len()];
            s[idx] = if cand == s[idx] { b'G' } else { cand };
        }
        let seq_str = std::str::from_utf8(&s).expect("ascii");
        let _ = writeln!(sto, "{centroid_acc}_M{m:02} {seq_str}");
    }
    sto.push_str("//\n");
    sto
}

fn open_sto_service(
    tmp: &tempfile::TempDir,
    name: &str,
    sto: &str,
) -> VaultService<LocalMmapStorage> {
    let pv_path = tmp.path().join(name);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    writer.finish(&pv_path).expect("finish pvault");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    VaultService::new(reader)
}

#[test]
fn wave1c_mature_cargo_fitness_strips_his6_tev_tag_and_abstains_on_partial_chimera() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 60-aa synthetic alpha-synuclein-like cargo core
    let syua_core = "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK";
    // 60-aa synthetic unrelated GFP-like partner domain
    let gfp_core = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL";
    let sto = build_deep_family_sto("SYUA_FAM", "PF01387.1", "SYUA_HUMAN", syua_core, 24);
    let svc = open_sto_service(&tmp, "syua.pvault", &sto);

    // 1. His6-TEV-SYUA: cleavable N-tag (`MGSSHHHHHHSSGENLYFQG` = 20 aa) must be stripped via
    //    `MatureCargoView` BEFORE scoring `construct_fitness` -> 0 mutated positions, ΔE ~ 0.0!
    let tagged_syua = format!(">His6_TEV_SYUA\nMGSSHHHHHHSSGENLYFQG{syua_core}");
    let mut q_tagged = ConstructAuditQuery::new(&tagged_syua);
    q_tagged.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_tagged = svc.audit_construct(&q_tagged).expect("tagged audit");
    let fit_tagged = rep_tagged.chains[0]
        .construct_fitness
        .as_ref()
        .expect("His6-TEV-SYUA mature cargo (100% cov, 100% id) must score construct_fitness");
    assert_eq!(
        fit_tagged.mutated_positions, 0,
        "Cleavable His6-TEV tag must not count as mutated_positions: {fit_tagged:?}"
    );
    assert!(
        fit_tagged.delta_e_total.abs() < 1e-3,
        "WT mature cargo after His6-TEV cleavage must have ΔE ~ 0.0: {fit_tagged:?}"
    );

    // 2. 2-domain chimera (`GFP-(GGGGS)3-SYUA`, 135 aa) matching ONLY SYUA (60/135 = 44.4% < 75%):
    //    MUST abstain via `FitnessEvalOutcome::AbstainedLowCoverage` + `EPISTASIS_FITNESS_SKIPPED`!
    let chimera = format!(">GFP_GGGGS3_SYUA\n{gfp_core}GGGGSGGGGSGGGGS{syua_core}");
    let mut q_chim = ConstructAuditQuery::new(&chimera);
    q_chim.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_chim = svc.audit_construct(&q_chim).expect("chimera audit");
    assert!(
        rep_chim.chains[0].construct_fitness.is_none(),
        "Partial-coverage 2-domain chimera (< 75% mature cov) must abstain from construct_fitness: {:?}",
        rep_chim.chains[0].construct_fitness
    );
    let skip_diag = rep_chim
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
        .expect("Partial-coverage chimera must emit EPISTASIS_FITNESS_SKIPPED");
    assert!(
        skip_diag.message.contains("75.0%") && skip_diag.message.contains("SYUA_HUMAN"),
        "EPISTASIS_FITNESS_SKIPPED must cite 75.0% coverage threshold and centroid: {}",
        skip_diag.message
    );
}

#[test]
fn wave1c_multidomain_fitness_mixed_deep_plus_singleton_abstains_low_cov_and_isolated_domain_scores()
 {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom_b = "PGLVAPSQSLSITCTVSGFSLTDYGVHWVRQPPGKGLEWLGVIWAGGSTNYNSALMSRLS";
    // Vault with Cluster 0 = deep DomA (24 seqs, Neff > 10), Cluster 1 = singleton DomB (1 seq, Neff = 1.0),
    // and Cluster 2 = deep full-length 120-aa DomA+DomB centroid (24 seqs).
    let mut sto = build_deep_family_sto("DOM_A", "PF90001.1", "DOMA_REF", dom_a, 24);
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID DOM_B_SINGLE\n#=GF AC PF90002.1\nDOMB_SINGLE {dom_b}\n//"
    );
    let full_ab = format!("{dom_a}{dom_b}");
    let svc_mixed = open_sto_service(&tmp, "mixed.pvault", &sto);

    // 1. Mixed deep (50% of mature len, Neff > 1.5) + singleton (50%, Neff = 1.0) chimera:
    //    Only 50% of mature cargo entered acc_fitness -> MUST abstain via AbstainedLowCoverage!
    let chim_fasta = format!(">MIXED_CHIMERA\n{dom_a}GGGGSGGGGS{dom_b}");
    let rep_mixed = svc_mixed
        .audit_construct(&ConstructAuditQuery::new(&chim_fasta))
        .expect("mixed audit");
    assert!(
        rep_mixed.chains[0].construct_fitness.is_none(),
        "Mixed 50%-deep + 50%-singleton chimera must abstain via AbstainedLowCoverage: {:?}",
        rep_mixed.chains[0].construct_fitness
    );
    let mixed_skip = rep_mixed
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
        .expect("Mixed deep+singleton chimera must emit EPISTASIS_FITNESS_SKIPPED");
    assert!(
        mixed_skip.message.contains("75.0%"),
        "Mixed deep+singleton chimera must report low mature coverage (< 75.0%): {}",
        mixed_skip.message
    );

    // 2. All-shallow 2-domain chimera (both clusters singleton, Neff = 1.0):
    //    MUST report AbstainedShallowClade (Neff <= 1.5), NEVER misreported as 0.0% coverage!
    let sto_all_shallow = format!(
        "# STOCKHOLM 1.0\n#=GF ID S_A\n#=GF AC PF90011.1\nSA_ONE {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID S_B\n#=GF AC PF90012.1\nSB_ONE {dom_b}\n//\n"
    );
    let svc_shallow = open_sto_service(&tmp, "shallow.pvault", &sto_all_shallow);
    let rep_shallow = svc_shallow
        .audit_construct(&ConstructAuditQuery::new(&chim_fasta))
        .expect("all-shallow audit");
    let shallow_skip = rep_shallow
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
        .expect("All-shallow chimera must emit EPISTASIS_FITNESS_SKIPPED");
    assert!(
        shallow_skip.message.contains("Neff =") && !shallow_skip.message.contains("75.0%"),
        "All-shallow chimera must abstain via ShallowClade (not 0.0% coverage): {}",
        shallow_skip.message
    );

    // 3. Isolated single-domain construct (60 aa DomA) vs full-length 120-aa centroid (DomA+DomB):
    //    Query-normalized mature coverage is 60/60 = 100% >= 75% -> STILL scores cleanly!
    let sto_full = build_deep_family_sto("FULL_AB", "PF90003.1", "FULL_AB_REF", &full_ab, 24);
    let svc_full = open_sto_service(&tmp, "full_ab.pvault", &sto_full);
    let iso_fasta = format!(">ISOLATED_DOMA\n{dom_a}");
    let mut q_iso = ConstructAuditQuery::new(&iso_fasta);
    q_iso.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_iso = svc_full.audit_construct(&q_iso).expect("isolated domain");
    let iso_fit = rep_iso.chains[0].construct_fitness.as_ref().expect(
        "Isolated 60-aa domain against 120-aa centroid has 100% query coverage and must score",
    );
    assert_eq!(iso_fit.mutated_positions, 0);
}

fn build_short_p3d_with_disulfide(
    p3d_path: &std::path::Path,
    acc: &str,
    secondary_acc: &str,
    seq: &[Residue],
    source: StructureSource,
) -> Arc<StructureVaultReader<LocalP3dMmapStorage>> {
    let deg = PI / 180.0;
    // Antiparallel beta-hairpin with a tight turn across residues 7..=9 so Cys6 (idx 5) and
    // Cys11 (idx 10) oppose each other across the hairpin within disulfide Cb-Cb geometry (<= 4.6 Å)
    // even after AnchoredTorsionFrame NeRF round-trip.
    let mut angles = vec![(-135.0 * deg, 135.0 * deg, PI); seq.len()];
    if seq.len() >= 11 {
        angles[6] = (-110.0 * deg, 120.0 * deg, PI);
        angles[7] = (60.0 * deg, 35.0 * deg, PI);
        angles[8] = (90.0 * deg, -10.0 * deg, PI);
        angles[9] = (-120.0 * deg, 130.0 * deg, PI);
    }
    let atoms = synthesize_ideal_backbone(seq, &angles);
    let frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame");
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(secondary_acc.to_owned()),
        description: "Short experimental peptide".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")).expect("span"),
        resolution: source
            .is_experimental()
            .then(|| ExperimentalResolution::from_angstroms(1.5))
            .flatten(),
        source,
        col0_quality_q: 95,
        col1_worst_quality_q: 95,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain");
    pw.finish(p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("mmap"))
            .expect("open p3d"),
    )
}

#[test]
fn wave1c_experimental_pdb_15aa_surface_floor_admits_insulin_a_and_rejects_modeled_or_low_id() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Mature human Insulin A-chain (21 aa, intramolecular Cys6-Cys11 disulfide).
    let ins_a_str = "GIVEQCCTSICSLYQLENYCN";
    let ins_a_res: Vec<Residue> = ins_a_str.bytes().filter_map(Residue::from_ascii).collect();
    assert_eq!(ins_a_res.len(), 21);

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID InsulinA\n#=GF AC PF00049.1\nsp|P01308|INS_HUMAN {ins_a_str}\n//\n"
    );
    let pv_path = tmp.path().join("ins_a.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse");
    vw.finish(&pv_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open pvault"),
    );

    // 1. Experimental PDB (WwPdb, 21 aa, 100% id, 100% cov): MUST pass 15-aa experimental floor!
    let p3d_exp = build_short_p3d_with_disulfide(
        &tmp.path().join("ins_a_xray.p3d"),
        "1BEN_A",
        "INS_HUMAN",
        &ins_a_res,
        StructureSource::WwPdb,
    );
    let svc_exp = VaultService::new(Arc::clone(&reader)).with_structure_vault(p3d_exp);
    let ins_a_fasta = format!(">INS_A\n{ins_a_str}");
    let mut q_exp = ConstructAuditQuery::new(&ins_a_fasta);
    q_exp.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_exp = svc_exp.audit_construct(&q_exp).expect("exp insulin A");
    let surf = rep_exp.chains[0]
        .surface_audit
        .as_ref()
        .expect("21-aa experimental PDB at 100% id / 100% cov must populate surface_audit");
    assert!(
        surf.disulfide_pairs_total_count >= 1,
        "Mature Insulin A-chain 3D surface audit must detect Cys6-Cys11 disulfide: {surf:?}"
    );
    assert!(
        !rep_exp
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED"),
        "21-aa experimental high-ID template must not emit SURFACE_3D_SKIPPED"
    );

    // 2. Modeled AFDB (21 aa, 100% id, 100% cov): MUST still skip (< 30 aa floor for modeled).
    let p3d_afdb = build_short_p3d_with_disulfide(
        &tmp.path().join("ins_a_afdb.p3d"),
        "AF-P01308-F1",
        "INS_HUMAN",
        &ins_a_res,
        StructureSource::AfdbSwissProt,
    );
    let svc_afdb = VaultService::new(Arc::clone(&reader)).with_structure_vault(p3d_afdb);
    let rep_afdb = svc_afdb.audit_construct(&q_exp).expect("afdb insulin A");
    assert!(rep_afdb.chains[0].surface_audit.is_none());
    assert!(
        rep_afdb
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED")
    );

    // 3. Experimental PDB at 76% identity (16/21 < 80%): MUST skip!
    let mut low_id_bytes = ins_a_str.as_bytes().to_vec();
    for &idx in &[0usize, 1, 2, 18, 19] {
        low_id_bytes[idx] = b'A';
    }
    let low_id_str = std::str::from_utf8(&low_id_bytes).expect("ascii");
    let low_id_fasta = format!(">INS_A_LOWID\n{low_id_str}");
    let mut q_low_id = ConstructAuditQuery::new(&low_id_fasta);
    q_low_id.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_low_id = svc_exp.audit_construct(&q_low_id).expect("low id");
    assert!(rep_low_id.chains[0].surface_audit.is_none());
    assert!(
        rep_low_id
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED")
    );

    // 4. Experimental PDB at < 90% coverage (21 mapped / 25 query = 84% < 90%): MUST skip!
    let extended_str = format!("AAAA{ins_a_str}");
    let low_cov_fasta = format!(">INS_A_LOWCOV\n{extended_str}");
    let mut q_low_cov = ConstructAuditQuery::new(&low_cov_fasta);
    q_low_cov.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_low_cov = svc_exp.audit_construct(&q_low_cov).expect("low cov");
    assert!(rep_low_cov.chains[0].surface_audit.is_none());
    assert!(
        rep_low_cov
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED")
    );
}

#[test]
fn wave1c_experimental_pdb_below_15aa_still_abstains_with_surface_3d_skipped() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Experimental PDB < 15 aa (14 aa, 100% id, 100% cov): MUST skip!
    let tiny14_str = "GIVEQCCTSICSLY";
    let tiny14_res: Vec<Residue> = tiny14_str.bytes().filter_map(Residue::from_ascii).collect();
    let sto14 = format!(
        "# STOCKHOLM 1.0\n#=GF ID Tiny14\n#=GF AC PF90099.1\nsp|Q99999|TINY14 {tiny14_str}\n//\n"
    );
    let svc14_base = open_sto_service(&tmp, "tiny14.pvault", &sto14);
    let p3d_14 = build_short_p3d_with_disulfide(
        &tmp.path().join("tiny14_xray.p3d"),
        "9TIN_A",
        "TINY14",
        &tiny14_res,
        StructureSource::WwPdb,
    );
    let svc14 = svc14_base.with_structure_vault(p3d_14);
    let tiny14_fasta = format!(">TINY14\n{tiny14_str}");
    let mut q14 = ConstructAuditQuery::new(&tiny14_fasta);
    q14.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep14 = svc14.audit_construct(&q14).expect("14 aa");
    assert!(rep14.chains[0].surface_audit.is_none());
    assert!(
        rep14
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED")
    );
}

#[test]
fn wave1c_dms_abstention_notes_emit_on_tag_only_zero_cols_and_zero_epistatic_pairs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Deep cluster with strictly independent variable columns (no co-varying pairs -> 0 active double-mutant pairs).
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID IndepFam\n#=GF AC PF90100.1\nREF0 {base}\n");
    for i in 1..20usize {
        let mut s = base.as_bytes().to_vec();
        // Vary only one unique column per sequence so every pairwise MI is ~0.
        let pos = i % s.len();
        s[pos] = if s[pos] == b'A' { b'V' } else { b'A' };
        let _ = writeln!(sto, "MEM{i:02} {}", std::str::from_utf8(&s).expect("ascii"));
    }
    sto.push_str("//\n");
    let svc = open_sto_service(&tmp, "indep_dms.pvault", &sto);

    let tagged = format!("MHHHHHHSSGENLYFQG{base}");
    // 1. Tag-only DMS window [1, 15] -> window_cols == 0 -> emits DMS_WINDOW_UNALIGNED (Warning per SYN-6).
    let mut q_tag = ConstructAuditQuery::new(&tagged);
    q_tag.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_tag.dms_span = Some(cspan(1, 15));
    let rep_tag = svc.audit_construct(&q_tag).expect("tag-only dms");
    assert_eq!(rep_tag.dms_window.as_ref().expect("dms").window_cols, 0);
    let unaligned_diag = rep_tag
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "DMS_WINDOW_UNALIGNED")
        .expect("Tag-only 0-col DMS window must emit DMS_WINDOW_UNALIGNED");
    assert_eq!(
        unaligned_diag.severity,
        ConstructDiagnosticSeverity::Warning
    );

    // 2. Core DMS window [20, 35] with include_epistasis=true and 0 active pairs -> emits DMS_EPISTASIS_NO_ACTIVE_PAIRS (Info).
    let mut q_core = ConstructAuditQuery::new(&tagged);
    q_core.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_core.include_epistasis = true;
    q_core.dms_span = Some(cspan(20, 35));
    let rep_core = svc.audit_construct(&q_core).expect("core dms");
    let dms_core = rep_core.dms_window.as_ref().expect("dms core");
    assert!(dms_core.window_cols > 0);
    assert_eq!(dms_core.evaluated_double_mutants, 0);
    let no_pairs_diag = rep_core
        .all_diagnostics().into_iter().find(|d| d.code.as_str() == "DMS_EPISTASIS_NO_ACTIVE_PAIRS")
        .expect("0-double-mutant DMS window under include_epistasis=true must emit DMS_EPISTASIS_NO_ACTIVE_PAIRS");
    assert_eq!(no_pairs_diag.severity, ConstructDiagnosticSeverity::Info);
}

fn mk_chain_skipped(
    chain: &ChainViabilityDto,
    cat: ConstructDiagnosticCategory,
    code: crate::AuditDiagnosticCode,
    msg: &str,
) -> ConstructDiagnosticItemDto {
    ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        cat,
        None,
        code,
        msg.to_owned(),
    )
}

#[test]
fn wave1c_cross_chain_uniform_opt_out_skipped_collapsing_and_count_parity() {
    let c1 = make_minimal_chain_dto(1, "INS_A", 21);
    let c2 = make_minimal_chain_dto(2, "INS_B", 30);
    let chains = vec![c1.clone(), c2.clone()];

    // 1. Cytosolic (!include_rescue): PROSS_RESCUE_SKIPPED and SECRETED_NGLYC_SKIPPED collapse to
    //    1 complex-scoped row each while SURFACE_3D_SKIPPED remains per-chain.
    let mut diags_cyto = vec![
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            crate::AuditDiagnosticCode::ProssRescueSkipped,
            "not requested",
        ),
        mk_chain_skipped(
            &c2,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            crate::AuditDiagnosticCode::ProssRescueSkipped,
            "not requested",
        ),
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            crate::AuditDiagnosticCode::SecretedNglycSkipped,
            "cytosolic (0 motifs)",
        ),
        mk_chain_skipped(
            &c2,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            crate::AuditDiagnosticCode::SecretedNglycSkipped,
            "cytosolic (1 motif)",
        ),
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            crate::AuditDiagnosticCode::Surface3dSkipped,
            "no 3d",
        ),
    ];
    collapse_uniform_opt_out_skipped_diagnostics(
        &chains,
        crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        &mut diags_cyto,
    );
    let pross_rows: Vec<_> = diags_cyto
        .iter()
        .filter(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
        .collect();
    assert_eq!(pross_rows.len(), 1);
    assert_eq!(pross_rows[0].chain_id, None);
    assert!(pross_rows[0].message.contains("All 2 unique chains"));
    let nglyc_rows: Vec<_> = diags_cyto
        .iter()
        .filter(|d| d.code.as_str() == "SECRETED_NGLYC_SKIPPED")
        .collect();
    assert_eq!(nglyc_rows.len(), 1);
    assert_eq!(nglyc_rows[0].chain_id, None);
    assert_eq!(
        nglyc_rows[0].category,
        ConstructDiagnosticCategory::ChemicalLiability
    );
    assert!(
        diags_cyto
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_SKIPPED" && d.chain_id == Some(1))
    );
}

#[test]
fn wave1c_end_to_end_two_chain_audit_collapses_opt_out_skipped_with_exact_categories_and_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ins_a = "GIVEQCCTSICSLYQLENYCN";
    let ins_b = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    let sto =
        format!("# STOCKHOLM 1.0\n#=GF ID InsFam\n#=GF AC PF00049.1\nINS_A_REF {ins_a}\n//\n");
    let svc = open_sto_service(&tmp, "ins_ab.pvault", &sto);
    let fasta = format!(">INS_A\n{ins_a}\n>INS_B\n{ins_b}");

    // 1. Cytosolic (!include_rescue): collapses PROSS_RESCUE_SKIPPED & SECRETED_NGLYC_SKIPPED
    //    preserving exact ChemicalLiability category and skipped_count parity.
    let mut q_cyto = ConstructAuditQuery::new(&fasta);
    q_cyto.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyto = svc.audit_construct(&q_cyto).expect("cytosolic ins_ab");
    let cyto_pross: Vec<_> = rep_cyto
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
        .collect();
    assert_eq!(cyto_pross.len(), 1);
    assert_eq!(cyto_pross[0].chain_id, None);
    let cyto_nglyc: Vec<_> = rep_cyto
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code.as_str() == "SECRETED_NGLYC_SKIPPED")
        .collect();
    assert_eq!(cyto_nglyc.len(), 1);
    assert_eq!(cyto_nglyc[0].chain_id, None);
    assert_eq!(
        cyto_nglyc[0].category,
        ConstructDiagnosticCategory::ChemicalLiability
    );
    assert_eq!(
        rep_cyto.skipped_count,
        rep_cyto
            .all_diagnostics()
            .into_iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
            .count()
    );

    // 2. Secreted (!include_rescue): collapses PROSS_RESCUE_SKIPPED,
    //    CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED, AND N_DEGRON_SKIPPED (which carries nterm_span).
    let mut q_sec = ConstructAuditQuery::new(&fasta);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc.audit_construct(&q_sec).expect("secreted ins_ab");
    for (code, expected_cat) in [
        (
            "PROSS_RESCUE_SKIPPED",
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
        ),
        (
            "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED",
            ConstructDiagnosticCategory::BufferAndIsoelectric,
        ),
        (
            "N_DEGRON_SKIPPED",
            ConstructDiagnosticCategory::CleavageAndTermini,
        ),
    ] {
        let rows: Vec<_> = rep_sec
            .all_diagnostics()
            .into_iter()
            .filter(|d| d.code.as_str() == code)
            .collect();
        assert_eq!(
            rows.len(),
            1,
            "Secreted 2-chain audit must collapse {code} into 1 complex row: {rows:?}"
        );
        assert_eq!(rows[0].chain_id, None);
        assert_eq!(rows[0].category, expected_cat);
    }
    assert_eq!(
        rep_sec.skipped_count,
        rep_sec
            .all_diagnostics()
            .into_iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
            .count()
    );
}

#[test]
fn wave1c_cross_chain_opt_out_collapsing_respects_include_rescue_and_secreted_intent() {
    let c1 = make_minimal_chain_dto(1, "INS_A", 21);
    let c2 = make_minimal_chain_dto(2, "INS_B", 30);
    let chains = vec![c1.clone(), c2.clone()];

    // When include_rescue == true, chain-specific PROSS_RESCUE_SKIPPED must NOT collapse.
    let mut diags_rescue = vec![
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            crate::AuditDiagnosticCode::ProssRescueSkipped,
            "No linked .p3d",
        ),
        mk_chain_skipped(
            &c2,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            crate::AuditDiagnosticCode::ProssRescueSkipped,
            "Shallow clade Neff = 1.0",
        ),
    ];
    collapse_uniform_opt_out_skipped_diagnostics(
        &chains,
        crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            true,
            false,
        ),
        &mut diags_rescue,
    );
    assert_eq!(
        diags_rescue
            .iter()
            .filter(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
            .count(),
        2
    );

    // Secreted intent: CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED and N_DEGRON_SKIPPED collapse.
    let mut diags_sec = vec![
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            crate::AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped,
            "secreted",
        ),
        mk_chain_skipped(
            &c2,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            crate::AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped,
            "secreted",
        ),
        mk_chain_skipped(
            &c1,
            ConstructDiagnosticCategory::CleavageAndTermini,
            crate::AuditDiagnosticCode::NDegronSkipped,
            "secreted",
        ),
        mk_chain_skipped(
            &c2,
            ConstructDiagnosticCategory::CleavageAndTermini,
            crate::AuditDiagnosticCode::NDegronSkipped,
            "secreted",
        ),
    ];
    collapse_uniform_opt_out_skipped_diagnostics(
        &chains,
        crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Secreted,
            pvault_core::biophysics::ExpressionHost::Auto,
            true,
            false,
        ),
        &mut diags_sec,
    );
    assert_eq!(diags_sec.len(), 2);
    assert!(diags_sec.iter().all(|d| d.chain_id.is_none()));
}

fn make_minimal_chain_dto(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    let seq = vec![Residue::A; seq_len];
    let poly = pvault_core::types::PolypeptideSlice::full_length(&seq);
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(1.0),
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: Some(0.0),
        gravy: Some(0.0),
        cys_count: 0,
        aliphatic_index: Some(50.0),
        net_charge_ph74: Some(0.0),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(
            pvault_core::biophysics::evaluate_cleavage_and_mature_profile(
                poly,
                ConstructCompartmentIntent::Cytosolic,
            ),
        ),
        buffer_audit: Some(pvault_core::biophysics::evaluate_isoelectric_buffer_audit(
            &seq,
        )),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(pvault_core::biophysics::evaluate_terminal_boundary_caps(
            poly,
            1,
            u16::try_from(seq_len).expect("len"),
        )),
        soluble_core_crop: Some(pvault_core::biophysics::compute_soluble_core_crop(poly)),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}
