use super::format::{
    SynthesizedPdb70Entry, build_sorted_ffindex_files, format_template_hhm,
    sanitize_hhm_description,
};
use super::profile_math::{
    CANONICAL_AA_COUNT, FlatProjectedMsa, TemplateDsspTrack, blosum62_null_scores,
    compute_henikoff_weights, compute_hmm_profile,
};
use super::*;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId, TopologyMode,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::format::P3dChainInput;
use pvault_storage::p3d::writer::StructureVaultWriter;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::sync::Arc;

fn residues_from_str(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn parse_ffindex(idx_bytes: &[u8]) -> Vec<(String, usize, usize)> {
    core::str::from_utf8(idx_bytes)
        .expect("utf8 ffindex")
        .lines()
        .map(|line| {
            let mut parts = line.split('\t');
            let key = parts.next().expect("key").to_owned();
            let off: usize = parts.next().expect("offset").parse().expect("usize off");
            let len: usize = parts.next().expect("length").parse().expect("usize len");
            assert!(parts.next().is_none(), "unexpected extra tab in '{line}'");
            (key, off, len)
        })
        .collect()
}

fn build_synthetic_p3d_chain(
    accession: &str,
    seq_str: &str,
    phi_deg: f32,
    psi_deg: f32,
) -> P3dChainInput {
    let residues = residues_from_str(seq_str);
    let deg = core::f32::consts::PI / 180.0;
    let angles = vec![(phi_deg * deg, psi_deg * deg, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let state0 = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    let states_3di = extract_3di_sequence(&atoms);
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: None,
        description: format!("Synthetic\t{accession}\ndesc"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("u16"))
            .expect("span"),
        resolution: ExperimentalResolution::from_hundredths(180),
        source: StructureSource::WwPdb,
        col0_quality_q: 37,
        col1_worst_quality_q: 80,
        residues,
        states_3di,
        state0_frame: state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn henikoff_weights_are_permutation_invariant_and_handle_all_x_rows() {
    let master = residues_from_str("ACDEFGHIKL");
    let homs = [
        (b"h1".as_slice(), b"ACDEFGHIKL".as_slice()),
        (b"h2".as_slice(), b"AVDEFGHIKL".as_slice()),
        (b"h3".as_slice(), b"WYDEFGHIKM".as_slice()),
        (b"h4".as_slice(), b"XXXXXXXXXX".as_slice()), // L_s == 0 -> w_s == 0.0
    ];

    let mut msa_a = FlatProjectedMsa::new_master(&master, 8);
    for (h, s) in &homs {
        let _ = msa_a.push_projected_homolog(h, s);
    }
    let mut msa_b = FlatProjectedMsa::new_master(&master, 8);
    for (h, s) in homs.iter().rev() {
        let _ = msa_b.push_projected_homolog(h, s);
    }

    let w_a = compute_henikoff_weights(&msa_a);
    let w_b = compute_henikoff_weights(&msa_b);
    let sum_a: f64 = w_a.iter().sum();
    let sum_b: f64 = w_b.iter().sum();
    assert!((sum_a - 1.0).abs() < 1e-12);
    assert!((sum_b - 1.0).abs() < 1e-12);
    // All-X row receives strictly 0.0 weight when canonical rows exist
    assert_eq!(w_a[w_a.len() - 1], 0.0);

    let prof_a = compute_hmm_profile(&msa_a);
    let prof_b = compute_hmm_profile(&msa_b);
    assert!((prof_a.global_neff - prof_b.global_neff).abs() < 1e-12);
    assert_eq!(prof_a.emissions, prof_b.emissions);
    assert_eq!(prof_a.transitions, prof_b.transitions);

    // Pure all-X single sequence: zero NaN/Inf, NEFF == 1.0, exact NULL background emissions
    let all_x = residues_from_str("XXXXXX");
    let msa_x = FlatProjectedMsa::new_master(&all_x, 0);
    let w_x = compute_henikoff_weights(&msa_x);
    assert_eq!(w_x, vec![1.0]);
    let prof_x = compute_hmm_profile(&msa_x);
    assert!((prof_x.global_neff - 1.0).abs() < 1e-12);
    let null_scores = blosum62_null_scores();
    for col in 0..6 {
        let slice = &prof_x.emissions[col * 20..(col + 1) * 20];
        for (a, &em) in slice.iter().enumerate() {
            assert_eq!(em, Some(null_scores[a]));
        }
    }

    // Partial-X single sequence must ALSO preserve NEFF == 1.0 (pre-fallback entropy only)
    let partial_x = residues_from_str("ACDXEFX");
    let msa_px = FlatProjectedMsa::new_master(&partial_x, 0);
    let prof_px = compute_hmm_profile(&msa_px);
    assert!((prof_px.global_neff - 1.0).abs() < 1e-12);
}

#[test]
fn neff_monotonicity_occupancy_bounds_high_deletion_and_plan7_folding() {
    let master = residues_from_str("ACDEFGHIKLMNPQRSTVWY");

    // 1. Single sequence: NEFF == 1.0, raw empirical match frequencies (`0` on observed residue,
    // `None`/`*` on unobserved residues; zero pre-blended BLOSUM62 double-pseudocounts).
    let msa1 = FlatProjectedMsa::new_master(&master, 0);
    let p1 = compute_hmm_profile(&msa1);
    assert!((p1.global_neff - 1.0).abs() < 1e-12);
    for (col, &res) in master.iter().enumerate() {
        let row = &p1.emissions[col * CANONICAL_AA_COUNT..(col + 1) * CANONICAL_AA_COUNT];
        for (aa, &score) in row.iter().enumerate() {
            if aa == res.as_usize() {
                assert_eq!(
                    score,
                    Some(0),
                    "col {col} observed AA must emit 0 (p = 1.0)"
                );
            } else {
                assert_eq!(
                    score, None,
                    "col {col} unobserved AA {aa} must emit * (None)"
                );
            }
        }
    }

    // 2. High-deletion column (>50% deletion occupancy) + Plan-7 I->D and D->I + zero-weight all-X row
    let mut msa_del = FlatProjectedMsa::new_master(&master, 16);
    // 6 diverse homologs deleting columns 4..8 (FGHIK -> -----) and with I->D (`aa-`) at col 3->4
    for (idx, seq) in [
        "ACDEaa-----MNPQRSTVWY",
        "VCDEb------LNPQRSTVWY",
        "ICDE-------INPQRSTVWY",
        "LCDE-------VNPQRSTVWY",
        "MCDE-------KNPQRSTVWY",
        "WCDE-------RNPQRSTVWY",
    ]
    .iter()
    .enumerate()
    {
        assert!(msa_del.push_projected_homolog(format!("h{idx}").as_bytes(), seq.as_bytes()));
    }
    // Add an all-X homolog with insertions and deletions (L_s == 0 -> w_s == 0.0 -> must NOT poison transitions!)
    assert!(msa_del.push_projected_homolog(b"all_x", b"XXXXccc----XXXXXXXXX"));

    let p_del = compute_hmm_profile(&msa_del);
    assert!(p_del.global_neff > 1.0 && p_del.global_neff <= 20.0);

    // Column 4..8: only master row (1 seq) is non-gap -> Neff_M == 1000 (<= obs_count=1),
    // while 6 weighted homologs are in internal Delete -> Neff_D must be > 1000 (NOT collapsed to 1000!)
    // and strictly <= 6000 (<= del_rows=6).
    let tr_col5 = p_del.transitions[5];
    assert_eq!(tr_col5.neff_m_milli, 1000);
    assert!(
        tr_col5.neff_d_milli > 1000 && tr_col5.neff_d_milli <= 6000,
        "high-deletion Neff_D must be monotonic in W_del and <= del_rows: got {}",
        tr_col5.neff_d_milli
    );
    // Check D->M + D->D simplex sums to ~1.0
    let dm = tr_col5.trans[5].map_or(0.0, |v| (-f64::from(v) / 1000.0).exp2());
    let dd = tr_col5.trans[6].map_or(0.0, |v| (-f64::from(v) / 1000.0).exp2());
    assert!(
        (dm + dd - 1.0).abs() < 0.01,
        "D outgoing simplex={}",
        dm + dd
    );

    // Column 3 has I->D rows (`aa-` and `b-`): Plan-7 folding MUST emit I->M != None (no absorbing I->I=1.0)
    let tr_col3 = p_del.transitions[3];
    assert!(tr_col3.neff_i_milli >= 1000 && tr_col3.neff_i_milli <= 2000);
    assert!(
        tr_col3.trans[3].is_some(),
        "Plan-7 I->D folding must guarantee non-zero I->M"
    );
    let im = tr_col3.trans[3].map_or(0.0, |v| (-f64::from(v) / 1000.0).exp2());
    let ii = tr_col3.trans[4].map_or(0.0, |v| (-f64::from(v) / 1000.0).exp2());
    assert!(
        (im + ii - 1.0).abs() < 0.01,
        "I outgoing simplex={}",
        im + ii
    );

    // Column 1 has ONLY the all-X row's insertion? No, col 3 had `ccc` from all-X; check col 12 has 0 inserts
    assert_eq!(p_del.transitions[12].neff_i_milli, 0);
    assert_eq!(p_del.transitions[12].trans[3], None);
    assert_eq!(p_del.transitions[12].trans[4], None);

    // Every match emission column sums to ~1.0 after 2^(-score/1000)
    for col in 0..master.len() {
        let sum: f64 = p_del.emissions[col * CANONICAL_AA_COUNT..(col + 1) * CANONICAL_AA_COUNT]
            .iter()
            .map(|opt| opt.map_or(0.0, |v| (-f64::from(v) / 1000.0).exp2()))
            .sum();
        assert!((sum - 1.0).abs() < 0.02, "col {col} emission sum={sum}");
    }
}

#[test]
fn single_residue_chain_and_hhm_grammar_sanitization() {
    let one = residues_from_str("M");
    let msa = FlatProjectedMsa::new_master(&one, 0);
    let dssp = TemplateDsspTrack::abstained(1);
    let prof = compute_hmm_profile(&msa);
    let hhm = format_template_hhm("1abc_A", "Desc\nwith\tbad\0chars", &msa, &dssp, &prof);
    let text = core::str::from_utf8(&hhm).expect("utf8 hhm");
    assert!(text.starts_with("HHsearch 1.5\nNAME  1abc_A Desc with bad chars\n"));
    assert!(text.contains("LENG  1 match states, 1 columns in multiple alignment"));
    assert!(text.contains(">ss_dssp\n-\n"));
    assert!(text.contains(">ss_pred PSIPRED predicted secondary structure\nC\n"));
    assert!(text.contains(">ss_conf PSIPRED confidence values\n0\n"));
    assert!(text.ends_with("//\n"));
    assert_eq!(sanitize_hhm_description("  a\tb\nc  "), "a b c");
}

#[test]
fn dssp_track_detects_real_helix_and_abstains_on_corrupt_frame() {
    let seq = residues_from_str("AAAAAAAAAAAAAAAAAAAA");
    let deg = core::f32::consts::PI / 180.0;
    let helix_angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &helix_angles);
    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
    let track = TemplateDsspTrack::from_torsion_frame(&frame, &seq);
    assert_eq!(track.dssp.len(), seq.len());
    let helix_count = track
        .dssp
        .iter()
        .fold(0usize, |acc, &b| acc + usize::from(b == b'H'));
    assert!(
        helix_count >= 10,
        "expected alpha-helix H assignment in >ss_dssp, got {:?}",
        core::str::from_utf8(&track.dssp)
    );
    assert!(track.conf.contains(&b'9'));

    // Empty anchors -> reconstruction fails -> canonical `-` abstention in ss_dssp
    let mut broken = frame;
    broken.anchors.clear();
    let abst = TemplateDsspTrack::from_torsion_frame(&broken, &seq);
    assert_eq!(abst.dssp, vec![b'-'; seq.len()]);
    assert_eq!(abst.pred, vec![b'C'; seq.len()]);
    assert_eq!(abst.conf, vec![b'0'; seq.len()]);
}

#[test]
fn ffindex_builder_sorts_ascii_case_sensitively_terminates_with_nul_and_enforces_cap() {
    let mut entries = vec![
        SynthesizedPdb70Entry {
            key: "1rib_a".to_owned(),
            a3m_bytes: b">1rib_a\nAAA\n".to_vec(),
            hhm_bytes: b"HHM_a\n".to_vec(),
        },
        SynthesizedPdb70Entry {
            key: "1ubq_A".to_owned(),
            a3m_bytes: b">1ubq_A\nMMM\n".to_vec(),
            hhm_bytes: b"HHM_u\n".to_vec(),
        },
        SynthesizedPdb70Entry {
            key: "1rib_A".to_owned(),
            a3m_bytes: b">1rib_A\nGGG\n".to_vec(),
            hhm_bytes: b"HHM_A\n".to_vec(),
        },
    ];

    let files = build_sorted_ffindex_files(&mut entries, 1024 * 1024, 1024 * 1024).expect("ok");
    for (idx_b, data_b) in [
        (&files.a3m_ffindex, &files.a3m_ffdata),
        (&files.hhm_ffindex, &files.hhm_ffdata),
    ] {
        let rows = parse_ffindex(idx_b);
        let keys: Vec<&str> = rows.iter().map(|(k, _, _)| k.as_str()).collect();
        // ASCII byte order: 'A' (0x41) < 'a' (0x61) < 'u' (0x75)
        assert_eq!(keys, vec!["1rib_A", "1rib_a", "1ubq_A"]);
        let mut expected_off = 0usize;
        for (_, off, len) in &rows {
            assert_eq!(*off, expected_off);
            assert!(*len >= 1);
            assert_eq!(data_b[off + len - 1], 0u8, "missing trailing NUL");
            expected_off += len;
        }
        assert_eq!(expected_off, data_b.len());
    }

    // Tight byte cap fails closed before allocation
    let err = build_sorted_ffindex_files(&mut entries, 16, 1024)
        .expect_err("must fail when exceeding remaining cap");
    assert!(err.to_string().contains("exceeds maximum"));
}

struct ThreeTierTestFixture {
    pv_path: std::path::PathBuf,
    reader: Arc<VaultReader<LocalMmapStorage>>,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    loaded_chains: Vec<EmittedTemplateChain>,
}

fn build_three_tier_test_fixture(dir: &std::path::Path) -> ThreeTierTestFixture {
    // Cluster 0: 40-aa ubiquitin-like family with 3 distinct members (Tier-1 p3djoin hit)
    let seq_t1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQ";
    let seq_t1_hom1 = "MKIFIKTLAGKTIILDVEPNDTIEDVKAKIEDKEGIPPDQ";
    let seq_t1_hom2 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGVPPDQ";
    // Tier-2 sequence: 2 point mutations away from Cluster 0 (misses exact p3djoin, hits Syncmer >=40% ID, >=60% cov)
    let seq_t2 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPEK";
    // Tier-3 orphan sequence: totally unrelated 30-aa sequence
    let seq_t3 = "WYCHFMNPQRWYCHFMNPQRWYCHFMNPQR";

    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF AC CL0001\n\
         1UBQ_A/1-40 {seq_t1}\n\
         HOM1/1-40   {seq_t1_hom1}\n\
         HOM2/1-40   {seq_t1_hom2}\n\
         //\n"
    );
    let pv_path = dir.join("uniref_test.pvault");
    let mut vw = pvault_storage::writer::VaultWriter::new(TopologyMode::Monolithic);
    pvault_ingest::stockholm::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        vw.add_cluster(c)
    })
    .expect("parse sto");
    vw.finish(&pv_path).expect("finish pvault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open vault"),
    );

    let p3d_path = dir.join("struct_test.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(build_synthetic_p3d_chain("1UBQ_A", seq_t1, -57.0, -47.0))
        .expect("add 1UBQ_A");
    pw.add_chain(build_synthetic_p3d_chain("1UBQ_B", seq_t1, -139.0, 135.0))
        .expect("add 1UBQ_B");
    pw.add_chain(build_synthetic_p3d_chain("2SYN_A", seq_t2, -57.0, -47.0))
        .expect("add 2SYN_A");
    pw.add_chain(build_synthetic_p3d_chain("3ORP_A", seq_t3, -57.0, -47.0))
        .expect("add 3ORP_A");
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d =
        Arc::new(StructureVaultReader::<LocalP3dMmapStorage>::open_path(&p3d_path).expect("p3d"));

    let loaded_chains: Vec<EmittedTemplateChain> = [
        (*b"1ubq", "A", 0u32),
        (*b"1ubq", "B", 1u32),
        (*b"2syn", "A", 2u32),
        (*b"3orp", "A", 3u32),
    ]
    .into_iter()
    .map(|(pdb, lbl, raw_cid)| EmittedTemplateChain {
        pdb_code: pdb,
        chain_label: lbl.to_owned(),
        chain: p3d
            .load_chain(P3dChainId::new(raw_cid).expect("cid"))
            .expect("load chain"),
    })
    .collect();

    ThreeTierTestFixture {
        pv_path,
        reader,
        p3d,
        loaded_chains,
    }
}

#[test]
fn three_tier_synthesis_homomer_dssp_readonly_join_dp_cap_and_tier2_batch_cap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_three_tier_test_fixture(dir.path());

    // Verify default AllowBuildAndSave VaultService NEVER writes .p3djoin sidecar during export
    let sidecar_path = crate::p3d_join::p3djoin_companion_path(&fx.pv_path);
    assert!(!sidecar_path.exists());
    let svc_cold = crate::service::VaultService::new(Arc::clone(&fx.reader))
        .with_structure_vault(Arc::clone(&fx.p3d));
    let ids = vec![
        crate::service::colabfold::template_resolver::PdbTemplateId::parse_wire_id("1ubq_A")
            .expect("id"),
    ];
    let _ = svc_cold
        .export_colabfold_templates_tar_gz(&ids)
        .expect("cold export ok");
    assert!(
        !sidecar_path.exists(),
        "prebuilt_p3d_join_bitmaps must never write .p3djoin sidecar to disk"
    );

    // Build & save prebuilt .p3djoin sidecar explicitly and test all 3 tiers together
    let svc_build = crate::service::VaultService::new(Arc::clone(&fx.reader))
        .with_structure_vault(Arc::clone(&fx.p3d));
    let join_idx = svc_build.p3d_join_bitmaps().expect("built join index");
    let ctx = TemplateProfileContext {
        reader: Some(&fx.reader),
        p3d_join: Some(join_idx),
        universe_mask: None,
    };
    let bundle = synthesize_pdb70_ffindex_bundle(
        &fx.loaded_chains,
        ctx,
        Pdb70SynthesisBounds {
            max_tier2_probes: MAX_TIER2_SYNCMER_PROBES_PER_BATCH,
            max_tier1_dp_cells: MAX_TIER1_CENTROID_DP_CELLS,
            max_remaining_bytes: 16 * 1024 * 1024,
            total_cap_bytes: 16 * 1024 * 1024,
        },
    )
    .expect("synthesize bundle");

    assert_eq!(bundle.tier_counts.tier1_p3djoin, 2);
    assert_eq!(bundle.tier_counts.tier2_syncmer, 1);
    assert_eq!(bundle.tier_counts.tier3_orphan, 1);

    let a3m_rows = parse_ffindex(&bundle.files.a3m_ffindex);
    let keys: Vec<&str> = a3m_rows.iter().map(|(k, _, _)| k.as_str()).collect();
    assert_eq!(keys, vec!["1ubq_A", "1ubq_B", "2syn_A", "3orp_A"]);
    let rec_a = core::str::from_utf8(
        &bundle.files.a3m_ffdata[a3m_rows[0].1..a3m_rows[0].1 + a3m_rows[0].2 - 1],
    )
    .expect("utf8");
    let rec_b = core::str::from_utf8(
        &bundle.files.a3m_ffdata[a3m_rows[1].1..a3m_rows[1].1 + a3m_rows[1].2 - 1],
    )
    .expect("utf8");
    let dssp_a = rec_a.lines().nth(1).expect("dssp A");
    let dssp_b = rec_b.lines().nth(1).expect("dssp B");
    assert!(dssp_a.contains('H'), "expected helix in 1ubq_A: {dssp_a}");
    assert_ne!(
        dssp_a, dssp_b,
        "homomer chains must keep independent 3D DSSP"
    );
    assert!(rec_a.contains(">HOM1"));
    let rec_syn = core::str::from_utf8(
        &bundle.files.a3m_ffdata[a3m_rows[2].1..a3m_rows[2].1 + a3m_rows[2].2 - 1],
    )
    .expect("utf8");
    assert!(rec_syn.contains(">HOM1"));

    // Verify per-batch Tier-2 probe ceiling (max_tier2_probes = 0 -> 2syn_A degrades cleanly to Tier 3)
    let capped_t2 = synthesize_pdb70_ffindex_bundle(
        &fx.loaded_chains,
        ctx,
        Pdb70SynthesisBounds {
            max_tier2_probes: 0,
            max_tier1_dp_cells: MAX_TIER1_CENTROID_DP_CELLS,
            max_remaining_bytes: 16 * 1024 * 1024,
            total_cap_bytes: 16 * 1024 * 1024,
        },
    )
    .expect("tier2 capped bundle");
    assert_eq!(capped_t2.tier_counts.tier1_p3djoin, 2);
    assert_eq!(capped_t2.tier_counts.tier2_syncmer, 0);
    assert_eq!(capped_t2.tier_counts.tier3_orphan, 2);

    // Verify Tier-1 DP cell cap degrades giant non-identical centroid cleanly to Tier 3
    let mut shifted_chain = fx.loaded_chains[0].clone();
    shifted_chain.chain.residues[0] = Residue::W;
    let dp_capped = synthesize_pdb70_ffindex_bundle(
        &[shifted_chain],
        ctx,
        Pdb70SynthesisBounds {
            max_tier2_probes: 0,
            max_tier1_dp_cells: 100,
            max_remaining_bytes: 16 * 1024 * 1024,
            total_cap_bytes: 16 * 1024 * 1024,
        },
    )
    .expect("dp capped bundle");
    assert_eq!(dp_capped.tier_counts.tier3_orphan, 1);
    assert_eq!(dp_capped.tier_counts.tier1_p3djoin, 0);
}

#[test]
fn hhm_global_neff_uses_arithmetic_mean_avoiding_jensen_geometric_bias() {
    // 2-column MSA with 4 equally weighted sequences:
    // - Col 0: conserved A (H_0 = 0 bits -> 2^{H_0} = 1.0)
    // - Col 1: uniform {A, C, D, E} (H_1 = 2 bits -> 2^{H_1} = 4.0)
    // Canonical HH-suite3 arithmetic mean: (1.0 + 4.0) / 2 = 2.5 (vs Jensen-biased geometric 2^{1.0} = 2.0).
    let master = residues_from_str("AA");
    let mut msa = FlatProjectedMsa::new_master(&master, 4);
    assert!(msa.push_projected_homolog(b"s1", b"AC"));
    assert!(msa.push_projected_homolog(b"s2", b"AD"));
    assert!(msa.push_projected_homolog(b"s3", b"AE"));
    let hhm = compute_hmm_profile(&msa);
    assert!(
        (hhm.global_neff - 2.5).abs() < 1e-6,
        "A8: HHM global_neff must use canonical arithmetic mean (1+4)/2 = 2.5, not geometric 2.0 (got {})",
        hhm.global_neff
    );
}

/// Property Test #5 (`INV-W1-HHM-RAW-EMPIRICAL-7`):
/// 1) Singleton and cloned MSAs (`NEFF == 1.0`) emit exact raw empirical frequencies (`Some(0)` at
///    observed residue, `None`/`*` at all 19 unobserved residues; zero BLOSUM62 double-pseudocounts).
/// 2) Truncated homologs ending at `last_idx < len - 1` with arbitrary trailing lowercase overhang
///    insertions MUST NOT perturb internal `M->I`, `I->M`, `I->I`, `M->M`, `M->D`, or `Neff_I`
///    transitions at `last_idx`.
#[test]
fn hhm_raw_empirical_emissions_and_trailing_overhang_invariance() {
    let master = residues_from_str("ACDEFGHIKLMN");

    // 1) Singleton + exact-duplicate rejection + 50/50 split: exact raw empirical emissions
    //    (`Some(0)` at 100% observed AA, `Some(1000)` at 50/50 observed AAs, `None`/`*` on
    //    unobserved AAs; zero BLOSUM62 pre-blended double-pseudocounts).
    let msa_single = FlatProjectedMsa::new_master(&master, 0);
    let mut msa_clones = FlatProjectedMsa::new_master(&master, 10);
    for i in 0..10 {
        assert!(
            !msa_clones.push_projected_homolog(format!("clone_{i}").as_bytes(), b"ACDEFGHIKLMN")
        );
    }
    let p_single = compute_hmm_profile(&msa_single);
    let p_clones = compute_hmm_profile(&msa_clones);
    assert!((p_single.global_neff - 1.0).abs() < 1e-12);
    assert!((p_clones.global_neff - 1.0).abs() < 1e-12);
    assert_eq!(p_single.emissions, p_clones.emissions);
    for (col, &res) in master.iter().enumerate() {
        let slice = &p_clones.emissions[col * CANONICAL_AA_COUNT..(col + 1) * CANONICAL_AA_COUNT];
        for (aa, &val) in slice.iter().enumerate() {
            if aa == res.as_usize() {
                assert_eq!(val, Some(0));
            } else {
                assert_eq!(val, None);
            }
        }
    }
    let mut msa_pair = FlatProjectedMsa::new_master(&master, 2);
    assert!(msa_pair.push_projected_homolog(b"h1", b"VCDEFGHIKLMN"));
    let p_pair = compute_hmm_profile(&msa_pair);
    let col0 = &p_pair.emissions[0..CANONICAL_AA_COUNT];
    for (aa, &val) in col0.iter().enumerate() {
        if aa == Residue::A.as_usize() || aa == Residue::V.as_usize() {
            assert_eq!(val, Some(1000), "50/50 empirical frequency must emit 1000");
        } else {
            assert_eq!(val, None, "unobserved AA {aa} must emit * (None)");
        }
    }

    // 2) Trailing overhang on truncated homolog (`last_idx = 5 < len - 1 = 11`):
    //    Homolog A ends at col 5 (`ACDEFG------`) with NO trailing insertion.
    //    Homolog B ends at col 5 (`ACDEFGzzzzzz------`) with 6 trailing lowercase overhang residues.
    //    Internal transitions at col 5 (`M->M`, `M->I`, `M->D`, `I->M`, `I->I`, `Neff_I`) MUST be
    //    bit-identical between A and B!
    let mut msa_no_overhang = FlatProjectedMsa::new_master(&master, 4);
    assert!(msa_no_overhang.push_projected_homolog(b"full_div", b"VCDRFGHIKLMN"));
    assert!(msa_no_overhang.push_projected_homolog(b"trunc", b"ACDEFG------"));

    let mut msa_with_overhang = FlatProjectedMsa::new_master(&master, 4);
    assert!(msa_with_overhang.push_projected_homolog(b"full_div", b"VCDRFGHIKLMN"));
    assert!(msa_with_overhang.push_projected_homolog(b"trunc", b"ACDEFGzzzzzz------"));

    let p_no = compute_hmm_profile(&msa_no_overhang);
    let p_with = compute_hmm_profile(&msa_with_overhang);
    assert_eq!(p_no.emissions, p_with.emissions);
    for col in 0..master.len() {
        assert_eq!(
            p_no.transitions[col], p_with.transitions[col],
            "trailing overhang after last_idx leaked into col {col} transitions"
        );
    }
    // Specifically verify col 5 (last_idx of truncated homolog) recorded zero internal insertions.
    assert_eq!(p_with.transitions[5].neff_i_milli, 0);
    assert_eq!(p_with.transitions[5].trans[1], None); // M->I
    assert_eq!(p_with.transitions[5].trans[3], None); // I->M
    assert_eq!(p_with.transitions[5].trans[4], None); // I->I
}
