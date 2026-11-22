//! Unit tests for `pvault_core::epistasis`.

use super::*;
use crate::types::{
    CentroidCol0, CentroidColSpan1, ClusterId, ConstructPos1, ConstructSpan1, Residue,
};

#[test]
fn test_pvep_wire_roundtrip_and_alignment() {
    let cid = ClusterId::new(42).expect("nonzero");
    let centroid = vec![Residue::M, Residue::A, Residue::C, Residue::K, Residue::E];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; 5];
    for r in 0..300 {
        for (c, &aa) in centroid.iter().enumerate() {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let dms = vec![[-1.5f32; 20]; 5];
    let uc = vec![true, false, true, false, false];
    let dom = centroid.clone();
    let contacts = HoistedColumn3dContacts::from_ca_coords(
        &[
            Some([0.0, 0.0, 0.0]),
            Some([3.8, 0.0, 0.0]),
            Some([7.6, 0.0, 0.0]),
            Some([5.0, 4.0, 0.0]),
            Some([2.0, 3.0, 0.0]),
        ],
        12.0,
    );
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 300,
        active_columns: 5,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: CentroidCol0::ZERO,
            col_j: CentroidCol0::new(4).unwrap(),
            raw_mi_bits: 0.42,
            mi_apc_bits: 0.31,
            distance_angstroms: Some(3.6),
        }],
    };

    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 300,
        effective_neff: 300.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_contacts_3d(Some(contacts));
    assert_eq!(table.gating_mode, EpistasisGatingMode::Contact3dGated);
    let wire = table.encode_wire_bytes();
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP");
    assert_eq!(decoded, table);
}

#[test]
fn test_1024_row_bitmask_512_site_ranked_cap_and_3d_vs_apc_gating() {
    let cid = ClusterId::new(7).expect("nonzero");
    let n_cols = 520usize;
    let centroid = vec![Residue::A; n_cols];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for r in 0..MAX_EPISTASIS_SAMPLED_ROWS {
        for col in &mut masks {
            col[Residue::A.as_usize()].set(r);
            col[NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    // Co-mutate columns 0 and 10 into Residue::C in 250 of the 1024 rows (compensatory sub-clade)
    for &c in &[0usize, 10usize] {
        masks[c][Residue::A.as_usize()] = SampledRowBitmask::default();
    }
    for r in 250..MAX_EPISTASIS_SAMPLED_ROWS {
        for &c in &[0usize, 10usize] {
            masks[c][Residue::A.as_usize()].set(r);
        }
    }
    for r in 0..250 {
        masks[0][Residue::C.as_usize()].set(r);
        masks[10][Residue::C.as_usize()].set(r);
    }
    assert_eq!(
        masks[0][Residue::C.as_usize()].and_popcnt(masks[10][Residue::C.as_usize()]),
        250
    );

    let mut dms = vec![[-0.5f32; 20]; n_cols];
    // Make site 519 have a strong independent penalty (-4.5) and site 2 have a tiny penalty (-0.01)
    dms[519][Residue::C.as_usize()] = -4.5;
    dms[2][Residue::C.as_usize()] = -0.01;
    let uc = vec![false; n_cols];
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 1024,
        active_columns: 2,
        top_couplings: Vec::new(),
    };

    // 1. 3D Contact-Gated table where col 0 and col 10 are 25.0 A apart (> 12 A cutoff -> not in contact)
    let mut coords: Vec<Option<[f32; 3]>> = vec![Some([50.0, 0.0, 0.0]); n_cols];
    coords[0] = Some([0.0, 0.0, 0.0]);
    coords[10] = Some([25.0, 0.0, 0.0]);
    let contacts_far = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
    let table_far = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 1024,
        effective_neff: 1024.0,
        col_residue_masks: masks.clone(),
        dms_delta_e: dms.clone(),
        ultraconserved_flags: uc.clone(),
        dominant_residues: dom.clone(),
        epistasis_report: report.clone(),
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    })
    .with_contacts_3d(Some(contacts_far));
    assert_eq!(table_far.gating_mode, EpistasisGatingMode::Contact3dGated);

    // Mutate all 520 positions to C (> 512 cap): site 519 (|-4.5|) must be retained while site 2 (|-0.01|) is dropped
    let all_c = vec![Residue::C; n_cols];
    let scan_far = table_far.scan_construct_mutations(&all_c);
    assert_eq!(scan_far.total_mutated_positions, 520);
    assert_eq!(scan_far.sites.len(), MAX_CONSTRUCT_MUTATED_SITES);
    assert!(scan_far.sites.iter().any(|s| s.col_idx == 519));
    assert!(!scan_far.sites.iter().any(|s| s.col_idx == 2));

    // Double mutant at (0, 10) has 0 pairwise coupling when 25 A apart in Contact3dGated mode
    let mut double_mut = centroid.clone();
    double_mut[0] = Residue::C;
    double_mut[10] = Residue::C;
    let fit_far = table_far.evaluate_construct_residues(&double_mut);
    assert_eq!(fit_far.delta_e_epistatic.abs(), 0.0);

    // 2. When col 0 and col 10 are 6.0 A apart (<= 12 A), Contact3dGated evaluates positive coupling
    coords[10] = Some([6.0, 0.0, 0.0]);
    let contacts_near = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
    let table_near = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 1024,
        effective_neff: 1024.0,
        col_residue_masks: masks.clone(),
        dms_delta_e: dms.clone(),
        ultraconserved_flags: uc.clone(),
        dominant_residues: dom.clone(),
        epistasis_report: report.clone(),
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    })
    .with_contacts_3d(Some(contacts_near));
    let fit_near = table_near.evaluate_construct_residues(&double_mut);
    assert!(fit_near.delta_e_epistatic > 0.1);

    // 3. 1D ApcBackgroundCorrected fallback when no 3D contacts are provided
    let table_apc = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 1024,
        effective_neff: 1024.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    assert_eq!(
        table_apc.gating_mode,
        EpistasisGatingMode::ApcBackgroundCorrected
    );
}

fn build_trace_a_test_fixture() -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<Residue>) {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let cid = ClusterId::new(11).expect("nonzero");
    let n_leader = parse("MKVLVAGFLIVSTALGQPNR");
    let motif = parse("ACDEFGHIKLMNPQRSTVWY");
    let core: Vec<Residue> = motif.iter().copied().cycle().take(60).collect();
    let mut centroid = n_leader;
    centroid.extend_from_slice(&core);

    let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
    for r in 0..256 {
        for (c, &aa) in centroid.iter().enumerate() {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    masks[2][Residue::V.as_usize()] = SampledRowBitmask::default();
    masks[25][Residue::G.as_usize()] = SampledRowBitmask::default();
    for r in 0..64 {
        masks[2][Residue::C.as_usize()].set(r);
        masks[25][Residue::C.as_usize()].set(r);
    }
    for r in 64..256 {
        masks[2][Residue::V.as_usize()].set(r);
        masks[25][Residue::G.as_usize()].set(r);
    }

    let dms = vec![[-0.4f32; 20]; centroid.len()];
    let mut uc = vec![false; centroid.len()];
    uc[20] = true;
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 256,
        active_columns: 2,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: CentroidCol0::new(2).unwrap(),
            col_j: CentroidCol0::new(25).unwrap(),
            raw_mi_bits: 0.7,
            mi_apc_bits: 0.6,
            distance_angstroms: Some(5.0),
        }],
    };
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 256,
        effective_neff: 256.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    (table, centroid, core)
}

#[test]
fn test_trace_a_equal_length_crop_plus_tag_and_construct_native_dms_edge_cases() {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let (table, centroid, core) = build_trace_a_test_fixture();

    // 1. Equal-length Trace A (20-aa N-crop + 60-aa identical core + 20-aa C-tag => 80 aa == centroid_len):
    // Must align core cleanly with 0 mutated positions instead of reporting ~76 fake mutations!
    let c_tag_20 = parse("ENLYFQGSGSGSHHHHHHHH");
    let mut trace_a = Vec::with_capacity(80);
    trace_a.extend_from_slice(&core);
    trace_a.extend_from_slice(&c_tag_20);
    assert_eq!(trace_a.len(), centroid.len());
    let fit_trace_a = table.evaluate_construct_residues(&trace_a);
    assert_eq!(fit_trace_a.mutated_positions, 0);

    // 2. C-tagged construct DMS beyond centroid length ([65, 80] where centroid_len == 80, construct_len == 100):
    let n_tag_28 = parse("MGSSHHHHHHSSGLVPRGSHMENLYFQG");
    let mut n_tagged = Vec::with_capacity(108);
    n_tagged.extend_from_slice(&n_tag_28);
    n_tagged.extend_from_slice(&centroid);
    let dms_beyond = table
        .scan_windowed_dms(Some(&n_tagged), 85, 108, 8)
        .expect("construct positions 85..=108 > centroid_len(80) valid in construct frame");
    assert_eq!(dms_beyond.coordinate_frame(), DmsCoordinateFrame::Construct);
    assert_eq!(
        dms_beyond.target,
        DmsWindowTarget::Construct {
            span: ConstructSpan1::from_raw_1based(85, 108).unwrap()
        }
    );
    assert_eq!(
        dms_beyond.centroid_span,
        CentroidColSpan1::from_raw_1based(57, 80)
    );
    assert_eq!(dms_beyond.window_cols, 24);
    assert!(
        dms_beyond.top_single_mutants.iter().all(|m| {
            m.construct_pos.map(ConstructPos1::get) == Some(m.centroid_col.get() + 28)
        })
    );

    // 3. 100% inside N-tag ([1, 20] inside 28-aa N-tag) -> valid empty report, centroid_span == None:
    let dms_tag_only = table
        .scan_windowed_dms(Some(&n_tagged), 1, 20, 8)
        .expect("tag-only window succeeds with 0 aligned columns");
    assert_eq!(
        dms_tag_only.coordinate_frame(),
        DmsCoordinateFrame::Construct
    );
    assert_eq!(dms_tag_only.centroid_span, None);
    assert_eq!(
        (
            dms_tag_only.window_cols,
            dms_tag_only.evaluated_single_mutants
        ),
        (0, 0)
    );
    assert_eq!(dms_tag_only.locked_columns_hex, "0x0000000000000000");
    let tag_json = serde_json::to_value(&dms_tag_only).expect("json");
    assert_eq!(
        (&tag_json["coordinate_frame"], &tag_json["span"]),
        (
            &serde_json::json!("construct"),
            &serde_json::json!({"start": 1, "end": 20})
        )
    );
    assert!(tag_json["centroid_span"].is_null());
}

#[test]
fn test_cropped_construct_dms_excludes_excised_couplings_and_cluster_only_frame() {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let cid = ClusterId::new(11).expect("nonzero");
    let n_leader = parse("MKVLVAGFLIVSTALGQPNR");
    let motif = parse("ACDEFGHIKLMNPQRSTVWY");
    let mut core = Vec::with_capacity(60);
    for _ in 0..3 {
        core.extend_from_slice(&motif);
    }
    let mut centroid = Vec::with_capacity(80);
    centroid.extend_from_slice(&n_leader);
    centroid.extend_from_slice(&core);
    let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
    for r in 0..256 {
        for (c, &aa) in centroid.iter().enumerate() {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    for r in 0..64 {
        masks[2][Residue::V.as_usize()] = SampledRowBitmask::default();
        masks[25][Residue::G.as_usize()] = SampledRowBitmask::default();
        masks[2][Residue::C.as_usize()].set(r);
        masks[25][Residue::C.as_usize()].set(r);
    }
    for r in 64..256 {
        masks[2][Residue::V.as_usize()].set(r);
        masks[25][Residue::G.as_usize()].set(r);
    }
    let dms = vec![[-0.4f32; 20]; centroid.len()];
    let mut uc = vec![false; centroid.len()];
    uc[20] = true;
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 256,
        active_columns: 2,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: CentroidCol0::new(2).unwrap(),
            col_j: CentroidCol0::new(25).unwrap(),
            raw_mi_bits: 0.7,
            mi_apc_bits: 0.6,
            distance_angstroms: Some(5.0),
        }],
    };
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 256,
        effective_neff: 256.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    let c_tag_20 = parse("ENLYFQGSGSGSHHHHHHHH");
    let mut trace_a = Vec::with_capacity(80);
    trace_a.extend_from_slice(&core);
    trace_a.extend_from_slice(&c_tag_20);

    // 4. Cropped construct (`trace_a` excised centroid cols 0..20, so partner col 2 is None):
    // Coupled pair (col 2, col 25) must NOT invent wild-type mutations on excised col 2!
    let dms_cropped = table
        .scan_windowed_dms(Some(&trace_a), 1, 16, 8)
        .expect("cropped construct DMS");
    assert!(
        dms_cropped
            .top_double_mutants
            .iter()
            .all(|d| d.construct_pos_i.is_some() && d.construct_pos_j.is_some())
    );
    // Construct pos 1 maps to ultraconserved centroid col 21 -> bit 0 set in locked_columns_hex:
    assert_eq!(dms_cropped.locked_columns_count, 1);
    assert_eq!(dms_cropped.locked_columns_hex, "0x0000000000000001");

    // 5. Cluster-only mode (`base_residues: None`) emits Centroid frame and construct_pos: None:
    let dms_cluster = table
        .scan_windowed_dms(None, 21, 30, 8)
        .expect("cluster-only DMS");
    assert_eq!(dms_cluster.coordinate_frame(), DmsCoordinateFrame::Centroid);
    assert_eq!(
        dms_cluster.target,
        DmsWindowTarget::Centroid {
            span: CentroidColSpan1::from_raw_1based(21, 30).unwrap()
        }
    );
    assert_eq!(
        dms_cluster.centroid_span,
        CentroidColSpan1::from_raw_1based(21, 30)
    );
    assert!(
        dms_cluster
            .top_single_mutants
            .iter()
            .all(|m| m.construct_pos.is_none())
    );
    let cluster_json = serde_json::to_value(&dms_cluster).expect("json");
    assert_eq!(cluster_json["coordinate_frame"], "centroid");
    assert_eq!(
        cluster_json["span"],
        serde_json::json!({"start": 21, "end": 30})
    );
}

#[test]
fn test_flat_csr_3d_contacts_bit_exact_and_strictly_sorted() {
    let empty = HoistedColumn3dContacts::from_ca_coords(&[], 12.0);
    assert_eq!(empty.offsets, vec![0]);
    assert!(empty.neighbors.is_empty());

    let coords: Vec<Option<[f32; 3]>> = (0..64usize)
        .map(|i| {
            if i % 9 == 4 {
                None
            } else {
                #[expect(clippy::cast_precision_loss, reason = "test idx < 64")]
                let t = (i as f32) * 0.45;
                Some([
                    8.0 * t.cos(),
                    8.0 * t.sin(),
                    f32::from(u8::try_from(i % 12).expect("u8")) * 1.1,
                ])
            }
        })
        .collect();
    let cutoff = 12.0f32;
    let csr = HoistedColumn3dContacts::from_ca_coords(&coords, cutoff);
    assert_eq!(csr.offsets.len(), coords.len() + 1);

    // Reference nested adjacency comparison
    let cutoff_sq = cutoff * cutoff;
    for (i, ci_opt) in coords.iter().enumerate() {
        let mut expected = Vec::new();
        if let Some(ci) = *ci_opt {
            for (j, cj_opt) in coords.iter().enumerate() {
                if i.abs_diff(j) < MIN_EPISTASIS_SEQ_SEP {
                    continue;
                }
                if let Some(cj) = *cj_opt {
                    let dx = ci[0] - cj[0];
                    let dy = ci[1] - cj[1];
                    let dz = ci[2] - cj[2];
                    let d2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
                    if d2 <= cutoff_sq {
                        expected.push(u16::try_from(j).expect("j fits in u16"));
                    }
                }
            }
        }
        let s = csr.offsets[i] as usize;
        let e = csr.offsets[i + 1] as usize;
        let actual = &csr.neighbors[s..e];
        assert!(
            actual.windows(2).all(|w| w[0] < w[1]),
            "row {i} neighbors must be strictly sorted ascending"
        );
        assert_eq!(actual, expected.as_slice(), "row {i} contact mismatch");
        for j in 0..coords.len() {
            assert_eq!(
                csr.are_contacting(i, j),
                expected
                    .binary_search(&u16::try_from(j).expect("u16"))
                    .is_ok()
            );
        }
    }
}

fn build_wt_context_test_table() -> HoistedClusterEpistasisTable {
    let cid = ClusterId::new(11).expect("nonzero");
    let centroid = vec![
        Residue::M,
        Residue::A,
        Residue::L,
        Residue::V,
        Residue::K,
        Residue::E,
        Residue::G,
        Residue::S,
        Residue::D,
        Residue::R,
    ];
    let n_cols = centroid.len();
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for r in 0..120 {
        for (c, &aa) in centroid.iter().enumerate() {
            let chosen = if r < 40 && (c == 1 || c == 5) {
                Residue::C
            } else if r < 60 && (c == 2 || c == 8) {
                Residue::F
            } else if r % 5 == 0 && c == 4 {
                Residue::R
            } else {
                aa
            };
            masks[c][chosen.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-1.2f32; 20]; n_cols];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
        dms[c][Residue::C.as_usize()] = -0.35;
        dms[c][Residue::F.as_usize()] = -0.50;
        dms[c][Residue::R.as_usize()] = -0.25;
    }
    let dom = centroid.clone();
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 120,
        effective_neff: 120.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; n_cols],
        dominant_residues: dom,
        epistasis_report: ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 120,
            active_columns: 6,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
}

#[test]
fn test_hoisted_wt_epistasis_context_matches_evaluate_construct_residues_exact() {
    let table = build_wt_context_test_table();

    // WT already differs from centroid at columns 1 (A->C) and 4 (K->R)
    let wt = vec![
        Residue::M,
        Residue::C,
        Residue::L,
        Residue::V,
        Residue::R,
        Residue::E,
        Residue::G,
        Residue::S,
        Residue::D,
        Residue::R,
    ];
    let ctx = table.prepare_wt_epistasis_context(&wt);
    let wt_direct = table.evaluate_construct_residues(&wt);
    assert!((ctx.wt_summary().delta_e_total - wt_direct.delta_e_total).abs() < 1e-5);

    let test_cases: &[&[(usize, Residue)]] = &[
        &[(5, Residue::C)],
        &[(1, Residue::A)], // reversion back to centroid AA
        &[(2, Residue::F), (8, Residue::F)],
        &[(1, Residue::A), (5, Residue::C), (8, Residue::F)],
    ];
    for &muts in test_cases {
        let mut var = wt.clone();
        for &(pos, aa) in muts {
            var[pos] = aa;
        }
        let direct = table.evaluate_construct_residues(&var);
        let hoisted = ctx.evaluate_wt_delta_construct_mutations(&table, muts);
        let exp_indep = direct.delta_e_indep - wt_direct.delta_e_indep;
        let exp_epi = direct.delta_e_epistatic - wt_direct.delta_e_epistatic;
        let exp_tot = direct.delta_e_total - wt_direct.delta_e_total;
        assert!(
            (hoisted.delta_e_indep - exp_indep).abs() < 1e-4,
            "indep mismatch for {muts:?}: got {} vs {exp_indep}",
            hoisted.delta_e_indep
        );
        assert!(
            (hoisted.delta_e_epistatic - exp_epi).abs() < 1e-4,
            "epistatic mismatch for {muts:?}: got {} vs {exp_epi}",
            hoisted.delta_e_epistatic
        );
        assert!(
            (hoisted.delta_e_total - exp_tot).abs() < 1e-4,
            "total mismatch for {muts:?}: got {} vs {exp_tot}",
            hoisted.delta_e_total
        );
    }
}

#[test]
fn test_pvep_v2_apc_csr_roundtrip_depth_gate_and_fail_closed_validation() {
    let cid = ClusterId::new(99).expect("nonzero");
    let centroid = vec![Residue::A; 12];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; 12];
    for r in 0..100 {
        for (c, &aa) in centroid.iter().enumerate() {
            let chosen = if r < 50 && (c == 0 || c == 6) {
                Residue::C
            } else if c == 2 && r % 2 == 0 {
                Residue::D
            } else if c == 9 && r % 3 == 0 {
                Residue::E
            } else {
                aa
            };
            masks[c][chosen.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let dms = vec![[-0.5f32; 20]; 12];
    let uc = vec![false; 12];
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 100,
        active_columns: 2,
        top_couplings: Vec::new(),
    };

    // 1. ApcBackgroundCorrected round-trip preserves effective_neff and apc_coupled_pairs CSR
    let table_deep = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 100,
        effective_neff: 80.0,
        col_residue_masks: masks.clone(),
        dms_delta_e: dms.clone(),
        ultraconserved_flags: uc.clone(),
        dominant_residues: dom.clone(),
        epistasis_report: report.clone(),
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    assert_eq!(
        table_deep.gating_mode,
        EpistasisGatingMode::ApcBackgroundCorrected
    );
    assert!(table_deep.apc_coupled_pairs().is_some());
    assert!(table_deep.are_columns_coupled_3d(0, 6));
    assert!(!table_deep.are_columns_coupled_3d(0, 5));
    assert!(
        table_deep
            .pairwise_site_epistasis(0, Residue::A, Residue::C, 6, Residue::A, Residue::C)
            .abs()
            > 0.01
    );
    let wire = table_deep.encode_wire_bytes();
    assert_eq!(wire[4], WIRE_VERSION_EPISTASIS);
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP v2");
    assert_eq!(decoded, table_deep);

    // 2. Depth gate: effective_neff < 64.0 forces pairwise_site_epistasis == 0.0 identically
    let table_shallow = table_deep.clone().with_effective_neff(63.9);
    assert_eq!(
        table_shallow.pairwise_site_epistasis(0, Residue::A, Residue::C, 6, Residue::A, Residue::C),
        0.0
    );

    // 3. Fail-closed validation: version 1, negative effective_neff, NaN effective_neff, non-zero reserved
    let mut bad_ver = wire.clone();
    bad_ver[4] = 1;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_ver).is_err());

    let mut bad_neff_neg = wire.clone();
    bad_neff_neg[40..44].copy_from_slice(&(-1.0f32).to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_neff_neg).is_err());

    let mut bad_neff_nan = wire.clone();
    bad_neff_nan[40..44].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_neff_nan).is_err());

    let mut bad_reserved = wire.clone();
    bad_reserved[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_reserved).is_err());

    // 4. Fail-closed CSR validation directly
    let bad_csr_oob = HoistedColumn3dContacts {
        offsets: vec![0, 1, 1],
        neighbors: vec![5],
        cutoff_angstroms: 12.0,
    };
    assert!(bad_csr_oob.validate(2).is_err());
    let bad_csr_unsorted = HoistedColumn3dContacts {
        offsets: vec![0, 2, 2, 2, 2],
        neighbors: vec![3, 1],
        cutoff_angstroms: 12.0,
    };
    assert!(bad_csr_unsorted.validate(4).is_err());
    let bad_csr_nonmono = HoistedColumn3dContacts {
        offsets: vec![0, 2, 1],
        neighbors: vec![1],
        cutoff_angstroms: 12.0,
    };
    assert!(bad_csr_nonmono.validate(2).is_err());
}

#[test]
fn test_epistasis_parsers_unescape_literal_whitespace_and_bare_cr() -> anyhow::Result<()> {
    // 1. Escaped whitespace fails closed as empty instead of parsing `T`/`R`.
    for raw in ["   \\n\\t  ", "\\r\\n\\t\\r", "  \\r  "] {
        assert!(extract_construct_residues_clean(raw).is_empty());
        assert!(parse_labeled_construct_sequence(raw, 0).is_err());
        assert!(parse_batch_fasta_constructs(raw).is_err());
    }

    // 2. Escaped `\n` and bare `\r` FASTA headers split cleanly in parse_labeled_construct_sequence.
    let (lbl_n, res_n) = parse_labeled_construct_sequence(">cand1\\nACDEFGHIKLMNPQRSTVWY", 0)?;
    assert_eq!(lbl_n, "cand1");
    assert_eq!(res_n.len(), 20);

    let (lbl_r, res_r) = parse_labeled_construct_sequence(">cand_cr\\rACDEFGHIKLMNPQRSTVWY", 1)?;
    assert_eq!(lbl_r, "cand_cr");
    assert_eq!(res_r.len(), 20);

    // 3. Batch FASTA stream with literal `\n` and `\r\n` parses cleanly across all surfaces.
    let batch = parse_batch_fasta_constructs(">v1\\nACDEFGHIKL\\r\\n>v2\\rMNPQRSTVWY\\t")?;
    assert_eq!(batch, vec!["v1:ACDEFGHIKL", "v2:MNPQRSTVWY"]);
    Ok(())
}

#[test]
fn test_durbin_hmm_column_indel_profile_closed_form_oracle_and_boundaries() {
    let cid = ClusterId::new(77).expect("nonzero");
    // 6 columns: cols 0..3 conserved core (100% occupied), cols 3..5 gappy loop (50% occupied: rows 0..100 present, 100..200 gapped), col 5 conserved (100% occupied)
    let centroid = vec![
        Residue::W,
        Residue::F,
        Residue::Y,
        Residue::G,
        Residue::S,
        Residue::L,
    ];
    let n_rows = 200u16;
    let mut masks = vec![[SampledRowBitmask::default(); 21]; 6];
    for r in 0..usize::from(n_rows) {
        for (c, &aa) in centroid.iter().enumerate() {
            if (c == 3 || c == 4) && r >= 100 {
                continue;
            }
            let emitted = if (c == 3 || c == 4) && r % 2 == 1 {
                Residue::A
            } else {
                aa
            };
            masks[c][emitted.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    // Inject a malformed extra bit above sampled_rows (row 250) to verify valid_rows_mask clamping.
    masks[0][NON_GAP_BITMASK_SLOT].set(250);
    masks[3][NON_GAP_BITMASK_SLOT].set(250);

    let dms = vec![[-1.0f32; 20]; 6];
    let uc = vec![true, true, true, false, false, true];
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: u32::from(n_rows),
        active_columns: 6,
        top_couplings: Vec::new(),
    };

    // 1. Deep table (Neff = 100.0 => s_eff = 100 / 200 = 0.5)
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: n_rows,
        effective_neff: 100.0,
        col_residue_masks: masks.clone(),
        dms_delta_e: dms.clone(),
        ultraconserved_flags: uc.clone(),
        dominant_residues: dom.clone(),
        epistasis_report: report.clone(),
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });

    let profs = table.column_indel_profiles();
    assert_eq!(profs.len(), 6);

    // Closed-form check at col 0: n_M=200, s_eff=0.5 => eff_M=100, eff_N=100
    let exp_occ0: f32 = (100.0 + 0.95) / 101.0;
    assert!((profs[0].match_occupancy - exp_occ0).abs() < 1e-5);
    let exp_a_mm0: f32 = (100.0 + 9.5) / 110.0;
    let exp_open0 = ((1.0 - exp_a_mm0) / exp_a_mm0).log2().min(0.0);
    assert!((profs[0].del_open_bits - exp_open0).abs() < 1e-5);

    // Closed-form check at col 3 (transition from core col 2 [200] -> gappy col 3 [100]):
    // c_MM = 100, c_MD = 100, eff_c_MM = 50, eff_c_MD = 50, eff_prev_M = 100
    let exp_a_mm3: f32 = (50.0 + 9.5) / 110.0;
    let exp_a_md3: f32 = (50.0 + 0.5) / 110.0;
    let exp_open3 = (exp_a_md3 / exp_a_mm3).log2().min(0.0);
    assert!((profs[3].del_open_bits - exp_open3).abs() < 1e-5);
    assert!((profs[3].junction_co_occ - 0.5).abs() < 1e-5);

    // Closed-form check at col 4 (gappy col 3 [100] -> gappy col 4 [100]):
    // c_DD = 100, c_DM = 0, prev_n_D = 100 => a_DD = (50 + 6.5) / (50 + 10)
    let exp_a_mm4: f32 = (50.0 + 9.5) / 60.0;
    let exp_a_dd4: f32 = (50.0 + 6.5) / 60.0;
    let exp_ext4 = (exp_a_dd4 / exp_a_mm4).log2().min(0.0);
    assert!((profs[4].del_extend_bits - exp_ext4).abs() < 1e-5);
    assert!(
        profs[1].match_info_bits > profs[3].match_info_bits,
        "conserved core F col must have higher relative entropy than polymorphic G/A loop col"
    );

    // 2. PVEP v2 round-trip reconstructs col_indel_profile bit-identically
    let wire = table.encode_wire_bytes();
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP");
    assert_eq!(decoded, table);

    // 3. Clone cluster (Neff = 1.0) scales down raw count inflation vs deep cluster (Neff = 100.0)
    let clone_tbl = table.clone().with_effective_neff(1.0);
    assert!(
        clone_tbl.column_indel_profiles()[1].del_open_bits
            > table.column_indel_profiles()[1].del_open_bits,
        "Neff=1 clone table must have milder gap-open penalty than Neff=100 deep table"
    );

    // 4. Degenerate sampled_rows == 0 & NaN/negative effective_neff fall back cleanly to finite priors
    let empty_tbl = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 0,
        effective_neff: f32::NAN,
        col_residue_masks: vec![[SampledRowBitmask::default(); 21]; 6],
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    for p in empty_tbl.column_indel_profiles() {
        assert!((p.match_occupancy - HMM_OCC_PRIOR_MATCH).abs() < 1e-6);
        assert!(p.del_open_bits.is_finite() && p.del_open_bits <= 0.0);
        assert!(p.del_extend_bits.is_finite() && p.del_extend_bits <= 0.0);
        assert!(p.del_close_bits.is_finite() && p.del_close_bits <= 0.0);
        assert!(p.match_info_bits.is_finite() && p.match_info_bits >= 0.0);
    }
}

fn build_core_and_loop_hmm_fixture() -> (HoistedClusterEpistasisTable, Vec<Residue>, &'static str) {
    let cid = ClusterId::new(88).expect("nonzero");
    let wt_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let centroid: Vec<Residue> = wt_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let n_cols = centroid.len();
    let n_rows = 200u16;
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for r in 0..usize::from(n_rows) {
        for (c, &aa) in centroid.iter().enumerate() {
            if (20..26).contains(&c) && r >= 100 {
                continue;
            }
            let emitted = if (20..26).contains(&c) {
                Residue::ALL[(r + c) % 10]
            } else {
                aa
            };
            masks[c][emitted.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-1.5f32; 20]; n_cols];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: n_rows,
        effective_neff: 120.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; n_cols],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: u32::from(n_rows),
            active_columns: 6,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    (table, centroid, wt_str)
}

#[test]
fn test_durbin_hmm_deletions_affine_dampening_and_truncations() {
    let (table, centroid, wt_str) = build_core_and_loop_hmm_fixture();

    let mut sub_only = centroid.clone();
    sub_only[5] = Residue::A;
    let fit_sub = table.evaluate_construct_residues(&sub_only);
    assert_eq!(fit_sub.mutated_positions, 1);
    assert!((fit_sub.delta_e_indep - (-1.5)).abs() < 1e-6);

    let mut del_core = centroid.clone();
    del_core.remove(10);
    let mut del_loop = centroid.clone();
    del_loop.remove(22);
    let fit_del_core = table.evaluate_construct_residues(&del_core);
    let fit_del_loop = table.evaluate_construct_residues(&del_loop);
    assert!(fit_del_core.delta_e_indep < fit_del_loop.delta_e_indep);
    assert!(fit_del_loop.delta_e_indep < 0.0);

    let mut del_loop_3_contig = centroid.clone();
    del_loop_3_contig.drain(21..24);
    let fit_contig = table.evaluate_construct_residues(&del_loop_3_contig);
    assert!(fit_contig.delta_e_indep < fit_del_loop.delta_e_indep);
    assert!(fit_contig.delta_e_indep > 3.0 * fit_del_loop.delta_e_indep);

    for (name, seq) in [
        ("N", &centroid[..25]),
        ("MID", &centroid[12..37]),
        ("C", &centroid[25..]),
    ] {
        let fit_t = table.evaluate_construct_residues(seq);
        assert!(
            fit_t.delta_e_total < -20.0,
            "truncation {name} must incur strong negative penalty, got {}",
            fit_t.delta_e_total
        );
        assert_eq!(
            fit_t.effect_class,
            Some(MutationalEffectClass::Destabilizing)
        );
    }

    let unaligned_cols = vec![None; centroid.len()];
    let fit_unaligned = table.evaluate_preprojected_construct(&unaligned_cols);
    assert!(fit_unaligned.delta_e_indep < -50.0);
    assert_eq!(
        fit_unaligned.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );

    let batch = vec![
        format!("wt:{wt_str}"),
        format!(
            "del_core:{}",
            del_core.iter().map(|r| r.to_char()).collect::<String>()
        ),
    ];
    let lb = table.evaluate_construct_batch(&batch).expect("batch");
    assert_eq!(lb[0].construct_label, "wt");
    assert!(lb[1].top_defect.starts_with("DEL "));
}

#[test]
fn test_durbin_hmm_internal_insertions_monotonicity_and_terminal_tag_exemption() {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let (table, centroid, wt_str) = build_core_and_loop_hmm_fixture();
    let make_ins = |pos: usize, ins: &str| -> Vec<Residue> {
        let mut s = centroid[..pos].to_vec();
        s.extend_from_slice(&parse(ins));
        s.extend_from_slice(&centroid[pos..]);
        s
    };

    let ins_loop_1 = table.evaluate_construct_residues(&make_ins(23, "G"));
    let ins_loop_2 = table.evaluate_construct_residues(&make_ins(23, "GG"));
    let ins_loop_4 = table.evaluate_construct_residues(&make_ins(23, "GGGG"));
    let ins_core_1 = table.evaluate_construct_residues(&make_ins(10, "G"));
    assert!(ins_loop_1.delta_e_indep < -1.0);
    assert!(ins_loop_2.delta_e_indep < ins_loop_1.delta_e_indep);
    assert!(ins_loop_4.delta_e_indep < ins_loop_2.delta_e_indep);
    assert!(ins_core_1.delta_e_indep < ins_loop_1.delta_e_indep);

    let mut tagged = parse("MGSSHHHHHHENLYFQG");
    tagged.extend_from_slice(&centroid);
    tagged.extend_from_slice(&parse("WSHPQFEK"));
    let fit_tagged = table.evaluate_construct_residues(&tagged);
    assert_eq!(fit_tagged.mutated_positions, 0);
    assert_eq!(fit_tagged.delta_e_indep, 0.0);

    let batch = vec![
        format!("wt:{wt_str}"),
        format!(
            "ins_core:{}",
            make_ins(10, "GG")
                .iter()
                .map(|r| r.to_char())
                .collect::<String>()
        ),
    ];
    let lb = table.evaluate_construct_batch(&batch).expect("batch");
    assert_eq!(lb[0].construct_label, "wt");
    assert!(lb[1].top_defect.starts_with("INS "));
}

#[test]
fn test_hoisted_wt_epistasis_context_internal_insertion_parity_and_512_fallback() {
    let cid = ClusterId::new(91).expect("nonzero");
    // 520-aa centroid so we can trigger the `> MAX_CONSTRUCT_MUTATED_SITES` (512) fallback cleanly.
    let motif = [
        Residue::M,
        Residue::K,
        Residue::T,
        Residue::A,
        Residue::Y,
        Residue::I,
        Residue::Q,
        Residue::R,
        Residue::F,
        Residue::V,
    ];
    let centroid: Vec<Residue> = motif.iter().copied().cycle().take(520).collect();
    let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
    for r in 0..100 {
        for (c, &aa) in centroid.iter().enumerate() {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-0.8f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
        dms[c][Residue::C.as_usize()] = -0.5;
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 100,
        effective_neff: 80.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; centroid.len()],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 100,
            active_columns: 0,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });

    // WT has a 2-aa internal insertion after col 12 and 1 point substitution at col 4
    let mut wt = centroid[..12].to_vec();
    wt.push(Residue::G);
    wt.push(Residue::S);
    wt.extend_from_slice(&centroid[12..]);
    wt[4] = Residue::C;

    let ctx = table.prepare_wt_epistasis_context(&wt);
    let wt_direct = table.evaluate_construct_residues(&wt);
    assert!((ctx.wt_summary().delta_e_indep - wt_direct.delta_e_indep).abs() < 1e-5);
    assert!((ctx.wt_summary().delta_e_total - wt_direct.delta_e_total).abs() < 1e-5);
    assert!(
        wt_direct.delta_e_indep < -2.0,
        "WT internal insertion must incur negative HMM penalty"
    );

    // 1. Fast path single mutation relative to inserted WT
    let mut var_single = wt.clone();
    var_single[20] = Residue::C;
    let direct_single = table.evaluate_construct_residues(&var_single);
    let hoisted_single = ctx.evaluate_wt_delta_construct_mutations(&table, &[(20, Residue::C)]);
    assert!(
        (hoisted_single.delta_e_indep - (direct_single.delta_e_indep - wt_direct.delta_e_indep))
            .abs()
            < 1e-4
    );

    // 2. Fallback path (> MAX_CONSTRUCT_MUTATED_SITES = 512): WT's internal insertion must cancel identically!
    let mut big_muts = Vec::with_capacity(515);
    for (pos, &aa) in wt.iter().enumerate().skip(14) {
        if aa != Residue::C {
            big_muts.push((pos, Residue::C));
        }
    }
    for (pos, &aa) in wt.iter().enumerate().take(12) {
        if aa != Residue::C {
            big_muts.push((pos, Residue::C));
        }
    }
    assert!(big_muts.len() > MAX_CONSTRUCT_MUTATED_SITES);
    let hoisted_big = ctx.evaluate_wt_delta_construct_mutations(&table, &big_muts);
    // Every mutated position is a substitution with delta_e = -0.5 -> sum must equal -(mapped * 0.5),
    // proving WT's internal insertion penalty (>2.0 bits) cancels identically in the 512-site fallback.
    let expected_big = -0.5f32 * f32::from(hoisted_big.mapped_mutations);
    assert!(
        (hoisted_big.delta_e_indep - expected_big).abs() < 1e-4,
        "512-site fallback must preserve WT insertion cancellation: got {} vs expected {expected_big}",
        hoisted_big.delta_e_indep
    );
}

#[test]
fn test_inv_perf_apc_1_deferred_init_and_bidirectional_bijection() {
    let cid = ClusterId::new(109).expect("nonzero");
    let n_cols = 12usize;
    let centroid = vec![Residue::A; n_cols];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for r in 0..100 {
        for (c, &aa) in centroid.iter().enumerate() {
            let chosen = if r < 50 && (c == 0 || c == 6) {
                Residue::C
            } else if c == 2 && r % 2 == 0 {
                Residue::D
            } else if c == 9 && r % 3 == 0 {
                Residue::E
            } else {
                aa
            };
            masks[c][chosen.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let dms = vec![[-0.5f32; 20]; n_cols];
    let uc = vec![false; n_cols];
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 100,
        active_columns: 2,
        top_couplings: Vec::new(),
    };

    // 1. Deferred init starts Uncomputed, materializes on ensure_apc_background_computed()
    let mut deferred = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 100,
        effective_neff: 80.0,
        col_residue_masks: masks.clone(),
        dms_delta_e: dms.clone(),
        ultraconserved_flags: uc.clone(),
        dominant_residues: centroid.clone(),
        epistasis_report: report.clone(),
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    });
    assert_eq!(deferred.apc_background(), &ApcBackgroundState::Uncomputed);
    // Encoding an unfinalized deep ApcBackgroundCorrected table materializes on-the-fly for WASM
    let unfinalized_wire = deferred.encode_wire_bytes();
    let decoded_from_unfinalized =
        HoistedClusterEpistasisTable::decode_wire_bytes(&unfinalized_wire).expect("valid PVEP");
    deferred.ensure_apc_background_computed();
    assert!(matches!(
        deferred.apc_background(),
        ApcBackgroundState::Computed { .. }
    ));
    assert_eq!(decoded_from_unfinalized, deferred);

    // 2. Contact3dGated clears APC state; transitioning back via with_contacts_3d(None) or empty CSR
    // immediately materializes exact APC background (Rust/WASM parity).
    let mut coords: Vec<Option<[f32; 3]>> = vec![Some([50.0, 0.0, 0.0]); n_cols];
    coords[0] = Some([0.0, 0.0, 0.0]);
    coords[6] = Some([5.0, 0.0, 0.0]);
    let contacts = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
    let gated = deferred.clone().with_contacts_3d(Some(contacts));
    assert_eq!(gated.gating_mode, EpistasisGatingMode::Contact3dGated);
    assert_eq!(gated.apc_background(), &ApcBackgroundState::Uncomputed);
    let gated_wire = gated.encode_wire_bytes();
    let gated_decoded =
        HoistedClusterEpistasisTable::decode_wire_bytes(&gated_wire).expect("valid 3D PVEP");
    assert_eq!(gated_decoded, gated);

    let back_none = gated.clone().with_contacts_3d(None);
    assert_eq!(
        back_none.gating_mode,
        EpistasisGatingMode::ApcBackgroundCorrected
    );
    assert_eq!(back_none, deferred);
    assert!(back_none.are_columns_coupled_3d(0, 6));

    let empty_csr = HoistedColumn3dContacts::from_ca_coords(&[None; 12], 12.0);
    let back_empty = gated.with_contacts_3d(Some(empty_csr));
    assert_eq!(
        back_empty.gating_mode,
        EpistasisGatingMode::ApcBackgroundCorrected
    );
    assert!(matches!(
        back_empty.apc_background(),
        ApcBackgroundState::Computed { .. }
    ));
    assert!(back_empty.are_columns_coupled_3d(0, 6));

    // 3. Shallow (< 64.0) skips APC MI, round-trips cleanly, and raising Neff >= 64.0 materializes it.
    let shallow = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 100,
        effective_neff: 30.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: centroid,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    assert_eq!(shallow.apc_background(), &ApcBackgroundState::Uncomputed);
    let shallow_wire = shallow.encode_wire_bytes();
    let shallow_decoded =
        HoistedClusterEpistasisTable::decode_wire_bytes(&shallow_wire).expect("valid shallow PVEP");
    assert_eq!(shallow_decoded, shallow);

    let promoted = shallow.with_effective_neff(80.0);
    assert_eq!(promoted, deferred);
}
