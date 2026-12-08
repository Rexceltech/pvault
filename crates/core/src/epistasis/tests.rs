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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::ZERO),
            col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(4).unwrap()),
            raw_mi_bits: 0.42,
            mi_apc_bits: 0.31,
            potts_frob_apc: None,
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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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

    // 2. Under INV-S3A-1 (retired additive pairwise PMI), Contact3dGated records 3D contacts cleanly
    // while construct fitness ΔE keeps delta_e_epistatic == 0.0 and delta_e_total == delta_e_indep.
    coords[10] = Some([6.0, 0.0, 0.0]);
    let contacts_near = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
    let table_near = table_far.with_contacts_3d(Some(contacts_near));
    assert!(table_near.are_columns_coupled_3d(0, 10));
    let fit_near = table_near.evaluate_construct_residues(&double_mut);
    assert_eq!(fit_near.delta_e_epistatic.to_bits(), 0.0f32.to_bits());
    assert_eq!(
        fit_near.delta_e_total.to_bits(),
        fit_near.delta_e_indep.to_bits()
    );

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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(2).unwrap()),
            col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(25).unwrap()),
            raw_mi_bits: 0.7,
            mi_apc_bits: 0.6,
            potts_frob_apc: None,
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
    assert!(dms_beyond.top_single_mutants.iter().all(|m| {
        m.construct_pos.map(ConstructPos1::get) == m.centroid_col.map(|c| c.get() + 28)
    }));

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
    assert!(dms_tag_only.locked_positions.is_empty());
    assert_eq!(dms_tag_only.unaligned_positions.len(), 20);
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

fn build_cropped_dms_test_table(core: &[Residue]) -> HoistedClusterEpistasisTable {
    let n_leader: Vec<Residue> = "MKVLVAGFLIVSTALGQPNR"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let cid = ClusterId::new(11).expect("nonzero");
    let mut centroid = Vec::with_capacity(n_leader.len() + core.len());
    centroid.extend_from_slice(&n_leader);
    centroid.extend_from_slice(core);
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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![ColumnEpistasisCoupling {
            col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(2).unwrap()),
            col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(25).unwrap()),
            raw_mi_bits: 0.7,
            mi_apc_bits: 0.6,
            potts_frob_apc: None,
            distance_angstroms: Some(5.0),
        }],
    };
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 256,
        effective_neff: 256.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
}

#[test]
fn test_cropped_construct_dms_excludes_excised_couplings_and_cluster_only_frame() {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let motif = parse("ACDEFGHIKLMNPQRSTVWY");
    let mut core = Vec::with_capacity(60);
    for _ in 0..3 {
        core.extend_from_slice(&motif);
    }
    let table = build_cropped_dms_test_table(&core);
    let c_tag_20 = parse("ENLYFQGSGSGSHHHHHHHH");
    let mut trace_a = Vec::with_capacity(80);
    trace_a.extend_from_slice(&core);
    trace_a.extend_from_slice(&c_tag_20);

    // 4. Cropped construct (`trace_a` excised centroid cols 0..20, so partner col 2 is None):
    // Coupled pair (col 2, col 25) must NOT invent wild-type mutations on excised col 2!
    let dms_cropped = table
        .scan_windowed_dms(Some(&trace_a), 1, 16, 8)
        .expect("cropped construct DMS");
    assert_eq!(dms_cropped.locked_columns_count, 1);
    assert_eq!(dms_cropped.locked_positions, vec![1]);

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
            coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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
    let (a, c) = (Residue::A, Residue::C);
    assert!(table_deep.apc_coupled_pairs().is_some());
    assert!(table_deep.are_columns_coupled_3d(0, 6) && !table_deep.are_columns_coupled_3d(0, 5));
    assert!(table_deep.double_mutant_cycle_synergy(0, a, c, 6, a, c) > 0.01);
    let wire = table_deep.encode_wire_bytes();
    assert_eq!(wire[4], WIRE_VERSION_EPISTASIS);
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP v2");
    assert_eq!(decoded, table_deep);

    // 2. Depth gate: effective_neff < 64.0 forces double_mutant_cycle_synergy == 0.0 identically
    let table_shallow = table_deep.clone().with_effective_neff(63.9);
    assert_eq!(
        table_shallow.double_mutant_cycle_synergy(0, a, c, 6, a, c),
        0.0
    );

    // 3. Fail-closed validation: version 2..=4, negative effective_neff, NaN effective_neff, invalid potts_regime / n_potts_cols / reserved bytes
    for bad_v in [2u8, 3u8, 4u8] {
        let mut bad_ver = wire.clone();
        bad_ver[4] = bad_v;
        assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_ver).is_err());
    }

    let mut bad_neff_neg = wire.clone();
    bad_neff_neg[40..44].copy_from_slice(&(-1.0f32).to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_neff_neg).is_err());

    let mut bad_neff_nan = wire.clone();
    bad_neff_nan[40..44].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_neff_nan).is_err());

    let mut bad_potts_regime = wire.clone();
    bad_potts_regime[48] = 0;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_potts_regime).is_err());

    let mut bad_n_potts_cols = wire.clone();
    bad_n_potts_cols[44..46].copy_from_slice(&2u16.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_n_potts_cols).is_err());

    let mut bad_reserved = wire.clone();
    bad_reserved[49] = 1;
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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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
            coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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
            Some(MutationalEffectClass::EvolutionarilyIntolerant)
        );
    }

    let unaligned_cols = vec![None; centroid.len()];
    let fit_unaligned = table.evaluate_preprojected_construct(&unaligned_cols);
    assert!(fit_unaligned.delta_e_indep < -50.0);
    assert_eq!(
        fit_unaligned.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );

    let batch = vec![
        format!("wt:{wt_str}"),
        format!(
            "del_core:{}",
            del_core.iter().map(|r| r.to_char()).collect::<String>()
        ),
    ];
    let lb = table
        .evaluate_construct_batch(&batch)
        .expect("batch")
        .entries;
    assert_eq!(lb[0].construct_label, "wt");
    assert!(
        lb[1]
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("del"))
    );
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
    let lb = table
        .evaluate_construct_batch(&batch)
        .expect("batch")
        .entries;
    assert_eq!(lb[0].construct_label, "wt");
    assert!(
        lb[1]
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("INS "))
    );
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
            coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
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

use crate::test_helpers::parse_seq as parse_test_aa;

fn build_contact_gated_table_from_rows(
    centroid: &[Residue],
    rows: &[Vec<Residue>],
    contact_pairs: &[(u16, u16)],
    dms_override: Option<Vec<[f32; 20]>>,
) -> HoistedClusterEpistasisTable {
    let m = centroid.len();
    let n = rows.len();
    let mut masks = vec![[SampledRowBitmask::default(); 21]; m];
    for (r, row) in rows.iter().enumerate() {
        for (c, &aa) in row.iter().enumerate().take(m) {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let dms = dms_override.unwrap_or_else(|| {
        let mut d = vec![[-1.5f32; 20]; m];
        for (c, &aa) in centroid.iter().enumerate() {
            d[c][aa.as_usize()] = 0.0;
        }
        d
    });
    let report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(101).expect("cid"),
        evaluated_seqs: u32::try_from(n).expect("n u32"),
        active_columns: u16::try_from(m).expect("m u16"),
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings: Vec::new(),
    };
    let contacts = HoistedColumn3dContacts::from_symmetric_pairs(m, contact_pairs, 12.0);
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.to_vec(),
        sampled_rows: u16::try_from(n).expect("n u16"),
        effective_neff: 100.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; m],
        dominant_residues: centroid.to_vec(),
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_contacts_3d(Some(contacts))
}

#[test]
fn test_wave3a_mutant_background_zero_marginal_support_and_mi_apc_gate() {
    // 100-row MSA where col 2 is strictly conserved S (like TEM-1 S70) and col 7 is conserved C
    // with 10% rare A polymorphism, while cols 2 and 7 are in 3D contact (<= 12 A) but uncoupled (MI_APC = 0).
    let centroid = parse_test_aa("MKSDFGHCKLMNPQRSTVWY");
    let mut rows = Vec::with_capacity(100);
    for r in 0..100 {
        let mut row = centroid.clone();
        if r < 10 {
            row[7] = Residue::A;
        }
        if r % 2 == 0 {
            row[12] = Residue::E;
        }
        if r % 3 == 0 {
            row[16] = Residue::K;
        }
        rows.push(row);
    }
    let mut dms = vec![[-2.0f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[2][Residue::A.as_usize()] = -6.5;
    dms[7][Residue::A.as_usize()] = -3.0;
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[(2, 7)], Some(dms));

    // Unseen mutant background S3A (`c_wt_a('A' at col 2) == 0`): MUST return 0.0!
    assert_eq!(
        table.double_mutant_cycle_synergy(2, Residue::A, Residue::S, 7, Residue::C, Residue::A),
        0.0
    );
    assert_eq!(
        table.double_mutant_cycle_synergy(7, Residue::C, Residue::A, 2, Residue::S, Residue::A),
        0.0
    );

    // Mutant construct `S3A` scanned in DMS window 1..=10:
    // 1. No single mutant at contacting col 7 may inherit a fabricated -0.625 penalty from unseen S3A.
    // 2. No double mutant may claim positive synergy on uncoupled (mi_apc_bits == 0.0) contact pair (2, 7).
    let mut dead_construct = centroid.clone();
    dead_construct[2] = Residue::A;
    let dms_rep = table
        .scan_windowed_dms(Some(&dead_construct), 1, 10, 16)
        .expect("mutant-background DMS");
    assert!(
        dms_rep
            .top_single_mutants
            .iter()
            .all(|m| m.delta_e_epistatic.unwrap_or(0.0).abs() < 1e-6),
        "Unseen mutant background S3A must not fabricate single-mutant epistatic penalties: {:?}",
        dms_rep.top_single_mutants
    );
}

#[test]
fn test_wave3a_epistasis_counterexample_depleted_incompatible_double() {
    let centroid = parse_test_aa("MAACDEFGHIKLMNPQRSTV");
    let mut rows_ce = Vec::with_capacity(100);
    for r in 0..100 {
        let mut row = centroid.clone();
        if r < 50 {
            row[1] = Residue::A;
            row[6] = Residue::A;
        } else if r < 75 {
            row[1] = Residue::C;
            row[6] = Residue::E;
        } else {
            row[1] = Residue::E;
            row[6] = Residue::D;
        }
        if r % 2 == 0 {
            row[11] = Residue::K;
        }
        if r % 3 == 0 {
            row[15] = Residue::Q;
        }
        rows_ce.push(row);
    }
    let table_ce = build_contact_gated_table_from_rows(&centroid, &rows_ce, &[(1, 6)], None);
    let clash_cd =
        table_ce.double_mutant_cycle_synergy(1, Residue::A, Residue::C, 6, Residue::A, Residue::D);
    let coevolved_ce =
        table_ce.double_mutant_cycle_synergy(1, Residue::A, Residue::C, 6, Residue::A, Residue::E);
    assert_eq!(clash_cd, 0.0);
    assert!(coevolved_ce > 0.1, "got {coevolved_ce}");
    let coevolved_ec =
        table_ce.double_mutant_cycle_synergy(6, Residue::A, Residue::E, 1, Residue::A, Residue::C);
    assert!((coevolved_ce - coevolved_ec).abs() < 1e-6);

    let mut rows_noisy = rows_ce;
    rows_noisy[99][1] = Residue::C;
    rows_noisy[99][6] = Residue::D;
    let table_noisy = build_contact_gated_table_from_rows(&centroid, &rows_noisy, &[(1, 6)], None);
    assert_eq!(
        table_noisy.double_mutant_cycle_synergy(
            1,
            Residue::A,
            Residue::C,
            6,
            Residue::A,
            Residue::D
        ),
        0.0
    );
}

#[test]
fn test_wave3a_epistasis_directionality_and_c0_continuity() {
    let centroid = parse_test_aa("MAACDEFGHIKLMNPQRSTV");
    let build_cont_table = |c_ab: usize| -> HoistedClusterEpistasisTable {
        let mut rows = Vec::with_capacity(100);
        for r in 0..100 {
            let mut row = centroid.clone();
            let (a, b) = if r < c_ab {
                (Residue::A, Residue::K)
            } else if r < 50 {
                (Residue::A, Residue::D)
            } else if r < 50 + (50 - c_ab) {
                (Residue::C, Residue::K)
            } else if r < 80 {
                (Residue::C, Residue::D)
            } else {
                (Residue::E, Residue::E)
            };
            row[1] = a;
            row[6] = b;
            rows.push(row);
        }
        build_contact_gated_table_from_rows(&centroid, &rows, &[(1, 6)], None)
    };
    let s24 = build_cont_table(24).double_mutant_cycle_synergy(
        1,
        Residue::C,
        Residue::A,
        6,
        Residue::D,
        Residue::K,
    );
    let s25 = build_cont_table(25).double_mutant_cycle_synergy(
        1,
        Residue::C,
        Residue::A,
        6,
        Residue::D,
        Residue::K,
    );
    let s45 = build_cont_table(45).double_mutant_cycle_synergy(
        1,
        Residue::C,
        Residue::A,
        6,
        Residue::D,
        Residue::K,
    );
    assert!((s25 - s24).abs() < 0.05, "s24={s24}, s25={s25}");
    assert!(s45 > 0.30, "s45={s45}");
}

fn build_leader_offset_core_fixture() -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<Residue>)
{
    let n_leader = parse_test_aa("MKVLVAGFLIVSTALGQPNR");
    let core = parse_test_aa("HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD");
    let mut centroid = n_leader;
    centroid.extend_from_slice(&core);
    let rows = vec![centroid.clone(); 80];
    let mut dms = vec![[-1.0f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[20 + 27][Residue::A.as_usize()] = -5.5;
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], Some(dms));
    (table, centroid, core)
}

#[test]
fn test_wave3a_format_primary_edit_construct_coords_and_cassette_offset() {
    let (table, centroid, core) = build_leader_offset_core_fixture();
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let env = table.aligned_centroid_envelope(&core);

    let mut bare_mut = core.clone();
    assert_eq!(bare_mut[27], Residue::S);
    bare_mut[27] = Residue::A;
    let lb_bare = table
        .evaluate_construct_batch_with_options(
            &[
                format!("wt:{}", to_str(&core)),
                format!("s28a:{}", to_str(&bare_mut)),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&core),
                reference_envelope: env,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("bare batch");
    let bare_row = lb_bare
        .entries
        .iter()
        .find(|e| e.construct_label == "s28a")
        .expect("s28a");
    assert!(
        bare_row
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("S28A "))
    );

    let mut tagged_mut = parse_test_aa("MHHHHHHENLYFQS");
    tagged_mut.extend_from_slice(&bare_mut);
    let lb_tagged = table
        .evaluate_construct_batch_with_options(
            &[
                format!("wt:{}", to_str(&core)),
                format!("tagged_s42a:{}", to_str(&tagged_mut)),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&core),
                reference_envelope: env,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("tagged batch");
    let tagged_row = lb_tagged
        .entries
        .iter()
        .find(|e| e.construct_label == "tagged_s42a")
        .expect("tagged");
    assert!(
        tagged_row
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("S42A "))
    );

    let mut preproj = vec![None; centroid.len()];
    for (i, &aa) in bare_mut.iter().enumerate() {
        preproj[20 + i] = Some(aa);
    }
    let scan = table.collect_mutated_sites_with_insertions(&preproj, &[]);
    let edit = super::parsers::PrimaryEditCandidate::from_projected_scan(
        &scan.sites,
        scan.worst_single,
        scan.best_positive_single,
        None,
    )
    .expect("primary edit")
    .render();
    assert!(edit.starts_with("S48A "));
}

#[test]
fn test_wave3a_format_primary_edit_construct_frame_indels() {
    let (table, _, core) = build_leader_offset_core_fixture();
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let env = table.aligned_centroid_envelope(&core);

    let mut ins_core = core[..10].to_vec();
    ins_core.extend_from_slice(&parse_test_aa("GG"));
    ins_core.extend_from_slice(&core[10..]);
    let mut del_core = core.clone();
    del_core.remove(10);
    let lb_indels = table
        .evaluate_construct_batch_with_options(
            &[
                format!("wt:{}", to_str(&core)),
                format!("ins10:{}", to_str(&ins_core)),
                format!("del10:{}", to_str(&del_core)),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&core),
                reference_envelope: env,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("indel batch");
    let ins_row = lb_indels
        .entries
        .iter()
        .find(|e| e.construct_label == "ins10")
        .expect("ins");
    assert!(
        ins_row
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("INS 10+2 ("))
    );
    assert_eq!(ins_row.mutated_sites, 2);
    let del_row = lb_indels
        .entries
        .iter()
        .find(|e| e.construct_label == "del10")
        .expect("del");
    assert!(
        del_row
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("del11 (-1aa, "))
    );
    assert_eq!(del_row.mutated_sites, 1);
}

fn build_tem1_batch_fixture() -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<Residue>) {
    let wt = parse_test_aa(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPVAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW",
    );
    let gfp = parse_test_aa(
        "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
    );
    let rows = vec![wt.clone(); 80];
    let mut dms = vec![[-1.2f32; 20]; wt.len()];
    for (c, &aa) in wt.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[5][Residue::I.as_usize()] = 4.0;
    let table = build_contact_gated_table_from_rows(&wt, &rows, &[], Some(dms));
    (table, wt, gfp)
}

fn make_divergent_ortholog(wt: &[Residue], stride: usize, offset: usize) -> Vec<Residue> {
    let mut s = wt.to_vec();
    for (i, aa) in s.iter_mut().enumerate() {
        if i % stride == offset {
            *aa = if *aa == Residue::A {
                Residue::L
            } else {
                Residue::A
            };
        }
    }
    s
}

#[test]
fn test_wave3a_two_mode_batch_ranking_auto_and_outliers() {
    let (table, wt, gfp) = build_tem1_batch_fixture();
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let mut mut1 = wt.clone();
    mut1[10] = Residue::W;
    let mut mut2 = wt.clone();
    mut2[10] = Residue::W;
    mut2[20] = Residue::W;

    let lb_m1 = table
        .evaluate_construct_batch(&[
            format!("wt:{}", to_str(&wt)),
            format!("gfp_outlier:{}", to_str(&gfp)),
            format!("mut1:{}", to_str(&mut1)),
            format!("mut2:{}", to_str(&mut2)),
        ])
        .expect("mode 1");
    assert_eq!(lb_m1.entries.len(), 4);
    assert_eq!(lb_m1.meta.ranking_mode, BatchRankingMode::ParentAnchored);
    assert_eq!(
        lb_m1.entries[0].effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(
        lb_m1.entries[2].effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    assert_eq!(
        lb_m1.entries[3].status,
        BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier)
    );
    assert_eq!(lb_m1.entries[3].effect_class, None);
    assert_eq!(lb_m1.entries[3].primary_edit, None);

    let lb_m2 = table
        .evaluate_construct_batch(&[
            format!("ortho_a:{}", to_str(&make_divergent_ortholog(&wt, 4, 0))),
            format!("ortho_b:{}", to_str(&make_divergent_ortholog(&wt, 3, 1))),
            format!("ortho_c:{}", to_str(&make_divergent_ortholog(&wt, 5, 2))),
            format!("gfp:{}", to_str(&gfp)),
        ])
        .expect("mode 2");
    assert_eq!(lb_m2.meta.ranking_mode, BatchRankingMode::DivergentOrtholog);
    assert!(lb_m2.entries.iter().all(|e| e.effect_class.is_none()));
    assert!(lb_m2.entries[1].composite_score.expect("m2[1]").abs() < 1e-5);
    assert!(
        lb_m2.entries[0].composite_score.expect("m2[0]") > 0.0
            && lb_m2.entries[2].composite_score.expect("m2[2]") < 0.0
    );
    assert!(lb_m2.entries[3].status.is_outlier());

    let lb_first_out = table
        .evaluate_construct_batch(&[
            format!("gfp_first:{}", to_str(&gfp)),
            format!("wt:{}", to_str(&wt)),
            format!("mut1:{}", to_str(&mut1)),
        ])
        .expect("first-is-outlier");
    assert_eq!(
        lb_first_out.meta.ranking_mode,
        BatchRankingMode::DivergentOrtholog
    );
    assert!(lb_first_out.entries[2].status.is_outlier());
}

#[test]
fn test_wave3a_batch_contextual_parent_and_envelope_gate() {
    let (table, wt, gfp) = build_tem1_batch_fixture();
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };

    let lb_ctx_div = table
        .evaluate_construct_batch_with_options(
            &[
                format!("ortho_a:{}", to_str(&make_divergent_ortholog(&wt, 4, 0))),
                format!("ortho_b:{}", to_str(&make_divergent_ortholog(&wt, 3, 1))),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&wt),
                reference_envelope: table.aligned_centroid_envelope(&wt),
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("contextual divergent fallback");
    assert_eq!(
        lb_ctx_div.meta.ranking_mode,
        BatchRankingMode::DivergentOrtholog
    );
    assert!(lb_ctx_div.entries.iter().all(|e| e.effect_class.is_none()));

    let mut tagged_wt = parse_test_aa("MHHHHHHENLYFQS");
    tagged_wt.extend_from_slice(&wt);
    let lb_tag = table
        .evaluate_construct_batch_with_options(
            &[format!("tagged_wt:{}", to_str(&tagged_wt))],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&tagged_wt),
                reference_envelope: table.aligned_centroid_envelope(&tagged_wt),
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("tagged parent parity");
    assert_eq!(
        (
            lb_tag.entries[0].composite_score,
            lb_tag.entries[0].msa_delta_e,
            lb_tag.entries[0].delta_e_epistatic
        ),
        (Some(0.0), Some(0.0), Some(0.0))
    );

    assert_eq!(table.aligned_centroid_envelope(&gfp), None);
    let lb_bad = table
        .evaluate_construct_batch_with_options(
            &[
                format!("wt:{}", to_str(&wt)),
                format!("trunc50:{}", to_str(&wt[..50])),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&gfp),
                reference_envelope: super::types::span0_from_inclusive(0, 49),
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("clade-invalid parent fallback");
    let wt_row = lb_bad
        .entries
        .iter()
        .find(|e| e.construct_label == "wt")
        .expect("wt");
    let tr_row = lb_bad
        .entries
        .iter()
        .find(|e| e.construct_label == "trunc50")
        .expect("trunc");
    assert!(wt_row.composite_score.expect("wt") > tr_row.composite_score.expect("tr") + 50.0);
}

#[test]
fn test_wave3a_batch_positive_anchor_and_all_outlier_batches() {
    let (table, wt, gfp) = build_tem1_batch_fixture();
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let mut pos_parent = wt.clone();
    pos_parent[5] = Residue::I;
    let mut mut2 = wt.clone();
    mut2[10] = Residue::W;
    mut2[20] = Residue::W;

    let lb_pos = table
        .evaluate_construct_batch_with_options(
            &[
                format!("pos_parent:{}", to_str(&pos_parent)),
                format!("mut2:{}", to_str(&mut2)),
                format!("gfp:{}", to_str(&gfp)),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&pos_parent),
                reference_envelope: None,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("positive parent");
    let aligned_mut = lb_pos
        .entries
        .iter()
        .find(|e| e.construct_label == "mut2")
        .expect("mut2");
    let outlier_gfp = lb_pos
        .entries
        .iter()
        .find(|e| e.construct_label == "gfp")
        .expect("gfp");
    assert_eq!(outlier_gfp.composite_score, None);
    assert_eq!(outlier_gfp.rank, None);
    assert!(aligned_mut.rank.is_some());

    let lb_all_out = table
        .evaluate_construct_batch_with_options(
            &[format!("gfp1:{}", to_str(&gfp))],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&pos_parent),
                reference_envelope: None,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("100% outlier batch");
    assert_eq!(
        lb_all_out.meta.ranking_mode,
        BatchRankingMode::DivergentOrtholog
    );
    assert!(lb_all_out.entries[0].status.is_outlier());
    assert_eq!(lb_all_out.entries[0].effect_class, None);
}

#[test]
fn wave3_epistasis_coordinate_frame_serde_and_legacy_default() {
    assert_eq!(core::mem::size_of::<EpistasisCoordinateFrame>(), 1);
    assert_eq!(core::mem::size_of::<Option<EpistasisCoordinateFrame>>(), 1);
    assert_eq!(
        EpistasisCoordinateFrame::default(),
        EpistasisCoordinateFrame::Centroid
    );
    assert_eq!(
        serde_json::to_string(&EpistasisCoordinateFrame::Centroid).expect("centroid json"),
        "\"centroid\""
    );
    assert_eq!(
        serde_json::to_string(&EpistasisCoordinateFrame::Construct).expect("construct json"),
        "\"construct\""
    );

    // Legacy JSON without `coordinate_frame` must deserialize cleanly to `Centroid`.
    let legacy_json =
        r#"{"cluster_id":1,"evaluated_seqs":12,"active_columns":4,"top_couplings":[]}"#;
    let parsed: ColumnEpistasisReport =
        serde_json::from_str(legacy_json).expect("deserialize legacy ColumnEpistasisReport");
    assert_eq!(parsed.coordinate_frame, EpistasisCoordinateFrame::Centroid);

    let construct_report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(1).expect("cid"),
        evaluated_seqs: 12,
        active_columns: 4,
        coordinate_frame: EpistasisCoordinateFrame::Construct,
        top_couplings: Vec::new(),
    };
    let encoded = serde_json::to_value(&construct_report).expect("encode construct report");
    assert_eq!(encoded["coordinate_frame"], "construct");
    let decoded: ColumnEpistasisReport =
        serde_json::from_value(encoded).expect("decode construct report");
    assert_eq!(decoded, construct_report);
}

#[test]
fn test_s3a_retired_additive_pmi_zero_epistatic_delta_e_on_unobserved_lethal_mutants() {
    let centroid = parse_test_aa("MAACDEFGHIKLMNPQRSTV");
    let mut rows = Vec::with_capacity(120);
    for r in 0..120 {
        let mut row = centroid.clone();
        if r < 60 {
            row[1] = Residue::V;
            row[6] = Residue::L;
        }
        rows.push(row);
    }
    let mut dms = vec![[-2.0f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[1][Residue::W.as_usize()] = -7.5;
    dms[6][Residue::P.as_usize()] = -8.0;
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[(1, 6)], Some(dms));

    let mut lethal_double = centroid.clone();
    lethal_double[1] = Residue::W;
    lethal_double[6] = Residue::P;
    let fit = table.evaluate_construct_residues(&lethal_double);
    assert_eq!(fit.delta_e_epistatic.to_bits(), 0.0f32.to_bits());
    assert_eq!(fit.delta_e_total.to_bits(), fit.delta_e_indep.to_bits());
    assert!((fit.delta_e_total - (-15.5)).abs() < 1e-5);

    let wt_ctx = table.prepare_wt_epistasis_context(&centroid);
    let wt_delta =
        wt_ctx.evaluate_wt_delta_construct_mutations(&table, &[(1, Residue::W), (6, Residue::P)]);
    assert_eq!(wt_delta.delta_e_epistatic.to_bits(), 0.0f32.to_bits());
    assert_eq!(
        wt_delta.delta_e_total.to_bits(),
        wt_delta.delta_e_indep.to_bits()
    );
    assert!((wt_delta.delta_e_total - (-15.5)).abs() < 1e-5);

    assert_eq!(
        table.evaluate_single_mutation_epistasis(&lethal_double, 1, Residue::V),
        0.0
    );
    assert!(
        table
            .evaluate_all_column_epistasis_for_construct(&lethal_double)
            .iter()
            .all(|row| row.iter().all(|&v| v == 0.0))
    );

    let dms_rep = table
        .scan_windowed_dms(Some(&lethal_double), 1, 10, 16)
        .expect("windowed dms");
    assert!(dms_rep.top_single_mutants.iter().all(|m| {
        m.delta_e_epistatic == Some(0.0)
            && m.composite_score.to_bits() == m.msa_delta_e.expect("msa").to_bits()
    }));
}

#[test]
fn test_s3a_non_canonical_residues_abstain_without_tyrosine_aliasing() {
    let centroid = parse_test_aa("MAACDEFGHIKLMNPQRSTV");
    let rows = vec![centroid.clone(); 80];
    let mut dms = vec![[-1.0f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
        // Extreme Tyrosine (Y = 19) penalty to expose any `.min(19)` aliasing immediately.
        dms[c][Residue::Y.as_usize()] = -9.5;
    }
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], Some(dms));

    for non_canon in [
        Residue::U,
        Residue::O,
        Residue::X,
        Residue::B,
        Residue::Z,
        Residue::J,
    ] {
        assert_eq!(canonical_aa_index(non_canon), None);

        // 1. One-to-one substitution path
        let mut seq_1to1 = centroid.clone();
        seq_1to1[3] = non_canon;
        let fit_1to1 = table.evaluate_construct_residues(&seq_1to1);
        assert_eq!(
            fit_1to1.delta_e_indep, 0.0,
            "non-canonical {non_canon:?} must abstain with 0.0 delta (not Y=-9.5)"
        );

        // 2. Preprojected / gapped path
        let mut preproj: Vec<Option<Residue>> = centroid.iter().copied().map(Some).collect();
        preproj[3] = Some(non_canon);
        let fit_preproj = table.evaluate_preprojected_construct(&preproj);
        assert_eq!(fit_preproj.delta_e_indep, 0.0);

        // 3. HoistedWtEpistasisContext path
        let wt_ctx = table.prepare_wt_epistasis_context(&centroid);
        let wt_delta = wt_ctx.evaluate_wt_delta_construct_mutations(&table, &[(3, non_canon)]);
        assert_eq!(wt_delta.delta_e_indep, 0.0);
        assert_eq!(wt_delta.delta_e_total, 0.0);

        // 4. Windowed DMS with non-canonical ref residue must use 0.0 baseline (never -(-9.5) = +9.5):
        //    unfiltered sweep scores `non_canon -> WT` as 0.0 (not +9.5), and public `top_single_mutants`
        //    is empty because no substitution is strictly stabilizing (> 0.0).
        let dms_rep = table
            .scan_windowed_dms(Some(&seq_1to1), 4, 4, 20)
            .expect("dms with non-canonical ref");
        assert!(
            dms_rep.top_single_mutants.is_empty(),
            "non-canonical {non_canon:?} must not alias to Y (-9.5) and emit spurious stabilizing mutations"
        );
        let raw_singles = table
            .sweep_window_single_mutants_unfiltered(
                Some(&seq_1to1),
                4,
                4,
                WindowedDmsScanOptions::default(),
            )
            .expect("raw sweep");
        let to_wt = raw_singles
            .iter()
            .find(|m| m.mut_aa == centroid[3].to_char())
            .expect("wt candidate");
        assert!(
            to_wt.msa_delta_e.unwrap_or(0.0).abs() < 1e-6,
            "mutating {non_canon:?} -> WT must have 0.0 msa_delta_e, got {:?}",
            to_wt.msa_delta_e
        );
    }
}

#[test]
fn test_s3a_empirical_plan7_insertion_counts_and_pvep_slot21_roundtrip() {
    let centroid = parse_test_aa("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
    let n_cols = centroid.len();
    let n_rows = 200u16;
    let rows = vec![centroid.clone(); usize::from(n_rows)];

    // Both col 10 (core) and col 25 (loop) have 100% match occupancy; only col 25 has MSA insertions!
    let mut ins_counts = vec![ColumnInsertionCounts::default(); n_cols];
    ins_counts[25] = ColumnInsertionCounts {
        ins_open_rows: 100,
        ins_total_residues: 300, // mean length 3 -> c_II = 200, c_IM = 100
    };
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], None)
        .with_contacts_3d(None)
        .with_effective_neff(100.0)
        .with_column_insertion_counts(ins_counts);

    let profs = table.column_indel_profiles();
    // Closed-form Plan-7 oracle at col 25 (s_eff = 0.5, eff_n_m = 100, eff_c_mi = 50):
    let exp_a_mi_25 = (50.0f64 + 10.0 * 0.015) / 110.0;
    let exp_open_25 = (exp_a_mi_25 / (1.0 - exp_a_mi_25)).log2().min(0.0);
    let exp_a_ii_25 = (100.0f64 + 10.0 * 0.50) / 160.0;
    let exp_ext_25 = exp_a_ii_25.log2();
    let exp_close_25 = (1.0 - exp_a_ii_25).log2();
    assert!((f64::from(profs[25].ins_open_bits) - exp_open_25).abs() < 1e-5);
    assert!((f64::from(profs[25].ins_extend_bits) - exp_ext_25).abs() < 1e-5);
    assert!((f64::from(profs[25].ins_close_bits) - exp_close_25).abs() < 1e-5);

    // Core col 10 (0 empirical insertions) must penalize insertions far more strongly than loop col 25.
    let make_ins = |after_col: usize, ins: &str| -> Vec<Residue> {
        let mut s = centroid[..=after_col].to_vec();
        s.extend_from_slice(&parse_test_aa(ins));
        s.extend_from_slice(&centroid[(after_col + 1)..]);
        s
    };
    let core_ins_1 = table.evaluate_construct_residues(&make_ins(10, "G"));
    let loop_ins_1 = table.evaluate_construct_residues(&make_ins(25, "G"));
    let loop_ins_3 = table.evaluate_construct_residues(&make_ins(25, "GGG"));
    assert!(
        loop_ins_1.delta_e_indep > core_ins_1.delta_e_indep + 5.0,
        "insertion-tolerant loop ({}) must be >5 bits milder than 100%-occ core ({})",
        loop_ins_1.delta_e_indep,
        core_ins_1.delta_e_indep
    );
    assert!(loop_ins_1.delta_e_indep < 0.0);
    assert!(loop_ins_3.delta_e_indep < loop_ins_1.delta_e_indep);

    // `with_effective_neff` must retain empirical `col_ins_counts` and recompute profiles.
    let shallow = table.clone().with_effective_neff(10.0);
    assert_eq!(
        shallow.column_insertion_counts(),
        table.column_insertion_counts()
    );
    assert!(shallow.column_indel_profiles()[10].ins_open_bits > profs[10].ins_open_bits);

    // Bit-exact PVEP v2 `slot = 21` round-trip parity
    let wire = table.encode_wire_bytes();
    assert_eq!(wire[4], WIRE_VERSION_EPISTASIS);
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP v2");
    assert_eq!(decoded, table);
    assert_eq!(decoded.column_insertion_counts()[25].ins_open_rows, 100);
    assert_eq!(
        decoded.column_insertion_counts()[25].ins_total_residues,
        300
    );

    // Fail-closed validation: corrupting slot 21 entry reserved bits / invalid counts must error.
    let mut bad_wire = wire.clone();
    let nnz_masks = u32::from_le_bytes([wire[16], wire[17], wire[18], wire[19]]) as usize;
    let words_per_mask = u16::from_le_bytes([wire[14], wire[15]]) as usize;
    // Locate the slot == 21 sparse index in the sparse_slots tail section.
    let tail_start = wire.len() - n_cols * 3;
    let slots_start = tail_start - nnz_masks;
    let slot21_idx = wire[slots_start..tail_start]
        .iter()
        .position(|&s| s == PVEP_INS_COUNTS_SLOT)
        .expect("slot 21 present");
    let word0_off = PVEP_HEADER_BYTES + slot21_idx * words_per_mask * 8;
    // Set reserved byte [2] non-zero
    bad_wire[word0_off + 2] = 1;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_wire).is_err());

    // Set ins_total_residues < ins_open_rows
    let mut bad_total = wire.clone();
    bad_total[word0_off + 4..word0_off + 8].copy_from_slice(&50u32.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_total).is_err());

    // Set trailing word[1] non-zero
    let mut bad_trail = wire;
    bad_trail[word0_off + 8..word0_off + 16].copy_from_slice(&1u64.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_trail).is_err());
}

#[test]
fn test_p2_3_parent_anchored_batch_mutated_sites_and_nucleotide_like_defect() {
    let centroid = parse_test_aa("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
    // WT parent diverges from centroid at 4 positions (5, 10, 20, 30) — still >90% identical.
    let mut wt_parent = centroid.clone();
    wt_parent[5] = Residue::V;
    wt_parent[10] = Residue::K;
    wt_parent[20] = Residue::K;
    wt_parent[30] = Residue::D;

    let mut single_mut = wt_parent.clone();
    single_mut[15] = Residue::W;

    let to_str =
        |s: &[Residue]| -> String { s.iter().map(|r| char::from(r.to_ascii_upper())).collect() };
    let wt_str = to_str(&wt_parent);
    let single_str = to_str(&single_mut);
    let m_dna_str = "MATGCGTACGTACGTTAGCTAGCTAGCATGCGTACGTACGTTAGCTAGCT";

    let rows = vec![centroid.clone(); 100];
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], None);
    let candidates = vec![
        format!("wt_parent:{wt_str}"),
        format!("single_mut:{single_str}"),
        format!("m_dna_bad:{m_dna_str}"),
    ];
    let lb = table
        .evaluate_construct_batch_with_options(
            &candidates,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&wt_parent),
                reference_envelope: None,
                mpnn_context: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("rank batch with parent");

    let wt_row = lb
        .entries
        .iter()
        .find(|r| r.construct_label == "wt_parent")
        .expect("wt_parent row");
    assert_eq!(lb.meta.ranking_mode, BatchRankingMode::ParentAnchored);
    assert_eq!(
        wt_row.mutated_sites, 0,
        "P2-3: WT parent in ParentAnchored mode must report 0 parent-relative mutated_sites (not centroid diffs)"
    );
    assert!(wt_row.composite_score.expect("wt").abs() < 1e-4);

    let single_row = lb
        .entries
        .iter()
        .find(|r| r.construct_label == "single_mut")
        .expect("single_mut row");
    assert_eq!(
        single_row.mutated_sites, 1,
        "P2-3: single point mutant relative to WT parent must report mutated_sites == 1"
    );

    let dna_row = lb
        .entries
        .iter()
        .find(|r| r.construct_label == "m_dna_bad")
        .expect("m_dna_bad row");
    assert_eq!(
        dna_row.status,
        BatchVariantStatus::Outlier(BatchOutlierKind::NucleotideLike),
        "P2-3: M-prefixed DNA batch candidate must be flagged NucleotideLike"
    );
    assert_eq!(dna_row.primary_edit, None);
}

fn synthetic_dirichlet_for_flat_msa(
    centroid: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
    neff: f32,
) -> Vec<[f32; 20]> {
    let c_len = centroid.len();
    let mut out = Vec::with_capacity(c_len);
    for (c, &wt) in centroid.iter().enumerate() {
        let mut counts = [0u32; 20];
        let mut total = 0u32;
        for r in 0..n_rows {
            let b = usize::from(flat_msa[r * c_len + c]);
            if b < 20 {
                counts[b] += 1;
                total += 1;
            }
        }
        let mut freqs = [0.0f32; 20];
        if total > 0 {
            let inv = 1.0 / (total as f32);
            for a in 0..20 {
                freqs[a] = (counts[a] as f32) * inv;
            }
        }
        let occ = (total as f32) / (n_rows.max(1) as f32);
        out.push(crate::blosum::blosum62_dirichlet_column_delta_e(
            &freqs,
            neff * occ,
            wt,
        ));
    }
    out
}

fn build_hierarchical_gemme_msa() -> (Vec<Residue>, Vec<u8>, usize) {
    // 24-column protein with clear phylogenetic hierarchy across 32 sequences:
    // - col 0: 100% conserved across all non-gap homologs (T_JET == 1.0)
    // - col 1: conserved across close + mid clades, diverges only in distant clade
    // - col 2: mutates even in closest paralogs
    // - cols 3..24: graded divergence establishing clean UPGMA clades
    let centroid = parse_test_aa("ACDEFGHIKLMNPQRSTVWYACDE");
    let c_len = centroid.len();
    let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();
    let mut flat = Vec::new();
    // Row 0 = exact query copy
    flat.extend_from_slice(&base);

    // Clade 1 (close, 10 seqs): differ at col 2 + 1..2 background cols
    for i in 0..10u8 {
        let mut row = base.clone();
        row[2] = (base[2] + 1 + (i % 3)) % 20;
        let idx = usize::from(4 + (i % 4));
        row[idx] = (base[idx] + 2) % 20;
        flat.extend_from_slice(&row);
    }
    // Clade 2 (mid, 10 seqs): col 1 STILL conserved; 6 background cols differ
    for i in 0..10u8 {
        let mut row = base.clone();
        row[2] = (base[2] + 5) % 20;
        for (k, slot) in row.iter_mut().enumerate().take(9).skip(3) {
            let k_u8 = u8::try_from(k).expect("k < 24");
            *slot = (base[k] + 1 + ((i + k_u8) % 5)) % 20;
        }
        flat.extend_from_slice(&row);
    }
    // Clade 3 (distant, 10 seqs): col 1 diverges; 14 background cols differ
    for i in 0..10u8 {
        let mut row = base.clone();
        row[1] = (base[1] + 4) % 20;
        row[2] = (base[2] + 7) % 20;
        for (k, slot) in row.iter_mut().enumerate().take(17).skip(3) {
            let k_u8 = u8::try_from(k).expect("k < 24");
            *slot = (base[k] + 3 + ((i + k_u8) % 7)) % 20;
        }
        flat.extend_from_slice(&row);
    }
    // Clade 4 (distant partial-length homologs, 5 seqs): 100%-gapped at col 0, 18..24 diverge
    for i in 0..5u8 {
        let mut row = base.clone();
        row[0] = FLAT_MSA_GAP_BYTE;
        row[1] = (base[1] + 6) % 20;
        row[2] = (base[2] + 9) % 20;
        for (k, slot) in row.iter_mut().enumerate().take(21).skip(3) {
            let k_u8 = u8::try_from(k).expect("k < 24");
            *slot = (base[k] + 5 + ((i + k_u8) % 9)) % 20;
        }
        flat.extend_from_slice(&row);
    }
    let n_rows = flat.len() / c_len;
    (centroid, flat, n_rows)
}

#[test]
fn test_gemme_tjet_monotonicity_gapped_sibling_and_wt_identity() {
    let (centroid, flat, n_rows) = build_hierarchical_gemme_msa();
    let res = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, n_rows, 24.0)
        .expect("GEMME should activate on deep multi-clade MSA");

    // Clade 4 in `build_hierarchical_gemme_msa` is ~13% ID (< 20% Engelen floor), so canonical
    // 20-98% stratification builds trees from Clades 1-3 where col 0 is 100% conserved (`1.0`).
    assert!(
        (res.t_jet[0] - 1.0).abs() < 1e-6,
        "100%-conserved col 0 over 20-98% clades must yield T_JET == 1.0, got {}",
        res.t_jet[0]
    );
    assert!(
        res.t_jet[0] > res.t_jet[1] && res.t_jet[1] > res.t_jet[2] && res.t_jet[2] >= 0.0,
        "Expected T_JET ordering col0 ({}) > col1 ({}) > col2 ({}) >= 0",
        res.t_jet[0],
        res.t_jet[1],
        res.t_jet[2]
    );

    // Exact 0.0 on WT identity across indep, epistatic, and combined
    for (c, &wt) in centroid.iter().enumerate() {
        let q = wt.as_usize();
        assert_eq!(res.dms_delta_e_indep[c][q].to_bits(), 0.0f32.to_bits());
        assert_eq!(res.dms_delta_e_epistatic[c][q].to_bits(), 0.0f32.to_bits());
        assert_eq!(res.dms_delta_e_combined[c][q].to_bits(), 0.0f32.to_bits());
        for a in 0..20 {
            let sum = res.dms_delta_e_indep[c][a] + res.dms_delta_e_epistatic[c][a];
            assert!((res.dms_delta_e_combined[c][a] - sum).abs() < 1e-6);
            assert!(res.dms_delta_e_epistatic[c][a].is_finite());
            assert!(res.dms_delta_e_combined[c][a].is_finite());
        }
    }
}

#[test]
fn test_gemme_exact_permutation_invariance_and_canonical_norm() {
    let (centroid, flat, n_rows) = build_hierarchical_gemme_msa();
    let c_len = centroid.len();
    let baseline = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, n_rows, 24.0)
        .expect("baseline GEMME");

    // Reversed row order
    let mut rev_flat = Vec::with_capacity(flat.len());
    for r in (0..n_rows).rev() {
        rev_flat.extend_from_slice(&flat[r * c_len..(r + 1) * c_len]);
    }
    let rev_res = compute_gemme_epistasis_from_flat_msa(&centroid, &rev_flat, n_rows, 24.0)
        .expect("reversed GEMME");

    // Deterministic stride permutation + non-canonical gap codes (0xFF, X=25, U=23, Z=21)
    let mut perm_flat = Vec::with_capacity(flat.len());
    for step in 0..n_rows {
        let r = (step * 17 + 5) % n_rows;
        for &b in &flat[r * c_len..(r + 1) * c_len] {
            if b == FLAT_MSA_GAP_BYTE {
                let alt_gap = match step % 4 {
                    0 => 0xFF,
                    1 => Residue::X.as_u8(),
                    2 => Residue::U.as_u8(),
                    _ => Residue::Z.as_u8(),
                };
                perm_flat.push(alt_gap);
            } else {
                perm_flat.push(b);
            }
        }
    }
    let perm_res = compute_gemme_epistasis_from_flat_msa(&centroid, &perm_flat, n_rows, 24.0)
        .expect("permuted GEMME");

    for other in [&rev_res, &perm_res] {
        for c in 0..c_len {
            assert_eq!(baseline.t_jet[c].to_bits(), other.t_jet[c].to_bits());
            for a in 0..20 {
                assert_eq!(
                    baseline.dms_delta_e_indep[c][a].to_bits(),
                    other.dms_delta_e_indep[c][a].to_bits()
                );
                assert_eq!(
                    baseline.dms_delta_e_epistatic[c][a].to_bits(),
                    other.dms_delta_e_epistatic[c][a].to_bits()
                );
                assert_eq!(
                    baseline.dms_delta_e_combined[c][a].to_bits(),
                    other.dms_delta_e_combined[c][a].to_bits()
                );
            }
        }
    }
}

#[test]
fn test_gemme_global_epistatic_distance_and_overhang_abstention() {
    // 22 columns: col 21 is a zero-homolog overhang (covered ONLY by query row 0).
    // Col 0 and col 1 have identical marginal frequency for Val (4/20 = 20%),
    // but col 0's Val occurs in close homologs (1 mismatch) while col 1's Val occurs ONLY in
    // distant homologs (12 mismatches).
    let centroid = parse_test_aa("AACDEFGHIKLMNPQRSTVWYG");
    let c_len = centroid.len();
    let q_bytes: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();
    let val_b = Residue::V.as_u8();

    let mut flat = Vec::new();
    flat.extend_from_slice(&q_bytes); // self copy with overhang col 21 present
    // 12 close-to-mid homologs matching col 0 & col 1 as Ala
    for i in 0..12u8 {
        let mut row = q_bytes.clone();
        row[c_len - 1] = FLAT_MSA_GAP_BYTE;
        let idx = usize::from(3 + (i % 5));
        row[idx] = (row[idx] + 1 + (i % 4)) % 20;
        flat.extend_from_slice(&row);
    }
    // 4 close homologs carrying Val at col 0 (only 1..2 total mutations from query)
    for i in 0..4usize {
        let mut row = q_bytes.clone();
        row[c_len - 1] = FLAT_MSA_GAP_BYTE;
        row[0] = val_b;
        row[10 + i] = (row[10 + i] + 1) % 20;
        flat.extend_from_slice(&row);
    }
    // 4 distant homologs carrying Val at col 1 (13 background mutations from query)
    for i in 0..4u8 {
        let mut row = q_bytes.clone();
        row[c_len - 1] = FLAT_MSA_GAP_BYTE;
        row[1] = val_b;
        for (k, slot) in row.iter_mut().enumerate().take(15).skip(2) {
            let k_u8 = u8::try_from(k).expect("k < 22");
            *slot = (*slot + 4 + ((i + k_u8) % 5)) % 20;
        }
        flat.extend_from_slice(&row);
    }
    let n_rows = flat.len() / c_len;
    let res = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, n_rows, 18.0)
        .expect("GEMME active");

    // Zero-homolog overhang column 21 abstains cleanly with 0.0 across all arrays
    assert_eq!(res.t_jet[c_len - 1], 0.0);
    assert_eq!(res.dms_delta_e_indep[c_len - 1], [0.0f32; 20]);
    assert_eq!(res.dms_delta_e_epistatic[c_len - 1], [0.0f32; 20]);
    assert_eq!(res.dms_delta_e_combined[c_len - 1], [0.0f32; 20]);

    // Global epistatic penalty for col 1 -> Val (distant background) strictly worse than col 0 -> Val (close background)
    let epi_close = res.dms_delta_e_epistatic[0][Residue::V.as_usize()];
    let epi_distant = res.dms_delta_e_epistatic[1][Residue::V.as_usize()];
    assert!(
        epi_distant < epi_close,
        "Distant-background substitution (epi={epi_distant}) must be strictly more penalized than close-background substitution at identical frequency (epi={epi_close})"
    );

    // 2nd-minimum outlier guard (Laine et al. 2019 + PR 4B length-homogeneous tau = 0.05 * S_total):
    // injecting a single close outlier bearing Val at col 1 must NOT erase col 1's epistatic penalty
    // relative to col 0's well-supported close Val cluster.
    let mut flat_with_outlier = flat.clone();
    let mut outlier_row = q_bytes;
    outlier_row[c_len - 1] = FLAT_MSA_GAP_BYTE;
    outlier_row[1] = val_b;
    flat_with_outlier.extend_from_slice(&outlier_row);
    let n_rows_out = flat_with_outlier.len() / c_len;
    let res_out =
        compute_gemme_epistasis_from_flat_msa(&centroid, &flat_with_outlier, n_rows_out, 18.0)
            .expect("GEMME with outlier");
    assert!(
        res_out.dms_delta_e_epistatic[1][Residue::V.as_usize()]
            < res_out.dms_delta_e_epistatic[0][Residue::V.as_usize()],
        "Single close outlier at col 1 must be suppressed by 2nd-min guard: col1={} vs col0={}",
        res_out.dms_delta_e_epistatic[1][Residue::V.as_usize()],
        res_out.dms_delta_e_epistatic[0][Residue::V.as_usize()]
    );

    // Overhang removal parity: dropping col 21 completely leaves covered columns bit-identical
    let centroid_trim = &centroid[..c_len - 1];
    let mut flat_trim = Vec::with_capacity(n_rows * (c_len - 1));
    for r in 0..n_rows {
        flat_trim.extend_from_slice(&flat[r * c_len..r * c_len + c_len - 1]);
    }
    let res_trim = compute_gemme_epistasis_from_flat_msa(centroid_trim, &flat_trim, n_rows, 18.0)
        .expect("trimmed GEMME");
    for c in 0..(c_len - 1) {
        assert_eq!(res.t_jet[c].to_bits(), res_trim.t_jet[c].to_bits());
        for a in 0..20 {
            assert_eq!(
                res.dms_delta_e_combined[c][a].to_bits(),
                res_trim.dms_delta_e_combined[c][a].to_bits()
            );
        }
    }
}

fn build_hierarchical_gemme_table() -> (Vec<Residue>, Vec<u8>, usize, HoistedClusterEpistasisTable)
{
    let (centroid, flat, n_rows) = build_hierarchical_gemme_msa();
    let c_len = centroid.len();
    let base_dms = synthetic_dirichlet_for_flat_msa(&centroid, &flat, n_rows, 24.0);
    let mut masks = vec![[SampledRowBitmask::default(); 21]; c_len];
    for r in 0..n_rows {
        for c in 0..c_len {
            let b = usize::from(flat[r * c_len + c]);
            if b < 20 {
                masks[c][b].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows"),
        effective_neff: 24.0,
        col_residue_masks: masks,
        dms_delta_e: base_dms,
        ultraconserved_flags: vec![false; c_len],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(7).expect("cid"),
            evaluated_seqs: u32::try_from(n_rows).expect("rows"),
            active_columns: u16::try_from(c_len).expect("len"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_gemme_from_flat_msa(&flat, n_rows);
    (centroid, flat, n_rows, table)
}

#[test]
fn test_gemme_fallback_guards_and_wt_parity() {
    let (centroid, flat, n_rows, table) = build_hierarchical_gemme_table();
    let c_len = centroid.len();

    // 1. Depth, length, shape, and all-gap fallbacks abstain cleanly without NaN
    assert!(compute_gemme_epistasis_from_flat_msa(&centroid, &flat, 4, 24.0).is_none());
    // Low Neff (3.9) with < 16 unique homologs abstains cleanly (`INV-GEMME-VIRAL-ACTIVATION-10`),
    // while >= 16 unique homologs activates even when Ekeberg-80% Neff < 4.0.
    assert!(
        compute_gemme_epistasis_from_flat_msa(&centroid, &flat[..10 * c_len], 10, 3.9).is_none()
    );
    assert!(compute_gemme_epistasis_from_flat_msa(&centroid, &flat, n_rows, 3.9).is_some());
    assert!(
        compute_gemme_epistasis_from_flat_msa(&centroid, &flat[..flat.len() - 1], n_rows, 24.0)
            .is_none()
    );
    let all_gap = vec![FLAT_MSA_GAP_BYTE; n_rows * c_len];
    assert!(compute_gemme_epistasis_from_flat_msa(&centroid, &all_gap, n_rows, 24.0).is_none());
    assert!(
        compute_gemme_epistasis_from_flat_msa(&centroid[..1], &flat[..n_rows], n_rows, 24.0)
            .is_none()
    );

    // 2. Exact WT identity => 0.0 / NearlyNeutral
    assert_eq!(
        table.fitness_model(),
        EpistaticFitnessModel::GemmeTraceAndMinDist
    );
    assert_eq!(table.dms_delta_e_epistatic().len(), c_len);
    let wt_fit = table.evaluate_construct_residues(&centroid);
    assert_eq!(wt_fit.delta_e_indep, 0.0);
    assert_eq!(wt_fit.delta_e_epistatic, 0.0);
    assert_eq!(wt_fit.delta_e_total, 0.0);
    assert_eq!(
        wt_fit.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );

    // 3. HoistedWtEpistasisContext exact algebraic parity on non-centroid WT + multi-mutant
    let mut wt_alt = centroid.clone();
    wt_alt[2] = Residue::W;
    let wt_ctx = table.prepare_wt_epistasis_context(&wt_alt);
    let muts = &[(0usize, Residue::W), (1usize, Residue::P)];
    let mut var = wt_alt.clone();
    for &(pos, aa) in muts {
        var[pos] = aa;
    }
    let direct_wt = table.evaluate_construct_residues(&wt_alt);
    let direct_var = table.evaluate_construct_residues(&var);
    let wt_delta = wt_ctx.evaluate_wt_delta_construct_mutations(&table, muts);
    assert!(wt_delta.delta_e_epistatic < 0.0);
    assert!(
        (wt_delta.delta_e_indep - (direct_var.delta_e_indep - direct_wt.delta_e_indep)).abs()
            < 1e-4
    );
    assert!(
        (wt_delta.delta_e_epistatic - (direct_var.delta_e_epistatic - direct_wt.delta_e_epistatic))
            .abs()
            < 1e-4
    );
    assert!(
        (wt_delta.delta_e_total - (direct_var.delta_e_total - direct_wt.delta_e_total)).abs()
            < 1e-4
    );
    assert!(
        (wt_delta.delta_e_total - (wt_delta.delta_e_indep + wt_delta.delta_e_epistatic)).abs()
            < 1e-6
    );
}

#[test]
fn test_pvep_v3_gemme_roundtrip_bitmask_parity_and_fail_closed() {
    let (centroid, flat, n_rows, table) = build_hierarchical_gemme_table();
    let c_len = centroid.len();

    // 1. Bitmask-unpacked path matches flat-MSA path bit-identically
    let table_bm = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows"),
        effective_neff: 24.0,
        col_residue_masks: table.column_residue_masks().to_vec(),
        dms_delta_e: synthetic_dirichlet_for_flat_msa(&centroid, &flat, n_rows, 24.0),
        ultraconserved_flags: vec![false; c_len],
        dominant_residues: centroid,
        epistasis_report: table.epistasis_report.clone(),
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_gemme_from_bitmasks();
    assert_eq!(table_bm, table);

    // 2. PVEP v5 bit-exact round-trip
    let wire = table.encode_wire_bytes();
    assert_eq!(wire[4], WIRE_VERSION_EPISTASIS);
    assert_eq!(wire[46], EpistaticFitnessModel::GemmeTraceAndMinDist as u8);
    assert_eq!(wire[47], PVEP_FLAG_HAS_EPISTATIC_DMS);
    let decoded =
        HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP v5 GEMME");
    assert_eq!(decoded, table);

    // 3. Fail-closed PVEP v5 state-machine & difference-overflow checks
    let mut bad_indep_with_epi = wire.clone();
    bad_indep_with_epi[46] = EpistaticFitnessModel::IndependentDirichlet as u8;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_indep_with_epi).is_err());

    let mut bad_model = wire.clone();
    bad_model[46] = 9;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_model).is_err());

    let mut bad_flags = wire.clone();
    bad_flags[47] = 0x04;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_flags).is_err());

    // Finite (total = +3e38, epi = -3e38) whose difference overflows to +Inf must fail closed
    let nnz_masks = u32::from_le_bytes([wire[16], wire[17], wire[18], wire[19]]) as usize;
    let words_per_mask = u16::from_le_bytes([wire[14], wire[15]]) as usize;
    let dms_off = PVEP_HEADER_BYTES + nnz_masks * words_per_mask * 8;
    let epi_off = dms_off + c_len * 20 * 4;
    let mut bad_overflow = wire.clone();
    bad_overflow[dms_off..dms_off + 4].copy_from_slice(&(3.0e38f32).to_le_bytes());
    bad_overflow[epi_off..epi_off + 4].copy_from_slice(&(-3.0e38f32).to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_overflow).is_err());

    let mut bad_nan = wire.clone();
    bad_nan[epi_off..epi_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_nan).is_err());
}

/// Deterministic helper building a 12-column, `n_rows`-row Markov chain A(0)-B(4)-C(8) MSA
/// with bitmasks and `HoistedClusterEpistasisTable` for Potts + `PVEP` v4 integration tests.
fn build_potts_markov_hoisted_table(
    n_rows: usize,
    effective_neff: f32,
    apc_init: ApcMiInitMode,
) -> (Vec<Residue>, Vec<u8>, HoistedClusterEpistasisTable) {
    let c_len = 12usize;
    let mut flat = vec![0u8; n_rows * c_len];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for r in 0..n_rows {
        let row = &mut flat[r * c_len..(r + 1) * c_len];
        for slot in row.iter_mut() {
            *slot = (next_u64() % 4) as u8;
        }
        let a_st = (next_u64() % 4) as u8;
        let b_st = if (next_u64() % 100) < 88 {
            a_st
        } else {
            (a_st + 1 + (next_u64() % 3) as u8) % 4
        };
        let c_st = if (next_u64() % 100) < 88 {
            b_st
        } else {
            (b_st + 1 + (next_u64() % 3) as u8) % 4
        };
        row[0] = a_st;
        row[4] = b_st;
        row[8] = c_st;
    }

    let centroid = vec![Residue::A; c_len];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; c_len];
    for r in 0..n_rows {
        for c in 0..c_len {
            let aa = usize::from(flat[r * c_len + c]);
            if aa < 20 {
                masks[c][aa].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
    }

    let seed_report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(1).expect("cid"),
        evaluated_seqs: u32::try_from(n_rows).expect("rows"),
        active_columns: u16::try_from(c_len).expect("c_len"),
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![
            // Seed a known 3D distance on (0, 4) to verify preservation across Potts upgrade
            ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::ZERO),
                col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(4).expect("col4")),
                mi_apc_bits: 0.4,
                raw_mi_bits: 0.6,
                potts_frob_apc: None,
                distance_angstroms: Some(5.25),
            },
        ],
    };

    let dms = synthetic_dirichlet_for_flat_msa(&centroid, &flat, n_rows, effective_neff);
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows"),
        effective_neff,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; c_len],
        dominant_residues: centroid.clone(),
        epistasis_report: seed_report,
        apc_init,
    });
    (centroid, flat, table)
}

#[test]
fn test_potts_hoisted_table_bitmask_parity_and_contact_upgrade_both_apc_modes() {
    for apc_init in [
        ApcMiInitMode::ComputeIfDeep,
        ApcMiInitMode::DeferUntilGatingResolved,
    ] {
        let (_centroid, flat, base) = build_potts_markov_hoisted_table(256, 128.0, apc_init);
        let cfg = PottsSolverConfig::default();
        let from_flat = base.clone().with_potts_from_flat_msa(&flat, 256, 16, cfg);
        let from_bm = base.with_potts_from_bitmasks(16, cfg);

        assert!(from_flat.potts_regime().is_solved());
        assert_eq!(from_flat.potts_regime(), from_bm.potts_regime());
        assert_eq!(from_flat, from_bm);

        let top_potts = from_flat.top_potts_direct_couplings(3, 2);
        assert_eq!(top_potts.len(), 2);
        let potts_pairs: Vec<(usize, usize)> = top_potts
            .iter()
            .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
            .collect();
        assert!(
            potts_pairs.contains(&(0, 4)) && potts_pairs.contains(&(4, 8)),
            "apc_init={apc_init:?}: Potts top-2 direct contacts must be (0,4) and (4,8), got {potts_pairs:?}"
        );

        // Upgraded epistasis_report.top_couplings must rank (0,4) and (4,8) at top,
        // emit positive MI_APC even under DeferUntilGatingResolved, and preserve 5.25 A on (0,4).
        let report_pairs = &from_flat.epistasis_report.top_couplings;
        assert!(report_pairs.len() >= 2);
        let top2: Vec<(usize, usize)> = report_pairs[..2]
            .iter()
            .map(|p| (usize::from(p.col_i.raw()), usize::from(p.col_j.raw())))
            .collect();
        assert!(top2.contains(&(0, 4)) && top2.contains(&(4, 8)));
        for p in &report_pairs[..2] {
            assert!(
                p.raw_mi_bits > 0.1 && p.mi_apc_bits > 0.1,
                "Expected positive MI/APC on upgraded direct contact under {apc_init:?}: {p:?}"
            );
        }
        let pair_04 = report_pairs
            .iter()
            .find(|p| p.col_i.raw() == 0 && p.col_j.raw() == 4)
            .expect("pair (0,4) present");
        assert_eq!(pair_04.distance_angstroms, Some(5.25));
    }
}

#[test]
fn test_pvep_v6_potts_roundtrip_and_lazy_decode() {
    // 1. Round-trip for AbstainedLowNeff, ForcePrimalCholesky (even when R < 2/3 D), and DualWoodbury (lambda=0.8)
    let (_c_low, flat_low, base_low) =
        build_potts_markov_hoisted_table(80, 32.0, ApcMiInitMode::ComputeIfDeep);
    let abstained =
        base_low.with_potts_from_flat_msa(&flat_low, 80, 16, PottsSolverConfig::default());
    assert_eq!(
        abstained.potts_regime(),
        PottsSolverRegime::AbstainedLowNeff
    );
    let wire_abstained = abstained.encode_wire_bytes();
    assert_eq!(wire_abstained[4], WIRE_VERSION_EPISTASIS);
    assert_eq!(
        u16::from_le_bytes([wire_abstained[44], wire_abstained[45]]),
        0
    );
    assert_eq!(
        wire_abstained[48],
        PottsSolverRegime::AbstainedLowNeff as u8
    );
    let dec_abstained = HoistedClusterEpistasisTable::decode_wire_bytes(&wire_abstained)
        .expect("decode abstained PVEP v5");
    assert_eq!(dec_abstained, abstained);
    assert!(dec_abstained.potts_model().is_none());

    let (_c_hi, flat_hi, base_hi) =
        build_potts_markov_hoisted_table(80, 128.0, ApcMiInitMode::ComputeIfDeep);

    // Forced Primal when R (= 81) < 2/3 D (= 160) must round-trip as PrimalCholesky!
    let primal = base_hi.clone().with_potts_from_flat_msa(
        &flat_hi,
        80,
        16,
        PottsSolverConfig {
            pseudocount_lambda: 0.5,
            max_active_cols: MAX_POTTS_ACTIVE_COLS,
            backend: PottsSolverBackend::ForcePrimalCholesky,
            column_scope: PottsColumnScope::FullOccupancyFiltered,
        },
    );
    assert_eq!(primal.potts_regime(), PottsSolverRegime::PrimalCholesky);
    let wire_primal = primal.encode_wire_bytes();
    let dec_primal =
        HoistedClusterEpistasisTable::decode_wire_bytes(&wire_primal).expect("decode primal");
    assert_eq!(dec_primal.potts_regime(), PottsSolverRegime::PrimalCholesky);
    assert_eq!(dec_primal, primal);
    assert!(dec_primal.potts_model().is_some());
    assert_eq!(dec_primal.potts_regime(), PottsSolverRegime::PrimalCholesky);

    // DualWoodbury with non-default lambda = 0.8 + lazy solve preservation
    let dual = base_hi.clone().with_potts_from_flat_msa(
        &flat_hi,
        80,
        16,
        PottsSolverConfig {
            pseudocount_lambda: 0.8,
            max_active_cols: MAX_POTTS_ACTIVE_COLS,
            backend: PottsSolverBackend::ForceDualWoodbury,
            column_scope: PottsColumnScope::FullOccupancyFiltered,
        },
    );
    assert_eq!(dual.potts_regime(), PottsSolverRegime::DualWoodbury);
    let wire_dual = dual.encode_wire_bytes();
    assert_eq!(
        wire_dual[47] & PVEP_FLAG_HAS_POTTS_ACTIVE_COLS,
        PVEP_FLAG_HAS_POTTS_ACTIVE_COLS
    );
    let dec_dual =
        HoistedClusterEpistasisTable::decode_wire_bytes(&wire_dual).expect("decode dual");
    assert_eq!(dec_dual.potts_regime(), PottsSolverRegime::DualWoodbury);
    assert_eq!(dec_dual.potts_wire_metadata(), dual.potts_wire_metadata());
    assert_eq!(dec_dual, dual);
    assert_eq!(
        dec_dual
            .potts_model()
            .expect("lazy resolved")
            .pseudocount_lambda(),
        0.8
    );

    // 2. with_potts_from_flat_msa n_rows != sampled_rows abstention, with_effective_neff downgrade,
    //    and encode_wire_bytes self-consistency after post-hoist pub field mutation
    let mismatched = base_hi.clone().with_potts_from_flat_msa(
        &flat_hi[..(40 * 12)],
        40,
        16,
        PottsSolverConfig::default(),
    );
    assert_eq!(
        mismatched.potts_regime(),
        PottsSolverRegime::AbstainedLowNeff
    );

    let downgraded = dual.clone().with_effective_neff(63.9);
    assert_eq!(
        downgraded.potts_regime(),
        PottsSolverRegime::AbstainedLowNeff
    );
    assert!(downgraded.potts_model().is_none());

    let mut mutated_pub = dual.clone();
    mutated_pub.effective_neff = 10.0;
    let wire_mut = mutated_pub.encode_wire_bytes();
    let dec_mut = HoistedClusterEpistasisTable::decode_wire_bytes(&wire_mut)
        .expect("mutated effective_neff must still encode self-consistently");
    assert_eq!(dec_mut.potts_regime(), PottsSolverRegime::AbstainedLowNeff);

    let mut mutated_rows = dual;
    mutated_rows.sampled_rows = 1;
    let wire_rows = mutated_rows.encode_wire_bytes();
    let dec_rows = HoistedClusterEpistasisTable::decode_wire_bytes(&wire_rows)
        .expect("mutated sampled_rows must still encode self-consistently");
    assert_eq!(dec_rows.potts_regime(), PottsSolverRegime::AbstainedLowNeff);
}

#[test]
fn test_pvep_v4_potts_fail_closed_guards() {
    let (_c_low, flat_low, base_low) =
        build_potts_markov_hoisted_table(80, 32.0, ApcMiInitMode::ComputeIfDeep);
    let wire_abstained = base_low
        .with_potts_from_flat_msa(&flat_low, 80, 16, PottsSolverConfig::default())
        .encode_wire_bytes();

    let (_c_hi, flat_hi, base_hi) =
        build_potts_markov_hoisted_table(80, 128.0, ApcMiInitMode::ComputeIfDeep);
    let dual = base_hi.clone().with_potts_from_flat_msa(
        &flat_hi,
        80,
        16,
        PottsSolverConfig {
            pseudocount_lambda: 0.8,
            max_active_cols: MAX_POTTS_ACTIVE_COLS,
            backend: PottsSolverBackend::ForceDualWoodbury,
            column_scope: PottsColumnScope::FullOccupancyFiltered,
        },
    );
    let wire_dual = dual.encode_wire_bytes();

    // (a) Invalid potts_regime discriminant
    let mut bad_regime = wire_dual.clone();
    bad_regime[48] = 99;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_regime).is_err());

    // Exact section offsets matching PVEP v5 descending alignment layout
    let c_len = usize::from(u16::from_le_bytes([wire_dual[12], wire_dual[13]]));
    let words_per_mask = usize::from(u16::from_le_bytes([wire_dual[14], wire_dual[15]]));
    let nnz_masks =
        u32::from_le_bytes([wire_dual[16], wire_dual[17], wire_dual[18], wire_dual[19]]) as usize;
    let n_contacts =
        u32::from_le_bytes([wire_dual[20], wire_dual[21], wire_dual[22], wire_dual[23]]) as usize;
    let n_couplings = usize::from(u16::from_le_bytes([wire_dual[24], wire_dual[25]]));
    let has_epi = (wire_dual[47] & PVEP_FLAG_HAS_EPISTATIC_DMS) != 0;
    let n_potts = usize::from(u16::from_le_bytes([wire_dual[44], wire_dual[45]]));
    let lambda_off = PVEP_HEADER_BYTES
        + nnz_masks * words_per_mask * 8
        + c_len * 20 * 4
        + if has_epi { c_len * 20 * 4 } else { 0 }
        + c_len * 4
        + (c_len + 1) * 4
        + n_couplings * 16;
    let cols_off = lambda_off + 4 + nnz_masks * 2 + n_contacts * 2 + n_couplings * 4;

    // (b) Sub-floor lambda (< 0.01)
    let mut bad_lambda = wire_dual.clone();
    bad_lambda[lambda_off..lambda_off + 4].copy_from_slice(&(0.005f32).to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_lambda).is_err());

    // (c) Unsorted potts_active_cols
    let mut bad_cols_order = wire_dual.clone();
    bad_cols_order[cols_off..cols_off + 2].copy_from_slice(&5u16.to_le_bytes());
    bad_cols_order[cols_off + 2..cols_off + 4].copy_from_slice(&2u16.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_cols_order).is_err());

    // (d) Out-of-bounds potts_active_cols (>= c_len = 12)
    let mut bad_cols_oob = wire_dual.clone();
    let last_col_off = cols_off + (n_potts - 1) * 2;
    bad_cols_oob[last_col_off..last_col_off + 2].copy_from_slice(&12u16.to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_cols_oob).is_err());

    // (e) Solved potts_regime with effective_neff < 64.0 (header bytes 40..44)
    let mut bad_neff = wire_dual.clone();
    bad_neff[40..44].copy_from_slice(&(32.0f32).to_le_bytes());
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_neff).is_err());

    // (f) Overlapping AA bitmasks on the same row bit for an active column (corrupted wire)
    let mut bad_overlap = wire_dual;
    let slot0_start = PVEP_HEADER_BYTES;
    let slot1_start = PVEP_HEADER_BYTES + words_per_mask * 8;
    let word0 = bad_overlap[slot0_start..slot0_start + 8].to_vec();
    bad_overlap[slot1_start..slot1_start + 8].copy_from_slice(&word0);
    assert!(
        HoistedClusterEpistasisTable::decode_wire_bytes(&bad_overlap).is_err(),
        "Overlapping AA bitmasks on active column must fail closed at decode_wire_bytes"
    );

    // (i) Legacy PVEP v5 version, retired fitness_model discriminants (3, 4), and retired
    //     potts_regime discriminant (6 = AsymmetricPlmDca) must fail closed in PVEP v6.
    let mut bad_v5 = wire_abstained.clone();
    bad_v5[4] = 5;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_v5).is_err());

    for retired_fm in [3u8, 4u8] {
        let mut bad_fm = wire_abstained.clone();
        bad_fm[46] = retired_fm;
        assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_fm).is_err());
    }

    let mut bad_retired_plm = wire_abstained;
    bad_retired_plm[48] = 6;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&bad_retired_plm).is_err());
    let _ = (dual, base_hi);
}

/// Splices a forged `Solved` Potts header (`DualWoodbury`, `lambda=0.5`, `active_cols=[0,4]`)
/// onto an abstained `PVEP` v5 wire payload to test fail-closed bitmask-support decode rejection.
fn forge_solved_potts_on_abstained_wire(mut wire: Vec<u8>, c_len: usize) -> Vec<u8> {
    let nnz = u32::from_le_bytes([wire[16], wire[17], wire[18], wire[19]]) as usize;
    let words = usize::from(u16::from_le_bytes([wire[14], wire[15]]));
    let n_contacts = u32::from_le_bytes([wire[20], wire[21], wire[22], wire[23]]) as usize;
    let n_couplings = usize::from(u16::from_le_bytes([wire[24], wire[25]]));
    wire[44..46].copy_from_slice(&2u16.to_le_bytes());
    wire[47] |= PVEP_FLAG_HAS_POTTS_ACTIVE_COLS;
    wire[48] = PottsSolverRegime::DualWoodbury as u8;
    let lambda_off = PVEP_HEADER_BYTES
        + nnz * words * 8
        + c_len * 20 * 4
        + c_len * 4
        + (c_len + 1) * 4
        + n_couplings * 12;
    let cols_off = lambda_off + nnz * 2 + n_contacts * 2 + n_couplings * 4;
    let mut forged = Vec::with_capacity(wire.len() + 8);
    forged.extend_from_slice(&wire[..lambda_off]);
    forged.extend_from_slice(&0.5f32.to_le_bytes());
    forged.extend_from_slice(&wire[lambda_off..cols_off]);
    forged.extend_from_slice(&0u16.to_le_bytes());
    forged.extend_from_slice(&4u16.to_le_bytes());
    forged.extend_from_slice(&wire[cols_off..]);
    forged
}

#[test]
fn test_pvep_v4_potts_bitmask_support_fail_closed_guards() {
    let (_c_hi, flat_hi, base_hi) =
        build_potts_markov_hoisted_table(80, 128.0, ApcMiInitMode::ComputeIfDeep);
    let dual = base_hi.clone().with_potts_from_flat_msa(
        &flat_hi,
        80,
        16,
        PottsSolverConfig {
            pseudocount_lambda: 0.8,
            max_active_cols: MAX_POTTS_ACTIVE_COLS,
            backend: PottsSolverBackend::ForceDualWoodbury,
            column_scope: PottsColumnScope::FullOccupancyFiltered,
        },
    );
    let wire_dual = dual.encode_wire_bytes();
    let c_len = usize::from(u16::from_le_bytes([wire_dual[12], wire_dual[13]]));
    let words_per_mask = usize::from(u16::from_le_bytes([wire_dual[14], wire_dual[15]]));
    let nnz_masks =
        u32::from_le_bytes([wire_dual[16], wire_dual[17], wire_dual[18], wire_dual[19]]) as usize;

    // (g) All active columns monomorphic (< 2 polymorphic active columns)
    let mut bad_mono = dual;
    for col_masks in &mut bad_mono.col_residue_masks {
        for slot in col_masks.iter_mut().take(20).skip(1) {
            *slot = SampledRowBitmask::default();
        }
    }
    let mono_wire = bad_mono.encode_wire_bytes();
    let dec_bad_mono =
        HoistedClusterEpistasisTable::decode_wire_bytes(&mono_wire).expect("self-consistent");
    assert!(!dec_bad_mono.potts_regime().is_solved());

    let forged_mono = forge_solved_potts_on_abstained_wire(mono_wire, c_len);
    assert!(
        HoistedClusterEpistasisTable::decode_wire_bytes(&forged_mono).is_err(),
        "Monomorphic active columns must fail closed at decode_wire_bytes"
    );

    // (h) Bits set only at row indices >= sampled_rows (monomorphic on active rows 0..sampled_rows;
    //     sampled_rows is at header bytes 6..8)
    let mut bad_tail_bits = wire_dual;
    bad_tail_bits[6..8].copy_from_slice(&2u16.to_le_bytes());
    for slot_idx in 0..nnz_masks {
        let s_off = PVEP_HEADER_BYTES + slot_idx * words_per_mask * 8;
        let mut w0 =
            u64::from_le_bytes(bad_tail_bits[s_off..s_off + 8].try_into().expect("8 bytes"));
        w0 &= !0b11u64;
        bad_tail_bits[s_off..s_off + 8].copy_from_slice(&w0.to_le_bytes());
    }
    assert!(
        HoistedClusterEpistasisTable::decode_wire_bytes(&bad_tail_bits).is_err(),
        "Tail bits >= sampled_rows must not fool polymorphism check"
    );

    // (j) has_potts_cols set when nnz_masks == 0 must fail closed
    let mut zero_masks_table = base_hi;
    zero_masks_table
        .col_residue_masks
        .fill([SampledRowBitmask::default(); 21]);
    let forged_zero_nnz =
        forge_solved_potts_on_abstained_wire(zero_masks_table.encode_wire_bytes(), c_len);
    assert!(
        HoistedClusterEpistasisTable::decode_wire_bytes(&forged_zero_nnz).is_err(),
        "PVEP v5 with has_potts_cols and nnz_masks == 0 must fail closed"
    );
}

#[test]
fn test_pvep_v5_potts_k256_roundtrip_and_primal_cap_fail_closed() {
    let c_len = 260usize;
    let n_rows = 96usize;
    let mut flat = vec![0u8; n_rows * c_len];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; c_len];
    let mut state: u64 = 0x51A7_2560;
    for r in 0..n_rows {
        for c in 0..c_len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let aa = ((state >> 33) % 4) as u8;
            flat[r * c_len + c] = aa;
            masks[c][usize::from(aa)].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let centroid = vec![Residue::A; c_len];
    let dms = vec![[-1.0f32; 20]; c_len];
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows fit u16"),
        effective_neff: 128.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; c_len],
        dominant_residues: centroid,
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(7).expect("cid"),
            evaluated_seqs: u32::try_from(n_rows).expect("rows fit u32"),
            active_columns: 256,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_potts_from_flat_msa(
        &flat,
        n_rows,
        16,
        PottsSolverConfig {
            column_scope: PottsColumnScope::domain_window_0based(0, 255).expect("k256"),
            ..PottsSolverConfig::default()
        },
    );
    assert_eq!(table.potts_regime(), PottsSolverRegime::DualWoodbury);
    assert_eq!(
        table.potts_model().expect("solved").active_cols().len(),
        MAX_POTTS_ACTIVE_COLS
    );
    let wire = table.encode_wire_bytes();
    assert_eq!(u16::from_le_bytes([wire[44], wire[45]]), 256);
    assert_eq!(&wire[49..56], &[0u8; 7]);
    let decoded =
        HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("decode PVEP v6 K=256");
    assert_eq!(decoded, table);
    assert_eq!(
        decoded
            .potts_model()
            .expect("lazy K=256")
            .active_cols()
            .len(),
        256
    );

    // Forged PrimalCholesky with n_potts_cols = 256 (> 64) must fail closed
    let mut forged_primal = wire;
    forged_primal[48] = PottsSolverRegime::PrimalCholesky as u8;
    assert!(HoistedClusterEpistasisTable::decode_wire_bytes(&forged_primal).is_err());
}

#[test]
fn test_gemme_multidomain_aligned_domain_scope_recovers_partial_domain_homologs() {
    // 200-aa multi-domain query: domain A [0..40], linker/domain B [40..200].
    // Homologs:
    //  - 4 full-length diverged homologs covering [0..200] (50% id everywhere, never mutating col 5 to V)
    //  - 12 single-domain homologs covering strictly domain A [0..40] (95% id on domain A, carrying A->V at col 5!)
    //  - 4 tiny 5-aa fragment homologs covering [0..5] carrying A->W at col 5 (must be rejected by min_aligned_cols!)
    let c_len = 200usize;
    let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
    let q_bytes: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

    let mut flat = Vec::new();
    flat.extend_from_slice(&q_bytes);
    // 32 full-length diverged homologs (~50% id everywhere, broad non-WT coverage across all 200 cols
    // so active_cols.len() == 200 and observed_landscape_frac is high, while never substituting col 5 to V, W, or Y).
    for r in 0..32usize {
        let mut row = q_bytes.clone();
        for col in 0..c_len {
            if (col + r) % 2 == 0 {
                row[col] =
                    (q_bytes[col] + 1 + u8::try_from((r * 7 + col * 3) % 17).expect("r")) % 20;
            }
        }
        // Keep col 5 strictly WT or A so V, W, and Y never appear in full-length rows.
        row[5] = if r % 4 == 0 {
            Residue::A.as_u8()
        } else {
            q_bytes[5]
        };
        flat.extend_from_slice(&row);
    }
    // 12 domain-A-only homologs (60 aligned cols >= 50 floor, ~95% id on domain A, carrying V at col 5)
    for r in 0..12usize {
        let mut row = vec![FLAT_MSA_GAP_BYTE; c_len];
        row[..60].copy_from_slice(&q_bytes[..60]);
        row[5] = Residue::V.as_u8();
        row[10 + (r % 45)] = (q_bytes[10 + (r % 45)] + 1) % 20;
        flat.extend_from_slice(&row);
    }
    // 4 tiny 6-aa fragments carrying W at col 5 (6 < min_aligned_cols = 30 -> rejected!)
    for _ in 0..4 {
        let mut row = vec![FLAT_MSA_GAP_BYTE; c_len];
        row[..6].copy_from_slice(&q_bytes[..6]);
        row[5] = Residue::W.as_u8();
        flat.extend_from_slice(&row);
    }
    let n_rows = flat.len() / c_len;

    let res_aligned = compute_gemme_epistasis_from_flat_msa_with_scope(
        &centroid,
        &flat,
        n_rows,
        30.0,
        GemmeDistanceScope::AlignedDomainColumns,
    )
    .expect("aligned GEMME");
    let res_full = compute_gemme_epistasis_from_flat_msa_with_scope(
        &centroid,
        &flat,
        n_rows,
        30.0,
        GemmeDistanceScope::FullQuery,
    )
    .expect("full-query GEMME");

    // Under AlignedDomainColumns, V at col 5 (observed in 12 close domain-A homologs) must score
    // strictly better than fragment-only W (which must match completely unobserved Y bit-for-bit!)
    // and strictly better than FullQuery (which drops all 12 domain-A homologs because 40 < 100!).
    let epi_v_aligned = res_aligned.dms_delta_e_epistatic[5][Residue::V.as_usize()];
    let epi_w_aligned = res_aligned.dms_delta_e_epistatic[5][Residue::W.as_usize()];
    let epi_y_aligned = res_aligned.dms_delta_e_epistatic[5][Residue::Y.as_usize()];
    let epi_v_full = res_full.dms_delta_e_epistatic[5][Residue::V.as_usize()];
    assert!(
        (epi_w_aligned - epi_y_aligned).abs() < 1e-6,
        "Tiny 6-aa fragment W ({epi_w_aligned}) must be rejected identically to unobserved Y ({epi_y_aligned})"
    );
    assert!(
        epi_v_aligned > epi_w_aligned + 0.05,
        "AlignedDomainColumns must reward close domain-A V ({epi_v_aligned}) over fragment-only W ({epi_w_aligned})"
    );
    assert!(
        epi_v_aligned > epi_v_full + 0.05,
        "AlignedDomainColumns ({epi_v_aligned}) must rescue domain-A V dropped by FullQuery ({epi_v_full})"
    );
}

#[test]
fn test_mpnn_ensemble_scale_notin_equivalence_wt_zero_and_indel_preservation() {
    let cid = ClusterId::new(11).expect("cid");
    let n = 10usize;
    let centroid = vec![Residue::A; n];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n];
    for r in 0..80 {
        for col in &mut masks {
            col[Residue::A.as_usize()].set(r);
            col[NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[0.0_f32; 20]; n];
    let mut mpnn = vec![[0.0_f32; 20]; n];
    for i in 0..n {
        for a in 0..20 {
            if a == Residue::A.as_usize() {
                dms[i][a] = 0.25; // Non-zero WT baseline to test WT-rebasing
                mpnn[i][a] = 0.0;
            } else {
                dms[i][a] = -0.3 * (a as f32) - 0.1 * (i as f32);
                mpnn[i][a] = -0.15 * ((a * 3 + i) % 17) as f32;
            }
        }
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 80,
        effective_neff: 80.0,
        col_residue_masks: masks,
        dms_delta_e: dms.clone(),
        ultraconserved_flags: vec![false; n],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 80,
            active_columns: 10,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: None,
    })
    .expect("valid ensemble scale");
    assert!(scale.alpha > 0.0 && scale.alpha.is_finite());

    // Exact weighted convex-combination equivalence at site weight `w`:
    // `(1 - w) * msa + w * alpha * mpnn == sigma_msa * ((1 - w) * z_msa + w * z_mpnn)`.
    let w_neutral = scale.site_mpnn_weight(None);
    assert!(w_neutral > 0.0 && w_neutral < 1.0);
    let mut diffs = Vec::new();
    for i in 0..n {
        let wt_msa = dms[i][Residue::A.as_usize()];
        for a in 1..20 {
            let msa_rebased = dms[i][a] - wt_msa;
            let (ci, ce) = scale.combine_single_site(msa_rebased, 0.0, Some(mpnn[i][a]), None, 0.0);
            let ens = ci + ce;
            let expected = scale.sigma_msa
                * (f64::from(1.0 - w_neutral) * (f64::from(msa_rebased) / scale.sigma_msa)
                    + f64::from(w_neutral) * (f64::from(mpnn[i][a]) / scale.sigma_mpnn));
            diffs.push((f64::from(ens) - expected).abs());
        }
    }
    assert!(
        diffs.iter().all(|&d| d < 1e-4),
        "Scale-equalized adaptive ensemble must match weighted Notin z-combination"
    );

    // Exact WT zero-point
    let wt_msa = table.evaluate_construct_relative_to_parent_glocal(&centroid, &centroid);
    let wt_ens = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
        table: &table,
        scale,
        msa_summary: &wt_msa,
        query_residues: &centroid,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: None,
        site_safety: EpistasisSiteSafetyContext::default(),
    });
    assert_eq!(wt_ens.delta_e_total, 0.0);
    assert_eq!(wt_ens.mpnn_3d_delta_e, Some(0.0));
    assert_eq!(wt_ens.fitness_source, Some(FitnessSource::MsaPlusMpnn3d));

    // Zero-variance landscape must cleanly abstain (`None`)
    let zero_mpnn = vec![[0.0_f32; 20]; n];
    assert!(
        MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
            table: &table,
            ref_residues: &centroid,
            ref_to_col: &mapping,
            ref_to_mpnn_atom: &mapping,
            mpnn_ddg_nats: &zero_mpnn,
            atom_reliability: None,
        })
        .is_none()
    );
}

#[test]
fn test_mpnn_3d_only_batch_indel_monotonicity_and_orphan_dms() {
    let wt_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let wt: Vec<Residue> = wt_str.bytes().filter_map(Residue::from_ascii).collect();
    let n = wt.len();
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let mut mpnn = vec![[-1.2_f32; 20]; n];
    for (i, &aa) in wt.iter().enumerate() {
        mpnn[i][aa.as_usize()] = 0.0;
    }
    mpnn[5][Residue::E.as_usize()] = 0.85; // stabilizing substitution
    mpnn[10][Residue::P.as_usize()] = -3.0; // severely destabilizing buried-core hit
    let mut core_mask = vec![false; n];
    core_mask[10] = true;
    core_mask[20..25].fill(true);

    // 1. Orphan batch: WT beats core deletion, which beats unaligned outlier
    let mut del_core = wt_str.to_owned();
    del_core.replace_range(20..25, "");
    let batch = evaluate_mpnn_3d_only_batch(
        &wt,
        &mapping,
        &mpnn,
        Some(&core_mask),
        &[
            format!(">wt\n{wt_str}"),
            format!(">del_core\n{del_core}"),
            ">outlier\nGGGGGGGGGG".to_owned(),
        ],
    )
    .expect("orphan batch");
    assert_eq!(batch.meta.fitness_source, FitnessSource::Mpnn3dOnly);
    assert_eq!(batch.entries[0].construct_label, "wt");
    assert_eq!(batch.entries[0].composite_score, Some(0.0));
    assert_eq!(batch.entries[1].construct_label, "del_core");
    assert!(batch.entries[1].composite_score.expect("del") < -10.0);
    assert!(
        batch.entries[1]
            .primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("del") && s.contains(" (core, "))
    );
    assert_eq!(batch.entries[2].construct_label, "outlier");
    assert!(batch.entries[2].status.is_outlier());
    assert!(batch.entries[2].effect_class.is_none());

    // 2. Orphan DMS: centroid_col == None, locked_positions empty, fitness_source == Mpnn3dOnly
    let dms = scan_windowed_dms_mpnn_3d_only(&wt, &mapping, &mpnn, 1, 12, 8).expect("orphan dms");
    assert_eq!(dms.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    assert!(dms.centroid_span.is_none());
    assert!(dms.locked_positions.is_empty());
    assert_eq!(dms.top_single_mutants[0].mutation_code, "I6E");
    assert!(dms.top_single_mutants[0].centroid_col.is_none());
    assert_eq!(
        dms.top_single_mutants[0].construct_pos,
        ConstructPos1::new(6)
    );

    // 3. Domain source join lattice
    assert_eq!(
        FitnessSource::join_domain_sources(
            Some(FitnessSource::MsaOnly),
            Some(FitnessSource::MsaOnly)
        ),
        Some(FitnessSource::MsaOnly)
    );
    assert_eq!(
        FitnessSource::join_domain_sources(
            Some(FitnessSource::Mpnn3dOnly),
            Some(FitnessSource::Mpnn3dOnly)
        ),
        Some(FitnessSource::Mpnn3dOnly)
    );
    assert_eq!(
        FitnessSource::join_domain_sources(
            Some(FitnessSource::MsaOnly),
            Some(FitnessSource::Mpnn3dOnly)
        ),
        Some(FitnessSource::MsaPlusMpnn3d)
    );
}

#[test]
fn rm145_wave2_r1_mpnn_3d_only_terminal_truncation_and_partial_3d_batch_pairwise_residual() {
    // 1. Terminal truncation of a modeled `.p3d` core MUST NOT short-circuit to 0.0 / NearlyNeutral
    //    even when `mutated_positions == 0` and `pct_id == 100%` (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
    let full_str =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE";
    let full: Vec<Residue> = full_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let trunc_c = &full[..full.len() - 18]; // 68/86 = 79.1% >= 75% cov, 100% ID, 18 aa C-term cut
    let mapping: Vec<Option<usize>> = (0..full.len()).map(Some).collect();
    let mpnn = vec![[0.0_f32; 20]; full.len()];
    let mut core_mask = vec![false; full.len()];
    core_mask[full.len() - 18..].fill(true);

    let trunc_res = evaluate_mpnn_3d_only_construct(
        trunc_c,
        &full,
        &mapping,
        &mpnn,
        Some(&core_mask),
        Some("1SYN_A".to_owned()),
    );
    assert_eq!(trunc_res.summary.mutated_positions, 0);
    assert!(
        trunc_res.summary.delta_e_total < -1.0,
        "18-aa core terminal truncation must incur negative delta_e_total, got {}",
        trunc_res.summary.delta_e_total
    );
    assert_eq!(
        trunc_res.summary.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
}

#[test]
fn rm145_wave2_r1_partial_3d_batch_preserves_unmodeled_pairwise_residual() {
    // Partial-3D batch scoring (`adjust_batch_scores_with_mpnn`) must weight pairwise epistatic
    // residual strictly by `mapped_pair_frac` when `mapped_sub_sites >= 2` and preserve 100% of
    // MSA pairwise residual when mutated batch sites are unmodeled in 3D (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
    let (table, centroid, _wt_str) = build_core_and_loop_hmm_fixture();
    let mut col_to_atom: Vec<Option<usize>> = (0..centroid.len()).map(Some).collect();
    col_to_atom[2] = None;
    col_to_atom[3] = None;
    let mut mpnn_grid = vec![[0.0_f32; 20]; centroid.len()];
    for (p, row) in mpnn_grid.iter_mut().enumerate() {
        for (a, slot) in row.iter_mut().enumerate() {
            if a != centroid[p].as_usize() {
                *slot = -0.5 - ((p % 5) as f32) * 0.25;
            }
        }
    }
    let neutral_b = SiteFusionReliability::NEUTRAL.burial_prior();
    let scale = MpnnEnsembleScale {
        alpha: 1.5,
        sigma_msa: 1.5,
        sigma_mpnn: 1.0,
        shared_pairs: 100,
        mapped_positions: 48,
        total_aligned_positions: 50,
        // Choose `eff_neff` so `r_MSA == b_burial(12)` -> `w_MPNN == 0.50` identically.
        msa_context: MsaFusionContext::new_sanitized(
            ADAPTIVE_FUSION_NEFF_HALF_SAT * neutral_b / (1.0 - neutral_b),
            1.0,
        ),
        gemme_w_epi: 0.0,
    };
    let mpnn_ctx = BatchMpnnContext {
        col_to_mpnn_atom: &col_to_atom,
        ref_to_mpnn_atom: None,
        ddg_log_odds: &mpnn_grid,
        scale,
        atom_reliability: None,
        model_label: None,
        site_safety: EpistasisSiteSafetyContext::default(),
    };

    let alt_ne = |r: Residue| {
        if r == Residue::W {
            Residue::A
        } else {
            Residue::W
        }
    };

    // Case A: Both mutated sites (cols 2 & 3) are unmodeled in 3D -> 100% of pairwise residual preserved.
    let mut at_col_unmodeled: Vec<Option<Residue>> = centroid.iter().copied().map(Some).collect();
    at_col_unmodeled[2] = Some(alt_ne(centroid[2]));
    at_col_unmodeled[3] = Some(alt_ne(centroid[3]));
    let out_unmodeled =
        table.adjust_batch_scores_with_mpnn(&at_col_unmodeled, -3.0, -2.4, mpnn_ctx);
    let (epi_unmodeled, raw_mpnn_unmodeled) = (out_unmodeled.adj_epi, out_unmodeled.mpnn_raw_nats);
    assert!(
        (epi_unmodeled - (-2.4)).abs() < 1e-5,
        "Unmodeled 3D mutated pair must keep 100% MSA pairwise residual (-2.4), got {epi_unmodeled}"
    );
    assert_eq!(raw_mpnn_unmodeled, 0.0);

    // Case B: One mapped (col 5) + one unmodeled (col 2) -> mapped_sub_sites = 1 < 2 -> 0% pairwise halving.
    let mut at_col_mixed: Vec<Option<Residue>> = centroid.iter().copied().map(Some).collect();
    at_col_mixed[2] = Some(alt_ne(centroid[2]));
    at_col_mixed[5] = Some(alt_ne(centroid[5]));
    let epi_mixed = table
        .adjust_batch_scores_with_mpnn(&at_col_mixed, -3.0, -2.4, mpnn_ctx)
        .adj_epi;
    assert!(
        (epi_mixed - (-2.4)).abs() < 1e-5,
        "Mixed 1-mapped + 1-unmodeled pair must not halve pairwise residual (-2.4), got {epi_mixed}"
    );

    // Case C: Both mutated sites (cols 5 & 6) are mapped in 3D -> mapped_pair_frac = 1.0 -> 50% halved.
    let mut at_col_mapped: Vec<Option<Residue>> = centroid.iter().copied().map(Some).collect();
    at_col_mapped[5] = Some(alt_ne(centroid[5]));
    at_col_mapped[6] = Some(alt_ne(centroid[6]));
    let out_mapped = table.adjust_batch_scores_with_mpnn(&at_col_mapped, -3.0, -2.4, mpnn_ctx);
    let (epi_mapped, raw_mpnn_mapped) = (out_mapped.adj_epi, out_mapped.mpnn_raw_nats);
    assert!(
        (epi_mapped - (-1.2)).abs() < 1e-5,
        "Fully mapped 3D pair must halve pairwise residual (-2.4 -> -1.2), got {epi_mapped}"
    );
    assert!(raw_mpnn_mapped < 0.0);
}

#[test]
fn rw3_attenuate_terminal_idr_deletion_strict_monotonicity_and_bounds() {
    assert_eq!(attenuate_terminal_idr_deletion(0.0), 0.0);
    assert_eq!(attenuate_terminal_idr_deletion(5.0), 0.0);
    assert_eq!(attenuate_terminal_idr_deletion(f32::NAN), 0.0);
    assert_eq!(attenuate_terminal_idr_deletion(f32::NEG_INFINITY), 0.0);

    let mut prev = 0.0_f32;
    for step in 1..=200 {
        let p = -(step as f32);
        let y = attenuate_terminal_idr_deletion(p);
        assert!(
            y < prev,
            "attenuate_terminal_idr_deletion must be strictly monotonic: f({p})={y} >= prev={prev}"
        );
        assert!(
            y > -0.45 && y < 0.0,
            "f({p})={y} must remain strictly within (-0.45, 0.0)"
        );
        prev = y;
    }
    // Both single-terminus and simultaneous two-terminus IDR truncations remain NearlyNeutral (> -1.0).
    assert!(2.0 * attenuate_terminal_idr_deletion(-200.0) > -0.90);
}

fn build_rw3_kras_test_table(
    wt: &[Residue],
    n_prefix: &str,
    centroid_first_aa: Option<Residue>,
) -> (HoistedClusterEpistasisTable, usize) {
    let mut centroid = parse_test_aa(n_prefix);
    let core_offset = centroid.len();
    centroid.extend_from_slice(wt);
    if let Some(first) = centroid_first_aa {
        centroid[core_offset] = first;
    }
    let n_cols = centroid.len();
    let alts = [Residue::A, Residue::I, Residue::L, Residue::V];
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for row_idx in 0..48usize {
        for (c, &aa) in centroid.iter().enumerate() {
            let effective = if c == core_offset + 25 + (row_idx % 20) {
                alts[row_idx % 4]
            } else if row_idx % 3 == 0 && c == core_offset + 85 + (row_idx % 10) {
                Residue::S
            } else {
                aa
            };
            masks[c][effective.as_usize()].set(row_idx);
            masks[c][NON_GAP_BITMASK_SLOT].set(row_idx);
        }
    }
    let mut dms = vec![[-6.0f32; 20]; n_cols];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    let dom = centroid.clone();
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid,
        sampled_rows: 48,
        effective_neff: 48.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; n_cols],
        dominant_residues: dom,
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(1).expect("cid"),
            evaluated_seqs: 48,
            active_columns: u16::try_from(n_cols).expect("u16"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    });
    (table, core_offset)
}

fn build_rw3_kras_panel() -> (Vec<Residue>, Vec<String>) {
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let base_core =
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC";
    let base_tail = "VFAINNTKSFEDIHHYREQK";
    let wt_str = format!("{base_core}{base_tail}");
    let wt = parse_test_aa(&wt_str);
    let his6_tev_wt = format!("MGSSHHHHHHSSGENLYFQS{}", &wt_str[1..]);
    let mut g12d = wt.clone();
    g12d[11] = Residue::D;
    let mut k16a = wt.clone();
    k16a[15] = Residue::A;
    let mut s17n = wt.clone();
    s17n[16] = Residue::N;
    let panel = vec![
        format!("wt:{wt_str}"),
        format!("his6_tev_wt:{his6_tev_wt}"),
        format!("idr_crop_1_80:{}", &wt_str[..80]),
        format!("g12d:{}", to_str(&g12d)),
        format!("s17n:{}", to_str(&s17n)),
        format!("k16a:{}", to_str(&k16a)),
        format!("core_cut_1_60:{}", &wt_str[..60]),
        format!("untagged_del_met1:{}", &wt_str[1..]),
    ];
    (wt, panel)
}

#[test]
fn rw3_batch_kras_panel_msa_and_msa_plus_mpnn_invariants() {
    let (wt, panel) = build_rw3_kras_panel();
    for (case_label, n_prefix, c0_override, with_mpnn) in [
        ("centroid_met", "", None, false),
        ("centroid_non_met", "", Some(Residue::L), false),
        ("n_extended_centroid", "ACDEFGHIKL", None, false),
        ("msa_plus_mpnn3d", "", None, true),
    ] {
        let (table, core_off) = build_rw3_kras_test_table(&wt, n_prefix, c0_override);
        let col_to_atom: Vec<Option<usize>> =
            (0..table.centroid_residues.len()).map(Some).collect();
        let mut ddg_grid = vec![[0.0_f32; 20]; table.centroid_residues.len()];
        for (c, row) in ddg_grid.iter_mut().enumerate() {
            for (aa, slot) in row.iter_mut().enumerate() {
                if aa != table.centroid_residues[c].as_usize() {
                    *slot = -2.5;
                }
            }
        }
        let mpnn_ctx = with_mpnn.then_some(BatchMpnnContext {
            col_to_mpnn_atom: &col_to_atom,
            ref_to_mpnn_atom: None,
            ddg_log_odds: &ddg_grid,
            scale: MpnnEnsembleScale {
                alpha: 1.0,
                sigma_msa: 1.0,
                sigma_mpnn: 1.0,
                shared_pairs: 100,
                mapped_positions: table.centroid_residues.len(),
                total_aligned_positions: table.centroid_residues.len(),
                msa_context: MsaFusionContext::new_sanitized(table.effective_neff, 1.0),
                gemme_w_epi: 0.0,
            },
            atom_reliability: None,
            model_label: None,
            site_safety: EpistasisSiteSafetyContext::default(),
        });
        let lb = table
            .evaluate_construct_batch_with_options(
                &panel,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ContextualParent(&wt),
                    reference_envelope: table.aligned_centroid_envelope(&wt),
                    mpnn_context: mpnn_ctx,
                    indel_3d_context: None,
                    parent_folded_core_cols: super::types::span0_from_inclusive(
                        core_off,
                        core_off + 79,
                    ),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("batch");
        let by = |name: &str| {
            lb.entries
                .iter()
                .find(|e| e.construct_label == name)
                .unwrap_or_else(|| panic!("{case_label}: missing {name}"))
        };
        assert_eq!(lb.meta.ranking_mode, BatchRankingMode::ParentAnchored);
        let (r_wt, r_tag, r_idr) = (by("wt"), by("his6_tev_wt"), by("idr_crop_1_80"));
        assert!((r_wt.composite_score.expect("wt") - 0.0).abs() < 1e-6);
        assert!((r_tag.composite_score.expect("tag") - 0.0).abs() < 1e-6);
        assert_eq!(r_tag.msa_delta_e, r_wt.msa_delta_e);
        assert_eq!(r_tag.delta_e_epistatic, r_wt.delta_e_epistatic);
        assert_eq!(
            r_tag.ultraconserved_violations,
            r_wt.ultraconserved_violations
        );
        assert_eq!(r_tag.mutated_sites, 0);
        assert_eq!(r_wt.primary_edit.as_deref(), None);
        assert_eq!(r_tag.primary_edit.as_deref(), None);
        assert_eq!(
            r_tag.effect_class,
            Some(MutationalEffectClass::NearlyNeutral)
        );
        let idr_score = r_idr.composite_score.expect("idr");
        assert!(idr_score < 0.0 && idr_score > -0.45);
        assert_eq!(
            r_idr.effect_class,
            Some(MutationalEffectClass::NearlyNeutral)
        );
        for worse in ["g12d", "s17n", "k16a", "core_cut_1_60", "untagged_del_met1"] {
            assert!(idr_score > by(worse).composite_score.expect(worse));
        }
        assert!(
            by("untagged_del_met1")
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious)
        );
        assert!(
            by("core_cut_1_60")
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious)
        );
    }
}

#[test]
fn rw3_batch_kras_divergent_ortholog_fallback_and_mpnn3d_only_parity() {
    let to_str = |r: &[Residue]| -> String { r.iter().map(|x| x.to_char()).collect() };
    let (wt, panel) = build_rw3_kras_panel();

    // Divergent ortholog panel (< 90% shared+internal identity) MUST still route to DivergentOrtholog.
    let (table_div, _) = build_rw3_kras_test_table(&wt, "", None);
    let mut ortho_a = wt.clone();
    let mut ortho_b = wt.clone();
    for i in (0..wt.len()).step_by(5) {
        ortho_a[i] = if wt[i] == Residue::A {
            Residue::V
        } else {
            Residue::A
        };
        ortho_b[i] = if wt[i] == Residue::G {
            Residue::S
        } else {
            Residue::G
        };
    }
    let lb_div = table_div
        .evaluate_construct_batch_with_options(
            &[
                format!("ortho_a:{}", to_str(&ortho_a)),
                format!("ortho_b:{}", to_str(&ortho_b)),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&wt),
                reference_envelope: table_div.aligned_centroid_envelope(&wt),
                ..BatchEvalOptions::default()
            },
        )
        .expect("divergent ortholog panel");
    assert_eq!(
        lb_div.meta.ranking_mode,
        BatchRankingMode::DivergentOrtholog
    );
    assert!(lb_div.entries.iter().all(|e| e.effect_class.is_none()));

    // Mpnn3dOnly parity: His6-TEV-WT ties WT at 0.00, IDR crop is attenuated NearlyNeutral,
    // core-cutting crop & untagged ΔMet1 stay Destabilizing.
    let ref_to_atom: Vec<Option<usize>> = (0..wt.len()).map(Some).collect();
    let mut mpnn_ddg = vec![[0.0_f32; 20]; wt.len()];
    for (i, row) in mpnn_ddg.iter_mut().enumerate() {
        for (a, slot) in row.iter_mut().enumerate() {
            if a != wt[i].as_usize() {
                *slot = -3.0;
            }
        }
    }
    let mut buried_mask = vec![false; wt.len()];
    for slot in &mut buried_mask[..80] {
        *slot = true;
    }
    let lb_mpnn = evaluate_mpnn_3d_only_batch_with_options(
        &wt,
        &ref_to_atom,
        &mpnn_ddg,
        Some(&buried_mask),
        &panel,
        super::types::span0_from_inclusive(0, 79),
    )
    .expect("mpnn 3d only batch");
    let by_m = |name: &str| {
        lb_mpnn
            .entries
            .iter()
            .find(|e| e.construct_label == name)
            .expect("mpnn row")
    };
    assert_eq!(lb_mpnn.meta.ranking_mode, BatchRankingMode::ParentAnchored);
    assert!(by_m("his6_tev_wt").composite_score.expect("wt").abs() < 1e-6);
    assert_eq!(by_m("his6_tev_wt").mutated_sites, 0);
    assert_eq!(by_m("his6_tev_wt").primary_edit.as_deref(), None);
    assert_eq!(
        by_m("idr_crop_1_80").effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    let mpnn_idr = by_m("idr_crop_1_80").composite_score.expect("idr");
    assert!(mpnn_idr > -0.45 && mpnn_idr < 0.0);
    assert_eq!(
        by_m("core_cut_1_60").effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    assert_eq!(
        by_m("untagged_del_met1").effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
}

#[test]
fn audit_ki14_4state_mutational_effect_class_matrix() {
    // 1. MsaOnly (no 3D confirmation) -> evolutionarily_intolerant (never destabilizing_3d).
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-3.2, None, false),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    // 2. Conserved DNA-contact / functional site (e.g. p53 R248Q): strong negative MSA ΔE,
    //    neutral/mild 3D MPNN (>= -1.0) -> evolutionarily_intolerant.
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-3.197, Some(-0.2), false),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-2.0, Some(-1.0), false),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    // 3. Buried core unfolding (e.g. p53 R175H / C176F): negative ΔE AND mpnn_3d < -1.0 -> destabilizing_3d.
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-4.116, Some(-2.4), false),
        MutationalEffectClass::Destabilizing3d
    );
    // 4. Pure Mpnn3dOnly mode -> destabilizing_3d even when raw mpnn_3d_delta_e is None (3D indel).
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-1.5, None, true),
        MutationalEffectClass::Destabilizing3d
    );
    // 5. Boundary, unconditional 3D MPNN destabilization, disulfide guardrail & NaN fail-closed checks.
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-1.0, Some(-3.0), false),
        MutationalEffectClass::Destabilizing3d
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(0.8, Some(-1.075), false),
        MutationalEffectClass::Destabilizing3d
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-1.0, Some(-1.0), false),
        MutationalEffectClass::NearlyNeutral
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-1.0, Some(f32::NEG_INFINITY), false),
        MutationalEffectClass::NearlyNeutral
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(0.5, Some(0.0), false),
        MutationalEffectClass::NearlyNeutral
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(0.51, None, false),
        MutationalEffectClass::Beneficial
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(f32::NAN, Some(-5.0), false),
        MutationalEffectClass::NearlyNeutral
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(f32::INFINITY, Some(-5.0), false),
        MutationalEffectClass::NearlyNeutral
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-2.5, Some(f32::NAN), false),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    assert_eq!(
        MutationalEffectClass::from_delta_e_and_mpnn(-2.5, Some(f32::NEG_INFINITY), false),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    assert_eq!(
        MutationalEffectClass::Beneficial.with_3d_disulfide_break(true),
        MutationalEffectClass::Destabilizing3d
    );
    assert_eq!(
        MutationalEffectClass::NearlyNeutral.with_3d_disulfide_break(true),
        MutationalEffectClass::Destabilizing3d
    );
    assert_eq!(
        MutationalEffectClass::Beneficial.with_3d_disulfide_break(false),
        MutationalEffectClass::Beneficial
    );
    // 6. Ordering (.min() preserves worst deleterious class), wire strings, and is_deleterious().
    assert!(
        MutationalEffectClass::Destabilizing3d < MutationalEffectClass::EvolutionarilyIntolerant
    );
    assert!(MutationalEffectClass::EvolutionarilyIntolerant < MutationalEffectClass::NearlyNeutral);
    assert!(MutationalEffectClass::NearlyNeutral < MutationalEffectClass::Beneficial);
    assert!(MutationalEffectClass::Destabilizing3d.is_deleterious());
    assert!(MutationalEffectClass::EvolutionarilyIntolerant.is_deleterious());
    assert!(!MutationalEffectClass::NearlyNeutral.is_deleterious());
    assert!(!MutationalEffectClass::Beneficial.is_deleterious());
    assert_eq!(
        MutationalEffectClass::Destabilizing3d.as_str(),
        "destabilizing_3d"
    );
    assert_eq!(
        MutationalEffectClass::EvolutionarilyIntolerant.as_str(),
        "evolutionarily_intolerant"
    );
}

fn build_rw1_coupled_dms_table() -> (Vec<Residue>, HoistedClusterEpistasisTable) {
    // 12-col MSA where cols 0..8 are tightly coevolving (28 pairs > MAX_WINDOW_DOUBLE_PAIRS=24)
    // and cols 8..12 are independently coevolving mutable pairs.
    let m = 12usize;
    let centroid: Vec<Residue> = b"ACDEFGHIKLMN"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut masks = vec![[SampledRowBitmask::default(); 21]; m];
    for row in 0..120usize {
        let mut s = centroid.clone();
        if row % 2 == 1 {
            for (col, slot) in s.iter_mut().enumerate().take(8) {
                *slot = if col % 2 == 0 { Residue::V } else { Residue::I };
            }
        }
        if row % 3 == 0 {
            s[8..12].copy_from_slice(&[Residue::R, Residue::E, Residue::Q, Residue::S]);
        } else if row % 3 == 1 {
            s[8..12].copy_from_slice(&[Residue::D, Residue::K, Residue::N, Residue::T]);
        }
        for (c, &aa) in s.iter().enumerate() {
            masks[c][aa.as_usize()].set(row);
            masks[c][NON_GAP_BITMASK_SLOT].set(row);
        }
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 120,
        effective_neff: 120.0,
        col_residue_masks: masks,
        dms_delta_e: vec![[-0.2_f32; 20]; m],
        ultraconserved_flags: vec![false; m],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(1).expect("cid"),
            evaluated_seqs: 120,
            active_columns: 12,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    (centroid, table)
}

#[test]
fn rw1_dms_mutable_only_singles_doubles_prefilter_over_24_and_mpnn_3d_only() {
    let (centroid, table) = build_rw1_coupled_dms_table();
    let m = centroid.len();
    let mut pocket_lock = vec![false; m];
    pocket_lock[0..8].fill(true);

    // 1. Mixed window (1..=12): locked cols 1..=8 excluded from BOTH singles and doubles, AND
    //    pre-cap filtering preserves mutable double mutants on cols 9..=12 despite 28 locked pairs!
    //    Introduce one suboptimal residue at mutable col 10 (index 9) so stabilizing singles (> 0.0)
    //    surface alongside the coupled double mutants on cols 9..=12.
    let mut query_mixed = centroid.clone();
    query_mixed[9] = if centroid[9] == Residue::W {
        Residue::P
    } else {
        Residue::W
    };
    let rep = table
        .scan_windowed_dms_with_extra_locks(Some(&query_mixed), 1, 12, 16, Some(&pocket_lock))
        .expect("dms mixed");
    assert_eq!(rep.locked_columns_count, 8);
    assert_eq!(rep.mutable_columns_count, 4);
    assert_eq!(rep.locked_positions, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(!rep.top_single_mutants.is_empty());
    assert!(rep.top_single_mutants.iter().all(|e| {
        !e.ultraconserved
            && e.composite_score > 0.0
            && e.construct_pos.is_some_and(|p| p.get() >= 9)
    }));

    // 2. 100%-locked window (1..=8): returns empty top lists cleanly with exact lock mask.
    let rep_all_locked = table
        .scan_windowed_dms_with_extra_locks(Some(&centroid), 1, 8, 16, Some(&pocket_lock))
        .expect("dms all locked");
    assert_eq!(rep_all_locked.locked_columns_count, 8);
    assert_eq!(rep_all_locked.mutable_columns_count, 0);
    assert_eq!(rep_all_locked.evaluated_single_mutants, 0);
    assert!(rep_all_locked.top_single_mutants.is_empty());

    // 3. Orphan Mpnn3dOnly DMS with `extra_locked_construct_mask` also excludes locked columns.
    let mapping: Vec<Option<usize>> = (0..m).map(Some).collect();
    let mut mpnn = vec![[0.0_f32; 20]; m];
    // Make locked pos 3 (0-based 2) have a huge +5.0 score to prove it is strictly excluded.
    mpnn[2][Residue::W.as_usize()] = 5.0;
    mpnn[9][Residue::E.as_usize()] = 1.5;
    let rep_mpnn = scan_windowed_dms_mpnn_3d_only_with_extra_locks(
        &centroid,
        &mapping,
        &mpnn,
        1,
        12,
        8,
        Some(&pocket_lock),
    )
    .expect("mpnn orphan dms");
    assert_eq!(rep_mpnn.locked_columns_count, 8);
    assert_eq!(rep_mpnn.mutable_columns_count, 4);
    assert!(
        rep_mpnn
            .top_single_mutants
            .iter()
            .all(|e| e.construct_pos.is_some_and(|p| p.get() >= 9) && !e.ultraconserved)
    );
    assert_eq!(
        rep_mpnn.top_single_mutants[0].construct_pos,
        ConstructPos1::new(10)
    );
}

#[test]
fn rm153_adaptive_mpnn_weight_monotonicity_in_msa_and_burial() {
    let buried_ordered = SiteFusionReliability {
        hse_up: 18,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        ..SiteFusionReliability::NEUTRAL
    };

    // 1. Strict monotonicity in eff_neff: eff_neff -> 0 approaches w_MPNN = 1.0, strictly decreasing.
    assert_eq!(
        adaptive_mpnn_weight(MsaFusionContext::new_sanitized(0.0, 1.0), buried_ordered),
        1.0
    );
    let mut prev_w = 1.0_f32;
    for neff in [1.0_f32, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0] {
        let w = adaptive_mpnn_weight(MsaFusionContext::new_sanitized(neff, 1.0), buried_ordered);
        assert!(
            w < prev_w && w > 0.0,
            "w_MPNN must strictly decrease with eff_neff: neff={neff}, w={w}, prev={prev_w}"
        );
        prev_w = w;
    }

    // 2. Strict monotonicity in wt_id_frac: wt_id -> 0 approaches w_MPNN = 1.0.
    assert_eq!(
        adaptive_mpnn_weight(MsaFusionContext::new_sanitized(300.0, 0.0), buried_ordered),
        1.0
    );
    prev_w = 1.0_f32;
    for wt_id in [0.15_f32, 0.30, 0.50, 0.70, 0.90, 1.0] {
        let w = adaptive_mpnn_weight(
            MsaFusionContext::new_sanitized(300.0, wt_id),
            buried_ordered,
        );
        assert!(
            w < prev_w && w > 0.0,
            "w_MPNN must strictly decrease with wt_id_frac: wt_id={wt_id}, w={w}, prev={prev_w}"
        );
        prev_w = w;
    }

    // 3. Strict monotonicity in HSE-up burial (`RSALOR` / `ESCOTT` core > surface).
    let deep_msa = MsaFusionContext::new_sanitized(300.0, 1.0);
    let mut prev_h_w = 0.0_f32;
    for hse in [0u8, 4, 8, 12, 16, 20, 26] {
        let w = adaptive_mpnn_weight(
            deep_msa,
            SiteFusionReliability {
                hse_up: hse,
                confidence: SiteStructuralConfidence::ExperimentalOrdered,
                membrane: SiteMembraneContext::SOLUBLE,
                ..SiteFusionReliability::NEUTRAL
            },
        );
        assert!(
            w > prev_h_w && w < 1.0,
            "w_MPNN must strictly increase with hse_up: hse={hse}, w={w}, prev={prev_h_w}"
        );
        prev_h_w = w;
    }
}

#[test]
fn rm153_adaptive_mpnn_weight_plddt_sentinels_tm_and_fail_closed() {
    let deep_msa = MsaFusionContext::new_sanitized(300.0, 1.0);
    let mut prev_c = -1.0_f32;
    let mut prev_p_w = -1.0_f32;
    for raw_q in 0u8..=255 {
        let conf = SiteStructuralConfidence::PredictedPlddt(raw_q);
        let c = conf.confidence_factor();
        assert!(
            (0.0..=1.0).contains(&c) && c.is_finite(),
            "c_3D({raw_q})={c} out of [0, 1]"
        );
        let site = SiteFusionReliability {
            hse_up: 18,
            confidence: conf,
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
        let w = adaptive_mpnn_weight(deep_msa, site);
        if raw_q == 0 || raw_q > 100 {
            assert_eq!(c, 0.0, "raw_q={raw_q} must fail closed to c_3D = 0.0");
            assert_eq!(w, 0.0, "raw_q={raw_q} must fail closed to w_MPNN = 0.0");
        } else {
            assert!(
                c > prev_c && w > prev_p_w,
                "c_3D and w_MPNN must strictly increase on pLDDT 0..=100 at q={raw_q}"
            );
            prev_c = c;
            prev_p_w = w;
        }
    }
    assert_eq!(
        SiteStructuralConfidence::PredictedPlddt(100).confidence_factor(),
        1.0
    );

    // TM bilayer down-weight under deep MSA, converging to 1.0 at eff_neff == 0.
    let tm_site = SiteFusionReliability {
        hse_up: 16,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::TRANSMEMBRANE_HELIX,
        ..SiteFusionReliability::NEUTRAL
    };
    let sol_site = SiteFusionReliability {
        membrane: SiteMembraneContext::SOLUBLE,
        ..tm_site
    };
    assert!(
        adaptive_mpnn_weight(deep_msa, tm_site) < adaptive_mpnn_weight(deep_msa, sol_site) * 0.75
    );
    assert_eq!(adaptive_mpnn_weight(MsaFusionContext::ZERO, tm_site), 1.0);

    // Simultaneous zero reliability & non-finite inputs fail closed.
    let zero_plddt = SiteFusionReliability {
        hse_up: 18,
        confidence: SiteStructuralConfidence::PredictedPlddt(0),
        membrane: SiteMembraneContext::SOLUBLE,
        ..SiteFusionReliability::NEUTRAL
    };
    let sentinel_plddt = SiteFusionReliability {
        confidence: SiteStructuralConfidence::PredictedPlddt(255),
        ..zero_plddt
    };
    assert_eq!(
        adaptive_mpnn_weight(MsaFusionContext::ZERO, zero_plddt),
        0.0
    );
    assert_eq!(
        adaptive_mpnn_weight(MsaFusionContext::ZERO, sentinel_plddt),
        0.0
    );
    assert_eq!(
        adaptive_mpnn_weight(
            MsaFusionContext {
                eff_neff: f32::NAN,
                wt_id_frac: f32::INFINITY,
            },
            sol_site
        ),
        1.0
    );
    assert_eq!(
        adaptive_mpnn_weight(
            MsaFusionContext {
                eff_neff: -50.0,
                wt_id_frac: -0.5,
            },
            zero_plddt
        ),
        0.0
    );
}

fn build_rm153_synthetic_fixture(
    n: usize,
) -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<[f32; 20]>) {
    let cid = ClusterId::new(902).expect("cid");
    let centroid = vec![Residue::A; n];
    let masks = vec![[SampledRowBitmask::default(); 21]; n];
    let mut dms = vec![[0.0_f32; 20]; n];
    let mut mpnn = vec![[0.0_f32; 20]; n];
    for i in 0..n {
        for a in 0..20 {
            if a != Residue::A.as_usize() {
                dms[i][a] = -0.25 * (a as f32) - 0.1 * (i as f32);
                mpnn[i][a] = -0.18 * (((a * 5 + i * 3) % 19) + 1) as f32;
            }
        }
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 120,
        effective_neff: 120.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; n],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 120,
            active_columns: u16::try_from(n).expect("n fits u16"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    (table, centroid, mpnn)
}

#[test]
fn rm153_weighted_welford_zero_guard_and_scale_invariance() {
    let n = 12usize;
    let (table, centroid, mpnn) = build_rm153_synthetic_fixture(n);
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();

    // 1. Leading pLDDT == 0 N-terminal tail + folded core must NOT poison weighted Welford with NaN.
    let mut rel_leading_zero = vec![
        SiteFusionReliability {
            hse_up: 4,
            confidence: SiteStructuralConfidence::PredictedPlddt(0),
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
        n
    ];
    for slot in &mut rel_leading_zero[4..] {
        *slot = SiteFusionReliability {
            hse_up: 18,
            confidence: SiteStructuralConfidence::PredictedPlddt(92),
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
    }
    let scale_tail = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel_leading_zero),
    })
    .expect("leading zero-pLDDT tail must not NaN-poison calibration");
    assert!(scale_tail.alpha.is_finite() && scale_tail.alpha > 0.0);
    assert_eq!(scale_tail.shared_pairs, 8 * 19);

    // 2. Single positive-confidence residue (pLDDT=50) + zero-weight residues must abstain (`None`).
    let mut rel_single_site = vec![
        SiteFusionReliability {
            hse_up: 4,
            confidence: SiteStructuralConfidence::PredictedPlddt(0),
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
        n
    ];
    rel_single_site[5].confidence = SiteStructuralConfidence::PredictedPlddt(50);
    assert!(
        MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
            table: &table,
            ref_residues: &centroid,
            ref_to_col: &mapping,
            ref_to_mpnn_atom: &mapping,
            mpnn_ddg_nats: &mpnn,
            atom_reliability: Some(&rel_single_site),
        })
        .is_none()
    );

    // 3. Exact scale invariance under positive rescaling k * mpnn.
    let k = 3.75_f32;
    let mpnn_scaled: Vec<[f32; 20]> = mpnn
        .iter()
        .map(|row| core::array::from_fn(|j| row[j] * k))
        .collect();
    let scale_k = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn_scaled,
        atom_reliability: Some(&rel_leading_zero),
    })
    .expect("rescaled scale");
    assert!((scale_k.alpha * k - scale_tail.alpha).abs() < 1e-5);
}

fn build_rm153_leading_zero_reliability(n: usize) -> Vec<SiteFusionReliability> {
    let mut rel = vec![
        SiteFusionReliability {
            hse_up: 4,
            confidence: SiteStructuralConfidence::PredictedPlddt(0),
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
        n
    ];
    for slot in &mut rel[4..] {
        *slot = SiteFusionReliability {
            hse_up: 18,
            confidence: SiteStructuralConfidence::PredictedPlddt(92),
            membrane: SiteMembraneContext::SOLUBLE,
            ..SiteFusionReliability::NEUTRAL
        };
    }
    rel
}

#[test]
fn rm153_cross_surface_single_mutation_parity() {
    let n = 12usize;
    let (table, centroid, mpnn) = build_rm153_synthetic_fixture(n);
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let rel = build_rm153_leading_zero_reliability(n);
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
    })
    .expect("valid scale");

    let pos0 = 6usize;
    let pos1 = u16::try_from(pos0 + 1).expect("pos1 fits u16");
    let alt = Residue::W;
    let mut query = centroid.clone();
    query[pos0] = alt;
    let wt_ctx = table.prepare_wt_epistasis_context(&centroid);
    let (raw_indep, raw_epi) = table.site_delta_e_parts(pos0, alt);
    let (wt_indep, wt_epi) = table.site_delta_e_parts(pos0, centroid[pos0]);
    let (c_ind, c_epi) = scale.combine_single_site(
        raw_indep - wt_indep,
        raw_epi - wt_epi,
        Some(mpnn[pos0][alt.as_usize()]),
        Some(rel[pos0]),
        table.column_conservation(pos0),
    );
    let (wt_d_ind, wt_d_epi, _) = scale.combine_wt_delta_mutations(
        &WtDeltaMpnnInput {
            table: &table,
            wt_ctx: &wt_ctx,
            wt_residues: &centroid,
            ref_to_mpnn_atom: &mapping,
            mpnn_ddg_nats: &mpnn,
            atom_reliability: Some(&rel),
        },
        &[(pos0, alt)],
    );
    let msa_sum = table.evaluate_construct_relative_to_parent_glocal(&query, &centroid);
    let fit_ens = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
        table: &table,
        scale,
        msa_summary: &msa_sum,
        query_residues: &query,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
        site_safety: EpistasisSiteSafetyContext::default(),
    });
    let batch_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &mapping,
        ref_to_mpnn_atom: None,
        ddg_log_odds: &mpnn,
        atom_reliability: Some(&rel),
        model_label: None,
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let at_col: Vec<Option<Residue>> = query.iter().copied().map(Some).collect();
    let b_out = table.adjust_batch_scores_with_mpnn(
        &at_col,
        msa_sum.delta_e_indep,
        msa_sum.delta_e_epistatic,
        batch_ctx,
    );
    let (b_ind, b_epi) = (b_out.adj_indep, b_out.adj_epi);
    let dms_raw = table
        .sweep_window_single_mutants_unfiltered(
            Some(&centroid),
            pos1,
            pos1,
            WindowedDmsScanOptions {
                mpnn_context: Some(batch_ctx),
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("dms window raw");
    let dms_entry = dms_raw
        .iter()
        .find(|e| e.mut_aa == 'W')
        .expect("W entry in DMS window");
    let expected = c_ind + c_epi;
    assert!(((wt_d_ind + wt_d_epi) - expected).abs() < 1e-5);
    assert!((fit_ens.delta_e_total - expected).abs() < 1e-5);
    assert!(((b_ind + b_epi) - expected).abs() < 1e-5);
    assert!((dms_entry.composite_score - expected).abs() < 1e-5);
    let dms_rep = table
        .scan_windowed_dms_with_options(Some(&centroid), pos1, pos1, 20, None, Some(batch_ctx))
        .expect("dms window");
    assert_eq!(
        dms_rep.top_single_mutants.iter().any(|e| e.mut_aa == 'W'),
        expected > 0.0
    );
}

#[test]
fn rm153_unmapped_msa_column_fail_closed() {
    let n = 12usize;
    let (table, centroid, mpnn) = build_rm153_synthetic_fixture(n);
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let rel = build_rm153_leading_zero_reliability(n);
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
    })
    .expect("valid scale");

    let mut ext_wt = vec![Residue::A; n + 2];
    ext_wt[0] = Residue::M;
    let ext_ctx = table.prepare_wt_epistasis_context(&ext_wt);
    let u_pos = (0..ext_wt.len())
        .find(|&p| ext_ctx.construct_pos_to_col(p).is_none())
        .expect("at least one unmapped prefix/suffix position");
    let mut ext_to_atom = vec![None; ext_wt.len()];
    ext_to_atom[u_pos] = Some(0); // pLDDT == 0
    let (zero_i, zero_e, _) = scale.combine_wt_delta_mutations(
        &WtDeltaMpnnInput {
            table: &table,
            wt_ctx: &ext_ctx,
            wt_residues: &ext_wt,
            ref_to_mpnn_atom: &ext_to_atom,
            mpnn_ddg_nats: &mpnn,
            atom_reliability: Some(&rel),
        },
        &[(u_pos, Residue::W)],
    );
    assert_eq!(zero_i, 0.0);
    assert_eq!(zero_e, 0.0);

    ext_to_atom[u_pos] = Some(6); // pLDDT == 92
    let (fold_i, fold_e, _) = scale.combine_wt_delta_mutations(
        &WtDeltaMpnnInput {
            table: &table,
            wt_ctx: &ext_ctx,
            wt_residues: &ext_wt,
            ref_to_mpnn_atom: &ext_to_atom,
            mpnn_ddg_nats: &mpnn,
            atom_reliability: Some(&rel),
        },
        &[(u_pos, Residue::W)],
    );
    let rel_ddg = mpnn[6][Residue::W.as_usize()] - mpnn[6][ext_wt[u_pos].as_usize()];
    assert!((fold_i - scale.alpha * rel_ddg).abs() < 1e-5);
    assert_eq!(fold_e, 0.0);
}

#[test]
fn rm153_conservation_partition_protects_exposed_hotspots_and_fails_closed_shallow() {
    let deep_msa = MsaFusionContext::new_sanitized(400.0, 1.0);
    let shallow_msa = MsaFusionContext::new_sanitized(2.0, 1.0);
    let exposed = SiteFusionReliability {
        hse_up: 3,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        ..SiteFusionReliability::NEUTRAL
    };

    // 1. On an exposed site under deep MSA, increasing Shannon conservation strictly raises
    //    RSALOR MSA retention and strictly lowers single-chain MPNN weight.
    let mut prev_rho = -1.0_f32;
    let mut prev_w = 2.0_f32;
    for step in 0..=10 {
        let cons = (step as f32) * 0.1;
        let rho = exposed.rsalor_msa_scale(deep_msa, cons);
        let w = adaptive_mpnn_weight_with_conservation(deep_msa, exposed, cons);
        assert!(rho > prev_rho && rho <= 1.0);
        assert!(w < prev_w && w >= 0.0);
        prev_rho = rho;
        prev_w = w;
    }

    // 2. Under shallow MSA (eff_neff = 2), high column conservation cannot override shallow depth.
    let w_shallow_var = adaptive_mpnn_weight_with_conservation(shallow_msa, exposed, 0.0);
    let w_shallow_cons = adaptive_mpnn_weight_with_conservation(shallow_msa, exposed, 1.0);
    assert!(w_shallow_cons > 0.80 && (w_shallow_var - w_shallow_cons).abs() < 0.05);

    // 3. Non-finite/negative conservation fails closed identically to 0.0; sentinel pLDDT keeps rho == 1.0.
    assert_eq!(
        exposed.rsalor_msa_scale(deep_msa, f32::NAN),
        exposed.rsalor_msa_scale(deep_msa, 0.0)
    );
    assert_eq!(
        exposed.rsalor_msa_scale(deep_msa, -0.5),
        exposed.rsalor_msa_scale(deep_msa, 0.0)
    );
    let sentinel = SiteFusionReliability {
        confidence: SiteStructuralConfidence::PredictedPlddt(255),
        ..exposed
    };
    assert_eq!(sentinel.rsalor_msa_scale(deep_msa, 0.0), 1.0);

    // 4. HoistedClusterEpistasisTable::column_conservation boundary values (0 obs, monomorphic, uniform).
    let (mut table, _, _) = build_rm153_synthetic_fixture(6);
    assert_eq!(table.column_conservation(0), 0.0);
    for r in 0..40 {
        table.col_residue_masks[1][Residue::A.as_usize()].set(r);
        table.col_residue_masks[1][NON_GAP_BITMASK_SLOT].set(r);
        table.col_residue_masks[2][r % 20].set(r);
        table.col_residue_masks[2][NON_GAP_BITMASK_SLOT].set(r);
    }
    assert!((table.column_conservation(1) - 1.0).abs() < 1e-6);
    assert!(table.column_conservation(2) < 1e-5);
}

fn build_rm155_synthetic_msa(
    n_cols: usize,
    n_rows: usize,
) -> (Vec<Residue>, Vec<u8>, Vec<[f32; 20]>) {
    let centroid = vec![Residue::A; n_cols];
    let mut flat = vec![Residue::A.as_u8(); n_rows * n_cols];
    for r in 0..n_rows {
        let mut_aa = Residue::ALL[(r % 5) + 1].as_u8();
        flat[r * n_cols] = mut_aa;
        if r % 2 == 0 {
            flat[r * n_cols + 1] = mut_aa;
            flat[r * n_cols + 2] = Residue::ALL[(r % 4) + 6].as_u8();
        }
        if r % 3 == 0 {
            flat[r * n_cols + 3] = Residue::D.as_u8();
        }
    }
    let mut base_dms = vec![[-2.0f32; 20]; n_cols];
    for (c, &aa) in centroid.iter().enumerate() {
        base_dms[c][aa.as_usize()] = 0.0;
    }
    (centroid, flat, base_dms)
}

#[test]
fn rm155_epistatic_neff_shrinkage_and_gemme_depth_scaling() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -10.0, 0.0] {
        assert_eq!(epistatic_neff_shrinkage_weight(bad), 0.0);
    }
    let w10 = epistatic_neff_shrinkage_weight(10.0);
    let w200 = epistatic_neff_shrinkage_weight(EPISTATIC_NEFF_SHRINKAGE_HALF_SAT);
    let w1000 = epistatic_neff_shrinkage_weight(1000.0);
    assert!(w10 > 0.0 && w10 < w200 && w200 < w1000 && w1000 < 1.0);
    assert!((w200 - 0.5).abs() < 1e-6);

    // Canonical Laine (2019) Eq. 8 GEMME retires double-shrinkage in `effective_neff`,
    // yielding identical bit-scale epistatic scores once activated (`INV-GEMME-CANONICAL-EQ2-8-9`).
    let (centroid, flat, _base_dms) = build_rm155_synthetic_msa(8, 80);
    let g_shallow =
        compute_gemme_epistasis_from_flat_msa(&centroid, &flat, 80, 10.0).expect("shallow gemme");
    let g_deep =
        compute_gemme_epistasis_from_flat_msa(&centroid, &flat, 80, 1000.0).expect("deep gemme");
    let epi_l1 = |g: &GemmeEpistasisResult| -> f32 {
        g.dms_delta_e_epistatic
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .sum()
    };
    assert!(epi_l1(&g_shallow) > 0.0);
    assert_eq!(g_shallow, g_deep);
}

#[test]
fn rm155_potts_coupling_shrinkage_with_effective_neff_and_pvep_roundtrip() {
    let n_cols = 8usize;
    let n_rows = 80usize;
    let (centroid, flat, base_dms) = build_rm155_synthetic_msa(n_cols, n_rows);
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    for r in 0..n_rows {
        for c in 0..n_cols {
            let aa = usize::from(flat[r * n_cols + c]);
            masks[c][aa].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(155).expect("nonzero"),
        evaluated_seqs: u32::try_from(n_rows).expect("rows fit u32"),
        active_columns: 4,
        coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings: Vec::new(),
    };
    let table_80 = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows fit u16"),
        effective_neff: 80.0,
        col_residue_masks: masks,
        dms_delta_e: base_dms,
        ultraconserved_flags: vec![false; n_cols],
        dominant_residues: centroid.clone(),
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_potts_from_flat_msa(&flat, n_rows, 8, PottsSolverConfig::default());

    let potts_80 = table_80.potts_model().expect("solved potts at neff=80");
    assert!((potts_80.coupling_shrinkage() - epistatic_neff_shrinkage_weight(80.0)).abs() < 1e-6);
    let muts = [(0, Residue::A, Residue::C), (1, Residue::A, Residue::C)];
    let dj_80 = potts_80.shrunk_multi_mutant_delta_j_bits(&muts);

    let table_800 = table_80.clone().with_effective_neff(800.0);
    let potts_800 = table_800.potts_model().expect("solved potts at neff=800");
    assert!((potts_800.coupling_shrinkage() - epistatic_neff_shrinkage_weight(800.0)).abs() < 1e-6);
    let dj_800 = potts_800.shrunk_multi_mutant_delta_j_bits(&muts);
    assert!(
        dj_800.abs() >= dj_80.abs(),
        "deeper neff must shrink pairwise ΔJ less: |{dj_800}| vs |{dj_80}|"
    );

    let wire = table_80.encode_wire_bytes();
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP");
    let decoded_potts = decoded.potts_model().expect("lazy decoded potts");
    assert!((decoded_potts.coupling_shrinkage() - potts_80.coupling_shrinkage()).abs() < 1e-6);
    let decoded_bumped = decoded.with_effective_neff(800.0);
    let bumped_potts = decoded_bumped
        .potts_model()
        .expect("re-resolved lazy potts");
    assert!((bumped_potts.coupling_shrinkage() - potts_800.coupling_shrinkage()).abs() < 1e-6);
}

#[test]
fn rm155_rost_twilight_zone_hill4_reliability_ramp_and_monotonicity() {
    let deep_neff = 250.0_f32;
    let exact_wt = MsaFusionContext::new_sanitized(deep_neff, 1.0);
    let expected_depth_rel = deep_neff / (deep_neff + ADAPTIVE_FUSION_NEFF_HALF_SAT);
    assert!(
        (exact_wt.reliability() - expected_depth_rel).abs() < 1e-6,
        "at wt_id = 1.0 Rost Hill-4 ramp must equal exact f_depth"
    );
    assert_eq!(
        MsaFusionContext::new_sanitized(deep_neff, 0.0).reliability(),
        0.0
    );
    assert_eq!(
        MsaFusionContext::new_sanitized(deep_neff, f32::NAN).reliability(),
        0.0
    );

    // Strict monotonicity across (0, 1]
    let mut prev = 0.0_f32;
    for pct in [5u32, 15, 18, 25, 35, 50, 75, 100] {
        let u = (pct as f32) / 100.0;
        let r = MsaFusionContext::new_sanitized(deep_neff, u).reliability();
        assert!(
            r > prev && r <= 1.0,
            "expected strict increase at u={u}: {r} <= {prev}"
        );
        prev = r;
    }

    // >= 4x stronger attenuation than legacy u^2 below the 25% Rost twilight-zone threshold (u = 0.176).
    let u_twilight = 0.176_f32;
    let r_twilight = MsaFusionContext::new_sanitized(deep_neff, u_twilight).reliability();
    let legacy_u2 = expected_depth_rel * u_twilight * u_twilight;
    assert!(
        r_twilight * 4.0 < legacy_u2,
        "expected >= 4x stronger twilight-zone attenuation at u={u_twilight}: {r_twilight} vs legacy {legacy_u2}"
    );
}

#[test]
fn rm156_optional_unit_q8_long_coil_and_escott_partition_monotonicity() {
    // 1. OptionalUnitQ8 bounds and fail-closed non-finite handling.
    assert!(OptionalUnitQ8::NONE.is_none());
    assert_eq!(OptionalUnitQ8::NONE.get(), None);
    assert_eq!(
        OptionalUnitQ8::from_unit_f32(f32::NAN),
        OptionalUnitQ8::NONE
    );
    assert_eq!(
        OptionalUnitQ8::from_unit_f32(f32::INFINITY),
        OptionalUnitQ8::NONE
    );
    assert_eq!(OptionalUnitQ8::from_unit_f32(-0.5).get(), Some(0.0));
    assert_eq!(OptionalUnitQ8::from_unit_f32(0.0).get(), Some(0.0));
    assert_eq!(OptionalUnitQ8::from_unit_f32(1.0).get(), Some(1.0));
    assert_eq!(OptionalUnitQ8::from_unit_f32(1.5).get(), Some(1.0));
    let mid = OptionalUnitQ8::from_unit_f32(0.5).get().expect("finite");
    assert!((mid - 0.5).abs() <= 0.005);

    // 2. ExperimentalLongCoil C^0 continuity at L=5 and strict monotonic decay for L=6..=50.
    assert_eq!(
        SiteStructuralConfidence::ExperimentalLongCoil(0).confidence_factor(),
        1.0
    );
    assert_eq!(
        SiteStructuralConfidence::ExperimentalLongCoil(5).confidence_factor(),
        1.0
    );
    let mut prev_c = 1.0_f32;
    for len in 6u8..=50 {
        let c = SiteStructuralConfidence::ExperimentalLongCoil(len).confidence_factor();
        assert!(
            c < prev_c && c > 0.25,
            "ExperimentalLongCoil({len})={c} must strictly decrease above 0.25 (prev={prev_c})"
        );
        prev_c = c;
    }

    // 3. Exact 3-state partition & monotonicity in CV_i and PC_i, plus exact RM-153 fallback when NONE.
    let deep_msa = MsaFusionContext::new_sanitized(400.0, 1.0);
    let base = SiteFusionReliability {
        hse_up: 4,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::NONE,
        patch_conservation: OptionalUnitQ8::NONE,
    };
    let expected_beta_hse = 1.0 - (-4.0_f32 / 6.0).exp();
    assert!((base.burial_fraction() - expected_beta_hse).abs() < 1e-6);

    // Extended exposed tail / straight helix (hse_up == 0, CV_i == 0.95 via 1D symmetry)
    // must NOT fabricate core burial under multiplicative modulation!
    let exposed_filament = SiteFusionReliability {
        hse_up: 0,
        circular_variance: OptionalUnitQ8::from_unit_f32(0.95),
        ..base
    };
    assert_eq!(exposed_filament.burial_fraction(), 0.0);

    // Increasing CV_i strictly increases burial_fraction and MPNN weight (concave cleft > convex tip).
    let mut prev_b = -1.0_f32;
    let mut prev_w = -1.0_f32;
    for cv_step in [0.10_f32, 0.30, 0.50, 0.70, 0.90] {
        let s = SiteFusionReliability {
            circular_variance: OptionalUnitQ8::from_unit_f32(cv_step),
            ..base
        };
        let b = s.burial_fraction();
        let w = adaptive_mpnn_weight_with_conservation(deep_msa, s, 0.20);
        assert!(b > prev_b && b <= 1.0);
        assert!(w > prev_w && w <= 1.0);
        prev_b = b;
        prev_w = w;
    }

    // Increasing PC_i on an exposed rim residue (col_cons = 0.40) strictly raises RSALOR MSA retention
    // and strictly lowers single-chain MPNN weight; isolated conserved site (col_cons = 0.95, PC_i = 0.30)
    // is NOT diluted!
    let mut prev_rho = -1.0_f32;
    let mut prev_pc_w = 2.0_f32;
    for pc_step in [0.40_f32, 0.55, 0.70, 0.85, 0.98] {
        let s = SiteFusionReliability {
            patch_conservation: OptionalUnitQ8::from_unit_f32(pc_step),
            ..base
        };
        let rho = s.rsalor_msa_scale(deep_msa, 0.40);
        let w = adaptive_mpnn_weight_with_conservation(deep_msa, s, 0.40);
        assert!(rho > prev_rho && rho <= 1.0);
        assert!(w < prev_pc_w && w >= 0.0);
        prev_rho = rho;
        prev_pc_w = w;
    }
    let cat_no_patch = base.rsalor_msa_scale(deep_msa, 0.95);
    let cat_low_patch = SiteFusionReliability {
        patch_conservation: OptionalUnitQ8::from_unit_f32(0.30),
        ..base
    }
    .rsalor_msa_scale(deep_msa, 0.95);
    assert_eq!(
        cat_no_patch, cat_low_patch,
        "PC_i must never dilute an isolated conserved catalytic site"
    );

    // Shallow/zero MSA suppresses PC_i completely (fail-closed r_MSA == 0).
    let high_pc = SiteFusionReliability {
        patch_conservation: OptionalUnitQ8::from_unit_f32(1.0),
        ..base
    };
    assert_eq!(
        adaptive_mpnn_weight_with_conservation(MsaFusionContext::ZERO, high_pc, 1.0),
        1.0
    );
}

#[test]
fn rm156_column_patch_conservation_uniform_occupancy_gate_and_t_jet_projection() {
    let (mut table, _, _) = build_rm153_synthetic_fixture(6);
    table.sampled_rows = 40;
    table.col_t_jet = vec![0.95, 0.88, 0.77, 0.99, 0.50, 0.25];

    // Col 0: 100% occupied (40/40) -> returns T_JET (0.95).
    for r in 0..40 {
        table.col_residue_masks[0][Residue::A.as_usize()].set(r);
        table.col_residue_masks[0][NON_GAP_BITMASK_SLOT].set(r);
    }
    // Col 1: 30% occupied (12/40 < 50%, even though above GEMME_FULL_OCCUPANCY_FLOOR = 0.20 and high T_JET=0.88) -> None!
    for r in 0..12 {
        table.col_residue_masks[1][Residue::G.as_usize()].set(r);
        table.col_residue_masks[1][NON_GAP_BITMASK_SLOT].set(r);
    }
    // Col 2: exact 50% occupied (20/40) -> returns T_JET (0.77).
    for r in 0..20 {
        table.col_residue_masks[2][Residue::L.as_usize()].set(r);
        table.col_residue_masks[2][NON_GAP_BITMASK_SLOT].set(r);
    }
    // Col 3: only 4 obs (< 5) -> None!
    for r in 0..4 {
        table.col_residue_masks[3][Residue::V.as_usize()].set(r);
        table.col_residue_masks[3][NON_GAP_BITMASK_SLOT].set(r);
    }

    assert!((table.column_patch_conservation(0).expect("col 0") - 0.95).abs() < 1e-6);
    assert_eq!(
        table.column_patch_conservation(1),
        None,
        "30%-occupied gapped loop must be excluded despite high col_t_jet"
    );
    assert!((table.column_patch_conservation(2).expect("col 2") - 0.77).abs() < 1e-6);
    assert_eq!(table.column_patch_conservation(3), None);

    // SSOT projection maps excluded columns to f32::NAN.
    let ref_to_col = [Some(0), Some(1), Some(2), Some(3)];
    let ref_to_atom = [Some(0), Some(1), Some(2), Some(3)];
    let projected = project_table_patch_conservation_to_atoms(&table, &ref_to_col, &ref_to_atom, 5)
        .expect("some qualifying atoms");
    assert_eq!(projected.len(), 5);
    assert!((projected[0] - 0.95).abs() < 1e-6);
    assert!(projected[1].is_nan());
    assert!((projected[2] - 0.77).abs() < 1e-6);
    assert!(projected[3].is_nan());
    assert!(projected[4].is_nan());

    // When col_t_jet is empty (non-GEMME / .pvep load), falls back cleanly to Shannon column_conservation.
    table.col_t_jet.clear();
    assert!(
        (table
            .column_patch_conservation(0)
            .expect("shannon fallback")
            - 1.0)
            .abs()
            < 1e-6
    );
    assert_eq!(table.column_patch_conservation(1), None);
}

fn build_a3_test_scale(eff_neff: f32, wt_id_frac: f32, sigma_mpnn: f32) -> MpnnEnsembleScale {
    MpnnEnsembleScale {
        sigma_msa: 2.4,
        sigma_mpnn: f64::from(sigma_mpnn),
        alpha: 2.4_f32 / sigma_mpnn,
        shared_pairs: 200,
        mapped_positions: 100,
        total_aligned_positions: 100,
        msa_context: MsaFusionContext::new_sanitized(eff_neff, wt_id_frac),
        gemme_w_epi: 0.0,
    }
}

#[test]
fn a3_negative_and_neutral_ddg_bit_identical_to_symmetric_blend() {
    let scale = build_a3_test_scale(200.0, 0.95, 1.5);
    let sites = [
        None,
        Some(SiteFusionReliability::NEUTRAL),
        Some(SiteFusionReliability {
            hse_up: 18,
            confidence: SiteStructuralConfidence::ExperimentalOrdered,
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::from_unit_f32(0.90),
            patch_conservation: OptionalUnitQ8::from_unit_f32(0.95),
        }),
        Some(SiteFusionReliability {
            hse_up: 2,
            confidence: SiteStructuralConfidence::PredictedPlddt(88),
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::from_unit_f32(0.30),
            patch_conservation: OptionalUnitQ8::NONE,
        }),
    ];
    for site in sites {
        for &cons in &[0.0_f32, 0.5, 0.95] {
            let base = scale.site_fusion_baseline(site, cons);
            let (sym_msa, sym_w) = scale.site_fusion_coeffs(site, cons);
            for &ddg in &[-5.0_f32, -1.25, -1e-6, 0.0] {
                for &msa_indep in &[-4.0_f32, 0.0, 2.5] {
                    for &msa_epi in &[-1.5_f32, 0.0, 0.8] {
                        let (m_eff, w_eff, ddg_eff) =
                            scale.asymmetric_site_fusion_terms(site, cons, msa_indep, ddg);
                        assert_eq!(m_eff.to_bits(), sym_msa.to_bits());
                        assert_eq!(w_eff.to_bits(), sym_w.to_bits());
                        assert_eq!(ddg_eff.to_bits(), ddg.to_bits());
                        let (ci, ce) =
                            scale.combine_single_site(msa_indep, msa_epi, Some(ddg), site, cons);
                        let expected_i = sym_msa * msa_indep + sym_w * (scale.alpha * ddg);
                        let expected_e = base.msa_eff_epi() * msa_epi;
                        assert_eq!(ci.to_bits(), expected_i.to_bits());
                        assert_eq!(ce.to_bits(), expected_e.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn a3_c0_continuity_at_ddg_zero_msa_zero_and_pairwise_residual() {
    let scale = build_a3_test_scale(250.0, 1.0, 1.4);
    let cleft_site = SiteFusionReliability {
        hse_up: 16,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::from_unit_f32(0.85),
        patch_conservation: OptionalUnitQ8::from_unit_f32(0.92),
    };
    let cleft = Some(cleft_site);
    let eps = 1e-5_f32;

    // 1. C^0 continuity across ddg = 0 for negative, zero, and positive evolutionary deltas.
    for &msa_indep in &[-3.0_f32, 0.0, 1.5] {
        for &msa_epi in &[-2.0_f32, 0.0, 0.75] {
            let (li, le) = scale.combine_single_site(msa_indep, msa_epi, Some(-eps), cleft, 0.90);
            let (zi, ze) = scale.combine_single_site(msa_indep, msa_epi, Some(0.0), cleft, 0.90);
            let (ri, re) = scale.combine_single_site(msa_indep, msa_epi, Some(eps), cleft, 0.90);
            assert!((li - zi).abs() < 1e-4 && (ri - zi).abs() < 1e-4);
            assert!((le - ze).abs() < 1e-4 && (re - ze).abs() < 1e-4);
        }
    }

    // 2. C^0 continuity across msa_indep = 0 (with non-zero msa_epi) and across msa_epi = 0.
    for &msa_epi in &[-2.5_f32, 0.0, 1.25] {
        let (li, le) = scale.combine_single_site(-eps, msa_epi, Some(2.0), cleft, 0.90);
        let (zi, ze) = scale.combine_single_site(0.0, msa_epi, Some(2.0), cleft, 0.90);
        let (ri, re) = scale.combine_single_site(eps, msa_epi, Some(2.0), cleft, 0.90);
        assert!((li - zi).abs() < 1e-4 && (ri - zi).abs() < 1e-4);
        assert_eq!(le.to_bits(), ze.to_bits());
        assert_eq!(re.to_bits(), ze.to_bits());
    }
    for &msa_indep in &[-2.5_f32, 0.0, 1.25] {
        let (li, le) = scale.combine_single_site(msa_indep, -eps, Some(2.0), cleft, 0.90);
        let (zi, ze) = scale.combine_single_site(msa_indep, 0.0, Some(2.0), cleft, 0.90);
        let (ri, re) = scale.combine_single_site(msa_indep, eps, Some(2.0), cleft, 0.90);
        assert_eq!(li.to_bits(), zi.to_bits());
        assert_eq!(ri.to_bits(), zi.to_bits());
        assert!((le - ze).abs() < 1e-4 && (re - ze).abs() < 1e-4);
    }

    // 3. Multi-mutation pairwise_residual C^0 continuity across site_epi = ±eps and residual = ±eps.
    let n = 8usize;
    let (mut table, centroid, mut mpnn) = build_rm153_synthetic_fixture(n);
    for row in &mut mpnn {
        row[Residue::W.as_usize()] = 1.8;
    }
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let rel = vec![cleft_site; n];
    let mut query = centroid.clone();
    query[2] = Residue::W;
    query[5] = Residue::W;
    let eval_with = |tbl: &HoistedClusterEpistasisTable, res: f32| {
        let (s2i, s2e) = tbl.site_delta_e_parts(2, Residue::W);
        let (s5i, s5e) = tbl.site_delta_e_parts(5, Residue::W);
        let summary = ConstructFitnessSummary {
            mutated_positions: 2,
            delta_e_indep: s2i + s5i,
            delta_e_epistatic: s2e + s5e + res,
            delta_e_total: s2i + s5i + s2e + s5e + res,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession: None,
            reference_pct_id: 75.0,
            mpnn_3d_delta_e: None,
            fitness_source: Some(FitnessSource::MsaOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        };
        apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
            table: tbl,
            scale,
            msa_summary: &summary,
            query_residues: &query,
            ref_residues: &centroid,
            ref_to_col: &mapping,
            ref_to_mpnn_atom: &mapping,
            mpnn_ddg_nats: &mpnn,
            atom_reliability: Some(&rel),
            site_safety: EpistasisSiteSafetyContext::default(),
        })
    };
    table.dms_delta_e_epistatic = vec![[0.0; 20]; n];
    table.dms_delta_e_epistatic[2][Residue::W.as_usize()] = -eps;
    let fit_epi_neg = eval_with(&table, -1.5);
    table.dms_delta_e_epistatic[2][Residue::W.as_usize()] = eps;
    let fit_epi_pos = eval_with(&table, -1.5);
    assert!(
        (fit_epi_pos.delta_e_epistatic - fit_epi_neg.delta_e_epistatic).abs() < 1e-4,
        "Non-zero pairwise_residual must remain C^0-continuous across site_epi = 0: neg={} pos={}",
        fit_epi_neg.delta_e_epistatic,
        fit_epi_pos.delta_e_epistatic
    );
    let fit_res_neg = eval_with(&table, -eps);
    let fit_res_pos = eval_with(&table, eps);
    assert!(
        (fit_res_pos.delta_e_epistatic - fit_res_neg.delta_e_epistatic).abs() < 1e-4,
        "Pairwise residual adjustment must remain C^0-continuous across residual = 0"
    );
    assert_eq!(
        fit_res_pos.delta_e_total,
        fit_res_pos.delta_e_indep + fit_res_pos.delta_e_epistatic
    );
}

#[test]
fn a3_monotonicity_wt_zero_point_and_conserved_cleft_suppression() {
    let scale = build_a3_test_scale(300.0, 1.0, 1.5);
    let cleft = SiteFusionReliability {
        hse_up: 18,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::from_unit_f32(0.90),
        patch_conservation: OptionalUnitQ8::from_unit_f32(0.90),
    };
    let variable = SiteFusionReliability {
        hse_up: 18,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::from_unit_f32(0.90),
        patch_conservation: OptionalUnitQ8::NONE,
    };

    // 1. Exact WT zero-point.
    assert_eq!(
        scale.combine_single_site(0.0, 0.0, Some(0.0), Some(cleft), 0.95),
        (0.0, 0.0)
    );

    // 2. Global monotonicity in msa_indep and msa_epi across (-inf, +inf) even with ddg > 0.
    let mut prev_i = f32::NEG_INFINITY;
    for step in -60..=40 {
        let msa_i = (step as f32) * 0.1;
        let (ci, _) = scale.combine_single_site(msa_i, -1.0, Some(1.57), Some(cleft), 0.90);
        assert!(
            ci >= prev_i,
            "Monotonicity in msa_indep violated at {msa_i}: {ci} < {prev_i}"
        );
        prev_i = ci;
    }
    let mut prev_e = f32::NEG_INFINITY;
    for step in -60..=40 {
        let msa_e = (step as f32) * 0.1;
        let (_, ce) = scale.combine_single_site(-2.0, msa_e, Some(1.57), Some(cleft), 0.90);
        assert!(
            ce >= prev_e,
            "Monotonicity in msa_epi violated at {msa_e}: {ce} < {prev_e}"
        );
        prev_e = ce;
    }

    // 3. Monotonicity in ddg across [-6, +10] when c_eff == 0, with Boltzmann plateau < sigma_mpnn.
    let mut prev_var = f32::NEG_INFINITY;
    for step in -60..=100 {
        let ddg = (step as f32) * 0.1;
        let (ci, _) = scale.combine_single_site(-1.0, 0.0, Some(ddg), Some(variable), 0.0);
        assert!(
            ci >= prev_var,
            "Monotonicity in ddg violated at c_eff=0, ddg={ddg}: {ci} < {prev_var}"
        );
        if ddg > 0.0 {
            let (_, _, ddg_eff) =
                scale.asymmetric_site_fusion_terms(Some(variable), 0.0, -1.0, ddg);
            assert!(ddg_eff > 0.0 && f64::from(ddg_eff) < scale.sigma_mpnn);
        }
        prev_var = ci;
    }

    // 4. Positive MPNN suppression at conserved catalytic cleft (beta_eff ~ 0.9, c_eff ~ 0.8):
    //    symmetric linear blend flips a negative catalytic penalty toward neutral/positive, whereas
    //    A3 suppresses apo-MPNN and rebalances weight back to evolution so fused score stays strongly negative.
    let (sym_msa, sym_w) = scale.site_fusion_coeffs(Some(cleft), 0.90);
    let msa_indep = -2.2_f32;
    let ddg_c145a = 1.57_f32;
    let sym_score = sym_msa * msa_indep + sym_w * (scale.alpha * ddg_c145a);
    let (a3_score, _) =
        scale.combine_single_site(msa_indep, 0.0, Some(ddg_c145a), Some(cleft), 0.90);
    assert!(
        a3_score < sym_score - 0.5 && a3_score < -1.0,
        "A3 must strongly suppress positive apo-MPNN at a conserved catalytic cleft: a3={a3_score:.3}, sym={sym_score:.3}"
    );

    // 5. Higher conservation monotonically suppresses positive-MPNN fused score when msa_indep < 0.
    let mut prev_cons_score = f32::INFINITY;
    for step in 0..=10 {
        let cons = (step as f32) * 0.1;
        let (ci, _) = scale.combine_single_site(-2.0, 0.0, Some(2.0), Some(variable), cons);
        assert!(
            ci <= prev_cons_score + 1e-6,
            "Higher conservation must not increase positive-MPNN score: cons={cons}, ci={ci}, prev={prev_cons_score}"
        );
        prev_cons_score = ci;
    }
}

struct A3ParityFixture {
    table: HoistedClusterEpistasisTable,
    centroid: Vec<Residue>,
    mpnn: Vec<[f32; 20]>,
    mapping: Vec<Option<usize>>,
    rel: Vec<SiteFusionReliability>,
    scale: MpnnEnsembleScale,
}

fn build_a3_parity_fixture(n: usize) -> A3ParityFixture {
    let (mut table, centroid, mut mpnn) = build_rm153_synthetic_fixture(n);
    table.dms_delta_e_epistatic = vec![[0.0; 20]; n];
    for (c, &cent_aa) in centroid.iter().enumerate() {
        for (a, slot) in table.dms_delta_e_epistatic[c].iter_mut().enumerate() {
            if a != cent_aa.as_usize() {
                *slot = if c == 6 { -0.75 } else { 0.35 };
            }
        }
    }
    mpnn[6][Residue::W.as_usize()] = 1.65;
    mpnn[7][Residue::W.as_usize()] = -2.10;
    mpnn[8][centroid[8].as_usize()] = 1.40;
    let mapping: Vec<Option<usize>> = (0..n).map(Some).collect();
    let rel = build_rm153_leading_zero_reliability(n);
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &centroid,
        ref_to_col: &mapping,
        ref_to_mpnn_atom: &mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
    })
    .expect("valid scale");
    A3ParityFixture {
        table,
        centroid,
        mpnn,
        mapping,
        rel,
        scale,
    }
}

#[test]
fn a3_cross_surface_four_way_parity_wt_eq_centroid() {
    let fx = build_a3_parity_fixture(12);
    let batch_ctx = BatchMpnnContext {
        scale: fx.scale,
        col_to_mpnn_atom: &fx.mapping,
        ref_to_mpnn_atom: Some(&fx.mapping),
        ddg_log_odds: &fx.mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: None,
        site_safety: EpistasisSiteSafetyContext::default(),
    };

    // WT == centroid parity on BOTH ddg > 0 (pos0=6) and ddg < 0 (pos0=7).
    for pos0 in [6usize, 7usize] {
        let pos1 = u16::try_from(pos0 + 1).expect("pos1");
        let alt = Residue::W;
        let mut query = fx.centroid.clone();
        query[pos0] = alt;
        let wt_ctx = fx.table.prepare_wt_epistasis_context(&fx.centroid);
        let (mi, me) = fx.table.site_delta_e_parts(pos0, alt);
        let (wi, we) = fx.table.site_delta_e_parts(pos0, fx.centroid[pos0]);
        let (c_ind, c_epi) = fx.scale.combine_single_site(
            mi - wi,
            me - we,
            Some(fx.mpnn[pos0][alt.as_usize()]),
            Some(fx.rel[pos0]),
            fx.table.column_conservation(pos0),
        );
        let (wt_i, wt_e, _) = fx.scale.combine_wt_delta_mutations(
            &WtDeltaMpnnInput {
                table: &fx.table,
                wt_ctx: &wt_ctx,
                wt_residues: &fx.centroid,
                ref_to_mpnn_atom: &fx.mapping,
                mpnn_ddg_nats: &fx.mpnn,
                atom_reliability: Some(&fx.rel),
            },
            &[(pos0, alt)],
        );
        let msa_sum = fx
            .table
            .evaluate_construct_relative_to_parent_glocal(&query, &fx.centroid);
        let fit_ens = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
            table: &fx.table,
            scale: fx.scale,
            msa_summary: &msa_sum,
            query_residues: &query,
            ref_residues: &fx.centroid,
            ref_to_col: &fx.mapping,
            ref_to_mpnn_atom: &fx.mapping,
            mpnn_ddg_nats: &fx.mpnn,
            atom_reliability: Some(&fx.rel),
            site_safety: EpistasisSiteSafetyContext::default(),
        });
        assert_eq!(
            fit_ens.delta_e_total,
            fit_ens.delta_e_indep + fit_ens.delta_e_epistatic
        );
        let cand_str: String = query.iter().map(|r| r.to_char()).collect();
        let ranked = fx
            .table
            .evaluate_construct_batch_with_options(
                &[cand_str],
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&fx.centroid),
                    mpnn_context: Some(batch_ctx),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("batch")
            .entries;
        let dms_raw = fx
            .table
            .sweep_window_single_mutants_unfiltered(
                Some(&fx.centroid),
                pos1,
                pos1,
                WindowedDmsScanOptions {
                    mpnn_context: Some(batch_ctx),
                    ..WindowedDmsScanOptions::default()
                },
            )
            .expect("dms raw");
        let dms_entry = dms_raw.iter().find(|e| e.mut_aa == 'W').expect("W entry");
        let expected = c_ind + c_epi;
        assert!(((wt_i + wt_e) - expected).abs() < 1e-5);
        assert!((fit_ens.delta_e_total - expected).abs() < 1e-5);
        assert!((ranked[0].composite_score.expect("ranked") - expected).abs() < 1e-5);
        assert!((dms_entry.composite_score - expected).abs() < 1e-5);
    }
}

#[test]
fn a3_cross_surface_parent_anchored_parity_wt_ne_centroid() {
    let fx = build_a3_parity_fixture(12);
    // WT != centroid parent-anchored batch parity on a consensus reversion
    // (E(parent) < E(cand) <= E(centroid) with ddg > 0).
    let mut parent_wt = fx.centroid.clone();
    let alt_parent_aa = if fx.centroid[8] == Residue::V {
        Residue::D
    } else {
        Residue::V
    };
    parent_wt[8] = alt_parent_aa;
    let mut mpnn_parent = fx.mpnn.clone();
    mpnn_parent[8][alt_parent_aa.as_usize()] = 0.0;
    mpnn_parent[8][fx.centroid[8].as_usize()] = 1.40;
    let batch_ctx_p = BatchMpnnContext {
        scale: fx.scale,
        col_to_mpnn_atom: &fx.mapping,
        ref_to_mpnn_atom: Some(&fx.mapping),
        ddg_log_odds: &mpnn_parent,
        atom_reliability: Some(&fx.rel),
        model_label: None,
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let mut reversion_cand = parent_wt.clone();
    reversion_cand[8] = fx.centroid[8];
    let (ci, ce) = fx.table.site_delta_e_parts(8, reversion_cand[8]);
    let (pi, pe) = fx.table.site_delta_e_parts(8, parent_wt[8]);
    let (exp_i, exp_e) = fx.scale.combine_single_site(
        ci - pi,
        ce - pe,
        Some(mpnn_parent[8][reversion_cand[8].as_usize()]),
        Some(fx.rel[8]),
        fx.table.column_conservation(8),
    );
    let rev_str: String = reversion_cand.iter().map(|r| r.to_char()).collect();
    let parent_str: String = parent_wt.iter().map(|r| r.to_char()).collect();
    let ranked_p = fx
        .table
        .evaluate_construct_batch_with_options(
            &[parent_str, rev_str],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_wt),
                mpnn_context: Some(batch_ctx_p),
                ..BatchEvalOptions::default()
            },
        )
        .expect("wt!=centroid batch")
        .entries;
    let wt_entry = ranked_p
        .iter()
        .find(|e| e.construct_idx == 0)
        .expect("wt row");
    let rev_entry = ranked_p
        .iter()
        .find(|e| e.construct_idx == 1)
        .expect("reversion row");
    let wt_comp = wt_entry.composite_score.expect("wt");
    let rev_comp = rev_entry.composite_score.expect("rev");
    assert!(
        wt_comp.abs() < 1e-5,
        "WT != centroid parent itself must score 0.0, got {wt_comp}",
    );
    assert!(
        (rev_comp - (exp_i + exp_e)).abs() < 1e-5,
        "WT != centroid consensus reversion must match combine_single_site: batch={rev_comp}, expected={}",
        exp_i + exp_e
    );
    let dms_p = fx
        .table
        .scan_windowed_dms_with_options(Some(&parent_wt), 9, 9, 20, None, Some(batch_ctx_p))
        .expect("dms wt!=centroid");
    let dms_rev = dms_p
        .top_single_mutants
        .iter()
        .find(|e| e.mut_aa == fx.centroid[8].to_char())
        .expect("reversion dms entry");
    assert!(
        (dms_rev.composite_score - (exp_i + exp_e)).abs() < 1e-5,
        "DMS single must match combine_single_site on WT != centroid: dms={}, expected={}",
        dms_rev.composite_score,
        exp_i + exp_e
    );
}

#[test]
fn crit06_pred_indep_renormalization_conserves_weights_and_preserves_pred_total() {
    let base_scale = build_a3_test_scale(200.0, 0.95, 1.5);
    let site = Some(SiteFusionReliability {
        hse_up: 14,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::from_unit_f32(0.80),
        patch_conservation: OptionalUnitQ8::from_unit_f32(0.70),
    });

    // Test both symmetric (ddg <= 0) and A3 asymmetric (ddg > 0) across w_epi in {0.0, 0.25, 0.50}
    for &w_epi in &[0.0_f32, 0.25, 0.50] {
        let scale = base_scale.with_gemme_w_epi(w_epi);
        for &(ddg, col_cons, scaled_indep, qnorm_epi) in &[
            (-1.2_f32, 0.0_f32, -2.0_f32, -1.6_f32),
            (-0.8_f32, 0.85_f32, -2.5_f32, -1.5_f32),
            (1.4_f32, 0.90_f32, -2.2_f32, -1.8_f32),
            (0.9_f32, 0.10_f32, 0.6_f32, -0.4_f32),
        ] {
            let msa_indep = (1.0 - w_epi) * scaled_indep;
            let msa_epi = w_epi * qnorm_epi;

            let (ci_full, ce_full) =
                scale.combine_single_site(msa_indep, msa_epi, Some(ddg), site, col_cons);
            let pred_total = ci_full + ce_full;

            // pred_total must be bit-identical regardless of gemme_w_epi metadata
            let (ci_ref, ce_ref) =
                base_scale.combine_single_site(msa_indep, msa_epi, Some(ddg), site, col_cons);
            assert_eq!(
                pred_total.to_bits(),
                (ci_ref + ce_ref).to_bits(),
                "pred_total must remain bit-identical across gemme_w_epi={w_epi}"
            );

            // Check unconfounded ablated score weight conservation (using unit probes at rsalor=1,
            // i.e. site = None where rsalor_rho == 1.0 -> weights on (scaled_indep, qnorm_epi, alpha*ddg_eff) sum to 1.0)
            let ablated =
                scale.combine_single_site_indep_ablation(msa_indep, Some(ddg), None, col_cons);
            let base_none = scale.site_fusion_baseline(None, col_cons);
            let terms_none =
                scale.asymmetric_terms_from_baseline(base_none, scaled_indep, 0.0, ddg);
            let w_msa_ablated = terms_none.msa_eff_indep;
            let w_mpnn_ablated = terms_none.w_eff;
            assert!(
                ((terms_none.msa_eff_rebal + w_mpnn_ablated) - 1.0).abs() < 1e-6,
                "Rebalanced ablated weights must sum to 1.0: got {} + {} = {}",
                terms_none.msa_eff_rebal,
                w_mpnn_ablated,
                terms_none.msa_eff_rebal + w_mpnn_ablated
            );
            if ddg <= 0.0 || scaled_indep < 0.0 {
                assert!(
                    ((w_msa_ablated + w_mpnn_ablated) - 1.0).abs() < 1e-6,
                    "Ablated weights must sum to 1.0: got {} + {} = {}",
                    w_msa_ablated,
                    w_mpnn_ablated,
                    w_msa_ablated + w_mpnn_ablated
                );
            }
            let expected_ablated =
                w_msa_ablated * scaled_indep + w_mpnn_ablated * (scale.alpha * terms_none.ddg_eff);
            assert!(
                (ablated - expected_ablated).abs() < 1e-5,
                "Ablated score must match exact renormalized weight combination (w_epi={w_epi}): got {ablated}, expected {expected_ablated}"
            );

            // Full-model effective weights on (scaled_indep, qnorm_epi, alpha*ddg_eff) also sum to 1.0
            let full_none =
                scale.combine_single_site(msa_indep, msa_epi, Some(ddg), None, col_cons);
            let terms_full =
                scale.asymmetric_terms_from_baseline(base_none, msa_indep, msa_epi, ddg);
            if msa_indep < 0.0 && msa_epi < 0.0 {
                let w_full_sum = terms_full.msa_eff_indep * (1.0 - w_epi)
                    + terms_full.msa_eff_epi * w_epi
                    + terms_full.w_eff;
                assert!(
                    (w_full_sum - 1.0).abs() < 1e-6,
                    "Full-model weights must sum to 1.0: got {w_full_sum}"
                );
            }
            if w_epi == 0.0 {
                assert!(
                    (ablated - (full_none.0 + full_none.1)).abs() < 1e-6,
                    "At w_epi=0, ablated must equal full total"
                );
            }
        }
    }

    // Verify estimate_table_gemme_w_epi returns 0.0 on IndependentDirichlet and recovers ~w_epi on GEMME
}

#[test]
fn crit06_estimate_table_gemme_w_epi_recovers_mixing_weight() {
    let centroid: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut indep_table = build_cropped_dms_test_table(&centroid);
    indep_table.dms_delta_e_epistatic.clear();
    assert_eq!(estimate_table_gemme_w_epi(&indep_table), 0.0);

    let mut gemme_table = indep_table.clone();
    let n_cols = gemme_table.centroid_residues.len();
    gemme_table.dms_delta_e = vec![[0.0; 20]; n_cols];
    gemme_table.dms_delta_e_epistatic = vec![[0.0; 20]; n_cols];
    for c in 0..n_cols {
        let wt_aa = gemme_table.centroid_residues[c];
        for a in 0..20 {
            if a == wt_aa.as_usize() {
                continue;
            }
            let base = -2.0 - ((c + a) % 5) as f32 * 0.4;
            let indep_part = 0.65 * base;
            let epi_part = 0.35 * base;
            gemme_table.dms_delta_e[c][a] = indep_part + epi_part;
            gemme_table.dms_delta_e_epistatic[c][a] = epi_part;
        }
    }
    let est_w = estimate_table_gemme_w_epi(&gemme_table);
    assert!(
        (est_w - 0.35).abs() < 1e-5,
        "Expected exact recovery w_epi=0.35, got {est_w}"
    );

    // Verify signed GEMME landscape with positive consensus-reversion mutations also recovers w_epi
    for c in 0..n_cols {
        let wt_aa = gemme_table.centroid_residues[c];
        for a in 0..20 {
            if a == wt_aa.as_usize() {
                continue;
            }
            let base = if a % 4 == 0 {
                1.8
            } else {
                -2.4 - (a % 5) as f32 * 0.3
            };
            let indep_part = 0.70 * base;
            let epi_part = 0.30 * base;
            gemme_table.dms_delta_e[c][a] = indep_part + epi_part;
            gemme_table.dms_delta_e_epistatic[c][a] = epi_part;
        }
    }
    let est_signed = estimate_table_gemme_w_epi(&gemme_table);
    assert!(
        (est_signed - 0.30).abs() < 1e-5,
        "Expected exact recovery w_epi=0.30 on signed GEMME landscape, got {est_signed}"
    );
}

#[test]
fn crit06_gemme_preserves_positive_tail_consensus_reversion_rank_resolution() {
    // Query carries rare/sub-optimal residue `W` at cols 0 and 1 while homologs carry consensus
    // `A` (in close homologs) and `V` (in distant homologs), producing positive `base_dms_delta_e`
    // for consensus reversions alongside negative scores for deleterious substitutions.
    let c_len = 24usize;
    let mut centroid = vec![Residue::A; c_len];
    centroid[0] = Residue::W;
    centroid[1] = Residue::W;

    let n_rows = 40usize;
    let mut flat = vec![Residue::A.as_u8(); n_rows * c_len];
    for r in 0..n_rows {
        let row = &mut flat[r * c_len..(r + 1) * c_len];
        // Close homologs (differ at 2 sites): consensus A at col 0 & 1
        // Mid homologs (differ at 6 sites): V at col 0, A at col 1
        // Distant homologs (differ at 12 sites): L at col 0, V at col 1
        if r < 16 {
            row[0] = Residue::A.as_u8();
            row[1] = Residue::A.as_u8();
            row[2 + (r % 4)] = Residue::G.as_u8();
            row[6 + (r % 4)] = Residue::S.as_u8();
        } else if r < 28 {
            row[0] = Residue::V.as_u8();
            row[1] = Residue::A.as_u8();
            // Clade-conserved divergence on cols 8..10 gives mid homologs strictly larger
            // trace-weighted evolutionary distance D_evol than close homologs without relying
            // on floor leakage into hypervariable columns.
            row[8] = Residue::I.as_u8();
            row[9] = Residue::L.as_u8();
            for (c, slot) in row.iter_mut().enumerate().take(8).skip(2) {
                *slot = u8::try_from((c + r) % 6).expect("fits u8");
            }
        } else {
            row[0] = Residue::L.as_u8();
            row[1] = Residue::V.as_u8();
            row[8] = Residue::F.as_u8();
            row[9] = Residue::Y.as_u8();
            row[10] = Residue::D.as_u8();
            row[11] = Residue::E.as_u8();
            row[12] = Residue::K.as_u8();
            row[13] = Residue::R.as_u8();
            for (c, slot) in row.iter_mut().enumerate().take(8).skip(2) {
                *slot = u8::try_from((c * 3 + r) % 8).expect("fits u8");
            }
        }
    }

    let base_dms = synthetic_dirichlet_for_flat_msa(&centroid, &flat, n_rows, 200.0);
    // Confirm base_dms indeed has positive consensus reversions at col 0 (W->A, W->V)
    assert!(base_dms[0][Residue::A.as_usize()] > 0.5);
    assert!(base_dms[0][Residue::V.as_usize()] > 0.0);

    let res = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, n_rows, 200.0)
        .expect("GEMME activates");

    let epi_a = res.dms_delta_e_epistatic[0][Residue::A.as_usize()];
    let epi_v = res.dms_delta_e_epistatic[0][Residue::V.as_usize()];
    let epi_p = res.dms_delta_e_epistatic[0][Residue::P.as_usize()];
    let comb_a = res.dms_delta_e_combined[0][Residue::A.as_usize()];
    // Under canonical Laine (2019) Eqs. 2-8 (`INV-GEMME-CANONICAL-EQ2-8-9`), `PE_Epi` is a
    // non-positive evolutionary-distance penalty while `PE_Ind` carries positive consensus-reversion
    // log-odds, yielding strictly positive combined score for W->A and strict monotonicity A > V > P.
    assert!(
        comb_a > 0.0,
        "Consensus reversion W->A must yield strictly positive combined GEMME score, got {comb_a}"
    );
    assert!(
        epi_a <= 0.0 && epi_a > epi_v && epi_v > epi_p,
        "Canonical GEMME epistatic scores must remain non-positive and preserve rank monotonicity: A={epi_a} > V={epi_v} > P={epi_p}"
    );
    // WT zero-point must remain strictly 0.0
    assert_eq!(
        res.dms_delta_e_epistatic[0][Residue::W.as_usize()].to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        res.dms_delta_e_combined[0][Residue::W.as_usize()].to_bits(),
        0.0f32.to_bits()
    );
}

#[test]
fn canonical_gemme_all_column_epistasis_preserves_close_consensus_reversion_and_vetoes_distant_clade()
 {
    // Build a 32-column MSA where WT at col 0 has rare residue `P` (12), close homologs
    // (1..2 mutations, ~94% ID) overwhelmingly carry consensus `A` (0), and a distant clade
    // (16 mutations, ~50% ID, >= 10% frequency) carries incompatible `W` (18).
    let c_len = 32usize;
    let mut centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
    centroid[0] = Residue::P;
    let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

    let mut flat = Vec::new();
    flat.extend_from_slice(&base); // row 0: query (`P` at col 0)
    // 10 close homologs sharing WT `P` at col 0 (`count_wt = 11`)
    for i in 0..10usize {
        let mut r = base.clone();
        let p = 10 + (i % 10);
        r[p] = (base[p] + 1 + u8::try_from(i % 2).expect("fits")) % 20;
        flat.extend_from_slice(&r);
    }
    // 22 homologs carrying consensus reversion `A` at col 0 (`count_A = 22 > count_wt`):
    // 4 very close homologs (small `d_eff`) + 18 mid-divergent homologs spanning 2 sub-branches
    // so `T_JET(0)` is substantial (~0.35..0.60).
    for i in 0..22usize {
        let mut r = base.clone();
        r[0] = Residue::A.as_u8();
        if i < 4 {
            r[10 + i] = (base[10 + i] + 1) % 20;
        } else if i < 13 {
            for k in 4..10 {
                r[k] = (base[k] + 2) % 20;
            }
            r[10 + (i % 6)] = (base[10 + (i % 6)] + 1 + u8::try_from(i / 8).expect("fits")) % 20;
        } else {
            for k in 4..12 {
                r[k] = (base[k] + 3) % 20;
            }
            r[12 + (i % 6)] = (base[12 + (i % 6)] + 1 + u8::try_from(i / 15).expect("fits")) % 20;
        }
        flat.extend_from_slice(&r);
    }
    // 6 distant homologs (~50% ID, > 15% frequency): coherent distant clade carrying incompatible `W`
    for i in 0..6usize {
        let mut r = base.clone();
        r[0] = Residue::W.as_u8();
        for k in 12..28 {
            r[k] = (base[k] + 5) % 20;
        }
        r[28 + (i % 4)] = (base[28 + (i % 4)] + 1 + u8::try_from(i / 4).expect("fits")) % 20;
        flat.extend_from_slice(&r);
    }
    let n_rows = flat.len() / c_len;
    let mut col_masks = vec![[SampledRowBitmask::default(); 21]; c_len];
    for r in 0..n_rows {
        let word = r >> 6;
        let bit = 1u64 << (r & 63);
        for c in 0..c_len {
            let aa = usize::from(flat[r * c_len + c]);
            col_masks[c][aa].0[word] |= bit;
            col_masks[c][NON_GAP_BITMASK_SLOT].0[word] |= bit;
        }
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("fits u16"),
        effective_neff: 30.0,
        col_residue_masks: col_masks,
        dms_delta_e: vec![[0.0f32; 20]; c_len],
        ultraconserved_flags: vec![false; c_len],
        dominant_residues: centroid.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(156).expect("nonzero"),
            evaluated_seqs: u32::try_from(n_rows).expect("rows fit u32"),
            active_columns: 8,
            coordinate_frame: crate::epistasis::EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_gemme_from_flat_msa(&flat, n_rows);
    assert_eq!(
        table.fitness_model(),
        EpistaticFitnessModel::GemmeTraceAndMinDist
    );

    let scores = table.evaluate_all_column_epistasis_for_construct(&centroid);
    let score_a = scores[0][Residue::A.as_usize()];
    let score_w = scores[0][Residue::W.as_usize()];
    assert!(
        score_a >= 0.0,
        "frequent close-homolog consensus reversion P->A must stay >= 0.0 (never vetoed by < -0.25): got {score_a}"
    );
    assert!(
        score_w < -0.25,
        "frequent distant-clade incompatible substitution P->W must be vetoed (< -0.25): got {score_w}"
    );

    // Rebasing check when construct != centroid (`construct[0] = W`, centroid `[0] = P`):
    // reverting `W -> A` must be strictly positive while `W -> W` is exact 0.0.
    let mut alt_construct = centroid.clone();
    alt_construct[0] = Residue::W;
    let rebased = table.evaluate_all_column_epistasis_for_construct(&alt_construct);
    assert_eq!(
        rebased[0][Residue::W.as_usize()].to_bits(),
        0.0f32.to_bits()
    );
    assert!(
        rebased[0][Residue::A.as_usize()] > 0.0,
        "rebased W->A reversion must be strictly positive, got {}",
        rebased[0][Residue::A.as_usize()]
    );
}

#[test]
fn w1b_bom_stripping_and_batch_empty_record_preservation() -> anyhow::Result<()> {
    // 1. SYN-1: Single, repeated, whitespace-interleaved, and concatenated UTF-8 BOMs strip cleanly.
    let seq = "MSHHWGYGKHNGPEHWHKDF";
    let plain = format!(">α-CAH2 🧪\n{seq}");
    let with_bom = format!("\u{feff}>α-CAH2 🧪\n{seq}");
    let multi_bom = format!("  \u{feff}\u{feff} >α-CAH2 🧪\n\u{feff}{seq}");

    assert_eq!(
        extract_construct_residues_clean(&with_bom),
        extract_construct_residues_clean(&plain)
    );
    assert_eq!(
        extract_construct_residues_clean(&multi_bom),
        extract_construct_residues_clean(&plain)
    );
    assert_eq!(extract_construct_residues_clean(&with_bom).len(), 20);

    let (lbl_plain, res_plain) = parse_labeled_construct_sequence(&plain, 0)?;
    let (lbl_bom, res_bom) = parse_labeled_construct_sequence(&with_bom, 0)?;
    assert_eq!(lbl_bom, lbl_plain);
    assert_eq!(lbl_bom, "α-CAH2");
    assert_eq!(res_bom, res_plain);

    let (lbl_tol, res_tol) = parse_labeled_construct_sequence_tolerant(&multi_bom, 0)?;
    assert_eq!(lbl_tol, "α-CAH2");
    assert_eq!(res_tol, res_plain);

    // 2. SYN-1 + SYN-3: Batch FASTA strips BOMs (including concatenated records), preserves empty
    //    records as `"label:"`, preserves multi-line record breaks, and still rejects BOM-only input.
    assert!(parse_batch_fasta_constructs("\u{feff}   \n\u{feff} ").is_err());
    let batch_raw = "\u{feff}>empty_one\n\u{feff}>prose\nhello world protein\n\u{feff}>v1\nACDEF\nGHIKL\n>empty_tail\n";
    let batch = parse_batch_fasta_constructs(batch_raw)?;
    assert_eq!(
        batch,
        vec![
            "empty_one:",
            "prose:hello world protein",
            "v1:ACDEF\nGHIKL",
            "empty_tail:",
        ]
    );
    let (v1_lbl, v1_res) = parse_labeled_construct_sequence_tolerant(&batch[2], 2)?;
    assert_eq!(v1_lbl, "v1");
    assert_eq!(v1_res.len(), 10);
    Ok(())
}

#[test]
fn rm171_r1_site_context_enforces_128b_ceiling_with_overflow_suffix() {
    use super::site_context::{
        ConstructMutationEvent, MAX_SITE_CTX_BYTES, PerResidue3dSiteTrack, Residue3dSiteEntry,
        ResidueBurialClass, ResidueDsspClass, Site1dFlags, SmallAsciiTag,
        format_bounded_site_context,
    };
    let mut flags = Site1dFlags::EMPTY;
    flags.set(Site1dFlags::DISULFIDE);
    flags.set(Site1dFlags::TM);
    flags.set(Site1dFlags::SP);
    flags.set(Site1dFlags::IDR);
    let max_entry = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Core),
        dssp: Some(ResidueDsspClass::Helix),
        cofactor_ccd: SmallAsciiTag::from_ascii_str("12345678"),
        cofactor_prefix: SiteLigandPrefix::Cofactor,
        interface_partner: SmallAsciiTag::from_ascii_str("ABCDEFGH"),
        interface_dist_tenths: 80,
        disulfide_partner_pos1: None,
        flags,
    };
    let track = PerResidue3dSiteTrack {
        entries: vec![max_entry; 200],
    };
    let events: Vec<ConstructMutationEvent> = (1u16..=6)
        .map(|k| ConstructMutationEvent::DelSpan {
            start1: k * 20,
            end1: k * 20 + 10,
        })
        .collect();
    let site = format_bounded_site_context(&track, &events).expect("annotated site");
    assert!(
        site.len() <= MAX_SITE_CTX_BYTES,
        "site len {} > {MAX_SITE_CTX_BYTES}: {site}",
        site.len()
    );
    assert!(
        site.contains(";+"),
        "expected overflow suffix ';+<rem>' when truncated under 128 B: {site}"
    );
}

#[test]
fn rm171_r1_mpnn_3d_only_terminal_insertion_and_nan_demotion() -> anyhow::Result<()> {
    let ref_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let ref_res = extract_construct_residues_clean(ref_seq);
    let ref_to_atom: Vec<Option<usize>> = (0..ref_res.len()).map(Some).collect();
    let mut ddg = vec![[0.0_f32; 20]; ref_res.len()];
    // Inject a NaN at position 10 -> Alanine so a candidate hitting it fails closed (never Scored+None)
    ddg[10][Residue::A.as_usize()] = f32::NAN;

    let batch = vec![
        format!("wt:{ref_seq}"),
        format!("n_term_ins:GGG{ref_seq}"),
        format!("c_term_ins:{ref_seq}GGG"),
        format!("nan_mut:{}A{}", &ref_seq[..10], &ref_seq[11..]),
    ];
    let res = evaluate_mpnn_3d_only_batch(&ref_res, &ref_to_atom, &ddg, None, &batch)?;
    let n_ins = res
        .entries
        .iter()
        .find(|e| e.construct_label == "n_term_ins")
        .expect("n_term_ins");
    let c_ins = res
        .entries
        .iter()
        .find(|e| e.construct_label == "c_term_ins")
        .expect("c_term_ins");
    let nan_row = res
        .entries
        .iter()
        .find(|e| e.construct_label == "nan_mut")
        .expect("nan_mut");

    for row in [n_ins, c_ins] {
        assert_eq!(row.status, BatchVariantStatus::UnscoredOutsideCoverage);
        assert!(row.composite_score.is_none());
        assert_eq!(row.mutated_sites, 3);
        assert!(
            !row.unscored_positions.is_empty()
                && row.unscored_positions.len() <= usize::from(row.mutated_sites)
        );
    }
    assert_ne!(
        nan_row.status,
        BatchVariantStatus::Scored,
        "non-finite MPNN score must demote out of Scored"
    );
    assert!(nan_row.composite_score.is_none());
    Ok(())
}

#[test]
fn rm171_r1_auto_anchored_batch_drops_mismatched_ref_to_mpnn_atom_frame() -> anyhow::Result<()> {
    // 20-aa MSA centroid; construct_seqs[0] has a 6-aa N-terminal overhang (unaligned to centroid)
    // and Auto policy resolves ParentAnchored from construct_seqs[0]. Even with a non-empty
    // `ref_to_mpnn_atom` (from centroid frame), overhang mutations at pos 2 MUST NOT read wrong
    // centroid-frame MPNN scores; they must land in `UnscoredOutsideCoverage`.
    let centroid_str = "MAKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKV";
    let centroid_res = extract_construct_residues_clean(centroid_str);
    let table = build_cropped_dms_test_table(&centroid_res);
    let full_centroid: String = table
        .centroid_residues
        .iter()
        .map(|r| r.to_char())
        .collect();
    let centroid_to_atom: Vec<Option<usize>> =
        (0..table.centroid_residues.len()).map(Some).collect();
    let ddg = vec![[-5.0_f32; 20]; table.centroid_residues.len()];
    let rel = vec![SiteFusionReliability::NEUTRAL; table.centroid_residues.len()];
    let mpnn_ctx = BatchMpnnContext {
        col_to_mpnn_atom: &centroid_to_atom,
        ref_to_mpnn_atom: Some(&centroid_to_atom),
        ddg_log_odds: &ddg,
        scale: build_a3_test_scale(64.0, 0.9, 1.0),
        atom_reliability: Some(&rel),
        model_label: Some("protein_mpnn_test"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let anchor_seq = format!("GGGGGG{full_centroid}");
    let mut overhang_mut = anchor_seq.clone().into_bytes();
    overhang_mut[1] = b'P';
    let seqs = vec![
        format!("c0:{anchor_seq}"),
        format!(
            "c1_overhang:{}",
            String::from_utf8(overhang_mut).expect("ascii")
        ),
    ];
    let res = table.evaluate_construct_batch_with_options(
        &seqs,
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::Auto,
            mpnn_context: Some(mpnn_ctx),
            ..BatchEvalOptions::default()
        },
    )?;
    assert_eq!(res.meta.ranking_mode, BatchRankingMode::ParentAnchored);
    let c1 = res
        .entries
        .iter()
        .find(|e| e.construct_label == "c1_overhang")
        .expect("c1_overhang");
    assert_eq!(
        c1.status,
        BatchVariantStatus::UnscoredOutsideCoverage,
        "unexpected c1 row: {c1:?}"
    );
    assert!(c1.composite_score.is_none());
    assert!(c1.mpnn_3d_delta_e.is_none());
    Ok(())
}

#[test]
fn rm171_r2_overhang_indels_with_indel_3d_and_terminal_insertions_abstain() -> anyhow::Result<()> {
    let core_str = "MAKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKV";
    let core_res = extract_construct_residues_clean(core_str);
    let table = build_cropped_dms_test_table(&core_res);
    let full_centroid: String = table
        .centroid_residues
        .iter()
        .map(|r| r.to_char())
        .collect();
    let c_len = table.centroid_residues.len();

    // 1. Parent with an 8-aa C-terminal overhang strictly outside the MSA centroid, WITH active
    //    `indel_3d_context: Some(...)` (`has_indel_3d == true`). Both an overhang deletion and an
    //    overhang insertion MUST abstain (`UnscoredOutsideCoverage`, `composite_score: None`,
    //    `msa_delta_e: None`, `primary_edit: None`, non-empty `unscored_positions`).
    let parent_with_overhang = format!("{full_centroid}PPPPPPPP");
    let parent_res = extract_construct_residues_clean(&parent_with_overhang);
    let col_to_atom: Vec<Option<usize>> = (0..c_len).map(Some).collect();
    let indel_sites: Vec<super::indel_3d::Indel3dAtomSite> = (0..c_len)
        .map(|i| super::indel_3d::Indel3dAtomSite {
            ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
            chain_seg_id: 0,
            reliability: SiteFusionReliability::NEUTRAL,
            ss_class: super::indel_3d::IndelSsClass::CoilLoop,
            mpnn_info_unit: super::OptionalUnitQ8::NONE,
        })
        .collect();
    let indel_ctx = super::indel_3d::Indel3dContext {
        sites: &indel_sites,
        col_to_atom: &col_to_atom,
        msa_context: MsaFusionContext::new_sanitized(64.0, 0.9),
    };
    let overhang_del = format!("{full_centroid}PPPPP");
    let overhang_ins = format!("{full_centroid}PPPPGGGPPPP");
    let seqs_overhang = vec![
        format!("del_oh:{overhang_del}"),
        format!("ins_oh:{overhang_ins}"),
    ];
    let res_oh = table.evaluate_construct_batch_with_options(
        &seqs_overhang,
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
            indel_3d_context: Some(indel_ctx),
            ..BatchEvalOptions::default()
        },
    )?;
    for lbl in ["del_oh", "ins_oh"] {
        let row = res_oh
            .entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl);
        assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{lbl} must abstain even with indel_3d_context active: {row:?}"
        );
        assert!(row.composite_score.is_none());
        assert!(row.msa_delta_e.is_none());
        assert!(row.primary_edit.is_none());
        assert!(!row.unscored_positions.is_empty());
    }

    // 2. Parent whose termini ARE MSA-aligned (`full_centroid`): N-/C-terminal insertions are
    //    never scored by MSA HMM or 3D indel scorers and MUST yield `UnscoredOutsideCoverage`.
    let aligned_parent_res = extract_construct_residues_clean(&full_centroid);
    let seqs_term_ins = vec![
        format!("n_ins:GGG{full_centroid}"),
        format!("c_ins:{full_centroid}GGG"),
    ];
    let res_term = table.evaluate_construct_batch_with_options(
        &seqs_term_ins,
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&aligned_parent_res),
            indel_3d_context: Some(indel_ctx),
            ..BatchEvalOptions::default()
        },
    )?;
    for lbl in ["n_ins", "c_ins"] {
        let row = res_term
            .entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl);
        assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{lbl} terminal insertion must abstain: {row:?}"
        );
        assert!(row.composite_score.is_none());
        assert!(row.msa_delta_e.is_none());
        assert!(row.primary_edit.is_none());
        assert!(!row.unscored_positions.is_empty());
    }
    Ok(())
}

#[test]
fn rm171_r2_mpnn_3d_only_unmodeled_deletion_abstains() -> anyhow::Result<()> {
    let ref_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let ref_res = extract_construct_residues_clean(ref_seq);
    // Positions 0..5 (N-term) and 18..21 (internal loop) are unmodeled (`None`).
    let mut ref_to_atom: Vec<Option<usize>> = (0..ref_res.len()).map(Some).collect();
    for slot in &mut ref_to_atom[0..5] {
        *slot = None;
    }
    for slot in &mut ref_to_atom[18..21] {
        *slot = None;
    }
    let ddg = vec![[-1.0_f32; 20]; ref_res.len()];

    let batch = vec![
        format!("wt:{ref_seq}"),
        format!("del_unmodeled_nterm:{}", &ref_seq[3..]),
        format!("del_unmodeled_loop:{}{}", &ref_seq[..18], &ref_seq[21..]),
    ];
    let res = evaluate_mpnn_3d_only_batch(&ref_res, &ref_to_atom, &ddg, None, &batch)?;
    for lbl in ["del_unmodeled_nterm", "del_unmodeled_loop"] {
        let row = res
            .entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl);
        assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{lbl} must abstain when all deleted residues are unmodeled: {row:?}"
        );
        assert!(row.composite_score.is_none());
        assert!(row.mpnn_3d_delta_e.is_none());
        assert_eq!(row.unscored_positions.len(), 3);
    }
    Ok(())
}

#[test]
fn rm171_r3_tagged_initiator_met1_symmetry_and_indel_guard() -> anyhow::Result<()> {
    let base_str = "MTCDEFGHIKLNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let base_res = extract_construct_residues_clean(base_str);
    let table = build_cropped_dms_test_table(&base_res);
    let base: String = table
        .centroid_residues
        .iter()
        .map(|r| r.to_char())
        .collect();
    assert!(base.starts_with('M'));
    let tag = "MGSSHHHHHHSSGENLYFQS";

    // (a) Tagged parent retaining intact Met1 + untagged candidate with 1-aa C-terminal insertion:
    //     MUST abstain as UnscoredOutsideCoverage (no spurious N-terminal Met1 deletion!).
    let tagged_parent_intact_m = format!("{tag}{base}");
    let tagged_parent_res = extract_construct_residues_clean(&tagged_parent_intact_m);
    let c_ins_1aa = format!("{base}G");
    let res_a = table.evaluate_construct_batch_with_options(
        &[format!("wt:{base}"), format!("c_ins_1aa:{c_ins_1aa}")],
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&tagged_parent_res),
            ..BatchEvalOptions::default()
        },
    )?;
    let row_a = res_a
        .entries
        .iter()
        .find(|e| e.construct_label == "c_ins_1aa")
        .expect("c_ins_1aa");
    assert_eq!(
        row_a.status,
        BatchVariantStatus::UnscoredOutsideCoverage,
        "1-aa C-term insertion vs tagged parent with intact Met1 must abstain: {row_a:?}"
    );
    assert!(row_a.composite_score.is_none());
    assert!(row_a.primary_edit.is_none());

    // (b) Untagged parent vs tagged candidate retaining intact Met1 + 1-aa internal deletion:
    //     MUST NOT fabricate an N-terminal Met1 insertion in unscored_positions.
    let untagged_parent_res = extract_construct_residues_clean(&base);
    let tagged_intact_m_del1 = format!("{tag}{}{}", &base[..20], &base[21..]);
    let res_b = table.evaluate_construct_batch_with_options(
        &[format!("del1:{tagged_intact_m_del1}")],
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&untagged_parent_res),
            ..BatchEvalOptions::default()
        },
    )?;
    let row_b = &res_b.entries[0];
    assert_eq!(row_b.status, BatchVariantStatus::Scored);
    assert_eq!(row_b.mutated_sites, 1, "expected exact 1-aa del: {row_b:?}");
    assert!(
        row_b.unscored_positions.is_empty(),
        "must not fabricate unscored Met1 insertion: {row_b:?}"
    );

    // (c) Untagged parent with unaligned C-overhang vs tagged candidate replacing Met1 + overhang
    //     deletion: symmetric f_r == 1 exemption MUST prevent spurious Met1 deletion scoring.
    let parent_oh = format!("{base}PPPPPPPP");
    let parent_oh_res = extract_construct_residues_clean(&parent_oh);
    let tagged_no_m_oh_del = format!("{tag}{}PPPPP", &base[1..]);
    let res_c = table.evaluate_construct_batch_with_options(
        &[format!("oh_del:{tagged_no_m_oh_del}")],
        BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_oh_res),
            ..BatchEvalOptions::default()
        },
    )?;
    let row_c = &res_c.entries[0];
    assert_eq!(
        row_c.status,
        BatchVariantStatus::UnscoredOutsideCoverage,
        "tagged Met1-replaced + overhang-only deletion must abstain: {row_c:?}"
    );
    assert!(row_c.composite_score.is_none());
    assert!(row_c.primary_edit.is_none());
    Ok(())
}

#[test]
fn rm171_r3_mpnn_3d_only_indel_3d_sites_unmodeled_deletion_zero_penalty() -> anyhow::Result<()> {
    let ref_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let ref_res = extract_construct_residues_clean(ref_seq);
    let mut ref_to_atom: Vec<Option<usize>> = (0..ref_res.len()).map(Some).collect();
    for slot in &mut ref_to_atom[0..5] {
        *slot = None;
    }
    let ddg = vec![[0.0_f32; 20]; ref_res.len()];
    let sites: Vec<super::indel_3d::Indel3dAtomSite> = (0..ref_res.len())
        .map(|i| super::indel_3d::Indel3dAtomSite {
            ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
            chain_seg_id: 0,
            reliability: SiteFusionReliability::NEUTRAL,
            ss_class: super::indel_3d::IndelSsClass::CoilLoop,
            mpnn_info_unit: super::OptionalUnitQ8::NONE,
        })
        .collect();
    let opts = Mpnn3dOnlyOptions {
        indel_3d_sites: Some(&sites),
        ..Mpnn3dOnlyOptions::default()
    };

    // Pure unmodeled deletion: abstains in batch and yields 0.0 penalty in single-construct mode.
    let del_only = &ref_seq[3..];
    let del_only_res = extract_construct_residues_clean(del_only);
    let single = evaluate_mpnn_3d_only_construct_with_options(
        &del_only_res,
        &ref_res,
        &ref_to_atom,
        &ddg,
        opts,
        None,
    );
    assert!(
        single.summary.delta_e_total.abs() < 1e-6,
        "pure unmodeled deletion must not add 3D gap penalty: {:?}",
        single.summary
    );

    // Hybrid (unmodeled del(1..=3) + modeled neutral A21V at 0.0 nats):
    // composite_score MUST be 0.0 (not -3.2) and primary_edit MUST NOT blame del1-3.
    let mut hybrid_bytes = del_only.as_bytes().to_vec();
    hybrid_bytes[17] = b'V'; // ref pos 21 (0-based 20 -> 17 after 3-aa N-del)
    let hybrid_seq = String::from_utf8(hybrid_bytes).expect("utf8");
    let res = evaluate_mpnn_3d_only_batch_with_3d_options(
        &ref_res,
        &ref_to_atom,
        &ddg,
        &[
            format!("wt:{ref_seq}"),
            format!("del_only:{del_only}"),
            format!("hybrid:{hybrid_seq}"),
        ],
        opts,
    )?;
    let by = |lbl: &str| {
        res.entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    assert_eq!(
        by("del_only").status,
        BatchVariantStatus::UnscoredOutsideCoverage
    );
    assert!(by("del_only").composite_score.is_none());
    let hyb = by("hybrid");
    assert_eq!(hyb.status, BatchVariantStatus::Scored);
    assert!(
        hyb.composite_score.expect("hybrid score").abs() < 1e-5,
        "unmodeled deletion must contribute 0.0 bits even with indel_3d_sites: {hyb:?}"
    );
    assert!(
        !hyb.primary_edit.as_deref().unwrap_or("").starts_with("del"),
        "primary_edit must not blame unscored deletion: {hyb:?}"
    );
    assert_eq!(hyb.unscored_positions.len(), 3);
    Ok(())
}

#[test]
fn rm171_r3_mpnn_3d_only_overhang_internal_insertion_abstains() -> anyhow::Result<()> {
    let core = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let ref_seq = format!("{core}PPPPPPPP");
    let ref_res = extract_construct_residues_clean(&ref_seq);
    let mut ref_to_atom: Vec<Option<usize>> = (0..core.len()).map(Some).collect();
    ref_to_atom.resize(ref_res.len(), None);
    let ddg = vec![[-1.0_f32; 20]; core.len()];
    let sites: Vec<super::indel_3d::Indel3dAtomSite> = (0..core.len())
        .map(|i| super::indel_3d::Indel3dAtomSite {
            ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
            chain_seg_id: 0,
            reliability: SiteFusionReliability::NEUTRAL,
            ss_class: super::indel_3d::IndelSsClass::CoilLoop,
            mpnn_info_unit: super::OptionalUnitQ8::NONE,
        })
        .collect();
    let batch = vec![
        format!("wt:{ref_seq}"),
        format!("oh_ins:{core}PPPPGGGPPPP"),
        format!("core_ins:{}GGG{}PPPPPPPP", &core[..20], &core[20..]),
    ];

    for indel_3d_sites in [None, Some(sites.as_slice())] {
        let res = evaluate_mpnn_3d_only_batch_with_3d_options(
            &ref_res,
            &ref_to_atom,
            &ddg,
            &batch,
            Mpnn3dOnlyOptions {
                indel_3d_sites,
                ..Mpnn3dOnlyOptions::default()
            },
        )?;
        let by = |lbl: &str| {
            res.entries
                .iter()
                .find(|e| e.construct_label == lbl)
                .expect(lbl)
        };
        let oh = by("oh_ins");
        assert_eq!(
            oh.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "unmodeled overhang insertion must abstain: {oh:?}"
        );
        assert!(oh.composite_score.is_none());
        assert!(oh.mpnn_3d_delta_e.is_none());
        assert!(oh.primary_edit.is_none());
        assert!(!oh.unscored_positions.is_empty());

        let ci = by("core_ins");
        assert_eq!(ci.status, BatchVariantStatus::Scored);
        assert!(ci.composite_score.expect("core_ins score") < 0.0);
        assert!(ci.unscored_positions.is_empty());
    }
    Ok(())
}

#[test]
fn mpnn_relative_ddg_tri_state_contract_and_baseline_shift_invariance() {
    use super::mpnn_ensemble::{
        MpnnRelativeDdg, mpnn_relative_ddg, mpnn_relative_ddg_from_baseline, mpnn_row_ref_baseline,
    };

    let mut row = [0.0_f32; 20];
    for (i, slot) in row.iter_mut().enumerate() {
        *slot = (i as f32) * 0.25 - 1.5;
    }
    // Canonical finite relative delta & exact zero self-substitution.
    let d_ac = mpnn_relative_ddg(&row, Residue::A, Residue::C);
    assert_eq!(d_ac, MpnnRelativeDdg::Finite(row[1] - row[0]));
    assert_eq!(
        mpnn_relative_ddg(&row, Residue::D, Residue::D),
        MpnnRelativeDdg::Finite(0.0)
    );
    // Hoisted baseline matches direct lookup bit-for-bit.
    let base = mpnn_row_ref_baseline(&row, Residue::A)
        .into_finite()
        .expect("finite");
    assert_eq!(
        mpnn_relative_ddg_from_baseline(&row, base, Residue::C.as_usize()),
        d_ac
    );

    // Non-canonical residues (`U`/`O`/`B`/`Z`/`J`/`X`) return `NonCanonicalResidue`, never panic/poison.
    for non_can in [
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::U,
        Residue::O,
        Residue::X,
    ] {
        assert_eq!(
            mpnn_relative_ddg(&row, non_can, Residue::A),
            MpnnRelativeDdg::NonCanonicalResidue
        );
        assert_eq!(
            mpnn_relative_ddg(&row, Residue::A, non_can),
            MpnnRelativeDdg::NonCanonicalResidue
        );
        assert_eq!(
            mpnn_row_ref_baseline(&row, non_can),
            MpnnRelativeDdg::NonCanonicalResidue
        );
    }

    // Non-finite ref or alt entry returns `NonFiniteTensor` (including self-sub when ref is NaN).
    let mut bad_ref = row;
    bad_ref[Residue::A.as_usize()] = f32::NAN;
    assert_eq!(
        mpnn_relative_ddg(&bad_ref, Residue::A, Residue::C),
        MpnnRelativeDdg::NonFiniteTensor
    );
    assert_eq!(
        mpnn_relative_ddg(&bad_ref, Residue::A, Residue::A),
        MpnnRelativeDdg::NonFiniteTensor
    );
    assert_eq!(
        mpnn_row_ref_baseline(&bad_ref, Residue::A),
        MpnnRelativeDdg::NonFiniteTensor
    );

    let mut bad_alt = row;
    bad_alt[Residue::C.as_usize()] = f32::INFINITY;
    assert_eq!(
        mpnn_relative_ddg(&bad_alt, Residue::A, Residue::C),
        MpnnRelativeDdg::NonFiniteTensor
    );
    assert_eq!(
        mpnn_relative_ddg_from_baseline(&bad_alt, base, Residue::C.as_usize()),
        MpnnRelativeDdg::NonFiniteTensor
    );
}

#[test]
fn mpnn_ensemble_scale_and_wt_delta_are_invariant_to_per_position_baseline_shift() {
    // Uniform per-position additive shift `c` cancels identically across `compute_from_input`
    // and `combine_wt_delta_mutations_with_ablation` (`INV-EPISTASIS-MPNN-REL-DDG-SSOT-4`).
    let (table, ref_res, mpnn_zero) = build_rm153_synthetic_fixture(12);
    let len = ref_res.len();
    let ref_to_col: Vec<Option<usize>> = (0..len).map(Some).collect();
    let ref_to_atom: Vec<Option<usize>> = (0..len).map(Some).collect();
    let mut mpnn_shifted = mpnn_zero.clone();
    for (p, s_row) in mpnn_shifted.iter_mut().enumerate() {
        let shift = 3.25_f32 + (p as f32) * 0.1;
        for slot in s_row.iter_mut() {
            *slot += shift;
        }
    }
    let scale_zero = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &ref_res,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_atom,
        mpnn_ddg_nats: &mpnn_zero,
        atom_reliability: None,
    })
    .expect("zero scale");
    let scale_shifted = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &ref_res,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_atom,
        mpnn_ddg_nats: &mpnn_shifted,
        atom_reliability: None,
    })
    .expect("shifted scale");
    assert!((scale_zero.alpha - scale_shifted.alpha).abs() < 1e-5);

    let wt_ctx = table.prepare_wt_epistasis_context(&ref_res);
    let muts = [(2usize, Residue::W), (5usize, Residue::D)];
    let s_zero = scale_zero.combine_wt_delta_mutations_with_ablation(
        &WtDeltaMpnnInput {
            table: &table,
            wt_ctx: &wt_ctx,
            wt_residues: &ref_res,
            ref_to_mpnn_atom: &ref_to_atom,
            mpnn_ddg_nats: &mpnn_zero,
            atom_reliability: None,
        },
        &muts,
    );
    let s_shifted = scale_shifted.combine_wt_delta_mutations_with_ablation(
        &WtDeltaMpnnInput {
            table: &table,
            wt_ctx: &wt_ctx,
            wt_residues: &ref_res,
            ref_to_mpnn_atom: &ref_to_atom,
            mpnn_ddg_nats: &mpnn_shifted,
            atom_reliability: None,
        },
        &muts,
    );
    assert!((s_zero.total - s_shifted.total).abs() < 1e-4);
    assert!((s_zero.raw_mpnn_nats - s_shifted.raw_mpnn_nats).abs() < 1e-4);
}

fn assert_cassette_batch_rows(entries: &[ConstructBatchRankEntry], ctx: &str) {
    let by = |lbl: &str| {
        entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    assert_eq!(by("wt").status, BatchVariantStatus::Scored, "{ctx} wt");
    assert_eq!(by("wt").mutated_sites, 0, "{ctx} wt");
    assert_eq!(by("wt").primary_edit.as_deref(), None, "{ctx} wt");

    for (lbl, pos) in [("h5a", 5u16), ("q19a", 19u16)] {
        let row = by(lbl);
        assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{ctx} {lbl}"
        );
        assert_eq!(row.mutated_sites, 1, "{ctx} {lbl}");
        assert_eq!(
            row.unscored_positions,
            vec![ConstructPos1::new(pos).expect("pos")],
            "{ctx} {lbl}"
        );
        assert!(row.primary_edit.is_none(), "{ctx} {lbl}");
        assert!(row.composite_score.is_none(), "{ctx} {lbl}");
    }

    let hybrid = by("hybrid");
    assert_eq!(hybrid.status, BatchVariantStatus::Scored, "{ctx} hybrid");
    assert_eq!(hybrid.mutated_sites, 2, "{ctx} hybrid");
    assert_eq!(
        hybrid.unscored_positions,
        vec![ConstructPos1::new(5).expect("pos5")],
        "{ctx} hybrid"
    );
    assert_ne!(hybrid.primary_edit.as_deref(), Some("WT"), "{ctx} hybrid");

    for intact_swap in ["untagged", "hrv3c"] {
        let row = by(intact_swap);
        assert_eq!(
            row.status,
            BatchVariantStatus::Scored,
            "{ctx} {intact_swap}"
        );
        assert_eq!(row.mutated_sites, 0, "{ctx} {intact_swap}");
        assert_eq!(row.primary_edit.as_deref(), None, "{ctx} {intact_swap}");
        assert!(row.unscored_positions.is_empty(), "{ctx} {intact_swap}");
    }
}

#[test]
fn parent_anchored_cassette_edits_route_accurately_across_msa_and_mpnn_3d_only() {
    const TAG_TEV: &str = "MGSSHHHHHHSSGENLYFQG";
    const TAG_HRV3C: &str = "MHHHHHHSSGLEVLFQGP";
    const CORE: &str = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK";

    let core_res = extract_construct_residues_clean(CORE);
    let parent_str = format!("{TAG_TEV}{CORE}");
    let parent_res = extract_construct_residues_clean(&parent_str);
    let mutate_pos1 = |s: &str, pos1: usize, to: u8| -> String {
        let mut b = s.as_bytes().to_vec();
        b[pos1 - 1] = to;
        String::from_utf8(b).expect("ascii")
    };
    let cand_h5a = mutate_pos1(&parent_str, 5, b'A');
    let cand_q19a = mutate_pos1(&parent_str, 19, b'A');
    let cand_hybrid = mutate_pos1(&cand_h5a, 31, b'A');
    let batch = vec![
        format!("wt:{parent_str}"),
        format!("h5a:{cand_h5a}"),
        format!("q19a:{cand_q19a}"),
        format!("hybrid:{cand_hybrid}"),
        format!("untagged:{CORE}"),
        format!("hrv3c:{TAG_HRV3C}{CORE}"),
    ];

    // (A) MSA ParentAnchored path
    let (table, _) = build_rw3_kras_test_table(&core_res, "", None);
    let lb_msa = table
        .evaluate_construct_batch_with_options(
            &batch,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
                reference_envelope: table.aligned_centroid_envelope(&core_res),
                expressed_parent_residues: Some(&parent_res),
                ..BatchEvalOptions::default()
            },
        )
        .expect("msa batch");
    assert_cassette_batch_rows(&lb_msa.entries, "msa");

    // (B) Orphan Mpnn3dOnly parity with tagged expressed parent
    let mut ref_to_atom: Vec<Option<usize>> = vec![None; parent_res.len()];
    for i in 0..core_res.len() {
        ref_to_atom[TAG_TEV.len() + i] = Some(i);
    }
    let mut ddg = vec![[-2.0_f32; 20]; core_res.len()];
    for (i, &aa) in core_res.iter().enumerate() {
        ddg[i][aa.as_usize()] = 0.0;
    }
    let lb_mpnn = evaluate_mpnn_3d_only_batch_with_3d_options(
        &parent_res,
        &ref_to_atom,
        &ddg,
        &batch,
        Mpnn3dOnlyOptions {
            expressed_parent_residues: Some(&parent_res),
            ..Mpnn3dOnlyOptions::default()
        },
    )
    .expect("mpnn 3d batch");
    assert_cassette_batch_rows(&lb_mpnn.entries, "mpnn");
}

fn build_tagged_site_track_fixture() -> (
    Vec<Residue>,
    Vec<Residue>,
    Vec<String>,
    super::site_context::PerResidue3dSiteTrack,
    super::site_context::PerResidue3dSiteTrack,
) {
    use super::site_context::{
        PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass, ResidueDsspClass,
    };
    const TAG_TEV: &str = "MGSSHHHHHHSSGENLYFQG";
    const CORE: &str = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK";
    let core_res = extract_construct_residues_clean(CORE);
    let parent_str = format!("{TAG_TEV}{CORE}");
    let parent_res = extract_construct_residues_clean(&parent_str);
    let mutate_pos1 = |s: &str, pos1: usize, to: u8| -> String {
        let mut b = s.as_bytes().to_vec();
        b[pos1 - 1] = to;
        String::from_utf8(b).expect("ascii")
    };
    let cand_h5a = mutate_pos1(&parent_str, 5, b'A');
    let cand_q19a = mutate_pos1(&parent_str, 19, b'A');
    let cand_hybrid = mutate_pos1(&cand_h5a, 31, b'A');
    let batch = vec![
        format!("wt:{parent_str}"),
        format!("h5a:{cand_h5a}"),
        format!("q19a:{cand_q19a}"),
        format!("hybrid:{cand_hybrid}"),
    ];
    let mut cargo_track = PerResidue3dSiteTrack::empty(core_res.len());
    cargo_track.entries[4] = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Surface),
        dssp: Some(ResidueDsspClass::Strand),
        ..Residue3dSiteEntry::default()
    };
    cargo_track.entries[10] = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Core),
        dssp: Some(ResidueDsspClass::Helix),
        ..Residue3dSiteEntry::default()
    };
    let mut exp_track = PerResidue3dSiteTrack::empty(parent_res.len());
    exp_track.entries[TAG_TEV.len()..].copy_from_slice(&cargo_track.entries);
    (core_res, parent_res, batch, cargo_track, exp_track)
}

#[test]
fn parent_anchored_contextual_cargo_msa_site_track_frame_parity() {
    let (core_res, parent_res, batch, cargo_track, exp_track) = build_tagged_site_track_fixture();
    let (table, _) = build_rw3_kras_test_table(&core_res, "", None);
    for (label, track) in [
        ("msa_exp_track", &exp_track),
        ("msa_cargo_track", &cargo_track),
    ] {
        let lb = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ContextualParent(&core_res),
                    reference_envelope: table.aligned_centroid_envelope(&core_res),
                    site_track: Some(track),
                    expressed_parent_residues: Some(&parent_res),
                    ..BatchEvalOptions::default()
                },
            )
            .expect(label);
        let by = |k: &str| lb.entries.iter().find(|e| e.construct_label == k).expect(k);
        assert_eq!(
            by("h5a").status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{label}"
        );
        assert_eq!(
            by("q19a").status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{label}"
        );
        let hyb = by("hybrid");
        assert_eq!(hyb.status, BatchVariantStatus::Scored, "{label}");
        assert_eq!(hyb.mutated_sites, 2, "{label}");
        assert_eq!(
            hyb.unscored_positions,
            vec![ConstructPos1::new(5).expect("5")],
            "{label}"
        );
        let site = hyb.site.as_deref().unwrap_or("");
        assert!(
            site.contains("31:core,H"),
            "{label}: expected expressed pos 31 site, got {site:?}"
        );
        assert!(
            !site.contains("5:"),
            "{label}: tag pos 5 must never fabricate 3D context: {site:?}"
        );
    }
}

#[test]
fn parent_anchored_mpnn_3d_only_site_track_frame_parity() {
    let (core_res, parent_res, batch, cargo_track, exp_track) = build_tagged_site_track_fixture();
    let ref_to_atom_cargo: Vec<Option<usize>> = (0..core_res.len()).map(Some).collect();
    let mut ddg = vec![[-2.0_f32; 20]; core_res.len()];
    for (i, &aa) in core_res.iter().enumerate() {
        ddg[i][aa.as_usize()] = 0.0;
    }
    for (label, track) in [
        ("mpnn_exp_track", &exp_track),
        ("mpnn_cargo_track", &cargo_track),
    ] {
        let lb = evaluate_mpnn_3d_only_batch_with_3d_options(
            &core_res,
            &ref_to_atom_cargo,
            &ddg,
            &batch,
            Mpnn3dOnlyOptions {
                site_track: Some(track),
                expressed_parent_residues: Some(&parent_res),
                ..Mpnn3dOnlyOptions::default()
            },
        )
        .expect(label);
        let hyb = lb
            .entries
            .iter()
            .find(|e| e.construct_label == "hybrid")
            .expect("hybrid");
        assert_eq!(hyb.status, BatchVariantStatus::Scored, "{label}");
        assert_eq!(
            hyb.unscored_positions,
            vec![ConstructPos1::new(5).expect("5")],
            "{label}"
        );
        assert!(
            hyb.primary_edit
                .as_deref()
                .is_some_and(|d| d.starts_with("E31A")),
            "{label}: expected expressed-frame E31A primary_edit, got {:?}",
            hyb.primary_edit
        );
        let site = hyb.site.as_deref().unwrap_or("");
        assert!(
            site.contains("31:core,H"),
            "{label}: expected expressed pos 31 site, got {site:?}"
        );
        assert!(
            !site.contains("5:"),
            "{label}: tag pos 5 must never fabricate 3D context: {site:?}"
        );
    }
}

#[test]
fn parent_anchored_alt_tag_replacing_met1_preserves_tag_peel_symmetry() {
    const TAG_TEV: &str = "MHHHHHHENLYFQG";
    const TAG_HRV3C: &str = "MHHHHHHLEVLFQGP";
    const CORE: &str = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK";
    let core_res = extract_construct_residues_clean(CORE);
    let tev_with_met = format!("{TAG_TEV}{CORE}");
    let hrv3c_no_met = format!("{TAG_HRV3C}{}", &CORE[1..]);
    let (table, _) = build_rw3_kras_test_table(&core_res, "", None);

    for (dir, parent_s, cand_s) in [
        ("tev_to_hrv3c_drop_met1", &tev_with_met, &hrv3c_no_met),
        ("hrv3c_to_tev_restore_met1", &hrv3c_no_met, &tev_with_met),
    ] {
        let p_res = extract_construct_residues_clean(parent_s);
        let lb = table
            .evaluate_construct_batch_with_options(
                &[format!("swap:{cand_s}")],
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&p_res),
                    reference_envelope: table.aligned_centroid_envelope(&core_res),
                    expressed_parent_residues: Some(&p_res),
                    ..BatchEvalOptions::default()
                },
            )
            .expect(dir);
        let row = &lb.entries[0];
        assert_eq!(row.status, BatchVariantStatus::Scored, "{dir}");
        assert_eq!(
            row.mutated_sites, 0,
            "{dir}: intact swap replacing Met1 must be WT"
        );
        assert_eq!(row.primary_edit.as_deref(), None, "{dir}");
        assert!(row.unscored_positions.is_empty(), "{dir}");
    }
}

#[test]
fn tier1_gemme_20aa_pe_ind_penalizes_ultraconserved_intra_cast_substitutions() {
    // Regression for High #8 (TEM-1 S68A / C75S): 100%-conserved S or C columns must emit
    // strictly negative independent `msa_delta_e` (`PE_Ind`) for intra-CAST substitutions
    // (`S->A`, `C->S`), never `0.0`.
    let centroid = parse_test_aa("MKTAYISKCQISFVKSHFSRQLEERLGLIEVQ");
    let c_len = centroid.len();
    let mut flat = Vec::with_capacity(24 * c_len);
    for row_idx in 0..24usize {
        for (c, &aa) in centroid.iter().enumerate() {
            // Keep col 6 (S) and col 8 (C) 100% conserved; diversify other columns so GEMME activates.
            let r = if c == 6 || c == 8 {
                aa
            } else if (row_idx + c) % 4 == 0 {
                Residue::ALL[(aa.as_usize() + 1 + (row_idx % 5)) % 20]
            } else {
                aa
            };
            flat.push(r.as_u8());
        }
    }
    let gemme = compute_gemme_epistasis_from_flat_msa_with_scope(
        &centroid,
        &flat,
        24,
        24.0,
        GemmeDistanceScope::FullQuery,
    )
    .expect("GEMME activates");
    let s_to_a_indep = gemme.dms_delta_e_indep[6][Residue::A.as_usize()];
    let c_to_s_indep = gemme.dms_delta_e_indep[8][Residue::S.as_usize()];
    assert!(
        s_to_a_indep < -0.15,
        "100%-conserved S->A must yield strictly negative hierarchical 20-AA PE_Ind, got {s_to_a_indep}"
    );
    assert!(
        c_to_s_indep < -0.15,
        "100%-conserved C->S must yield strictly negative hierarchical 20-AA PE_Ind, got {c_to_s_indep}"
    );
}

#[test]
fn tier1_cofactor_blind_apo_mpnn_veto_c0_continuous_and_monotone() {
    let fx = build_a3_parity_fixture(12);
    // C^0 continuity and monotonicity across ddg in [-0.5, +0.5] on cofactor-blind atom.
    let base = fx
        .scale
        .site_fusion_baseline_with_safety(Some(fx.rel[6]), 0.85, true);
    assert!(base.cofactor_blind_veto);
    assert_eq!(base.msa_eff, 1.0);
    let msa_i = -2.5_f32;
    let msa_e = -0.8_f32;
    let mut prev = f32::NEG_INFINITY;
    for ddg in [-0.5_f32, -1e-4, 0.0, 1e-4, 0.5, 2.0] {
        let t = fx
            .scale
            .asymmetric_terms_from_baseline(base, msa_i, msa_e, ddg);
        let fused = t.msa_eff_indep * msa_i
            + t.msa_eff_epi * msa_e
            + t.w_eff * (fx.scale.alpha * t.ddg_eff);
        assert!(
            fused >= prev - 1e-6,
            "Monotonicity violated at ddg={ddg}: {fused} < {prev}"
        );
        if ddg >= 0.0 {
            assert_eq!(t.ddg_eff, 0.0, "Positive apo-MPNN credit must be clamped");
            assert!(
                (fused - (msa_i + msa_e)).abs() < 1e-5,
                "Positive apo-MPNN at masked metal/disulfide site must equal pure MSA score"
            );
        }
        prev = fused;
    }
    let f_neg = {
        let t = fx
            .scale
            .asymmetric_terms_from_baseline(base, msa_i, msa_e, -1e-4);
        t.msa_eff_indep * msa_i + t.msa_eff_epi * msa_e + t.w_eff * (fx.scale.alpha * t.ddg_eff)
    };
    let f_zero = {
        let t = fx
            .scale
            .asymmetric_terms_from_baseline(base, msa_i, msa_e, 0.0);
        t.msa_eff_indep * msa_i + t.msa_eff_epi * msa_e + t.w_eff * (fx.scale.alpha * t.ddg_eff)
    };
    assert!(
        (f_zero - f_neg).abs() < 1e-3,
        "Cofactor-blind veto must be C^0-continuous at ddg=0: f(-1e-4)={f_neg}, f(0)={f_zero}"
    );
}

#[test]
fn tier1_oxidizing_dms_redox_cys_warning_and_metal_site_token() {
    let fx = build_a3_parity_fixture(12);
    let mut blind_mask = vec![false; 12];
    blind_mask[6] = true;
    let safety = EpistasisSiteSafetyContext {
        cofactor_blind_mpnn_atom_mask: Some(&blind_mask),
        template_mismatch_mpnn_atom_mask: None,
        redox_regime: CompartmentRedoxRegime::OxidizingDisulfide,
    };

    // OxidizingDisulfide DMS flags unpaired `-> Cys` across MsaOnly and Mpnn3dOnly
    // while keeping raw mpnn_3d_delta_e transparent and clamping positive apo-MPNN boost on pos 7 (idx 6).
    let mut subopt_seq = fx.centroid.clone();
    subopt_seq[6] = Residue::W;
    let dms_msa = fx
        .table
        .scan_windowed_dms_with_safety(
            Some(&subopt_seq),
            7,
            7,
            20,
            WindowedDmsScanOptions {
                redox_regime: CompartmentRedoxRegime::OxidizingDisulfide,
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("msa-only oxidizing dms");
    // Unfiltered sweep checks redox flag on `-> C` even if C is not in top-3 stabilizing choices
    let raw_msa_ox = fx
        .table
        .sweep_window_single_mutants_unfiltered(
            Some(&subopt_seq),
            7,
            7,
            WindowedDmsScanOptions {
                redox_regime: CompartmentRedoxRegime::OxidizingDisulfide,
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("raw msa ox");
    assert!(
        raw_msa_ox
            .iter()
            .any(|e| e.mut_aa == 'C' && e.redox_cys_warning)
    );
    assert!(
        raw_msa_ox
            .iter()
            .filter(|e| e.mut_aa != 'C')
            .all(|e| !e.redox_cys_warning)
    );
    assert_eq!(
        dms_msa.oxidizing_redox_cys_note.is_some(),
        dms_msa
            .top_single_mutants
            .iter()
            .any(|e| e.redox_cys_warning)
    );

    // Mpnn3dOnly: positive apo-MPNN boost on cofactor-blind pos 7 (idx 6) is clamped to 0.0,
    // so W does not enter stabilizing `top_single_mutants` (> 0.0), while a non-blind site with
    // positive `-> C` emits `redox_cys_warning` and `oxidizing_redox_cys_note`.
    let dms_3d_blind = scan_windowed_dms_mpnn_3d_only_with_safety(
        &fx.centroid,
        &fx.mapping,
        &fx.mpnn,
        (7, 7, 20),
        None,
        safety,
    )
    .expect("mpnn3d oxidizing + cofactor-blind dms");
    assert!(
        !dms_3d_blind
            .top_single_mutants
            .iter()
            .any(|e| e.mut_aa == 'W'),
        "Positive apo-MPNN clamped to 0.0 on cofactor-blind site must not surface as stabilizing"
    );
    let mut mpnn_cys = fx.mpnn.clone();
    mpnn_cys[5][Residue::C.as_usize()] = mpnn_cys[5][fx.centroid[5].as_usize()] + 2.5;
    let dms_3d_cys = scan_windowed_dms_mpnn_3d_only_with_safety(
        &fx.centroid,
        &fx.mapping,
        &mpnn_cys,
        (6, 6, 20),
        None,
        safety,
    )
    .expect("mpnn3d oxidizing -> C");
    assert!(
        dms_3d_cys
            .top_single_mutants
            .iter()
            .any(|e| e.mut_aa == 'C' && e.redox_cys_warning)
    );
    assert!(dms_3d_cys.oxidizing_redox_cys_note.is_some());

    // 3. Site1dFlags::METAL_LIGAND renders "metal" token in site context string.
    let mut track = PerResidue3dSiteTrack::empty(4);
    track.entries[2].flags = Site1dFlags::EMPTY.union(Site1dFlags::METAL_LIGAND);
    let site_str = format_bounded_site_context(
        &track,
        &[ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(3).expect("pos3"),
        }],
    )
    .expect("site string");
    assert!(
        site_str.contains("metal"),
        "Expected 'metal' token in site context, got {site_str:?}"
    );
}

#[test]
fn ki08_unmodeled_idr_rsalor_continuity_and_conservation_protection() {
    let deep_msa = MsaFusionContext::new_sanitized(350.0, 1.0);
    let scale = build_a3_test_scale(350.0, 1.0, 1.25);

    // 1. Exact C^0 boundary equivalence between PredictedPlddt(0) + hse_up=0 and unmodeled baseline.
    for cons in [0.0_f32, 0.25, 0.5, 0.85, 1.0, f32::NAN, -0.5] {
        let b_unmod = scale.unmodeled_site_fusion_baseline(cons);
        let b_lim =
            scale.site_fusion_baseline(Some(SiteFusionReliability::UNMODELED_DISORDERED), cons);
        assert_eq!(b_unmod, b_lim);
        assert_eq!(b_unmod.w_mpnn, 0.0);
        assert_eq!(b_unmod.epi_fold_conf, 0.0);
        assert_eq!(b_unmod.msa_eff_epi(), 0.0);
        assert_eq!(b_unmod.msa_eff.to_bits(), b_unmod.rsalor_rho.to_bits());
    }
    // Variable unmodeled IDR attenuates to 0.25x, while conserved IDR SLiM retains conservation protection.
    let rho_var = scale.unmodeled_site_fusion_baseline(0.0).msa_eff;
    let rho_mid = scale.unmodeled_site_fusion_baseline(0.5).msa_eff;
    let rho_slim = scale.unmodeled_site_fusion_baseline(1.0).msa_eff;
    assert!(
        (rho_var - 0.25).abs() < 1e-6,
        "Variable IDR must attenuate to 0.25, got {rho_var}"
    );
    assert!(rho_var < rho_mid && rho_mid < rho_slim && rho_slim <= 1.0);

    // 2. PredictedPlddt(0..=100) is strictly monotone in pLDDT for both rsalor_msa_scale and
    //    epi_fold_confidence; low-pLDDT spaghetti cannot fabricate hydrophobic core burial.
    let mut prev_rho = -1.0_f32;
    let mut prev_epi = -1.0_f32;
    for plddt in [0u8, 35, 50, 70, 90, 100] {
        let s = SiteFusionReliability {
            hse_up: 8,
            confidence: SiteStructuralConfidence::PredictedPlddt(plddt),
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::NONE,
            patch_conservation: OptionalUnitQ8::NONE,
        };
        let rho = s.rsalor_msa_scale(deep_msa, 0.0);
        let epi = s.epi_fold_confidence();
        assert!(rho > prev_rho && epi > prev_epi);
        prev_rho = rho;
        prev_epi = epi;
    }
    let af_spaghetti = SiteFusionReliability {
        hse_up: 6,
        confidence: SiteStructuralConfidence::PredictedPlddt(35),
        ..SiteFusionReliability::NEUTRAL
    };
    let exp_buried = SiteFusionReliability {
        hse_up: 6,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        ..SiteFusionReliability::NEUTRAL
    };
    assert!(
        af_spaghetti.rsalor_msa_scale(deep_msa, 0.0) < 0.30
            && exp_buried.rsalor_msa_scale(deep_msa, 0.0) > 0.70
    );
    assert_eq!(exp_buried.epi_fold_confidence(), 1.0);

    // 3. Unannotated PredictedPlddt(255) sentinel fails closed to 1.0 on both rsalor and epi_fold_conf.
    let sentinel = SiteFusionReliability {
        confidence: SiteStructuralConfidence::PredictedPlddt(255),
        ..exp_buried
    };
    assert_eq!(sentinel.rsalor_msa_scale(deep_msa, 0.0), 1.0);
    assert_eq!(sentinel.epi_fold_confidence(), 1.0);
    assert_eq!(sentinel.confidence.confidence_factor(), 0.0);

    // 4. Dimensional consistency of MpnnEnsembleScale::compute_from_input on PredictedPlddt:
    //    lowering pLDDT on an epistatic-heavy table scales sigma_msa down proportionally with epi_fold_conf.
    let fx = build_a3_parity_fixture(12);
    let rel_high: Vec<SiteFusionReliability> = (0..12)
        .map(|_| SiteFusionReliability {
            hse_up: 10,
            confidence: SiteStructuralConfidence::PredictedPlddt(95),
            ..SiteFusionReliability::NEUTRAL
        })
        .collect();
    let rel_mid: Vec<SiteFusionReliability> = (0..12)
        .map(|_| SiteFusionReliability {
            hse_up: 10,
            confidence: SiteStructuralConfidence::PredictedPlddt(70),
            ..SiteFusionReliability::NEUTRAL
        })
        .collect();
    let sc_high = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &fx.table,
        ref_residues: &fx.centroid,
        ref_to_col: &fx.mapping,
        ref_to_mpnn_atom: &fx.mapping,
        mpnn_ddg_nats: &fx.mpnn,
        atom_reliability: Some(&rel_high),
    })
    .expect("high plddt scale");
    let sc_mid = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &fx.table,
        ref_residues: &fx.centroid,
        ref_to_col: &fx.mapping,
        ref_to_mpnn_atom: &fx.mapping,
        mpnn_ddg_nats: &fx.mpnn,
        atom_reliability: Some(&rel_mid),
    })
    .expect("mid plddt scale");
    assert!(sc_mid.sigma_msa.is_finite() && sc_high.sigma_msa.is_finite());
    assert!(
        sc_mid.sigma_msa < sc_high.sigma_msa,
        "Lower pLDDT must reduce calibrated sigma_msa via epi_fold_conf + beta_rsalor: mid={} high={}",
        sc_mid.sigma_msa,
        sc_high.sigma_msa
    );
}

#[test]
fn ki08_contact3d_gated_zeros_unmodeled_col_epistasis_preserves_folded_partial_and_apc() {
    let fx = build_a3_parity_fixture(12);
    let mut base_table = fx.table.clone();
    base_table.fitness_model = EpistaticFitnessModel::GemmeTraceAndMinDist;
    for (c, &wt) in base_table.centroid_residues.iter().enumerate() {
        for a in 0..20 {
            if a != wt.as_usize() {
                base_table.dms_delta_e_epistatic[c][a] = -2.4;
                base_table.dms_delta_e[c][a] = -1.2 + -2.4;
            }
        }
    }
    let w_epi_apc = estimate_table_gemme_w_epi(&base_table);
    assert!(w_epi_apc > 0.1);

    // 1. ApcBackgroundCorrected (no 3D structure): all columns keep raw epistasis untouched.
    assert!(!base_table.is_col_epistasis_contact3d_gated_out(0));
    let (ind_apc, epi_apc) = base_table.site_delta_e_parts(0, Residue::W);
    assert!((ind_apc - (-1.2)).abs() < 1e-6 && (epi_apc - (-2.4)).abs() < 1e-6);

    // 2. Majority-covered (>= 50%) Contact3dGated: cols 4..12 modeled & contacting (8/12 = 66.7%),
    //    cols 0..4 unmodeled IDR (None coords -> degree 0).
    let mut coords_maj: Vec<Option<[f32; 3]>> = vec![None; 12];
    for (i, slot) in coords_maj.iter_mut().enumerate().skip(4) {
        *slot = Some([((i - 4) as f32) * 1.5, 0.0, 0.0]);
    }
    let csr_maj = HoistedColumn3dContacts::from_ca_coords(&coords_maj, 12.0);
    assert!(!csr_maj.has_contacts(0));
    assert!(csr_maj.has_contacts(4));
    assert_eq!(csr_maj.count_contacting_cols(12), 8);

    let gated_maj = base_table.clone().with_contacts_3d(Some(csr_maj.clone()));
    assert!(gated_maj.is_col_epistasis_contact3d_gated_out(0));
    assert!(!gated_maj.is_col_epistasis_contact3d_gated_out(4));
    let (ind_idr, epi_idr) = gated_maj.site_delta_e_parts(0, Residue::W);
    assert!(
        (ind_idr - (-1.2)).abs() < 1e-6,
        "indep must not be artificially renormalized: {ind_idr}"
    );
    assert_eq!(
        epi_idr, 0.0,
        "unmodeled IDR col must emit 0.0 epi under majority Contact3dGated"
    );
    let (ind_fold, epi_fold) = gated_maj.site_delta_e_parts(4, Residue::W);
    assert!((ind_fold - (-1.2)).abs() < 1e-6 && (epi_fold - (-2.4)).abs() < 1e-6);

    // CRIT-06 global w_epi recovery is 0.0 ULP invariant to 3D contact coverage.
    assert_eq!(
        estimate_table_gemme_w_epi(&gated_maj).to_bits(),
        w_epi_apc.to_bits()
    );

    // Rescue landscape aligns with site_delta_e_parts on gated-out columns.
    let rescue =
        gated_maj.evaluate_all_column_epistasis_for_construct(&gated_maj.centroid_residues);
    assert!((rescue[0][Residue::W.as_usize()] - (-1.2)).abs() < 1e-5);
    assert!((rescue[4][Residue::W.as_usize()] - (-3.6)).abs() < 1e-5);

    // PVEP v7 round-trip preserves derived majority-covered state bit-identically.
    let wire = gated_maj.encode_wire_bytes();
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("decode PVEP v7");
    assert_eq!(decoded, gated_maj);
    assert!(decoded.is_col_epistasis_contact3d_gated_out(0));
    assert!(!decoded.is_col_epistasis_contact3d_gated_out(4));

    // Direct-mutation + clear_apc_background / ensure_apc_background_computed protocol
    // (VaultService::apply_3d_contact_gating_or_fallback) synchronizes identically to with_contacts_3d.
    let mut direct_mut = base_table.clone();
    direct_mut.gating_mode = EpistasisGatingMode::Contact3dGated;
    direct_mut.contacts_3d = Some(csr_maj);
    direct_mut.clear_apc_background();
    assert!(direct_mut.is_col_epistasis_contact3d_gated_out(0));
    direct_mut.ensure_apc_background_computed();
    assert!(direct_mut.is_col_epistasis_contact3d_gated_out(0));
    assert!(!direct_mut.is_col_epistasis_contact3d_gated_out(4));

    // 3. Minority (< 50%) partial-PDB fragment (5 coords -> 4 contacting cols at sep>=3, 4/12 = 33.3%):
    //    uncrystallized folded domains stay ungated!
    let mut coords_min: Vec<Option<[f32; 3]>> = vec![None; 12];
    for (i, slot) in coords_min.iter_mut().enumerate().take(5) {
        *slot = Some([(i as f32) * 1.5, 0.0, 0.0]);
    }
    let csr_min = HoistedColumn3dContacts::from_ca_coords(&coords_min, 12.0);
    assert_eq!(csr_min.count_contacting_cols(12), 4);
    let gated_min = base_table.clone().with_contacts_3d(Some(csr_min));
    assert!(!gated_min.is_col_epistasis_contact3d_gated_out(8));
    assert_eq!(
        gated_min.site_delta_e_parts(8, Residue::W),
        base_table.site_delta_e_parts(8, Residue::W)
    );

    // 4. Degenerate c_len == 0 fails closed to contact_3d_majority_covered == false.
    let empty_table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: Vec::new(),
        sampled_rows: 0,
        effective_neff: 0.0,
        col_residue_masks: Vec::new(),
        dms_delta_e: Vec::new(),
        ultraconserved_flags: Vec::new(),
        dominant_residues: Vec::new(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(1).expect("cid"),
            evaluated_seqs: 0,
            active_columns: 0,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    });
    assert!(!empty_table.is_col_epistasis_contact3d_gated_out(0));
}

fn assert_ki08_five_way_parity_site(
    table: &HoistedClusterEpistasisTable,
    fx: &A3ParityFixture,
    batch_ctx: BatchMpnnContext<'_>,
    parent_wt: &[Residue],
    label: &str,
    pos0: usize,
) {
    let col_to_atom = batch_ctx.col_to_mpnn_atom;
    let scale = batch_ctx.scale;
    let wt_ctx = table.prepare_wt_epistasis_context(parent_wt);
    let alt = Residue::W;
    let pos1 = u16::try_from(pos0 + 1).expect("pos1");
    let mut cand = parent_wt.to_vec();
    cand[pos0] = alt;
    let (mi, me) = table.site_delta_e_parts(pos0, alt);
    let (wi, we) = table.site_delta_e_parts(pos0, parent_wt[pos0]);
    let ddg_opt = col_to_atom[pos0]
        .map(|a| fx.mpnn[a][alt.as_usize()] - fx.mpnn[a][parent_wt[pos0].as_usize()]);
    let rel_opt = col_to_atom[pos0].map(|a| fx.rel[a]);
    let (c_i, c_e) = scale.combine_single_site(
        mi - wi,
        me - we,
        ddg_opt,
        rel_opt,
        table.column_conservation(pos0),
    );
    let expected = c_i + c_e;

    let (wt_i, wt_e, _) = scale.combine_wt_delta_mutations(
        &WtDeltaMpnnInput {
            table,
            wt_ctx: &wt_ctx,
            wt_residues: parent_wt,
            ref_to_mpnn_atom: col_to_atom,
            mpnn_ddg_nats: &fx.mpnn,
            atom_reliability: Some(&fx.rel),
        },
        &[(pos0, alt)],
    );
    let msa_sum = table.evaluate_construct_relative_to_parent_glocal(&cand, parent_wt);
    let fit_ens = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
        table,
        scale,
        msa_summary: &msa_sum,
        query_residues: &cand,
        ref_residues: parent_wt,
        ref_to_col: &fx.mapping,
        ref_to_mpnn_atom: col_to_atom,
        mpnn_ddg_nats: &fx.mpnn,
        atom_reliability: Some(&fx.rel),
        site_safety: EpistasisSiteSafetyContext::default(),
    });
    let batch_res = table
        .evaluate_construct_batch_with_options(
            &[
                parent_wt.iter().map(|r| r.to_char()).collect(),
                cand.iter().map(|r| r.to_char()).collect(),
            ],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(parent_wt),
                mpnn_context: Some(batch_ctx),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch");
    let wt_row = batch_res
        .entries
        .iter()
        .find(|e| e.construct_idx == 0)
        .expect("wt");
    let cand_row = batch_res
        .entries
        .iter()
        .find(|e| e.construct_idx == 1)
        .expect("cand");
    assert_eq!(
        wt_row.composite_score,
        Some(0.0),
        "[{label}] WT must score 0.0"
    );
    assert_eq!(wt_row.delta_e_epistatic, Some(0.0));
    if col_to_atom[pos0].is_none() {
        assert_eq!(cand_row.delta_e_epistatic, Some(0.0));
        assert_eq!(cand_row.mpnn_3d_delta_e, None);
    }

    let dms_score = raw_dms_single_w_score(table, parent_wt, pos1, batch_ctx);
    for (surf, got) in [
        ("wt_delta", wt_i + wt_e),
        ("construct", fit_ens.delta_e_total),
        ("batch", cand_row.composite_score.expect("comp")),
        ("dms", dms_score),
    ] {
        assert!(
            (got - expected).abs() < 1e-4,
            "[{label} pos={pos0} {surf}] got={got} expected={expected}"
        );
    }
}

fn raw_dms_single_w_score(
    table: &HoistedClusterEpistasisTable,
    parent_wt: &[Residue],
    pos1: u16,
    batch_ctx: BatchMpnnContext<'_>,
) -> f32 {
    table
        .sweep_window_single_mutants_unfiltered(
            Some(parent_wt),
            pos1,
            pos1,
            WindowedDmsScanOptions {
                mpnn_context: Some(batch_ctx),
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("dms raw")
        .iter()
        .find(|e| e.mut_aa == 'W')
        .expect("W dms")
        .composite_score
}

#[test]
fn ki08_five_way_ssot_parity_with_unmodeled_idr_and_wt_ne_centroid() {
    let fx = build_a3_parity_fixture(12);
    let mut table = fx.table.clone();
    table.fitness_model = EpistaticFitnessModel::GemmeTraceAndMinDist;
    for (c, &wt) in table.centroid_residues.iter().enumerate() {
        for a in 0..20 {
            if a != wt.as_usize() {
                let indep = -0.6 - 0.15 * ((a % 7) as f32) - 0.05 * (c as f32);
                let epi = -1.2 - 0.12 * ((a % 5) as f32);
                table.dms_delta_e_epistatic[c][a] = epi;
                table.dms_delta_e[c][a] = indep + epi;
            }
        }
    }
    let mut coords: Vec<Option<[f32; 3]>> = vec![None; 12];
    for (i, slot) in coords.iter_mut().enumerate().skip(4) {
        *slot = Some([((i - 4) as f32) * 1.5, 0.0, 0.0]);
    }
    let table =
        table.with_contacts_3d(Some(HoistedColumn3dContacts::from_ca_coords(&coords, 12.0)));
    let col_to_atom: Vec<Option<usize>> = (0..12).map(|c| (c >= 4).then_some(c)).collect();
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &fx.centroid,
        ref_to_col: &fx.mapping,
        ref_to_mpnn_atom: &col_to_atom,
        mpnn_ddg_nats: &fx.mpnn,
        atom_reliability: Some(&fx.rel),
    })
    .expect("valid mixed scale");
    let batch_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &col_to_atom,
        ref_to_mpnn_atom: Some(&col_to_atom),
        ddg_log_odds: &fx.mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };

    let mut wt_ne = fx.centroid.clone();
    wt_ne[1] = Residue::V;
    wt_ne[7] = Residue::D;
    for (label, parent_wt) in [("wt_eq", fx.centroid.clone()), ("wt_ne", wt_ne)] {
        for pos0 in [1usize, 6usize] {
            assert_ki08_five_way_parity_site(&table, &fx, batch_ctx, &parent_wt, label, pos0);
        }
    }
    let _ = (&table, &fx.centroid, batch_ctx);
}

#[test]
fn audit_ki14_serde_wire_strings_match_as_str() {
    for (variant, expected) in [
        (MutationalEffectClass::Destabilizing3d, "destabilizing_3d"),
        (
            MutationalEffectClass::EvolutionarilyIntolerant,
            "evolutionarily_intolerant",
        ),
        (MutationalEffectClass::NearlyNeutral, "nearly_neutral"),
        (MutationalEffectClass::Beneficial, "beneficial"),
    ] {
        assert_eq!(variant.as_str(), expected);
        let serialized = serde_json::to_string(&variant).expect("serialize");
        assert_eq!(serialized, format!("\"{expected}\""));
        let decoded: MutationalEffectClass =
            serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(decoded, variant);
    }
}

#[test]
fn audit_ki14_pure_3d_overhang_mutation_classifies_destabilizing_3d_across_single_and_batch() {
    let fx = build_a3_parity_fixture(10);
    let mut parent = fx.centroid.clone();
    parent.extend([Residue::L, Residue::I]);
    let mut query = parent.clone();
    query[10] = Residue::D; // Mutate strictly in 3D overhang outside 10-col MSA domain.

    let mut mpnn = fx.mpnn.clone();
    let mut overhang_row = [0.0f32; 20];
    overhang_row[Residue::D.as_usize()] = -0.8; // >= -1.0 raw nats, but alpha * -0.8 < -1.0 bits.
    mpnn.extend([overhang_row, [0.0f32; 20]]);

    let mut rel = fx.rel.clone();
    rel.extend([
        SiteFusionReliability::NEUTRAL,
        SiteFusionReliability::NEUTRAL,
    ]);
    let mut ref_to_col: Vec<Option<usize>> = (0..10).map(Some).collect();
    ref_to_col.extend([None, None]);
    let ref_to_mpnn_atom: Vec<Option<usize>> = (0..12).map(Some).collect();
    let mut scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &fx.table,
        ref_residues: &parent,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_mpnn_atom,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
    })
    .expect("valid scale");
    scale.alpha = 2.5;

    // 1. Single-construct path (`apply_msa_plus_mpnn_to_construct_fitness`)
    let msa_wt = ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: None,
        reference_pct_id: 100.0,
        mpnn_3d_delta_e: None,
        fitness_source: Some(FitnessSource::MsaOnly),
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    };
    let single = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
        table: &fx.table,
        scale,
        msa_summary: &msa_wt,
        query_residues: &query,
        ref_residues: &parent,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_mpnn_atom,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
        site_safety: EpistasisSiteSafetyContext::default(),
    });
    assert_eq!(single.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    assert!(single.delta_e_total < -1.0);
    assert!(
        single
            .mpnn_3d_delta_e
            .is_some_and(|m| (-1.0..0.0).contains(&m))
    );
    assert_eq!(
        single.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );

    // 2. Parent-anchored batch leaderboard path (`evaluate_construct_batch_with_options`)
    let col_to_mpnn_atom: Vec<Option<usize>> = (0..10).map(Some).collect();
    let batch_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &col_to_mpnn_atom,
        ref_to_mpnn_atom: Some(&ref_to_mpnn_atom),
        ddg_log_odds: &mpnn,
        atom_reliability: Some(&rel),
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let constructs: Vec<String> = vec![
        parent.iter().map(|r| r.to_char()).collect(),
        query.iter().map(|r| r.to_char()).collect(),
    ];
    let batch = fx
        .table
        .evaluate_construct_batch_with_options(
            &constructs,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                mpnn_context: Some(batch_ctx),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch");
    let entry = batch
        .entries
        .iter()
        .find(|e| e.construct_idx == 1)
        .expect("L11D");
    assert_eq!((entry.msa_delta_e, entry.delta_e_epistatic), (None, None));
    assert!(entry.composite_score.is_some_and(|s| s < -1.0));
    assert_eq!(
        entry.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
}

struct Nit1Fixture {
    wt: Vec<Residue>,
    table: HoistedClusterEpistasisTable,
    col_to_mpnn_atom: Vec<Option<usize>>,
    mpnn: Vec<[f32; 20]>,
    rel: Vec<SiteFusionReliability>,
    scale: MpnnEnsembleScale,
    alts: [Residue; 4],
}

fn build_nit1_idr_low_plddt_fixture() -> Nit1Fixture {
    let fx = build_a3_parity_fixture(12);
    let wt = fx.centroid.clone();
    let mut table = fx.table.clone();
    table.fitness_model = EpistaticFitnessModel::GemmeTraceAndMinDist;
    for (c, &w) in table.centroid_residues.iter().enumerate() {
        for a in 0..20 {
            if a != w.as_usize() {
                let indep = -0.5 - 0.12 * ((a % 5) as f32);
                let epi = -1.4 - 0.10 * ((c % 4) as f32);
                table.dms_delta_e_epistatic[c][a] = epi;
                table.dms_delta_e[c][a] = indep + epi;
            }
        }
    }
    let pick = |w: Residue, a: Residue, b: Residue| if w == a { b } else { a };
    // Use internal columns (2 = unmodeled IDR, 3 = mapped low-pLDDT, 5 & 6 = folded 3D core)
    // so terminal alignment never clips a mutated N-terminal residue.
    let alts = [
        pick(wt[2], Residue::R, Residue::K),
        pick(wt[3], Residue::D, Residue::E),
        pick(wt[5], Residue::H, Residue::W),
        pick(wt[6], Residue::E, Residue::Q),
    ];
    let col_to_mpnn_atom: Vec<Option<usize>> = (0..12)
        .map(|c| match c.cmp(&2) {
            core::cmp::Ordering::Equal => None,
            core::cmp::Ordering::Less => Some(c),
            core::cmp::Ordering::Greater => Some(c - 1),
        })
        .collect();
    let ref_to_col: Vec<Option<usize>> = (0..12).map(Some).collect();
    let mut mpnn = vec![[0.0_f32; 20]; 11];
    mpnn[2][alts[1].as_usize()] = -0.30; // col 3 -> atom 2 (low pLDDT)
    mpnn[4][alts[2].as_usize()] = -2.20; // col 5 -> atom 4 (folded core)
    mpnn[5][alts[3].as_usize()] = -1.60; // col 6 -> atom 5 (folded core)
    let mut rel = vec![SiteFusionReliability::NEUTRAL; 11];
    // Mapped 3D atom at the pLDDT=0 zero-fold-confidence boundary (`epi_fold_conf == 0.0`,
    // `msa_eff_epi() == 0.0`) exercises the mapped zero-gated `effective_msa_epi == 0.0` branch.
    rel[2] = SiteFusionReliability::UNMODELED_DISORDERED;
    let mut scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: &table,
        ref_residues: &wt,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &col_to_mpnn_atom,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&rel),
    })
    .expect("scale");
    scale.alpha = 2.0;
    Nit1Fixture {
        wt,
        table,
        col_to_mpnn_atom,
        mpnn,
        rel,
        scale,
        alts,
    }
}

#[test]
fn nit1_batch_and_dms_idr_and_low_plddt_epistatic_zero_and_fused_primary_edit_parity() {
    let fx = build_nit1_idr_low_plddt_fixture();
    let [alt0, alt1, alt2, alt3] = fx.alts;
    let batch_ctx = BatchMpnnContext {
        scale: fx.scale,
        col_to_mpnn_atom: &fx.col_to_mpnn_atom,
        ref_to_mpnn_atom: Some(&fx.col_to_mpnn_atom),
        ddg_log_odds: &fx.mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let mutate = |subs: &[(usize, Residue)]| -> String {
        let mut s = fx.wt.clone();
        for &(i, r) in subs {
            s[i] = r;
        }
        s.iter().map(|r| r.to_char()).collect()
    };
    let constructs = vec![
        format!("wt:{}", mutate(&[])),
        format!("idr_mut:{}", mutate(&[(2, alt0)])),
        format!("low_plddt_mut:{}", mutate(&[(3, alt1)])),
        format!("core_mut:{}", mutate(&[(5, alt2)])),
        format!("core_double:{}", mutate(&[(5, alt2), (6, alt3)])),
        format!("idr_plus_core:{}", mutate(&[(2, alt0), (5, alt2)])),
    ];
    let batch = fx
        .table
        .evaluate_construct_batch_with_options(
            &constructs,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&fx.wt),
                mpnn_context: Some(batch_ctx),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch");
    let by = |lbl: &str| {
        batch
            .entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    let parse_defect = |td: &str| -> f32 {
        td.split('(')
            .nth(1)
            .expect("paren")
            .trim_end_matches(')')
            .parse::<f32>()
            .expect("f32")
    };

    let e_idr = by("idr_mut");
    let idr_comp = e_idr.composite_score.expect("idr comp");
    assert_eq!(e_idr.delta_e_epistatic, Some(0.0));
    assert!((parse_defect(e_idr.primary_edit.as_deref().expect("pe")) - idr_comp).abs() < 0.015);

    let e_low = by("low_plddt_mut");
    let low_comp = e_low.composite_score.expect("low comp");
    assert_eq!(e_low.delta_e_epistatic, Some(0.0));
    assert!((parse_defect(e_low.primary_edit.as_deref().expect("pe")) - low_comp).abs() < 0.015);

    let e_core = by("core_mut");
    let core_comp = e_core.composite_score.expect("core comp");
    assert!((parse_defect(e_core.primary_edit.as_deref().expect("pe")) - core_comp).abs() < 0.015);

    assert!(
        by("core_double")
            .delta_e_epistatic
            .is_some_and(|e| e.abs() > 1e-4)
    );
    let expected_core_code = format!("{}6{}", fx.wt[5].to_char(), alt2.to_char());
    assert!(
        by("idr_plus_core")
            .primary_edit
            .as_deref()
            .is_some_and(|pe| pe.starts_with(&expected_core_code))
    );

    let dms_raw = fx
        .table
        .sweep_window_single_mutants_unfiltered(
            Some(&fx.wt),
            3,
            7,
            WindowedDmsScanOptions {
                mpnn_context: Some(batch_ctx),
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("dms raw");
    let dms_idr = dms_raw
        .iter()
        .find(|e| e.mutation_code == format!("{}3{}", fx.wt[2].to_char(), alt0.to_char()))
        .expect("dms idr");
    assert_eq!(dms_idr.delta_e_epistatic, Some(0.0));
    assert!((dms_idr.composite_score - idr_comp).abs() < 1e-4);
    let dms_low = dms_raw
        .iter()
        .find(|e| e.mutation_code == format!("{}4{}", fx.wt[3].to_char(), alt1.to_char()))
        .expect("dms low");
    assert_eq!(dms_low.delta_e_epistatic, Some(0.0));
    assert!((dms_low.composite_score - low_comp).abs() < 1e-4);
}

fn batch_entry_by_label<'a>(
    res: &'a crate::epistasis::BatchEvalResult,
    lbl: &str,
) -> &'a ConstructBatchRankEntry {
    res.entries
        .iter()
        .find(|e| e.construct_label == lbl)
        .expect(lbl)
}

fn assert_tem1_c75a_disulfide_guardrail(
    without_track: &crate::epistasis::BatchEvalResult,
    with_track: &crate::epistasis::BatchEvalResult,
) {
    for lbl in ["WT", "SAFE_REV"] {
        assert_eq!(
            batch_entry_by_label(without_track, lbl)
                .composite_score
                .map(f32::to_bits),
            batch_entry_by_label(with_track, lbl)
                .composite_score
                .map(f32::to_bits),
            "site_track disulfide flag must cause ZERO composite_score drift on non-disulfide {lbl}"
        );
    }
    let c75a_raw = batch_entry_by_label(without_track, "C75A_like")
        .composite_score
        .expect("raw score");
    assert!(c75a_raw > 0.5);
    let c75a = batch_entry_by_label(with_track, "C75A_like");
    let expected_penalized = super::types::apply_3d_disulfide_break_penalty(c75a_raw);
    assert!(
        c75a.composite_score
            .is_some_and(|s| (s - expected_penalized).abs() < 1e-5
                && s <= super::types::DISULFIDE_BREAK_MAX_COMPOSITE_BITS),
        "disulfide-breaking C75A_like must fold Pace/Betz penalty into composite_score: {c75a:?}"
    );
    assert!(
        c75a.primary_edit
            .as_deref()
            .is_some_and(|pe| pe.contains("SS-break")),
        "C75A_like primary_edit must report SS-break: {:?}",
        c75a.primary_edit
    );
    assert!(
        c75a.mpnn_3d_delta_e
            .is_some_and(|m| (m - (-1.075)).abs() < 1e-4)
    );
    assert!(c75a.breaks_3d_disulfide);
    assert_eq!(
        c75a.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    assert_eq!(
        batch_entry_by_label(without_track, "C75A_like").effect_class,
        Some(MutationalEffectClass::DiscordantMsa3d)
    );
    let ordered: Vec<&str> = with_track
        .entries
        .iter()
        .map(|e| e.construct_label.as_str())
        .collect();
    assert_eq!(ordered, vec!["SAFE_REV", "WT", "C75A_like"]);
    for pair in with_track.entries.windows(2) {
        assert!(
            pair[0].composite_score.expect("a") >= pair[1].composite_score.expect("b"),
            "leaderboard must be strictly monotonic in composite_score DESC"
        );
    }
}

#[test]
fn issue_2_1_evaluate_construct_batch_tem1_c75a_disulfide_and_mpnn_guardrail() {
    use crate::epistasis::site_context::{PerResidue3dSiteTrack, Site1dFlags};

    let mut fx = build_a3_parity_fixture(12);
    let (consensus4, consensus8) = (fx.centroid[4], fx.centroid[8]);
    let mut parent = fx.centroid.clone();
    parent[4] = if consensus4 == Residue::C {
        Residue::W
    } else {
        Residue::C
    };
    parent[8] = if consensus8 == Residue::Q {
        Residue::E
    } else {
        Residue::Q
    };
    fx.table.dms_delta_e[4][parent[4].as_usize()] = -2.0;
    fx.table.dms_delta_e_epistatic[4][parent[4].as_usize()] = 0.0;
    fx.table.dms_delta_e[8][parent[8].as_usize()] = -1.5;
    fx.table.dms_delta_e_epistatic[8][parent[8].as_usize()] = 0.0;

    let mut mpnn = fx.mpnn.clone();
    mpnn[4][parent[4].as_usize()] = 0.0;
    mpnn[4][consensus4.as_usize()] = -1.075;
    mpnn[8][parent[8].as_usize()] = 0.0;
    mpnn[8][consensus8.as_usize()] = 0.25;

    let mut scale = fx.scale;
    scale.alpha = 0.25;
    let batch_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &fx.mapping,
        ref_to_mpnn_atom: Some(&fx.mapping),
        ddg_log_odds: &mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let mut site_track = PerResidue3dSiteTrack::empty(parent.len());
    site_track.entries[4].flags.set(Site1dFlags::DISULFIDE);

    let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();
    let mut c75a_seq = parent.clone();
    c75a_seq[4] = consensus4;
    let mut safe_seq = parent.clone();
    safe_seq[8] = consensus8;
    let batch = vec![
        format!("WT:{}", to_s(&parent)),
        format!("C75A_like:{}", to_s(&c75a_seq)),
        format!("SAFE_REV:{}", to_s(&safe_seq)),
    ];

    let run = |track: Option<&PerResidue3dSiteTrack>| {
        fx.table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                    mpnn_context: Some(batch_ctx),
                    site_track: track,
                    ..BatchEvalOptions::default()
                },
            )
            .expect("batch")
    };
    assert_tem1_c75a_disulfide_guardrail(&run(None), &run(Some(&site_track)));
}

#[test]
fn wave4b_req1_template_mismatch_abstains_mode1_batch() {
    let fx = build_a3_parity_fixture(12);
    let parent = fx.centroid.clone();
    let mut mpnn = fx.mpnn.clone();
    // Site 3 (pos 4): WT-matched neutral site (exact 0.0 ddg for M->A) must emit Some(0.0), None status.
    // Site 5 (pos 6): template-mismatched site with non-zero raw tensor must abstain cleanly without zeroing.
    let wt3 = parent[3].as_usize();
    let alt3 = if parent[3] == Residue::A {
        Residue::V
    } else {
        Residue::A
    };
    mpnn[3][alt3.as_usize()] = mpnn[3][wt3];
    let alt5 = if parent[5] == Residue::L {
        Residue::I
    } else {
        Residue::L
    };
    mpnn[5][alt5.as_usize()] = mpnn[5][parent[5].as_usize()] - 4.5;
    let alt7 = if parent[7] == Residue::K {
        Residue::R
    } else {
        Residue::K
    };
    mpnn[7][alt7.as_usize()] = mpnn[7][parent[7].as_usize()] - 1.2;

    let mut mismatch_mask = vec![false; 12];
    mismatch_mask[5] = true;
    let safety = EpistasisSiteSafetyContext {
        template_mismatch_mpnn_atom_mask: Some(&mismatch_mask),
        ..EpistasisSiteSafetyContext::default()
    };
    let batch_ctx = BatchMpnnContext {
        scale: fx.scale,
        col_to_mpnn_atom: &fx.mapping,
        ref_to_mpnn_atom: Some(&fx.mapping),
        ddg_log_odds: &mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: Some("ProteinMPNN"),
        site_safety: safety,
    };

    let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();
    let mut mut_neutral = parent.clone();
    mut_neutral[3] = alt3;
    let mut mut_mismatch = parent.clone();
    mut_mismatch[5] = alt5;
    let mut mut_double = parent.clone();
    mut_double[5] = alt5;
    mut_double[7] = alt7;

    let batch = vec![
        format!("WT:{}", to_s(&parent)),
        format!("NEUTRAL:{}", to_s(&mut_neutral)),
        format!("MISMATCH:{}", to_s(&mut_mismatch)),
        format!("DOUBLE:{}", to_s(&mut_double)),
    ];
    let res = fx
        .table
        .evaluate_construct_batch_with_options(
            &batch,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                mpnn_context: Some(batch_ctx),
                ..BatchEvalOptions::default()
            },
        )
        .expect("mode1 batch");
    let find = |lbl: &str| {
        res.entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    let wt_e = find("WT");
    assert_eq!(wt_e.mpnn_3d_delta_e, Some(0.0));
    assert_eq!(wt_e.mpnn_3d_status, None);

    let neutral_e = find("NEUTRAL");
    assert_eq!(neutral_e.mpnn_3d_delta_e, Some(0.0));
    assert_eq!(neutral_e.mpnn_3d_status, None);

    let mismatch_e = find("MISMATCH");
    assert_eq!(mismatch_e.status, BatchVariantStatus::Scored);
    assert_eq!(mismatch_e.mpnn_3d_delta_e, None);
    assert_eq!(
        mismatch_e.mpnn_3d_status,
        Some(BatchMpnn3dStatus::TemplateMismatchAbstained)
    );
    assert!(mismatch_e.unmodeled_3d_sites.is_empty());
    assert!(mismatch_e.msa_delta_e.is_some());
    assert_ne!(
        mismatch_e.effect_class,
        Some(MutationalEffectClass::Unmodeled3d)
    );

    let double_e = find("DOUBLE");
    assert!(
        double_e
            .mpnn_3d_delta_e
            .is_some_and(|v| (v - (-1.2)).abs() < 1e-4),
        "double mutant must report only WT-matched site 7 ddg (-1.2), got {:?}",
        double_e.mpnn_3d_delta_e
    );
    assert_eq!(
        double_e.mpnn_3d_status,
        Some(BatchMpnn3dStatus::TemplateMismatchAbstained)
    );
    assert!(double_e.unmodeled_3d_sites.is_empty());
}

#[test]
fn wave4b_req1_template_mismatch_abstains_mode1_single_and_dms() {
    let fx = build_a3_parity_fixture(12);
    let parent = fx.centroid.clone();
    let mut mpnn = fx.mpnn.clone();
    mpnn[5] = [4.5f32; 20];
    let mut mismatch_mask = vec![false; 12];
    mismatch_mask[5] = true;
    let safety = EpistasisSiteSafetyContext {
        template_mismatch_mpnn_atom_mask: Some(&mismatch_mask),
        ..EpistasisSiteSafetyContext::default()
    };
    let mut mut_mismatch = parent.clone();
    mut_mismatch[5] = if parent[5] == Residue::L {
        Residue::I
    } else {
        Residue::L
    };
    // Mode-1 single-construct: all-mismatched mutation emits mpnn_3d_delta_e: None while preserving MSA.
    let msa_single = fx
        .table
        .evaluate_construct_relative_to_parent_glocal(&mut_mismatch, &parent);
    let fused_single = apply_msa_plus_mpnn_to_construct_fitness(&MsaMpnnConstructInput {
        table: &fx.table,
        scale: fx.scale,
        msa_summary: &msa_single,
        query_residues: &mut_mismatch,
        ref_residues: &parent,
        ref_to_col: &fx.mapping,
        ref_to_mpnn_atom: &fx.mapping,
        mpnn_ddg_nats: &mpnn,
        atom_reliability: Some(&fx.rel),
        site_safety: safety,
    });
    assert_eq!(fused_single.mpnn_3d_delta_e, None);
    assert!((fused_single.delta_e_total - msa_single.delta_e_total).abs() < 1e-5);
    let batch_ctx = BatchMpnnContext {
        scale: fx.scale,
        col_to_mpnn_atom: &fx.mapping,
        ref_to_mpnn_atom: Some(&fx.mapping),
        ddg_log_odds: &mpnn,
        atom_reliability: Some(&fx.rel),
        model_label: Some("test_mpnn"),
        site_safety: safety,
    };

    // Mode-1 DMS on mismatched site 6 (1-based): keeps MSA, emits mpnn_3d_delta_e: None (zero silent 0.0).
    let dms_singles = fx
        .table
        .sweep_window_single_mutants_unfiltered(
            Some(&parent),
            6,
            6,
            WindowedDmsScanOptions {
                mpnn_context: Some(batch_ctx),
                ..WindowedDmsScanOptions::default()
            },
        )
        .expect("mode1 dms");
    assert_eq!(dms_singles.len(), 19);
    assert!(dms_singles.iter().all(|s| s.mpnn_3d_delta_e.is_none()));
}

#[test]
fn wave4b_req1_template_mismatch_abstains_mode2_batch_single_and_dms() {
    let fx = build_a3_parity_fixture(12);
    let parent = fx.centroid.clone();
    let mut mismatch_mask = vec![false; 12];
    mismatch_mask[5] = true;
    let safety = EpistasisSiteSafetyContext {
        template_mismatch_mpnn_atom_mask: Some(&mismatch_mask),
        ..EpistasisSiteSafetyContext::default()
    };
    let alt5 = if parent[5] == Residue::L {
        Residue::I
    } else {
        Residue::L
    };
    let mut mut_mismatch = parent.clone();
    mut_mismatch[5] = alt5;
    let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();

    // Mode-2 single-construct: all-mismatched mutation abstains cleanly (no silent 0.0 / NearlyNeutral).
    let single = evaluate_mpnn_3d_only_construct_with_options(
        &mut_mismatch,
        &parent,
        &fx.mapping,
        &fx.mpnn,
        Mpnn3dOnlyOptions {
            site_safety: safety,
            ..Mpnn3dOnlyOptions::default()
        },
        None,
    );
    assert_eq!(single.summary.mutated_positions, 1);
    assert_eq!(single.summary.mpnn_3d_delta_e, None);
    assert_eq!(single.summary.effect_class, None);
    assert_eq!(
        single.summary.unscored_out_of_domain_positions,
        vec![ConstructPos1::new(6).expect("pos6")]
    );

    // Mode-2 batch: all-mismatched mutation emits UnscoredOutsideCoverage + TemplateMismatchAbstained.
    let batch = vec![
        format!("WT:{}", to_s(&parent)),
        format!("MISMATCH:{}", to_s(&mut_mismatch)),
    ];
    let lb = evaluate_mpnn_3d_only_batch_with_3d_options(
        &parent,
        &fx.mapping,
        &fx.mpnn,
        &batch,
        Mpnn3dOnlyOptions {
            site_safety: safety,
            ..Mpnn3dOnlyOptions::default()
        },
    )
    .expect("mode2 batch");
    let mis = lb
        .entries
        .iter()
        .find(|e| e.construct_label == "MISMATCH")
        .expect("MISMATCH");
    assert_eq!(mis.status, BatchVariantStatus::UnscoredOutsideCoverage);
    assert_eq!(mis.mpnn_3d_delta_e, None);
    assert_eq!(
        mis.mpnn_3d_status,
        Some(BatchMpnn3dStatus::TemplateMismatchAbstained)
    );
    assert!(mis.unmodeled_3d_sites.is_empty());

    // Mode-2 DMS: template-mismatched site 6 excluded into unaligned_positions (zero fake 0.0 singles).
    let dms = scan_windowed_dms_mpnn_3d_only_with_safety(
        &parent,
        &fx.mapping,
        &fx.mpnn,
        (6, 6, 20),
        None,
        safety,
    )
    .expect("mode2 dms");
    assert_eq!(dms.unaligned_positions, vec![6]);
    assert!(dms.top_single_mutants.is_empty());
}

#[test]
fn wave4c_a9f_primary_edit_wt_null_beneficial_and_mixed() {
    let centroid = parse_test_aa("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
    // Parent differs from centroid at pos 10 (R->A) and pos 20 (S->A) so reverting back to
    // centroid is strictly beneficial (+score), while mutating pos 15 (V->W) is strongly deleterious.
    let mut parent = centroid.clone();
    parent[9] = Residue::A;
    parent[19] = Residue::A;

    let rows = vec![centroid.clone(); 80];
    let mut dms = vec![[-3.0f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[9][Residue::A.as_usize()] = -1.20;
    dms[19][Residue::A.as_usize()] = -2.40;
    dms[14][Residue::W.as_usize()] = -4.50;

    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], Some(dms));
    let to_s = |s: &[Residue]| -> String { s.iter().map(|r| r.to_char()).collect() };

    let mut ben_single = parent.clone();
    ben_single[19] = Residue::S;

    let mut ben_double = parent.clone();
    ben_double[9] = centroid[9];
    ben_double[19] = centroid[19];

    let mut mixed = ben_double.clone();
    mixed[14] = Residue::W;

    let candidates = vec![
        format!("WT:{}", to_s(&parent)),
        format!("BEN1:{}", to_s(&ben_single)),
        format!("BEN2:{}", to_s(&ben_double)),
        format!("MIXED:{}", to_s(&mixed)),
    ];
    let lb = table
        .evaluate_construct_batch_with_options(
            &candidates,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&parent),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch eval");

    let by_label = |lbl: &str| {
        lb.entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };

    let wt = by_label("WT");
    assert_eq!(wt.mutated_sites, 0);
    assert_eq!(wt.primary_edit, None);
    let wt_json = serde_json::to_value(wt).expect("wt json");
    assert!(
        wt_json.get("primary_edit").is_none() && wt_json.get("top_defect").is_none(),
        "WT JSON must omit primary_edit and never emit legacy top_defect: {wt_json}"
    );

    let b1 = by_label("BEN1");
    let b1_score = b1.composite_score.expect("b1 score");
    assert!(b1_score > 2.0, "expected beneficial score, got {b1_score}");
    assert_eq!(
        b1.primary_edit.as_deref(),
        Some(format!("A20S ({b1_score:+.2})").as_str())
    );

    let b2 = by_label("BEN2");
    assert!(
        b2.primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("A20S (+")),
        "expected strongest positive A20S, got {:?}",
        b2.primary_edit
    );

    let mx = by_label("MIXED");
    assert!(
        mx.primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("V15W (-")),
        "expected worst deleterious V15W on mixed variant, got {:?}",
        mx.primary_edit
    );
}

#[test]
fn wave4c_a9f_primary_edit_unified_hgvs_deletions() {
    let centroid = parse_test_aa("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
    let rows = vec![centroid.clone(); 80];
    let table = build_contact_gated_table_from_rows(&centroid, &rows, &[], None);
    let to_s = |s: &[Residue]| -> String { s.iter().map(|r| r.to_char()).collect() };

    let mut del1 = centroid.clone();
    del1.remove(25);
    let mut del4 = centroid.clone();
    del4.drain(25..29);

    let candidates = vec![
        format!("WT:{}", to_s(&centroid)),
        format!("DEL1:{}", to_s(&del1)),
        format!("DEL4:{}", to_s(&del4)),
    ];
    let lb = table
        .evaluate_construct_batch_with_options(
            &candidates,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&centroid),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch eval");

    let by_label = |lbl: &str| {
        lb.entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    let d1 = by_label("DEL1");
    assert!(
        d1.primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("del26 (-1aa, -")),
        "expected HGVS single-aa deletion `del26 (-1aa, ...)`, got {:?}",
        d1.primary_edit
    );
    let d4 = by_label("DEL4");
    assert!(
        d4.primary_edit
            .as_deref()
            .is_some_and(|s| s.starts_with("del26-29 (-4aa, -")),
        "expected HGVS multi-aa deletion `del26-29 (-4aa, ...)`, got {:?}",
        d4.primary_edit
    );

    let ss_del = PrimaryEditCandidate::DisulfideBreak {
        site: DisulfideBreakSite::DelSpan {
            span: ConstructSpan1::from_raw_1based(68, 71).expect("68..=71"),
        },
        penalized_score: -3.25,
    };
    assert_eq!(ss_del.render(), "del68-71 (SS-break, -3.25)");

    let ss_del_1 = PrimaryEditCandidate::DisulfideBreak {
        site: DisulfideBreakSite::DelSpan {
            span: ConstructSpan1::from_raw_1based(68, 68).expect("68..=68"),
        },
        penalized_score: -3.25,
    };
    assert_eq!(ss_del_1.render(), "del68 (SS-break, -3.25)");

    let core_del_1 = PrimaryEditCandidate::Indel {
        kind: PrimaryEditIndelKind::MpnnCoreDel {
            span: ConstructSpan1::from_raw_1based(68, 68).expect("68..=68"),
        },
        score_bits: -1.50,
    };
    assert_eq!(core_del_1.render(), "del68 (core, -1.50)");

    let core_del_4 = PrimaryEditCandidate::Indel {
        kind: PrimaryEditIndelKind::MpnnCoreDel {
            span: ConstructSpan1::from_raw_1based(68, 71).expect("68..=71"),
        },
        score_bits: -5.25,
    };
    assert_eq!(core_del_4.render(), "del68-71 (core, -5.25)");
}

#[test]
fn wave6_site_ligand_prefix_cof_vs_lig_and_span_propagation() {
    use crate::epistasis::{
        ConstructMutationEvent, PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass,
        ResidueDsspClass, SiteLigandPrefix, SmallAsciiTag, format_bounded_site_context,
    };
    use crate::types::{CofactorClass, ConstructPos1};

    assert_eq!(
        SiteLigandPrefix::from_cofactor_class(Some(CofactorClass::ProstheticMetalOrRedox)),
        SiteLigandPrefix::Cofactor
    );
    assert_eq!(
        SiteLigandPrefix::from_cofactor_class(Some(CofactorClass::SmallMoleculeLigandOrInhibitor)),
        SiteLigandPrefix::SmallMoleculeLigand
    );

    let mut track = PerResidue3dSiteTrack::empty(10);
    track.entries[2] = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Core),
        dssp: Some(ResidueDsspClass::Strand),
        cofactor_ccd: SmallAsciiTag::from_ascii_str("ZN"),
        cofactor_prefix: SiteLigandPrefix::Cofactor,
        ..Residue3dSiteEntry::default()
    };
    track.entries[5] = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Boundary),
        dssp: Some(ResidueDsspClass::Coil),
        cofactor_ccd: SmallAsciiTag::from_ascii_str("B22"),
        cofactor_prefix: SiteLigandPrefix::SmallMoleculeLigand,
        ..Residue3dSiteEntry::default()
    };

    let zn_site = format_bounded_site_context(
        &track,
        &[ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(3).expect("pos 3"),
        }],
    )
    .expect("zn site");
    assert_eq!(zn_site, "core,E,cof:ZN");

    let b22_site = format_bounded_site_context(
        &track,
        &[ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(6).expect("pos 6"),
        }],
    )
    .expect("b22 site");
    assert_eq!(b22_site, "bnd,C,lig:B22");

    let del_site = format_bounded_site_context(
        &track,
        &[ConstructMutationEvent::DelSpan { start1: 5, end1: 7 }],
    )
    .expect("del site");
    assert!(
        del_site.contains("lig:B22"),
        "summarize_span must propagate SmallMoleculeLigand prefix: {del_site}"
    );
}
