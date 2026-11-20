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

    let table = HoistedClusterEpistasisTable::new(centroid, 300, masks, dms, uc, dom, report)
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
    let table_far = HoistedClusterEpistasisTable::new(
        centroid.clone(),
        1024,
        masks.clone(),
        dms.clone(),
        uc.clone(),
        dom.clone(),
        report.clone(),
    )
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
    let table_near = HoistedClusterEpistasisTable::new(
        centroid.clone(),
        1024,
        masks.clone(),
        dms.clone(),
        uc.clone(),
        dom.clone(),
        report.clone(),
    )
    .with_contacts_3d(Some(contacts_near));
    let fit_near = table_near.evaluate_construct_residues(&double_mut);
    assert!(fit_near.delta_e_epistatic > 0.1);

    // 3. 1D ApcBackgroundCorrected fallback when no 3D contacts are provided
    let table_apc = HoistedClusterEpistasisTable::new(centroid, 1024, masks, dms, uc, dom, report);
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
    let table =
        HoistedClusterEpistasisTable::new(centroid.clone(), 256, masks, dms, uc, dom, report);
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
    let table = HoistedClusterEpistasisTable::new(centroid, 256, masks, dms, uc, dom, report);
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

#[test]
fn test_hoisted_wt_epistasis_context_matches_evaluate_construct_residues_exact() {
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
    let uc = vec![false; n_cols];
    let dom = centroid.clone();
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 120,
        active_columns: 6,
        top_couplings: Vec::new(),
    };
    let table = HoistedClusterEpistasisTable::new(centroid, 120, masks, dms, uc, dom, report);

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
    let table_deep = HoistedClusterEpistasisTable::new(
        centroid.clone(),
        100,
        masks.clone(),
        dms.clone(),
        uc.clone(),
        dom.clone(),
        report.clone(),
    )
    .with_effective_neff(80.0);
    assert_eq!(
        table_deep.gating_mode,
        EpistasisGatingMode::ApcBackgroundCorrected
    );
    assert!(table_deep.apc_coupled_pairs.is_some());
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
