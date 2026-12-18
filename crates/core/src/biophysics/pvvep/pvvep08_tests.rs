//! Comprehensive unit & mathematical exactness tests for `PVVEP08` (`v8.0`):
//! wire header fail-closed guards, `Struct3dTowerV4` WT-free MJ+DSSP/Gly skips,
//! `EvoTowerV6` `218D` + BLOSUM62 PCA-4 `U^T J U` equivariance, 2-pass Convex `LoP`
//! (`D3-eq` & `D4-div-k1`), and `< 1e-12` brute-force `E_w` verification across all 6
//! `sqrt(w_i w_j)` Hamiltonian sites.

use super::kernel_v2::{compute_blosum62_pca4_bilinear, transpose_pca4_4x4};
use super::pvvep08_fusion::{compute_convex_lop_weights_site, compute_d4_div_k1_laplace_factor};
use super::*;
use crate::epistasis::{GaussDcaPairRecord, POTTS_BLOCK_LEN};

fn make_helical_coords(seq_len: usize) -> Vec<f32> {
    let mut coords = Vec::with_capacity(seq_len * 12);
    for i in 0..seq_len {
        let theta = (i as f32) * 1.745_329_2_f32;
        let z_pos = (i as f32) * 1.5_f32;
        let ca_xyz = [2.3_f32 * theta.cos(), 2.3_f32 * theta.sin(), z_pos];
        let n_xyz = [
            ca_xyz[0] - 0.8_f32,
            ca_xyz[1] - 0.6_f32,
            ca_xyz[2] - 0.9_f32,
        ];
        let c_xyz = [
            ca_xyz[0] + 0.9_f32,
            ca_xyz[1] + 0.5_f32,
            ca_xyz[2] + 0.8_f32,
        ];
        let o_xyz = [c_xyz[0] + 0.4_f32, c_xyz[1] + 0.9_f32, c_xyz[2] + 0.3_f32];
        coords.extend_from_slice(&n_xyz);
        coords.extend_from_slice(&ca_xyz);
        coords.extend_from_slice(&c_xyz);
        coords.extend_from_slice(&o_xyz);
    }
    coords
}

/// Brute-force weighted Potts + Global Hopfield Hamiltonian `E_w(seq)` evaluated directly over
/// surviving sites `alive[i]` in exact `f64` for `< 1e-12` oracle verification.
fn brute_force_ew_f64(
    tower: &Pvvep07TowerOutput,
    site_weights: &[f32],
    seq: &[u8],
    alive: &[bool],
) -> f64 {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let mut e = 0.0_f64;

    for i in 0..l {
        if !alive[i] {
            continue;
        }
        let wi = f64::from(site_weights[i]).max(0.0_f64);
        let ai = usize::from(seq[i]);
        if wi == 0.0_f64 || ai >= NUM_AA_CHANNELS {
            continue;
        }
        e += wi * f64::from(tower.h_i[i][ai]);
    }

    let mut j_sum = 0.0_f64;
    for i in 0..l {
        if !alive[i] {
            continue;
        }
        let wi = f64::from(site_weights[i]).max(0.0_f64);
        let ai = usize::from(seq[i]);
        if wi == 0.0_f64 || ai >= NUM_AA_CHANNELS {
            continue;
        }
        let swi = wi.sqrt();
        for s in 0..k {
            let ge = i * k + s;
            if !tower.graph.edge_mask[ge] || tower.graph.rev_edge_slot[ge] < 0 {
                continue;
            }
            let j = tower.graph.nbr_idx[ge] as usize;
            if j == i || j >= l || !alive[j] {
                continue;
            }
            let wj = f64::from(site_weights[j]).max(0.0_f64);
            let aj = usize::from(seq[j]);
            if wj == 0.0_f64 || aj >= NUM_AA_CHANNELS {
                continue;
            }
            j_sum += (swi * wj.sqrt()) * f64::from(tower.j_ij[ge * 400 + ai * 20 + aj]);
        }
    }
    e += 0.5_f64 * j_sum;

    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        for m in 0..r {
            let mut sum_sw_w = 0.0_f64;
            let mut sum_w_w2 = 0.0_f64;
            for i in 0..l {
                if !alive[i] {
                    continue;
                }
                let wi = f64::from(site_weights[i]).max(0.0_f64);
                let ai = usize::from(seq[i]);
                if wi == 0.0_f64 || ai >= NUM_AA_CHANNELS {
                    continue;
                }
                let val = f64::from(hop.w[(i * NUM_AA_CHANNELS + ai) * r + m]);
                sum_sw_w += wi.sqrt() * val;
                sum_w_w2 += wi * val * val;
            }
            e += 0.5_f64 * f64::from(hop.gamma_eff[m]) * (sum_sw_w * sum_sw_w - sum_w_w2);
        }
    }
    e
}

#[test]
fn test_pvvep08_wire_validation_and_fail_closed_mutations() {
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        evo_use_blosum_pca4_edge: true,
        evo_use_gauss_dca_skip: true,
        fusion_mode: Pvvep08FusionMode::ShannonDivK1ConvexLop,
        s3d_potts_temp: 1.35,
        evo_potts_temp: 2.15,
        ..SyntheticPvvep08Spec::default()
    });
    let proof = validate_pvvep08_bytes(buf.as_bytes()).expect("valid PVVEP08");
    let any_proof = validate_pvvep_any_bytes(buf.as_bytes()).expect("unified V8");
    assert!(matches!(any_proof, PvvepAnyWeightsProof::V8(_)));
    let view = Pvvep08WeightsView::from_validated_bytes(buf.as_bytes(), proof)
        .expect("zero-copy PVVEP08 view");
    assert_eq!(
        view.config().fusion.fusion_mode,
        Pvvep08FusionMode::ShannonDivK1ConvexLop
    );
    assert!(view.config().evo.expect("evo cfg").use_blosum_pca4_edge);
    assert_eq!(view.config().evo.expect("evo cfg").node_in_dim, 238);
    assert_eq!(view.config().evo.expect("evo cfg").edge_in_dim, 91);

    // Helper that mutates header bytes, recomputes header CRC32C, and checks rejection.
    let assert_hdr_mutation_rejected = |mutate: &dyn Fn(&mut RawPvvep08Header)| {
        let mut raw = buf.as_bytes().to_vec();
        let mut hdr = *bytemuck::from_bytes::<RawPvvep08Header>(&raw[..PVVEP08_HEADER_BYTES]);
        mutate(&mut hdr);
        let pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = compute_pvvep08_header_crc32c(pre);
        raw[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let aligned = AlignedPvvepBuf::from_slice(&raw);
        assert!(
            validate_pvvep08_bytes(aligned.as_bytes()).is_err(),
            "mutated PVVEP08 header must fail closed"
        );
    };

    assert_hdr_mutation_rejected(&|h| h.fusion_mode = 2);
    assert_hdr_mutation_rejected(&|h| h.evo_use_blosum_pca4_edge = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[0] = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[1] = 1);
    assert_hdr_mutation_rejected(&|h| h.reserved[187] = 0xFF);
    assert_hdr_mutation_rejected(&|h| h.s3d_potts_temp = 0.0);
    assert_hdr_mutation_rejected(&|h| h.evo_potts_temp = 11.0);
    assert_hdr_mutation_rejected(&|h| h.evo_node_in_dim = 218);
    assert_hdr_mutation_rejected(&|h| h.evo_edge_in_dim = 75);
    assert_hdr_mutation_rejected(&|h| h.s3d_aux_exported = 1);

    // Verify non-zero reserved tail in s3d_phys_skip_weights[5..16] fails closed
    let mut bad_phys = buf.as_bytes().to_vec();
    let s3d_cfg = view.config().struct3d.expect("s3d cfg");
    let skip_end = s3d_cfg.payload_offset + s3d_cfg.member_stride_bytes;
    let pad_slot_off = skip_end - 4;
    bad_phys[pad_slot_off..pad_slot_off + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    let mut hdr = *bytemuck::from_bytes::<RawPvvep08Header>(&bad_phys[..PVVEP08_HEADER_BYTES]);
    let payload = &bad_phys[PVVEP08_HEADER_BYTES..];
    hdr.payload_crc32c = crc32c::crc32c(payload);
    let mut sha = crate::sha256::Sha256Hasher::new();
    sha.update(payload);
    hdr.payload_sha256 = sha.finalize_raw();
    hdr.header_crc32c = compute_pvvep08_header_crc32c(bytemuck::bytes_of(&hdr));
    bad_phys[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    let aligned_bad = AlignedPvvepBuf::from_slice(&bad_phys);
    assert!(validate_pvvep08_bytes(aligned_bad.as_bytes()).is_err());
}

#[test]
fn test_struct3d_v4_phys_skip_gauge_symmetry_and_zero_ins_aa_skip() {
    // Compare zero-skip vs active-skip Struct3dTowerV4 on identical synthetic weights
    let seq_len = 24usize;
    let coords = make_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let dssp_3di: Vec<u8> = (0..seq_len)
        .map(|i| {
            pack_dssp_3di_u8(
                if i % 3 == 0 {
                    1
                } else if i % 3 == 1 {
                    2
                } else {
                    3
                },
                5,
            )
        })
        .collect();
    let s3d_in = PvvepStruct3dInput {
        coord_n_ca_c_o: &coords,
        coord_mask: &coord_mask,
        dssp_3di_u8: Some(&dssp_3di),
        hse_up_down: None,
        plddt: None,
        modality: PvvepStructureModality::Experimental,
        resolution_hundredths: 180,
    };
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(s3d_in),
        struct_3d_extra: None,
        evo_msa: None,
        regime_override: Some(PvvepModalityRegime::Struct3dOnly),
    };

    let zero_skip = Pvvep08Struct3dPhysSkipWeights {
        lambda_mj_h: 0.0,
        lambda_mj_j: 0.0,
        lambda_helix: 0.0,
        lambda_sheet: 0.0,
        lambda_pos_phi: 0.0,
    };
    let active_skip = Pvvep08Struct3dPhysSkipWeights::default();

    let buf0 = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 2,
        num_members_evo: 0,
        s3d_phys_skip_weights: zero_skip,
        ..SyntheticPvvep08Spec::default()
    });
    let buf1 = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 2,
        num_members_evo: 0,
        s3d_phys_skip_weights: active_skip,
        ..SyntheticPvvep08Spec::default()
    });

    let view0 = Pvvep08WeightsView::from_bytes(buf0.as_bytes()).expect("view0");
    let view1 = Pvvep08WeightsView::from_bytes(buf1.as_bytes()).expect("view1");
    let mut scratch = Pvvep07Scratch::new();
    let out0 = run_pvvep08_struct3d_forward(&view0, &input, &mut scratch).expect("out0");
    let out1 = run_pvvep08_struct3d_forward(&view1, &input, &mut scratch).expect("out1");

    // 1. head_ins_aa MUST have ZERO physical skip!
    assert_eq!(out0.ins_aa_logits, out1.ins_aa_logits);
    // 2. h_i and J_ij MUST differ when skips are active, and remain zero-sum / double-centered / symmetric!
    let mut max_h_diff = 0.0_f32;
    for i in 0..seq_len {
        let sum_h: f32 = out1.h_i[i].iter().sum();
        assert!(sum_h.abs() < 1e-4, "h_i[{i}] not zero-sum: {sum_h}");
        for a in 0..NUM_AA_CHANNELS {
            max_h_diff = max_h_diff.max((out1.h_i[i][a] - out0.h_i[i][a]).abs());
        }
    }
    assert!(max_h_diff > 0.1, "active phys skip should change h_i");

    let k = out1.k_neighbors;
    let mut max_j_diff = 0.0_f32;
    for i in 0..seq_len {
        for s in 0..k {
            let ge = i * k + s;
            let rev = out1.graph.rev_edge_slot[ge];
            if !out1.graph.edge_mask[ge] || rev < 0 {
                continue;
            }
            let j = out1.graph.nbr_idx[ge] as usize;
            let rev_e = j * k + usize::try_from(rev).expect("rev >= 0");
            for a in 0..NUM_AA_CHANNELS {
                let mut row_sum = 0.0_f32;
                for b in 0..NUM_AA_CHANNELS {
                    let v_ij = out1.j_ij[ge * 400 + a * 20 + b];
                    let v_ji = out1.j_ij[rev_e * 400 + b * 20 + a];
                    assert!((v_ij - v_ji).abs() < 1e-5, "J asymmetry at ({i},{j})");
                    row_sum += v_ij;
                    max_j_diff = max_j_diff.max((v_ij - out0.j_ij[ge * 400 + a * 20 + b]).abs());
                }
                assert!(row_sum.abs() < 1e-4, "J row sum not zero: {row_sum}");
            }
        }
    }
    assert!(max_j_diff > 0.01, "active MJ J_dc skip should change J_ij");
}

#[test]
fn test_blosum62_pca4_orthonormality_and_transpose_equivariance() {
    // 1. Verify U^T U == I_4 to < 1e-13
    for p in 0..PVVEP08_EVO_BLOSUM_PCA4_RANK {
        for q in 0..PVVEP08_EVO_BLOSUM_PCA4_RANK {
            let dot: f64 = BLOSUM62_PCA4_U.iter().map(|row| row[p] * row[q]).sum();
            let target = if p == q { 1.0_f64 } else { 0.0_f64 };
            assert!((dot - target).abs() < 1e-13, "U^T U[{p},{q}] = {dot}");
        }
    }

    // 2. Verify B_vu == B_uv^T for an asymmetric double-centered 20x20 J_uv
    let mut j_uv = [0.0_f32; POTTS_BLOCK_LEN];
    for a in 0..NUM_AA_CHANNELS {
        for b in 0..NUM_AA_CHANNELS {
            j_uv[a * 20 + b] = ((a as f32) * 0.13 - (b as f32) * 0.27).sin();
        }
    }
    let mut j_vu = [0.0_f32; POTTS_BLOCK_LEN];
    for a in 0..NUM_AA_CHANNELS {
        for b in 0..NUM_AA_CHANNELS {
            j_vu[b * 20 + a] = j_uv[a * 20 + b];
        }
    }
    let b_uv = compute_blosum62_pca4_bilinear(&j_uv);
    let b_vu = compute_blosum62_pca4_bilinear(&j_vu);
    let b_uv_t = transpose_pca4_4x4(&b_uv);
    for idx in 0..PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM {
        assert!(
            (b_vu[idx] - b_uv_t[idx]).abs() < 1e-6,
            "B_vu != B_uv^T at idx {idx}: {} vs {}",
            b_vu[idx],
            b_uv_t[idx]
        );
    }
}

#[test]
fn test_blosum62_pca4_swapped_pair_record_equivariance_e2e() {
    // End-to-end EvoTowerV6 forward with swapped (src > dst) GaussDcaPairRecord matches unswapped!
    let seq_len = 20usize;
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        evo_use_blosum_pca4_edge: true,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("evo v6 view");
    let shell = vec![12u8; seq_len * 20];
    let has_col = vec![true; seq_len];
    let mut rows = vec![0u32; seq_len + 1];
    let mut dst = Vec::new();
    let mut val = Vec::new();
    for (i, row_slot) in rows.iter_mut().enumerate().take(seq_len) {
        *row_slot = u32::try_from(dst.len()).expect("u32");
        if i == 2 {
            dst.push(10u16);
            val.push(f32_to_f16_bits(1.5_f32));
        } else if i == 10 {
            dst.push(2u16);
            val.push(f32_to_f16_bits(1.5_f32));
        }
    }
    rows[seq_len] = u32::try_from(dst.len()).expect("u32");
    let gdca_csr = Pvvep07GaussDcaCsr {
        row_offsets: &rows,
        base_offset: 0,
        edge_dst: &dst,
        edge_frob_f16: &val,
        is_window_local: true,
    };
    let mut j_i8_fwd = [0i8; POTTS_BLOCK_LEN];
    let mut j_i8_rev = [0i8; POTTS_BLOCK_LEN];
    for a in 0..20usize {
        for b in 0..20usize {
            let rem = i32::try_from((a * 7 + b * 3) % 41).expect("rem <= 40");
            let q = i8::try_from(rem - 20).expect("i8");
            j_i8_fwd[a * 20 + b] = q;
            j_i8_rev[b * 20 + a] = q;
        }
    }
    let rec_fwd = [GaussDcaPairRecord {
        src: 2,
        dst: 10,
        scale_f16: f32_to_f16_bits(0.5),
        pad: 0,
        j_i8: j_i8_fwd,
    }];
    let rec_rev = [GaussDcaPairRecord {
        src: 10,
        dst: 2,
        scale_f16: f32_to_f16_bits(0.5),
        pad: 0,
        j_i8: j_i8_rev,
    }];

    let run_with_pairs = |pairs: &[GaussDcaPairRecord]| {
        let input = Pvvep07ProteinInput {
            seq_len,
            crop_start: 0,
            orig_len: seq_len,
            struct_3d: None,
            struct_3d_extra: None,
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
                shell_log1p_neff: [2.0, 2.5, 3.0, 3.5, 4.0],
                tier_neff: 120.0,
                tier_scalars: None,
                has_msa_col: &has_col,
                tkf91_indel_f16: None,
                evo_clade_jump_u8: None,
                evo_clade_depth_u8: None,
                boltz_loo_b4_f16: None,
                boltz_loo_b16_f16: None,
                e_ind_wtfree_f16: None,
                apc_mi: None,
                gauss_dca: Some(gdca_csr),
                gauss_dca_j_pairs: Some(pairs),
                has_gauss_dca: true,
                prod_gemme_delta_e: None,
            }),
            regime_override: Some(PvvepModalityRegime::MsaOnly),
        };
        let mut scratch = Pvvep07Scratch::new();
        run_pvvep08_evo_forward(&view, &input, &mut scratch).expect("evo v6 forward")
    };

    let out_fwd = run_with_pairs(&rec_fwd);
    let out_rev = run_with_pairs(&rec_rev);
    for i in 0..seq_len {
        for a in 0..20 {
            assert!(
                (out_fwd.h_i[i][a] - out_rev.h_i[i][a]).abs() < 1e-6,
                "swapped GaussDcaPairRecord broke B_vu == B_uv^T equivariance at ({i},{a})"
            );
        }
    }
}

fn run_fused_v8_dual_for_mode(
    seq_len: usize,
    wt_aa: &[u8],
    mode: Pvvep08FusionMode,
) -> Pvvep08FusedOutput {
    let coords = make_helical_coords(seq_len);
    let mut coord_mask = vec![true; seq_len];
    coord_mask[0] = false; // w_i = 0 boundary for 3D!
    let plddt: Vec<f32> = (0..seq_len).map(|i| 40.0 + (i as f32) * 3.5).collect();
    let shell = vec![12u8; seq_len * 20];
    let mut has_col = vec![true; seq_len];
    has_col[seq_len - 1] = false; // w_i = 0 boundary for Evo!
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        fusion_mode: mode,
        s3d_potts_temp: 1.314,
        evo_potts_temp: 2.255,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 0.0,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8 view");
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: Some(&plddt),
            modality: PvvepStructureModality::AlphaFold,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [1.5, 2.0, 2.5, 3.0, 3.5],
            tier_neff: 80.0,
            tier_scalars: None,
            has_msa_col: &has_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: Some(PvvepModalityRegime::Dual3dMsa),
    };
    let mut scratch = Pvvep07Scratch::new();
    infer_pvvep08(&view, &input, wt_aa, &mut scratch).expect("infer v8")
}

#[test]
fn test_pvvep08_exact_6site_sqrtw_subs_and_multi_mutants_vs_brute_force() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 5 + 3) % 20).expect("aa"))
        .collect();

    for mode in [
        Pvvep08FusionMode::EqualConvexLop,
        Pvvep08FusionMode::ShannonDivK1ConvexLop,
    ] {
        let fused = run_fused_v8_dual_for_mode(seq_len, &wt_aa, mode);
        for i in 0..seq_len {
            assert!(fused.alpha_3d[i] >= 0.0 && fused.beta_evo[i] >= 0.0);
            assert!(fused.alpha_3d[i] + fused.beta_evo[i] <= 1.0 + 1e-6);
        }
        assert!(fused.sigma_fused_nats() >= f64::from(fused.rms_min_scale));

        let s3d = fused.struct3d.as_ref().expect("s3d");
        let evo = fused.evo.as_ref().expect("evo");
        let t3 = f64::from(fused.s3d_potts_temp);
        let te = f64::from(fused.evo_potts_temp);
        let alive_all = vec![true; seq_len];
        let bf_fused = |seq: &[u8], alive: &[bool]| -> f64 {
            brute_force_ew_f64(s3d, &fused.alpha_3d, seq, alive) / t3
                + brute_force_ew_f64(evo, &fused.beta_evo, seq, alive) / te
        };
        let e_wt = bf_fused(&wt_aa, &alive_all);

        for muts in [
            vec![(3usize, (wt_aa[3] + 1) % 20)],
            vec![(0usize, (wt_aa[0] + 2) % 20), (4, (wt_aa[4] + 3) % 20)],
            vec![
                (0usize, (wt_aa[0] + 1) % 20),
                (2, (wt_aa[2] + 5) % 20),
                (7, (wt_aa[7] + 9) % 20),
                (seq_len - 1, (wt_aa[seq_len - 1] + 4) % 20),
            ],
        ] {
            let mut mut_seq = wt_aa.clone();
            for &(p, a) in &muts {
                mut_seq[p] = a;
            }
            let expected = bf_fused(&mut_seq, &alive_all) - e_wt;
            let got = fused.score_multi_mutant_nats(&wt_aa, &muts);
            assert!(
                (got - expected).abs() < 1e-12,
                "mode={mode:?} multi-mutant mismatch: got={got} expected={expected}"
            );
        }

        // Equal-length replacement via UnifiedMdi MUST match score_multi_mutant_nats identically!
        let repl_ascii: Vec<u8> = (4..7)
            .map(|p| {
                crate::types::Residue::from_u8((wt_aa[p] + 3) % 20)
                    .expect("res")
                    .to_char() as u8
            })
            .collect();
        let repl_muts: Vec<(usize, u8)> = (4..7).map(|p| (p, (wt_aa[p] + 3) % 20)).collect();
        let repl_umdi =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (4, 7), &repl_ascii);
        let repl_mm = fused.score_multi_mutant_nats(&wt_aa, &repl_muts);
        assert!((repl_umdi - repl_mm).abs() < 1e-12);
    }
}

#[test]
fn test_pvvep08_exact_6site_sqrtw_deletions_and_delins_vs_brute_force() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 5 + 3) % 20).expect("aa"))
        .collect();
    let wt_ascii: Vec<u8> = wt_aa
        .iter()
        .map(|&a| crate::types::Residue::from_u8(a).expect("res").to_char() as u8)
        .collect();

    for mode in [
        Pvvep08FusionMode::EqualConvexLop,
        Pvvep08FusionMode::ShannonDivK1ConvexLop,
    ] {
        let fused = run_fused_v8_dual_for_mode(seq_len, &wt_aa, mode);
        let s3d = fused.struct3d.as_ref().expect("s3d");
        let evo = fused.evo.as_ref().expect("evo");
        let t3 = f64::from(fused.s3d_potts_temp);
        let te = f64::from(fused.evo_potts_temp);
        let alive_all = vec![true; seq_len];
        let bf_fused = |seq: &[u8], alive: &[bool]| -> f64 {
            brute_force_ew_f64(s3d, &fused.alpha_3d, seq, alive) / t3
                + brute_force_ew_f64(evo, &fused.beta_evo, seq, alive) / te
        };
        let e_wt = bf_fused(&wt_aa, &alive_all);

        let mut fused_zero_hmm = fused.clone();
        fused_zero_hmm
            .struct3d
            .as_mut()
            .expect("s3d")
            .indel_hmm_logits
            .fill([0.0_f32; 4]);
        fused_zero_hmm
            .evo
            .as_mut()
            .expect("evo")
            .indel_hmm_logits
            .fill([0.0_f32; 4]);
        let expected_hmm_del = |ds: usize, de: usize| -> f64 {
            let sx = IndelTransitionSimplex::from_raw_logits([0.0_f32; 4]);
            let mut acc = 0.0_f64;
            for i in ds..de {
                let w = f64::from(fused.alpha_3d[i]) + f64::from(fused.beta_evo[i]);
                acc += w * if i == ds {
                    sx.del_open_log_odds()
                } else {
                    sx.del_extend_log_odds()
                };
            }
            if de < seq_len {
                let w = f64::from(fused.alpha_3d[de]) + f64::from(fused.beta_evo[de]);
                acc += w * sx.del_close_log_odds();
            }
            acc
        };

        let mut alive_del = vec![true; seq_len];
        alive_del[4..8].fill(false);
        let bf_del_potts = bf_fused(&wt_aa, &alive_del) - e_wt;
        let got_del =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_zero_hmm, &wt_aa, (4, 8), b"");
        let exp_del = bf_del_potts + expected_hmm_del(4, 8);
        // Raw f32-centered tower outputs have ~1e-8 gauge residual; exact < 1e-12 is verified on
        // dyadic exact-zero-sum tensors in the companion test immediately below.
        assert!(
            (got_del - exp_del).abs() < 1e-8,
            "mode={mode:?} pure del [4..8) mismatch: got={got_del} exp={exp_del}"
        );

        let mut fused_stale_cache = fused_zero_hmm.clone();
        fused_stale_cache.cached_wt_aa[0] = (fused_stale_cache.cached_wt_aa[0] + 1) % 20;
        let got_del_fallback =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_stale_cache, &wt_aa, (4, 8), b"");
        assert!((got_del_fallback - got_del).abs() < 1e-12);

        let alt_c = *b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .find(|c| !wt_ascii[4..8].contains(c))
            .expect("unused aa");
        let alt_u8 = crate::types::Residue::from_ascii(alt_c)
            .expect("aa")
            .as_u8();
        // With half_win = 0, plan_net_del_delins picks the first minimum-mismatch placement p = 4:
        // delete [4..7) + substitute site 7 with alt_u8!
        let mut seq_p4 = wt_aa.clone();
        seq_p4[7] = alt_u8;
        let mut alive_p4 = vec![true; seq_len];
        alive_p4[4..7].fill(false);
        let exp_delins = (bf_fused(&seq_p4, &alive_p4) - e_wt) + expected_hmm_del(4, 7);
        let got_delins = score_pvvep08_indel_edit_span_unified_mdi_nats(
            &fused_zero_hmm,
            &wt_aa,
            (4, 8),
            &[alt_c],
        );
        assert!(
            (got_delins - exp_delins).abs() < 1e-8,
            "mode={mode:?} delins M x D mismatch: got={got_delins} exp={exp_delins}"
        );
    }
}

fn snap_tower_to_dyadic_zero_sum(tower: &mut Pvvep07TowerOutput) {
    for (i, row) in tower.h_i.iter_mut().enumerate() {
        let v = (((i % 5) as f32) + 1.0) * 0.125;
        for (a, slot) in row.iter_mut().enumerate() {
            *slot = if a < 10 { v } else { -v };
        }
    }
    let k = tower.k_neighbors;
    for i in 0..tower.seq_len {
        for s in 0..k {
            let e = i * k + s;
            let off = e * 400;
            if !tower.graph.edge_mask[e] || tower.graph.rev_edge_slot[e] < 0 {
                tower.j_ij[off..off + 400].fill(0.0);
                continue;
            }
            let j = tower.graph.nbr_idx[e] as usize;
            let v = (((i.min(j) + i.max(j)) % 4) as f32 + 1.0) * 0.0625;
            for a in 0..20 {
                let sa = if a < 10 { 1.0_f32 } else { -1.0_f32 };
                for b in 0..20 {
                    let sb = if b < 10 { 1.0_f32 } else { -1.0_f32 };
                    tower.j_ij[off + a * 20 + b] = v * sa * sb;
                }
            }
        }
    }
    if let Some(hop) = tower.hopfield.as_mut() {
        let r = hop.rank;
        for i in 0..tower.seq_len {
            for a in 0..20 {
                let sa = if a < 10 { 0.125_f32 } else { -0.125_f32 };
                for m in 0..r {
                    hop.w[(i * 20 + a) * r + m] = sa * (((i + m) % 3) as f32 + 1.0);
                }
            }
        }
    }
}

#[test]
fn test_pvvep08_exact_6site_sqrtw_dyadic_zero_sum_deletions_and_delins_lt_1e12() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 5 + 3) % 20).expect("aa"))
        .collect();
    let wt_ascii: Vec<u8> = wt_aa
        .iter()
        .map(|&a| crate::types::Residue::from_u8(a).expect("res").to_char() as u8)
        .collect();
    let alt_c = *b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .find(|c| !wt_ascii[4..8].contains(c))
        .expect("unused aa");
    let alt_u8 = crate::types::Residue::from_ascii(alt_c)
        .expect("aa")
        .as_u8();
    let alive_all = vec![true; seq_len];
    let mut alive_del = vec![true; seq_len];
    alive_del[4..8].fill(false);
    let mut seq_p4 = wt_aa.clone();
    seq_p4[7] = alt_u8;
    let mut alive_p4 = vec![true; seq_len];
    alive_p4[4..7].fill(false);

    for mode in [
        Pvvep08FusionMode::EqualConvexLop,
        Pvvep08FusionMode::ShannonDivK1ConvexLop,
    ] {
        let mut fused = run_fused_v8_dual_for_mode(seq_len, &wt_aa, mode);
        if let Some(s) = fused.struct3d.as_mut() {
            s.indel_hmm_logits.fill([0.0_f32; 4]);
            snap_tower_to_dyadic_zero_sum(s);
            fused.struct3d_cond_w =
                Some(compute_pvvep08_tower_cond_w_f64(s, &wt_aa, &fused.alpha_3d));
        }
        if let Some(e) = fused.evo.as_mut() {
            e.indel_hmm_logits.fill([0.0_f32; 4]);
            snap_tower_to_dyadic_zero_sum(e);
            fused.evo_cond_w = Some(compute_pvvep08_tower_cond_w_f64(e, &wt_aa, &fused.beta_evo));
        }
        let s3d = fused.struct3d.as_ref().expect("s3d");
        let evo = fused.evo.as_ref().expect("evo");
        let t3 = f64::from(fused.s3d_potts_temp);
        let te = f64::from(fused.evo_potts_temp);
        let bf_exact = |seq: &[u8], alive: &[bool]| -> f64 {
            brute_force_ew_f64(s3d, &fused.alpha_3d, seq, alive) / t3
                + brute_force_ew_f64(evo, &fused.beta_evo, seq, alive) / te
        };
        let sx = IndelTransitionSimplex::from_raw_logits([0.0_f32; 4]);
        let hmm_del = |ds: usize, de: usize| -> f64 {
            let mut acc = 0.0_f64;
            for i in ds..de {
                let w = f64::from(fused.alpha_3d[i]) + f64::from(fused.beta_evo[i]);
                acc += w * if i == ds {
                    sx.del_open_log_odds()
                } else {
                    sx.del_extend_log_odds()
                };
            }
            if de < seq_len {
                let w = f64::from(fused.alpha_3d[de]) + f64::from(fused.beta_evo[de]);
                acc += w * sx.del_close_log_odds();
            }
            acc
        };
        let e_wt = bf_exact(&wt_aa, &alive_all);
        let got_del = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (4, 8), b"");
        let exp_del = (bf_exact(&wt_aa, &alive_del) - e_wt) + hmm_del(4, 8);
        assert!(
            (got_del - exp_del).abs() < 1e-12,
            "del diff={}",
            (got_del - exp_del).abs()
        );

        let got_di =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (4, 8), &[alt_c]);
        let exp_di = (bf_exact(&seq_p4, &alive_p4) - e_wt) + hmm_del(4, 7);
        assert!(
            (got_di - exp_di).abs() < 1e-12,
            "delins diff={}",
            (got_di - exp_di).abs()
        );
    }
}

#[test]
fn test_pvvep08_d4_div_k1_nan_clamping_and_pass1_decomp_coverage_gate() {
    // Non-finite +Inf shell_log1p_neff must clamp to 12.0 before expm1 (matching Python & INV-V80),
    // while NaN / -Inf / negative values clamp to 0.0.
    let f = compute_d4_div_k1_laplace_factor(&[f32::INFINITY, f32::NAN, -5.0, 0.0, 100.0]);
    assert!(f.is_finite() && (0.0..=1.0).contains(&f));
    let f_pos_inf = compute_d4_div_k1_laplace_factor(&[f32::INFINITY, 0.0, 0.0, 0.0, 0.0]);
    assert!(
        f_pos_inf > 0.999,
        "+Inf shell_log1p_neff must clamp to 12.0 (got {f_pos_inf})"
    );
    let f_nan_neg =
        compute_d4_div_k1_laplace_factor(&[f32::NAN, f32::NEG_INFINITY, -5.0, 0.0, 0.0]);
    assert_eq!(f_nan_neg, 0.0);
    assert_eq!(compute_d4_div_k1_laplace_factor(&[0.0; 5]), 0.0);

    // Zero-info fallback under D4-div-k1 falls back cleanly to D3-eq ratio
    let (a, b) = compute_convex_lop_weights_site(0.8, 0.4, 0.0, 0.0);
    assert!((f64::from(a) - (0.8 * 0.8 / 1.2)).abs() < 1e-6);
    assert!((f64::from(b) - (0.8 * 0.4 / 1.2)).abs() < 1e-6);

    // Pass-1 single-tower decomposition must gate on c_3d > 0 even when alpha_3d == 0.0!
    let seq_len = 8usize;
    let coords = make_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        fusion_mode: Pvvep08FusionMode::ShannonDivK1ConvexLop,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8");
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 200,
        }),
        struct_3d_extra: None,
        evo_msa: None,
        regime_override: Some(PvvepModalityRegime::Struct3dOnly),
    };
    let wt_aa = vec![0u8; seq_len];
    let mut scratch = Pvvep07Scratch::new();
    let mut fused = infer_pvvep08(&view, &input, &wt_aa, &mut scratch).expect("infer");
    // Simulate a D4-div-k1 site where c_3d[3] == 1.0 but alpha_3d[3] == 0.0
    fused.alpha_3d[3] = 0.0;
    let decomp = fused.score_substitutions_decomposed(&wt_aa, &[(3, 5)]);
    assert!(
        decomp.struct3d_total_nats.is_some(),
        "Pass-1 struct3d_total_nats must remain Some when c_3d[3] > 0 even if alpha_3d[3] == 0"
    );
}

#[test]
fn test_pvvep08_native_hopfield_rank_zero_stride_forward_and_6site_exactness() {
    let make_spec = |hop_r: u32| SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 2,
        evo_hopfield_rank: hop_r,
        evo_use_gauss_dca_skip: true,
        evo_use_blosum_pca4_edge: true,
        fusion_mode: Pvvep08FusionMode::ShannonDivK1ConvexLop,
        s3d_potts_temp: 1.25,
        evo_potts_temp: 1.75,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 0.0,
        ..SyntheticPvvep08Spec::default()
    };
    let buf_r0 = build_synthetic_pvvep08_buf(make_spec(0));
    let buf_r8 = build_synthetic_pvvep08_buf(make_spec(8));

    let view0 = Pvvep08WeightsView::from_bytes(buf_r0.as_bytes()).expect("valid rank=0 PVVEP08");
    let view8 = Pvvep08WeightsView::from_bytes(buf_r8.as_bytes()).expect("valid rank=8 PVVEP08");
    let cfg0 = view0.config().evo.expect("evo cfg r0");
    let cfg8 = view8.config().evo.expect("evo cfg r8");
    assert_eq!(cfg0.hopfield_rank, None);
    assert_eq!(cfg8.hopfield_rank.map(core::num::NonZeroU8::get), Some(8));
    assert!(cfg0.member_stride_bytes < cfg8.member_stride_bytes);
    assert!(view0.evo_member(0).expect("m0").hopfield_head.is_none());
    assert!(view8.evo_member(0).expect("m0").hopfield_head.is_some());

    let seq_len = 16usize;
    let coords = make_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let shell = vec![12u8; seq_len * 20];
    let has_col = vec![true; seq_len];
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 3 + 1) % 20).expect("aa"))
        .collect();
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 180,
        }),
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [1.5, 2.0, 2.5, 3.0, 3.5],
            tier_neff: 120.0,
            tier_scalars: None,
            has_msa_col: &has_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: Some(PvvepModalityRegime::Dual3dMsa),
    };

    let mut scratch = Pvvep07Scratch::new();
    let fused0 = infer_pvvep08(&view0, &input, &wt_aa, &mut scratch).expect("infer r0");
    let evo0 = fused0.evo.as_ref().expect("evo0");
    assert!(evo0.hopfield.is_none(), "rank=0 must yield hopfield=None");
    let s3d0 = fused0.struct3d.as_ref().expect("s3d0");
    let (t3, te) = (
        f64::from(fused0.s3d_potts_temp),
        f64::from(fused0.evo_potts_temp),
    );
    let alive_all = vec![true; seq_len];
    let muts = vec![(2usize, (wt_aa[2] + 3) % 20), (6, (wt_aa[6] + 7) % 20)];
    let mut mut_seq = wt_aa.clone();
    for &(p, a) in &muts {
        mut_seq[p] = a;
    }
    let e_wt = brute_force_ew_f64(s3d0, &fused0.alpha_3d, &wt_aa, &alive_all) / t3
        + brute_force_ew_f64(evo0, &fused0.beta_evo, &wt_aa, &alive_all) / te;
    let e_mut = brute_force_ew_f64(s3d0, &fused0.alpha_3d, &mut_seq, &alive_all) / t3
        + brute_force_ew_f64(evo0, &fused0.beta_evo, &mut_seq, &alive_all) / te;
    assert!((fused0.score_multi_mutant_nats(&wt_aa, &muts) - (e_mut - e_wt)).abs() < 1e-12);
    let del_s = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused0, &wt_aa, (4, 7), b"");
    let ins_s = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused0, &wt_aa, (5, 5), b"AV");
    assert!(del_s.is_finite() && ins_s.is_finite());
}

#[test]
fn test_pvvep08_238d_gemme_ind_channel_and_3ch_boltz_gate_live() {
    let seq_len = 16usize;
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_hopfield_rank: 0,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8 238D view");
    let shell = vec![12u8; seq_len * 20];
    let has_col = vec![true; seq_len];
    let e_ind_zero = vec![f32_to_f16_bits(0.0_f32); seq_len * 20];
    // Pure LW-I-7 constant-within-class #34 values (20-AA vector repeating by LW-I-7 class)
    let lw7_vals: [f32; 7] = [-1.5, -0.8, 0.2, 1.1, -2.0, 0.5, 0.9];
    let mut e_ind_live = Vec::with_capacity(seq_len * 20);
    for i in 0..seq_len {
        for a in 0..20 {
            let cls = crate::epistasis::lw7_class_for_aa(a).expect("lw7");
            let v = lw7_vals[cls] * (1.0 + 0.05 * ((i % 4) as f32));
            e_ind_live.push(f32_to_f16_bits(v));
        }
    }

    let run = |e_ind: &[u16]| {
        let input = Pvvep07ProteinInput {
            seq_len,
            crop_start: 0,
            orig_len: seq_len,
            struct_3d: None,
            struct_3d_extra: None,
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
                shell_log1p_neff: [1.5, 2.0, 2.5, 3.0, 3.5],
                tier_neff: 120.0,
                tier_scalars: None,
                has_msa_col: &has_col,
                tkf91_indel_f16: None,
                evo_clade_jump_u8: None,
                evo_clade_depth_u8: None,
                boltz_loo_b4_f16: None,
                boltz_loo_b16_f16: None,
                e_ind_wtfree_f16: Some(e_ind),
                apc_mi: None,
                gauss_dca: None,
                gauss_dca_j_pairs: None,
                has_gauss_dca: false,
                prod_gemme_delta_e: None,
            }),
            regime_override: Some(PvvepModalityRegime::MsaOnly),
        };
        let mut scratch = Pvvep07Scratch::new();
        run_pvvep08_evo_forward(&view, &input, &mut scratch).expect("evo forward")
    };

    let out0 = run(&e_ind_zero);
    let out1 = run(&e_ind_live);
    let mut max_diff = 0.0_f32;
    for i in 0..seq_len {
        for a in 0..20 {
            max_diff = max_diff.max((out1.h_i[i][a] - out0.h_i[i][a]).abs());
        }
    }
    assert!(
        max_diff > 0.05,
        "238D PVVEP08 must consume #34 e_ind_wtfree_f16 via [209..229) & 3ch boltz_gate_fc2 (max_diff={max_diff})"
    );
}

fn make_synthetic_buried_helix_sites(seq_len: usize) -> Vec<crate::epistasis::Indel3dAtomSite> {
    use crate::epistasis::{
        Indel3dAtomSite, IndelSsClass, OptionalUnitQ8, SiteFusionReliability, SiteMembraneContext,
        SiteStructuralConfidence,
    };
    (0..seq_len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 32")]
            let x = (i as f32) * 3.8;
            Indel3dAtomSite {
                ca_xyz: [x, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability {
                    hse_up: 12,
                    confidence: SiteStructuralConfidence::PredictedPlddt(90),
                    membrane: SiteMembraneContext::SOLUBLE,
                    circular_variance: OptionalUnitQ8::NONE,
                    patch_conservation: OptionalUnitQ8::NONE,
                },
                ss_class: IndelSsClass::HelixInterior,
                struct3d_info_unit: OptionalUnitQ8::NONE,
            }
        })
        .collect()
}

fn infer_synthetic_v8_with_indel_mode(
    seq_len: usize,
    wt_aa: &[u8],
    mode: crate::epistasis::Pvvep08IndelPhysMode,
) -> super::pvvep08_fusion::Pvvep08FusedOutput {
    use super::types::Pvvep08FusionMode;
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::EqualConvexLop,
        indel_phys_mode: mode,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 707,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8 view");
    assert_eq!(view.config().fusion.indel_phys_mode, mode);
    let coords = make_helical_coords(seq_len);
    let cmask = vec![true; seq_len];
    let plddt = vec![90.0_f32; seq_len];
    let shell = vec![12u8; seq_len * 20];
    let has_col = vec![true; seq_len];
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &cmask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: Some(&plddt),
            modality: PvvepStructureModality::AlphaFold,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [1.5, 2.0, 2.5, 3.0, 3.5],
            tier_neff: 120.0,
            tier_scalars: None,
            has_msa_col: &has_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: None,
    };
    let mut scratch = Pvvep07Scratch::new();
    infer_pvvep08(&view, &input, wt_aa, &mut scratch).expect("infer v8")
}

#[test]
fn test_pvvep08_indel_phys_mode_c1_vs_c2_wire_and_unified_mdi_dispatch() {
    use super::indel_scoring::score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d;
    use crate::epistasis::{
        Indel3dBundle, Pvvep08IndelPhysMode, score_pure_3d_indel_phys_nats_with_mode,
    };
    use crate::types::Residue;

    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod20"))
        .collect();
    let wt_res: Vec<Residue> = b"ACDEFGHIKLMNPQRS"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let fused_c1 =
        infer_synthetic_v8_with_indel_mode(seq_len, &wt_aa, Pvvep08IndelPhysMode::C1V721);
    let fused_c2 = infer_synthetic_v8_with_indel_mode(
        seq_len,
        &wt_aa,
        Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
    );
    let sites = make_synthetic_buried_helix_sites(seq_len);
    let wt_to_atom: Vec<Option<usize>> = (0..seq_len).map(Some).collect();
    let bundle = Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };

    let s_c1 = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &fused_c1,
        &wt_aa,
        (4, 5),
        b"",
        Some((&wt_res, &bundle)),
    );
    let s_c2 = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &fused_c2,
        &wt_aa,
        (4, 5),
        b"",
        Some((&wt_res, &bundle)),
    );
    let p_c1 = score_pure_3d_indel_phys_nats_with_mode(
        &wt_res,
        (4, 5),
        &[],
        &bundle,
        &fused_c1.c_3d,
        Pvvep08IndelPhysMode::C1V721,
    );
    let p_c2 = score_pure_3d_indel_phys_nats_with_mode(
        &wt_res,
        (4, 5),
        &[],
        &bundle,
        &fused_c2.c_3d,
        Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
    );
    assert!((p_c2 - p_c1).abs() > 1.0);
    assert!(((s_c2 - s_c1) - (p_c2 - p_c1)).abs() < 1e-6);
}
