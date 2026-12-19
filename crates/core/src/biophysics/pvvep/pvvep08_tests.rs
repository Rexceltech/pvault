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
        let mut hdr =
            bytemuck::pod_read_unaligned::<RawPvvep08Header>(&raw[..PVVEP08_HEADER_BYTES]);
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

    assert_hdr_mutation_rejected(&|h| h.fusion_mode = 4);
    assert_hdr_mutation_rejected(&|h| h.evo_use_blosum_pca4_edge = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[0] = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[1] = 1);
    assert_hdr_mutation_rejected(&|h| h.reserved[h.reserved.len() - 1] = 0xFF);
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
    let mut hdr =
        bytemuck::pod_read_unaligned::<RawPvvep08Header>(&bad_phys[..PVVEP08_HEADER_BYTES]);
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

#[test]
fn test_pvvep08_v81_header_validation_and_fail_closed_info_gain_bounds() {
    use super::pvvep08_format::{
        RawPvvep08Header, compute_pvvep08_header_crc32c, validate_pvvep08_bytes,
    };
    use super::types::{PVVEP08_HEADER_BYTES, PVVEP08_MAX_INFO_GAIN_NATS, Pvvep08FusionMode};

    assert_eq!(
        PVVEP08_MAX_INFO_GAIN_NATS.to_bits(),
        (20.0_f32).ln().to_bits()
    );

    // Valid mode-2 with (0.0, 0.0) equal prior and with (0.50, 0.87) r_evo = 1.74 and boundary ln(20)
    for (s3d_ig, evo_ig) in [
        (0.0_f32, 0.0_f32),
        (0.50_f32, 0.87_f32),
        (PVVEP08_MAX_INFO_GAIN_NATS, PVVEP08_MAX_INFO_GAIN_NATS),
    ] {
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            fusion_mode: Pvvep08FusionMode::FirstPrinciplesReliabilityV81,
            s3d_info_gain_nats: s3d_ig,
            evo_info_gain_nats: evo_ig,
            seed: 811,
            ..SyntheticPvvep08Spec::default()
        });
        let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("valid v8.1 header");
        assert_eq!(
            view.config().fusion.fusion_mode,
            Pvvep08FusionMode::FirstPrinciplesReliabilityV81
        );
        assert_eq!(
            view.config().fusion.s3d_info_gain_nats.to_bits(),
            s3d_ig.to_bits()
        );
        assert_eq!(
            view.config().fusion.evo_info_gain_nats.to_bits(),
            evo_ig.to_bits()
        );
    }

    let mutate_and_reject = |base: &[u8], mutate: &dyn Fn(&mut RawPvvep08Header), msg: &str| {
        let mut raw = base.to_vec();
        let mut hdr =
            bytemuck::pod_read_unaligned::<RawPvvep08Header>(&raw[..PVVEP08_HEADER_BYTES]);
        mutate(&mut hdr);
        raw[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let crc = compute_pvvep08_header_crc32c(&raw[..PVVEP08_HEADER_BYTES]);
        hdr.header_crc32c = crc;
        raw[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let aligned = super::format::AlignedPvvepBuf::from_slice(&raw);
        assert!(validate_pvvep08_bytes(aligned.as_bytes()).is_err(), "{msg}");
    };

    // Modes 0 and 1 must reject any non-zero bits at [324..332) (including -0.0).
    for mode in [
        Pvvep08FusionMode::EqualConvexLop,
        Pvvep08FusionMode::ShannonDivK1ConvexLop,
    ] {
        let base = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            fusion_mode: mode,
            seed: 812,
            ..SyntheticPvvep08Spec::default()
        });
        mutate_and_reject(
            base.as_bytes(),
            &|h| {
                h.s3d_info_gain_nats = 0.5;
                h.evo_info_gain_nats = 0.87;
            },
            "v8.0 mode must reject positive info_gain",
        );
        mutate_and_reject(
            base.as_bytes(),
            &|h| h.s3d_info_gain_nats = -0.0_f32,
            "v8.0 mode must reject -0.0 bits",
        );
    }

    // Mode 2 must reject half-zero, -0.0, negative, NaN, Inf, > ln(20), and fusion_mode=4.
    let base_v81 = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::FirstPrinciplesReliabilityV81,
        seed: 813,
        ..SyntheticPvvep08Spec::default()
    });
    let over_ln20 = f32::from_bits(PVVEP08_MAX_INFO_GAIN_NATS.to_bits() + 1);
    for (label, s3d_ig, evo_ig) in [
        ("half-zero evo", 0.5_f32, 0.0_f32),
        ("half-zero s3d", 0.0_f32, 0.5_f32),
        ("neg-zero s3d", -0.0_f32, 0.0_f32),
        ("neg-zero evo", 0.0_f32, -0.0_f32),
        ("negative", -0.1_f32, 0.5_f32),
        ("nan", f32::NAN, 0.5_f32),
        ("inf", f32::INFINITY, 0.5_f32),
        ("over ln20 s3d", over_ln20, 0.5_f32),
        ("over ln20 evo", 0.5_f32, over_ln20),
    ] {
        mutate_and_reject(
            base_v81.as_bytes(),
            &|h| {
                h.s3d_info_gain_nats = s3d_ig;
                h.evo_info_gain_nats = evo_ig;
            },
            label,
        );
    }
    mutate_and_reject(base_v81.as_bytes(), &|h| h.fusion_mode = 4, "mode=4");
    mutate_and_reject(base_v81.as_bytes(), &|h| h.reserved[179] = 1, "tail byte");
}

struct V81ScenarioParams<'a> {
    modality: PvvepStructureModality,
    plddt: Option<&'a [f32]>,
    coord_mask: &'a [bool],
    has_msa: bool,
    has_msa_col: &'a [bool],
    tier_neff: f32,
    shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
    s3d_info_gain_nats: f32,
    evo_info_gain_nats: f32,
}

fn run_v81_scenario(
    seq_len: usize,
    wt_aa: &[u8],
    params: &V81ScenarioParams<'_>,
) -> super::pvvep08_fusion::Pvvep08FusedOutput {
    use super::types::Pvvep08FusionMode;
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::FirstPrinciplesReliabilityV81,
        s3d_info_gain_nats: params.s3d_info_gain_nats,
        evo_info_gain_nats: params.evo_info_gain_nats,
        indel_phys_mode: crate::epistasis::Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 814,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8.1 view");
    let coords = make_helical_coords(seq_len);
    let shell = vec![12u8; seq_len * 20];
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: params.coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: params.plddt,
            modality: params.modality,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: params.has_msa.then_some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: params.shell_log1p_neff,
            tier_neff: params.tier_neff,
            tier_scalars: None,
            has_msa_col: params.has_msa_col,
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
    infer_pvvep08(&view, &input, wt_aa, &mut scratch).expect("infer v8.1")
}

#[test]
fn test_pvvep08_v81_reliability_fusion_crystal_viral_and_prior_ratio() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod20"))
        .collect();
    let all_true = vec![true; seq_len];

    // 1. Crystal + Deep vs Crystal + Shallow (N_eff = 2) with r_evo = 1.0 vs r_evo = 1.74
    let crys_deep_eq = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::Experimental,
            plddt: None,
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 200.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        },
    );
    let m_deep = 200.0_f64 / 208.0_f64;
    let exp_a_deep = 1.0_f64 / (1.0_f64 + m_deep);
    assert!((f64::from(crys_deep_eq.c_3d[0]) - 1.0).abs() < 1e-6);
    assert!((f64::from(crys_deep_eq.m_evo[0]) - m_deep).abs() < 1e-6);
    assert!((f64::from(crys_deep_eq.alpha_3d[0]) - exp_a_deep).abs() < 1e-6);
    assert!(
        (f64::from(crys_deep_eq.alpha_3d[0]) + f64::from(crys_deep_eq.beta_evo[0]) - 1.0).abs()
            < 1e-6
    );

    let crys_deep_174 = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::Experimental,
            plddt: None,
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 200.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.50,
            evo_info_gain_nats: 0.87,
        },
    );
    assert!(crys_deep_174.beta_evo[0] > crys_deep_eq.beta_evo[0]);
    let r_evo = f64::from(0.87_f32) / f64::from(0.50_f32);
    let exp_b_174 = (r_evo * m_deep) / (1.0 + r_evo * m_deep);
    assert!((f64::from(crys_deep_174.beta_evo[0]) - exp_b_174).abs() < 1e-6);

    let crys_shallow = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::Experimental,
            plddt: None,
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 2.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.50,
            evo_info_gain_nats: 0.87,
        },
    );
    assert!((f64::from(crys_shallow.m_evo[0]) - 0.2_f64).abs() < 1e-6);
    assert!(crys_shallow.alpha_3d[0] > crys_shallow.beta_evo[0]);

    // 2. Viral >90%-ID clade: tier_neff = 1.0, n_div = 25.0 (Shell 0 weight 0.05 => expm1(s0) = 500 => s0 = ln(501))
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ln(501) ~= 6.216 fits in f32"
    )]
    let s0 = (501.0_f64).ln() as f32;
    let viral = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::Experimental,
            plddt: None,
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 1.0,
            shell_log1p_neff: [s0, 0.0, 0.0, 0.0, 0.0],
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        },
    );
    let exp_viral_m = 25.0_f64 / 33.0_f64;
    assert!((f64::from(viral.m_evo[0]) - exp_viral_m).abs() < 1e-5);
}

#[test]
fn test_pvvep08_v81_reliability_fusion_plddt_monotonicity_and_modality_none() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod20"))
        .collect();
    let all_true = vec![true; seq_len];

    // 1. Monotonicity across pLDDT in {0, 30, 40, 40.1, 41.0, 41.5, 55, 70, 90} for --3d-only (m_evo = 0)
    let plddts = [
        0.0_f32, 30.0, 40.0, 40.1, 41.0, 41.5, 55.0, 70.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0,
        90.0, 90.0,
    ];
    let af_3d_only = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddts),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        },
    );
    assert_eq!(af_3d_only.c_3d[0], 0.0);
    assert_eq!(af_3d_only.c_3d[2], 0.0);
    assert!(af_3d_only.c_3d[3] > 0.0);
    assert!((af_3d_only.c_3d[6] - 0.5).abs() < 1e-6);
    assert_eq!(af_3d_only.c_3d[7], 1.0);
    assert!((af_3d_only.alpha_3d[0] - 0.005).abs() < 1e-6);
    assert!((af_3d_only.alpha_3d[1] - 0.0375).abs() < 1e-6);
    assert!((af_3d_only.alpha_3d[2] - 0.05).abs() < 1e-6);
    assert!((af_3d_only.alpha_3d[3] - 0.05).abs() < 1e-6);
    assert!((af_3d_only.alpha_3d[5] - 0.05).abs() < 1e-6);
    for idx in 1..9 {
        assert!(af_3d_only.alpha_3d[idx] >= af_3d_only.alpha_3d[idx - 1]);
    }

    // 2. PvvepStructureModality::None abstains completely; low-pLDDT + deep MSA gives 100% weight to Evo
    let plddt_idr = vec![30.0_f32; seq_len];
    let none_mod = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::None,
            plddt: Some(&plddt_idr),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        },
    );
    assert!(none_mod.c_3d.iter().all(|&c| c == 0.0));
    assert!(none_mod.alpha_3d.iter().all(|&a| a == 0.0));

    let idr_with_msa = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddt_idr),
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 72.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.50,
            evo_info_gain_nats: 0.87,
        },
    );
    assert!(idr_with_msa.alpha_3d.iter().all(|&a| a == 0.0));
    assert!(
        idr_with_msa
            .beta_evo
            .iter()
            .all(|&b| (f64::from(b) - 72.0 / 80.0).abs() < 1e-6)
    );
}

#[test]
fn test_pvvep08_v81_reliability_fusion_orphan_idr_sigma_and_indels() {
    use super::indel_scoring::score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d;
    use crate::epistasis::{
        Indel3dBundle, Pvvep08IndelPhysMode, score_pure_3d_indel_phys_nats_with_mode,
    };
    use crate::types::Residue;

    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod20"))
        .collect();
    let all_true = vec![true; seq_len];

    // 100%-IDR orphan (pLDDT = 30, N_eff = 0): c_3d == 0, alpha_3d == 0.0375, sigma_fused_nats active,
    // and phys3d abstains cleanly on indels!
    let plddt_idr = vec![30.0_f32; seq_len];
    let idr_orphan = run_v81_scenario(
        seq_len,
        &wt_aa,
        &V81ScenarioParams {
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddt_idr),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
            s3d_info_gain_nats: 0.50,
            evo_info_gain_nats: 0.87,
        },
    );
    assert!(idr_orphan.c_3d.iter().all(|&c| c == 0.0));
    assert!(
        idr_orphan
            .alpha_3d
            .iter()
            .all(|&a| (a - 0.0375).abs() < 1e-6)
    );
    assert!(idr_orphan.beta_evo.iter().all(|&b| b == 0.0));
    let mut manual_var_sum = 0.0_f64;
    for row in &idr_orphan.cond_fused_nats {
        let mean = row.iter().sum::<f64>() / 20.0;
        manual_var_sum += row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 20.0;
    }
    let expected_sigma = ((manual_var_sum / (seq_len as f64)) + f64::from(idr_orphan.rms_eps))
        .sqrt()
        .max(f64::from(idr_orphan.rms_min_scale));
    assert!((idr_orphan.sigma_fused_nats() - expected_sigma).abs() < 1e-12);

    let wt_res: Vec<Residue> = b"ACDEFGHIKLMNPQRS"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let sites = make_synthetic_buried_helix_sites(seq_len);
    let wt_to_atom: Vec<Option<usize>> = (0..seq_len).map(Some).collect();
    let bundle = Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let p3d_idr = score_pure_3d_indel_phys_nats_with_mode(
        &wt_res,
        (4, 5),
        &[],
        &bundle,
        &idr_orphan.c_3d,
        Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
    );
    assert_eq!(p3d_idr, 0.0);
    let indel_with_3d = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &idr_orphan,
        &wt_aa,
        (4, 5),
        b"",
        Some((&wt_res, &bundle)),
    );
    let indel_no_3d = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &idr_orphan,
        &wt_aa,
        (4, 5),
        b"",
        None,
    );
    assert!((indel_with_3d - indel_no_3d).abs() < 1e-12);
}

#[test]
fn test_pvvep08_v80_modes_zero_ulp_legacy_preservation() {
    use super::types::Pvvep08FusionMode;
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod20"))
        .collect();
    let coords = make_helical_coords(seq_len);
    let cmask = vec![true; seq_len];
    let plddt: Vec<f32> = (0..seq_len).map(|i| 25.0 + (i as f32) * 5.0).collect();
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
            shell_log1p_neff: [1.0, 1.5, 2.0, 2.5, 3.0],
            tier_neff: 50.0,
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

    for mode in [
        Pvvep08FusionMode::EqualConvexLop,
        Pvvep08FusionMode::ShannonDivK1ConvexLop,
    ] {
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            fusion_mode: mode,
            seed: 800,
            ..SyntheticPvvep08Spec::default()
        });
        // Bytes [324..332) MUST be exact zero in v8.0 binaries
        assert_eq!(&buf.as_bytes()[324..332], &[0u8; 8]);
        let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8.0 view");
        let mut scratch = Pvvep07Scratch::new();
        let fused = infer_pvvep08(&view, &input, &wt_aa, &mut scratch).expect("infer v8.0");
        // Verify exact legacy c_3d = pLDDT / 100.0 (NOT v8.1 [40, 70] ramp)
        for (i, &p) in plddt.iter().enumerate() {
            let expected_c3d = (p / 100.0_f32).clamp(0.0, 1.0);
            assert_eq!(fused.c_3d[i].to_bits(), expected_c3d.to_bits());
        }
        // Verify exact legacy sigma_fused_nats() weighted by max(c_3d, m_evo)
        let mut w_sum = 0.0_f64;
        let mut w_var = 0.0_f64;
        for i in 0..seq_len {
            let wi = f64::from(fused.c_3d[i]).max(f64::from(fused.m_evo[i]));
            let row = &fused.cond_fused_nats[i];
            let mean = row.iter().sum::<f64>() / 20.0;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 20.0;
            w_sum += wi;
            w_var += wi * var;
        }
        let expected_sigma = ((w_var / w_sum) + f64::from(fused.rms_eps))
            .sqrt()
            .max(f64::from(fused.rms_min_scale));
        assert_eq!(fused.sigma_fused_nats().to_bits(), expected_sigma.to_bits());
    }
}

struct GoldenV81Expected {
    c3: [f64; 8],
    me: [f64; 8],
    a3: [f64; 8],
    be: [f64; 8],
    de_0_1: f64,
    de_4_7: f64,
    sigma: f64,
}

fn make_golden_v81_tower(h: &[[f32; 20]]) -> super::kernel_v2::Pvvep07TowerOutput {
    use super::features::DualGraphTensors;
    const L: usize = 8;
    const K: usize = 2;
    super::kernel_v2::Pvvep07TowerOutput {
        seq_len: L,
        k_neighbors: K,
        h_i: h.to_vec(),
        j_ij: vec![0.0_f32; L * K * 400],
        hopfield: None,
        indel_hmm_logits: vec![[0.0_f32; 4]; L],
        ins_aa_logits: vec![[0.0_f32; 20]; L],
        graph: DualGraphTensors {
            seq_len: L,
            k_neighbors: K,
            nbr_idx: vec![0u32; L * K],
            edge_mask: vec![false; L * K],
            has_3d_edge: vec![false; L * K],
            rev_edge_slot: vec![-1i16; L * K],
            apc_mi_val: vec![0.0_f32; L * K],
        },
    }
}

fn make_golden_v81_fields() -> (Vec<[f32; 20]>, Vec<[f32; 20]>) {
    let mut h3 = vec![[0.0_f32; 20]; 8];
    let mut he = vec![[0.0_f32; 20]; 8];
    for i in 0..8 {
        for a in 0..20 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_precision_loss,
                reason = "small bounded deterministic test fixture values"
            )]
            {
                h3[i][a] = (((i * 17 + a * 31) % 23) as f64 * 0.07 - 0.77) as f32;
                he[i][a] = (((i * 13 + a * 29 + 7) % 19) as f64 * 0.09 - 0.81) as f32;
            }
        }
    }
    (h3, he)
}

fn assert_v81_golden_case(
    out: &super::pvvep08_fusion::Pvvep08FusedOutput,
    exp: &GoldenV81Expected,
) {
    for i in 0..8 {
        assert!((f64::from(out.c_3d[i]) - exp.c3[i]).abs() < 1e-6);
        assert!((f64::from(out.m_evo[i]) - exp.me[i]).abs() < 1e-6);
        assert!((f64::from(out.alpha_3d[i]) - exp.a3[i]).abs() < 1e-6);
        assert!((f64::from(out.beta_evo[i]) - exp.be[i]).abs() < 1e-6);
    }
    assert!((out.fused_single_de_nats[0][1] - exp.de_0_1).abs() < 1e-6);
    assert!((out.fused_single_de_nats[4][7] - exp.de_4_7).abs() < 1e-6);
    assert!((out.sigma_fused_nats() - exp.sigma).abs() < 1e-6);
}

fn run_golden_v81_case(
    modality: PvvepStructureModality,
    plddt: Option<&[f32]>,
    evo_params: Option<(f32, [f32; NUM_PHYLO_SHELLS_V4])>,
) -> super::pvvep08_fusion::Pvvep08FusedOutput {
    use super::pvvep08_format::Pvvep08FusionConfig;
    use super::pvvep08_fusion::fuse_pvvep08_towers;
    use super::types::Pvvep08FusionMode;
    use crate::epistasis::Pvvep08IndelPhysMode;

    const L: usize = 8;
    let wt_aa: [u8; L] = [0, 1, 2, 3, 4, 5, 6, 7];
    let (h3, he) = make_golden_v81_fields();
    let coords = make_helical_coords(L);
    let cv = [true, true, true, true, true, true, true, false];
    let hmc = [true, true, false, false, true, true, false, true];
    let shell = vec![12u8; L * 20];
    let cfg = Pvvep08FusionConfig {
        fusion_mode: Pvvep08FusionMode::FirstPrinciplesReliabilityV81,
        indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
        s3d_potts_temp: 1.25_f32,
        evo_potts_temp: 0.90_f32,
        rms_eps: 1.0e-6_f32,
        rms_min_scale: 1.0e-3_f32,
        fusion_indel_phys3d_alpha: 0.0_f32,
        s3d_info_gain_nats: 0.50_f32,
        evo_info_gain_nats: 0.87_f32,
        ..Pvvep08FusionConfig::default()
    };
    let input = Pvvep07ProteinInput {
        seq_len: L,
        crop_start: 0,
        orig_len: L,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &cv,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt,
            modality,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: evo_params.map(|(tier_neff, shell_log1p_neff)| Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff,
            tier_neff,
            tier_scalars: None,
            has_msa_col: &hmc,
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
    let evo_t = evo_params.map(|_| make_golden_v81_tower(&he));
    fuse_pvvep08_towers(Some(make_golden_v81_tower(&h3)), evo_t, &wt_aa, &input, cfg)
        .expect("golden v8.1 fuse")
}

#[test]
fn test_pvvep08_v81_python_rust_golden_numerical_parity() {
    // Shared verbatim with `test_v81_fusion_parity.py::test_v81_python_rust_golden_numerical_parity`.
    let plddt_mixed = [30.0_f32, 40.0, 40.5, 41.5, 55.0, 70.0, 90.0, 90.0];
    let plddt_idr = [30.0_f32; 8];

    // Case 1: af2_mixed_r174
    let out1 = run_golden_v81_case(
        PvvepStructureModality::AlphaFold,
        Some(&plddt_mixed),
        Some((12.0, [0.0, 1.0, 2.0, 0.5, 0.0])),
    );
    assert_v81_golden_case(
        &out1,
        &GoldenV81Expected {
            c3: [0.0, 0.0, 0.016_666_7, 0.05, 0.5, 1.0, 1.0, 0.0],
            me: [0.6, 0.6, 0.0, 0.0, 0.6, 0.6, 0.0, 0.6],
            a3: [0.0, 0.0, 0.05, 0.05, 0.194_300_5, 0.489_236_8, 1.0, 0.0],
            be: [0.6, 0.6, 0.0, 0.0, 0.405_699_5, 0.510_763_2, 0.0, 0.6],
            de_0_1: 0.600_000_047_7,
            de_4_7: 0.457_150_272_8,
            sigma: 0.325_565_833_5,
        },
    );

    // Case 2: orphan_idr_30
    let out2 = run_golden_v81_case(PvvepStructureModality::AlphaFold, Some(&plddt_idr), None);
    assert_v81_golden_case(
        &out2,
        &GoldenV81Expected {
            c3: [0.0; 8],
            me: [0.0; 8],
            a3: [0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0],
            be: [0.0; 8],
            de_0_1: 0.016_800_000_3,
            de_4_7: 0.002_099_999_9,
            sigma: 0.013_940_161_8,
        },
    );

    // Case 3: viral_clade_crys
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ln(501) fits cleanly in f32"
    )]
    let s0 = (501.0_f64).ln() as f32;
    let out3 = run_golden_v81_case(
        PvvepStructureModality::Experimental,
        None,
        Some((1.0, [s0, 0.0, 0.0, 0.0, 0.0])),
    );
    assert_v81_golden_case(
        &out3,
        &GoldenV81Expected {
            c3: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            me: [
                0.757_575_8,
                0.757_575_8,
                0.0,
                0.0,
                0.757_575_8,
                0.757_575_8,
                0.0,
                0.757_575_8,
            ],
            a3: [
                0.431_372_6,
                0.431_372_6,
                1.0,
                1.0,
                0.431_372_6,
                0.431_372_6,
                1.0,
                0.0,
            ],
            be: [
                0.568_627_5,
                0.568_627_5,
                0.0,
                0.0,
                0.568_627_5,
                0.568_627_5,
                0.0,
                0.757_575_8,
            ],
            de_0_1: 0.761_882_398_8,
            de_4_7: 0.649_647_090_9,
            sigma: 0.360_493_622_0,
        },
    );
}

#[test]
fn test_pvvep08_v82_header_wire_validation_and_fail_closed() {
    use super::pvvep08_format::{
        Pvvep08WeightsView, RawPvvep08Header, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
        compute_pvvep08_header_crc32c, validate_pvvep08_bytes,
    };
    use super::types::{PVVEP08_HEADER_BYTES, PVVEP08_MAX_INFO_GAIN_NATS, Pvvep08FusionMode};

    assert_eq!(
        Pvvep08FusionMode::from_u8(3),
        Some(Pvvep08FusionMode::AdditiveBayesianPoeV82)
    );
    assert_eq!(Pvvep08FusionMode::from_u8(4), None);

    // Valid mode 3 with locked PoE-F1 (+0.0, +0.0) and custom (0.50, 0.87) and (ln(20), ln(20))
    for (s3d_ig, evo_ig) in [
        (0.0_f32, 0.0_f32),
        (0.50_f32, 0.87_f32),
        (PVVEP08_MAX_INFO_GAIN_NATS, PVVEP08_MAX_INFO_GAIN_NATS),
    ] {
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            s3d_info_gain_nats: s3d_ig,
            evo_info_gain_nats: evo_ig,
            seed: 821,
            ..SyntheticPvvep08Spec::default()
        });
        let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("valid v8.2 binary");
        assert_eq!(
            view.config().fusion.fusion_mode,
            Pvvep08FusionMode::AdditiveBayesianPoeV82
        );
        assert_eq!(
            view.config().fusion.s3d_info_gain_nats.to_bits(),
            s3d_ig.to_bits()
        );
        assert_eq!(
            view.config().fusion.evo_info_gain_nats.to_bits(),
            evo_ig.to_bits()
        );
    }

    let mutate_and_reject = |base: &[u8], mutate: &dyn Fn(&mut RawPvvep08Header), label: &str| {
        let mut raw = base.to_vec();
        let mut hdr =
            bytemuck::pod_read_unaligned::<RawPvvep08Header>(&raw[..PVVEP08_HEADER_BYTES]);
        mutate(&mut hdr);
        hdr.header_crc32c = compute_pvvep08_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let aligned = AlignedPvvepBuf::from_slice(&raw);
        assert!(
            validate_pvvep08_bytes(aligned.as_bytes()).is_err(),
            "expected v8.2 rejection for {label}"
        );
    };

    let base_v82 = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        seed: 822,
        ..SyntheticPvvep08Spec::default()
    });
    let over_ln20 = f32::from_bits(PVVEP08_MAX_INFO_GAIN_NATS.to_bits() + 1);
    for (label, s3d_ig, evo_ig) in [
        ("half-zero evo", 0.5_f32, 0.0_f32),
        ("half-zero s3d", 0.0_f32, 0.5_f32),
        ("neg-zero s3d", -0.0_f32, 0.0_f32),
        ("neg-zero evo", 0.0_f32, -0.0_f32),
        ("negative", -0.1_f32, 0.5_f32),
        ("nan", f32::NAN, 0.5_f32),
        ("inf", f32::INFINITY, 0.5_f32),
        ("over ln20 s3d", over_ln20, 0.5_f32),
        ("over ln20 evo", 0.5_f32, over_ln20),
    ] {
        mutate_and_reject(
            base_v82.as_bytes(),
            &|h| {
                h.s3d_info_gain_nats = s3d_ig;
                h.evo_info_gain_nats = evo_ig;
            },
            label,
        );
    }
    mutate_and_reject(base_v82.as_bytes(), &|h| h.fusion_mode = 4, "mode=4");
    mutate_and_reject(base_v82.as_bytes(), &|h| h.fusion_mode = 255, "mode=255");
}

struct V82ScenarioParams<'a> {
    fusion_mode: super::types::Pvvep08FusionMode,
    include_s3d: bool,
    include_evo: bool,
    modality: PvvepStructureModality,
    plddt: Option<&'a [f32]>,
    coord_mask: &'a [bool],
    has_msa_col: &'a [bool],
    tier_neff: f32,
    shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
    tier_scalars: Option<&'a [f32]>,
    s3d_info_gain_nats: f32,
    evo_info_gain_nats: f32,
}

fn run_v82_scenario(
    params: &V82ScenarioParams<'_>,
) -> Result<super::pvvep08_fusion::Pvvep08FusedOutput, super::types::PvvepError> {
    use super::pvvep08_format::Pvvep08FusionConfig;
    use super::pvvep08_fusion::fuse_pvvep08_towers;
    use crate::epistasis::Pvvep08IndelPhysMode;

    let seq_len = params.coord_mask.len();
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod 20 fits u8"))
        .collect();
    let (h3_base, he_base) = make_golden_v81_fields();
    let h3: Vec<[f32; 20]> = (0..seq_len).map(|i| h3_base[i % h3_base.len()]).collect();
    let he: Vec<[f32; 20]> = (0..seq_len).map(|i| he_base[i % he_base.len()]).collect();
    let make_tower = |h: &[[f32; 20]]| {
        use super::features::DualGraphTensors;
        const K: usize = 2;
        super::kernel_v2::Pvvep07TowerOutput {
            seq_len,
            k_neighbors: K,
            h_i: h.to_vec(),
            j_ij: vec![0.0_f32; seq_len * K * 400],
            hopfield: None,
            indel_hmm_logits: vec![[0.0_f32; 4]; seq_len],
            ins_aa_logits: vec![[0.0_f32; 20]; seq_len],
            graph: DualGraphTensors {
                seq_len,
                k_neighbors: K,
                nbr_idx: vec![0u32; seq_len * K],
                edge_mask: vec![false; seq_len * K],
                has_3d_edge: vec![false; seq_len * K],
                rev_edge_slot: vec![-1i16; seq_len * K],
                apc_mi_val: vec![0.0_f32; seq_len * K],
            },
        }
    };
    let coords = make_helical_coords(seq_len);
    // Single-AA conserved profile for fallback test (site i puts all 255 weight on AA 0 -> cons = 1.0)
    let mut shell = vec![0u8; seq_len * 20];
    for i in 0..seq_len {
        shell[i * 20] = 255;
    }
    let cfg = Pvvep08FusionConfig {
        fusion_mode: params.fusion_mode,
        indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
        s3d_potts_temp: 1.25_f32,
        evo_potts_temp: 0.90_f32,
        rms_eps: 1.0e-6_f32,
        rms_min_scale: 1.0e-3_f32,
        fusion_indel_phys3d_alpha: 0.0_f32,
        s3d_info_gain_nats: params.s3d_info_gain_nats,
        evo_info_gain_nats: params.evo_info_gain_nats,
        ..Pvvep08FusionConfig::default()
    };
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: params.include_s3d.then_some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: params.coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: params.plddt,
            modality: params.modality,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: params.include_evo.then_some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: params.shell_log1p_neff,
            tier_neff: params.tier_neff,
            tier_scalars: params.tier_scalars,
            has_msa_col: params.has_msa_col,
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
    let s3d_t = params.include_s3d.then(|| make_tower(&h3));
    let evo_t = params.include_evo.then(|| make_tower(&he));
    fuse_pvvep08_towers(s3d_t, evo_t, &wt_aa, &input, cfg)
}

fn make_v82_dual_tier_scalars() -> [f32; 32] {
    [
        0.9,
        0.0,
        0.0,
        0.0,
        0.1,
        1.0,
        0.1,
        0.0,
        0.8,
        0.0,
        0.1,
        0.0,
        0.5,
        0.0,
        1.0,
        0.0,
        0.5,
        1.0,
        0.1,
        0.0,
        0.6,
        0.4,
        0.2,
        0.0,
        0.6,
        0.2,
        0.1,
        0.0,
        0.5,
        f32::NAN,
        0.1,
        0.0,
    ]
}

#[test]
fn test_pvvep08_v82_poe_dual_deep_shallow_and_gap_guard() {
    use super::types::Pvvep08FusionMode;

    let all_t = [true; 8];
    let plddt_dual = [90.0_f32, 30.0, 35.0, 90.0, 90.0, 55.0, 70.0, 90.0];
    let ts_dual = make_v82_dual_tier_scalars();

    // Regimes 1, 2, 3 & 9 (gap_frac == 1.0 guard): Dual deep MSA
    let out_deep = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_dual),
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 10_000.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 dual deep");
    assert!(((out_deep.alpha_3d[0] + out_deep.beta_evo[0]) - 1.0_f32).abs() < 1e-6);
    assert_eq!(out_deep.alpha_3d[1], 0.0_f32);
    assert!((out_deep.beta_evo[1] - 0.25_f32).abs() < 2e-3);
    assert_eq!(out_deep.alpha_3d[2], 0.0_f32);
    assert!((out_deep.beta_evo[2] - 0.50_f32).abs() < 2e-3);
    // Regime 9: gap_frac == 1.0 (site 3) & NaN div_rate (site 7) match div_rate == 1.0 (site 4)
    assert_eq!(
        out_deep.alpha_3d[3].to_bits(),
        out_deep.alpha_3d[4].to_bits()
    );
    assert_eq!(
        out_deep.beta_evo[3].to_bits(),
        out_deep.beta_evo[4].to_bits()
    );
    assert_eq!(
        out_deep.alpha_3d[7].to_bits(),
        out_deep.alpha_3d[4].to_bits()
    );
    for i in 0..8 {
        assert!(out_deep.alpha_3d[i] >= 0.0 && out_deep.beta_evo[i] >= 0.0);
        assert!(out_deep.alpha_3d[i] + out_deep.beta_evo[i] <= 1.0 + 1e-6);
    }

    // Regime 4: Dual folded + shallow MSA (N_eff = 2 -> m_evo = 0.2, smooth, no blow-up)
    let out_shallow = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 2.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 shallow");
    assert!(((out_shallow.alpha_3d[0] + out_shallow.beta_evo[0]) - 1.0_f32).abs() < 1e-6);
    assert!((out_shallow.alpha_3d[0] - (1.0_f32 / 1.2_f32)).abs() < 1e-6);
    assert!((out_shallow.beta_evo[0] - (0.2_f32 / 1.2_f32)).abs() < 1e-6);
}

#[test]
fn test_pvvep08_v82_poe_orphan_3d_msa_and_non_overlapping() {
    use super::types::Pvvep08FusionMode;

    let all_t = [true; 8];
    let all_f = [false; 8];
    let plddt_dual = [90.0_f32, 30.0, 35.0, 90.0, 90.0, 55.0, 70.0, 90.0];
    let ts_dual = make_v82_dual_tier_scalars();

    // Regimes 5 & 6: Dual DeNovo orphan (N_eff = 0) and 3D-only MUST be 0-ULP bit-identical to v8.1!
    for include_evo in [true, false] {
        let mut p = V82ScenarioParams {
            fusion_mode: Pvvep08FusionMode::FirstPrinciplesReliabilityV81,
            include_s3d: true,
            include_evo,
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddt_dual),
            coord_mask: &all_t,
            has_msa_col: &all_f,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
            tier_scalars: Some(&ts_dual),
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        };
        let v81 = run_v82_scenario(&p).expect("v8.1 orphan/3d-only");
        p.fusion_mode = Pvvep08FusionMode::AdditiveBayesianPoeV82;
        let v82 = run_v82_scenario(&p).expect("v8.2 orphan/3d-only");
        for i in 0..8 {
            assert_eq!(v82.c_3d[i].to_bits(), v81.c_3d[i].to_bits());
            assert_eq!(v82.m_evo[i].to_bits(), v81.m_evo[i].to_bits());
            assert_eq!(v82.alpha_3d[i].to_bits(), v81.alpha_3d[i].to_bits());
            assert_eq!(v82.beta_evo[i].to_bits(), v81.beta_evo[i].to_bits());
        }
        assert_eq!(
            v82.sigma_fused_nats().to_bits(),
            v81.sigma_fused_nats().to_bits()
        );
    }

    // Regime 7: MSA-only deep & shallow (no blow-up, cons_site applied)
    for (neff, exp_m) in [(200.0_f32, 200.0_f32 / 208.0_f32), (2.0_f32, 0.2_f32)] {
        let msa_only = run_v82_scenario(&V82ScenarioParams {
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            include_s3d: false,
            include_evo: true,
            modality: PvvepStructureModality::None,
            plddt: None,
            coord_mask: &all_f,
            has_msa_col: &all_t,
            tier_neff: neff,
            shell_log1p_neff: [0.0; 5],
            tier_scalars: Some(&ts_dual),
            s3d_info_gain_nats: 0.0,
            evo_info_gain_nats: 0.0,
        })
        .expect("v8.2 msa-only");
        assert!((msa_only.beta_evo[0] - exp_m).abs() < 1e-6);
        assert!((msa_only.beta_evo[1] - exp_m * (1.0_f32 - 0.5_f32 * exp_m)).abs() < 1e-6);
        assert!(msa_only.alpha_3d.iter().all(|&a| a == 0.0_f32));
    }

    // Regime 10: Non-overlapping 3D + MSA domains -> max_sum == 1.0 -> norm == 1.0 (NOT 0.5!)
    let non_ov = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &[true, true, true, true, false, false, false, false],
        has_msa_col: &[false, false, false, false, true, true, true, true],
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 non-overlapping");
    for i in 0..4 {
        assert_eq!(non_ov.alpha_3d[i], 1.0_f32);
        assert_eq!(non_ov.beta_evo[i], 0.0_f32);
    }
    assert!(
        (non_ov.beta_evo[5] - (200.0 / 208.0) * (1.0 - 0.5 * (200.0 / 208.0) * 0.4)).abs() < 1e-6
    );
}

#[test]
fn test_pvvep08_v82_poe_idr_continuity_fallback_and_shape_guard() {
    use super::types::{Pvvep08FusionMode, PvvepError};

    let all_t = [true; 8];
    let all_f = [false; 8];
    // Regime 8: 100%-IDR orphan continuous across pLDDT=40, sigma finite, c_3d==0 at pLDDT<=40
    let plddt_ramp = [0.0_f32, 30.0, 40.0, 40.1, 41.5, 55.0, 70.0, 90.0];
    let ramp_out = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_ramp),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 ramp");
    assert_eq!(ramp_out.c_3d[2], 0.0_f32);
    assert!(ramp_out.c_3d[3] > 0.0_f32);
    assert!((ramp_out.alpha_3d[2] - 0.05_f32).abs() < 1e-6);
    assert!((ramp_out.alpha_3d[3] - 0.05_f32).abs() < 1e-6);
    for i in 1..8 {
        assert!(ramp_out.alpha_3d[i] >= ramp_out.alpha_3d[i - 1]);
    }
    let idr_all = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&[30.0_f32; 8]),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 100%-IDR");
    assert!(idr_all.c_3d.iter().all(|&c| c == 0.0_f32));
    assert!(idr_all.sigma_fused_nats().is_finite() && idr_all.sigma_fused_nats() > 1.0e-2);

    // Regime 11: tier_scalars == None falls back to compute_v5_shell_conservation + shape guard
    let fb_out = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 200.0,
        shell_log1p_neff: [2.0; 5],
        tier_scalars: None,
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("v8.2 None fallback");
    assert!(((fb_out.alpha_3d[0] + fb_out.beta_evo[0]) - 1.0_f32).abs() < 1e-6);

    let bad_ts = [0.0_f32; 12];
    let err = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&bad_ts),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect_err("wrong tier_scalars len must fail closed");
    assert!(matches!(
        err,
        PvvepError::FeatureShapeMismatch {
            field: "evo_msa.tier_scalars",
            actual: 12,
            expected: 32,
        }
    ));
}

fn make_golden_v82_tier_scalars() -> [f32; 32] {
    [
        0.9,
        0.0,
        0.0,
        0.0,
        0.1,
        1.0,
        0.1,
        0.0,
        0.8,
        0.0,
        0.1,
        0.0,
        0.5,
        0.2,
        0.0,
        0.0,
        0.5,
        0.0,
        1.0,
        0.0,
        0.6,
        0.4,
        0.2,
        0.0,
        0.5,
        0.1,
        0.0,
        0.0,
        0.2,
        f32::NAN,
        0.1,
        0.0,
    ]
}

#[test]
fn test_pvvep08_v82_python_rust_golden_case1_dual_poe_f1() {
    use super::types::Pvvep08FusionMode;

    // Shared verbatim with `test_v82_poe_fusion_parity.py::test_v82_python_rust_golden_numerical_parity`.
    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];
    let hmc1 = [true, true, true, false, true, true, false, true];
    let plddt1 = [90.0_f32, 30.0, 35.0, 40.0, 55.0, 70.0, 90.0, 90.0];

    let out1 = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt1),
        coord_mask: &cv1,
        has_msa_col: &hmc1,
        tier_neff: 200.0,
        shell_log1p_neff: [0.0, 1.0, 2.0, 0.5, 0.0],
        tier_scalars: Some(&ts1),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("golden v8.2 case 1");
    assert_v81_golden_case(
        &out1,
        &GoldenV81Expected {
            c3: [1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0],
            me: [
                0.961_538_4,
                0.961_538_4,
                0.961_538_4,
                0.0,
                0.961_538_4,
                0.961_538_4,
                0.0,
                0.961_538_4,
            ],
            a3: [
                0.509_804_0,
                0.0,
                0.0,
                0.025_490_2,
                0.132_352_9,
                0.411_764_7,
                0.509_804_0,
                0.0,
            ],
            be: [
                0.490_196_1,
                0.254_524_9,
                0.490_196_1,
                0.0,
                0.254_524_9,
                0.395_927_6,
                0.0,
                0.254_524_9,
            ],
            de_0_1: 0.718_588_263_3,
            de_4_7: 0.287_389_142_3,
            sigma: 0.237_718_301_4,
        },
    );
}

#[test]
fn test_pvvep08_v82_python_rust_golden_case2_dual_shallow_r174() {
    use super::types::Pvvep08FusionMode;

    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];
    let hmc1 = [true, true, true, false, true, true, false, true];
    let plddt1 = [90.0_f32, 30.0, 35.0, 40.0, 55.0, 70.0, 90.0, 90.0];

    let out2 = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt1),
        coord_mask: &cv1,
        has_msa_col: &hmc1,
        tier_neff: 2.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts1),
        s3d_info_gain_nats: 0.50,
        evo_info_gain_nats: 0.87,
    })
    .expect("golden v8.2 case 2");
    assert_v81_golden_case(
        &out2,
        &GoldenV81Expected {
            c3: [1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0],
            me: [0.2, 0.2, 0.2, 0.0, 0.2, 0.2, 0.0, 0.2],
            a3: [
                0.741_839_8,
                0.0,
                0.0,
                0.037_092_0,
                0.333_827_9,
                0.712_166_2,
                0.741_839_8,
                0.0,
            ],
            be: [
                0.258_160_2,
                0.232_344_2,
                0.258_160_2,
                0.0,
                0.232_344_2,
                0.247_833_8,
                0.0,
                0.232_344_2,
            ],
            de_0_1: 0.590_504_451_7,
            de_4_7: 0.274_272_993_2,
            sigma: 0.246_595_171_1,
        },
    );
}

#[test]
fn test_pvvep08_v82_python_rust_golden_non_overlap_and_orphan() {
    use super::types::Pvvep08FusionMode;

    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];

    let out3 = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &[true, true, true, true, false, false, false, false],
        has_msa_col: &[false, false, false, false, true, true, true, true],
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts1),
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("golden v8.2 case 3");
    assert_v81_golden_case(
        &out3,
        &GoldenV81Expected {
            c3: [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            me: [
                0.0,
                0.0,
                0.0,
                0.0,
                0.961_538_4,
                0.961_538_4,
                0.961_538_4,
                0.961_538_4,
            ],
            a3: [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            be: [
                0.0,
                0.0,
                0.0,
                0.0,
                0.499_260_4,
                0.776_627_2,
                0.915_310_6,
                0.499_260_4,
            ],
            de_0_1: 0.447_999_990_0,
            de_4_7: 0.549_186_407_8,
            sigma: 0.384_026_378_3,
        },
    );

    let out4 = run_v82_scenario(&V82ScenarioParams {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&[30.0_f32; 8]),
        coord_mask: &cv1,
        has_msa_col: &[false; 8],
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
        s3d_info_gain_nats: 0.0,
        evo_info_gain_nats: 0.0,
    })
    .expect("golden v8.2 case 4");
    assert_v81_golden_case(
        &out4,
        &GoldenV81Expected {
            c3: [0.0; 8],
            me: [0.0; 8],
            a3: [0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0],
            be: [0.0; 8],
            de_0_1: 0.016_800_000_3,
            de_4_7: 0.002_099_999_9,
            sigma: 0.013_940_161_8,
        },
    );
}

fn brute_force_sqrtw_epistasis(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    weights: &[f32],
    wt: &[u8],
    subs: &[(usize, u8)],
) -> f64 {
    let k = tower.k_neighbors;
    let mut j_epi = 0.0_f64;
    for &(pos_i, m_i_u8) in subs {
        let wi = weights[pos_i];
        if wi <= 0.0 {
            continue;
        }
        let sw_i = f64::from(wi).sqrt();
        let wt_i = usize::from(wt[pos_i]);
        let m_i = usize::from(m_i_u8);
        for s in 0..k {
            if !tower.graph.edge_mask[pos_i * k + s] {
                continue;
            }
            let pos_j = tower.graph.nbr_idx[pos_i * k + s] as usize;
            if pos_j == pos_i {
                continue;
            }
            let Some(&(_, m_j_u8)) = subs.iter().find(|&&(p, _)| p == pos_j) else {
                continue;
            };
            let wj = weights[pos_j];
            if wj <= 0.0 {
                continue;
            }
            let w_ij = sw_i * f64::from(wj).sqrt();
            let wt_j = usize::from(wt[pos_j]);
            let m_j = usize::from(m_j_u8);
            let base = (pos_i * k + s) * 400;
            let d_ep = f64::from(tower.j_ij[base + m_i * 20 + m_j])
                - f64::from(tower.j_ij[base + m_i * 20 + wt_j])
                - f64::from(tower.j_ij[base + wt_i * 20 + m_j])
                + f64::from(tower.j_ij[base + wt_i * 20 + wt_j]);
            j_epi += w_ij * d_ep;
        }
    }
    0.5 * j_epi
}

#[test]
fn test_pvvep08_eval_sqrtw_mm_epistasis_compact_vs_wide_exact_0ulp() {
    use super::features::DualGraphTensors;
    use super::kernel_v2::Pvvep07TowerOutput;
    use super::pvvep08_fusion::eval_sqrtw_mm_epistasis_raw_nats_f64;

    let seq_len = 80usize;
    let k = 4usize;
    let mut nbr_idx = vec![0u32; seq_len * k];
    let mut edge_mask = vec![false; seq_len * k];
    let mut j_ij = vec![0.0_f32; seq_len * k * 400];
    for i in 0..seq_len {
        let nbrs = [
            i.saturating_sub(2),
            (i + 1).min(seq_len - 1),
            (i + 3).min(seq_len - 1),
            (i + 67) % seq_len,
        ];
        for (s, &j) in nbrs.iter().enumerate() {
            if j != i {
                nbr_idx[i * k + s] = u32::try_from(j).expect("small index");
                edge_mask[i * k + s] = true;
                let base = (i * k + s) * 400;
                for a in 0..20 {
                    for b in 0..20 {
                        let seed = ((i * 31 + j * 17 + a * 7 + b * 13) % 97) as f32;
                        j_ij[base + a * 20 + b] = (seed - 48.0) * 0.01;
                    }
                }
            }
        }
    }
    let tower = Pvvep07TowerOutput {
        seq_len,
        k_neighbors: k,
        h_i: vec![[0.0_f32; 20]; seq_len],
        j_ij,
        hopfield: None,
        indel_hmm_logits: Vec::new(),
        ins_aa_logits: Vec::new(),
        graph: DualGraphTensors {
            seq_len,
            k_neighbors: k,
            nbr_idx,
            edge_mask,
            has_3d_edge: vec![false; seq_len * k],
            rev_edge_slot: vec![-1; seq_len * k],
            apc_mi_val: vec![0.0; seq_len * k],
        },
    };
    let wt: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let weights: Vec<f32> = (0..seq_len)
        .map(|i| {
            if i % 7 == 0 {
                0.0_f32
            } else {
                0.25 + 0.01 * (i % 10) as f32
            }
        })
        .collect();

    // Compact span (< 64) including duplicate pos (first-occurrence semantics) and zero-weight site
    let compact_subs = [(5, 3), (6, 9), (7, 11), (8, 2), (6, 15), (10, 4), (11, 1)];
    let got_compact = eval_sqrtw_mm_epistasis_raw_nats_f64(&tower, &weights, &wt, &compact_subs);
    let exp_compact = brute_force_sqrtw_epistasis(&tower, &weights, &wt, &compact_subs);
    assert_eq!(got_compact.to_bits(), exp_compact.to_bits());
    assert!(got_compact.abs() > 1e-6);

    // Wide sparse span (>= 64) exercising the non-compact fallback path
    let wide_subs = [(1, 4), (2, 12), (4, 8), (68, 9), (69, 3), (71, 17)];
    let got_wide = eval_sqrtw_mm_epistasis_raw_nats_f64(&tower, &weights, &wt, &wide_subs);
    let exp_wide = brute_force_sqrtw_epistasis(&tower, &weights, &wt, &wide_subs);
    assert_eq!(got_wide.to_bits(), exp_wide.to_bits());
    assert!(got_wide.abs() > 1e-6);
}
