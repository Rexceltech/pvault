//! Comprehensive unit & mathematical exactness tests for `PVVEP08` (`v8.2`):
//! wire header fail-closed guards, `Struct3dTowerV4` WT-free MJ+DSSP/Gly skips,
//! `EvoTowerV6` `238D` + BLOSUM62 PCA-4 `U^T J U` equivariance, 2-pass Additive Bayesian
//! `PoE-F1` fusion, and `< 1e-12` brute-force `E_w` verification across all 6
//! `sqrt(w_i w_j)` Hamiltonian sites.

use super::kernel_v2::{compute_blosum62_pca4_bilinear, transpose_pca4_4x4};
use super::pvvep08_fusion::compute_pvvep08_n_eff_div;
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
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        s3d_potts_temp: 1.35,
        evo_potts_temp: 2.15,
        ..SyntheticPvvep08Spec::default()
    });
    let proof = validate_pvvep08_bytes(buf.as_bytes()).expect("valid PVVEP08");
    let view = Pvvep08WeightsView::from_validated_bytes(buf.as_bytes(), proof)
        .expect("zero-copy PVVEP08 view");
    assert_eq!(
        view.config().fusion.fusion_mode,
        Pvvep08FusionMode::AdditiveBayesianPoeV82
    );
    assert!(view.config().evo.expect("evo cfg").use_blosum_pca4_edge);
    assert_eq!(view.config().evo.expect("evo cfg").node_in_dim, 238);
    assert_eq!(view.config().evo.expect("evo cfg").edge_in_dim, 91);

    // Every retired pre-PVVEP08 magic (PVVEP01..=PVVEP07) must fail closed immediately with
    // `PvvepError::RetiredFormat` and an actionable migration message — even for 256 B PVVEP01
    // headers or unaligned slices.
    for (retired, len) in [
        (*b"PVVEP01\0", 256usize),
        (*b"PVVEP02\0", 256usize),
        (*b"PVVEP03\0", 512usize),
        (*b"PVVEP04\0", 512usize),
        (*b"PVVEP05\0", 512usize),
        (*b"PVVEP06\0", 512usize),
        (*b"PVVEP07\0", 512usize),
    ] {
        let mut legacy = vec![0u8; len];
        legacy[..8].copy_from_slice(&retired);
        let err = validate_pvvep08_bytes(&legacy).expect_err("retired magic must fail closed");
        assert_eq!(err, PvvepError::RetiredFormat(retired));
        let msg = err.to_string();
        assert!(
            msg.contains("retired VEP wire format") && msg.contains("PVVEP08"),
            "missing actionable migration hint in: {msg}"
        );
    }

    // Unknown magic fails closed with `PvvepError::InvalidMagic`, and < 8 B fails with `BufferTooShort`.
    let mut unknown = vec![0u8; 512];
    unknown[..8].copy_from_slice(b"NOPE1234");
    assert_eq!(
        validate_pvvep08_bytes(&unknown),
        Err(PvvepError::InvalidMagic(*b"NOPE1234"))
    );
    assert!(matches!(
        validate_pvvep08_bytes(&unknown[..4]),
        Err(PvvepError::BufferTooShort {
            actual: 4,
            min_required: 512,
        })
    ));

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

    for bad_mode in [0u8, 1, 2, 4, 255] {
        assert_hdr_mutation_rejected(&|h| h.fusion_mode = bad_mode);
    }
    assert_hdr_mutation_rejected(&|h| h.evo_use_blosum_pca4_edge = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[0] = 2);
    assert_hdr_mutation_rejected(&|h| h.config_pad[1] = 1);
    assert_hdr_mutation_rejected(&|h| h.reserved[0] = 0x01);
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

    let mode = Pvvep08FusionMode::AdditiveBayesianPoeV82;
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

fn expected_durbin_lse_shift(fused: &Pvvep08FusedOutput, ds: usize, de: usize) -> f64 {
    let t3 = sanitize_potts_temp(fused.s3d_potts_temp);
    let te = sanitize_potts_temp(fused.evo_potts_temp);
    let mut acc = 0.0_f64;
    for i in ds..de {
        let mut row = [0.0_f64; 20];
        if let Some(c3) = fused.struct3d_cond_w.as_deref()
            && fused.alpha_3d[i] > 0.0
        {
            for a in 0..20 {
                row[a] += c3[i][a] / t3;
            }
        }
        if let Some(ce) = fused.evo_cond_w.as_deref()
            && fused.beta_evo[i] > 0.0
        {
            for a in 0..20 {
                row[a] += ce[i][a] / te;
            }
        }
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + row.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
        acc += lse - (20.0_f64).ln();
    }
    acc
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

    let mode = Pvvep08FusionMode::AdditiveBayesianPoeV82;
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
    let exp_del =
        bf_del_potts + expected_durbin_lse_shift(&fused_zero_hmm, 4, 8) + expected_hmm_del(4, 8);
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
    let exp_delins = (bf_fused(&seq_p4, &alive_p4) - e_wt)
        + expected_durbin_lse_shift(&fused_zero_hmm, 4, 7)
        + expected_hmm_del(4, 7);
    let got_delins =
        score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_zero_hmm, &wt_aa, (4, 8), &[alt_c]);
    assert!(
        (got_delins - exp_delins).abs() < 1e-8,
        "mode={mode:?} delins M x D mismatch: got={got_delins} exp={exp_delins}"
    );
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

    let mut fused =
        run_fused_v8_dual_for_mode(seq_len, &wt_aa, Pvvep08FusionMode::AdditiveBayesianPoeV82);
    if let Some(s) = fused.struct3d.as_mut() {
        s.indel_hmm_logits.fill([0.0_f32; 4]);
        snap_tower_to_dyadic_zero_sum(s);
        fused.struct3d_cond_w = Some(compute_pvvep08_tower_cond_w_f64(s, &wt_aa, &fused.alpha_3d));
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
    let exp_del = (bf_exact(&wt_aa, &alive_del) - e_wt)
        + expected_durbin_lse_shift(&fused, 4, 8)
        + hmm_del(4, 8);
    assert!(
        (got_del - exp_del).abs() < 1e-12,
        "del diff={}",
        (got_del - exp_del).abs()
    );

    let got_di = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (4, 8), &[alt_c]);
    let exp_di = (bf_exact(&seq_p4, &alive_p4) - e_wt)
        + expected_durbin_lse_shift(&fused, 4, 7)
        + hmm_del(4, 7);
    assert!(
        (got_di - exp_di).abs() < 1e-12,
        "delins diff={}",
        (got_di - exp_di).abs()
    );
}

#[test]
fn test_pvvep08_n_eff_div_nan_clamping_and_pass1_decomp_coverage_gate() {
    // Non-finite +Inf shell_log1p_neff must clamp to 12.0 before expm1 (matching Python),
    // while NaN / -Inf / negative values clamp to 0.0.
    let n_mixed = compute_pvvep08_n_eff_div(&[f32::INFINITY, f32::NAN, -5.0, 0.0, 100.0]);
    assert!(n_mixed.is_finite() && n_mixed > 0.0);
    let n_pos_inf = compute_pvvep08_n_eff_div(&[f32::INFINITY, 0.0, 0.0, 0.0, 0.0]);
    let exp_pos_inf = 0.05_f64 * 12.0_f64.exp_m1();
    assert!(
        (n_pos_inf - exp_pos_inf).abs() < 1e-6,
        "+Inf shell_log1p_neff must clamp to 12.0 (got {n_pos_inf}, expected {exp_pos_inf})"
    );
    let n_nan_neg = compute_pvvep08_n_eff_div(&[f32::NAN, f32::NEG_INFINITY, -5.0, 0.0, 0.0]);
    assert_eq!(n_nan_neg, 0.0);
    assert_eq!(compute_pvvep08_n_eff_div(&[0.0; 5]), 0.0);

    // Pass-1 single-tower decomposition must gate on c_3d > 0 even when alpha_3d == 0.0!
    let seq_len = 8usize;
    let coords = make_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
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
    // Simulate a site where c_3d[3] == 1.0 but alpha_3d[3] == 0.0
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
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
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
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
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

struct V82FullInferParams<'a> {
    modality: PvvepStructureModality,
    plddt: Option<&'a [f32]>,
    coord_mask: &'a [bool],
    has_msa: bool,
    has_msa_col: &'a [bool],
    tier_neff: f32,
    shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
}

fn run_v82_full_infer_scenario(
    seq_len: usize,
    wt_aa: &[u8],
    params: &V82FullInferParams<'_>,
) -> super::pvvep08_fusion::Pvvep08FusedOutput {
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        indel_phys_mode: crate::epistasis::Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 814,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("v8.2 view");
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
    infer_pvvep08(&view, &input, wt_aa, &mut scratch).expect("infer v8.2")
}

#[test]
fn test_pvvep08_v82_plddt_monotonicity_viral_clade_and_modality_none() {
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
    let af_3d_only = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddts),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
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

    // 2. PvvepStructureModality::None abstains completely
    let plddt_idr = vec![30.0_f32; seq_len];
    let none_mod = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            modality: PvvepStructureModality::None,
            plddt: Some(&plddt_idr),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
        },
    );
    assert!(none_mod.c_3d.iter().all(|&c| c == 0.0));
    assert!(none_mod.alpha_3d.iter().all(|&a| a == 0.0));

    // 3. Viral >90%-ID clade: tier_neff = 1.0, n_div = 25.0 (Shell 0 weight 0.05 => expm1(s0) = 500 => s0 = ln(501))
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ln(501) ~= 6.216 fits in f32"
    )]
    let s0 = (501.0_f64).ln() as f32;
    let viral = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            modality: PvvepStructureModality::Experimental,
            plddt: None,
            coord_mask: &all_true,
            has_msa: true,
            has_msa_col: &all_true,
            tier_neff: 1.0,
            shell_log1p_neff: [s0, 0.0, 0.0, 0.0, 0.0],
        },
    );
    let exp_viral_m = 25.0_f64 / 33.0_f64;
    assert!((f64::from(viral.m_evo[0]) - exp_viral_m).abs() < 1e-5);
}

#[test]
fn test_pvvep08_v82_orphan_idr_sigma_and_indels() {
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
    let idr_orphan = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            modality: PvvepStructureModality::AlphaFold,
            plddt: Some(&plddt_idr),
            coord_mask: &all_true,
            has_msa: false,
            has_msa_col: &all_true,
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; 5],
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

struct GoldenV82Expected {
    c3: [f64; 8],
    me: [f64; 8],
    a3: [f64; 8],
    be: [f64; 8],
    de_0_1: f64,
    de_4_7: f64,
    sigma: f64,
}

fn make_golden_v82_fields() -> (Vec<[f32; 20]>, Vec<[f32; 20]>) {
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

fn assert_v82_golden_case(
    out: &super::pvvep08_fusion::Pvvep08FusedOutput,
    exp: &GoldenV82Expected,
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

#[test]
fn test_pvvep08_v82_header_wire_validation_and_fail_closed() {
    use super::pvvep08_format::{
        Pvvep08WeightsView, RawPvvep08Header, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
        compute_pvvep08_header_crc32c, validate_pvvep08_bytes,
    };
    use super::types::{
        PVVEP08_HEADER_BYTES, PVVEP08_HEADER_RESERVED_BYTES, Pvvep08FusionMode, PvvepError,
    };

    assert_eq!(PVVEP08_HEADER_RESERVED_BYTES, 188);
    assert_eq!(
        Pvvep08FusionMode::from_u8(3),
        Some(Pvvep08FusionMode::AdditiveBayesianPoeV82)
    );
    for retired_or_invalid in [0u8, 1, 2, 4, 255] {
        assert_eq!(Pvvep08FusionMode::from_u8(retired_or_invalid), None);
    }

    // Valid mode 3 with zeroed [324..512) reserved tail (188 bytes)
    let base_v82 = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        seed: 822,
        ..SyntheticPvvep08Spec::default()
    });
    assert_eq!(&base_v82.as_bytes()[324..512], &[0u8; 188]);
    let view = Pvvep08WeightsView::from_bytes(base_v82.as_bytes()).expect("valid v8.2 binary");
    assert_eq!(
        view.config().fusion.fusion_mode,
        Pvvep08FusionMode::AdditiveBayesianPoeV82
    );

    let mutate_header = |base: &[u8], mutate: &dyn Fn(&mut RawPvvep08Header)| -> AlignedPvvepBuf {
        let mut raw = base.to_vec();
        let mut hdr =
            bytemuck::pod_read_unaligned::<RawPvvep08Header>(&raw[..PVVEP08_HEADER_BYTES]);
        mutate(&mut hdr);
        hdr.header_crc32c = compute_pvvep08_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP08_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        AlignedPvvepBuf::from_slice(&raw)
    };

    // Retired modes {0, 1, 2} and unknown modes {4, 255} fail closed with UnsupportedFusionMode
    for bad_mode in [0u8, 1, 2, 4, 255] {
        let aligned = mutate_header(base_v82.as_bytes(), &|h| h.fusion_mode = bad_mode);
        let err =
            validate_pvvep08_bytes(aligned.as_bytes()).expect_err("expected UnsupportedFusionMode");
        assert_eq!(err, PvvepError::UnsupportedFusionMode(bad_mode));
    }

    // Any non-zero byte in [324..332) (retired info_gain_nats, including -0.0 sign bit) or tail fails closed
    for (label, idx, val) in [
        ("retired s3d_info_gain byte 0 (@324)", 0usize, 0x01u8),
        ("retired s3d_info_gain -0.0 sign bit (@327)", 3usize, 0x80u8),
        ("retired evo_info_gain byte 0 (@328)", 4usize, 0x01u8),
        ("retired evo_info_gain -0.0 sign bit (@331)", 7usize, 0x80u8),
        ("reserved tail end (@511)", 187usize, 0x01u8),
    ] {
        let aligned = mutate_header(base_v82.as_bytes(), &|h| h.reserved[idx] = val);
        assert!(
            validate_pvvep08_bytes(aligned.as_bytes()).is_err(),
            "expected fail-closed rejection for {label}"
        );
    }
    let aligned_legacy_ig = mutate_header(base_v82.as_bytes(), &|h| {
        h.reserved[0..4].copy_from_slice(&0.50_f32.to_le_bytes());
        h.reserved[4..8].copy_from_slice(&0.87_f32.to_le_bytes());
    });
    assert!(validate_pvvep08_bytes(aligned_legacy_ig.as_bytes()).is_err());
}

struct V82ScenarioParams<'a> {
    include_s3d: bool,
    include_evo: bool,
    modality: PvvepStructureModality,
    plddt: Option<&'a [f32]>,
    coord_mask: &'a [bool],
    has_msa_col: &'a [bool],
    tier_neff: f32,
    shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
    tier_scalars: Option<&'a [f32]>,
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
    let (h3_base, he_base) = make_golden_v82_fields();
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
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
        s3d_potts_temp: 1.25_f32,
        evo_potts_temp: 0.90_f32,
        rms_eps: 1.0e-6_f32,
        rms_min_scale: 1.0e-3_f32,
        fusion_indel_phys3d_alpha: 0.0_f32,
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
    let all_t = [true; 8];
    let plddt_dual = [90.0_f32, 30.0, 35.0, 90.0, 90.0, 55.0, 70.0, 90.0];
    let ts_dual = make_v82_dual_tier_scalars();

    // Regimes 1, 2, 3 & 9 (gap_frac == 1.0 guard): Dual deep MSA
    let out_deep = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_dual),
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 10_000.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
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
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 2.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
    })
    .expect("v8.2 shallow");
    assert!(((out_shallow.alpha_3d[0] + out_shallow.beta_evo[0]) - 1.0_f32).abs() < 1e-6);
    assert!((out_shallow.alpha_3d[0] - (1.0_f32 / 1.2_f32)).abs() < 1e-6);
    assert!((out_shallow.beta_evo[0] - (0.2_f32 / 1.2_f32)).abs() < 1e-6);
}

#[test]
fn test_pvvep08_v82_poe_orphan_3d_msa_and_non_overlapping() {
    let all_t = [true; 8];
    let all_f = [false; 8];
    let plddt_dual = [90.0_f32, 30.0, 35.0, 90.0, 90.0, 55.0, 70.0, 90.0];
    let ts_dual = make_v82_dual_tier_scalars();

    // Regimes 5 & 6: Dual DeNovo orphan (N_eff = 0) and 3D-only MUST be 0-ULP bit-identical!
    let dual_orphan = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_dual),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
    })
    .expect("v8.2 dual orphan");
    let only_3d = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_dual),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
    })
    .expect("v8.2 3d-only");
    for i in 0..8 {
        assert_eq!(dual_orphan.c_3d[i].to_bits(), only_3d.c_3d[i].to_bits());
        assert_eq!(dual_orphan.m_evo[i].to_bits(), only_3d.m_evo[i].to_bits());
        assert_eq!(
            dual_orphan.alpha_3d[i].to_bits(),
            only_3d.alpha_3d[i].to_bits()
        );
        assert_eq!(
            dual_orphan.beta_evo[i].to_bits(),
            only_3d.beta_evo[i].to_bits()
        );
    }
    assert_eq!(
        dual_orphan.sigma_fused_nats().to_bits(),
        only_3d.sigma_fused_nats().to_bits()
    );

    // Regime 7: MSA-only deep & shallow (no blow-up, cons_site applied)
    for (neff, exp_m) in [(200.0_f32, 200.0_f32 / 208.0_f32), (2.0_f32, 0.2_f32)] {
        let msa_only = run_v82_scenario(&V82ScenarioParams {
            include_s3d: false,
            include_evo: true,
            modality: PvvepStructureModality::None,
            plddt: None,
            coord_mask: &all_f,
            has_msa_col: &all_t,
            tier_neff: neff,
            shell_log1p_neff: [0.0; 5],
            tier_scalars: Some(&ts_dual),
        })
        .expect("v8.2 msa-only");
        assert!((msa_only.beta_evo[0] - exp_m).abs() < 1e-6);
        assert!((msa_only.beta_evo[1] - exp_m * (1.0_f32 - 0.5_f32 * exp_m)).abs() < 1e-6);
        assert!(msa_only.alpha_3d.iter().all(|&a| a == 0.0_f32));
    }

    // Regime 10: Non-overlapping 3D + MSA domains -> max_sum == 1.0 -> norm == 1.0 (NOT 0.5!)
    let non_ov = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &[true, true, true, true, false, false, false, false],
        has_msa_col: &[false, false, false, false, true, true, true, true],
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts_dual),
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
    use super::types::PvvepError;

    let all_t = [true; 8];
    let all_f = [false; 8];
    // Regime 8: 100%-IDR orphan continuous across pLDDT=40, sigma finite, c_3d==0 at pLDDT<=40
    let plddt_ramp = [0.0_f32, 30.0, 40.0, 40.1, 41.5, 55.0, 70.0, 90.0];
    let ramp_out = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt_ramp),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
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
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&[30.0_f32; 8]),
        coord_mask: &all_t,
        has_msa_col: &all_f,
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
    })
    .expect("v8.2 100%-IDR");
    assert!(idr_all.c_3d.iter().all(|&c| c == 0.0_f32));
    assert!(idr_all.sigma_fused_nats().is_finite() && idr_all.sigma_fused_nats() > 1.0e-2);

    // Regime 11: tier_scalars == None falls back to compute_v5_shell_conservation + shape guard
    let fb_out = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 200.0,
        shell_log1p_neff: [2.0; 5],
        tier_scalars: None,
    })
    .expect("v8.2 None fallback");
    assert!(((fb_out.alpha_3d[0] + fb_out.beta_evo[0]) - 1.0_f32).abs() < 1e-6);

    let bad_ts = [0.0_f32; 12];
    let err = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &all_t,
        has_msa_col: &all_t,
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&bad_ts),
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
    // Shared verbatim with `test_v82_poe_fusion_parity.py::test_v82_python_rust_golden_numerical_parity`.
    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];
    let hmc1 = [true, true, true, false, true, true, false, true];
    let plddt1 = [90.0_f32, 30.0, 35.0, 40.0, 55.0, 70.0, 90.0, 90.0];

    let out1 = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt1),
        coord_mask: &cv1,
        has_msa_col: &hmc1,
        tier_neff: 200.0,
        shell_log1p_neff: [0.0, 1.0, 2.0, 0.5, 0.0],
        tier_scalars: Some(&ts1),
    })
    .expect("golden v8.2 case 1");
    assert_v82_golden_case(
        &out1,
        &GoldenV82Expected {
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
fn test_pvvep08_v82_python_rust_golden_case2_dual_shallow_poe_f1() {
    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];
    let hmc1 = [true, true, true, false, true, true, false, true];
    let plddt1 = [90.0_f32, 30.0, 35.0, 40.0, 55.0, 70.0, 90.0, 90.0];

    let out2 = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&plddt1),
        coord_mask: &cv1,
        has_msa_col: &hmc1,
        tier_neff: 2.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts1),
    })
    .expect("golden v8.2 case 2");
    assert_v82_golden_case(
        &out2,
        &GoldenV82Expected {
            c3: [1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0],
            me: [0.2, 0.2, 0.2, 0.0, 0.2, 0.2, 0.0, 0.2],
            a3: [
                0.833_333_3,
                0.0,
                0.0,
                0.041_666_7,
                0.375,
                0.8,
                0.833_333_3,
                0.0,
            ],
            be: [0.166_666_7, 0.15, 0.166_666_7, 0.0, 0.15, 0.16, 0.0, 0.15],
            de_0_1: 0.539_999_994_3,
            de_4_7: 0.186_000_006_0,
            sigma: 0.268_284_966_3,
        },
    );
}

#[test]
fn test_pvvep08_v82_python_rust_golden_non_overlap_and_orphan() {
    let ts1 = make_golden_v82_tier_scalars();
    let cv1 = [true, true, true, true, true, true, true, false];

    let out3 = run_v82_scenario(&V82ScenarioParams {
        include_s3d: true,
        include_evo: true,
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        coord_mask: &[true, true, true, true, false, false, false, false],
        has_msa_col: &[false, false, false, false, true, true, true, true],
        tier_neff: 200.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: Some(&ts1),
    })
    .expect("golden v8.2 case 3");
    assert_v82_golden_case(
        &out3,
        &GoldenV82Expected {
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
        include_s3d: true,
        include_evo: false,
        modality: PvvepStructureModality::AlphaFold,
        plddt: Some(&[30.0_f32; 8]),
        coord_mask: &cv1,
        has_msa_col: &[false; 8],
        tier_neff: 0.0,
        shell_log1p_neff: [0.0; 5],
        tier_scalars: None,
    })
    .expect("golden v8.2 case 4");
    assert_v82_golden_case(
        &out4,
        &GoldenV82Expected {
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

fn build_dual_v82_mask_test_fixture() -> (Vec<u8>, super::pvvep08_fusion::Pvvep08FusedOutput) {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let coord_mask = vec![true; seq_len];
    let has_msa_col = vec![true; seq_len];
    let dual = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            coord_mask: &coord_mask,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            has_msa: true,
            has_msa_col: &has_msa_col,
            tier_neff: 32.0,
            shell_log1p_neff: [2.5; NUM_PHYLO_SHELLS_V4],
        },
    );
    (wt_aa, dual)
}

#[test]
fn test_pvvep08_decomposed_with_masks_unmasked_parity_and_wt_zero_point() {
    let (wt_aa, dual) = build_dual_v82_mask_test_fixture();
    let all_true = vec![true; wt_aa.len()];

    // 1. `(None, None)` is bit-for-bit identical to `score_substitutions_decomposed`.
    let muts = [(2usize, 7u8), (5, 11)];
    let unmasked_a = dual.score_substitutions_decomposed(&wt_aa, &muts);
    let unmasked_b = dual.score_substitutions_decomposed_with_masks(&wt_aa, &muts, None, None);
    assert_eq!(
        unmasked_a.delta_e_indep_nats.to_bits(),
        unmasked_b.delta_e_indep_nats.to_bits()
    );
    assert_eq!(
        unmasked_a.delta_e_epistatic_nats.to_bits(),
        unmasked_b.delta_e_epistatic_nats.to_bits()
    );
    assert_eq!(
        unmasked_a.delta_e_total_nats.to_bits(),
        unmasked_b.delta_e_total_nats.to_bits()
    );
    assert_eq!(
        unmasked_a.struct3d_total_nats.map(f64::to_bits),
        unmasked_b.struct3d_total_nats.map(f64::to_bits)
    );
    assert_eq!(
        unmasked_a.evo_total_nats.map(f64::to_bits),
        unmasked_b.evo_total_nats.map(f64::to_bits)
    );

    // 2. Empty / WT-identical mutations preserve V7 zero-point (`Some(0.0)` on present towers).
    let wt_same = dual.score_substitutions_decomposed_with_masks(
        &wt_aa,
        &[(2, wt_aa[2])],
        Some(&all_true),
        Some(&all_true),
    );
    assert_eq!(wt_same.delta_e_total_nats, 0.0);
    assert_eq!(wt_same.struct3d_total_nats, Some(0.0));
    assert_eq!(wt_same.evo_indep_nats, Some(0.0));
    assert_eq!(wt_same.evo_total_nats, Some(0.0));
}

#[test]
fn test_pvvep08_decomposed_with_masks_tower_isolation_and_alt_wt_fallback() {
    let (wt_aa, dual) = build_dual_v82_mask_test_fixture();
    let seq_len = wt_aa.len();
    let muts = [(2usize, 7u8), (5, 11)];
    let unmasked = dual.score_substitutions_decomposed(&wt_aa, &muts);
    let single_2 = dual.score_substitutions_decomposed_with_masks(&wt_aa, &[(2, 7)], None, None);

    // 1. Masking out site 5 in 3D isolates 3D single-site + 3D epistasis + struct3d_total_nats.
    let mut s3d_mask = vec![true; seq_len];
    s3d_mask[5] = false;
    let masked_3d_5 =
        dual.score_substitutions_decomposed_with_masks(&wt_aa, &muts, Some(&s3d_mask), None);
    assert_eq!(
        masked_3d_5.struct3d_total_nats.map(f64::to_bits),
        single_2.struct3d_total_nats.map(f64::to_bits)
    );
    assert_eq!(
        masked_3d_5.evo_total_nats.map(f64::to_bits),
        unmasked.evo_total_nats.map(f64::to_bits)
    );
    let only_masked_3d =
        dual.score_substitutions_decomposed_with_masks(&wt_aa, &[(5, 11)], Some(&s3d_mask), None);
    assert_eq!(only_masked_3d.struct3d_total_nats, None);
    assert!(only_masked_3d.evo_total_nats.is_some());

    // 2. Masking out site 5 in MSA isolates Evo single-site + Evo epistasis + evo_*_bits.
    let mut msa_mask = vec![true; seq_len];
    msa_mask[5] = false;
    let masked_msa_5 =
        dual.score_substitutions_decomposed_with_masks(&wt_aa, &muts, None, Some(&msa_mask));
    assert_eq!(
        masked_msa_5.evo_total_nats.map(f64::to_bits),
        single_2.evo_total_nats.map(f64::to_bits)
    );
    let only_masked_msa =
        dual.score_substitutions_decomposed_with_masks(&wt_aa, &[(5, 11)], None, Some(&msa_mask));
    assert_eq!(only_masked_msa.evo_indep_nats, None);
    assert_eq!(only_masked_msa.evo_total_nats, None);
    assert!(only_masked_msa.struct3d_total_nats.is_some());

    // 3. Masking both towers at site 5 yields exact 0.0 fused & collapses double -> single [(2, 7)].
    let both_masked_5 = dual.score_substitutions_decomposed_with_masks(
        &wt_aa,
        &[(5, 11)],
        Some(&s3d_mask),
        Some(&msa_mask),
    );
    assert_eq!(both_masked_5.delta_e_total_nats, 0.0);
    assert_eq!(both_masked_5.struct3d_total_nats, None);
    assert_eq!(both_masked_5.evo_total_nats, None);
    let mixed_both = dual.score_substitutions_decomposed_with_masks(
        &wt_aa,
        &muts,
        Some(&s3d_mask),
        Some(&msa_mask),
    );
    assert_eq!(
        mixed_both.delta_e_total_nats.to_bits(),
        single_2.delta_e_total_nats.to_bits()
    );
    assert_eq!(mixed_both.delta_e_epistatic_nats, 0.0);

    // 4. `!same_wt` fallback with external mask matches active-site recomputation.
    let mut alt_wt = wt_aa;
    alt_wt[0] = (alt_wt[0] + 1) % 20;
    let alt_single = dual.score_substitutions_decomposed_with_masks(&alt_wt, &[(2, 7)], None, None);
    let alt_mixed = dual.score_substitutions_decomposed_with_masks(
        &alt_wt,
        &muts,
        Some(&s3d_mask),
        Some(&msa_mask),
    );
    assert!(
        (alt_mixed.delta_e_total_nats - alt_single.delta_e_total_nats).abs() < 1e-12,
        "!same_wt masked path must exclude doubly masked site 5 identically"
    );
    assert_eq!(alt_mixed.delta_e_epistatic_nats, 0.0);
}

#[test]
fn test_pvvep08_decomposed_with_masks_orphan_and_dual_low_plddt_idr_gating() {
    let seq_len = 16usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let coord_mask = vec![true; seq_len];
    let has_msa_col = vec![true; seq_len];
    let low_plddt = vec![25.0_f32; seq_len];

    // 1. Orphan AF2 low-pLDDT IDR (`m_evo == 0`, `pLDDT = 25 <= 40`):
    //    `c_3d == 0.0`, `alpha_3d > 0.0` (damped anti-annihilation floor).
    //    Fused `delta_e_total_bits` retains damped ranking signal when unmasked (and 0.0 when
    //    masked out), while unattenuated Pass-1 `struct3d_total_nats` cleanly abstains (`None`)
    //    so downstream `MutationalEffectClass::classify` never emits false `Destabilizing3d`.
    let orphan_idr = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            coord_mask: &coord_mask,
            plddt: Some(&low_plddt),
            modality: PvvepStructureModality::AlphaFold,
            has_msa: false,
            has_msa_col: &[],
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; NUM_PHYLO_SHELLS_V4],
        },
    );
    assert_eq!(orphan_idr.c_3d[3], 0.0);
    assert!(orphan_idr.alpha_3d[3] > 0.0);
    let orphan_unmasked =
        orphan_idr.score_substitutions_decomposed_with_masks(&wt_aa, &[(3, 9)], None, None);
    assert_eq!(
        orphan_unmasked.struct3d_total_nats, None,
        "orphan low-pLDDT site (c_3d == 0) must abstain on unattenuated struct3d_total_nats"
    );
    assert!(
        orphan_unmasked.delta_e_total_nats.is_finite()
            && orphan_unmasked.delta_e_total_nats.abs() > 0.0,
        "orphan low-pLDDT site must retain damped fused delta_e_total_bits via alpha_3d floor"
    );
    let mut s3d_mask = vec![true; seq_len];
    s3d_mask[3] = false;
    let orphan_masked = orphan_idr.score_substitutions_decomposed_with_masks(
        &wt_aa,
        &[(3, 9)],
        Some(&s3d_mask),
        None,
    );
    assert_eq!(orphan_masked.delta_e_total_nats, 0.0);
    assert_eq!(orphan_masked.struct3d_total_nats, None);

    // 2. Dual AF2 low-pLDDT IDR (`m_evo > 0`, `pLDDT = 25 <= 40`):
    //    `c_3d == 0.0 && alpha_3d == 0.0`; `struct3d_total_nats == None` and fused score is pure Evo.
    let dual_idr = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            coord_mask: &coord_mask,
            plddt: Some(&low_plddt),
            modality: PvvepStructureModality::AlphaFold,
            has_msa: true,
            has_msa_col: &has_msa_col,
            tier_neff: 32.0,
            shell_log1p_neff: [2.5; NUM_PHYLO_SHELLS_V4],
        },
    );
    assert_eq!(dual_idr.c_3d[3], 0.0);
    assert_eq!(dual_idr.alpha_3d[3], 0.0);
    let dual_idr_score =
        dual_idr.score_substitutions_decomposed_with_masks(&wt_aa, &[(3, 9)], None, None);
    assert_eq!(dual_idr_score.struct3d_total_nats, None);
    assert!(dual_idr_score.evo_total_nats.is_some());

    // 3. Pass-1 `c_3d > 0` with `alpha_3d == 0` stays `Some` unmasked and `None` when masked.
    let mut high_plddt = run_v82_full_infer_scenario(
        seq_len,
        &wt_aa,
        &V82FullInferParams {
            coord_mask: &coord_mask,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            has_msa: false,
            has_msa_col: &[],
            tier_neff: 0.0,
            shell_log1p_neff: [0.0; NUM_PHYLO_SHELLS_V4],
        },
    );
    high_plddt.alpha_3d[3] = 0.0;
    let pass1_unmasked =
        high_plddt.score_substitutions_decomposed_with_masks(&wt_aa, &[(3, 9)], None, None);
    assert!(pass1_unmasked.struct3d_total_nats.is_some());
    assert_eq!(pass1_unmasked.delta_e_total_nats, 0.0);
    let pass1_masked = high_plddt.score_substitutions_decomposed_with_masks(
        &wt_aa,
        &[(3, 9)],
        Some(&s3d_mask),
        None,
    );
    assert_eq!(pass1_masked.struct3d_total_nats, None);
}

fn make_rm187_dual_fused_fixture(
    seq_len: usize,
    wt_aa: &[u8],
    h_s3d: Vec<[f32; 20]>,
    h_evo: Vec<[f32; 20]>,
    alpha_3d: Vec<f32>,
    beta_evo: Vec<f32>,
    alpha_phys3d: f32,
) -> Pvvep08FusedOutput {
    use super::features::DualGraphTensors;
    const K: usize = 2;
    let make_tower = |h_i: Vec<[f32; 20]>| super::kernel_v2::Pvvep07TowerOutput {
        seq_len,
        k_neighbors: K,
        h_i,
        j_ij: vec![0.0_f32; seq_len * K * 400],
        hopfield: None,
        indel_hmm_logits: vec![[0.0_f32, -2.5, -0.5, -1.8]; seq_len],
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
    };
    let coords = make_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let has_msa_col = vec![true; seq_len];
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
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [None; NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [3.5, 2.5, 1.5, 0.0, 0.0],
            tier_neff: 25.0,
            tier_scalars: None,
            has_msa_col: &has_msa_col,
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
    let mut fused = fuse_pvvep08_towers(
        Some(make_tower(h_s3d)),
        Some(make_tower(h_evo)),
        wt_aa,
        &input,
        Pvvep08FusionConfig {
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
            s3d_potts_temp: 1.0_f32,
            evo_potts_temp: 1.0_f32,
            fusion_indel_phys3d_alpha: alpha_phys3d,
            ..Pvvep08FusionConfig::default()
        },
    )
    .expect("valid fused fixture");
    // Override exact per-site weights & pass-2 conditional logits cleanly for analytical assertions.
    fused.alpha_3d = alpha_3d.clone();
    fused.beta_evo = beta_evo.clone();
    fused.c_3d = alpha_3d;
    fused.m_evo = beta_evo;
    if let Some(s3d) = fused.struct3d.as_ref() {
        fused.struct3d_cond_w = Some(
            (0..seq_len)
                .map(|i| {
                    let w = f64::from(fused.alpha_3d[i]);
                    core::array::from_fn(|a| w * f64::from(s3d.h_i[i][a]))
                })
                .collect(),
        );
    }
    if let Some(evo) = fused.evo.as_ref() {
        fused.evo_cond_w = Some(
            (0..seq_len)
                .map(|i| {
                    let w = f64::from(fused.beta_evo[i]);
                    core::array::from_fn(|a| w * f64::from(evo.h_i[i][a]))
                })
                .collect(),
        );
    }
    fused
}

fn make_rm187_phys3d_bundle(
    seq_len: usize,
    wt_aa: &[u8],
) -> (
    Vec<crate::types::Residue>,
    Vec<crate::epistasis::Indel3dAtomSite>,
    Vec<Option<usize>>,
) {
    use crate::epistasis::{Indel3dAtomSite, IndelSsClass, OptionalUnitQ8, SiteFusionReliability};
    let wt_res: Vec<crate::types::Residue> = wt_aa
        .iter()
        .map(|&a| crate::types::Residue::from_u8(a).unwrap_or(crate::types::Residue::A))
        .collect();
    let sites: Vec<Indel3dAtomSite> = (0..seq_len)
        .map(|i| {
            let x = (i as f32) * 3.8_f32;
            let y = ((i as f32) * 0.7_f32).sin() * 2.5_f32;
            let z = ((i as f32) * 0.5_f32).cos() * 2.5_f32;
            Indel3dAtomSite {
                ca_xyz: [x, y, z],
                chain_seg_id: 0,
                reliability: SiteFusionReliability::NEUTRAL,
                ss_class: IndelSsClass::HelixInterior,
                struct3d_info_unit: OptionalUnitQ8::from_unit_f32(0.75),
            }
        })
        .collect();
    let wt_to_atom: Vec<Option<usize>> = (0..seq_len).map(Some).collect();
    (wt_res, sites, wt_to_atom)
}

#[test]
fn rm187_audit_policy_none_zero_ulp_identity() {
    let seq_len = 48usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + 3) % 20).unwrap_or(0))
        .collect();
    let mut h_s3d = vec![[0.0_f32; 20]; seq_len];
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_s3d[i][usize::from(wt_aa[i])] = 1.6_f32;
        h_evo[i][usize::from(wt_aa[i])] = 2.1_f32;
    }
    let fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d,
        h_evo,
        vec![0.45_f32; seq_len],
        vec![0.55_f32; seq_len],
        0.5_f32,
    );
    let (wt_res, sites, wt_to_atom) = make_rm187_phys3d_bundle(seq_len, &wt_aa);
    let bundle = crate::epistasis::Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let cases: &[((usize, usize), &[u8])] = &[
        ((0, 12), b""),
        ((38, 48), b""),
        ((16, 22), b""),
        ((10, 10), b"AGS"),
        ((20, 24), b"K"),
    ];
    for &(span, ins) in cases {
        let base = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            &fused,
            &wt_aa,
            span,
            ins,
            Some((&wt_res, &bundle)),
        );
        let policy_none = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
            &fused,
            &wt_aa,
            span,
            ins,
            Some((&wt_res, &bundle)),
            AuditIndelPolicy::NONE,
        );
        assert_eq!(
            base.to_bits(),
            policy_none.to_bits(),
            "AuditIndelPolicy::NONE must be 0 ULP identical for span {span:?}"
        );
    }
}

#[test]
fn rm187_fused_poe_overhang_math_and_open_boundaries() {
    let seq_len = 40usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + 3) % 20).unwrap_or(0))
        .collect();
    let mut h_s3d = vec![[0.0_f32; 20]; seq_len];
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    for i in 8..32 {
        h_s3d[i][usize::from(wt_aa[i])] = 2.0_f32;
        h_evo[i][usize::from(wt_aa[i])] = 2.5_f32;
    }
    for i in 0..4 {
        h_s3d[i][usize::from(wt_aa[i])] = 2.0_f32;
        h_evo[i][usize::from(wt_aa[i])] = -2.0_f32;
    }
    for i in 32..40 {
        h_s3d[i][usize::from(wt_aa[i])] = 1.0_f32;
        h_evo[i][usize::from(wt_aa[i])] = 1.0_f32;
    }
    let fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d,
        h_evo,
        vec![0.5_f32; seq_len],
        vec![0.5_f32; seq_len],
        0.5_f32,
    );
    let (wt_res, sites, wt_to_atom) = make_rm187_phys3d_bundle(seq_len, &wt_aa);
    let bundle = crate::epistasis::Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let mask: Vec<bool> = (0..seq_len).map(|i| !(8..32).contains(&i)).collect();
    let policy = AuditIndelPolicy {
        overhang_mask: Some(&mask),
        exempt_n_prefix_end: 0,
    };
    let score_masked = |span| {
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
            &fused,
            &wt_aa,
            span,
            b"",
            Some((&wt_res, &bundle)),
            policy,
        )
    };

    let discordant = score_masked((0, 4));
    assert!(
        discordant.abs() < 1e-6,
        "discordant-sign PoE-F1 overhang must cancel to 0.0 before clipping, got {discordant}"
    );

    let c_tail = score_masked((32, 40));
    let h8: f64 = (1..=8).map(|r| 1.0_f64 / f64::from(r)).sum();
    let d_site_durbin = (20.0_f64).ln() - (1.0_f64 + 19.0_f64 * (-1.0_f64).exp()).ln();
    let expected_c_tail = -d_site_durbin * h8;
    assert!(
        (c_tail - expected_c_tail).abs() < 1e-6,
        "C-tail fused OWA harmonic expected {expected_c_tail}, got {c_tail}"
    );

    for (ov_only, ov_plus_core) in [((0, 8), (0, 12)), ((32, 40), (28, 40))] {
        let masked_ov = score_masked(ov_only);
        let masked_core = score_masked(ov_plus_core);
        let unmasked_core = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            &fused,
            &wt_aa,
            ov_plus_core,
            b"",
            Some((&wt_res, &bundle)),
        );
        assert!(
            masked_core >= unmasked_core - 1e-6,
            "masked {ov_plus_core:?} ({masked_core}) must not worsen vs unmasked ({unmasked_core})"
        );
        assert!(
            masked_core < masked_ov,
            "core penetration {ov_plus_core:?} ({masked_core}) must score < overhang {ov_only:?} ({masked_ov})"
        );
    }
}

#[test]
fn rm187_exempt_n_prefix_open_boundary_and_intent_monotonicity() {
    let seq_len = 70usize;
    let leader_end0 = 20usize;
    let mut wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 3 + 2) % 20).unwrap_or(0))
        .collect();
    for slot in &mut wt_aa[(leader_end0 - 4)..(leader_end0 + 4)] {
        *slot = crate::types::Residue::A.as_u8();
    }
    let mut h_s3d = vec![[0.0_f32; 20]; seq_len];
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_s3d[i][usize::from(wt_aa[i])] = 1.8_f32;
        h_evo[i][usize::from(wt_aa[i])] = 2.2_f32;
    }
    let fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d,
        h_evo,
        vec![0.5_f32; seq_len],
        vec![0.5_f32; seq_len],
        0.5_f32,
    );
    let (wt_res, sites, wt_to_atom) = make_rm187_phys3d_bundle(seq_len, &wt_aa);
    let bundle = crate::epistasis::Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };

    let secreted_del = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &fused,
        &wt_aa,
        (0, 45),
        b"",
        Some((&wt_res, &bundle)),
    );
    let cytosolic_del = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (leader_end0, 45),
        b"",
        Some((&wt_res, &bundle)),
        AuditIndelPolicy {
            overhang_mask: None,
            exempt_n_prefix_end: leader_end0,
        },
    );
    let cytosolic_del_full_span = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (0, 45),
        b"",
        Some((&wt_res, &bundle)),
        AuditIndelPolicy {
            overhang_mask: None,
            exempt_n_prefix_end: leader_end0,
        },
    );
    assert_eq!(cytosolic_del.to_bits(), cytosolic_del_full_span.to_bits());
    assert!(
        cytosolic_del > secreted_del,
        "intent monotonicity: cytosolic ({cytosolic_del}) <= secreted ({secreted_del})"
    );
    assert!(cytosolic_del < -10.0);
}

#[test]
fn rm187_overhang_monotonicity_and_permutation_invariance() {
    let seq_len = 60usize;
    let mut wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 11 + 4) % 20).unwrap_or(0))
        .collect();
    wt_aa[0] = crate::types::Residue::M.as_u8();
    let make_motif_fused = |motif: core::ops::Range<usize>| {
        let mut h_evo = vec![[0.0_f32; 20]; seq_len];
        for i in 0..seq_len {
            h_evo[i][usize::from(wt_aa[i])] = if motif.contains(&i) { 3.2_f32 } else { 0.6_f32 };
        }
        make_rm187_dual_fused_fixture(
            seq_len,
            &wt_aa,
            vec![[0.0_f32; 20]; seq_len],
            h_evo,
            vec![0.0_f32; seq_len],
            vec![1.0_f32; seq_len],
            0.0_f32,
        )
    };
    let fused_a = make_motif_fused(18..26);
    let fused_b = make_motif_fused(0..8);
    let mask: Vec<bool> = (0..seq_len).map(|i| i < 30).collect();
    let policy = AuditIndelPolicy {
        overhang_mask: Some(&mask),
        exempt_n_prefix_end: 0,
    };

    let mut prev = 0.0_f64;
    for end in 1..=30 {
        let cur = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
            &fused_a,
            &wt_aa,
            (0, end),
            b"",
            None,
            policy,
        );
        assert!(cur <= prev + 1e-9 && cur <= 0.0);
        prev = cur;
    }

    let score_a = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused_a,
        &wt_aa,
        (0, 30),
        b"",
        None,
        policy,
    );
    let score_b = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused_b,
        &wt_aa,
        (0, 30),
        b"",
        None,
        policy,
    );
    assert!((score_a - score_b).abs() < 1e-6);
    assert!(score_a * core::f64::consts::LOG2_E < -5.0);
}

#[test]
fn rm187_overhang_met1_preserving_and_repeat_boundary_invariance() {
    let seq_len = 60usize;
    let mut wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 11 + 4) % 20).unwrap_or(0))
        .collect();
    wt_aa[0] = crate::types::Residue::M.as_u8();
    wt_aa[seq_len - 2] = crate::types::Residue::K.as_u8();
    wt_aa[seq_len - 1] = crate::types::Residue::K.as_u8();
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_evo[i][usize::from(wt_aa[i])] = 1.2_f32;
    }
    let fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        vec![[0.0_f32; 20]; seq_len],
        h_evo,
        vec![0.0_f32; seq_len],
        vec![1.0_f32; seq_len],
        0.0_f32,
    );
    let mask: Vec<bool> = (0..seq_len).map(|i| !(12..52).contains(&i)).collect();
    let policy = AuditIndelPolicy {
        overhang_mask: Some(&mask),
        exempt_n_prefix_end: 0,
    };

    let met1_masked = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (1, 8),
        b"",
        None,
        policy,
    );
    let met1_unmasked =
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(&fused, &wt_aa, (1, 8), b"", None);
    assert!(met1_masked > met1_unmasked + 1.0);

    let mut non_m_wt = wt_aa.clone();
    non_m_wt[0] = crate::types::Residue::A.as_u8();
    let non_m_masked = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &non_m_wt,
        (1, 8),
        b"",
        None,
        policy,
    );
    let non_m_unmasked = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &fused,
        &non_m_wt,
        (1, 8),
        b"",
        None,
    );
    assert_eq!(non_m_masked.to_bits(), non_m_unmasked.to_bits());

    let del_penult = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (seq_len - 2, seq_len - 1),
        b"",
        None,
        policy,
    );
    let del_last = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (seq_len - 1, seq_len),
        b"",
        None,
        policy,
    );
    assert!((del_penult - del_last).abs() < 1e-6);
}

fn make_multiedit_72aa_fixture() -> (Vec<u8>, Vec<u8>, Pvvep08FusedOutput) {
    let seq_len = 72usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + (i / 5) * 3 + 13) % 20).unwrap_or(0))
        .collect();
    let wt_ascii: Vec<u8> = wt_aa
        .iter()
        .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)])
        .collect();
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    let mut h_s3d = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_evo[i][usize::from(wt_aa[i])] = 1.6;
        h_s3d[i][usize::from(wt_aa[i])] = 1.4;
    }
    let fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d,
        h_evo,
        vec![0.5_f32; seq_len],
        vec![0.5_f32; seq_len],
        0.0_f32,
    );
    (wt_aa, wt_ascii, fused)
}

#[test]
fn multiedit_gotoh_fastpath_zero_ulp_and_substitution_block_invariance() {
    use super::indel_scoring::{
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d,
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d,
    };
    use super::multiedit_gotoh::{SequenceEditDecomposition, decompose_sequence_edits};

    let (wt_aa, wt_ascii, fused) = make_multiedit_72aa_fixture();
    assert_eq!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &wt_ascii, None)
            .to_bits(),
        0.0_f64.to_bits()
    );
    let mut pure_del = wt_ascii[..10].to_vec();
    pure_del.extend_from_slice(&wt_ascii[13..]);
    assert_eq!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &pure_del, None)
            .to_bits(),
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(&fused, &wt_aa, (10, 13), b"", None)
            .to_bits()
    );
    let mut pure_ins = wt_ascii[..20].to_vec();
    pure_ins.extend_from_slice(b"AG");
    pure_ins.extend_from_slice(&wt_ascii[20..]);
    assert_eq!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &pure_ins, None)
            .to_bits(),
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            &fused,
            &wt_aa,
            (20, 20),
            b"AG",
            None
        )
        .to_bits()
    );
    let mut term_ins = b"HHHH".to_vec();
    term_ins.extend_from_slice(&wt_ascii);
    assert_eq!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &term_ins, None)
            .to_bits(),
        0.0_f64.to_bits()
    );
    let mut sub16 = wt_ascii.clone();
    for b in &mut sub16[10..26] {
        *b = if *b == b'A' { b'W' } else { b'A' };
    }
    assert!(matches!(
        decompose_sequence_edits(&wt_aa, &sub16),
        SequenceEditDecomposition::SubstitutionsOnly { ref subs } if subs.len() == 16
    ));
}

#[test]
fn multiedit_gotoh_tsuboyama_terminal_ins_case_and_truncation() {
    use super::indel_scoring::{
        score_pvvep08_indel_edit_nats, score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d,
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d,
    };

    let (wt_aa, wt_ascii, fused) = make_multiedit_72aa_fixture();
    let mut tsubo = wt_ascii[1..22].to_vec();
    tsubo.push(b'G');
    tsubo.extend_from_slice(&wt_ascii[22..]);
    assert_eq!(tsubo.len(), 72);
    let sc_tsubo =
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &tsubo, None);
    let sc_del =
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(&fused, &wt_aa, (0, 1), b"", None);
    let sc_ins = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &fused,
        &wt_aa,
        (22, 22),
        b"G",
        None,
    );
    assert!((sc_tsubo - (sc_del + sc_ins)).abs() < 1e-10);
    assert_eq!(
        score_pvvep08_indel_edit_nats(&fused, &wt_aa, &wt_ascii, &tsubo).to_bits(),
        sc_tsubo.to_bits()
    );

    let mut term_plus_sub = b"HHHH".to_vec();
    term_plus_sub.extend_from_slice(&wt_ascii);
    let alt20 = if wt_ascii[20] == b'W' { b'A' } else { b'W' };
    term_plus_sub[4 + 20] = alt20;
    let sc_term_sub =
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &term_plus_sub, None);
    let mut sub20_only = wt_ascii.clone();
    sub20_only[20] = alt20;
    // Compare against cond_w-derived single substitution (0.5 * (-1.4) + 0.5 * (-1.6) = -1.5 nats)
    let exp_sub20 = -1.5_f64;
    assert!((sc_term_sub - exp_sub20).abs() < 1e-12);
    assert!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &sub20_only, None)
            .is_finite()
    );

    let lower_tsubo: Vec<u8> = tsubo.iter().map(u8::to_ascii_lowercase).collect();
    assert_eq!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &lower_tsubo, None)
            .to_bits(),
        sc_tsubo.to_bits()
    );
    let mut trunc_multi = wt_ascii[..20].to_vec();
    trunc_multi.extend_from_slice(&wt_ascii[35..50]);
    assert!(
        score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, &trunc_multi, None)
            < 0.0
    );
}

#[test]
fn multiedit_gotoh_band_doubling_and_tight_spacing_disjoint_bounds() {
    use super::multiedit_gotoh::{SequenceEditDecomposition, decompose_sequence_edits};

    // Large opposite-sign del(0..40) + ins(80, 40-aa) exceeds GOTOH_INIT_RADIUS (32) -> band doubles.
    // Use disjoint block alphabets (A*40 + C*40 + D*40 -> C*40 + W*40 + D*40) so diagonal -40 is
    // strictly required to match the 40 C residues.
    let mut wt_aa = Vec::with_capacity(120);
    wt_aa.extend_from_slice(&[0u8; 40]); // A
    wt_aa.extend_from_slice(&[1u8; 40]); // C
    wt_aa.extend_from_slice(&[2u8; 40]); // D
    let mut big_mut = Vec::with_capacity(120);
    big_mut.extend_from_slice(&[b'C'; 40]);
    big_mut.extend_from_slice(&[b'W'; 40]);
    big_mut.extend_from_slice(&[b'D'; 40]);
    assert_eq!(big_mut.len(), 120);
    match decompose_sequence_edits(&wt_aa, &big_mut) {
        SequenceEditDecomposition::MultiEdit { subs, dels, inss } => {
            assert!(subs.is_empty());
            assert_eq!(dels.len(), 1);
            assert_eq!((dels[0].start(), dels[0].end()), (0, 40));
            assert_eq!(inss.len(), 1);
            assert_eq!(inss[0].wt_pos, 80);
            assert_eq!(inss[0].len(), 40);
        }
        other => panic!("expected MultiEdit after band doubling, got {other:?}"),
    }
}

fn make_r0_coupled_met1_fixture() -> (Vec<u8>, Vec<u8>, Pvvep08FusedOutput) {
    let seq_len = 32usize;
    let mut wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 11 + 3) % 20).unwrap_or(0))
        .collect();
    wt_aa[0] = crate::types::Residue::M.as_u8();
    let wt_ascii: Vec<u8> = wt_aa
        .iter()
        .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)])
        .collect();
    let mut h_evo = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_evo[i][usize::from(wt_aa[i])] = 1.5;
    }
    let mut fused = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        vec![[0.0_f32; 20]; seq_len],
        h_evo,
        vec![0.0_f32; seq_len],
        vec![1.0_f32; seq_len],
        0.0_f32,
    );
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 1.0,
    };
    if let Some(evo) = fused.evo.as_mut() {
        let k = evo.k_neighbors;
        evo.graph.nbr_idx[0] = 2;
        evo.graph.edge_mask[0] = true;
        evo.graph.nbr_idx[2 * k] = 0;
        evo.graph.edge_mask[2 * k] = true;
        for a in 0..20 {
            for b in 0..20 {
                let v = ((a + b) as f32 - 19.0) * 0.04;
                evo.j_ij[a * 20 + b] = v;
                evo.j_ij[(2 * k) * 400 + b * 20 + a] = v;
            }
        }
        let mut hop_w = vec![0.0_f32; seq_len * 20 * 2];
        for i in 0..seq_len {
            for a in 0..20 {
                hop_w[(i * 20 + a) * 2] = (((i + a) % 7) as f32 - 3.0) * 0.05;
                hop_w[(i * 20 + a) * 2 + 1] = (((i * 3 + a) % 5) as f32 - 2.0) * 0.05;
            }
        }
        evo.hopfield = Some(super::kernel_v2::HopfieldGlobalMode {
            seq_len,
            rank: 2,
            w: hop_w,
            gamma_eff: vec![0.3, -0.2],
        });
        fused.evo_cond_w = Some(super::pvvep08_fusion::compute_pvvep08_tower_cond_w_f64(
            evo,
            &wt_aa,
            &fused.beta_evo,
        ));
    }
    (wt_aa, wt_ascii, fused)
}

#[test]
fn multiedit_potts_exact_r0_hamiltonian_and_overhang_met1_conservation() {
    use super::indel_scoring::{
        AuditIndelPolicy, score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy,
        score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy,
    };

    let (wt_aa, wt_ascii, fused) = make_r0_coupled_met1_fixture();
    let seq_len = wt_aa.len();
    let mask: Vec<bool> = (0..seq_len).map(|i| i < 6).collect();
    let policy = AuditIndelPolicy {
        overhang_mask: Some(&mask),
        exempt_n_prefix_end: 0,
    };

    // 1. Overhang monotonicity: SingleIndelWithSubs (del[0..6) + sub(20)) > MultiEdit (+ del[25..27))
    let alt20 = if wt_ascii[20] == b'W' { b'A' } else { b'W' };
    let mut del_ov_plus_sub = wt_ascii[6..].to_vec();
    del_ov_plus_sub[20 - 6] = alt20;
    let mut del_ov_plus_sub_plus_del2 = del_ov_plus_sub[..19].to_vec();
    del_ov_plus_sub_plus_del2.extend_from_slice(&del_ov_plus_sub[21..]);
    let s_single_sub = score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        &del_ov_plus_sub,
        None,
        policy,
    );
    let s_multi = score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        &del_ov_plus_sub_plus_del2,
        None,
        policy,
    );
    assert!(s_single_sub > s_multi);

    // 2. Direct unit verification of Met1OverhangGuard::Blocked on M1X + del[1..10) + del[24..26)
    //    at R=0: bounds.lo == 1 (from M1X at pos 0) MUST block intact-Met1 overhang admission on
    //    [1..6) identically in both eval_del_and_subs_nats_bounded and effective_potts_del_span!
    let alt0 = u8::from(wt_aa[0] == 0);
    let decomp_m1x_del1 = super::multiedit_gotoh::SequenceEditDecomposition::MultiEdit {
        subs: vec![(0, alt0)],
        dels: vec![
            super::indel_scoring::IndelSpan::new_clamped(1, 10, seq_len),
            super::indel_scoring::IndelSpan::new_clamped(24, 26, seq_len),
        ],
        inss: Vec::new(),
    };
    let all_false = vec![false; seq_len];
    let policy_empty_ov = AuditIndelPolicy {
        overhang_mask: Some(&all_false),
        exempt_n_prefix_end: 0,
    };
    let window_r0 = super::indel_scoring::RegisterShiftWindow::from_policy_physical_nats(
        fused.indel_reg_policy,
    );
    let s_m1x_ov = super::indel_scoring::score_pvvep08_decomp_for_test(
        &fused,
        &wt_aa,
        &wt_ascii,
        &decomp_m1x_del1,
        policy,
        window_r0,
    );
    let s_m1x_ref = super::indel_scoring::score_pvvep08_decomp_for_test(
        &fused,
        &wt_aa,
        &wt_ascii,
        &decomp_m1x_del1,
        policy_empty_ov,
        window_r0,
    );
    assert!(
        (s_m1x_ov - s_m1x_ref).abs() < 1e-12,
        "M1X + del[1..10) must block intact-Met1 overhang leakage: ov={s_m1x_ov}, ref={s_m1x_ref}"
    );

    // 3. End-to-end sequence API: M1X + keep(1) + del[2..10) matches AuditIndelPolicy::NONE (< 1e-12)
    let mut_m1 = *b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .find(|&&ch| ch != wt_ascii[0] && !wt_ascii[1..10].contains(&ch))
        .expect("unused aa");
    let mut m1x_del2 = vec![mut_m1, wt_ascii[1]];
    m1x_del2.extend_from_slice(&wt_ascii[10..]);
    let s_del2_ov = score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy(
        &fused, &wt_aa, &m1x_del2, None, policy,
    );
    let s_del2_none = score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        &m1x_del2,
        None,
        AuditIndelPolicy::NONE,
    );
    let s_del2_explicit = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
        &fused,
        &wt_aa,
        (0, 10),
        &[mut_m1, wt_ascii[1]],
        None,
        AuditIndelPolicy::NONE,
    );
    assert!((s_del2_ov - s_del2_none).abs() < 1e-12);
    assert!((s_del2_none - s_del2_explicit).abs() < 1e-12);
}

#[test]
fn durbin_del_emit_scalar_identities_and_fail_closed() {
    use super::indel_scoring::durbin_del_emit_log_odds_from_diffs_nats;

    let ln20 = (20.0_f64).ln();

    // 1. Uniform logits -> exact 0.0
    assert_eq!(
        durbin_del_emit_log_odds_from_diffs_nats(&[0.0_f64; 20]),
        0.0
    );

    // 2. Completely conserved site (p_T(wt) -> 1.0) -> exact -ln(20), zero underflow
    let mut conserved = [-2000.0_f64; 20];
    conserved[0] = 0.0;
    let sc_cons = durbin_del_emit_log_odds_from_diffs_nats(&conserved);
    assert!((sc_cons - (-ln20)).abs() < 1e-12, "conserved={sc_cons}");

    // 3. Extreme favored non-WT (+2000) -> finite, zero exp overflow
    let mut alt_fav = [0.0_f64; 20];
    alt_fav[3] = 2000.0;
    let sc_alt = durbin_del_emit_log_odds_from_diffs_nats(&alt_fav);
    assert!(sc_alt.is_finite() && (sc_alt - (2000.0 - ln20)).abs() < 1e-10);

    // 4. WT at exact uniform background p(wt) == 1/20 despite 18 disallowed AAs at -100 nats:
    //    1 + exp(ln(19)) + 18*exp(-100) == 20 => LSE(diffs) - ln(20) == 0.0 (zero phantom D_KL!)
    let mut uniform_wt_disallowed = [-100.0_f64; 20];
    uniform_wt_disallowed[0] = 0.0;
    uniform_wt_disallowed[1] = (19.0_f64).ln();
    let sc_u = durbin_del_emit_log_odds_from_diffs_nats(&uniform_wt_disallowed);
    assert!(
        sc_u.abs() < 1e-12,
        "WT at p=1/20 with disallowed AAs must score 0.0, got {sc_u}"
    );

    // 5. Non-finite inputs fail closed to 0.0
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut row = [0.0_f64; 20];
        row[5] = bad;
        assert_eq!(durbin_del_emit_log_odds_from_diffs_nats(&row), 0.0);
    }
}

#[test]
fn durbin_del_emit_dual_tower_bounds_temp_monotonicity_and_pvvl_parity() {
    use super::landscape_wire::{
        PvvlEncodeOptions, PvvlEncodeSpec, PvvlLandscapeView, encode_pvvl01,
    };

    let ln20 = (20.0_f64).ln();
    let seq_len = 40usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + 2) % 20).expect("aa"))
        .collect();
    let mut h_s3d = vec![[-25.0_f32; 20]; seq_len];
    let mut h_evo = vec![[-25.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        let wi = usize::from(wt_aa[i]);
        h_s3d[i][wi] = 25.0;
        h_evo[i][wi] = 25.0;
    }
    let mut fused_base = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d.clone(),
        h_evo.clone(),
        vec![0.5_f32; seq_len],
        vec![0.5_f32; seq_len],
        0.0,
    );
    let zero_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 1.0,
    };
    fused_base.indel_reg_policy = zero_policy;
    fused_base
        .struct3d
        .as_mut()
        .expect("s3d")
        .indel_hmm_logits
        .fill([0.0_f32; 4]);
    fused_base
        .evo
        .as_mut()
        .expect("evo")
        .indel_hmm_logits
        .fill([0.0_f32; 4]);
    let mut h_s3d_shifted = h_s3d;
    let mut h_evo_shifted = h_evo;
    for i in 0..seq_len {
        for a in 0..20 {
            h_s3d_shifted[i][a] += 137.5;
            h_evo_shifted[i][a] -= 89.25;
        }
    }
    let mut fused_shifted = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        h_s3d_shifted,
        h_evo_shifted,
        vec![0.5_f32; seq_len],
        vec![0.5_f32; seq_len],
        0.0,
    );
    fused_shifted.indel_reg_policy = zero_policy;
    fused_shifted
        .struct3d
        .as_mut()
        .expect("s3d")
        .indel_hmm_logits
        .fill([0.0_f32; 4]);
    fused_shifted
        .evo
        .as_mut()
        .expect("evo")
        .indel_hmm_logits
        .fill([0.0_f32; 4]);
    let s_base = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_base, &wt_aa, (10, 11), b"");
    let s_shift =
        score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_shifted, &wt_aa, (10, 11), b"");
    assert!((s_base - s_shift).abs() < 1e-10);

    let sx0 = IndelTransitionSimplex::from_raw_logits([0.0_f32; 4]);
    let hmm_1aa = sx0.del_open_log_odds() + sx0.del_close_log_odds();
    assert!(((s_base - hmm_1aa) - (-ln20)).abs() < 1e-6);

    let pvvl_buf = encode_pvvl01(
        &PvvlEncodeSpec {
            fused: &fused_base,
            window_start_1: 1,
            full_seq_len: u32::try_from(seq_len).expect("u32"),
            functional_lock_mask: None,
            gnm_dynamics: None,
        },
        PvvlEncodeOptions::default(),
    )
    .expect("encode pvvl01");
    let pvvl = PvvlLandscapeView::validate_and_view(pvvl_buf.as_bytes()).expect("view pvvl01");
    let s_wire = pvvl
        .score_indel_edit_span_nats((10, 11), b"")
        .expect("wire");
    assert!((s_base - s_wire).abs() < 1e-5);
    // 30-aa truncation must remain strongly negative (truncation_outranks_wt == false)
    assert!(
        score_pvvep08_indel_edit_span_unified_mdi_nats(&fused_base, &wt_aa, (10, 40), b"") < -30.0
    );
}

#[test]
fn durbin_del_emit_temp_monotonicity_and_inactive_tower_isolation() {
    let seq_len = 24usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + 2) % 20).expect("aa"))
        .collect();
    let sx0 = IndelTransitionSimplex::from_raw_logits([0.0_f32; 4]);
    let hmm_1aa = sx0.del_open_log_odds() + sx0.del_close_log_odds();
    let zero_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 1.0,
    };
    let mut h_mod = vec![[0.0_f32; 20]; seq_len];
    for i in 0..seq_len {
        h_mod[i][usize::from(wt_aa[i])] = 3.0;
    }
    let mut prev_emit = f64::NEG_INFINITY;
    for temp in [0.5_f32, 1.0, 2.0, 4.0] {
        let mut f = make_rm187_dual_fused_fixture(
            seq_len,
            &wt_aa,
            vec![[0.0_f32; 20]; seq_len],
            h_mod.clone(),
            vec![0.0_f32; seq_len],
            vec![1.0_f32; seq_len],
            0.0,
        );
        f.indel_reg_policy = zero_policy;
        f.evo
            .as_mut()
            .expect("evo")
            .indel_hmm_logits
            .fill([0.0_f32; 4]);
        f.evo_potts_temp = temp;
        let emit =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&f, &wt_aa, (10, 11), b"") - hmm_1aa;
        assert!(emit <= 0.0 && emit > prev_emit);
        prev_emit = emit;
    }
    let mut f_iso = make_rm187_dual_fused_fixture(
        seq_len,
        &wt_aa,
        vec![[0.0_f32; 20]; seq_len],
        h_mod,
        vec![0.0_f32; seq_len],
        vec![1.0_f32; seq_len],
        0.0,
    );
    let clean_score = score_pvvep08_indel_edit_span_unified_mdi_nats(&f_iso, &wt_aa, (10, 11), b"");
    f_iso.struct3d_cond_w.as_mut().expect("s3d cond_w")[10][0] = f64::NAN;
    assert_eq!(
        clean_score.to_bits(),
        score_pvvep08_indel_edit_span_unified_mdi_nats(&f_iso, &wt_aa, (10, 11), b"").to_bits()
    );
}
