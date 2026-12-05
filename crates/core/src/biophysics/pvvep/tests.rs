//! Unit tests for `pvault_core::biophysics::pvvep` (`d=128`, `d=160`, `K=1..=5`, Potts gauge,
//! exact multi-mutant Hamiltonian identity, native indel scorer, and fail-closed wire validation).

use super::*;

struct SyntheticProteinFixture {
    seq_len: usize,
    coords: Vec<f32>,
    cmask: Vec<bool>,
    dssp_3di: Vec<u8>,
    hse: Vec<f32>,
    plddt: Vec<f32>,
    shell0: Vec<u8>,
    scalars: Vec<f32>,
    has_msa: Vec<bool>,
    row_offsets: Vec<u32>,
    edge_dst: Vec<u16>,
    edge_val: Vec<f32>,
    wt_aa: Vec<u8>,
}

impl SyntheticProteinFixture {
    fn new(seq_len: usize) -> Self {
        let mut coords = Vec::with_capacity(seq_len * 12);
        let mut cmask = Vec::with_capacity(seq_len);
        let mut dssp_3di = Vec::with_capacity(seq_len);
        let mut hse = Vec::with_capacity(seq_len * 2);
        let mut plddt = Vec::with_capacity(seq_len);
        let mut shell0 = Vec::with_capacity(seq_len * 20);
        let mut scalars = Vec::with_capacity(seq_len * 4);
        let mut has_msa = Vec::with_capacity(seq_len);
        let mut wt_aa = Vec::with_capacity(seq_len);

        for pos in 0..seq_len {
            let pos_f = pos as f32;
            let angle = pos_f * 1.745_329_3;
            let ca_xyz = [2.3 * angle.cos(), 2.3 * angle.sin(), 1.5 * pos_f];
            let n_xyz = [ca_xyz[0] - 1.0, ca_xyz[1] - 0.5, ca_xyz[2] - 0.9];
            let c_xyz = [ca_xyz[0] + 1.0, ca_xyz[1] + 0.4, ca_xyz[2] + 0.9];
            let o_xyz = [c_xyz[0] + 0.8, c_xyz[1] - 0.7, c_xyz[2] + 0.2];
            coords.extend_from_slice(&n_xyz);
            coords.extend_from_slice(&ca_xyz);
            coords.extend_from_slice(&c_xyz);
            coords.extend_from_slice(&o_xyz);
            cmask.push(true);
            dssp_3di.push(pack_dssp_3di_u8(1, u8::try_from(pos % 20).unwrap_or(0)));
            hse.push(0.4);
            hse.push(0.6);
            plddt.push(92.0);

            let mut probs = [0.02_f64; 20];
            probs[pos % 20] = 0.62;
            shell0.extend_from_slice(&quantize_simplex_20_u8(&probs));
            scalars.extend_from_slice(&[0.7, 0.2, 0.05, 0.01]);
            has_msa.push(true);
            wt_aa.push(u8::try_from(pos % 20).unwrap_or(0));
        }

        let mut row_offsets = Vec::with_capacity(seq_len + 1);
        let mut edge_dst = Vec::new();
        let mut edge_val = Vec::new();
        for pos in 0..seq_len {
            row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
            if pos + 10 < seq_len {
                edge_dst.push(u16::try_from(pos + 10).unwrap_or(0));
                edge_val.push(0.45);
            }
            if pos >= 10 {
                edge_dst.push(u16::try_from(pos - 10).unwrap_or(0));
                edge_val.push(0.45);
            }
        }
        row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));

        Self {
            seq_len,
            coords,
            cmask,
            dssp_3di,
            hse,
            plddt,
            shell0,
            scalars,
            has_msa,
            row_offsets,
            edge_dst,
            edge_val,
            wt_aa,
        }
    }

    fn as_input(&self, regime: PvvepModalityRegime) -> PvvepProteinInput<'_> {
        PvvepProteinInput {
            seq_len: self.seq_len,
            crop_start: 0,
            orig_len: self.seq_len,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &self.coords,
                coord_mask: &self.cmask,
                dssp_3di_u8: Some(&self.dssp_3di),
                hse_up_down: Some(&self.hse),
                plddt: Some(&self.plddt),
                modality: PvvepStructureModality::AlphaFold,
                resolution_hundredths: 0,
            }),
            phylo_msa: Some(PvvepPhyloMsaInput {
                shell_profiles_u8: [Some(&self.shell0), None, None],
                shell_log1p_neff: [3.2, 0.0, 0.0],
                tier_neff: 24.0,
                tier_scalars: Some(&self.scalars),
                has_msa_col: &self.has_msa,
                apc_mi: Some(PvvepApcMiCsr {
                    row_offsets: &self.row_offsets,
                    base_offset: 0,
                    edge_dst: &self.edge_dst,
                    edge_val: &self.edge_val,
                    is_window_local: false,
                }),
            }),
            regime_override: Some(regime),
        }
    }
}

fn brute_force_potts_energy(output: &PvvepPottsOutput, seq: &[u8]) -> f64 {
    let l = output.seq_len;
    let k = output.k_neighbors;
    let mut h_sum = 0.0_f64;
    let mut j_sum = 0.0_f64;
    for i in 0..l {
        let ai = usize::from(seq[i]);
        if ai >= NUM_AA_CHANNELS {
            continue;
        }
        h_sum += f64::from(output.h_i[i][ai]);
        for s in 0..k {
            let e = i * k + s;
            if !output.graph.edge_mask[e] {
                continue;
            }
            let j = output.graph.nbr_idx[e] as usize;
            let aj = usize::from(seq[j]);
            if aj >= NUM_AA_CHANNELS {
                continue;
            }
            j_sum += f64::from(output.j_ij[e * 400 + ai * 20 + aj]);
        }
    }
    h_sum + 0.5_f64 * j_sum
}

fn assert_potts_gauge_invariants(out: &PvvepPottsOutput) {
    let seq_len = out.seq_len;
    let k_nbr = out.k_neighbors;
    for src in 0..seq_len {
        let hs: f32 = out.h_i[src].iter().sum();
        assert!(hs.abs() < 1e-5, "h_i not zero-sum at {src}: {hs}");
        assert!(out.indel_logits[src][0].is_finite() && out.indel_logits[src][1].is_finite());
        for slot in 0..k_nbr {
            let edge_idx = src * k_nbr + slot;
            let rev = out.graph.rev_edge_slot[edge_idx];
            if out.graph.edge_mask[edge_idx] && rev >= 0 {
                let dst = out.graph.nbr_idx[edge_idx] as usize;
                let rev_slot = usize::try_from(rev).expect("non-negative rev slot");
                let rev_edge = dst * k_nbr + rev_slot;
                assert_eq!(out.graph.nbr_idx[rev_edge] as usize, src);
                assert_eq!(
                    usize::try_from(out.graph.rev_edge_slot[rev_edge]).ok(),
                    Some(slot)
                );
                for aa_a in 0..20 {
                    let mut rsum = 0.0_f32;
                    let mut csum = 0.0_f32;
                    for aa_b in 0..20 {
                        let v_ab = out.j_ij[edge_idx * 400 + aa_a * 20 + aa_b];
                        let v_ba = out.j_ij[rev_edge * 400 + aa_b * 20 + aa_a];
                        assert!(
                            (v_ab - v_ba).abs() < 1e-6,
                            "J_ij asymmetry at ({src},{slot}) vs ({dst},{rev_slot}): {v_ab} != {v_ba}"
                        );
                        rsum += v_ab;
                        csum += out.j_ij[edge_idx * 400 + aa_b * 20 + aa_a];
                    }
                    assert!(rsum.abs() < 1e-4, "J row not zero-sum: {rsum}");
                    assert!(csum.abs() < 1e-4, "J col not zero-sum: {csum}");
                }
            } else {
                for idx in 0..400 {
                    assert_eq!(out.j_ij[edge_idx * 400 + idx], 0.0_f32);
                }
            }
        }
    }
}

#[test]
fn pvvep_supports_d128_and_d160_with_exact_potts_gauge_and_multi_mutant_hamiltonian() {
    let fix = SyntheticProteinFixture::new(40);
    for &hidden_dim in &[128usize, 160usize] {
        let buf = build_synthetic_pvvep_buf(1, hidden_dim, 2, 16, 1000 + hidden_dim as u64);
        let proof = buf.validate().expect("synthetic PVVEP01 validates");
        assert_eq!(proof.config().hidden_dim, hidden_dim);
        let view = PvvepWeightsView::from_validated_bytes(buf.as_bytes(), proof)
            .expect("O(1) view succeeds");
        let mut scratch = PvvepScratch::new();

        for regime in [
            PvvepModalityRegime::Dual3dMsa,
            PvvepModalityRegime::Struct3dOnly,
            PvvepModalityRegime::MsaOnly,
        ] {
            let input = fix.as_input(regime);
            let out = infer_pvvep(&view, &input, &mut scratch).expect("inference succeeds");
            assert_eq!(out.regime, regime);
            assert_potts_gauge_invariants(&out);

            let single_de = score_single_mutant_delta_e(&out, &fix.wt_aa);
            for src in 0..fix.seq_len {
                assert_eq!(single_de[src][usize::from(fix.wt_aa[src])], 0.0_f32);
            }
            let e_wt = brute_force_potts_energy(&out, &fix.wt_aa);
            for muts in [
                vec![(2usize, 5u8), (3usize, 11u8)],
                vec![(1usize, 9u8), (4usize, 17u8), (11usize, 3u8)],
                vec![
                    (0usize, 19u8),
                    (2usize, 7u8),
                    (5usize, 12u8),
                    (12usize, 4u8),
                    (15usize, 8u8),
                ],
            ] {
                let mut mut_seq = fix.wt_aa.clone();
                for &(p, a) in &muts {
                    mut_seq[p] = a;
                }
                let expected = brute_force_potts_energy(&out, &mut_seq) - e_wt;
                let got = score_multi_mutant_delta_e(&out, &fix.wt_aa, &single_de, &muts);
                assert!(
                    (got - expected).abs() < 1e-4,
                    "d={hidden_dim} regime={regime:?} muts={muts:?}: got {got}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn pvvep_k2_ensemble_equals_exact_mean_of_individual_members() {
    let fix = SyntheticProteinFixture::new(36);
    let buf_k2 = build_synthetic_pvvep_buf(2, 128, 2, 16, 777);
    let view_k2 = buf_k2.as_view().expect("K=2 view valid");
    assert_eq!(view_k2.num_members(), 2);

    let stride = view_k2.config().member_stride_bytes;
    let mut single_bufs = Vec::new();
    for m in 0..2 {
        let member_bytes = &buf_k2.as_bytes()
            [PVVEP_HEADER_BYTES + m * stride..PVVEP_HEADER_BYTES + (m + 1) * stride];
        let mut hdr: RawPvvepHeader =
            *bytemuck::from_bytes(&buf_k2.as_bytes()[..PVVEP_HEADER_BYTES]);
        hdr.num_members = 1;
        hdr.payload_bytes = stride as u64;
        hdr.payload_crc32c = crc32c::crc32c(member_bytes);
        let mut sha = crate::sha256::Sha256Hasher::new();
        sha.update(member_bytes);
        hdr.payload_sha256 = sha.finalize_raw();
        hdr.header_crc32c = 0;
        hdr.header_crc32c = compute_header_crc32c(bytemuck::bytes_of(&hdr));
        let mut full = Vec::with_capacity(PVVEP_HEADER_BYTES + stride);
        full.extend_from_slice(bytemuck::bytes_of(&hdr));
        full.extend_from_slice(member_bytes);
        single_bufs.push(AlignedPvvepBuf::from_slice(&full));
    }

    let input = fix.as_input(PvvepModalityRegime::Dual3dMsa);
    let mut sc = PvvepScratch::new();
    let out_k2 = infer_pvvep(&view_k2, &input, &mut sc).expect("K=2 inference");
    let out_m0 =
        infer_pvvep(&single_bufs[0].as_view().expect("m0"), &input, &mut sc).expect("m0 inference");
    let out_m1 =
        infer_pvvep(&single_bufs[1].as_view().expect("m1"), &input, &mut sc).expect("m1 inference");

    for i in 0..fix.seq_len {
        for a in 0..20 {
            let exp = f32::midpoint(out_m0.h_i[i][a], out_m1.h_i[i][a]);
            assert!((out_k2.h_i[i][a] - exp).abs() < 1e-6);
        }
        for c in 0..2 {
            let exp = f32::midpoint(out_m0.indel_logits[i][c], out_m1.indel_logits[i][c]);
            assert!((out_k2.indel_logits[i][c] - exp).abs() < 1e-6);
        }
    }
    for (idx, &v) in out_k2.j_ij.iter().enumerate() {
        let exp = f32::midpoint(out_m0.j_ij[idx], out_m1.j_ij[idx]);
        assert!((v - exp).abs() < 1e-6);
    }
}

#[test]
fn native_indel_scorer_upholds_sign_monotonicity_and_substitution_equivalence() {
    let l = 10;
    let wt_str = "ACDEFGHIKL";
    let wt_aa: Vec<u8> = wt_str
        .bytes()
        .map(|b| crate::types::Residue::from_ascii(b).expect("aa").as_u8())
        .collect();
    let mut h_i = vec![[0.0_f32; 20]; l];
    h_i[3][0] = 1.5;
    h_i[3][3] = -1.5;
    let mut indel_logits = vec![[-6.0_f32, -6.0_f32]; l];
    indel_logits[7] = [-0.5_f32, -0.5_f32];
    let graph = build_dual_graph(
        l,
        0,
        PvvepModalityRegime::MsaOnly,
        None,
        &vec![false; l],
        None,
        DualGraphConfig::for_k(8, 16, 32),
    );
    let out = PvvepPottsOutput {
        seq_len: l,
        k_neighbors: 8,
        regime: PvvepModalityRegime::MsaOnly,
        h_i,
        j_ij: vec![0.0_f32; l * 8 * 400],
        indel_logits,
        graph,
    };
    let single_de = score_single_mutant_delta_e(&out, &wt_aa);

    assert_eq!(
        score_indel_edit(
            &out,
            &wt_aa,
            &single_de,
            wt_str.as_bytes(),
            wt_str.as_bytes()
        ),
        0.0
    );
    let sub_score = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDAFGHIKL");
    let expected_sub = score_multi_mutant_delta_e(&out, &wt_aa, &single_de, &[(3, 0)]);
    assert!((sub_score - expected_sub).abs() < 1e-6);

    let del_loop = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDEFGHKL");
    let del_core = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACEFGHIKL");
    assert!(del_loop < 0.0 && del_core < 0.0 && del_loop > del_core);

    let del_2aa = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDEFGKL");
    assert!(del_2aa < del_loop);

    let ins_loop_1 = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDEFGHIAKL");
    let ins_loop_2 = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDEFGHIAAKL");
    let ins_core_1 = score_indel_edit(&out, &wt_aa, &single_de, wt_str.as_bytes(), b"ACDAEFGHIKL");
    assert!(ins_loop_1 < 0.0 && ins_loop_1 > ins_core_1 && ins_loop_2 < ins_loop_1);
}

#[test]
fn fail_closed_validation_rejects_corrupted_headers_payloads_and_seq_bounds() {
    let valid = build_synthetic_pvvep_buf(1, 32, 1, 8, 99);
    assert!(valid.validate().is_ok());

    let mut bad_magic = valid.clone();
    bad_magic.as_bytes_mut()[0] = b'X';
    assert!(matches!(
        bad_magic.validate(),
        Err(PvvepError::InvalidMagic(_))
    ));

    let mut bad_hcrc = valid.clone();
    bad_hcrc.as_bytes_mut()[44] ^= 0xFF;
    assert!(matches!(
        bad_hcrc.validate(),
        Err(PvvepError::HeaderCrcMismatch { .. })
    ));

    let mut bad_payload = valid.clone();
    let idx = PVVEP_HEADER_BYTES + 16;
    bad_payload.as_bytes_mut()[idx] ^= 0x01;
    assert!(matches!(
        bad_payload.validate(),
        Err(PvvepError::PayloadCrcMismatch { .. })
    ));

    let mut bad_aux = valid.clone();
    {
        let b = bad_aux.as_bytes_mut();
        b[140..144].copy_from_slice(&1u32.to_le_bytes());
        let hcrc = compute_header_crc32c(&b[..PVVEP_HEADER_BYTES]);
        b[44..48].copy_from_slice(&hcrc.to_le_bytes());
    }
    assert!(matches!(
        bad_aux.validate(),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));

    let mut bad_nan = valid.clone();
    {
        let b = bad_nan.as_bytes_mut();
        b[PVVEP_HEADER_BYTES..PVVEP_HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let pcrc = crc32c::crc32c(&b[PVVEP_HEADER_BYTES..]);
        let mut sha = crate::sha256::Sha256Hasher::new();
        sha.update(&b[PVVEP_HEADER_BYTES..]);
        let digest = sha.finalize_raw();
        b[40..44].copy_from_slice(&pcrc.to_le_bytes());
        b[48..80].copy_from_slice(&digest);
        let hcrc = compute_header_crc32c(&b[..PVVEP_HEADER_BYTES]);
        b[44..48].copy_from_slice(&hcrc.to_le_bytes());
    }
    assert!(matches!(
        bad_nan.validate(),
        Err(PvvepError::NonFiniteWeight { .. })
    ));

    // Flip a 64B tail-padding byte after `head_indel.bias` (last 56 bytes) and re-sign CRC/SHA.
    let mut bad_pad = valid.clone();
    {
        let b = bad_pad.as_bytes_mut();
        let last = b.len() - 1;
        b[last] = 0xAA;
        let pcrc = crc32c::crc32c(&b[PVVEP_HEADER_BYTES..]);
        let mut sha = crate::sha256::Sha256Hasher::new();
        sha.update(&b[PVVEP_HEADER_BYTES..]);
        let digest = sha.finalize_raw();
        b[40..44].copy_from_slice(&pcrc.to_le_bytes());
        b[48..80].copy_from_slice(&digest);
        let hcrc = compute_header_crc32c(&b[..PVVEP_HEADER_BYTES]);
        b[44..48].copy_from_slice(&hcrc.to_le_bytes());
    }
    assert!(matches!(
        bad_pad.validate(),
        Err(PvvepError::NonZeroTailPadding { .. })
    ));

    assert!(matches!(
        validate_pvvep_bytes(&valid.as_bytes()[..128]),
        Err(PvvepError::BufferTooShort { .. })
    ));

    let view = valid.as_view().expect("valid view");
    let mut sc = PvvepScratch::new();
    let empty_in = PvvepProteinInput {
        seq_len: 0,
        crop_start: 0,
        orig_len: 0,
        struct_3d: None,
        phylo_msa: None,
        regime_override: None,
    };
    assert!(matches!(
        infer_pvvep(&view, &empty_in, &mut sc),
        Err(PvvepError::EmptySequence)
    ));
    let huge_in = PvvepProteinInput {
        seq_len: MAX_VEP_SEQ_LEN + 1,
        crop_start: 0,
        orig_len: MAX_VEP_SEQ_LEN + 1,
        struct_3d: None,
        phylo_msa: None,
        regime_override: None,
    };
    assert!(matches!(
        infer_pvvep(&view, &huge_in, &mut sc),
        Err(PvvepError::SequenceTooLong { .. })
    ));
}

#[test]
fn window_local_apcmi_csr_preserves_edges_and_global_pos_encoding_on_giant_crop() {
    let fix = SyntheticProteinFixture::new(40);
    let buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 4242);
    let view = buf.as_view().expect("valid synthetic view");
    let mut sc = PvvepScratch::new();

    // Window-local CSR for a giant-protein window [crop_start..crop_start+40) inside orig_len=4000.
    let mut local_in = fix.as_input(PvvepModalityRegime::MsaOnly);
    local_in.crop_start = 1500;
    local_in.orig_len = 4000;
    if let Some(ref mut msa) = local_in.phylo_msa
        && let Some(ref mut csr) = msa.apc_mi
    {
        csr.is_window_local = true;
    }

    let out_crop = infer_pvvep(&view, &local_in, &mut sc).expect("cropped giant window inference");
    // Must retain the exact non-local APC-MI edges (row 0 -> dst 20, etc.) rather than dropping or
    // shifting them by crop_start=1500.
    let mut base_in = fix.as_input(PvvepModalityRegime::MsaOnly);
    base_in.crop_start = 0;
    base_in.orig_len = fix.seq_len;
    let out_base = infer_pvvep(&view, &base_in, &mut sc).expect("base window inference");

    assert_eq!(out_crop.graph.nbr_idx, out_base.graph.nbr_idx);
    assert_eq!(out_crop.graph.edge_mask, out_base.graph.edge_mask);
    assert_eq!(out_crop.graph.apc_mi_val, out_base.graph.apc_mi_val);
    assert!(
        out_crop.graph.apc_mi_val.iter().any(|&v| v > 0.0),
        "window-local APC-MI values must be preserved on crop_start > 0"
    );

    // Meanwhile, full-sequence 1D positional encodings (`crop_start=1500, orig_len=4000`) MUST
    // differ from uncropped (`crop_start=0, orig_len=40`), proving global pos encoding is active.
    let mut max_h_diff = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            max_h_diff = max_h_diff.max((out_crop.h_i[i][a] - out_base.h_i[i][a]).abs());
        }
    }
    assert!(
        max_h_diff > 1e-4,
        "global 1D positional encoding must distinguish crop_start=1500/4000 from 0/40 (diff={max_h_diff})"
    );
}
