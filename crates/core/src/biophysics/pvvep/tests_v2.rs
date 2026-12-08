//! Comprehensive unit tests for `PVVEP02` independent dual-tower wire format, `Struct3dTowerV2`
//! (partner chains, cofactors, `closure_3d`, Potts quarantine), `EvoTowerV2` (PSSM skip + Clade
//! skip), WT-free RMS normalization, `per_residue_convex`/`global` late fusion, multi-mutant
//! symmetry, and affine Durbin Profile-HMM indel scoring.

use super::*;

struct SyntheticV2Fixture {
    seq_len: usize,
    coords: Vec<f32>,
    cmask: Vec<bool>,
    dssp_3di: Vec<u8>,
    hse: Vec<f32>,
    plddt: Vec<f32>,
    cofactor_mask: Vec<u16>,
    cofactor_geom_f16: Vec<u16>,
    closure_3d_f16: Vec<u16>,
    indel_ss_class: Vec<u8>,
    partner_coords: Vec<f32>,
    partner_cmask_u8: Vec<u8>,
    partner_meta: Vec<u32>,
    shell0: Vec<u8>,
    shell1: Vec<u8>,
    scalars: Vec<f32>,
    has_msa: Vec<bool>,
    clade_jump: Vec<u8>,
    clade_depth: Vec<u8>,
    gemme_epi_f16: Vec<u16>,
    gemme_ind_f16: Vec<u16>,
    row_offsets: Vec<u32>,
    edge_dst: Vec<u16>,
    edge_val: Vec<f32>,
    wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
}

const AA_BYTES: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

struct SyntheticPartnerAndApc {
    partner_coords: Vec<f32>,
    partner_cmask_u8: Vec<u8>,
    partner_meta: Vec<u32>,
    row_offsets: Vec<u32>,
    edge_dst: Vec<u16>,
    edge_val: Vec<f32>,
}

fn build_synthetic_partner_and_apc(seq_len: usize, partner_len: usize) -> SyntheticPartnerAndApc {
    let mut partner_coords = Vec::with_capacity(partner_len * 12);
    let mut partner_cmask_u8 = Vec::with_capacity(partner_len);
    let mut partner_meta = Vec::with_capacity(partner_len);
    for p in 0..partner_len {
        let pf = p as f32;
        let ca = [6.2, 1.8 * (pf * 0.6).sin(), 1.5 * pf];
        let n = [ca[0] - 0.9, ca[1] - 0.4, ca[2] - 0.8];
        let c = [ca[0] + 0.9, ca[1] + 0.5, ca[2] + 0.8];
        let o = [c[0] + 0.7, c[1] - 0.6, c[2] + 0.2];
        partner_coords.extend_from_slice(&n);
        partner_coords.extend_from_slice(&ca);
        partner_coords.extend_from_slice(&c);
        partner_coords.extend_from_slice(&o);
        partner_cmask_u8.push(1);
        let chain_id = u32::from(p >= partner_len / 2);
        let res_idx = u32::try_from(p % (partner_len / 2).max(1)).unwrap_or(0);
        partner_meta.push((res_idx << 16) | chain_id);
    }

    let mut row_offsets = Vec::with_capacity(seq_len + 1);
    let mut edge_dst = Vec::new();
    let mut edge_val = Vec::new();
    for pos in 0..seq_len {
        row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
        if pos + 9 < seq_len {
            edge_dst.push(u16::try_from(pos + 9).unwrap_or(0));
            edge_val.push(0.55);
        }
        if pos >= 9 {
            edge_dst.push(u16::try_from(pos - 9).unwrap_or(0));
            edge_val.push(0.55);
        }
    }
    row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
    SyntheticPartnerAndApc {
        partner_coords,
        partner_cmask_u8,
        partner_meta,
        row_offsets,
        edge_dst,
        edge_val,
    }
}

impl SyntheticV2Fixture {
    fn new(seq_len: usize, partner_len: usize) -> Self {
        let mut coords = Vec::with_capacity(seq_len * 12);
        let mut cmask = Vec::with_capacity(seq_len);
        let mut dssp_3di = Vec::with_capacity(seq_len);
        let mut hse = Vec::with_capacity(seq_len * 2);
        let mut plddt = Vec::with_capacity(seq_len);
        let mut cofactor_mask = Vec::with_capacity(seq_len);
        let mut cofactor_geom_f16 = Vec::with_capacity(seq_len * 2);
        let mut closure_3d_f16 = Vec::with_capacity(seq_len * 5);
        let mut indel_ss_class = Vec::with_capacity(seq_len);
        let mut shell0 = Vec::with_capacity(seq_len * 20);
        let mut shell1 = Vec::with_capacity(seq_len * 20);
        let mut scalars = Vec::with_capacity(seq_len * 4);
        let mut has_msa = Vec::with_capacity(seq_len);
        let mut clade_jump = Vec::with_capacity(seq_len * 20);
        let mut clade_depth = Vec::with_capacity(seq_len * 20);
        let mut gemme_epi_f16 = Vec::with_capacity(seq_len * 20);
        let mut gemme_ind_f16 = Vec::with_capacity(seq_len * 20);
        let mut wt_aa = Vec::with_capacity(seq_len);
        let mut wt_ascii = Vec::with_capacity(seq_len);

        for pos in 0..seq_len {
            let pos_f = pos as f32;
            let angle = pos_f * 1.745_329_3;
            let ca = [2.3 * angle.cos(), 2.3 * angle.sin(), 1.5 * pos_f];
            let n = [ca[0] - 1.0, ca[1] - 0.5, ca[2] - 0.9];
            let c = [ca[0] + 1.0, ca[1] + 0.4, ca[2] + 0.9];
            let o = [c[0] + 0.8, c[1] - 0.7, c[2] + 0.2];
            coords.extend_from_slice(&n);
            coords.extend_from_slice(&ca);
            coords.extend_from_slice(&c);
            coords.extend_from_slice(&o);
            cmask.push(true);
            dssp_3di.push(pack_dssp_3di_u8(1, u8::try_from(pos % 20).unwrap_or(0)));
            hse.extend_from_slice(&[0.35, 0.65]);
            plddt.push(if pos % 5 == 0 { 45.0 } else { 92.0 });

            if pos == 3 || pos == 4 {
                cofactor_mask.push(
                    CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX
                        | CofactorPocketBits::HAS_BACKBONE_DONOR,
                );
                cofactor_geom_f16.push(f32_to_f16_bits(0.45));
                cofactor_geom_f16.push(f32_to_f16_bits(0.75));
            } else {
                cofactor_mask.push(0);
                cofactor_geom_f16.push(0);
                cofactor_geom_f16.push(0);
            }
            for &v in &[0.8_f32, 0.25, 0.6, 0.4, 0.5] {
                closure_3d_f16.push(f32_to_f16_bits(v));
            }
            indel_ss_class
                .push(u8::try_from(pos % 7).unwrap_or(0) | PVVEP02_INDEL_SS_CA_BRIDGE_VALID_BIT);

            let mut p0 = [0.015_f64; 20];
            p0[pos % 20] = 0.715;
            shell0.extend_from_slice(&quantize_simplex_20_u8(&p0));
            let mut p1 = [0.03_f64; 20];
            p1[(pos + 3) % 20] = 0.43;
            shell1.extend_from_slice(&quantize_simplex_20_u8(&p1));

            scalars.extend_from_slice(&[0.72, 0.18, 0.08, 0.02]);
            has_msa.push(true);

            for a in 0..20 {
                clade_jump.push(u8::try_from((pos * 7 + a * 11) % 200 + 20).unwrap_or(100));
                clade_depth.push(u8::try_from((pos * 5 + a * 13) % 200 + 10).unwrap_or(100));
                let centered = (((pos * 3 + a * 7) % 20) as f32) - 9.5_f32;
                gemme_epi_f16.push(f32_to_f16_bits(0.35_f32 * centered));
                gemme_ind_f16.push(f32_to_f16_bits(-0.25_f32 * centered));
            }

            let aa = u8::try_from(pos % 20).unwrap_or(0);
            wt_aa.push(aa);
            wt_ascii.push(AA_BYTES[usize::from(aa)]);
        }

        // Place partner residues close (~6 A) to query residues 0..partner_len across two chains
        let extra = build_synthetic_partner_and_apc(seq_len, partner_len);

        Self {
            seq_len,
            coords,
            cmask,
            dssp_3di,
            hse,
            plddt,
            cofactor_mask,
            cofactor_geom_f16,
            closure_3d_f16,
            indel_ss_class,
            partner_coords: extra.partner_coords,
            partner_cmask_u8: extra.partner_cmask_u8,
            partner_meta: extra.partner_meta,
            shell0,
            shell1,
            scalars,
            has_msa,
            clade_jump,
            clade_depth,
            gemme_epi_f16,
            gemme_ind_f16,
            row_offsets: extra.row_offsets,
            edge_dst: extra.edge_dst,
            edge_val: extra.edge_val,
            wt_aa,
            wt_ascii,
        }
    }

    fn as_input(
        &self,
        modality: PvvepStructureModality,
        include_msa: bool,
    ) -> PvvepProteinInput<'_> {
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
                modality,
                resolution_hundredths: if modality == PvvepStructureModality::Experimental {
                    180
                } else {
                    0
                },
            }),
            phylo_msa: include_msa.then_some(PvvepPhyloMsaInput {
                shell_profiles_u8: [Some(&self.shell0), Some(&self.shell1), None],
                shell_log1p_neff: [3.2, 4.1, 0.0],
                tier_neff: 64.0,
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
            regime_override: None,
        }
    }

    fn s3d_extra(&self, include_partners: bool) -> Pvvep02Struct3dExtra<'_> {
        Pvvep02Struct3dExtra {
            cofactor_class_mask_u16: Some(&self.cofactor_mask),
            cofactor_geom_f16: Some(&self.cofactor_geom_f16),
            closure_3d_f16: Some(&self.closure_3d_f16),
            indel_ss_class_u8: Some(&self.indel_ss_class),
            partners: include_partners.then_some(Pvvep02PartnerInput {
                coords_n_ca_c_o_f32: &self.partner_coords,
                coord_mask_u8: &self.partner_cmask_u8,
                partner_meta_u32: &self.partner_meta,
            }),
        }
    }

    fn evo_extra(&self) -> Pvvep02EvoCladeExtra<'_> {
        Pvvep02EvoCladeExtra {
            evo_clade_jump_u8: Some(&self.clade_jump),
            evo_clade_depth_u8: Some(&self.clade_depth),
            gemme_epi_wtfree_f16: Some(&self.gemme_epi_f16),
            gemme_ind_wtfree_f16: Some(&self.gemme_ind_f16),
            prod_gemme_delta_e: None,
        }
    }
}

fn assert_v2_tower_potts_invariants(out: &Pvvep02TowerOutput) {
    let l = out.seq_len;
    let k = out.k_neighbors;
    assert_eq!(out.graph.seq_len, l);
    assert_eq!(out.graph.k_neighbors, k);
    for i in 0..l {
        let hs: f32 = out.h_i[i].iter().sum();
        assert!(hs.abs() < 1e-4, "h_i not zero-sum at {i}: {hs}");
        for &v in &out.indel_hmm_logits[i] {
            assert!(v.is_finite());
        }
        for &v in &out.ins_aa_logits[i] {
            assert!(v.is_finite());
        }
        for s in 0..k {
            let e = i * k + s;
            let rev = out.graph.rev_edge_slot[e];
            if out.graph.edge_mask[e] {
                assert!(
                    (out.graph.nbr_idx[e] as usize) < l,
                    "Potts quarantine violated: nbr_idx={} >= seq_len={l}",
                    out.graph.nbr_idx[e]
                );
            }
            if out.graph.edge_mask[e] && rev >= 0 {
                let j = out.graph.nbr_idx[e] as usize;
                let rs = usize::try_from(rev).unwrap_or(usize::MAX);
                assert!(rs < k);
                let rev_e = j * k + rs;
                assert_eq!(out.graph.nbr_idx[rev_e] as usize, i);
                assert_eq!(
                    usize::try_from(out.graph.rev_edge_slot[rev_e]).ok(),
                    Some(s)
                );
                for a in 0..20 {
                    let mut rsum = 0.0_f32;
                    let mut csum = 0.0_f32;
                    for b in 0..20 {
                        let v_ab = out.j_ij[e * 400 + a * 20 + b];
                        let v_ba = out.j_ij[rev_e * 400 + b * 20 + a];
                        assert!((v_ab - v_ba).abs() < 1e-6);
                        rsum += v_ab;
                        csum += out.j_ij[e * 400 + b * 20 + a];
                    }
                    assert!(rsum.abs() < 1e-4);
                    assert!(csum.abs() < 1e-4);
                }
            } else {
                for idx in 0..400 {
                    assert_eq!(out.j_ij[e * 400 + idx], 0.0_f32);
                }
            }
        }
    }
}

fn brute_force_v2_tower_energy(out: &Pvvep02TowerOutput, seq: &[u8]) -> f64 {
    let l = out.seq_len;
    let k = out.k_neighbors;
    let mut h_sum = 0.0_f64;
    let mut j_sum = 0.0_f64;
    for i in 0..l {
        let ai = usize::from(seq[i]);
        if ai >= NUM_AA_CHANNELS {
            continue;
        }
        h_sum += f64::from(out.h_i[i][ai]);
        for s in 0..k {
            let e = i * k + s;
            if !out.graph.edge_mask[e] {
                continue;
            }
            let j = out.graph.nbr_idx[e] as usize;
            let aj = usize::from(seq[j]);
            if aj >= NUM_AA_CHANNELS {
                continue;
            }
            j_sum += f64::from(out.j_ij[e * 400 + ai * 20 + aj]);
        }
    }
    h_sum + 0.5_f64 * j_sum
}

#[test]
fn pvvep02_header_validation_and_unified_v1_v2_dispatch() {
    // 1. Unified validator handles both PVVEP01 and PVVEP02 seamlessly
    let v1_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 11);
    let any_v1 = validate_pvvep_any_bytes(v1_buf.as_bytes()).expect("V1 validates via any");
    assert!(matches!(any_v1, PvvepAnyWeightsProof::V1(_)));
    assert!(matches!(
        PvvepAnyWeightsView::from_validated_bytes(v1_buf.as_bytes(), any_v1).expect("V1 O(1) view"),
        PvvepAnyWeightsView::V1(_)
    ));

    // Dual-tower V2 with both skips
    let dual_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    let any_v2 = validate_pvvep_any_bytes(dual_buf.as_bytes()).expect("V2 validates via any");
    let PvvepAnyWeightsProof::V2(proof) = any_v2 else {
        panic!("expected V2 proof");
    };
    assert!(proof.config().has_struct3d());
    assert!(proof.config().has_evo());
    assert_eq!(proof.config().num_members_3d(), 1);
    assert_eq!(proof.config().num_members_evo(), 1);
    let evo_cfg = proof.config().evo.expect("evo cfg");
    assert!(evo_cfg.use_pssm_skip && evo_cfg.use_clade_skip);
    let view = Pvvep02WeightsView::from_validated_bytes(dual_buf.as_bytes(), proof)
        .expect("O(1) V2 view succeeds");
    assert!(view.struct3d_member(0).is_some());
    assert!(view.evo_member(0).is_some());

    // Struct3d-only V2
    let s3d_only = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 2,
        num_members_evo: 0,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        ..SyntheticPvvep02Spec::default()
    });
    let s3d_proof = validate_pvvep02_bytes(s3d_only.as_bytes()).expect("s3d-only validates");
    assert!(s3d_proof.config().has_struct3d() && !s3d_proof.config().has_evo());
    assert_eq!(s3d_proof.config().num_members_3d(), 2);

    // Evo-only V2 (no skips)
    let evo_only = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 2,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        ..SyntheticPvvep02Spec::default()
    });
    let evo_proof = validate_pvvep02_bytes(evo_only.as_bytes()).expect("evo-only validates");
    assert!(!evo_proof.config().has_struct3d() && evo_proof.config().has_evo());
    assert_eq!(evo_proof.config().num_members_evo(), 2);
}

#[test]
fn pvvep02_fail_closed_corruption_rejection() {
    let base = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());

    // 1. Buffer too short
    assert!(matches!(
        validate_pvvep02_bytes(&base.as_bytes()[..256]),
        Err(PvvepError::BufferTooShort { .. })
    ));

    // 2. Bad magic
    let mut bad_magic = base.clone();
    bad_magic.as_bytes_mut()[6] = b'9';
    assert!(matches!(
        validate_pvvep02_bytes(bad_magic.as_bytes()),
        Err(PvvepError::InvalidMagic(_))
    ));

    // 3. Header CRC mismatch
    let mut bad_hdr_crc = base.clone();
    bad_hdr_crc.as_bytes_mut()[120] ^= 0x01;
    assert!(matches!(
        validate_pvvep02_bytes(bad_hdr_crc.as_bytes()),
        Err(PvvepError::HeaderCrcMismatch { .. })
    ));

    // 4. Payload CRC mismatch
    let mut bad_pay_crc = base.clone();
    bad_pay_crc.as_bytes_mut()[PVVEP02_HEADER_BYTES + 16] ^= 0x80;
    assert!(matches!(
        validate_pvvep02_bytes(bad_pay_crc.as_bytes()),
        Err(PvvepError::PayloadCrcMismatch { .. })
    ));

    // 5. Unknown header flag bit (with recomputed header CRC)
    let mut bad_flag = base.clone();
    {
        let raw = bad_flag.as_bytes_mut();
        let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
        hdr.flags |= 1 << 9;
        hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    }
    assert!(matches!(
        validate_pvvep02_bytes(bad_flag.as_bytes()),
        Err(PvvepError::UnsupportedFlags(_))
    ));

    // 6. Non-zero reserved tail byte (with recomputed header CRC)
    let mut bad_res = base.clone();
    {
        let raw = bad_res.as_bytes_mut();
        let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
        hdr.reserved[17] = 1;
        hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    }
    assert!(matches!(
        validate_pvvep02_bytes(bad_res.as_bytes()),
        Err(PvvepError::NonZeroReservedBytes)
    ));

    // 7. s3d_aux_heads_exported != 0 (with recomputed header CRC)
    let mut bad_aux = base.clone();
    {
        let raw = bad_aux.as_bytes_mut();
        let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
        hdr.s3d_aux_heads_exported = 1;
        hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    }
    assert!(matches!(
        validate_pvvep02_bytes(bad_aux.as_bytes()),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));

    // 8. Non-finite weight (with recomputed payload CRC, SHA256, and header CRC)
    let mut nan_w = base.clone();
    {
        let raw = nan_w.as_bytes_mut();
        raw[PVVEP02_HEADER_BYTES..PVVEP02_HEADER_BYTES + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        let payload = &raw[PVVEP02_HEADER_BYTES..];
        let pcrc = crc32c::crc32c(payload);
        let mut sha = crate::sha256::Sha256Hasher::new();
        sha.update(payload);
        let psha = sha.finalize_raw();
        let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
        hdr.payload_crc32c = pcrc;
        hdr.payload_sha256 = psha;
        hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    }
    assert!(matches!(
        validate_pvvep02_bytes(nan_w.as_bytes()),
        Err(PvvepError::NonFiniteWeight { .. })
    ));

    // 9. Unsupported fusion mode
    let mut bad_fus = base.clone();
    {
        let raw = bad_fus.as_bytes_mut();
        let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
        hdr.fusion_mode = 99;
        hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
        raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    }
    assert!(matches!(
        validate_pvvep02_bytes(bad_fus.as_bytes()),
        Err(PvvepError::UnsupportedFusionMode(99))
    ));
}

#[test]
fn pvvep02_struct3d_partner_cofactor_closure_and_potts_quarantine() {
    let fix = SyntheticV2Fixture::new(32, 12);
    let buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 2,
        num_members_evo: 0,
        hidden_dim: 32,
        s3d_num_layers: 2,
        k_neighbors: 16,
        partner_k_neighbors: 4,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        seed: 777,
        ..SyntheticPvvep02Spec::default()
    });
    let view = Pvvep02WeightsView::from_bytes(buf.as_bytes()).expect("valid V2 view");
    let mut scratch = Pvvep02Scratch::new();

    // Run with partners + cofactors + closure_3d
    let inp_with_msa = fix.as_input(PvvepStructureModality::Experimental, true);
    let extra_full = fix.s3d_extra(true);
    let out_full =
        run_pvvep02_struct3d_forward(&view, &inp_with_msa, Some(&extra_full), &mut scratch)
            .expect("s3d forward with partners");
    assert_v2_tower_potts_invariants(&out_full);

    // Strict zero-MSA isolation: removing MSA must yield bit-identical Struct3d outputs!
    let inp_no_msa = fix.as_input(PvvepStructureModality::Experimental, false);
    let out_no_msa =
        run_pvvep02_struct3d_forward(&view, &inp_no_msa, Some(&extra_full), &mut scratch)
            .expect("s3d forward without msa");
    assert_eq!(out_full.h_i, out_no_msa.h_i);
    assert_eq!(out_full.j_ij, out_no_msa.j_ij);
    assert_eq!(out_full.indel_hmm_logits, out_no_msa.indel_hmm_logits);
    assert_eq!(out_full.ins_aa_logits, out_no_msa.ins_aa_logits);

    // Partner chains must actually influence query site fields near the interface
    let extra_no_partner = fix.s3d_extra(false);
    let out_no_partner =
        run_pvvep02_struct3d_forward(&view, &inp_no_msa, Some(&extra_no_partner), &mut scratch)
            .expect("s3d forward without partners");
    let mut max_partner_diff = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            max_partner_diff =
                max_partner_diff.max((out_full.h_i[i][a] - out_no_partner.h_i[i][a]).abs());
        }
    }
    assert!(
        max_partner_diff > 1e-9,
        "partner chains should perturb interface query h_i (max_diff={max_partner_diff})"
    );

    // Cofactor + closure extras must also perturb h_i vs None
    let out_no_extra = run_pvvep02_struct3d_forward(&view, &inp_no_msa, None, &mut scratch)
        .expect("s3d forward with no extra");
    let mut max_extra_diff = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            max_extra_diff =
                max_extra_diff.max((out_no_partner.h_i[i][a] - out_no_extra.h_i[i][a]).abs());
        }
    }
    assert!(
        max_extra_diff > 1e-4,
        "cofactor/closure extras should perturb query h_i (max_diff={max_extra_diff})"
    );

    // Calling Evo on Struct3d-only model fails closed with TowerNotPresent
    assert!(matches!(
        run_pvvep02_evo_forward(&view, &inp_with_msa, None, &mut scratch),
        Err(PvvepError::TowerNotPresent(_))
    ));
}

#[test]
fn pvvep02_evo_pssm_and_clade_skip_and_masked_col_zero_guarantee() {
    let mut fix = SyntheticV2Fixture::new(32, 0);
    // Mask column 7 so has_msa_col[7] == false
    fix.has_msa[7] = false;

    let buf_both = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        hidden_dim: 32,
        evo_num_layers: 2,
        k_neighbors: 16,
        evo_use_pssm_skip: true,
        evo_use_clade_skip: true,
        seed: 555,
        ..SyntheticPvvep02Spec::default()
    });
    let view = Pvvep02WeightsView::from_bytes(buf_both.as_bytes()).expect("valid evo view");
    let mut scratch = Pvvep02Scratch::new();

    let inp_with_3d = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let evo_ex = fix.evo_extra();
    let out_a = run_pvvep02_evo_forward(&view, &inp_with_3d, Some(&evo_ex), &mut scratch)
        .expect("evo forward with skips");
    assert_v2_tower_potts_invariants(&out_a);

    // Strict zero-3D isolation: dropping struct_3d yields bit-identical Evo outputs!
    let mut inp_no_3d = inp_with_3d;
    inp_no_3d.struct_3d = None;
    let out_b = run_pvvep02_evo_forward(&view, &inp_no_3d, Some(&evo_ex), &mut scratch)
        .expect("evo forward without 3D");
    assert_eq!(out_a.h_i, out_b.h_i);
    assert_eq!(out_a.j_ij, out_b.j_ij);

    // Clade skip alters unmasked columns when clade_extra is supplied vs None
    let out_no_clade = run_pvvep02_evo_forward(&view, &inp_no_3d, None, &mut scratch)
        .expect("evo forward without clade extra");
    let mut max_clade_diff = 0.0_f32;
    for a in 0..20 {
        max_clade_diff = max_clade_diff.max((out_b.h_i[3][a] - out_no_clade.h_i[3][a]).abs());
    }
    assert!(
        max_clade_diff > 1e-4,
        "clade skip + clade features should perturb unmasked col 3 (diff={max_clade_diff})"
    );

    // Changing raw clade_jump/clade_depth at a MASKED column (col 7, has_msa_col == false) must
    // produce bit-identical output because both feature builder and skip zero masked columns!
    let mut fix_perturbed = SyntheticV2Fixture::new(32, 0);
    fix_perturbed.has_msa[7] = false;
    for a in 0..20 {
        fix_perturbed.clade_jump[7 * 20 + a] = 255;
        fix_perturbed.clade_depth[7 * 20 + a] = 255;
        fix_perturbed.shell0[7 * 20 + a] = 12;
    }
    let inp_p = fix_perturbed.as_input(PvvepStructureModality::None, true);
    let ex_p = fix_perturbed.evo_extra();
    let out_p = run_pvvep02_evo_forward(&view, &inp_p, Some(&ex_p), &mut scratch)
        .expect("evo forward perturbed masked col");
    assert_eq!(out_b.h_i, out_p.h_i);
}

#[test]
fn pvvep02_per_residue_convex_and_global_fusion_invariants() {
    // 1. Experimental ignores B-factors / pLDDT; AlphaFold scales linearly by pLDDT/100
    let cm = [true, true, false, true];
    let b_factors = [-2.0_f32, -0.5, 0.0, 5.0];
    let gaps = [0.0_f32, 0.9, 0.0, 1.0];
    let (a_exp, b_exp) = compute_v2_per_residue_fusion_weights(
        4,
        Some(&cm),
        Some(&b_factors),
        PvvepStructureModality::Experimental,
        Some(&gaps),
        100.0,
        true,
        1.0,
        8.0,
    );
    for i in 0..4 {
        assert!((a_exp[i] + b_exp[i] - 1.0).abs() < 1e-6);
    }
    assert!(a_exp[0] > 0.5);
    assert!(a_exp[1] > a_exp[0]); // high gap trusts 3D more
    assert!((a_exp[2] - 0.0).abs() < 1e-6 && (b_exp[2] - 1.0).abs() < 1e-6); // missing 3D -> 100% Evo
    assert!((a_exp[3] - 1.0).abs() < 1e-6 && (b_exp[3] - 0.0).abs() < 1e-6); // 100% gap -> 100% 3D

    let plddt = [95.0_f32, 30.0, 90.0, 50.0];
    let (a_af, b_af) = compute_v2_per_residue_fusion_weights(
        4,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        Some(&[0.0; 4]),
        100.0,
        true,
        1.0,
        8.0,
    );
    assert!(a_af[0] > a_af[1]);
    assert!(b_af[1] > b_af[0]);

    // 2. Exact orphan fallback (1.0, 0.0) when !has_msa or neff <= 0
    let (a_orp, b_orp) = compute_v2_per_residue_fusion_weights(
        4,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        Some(&gaps),
        0.0,
        false,
        2.0,
        8.0,
    );
    assert_eq!(a_orp, vec![1.0_f32; 4]);
    assert_eq!(b_orp, vec![0.0_f32; 4]);
    assert_eq!(compute_v2_neff_gate(0.0, true, 8.0), 0.0);
    assert_eq!(compute_v2_neff_gate(50.0, false, 8.0), 0.0);
    assert_eq!(compute_v2_neff_gate(f32::NAN, true, 8.0), 0.0);
}

#[test]
fn pvvep02_end_to_end_dual_orphan_msa_fusion_and_multi_mutant_symmetry() {
    // 3. End-to-end dual, orphan, and MSA-only late fusion + exact multi-mutant symmetry
    let fix = SyntheticV2Fixture::new(36, 8);
    let buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    let view = Pvvep02WeightsView::from_bytes(buf.as_bytes()).expect("valid dual view");
    let mut scratch = Pvvep02Scratch::new();

    // Dual per-residue convex
    let inp_dual = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let fused = infer_pvvep02(
        &view,
        &inp_dual,
        Some(&fix.s3d_extra(true)),
        Some(&fix.evo_extra()),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("dual inference");
    assert!(fused.struct3d.is_some() && fused.evo.is_some());
    assert!(fused.sigma_3d.expect("sigma_3d") >= PVVEP02_DEFAULT_RMS_MIN_SCALE);
    assert!(fused.sigma_evo.expect("sigma_evo") >= PVVEP02_DEFAULT_RMS_MIN_SCALE);
    for i in 0..fix.seq_len {
        assert!((fused.alpha_3d[i] + fused.beta_evo[i] - 1.0).abs() < 1e-6);
    }

    let single_de = score_pvvep02_single_mutant(&fused, &fix.wt_aa);
    for i in 0..fix.seq_len {
        assert_eq!(single_de[i][usize::from(fix.wt_aa[i])], 0.0_f32);
    }

    // Single-mutant reduction: m=1 equals exact single_delta_e
    let m1 = score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &single_de, &[(5, 11)]);
    assert!((m1 - f64::from(single_de[5][11])).abs() < 1e-12);

    // Exact permutation symmetry across multi-mutant orderings
    let perm_a = [(2usize, 7u8), (3, 14), (11, 5), (12, 19)];
    let perm_b = [(12usize, 19u8), (2, 7), (11, 5), (3, 14)];
    let sa = score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &single_de, &perm_a);
    let sb = score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &single_de, &perm_b);
    assert!(
        (sa - sb).abs() < 1e-12,
        "multi-mutant asymmetry: {sa} vs {sb}"
    );

    // Orphan 3D-only: exact brute-force (E_3d(mut) - E_3d(wt)) / sigma_3d
    let inp_orphan = fix.as_input(PvvepStructureModality::AlphaFold, false);
    let fused_orp = infer_pvvep02(
        &view,
        &inp_orphan,
        Some(&fix.s3d_extra(true)),
        None,
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("orphan inference");
    assert!(fused_orp.struct3d.is_some() && fused_orp.evo.is_none());
    assert!(fused_orp.alpha_3d.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(fused_orp.beta_evo.iter().all(|&v| v == 0.0));
    let single_orp = score_pvvep02_single_mutant(&fused_orp, &fix.wt_aa);
    let s3d_t = fused_orp.struct3d.as_ref().expect("s3d");
    let sig3 = f64::from(fused_orp.sigma_3d.expect("sig3"));
    let mut mut_seq = fix.wt_aa.clone();
    for &(p, a) in &perm_a {
        mut_seq[p] = a;
    }
    let exp_orp = (brute_force_v2_tower_energy(s3d_t, &mut_seq)
        - brute_force_v2_tower_energy(s3d_t, &fix.wt_aa))
        / sig3;
    let got_orp = score_pvvep02_multi_mutant(&fused_orp, &fix.wt_aa, &single_orp, &perm_a);
    assert!(
        (got_orp - exp_orp).abs() < 1e-4,
        "orphan multi-mutant mismatch: got {got_orp}, expected {exp_orp}"
    );

    // MSA-only: exact brute-force (E_evo(mut) - E_evo(wt)) / sigma_evo
    let mut inp_msa = fix.as_input(PvvepStructureModality::None, true);
    inp_msa.struct_3d = None;
    let fused_msa = infer_pvvep02(
        &view,
        &inp_msa,
        None,
        Some(&fix.evo_extra()),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("msa-only inference");
    assert!(fused_msa.struct3d.is_none() && fused_msa.evo.is_some());
    assert!(fused_msa.alpha_3d.iter().all(|&v| v == 0.0));
    assert!(fused_msa.beta_evo.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    let single_msa = score_pvvep02_single_mutant(&fused_msa, &fix.wt_aa);
    let evo_t = fused_msa.evo.as_ref().expect("evo");
    let sig_e = f64::from(fused_msa.sigma_evo.expect("sig_e"));
    let exp_msa = (brute_force_v2_tower_energy(evo_t, &mut_seq)
        - brute_force_v2_tower_energy(evo_t, &fix.wt_aa))
        / sig_e;
    let got_msa = score_pvvep02_multi_mutant(&fused_msa, &fix.wt_aa, &single_msa, &perm_a);
    assert!(
        (got_msa - exp_msa).abs() < 1e-4,
        "msa-only multi-mutant mismatch: got {got_msa}, expected {exp_msa}"
    );
}

#[test]
fn pvvep02_affine_durbin_indel_monotonicity_and_aa_specificity() {
    let fix = SyntheticV2Fixture::new(24, 0);
    let buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    let view = Pvvep02WeightsView::from_bytes(buf.as_bytes()).expect("valid view");
    let mut scratch = Pvvep02Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let mut fused = infer_pvvep02(
        &view,
        &inp,
        Some(&fix.s3d_extra(false)),
        Some(&fix.evo_extra()),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("dual inference");

    // Set deterministic strongly negative HMM open/extend logits and clear AA preference (Gly=5 >> Trp=18)
    // plus zero Potts fields to isolate affine Durbin HMM + 20-AA emission monotonicity cleanly.
    for t in [&mut fused.struct3d, &mut fused.evo].into_iter().flatten() {
        for i in 0..t.seq_len {
            t.h_i[i] = [0.0; 20];
            t.indel_hmm_logits[i] = [-3.0, -1.0, -3.5, -1.2];
            let mut ins = [-2.0_f32; 20];
            ins[5] = 4.0; // Gly strongly preferred
            ins[18] = -5.0; // Trp strongly disfavored
            t.ins_aa_logits[i] = ins;
        }
        t.j_ij.fill(0.0);
    }
    let single_de = score_pvvep02_single_mutant(&fused, &fix.wt_aa);

    // 1. Exact WT identity == 0.0
    assert_eq!(
        score_pvvep02_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &fix.wt_ascii),
        0.0
    );

    // 2. Equal-length edit delegates identically to score_pvvep02_multi_mutant
    let mut sub_seq = fix.wt_ascii.clone();
    sub_seq[6] = b'W';
    sub_seq[7] = b'G';
    let s_indel_sub =
        score_pvvep02_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &sub_seq);
    let s_multi_sub =
        score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &single_de, &[(6, 18), (7, 5)]);
    assert!((s_indel_sub - s_multi_sub).abs() < 1e-12);

    // 3. Deletion length monotonicity: 0 > del(1) > del(2) > del(3), with affine extension cheaper than open
    let mut del1 = fix.wt_ascii.clone();
    del1.remove(10);
    let mut del2 = fix.wt_ascii.clone();
    del2.drain(10..12);
    let mut del3 = fix.wt_ascii.clone();
    del3.drain(10..13);
    let sd1 = score_pvvep02_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &del1);
    let sd2 = score_pvvep02_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &del2);
    let sd3 = score_pvvep02_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &del3);
    assert!(
        0.0 > sd1 && sd1 > sd2 && sd2 > sd3,
        "del scores: {sd1}, {sd2}, {sd3}"
    );
    // Affine property: marginal penalty of 2nd deleted residue |sd2 - sd1| < opening penalty |sd1|
    assert!((sd1 - sd2) < -sd1);

    // 4. Insertion length monotonicity AND 20-AA sequence specificity (Gly >> Trp)
    let make_ins = |ins: &[u8]| {
        let mut s = Vec::with_capacity(fix.wt_ascii.len() + ins.len());
        s.extend_from_slice(&fix.wt_ascii[..10]);
        s.extend_from_slice(ins);
        s.extend_from_slice(&fix.wt_ascii[10..]);
        s
    };
    let si1_g = score_pvvep02_indel_edit(
        &fused,
        &fix.wt_aa,
        &single_de,
        &fix.wt_ascii,
        &make_ins(b"G"),
    );
    let si2_gg = score_pvvep02_indel_edit(
        &fused,
        &fix.wt_aa,
        &single_de,
        &fix.wt_ascii,
        &make_ins(b"GG"),
    );
    let si3_ggg = score_pvvep02_indel_edit(
        &fused,
        &fix.wt_aa,
        &single_de,
        &fix.wt_ascii,
        &make_ins(b"GGG"),
    );
    let si1_w = score_pvvep02_indel_edit(
        &fused,
        &fix.wt_aa,
        &single_de,
        &fix.wt_ascii,
        &make_ins(b"W"),
    );
    assert!(
        0.0 > si1_g && si1_g > si2_gg && si2_gg > si3_ggg,
        "ins len: {si1_g}, {si2_gg}, {si3_ggg}"
    );
    assert!(
        si1_g > si1_w + 5.0,
        "preferred Gly ({si1_g}) must beat disfavored Trp ({si1_w})"
    );
}

fn mutate_v2_header(
    buf: &AlignedPvvepBuf,
    edit: impl FnOnce(&mut RawPvvep02Header),
) -> AlignedPvvepBuf {
    let mut out = buf.clone();
    let raw = out.as_bytes_mut();
    let mut hdr: RawPvvep02Header = *bytemuck::from_bytes(&raw[..PVVEP02_HEADER_BYTES]);
    edit(&mut hdr);
    hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
    raw[..PVVEP02_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    out
}

#[test]
fn pvvep02_v21_header_fail_closed_validation() {
    // 1. Valid v2.1 dual-tower image with all 6 flags (0x3F) and C3dGatedAdditive (mode=2)
    let v21_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        evo_use_pssm_skip: true,
        evo_use_pssm_blosum: true,
        evo_pssm_blosum_k: 16.0,
        evo_use_js_shrink: true,
        evo_js_shrink_k: 64.0,
        evo_use_clade_skip: true,
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditive,
        ..SyntheticPvvep02Spec::default()
    });
    let proof = validate_pvvep02_bytes(v21_buf.as_bytes()).expect("valid v2.1 0x3F image");
    assert_eq!(proof.config().flags, 0x3F);
    assert_eq!(
        proof.config().fusion.fusion_mode,
        Pvvep02FusionMode::C3dGatedAdditive
    );
    assert_eq!(
        proof.config().fusion.fusion_mode.as_str(),
        "c3d_gated_additive"
    );
    let evo_cfg = proof.config().evo.expect("evo cfg");
    assert_eq!(
        evo_cfg.pssm_blosum,
        Some(Pvvep02PssmBlosumConfig { k_pssm: 16.0 })
    );
    assert_eq!(evo_cfg.js_shrink_k, Some(64.0));

    let view = Pvvep02WeightsView::from_validated_bytes(v21_buf.as_bytes(), proof)
        .expect("O(1) v2.1 view");
    let evo_m = view.evo_member(0).expect("evo member 0");
    match evo_m.pssm_prior {
        Pvvep02PssmPriorView::BlosumLogits { logits, k_pssm } => {
            assert_eq!(logits.len(), 400);
            assert!((k_pssm - 16.0).abs() < 1e-6);
        }
        other => panic!("expected BlosumLogits prior, got {other:?}"),
    }

    // 2. Fail-closed: 0x10 set without 0x04
    let no_pssm_skip = mutate_v2_header(&v21_buf, |h| {
        h.flags &= !PVVEP02_FLAG_EVO_USE_PSSM_SKIP;
    });
    assert!(matches!(
        validate_pvvep02_bytes(no_pssm_skip.as_bytes()),
        Err(PvvepError::UnsupportedFlags(_))
    ));

    // 3. Fail-closed: 0x10 set with k_pssm <= 0 / NaN / Inf
    for bad_k in [0.0_f32, -1.0_f32, f32::NAN, f32::INFINITY] {
        let bad = mutate_v2_header(&v21_buf, |h| h.evo_pssm_blosum_k = bad_k);
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::InvalidDimensions(_))
        ));
    }

    // 4. Fail-closed: 0x20 set with k_js <= 0 / NaN / Inf
    for bad_k in [0.0_f32, -4.0_f32, f32::NAN, f32::NEG_INFINITY] {
        let bad = mutate_v2_header(&v21_buf, |h| h.evo_js_shrink_k = bad_k);
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::InvalidDimensions(_))
        ));
    }

    // 5. Fail-closed: k_pssm != 0 or k_js != 0 when flags unset (on v2.0 image)
    let v20_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    let bad_unset_blosum = mutate_v2_header(&v20_buf, |h| h.evo_pssm_blosum_k = 16.0);
    assert!(matches!(
        validate_pvvep02_bytes(bad_unset_blosum.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
    let bad_unset_js = mutate_v2_header(&v20_buf, |h| h.evo_js_shrink_k = 64.0);
    assert!(matches!(
        validate_pvvep02_bytes(bad_unset_js.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 6. Fail-closed: Struct3d-only (num_members_evo == 0) rejects Evo v2.1 flags & non-zero ks
    let s3d_only = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        ..SyntheticPvvep02Spec::default()
    });
    let s3d_bad_js_flag = mutate_v2_header(&s3d_only, |h| {
        h.flags |= PVVEP02_FLAG_EVO_USE_JS_SHRINK;
        h.evo_js_shrink_k = 64.0;
    });
    assert!(matches!(
        validate_pvvep02_bytes(s3d_bad_js_flag.as_bytes()),
        Err(PvvepError::UnsupportedFlags(_))
    ));
    let s3d_bad_k = mutate_v2_header(&s3d_only, |h| h.evo_js_shrink_k = 64.0);
    assert!(matches!(
        validate_pvvep02_bytes(s3d_bad_k.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}

#[test]
fn pvvep02_v21_blosum_skip_depth_adaptivity_and_masked_col_isolation() {
    let mut fix = SyntheticV2Fixture::new(32, 0);
    fix.has_msa[7] = false;

    let buf_blosum = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_pssm_skip: true,
        evo_use_pssm_blosum: true,
        evo_pssm_blosum_k: 16.0,
        evo_use_js_shrink: false,
        evo_use_clade_skip: false,
        seed: 901,
        ..SyntheticPvvep02Spec::default()
    });
    let view_blosum =
        Pvvep02WeightsView::from_bytes(buf_blosum.as_bytes()).expect("valid v2.1 view");
    let mut scratch = Pvvep02Scratch::new();

    // Verify shallow N_eff vs deep N_eff produce distinct BLOSUM-smoothed h_i while keeping masked col isolated
    let mut inp_shallow = fix.as_input(PvvepStructureModality::None, true);
    inp_shallow.struct_3d = None;
    if let Some(ref mut msa) = inp_shallow.phylo_msa {
        msa.tier_neff = 2.0;
    }
    let out_shallow =
        run_pvvep02_evo_forward(&view_blosum, &inp_shallow, None, &mut scratch).expect("shallow");
    assert_v2_tower_potts_invariants(&out_shallow);

    let mut inp_deep = fix.as_input(PvvepStructureModality::None, true);
    inp_deep.struct_3d = None;
    if let Some(ref mut msa) = inp_deep.phylo_msa {
        msa.tier_neff = 500.0;
    }
    let out_deep =
        run_pvvep02_evo_forward(&view_blosum, &inp_deep, None, &mut scratch).expect("deep");
    assert_v2_tower_potts_invariants(&out_deep);

    let mut diff_h = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            diff_h = diff_h.max((out_shallow.h_i[i][a] - out_deep.h_i[i][a]).abs());
        }
    }
    assert!(
        diff_h > 1e-3,
        "BLOSUM pssm_skip must adapt to active-tier N_eff (diff={diff_h})"
    );

    // Perturbing masked column 7 raw profile must leave BLOSUM skip output bit-identical
    let mut fix_p = SyntheticV2Fixture::new(32, 0);
    fix_p.has_msa[7] = false;
    for a in 0..20 {
        fix_p.shell0[7 * 20 + a] = 200;
        fix_p.shell1[7 * 20 + a] = 55;
    }
    let mut inp_p = fix_p.as_input(PvvepStructureModality::None, true);
    inp_p.struct_3d = None;
    if let Some(ref mut msa) = inp_p.phylo_msa {
        msa.tier_neff = 2.0;
    }
    let out_p = run_pvvep02_evo_forward(&view_blosum, &inp_p, None, &mut scratch).expect("masked");
    assert_eq!(out_shallow.h_i, out_p.h_i);
}

#[test]
fn pvvep02_v21_js_shrinkage_exact_ratio_and_orphan_zero() {
    let fix = SyntheticV2Fixture::new(32, 0);
    let base_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_pssm_skip: true,
        evo_use_pssm_blosum: false,
        evo_use_js_shrink: false,
        evo_use_clade_skip: true,
        seed: 733,
        ..SyntheticPvvep02Spec::default()
    });
    // Exact same weights, only toggling header flag 0x20 + evo_js_shrink_k = 64.0
    let js_buf = mutate_v2_header(&base_buf, |h| {
        h.flags |= PVVEP02_FLAG_EVO_USE_JS_SHRINK;
        h.evo_js_shrink_k = 64.0;
    });

    let view_base = Pvvep02WeightsView::from_bytes(base_buf.as_bytes()).expect("base view");
    let view_js = Pvvep02WeightsView::from_bytes(js_buf.as_bytes()).expect("js view");
    let mut scratch = Pvvep02Scratch::new();

    // At tier_neff = 64.0, neff_prot == expm1(6 * (log1p(64)/6)) == 64.0 -> s_j = 64/(64+64) = 0.5
    let mut inp = fix.as_input(PvvepStructureModality::None, true);
    inp.struct_3d = None;
    let evo_ex = fix.evo_extra();
    let out_base =
        run_pvvep02_evo_forward(&view_base, &inp, Some(&evo_ex), &mut scratch).expect("base");
    let out_js = run_pvvep02_evo_forward(&view_js, &inp, Some(&evo_ex), &mut scratch).expect("js");

    // h_i, indel_hmm, ins_aa must be bit-identical; J_ij scaled by exact 0.5
    assert_eq!(out_base.h_i, out_js.h_i);
    assert_eq!(out_base.indel_hmm_logits, out_js.indel_hmm_logits);
    assert_eq!(out_base.ins_aa_logits, out_js.ins_aa_logits);
    let mut max_j_base = 0.0_f32;
    let mut max_j_err = 0.0_f32;
    for (&jb, &jj) in out_base.j_ij.iter().zip(&out_js.j_ij) {
        max_j_base = max_j_base.max(jb.abs());
        max_j_err = max_j_err.max((jj - 0.5_f32 * jb).abs());
    }
    assert!(max_j_base > 1e-3, "expected non-trivial base J_ij");
    assert!(
        max_j_err < 1e-6,
        "JS shrinkage mismatch vs 0.5*J_base: max_err={max_j_err}"
    );

    // Exact orphan (no MSA): neff_prot == 0.0 -> s_j == 0.0 -> J_ij strictly all zeros!
    let mut inp_orphan = fix.as_input(PvvepStructureModality::None, false);
    inp_orphan.struct_3d = None;
    let out_orphan =
        run_pvvep02_evo_forward(&view_js, &inp_orphan, None, &mut scratch).expect("orphan evo");
    assert!(
        out_orphan.j_ij.iter().all(|&v| v == 0.0_f32),
        "orphan EvoTowerV2.1 with JS shrinkage must emit strictly zero J_ij"
    );
}

#[test]
fn pvvep02_v21_c3d_gated_additive_uniformity_and_end_to_end() {
    // 1. Uniform beta_evo & bounded alpha_3d + beta_evo <= 1.0 across pLDDT & missing 3D
    let cm = [true, true, false, true];
    let plddt = [95.0_f32, 30.0, 80.0, 10.0];
    let (a_af, b_af) = compute_v2_c3d_gated_additive_fusion_weights(
        4,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        64.0,
        true,
        2.0,
        8.0,
    );
    let g_p = 64.0_f32 / (64.0_f32 + 8.0_f32);
    let expected_denom = 1.0_f32 + 2.0_f32 * g_p;
    let expected_beta = (2.0_f32 * g_p) / expected_denom;
    for i in 0..4 {
        // Strictly uniform beta_evo across every residue (zero PM-08 cross-region Evo dilution)
        assert_eq!(b_af[i].to_bits(), b_af[0].to_bits());
        assert!((b_af[i] - expected_beta).abs() < 1e-6);
        assert!(a_af[i] + b_af[i] <= 1.0_f32 + 1e-6);
    }
    assert!((a_af[0] - 0.95_f32 / expected_denom).abs() < 1e-6);
    assert!((a_af[1] - 0.30_f32 / expected_denom).abs() < 1e-6);
    assert_eq!(a_af[2].to_bits(), 0.0_f32.to_bits()); // unmodeled 3D muted cleanly
    assert!((a_af[3] - 0.10_f32 / expected_denom).abs() < 1e-6);

    // Experimental ignores B-factors/pLDDT (c_3d == 1.0 wherever coord_mask == true)
    let (a_exp, b_exp) = compute_v2_c3d_gated_additive_fusion_weights(
        4,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::Experimental,
        64.0,
        true,
        2.0,
        8.0,
    );
    assert!((a_exp[0] - 1.0_f32 / expected_denom).abs() < 1e-6);
    assert!((a_exp[1] - 1.0_f32 / expected_denom).abs() < 1e-6);
    assert_eq!(a_exp[2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(b_exp, b_af);

    // Exact orphan fallback (1.0, 0.0)
    let (a_orp, b_orp) = compute_v2_c3d_gated_additive_fusion_weights(
        4,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        0.0,
        false,
        2.0,
        8.0,
    );
    assert_eq!(a_orp, vec![1.0_f32; 4]);
    assert_eq!(b_orp, vec![0.0_f32; 4]);

    // End-to-end C3dGatedAdditive dual-tower inference with all 0x3F v2.1 flags
    let fix = SyntheticV2Fixture::new(32, 0);
    let buf_v21 = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        evo_use_pssm_skip: true,
        evo_use_pssm_blosum: true,
        evo_pssm_blosum_k: 16.0,
        evo_use_js_shrink: true,
        evo_js_shrink_k: 64.0,
        evo_use_clade_skip: true,
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditive,
        ..SyntheticPvvep02Spec::default()
    });
    let view = Pvvep02WeightsView::from_bytes(buf_v21.as_bytes()).expect("valid v2.1 view");
    let mut scratch = Pvvep02Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let fused = infer_pvvep02(
        &view,
        &inp,
        Some(&fix.s3d_extra(false)),
        Some(&fix.evo_extra()),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("v2.1 C3dGatedAdditive dual inference");
    assert_eq!(fused.fusion_mode, Pvvep02FusionMode::C3dGatedAdditive);
    assert!(
        fused
            .beta_evo
            .iter()
            .all(|&b| b.to_bits() == fused.beta_evo[0].to_bits())
    );
    let sde = score_pvvep02_single_mutant(&fused, &fix.wt_aa);
    let m2_a = score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &sde, &[(2, 7), (9, 14)]);
    let m2_b = score_pvvep02_multi_mutant(&fused, &fix.wt_aa, &sde, &[(9, 14), (2, 7)]);
    assert!((m2_a - m2_b).abs() < 1e-12);
}

#[test]
fn pvvep02_v21_idr_tail_invariant_confidence_weighted_sigma() {
    // IDR-tail-invariant confidence-weighted sigma_3d vs uniform sigma_3d
    let l_core = 24usize;
    let l_tail = 96usize;
    let l_tot = l_core + l_tail;
    let make_tower = |len: usize, core_len: usize| -> Pvvep02TowerOutput {
        let mut h_i = vec![[0.0_f32; 20]; len];
        for (i, row) in h_i.iter_mut().enumerate() {
            let amp = if i < core_len { 2.0_f32 } else { 0.05_f32 };
            for (a, slot) in row.iter_mut().enumerate() {
                *slot = if a % 2 == 0 { amp } else { -amp };
            }
        }
        Pvvep02TowerOutput {
            seq_len: len,
            k_neighbors: 4,
            h_i,
            j_ij: vec![0.0_f32; len * 4 * 400],
            indel_hmm_logits: vec![[0.0_f32; 4]; len],
            ins_aa_logits: vec![[0.0_f32; 20]; len],
            graph: DualGraphTensors {
                seq_len: len,
                k_neighbors: 4,
                nbr_idx: vec![0u32; len * 4],
                edge_mask: vec![false; len * 4],
                has_3d_edge: vec![false; len * 4],
                rev_edge_slot: vec![-1i16; len * 4],
                apc_mi_val: vec![0.0_f32; len * 4],
            },
        }
    };
    let wt_core = vec![0u8; l_core];
    let wt_tot = vec![0u8; l_tot];
    let core_tower = make_tower(l_core, l_core);
    let idr_tower = make_tower(l_tot, l_core);

    let sig_core = compute_pvvep02_tower_rms_scale(&core_tower, &wt_core, 1e-6, 1e-3, None);
    let sig_unif_idr = compute_pvvep02_tower_rms_scale(&idr_tower, &wt_tot, 1e-6, 1e-3, None);
    // Unmodeled IDR tail (c_3d == 0.0 on tail, 1.0 on core) -> exact invariance!
    let mut c3d_zero_tail = vec![0.0_f32; l_tot];
    c3d_zero_tail[..l_core].fill(1.0_f32);
    let sig_weighted_exact =
        compute_pvvep02_tower_rms_scale(&idr_tower, &wt_tot, 1e-6, 1e-3, Some(&c3d_zero_tail));
    assert!(
        (sig_weighted_exact - sig_core).abs() < 1e-6,
        "c3d-weighted sigma must be exact-invariant to c_3d=0 IDR tail ({sig_weighted_exact} vs {sig_core})"
    );
    assert!(
        sig_unif_idr < 0.6 * sig_core,
        "uniform sigma should be diluted by long low-signal IDR tail ({sig_unif_idr} vs {sig_core})"
    );

    // Fallback to uniform when sum(site_weights) <= 0
    let zero_w = vec![0.0_f32; l_tot];
    let sig_fallback =
        compute_pvvep02_tower_rms_scale(&idr_tower, &wt_tot, 1e-6, 1e-3, Some(&zero_w));
    assert!((sig_fallback - sig_unif_idr).abs() < 1e-6);
}

#[test]
fn pvvep02_zero_partner_active_k_fast_path_is_bit_identical() {
    // Verify Struct3d monomer fast path (active_k = k_q) matches full k_tot padding bit-for-bit!
    let fix = SyntheticV2Fixture::new(28, 0);
    let buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        hidden_dim: 32,
        s3d_num_layers: 2,
        k_neighbors: 12,
        partner_k_neighbors: 4,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        seed: 314,
        ..SyntheticPvvep02Spec::default()
    });
    let view = Pvvep02WeightsView::from_bytes(buf.as_bytes()).expect("valid s3d view");
    let mut scratch = Pvvep02Scratch::new();

    let inp = fix.as_input(PvvepStructureModality::AlphaFold, false);
    let out_fast =
        run_pvvep02_struct3d_forward(&view, &inp, None, &mut scratch).expect("fast monomer");

    // Add 1 dummy partner node with coord_mask_u8 = [0] (so total_nodes = l_q + 1 forces active_k = k_tot
    // while keeping zero active partner edges -> mathematically identical to monomer!)
    let dummy_coords = [0.0_f32; 12];
    let dummy_cmask = [0u8; 1];
    let dummy_meta = [0u32; 1];
    let extra_dummy_partner = Pvvep02Struct3dExtra {
        partners: Some(Pvvep02PartnerInput {
            coords_n_ca_c_o_f32: &dummy_coords,
            coord_mask_u8: &dummy_cmask,
            partner_meta_u32: &dummy_meta,
        }),
        ..Pvvep02Struct3dExtra::default()
    };
    let out_full_ktot =
        run_pvvep02_struct3d_forward(&view, &inp, Some(&extra_dummy_partner), &mut scratch)
            .expect("full k_tot monomer");

    assert_eq!(out_fast.h_i, out_full_ktot.h_i);
    assert_eq!(out_fast.j_ij, out_full_ktot.j_ij);
    assert_eq!(out_fast.indel_hmm_logits, out_full_ktot.indel_hmm_logits);
    assert_eq!(out_fast.ins_aa_logits, out_full_ktot.ins_aa_logits);
}

fn make_v30_test_spec(j_low_rank: u32) -> SyntheticPvvep02Spec {
    SyntheticPvvep02Spec {
        evo_use_pssm_skip: true,
        evo_use_ctmc_prior: true,
        evo_ctmc_k: 16.0,
        evo_use_js_shrink: true,
        evo_js_shrink_k: 64.0,
        evo_use_clade_skip: true,
        evo_use_gemme_wtfree: true,
        evo_gemme_skip_max_scale: 3.0,
        evo_j_low_rank: j_low_rank,
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
        fusion_cons_lambda: 0.5,
        ..SyntheticPvvep02Spec::default()
    }
}

#[test]
fn pvvep02_v30_header_valid_layouts() {
    // 1. Valid v3.0 Arm A (Dense + CTMC + GEMME + JS + C3dGatedAdditiveCons)
    let arm_a_buf = build_synthetic_pvvep02_buf(make_v30_test_spec(0));
    let proof_a = validate_pvvep02_bytes(arm_a_buf.as_bytes()).expect("valid v3.0 Arm A");
    assert_eq!(proof_a.config().flags, 0x0EF);
    assert_eq!(
        proof_a.config().fusion.fusion_mode,
        Pvvep02FusionMode::C3dGatedAdditiveCons
    );
    assert_eq!(
        proof_a.config().fusion.fusion_mode.as_str(),
        "c3d_gated_additive_cons"
    );
    assert!((proof_a.config().fusion.fusion_cons_lambda - 0.5).abs() < 1e-6);
    let evo_a = proof_a.config().evo.expect("evo cfg");
    assert_eq!(evo_a.node_in_dim, PVVEP02_EVO_NODE_IN_DIM_V3);
    assert_eq!(evo_a.pssm_ctmc_k, Some(16.0));
    assert!(evo_a.use_gemme_wtfree);
    assert_eq!(evo_a.gemme_skip_hidden, PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN);
    assert_eq!(evo_a.j_low_rank, None);

    let view_a = Pvvep02WeightsView::from_validated_bytes(arm_a_buf.as_bytes(), proof_a)
        .expect("O(1) Arm A view");
    let em_a = view_a.evo_member(0).expect("evo member 0");
    assert!(matches!(
        em_a.coupling_head,
        Pvvep02CouplingHeadView::Dense { .. }
    ));
    assert!(matches!(
        em_a.pssm_prior,
        Pvvep02PssmPriorView::ReversibleCtmc {
            eigvecs_v,
            eigvals_lambda,
            pi,
            ..
        } if eigvecs_v.len() == 400 && eigvals_lambda.len() == 20 && pi.len() == 20
    ));
    assert!(em_a.gemme_skip.is_some());

    // 2. Valid v3.0 Arm B (Low-Rank r=8 + CTMC + GEMME + JS + C3dGatedAdditiveCons)
    let arm_b_buf = build_synthetic_pvvep02_buf(make_v30_test_spec(8));
    let proof_b = validate_pvvep02_bytes(arm_b_buf.as_bytes()).expect("valid v3.0 Arm B");
    assert_eq!(proof_b.config().flags, 0x1EF);
    assert!(arm_b_buf.as_bytes().len() < arm_a_buf.as_bytes().len());
    let view_b = Pvvep02WeightsView::from_validated_bytes(arm_b_buf.as_bytes(), proof_b)
        .expect("O(1) Arm B view");
    match view_b.evo_member(0).expect("evo member 0").coupling_head {
        Pvvep02CouplingHeadView::LowRankBilinear {
            rank,
            u_dc,
            head_c_sym,
            head_c_anti,
        } => {
            assert_eq!(rank.get(), 8);
            assert_eq!(u_dc.len(), 20 * 8);
            assert_eq!(head_c_sym.out_dim, 36);
            let anti = head_c_anti.expect("r=8 has anti head");
            assert_eq!(anti.out_dim, 28);
            assert!(anti.bias.is_none());
        }
        Pvvep02CouplingHeadView::Dense { .. } => panic!("expected LowRankBilinear, got Dense"),
    }

    // 3. Valid v3.0 Low-Rank r=1 omits head_c_anti cleanly
    let r1_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_j_low_rank: 1,
        ..SyntheticPvvep02Spec::default()
    });
    let view_r1 = Pvvep02WeightsView::from_bytes(r1_buf.as_bytes()).expect("valid r=1");
    assert!(matches!(
        view_r1.evo_member(0).expect("m0").coupling_head,
        Pvvep02CouplingHeadView::LowRankBilinear {
            rank,
            head_c_anti: None,
            ..
        } if rank.get() == 1
    ));
}

#[test]
fn pvvep02_v30_header_fail_closed_rejections() {
    let arm_a_buf = build_synthetic_pvvep02_buf(make_v30_test_spec(0));
    let arm_b_buf = build_synthetic_pvvep02_buf(make_v30_test_spec(8));

    // Unknown flags (bits 9..=31), CTMC without PSSM_SKIP, and CTMC + BLOSUM mutual exclusion
    for bad in [
        mutate_v2_header(&arm_a_buf, |h| h.flags |= 1u32 << 9),
        mutate_v2_header(&arm_a_buf, |h| h.flags |= 1u32 << 15),
        mutate_v2_header(&arm_a_buf, |h| h.flags |= 1u32 << 31),
        mutate_v2_header(&arm_a_buf, |h| h.flags &= !PVVEP02_FLAG_EVO_USE_PSSM_SKIP),
        mutate_v2_header(&arm_a_buf, |h| {
            h.flags |= PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM;
            h.evo_pssm_blosum_k = 16.0;
        }),
    ] {
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::UnsupportedFlags(_))
        ));
    }

    // Invalid set v3.0 params: ctmc_k, gemme_skip_hidden/max_scale, node_in_dim, j_low_rank, cons_lambda
    let node_in_v2 = u32::try_from(PVVEP02_EVO_NODE_IN_DIM).expect("119 fits in u32");
    for bad in [
        mutate_v2_header(&arm_a_buf, |h| h.evo_ctmc_k = 0.0),
        mutate_v2_header(&arm_a_buf, |h| h.evo_ctmc_k = -1.0),
        mutate_v2_header(&arm_a_buf, |h| h.evo_ctmc_k = f32::NAN),
        mutate_v2_header(&arm_a_buf, |h| h.evo_gemme_skip_hidden = 0),
        mutate_v2_header(&arm_a_buf, |h| h.evo_gemme_skip_max_scale = 0.0),
        mutate_v2_header(&arm_a_buf, |h| h.evo_gemme_skip_max_scale = f32::INFINITY),
        mutate_v2_header(&arm_a_buf, |h| h.evo_node_in_dim = node_in_v2),
        mutate_v2_header(&arm_b_buf, |h| h.evo_j_low_rank = 0),
        mutate_v2_header(&arm_b_buf, |h| h.evo_j_low_rank = 21),
        mutate_v2_header(&arm_a_buf, |h| h.fusion_cons_lambda = -0.01),
        mutate_v2_header(&arm_a_buf, |h| h.fusion_cons_lambda = 1.01),
        mutate_v2_header(&arm_a_buf, |h| h.fusion_cons_lambda = f32::NAN),
    ] {
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::InvalidDimensions(_))
        ));
    }

    // Non-zero (and -0.0 bit-level) unset v3.0 fields on a v2.0 image + non-zero reserved[204]
    let v20_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    for edit in [
        (|h: &mut RawPvvep02Header| h.evo_ctmc_k = 16.0) as fn(&mut RawPvvep02Header),
        |h| h.evo_ctmc_k = -0.0_f32,
        |h| h.evo_gemme_skip_hidden = 16,
        |h| h.evo_gemme_skip_max_scale = 3.0,
        |h| h.evo_gemme_skip_max_scale = -0.0_f32,
        |h| h.evo_j_low_rank = 8,
        |h| h.fusion_cons_lambda = 0.5,
        |h| h.fusion_cons_lambda = -0.0_f32,
    ] {
        let bad = mutate_v2_header(&v20_buf, edit);
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::InvalidDimensions(_))
        ));
    }
    let bad_reserved = mutate_v2_header(&arm_a_buf, |h| h.reserved[199] = 1);
    assert!(matches!(
        validate_pvvep02_bytes(bad_reserved.as_bytes()),
        Err(PvvepError::NonZeroReservedBytes)
    ));

    // Struct3d-only rejects v3.0 Evo flags
    let s3d_only = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        ..SyntheticPvvep02Spec::default()
    });
    for flag in [
        PVVEP02_FLAG_EVO_USE_GEMME_WTFREE,
        PVVEP02_FLAG_EVO_USE_CTMC_PRIOR,
        PVVEP02_FLAG_EVO_USE_LOW_RANK_J,
    ] {
        let bad = mutate_v2_header(&s3d_only, |h| h.flags |= flag);
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::UnsupportedFlags(_))
        ));
    }
}

#[test]
fn pvvep02_v30_dense_ctmc_gemme_forward_and_masked_isolation() {
    let mut fix = SyntheticV2Fixture::new(32, 0);
    fix.has_msa[6] = false;

    let buf_arm_a = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 2,
        evo_use_pssm_skip: true,
        evo_use_ctmc_prior: true,
        evo_ctmc_k: 16.0,
        evo_use_js_shrink: true,
        evo_js_shrink_k: 64.0,
        evo_use_clade_skip: true,
        evo_use_gemme_wtfree: true,
        evo_gemme_skip_max_scale: 3.0,
        evo_j_low_rank: 0,
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
        fusion_cons_lambda: 0.5,
        seed: 3001,
        ..SyntheticPvvep02Spec::default()
    });
    let view = Pvvep02WeightsView::from_bytes(buf_arm_a.as_bytes()).expect("valid v3.0 Arm A");
    let mut scratch = Pvvep02Scratch::new();

    let mut inp_shallow = fix.as_input(PvvepStructureModality::None, true);
    inp_shallow.struct_3d = None;
    if let Some(ref mut msa) = inp_shallow.phylo_msa {
        msa.tier_neff = 2.0;
    }
    let evo_ex = fix.evo_extra();
    let out_shallow =
        run_pvvep02_evo_forward(&view, &inp_shallow, Some(&evo_ex), &mut scratch).expect("shallow");
    assert_v2_tower_potts_invariants(&out_shallow);

    // Deeper MSA shifts CTMC transition time t_i -> distinct h_i
    let mut inp_deep = fix.as_input(PvvepStructureModality::None, true);
    inp_deep.struct_3d = None;
    if let Some(ref mut msa) = inp_deep.phylo_msa {
        msa.tier_neff = 500.0;
    }
    let out_deep =
        run_pvvep02_evo_forward(&view, &inp_deep, Some(&evo_ex), &mut scratch).expect("deep");
    assert_v2_tower_potts_invariants(&out_deep);
    let mut diff_depth = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            diff_depth = diff_depth.max((out_shallow.h_i[i][a] - out_deep.h_i[i][a]).abs());
        }
    }
    assert!(
        diff_depth > 1e-3,
        "CTMC + JS must adapt to active-tier N_eff (diff={diff_depth})"
    );

    // Higher per-site gap_frac at col 3 increases t_3 = k/(N_eff*(1-gap) + k) -> distinct h_i[3]
    let mut fix_gap = SyntheticV2Fixture::new(32, 0);
    fix_gap.has_msa[6] = false;
    fix_gap.scalars[3 * 4 + 2] = 0.90;
    let mut inp_gap = fix_gap.as_input(PvvepStructureModality::None, true);
    inp_gap.struct_3d = None;
    if let Some(ref mut msa) = inp_gap.phylo_msa {
        msa.tier_neff = 2.0;
    }
    let out_gap =
        run_pvvep02_evo_forward(&view, &inp_gap, Some(&fix_gap.evo_extra()), &mut scratch)
            .expect("gap");
    let gap_diff_col3: f32 = (0..20)
        .map(|a| (out_shallow.h_i[3][a] - out_gap.h_i[3][a]).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        gap_diff_col3 > 1e-4,
        "site-local gap_frac must shift CTMC time t_i (diff={gap_diff_col3})"
    );

    // GEMME skip responds to e_epi_wtfree / e_ind_wtfree on unmasked columns
    let out_no_gemme =
        run_pvvep02_evo_forward(&view, &inp_shallow, None, &mut scratch).expect("without gemme");
    let mut diff_gemme = 0.0_f32;
    for i in 0..fix.seq_len {
        for a in 0..20 {
            diff_gemme = diff_gemme.max((out_shallow.h_i[i][a] - out_no_gemme.h_i[i][a]).abs());
        }
    }
    assert!(
        diff_gemme > 1e-2,
        "GEMME skip + 159-dim input must visibly affect h_i (diff={diff_gemme})"
    );

    // Perturbing masked column 6 GEMME & shell values must leave output strictly bit-identical!
    let mut fix_masked = SyntheticV2Fixture::new(32, 0);
    fix_masked.has_msa[6] = false;
    for a in 0..20 {
        fix_masked.shell0[6 * 20 + a] = 240;
        fix_masked.gemme_epi_f16[6 * 20 + a] = f32_to_f16_bits(15.0);
        fix_masked.gemme_ind_f16[6 * 20 + a] = f32_to_f16_bits(-15.0);
    }
    let mut inp_masked = fix_masked.as_input(PvvepStructureModality::None, true);
    inp_masked.struct_3d = None;
    if let Some(ref mut msa) = inp_masked.phylo_msa {
        msa.tier_neff = 2.0;
    }
    let out_masked = run_pvvep02_evo_forward(
        &view,
        &inp_masked,
        Some(&fix_masked.evo_extra()),
        &mut scratch,
    )
    .expect("masked");
    assert_eq!(out_shallow.h_i, out_masked.h_i);
    assert_eq!(out_shallow.j_ij, out_masked.j_ij);
}

#[test]
fn pvvep02_v30_low_rank_r8_potts_symmetry_gauge_and_js() {
    let fix = SyntheticV2Fixture::new(32, 0);
    let buf_r8 = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 2,
        evo_use_js_shrink: false,
        seed: 3008,
        ..make_v30_test_spec(8)
    });
    let buf_r8_js = mutate_v2_header(&buf_r8, |h| {
        h.flags |= PVVEP02_FLAG_EVO_USE_JS_SHRINK;
        h.evo_js_shrink_k = 64.0;
    });
    let view_r8 = Pvvep02WeightsView::from_bytes(buf_r8.as_bytes()).expect("valid r=8 view");
    let view_r8_js =
        Pvvep02WeightsView::from_bytes(buf_r8_js.as_bytes()).expect("valid r=8 JS view");
    let mut scratch = Pvvep02Scratch::new();

    let mut inp = fix.as_input(PvvepStructureModality::None, true);
    inp.struct_3d = None;
    let evo_ex = fix.evo_extra();
    let out_base =
        run_pvvep02_evo_forward(&view_r8, &inp, Some(&evo_ex), &mut scratch).expect("r=8 base");
    let out_js =
        run_pvvep02_evo_forward(&view_r8_js, &inp, Some(&evo_ex), &mut scratch).expect("r=8 js");
    assert_v2_tower_potts_invariants(&out_base);
    assert_v2_tower_potts_invariants(&out_js);

    // Stronger double-centering & non-triviality assertion for LowRankBilinear r=8
    let mut max_j_abs = 0.0_f32;
    let mut max_row_col_sum = 0.0_f32;
    let l = out_base.seq_len;
    let k = out_base.k_neighbors;
    for i in 0..l {
        for s in 0..k {
            let e = i * k + s;
            if out_base.graph.edge_mask[e] && out_base.graph.rev_edge_slot[e] >= 0 {
                for a in 0..20 {
                    let mut rsum = 0.0_f32;
                    let mut csum = 0.0_f32;
                    for b in 0..20 {
                        let v = out_base.j_ij[e * 400 + a * 20 + b];
                        max_j_abs = max_j_abs.max(v.abs());
                        rsum += v;
                        csum += out_base.j_ij[e * 400 + b * 20 + a];
                    }
                    max_row_col_sum = max_row_col_sum.max(rsum.abs()).max(csum.abs());
                }
            }
        }
    }
    assert!(max_j_abs > 1e-4, "r=8 low-rank J_ij must be non-trivial");
    assert!(
        max_row_col_sum < 1e-5,
        "r=8 low-rank J_ij must be double-centered < 1e-5 (got {max_row_col_sum})"
    );

    // Exact JS shrinkage ratio 0.5 at tier_neff = 64, k_j = 64
    assert_eq!(out_base.h_i, out_js.h_i);
    let max_js_err: f32 = out_base
        .j_ij
        .iter()
        .zip(&out_js.j_ij)
        .map(|(&jb, &jj)| (jj - 0.5_f32 * jb).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_js_err < 1e-6,
        "low-rank JS shrinkage mismatch: {max_js_err}"
    );

    // Brute-force multi-mutant Potts energy exact parity on Low-Rank r=8
    let fused_evo = fuse_pvvep02_towers(
        None,
        Some(out_base.clone()),
        &fix.wt_aa,
        &inp,
        view_r8.config().fusion,
    )
    .expect("evo-only fuse");
    let sde = score_pvvep02_single_mutant(&fused_evo, &fix.wt_aa);
    let muts = [(2usize, 11u8), (5usize, 17u8), (11usize, 3u8)];
    let fast_de = score_pvvep02_multi_mutant(&fused_evo, &fix.wt_aa, &sde, &muts);
    let mut mut_seq = fix.wt_aa.clone();
    for &(p, a) in &muts {
        mut_seq[p] = a;
    }
    let sig_e = f64::from(fused_evo.sigma_evo.expect("sig_evo"));
    let brute_de = (brute_force_v2_tower_energy(&out_base, &mut_seq)
        - brute_force_v2_tower_energy(&out_base, &fix.wt_aa))
        / sig_e;
    assert!(
        (fast_de - brute_de).abs() < 1e-4,
        "r=8 multi-mutant mismatch: fast={fast_de}, brute={brute_de}"
    );
}

#[test]
fn pvvep02_v30_low_rank_r1_and_precomputed_159_dim() {
    let fix = SyntheticV2Fixture::new(32, 0);
    let buf_r1 = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_pssm_skip: true,
        evo_use_ctmc_prior: true,
        evo_use_gemme_wtfree: true,
        evo_j_low_rank: 1,
        seed: 3009,
        ..SyntheticPvvep02Spec::default()
    });
    let view_r1 = Pvvep02WeightsView::from_bytes(buf_r1.as_bytes()).expect("valid r=1 view");
    let mut scratch = Pvvep02Scratch::new();
    let mut inp = fix.as_input(PvvepStructureModality::None, true);
    inp.struct_3d = None;
    let evo_ex = fix.evo_extra();
    let out_r1 = run_pvvep02_evo_forward(&view_r1, &inp, Some(&evo_ex), &mut scratch).expect("r=1");
    assert_v2_tower_potts_invariants(&out_r1);

    let precomp_nf = vec![0.0_f32; fix.seq_len * PVVEP02_EVO_NODE_IN_DIM_V3];
    let is_local = vec![true; fix.seq_len * out_r1.k_neighbors];
    let out_pre = run_pvvep02_evo_from_precomputed(
        &view_r1,
        fix.seq_len,
        &precomp_nf,
        out_r1.graph,
        &is_local,
        &mut scratch,
    )
    .expect("159-dim precomputed");
    assert_v2_tower_potts_invariants(&out_pre);
}

#[test]
fn pvvep02_v30_shell_conservation_and_cons_fusion_weights() {
    let l = 4usize;
    let mut sh0 = vec![0u8; l * 20];
    let mut sh1 = vec![0u8; l * 20];
    sh0[0] = 255;
    for a in 0..20 {
        sh0[20 + a] = if a < 15 { 13 } else { 12 };
        sh1[2 * 20 + a] = if a < 15 { 13 } else { 12 };
    }
    sh0[2 * 20 + 3] = 255;
    sh0[3 * 20 + 1] = 255;
    let has_col = [true, true, true, false];

    let msa_weighted = PvvepPhyloMsaInput {
        shell_profiles_u8: [Some(&sh0), Some(&sh1), None],
        shell_log1p_neff: [1.0, 5.0, 0.0],
        tier_neff: 150.0,
        tier_scalars: None,
        has_msa_col: &has_col,
        apc_mi: None,
    };
    let cons_w = compute_v2_shell_conservation(l, Some(&msa_weighted));
    assert!(
        (cons_w[0] - 1.0_f32).abs() < 1e-5,
        "site 0 peaked: {}",
        cons_w[0]
    );
    assert!(cons_w[1] < 0.02_f32, "site 1 uniform: {}", cons_w[1]);
    assert!(
        cons_w[2] < 0.15_f32,
        "site 2 dominated by deep uniform shell: {}",
        cons_w[2]
    );
    assert_eq!(cons_w[3].to_bits(), 0.0_f32.to_bits());

    let mut msa_eq = msa_weighted;
    msa_eq.shell_log1p_neff = [0.0, 0.0, 0.0];
    let cons_eq = compute_v2_shell_conservation(l, Some(&msa_eq));
    assert!(cons_eq[2] > cons_w[2] + 0.15_f32);

    let cm = [true, true, false, true];
    let plddt = [95.0_f32, 40.0, 80.0, 90.0];
    let (a_base, b_base) = compute_v2_c3d_gated_additive_fusion_weights(
        l,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        64.0,
        true,
        2.0,
        8.0,
    );
    let (a_lam0, b_lam0) = compute_v2_c3d_gated_additive_cons_fusion_weights(
        l,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        Some(&cons_w),
        64.0,
        true,
        2.0,
        8.0,
        0.0,
    );
    assert_eq!(a_base, a_lam0);
    assert_eq!(b_base, b_lam0);

    let (a_lam05, b_lam05) = compute_v2_c3d_gated_additive_cons_fusion_weights(
        l,
        Some(&cm),
        Some(&plddt),
        PvvepStructureModality::AlphaFold,
        Some(&cons_w),
        64.0,
        true,
        2.0,
        8.0,
        0.5,
    );
    assert_eq!(a_base, a_lam05);
    for i in 0..l {
        let expected = b_base[i] * (0.5_f32 + 0.5_f32 * cons_w[i]);
        assert!((b_lam05[i] - expected).abs() < 1e-6);
    }
    assert!(b_lam05[0] > b_lam05[1] * 1.9_f32);
}

#[test]
fn pvvep02_v30_c3d_gated_additive_cons_dual_tower_end_to_end() {
    let fix = SyntheticV2Fixture::new(32, 0);
    let buf_cons = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        seed: 3010,
        ..make_v30_test_spec(8)
    });
    let view = Pvvep02WeightsView::from_bytes(buf_cons.as_bytes()).expect("valid v3.0 dual");
    let mut scratch = Pvvep02Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let fused_cons = infer_pvvep02(
        &view,
        &inp,
        Some(&fix.s3d_extra(false)),
        Some(&fix.evo_extra()),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("v3.0 cons dual infer");
    assert_eq!(
        fused_cons.fusion_mode,
        Pvvep02FusionMode::C3dGatedAdditiveCons
    );

    // Compare sigma_3d & sigma_evo against C3dGatedAdditive (mode=2): must be bit-identical (use_conf_rms=true for both)
    let mut c3d_cfg = view.config().fusion;
    c3d_cfg.fusion_mode = Pvvep02FusionMode::C3dGatedAdditive;
    c3d_cfg.fusion_cons_lambda = 0.0;
    let fused_c3d = fuse_pvvep02_towers(
        fused_cons.struct3d.clone(),
        fused_cons.evo.clone(),
        &fix.wt_aa,
        &inp,
        c3d_cfg,
    )
    .expect("c3d fuse");
    assert_eq!(
        fused_cons.sigma_3d.map(f32::to_bits),
        fused_c3d.sigma_3d.map(f32::to_bits)
    );
    assert_eq!(
        fused_cons.sigma_evo.map(f32::to_bits),
        fused_c3d.sigma_evo.map(f32::to_bits)
    );
    assert_eq!(fused_cons.alpha_3d, fused_c3d.alpha_3d);
    assert!(
        fused_cons
            .beta_evo
            .iter()
            .zip(&fused_c3d.beta_evo)
            .all(|(&bc, &b2)| bc <= b2 + 1e-6 && bc >= 0.5_f32 * b2 - 1e-6)
    );

    let sde = score_pvvep02_single_mutant(&fused_cons, &fix.wt_aa);
    let m2_a = score_pvvep02_multi_mutant(&fused_cons, &fix.wt_aa, &sde, &[(2, 7), (11, 14)]);
    let m2_b = score_pvvep02_multi_mutant(&fused_cons, &fix.wt_aa, &sde, &[(11, 14), (2, 7)]);
    assert!((m2_a - m2_b).abs() < 1e-12);
    let mut del_seq = fix.wt_ascii.clone();
    del_seq.drain(4..6);
    let del_s = score_pvvep02_indel_edit(&fused_cons, &fix.wt_aa, &sde, &fix.wt_ascii, &del_seq);
    assert!(del_s.is_finite());
}

#[test]
fn pvvep02_v31_fusion_gemme_alpha_header_roundtrip_and_fail_closed() {
    let spec = SyntheticPvvep02Spec {
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
        fusion_cons_lambda: 0.5,
        fusion_gemme_alpha: 0.70,
        seed: 3101,
        ..SyntheticPvvep02Spec::default()
    };
    let buf = build_synthetic_pvvep02_buf(spec);
    let proof = validate_pvvep02_bytes(buf.as_bytes()).expect("valid v3.1 alpha=0.70");
    assert!((proof.config().fusion.fusion_gemme_alpha - 0.70_f32).abs() < 1e-6);
    // Exact wire offset [308..312) and zero reserved [312..512)
    let raw = buf.as_bytes();
    let wire_alpha = f32::from_le_bytes([raw[308], raw[309], raw[310], raw[311]]);
    assert!((wire_alpha - 0.70_f32).abs() < 1e-6);
    assert!(raw[312..512].iter().all(|&b| b == 0));

    // Default v2.0/v3.0 zero bits parse cleanly as fusion_gemme_alpha == 0.0
    let zero_buf = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec::default());
    let proof_zero = validate_pvvep02_bytes(zero_buf.as_bytes()).expect("valid alpha=0.0");
    assert_eq!(proof_zero.config().fusion.fusion_gemme_alpha.to_bits(), 0);

    // Fail-closed invalid values: < 0, > 1, NaN, Inf, -0.0
    for bad in [
        mutate_v2_header(&buf, |h| h.fusion_gemme_alpha = -0.01),
        mutate_v2_header(&buf, |h| h.fusion_gemme_alpha = -0.0),
        mutate_v2_header(&buf, |h| h.fusion_gemme_alpha = 1.01),
        mutate_v2_header(&buf, |h| h.fusion_gemme_alpha = f32::NAN),
        mutate_v2_header(&buf, |h| h.fusion_gemme_alpha = f32::INFINITY),
    ] {
        assert!(matches!(
            validate_pvvep02_bytes(bad.as_bytes()),
            Err(PvvepError::InvalidDimensions(_))
        ));
    }

    // Fail-closed: fusion_gemme_alpha > 0.0 without FLAG_HAS_EVO (Struct3d-only)
    let s3d_only = build_synthetic_pvvep02_buf(SyntheticPvvep02Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        evo_use_pssm_skip: false,
        evo_use_clade_skip: false,
        ..SyntheticPvvep02Spec::default()
    });
    let bad_s3d = mutate_v2_header(&s3d_only, |h| h.fusion_gemme_alpha = 0.70);
    assert!(matches!(
        validate_pvvep02_bytes(bad_s3d.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}

fn make_v31_synth_prod_gemme(wt_aa: &[u8]) -> Vec<f32> {
    let l = wt_aa.len();
    let mut prod_gemme = vec![0.0_f32; l * 20];
    for i in 0..l {
        let wt = usize::from(wt_aa[i]);
        for a in 0..20 {
            if a == wt {
                continue;
            }
            prod_gemme[i * 20 + a] = -1.5_f32 - 0.25_f32 * ((i * 7 + a * 11) % 17) as f32;
        }
    }
    prod_gemme
}

fn make_v31_dual_bufs(seed: u64) -> (AlignedPvvepBuf, AlignedPvvepBuf) {
    let base = SyntheticPvvep02Spec {
        fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
        fusion_weight: 2.0,
        fusion_cons_lambda: 0.5,
        fusion_gemme_alpha: 0.0,
        seed,
        ..SyntheticPvvep02Spec::default()
    };
    let blend = SyntheticPvvep02Spec {
        fusion_gemme_alpha: 0.70,
        ..base
    };
    (
        build_synthetic_pvvep02_buf(base),
        build_synthetic_pvvep02_buf(blend),
    )
}

#[test]
fn pvvep02_v31_fusion_gemme_alpha_bimodal_and_fallback() {
    let mut fix = SyntheticV2Fixture::new(28, 0);
    fix.has_msa[5] = false;
    let l = fix.seq_len;
    let prod_gemme = make_v31_synth_prod_gemme(&fix.wt_aa);
    let (buf_zero, buf_blend) = make_v31_dual_bufs(3102);
    let view_zero = Pvvep02WeightsView::from_bytes(buf_zero.as_bytes()).expect("view alpha=0");
    let view_blend = Pvvep02WeightsView::from_bytes(buf_blend.as_bytes()).expect("view alpha=0.7");
    let mut scratch = Pvvep02Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::AlphaFold, true);
    let s3d_ex = fix.s3d_extra(false);
    let evo_ex_no_g = fix.evo_extra();
    let mut evo_ex_with_g = fix.evo_extra();
    evo_ex_with_g.prod_gemme_delta_e = Some(&prod_gemme);

    // 1. alpha == 0.0 is strictly bit-identical with or without prod_gemme_delta_e
    let fused_z0 = infer_pvvep02(
        &view_zero,
        &inp,
        Some(&s3d_ex),
        Some(&evo_ex_no_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("z0");
    let fused_zg = infer_pvvep02(
        &view_zero,
        &inp,
        Some(&s3d_ex),
        Some(&evo_ex_with_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("zg");
    assert!(fused_z0.gemme_blend.is_none() && fused_zg.gemme_blend.is_none());
    let sde_z0 = score_pvvep02_single_mutant(&fused_z0, &fix.wt_aa);
    assert_eq!(sde_z0, score_pvvep02_single_mutant(&fused_zg, &fix.wt_aa));

    // 2. Graceful fallback: alpha = 0.70 with prod_gemme_delta_e = None or all-zero matches alpha = 0.0 bit-identically
    let fused_fb_none = infer_pvvep02(
        &view_blend,
        &inp,
        Some(&s3d_ex),
        Some(&evo_ex_no_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("fb none");
    assert!(fused_fb_none.gemme_blend.is_none());
    assert_eq!(
        score_pvvep02_single_mutant(&fused_fb_none, &fix.wt_aa),
        sde_z0
    );

    let all_zero_g = vec![0.0_f32; l * 20];
    let mut evo_ex_zero_g = fix.evo_extra();
    evo_ex_zero_g.prod_gemme_delta_e = Some(&all_zero_g);
    let fused_fb_zero = infer_pvvep02(
        &view_blend,
        &inp,
        Some(&s3d_ex),
        Some(&evo_ex_zero_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("fb zero");
    assert!(fused_fb_zero.gemme_blend.is_none());
    assert_eq!(
        score_pvvep02_single_mutant(&fused_fb_zero, &fix.wt_aa),
        sde_z0
    );

    // 3. Active alpha = 0.70 bimodal single & multi-mutant verification
    let fused_b = infer_pvvep02(
        &view_blend,
        &inp,
        Some(&s3d_ex),
        Some(&evo_ex_with_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("blend bimodal");
    let blend = fused_b.gemme_blend.as_ref().expect("active gemme_blend");
    assert!((blend.alpha - 0.70_f32).abs() < 1e-6);
    assert!(blend.sigma_gemme > 0.0 && blend.sigma_gemme.is_finite());
    assert!(blend.sigma_evo_eff > 0.0 && blend.sigma_evo_eff.is_finite());

    let sde_b = score_pvvep02_single_mutant(&fused_b, &fix.wt_aa);
    let mut max_diff_vs_pure = 0.0_f32;
    for i in 0..l {
        assert_eq!(sde_b[i][usize::from(fix.wt_aa[i])].to_bits(), 0);
        for a in 0..20 {
            assert!(sde_b[i][a].is_finite());
            max_diff_vs_pure = max_diff_vs_pure.max((sde_b[i][a] - sde_z0[i][a]).abs());
        }
    }
    assert!(
        max_diff_vs_pure > 1e-2,
        "alpha=0.70 blend must visibly alter scores ({max_diff_vs_pure})"
    );
    let m1 = score_pvvep02_multi_mutant(&fused_b, &fix.wt_aa, &sde_b, &[(3, 7)]);
    assert!((m1 - f64::from(sde_b[3][7])).abs() < 1e-12);
    let m2_a = score_pvvep02_multi_mutant(&fused_b, &fix.wt_aa, &sde_b, &[(3, 7), (10, 14)]);
    let m2_b = score_pvvep02_multi_mutant(&fused_b, &fix.wt_aa, &sde_b, &[(10, 14), (3, 7)]);
    assert!((m2_a - m2_b).abs() < 1e-12);
}

#[test]
fn pvvep02_v31_fusion_gemme_alpha_msa_only_single_and_multi() {
    let mut fix = SyntheticV2Fixture::new(28, 0);
    fix.has_msa[5] = false;
    let l = fix.seq_len;
    let prod_gemme = make_v31_synth_prod_gemme(&fix.wt_aa);
    let (buf_zero, buf_blend) = make_v31_dual_bufs(3102);
    let view_zero = Pvvep02WeightsView::from_bytes(buf_zero.as_bytes()).expect("view alpha=0");
    let view_blend = Pvvep02WeightsView::from_bytes(buf_blend.as_bytes()).expect("view alpha=0.7");
    let mut scratch = Pvvep02Scratch::new();
    let mut inp_msa = fix.as_input(PvvepStructureModality::AlphaFold, true);
    inp_msa.regime_override = Some(PvvepModalityRegime::MsaOnly);
    let mut evo_ex_with_g = fix.evo_extra();
    evo_ex_with_g.prod_gemme_delta_e = Some(&prod_gemme);
    let evo_ex_no_g = fix.evo_extra();

    let fused_msa = infer_pvvep02(
        &view_blend,
        &inp_msa,
        None,
        Some(&evo_ex_with_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("blend msa_only");
    assert!(fused_msa.struct3d.is_none());
    assert!(
        fused_msa
            .beta_evo
            .iter()
            .all(|&b| (b - 1.0_f32).abs() < 1e-7)
    );
    let blend_msa = fused_msa.gemme_blend.as_ref().expect("msa gemme_blend");
    let sde_msa = score_pvvep02_single_mutant(&fused_msa, &fix.wt_aa);

    let evo_t = fused_msa.evo.as_ref().expect("evo tower");
    let sig_evo = fused_msa.sigma_evo.expect("sigma_evo");
    let de_evo_only = score_pvvep02_tower_single_delta_e(evo_t, &fix.wt_aa);
    for i in 0..l {
        for a in 0..20 {
            let expected = (0.30_f32 * (de_evo_only[i][a] / sig_evo)
                + 0.70_f32 * (prod_gemme[i * 20 + a] / blend_msa.sigma_gemme))
                / blend_msa.sigma_evo_eff;
            assert!(
                (sde_msa[i][a] - expected).abs() < 1e-5,
                "msa_only single mismatch at ({i},{a}): got {} vs {expected}",
                sde_msa[i][a]
            );
        }
    }

    let fused_msa_pure = infer_pvvep02(
        &view_zero,
        &inp_msa,
        None,
        Some(&evo_ex_no_g),
        &fix.wt_aa,
        &mut scratch,
    )
    .expect("pure msa_only");
    let sde_msa_pure = score_pvvep02_single_mutant(&fused_msa_pure, &fix.wt_aa);
    let muts = [(2usize, 9u8), (4usize, 15u8), (11usize, 3u8)];
    let de_evo_multi_over_sig =
        score_pvvep02_multi_mutant(&fused_msa_pure, &fix.wt_aa, &sde_msa_pure, &muts);
    let g_sum: f64 = muts
        .iter()
        .map(|&(p, a)| f64::from(prod_gemme[p * 20 + usize::from(a)]))
        .sum();
    let expected_multi = (0.30_f64 * de_evo_multi_over_sig
        + 0.70_f64 * (g_sum / f64::from(blend_msa.sigma_gemme)))
        / f64::from(blend_msa.sigma_evo_eff);
    let got_multi = score_pvvep02_multi_mutant(&fused_msa, &fix.wt_aa, &sde_msa, &muts);
    assert!(
        (got_multi - expected_multi).abs() < 1e-5,
        "msa_only multi mismatch: got {got_multi} vs {expected_multi}"
    );
}
