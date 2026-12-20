//! Unit tests for shared dual-tower kernel invariants (`Struct3dTowerV4` pinned `[67..71)` GNM
//! dynamics + 3D H-bond indel residual, `EvoTowerV6` 4D `GaussDCA` edge invariants & Arm A/B
//! sensitivity, `IndelTransitionSimplex` 3-way probability conservation, and `UnifiedMdi`
//! bounded uniform insertion emission log-odds) exercised via `PVVEP08`.

use super::*;
use crate::epistasis::GaussDcaPairRecord;
use crate::types::Residue;

const AA_BYTES: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

struct SyntheticTowerFixture {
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
    gnm_dynamics_f16: Vec<u16>,
    phys_ddg_f16: Vec<u16>,
    partner_coords: Vec<f32>,
    partner_cmask_u8: Vec<u8>,
    partner_meta: Vec<u32>,
    shells: [Vec<u8>; NUM_PHYLO_SHELLS_V4],
    scalars: Vec<f32>,
    has_msa: Vec<bool>,
    tkf91_f16: Vec<u16>,
    clade_jump: Vec<u8>,
    clade_depth: Vec<u8>,
    b4_f16: Vec<u16>,
    b16_f16: Vec<u16>,
    eind_f16: Vec<u16>,
    prod_gemme_delta_e: Vec<[f32; 20]>,
    apc_row_offsets: Vec<u32>,
    apc_edge_dst: Vec<u16>,
    apc_edge_val: Vec<f32>,
    dca_row_offsets: Vec<u32>,
    dca_edge_dst: Vec<u16>,
    dca_edge_frob_f16: Vec<u16>,
    dca_j_pairs: Vec<GaussDcaPairRecord>,
    wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
}

fn build_synthetic_gauss_dca(
    seq_len: usize,
) -> (Vec<u32>, Vec<u16>, Vec<u16>, Vec<GaussDcaPairRecord>) {
    let mut row_offsets = Vec::with_capacity(seq_len + 1);
    let mut edge_dst = Vec::new();
    let mut edge_frob_f16 = Vec::new();
    let mut j_pairs = Vec::new();

    for pos in 0..seq_len {
        row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
        if pos + 7 < seq_len {
            let dst = pos + 7;
            edge_dst.push(u16::try_from(dst).unwrap_or(0));
            edge_frob_f16.push(f32_to_f16_bits(0.42));
            let mut raw_q = [0i8; 400];
            for a in 0..20 {
                for b in 0..20 {
                    let v = i32::try_from((pos * 13 + a * 7 + b * 11) % 100).unwrap_or(0) - 50;
                    raw_q[a * 20 + b] = i8::try_from(v).unwrap_or(0);
                }
            }
            j_pairs.push(GaussDcaPairRecord {
                src: u16::try_from(pos).unwrap_or(0),
                dst: u16::try_from(dst).unwrap_or(0),
                scale_f16: f32_to_f16_bits(0.65),
                pad: 0,
                j_i8: raw_q,
            });
        }
        if pos >= 7 {
            edge_dst.push(u16::try_from(pos - 7).unwrap_or(0));
            edge_frob_f16.push(f32_to_f16_bits(0.42));
        }
    }
    row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
    (row_offsets, edge_dst, edge_frob_f16, j_pairs)
}

struct SyntheticPartnerAndApc {
    partner_coords: Vec<f32>,
    partner_cmask_u8: Vec<u8>,
    partner_meta: Vec<u32>,
    apc_row_offsets: Vec<u32>,
    apc_edge_dst: Vec<u16>,
    apc_edge_val: Vec<f32>,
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

    let mut apc_row_offsets = Vec::with_capacity(seq_len + 1);
    let mut apc_edge_dst = Vec::new();
    let mut apc_edge_val = Vec::new();
    for pos in 0..seq_len {
        apc_row_offsets.push(u32::try_from(apc_edge_dst.len()).unwrap_or(u32::MAX));
        if pos + 9 < seq_len {
            apc_edge_dst.push(u16::try_from(pos + 9).unwrap_or(0));
            apc_edge_val.push(0.55);
        }
        if pos >= 9 {
            apc_edge_dst.push(u16::try_from(pos - 9).unwrap_or(0));
            apc_edge_val.push(0.55);
        }
    }
    apc_row_offsets.push(u32::try_from(apc_edge_dst.len()).unwrap_or(u32::MAX));
    SyntheticPartnerAndApc {
        partner_coords,
        partner_cmask_u8,
        partner_meta,
        apc_row_offsets,
        apc_edge_dst,
        apc_edge_val,
    }
}

struct Synthetic3dTracks {
    coords: Vec<f32>,
    cmask: Vec<bool>,
    dssp_3di: Vec<u8>,
    hse: Vec<f32>,
    plddt: Vec<f32>,
    cofactor_mask: Vec<u16>,
    cofactor_geom_f16: Vec<u16>,
    closure_3d_f16: Vec<u16>,
    indel_ss_class: Vec<u8>,
    gnm_dynamics_f16: Vec<u16>,
    phys_ddg_f16: Vec<u16>,
}

fn build_synthetic_3d_tracks(seq_len: usize) -> Synthetic3dTracks {
    let mut coords = Vec::with_capacity(seq_len * 12);
    let mut dssp_3di = Vec::with_capacity(seq_len);
    let mut hse = Vec::with_capacity(seq_len * 2);
    let mut plddt = Vec::with_capacity(seq_len);
    let mut cofactor_mask = Vec::with_capacity(seq_len);
    let mut cofactor_geom_f16 = Vec::with_capacity(seq_len * 2);
    let mut closure_3d_f16 = Vec::with_capacity(seq_len * 5);
    let mut indel_ss_class = Vec::with_capacity(seq_len);
    let mut gnm_dynamics_f16 = Vec::with_capacity(seq_len * 3);
    let mut phys_ddg_f16 = Vec::with_capacity(seq_len * 20);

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
        dssp_3di.push(pack_dssp_3di_u8(1, u8::try_from(pos % 20).unwrap_or(0)));
        hse.extend_from_slice(&[0.35, 0.65]);
        plddt.push(if pos % 5 == 0 { 45.0 } else { 92.0 });
        if pos == 3 || pos == 4 {
            cofactor_mask.push(
                CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX
                    | CofactorPocketBits::HAS_BACKBONE_DONOR,
            );
            cofactor_geom_f16.extend_from_slice(&[f32_to_f16_bits(0.45), f32_to_f16_bits(0.75)]);
        } else {
            cofactor_mask.push(0);
            cofactor_geom_f16.extend_from_slice(&[0, 0]);
        }
        for &v in &[0.8_f32, 0.25, 0.6, 0.4, 0.5] {
            closure_3d_f16.push(f32_to_f16_bits(v));
        }
        indel_ss_class
            .push(u8::try_from(pos % 7).unwrap_or(0) | PVVEP07_INDEL_SS_CA_BRIDGE_VALID_BIT);
        let g0 = 0.4 + 0.05 * ((pos % 7) as f32);
        let g1 = 1.5 + 0.25 * ((pos % 5) as f32);
        let g2 = 0.7 + 0.08 * ((pos % 6) as f32);
        gnm_dynamics_f16.extend_from_slice(&[
            f32_to_f16_bits(g0),
            f32_to_f16_bits(g1),
            f32_to_f16_bits(g2),
        ]);
        let wt_aa = pos % 20;
        for a in 0..20 {
            let v = if a == wt_aa {
                0.0_f32
            } else {
                -0.15_f32 * (((pos * 5 + a * 3) % 17) as f32 + 1.0)
            };
            phys_ddg_f16.push(f32_to_f16_bits(v));
        }
    }

    Synthetic3dTracks {
        coords,
        cmask: vec![true; seq_len],
        dssp_3di,
        hse,
        plddt,
        cofactor_mask,
        cofactor_geom_f16,
        closure_3d_f16,
        indel_ss_class,
        gnm_dynamics_f16,
        phys_ddg_f16,
    }
}

impl SyntheticTowerFixture {
    fn new(seq_len: usize, partner_len: usize) -> Self {
        let s3d = build_synthetic_3d_tracks(seq_len);
        let mut shells: [Vec<u8>; NUM_PHYLO_SHELLS_V4] =
            core::array::from_fn(|_| Vec::with_capacity(seq_len * 20));
        let mut scalars = Vec::with_capacity(seq_len * 4);
        let mut tkf91_f16 = Vec::with_capacity(seq_len * 4);
        let mut clade_jump = Vec::with_capacity(seq_len * 20);
        let mut clade_depth = Vec::with_capacity(seq_len * 20);
        let mut b4_f16 = Vec::with_capacity(seq_len * 20);
        let mut b16_f16 = Vec::with_capacity(seq_len * 20);
        let mut eind_f16 = Vec::with_capacity(seq_len * 20);
        let mut prod_gemme_delta_e = Vec::with_capacity(seq_len);
        let mut wt_aa = Vec::with_capacity(seq_len);
        let mut wt_ascii = Vec::with_capacity(seq_len);

        for pos in 0..seq_len {
            for (s, sh_vec) in shells.iter_mut().enumerate() {
                let mut p = [0.015_f64 + 0.005 * (s as f64); 20];
                let peak = (pos + s * 3) % 20;
                p[peak] = 1.0 - 19.0 * (0.015 + 0.005 * (s as f64));
                sh_vec.extend_from_slice(&quantize_simplex_20_u8(&p));
            }
            scalars.extend_from_slice(&[0.72, 0.18, 0.08, 0.02]);
            tkf91_f16.extend_from_slice(&[
                f32_to_f16_bits(-0.6),
                f32_to_f16_bits(-0.9),
                f32_to_f16_bits(0.12),
                f32_to_f16_bits(0.04),
            ]);
            let aa_idx = pos % 20;
            let mut gemme_row = [0.0_f32; 20];
            for (a, slot) in gemme_row.iter_mut().enumerate() {
                clade_jump.push(u8::try_from((pos * 7 + a * 11) % 200 + 20).unwrap_or(100));
                clade_depth.push(u8::try_from((pos * 5 + a * 13) % 200 + 10).unwrap_or(100));
                let centered = (((pos * 3 + a * 7) % 20) as f32) - 9.5_f32;
                b4_f16.push(f32_to_f16_bits(0.35_f32 * centered));
                b16_f16.push(f32_to_f16_bits(0.22_f32 * centered));
                eind_f16.push(f32_to_f16_bits(-0.25_f32 * centered));
                if a != aa_idx {
                    *slot = -0.2_f32 * (((pos * 7 + a * 5) % 19) as f32 + 1.0);
                }
            }
            prod_gemme_delta_e.push(gemme_row);
            let aa = u8::try_from(aa_idx).unwrap_or(0);
            wt_aa.push(aa);
            wt_ascii.push(AA_BYTES[usize::from(aa)]);
        }

        let extra = build_synthetic_partner_and_apc(seq_len, partner_len);
        let (dca_row_offsets, dca_edge_dst, dca_edge_frob_f16, dca_j_pairs) =
            build_synthetic_gauss_dca(seq_len);

        Self {
            seq_len,
            coords: s3d.coords,
            cmask: s3d.cmask,
            dssp_3di: s3d.dssp_3di,
            hse: s3d.hse,
            plddt: s3d.plddt,
            cofactor_mask: s3d.cofactor_mask,
            cofactor_geom_f16: s3d.cofactor_geom_f16,
            closure_3d_f16: s3d.closure_3d_f16,
            indel_ss_class: s3d.indel_ss_class,
            gnm_dynamics_f16: s3d.gnm_dynamics_f16,
            phys_ddg_f16: s3d.phys_ddg_f16,
            partner_coords: extra.partner_coords,
            partner_cmask_u8: extra.partner_cmask_u8,
            partner_meta: extra.partner_meta,
            shells,
            scalars,
            has_msa: vec![true; seq_len],
            tkf91_f16,
            clade_jump,
            clade_depth,
            b4_f16,
            b16_f16,
            eind_f16,
            prod_gemme_delta_e,
            apc_row_offsets: extra.apc_row_offsets,
            apc_edge_dst: extra.apc_edge_dst,
            apc_edge_val: extra.apc_edge_val,
            dca_row_offsets,
            dca_edge_dst,
            dca_edge_frob_f16,
            dca_j_pairs,
            wt_aa,
            wt_ascii,
        }
    }

    fn as_input(
        &self,
        modality: PvvepStructureModality,
        include_partners: bool,
        include_msa: bool,
        include_gauss_dca: bool,
    ) -> Pvvep07ProteinInput<'_> {
        let s3d = (modality != PvvepStructureModality::None).then_some(PvvepStruct3dInput {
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
        });
        let s3d_extra = s3d.map(|_| Pvvep07Struct3dExtra {
            cofactor_class_mask_u16: Some(&self.cofactor_mask),
            cofactor_geom_f16: Some(&self.cofactor_geom_f16),
            closure_3d_f16: Some(&self.closure_3d_f16),
            indel_ss_class_u8: Some(&self.indel_ss_class),
            partners: include_partners.then_some(Pvvep07PartnerInput {
                coords_n_ca_c_o_f32: &self.partner_coords,
                coord_mask_u8: &self.partner_cmask_u8,
                partner_meta_u32: &self.partner_meta,
            }),
            gnm_dynamics_f16: Some(&self.gnm_dynamics_f16),
            phys_ddg_f16: Some(&self.phys_ddg_f16),
        });
        let evo_msa = include_msa.then_some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [
                Some(&self.shells[0]),
                Some(&self.shells[1]),
                Some(&self.shells[2]),
                Some(&self.shells[3]),
                Some(&self.shells[4]),
            ],
            shell_log1p_neff: [2.8, 3.4, 4.1, 3.8, 2.2],
            tier_neff: 128.0,
            tier_scalars: Some(&self.scalars),
            has_msa_col: &self.has_msa,
            tkf91_indel_f16: Some(&self.tkf91_f16),
            evo_clade_jump_u8: Some(&self.clade_jump),
            evo_clade_depth_u8: Some(&self.clade_depth),
            boltz_loo_b4_f16: Some(&self.b4_f16),
            boltz_loo_b16_f16: Some(&self.b16_f16),
            e_ind_wtfree_f16: Some(&self.eind_f16),
            apc_mi: Some(PvvepApcMiCsr {
                row_offsets: &self.apc_row_offsets,
                base_offset: 0,
                edge_dst: &self.apc_edge_dst,
                edge_val: &self.apc_edge_val,
                is_window_local: true,
            }),
            gauss_dca: include_gauss_dca.then_some(Pvvep07GaussDcaCsr {
                row_offsets: &self.dca_row_offsets,
                base_offset: 0,
                edge_dst: &self.dca_edge_dst,
                edge_frob_f16: &self.dca_edge_frob_f16,
                is_window_local: true,
            }),
            gauss_dca_j_pairs: include_gauss_dca.then_some(self.dca_j_pairs.as_slice()),
            has_gauss_dca: include_gauss_dca,
            prod_gemme_delta_e: Some(&self.prod_gemme_delta_e),
        });
        Pvvep07ProteinInput {
            seq_len: self.seq_len,
            crop_start: 0,
            orig_len: self.seq_len,
            struct_3d: s3d,
            struct_3d_extra: s3d_extra,
            evo_msa,
            regime_override: None,
        }
    }
}

#[test]
fn s3d_v4_gnm_pinned_67_71_contract_and_hoisted_struct_physics() {
    let mut fix = SyntheticTowerFixture::new(24, 4);
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        seed: 0x600D_6771,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let mut scratch = Pvvep07Scratch::new();

    let in_with_gnm = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let mut in_no_gnm = in_with_gnm;
    if let Some(ref mut ex) = in_no_gnm.struct_3d_extra {
        ex.gnm_dynamics_f16 = None;
    }
    let out_gnm = run_pvvep08_struct3d_forward(&view, &in_with_gnm, &mut scratch).expect("gnm");
    let out_none = run_pvvep08_struct3d_forward(&view, &in_no_gnm, &mut scratch).expect("none");
    let diff = out_gnm
        .h_i
        .iter()
        .zip(out_none.h_i.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        diff > 1e-4,
        "valid GNM [67..71) features must visibly influence Struct3dTowerV4 (diff={diff})"
    );

    let mut zero_stiff_gnm = vec![0u16; fix.seq_len * 3];
    for i in 0..fix.seq_len {
        zero_stiff_gnm[i * 3] = f32_to_f16_bits(1.5);
        zero_stiff_gnm[i * 3 + 1] = if i % 2 == 0 {
            f32_to_f16_bits(0.0)
        } else {
            0x7E00
        };
        zero_stiff_gnm[i * 3 + 2] = f32_to_f16_bits(0.8);
    }
    fix.gnm_dynamics_f16 = zero_stiff_gnm;
    let in_abstain = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let out_abstain =
        run_pvvep08_struct3d_forward(&view, &in_abstain, &mut scratch).expect("abstain");
    assert_eq!(out_abstain.h_i, out_none.h_i);

    let mask_u8 = vec![1u8; fix.seq_len];
    let gnm_res = compute_bounded_gnm_dynamics(&fix.coords, &mask_u8);
    assert!(gnm_res.has_gnm_dynamics && gnm_res.valid_components == 1);
    let anchor_res: Vec<Residue> = fix
        .wt_aa
        .iter()
        .map(|&a| Residue::from_u8(a).expect("res"))
        .collect();
    let hse_f16: Vec<u16> = fix.hse.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let (phys_f16, has_phys) =
        compute_pure_physics_ddg_f16(&anchor_res, &fix.coords, &mask_u8, &hse_f16, &fix.dssp_3di);
    assert!(has_phys);
    for (i, &wt) in fix.wt_aa.iter().enumerate() {
        assert_eq!(phys_f16[i * 20 + usize::from(wt)] & 0x7FFF, 0);
    }
    let short_gnm = compute_bounded_gnm_dynamics(&fix.coords[..10 * 12], &[1u8; 10]);
    assert!(!short_gnm.has_gnm_dynamics);
}

#[test]
fn inv_v70_simplex_mdi_conservation_and_no_positive_insertion_reward() {
    let cases: [[f32; 4]; 7] = [
        [0.0, 0.0, 0.0, 0.0],
        [-2.5, 0.8, -3.1, -0.4],
        [1.4, 0.2, -0.8, -1.2],
        [25.0, -30.0, -25.0, 30.0],
        [-50.0, 50.0, 50.0, -50.0],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        [-0.01, -0.5, -0.02, -0.5],
    ];
    for raw in cases {
        let sx = IndelTransitionSimplex::from_raw_logits(raw);
        let sum_m = sx.log_p_mm.exp() + sx.log_p_md.exp() + sx.log_p_mi.exp();
        let sum_d = sx.log_p_dd.exp() + sx.log_p_dm.exp();
        let sum_i = sx.log_p_ii.exp() + sx.log_p_im.exp();
        assert!((sum_m - 1.0).abs() < 1e-14);
        assert!((sum_d - 1.0).abs() < 1e-14);
        assert!((sum_i - 1.0).abs() < 1e-14);
        if sx.log_p_mi < sx.log_p_mm {
            for ins_len in 1..=5 {
                assert!(sx.ins_span_log_odds(ins_len) < 0.0);
            }
        }
    }
}

#[test]
fn inv_v70_3d_hbond_indel_head_residual_and_fail_closed_validation() {
    let buf_zero = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [0.0, 0.0],
        seed: 7002,
        ..SyntheticPvvep08Spec::default()
    });
    let buf_pos = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [1.5, 2.25],
        seed: 7002,
        ..SyntheticPvvep08Spec::default()
    });
    let v_zero = Pvvep08WeightsView::from_bytes(buf_zero.as_bytes()).expect("valid zero hb");
    let v_pos = Pvvep08WeightsView::from_bytes(buf_pos.as_bytes()).expect("valid pos hb");

    let mut fix = SyntheticTowerFixture::new(24, 0);
    fix.closure_3d_f16[3 * 5 + 2] = f32_to_f16_bits(0.8);
    fix.closure_3d_f16[3 * 5 + 3] = f32_to_f16_bits(0.6);
    fix.closure_3d_f16[3 * 5 + 4] = f32_to_f16_bits(0.4);
    fix.closure_3d_f16[4 * 5 + 2] = f32_to_f16_bits(0.0);
    fix.closure_3d_f16[4 * 5 + 3] = f32_to_f16_bits(0.0);
    fix.closure_3d_f16[4 * 5 + 4] = f32_to_f16_bits(0.0);
    fix.cmask[5] = false;
    fix.closure_3d_f16[5 * 5 + 2] = f32_to_f16_bits(1.0);
    fix.closure_3d_f16[5 * 5 + 3] = f32_to_f16_bits(1.0);
    fix.closure_3d_f16[5 * 5 + 4] = f32_to_f16_bits(1.0);

    let inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let mut scratch = Pvvep07Scratch::new();
    let out_zero = run_pvvep08_struct3d_forward(&v_zero, &inp, &mut scratch).expect("s3d zero");
    let out_pos = run_pvvep08_struct3d_forward(&v_pos, &inp, &mut scratch).expect("s3d pos");

    let expected_hb_cv = f32::midpoint(
        f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 3]),
        f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 4]),
    ) * f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 2]);
    let dz_md = out_zero.indel_hmm_logits[3][0] - out_pos.indel_hmm_logits[3][0];
    let dz_mi = out_zero.indel_hmm_logits[3][2] - out_pos.indel_hmm_logits[3][2];
    assert!((dz_md - 1.5 * expected_hb_cv).abs() < 1e-5);
    assert!((dz_mi - 2.25 * expected_hb_cv).abs() < 1e-5);
    assert_eq!(out_zero.indel_hmm_logits[4], out_pos.indel_hmm_logits[4]);
    assert_eq!(out_zero.indel_hmm_logits[5], out_pos.indel_hmm_logits[5]);

    let bad_neg = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [-0.25, 0.5],
        seed: 7002,
        ..SyntheticPvvep08Spec::default()
    });
    assert!(matches!(
        validate_pvvep08_bytes(bad_neg.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}

#[test]
fn evo_v6_4d_gauss_dca_edge_invariants_and_arm_a_sensitivity() {
    let mut j_mat = [0.0_f32; 400];
    for a in 0..20usize {
        for b in 0..20usize {
            j_mat[a * 20 + b] = (((a * 31 + b * 17) % 29) as f32) * 0.08 - 1.12;
        }
    }
    let st = compute_gauss_dca_j_edge_stats(&j_mat);
    assert_eq!(st[0], 1.0_f32);
    assert!(st[1] > 0.0_f32 && st[1] <= 4.0_f32);
    assert!(st[2] > 0.0_f32 && st[2] <= 1.0_f32);
    assert!(st[3] > 0.0_f32 && st[3] <= 1.0_f32);

    let mut j_t = [0.0_f32; 400];
    for a in 0..20usize {
        for b in 0..20usize {
            j_t[b * 20 + a] = j_mat[a * 20 + b];
        }
    }
    let st_t = compute_gauss_dca_j_edge_stats(&j_t);
    for c in 0..4 {
        assert!((st[c] - st_t[c]).abs() < 1e-6);
    }

    assert_eq!(
        compute_gauss_dca_j_edge_stats(&[0.0_f32; 400]),
        [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]
    );

    let buf_arm_a = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: false,
        seed: 7077,
        ..SyntheticPvvep08Spec::default()
    });
    let view_a = Pvvep08WeightsView::from_bytes(buf_arm_a.as_bytes()).expect("Arm A view");
    let fix = SyntheticTowerFixture::new(24, 0);
    let inp_with_j = fix.as_input(PvvepStructureModality::None, false, true, true);
    let mut inp_no_j = fix.as_input(PvvepStructureModality::None, false, true, true);
    if let Some(ref mut msa) = inp_no_j.evo_msa {
        msa.gauss_dca_j_pairs = None;
    }
    let mut scratch = Pvvep07Scratch::new();
    let out_with_j = run_pvvep08_evo_forward(&view_a, &inp_with_j, &mut scratch).expect("with J");
    let out_no_j = run_pvvep08_evo_forward(&view_a, &inp_no_j, &mut scratch).expect("no J");
    let max_diff_h = out_with_j
        .h_i
        .iter()
        .zip(out_no_j.h_i.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f32, f32::max);
    let max_diff_j = out_with_j
        .j_ij
        .iter()
        .zip(out_no_j.j_ij.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff_h > 0.0_f32 && max_diff_j > 1.0e-6_f32);
}

#[test]
fn inv_w25_insertion_emission_bounded_uniform_log_odds_pvvep08() {
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_potts_temp: 1.0,
        evo_potts_temp: 1.0,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 0.0,
        seed: 2501,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("valid buf");
    let fix = SyntheticTowerFixture::new(20, 4);
    let mut scratch = Pvvep07Scratch::new();
    let mut inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let mut fused = infer_pvvep08(&view, &inp, &fix.wt_aa, &mut scratch).expect("s3d fused");
    fused.alpha_3d = vec![1.0_f32; fix.seq_len];

    let mut sharp = [-10.0_f32; NUM_AA_CHANNELS];
    sharp[0] = 0.0_f32;
    let tower = fused.struct3d.as_mut().expect("s3d tower");
    tower.indel_hmm_logits.fill([0.0; 4]);
    tower.ins_aa_logits.fill(sharp);
    tower.h_i.fill([0.0; NUM_AA_CHANNELS]);
    tower.j_ij.fill(0.0);
    fused.struct3d_cond_w = Some(vec![[0.0_f64; NUM_AA_CHANNELS]; fix.seq_len]);

    let ln20 = (NUM_AA_CHANNELS as f64).ln();
    let sx0 = IndelTransitionSimplex::from_raw_logits([0.0; 4]);
    let trans_1 = sx0.ins_span_log_odds(1);

    let umdi_a = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &fix.wt_aa, (10, 10), b"A");
    let emit_umdi_a = umdi_a - trans_1;
    assert!(emit_umdi_a <= ln20 + 1e-12 && emit_umdi_a > ln20 - 1e-3);
    let umdi_c = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &fix.wt_aa, (10, 10), b"C");
    let emit_umdi_c = umdi_c - trans_1;
    assert!(emit_umdi_c < -6.0 && emit_umdi_c > -8.0);

    fused
        .struct3d
        .as_mut()
        .expect("s3d tower")
        .ins_aa_logits
        .fill([0.0; NUM_AA_CHANNELS]);
    let umdi_unif =
        score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &fix.wt_aa, (10, 10), b"A");
    assert!((umdi_unif - trans_1).abs() < 1e-12);
    let _ = &fix.wt_ascii;
}
