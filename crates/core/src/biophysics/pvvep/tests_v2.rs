//! Comprehensive unit tests for `PVVEP07` clean-break dual-tower wire format, `Struct3dTowerV3`
//! (80D node inputs with pinned `[67..71)` GNM dynamics, partner chains, cofactors, `closure_3d`,
//! Potts quarantine), `EvoTowerV4` (5-shell Hellinger, cross-shell JSD/ΔH, Discrete-Γ4 CTMC skip,
//! Clade skip, Boltzmann-LOO + `E_ind` skip with post-hoc `boltz_wt_gamma0`, low-rank `r=8`
//! bilinear local `J_ij`, Global Rank-8 Hopfield mode, optional Arm B `GaussDCA` skip),
//! hierarchical row-centered unit-RMS 3-pillar fusion (`Phys-ΔΔG` + `prod_gemme`), AF2 IDR packing
//! gate, noisy-MSA IC gate, un-diluted multi-mutant epistasis, and `UnifiedMdi` indels.

use super::*;
use crate::epistasis::GaussDcaPairRecord;
use crate::types::Residue;

const AA_BYTES: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

struct SyntheticV5Fixture {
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

impl SyntheticV5Fixture {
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

fn assert_v5_tower_invariants(out: &Pvvep07TowerOutput, expect_hopfield_rank: usize) {
    let l = out.seq_len;
    let k = out.k_neighbors;
    assert_eq!(out.graph.seq_len, l);
    assert_eq!(out.graph.k_neighbors, k);
    for i in 0..l {
        let hs: f32 = out.h_i[i].iter().sum();
        assert!(hs.abs() < 1e-4, "h_i not zero-sum at {i}: {hs}");
        for &v in &out.ins_aa_logits[i] {
            assert!(v.is_finite());
        }
        for &v in &out.indel_hmm_logits[i] {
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
                let mat_ij = &out.j_ij[e * 400..(e + 1) * 400];
                let mat_ji = &out.j_ij[rev_e * 400..(rev_e + 1) * 400];
                for a in 0..20 {
                    let row_s: f32 = mat_ij[a * 20..(a + 1) * 20].iter().sum();
                    assert!(row_s.abs() < 1e-3, "J_ij row sum={row_s}");
                    for b in 0..20 {
                        assert!(
                            (mat_ij[a * 20 + b] - mat_ji[b * 20 + a]).abs() < 1e-4,
                            "J_ij != J_ji^T at ({i},{j},{a},{b})"
                        );
                    }
                }
            } else {
                assert!(
                    out.j_ij[e * 400..(e + 1) * 400]
                        .iter()
                        .all(|&v| v == 0.0_f32),
                    "non-reciprocal edge must have zero J_ij"
                );
            }
        }
    }
    if expect_hopfield_rank == 0 {
        assert!(out.hopfield.is_none());
    } else {
        let hop = out.hopfield.as_ref().expect("expected Hopfield mode");
        assert_eq!(hop.rank, expect_hopfield_rank);
        assert_eq!(hop.w.len(), l * 20 * expect_hopfield_rank);
        assert_eq!(hop.gamma_eff.len(), expect_hopfield_rank);
        assert!(hop.gamma_eff.iter().all(|&g| g.is_finite() && g > 0.0));
        assert!(hop.w.iter().all(|v| v.is_finite()));
    }
}

/// Brute-force full sequence energy for exact verification of local Potts + Global Rank-R Hopfield.
fn brute_force_tower_energy(out: &Pvvep07TowerOutput, seq: &[u8]) -> f64 {
    let seq_len = out.seq_len;
    let k_nbr = out.k_neighbors;
    let mut energy = 0.0_f64;
    for pos in 0..seq_len {
        energy += f64::from(out.h_i[pos][usize::from(seq[pos])]);
        for slot in 0..k_nbr {
            let idx = pos * k_nbr + slot;
            if out.graph.edge_mask[idx] && out.graph.rev_edge_slot[idx] >= 0 {
                let nbr = out.graph.nbr_idx[idx] as usize;
                let aa_i = usize::from(seq[pos]);
                let aa_j = usize::from(seq[nbr]);
                energy += 0.5_f64 * f64::from(out.j_ij[idx * 400 + aa_i * 20 + aa_j]);
            }
        }
    }
    if let Some(hop) = out.hopfield.as_ref() {
        let rank = hop.rank;
        for mode in 0..rank {
            let mut sum_w = 0.0_f64;
            let mut sum_w2 = 0.0_f64;
            for (pos, &aa) in seq.iter().enumerate() {
                let w_val = f64::from(hop.w[(pos * 20 + usize::from(aa)) * rank + mode]);
                sum_w += w_val;
                sum_w2 += w_val * w_val;
            }
            energy += 0.5_f64 * f64::from(hop.gamma_eff[mode]) * (sum_w * sum_w - sum_w2);
        }
    }
    energy
}

fn patch_v5_header_u32(base: &AlignedPvvepBuf, off: usize, val: u32) -> AlignedPvvepBuf {
    let mut raw = base.as_bytes().to_vec();
    raw[off..off + 4].copy_from_slice(&val.to_le_bytes());
    let hc = compute_pvvep07_header_crc32c(&raw[..PVVEP07_HEADER_BYTES]);
    raw[68..72].copy_from_slice(&hc.to_le_bytes());
    AlignedPvvepBuf::from_slice(&raw)
}

#[test]
fn pvvep07_header_and_payload_validation_fail_closed() {
    // 1. Dual-tower Arm A & Arm B synthetic buffers validate cleanly and roundtrip [332..360) fields.
    for arm_b in [false, true] {
        let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
            num_members_3d: 2,
            num_members_evo: 2,
            evo_use_gauss_dca_skip: arm_b,
            fusion_gemme_alpha_max: 0.35,
            fusion_gemme_neff_mid: 48.0,
            fusion_gemme_gap_power: 1.5,
            fusion_phys_ddg_alpha: 0.12,
            fusion_msa_ic_floor: 0.4,
            fusion_afdb_pack_k: 4.5,
            seed: if arm_b { 0xB00B } else { 0xA00A },
            ..SyntheticPvvep07Spec::default()
        });
        let proof = validate_pvvep07_bytes(buf.as_bytes()).expect("valid PVVEP07");
        let view = Pvvep07WeightsView::from_validated_bytes(buf.as_bytes(), proof).expect("view");
        assert_eq!(view.config().flags.evo_use_gauss_dca_skip(), arm_b);
        assert_eq!(view.num_members_3d(), 2);
        assert_eq!(view.num_members_evo(), 2);
        let fc = view.config().fusion;
        assert_eq!(fc.fusion_gemme_alpha_max, 0.35);
        assert_eq!(fc.fusion_gemme_neff_mid, 48.0);
        assert_eq!(fc.fusion_gemme_gap_power, 1.5);
        assert_eq!(fc.fusion_phys_ddg_alpha, 0.12);
        assert_eq!(fc.fusion_msa_ic_floor, 0.4);
        assert_eq!(fc.fusion_afdb_pack_k, 4.5);
        assert!(matches!(
            validate_pvvep_any_bytes(buf.as_bytes()).expect("unified V5"),
            PvvepAnyWeightsProof::V7(_)
        ));
    }

    let v1_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 123);
    assert!(matches!(
        validate_pvvep_any_bytes(v1_buf.as_bytes()),
        Ok(PvvepAnyWeightsProof::V1(_))
    ));
    for retired in [b"PVVEP02\0", b"PVVEP04\0", b"PVVEP05\0", b"PVVEP06\0"] {
        let mut legacy = vec![0u8; 512];
        legacy[..8].copy_from_slice(retired);
        assert!(matches!(
            validate_pvvep_any_bytes(&legacy),
            Err(PvvepError::InvalidMagic(_))
        ));
    }

    let base = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec::default());
    let mut bad_hcrc = base.as_bytes().to_vec();
    bad_hcrc[68] ^= 0xFF;
    assert!(matches!(
        validate_pvvep07_bytes(AlignedPvvepBuf::from_slice(&bad_hcrc).as_bytes()),
        Err(PvvepError::HeaderCrcMismatch { .. })
    ));

    let f = u32::from_le_bytes(base.as_bytes()[12..16].try_into().expect("4B")) | 0x08;
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 12, f).as_bytes()),
        Err(PvvepError::UnsupportedFlags(_))
    ));
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 372, 1).as_bytes()),
        Err(PvvepError::NonZeroReservedBytes)
    ));
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 356, 3).as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
    for (off, val) in [
        (332usize, 1.5_f32),
        (336usize, 0.0_f32),
        (340usize, -0.1_f32),
        (344usize, -0.05_f32),
        (348usize, 1.2_f32),
        (352usize, -1.0_f32),
    ] {
        assert!(
            matches!(
                validate_pvvep07_bytes(patch_v5_header_u32(&base, off, val.to_bits()).as_bytes()),
                Err(PvvepError::InvalidDimensions(_))
            ),
            "expected InvalidDimensions for header offset {off} = {val}"
        );
    }
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 164, 1).as_bytes()),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 252, 1).as_bytes()),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));

    let mut bad_pay = base.as_bytes().to_vec();
    bad_pay[PVVEP07_HEADER_BYTES + 16] ^= 0x55;
    let bad_pay = AlignedPvvepBuf::from_slice(&bad_pay);
    assert!(matches!(
        validate_pvvep07_bytes(bad_pay.as_bytes()),
        Err(PvvepError::PayloadCrcMismatch { .. })
    ));
}

#[test]
fn pvvep07_struct3d_and_evo_arm_a_and_arm_b_forward_invariants() {
    let fix = SyntheticV5Fixture::new(28, 8);

    // Arm A (2 members) and Arm B (2 members) dual-tower forward checks.
    for arm_b in [false, true] {
        let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
            num_members_3d: 2,
            num_members_evo: 2,
            evo_use_gauss_dca_skip: arm_b,
            evo_hopfield_rank: 8,
            seed: if arm_b { 77 } else { 55 },
            ..SyntheticPvvep07Spec::default()
        });
        let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
        let input = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
        let mut scratch = Pvvep07Scratch::new();

        let s3d = run_pvvep07_struct3d_forward(&view, &input, &mut scratch).expect("s3d");
        assert_v5_tower_invariants(&s3d, 0);

        let evo =
            run_pvvep07_evo_forward(&view, &input, Some(&fix.wt_aa), &mut scratch).expect("evo");
        // 2 members * rank 8 = concatenated rank 16.
        assert_v5_tower_invariants(&evo, 16);
    }

    // Arm B `GaussDCA` skip visibly modifies `J_ij` on matched pairs vs `has_gauss_dca = false`.
    let buf_b = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        seed: 99,
        ..SyntheticPvvep07Spec::default()
    });
    let view_b = Pvvep07WeightsView::from_bytes(buf_b.as_bytes()).expect("view_b");
    let mut scratch = Pvvep07Scratch::new();
    let in_with_dca = fix.as_input(PvvepStructureModality::None, false, true, true);
    let in_no_dca = fix.as_input(PvvepStructureModality::None, false, true, false);
    let evo_dca = run_pvvep07_evo_forward(&view_b, &in_with_dca, Some(&fix.wt_aa), &mut scratch)
        .expect("arm_b with dca");
    let evo_nodca = run_pvvep07_evo_forward(&view_b, &in_no_dca, Some(&fix.wt_aa), &mut scratch)
        .expect("arm_b without dca");
    let max_j_diff = evo_dca
        .j_ij
        .iter()
        .zip(evo_nodca.j_ij.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_j_diff > 1e-3,
        "Arm B GaussDCA skip must visibly alter J_ij (max_j_diff={max_j_diff})"
    );
}

#[test]
fn pvvep07_boltz_wt_gamma0_wt_free_vs_calibrated() {
    let fix = SyntheticV5Fixture::new(24, 0);
    let buf_zero = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        boltz_wt_gamma0: 0.0,
        seed: 314,
        ..SyntheticPvvep07Spec::default()
    });
    let buf_pos = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        boltz_wt_gamma0: 0.5,
        seed: 314,
        ..SyntheticPvvep07Spec::default()
    });
    let view_zero = Pvvep07WeightsView::from_bytes(buf_zero.as_bytes()).expect("view_zero");
    let view_pos = Pvvep07WeightsView::from_bytes(buf_pos.as_bytes()).expect("view_pos");
    let input = fix.as_input(PvvepStructureModality::None, false, true, false);
    let mut scratch = Pvvep07Scratch::new();

    // When `boltz_wt_gamma0 == 0.0`, `wt_aa` has zero effect on `EvoTowerV4` outputs (zero WT leak).
    let alt_wt: Vec<u8> = fix.wt_aa.iter().map(|&a| (a + 7) % 20).collect();
    let e_wt1 =
        run_pvvep07_evo_forward(&view_zero, &input, Some(&fix.wt_aa), &mut scratch).expect("e1");
    let e_wt2 =
        run_pvvep07_evo_forward(&view_zero, &input, Some(&alt_wt), &mut scratch).expect("e2");
    assert_eq!(e_wt1.h_i, e_wt2.h_i, "gamma0=0 must be strictly WT-free");

    // When `boltz_wt_gamma0 > 0.0`, `h_i` changes cleanly relative to `gamma0 == 0.0`.
    let e_pos =
        run_pvvep07_evo_forward(&view_pos, &input, Some(&fix.wt_aa), &mut scratch).expect("epos");
    let diff = e_wt1
        .h_i
        .iter()
        .zip(e_pos.h_i.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        diff > 1e-4,
        "boltz_wt_gamma0 > 0 must modify EvoTowerV4 h_i (diff={diff})"
    );
}

#[test]
fn pvvep07_exact_hopfield_single_and_multi_mutant_energy_identity() {
    let fix = SyntheticV5Fixture::new(26, 4);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 2,
        num_members_evo: 2,
        evo_use_gauss_dca_skip: true,
        evo_hopfield_rank: 8,
        fusion_phys_ddg_alpha: 0.0,
        fusion_gemme_alpha_max: 0.0,
        fusion_afdb_pack_k: 0.0,
        fusion_msa_ic_floor: 1.0,
        seed: 2026,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let input = fix.as_input(PvvepStructureModality::AlphaFold, true, true, true);
    let mut scratch = Pvvep07Scratch::new();

    let fused = infer_pvvep07(&view, &input, &fix.wt_aa, &mut scratch).expect("fused");
    let evo = fused.evo.as_ref().expect("evo tower");
    let s3d = fused.struct3d.as_ref().expect("s3d tower");

    // 1. Tower-level single-mutant exactness vs brute force.
    let e_evo_wt = brute_force_tower_energy(evo, &fix.wt_aa);
    let sde_evo = score_pvvep07_tower_single_delta_e(evo, &fix.wt_aa);
    for pos in [0usize, 5, 13, 25] {
        for aa in [0u8, 7, 19] {
            let mut seq = fix.wt_aa.clone();
            seq[pos] = aa;
            let exact = brute_force_tower_energy(evo, &seq) - e_evo_wt;
            let fast = f64::from(sde_evo[pos][usize::from(aa)]);
            assert!(
                (exact - fast).abs() < 2e-4,
                "single-mut Evo+Hopfield mismatch at ({pos},{aa}): exact={exact} fast={fast}"
            );
        }
    }

    // 2. Tower-level multi-mutant exactness vs brute force (including distant pairs coupled ONLY via Hopfield).
    let muts = vec![(1usize, 14u8), (8usize, 2u8), (22usize, 17u8)];
    let mut mut_seq = fix.wt_aa.clone();
    for &(p, a) in &muts {
        mut_seq[p] = a;
    }
    let exact_evo_multi = brute_force_tower_energy(evo, &mut_seq) - e_evo_wt;
    let fast_evo_multi = score_pvvep07_tower_multi_mutant_unscaled(evo, &fix.wt_aa, &muts);
    assert!(
        (exact_evo_multi - fast_evo_multi).abs() < 2e-4,
        "multi-mut Evo+Hopfield mismatch: exact={exact_evo_multi} fast={fast_evo_multi}"
    );

    // 3. Fused dual-tower multi-mutant order independence and exact weighted formula.
    let single_de = score_pvvep07_single_mutant(&fused);
    let m1 = score_pvvep07_multi_mutant(&fused, &fix.wt_aa, &muts);
    let muts_rev = vec![muts[2], muts[0], muts[1]];
    let m2 = score_pvvep07_multi_mutant(&fused, &fix.wt_aa, &muts_rev);
    assert!((m1 - m2).abs() < 1e-6, "order mismatch: {m1} vs {m2}");

    // Verify fused single-mut equals weighted row-centered RMS-scaled tower single-muts (when alpha_phys=alpha_gemme=0).
    let sde_s3d = score_pvvep07_tower_single_delta_e(s3d, &fix.wt_aa);
    let sig3 = f64::from(fused.sigma_3d.expect("sigma_3d"));
    let sige = f64::from(fused.sigma_evo.expect("sigma_evo"));
    for i in 0..fix.seq_len {
        for a in 0..20 {
            let expected = f64::from(fused.alpha_3d[i]) * f64::from(sde_s3d[i][a]) / sig3
                + f64::from(fused.beta_evo[i]) * f64::from(sde_evo[i][a]) / sige;
            assert!(
                (f64::from(single_de[i][a]) - expected).abs() < 1e-4,
                "fused single_de mismatch at ({i},{a})"
            );
        }
    }
}

#[test]
fn pvvep07_5shell_conservation_fusion_weights() {
    let fix = SyntheticV5Fixture::new(16, 0);
    let input = fix.as_input(PvvepStructureModality::Experimental, false, true, false);
    let cfg = Pvvep07FusionConfig::default();
    let c3d = vec![1.0_f32; fix.seq_len];
    let shell_cons = compute_v5_shell_conservation(fix.seq_len, input.evo_msa.as_ref());

    // No MSA => w_3d = 1, w_evo = 0.
    let (w3_no, we_no) = compute_v5_c3d_gated_additive_cons_weights(
        fix.seq_len,
        &c3d,
        &shell_cons,
        None,
        0.0,
        false,
        cfg,
    );
    assert!(w3_no.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(we_no.iter().all(|&v| v == 0.0));

    // With 5-shell MSA + 3D => both towers positive, higher shell conservation increases Evo weight.
    let (w3, we) = compute_v5_c3d_gated_additive_cons_weights(
        fix.seq_len,
        &c3d,
        &shell_cons,
        Some(&fix.has_msa),
        128.0,
        true,
        cfg,
    );
    assert!(w3.iter().all(|&v| v > 0.0 && v <= 1.0));
    assert!(we.iter().all(|&v| v > 0.0));
    let low_cons = vec![0.1_f32; fix.seq_len];
    let high_cons = vec![0.9_f32; fix.seq_len];
    let (_, we_lo) = compute_v5_c3d_gated_additive_cons_weights(
        fix.seq_len,
        &c3d,
        &low_cons,
        Some(&fix.has_msa),
        128.0,
        true,
        cfg,
    );
    let (_, we_hi) = compute_v5_c3d_gated_additive_cons_weights(
        fix.seq_len,
        &c3d,
        &high_cons,
        Some(&fix.has_msa),
        128.0,
        true,
        cfg,
    );
    assert!(
        we_hi[0] > we_lo[0],
        "higher conservation must boost Evo weight"
    );
}

#[test]
fn pvvep07_s2_thermodynamic_indel_invariants() {
    let fix = SyntheticV5Fixture::new(28, 4);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 3,
        indel_reg_beta: 0.5,
        seed: 9001,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let input = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let mut scratch = Pvvep07Scratch::new();
    let fused = infer_pvvep07(&view, &input, &fix.wt_aa, &mut scratch).expect("fused");

    // 1. Identity invariant: mut == wt => 0.0.
    let s_id = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &fix.wt_ascii);
    assert_eq!(s_id.to_bits(), 0.0_f64.to_bits());

    // 2. Equal-length multi-substitution matches `score_pvvep07_multi_mutant` bit-identically.
    let mut eq_mut = fix.wt_ascii.clone();
    let alt_a = (usize::from(fix.wt_aa[4]) + 3) % 20;
    let alt_b = (usize::from(fix.wt_aa[17]) + 5) % 20;
    eq_mut[4] = AA_BYTES[alt_a];
    eq_mut[17] = AA_BYTES[alt_b];
    let s_eq = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &eq_mut);
    let s_mm = score_pvvep07_multi_mutant(
        &fused,
        &fix.wt_aa,
        &[
            (4, u8::try_from(alt_a).unwrap_or(0)),
            (17, u8::try_from(alt_b).unwrap_or(0)),
        ],
    );
    assert_eq!(s_eq.to_bits(), s_mm.to_bits());

    // 3. Single deletion, multi-residue deletion, C-terminal deletion, insertion, and delins.
    let mut del1 = Vec::new();
    del1.extend_from_slice(&fix.wt_ascii[..10]);
    del1.extend_from_slice(&fix.wt_ascii[11..]);
    let s_del1 = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &del1);
    assert!(s_del1.is_finite() && s_del1 != 0.0);

    let mut del3 = Vec::new();
    del3.extend_from_slice(&fix.wt_ascii[..10]);
    del3.extend_from_slice(&fix.wt_ascii[13..]);
    let s_del3 = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &del3);
    assert!(s_del3.is_finite() && (s_del3 - s_del1).abs() > 1e-6);

    let del_cterm = &fix.wt_ascii[..fix.seq_len - 2];
    let s_cterm = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, del_cterm);
    assert!(s_cterm.is_finite());

    // 4. Insertion AA sensitivity: inserting "AA" vs "WW" produces distinct S2 scores via `ins_aa_logits`.
    let mut ins_aa = Vec::new();
    ins_aa.extend_from_slice(&fix.wt_ascii[..12]);
    ins_aa.extend_from_slice(b"AA");
    ins_aa.extend_from_slice(&fix.wt_ascii[12..]);
    let mut ins_ww = Vec::new();
    ins_ww.extend_from_slice(&fix.wt_ascii[..12]);
    ins_ww.extend_from_slice(b"WW");
    ins_ww.extend_from_slice(&fix.wt_ascii[12..]);
    let s_ins_aa = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &ins_aa);
    let s_ins_ww = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &ins_ww);
    assert!(s_ins_aa.is_finite() && s_ins_ww.is_finite());
    assert_ne!(
        s_ins_aa.to_bits(),
        s_ins_ww.to_bits(),
        "S2 insertion must depend on inserted AA identity via ins_aa_logits"
    );

    // 5. Delins (delete 2, insert 1).
    let mut delins = Vec::new();
    delins.extend_from_slice(&fix.wt_ascii[..9]);
    delins.push(b'K');
    delins.extend_from_slice(&fix.wt_ascii[11..]);
    let s_delins = score_pvvep07_indel_edit(&fused, &fix.wt_aa, &fix.wt_ascii, &delins);
    assert!(s_delins.is_finite());
}

#[test]
fn pvvep07_fail_closed_rejects_invalid_ctmc_hopfield_signs_and_oversized_file() {
    use super::format_v2::{
        RawPvvep07Header, compute_pvvep07_header_crc32c, validate_pvvep07_bytes,
    };
    use super::types::{PVVEP07_HEADER_BYTES, PVVEP07_MAX_FILE_BYTES};
    use crate::sha256::Sha256Hasher;

    let base = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        seed: 0x5EED_BAD1,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(base.as_bytes()).expect("valid base");
    let evo = view.evo_member(0).expect("evo member 0");
    let base_ptr = base.as_bytes().as_ptr() as usize;

    let rehash = |bytes: &mut [u8]| {
        let payload_crc = crc32c::crc32c(&bytes[PVVEP07_HEADER_BYTES..]);
        let mut sha = Sha256Hasher::new();
        sha.update(&bytes[PVVEP07_HEADER_BYTES..]);
        let payload_sha = sha.finalize_raw();
        let mut hdr: RawPvvep07Header =
            bytemuck::pod_read_unaligned(&bytes[..PVVEP07_HEADER_BYTES]);
        hdr.payload_crc32c = payload_crc;
        hdr.payload_sha256 = payload_sha;
        bytes[..PVVEP07_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let hdr_crc = compute_pvvep07_header_crc32c(&bytes[..PVVEP07_HEADER_BYTES]);
        hdr.header_crc32c = hdr_crc;
        bytes[..PVVEP07_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
    };

    let corrupt_f32 = |slice: &[f32], bad_val: f32| {
        let off = (slice.as_ptr() as usize) - base_ptr;
        let mut raw = base.as_bytes().to_vec();
        raw[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
        rehash(&mut raw);
        AlignedPvvepBuf::from_slice(&raw)
    };

    // 1. ctmc_pi <= 0.0 must fail closed.
    let bad_pi_zero = corrupt_f32(evo.hetero_ctmc_skip.ctmc_pi, 0.0);
    assert!(matches!(
        validate_pvvep07_bytes(bad_pi_zero.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
    let bad_pi_neg = corrupt_f32(evo.hetero_ctmc_skip.ctmc_pi, -0.05);
    assert!(matches!(
        validate_pvvep07_bytes(bad_pi_neg.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 2. ctmc_lambda > 1e-5 must fail closed.
    let bad_lam = corrupt_f32(evo.hetero_ctmc_skip.ctmc_lambda, 0.25);
    assert!(matches!(
        validate_pvvep07_bytes(bad_lam.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 3. ctmc_gamma_rates <= 0.0 must fail closed.
    let bad_gamma = corrupt_f32(evo.hetero_ctmc_skip.ctmc_gamma_rates, 0.0);
    assert!(matches!(
        validate_pvvep07_bytes(bad_gamma.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 4. hopfield_gamma < 0.0 must fail closed.
    let bad_hop = corrupt_f32(evo.hopfield_head.hopfield_gamma, -0.01);
    assert!(matches!(
        validate_pvvep07_bytes(bad_hop.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 5. Oversized > 16 MiB file must fail closed.
    let mut raw_big = vec![0_u8; PVVEP07_MAX_FILE_BYTES + 64];
    raw_big[..base.as_bytes().len()].copy_from_slice(base.as_bytes());
    let mut hdr_big: RawPvvep07Header =
        bytemuck::pod_read_unaligned(&raw_big[..PVVEP07_HEADER_BYTES]);
    hdr_big.header_crc32c = compute_pvvep07_header_crc32c(&raw_big[..PVVEP07_HEADER_BYTES]);
    raw_big[..PVVEP07_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr_big));
    let oversized = AlignedPvvepBuf::from_slice(&raw_big);
    assert!(matches!(
        validate_pvvep07_bytes(oversized.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}

#[test]
fn pvvep07_strict_wt_invariance_neural_encoders_ignore_phys_ddg_and_prod_gemme() {
    let fix = SyntheticV5Fixture::new(24, 4);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        boltz_wt_gamma0: 0.0,
        seed: 0x501D_1111,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let mut scratch = Pvvep07Scratch::new();

    // 1. Struct3dTowerV3 must be bit-identical regardless of `phys_ddg_f16` (INV-V50-WTFREE-2).
    let in_with_phys = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let mut in_no_phys = in_with_phys;
    if let Some(ref mut ex) = in_no_phys.struct_3d_extra {
        ex.phys_ddg_f16 = None;
    }
    let s3d_a = run_pvvep07_struct3d_forward(&view, &in_with_phys, &mut scratch).expect("s3d a");
    let s3d_b = run_pvvep07_struct3d_forward(&view, &in_no_phys, &mut scratch).expect("s3d b");
    assert_eq!(
        s3d_a.h_i, s3d_b.h_i,
        "phys_ddg must NOT enter Struct3dTowerV3"
    );
    assert_eq!(s3d_a.j_ij, s3d_b.j_ij);
    assert_eq!(s3d_a.indel_hmm_logits, s3d_b.indel_hmm_logits);
    assert_eq!(s3d_a.ins_aa_logits, s3d_b.ins_aa_logits);

    // 2. EvoTowerV4 must be bit-identical regardless of `prod_gemme_delta_e`.
    let in_with_gemme = fix.as_input(PvvepStructureModality::None, false, true, false);
    let mut in_no_gemme = in_with_gemme;
    if let Some(ref mut ev) = in_no_gemme.evo_msa {
        ev.prod_gemme_delta_e = None;
    }
    let evo_a =
        run_pvvep07_evo_forward(&view, &in_with_gemme, Some(&fix.wt_aa), &mut scratch).expect("a");
    let evo_b =
        run_pvvep07_evo_forward(&view, &in_no_gemme, Some(&fix.wt_aa), &mut scratch).expect("b");
    assert_eq!(evo_a.h_i, evo_b.h_i, "prod_gemme must NOT enter EvoTowerV4");
    assert_eq!(evo_a.j_ij, evo_b.j_ij);
    assert_eq!(evo_a.indel_hmm_logits, evo_b.indel_hmm_logits);
    assert_eq!(evo_a.ins_aa_logits, evo_b.ins_aa_logits);
}

#[test]
fn pvvep07_gnm_pinned_67_71_contract_and_hoisted_struct_physics() {
    let mut fix = SyntheticV5Fixture::new(24, 4);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        seed: 0x600D_6771,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let mut scratch = Pvvep07Scratch::new();

    // 1. Valid GNM visibly changes Struct3dTowerV3 output vs `gnm_dynamics_f16 = None`.
    let in_with_gnm = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let mut in_no_gnm = in_with_gnm;
    if let Some(ref mut ex) = in_no_gnm.struct_3d_extra {
        ex.gnm_dynamics_f16 = None;
    }
    let out_gnm = run_pvvep07_struct3d_forward(&view, &in_with_gnm, &mut scratch).expect("gnm");
    let out_none = run_pvvep07_struct3d_forward(&view, &in_no_gnm, &mut scratch).expect("none");
    let diff = out_gnm
        .h_i
        .iter()
        .zip(out_none.h_i.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        diff > 1e-4,
        "valid GNM [67..71) features must visibly influence Struct3dTowerV3 (diff={diff})"
    );

    // 2. Abstaining GNM (`gnm[1] <= 0.0` or NaN/Inf) MUST produce bit-identical output to `None`.
    let mut zero_stiff_gnm = vec![0u16; fix.seq_len * 3];
    for i in 0..fix.seq_len {
        zero_stiff_gnm[i * 3] = f32_to_f16_bits(1.5);
        zero_stiff_gnm[i * 3 + 1] = if i % 2 == 0 {
            f32_to_f16_bits(0.0)
        } else {
            0x7E00 // f16 NaN
        };
        zero_stiff_gnm[i * 3 + 2] = f32_to_f16_bits(0.8);
    }
    fix.gnm_dynamics_f16 = zero_stiff_gnm;
    let in_abstain = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let out_abstain =
        run_pvvep07_struct3d_forward(&view, &in_abstain, &mut scratch).expect("abstain");
    assert_eq!(
        out_abstain.h_i, out_none.h_i,
        "non-positive stiffness or non-finite GNM must mask to [0; 4] identically to None"
    );

    // 3. Hoisted `compute_bounded_gnm_dynamics` + `compute_pure_physics_ddg_f16` in pvault-core.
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
    // < 16 residue fragment deterministically abstains in GNM.
    let short_gnm = compute_bounded_gnm_dynamics(&fix.coords[..10 * 12], &[1u8; 10]);
    assert!(!short_gnm.has_gnm_dynamics);
}

fn make_3d_only_v5_input(l: usize, s3d: PvvepStruct3dInput<'_>) -> Pvvep07ProteinInput<'_> {
    Pvvep07ProteinInput {
        seq_len: l,
        crop_start: 0,
        orig_len: l,
        struct_3d: Some(s3d),
        struct_3d_extra: None,
        evo_msa: None,
        regime_override: None,
    }
}

#[test]
fn pvvep07_af2_idr_packing_gate_and_dual_zero_guard() {
    // Extended straight chain (CA spaced 3.8 A along Z): pairs with |i-j| >= 6 are >= 22.8 A apart -> n_nl == 0!
    let l = 20usize;
    let mut ext_coords = Vec::with_capacity(l * 12);
    for i in 0..l {
        let z = (i as f32) * 3.8;
        ext_coords.extend_from_slice(&[
            -0.5,
            0.0,
            z - 0.5,
            0.0,
            0.0,
            z,
            0.5,
            0.0,
            z + 0.5,
            0.8,
            0.5,
            z + 0.5,
        ]);
    }
    let cmask = vec![true; l];
    let plddt = vec![90.0_f32; l];
    let s3d_af2_idr = PvvepStruct3dInput {
        coord_n_ca_c_o: &ext_coords,
        coord_mask: &cmask,
        dssp_3di_u8: None,
        hse_up_down: None,
        plddt: Some(&plddt),
        modality: PvvepStructureModality::AlphaFold,
        resolution_hundredths: 0,
    };
    let s3d_exp = PvvepStruct3dInput {
        modality: PvvepStructureModality::Experimental,
        plddt: None,
        resolution_hundredths: 200,
        ..s3d_af2_idr
    };

    // 1. AF2 IDR (`n_nl == 0`) with `k_pack = 5.0` gets `c_3d == 0.0`; `Experimental` is unaffected (`c_3d == 1.0`).
    let (c3d_idr, _) =
        kernel_v2::compute_s3d_c3d_site_weights(l, &make_3d_only_v5_input(l, s3d_af2_idr), 5.0);
    assert!(
        c3d_idr.iter().all(|&v| v == 0.0_f32),
        "AF2 IDR with n_nl==0 must get c_3d==0: {c3d_idr:?}"
    );
    let (c3d_idr_disabled, _) =
        kernel_v2::compute_s3d_c3d_site_weights(l, &make_3d_only_v5_input(l, s3d_af2_idr), 0.0);
    assert!(c3d_idr_disabled.iter().all(|&v| v > 0.5));
    let (c3d_exp, _) =
        kernel_v2::compute_s3d_c3d_site_weights(l, &make_3d_only_v5_input(l, s3d_exp), 5.0);
    assert!(c3d_exp.iter().all(|&v| (v - 1.0).abs() < 1e-6));

    // 2. Globular AF2 (all CAs within 6 A cluster) gets `0 < pack_factor < 1`.
    let mut glob_coords = Vec::with_capacity(l * 12);
    for i in 0..l {
        let a = (i as f32) * 0.5;
        let ca = [3.0 * a.cos(), 3.0 * a.sin(), 0.2 * (i as f32)];
        glob_coords.extend_from_slice(&[
            ca[0] - 0.5,
            ca[1],
            ca[2],
            ca[0],
            ca[1],
            ca[2],
            ca[0] + 0.5,
            ca[1],
            ca[2],
            ca[0] + 0.8,
            ca[1] + 0.4,
            ca[2],
        ]);
    }
    let s3d_af2_glob = PvvepStruct3dInput {
        coord_n_ca_c_o: &glob_coords,
        ..s3d_af2_idr
    };
    let (c3d_glob, _) =
        kernel_v2::compute_s3d_c3d_site_weights(l, &make_3d_only_v5_input(l, s3d_af2_glob), 5.0);
    assert!(
        c3d_glob.iter().all(|&v| v > 0.1 && v < 1.0),
        "globular AF2 must get intermediate packing factor: {c3d_glob:?}"
    );

    // 3. IDR dual-zero guard: when `c_3d == 0.0`, `lam == 1.0`, and `shell_cons == 0.0`, `beta_evo[i] > 0.0`!
    let cfg = Pvvep07FusionConfig {
        fusion_cons_lambda: 1.0,
        fusion_msa_ic_floor: 0.5,
        ..Pvvep07FusionConfig::default()
    };
    let zero_cons = vec![0.0_f32; l];
    let has_msa_col = vec![true; l];
    let (w3, we) = compute_v5_c3d_gated_additive_cons_weights(
        l,
        &c3d_idr,
        &zero_cons,
        Some(&has_msa_col),
        64.0,
        true,
        cfg,
    );
    assert!(w3.iter().all(|&v| v == 0.0_f32));
    assert!(
        we.iter().all(|&v| v.is_finite() && v > 0.0_f32),
        "IDR dual-zero guard must preserve strictly positive beta_evo on has_msa_col=true: {we:?}"
    );
}

#[test]
fn pvvep07_noisy_msa_ic_gate_and_empty_msa_nan_safety() {
    let l = 16usize;
    let c3d = vec![1.0_f32; l];
    let has_msa = vec![true; l];
    let low_cons = vec![0.15_f32; l];
    let high_cons = vec![0.85_f32; l];

    let cfg_neutral = Pvvep07FusionConfig {
        fusion_msa_ic_floor: 1.0,
        ..Pvvep07FusionConfig::default()
    };
    let cfg_gated = Pvvep07FusionConfig {
        fusion_msa_ic_floor: 0.3,
        ..Pvvep07FusionConfig::default()
    };

    let (_, we_low_neutral) = compute_v5_c3d_gated_additive_cons_weights(
        l,
        &c3d,
        &low_cons,
        Some(&has_msa),
        128.0,
        true,
        cfg_neutral,
    );
    let (_, we_low_gated) = compute_v5_c3d_gated_additive_cons_weights(
        l,
        &c3d,
        &low_cons,
        Some(&has_msa),
        128.0,
        true,
        cfg_gated,
    );
    assert!(
        we_low_gated[0] < we_low_neutral[0],
        "noisy low-IC MSA must reduce beta_evo when ic_floor < 1.0 ({} vs {})",
        we_low_gated[0],
        we_low_neutral[0]
    );

    let (_, we_high_gated) = compute_v5_c3d_gated_additive_cons_weights(
        l,
        &c3d,
        &high_cons,
        Some(&has_msa),
        128.0,
        true,
        cfg_gated,
    );
    assert!(we_high_gated[0] > we_low_gated[0]);

    // Empty `has_msa_col` (all false) must be strictly NaN-free.
    let no_cols = vec![false; l];
    let (w3_empty, we_empty) = compute_v5_c3d_gated_additive_cons_weights(
        l,
        &c3d,
        &low_cons,
        Some(&no_cols),
        128.0,
        true,
        Pvvep07FusionConfig {
            fusion_msa_ic_floor: 0.0,
            ..Pvvep07FusionConfig::default()
        },
    );
    assert!(w3_empty.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(we_empty.iter().all(|v| v.is_finite() && *v == 0.0));
}

fn assert_single_tower_abstention_preserves_direction(
    view: &Pvvep07WeightsView<'_>,
    fix: &SyntheticV5Fixture,
    site: usize,
    scratch: &mut Pvvep07Scratch,
) {
    let in_msa_active = fix.as_input(PvvepStructureModality::None, false, true, true);
    let mut in_msa_none = in_msa_active;
    if let Some(ref mut ev) = in_msa_none.evo_msa {
        ev.prod_gemme_delta_e = None;
    }
    let msa_active = infer_pvvep07(view, &in_msa_active, &fix.wt_aa, scratch).expect("msa a");
    let msa_none = infer_pvvep07(view, &in_msa_none, &fix.wt_aa, scratch).expect("msa n");
    let dot: f64 = (0..20)
        .map(|a| {
            f64::from(msa_active.fused_single_de[site][a])
                * f64::from(msa_none.fused_single_de[site][a])
        })
        .sum();
    let na: f64 = msa_active.fused_single_de[site]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let nn: f64 = msa_none.fused_single_de[site]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (na * nn).max(1e-12);
    assert!(
        cos > 0.999_99 && na >= nn * 0.999,
        "single-tower abstaining site {site} must preserve exact neural direction and >=1x norm: cos={cos} na={na} nn={nn}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 3-pillar abstention and attenuated multi-mutant verification"
)]
fn pvvep07_hierarchical_3pillar_abstention_and_undiluted_multimutant() {
    let mut fix = SyntheticV5Fixture::new(24, 4);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        fusion_phys_ddg_alpha: 0.25,
        fusion_gemme_alpha_max: 0.35,
        fusion_gemme_neff_mid: 32.0,
        fusion_gemme_gap_power: 1.0,
        fusion_msa_ic_floor: 0.5,
        fusion_afdb_pack_k: 0.0,
        seed: 0x3F11_AA55,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let mut scratch = Pvvep07Scratch::new();

    // 1. All-zero phys_ddg & prod_gemme must match `None` (no attenuation on abstaining arrays).
    let mut in_none = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    if let Some(ref mut ex) = in_none.struct_3d_extra {
        ex.phys_ddg_f16 = None;
    }
    if let Some(ref mut ev) = in_none.evo_msa {
        ev.prod_gemme_delta_e = None;
    }
    let fused_none = infer_pvvep07(&view, &in_none, &fix.wt_aa, &mut scratch).expect("none");

    let zero_phys = vec![0u16; fix.seq_len * 20];
    let zero_gemme = vec![[0.0_f32; 20]; fix.seq_len];
    let mut in_zeros = in_none;
    if let Some(ref mut ex) = in_zeros.struct_3d_extra {
        ex.phys_ddg_f16 = Some(&zero_phys);
    }
    if let Some(ref mut ev) = in_zeros.evo_msa {
        ev.prod_gemme_delta_e = Some(&zero_gemme);
    }
    let fused_zeros = infer_pvvep07(&view, &in_zeros, &fix.wt_aa, &mut scratch).expect("zeros");
    assert_eq!(
        fused_none.fused_single_de, fused_zeros.fused_single_de,
        "all-zero phys_ddg / prod_gemme must abstain identically to None"
    );

    // 2. Per-site abstention at site 5 (zero row in both phys_ddg & prod_gemme) while other sites active.
    for a in 0..20 {
        fix.phys_ddg_f16[5 * 20 + a] = 0;
        fix.prod_gemme_delta_e[5][a] = 0.0;
    }
    let in_active = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused_active = infer_pvvep07(&view, &in_active, &fix.wt_aa, &mut scratch).expect("active");

    // Exact WT == 0.0 invariant at every site.
    for (i, &wt) in fix.wt_aa.iter().enumerate() {
        assert_eq!(fused_active.fused_single_de[i][usize::from(wt)], 0.0_f32);
    }
    // Active site 10 visibly differs from neural-only `fused_none`.
    let site10_diff: f32 = (0..20)
        .map(|a| (fused_active.fused_single_de[10][a] - fused_none.fused_single_de[10][a]).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        site10_diff > 1e-3,
        "active Phys-ddG + GEMME pillars must shift fused_single_de (diff={site10_diff})"
    );
    // Abstaining site 5 is NOT attenuated by `(1 - alpha)`: since re-normalizing the blended
    // pillar back to unit RMS divides by `sigma_u <= 1.0`, the abstaining site's norm is `>= none`!
    let site5_norm_active: f32 = fused_active.fused_single_de[5]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let site5_norm_none: f32 = fused_none.fused_single_de[5]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        site5_norm_active >= site5_norm_none * 0.99,
        "abstaining site 5 must NOT be attenuated by (1 - alpha): active={site5_norm_active} none={site5_norm_none}"
    );
    assert_single_tower_abstention_preserves_direction(&view, &fix, 5, &mut scratch);

    // 3. Attenuated multi-mutant consistency (`INV-W1-POTTS-STATE-1`):
    //    `score_substitutions_decomposed.delta_e_total_bits == score_pvvep07_multi_mutant * scale_bits()`
    //    and pairwise cross-terms are consistently scaled by `pillar_{3d,evo}_nn_scale`.
    let muts = vec![(2usize, 11u8), (9usize, 3u8), (19usize, 16u8)];
    let multi = score_pvvep07_multi_mutant(&fused_active, &fix.wt_aa, &muts);
    let decomp = fused_active.score_substitutions_decomposed(&fix.wt_aa, &muts);
    let expected_bits = multi * fused_active.scale_bits();
    assert!(
        (decomp.delta_e_total_bits - expected_bits).abs() <= 1e-5,
        "decomposed total bits ({}) must match multi_mutant * scale_bits ({expected_bits})",
        decomp.delta_e_total_bits
    );
    assert!(
        fused_none
            .pillar_3d_nn_scale
            .iter()
            .all(|&s| (s - 1.0).abs() < 1e-6)
            && fused_none
                .pillar_evo_nn_scale
                .iter()
                .all(|&s| (s - 1.0).abs() < 1e-6),
        "disabled analytical blending must leave pillar_*_nn_scale == 1.0"
    );
    assert!(
        fused_active.pillar_3d_nn_scale[2] > 0.0
            && (fused_active.pillar_3d_nn_scale[2] - 1.0).abs() > 1e-3,
        "active Phys-ddG blend must populate attenuated pillar_3d_nn_scale, got {}",
        fused_active.pillar_3d_nn_scale[2]
    );
    assert!(
        fused_active.pillar_evo_nn_scale[2] > 0.0
            && (fused_active.pillar_evo_nn_scale[2] - 1.0).abs() > 1e-3,
        "active prod_gemme blend must populate attenuated pillar_evo_nn_scale, got {}",
        fused_active.pillar_evo_nn_scale[2]
    );
}

#[test]
fn pvvep07_r1_parity_empty_msa_and_zero_neff_early_returns() {
    // (a) `has_msa_col = [false; L]` with `tier_neff > 0` in `fuse_pvvep07_towers` yields
    //     `beta_evo == 0.0` and unattenuated `alpha_3d` (`== c_3d`).
    let mut fix = SyntheticV5Fixture::new(20, 0);
    fix.has_msa.fill(false);
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        fusion_gemme_alpha_max: 0.35,
        fusion_msa_ic_floor: 0.5,
        seed: 0x0005_2101,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let mut scratch = Pvvep07Scratch::new();
    let in_empty_msa = fix.as_input(PvvepStructureModality::Experimental, false, true, false);
    let fused_empty_msa =
        infer_pvvep07(&view, &in_empty_msa, &fix.wt_aa, &mut scratch).expect("empty msa fuse");
    assert!(
        fused_empty_msa.beta_evo.iter().all(|&b| b == 0.0_f32),
        "all-false has_msa_col with tier_neff>0 must yield beta_evo==0: {:?}",
        fused_empty_msa.beta_evo
    );
    assert!(
        fused_empty_msa
            .alpha_3d
            .iter()
            .all(|&a| (a - 1.0_f32).abs() < 1e-6),
        "all-false has_msa_col must keep alpha_3d unattenuated: {:?}",
        fused_empty_msa.alpha_3d
    );

    // (b) `tier_neff == 0.0` (and NaN) with `fusion_gemme_alpha_max > 0` and non-zero
    //     `prod_gemme_delta_e` early-returns exact `s_evo` (bit-identical to `None`).
    fix.has_msa.fill(true);
    for bad_neff in [0.0_f32, f32::NAN] {
        let mut in_with_g = fix.as_input(PvvepStructureModality::None, false, true, false);
        if let Some(ref mut ev) = in_with_g.evo_msa {
            ev.tier_neff = bad_neff;
        }
        let mut in_no_g = in_with_g;
        if let Some(ref mut ev) = in_no_g.evo_msa {
            ev.prod_gemme_delta_e = None;
        }
        let evo_a =
            run_pvvep07_evo_forward(&view, &in_with_g, Some(&fix.wt_aa), &mut scratch).expect("a");
        let evo_b =
            run_pvvep07_evo_forward(&view, &in_no_g, Some(&fix.wt_aa), &mut scratch).expect("b");
        let f_with_g = fuse_pvvep07_towers(
            None,
            Some(evo_a),
            &fix.wt_aa,
            &in_with_g,
            view.config().fusion,
        )
        .expect("f with g");
        let f_no_g = fuse_pvvep07_towers(
            None,
            Some(evo_b),
            &fix.wt_aa,
            &in_no_g,
            view.config().fusion,
        )
        .expect("f no g");
        assert_eq!(
            f_with_g.fused_single_de, f_no_g.fused_single_de,
            "tier_neff={bad_neff} must early-return exact s_evo without sigma_umsa drift"
        );
    }
}

#[test]
fn pvvep07_r1_parity_nan_rms_and_none_modality_c3d() {
    // (c) Non-finite RMS rows are excluded from BOTH `w_sum` and `valid_rows`, and constant/zero
    //     matrices return `(rms_min_scale, false)`.
    let row_ok: [f32; 20] = core::array::from_fn(|a| (a as f32) - 9.5);
    let mut row_nan = row_ok;
    row_nan[3] = f32::NAN;
    let (sig_clean, has_clean) =
        compute_row_centered_weighted_rms_scale_with_var(&[row_ok], 1e-6, 1e-2, Some(&[1.0_f32]));
    let (sig_with_nan, has_with_nan) = compute_row_centered_weighted_rms_scale_with_var(
        &[row_ok, row_nan],
        1e-6,
        1e-2,
        Some(&[1.0_f32, 100.0_f32]),
    );
    let (sig_unw_nan, _) =
        compute_row_centered_weighted_rms_scale_with_var(&[row_ok, row_nan], 1e-6, 1e-2, None);
    assert!(has_clean && has_with_nan);
    assert!((sig_clean - sig_with_nan).abs() < 1e-6);
    assert!((sig_clean - sig_unw_nan).abs() < 1e-6);

    let (sig_const, has_const) =
        compute_row_centered_weighted_rms_scale_with_var(&[[3.5_f32; 20]; 4], 1e-6, 1e-2, None);
    assert_eq!(sig_const, 1e-2_f32);
    assert!(!has_const);
    let (sig_all_nan, has_all_nan) =
        compute_row_centered_weighted_rms_scale_with_var(&[row_nan; 2], 1e-6, 1e-2, None);
    assert_eq!(sig_all_nan, 1e-2_f32);
    assert!(!has_all_nan);

    // (d) `PvvepStructureModality::None` yields `c_3d == 0.0` even when `coord_mask` is all `true`.
    let fix = SyntheticV5Fixture::new(20, 0);
    let s3d_none_mod = PvvepStruct3dInput {
        coord_n_ca_c_o: &fix.coords,
        coord_mask: &fix.cmask,
        dssp_3di_u8: None,
        hse_up_down: None,
        plddt: None,
        modality: PvvepStructureModality::None,
        resolution_hundredths: 0,
    };
    let (c3d_none, _) = kernel_v2::compute_s3d_c3d_site_weights(
        fix.seq_len,
        &make_3d_only_v5_input(fix.seq_len, s3d_none_mod),
        5.0,
    );
    assert!(
        c3d_none.iter().all(|&v| v == 0.0_f32),
        "PvvepStructureModality::None must yield c_3d==0: {c3d_none:?}"
    );
}

#[test]
fn pvvep06_unified_mdi_header_roundtrip_and_dispatch_invariants() {
    use super::format_v2::{
        RawPvvep07Header, compute_pvvep07_header_crc32c, validate_pvvep07_bytes,
    };
    use super::indel_scoring::{
        score_pvvep07_indel_edit, score_pvvep07_indel_edit_span,
        score_pvvep07_indel_edit_span_unified_mdi,
    };
    use super::kernel_v2::score_pvvep07_multi_mutant;
    use super::types::{PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI, PVVEP07_HEADER_BYTES};

    assert_eq!(PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI, 2);

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 0,
        seed: 6006,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid UnifiedMdi v5 buf");

    // Legacy 0 (PurePotts), 1 (HybridS2), and >= 3 fail closed with clear retirement diagnostics.
    for rejected_mode in [0u32, 1u32, 3u32] {
        let mut bad_raw = buf.as_bytes().to_vec();
        let mut hdr: RawPvvep07Header =
            bytemuck::pod_read_unaligned(&bad_raw[..PVVEP07_HEADER_BYTES]);
        hdr.default_indel_mode = rejected_mode;
        bad_raw[..PVVEP07_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        hdr.header_crc32c = compute_pvvep07_header_crc32c(&bad_raw[..PVVEP07_HEADER_BYTES]);
        bad_raw[..PVVEP07_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let bad_buf = AlignedPvvepBuf::from_slice(&bad_raw);
        let err = validate_pvvep07_bytes(bad_buf.as_bytes())
            .expect_err("retired/invalid default_indel_mode must fail closed");
        assert!(
            matches!(err, PvvepError::InvalidDimensions(msg) if msg.contains("UnifiedMdi")),
            "expected InvalidDimensions mentioning UnifiedMdi for mode {rejected_mode}, got {err:?}"
        );
    }

    let fix = SyntheticV5Fixture::new(28, 4);
    let mut scratch = Pvvep07Scratch::new();
    let in_dual = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused_dual = infer_pvvep07(&view, &in_dual, &fix.wt_aa, &mut scratch).expect("dual");

    assert_eq!(
        score_pvvep07_indel_edit(&fused_dual, &fix.wt_aa, &fix.wt_ascii, &fix.wt_ascii).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &fix.wt_aa, (10, 10), b"").to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &fix.wt_aa, (12, 8), b"").to_bits(),
        0.0_f64.to_bits()
    );

    let alt_a = (usize::from(fix.wt_aa[5]) + 3) % 20;
    let alt_b = (usize::from(fix.wt_aa[7]) + 6) % 20;
    let ins_eq = [AA_BYTES[alt_a], fix.wt_ascii[6], AA_BYTES[alt_b]];
    let s_eq = score_pvvep07_indel_edit_span(&fused_dual, &fix.wt_aa, (5, 8), &ins_eq);
    let s_mm = score_pvvep07_multi_mutant(
        &fused_dual,
        &fix.wt_aa,
        &[
            (5, u8::try_from(alt_a).unwrap_or(0)),
            (7, u8::try_from(alt_b).unwrap_or(0)),
        ],
    );
    assert_eq!(s_eq.to_bits(), s_mm.to_bits());

    let mut fused_eq = fused_dual.clone();
    fused_eq.alpha_3d[9] = fused_eq.alpha_3d[6];
    fused_eq.beta_evo[9] = fused_eq.beta_evo[6];
    let s_del = score_pvvep07_indel_edit_span_unified_mdi(&fused_eq, &fix.wt_aa, (6, 9), b"");
    let s_ins = score_pvvep07_indel_edit_span_unified_mdi(&fused_eq, &fix.wt_aa, (6, 6), b"GK");
    let s_delins = score_pvvep07_indel_edit_span_unified_mdi(&fused_eq, &fix.wt_aa, (6, 9), b"GK");
    assert!(s_delins.is_finite());
    // Wave 27 (`INV-W27-UNIFIED-DELINS-FORWARD-2`): `(6, 9) + b"GK"` is a single-gap net deletion
    // (`net_del = 1`) + compensating substitutions, NOT double gap-open `del(6, 9) + ins(6, "GK")`.
    assert_ne!(s_delins.to_bits(), (s_del + s_ins).to_bits());

    let mut del_seq = Vec::new();
    del_seq.extend_from_slice(&fix.wt_ascii[..6]);
    del_seq.extend_from_slice(&fix.wt_ascii[9..]);
    let s_dispatch = score_pvvep07_indel_edit(&fused_eq, &fix.wt_aa, &fix.wt_ascii, &del_seq);
    assert_eq!(s_dispatch.to_bits(), s_del.to_bits());
}

fn ref_unified_mdi_tower_del(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    potts_temp: f64,
    sigma_cal_ref: f64,
    rms_min: f32,
    weights: &[f32],
    wt: &[u8],
    (s, e): (usize, usize),
) -> f64 {
    use super::kernel_v2::compute_pvvep07_tower_cond_logits;

    let sig_ref = sigma_cal_ref.max(f64::from(rms_min));
    let cond = compute_pvvep07_tower_cond_logits(tower, wt);
    let margin_nats_at = |row: &[f32; 20], aa: usize| -> f64 {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / 20.0;
        f64::from(row[aa]) - mean
    };
    let mut trans_nats = 0.0_f64;
    for i in s..e {
        let wi = f64::from(weights[i]);
        if wi == 0.0 {
            continue;
        }
        let sx = super::indel_scoring::IndelTransitionSimplex::from_raw_logits(
            tower.indel_hmm_logits[i],
        );
        if i == s {
            trans_nats += wi * (sx.log_p_md - sx.log_p_mm);
        } else {
            trans_nats += wi * (sx.log_p_dd - sx.log_p_mm);
        }
    }
    if e < tower.seq_len {
        let we = f64::from(weights[e]);
        if we != 0.0 {
            let sx = super::indel_scoring::IndelTransitionSimplex::from_raw_logits(
                tower.indel_hmm_logits[e],
            );
            trans_nats += we * (sx.log_p_dm - sx.log_p_mm);
        }
    }
    let mut emit_nats = 0.0_f64;
    let mut int_j = 0.0_f64;
    for i in s..e {
        let wti = usize::from(wt[i]);
        if wti >= 20 {
            continue;
        }
        let wi = f64::from(weights[i]);
        if wi != 0.0 {
            emit_nats -= wi * margin_nats_at(&cond[i], wti);
        }
        for slot in 0..tower.k_neighbors {
            let ge = i * tower.k_neighbors + slot;
            if !tower.graph.edge_mask[ge] {
                continue;
            }
            let j = tower.graph.nbr_idx[ge] as usize;
            if j >= s && j < e && j != i {
                let wtj = usize::from(wt[j]);
                if wtj < 20 {
                    let wij = f64::midpoint(wi, f64::from(weights[j]));
                    int_j += wij * f64::from(tower.j_ij[ge * 400 + wti * 20 + wtj]);
                }
            }
        }
    }
    let mut hop_corr = 0.0_f64;
    if let Some(hop) = &tower.hopfield {
        for i in s..e {
            let wti = usize::from(wt[i]);
            if wti >= 20 {
                continue;
            }
            for j in s..e {
                if j == i {
                    continue;
                }
                let wtj = usize::from(wt[j]);
                if wtj >= 20 {
                    continue;
                }
                let wij = f64::midpoint(f64::from(weights[i]), f64::from(weights[j]));
                let mut dot = 0.0_f64;
                for m in 0..hop.rank {
                    dot += f64::from(hop.gamma_eff[m])
                        * f64::from(hop.w[(i * 20 + wti) * hop.rank + m])
                        * f64::from(hop.w[(j * 20 + wtj) * hop.rank + m]);
                }
                hop_corr += 0.5 * wij * dot;
            }
        }
    }
    trans_nats / sig_ref + (emit_nats + 0.5 * int_j + hop_corr) / (potts_temp * sig_ref)
}

#[test]
fn pvvep06_unified_mdi_analytical_parity_and_edge_guards() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 0,
        seed: 6007,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid UnifiedMdi v5 buf");
    let fix = SyntheticV5Fixture::new(28, 4);
    let mut scratch = Pvvep07Scratch::new();

    let regimes = [
        (
            "3D+MSA",
            fix.as_input(PvvepStructureModality::Experimental, true, true, true),
        ),
        ("3D-only", {
            let mut inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
            inp.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
            inp
        }),
        ("MSA-only", {
            let mut inp = fix.as_input(PvvepStructureModality::None, false, true, true);
            inp.regime_override = Some(PvvepModalityRegime::MsaOnly);
            inp
        }),
    ];
    for (label, inp) in regimes {
        let fused = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect(label);
        for &(ds, de) in &[(0, 1), (7, 8), (5, 11), (fix.seq_len - 3, fix.seq_len)] {
            let got = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (ds, de), b"");
            let mut expected = 0.0_f64;
            let sig_ref = fused.sigma_cal_ref_nats();
            if let (Some(t), Some(_)) = (&fused.struct3d, fused.sigma_3d) {
                expected += ref_unified_mdi_tower_del(
                    t,
                    f64::from(fused.s3d_potts_temp),
                    sig_ref,
                    fused.rms_min_scale,
                    &fused.alpha_3d,
                    &fix.wt_aa,
                    (ds, de),
                );
            }
            if let (Some(t), Some(_)) = (&fused.evo, fused.sigma_evo) {
                expected += ref_unified_mdi_tower_del(
                    t,
                    f64::from(fused.evo_potts_temp),
                    sig_ref,
                    fused.rms_min_scale,
                    &fused.beta_evo,
                    &fix.wt_aa,
                    (ds, de),
                );
            }
            assert!(
                (got - expected).abs() < 1e-11,
                "{label} del[{ds}..{de}): got={got} expected={expected}"
            );
        }
        let s_ins_n = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (0, 0), b"A");
        let s_ins_mid =
            score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (10, 10), b"GW");
        let s_ins_c = score_pvvep07_indel_edit_span_unified_mdi(
            &fused,
            &fix.wt_aa,
            (fix.seq_len, fix.seq_len),
            b"K",
        );
        assert_eq!(s_ins_n, 0.0, "{label} N-terminal insertion must abstain");
        assert_eq!(s_ins_c, 0.0, "{label} C-terminal insertion must abstain");
        assert!(s_ins_mid.is_finite());
        let _ = label;
    }
}

fn durbin_lse_ref(cands: &[f64]) -> f64 {
    let mx = cands.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = cands.iter().map(|&s| (s - mx).exp()).sum();
    mx + sum_exp.ln()
}

#[test]
fn pvvep06_unified_mdi_boltzmann_register_shift_marginalization() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;
    use super::types::IndelRegisterPolicy;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 2,
        indel_reg_beta: 0.5,
        seed: 6009,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid UnifiedMdi v5 buf");
    let fix = SyntheticV5Fixture::new(28, 4);
    let mut scratch = Pvvep07Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused_reg = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("reg");
    let mut fused_hw0 = fused_reg.clone();
    fused_hw0.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let sig_cal = fused_reg.sigma_cal_ref_nats();

    // 1. Deletion marginalization (`delta in -2..=2`) via exact Durbin Forward `log_sum_exp` at `beta = 1.0`.
    let (ds0, de0) = (8usize, 11usize);
    let got_del =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_reg, &fix.wt_aa, (ds0, de0), b"");
    let del_cands_nats: Vec<f64> = (-2isize..=2)
        .map(|delta| {
            let (ds, de) = (
                ds0.checked_add_signed(delta).expect("ds"),
                de0.checked_add_signed(delta).expect("de"),
            );
            let sub_nats = ref_del_shift_sub_cost_nats(&fused_reg, &fix.wt_aa, ds0, de0, delta);
            score_pvvep07_indel_edit_span_unified_mdi(&fused_hw0, &fix.wt_aa, (ds, de), b"")
                * sig_cal
                + sub_nats
        })
        .collect();
    let exp_del = durbin_lse_ref(&del_cands_nats) / sig_cal;
    assert!(
        (got_del - exp_del).abs() < 1e-11,
        "del: got={got_del} exp={exp_del}"
    );
    let d_max = del_cands_nats
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        / sig_cal;
    let lse_cap = d_max + (del_cands_nats.len() as f64).ln() / sig_cal;
    assert!(got_del >= d_max - 1e-12 && got_del <= lse_cap + 1e-12);

    // 2. Insertion marginalization (`delta in -2..=2`) via exact Durbin Forward `log_sum_exp` at `beta = 1.0`.
    let ins_ascii = b"GW";
    let got_ins =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_reg, &fix.wt_aa, (10, 10), ins_ascii);
    let mut mut_ascii = Vec::with_capacity(fix.seq_len + 2);
    mut_ascii.extend_from_slice(&fix.wt_ascii[..10]);
    mut_ascii.extend_from_slice(ins_ascii);
    mut_ascii.extend_from_slice(&fix.wt_ascii[10..]);
    let mut_aa: Vec<u8> = mut_ascii
        .iter()
        .map(|&ch| crate::types::Residue::from_ascii(ch).expect("aa").as_u8())
        .collect();
    let ins_cands_nats: Vec<f64> = (-2isize..=2)
        .map(|delta| {
            let p = 10usize.checked_add_signed(delta).expect("p");
            let sub_nats =
                ref_ins_shift_sub_cost_nats(&fused_reg, &fix.wt_aa, &mut_aa, 10, 2, delta);
            score_pvvep07_indel_edit_span_unified_mdi(
                &fused_hw0,
                &fix.wt_aa,
                (p, p),
                &mut_ascii[p..p + 2],
            ) * sig_cal
                + sub_nats
        })
        .collect();
    let exp_ins = durbin_lse_ref(&ins_cands_nats) / sig_cal;
    assert!(
        (got_ins - exp_ins).abs() < 1e-11,
        "ins: got={got_ins} exp={exp_ins}"
    );
}

#[test]
fn pvvep06_unified_mdi_extreme_logits_zero_weights_and_noncanonical_guards() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        seed: 6008,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid UnifiedMdi v5 buf");
    let fix = SyntheticV5Fixture::new(28, 4);
    let mut scratch = Pvvep07Scratch::new();
    let inp = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused_dual = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("dual");
    assert!(fused_dual.struct3d_cond_logits.is_some() && fused_dual.evo_cond_logits.is_some());
    let mut uncached = fused_dual.clone();
    uncached.struct3d_cond_logits = None;
    uncached.evo_cond_logits = None;
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &fix.wt_aa, (6, 9), b"GK").to_bits(),
        score_pvvep07_indel_edit_span_unified_mdi(&uncached, &fix.wt_aa, (6, 9), b"GK").to_bits(),
        "cached cond_logits must be bit-identical to freshly recomputed cond_logits"
    );

    let mut extreme = fused_dual.clone();
    if let Some(t) = extreme.struct3d.as_mut() {
        for row in &mut t.indel_hmm_logits {
            *row = [50.0, -50.0, -50.0, 50.0];
        }
    }
    if let Some(t) = extreme.evo.as_mut() {
        for row in &mut t.indel_hmm_logits {
            *row = [-50.0, 50.0, 50.0, -50.0];
        }
    }
    let s_ext_del = score_pvvep07_indel_edit_span_unified_mdi(&extreme, &fix.wt_aa, (3, 7), b"");
    let s_ext_ins = score_pvvep07_indel_edit_span_unified_mdi(&extreme, &fix.wt_aa, (3, 3), b"AA");
    assert!(s_ext_del.is_finite() && s_ext_ins.is_finite());

    let mut zero_w = fused_dual.clone();
    zero_w.alpha_3d.fill(0.0);
    zero_w.beta_evo.fill(0.0);
    zero_w.fused_single_de.fill([0.0; 20]);
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&zero_w, &fix.wt_aa, (4, 8), b"").to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&zero_w, &fix.wt_aa, (4, 4), b"AA").to_bits(),
        0.0_f64.to_bits()
    );

    let mut noncanon_wt = fix.wt_aa.clone();
    noncanon_wt[4] = 20;
    let s_nc_del =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &noncanon_wt, (4, 5), b"");
    let s_nc_ins =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &noncanon_wt, (5, 5), b"A");
    assert!(s_nc_del.is_finite() && s_nc_ins.is_finite());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Builds exact compensatory 2-tower Potts fixture and verifies fused + per-pillar parity"
)]
fn inv_w1_potts_state_1_decomposed_parity_and_compensatory_double_mutant() {
    let seq_len = 16usize;
    let k = 2usize;
    let wt: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let m2 = (wt[2] + 1) % 20;
    let m3 = (wt[3] + 2) % 20;
    let w2 = usize::from(wt[2]);
    let w3 = usize::from(wt[3]);
    let a2 = usize::from(m2);
    let a3 = usize::from(m3);

    // Build a symmetric reciprocal edge (2 <-> 3) with exact compensatory Potts ΔE == 0.0:
    // ΔE_2(m2) = -2.0, ΔE_3(m3) = -2.0, ΔJ_{2,3}(m2, m3) = +4.0 => total Potts ΔE = 0.0.
    let mut nbr_idx = vec![0u32; seq_len * k];
    let mut edge_mask = vec![false; seq_len * k];
    let mut has_3d_edge = vec![false; seq_len * k];
    let mut rev_edge_slot = vec![-1i16; seq_len * k];
    nbr_idx[2 * k] = 3;
    edge_mask[2 * k] = true;
    has_3d_edge[2 * k] = true;
    rev_edge_slot[2 * k] = 0;
    nbr_idx[3 * k] = 2;
    edge_mask[3 * k] = true;
    has_3d_edge[3 * k] = true;
    rev_edge_slot[3 * k] = 0;

    let make_compensatory_tower = |scale: f32| -> Pvvep07TowerOutput {
        let mut h_i = vec![[0.0_f32; 20]; seq_len];
        for (i, row) in h_i.iter_mut().enumerate() {
            for (a, slot) in row.iter_mut().enumerate() {
                *slot = if a == usize::from(wt[i]) {
                    0.5 * scale
                } else {
                    -0.3 * scale * (((i + a) % 5) as f32 + 1.0)
                };
            }
        }
        // Reset sites 2 and 3 to exact controlled ΔE_single = -2.0 * scale at m2/m3.
        h_i[2][w2] = 0.0;
        h_i[2][a2] = -2.0 * scale;
        h_i[3][w3] = 0.0;
        h_i[3][a3] = -2.0 * scale;

        let mut j_ij = vec![0.0_f32; seq_len * k * 400];
        // Set J_{2->3}[a2, a3] = +4.0 * scale and J_{3->2}[a3, a2] = +4.0 * scale (other WT-touching entries 0)
        // so single-mutant cond_logits at WT are unaffected and ΔJ(2,3) == +4.0 * scale identically!
        j_ij[(2 * k) * 400 + a2 * 20 + a3] = 4.0 * scale;
        j_ij[(3 * k) * 400 + a3 * 20 + a2] = 4.0 * scale;

        Pvvep07TowerOutput {
            seq_len,
            k_neighbors: k,
            h_i,
            j_ij,
            indel_hmm_logits: vec![[0.0_f32; 4]; seq_len],
            ins_aa_logits: vec![[0.0_f32; 20]; seq_len],
            graph: DualGraphTensors {
                seq_len,
                k_neighbors: k,
                nbr_idx: nbr_idx.clone(),
                edge_mask: edge_mask.clone(),
                has_3d_edge: has_3d_edge.clone(),
                rev_edge_slot: rev_edge_slot.clone(),
                apc_mi_val: vec![0.0_f32; seq_len * k],
            },
            hopfield: None,
        }
    };

    let mut fix = SyntheticV5Fixture::new(seq_len, 0);
    fix.wt_aa = wt.clone();
    // Keep non-zero Phys-ddG and prod_gemme on sites 2 and 3 for OTHER amino acids so both sites
    // actively blend with `alpha_phys = 0.25` and `alpha_gemme = 0.55`, while setting exact 0.0
    // analytical delta at `(2, m2)` and `(3, m3)` so true Potts state-function ΔE == 0.0 is isolated!
    for i in 0..seq_len {
        for a in 0..20 {
            let v_phys = if a == usize::from(wt[i]) || (i == 2 && a == a2) || (i == 3 && a == a3) {
                0.0_f32
            } else {
                -0.4 * (((i * 3 + a) % 7) as f32 + 1.0)
            };
            fix.phys_ddg_f16[i * 20 + a] = f32_to_f16_bits(v_phys);
            fix.prod_gemme_delta_e[i][a] =
                if a == usize::from(wt[i]) || (i == 2 && a == a2) || (i == 3 && a == a3) {
                    0.0_f32
                } else {
                    -0.6 * (((i * 5 + a) % 9) as f32 + 1.0)
                };
        }
    }
    // Equal conservation at sites 2 and 3 so alpha_3d[2] == alpha_3d[3] and beta_evo[2] == beta_evo[3].
    for sh_vec in &mut fix.shells {
        let row2 = sh_vec[2 * 20..3 * 20].to_vec();
        sh_vec[3 * 20..4 * 20].copy_from_slice(&row2);
    }

    let fusion_cfg = Pvvep07FusionConfig {
        fusion_phys_ddg_alpha: 0.25,
        fusion_gemme_alpha_max: 0.55,
        fusion_gemme_neff_mid: 16.0,
        fusion_gemme_gap_power: 0.0,
        ..Pvvep07FusionConfig::default()
    };
    let inp = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused = fuse_pvvep07_towers(
        Some(make_compensatory_tower(1.0)),
        Some(make_compensatory_tower(1.5)),
        &wt,
        &inp,
        fusion_cfg,
    )
    .expect("fused");

    assert!((fused.pillar_3d_nn_scale[2] - fused.pillar_3d_nn_scale[3]).abs() < 1e-6);
    assert!((fused.pillar_evo_nn_scale[2] - fused.pillar_evo_nn_scale[3]).abs() < 1e-6);
    assert!(fused.pillar_3d_nn_scale[2] < 0.95 && fused.pillar_evo_nn_scale[2] < 0.95);

    let comp_muts = [(2usize, m2), (3usize, m3)];
    let fused_mm = score_pvvep07_multi_mutant(&fused, &wt, &comp_muts);
    let decomp = fused.score_substitutions_decomposed(&wt, &comp_muts);

    assert!(
        fused_mm.abs() <= 1e-5,
        "compensatory double mutant (true Potts ΔE=0) must evaluate to 0.0 fused, got {fused_mm}"
    );
    assert!(
        decomp.delta_e_total_bits.abs() <= 1e-5,
        "compensatory double mutant must evaluate to 0.0 bits decomposed, got {}",
        decomp.delta_e_total_bits
    );
    assert!(
        decomp.evo_total_bits.expect("evo").abs() <= 1e-5,
        "compensatory double mutant must evaluate to 0.0 evo_total_bits, got {:?}",
        decomp.evo_total_bits
    );
    assert!(
        decomp.struct3d_total_nats.expect("s3d").abs() <= 1e-5,
        "compensatory double mutant must evaluate to 0.0 struct3d_total_nats, got {:?}",
        decomp.struct3d_total_nats
    );

    // Non-compensatory 3-mutant parity: decomposed.delta_e_total_bits == multi_mutant * scale_bits() <= 1e-5.
    let m6 = (wt[6] + 4) % 20;
    let triple = [(2usize, m2), (3usize, m3), (6usize, m6)];
    let mm_triple = score_pvvep07_multi_mutant(&fused, &wt, &triple);
    let decomp_triple = fused.score_substitutions_decomposed(&wt, &triple);
    assert!(
        (decomp_triple.delta_e_total_bits - mm_triple * fused.scale_bits()).abs() <= 1e-5,
        "triple mutant decomposed ({}) != multi_mutant * scale_bits ({})",
        decomp_triple.delta_e_total_bits,
        mm_triple * fused.scale_bits()
    );
}

#[test]
fn inv_w1_header_reserved_1_fail_closed_all_140_tail_bytes() {
    let base = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec::default());
    assert!(
        validate_pvvep07_bytes(base.as_bytes()).is_ok(),
        "all-zero reserved header tail [372..512) must pass"
    );

    // Every single reserved byte offset in [372..512) must fail closed even with a valid recomputed header CRC.
    for off in 372..PVVEP07_HEADER_BYTES {
        let mut raw = base.as_bytes().to_vec();
        raw[off] = 0x01;
        let hcrc = compute_pvvep07_header_crc32c(&raw[..PVVEP07_HEADER_BYTES]);
        raw[68..72].copy_from_slice(&hcrc.to_le_bytes());
        let aligned = AlignedPvvepBuf::from_slice(&raw);
        assert!(
            matches!(
                validate_pvvep07_bytes(aligned.as_bytes()),
                Err(PvvepError::NonZeroReservedBytes)
            ),
            "reserved header byte at offset {off} must fail closed with NonZeroReservedBytes"
        );
    }

    // Verify fusion_indel_phys3d_alpha at [360..364) round-trips valid [0.0, 2.0] and rejects invalid values.
    let valid_alpha = patch_v5_header_u32(&base, 360, 0.75_f32.to_bits());
    let parsed_valid = validate_pvvep07_bytes(valid_alpha.as_bytes()).expect("0.75 must pass");
    assert_eq!(
        parsed_valid.config().fusion.fusion_indel_phys3d_alpha,
        0.75_f32
    );

    for bad_alpha in [-0.01_f32, 2.01_f32, f32::NAN, f32::INFINITY] {
        let bad_buf = patch_v5_header_u32(&base, 360, bad_alpha.to_bits());
        assert!(
            validate_pvvep07_bytes(bad_buf.as_bytes()).is_err(),
            "fusion_indel_phys3d_alpha={bad_alpha} must fail closed"
        );
    }

    // Verify s3d_potts_temp [364..368) and evo_potts_temp [368..372): legacy 0.0 -> 1.0, valid (0, 10] round-trip, invalid fail-closed.
    let legacy_zero = patch_v5_header_u32(
        &patch_v5_header_u32(&base, 364, 0.0_f32.to_bits()),
        368,
        0.0_f32.to_bits(),
    );
    let parsed_legacy =
        validate_pvvep07_bytes(legacy_zero.as_bytes()).expect("legacy 0.0 temps must map to 1.0");
    assert_eq!(parsed_legacy.config().fusion.s3d_potts_temp, 1.0_f32);
    assert_eq!(parsed_legacy.config().fusion.evo_potts_temp, 1.0_f32);

    let custom_temps = patch_v5_header_u32(
        &patch_v5_header_u32(&base, 364, 1.314_f32.to_bits()),
        368,
        2.255_f32.to_bits(),
    );
    let parsed_temps =
        validate_pvvep07_bytes(custom_temps.as_bytes()).expect("valid temps must pass");
    assert_eq!(parsed_temps.config().fusion.s3d_potts_temp, 1.314_f32);
    assert_eq!(parsed_temps.config().fusion.evo_potts_temp, 2.255_f32);

    for off in [364usize, 368usize] {
        for bad_t in [-0.5_f32, 10.5_f32, f32::NAN, f32::INFINITY] {
            let bad_buf = patch_v5_header_u32(&base, off, bad_t.to_bits());
            assert!(
                validate_pvvep07_bytes(bad_buf.as_bytes()).is_err(),
                "potts_temp={bad_t} at offset {off} must fail closed"
            );
        }
    }

    // Also verify evo_reserved_f32 [288..292) fails closed when non-zero (including -0.0f32!).
    assert!(matches!(
        validate_pvvep07_bytes(patch_v5_header_u32(&base, 288, (-0.0_f32).to_bits()).as_bytes()),
        Err(PvvepError::NonZeroReservedBytes)
    ));
}

#[test]
fn inv_v70_simplex_mdi_conservation_and_no_positive_insertion_reward() {
    use super::indel_scoring::IndelTransitionSimplex;

    let cases: [[f32; 4]; 7] = [
        [0.0, 0.0, 0.0, 0.0],
        [-2.5, 0.8, -3.1, -0.4],
        // Legacy PVVEP06 counterexample: high deletion open (p_MD > 0.7) + moderate insertion open
        // where old `log(p_MI) - log(1 - p_MD)` spuriously turned positive!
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
        assert!(
            (sum_m - 1.0).abs() < 1e-14,
            "3-way M simplex sum={sum_m} != 1.0 for {raw:?}"
        );
        assert!(
            (sum_d - 1.0).abs() < 1e-14,
            "D simplex sum={sum_d} != 1.0 for {raw:?}"
        );
        assert!(
            (sum_i - 1.0).abs() < 1e-14,
            "I simplex sum={sum_i} != 1.0 for {raw:?}"
        );
        if sx.log_p_mi < sx.log_p_mm {
            for ins_len in 1..=5 {
                let lo = sx.ins_span_log_odds(ins_len);
                assert!(
                    lo < 0.0,
                    "ins_span_log_odds({ins_len})={lo} must be strictly negative when p_MI < p_MM ({raw:?})"
                );
            }
        }
    }
}

#[test]
fn inv_v70_unit_homogeneity_and_zero_c_junc_on_insertions() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;
    use super::types::IndelRegisterPolicy;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        indel_reg_half_win: 0,
        seed: 7001,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid s3d buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let mut scratch = Pvvep07Scratch::new();
    let mut inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let mut fused = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("s3d fused");
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };

    // 1. Single-tower sigma cancellation: scaling sigma_3d by 3.0 scales z-score by 1/3, so
    //    `score * sigma_cal_ref_nats()` is invariant to sigma_3d!
    let mut fused_3x = fused.clone();
    fused_3x.sigma_3d = fused.sigma_3d.map(|s| s * 3.0);
    let del_1x_nats = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (5, 8), b"")
        * fused.sigma_cal_ref_nats();
    let del_3x_nats = score_pvvep07_indel_edit_span_unified_mdi(&fused_3x, &fix.wt_aa, (5, 8), b"")
        * fused_3x.sigma_cal_ref_nats();
    assert!(
        (del_1x_nats - del_3x_nats).abs() < 1e-10,
        "single-tower deletion nat recovery must cancel sigma_t: {del_1x_nats} vs {del_3x_nats}"
    );
    let ins_1x_nats = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (7, 7), b"GK")
        * fused.sigma_cal_ref_nats();
    let ins_3x_nats =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_3x, &fix.wt_aa, (7, 7), b"GK")
            * fused_3x.sigma_cal_ref_nats();
    assert!(
        (ins_1x_nats - ins_3x_nats).abs() < 1e-10,
        "single-tower insertion nat recovery must cancel sigma_t: {ins_1x_nats} vs {ins_3x_nats}"
    );

    // 2. Zero `- c_junc` invariance: perturbing flanking WT conditional logits leaves pure
    //    UnifiedMdi insertion scores bit-identical!
    let mut perturbed = fused.clone();
    if let Some(cond) = perturbed.struct3d_cond_logits.as_mut() {
        cond[6][usize::from(fix.wt_aa[6])] += 12.5;
        cond[7][usize::from(fix.wt_aa[7])] -= 9.25;
    }
    let ins_base = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (7, 7), b"GK");
    let ins_pert = score_pvvep07_indel_edit_span_unified_mdi(&perturbed, &fix.wt_aa, (7, 7), b"GK");
    assert_eq!(
        ins_base.to_bits(),
        ins_pert.to_bits(),
        "pure UnifiedMdi insertions must not subtract flanking WT margin (- c_junc)"
    );

    // 3. Dual-tower true-nat symmetry (`INV-V71-TRUE-NAT-1`): calibrated HMM transitions and
    //    emissions divide by shared `sigma_cal_ref` so swapping asymmetric `(sigma_3d, sigma_evo)`
    //    leaves `score * sigma_cal_ref_nats()` bit-invariant on insertions AND deletions!
    let mut dual_a = fused.clone();
    dual_a.evo = dual_a.struct3d.clone();
    dual_a.evo_cond_logits = dual_a.struct3d_cond_logits.clone();
    dual_a.alpha_3d = vec![0.5_f32; dual_a.seq_len];
    dual_a.beta_evo = vec![0.5_f32; dual_a.seq_len];
    dual_a.sigma_3d = Some(1.2_f32);
    dual_a.sigma_evo = Some(3.6_f32);
    let mut dual_b = dual_a.clone();
    dual_b.sigma_3d = Some(3.6_f32);
    dual_b.sigma_evo = Some(1.2_f32);
    let ins_a_nats = score_pvvep07_indel_edit_span_unified_mdi(&dual_a, &fix.wt_aa, (7, 7), b"GK")
        * dual_a.sigma_cal_ref_nats();
    let ins_b_nats = score_pvvep07_indel_edit_span_unified_mdi(&dual_b, &fix.wt_aa, (7, 7), b"GK")
        * dual_b.sigma_cal_ref_nats();
    assert!(
        (ins_a_nats - ins_b_nats).abs() < 1e-12,
        "dual-tower insertion true-nat score must be invariant to asymmetric sigma_3d/sigma_evo swap: {ins_a_nats} vs {ins_b_nats}"
    );
    assert!(
        (ins_a_nats - ins_1x_nats).abs() < 1e-12,
        "equal-weight dual identical towers must match single-tower true nats: {ins_a_nats} vs {ins_1x_nats}"
    );
}

#[test]
fn inv_v70_3d_hbond_indel_head_residual_and_fail_closed_validation() {
    let buf_zero = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [0.0, 0.0],
        seed: 7002,
        ..SyntheticPvvep07Spec::default()
    });
    let buf_pos = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [1.5, 2.25],
        seed: 7002,
        ..SyntheticPvvep07Spec::default()
    });
    let v_zero = Pvvep07WeightsView::from_bytes(buf_zero.as_bytes()).expect("valid zero hb");
    let v_pos = Pvvep07WeightsView::from_bytes(buf_pos.as_bytes()).expect("valid pos hb");

    let mut fix = SyntheticV5Fixture::new(24, 0);
    // Site 3: buried H-bonded helix interior (cv=0.8, hb_don=0.6, hb_acc=0.4 -> hb_cv=0.4)
    fix.closure_3d_f16[3 * 5 + 2] = f32_to_f16_bits(0.8);
    fix.closure_3d_f16[3 * 5 + 3] = f32_to_f16_bits(0.6);
    fix.closure_3d_f16[3 * 5 + 4] = f32_to_f16_bits(0.4);
    // Site 4: exposed loop (cv=0.0, hb_don=0.0, hb_acc=0.0 -> hb_cv=0.0)
    fix.closure_3d_f16[4 * 5 + 2] = f32_to_f16_bits(0.0);
    fix.closure_3d_f16[4 * 5 + 3] = f32_to_f16_bits(0.0);
    fix.closure_3d_f16[4 * 5 + 4] = f32_to_f16_bits(0.0);
    // Site 5: unmodeled residue -> hb_cv=0.0 even if closure bits are non-zero
    fix.cmask[5] = false;
    fix.closure_3d_f16[5 * 5 + 2] = f32_to_f16_bits(1.0);
    fix.closure_3d_f16[5 * 5 + 3] = f32_to_f16_bits(1.0);
    fix.closure_3d_f16[5 * 5 + 4] = f32_to_f16_bits(1.0);

    let inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    let mut scratch = Pvvep07Scratch::new();
    let out_zero = run_pvvep07_struct3d_forward(&v_zero, &inp, &mut scratch).expect("s3d zero");
    let out_pos = run_pvvep07_struct3d_forward(&v_pos, &inp, &mut scratch).expect("s3d pos");

    let expected_hb_cv = f32::midpoint(
        f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 3]),
        f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 4]),
    ) * f16_bits_to_f32(fix.closure_3d_f16[3 * 5 + 2]);
    let dz_md = out_zero.indel_hmm_logits[3][0] - out_pos.indel_hmm_logits[3][0];
    let dz_mi = out_zero.indel_hmm_logits[3][2] - out_pos.indel_hmm_logits[3][2];
    assert!(
        (dz_md - 1.5 * expected_hb_cv).abs() < 1e-5,
        "z_MD shift={dz_md} != 1.5 * {expected_hb_cv}"
    );
    assert!(
        (dz_mi - 2.25 * expected_hb_cv).abs() < 1e-5,
        "z_MI shift={dz_mi} != 2.25 * {expected_hb_cv}"
    );
    // D->D and I->I channels remain bit-identical
    assert_eq!(
        out_zero.indel_hmm_logits[3][1].to_bits(),
        out_pos.indel_hmm_logits[3][1].to_bits()
    );
    assert_eq!(
        out_zero.indel_hmm_logits[3][3].to_bits(),
        out_pos.indel_hmm_logits[3][3].to_bits()
    );
    // Exposed loop (site 4) & unmodeled site (site 5) remain exact 0 shift
    assert_eq!(out_zero.indel_hmm_logits[4], out_pos.indel_hmm_logits[4]);
    assert_eq!(out_zero.indel_hmm_logits[5], out_pos.indel_hmm_logits[5]);

    // Negative `s3d_indel_hb_weights` must fail closed at validate_pvvep07_bytes!
    let bad_neg = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 0,
        s3d_indel_hb_weights: [-0.25, 0.5],
        seed: 7002,
        ..SyntheticPvvep07Spec::default()
    });
    assert!(matches!(
        validate_pvvep07_bytes(bad_neg.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}

#[test]
fn pvvep07_option_1a_byte_strides() {
    use super::types::{
        PVVEP07_DEFAULT_J_LOW_RANK, PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
        PVVEP07_EVO_DEFAULT_NUM_LAYERS, compute_pvvep07_evo_edge_in_dim,
    };

    assert_eq!(PVVEP07_EVO_DEFAULT_NUM_LAYERS, 4);
    assert_eq!(PVVEP07_EVO_DEFAULT_K_NEIGHBORS, 24);
    assert_eq!(PVVEP07_DEFAULT_J_LOW_RANK, 16);
    assert_eq!(compute_pvvep07_evo_edge_in_dim(32), 75);

    // Exact 64B-aligned PVVEP07 Option 1A byte strides (matching Python test_evo_v5.py bit-for-bit!)
    for (arm_b, exp_evo_stride) in [(false, 8_716_992usize), (true, 8_717_824usize)] {
        let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
            num_members_3d: 1,
            num_members_evo: 1,
            hidden_dim: 128,
            s3d_num_layers: 4,
            evo_num_layers: 4,
            k_neighbors: 24,
            evo_j_low_rank: 16,
            evo_hopfield_rank: 8,
            evo_use_gauss_dca_skip: arm_b,
            seed: 7070 + u64::from(arm_b),
            ..SyntheticPvvep07Spec::default()
        });
        let proof = validate_pvvep07_bytes(buf.as_bytes()).expect("valid Option 1A PVVEP07");
        let cfg = proof.config();
        let s3d = cfg.struct3d.expect("s3d");
        let evo = cfg.evo.expect("evo");
        assert_eq!(s3d.member_stride_bytes, 8_904_896);
        assert_eq!(evo.member_stride_bytes, exp_evo_stride);
        assert_eq!(evo.edge_in_dim, 75);
        assert_eq!(evo.j_low_rank.get(), 16);
        assert_eq!(
            buf.as_bytes().len(),
            PVVEP07_HEADER_BYTES + 8_904_896 + exp_evo_stride
        );
    }
}

#[test]
fn pvvep07_4d_gauss_dca_edge_invariants_and_arm_a_sensitivity() {
    use super::kernel_v2::compute_gauss_dca_j_edge_stats;

    // 4D WT-free GaussDCA edge scalar mathematical invariants:
    // AA-permutation invariance, transpose invariance, zero-block no-NaN.
    let mut j_mat = [0.0_f32; 400];
    for a in 0..20usize {
        for b in 0..20usize {
            let x = (((a * 31 + b * 17) % 29) as f32) * 0.08 - 1.12;
            j_mat[a * 20 + b] = x;
        }
    }
    let st = compute_gauss_dca_j_edge_stats(&j_mat);
    assert_eq!(st[0], 1.0_f32);
    assert!(st[1] > 0.0_f32 && st[1] <= 4.0_f32);
    assert!(st[2] > 0.0_f32 && st[2] <= 1.0_f32);
    assert!(st[3] > 0.0_f32 && st[3] <= 1.0_f32);

    // Transpose invariance: f(J^T) == f(J)
    let mut j_t = [0.0_f32; 400];
    for a in 0..20usize {
        for b in 0..20usize {
            j_t[b * 20 + a] = j_mat[a * 20 + b];
        }
    }
    let st_t = compute_gauss_dca_j_edge_stats(&j_t);
    for c in 0..4 {
        assert!((st[c] - st_t[c]).abs() < 1e-6, "transpose mismatch ch {c}");
    }

    // AA-permutation invariance (strictly WT-free!)
    let perm_r: [usize; 20] = [
        19, 3, 12, 0, 17, 7, 1, 14, 9, 5, 18, 2, 11, 6, 15, 4, 16, 8, 13, 10,
    ];
    let perm_c: [usize; 20] = [
        7, 15, 2, 18, 9, 0, 13, 6, 11, 4, 19, 8, 1, 16, 5, 12, 3, 17, 10, 14,
    ];
    let mut j_perm = [0.0_f32; 400];
    for a in 0..20usize {
        for b in 0..20usize {
            j_perm[a * 20 + b] = j_mat[perm_r[a] * 20 + perm_c[b]];
        }
    }
    let st_p = compute_gauss_dca_j_edge_stats(&j_perm);
    for c in 0..4 {
        assert!((st[c] - st_p[c]).abs() < 1e-6, "AA-perm mismatch ch {c}");
    }

    // Zero block -> exact [1.0, 0.0, 0.0, 0.0] with zero 0/0 NaN
    assert_eq!(
        compute_gauss_dca_j_edge_stats(&[0.0_f32; 400]),
        [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]
    );

    // Arm A (evo_use_gauss_dca_skip = false) STILL consumes 4D GaussDCA edge coupling blocks!
    let buf_arm_a = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        hidden_dim: 32,
        evo_num_layers: 2,
        k_neighbors: 16,
        evo_j_low_rank: 16,
        evo_hopfield_rank: 8,
        evo_use_gauss_dca_skip: false,
        seed: 7077,
        ..SyntheticPvvep07Spec::default()
    });
    let view_a = Pvvep07WeightsView::from_bytes(buf_arm_a.as_bytes()).expect("Arm A view");
    let fix = SyntheticV5Fixture::new(24, 0);
    let inp_with_j = fix.as_input(PvvepStructureModality::None, false, true, true);
    let mut inp_no_j = fix.as_input(PvvepStructureModality::None, false, true, true);
    if let Some(ref mut msa) = inp_no_j.evo_msa {
        msa.gauss_dca_j_pairs = None;
    }
    let mut scratch = Pvvep07Scratch::new();
    let out_with_j =
        run_pvvep07_evo_forward(&view_a, &inp_with_j, None, &mut scratch).expect("Arm A with J");
    let out_no_j =
        run_pvvep07_evo_forward(&view_a, &inp_no_j, None, &mut scratch).expect("Arm A no J");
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
    assert!(
        max_diff_h > 0.0_f32 && max_diff_j > 1.0e-6_f32,
        "Arm A EvoTowerV5 must respond to 4D GaussDCA J edge stats (max_diff_h={max_diff_h}, max_diff_j={max_diff_j})"
    );
    let out_with_j_2 =
        run_pvvep07_evo_forward(&view_a, &inp_with_j, None, &mut scratch).expect("Arm A repeat");
    assert_eq!(out_with_j.h_i, out_with_j_2.h_i);
    assert_eq!(out_with_j.j_ij, out_with_j_2.j_ij);
}

fn build_helix_loop_3d_sites(
    len: usize,
    helix_end: usize,
) -> Vec<crate::epistasis::Indel3dAtomSite> {
    use crate::epistasis::{
        Indel3dAtomSite, IndelSsClass, OptionalUnitQ8, SiteFusionReliability, SiteMembraneContext,
        SiteStructuralConfidence,
    };
    (0..len)
        .map(|i| {
            let is_helix = i < helix_end;
            let x = if is_helix {
                (i as f32) * 3.8
            } else {
                30.0 + ((i - helix_end) as f32) * 1.8
            };
            Indel3dAtomSite {
                ca_xyz: [x, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability {
                    hse_up: if is_helix { 16 } else { 0 },
                    confidence: SiteStructuralConfidence::ExperimentalOrdered,
                    membrane: SiteMembraneContext::SOLUBLE,
                    circular_variance: OptionalUnitQ8::NONE,
                    patch_conservation: OptionalUnitQ8::NONE,
                },
                ss_class: if is_helix {
                    IndelSsClass::HelixInterior
                } else {
                    IndelSsClass::CoilLoop
                },
                struct3d_info_unit: OptionalUnitQ8::NONE,
            }
        })
        .collect()
}

fn ref_tower_mm_raw(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    weights: &[f32],
    wt_aa: &[u8],
    active: &[(usize, u8)],
) -> f64 {
    if active.len() < 2 {
        return 0.0;
    }
    let k = tower.k_neighbors;
    let mut j_epi = 0.0_f64;
    for &(p, ap) in active {
        let wp = usize::from(wt_aa[p]);
        let w_p = f64::from(weights[p]);
        for s in 0..k {
            if !tower.graph.edge_mask[p * k + s] {
                continue;
            }
            let q = tower.graph.nbr_idx[p * k + s] as usize;
            if q == p {
                continue;
            }
            if let Some(&(_, aq)) = active.iter().find(|&&(pos, _)| pos == q) {
                let wq = usize::from(wt_aa[q]);
                let w_pq = f64::midpoint(w_p, f64::from(weights[q]));
                let jb = (p * k + s) * 400;
                j_epi += w_pq
                    * (f64::from(tower.j_ij[jb + usize::from(ap) * 20 + usize::from(aq)])
                        - f64::from(tower.j_ij[jb + usize::from(ap) * 20 + wq])
                        - f64::from(tower.j_ij[jb + wp * 20 + usize::from(aq)])
                        + f64::from(tower.j_ij[jb + wp * 20 + wq]));
            }
        }
    }
    let mut raw = 0.5 * j_epi;
    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        for a_i in 0..active.len() {
            let (p, ap) = active[a_i];
            let wp = usize::from(wt_aa[p]);
            for &(q, aq) in &active[a_i + 1..] {
                let wq = usize::from(wt_aa[q]);
                let w_pq = f64::midpoint(f64::from(weights[p]), f64::from(weights[q]));
                let mut dot = 0.0_f64;
                for m in 0..r {
                    let dwp = f64::from(hop.w[(p * 20 + usize::from(ap)) * r + m])
                        - f64::from(hop.w[(p * 20 + wp) * r + m]);
                    let dwq = f64::from(hop.w[(q * 20 + usize::from(aq)) * r + m])
                        - f64::from(hop.w[(q * 20 + wq) * r + m]);
                    dot += f64::from(hop.gamma_eff[m]) * dwp * dwq;
                }
                raw += w_pq * dot;
            }
        }
    }
    raw
}

fn ref_tower_md_raw(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    weights: &[f32],
    wt_aa: &[u8],
    ds: usize,
    de: usize,
    active: &[(usize, u8)],
) -> f64 {
    let k = tower.k_neighbors;
    let mut raw = 0.0_f64;
    for &(p, ap) in active {
        let wp = usize::from(wt_aa[p]);
        let w_p = f64::from(weights[p]);
        for s in 0..k {
            if !tower.graph.edge_mask[p * k + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[p * k + s] as usize;
            if (ds..de).contains(&j) {
                let wj = usize::from(wt_aa[j]);
                if wj < NUM_AA_CHANNELS {
                    let jb = (p * k + s) * 400;
                    raw += w_p
                        * (f64::from(tower.j_ij[jb + usize::from(ap) * 20 + wj])
                            - f64::from(tower.j_ij[jb + wp * 20 + wj]));
                }
            }
        }
        if let Some(hop) = &tower.hopfield {
            let r = hop.rank;
            for j in ds..de {
                let wj = usize::from(wt_aa[j]);
                if wj >= NUM_AA_CHANNELS {
                    continue;
                }
                let mut dot = 0.0_f64;
                for m in 0..r {
                    let dwp = f64::from(hop.w[(p * 20 + usize::from(ap)) * r + m])
                        - f64::from(hop.w[(p * 20 + wp) * r + m]);
                    dot +=
                        f64::from(hop.gamma_eff[m]) * dwp * f64::from(hop.w[(j * 20 + wj) * r + m]);
                }
                raw += w_p * dot;
            }
        }
    }
    raw
}

fn ref_tower_coupled_subs_nats(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    cond: &[[f32; NUM_AA_CHANNELS]],
    weights: &[f32],
    potts_temp: f64,
    wt_aa: &[u8],
    del_span: Option<(usize, usize)>,
    subs: &[(usize, u8)],
) -> f64 {
    let mut raw = 0.0_f64;
    let mut active: Vec<(usize, u8)> = Vec::new();
    for &(pos, alt_u8) in subs {
        let wt_u8 = wt_aa[pos];
        if usize::from(alt_u8) >= NUM_AA_CHANNELS
            || usize::from(wt_u8) >= NUM_AA_CHANNELS
            || alt_u8 == wt_u8
        {
            continue;
        }
        let w = f64::from(weights[pos]);
        if w == 0.0 {
            continue;
        }
        active.push((pos, alt_u8));
        raw += w
            * (f64::from(cond[pos][usize::from(alt_u8)])
                - f64::from(cond[pos][usize::from(wt_u8)]));
    }
    raw += ref_tower_mm_raw(tower, weights, wt_aa, &active);
    if let Some((ds, de)) = del_span {
        raw -= ref_tower_md_raw(tower, weights, wt_aa, ds, de, &active);
    }
    raw / potts_temp
}

fn ref_fused_coupled_subs_nats(
    fused: &Pvvep07FusedOutput,
    wt_aa: &[u8],
    del_span: Option<(usize, usize)>,
    subs: &[(usize, u8)],
) -> f64 {
    let mut total = 0.0_f64;
    if let (Some(t), Some(_)) = (&fused.struct3d, fused.sigma_3d) {
        let cond = fused.struct3d_cond_logits.as_deref().expect("s3d cond");
        total += ref_tower_coupled_subs_nats(
            t,
            cond,
            &fused.alpha_3d,
            f64::from(fused.s3d_potts_temp),
            wt_aa,
            del_span,
            subs,
        );
    }
    if let (Some(t), Some(_)) = (&fused.evo, fused.sigma_evo) {
        let cond = fused.evo_cond_logits.as_deref().expect("evo cond");
        total += ref_tower_coupled_subs_nats(
            t,
            cond,
            &fused.beta_evo,
            f64::from(fused.evo_potts_temp),
            wt_aa,
            del_span,
            subs,
        );
    }
    total
}

fn ref_del_shift_sub_cost_nats(
    fused: &Pvvep07FusedOutput,
    wt_aa: &[u8],
    ds0: usize,
    de0: usize,
    delta: isize,
) -> f64 {
    let ds = ds0.checked_add_signed(delta).expect("ds");
    let de = de0.checked_add_signed(delta).expect("de");
    let mut subs = Vec::new();
    if delta > 0 {
        for t in 0..delta.cast_unsigned() {
            let pos = ds0 + t;
            let alt = wt_aa[de0 + t];
            if alt != wt_aa[pos] {
                subs.push((pos, alt));
            }
        }
    } else if delta < 0 {
        let k_sh = (-delta).cast_unsigned();
        for t in 0..k_sh {
            let pos = de0 - k_sh + t;
            let alt = wt_aa[ds0 - k_sh + t];
            if alt != wt_aa[pos] {
                subs.push((pos, alt));
            }
        }
    }
    ref_fused_coupled_subs_nats(fused, wt_aa, Some((ds, de)), &subs)
}

fn ref_ins_shift_sub_cost_nats(
    fused: &Pvvep07FusedOutput,
    wt_aa: &[u8],
    mut_aa: &[u8],
    ds0: usize,
    ins_len: usize,
    delta: isize,
) -> f64 {
    let mut subs = Vec::new();
    if delta > 0 {
        for t in 0..delta.cast_unsigned() {
            let pos = ds0 + t;
            let alt = mut_aa[ds0 + t];
            if alt != wt_aa[pos] {
                subs.push((pos, alt));
            }
        }
    } else if delta < 0 {
        let k = (-delta).cast_unsigned();
        for t in 0..k {
            let pos = ds0 - k + t;
            let alt = mut_aa[ds0 - k + ins_len + t];
            if alt != wt_aa[pos] {
                subs.push((pos, alt));
            }
        }
    }
    ref_fused_coupled_subs_nats(fused, wt_aa, None, &subs)
}

fn ref_delins_6_8_g_boltz_phys3d(
    fused: &Pvvep07FusedOutput,
    fused_hw0: &Pvvep07FusedOutput,
    wt_aa: &[u8],
    wt_residues: &[crate::types::Residue],
    bundle: &crate::epistasis::Indel3dBundle<'_>,
) -> f64 {
    use super::indel_scoring::{RegisterShiftWindow, score_pvvep07_indel_edit_span_unified_mdi};
    use crate::epistasis::score_pure_3d_indel_phys_nats;
    use crate::types::Residue;

    let window = RegisterShiftWindow::from_policy_physical_nats(fused.indel_reg_policy);
    let sig_cal = fused.sigma_cal_ref_nats();
    let g_u8 = Residue::G.as_u8();
    let mut_at = |idx: usize| -> u8 {
        match idx.cmp(&6) {
            std::cmp::Ordering::Less => wt_aa[idx],
            std::cmp::Ordering::Equal => g_u8,
            std::cmp::Ordering::Greater => wt_aa[idx + 1],
        }
    };
    let cands: Vec<f64> = (4usize..=9usize)
        .map(|p| {
            let mut subs: Vec<(usize, u8)> = (p.min(6)..p)
                .filter_map(|pos| (mut_at(pos) != wt_aa[pos]).then_some((pos, mut_at(pos))))
                .collect();
            for (pos, &wt_p) in wt_aa.iter().enumerate().take((p + 1).max(8)).skip(p + 1) {
                let alt = mut_at(pos - 1);
                if alt != wt_p {
                    subs.push((pos, alt));
                }
            }
            score_pvvep07_indel_edit_span_unified_mdi(fused_hw0, wt_aa, (p, p + 1), b"") * sig_cal
                + ref_fused_coupled_subs_nats(fused, wt_aa, Some((p, p + 1)), &subs)
                + f64::from(fused.fusion_indel_phys3d_alpha)
                    * score_pure_3d_indel_phys_nats(
                        wt_residues,
                        (p, p + 1),
                        &[],
                        bundle,
                        &fused.alpha_3d,
                    )
        })
        .collect();
    window.marginalize_f64(&cands) / sig_cal
}

#[test]
fn inv_v72_phys3d_inside_unified_mdi_boltzmann_register_shift() {
    use super::indel_scoring::{
        RegisterShiftWindow, score_pvvep07_indel_edit_span_unified_mdi,
        score_pvvep07_indel_edit_span_unified_mdi_with_3d,
    };
    use crate::epistasis::{Indel3dBundle, score_pure_3d_indel_phys_nats};
    use crate::types::Residue;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 7272,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v72 buf");
    let mut fix = SyntheticV5Fixture::new(20, 0);
    // Boundary repeat `AA` across sites 7 (HelixInterior) and 8 (CoilLoop).
    fix.wt_aa[7] = Residue::A.as_u8();
    fix.wt_aa[8] = Residue::A.as_u8();
    let wt_residues: Vec<Residue> = fix
        .wt_aa
        .iter()
        .map(|&idx| Residue::from_u8(idx).unwrap_or(Residue::X))
        .collect();

    let inp = fix.as_input(PvvepStructureModality::AlphaFold, true, true, true);
    let mut scratch = Pvvep07Scratch::new();
    let mut fused = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("infer dual");
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 2,
        beta: 0.5,
    };

    let sites = build_helix_loop_3d_sites(20, 8);
    let wt_to_atom: Vec<Option<usize>> = (0..20usize).map(Some).collect();
    let bundle = Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let p3d = Some((wt_residues.as_slice(), &bundle));
    let umdi = score_pvvep07_indel_edit_span_unified_mdi;
    let umdi3d = score_pvvep07_indel_edit_span_unified_mdi_with_3d;

    // 1. Substitutions, `phys3d = None`, and `alpha = 0.0` are strictly bit-identical.
    assert_eq!(
        umdi(&fused, &fix.wt_aa, (5, 6), b"P").to_bits(),
        umdi3d(&fused, &fix.wt_aa, (5, 6), b"P", p3d).to_bits()
    );
    assert_eq!(
        umdi(&fused, &fix.wt_aa, (7, 8), b"").to_bits(),
        umdi3d(&fused, &fix.wt_aa, (7, 8), b"", None).to_bits()
    );
    let mut fused_alpha0 = fused.clone();
    fused_alpha0.fusion_indel_phys3d_alpha = 0.0;
    assert_eq!(
        umdi(&fused_alpha0, &fix.wt_aa, (7, 8), b"").to_bits(),
        umdi3d(&fused_alpha0, &fix.wt_aa, (7, 8), b"", p3d).to_bits()
    );

    // 2. `half_window = 0` matches exact unshifted `neural + alpha * phys3d / sigma_cal_ref`.
    let mut fused_hw0 = fused.clone();
    fused_hw0.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let scale = f64::from(fused_hw0.fusion_indel_phys3d_alpha) / fused_hw0.sigma_cal_ref_nats();
    let p3d_at = |sp, ins: &[Residue]| {
        scale * score_pure_3d_indel_phys_nats(&wt_residues, sp, ins, &bundle, &fused.alpha_3d)
    };
    assert!(
        (umdi3d(&fused_hw0, &fix.wt_aa, (7, 8), b"", p3d)
            - (umdi(&fused_hw0, &fix.wt_aa, (7, 8), b"") + p3d_at((7, 8), &[])))
        .abs()
            < 1e-12
    );

    // 3. Exact identity with manual physical-nat Boltzmann LogMeanExp (`beta = 1.0 nat^-1`)
    //    over `delta in -2..=2`, divided once by `sigma_cal_ref_nats`, + boundary relief.
    let window = RegisterShiftWindow::from_policy_physical_nats(fused.indel_reg_policy);
    let sig_cal = fused.sigma_cal_ref_nats();
    let del_cands_nats: Vec<f64> = (-2isize..=2isize)
        .map(|delta| {
            let ds = (7isize + delta).cast_unsigned();
            umdi(&fused_hw0, &fix.wt_aa, (ds, ds + 1), b"") * sig_cal
                + f64::from(fused.fusion_indel_phys3d_alpha)
                    * score_pure_3d_indel_phys_nats(
                        &wt_residues,
                        (ds, ds + 1),
                        &[],
                        &bundle,
                        &fused.alpha_3d,
                    )
                + ref_del_shift_sub_cost_nats(&fused, &fix.wt_aa, 7, 8, delta)
        })
        .collect();
    let del_boltz = umdi3d(&fused, &fix.wt_aa, (7, 8), b"", p3d);
    assert!((del_boltz - window.marginalize_f64(&del_cands_nats) / sig_cal).abs() < 1e-12);
    assert!(del_boltz > umdi(&fused, &fix.wt_aa, (7, 8), b"") + p3d_at((7, 8), &[]) + 0.1);

    // 4. Insertion Boltzmann+3D relaxes boundary Proline insertion & mixed `delins` (`(6, 8) + b"G"`,
    //    `net_del = 1`) marginalizes candidate pure deletions `(p, p + 1), &[]` inside the
    //    physical-nat Durbin Forward Boltzmann loop (`INV-W27-UNIFIED-DELINS-FORWARD-2`).
    let ins_boltz = umdi3d(&fused, &fix.wt_aa, (7, 7), b"P", p3d);
    assert!(
        ins_boltz.is_finite()
            && ins_boltz > umdi(&fused, &fix.wt_aa, (7, 7), b"P") + p3d_at((7, 7), &[Residue::P])
    );
    let delins_got = umdi3d(&fused, &fix.wt_aa, (6, 8), b"G", p3d);
    let delins_exp =
        ref_delins_6_8_g_boltz_phys3d(&fused, &fused_hw0, &fix.wt_aa, &wt_residues, &bundle);
    assert!((delins_got - delins_exp).abs() < 1e-12);
}

fn build_non_unit_temp_v72_view(t_s3d: f32, t_evo: f32, seed: u64) -> AlignedPvvepBuf {
    build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 0,
        fusion_indel_phys3d_alpha: 1.0,
        s3d_potts_temp: t_s3d,
        evo_potts_temp: t_evo,
        seed,
        ..SyntheticPvvep07Spec::default()
    })
}

#[test]
fn inv_v72_non_unit_temp_single_tower_evo_and_3d_bit_roundtrip() {
    use super::indel_scoring::{
        IndelTransitionSimplex, score_pvvep07_indel_edit_span_unified_mdi,
        score_pvvep07_indel_edit_span_unified_mdi_with_3d,
    };
    use crate::epistasis::{Indel3dBundle, score_pure_3d_indel_phys_nats};
    use crate::types::Residue;

    const T_S3D: f32 = 1.314;
    const T_EVO: f32 = 2.255;
    let log2_e = core::f64::consts::LOG2_E;
    let buf = build_non_unit_temp_v72_view(T_S3D, T_EVO, 7211);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v72 non-unit buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let mut scratch = Pvvep07Scratch::new();
    let muts_multi = [(4usize, 7u8), (11usize, 14u8)];

    // 1. Evo-only (`T_evo = 2.255`): calibrated substitutions & transition-only indel round-trip.
    let mut inp_evo = fix.as_input(PvvepStructureModality::None, false, true, true);
    inp_evo.regime_override = Some(PvvepModalityRegime::MsaOnly);
    let evo_fused = infer_pvvep07(&view, &inp_evo, &fix.wt_aa, &mut scratch).expect("evo fused");
    let decomp_evo = evo_fused.score_substitutions_decomposed(&fix.wt_aa, &muts_multi);
    assert!(
        (decomp_evo.evo_indep_bits.expect("evo indep") - decomp_evo.delta_e_indep_bits).abs()
            < 1e-9
            && (decomp_evo.evo_total_bits.expect("evo tot") - decomp_evo.delta_e_total_bits).abs()
                < 1e-9,
    );
    let mut evo_trans = evo_fused;
    evo_trans.evo_cond_logits = Some(vec![[0.0_f32; 20]; fix.seq_len]);
    if let Some(t) = evo_trans.evo.as_mut() {
        t.j_ij.fill(0.0);
        t.hopfield = None;
    }
    let evo_t = evo_trans.evo.as_ref().expect("evo");
    let sx_open = IndelTransitionSimplex::from_raw_logits(evo_t.indel_hmm_logits[6]);
    let sx_close = IndelTransitionSimplex::from_raw_logits(evo_t.indel_hmm_logits[7]);
    let exp_trans_bits = (f64::from(evo_trans.beta_evo[6]) * sx_open.del_open_log_odds()
        + f64::from(evo_trans.beta_evo[7]) * sx_close.del_close_log_odds())
        * log2_e;
    let got_evo_trans_bits =
        score_pvvep07_indel_edit_span_unified_mdi(&evo_trans, &fix.wt_aa, (6, 7), b"")
            * evo_trans.scale_bits();
    assert!((got_evo_trans_bits - exp_trans_bits).abs() < 1e-10);

    // 2. 3D-only (`T_s3d = 1.314`): calibrated substitutions, single_de_nats & phys3d round-trip.
    let mut inp_3d = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp_3d.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let s3d_fused = infer_pvvep07(&view, &inp_3d, &fix.wt_aa, &mut scratch).expect("s3d fused");
    let decomp_3d = s3d_fused.score_substitutions_decomposed(&fix.wt_aa, &muts_multi);
    assert!(
        (decomp_3d.struct3d_total_nats.expect("s3d nats") * log2_e - decomp_3d.delta_e_total_bits)
            .abs()
            < 1e-9
    );
    let single_3d_mat = s3d_fused.struct3d_single_de_nats().expect("single 3d");
    let single_3d_decomp = s3d_fused.score_substitutions_decomposed(&fix.wt_aa, &[(4, 7)]);
    assert!(
        (f64::from(single_3d_mat[4][7]) - single_3d_decomp.struct3d_total_nats.expect("s3d")).abs()
            < 1e-5
    );
    let wt_residues: Vec<Residue> = fix
        .wt_aa
        .iter()
        .map(|&a| Residue::from_u8(a).expect("aa"))
        .collect();
    let sites = build_helix_loop_3d_sites(fix.seq_len, fix.seq_len);
    let wt_to_atom: Vec<Option<usize>> = (0..fix.seq_len).map(Some).collect();
    let bundle = Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let s3d_no_phys =
        score_pvvep07_indel_edit_span_unified_mdi(&s3d_fused, &fix.wt_aa, (7, 8), b"")
            * s3d_fused.scale_bits();
    let s3d_with_phys = score_pvvep07_indel_edit_span_unified_mdi_with_3d(
        &s3d_fused,
        &fix.wt_aa,
        (7, 8),
        b"",
        Some((&wt_residues, &bundle)),
    ) * s3d_fused.scale_bits();
    let exp_phys_bits =
        score_pure_3d_indel_phys_nats(&wt_residues, (7, 8), &[], &bundle, &s3d_fused.alpha_3d)
            * log2_e;
    assert!(((s3d_with_phys - s3d_no_phys) - exp_phys_bits).abs() < 1e-10);
}

#[test]
fn inv_v72_non_unit_temp_dual_tower_boltzmann_and_degenerate_sanitization() {
    use super::indel_scoring::{IndelTransitionSimplex, score_pvvep07_indel_edit_span_unified_mdi};

    const T_S3D: f32 = 1.314;
    const T_EVO: f32 = 2.255;
    let log2_e = core::f64::consts::LOG2_E;

    let buf = build_non_unit_temp_v72_view(T_S3D, T_EVO, 7212);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v72 non-unit buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let mut scratch = Pvvep07Scratch::new();
    let muts_multi = [(4usize, 7u8), (11usize, 14u8)];

    let inp_dual = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let mut dual = infer_pvvep07(&view, &inp_dual, &fix.wt_aa, &mut scratch).expect("dual fused");
    dual.alpha_3d = vec![0.5_f32; fix.seq_len];
    dual.beta_evo = vec![0.5_f32; fix.seq_len];
    dual.sigma_3d = Some(2.5_f32);
    dual.sigma_evo = Some(3.0_f32);
    let exp_sig_cal = 0.5 * (2.5 / f64::from(T_S3D)) + 0.5 * (3.0 / f64::from(T_EVO));
    assert!((dual.sigma_cal_ref_nats() - exp_sig_cal).abs() < 1e-12);

    let mut dual_emit = dual.clone();
    for t in [dual_emit.struct3d.as_mut(), dual_emit.evo.as_mut()]
        .into_iter()
        .flatten()
    {
        t.indel_hmm_logits.fill([0.0; 4]);
        t.j_ij.fill(0.0);
        t.hopfield = None;
    }
    let mut cond_pos6 = vec![[0.0_f32; 20]; fix.seq_len];
    cond_pos6[6][usize::from(fix.wt_aa[6])] = 4.0_f32;
    let margin_raw = 4.0_f64 - 4.0_f64 / 20.0_f64;
    let base_trans_6 = (0.5
        * IndelTransitionSimplex::from_raw_logits([0.0; 4]).del_open_log_odds()
        + 0.5 * IndelTransitionSimplex::from_raw_logits([0.0; 4]).del_close_log_odds())
        * 2.0
        * log2_e;

    // 1. 3D emission-only recovers exact `0.5 * (-margin / T_s3d) * LOG2_E`.
    let mut only_3d = dual_emit.clone();
    only_3d.struct3d_cond_logits = Some(cond_pos6.clone());
    only_3d.evo_cond_logits = Some(vec![[0.0_f32; 20]; fix.seq_len]);
    let bits_3d = score_pvvep07_indel_edit_span_unified_mdi(&only_3d, &fix.wt_aa, (6, 7), b"")
        * only_3d.scale_bits();
    let exp_3d = base_trans_6 + 0.5 * (-margin_raw / f64::from(T_S3D)) * log2_e;
    assert!((bits_3d - exp_3d).abs() < 1e-10);

    // 2. Evo emission-only recovers exact `0.5 * (-margin / T_evo) * LOG2_E`.
    let mut only_evo = dual_emit;
    only_evo.struct3d_cond_logits = Some(vec![[0.0_f32; 20]; fix.seq_len]);
    only_evo.evo_cond_logits = Some(cond_pos6);
    let bits_evo = score_pvvep07_indel_edit_span_unified_mdi(&only_evo, &fix.wt_aa, (6, 7), b"")
        * only_evo.scale_bits();
    let exp_evo = base_trans_6 + 0.5 * (-margin_raw / f64::from(T_EVO)) * log2_e;
    assert!((bits_evo - exp_evo).abs() < 1e-10);

    // 3. Dual-tower multi-mutant parity: `decomposed.delta_e_total_bits == multi * scale_bits()`.
    let mm_dual = score_pvvep07_multi_mutant(&dual, &fix.wt_aa, &muts_multi);
    let decomp_dual = dual.score_substitutions_decomposed(&fix.wt_aa, &muts_multi);
    assert!((decomp_dual.delta_e_total_bits - mm_dual * dual.scale_bits()).abs() < 1e-9);

    // 4. Degenerate temperatures (`0.0, -2.0, NaN, +Inf`) sanitize identically to `1.0`.
    let mut unit_dual = dual;
    unit_dual.s3d_potts_temp = 1.0;
    unit_dual.evo_potts_temp = 1.0;
    for bad in [0.0_f32, -2.0_f32, f32::NAN, f32::INFINITY] {
        let mut deg = unit_dual.clone();
        deg.s3d_potts_temp = bad;
        deg.evo_potts_temp = bad;
        assert_eq!(deg.scale_bits().to_bits(), unit_dual.scale_bits().to_bits());
    }
}

#[test]
fn inv_v72_unified_mdi_terminal_insertion_abstention_parity() {
    use super::indel_scoring::{
        score_pvvep07_indel_edit_span_unified_mdi,
        score_pvvep07_indel_edit_span_unified_mdi_with_3d,
    };
    use crate::epistasis::Indel3dBundle;
    use crate::types::Residue;

    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 3,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 7219,
        ..SyntheticPvvep07Spec::default()
    });
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v72 buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let mut scratch = Pvvep07Scratch::new();
    let wt_residues: Vec<Residue> = fix
        .wt_aa
        .iter()
        .map(|&a| Residue::from_u8(a).expect("aa"))
        .collect();
    let sites = build_helix_loop_3d_sites(fix.seq_len, fix.seq_len);
    let wt_to_atom: Vec<Option<usize>> = (0..fix.seq_len).map(Some).collect();
    let bundle = Indel3dBundle {
        sites: &sites,
        wt_to_atom: &wt_to_atom,
    };
    let p3d = Some((wt_residues.as_slice(), &bundle));
    let l = fix.seq_len;

    for (label, inp) in [
        (
            "dual",
            fix.as_input(PvvepStructureModality::Experimental, true, true, true),
        ),
        ("3d_only", {
            let mut i = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
            i.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
            i
        }),
        ("evo_only", {
            let mut i = fix.as_input(PvvepStructureModality::None, false, true, true);
            i.regime_override = Some(PvvepModalityRegime::MsaOnly);
            i
        }),
    ] {
        let fused_hw3 = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect(label);
        let mut fused_hw0 = fused_hw3.clone();
        fused_hw0.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: 0,
            beta: 0.5,
        };
        for (hw_tag, f) in [("hw0", &fused_hw0), ("hw3", &fused_hw3)] {
            for span in [(0, 0), (l, l)] {
                assert_eq!(
                    score_pvvep07_indel_edit_span_unified_mdi(f, &fix.wt_aa, span, b"GK"),
                    0.0,
                    "{label}/{hw_tag} terminal pure insertion {span:?} must abstain"
                );
                assert_eq!(
                    score_pvvep07_indel_edit_span_unified_mdi_with_3d(
                        f, &fix.wt_aa, span, b"GK", p3d
                    ),
                    0.0,
                    "{label}/{hw_tag} terminal pure insertion +phys3d {span:?} must abstain"
                );
            }
            assert_ne!(
                score_pvvep07_indel_edit_span_unified_mdi(f, &fix.wt_aa, (l / 2, l / 2), b"P"),
                0.0,
                "{label}/{hw_tag} internal insertion must stay non-zero"
            );
        }
    }
}

#[test]
fn inv_v72_unified_mdi_mixed_delins_terminal_and_surviving_flank_parity() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let buf = build_non_unit_temp_v72_view(1.0, 1.0, 7221);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v72 buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let mut scratch = Pvvep07Scratch::new();
    let l = fix.seq_len;

    // 1. Wave 27 (`INV-W27-UNIFIED-DELINS-FORWARD-2`): N-terminal `(0, 2) + b"A"` and C-terminal
    //    `(l - 2, l) + b"A"` are net-1 deletions + 1 substitution evaluated via single-gap Durbin
    //    Forward marginalization (finite, strictly distinct from unshifted pure 2-aa deletion).
    let inp_dual = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let fused_dual = infer_pvvep07(&view, &inp_dual, &fix.wt_aa, &mut scratch).expect("dual");
    for del_span in [(0, 2), (l - 2, l)] {
        let pure_del =
            score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &fix.wt_aa, del_span, b"");
        let mixed_delins =
            score_pvvep07_indel_edit_span_unified_mdi(&fused_dual, &fix.wt_aa, del_span, b"A");
        assert!(mixed_delins.is_finite());
        assert_ne!(
            mixed_delins.to_bits(),
            pure_del.to_bits(),
            "Wave 27 terminal net-1 delins {del_span:?} must score net-1 deletion + substitution"
        );
    }

    // 2. Partial-coverage sensitivity on internal mixed `delins` `(6, 9) + b"A"` (`net_del = 2`,
    //    `p_best = 6`, `D = [6..8)`, `M = [(8, A)]`): adding weight on surviving right flank `8`
    //    activates both `del_close` at `de = 8` and substitution `(8, A)`.
    let mut inp_3d = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp_3d.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let mut fused_flank = infer_pvvep07(&view, &inp_3d, &fix.wt_aa, &mut scratch).expect("flank");
    fused_flank.alpha_3d = vec![0.0_f32; l];
    fused_flank.alpha_3d[6] = 1.0;
    let delins_only_6 =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_flank, &fix.wt_aa, (6, 9), b"A");
    assert!(delins_only_6.is_finite());
    fused_flank.alpha_3d[8] = 1.0;
    let delins_with_flank_8 =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_flank, &fix.wt_aa, (6, 9), b"A");
    assert!(delins_with_flank_8.is_finite());
    assert_ne!(delins_with_flank_8.to_bits(), delins_only_6.to_bits());
}

#[test]
fn inv_w25_insertion_emission_bounded_uniform_log_odds() {
    use super::indel_scoring::{IndelTransitionSimplex, score_pvvep07_indel_edit_span_unified_mdi};

    let buf = build_non_unit_temp_v72_view(1.0, 1.0, 2501);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid buf");
    let fix = SyntheticV5Fixture::new(20, 4);
    let mut scratch = Pvvep07Scratch::new();
    let mut inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let mut fused = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("s3d fused");
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    fused.sigma_3d = Some(1.0_f32);
    fused.alpha_3d = vec![1.0_f32; fix.seq_len];

    // Sharp constrained `ins_aa_logits`: [0.0, -10.0, ..., -10.0] (previously exploded to ~+9.5 nats!)
    let mut sharp = [-10.0_f32; NUM_AA_CHANNELS];
    sharp[0] = 0.0_f32; // Ala favored strongly
    let tower = fused.struct3d.as_mut().expect("s3d tower");
    tower.indel_hmm_logits.fill([0.0; 4]);
    tower.ins_aa_logits.fill(sharp);
    tower.h_i.fill([0.0; NUM_AA_CHANNELS]);
    tower.j_ij.fill(0.0);
    fused.struct3d_cond_logits = Some(vec![[0.0_f32; NUM_AA_CHANNELS]; fix.seq_len]);

    let ln20 = (NUM_AA_CHANNELS as f64).ln();
    let sx0 = IndelTransitionSimplex::from_raw_logits([0.0; 4]);
    let trans_1 = sx0.ins_span_log_odds(1);

    // 1. UnifiedMdi: per-residue emission log-odds strictly <= ln(20) (~2.9957 nats), never ~+9.5.
    let umdi_a = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (10, 10), b"A");
    let emit_umdi_a = umdi_a - trans_1;
    assert!(
        emit_umdi_a <= ln20 + 1e-12 && emit_umdi_a > ln20 - 1e-3,
        "UnifiedMdi sharp ins emission must be bounded <= ln(20)={ln20:.6}, got {emit_umdi_a:.6}"
    );
    let umdi_c = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (10, 10), b"C");
    let emit_umdi_c = umdi_c - trans_1;
    assert!(
        emit_umdi_c < -6.0 && emit_umdi_c > -8.0,
        "UnifiedMdi disfavored AA emission must equal -10 + ln(20) ~= -7.004, got {emit_umdi_c:.6}"
    );

    // 2. Uniform logits -> exact 0.0 emission log-odds.
    fused
        .struct3d
        .as_mut()
        .expect("s3d tower")
        .ins_aa_logits
        .fill([0.0; NUM_AA_CHANNELS]);
    let umdi_unif = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (10, 10), b"A");
    assert!((umdi_unif - trans_1).abs() < 1e-12);
}

#[test]
fn inv_w25_unified_mdi_physical_nat_homogeneity_and_repeat_shift_invariance() {
    use super::indel_scoring::{RegisterShiftWindow, score_pvvep07_indel_edit_span_unified_mdi};

    // Intentionally mismatched sigma_3d / T_3d (= 4.0 / 1.3 ~= 3.077) vs sigma_evo / T_evo (= 0.6 / 2.25 ~= 0.267).
    const SIGMA_3D: f32 = 4.0;
    const T_3D: f32 = 1.3;
    const SIGMA_EVO: f32 = 0.6;
    const T_EVO: f32 = 2.25;

    let buf = build_non_unit_temp_v72_view(T_3D, T_EVO, 2502);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid buf");
    let mut fix = SyntheticV5Fixture::new(24, 4);
    // Degenerate homopolymer repeat `AAAA` at indices 8..12.
    fix.wt_aa[8..12].fill(Residue::A.as_u8());
    let inp = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let mut scratch = Pvvep07Scratch::new();
    let mut fused = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("dual fused");
    fused.sigma_3d = Some(SIGMA_3D);
    fused.sigma_evo = Some(SIGMA_EVO);
    fused.alpha_3d = vec![0.45_f32; fix.seq_len];
    fused.beta_evo = vec![0.55_f32; fix.seq_len];
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 2,
        beta: 0.5,
    };

    // 1. Contaminating `fused_single_de` (simulating `struct_physics`/`GEMME` or `1/sigma_t` scale
    //    drift) MUST have zero effect on `UnifiedMdi` deletion/insertion marginalization while still
    //    preserving exact substitution scoring on equal-length replacements.
    let mut fused_perturbed = fused.clone();
    for row in &mut fused_perturbed.fused_single_de {
        for v in row.iter_mut() {
            *v += 7.5_f32;
        }
    }
    let del_clean = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (5, 6), b"");
    let del_pert =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_perturbed, &fix.wt_aa, (5, 6), b"");
    assert_eq!(
        del_clean.to_bits(),
        del_pert.to_bits(),
        "UnifiedMdi deletion shift sub_cost must use calibrated tower cond/T_t, not fused_single_de"
    );
    let ins_clean = score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (6, 6), b"GP");
    let ins_pert =
        score_pvvep07_indel_edit_span_unified_mdi(&fused_perturbed, &fix.wt_aa, (6, 6), b"GP");
    assert_eq!(
        ins_clean.to_bits(),
        ins_pert.to_bits(),
        "UnifiedMdi insertion shift sub_cost must use calibrated tower cond/T_t, not fused_single_de"
    );
    // Equal-length substitution still delegates directly to `score_pvvep07_multi_mutant` (`fused_single_de`).
    let alt_aa = (usize::from(fix.wt_aa[5]) + 1) % 20;
    let alt_byte = [AA_BYTES[alt_aa]];
    let sub_clean =
        score_pvvep07_indel_edit_span_unified_mdi(&fused, &fix.wt_aa, (5, 6), &alt_byte);
    let sub_mm = score_pvvep07_multi_mutant(
        &fused,
        &fix.wt_aa,
        &[(5, u8::try_from(alt_aa).unwrap_or(0))],
    );
    assert_eq!(sub_clean.to_bits(), sub_mm.to_bits());

    // 2. Exact nat-scale additivity (`delta_e_nats / sigma_cal_ref_nats`) against manual physical-nat LME.
    let mut fused_hw0 = fused.clone();
    fused_hw0.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let sig_cal = fused.sigma_cal_ref_nats();
    let win = RegisterShiftWindow::from_policy_physical_nats(fused.indel_reg_policy);
    let manual_cands: Vec<f64> = (-2isize..=2isize)
        .map(|delta| {
            let ds = (5isize + delta).cast_unsigned();
            score_pvvep07_indel_edit_span_unified_mdi(&fused_hw0, &fix.wt_aa, (ds, ds + 1), b"")
                * sig_cal
                + ref_del_shift_sub_cost_nats(&fused, &fix.wt_aa, 5, 6, delta)
        })
        .collect();
    let expected = win.marginalize_f64(&manual_cands) / sig_cal;
    assert!((del_clean - expected).abs() < 1e-12);

    // 3. Exact shift invariance on degenerate homopolymer repeat `AAAA` when span shifts stay inside
    //    the identical repeat (`half_window = 1`, uniform HMM/cond across repeat sites 8..12).
    let mut rep = fused.clone();
    rep.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 1,
        beta: 0.5,
    };
    for t in [rep.struct3d.as_mut(), rep.evo.as_mut()]
        .into_iter()
        .flatten()
    {
        t.indel_hmm_logits.fill([-1.2, -0.4, -1.5, -0.6]);
        t.j_ij.fill(0.0);
        t.hopfield = None;
    }
    let mut uniform_cond = vec![[0.0_f32; NUM_AA_CHANNELS]; fix.seq_len];
    for row in &mut uniform_cond {
        row[usize::from(Residue::A.as_u8())] = 3.2_f32;
    }
    rep.struct3d_cond_logits = Some(uniform_cond.clone());
    rep.evo_cond_logits = Some(uniform_cond);
    let del_i9 = score_pvvep07_indel_edit_span_unified_mdi(&rep, &fix.wt_aa, (9, 10), b"");
    let del_i10 = score_pvvep07_indel_edit_span_unified_mdi(&rep, &fix.wt_aa, (10, 11), b"");
    assert!(
        (del_i9 - del_i10).abs() < 1e-12,
        "degenerate homopolymer repeat deletion at i=9 ({del_i9}) vs i=10 ({del_i10}) must match"
    );
}

#[test]
fn inv_w25_unified_mdi_boltzmann_beta1_scale_invariance() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let buf = build_non_unit_temp_v72_view(1.314, 2.255, 2503);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid buf");
    let fix = SyntheticV5Fixture::new(24, 4);
    let inp = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let mut scratch = Pvvep07Scratch::new();
    let mut base = infer_pvvep07(&view, &inp, &fix.wt_aa, &mut scratch).expect("dual fused");
    base.sigma_3d = Some(2.0_f32);
    base.sigma_evo = Some(3.0_f32);
    base.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 3,
        beta: 0.5, // legacy header value: MUST be ignored by UnifiedMdi in favor of exact beta = 1.0 nat^-1
    };

    // Scale `sigma_cal_ref` by 3.0x without changing physical logits/temperatures, AND alter legacy header `beta`.
    let mut scaled = base.clone();
    scaled.sigma_3d = Some(6.0_f32);
    scaled.sigma_evo = Some(9.0_f32);
    scaled.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 3,
        beta: 4.25,
    };
    assert!((scaled.sigma_cal_ref_nats() - 3.0 * base.sigma_cal_ref_nats()).abs() < 1e-12);

    // Both pure deletion and pure insertion physical free energies (`z * sigma_cal_ref_nats`) must
    // be strictly invariant -> proving exact `beta_eff == 1.0 nat^-1` independent of `sigma_cal_ref`
    // and independent of legacy header `indel_reg_beta`!
    for (span, ins) in [((8, 10), &b""[..]), ((9, 9), &b"GK"[..])] {
        let z_base = score_pvvep07_indel_edit_span_unified_mdi(&base, &fix.wt_aa, span, ins);
        let z_scaled = score_pvvep07_indel_edit_span_unified_mdi(&scaled, &fix.wt_aa, span, ins);
        let f_base = z_base * base.sigma_cal_ref_nats();
        let f_scaled = z_scaled * scaled.sigma_cal_ref_nats();
        assert!(
            (f_base - f_scaled).abs() < 1e-12,
            "physical free energy for ({span:?}, {ins:?}) must be scale-invariant: base={f_base} scaled={f_scaled}"
        );
        assert!(
            (z_base - 3.0 * z_scaled).abs() < 1e-12,
            "z-unit score must scale strictly as 1/sigma_cal_ref: z_base={z_base} 3*z_scaled={}",
            3.0 * z_scaled
        );
    }
}

fn build_synthetic_durbin_lse_fused(
    seq_len: usize,
    wt_aa: &[u8],
    strong_wt_margin: f32,
    hmm_logits: [f32; 4],
    sigma_3d: f32,
) -> Pvvep07FusedOutput {
    let buf = build_non_unit_temp_v72_view(1.0, 1.0, 2601);
    let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid buf");
    let fix = SyntheticV5Fixture::new(seq_len, 4);
    let mut scratch = Pvvep07Scratch::new();
    let mut inp = fix.as_input(PvvepStructureModality::Experimental, true, false, false);
    inp.regime_override = Some(PvvepModalityRegime::Struct3dOnly);
    let mut fused = infer_pvvep07(&view, &inp, wt_aa, &mut scratch).expect("s3d fused");
    fused.sigma_3d = Some(sigma_3d);
    fused.alpha_3d = vec![1.0_f32; seq_len];
    fused.cached_wt_aa = wt_aa.to_vec();
    let mut cond = vec![[-strong_wt_margin; NUM_AA_CHANNELS]; seq_len];
    for (i, &aa) in wt_aa.iter().enumerate() {
        cond[i][usize::from(aa)] = 0.0_f32;
    }
    let tower = fused.struct3d.as_mut().expect("s3d tower");
    tower.indel_hmm_logits.fill(hmm_logits);
    tower.ins_aa_logits.fill([0.0_f32; NUM_AA_CHANNELS]);
    tower.h_i.copy_from_slice(&cond);
    tower.j_ij.fill(0.0);
    tower.hopfield = None;
    fused.struct3d_cond_logits = Some(cond);
    fused
}

#[test]
fn inv_w26_durbin_forward_lse_edge_cases_radius_and_boundary_continuity() {
    use super::indel_scoring::{RegisterShiftWindow, score_pvvep07_indel_edit_span_unified_mdi};

    // 0. Edge-case guarantees on `RegisterShiftWindow::marginalize_f64`:
    //    empty -> 0.0, singleton -> 0 ULP identity, NaN -> NaN, all -Inf -> -Inf, +Inf -> +Inf.
    let w3 = RegisterShiftWindow::from_policy_physical_nats(
        IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: 3,
            beta: 0.5,
        },
    );
    assert_eq!(w3.beta().to_bits(), 1.0_f64.to_bits());
    assert_eq!(w3.marginalize_f64(&[]).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        w3.marginalize_f64(&[-7.125]).to_bits(),
        (-7.125_f64).to_bits()
    );
    assert!(w3.marginalize_f64(&[-2.0, f64::NAN, -3.0]).is_nan());
    assert_eq!(
        w3.marginalize_f64(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        f64::NEG_INFINITY
    );
    assert_eq!(
        w3.marginalize_f64(&[-5.0, f64::INFINITY, -1.0]),
        f64::INFINITY
    );
    assert!(w3.marginalize_f64(&[f64::INFINITY, f64::NAN]).is_nan());

    // Distinct non-repeat 40-aa sequence: every adjacent shift incurs >= 25 nats substitution cost.
    let seq_len = 40usize;
    let non_repeat_wt: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let mut fused = build_synthetic_durbin_lse_fused(
        seq_len,
        &non_repeat_wt,
        25.0_f32,
        [-2.0, -0.5, -2.5, -0.8],
        1.0_f32,
    );

    // 1. Search-radius invariance (`half_window = 0, 3, 16`) on non-repeat deletion & insertion.
    let eval_with_hw = |f: &mut Pvvep07FusedOutput, hw: u8, span: (usize, usize), ins: &[u8]| {
        f.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        score_pvvep07_indel_edit_span_unified_mdi(f, &non_repeat_wt, span, ins)
    };
    let del_hw0 = eval_with_hw(&mut fused, 0, (20, 21), b"");
    let del_hw3 = eval_with_hw(&mut fused, 3, (20, 21), b"");
    let del_hw16 = eval_with_hw(&mut fused, 16, (20, 21), b"");
    assert!(
        (del_hw0 - del_hw3).abs() < 1e-6,
        "hw0={del_hw0} hw3={del_hw3}"
    );
    assert!(
        (del_hw0 - del_hw16).abs() < 1e-6,
        "hw0={del_hw0} hw16={del_hw16}"
    );

    // Non-repeat internal insertion: inserted residue differs from all nearby WT residues.
    let ins_aa = [AA_BYTES[19]];
    let ins_hw0 = eval_with_hw(&mut fused, 0, (10, 10), &ins_aa);
    let ins_hw3 = eval_with_hw(&mut fused, 3, (10, 10), &ins_aa);
    let ins_hw16 = eval_with_hw(&mut fused, 16, (10, 10), &ins_aa);
    assert!(
        (ins_hw0 - ins_hw3).abs() < 1e-6,
        "ins hw0={ins_hw0} hw3={ins_hw3}"
    );
    assert!(
        (ins_hw0 - ins_hw16).abs() < 1e-6,
        "ins hw0={ins_hw0} hw16={ins_hw16}"
    );

    // 2. N/C-terminal boundary continuity: interior K=7 vs N-terminal K=4 deletion must have zero
    //    artificial +ln(7/4) ~= +0.56 nat cliff when local site parameters are identical.
    let del_interior_k7 = eval_with_hw(&mut fused, 3, (20, 21), b"");
    let del_nterm_k4 = eval_with_hw(&mut fused, 3, (0, 1), b"");
    assert!(
        (del_interior_k7 - del_nterm_k4).abs() < 1e-6,
        "interior K=7 ({del_interior_k7}) vs N-term K=4 ({del_nterm_k4}) must show zero ln(7/4) cliff"
    );
}

#[test]
fn inv_w26_durbin_forward_lse_repeat_multiplicity_scale_neutrality_and_sub_parity() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let seq_len = 40usize;
    let non_repeat_wt: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();

    // 3. Exact combinatorial repeat multiplicity `E_0 + ln(r)` on an r=4 identical homopolymer
    //    embedded inside a non-repeat background, PLUS 30-aa core deletion deeply negative (<< 0).
    let mut rep_wt = non_repeat_wt.clone();
    rep_wt[16..20].fill(1);
    rep_wt[15] = 0;
    rep_wt[20] = 2;
    let mut rep_fused = build_synthetic_durbin_lse_fused(
        seq_len,
        &rep_wt,
        25.0_f32,
        [-2.0, -0.5, -2.5, -0.8],
        1.0_f32,
    );
    rep_fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let e0_rep = score_pvvep07_indel_edit_span_unified_mdi(&rep_fused, &rep_wt, (16, 17), b"");
    rep_fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 3,
        beta: 0.5,
    };
    let lse_rep = score_pvvep07_indel_edit_span_unified_mdi(&rep_fused, &rep_wt, (16, 17), b"");
    let expected_rep = e0_rep + 4.0_f64.ln();
    assert!(
        (lse_rep - expected_rep).abs() < 1e-6,
        "4-fold repeat must yield E_0 + ln(4)={expected_rep:.6}, got {lse_rep:.6}"
    );
    let trunc30 = score_pvvep07_indel_edit_span_unified_mdi(&rep_fused, &rep_wt, (5, 35), b"");
    assert!(
        trunc30 < -50.0,
        "30-aa core deletion must remain deeply negative (zero truncation inversion), got {trunc30}"
    );

    // 4. Cross-gene scale neutrality: `score_z * sigma_cal_ref_eff == E_0` independent of sigma.
    let mut fused = build_synthetic_durbin_lse_fused(
        seq_len,
        &non_repeat_wt,
        25.0_f32,
        [-2.0, -0.5, -2.5, -0.8],
        1.0_f32,
    );
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let e0_nonrep =
        score_pvvep07_indel_edit_span_unified_mdi(&fused, &non_repeat_wt, (20, 21), b"");
    for sigma_val in [0.5_f32, 1.0_f32, 3.5_f32, 8.0_f32] {
        fused.sigma_3d = Some(sigma_val);
        fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: 3,
            beta: 0.5,
        };
        let z = score_pvvep07_indel_edit_span_unified_mdi(&fused, &non_repeat_wt, (20, 21), b"");
        let recovered_nats = z * fused.sigma_cal_ref_nats();
        assert!(
            (recovered_nats - e0_nonrep).abs() < 1e-6,
            "sigma={sigma_val}: z*sigma_cal_ref={recovered_nats} != E_0={e0_nonrep}"
        );
    }

    // 5. Exact 0.0000 substitution parity: `fused_single_de` and `score_pvvep07_multi_mutant`
    //    unchanged by `half_window` or register marginalization.
    let muts = [(10usize, 5u8), (15usize, 9u8)];
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let mm_hw0 = score_pvvep07_multi_mutant(&fused, &non_repeat_wt, &muts);
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 16,
        beta: 0.5,
    };
    let mm_hw16 = score_pvvep07_multi_mutant(&fused, &non_repeat_wt, &muts);
    assert_eq!(mm_hw0.to_bits(), mm_hw16.to_bits());
}

#[test]
fn inv_w26_partial_coverage_domain_boundary_abstention_and_sign_fidelity() {
    // Half-modeled protein mimicking an AF2 IDR / unmodeled N-terminal tail:
    // `[0..20)` unmodeled (`alpha_3d = 0.0, beta_evo = 0.0`), `[20..48)` folded (`alpha_3d = 1.0`).
    let seq_len = 48usize;
    let mut wt: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    // Make `wt[17] == wt[18] == wt[20]` so shifting `[20..21)` into unmodeled `[17..18)` / `[18..19)`
    // would pay zero shift substitution cost if unmodeled shifts were NOT filtered out!
    wt[17] = wt[20];
    wt[18] = wt[20];
    let mut fused =
        build_synthetic_durbin_lse_fused(seq_len, &wt, 25.0_f32, [-5.0, -1.5, -5.5, -1.2], 1.0_f32);
    fused.alpha_3d[..20].fill(0.0);
    fused.beta_evo.fill(0.0);

    for hw in [0u8, 3, 16] {
        fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        // Unmodeled deletions and insertions near the domain boundary MUST abstain cleanly (`0.0`).
        for span in [(17, 18), (18, 19)] {
            let s = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, span, b"");
            assert_eq!(
                s.to_bits(),
                0.0_f64.to_bits(),
                "unmodeled deletion {span:?} at hw={hw} must abstain at 0.0, got {s}"
            );
        }
        for pos in [18usize, 19] {
            let s = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (pos, pos), b"A");
            assert_eq!(
                s.to_bits(),
                0.0_f64.to_bits(),
                "unmodeled insertion at pos={pos}, hw={hw} must abstain at 0.0, got {s}"
            );
        }
        // Modeled domain-edge deletion `[20..21)` and boundary insertion `ds0 = 20` MUST exclude
        // unmodeled shifts and remain strictly negative (never flipped positive by phantom `e^0`).
        let edge_del = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (20, 21), b"");
        assert!(
            edge_del < -10.0,
            "modeled boundary deletion [20..21) at hw={hw} must remain deeply negative, got {edge_del}"
        );
        let edge_ins = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (20, 20), b"A");
        assert!(
            edge_ins < -1.0,
            "modeled boundary insertion at ds0=20, hw={hw} must remain negative, got {edge_ins}"
        );
    }
}

fn build_dyadic_wave27_tower(
    graph: &super::features::DualGraphTensors,
    seed: u64,
    with_hop: bool,
) -> super::kernel_v2::Pvvep07TowerOutput {
    use super::kernel_v2::{HopfieldGlobalMode, Pvvep07TowerOutput};

    let seq_len = graph.seq_len;
    let k = graph.k_neighbors;
    let rank = 4usize;
    let mut state = seed;
    let mut next_f32 = |scale: f32| -> f32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let mut h_i = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for row in &mut h_i {
        let mut sum = 0.0_f32;
        for x in row.iter_mut().take(19) {
            let q = next_f32(8.0).round() * 0.125_f32;
            *x = q;
            sum += q;
        }
        row[19] = -sum;
    }
    let mut j_ij = vec![0.0_f32; seq_len * k * 400];
    for i in 0..seq_len {
        for s in 0..k {
            let g_e = i * k + s;
            if !graph.edge_mask[g_e] {
                continue;
            }
            let j = graph.nbr_idx[g_e] as usize;
            let rev = graph.rev_edge_slot[g_e];
            if j <= i || rev < 0 {
                continue;
            }
            let rev_e = j * k + (rev.cast_unsigned() as usize);
            let mut mat = [[0.0_f32; 20]; 20];
            for r_row in mat.iter_mut().take(19) {
                let mut rsum = 0.0_f32;
                for cell in r_row.iter_mut().take(19) {
                    let q = next_f32(4.0).round() * 0.0625_f32;
                    *cell = q;
                    rsum += q;
                }
                r_row[19] = -rsum;
            }
            for b in 0..20 {
                let mut csum = 0.0_f32;
                for row in mat.iter().take(19) {
                    csum += row[b];
                }
                mat[19][b] = -csum;
            }
            for (a, row) in mat.iter().enumerate() {
                for (b, &v) in row.iter().enumerate() {
                    j_ij[g_e * 400 + a * 20 + b] = v;
                    j_ij[rev_e * 400 + b * 20 + a] = v;
                }
            }
        }
    }
    let hopfield = with_hop.then(|| {
        let mut w = vec![0.0_f32; seq_len * NUM_AA_CHANNELS * rank];
        for i in 0..seq_len {
            for m in 0..rank {
                let mut sum = 0.0_f32;
                for a in 0..19 {
                    let q = next_f32(4.0).round() * 0.0625_f32;
                    w[(i * NUM_AA_CHANNELS + a) * rank + m] = q;
                    sum += q;
                }
                w[(i * NUM_AA_CHANNELS + 19) * rank + m] = -sum;
            }
        }
        HopfieldGlobalMode {
            seq_len,
            rank,
            w,
            gamma_eff: vec![0.25_f32, 0.5_f32, 0.125_f32, 0.375_f32],
        }
    });
    Pvvep07TowerOutput {
        seq_len,
        k_neighbors: k,
        h_i,
        j_ij,
        hopfield,
        indel_hmm_logits: vec![[-1.8, -0.5, -2.1, -0.7]; seq_len],
        ins_aa_logits: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
        graph: graph.clone(),
    }
}

/// Helper building a synthetic dual-tower Potts + Hopfield protein (`L = 16`, symmetric
/// double-centered `J_ij`, zero-sum `h_i`, rank-4 Hopfield `(W, gamma_eff)`, mismatched
/// `T_3d != T_evo`) for exact `O(L^2)` brute-force Hamiltonian oracle verification.
fn build_wave27_coupled_dual_tower_fused(
    seq_len: usize,
    wt: &[u8],
    t_3d: f32,
    t_evo: f32,
    alpha_3d: Vec<f32>,
    beta_evo: Vec<f32>,
) -> Pvvep07FusedOutput {
    use super::features::DualGraphTensors;
    use super::kernel_v2::compute_pvvep07_tower_cond_logits;

    let k = 4usize;
    let mut nbr_idx = vec![0u32; seq_len * k];
    let mut edge_mask = vec![false; seq_len * k];
    let mut rev_edge_slot = vec![-1i16; seq_len * k];
    let offsets = [-2isize, -1, 1, 2];
    for i in 0..seq_len {
        for (s, &off) in offsets.iter().enumerate() {
            if let Some(j) = i.checked_add_signed(off)
                && j < seq_len
            {
                nbr_idx[i * k + s] = u32::try_from(j).expect("j");
                edge_mask[i * k + s] = true;
                rev_edge_slot[i * k + s] = match off {
                    -2 => 3i16,
                    -1 => 2i16,
                    1 => 1i16,
                    2 => 0i16,
                    _ => -1i16,
                };
            }
        }
    }
    let graph = DualGraphTensors {
        seq_len,
        k_neighbors: k,
        nbr_idx,
        edge_mask: edge_mask.clone(),
        has_3d_edge: edge_mask,
        rev_edge_slot,
        apc_mi_val: vec![0.0_f32; seq_len * k],
    };

    let s3d = build_dyadic_wave27_tower(&graph, 27_001, false);
    let evo = build_dyadic_wave27_tower(&graph, 27_002, true);
    let s3d_cond = compute_pvvep07_tower_cond_logits(&s3d, wt);
    let evo_cond = compute_pvvep07_tower_cond_logits(&evo, wt);

    Pvvep07FusedOutput {
        seq_len,
        rms_min_scale: 0.05_f32,
        indel_reg_policy: IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: 0,
            beta: 0.5,
        },
        fusion_indel_phys3d_alpha: 0.0_f32,
        s3d_potts_temp: t_3d,
        evo_potts_temp: t_evo,
        struct3d: Some(s3d),
        evo: Some(evo),
        sigma_3d: Some(1.75_f32),
        sigma_evo: Some(2.40_f32),
        alpha_3d,
        beta_evo,
        pillar_3d_nn_scale: vec![1.0_f32; seq_len],
        pillar_evo_nn_scale: vec![1.0_f32; seq_len],
        s_3d_tilde: None,
        s_msa_tilde: None,
        fused_single_de: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
        cached_wt_aa: wt.to_vec(),
        struct3d_cond_logits: Some(s3d_cond),
        evo_cond_logits: Some(evo_cond),
    }
}

/// Direct `O(L^2)` full Potts + Hopfield Hamiltonian evaluator on surviving site set `S`
/// (`alive[i] == true`) with uniform scalar site weight `w_const`.
fn brute_force_tower_potts_energy_nats(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    potts_temp: f64,
    w_const: f64,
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
        let ai = usize::from(seq[i]);
        e += w_const * f64::from(tower.h_i[i][ai]);
        for s in 0..k {
            if !tower.graph.edge_mask[i * k + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[i * k + s] as usize;
            if j > i && alive[j] {
                let aj = usize::from(seq[j]);
                e += w_const * f64::from(tower.j_ij[(i * k + s) * 400 + ai * 20 + aj]);
            }
        }
    }
    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        for i in 0..l {
            if !alive[i] {
                continue;
            }
            let ai = usize::from(seq[i]);
            for j in (i + 1)..l {
                if !alive[j] {
                    continue;
                }
                let aj = usize::from(seq[j]);
                let mut dot = 0.0_f64;
                for m in 0..r {
                    dot += f64::from(hop.gamma_eff[m])
                        * f64::from(hop.w[(i * 20 + ai) * r + m])
                        * f64::from(hop.w[(j * 20 + aj) * r + m]);
                }
                e += w_const * dot;
            }
        }
    }
    e / potts_temp
}

fn brute_force_tower_del_hmm_nats(
    tower: &super::kernel_v2::Pvvep07TowerOutput,
    weights: &[f32],
    ds: usize,
    de: usize,
) -> f64 {
    use super::indel_scoring::IndelTransitionSimplex;

    if ds >= de {
        return 0.0;
    }
    let mut d = 0.0_f64;
    for i in ds..de {
        let sx = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[i]);
        let term = if i == ds {
            sx.del_open_log_odds()
        } else {
            sx.del_extend_log_odds()
        };
        d += f64::from(weights[i]) * term;
    }
    if de < tower.seq_len {
        let sx = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[de]);
        d += f64::from(weights[de]) * sx.del_close_log_odds();
    }
    d
}

#[test]
fn inv_w27_near_terminal_insertion_shift_no_abstention_leak() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    // Terminal repeat: `WT = "MAAAK..."` with `"M"` at pos 0 and `"K"` at pos `L - 1`.
    let wt_ascii = b"MAAAKCDEFGHILNPQRSTVK";
    let wt: Vec<u8> = wt_ascii
        .iter()
        .map(|&ch| crate::types::Residue::from_ascii(ch).expect("aa").as_u8())
        .collect();
    let l = wt.len();
    let mut fused =
        build_synthetic_durbin_lse_fused(l, &wt, 18.0_f32, [-5.0, -1.5, -6.0, -1.2], 1.0_f32);

    for hw in [1u8, 3, 16] {
        fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        // 1. Sequence-identity invariance on modeled terminal repeats (`INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`):
        //    inserting `"M"` at `ds0 = 1` produces the exact same sequence `"MMAAAK..."` as prepending `"M"` at `p = 0`.
        let s_nterm_rep = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (1, 1), b"M");
        assert!(
            s_nterm_rep.abs() < 0.05,
            "modeled terminal repeat M@1 (hw={hw}) must extrude cleanly via p=0 overhang, got {s_nterm_rep}"
        );
        let s_cterm_rep =
            score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (l - 1, l - 1), b"K");
        assert!(
            s_cterm_rep.abs() < 0.05,
            "modeled terminal repeat K@(L-1) (hw={hw}) must extrude cleanly via p=L overhang, got {s_cterm_rep}"
        );
        // 2. Non-repeat insertion at a conserved terminal residue STILL pays full modeled cost (either
        //    extrusion sub_cost(0: M->W) = -18 or internal ins_open ~ -6 -> dominates around -6).
        let s_nterm_nonrep = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (1, 1), b"W");
        assert!(
            s_nterm_nonrep < -4.0,
            "conserved near-N-term non-repeat W@1 (hw={hw}) must remain strongly penalized, got {s_nterm_nonrep}"
        );
        // 3. Pure terminal insertions directly at `0` and `L` still abstain cleanly at exact `0.0`.
        assert_eq!(
            score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (0, 0), b"M").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (l, l), b"K").to_bits(),
            0.0_f64.to_bits()
        );
    }

    // 4. Unmodeled N/C IDR gap guard: when `0..2` is unmodeled (`alpha_3d = 0.0`) and `2..` is modeled,
    //    inserting `"A"` at `ds0 = 2` MUST NOT escape into unmodeled `p = 0` (`has_span_evidence(0, 2) == false`).
    let mut partial = fused.clone();
    partial.alpha_3d[0] = 0.0;
    partial.alpha_3d[1] = 0.0;
    partial.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 3,
        beta: 0.5,
    };
    let s_unmodeled_escape = score_pvvep07_indel_edit_span_unified_mdi(&partial, &wt, (2, 2), b"A");
    assert!(
        s_unmodeled_escape < -2.0,
        "modeled insertion adjacent to unmodeled N-IDR must not escape onto p=0, got {s_unmodeled_escape}"
    );
}

#[test]
fn inv_w27_unified_delins_local_distant_and_boundary_invariants() {
    use super::indel_scoring::{
        score_pvvep07_indel_edit, score_pvvep07_indel_edit_span_unified_mdi,
    };

    // 1. Distant compound `S65T:del238` (`min(del_len, ins_len) = 173 > 32`) on `L = 260` uncoupled
    //    protein proves exact additivity `score(S65T:del238) == score(S65T) + score(del238)` in nats!
    let l = 260usize;
    let wt: Vec<u8> = (0..l).map(|i| u8::try_from(i % 20).expect("aa")).collect();
    let wt_ascii: Vec<u8> = wt.iter().map(|&a| AA_BYTES[usize::from(a)]).collect();
    let mut fused =
        build_synthetic_durbin_lse_fused(l, &wt, 20.0_f32, [-4.5, -1.0, -5.0, -1.0], 1.0_f32);
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 3,
        beta: 0.5,
    };
    let sig = fused.sigma_cal_ref_nats();

    let alt_64 = (usize::from(wt[64]) + 5) % 20;
    let mut mut_s65t_del238 = wt_ascii.clone();
    mut_s65t_del238[64] = AA_BYTES[alt_64];
    mut_s65t_del238.remove(237);

    let got_compound = score_pvvep07_indel_edit(&fused, &wt, &wt_ascii, &mut_s65t_del238);
    let del238_only = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (237, 238), b"");
    let cond_64 = fused.struct3d_cond_logits.as_ref().expect("cond")[64];
    let sub65_nats = f64::from(cond_64[alt_64]) - f64::from(cond_64[usize::from(wt[64])]);
    let exp_compound = (del238_only * sig + sub65_nats) / sig;
    assert!(
        (got_compound - exp_compound).abs() < 1e-6,
        "distant S65T:del238 mismatch: got={got_compound} exp={exp_compound}"
    );

    // 2. Distant compound `S65T:ins238W` (`min = 173 > 32`, `net_ins = 1`) proves exact additivity!
    let mut mut_s65t_ins238 = wt_ascii.clone();
    mut_s65t_ins238[64] = AA_BYTES[alt_64];
    mut_s65t_ins238.insert(237, b'W');
    let got_comp_ins = score_pvvep07_indel_edit(&fused, &wt, &wt_ascii, &mut_s65t_ins238);
    let ins238_only = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (237, 237), b"W");
    let exp_comp_ins = (ins238_only * sig + sub65_nats) / sig;
    assert!(
        (got_comp_ins - exp_comp_ins).abs() < 1e-6,
        "distant S65T:ins238W mismatch: got={got_comp_ins} exp={exp_comp_ins}"
    );

    // 3. Partial-coverage compound `folded-sub + unmodeled-IDR-del` both within `R` (`S65T:del237`
    //    with `F = [0..225), U = [225..260), R = 16`) AND local `min <= 32` (`S45T:del58` with
    //    `F = [0..50), U = [50..260), R = 3`) MUST score `S65T` / `S45T` cleanly without pulling
    //    the unmodeled IDR deletion into the folded core!
    let mut fused_pc = fused.clone();
    fused_pc.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 16,
        beta: 0.5,
    };
    fused_pc.alpha_3d[225..].fill(0.0);
    let got_pc_dist = score_pvvep07_indel_edit(&fused_pc, &wt, &wt_ascii, &mut_s65t_del238);
    assert!(
        (got_pc_dist - sub65_nats / fused_pc.sigma_cal_ref_nats()).abs() < 1e-10,
        "folded S65T + IDR del238 must NOT pull deletion into folded core: got={got_pc_dist} exp={}",
        sub65_nats / fused_pc.sigma_cal_ref_nats()
    );

    let mut fused_pc_loc = fused.clone();
    fused_pc_loc.alpha_3d[50..].fill(0.0);
    let alt_45 = (usize::from(wt[45]) + 3) % 20;
    let mut mut_s45t_del58 = wt_ascii.clone();
    mut_s45t_del58[45] = AA_BYTES[alt_45];
    mut_s45t_del58.remove(58);
    let cond_45 = fused_pc_loc.struct3d_cond_logits.as_ref().expect("cond")[45];
    let sub45_nats = f64::from(cond_45[alt_45]) - f64::from(cond_45[usize::from(wt[45])]);
    let got_pc_loc = score_pvvep07_indel_edit(&fused_pc_loc, &wt, &wt_ascii, &mut_s45t_del58);
    assert!(
        (got_pc_loc - sub45_nats / fused_pc_loc.sigma_cal_ref_nats()).abs() < 1e-10,
        "local S45T:del58 straddling boundary must NOT pull IDR deletion into core: got={got_pc_loc}"
    );

    // 4. N- vs C-terminal boundary-straddling tied-mismatch `delins` symmetry at `R == 0` and `R == 3`:
    //    `U = [0..30), F = [30..80)` with `(28, 31) -> "PQ"` vs C-term mirror `F = [0..50), U = [50..80)`
    //    with `(49, 52) -> "PQ"` both anchor on a modeled gap (`p_best_ev`), never omitting the gap at `R == 0`.
    let l_sym = 80usize;
    let wt_sym: Vec<u8> = (0..l_sym)
        .map(|i| u8::try_from(i % 20).expect("aa"))
        .collect();
    let mut f_n = build_synthetic_durbin_lse_fused(
        l_sym,
        &wt_sym,
        10.0_f32,
        [-5.0, -1.0, -5.0, -1.0],
        1.0_f32,
    );
    let mut f_c = f_n.clone();
    f_n.alpha_3d[..30].fill(0.0);
    f_c.alpha_3d[50..].fill(0.0);
    for hw in [0u8, 3] {
        f_n.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        f_c.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        let s_n = score_pvvep07_indel_edit_span_unified_mdi(&f_n, &wt_sym, (28, 31), b"PQ");
        let s_c = score_pvvep07_indel_edit_span_unified_mdi(&f_c, &wt_sym, (49, 52), b"PQ");
        assert!(
            s_n < -5.0 && s_c < -5.0,
            "both N/C boundary-straddling tied delins at hw={hw} must score modeled gap: s_n={s_n} s_c={s_c}"
        );
    }

    // 5. `L == 1` net-insertion `delins` (`(0, 1) + b"AG"`) cleanly returns `0.0` (no internal site).
    let wt1 = [0u8];
    let f1 = build_synthetic_durbin_lse_fused(1, &wt1, 10.0_f32, [-4.0, -1.0, -4.0, -1.0], 1.0_f32);
    assert_eq!(
        score_pvvep07_indel_edit_span_unified_mdi(&f1, &wt1, (0, 1), b"AG").to_bits(),
        0.0_f64.to_bits()
    );
}

fn brute_force_dual_del_and_subs_nats(
    fused: &Pvvep07FusedOutput,
    wt: &[u8],
    ds: usize,
    de: usize,
    subs: &[(usize, u8)],
) -> f64 {
    let l = wt.len();
    let s3d = fused.struct3d.as_ref().expect("s3d");
    let evo = fused.evo.as_ref().expect("evo");
    let t3 = f64::from(fused.s3d_potts_temp);
    let te = f64::from(fused.evo_potts_temp);
    let w3 = f64::from(fused.alpha_3d[0]);
    let we = f64::from(fused.beta_evo[0]);
    let all_alive = vec![true; l];
    let e_wt = brute_force_tower_potts_energy_nats(s3d, t3, w3, wt, &all_alive)
        + brute_force_tower_potts_energy_nats(evo, te, we, wt, &all_alive);
    let mut seq = wt.to_vec();
    let mut alive = vec![true; l];
    for slot in &mut alive[ds..de] {
        *slot = false;
    }
    for &(p, a) in subs {
        seq[p] = a;
    }
    let e_mut = brute_force_tower_potts_energy_nats(s3d, t3, w3, &seq, &alive)
        + brute_force_tower_potts_energy_nats(evo, te, we, &seq, &alive);
    let hmm = brute_force_tower_del_hmm_nats(s3d, &fused.alpha_3d, ds, de)
        + brute_force_tower_del_hmm_nats(evo, &fused.beta_evo, ds, de);
    hmm + (e_mut - e_wt)
}

#[test]
fn inv_w27_exact_potts_j_and_hopfield_brute_force_hamiltonian_oracle() {
    use super::indel_scoring::{IndelTransitionSimplex, score_pvvep07_indel_edit_span_unified_mdi};

    // Synthetic 2-tower Potts + Hopfield protein (`L = 16`, mismatched `T_3d = 1.314 != T_evo = 2.255`)
    let l = 16usize;
    let wt: Vec<u8> = (0..l)
        .map(|i| u8::try_from((i * 3 + 1) % 20).expect("aa"))
        .collect();
    let (w3, we) = (0.45_f32, 0.55_f32);
    let mut fused = build_wave27_coupled_dual_tower_fused(
        l,
        &wt,
        1.314_f32,
        2.255_f32,
        vec![w3; l],
        vec![we; l],
    );
    let sig = fused.sigma_cal_ref_nats();

    // (a) + (b): Pure deletion with `half_window = 1, 2, 3` (`|delta| = 1, 2, 3` shifts) matches
    // direct `O(L^2)` brute-force `E_full(S, x) - E_full(WT)` marginalized via `log_sum_exp` to `< 1e-10`!
    let (ds0, de0) = (6usize, 8usize);
    for hw in [1u8, 2, 3] {
        fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: hw,
            beta: 0.5,
        };
        let got_nats =
            score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (ds0, de0), b"") * sig;
        let r = isize::from(hw);
        let cands: Vec<f64> = (-r..=r)
            .map(|delta| {
                let ds = ds0.checked_add_signed(delta).expect("ds");
                let de = de0.checked_add_signed(delta).expect("de");
                let mut subs = Vec::new();
                if delta > 0 {
                    for t in 0..delta.cast_unsigned() {
                        subs.push((ds0 + t, wt[de0 + t]));
                    }
                } else if delta < 0 {
                    let k = (-delta).cast_unsigned();
                    for t in 0..k {
                        subs.push((de0 - k + t, wt[ds0 - k + t]));
                    }
                }
                brute_force_dual_del_and_subs_nats(&fused, &wt, ds, de, &subs)
            })
            .collect();
        let exp_nats = durbin_lse_ref(&cands);
        assert!(
            (got_nats - exp_nats).abs() < 1e-10,
            "pure del shift hw={hw} brute-force oracle mismatch: got={got_nats} exp={exp_nats}"
        );
    }

    // (c) Local `delins` (`del=2, ins=1` at `hw=0`, `del=1, ins=2` at `hw=0`) & coupled `sub + del`:
    fused.indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: 0,
        beta: 0.5,
    };
    let alt_a = (usize::from(wt[7]) + 4) % 20;
    let got_del2_ins1 =
        score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (6, 8), &[AA_BYTES[alt_a]]) * sig;
    let exp_del2_ins1 = brute_force_dual_del_and_subs_nats(
        &fused,
        &wt,
        6,
        7,
        &[(7, u8::try_from(alt_a).expect("a"))],
    );
    assert!((got_del2_ins1 - exp_del2_ins1).abs() < 1e-10);

    let (alt_b, alt_c) = ((usize::from(wt[6]) + 2) % 20, (usize::from(wt[6]) + 7) % 20);
    let got_del1_ins2 = score_pvvep07_indel_edit_span_unified_mdi(
        &fused,
        &wt,
        (6, 7),
        &[AA_BYTES[alt_b], AA_BYTES[alt_c]],
    ) * sig;
    let e_sub_ins2 = brute_force_dual_del_and_subs_nats(
        &fused,
        &wt,
        0,
        0,
        &[(6, u8::try_from(alt_c).expect("c"))],
    );
    let s3d = fused.struct3d.as_ref().expect("s3d");
    let evo = fused.evo.as_ref().expect("evo");
    let ins_hmm = f64::from(w3)
        * IndelTransitionSimplex::from_raw_logits(s3d.indel_hmm_logits[5]).ins_span_log_odds(1)
        + f64::from(we)
            * IndelTransitionSimplex::from_raw_logits(evo.indel_hmm_logits[5]).ins_span_log_odds(1);
    assert!((got_del1_ins2 - (ins_hmm + e_sub_ins2)).abs() < 1e-10);

    let alt_5 = (usize::from(wt[5]) + 6) % 20;
    let got_coupled = score_pvvep07_indel_edit_span_unified_mdi(
        &fused,
        &wt,
        (5, 8),
        &[AA_BYTES[alt_5], AA_BYTES[usize::from(wt[6])]],
    ) * sig;
    let exp_coupled = brute_force_dual_del_and_subs_nats(
        &fused,
        &wt,
        7,
        8,
        &[(5, u8::try_from(alt_5).expect("a"))],
    );
    assert!((got_coupled - exp_coupled).abs() < 1e-10);
}

#[test]
fn inv_w27_coupled_delta_nonzero_and_zero_weight_site_abstention() {
    use super::indel_scoring::score_pvvep07_indel_edit_span_unified_mdi;

    let l = 16usize;
    let wt: Vec<u8> = (0..l)
        .map(|i| u8::try_from((i * 3 + 1) % 20).expect("aa"))
        .collect();
    let w3 = 0.45_f32;
    let we = 0.55_f32;
    let mut fused = build_wave27_coupled_dual_tower_fused(
        l,
        &wt,
        1.314_f32,
        2.255_f32,
        vec![w3; l],
        vec![we; l],
    );
    // Guarantee a strong non-zero `M x D` coupling delta between substituted pos 5 and deleted pos 7
    let alt_5 = (usize::from(wt[5]) + 6) % 20;
    let wt_5 = usize::from(wt[5]);
    let wt_7 = usize::from(wt[7]);
    if let Some(s3d) = fused.struct3d.as_mut() {
        // Slot 3 at pos 5 is offset `+2` -> neighbor `7`, reciprocal slot 0 at pos 7
        let k = s3d.k_neighbors;
        s3d.j_ij[(5 * k + 3) * 400 + alt_5 * 20 + wt_7] += 1.5_f32;
        s3d.j_ij[(7 * k) * 400 + wt_7 * 20 + alt_5] += 1.5_f32;
        s3d.j_ij[(5 * k + 3) * 400 + wt_5 * 20 + wt_7] -= 1.5_f32;
        s3d.j_ij[(7 * k) * 400 + wt_7 * 20 + wt_5] -= 1.5_f32;
        fused.struct3d_cond_logits = Some(super::kernel_v2::compute_pvvep07_tower_cond_logits(
            s3d, &wt,
        ));
    }
    let sig = fused.sigma_cal_ref_nats();
    let got_coupled = score_pvvep07_indel_edit_span_unified_mdi(
        &fused,
        &wt,
        (5, 8),
        &[AA_BYTES[alt_5], AA_BYTES[usize::from(wt[6])]],
    ) * sig;
    let del7_only = score_pvvep07_indel_edit_span_unified_mdi(&fused, &wt, (7, 8), b"") * sig;
    let sub5_only = f64::from(w3)
        * (f64::from(fused.struct3d_cond_logits.as_ref().expect("c")[5][alt_5])
            - f64::from(fused.struct3d_cond_logits.as_ref().expect("c")[5][wt_5]))
        / f64::from(fused.s3d_potts_temp)
        + f64::from(we)
            * (f64::from(fused.evo_cond_logits.as_ref().expect("c")[5][alt_5])
                - f64::from(fused.evo_cond_logits.as_ref().expect("c")[5][wt_5]))
            / f64::from(fused.evo_potts_temp);
    assert!(
        (got_coupled - (del7_only + sub5_only)).abs() > 0.5,
        "coupled sub@5 + del@7 must differ significantly from naive uncoupled sum"
    );

    // Non-uniform `site_weights` + zero-weight site abstention (`w_q == 0.0` at pos 5):
    let mut alpha_nu: Vec<f32> = (0..l).map(|i| 0.2 + 0.04 * (i as f32)).collect();
    let mut beta_nu: Vec<f32> = (0..l).map(|i| 0.8 - 0.04 * (i as f32)).collect();
    alpha_nu[5] = 0.0;
    beta_nu[5] = 0.0;
    let fused_nu =
        build_wave27_coupled_dual_tower_fused(l, &wt, 1.314_f32, 2.255_f32, alpha_nu, beta_nu);
    let sig_nu = fused_nu.sigma_cal_ref_nats();
    let got_nu = score_pvvep07_indel_edit_span_unified_mdi(
        &fused_nu,
        &wt,
        (5, 8),
        &[AA_BYTES[alt_5], AA_BYTES[usize::from(wt[6])]],
    ) * sig_nu;
    let del7_nu = score_pvvep07_indel_edit_span_unified_mdi(&fused_nu, &wt, (7, 8), b"") * sig_nu;
    assert!(
        (got_nu - del7_nu).abs() < 1e-12,
        "zero-weight substituted site pos=5 must contribute strictly 0.0 (no M x D refund leak): got={got_nu} del7={del7_nu}"
    );
}
