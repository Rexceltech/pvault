//! Comprehensive unit tests for `PVVEP04` clean-break dual-tower wire format, frozen
//! `Struct3dTowerV2` (partner chains, cofactors, `closure_3d`, Potts quarantine), `EvoTowerV4`
//! (5-shell Hellinger, cross-shell JSD/ΔH, Discrete-Γ4 CTMC skip, Clade skip, Boltzmann-LOO +
//! `E_ind` skip with post-hoc `boltz_wt_gamma0`, low-rank `r=8` bilinear local `J_ij`, Global
//! Rank-8 Hopfield mode, optional Arm B `GaussDCA` skip), 5-shell `C3dGatedAdditiveCons` late
//! fusion, exact single/multi-mutant Hopfield epistasis, and `S2` thermodynamic indels.

use super::*;
use crate::epistasis::GaussDcaPairRecord;

const AA_BYTES: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

struct SyntheticV4Fixture {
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
    shells: [Vec<u8>; NUM_PHYLO_SHELLS_V4],
    scalars: Vec<f32>,
    has_msa: Vec<bool>,
    tkf91_f16: Vec<u16>,
    clade_jump: Vec<u8>,
    clade_depth: Vec<u8>,
    b4_f16: Vec<u16>,
    b16_f16: Vec<u16>,
    eind_f16: Vec<u16>,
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
            .push(u8::try_from(pos % 7).unwrap_or(0) | PVVEP04_INDEL_SS_CA_BRIDGE_VALID_BIT);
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
    }
}

impl SyntheticV4Fixture {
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
            for a in 0..20 {
                clade_jump.push(u8::try_from((pos * 7 + a * 11) % 200 + 20).unwrap_or(100));
                clade_depth.push(u8::try_from((pos * 5 + a * 13) % 200 + 10).unwrap_or(100));
                let centered = (((pos * 3 + a * 7) % 20) as f32) - 9.5_f32;
                b4_f16.push(f32_to_f16_bits(0.35_f32 * centered));
                b16_f16.push(f32_to_f16_bits(0.22_f32 * centered));
                eind_f16.push(f32_to_f16_bits(-0.25_f32 * centered));
            }
            let aa = u8::try_from(pos % 20).unwrap_or(0);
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
    ) -> Pvvep04ProteinInput<'_> {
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
        let s3d_extra = s3d.map(|_| Pvvep04Struct3dExtra {
            cofactor_class_mask_u16: Some(&self.cofactor_mask),
            cofactor_geom_f16: Some(&self.cofactor_geom_f16),
            closure_3d_f16: Some(&self.closure_3d_f16),
            indel_ss_class_u8: Some(&self.indel_ss_class),
            partners: include_partners.then_some(Pvvep04PartnerInput {
                coords_n_ca_c_o_f32: &self.partner_coords,
                coord_mask_u8: &self.partner_cmask_u8,
                partner_meta_u32: &self.partner_meta,
            }),
        });
        let evo_msa = include_msa.then_some(Pvvep04EvoMsaInput {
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
            gauss_dca: include_gauss_dca.then_some(Pvvep04GaussDcaCsr {
                row_offsets: &self.dca_row_offsets,
                base_offset: 0,
                edge_dst: &self.dca_edge_dst,
                edge_frob_f16: &self.dca_edge_frob_f16,
                is_window_local: true,
            }),
            gauss_dca_j_pairs: include_gauss_dca.then_some(self.dca_j_pairs.as_slice()),
            has_gauss_dca: include_gauss_dca,
        });
        Pvvep04ProteinInput {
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

fn assert_v4_tower_invariants(out: &Pvvep04TowerOutput, expect_hopfield_rank: usize) {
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
fn brute_force_tower_energy(out: &Pvvep04TowerOutput, seq: &[u8]) -> f64 {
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

#[test]
fn pvvep04_header_and_payload_validation_fail_closed() {
    // 1. Dual-tower Arm A & Arm B synthetic buffers validate cleanly.
    for arm_b in [false, true] {
        let buf = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
            num_members_3d: 2,
            num_members_evo: 2,
            evo_use_gauss_dca_skip: arm_b,
            seed: if arm_b { 0xB00B } else { 0xA00A },
            ..SyntheticPvvep04Spec::default()
        });
        let proof = validate_pvvep04_bytes(buf.as_bytes()).expect("valid PVVEP04");
        let view = Pvvep04WeightsView::from_validated_bytes(buf.as_bytes(), proof).expect("view");
        assert_eq!(view.config().flags.evo_use_gauss_dca_skip(), arm_b);
        assert_eq!(view.num_members_3d(), 2);
        assert_eq!(view.num_members_evo(), 2);
        assert!(matches!(
            validate_pvvep_any_bytes(buf.as_bytes()).expect("unified V4"),
            PvvepAnyWeightsProof::V4(_)
        ));
    }

    // 2. Clean-break: legacy `PVVEP02` magic is rejected fail-closed while `PVVEP01` still opens.
    let v1_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 123);
    assert!(matches!(
        validate_pvvep_any_bytes(v1_buf.as_bytes()).expect("PVVEP01 untouched"),
        PvvepAnyWeightsProof::V1(_)
    ));
    let mut legacy_v2 = vec![0u8; 512];
    legacy_v2[..8].copy_from_slice(b"PVVEP02\0");
    assert!(matches!(
        validate_pvvep_any_bytes(&legacy_v2),
        Err(PvvepError::InvalidMagic(_))
    ));

    // 3. Corrupt header CRC-32C, payload CRC-32C, unknown flags, non-zero reserved, aux_exported != 0.
    let base = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec::default());

    let mut bad_hcrc = base.as_bytes().to_vec();
    bad_hcrc[68] ^= 0xFF;
    let bad_hcrc = AlignedPvvepBuf::from_slice(&bad_hcrc);
    assert!(matches!(
        validate_pvvep04_bytes(bad_hcrc.as_bytes()),
        Err(PvvepError::HeaderCrcMismatch { .. })
    ));

    let mut bad_flags = base.as_bytes().to_vec();
    let f = u32::from_le_bytes([bad_flags[12], bad_flags[13], bad_flags[14], bad_flags[15]]) | 0x08;
    bad_flags[12..16].copy_from_slice(&f.to_le_bytes());
    let hc = compute_pvvep04_header_crc32c(&bad_flags[..PVVEP04_HEADER_BYTES]);
    bad_flags[68..72].copy_from_slice(&hc.to_le_bytes());
    let bad_flags = AlignedPvvepBuf::from_slice(&bad_flags);
    assert!(matches!(
        validate_pvvep04_bytes(bad_flags.as_bytes()),
        Err(PvvepError::UnsupportedFlags(_))
    ));

    let mut bad_res = base.as_bytes().to_vec();
    bad_res[400] = 1;
    let hc_res = compute_pvvep04_header_crc32c(&bad_res[..PVVEP04_HEADER_BYTES]);
    bad_res[68..72].copy_from_slice(&hc_res.to_le_bytes());
    let bad_res = AlignedPvvepBuf::from_slice(&bad_res);
    assert!(matches!(
        validate_pvvep04_bytes(bad_res.as_bytes()),
        Err(PvvepError::NonZeroReservedBytes)
    ));

    // s3d_aux_exported offset = 104 + 15*4 = 164
    let mut bad_s3d_aux = base.as_bytes().to_vec();
    bad_s3d_aux[164..168].copy_from_slice(&1u32.to_le_bytes());
    let hc_aux = compute_pvvep04_header_crc32c(&bad_s3d_aux[..PVVEP04_HEADER_BYTES]);
    bad_s3d_aux[68..72].copy_from_slice(&hc_aux.to_le_bytes());
    let bad_s3d_aux = AlignedPvvepBuf::from_slice(&bad_s3d_aux);
    assert!(matches!(
        validate_pvvep04_bytes(bad_s3d_aux.as_bytes()),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));

    // evo_aux_exported offset = 184 + 17*4 = 252
    let mut bad_evo_aux = base.as_bytes().to_vec();
    bad_evo_aux[252..256].copy_from_slice(&1u32.to_le_bytes());
    let hc_eaux = compute_pvvep04_header_crc32c(&bad_evo_aux[..PVVEP04_HEADER_BYTES]);
    bad_evo_aux[68..72].copy_from_slice(&hc_eaux.to_le_bytes());
    let bad_evo_aux = AlignedPvvepBuf::from_slice(&bad_evo_aux);
    assert!(matches!(
        validate_pvvep04_bytes(bad_evo_aux.as_bytes()),
        Err(PvvepError::AuxHeadsExportedNotZero(1))
    ));

    // Payload corruption triggers PayloadCrcMismatch.
    let mut bad_pay = base.as_bytes().to_vec();
    bad_pay[PVVEP04_HEADER_BYTES + 16] ^= 0x55;
    let bad_pay = AlignedPvvepBuf::from_slice(&bad_pay);
    assert!(matches!(
        validate_pvvep04_bytes(bad_pay.as_bytes()),
        Err(PvvepError::PayloadCrcMismatch { .. })
    ));
}

#[test]
fn pvvep04_struct3d_and_evo_arm_a_and_arm_b_forward_invariants() {
    let fix = SyntheticV4Fixture::new(28, 8);

    // Arm A (2 members) and Arm B (2 members) dual-tower forward checks.
    for arm_b in [false, true] {
        let buf = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
            num_members_3d: 2,
            num_members_evo: 2,
            evo_use_gauss_dca_skip: arm_b,
            evo_hopfield_rank: 8,
            seed: if arm_b { 77 } else { 55 },
            ..SyntheticPvvep04Spec::default()
        });
        let view = Pvvep04WeightsView::from_bytes(buf.as_bytes()).expect("view");
        let input = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
        let mut scratch = Pvvep04Scratch::new();

        let s3d = run_pvvep04_struct3d_forward(&view, &input, &mut scratch).expect("s3d");
        assert_v4_tower_invariants(&s3d, 0);

        let evo =
            run_pvvep04_evo_forward(&view, &input, Some(&fix.wt_aa), &mut scratch).expect("evo");
        // 2 members * rank 8 = concatenated rank 16.
        assert_v4_tower_invariants(&evo, 16);
    }

    // Arm B `GaussDCA` skip visibly modifies `J_ij` on matched pairs vs `has_gauss_dca = false`.
    let buf_b = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        seed: 99,
        ..SyntheticPvvep04Spec::default()
    });
    let view_b = Pvvep04WeightsView::from_bytes(buf_b.as_bytes()).expect("view_b");
    let mut scratch = Pvvep04Scratch::new();
    let in_with_dca = fix.as_input(PvvepStructureModality::None, false, true, true);
    let in_no_dca = fix.as_input(PvvepStructureModality::None, false, true, false);
    let evo_dca = run_pvvep04_evo_forward(&view_b, &in_with_dca, Some(&fix.wt_aa), &mut scratch)
        .expect("arm_b with dca");
    let evo_nodca = run_pvvep04_evo_forward(&view_b, &in_no_dca, Some(&fix.wt_aa), &mut scratch)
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
fn pvvep04_boltz_wt_gamma0_wt_free_vs_calibrated() {
    let fix = SyntheticV4Fixture::new(24, 0);
    let buf_zero = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        boltz_wt_gamma0: 0.0,
        seed: 314,
        ..SyntheticPvvep04Spec::default()
    });
    let buf_pos = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        boltz_wt_gamma0: 0.5,
        seed: 314,
        ..SyntheticPvvep04Spec::default()
    });
    let view_zero = Pvvep04WeightsView::from_bytes(buf_zero.as_bytes()).expect("view_zero");
    let view_pos = Pvvep04WeightsView::from_bytes(buf_pos.as_bytes()).expect("view_pos");
    let input = fix.as_input(PvvepStructureModality::None, false, true, false);
    let mut scratch = Pvvep04Scratch::new();

    // When `boltz_wt_gamma0 == 0.0`, `wt_aa` has zero effect on `EvoTowerV4` outputs (zero WT leak).
    let alt_wt: Vec<u8> = fix.wt_aa.iter().map(|&a| (a + 7) % 20).collect();
    let e_wt1 =
        run_pvvep04_evo_forward(&view_zero, &input, Some(&fix.wt_aa), &mut scratch).expect("e1");
    let e_wt2 =
        run_pvvep04_evo_forward(&view_zero, &input, Some(&alt_wt), &mut scratch).expect("e2");
    assert_eq!(e_wt1.h_i, e_wt2.h_i, "gamma0=0 must be strictly WT-free");

    // When `boltz_wt_gamma0 > 0.0`, `h_i` changes cleanly relative to `gamma0 == 0.0`.
    let e_pos =
        run_pvvep04_evo_forward(&view_pos, &input, Some(&fix.wt_aa), &mut scratch).expect("epos");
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
fn pvvep04_exact_hopfield_single_and_multi_mutant_energy_identity() {
    let fix = SyntheticV4Fixture::new(26, 4);
    let buf = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 2,
        num_members_evo: 2,
        evo_use_gauss_dca_skip: true,
        evo_hopfield_rank: 8,
        seed: 2026,
        ..SyntheticPvvep04Spec::default()
    });
    let view = Pvvep04WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let input = fix.as_input(PvvepStructureModality::AlphaFold, true, true, true);
    let mut scratch = Pvvep04Scratch::new();

    let fused = infer_pvvep04(&view, &input, &fix.wt_aa, &mut scratch).expect("fused");
    let evo = fused.evo.as_ref().expect("evo tower");
    let s3d = fused.struct3d.as_ref().expect("s3d tower");

    // 1. Tower-level single-mutant exactness vs brute force.
    let e_evo_wt = brute_force_tower_energy(evo, &fix.wt_aa);
    let sde_evo = score_pvvep04_tower_single_delta_e(evo, &fix.wt_aa);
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
    let fast_evo_multi = score_pvvep04_tower_multi_mutant_unscaled(evo, &fix.wt_aa, &muts);
    assert!(
        (exact_evo_multi - fast_evo_multi).abs() < 2e-4,
        "multi-mut Evo+Hopfield mismatch: exact={exact_evo_multi} fast={fast_evo_multi}"
    );

    // 3. Fused dual-tower multi-mutant order independence and exact weighted formula.
    let single_de = score_pvvep04_single_mutant(&fused, &fix.wt_aa);
    let m1 = score_pvvep04_multi_mutant(&fused, &fix.wt_aa, &single_de, &muts);
    let muts_rev = vec![muts[2], muts[0], muts[1]];
    let m2 = score_pvvep04_multi_mutant(&fused, &fix.wt_aa, &single_de, &muts_rev);
    assert!((m1 - m2).abs() < 1e-6, "order mismatch: {m1} vs {m2}");

    // Verify fused single-mut equals weighted RMS-scaled tower single-muts.
    let sde_s3d = score_pvvep04_tower_single_delta_e(s3d, &fix.wt_aa);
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
fn pvvep04_5shell_conservation_fusion_weights() {
    let fix = SyntheticV4Fixture::new(16, 0);
    let input = fix.as_input(PvvepStructureModality::Experimental, false, true, false);
    let cfg = Pvvep04FusionConfig::default();
    let c3d = vec![1.0_f32; fix.seq_len];
    let shell_cons = compute_v4_shell_conservation(fix.seq_len, input.evo_msa.as_ref());

    // No MSA => w_3d = 1, w_evo = 0.
    let (w3_no, we_no) =
        compute_v4_c3d_gated_additive_cons_weights(fix.seq_len, &c3d, &shell_cons, 0.0, false, cfg);
    assert!(w3_no.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(we_no.iter().all(|&v| v == 0.0));

    // With 5-shell MSA + 3D => both towers positive, higher shell conservation increases Evo weight.
    let (w3, we) = compute_v4_c3d_gated_additive_cons_weights(
        fix.seq_len,
        &c3d,
        &shell_cons,
        128.0,
        true,
        cfg,
    );
    assert!(w3.iter().all(|&v| v > 0.0 && v <= 1.0));
    assert!(we.iter().all(|&v| v > 0.0));
    let low_cons = vec![0.1_f32; fix.seq_len];
    let high_cons = vec![0.9_f32; fix.seq_len];
    let (_, we_lo) =
        compute_v4_c3d_gated_additive_cons_weights(fix.seq_len, &c3d, &low_cons, 128.0, true, cfg);
    let (_, we_hi) =
        compute_v4_c3d_gated_additive_cons_weights(fix.seq_len, &c3d, &high_cons, 128.0, true, cfg);
    assert!(
        we_hi[0] > we_lo[0],
        "higher conservation must boost Evo weight"
    );
}

#[test]
fn pvvep04_s2_thermodynamic_indel_invariants() {
    let fix = SyntheticV4Fixture::new(28, 4);
    let buf = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        indel_reg_half_win: 3,
        indel_reg_beta: 0.5,
        seed: 9001,
        ..SyntheticPvvep04Spec::default()
    });
    let view = Pvvep04WeightsView::from_bytes(buf.as_bytes()).expect("view");
    let input = fix.as_input(PvvepStructureModality::Experimental, true, true, true);
    let mut scratch = Pvvep04Scratch::new();
    let fused = infer_pvvep04(&view, &input, &fix.wt_aa, &mut scratch).expect("fused");
    let single_de = score_pvvep04_single_mutant(&fused, &fix.wt_aa);

    // 1. Identity invariant: mut == wt => 0.0.
    let s_id =
        score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &fix.wt_ascii);
    assert_eq!(s_id.to_bits(), 0.0_f64.to_bits());

    // 2. Equal-length multi-substitution matches `score_pvvep04_multi_mutant` bit-identically.
    let mut eq_mut = fix.wt_ascii.clone();
    let alt_a = (usize::from(fix.wt_aa[4]) + 3) % 20;
    let alt_b = (usize::from(fix.wt_aa[17]) + 5) % 20;
    eq_mut[4] = AA_BYTES[alt_a];
    eq_mut[17] = AA_BYTES[alt_b];
    let s_eq = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &eq_mut);
    let s_mm = score_pvvep04_multi_mutant(
        &fused,
        &fix.wt_aa,
        &single_de,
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
    let s_del1 = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &del1);
    assert!(s_del1.is_finite() && s_del1 != 0.0);

    let mut del3 = Vec::new();
    del3.extend_from_slice(&fix.wt_ascii[..10]);
    del3.extend_from_slice(&fix.wt_ascii[13..]);
    let s_del3 = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &del3);
    assert!(s_del3.is_finite() && (s_del3 - s_del1).abs() > 1e-6);

    let del_cterm = &fix.wt_ascii[..fix.seq_len - 2];
    let s_cterm =
        score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, del_cterm);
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
    let s_ins_aa = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &ins_aa);
    let s_ins_ww = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &ins_ww);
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
    let s_delins = score_pvvep04_indel_edit(&fused, &fix.wt_aa, &single_de, &fix.wt_ascii, &delins);
    assert!(s_delins.is_finite());
}

#[test]
fn pvvep04_fail_closed_rejects_invalid_ctmc_hopfield_signs_and_oversized_file() {
    use super::format_v2::{
        RawPvvep04Header, compute_pvvep04_header_crc32c, validate_pvvep04_bytes,
    };
    use super::types::{PVVEP04_HEADER_BYTES, PVVEP04_MAX_FILE_BYTES};
    use crate::sha256::Sha256Hasher;

    let base = build_synthetic_pvvep04_buf(SyntheticPvvep04Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        evo_use_gauss_dca_skip: true,
        seed: 0x5EED_BAD1,
        ..SyntheticPvvep04Spec::default()
    });
    let view = Pvvep04WeightsView::from_bytes(base.as_bytes()).expect("valid base");
    let evo = view.evo_member(0).expect("evo member 0");
    let base_ptr = base.as_bytes().as_ptr() as usize;

    let rehash = |bytes: &mut [u8]| {
        let payload_crc = crc32c::crc32c(&bytes[PVVEP04_HEADER_BYTES..]);
        let mut sha = Sha256Hasher::new();
        sha.update(&bytes[PVVEP04_HEADER_BYTES..]);
        let payload_sha = sha.finalize_raw();
        let mut hdr: RawPvvep04Header =
            bytemuck::pod_read_unaligned(&bytes[..PVVEP04_HEADER_BYTES]);
        hdr.payload_crc32c = payload_crc;
        hdr.payload_sha256 = payload_sha;
        bytes[..PVVEP04_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        let hdr_crc = compute_pvvep04_header_crc32c(&bytes[..PVVEP04_HEADER_BYTES]);
        hdr.header_crc32c = hdr_crc;
        bytes[..PVVEP04_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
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
        validate_pvvep04_bytes(bad_pi_zero.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
    let bad_pi_neg = corrupt_f32(evo.hetero_ctmc_skip.ctmc_pi, -0.05);
    assert!(matches!(
        validate_pvvep04_bytes(bad_pi_neg.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 2. ctmc_lambda > 1e-5 must fail closed.
    let bad_lam = corrupt_f32(evo.hetero_ctmc_skip.ctmc_lambda, 0.25);
    assert!(matches!(
        validate_pvvep04_bytes(bad_lam.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 3. ctmc_gamma_rates <= 0.0 must fail closed.
    let bad_gamma = corrupt_f32(evo.hetero_ctmc_skip.ctmc_gamma_rates, 0.0);
    assert!(matches!(
        validate_pvvep04_bytes(bad_gamma.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 4. hopfield_gamma < 0.0 must fail closed.
    let bad_hop = corrupt_f32(evo.hopfield_head.hopfield_gamma, -0.01);
    assert!(matches!(
        validate_pvvep04_bytes(bad_hop.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));

    // 5. Oversized > 16 MiB file must fail closed.
    let mut raw_big = vec![0_u8; PVVEP04_MAX_FILE_BYTES + 64];
    raw_big[..base.as_bytes().len()].copy_from_slice(base.as_bytes());
    let mut hdr_big: RawPvvep04Header =
        bytemuck::pod_read_unaligned(&raw_big[..PVVEP04_HEADER_BYTES]);
    hdr_big.header_crc32c = compute_pvvep04_header_crc32c(&raw_big[..PVVEP04_HEADER_BYTES]);
    raw_big[..PVVEP04_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr_big));
    let oversized = AlignedPvvepBuf::from_slice(&raw_big);
    assert!(matches!(
        validate_pvvep04_bytes(oversized.as_bytes()),
        Err(PvvepError::InvalidDimensions(_))
    ));
}
