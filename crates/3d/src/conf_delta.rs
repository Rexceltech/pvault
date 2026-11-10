//! States 1..M Conformational Variant Delta Codec (`pvault_3d::conf_delta`).
//!
//! Architecture & Invariants://! - States 1..M (Conformational Variants) encode only rigid-body segment anchor deltas +
//!   sparse bitmasked torsion deltas (`d_phi, d_psi, d_omega, d_chi`) relative to State 0.
//! - Circular angular deltas `d_theta = wrap(theta_var - theta_ref)` are mapped through
//!   `ZigZag` folding `(d << 1) ^ (d >> 15)` so small thermal fluctuations around 0 deg map to
//!   small non-negative integers `0, 1, 2...` and entropy-coded via `FrozenStaticCdfTables::cdf_torsion_delta`
//!   conditioned on `SecondaryStructure` (`Helix, Sheet, Loop, Turn`) using Reverse-Encode / Forward-Decode
//!   rANS discipline.

use crate::nerf::{AnchoredTorsionFrame, QuantizedResidueTorsion, RigidAnchor};
use pvault_codec::delta_codec::{
    read_varint_u16_from_tail, resolve_decode_luts, write_varint_u16_rev,
};
use pvault_codec::rans::{RansDecoder, RansEncoder};
use pvault_codec::tables::{FrozenStaticCdfTables, StaticDecodeLutTables};

/// ZigZag-folds a signed 16-bit circular angular delta `d in -32768..=32767` into `u16` (`0..=65535`).
#[inline]
#[must_use]
pub const fn zigzag_encode_i16(d: i16) -> u16 {
    ((d << 1) ^ (d >> 15)).cast_unsigned()
}

/// Unfolds a ZigZag-encoded `u16` back into a signed `i16` circular angular delta.
#[inline]
#[must_use]
pub const fn zigzag_decode_u16(z: u16) -> i16 {
    (z >> 1).cast_signed() ^ -(z & 1).cast_signed()
}

/// ZigZag-folded unsigned 16-bit circular angular delta (`0..=65535`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FoldedAngleDelta(pub u16);

impl FoldedAngleDelta {
    #[inline]
    #[must_use]
    pub const fn from_signed_delta(d: i16) -> Self {
        Self(zigzag_encode_i16(d))
    }

    #[inline]
    #[must_use]
    pub const fn to_signed_delta(self) -> i16 {
        zigzag_decode_u16(self.0)
    }
}

/// Sparse conformational delta transforming a reference `AnchoredTorsionFrame` (State 0)
/// into a variant `AnchoredTorsionFrame` (State $m \ge 1$).
#[derive(Clone, Debug, PartialEq)]
pub struct ConformationDelta {
    /// Updated rigid anchors for the variant conformation (`anchors.len() == ref_frame.anchors.len()`).
    pub variant_anchors: Vec<RigidAnchor>,
    /// Bitmask (`ceil(N / 8)` bytes) where bit `r % 8` of byte `r / 8` is `1` if residue `r`
    /// has non-zero torsion deltas relative to State 0.
    pub active_residue_mask: Vec<u8>,
    /// ZigZag-folded `(d_phi, d_psi, d_omega)` for each active residue (where bit in `active_residue_mask` is `1`).
    pub folded_backbone_deltas: Vec<[FoldedAngleDelta; 3]>,
    /// ZigZag-folded `d_chi` values for each active residue's sidechain $\chi$ angles.
    pub folded_chi_deltas: Vec<FoldedAngleDelta>,
}

impl ConformationDelta {
    /// Extracts a sparse `ConformationDelta` between `ref_frame` (State 0) and `var_frame` (State $m$).
    /// Any residue whose angular change is `<= tolerance_quant` (`0` for lossless quantized round-trip)
    /// is bitmasked off as `0`.
    pub fn extract(
        ref_frame: &AnchoredTorsionFrame,
        var_frame: &AnchoredTorsionFrame,
        tolerance_quant: u16,
    ) -> anyhow::Result<Self> {
        let n = ref_frame.len();
        if var_frame.len() != n {
            anyhow::bail!("Variant frame len {} != ref frame len {n}", var_frame.len());
        }

        let mut active_residue_mask = vec![0u8; n.div_ceil(8)];
        let mut folded_backbone_deltas = Vec::new();
        let mut folded_chi_deltas = Vec::new();

        for r in 0..n {
            let rt = &ref_frame.torsions[r];
            let vt = &var_frame.torsions[r];

            let d_phi = rt.phi.wrapping_delta_to(vt.phi);
            let d_psi = rt.psi.wrapping_delta_to(vt.psi);
            let d_omega = rt.omega.wrapping_delta_to(vt.omega);

            let ref_chis = ref_frame.chi_angles(r);
            let var_chis = var_frame.chi_angles(r);
            if ref_chis.len() != var_chis.len() {
                anyhow::bail!("Chi count mismatch at residue {r}");
            }

            let changed_bb = d_phi.unsigned_abs() > tolerance_quant
                || d_psi.unsigned_abs() > tolerance_quant
                || d_omega.unsigned_abs() > tolerance_quant;
            let changed_chi = ref_chis
                .iter()
                .zip(var_chis.iter())
                .any(|(&rc, &vc)| rc.wrapping_delta_to(vc).unsigned_abs() > tolerance_quant);

            if changed_bb || changed_chi {
                active_residue_mask[r >> 3] |= 1u8 << (r & 7);
                folded_backbone_deltas.push([
                    FoldedAngleDelta::from_signed_delta(d_phi),
                    FoldedAngleDelta::from_signed_delta(d_psi),
                    FoldedAngleDelta::from_signed_delta(d_omega),
                ]);
                for (&rc, &vc) in ref_chis.iter().zip(var_chis.iter()) {
                    folded_chi_deltas.push(FoldedAngleDelta::from_signed_delta(
                        rc.wrapping_delta_to(vc),
                    ));
                }
            }
        }

        Ok(Self {
            variant_anchors: var_frame.anchors.clone(),
            active_residue_mask,
            folded_backbone_deltas,
            folded_chi_deltas,
        })
    }

    /// Applies this `ConformationDelta` to `ref_frame` (State 0) to reconstruct the exact variant `AnchoredTorsionFrame`.
    pub fn apply(&self, ref_frame: &AnchoredTorsionFrame) -> anyhow::Result<AnchoredTorsionFrame> {
        let n = ref_frame.len();
        let mut torsions: Vec<QuantizedResidueTorsion> = Vec::with_capacity(n);
        let mut chi_slab = ref_frame.chi_slab.clone();

        let mut bb_idx = 0usize;
        let mut chi_delta_idx = 0usize;

        for r in 0..n {
            let rt = ref_frame.torsions[r];
            let is_active = (self.active_residue_mask[r >> 3] & (1u8 << (r & 7))) != 0;
            if is_active {
                let [z_phi, z_psi, z_omega] = *self
                    .folded_backbone_deltas
                    .get(bb_idx)
                    .ok_or_else(|| anyhow::anyhow!("Backbone delta underrun at residue {r}"))?;
                bb_idx += 1;

                let phi = rt.phi.apply_signed_delta(z_phi.to_signed_delta());
                let psi = rt.psi.apply_signed_delta(z_psi.to_signed_delta());
                let omega = rt.omega.apply_signed_delta(z_omega.to_signed_delta());

                let phi_rad = phi.to_radians();
                let psi_rad = psi.to_radians();
                let ss = crate::nerf::classify_secondary_structure(phi_rad, psi_rad);
                let packed_meta = rt.packed_meta.with_secondary_structure(ss);
                let rama_basin = crate::nerf::quantize_rama_basin(phi_rad, psi_rad);

                let chi_start = ref_frame.chi_offsets[r] as usize;
                let chi_count = rt.chi_mask().count();
                for c_off in 0..chi_count {
                    let z_chi = *self
                        .folded_chi_deltas
                        .get(chi_delta_idx)
                        .ok_or_else(|| anyhow::anyhow!("Chi delta underrun at residue {r}"))?;
                    chi_delta_idx += 1;
                    chi_slab[chi_start + c_off] =
                        chi_slab[chi_start + c_off].apply_signed_delta(z_chi.to_signed_delta());
                }

                torsions.push(QuantizedResidueTorsion {
                    phi,
                    psi,
                    omega,
                    packed_meta,
                    rama_basin,
                });
            } else {
                torsions.push(rt);
            }
        }

        Ok(AnchoredTorsionFrame {
            anchors: self.variant_anchors.clone(),
            torsions,
            chi_offsets: ref_frame.chi_offsets.clone(),
            chi_slab,
            bond_residuals: ref_frame.bond_residuals.clone(),
            quality_q: ref_frame.quality_q.clone(),
        })
    }

    /// Encodes this `ConformationDelta` into a self-contained headerless rANS bitstream using
    /// `FrozenStaticCdfTables::cdf_torsion_delta` conditioned on `ref_frame`'s per-residue
    /// `SecondaryStructure` (`Helix, Sheet, Loop, Turn`).
    #[must_use]
    pub fn encode_rans(
        &self,
        tables: &FrozenStaticCdfTables,
        ref_frame: &AnchoredTorsionFrame,
    ) -> Vec<u8> {
        let anchor_bytes: &[u8] = bytemuck::cast_slice(&self.variant_anchors);
        let mut out =
            Vec::with_capacity(8 + anchor_bytes.len() + self.active_residue_mask.len() + 32);

        debug_assert!(u16::try_from(self.variant_anchors.len()).is_ok());
        debug_assert!(u16::try_from(self.active_residue_mask.len()).is_ok());
        #[expect(
            clippy::cast_possible_truncation,
            reason = "variant_anchors count and active_residue_mask byte length fit in u16"
        )]
        let (num_anchors, mask_len) = (
            self.variant_anchors.len() as u16,
            self.active_residue_mask.len() as u16,
        );
        out.extend_from_slice(&num_anchors.to_le_bytes());
        out.extend_from_slice(&mask_len.to_le_bytes());
        out.extend_from_slice(anchor_bytes);
        out.extend_from_slice(&self.active_residue_mask);

        if self.folded_backbone_deltas.is_empty() {
            return out;
        }

        // Collect flat list of (ss_idx, folded_u16) in forward order, then reverse-encode via rANS
        let mut symbols: Vec<(usize, u16)> = Vec::with_capacity(
            self.folded_backbone_deltas.len() * 3 + self.folded_chi_deltas.len(),
        );
        let mut overflow_rev: Vec<u8> = Vec::new();

        let mut bb_idx = 0usize;
        let mut chi_idx = 0usize;
        for r in 0..ref_frame.len() {
            if (self.active_residue_mask[r >> 3] & (1u8 << (r & 7))) != 0 {
                let ss = ref_frame.torsions[r].secondary_structure().as_usize();
                let [zp, zps, zw] = self.folded_backbone_deltas[bb_idx];
                bb_idx += 1;
                for z in [zp.0, zps.0, zw.0] {
                    if z >= 63 {
                        write_varint_u16_rev(&mut overflow_rev, z - 63);
                    }
                    symbols.push((ss, z));
                }
                let chi_count = ref_frame.torsions[r].chi_mask().count();
                for _ in 0..chi_count {
                    let zc = self.folded_chi_deltas[chi_idx].0;
                    chi_idx += 1;
                    if zc >= 63 {
                        write_varint_u16_rev(&mut overflow_rev, zc - 63);
                    }
                    symbols.push((ss, zc));
                }
            }
        }

        let mut enc = RansEncoder::with_capacity(symbols.len());
        for &(ss, z) in symbols.iter().rev() {
            let sym = (z as usize).min(63);
            enc.put(&tables.cdf_torsion_delta[ss], sym);
        }
        enc.finish_into(&mut out);
        for &b in overflow_rev.iter().rev() {
            out.push(b);
        }
        out
    }

    /// Decodes a `ConformationDelta` from its headerless rANS bitstream in a single forward pass.
    pub fn decode_rans(
        tables: &FrozenStaticCdfTables,
        ref_frame: &AnchoredTorsionFrame,
        record: &[u8],
    ) -> anyhow::Result<Self> {
        let luts = resolve_decode_luts(tables);
        Self::decode_rans_with_lut(tables, &luts, ref_frame, record)
    }

    /// Counts the number of active hinge residues (`POPCNT` of `active_residue_mask`) directly
    /// from the unencoded header prefix of a `ConformationDelta` record in $O(\text{mask\_len})$
    /// with **zero heap allocation and zero rANS decoding**.
    pub fn active_residue_count_from_bytes(record: &[u8]) -> anyhow::Result<u32> {
        if record.len() < 4 {
            anyhow::bail!("ConformationDelta record too short (< 4B)");
        }
        let num_anchors = u16::from_le_bytes([record[0], record[1]]) as usize;
        let mask_len = u16::from_le_bytes([record[2], record[3]]) as usize;
        let anchor_byte_len = num_anchors * core::mem::size_of::<RigidAnchor>();
        let header_end = 4 + anchor_byte_len + mask_len;
        let mask_slice = record
            .get(4 + anchor_byte_len..header_end)
            .ok_or_else(|| anyhow::anyhow!("ConformationDelta truncated in header/mask"))?;
        Ok(mask_slice.iter().map(|b| b.count_ones()).sum())
    }

    /// Decodes a `ConformationDelta` from its headerless rANS bitstream using precomputed $O(1)$
    /// 12-bit rANS decode slot LUTs.
    pub fn decode_rans_with_lut(
        tables: &FrozenStaticCdfTables,
        luts: &StaticDecodeLutTables,
        ref_frame: &AnchoredTorsionFrame,
        record: &[u8],
    ) -> anyhow::Result<Self> {
        if record.len() < 4 {
            anyhow::bail!("ConformationDelta record too short (< 4B)");
        }
        let num_anchors = u16::from_le_bytes([record[0], record[1]]) as usize;
        let mask_len = u16::from_le_bytes([record[2], record[3]]) as usize;

        let anchor_byte_len = num_anchors * core::mem::size_of::<RigidAnchor>();
        let header_end = 4 + anchor_byte_len + mask_len;
        if record.len() < header_end {
            anyhow::bail!("ConformationDelta truncated in header/mask");
        }

        let mut variant_anchors = vec![
            RigidAnchor {
                n: [0.0; 3],
                ca: [0.0; 3],
                c: [0.0; 3],
            };
            num_anchors
        ];
        bytemuck::cast_slice_mut(&mut variant_anchors)
            .copy_from_slice(&record[4..4 + anchor_byte_len]);
        let active_residue_mask = record[4 + anchor_byte_len..header_end].to_vec();

        let active_count: usize = active_residue_mask
            .iter()
            .map(|b| b.count_ones() as usize)
            .sum();
        if active_count == 0 {
            return Ok(Self {
                variant_anchors,
                active_residue_mask,
                folded_backbone_deltas: Vec::new(),
                folded_chi_deltas: Vec::new(),
            });
        }

        let rans_slice = &record[header_end..];
        let mut dec = RansDecoder::new(rans_slice)?;
        let mut varint_tail = rans_slice.len();

        let mut folded_backbone_deltas = Vec::with_capacity(active_count);
        let mut folded_chi_deltas = Vec::new();

        for r in 0..ref_frame.len() {
            if (active_residue_mask[r >> 3] & (1u8 << (r & 7))) != 0 {
                let ss = ref_frame.torsions[r].secondary_structure().as_usize();
                let model = &tables.cdf_torsion_delta[ss];
                let lut = &luts.lut_torsion_delta[ss];
                let mut bb = [FoldedAngleDelta::default(); 3];
                for slot in &mut bb {
                    let sym = dec.get_with_lut(model, lut)?;
                    let raw = if sym == 63 {
                        let excess = read_varint_u16_from_tail(rans_slice, &mut varint_tail)?;
                        63u16.saturating_add(excess)
                    } else {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "rANS torsion symbol index is bounded to 0..63 (< 65536)"
                        )]
                        let sym_u16 = sym as u16;
                        sym_u16
                    };
                    *slot = FoldedAngleDelta(raw);
                }
                folded_backbone_deltas.push(bb);

                let chi_count = ref_frame.torsions[r].chi_mask().count();
                for _ in 0..chi_count {
                    let sym = dec.get_with_lut(model, lut)?;
                    let val = if sym == 63 {
                        let excess = read_varint_u16_from_tail(rans_slice, &mut varint_tail)?;
                        63u16.saturating_add(excess)
                    } else {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "rANS torsion symbol index is bounded to 0..63 (< 65536)"
                        )]
                        let sym_u16 = sym as u16;
                        sym_u16
                    };
                    folded_chi_deltas.push(FoldedAngleDelta(val));
                }
            }
        }

        Ok(Self {
            variant_anchors,
            active_residue_mask,
            folded_backbone_deltas,
            folded_chi_deltas,
        })
    }
}
