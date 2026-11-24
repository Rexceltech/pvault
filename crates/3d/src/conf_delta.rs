//! States 1..M Conformational Variant Delta Codec (`pvault_3d::conf_delta`).
//!
//! Architecture & Invariants://! - States 1..M (Conformational Variants) encode only rigid-body segment anchor deltas +
//!   sparse bitmasked torsion deltas (`d_phi, d_psi, d_omega, d_chi`) relative to State 0.
//! - Circular angular deltas `d_theta = wrap(theta_var - theta_ref)` are mapped through
//!   `ZigZag` folding `(d << 1) ^ (d >> 15)` so small thermal fluctuations around 0 deg map to
//!   small non-negative integers `0, 1, 2...` and entropy-coded via `FrozenStaticCdfTables::cdf_torsion_delta`
//!   conditioned on `SecondaryStructure` (`Helix, Sheet, Loop, Turn`) using Reverse-Encode / Forward-Decode
//!   rANS discipline.

use crate::nerf::{
    AnchoredTorsionFrame, PolymerGapRun, QuantizedAngle, QuantizedResidueTorsion, RigidAnchor,
    validate_anchor_and_gap_schedule,
};
use bytemuck::Zeroable;
use pvault_codec::delta_codec::{
    read_varint_u16_from_tail, resolve_decode_luts, write_varint_u16_rev,
};
use pvault_codec::rans::{RansDecoder, RansEncoder};
use pvault_codec::tables::{FrozenStaticCdfTables, StaticDecodeLutTables};

const DELTA_MASK_FLAG_HAS_VARIANT_BREAKS: u16 = 0x8000;
/// Flag bit 14: delta was encoded against out-of-band [`QuantizedAngle::UNMODELED`] (`i16::MIN`)
/// rather than legacy `DEFAULT_UNMODELED_CHI_Q` (`10_922`, `INV-LANE1-CHI-MASK-1`).
const DELTA_MASK_FLAG_OUT_OF_BAND_CHI: u16 = 0x4000;
const DELTA_MASK_RAW_LEN_MASK: u16 = 0x3FFF;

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
    /// Updated rigid anchors for the variant conformation.
    pub variant_anchors: Vec<RigidAnchor>,
    /// Optional distinct anchor residue schedule when the variant's break schedule differs from State 0.
    pub variant_anchor_residues: Option<Vec<u16>>,
    /// Optional distinct `PolymerGapRun` list when the variant's break schedule differs from State 0.
    pub variant_gap_runs: Option<Vec<PolymerGapRun>>,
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
            let changed_chi = ref_chis.iter().zip(var_chis.iter()).any(|(&rc, &vc)| {
                rc.is_unmodeled() != vc.is_unmodeled()
                    || (!rc.is_unmodeled()
                        && rc.wrapping_delta_to(vc).unsigned_abs() > tolerance_quant)
            });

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

        let (variant_anchor_residues, variant_gap_runs) = if var_frame.anchor_residues
            == ref_frame.anchor_residues
            && var_frame.gap_runs == ref_frame.gap_runs
        {
            (None, None)
        } else {
            (
                Some(var_frame.anchor_residues.clone()),
                Some(var_frame.gap_runs.clone()),
            )
        };

        Ok(Self {
            variant_anchors: var_frame.anchors.clone(),
            variant_anchor_residues,
            variant_gap_runs,
            active_residue_mask,
            folded_backbone_deltas,
            folded_chi_deltas,
        })
    }

    /// Applies this `ConformationDelta` to `ref_frame` (State 0) to reconstruct the exact variant `AnchoredTorsionFrame`.
    pub fn apply(&self, ref_frame: &AnchoredTorsionFrame) -> anyhow::Result<AnchoredTorsionFrame> {
        let n = ref_frame.len();
        if self.active_residue_mask.len() != n.div_ceil(8) {
            anyhow::bail!(
                "ConformationDelta mask len {} != ceil({n}/8)",
                self.active_residue_mask.len()
            );
        }
        let anchor_residues = self
            .variant_anchor_residues
            .clone()
            .unwrap_or_else(|| ref_frame.anchor_residues.clone());
        let gap_runs = self
            .variant_gap_runs
            .clone()
            .unwrap_or_else(|| ref_frame.gap_runs.clone());
        if self.variant_anchors.len() != anchor_residues.len() {
            anyhow::bail!(
                "ConformationDelta variant_anchors len {} != anchor_residues len {}",
                self.variant_anchors.len(),
                anchor_residues.len()
            );
        }
        validate_anchor_and_gap_schedule(n, &anchor_residues, &gap_runs)?;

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

        let mut bond_residuals = ref_frame.bond_residuals.clone();
        if bond_residuals.len() == n {
            for g in &gap_runs {
                let r_break = usize::from(g.atom_idx);
                if r_break > 0 && r_break < n {
                    bond_residuals[r_break - 1].d_theta_c = 0;
                    bond_residuals[r_break].d_theta_n = 0;
                }
            }
        }

        Ok(AnchoredTorsionFrame {
            anchors: self.variant_anchors.clone(),
            anchor_residues,
            gap_runs,
            torsions,
            chi_offsets: ref_frame.chi_offsets.clone(),
            chi_slab,
            bond_residuals,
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
        let has_var_breaks =
            self.variant_anchor_residues.is_some() || self.variant_gap_runs.is_some();
        let extra_break_bytes = if has_var_breaks {
            let ar = self
                .variant_anchor_residues
                .as_deref()
                .unwrap_or(&ref_frame.anchor_residues);
            let gr = self
                .variant_gap_runs
                .as_deref()
                .unwrap_or(&ref_frame.gap_runs);
            2 + ar.len() * 2 + gr.len() * 4
        } else {
            0
        };
        let mut out = Vec::with_capacity(
            4 + anchor_bytes.len() + self.active_residue_mask.len() + extra_break_bytes + 32,
        );

        debug_assert!(u16::try_from(self.variant_anchors.len()).is_ok());
        debug_assert!(self.active_residue_mask.len() <= usize::from(DELTA_MASK_RAW_LEN_MASK));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "variant_anchors count fits in u16 and active_residue_mask len <= 8192 fits in 14-bit mask"
        )]
        let (num_anchors, raw_mask_len) = (
            self.variant_anchors.len() as u16,
            self.active_residue_mask.len() as u16,
        );
        let mut mask_len_and_flags = raw_mask_len | DELTA_MASK_FLAG_OUT_OF_BAND_CHI;
        if has_var_breaks {
            mask_len_and_flags |= DELTA_MASK_FLAG_HAS_VARIANT_BREAKS;
        }
        out.extend_from_slice(&num_anchors.to_le_bytes());
        out.extend_from_slice(&mask_len_and_flags.to_le_bytes());
        out.extend_from_slice(anchor_bytes);
        out.extend_from_slice(&self.active_residue_mask);
        if has_var_breaks {
            let ar = self
                .variant_anchor_residues
                .as_deref()
                .unwrap_or(&ref_frame.anchor_residues);
            let gr = self
                .variant_gap_runs
                .as_deref()
                .unwrap_or(&ref_frame.gap_runs);
            debug_assert_eq!(ar.len(), self.variant_anchors.len());
            debug_assert!(u16::try_from(gr.len()).is_ok());
            #[expect(
                clippy::cast_possible_truncation,
                reason = "gap_runs count fits in u16"
            )]
            let num_gaps = gr.len() as u16;
            out.extend_from_slice(&num_gaps.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(ar));
            out.extend_from_slice(bytemuck::cast_slice(gr));
        }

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
    /// with **zero heap allocation, zero `State 0` dependency, and zero rANS decoding**.
    pub fn active_residue_count_from_bytes(record: &[u8]) -> anyhow::Result<u32> {
        if record.len() < 4 {
            anyhow::bail!("ConformationDelta record too short (< 4B)");
        }
        let num_anchors = u16::from_le_bytes([record[0], record[1]]) as usize;
        let mask_word = u16::from_le_bytes([record[2], record[3]]);
        let mask_len = usize::from(mask_word & DELTA_MASK_RAW_LEN_MASK);
        let anchor_byte_len = num_anchors * core::mem::size_of::<RigidAnchor>();
        let mask_end = 4 + anchor_byte_len + mask_len;
        let mask_slice = record
            .get(4 + anchor_byte_len..mask_end)
            .ok_or_else(|| anyhow::anyhow!("ConformationDelta truncated in header/mask"))?;
        Ok(mask_slice.iter().map(|b| b.count_ones()).sum())
    }
}

struct ParsedDeltaPrefix {
    variant_anchors: Vec<RigidAnchor>,
    variant_anchor_residues: Option<Vec<u16>>,
    variant_gap_runs: Option<Vec<PolymerGapRun>>,
    active_residue_mask: Vec<u8>,
    has_out_of_band_chi: bool,
    header_end: usize,
}

impl ConformationDelta {
    fn parse_prefix_and_optional_breaks(
        ref_frame: &AnchoredTorsionFrame,
        record: &[u8],
    ) -> anyhow::Result<ParsedDeltaPrefix> {
        if record.len() < 4 {
            anyhow::bail!("ConformationDelta record too short (< 4B)");
        }
        let num_anchors = u16::from_le_bytes([record[0], record[1]]) as usize;
        let mask_word = u16::from_le_bytes([record[2], record[3]]);
        let has_var_breaks = (mask_word & DELTA_MASK_FLAG_HAS_VARIANT_BREAKS) != 0;
        let has_out_of_band_chi = (mask_word & DELTA_MASK_FLAG_OUT_OF_BAND_CHI) != 0;
        let mask_len = usize::from(mask_word & DELTA_MASK_RAW_LEN_MASK);
        if mask_len != ref_frame.len().div_ceil(8) {
            anyhow::bail!(
                "ConformationDelta mask_len {mask_len} != expected {}",
                ref_frame.len().div_ceil(8)
            );
        }

        let anchor_byte_len = num_anchors * core::mem::size_of::<RigidAnchor>();
        let mask_end = 4 + anchor_byte_len + mask_len;
        if record.len() < mask_end {
            anyhow::bail!("ConformationDelta truncated in header/mask");
        }

        let mut variant_anchors = vec![RigidAnchor::zeroed(); num_anchors];
        bytemuck::cast_slice_mut(&mut variant_anchors)
            .copy_from_slice(&record[4..4 + anchor_byte_len]);
        let active_residue_mask = record[4 + anchor_byte_len..mask_end].to_vec();

        if !has_var_breaks {
            if num_anchors != ref_frame.anchors.len() {
                anyhow::bail!(
                    "ConformationDelta num_anchors {num_anchors} != ref_frame anchors {}",
                    ref_frame.anchors.len()
                );
            }
            return Ok(ParsedDeltaPrefix {
                variant_anchors,
                variant_anchor_residues: None,
                variant_gap_runs: None,
                active_residue_mask,
                has_out_of_band_chi,
                header_end: mask_end,
            });
        }

        if record.len() < mask_end + 2 {
            anyhow::bail!("ConformationDelta truncated in variant break header");
        }
        let num_gaps = u16::from_le_bytes([record[mask_end], record[mask_end + 1]]) as usize;
        let ar_bytes = num_anchors * core::mem::size_of::<u16>();
        let gr_bytes = num_gaps * core::mem::size_of::<PolymerGapRun>();
        let header_end = mask_end + 2 + ar_bytes + gr_bytes;
        if record.len() < header_end {
            anyhow::bail!("ConformationDelta truncated in variant break arrays");
        }
        let mut ar = vec![0u16; num_anchors];
        bytemuck::cast_slice_mut(&mut ar)
            .copy_from_slice(&record[mask_end + 2..mask_end + 2 + ar_bytes]);
        let mut gr = vec![PolymerGapRun::zeroed(); num_gaps];
        if gr_bytes > 0 {
            bytemuck::cast_slice_mut(&mut gr)
                .copy_from_slice(&record[mask_end + 2 + ar_bytes..header_end]);
        }
        validate_anchor_and_gap_schedule(ref_frame.len(), &ar, &gr)?;
        Ok(ParsedDeltaPrefix {
            variant_anchors,
            variant_anchor_residues: Some(ar),
            variant_gap_runs: Some(gr),
            active_residue_mask,
            has_out_of_band_chi,
            header_end,
        })
    }

    /// Decodes a `ConformationDelta` from its headerless rANS bitstream using precomputed $O(1)$
    /// 12-bit rANS decode slot LUTs.
    pub fn decode_rans_with_lut(
        tables: &FrozenStaticCdfTables,
        luts: &StaticDecodeLutTables,
        ref_frame: &AnchoredTorsionFrame,
        record: &[u8],
    ) -> anyhow::Result<Self> {
        let ParsedDeltaPrefix {
            variant_anchors,
            variant_anchor_residues,
            variant_gap_runs,
            active_residue_mask,
            has_out_of_band_chi,
            header_end,
        } = Self::parse_prefix_and_optional_breaks(ref_frame, record)?;

        let active_count: usize = active_residue_mask
            .iter()
            .map(|b| b.count_ones() as usize)
            .sum();
        if active_count == 0 {
            return Ok(Self {
                variant_anchors,
                variant_anchor_residues,
                variant_gap_runs,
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
        let legacy_sentinel = crate::sidechain::DEFAULT_UNMODELED_CHI_Q;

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

                let ref_chis = ref_frame.chi_angles(r);
                for &ref_chi in ref_chis {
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
                    let folded = if has_out_of_band_chi {
                        FoldedAngleDelta(val)
                    } else {
                        // Legacy `.p3d` delta lacking bit 0x4000 was encoded against legacy
                        // `10_922` State-0 sentinels. Reconstruct the legacy target value and
                        // canonicalize into the out-of-band `UNMODELED` frame so all 4
                        // modeled/unmodeled transitions decode without a 120 deg shift or
                        // phantom `+60 deg` fabrication (`INV-LANE1-CHI-MASK-1`).
                        let ref_raw = if ref_chi.is_unmodeled() {
                            legacy_sentinel
                        } else {
                            ref_chi
                        };
                        let var_raw =
                            ref_raw.apply_signed_delta(FoldedAngleDelta(val).to_signed_delta());
                        let var_canon = if var_raw == legacy_sentinel {
                            QuantizedAngle::UNMODELED
                        } else {
                            var_raw
                        };
                        FoldedAngleDelta::from_signed_delta(ref_chi.wrapping_delta_to(var_canon))
                    };
                    folded_chi_deltas.push(folded);
                }
            }
        }

        Ok(Self {
            variant_anchors,
            variant_anchor_residues,
            variant_gap_runs,
            active_residue_mask,
            folded_backbone_deltas,
            folded_chi_deltas,
        })
    }
}
