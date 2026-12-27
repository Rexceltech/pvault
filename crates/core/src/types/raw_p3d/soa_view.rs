//! Zero-Copy `.p3d` Section 4 `SoA` Views & Compiled 3D Predicates (`pvault_core::types::raw_p3d::soa_view`).

use super::{
    CofactorCode, CofactorSubArenaLayout, DisulfideSubArenaView, ExperimentalResolution,
    LigandContactEntry, MAX_ASSEMBLY1_OPS_PER_ENTRY, P3D_NO_ASSEMBLY_ENTRY, PV3D_ASSEMBLY_MAGIC,
    PV3D_COFACTOR_LEGACY_V1_MAGIC, PV3D_COFACTOR_MAGIC, PV3D_DISULFIDE_MAGIC, PV3D_GAP_MAGIC,
    PV3D_REF_SEG_MAGIC, PV3D_SOA_LEGACY_V2_MAGIC, PV3D_SOA_LEGACY_V3_MAGIC, PV3D_SOA_MAGIC,
    PolymerGapRun, PolymerGapSubArenaLayout, RawAssemblyOp, RawAssemblyOpSubArenaHeader,
    RawChainAssemblyMeta, RawCofactorSubArenaHeader, RawDisulfidePair, RawDisulfideSubArenaHeader,
    RawLigandChemistryDesc, RawP3dColumnStats, RawPolymerGapSubArenaHeader, RawRefSeqSegment,
    RawRefSeqSegmentSubArenaHeader, RawSoaStructure3dHeader, RefSegmentTarget, RefSeqSubArenaView,
    ReleaseDateSummary, Structure3dColumnId, StructureReleaseDate, aligned_p3d_u8_col_byte_len,
    aligned_p3d_u16_col_byte_len, decode_predicted_plddt_q, dequantize_experimental_bfactor_half,
    effective_target_atom_len_for_segments, expected_assembly_sub_arena_layout,
    expected_cofactor_sub_arena_layout, expected_polymer_gap_sub_arena_layout,
    expected_soa_base_offsets_u64, expected_soa_structure3d_byte_len,
    is_valid_soa_section4_tail_len,
};
use crate::types::ids::StructureSource;
use crate::types::provenance::LicenseKind;

#[inline]
#[must_use]
const fn build_source_modality_lut(experimental: bool) -> [u64; 4] {
    let mut lut = [0u64; 4];
    let mut s = 0usize;
    while s <= 255 {
        #[expect(clippy::cast_possible_truncation, reason = "s is in 0..=255")]
        if let Some(src) = StructureSource::from_u8(s as u8)
            && src.is_experimental() == experimental
        {
            lut[s >> 6] |= 1u64 << (s & 63);
        }
        s += 1;
    }
    lut
}

const PREDICTED_SOURCE_LUT: [u64; 4] = build_source_modality_lut(false);
const EXPERIMENTAL_SOURCE_LUT: [u64; 4] = build_source_modality_lut(true);

/// Modality discriminator tagging Section 4 `MeanPlddt` / `MinPlddt` `SoA` predicates (`INV-DSL-MODALITY-SIMD-GATE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum P3dQualityModality {
    /// Modality-agnostic column (`SourceKind`, `LicenseKind`, `HelixPct`, `SheetPct`, `CoilPct`).
    #[default]
    AnySource = 0,
    /// Predicted structures only (`!src.is_experimental()` and `q in 0..=100`).
    PredictedOnly = 1,
    /// Experimental structures with positive Debye-Waller $B$-factors (`src.is_experimental()` and `q in 1..=255`).
    ExperimentalNonZero = 2,
}

const _: () = assert!(core::mem::size_of::<Option<P3dQualityModality>>() == 1);

impl P3dQualityModality {
    #[inline]
    #[must_use]
    const fn matches_source_raw(self, raw_source: u8) -> bool {
        match self {
            Self::AnySource => true,
            Self::PredictedOnly => {
                (PREDICTED_SOURCE_LUT[(raw_source >> 6) as usize] & (1u64 << (raw_source & 63)))
                    != 0
            }
            Self::ExperimentalNonZero => {
                (EXPERIMENTAL_SOURCE_LUT[(raw_source >> 6) as usize] & (1u64 << (raw_source & 63)))
                    != 0
            }
        }
    }

    #[inline]
    #[must_use]
    fn source_mask64(self, soa: &SoaStructure3dView<'_>, base_chain_idx: usize, n: usize) -> u64 {
        match self {
            Self::AnySource => u64::MAX,
            Self::PredictedOnly => {
                let src_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                    [base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(src_slice, &PREDICTED_SOURCE_LUT)
            }
            Self::ExperimentalNonZero => {
                let src_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                    [base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(src_slice, &EXPERIMENTAL_SOURCE_LUT)
            }
        }
    }

    #[inline]
    #[must_use]
    const fn select_cdf(
        self,
        st: &crate::column_stats::P3dColumnStats,
        col: Structure3dColumnId,
    ) -> &crate::column_stats::ColumnCdf256 {
        match (self, col) {
            (Self::ExperimentalNonZero, Structure3dColumnId::MeanPlddt) => &st.mean_bfactor_cdf,
            (Self::ExperimentalNonZero, Structure3dColumnId::MinPlddt) => &st.max_bfactor_cdf,
            _ => &st.u8_col_cdf[col.as_usize()],
        }
    }
}

/// Compiled hot `.p3d` Section 4 (`SoaStructure3dArena`) predicate for 32-wide AVX2 / 64-lane
/// chunk evaluation (`INV-P3-SOA-3D`, `INV-DSL-MODALITY-SIMD-GATE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledStructure3dPredicate {
    /// Contiguous inclusive byte range `[lo, hi]` over one of the 7 `1 B/chain` `u8` columns,
    /// evaluated 32 bytes at a time via AVX2 (`eval_u8_range_mask64`) and intersected with `modality`.
    U8Range {
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        lo: u8,
        hi: u8,
    },
    /// Arbitrary 256-bit lookup table (`[u64; 4]`) over one of the 7 `1 B/chain` `u8` columns,
    /// evaluated via `eval_u8_lut_mask64` and intersected with `modality`.
    U8Lut {
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        lut: [u64; 4],
    },
    /// Contiguous inclusive `u16` range `[lo_hundredths, hi_hundredths]` (`>= 1`) over
    /// `resolution_hundredths` (`0` = non-experimental/unannotated).
    ResolutionRange {
        lo_hundredths: u16,
        hi_hundredths: u16,
    },
    /// Disjoint `u16` intervals `(lo_hundredths, hi_hundredths)` (`>= 1`) over `resolution_hundredths`.
    ResolutionIntervals(Vec<(u16, u16)>),
    /// Contiguous inclusive `u16` range `[lo, hi]` over `conf_counts`.
    ConfCountRange { lo: u16, hi: u16 },
    /// Disjoint `u16` intervals `(lo, hi)` over `conf_counts`.
    ConfCountIntervals(Vec<(u16, u16)>),
    /// Predicate is provably unsatisfiable over the column's quantized domain.
    AlwaysFalse,
}

impl CompiledStructure3dPredicate {
    /// Compiles a modality-agnostic boolean predicate `matches(q)` over `0..=max_val` into
    /// either `U8Range`, `U8Lut`, or `AlwaysFalse`.
    #[must_use]
    pub fn from_u8_domain(
        col: Structure3dColumnId,
        max_val: u8,
        matches: impl FnMut(u8) -> bool,
    ) -> Self {
        Self::from_u8_domain_with_modality(col, P3dQualityModality::AnySource, 0, max_val, matches)
    }

    /// Compiles a modality-tagged boolean predicate `matches(q)` over inclusive domain `min_val..=max_val`
    /// into `U8Range`, `U8Lut`, or `AlwaysFalse` (`INV-DSL-MODALITY-SIMD-GATE`).
    #[must_use]
    pub fn from_u8_domain_with_modality(
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        min_val: u8,
        max_val: u8,
        mut matches: impl FnMut(u8) -> bool,
    ) -> Self {
        if min_val > max_val {
            return Self::AlwaysFalse;
        }
        let effective_min = match modality {
            P3dQualityModality::ExperimentalNonZero => min_val.max(1),
            P3dQualityModality::AnySource | P3dQualityModality::PredictedOnly => min_val,
        };
        let effective_max = match modality {
            P3dQualityModality::PredictedOnly => max_val.min(100),
            P3dQualityModality::AnySource | P3dQualityModality::ExperimentalNonZero => max_val,
        };
        if effective_min > effective_max {
            return Self::AlwaysFalse;
        }
        let mut lut = [0u64; 4];
        let mut first_match: Option<u8> = None;
        let mut last_match: u8 = 0;
        let mut match_count = 0u32;
        for q in effective_min..=effective_max {
            if matches(q) {
                lut[(q >> 6) as usize] |= 1u64 << (q & 63);
                if first_match.is_none() {
                    first_match = Some(q);
                }
                last_match = q;
                match_count += 1;
            }
        }
        let Some(lo) = first_match else {
            return Self::AlwaysFalse;
        };
        let span = u32::from(last_match - lo) + 1;
        if span == match_count {
            Self::U8Range {
                col,
                modality,
                lo,
                hi: last_match,
            }
        } else {
            Self::U8Lut { col, modality, lut }
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_always_false(&self) -> bool {
        matches!(self, Self::AlwaysFalse)
    }

    /// Estimates the empirical `.p3d` chain survival fraction in permille (`0..=1000`) using
    /// joint-probability `stats` (`INV-HIST-PRED-ORDER-2`), falling back to static bin span when `stats` is `None`.
    #[inline]
    #[must_use]
    pub fn est_survival_permille(
        &self,
        stats: Option<&crate::column_stats::P3dColumnStats>,
    ) -> u16 {
        use crate::column_stats::quantize_resolution_bin;
        match self {
            Self::AlwaysFalse => 0,
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                if lo > hi {
                    return 0;
                }
                let fallback = Self::span_permille(u32::from(*hi - *lo) + 1);
                stats
                    .and_then(|st| {
                        modality
                            .select_cdf(st, *col)
                            .range_survival_permille(*lo, *hi)
                    })
                    .unwrap_or(fallback)
            }
            Self::U8Lut { col, modality, lut } => {
                let bits = lut[0].count_ones()
                    + lut[1].count_ones()
                    + lut[2].count_ones()
                    + lut[3].count_ones();
                if bits == 0 {
                    return 0;
                }
                let fallback = Self::span_permille(bits);
                stats
                    .and_then(|st| modality.select_cdf(st, *col).lut_survival_permille(lut))
                    .unwrap_or(fallback)
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                if lo_hundredths > hi_hundredths {
                    return 0;
                }
                let b_lo = quantize_resolution_bin(*lo_hundredths);
                let b_hi = quantize_resolution_bin(*hi_hundredths);
                let fallback = Self::span_permille(u32::from(b_hi.saturating_sub(b_lo)) + 1);
                stats
                    .and_then(|st| st.resolution_cdf.range_survival_permille(b_lo, b_hi))
                    .unwrap_or(fallback)
            }
            Self::ResolutionIntervals(ivs) => Self::intervals_survival_permille(
                ivs,
                stats.map(|st| &st.resolution_cdf),
                250,
                quantize_resolution_bin,
            ),
            Self::ConfCountRange { lo, hi } => {
                if lo > hi {
                    return 0;
                }
                let b_lo = Self::clamp_u16_to_u8(*lo);
                let b_hi = Self::clamp_u16_to_u8(*hi);
                let fallback = if *lo >= 2 { 100 } else { 900 };
                stats
                    .and_then(|st| st.conf_count_cdf.range_survival_permille(b_lo, b_hi))
                    .unwrap_or(fallback)
            }
            Self::ConfCountIntervals(ivs) => Self::intervals_survival_permille(
                ivs,
                stats.map(|st| &st.conf_count_cdf),
                200,
                Self::clamp_u16_to_u8,
            ),
        }
    }

    #[inline]
    const fn span_permille(active_bins: u32) -> u16 {
        let pm = (active_bins * 1000) / 256;
        let clamped = if pm == 0 {
            1
        } else if pm > 1000 {
            1000
        } else {
            pm
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped is bounded within 1..=1000"
        )]
        let out = clamped as u16;
        out
    }

    #[inline]
    const fn clamp_u16_to_u8(val: u16) -> u8 {
        let c = if val > 255 { 255 } else { val };
        #[expect(clippy::cast_possible_truncation, reason = "c <= 255")]
        let out = c as u8;
        out
    }

    #[inline]
    fn intervals_survival_permille(
        ivs: &[(u16, u16)],
        cdf_opt: Option<&crate::column_stats::ColumnCdf256>,
        fallback: u16,
        map_bin: fn(u16) -> u8,
    ) -> u16 {
        if ivs.is_empty() {
            return 0;
        }
        let Some(cdf) = cdf_opt else {
            return fallback;
        };
        let total = cdf.sample_count();
        if total == 0 {
            return fallback;
        }
        let mut matched: u32 = 0;
        for &(lo, hi) in ivs {
            if hi >= lo {
                matched += u32::from(cdf.range_count(map_bin(lo), map_bin(hi)));
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "(matched.min(total) * 1000) / total is bounded within 0..=1000"
        )]
        let pm = ((matched.min(u32::from(total)) * 1000) / u32::from(total)) as u16;
        pm.max(1)
    }

    /// Evaluates this predicate for a single chain `chain_idx` in `soa`.
    #[inline]
    #[must_use]
    pub fn evaluate_chain(&self, soa: &SoaStructure3dView<'_>, chain_idx: usize) -> bool {
        match self {
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                if !modality.matches_source_raw(soa.source_kind(chain_idx)) {
                    return false;
                }
                let v = soa.u8_column(*col)[chain_idx];
                v >= *lo && v <= *hi
            }
            Self::U8Lut { col, modality, lut } => {
                if !modality.matches_source_raw(soa.source_kind(chain_idx)) {
                    return false;
                }
                let v = soa.u8_column(*col)[chain_idx];
                (lut[(v >> 6) as usize] & (1u64 << (v & 63))) != 0
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                let r = soa.resolution_hundredths_at(chain_idx);
                r != 0 && r >= *lo_hundredths && r <= *hi_hundredths
            }
            Self::ResolutionIntervals(ivs) => {
                let r = soa.resolution_hundredths_at(chain_idx);
                r != 0 && ivs.iter().any(|&(lo, hi)| r >= lo && r <= hi)
            }
            Self::ConfCountRange { lo, hi } => {
                let c = soa.conf_count(chain_idx);
                c >= *lo && c <= *hi
            }
            Self::ConfCountIntervals(ivs) => {
                let c = soa.conf_count(chain_idx);
                ivs.iter().any(|&(lo, hi)| c >= lo && c <= hi)
            }
            Self::AlwaysFalse => false,
        }
    }

    /// Evaluates this predicate across up to 64 contiguous chains starting at `base_chain_idx`
    /// in `soa`, returning a `u64` bitmask (`bit k == 1` iff chain `base_chain_idx + k` matches).
    #[inline]
    #[must_use]
    pub fn evaluate_soa_chunk64(
        &self,
        soa: &SoaStructure3dView<'_>,
        base_chain_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        match self {
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                let padded_col = soa.u8_column_padded(*col);
                let simd_len = (padded_col.len().saturating_sub(base_chain_idx))
                    .min(n.next_multiple_of(32).min(64));
                crate::simd::eval_u8_range_mask64(
                    &padded_col[base_chain_idx..base_chain_idx + simd_len],
                    *lo,
                    *hi,
                ) & modality.source_mask64(soa, base_chain_idx, n)
                    & valid_mask
            }
            Self::U8Lut { col, modality, lut } => {
                let col_slice = &soa.u8_column(*col)[base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(col_slice, lut)
                    & modality.source_mask64(soa, base_chain_idx, n)
                    & valid_mask
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                let res_slice = &soa.resolution_hundredths()[base_chain_idx..base_chain_idx + n];
                let lo = (*lo_hundredths).max(1);
                let hi = *hi_hundredths;
                let mut mask = 0u64;
                for (i, &r) in res_slice.iter().enumerate() {
                    if r >= lo && r <= hi {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ResolutionIntervals(ivs) => {
                let res_slice = &soa.resolution_hundredths()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &r) in res_slice.iter().enumerate() {
                    if r != 0 && ivs.iter().any(|&(lo, hi)| r >= lo && r <= hi) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ConfCountRange { lo, hi } => {
                let conf_slice = &soa.conf_counts()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &c) in conf_slice.iter().enumerate() {
                    if c >= *lo && c <= *hi {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ConfCountIntervals(ivs) => {
                let conf_slice = &soa.conf_counts()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &c) in conf_slice.iter().enumerate() {
                    if ivs.iter().any(|&(lo, hi)| c >= lo && c <= hi) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::AlwaysFalse => 0,
        }
    }
}

/// Zero-allocation exact-size iterator over a single chain's per-ligand `PV3DCOF2` entries
/// in strictly ascending [`CofactorCode`] order (`INV-COF2-ALIGN-1`, `INV-COF2-DIRECT-METAL-1`).
#[derive(Clone, Debug, Default)]
pub struct ChainLigandEntriesIter<'a> {
    cofactor_codes: &'a [CofactorCode],
    ids: &'a [u16],
    descs: &'a [RawLigandChemistryDesc],
    pos_offsets: &'a [u32],
    positions: &'a [u16],
    direct_metal_pos_offsets: &'a [u32],
    direct_metal_positions: &'a [u16],
    cursor: usize,
}

impl<'a> Iterator for ChainLigandEntriesIter<'a> {
    type Item = LigandContactEntry<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.cursor;
        if i >= self.ids.len() {
            return None;
        }
        self.cursor = i + 1;
        let code = *self.cofactor_codes.get(usize::from(self.ids[i]))?;
        let chemistry = self.descs[i];
        let p_start = self.pos_offsets[i] as usize;
        let p_end = self.pos_offsets[i + 1] as usize;
        let contact_positions = self.positions.get(p_start..p_end).unwrap_or(&[]);
        let dm_start = self.direct_metal_pos_offsets[i] as usize;
        let dm_end = self.direct_metal_pos_offsets[i + 1] as usize;
        let direct_metal_contact_positions = self
            .direct_metal_positions
            .get(dm_start..dm_end)
            .unwrap_or(&[]);
        Some(LigandContactEntry {
            code,
            chemistry,
            contact_positions,
            direct_metal_contact_positions,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.ids.len().saturating_sub(self.cursor);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ChainLigandEntriesIter<'_> {}
impl core::iter::FusedIterator for ChainLigandEntriesIter<'_> {}

/// Zero-copy view over the Section 4 Per-Ligand Contact & Donor Chemistry Sub-Arena
/// (`PV3DCOF2`, `INV-COF2-ALIGN-1`, `INV-COF2-DIRECT-METAL-1`).
#[derive(Copy, Clone, Debug, Default)]
pub struct CofactorSubArenaView<'a> {
    pub(super) present: bool,
    pub(super) cofactor_codes: &'a [CofactorCode],
    ligand_chemistry_descs: &'a [RawLigandChemistryDesc],
    cofactor_bitmap_offsets: &'a [u32],
    pub(super) contact_chain_ids: &'a [u32],
    chain_cofactor_offsets: &'a [u32],
    ligand_pos_offsets: &'a [u32],
    chain_cofactor_ids: &'a [u16],
    ligand_contact_positions: &'a [u16],
    direct_metal_pos_offsets: &'a [u32],
    direct_metal_contact_positions: &'a [u16],
    cofactor_bitmap_arena: &'a [u8],
}

impl<'a> CofactorSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            cofactor_codes: &[],
            ligand_chemistry_descs: &[],
            cofactor_bitmap_offsets: &[],
            contact_chain_ids: &[],
            chain_cofactor_offsets: &[],
            ligand_pos_offsets: &[],
            chain_cofactor_ids: &[],
            ligand_contact_positions: &[],
            direct_metal_pos_offsets: &[],
            direct_metal_contact_positions: &[],
            cofactor_bitmap_arena: &[],
        }
    }

    pub(super) fn cast_aligned_extent<T: bytemuck::Pod>(
        sub_bytes: &'a [u8],
        extent: (usize, usize),
    ) -> Option<&'a [T]> {
        let bytes = sub_bytes.get(extent.0..extent.1)?;
        if bytes.is_empty() {
            Some(&[])
        } else {
            bytemuck::try_cast_slice(bytes).ok()
        }
    }

    fn all_alignment_padding_zero(sub_bytes: &[u8], layout: &CofactorSubArenaLayout) -> bool {
        let gaps = [
            (layout.codes.1, layout.chemistry_descs.0),
            (layout.chemistry_descs.1, layout.bitmap_offsets.0),
            (layout.bitmap_offsets.1, layout.contact_chain_ids.0),
            (layout.contact_chain_ids.1, layout.chain_cofactor_offsets.0),
            (layout.chain_cofactor_offsets.1, layout.ligand_pos_offsets.0),
            (layout.ligand_pos_offsets.1, layout.chain_cofactor_ids.0),
            (
                layout.chain_cofactor_ids.1,
                layout.ligand_contact_positions.0,
            ),
            (
                layout.ligand_contact_positions.1,
                layout.direct_metal_pos_offsets.0,
            ),
            (
                layout.direct_metal_pos_offsets.1,
                layout.direct_metal_contact_positions.0,
            ),
            (
                layout.direct_metal_contact_positions.1,
                layout.bitmap_arena.0,
            ),
            (layout.bitmap_arena.1, layout.padded_byte_len),
        ];
        gaps.into_iter().all(|(s, e)| {
            sub_bytes
                .get(s..e)
                .is_some_and(|sl| sl.iter().all(|&b| b == 0))
        })
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
    ) -> Option<(Self, &'a RawCofactorSubArenaHeader, CofactorSubArenaLayout)> {
        let hdr_size = core::mem::size_of::<RawCofactorSubArenaHeader>();
        let hdr: &RawCofactorSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_COFACTOR_MAGIC
            || hdr.flags != 0
            || hdr.reserved_u32 != 0
            || hdr.reserved != [0; 2]
            || (hdr.num_cofactors as usize) > usize::from(u16::MAX) + 1
        {
            return None;
        }

        let layout = expected_cofactor_sub_arena_layout(hdr)?;
        let padded_len = usize::try_from(hdr.padded_byte_len).ok()?;
        if padded_len != layout.padded_byte_len
            || !padded_len.is_multiple_of(64)
            || sub_bytes.len() != padded_len
        {
            return None;
        }

        let cofactor_codes = Self::cast_aligned_extent::<CofactorCode>(sub_bytes, layout.codes)?;
        let ligand_chemistry_descs =
            Self::cast_aligned_extent::<RawLigandChemistryDesc>(sub_bytes, layout.chemistry_descs)?;
        let cofactor_bitmap_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.bitmap_offsets)?;
        let contact_chain_ids =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.contact_chain_ids)?;
        let chain_cofactor_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.chain_cofactor_offsets)?;
        let ligand_pos_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.ligand_pos_offsets)?;
        let chain_cofactor_ids =
            Self::cast_aligned_extent::<u16>(sub_bytes, layout.chain_cofactor_ids)?;
        let ligand_contact_positions =
            Self::cast_aligned_extent::<u16>(sub_bytes, layout.ligand_contact_positions)?;
        let direct_metal_pos_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.direct_metal_pos_offsets)?;
        let direct_metal_contact_positions =
            Self::cast_aligned_extent::<u16>(sub_bytes, layout.direct_metal_contact_positions)?;
        let cofactor_bitmap_arena =
            Self::cast_aligned_extent::<u8>(sub_bytes, layout.bitmap_arena)?;

        if cofactor_bitmap_offsets.first().copied() != Some(0)
            || cofactor_bitmap_offsets.last().copied() != Some(hdr.bitmap_arena_byte_len)
            || chain_cofactor_offsets.first().copied() != Some(0)
            || chain_cofactor_offsets.last().copied() != Some(hdr.total_chain_cofactors)
            || ligand_pos_offsets.first().copied() != Some(0)
            || ligand_pos_offsets.last().copied() != Some(hdr.total_contact_positions)
            || direct_metal_pos_offsets.first().copied() != Some(0)
            || direct_metal_pos_offsets.last().copied() != Some(hdr.total_direct_metal_positions)
        {
            return None;
        }

        Some((
            Self {
                present: true,
                cofactor_codes,
                ligand_chemistry_descs,
                cofactor_bitmap_offsets,
                contact_chain_ids,
                chain_cofactor_offsets,
                ligand_pos_offsets,
                chain_cofactor_ids,
                ligand_contact_positions,
                direct_metal_pos_offsets,
                direct_metal_contact_positions,
                cofactor_bitmap_arena,
            },
            hdr,
            layout,
        ))
    }

    pub(super) fn is_monotonic_offsets(offsets: &[u32], expected_total: u32) -> bool {
        offsets.first().copied() == Some(0)
            && offsets.last().copied() == Some(expected_total)
            && offsets.windows(2).all(|w| w[0] <= w[1])
    }

    /// Returns `true` iff strictly ascending `sub` is a subset of strictly ascending `sup`
    /// in $O(|\text{sub}| + |\text{sup}|)$ time.
    fn is_strictly_sorted_subset(sub: &[u16], sup: &[u16]) -> bool {
        if !sub.windows(2).all(|pair| pair[0] < pair[1]) {
            return false;
        }
        let mut j = 0usize;
        for &x in sub {
            while j < sup.len() && sup[j] < x {
                j += 1;
            }
            if j >= sup.len() || sup[j] != x {
                return false;
            }
            j += 1;
        }
        true
    }

    fn validate_per_chain_and_ligand_order(&self, num_cofactors: usize) -> bool {
        if self
            .chain_cofactor_ids
            .iter()
            .any(|&cid| usize::from(cid) >= num_cofactors)
        {
            return false;
        }
        if !self.ligand_chemistry_descs.iter().all(|d| d.is_valid()) {
            return false;
        }
        for w in self.chain_cofactor_offsets.windows(2) {
            if w[0] >= w[1] {
                return false;
            }
            let slice = &self.chain_cofactor_ids[w[0] as usize..w[1] as usize];
            if !slice.windows(2).all(|pair| pair[0] < pair[1]) {
                return false;
            }
        }
        for (pw, dw) in self
            .ligand_pos_offsets
            .windows(2)
            .zip(self.direct_metal_pos_offsets.windows(2))
        {
            if pw[0] > pw[1] || dw[0] > dw[1] {
                return false;
            }
            let contacts = &self.ligand_contact_positions[pw[0] as usize..pw[1] as usize];
            if !contacts.windows(2).all(|pair| pair[0] < pair[1]) {
                return false;
            }
            let direct = &self.direct_metal_contact_positions[dw[0] as usize..dw[1] as usize];
            if !Self::is_strictly_sorted_subset(direct, contacts) {
                return false;
            }
        }
        true
    }

    /// Zero-copy $O(1)$ slice constructor over a pre-validated `PV3DCOF2` sub-arena (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes)?;
        if view
            .contact_chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    /// Full relational validator over a `PV3DCOF2` sub-arena (`INV-COF2-ALIGN-1`, `INV-COF2-DIRECT-METAL-1`).
    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, layout) = Self::slice_sub_arena(sub_bytes)?;
        let num_cofactors = hdr.num_cofactors as usize;
        if !view.cofactor_codes.windows(2).all(|w| w[0] < w[1])
            || !Self::is_monotonic_offsets(view.cofactor_bitmap_offsets, hdr.bitmap_arena_byte_len)
            || !view.contact_chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .contact_chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || !Self::is_monotonic_offsets(view.chain_cofactor_offsets, hdr.total_chain_cofactors)
            || !Self::is_monotonic_offsets(view.ligand_pos_offsets, hdr.total_contact_positions)
            || !Self::is_monotonic_offsets(
                view.direct_metal_pos_offsets,
                hdr.total_direct_metal_positions,
            )
            || !view.validate_per_chain_and_ligand_order(num_cofactors)
            || !Self::all_alignment_padding_zero(sub_bytes, &layout)
        {
            return None;
        }
        Some(view)
    }

    /// Returns `true` iff a `PV3DCOF2` cofactor contact sub-arena is present in Section 4.
    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    /// Returns the exact count of chains in `.p3d` with at least one bound cofactor (`<= 4.5 Å`).
    #[inline]
    #[must_use]
    pub const fn num_contact_chains(&self) -> u64 {
        self.contact_chain_ids.len() as u64
    }

    /// Returns a zero-allocation iterator over all per-ligand [`LigandContactEntry`] records
    /// for `chain_idx` in strictly ascending [`CofactorCode`] order ($O(\log N_{\text{contact}})$ lookup).
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries_iter(&self, chain_idx: usize) -> ChainLigandEntriesIter<'a> {
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return ChainLigandEntriesIter::default();
        };
        let Ok(pos) = self.contact_chain_ids.binary_search(&chain_u32) else {
            return ChainLigandEntriesIter::default();
        };
        let c_start = self.chain_cofactor_offsets[pos] as usize;
        let c_end = self.chain_cofactor_offsets[pos + 1] as usize;
        let (Some(ids), Some(descs), Some(pos_offsets), Some(direct_metal_pos_offsets)) = (
            self.chain_cofactor_ids.get(c_start..c_end),
            self.ligand_chemistry_descs.get(c_start..c_end),
            self.ligand_pos_offsets.get(c_start..=c_end),
            self.direct_metal_pos_offsets.get(c_start..=c_end),
        ) else {
            return ChainLigandEntriesIter::default();
        };
        ChainLigandEntriesIter {
            cofactor_codes: self.cofactor_codes,
            ids,
            descs,
            pos_offsets,
            positions: self.ligand_contact_positions,
            direct_metal_pos_offsets,
            direct_metal_positions: self.direct_metal_contact_positions,
            cursor: 0,
        }
    }

    /// Returns all per-ligand [`LigandContactEntry`] records for `chain_idx` ($O(\log N_{\text{contact}})$).
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries(&self, chain_idx: usize) -> Vec<LigandContactEntry<'a>> {
        self.chain_ligand_entries_iter(chain_idx).collect()
    }

    /// Returns the sorted [`CofactorCode`]s bound within `<= 4.5 Å` of `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactors(&self, chain_idx: usize) -> Vec<CofactorCode> {
        self.chain_ligand_entries_iter(chain_idx)
            .map(|e| e.code)
            .collect()
    }

    /// Returns the zero-copy flat slice of 0-based `ModelAtomIdx0` contact positions concatenated
    /// across all ligands bound to `chain_idx` ($O(\log N_{\text{contact}})$, zero allocation).
    ///
    /// For single-ligand chains this slice is strictly ascending and deduplicated; for multi-ligand
    /// chains, call [`Self::chain_cofactor_contact_positions_union`] when a sorted deduplicated
    /// chain-wide union is required.
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions(&self, chain_idx: usize) -> &'a [u16] {
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return &[];
        };
        let Ok(pos) = self.contact_chain_ids.binary_search(&chain_u32) else {
            return &[];
        };
        let c_start = self.chain_cofactor_offsets[pos] as usize;
        let c_end = self.chain_cofactor_offsets[pos + 1] as usize;
        let (Some(&p_start), Some(&p_end)) = (
            self.ligand_pos_offsets.get(c_start),
            self.ligand_pos_offsets.get(c_end),
        ) else {
            return &[];
        };
        self.ligand_contact_positions
            .get(p_start as usize..p_end as usize)
            .unwrap_or(&[])
    }

    /// Returns the strictly ascending, deduplicated chain-wide union of 0-based `ModelAtomIdx0`
    /// residue positions within `<= 4.5 Å` of any bound ligand on `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions_union(&self, chain_idx: usize) -> Vec<u16> {
        let raw = self.chain_cofactor_contact_positions(chain_idx);
        let mut union = raw.to_vec();
        union.sort_unstable();
        union.dedup();
        union
    }

    /// Looks up the serialized `RoaringBitmap` byte slice of `P3dChainId`s binding `cofactor` in $O(\log K)$ time.
    #[inline]
    #[must_use]
    pub fn cofactor_bitmap_bytes(&self, cofactor: CofactorCode) -> Option<&'a [u8]> {
        let idx = self.cofactor_codes.binary_search(&cofactor).ok()?;
        let start = self.cofactor_bitmap_offsets[idx] as usize;
        let end = self.cofactor_bitmap_offsets[idx + 1] as usize;
        self.cofactor_bitmap_arena.get(start..end)
    }

    /// Returns the exact zero-allocation chain cardinality (`Some(count)`) for `cofactor` when
    /// `self.is_present()` (`Some(0)` if `cofactor` is absent from the sub-arena dictionary,
    /// `None` if no `PV3DCOF1` sub-arena is present).
    #[inline]
    #[must_use]
    pub fn cofactor_chain_cardinality(&self, cofactor: CofactorCode) -> Option<u64> {
        if !self.present {
            return None;
        }
        let Some(bytes) = self.cofactor_bitmap_bytes(cofactor) else {
            return Some(0);
        };
        if bytes.is_empty() {
            return Some(0);
        }
        crate::column_stats::roaring_serialized_cardinality_header_only(bytes).or_else(|| {
            Some(
                crate::column_stats::estimate_roaring_cardinality_from_byte_len(
                    bytes.len() as u64,
                    u64::MAX,
                ),
            )
        })
    }

    /// Builds a compact bitset over `cofactor_codes` where bit `i` is `1` iff
    /// `!self.cofactor_codes[i].is_non_biological_hetatm()`.
    fn biological_code_bitmask(&self) -> Vec<u64> {
        let n = self.cofactor_codes.len();
        if !self.present || n == 0 {
            return Vec::new();
        }
        let mut words = vec![0u64; n.div_ceil(64)];
        for (i, &code) in self.cofactor_codes.iter().enumerate() {
            if !code.is_non_biological_hetatm() {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        words
    }

    /// Invokes `f(chain_id)` for every sorted `P3dChainId` (`u32`) in `PV3DCOF1` that binds
    /// at least one non-artifact biological cofactor (`!c.is_non_biological_hetatm()`).
    pub fn for_each_biological_contact_chain_id(&self, mut f: impl FnMut(u32)) {
        if !self.present || self.contact_chain_ids.is_empty() {
            return;
        }
        let bio_mask = self.biological_code_bitmask();
        if bio_mask.iter().all(|&w| w == 0) {
            return;
        }
        for (pos, &cid) in self.contact_chain_ids.iter().enumerate() {
            let start = self.chain_cofactor_offsets[pos] as usize;
            let end = self.chain_cofactor_offsets[pos + 1] as usize;
            let has_bio = self.chain_cofactor_ids[start..end].iter().any(|&code_idx| {
                let idx = usize::from(code_idx);
                bio_mask
                    .get(idx >> 6)
                    .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
            });
            if has_bio {
                f(cid);
            }
        }
    }

    /// Returns the exact count of chains in `PV3DCOF1` binding at least one non-artifact
    /// biological cofactor (`!c.is_crystallographic_solvent_or_buffer()`).
    #[must_use]
    pub fn count_biological_contact_chains(&self) -> u64 {
        let mut count = 0u64;
        self.for_each_biological_contact_chain_id(|_| {
            count += 1;
        });
        count
    }
}

/// Zero-copy view over the Section 4 Polymer Gap Sub-Arena (`PV3DGAP1`, `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct PolymerGapSubArenaView<'a> {
    pub(super) present: bool,
    pub(super) gap_chain_ids: &'a [u32],
    gap_run_offsets: &'a [u32],
    pub(super) gap_runs: &'a [PolymerGapRun],
}

impl<'a> PolymerGapSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            gap_chain_ids: &[],
            gap_run_offsets: &[],
            gap_runs: &[],
        }
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
    ) -> Option<(
        Self,
        &'a RawPolymerGapSubArenaHeader,
        PolymerGapSubArenaLayout,
    )> {
        let hdr_size = core::mem::size_of::<RawPolymerGapSubArenaHeader>();
        let hdr: &RawPolymerGapSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_GAP_MAGIC
            || hdr.flags != 0
            || hdr.reserved_u32 != 0
            || hdr.reserved != [0; 4]
        {
            return None;
        }
        let layout = expected_polymer_gap_sub_arena_layout(hdr)?;
        let padded_len = usize::try_from(hdr.padded_byte_len).ok()?;
        if padded_len != layout.padded_byte_len
            || !padded_len.is_multiple_of(64)
            || sub_bytes.len() != padded_len
        {
            return None;
        }
        let gap_chain_ids =
            CofactorSubArenaView::cast_aligned_extent::<u32>(sub_bytes, layout.chain_ids)?;
        let gap_run_offsets =
            CofactorSubArenaView::cast_aligned_extent::<u32>(sub_bytes, layout.run_offsets)?;
        let gap_runs =
            CofactorSubArenaView::cast_aligned_extent::<PolymerGapRun>(sub_bytes, layout.gap_runs)?;
        Some((
            Self {
                present: true,
                gap_chain_ids,
                gap_run_offsets,
                gap_runs,
            },
            hdr,
            layout,
        ))
    }

    fn all_alignment_padding_zero(sub_bytes: &[u8], layout: &PolymerGapSubArenaLayout) -> bool {
        let gaps = [
            (layout.chain_ids.1, layout.run_offsets.0),
            (layout.run_offsets.1, layout.gap_runs.0),
            (layout.gap_runs.1, layout.padded_byte_len),
        ];
        gaps.into_iter().all(|(s, e)| {
            sub_bytes
                .get(s..e)
                .is_some_and(|sl| sl.iter().all(|&b| b == 0))
        })
    }

    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes)?;
        if view
            .gap_chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, layout) = Self::slice_sub_arena(sub_bytes)?;
        if !view.gap_chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .gap_chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || !CofactorSubArenaView::is_monotonic_offsets(view.gap_run_offsets, hdr.total_gap_runs)
            || view.gap_run_offsets.windows(2).any(|w| w[0] >= w[1])
            || !Self::all_alignment_padding_zero(sub_bytes, &layout)
        {
            return None;
        }
        for k in 0..view.gap_chain_ids.len() {
            let s = view.gap_run_offsets[k] as usize;
            let e = view.gap_run_offsets[k + 1] as usize;
            let slice = view.gap_runs.get(s..e)?;
            if slice.first().is_some_and(|g| g.atom_idx == 0)
                || !slice.windows(2).all(|w| w[0].atom_idx < w[1].atom_idx)
            {
                return None;
            }
        }
        Some(view)
    }
}

/// Zero-copy view over the Section 4 Entry-Level Biological Assembly 1 `SE(3)` Sub-Arena
/// (`PV3DASM2`, `INV-ASM-ENTRY-1`, `INV-ASM-ENTRY-2`).
#[derive(Copy, Clone, Debug, Default)]
pub struct AssemblySubArenaView<'a> {
    pub(super) present: bool,
    pub(super) chain_meta: &'a [RawChainAssemblyMeta],
    pub(super) chain_to_entry: &'a [u32],
    pub(super) entry_op_offsets: &'a [u32],
    pub(super) ops: &'a [RawAssemblyOp],
}

impl<'a> AssemblySubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            chain_meta: &[],
            chain_to_entry: &[],
            entry_op_offsets: &[],
            ops: &[],
        }
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<(
        Self,
        &'a RawAssemblyOpSubArenaHeader,
        super::AssemblySubArenaLayout,
    )> {
        let hdr_size = core::mem::size_of::<RawAssemblyOpSubArenaHeader>();
        let hdr: &RawAssemblyOpSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_ASSEMBLY_MAGIC || hdr.flags != 0 || hdr.reserved != [0; 4] {
            return None;
        }
        let num_chains = hdr.num_chains as usize;
        let num_entries = hdr.num_entries as usize;
        if num_chains != expected_num_chains || num_entries > num_chains {
            return None;
        }
        let total_ops = hdr.total_ops as usize;
        let layout = expected_assembly_sub_arena_layout(num_chains, num_entries, total_ops)?;
        let padded_len = usize::try_from(hdr.padded_byte_len).ok()?;
        if padded_len != layout.padded_byte_len
            || !padded_len.is_multiple_of(64)
            || sub_bytes.len() != padded_len
        {
            return None;
        }
        let meta_slice = sub_bytes.get(layout.meta_start..layout.meta_end)?;
        let chain_meta: &[RawChainAssemblyMeta] = if meta_slice.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(meta_slice).ok()?
        };
        let c2e_slice = sub_bytes.get(layout.chain_to_entry_start..layout.chain_to_entry_end)?;
        let chain_to_entry: &[u32] = if c2e_slice.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(c2e_slice).ok()?
        };
        let entry_op_offsets: &[u32] =
            bytemuck::try_cast_slice(sub_bytes.get(layout.offsets_start..layout.offsets_end)?)
                .ok()?;
        let ops_slice = sub_bytes.get(layout.ops_start..layout.ops_end)?;
        let ops: &[RawAssemblyOp] = if ops_slice.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(ops_slice).ok()?
        };
        Some((
            Self {
                present: true,
                chain_meta,
                chain_to_entry,
                entry_op_offsets,
                ops,
            },
            hdr,
            layout,
        ))
    }

    /// Zero-copy $O(1)$ slice constructor over a pre-validated `PV3DASM2` sub-arena (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes, expected_num_chains)?;
        Some(view)
    }

    /// Full fail-closed validator invoked at vault open time (`INV-ASM-ENTRY-1`, `INV-ASM-ENTRY-2`).
    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, layout) = Self::slice_sub_arena(sub_bytes, expected_num_chains)?;
        if !sub_bytes[layout.meta_end..layout.chain_to_entry_start]
            .iter()
            .all(|&b| b == 0)
            || !sub_bytes[layout.chain_to_entry_end..layout.offsets_start]
                .iter()
                .all(|&b| b == 0)
            || !sub_bytes[layout.offsets_end..layout.ops_start]
                .iter()
                .all(|&b| b == 0)
            || !CofactorSubArenaView::is_monotonic_offsets(view.entry_op_offsets, hdr.total_ops)
        {
            return None;
        }
        let max_per_entry = u32::try_from(MAX_ASSEMBLY1_OPS_PER_ENTRY).ok()?;
        if view.entry_op_offsets.windows(2).any(|w| {
            let len = w[1].saturating_sub(w[0]);
            len == 0 || len > max_per_entry
        }) {
            return None;
        }
        if view
            .chain_to_entry
            .iter()
            .any(|&eid| eid != P3D_NO_ASSEMBLY_ENTRY && eid >= hdr.num_entries)
        {
            return None;
        }
        if !view.chain_meta.iter().all(|m| m.is_valid()) {
            return None;
        }
        if !view
            .ops
            .iter()
            .all(|op| op.is_valid_for_chain_count(hdr.num_chains))
        {
            return None;
        }
        Some(view)
    }

    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    #[inline]
    #[must_use]
    pub const fn entry_count(&self) -> usize {
        self.entry_op_offsets.len().saturating_sub(1)
    }

    #[inline]
    #[must_use]
    pub fn chain_meta(&self, chain_idx: usize) -> Option<RawChainAssemblyMeta> {
        self.chain_meta.get(chain_idx).copied()
    }

    #[inline]
    #[must_use]
    pub fn entry_id_for_chain(&self, chain_idx: usize) -> Option<u32> {
        if !self.present {
            return None;
        }
        let eid = *self.chain_to_entry.get(chain_idx)?;
        (eid != P3D_NO_ASSEMBLY_ENTRY && (eid as usize) < self.entry_count()).then_some(eid)
    }

    #[inline]
    #[must_use]
    pub fn ops_for_entry(&self, entry_id: u32) -> &'a [RawAssemblyOp] {
        if !self.present || entry_id == P3D_NO_ASSEMBLY_ENTRY {
            return &[];
        }
        let e = entry_id as usize;
        let (Some(&start), Some(&end)) = (
            self.entry_op_offsets.get(e),
            self.entry_op_offsets.get(e + 1),
        ) else {
            return &[];
        };
        self.ops.get(start as usize..end as usize).unwrap_or(&[])
    }

    #[inline]
    #[must_use]
    pub fn ops_for_chain(&self, chain_idx: usize) -> &'a [RawAssemblyOp] {
        let Some(eid) = self.entry_id_for_chain(chain_idx) else {
            return &[];
        };
        self.ops_for_entry(eid)
    }
}

/// Validation depth for Section 4 optional sub-arenas (`INV-P3D-VALIDATED-VIEW-O1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SubArenaValidationMode {
    /// Full open-time integrity verification across headers, padding, and CSR monotonicity.
    FullValidation = 0,
    /// Pre-validated $O(1)$ slice constructor skipping linear contact/padding scans.
    PreValidatedO1 = 1,
}

const _: () = assert!(core::mem::size_of::<Option<SubArenaValidationMode>>() == 1);

struct ParsedOptionalSubArenas<'a> {
    cofactors: CofactorSubArenaView<'a>,
    polymer_gaps: PolymerGapSubArenaView<'a>,
    assembly: AssemblySubArenaView<'a>,
    ref_segments: RefSeqSubArenaView<'a>,
    disulfides: DisulfideSubArenaView<'a>,
    tail_offset: usize,
}

struct ParsedBaseColumns<'a> {
    u8_columns: [&'a [u8]; Structure3dColumnId::COUNT],
    u8_columns_padded: [&'a [u8]; Structure3dColumnId::COUNT],
    resolution_hundredths: &'a [u16],
    conf_counts: &'a [u16],
    release_date_days: &'a [u16],
    base_soa_end: usize,
}

#[inline]
fn parse_aligned_u16_column(
    section_bytes: &[u8],
    offset: usize,
    expected_offset: usize,
    u16_byte_len: usize,
    u16_padded_len: usize,
) -> Option<&[u16]> {
    if offset != expected_offset || !offset.is_multiple_of(64) {
        return None;
    }
    let padded_end = offset.checked_add(u16_padded_len)?;
    let _ = section_bytes.get(offset..padded_end)?;
    let end = offset.checked_add(u16_byte_len)?;
    let raw = section_bytes.get(offset..end)?;
    if raw.is_empty() {
        Some(&[])
    } else {
        bytemuck::try_cast_slice(raw).ok()
    }
}

fn parse_base_columns<'a>(
    section_bytes: &'a [u8],
    hdr: &RawSoaStructure3dHeader,
    expected_num_chains: usize,
) -> Option<ParsedBaseColumns<'a>> {
    if hdr.reserved != [0; 4] {
        return None;
    }
    let expected = expected_soa_base_offsets_u64(hdr.num_chains)?;
    if hdr.u8_cols_offset != expected.u8_cols_offset
        || hdr.resolution_offset != expected.resolution_offset
        || hdr.conf_count_offset != expected.conf_count_offset
        || hdr.release_date_offset != expected.release_date_offset
        || hdr.license_col_offset != expected.license_col_offset
    {
        return None;
    }

    let u8_padded_len = expected_num_chains.checked_add(63)? & !63;
    let u16_byte_len = expected_num_chains.checked_mul(core::mem::size_of::<u16>())?;
    let u16_padded_len = u16_byte_len.checked_add(63)? & !63;
    debug_assert_eq!(
        u8_padded_len,
        aligned_p3d_u8_col_byte_len(expected_num_chains)
    );
    debug_assert_eq!(
        u16_padded_len,
        aligned_p3d_u16_col_byte_len(expected_num_chains)
    );

    let mut u8_columns = [&[][..]; Structure3dColumnId::COUNT];
    let mut u8_columns_padded = [&[][..]; Structure3dColumnId::COUNT];
    let mut cursor = usize::try_from(hdr.u8_cols_offset).ok()?;
    for i in 0..Structure3dColumnId::BASE_U8_COL_COUNT {
        if !cursor.is_multiple_of(64) {
            return None;
        }
        let end = cursor.checked_add(expected_num_chains)?;
        let padded_end = cursor.checked_add(u8_padded_len)?;
        u8_columns[i] = section_bytes.get(cursor..end)?;
        u8_columns_padded[i] = section_bytes.get(cursor..padded_end)?;
        cursor = padded_end;
    }

    let resolution_hundredths = parse_aligned_u16_column(
        section_bytes,
        usize::try_from(hdr.resolution_offset).ok()?,
        cursor,
        u16_byte_len,
        u16_padded_len,
    )?;
    cursor = cursor.checked_add(u16_padded_len)?;

    let conf_counts = parse_aligned_u16_column(
        section_bytes,
        usize::try_from(hdr.conf_count_offset).ok()?,
        cursor,
        u16_byte_len,
        u16_padded_len,
    )?;
    cursor = cursor.checked_add(u16_padded_len)?;

    let release_date_days = parse_aligned_u16_column(
        section_bytes,
        usize::try_from(hdr.release_date_offset).ok()?,
        cursor,
        u16_byte_len,
        u16_padded_len,
    )?;
    cursor = cursor.checked_add(u16_padded_len)?;

    let lic_idx = Structure3dColumnId::LicenseKind.as_usize();
    let lic_start = usize::try_from(hdr.license_col_offset).ok()?;
    if lic_start != cursor || !lic_start.is_multiple_of(64) {
        return None;
    }
    let lic_end = lic_start.checked_add(expected_num_chains)?;
    let base_soa_end = lic_start.checked_add(u8_padded_len)?;
    u8_columns[lic_idx] = section_bytes.get(lic_start..lic_end)?;
    u8_columns_padded[lic_idx] = section_bytes.get(lic_start..base_soa_end)?;
    debug_assert_eq!(
        base_soa_end,
        expected_soa_structure3d_byte_len(expected_num_chains)
    );

    Some(ParsedBaseColumns {
        u8_columns,
        u8_columns_padded,
        resolution_hundredths,
        conf_counts,
        release_date_days,
        base_soa_end,
    })
}

/// Zero-copy Structure-of-Arrays (`SoA`) view over the structural metadata columns in `.p3d` v7
/// Section 4 (`PV3DSOA4`, `INV-P3-SOA-3D`, `INV-P3D-SOA-U64-OFFSETS`, `INV-P3D-MMCIF-SSBOND-1`).
#[derive(Copy, Clone, Debug)]
pub struct SoaStructure3dView<'a> {
    num_chains: usize,
    u8_columns: [&'a [u8]; Structure3dColumnId::COUNT],
    u8_columns_padded: [&'a [u8]; Structure3dColumnId::COUNT],
    resolution_hundredths: &'a [u16],
    conf_counts: &'a [u16],
    release_date_days: &'a [u16],
    pub(super) cofactors: CofactorSubArenaView<'a>,
    polymer_gaps: PolymerGapSubArenaView<'a>,
    assembly: AssemblySubArenaView<'a>,
    ref_segments: RefSeqSubArenaView<'a>,
    disulfides: DisulfideSubArenaView<'a>,
    column_stats: Option<&'a crate::column_stats::P3dColumnStats>,
}

impl<'a> SoaStructure3dView<'a> {
    /// Returns an empty `SoaStructure3dView` (`num_chains == 0`) with zero-length slices.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            num_chains: 0,
            u8_columns: [&[]; Structure3dColumnId::COUNT],
            u8_columns_padded: [&[]; Structure3dColumnId::COUNT],
            resolution_hundredths: &[],
            conf_counts: &[],
            release_date_days: &[],
            cofactors: CofactorSubArenaView::empty(),
            polymer_gaps: PolymerGapSubArenaView::empty(),
            assembly: AssemblySubArenaView::empty(),
            ref_segments: RefSeqSubArenaView::empty(),
            disulfides: DisulfideSubArenaView::empty(),
            column_stats: None,
        }
    }

    /// Parses and validates a zero-copy `.p3d` v7 (`PV3DSOA4`) [`SoaStructure3dView`] from
    /// `section_bytes`, requiring all 10 64-byte-aligned base columns and explicit `u64`
    /// sub-arena offsets, failing closed on legacy `PV3DSOA3`/`PV3DSOA2` buffers.
    #[must_use]
    pub fn from_bytes(section_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        Self::parse_bytes(
            section_bytes,
            expected_num_chains,
            SubArenaValidationMode::FullValidation,
        )
    }

    /// Zero-copy $O(1)$ constructor over a pre-validated Section 1 / Section 4 `SoaStructure3dView`
    /// byte slice (`INV-P3D-VALIDATED-VIEW-O1`).
    ///
    /// Preserves all $O(1)$ header and column slice bounds checks while skipping the linear
    /// CSR monotonicity and padding scans in optional sub-arenas that were already verified at
    /// `StructureVaultReader::open` time.
    #[inline]
    #[must_use]
    pub fn from_validated_bytes(
        section_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        Self::parse_bytes(
            section_bytes,
            expected_num_chains,
            SubArenaValidationMode::PreValidatedO1,
        )
    }

    fn parse_bytes(
        section_bytes: &'a [u8],
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawSoaStructure3dHeader>();
        let hdr: &RawSoaStructure3dHeader =
            bytemuck::try_from_bytes(section_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_SOA_MAGIC
            || usize::try_from(hdr.num_chains).ok()? != expected_num_chains
        {
            return None;
        }

        let base = parse_base_columns(section_bytes, hdr, expected_num_chains)?;
        let stats_size = core::mem::size_of::<RawP3dColumnStats>();
        let sub_arenas = Self::parse_optional_sub_arenas(
            section_bytes,
            hdr,
            expected_num_chains,
            base.base_soa_end,
            validation,
        )?;
        let tail_len = section_bytes.len().checked_sub(sub_arenas.tail_offset)?;
        if !is_valid_soa_section4_tail_len(tail_len) {
            return None;
        }
        // Fail closed if an unreferenced or stale `PV3D*` sub-arena magic sits at the tail
        // offset with the exact byte length of `RawP3dColumnStats`.
        if let Some(magic_probe) =
            section_bytes.get(sub_arenas.tail_offset..sub_arenas.tail_offset.saturating_add(7))
            && (magic_probe == b"PV3DASM"
                || magic_probe == b"PV3DREF"
                || magic_probe == b"PV3DSSB"
                || magic_probe == b"PV3DCOF"
                || magic_probe == b"PV3DGAP")
        {
            return None;
        }
        let column_stats = if tail_len == stats_size {
            let stats_bytes = section_bytes.get(sub_arenas.tail_offset..section_bytes.len())?;
            let raw_stats: &'a RawP3dColumnStats = bytemuck::try_from_bytes(stats_bytes).ok()?;
            Some(&raw_stats.stats)
        } else {
            None
        };

        Some(Self {
            num_chains: expected_num_chains,
            u8_columns: base.u8_columns,
            u8_columns_padded: base.u8_columns_padded,
            resolution_hundredths: base.resolution_hundredths,
            conf_counts: base.conf_counts,
            release_date_days: base.release_date_days,
            cofactors: sub_arenas.cofactors,
            polymer_gaps: sub_arenas.polymer_gaps,
            assembly: sub_arenas.assembly,
            ref_segments: sub_arenas.ref_segments,
            disulfides: sub_arenas.disulfides,
            column_stats,
        })
    }

    fn parse_cofactor_at(
        section_bytes: &'a [u8],
        offset_u64: u64,
        cursor: usize,
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<(CofactorSubArenaView<'a>, usize)> {
        if offset_u64 == 0 {
            return Some((CofactorSubArenaView::empty(), cursor));
        }
        let start = usize::try_from(offset_u64).ok()?;
        if start != cursor || !start.is_multiple_of(64) {
            return None;
        }
        let hdr_size = core::mem::size_of::<RawCofactorSubArenaHeader>();
        let hdr_end = start.checked_add(hdr_size)?;
        let hdr: &RawCofactorSubArenaHeader =
            bytemuck::try_from_bytes(section_bytes.get(start..hdr_end)?).ok()?;
        let len = usize::try_from(hdr.padded_byte_len).ok()?;
        if hdr.magic != PV3D_COFACTOR_MAGIC || len < hdr_size || !len.is_multiple_of(64) {
            return None;
        }
        let end = start.checked_add(len)?;
        let sub_slice = section_bytes.get(start..end)?;
        let view = match validation {
            SubArenaValidationMode::FullValidation => {
                CofactorSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            }
            SubArenaValidationMode::PreValidatedO1 => {
                CofactorSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            }
        };
        Some((view, end))
    }

    fn parse_gap_at(
        section_bytes: &'a [u8],
        offset_u64: u64,
        cursor: usize,
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<(PolymerGapSubArenaView<'a>, usize)> {
        if offset_u64 == 0 {
            return Some((PolymerGapSubArenaView::empty(), cursor));
        }
        let start = usize::try_from(offset_u64).ok()?;
        if start != cursor || !start.is_multiple_of(64) {
            return None;
        }
        let hdr_size = core::mem::size_of::<RawPolymerGapSubArenaHeader>();
        let hdr_end = start.checked_add(hdr_size)?;
        let hdr: &RawPolymerGapSubArenaHeader =
            bytemuck::try_from_bytes(section_bytes.get(start..hdr_end)?).ok()?;
        let len = usize::try_from(hdr.padded_byte_len).ok()?;
        if hdr.magic != PV3D_GAP_MAGIC || len < hdr_size || !len.is_multiple_of(64) {
            return None;
        }
        let end = start.checked_add(len)?;
        let sub_slice = section_bytes.get(start..end)?;
        let view = match validation {
            SubArenaValidationMode::FullValidation => {
                PolymerGapSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            }
            SubArenaValidationMode::PreValidatedO1 => {
                PolymerGapSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            }
        };
        Some((view, end))
    }

    fn parse_assembly_at(
        section_bytes: &'a [u8],
        offset_u64: u64,
        cursor: usize,
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<(AssemblySubArenaView<'a>, usize)> {
        if offset_u64 == 0 {
            return Some((AssemblySubArenaView::empty(), cursor));
        }
        let start = usize::try_from(offset_u64).ok()?;
        if start != cursor || !start.is_multiple_of(64) {
            return None;
        }
        let hdr_size = core::mem::size_of::<RawAssemblyOpSubArenaHeader>();
        let hdr_end = start.checked_add(hdr_size)?;
        let hdr: &RawAssemblyOpSubArenaHeader =
            bytemuck::try_from_bytes(section_bytes.get(start..hdr_end)?).ok()?;
        let len = usize::try_from(hdr.padded_byte_len).ok()?;
        if hdr.magic != PV3D_ASSEMBLY_MAGIC || len < hdr_size || !len.is_multiple_of(64) {
            return None;
        }
        let end = start.checked_add(len)?;
        let sub_slice = section_bytes.get(start..end)?;
        let view = match validation {
            SubArenaValidationMode::FullValidation => {
                AssemblySubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            }
            SubArenaValidationMode::PreValidatedO1 => {
                AssemblySubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            }
        };
        Some((view, end))
    }

    fn parse_ref_seq_at(
        section_bytes: &'a [u8],
        offset_u64: u64,
        cursor: usize,
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<(RefSeqSubArenaView<'a>, usize)> {
        if offset_u64 == 0 {
            return Some((RefSeqSubArenaView::empty(), cursor));
        }
        let start = usize::try_from(offset_u64).ok()?;
        if start != cursor || !start.is_multiple_of(64) {
            return None;
        }
        let hdr_size = core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>();
        let hdr_end = start.checked_add(hdr_size)?;
        let hdr: &RawRefSeqSegmentSubArenaHeader =
            bytemuck::try_from_bytes(section_bytes.get(start..hdr_end)?).ok()?;
        let len = usize::try_from(hdr.padded_byte_len).ok()?;
        if hdr.magic != PV3D_REF_SEG_MAGIC || len < hdr_size || !len.is_multiple_of(64) {
            return None;
        }
        let end = start.checked_add(len)?;
        let sub_slice = section_bytes.get(start..end)?;
        let view = match validation {
            SubArenaValidationMode::FullValidation => {
                RefSeqSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            }
            SubArenaValidationMode::PreValidatedO1 => {
                RefSeqSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            }
        };
        Some((view, end))
    }

    fn parse_disulfide_at(
        section_bytes: &'a [u8],
        offset_u64: u64,
        cursor: usize,
        expected_num_chains: usize,
        validation: SubArenaValidationMode,
    ) -> Option<(DisulfideSubArenaView<'a>, usize)> {
        if offset_u64 == 0 {
            return Some((DisulfideSubArenaView::empty(), cursor));
        }
        let start = usize::try_from(offset_u64).ok()?;
        if start != cursor || !start.is_multiple_of(64) {
            return None;
        }
        let hdr_size = core::mem::size_of::<RawDisulfideSubArenaHeader>();
        let hdr_end = start.checked_add(hdr_size)?;
        let hdr: &RawDisulfideSubArenaHeader =
            bytemuck::try_from_bytes(section_bytes.get(start..hdr_end)?).ok()?;
        let len = usize::try_from(hdr.padded_byte_len).ok()?;
        if hdr.magic != PV3D_DISULFIDE_MAGIC || len < hdr_size || !len.is_multiple_of(64) {
            return None;
        }
        let end = start.checked_add(len)?;
        let sub_slice = section_bytes.get(start..end)?;
        let view = match validation {
            SubArenaValidationMode::FullValidation => {
                DisulfideSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            }
            SubArenaValidationMode::PreValidatedO1 => {
                DisulfideSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            }
        };
        Some((view, end))
    }

    fn parse_optional_sub_arenas(
        section_bytes: &'a [u8],
        hdr: &RawSoaStructure3dHeader,
        expected_num_chains: usize,
        base_soa_end: usize,
        validation: SubArenaValidationMode,
    ) -> Option<ParsedOptionalSubArenas<'a>> {
        let (cofactors, after_cofactor) = Self::parse_cofactor_at(
            section_bytes,
            hdr.cofactor_arena_offset,
            base_soa_end,
            expected_num_chains,
            validation,
        )?;
        let (polymer_gaps, after_gap) = Self::parse_gap_at(
            section_bytes,
            hdr.gap_arena_offset,
            after_cofactor,
            expected_num_chains,
            validation,
        )?;
        let (assembly, after_asm) = Self::parse_assembly_at(
            section_bytes,
            hdr.assembly_arena_offset,
            after_gap,
            expected_num_chains,
            validation,
        )?;
        let (ref_segments, after_ref) = Self::parse_ref_seq_at(
            section_bytes,
            hdr.ref_arena_offset,
            after_asm,
            expected_num_chains,
            validation,
        )?;
        let (disulfides, tail_offset) = Self::parse_disulfide_at(
            section_bytes,
            hdr.disulfide_arena_offset,
            after_ref,
            expected_num_chains,
            validation,
        )?;

        Some(ParsedOptionalSubArenas {
            cofactors,
            polymer_gaps,
            assembly,
            ref_segments,
            disulfides,
            tail_offset,
        })
    }

    /// Returns `true` when Section 4 contains a `PV3DSSB1` Authoritative Disulfide Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_disulfide_sub_arena(&self) -> bool {
        self.disulfides.is_present()
    }

    /// Returns the zero-copy [`DisulfideSubArenaView`] for Section 4 (`PV3DSSB1`).
    #[inline]
    #[must_use]
    pub const fn disulfide_sub_arena(&self) -> DisulfideSubArenaView<'a> {
        self.disulfides
    }

    /// Looks up the authoritative `(intra_pairs, inter_positions)` slices for `chain_idx`
    /// in $O(\log N_{\text{ss}})$ time (`(&[], &[])` when absent or disulfide-free).
    #[inline]
    #[must_use]
    pub fn chain_disulfides(&self, chain_idx: usize) -> (&'a [RawDisulfidePair], &'a [u16]) {
        self.disulfides.chain_disulfides(chain_idx)
    }

    /// Looks up the authoritative intra-chain [`RawDisulfidePair`] slice for `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_intra_disulfide_pairs(&self, chain_idx: usize) -> &'a [RawDisulfidePair] {
        self.disulfides.chain_intra_pairs(chain_idx)
    }

    /// Looks up the authoritative inter-chain disulfide `ModelAtomIdx0` slice for `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_interchain_disulfide_positions(&self, chain_idx: usize) -> &'a [u16] {
        self.disulfides.chain_inter_positions(chain_idx)
    }

    /// Returns `true` when Section 4 contains a `PV3DREF1` Segment-Aware Reference Sequence Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_ref_seq_sub_arena(&self) -> bool {
        self.ref_segments.present
    }

    /// Returns the zero-copy [`RefSeqSubArenaView`] for Section 4 (`PV3DREF1`).
    #[inline]
    #[must_use]
    pub const fn ref_seq_sub_arena(&self) -> RefSeqSubArenaView<'a> {
        self.ref_segments
    }

    /// Looks up the zero-copy [`RawRefSeqSegment`] slice for `chain_idx` in $O(\log K)$ time
    /// (`&[]` for non-chimeric chains).
    #[inline]
    #[must_use]
    pub fn chain_ref_segments(&self, chain_idx: usize) -> &'a [RawRefSeqSegment] {
        self.ref_segments.chain_ref_segments(chain_idx)
    }

    /// Returns a zero-allocation iterator of sorted `P3dChainId` (`u32`) ordinals referencing `acc`
    /// inside `PV3DREF1` (`O(log M)`).
    #[inline]
    pub fn chain_ids_for_ref_accession(&self, acc: &str) -> impl Iterator<Item = u32> + 'a {
        self.ref_segments.chain_ids_for_ref_accession(acc)
    }

    /// Returns `true` iff `acc` appears in `PV3DREF1`'s sorted reverse accession index (`O(log M)`).
    #[inline]
    #[must_use]
    pub fn contains_ref_accession(&self, acc: &str) -> bool {
        self.ref_segments.contains_ref_accession(acc)
    }

    /// Returns the target-accession modeled atom count for `chain_idx` (`raw_span_len` on linear
    /// chains, or summed `PV3DREF1` segment lengths matching `target` on chimeric chains).
    #[inline]
    #[must_use]
    pub fn effective_target_atom_len(
        &self,
        chain_idx: usize,
        raw_span_len: u16,
        target: RefSegmentTarget<'_>,
    ) -> u16 {
        effective_target_atom_len_for_segments(
            self.chain_ref_segments(chain_idx),
            raw_span_len,
            target,
        )
    }

    /// Returns the zero-copy persisted [`crate::column_stats::P3dColumnStats`] if present in
    /// `.p3d` Section 4 (`ChainMetadataArena`, `INV-EXACT-INGEST-COLUMN-STATS`).
    #[inline]
    #[must_use]
    pub const fn column_stats(&self) -> Option<&'a crate::column_stats::P3dColumnStats> {
        self.column_stats
    }

    /// Returns `true` when Section 4 contains a `PV3DASM2` Entry-Level Biological Assembly 1 Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_assembly_sub_arena(&self) -> bool {
        self.assembly.present
    }

    /// Returns the zero-copy [`AssemblySubArenaView`] for Section 4 (`PV3DASM2`).
    #[inline]
    #[must_use]
    pub const fn assembly_sub_arena(&self) -> AssemblySubArenaView<'a> {
        self.assembly
    }

    /// Returns the number of shared assembly entries stored in Section 4 `PV3DASM2` (`0` when absent).
    #[inline]
    #[must_use]
    pub const fn assembly_entry_count(&self) -> usize {
        self.assembly.entry_count()
    }

    /// Returns the $O(1)$ per-chain [`RawChainAssemblyMeta`] for `chain_idx` (`None` when
    /// `PV3DASM2` is absent or `chain_idx` is out of bounds).
    #[inline]
    #[must_use]
    pub fn chain_assembly_meta(&self, chain_idx: usize) -> Option<RawChainAssemblyMeta> {
        self.assembly.chain_meta(chain_idx)
    }

    /// Returns the shared `PV3DASM2` entry ordinal for `chain_idx`, or `None` if absent/monomer.
    #[inline]
    #[must_use]
    pub fn assembly_entry_id(&self, chain_idx: usize) -> Option<u32> {
        self.assembly.entry_id_for_chain(chain_idx)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for shared `entry_id` (`&[]` when invalid).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_entry(&self, entry_id: u32) -> &'a [RawAssemblyOp] {
        self.assembly.ops_for_entry(entry_id)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for `chain_idx` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_chain(&self, chain_idx: usize) -> &'a [RawAssemblyOp] {
        self.assembly.ops_for_chain(chain_idx)
    }

    /// Returns `true` when Section 4 contains a `PV3DGAP1` Polymer Gap Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_polymer_gap_sub_arena(&self) -> bool {
        self.polymer_gaps.present
    }

    /// Returns the sorted `P3dChainId` (`u32`) list of all chains with internal polymer/peptide breaks.
    #[inline]
    #[must_use]
    pub const fn gap_chain_ids(&self) -> &'a [u32] {
        self.polymer_gaps.gap_chain_ids
    }

    /// Looks up the zero-copy sorted [`PolymerGapRun`] slice for `chain_idx` in $O(\log N_{\text{gapped}})$ time
    /// (`&[]` when `chain_idx` is 100% contiguous).
    #[inline]
    #[must_use]
    pub fn chain_gap_runs(&self, chain_idx: usize) -> &'a [PolymerGapRun] {
        if !self.polymer_gaps.present {
            return &[];
        }
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return &[];
        };
        let Ok(pos) = self.polymer_gaps.gap_chain_ids.binary_search(&chain_u32) else {
            return &[];
        };
        let start = self.polymer_gaps.gap_run_offsets[pos] as usize;
        let end = self.polymer_gaps.gap_run_offsets[pos + 1] as usize;
        self.polymer_gaps.gap_runs.get(start..end).unwrap_or(&[])
    }

    /// Returns `true` when Section 4 `metadata_arena` carries a retired legacy `PV3DSOA2` header
    /// magic, enabling fail-closed actionable `pvault ingest-3d` rebuild diagnostics.
    #[inline]
    #[must_use]
    pub fn detect_legacy_soa_v2_magic(section_bytes: &[u8]) -> bool {
        section_bytes
            .get(..8)
            .is_some_and(|m| m == PV3D_SOA_LEGACY_V2_MAGIC)
    }

    /// Returns `true` when Section 4 `metadata_arena` carries a retired legacy `PV3DSOA3` (`.p3d` v6)
    /// header magic, enabling fail-closed actionable `pvault ingest-3d` / `--raw-p3d` diagnostics.
    #[inline]
    #[must_use]
    pub fn detect_legacy_soa_v3_magic(section_bytes: &[u8]) -> bool {
        section_bytes
            .get(..8)
            .is_some_and(|m| m == PV3D_SOA_LEGACY_V3_MAGIC)
    }

    /// Returns `true` when Section 4 `metadata_arena` carries a retired legacy `PV3DCOF1` cofactor
    /// sub-arena magic at `cofactor_arena_offset`, enabling fail-closed actionable rebuild errors
    /// in `P3dPinnedIndexView::parse_and_validate`.
    #[inline]
    #[must_use]
    pub fn detect_legacy_cofactor_v1_magic(section_bytes: &[u8]) -> bool {
        let hdr_size = core::mem::size_of::<RawSoaStructure3dHeader>();
        let Some(hdr_bytes) = section_bytes.get(..hdr_size) else {
            return false;
        };
        let Ok(hdr) = bytemuck::try_from_bytes::<RawSoaStructure3dHeader>(hdr_bytes) else {
            return false;
        };
        if hdr.magic != PV3D_SOA_MAGIC || hdr.cofactor_arena_offset == 0 {
            return false;
        }
        let Ok(off) = usize::try_from(hdr.cofactor_arena_offset) else {
            return false;
        };
        section_bytes
            .get(off..off.saturating_add(8))
            .is_some_and(|m| m == PV3D_COFACTOR_LEGACY_V1_MAGIC)
    }

    /// Returns `true` when Section 4 contains a `PV3DCOF2` Cofactor & Ligand Contact Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_cofactor_sub_arena(&self) -> bool {
        self.cofactors.present
    }

    /// Returns the zero-copy [`CofactorSubArenaView`] for Section 4 (`PV3DCOF2`).
    #[inline]
    #[must_use]
    pub const fn cofactor_sub_arena(&self) -> CofactorSubArenaView<'a> {
        self.cofactors
    }

    /// Returns the sorted `P3dChainId` (`u32`) list of all chains that have at least one bound cofactor.
    #[inline]
    #[must_use]
    pub const fn contact_chain_ids(&self) -> &'a [u32] {
        self.cofactors.contact_chain_ids
    }

    /// Returns the sorted dictionary of distinct [`CofactorCode`]s present in the vault.
    #[inline]
    #[must_use]
    pub const fn cofactor_codes(&self) -> &'a [CofactorCode] {
        self.cofactors.cofactor_codes
    }

    /// Looks up the serialized `RoaringBitmap` byte slice of `P3dChainId`s binding `cofactor` in $O(\log K)$ time.
    #[inline]
    #[must_use]
    pub fn cofactor_bitmap_bytes(&self, cofactor: CofactorCode) -> Option<&'a [u8]> {
        self.cofactors.cofactor_bitmap_bytes(cofactor)
    }

    /// Returns a zero-allocation iterator over per-ligand [`LigandContactEntry`] records bound
    /// within `<= 4.5 Å` of `chain_idx` in strictly ascending [`CofactorCode`] order.
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries_iter(&self, chain_idx: usize) -> ChainLigandEntriesIter<'a> {
        self.cofactors.chain_ligand_entries_iter(chain_idx)
    }

    /// Returns all per-ligand [`LigandContactEntry`] records bound within `<= 4.5 Å` of `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries(&self, chain_idx: usize) -> Vec<LigandContactEntry<'a>> {
        self.cofactors.chain_ligand_entries(chain_idx)
    }

    /// Returns the sorted [`CofactorCode`]s bound within `<= 4.5 Å` of `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactors(&self, chain_idx: usize) -> Vec<CofactorCode> {
        self.cofactors.chain_cofactors(chain_idx)
    }

    /// Returns the zero-copy slice of 0-based `ModelAtomIdx0` residue positions within `<= 4.5 Å`
    /// of bound cofactors on `chain_idx` (concatenated per-ligand slices; see
    /// [`Self::chain_cofactor_contact_positions_union`] for a sorted deduplicated chain-wide union).
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions(&self, chain_idx: usize) -> &'a [u16] {
        self.cofactors.chain_cofactor_contact_positions(chain_idx)
    }

    /// Returns the strictly ascending, deduplicated chain-wide union of 0-based `ModelAtomIdx0`
    /// residue positions within `<= 4.5 Å` of any bound cofactor on `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions_union(&self, chain_idx: usize) -> Vec<u16> {
        self.cofactors
            .chain_cofactor_contact_positions_union(chain_idx)
    }

    #[inline]
    #[must_use]
    pub const fn num_chains(&self) -> usize {
        self.num_chains
    }

    /// Returns `true` unconditionally in `.p3d` v6 (`PV3DSOA3`), where `LicenseKind` is mandatory.
    #[inline]
    #[must_use]
    pub const fn has_explicit_license_column(&self) -> bool {
        true
    }

    #[inline]
    #[must_use]
    pub const fn u8_column(&self, id: Structure3dColumnId) -> &'a [u8] {
        self.u8_columns[id.as_usize()]
    }

    #[inline]
    #[must_use]
    pub const fn u8_column_padded(&self, id: Structure3dColumnId) -> &'a [u8] {
        self.u8_columns_padded[id.as_usize()]
    }

    /// Evaluates a conjunction of [`CompiledStructure3dPredicate`]s across up to 64 contiguous chains
    /// starting at `base_chain_idx` using AVX2 32-wide range comparisons (`eval_u8_range_mask64`),
    /// short-circuiting as soon as the 64-chain bitmask becomes `0` (`INV-P3-SOA-3D`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64(
        &self,
        preds: &[CompiledStructure3dPredicate],
        base_chain_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let mut mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        for cp in preds {
            mask &= cp.evaluate_soa_chunk64(self, base_chain_idx, n);
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    #[inline]
    #[must_use]
    pub const fn resolution_hundredths(&self) -> &'a [u16] {
        self.resolution_hundredths
    }

    #[inline]
    #[must_use]
    pub const fn conf_counts(&self) -> &'a [u16] {
        self.conf_counts
    }

    /// Zero-copy slice of raw days-since-`1970-01-01` release dates (`0` = unknown, `1..=65,535` =
    /// `1970-01-02..=2149-06-06`) across all chains (`INV-P3D-V6-RELEASE-DATE-1`).
    #[inline]
    #[must_use]
    pub const fn release_date_days(&self) -> &'a [u16] {
        self.release_date_days
    }

    /// Returns the decoded [`StructureReleaseDate`] for `chain_idx` (`None` when unknown/`0` or
    /// out of bounds).
    #[inline]
    #[must_use]
    pub fn release_date(&self, chain_idx: usize) -> Option<StructureReleaseDate> {
        self.release_date_days
            .get(chain_idx)
            .copied()
            .and_then(StructureReleaseDate::from_days_since_epoch)
    }

    /// Summarizes release-date coverage and `min..=max` range across all chains in a single
    /// linear scan over the contiguous `release_date_days` column.
    #[must_use]
    pub fn summarize_release_dates(&self) -> ReleaseDateSummary {
        let mut populated_chains = 0u64;
        let mut min_raw = u16::MAX;
        let mut max_raw = 0u16;
        for &days in self.release_date_days {
            if days != 0 {
                populated_chains += 1;
                if days < min_raw {
                    min_raw = days;
                }
                if days > max_raw {
                    max_raw = days;
                }
            }
        }
        ReleaseDateSummary {
            populated_chains,
            total_chains: self.release_date_days.len() as u64,
            min_date: if populated_chains > 0 {
                StructureReleaseDate::from_days_since_epoch(min_raw)
            } else {
                None
            },
            max_date: if populated_chains > 0 {
                StructureReleaseDate::from_days_since_epoch(max_raw)
            } else {
                None
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn mean_plddt_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::MeanPlddt.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn min_plddt_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::MinPlddt.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn source_kind(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::SourceKind.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn source(&self, chain_idx: usize) -> Option<StructureSource> {
        StructureSource::from_u8(self.source_kind(chain_idx))
    }

    /// Returns `Some(mean_plddt)` (`0..=100`) strictly when `chain_idx` belongs to a predicted
    /// dataset (`!src.is_experimental()`) with an annotated `pLDDT` score (`<= 100`).
    #[inline]
    #[must_use]
    pub const fn predicted_mean_plddt_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if !src.is_experimental() => {
                decode_predicted_plddt_q(self.mean_plddt_q(chain_idx))
            }
            _ => None,
        }
    }

    /// Returns `Some(min_plddt)` (`0..=100`) strictly when `chain_idx` belongs to a predicted
    /// dataset (`!src.is_experimental()`) with an annotated `pLDDT` score (`<= 100`).
    #[inline]
    #[must_use]
    pub const fn predicted_min_plddt_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if !src.is_experimental() => {
                decode_predicted_plddt_q(self.min_plddt_q(chain_idx))
            }
            _ => None,
        }
    }

    /// Returns `Some(mean_bfactor_h)` (`1..=255` half-steps) strictly when `chain_idx` belongs to
    /// an experimental dataset (`src.is_experimental()`) with positive $B$-factor annotations.
    #[inline]
    #[must_use]
    pub const fn experimental_mean_bfactor_half_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if src.is_experimental() => {
                let q = self.mean_plddt_q(chain_idx);
                if q == 0 { None } else { Some(q) }
            }
            _ => None,
        }
    }

    /// Returns `Some(max_bfactor_h)` (`1..=255` half-steps) strictly when `chain_idx` belongs to
    /// an experimental dataset (`src.is_experimental()`) with positive $B$-factor annotations.
    #[inline]
    #[must_use]
    pub const fn experimental_max_bfactor_half_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if src.is_experimental() => {
                let q = self.min_plddt_q(chain_idx);
                if q == 0 { None } else { Some(q) }
            }
            _ => None,
        }
    }

    /// Returns `Some(mean_b_factor_ang_sq)` (`0.5..=127.5 Å²`) strictly on experimental chains
    /// with positive Debye-Waller $B$-factors (`None` on predicted and Solution NMR `0` chains).
    #[inline]
    #[must_use]
    pub fn experimental_mean_bfactor_at(&self, chain_idx: usize) -> Option<f32> {
        self.experimental_mean_bfactor_half_at(chain_idx)
            .and_then(dequantize_experimental_bfactor_half)
    }

    /// Returns `Some(max_b_factor_ang_sq)` (`0.5..=127.5 Å²`) strictly on experimental chains
    /// with positive Debye-Waller $B$-factors (`None` on predicted and Solution NMR `0` chains).
    #[inline]
    #[must_use]
    pub fn experimental_max_bfactor_at(&self, chain_idx: usize) -> Option<f32> {
        self.experimental_max_bfactor_half_at(chain_idx)
            .and_then(dequantize_experimental_bfactor_half)
    }

    /// Resolves the canonical `(source_label, license_spdx)` static strings for `chain_idx`,
    /// falling back from an explicit Section 4 license column entry to the source's default SPDX
    /// license and `"unknown"` when absent or out of bounds.
    #[inline]
    #[must_use]
    pub const fn source_and_license_labels(
        &self,
        chain_idx: usize,
    ) -> (&'static str, &'static str) {
        if chain_idx >= self.num_chains {
            return ("unknown", "unknown");
        }
        let src = self.source(chain_idx);
        let source_label = match src {
            Some(s) => s.as_str(),
            None => "unknown",
        };
        let lic = match self.license_kind(chain_idx) {
            Some(l) => Some(l),
            None => match src {
                Some(s) => Some(s.default_license_kind()),
                None => None,
            },
        };
        let license_label = match lic {
            Some(l) => l.default_spdx_id(),
            None => "unknown",
        };
        (source_label, license_label)
    }

    /// Aggregates per-source chain counts in a single contiguous byte-array pass over
    /// `Structure3dColumnId::SourceKind`, ordered deterministically by descending `chain_count`
    /// and tie-broken by [`StructureSource::priority_rank`].
    #[must_use]
    pub fn summarize_sources(&self) -> Vec<crate::types::StructureSourceSummaryDto> {
        let mut counts = [0u64; 256];
        for &b in self.u8_columns[Structure3dColumnId::SourceKind.as_usize()] {
            counts[b as usize] += 1;
        }
        let mut out = Vec::new();
        for src in StructureSource::ALL {
            let cnt = counts[src.as_u8() as usize];
            if cnt > 0 {
                out.push((
                    src,
                    crate::types::StructureSourceSummaryDto::from_source(
                        src,
                        src.default_license_kind(),
                        cnt,
                    ),
                ));
            }
        }
        out.sort_by(|(sa, a), (sb, b)| {
            b.chain_count
                .cmp(&a.chain_count)
                .then_with(|| sa.priority_rank().cmp(&sb.priority_rank()))
        });
        out.into_iter().map(|(_, dto)| dto).collect()
    }

    /// Aggregates per-license chain counts in a single contiguous byte-array pass over
    /// `Structure3dColumnId::LicenseKind` (or derives them in $O(1)$ across `StructureSource::ALL`
    /// from [`Self::summarize_sources`] when `has_explicit_license_col` is false).
    #[must_use]
    pub fn summarize_licenses(&self) -> Vec<(LicenseKind, u64)> {
        let mut counts = [0u64; 256];
        if self.has_explicit_license_column() {
            let lic_col = self.u8_columns[Structure3dColumnId::LicenseKind.as_usize()];
            let src_col = self.u8_columns[Structure3dColumnId::SourceKind.as_usize()];
            for (&raw_lic, &raw_src) in lic_col.iter().zip(src_col.iter()) {
                let effective = if raw_lic != 0 {
                    raw_lic
                } else {
                    StructureSource::from_u8(raw_src)
                        .unwrap_or(StructureSource::Custom)
                        .default_license_kind()
                        .as_u8()
                };
                counts[usize::from(effective)] += 1;
            }
        } else {
            for dto in self.summarize_sources() {
                counts[usize::from(dto.license_kind.as_u8())] += dto.chain_count;
            }
        }
        let mut out = Vec::new();
        for lic in LicenseKind::ALL {
            let cnt = counts[usize::from(lic.as_u8())];
            if cnt > 0 {
                out.push((lic, cnt));
            }
        }
        out
    }

    /// Returns the raw `LicenseKind` discriminant (`1..=255`) for `chain_idx`, transparently
    /// deriving from `source_kind` on legacy 6-column `.p3d` vaults (`license_col_offset == 0`).
    #[inline]
    #[must_use]
    pub const fn license_kind_raw(&self, chain_idx: usize) -> u8 {
        if self.has_explicit_license_column() {
            let raw = self.u8_columns[Structure3dColumnId::LicenseKind.as_usize()][chain_idx];
            if raw != 0 {
                return raw;
            }
        }
        match self.source(chain_idx) {
            Some(src) => src.default_license_kind().as_u8(),
            None => 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn license_kind(&self, chain_idx: usize) -> Option<LicenseKind> {
        LicenseKind::from_raw(self.license_kind_raw(chain_idx))
    }

    #[inline]
    #[must_use]
    pub const fn helix_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::HelixPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn sheet_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::SheetPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn coil_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::CoilPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub fn secondary_structure_pcts(&self, chain_idx: usize) -> (f32, f32, f32) {
        (
            f32::from(self.helix_pct_q(chain_idx)) * 0.5,
            f32::from(self.sheet_pct_q(chain_idx)) * 0.5,
            f32::from(self.coil_pct_q(chain_idx)) * 0.5,
        )
    }

    #[inline]
    #[must_use]
    pub const fn resolution_hundredths_at(&self, chain_idx: usize) -> u16 {
        self.resolution_hundredths[chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn resolution(&self, chain_idx: usize) -> Option<ExperimentalResolution> {
        ExperimentalResolution::from_hundredths(self.resolution_hundredths[chain_idx])
    }

    #[inline]
    #[must_use]
    pub const fn conf_count(&self, chain_idx: usize) -> u16 {
        self.conf_counts[chain_idx]
    }
}

#[cfg(test)]
mod source_license_label_tests {
    use super::*;

    #[test]
    fn source_and_license_labels_cover_override_default_unknown_and_oob() {
        let sources = [
            StructureSource::AfdbSwissProt.as_u8(),
            StructureSource::WwPdb.as_u8(),
            255u8, // invalid source discriminant
        ];
        let licenses = [
            LicenseKind::Cc0PublicDomain.as_u8(), // explicit override on AFDB
            0u8,                                  // fallback to WwPdb default license
            0u8,                                  // unknown license
        ];
        let mut cols: [&[u8]; Structure3dColumnId::COUNT] = [&[]; Structure3dColumnId::COUNT];
        cols[Structure3dColumnId::SourceKind.as_usize()] = &sources;
        cols[Structure3dColumnId::LicenseKind.as_usize()] = &licenses;
        let view = SoaStructure3dView {
            num_chains: 3,
            u8_columns: cols,
            u8_columns_padded: cols,
            resolution_hundredths: &[0; 3],
            conf_counts: &[1; 3],
            release_date_days: &[0; 3],
            cofactors: CofactorSubArenaView::empty(),
            polymer_gaps: PolymerGapSubArenaView::empty(),
            assembly: AssemblySubArenaView::empty(),
            ref_segments: RefSeqSubArenaView::empty(),
            disulfides: DisulfideSubArenaView::empty(),
            column_stats: None,
        };
        assert_eq!(
            view.source_and_license_labels(0),
            (
                StructureSource::AfdbSwissProt.as_str(),
                LicenseKind::Cc0PublicDomain.default_spdx_id()
            )
        );
        assert_eq!(
            view.source_and_license_labels(1),
            (
                StructureSource::WwPdb.as_str(),
                StructureSource::WwPdb
                    .default_license_kind()
                    .default_spdx_id()
            )
        );
        assert_eq!(view.source_and_license_labels(2), ("unknown", "unknown"));
        assert_eq!(view.source_and_license_labels(99), ("unknown", "unknown"));
    }
}
