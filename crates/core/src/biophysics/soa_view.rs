//! Zero-copy Structure-of-Arrays (`SoaBiophysView`) and 64B planar zone-map evaluation.

use super::{
    BIOPHYS_COUNT_SENTINEL_U8, BIOPHYS_MW_SENTINEL_U16, BiophysicsColumnId,
    CompiledBiophysPredicate, CompiledBiophysRepr, ConstructTopologyMetrics,
    MW_OVERFLOW_MIN_ZONE_DECA, MwEvalSpec, PVSOA_BIOPHYS_MAGIC, RawSeqBiophys, RawSoaBiophysHeader,
    SoaChunk64EvalCtx, ZoneMatch, cluster_seq_len_bounds_from_mw, eval_pct_sentinel_member,
    eval_u8_range_mask64, eval_u8_range_mask64_exact, eval_u16_range_mask64, i8_to_u8_biased,
    member_cys_pct_q, member_mw_deca_da, member_pro_pct_q, mw_deca_exact, mw_seq_len_may_overflow,
    pct_lut_contains,
};
use crate::types::{
    CLUSTER_TERMINI_ZONE_ANY_C_FALSE, CLUSTER_TERMINI_ZONE_ANY_C_TRUE,
    CLUSTER_TERMINI_ZONE_ANY_N_FALSE, CLUSTER_TERMINI_ZONE_ANY_N_TRUE,
    CLUSTER_TERMINI_ZONE_VALID_MASK, CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterBiophysZone,
    SequenceTermini, TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL,
    aligned_cluster_termini_zones_byte_len, aligned_soa_bitplane_byte_len,
    soa_biophys_zones_offset, soa_cluster_termini_zones_offset, soa_intact_c_term_bits_offset,
    soa_intact_n_term_bits_offset, unpack_topology_cc, unpack_topology_sp, unpack_topology_tm,
};

/// Zero-copy Structure-of-Arrays (`SoA`) view over the 15 full-vault `1 B/seq` biophysical columns,
/// Range B singleton-restricted Column 15 (`MeanResidueMass`, `INV-SOA-COL13-SINGLETON`),
/// planar 64-byte-aligned multi-member cluster zone maps, and `PVSOA21` 64-bit terminus intactness
/// bit-planes (`intact_n_term_bits`, `intact_c_term_bits`, `cluster_termini_zones`, `INV-TERMINUS-SIMD64-1`).
#[derive(Copy, Clone, Debug)]
pub struct SoaBiophysView<'a> {
    pub(super) header: &'a RawSoaBiophysHeader,
    pub(super) num_seqs: usize,
    pub(super) num_multi_clusters: usize,
    pub(super) multi_member_seq_end: usize,
    pub(super) columns: [&'a [u8]; BiophysicsColumnId::COUNT],
    pub(super) zone_min_cols: [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    pub(super) zone_max_cols: [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    pub(super) zone_min_mw: &'a [u16],
    pub(super) zone_max_mw: &'a [u16],
    pub(super) cluster_mean_res_mass_q: &'a [u8],
    pub(super) intact_n_term_words: &'a [u64],
    pub(super) intact_c_term_words: &'a [u64],
    pub(super) cluster_termini_zones: &'a [u8],
    pub(super) column_stats: Option<&'a crate::column_stats::VaultColumnStats>,
    pub(super) overflow: Option<super::BiophysOverflowView<'a>>,
}

type ParsedPlanarZones<'a> = (
    [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    &'a [u16],
    &'a [u16],
    &'a [u8],
    usize,
);

type ParsedTerminiPlanes<'a> = (&'a [u64], &'a [u64], &'a [u8], usize);

#[derive(Copy, Clone)]
struct ZoneChunk64Ctx {
    base_cluster: usize,
    n: usize,
    alive_mask: u64,
    need_all_match: bool,
}

impl<'a> SoaBiophysView<'a> {
    #[inline]
    fn parse_columns(
        section_bytes: &'a [u8],
        hdr: &RawSoaBiophysHeader,
        hdr_size: usize,
        expected_num_seqs: usize,
        expected_num_multi_clusters: usize,
    ) -> Option<([&'a [u8]; BiophysicsColumnId::COUNT], usize, usize)> {
        let mut cols = [&[][..]; BiophysicsColumnId::COUNT];
        let mut multi_member_seq_end = 0usize;
        let mut prev_aligned_end = hdr_size;
        for (i, desc) in hdr.columns.iter().enumerate() {
            let start = usize::try_from(desc.offset).ok()?;
            let len = usize::try_from(desc.byte_len).ok()?;
            if usize::from(desc.column_id) != i
                || desc.reserved != 0
                || !start.is_multiple_of(crate::types::BIOPHYS_ZONES_ALIGN)
                || start < prev_aligned_end
            {
                return None;
            }
            if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
                if len > expected_num_seqs {
                    return None;
                }
                multi_member_seq_end = expected_num_seqs - len;
                if expected_num_multi_clusters == 0 && multi_member_seq_end != 0 {
                    return None;
                }
                if expected_num_multi_clusters > 0
                    && multi_member_seq_end < expected_num_multi_clusters
                {
                    return None;
                }
            } else if len != expected_num_seqs {
                return None;
            }
            let end = start.checked_add(len)?;
            cols[i] = section_bytes.get(start..end)?;
            prev_aligned_end = start.checked_add(crate::types::aligned_soa_column_byte_len(len))?;
        }
        Some((cols, multi_member_seq_end, prev_aligned_end))
    }

    #[inline]
    fn parse_planar_zones(
        section_bytes: &'a [u8],
        zones_start: usize,
        expected_num_multi_clusters: usize,
    ) -> Option<ParsedPlanarZones<'a>> {
        let mut zone_min_cols = [&[][..]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        let mut zone_max_cols = [&[][..]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        if expected_num_multi_clusters == 0 {
            if zones_start > section_bytes.len() {
                return None;
            }
            return Some((
                zone_min_cols,
                zone_max_cols,
                &[][..],
                &[][..],
                &[][..],
                zones_start,
            ));
        }
        let c_stride = crate::types::aligned_member_u8_col_byte_len(expected_num_multi_clusters);
        let mw_stride = crate::types::aligned_zone_mw_byte_len(expected_num_multi_clusters);
        let mw_raw_len = expected_num_multi_clusters.checked_mul(core::mem::size_of::<u16>())?;
        let mut cur = zones_start;
        for slot in &mut zone_min_cols {
            let end = cur.checked_add(c_stride)?;
            *slot = section_bytes.get(cur..end)?;
            cur = end;
        }
        for slot in &mut zone_max_cols {
            let end = cur.checked_add(c_stride)?;
            *slot = section_bytes.get(cur..end)?;
            cur = end;
        }
        let min_mw_bytes = section_bytes.get(cur..cur.checked_add(mw_raw_len)?)?;
        let min_mw: &[u16] = bytemuck::try_cast_slice(min_mw_bytes).ok()?;
        cur = cur.checked_add(mw_stride)?;
        let max_mw_bytes = section_bytes.get(cur..cur.checked_add(mw_raw_len)?)?;
        let max_mw: &[u16] = bytemuck::try_cast_slice(max_mw_bytes).ok()?;
        cur = cur.checked_add(mw_stride)?;
        let mass_end = cur.checked_add(c_stride)?;
        let mass_padded = section_bytes.get(cur..mass_end)?;
        Some((
            zone_min_cols,
            zone_max_cols,
            min_mw,
            max_mw,
            &mass_padded[..expected_num_multi_clusters],
            mass_end,
        ))
    }

    #[inline]
    fn parse_termini_planes_and_zones(
        section_bytes: &'a [u8],
        hdr: &RawSoaBiophysHeader,
        zones_end: usize,
        counts: (usize, usize, usize),
        verify_padding: bool,
    ) -> Option<ParsedTerminiPlanes<'a>> {
        let (expected_num_seqs, expected_num_multi_clusters, multi_member_seq_end) = counts;
        let n_bits_off = usize::try_from(hdr.intact_n_term_bits_offset).ok()?;
        let c_bits_off = usize::try_from(hdr.intact_c_term_bits_offset).ok()?;
        let cz_off = usize::try_from(hdr.cluster_termini_zones_offset).ok()?;
        if n_bits_off
            != soa_intact_n_term_bits_offset(
                expected_num_seqs,
                expected_num_multi_clusters,
                multi_member_seq_end,
            )
            || n_bits_off != zones_end
            || c_bits_off
                != soa_intact_c_term_bits_offset(
                    expected_num_seqs,
                    expected_num_multi_clusters,
                    multi_member_seq_end,
                )
            || cz_off
                != soa_cluster_termini_zones_offset(
                    expected_num_seqs,
                    expected_num_multi_clusters,
                    multi_member_seq_end,
                )
        {
            return None;
        }
        let intact_n_term_words = Self::parse_bitplane_words(
            section_bytes,
            n_bits_off,
            expected_num_seqs,
            verify_padding,
        )?;
        let intact_c_term_words = Self::parse_bitplane_words(
            section_bytes,
            c_bits_off,
            expected_num_seqs,
            verify_padding,
        )?;
        let (cluster_termini_zones, termini_zones_end) = Self::parse_cluster_termini_zones(
            section_bytes,
            cz_off,
            expected_num_multi_clusters,
            verify_padding,
        )?;
        Some((
            intact_n_term_words,
            intact_c_term_words,
            cluster_termini_zones,
            termini_zones_end,
        ))
    }

    #[inline]
    fn parse_bitplane_words(
        section_bytes: &'a [u8],
        offset: usize,
        expected_num_seqs: usize,
        verify_padding: bool,
    ) -> Option<&'a [u64]> {
        if !offset.is_multiple_of(crate::types::BIOPHYS_ZONES_ALIGN) {
            return None;
        }
        let padded_len = aligned_soa_bitplane_byte_len(expected_num_seqs);
        if expected_num_seqs == 0 {
            return (offset <= section_bytes.len()).then_some(&[][..]);
        }
        let num_words = expected_num_seqs.div_ceil(64);
        let raw_byte_len = num_words.checked_mul(core::mem::size_of::<u64>())?;
        let padded_slice = section_bytes.get(offset..offset.checked_add(padded_len)?)?;
        if verify_padding && padded_slice[raw_byte_len..].iter().any(|&b| b != 0) {
            return None;
        }
        let words: &'a [u64] = bytemuck::try_cast_slice(&padded_slice[..raw_byte_len]).ok()?;
        if verify_padding {
            let rem_bits = expected_num_seqs & 63;
            if rem_bits != 0 {
                let last_word = *words.last()?;
                if (last_word >> rem_bits) != 0 {
                    return None;
                }
            }
        }
        Some(words)
    }

    #[inline]
    fn parse_cluster_termini_zones(
        section_bytes: &'a [u8],
        offset: usize,
        expected_num_multi_clusters: usize,
        verify_padding: bool,
    ) -> Option<(&'a [u8], usize)> {
        if !offset.is_multiple_of(crate::types::BIOPHYS_ZONES_ALIGN) {
            return None;
        }
        let padded_len = aligned_cluster_termini_zones_byte_len(expected_num_multi_clusters);
        let end = offset.checked_add(padded_len)?;
        let padded_slice = section_bytes.get(offset..end)?;
        let active = &padded_slice[..expected_num_multi_clusters];
        if verify_padding
            && padded_slice[expected_num_multi_clusters..]
                .iter()
                .any(|&b| b != 0)
        {
            return None;
        }
        Some((active, end))
    }

    /// Inspects `RawSoaBiophysHeader.biophys_algo_fingerprint` from `section_bytes` in $O(1)$
    /// without touching cold tail pages, returning `None` if the header is truncated, unaligned,
    /// or does not carry `PVSOA_BIOPHYS_MAGIC`.
    #[inline]
    #[must_use]
    pub fn read_header_fingerprint(section_bytes: &[u8]) -> Option<u64> {
        let hdr_size = core::mem::size_of::<RawSoaBiophysHeader>();
        let hdr_slice = section_bytes.get(..hdr_size)?;
        let hdr: &RawSoaBiophysHeader = bytemuck::try_from_bytes(hdr_slice).ok()?;
        (hdr.magic == PVSOA_BIOPHYS_MAGIC).then_some(hdr.biophys_algo_fingerprint)
    }

    /// Parses and validates a zero-copy [`SoaBiophysView`] from `section_bytes` in $O(1)$ time.
    #[must_use]
    pub fn from_bytes(
        section_bytes: &'a [u8],
        expected_num_seqs: usize,
        expected_num_multi_clusters: usize,
    ) -> Option<Self> {
        Self::parse_inner(
            section_bytes,
            expected_num_seqs,
            expected_num_multi_clusters,
            true,
        )
    }

    /// Constructs a zero-copy [`SoaBiophysView`] over pre-validated `section_bytes` in $O(1)$ time
    /// without touching cold tail pages (`INV-INGEST-OVER-STARTUP`).
    #[inline]
    #[must_use]
    pub fn from_validated_bytes(
        section_bytes: &'a [u8],
        expected_num_seqs: usize,
        expected_num_multi_clusters: usize,
    ) -> Option<Self> {
        Self::parse_inner(
            section_bytes,
            expected_num_seqs,
            expected_num_multi_clusters,
            false,
        )
    }

    #[inline]
    fn parse_inner(
        section_bytes: &'a [u8],
        expected_num_seqs: usize,
        expected_num_multi_clusters: usize,
        verify_padding: bool,
    ) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawSoaBiophysHeader>();
        if section_bytes.len() < hdr_size {
            return None;
        }
        let hdr: &RawSoaBiophysHeader =
            bytemuck::try_from_bytes(&section_bytes[..hdr_size]).ok()?;
        if hdr.magic != PVSOA_BIOPHYS_MAGIC
            || hdr.biophys_algo_fingerprint != CURRENT_BIOPHYS_ALGO_FINGERPRINT
        {
            return None;
        }
        if usize::try_from(hdr.num_seqs).ok()? != expected_num_seqs
            || usize::try_from(hdr.num_multi_clusters).ok()? != expected_num_multi_clusters
        {
            return None;
        }

        let (cols, multi_member_seq_end, prev_aligned_end) = Self::parse_columns(
            section_bytes,
            hdr,
            hdr_size,
            expected_num_seqs,
            expected_num_multi_clusters,
        )?;

        let zones_start = usize::try_from(hdr.zones_offset).ok()?;
        if zones_start != soa_biophys_zones_offset(expected_num_seqs, multi_member_seq_end)
            || zones_start < prev_aligned_end
        {
            return None;
        }
        let (
            zone_min_cols,
            zone_max_cols,
            zone_min_mw,
            zone_max_mw,
            cluster_mean_res_mass_q,
            zones_end,
        ) = Self::parse_planar_zones(section_bytes, zones_start, expected_num_multi_clusters)?;

        let (intact_n_term_words, intact_c_term_words, cluster_termini_zones, termini_zones_end) =
            Self::parse_termini_planes_and_zones(
                section_bytes,
                hdr,
                zones_end,
                (
                    expected_num_seqs,
                    expected_num_multi_clusters,
                    multi_member_seq_end,
                ),
                verify_padding,
            )?;

        let (column_stats, overflow) = if section_bytes.len() == termini_zones_end {
            (None, None)
        } else {
            let stats_size = core::mem::size_of::<crate::types::RawVaultColumnStats>();
            let stats_end = termini_zones_end.checked_add(stats_size)?;
            if section_bytes.len() < stats_end {
                return None;
            }
            let stats = Self::parse_trailing_column_stats(
                section_bytes,
                termini_zones_end,
                verify_padding,
            )?;
            let ovf = if section_bytes.len() == stats_end {
                None
            } else {
                Some(super::BiophysOverflowView::parse_from_bytes(
                    &section_bytes[stats_end..],
                    expected_num_seqs,
                    verify_padding,
                )?)
            };
            (Some(stats), ovf)
        };

        Some(Self {
            header: hdr,
            num_seqs: expected_num_seqs,
            num_multi_clusters: expected_num_multi_clusters,
            multi_member_seq_end,
            columns: cols,
            zone_min_cols,
            zone_max_cols,
            zone_min_mw,
            zone_max_mw,
            cluster_mean_res_mass_q,
            intact_n_term_words,
            intact_c_term_words,
            cluster_termini_zones,
            column_stats,
            overflow,
        })
    }

    #[inline]
    pub(super) fn parse_trailing_column_stats(
        section_bytes: &'a [u8],
        stats_start: usize,
        verify_padding: bool,
    ) -> Option<&'a crate::column_stats::VaultColumnStats> {
        let stats_size = core::mem::size_of::<crate::types::RawVaultColumnStats>();
        let stats_end = stats_start.checked_add(stats_size)?;
        let stats_bytes = section_bytes.get(stats_start..stats_end)?;
        let raw_stats: &'a crate::types::RawVaultColumnStats =
            bytemuck::try_from_bytes(stats_bytes).ok()?;
        if verify_padding && raw_stats.reserved != [0; 4] {
            return None;
        }
        Some(&raw_stats.stats)
    }

    /// Returns the zero-copy persisted [`crate::column_stats::VaultColumnStats`] if present in
    /// `SectionKind::BiophysIndex` (`INV-EXACT-INGEST-COLUMN-STATS`).
    #[inline]
    #[must_use]
    pub const fn column_stats(&self) -> Option<&'a crate::column_stats::VaultColumnStats> {
        self.column_stats
    }

    /// Returns the zero-copy trailing `PVOVF1` [`super::BiophysOverflowView`] if present in
    /// `SectionKind::BiophysIndex` (`None` on legacy pre-`PVOVF1` `PVSOA21` vaults, `INV-OVF-64B-MONOTONIC-1`).
    #[inline]
    #[must_use]
    pub const fn overflow(&self) -> Option<super::BiophysOverflowView<'a>> {
        self.overflow
    }

    /// Returns the exact unclamped `longest_idr` (`u16`) for `seq_idx`, consulting `PVOVF1`
    /// only when the `1 B/seq` column hits the `255` saturation sentinel.
    #[inline]
    #[must_use]
    pub fn exact_longest_idr(&self, seq_idx: usize) -> u16 {
        let Some(&q) = self.columns[BiophysicsColumnId::LongestIdr.as_usize()].get(seq_idx) else {
            return 0;
        };
        if q < TOPOLOGY_IDR_SENTINEL {
            return u16::from(q);
        }
        u32::try_from(seq_idx)
            .ok()
            .and_then(|sid| self.overflow?.lookup_longest_idr(sid))
            .unwrap_or(u16::from(q))
    }

    /// Returns the exact unclamped `tm_helices` (`u8`) for `seq_idx`, consulting `PVOVF1`
    /// only when bits `0..3` of `Topology` hit the `15` saturation sentinel.
    #[inline]
    #[must_use]
    pub fn exact_tm_helices(&self, seq_idx: usize) -> u8 {
        let Some(&top_q) = self.columns[BiophysicsColumnId::Topology.as_usize()].get(seq_idx)
        else {
            return 0;
        };
        let q = unpack_topology_tm(top_q);
        if q < TOPOLOGY_TM_SENTINEL {
            return q;
        }
        u32::try_from(seq_idx)
            .ok()
            .and_then(|sid| self.overflow?.lookup_tm_helices(sid))
            .unwrap_or(q)
    }

    /// Returns the exact unclamped `coiled_coils` (`u8`) for `seq_idx`, consulting `PVOVF1`
    /// only when bits `4..6` of `Topology` hit the `7` saturation sentinel.
    #[inline]
    #[must_use]
    pub fn exact_coiled_coils(&self, seq_idx: usize) -> u8 {
        let Some(&top_q) = self.columns[BiophysicsColumnId::Topology.as_usize()].get(seq_idx)
        else {
            return 0;
        };
        let q = unpack_topology_cc(top_q);
        if q < TOPOLOGY_CC_SENTINEL {
            return q;
        }
        u32::try_from(seq_idx)
            .ok()
            .and_then(|sid| self.overflow?.lookup_coiled_coils(sid))
            .unwrap_or(q)
    }

    /// Returns all 4 authoritative discrete construct-topology metrics (`has_signal_peptide`,
    /// `tm_helices`, `coiled_coils`, `longest_idr`) for `seq_idx` directly from Section 6 +
    /// `PVOVF1` (`INV-SECTION6-SINGLE-AUTHORITY-HYDRATION-2`), or `None` if `seq_idx >= num_seqs`.
    #[inline]
    #[must_use]
    pub fn exact_topology_metrics(&self, seq_idx: usize) -> Option<ConstructTopologyMetrics> {
        let &top_q = self.columns[BiophysicsColumnId::Topology.as_usize()].get(seq_idx)?;
        let &idr_q = self.columns[BiophysicsColumnId::LongestIdr.as_usize()].get(seq_idx)?;
        let sid_opt = u32::try_from(seq_idx).ok();
        let tm_q = unpack_topology_tm(top_q);
        let tm_helices = if tm_q < TOPOLOGY_TM_SENTINEL {
            tm_q
        } else {
            sid_opt
                .and_then(|sid| self.overflow?.lookup_tm_helices(sid))
                .unwrap_or(tm_q)
        };
        let cc_q = unpack_topology_cc(top_q);
        let coiled_coils = if cc_q < TOPOLOGY_CC_SENTINEL {
            cc_q
        } else {
            sid_opt
                .and_then(|sid| self.overflow?.lookup_coiled_coils(sid))
                .unwrap_or(cc_q)
        };
        let longest_idr = if idr_q < TOPOLOGY_IDR_SENTINEL {
            u16::from(idr_q)
        } else {
            sid_opt
                .and_then(|sid| self.overflow?.lookup_longest_idr(sid))
                .unwrap_or(u16::from(idr_q))
        };
        Some(ConstructTopologyMetrics {
            has_signal_peptide: unpack_topology_sp(top_q),
            signal_peptide_end: 0,
            tm_helices,
            coiled_coils,
            longest_idr,
        })
    }

    /// Returns `true` iff `self.overflow` is absent (`None`) and `seq_idx` hits at least one
    /// saturated discrete topology sentinel (`tm == 15`, `cc == 7`, or `longest_idr == 255`).
    /// Always returns `false` on ingested vaults carrying a `PVOVF1` tail.
    #[inline]
    #[must_use]
    pub fn has_unresolved_topology_sentinel(&self, seq_idx: usize) -> bool {
        if self.overflow.is_some() {
            return false;
        }
        let Some(&top_q) = self.columns[BiophysicsColumnId::Topology.as_usize()].get(seq_idx)
        else {
            return false;
        };
        let Some(&idr_q) = self.columns[BiophysicsColumnId::LongestIdr.as_usize()].get(seq_idx)
        else {
            return false;
        };
        unpack_topology_tm(top_q) == TOPOLOGY_TM_SENTINEL
            || unpack_topology_cc(top_q) == TOPOLOGY_CC_SENTINEL
            || idr_q == TOPOLOGY_IDR_SENTINEL
    }

    /// Returns the Section 6 biophysical algorithm provenance fingerprint stamped into
    /// [`RawSoaBiophysHeader::biophys_algo_fingerprint`] (`INV-SECTION6-BIOPHYS-PROVENANCE-1`).
    #[inline]
    #[must_use]
    pub const fn biophys_algo_fingerprint(&self) -> u64 {
        self.header.biophys_algo_fingerprint
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawSoaBiophysHeader {
        self.header
    }

    /// Returns the relative byte span (`start..end`) of `col_id` inside `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn column_relative_span(&self, col_id: BiophysicsColumnId) -> core::ops::Range<usize> {
        let desc = &self.header.columns[col_id.as_usize()];
        let start = usize::try_from(desc.offset).unwrap_or(0);
        let len = usize::try_from(desc.byte_len).unwrap_or(0);
        start..start.saturating_add(len)
    }

    /// Returns the relative byte span (`start..end`) of the contiguous planar columns region
    /// (`256..zones_offset`) inside `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn all_columns_relative_span(&self) -> core::ops::Range<usize> {
        let start = core::mem::size_of::<RawSoaBiophysHeader>();
        let end = usize::try_from(self.header.zones_offset).unwrap_or(start);
        start..end.max(start)
    }

    /// Returns the relative byte span (`start..end`) of the planar cluster zone region inside
    /// `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn zones_relative_span(&self) -> core::ops::Range<usize> {
        let start = usize::try_from(self.header.zones_offset).unwrap_or(0);
        let byte_len = crate::types::soa_biophys_zones_byte_len(self.num_multi_clusters);
        start..start.saturating_add(byte_len)
    }

    #[inline]
    #[must_use]
    pub const fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    #[inline]
    #[must_use]
    pub const fn num_multi_clusters(&self) -> usize {
        self.num_multi_clusters
    }

    #[inline]
    #[must_use]
    pub const fn multi_member_seq_end(&self) -> usize {
        self.multi_member_seq_end
    }

    #[inline]
    #[must_use]
    pub const fn column(&self, id: BiophysicsColumnId) -> &'a [u8] {
        self.columns[id.as_usize()]
    }

    /// Returns the Range B singleton-restricted `MeanResidueMass` column slice
    /// (`len == num_seqs - multi_member_seq_end`, `INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub const fn singleton_mean_res_mass_col(&self) -> &'a [u8] {
        self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
    }

    /// Returns the 64-byte-padded planar `zone_min` column for `col_id` (`0..13`).
    #[inline]
    #[must_use]
    pub const fn zone_min_col(&self, col_id: BiophysicsColumnId) -> &'a [u8] {
        let idx = col_id.as_usize();
        if idx < crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.zone_min_cols[idx]
        } else {
            &[]
        }
    }

    /// Returns the 64-byte-padded planar `zone_max` column for `col_id` (`0..13`).
    #[inline]
    #[must_use]
    pub const fn zone_max_col(&self, col_id: BiophysicsColumnId) -> &'a [u8] {
        let idx = col_id.as_usize();
        if idx < crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.zone_max_cols[idx]
        } else {
            &[]
        }
    }

    /// Returns the planar `min_mw_deca_da: [u16; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn zone_min_mw(&self) -> &'a [u16] {
        self.zone_min_mw
    }

    /// Returns the planar `max_mw_deca_da: [u16; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn zone_max_mw(&self) -> &'a [u16] {
        self.zone_max_mw
    }

    /// Returns the planar `cluster_mean_res_mass_q: [u8; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn cluster_mean_res_mass_q(&self) -> &'a [u8] {
        self.cluster_mean_res_mass_q
    }

    /// Returns the 64-bit word slice backing `intact_n_term_bits` (`[u64; ceil(num_seqs / 64)]`).
    #[inline]
    #[must_use]
    pub const fn intact_n_term_words(&self) -> &'a [u64] {
        self.intact_n_term_words
    }

    /// Returns the 64-bit word slice backing `intact_c_term_bits` (`[u64; ceil(num_seqs / 64)]`).
    #[inline]
    #[must_use]
    pub const fn intact_c_term_words(&self) -> &'a [u64] {
        self.intact_c_term_words
    }

    /// Returns 64-sequence word `chunk_idx` (`seq_idx = chunk_idx * 64 .. (chunk_idx + 1) * 64`)
    /// from `intact_n_term_bits` (`0` if out of bounds).
    #[inline]
    #[must_use]
    pub fn intact_n_term_word64(&self, chunk_idx: usize) -> u64 {
        self.intact_n_term_words
            .get(chunk_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Returns 64-sequence word `chunk_idx` (`seq_idx = chunk_idx * 64 .. (chunk_idx + 1) * 64`)
    /// from `intact_c_term_bits` (`0` if out of bounds).
    #[inline]
    #[must_use]
    pub fn intact_c_term_word64(&self, chunk_idx: usize) -> u64 {
        self.intact_c_term_words
            .get(chunk_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Returns `true` in $O(1)$ iff `seq_idx < num_seqs` has an intact biological N-terminus.
    #[inline]
    #[must_use]
    pub fn has_intact_n_term(&self, seq_idx: usize) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        ((self.intact_n_term_words[seq_idx >> 6] >> (seq_idx & 63)) & 1) != 0
    }

    /// Returns `true` in $O(1)$ iff `seq_idx < num_seqs` has an intact biological C-terminus.
    #[inline]
    #[must_use]
    pub fn has_intact_c_term(&self, seq_idx: usize) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        ((self.intact_c_term_words[seq_idx >> 6] >> (seq_idx & 63)) & 1) != 0
    }

    /// Returns the [`SequenceTermini`] flags for `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn seq_termini(&self, seq_idx: usize) -> SequenceTermini {
        SequenceTermini::from_flags(
            self.has_intact_n_term(seq_idx),
            self.has_intact_c_term(seq_idx),
        )
    }

    /// Returns `true` in $O(1)$ iff `seq_idx < num_seqs` has `has_signal_peptide` (`bit 7`) set in `Topology`.
    #[inline]
    #[must_use]
    pub fn has_signal_peptide(&self, seq_idx: usize) -> bool {
        self.columns[BiophysicsColumnId::Topology.as_usize()]
            .get(seq_idx)
            .copied()
            .is_some_and(unpack_topology_sp)
    }

    #[inline]
    fn extract_bitplane_word64(words: &[u64], base_seq_idx: usize) -> u64 {
        let word_idx = base_seq_idx >> 6;
        let bit_off = base_seq_idx & 63;
        let lo = words.get(word_idx).copied().unwrap_or(0);
        if bit_off == 0 {
            lo
        } else {
            let hi = words.get(word_idx + 1).copied().unwrap_or(0);
            (lo >> bit_off) | (hi << (64 - bit_off))
        }
    }

    /// Computes a 64-sequence bitmask starting at `base_seq_idx` (`count <= 64`) satisfying optional
    /// `req_intact_n` and `req_intact_c` constraints in $O(1)$ bitwise word operations (`INV-TERMINUS-SIMD64-1`).
    #[inline]
    #[must_use]
    pub fn termini_mask64_at(
        &self,
        base_seq_idx: usize,
        count: usize,
        req_intact_n: Option<bool>,
        req_intact_c: Option<bool>,
    ) -> u64 {
        let max_avail = self.num_seqs.saturating_sub(base_seq_idx);
        let n = count.min(max_avail).min(64);
        if n == 0 {
            return 0;
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut mask = valid_mask;
        if let Some(want_n) = req_intact_n {
            let w_n = Self::extract_bitplane_word64(self.intact_n_term_words, base_seq_idx);
            mask &= if want_n { w_n } else { !w_n };
        }
        if let Some(want_c) = req_intact_c {
            let w_c = Self::extract_bitplane_word64(self.intact_c_term_words, base_seq_idx);
            mask &= if want_c { w_c } else { !w_c };
        }
        mask
    }

    #[inline]
    fn count_set_bits_in_range(
        words: &[u64],
        num_seqs: usize,
        seq_range: core::ops::Range<usize>,
    ) -> u32 {
        let start = seq_range.start.min(num_seqs);
        let end = seq_range.end.min(num_seqs);
        if start >= end {
            return 0;
        }
        let start_w = start >> 6;
        let last_idx = end - 1;
        let end_w = last_idx >> 6;
        let start_mask = !0u64 << (start & 63);
        let end_rem = (last_idx & 63) + 1;
        let end_mask = if end_rem == 64 {
            u64::MAX
        } else {
            (1u64 << end_rem) - 1
        };
        if start_w == end_w {
            return (words[start_w] & start_mask & end_mask).count_ones();
        }
        let mut total = (words[start_w] & start_mask).count_ones();
        for &w in &words[(start_w + 1)..end_w] {
            total += w.count_ones();
        }
        total + (words[end_w] & end_mask).count_ones()
    }

    /// Counts sequences with `has_intact_n_term == true` in `seq_range` via masked `u64::count_ones()`.
    #[inline]
    #[must_use]
    pub fn count_intact_n_in_range(&self, seq_range: core::ops::Range<usize>) -> u32 {
        Self::count_set_bits_in_range(self.intact_n_term_words, self.num_seqs, seq_range)
    }

    /// Counts sequences with `has_intact_c_term == true` in `seq_range` via masked `u64::count_ones()`.
    #[inline]
    #[must_use]
    pub fn count_intact_c_in_range(&self, seq_range: core::ops::Range<usize>) -> u32 {
        Self::count_set_bits_in_range(self.intact_c_term_words, self.num_seqs, seq_range)
    }

    /// Returns the planar `cluster_termini_zones: [u8; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn cluster_termini_zones(&self) -> &'a [u8] {
        self.cluster_termini_zones
    }

    /// Returns the 4-bit `cluster_termini_zones` byte for multi-member cluster `c_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn cluster_termini_zone(&self, c_idx: usize) -> Option<u8> {
        self.cluster_termini_zones.get(c_idx).copied()
    }

    /// Classifies multi-member cluster `c_idx` against optional `req_intact_n` / `req_intact_c`
    /// constraints in $O(1)$ (`ZoneMatch::AllMatch`, `ZoneMatch::NoneMatch`, `ZoneMatch::SomeMayMatch`).
    #[inline]
    #[must_use]
    pub fn evaluate_cluster_termini_zone(
        &self,
        c_idx: usize,
        req_intact_n: Option<bool>,
        req_intact_c: Option<bool>,
    ) -> ZoneMatch {
        let Some(&z) = self.cluster_termini_zones.get(c_idx) else {
            return ZoneMatch::NoneMatch;
        };
        if (z & !CLUSTER_TERMINI_ZONE_VALID_MASK) != 0 {
            return ZoneMatch::SomeMayMatch;
        }
        let mut all_match = true;
        if let Some(want_n) = req_intact_n {
            let (must_have, forbid_for_all) = if want_n {
                (
                    CLUSTER_TERMINI_ZONE_ANY_N_TRUE,
                    CLUSTER_TERMINI_ZONE_ANY_N_FALSE,
                )
            } else {
                (
                    CLUSTER_TERMINI_ZONE_ANY_N_FALSE,
                    CLUSTER_TERMINI_ZONE_ANY_N_TRUE,
                )
            };
            if (z & must_have) == 0 {
                return ZoneMatch::NoneMatch;
            }
            if (z & forbid_for_all) != 0 {
                all_match = false;
            }
        }
        if let Some(want_c) = req_intact_c {
            let (must_have, forbid_for_all) = if want_c {
                (
                    CLUSTER_TERMINI_ZONE_ANY_C_TRUE,
                    CLUSTER_TERMINI_ZONE_ANY_C_FALSE,
                )
            } else {
                (
                    CLUSTER_TERMINI_ZONE_ANY_C_FALSE,
                    CLUSTER_TERMINI_ZONE_ANY_C_TRUE,
                )
            };
            if (z & must_have) == 0 {
                return ZoneMatch::NoneMatch;
            }
            if (z & forbid_for_all) != 0 {
                all_match = false;
            }
        }
        if all_match {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }

    /// Evaluates `(req_intact_n, req_intact_c)` across up to 64 multi-member clusters starting at
    /// `base_cluster`, returning `(alive_mask, all_match_mask)` restricted to `active_cluster_mask`.
    #[inline]
    #[must_use]
    pub fn evaluate_termini_zone_chunk64(
        &self,
        base_cluster: usize,
        count: usize,
        active_cluster_mask: u64,
        req_intact_n: Option<bool>,
        req_intact_c: Option<bool>,
    ) -> (u64, u64) {
        let max_avail = self.num_multi_clusters.saturating_sub(base_cluster);
        let n = count.min(max_avail).min(64);
        if n == 0 {
            return (0, 0);
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let active = valid_mask & active_cluster_mask;
        if active == 0 || (req_intact_n.is_none() && req_intact_c.is_none()) {
            return (active, active);
        }
        let mut alive = 0u64;
        let mut all_m = 0u64;
        let mut rem = active;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            match self.evaluate_cluster_termini_zone(base_cluster + bit, req_intact_n, req_intact_c)
            {
                ZoneMatch::NoneMatch => {}
                ZoneMatch::SomeMayMatch => alive |= 1u64 << bit,
                ZoneMatch::AllMatch => {
                    alive |= 1u64 << bit;
                    all_m |= 1u64 << bit;
                }
            }
        }
        (alive, all_m)
    }

    /// Reconstructs the [`ClusterBiophysZone`] for multi-member cluster `c_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn cluster_zone(&self, c_idx: usize) -> Option<ClusterBiophysZone> {
        if c_idx >= self.num_multi_clusters {
            return None;
        }
        let mut min_cols = [0u8; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        let mut max_cols = [0u8; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        for col in 0..crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            min_cols[col] = self.zone_min_cols[col][c_idx];
            max_cols[col] = self.zone_max_cols[col][c_idx];
        }
        Some(ClusterBiophysZone {
            min_cols,
            max_cols,
            min_mw_deca_da: self.zone_min_mw[c_idx],
            max_mw_deca_da: self.zone_max_mw[c_idx],
            mean_res_mass_q: self.cluster_mean_res_mass_q[c_idx],
        })
    }

    /// Reconstructs the 14-byte [`RawSeqBiophys`] record for sequence `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn raw_seq_biophys(&self, seq_idx: usize) -> RawSeqBiophys {
        RawSeqBiophys {
            pi_q: self.columns[BiophysicsColumnId::IsoelectricPoint.as_usize()][seq_idx],
            gravy_q: (self.columns[BiophysicsColumnId::Gravy.as_usize()][seq_idx] ^ 0x80)
                .cast_signed(),
            charge_q: (self.columns[BiophysicsColumnId::NetChargePh74.as_usize()][seq_idx] ^ 0x80)
                .cast_signed(),
            entropy_q: self.columns[BiophysicsColumnId::ShannonEntropyBits.as_usize()][seq_idx],
            ai_q: self.columns[BiophysicsColumnId::AliphaticIndex.as_usize()][seq_idx],
            cys: self.columns[BiophysicsColumnId::CysCount.as_usize()][seq_idx],
            pro: self.columns[BiophysicsColumnId::ProCount.as_usize()][seq_idx],
            trp_tyr: self.columns[BiophysicsColumnId::TrpTyrCount.as_usize()][seq_idx],
            aromatic_pct_q: self.columns[BiophysicsColumnId::AromaticPct.as_usize()][seq_idx],
            fcr_q: self.columns[BiophysicsColumnId::FractionChargedResidues.as_usize()][seq_idx],
            a280_q: self.columns[BiophysicsColumnId::Uv280Extinction.as_usize()][seq_idx],
            max_hydro_19_q: (self.columns[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()]
                [seq_idx]
                ^ 0x80)
                .cast_signed(),
            topology_q: self.columns[BiophysicsColumnId::Topology.as_usize()][seq_idx],
            longest_idr: self.columns[BiophysicsColumnId::LongestIdr.as_usize()][seq_idx],
        }
    }

    /// Returns the quantized `mean_res_mass_q` for a Range B singleton `seq_idx >= multi_member_seq_end` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn singleton_mean_res_mass_q(&self, seq_idx: usize) -> u8 {
        self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
            [seq_idx - self.multi_member_seq_end]
    }

    /// Resolves `mean_res_mass_q` for any `seq_idx < num_seqs`, using `cluster_seq_offsets` for
    /// Range A (`seq_idx < multi_member_seq_end`) and `singleton_mean_res_mass_col` for Range B.
    #[inline]
    #[must_use]
    pub fn mean_res_mass_q_at(&self, seq_idx: usize, cluster_seq_offsets: &[u32]) -> u8 {
        if seq_idx >= self.multi_member_seq_end {
            self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
                .get(seq_idx - self.multi_member_seq_end)
                .copied()
                .unwrap_or(0)
        } else if !cluster_seq_offsets.is_empty() {
            let c_idx = cluster_seq_offsets
                .partition_point(|&off| (off as usize) <= seq_idx)
                .saturating_sub(1);
            self.cluster_mean_res_mass_q
                .get(c_idx)
                .copied()
                .unwrap_or(0)
        } else {
            0
        }
    }

    /// Returns the quantized `cys_pct_q` for `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn cys_pct_q(&self, seq_idx: usize) -> u8 {
        self.columns[BiophysicsColumnId::CysPct.as_usize()][seq_idx]
    }

    /// Synthesizes a 1-member [`ClusterBiophysZone`] for a Range B singleton `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn singleton_zone(
        &self,
        seq_idx: usize,
        seq_len: u16,
        raw: RawSeqBiophys,
    ) -> ClusterBiophysZone {
        let mean_res_mass_q = self.singleton_mean_res_mass_q(seq_idx);
        let cys_pct_q = self.cys_pct_q(seq_idx);
        let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
        let cols = ClusterBiophysZone::extract_u8_cols(&raw, cys_pct_q);
        ClusterBiophysZone {
            min_cols: cols,
            max_cols: cols,
            min_mw_deca_da: mw_deca,
            max_mw_deca_da: mw_deca,
            mean_res_mass_q,
        }
    }

    /// Extracts the 16 `1 B/seq` planar column bytes for a sequence from its `RawSeqBiophys`,
    /// `seq_len`, and cluster `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub fn extract_column_values(
        raw: &RawSeqBiophys,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> [u8; BiophysicsColumnId::COUNT] {
        [
            raw.pi_q,
            i8_to_u8_biased(raw.gravy_q),
            i8_to_u8_biased(raw.charge_q),
            raw.entropy_q,
            raw.ai_q,
            raw.cys,
            raw.pro,
            raw.trp_tyr,
            raw.aromatic_pct_q,
            raw.fcr_q,
            raw.a280_q,
            i8_to_u8_biased(raw.max_hydro_19_q),
            member_cys_pct_q(raw.cys, seq_len),
            raw.topology_q,
            raw.longest_idr,
            mean_res_mass_q,
        ]
    }

    /// Evaluates a single [`CompiledBiophysPredicate`] against multi-member cluster `c_idx`
    /// directly from the planar zone columns in $O(1)$.
    #[inline]
    fn mw_zone_needs_member_check(&self, c_idx: usize, z_min: u16, z_max: u16) -> bool {
        match self.overflow {
            Some(ovf) if !ovf.mw_da_entries().0.is_empty() => {
                mw_deca_exact(z_max).is_none()
                    || (z_max >= MW_OVERFLOW_MIN_ZONE_DECA
                        && mw_seq_len_may_overflow(
                            cluster_seq_len_bounds_from_mw(
                                z_min,
                                z_max,
                                self.cluster_mean_res_mass_q[c_idx],
                            )
                            .1,
                        ))
            }
            None => mw_deca_exact(z_max).is_none(),
            Some(_) => false,
        }
    }

    #[inline]
    #[must_use]
    pub fn evaluate_single_pred_zone_at(
        &self,
        cp: &CompiledBiophysPredicate,
        c_idx: usize,
    ) -> ZoneMatch {
        match &cp.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let col = col_id.as_usize();
                let lo = self.zone_min_cols[col][c_idx];
                let hi = if *col_id == BiophysicsColumnId::CysPct
                    && self.zone_max_cols[BiophysicsColumnId::CysCount.as_usize()][c_idx]
                        == BIOPHYS_COUNT_SENTINEL_U8
                {
                    200
                } else {
                    self.zone_max_cols[col][c_idx]
                };
                if let Some((p_lo, p_hi)) = *single_interval {
                    let lo_i = i32::from(lo);
                    let hi_i = i32::from(hi);
                    let p_lo_i = i32::from(p_lo);
                    let p_hi_i = i32::from(p_hi);
                    if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                        return ZoneMatch::NoneMatch;
                    }
                    return if ((lo_i - p_lo_i) | (p_hi_i - hi_i)) < 0 {
                        ZoneMatch::SomeMayMatch
                    } else {
                        ZoneMatch::AllMatch
                    };
                }
                if lo > hi {
                    return ZoneMatch::NoneMatch;
                }
                CompiledBiophysPredicate::evaluate_zone_byte_lut_multirange(lut, lo, hi)
            }
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                overflow_const_verdict,
                ..
            } => {
                let z_min = self.zone_min_mw[c_idx];
                let z_max = self.zone_max_mw[c_idx];
                if overflow_const_verdict.is_none()
                    && self.mw_zone_needs_member_check(c_idx, z_min, z_max)
                {
                    return ZoneMatch::SomeMayMatch;
                }
                CompiledBiophysPredicate::evaluate_zone_mw_intervals(deca_ivs, z_min, z_max)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let h_col = BiophysicsColumnId::MaxHydropathyWindow19.as_usize();
                let wy_col = BiophysicsColumnId::TrpTyrCount.as_usize();
                CompiledBiophysPredicate::evaluate_zone_coupled_hydro_wy(
                    req_biased_by_wy,
                    self.zone_min_cols[h_col][c_idx],
                    self.zone_max_cols[h_col][c_idx],
                    self.zone_min_cols[wy_col][c_idx],
                    self.zone_max_cols[wy_col][c_idx],
                )
            }
            CompiledBiophysRepr::Topology { mask, .. } => {
                let col = BiophysicsColumnId::Topology.as_usize();
                mask.evaluate_zone_bounds(
                    self.zone_min_cols[col][c_idx],
                    self.zone_max_cols[col][c_idx],
                )
            }
            CompiledBiophysRepr::CoupledProPct {
                lut,
                single_interval,
                ..
            } => {
                let pro_col = BiophysicsColumnId::ProCount.as_usize();
                CompiledBiophysPredicate::evaluate_zone_coupled_pro_pct(
                    lut,
                    *single_interval,
                    self.zone_min_cols[pro_col][c_idx],
                    self.zone_max_cols[pro_col][c_idx],
                    self.zone_min_mw[c_idx],
                    self.zone_max_mw[c_idx],
                    self.cluster_mean_res_mass_q[c_idx],
                )
            }
        }
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s against multi-member cluster `c_idx`
    /// directly from the planar zone columns in $O(1)$, short-circuiting on the first [`ZoneMatch::NoneMatch`].
    #[inline]
    #[must_use]
    pub fn evaluate_zone_at(&self, preds: &[CompiledBiophysPredicate], c_idx: usize) -> ZoneMatch {
        if c_idx >= self.num_multi_clusters {
            return ZoneMatch::NoneMatch;
        }
        let mut partial_bits = 0i32;
        for cp in preds {
            if let CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } = &cp.repr
            {
                let col = col_id.as_usize();
                let lo_i = i32::from(self.zone_min_cols[col][c_idx]);
                let hi_u8 = if *col_id == BiophysicsColumnId::CysPct
                    && self.zone_max_cols[BiophysicsColumnId::CysCount.as_usize()][c_idx]
                        == BIOPHYS_COUNT_SENTINEL_U8
                {
                    200
                } else {
                    self.zone_max_cols[col][c_idx]
                };
                let hi_i = i32::from(hi_u8);
                let p_lo_i = i32::from(*p_lo);
                let p_hi_i = i32::from(*p_hi);
                if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                    return ZoneMatch::NoneMatch;
                }
                partial_bits |= (lo_i - p_lo_i) | (p_hi_i - hi_i);
            } else {
                match self.evaluate_single_pred_zone_at(cp, c_idx) {
                    ZoneMatch::NoneMatch => return ZoneMatch::NoneMatch,
                    ZoneMatch::SomeMayMatch => partial_bits = -1,
                    ZoneMatch::AllMatch => {}
                }
            }
        }
        if partial_bits < 0 {
            ZoneMatch::SomeMayMatch
        } else {
            ZoneMatch::AllMatch
        }
    }

    /// Evaluates `preds` across up to 64 contiguous multi-member clusters starting at `base_cluster`
    /// using 64-wide AVX2 / WASM SIMD128 comparisons over planar `zone_min_cols` and `zone_max_cols`
    /// (`INV-ZONE-SIMD64-EVAL`, `INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    ///
    /// Returns `(alive_mask, all_match_mask)` restricted to `active_cluster_mask`, where:
    /// - `alive_mask`: bit `k == 1` iff cluster `base_cluster + k` is NOT `NoneMatch` (`SomeMayMatch | AllMatch`).
    /// - `all_match_mask`: bit `k == 1` iff cluster `base_cluster + k` is guaranteed `AllMatch` across all `preds`.
    #[inline]
    #[must_use]
    pub fn evaluate_zone_chunk64(
        &self,
        preds: &[CompiledBiophysPredicate],
        base_cluster: usize,
        count: usize,
        active_cluster_mask: u64,
        active_zone_pred_mask: u64,
    ) -> (u64, u64) {
        let max_avail = self.num_multi_clusters.saturating_sub(base_cluster);
        let n = count.min(max_avail).min(64);
        if n == 0 {
            return (0, 0);
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut alive_mask = valid_mask & active_cluster_mask;
        if alive_mask == 0 {
            return (0, 0);
        }
        let mut all_match_mask = alive_mask;
        for (pred_idx, cp) in preds.iter().enumerate() {
            if pred_idx < 64 && (active_zone_pred_mask & (1u64 << pred_idx)) == 0 {
                all_match_mask = 0;
                continue;
            }
            let (pred_alive, pred_all) = self.evaluate_single_pred_zone_chunk64(
                cp,
                base_cluster,
                n,
                alive_mask,
                all_match_mask != 0,
            );
            alive_mask &= pred_alive;
            all_match_mask &= pred_all;
            if alive_mask == 0 {
                return (0, 0);
            }
        }
        (alive_mask, all_match_mask & alive_mask)
    }

    /// Evaluates `(req_intact_n, req_intact_c)` terminus zone flags followed by `preds` across up
    /// to 64 contiguous multi-member clusters starting at `base_cluster` (`INV-TERMINUS-SIMD64-1`).
    #[inline]
    #[must_use]
    pub fn evaluate_zone_chunk64_with_termini(
        &self,
        preds: &[CompiledBiophysPredicate],
        base_cluster: usize,
        count: usize,
        active_cluster_mask: u64,
        active_zone_pred_mask: u64,
        termini_reqs: (Option<bool>, Option<bool>),
    ) -> (u64, u64) {
        let (term_alive, term_all) = self.evaluate_termini_zone_chunk64(
            base_cluster,
            count,
            active_cluster_mask,
            termini_reqs.0,
            termini_reqs.1,
        );
        if term_alive == 0 {
            return (0, 0);
        }
        if preds.is_empty() {
            return (term_alive, term_all & term_alive);
        }
        let (pred_alive, pred_all) = self.evaluate_zone_chunk64(
            preds,
            base_cluster,
            count,
            term_alive,
            active_zone_pred_mask,
        );
        (pred_alive, pred_all & term_all & pred_alive)
    }

    #[inline]
    fn patch_zone_chunk64_from_scalar(
        &self,
        cp: &CompiledBiophysPredicate,
        base_cluster: usize,
        mut cand_mask: u64,
        pred_alive: &mut u64,
        pred_all: &mut u64,
    ) {
        while cand_mask != 0 {
            let bit = cand_mask.trailing_zeros() as usize;
            cand_mask &= cand_mask - 1;
            let bit_mask = 1u64 << bit;
            match self.evaluate_single_pred_zone_at(cp, base_cluster + bit) {
                ZoneMatch::NoneMatch => {
                    *pred_alive &= !bit_mask;
                    *pred_all &= !bit_mask;
                }
                ZoneMatch::SomeMayMatch => {
                    *pred_alive |= bit_mask;
                    *pred_all &= !bit_mask;
                }
                ZoneMatch::AllMatch => {
                    *pred_alive |= bit_mask;
                    *pred_all |= bit_mask;
                }
            }
        }
    }

    #[inline]
    fn evaluate_byte_lut_interval_zone_chunk64(
        &self,
        cp: &CompiledBiophysPredicate,
        col_id: BiophysicsColumnId,
        interval: (u8, u8),
        chunk: ZoneChunk64Ctx,
    ) -> (u64, u64) {
        let (lo, hi) = interval;
        let ZoneChunk64Ctx {
            base_cluster,
            n,
            alive_mask,
            need_all_match,
        } = chunk;
        let col = col_id.as_usize();
        let z_min_col = self.zone_min_cols[col];
        let z_max_col = self.zone_max_cols[col];
        let (mut pred_alive, mut pred_all) = if let (Some(min_chunk), Some(max_chunk)) = (
            z_min_col
                .get(base_cluster..)
                .and_then(|s| s.first_chunk::<64>()),
            z_max_col
                .get(base_cluster..)
                .and_then(|s| s.first_chunk::<64>()),
        ) {
            let max_ge_lo = if lo == 0 {
                u64::MAX
            } else {
                eval_u8_range_mask64_exact(max_chunk, lo, u8::MAX)
            };
            let min_le_hi = if hi == u8::MAX {
                u64::MAX
            } else {
                eval_u8_range_mask64_exact(min_chunk, 0, hi)
            };
            let pred_alive = max_ge_lo & min_le_hi;
            let pred_all = if need_all_match && (pred_alive & alive_mask) != 0 {
                let min_ge_lo = if lo == 0 {
                    u64::MAX
                } else {
                    eval_u8_range_mask64_exact(min_chunk, lo, u8::MAX)
                };
                let max_le_hi = if hi == u8::MAX {
                    u64::MAX
                } else {
                    eval_u8_range_mask64_exact(max_chunk, 0, hi)
                };
                min_ge_lo & max_le_hi
            } else {
                0
            };
            (pred_alive, pred_all)
        } else {
            let min_slice = &z_min_col[base_cluster..base_cluster + n];
            let max_slice = &z_max_col[base_cluster..base_cluster + n];
            let pred_alive = eval_u8_range_mask64(max_slice, lo, u8::MAX)
                & eval_u8_range_mask64(min_slice, 0, hi);
            let pred_all = if need_all_match {
                eval_u8_range_mask64(min_slice, lo, u8::MAX)
                    & eval_u8_range_mask64(max_slice, 0, hi)
            } else {
                0
            };
            (pred_alive, pred_all)
        };
        if col_id == BiophysicsColumnId::CysPct
            && self
                .overflow
                .is_none_or(|ovf| !ovf.cys_entries().0.is_empty())
        {
            let cys_max_slice = &self.zone_max_cols[BiophysicsColumnId::CysCount.as_usize()]
                [base_cluster..base_cluster + n];
            let sat = eval_u8_range_mask64(
                cys_max_slice,
                BIOPHYS_COUNT_SENTINEL_U8,
                BIOPHYS_COUNT_SENTINEL_U8,
            ) & alive_mask;
            self.patch_zone_chunk64_from_scalar(
                cp,
                base_cluster,
                sat,
                &mut pred_alive,
                &mut pred_all,
            );
        }
        (pred_alive, pred_all)
    }

    #[inline]
    pub(super) fn evaluate_single_pred_zone_chunk64(
        &self,
        cp: &CompiledBiophysPredicate,
        base_cluster: usize,
        n: usize,
        alive_mask: u64,
        need_all_match: bool,
    ) -> (u64, u64) {
        match &cp.repr {
            CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } => self.evaluate_byte_lut_interval_zone_chunk64(
                cp,
                *col_id,
                (*p_lo, *p_hi),
                ZoneChunk64Ctx {
                    base_cluster,
                    n,
                    alive_mask,
                    need_all_match,
                },
            ),
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                overflow_const_verdict,
                ..
            } if deca_ivs.len() == 1 => {
                let (lo, hi) = deca_ivs[0];
                let min_mw = &self.zone_min_mw[base_cluster..base_cluster + n];
                let max_mw = &self.zone_max_mw[base_cluster..base_cluster + n];
                let mut pred_alive = eval_u16_range_mask64(max_mw, lo, u16::MAX)
                    & eval_u16_range_mask64(min_mw, 0, hi);
                let mut pred_all = if need_all_match && (pred_alive & alive_mask) != 0 {
                    eval_u16_range_mask64(min_mw, lo, u16::MAX)
                        & eval_u16_range_mask64(max_mw, 0, hi)
                } else {
                    0
                };
                if overflow_const_verdict.is_none() {
                    let min_ovf_deca = match self.overflow {
                        Some(ovf) if !ovf.mw_da_entries().0.is_empty() => {
                            Some(MW_OVERFLOW_MIN_ZONE_DECA)
                        }
                        None => Some(BIOPHYS_MW_SENTINEL_U16),
                        Some(_) => None,
                    };
                    if let Some(thresh) = min_ovf_deca {
                        let cand = eval_u16_range_mask64(max_mw, thresh, BIOPHYS_MW_SENTINEL_U16)
                            & alive_mask;
                        self.patch_zone_chunk64_from_scalar(
                            cp,
                            base_cluster,
                            cand,
                            &mut pred_alive,
                            &mut pred_all,
                        );
                    }
                }
                (pred_alive, pred_all)
            }
            _ => {
                let mut pred_alive = 0u64;
                let mut pred_all = 0u64;
                let mut rem = alive_mask;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    match self.evaluate_single_pred_zone_at(cp, base_cluster + bit) {
                        ZoneMatch::NoneMatch => {}
                        ZoneMatch::SomeMayMatch => pred_alive |= 1u64 << bit,
                        ZoneMatch::AllMatch => {
                            pred_alive |= 1u64 << bit;
                            pred_all |= 1u64 << bit;
                        }
                    }
                }
                (pred_alive, pred_all)
            }
        }
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` using AVX2 32-wide range comparisons, short-circuiting as soon as
    /// the 64-sequence bitmask becomes `0`.
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
    ) -> u64 {
        self.evaluate_chunk64_masked(preds, seq_lens, base_seq_idx, count, u64::MAX)
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// inside a single cluster with known `cluster_mass_q: u8`.
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_in_cluster(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        cluster_mass_q: u8,
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: Some(cluster_mass_q),
                req_intact_n: None,
                req_intact_c: None,
            },
            u64::MAX,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s and optional terminus intactness
    /// constraints across up to 64 contiguous sequences inside a single cluster with `cluster_mass_q`.
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_in_cluster_with_termini(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        cluster_mass_q: u8,
        termini_reqs: (Option<bool>, Option<bool>),
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: Some(cluster_mass_q),
                req_intact_n: termini_reqs.0,
                req_intact_c: termini_reqs.1,
            },
            u64::MAX,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` restricted to `active_mask`, short-circuiting immediately when
    /// `active_mask == 0` or after any predicate reduces the bitmask to `0` (`INV-ZONE-COALESCE-WINDOW64`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_masked(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        active_mask: u64,
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: None,
                req_intact_n: None,
                req_intact_c: None,
            },
            active_mask,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` restricted to `active_mask`, resolving Range A `MeanResidueMass`
    /// via `cluster_seq_offsets` (`INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_masked_with_clusters(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        active_mask: u64,
        cluster_seq_offsets: &[u32],
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets,
                fixed_cluster_mass_q: None,
                req_intact_n: None,
                req_intact_c: None,
            },
            active_mask,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s using a caller-built
    /// [`SoaChunk64EvalCtx`] (including optional cluster offsets and `PVSOA21` terminus constraints).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_with_ctx(
        preds: &[CompiledBiophysPredicate],
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(preds, ctx, active_mask)
    }

    #[inline]
    pub(super) fn evaluate_chunk64_masked_with_context(
        preds: &[CompiledBiophysPredicate],
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        if ctx.n == 0 {
            return 0;
        }
        let valid_mask = if ctx.n == 64 {
            u64::MAX
        } else {
            (1u64 << ctx.n) - 1
        };
        let mut mask = valid_mask & active_mask;
        if mask == 0 {
            return 0;
        }
        if ctx.req_intact_n.is_some() || ctx.req_intact_c.is_some() {
            mask &= ctx.soa.termini_mask64_at(
                ctx.base_seq_idx,
                ctx.n,
                ctx.req_intact_n,
                ctx.req_intact_c,
            );
            if mask == 0 {
                return 0;
            }
        }
        for cp in preds {
            mask &= cp.evaluate_soa_chunk64_with_active_mask(ctx, mask);
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s for a single sequence `seq_idx`
    /// touching only the referenced `1 B/seq` columns (`INV-CENTROID-ZONE-SHORTCIRCUIT` & `INV-EVAL-MEMBER-HOT-BYTELUT`).
    #[inline]
    #[must_use]
    pub fn evaluate_member(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_idx: usize,
        seq_len: u16,
    ) -> bool {
        let mass_q = if seq_idx >= self.multi_member_seq_end {
            self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
                .get(seq_idx - self.multi_member_seq_end)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        self.evaluate_member_with_mass(preds, seq_idx, seq_len, mass_q)
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s for a sequence `seq_idx` belonging
    /// to `cluster_idx`, resolving `mean_res_mass_q` from `MeanResidueMass` for singletons and
    /// `cluster_mean_res_mass_q[cluster_idx]` for multi-member sequences.
    #[inline]
    #[must_use]
    pub fn evaluate_member_for_cluster(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_idx: usize,
        seq_len: u16,
        cluster_idx: usize,
    ) -> bool {
        let mass_q = if seq_idx >= self.multi_member_seq_end {
            self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
                .get(seq_idx - self.multi_member_seq_end)
                .copied()
                .unwrap_or(0)
        } else {
            self.cluster_mean_res_mass_q()
                .get(cluster_idx)
                .copied()
                .unwrap_or(0)
        };
        self.evaluate_member_with_mass(preds, seq_idx, seq_len, mass_q)
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s for a single sequence `seq_idx`
    /// with an explicit `mean_res_mass_q: u8` (`INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub fn evaluate_member_with_mass(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_idx: usize,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        for cp in preds {
            let matched = match &cp.repr {
                CompiledBiophysRepr::ByteLut {
                    lut,
                    single_interval,
                    col_id,
                    ..
                } => {
                    let val = self.columns[col_id.as_usize()][seq_idx];
                    if *col_id == BiophysicsColumnId::CysPct
                        && self.columns[BiophysicsColumnId::CysCount.as_usize()][seq_idx]
                            == BIOPHYS_COUNT_SENTINEL_U8
                    {
                        eval_pct_sentinel_member(
                            self,
                            true,
                            seq_idx,
                            seq_len,
                            val,
                            lut,
                            *single_interval,
                        )
                    } else if let Some((lo, hi)) = *single_interval {
                        val.wrapping_sub(lo) <= hi.wrapping_sub(lo)
                    } else {
                        (lut[(val >> 6) as usize] & (1u64 << (val & 63))) != 0
                    }
                }
                CompiledBiophysRepr::Topology { lut, .. } => {
                    let val = self.columns[BiophysicsColumnId::Topology.as_usize()][seq_idx];
                    (lut[(val >> 6) as usize] & (1u64 << (val & 63))) != 0
                }
                CompiledBiophysRepr::MwDecaIntervals { .. }
                | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. }
                | CompiledBiophysRepr::CoupledProPct { .. } => {
                    self.evaluate_member_complex(cp, seq_idx, seq_len, mean_res_mass_q)
                }
            };
            if !matched {
                return false;
            }
        }
        true
    }

    #[inline(never)]
    pub(super) fn evaluate_member_complex(
        &self,
        cp: &CompiledBiophysPredicate,
        seq_idx: usize,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> bool {
        match &cp.repr {
            CompiledBiophysRepr::MwDecaIntervals {
                deca_ivs,
                exact_da_ivs,
                overflow_const_verdict,
            } => MwEvalSpec {
                deca_ivs,
                exact_da_ivs,
                overflow_const_verdict: *overflow_const_verdict,
            }
            .matches_member(self, seq_idx, seq_len, mean_res_mass_q),
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let (Some(&hydro_b), Some(&wy)) = (
                    self.columns[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()].get(seq_idx),
                    self.columns[BiophysicsColumnId::TrpTyrCount.as_usize()].get(seq_idx),
                ) else {
                    return false;
                };
                hydro_b >= req_biased_by_wy[(wy as usize).min(31)]
            }
            CompiledBiophysRepr::CoupledProPct {
                lut,
                single_interval,
                ..
            } => {
                let Some(&pro) = self.columns[BiophysicsColumnId::ProCount.as_usize()].get(seq_idx)
                else {
                    return false;
                };
                let q = member_pro_pct_q(pro, seq_len);
                if pro == BIOPHYS_COUNT_SENTINEL_U8 {
                    eval_pct_sentinel_member(
                        self,
                        false,
                        seq_idx,
                        seq_len,
                        q,
                        lut,
                        *single_interval,
                    )
                } else {
                    pct_lut_contains(lut, *single_interval, q)
                }
            }
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } if *col_id == BiophysicsColumnId::CysPct => {
                let (Some(&val), Some(&cys)) = (
                    self.columns[BiophysicsColumnId::CysPct.as_usize()].get(seq_idx),
                    self.columns[BiophysicsColumnId::CysCount.as_usize()].get(seq_idx),
                ) else {
                    return false;
                };
                if cys == BIOPHYS_COUNT_SENTINEL_U8 {
                    eval_pct_sentinel_member(
                        self,
                        true,
                        seq_idx,
                        seq_len,
                        val,
                        lut,
                        *single_interval,
                    )
                } else {
                    pct_lut_contains(lut, *single_interval, val)
                }
            }
            CompiledBiophysRepr::ByteLut { .. } | CompiledBiophysRepr::Topology { .. } => false,
        }
    }
}
