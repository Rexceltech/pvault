//! Sparse Biophysics Overflow Sub-Arena (`PVOVF1`) Ingest Capture & Zero-Copy View
//! (`pvault_core::biophysics::overflow`, `INV-OVF-64B-MONOTONIC-1`).

use crate::types::{
    BIOPHYS_OVERFLOW_TABLE_COUNT, BiophysOverflowTableId, PVOVF_BIOPHYS_MAGIC,
    RawBiophysOverflowHeader, aligned_overflow_array_byte_len, expected_biophys_overflow_byte_len,
};

/// Maximum per-table overflow entry count for which [`BiophysOverflowView::parse_from_bytes`]
/// executes a full $O(N)$ per-element strict monotonicity scan (`INV-OVF-FAST-OPEN-6`).
/// Larger tables verify $O(1)$ first/last boundary strict ordering and `< num_seqs` bounds.
pub const MAX_FULL_VALIDATE_OVERFLOW_ENTRIES: usize = 65_536;

/// Exact molecular-weight threshold in Daltons at or above which `PVOVF1::MwDa` always records
/// a sequence's exact unclamped molecular weight (`INV-OVF-MW-SENTINEL-COMPLETENESS-3`).
pub const MW_OVERFLOW_THRESHOLD_DA: u32 = 655_350;

/// Minimum sequence length at which exact molecular weight can reach `MW_OVERFLOW_THRESHOLD_DA`
/// (`655,350 Da`) under `MAX_RESIDUE_MASS_DA` (`Pyrrolysine = 237.298 Da`:
/// `ceil((655_350 - 18.01528) / 237.298) = 2_762`, `INV-OVF-MW-SENTINEL-COMPLETENESS-3`,
/// `INV-PYL-MW-SOUNDNESS-7`).
pub const MW_OVERFLOW_MIN_SEQ_LEN: u16 = 2_762;

const _: () = {
    let below = super::TERMINAL_WATER_MASS_DA
        + ((MW_OVERFLOW_MIN_SEQ_LEN - 1) as f32) * super::MAX_RESIDUE_MASS_DA;
    let at = super::TERMINAL_WATER_MASS_DA
        + (MW_OVERFLOW_MIN_SEQ_LEN as f32) * super::MAX_RESIDUE_MASS_DA;
    assert!(below < 655_350.0_f32);
    assert!(at >= 655_350.0_f32);
    assert!(super::member_mw_deca_da(MW_OVERFLOW_MIN_SEQ_LEN - 1, u8::MAX) < u16::MAX);
};

/// Returns `true` iff a sequence of length `seq_len` can possibly satisfy either
/// `member_mw_deca_da(seq_len, any_cluster_mass_q) == u16::MAX` or `exact_mw_da >= 655_350`
/// (`seq_len >= 2_762`, `INV-OVF-MW-SENTINEL-COMPLETENESS-3`, `INV-PYL-MW-SOUNDNESS-7`).
#[inline]
#[must_use]
pub const fn mw_seq_len_may_overflow(seq_len: u16) -> bool {
    seq_len >= MW_OVERFLOW_MIN_SEQ_LEN
}

/// Quantizes `a280` (`L g^-1 cm^-1`) into `0.01`-step `u16` (`0..=655.35`), guarding `NaN`/`Inf`/`<= 0.0` to `0`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped onto finite [0.0, 65535.0] before casting to u16"
)]
pub fn quantize_a280_x100(a280: f32) -> u16 {
    if !a280.is_finite() || a280 <= 0.0 {
        return 0;
    }
    (f64::from(a280) * 100.0)
        .round()
        .clamp(0.0, f64::from(u16::MAX)) as u16
}

/// Rounds an exact molecular weight in Daltons into `u32`, guarding `NaN`/`Inf`/`<= 0.0` to `0`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped onto finite [0.0, u32::MAX] before casting to u32"
)]
pub fn quantize_mw_da(mw_da: f32) -> u32 {
    if !mw_da.is_finite() || mw_da <= 0.0 {
        return 0;
    }
    f64::from(mw_da).round().clamp(0.0, f64::from(u32::MAX)) as u32
}

/// Quantizes an exact pH 7.4 net electrostatic charge into `0.1`-step `i32` (`±214,748,364.7`),
/// guarding `NaN`/`Inf` to `0` with zero silent truncation up to `MAX_SEQ_LEN = 65,535`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped onto finite [i32::MIN, i32::MAX] before casting to i32"
)]
pub fn quantize_charge_x10(charge: f32) -> i32 {
    if !charge.is_finite() {
        return 0;
    }
    (f64::from(charge) * 10.0)
        .round()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// Compact per-sequence ingest capture struct holding exact unclamped values for whichever of
/// the 9 capped biophysics columns saturated (or satisfied `mw_seq_len_may_overflow`) on a sequence.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SeqBiophysOverflow {
    pub present_mask: u16,
    pub cys: u16,
    pub pro: u16,
    pub trp_tyr: u16,
    pub longest_idr: u16,
    pub a280_x100: u16,
    pub tm_helices: u8,
    pub coiled_coils: u8,
    pub mw_da: u32,
    pub charge_x10: i32,
}

impl SeqBiophysOverflow {
    /// Fixed compact wire byte length for deferred `SingletonSpool` serialization (`22 B`).
    pub const WIRE_BYTES: usize = 22;

    /// Returns `true` iff zero overflow fields are recorded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.present_mask == 0
    }

    #[inline]
    #[must_use]
    pub const fn has_table(&self, id: BiophysOverflowTableId) -> bool {
        (self.present_mask & id.bit()) != 0
    }

    #[inline]
    #[must_use]
    pub const fn cys(&self) -> Option<u16> {
        if self.has_table(BiophysOverflowTableId::Cys) {
            Some(self.cys)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn pro(&self) -> Option<u16> {
        if self.has_table(BiophysOverflowTableId::Pro) {
            Some(self.pro)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn trp_tyr(&self) -> Option<u16> {
        if self.has_table(BiophysOverflowTableId::TrpTyr) {
            Some(self.trp_tyr)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn longest_idr(&self) -> Option<u16> {
        if self.has_table(BiophysOverflowTableId::LongestIdr) {
            Some(self.longest_idr)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn a280_x100(&self) -> Option<u16> {
        if self.has_table(BiophysOverflowTableId::A280X100) {
            Some(self.a280_x100)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn tm_helices(&self) -> Option<u8> {
        if self.has_table(BiophysOverflowTableId::TmHelices) {
            Some(self.tm_helices)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn coiled_coils(&self) -> Option<u8> {
        if self.has_table(BiophysOverflowTableId::CoiledCoils) {
            Some(self.coiled_coils)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn mw_da(&self) -> Option<u32> {
        if self.has_table(BiophysOverflowTableId::MwDa) {
            Some(self.mw_da)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn charge_x10(&self) -> Option<i32> {
        if self.has_table(BiophysOverflowTableId::ChargeX10) {
            Some(self.charge_x10)
        } else {
            None
        }
    }

    /// Serializes this capture record into 22 deterministic little-endian wire bytes.
    #[inline]
    #[must_use]
    pub const fn to_wire_bytes(self) -> [u8; Self::WIRE_BYTES] {
        let pm = self.present_mask.to_le_bytes();
        let c = self.cys.to_le_bytes();
        let p = self.pro.to_le_bytes();
        let wy = self.trp_tyr.to_le_bytes();
        let idr = self.longest_idr.to_le_bytes();
        let a280 = self.a280_x100.to_le_bytes();
        let mw = self.mw_da.to_le_bytes();
        let ch = self.charge_x10.to_le_bytes();
        [
            pm[0],
            pm[1],
            c[0],
            c[1],
            p[0],
            p[1],
            wy[0],
            wy[1],
            idr[0],
            idr[1],
            a280[0],
            a280[1],
            self.tm_helices,
            self.coiled_coils,
            mw[0],
            mw[1],
            mw[2],
            mw[3],
            ch[0],
            ch[1],
            ch[2],
            ch[3],
        ]
    }

    /// Decodes a [`SeqBiophysOverflow`] from 22 little-endian wire bytes.
    #[inline]
    #[must_use]
    pub const fn from_wire_bytes(b: [u8; Self::WIRE_BYTES]) -> Self {
        Self {
            present_mask: u16::from_le_bytes([b[0], b[1]]),
            cys: u16::from_le_bytes([b[2], b[3]]),
            pro: u16::from_le_bytes([b[4], b[5]]),
            trp_tyr: u16::from_le_bytes([b[6], b[7]]),
            longest_idr: u16::from_le_bytes([b[8], b[9]]),
            a280_x100: u16::from_le_bytes([b[10], b[11]]),
            tm_helices: b[12],
            coiled_coils: b[13],
            mw_da: u32::from_le_bytes([b[14], b[15], b[16], b[17]]),
            charge_x10: i32::from_le_bytes([b[18], b[19], b[20], b[21]]),
        }
    }
}

/// Zero-copy view over the 64-byte-aligned trailing `PVOVF1` sparse biophysics overflow sub-arena
/// inside `SectionKind::BiophysIndex` (`INV-OVF-64B-MONOTONIC-1`, `INV-OVF-FAST-OPEN-6`).
#[derive(Copy, Clone, Debug)]
pub struct BiophysOverflowView<'a> {
    counts: [u32; BIOPHYS_OVERFLOW_TABLE_COUNT],
    cys_ids: &'a [u32],
    cys_vals: &'a [u16],
    pro_ids: &'a [u32],
    pro_vals: &'a [u16],
    trp_tyr_ids: &'a [u32],
    trp_tyr_vals: &'a [u16],
    longest_idr_ids: &'a [u32],
    longest_idr_vals: &'a [u16],
    a280_x100_ids: &'a [u32],
    a280_x100_vals: &'a [u16],
    tm_helices_ids: &'a [u32],
    tm_helices_vals: &'a [u8],
    coiled_coils_ids: &'a [u32],
    coiled_coils_vals: &'a [u8],
    mw_da_ids: &'a [u32],
    mw_da_vals: &'a [u32],
    charge_x10_ids: &'a [u32],
    charge_x10_vals: &'a [i32],
}

#[inline]
fn validate_monotonic_seq_ids(
    seq_ids: &[u32],
    expected_num_seqs: usize,
    verify_full: bool,
) -> bool {
    if !verify_full || seq_ids.is_empty() {
        return true;
    }
    if seq_ids.len() <= MAX_FULL_VALIDATE_OVERFLOW_ENTRIES {
        let mut prev: Option<u32> = None;
        for &sid in seq_ids {
            if (sid as usize) >= expected_num_seqs {
                return false;
            }
            if let Some(p) = prev
                && sid <= p
            {
                return false;
            }
            prev = Some(sid);
        }
        true
    } else {
        let first = seq_ids[0];
        let last = seq_ids[seq_ids.len() - 1];
        first < last && (last as usize) < expected_num_seqs
    }
}

#[inline]
fn parse_planar_table<'a, T: bytemuck::Pod>(
    bytes: &'a [u8],
    cursor: &mut usize,
    count: usize,
    expected_num_seqs: usize,
    verify_full: bool,
) -> Option<(&'a [u32], &'a [T])> {
    if count == 0 {
        return Some((&[], &[]));
    }
    if count > expected_num_seqs {
        return None;
    }
    let ids_raw = count.checked_mul(core::mem::size_of::<u32>())?;
    let ids_aligned = aligned_overflow_array_byte_len(count, core::mem::size_of::<u32>())?;
    let ids_end = cursor.checked_add(ids_aligned)?;
    let ids_padded = bytes.get(*cursor..ids_end)?;
    if verify_full && ids_padded[ids_raw..].iter().any(|&b| b != 0) {
        return None;
    }
    let ids: &'a [u32] = bytemuck::try_cast_slice(&ids_padded[..ids_raw]).ok()?;
    if !validate_monotonic_seq_ids(ids, expected_num_seqs, verify_full) {
        return None;
    }
    *cursor = ids_end;

    let vals_raw = count.checked_mul(core::mem::size_of::<T>())?;
    let vals_aligned = aligned_overflow_array_byte_len(count, core::mem::size_of::<T>())?;
    let vals_end = cursor.checked_add(vals_aligned)?;
    let vals_padded = bytes.get(*cursor..vals_end)?;
    if verify_full && vals_padded[vals_raw..].iter().any(|&b| b != 0) {
        return None;
    }
    let vals: &'a [T] = bytemuck::try_cast_slice(&vals_padded[..vals_raw]).ok()?;
    *cursor = vals_end;
    Some((ids, vals))
}

struct OverflowParseCursor<'a> {
    bytes: &'a [u8],
    counts: [u32; BIOPHYS_OVERFLOW_TABLE_COUNT],
    cur: usize,
    expected_num_seqs: usize,
    verify_full: bool,
}

impl<'a> OverflowParseCursor<'a> {
    #[inline]
    fn next_table<T: bytemuck::Pod>(
        &mut self,
        id: BiophysOverflowTableId,
    ) -> Option<(&'a [u32], &'a [T])> {
        parse_planar_table::<T>(
            self.bytes,
            &mut self.cur,
            self.counts[id.as_usize()] as usize,
            self.expected_num_seqs,
            self.verify_full,
        )
    }
}

impl<'a> BiophysOverflowView<'a> {
    /// Parses and validates a zero-copy `PVOVF1` sub-arena slice starting at `ovf_bytes`.
    ///
    /// When `verify_full == true` (vault open), validates header magic/reserved fields, exact
    /// 64-byte-aligned byte length, zeroed padding bytes, and strict ascending `seq_ids`
    /// (`count <= 65_536` full pass, larger tables $O(1)$ boundary check). When `verify_full == false`
    /// (`from_validated_bytes`), executes strictly in $O(1)$ without touching cold interior pages.
    #[inline]
    #[must_use]
    pub fn parse_from_bytes(
        ovf_bytes: &'a [u8],
        expected_num_seqs: usize,
        verify_full: bool,
    ) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawBiophysOverflowHeader>();
        if ovf_bytes.len() < hdr_size {
            return None;
        }
        let hdr: &RawBiophysOverflowHeader =
            bytemuck::try_from_bytes(&ovf_bytes[..hdr_size]).ok()?;
        if hdr.magic != PVOVF_BIOPHYS_MAGIC || hdr.reserved_u32 != 0 || hdr.reserved_u64 != 0 {
            return None;
        }
        let expected_total = expected_biophys_overflow_byte_len(&hdr.counts)?;
        if usize::try_from(hdr.total_byte_len).ok()? != expected_total
            || ovf_bytes.len() != expected_total
        {
            return None;
        }
        let mut cursor = OverflowParseCursor {
            bytes: ovf_bytes,
            counts: hdr.counts,
            cur: hdr_size,
            expected_num_seqs,
            verify_full,
        };
        let (cys_ids, cys_vals) = cursor.next_table::<u16>(BiophysOverflowTableId::Cys)?;
        let (pro_ids, pro_vals) = cursor.next_table::<u16>(BiophysOverflowTableId::Pro)?;
        let (trp_tyr_ids, trp_tyr_vals) =
            cursor.next_table::<u16>(BiophysOverflowTableId::TrpTyr)?;
        let (longest_idr_ids, longest_idr_vals) =
            cursor.next_table::<u16>(BiophysOverflowTableId::LongestIdr)?;
        let (a280_x100_ids, a280_x100_vals) =
            cursor.next_table::<u16>(BiophysOverflowTableId::A280X100)?;
        let (tm_helices_ids, tm_helices_vals) =
            cursor.next_table::<u8>(BiophysOverflowTableId::TmHelices)?;
        let (coiled_coils_ids, coiled_coils_vals) =
            cursor.next_table::<u8>(BiophysOverflowTableId::CoiledCoils)?;
        let (mw_da_ids, mw_da_vals) = cursor.next_table::<u32>(BiophysOverflowTableId::MwDa)?;
        let (charge_x10_ids, charge_x10_vals) =
            cursor.next_table::<i32>(BiophysOverflowTableId::ChargeX10)?;
        if cursor.cur != expected_total {
            return None;
        }
        Some(Self {
            counts: hdr.counts,
            cys_ids,
            cys_vals,
            pro_ids,
            pro_vals,
            trp_tyr_ids,
            trp_tyr_vals,
            longest_idr_ids,
            longest_idr_vals,
            a280_x100_ids,
            a280_x100_vals,
            tm_helices_ids,
            tm_helices_vals,
            coiled_coils_ids,
            coiled_coils_vals,
            mw_da_ids,
            mw_da_vals,
            charge_x10_ids,
            charge_x10_vals,
        })
    }

    /// Returns the entry counts across all 9 overflow tables in [`BiophysOverflowTableId`] order.
    #[inline]
    #[must_use]
    pub const fn counts(&self) -> [u32; BIOPHYS_OVERFLOW_TABLE_COUNT] {
        self.counts
    }

    /// Returns the total number of overflow entries summed across all 9 tables.
    #[inline]
    #[must_use]
    pub fn total_entries(&self) -> usize {
        self.counts.iter().map(|&c| c as usize).sum()
    }

    #[inline]
    #[must_use]
    pub const fn cys_entries(&self) -> (&'a [u32], &'a [u16]) {
        (self.cys_ids, self.cys_vals)
    }

    #[inline]
    #[must_use]
    pub const fn pro_entries(&self) -> (&'a [u32], &'a [u16]) {
        (self.pro_ids, self.pro_vals)
    }

    #[inline]
    #[must_use]
    pub const fn trp_tyr_entries(&self) -> (&'a [u32], &'a [u16]) {
        (self.trp_tyr_ids, self.trp_tyr_vals)
    }

    #[inline]
    #[must_use]
    pub const fn longest_idr_entries(&self) -> (&'a [u32], &'a [u16]) {
        (self.longest_idr_ids, self.longest_idr_vals)
    }

    #[inline]
    #[must_use]
    pub const fn a280_x100_entries(&self) -> (&'a [u32], &'a [u16]) {
        (self.a280_x100_ids, self.a280_x100_vals)
    }

    #[inline]
    #[must_use]
    pub const fn tm_helices_entries(&self) -> (&'a [u32], &'a [u8]) {
        (self.tm_helices_ids, self.tm_helices_vals)
    }

    #[inline]
    #[must_use]
    pub const fn coiled_coils_entries(&self) -> (&'a [u32], &'a [u8]) {
        (self.coiled_coils_ids, self.coiled_coils_vals)
    }

    #[inline]
    #[must_use]
    pub const fn mw_da_entries(&self) -> (&'a [u32], &'a [u32]) {
        (self.mw_da_ids, self.mw_da_vals)
    }

    #[inline]
    #[must_use]
    pub const fn charge_x10_entries(&self) -> (&'a [u32], &'a [i32]) {
        (self.charge_x10_ids, self.charge_x10_vals)
    }

    #[inline]
    fn binary_lookup<T: Copy>(ids: &[u32], vals: &[T], seq_id: u32) -> Option<T> {
        let idx = ids.binary_search(&seq_id).ok()?;
        vals.get(idx).copied()
    }

    #[inline]
    #[must_use]
    pub fn lookup_cys(&self, seq_id: u32) -> Option<u16> {
        Self::binary_lookup(self.cys_ids, self.cys_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_pro(&self, seq_id: u32) -> Option<u16> {
        Self::binary_lookup(self.pro_ids, self.pro_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_trp_tyr(&self, seq_id: u32) -> Option<u16> {
        Self::binary_lookup(self.trp_tyr_ids, self.trp_tyr_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_longest_idr(&self, seq_id: u32) -> Option<u16> {
        Self::binary_lookup(self.longest_idr_ids, self.longest_idr_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_a280_x100(&self, seq_id: u32) -> Option<u16> {
        Self::binary_lookup(self.a280_x100_ids, self.a280_x100_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_a280(&self, seq_id: u32) -> Option<f32> {
        self.lookup_a280_x100(seq_id).map(|v| f32::from(v) / 100.0)
    }

    #[inline]
    #[must_use]
    pub fn lookup_tm_helices(&self, seq_id: u32) -> Option<u8> {
        Self::binary_lookup(self.tm_helices_ids, self.tm_helices_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_coiled_coils(&self, seq_id: u32) -> Option<u8> {
        Self::binary_lookup(self.coiled_coils_ids, self.coiled_coils_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_mw_da(&self, seq_id: u32) -> Option<u32> {
        Self::binary_lookup(self.mw_da_ids, self.mw_da_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_charge_x10(&self, seq_id: u32) -> Option<i32> {
        Self::binary_lookup(self.charge_x10_ids, self.charge_x10_vals, seq_id)
    }

    #[inline]
    #[must_use]
    pub fn lookup_charge(&self, seq_id: u32) -> Option<f32> {
        self.lookup_charge_x10(seq_id).map(|v| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "exact_charge_x10 for MAX_SEQ_LEN <= 65,535 is bounded by |655,350| < 2^24 (exact in f32)"
            )]
            let out = (v as f32) * 0.1;
            out
        })
    }
}
