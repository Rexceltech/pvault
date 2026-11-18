//! 128-Bucket Quartet Router (`ClusterBucketId`, `MidBucketSlot`, `MidBucketRouter`).

use super::super::MAX_DENSE_ROUTER_MID;
use super::super::quartet_types::MemberSeqId;

/// Strongly-typed 7-bit cluster partition bucket identifier (`0..128`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterBucketId(u8);

impl ClusterBucketId {
    pub const COUNT: usize = 128;
    pub const MASK: usize = Self::COUNT - 1;

    #[inline]
    #[must_use]
    pub const fn new(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::COUNT {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_ordinal(cluster_ordinal: usize) -> Self {
        #[expect(clippy::cast_possible_truncation, reason = "Self::MASK is 127")]
        Self((cluster_ordinal & Self::MASK) as u8)
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn bit_mask(self) -> u128 {
        1u128 << self.0
    }
}

/// Compact 1-byte routing slot for a `MemberSeqId` across the 128 cluster buckets.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MidBucketSlot(u8);

impl MidBucketSlot {
    pub const MULTI: Self = Self(0xFE);
    pub const UNASSIGNED: Self = Self(0xFF);

    #[inline]
    #[must_use]
    pub const fn single(bucket: ClusterBucketId) -> Self {
        Self(bucket.as_u8())
    }

    #[inline]
    #[must_use]
    pub const fn multi(_first_bucket: ClusterBucketId) -> Self {
        Self::MULTI
    }

    #[inline]
    #[must_use]
    pub const fn as_single(self) -> Option<ClusterBucketId> {
        ClusterBucketId::new(self.0)
    }

    #[inline]
    #[must_use]
    pub const fn is_multi(self) -> bool {
        self.0 == Self::MULTI.0
    }
}

const _: () = {
    assert!(core::mem::size_of::<ClusterBucketId>() == 1);
    assert!(core::mem::size_of::<MidBucketSlot>() == 1);
};

/// Compact 32-bit `(ClusterBucketId: 7b, BucketLocalOrdinal: 25b)` routing entry for Pass 1/Pass 2
/// (`INV-INGEST-ORDINAL-ROUTER`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct MidOrdinalSlot(u32);

impl MidOrdinalSlot {
    const UNASSIGNED: Self = Self(u32::MAX);
    const MULTI: Self = Self(u32::MAX - 1);
    const ORDINAL_BITS: u32 = 25;
    const MAX_ORDINAL: u32 = (1u32 << Self::ORDINAL_BITS) - 1;

    #[inline]
    const fn single(bucket: ClusterBucketId, local_ordinal: u32) -> Option<Self> {
        if local_ordinal <= Self::MAX_ORDINAL {
            let raw = (local_ordinal << 7) | (bucket.as_u8() as u32);
            if raw < Self::MULTI.0 {
                return Some(Self(raw));
            }
        }
        None
    }

    #[inline]
    const fn as_single(self) -> Option<(ClusterBucketId, u32)> {
        if self.0 < Self::MULTI.0 {
            let b_raw = (self.0 & 0x7F) as u8;
            if let Some(b) = ClusterBucketId::new(b_raw) {
                return Some((b, self.0 >> 7));
            }
        }
        None
    }
}

/// Routes each `MemberSeqId` to the exact subset of the 128 cluster buckets that reference it,
/// optionally carrying dense bucket-local ordinals (`0..ordinal_count_in_bucket`) assigned in
/// Pass 1 cluster-consumption order (`INV-INGEST-ORDINAL-ROUTER`).
#[derive(Default)]
pub struct MidBucketRouter {
    slots: Vec<MidBucketSlot>,
    overflow_masks: std::collections::HashMap<MemberSeqId, u128>,
    ordinal_slots: Vec<MidOrdinalSlot>,
    overflow_ordinals: std::collections::HashMap<MemberSeqId, Vec<(ClusterBucketId, u32)>>,
}

impl MidBucketRouter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn assign(&mut self, mid: MemberSeqId, bucket: ClusterBucketId) {
        let idx = mid.0 as usize;
        if idx <= MAX_DENSE_ROUTER_MID {
            if self.slots.len() <= idx {
                self.slots.resize(idx + 1, MidBucketSlot::UNASSIGNED);
            }
            let cur = self.slots[idx];
            if cur == MidBucketSlot::UNASSIGNED {
                self.slots[idx] = MidBucketSlot::single(bucket);
            } else if let Some(first) = cur.as_single() {
                if first != bucket {
                    let mask = first.bit_mask() | bucket.bit_mask();
                    self.overflow_masks.insert(mid, mask);
                    self.slots[idx] = MidBucketSlot::multi(first);
                }
            } else {
                *self.overflow_masks.entry(mid).or_insert(0) |= bucket.bit_mask();
            }
        } else {
            *self.overflow_masks.entry(mid).or_insert(0) |= bucket.bit_mask();
        }
    }

    /// Assigns `mid` to `bucket` and returns its dense 0-based `BucketLocalOrdinal` within `bucket`.
    /// If `mid` was already assigned to `bucket` by an earlier cluster in the same bucket, returns
    /// the existing `BucketLocalOrdinal` without incrementing `bucket_ordinals[bucket]`.
    #[inline]
    pub(crate) fn assign_with_ordinal(
        &mut self,
        mid: MemberSeqId,
        bucket: ClusterBucketId,
        bucket_ordinals: &mut [u32; ClusterBucketId::COUNT],
    ) -> anyhow::Result<u32> {
        let idx = mid.0 as usize;
        let b_idx = bucket.as_usize();
        if idx <= MAX_DENSE_ROUTER_MID {
            if self.ordinal_slots.len() <= idx {
                self.ordinal_slots
                    .resize(idx + 1, MidOrdinalSlot::UNASSIGNED);
            }
            let cur = self.ordinal_slots[idx];
            if cur == MidOrdinalSlot::UNASSIGNED {
                let ord = bucket_ordinals[b_idx];
                bucket_ordinals[b_idx] = ord
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
                if let Some(single_slot) = MidOrdinalSlot::single(bucket, ord) {
                    self.ordinal_slots[idx] = single_slot;
                } else {
                    self.ordinal_slots[idx] = MidOrdinalSlot::MULTI;
                    self.overflow_ordinals.insert(mid, vec![(bucket, ord)]);
                }
                return Ok(ord);
            } else if let Some((first_b, first_ord)) = cur.as_single() {
                if first_b == bucket {
                    return Ok(first_ord);
                }
                let ord = bucket_ordinals[b_idx];
                bucket_ordinals[b_idx] = ord
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
                self.ordinal_slots[idx] = MidOrdinalSlot::MULTI;
                self.overflow_ordinals
                    .insert(mid, vec![(first_b, first_ord), (bucket, ord)]);
                return Ok(ord);
            }
        }
        let list = self.overflow_ordinals.entry(mid).or_default();
        if let Some(&(_, existing_ord)) = list.iter().find(|&&(b, _)| b == bucket) {
            return Ok(existing_ord);
        }
        let ord = bucket_ordinals[b_idx];
        bucket_ordinals[b_idx] = ord
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
        list.push((bucket, ord));
        Ok(ord)
    }

    #[inline]
    pub(crate) fn has_ordinal_routing(&self, mid: MemberSeqId) -> bool {
        let idx = mid.0 as usize;
        if let Some(&slot) = self.ordinal_slots.get(idx) {
            slot != MidOrdinalSlot::UNASSIGNED
        } else {
            self.overflow_ordinals.contains_key(&mid)
        }
    }

    #[inline]
    pub(crate) fn for_each_bucket_ordinal<F>(
        &self,
        mid: MemberSeqId,
        mut f: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(ClusterBucketId, u32) -> anyhow::Result<()>,
    {
        let idx = mid.0 as usize;
        if let Some(&slot) = self.ordinal_slots.get(idx) {
            if slot == MidOrdinalSlot::UNASSIGNED {
                return Ok(());
            } else if let Some((b, ord)) = slot.as_single() {
                return f(b, ord);
            }
        }
        if let Some(list) = self.overflow_ordinals.get(&mid) {
            for &(b, ord) in list {
                f(b, ord)?;
            }
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn bucket_mask(&self, mid: MemberSeqId) -> u128 {
        if !self.ordinal_slots.is_empty() || !self.overflow_ordinals.is_empty() {
            let mut mask = 0u128;
            let _ = self.for_each_bucket_ordinal(mid, |b, _| {
                mask |= b.bit_mask();
                Ok(())
            });
            return mask;
        }
        let idx = mid.0 as usize;
        if let Some(&slot) = self.slots.get(idx) {
            if slot == MidBucketSlot::UNASSIGNED {
                0
            } else if let Some(b) = slot.as_single() {
                b.bit_mask()
            } else {
                self.overflow_masks.get(&mid).copied().unwrap_or(0)
            }
        } else {
            self.overflow_masks.get(&mid).copied().unwrap_or(0)
        }
    }
}
