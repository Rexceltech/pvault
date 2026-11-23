//! Startup-Sampled Universal Column Selectivity Histograms (`CDF`) & Cost-Based Query Planning Primitives
//! (`pvault_core::column_stats`, `RM-95` / `INV-HIST-SELECTIVITY-PLANNER-1`).
//!
//! Stores compact L1-resident 256-bin `u16` cumulative distribution functions (`ColumnCdf256`,
//! `514 bytes` per column) constructed from `64 × 64 = 4,096` stratified cache-line block samples
//! (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`), enabling $O(1)$ empirical range/LUT selectivity
//! estimation for 1D biophysical columns, sequence lengths, molecular weights, cluster sizes,
//! member identity/coverage, cluster zone bounds, and `.p3d` 3D structural metadata columns.

use serde::{Deserialize, Serialize};

use crate::biophysics::BiophysicsMetric;
use crate::types::{
    BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, SeqLenInterval, Structure3dColumnId,
};

/// Maximum number of 64-element cache-line blocks sampled at vault open (`64` blocks).
pub const HIST_SAMPLE_BLOCKS: usize = 64;

/// Number of contiguous elements sampled per block (`64` rows = `1` 64B `u8` cache line).
pub const HIST_BLOCK_LEN: usize = 64;

/// Maximum total sampled rows per column (`64 × 64 = 4,096`, fitting cleanly in `u16`).
pub const HIST_MAX_SAMPLES: usize = HIST_SAMPLE_BLOCKS * HIST_BLOCK_LEN;

/// Compact 256-bin cumulative distribution function (`514 bytes`) over a quantized `0..=255` domain
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`, `INV-EXACT-INGEST-COLUMN-STATS`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColumnCdf256 {
    /// Cumulative sample counts `cdf[b] = count(val <= b)` for `b in 0..=255`.
    cdf: [u16; 256],
    /// Total number of sampled rows (`0..=65535`).
    sample_count: u16,
}

const _: () = assert!(core::mem::size_of::<ColumnCdf256>() == 514);
const _: () = assert!(core::mem::align_of::<ColumnCdf256>() == 2);

impl Default for ColumnCdf256 {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl ColumnCdf256 {
    /// Empty CDF with `sample_count == 0`.
    pub const EMPTY: Self = Self {
        cdf: [0u16; 256],
        sample_count: 0,
    };

    /// Builds a `ColumnCdf256` from a 256-bin frequency histogram (`hist[b] = count(val == b)`).
    #[inline]
    #[must_use]
    pub const fn from_histogram(hist: &[u16; 256]) -> Self {
        let mut cdf = [0u16; 256];
        let mut acc: u16 = 0;
        let mut i = 0usize;
        while i < 256 {
            acc = acc.saturating_add(hist[i]);
            cdf[i] = acc;
            i += 1;
        }
        Self {
            cdf,
            sample_count: acc,
        }
    }

    /// Builds a `ColumnCdf256` from an exact full-corpus 64-bit frequency histogram
    /// (`INV-EXACT-INGEST-COLUMN-STATS`).
    ///
    /// Preserves exact integer counts when `total <= 65,535` and monotonically scales cumulative
    /// counts onto `[0..=65,535]` via `(acc * 65,535) / total` when `total > 65,535`.
    #[inline]
    #[must_use]
    pub const fn from_u64_histogram(hist: &[u64; 256]) -> Self {
        let mut total: u64 = 0;
        let mut i = 0usize;
        while i < 256 {
            total = total.saturating_add(hist[i]);
            i += 1;
        }
        if total == 0 {
            return Self::EMPTY;
        }
        let mut cdf = [0u16; 256];
        if total <= u16::MAX as u64 {
            let mut acc: u16 = 0;
            let mut b = 0usize;
            while b < 256 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "total <= 65535 guarantees each bin count fits in u16"
                )]
                let c = hist[b] as u16;
                acc = acc.saturating_add(c);
                cdf[b] = acc;
                b += 1;
            }
            Self {
                cdf,
                sample_count: acc,
            }
        } else {
            let mut acc: u128 = 0;
            let total_u128 = total as u128;
            let mut b = 0usize;
            while b < 256 {
                acc += hist[b] as u128;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "acc <= total_u128 guarantees (acc * 65535) / total_u128 is in 0..=65535"
                )]
                let scaled = ((acc * 65_535) / total_u128) as u16;
                cdf[b] = scaled;
                b += 1;
            }
            Self {
                cdf,
                sample_count: u16::MAX,
            }
        }
    }

    /// Returns the total number of samples accumulated in this CDF (`0..=4096`).
    #[inline]
    #[must_use]
    pub const fn sample_count(&self) -> u16 {
        self.sample_count
    }

    /// Returns the exact number of sampled values falling within the inclusive bin range `[lo, hi]`.
    #[inline]
    #[must_use]
    pub const fn range_count(&self, lo: u8, hi: u8) -> u16 {
        if lo > hi || self.sample_count == 0 {
            return 0;
        }
        let below = if lo == 0 {
            0
        } else {
            self.cdf[(lo - 1) as usize]
        };
        self.cdf[hi as usize].saturating_sub(below)
    }

    /// Returns the empirical survival fraction in permille (`0..=1000`) for inclusive bin range `[lo, hi]`,
    /// or `None` if `self.sample_count == 0`.
    ///
    /// When `lo <= hi` (a non-empty bin interval) and `range_count == 0`, returns `Some(1)` so `0` permille
    /// is strictly reserved for provably unsatisfiable (`AlwaysFalse`) predicates.
    #[inline]
    #[must_use]
    pub fn range_survival_permille(&self, lo: u8, hi: u8) -> Option<u16> {
        if self.sample_count == 0 {
            return None;
        }
        if lo > hi {
            return Some(0);
        }
        let cnt = u32::from(self.range_count(lo, hi));
        let total = u32::from(self.sample_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cnt <= total, so (cnt * 1000) / total is bounded within 0..=1000"
        )]
        let permille = ((cnt * 1000) / total) as u16;
        Some(if permille == 0 { 1 } else { permille })
    }

    /// Returns the empirical survival fraction in permille (`0..=1000`) for an arbitrary 256-bit
    /// lookup table `lut` (`[u64; 4]`), or `None` if `self.sample_count == 0`.
    #[inline]
    #[must_use]
    pub fn lut_survival_permille(&self, lut: &[u64; 4]) -> Option<u16> {
        if self.sample_count == 0 {
            return None;
        }
        if (lut[0] | lut[1] | lut[2] | lut[3]) == 0 {
            return Some(0);
        }
        let mut matched: u32 = 0;
        let mut w = 0usize;
        while w < 4 {
            let mut word = lut[w];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "w in 0..4, so w * 64 is in 0..=192"
            )]
            let base_bin = (w * 64) as u8;
            while word != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "word.trailing_zeros() is in 0..=63"
                )]
                let bit = word.trailing_zeros() as u8;
                let bin = base_bin + bit;
                matched += u32::from(self.range_count(bin, bin));
                word &= word - 1;
            }
            w += 1;
        }
        let total = u32::from(self.sample_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "matched <= total, so (matched * 1000) / total is bounded within 0..=1000"
        )]
        let permille = ((matched * 1000) / total) as u16;
        Some(if permille == 0 { 1 } else { permille })
    }

    /// Returns the quantized bin index (`0..=255`) corresponding to `permille` (`0..=1000`).
    #[inline]
    #[must_use]
    pub fn quantile_bin(&self, permille: u16) -> u8 {
        if self.sample_count == 0 {
            return 0;
        }
        let clamped = if permille > 1000 { 1000 } else { permille };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "target <= sample_count <= 4096, fitting in u16"
        )]
        let target = ((u32::from(self.sample_count) * u32::from(clamped)).div_ceil(1000)) as u16;
        let target = if target == 0 { 1 } else { target };
        let mut lo = 0usize;
        let mut hi = 255usize;
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if self.cdf[mid] < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "lo is bounded within 0..=255"
        )]
        let out = lo as u8;
        out
    }

    /// Downsamples the 256-bin CDF into a 16-bin histogram in permille (`0..=1000`) for compact
    /// sparkline serialization (`INV-HIST-SPARKLINE-MCP-BOUND-5`).
    #[inline]
    #[must_use]
    pub fn downsample_16_permille(&self) -> [u16; 16] {
        let mut bins = [0u16; 16];
        if self.sample_count == 0 {
            return bins;
        }
        let total = u32::from(self.sample_count);
        let mut k = 0usize;
        while k < 16 {
            #[expect(clippy::cast_possible_truncation, reason = "k * 16 + 15 is in 0..=255")]
            let lo = (k * 16) as u8;
            let hi = lo + 15;
            let cnt = u32::from(self.range_count(lo, hi));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "cnt <= total, so (cnt * 1000) / total is in 0..=1000"
            )]
            let pm = ((cnt * 1000) / total) as u16;
            bins[k] = pm;
            k += 1;
        }
        bins
    }
}

/// Maps a sequence residue length `len` (`0..=65535`) monotonically onto a quantized `0..=255` bin:
/// - `0..=127` aa: `1 aa` per bin (`0..=127`)
/// - `128..=383` aa: `4 aa` per bin (`128..=191`)
/// - `384..=895` aa: `16 aa` per bin (`192..=223`)
/// - `>= 896` aa: `128 aa` per bin (`224..=255`)
#[inline]
#[must_use]
pub const fn quantize_seq_len_bin(len: u16) -> u8 {
    if len < 128 {
        #[expect(clippy::cast_possible_truncation, reason = "len < 128")]
        return len as u8;
    }
    if len < 384 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "128 + (len - 128) / 4 is in 128..=191"
        )]
        return (128 + ((len - 128) >> 2)) as u8;
    }
    if len < 896 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "192 + (len - 384) / 16 is in 192..=223"
        )]
        return (192 + ((len - 384) >> 4)) as u8;
    }
    let step = (len - 896) >> 7;
    let clamped = if step > 31 { 31 } else { step };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "224 + clamped is in 224..=255"
    )]
    let out = (224 + clamped) as u8;
    out
}

/// Approximate midpoint residue length (`f32`) for a quantized sequence-length bin `bin` (`0..=255`).
#[inline]
#[must_use]
pub const fn dequantize_seq_len_bin(bin: u8) -> f32 {
    if bin < 128 {
        bin as f32
    } else if bin < 192 {
        128.0 + ((bin - 128) as f32) * 4.0
    } else if bin < 224 {
        384.0 + ((bin - 192) as f32) * 16.0
    } else {
        896.0 + ((bin - 224) as f32) * 128.0
    }
}

/// Inclusive sequence-length interval `[min_len, max_len]` (`0..=65535`) covered by quantized
/// sequence-length bin `bin` (`0..=255`).
#[inline]
#[must_use]
pub const fn seq_len_bin_bounds(bin: u8) -> (u16, u16) {
    if bin < 128 {
        let v = bin as u16;
        (v, v)
    } else if bin < 192 {
        let lo = 128 + ((bin - 128) as u16) * 4;
        (lo, lo + 3)
    } else if bin < 224 {
        let lo = 384 + ((bin - 192) as u16) * 16;
        (lo, lo + 15)
    } else if bin < 255 {
        let lo = 896 + ((bin - 224) as u16) * 128;
        (lo, lo + 127)
    } else {
        (896 + 31 * 128, u16::MAX)
    }
}

/// Maps a molecular weight in deca-Daltons (`mw_deca_da` in `0..=65535`, `10 Da` units) onto `0..=255`
/// (`2,560 Da` per bin).
#[inline]
#[must_use]
pub const fn quantize_mw_deca_bin(mw_deca_da: u16) -> u8 {
    mw_deca_da.to_be_bytes()[0]
}

/// Maps a cluster size (`member_count: u32`) monotonically onto a quantized `0..=255` bin:
/// - `0..=63`: `1` member per bin (`0..=63`)
/// - `64..=319`: `4` members per bin (`64..=127`)
/// - `320..=2367`: `32` members per bin (`128..=191`)
/// - `>= 2368`: `256` members per bin (`192..=255`)
#[inline]
#[must_use]
pub const fn quantize_cluster_size_bin(member_count: u32) -> u8 {
    if member_count < 64 {
        #[expect(clippy::cast_possible_truncation, reason = "member_count < 64")]
        return member_count as u8;
    }
    if member_count < 320 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64 + (member_count - 64) / 4 is in 64..=127"
        )]
        return (64 + ((member_count - 64) >> 2)) as u8;
    }
    if member_count < 2368 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "128 + (member_count - 320) / 32 is in 128..=191"
        )]
        return (128 + ((member_count - 320) >> 5)) as u8;
    }
    let step = (member_count - 2368) >> 8;
    let clamped = if step > 63 { 63 } else { step };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "192 + clamped is in 192..=255"
    )]
    let out = (192 + clamped) as u8;
    out
}

/// Inclusive cluster-member count interval `[min_members, max_members]` covered by quantized
/// cluster-size bin `bin` (`0..=255`).
#[inline]
#[must_use]
pub const fn cluster_size_bin_bounds(bin: u8) -> (u32, u32) {
    if bin < 64 {
        let v = bin as u32;
        (v, v)
    } else if bin < 128 {
        let lo = 64 + ((bin - 64) as u32) * 4;
        (lo, lo + 3)
    } else if bin < 192 {
        let lo = 320 + ((bin - 128) as u32) * 32;
        (lo, lo + 31)
    } else if bin < 255 {
        let lo = 2368 + ((bin - 192) as u32) * 256;
        (lo, lo + 255)
    } else {
        (2368 + 63 * 256, u32::MAX)
    }
}

/// Representative midpoint cluster size $\hat{m}(b)$ (`u64`) for quantized cluster-size bin `bin`
/// (`0..=255`), used to convert cluster-space histogram counts into sequence-space survival mass.
#[inline]
#[must_use]
pub const fn dequantize_cluster_size_bin_midpoint(bin: u8) -> u64 {
    if bin < 64 {
        bin as u64
    } else if bin < 128 {
        64 + ((bin - 64) as u64) * 4 + 2
    } else if bin < 192 {
        320 + ((bin - 128) as u64) * 32 + 16
    } else if bin < 255 {
        2368 + ((bin - 192) as u64) * 256 + 128
    } else {
        2368 + 63 * 256 + 256
    }
}

/// Extracts the serialized Roaring descriptive header byte slice (`4 bytes` per 16-bit container)
/// without allocating or touching container payload pages.
#[inline]
#[must_use]
pub fn roaring_serialized_descriptive_header(bytes: &[u8]) -> Option<&[u8]> {
    const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
    const SERIAL_COOKIE: u32 = 12347;

    let cookie_bytes = bytes.get(0..4)?;
    let cookie = u32::from_le_bytes([
        cookie_bytes[0],
        cookie_bytes[1],
        cookie_bytes[2],
        cookie_bytes[3],
    ]);

    let (num_containers, desc_hdr_start) = if cookie == SERIAL_COOKIE_NO_RUNCONTAINER {
        let count_bytes = bytes.get(4..8)?;
        let count = usize::try_from(u32::from_le_bytes([
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
        ]))
        .ok()?;
        (count, 8usize)
    } else if (cookie & 0xFFFF) == SERIAL_COOKIE {
        let count = ((cookie >> 16) as usize).checked_add(1)?;
        let run_bitset_bytes = count.checked_add(7)? / 8;
        (count, 4usize.checked_add(run_bitset_bytes)?)
    } else {
        return None;
    };

    let desc_hdr_bytes = num_containers.checked_mul(4)?;
    let desc_hdr_end = desc_hdr_start.checked_add(desc_hdr_bytes)?;
    bytes.get(desc_hdr_start..desc_hdr_end)
}

/// Computes the exact cardinality (`u64`) of a standard serialized `RoaringBitmap` byte slice
/// in $O(\text{containers})$ time with **zero heap allocations** by summing the 16-bit container
/// descriptive header (`INV-ROARING-HEADER-CARDINALITY`).
#[inline]
#[must_use]
pub fn roaring_serialized_cardinality_header_only(bytes: &[u8]) -> Option<u64> {
    let desc_hdr = roaring_serialized_descriptive_header(bytes)?;
    let mut total_card = 0u64;
    for chunk in desc_hdr.as_chunks::<4>().0 {
        let card_minus_1 = u16::from_le_bytes([chunk[2], chunk[3]]);
        total_card += u64::from(card_minus_1) + 1;
    }
    Some(total_card)
}

/// Total, monotonic, panic-free Roaring cardinality estimator from serialized `byte_len` alone
/// (`INV-TIER0-DIR-CARDINALITY-O1`).
///
/// Used exclusively on `MADV_RANDOM` bitmap arenas where dereferencing payload pages during
/// planning or `EXPLAIN` is forbidden:
/// - `byte_len == 0` or `universe_len == 0`: `0`
/// - `byte_len < 8,192` (`Array` container regime, `2 B/elem` + `8 B` header):
///   `((byte_len.saturating_sub(8)) / 2).max(1).min(universe_len)`
/// - `byte_len >= 8,192` (`Bitset` container regime, `8,192 B` per `4,097..=65,536` elements):
///   `((byte_len / 8,192) * 16,384 + (byte_len % 8,192) / 2).max(4,097).min(universe_len)`
#[inline]
#[must_use]
pub const fn estimate_roaring_cardinality_from_byte_len(byte_len: u64, universe_len: u64) -> u64 {
    if byte_len == 0 || universe_len == 0 {
        return 0;
    }
    let raw = if byte_len < 8_192 {
        let elems = byte_len.saturating_sub(8) / 2;
        if elems == 0 { 1 } else { elems }
    } else {
        let full_bitsets = byte_len / 8_192;
        let rem_elems = (byte_len % 8_192) / 2;
        let est = full_bitsets
            .saturating_mul(16_384)
            .saturating_add(rem_elems);
        if est < 4_097 { 4_097 } else { est }
    };
    if raw > universe_len {
        universe_len
    } else {
        raw
    }
}

/// Exact or directory-estimated sequence/chain cardinality (`INV-TIER0-DIR-CARDINALITY-O1`).
///
/// Tracks `is_exact` so complement/negated predicates (`!=`, `NOT IN`, `reviewed = false`)
/// subtract from `universe` down to `0` **only** when `is_exact == true`, while clamping
/// heuristic complements to `1..=universe` when `universe > 0`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CardinalityEstimate {
    pub count: u64,
    pub is_exact: bool,
}

impl CardinalityEstimate {
    #[inline]
    #[must_use]
    pub const fn exact(count: u64) -> Self {
        Self {
            count,
            is_exact: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn heuristic(count: u64) -> Self {
        Self {
            count,
            is_exact: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_exact_zero(self) -> bool {
        self.is_exact && self.count == 0
    }

    /// Computes the sequence/chain cardinality estimate for the set complement `universe \ self`.
    #[inline]
    #[must_use]
    pub const fn complement(self, universe: u64) -> Self {
        if universe == 0 {
            return Self::exact(0);
        }
        let clamped = if self.count > universe {
            universe
        } else {
            self.count
        };
        let rem = universe - clamped;
        if self.is_exact {
            Self::exact(rem)
        } else {
            Self::heuristic(if rem == 0 { 1 } else { rem })
        }
    }

    /// Scales a parent-vault cardinality estimate onto a virtual tier sub-universe (`universe < parent_universe`).
    #[inline]
    #[must_use]
    pub const fn scale_to_universe(self, universe: u64, parent_universe: u64) -> Self {
        if universe == 0 || self.count == 0 {
            return Self {
                count: 0,
                is_exact: self.is_exact,
            };
        }
        if parent_universe == 0 || universe >= parent_universe {
            let capped = if self.count > universe {
                universe
            } else {
                self.count
            };
            return Self {
                count: capped,
                is_exact: self.is_exact,
            };
        }
        let capped_count = if self.count < parent_universe {
            self.count
        } else {
            parent_universe
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "capped_count <= parent_universe guarantees scaled <= universe <= u64::MAX"
        )]
        let scaled =
            (((capped_count as u128) * (universe as u128)) / (parent_universe as u128)) as u64;
        Self::heuristic(if scaled == 0 { 1 } else { scaled })
    }

    /// Converts this cardinality estimate into a survival fraction in permille (`0..=1000`) over `universe`.
    #[inline]
    #[must_use]
    pub const fn to_survival_permille(self, universe: u64) -> u16 {
        if universe == 0 {
            return if self.is_exact && self.count == 0 {
                0
            } else {
                500
            };
        }
        if self.count == 0 {
            return if self.is_exact { 0 } else { 1 };
        }
        let capped = if self.count > universe {
            universe
        } else {
            self.count
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "capped <= universe guarantees (capped * 1000) / universe is in 0..=1000"
        )]
        let pm = (((capped as u128) * 1000) / (universe as u128)) as u16;
        if pm == 0 { 1 } else { pm }
    }
}

/// Exact Section 0 `RawHeader` sequence and cluster population priors (`0 ns` L1-resident) used
/// to weight conditional `VaultColumnStats` sub-population CDFs (`cluster_size_cdf`, `pct_id_cdf`,
/// `cov_cdf`) via the Law of Total Probability (`INV-OR-BROADEST-FIRST-COMPLEMENT`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VaultShapePriors {
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub multi_member_seq_end: u64,
}

/// Maps `.p3d` crystallographic/cryo-EM resolution in hundredths of Å (`0` = non-experimental,
/// `1..=65535` = `0.01 Å` units) onto `0..=255` (`0` = non-experimental, `1..=255` = `0.04 Å` steps up to `10.20 Å`).
#[inline]
#[must_use]
pub const fn quantize_resolution_bin(res_hundredths: u16) -> u8 {
    if res_hundredths == 0 {
        return 0;
    }
    let step = res_hundredths.saturating_add(3) >> 2;
    let clamped = if step == 0 {
        1
    } else if step > 255 {
        255
    } else {
        step
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped is bounded within 1..=255"
    )]
    let out = clamped as u8;
    out
}

/// Compact 16-bin distribution summary and quantile triad (`p5`, `p50`, `p95`) for UI filter slider
/// sparklines (`INV-HIST-SPARKLINE-MCP-BOUND-5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ColumnDistributionSummaryDto {
    pub column_name: String,
    pub sample_count: u16,
    pub p5: f32,
    pub p50: f32,
    pub p95: f32,
    /// 16-bin frequency histogram normalized to permille (`0..=1000`).
    pub bins_16_permille: [u16; 16],
}

/// Persisted exact or startup-sampled column selectivity histograms (`CDF`) and exact terminus
/// intactness summary counts for a 1D `.pvault` sequence vault
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`, `INV-ZONE-LOW-SELECTIVITY-BYPASS`,
/// `INV-EXACT-INGEST-COLUMN-STATS`, `INV-TERMINUS-SIMD64-1`).
///
/// Tracks all 16 `SoaBiophysView` sequence columns, the 15 planar multi-member cluster zone
/// min/max columns (`zone_min_cdf` / `zone_max_cdf`), `seq_len`, `mw_deca`, `cluster_size`,
/// `pct_id`, and `cov` (`51 * 514 = 26,214 bytes`), plus exact ingest-computed terminus
/// intactness permilles and `u64` counts (`22 bytes`, total `26,236 bytes`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VaultColumnStats {
    pub biophys_cdf: [ColumnCdf256; BiophysicsColumnId::COUNT],
    pub zone_min_cdf: [ColumnCdf256; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    pub zone_max_cdf: [ColumnCdf256; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    pub seq_len_cdf: ColumnCdf256,
    pub mw_deca_cdf: ColumnCdf256,
    pub cluster_size_cdf: ColumnCdf256,
    pub pct_id_cdf: ColumnCdf256,
    pub cov_cdf: ColumnCdf256,
    /// Fraction of sequences with `has_intact_n_term == true` in permille (`0..=1000`).
    pub intact_n_term_permille: u16,
    /// Fraction of sequences with `has_intact_c_term == true` in permille (`0..=1000`).
    pub intact_c_term_permille: u16,
    /// Little-endian `u16` words of the exact `u64` count of sequences with `has_intact_n_term == true`.
    pub intact_n_term_count_words: [u16; 4],
    /// Little-endian `u16` words of the exact `u64` count of sequences with `has_intact_c_term == true`.
    pub intact_c_term_count_words: [u16; 4],
    /// `1` when exact terminus intactness stats were populated at ingest, `0` when unpopulated (`EMPTY`).
    pub termini_stats_populated: u16,
}

const _: () = assert!(core::mem::size_of::<VaultColumnStats>() == 26_236);
const _: () = assert!(core::mem::align_of::<VaultColumnStats>() == 2);

impl Default for VaultColumnStats {
    fn default() -> Self {
        Self::EMPTY
    }
}

#[inline]
const fn u64_to_u16_le_words(val: u64) -> [u16; 4] {
    [
        (val & 0xFFFF) as u16,
        ((val >> 16) & 0xFFFF) as u16,
        ((val >> 32) & 0xFFFF) as u16,
        ((val >> 48) & 0xFFFF) as u16,
    ]
}

#[inline]
const fn u64_from_u16_le_words(w: [u16; 4]) -> u64 {
    (w[0] as u64) | ((w[1] as u64) << 16) | ((w[2] as u64) << 32) | ((w[3] as u64) << 48)
}

#[inline]
const fn ratio_permille_u64(count: u64, total: u64) -> u16 {
    if total == 0 || count == 0 {
        return 0;
    }
    if count >= total {
        return 1000;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "0 < count < total guarantees ((count as u128) * 1000) / (total as u128) is in 0..=1000"
    )]
    let raw = (((count as u128) * 1000) / (total as u128)) as u16;
    if raw == 0 {
        1
    } else if raw >= 1000 {
        999
    } else {
        raw
    }
}

impl VaultColumnStats {
    /// Static empty `VaultColumnStats` (`sample_count == 0` across all columns).
    pub const EMPTY: Self = Self::empty();

    /// Returns an empty `VaultColumnStats` (`sample_count == 0` across all columns).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            biophys_cdf: [ColumnCdf256::EMPTY; BiophysicsColumnId::COUNT],
            zone_min_cdf: [ColumnCdf256::EMPTY; BIOPHYS_ZONE_U8_COLUMN_COUNT],
            zone_max_cdf: [ColumnCdf256::EMPTY; BIOPHYS_ZONE_U8_COLUMN_COUNT],
            seq_len_cdf: ColumnCdf256::EMPTY,
            mw_deca_cdf: ColumnCdf256::EMPTY,
            cluster_size_cdf: ColumnCdf256::EMPTY,
            pct_id_cdf: ColumnCdf256::EMPTY,
            cov_cdf: ColumnCdf256::EMPTY,
            intact_n_term_permille: 0,
            intact_c_term_permille: 0,
            intact_n_term_count_words: [0; 4],
            intact_c_term_count_words: [0; 4],
            termini_stats_populated: 0,
        }
    }

    /// Populates exact whole-vault terminus intactness counts and permille selectivities (`INV-TERMINUS-SIMD64-1`).
    #[inline]
    #[must_use]
    pub const fn with_termini_counts(
        mut self,
        total_seqs: u64,
        intact_n_count: u64,
        intact_c_count: u64,
    ) -> Self {
        self.intact_n_term_permille = ratio_permille_u64(intact_n_count, total_seqs);
        self.intact_c_term_permille = ratio_permille_u64(intact_c_count, total_seqs);
        self.intact_n_term_count_words = u64_to_u16_le_words(intact_n_count);
        self.intact_c_term_count_words = u64_to_u16_le_words(intact_c_count);
        self.termini_stats_populated = 1;
        self
    }

    /// Returns the exact count of sequences with `has_intact_n_term == true`, if populated.
    #[inline]
    #[must_use]
    pub const fn intact_n_term_count(&self) -> Option<u64> {
        if self.termini_stats_populated != 0 {
            Some(u64_from_u16_le_words(self.intact_n_term_count_words))
        } else {
            None
        }
    }

    /// Returns the exact count of sequences with `has_intact_c_term == true`, if populated.
    #[inline]
    #[must_use]
    pub const fn intact_c_term_count(&self) -> Option<u64> {
        if self.termini_stats_populated != 0 {
            Some(u64_from_u16_le_words(self.intact_c_term_count_words))
        } else {
            None
        }
    }

    /// Returns `true` iff exact terminus stats are populated and every sequence (`total_seqs`) has `has_intact_n_term == true`.
    #[inline]
    #[must_use]
    pub const fn is_all_n_term_intact(&self, total_seqs: u64) -> bool {
        match self.intact_n_term_count() {
            Some(cnt) => cnt == total_seqs,
            None => false,
        }
    }

    /// Returns `true` iff exact terminus stats are populated and zero sequences have `has_intact_n_term == true`.
    #[inline]
    #[must_use]
    pub const fn is_zero_n_term_intact(&self) -> bool {
        matches!(self.intact_n_term_count(), Some(0))
    }

    /// Returns `true` iff exact terminus stats are populated and every sequence (`total_seqs`) has `has_intact_c_term == true`.
    #[inline]
    #[must_use]
    pub const fn is_all_c_term_intact(&self, total_seqs: u64) -> bool {
        match self.intact_c_term_count() {
            Some(cnt) => cnt == total_seqs,
            None => false,
        }
    }

    /// Returns `true` iff exact terminus stats are populated and zero sequences have `has_intact_c_term == true`.
    #[inline]
    #[must_use]
    pub const fn is_zero_c_term_intact(&self) -> bool {
        matches!(self.intact_c_term_count(), Some(0))
    }

    /// Estimates the sequence-level survival fraction in permille (`0..=1000`) for `has_intact_n_term == expected`.
    #[inline]
    #[must_use]
    pub const fn estimate_intact_n_term_survival_permille(&self, expected: bool) -> u16 {
        if self.termini_stats_populated == 0 {
            return 500;
        }
        if expected {
            self.intact_n_term_permille
        } else {
            1000u16.saturating_sub(self.intact_n_term_permille)
        }
    }

    /// Estimates the sequence-level survival fraction in permille (`0..=1000`) for `has_intact_c_term == expected`.
    #[inline]
    #[must_use]
    pub const fn estimate_intact_c_term_survival_permille(&self, expected: bool) -> u16 {
        if self.termini_stats_populated == 0 {
            return 500;
        }
        if expected {
            self.intact_c_term_permille
        } else {
            1000u16.saturating_sub(self.intact_c_term_permille)
        }
    }

    /// Estimates the empirical multi-member cluster `NoneMatch + AllMatch` ("decided") rate in
    /// permille (`0..=1000`) for a 1D `u8` interval predicate `[p_lo, p_hi]` on `col_id`
    /// (`INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    ///
    /// Exploits the pointwise monotonicity identity `zone_min[c] <= zone_max[c]`: for any threshold `T`,
    /// `count(zone_min < T <= zone_max) == count(zone_min < T) - count(zone_max < T)` holds
    /// **identically** from the two 1D marginal CDFs `zone_min_cdf` and `zone_max_cdf`.
    #[inline]
    #[must_use]
    pub fn estimate_zone_u8_decided_permille(
        &self,
        col_id: BiophysicsColumnId,
        p_lo: u8,
        p_hi: u8,
    ) -> Option<u16> {
        if col_id == BiophysicsColumnId::Topology {
            return None;
        }
        let col = col_id.as_usize();
        if col >= BIOPHYS_ZONE_U8_COLUMN_COUNT {
            return None;
        }
        let min_cdf = &self.zone_min_cdf[col];
        let max_cdf = &self.zone_max_cdf[col];
        let n = min_cdf.sample_count();
        if n == 0 || max_cdf.sample_count() != n {
            return None;
        }
        if p_lo > p_hi {
            return Some(1000);
        }
        let straddle_lo = if p_lo == 0 {
            0
        } else {
            min_cdf
                .range_count(0, p_lo - 1)
                .saturating_sub(max_cdf.range_count(0, p_lo - 1))
        };
        let straddle_hi = if p_hi == u8::MAX {
            0
        } else {
            max_cdf
                .range_count(p_hi + 1, u8::MAX)
                .saturating_sub(min_cdf.range_count(p_hi + 1, u8::MAX))
        };
        let n_u32 = u32::from(n);
        let undecided = (u32::from(straddle_lo) + u32::from(straddle_hi)).min(n_u32);
        let decided = n_u32 - undecided;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "decided <= n_u32, so (decided * 1000) / n_u32 is bounded within 0..=1000"
        )]
        let permille = ((decided * 1000) / n_u32) as u16;
        Some(permille)
    }

    /// Estimates the sequence-level survival fraction in permille (`0..=1000`) for `seq_len_bounds`.
    #[inline]
    #[must_use]
    pub fn estimate_seq_len_survival_permille(&self, bounds: SeqLenInterval) -> u16 {
        let lo_bin = quantize_seq_len_bin(bounds.min());
        let hi_bin = quantize_seq_len_bin(bounds.max());
        self.seq_len_cdf
            .range_survival_permille(lo_bin, hi_bin)
            .unwrap_or(500)
    }

    /// Estimates the sequence-level survival fraction in permille (`0..=1000`) for an arbitrary
    /// `seq_len` / `centroid_len` predicate tested via bin interval overlap `matches_interval(lo, hi)`.
    #[inline]
    #[must_use]
    pub fn estimate_seq_len_pred_survival_permille(
        &self,
        mut matches_interval: impl FnMut(u16, u16) -> bool,
    ) -> u16 {
        let mut lut = [0u64; 4];
        for bin in 0u8..=255 {
            let (lo, hi) = seq_len_bin_bounds(bin);
            if matches_interval(lo, hi) {
                lut[usize::from(bin >> 6)] |= 1u64 << (bin & 63);
            }
        }
        if (lut[0] | lut[1] | lut[2] | lut[3]) == 0 {
            return 0;
        }
        self.seq_len_cdf.lut_survival_permille(&lut).unwrap_or(500)
    }

    /// Estimates exact sequence-space survival permille (`0..=1000`) for `is_centroid = want_centroid`
    /// using `priors` (`0` iff matching sequence count is `0`, else clamped to `1..=1000`).
    #[inline]
    #[must_use]
    pub const fn estimate_is_centroid_survival_permille(
        priors: VaultShapePriors,
        want_centroid: bool,
    ) -> u16 {
        if priors.num_seqs == 0 {
            return 500;
        }
        let centroids = if priors.num_clusters < priors.num_seqs {
            priors.num_clusters
        } else {
            priors.num_seqs
        };
        let matching = if want_centroid {
            centroids
        } else {
            priors.num_seqs - centroids
        };
        if matching == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "matching <= priors.num_seqs guarantees (matching * 1000) / num_seqs is in 0..=1000"
        )]
        let pm = (((matching as u128) * 1000) / (priors.num_seqs as u128)) as u16;
        if pm == 0 { 1 } else { pm }
    }

    fn estimate_member_similarity_survival_permille(
        cdf: &ColumnCdf256,
        priors: VaultShapePriors,
        mut matches_pct: impl FnMut(u8) -> bool,
    ) -> u16 {
        let mut lut = [0u64; 4];
        let mut matches_100 = false;
        for pct in 0u8..=100 {
            if matches_pct(pct) {
                lut[usize::from(pct >> 6)] |= 1u64 << (pct & 63);
                if pct == 100 {
                    matches_100 = true;
                }
            }
        }
        if (lut[0] | lut[1]) == 0 {
            return 0;
        }
        if priors.num_seqs == 0 {
            return cdf.lut_survival_permille(&lut).unwrap_or(500);
        }
        let centroids = priors.num_clusters.min(priors.num_seqs);
        let deltas = priors.num_seqs - centroids;
        let delta_pm = if deltas == 0 {
            0u64
        } else {
            u64::from(cdf.lut_survival_permille(&lut).unwrap_or(500))
        };
        let centroid_term = if matches_100 {
            u128::from(centroids) * 1000
        } else {
            0
        };
        let num_x1000 = centroid_term + u128::from(deltas) * u128::from(delta_pm);
        if num_x1000 == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_x1000 <= num_seqs * 1000 guarantees quotient is in 0..=1000"
        )]
        let pm = (num_x1000 / u128::from(priors.num_seqs)) as u16;
        pm.max(1)
    }

    /// Estimates sequence-space survival permille (`0..=1000`) for `pct_id` predicates via the
    /// Law of Total Probability over centroids (`pct_id == 100`) and non-centroid delta members.
    #[inline]
    #[must_use]
    pub fn estimate_pct_id_survival_permille(
        &self,
        priors: VaultShapePriors,
        matches_pct: impl FnMut(u8) -> bool,
    ) -> u16 {
        Self::estimate_member_similarity_survival_permille(&self.pct_id_cdf, priors, matches_pct)
    }

    /// Estimates sequence-space survival permille (`0..=1000`) for `cov` predicates via the
    /// Law of Total Probability over centroids (`cov == 100`) and non-centroid delta members.
    #[inline]
    #[must_use]
    pub fn estimate_cov_survival_permille(
        &self,
        priors: VaultShapePriors,
        matches_pct: impl FnMut(u8) -> bool,
    ) -> u16 {
        Self::estimate_member_similarity_survival_permille(&self.cov_cdf, priors, matches_pct)
    }

    /// Estimates sequence-space survival permille (`0..=1000`) for `cluster_size` predicates via
    /// the Law of Total Probability over Range-B singletons (`member_count == 1`) and size-weighted
    /// multi-member `cluster_size_cdf` bins `2..=255` (`INV-OR-BROADEST-FIRST-COMPLEMENT`).
    #[must_use]
    pub fn estimate_cluster_size_survival_permille(
        &self,
        priors: VaultShapePriors,
        mut matches_interval: impl FnMut(u32, u32) -> bool,
    ) -> u16 {
        let matches_0 = matches_interval(0, 0);
        let matches_1 = matches_interval(1, 1);
        let mut any_multi_bin_matches = false;
        let mut total_multi_weight: u128 = 0;
        let mut matched_multi_weight: u128 = 0;

        for bin in 2u8..=255 {
            let (lo, hi) = cluster_size_bin_bounds(bin);
            let m = matches_interval(lo, hi);
            any_multi_bin_matches |= m;
            let cnt = u128::from(self.cluster_size_cdf.range_count(bin, bin));
            if cnt != 0 {
                let w = cnt * u128::from(dequantize_cluster_size_bin_midpoint(bin));
                total_multi_weight += w;
                if m {
                    matched_multi_weight += w;
                }
            }
        }
        if !matches_0 && !matches_1 && !any_multi_bin_matches {
            return 0;
        }
        if priors.num_seqs == 0 {
            if !any_multi_bin_matches {
                return if matches_1 { 500 } else { 0 };
            }
            if total_multi_weight == 0 {
                return 500;
            }
            if matched_multi_weight == 0 {
                return 1;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "matched_multi_weight <= total_multi_weight guarantees quotient in 0..=1000"
            )]
            let pm = ((matched_multi_weight * 1000) / total_multi_weight) as u16;
            return pm.max(1);
        }

        let multi_seqs = priors.multi_member_seq_end.min(priors.num_seqs);
        let single_seqs = priors.num_seqs - multi_seqs;
        let num_multi_clusters = priors.num_clusters.saturating_sub(single_seqs);
        let sample_cnt = self.cluster_size_cdf.sample_count();
        let is_exact_unscaled =
            sample_cnt > 0 && sample_cnt < u16::MAX && u64::from(sample_cnt) == num_multi_clusters;

        let p_multi_pm: u64 = if multi_seqs == 0 || !any_multi_bin_matches {
            0
        } else if total_multi_weight == 0 {
            if is_exact_unscaled { 0 } else { 500 }
        } else if matched_multi_weight == 0 {
            u64::from(!is_exact_unscaled)
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "matched_multi_weight <= total_multi_weight guarantees quotient in 0..=1000"
            )]
            let pm = ((matched_multi_weight * 1000) / total_multi_weight) as u64;
            pm.clamp(1, 1000)
        };

        let single_term = if matches_1 {
            u128::from(single_seqs) * 1000
        } else {
            0
        };
        let num_x1000 = single_term + u128::from(multi_seqs) * u128::from(p_multi_pm);
        if num_x1000 == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_x1000 <= num_seqs * 1000 guarantees quotient is in 0..=1000"
        )]
        let pm = (num_x1000 / u128::from(priors.num_seqs)) as u16;
        pm.max(1)
    }

    /// Exports compact 16-bin distribution summaries for Web Workbench filter sliders
    /// (`INV-HIST-SPARKLINE-MCP-BOUND-5`).
    #[must_use]
    pub fn to_distribution_summaries(&self) -> Vec<ColumnDistributionSummaryDto> {
        let mut out = Vec::with_capacity(3 + SPARKLINE_BIOPHYS_COLUMNS.len());
        out.extend(ColumnDistributionSummaryDto::from_cdf(
            "length",
            &self.seq_len_cdf,
            dequantize_seq_len_bin,
        ));
        for &(col_id, metric, name) in &SPARKLINE_BIOPHYS_COLUMNS {
            let cdf = &self.biophys_cdf[col_id.as_usize()];
            out.extend(ColumnDistributionSummaryDto::from_cdf(name, cdf, |bin| {
                crate::biophysics::CompiledBiophysPredicate::dequantize_byte_idx(metric, bin)
            }));
        }
        let topo_cdf = &self.biophys_cdf[BiophysicsColumnId::Topology.as_usize()];
        if topo_cdf.sample_count() > 0 {
            let mut tm_hist = [0u16; 256];
            let mut cc_hist = [0u16; 256];
            for b in 0u8..=255 {
                let cnt = topo_cdf.range_count(b, b);
                if cnt != 0 {
                    let tm = crate::types::unpack_topology_tm(b) as usize;
                    let cc = crate::types::unpack_topology_cc(b) as usize;
                    tm_hist[tm * 16] = tm_hist[tm * 16].saturating_add(cnt);
                    cc_hist[cc * 32] = cc_hist[cc * 32].saturating_add(cnt);
                }
            }
            let tm_cdf = ColumnCdf256::from_histogram(&tm_hist);
            let cc_cdf = ColumnCdf256::from_histogram(&cc_hist);
            out.extend(ColumnDistributionSummaryDto::from_cdf(
                "tm_helices",
                &tm_cdf,
                |bin| f32::from(bin >> 4),
            ));
            out.extend(ColumnDistributionSummaryDto::from_cdf(
                "coiled_coils",
                &cc_cdf,
                |bin| f32::from(bin >> 5),
            ));
        }
        out
    }
}

/// Biophysical columns exported as UI slider sparklines (DSL field name, `SoA` column, dequantizer metric).
const SPARKLINE_BIOPHYS_COLUMNS: [(BiophysicsColumnId, BiophysicsMetric, &str); 14] = [
    (
        BiophysicsColumnId::IsoelectricPoint,
        BiophysicsMetric::IsoelectricPoint,
        "pi",
    ),
    (BiophysicsColumnId::Gravy, BiophysicsMetric::Gravy, "gravy"),
    (
        BiophysicsColumnId::NetChargePh74,
        BiophysicsMetric::NetChargePh74,
        "charge",
    ),
    (
        BiophysicsColumnId::MaxHydropathyWindow19,
        BiophysicsMetric::MaxHydropathyWindow19,
        "max_hydro_19",
    ),
    (
        BiophysicsColumnId::ShannonEntropyBits,
        BiophysicsMetric::ShannonEntropyBits,
        "entropy",
    ),
    (
        BiophysicsColumnId::AliphaticIndex,
        BiophysicsMetric::AliphaticIndex,
        "aliphatic_index",
    ),
    (
        BiophysicsColumnId::CysCount,
        BiophysicsMetric::CysCount,
        "cys",
    ),
    (
        BiophysicsColumnId::CysPct,
        BiophysicsMetric::CysPct,
        "cys_pct",
    ),
    (
        BiophysicsColumnId::AromaticPct,
        BiophysicsMetric::AromaticPct,
        "aromatic_pct",
    ),
    (
        BiophysicsColumnId::FractionChargedResidues,
        BiophysicsMetric::FractionChargedResidues,
        "fcr",
    ),
    (
        BiophysicsColumnId::ProCount,
        BiophysicsMetric::ProCount,
        "pro",
    ),
    (
        BiophysicsColumnId::TrpTyrCount,
        BiophysicsMetric::TrpTyrCount,
        "trp_tyr",
    ),
    (
        BiophysicsColumnId::Uv280Extinction,
        BiophysicsMetric::Uv280Extinction,
        "uv280",
    ),
    (
        BiophysicsColumnId::LongestIdr,
        BiophysicsMetric::LongestIdr,
        "longest_idr",
    ),
];

impl ColumnDistributionSummaryDto {
    /// Projects `cdf` into a compact sparkline summary using `dequantize` to map bins to domain
    /// values, or `None` when `cdf` holds no samples.
    fn from_cdf(name: &str, cdf: &ColumnCdf256, dequantize: impl Fn(u8) -> f32) -> Option<Self> {
        (cdf.sample_count() > 0).then(|| Self {
            column_name: name.to_owned(),
            sample_count: cdf.sample_count(),
            p5: dequantize(cdf.quantile_bin(50)),
            p50: dequantize(cdf.quantile_bin(500)),
            p95: dequantize(cdf.quantile_bin(950)),
            bins_16_permille: cdf.downsample_16_permille(),
        })
    }
}

/// Persisted exact or startup-sampled column selectivity histograms (`CDF`) for a `.p3d` 3D structural vault
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`, `INV-EXACT-INGEST-COLUMN-STATS`, `INV-P3D-PER-RESIDUE-CONFIDENCE`,
/// `12 * 514 = 6,168 bytes`).
///
/// All four modality-partitioned quality histograms maintain `sample_count == N_total` so
/// `range_survival_permille` and `lut_survival_permille` return exact joint chain survival
/// $P(\text{modality} \land X \in S)$ (`INV-HIST-PRED-ORDER-2`):
/// - `u8_col_cdf[0..=1]` (`MeanPlddt`, `MinPlddt`): annotated predicted chains record in `0..=100`;
///   experimental and unannotated (`255`) chains record in sentinel bin `255`.
/// - `mean_bfactor_cdf` / `max_bfactor_cdf`: positive experimental chains record in `1..=255`;
///   predicted and unannotated/NMR (`0`) chains record in sentinel bin `0`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct P3dColumnStats {
    pub u8_col_cdf: [ColumnCdf256; Structure3dColumnId::COUNT],
    pub mean_bfactor_cdf: ColumnCdf256,
    pub max_bfactor_cdf: ColumnCdf256,
    pub resolution_cdf: ColumnCdf256,
    pub conf_count_cdf: ColumnCdf256,
    pub chain_len_cdf: ColumnCdf256,
}

const _: () = assert!(core::mem::size_of::<P3dColumnStats>() == 6_168);
const _: () = assert!(core::mem::align_of::<P3dColumnStats>() == 2);

impl Default for P3dColumnStats {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl P3dColumnStats {
    /// Static empty `P3dColumnStats` (`sample_count == 0` across all columns).
    pub const EMPTY: Self = Self::empty();

    /// Returns an empty `P3dColumnStats` (`sample_count == 0` across all columns).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            u8_col_cdf: [ColumnCdf256::EMPTY; Structure3dColumnId::COUNT],
            mean_bfactor_cdf: ColumnCdf256::EMPTY,
            max_bfactor_cdf: ColumnCdf256::EMPTY,
            resolution_cdf: ColumnCdf256::EMPTY,
            conf_count_cdf: ColumnCdf256::EMPTY,
            chain_len_cdf: ColumnCdf256::EMPTY,
        }
    }
}

/// Maps a single `.p3d` chain's tagged Section 4 Column `0..=1` quality bytes onto the four
/// joint-probability histogram bins `(mean_plddt_bin, min_plddt_bin, mean_bfactor_bin, max_bfactor_bin)`
/// so all four `ColumnCdf256` tables preserve `sample_count == N_total` (`INV-HIST-PRED-ORDER-2`).
#[inline]
#[must_use]
pub const fn p3d_joint_quality_histogram_bins(
    is_experimental: bool,
    col0_q: u8,
    col1_q: u8,
) -> (u8, u8, u8, u8) {
    if is_experimental {
        (255, 255, col0_q, col1_q)
    } else {
        let mean_plddt_bin = if col0_q <= 100 { col0_q } else { 255 };
        let min_plddt_bin = if col1_q <= 100 { col1_q } else { 255 };
        (mean_plddt_bin, min_plddt_bin, 0, 0)
    }
}

/// Deterministic iterator yielding up to `HIST_SAMPLE_BLOCKS` (`64`) evenly-spaced contiguous
/// `[start, end)` block ranges of length `<= HIST_BLOCK_LEN` (`64`) across `0..total_len`
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).
#[inline]
pub fn stratified_block64_ranges(
    total_len: usize,
) -> impl Iterator<Item = core::ops::Range<usize>> {
    let single_span = total_len <= HIST_MAX_SAMPLES;
    let num_blocks = if total_len == 0 {
        0
    } else if single_span {
        1
    } else {
        HIST_SAMPLE_BLOCKS
    };
    let max_start = total_len.saturating_sub(HIST_BLOCK_LEN);
    (0..num_blocks).map(move |b| {
        if single_span {
            0..total_len
        } else {
            let start = (b * max_start) / (HIST_SAMPLE_BLOCKS - 1);
            let end = (start + HIST_BLOCK_LEN).min(total_len);
            start..end
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_column_cdf256_range_and_lut_selectivity() {
        let mut hist = [0u16; 256];
        // Bell-like peak in bins 120..=135 (16 bins * 200 = 3200 samples), sparse tail in 10..=19 (10 * 4 = 40 samples)
        for slot in &mut hist[120..=135] {
            *slot = 200;
        }
        for slot in &mut hist[10..=19] {
            *slot = 4;
        }
        let cdf = ColumnCdf256::from_histogram(&hist);
        assert_eq!(cdf.sample_count(), 3240);
        // Wide bin span in empty/tail region (0..=60 = 61 bins) only has 40 samples (~12 permille)
        let tail_pm = cdf.range_survival_permille(0, 60).expect("non-empty cdf");
        // Narrow bin span in dense center (120..=135 = 16 bins) has 3200 samples (~987 permille)
        let center_pm = cdf
            .range_survival_permille(120, 135)
            .expect("non-empty cdf");
        assert!(tail_pm < 20);
        assert!(center_pm > 950);
        // 40 tail samples + 8 dense bins (120..=127) * 200 = 1640 >= ceil(3240 / 2) = 1620.
        assert_eq!(cdf.quantile_bin(500), 127);
        // Disjoint LUT over the tail (10..=19) plus one dense bin (130) = 40 + 200 = 240 samples.
        let mut lut = [0u64; 4];
        for b in (10u8..=19).chain(core::iter::once(130)) {
            lut[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        assert_eq!(cdf.lut_survival_permille(&lut), Some(74)); // floor(240 * 1000 / 3240)
        assert_eq!(cdf.lut_survival_permille(&[0u64; 4]), Some(0));
        assert_eq!(ColumnCdf256::EMPTY.range_survival_permille(0, 255), None);
    }

    #[test]
    fn test_stratified_block64_ranges_bounds() {
        assert_eq!(stratified_block64_ranges(0).count(), 0);
        let small: Vec<_> = stratified_block64_ranges(500).collect();
        assert_eq!(small, vec![0..500]);

        let large: Vec<_> = stratified_block64_ranges(1_000_000).collect();
        assert_eq!(large.len(), HIST_SAMPLE_BLOCKS);
        let total_rows: usize = large.iter().map(core::ops::Range::len).sum();
        assert_eq!(total_rows, HIST_MAX_SAMPLES);
        assert_eq!(large.first().expect("first").start, 0);
        assert_eq!(large.last().expect("last").end, 1_000_000);
    }

    #[test]
    fn test_roaring_container_estimator_and_shape_priors() {
        // Panic-free on num_seqs == 0 and num_seqs < 4,097 even when byte_len >= 8,192.
        assert_eq!(estimate_roaring_cardinality_from_byte_len(0, 100), 0);
        assert_eq!(estimate_roaring_cardinality_from_byte_len(10_000, 0), 0);
        assert_eq!(
            estimate_roaring_cardinality_from_byte_len(8_200, 4_096),
            4_096
        );
        assert_eq!(estimate_roaring_cardinality_from_byte_len(10, 1_000), 1);
        assert_eq!(estimate_roaring_cardinality_from_byte_len(108, 1_000), 50);
        assert!(estimate_roaring_cardinality_from_byte_len(8_192, 100_000) >= 4_097);

        // Singleton-only vault (num_seqs == num_clusters, multi_member_seq_end == 0).
        let singleton_priors = VaultShapePriors {
            num_seqs: 1_000,
            num_clusters: 1_000,
            multi_member_seq_end: 0,
        };
        let empty_stats = VaultColumnStats::EMPTY;
        assert_eq!(
            VaultColumnStats::estimate_is_centroid_survival_permille(singleton_priors, true),
            1000
        );
        assert_eq!(
            VaultColumnStats::estimate_is_centroid_survival_permille(singleton_priors, false),
            0
        );
        assert_eq!(
            empty_stats.estimate_pct_id_survival_permille(singleton_priors, |p| p < 90),
            0
        );
        assert_eq!(
            empty_stats.estimate_pct_id_survival_permille(singleton_priors, |p| p >= 95),
            1000
        );
        assert_eq!(
            empty_stats.estimate_cluster_size_survival_permille(singleton_priors, |lo, _| lo >= 10),
            0
        );
        assert_eq!(
            empty_stats.estimate_cluster_size_survival_permille(singleton_priors, |lo, hi| lo <= 1
                && hi >= 1),
            1000
        );

        // Sub-permille non-empty population (pfam_a shape: 24,459 centroids out of 61.3M seqs) -> 1 permille, never 0.
        let pfam_priors = VaultShapePriors {
            num_seqs: 61_297_620,
            num_clusters: 24_459,
            multi_member_seq_end: 61_297_000,
        };
        assert_eq!(
            VaultColumnStats::estimate_is_centroid_survival_permille(pfam_priors, true),
            1
        );
        // Empty stats with multi_member_seq_end > 0 safely falls back to ~500 permille without 0/0 division.
        let empty_multi_pm =
            empty_stats.estimate_cluster_size_survival_permille(pfam_priors, |_, hi| hi >= 10);
        assert!(
            (499..=500).contains(&empty_multi_pm),
            "expected ~500 permille fallback, got {empty_multi_pm}"
        );

        // Downscaled u16::MAX cluster_size_cdf (uniref30 shape) preserves >= 1 permille floor on sparse bins,
        // and multi-integer bin 64 (64..=67) matches point predicate cluster_size = 65.
        let mut hist = [0u64; 256];
        hist[2] = 20_000_000;
        hist[64] = 100_000;
        let mut downscaled_stats = VaultColumnStats::EMPTY;
        downscaled_stats.cluster_size_cdf = ColumnCdf256::from_u64_histogram(&hist);
        assert_eq!(downscaled_stats.cluster_size_cdf.sample_count(), u16::MAX);
        assert_eq!(
            downscaled_stats
                .estimate_cluster_size_survival_permille(pfam_priors, |lo, hi| lo <= 5_000
                    && 5_000 <= hi),
            1
        );
        assert!(
            downscaled_stats
                .estimate_cluster_size_survival_permille(pfam_priors, |lo, hi| lo <= 65
                    && 65 <= hi)
                >= 1
        );
    }
}
