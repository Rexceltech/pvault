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
pub struct ColumnDistributionSummaryDto {
    pub column_name: String,
    pub sample_count: u16,
    pub p5: f32,
    pub p50: f32,
    pub p95: f32,
    /// 16-bin frequency histogram normalized to permille (`0..=1000`).
    pub bins_16_permille: [u16; 16],
}

/// Persisted exact or startup-sampled column selectivity histograms (`CDF`) for a 1D `.pvault` sequence vault
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`, `INV-ZONE-LOW-SELECTIVITY-BYPASS`, `INV-EXACT-INGEST-COLUMN-STATS`).
///
/// Tracks all 16 `SoaBiophysView` sequence columns, the 15 planar multi-member cluster zone
/// min/max columns (`zone_min_cdf` / `zone_max_cdf`), plus `seq_len`, `mw_deca`, `cluster_size`,
/// `pct_id`, and `cov` (`51 * 514 = 26,214 bytes`).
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
}

const _: () = assert!(core::mem::size_of::<VaultColumnStats>() == 26_214);
const _: () = assert!(core::mem::align_of::<VaultColumnStats>() == 2);

impl Default for VaultColumnStats {
    fn default() -> Self {
        Self::EMPTY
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
}
