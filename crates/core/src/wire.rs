//! Zero-copy `#[repr(C)]` `bytemuck::Pod` binary wire framing for The Construct & Homolog Workbench.
//!
//! Enables 60 FPS WebSocket & HTTP streaming of clade conservation profiles and virtualized MSA tiles
//! directly into WebGL2 / WASM typed arrays (`Float32Array`, `Uint8Array`, `Uint32Array`) with zero
//! JSON parsing overhead on the hot path.

use crate::types::{
    CentroidCol0, CentroidColSpan0, ClusterId, ConstructDefect, LogoResidueCount, MemberSpan1,
    Percentage, QueryCol0, Residue, RowWindow, SeqId, TaxId,
};

/// Canonical `#[serde(skip_serializing_if = "...")]` predicates shared across all `pvault` DTOs.
pub mod serde_skip {
    /// Returns `true` iff `*v` is `false`.
    #[inline]
    #[must_use]
    pub const fn is_false(v: &bool) -> bool {
        !*v
    }

    /// Returns `true` iff `*v == 0`.
    #[inline]
    #[must_use]
    pub const fn is_zero_u8(v: &u8) -> bool {
        *v == 0
    }

    /// Returns `true` iff `*v == 0`.
    #[inline]
    #[must_use]
    pub const fn is_zero_u16(v: &u16) -> bool {
        *v == 0
    }

    /// Returns `true` iff `*v == 0`.
    #[inline]
    #[must_use]
    pub const fn is_zero_u32(v: &u32) -> bool {
        *v == 0
    }

    /// Returns `true` iff `*v == 0`.
    #[inline]
    #[must_use]
    pub const fn is_zero_usize(v: &usize) -> bool {
        *v == 0
    }
}

/// Rounds `val` up to the next 64-byte cache-line boundary (`None` on `usize` overflow).
#[inline]
#[must_use]
pub const fn align_up_64_checked(val: usize) -> Option<usize> {
    match val.checked_add(63) {
        Some(v) => Some(v & !63),
        None => None,
    }
}

/// Rounds `val` up to the next 64-byte cache-line boundary (`(val + 63) & !63`).
#[inline]
#[must_use]
pub const fn align_up_64(val: usize) -> usize {
    (val + 63) & !63
}

/// Reads an unaligned little-endian `u16` from `bytes` starting at byte offset `offset`.
#[inline]
#[must_use]
pub(crate) fn read_u16_le_at(bytes: &[u8], offset: usize) -> u16 {
    let mut buf = [0u8; 2];
    buf.copy_from_slice(&bytes[offset..offset + 2]);
    u16::from_le_bytes(buf)
}

/// Reads an unaligned little-endian `u32` from `bytes` starting at byte offset `offset`.
#[inline]
#[must_use]
pub(crate) fn read_u32_le_at(bytes: &[u8], offset: usize) -> u32 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(buf)
}

/// Reads an unaligned little-endian `u64` from `bytes` starting at byte offset `offset`.
#[inline]
#[must_use]
pub(crate) fn read_u64_le_at(bytes: &[u8], offset: usize) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buf)
}

/// Reads an unaligned little-endian `f32` from `bytes` starting at byte offset `offset`.
#[inline]
#[must_use]
pub(crate) fn read_f32_le_at(bytes: &[u8], offset: usize) -> f32 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[offset..offset + 4]);
    f32::from_le_bytes(buf)
}

/// Reads an unaligned little-endian `u128` from `bytes` starting at byte offset `offset`.
#[inline]
#[must_use]
pub(crate) fn read_u128_le_at(bytes: &[u8], offset: usize) -> u128 {
    let mut buf = [0u8; 16];
    buf.copy_from_slice(&bytes[offset..offset + 16]);
    u128::from_le_bytes(buf)
}

/// 4-byte magic tag for binary Clade Conservation Profile frames (`"PVCP"`).
pub const WIRE_MAGIC_PROFILE: [u8; 4] = *b"PVCP";

/// 4-byte magic tag for binary Viewport MSA Tile frames (`"PVM2"`).
pub const WIRE_MAGIC_TILE: [u8; 4] = *b"PVM2";

/// 4-byte magic tag for binary 3D Structure coordinate frames (`"PVS1"`).
pub const WIRE_MAGIC_STRUCTURE: [u8; 4] = *b"PVS1";

/// `BinaryStructureHeader::flags` bit indicating the optional `(N, C, O, CB) - CA` milli-Angstrom
/// `i16` offset slab follows the contiguous `[f32; 3]` `CA` coordinate slab (`INV-WIRE-PVS1-3`).
pub const PVS1_FLAG_HAS_BACKBONE: u16 = 0x0001;

/// Milli-Angstrom quantization scale (`1000.0` units per Angstrom -> `0.001 Å` step).
pub const PVS1_COORD_SCALE: f32 = 1000.0;

/// Inverse milli-Angstrom quantization scale (`0.001 Å` per unit).
pub const PVS1_INV_COORD_SCALE: f32 = 0.001;

/// Sentinel value (`i16::MIN = -32768`) encoding an absent/unmodeled bonded atom (`[NaN, NaN, NaN]`)
/// on all three axes of a `PVS1` backbone offset triple.
pub const PVS1_MISSING_ATOM_SENTINEL: i16 = i16::MIN;

/// Maximum finite bonded-atom offset magnitude representable without colliding with
/// [`PVS1_MISSING_ATOM_SENTINEL`] (`32.767 Å`, strictly `> 10x` protein covalent bond lengths).
pub const PVS1_MAX_OFFSET_ANGSTROMS: f32 = 32.767;

/// Hard maximum residue count accepted in a single `PVS1` frame (`65,535` residues, `<= 2.36 MiB`).
pub const PVS1_MAX_RESIDUES: u32 = 65_535;

/// Fixed 16-byte header for a binary `CladeConservationProfile` wire frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryProfileHeader {
    pub magic: [u8; 4],
    pub cluster_id: u32,
    pub matched_seq_count: u32,
    pub total_cluster_seqs: u32,
}

const _: () = assert!(core::mem::size_of::<BinaryProfileHeader>() == 16);

/// Fixed 32-byte per-column conservation & sequence logo record (2 per 64B cache line).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryColumnStat {
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    pub info_content_bits: f32,
    pub top_counts: [u32; 4],
    pub col_idx: u16,
    pub dominant_residue: u8,
    pub pad: u8,
    pub top_residues: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<BinaryColumnStat>() == 36);

/// Fixed 32-byte header for a binary `ViewportMsaTile` wire frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryTileHeader {
    pub magic: [u8; 4],
    pub cluster_id: u32,
    pub total_matched_seqs: u32,
    pub row_offset: u32,
    pub row_limit: u16,
    pub col_start: u16,
    pub col_count: u16,
    pub member_row_count: u16,
    pub pinned_query_len: u16,
    pub violation_count: u16,
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<BinaryTileHeader>() == 32);

/// Fixed 16-byte binary record for a `ConstructViolation` on the wire.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryViolationRecord {
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
    pub centroid_col: u16,
    /// `u16::MAX` when unattributed, else `0-based` `QueryCol0::get()`.
    pub query_pos_or_max: u16,
    pub conserved_residue: u8,
    /// `u8::MAX` when `defect == ConstructDefect::Deleted`, else `actual.as_u8()`.
    pub actual_residue_or_max: u8,
    pub pad: [u8; 2],
}

const _: () = assert!(core::mem::size_of::<BinaryViolationRecord>() == 16);

/// Fixed 20-byte header preceding each member row's `(accession_bytes, a3m_bytes)` in a `PVM2` tile frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryRowHeader {
    pub seq_id: u32,
    /// `u32::MAX` when `tax_id == None`, else `tax_id.get()`.
    pub tax_id_or_max: u32,
    pub seq_len: u16,
    pub accession_len: u16,
    pub a3m_len: u16,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    pub align_start_1based: u16,
    pub align_end_1based: u16,
}

const _: () = assert!(core::mem::size_of::<BinaryRowHeader>() == 20);

/// Fixed 16-byte header for a `PVS1` binary 3D structure coordinate frame (`INV-WIRE-PVS1-3`).
///
/// Layout:
/// - Bytes `0..16`: `BinaryStructureHeader` (`cluster_id` at `4..8`, matching `PVCP` and `PVM2`)
/// - Bytes `16..16 + 12*N`: contiguous little-endian `[f32; 3]` exact `CA` coordinates (`0.0 ULP`)
/// - Optional bytes `16 + 12*N..16 + 36*N` (iff `flags & PVS1_FLAG_HAS_BACKBONE != 0` and `N > 0`):
///   contiguous little-endian `[i16; 12]` milli-Angstrom `(N, C, O, CB) - CA` offsets.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryStructureHeader {
    pub magic: [u8; 4],
    pub cluster_id: u32,
    pub num_residues: u32,
    pub flags: u16,
    pub reserved: u16,
}

const _: () = assert!(core::mem::size_of::<BinaryStructureHeader>() == 16);

/// Closed coordinate input ADT for [`encode_structure_pvs1`], preventing mismatched lengths or
/// divergent `CA` positions between `ca_coords` and `backbone_atoms` by construction.
#[derive(Copy, Clone, Debug)]
pub enum WireStructureCoords<'a> {
    /// Exact `CA`-only trace (`12 B/res`, `flags = 0`).
    CaOnly(&'a [[f32; 3]]),
    /// Full 5-atom backbone `[N, CA, C, O, CB]` (`36 B/res`, `flags = PVS1_FLAG_HAS_BACKBONE` when non-empty).
    Backbone5(&'a [[[f32; 3]; 5]]),
}

/// Owned decoded representation of a `PVS1` binary 3D structure frame (`INV-WIRE-PVS1-3`).
#[derive(Clone, Debug, PartialEq)]
pub struct WireStructureScene {
    pub cluster_id: u32,
    pub ca_coords: Vec<[f32; 3]>,
    pub backbone_atoms: Option<Vec<[[f32; 3]; 5]>>,
}

/// Pure-Rust representation of a column's conservation statistics shared between backend and WASM.
#[derive(Clone, Debug, PartialEq)]
pub struct WireColumnStat {
    pub col_idx: CentroidCol0,
    pub dominant_residue: Residue,
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    pub info_content_bits: f32,
    pub top_residues: [LogoResidueCount; 4],
}

/// Pure-Rust representation of a clade conservation profile shared between backend and WASM.
#[derive(Clone, Debug, PartialEq)]
pub struct WireConservationProfile {
    pub cluster_id: ClusterId,
    pub matched_seq_count: u32,
    pub total_cluster_seqs: u32,
    pub columns: Vec<WireColumnStat>,
}

/// Pure-Rust representation of a construct violation shared between backend and WASM.
#[derive(Clone, Debug, PartialEq)]
pub struct WireConstructViolation {
    pub centroid_col: CentroidCol0,
    pub conserved_residue: Residue,
    pub defect: ConstructDefect,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
}

/// Pure-Rust representation of a decoded viewport row shared between backend and WASM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireViewportRow {
    pub seq_id: SeqId,
    pub accession: String,
    pub tax_id: Option<TaxId>,
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    pub seq_len: u16,
    pub aligned_span: Option<MemberSpan1>,
    pub a3m_slice: Vec<u8>,
}

/// Pure-Rust representation of a virtualized viewport MSA tile shared between backend and WASM.
#[derive(Clone, Debug, PartialEq)]
pub struct WireViewportTile {
    pub cluster_id: ClusterId,
    pub total_matched_seqs: u32,
    pub rows: RowWindow,
    pub cols: CentroidColSpan0,
    pub pinned_query_a3m: Option<Vec<u8>>,
    pub construct_violations: Vec<WireConstructViolation>,
    pub member_rows: Vec<WireViewportRow>,
}

/// Encodes a `WireConservationProfile` into a flat `bytemuck::Pod` binary buffer (`16B + 36B * L_C`).
#[must_use]
pub fn encode_conservation_profile_binary(profile: &WireConservationProfile) -> Vec<u8> {
    let header = BinaryProfileHeader {
        magic: WIRE_MAGIC_PROFILE,
        cluster_id: profile.cluster_id.get(),
        matched_seq_count: profile.matched_seq_count,
        total_cluster_seqs: profile.total_cluster_seqs,
    };
    let mut cols_pod = Vec::with_capacity(profile.columns.len());
    for col in &profile.columns {
        cols_pod.push(BinaryColumnStat {
            occupancy: col.occupancy,
            shannon_entropy_bits: col.shannon_entropy_bits,
            info_content_bits: col.info_content_bits,
            top_counts: [
                col.top_residues[0].count,
                col.top_residues[1].count,
                col.top_residues[2].count,
                col.top_residues[3].count,
            ],
            col_idx: col.col_idx.get(),
            dominant_residue: col.dominant_residue.as_u8(),
            pad: 0,
            top_residues: [
                col.top_residues[0].residue.as_u8(),
                col.top_residues[1].residue.as_u8(),
                col.top_residues[2].residue.as_u8(),
                col.top_residues[3].residue.as_u8(),
            ],
        });
    }

    let col_bytes: &[u8] = bytemuck::cast_slice(&cols_pod);
    let mut out = Vec::with_capacity(16 + col_bytes.len());
    out.extend_from_slice(bytemuck::bytes_of(&header));
    out.extend_from_slice(col_bytes);
    out
}

/// Decodes a `WireConservationProfile` from a binary frame produced by `encode_conservation_profile_binary`.
pub fn decode_conservation_profile_binary(bytes: &[u8]) -> anyhow::Result<WireConservationProfile> {
    let hdr_size = core::mem::size_of::<BinaryProfileHeader>();
    let col_size = core::mem::size_of::<BinaryColumnStat>();
    if bytes.len() < hdr_size || !(bytes.len() - hdr_size).is_multiple_of(col_size) {
        anyhow::bail!(
            "Invalid BinaryProfile frame length {} (header={hdr_size}, col={col_size})",
            bytes.len()
        );
    }
    let header: BinaryProfileHeader = bytemuck::pod_read_unaligned(&bytes[..hdr_size]);
    if header.magic != WIRE_MAGIC_PROFILE {
        anyhow::bail!("Invalid BinaryProfile magic {:?}", header.magic);
    }
    let cluster_id = ClusterId::new(header.cluster_id)
        .ok_or_else(|| anyhow::anyhow!("Invalid ClusterId in BinaryProfileHeader"))?;

    let num_cols = (bytes.len() - hdr_size) / col_size;
    let mut columns = Vec::with_capacity(num_cols);
    for i in 0..num_cols {
        let off = hdr_size + i * col_size;
        let pod: BinaryColumnStat = bytemuck::pod_read_unaligned(&bytes[off..off + col_size]);
        let dominant_residue = Residue::from_u8(pod.dominant_residue)
            .ok_or_else(|| anyhow::anyhow!("Invalid dominant_residue byte"))?;
        let mut top_residues = [LogoResidueCount {
            residue: dominant_residue,
            count: 0,
        }; 4];
        for (slot, entry) in top_residues.iter_mut().enumerate() {
            let res = Residue::from_u8(pod.top_residues[slot])
                .ok_or_else(|| anyhow::anyhow!("Invalid top_residue byte"))?;
            *entry = LogoResidueCount {
                residue: res,
                count: pod.top_counts[slot],
            };
        }
        let col_idx = CentroidCol0::new(pod.col_idx)
            .ok_or_else(|| anyhow::anyhow!("Invalid CentroidCol0 in BinaryColumnStat"))?;
        columns.push(WireColumnStat {
            col_idx,
            dominant_residue,
            occupancy: pod.occupancy,
            shannon_entropy_bits: pod.shannon_entropy_bits,
            info_content_bits: pod.info_content_bits,
            top_residues,
        });
    }

    Ok(WireConservationProfile {
        cluster_id,
        matched_seq_count: header.matched_seq_count,
        total_cluster_seqs: header.total_cluster_seqs,
        columns,
    })
}

/// Encodes a `WireViewportTile` into a single flat binary frame.
#[must_use]
pub fn encode_viewport_tile_binary(tile: &WireViewportTile) -> Vec<u8> {
    let pinned_bytes = tile.pinned_query_a3m.as_deref().unwrap_or(&[]);
    let header = BinaryTileHeader {
        magic: WIRE_MAGIC_TILE,
        cluster_id: tile.cluster_id.get(),
        total_matched_seqs: tile.total_matched_seqs,
        row_offset: tile.rows.offset,
        row_limit: tile.rows.limit.get(),
        col_start: tile.cols.start().get(),
        col_count: tile.cols.len_u16(),
        member_row_count: u16::try_from(tile.member_rows.len()).unwrap_or(u16::MAX),
        pinned_query_len: u16::try_from(pinned_bytes.len()).unwrap_or(u16::MAX),
        violation_count: u16::try_from(tile.construct_violations.len()).unwrap_or(u16::MAX),
        reserved: 0,
    };

    let mut violations_pod = Vec::with_capacity(tile.construct_violations.len());
    for v in &tile.construct_violations {
        let (query_pos_or_max, actual_residue_or_max) = match v.defect {
            ConstructDefect::Substituted { query_pos, actual } => (query_pos.get(), actual.as_u8()),
            ConstructDefect::Deleted { junction_query_pos } => {
                (junction_query_pos.map_or(u16::MAX, QueryCol0::get), u8::MAX)
            }
        };
        violations_pod.push(BinaryViolationRecord {
            shannon_entropy_bits: v.shannon_entropy_bits,
            clade_occupancy: v.clade_occupancy,
            centroid_col: v.centroid_col.get(),
            query_pos_or_max,
            conserved_residue: v.conserved_residue.as_u8(),
            actual_residue_or_max,
            pad: [0; 2],
        });
    }

    let mut out = Vec::with_capacity(
        32 + pinned_bytes.len() + violations_pod.len() * 16 + tile.member_rows.len() * 128,
    );
    out.extend_from_slice(bytemuck::bytes_of(&header));
    out.extend_from_slice(pinned_bytes);
    out.extend_from_slice(bytemuck::cast_slice(&violations_pod));

    for row in &tile.member_rows {
        let acc_bytes = row.accession.as_bytes();
        let (align_start_1based, align_end_1based) = row
            .aligned_span
            .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
        let row_hdr = BinaryRowHeader {
            seq_id: row.seq_id.get(),
            tax_id_or_max: row.tax_id.map_or(u32::MAX, TaxId::get),
            seq_len: row.seq_len,
            accession_len: u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX),
            a3m_len: u16::try_from(row.a3m_slice.len()).unwrap_or(u16::MAX),
            pct_id_to_centroid: row.pct_id_to_centroid.get(),
            cov_to_centroid: row.cov_to_centroid.get(),
            align_start_1based,
            align_end_1based,
        };
        out.extend_from_slice(bytemuck::bytes_of(&row_hdr));
        out.extend_from_slice(acc_bytes);
        out.extend_from_slice(&row.a3m_slice);
    }

    out
}

/// Decodes a `WireViewportTile` from a binary frame produced by `encode_viewport_tile_binary`.
pub fn decode_viewport_tile_binary(bytes: &[u8]) -> anyhow::Result<WireViewportTile> {
    let hdr_size = core::mem::size_of::<BinaryTileHeader>();
    if bytes.len() < hdr_size {
        anyhow::bail!("BinaryTile frame too short (< {hdr_size} bytes)");
    }
    let header: BinaryTileHeader = bytemuck::pod_read_unaligned(&bytes[..hdr_size]);
    if header.magic != WIRE_MAGIC_TILE {
        anyhow::bail!("Invalid BinaryTile magic {:?}", header.magic);
    }
    let cluster_id = ClusterId::new(header.cluster_id)
        .ok_or_else(|| anyhow::anyhow!("Invalid ClusterId in BinaryTileHeader"))?;
    let rows = RowWindow::from_raw(header.row_offset, header.row_limit)
        .ok_or_else(|| anyhow::anyhow!("Invalid RowWindow in BinaryTileHeader"))?;
    let cols = CentroidColSpan0::from_raw(header.col_start, header.col_count)
        .ok_or_else(|| anyhow::anyhow!("Invalid CentroidColSpan0 in BinaryTileHeader"))?;

    let mut cursor = hdr_size;
    let pinned_len = header.pinned_query_len as usize;
    let pinned_query_a3m = if pinned_len > 0 {
        let slice = bytes
            .get(cursor..cursor + pinned_len)
            .ok_or_else(|| anyhow::anyhow!("Truncated pinned_query_a3m in BinaryTile"))?;
        cursor += pinned_len;
        Some(slice.to_vec())
    } else {
        None
    };

    let viol_count = header.violation_count as usize;
    let viol_size = core::mem::size_of::<BinaryViolationRecord>();
    let mut construct_violations = Vec::with_capacity(viol_count);
    for _ in 0..viol_count {
        let v_slice = bytes
            .get(cursor..cursor + viol_size)
            .ok_or_else(|| anyhow::anyhow!("Truncated BinaryViolationRecord"))?;
        cursor += viol_size;
        let pod: BinaryViolationRecord = bytemuck::pod_read_unaligned(v_slice);
        let conserved_residue = Residue::from_u8(pod.conserved_residue)
            .ok_or_else(|| anyhow::anyhow!("Invalid conserved_residue in violation"))?;
        let centroid_col = CentroidCol0::new(pod.centroid_col)
            .ok_or_else(|| anyhow::anyhow!("Invalid centroid_col in violation"))?;
        let defect = if pod.actual_residue_or_max == u8::MAX || pod.query_pos_or_max == u16::MAX {
            ConstructDefect::Deleted {
                junction_query_pos: QueryCol0::new(pod.query_pos_or_max),
            }
        } else {
            let actual = Residue::from_u8(pod.actual_residue_or_max)
                .ok_or_else(|| anyhow::anyhow!("Invalid actual_residue in violation"))?;
            let query_pos = QueryCol0::new(pod.query_pos_or_max)
                .ok_or_else(|| anyhow::anyhow!("Invalid query_pos in Substituted violation"))?;
            ConstructDefect::Substituted { query_pos, actual }
        };
        construct_violations.push(WireConstructViolation {
            centroid_col,
            conserved_residue,
            defect,
            shannon_entropy_bits: pod.shannon_entropy_bits,
            clade_occupancy: pod.clade_occupancy,
        });
    }

    let member_rows = decode_binary_member_rows(bytes, &mut cursor, header.member_row_count)?;
    Ok(WireViewportTile {
        cluster_id,
        total_matched_seqs: header.total_matched_seqs,
        rows,
        cols,
        pinned_query_a3m,
        construct_violations,
        member_rows,
    })
}

fn decode_binary_member_rows(
    bytes: &[u8],
    cursor: &mut usize,
    row_count: u16,
) -> anyhow::Result<Vec<WireViewportRow>> {
    let row_hdr_size = core::mem::size_of::<BinaryRowHeader>();
    let mut rows = Vec::with_capacity(row_count as usize);
    for _ in 0..row_count {
        let hdr_slice = bytes
            .get(*cursor..*cursor + row_hdr_size)
            .ok_or_else(|| anyhow::anyhow!("Truncated BinaryRowHeader"))?;
        *cursor += row_hdr_size;
        let hdr: BinaryRowHeader = bytemuck::pod_read_unaligned(hdr_slice);
        let seq_id =
            SeqId::new(hdr.seq_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId in row"))?;
        let tax_id = if hdr.tax_id_or_max == u32::MAX {
            None
        } else {
            TaxId::new(hdr.tax_id_or_max)
        };
        let acc_len = hdr.accession_len as usize;
        let a3m_len = hdr.a3m_len as usize;
        let acc_slice = bytes
            .get(*cursor..*cursor + acc_len)
            .ok_or_else(|| anyhow::anyhow!("Truncated accession in BinaryTile"))?;
        *cursor += acc_len;
        let a3m_slice = bytes
            .get(*cursor..*cursor + a3m_len)
            .ok_or_else(|| anyhow::anyhow!("Truncated a3m_slice in BinaryTile"))?;
        *cursor += a3m_len;

        let accession = std::str::from_utf8(acc_slice)
            .map_err(|_| anyhow::anyhow!("Invalid UTF-8 in accession"))?
            .to_owned();
        let pct_id_to_centroid = Percentage::new(hdr.pct_id_to_centroid)
            .ok_or_else(|| anyhow::anyhow!("Invalid pct_id in BinaryRowHeader"))?;
        let cov_to_centroid = Percentage::new(hdr.cov_to_centroid)
            .ok_or_else(|| anyhow::anyhow!("Invalid cov in BinaryRowHeader"))?;

        rows.push(WireViewportRow {
            seq_id,
            accession,
            tax_id,
            pct_id_to_centroid,
            cov_to_centroid,
            seq_len: hdr.seq_len,
            aligned_span: MemberSpan1::from_raw_1based(
                hdr.align_start_1based,
                hdr.align_end_1based,
            ),
            a3m_slice: a3m_slice.to_vec(),
        });
    }
    Ok(rows)
}

/// Returns `true` iff all three Cartesian coordinates of `p` are finite (neither `NaN` nor `+/-Inf`).
#[inline]
#[must_use]
pub const fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn is_all_nan_xyz(v: [f32; 3]) -> bool {
    v[0].is_nan() && v[1].is_nan() && v[2].is_nan()
}

fn quantize_bonded_offset_xyz(
    atom: [f32; 3],
    ca: [f32; 3],
    res_idx: usize,
    atom_label: &str,
) -> anyhow::Result<[i16; 3]> {
    if is_all_nan_xyz(atom) {
        return Ok([PVS1_MISSING_ATOM_SENTINEL; 3]);
    }
    if !is_finite_xyz(atom) {
        anyhow::bail!(
            "PVS1 residue {res_idx} atom {atom_label} has partial NaN or non-finite coordinate {atom:?}"
        );
    }
    let mut out = [0i16; 3];
    for axis in 0..3 {
        let delta = atom[axis] - ca[axis];
        if !delta.is_finite() || delta.abs() > PVS1_MAX_OFFSET_ANGSTROMS {
            anyhow::bail!(
                "PVS1 residue {res_idx} atom {atom_label} axis {axis} offset {delta} exceeds +/-{PVS1_MAX_OFFSET_ANGSTROMS} A"
            );
        }
        let scaled = (delta * PVS1_COORD_SCALE).round();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "|delta| <= 32.767 ensures scaled.round() is strictly in [-32767.0, 32767.0], never colliding with i16::MIN"
        )]
        let q = (scaled as i16).clamp(-32_767, 32_767);
        out[axis] = q;
    }
    Ok(out)
}

fn dequantize_bonded_offset_xyz(
    q: [i16; 3],
    ca: [f32; 3],
    res_idx: usize,
    atom_label: &str,
) -> anyhow::Result<[f32; 3]> {
    let sentinels = [
        q[0] == PVS1_MISSING_ATOM_SENTINEL,
        q[1] == PVS1_MISSING_ATOM_SENTINEL,
        q[2] == PVS1_MISSING_ATOM_SENTINEL,
    ];
    if sentinels == [true, true, true] {
        return Ok([f32::NAN; 3]);
    }
    if sentinels.iter().any(|&s| s) {
        anyhow::bail!(
            "PVS1 residue {res_idx} atom {atom_label} has corrupt partial i16::MIN sentinel {q:?}"
        );
    }
    Ok([
        ca[0] + f32::from(q[0]) * PVS1_INV_COORD_SCALE,
        ca[1] + f32::from(q[1]) * PVS1_INV_COORD_SCALE,
        ca[2] + f32::from(q[2]) * PVS1_INV_COORD_SCALE,
    ])
}

/// Encodes `CA`-only or 5-atom backbone coordinates into a canonical `PVS1` binary frame
/// (`16 + 12*N` bytes `CA`-only, or `16 + 36*N` bytes with 5-atom backbone).
///
/// When `num_residues == 0`, unconditionally emits the canonical 16-byte frame with `flags = 0`.
pub fn encode_structure_pvs1(
    cluster_id: u32,
    coords: WireStructureCoords<'_>,
) -> anyhow::Result<Vec<u8>> {
    let (n_res, has_backbone) = match coords {
        WireStructureCoords::CaOnly(ca) => (ca.len(), false),
        WireStructureCoords::Backbone5(bb) => (bb.len(), !bb.is_empty()),
    };
    let n_u32 = u32::try_from(n_res).map_err(|_| {
        anyhow::anyhow!("PVS1 residue count {n_res} exceeds {PVS1_MAX_RESIDUES} limit")
    })?;
    if n_u32 > PVS1_MAX_RESIDUES {
        anyhow::bail!("PVS1 residue count {n_u32} exceeds {PVS1_MAX_RESIDUES} limit");
    }

    let hdr = BinaryStructureHeader {
        magic: WIRE_MAGIC_STRUCTURE,
        cluster_id,
        num_residues: n_u32,
        flags: if has_backbone {
            PVS1_FLAG_HAS_BACKBONE
        } else {
            0
        },
        reserved: 0,
    };
    let total_bytes = core::mem::size_of::<BinaryStructureHeader>()
        + n_res * 12
        + if has_backbone { n_res * 24 } else { 0 };
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(bytemuck::bytes_of(&hdr));

    match coords {
        WireStructureCoords::CaOnly(ca_slice) => {
            for (idx, &ca) in ca_slice.iter().enumerate() {
                if !is_finite_xyz(ca) {
                    anyhow::bail!("PVS1 residue {idx} CA coordinate is non-finite: {ca:?}");
                }
                for coord in ca {
                    out.extend_from_slice(&coord.to_le_bytes());
                }
            }
        }
        WireStructureCoords::Backbone5(bb_slice) => {
            for (idx, atoms) in bb_slice.iter().enumerate() {
                let ca = atoms[1];
                if !is_finite_xyz(ca) {
                    anyhow::bail!("PVS1 residue {idx} CA coordinate is non-finite: {ca:?}");
                }
                for coord in ca {
                    out.extend_from_slice(&coord.to_le_bytes());
                }
            }
            for (idx, atoms) in bb_slice.iter().enumerate() {
                let ca = atoms[1];
                for (atom, label) in [
                    (atoms[0], "N"),
                    (atoms[2], "C"),
                    (atoms[3], "O"),
                    (atoms[4], "CB"),
                ] {
                    let q = quantize_bonded_offset_xyz(atom, ca, idx, label)?;
                    for axis_q in q {
                        out.extend_from_slice(&axis_q.to_le_bytes());
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Validates and decodes a `PVS1` binary 3D structure frame, failing closed on bad magic,
/// unknown flags, non-zero reserved bytes, `N == 0 && has_backbone`, truncated/trailing bytes,
/// non-finite `CA` coordinates, or partial `i16::MIN` sentinels.
pub fn decode_structure_pvs1(bytes: &[u8]) -> anyhow::Result<WireStructureScene> {
    let hdr_size = core::mem::size_of::<BinaryStructureHeader>();
    if bytes.len() < hdr_size {
        anyhow::bail!("PVS1 frame too short ({} < {hdr_size} bytes)", bytes.len());
    }
    let hdr: BinaryStructureHeader = bytemuck::pod_read_unaligned(&bytes[..hdr_size]);
    if hdr.magic != WIRE_MAGIC_STRUCTURE {
        anyhow::bail!("Invalid PVS1 magic {:?}", hdr.magic);
    }
    if hdr.reserved != 0 {
        anyhow::bail!("Non-zero reserved field in PVS1 header: {}", hdr.reserved);
    }
    if (hdr.flags & !PVS1_FLAG_HAS_BACKBONE) != 0 {
        anyhow::bail!("Unsupported PVS1 flags: {:#06x}", hdr.flags);
    }
    if hdr.num_residues > PVS1_MAX_RESIDUES {
        anyhow::bail!(
            "PVS1 residue count {} exceeds {PVS1_MAX_RESIDUES} limit",
            hdr.num_residues
        );
    }
    let has_backbone = (hdr.flags & PVS1_FLAG_HAS_BACKBONE) != 0;
    if hdr.num_residues == 0 && has_backbone {
        anyhow::bail!("Invalid PVS1 empty frame with PVS1_FLAG_HAS_BACKBONE set");
    }

    let n = hdr.num_residues as usize;
    let ca_bytes = n * 12;
    let bb_bytes = if has_backbone { n * 24 } else { 0 };
    let expected_len = hdr_size + ca_bytes + bb_bytes;
    if bytes.len() != expected_len {
        anyhow::bail!(
            "Invalid PVS1 frame length {} (expected {expected_len} for N={n}, has_backbone={has_backbone})",
            bytes.len()
        );
    }

    let mut ca_coords = Vec::with_capacity(n);
    let ca_slice = &bytes[hdr_size..hdr_size + ca_bytes];
    for (idx, chunk) in ca_slice.as_chunks::<12>().0.iter().enumerate() {
        let ca = [
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ];
        if !is_finite_xyz(ca) {
            anyhow::bail!("PVS1 residue {idx} CA coordinate is non-finite: {ca:?}");
        }
        ca_coords.push(ca);
    }

    let backbone_atoms = if has_backbone {
        let bb_slice = &bytes[hdr_size + ca_bytes..expected_len];
        let mut out_bb = Vec::with_capacity(n);
        for (idx, chunk) in bb_slice.as_chunks::<24>().0.iter().enumerate() {
            let ca = ca_coords[idx];
            let read_triple = |off: usize| -> [i16; 3] {
                [
                    i16::from_le_bytes([chunk[off], chunk[off + 1]]),
                    i16::from_le_bytes([chunk[off + 2], chunk[off + 3]]),
                    i16::from_le_bytes([chunk[off + 4], chunk[off + 5]]),
                ]
            };
            let n_atom = dequantize_bonded_offset_xyz(read_triple(0), ca, idx, "N")?;
            let c_atom = dequantize_bonded_offset_xyz(read_triple(6), ca, idx, "C")?;
            let o_atom = dequantize_bonded_offset_xyz(read_triple(12), ca, idx, "O")?;
            let cb_atom = dequantize_bonded_offset_xyz(read_triple(18), ca, idx, "CB")?;
            out_bb.push([n_atom, ca, c_atom, o_atom, cb_atom]);
        }
        Some(out_bb)
    } else {
        None
    };

    Ok(WireStructureScene {
        cluster_id: hdr.cluster_id,
        ca_coords,
        backbone_atoms,
    })
}

/// Atomically updates `BinaryStructureHeader::cluster_id` (bytes `4..8`) inside an existing
/// validated `PVS1` byte buffer without re-quantizing coordinates (`INV-WIRE-PVS1-3`).
pub fn patch_pvs1_cluster_id(bytes: &mut [u8], cluster_id: u32) -> anyhow::Result<()> {
    let hdr_size = core::mem::size_of::<BinaryStructureHeader>();
    if bytes.len() < hdr_size || bytes[..4] != WIRE_MAGIC_STRUCTURE {
        anyhow::bail!("Cannot patch cluster_id on non-PVS1 buffer");
    }
    bytes[4..8].copy_from_slice(&cluster_id.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_helix_backbone(n: usize, offset_xyz: [f32; 3]) -> Vec<[[f32; 3]; 5]> {
        (0..n)
            .map(|i| {
                let fi = i as f32;
                let ang = fi * 1.745_329_3_f32;
                let ca = [
                    offset_xyz[0] + 2.3 * ang.cos(),
                    offset_xyz[1] + 2.3 * ang.sin(),
                    offset_xyz[2] + 1.5 * fi,
                ];
                let n_atom = [ca[0] - 0.851, ca[1] - 1.123, ca[2] - 0.427];
                let c_atom = [ca[0] + 0.914, ca[1] + 1.082, ca[2] + 0.553];
                let o_atom = [ca[0] + 1.452, ca[1] + 1.718, ca[2] + 1.184];
                let cb_atom = if i % 7 == 0 {
                    ca // Glycine CB == CA convention
                } else if i % 7 == 1 {
                    [f32::NAN; 3] // Explicit absent-CB sentinel
                } else {
                    [ca[0] + 0.324, ca[1] - 1.241, ca[2] + 0.812]
                };
                [n_atom, ca, c_atom, o_atom, cb_atom]
            })
            .collect()
    }

    #[test]
    fn test_pvs1_roundtrip_backbone5_precision_glycine_and_nan_sentinel() {
        let bb = sample_helix_backbone(400, [5000.0, -4500.0, 1234.5]);
        let bytes = encode_structure_pvs1(42, WireStructureCoords::Backbone5(&bb))
            .expect("encode PVS1 backbone5");
        assert_eq!(bytes.len(), 16 + 36 * 400);
        assert_eq!(&bytes[0..4], b"PVS1");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            42
        );

        let decoded = decode_structure_pvs1(&bytes).expect("decode PVS1 backbone5");
        assert_eq!(decoded.cluster_id, 42);
        assert_eq!(decoded.ca_coords.len(), 400);
        let dec_bb = decoded.backbone_atoms.expect("backbone_atoms present");
        assert_eq!(dec_bb.len(), 400);

        let mut max_bonded_err = 0.0_f32;
        for (i, (orig, dec)) in bb.iter().zip(dec_bb.iter()).enumerate() {
            // Exact 0.0 ULP on CA
            for axis in 0..3 {
                assert_eq!(
                    decoded.ca_coords[i][axis].to_bits(),
                    orig[1][axis].to_bits(),
                    "CA must be 0.0 ULP exact at residue {i} axis {axis}"
                );
                assert_eq!(dec[1][axis].to_bits(), orig[1][axis].to_bits());
            }
            // Glycine CB == CA -> exact 0.0 ULP
            if i % 7 == 0 {
                for axis in 0..3 {
                    assert_eq!(dec[4][axis].to_bits(), orig[1][axis].to_bits());
                }
            } else if i % 7 == 1 {
                // Missing CB sentinel -> exact NaN on all 3 axes
                assert!(dec[4].iter().all(|v| v.is_nan()));
            }
            for atom_slot in [0usize, 2, 3, 4] {
                if atom_slot == 4 && i % 7 == 1 {
                    continue;
                }
                for axis in 0..3 {
                    let err = (dec[atom_slot][axis] - orig[atom_slot][axis]).abs();
                    max_bonded_err = max_bonded_err.max(err);
                }
            }
        }
        assert!(
            max_bonded_err <= 0.001,
            "Expected <= 0.001 A max bonded atom error, got {max_bonded_err}"
        );
    }

    #[test]
    fn test_pvs1_roundtrip_ca_only_empty_and_patch_cluster_id() {
        let ca = vec![[1.25_f32, -2.5, 3.75], [4.0, 5.125, -6.5]];
        let mut bytes =
            encode_structure_pvs1(7, WireStructureCoords::CaOnly(&ca)).expect("encode CA-only");
        assert_eq!(bytes.len(), 16 + 12 * 2);
        patch_pvs1_cluster_id(&mut bytes, 99).expect("patch cluster_id");
        let dec = decode_structure_pvs1(&bytes).expect("decode CA-only");
        assert_eq!(dec.cluster_id, 99);
        assert_eq!(dec.ca_coords, ca);
        assert!(dec.backbone_atoms.is_none());

        // N == 0 canonical 16-byte frame for both CaOnly(&[]) and Backbone5(&[])
        let empty_ca = encode_structure_pvs1(11, WireStructureCoords::CaOnly(&[])).expect("empty");
        let empty_bb =
            encode_structure_pvs1(11, WireStructureCoords::Backbone5(&[])).expect("empty bb");
        assert_eq!(empty_ca.len(), 16);
        assert_eq!(empty_ca, empty_bb);
        let dec_empty = decode_structure_pvs1(&empty_ca).expect("decode empty");
        assert_eq!(dec_empty.cluster_id, 11);
        assert!(dec_empty.ca_coords.is_empty());
        assert!(dec_empty.backbone_atoms.is_none());
    }

    #[test]
    fn test_pvs1_fail_closed_validation() {
        // 1. N == 0 with PVS1_FLAG_HAS_BACKBONE set
        let mut empty_bad_flag =
            encode_structure_pvs1(0, WireStructureCoords::CaOnly(&[])).expect("empty");
        empty_bad_flag[12..14].copy_from_slice(&PVS1_FLAG_HAS_BACKBONE.to_le_bytes());
        assert!(decode_structure_pvs1(&empty_bad_flag).is_err());

        // 2. Unknown flag bits & non-zero reserved
        let valid = encode_structure_pvs1(1, WireStructureCoords::CaOnly(&[[0.0, 0.0, 0.0]]))
            .expect("valid");
        let mut bad_flags = valid.clone();
        bad_flags[12..14].copy_from_slice(&0x0002u16.to_le_bytes());
        assert!(decode_structure_pvs1(&bad_flags).is_err());

        let mut bad_reserved = valid.clone();
        bad_reserved[14..16].copy_from_slice(&1u16.to_le_bytes());
        assert!(decode_structure_pvs1(&bad_reserved).is_err());

        // 3. Bad magic, truncated, trailing bytes
        let mut bad_magic = valid.clone();
        bad_magic[0..4].copy_from_slice(b"PVS0");
        assert!(decode_structure_pvs1(&bad_magic).is_err());
        assert!(decode_structure_pvs1(&valid[..valid.len() - 1]).is_err());
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(decode_structure_pvs1(&trailing).is_err());

        // 4. Non-finite CA on encode & decode
        assert!(
            encode_structure_pvs1(0, WireStructureCoords::CaOnly(&[[f32::NAN, 0.0, 0.0]])).is_err()
        );
        let mut nan_ca = valid;
        nan_ca[16..20].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(decode_structure_pvs1(&nan_ca).is_err());

        // 5. Partial NaN or out-of-range bonded offset on encode
        let partial_nan_bb = [[
            [f32::NAN, 1.0, 2.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, 0.5, 0.0],
            [0.0, 0.0, 0.0],
        ]];
        assert!(encode_structure_pvs1(0, WireStructureCoords::Backbone5(&partial_nan_bb)).is_err());

        let oob_bb = [[
            [40.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, 0.5, 0.0],
            [0.0, 0.0, 0.0],
        ]];
        assert!(encode_structure_pvs1(0, WireStructureCoords::Backbone5(&oob_bb)).is_err());

        // 6. Partial i16::MIN sentinel on decode
        let good_bb = sample_helix_backbone(1, [0.0, 0.0, 0.0]);
        let mut partial_sentinel =
            encode_structure_pvs1(0, WireStructureCoords::Backbone5(&good_bb)).expect("good bb");
        // Corrupt first axis of N offset (at 16 + 12 = 28) to i16::MIN while leaving y/z non-sentinel
        partial_sentinel[28..30].copy_from_slice(&i16::MIN.to_le_bytes());
        assert!(decode_structure_pvs1(&partial_sentinel).is_err());

        // 7. Residue count exceeding PVS1_MAX_RESIDUES
        let mut over_cap = encode_structure_pvs1(0, WireStructureCoords::CaOnly(&[])).expect("e");
        over_cap[8..12].copy_from_slice(&(PVS1_MAX_RESIDUES + 1).to_le_bytes());
        assert!(decode_structure_pvs1(&over_cap).is_err());
    }

    #[test]
    fn shared_wire_primitives_align_serde_skip_and_finite_xyz() {
        assert_eq!(align_up_64(0), 0);
        assert_eq!(align_up_64(1), 64);
        assert_eq!(align_up_64(64), 64);
        assert_eq!(align_up_64(65), 128);
        assert_eq!(align_up_64_checked(0), Some(0));
        assert_eq!(align_up_64_checked(65), Some(128));
        assert_eq!(align_up_64_checked(usize::MAX - 62), None);
        assert_eq!(align_up_64_checked(usize::MAX), None);

        assert!(is_finite_xyz([1.0, -2.5, 0.0]));
        assert!(!is_finite_xyz([f32::NAN, 0.0, 0.0]));
        assert!(!is_finite_xyz([0.0, f32::INFINITY, 0.0]));
        assert!(!is_finite_xyz([0.0, 0.0, f32::NEG_INFINITY]));

        assert!(serde_skip::is_false(&false));
        assert!(!serde_skip::is_false(&true));
        assert!(serde_skip::is_zero_u8(&0));
        assert!(!serde_skip::is_zero_u8(&1));
        assert!(serde_skip::is_zero_u16(&0));
        assert!(!serde_skip::is_zero_u16(&1));
        assert!(serde_skip::is_zero_u32(&0));
        assert!(!serde_skip::is_zero_u32(&1));
        assert!(serde_skip::is_zero_usize(&0));
        assert!(!serde_skip::is_zero_usize(&1));
    }
}
