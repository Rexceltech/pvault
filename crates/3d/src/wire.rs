//! Zero-copy `#[repr(C)]` `bytemuck::Pod` binary wire framing for The Construct & Homolog Workbench.
//!
//! Enables 60 FPS WebSocket & HTTP streaming of clade conservation profiles and virtualized MSA tiles
//! directly into WebGL2 / WASM typed arrays (`Float32Array`, `Uint8Array`, `Uint32Array`) with zero
//! JSON parsing overhead on the hot path.

use pvault_core::types::{
    CentroidCol0, CentroidColSpan0, ClusterId, ConstructDefect, LogoResidueCount, MemberSpan1,
    Percentage, QueryCol0, Residue, RowWindow, SeqId, TaxId,
};

/// 4-byte magic tag for binary Clade Conservation Profile frames (`"PVCP"`).
pub const WIRE_MAGIC_PROFILE: [u8; 4] = *b"PVCP";

/// 4-byte magic tag for binary Viewport MSA Tile frames (`"PVM2"`).
pub const WIRE_MAGIC_TILE: [u8; 4] = *b"PVM2";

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
