//! Archive Streaming, Directory Shard Scanning, and RFC 1952 Gzip Decompression
//! (`pvault_ingest::p3d_ingest::archive_decompress`).

use crate::pdb_ingest::CompressionWrapping;
use flate2::{Crc, Decompress, FlushDecompress, Status};
use pvault_storage::config::PvaultResourceConfig;
use std::cell::RefCell;
use std::collections::HashSet;
use std::fs;
use std::io::BufRead;
use std::path::{Path, PathBuf};

const DECOMPRESS_MIN_CAP_BYTES: usize = 64 * 1024;
const DECOMPRESS_MAX_RETAINED_BYTES: usize = 8 * 1024 * 1024;
const DECOMPRESS_SHRINK_TARGET_BYTES: usize = 1024 * 1024;

const GZIP_FHCRC: u8 = 1 << 1;
const GZIP_FEXTRA: u8 = 1 << 2;
const GZIP_FNAME: u8 = 1 << 3;
const GZIP_FCOMMENT: u8 = 1 << 4;
const GZIP_FRESERVED: u8 = 0b1110_0000;

/// Parses a single RFC 1952 gzip member header starting at `bytes`, returning the byte offset
/// of the raw deflate body relative to `bytes`.
#[inline]
fn skip_gzip_header(bytes: &[u8], name: &str) -> anyhow::Result<usize> {
    if bytes.len() < 10 || bytes[0] != 0x1f || bytes[1] != 0x8b || bytes[2] != 8 {
        anyhow::bail!("Invalid RFC 1952 gzip header in '{name}'");
    }
    let flags = bytes[3];
    if (flags & GZIP_FRESERVED) != 0 {
        anyhow::bail!("Reserved gzip flag bits set in '{name}'");
    }
    let mut pos = 10usize;
    if (flags & GZIP_FEXTRA) != 0 {
        if pos + 2 > bytes.len() {
            anyhow::bail!("Truncated gzip FEXTRA length in '{name}'");
        }
        let xlen = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
        pos += 2 + xlen;
        if pos > bytes.len() {
            anyhow::bail!("Truncated gzip FEXTRA field in '{name}'");
        }
    }
    if (flags & GZIP_FNAME) != 0 {
        let Some(nul) = bytes.get(pos..).and_then(|s| memchr::memchr(0, s)) else {
            anyhow::bail!("Truncated gzip FNAME field in '{name}'");
        };
        pos += nul + 1;
    }
    if (flags & GZIP_FCOMMENT) != 0 {
        let Some(nul) = bytes.get(pos..).and_then(|s| memchr::memchr(0, s)) else {
            anyhow::bail!("Truncated gzip FCOMMENT field in '{name}'");
        };
        pos += nul + 1;
    }
    if (flags & GZIP_FHCRC) != 0 {
        pos += 2;
        if pos > bytes.len() {
            anyhow::bail!("Truncated gzip FHCRC field in '{name}'");
        }
    }
    Ok(pos)
}

thread_local! {
    static DECOMPRESS_SCRATCH: RefCell<(Decompress, Vec<u8>)> =
        RefCell::new((Decompress::new(false), Vec::new()));
}

/// Inflates a single-member or concatenated multi-member gzip `payload` directly into the
/// high-water-mark initialized slice of `buf` via `Decompress::decompress` (`INV-DECOMPRESS-TLS-BOUND-4`),
/// avoiding `Decompress::decompress_vec`'s per-entry `spare_capacity_mut` zero-filling (`memset`)
/// and `BufReader` intermediate copies. Returns the decompressed byte length `out_offset`.
pub(super) fn decompress_gzip_into(
    decomp: &mut Decompress,
    payload: &[u8],
    buf: &mut Vec<u8>,
    name: &str,
) -> anyhow::Result<usize> {
    let target_len = payload
        .len()
        .saturating_mul(8)
        .max(DECOMPRESS_MIN_CAP_BYTES);
    if buf.len() < target_len {
        buf.resize(target_len, 0);
    }

    let mut in_offset = skip_gzip_header(payload, name)?;
    let mut out_offset = 0usize;
    let mut crc = Crc::new();
    decomp.reset(false);

    loop {
        if out_offset == buf.len() {
            let new_len = buf.len().saturating_mul(2).max(DECOMPRESS_MIN_CAP_BYTES);
            buf.resize(new_len, 0);
        }
        let in_before = decomp.total_in();
        let out_before = decomp.total_out();
        let status = decomp
            .decompress(
                &payload[in_offset..],
                &mut buf[out_offset..],
                FlushDecompress::None,
            )
            .map_err(|e| anyhow::anyhow!("Gzip inflate error in '{name}': {e}"))?;
        let consumed = usize::try_from(decomp.total_in() - in_before).unwrap_or(0);
        let produced = usize::try_from(decomp.total_out() - out_before).unwrap_or(0);
        if produced > 0 {
            crc.update(&buf[out_offset..out_offset + produced]);
        }
        in_offset = in_offset.saturating_add(consumed);
        out_offset = out_offset.saturating_add(produced);

        match status {
            Status::StreamEnd => {
                // Consume and verify the 8-byte RFC 1952 trailer (CRC32 + ISIZE)
                if in_offset + 8 > payload.len() {
                    anyhow::bail!("Truncated gzip 8-byte trailer in '{name}'");
                }
                let stored_crc32 =
                    u32::from_le_bytes(payload[in_offset..in_offset + 4].try_into()?);
                let actual_crc32 = crc.sum();
                if stored_crc32 != actual_crc32 {
                    anyhow::bail!(
                        "Gzip trailer CRC32 mismatch in '{name}': stored {stored_crc32:#010x}, actual {actual_crc32:#010x}"
                    );
                }
                let stored_isize =
                    u32::from_le_bytes(payload[in_offset + 4..in_offset + 8].try_into()?);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "RFC 1952 ISIZE is uncompressed member size modulo 2^32"
                )]
                let actual_isize = decomp.total_out() as u32;
                if stored_isize != actual_isize {
                    anyhow::bail!(
                        "Gzip trailer ISIZE mismatch in '{name}': stored {stored_isize}, actual {actual_isize}"
                    );
                }
                in_offset += 8;
                while in_offset < payload.len()
                    && (payload[in_offset] == 0 || payload[in_offset].is_ascii_whitespace())
                {
                    in_offset += 1;
                }
                if in_offset >= payload.len() {
                    return Ok(out_offset);
                }
                // Concatenated multi-member gzip stream: advance past next member header & reset raw deflate + CRC
                let hdr_len = skip_gzip_header(&payload[in_offset..], name)?;
                in_offset += hdr_len;
                crc.reset();
                decomp.reset(false);
            }
            Status::Ok | Status::BufError => {
                if consumed == 0 && produced == 0 {
                    anyhow::bail!("Truncated or corrupted gzip stream in '{name}'");
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct RawArchiveEntry {
    pub(super) name: String,
    pub(super) payload: Vec<u8>,
}

/// Decompresses `entry.payload` when gzip-wrapped using the thread-local high-water-mark
/// `DECOMPRESS_SCRATCH` buffer (`INV-DECOMPRESS-TLS-BOUND-4`) and invokes `parse_fn` on the
/// uncompressed payload slice.
pub(super) fn with_decompressed_entry_bytes<T>(
    entry: &RawArchiveEntry,
    parse_fn: impl FnOnce(&[u8]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    match CompressionWrapping::detect(Some(&entry.name), &entry.payload) {
        CompressionWrapping::Gzip => DECOMPRESS_SCRATCH.with(|cell| -> anyhow::Result<T> {
            let mut scratch = cell.borrow_mut();
            let (decomp, decompressed_buf) = &mut *scratch;
            let decomp_len =
                decompress_gzip_into(decomp, &entry.payload, decompressed_buf, &entry.name)?;
            let res = parse_fn(&decompressed_buf[..decomp_len]);
            if decompressed_buf.capacity() > DECOMPRESS_MAX_RETAINED_BYTES {
                decompressed_buf.clear();
                decompressed_buf.shrink_to(DECOMPRESS_SHRINK_TARGET_BYTES);
            }
            res
        }),
        CompressionWrapping::Uncompressed => parse_fn(&entry.payload),
    }
}

#[inline]
pub(super) fn strip_structure_extensions(name: &str) -> Option<(&str, bool)> {
    let base = name.rsplit('/').next().unwrap_or(name);
    if base.starts_with('.') || base.starts_with("._") {
        return None;
    }
    let without_gz = base
        .strip_suffix(".gz")
        .or_else(|| base.strip_suffix(".GZ"))
        .unwrap_or(base);
    if let Some(stem) = without_gz
        .strip_suffix(".cif")
        .or_else(|| without_gz.strip_suffix(".CIF"))
        .or_else(|| without_gz.strip_suffix(".mmcif"))
        .or_else(|| without_gz.strip_suffix(".MMCIF"))
    {
        return Some((stem, true));
    }
    if let Some(stem) = without_gz
        .strip_suffix(".pdb")
        .or_else(|| without_gz.strip_suffix(".PDB"))
        .or_else(|| without_gz.strip_suffix(".ent"))
        .or_else(|| without_gz.strip_suffix(".ENT"))
    {
        return Some((stem, false));
    }
    if !without_gz.is_empty() && !without_gz.contains('.') {
        return Some((without_gz, false));
    }
    None
}

fn skip_bytes<R: BufRead>(reader: &mut R, mut to_skip: u64) -> std::io::Result<()> {
    while to_skip > 0 {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Unexpected EOF while skipping tar member payload",
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Min with available slice length fits in usize"
        )]
        let step = (to_skip.min(avail.len() as u64)) as usize;
        reader.consume(step);
        to_skip -= step as u64;
    }
    Ok(())
}

pub(super) fn stream_tar_archive<R: BufRead, F>(
    reader: &mut R,
    mut on_batch: F,
) -> anyhow::Result<u64>
where
    F: FnMut(&[RawArchiveEntry]) -> anyhow::Result<()>,
{
    let trigger = PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut batch: Vec<RawArchiveEntry> = Vec::with_capacity(1024);
    let mut batch_bytes: u64 = 0;
    let mut seen_cif_stems: HashSet<String> = HashSet::new();
    let mut next_long_name: Option<String> = None;
    let mut header = [0u8; crate::tar_header::TAR_BLOCK_BYTES];
    let mut deduplicated_pdb_entries = 0u64;

    while crate::tar_header::read_tar_block_or_eof(reader, &mut header)? {
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let entry_size = crate::tar_header::parse_tar_size(&header[124..136])?;
        let aligned_size = crate::tar_header::align_up_tar_block(entry_size)?;
        let typeflag = header[156];

        if typeflag == b'L' {
            // GNU LongLink filename block
            let sz = usize::try_from(entry_size)?;
            let mut name_buf = vec![0u8; sz];
            reader.read_exact(&mut name_buf)?;
            skip_bytes(reader, aligned_size - entry_size)?;
            let end = memchr::memchr(0, &name_buf).unwrap_or(name_buf.len());
            next_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).into_owned());
            continue;
        }

        let name = if let Some(long_name) = next_long_name.take() {
            long_name
        } else {
            crate::tar_header::parse_ustar_path(&header)
        };

        let is_regular_file = matches!(typeflag, 0 | b'0');
        if !is_regular_file || entry_size == 0 {
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let Some((stem, is_cif)) = strip_structure_extensions(&name) else {
            skip_bytes(reader, aligned_size)?;
            continue;
        };

        if is_cif {
            seen_cif_stems.insert(stem.to_owned());
        } else if seen_cif_stems.contains(stem) {
            // Prefer .cif.gz over duplicate .pdb.gz in EBI AlphaFold proteome tarballs
            deduplicated_pdb_entries += 1;
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let payload_len = usize::try_from(entry_size)?;
        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload)?;
        skip_bytes(reader, aligned_size - entry_size)?;

        batch_bytes += payload.len() as u64;
        batch.push(RawArchiveEntry { name, payload });

        if trigger.should_flush(batch_bytes, batch.len()) {
            on_batch(&batch)?;
            batch.clear();
            batch_bytes = 0;
        }
    }

    if !batch.is_empty() {
        on_batch(&batch)?;
    }
    Ok(deduplicated_pdb_entries)
}

/// Deterministic recursive scan summary for a 3D structure directory tree
/// (supporting both flat directories and divided 2-character `wwPDB` / `SCOPe` shard trees).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectoryStructureScan {
    /// Deterministically ordered regular structure file paths after per-directory `.cif`-over-`.pdb` deduplication.
    pub files: Vec<PathBuf>,
    /// Exact sum of regular-file payload sizes (`st_size`) across `files`.
    pub total_bytes: u64,
    /// Number of `.pdb`/`.ent` files skipped because a matching `.cif`/`.mmcif` stem existed in the same directory.
    pub deduplicated_pdb_entries: u64,
    /// Structure files encountered with `st_size == 0` (e.g., evicted stubs or truncated downloads).
    pub zero_byte_files: Vec<PathBuf>,
}

/// Scans `dir` iteratively across nested non-hidden subdirectories without following directory symlinks,
/// deduplicating `.pdb`/`.ent` entries against `.cif`/`.mmcif` stems per parent directory and summing exact
/// regular-file `st_size` bytes.
pub fn scan_directory_structure_files(dir: &Path) -> anyhow::Result<DirectoryStructureScan> {
    let mut scan = DirectoryStructureScan::default();
    let mut dir_stack = vec![dir.to_path_buf()];

    while let Some(current_dir) = dir_stack.pop() {
        let mut regular_files: Vec<(PathBuf, u64)> = Vec::new();
        let mut subdirs: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&current_dir)? {
            let entry = entry?;
            let fname_os = entry.file_name();
            let Some(fname) = fname_os.to_str() else {
                continue;
            };
            if fname.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let ft = entry.file_type()?;
            if !ft.is_symlink() && ft.is_dir() {
                subdirs.push(path);
            } else if (ft.is_file() || (ft.is_symlink() && path.is_file()))
                && strip_structure_extensions(fname).is_some()
            {
                let byte_len = fs::metadata(&path)?.len();
                regular_files.push((path, byte_len));
            }
        }
        subdirs.sort();
        dir_stack.extend(subdirs.into_iter().rev());
        regular_files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut cif_stems: HashSet<String> = HashSet::new();
        for (path, _) in &regular_files {
            if let Some(fname) = path.file_name().and_then(|s| s.to_str())
                && let Some((stem, true)) = strip_structure_extensions(fname)
            {
                cif_stems.insert(stem.to_owned());
            }
        }

        for (path, byte_len) in regular_files {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some((stem, is_cif)) = strip_structure_extensions(fname) else {
                continue;
            };
            if !is_cif && cif_stems.contains(stem) {
                scan.deduplicated_pdb_entries += 1;
                continue;
            }
            if byte_len == 0 {
                scan.zero_byte_files.push(path.clone());
            }
            scan.total_bytes = scan.total_bytes.saturating_add(byte_len);
            scan.files.push(path);
        }
    }

    Ok(scan)
}
