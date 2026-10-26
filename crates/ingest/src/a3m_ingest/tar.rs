//! POSIX USTAR/PAX/GNU `.tar` & `MMseqs2` `.ffindex`/`.ffdata` Streaming Ingest (`pvault_ingest::a3m_ingest::tar`).

use super::{
    MAX_TAR_ENTRY_BYTES, MAX_TAR_METADATA_BYTES, PARALLEL_BLOCK_BATCH, PARALLEL_BYTE_BUDGET,
    PARALLEL_SEQ_BATCH, PendingRawA3mBlock, TAR_BLOCK_BYTES, build_cluster_from_a3m_bytes,
    count_fasta_headers, ends_with_ci, extract_clean_file_stem, flush_a3m_batch,
    open_buffered_stream, parse_colabfold_tsv_stream, strip_nul_and_outer_whitespace,
};
use flate2::read::MultiGzDecoder;
use pvault_storage::stockholm::IngestCluster;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

fn enqueue_tar_a3m_payload<F>(
    decoded_payload: &[u8],
    base_stem: &str,
    pending: &mut Vec<PendingRawA3mBlock>,
    pending_seqs: &mut usize,
    pending_bytes: &mut usize,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    for (sub_idx, slice) in decoded_payload
        .split(|&b| b == b'\0')
        .map(strip_nul_and_outer_whitespace)
        .filter(|s| !s.is_empty())
        .enumerate()
    {
        let approx_seqs = count_fasta_headers(slice);
        if approx_seqs == 0 {
            continue;
        }
        let fam_name = if sub_idx == 0 {
            base_stem.to_string()
        } else {
            format!("{base_stem}_{sub_idx:05}")
        };

        if !pending.is_empty()
            && (pending.len() >= PARALLEL_BLOCK_BATCH
                || *pending_seqs + approx_seqs > PARALLEL_SEQ_BATCH
                || *pending_bytes + slice.len() > PARALLEL_BYTE_BUDGET)
        {
            flush_a3m_batch(pending, on_cluster, cluster_count)?;
            *pending_seqs = 0;
            *pending_bytes = 0;
        }

        *pending_seqs += approx_seqs;
        *pending_bytes += slice.len();
        pending.push(PendingRawA3mBlock {
            family_name: fam_name,
            bytes: slice.to_vec(),
        });
    }
    Ok(())
}

/// Streams a POSIX USTAR / GNU `LongLink` / PAX `.tar` (or decompressed `.tar.gz` / `.tgz`) archive
/// containing `.a3m` or `.a3m.gz` cluster alignments.
pub fn parse_a3m_tar_stream<R: Read, F>(mut reader: R, mut on_cluster: F) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let mut header = [0u8; TAR_BLOCK_BYTES];
    let mut pending: Vec<PendingRawA3mBlock> = Vec::with_capacity(PARALLEL_BLOCK_BATCH);
    let mut pending_seqs = 0usize;
    let mut pending_bytes = 0usize;
    let mut cluster_count = 0usize;
    let mut next_path_override: Option<String> = None;
    let mut next_size_override: Option<u64> = None;
    let mut raw_payload_buf: Vec<u8> = Vec::new();
    let mut decoded_payload_buf: Vec<u8> = Vec::new();

    loop {
        if !read_tar_block_or_eof(&mut reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            let _ = read_tar_block_or_eof(&mut reader, &mut header)?;
            let _ = std::io::copy(&mut reader, &mut std::io::sink());
            break;
        }

        verify_tar_checksum(&header)?;
        let raw_size = next_size_override
            .take()
            .unwrap_or(parse_tar_size(&header[124..136])?);
        let typeflag = header[156];

        if typeflag == b'L' || typeflag == b'x' || typeflag == b'g' {
            read_tar_metadata_override(
                &mut reader,
                typeflag,
                raw_size,
                &mut next_path_override,
                &mut next_size_override,
            )?;
            continue;
        }

        let entry_path = next_path_override
            .take()
            .unwrap_or_else(|| parse_ustar_path(&header));
        let is_regular = typeflag == 0 || typeflag == b'0' || typeflag == b'7';
        let file_name = Path::new(&entry_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let is_apple_double = file_name.starts_with("._");
        let is_tsv_entry = is_regular
            && !is_apple_double
            && (ends_with_ci(file_name, ".tsv") || ends_with_ci(file_name, ".tsv.gz"));
        if is_tsv_entry {
            flush_a3m_batch(&mut pending, &mut on_cluster, &mut cluster_count)?;
            pending_seqs = 0;
            pending_bytes = 0;
            cluster_count += stream_tar_tsv_entry(
                &mut reader,
                raw_size,
                ends_with_ci(file_name, ".gz"),
                &mut on_cluster,
            )?;
            continue;
        }
        let is_a3m_entry = is_regular
            && !is_apple_double
            && (ends_with_ci(file_name, ".a3m") || ends_with_ci(file_name, ".a3m.gz"));

        if !is_a3m_entry {
            skip_tar_payload(&mut reader, raw_size)?;
            continue;
        }

        let entry_len = usize::try_from(raw_size).map_err(|_| {
            anyhow::anyhow!("Tar entry '{entry_path}' size {raw_size} overflows usize")
        })?;
        if entry_len > MAX_TAR_ENTRY_BYTES {
            anyhow::bail!(
                "Tar entry '{entry_path}' size {entry_len} exceeds cap {MAX_TAR_ENTRY_BYTES}"
            );
        }

        read_tar_payload_into(&mut reader, entry_len, &mut raw_payload_buf)?;
        let decoded_payload: &[u8] = if ends_with_ci(file_name, ".gz") {
            let mut dec = MultiGzDecoder::new(Cursor::new(&raw_payload_buf));
            decoded_payload_buf.clear();
            dec.read_to_end(&mut decoded_payload_buf)?;
            &decoded_payload_buf
        } else {
            &raw_payload_buf
        };

        let base_stem = extract_clean_file_stem(Path::new(&entry_path));
        enqueue_tar_a3m_payload(
            decoded_payload,
            &base_stem,
            &mut pending,
            &mut pending_seqs,
            &mut pending_bytes,
            &mut on_cluster,
            &mut cluster_count,
        )?;
    }

    flush_a3m_batch(&mut pending, &mut on_cluster, &mut cluster_count)?;
    Ok(cluster_count)
}

fn stream_tar_tsv_entry<R: Read, F>(
    reader: &mut R,
    raw_size: u64,
    is_gzipped: bool,
    on_cluster: &mut F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let count = {
        let limited = reader.by_ref().take(raw_size);
        if is_gzipped {
            let dec = MultiGzDecoder::new(BufReader::with_capacity(64 * 1024, limited));
            parse_colabfold_tsv_stream(BufReader::with_capacity(256 * 1024, dec), &mut *on_cluster)?
        } else {
            parse_colabfold_tsv_stream(
                BufReader::with_capacity(256 * 1024, limited),
                &mut *on_cluster,
            )?
        }
    };
    let rem_mod = usize::try_from(raw_size % (TAR_BLOCK_BYTES as u64)).unwrap_or(0);
    let pad = (TAR_BLOCK_BYTES - rem_mod) % TAR_BLOCK_BYTES;
    if pad > 0 {
        let mut pad_buf = [0u8; TAR_BLOCK_BYTES];
        reader.read_exact(&mut pad_buf[..pad])?;
    }
    Ok(count)
}

fn read_tar_metadata_override<R: Read>(
    reader: &mut R,
    typeflag: u8,
    raw_size: u64,
    next_path_override: &mut Option<String>,
    next_size_override: &mut Option<u64>,
) -> anyhow::Result<()> {
    let meta_len = usize::try_from(raw_size)
        .map_err(|_| anyhow::anyhow!("Tar metadata header size {raw_size} overflows usize"))?;
    if meta_len > MAX_TAR_METADATA_BYTES {
        anyhow::bail!("Tar metadata header size {meta_len} exceeds cap {MAX_TAR_METADATA_BYTES}");
    }
    let buf = read_tar_payload(reader, meta_len)?;
    if typeflag == b'L' {
        let name_bytes = strip_nul_and_outer_whitespace(&buf);
        *next_path_override = Some(String::from_utf8_lossy(name_bytes).into_owned());
    } else if typeflag == b'x' {
        let (pax_path, pax_size) = parse_pax_overrides(&buf);
        if let Some(p) = pax_path {
            *next_path_override = Some(p);
        }
        if let Some(s) = pax_size {
            *next_size_override = Some(s);
        }
    }
    Ok(())
}

fn read_tar_block_or_eof<R: Read>(
    reader: &mut R,
    block: &mut [u8; TAR_BLOCK_BYTES],
) -> anyhow::Result<bool> {
    let mut read_total = 0usize;
    while read_total < TAR_BLOCK_BYTES {
        let n = reader.read(&mut block[read_total..])?;
        if n == 0 {
            if read_total == 0 {
                return Ok(false);
            }
            anyhow::bail!("Unexpected EOF inside 512-byte tar block after {read_total} bytes");
        }
        read_total += n;
    }
    Ok(true)
}

fn read_tar_payload<R: Read>(reader: &mut R, payload_len: usize) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::new();
    read_tar_payload_into(reader, payload_len, &mut buf)?;
    Ok(buf)
}

fn read_tar_payload_into<R: Read>(
    reader: &mut R,
    payload_len: usize,
    buf: &mut Vec<u8>,
) -> anyhow::Result<()> {
    buf.resize(payload_len, 0);
    reader.read_exact(buf)?;
    let rem = payload_len % TAR_BLOCK_BYTES;
    if rem != 0 {
        let pad_len = TAR_BLOCK_BYTES - rem;
        let mut pad = [0u8; TAR_BLOCK_BYTES];
        reader.read_exact(&mut pad[..pad_len])?;
    }
    Ok(())
}

fn skip_tar_payload<R: Read>(reader: &mut R, raw_size: u64) -> anyhow::Result<()> {
    let rem = raw_size % (TAR_BLOCK_BYTES as u64);
    let padded = if rem == 0 {
        raw_size
    } else {
        raw_size
            .checked_add((TAR_BLOCK_BYTES as u64) - rem)
            .ok_or_else(|| anyhow::anyhow!("Tar payload size overflow during skip"))?
    };
    let mut take = reader.take(padded);
    let copied = std::io::copy(&mut take, &mut std::io::sink())?;
    if copied != padded {
        anyhow::bail!(
            "Unexpected EOF skipping tar entry payload: expected {padded} bytes, got {copied}"
        );
    }
    Ok(())
}

fn verify_tar_checksum(header: &[u8; TAR_BLOCK_BYTES]) -> anyhow::Result<()> {
    let stored = parse_tar_octal(&header[148..156])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (i, &b) in header.iter().enumerate() {
        let byte_val = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += u64::from(byte_val);
        signed_sum += i64::from(byte_val.cast_signed());
    }
    if stored != unsigned_sum && stored.cast_signed() != signed_sum {
        anyhow::bail!(
            "Invalid tar header checksum: stored={stored:#o}, computed={unsigned_sum:#o}"
        );
    }
    Ok(())
}

fn parse_tar_size(field: &[u8]) -> anyhow::Result<u64> {
    if !field.is_empty() && (field[0] & 0x80) != 0 {
        let mut val = 0u64;
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .and_then(|v| v.checked_add(u64::from(b)))
                .ok_or_else(|| anyhow::anyhow!("Binary base-256 tar size overflows u64"))?;
        }
        return Ok(val);
    }
    parse_tar_octal(field)
}

fn parse_tar_octal(field: &[u8]) -> anyhow::Result<u64> {
    let trimmed = field
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .skip_while(|&b| b == b' ')
        .take_while(|&b| b != b' ')
        .collect::<Vec<u8>>();
    if trimmed.is_empty() {
        return Ok(0);
    }
    let mut val = 0u64;
    for &b in &trimmed {
        if !(b'0'..=b'7').contains(&b) {
            anyhow::bail!("Invalid octal digit '{}' in tar header field", b as char);
        }
        val = val
            .checked_mul(8)
            .and_then(|v| v.checked_add(u64::from(b - b'0')))
            .ok_or_else(|| anyhow::anyhow!("Octal tar header field overflows u64"))?;
    }
    Ok(val)
}

fn parse_ustar_path(header: &[u8; TAR_BLOCK_BYTES]) -> String {
    let name_end = header[0..100].iter().position(|&b| b == 0).unwrap_or(100);
    let name = String::from_utf8_lossy(&header[0..name_end]);
    let is_ustar = &header[257..262] == b"ustar";
    if is_ustar {
        let prefix_end = header[345..500].iter().position(|&b| b == 0).unwrap_or(155);
        if prefix_end > 0 {
            let prefix = String::from_utf8_lossy(&header[345..345 + prefix_end]);
            return format!("{prefix}/{name}");
        }
    }
    name.into_owned()
}

fn parse_pax_overrides(buf: &[u8]) -> (Option<String>, Option<u64>) {
    let mut path_out = None;
    let mut size_out = None;
    let Ok(text) = std::str::from_utf8(buf) else {
        return (None, None);
    };
    let mut rem = text;
    while !rem.is_empty() {
        let Some((len_str, _)) = rem.split_once(' ') else {
            break;
        };
        let Ok(rec_len) = len_str.parse::<usize>() else {
            break;
        };
        if rec_len == 0 || rec_len > rem.len() {
            break;
        }
        let record = &rem[..rec_len];
        rem = &rem[rec_len..];
        let Some((_, kv_with_nl)) = record.split_once(' ') else {
            continue;
        };
        let kv = kv_with_nl.strip_suffix('\n').unwrap_or(kv_with_nl);
        if let Some(p) = kv.strip_prefix("path=") {
            path_out = Some(p.to_string());
        } else if let Some(s) = kv.strip_prefix("size=")
            && let Ok(parsed_sz) = s.parse::<u64>()
        {
            size_out = Some(parsed_sz);
        }
    }
    (path_out, size_out)
}

struct FfindexEntry {
    name: String,
    offset: u64,
    length: usize,
}

fn flush_ffindex_batch<F>(
    entries: &mut Vec<FfindexEntry>,
    data_file: &File,
    data_len: u64,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    if entries.is_empty() {
        return Ok(());
    }
    let built: anyhow::Result<Vec<Option<IngestCluster>>> = entries
        .par_drain(..)
        .map_init(Vec::new, |buf, entry| {
            let len_u64 = u64::try_from(entry.length).map_err(|_| {
                anyhow::anyhow!("FFindex entry '{}' length overflows u64", entry.name)
            })?;
            let end = entry.offset.checked_add(len_u64).ok_or_else(|| {
                anyhow::anyhow!(
                    "FFindex entry '{}' offset {} + length {} overflows u64",
                    entry.name,
                    entry.offset,
                    entry.length
                )
            })?;
            if end > data_len {
                anyhow::bail!(
                    "FFindex entry '{}' extent {}..{} exceeds ffdata file length {}",
                    entry.name,
                    entry.offset,
                    end,
                    data_len
                );
            }
            buf.resize(entry.length, 0);
            data_file.read_exact_at(buf, entry.offset)?;
            let clean_name = extract_clean_file_stem(Path::new(&entry.name));
            build_cluster_from_a3m_bytes(buf, &clean_name)
        })
        .collect();

    for cluster in built?.into_iter().flatten() {
        on_cluster(cluster)?;
        *cluster_count += 1;
    }
    Ok(())
}

/// Parses an `MMseqs2` / `HH-suite` `.ffdata` + `.ffindex` alignment database (`uniref30_*_a3m`,
/// `colabfold_envdb_*_a3m`) using lock-free positional `pread64(2)` reads (`FileExt::read_exact_at`)
/// across parallel `rayon` batches.
pub fn parse_mmseqs_ffindex<F>(
    ffdata_path: &Path,
    ffindex_path: &Path,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let data_file = File::open(ffdata_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to open MMseqs2 ffdata file '{}': {e}",
            ffdata_path.display()
        )
    })?;
    let data_len = data_file.metadata()?.len();
    let mut idx_reader = open_buffered_stream(ffindex_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to open MMseqs2 ffindex file '{}': {e}",
            ffindex_path.display()
        )
    })?;

    let mut line = String::new();
    let mut line_no = 0usize;
    let mut pending: Vec<FfindexEntry> = Vec::with_capacity(PARALLEL_BLOCK_BATCH);
    let mut pending_bytes = 0usize;
    let mut cluster_count = 0usize;

    loop {
        line.clear();
        if idx_reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let name = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("Missing name on ffindex line {line_no}"))?;
        let offset_str = parts.next().ok_or_else(|| {
            anyhow::anyhow!("Missing byte offset for '{name}' on ffindex line {line_no}")
        })?;
        let length_str = parts.next().ok_or_else(|| {
            anyhow::anyhow!("Missing byte length for '{name}' on ffindex line {line_no}")
        })?;

        let offset: u64 = offset_str.parse().map_err(|e| {
            anyhow::anyhow!(
                "Invalid byte offset '{offset_str}' for '{name}' on ffindex line {line_no}: {e}"
            )
        })?;
        let length: usize = length_str.parse().map_err(|e| {
            anyhow::anyhow!(
                "Invalid byte length '{length_str}' for '{name}' on ffindex line {line_no}: {e}"
            )
        })?;
        if length > MAX_TAR_ENTRY_BYTES {
            anyhow::bail!(
                "FFindex entry '{name}' on line {line_no} length {length} exceeds cap {MAX_TAR_ENTRY_BYTES}"
            );
        }

        if !pending.is_empty()
            && (pending.len() >= PARALLEL_BLOCK_BATCH
                || pending_bytes + length > PARALLEL_BYTE_BUDGET)
        {
            flush_ffindex_batch(
                &mut pending,
                &data_file,
                data_len,
                &mut on_cluster,
                &mut cluster_count,
            )?;
            pending_bytes = 0;
        }

        pending_bytes += length;
        pending.push(FfindexEntry {
            name: name.to_string(),
            offset,
            length,
        });
    }

    flush_ffindex_batch(
        &mut pending,
        &data_file,
        data_len,
        &mut on_cluster,
        &mut cluster_count,
    )?;
    Ok(cluster_count)
}
