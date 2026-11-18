//! In-Memory POSIX USTAR `.tar.gz` Archive Builder (`pvault_query::colabfold::multimer::tarball`).

use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use std::io::Write;

/// Named file entry inside an in-memory `ColabFold` `.tar.gz` result bundle.
#[derive(Clone, Debug)]
pub struct TarArchiveEntry<'a> {
    pub filename: &'a str,
    pub payload: &'a [u8],
}

/// Builds an in-memory POSIX USTAR `.tar.gz` archive containing `entries` (`uniref.a3m`, `pair.a3m`,
/// `pdb70.m8`, etc.) using `flate2::write::GzEncoder` with zero disk I/O.
pub fn build_colabfold_tar_gz(entries: &[TarArchiveEntry<'_>]) -> anyhow::Result<Bytes> {
    let mut encoder = GzEncoder::new(Vec::with_capacity(4096), Compression::fast());

    for entry in entries {
        let name_bytes = entry.filename.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() > 99 {
            anyhow::bail!(
                "USTAR filename '{}' out of bounds (1..=99 bytes)",
                entry.filename
            );
        }

        let mut header = [0u8; 512];
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        // Mode: 0000644\0
        header[100..108].copy_from_slice(b"0000644\0");
        // UID & GID: 0000000\0
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        // File size in 11-digit octal + NUL at [124..136]
        let size_octal = format!("{:011o}\0", entry.payload.len());
        header[124..136].copy_from_slice(size_octal.as_bytes());
        // Mtime in 11-digit octal + NUL at [136..148]
        header[136..148].copy_from_slice(b"14712200000\0");
        // Checksum placeholder: 8 spaces at [148..156]
        header[148..156].copy_from_slice(b"        ");
        // Typeflag '0' (regular file)
        header[156] = b'0';
        // USTAR magic "ustar\0" + version "00"
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");

        let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let chk_octal = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(chk_octal.as_bytes());

        encoder.write_all(&header)?;
        encoder.write_all(entry.payload)?;

        let rem = entry.payload.len() % 512;
        if rem != 0 {
            let pad = [0u8; 512];
            encoder.write_all(&pad[..512 - rem])?;
        }
    }

    // End-of-archive marker: two 512-byte zero blocks
    let eof_blocks = [0u8; 1024];
    encoder.write_all(&eof_blocks)?;
    let compressed = encoder.finish()?;
    Ok(Bytes::from(compressed))
}
