//! Shared POSIX USTAR / GNU `LongLink` 512-byte Tar Header Parsing Primitives (`pvault_ingest::tar_header`).

use std::io::Read;

/// Standard POSIX / USTAR 512-byte tar block size.
pub(crate) const TAR_BLOCK_BYTES: usize = 512;

/// Reads a single 512-byte tar block, returning `Ok(false)` on clean EOF at a block boundary
/// and `UnexpectedEof` on partial blocks, retrying transparently on `ErrorKind::Interrupted`.
pub(crate) fn read_tar_block_or_eof<R: Read>(
    reader: &mut R,
    block: &mut [u8; TAR_BLOCK_BYTES],
) -> std::io::Result<bool> {
    let mut read_total = 0usize;
    while read_total < TAR_BLOCK_BYTES {
        match reader.read(&mut block[read_total..]) {
            Ok(0) => {
                if read_total == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Unexpected EOF inside {TAR_BLOCK_BYTES}-byte tar block after {read_total} bytes"
                    ),
                ));
            }
            Ok(n) => read_total += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Aligns a tar payload byte size up to the next `512`-byte block boundary.
#[inline]
pub(crate) fn align_up_tar_block(raw_size: u64) -> anyhow::Result<u64> {
    let rem = raw_size % (TAR_BLOCK_BYTES as u64);
    if rem == 0 {
        Ok(raw_size)
    } else {
        raw_size
            .checked_add((TAR_BLOCK_BYTES as u64) - rem)
            .ok_or_else(|| anyhow::anyhow!("Tar payload size overflow aligning {raw_size}"))
    }
}

/// Parses a POSIX octal tar header field with zero heap allocations.
pub(crate) fn parse_tar_octal(field: &[u8]) -> anyhow::Result<u64> {
    let nul_end = memchr::memchr(0, field).unwrap_or(field.len());
    let mut slice = &field[..nul_end];
    while let Some((&first, rest)) = slice.split_first() {
        if first == b' ' {
            slice = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = slice.split_last() {
        if last == b' ' {
            slice = rest;
        } else {
            break;
        }
    }
    if slice.is_empty() {
        return Ok(0);
    }
    let mut val = 0u64;
    for &b in slice {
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

/// Parses a POSIX octal or GNU base-256 (`0x80` MSB) tar entry size field (`header[124..136]`).
pub(crate) fn parse_tar_size(field: &[u8]) -> anyhow::Result<u64> {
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

/// Extracts the entry path from a 512-byte POSIX/USTAR header block (`name` + optional USTAR `prefix`).
pub(crate) fn parse_ustar_path(header: &[u8; TAR_BLOCK_BYTES]) -> String {
    let name_end = memchr::memchr(0, &header[0..100]).unwrap_or(100);
    let name = String::from_utf8_lossy(&header[0..name_end]);
    let is_ustar = &header[257..262] == b"ustar";
    if is_ustar {
        let prefix_end = memchr::memchr(0, &header[345..500]).unwrap_or(155);
        if prefix_end > 0 {
            let prefix = String::from_utf8_lossy(&header[345..345 + prefix_end]);
            return format!("{prefix}/{name}");
        }
    }
    name.into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tar_header_parses_octal_base256_and_ustar_prefix() {
        assert_eq!(parse_tar_size(b"00000001234\0").unwrap(), 0o1234);
        assert_eq!(parse_tar_size(b"   \0\0\0\0\0\0\0\0\0").unwrap(), 0);
        assert!(parse_tar_size(b"00000000999\0").is_err());

        let mut base256 = [0u8; 12];
        base256[0] = 0x80;
        base256[10] = 0x01;
        base256[11] = 0x00;
        assert_eq!(parse_tar_size(&base256).unwrap(), 256);

        let mut hdr = [0u8; TAR_BLOCK_BYTES];
        hdr[..9].copy_from_slice(b"model.cif");
        hdr[257..262].copy_from_slice(b"ustar");
        hdr[345..354].copy_from_slice(b"proteomes");
        assert_eq!(parse_ustar_path(&hdr), "proteomes/model.cif");
    }
}
