//! Unified Binary Serialization & Deserialization Primitives (`pvault_storage::metadata::io`).

use roaring::RoaringBitmap;
use std::io::Write;

#[inline]
pub fn write_u32_io<W: Write>(out: &mut W, val: u32) -> std::io::Result<()> {
    out.write_all(&val.to_le_bytes())
}

#[inline]
pub fn write_u64_io<W: Write>(out: &mut W, val: u64) -> std::io::Result<()> {
    out.write_all(&val.to_le_bytes())
}

#[inline]
pub fn write_pod_slice_io<T: bytemuck::Pod, W: Write>(
    out: &mut W,
    slice: &[T],
) -> anyhow::Result<()> {
    write_u32_io(out, u32::try_from(slice.len())?)?;
    out.write_all(bytemuck::cast_slice(slice))?;
    Ok(())
}

#[inline]
pub fn write_byte_slice_io<W: Write>(out: &mut W, slice: &[u8]) -> anyhow::Result<()> {
    write_u32_io(out, u32::try_from(slice.len())?)?;
    out.write_all(slice)?;
    Ok(())
}

#[inline]
pub fn write_byte_slice_u64_io<W: Write>(out: &mut W, slice: &[u8]) -> std::io::Result<()> {
    write_u64_io(out, slice.len() as u64)?;
    out.write_all(slice)
}

#[inline]
pub fn write_str_io<W: Write>(out: &mut W, s: &str) -> anyhow::Result<()> {
    write_byte_slice_io(out, s.as_bytes())
}

#[inline]
pub fn write_bitmap_io<W: Write>(out: &mut W, bm: &RoaringBitmap) -> anyhow::Result<()> {
    let len = u32::try_from(bm.serialized_size())?;
    write_u32_io(out, len)?;
    bm.serialize_into(out)?;
    Ok(())
}

#[inline]
pub fn read_u32(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<u32> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| anyhow::anyhow!("Cursor overflow reading u32 in MetadataIndex"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u32 in MetadataIndex"))?;
    *cursor = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub fn read_u64(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<u64> {
    let end = cursor
        .checked_add(8)
        .ok_or_else(|| anyhow::anyhow!("Cursor overflow reading u64 in MetadataIndex"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u64 in MetadataIndex"))?;
    *cursor = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
pub fn read_span(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<core::ops::Range<usize>> {
    let len = read_u32(bytes, cursor)? as usize;
    let start = *cursor;
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("Span overflow in MetadataIndex"))?;
    if end > bytes.len() {
        anyhow::bail!("Unexpected EOF reading span in MetadataIndex");
    }
    *cursor = end;
    Ok(start..end)
}

#[inline]
pub fn read_span_u64(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<core::ops::Range<usize>> {
    let len_u64 = read_u64(bytes, cursor)?;
    let len = usize::try_from(len_u64)
        .map_err(|_| anyhow::anyhow!("u64 span length {len_u64} overflows usize"))?;
    let start = *cursor;
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("u64 span overflow in MetadataIndex"))?;
    if end > bytes.len() {
        anyhow::bail!("Unexpected EOF reading u64 span in MetadataIndex");
    }
    *cursor = end;
    Ok(start..end)
}

#[inline]
pub fn read_pod_span<T: bytemuck::Pod>(
    bytes: &[u8],
    cursor: &mut usize,
) -> anyhow::Result<(core::ops::Range<usize>, usize)> {
    let count = read_u32(bytes, cursor)? as usize;
    let byte_len = count
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| anyhow::anyhow!("Pod span byte_len overflow in MetadataIndex"))?;
    let start = *cursor;
    let end = start
        .checked_add(byte_len)
        .ok_or_else(|| anyhow::anyhow!("Pod span end overflow in MetadataIndex"))?;
    if end > bytes.len() {
        anyhow::bail!("Unexpected EOF reading Pod span in MetadataIndex");
    }
    *cursor = end;
    Ok((start..end, count))
}

#[inline]
pub fn read_slice<'a>(bytes: &'a [u8], cursor: &mut usize) -> anyhow::Result<&'a [u8]> {
    let span = read_span(bytes, cursor)?;
    Ok(&bytes[span])
}

#[inline]
pub fn read_pod_raw_slice<'a, T: bytemuck::Pod>(
    bytes: &'a [u8],
    cursor: &mut usize,
) -> anyhow::Result<&'a [u8]> {
    let (span, _) = read_pod_span::<T>(bytes, cursor)?;
    Ok(&bytes[span])
}

#[inline]
pub fn read_pod_vec<T: bytemuck::Pod>(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<Vec<T>> {
    let slice = read_pod_raw_slice::<T>(bytes, cursor)?;
    let count = slice.len() / core::mem::size_of::<T>();
    let mut vec = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut(&mut vec).copy_from_slice(slice);
    Ok(vec)
}

#[inline]
pub fn read_byte_vec(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<Vec<u8>> {
    Ok(read_slice(bytes, cursor)?.to_vec())
}

#[inline]
pub fn read_str(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<String> {
    let slice = read_slice(bytes, cursor)?;
    Ok(std::str::from_utf8(slice)?.to_string())
}

#[inline]
pub fn read_bitmap(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<RoaringBitmap> {
    let slice = read_slice(bytes, cursor)?;
    let mut bm = RoaringBitmap::deserialize_unchecked_from(slice)?;
    bm.remove_run_compression();
    Ok(bm)
}
