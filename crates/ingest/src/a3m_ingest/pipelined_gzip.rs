//! Bounded-memory pipelined gzip inflate stream (`pvault_ingest::a3m_ingest::pipelined_gzip`).
//!
//! Decouples `flate2::read::MultiGzDecoder` (`zlib-rs` SIMD inflate) onto a dedicated
//! background producer thread using a deadlock-free strict token-bucket recycling protocol:
//! - At most `PIPELINED_GZIP_MAX_BUFFERS` (`6`) × `PIPELINED_GZIP_CHUNK_BYTES` (`4 MiB`) = `24 MiB`
//!   of uncompressed chunk memory can exist simultaneously across producer, queues, and consumer.
//! - Clean completion is framed via an explicit [`InflateChunkMsg::Eof`] sentinel so an unexpected
//!   producer panic fails closed with `std::io::Error` rather than silently truncating the stream.
//! - `Drop` drops channel endpoints before joining the producer thread, guaranteeing zero leaked
//!   threads and zero deadlocks on early consumer drop.

use flate2::read::MultiGzDecoder;
use std::io::{BufRead, Read};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

/// Uncompressed chunk size (`4 MiB`) produced by the background inflate thread.
pub const PIPELINED_GZIP_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Hard token-bucket ceiling on total live uncompressed buffers (`6 * 4 MiB = 24 MiB`).
pub const PIPELINED_GZIP_MAX_BUFFERS: usize = 6;

enum InflateChunkMsg {
    Data(Vec<u8>),
    Eof,
    Error(std::io::Error),
}

/// Pipelined background `zlib-rs` gzip reader implementing [`Read`] and [`BufRead`].
pub struct PipelinedGzipReader {
    data_rx: Option<Receiver<InflateChunkMsg>>,
    free_tx: Option<SyncSender<Vec<u8>>>,
    producer_handle: Option<JoinHandle<()>>,
    cur_chunk: Vec<u8>,
    pos: usize,
    eof: bool,
}

/// Wraps any `R: Read + Send + 'static` compressed gzip stream in a bounded-memory
/// [`PipelinedGzipReader`] backed by a dedicated `MultiGzDecoder` (`zlib-rs`) producer thread.
#[must_use]
pub fn open_pipelined_gzip_reader<R: Read + Send + 'static>(reader: R) -> PipelinedGzipReader {
    PipelinedGzipReader::new(reader)
}

impl PipelinedGzipReader {
    /// Spawns a dedicated background `MultiGzDecoder` inflate thread bounded strictly to
    /// `PIPELINED_GZIP_MAX_BUFFERS * PIPELINED_GZIP_CHUNK_BYTES` (`24 MiB`) of live chunks.
    #[must_use]
    pub fn new<R: Read + Send + 'static>(reader: R) -> Self {
        Self::with_chunk_bytes(reader, PIPELINED_GZIP_CHUNK_BYTES)
    }

    fn with_chunk_bytes<R: Read + Send + 'static>(reader: R, chunk_bytes: usize) -> Self {
        let chunk_bytes = chunk_bytes.max(1);
        // `data` holds up to `MAX_BUFFERS` data chunks plus 1 sentinel (`Eof` / `Error`).
        let (data_tx, data_rx) = sync_channel::<InflateChunkMsg>(PIPELINED_GZIP_MAX_BUFFERS + 1);
        // `free` capacity matches total token count so consumer `try_send` never blocks or overflows.
        let (free_tx, free_rx) = sync_channel::<Vec<u8>>(PIPELINED_GZIP_MAX_BUFFERS);

        let producer_handle = std::thread::spawn(move || {
            run_inflate_producer(reader, chunk_bytes, &data_tx, &free_rx);
        });

        Self {
            data_rx: Some(data_rx),
            free_tx: Some(free_tx),
            producer_handle: Some(producer_handle),
            cur_chunk: Vec::new(),
            pos: 0,
            eof: false,
        }
    }

    fn recycle_current_chunk(&mut self) {
        if self.cur_chunk.capacity() > 0 {
            let mut recycled = std::mem::take(&mut self.cur_chunk);
            recycled.clear();
            if let Some(ref tx) = self.free_tx {
                let _ = tx.try_send(recycled);
            }
        } else {
            self.cur_chunk.clear();
        }
        self.pos = 0;
    }

    fn handle_unexpected_disconnect(&mut self) -> std::io::Error {
        self.eof = true;
        let _ = self.data_rx.take();
        let _ = self.free_tx.take();
        let panicked = self
            .producer_handle
            .take()
            .is_some_and(|handle| handle.join().is_err());
        if panicked {
            std::io::Error::other("pipelined gzip inflate producer thread panicked")
        } else {
            std::io::Error::other("pipelined gzip inflate producer exited without EOF")
        }
    }
}

fn run_inflate_producer<R: Read>(
    reader: R,
    chunk_bytes: usize,
    data_tx: &SyncSender<InflateChunkMsg>,
    free_rx: &Receiver<Vec<u8>>,
) {
    let mut decoder = MultiGzDecoder::new(reader);
    let mut allocated_buffers = 0usize;

    loop {
        let mut buf = if let Ok(recycled) = free_rx.try_recv() {
            recycled
        } else if allocated_buffers < PIPELINED_GZIP_MAX_BUFFERS {
            allocated_buffers += 1;
            Vec::with_capacity(chunk_bytes)
        } else {
            let Ok(recycled) = free_rx.recv() else {
                return;
            };
            recycled
        };

        buf.resize(chunk_bytes, 0);
        let mut filled = 0usize;
        let mut hit_eof = false;
        let mut read_err: Option<std::io::Error> = None;

        while filled < chunk_bytes {
            match decoder.read(&mut buf[filled..]) {
                Ok(0) => {
                    hit_eof = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    read_err = Some(e);
                    break;
                }
            }
        }

        if filled > 0 {
            buf.truncate(filled);
            if data_tx.send(InflateChunkMsg::Data(buf)).is_err() {
                return;
            }
        }

        if let Some(err) = read_err {
            let _ = data_tx.send(InflateChunkMsg::Error(err));
            return;
        }
        if hit_eof {
            let _ = data_tx.send(InflateChunkMsg::Eof);
            return;
        }
    }
}

impl Drop for PipelinedGzipReader {
    fn drop(&mut self) {
        let _ = self.data_rx.take();
        let _ = self.free_tx.take();
        if let Some(handle) = self.producer_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Read for PipelinedGzipReader {
    #[inline]
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let avail = self.fill_buf()?;
        if avail.is_empty() {
            return Ok(0);
        }
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for PipelinedGzipReader {
    #[inline]
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        while self.pos >= self.cur_chunk.len() && !self.eof {
            self.recycle_current_chunk();
            let Some(ref rx) = self.data_rx else {
                self.eof = true;
                break;
            };
            match rx.recv() {
                Ok(InflateChunkMsg::Data(chunk)) => {
                    self.cur_chunk = chunk;
                }
                Ok(InflateChunkMsg::Eof) => {
                    self.eof = true;
                    break;
                }
                Ok(InflateChunkMsg::Error(err)) => {
                    self.eof = true;
                    return Err(err);
                }
                Err(_) => {
                    return Err(self.handle_unexpected_disconnect());
                }
            }
        }
        Ok(&self.cur_chunk[self.pos..])
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.cur_chunk.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::{Cursor, Write};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn gzip_bytes(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(data).expect("write gz");
        enc.finish().expect("finish gz")
    }

    #[test]
    fn pipelined_gzip_matches_sync_multi_member_stream_across_many_chunks() -> std::io::Result<()> {
        let part_a: Vec<u8> = (0..180_000usize)
            .map(|i| b'A' + u8::try_from(i % 26).expect("fits u8"))
            .collect();
        let part_b: Vec<u8> = (0..140_000usize)
            .map(|i| b'a' + u8::try_from(i % 26).expect("fits u8"))
            .collect();
        let mut concat_gz = gzip_bytes(&part_a);
        concat_gz.extend_from_slice(&gzip_bytes(&part_b));

        let mut expected = Vec::new();
        MultiGzDecoder::new(Cursor::new(&concat_gz)).read_to_end(&mut expected)?;

        let mut reader = PipelinedGzipReader::with_chunk_bytes(Cursor::new(concat_gz), 16 * 1024);
        let mut actual = Vec::new();
        reader.read_to_end(&mut actual)?;

        assert_eq!(actual.len(), part_a.len() + part_b.len());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn pipelined_gzip_propagates_corrupt_and_truncated_stream_errors() {
        let payload = vec![b'K'; 64 * 1024];
        let mut gz = gzip_bytes(&payload);
        // Truncate inside the deflate payload / trailer to trigger a gzip error.
        gz.truncate(gz.len() / 2);

        let mut reader = PipelinedGzipReader::with_chunk_bytes(Cursor::new(gz), 4 * 1024);
        let mut out = Vec::new();
        let res = reader.read_to_end(&mut out);
        assert!(res.is_err(), "truncated gzip must return Err");
    }

    #[test]
    fn pipelined_gzip_fails_closed_on_panicking_producer_without_silent_truncation() {
        struct PanickingReader {
            prefix: Vec<u8>,
            sent: bool,
        }
        impl Read for PanickingReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.sent {
                    self.sent = true;
                    let n = self.prefix.len().min(buf.len());
                    buf[..n].copy_from_slice(&self.prefix[..n]);
                    return Ok(n);
                }
                panic!("simulated producer read panic");
            }
        }

        let payload = vec![b'M'; 32 * 1024];
        let gz = gzip_bytes(&payload);
        let half = gz.len() / 2;
        let reader = PanickingReader {
            prefix: gz[..half].to_vec(),
            sent: false,
        };
        let mut pipe = PipelinedGzipReader::with_chunk_bytes(reader, 4 * 1024);
        let mut out = Vec::new();
        let err = pipe
            .read_to_end(&mut out)
            .expect_err("panicking producer must fail closed, not return clean EOF");
        assert!(
            err.to_string().contains("panicked"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn pipelined_gzip_early_drop_unblocks_and_joins_producer_cleanly() -> std::io::Result<()> {
        struct DropTrackerReader {
            inner: Cursor<Vec<u8>>,
            dropped: Arc<AtomicBool>,
        }
        impl Read for DropTrackerReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.inner.read(buf)
            }
        }
        impl Drop for DropTrackerReader {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }

        let payload: Vec<u8> = (0..512_000usize)
            .map(|i| b'A' + u8::try_from(i % 20).expect("fits u8"))
            .collect();
        let gz = gzip_bytes(&payload);
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pipe = PipelinedGzipReader::with_chunk_bytes(
            DropTrackerReader {
                inner: Cursor::new(gz),
                dropped: Arc::clone(&dropped),
            },
            4 * 1024,
        );
        let mut head = [0u8; 128];
        pipe.read_exact(&mut head)?;
        assert_eq!(&head[..], &payload[..128]);
        drop(pipe);
        assert!(
            dropped.load(Ordering::Acquire),
            "producer thread must be joined and inner reader dropped on early consumer Drop"
        );
        Ok(())
    }
}
