use super::super::bucket_arena::{
    ARENA_PREFIX_BUCKETS, BucketArenaSlot, BucketRecordArena, CompressedBucketSlab,
    SpoolFrameHeader, arena_prefix_idx, compute_arena_prefix_shift,
};
use super::super::quartet_types::{
    ColabFoldTsvQuartet, MemberSeqId, PackedRecordSpan, QuartetCorpusLimits,
    UNIFIED_SPOOL_RECORD_PREFIX_BYTES, encode_unified_spool_payload,
};
use super::disk_spool::{BUCKET_BLOCK_TARGET_BYTES, BucketSeqSpool, Pass2SpoolWriter};
use super::*;
use pvault_core::types::Residue;
use pvault_storage::writer::VaultWriter;
use std::path::Path;

#[test]
fn dynamic_prefix_shift_scales_past_536m_cliff() {
    assert_eq!(compute_arena_prefix_shift(0, ARENA_PREFIX_BUCKETS), 0);
    assert_eq!(
        compute_arena_prefix_shift(238_429_350, ARENA_PREFIX_BUCKETS),
        12
    );
    assert_eq!(
        compute_arena_prefix_shift(536_870_911, ARENA_PREFIX_BUCKETS),
        13
    );
    // 536,870,912 and colabfold_envdb_202108 (738.69M) shift by 14 bits -> < 65,536 buckets
    assert_eq!(
        compute_arena_prefix_shift(536_870_912, ARENA_PREFIX_BUCKETS),
        14
    );
    assert_eq!(
        compute_arena_prefix_shift(738_695_000, ARENA_PREFIX_BUCKETS),
        14
    );
    assert!(
        arena_prefix_idx(MemberSeqId(738_695_000), 14, ARENA_PREFIX_BUCKETS)
            < ARENA_PREFIX_BUCKETS - 1
    );

    let mut arena = BucketRecordArena::with_capacity(64, 4);
    let mids = [10u32, 536_870_912u32, 738_695_000u32, 1_000_000_000u32];
    for (idx, &m) in mids.iter().enumerate() {
        let off = (idx * 4) as u64;
        arena.payload_arena.extend_from_slice(&m.to_le_bytes());
        arena.slots.push(BucketArenaSlot::new(
            MemberSeqId(m),
            PackedRecordSpan::new(off, 4).unwrap(),
        ));
    }
    arena.rebuild_prefix_directory();
    // <= 256 slots uses direct L1d binary search without allocating prefix_offsets
    assert!(arena.prefix_offsets.is_empty());
    for &m in &mids {
        let slice = arena.get_raw_record(MemberSeqId(m)).unwrap();
        assert_eq!(slice, &m.to_le_bytes());
    }
    assert!(arena.get_raw_record(MemberSeqId(738_695_001)).is_none());
}

#[test]
fn test_staggered_contiguous_lz4_async_spool_and_parallel_decode_bijection() {
    let dir = tempfile::tempdir().unwrap();
    // Verify uniform 1 MiB unstaggered initial thresholds across bucket 0..64
    let spool0 = BucketSeqSpool::new(0);
    let spool63 = BucketSeqSpool::new(63);
    assert_eq!(spool0.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);
    assert_eq!(spool63.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);
    assert!(!spool0.should_flush_frame());

    let mut spool = BucketSeqSpool::new(0);
    let mut spool_writer = Pass2SpoolWriter::spawn(dir.path()).unwrap();
    let mut record_scratch = Vec::new();
    let mut packed_seq_scratch = Vec::new();
    let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();

    // Write 16,000 records across 4 batches (~2.2 MiB uncompressed) exceeding
    // BUCKET_BLOCK_TARGET_BYTES (1 MiB) to produce multiple 3-way columnar zstd -1 frames.
    for batch_idx in 0u32..4 {
        let mut batch_payload = Vec::new();
        let base_i = batch_idx * 4_000;
        for offset_i in 0u32..4_000 {
            let i = base_i + offset_i;
            let acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
            let desc = format!(
                "Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI"
            );
            assert!(encode_unified_spool_payload(
                &mut record_scratch,
                &mut packed_seq_scratch,
                i,
                Some((acc.as_bytes(), desc.as_bytes(), None)),
                &seq,
            ));
            batch_payload.extend_from_slice(&record_scratch);
        }
        let mut io_batch = spool_writer.checkout_batch().unwrap();
        spool
            .write_batch(&batch_payload, 4_000, &mut io_batch.buckets[0])
            .unwrap();
        spool_writer.submit_batch(io_batch).unwrap();
    }
    let mut final_batch = spool_writer.checkout_batch().unwrap();
    spool
        .finish_pass2_into_io_bucket(&mut final_batch.buckets[0])
        .unwrap();
    spool_writer.submit_batch(final_batch).unwrap();
    let mut spool_files = spool_writer.finish().unwrap();
    spool.payload_spool = spool_files[0].payload_spool.take();

    assert!(
        spool.frame_count >= 2,
        "Expected multiple 3-way columnar zstd frames, got {}",
        spool.frame_count
    );
    assert_eq!(spool.record_count, 16_000);
    assert_eq!(spool.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);

    let mut arena = BucketRecordArena::with_capacity(spool.payload_bytes, spool.record_count);
    let mut comp_slab =
        CompressedBucketSlab::with_capacity(spool.comp_payload_bytes, spool.frame_count);
    spool
        .read_into_compressed_slab(&mut comp_slab, usize::MAX)
        .unwrap();
    assert_eq!(comp_slab.frames.len(), comp_slab.frames.capacity());
    arena
        .decompress_and_index_from_slab_parallel(&comp_slab, usize::MAX)
        .unwrap();
    arena.sort_and_build_prefix_directory();
    assert_eq!(arena.slots.len(), 16_000);

    let mut decoded_seq = Vec::new();
    for i in [0u32, 17, 7999, 8000, 12345, 15999] {
        assert_arena_record_matches(&arena, i, &seq, &mut decoded_seq);
    }

    // Verify direct O(1) ordinal indexing (`index_by_ordinal`) matches binary-searched `get_raw_record`
    arena.index_by_ordinal(16_000);
    for i in [0u32, 17, 7999, 8000, 12345, 15999] {
        assert_arena_record_matches(&arena, i, &seq, &mut decoded_seq);
    }
    assert!(arena.get_raw_record(MemberSeqId(16_000)).is_none());
}

fn assert_arena_record_matches(
    arena: &BucketRecordArena,
    i: u32,
    expected_seq: &[Residue],
    decoded_seq: &mut Vec<Residue>,
) {
    let raw = arena.get_raw_record(MemberSeqId(i)).unwrap();
    let decoded_full =
        crate::a3m_ingest::quartet_types::decode_unified_spool_record_full(raw, decoded_seq)
            .unwrap();
    let view = decoded_full.header.unwrap();
    let expected_acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
    let expected_desc =
        format!("Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI");
    assert_eq!(decoded_full.orig_mid, MemberSeqId(i));
    assert_eq!(view.accession, expected_acc);
    assert_eq!(view.description, expected_desc);
    assert_eq!(view.tax_id, pvault_core::types::TaxId::new(562));
    assert_eq!(decoded_seq.as_slice(), expected_seq);
    assert_eq!(
        view.pre_meta.expect("pre_meta must be populated in Pass 2"),
        pvault_storage::metadata::PreDecomposedMemberMeta::from_member(
            &expected_acc,
            &expected_desc,
            view.tax_id,
        )
    );
    assert_eq!(
        decoded_full.full_biophys,
        pvault_core::types::RawSeqBiophys::from_polypeptide(
            pvault_core::types::PolypeptideSlice::full_length(expected_seq)
        )
    );
}

#[test]
fn test_corrupt_lz4_frame_header_and_decompress_fail_closed() {
    // Header claims comp_len = 100 inside a 20-byte buffer -> must fail closed
    let hdr = SpoolFrameHeader {
        uncomp_len: 128,
        comp_len: 100,
        rec_count: 1,
        meta_len: u32::try_from(UNIFIED_SPOOL_RECORD_PREFIX_BYTES).unwrap(),
        ascii_len: 10,
    };
    let mut slab = CompressedBucketSlab {
        raw_bytes: hdr.to_le_bytes().to_vec(),
        frames: Vec::new(),
        uncomp_total_bytes: 0,
        total_records: 0,
    };
    assert!(slab.parse_frame_index(128, 1, 1).is_err());

    // Valid 20-byte header bounds but invalid zstd payload -> must fail closed during parallel decode
    let bad_hdr = SpoolFrameHeader {
        uncomp_len: 128,
        comp_len: 4,
        rec_count: 1,
        meta_len: u32::try_from(UNIFIED_SPOOL_RECORD_PREFIX_BYTES).unwrap(),
        ascii_len: 10,
    };
    let mut raw_bytes = Vec::with_capacity(24);
    raw_bytes.extend_from_slice(&bad_hdr.to_le_bytes());
    raw_bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    let mut bad_slab = CompressedBucketSlab {
        raw_bytes,
        frames: Vec::new(),
        uncomp_total_bytes: 0,
        total_records: 0,
    };
    bad_slab.parse_frame_index(128, 1, 1).unwrap();
    let mut arena = BucketRecordArena::with_capacity(128, 1);
    assert!(
        arena
            .decompress_and_index_from_slab_parallel(&bad_slab, usize::MAX)
            .is_err()
    );
}

fn write_synthetic_envdb_quartet(
    p: &Path,
    num_clusters: u32,
    members_per_cluster: u32,
) -> ColabFoldTsvQuartet {
    let mut seq_data = Vec::new();
    let mut seq_idx = Vec::new();
    let mut hdr_data = Vec::new();
    let mut hdr_idx = Vec::new();
    let mut aln_data = Vec::new();
    let mut aln_idx = Vec::new();
    let base_aa = b"ACDEFGHIKLMNPQRSTVWY";
    let total_seqs = num_clusters * members_per_cluster;

    for mid in 0..total_seqs {
        let s_off = seq_data.len();
        let seq_len = 80 + ((mid % 7) as usize) * 5;
        for pos in 0..seq_len {
            seq_data.push(base_aa[(pos + (mid as usize)) % 20]);
        }
        if mid % 11 == 0 {
            seq_data.push(b'*');
        }
        seq_data.extend_from_slice(b"\n\0");
        seq_idx
            .extend_from_slice(format!("{mid}\t{s_off}\t{}\n", seq_data.len() - s_off).as_bytes());
        let h_off = hdr_data.len();
        hdr_data.extend_from_slice(
            format!("MGYP00{mid:08} synthetic metagenomic protein {mid} TaxID=562\n\0").as_bytes(),
        );
        hdr_idx
            .extend_from_slice(format!("{mid}\t{h_off}\t{}\n", hdr_data.len() - h_off).as_bytes());
    }
    for cid in 0..num_clusters {
        let a_off = aln_data.len();
        let c_mid = cid * members_per_cluster;
        let c_len = 80 + ((c_mid % 7) as usize) * 5;
        aln_data.extend_from_slice(
            format!(
                "{c_mid}\t250\t1.00\t0.00E+00\t0\t{}\t{c_len}\t0\t{}\t{c_len}\t{c_len}M\n",
                c_len - 1,
                c_len - 1
            )
            .as_bytes(),
        );
        for m_off in 1..members_per_cluster {
            let m_mid = c_mid + m_off;
            let m_len = 80 + ((m_mid % 7) as usize) * 5;
            let overlap = c_len.min(m_len);
            aln_data.extend_from_slice(
                format!(
                    "{m_mid}\t180\t0.85\t1.00E-30\t0\t{}\t{c_len}\t0\t{}\t{m_len}\t{overlap}M\n",
                    overlap - 1,
                    overlap - 1
                )
                .as_bytes(),
            );
        }
        aln_data.push(0);
        aln_idx
            .extend_from_slice(format!("{cid}\t{a_off}\t{}\n", aln_data.len() - a_off).as_bytes());
    }
    std::fs::write(p.join("colabfold_envdb_2023_seq"), &seq_data).unwrap();
    std::fs::write(p.join("colabfold_envdb_2023_seq.index"), &seq_idx).unwrap();
    std::fs::write(p.join("colabfold_envdb_2023_seq_h"), &hdr_data).unwrap();
    std::fs::write(p.join("colabfold_envdb_2023_seq_h.index"), &hdr_idx).unwrap();
    std::fs::write(p.join("colabfold_envdb_2023_aln"), &aln_data).unwrap();
    std::fs::write(p.join("colabfold_envdb_2023_aln.index"), &aln_idx).unwrap();
    ColabFoldTsvQuartet {
        header: p.join("colabfold_envdb_2023_seq_h"),
        aln: p.join("colabfold_envdb_2023_aln"),
        seq: p.join("colabfold_envdb_2023_seq"),
    }
}

#[test]
fn test_bucketed_pass1_to_pass3_matches_direct_ffindex_on_synthetic_quartet() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let num_clusters = 300u32;
    let members_per_cluster = 4u32;
    let total_seqs = num_clusters * members_per_cluster;
    let quartet = write_synthetic_envdb_quartet(p, num_clusters, members_per_cluster);

    let spooled_vault = p.join("spooled.pvault");
    let mut writer_spooled =
        VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
    let spooled_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
        &quartet,
        p,
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 0,
            max_dense_mem_id: 0,
        },
        &mut writer_spooled,
    )
    .unwrap();
    assert_eq!(spooled_clusters, num_clusters as usize);
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.aln
    ));
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.seq
    ));
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.header
    ));
    writer_spooled.finish(&spooled_vault).unwrap();

    let direct_vault = p.join("direct.pvault");
    let mut writer_direct =
        VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
    let direct_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
        &quartet,
        p,
        QuartetCorpusLimits::default(),
        &mut writer_direct,
    )
    .unwrap();
    assert_eq!(direct_clusters, num_clusters as usize);
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.aln
    ));
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.seq
    ));
    assert!(pvault_storage::spool::has_recorded_input_artifact(
        &quartet.header
    ));
    writer_direct.finish(&direct_vault).unwrap();

    let reader_spooled = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&spooled_vault).unwrap(),
    )
    .unwrap();
    let reader_direct = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&direct_vault).unwrap(),
    )
    .unwrap();
    let hdr_spooled = reader_spooled.index_view().header();
    let hdr_direct = reader_direct.index_view().header();
    assert_eq!(hdr_spooled.num_clusters, u64::from(num_clusters));
    assert_eq!(hdr_spooled.num_seqs, u64::from(total_seqs));
    assert_eq!(hdr_spooled.dataset_uuid, hdr_direct.dataset_uuid);

    verify_evict_source_on_synthetic_quartet(
        num_clusters,
        members_per_cluster,
        hdr_spooled.dataset_uuid,
    );
}

struct ResetEvictGuard;
impl Drop for ResetEvictGuard {
    fn drop(&mut self) {
        pvault_storage::spool::set_evict_consumed_source_files(false);
    }
}

fn verify_evict_source_on_synthetic_quartet(
    num_clusters: u32,
    members_per_cluster: u32,
    expected_dataset_uuid: [u8; 16],
) {
    let evict_dir = tempfile::tempdir().unwrap();
    let ep = evict_dir.path();
    let evict_quartet = write_synthetic_envdb_quartet(ep, num_clusters, members_per_cluster);
    let orig_seq_len = std::fs::metadata(&evict_quartet.seq).unwrap().len();
    let orig_hdr_len = std::fs::metadata(&evict_quartet.header).unwrap().len();
    let orig_aln_len = std::fs::metadata(&evict_quartet.aln).unwrap().len();
    assert!(orig_seq_len > 0 && orig_hdr_len > 0 && orig_aln_len > 0);

    pvault_storage::spool::set_evict_consumed_source_files(true);
    let guard = ResetEvictGuard;

    let evict_vault = ep.join("evicted.pvault");
    let mut writer_evict =
        VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(ep);
    let evict_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
        &evict_quartet,
        ep,
        QuartetCorpusLimits::default(),
        &mut writer_evict,
    )
    .unwrap();
    drop(guard);
    assert_eq!(evict_clusters, num_clusters as usize);

    for f in [
        "colabfold_envdb_2023_seq",
        "colabfold_envdb_2023_seq.index",
        "colabfold_envdb_2023_seq_h",
        "colabfold_envdb_2023_seq_h.index",
        "colabfold_envdb_2023_aln",
        "colabfold_envdb_2023_aln.index",
    ] {
        let meta = std::fs::metadata(ep.join(f)).unwrap();
        assert_eq!(meta.len(), 0, "expected {f} to be truncated to 0 bytes");
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(meta.blocks(), 0, "expected {f} to have 0 physical blocks");
        }
    }

    let seq_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.seq);
    let hdr_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.header);
    let aln_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.aln);
    assert_eq!(seq_art.byte_len.get(), orig_seq_len);
    assert_eq!(hdr_art.byte_len.get(), orig_hdr_len);
    assert_eq!(aln_art.byte_len.get(), orig_aln_len);
    assert!(seq_art.sha256.is_some() && hdr_art.sha256.is_some() && aln_art.sha256.is_some());

    writer_evict.finish(&evict_vault).unwrap();
    let reader_evict = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&evict_vault).unwrap(),
    )
    .unwrap();
    let hdr_evict = reader_evict.index_view().header();
    assert_eq!(hdr_evict.dataset_uuid, expected_dataset_uuid);
}
