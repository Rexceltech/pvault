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
        decoded_full.biophys_meta,
        crate::a3m_ingest::quartet_types::SpoolBiophysMeta::resolved(
            pvault_core::types::SequenceTermini::NONE,
            true,
        )
    );
    assert_eq!(
        decoded_full.full_biophys,
        pvault_core::types::RawSeqBiophys::from_polypeptide(
            pvault_core::types::PolypeptideSlice::with_termini(
                expected_seq,
                pvault_core::types::SequenceTermini::NONE,
            )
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
    let read_guard = super::super::quartet_types::evict_source_test_read_guard();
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
    // Release shared read lock strictly before acquiring exclusive write lock for eviction check.
    drop(read_guard);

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

    let guard = super::super::quartet_types::EvictSourceTestWriteGuard::enable();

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

#[test]
fn test_rm125_termini_aware_spool_fragment_orphan_overflow_and_corrupt_meta() {
    use super::super::quartet_types::{SpoolBiophysMeta, decode_unified_spool_record_full};
    use pvault_core::types::{PolypeptideSlice, RawSeqBiophys, SequenceTermini};

    // Canonical cleavable N-terminal secretory signal peptide + soluble mature tail
    let sp_seq: Vec<Residue> =
        b"MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNNTTTTTSSSSSAAAAAGGGGG"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
    assert!(
        RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&sp_seq))
            .has_signal_peptide()
    );
    assert!(
        !RawSeqBiophys::from_polypeptide(PolypeptideSlice::with_termini(
            &sp_seq,
            SequenceTermini::NONE
        ))
        .has_signal_peptide()
    );

    let mut rec_scratch = Vec::new();
    let mut packed_scratch = Vec::new();
    let mut seq_out = Vec::new();

    // 1. Intact header -> resolved BOTH_INTACT, overflow_clean = true, SP = true
    assert!(encode_unified_spool_payload(
        &mut rec_scratch,
        &mut packed_scratch,
        1,
        Some((
            b"UniRef100_P00001",
            b"Secretory protein n=1 Tax=Homo sapiens TaxID=9606",
            None,
        )),
        &sp_seq,
    ));
    let dec_intact = decode_unified_spool_record_full(&rec_scratch, &mut seq_out).unwrap();
    assert_eq!(
        dec_intact.biophys_meta,
        SpoolBiophysMeta::resolved(SequenceTermini::BOTH_INTACT, true)
    );
    assert!(dec_intact.full_biophys.has_signal_peptide());

    // 2. (Fragment) header -> resolved NONE, overflow_clean = true, SP = false (reused directly in Pass 3!)
    assert!(encode_unified_spool_payload(
        &mut rec_scratch,
        &mut packed_scratch,
        2,
        Some((
            b"UniRef100_P00002",
            b"Secretory protein (Fragment) n=1 Tax=Homo sapiens TaxID=9606",
            None,
        )),
        &sp_seq,
    ));
    let dec_frag = decode_unified_spool_record_full(&rec_scratch, &mut seq_out).unwrap();
    assert_eq!(
        dec_frag.biophys_meta,
        SpoolBiophysMeta::resolved(SequenceTermini::NONE, true)
    );
    assert!(!dec_frag.full_biophys.has_signal_peptide());

    // 3. Orphan header (None) -> unresolved default BOTH_INTACT, overflow_clean = true
    assert!(encode_unified_spool_payload(
        &mut rec_scratch,
        &mut packed_scratch,
        3,
        None,
        &sp_seq,
    ));
    let dec_orphan = decode_unified_spool_record_full(&rec_scratch, &mut seq_out).unwrap();
    assert_eq!(
        dec_orphan.biophys_meta,
        SpoolBiophysMeta::unresolved_default(true)
    );
    assert!(!dec_orphan.biophys_meta.has_resolved_termini());

    // 4. Overflow-sentinel (Fragment) sequence (260 Cys -> cys == 255 sentinel) -> overflow_clean = false
    let mut ovf_seq = sp_seq.clone();
    ovf_seq.extend(std::iter::repeat_n(Residue::C, 260));
    assert!(encode_unified_spool_payload(
        &mut rec_scratch,
        &mut packed_scratch,
        4,
        Some((
            b"UniRef100_P00004",
            b"Cysteine-rich protein (Fragment) n=1 Tax=Homo sapiens TaxID=9606",
            None,
        )),
        &ovf_seq,
    ));
    let dec_ovf = decode_unified_spool_record_full(&rec_scratch, &mut seq_out).unwrap();
    assert_eq!(
        dec_ovf.biophys_meta,
        SpoolBiophysMeta::resolved(SequenceTermini::NONE, false)
    );
    assert!(!dec_ovf.biophys_meta.is_overflow_clean());
    assert_eq!(dec_ovf.full_biophys.cys, u8::MAX);

    // 5. Corrupt reserved bits (0x10) in SpoolBiophysMeta byte (offset 32) -> fail closed
    rec_scratch[32] |= 0x10;
    assert!(decode_unified_spool_record_full(&rec_scratch, &mut seq_out).is_err());

    verify_rm125_bucketed_vs_direct_parity();
}

fn write_rm125_parity_quartet(p: &Path) -> ColabFoldTsvQuartet {
    let sp_ascii = b"MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNNTTTTTSSSSSAAAAAGGGGG";
    let mut ovf_ascii = sp_ascii.to_vec();
    ovf_ascii.extend(std::iter::repeat_n(b'C', 260));

    let seq_entries: &[(u32, &[u8])] = &[
        (0, sp_ascii),
        (1, sp_ascii),
        (2, sp_ascii),
        (3, &ovf_ascii),
        (4, sp_ascii),
    ];
    // Write header for mid=4 BEFORE mid=0 (out-of-order) so Pass 2 routes mid=4 to orphan_headers!
    let hdr_entries: &[(u32, &[u8])] = &[
        (
            4,
            b"UniRef100_P00004 Secretory orphan (Fragment) n=1 Tax=Homo sapiens TaxID=9606",
        ),
        (
            0,
            b"UniRef100_P00000 Secretory intact n=1 Tax=Homo sapiens TaxID=9606",
        ),
        (
            1,
            b"UniRef100_P00001 Secretory frag (Fragment) n=1 Tax=Homo sapiens TaxID=9606",
        ),
        (
            2,
            b"UniRef100_P00002/10-70 Secretory subrange n=1 Tax=Homo sapiens TaxID=9606",
        ),
        (
            3,
            b"UniRef100_P00003 Cys-rich frag (Fragment) n=1 Tax=Homo sapiens TaxID=9606",
        ),
    ];

    let mut seq_data = Vec::new();
    let mut seq_idx = Vec::new();
    for &(mid, seq) in seq_entries {
        let off = seq_data.len();
        seq_data.extend_from_slice(seq);
        seq_data.extend_from_slice(b"\n\0");
        seq_idx.extend_from_slice(format!("{mid}\t{off}\t{}\n", seq_data.len() - off).as_bytes());
    }
    let mut hdr_data = Vec::new();
    let mut hdr_idx = Vec::new();
    for &(mid, hdr) in hdr_entries {
        let off = hdr_data.len();
        hdr_data.extend_from_slice(hdr);
        hdr_data.extend_from_slice(b"\n\0");
        hdr_idx.extend_from_slice(format!("{mid}\t{off}\t{}\n", hdr_data.len() - off).as_bytes());
    }
    let mut aln_data = Vec::new();
    let mut aln_idx = Vec::new();
    for (cid, &(mid, seq)) in seq_entries.iter().enumerate() {
        let off = aln_data.len();
        let len = seq.len();
        let last = len - 1;
        aln_data.extend_from_slice(
            format!("{mid}\t250\t1.00\t0.00E+00\t0\t{last}\t{len}\t0\t{last}\t{len}\t{len}M\n\0")
                .as_bytes(),
        );
        aln_idx.extend_from_slice(format!("{cid}\t{off}\t{}\n", aln_data.len() - off).as_bytes());
    }
    std::fs::write(p.join("rm125_seq"), &seq_data).unwrap();
    std::fs::write(p.join("rm125_seq.index"), &seq_idx).unwrap();
    std::fs::write(p.join("rm125_seq_h"), &hdr_data).unwrap();
    std::fs::write(p.join("rm125_seq_h.index"), &hdr_idx).unwrap();
    std::fs::write(p.join("rm125_aln"), &aln_data).unwrap();
    std::fs::write(p.join("rm125_aln.index"), &aln_idx).unwrap();
    ColabFoldTsvQuartet {
        header: p.join("rm125_seq_h"),
        aln: p.join("rm125_aln"),
        seq: p.join("rm125_seq"),
    }
}

fn verify_rm125_bucketed_vs_direct_parity() {
    let _evict_read_guard = super::super::quartet_types::evict_source_test_read_guard();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let quartet = write_rm125_parity_quartet(p);

    let spooled_path = p.join("rm125_spooled.pvault");
    let mut w_spooled =
        VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
    parse_colabfold_tsv_quartet_into_writer_with_limits(
        &quartet,
        p,
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 0,
            max_dense_mem_id: 0,
        },
        &mut w_spooled,
    )
    .unwrap();
    w_spooled.finish(&spooled_path).unwrap();

    let direct_path = p.join("rm125_direct.pvault");
    let mut w_direct =
        VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
    parse_colabfold_tsv_quartet_into_writer_with_limits(
        &quartet,
        p,
        QuartetCorpusLimits::default(),
        &mut w_direct,
    )
    .unwrap();
    w_direct.finish(&direct_path).unwrap();

    let r_spooled = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&spooled_path).unwrap(),
    )
    .unwrap();
    let r_direct = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&direct_path).unwrap(),
    )
    .unwrap();
    assert_eq!(
        r_spooled.index_view().header().dataset_uuid,
        r_direct.index_view().header().dataset_uuid,
        "BucketArena and DirectFfindex must produce bit-identical dataset_uuid across intact/(Fragment)/orphan/overflow records"
    );

    let soa_s = r_spooled.soa_biophys().unwrap();
    let soa_d = r_direct.soa_biophys().unwrap();
    let ovf_s = soa_s
        .overflow()
        .expect("PVOVF1 must record 260-Cys overflow");
    let ovf_d = soa_d
        .overflow()
        .expect("PVOVF1 must record 260-Cys overflow");
    let mut saw_260_cys = false;
    let mut sp_true_count = 0usize;
    let mut sp_false_count = 0usize;
    for seq_idx in 0..5usize {
        let seq_id = u32::try_from(seq_idx).unwrap();
        assert_eq!(
            soa_s.raw_seq_biophys(seq_idx),
            soa_d.raw_seq_biophys(seq_idx)
        );
        assert_eq!(soa_s.seq_termini(seq_idx), soa_d.seq_termini(seq_idx));
        assert_eq!(ovf_s.lookup_cys(seq_id), ovf_d.lookup_cys(seq_id));
        if ovf_s.lookup_cys(seq_id) == Some(260) {
            saw_260_cys = true;
        }
        if soa_s.raw_seq_biophys(seq_idx).has_signal_peptide() {
            sp_true_count += 1;
        } else {
            sp_false_count += 1;
        }
    }
    assert!(
        saw_260_cys,
        "Expected 260-Cys overflow hydration on (Fragment) sequence"
    );
    assert_eq!(
        sp_true_count, 1,
        "Only the single intact record should have SP=true"
    );
    assert_eq!(
        sp_false_count, 4,
        "All 4 (Fragment)/subrange/orphan-(Fragment) records must have SP=false"
    );
}

static GLOBAL_UNIPROT_REF_INGEST_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct GlobalUniprotRefTestGuard;

impl Drop for GlobalUniprotRefTestGuard {
    fn drop(&mut self) {
        pvault_storage::metadata::set_global_uniprot_reference(None);
    }
}

const GPX1_HUMAN_SPROT_DAT: &str = "\
ID   GPX1_HUMAN              Reviewed;         203 AA.
AC   P07203; E9PAS1; Q7Z5H1; Q9BW12;
OX   NCBI_TaxID=9606;
PE   1: Evidence at protein level;
SQ   SEQUENCE   203 AA;  22088 MW;  5DB11579C66FE8E5 CRC64;
     MCAARLAAAA AAAQSVYAFS ARPLAGGEPV SLGSLRGKVL LIENVASLUG TTVRDYTQMN
     ELQRRLGPRG LVVLGFPCNQ FGHQENAKNE EILNSLKYVR PGGGFEPNFM LFEKCEVNGA
     GAHPLFAFLR EALPAPSDDA TALMTDPKLI TWSPVCRNDV AWNFEKFLVG PDGVPLRRYS
     RRFQTIDIEP DIEALLSQGP SCA
//
";

const GPX1_HUMAN_MASKED_SEQ: &str = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLXGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";

fn install_gpx1_uniprot_ref() -> anyhow::Result<GlobalUniprotRefTestGuard> {
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use std::sync::Arc;

    let mut ref_table = UniProtReferenceTable::new();
    ref_table.parse_sprot_dat_reader(GPX1_HUMAN_SPROT_DAT.as_bytes())?;
    set_global_uniprot_reference(Some(Arc::new(ref_table)));
    Ok(GlobalUniprotRefTestGuard)
}

fn assert_gpx1_vault_restored(
    label: &str,
    vault_path: &Path,
    masked_biophys: pvault_core::types::RawSeqBiophys,
) -> anyhow::Result<()> {
    use pvault_core::types::SeqId;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let reader = VaultReader::open(LocalMmapStorage::open(vault_path)?)?;
    let sid = (0..2u32)
        .filter_map(SeqId::new)
        .find(|&id| {
            reader
                .metadata()
                .get_accession(id)
                .is_ok_and(|acc| acc.contains("P07203"))
        })
        .expect("P07203 normalized from GPX1_HUMAN");
    let seq = reader.decode_sequence(sid)?;
    assert_eq!(seq.len(), 203, "{label}: GPX1 length");
    assert_eq!(
        seq[48],
        Residue::U,
        "{label}: GPX1 pos 49 (idx 48) must be restored from X to Selenocysteine (U)"
    );
    let comp = pvault_core::biophysics::AaComposition::from_residues(&seq);
    let mw_da = comp.molecular_weight_da();
    let charge = comp.net_charge_ph74();
    assert!(
        (mw_da - 22_088.17).abs() < 0.25,
        "{label}: expected GPX1 mw_da ≈ 22088.17, got {mw_da}"
    );
    assert!(
        (charge - (-2.77)).abs() < 0.05,
        "{label}: expected GPX1 BjellqvistPi-v2 (Met1) net_charge_ph74 ≈ -2.77, got {charge}"
    );
    let expected_biophys = pvault_core::types::RawSeqBiophys::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&seq),
    );
    let stored_biophys = reader
        .soa_biophys()
        .expect("soa_biophys")
        .raw_seq_biophys(sid.get() as usize);
    assert_eq!(
        stored_biophys, expected_biophys,
        "{label}: persisted RawSeqBiophys must reflect restored U49 before 5-bit packing"
    );
    assert_ne!(
        stored_biophys.charge_q, masked_biophys.charge_q,
        "{label}: restored U49 (pKa=5.20) charge_q must differ from masked X49"
    );
    Ok(())
}

#[test]
fn test_p06_gpx1_human_selenocysteine_restoration_across_quartet_modes() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;

    // Lock hierarchy: acquire GLOBAL_EVICT_SOURCE_TEST_RWLOCK outer to GLOBAL_UNIPROT_REF_INGEST_TEST_LOCK.
    let _evict_read_guard = super::super::quartet_types::evict_source_test_read_guard();
    let _lock = GLOBAL_UNIPROT_REF_INGEST_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _guard = install_gpx1_uniprot_ref()?;

    let masked_residues: Vec<Residue> = GPX1_HUMAN_MASKED_SEQ
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let masked_biophys = pvault_core::types::RawSeqBiophys::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&masked_residues),
    );
    let dummy_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";

    let dir = tempfile::tempdir()?;
    // Out-of-order headers (mid 2 header precedes mid 1 header) exercise post-drain InMemory & DiskSpool.
    let seq_tsv = dir.path().join("gpx1.seq.tsv");
    let hdr_tsv = dir.path().join("gpx1.hdr.tsv");
    let aln_tsv = dir.path().join("gpx1.aln.tsv");
    std::fs::write(
        &seq_tsv,
        format!("1\t{GPX1_HUMAN_MASKED_SEQ}\n2\t{dummy_seq}\n"),
    )?;
    std::fs::write(
        &hdr_tsv,
        "2\tDUMMY_SEQ Dummy\n1\tGPX1_HUMAN Glutathione peroxidase 1\n",
    )?;
    std::fs::write(&aln_tsv, "1\t1\t0\t202\t203M\n2\t2\t0\t59\t60M\n")?;
    let tsv_quartet = ColabFoldTsvQuartet {
        seq: seq_tsv,
        header: hdr_tsv,
        aln: aln_tsv,
    };

    for (label, limits) in [
        (
            "in_memory",
            QuartetCorpusLimits {
                max_in_memory_arena_bytes: 64 * 1024 * 1024,
                max_dense_mem_id: 1_024,
            },
        ),
        (
            "disk_spool",
            QuartetCorpusLimits {
                max_in_memory_arena_bytes: 0,
                max_dense_mem_id: 0,
            },
        ),
    ] {
        let out_path = dir.path().join(format!("gpx1_{label}.pvault"));
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_colabfold_tsv_quartet_into_writer_with_limits(
            &tsv_quartet,
            dir.path(),
            limits,
            &mut writer,
        )?;
        writer.finish(&out_path)?;
        assert_gpx1_vault_restored(label, &out_path, masked_biophys)?;
    }

    // DirectFfindexMmap mode (ffindex .ffdata + .ffindex companion files auto-discovered)
    let ff_seq = dir.path().join("gpx1_ff.seq");
    let ff_hdr = dir.path().join("gpx1_ff.hdr");
    let ff_aln = dir.path().join("gpx1_ff.aln");
    let seq_rec = format!("{GPX1_HUMAN_MASKED_SEQ}\n\0");
    let hdr_rec = "sp|P07203|GPX1_HUMAN Glutathione peroxidase 1\n\0";
    let aln_rec = "1\t0\t202\t203M\n\0";
    std::fs::write(&ff_seq, &seq_rec)?;
    std::fs::write(
        dir.path().join("gpx1_ff.seq.index"),
        format!("1\t0\t{}\n", seq_rec.len()),
    )?;
    std::fs::write(&ff_hdr, hdr_rec)?;
    std::fs::write(
        dir.path().join("gpx1_ff.hdr.index"),
        format!("1\t0\t{}\n", hdr_rec.len()),
    )?;
    std::fs::write(&ff_aln, aln_rec)?;
    std::fs::write(
        dir.path().join("gpx1_ff.aln.index"),
        format!("1\t0\t{}\n", aln_rec.len()),
    )?;
    let ff_quartet = ColabFoldTsvQuartet {
        seq: ff_seq,
        header: ff_hdr,
        aln: ff_aln,
    };
    let ff_out = dir.path().join("gpx1_ffindex.pvault");
    let mut ff_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_colabfold_tsv_quartet_into_writer_with_limits(
        &ff_quartet,
        dir.path(),
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 64 * 1024 * 1024,
            max_dense_mem_id: 1_024,
        },
        &mut ff_writer,
    )?;
    ff_writer.finish(&ff_out)?;
    assert_gpx1_vault_restored("direct_ffindex", &ff_out, masked_biophys)
}

#[test]
fn test_p06_gpx1_human_selenocysteine_restoration_in_a3m_centroid_and_member() -> anyhow::Result<()>
{
    use pvault_core::types::{SeqId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let _lock = GLOBAL_UNIPROT_REF_INGEST_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _guard = install_gpx1_uniprot_ref()?;

    let dir = tempfile::tempdir()?;
    let gpx1_with_c49 = GPX1_HUMAN_MASKED_SEQ.replacen('X', "C", 1);
    let mut gpx1_a3m_member = String::new();
    gpx1_a3m_member.push_str(&GPX1_HUMAN_MASKED_SEQ[..48]);
    gpx1_a3m_member.push_str("-x");
    gpx1_a3m_member.push_str(&GPX1_HUMAN_MASKED_SEQ[49..]);

    let a3m_str =
        format!(">sp|P07203|GPX1_HUMAN\n{GPX1_HUMAN_MASKED_SEQ}\n>U49C_REF\n{gpx1_with_c49}\n");
    let a3m_cluster =
        crate::a3m_ingest::build_cluster_from_a3m_bytes(a3m_str.as_bytes(), "GPX1_A3M")?
            .expect("a3m cluster");
    assert_eq!(a3m_cluster.centroid[48], Residue::U);

    let a3m_member_str =
        format!(">REF_C49\n{gpx1_with_c49}\n>sp|P07203|GPX1_HUMAN\n{gpx1_a3m_member}\n");
    let a3m_out = dir.path().join("gpx1_a3m_member.pvault");
    let mut a3m_writer = VaultWriter::new(TopologyMode::Monolithic);
    let a3m_mem_cluster =
        crate::a3m_ingest::build_cluster_from_a3m_bytes(a3m_member_str.as_bytes(), "GPX1_MEM")?
            .expect("a3m member cluster");
    a3m_writer.add_cluster(a3m_mem_cluster)?;
    a3m_writer.finish(&a3m_out)?;
    let a3m_reader = VaultReader::open(LocalMmapStorage::open(&a3m_out)?)?;
    let mem_seq = a3m_reader.decode_sequence(SeqId::new(1).unwrap())?;
    assert_eq!(mem_seq.len(), 203);
    assert_eq!(
        mem_seq[48],
        Residue::U,
        "A3M lowercase insertion 'x' at GPX1 pos 49 must restore to Residue::U"
    );
    Ok(())
}
