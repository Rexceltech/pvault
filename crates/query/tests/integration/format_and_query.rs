#![expect(
    clippy::cast_possible_truncation,
    reason = "Test harness synthetic sequence and cluster indices"
)]

use bytes::Bytes;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use pvault_core::delta::strip_a3m_row;
use pvault_core::types::{
    ByteExtent, CentroidPos, ClusterId, ColumnWindow, ConstructDefect, FamilyId, LengthBucket,
    LogoResidueCount, Percentage, PercentageRange, QueryPos, Residue, RowWindow, SeqId, ShardId,
    TaxId, TopologyMode,
};
use pvault_query::prosite::PrositePattern;
use pvault_query::reader::{
    AlignedA3mRow, CladeConservationProfile, ClusterFacetFilter, ClusterSelector, LookupQuery,
    MsaExportQuery, MsaHeaderFormat, MsaProjectionMode, VaultConservationExt, VaultExportExt,
    VaultLookupExt, VaultReader, VaultSearchExt, VaultViewportExt, ViewportQuery,
};
use pvault_storage::backend::{LocalMmapStorage, ObjectStoreCachedStorage, VaultStorage};
use pvault_storage::metadata::{
    CsrStringSpool, HeaderPageCodec, MetadataIndex, StreamingMetadataBuilder,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::{generate_stockholm_corpus, parse_stockholm_stream};
use std::fs;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn export_full_cluster_a3m<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
) -> Vec<AlignedA3mRow> {
    reader
        .export_cluster_a3m(&MsaExportQuery {
            cluster_id,
            mode: MsaProjectionMode::CentroidAnchored,
            filter: ClusterFacetFilter::default(),
            cols: None,
            max_rows: None,
            header_format: MsaHeaderFormat::OrdinalSeqId,
        })
        .unwrap()
        .into_iter()
        .map(|r| AlignedA3mRow {
            seq_id: r.seq_id.unwrap(),
            a3m_ascii: r.a3m_ascii,
        })
        .collect()
}

fn export_transitive_cluster_a3m<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &[Residue],
    cluster_id: ClusterId,
) -> Vec<AlignedA3mRow> {
    reader
        .export_cluster_a3m(&MsaExportQuery {
            cluster_id,
            mode: MsaProjectionMode::QueryProjected(query),
            filter: ClusterFacetFilter::default(),
            cols: None,
            max_rows: None,
            header_format: MsaHeaderFormat::OrdinalSeqId,
        })
        .unwrap()
        .into_iter()
        .filter_map(|r| {
            Some(AlignedA3mRow {
                seq_id: r.seq_id?,
                a3m_ascii: r.a3m_ascii,
            })
        })
        .collect()
}

fn upload_dir_to_in_memory_store(dir: &Path, prefix: &str) -> Arc<InMemory> {
    let store = Arc::new(InMemory::new());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let mut stack = vec![dir.to_path_buf()];
    while let Some(curr) = stack.pop() {
        for entry in fs::read_dir(&curr).unwrap() {
            let entry = entry.unwrap();
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy();
                let obj_path = if prefix.is_empty() {
                    ObjectPath::from(rel.as_ref())
                } else {
                    ObjectPath::from(format!("{prefix}/{rel}"))
                };
                let data = Bytes::from(fs::read(&p).unwrap());
                rt.block_on(async {
                    store.put(&obj_path, data.into()).await.unwrap();
                });
            }
        }
    }
    store
}

#[test]
fn test_dual_mode_roundtrip_and_1rtt_proof() {
    let temp_dir = std::env::temp_dir().join("pvault_phase1_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm_500, expected_500) = generate_stockholm_corpus(1, 500, 140);
    let (stockholm_more, expected_more) = generate_stockholm_corpus(9, 25, 110);

    let mut writer_mono = VaultWriter::new(TopologyMode::Monolithic);

    let mut all_expected: Vec<Vec<Vec<Residue>>> = Vec::new();
    parse_stockholm_stream(Cursor::new(stockholm_500.as_bytes()), |cluster| {
        writer_mono.add_cluster(cluster)
    })
    .unwrap();
    all_expected.extend(expected_500);

    parse_stockholm_stream(Cursor::new(stockholm_more.as_bytes()), |cluster| {
        writer_mono.add_cluster(cluster)
    })
    .unwrap();
    all_expected.extend(expected_more);

    let mono_path = temp_dir.join("test_mono.pvault");

    writer_mono.finish(&mono_path).unwrap();

    let mmap_mono = LocalMmapStorage::open(&mono_path).unwrap();
    let reader_mono = VaultReader::open(mmap_mono).unwrap();

    let mut global_seq_idx = 0u32;
    for (c_idx, fam_expected) in all_expected.iter().enumerate() {
        let cid = ClusterId::new(c_idx as u32).unwrap();
        let meta = reader_mono.cluster_meta(cid).unwrap();
        assert_eq!(meta.first_seq_id, global_seq_idx);
        assert_eq!(meta.member_count as usize, fam_expected.len());

        let a3m_rows = export_full_cluster_a3m(&reader_mono, cid);
        assert_eq!(a3m_rows.len(), fam_expected.len());

        for (m_idx, row) in a3m_rows.iter().enumerate() {
            assert_eq!(row.seq_id.get(), global_seq_idx + (m_idx as u32));
            let stripped = strip_a3m_row(&row.a3m_ascii).unwrap();
            assert_eq!(&stripped, &fam_expected[m_idx]);

            let single_decoded = reader_mono.decode_sequence(row.seq_id).unwrap();
            assert_eq!(&single_decoded, &fam_expected[m_idx]);
        }
        global_seq_idx += meta.member_count;
    }

    // Verify ObjectStoreCachedStorage monolithic mode (.pvault hot index + .pvpack cold payload) and 1-RTT coalescing
    let mono_store = upload_dir_to_in_memory_store(&temp_dir, "");
    let obj_storage =
        ObjectStoreCachedStorage::open(mono_store, "test_mono.pvault", 64 * 1024 * 1024).unwrap();
    let reader_obj = VaultReader::open(obj_storage).unwrap();

    reader_obj.storage().reset_range_get_count();
    let fam0_cid = ClusterId::new(0).unwrap();
    let fam0_a3m = export_full_cluster_a3m(&reader_obj, fam0_cid);
    assert_eq!(fam0_a3m.len(), 500);

    assert_eq!(
        reader_obj.storage().range_get_count(),
        1,
        "Expected exactly 1 HTTP Range GET for 500-sequence cluster MSA reconstruction"
    );

    for (m_idx, row) in fam0_a3m.iter().enumerate() {
        let stripped = strip_a3m_row(&row.a3m_ascii).unwrap();
        assert_eq!(&stripped, &all_expected[0][m_idx]);
    }

    let _ = export_full_cluster_a3m(&reader_obj, fam0_cid);
    assert_eq!(reader_obj.storage().range_get_count(), 1);

    reader_obj.storage().reset_range_get_count();
    let shard0 = ShardId::new(0).unwrap();
    let coalesced_extents = [
        ByteExtent::new(shard0, 0, 64),
        ByteExtent::new(shard0, 512, 64),
        ByteExtent::new(shard0, 2048, 64),
    ];
    let fetched_slices = reader_obj
        .storage()
        .fetch_extents(&coalesced_extents)
        .unwrap();
    assert_eq!(fetched_slices.len(), 3);
    assert_eq!(fetched_slices[0].len(), 64);
    assert_eq!(fetched_slices[1].len(), 64);
    assert_eq!(fetched_slices[2].len(), 64);
    assert_eq!(
        reader_obj.storage().range_get_count(),
        1,
        "Extents within 64KB must coalesce into 1 Range GET"
    );

    let desc_0 = reader_obj
        .metadata()
        .get_description(SeqId::new(0).unwrap())
        .unwrap();
    assert!(!desc_0.is_empty());

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_hybrid_search_and_transitive_msa_latency() {
    let temp_dir = std::env::temp_dir().join("pvault_phase2_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm, expected) = generate_stockholm_corpus(60, 20, 130);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();

    let vault_dir = temp_dir.join("phase2.pvault");
    writer.finish(&vault_dir).unwrap();

    let local_reader = VaultReader::open(LocalMmapStorage::open(&vault_dir).unwrap()).unwrap();
    let t0 = Instant::now();

    let tax_human = TaxId::new(9606).unwrap();
    let meta_bm = local_reader.filter_metadata(Some(tax_human), None, Some(LengthBucket::Short));
    assert!(!meta_bm.is_empty());

    let motif = PrositePattern::compile("L-A-A-G-A-[ST]").unwrap();
    let motif_bm = local_reader.scan_centroids_prosite(&motif, Some(&meta_bm));
    assert!(motif_bm.contains(0));

    let mut query = expected[0][0].clone();
    query[10] = Residue::W;
    let hits = local_reader.search_homologous_clusters(&query, 60, Some(&motif_bm));
    assert!(!hits.is_empty());
    assert_eq!(hits[0].cluster_id, ClusterId::new(0).unwrap());

    let transitive_msa = export_transitive_cluster_a3m(&local_reader, &query, hits[0].cluster_id);
    let local_elapsed = t0.elapsed();
    assert!(
        local_elapsed.as_millis() < 50,
        "Expected local hybrid query < 50ms, took {local_elapsed:?}"
    );

    for (m_idx, row) in transitive_msa.iter().enumerate() {
        let stripped = strip_a3m_row(&row.a3m_ascii).unwrap();
        assert_eq!(&stripped, &expected[0][m_idx]);
    }

    let in_mem = upload_dir_to_in_memory_store(&temp_dir, "");
    let obj_reader = VaultReader::open(
        ObjectStoreCachedStorage::open(in_mem, "phase2.pvault", 64 * 1024 * 1024).unwrap(),
    )
    .unwrap();

    let t_cold = Instant::now();
    let meta_bm_s3 = obj_reader.filter_metadata(Some(tax_human), None, Some(LengthBucket::Short));
    let motif_bm_s3 = obj_reader.scan_centroids_prosite(&motif, Some(&meta_bm_s3));
    let hits_s3 = obj_reader.search_homologous_clusters(&query, 60, Some(&motif_bm_s3));
    let transitive_s3 = export_transitive_cluster_a3m(&obj_reader, &query, hits_s3[0].cluster_id);
    let cold_elapsed = t_cold.elapsed();
    assert_eq!(transitive_s3.len(), expected[0].len());
    assert!(
        cold_elapsed.as_millis() < 100,
        "Expected cold ObjectStore hybrid query < 100ms, took {cold_elapsed:?}"
    );

    let first_acc = format!("SEQ_0000_0000/1-{}", expected[0][0].len());
    let looked_up = local_reader.metadata().lookup_accession(&first_acc);
    assert_eq!(looked_up, Some(SeqId::new(0).unwrap()));
    let (acc_str, desc_str) = local_reader
        .metadata()
        .get_header(SeqId::new(0).unwrap())
        .unwrap();
    assert_eq!(acc_str, first_acc);
    assert!(desc_str.contains("Centroid family 0"));

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_external_merge_sort_metadata_bit_exact() {
    let temp_dir = std::env::temp_dir().join("pvault_ext_merge_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let mut in_mem = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
    let mut spooled = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4)
        .with_spool_capacities(&temp_dir, 37, 29);

    let species = ["HUMAN", "ECOLI", "YEAST", "MOUSE", "ARATH", "DROME"];
    for i in 0..420u32 {
        let sp = species[(i as usize * 7) % species.len()];
        let stem_num = (i * 9973) % 10000;
        let acc = format!("A0A{stem_num:04}_{sp}/12-{}", 40 + (i % 200));
        let desc = if i % 3 == 0 {
            format!("Hypothetical protein {i}")
        } else {
            String::new()
        };
        let tax_id = TaxId::new(9600 + (i % 19));
        let fam_id = FamilyId::new(i / 35);
        let seq_len = 80 + ((i % 450) as u16);

        in_mem
            .push_sequence(&acc, &desc, tax_id, fam_id, seq_len)
            .unwrap();
        spooled
            .push_sequence(&acc, &desc, tax_id, fam_id, seq_len)
            .unwrap();
    }

    let build_fam_spool = || {
        let mut spool = CsrStringSpool::new();
        for f in 0..12 {
            spool.push(&format!("PF{f:05}"), None).unwrap();
        }
        spool
    };
    let bytes_mem = in_mem.finish(build_fam_spool()).unwrap();
    let bytes_spooled = spooled.finish(build_fam_spool()).unwrap();
    assert_eq!(
        bytes_mem, bytes_spooled,
        "External k-way merge sort and spooled Section 4 must be bit-for-bit identical to in-memory build"
    );

    let idx = MetadataIndex::from_bytes(&bytes_spooled).unwrap();
    for i in [0u32, 37, 128, 255, 419] {
        let seq_id = SeqId::new(i).unwrap();
        let (acc, _) = idx.get_header(seq_id).unwrap();
        assert_eq!(idx.lookup_accession(&acc), Some(seq_id));
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_checkpointed_seq_dir_and_spooled_equivalence() {
    let temp_dir = std::env::temp_dir().join("pvault_checkpoint_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm, expected) = generate_stockholm_corpus(2, 40, 80);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    let vault_path = temp_dir.join("seq_dir_mem.pvault");
    writer.finish(&vault_path).unwrap();

    let mut spooled_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(&temp_dir);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| {
        spooled_writer.add_cluster(c)
    })
    .unwrap();
    let spooled_vault_path = temp_dir.join("seq_dir_spooled.pvault");
    spooled_writer.finish(&spooled_vault_path).unwrap();
    assert_eq!(
        fs::read(&vault_path).unwrap(),
        fs::read(&spooled_vault_path).unwrap(),
        "Spooled and in-memory Section 2 (8-byte RawSeqEntry + checkpoints) must be bit-exact"
    );

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    assert_eq!(reader.index_view().seq_dir().seq_lens().len(), 80);
    assert_eq!(reader.index_view().seq_dir().member_delta_lens().len(), 78);
    assert_eq!(reader.index_view().seq_dir().member_pct_id().len(), 78);
    assert_eq!(reader.index_view().seq_dir().member_cov().len(), 78);
    assert_eq!(reader.index_view().seq_dir().checkpoints().len(), 5);
    for c_idx in 0..2u32 {
        for m_idx in 0..40u32 {
            let seq_id = SeqId::new(c_idx * 40 + m_idx).unwrap();
            assert_eq!(
                reader.index_view().cluster_id_for_seq(seq_id),
                ClusterId::new(c_idx)
            );
            assert_eq!(
                reader.decode_sequence(seq_id).unwrap(),
                expected[c_idx as usize][m_idx as usize]
            );
        }
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_workbench_viewport_and_differential_clade_entropy() {
    let temp_dir = std::env::temp_dir().join("pvault_workbench_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm, expected) = generate_stockholm_corpus(2, 240, 120);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();

    let vault_path = temp_dir.join("workbench.pvault");
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let cid = ClusterId::new(0).unwrap();

    let tax_human = TaxId::new(9606).unwrap();
    let pct_75 = Percentage::new(75).unwrap();
    let facet = ClusterFacetFilter {
        tax_ids: &[tax_human],
        pct_id: PercentageRange::new(pct_75, Percentage::FULL).unwrap(),
        ..Default::default()
    };
    let filtered_bm = reader.filter_cluster_members(cid, &facet).unwrap();
    assert!(!filtered_bm.is_empty());
    assert!(filtered_bm.len() < 240);

    let profile = reader
        .compute_filtered_column_profile(cid, Some(&filtered_bm))
        .unwrap();
    assert_eq!(profile.matched_seq_count, filtered_bm.len() as u32);
    assert_eq!(profile.columns.len(), 120);

    let motif = [
        Residue::L,
        Residue::A,
        Residue::A,
        Residue::G,
        Residue::A,
        Residue::S,
    ];
    for (col_idx, &expected_aa) in motif.iter().enumerate() {
        let stat = &profile.columns[col_idx];
        assert_eq!(stat.dominant_residue, expected_aa);
        assert!((stat.occupancy - 1.0).abs() < 1e-5);
        assert!(stat.shannon_entropy_bits.abs() < 1e-5);
        assert_eq!(
            stat.top_residues[0],
            LogoResidueCount {
                residue: expected_aa,
                count: profile.matched_seq_count,
            }
        );
    }

    let all_a3m = export_full_cluster_a3m(&reader, cid);
    assert_clade_profile_matches_brute_force(&profile, &filtered_bm, &all_a3m);

    let mut engineered_construct = expected[0][0].clone();
    engineered_construct[2] = Residue::W;

    let query = ViewportQuery {
        cluster_id: cid,
        filtered_seqs: Some(&filtered_bm),
        rows: RowWindow::from_raw(5, 20).unwrap(),
        cols: ColumnWindow::from_raw(CentroidPos(0), 40),
        pinned_query: Some(&engineered_construct),
        clade_profile: Some(&profile),
    };
    let tile = reader.reconstruct_cluster_viewport(&query).unwrap();

    assert_eq!(tile.total_matched_seqs, filtered_bm.len() as u32);
    assert_eq!(tile.member_rows.len(), 20);
    assert_eq!(tile.cols.start, CentroidPos(0));
    assert_eq!(tile.cols.end_exclusive(), 40);
    assert!(
        tile.construct_violations.iter().any(|v| {
            v.centroid_col == CentroidPos(2)
                && v.conserved_residue == Residue::A
                && v.defect
                    == ConstructDefect::Substituted {
                        query_pos: QueryPos(2),
                        actual: Residue::W,
                    }
        }),
        "Expected ConstructViolation at conserved column 2"
    );

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_lookup_zero_perm_and_filtered_sliced_msa_export() {
    let temp_dir = std::env::temp_dir().join("pvault_lookup_export_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm, expected) = generate_stockholm_corpus(2, 32, 60);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    let vault_path = temp_dir.join("lookup_export.pvault");
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();

    let target_acc = format!("SEQ_0001_0005/1-{}", expected[1][5].len());
    let exact_hits = reader
        .lookup_sequences(LookupQuery::ExactAccession(&target_acc))
        .unwrap();
    assert_eq!(exact_hits.len(), 1);
    assert_eq!(exact_hits[0].seq_id, SeqId::new(37).unwrap());
    assert_eq!(exact_hits[0].cluster_id, ClusterId::new(1).unwrap());
    assert_eq!(exact_hits[0].family_name.as_deref(), Some("PF00002"));
    assert_eq!(exact_hits[0].residues, expected[1][5]);
    assert_eq!(
        reader
            .metadata()
            .get_accession(SeqId::new(37).unwrap())
            .unwrap(),
        target_acc
    );
    assert!(
        reader
            .metadata()
            .accession_rank(SeqId::new(37).unwrap())
            .is_some()
    );

    let prefix_hits = reader
        .lookup_sequences(LookupQuery::AccessionPrefix {
            prefix: "SEQ_0001_001",
            limit: NonZeroU32::new(5).unwrap(),
        })
        .unwrap();
    assert_eq!(prefix_hits.len(), 5);

    let cid1 = reader
        .resolve_cluster(ClusterSelector::ByFamily("pf00002"))
        .unwrap();
    assert_eq!(cid1, ClusterId::new(1).unwrap());

    let tax_human = TaxId::new(9606).unwrap();
    let cols = ColumnWindow::from_raw(CentroidPos(0), 6).unwrap();
    let export_q = MsaExportQuery {
        cluster_id: ClusterId::new(0).unwrap(),
        mode: MsaProjectionMode::CentroidAnchored,
        filter: ClusterFacetFilter {
            tax_ids: &[tax_human],
            pct_id: PercentageRange::new(Percentage::new(70).unwrap(), Percentage::FULL).unwrap(),
            ..Default::default()
        },
        cols: Some(cols),
        max_rows: NonZeroU32::new(4),
        header_format: MsaHeaderFormat::OrdinalSeqId,
    };
    let exported = reader.export_cluster_a3m(&export_q).unwrap();
    assert_eq!(exported.len(), 4);
    for row in &exported {
        assert_eq!(row.as_str(), "LAAGAS");
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

fn assert_clade_profile_matches_brute_force(
    profile: &CladeConservationProfile,
    filtered_bm: &roaring::RoaringBitmap,
    all_a3m: &[AlignedA3mRow],
) {
    let mut brute_counts = vec![[0u32; Residue::COUNT]; profile.columns.len()];
    for row in all_a3m {
        if !filtered_bm.contains(row.seq_id.get()) {
            continue;
        }
        let mut c = 0usize;
        for &b in &row.a3m_ascii {
            if b == b'-' {
                c += 1;
            } else if b.is_ascii_uppercase() {
                let r = Residue::from_ascii(b).unwrap();
                brute_counts[c][r.as_usize()] += 1;
                c += 1;
            }
        }
    }
    for (c, brute_col) in brute_counts.iter().enumerate() {
        let max_brute = *brute_col.iter().max().unwrap();
        assert_eq!(
            profile.columns[c].top_residues[0].count, max_brute,
            "Differential prefix-sum top residue count mismatch at col {c}"
        );
    }
}

#[test]
fn test_phase2_invariants_singleton_split_soa_5bit_and_prose_desc() {
    use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
    use pvault_ingest::a3m_ingest::{IngestFormat, IngestSource, ingest_from_source};
    use pvault_query::service::{FilterExpr, FilterPageRequest, MetadataFilterSpec, VaultService};
    use pvault_storage::format::PVAULT_MAGIC;

    let tmp = tempfile::tempdir().unwrap();
    let a3m_no_desc = tmp.path().join("no_desc.a3m");
    // 2 singletons with zero prose descriptions (NUL-delimited A3M blocks)
    fs::write(
        &a3m_no_desc,
        b">SP_SINGLE_1\nACDEFGHIKLMNPQRSTVWY\n\0>SP_SINGLE_2\nMKTLLLTLVVVTIVCLDLGYT\n",
    )
    .unwrap();

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let source = IngestSource::resolve(&a3m_no_desc, IngestFormat::A3m, None, None).unwrap();
    let count = ingest_from_source(&source, |c| writer.add_cluster(c)).unwrap();
    assert_eq!(count, 2);

    let vault_dir = tmp.path().join("no_desc_vault");
    fs::create_dir_all(&vault_dir).unwrap();
    let core_p1d = vault_dir.join("core.p1d");
    writer.finish(&core_p1d).unwrap();

    // INV-P2-ENVELOPE: core.p1d exists in directory bundle, starts with PVAULT20, and dataset_uuid is non-zero
    assert!(core_p1d.is_file());
    assert!(vault_dir.join("core.pvpack").is_file());
    let raw_p1d = fs::read(&core_p1d).unwrap();
    assert_eq!(&raw_p1d[0..8], &PVAULT_MAGIC);

    // LocalMmapStorage::open accepts either the directory bundle `vault_dir` or `core_p1d` directly
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_dir).unwrap()).unwrap());
    let view = reader.index_view();
    let hdr = *view.header();
    assert_ne!(hdr.dataset_uuid, [0u8; 16]);
    // INV-P2-SINGLETON-SPLIT: both clusters are singletons => num_multi_clusters == 0, multi_member_seq_end == 0
    assert_eq!(hdr.num_clusters, 2);
    assert_eq!(hdr.num_multi_clusters, 0);
    assert_eq!(hdr.multi_member_seq_end, 0);
    assert_eq!(hdr.num_seqs, 2);
    assert_eq!(view.clusters().len(), 0);
    assert_eq!(view.seq_dir().member_delta_lens().len(), 0);
    // INV-P2-5BIT-SEQ: 0 bytes of entropy in CanonicalSeqArena for singletons
    let expected_5bit_bytes = (20usize * 5).div_ceil(8) + (21usize * 5).div_ceil(8);
    assert_eq!(hdr.centroid_aa_bytes as usize, expected_5bit_bytes);
    // INV-P2-PROSE-DESC: 0 header page bytes and 0 page_offsets emitted when descriptions are empty
    assert!(reader.metadata().page_arena_relative_span().is_empty());
    assert_eq!(reader.metadata().header_page_dir_count(), 0);
    assert_eq!(
        reader
            .metadata()
            .get_accession(SeqId::new(0).unwrap())
            .unwrap(),
        "SP_SINGLE_1"
    );
    assert_eq!(
        reader
            .metadata()
            .get_accession(SeqId::new(1).unwrap())
            .unwrap(),
        "SP_SINGLE_2"
    );
    assert_eq!(
        reader
            .metadata()
            .get_header(SeqId::new(0).unwrap())
            .unwrap(),
        ("SP_SINGLE_1".to_owned(), String::new())
    );

    // INV-P2-SOA-SIMD: SoaBiophysView evaluates 14-column planar u8 metrics
    let soa = reader.soa_biophys().expect("Expected SoaBiophysView");
    assert_eq!(soa.num_seqs(), 2);
    assert_eq!(soa.num_multi_clusters(), 0); // 0 multi-clusters => 0 cluster biophys zones
    assert_eq!(soa.cluster_zone(0), None);
    assert!(
        reader
            .cluster_biophys_zone_at(ClusterId::new(0).unwrap())
            .is_some()
    );
    let bq = CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
        (1500.0..=3500.0).contains(&mw)
    });
    assert_eq!(
        soa.evaluate_chunk64(core::slice::from_ref(&bq), view.seq_dir().seq_lens(), 0, 2),
        0b11
    );

    let svc = VaultService::new(Arc::clone(&reader));
    let spec = MetadataFilterSpec {
        expr: FilterExpr::parse("cys <= 2 AND gravy >= -2.0").unwrap(),
        page: FilterPageRequest::default(),
    };
    let bm2 = svc.resolve_candidate_bitmap(&spec).unwrap().unwrap();
    assert!(bm2.contains(0));
    assert!(bm2.contains(1));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end integration test for unified multi-tier Pfam Stockholm ingest and .pdom sidecar"
)]
fn test_phase2_unified_pfam_multitier_ingest_and_dom_sidecar() {
    use pvault_core::types::PfamTier;
    use pvault_ingest::a3m_ingest::{IngestFormat, IngestSource, ingest_from_source_into_writer};
    use pvault_query::service::{FilterExpr, FilterPageRequest, MetadataFilterSpec, VaultService};

    let tmp = tempfile::tempdir().unwrap();
    let seed_path = tmp.path().join("Pfam-A.seed");
    let rp15_path = tmp.path().join("Pfam-A.rp15");
    let rp35_path = tmp.path().join("Pfam-A.rp35");

    // Family PF00001 present across Seed, Rp15, and Rp35 with overlapping and distinct members;
    // Family PF00002 has only 1 member in Rp35 AND appears BEFORE PF00001 in Rp35 (testing out-of-order family joining!).
    fs::write(
        &seed_path,
        "# STOCKHOLM 1.0\n#=GF AC PF00001.24\nP11111/1-20 ACDEFGHIKLMNPQRSTVWY\nP22222/5-24 ACDEFGHIKLMNPQRSTVWF\n//\n",
    )
    .unwrap();
    fs::write(
        &rp15_path,
        "# STOCKHOLM 1.0\n#=GF AC PF00001.24\nP11111/1-20 ACDEFGHIKLMNPQRSTVWY\nP33333/10-29 ACDEFGHIKLMNPQRSTVWW\n//\n",
    )
    .unwrap();
    fs::write(
        &rp35_path,
        "# STOCKHOLM 1.0\n#=GF AC PF00002.10\nQ99999/1-16 MKTLLLTLVVVTIVCL\n//\n\
         # STOCKHOLM 1.0\n#=GF AC PF00001.24\nP11111/1-20 ACDEFGHIKLMNPQRSTVWY\nP33333/10-29 ACDEFGHIKLMNPQRSTVWW\nP44444/2-21 ACDEFGHIKLMNPQRSTVWA\n//\n",
    )
    .unwrap();

    let input_paths = [seed_path, rp15_path, rp35_path];
    let source =
        IngestSource::resolve_multi(&input_paths, IngestFormat::Stockholm, None, None).unwrap();

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let cluster_count = ingest_from_source_into_writer(&source, &mut writer).unwrap();
    assert_eq!(cluster_count, 2);

    let vault_dir = tmp.path().join("pfam_a.pvault");
    writer.finish(&vault_dir).unwrap();

    // Verify companion .pdom sidecar exists alongside the vault
    let dom_path = pvault_storage::format::dom_sidecar_companion_path(&vault_dir);
    assert!(dom_path.is_file());

    let shared_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_dir).unwrap()).unwrap());
    let hdr = *shared_reader.index_view().header();
    // PF00001 has 4 deduplicated members (multi-cluster 0, Range A: seq_ids 0..4)
    // PF00002 has 1 member (singleton cluster 1, Range B: seq_id 4)
    assert_eq!(hdr.num_clusters, 2);
    assert_eq!(hdr.num_multi_clusters, 1);
    assert_eq!(hdr.multi_member_seq_end, 4);
    assert_eq!(hdr.num_seqs, 5);
    // Stockholm without #=GS DE has 0 prose descriptions => 0 header page bytes and 0 page_offsets
    assert!(
        shared_reader
            .metadata()
            .page_arena_relative_span()
            .is_empty()
    );
    assert_eq!(shared_reader.metadata().header_page_dir_count(), 0);
    let dom = shared_reader
        .domain_sidecar()
        .expect("Expected .pdom sidecar");
    assert_eq!(dom.domain_bounds().len(), 5);
    assert_eq!(dom.family_ids().len(), 5);
    assert_eq!(
        dom.domain_bounds_for_seq(SeqId::new(0).unwrap())
            .map(|(s, e)| (s.get(), e.get())),
        Some((1, 20))
    );
    assert_eq!(
        dom.domain_bounds_for_seq(SeqId::new(4).unwrap())
            .map(|(s, e)| (s.get(), e.get())),
        Some((1, 16))
    );

    let base_svc = VaultService::new(Arc::clone(&shared_reader));
    let eval_where = |clause: &str| {
        base_svc
            .resolve_candidate_bitmap(&MetadataFilterSpec {
                expr: FilterExpr::parse(clause).unwrap(),
                page: FilterPageRequest::default(),
            })
            .unwrap()
            .unwrap()
    };

    // Check tier bitmasks via WHERE clause
    let seed_bm = eval_where("tier = 'seed'");
    assert_eq!(seed_bm.len(), 2); // P11111/1-20 and P22222/5-24

    let rp15_bm = eval_where("tier = 'rp15'");
    assert_eq!(rp15_bm.len(), 2); // P11111/1-20 and P33333/10-29

    let rp35_bm = eval_where("tier = 'rp35'");
    assert_eq!(rp35_bm.len(), 4); // P11111, P33333, P44444, and Q99999

    let seed_or_rp15 = eval_where("tier IN ('seed', 'rp15')");
    assert_eq!(seed_or_rp15.len(), 3); // P11111, P22222, P33333

    let not_seed = eval_where("tier != 'seed'");
    assert_eq!(not_seed.len(), 3); // P33333, P44444, Q99999

    let dom_view = shared_reader.domain_sidecar().unwrap();
    assert_eq!(dom_view.tier_bitmap(PfamTier::Seed).len(), 2);
    assert_eq!(dom_view.tier_bitmap(PfamTier::Rp15).len(), 2);
    assert_eq!(dom_view.tier_bitmap(PfamTier::Rp35).len(), 4);

    // Verify VaultService virtual vault alias resolution (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`)
    let (alias_parent, alias_tier) =
        VaultService::<LocalMmapStorage>::parse_pfam_tier_vault_alias("pfam_a_seed").unwrap();
    assert_eq!(alias_parent, "pfam_a.pvault");
    assert_eq!(alias_tier, PfamTier::Seed);
    let seed_svc = base_svc.clone().with_pfam_tier(alias_tier).unwrap();
    let seed_report = seed_svc
        .filter_metadata_with_summary(&MetadataFilterSpec {
            expr: FilterExpr::parse("len >= 10").unwrap(),
            page: FilterPageRequest::default(),
        })
        .unwrap();
    assert_eq!(seed_report.summary.matched_seq_count, 2);

    // Verify Range B singleton cluster (ClusterId(1)) reconstructs and exports identically to multi-clusters
    let cid_pf2 = shared_reader
        .resolve_cluster(ClusterSelector::ByFamily("PF00002"))
        .unwrap();
    assert_eq!(cid_pf2, ClusterId::new(1).unwrap());
    let rows_pf2 = export_full_cluster_a3m(&shared_reader, cid_pf2);
    assert_eq!(rows_pf2.len(), 1);
    assert_eq!(rows_pf2[0].seq_id, SeqId::new(4).unwrap());
    assert_eq!(rows_pf2[0].a3m_ascii, b"MKTLLLTLVVVTIVCL");

    // Verify tampering with dom.pdom dataset_uuid or payload fails CRC32C/FK verification
    drop(seed_svc);
    drop(base_svc);
    drop(shared_reader);
    let mut dom_bytes = fs::read(&dom_path).unwrap();
    dom_bytes[24] ^= 0xFF; // corrupt parent_dataset_uuid
    fs::write(&dom_path, &dom_bytes).unwrap();
    assert!(LocalMmapStorage::open(&vault_dir).is_err());
}
