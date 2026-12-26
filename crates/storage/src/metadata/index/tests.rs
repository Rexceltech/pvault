use super::*;
use crate::metadata::{META_FLAG_ACC_TRIGRAM_BLOOM, META_FLAG_PAGE_TRIGRAM_BLOOM};

#[test]
fn test_bitmap_cache_key_niche_and_zero_id_support() {
    assert_eq!(core::mem::size_of::<Option<BitmapCacheKey>>(), 8);
    let tax0 = TaxId::new(0).expect("TaxId(0) is valid NonMaxU32");
    let fam0 = FamilyId::new(0).expect("FamilyId(0) is valid NonMaxU32");
    let kt0 = BitmapCacheKey::for_tax(tax0);
    let kf0 = BitmapCacheKey::for_family(fam0);
    assert_ne!(kt0, kf0);

    let cache = BoundedBitmapCache::new();
    let mut bm = RoaringBitmap::new();
    bm.insert(42);
    cache.insert(kt0, Arc::new(bm.clone()));
    assert!(cache.get(kf0).is_none());
    let hit = cache.get(kt0).expect("cached tax0");
    assert_eq!(hit.as_ref(), &bm);
}

#[test]
fn test_roaring_serialized_cardinality_header_only_parity() -> anyhow::Result<()> {
    let mut cases: Vec<RoaringBitmap> = Vec::new();
    // 1. Empty bitmap
    cases.push(RoaringBitmap::new());
    // 2. Single array container
    let mut arr_bm = RoaringBitmap::new();
    arr_bm.insert(7);
    arr_bm.insert(1024);
    cases.push(arr_bm);
    // 3. Dense bitset container (> 4,096 elements in chunk 0)
    let mut bitset_bm = RoaringBitmap::new();
    for i in 0..5000u32 {
        bitset_bm.insert(i * 2);
    }
    cases.push(bitset_bm);
    // 4. Multi-container mixed array + bitset across > 4 chunks (NO_OFFSET_THRESHOLD)
    let mut multi_bm = RoaringBitmap::new();
    multi_bm.insert_range(100..60_000);
    for chunk in 1..10u32 {
        multi_bm.insert(chunk * 65_536 + chunk);
    }
    cases.push(multi_bm);

    let mut buf = Vec::new();
    for bm in &cases {
        buf.clear();
        bm.serialize_into(&mut buf)?;
        assert_eq!(
            roaring_serialized_cardinality_header_only(&buf),
            Some(bm.len()),
            "Header cardinality mismatch for len={}",
            bm.len()
        );
        assert_eq!(roaring_serialized_cardinality(&buf), Some(bm.len()));
    }
    assert_eq!(roaring_serialized_cardinality_header_only(&[]), None);
    assert_eq!(roaring_serialized_cardinality_header_only(&[0, 1, 2]), None);
    Ok(())
}

#[test]
fn test_roaring_view_parity_all_containers_and_runs() -> anyhow::Result<()> {
    use pvault_core::roaring_view::RoaringView;

    let mut cases: Vec<RoaringBitmap> = Vec::new();
    cases.push(RoaringBitmap::new());

    // Single array container (< 4 containers)
    let mut small_arr = RoaringBitmap::new();
    small_arr.extend([3, 17, 1024, 65_535]);
    cases.push(small_arr);

    // Dense bitset container (> 4096 elems)
    let mut bitset = RoaringBitmap::new();
    for i in 0..5000u32 {
        bitset.insert(i * 2);
    }
    cases.push(bitset);

    // Run-compressed < 4 containers (NO_OFFSET_THRESHOLD path)
    let mut run_small = RoaringBitmap::new();
    run_small.insert_range(100..60_000);
    run_small.insert_range(70_000..70_500);
    run_small.optimize();
    cases.push(run_small);

    // Mixed Array + Bitset + Run across >= 4 containers
    let mut mixed = RoaringBitmap::new();
    mixed.insert_range(10..50_000);
    for i in 0..4500u32 {
        mixed.insert(65_536 + i * 3);
    }
    for c in 2..12u32 {
        mixed.insert(c * 65_536 + c * 17);
    }
    mixed.optimize();
    cases.push(mixed);

    // Non-run version of mixed
    let mut mixed_nonrun = cases.last().expect("mixed").clone();
    mixed_nonrun.remove_run_compression();
    cases.push(mixed_nonrun);

    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(cases.len());
    for bm in &cases {
        let mut buf = Vec::new();
        bm.serialize_into(&mut buf)?;
        bufs.push(buf);
    }

    for (i, (bm_a, buf_a)) in cases.iter().zip(bufs.iter()).enumerate() {
        let view_a = RoaringView::parse(buf_a).expect("parse view_a");
        assert_eq!(view_a.len(), bm_a.len(), "len mismatch on case {i}");
        assert_eq!(view_a.is_empty(), bm_a.is_empty());

        for probe in [
            0u32, 3, 17, 100, 1024, 59_999, 65_535, 65_536, 70_250, 500_000,
        ] {
            assert_eq!(
                view_a.contains(probe),
                bm_a.contains(probe),
                "contains({probe}) mismatch on case {i}"
            );
        }

        for (j, (bm_b, buf_b)) in cases.iter().zip(bufs.iter()).enumerate() {
            let view_b = RoaringView::parse(buf_b).expect("parse view_b");
            assert_eq!(
                view_a.intersection_len(&view_b),
                bm_a.intersection_len(bm_b),
                "intersection_len mismatch for ({i}, {j})"
            );
        }
    }
    Ok(())
}

#[test]
fn test_roaring_serialized_has_key_in_range() -> anyhow::Result<()> {
    let mut bm = RoaringBitmap::new();
    // Insert elements in container keys 2, 5, and 12
    bm.insert(2 * 65_536 + 10);
    bm.insert(5 * 65_536 + 999);
    bm.insert(12 * 65_536 + 42);
    let mut buf = Vec::new();
    bm.serialize_into(&mut buf)?;

    assert!(!roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 0,
            max_key: 1
        }
    ));
    assert!(roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 1,
            max_key: 2
        }
    ));
    assert!(!roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 3,
            max_key: 4
        }
    ));
    assert!(roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 4,
            max_key: 6
        }
    ));
    assert!(!roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 6,
            max_key: 11
        }
    ));
    assert!(roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 12,
            max_key: 12
        }
    ));
    assert!(!roaring_serialized_has_key_in_range(
        &buf,
        RoaringKeyRange {
            min_key: 13,
            max_key: 20
        }
    ));
    // Unrecognized header conservatively returns true
    assert!(roaring_serialized_has_key_in_range(
        &[0, 1],
        RoaringKeyRange {
            min_key: 0,
            max_key: 0
        }
    ));
    Ok(())
}

fn build_synthetic_test_pvtax() -> anyhow::Result<Arc<crate::taxonomy::TaxPvtaxView>> {
    use crate::format::IntegrityPolicy;
    use crate::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
2\t|\t1\t|\tsuperkingdom\t|\n\
562\t|\t2\t|\tspecies\t|\n\
83333\t|\t562\t|\tstrain\t|\n\
2759\t|\t1\t|\tsuperkingdom\t|\n\
4932\t|\t2759\t|\tspecies\t|\n\
559292\t|\t4932\t|\tstrain\t|\n\
40674\t|\t2759\t|\tclass\t|\n\
9606\t|\t40674\t|\tspecies\t|\n\
10090\t|\t40674\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
4932\t|\tSaccharomyces cerevisiae\t|\t\t|\tscientific name\t|\n\
559292\t|\tSaccharomyces cerevisiae S288C\t|\t\t|\tscientific name\t|\n\
40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
    )?;

    let source = TaxonomyInputSource::detect(&taxdump_dir)?;
    let pvtax_path = tmp.path().join("tax.pvtax");
    let _ = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01")?;
    Ok(Arc::new(TaxPvtaxView::open(
        &pvtax_path,
        IntegrityPolicy::VerifyAllCrc32c,
    )?))
}

#[test]
fn test_rm101_dfs_rank_ordered_tax_and_rm103_species_lut() -> anyhow::Result<()> {
    use crate::metadata::{CsrStringSpool, StreamingMetadataBuilder};
    use crate::taxonomy::CladeSelector;

    let pvtax = build_synthetic_test_pvtax()?;

    let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
    builder.set_taxonomy_fallback(Arc::clone(&pvtax));
    let entries = [
        ("P001_ECOLI", "OS=Escherichia coli K-12 OX=83333", 83_333u32),
        (
            "P002_YEAST",
            "OS=Saccharomyces cerevisiae S288C OX=559292",
            559_292u32,
        ),
        ("P003_HUMAN", "OS=Homo sapiens OX=9606", 9_606u32),
        ("P004_MOUSE", "OS=Mus musculus OX=10090", 10_090u32),
        ("P005_ECOLI", "OS=Escherichia coli OX=562", 562u32),
    ];
    for (acc, desc, raw_tax) in entries {
        builder.push_sequence(acc, desc, TaxId::new(raw_tax), None, 120)?;
    }
    let mut raw_sec4 = builder.finish(CsrStringSpool::new())?;

    // Open WITHOUT attaching `pvtax` first to verify persisted `tax_rank_to_species_id` (`RM-103`)
    // and `tax_dir_dfs_ranks` (`RM-101`).
    let idx_no_pvtax = MetadataIndex::from_bytes(&raw_sec4)?;
    assert!(idx_no_pvtax.has_dfs_rank_ordered_tax());
    assert!(idx_no_pvtax.has_tax_species_lut());
    assert_eq!(
        idx_no_pvtax.meta_flags(),
        META_FLAG_ACC_TRIGRAM_BLOOM
            | META_FLAG_PAGE_TRIGRAM_BLOOM
            | META_FLAG_DFS_RANK_ORDERED_TAX
            | META_FLAG_TAX_SPECIES_LUT
    );

    // RM-103: `species_tax_id_for_seq` normalizes strains 83333 -> 562 and 559292 -> 4932 in O(1)
    // directly from Section 4's `tax_rank_to_species_id` LUT (0 parent hops, no pvtax required!).
    assert_eq!(
        idx_no_pvtax
            .species_tax_id_for_seq(SeqId::new(0).expect("s0"))
            .map(TaxId::get),
        Some(562)
    );
    assert_eq!(
        idx_no_pvtax
            .species_tax_id_for_seq(SeqId::new(1).expect("s1"))
            .map(TaxId::get),
        Some(4932)
    );
    assert_eq!(
        idx_no_pvtax
            .species_tax_id_for_seq(SeqId::new(2).expect("s2"))
            .map(TaxId::get),
        Some(9606)
    );
    assert_eq!(
        idx_no_pvtax
            .species_tax_id_for_seq(SeqId::new(3).expect("s3"))
            .map(TaxId::get),
        Some(10090)
    );

    // Attach `pvtax` and verify RM-101 `tax_dir_rank_range` and `eval_clade_bitmap`.
    let idx = idx_no_pvtax.with_taxonomy(Arc::clone(&pvtax));
    let (_, mammalia_euler, _) = pvtax
        .resolve_clade(&CladeSelector::ByName("Mammalia".to_string()))
        .expect("Mammalia clade");
    let mammalia_range = idx
        .tax_dir_rank_range(mammalia_euler.start.get(), mammalia_euler.end.get())
        .expect("DfsRank range");
    assert_eq!(mammalia_range.len(), 2);

    let mammalia_bm = idx.eval_clade_bitmap(&CladeSelector::ByName("Mammalia".to_string()))?;
    let mammalia_seqs: Vec<u32> = mammalia_bm.iter().collect();
    assert_eq!(mammalia_seqs, vec![2, 3]);

    let iters = 100_000u128;
    let s0 = SeqId::new(0).expect("s0");
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(idx.species_tax_id_for_seq(s0));
    }
    let rm103_ps = (t0.elapsed().as_nanos() * 1_000) / iters;
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(
            idx.tax_dir_rank_range(mammalia_euler.start.get(), mammalia_euler.end.get()),
        );
    }
    let rm101_ps = (t1.elapsed().as_nanos() * 1_000) / iters;
    println!(
        "[BENCH RM-103/RM-101] species_tax_id_for_seq: {rm103_ps} ps/call | tax_dir_rank_range: {rm101_ps} ps/call"
    );

    // Verify point lookups (`bitmap_for_tax` and `tax_organism_name`) across non-monotonic raw TaxIds.
    for (expected_seq, raw_tax, expected_org) in [
        (0u32, 83_333u32, "Escherichia coli K-12"),
        (1u32, 559_292u32, "Saccharomyces cerevisiae S288C"),
        (2u32, 9_606u32, "Homo sapiens"),
        (3u32, 10_090u32, "Mus musculus"),
        (4u32, 562u32, "Escherichia coli"),
    ] {
        let tid = TaxId::new(raw_tax).expect("tid");
        let bm = idx.bitmap_for_tax(tid).expect("bitmap_for_tax");
        assert!(bm.contains(expected_seq));
        assert_eq!(idx.tax_organism_name(tid), Some(expected_org));
    }

    // Verify reserved high bits `0xC0` in `fam_mode_byte` (`bytes[5]`) fail closed.
    raw_sec4[5] |= 0x80;
    assert!(MetadataIndex::from_bytes(&raw_sec4).is_err());
    Ok(())
}

#[test]
fn test_rm99_rm100_accession_and_page_trigram_bloom_scans() -> anyhow::Result<()> {
    use crate::metadata::{
        CsrStringSpool, HeaderPageCodec, META_FLAG_ACC_TRIGRAM_BLOOM, META_FLAG_PAGE_TRIGRAM_BLOOM,
        StreamingMetadataBuilder, ascii_upper_trigram_mask_64, ascii_upper_trigram_mask_256,
    };

    assert_eq!(ascii_upper_trigram_mask_64(b"AB"), 0);
    assert_eq!(
        ascii_upper_trigram_mask_64(b"kin"),
        ascii_upper_trigram_mask_64(b"KIN")
    );
    assert!(ascii_upper_trigram_mask_256(b"ab").is_zero());
    let mask_kinase = ascii_upper_trigram_mask_256(b"kinase");
    let mask_upper = ascii_upper_trigram_mask_256(b"KINASE");
    assert_eq!(mask_kinase, mask_upper);
    assert!(!mask_kinase.is_zero());

    // Build a 300-sequence metadata index where:
    // - Page 0 (0..128) has all empty descriptions (exercises leading_empty_page_count backfill!)
    // - Page 1 (128..256) has descriptions on a few slots including Tax= and RepID= sentinels
    // - Page 2 (256..300) has distinct descriptions
    let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
    for i in 0..300u32 {
        let acc = if i == 42 {
            "UniRef100_P00533_HUMAN".to_string()
        } else if i == 199 {
            "sp|Q9Y6K9|IKKA_HUMAN".to_string()
        } else {
            format!("A0A{i:05}_ECOLI")
        };
        let desc = if i < 128 {
            ""
        } else if i == 150 {
            "Epidermal growth factor receptor tyrosine kinase n=1 Tax=Homo sapiens TaxID=9606 RepID=P00533_HUMAN"
        } else if i == 275 {
            "ATP-dependent DNA helicase RecQ"
        } else {
            "Uncharacterized cytosolic protein"
        };
        let tid = if i == 150 { TaxId::new(9606) } else { None };
        builder.push_sequence(&acc, desc, tid, None, 120)?;
    }

    let raw_bytes = Bytes::from(builder.finish(CsrStringSpool::new())?);
    let idx = MetadataIndex::from_owned_bytes(raw_bytes)?;
    assert_ne!(idx.meta_flags() & META_FLAG_ACC_TRIGRAM_BLOOM, 0);
    assert_ne!(idx.meta_flags() & META_FLAG_PAGE_TRIGRAM_BLOOM, 0);
    assert_eq!(idx.header_page_count(), 3);
    // Page 0 was all empty, so its 256-bit trigram Bloom must be ZERO
    assert!(idx.page_trigram_bloom(0).is_zero());
    assert!(!idx.page_trigram_bloom(1).is_zero());
    assert!(!idx.page_trigram_bloom(2).is_zero());

    // RM-99: scan_accession_contains (case-insensitive, >=3 and <3 needles)
    let acc_hits = idx.scan_accession_contains("p00533");
    assert_eq!(acc_hits.iter().collect::<Vec<u32>>(), vec![42]);
    let ikka_hits = idx.scan_accession_contains("ikka_hum");
    assert_eq!(ikka_hits.iter().collect::<Vec<u32>>(), vec![199]);

    // RM-100: scan_description_contains (including expanded Tax=Homo sapiens and RepID=)
    let kinase_hits = idx.scan_description_contains("tyrosine kinase")?;
    assert_eq!(kinase_hits.iter().collect::<Vec<u32>>(), vec![150]);
    let sapiens_hits = idx.scan_description_contains("homo sapiens")?;
    assert_eq!(sapiens_hits.iter().collect::<Vec<u32>>(), vec![150]);
    let helicase_hits = idx.scan_description_contains("helicase recq")?;
    assert_eq!(helicase_hits.iter().collect::<Vec<u32>>(), vec![275]);
    let none_hits = idx.scan_description_contains("nonexistent_trigram_xyz")?;
    assert!(none_hits.is_empty());
    Ok(())
}

#[test]
fn test_rm99_rm100_bloom_pruning_benchmark() -> anyhow::Result<()> {
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};

    // Timing benchmark over 4,096 sequences (32 buckets x 128, 32 Zstd pages x 128)
    let mut bench_builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
    for i in 0..4_096u32 {
        let acc = if i == 2_048 {
            "UniRef100_P00533_HUMAN".to_string()
        } else {
            format!("A0A{:06X}_ECOLI", i.wrapping_mul(2_654_435_761) & 0xFF_FFFF)
        };
        let desc = if i == 2_048 {
            "Epidermal growth factor receptor tyrosine kinase"
        } else {
            "Uncharacterized conserved bacterial membrane protein"
        };
        bench_builder.push_sequence(&acc, desc, None, None, 200)?;
    }
    let bench_idx =
        MetadataIndex::from_owned_bytes(Bytes::from(bench_builder.finish(CsrStringSpool::new())?))?;

    let t0 = std::time::Instant::now();
    let mut legacy_acc_hits = RoaringBitmap::new();
    for raw_id in 0..bench_idx.num_seqs() {
        if let Some(sid) = SeqId::new(raw_id)
            && let Ok(a) = bench_idx.get_accession(sid)
            && a.to_ascii_uppercase().contains("P00533")
        {
            legacy_acc_hits.insert(raw_id);
        }
    }
    let legacy_acc_us = t0.elapsed().as_micros();

    let t1 = std::time::Instant::now();
    let bloom_acc_hits = bench_idx.scan_accession_contains("P00533");
    let bloom_acc_us = t1.elapsed().as_micros();
    assert_eq!(bloom_acc_hits, legacy_acc_hits);

    let t2 = std::time::Instant::now();
    let unpruned_desc_hits = bench_idx.scan_description_with_candidates(
        HeaderPageTrigramBloom256::ZERO,
        None,
        &[DescriptionScanTerm::contains_with_polarity(
            "TYROSINE KINASE",
            ScanTermPolarity::Positive,
        )],
    )?;
    let unpruned_desc_us = t2.elapsed().as_micros();

    let t3 = std::time::Instant::now();
    let bloom_desc_hits = bench_idx.scan_description_contains("tyrosine kinase")?;
    let bloom_desc_us = t3.elapsed().as_micros();
    assert_eq!(bloom_desc_hits, unpruned_desc_hits);
    eprintln!(
        "[BENCH RM-99/RM-100 4096 seqs] acc_legacy={legacy_acc_us}us vs acc_bloom={bloom_acc_us}us | desc_unpruned={unpruned_desc_us}us vs desc_bloom={bloom_desc_us}us"
    );

    Ok(())
}

#[test]
fn test_pod_section_span_slice_and_unaligned_get_pod() {
    let empty = PodSectionSpan::<u64>::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.slice(&[1, 2, 3, 4]).is_empty());
    assert_eq!(empty.get_pod(&[1, 2, 3, 4], 0), None);

    // 1-byte aligned LcpSkipLen slice
    let raw_lcp = [7u8, 12u8, 19u8];
    let lcp_span = PodSectionSpan::<LcpSkipLen>::new(0..3, 3);
    assert!(!lcp_span.is_empty());
    assert_eq!(lcp_span.len(), 3);
    assert_eq!(
        lcp_span.slice(&raw_lcp),
        &[LcpSkipLen(7), LcpSkipLen(12), LcpSkipLen(19)]
    );

    // Intentionally odd (1-byte shifted) offset for u64 to prove unaligned get_pod safety
    let mut unaligned_buf = vec![0xFFu8];
    unaligned_buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    unaligned_buf.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let u64_span = PodSectionSpan::<u64>::new(1..17, 2);
    assert_eq!(
        u64_span.get_pod(&unaligned_buf, 0),
        Some(0x0102_0304_0506_0708u64)
    );
    assert_eq!(
        u64_span.get_pod(&unaligned_buf, 1),
        Some(0x1122_3344_5566_7788u64)
    );
    assert_eq!(u64_span.get_pod(&unaligned_buf, 2), None);
}

#[test]
fn test_multi_key_ec_and_gene_prefix_bitmap_union_retains_overlapping_seq() -> anyhow::Result<()> {
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};

    let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
    builder.push_sequence(
        "SEQ0",
        "Kinase OS=Homo sapiens OX=9606 GN=BRCA1 EC=2.4.1.15",
        TaxId::new(9606),
        None,
        100,
    )?;
    builder.push_sequence(
        "SEQ1",
        "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16",
        TaxId::new(9606),
        None,
        100,
    )?;
    builder.push_sequence(
        "SEQ2",
        "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16",
        TaxId::new(9606),
        None,
        100,
    )?;
    let mut raw = builder.finish(CsrStringSpool::new())?;

    let mut bm_12 = Vec::new();
    RoaringBitmap::from_iter([1u32, 2u32]).serialize_into(&mut bm_12)?;
    let mut bm_01 = Vec::new();
    RoaringBitmap::from_iter([0u32, 1u32]).serialize_into(&mut bm_01)?;
    assert_eq!(bm_12.len(), bm_01.len());

    let mut patched = 0usize;
    for pos in 0..=raw.len().saturating_sub(bm_12.len()) {
        if raw[pos..pos + bm_12.len()] == bm_12[..] {
            raw[pos..pos + bm_01.len()].copy_from_slice(&bm_01);
            patched += 1;
        }
    }
    assert!(
        patched >= 2,
        "expected gene BRCA2 and EC 2.4.1.16 bitmaps to be patched, got {patched}"
    );

    let idx = MetadataIndex::from_owned_bytes(Bytes::from(raw))?;
    let ec_hits = idx.bitmap_for_ec_prefix("2.4", None);
    assert!(
        ec_hits.contains(0),
        "SeqId(0) indexed under both EC 2.4.1.15 and 2.4.1.16 must be retained"
    );
    assert_eq!(ec_hits.iter().collect::<Vec<_>>(), vec![0, 1]);

    let gene_hits = idx.bitmap_for_gene_prefix("BRCA", None);
    assert!(
        gene_hits.contains(0),
        "SeqId(0) indexed under both BRCA1 and BRCA2 must be retained"
    );
    assert_eq!(gene_hits.iter().collect::<Vec<_>>(), vec![0, 1]);

    // Whitespace-only, empty, and trailing-space accession prefixes must match literally (0 hits)
    assert!(idx.bitmap_for_accession_prefix(" ", None).is_empty());
    assert!(idx.bitmap_for_accession_prefix("", None).is_empty());
    assert!(idx.bitmap_for_accession_prefix("P00533 ", None).is_empty());
    Ok(())
}

#[test]
fn test_get_headers_batch_and_prefetch_parity_inline_and_external_pvpack() -> anyhow::Result<()> {
    use crate::backend::LocalMmapStorage;
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};
    use crate::reader::VaultReader;
    use crate::writer::{IngestCluster, IngestMember, VaultWriter};
    use pvault_core::types::{EntropyBin, Residue, SequenceTermini, TopologyMode};

    // 1. Inline MetadataIndex spanning 2 HeaderPages (160 sequences).
    let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
    for i in 0..160u32 {
        builder.push_sequence(
            &format!("ACC_{i:04}"),
            &format!("Enzyme {i} OS=Homo sapiens OX=9606 GN=GENE{i}"),
            TaxId::new(9606),
            None,
            40,
        )?;
    }
    let raw = builder.finish(CsrStringSpool::new())?;
    let inline_idx = MetadataIndex::from_owned_bytes(Bytes::from(raw))?;

    let probe_ids: Vec<SeqId> = [159u32, 3, 128, 3, 0, 127, 159, 9999]
        .into_iter()
        .filter_map(SeqId::new)
        .collect();
    assert!(inline_idx.get_headers_batch(&[]).is_empty());
    let single = inline_idx.get_headers_batch(&[probe_ids[0]]);
    assert_eq!(single.len(), 1);
    assert_eq!(
        single[0].as_ref().ok(),
        inline_idx.get_header(probe_ids[0]).as_ref().ok()
    );
    let batch_inline = inline_idx.get_headers_batch(&probe_ids);
    assert_eq!(batch_inline.len(), probe_ids.len());
    for (&sid, res) in probe_ids.iter().zip(batch_inline.iter()) {
        let expected = inline_idx.get_header(sid);
        assert_eq!(res.is_ok(), expected.is_ok());
        if let (Ok(got), Ok(exp)) = (res, expected) {
            assert_eq!(got, &exp);
        }
    }

    // 2. External `.pvpack` Zone-2 HeaderPages spanning 2 pages (150 sequences).
    let dir = tempfile::tempdir()?;
    let vault_path = dir.path().join("batch_headers.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let seq_len = u16::try_from(seq.len())?;
    for i in 0..150u32 {
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF{i:05}"),
            family_id_name: format!("FAM_{i}"),
            centroid: seq.clone(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            members: vec![IngestMember {
                accession: format!("EXT_{i:04}"),
                description: format!("External protein {i} OS=Escherichia coli OX=562"),
                tax_id: TaxId::new(562),
                seq_len,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
                termini: SequenceTermini::BOTH_INTACT,
                n_prefix: Vec::new(),
                c_suffix: Vec::new(),
                delta_from_centroid: None,
                pre_meta: None,
                pre_biophys: None,
                pre_biophys_overflow: None,
            }],
        })?;
    }
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let meta = reader.metadata();
    let ext_ids: Vec<SeqId> = [149u32, 128, 0, 127, 128, 10, 500]
        .into_iter()
        .filter_map(SeqId::new)
        .collect();
    let mut extents = Vec::new();
    meta.collect_header_page_extents(&ext_ids, &mut extents);
    assert_eq!(
        extents.len(),
        2,
        "150 seqs across pages 0 & 1 must yield 2 unique HeaderPage extents"
    );
    meta.prefetch_header_pages(&ext_ids);
    let batch_ext = meta.get_headers_batch(&ext_ids);
    assert_eq!(batch_ext.len(), ext_ids.len());
    for (&sid, res) in ext_ids.iter().zip(batch_ext.iter()) {
        let expected = meta.get_header(sid);
        assert_eq!(res.is_ok(), expected.is_ok());
        if let (Ok(got), Ok(exp)) = (res, expected) {
            assert_eq!(got, &exp);
        }
    }
    Ok(())
}
