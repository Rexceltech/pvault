use super::*;
use crate::a3m_ingest::cigar_encode::{
    build_cigar_batch_clusters_from_source, calibrate_tables_from_cigar_batch_range,
    encode_cigar_batch_directly_parallel,
};
use crate::a3m_ingest::quartet_types::{CorpusSeqSpan, QuartetCorpusLimits, SpanSlot};
use crate::a3m_ingest::record_source::{BatchRecordSource, InMemoryQuartetCorpus};
use core::num::NonZeroU16;
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::packed::pack_entropy_2bit;
use pvault_core::types::{EntropyBin, Residue, TaxId};

#[test]
fn test_singleton_and_multimember_cigar_batch_entropy_and_lpt_equivalence() -> anyhow::Result<()> {
    let mut corpus = InMemoryQuartetCorpus::new_empty(1024, 512, QuartetCorpusLimits::default());
    let seq0_bytes = b"ACDEFGHIKLMNPQRSTVWY";
    let seq1_bytes = b"ACDEFGHIKLMNPQRSTVWF";
    let seq2_bytes = b"MNPQRSTVWYACDEFGHIKL";

    for (mid, (acc, seq_b)) in [
        (10u32, ("UniRef100_P00001_ECOLI", seq0_bytes.as_slice())),
        (11u32, ("UniRef100_P00002_ECOLI", seq1_bytes.as_slice())),
        (20u32, ("UniRef100_P00003_HUMAN", seq2_bytes.as_slice())),
    ] {
        corpus.push_header(mid, acc, "Rep", TaxId::new(562))?;
        let offset = corpus.seq_arena.len() as u64;
        corpus
            .seq_arena
            .extend(seq_b.iter().filter_map(|&b| Residue::from_ascii(b)));
        let len = NonZeroU16::new(u16::try_from(seq_b.len())?).unwrap();
        let slot = SpanSlot::from_index(corpus.seq_spans.len())?;
        corpus.seq_spans.push(CorpusSeqSpan { offset, len });
        corpus.seq_index.insert(MemberSeqId(mid), slot);
    }

    let source = BatchRecordSource::InMemory {
        hdr_arena: &corpus.hdr_arena,
        hdr_spans: &corpus.hdr_spans,
        hdr_index: &corpus.hdr_index,
        seq_arena: &corpus.seq_arena,
        seq_spans: &corpus.seq_spans,
        seq_index: &corpus.seq_index,
        curated_sp_mode: pvault_storage::writer::CuratedSignalPeptideMode::Disabled,
    };
    assert_eq!(source.peek_seq_len(MemberSeqId(10)), Some(20));
    assert_eq!(source.peek_seq_len(MemberSeqId(20)), Some(20));

    // Build batch with Cluster 0 = singleton (mid 20) and Cluster 1 = 2-member (mid 10 + mid 11)
    let mut batch = CigarClusterBatch::new();
    // Cluster 0: singleton cid=20 (0 non-centroid rows)
    batch.finish_cluster(MemberSeqId(20));
    // Cluster 1: cid=10 with member mid=11 ("20M")
    let cigar = b"20M";
    let cigar_off = u32::try_from(batch.cigar_arena.len())?;
    batch.cigar_arena.extend_from_slice(cigar);
    batch.rows.push(CompactCigarRow {
        mid: MemberSeqId(11),
        cigar_offset: cigar_off,
        q_start: 0,
        t_start: 0,
        t_end: 19,
        cigar_len: NonZeroU16::new(3).unwrap(),
        _pad: 0,
    });
    batch.finish_cluster(MemberSeqId(10));

    let tables = FrozenStaticCdfTables::default_biological();
    let encoded = encode_cigar_batch_directly_parallel(&source, &batch, &tables)?;
    let built = build_cigar_batch_clusters_from_source(&source, &batch)?;
    assert_eq!(encoded.len(), 2);
    assert_eq!(built.len(), 2);

    // Singleton cluster (index 0): packed_centroid_ent is elided (0 bytes) on disk
    let singleton_built = built[0].as_ref().unwrap();
    assert!(encoded[0].packed_centroid_ent.is_empty());
    assert!(
        singleton_built
            .col_entropy_bins
            .iter()
            .all(|&b| b == EntropyBin::Conserved)
    );

    // Multi-member cluster (index 1): 19 conserved columns + 1 substituted column
    let multi_built = built[1].as_ref().unwrap();
    assert_eq!(
        encoded[1].packed_centroid_ent,
        pack_entropy_2bit(&multi_built.col_entropy_bins)
    );
    let expected_delta_rec = pvault_codec::delta_codec::encode_member_frame(
        &tables,
        &multi_built.centroid,
        &multi_built.col_entropy_bins,
        multi_built.members[1].pct_id_to_centroid,
        &multi_built.members[1].n_prefix,
        &multi_built.members[1].c_suffix,
        multi_built.members[1].delta_from_centroid.as_ref().unwrap(),
    )
    .unwrap();
    assert_eq!(encoded[1].cluster_delta_buf, expected_delta_rec);

    // Verify direct calibration parity against CorpusTrainer::observe_delta
    let cal_direct = calibrate_tables_from_cigar_batch_range(&source, &batch, 0, 2)?;
    let mut ref_trainer = CorpusTrainer::from_default_biological_priors(1);
    for c in built.iter().flatten() {
        for m in c.members.iter().skip(1) {
            if let Some(d) = &m.delta_from_centroid {
                ref_trainer.observe_delta(
                    &c.centroid,
                    &c.col_entropy_bins,
                    m.pct_id_to_centroid,
                    d,
                );
            }
        }
    }
    let cal_ref = ref_trainer.build();
    assert_eq!(
        bytemuck::bytes_of(&cal_direct),
        bytemuck::bytes_of(&cal_ref)
    );
    Ok(())
}

fn write_test_ffindex(
    dir: &std::path::Path,
    name: &str,
    records: &[(u32, &[u8])],
) -> anyhow::Result<()> {
    use std::io::Write as _;
    let mut data_f = std::fs::File::create(dir.join(name))?;
    let mut idx_f = std::fs::File::create(dir.join(format!("{name}.index")))?;
    let mut offset = 0u64;
    for &(id, payload) in records {
        data_f.write_all(payload)?;
        data_f.write_all(b"\n\0")?;
        let len = (payload.len() + 2) as u64;
        writeln!(idx_f, "{id}\t{offset}\t{len}")?;
        offset += len;
    }
    Ok(())
}

#[test]
fn test_exprofile_ffindex_quartet_in_memory_and_bucket_spool_bijection() -> anyhow::Result<()> {
    use crate::a3m_ingest::{
        ColabFoldQuartetLayout, IngestFormat, IngestSource,
        parse_colabfold_tsv_quartet_with_limits,
        quartet_types::{evict_source_test_read_guard, resolve_colabfold_tsv_quartet},
    };

    let _evict_read_guard = evict_source_test_read_guard();
    let dir = tempfile::tempdir()?;
    write_test_ffindex(
        dir.path(),
        "testdb_seq_h",
        &[
            (
                0,
                b"sp|P83570|GWA_SEPOF Neuropeptide GWa OS=Sepia officinalis OX=6610 PE=1 SV=1",
            ),
            (
                1,
                b"sp|P0DPR3|TRDD1_HUMAN T cell receptor delta diversity 1 OS=Homo sapiens PE=1 SV=1",
            ),
            (2, b"SRR5579871_1772 Metagenomic contig protein"),
        ],
    )?;
    write_test_ffindex(
        dir.path(),
        "testdb_seq",
        &[
            (0, b"ACDEFGHIKLMNPQRSTVWY"),
            (1, b"ACDEFGHIKLMNPQRSTVWF"),
            (2, b"MNPQRSTVWYACDEFGHIKL"),
        ],
    )?;
    // Profile 0 has centroid mid=2 (singleton); Profile 1 has centroid mid=0 + member mid=1
    write_test_ffindex(
        dir.path(),
        "testdb_aln",
        &[
            (0, b"2 40 1.00 1.0E-10 0 19 20 0 19 20 20M"),
            (
                1,
                b"0 40 1.00 1.0E-10 0 19 20 0 19 20 20M\n1 38 0.95 2.0E-9 0 19 20 0 19 20 20M",
            ),
        ],
    )?;
    std::fs::write(
        dir.path().join("testdb_mapping"),
        b"0\t6610\n1\t9606\n2\t0\n",
    )?;

    let resolved_dir = IngestSource::resolve(dir.path(), IngestFormat::Auto, None, None)?;
    assert_eq!(
        resolved_dir,
        IngestSource::ColabFoldTsv { path: dir.path() }
    );

    let quartet = resolve_colabfold_tsv_quartet(dir.path()).unwrap();
    assert!(matches!(
        quartet.layout(),
        ColabFoldQuartetLayout::ExprofileFfindex {
            tax_mapping: Some(_),
            ..
        }
    ));

    let mut in_mem_clusters = Vec::new();
    parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        dir.path(),
        QuartetCorpusLimits::default(),
        |c| {
            in_mem_clusters.push(c);
            Ok(())
        },
    )?;

    let mut spool_clusters = Vec::new();
    parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        dir.path(),
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 0,
            max_dense_mem_id: 0,
        },
        |c| {
            spool_clusters.push(c);
            Ok(())
        },
    )?;

    assert_eq!(in_mem_clusters.len(), 2);
    assert_eq!(spool_clusters.len(), 2);
    assert_eq!(in_mem_clusters[0].family_accession, "SRR5579871_1772");
    assert_eq!(in_mem_clusters[0].members[0].tax_id, None);
    assert_eq!(in_mem_clusters[1].family_accession, "sp|P83570|GWA_SEPOF");
    assert_eq!(in_mem_clusters[1].members[0].tax_id, TaxId::new(6610));
    // Member 1 lacked OX= in header, so TaxId(9606) was supplied by testdb_mapping!
    assert_eq!(in_mem_clusters[1].members[1].tax_id, TaxId::new(9606));
    assert_eq!(spool_clusters[1].members[1].tax_id, TaxId::new(9606));

    verify_binary_taxm_quartet_bijection(dir.path(), &quartet)
}

fn verify_binary_taxm_quartet_bijection(
    dir: &std::path::Path,
    quartet: &crate::a3m_ingest::ColabFoldTsvQuartet,
) -> anyhow::Result<()> {
    use crate::a3m_ingest::parse_colabfold_tsv_quartet_with_limits;
    let mut bin_map = Vec::with_capacity(24);
    for (mid, tid) in [(0u32, 6610u32), (1u32, 9606u32), (2u32, 0u32)] {
        bin_map.extend_from_slice(&mid.to_le_bytes());
        bin_map.extend_from_slice(&tid.to_le_bytes());
    }
    std::fs::write(dir.join("testdb_mapping"), &bin_map)?;
    std::fs::write(
        dir.join("testdb_mapping.dbtype"),
        [0x13u8, 0x00, 0x17, 0x0c, 0x00],
    )?;

    let mut bin_direct = Vec::new();
    parse_colabfold_tsv_quartet_with_limits(quartet, dir, QuartetCorpusLimits::default(), |c| {
        bin_direct.push(c);
        Ok(())
    })?;
    let mut bin_spool = Vec::new();
    parse_colabfold_tsv_quartet_with_limits(
        quartet,
        dir,
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 0,
            max_dense_mem_id: 0,
        },
        |c| {
            bin_spool.push(c);
            Ok(())
        },
    )?;
    assert_eq!(bin_direct[0].members[0].tax_id, None);
    assert_eq!(bin_direct[1].members[0].tax_id, TaxId::new(6610));
    assert_eq!(bin_direct[1].members[1].tax_id, TaxId::new(9606));
    assert_eq!(bin_spool[1].members[1].tax_id, TaxId::new(9606));

    // Also test inline 5-byte TAXM magic header (5 + 3*8 = 29 bytes, no .dbtype file)
    let _ = std::fs::remove_file(dir.join("testdb_mapping.dbtype"));
    let mut inline_map = vec![0x13u8, 0x00, 0x17, 0x0c, 0x00];
    inline_map.extend_from_slice(&bin_map);
    std::fs::write(dir.join("testdb_mapping"), &inline_map)?;

    let mut inline_direct = Vec::new();
    parse_colabfold_tsv_quartet_with_limits(quartet, dir, QuartetCorpusLimits::default(), |c| {
        inline_direct.push(c);
        Ok(())
    })?;
    assert_eq!(inline_direct[1].members[1].tax_id, TaxId::new(9606));

    // Truncated inline TAXM file ((len - 5) % 8 != 0) must return an explicit Err
    inline_map.push(0xFF);
    std::fs::write(dir.join("testdb_mapping"), &inline_map)?;
    let trunc_res = parse_colabfold_tsv_quartet_with_limits(
        quartet,
        dir,
        QuartetCorpusLimits::default(),
        |_| Ok(()),
    );
    assert!(trunc_res.is_err());
    Ok(())
}
