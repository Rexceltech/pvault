#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]
#![expect(
    clippy::cast_possible_truncation,
    reason = "Test harness synthetic sequence and cluster indices"
)]

use flate2::Compression;
use flate2::write::GzEncoder;
use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_with_lut_into};
use pvault_core::delta::{CigarOp, CigarParser, decode_cigar_to_delta, strip_a3m_row};
use pvault_core::packed::{pack_residues_5bit, packed_5bit_byte_len, unpack_residues_5bit};
use pvault_core::types::{CentroidPos, ClusterId, FamilyId, Residue, SeqId, TaxId, TopologyMode};
use pvault_ingest::a3m_ingest::{
    ClusterBucketId, ColabFoldTsvQuartet, CorpusSeqSpan, IngestFormat, IngestSource, MemberSeqId,
    MidBucketRouter, MidBucketSlot, PackedHeaderSpan, PackedRecordSpan, QuartetCorpusLimits,
    ingest_from_source, parse_colabfold_tsv_quartet_with_limits, parse_mmseqs_ffindex,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::generate_stockholm_corpus;
use std::fmt::Write as _;
use std::fs;
use std::io::{Cursor, Write as _};

fn decode_cluster_a3m_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
) -> Vec<Vec<u8>> {
    let view = reader.index_view();
    let meta = view.cluster_meta(cluster_id).unwrap();
    let profile = reader.unpack_centroid_profile(cluster_id).unwrap();
    let extent = meta.delta_extent().unwrap();
    let block_bytes = reader.storage().fetch_extent(extent).unwrap();
    let first_id = meta.first_seq_id;
    let count = meta.member_count;
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();

    (0..count)
        .map(|m_idx| {
            let seq_id = SeqId::new(first_id + m_idx).unwrap();
            let (entry, role) = view
                .resolve_cluster_member_with_id(cluster_id, &meta, seq_id)
                .unwrap();
            let Some(rec) = role.slice_from_block(&block_bytes) else {
                let mut a3m_ascii = Vec::with_capacity(profile.residues.len());
                pvault_core::simd::extend_residues_ascii_upper(&mut a3m_ascii, &profile.residues);
                return a3m_ascii;
            };
            let ctx = DeltaDecodeContext {
                tables,
                luts,
                centroid: &profile.residues,
                col_entropy_bins: &profile.entropy_bins,
                pct_id_to_centroid: entry.pct_id_to_centroid,
            };
            let mut a3m_ascii = Vec::with_capacity(profile.residues.len() + 8);
            decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_ascii).unwrap();
            a3m_ascii
        })
        .collect()
}

fn write_ustar_entry(archive: &mut Vec<u8>, name: &str, typeflag: u8, payload: &[u8]) {
    let mut hdr = [0u8; 512];
    let name_bytes = name.as_bytes();
    let copy_len = name_bytes.len().min(100);
    hdr[0..copy_len].copy_from_slice(&name_bytes[..copy_len]);
    hdr[100..107].copy_from_slice(b"0000644");
    hdr[108..115].copy_from_slice(b"0000000");
    hdr[116..123].copy_from_slice(b"0000000");
    let size_octal = format!("{:011o}\0", payload.len());
    hdr[124..136].copy_from_slice(size_octal.as_bytes());
    hdr[136..148].copy_from_slice(b"00000000000\0");
    hdr[148..156].fill(b' ');
    hdr[156] = typeflag;
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");

    let cksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
    let cksum_str = format!("{cksum:06o}\0 ");
    hdr[148..156].copy_from_slice(cksum_str.as_bytes());

    archive.extend_from_slice(&hdr);
    archive.extend_from_slice(payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        archive.resize(archive.len() + (512 - rem), 0u8);
    }
}

#[test]
fn test_a3m_ingestion_roundtrip() {
    let temp_dir = std::env::temp_dir().join("pvault_a3m_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let cluster0_a3m = "\
#14\t1\n\
#=GF ID   UNIREF30_0001\n\
#=GF AC   PF90001.1\n\
>UniRef100_A0A075B6P5 Immunoglobulin heavy n=3 Tax=Homo sapiens TaxID=9606 RepID=HV349_HUMAN\n\
MKTIIALSYIFCLV\n\
>tr|Q9Y261|FOXA2_MOUSE Hepatocyte factor OX=10090\n\
MKT-IALacSYIFWLV\n\
>A0A001_ECOLI/1-13 Hypothetical protein\n\
MKTVIALSYIF-LV\n";

    let cluster1_gapped_a3m = "\
>REP_BACSU/10-21 Putative enzyme\n\
ACDEF-GHIKLM\n\
>MEM1_YEAST/5-17 Homolog 1\n\
ACDEFWGH-KLM\n";

    let a3m_gz_path = temp_dir.join("multi.a3m.gz");
    {
        let f = fs::File::create(&a3m_gz_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(cluster0_a3m.as_bytes()).unwrap();
        gz.write_all(b"\0").unwrap();
        gz.write_all(cluster1_gapped_a3m.as_bytes()).unwrap();
        gz.write_all(b"\0").unwrap();
        gz.finish().unwrap();
    }

    let src_a3m = IngestSource::resolve(&a3m_gz_path, IngestFormat::Auto, None, None).unwrap();
    assert_eq!(src_a3m, IngestSource::A3mFile { path: &a3m_gz_path });

    let vault_a3m_path = temp_dir.join("from_a3m.pvault");
    let mut writer_a3m = VaultWriter::new(TopologyMode::Monolithic);
    let c_count = ingest_from_source(&src_a3m, |c| writer_a3m.add_cluster(c)).unwrap();
    assert_eq!(c_count, 2);
    writer_a3m.finish(&vault_a3m_path).unwrap();

    let reader_a3m = VaultReader::open(LocalMmapStorage::open(&vault_a3m_path).unwrap()).unwrap();
    assert_eq!(reader_a3m.index_view().header().num_clusters, 2);
    assert_eq!(reader_a3m.index_view().header().num_seqs, 5);
    assert_eq!(
        reader_a3m.metadata().resolve_family_name("PF90001"),
        FamilyId::new(0)
    );

    let c0_rows = decode_cluster_a3m_rows(&reader_a3m, ClusterId::new(0).unwrap());
    assert_eq!(c0_rows.len(), 3);
    assert_eq!(std::str::from_utf8(&c0_rows[0]).unwrap(), "MKTIIALSYIFCLV");
    assert_eq!(
        std::str::from_utf8(&c0_rows[1]).unwrap(),
        "MKT-IALacSYIFWLV"
    );
    assert_eq!(std::str::from_utf8(&c0_rows[2]).unwrap(), "MKTVIALSYIF-LV");

    for (seq_id, tax) in [(0u32, 9606u32), (1, 10090), (2, 83333)] {
        assert!(
            reader_a3m
                .filter_metadata(Some(TaxId::new(tax).unwrap()), None, None)
                .contains(seq_id)
        );
    }

    let c1_rows = decode_cluster_a3m_rows(&reader_a3m, ClusterId::new(1).unwrap());
    assert_eq!(
        strip_a3m_row(&c1_rows[1]).unwrap(),
        strip_a3m_row(b"ACDEFwGHKLM").unwrap()
    );
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_tar_gz_ingestion_roundtrip() {
    let temp_dir = std::env::temp_dir().join("pvault_tar_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let cluster0_a3m = ">UniRef100_A0A075B6P5\nMKTIIALSYIFCLV\n>MEM_1\nMKT-IALacSYIFWLV\n";
    let cluster1_gapped_a3m = ">REP_BACSU\nACDEF-GHIKLM\n>MEM1_YEAST\nACDEFWGH-KLM\n";

    let tar_gz_path = temp_dir.join("bundle.a3m.tar.gz");
    {
        let mut tar_bytes = Vec::new();
        write_ustar_entry(&mut tar_bytes, "README.txt", b'0', b"ignore me");
        write_ustar_entry(&mut tar_bytes, "._fam0.a3m", b'0', b"junk");
        let long_path = "nested/deep/dir/uniref30_long_cluster_0001.a3m\0";
        write_ustar_entry(&mut tar_bytes, "././@LongLink", b'L', long_path.as_bytes());
        write_ustar_entry(
            &mut tar_bytes,
            "truncated.a3m",
            b'0',
            cluster0_a3m.as_bytes(),
        );
        let mut inner_gz = Vec::new();
        {
            let mut enc = GzEncoder::new(&mut inner_gz, Compression::fast());
            enc.write_all(cluster1_gapped_a3m.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let pax_line = "35 path=pax_dir/fam_pax_0002.a3m.gz\n";
        write_ustar_entry(&mut tar_bytes, "PaxHeader", b'x', pax_line.as_bytes());
        write_ustar_entry(&mut tar_bytes, "ignored.a3m.gz", b'0', &inner_gz);
        tar_bytes.resize(tar_bytes.len() + 1024, 0u8);

        let f = fs::File::create(&tar_gz_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(&tar_bytes).unwrap();
        gz.finish().unwrap();
    }

    let src_tar = IngestSource::resolve(&tar_gz_path, IngestFormat::Auto, None, None).unwrap();
    let vault_tar_path = temp_dir.join("from_tar.pvault");
    let mut writer_tar = VaultWriter::new(TopologyMode::Monolithic);
    let tar_clusters = ingest_from_source(&src_tar, |c| writer_tar.add_cluster(c)).unwrap();
    assert_eq!(tar_clusters, 2);
    writer_tar.finish(&vault_tar_path).unwrap();

    let reader_tar = VaultReader::open(LocalMmapStorage::open(&vault_tar_path).unwrap()).unwrap();
    assert_eq!(
        reader_tar.metadata().resolve_family_name("fam_pax_0002"),
        FamilyId::new(1)
    );
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_ffindex_and_fasta_tsv_ingestion_roundtrip() {
    let temp_dir = std::env::temp_dir().join("pvault_ff_fasta_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let cluster0_a3m = "\
>UniRef100_A0A075B6P5 Immunoglobulin heavy TaxID=9606\n\
MKTIIALSYIFCLV\n\
>tr|Q9Y261|FOXA2_MOUSE Hepatocyte factor OX=10090\n\
MKT-IALacSYIFWLV\n";

    let cluster1_gapped_a3m = "\
>REP_BACSU/10-21 Putative enzyme\n\
ACDEF-GHIKLM\n\
>MEM1_YEAST/5-17 Homolog 1\n\
ACDEFWGH-KLM\n";

    let ffdata_path = temp_dir.join("uniref30_a3m.ffdata");
    let ffindex_path = temp_dir.join("uniref30_a3m.ffindex");
    {
        let mut ffdata = Vec::new();
        let off0 = 0usize;
        ffdata.extend_from_slice(cluster0_a3m.as_bytes());
        ffdata.push(0u8);
        let len0 = ffdata.len() - off0;

        let off1 = ffdata.len();
        ffdata.extend_from_slice(cluster1_gapped_a3m.as_bytes());
        ffdata.push(0u8);
        let len1 = ffdata.len() - off1;

        fs::write(&ffdata_path, &ffdata).unwrap();
        let ffindex_txt = format!("0\t{off0}\t{len0}\n1\t{off1}\t{len1}\n");
        fs::write(&ffindex_path, ffindex_txt).unwrap();
    }

    let src_ff = IngestSource::resolve(&ffdata_path, IngestFormat::Auto, None, None).unwrap();
    let vault_ff_path = temp_dir.join("from_ff.pvault");
    let mut writer_ff = VaultWriter::new(TopologyMode::Monolithic);
    let ff_clusters = ingest_from_source(&src_ff, |c| writer_ff.add_cluster(c)).unwrap();
    assert_eq!(ff_clusters, 2);
    writer_ff.finish(&vault_ff_path).unwrap();

    let bad_ffindex_path = temp_dir.join("bad.ffindex");
    fs::write(&bad_ffindex_path, "0\t0\t999999\n").unwrap();
    assert!(parse_mmseqs_ffindex(&ffdata_path, &bad_ffindex_path, |_| Ok(())).is_err());

    let fasta_path = temp_dir.join("uniref50.fasta");
    let tsv_path = temp_dir.join("clusters.tsv");
    let fasta_txt = "\
>sp|P01308|INS_HUMAN Insulin OS=Homo sapiens OX=9606\n\
MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT\n\
>tr|A0A001|INS_MOUSE Insulin homolog OX=10090\n\
MALWMRFLPLLALLFLWESHPTQAFVKQHLCGSHLVEALYLVCGERGFFYTPKS\n\
>UniRef50_Q99999 Putative kinase n=2 TaxID=562 RepID=KIN_ECOLI\n\
MKTIIALSYIFCLVFADYKDDDDK\n\
>MEM_KIN_BACSU Kinase homolog\n\
MKTIIALSYIFCLVFAEYKDDDDK\n";
    let tsv_txt = "\
P01308\tP01308\n\
P01308\tINS_MOUSE\n\
UniRef50_Q99999\tMEM_KIN_BACSU\n";
    fs::write(&fasta_path, fasta_txt).unwrap();
    fs::write(&tsv_path, tsv_txt).unwrap();

    let src_fasta =
        IngestSource::resolve(&fasta_path, IngestFormat::Auto, Some(&tsv_path), None).unwrap();
    let vault_fasta_path = temp_dir.join("from_fasta.pvault");
    let mut writer_fasta = VaultWriter::new(TopologyMode::Monolithic);
    let fasta_clusters = ingest_from_source(&src_fasta, |c| writer_fasta.add_cluster(c)).unwrap();
    assert_eq!(fasta_clusters, 2);
    writer_fasta.finish(&vault_fasta_path).unwrap();

    let reader_fasta =
        VaultReader::open(LocalMmapStorage::open(&vault_fasta_path).unwrap()).unwrap();
    assert_eq!(reader_fasta.index_view().header().num_clusters, 2);
    assert_eq!(reader_fasta.index_view().header().num_seqs, 4);

    let seq_id = reader_fasta
        .metadata()
        .lookup_accession("tr|A0A001|INS_MOUSE")
        .unwrap();
    let mut decoded_residues = Vec::new();
    let mut cache = None;
    reader_fasta
        .decode_sequence_with_cluster_cache(seq_id, &mut cache, &mut decoded_residues)
        .unwrap();
    assert_eq!(
        decoded_residues,
        strip_a3m_row(b"MALWMRFLPLLALLFLWESHPTQAFVKQHLCGSHLVEALYLVCGERGFFYTPKS").unwrap()
    );

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_spooled_sinks_and_colabfold_tsv_roundtrip() {
    let temp_dir = std::env::temp_dir().join("pvault_three_file_bundle_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let (stockholm, expected) = generate_stockholm_corpus(6, 12, 70);
    let mut writer_mem = VaultWriter::new(TopologyMode::Monolithic);
    let mut writer_spooled =
        VaultWriter::new(TopologyMode::Monolithic).with_spool_thresholds(&temp_dir, 2, 64);

    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| {
        writer_mem.add_cluster(c.clone())?;
        writer_spooled.add_cluster(c)
    })
    .unwrap();

    let mono_mem_path = temp_dir.join("mono_mem.pvault");
    let mono_spool_path = temp_dir.join("mono_spool.pvault");
    writer_mem.finish(&mono_mem_path).unwrap();
    writer_spooled.finish(&mono_spool_path).unwrap();

    assert_eq!(
        fs::read(&mono_mem_path).unwrap(),
        fs::read(&mono_spool_path).unwrap(),
        "Spooled Section 1 (ClusterDirSink) and Section 3 (CentroidArenaSink) must be bit-exact with in-memory build"
    );

    let reader_spooled =
        VaultReader::open(LocalMmapStorage::open(&mono_spool_path).unwrap()).unwrap();
    for (c_idx, fam) in expected.iter().enumerate() {
        let cid = ClusterId::new(c_idx as u32).unwrap();
        let rows = decode_cluster_a3m_rows(&reader_spooled, cid);
        assert_eq!(rows.len(), fam.len());
        for (m_idx, row) in rows.iter().enumerate() {
            assert_eq!(&strip_a3m_row(row).unwrap(), &fam[m_idx]);
        }
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_colabfold_tsv_and_tar_roundtrip() {
    let temp_dir = std::env::temp_dir().join("pvault_tsv_bundle_test");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let colabfold_tsv_path = temp_dir.join("colabfold_envdb_202108_db.tsv");
    let colabfold_tsv = "\
ENV_0001\t>UniRef100_A0A075B6P5 Immunoglobulin heavy TaxID=9606\\nMKTIIALSYIFCLV\\n>MEM_MOUSE OX=10090\\nMKT-IALacSYIFWLV\\n\n\
ENV_0002\t>REP_ECOLI Putative kinase OX=562\tACDEFGHIKLMNPQRSTVWY\n\
ENV_0002\t>MEM_BACSU Homolog OX=1423\tACDEFGHIKLMNPQR-TVvWY\n\
ENV_0003\t>UNALIGNED_REP OX=9606\tMALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT\n\
ENV_0003\t>UNALIGNED_MEM OX=10090\tMALWMRFLPLLALLFLWESHPTQAFVKQHLCGSHLVEALYLVCGERGFFYTPKS\n";
    fs::write(&colabfold_tsv_path, colabfold_tsv).unwrap();

    let src_tsv =
        IngestSource::resolve(&colabfold_tsv_path, IngestFormat::Auto, None, None).unwrap();
    assert_eq!(
        src_tsv,
        IngestSource::ColabFoldTsv {
            path: &colabfold_tsv_path
        }
    );

    let tsv_vault_path = temp_dir.join("from_colabfold_tsv.pvault");
    let mut writer_tsv = VaultWriter::new(TopologyMode::Monolithic);
    let tsv_clusters = ingest_from_source(&src_tsv, |c| writer_tsv.add_cluster(c)).unwrap();
    assert_eq!(tsv_clusters, 3);
    writer_tsv.finish(&tsv_vault_path).unwrap();

    let reader_tsv = VaultReader::open(LocalMmapStorage::open(&tsv_vault_path).unwrap()).unwrap();
    assert_eq!(reader_tsv.index_view().header().num_clusters, 3);
    assert_eq!(reader_tsv.index_view().header().num_seqs, 6);
    assert_eq!(
        reader_tsv.metadata().resolve_family_name("ENV_0002"),
        FamilyId::new(1)
    );
    let hit_seq_id = reader_tsv
        .metadata()
        .lookup_accession("UNALIGNED_MEM")
        .unwrap();
    assert!(
        reader_tsv
            .filter_metadata(Some(TaxId::new(10090).unwrap()), None, None)
            .contains(hit_seq_id.get())
    );

    let cf_tar_gz_path = temp_dir.join("uniref30_2302.tar.gz");
    {
        let mut tar_bytes = Vec::new();
        write_ustar_entry(
            &mut tar_bytes,
            "uniref30_2302_db.tsv",
            b'0',
            colabfold_tsv.as_bytes(),
        );
        tar_bytes.resize(tar_bytes.len() + 1024, 0u8);
        let f = fs::File::create(&cf_tar_gz_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(&tar_bytes).unwrap();
        gz.finish().unwrap();
    }
    let src_cf_tar =
        IngestSource::resolve(&cf_tar_gz_path, IngestFormat::ColabFoldTsv, None, None).unwrap();
    let mut tar_clusters = 0usize;
    ingest_from_source(&src_cf_tar, |_| {
        tar_clusters += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(tar_clusters, 3);

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_colabfold_cigar_quartet_roundtrip() {
    let q_dir = std::env::temp_dir().join("pvault_quartet_bundle_test");
    let _ = fs::remove_dir_all(&q_dir);
    fs::create_dir_all(&q_dir).unwrap();
    fs::write(q_dir.join("uniref30_2302.tsv"), "0\tACDEFGHIKLMNPQRSTVWY\n").unwrap();
    fs::write(
        q_dir.join("uniref30_2302_h.tsv"),
        "0\tUniRef100_REP0 Kinase OX=9606\n1\tUniRef100_MEM1 Homolog OX=10090\n",
    )
    .unwrap();
    fs::write(
        q_dir.join("uniref30_2302_seq.tsv"),
        "0\tACDEFGHIKLMNPQRSTVWY\n1\tDEFGHIKLMNPQRvTVWY\n",
    )
    .unwrap();
    fs::write(
        q_dir.join("uniref30_2302_aln.tsv"),
        "0\t0\t100\t1.00\t1e-50\t0\t19\t20\t0\t19\t20\t20M\n\
         0\t1\t80\t0.94\t1e-40\t2\t19\t20\t0\t17\t18\t11M1I1M1D5M\n",
    )
    .unwrap();

    let q_tsv_path = q_dir.join("uniref30_2302.tsv");
    let src_q = IngestSource::resolve(&q_tsv_path, IngestFormat::Auto, None, None).unwrap();
    let q_vault_path = q_dir.join("quartet.pvault");
    let mut writer_q = VaultWriter::new(TopologyMode::Monolithic);
    let q_clusters = ingest_from_source(&src_q, |c| writer_q.add_cluster(c)).unwrap();
    assert_eq!(q_clusters, 1);
    writer_q.finish(&q_vault_path).unwrap();

    let reader_q = VaultReader::open(LocalMmapStorage::open(&q_vault_path).unwrap()).unwrap();
    assert_eq!(reader_q.index_view().header().num_seqs, 2);
    let a3m_rows = decode_cluster_a3m_rows(&reader_q, ClusterId::new(0).unwrap());
    assert_eq!(a3m_rows.len(), 2);
    assert_eq!(&a3m_rows[1], b"--DEFGHIKLMNP-QrVTVWY");

    let _ = fs::remove_dir_all(&q_dir);
}

#[test]
fn test_niche_and_cigar_parser_invariants() {
    assert_eq!(core::mem::size_of::<CigarOp>(), 4);
    assert_eq!(core::mem::size_of::<Option<CigarOp>>(), 4);
    assert_eq!(core::mem::size_of::<CorpusSeqSpan>(), 16);
    assert_eq!(core::mem::size_of::<Option<CorpusSeqSpan>>(), 16);
    assert_eq!(core::mem::size_of::<Option<Residue>>(), 1);

    for bad_cigar in [
        b"0M".as_slice(),
        b"70000M".as_slice(),
        b"M".as_slice(),
        b"12".as_slice(),
        b"5X".as_slice(),
    ] {
        let res: Result<Vec<CigarOp>, _> = CigarParser::new(bad_cigar).collect();
        assert!(
            res.is_err(),
            "Expected error on malformed CIGAR {bad_cigar:?}"
        );
    }
    let centroid_test = [Residue::A, Residue::C, Residue::D, Residue::E];
    let mem_test = [Residue::A, Residue::C, Residue::D, Residue::E];
    let mut dummy_counts = vec![[0u32; Residue::COUNT]; 4];
    assert!(
        decode_cigar_to_delta(
            &centroid_test,
            &mem_test,
            CentroidPos(0),
            b"5M",
            &mut dummy_counts
        )
        .is_err()
    );
}

#[test]
fn test_cigar_quartet_disk_spool_roundtrip() {
    let base_dir = std::env::current_dir()
        .unwrap()
        .join("target/cigar_quartet_spool_test");
    let _ = fs::remove_dir_all(&base_dir);
    let data_dir = base_dir.join("data");
    let spool_dir = base_dir.join("spool");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&spool_dir).unwrap();

    let header_path = data_dir.join("sparse_h.tsv");
    let seq_path = data_dir.join("sparse_seq.tsv");
    let aln_path = data_dir.join("sparse_aln.tsv");

    fs::write(
        &header_path,
        "0\tUniRef100_REP0 Kinase OX=9606\n\
         250000\tUniRef100_MEM_SPARSE Homolog OX=10090\n\
         7\tUniRef100_REP7 Transferase OX=562\n\
         250005\tUniRef100_MEM_SPARSE2 Bacterial OX=83333\n",
    )
    .unwrap();
    fs::write(
        &seq_path,
        "0\tACDEFGHIKLMNPQRSTVWY\n\
         250000\tDEFGHIKLMNPQRvTVWY\n\
         7\tMKTIIALSYIFCLVFADYKDDDDK\n\
         250005\tMKTIIALSYIFCLVFADYKDDDEK\n",
    )
    .unwrap();
    fs::write(
        &aln_path,
        "0\t0\t100\t1.00\t1e-50\t0\t19\t20\t0\t19\t20\t20M\n\
         0\t250000\t80\t0.94\t1e-40\t2\t19\t20\t0\t17\t18\t11M1I1M1D5M\n\
         7\t7\t120\t1.00\t1e-60\t0\t23\t24\t0\t23\t24\t24M\n\
         7\t250005\t115\t0.95\t1e-55\t0\t23\t24\t0\t23\t24\t24M\n",
    )
    .unwrap();

    let quartet = ColabFoldTsvQuartet {
        header: header_path,
        aln: aln_path,
        seq: seq_path,
    };

    let vault_mem = base_dir.join("mem.pvault");
    let mut writer_mem = VaultWriter::new(TopologyMode::Monolithic);
    let c_mem = parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        &spool_dir,
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 64 * 1024 * 1024,
            max_dense_mem_id: 1_000_000,
        },
        |c| writer_mem.add_cluster(c),
    )
    .unwrap();
    assert_eq!(c_mem, 2);
    writer_mem.finish(&vault_mem).unwrap();

    let vault_spool = base_dir.join("spool.pvault");
    let mut writer_spool = VaultWriter::new(TopologyMode::Monolithic);
    let c_spool = parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        &spool_dir,
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 16,
            max_dense_mem_id: 2,
        },
        |c| {
            let visible: Vec<_> = fs::read_dir(&spool_dir).unwrap().collect();
            assert!(
                visible.is_empty(),
                "Expected 0 visible directory entries in spool_dir, found {}",
                visible.len()
            );
            writer_spool.add_cluster(c)
        },
    )
    .unwrap();
    assert_eq!(c_spool, 2);
    writer_spool.finish(&vault_spool).unwrap();

    assert_eq!(
        fs::read(&vault_mem).unwrap(),
        fs::read(&vault_spool).unwrap(),
        "InMemory and DiskSpool quartet ingestion must produce bit-identical .pvault containers"
    );

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn test_unified_spool_5bit_and_out_of_order_headers() {
    assert_eq!(core::mem::size_of::<PackedRecordSpan>(), 8);
    assert_eq!(core::mem::size_of::<Option<PackedRecordSpan>>(), 8);
    assert_eq!(core::mem::size_of::<PackedHeaderSpan>(), 8);
    assert_eq!(core::mem::size_of::<Option<PackedHeaderSpan>>(), 8);

    let all_26: Vec<Residue> = (0..Residue::COUNT as u8)
        .map(|c| Residue::from_u8(c).unwrap())
        .collect();
    for len in 1..=35 {
        let seq: Vec<Residue> = (0..len).map(|i| all_26[i % all_26.len()]).collect();
        let packed = pack_residues_5bit(&seq);
        assert_eq!(packed.len(), packed_5bit_byte_len(len));
        let unpacked = unpack_residues_5bit(&packed, len).unwrap();
        assert_eq!(unpacked, seq);
    }

    let base_dir = std::env::current_dir()
        .unwrap()
        .join("target/unified_spool_test");
    let _ = fs::remove_dir_all(&base_dir);
    let data_dir = base_dir.join("data");
    let spool_dir = base_dir.join("spool");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&spool_dir).unwrap();

    let header_path = data_dir.join("ooo_h.tsv");
    let seq_path = data_dir.join("ooo_seq.tsv");
    let aln_path = data_dir.join("ooo_aln.tsv");

    fs::write(
        &header_path,
        "500\tUniRef100_MEM500 Ambiguous Homolog OX=10090\n\
         10\tUniRef100_REP10 Canonical & Ambiguous Kinase OX=9606\n\
         999\tUniRef100_UNUSED Extra Header OX=562\n",
    )
    .unwrap();
    fs::write(
        &seq_path,
        "10\tACDEFGHIKLMNPQRSTVWYBZJUOX\n\
         99\tACDEFGHIKLMNPQRSTVWYBZJUOX\n\
         500\tACDEFGHIKLMNPQRSTVWYBZJUOX\n",
    )
    .unwrap();
    fs::write(
        &aln_path,
        "10\t10\t120\t1.00\t1e-60\t0\t25\t26\t0\t25\t26\t26M\n\
         10\t99\t115\t0.96\t1e-55\t0\t25\t26\t0\t25\t26\t26M\n\
         10\t500\t110\t0.92\t1e-50\t0\t25\t26\t0\t25\t26\t26M\n",
    )
    .unwrap();

    let quartet = ColabFoldTsvQuartet {
        header: header_path,
        aln: aln_path,
        seq: seq_path,
    };

    let run_ingest = |out_name: &str, limits: QuartetCorpusLimits| -> Vec<u8> {
        let v_path = base_dir.join(out_name);
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let count = parse_colabfold_tsv_quartet_with_limits(&quartet, &spool_dir, limits, |c| {
            assert_eq!(c.members.len(), 3);
            assert_eq!(c.members[0].accession, "UniRef100_REP10");
            assert_eq!(c.members[1].accession, "seq_99");
            assert_eq!(c.members[2].accession, "UniRef100_MEM500");
            writer.add_cluster(c)
        })
        .unwrap();
        assert_eq!(count, 1);
        writer.finish(&v_path).unwrap();
        fs::read(&v_path).unwrap()
    };

    let mem_bytes = run_ingest("mem.pvault", QuartetCorpusLimits::default());
    let spool_bytes = run_ingest(
        "spool.pvault",
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 8,
            max_dense_mem_id: 1,
        },
    );
    assert_eq!(mem_bytes, spool_bytes);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn test_bucketed_sequential_spool_shared_members_and_multi_bucket_routing() {
    assert_eq!(core::mem::size_of::<ClusterBucketId>(), 1);
    assert_eq!(core::mem::size_of::<MidBucketSlot>(), 1);

    let mut router = MidBucketRouter::new();
    let b0 = ClusterBucketId::from_ordinal(0);
    let b7 = ClusterBucketId::from_ordinal(7);
    let b63 = ClusterBucketId::from_ordinal(63);
    router.assign(MemberSeqId(42), b7);
    assert_eq!(router.bucket_mask(MemberSeqId(42)), b7.bit_mask());
    router.assign(MemberSeqId(42), b7);
    assert_eq!(router.bucket_mask(MemberSeqId(42)), b7.bit_mask());
    router.assign(MemberSeqId(42), b0);
    router.assign(MemberSeqId(42), b63);
    assert_eq!(
        router.bucket_mask(MemberSeqId(42)),
        b0.bit_mask() | b7.bit_mask() | b63.bit_mask()
    );

    let tmp = tempfile::tempdir().unwrap();
    let header_path = tmp.path().join("shared_h.tsv");
    let seq_path = tmp.path().join("shared_seq.tsv");
    let aln_path = tmp.path().join("shared_aln.tsv");

    let mut h_text = String::from("9999\tUniRef100_SHARED9999 Shared Homolog OX=9606\n");
    let mut seq_text = String::from("9999\tACDEFGHIKLMNPQRSTVWY\n");
    let mut aln_text = String::new();
    for c in 0..70u32 {
        let cid = c + 1;
        let _ = writeln!(
            h_text,
            "{cid}\tUniRef100_REP{cid:03} Representative {cid} OX=562"
        );
        let _ = writeln!(seq_text, "{cid}\tACDEFGHIKLMNPQRSTVWY");
        let _ = writeln!(
            aln_text,
            "{cid}\t{cid}\t100\t1.00\t1e-50\t0\t19\t20\t0\t19\t20\t20M"
        );
        let _ = writeln!(
            aln_text,
            "{cid}\t9999\t95\t0.95\t1e-45\t0\t19\t20\t0\t19\t20\t20M"
        );
    }
    fs::write(&header_path, h_text).unwrap();
    fs::write(&seq_path, seq_text).unwrap();
    fs::write(&aln_path, aln_text).unwrap();

    let quartet = ColabFoldTsvQuartet {
        header: header_path,
        aln: aln_path,
        seq: seq_path,
    };

    let mut seen_clusters = 0usize;
    let count = parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        tmp.path(),
        QuartetCorpusLimits {
            max_in_memory_arena_bytes: 8,
            max_dense_mem_id: 1,
        },
        |cluster| {
            assert_eq!(cluster.members.len(), 2);
            assert_eq!(cluster.members[1].accession, "UniRef100_SHARED9999");
            seen_clusters += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(count, 70);
    assert_eq!(seen_clusters, 70);
}

#[test]
fn test_provenance_section0_multifile_lineage() {
    use pvault_core::types::{
        DatasetProvenance, InputLineageTopology, PROVENANCE_BLOCK_OFFSET, ProvenanceOrigin,
        ProvenancePreset,
    };
    use pvault_ingest::a3m_ingest::ingest_from_source_with_lineage;

    let tmp = tempfile::tempdir().unwrap();
    let header_path = tmp.path().join("uniref30_2302_db_h.tsv");
    let seq_path = tmp.path().join("uniref30_2302_db_seq.tsv");
    let aln_path = tmp.path().join("uniref30_2302_db_aln.tsv");

    fs::write(
        &header_path,
        "1\tUniRef100_P12345 Human Kinase OX=9606\n2\tUniRef100_Q9Y263 Mouse Homolog OX=10090\n",
    )
    .unwrap();
    fs::write(
        &seq_path,
        "1\tACDEFGHIKLMNPQRSTVWY\n2\tACDEFGHIKLMNPQRSTVWF\n",
    )
    .unwrap();
    fs::write(
        &aln_path,
        "1\t1\t100\t1.00\t1e-50\t0\t19\t20\t0\t19\t20\t20M\n\
         1\t2\t95\t0.95\t1e-45\t0\t19\t20\t0\t19\t20\t20M\n",
    )
    .unwrap();

    // 1. Ingest quartet with provenance
    let source = IngestSource::resolve(&aln_path, IngestFormat::ColabFoldTsv, None, None).unwrap();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let (count, lineage) =
        ingest_from_source_with_lineage(&source, |c| writer.add_cluster(c)).unwrap();
    assert_eq!(count, 1);
    assert_eq!(lineage.file_count(), 3);
    assert!(lineage.compute_merkle_root().is_some());

    let mut prov = DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2023_02");
    prov.merkle_root_sha256 = lineage.compute_merkle_root();
    prov.topology = Some(lineage);
    writer = writer.with_provenance(prov);

    let vault_path = tmp.path().join("uniref30_2302.pvault");
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let view = reader
        .provenance_view()
        .expect("Expected Section 0 ProvenanceView");
    assert_eq!(view.origin, ProvenanceOrigin::EmbeddedSection0);
    assert_eq!(view.preset, ProvenancePreset::UniRef30);
    assert_eq!(view.release_version, "2023_02");
    assert_eq!(view.license_policy.spdx_id(), "CC-BY-4.0");
    assert!(matches!(
        view.topology,
        Some(InputLineageTopology::ColabFoldQuartet { .. })
    ));
    assert!(view.biological_content_digest.is_some());
    assert_eq!(reader.provenance().preset, ProvenancePreset::UniRef30);
    drop(reader);

    // 2. Corrupt 1 byte inside Section 0 RawProvenanceBlock and verify fast-fail CRC32C rejection
    let mut raw_bytes = fs::read(&vault_path).unwrap();
    raw_bytes[PROVENANCE_BLOCK_OFFSET + 24] ^= 0xFF;
    fs::write(&vault_path, &raw_bytes).unwrap();
    assert!(LocalMmapStorage::open(&vault_path).is_err());
}
