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
use pvault_core::types::{ClusterId, FamilyId, Residue, SeqId, TaxId, TopologyMode};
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
                .resolve_cluster_member(cluster_id, &meta, seq_id)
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
            decode_record_to_a3m_with_lut_into(&ctx, rec, entry.seq_len, &mut a3m_ascii).unwrap();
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
    assert!(decode_cigar_to_delta(&centroid_test, &mem_test, 0, b"5M", &mut dummy_counts).is_err());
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

struct PdbResidueAtomRow<'a> {
    chain_id: char,
    res_seq: i32,
    alt_loc: char,
    res_3: &'a str,
    atom: &'a pvault_3d::nerf::BackboneResidueAtoms,
    cys_sg: Option<[f32; 3]>,
}

fn format_pdb_residue_atoms(pdb: &mut String, serial: &mut u32, row: &PdbResidueAtomRow<'_>) {
    let mut push_atom = |atom_name: &str, elem: &str, xyz: [f32; 3]| {
        *serial += 1;
        let _ = writeln!(
            pdb,
            "ATOM  {:5} {:<4}{}{:>3} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 22.00          {:>2}",
            *serial,
            atom_name,
            row.alt_loc,
            row.res_3,
            row.chain_id,
            row.res_seq,
            xyz[0],
            xyz[1],
            xyz[2],
            elem,
        );
    };
    push_atom(" N  ", "N", row.atom.n);
    push_atom(" CA ", "C", row.atom.ca);
    push_atom(" C  ", "C", row.atom.c);
    push_atom(" O  ", "O", row.atom.o);
    if row.res_3 != "GLY" {
        push_atom(" CB ", "C", row.atom.cb);
    }
    if let Some(sg) = row.cys_sg {
        push_atom(" SG ", "S", sg);
    }
}

fn orient_facing_disulfide_segment(
    anchor_cys: &pvault_3d::nerf::BackboneResidueAtoms,
    seg_b: &mut [pvault_3d::nerf::BackboneResidueAtoms],
) {
    let u_raw = [
        anchor_cys.cb[0] - anchor_cys.ca[0],
        anchor_cys.cb[1] - anchor_cys.ca[1],
        anchor_cys.cb[2] - anchor_cys.ca[2],
    ];
    let u_len = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt();
    let u = [u_raw[0] / u_len, u_raw[1] / u_len, u_raw[2] / u_len];
    let v0_raw = [
        seg_b[0].cb[0] - seg_b[0].ca[0],
        seg_b[0].cb[1] - seg_b[0].ca[1],
        seg_b[0].cb[2] - seg_b[0].ca[2],
    ];
    let v0_len = (v0_raw[0] * v0_raw[0] + v0_raw[1] * v0_raw[1] + v0_raw[2] * v0_raw[2]).sqrt();
    let bis_raw = [
        v0_raw[0] / v0_len - u[0],
        v0_raw[1] / v0_len - u[1],
        v0_raw[2] / v0_len - u[2],
    ];
    let bis_len =
        (bis_raw[0] * bis_raw[0] + bis_raw[1] * bis_raw[1] + bis_raw[2] * bis_raw[2]).sqrt();
    let bis = [
        bis_raw[0] / bis_len,
        bis_raw[1] / bis_len,
        bis_raw[2] / bis_len,
    ];
    for a in seg_b.iter_mut() {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            let dot_bp = bis[0] * p[0] + bis[1] * p[1] + bis[2] * p[2];
            *p = [
                2.0 * dot_bp * bis[0] - p[0],
                2.0 * dot_bp * bis[1] - p[1],
                2.0 * dot_bp * bis[2] - p[2],
            ];
        }
    }
    let shift_b = [
        anchor_cys.cb[0] + 3.00 * u[0] - seg_b[0].cb[0],
        anchor_cys.cb[1] + 3.00 * u[1] - seg_b[0].cb[1],
        anchor_cys.cb[2] + 3.00 * u[2] - seg_b[0].cb[2],
    ];
    for a in seg_b {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += shift_b[0];
            p[1] += shift_b[1];
            p[2] += shift_b[2];
        }
    }
}

fn build_rm123_gapped_shard1_fixture(
    shard1_src: &std::path::Path,
) -> (Vec<Residue>, Vec<pvault_3d::nerf::BackboneResidueAtoms>) {
    use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};

    let mut seq1 = vec![Residue::A; 82];
    for (idx, r) in seq1.iter_mut().enumerate() {
        *r = match idx % 5 {
            0 => Residue::A,
            1 => Residue::L,
            2 => Residue::E,
            3 => Residue::K,
            _ => Residue::V,
        };
    }
    seq1[55] = Residue::C;
    seq1[56] = Residue::C;
    let angles1 = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 82];
    let seg_a = synthesize_ideal_backbone(&seq1[..56], &angles1[..56]);
    let mut seg_b = synthesize_ideal_backbone(&seq1[56..], &angles1[56..]);
    orient_facing_disulfide_segment(&seg_a[55], &mut seg_b);
    let mut expected_atoms1: Vec<BackboneResidueAtoms> = seg_a;
    expected_atoms1.extend(seg_b);
    let cb55 = expected_atoms1[55].cb;
    let cb56 = expected_atoms1[56].cb;
    let mid_s = [
        f32::midpoint(cb55[0], cb56[0]),
        f32::midpoint(cb55[1], cb56[1]),
        f32::midpoint(cb55[2], cb56[2]),
    ];
    let sg55 = [mid_s[0] - 0.95, mid_s[1], mid_s[2]];
    let sg56 = [mid_s[0] + 0.95, mid_s[1], mid_s[2]];

    let mut pdb1 = String::from(
        "HEADER    HYDROLASE                               01-JAN-26   1GAP\n\
         REMARK   2 RESOLUTION.    1.85 ANGSTROMS.\n\
         DBREF  1GAP A    1   120  UNP    P12345   GAP1_HUMAN       1    120\n",
    );
    let mut serial = 0u32;
    for (idx, atom) in expected_atoms1.iter().enumerate() {
        let res_seq = if idx < 56 {
            25 + i32::try_from(idx).unwrap()
        } else {
            95 + i32::try_from(idx - 56).unwrap()
        };
        let alt_loc = if idx == 5 { 'B' } else { ' ' };
        let res_3 = match seq1[idx] {
            Residue::L => "LEU",
            Residue::E => "GLU",
            Residue::K => "LYS",
            Residue::V => "VAL",
            Residue::C => "CYS",
            _ => "ALA",
        };
        let cys_sg = if idx == 55 {
            Some(sg55)
        } else if idx == 56 {
            Some(sg56)
        } else {
            None
        };
        format_pdb_residue_atoms(
            &mut pdb1,
            &mut serial,
            &PdbResidueAtomRow {
                chain_id: 'A',
                res_seq,
                alt_loc,
                res_3,
                atom,
                cys_sg,
            },
        );
    }
    pdb1.push_str("END\n");
    fs::write(shard1_src.join("pdb1gap.ent"), &pdb1).unwrap();
    (seq1, expected_atoms1)
}

fn build_rm123_sifts_shard2_fixture(
    shard2_src: &std::path::Path,
    tmp_dir: &std::path::Path,
) -> std::path::PathBuf {
    use pvault_3d::nerf::synthesize_ideal_backbone;

    let seq2 = [Residue::A; 30];
    let angles2 = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 30];
    let h1 = synthesize_ideal_backbone(&seq2[..15], &angles2[..15]);
    let mut h2 = synthesize_ideal_backbone(&seq2[15..], &angles2[15..]);
    let c14 = h1[14].c;
    let shift_h2 = [
        c14[0] + 18.0 - h2[0].n[0],
        c14[1] - h2[0].n[1],
        c14[2] - h2[0].n[2],
    ];
    for a in &mut h2 {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += shift_h2[0];
            p[1] += shift_h2[1];
            p[2] += shift_h2[2];
        }
    }
    let mut expected_atoms2 = h1;
    expected_atoms2.extend(h2);
    let mut pdb2 = String::from(
        "HEADER    TRANSFERASE                             01-JAN-26   2SIF\n\
         REMARK   2 RESOLUTION.    2.10 ANGSTROMS.\n",
    );
    let mut serial2 = 0u32;
    for (idx, atom) in expected_atoms2.iter().enumerate() {
        let res_seq = if idx < 15 {
            1010 + i32::try_from(idx).unwrap()
        } else {
            1038 + i32::try_from(idx - 15).unwrap()
        };
        format_pdb_residue_atoms(
            &mut pdb2,
            &mut serial2,
            &PdbResidueAtomRow {
                chain_id: 'B',
                res_seq,
                alt_loc: ' ',
                res_3: "ALA",
                atom,
                cys_sg: None,
            },
        );
    }
    pdb2.push_str("END\n");
    fs::write(shard2_src.join("pdb2sif.ent"), &pdb2).unwrap();
    let sifts_path = tmp_dir.join("pdb_chain_uniprot.tsv");
    fs::write(
        &sifts_path,
        "# SIFTS 9-column mapping\n\
         PDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n\
         2sif\tB\tP99887\t1\t100\t1001\t1100\t25\t124\n",
    )
    .unwrap();
    sifts_path
}

fn compute_backbone_rmsd(
    recon: &[pvault_3d::nerf::BackboneResidueAtoms],
    expected: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for (a, b) in recon.iter().zip(expected) {
        for (pa, pb) in [(a.n, b.n), (a.ca, b.ca), (a.c, b.c), (a.o, b.o)] {
            let dx = f64::from(pa[0] - pb[0]);
            let dy = f64::from(pa[1] - pb[1]);
            let dz = f64::from(pa[2] - pb[2]);
            sum_sq += dx * dx + dy * dy + dz * dz;
            count += 1;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "test backbone atom count <= 400 fits lossless f64"
    )]
    let denom = count as f64;
    (sum_sq / denom).sqrt()
}

#[test]
fn test_rm123_p3d_v3_gapped_structure_sifts_merge_and_domain_slice_roundtrip() {
    use pvault_core::types::{PolymerGapRun, StructureSource};
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, ingest_3d_path, merge_p3d_vaults};
    use pvault_storage::p3d::StructureVaultReader;
    use pvault_storage::p3d::format::P3D_VERSION;

    let tmp = tempfile::tempdir().unwrap();
    let shard1_src = tmp.path().join("shard1_src");
    let shard2_src = tmp.path().join("shard2_src");
    fs::create_dir_all(&shard1_src).unwrap();
    fs::create_dir_all(&shard2_src).unwrap();

    let (seq1, expected_atoms1) = build_rm123_gapped_shard1_fixture(&shard1_src);
    let sifts_path = build_rm123_sifts_shard2_fixture(&shard2_src, tmp.path());

    let shard1_p3d = tmp.path().join("shard1.p3d");
    let shard2_p3d = tmp.path().join("shard2.p3d");
    let merged_p3d = tmp.path().join("merged.p3d");
    ingest_3d_path(
        &shard1_src,
        &shard1_p3d,
        &P3dIngestOptions {
            source_override: Some(StructureSource::WwPdb),
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();
    ingest_3d_path(
        &shard2_src,
        &shard2_p3d,
        &P3dIngestOptions {
            source_override: Some(StructureSource::WwPdb),
            sifts_uniprot_tsv: Some(sifts_path),
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();
    let merge_stats = merge_p3d_vaults(
        &[shard1_p3d, shard2_p3d],
        &merged_p3d,
        &P3dIngestOptions::default(),
    )
    .unwrap();
    assert_eq!(merge_stats.num_chains, 2);

    let reader = StructureVaultReader::open_path(&merged_p3d).unwrap();
    assert_eq!(reader.index_view().header().version, P3D_VERSION);
    let soa_3d = reader.index_view().soa_3d();
    assert!(soa_3d.has_polymer_gap_sub_arena());

    let c1 = reader.resolve_and_load_chain_by_selector("P12345").unwrap();
    assert_eq!(c1.span.start_1based(), 25);
    assert_eq!(c1.residues.len(), 82);
    assert_eq!(
        soa_3d.chain_gap_runs(c1.chain_id.get() as usize),
        &[PolymerGapRun {
            atom_idx: 56,
            missing_residues: 14,
        }]
    );
    let recon1 = c1.ensemble.state0.reconstruct_full(&c1.residues).unwrap();
    let post_gap_rmsd = compute_backbone_rmsd(&recon1[56..], &expected_atoms1[56..]);
    assert!(
        post_gap_rmsd < 0.05,
        "Post-gap reconstruction RMSD must be < 0.05 A, got {post_gap_rmsd:.4}"
    );

    let (_, hse_summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_with_input(&pvault_3d::HseSapInput {
            residues: Some(&c1.residues),
            polymer_gap_runs: &c1.ensemble.state0.gap_runs,
            ..pvault_3d::HseSapInput::new(&recon1)
        });
    assert_eq!(hse_summary.disulfide_pairs.len(), 1);
    assert_eq!(hse_summary.disulfide_pairs[0].res_i_1based.get(), 56);
    assert_eq!(hse_summary.disulfide_pairs[0].res_j_1based.get(), 57);
    assert!(hse_summary.exposed_free_cysteines.is_empty());

    let dom_post = reader
        .resolve_and_load_chain_by_selector("P12345/95-120")
        .unwrap();
    assert_eq!(dom_post.span.start_1based(), 95);
    assert_eq!(dom_post.residues, &seq1[56..82]);
    let dom_sub = reader
        .resolve_and_load_chain_by_selector("P12345/95-106")
        .unwrap();
    assert_eq!(dom_sub.span.start_1based(), 95);
    assert_eq!(dom_sub.residues, &seq1[56..68]);
    let dom_straddle = reader
        .resolve_and_load_chain_by_selector("P12345/25-120")
        .unwrap();
    assert_eq!(dom_straddle.span.start_1based(), 25);
    assert_eq!(dom_straddle.residues.len(), 82);

    let c2 = reader.resolve_and_load_chain_by_selector("P99887").unwrap();
    assert_eq!(c2.span.start_1based(), 34);
    assert_eq!(
        soa_3d.chain_gap_runs(c2.chain_id.get() as usize),
        &[PolymerGapRun {
            atom_idx: 15,
            missing_residues: 13,
        }]
    );
    let recon2 = c2.ensemble.state0.reconstruct_full(&c2.residues).unwrap();
    let gap_jump = pvault_3d::nerf::dist(recon2[14].c, recon2[15].n);
    assert!(
        (gap_jump - 18.0).abs() < 0.05,
        "18 A missing-density gap must be preserved across merge_p3d_vaults, got {gap_jump:.3} A"
    );
}

fn write_p3d_migration_fixture_shards(
    pdb_dir: &std::path::Path,
    afdb_dir: &std::path::Path,
    tmp_dir: &std::path::Path,
) -> std::path::PathBuf {
    use pvault_3d::nerf::synthesize_ideal_backbone;

    let seq = [Residue::A; 30];
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 30];
    let atoms = synthesize_ideal_backbone(&seq, &angles);

    let mut pdb1 = String::from(
        "HEADER    KINASE SUBCHAIN                         01-JAN-26   1SUB\n\
         REMARK   2 RESOLUTION.    1.90 ANGSTROMS.\n",
    );
    let mut serial1 = 0u32;
    for (idx, atom) in atoms.iter().enumerate() {
        format_pdb_residue_atoms(
            &mut pdb1,
            &mut serial1,
            &PdbResidueAtomRow {
                chain_id: 'A',
                res_seq: 17 + i32::try_from(idx).unwrap(),
                alt_loc: ' ',
                res_3: "ALA",
                atom,
                cys_sg: None,
            },
        );
    }
    pdb1.push_str("END\n");
    fs::write(pdb_dir.join("pdb1sub.ent"), &pdb1).unwrap();

    let mut pdb2 =
        String::from("HEADER    ALPHAFOLD FULL CHAIN                    01-JAN-26   AF31\n");
    let mut serial2 = 0u32;
    for (idx, atom) in atoms.iter().enumerate() {
        format_pdb_residue_atoms(
            &mut pdb2,
            &mut serial2,
            &PdbResidueAtomRow {
                chain_id: 'A',
                res_seq: 1 + i32::try_from(idx).unwrap(),
                alt_loc: ' ',
                res_3: "ALA",
                atom,
                cys_sg: None,
            },
        );
    }
    pdb2.push_str("END\n");
    fs::write(afdb_dir.join("AF-P31677-F1-model_v4.pdb"), &pdb2).unwrap();

    let sifts_path = tmp_dir.join("sifts_mig.tsv");
    fs::write(
        &sifts_path,
        "# SIFTS 9-column mapping\n\
         PDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n\
         1sub\tA\tP00533\t1\t30\t17\t46\t17\t46\n",
    )
    .unwrap();
    sifts_path
}

fn build_legacy_pvault30_p3d_quartet(tmp_dir: &std::path::Path) -> std::path::PathBuf {
    use pvault_core::types::StructureSource;
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, ingest_3d_path, merge_p3d_vaults};
    use pvault_storage::format::simulate_legacy_pvault30_p3d_quartet;

    let pdb_dir = tmp_dir.join("pdb_src");
    let afdb_dir = tmp_dir.join("afdb_src");
    fs::create_dir_all(&pdb_dir).unwrap();
    fs::create_dir_all(&afdb_dir).unwrap();
    let sifts_path = write_p3d_migration_fixture_shards(&pdb_dir, &afdb_dir, tmp_dir);

    let shard_pdb = tmp_dir.join("shard_pdb.p3d");
    let shard_afdb = tmp_dir.join("shard_afdb.p3d");
    let legacy_p3d = tmp_dir.join("legacy_quartet.p3d");
    ingest_3d_path(
        &pdb_dir,
        &shard_pdb,
        &P3dIngestOptions {
            source_override: Some(StructureSource::WwPdb),
            sifts_uniprot_tsv: Some(sifts_path),
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();
    ingest_3d_path(
        &afdb_dir,
        &shard_afdb,
        &P3dIngestOptions {
            source_override: Some(StructureSource::AfdbSwissProt),
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();
    merge_p3d_vaults(
        &[shard_pdb, shard_afdb],
        &legacy_p3d,
        &P3dIngestOptions::default(),
    )
    .unwrap();

    simulate_legacy_pvault30_p3d_quartet(&legacy_p3d).unwrap();
    legacy_p3d
}

#[test]
fn test_p3d_quartet_pvault30_merge_migration_digest_and_multimember_fail_closed() {
    use pvault_core::types::SequenceTermini;
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, merge_p3d_vaults};
    use pvault_storage::format::p3d_p1d_companion_path;
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use pvault_storage::p3d::StructureVaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let legacy_p3d = build_legacy_pvault30_p3d_quartet(tmp.path());

    // Strict reader MUST reject legacy quartet.
    assert!(StructureVaultReader::open_path(&legacy_p3d).is_err());

    // Zero-redecode merge-3d without UniProtRef migrates cleanly to PVAULT31 + PVPACK11 + PVSOA21.
    set_global_uniprot_reference(None);
    let mig_no_ref = tmp.path().join("migrated_no_ref.p3d");
    merge_p3d_vaults(
        std::slice::from_ref(&legacy_p3d),
        &mig_no_ref,
        &P3dIngestOptions::default(),
    )
    .unwrap();
    let r_no_ref = StructureVaultReader::open_path(&mig_no_ref).unwrap();
    let sub_no_ref = r_no_ref
        .resolve_and_load_chain_by_selector("P00533")
        .unwrap();
    let afdb_no_ref = r_no_ref
        .resolve_and_load_chain_by_selector("P31677")
        .unwrap();
    assert_eq!(sub_no_ref.span.start_1based(), 17);
    assert_eq!(sub_no_ref.termini, SequenceTermini::NONE);
    assert_eq!(afdb_no_ref.span.start_1based(), 1);
    assert_eq!(afdb_no_ref.termini, SequenceTermini::BOTH_INTACT);
    let p1d_no_ref =
        VaultReader::open(LocalMmapStorage::open(&p3d_p1d_companion_path(&mig_no_ref)).unwrap())
            .unwrap();

    // Now run merge-3d with UniProtReferenceTable (P00533 len=46 intact C-term; P31677 Fragment).
    let dat_bytes = b"\
ID   EGFR_HUMAN              Reviewed;          46 AA.\n\
AC   P00533;\n\
DE   RecName: Full=Epidermal growth factor receptor;\n\
OX   NCBI_TaxID=9606;\n\
PE   1: Evidence at protein level;\n\
//\n\
ID   OTSA_ECOLI              Reviewed;          30 AA.\n\
AC   P31677;\n\
DE   RecName: Full=Trehalose-6-phosphate synthase;\n\
DE   Flags: Fragment;\n\
OX   NCBI_TaxID=83333;\n\
PE   1: Evidence at protein level;\n\
//\n";
    let mut ref_table_inner = UniProtReferenceTable::new();
    ref_table_inner
        .parse_sprot_dat_reader(&dat_bytes[..])
        .unwrap();
    let ref_table = Arc::new(ref_table_inner);
    set_global_uniprot_reference(Some(ref_table));
    let mig_with_ref = tmp.path().join("migrated_with_ref.p3d");
    let merge_res = merge_p3d_vaults(
        std::slice::from_ref(&legacy_p3d),
        &mig_with_ref,
        &P3dIngestOptions::default(),
    );
    set_global_uniprot_reference(None);
    merge_res.unwrap();

    let r_with_ref = StructureVaultReader::open_path(&mig_with_ref).unwrap();
    let sub_with_ref = r_with_ref
        .resolve_and_load_chain_by_selector("P00533")
        .unwrap();
    let afdb_with_ref = r_with_ref
        .resolve_and_load_chain_by_selector("P31677")
        .unwrap();
    assert_eq!(sub_with_ref.termini, SequenceTermini::INTACT_C);
    assert_eq!(afdb_with_ref.termini, SequenceTermini::NONE);

    let p1d_with_ref =
        VaultReader::open(LocalMmapStorage::open(&p3d_p1d_companion_path(&mig_with_ref)).unwrap())
            .unwrap();
    assert_ne!(
        r_no_ref.provenance().biological_content_digest,
        r_with_ref.provenance().biological_content_digest,
        ".p3d biological_content_digest must reflect --uniprot-ref SequenceTermini resolution"
    );
    assert_ne!(
        p1d_no_ref.provenance().biological_content_digest,
        p1d_with_ref.provenance().biological_content_digest,
        ".p3d.p1d biological_content_digest must reflect --uniprot-ref SequenceTermini resolution"
    );

    assert_multimember_pvault30_fails_closed(tmp.path());
    assert_pvault31_afdb_decorated_merge_updates_termini_and_digests(tmp.path());
}

fn build_pvault31_afdb_decorated_shard(tmp_dir: &std::path::Path) -> std::path::PathBuf {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::{CanonicalSpan0, StructureSource};
    use pvault_storage::metadata::set_global_uniprot_reference;
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

    set_global_uniprot_reference(None);
    let residues = vec![Residue::A; 30];
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 30];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();

    let shard_path = tmp_dir.join("v31_afdb_decorated.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(tmp_dir);
    for (accession, span) in [
        (
            "AF-Q9FRAG-F1-model_v4",
            CanonicalSpan0::from_raw(0, 30).unwrap(),
        ),
        ("Q8WZ42-F2", CanonicalSpan0::from_raw(20, 30).unwrap()),
    ] {
        writer
            .add_chain(P3dChainInput {
                accession: accession.to_owned(),
                secondary_accession: None,
                description: "Predicted structure".to_owned(),
                tax_id: TaxId::new(9606),
                span,
                resolution: None,
                source: StructureSource::AfdbSwissProt,
                col0_quality_q: 90,
                col1_worst_quality_q: 80,
                residues: residues.clone(),
                states_3di: states_3di.clone(),
                state0_frame: frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .unwrap();
    }
    writer.finish(&shard_path).unwrap();
    shard_path
}

fn assert_pvault31_afdb_decorated_merge_updates_termini_and_digests(tmp_dir: &std::path::Path) {
    use pvault_core::types::{P3dChainId, SequenceTermini};
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, merge_p3d_vaults};
    use pvault_storage::format::p3d_p1d_companion_path;
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use pvault_storage::p3d::StructureVaultReader;
    use std::sync::Arc;

    let shard_path = build_pvault31_afdb_decorated_shard(tmp_dir);
    let r_before = StructureVaultReader::open_path(&shard_path).unwrap();
    let p1d_before =
        VaultReader::open(LocalMmapStorage::open(&p3d_p1d_companion_path(&shard_path)).unwrap())
            .unwrap();
    let c0_before = r_before.load_chain(P3dChainId::new(0).unwrap()).unwrap();
    let c1_before = r_before.load_chain(P3dChainId::new(1).unwrap()).unwrap();
    assert_eq!(c0_before.accession, "AF-Q9FRAG-F1-model_v4");
    assert_eq!(c0_before.termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(c1_before.accession, "Q8WZ42-F2");
    assert_eq!(c1_before.termini, SequenceTermini::NONE);

    let dat_bytes = b"\
ID   FRAG_HUMAN              Reviewed;          30 AA.\n\
AC   Q9FRAG;\n\
DE   RecName: Full=Truncated test entry;\n\
DE   Flags: Fragment;\n\
OX   NCBI_TaxID=9606;\n\
PE   1: Evidence at protein level;\n\
//\n\
ID   TITIN_HUMAN             Reviewed;          50 AA.\n\
AC   Q8WZ42;\n\
DE   RecName: Full=Multi-window C-terminal tile test;\n\
OX   NCBI_TaxID=9606;\n\
PE   1: Evidence at protein level;\n\
//\n";
    let mut ref_inner = UniProtReferenceTable::new();
    ref_inner.parse_sprot_dat_reader(&dat_bytes[..]).unwrap();
    set_global_uniprot_reference(Some(Arc::new(ref_inner)));
    let merged_path = tmp_dir.join("v31_afdb_decorated_merged.p3d");
    let merge_res = merge_p3d_vaults(
        std::slice::from_ref(&shard_path),
        &merged_path,
        &P3dIngestOptions::default(),
    );
    set_global_uniprot_reference(None);
    merge_res.unwrap();

    let r_after = StructureVaultReader::open_path(&merged_path).unwrap();
    let p1d_after =
        VaultReader::open(LocalMmapStorage::open(&p3d_p1d_companion_path(&merged_path)).unwrap())
            .unwrap();
    let c0_after = r_after.load_chain(P3dChainId::new(0).unwrap()).unwrap();
    let c1_after = r_after.load_chain(P3dChainId::new(1).unwrap()).unwrap();
    assert_eq!(c0_after.accession, "AF-Q9FRAG-F1-model_v4");
    assert_eq!(c0_after.termini, SequenceTermini::NONE);
    assert_eq!(c1_after.accession, "Q8WZ42-F2");
    assert_eq!(c1_after.termini, SequenceTermini::INTACT_C);
    assert_eq!(
        p1d_after.seq_termini_at(SeqId::new(0).unwrap()),
        SequenceTermini::NONE
    );
    assert_eq!(
        p1d_after.seq_termini_at(SeqId::new(1).unwrap()),
        SequenceTermini::INTACT_C
    );
    assert_ne!(
        r_before.provenance().biological_content_digest,
        r_after.provenance().biological_content_digest,
        ".p3d biological_content_digest must update on AFDB-decorated PVAULT31 merge-3d"
    );
    assert_ne!(
        p1d_before.provenance().biological_content_digest,
        p1d_after.provenance().biological_content_digest,
        ".p3d.p1d biological_content_digest must update on AFDB-decorated PVAULT31 merge-3d"
    );
}

fn assert_multimember_pvault30_fails_closed(tmp_dir: &std::path::Path) {
    use pvault_storage::format::simulate_legacy_pvault30_vault;

    let (stockholm_str, _) = generate_stockholm_corpus(1, 3, 24);
    let multi_pvault = tmp_dir.join("multi_legacy.pvault");
    let mut seq_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm_str.as_bytes()), |c| {
        seq_writer.add_cluster(c)
    })
    .unwrap();
    seq_writer.finish(&multi_pvault).unwrap();
    simulate_legacy_pvault30_vault(&multi_pvault).unwrap();
    assert!(LocalMmapStorage::open(&multi_pvault).is_err());
    assert!(LocalMmapStorage::open_for_merge(&multi_pvault).is_err());
}
