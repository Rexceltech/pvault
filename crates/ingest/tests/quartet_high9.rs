#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_with_lut_into};
use pvault_core::types::{ClusterId, SeqId, TaxId, TopologyMode};
use pvault_ingest::a3m_ingest::{
    ColabFoldTsvQuartet, MAX_QUARTET_SEQ_LEN, QuartetCorpusLimits,
    last_quartet_oversize_skipped_count, parse_colabfold_tsv_quartet_into_writer_with_limits,
    parse_colabfold_tsv_quartet_with_limits, resolve_colabfold_tsv_quartet,
};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::metadata::SortedStemJoinCursor;
use pvault_storage::metadata::accession::{AccessionRange, decompose_accession};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::num::NonZeroU32;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemberSnapshot {
    accession: String,
    description: String,
    tax_id: Option<TaxId>,
    seq_len: u16,
    range: Option<AccessionRange>,
    a3m_row: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ClusterSnapshot {
    family_name: String,
    members: Vec<MemberSnapshot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VaultSnapshot {
    dataset_uuid: [u8; 16],
    clusters: Vec<ClusterSnapshot>,
}

struct SyntheticSeqRecord {
    mid: u32,
    header: Option<String>,
    seq: Vec<u8>,
}

impl SyntheticSeqRecord {
    fn hdr(mid: u32, header: &str, seq: Vec<u8>) -> Self {
        Self {
            mid,
            header: Some(header.to_owned()),
            seq,
        }
    }

    fn no_hdr(mid: u32, seq: Vec<u8>) -> Self {
        Self {
            mid,
            header: None,
            seq,
        }
    }
}

struct SyntheticAlnRow {
    mid: u32,
    q_start: u32,
    q_end: u32,
    q_len: u32,
    t_start: u32,
    t_end: u32,
    t_len: u32,
    cigar: String,
}

impl SyntheticAlnRow {
    fn row(mid: u32, q: (u32, u32, u32), t: (u32, u32, u32), cigar: &str) -> Self {
        Self {
            mid,
            q_start: q.0,
            q_end: q.1,
            q_len: q.2,
            t_start: t.0,
            t_end: t.1,
            t_len: t.2,
            cigar: cigar.to_owned(),
        }
    }
}

struct SyntheticFixture {
    records: Vec<SyntheticSeqRecord>,
    clusters: Vec<(u32, Vec<SyntheticAlnRow>)>,
}

fn deterministic_seq(seed: usize, len: usize) -> Vec<u8> {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    (0..len).map(|i| AA[(seed + i * 7) % AA.len()]).collect()
}

fn write_tsv_quartet(dir: &Path, fixture: &SyntheticFixture) -> ColabFoldTsvQuartet {
    let hdr_path = dir.join("quartet_h.tsv");
    let seq_path = dir.join("quartet_seq.tsv");
    let aln_path = dir.join("quartet_aln.tsv");

    let mut hdr_f = fs::File::create(&hdr_path).unwrap();
    // Emit headers in reverse mid order so UnifiedSpool exercises OrphanHeaderStore as well.
    for rec in fixture.records.iter().rev() {
        if let Some(ref h) = rec.header {
            writeln!(hdr_f, "{}\t{h}", rec.mid).unwrap();
        }
    }

    let mut seq_f = fs::File::create(&seq_path).unwrap();
    for rec in &fixture.records {
        write!(seq_f, "{}\t", rec.mid).unwrap();
        seq_f.write_all(&rec.seq).unwrap();
        seq_f.write_all(b"\n").unwrap();
    }

    let mut aln_f = fs::File::create(&aln_path).unwrap();
    for (cid, rows) in &fixture.clusters {
        for r in rows {
            writeln!(
                aln_f,
                "{cid}\t{}\t250\t0.95\t1.0E-50\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.mid, r.q_start, r.q_end, r.q_len, r.t_start, r.t_end, r.t_len, r.cigar
            )
            .unwrap();
        }
    }

    ColabFoldTsvQuartet {
        header: hdr_path,
        aln: aln_path,
        seq: seq_path,
    }
}

fn write_ffindex_pair<I, F>(dir: &Path, name: &str, ids: I, mut write_payload: F)
where
    I: IntoIterator<Item = u32>,
    F: FnMut(u32, &mut Vec<u8>),
{
    let mut data_f = fs::File::create(dir.join(name)).unwrap();
    let mut idx_f = fs::File::create(dir.join(format!("{name}.index"))).unwrap();
    let mut offset = 0u64;
    let mut buf = Vec::new();
    for id in ids {
        buf.clear();
        write_payload(id, &mut buf);
        data_f.write_all(&buf).unwrap();
        data_f.write_all(b"\n\0").unwrap();
        let byte_len = (buf.len() + 2) as u64;
        writeln!(idx_f, "{id}\t{offset}\t{byte_len}").unwrap();
        offset += byte_len;
    }
}

fn write_exprofile_ffindex_quartet(dir: &Path, fixture: &SyntheticFixture) -> ColabFoldTsvQuartet {
    fs::create_dir_all(dir).unwrap();
    let hdr_records: Vec<&SyntheticSeqRecord> = fixture
        .records
        .iter()
        .filter(|r| r.header.is_some())
        .collect();
    write_ffindex_pair(
        dir,
        "testdb_seq_h",
        hdr_records.iter().map(|r| r.mid),
        |mid, out| {
            let rec = hdr_records.iter().find(|r| r.mid == mid).unwrap();
            out.extend_from_slice(rec.header.as_deref().unwrap().as_bytes());
        },
    );
    write_ffindex_pair(
        dir,
        "testdb_seq",
        fixture.records.iter().map(|r| r.mid),
        |mid, out| {
            let rec = fixture.records.iter().find(|r| r.mid == mid).unwrap();
            out.extend_from_slice(&rec.seq);
        },
    );
    let profile_ids: Vec<u32> = (0..u32::try_from(fixture.clusters.len()).unwrap()).collect();
    write_ffindex_pair(dir, "testdb_aln", profile_ids, |pid, out| {
        let (_, rows) = &fixture.clusters[pid as usize];
        for (idx, r) in rows.iter().enumerate() {
            if idx > 0 {
                out.push(b'\n');
            }
            let mut line = String::new();
            let _ = write!(
                line,
                "{} 250 0.95 1.0E-50 {} {} {} {} {} {} {}",
                r.mid, r.q_start, r.q_end, r.q_len, r.t_start, r.t_end, r.t_len, r.cigar
            );
            out.extend_from_slice(line.as_bytes());
        }
    });
    resolve_colabfold_tsv_quartet(dir).unwrap()
}

fn snapshot_vault<S: VaultStorage>(reader: &VaultReader<S>) -> VaultSnapshot {
    let view = reader.index_view();
    let num_clusters = u32::try_from(view.header().num_clusters).unwrap();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let mut clusters = Vec::with_capacity(num_clusters as usize);

    for raw_cid in 0..num_clusters {
        let cid = ClusterId::new(raw_cid).unwrap();
        let meta = view.cluster_meta(cid).unwrap();
        let profile = reader.unpack_centroid_profile(cid).unwrap();
        let block_bytes = reader
            .storage()
            .fetch_extent(meta.delta_extent().unwrap())
            .unwrap();
        let (_, fam_cow) = reader.family_for_cluster(cid).unwrap();
        let mut members = Vec::with_capacity(meta.member_count as usize);

        for m_idx in 0..meta.member_count {
            let seq_id = SeqId::new(meta.first_seq_id + m_idx).unwrap();
            let (entry, role) = view.resolve_cluster_member(cid, &meta, seq_id).unwrap();
            let mut a3m_row = Vec::with_capacity(profile.residues.len() + 8);
            if let Some(rec) = role.slice_from_block(&block_bytes) {
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_row).unwrap();
            } else {
                pvault_core::simd::extend_residues_ascii_upper(&mut a3m_row, &profile.residues);
            }
            let (acc, desc) = reader.metadata().get_header(seq_id).unwrap();
            let range = decompose_accession(&acc).range;
            members.push(MemberSnapshot {
                accession: acc,
                description: desc,
                tax_id: reader.metadata().seq_tax_id(seq_id),
                seq_len: entry.seq_len,
                range,
                a3m_row,
            });
        }
        clusters.push(ClusterSnapshot {
            family_name: fam_cow.into_owned(),
            members,
        });
    }

    VaultSnapshot {
        dataset_uuid: view.header().dataset_uuid,
        clusters,
    }
}

fn ingest_quartet_mode(
    quartet: &ColabFoldTsvQuartet,
    out_dir: &Path,
    tag: &str,
    limits: QuartetCorpusLimits,
    via_callback: bool,
) -> (VaultReader<LocalMmapStorage>, u64) {
    let spool_dir = out_dir.join(format!("spool_{tag}"));
    fs::create_dir_all(&spool_dir).unwrap();
    let vault_path = out_dir.join(format!("{tag}.pvault"));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(&spool_dir);
    if via_callback {
        parse_colabfold_tsv_quartet_with_limits(quartet, &spool_dir, limits, |c| {
            writer.add_cluster(c)
        })
        .unwrap();
    } else {
        parse_colabfold_tsv_quartet_into_writer_with_limits(
            quartet,
            &spool_dir,
            limits,
            &mut writer,
        )
        .unwrap();
    }
    let skipped = last_quartet_oversize_skipped_count();
    writer.finish(&vault_path).unwrap();
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    reader.verify_checksums().unwrap();
    (reader, skipped)
}

fn build_subslice_provenance_fixture() -> SyntheticFixture {
    let c0_seq = deterministic_seq(0, 250);
    let mut egfr_sp_1210 = deterministic_seq(11, 1210);
    egfr_sp_1210[712..=961].copy_from_slice(&c0_seq);

    let mut egfr_ur_1210 = deterministic_seq(22, 1210);
    egfr_ur_1210[712..=961].copy_from_slice(&c0_seq);
    egfr_ur_1210[720] = b'W';

    let mut full_250 = c0_seq.clone();
    full_250[5] = b'Y';

    let mut preranged_400 = deterministic_seq(33, 400);
    preranged_400[10..=59].copy_from_slice(&c0_seq[0..50]);

    let mut repid_120 = deterministic_seq(44, 120);
    repid_120[10..=59].copy_from_slice(&c0_seq[0..50]);

    let mut nohdr_80 = deterministic_seq(55, 80);
    nohdr_80[5..=54].copy_from_slice(&c0_seq[0..50]);

    let records = vec![
        SyntheticSeqRecord::hdr(
            1,
            "UniRef100_C00001_HUMAN Receptor tyrosine kinase centroid OX=9606",
            c0_seq,
        ),
        SyntheticSeqRecord::hdr(
            2,
            "sp|P00533|EGFR_HUMAN Epidermal growth factor receptor OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2",
            egfr_sp_1210,
        ),
        SyntheticSeqRecord::hdr(
            3,
            "UniRef100_P00533 Cluster: Epidermal growth factor receptor n=5 Tax=Homo sapiens TaxID=9606 RepID=EGFR_HUMAN",
            egfr_ur_1210,
        ),
        SyntheticSeqRecord::hdr(
            4,
            "UniRef100_Q9Y261_MOUSE Hepatocyte factor OX=10090",
            full_250,
        ),
        SyntheticSeqRecord::hdr(
            5,
            "P00533/101-500 Receptor kinase domain fragment OX=9606",
            preranged_400,
        ),
        SyntheticSeqRecord::hdr(
            6,
            "UniRef100_A0A00001_ECOLI Cluster: Kinase n=1 Tax=Escherichia coli TaxID=562 RepID=A0A00001_ECOLI",
            repid_120,
        ),
        SyntheticSeqRecord::no_hdr(77, nohdr_80),
    ];

    let q250 = (0, 249, 250);
    let q50 = (0, 49, 250);
    let rows = vec![
        SyntheticAlnRow::row(1, q250, (0, 249, 250), "250M"),
        SyntheticAlnRow::row(2, q250, (712, 961, 1210), "250M"),
        SyntheticAlnRow::row(3, q250, (712, 961, 1210), "250M"),
        SyntheticAlnRow::row(4, q250, (0, 249, 250), "250M"),
        SyntheticAlnRow::row(5, q50, (10, 59, 400), "50M"),
        SyntheticAlnRow::row(6, q50, (10, 59, 120), "50M"),
        SyntheticAlnRow::row(77, q50, (5, 54, 80), "50M"),
    ];

    SyntheticFixture {
        records,
        clusters: vec![(1, rows)],
    }
}

fn assert_subslice_reader_invariants(reader: &VaultReader<LocalMmapStorage>, snap: &VaultSnapshot) {
    assert_eq!(snap.clusters.len(), 1);
    let members = &snap.clusters[0].members;
    assert_eq!(members.len(), 7);

    // 0: Centroid (full-length 250 aa -> no range)
    assert_eq!(members[0].accession, "UniRef100_C00001_HUMAN");
    assert_eq!(members[0].seq_len, 250);
    assert_eq!(members[0].range, None);

    // 1: sp|P00533|EGFR_HUMAN sliced at 712..=961 -> /713-962
    assert_eq!(members[1].accession, "sp|P00533|EGFR_HUMAN/713-962");
    assert_eq!(members[1].seq_len, 250);
    assert_eq!(
        members[1].range,
        Some(AccessionRange {
            start: 713,
            span: 249
        })
    );

    // 2: UniRef100_P00533 sliced at 712..=961 -> /713-962
    assert_eq!(members[2].accession, "UniRef100_P00533/713-962");
    assert_eq!(members[2].seq_len, 250);
    assert_eq!(
        members[2].range,
        Some(AccessionRange {
            start: 713,
            span: 249
        })
    );

    // 3: Full-length 250-aa member aligned 0..=249 -> unchanged bare accession, AccessionRange = None
    assert_eq!(members[3].accession, "UniRef100_Q9Y261_MOUSE");
    assert_eq!(members[3].seq_len, 250);
    assert_eq!(members[3].range, None);

    // 4: Pre-ranged P00533/101-500 sliced at 10..=59 -> P00533/111-160
    assert_eq!(members[4].accession, "P00533/111-160");
    assert_eq!(members[4].seq_len, 50);
    assert_eq!(
        members[4].range,
        Some(AccessionRange {
            start: 111,
            span: 49
        })
    );

    // 5: RepID= sentinel integrity on locally sliced member
    assert_eq!(members[5].accession, "UniRef100_A0A00001_ECOLI/11-60");
    assert_eq!(
        members[5].description,
        "Cluster: Kinase n=1 Tax=Escherichia coli TaxID=562 RepID=A0A00001_ECOLI"
    );
    assert_eq!(
        members[5].range,
        Some(AccessionRange {
            start: 11,
            span: 49
        })
    );

    // 6: Missing-header fallback -> seq_77/6-55
    assert_eq!(members[6].accession, "seq_77/6-55");
    assert_eq!(
        members[6].range,
        Some(AccessionRange { start: 6, span: 49 })
    );

    // Bare stem lookup ("P00533") resolves all 3 ranged P00533 homologs (SeqId 1, 2, 4)
    let p00533_bm = reader
        .metadata()
        .bitmap_for_accession_prefix("P00533", None);
    let p00533_ids: Vec<u32> = p00533_bm.iter().collect();
    assert_eq!(p00533_ids, vec![1, 2, 4]);

    // Sub-chain domain join cursor (`SortedStemJoinCursor`) sees exact binary `AccessionRange`s
    let mut cursor = SortedStemJoinCursor::new(reader.metadata());
    let mut bare_ranges = Vec::new();
    cursor.scan_stem_matches("P00533", NonZeroU32::MAX, |entry| {
        let q = entry.to_domain_query();
        bare_ranges.push((
            q.bare_accession.to_owned(),
            q.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        ));
    });
    assert_eq!(bare_ranges, vec![("P00533".to_owned(), Some((111, 160)))]);

    let mut sp_ranges = Vec::new();
    cursor.scan_stem_matches("sp|P00533|EGFR_HUMAN", NonZeroU32::MAX, |entry| {
        let q = entry.to_domain_query();
        sp_ranges.push((
            q.bare_accession.to_owned(),
            q.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        ));
    });
    assert_eq!(sp_ranges, vec![("P00533".to_owned(), Some((713, 962)))]);
}

#[test]
fn test_subsequence_accession_range_across_in_memory_direct_ffindex_and_unified_spool() {
    let tmp = tempfile::tempdir().unwrap();
    let tsv_dir = tmp.path().join("tsv");
    let ff_dir = tmp.path().join("ffindex");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&tsv_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let fixture = build_subslice_provenance_fixture();
    let tsv_q = write_tsv_quartet(&tsv_dir, &fixture);
    let ff_q = write_exprofile_ffindex_quartet(&ff_dir, &fixture);
    let low_mem = QuartetCorpusLimits {
        max_in_memory_arena_bytes: 0,
        max_dense_mem_id: 0,
    };

    let (r_mem, sk_mem) = ingest_quartet_mode(
        &tsv_q,
        &out_dir,
        "tsv_mem",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_tsv_spool, sk_tsv_spool) =
        ingest_quartet_mode(&tsv_q, &out_dir, "tsv_spool", low_mem, false);
    let (r_ff_direct, sk_ff_direct) = ingest_quartet_mode(
        &ff_q,
        &out_dir,
        "ff_direct",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_ff_spool, sk_ff_spool) =
        ingest_quartet_mode(&ff_q, &out_dir, "ff_spool", low_mem, false);
    let (r_cb_spool, sk_cb_spool) =
        ingest_quartet_mode(&ff_q, &out_dir, "ff_cb_spool", low_mem, true);

    assert_eq!(sk_mem, 0);
    assert_eq!(sk_tsv_spool, 0);
    assert_eq!(sk_ff_direct, 0);
    assert_eq!(sk_ff_spool, 0);
    assert_eq!(sk_cb_spool, 0);

    let snap_mem = snapshot_vault(&r_mem);
    let snap_tsv_spool = snapshot_vault(&r_tsv_spool);
    let snap_ff_direct = snapshot_vault(&r_ff_direct);
    let snap_ff_spool = snapshot_vault(&r_ff_spool);
    let snap_cb_spool = snapshot_vault(&r_cb_spool);

    assert_subslice_reader_invariants(&r_mem, &snap_mem);
    assert_subslice_reader_invariants(&r_tsv_spool, &snap_tsv_spool);
    assert_subslice_reader_invariants(&r_ff_direct, &snap_ff_direct);
    assert_subslice_reader_invariants(&r_ff_spool, &snap_ff_spool);
    assert_eq!(snap_mem, snap_tsv_spool);
    assert_eq!(snap_mem, snap_ff_direct);
    assert_eq!(snap_mem, snap_ff_spool);
    assert_eq!(snap_mem, snap_cb_spool);
}

fn build_oversize_and_boundary_fixture() -> SyntheticFixture {
    assert_eq!(MAX_QUARTET_SEQ_LEN, 65_535);
    let c_valid = deterministic_seq(101, 250);
    let mut seq_65535 = deterministic_seq(102, MAX_QUARTET_SEQ_LEN);
    seq_65535[65_500..=65_534].copy_from_slice(&c_valid[0..35]);

    let mut pre_overflow_100 = deterministic_seq(107, 100);
    pre_overflow_100[40..=89].copy_from_slice(&c_valid[0..50]);

    let records = vec![
        SyntheticSeqRecord::hdr(
            1,
            "UniRef100_VALID_REP Valid 250aa centroid OX=9606",
            c_valid.clone(),
        ),
        SyntheticSeqRecord::hdr(
            10,
            "UniRef100_MAX65535_HUMAN Boundary 65535aa protein OX=9606",
            seq_65535,
        ),
        SyntheticSeqRecord::hdr(
            20,
            "UniRef100_TITIN70K_REP Giant 70000aa centroid OX=9606",
            deterministic_seq(103, 70_000),
        ),
        SyntheticSeqRecord::hdr(
            21,
            "UniRef100_ORPHAN_MEM21 Member of skipped giant cluster OX=9606",
            c_valid,
        ),
        SyntheticSeqRecord::hdr(
            30,
            "UniRef100_ADHESIN70K_LOW Giant member low window OX=562",
            deterministic_seq(104, 70_000),
        ),
        SyntheticSeqRecord::hdr(
            31,
            "UniRef100_ADHESIN70K_HIGH Giant member high window OX=562",
            deterministic_seq(105, 70_000),
        ),
        SyntheticSeqRecord::hdr(
            40,
            "UniRef100_UNREF70K Giant unreferenced singleton OX=562",
            deterministic_seq(106, 70_000),
        ),
        SyntheticSeqRecord::hdr(
            50,
            "UniRef100_MEGA1M1 Ultra-giant >1MiB sequence OX=562",
            vec![b'A'; 1_100_000],
        ),
        SyntheticSeqRecord::hdr(
            60,
            "P99999/65500-65535 Pre-ranged near u16 ceiling OX=9606",
            pre_overflow_100,
        ),
    ];

    let q250 = (0, 249, 250);
    let cluster_valid = (
        1,
        vec![
            SyntheticAlnRow::row(1, q250, (0, 249, 250), "250M"),
            SyntheticAlnRow::row(10, (0, 34, 250), (65_500, 65_534, 65_535), "35M"),
            SyntheticAlnRow::row(30, q250, (10, 259, 70_000), "250M"),
            SyntheticAlnRow::row(31, q250, (68_000, 68_249, 70_000), "250M"),
            SyntheticAlnRow::row(50, q250, (0, 249, 1_100_000), "250M"),
            SyntheticAlnRow::row(60, (0, 49, 250), (40, 89, 100), "50M"),
        ],
    );
    let cluster_oversize_rep = (
        20,
        vec![
            SyntheticAlnRow::row(20, (0, 69_999, 70_000), (0, 69_999, 70_000), "70000M"),
            SyntheticAlnRow::row(21, (0, 249, 70_000), (0, 249, 250), "250M"),
        ],
    );
    let cluster_65535_singleton = (
        10,
        vec![SyntheticAlnRow::row(
            10,
            (0, 65_534, 65_535),
            (0, 65_534, 65_535),
            "65535M",
        )],
    );

    SyntheticFixture {
        records,
        clusters: vec![cluster_valid, cluster_oversize_rep, cluster_65535_singleton],
    }
}

#[test]
fn test_unified_oversize_skip_policy_and_65535_boundary_bijection() {
    let tmp = tempfile::tempdir().unwrap();
    let tsv_dir = tmp.path().join("tsv");
    let ff_dir = tmp.path().join("ffindex");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&tsv_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let fixture = build_oversize_and_boundary_fixture();
    let tsv_q = write_tsv_quartet(&tsv_dir, &fixture);
    let ff_q = write_exprofile_ffindex_quartet(&ff_dir, &fixture);
    let low_mem = QuartetCorpusLimits {
        max_in_memory_arena_bytes: 0,
        max_dense_mem_id: 0,
    };

    let (r_mem, sk_mem) = ingest_quartet_mode(
        &tsv_q,
        &out_dir,
        "ov_mem",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_tsv_spool, sk_tsv_spool) =
        ingest_quartet_mode(&tsv_q, &out_dir, "ov_tsv_spool", low_mem, false);
    let (r_ff_direct, sk_ff_direct) = ingest_quartet_mode(
        &ff_q,
        &out_dir,
        "ov_ff_direct",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_ff_spool, sk_ff_spool) =
        ingest_quartet_mode(&ff_q, &out_dir, "ov_ff_spool", low_mem, false);
    let (r_cb_direct, sk_cb_direct) = ingest_quartet_mode(
        &ff_q,
        &out_dir,
        "ov_cb_direct",
        QuartetCorpusLimits::default(),
        true,
    );

    // Exactly 5 oversize sequences (mids 20, 30, 31, 40, 50) skipped across every backend!
    assert_eq!(sk_mem, 5);
    assert_eq!(sk_tsv_spool, 5);
    assert_eq!(sk_ff_direct, 5);
    assert_eq!(sk_ff_spool, 5);
    assert_eq!(sk_cb_direct, 5);

    let snap_mem = snapshot_vault(&r_mem);
    let snap_tsv_spool = snapshot_vault(&r_tsv_spool);
    let snap_ff_direct = snapshot_vault(&r_ff_direct);
    let snap_ff_spool = snapshot_vault(&r_ff_spool);
    let snap_cb_direct = snapshot_vault(&r_cb_direct);

    // Cluster 20 (70,000-aa centroid + mid 21 member) was skipped completely without promoting mid 21.
    // Remaining clusters are Cluster 0 ("UniRef100_VALID_REP" with centroid + 65,535-aa tail slice)
    // and Cluster 1 ("UniRef100_MAX65535_HUMAN" full-length 65,535-aa singleton).
    assert_eq!(snap_mem.clusters.len(), 2);
    assert_eq!(snap_mem.clusters[0].family_name, "UniRef100_VALID_REP");
    assert_eq!(snap_mem.clusters[0].members.len(), 2);
    assert_eq!(
        snap_mem.clusters[0].members[1].accession,
        "UniRef100_MAX65535_HUMAN/65501-65535"
    );
    assert_eq!(snap_mem.clusters[0].members[1].seq_len, 35);
    assert_eq!(
        snap_mem.clusters[0].members[1].range,
        Some(AccessionRange {
            start: 65_501,
            span: 34,
        })
    );

    assert_eq!(snap_mem.clusters[1].family_name, "UniRef100_MAX65535_HUMAN");
    assert_eq!(snap_mem.clusters[1].members.len(), 1);
    assert_eq!(snap_mem.clusters[1].members[0].seq_len, 65_535);
    assert_eq!(snap_mem.clusters[1].members[0].range, None);

    assert_eq!(snap_mem, snap_tsv_spool);
    assert_eq!(snap_mem, snap_ff_direct);
    assert_eq!(snap_mem, snap_ff_spool);
    assert_eq!(snap_mem, snap_cb_direct);
}
