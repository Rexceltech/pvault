#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_with_lut_into};
use pvault_core::types::{
    AlignedCoreSpan, ClusterId, ClusterMemberRole, EmittedRowSpan,
    LARGE_MEMBER_DELTA_ESCAPE_SENTINEL, RawSeqBiophys, Residue, SeqId, SequenceTermini, TaxId,
    TopologyMode, VaultEntityKind, unpack_topology_tm,
};
use pvault_ingest::a3m_ingest::{
    ColabFoldTsvQuartet, MAX_QUARTET_SEQ_LEN, QuartetCorpusLimits,
    last_quartet_oversize_skipped_count, parse_colabfold_tsv_quartet_into_writer_with_limits,
    parse_colabfold_tsv_quartet_with_limits, resolve_colabfold_tsv_quartet,
};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::format::{
    HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS, IntegrityPolicy, PinnedIndexView,
};
use pvault_storage::metadata::SortedStemJoinCursor;
use pvault_storage::metadata::accession::{AccessionRange, decompose_accession};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::num::NonZeroU32;
use std::path::Path;

fn core_span(start_1based: u16, end_1based: u16) -> AlignedCoreSpan {
    AlignedCoreSpan::new(start_1based, end_1based).unwrap()
}

const fn emitted_span(member_start_1based: u16, emitted_non_gap_len: u16) -> EmittedRowSpan {
    EmittedRowSpan {
        member_start_1based,
        emitted_non_gap_len,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemberSnapshot {
    accession: String,
    description: String,
    tax_id: Option<TaxId>,
    seq_len: u16,
    range: Option<AccessionRange>,
    termini: SequenceTermini,
    has_signal_peptide: bool,
    raw_biophys: RawSeqBiophys,
    aligned_span: AlignedCoreSpan,
    emitted_span: EmittedRowSpan,
    full_seq: Vec<u8>,
    a3m_row: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ClusterSnapshot {
    family_name: String,
    members: Vec<MemberSnapshot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VaultSnapshot {
    entity_kind: VaultEntityKind,
    dataset_uuid: [u8; 16],
    biological_digest: Option<[u8; 32]>,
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
    fs::create_dir_all(dir).unwrap();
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
    let soa = view.soa_biophys().unwrap();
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
            let sid_usize = seq_id.get() as usize;
            let (entry, role) = view.resolve_cluster_member(cid, &meta, seq_id).unwrap();
            let (seq_vec, aligned_span) = reader.decode_sequence_and_aligned_span(seq_id).unwrap();
            let mut a3m_row = Vec::with_capacity(profile.residues.len() + 8);
            let emitted = if let Some(rec) = role.slice_from_block(&block_bytes) {
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let (core_span_a3m, emitted) =
                    decode_record_to_a3m_with_lut_into(&ctx, rec, entry.seq_len, &mut a3m_row)
                        .unwrap();
                assert_eq!(core_span_a3m, aligned_span);
                emitted
            } else {
                pvault_core::simd::extend_residues_ascii_upper(&mut a3m_row, &profile.residues);
                EmittedRowSpan::full_length(entry.seq_len)
            };
            let full_seq: Vec<u8> = seq_vec
                .iter()
                .copied()
                .map(Residue::to_ascii_upper)
                .collect();
            let (acc, desc) = reader.metadata().get_header(seq_id).unwrap();
            let range = decompose_accession(&acc).range;
            members.push(MemberSnapshot {
                accession: acc,
                description: desc,
                tax_id: reader.metadata().seq_tax_id(seq_id),
                seq_len: entry.seq_len,
                range,
                termini: reader.seq_termini_at(seq_id),
                has_signal_peptide: soa.has_signal_peptide(sid_usize),
                raw_biophys: reader.seq_biophys_at(seq_id).unwrap(),
                aligned_span,
                emitted_span: emitted,
                full_seq,
                a3m_row,
            });
        }
        clusters.push(ClusterSnapshot {
            family_name: fam_cow.into_owned(),
            members,
        });
    }

    VaultSnapshot {
        entity_kind: reader.entity_kind(),
        dataset_uuid: view.header().dataset_uuid,
        biological_digest: reader
            .provenance()
            .biological_content_digest
            .map(pvault_core::types::BiologicalContentDigest::to_bytes),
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

fn assert_subslice_reader_invariants(
    reader: &VaultReader<LocalMmapStorage>,
    snap: &VaultSnapshot,
    fixture: &SyntheticFixture,
) {
    assert_eq!(snap.entity_kind, VaultEntityKind::FullLengthProtein);
    assert_eq!(snap.clusters.len(), 1);
    let members = &snap.clusters[0].members;
    assert_eq!(members.len(), 7);

    // 0: Centroid (full-length 250 aa -> no range)
    assert_eq!(members[0].accession, "UniRef100_C00001_HUMAN");
    assert_eq!(members[0].seq_len, 250);
    assert_eq!(members[0].range, None);
    assert_eq!(members[0].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[0].aligned_span, core_span(1, 250));
    assert_eq!(members[0].full_seq, fixture.records[0].seq);

    // 1: sp|P00533|EGFR_HUMAN aligned at 712..=961 -> un-suffixed full-length 1,210 aa + overhangs!
    assert_eq!(members[1].accession, "sp|P00533|EGFR_HUMAN");
    assert_eq!(members[1].seq_len, 1210);
    assert_eq!(members[1].range, None);
    assert_eq!(members[1].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[1].aligned_span, core_span(713, 962));
    assert_eq!(members[1].emitted_span, emitted_span(713, 250));
    assert_eq!(members[1].full_seq, fixture.records[1].seq);

    // 2: UniRef100_P00533 aligned at 712..=961 -> un-suffixed full-length 1,210 aa + overhangs!
    assert_eq!(members[2].accession, "UniRef100_P00533");
    assert_eq!(members[2].seq_len, 1210);
    assert_eq!(members[2].range, None);
    assert_eq!(members[2].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[2].aligned_span, core_span(713, 962));
    assert_eq!(members[2].full_seq, fixture.records[2].seq);

    // 3: Full-length 250-aa member aligned 0..=249 -> bare accession, AlignedCoreSpan 1..=250
    assert_eq!(members[3].accession, "UniRef100_Q9Y261_MOUSE");
    assert_eq!(members[3].seq_len, 250);
    assert_eq!(members[3].range, None);
    assert_eq!(members[3].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[3].aligned_span, core_span(1, 250));
    assert_eq!(members[3].full_seq, fixture.records[3].seq);

    // 4: Pre-ranged P00533/101-500 aligned at 10..=59 -> upstream /101-500 & 400 aa preserved, termini NONE
    assert_eq!(members[4].accession, "P00533/101-500");
    assert_eq!(members[4].seq_len, 400);
    assert_eq!(
        members[4].range,
        Some(AccessionRange {
            start: 101,
            span: 399
        })
    );
    assert_eq!(members[4].termini, SequenceTermini::NONE);
    assert_eq!(members[4].aligned_span, core_span(11, 60));
    assert_eq!(members[4].full_seq, fixture.records[4].seq);

    // 5: RepID= full-length 120-aa member aligned at 10..=59 -> un-suffixed, BOTH_INTACT
    assert_eq!(members[5].accession, "UniRef100_A0A00001_ECOLI");
    assert_eq!(
        members[5].description,
        "Cluster: Kinase n=1 Tax=Escherichia coli TaxID=562 RepID=A0A00001_ECOLI"
    );
    assert_eq!(members[5].seq_len, 120);
    assert_eq!(members[5].range, None);
    assert_eq!(members[5].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[5].aligned_span, core_span(11, 60));
    assert_eq!(members[5].full_seq, fixture.records[5].seq);

    // 6: Missing-header fallback -> un-suffixed seq_77 (80 aa), AlignedCoreSpan 6..=55
    assert_eq!(members[6].accession, "seq_77");
    assert_eq!(members[6].seq_len, 80);
    assert_eq!(members[6].range, None);
    assert_eq!(members[6].termini, SequenceTermini::BOTH_INTACT);
    assert_eq!(members[6].aligned_span, core_span(6, 55));
    assert_eq!(members[6].full_seq, fixture.records[6].seq);

    assert_stem_join_cursor_ranges(reader);
}

fn assert_stem_join_cursor_ranges(reader: &VaultReader<LocalMmapStorage>) {
    // Bare stem lookup ("P00533") resolves all 3 P00533 homologs (SeqId 1, 2, 4)
    let p00533_bm = reader
        .metadata()
        .bitmap_for_accession_prefix("P00533", None);
    let p00533_ids: Vec<u32> = p00533_bm.iter().collect();
    assert_eq!(p00533_ids, vec![1, 2, 4]);

    // SortedStemJoinCursor sees un-ranged full-length sp|P00533|EGFR_HUMAN (None) and ranged P00533/101-500
    let mut cursor = SortedStemJoinCursor::new(reader.metadata());
    let mut bare_ranges = Vec::new();
    cursor.scan_stem_matches("P00533", NonZeroU32::MAX, |entry| {
        let q = entry.to_domain_query();
        bare_ranges.push((
            q.bare_accession.to_owned(),
            q.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        ));
    });
    assert_eq!(bare_ranges, vec![("P00533".to_owned(), Some((101, 500)))]);

    let mut sp_ranges = Vec::new();
    cursor.scan_stem_matches("sp|P00533|EGFR_HUMAN", NonZeroU32::MAX, |entry| {
        let q = entry.to_domain_query();
        sp_ranges.push((
            q.bare_accession.to_owned(),
            q.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        ));
    });
    assert_eq!(sp_ranges, vec![("P00533".to_owned(), None)]);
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

    assert_subslice_reader_invariants(&r_mem, &snap_mem, &fixture);
    assert_subslice_reader_invariants(&r_tsv_spool, &snap_tsv_spool, &fixture);
    assert_subslice_reader_invariants(&r_ff_direct, &snap_ff_direct, &fixture);
    assert_subslice_reader_invariants(&r_ff_spool, &snap_ff_spool, &fixture);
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
    // Remaining clusters are Cluster 0 ("UniRef100_VALID_REP" with centroid + 65,535-aa full-length
    // homolog + pre-ranged P99999/65500-65535 100-aa homolog) and Cluster 1 ("UniRef100_MAX65535_HUMAN"
    // full-length 65,535-aa singleton).
    assert_eq!(snap_mem.clusters.len(), 2);
    assert_eq!(snap_mem.clusters[0].family_name, "UniRef100_VALID_REP");
    assert_eq!(snap_mem.clusters[0].members.len(), 3);
    assert_eq!(
        snap_mem.clusters[0].members[1].accession,
        "UniRef100_MAX65535_HUMAN"
    );
    assert_eq!(snap_mem.clusters[0].members[1].seq_len, 65_535);
    assert_eq!(snap_mem.clusters[0].members[1].range, None);
    assert_eq!(
        snap_mem.clusters[0].members[1].aligned_span,
        core_span(65_501, 65_535)
    );
    assert_eq!(
        snap_mem.clusters[0].members[1].full_seq,
        fixture.records[1].seq
    );

    assert_eq!(
        snap_mem.clusters[0].members[2].accession,
        "P99999/65500-65535"
    );
    assert_eq!(snap_mem.clusters[0].members[2].seq_len, 100);
    assert_eq!(
        snap_mem.clusters[0].members[2].aligned_span,
        core_span(41, 90)
    );
    assert_eq!(
        snap_mem.clusters[0].members[2].full_seq,
        fixture.records[8].seq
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

fn build_signal_peptide_orphan_header_fixture() -> SyntheticFixture {
    // Hydrophobic cleavable signal peptide (1..=22: MKKLLLLLLLLLLLLLLVSAQA) + soluble hydrophilic body
    let sp_prefix = b"MKKLLLLLLLLLLLLLLVSAQA";
    let make_sp_seq = |body_len: usize| -> Vec<u8> {
        let mut s = sp_prefix.to_vec();
        s.extend(std::iter::repeat_n(b'D', body_len / 2));
        s.extend(std::iter::repeat_n(b'K', body_len - body_len / 2));
        s
    };
    let m0_intact = make_sp_seq(108); // 130 aa total, intact N-terminus SP at 1..=22!
    let m0_ranged = m0_intact.clone(); // Identical AA sequence, ranged header /15-144!
    let c0 = m0_intact[10..120].to_vec(); // 110 aa internal slice matching aligned 10..=119

    let m1_frag = make_sp_seq(98); // 120 aa total
    let c1_ranged = m1_frag[5..115].to_vec(); // 110 aa internal slice matching aligned 5..=114

    let c2_intact = make_sp_seq(88); // 110 aa total, intact N-terminus SP!

    let records = vec![
        SyntheticSeqRecord::hdr(
            10,
            "UniRef100_FRAG_CENT Outer membrane protein (Fragment) OX=562",
            c0,
        ),
        SyntheticSeqRecord::hdr(
            11,
            "P0A910/15-144 Outer membrane protein A subrange OX=562",
            m0_ranged,
        ),
        SyntheticSeqRecord::hdr(
            12,
            "sp|P0A910|OMPA_ECOLI Outer membrane protein A OS=Escherichia coli OX=562",
            m0_intact,
        ),
        SyntheticSeqRecord::hdr(
            20,
            "UniRef100_RANGED_CENT/10-119 Ranged centroid OX=562",
            c1_ranged,
        ),
        SyntheticSeqRecord::hdr(
            21,
            "tr|A0A001|FRAG_MEM21 Periplasmic precursor (Fragment) OX=562",
            m1_frag,
        ),
        SyntheticSeqRecord::hdr(
            30,
            "sp|P02925|RBSB_ECOLI Ribose import binding protein OS=Escherichia coli OX=562",
            c2_intact,
        ),
    ];
    let q110 = (0, 109, 110);
    let clusters = vec![
        (
            10,
            vec![
                SyntheticAlnRow::row(10, q110, (0, 109, 110), "110M"),
                SyntheticAlnRow::row(11, q110, (10, 119, 130), "110M"),
                SyntheticAlnRow::row(12, q110, (10, 119, 130), "110M"),
            ],
        ),
        (
            20,
            vec![
                SyntheticAlnRow::row(20, q110, (0, 109, 110), "110M"),
                SyntheticAlnRow::row(21, q110, (5, 114, 120), "110M"),
            ],
        ),
        (
            30,
            vec![SyntheticAlnRow::row(30, q110, (0, 109, 110), "110M")],
        ),
    ];
    SyntheticFixture { records, clusters }
}

fn write_tsv_quartet_in_order(dir: &Path, fixture: &SyntheticFixture) -> ColabFoldTsvQuartet {
    fs::create_dir_all(dir).unwrap();
    let q = write_tsv_quartet(dir, fixture);
    // Overwrite _h.tsv in ascending mid order so UnifiedSpool matches headers inline (0 orphans).
    let mut hdr_f = fs::File::create(&q.header).unwrap();
    for rec in &fixture.records {
        if let Some(ref h) = rec.header {
            writeln!(hdr_f, "{}\t{h}", rec.mid).unwrap();
        }
    }
    q
}

#[test]
fn test_orphan_header_store_fragment_and_ranged_centroid_and_member_biophys_parity() {
    let tmp = tempfile::tempdir().unwrap();
    let fixture = build_signal_peptide_orphan_header_fixture();
    let tsv_inorder = write_tsv_quartet_in_order(&tmp.path().join("tsv_in"), &fixture);
    let tsv_orphan = write_tsv_quartet(&tmp.path().join("tsv_rev"), &fixture);
    let ff_q = write_exprofile_ffindex_quartet(&tmp.path().join("ff"), &fixture);
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let low_mem = QuartetCorpusLimits {
        max_in_memory_arena_bytes: 0,
        max_dense_mem_id: 0,
    };

    let (r_in_spool, _) = ingest_quartet_mode(&tsv_inorder, &out_dir, "in_spool", low_mem, false);
    let (r_rev_spool, _) = ingest_quartet_mode(&tsv_orphan, &out_dir, "rev_spool", low_mem, false);
    let (r_mem, _) = ingest_quartet_mode(
        &tsv_orphan,
        &out_dir,
        "rev_mem",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_ff_direct, _) = ingest_quartet_mode(
        &ff_q,
        &out_dir,
        "ff_direct",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_cb_spool, _) = ingest_quartet_mode(&tsv_orphan, &out_dir, "cb_spool", low_mem, true);

    let s_in = snapshot_vault(&r_in_spool);
    let s_rev = snapshot_vault(&r_rev_spool);
    let s_mem = snapshot_vault(&r_mem);
    let s_ff = snapshot_vault(&r_ff_direct);
    let s_cb = snapshot_vault(&r_cb_spool);

    // Cluster 0: (Fragment) centroid + /15-144 member -> NO signal peptide; intact member -> HAS signal peptide!
    assert_eq!(s_rev.clusters[0].members[0].termini, SequenceTermini::NONE);
    assert!(!s_rev.clusters[0].members[0].has_signal_peptide);
    assert_eq!(s_rev.clusters[0].members[1].termini, SequenceTermini::NONE);
    assert!(!s_rev.clusters[0].members[1].has_signal_peptide);
    assert_eq!(
        s_rev.clusters[0].members[2].termini,
        SequenceTermini::BOTH_INTACT
    );
    assert!(s_rev.clusters[0].members[2].has_signal_peptide);
    // Mature-chain excision prevents misclassifying intact SP as a TM helix, whereas /15-144 keeps it as TM!
    assert!(unpack_topology_tm(s_rev.clusters[0].members[1].raw_biophys.topology_q) >= 1);
    assert_eq!(
        unpack_topology_tm(s_rev.clusters[0].members[2].raw_biophys.topology_q),
        0
    );

    // Cluster 1: /10-119 centroid + (Fragment) member -> NO signal peptide on either!
    assert!(!s_rev.clusters[1].members[0].has_signal_peptide);
    assert!(!s_rev.clusters[1].members[1].has_signal_peptide);
    // Cluster 2: intact singleton centroid -> HAS signal peptide!
    assert!(s_rev.clusters[2].members[0].has_signal_peptide);

    // Order-independent bit-for-bit parity across inline spool, OrphanHeaderStore spool, in-memory, ffindex, and callback!
    assert_eq!(s_in, s_rev);
    assert_eq!(s_in, s_mem);
    assert_eq!(s_in, s_ff);
    assert_eq!(s_in, s_cb);
}

fn append_calibration_cluster_for_large_escape(
    records: &mut Vec<SyntheticSeqRecord>,
    clusters: &mut Vec<(u32, Vec<SyntheticAlnRow>)>,
) {
    // Realistic homolog cluster (`cid = 100`, 64 homologs x "60000M", pct_id = 0% -> id_bucket 0):
    // 1 'A' + 22 'S' + 22 'T' + 20 'G' => H = 1.675 bits (`EntropyBin::Medium` across all 60k cols),
    // concentrating 3.84M substitution observations on 'S'/'T'/'G' so rare aromatic/basic subs
    // (`WCHYFMPKRI`) receive ~9.4 bits/residue (> 73 KiB total frame in `UniRef100_ESCAPE_65K`).
    records.push(SyntheticSeqRecord::hdr(
        100,
        "UniRef100_CALIB_CENT Calibration centroid OX=9606",
        vec![b'A'; 60_000],
    ));
    let mut cal_rows = vec![SyntheticAlnRow::row(
        100,
        (0, 59_999, 60_000),
        (0, 59_999, 60_000),
        "60000M",
    )];
    for idx in 0..64u32 {
        let mid = 101 + idx;
        let aa = if idx < 22 {
            b'S'
        } else if idx < 44 {
            b'T'
        } else {
            b'G'
        };
        records.push(SyntheticSeqRecord::hdr(
            mid,
            &format!("UniRef100_CALIB_{mid} Calibration homolog OX=9606"),
            vec![aa; 60_000],
        ));
        cal_rows.push(SyntheticAlnRow::row(
            mid,
            (0, 59_999, 60_000),
            (0, 59_999, 60_000),
            "60000M",
        ));
    }
    clusters.push((100, cal_rows));
}

fn build_large_frame_65k_quartet_fixture() -> SyntheticFixture {
    const RARE_AA: &[u8; 10] = b"WCHYFMPKRI";

    // 60,000-aa 'A' centroid + 65,000-aa member (`5,000`-aa 5-bit N-prefix = 3,125 B +
    // `60,000` rare `EntropyBin::Medium` subs via compact 6-byte CIGAR `"60000M"` = ~70,000 B rANS)
    // => ~73,150 B frame (> 65,535 B)!
    let centroid = vec![b'A'; 60_000];
    let compact_mem = {
        let mut s = centroid[..500].to_vec();
        s[10] = b'W';
        s
    };
    let mut giant_mem = Vec::with_capacity(65_000);
    giant_mem.extend_from_slice(&deterministic_seq(91, 5_000));
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..60_000usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        giant_mem.push(RARE_AA[usize::try_from(rng % 10).unwrap()]);
    }
    assert_eq!(giant_mem.len(), 65_000);
    let trailing_mem = deterministic_seq(55, 300);

    let mut records = vec![
        SyntheticSeqRecord::hdr(1, "UniRef100_GIANT_CENT 60k centroid OX=9606", centroid),
        SyntheticSeqRecord::hdr(
            2,
            "UniRef100_SMALL_BEFORE Compact member OX=9606",
            compact_mem,
        ),
        SyntheticSeqRecord::hdr(
            3,
            "UniRef100_ESCAPE_65K Large >64KiB frame OX=9606",
            giant_mem,
        ),
        SyntheticSeqRecord::hdr(
            4,
            "UniRef100_TRAILING_AFTER Trailing member OX=9606",
            trailing_mem,
        ),
    ];
    let rows = vec![
        SyntheticAlnRow::row(1, (0, 59_999, 60_000), (0, 59_999, 60_000), "60000M"),
        SyntheticAlnRow::row(2, (0, 499, 60_000), (0, 499, 500), "500M"),
        SyntheticAlnRow::row(3, (0, 59_999, 60_000), (5_000, 64_999, 65_000), "60000M"),
        SyntheticAlnRow::row(4, (0, 299, 60_000), (0, 299, 300), "300M"),
    ];
    let mut clusters = vec![(1, rows)];
    append_calibration_cluster_for_large_escape(&mut records, &mut clusters);
    SyntheticFixture { records, clusters }
}

fn assert_large_escape_reader_totality(
    reader: &VaultReader<LocalMmapStorage>,
    fixture: &SyntheticFixture,
) {
    // 1. Validate open-time PinnedIndexView::parse_seq_dir_section (VerifyAllCrc32c)
    let raw_index = reader.storage().index_bytes();
    let validated_open_view =
        PinnedIndexView::parse_and_validate(raw_index, IntegrityPolicy::VerifyAllCrc32c).unwrap();
    // 2. Validate post-open PinnedIndexView::from_validated (reader.index_view())
    let post_open_view = reader.index_view();

    for view in [&validated_open_view, &post_open_view] {
        assert_ne!(
            view.header().flags & HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS,
            0,
            "HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS must be set"
        );
        assert_eq!(view.seq_dir().escape_entries().len(), 1);
        let cid = ClusterId::new(0).unwrap();
        let meta = view.cluster_meta(cid).unwrap();
        let (entry_big, role_big) = view
            .resolve_cluster_member(cid, &meta, SeqId::new(2).unwrap())
            .unwrap();
        assert_eq!(
            entry_big.local_delta_len,
            LARGE_MEMBER_DELTA_ESCAPE_SENTINEL
        );
        let ClusterMemberRole::DeltaRecord {
            offset: off2,
            byte_len: len2,
        } = role_big
        else {
            panic!("Expected DeltaRecord for SeqId 2");
        };
        assert!(
            len2 >= u32::from(u16::MAX),
            "Expected >= 65535B frame, got {len2}"
        );
        let (_, role_after) = view
            .resolve_cluster_member(cid, &meta, SeqId::new(3).unwrap())
            .unwrap();
        let ClusterMemberRole::DeltaRecord { offset: off3, .. } = role_after else {
            panic!("Expected DeltaRecord for SeqId 3");
        };
        assert_eq!(off3.0, off2.0 + len2);

        // Verify SequentialClusterMemberCursor matches random-access resolve_cluster_member 1:1
        let mut seq_cursor = view.sequential_cluster_member_cursor(cid, &meta);
        for raw_sid in 0..4u32 {
            let sid = SeqId::new(raw_sid).unwrap();
            let (cur_entry, cur_role) = seq_cursor.resolve(sid).unwrap();
            let (exp_entry, exp_role) = view.resolve_cluster_member(cid, &meta, sid).unwrap();
            assert_eq!(cur_entry, exp_entry);
            assert_eq!(cur_role, exp_role);
        }
        assert!(seq_cursor.resolve(SeqId::new(4).unwrap()).is_none());
    }

    // 3. Verify bit-exact full-sequence + AlignedCoreSpan reconstruction for all 4 Cluster 0 members!
    let expected_spans = [
        core_span(1, 60_000),
        core_span(1, 500),
        core_span(5_001, 65_000),
        core_span(1, 300),
    ];
    for (idx, exp_rec) in fixture.records.iter().take(4).enumerate() {
        let sid = SeqId::new(u32::try_from(idx).unwrap()).unwrap();
        let (seq_vec, span) = reader.decode_sequence_and_aligned_span(sid).unwrap();
        assert_eq!(span, expected_spans[idx]);
        let ascii: Vec<u8> = seq_vec
            .iter()
            .copied()
            .map(Residue::to_ascii_upper)
            .collect();
        assert_eq!(ascii, exp_rec.seq);
    }
}

#[test]
fn test_large_member_frame_0xffff_escape_roundtrip_open_and_post_open_view() {
    let tmp = tempfile::tempdir().unwrap();
    let fixture = build_large_frame_65k_quartet_fixture();
    let tsv_q = write_tsv_quartet(&tmp.path().join("tsv"), &fixture);
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).unwrap();

    // Test both fused direct quartet path (via_callback = false) and VaultWriter::add_cluster (via_callback = true)!
    let (r_fused, _) = ingest_quartet_mode(
        &tsv_q,
        &out_dir,
        "escape_fused",
        QuartetCorpusLimits::default(),
        false,
    );
    let (r_writer, _) = ingest_quartet_mode(
        &tsv_q,
        &out_dir,
        "escape_writer",
        QuartetCorpusLimits::default(),
        true,
    );

    assert_large_escape_reader_totality(&r_fused, &fixture);
    assert_large_escape_reader_totality(&r_writer, &fixture);
    assert_eq!(snapshot_vault(&r_fused), snapshot_vault(&r_writer));
}

#[test]
fn test_quartet_fused_and_callback_ingest_emit_pvovf1_overflows() {
    let tmp = tempfile::tempdir().unwrap();
    let cys_seq = b"C".repeat(310);
    let trp_seq = b"W".repeat(3_600);
    let mut mem_seq = b"C".repeat(300);
    mem_seq.extend_from_slice(&b"K".repeat(200));

    let records = vec![
        SyntheticSeqRecord::hdr(
            0,
            "UniRef100_OVF001 Cys giant Tax=Homo sapiens TaxID=9606",
            cys_seq,
        ),
        SyntheticSeqRecord::hdr(
            1,
            "UniRef100_OVF002 Cys+Lys member Tax=Homo sapiens TaxID=9606",
            mem_seq,
        ),
        SyntheticSeqRecord::hdr(
            2,
            "UniRef100_OVF003 Giant Trp singleton Tax=Homo sapiens TaxID=9606",
            trp_seq,
        ),
    ];
    let clusters = vec![
        (
            0u32,
            vec![
                SyntheticAlnRow::row(0, (0, 309, 310), (0, 309, 310), "310M"),
                SyntheticAlnRow::row(1, (0, 299, 310), (0, 299, 500), "300M"),
            ],
        ),
        (
            2u32,
            vec![SyntheticAlnRow::row(
                2,
                (0, 3_599, 3_600),
                (0, 3_599, 3_600),
                "3600M",
            )],
        ),
    ];
    let fixture = SyntheticFixture { records, clusters };
    let tsv_q = write_tsv_quartet(&tmp.path().join("tsv_ovf"), &fixture);
    let out_dir = tmp.path().join("out_ovf");
    fs::create_dir_all(&out_dir).unwrap();

    for (tag, via_callback) in [("fused", false), ("callback", true)] {
        let (reader, _) = ingest_quartet_mode(
            &tsv_q,
            &out_dir,
            tag,
            QuartetCorpusLimits::default(),
            via_callback,
        );
        let soa = reader.index_view().soa_biophys().expect("soa");
        let ovf = soa.overflow().expect("PVOVF1 present in quartet vault");
        assert_eq!(ovf.lookup_cys(0), Some(310), "{tag} centroid cys");
        assert_eq!(ovf.lookup_cys(1), Some(300), "{tag} member cys");
        assert!(
            ovf.lookup_charge_x10(1).expect("member pos charge") >= 1_800,
            "{tag} member charge"
        );
        assert_eq!(ovf.lookup_trp_tyr(2), Some(3_600), "{tag} singleton trp");
        assert!(
            ovf.lookup_mw_da(2).expect("singleton mw") > 655_350,
            "{tag} singleton mw"
        );
    }
}
