#![expect(
    clippy::cast_possible_truncation,
    reason = "Test harness synthetic cluster and shard indices"
)]

use flate2::read::GzDecoder;
use pvault_core::search::{HomologSearchPassMode, SyncmerBucketId, extract_open_syncmers_residues};
use pvault_core::types::{
    Percentage, RawClusterMeta, Residue, SYNCMER_SHARD_CLUSTERS, TopologyMode,
};
use pvault_query::colabfold::{
    ChainQuery, DEFAULT_MAX_CLUSTERS, DEFAULT_MAX_SEQS_PER_CLUSTER, DEFAULT_MAX_TOTAL_SEQS,
    MAX_COLABFOLD_MSA_ROWS, MultiClusterMsaQuery, PairedMsaQuery, ParalogPairingStrategy,
    TarArchiveEntry, VaultColabFoldExt, build_colabfold_tar_gz,
};
use pvault_query::reader::{MsaHeaderFormat, StructureVaultSearchExt, VaultReader, VaultSearchExt};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::spool::SectionPayload;
use pvault_storage::syncmer_index::{
    SyncmerIndexSink, SyncmerIndexView, query_syncmer_shortlist_with_gate,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::{Cursor, Read};
use std::num::NonZeroU32;

fn parse_aa(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

#[test]
fn test_multi_cluster_synthesis_and_zero_hit_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vault_path = dir.path().join("colabfold_multi.pvault");

    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Fam0\n",
        "#=GF AC PF00001.1\n",
        "#=GS C0_CENT/1-40 OS Homo sapiens (OX=9606)\n",
        "#=GS C0_MEM1/1-40 OS Escherichia coli (OX=562)\n",
        "C0_CENT/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "C0_MEM1/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Fam1\n",
        "#=GF AC PF00002.1\n",
        "#=GS C1_CENT/1-40 OS Homo sapiens (OX=9606)\n",
        "#=GS C1_MEM1/1-40 OS Escherichia coli (OX=562)\n",
        "C1_CENT/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVAA\n",
        "C1_MEM1/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVAF\n",
        "//\n"
    );

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish");

    let storage = LocalMmapStorage::open(&vault_path).expect("open");
    let reader = VaultReader::open(storage).expect("reader");

    let c0 = parse_aa("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut q_spec = MultiClusterMsaQuery::new("101", &c0);
    q_spec.max_total_seqs = NonZeroU32::new(3).expect("nz");
    let bundle = reader.synthesize_query_msa(&q_spec).expect("synthesize");
    assert_eq!(bundle.matched_clusters.len(), 2);
    assert_eq!(bundle.member_slab.len(), 3);
    let a3m_text =
        String::from_utf8(bundle.to_wire_bytes(
            pvault_query::colabfold::ColabFoldA3mWireFormat::StandaloneCardinalityA3m,
        ))
        .expect("utf8");
    assert!(a3m_text.starts_with("#40\t1\n>101\n"));

    let unrelated = parse_aa("WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW");
    let mut zero_spec = MultiClusterMsaQuery::new("101", &unrelated);
    zero_spec.min_centroid_pct_id = Percentage::new(95).expect("pct");
    let zero_bundle = reader
        .synthesize_query_msa(&zero_spec)
        .expect("zero fallback");
    assert!(zero_bundle.member_slab.is_empty());
    let zero_a3m =
        String::from_utf8(zero_bundle.to_wire_bytes(
            pvault_query::colabfold::ColabFoldA3mWireFormat::StandaloneCardinalityA3m,
        ))
        .expect("utf8");
    assert_eq!(
        zero_a3m,
        "#40\t1\n>101\nWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n"
    );
}

#[test]
fn test_multimer_species_and_operon_pairing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vault_path = dir.path().join("colabfold_pair.pvault");

    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID ChainAFam\n",
        "#=GF AC PF00010.1\n",
        "#=GS P10001/1-40 OS Homo sapiens (OX=9606)\n",
        "#=GS NP_414541.1/1-40 OS Escherichia coli (OX=562)\n",
        "#=GS NP_419999.1/1-40 OS Escherichia coli (OX=562)\n",
        "P00010/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "P10001/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWW\n",
        "NP_414541.1/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWA\n",
        "NP_419999.1/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWC\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID ChainBFam\n",
        "#=GF AC PF00020.1\n",
        "#=GS P10002/1-40 OS Homo sapiens (OX=9606)\n",
        "#=GS NP_414542.1/1-40 OS Escherichia coli (OX=562)\n",
        "Q00010/1-40 MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "P10002/1-40 MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
        "NP_414542.1/1-40 MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKN\n",
        "//\n"
    );

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish");

    let storage = LocalMmapStorage::open(&vault_path).expect("open");
    let reader = VaultReader::open(storage).expect("reader");

    let ca = parse_aa("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let cb = parse_aa("MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL");
    let chains = [
        ChainQuery {
            chain_id: 0,
            header: "101",
            residues: &ca,
        },
        ChainQuery {
            chain_id: 1,
            header: "102",
            residues: &cb,
        },
    ];

    let pair_q = PairedMsaQuery {
        chains: &chains,
        min_centroid_pct_id: Percentage::new(50).expect("pct"),
        max_clusters_per_chain: DEFAULT_MAX_CLUSTERS,
        max_paired_rows: DEFAULT_MAX_TOTAL_SEQS,
        strategy: ParalogPairingStrategy::BestIdentity,
        header_format: MsaHeaderFormat::Accession,
        pass_mode: HomologSearchPassMode::TwoPassForced,
    };
    let paired = reader.synthesize_paired_msa(&pair_q).expect("paired");
    assert_eq!(paired.cardinality_header, "#40,40\t1,1");
    assert_eq!(paired.slab.len(), 2);

    let operon_q = PairedMsaQuery {
        strategy: ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(2).expect("nz"),
        },
        ..pair_q
    };
    let operon_paired = reader
        .synthesize_paired_msa(&operon_q)
        .expect("operon paired");
    assert_eq!(operon_paired.slab.len(), 2);
    let pair_a3m =
        String::from_utf8(operon_paired.to_wire_bytes(
            pvault_query::colabfold::ColabFoldA3mWireFormat::StandaloneCardinalityA3m,
        ))
        .expect("utf8");
    assert!(pair_a3m.contains("NP_414541.1/1-40\tNP_414542.1/1-40\tTaxID=562"));
}

#[test]
fn test_ustar_tar_gz_roundtrip() {
    let entries = [
        TarArchiveEntry {
            filename: "uniref.a3m",
            payload: b"#10\t1\n>101\nACDEFGHIKL\n",
        },
        TarArchiveEntry {
            filename: "pdb70.m8",
            payload: b"101\ttemplate_1\t0.950\t10\t0\t0\t1\t10\t1\t10\t1e-10\t42\n",
        },
    ];
    let gz_bytes = build_colabfold_tar_gz(&entries).expect("tar.gz");
    let mut decoder = GzDecoder::new(&gz_bytes[..]);
    let mut raw_tar = Vec::new();
    decoder.read_to_end(&mut raw_tar).expect("gunzip");

    assert_eq!(raw_tar.len(), 3072);
    assert_eq!(&raw_tar[0..10], b"uniref.a3m");
    assert_eq!(&raw_tar[257..263], b"ustar\0");
    assert_eq!(
        &raw_tar[512..512 + entries[0].payload.len()],
        entries[0].payload
    );
    assert_eq!(&raw_tar[1024..1032], b"pdb70.m8");
}

#[test]
fn test_syncmer_index_in_memory_and_spooled_equivalence_and_stage0_shortlist() -> anyhow::Result<()>
{
    let tmp = tempfile::tempdir()?;
    let mut sink_mem = SyncmerIndexSink::new();
    let mut sink_spool = SyncmerIndexSink::new();

    let canonical_aas = &Residue::ALL[0..20];
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng & 0xFFFF_FFFF) as u32
    };

    let num_clusters = 64usize;
    let mut centroids = Vec::with_capacity(num_clusters);
    let mut raw_clusters = Vec::with_capacity(num_clusters);

    for c in 0..num_clusters {
        let mut seq = Vec::with_capacity(80);
        for _ in 0..80 {
            seq.push(canonical_aas[(next_u32() as usize) % 20]);
        }
        let mut buckets = Vec::new();
        extract_open_syncmers_residues(&seq, &mut buckets);
        let first_seq_id = (c * 10) as u32;
        sink_mem.append_cluster(first_seq_id, 80, &buckets, None)?;
        sink_spool.append_cluster(first_seq_id, 80, &buckets, Some(tmp.path()))?;
        centroids.push(seq);
        raw_clusters.push(RawClusterMeta {
            first_seq_id,
            member_count: 10,
            centroid_len: 80,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }

    sink_mem.finalize_section(None)?;
    sink_spool.finalize_section(Some(tmp.path()))?;

    let buf_mem = match sink_mem.as_payload() {
        SectionPayload::Slice(s) => s.to_vec(),
        SectionPayload::Spool { mut file, .. } => {
            let mut v = Vec::new();
            file.read_to_end(&mut v)?;
            v
        }
    };
    let buf_spool = match sink_spool.as_payload() {
        SectionPayload::Slice(s) => s.to_vec(),
        SectionPayload::Spool { mut file, .. } => {
            let mut v = Vec::new();
            file.read_to_end(&mut v)?;
            v
        }
    };

    assert_eq!(
        buf_mem, buf_spool,
        "In-memory and 64-partition spooled SyncmerIndex must be bit-for-bit identical"
    );

    let view = SyncmerIndexView::parse_and_validate(&buf_mem, num_clusters as u64)?
        .expect("non-empty SyncmerIndexView");
    assert_eq!(view.header().num_clusters, num_clusters as u64);
    assert_eq!(view.shards().len(), 1);
    assert_eq!(view.shards()[0].cluster_count(), num_clusters as u32);

    for (c_idx, seq) in centroids.iter().enumerate() {
        let mut buckets = Vec::new();
        extract_open_syncmers_residues(seq, &mut buckets);
        for b in buckets {
            let words = view.bucket_words(b);
            let (shard_id, count, payload_pos) =
                pvault_storage::syncmer_index::decode_syncmer_run_header(words, 0)
                    .expect("Expected non-empty postings run");
            assert_eq!(shard_id, 0);
            let local_ids = &words[payload_pos..payload_pos + count];
            assert!(
                local_ids.binary_search(&(c_idx as u16)).is_ok(),
                "Bucket {} missing local_cid {c_idx}",
                b.get()
            );
        }

        let shortlist = query_syncmer_shortlist_with_gate(view, seq, &raw_clusters, None, 8)
            .expect("Stage 0 shortlist");
        assert!(
            shortlist.contains(&c_idx),
            "Stage 0 shortlist for centroid {c_idx} must contain itself"
        );
        assert!(shortlist.len() <= 8);
    }

    Ok(())
}

#[test]
fn test_multi_shard_syncmer_index_65536_boundary() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut sink = SyncmerIndexSink::new();
    let num_clusters = SYNCMER_SHARD_CLUSTERS + 4;
    let shared_bucket = SyncmerBucketId::new(42).expect("valid bucket");
    let shard1_bucket = SyncmerBucketId::new(9999).expect("valid bucket");

    for c in 0..num_clusters {
        let unique_bucket = SyncmerBucketId::new(((c % 4096) + 100) as u32).expect("valid bucket");
        let buckets = if c < SYNCMER_SHARD_CLUSTERS {
            [shared_bucket, unique_bucket]
        } else {
            [shard1_bucket, unique_bucket]
        };
        sink.append_cluster((c * 2) as u32, 64, &buckets, Some(tmp.path()))?;
    }

    sink.finalize_section(Some(tmp.path()))?;
    let buf = match sink.as_payload() {
        SectionPayload::Slice(s) => s.to_vec(),
        SectionPayload::Spool { mut file, .. } => {
            let mut v = Vec::new();
            file.read_to_end(&mut v)?;
            v
        }
    };

    let view = SyncmerIndexView::parse_and_validate(&buf, num_clusters as u64)?
        .expect("valid multi-shard SyncmerIndexView");
    assert_eq!(view.header().num_clusters, num_clusters as u64);
    assert_eq!(view.shards().len(), 2);
    assert_eq!(
        view.shards()[0].cluster_count(),
        SYNCMER_SHARD_CLUSTERS as u32
    );
    assert_eq!(view.shards()[0].cluster_count_minus_1, u16::MAX);
    assert_eq!(view.shards()[1].cluster_count(), 4);

    let shared_words = view.bucket_words(shared_bucket);
    assert_eq!(shared_words[0], 0);
    assert_eq!(shared_words[1], u16::MAX);
    let run0_count = (shared_words[1] as usize) + 1;
    assert_eq!(run0_count, SYNCMER_SHARD_CLUSTERS);
    assert_eq!(shared_words.len(), 2 + SYNCMER_SHARD_CLUSTERS);
    assert_eq!(shared_words[2], 0);
    assert_eq!(shared_words[2 + SYNCMER_SHARD_CLUSTERS - 1], u16::MAX);

    let shard1_words = view.bucket_words(shard1_bucket);
    assert_eq!(shard1_words, &[1u16 | (4u16 << 12), 0, 1, 2, 3]);

    Ok(())
}

#[test]
fn test_syncmer_stage0_prunes_giant_centroid_sponge() -> anyhow::Result<()> {
    let mut sink = SyncmerIndexSink::new();
    let canonical_aas = &Residue::ALL[0..20];
    let query: Vec<Residue> = (0..80).map(|i| canonical_aas[(i * 7 + 3) % 20]).collect();
    let mut q_buckets = Vec::new();
    extract_open_syncmers_residues(&query, &mut q_buckets);

    let mut raw_clusters = Vec::with_capacity(16);
    for c in 0..16usize {
        let centroid_len: u16 = if c == 0 { 80 } else { 5000 };
        sink.append_cluster((c * 10) as u32, centroid_len, &q_buckets, None)?;
        raw_clusters.push(RawClusterMeta {
            first_seq_id: (c * 10) as u32,
            member_count: 10,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }

    sink.finalize_section(None)?;
    let SectionPayload::Slice(buf) = sink.as_payload() else {
        anyhow::bail!("Expected in-memory SyncmerIndex payload");
    };
    let view = SyncmerIndexView::parse_and_validate(buf, 16)?.expect("valid SyncmerIndexView");
    let shortlist =
        query_syncmer_shortlist_with_gate(view, &query, &raw_clusters, None, 4).expect("stage0");
    assert_eq!(shortlist, vec![0]);
    Ok(())
}

#[test]
fn test_prosite_strict_syncmer_anchor_prefilter_and_parallel_scan() -> anyhow::Result<()> {
    use pvault_core::types::TaxId;
    use pvault_query::prosite::PrositePattern;

    let dir = tempfile::tempdir()?;
    let vault_path = dir.path().join("prosite_test.pvault");

    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Fam0\n",
        "#=GF AC PF00001.1\n",
        "#=GS C0_CENT/1-32 OS Homo sapiens (OX=9606)\n",
        "#=GS C0_MEM1/1-32 OS Escherichia coli (OX=562)\n",
        "C0_CENT/1-32 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN\n",
        "C0_MEM1/1-32 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Fam1\n",
        "#=GF AC PF00002.1\n",
        "#=GS C1_CENT/1-32 OS Mus musculus (OX=10090)\n",
        "C1_CENT/1-32 WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Fam2\n",
        "#=GF AC PF00003.1\n",
        "#=GS C2_CENT/1-32 OS Homo sapiens (OX=9606)\n",
        "C2_CENT/1-32 YYYYACDEFGHIKLMNPQRSYYYYYYYYYYYY\n",
        "//\n"
    );

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let storage = LocalMmapStorage::open(&vault_path)?;
    let reader = VaultReader::open(storage)?;

    // Literal 16-residue contiguous motif ("A-C-D-E-F-G-H-I-K-L-M-N-P-Q-R-S") triggers Stage 0 strict syncmer prefilter
    let anchored_pat = PrositePattern::compile("A-C-D-E-F-G-H-I-K-L-M-N-P-Q-R-S")?;
    assert!(
        !anchored_pat.strict_syncmer_anchors().is_empty(),
        "Expected >=1 strict context-free 7-mer syncmer anchor"
    );
    let anchored_bm = reader.scan_centroids_prosite(&anchored_pat, None);
    // Cluster 0 (seq_ids 0, 1) and Cluster 2 (seq_id 3) match; Cluster 1 (seq_id 2) does not
    let anchored_ids: Vec<u32> = anchored_bm.iter().collect();
    assert_eq!(anchored_ids, vec![0, 1, 3]);

    // Single-Murphy-collapsed 16-residue motif (no literal 7-mer run) triggers Stage 0 strict syncmer prefilter
    let murphy_pat = PrositePattern::compile(
        "[AG]-C-[DENQ]-[DENQ]-[FYW]-[AG]-[KRH]-[LIVM]-[KRH]-[LIVM]-[LIVM]-[DENQ]-P-[DENQ]-[KRH]-[ST]",
    )?;
    assert_eq!(
        murphy_pat.strict_syncmer_anchors(),
        anchored_pat.strict_syncmer_anchors(),
        "single-Murphy class motif must produce the exact same strict syncmer anchors as its literal member"
    );
    let murphy_ids: Vec<u32> = reader
        .scan_centroids_prosite(&murphy_pat, None)
        .iter()
        .collect();
    assert_eq!(murphy_ids, vec![0, 1, 3]);

    // Tier 1B disjunctive hitting-set motif (2-group ambiguity at 2 positions -> Disjunctive plan <= 16 probes)
    let disj_pat = PrositePattern::compile(
        "[AG]-C-[DENQ]-[DENQ]-[FYW]-[AG]-[KRH]-[LIVMG]-[KRH]-[LIVM]-[LIVM]-[DENQ]-P-[DENQ]-[KRH]-[ST]",
    )?;
    assert!(disj_pat.has_all_branches_syncmer_plan());
    let disj_ids: Vec<u32> = reader
        .scan_centroids_prosite(&disj_pat, None)
        .iter()
        .collect();
    assert_eq!(disj_ids, vec![0, 1, 3]);

    // Degenerate motif without >=7-residue single-Murphy run falls back to parallel 64K-cluster chunked SWAR scan
    let degen_pat = PrositePattern::compile("[AC]-x(2)-E-F-G-[HI]")?;
    assert!(degen_pat.strict_syncmer_anchors().is_empty());
    let degen_bm = reader.scan_centroids_prosite(&degen_pat, None);
    let degen_ids: Vec<u32> = degen_bm.iter().collect();
    assert_eq!(degen_ids, vec![0, 1, 3]);

    // Taxon filter (`OX=562`, seq_id 1 in Cluster 0) combined with PROSITE scan
    let filter_ecoli = reader.filter_metadata(Some(TaxId::new(562).expect("tax")), None, None);
    let filtered_bm = reader.scan_centroids_prosite(&degen_pat, Some(&filter_ecoli));
    let filtered_ids: Vec<u32> = filtered_bm.iter().collect();
    assert_eq!(filtered_ids, vec![1]);

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end integration test covering madvise, 3Di structural search, and ColabFold template export"
)]
fn test_madvise_3di_search_and_colabfold_templates() -> anyhow::Result<()> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use pvault_query::service::VaultService;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, P3dChainSelector, P3dStructuralQueryInput,
        StructureVaultReader, StructureVaultWriter,
    };
    use std::num::NonZeroU32;
    use std::sync::Arc;

    let dir = tempfile::tempdir()?;
    let vault_path = dir.path().join("cross_vault.pvault");
    let p3d_path = dir.path().join("cross_vault.p3d");

    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID GroEL\n",
        "#=GF AC PF00118.1\n",
        "#=GS P0A6F5/1-32 OS Escherichia coli (OX=562)\n",
        "#=GS P0A6F5_HOM/1-32 OS Salmonella enterica (OX=28901)\n",
        "P0A6F5/1-32     ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN\n",
        "P0A6F5_HOM/1-32 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID OtherFam\n",
        "#=GF AC PF00999.1\n",
        "#=GS Q99999/1-32 OS Homo sapiens (OX=9606)\n",
        "Q99999/1-32     WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n",
        "//\n"
    );

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let mut p3d_writer = StructureVaultWriter::new();
    let seq1: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let angles1: Vec<(f32, f32, f32)> = (0..seq1.len())
        .map(|i| {
            (
                -60.0 * std::f32::consts::PI / 180.0 + (i as f32) * 0.01,
                -45.0 * std::f32::consts::PI / 180.0,
                std::f32::consts::PI,
            )
        })
        .collect();
    let atoms1 = synthesize_ideal_backbone(&seq1, &angles1);
    let frame1 = AnchoredTorsionFrame::from_cartesian(&seq1, &atoms1, None)?;
    let s3di1 = extract_3di_sequence(&atoms1);
    p3d_writer.add_chain(P3dChainInput {
        accession: "P0A6F5".to_owned(),
        secondary_accession: Some("CH60_ECOLI".to_owned()),
        description: "Chaperonin GroEL".to_owned(),
        tax_id: TaxId::new(562),
        span: CanonicalSpan0::from_raw(0, 32).unwrap(),
        residues: seq1.clone(),
        states_3di: s3di1,
        state0_frame: frame1,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 94,
        col1_worst_quality_q: 90,
        resolution: None,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;

    let seq2: Vec<Residue> = "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let angles2: Vec<(f32, f32, f32)> = (0..seq2.len())
        .map(|i| {
            (
                -120.0 * std::f32::consts::PI / 180.0 + (i as f32) * 0.02,
                120.0 * std::f32::consts::PI / 180.0,
                std::f32::consts::PI,
            )
        })
        .collect();
    let atoms2 = synthesize_ideal_backbone(&seq2, &angles2);
    let frame2 = AnchoredTorsionFrame::from_cartesian(&seq2, &atoms2, None)?;
    let s3di2 = extract_3di_sequence(&atoms2);
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q99999".to_owned(),
        secondary_accession: Some("OTHER_HUMAN".to_owned()),
        description: "Beta sheet protein".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 32).unwrap(),
        residues: seq2,
        states_3di: s3di2,
        state0_frame: frame2,
        source: StructureSource::WwPdb,
        col0_quality_q: 40,
        col1_worst_quality_q: 48,
        resolution: None,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    // Verify whole-file hot-index madvise + external .pvpack cold page pack
    let storage = LocalMmapStorage::open(&vault_path)?;
    let reader = Arc::new(VaultReader::open(storage)?);
    let page_span = reader.metadata().page_arena_relative_span();
    assert!(page_span.is_empty());
    assert!(
        reader
            .storage()
            .external_page_pack_bytes()
            .is_some_and(|b| !b.is_empty())
    );
    reader.storage().demote_cold_payload_pages();

    let p3d_storage = LocalP3dMmapStorage::open(&p3d_path)?;
    let p3d_reader = Arc::new(StructureVaultReader::open(p3d_storage)?);

    // Search 3Di homologs by chain selector, .pvault accession, and raw 1D sequence
    let hits_sel = p3d_reader.search_3di_homologs(
        P3dStructuralQueryInput::ByChainSelector(P3dChainSelector::ByAccession("P0A6F5")),
        20,
        NonZeroU32::new(5).unwrap(),
    )?;
    assert!(!hits_sel.is_empty());
    assert_eq!(hits_sel[0].accession, "P0A6F5");
    assert_eq!(hits_sel[0].pct_id_3di, 100);
    assert_eq!(hits_sel[0].pct_id_1d, 100);
    assert!((hits_sel[0].tm_score.expect("tm_score") - 1.0).abs() < 1e-4);
    assert!((hits_sel[0].lddt.expect("lddt") - 1.0).abs() < 1e-4);

    let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let hits_pv = svc.search_3di_by_query_str("P0A6F5/1-32", 20, NonZeroU32::new(5).unwrap())?;
    assert!(!hits_pv.is_empty());
    assert_eq!(hits_pv[0].accession, "P0A6F5");
    assert!((hits_pv[0].tm_score.expect("tm_score") - 1.0).abs() < 1e-4);

    let hits_raw = svc.search_3di_by_query_str(
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
        20,
        NonZeroU32::new(5).unwrap(),
    )?;
    assert!(!hits_raw.is_empty());
    assert_eq!(hits_raw[0].accession, "P0A6F5");

    // Verify 1-residue mutant of beta-sheet chain Q99999 (BySequenceOnly without exact BySeqHash match)
    let hits_beta_mutant = svc.search_3di_by_query_str(
        "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWY",
        20,
        NonZeroU32::new(5).unwrap(),
    )?;
    assert!(!hits_beta_mutant.is_empty());
    assert_eq!(hits_beta_mutant[0].accession, "Q99999");
    assert!(hits_beta_mutant[0].pct_id_1d >= 95);
    assert!(hits_beta_mutant[0].tm_score.is_none());
    assert!(hits_beta_mutant[0].fold_similarity_class.is_none());
    assert!(hits_beta_mutant[0].superposed_rmsd_angstroms.is_none());

    // ColabFold 3D template synthesis (pdb70.m8 + .cif in .tar.gz)
    let fasta_query = ">query_101\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN\n";
    let bundle = svc.synthesize_colabfold(
        fasta_query,
        ColabFoldSearchMode::UnpairedOnly,
        NonZeroU32::new(100).unwrap(),
        ParalogPairingStrategy::BestIdentity,
    )?;
    assert!(
        !bundle.template_cifs.is_empty(),
        "Expected .cif templates from .p3d"
    );
    let cif_entry = &bundle.template_cifs[0];
    let (cif_name, cif_bytes) = (&cif_entry.filename, &cif_entry.bytes);
    assert_eq!(cif_name, "p0a6f5.cif");
    let cif_text = std::str::from_utf8(cif_bytes)?;
    assert!(cif_text.contains("data_p0a6f5"));
    assert!(cif_text.contains("_atom_site.Cartn_x"));
    assert!(cif_text.contains("_ma_target_ref_db_details.db_accession P0A6F5"));

    let m8_text = std::str::from_utf8(&bundle.pdb70_m8)?;
    assert!(
        m8_text.contains("\tp0a6f5_A\t"),
        "Expected pdb70.m8 row referencing p0a6f5_A, got: {m8_text}"
    );
    let cols: Vec<&str> = m8_text.lines().next().unwrap().split('\t').collect();
    assert_eq!(
        cols.len(),
        13,
        "pdb70.m8 must have 13 MMseqs2 columns (including CIGAR)"
    );
    assert!(
        !cols[12].is_empty() && cols[12].ends_with('M'),
        "13th column must be a non-empty CIGAR string, got: {}",
        cols[12]
    );

    Ok(())
}

#[test]
fn test_pipelined_vault_writer_and_hybrid_rayon_grain_determinism() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path_a = dir.path().join("pipelined_a.pvault");
    let path_b = dir.path().join("pipelined_b.pvault");

    // Generate 80 clusters: 4 heavy clusters (work_weight >= 4,096) and 76 light clusters (work_weight < 4,096)
    let mut stockholm = String::new();
    let canonical = b"ACDEFGHIKLMNPQRSTVWY";
    for c in 0..80usize {
        use std::fmt::Write as _;
        let _ = writeln!(stockholm, "# STOCKHOLM 1.0");
        let _ = writeln!(stockholm, "#=GF ID Fam{c:04}");
        let _ = writeln!(stockholm, "#=GF AC PF{c:05}.1");
        let members = if c % 20 == 0 { 160 } else { 2 };
        for m in 0..members {
            let mut seq = String::with_capacity(32);
            for i in 0..32 {
                let aa = canonical[(c + m + i) % 20] as char;
                seq.push(aa);
            }
            let _ = writeln!(stockholm, "SEQ_{c:04}_{m:04}/1-32 {seq}");
        }
        let _ = writeln!(stockholm, "//");
    }

    let mut writer_a =
        VaultWriter::new(TopologyMode::Monolithic).with_spool_thresholds(dir.path(), 16, 1024);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| {
        writer_a.add_cluster(c)
    })?;
    writer_a.finish(&path_a)?;

    let mut writer_b = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| {
        writer_b.add_cluster(c)
    })?;
    writer_b.finish(&path_b)?;

    let reader_a = VaultReader::open(LocalMmapStorage::open(&path_a)?)?;
    let reader_b = VaultReader::open(LocalMmapStorage::open(&path_b)?)?;
    assert_eq!(reader_a.index_view().header().num_clusters, 80);
    assert_eq!(
        reader_a.index_view().header().num_seqs,
        reader_b.index_view().header().num_seqs
    );
    assert_eq!(std::fs::read(&path_a)?, std::fs::read(&path_b)?);

    Ok(())
}

fn write_synth_quartet(
    dir: &std::path::Path,
) -> anyhow::Result<pvault_ingest::a3m_ingest::ColabFoldTsvQuartet> {
    let h_path = dir.join("synth_h.tsv");
    let seq_path = dir.join("synth_seq.tsv");
    let aln_path = dir.join("synth_aln.tsv");
    let (mut h_buf, mut seq_buf, mut aln_buf) = (String::new(), String::new(), String::new());
    let canonical = b"ACDEFGHIKLMNPQRSTVWY";

    for c in 0..160u32 {
        use std::fmt::Write as _;
        let (cid, mem1, mem2) = (c * 10 + 1, c * 10 + 2, c * 10 + 3);
        let c_seq: String = (0..24u32)
            .map(|i| canonical[((c + i) % 20) as usize] as char)
            .collect();
        let m1_seq: String = (0..24u32)
            .map(|i| canonical[((c + i + u32::from(i == 5)) % 20) as usize] as char)
            .collect();
        let m2_seq: String = (0..24u32)
            .map(|i| canonical[((c + i + 2 * u32::from(i == 11)) % 20) as usize] as char)
            .collect();
        let _ = writeln!(h_buf, "{cid}\tUniRef100_C{c:04} Centroid {c} TaxID=9606");
        let _ = writeln!(h_buf, "{mem1}\tUniRef100_M1_{c:04} Member1 {c} TaxID=562");
        let _ = writeln!(h_buf, "{mem2}\tUniRef100_M2_{c:04} Member2 {c} TaxID=10090");
        if c % 8 == 0 {
            let _ = writeln!(seq_buf, "{mem1}\tWWWWWWWWWWWWWWWWWWWWWWWW");
        }
        let _ = writeln!(
            seq_buf,
            "{cid}\t{c_seq}\n{mem1}\t{m1_seq}\n{mem2}\t{m2_seq}"
        );
        for (m, pct) in [(cid, 100), (mem1, 95), (mem2, 95)] {
            let _ = writeln!(
                aln_buf,
                "{cid}\t{m}\t{pct}\t1.000\t1e-10\t0\t23\t24\t0\t23\t24\t24M"
            );
        }
    }
    std::fs::write(&h_path, h_buf.as_bytes())?;
    std::fs::write(&seq_path, seq_buf.as_bytes())?;
    std::fs::write(&aln_path, aln_buf.as_bytes())?;
    Ok(pvault_ingest::a3m_ingest::ColabFoldTsvQuartet {
        header: h_path,
        seq: seq_path,
        aln: aln_path,
    })
}

#[test]
fn test_fused_pass3_quartet_into_writer_bit_identical_and_duplicate_mid_last_wins()
-> anyhow::Result<()> {
    use pvault_ingest::a3m_ingest::{
        QuartetCorpusLimits, parse_colabfold_tsv_quartet_into_writer_with_limits,
        parse_colabfold_tsv_quartet_with_limits,
    };

    let dir = tempfile::tempdir()?;
    let quartet = write_synth_quartet(dir.path())?;
    // Force the 3-pass bucketed spool path (with BucketArenaPrefetcher + BucketAlnBatchReader + split BucketSeqSpool)
    let force_spool_limits = QuartetCorpusLimits {
        max_in_memory_arena_bytes: 64,
        max_dense_mem_id: 16,
    };

    let vault_callback = dir.path().join("quartet_callback.pvault");
    let vault_fused = dir.path().join("quartet_fused.pvault");

    // Set encode_batch_max_seqs = 48 (16 clusters * 3 seqs) so calibration triggers on the first 16 clusters
    // and the remaining 144 clusters execute through fused `encode_cigar_batch_directly_parallel`.
    let test_trigger = pvault_core::types::DualBatchTrigger::new(
        pvault_core::types::ByteBudget::from_mib(64),
        pvault_core::types::ItemCountCeiling(std::num::NonZeroUsize::new(16).unwrap()),
    );
    let mut writer_cb = VaultWriter::new(TopologyMode::Monolithic)
        .with_spool_dir(dir.path())
        .with_encode_batch_limits(test_trigger, 48);
    let count_cb = parse_colabfold_tsv_quartet_with_limits(
        &quartet,
        dir.path(),
        force_spool_limits,
        |cluster| writer_cb.add_cluster(cluster),
    )?;
    writer_cb.finish(&vault_callback)?;

    let mut writer_fused = VaultWriter::new(TopologyMode::Monolithic)
        .with_spool_dir(dir.path())
        .with_encode_batch_limits(test_trigger, 48);
    let count_fused = parse_colabfold_tsv_quartet_into_writer_with_limits(
        &quartet,
        dir.path(),
        force_spool_limits,
        &mut writer_fused,
    )?;
    assert_eq!(count_cb, 160);
    assert_eq!(count_fused, 160);
    assert_eq!(writer_fused.total_ingested_clusters(), 160);
    assert_eq!(writer_fused.total_ingested_seqs(), 480);
    assert_eq!(writer_fused.total_ingested_residues(), 480 * 24);
    writer_fused.finish(&vault_fused)?;

    let reader_cb = VaultReader::open(LocalMmapStorage::open(&vault_callback)?)?;
    let reader_fused = VaultReader::open(LocalMmapStorage::open(&vault_fused)?)?;
    assert_eq!(
        reader_cb.index_view().header().num_seqs,
        reader_fused.index_view().header().num_seqs,
    );

    let bytes_cb = std::fs::read(&vault_callback)?;
    let bytes_fused = std::fs::read(&vault_fused)?;
    // Compare all sections after Header + Section 0 (provenance timestamp may differ if not fixed, here provenance is default/empty so bytes are 100% identical)
    assert_eq!(
        bytes_cb, bytes_fused,
        "Fused Pass 3 VaultWriter sink and callback sink must produce bit-for-bit identical .pvault archives"
    );

    assert_eq!(DEFAULT_MAX_CLUSTERS.get(), 2_048);
    assert_eq!(DEFAULT_MAX_TOTAL_SEQS.get(), 10_000);
    assert_eq!(DEFAULT_MAX_SEQS_PER_CLUSTER.get(), 1_024);
    assert_eq!(MAX_COLABFOLD_MSA_ROWS, 16_384);

    Ok(())
}
