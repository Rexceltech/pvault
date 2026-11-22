#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness for synthetic UniRef30-style ingest and Phase 4 finalization"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use flate2::Compression;
use flate2::write::GzEncoder;
use pvault_core::types::{FamilyId, TaxId, TopologyMode};
use pvault_ingest::a3m_ingest::{
    BufferedFileStream, ColabFoldTsvQuartet, QuartetCorpusLimits, open_pipelined_gzip_reader,
    parse_colabfold_tsv_quartet_into_writer_with_limits,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::metadata::{
    CsrStringSpool, ExternalRunBudget, FamilyMappingMode, HeaderPageCodec, PreDecomposedMemberMeta,
    StreamingMetadataBuilder,
};
use pvault_storage::writer::VaultWriter;
use std::hint::black_box;
use std::io::{Cursor, Write as _};
use std::num::{NonZeroU16, NonZeroU32};
use std::path::Path;

struct SyntheticMemberFixture {
    acc: String,
    desc: String,
    tax_id: Option<TaxId>,
    family_id: Option<FamilyId>,
    seq_len: u16,
    pre: PreDecomposedMemberMeta,
}

fn build_phase4_fixture(num_seqs: u32) -> Vec<SyntheticMemberFixture> {
    let species = [
        "ECOLI", "HUMAN", "MOUSE", "YEAST", "BACSU", "ARATH", "DROME", "DANRE",
    ];
    let genes = [
        "dnaK", "tp53", "egfr", "brca1", "recA", "groEL", "rpoB", "atpA",
    ];
    let mut out = Vec::with_capacity(num_seqs as usize);
    for i in 0..num_seqs {
        let sp = species[(i as usize) % species.len()];
        let gn = genes[(i as usize) % genes.len()];
        let hash = i.wrapping_mul(2_654_435_761);
        let acc = format!("UniRef100_A0A{:07X}_{sp}/1-180", hash & 0x0FFF_FFFF);
        let tid_raw = 562 + (i % 512);
        let desc = format!(
            "Cluster: Chaperone protein {gn} n=1 Tax=Organism_{} TaxID={tid_raw} GN={gn} PE={} RepID={acc}",
            i % 512,
            (i % 5) + 1
        );
        let tax_id = TaxId::new(tid_raw);
        let family_id = FamilyId::new(i / 8);
        let pre = PreDecomposedMemberMeta::from_member(&acc, &desc, tax_id);
        out.push(SyntheticMemberFixture {
            acc,
            desc,
            tax_id,
            family_id,
            seq_len: 120 + ((i % 160) as u16),
            pre,
        });
    }
    out
}

fn write_synthetic_ffindex(
    dir: &Path,
    name: &str,
    records: &[(u32, Vec<u8>)],
) -> anyhow::Result<()> {
    let mut data_f = std::fs::File::create(dir.join(name))?;
    let mut idx_f = std::fs::File::create(dir.join(format!("{name}.index")))?;
    let mut offset = 0u64;
    for (id, payload) in records {
        data_f.write_all(payload)?;
        data_f.write_all(b"\n\0")?;
        let len = (payload.len() + 2) as u64;
        writeln!(idx_f, "{id}\t{offset}\t{len}")?;
        offset += len;
    }
    Ok(())
}

fn build_synthetic_uniref30_ffindex_dir(
    dir: &Path,
    num_clusters: u32,
    members_per_cluster: u32,
) -> anyhow::Result<()> {
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let species = [
        "ECOLI", "HUMAN", "MOUSE", "YEAST", "BACSU", "ARATH", "DROME", "DANRE",
    ];
    let total_seqs = num_clusters * members_per_cluster;

    let mut hdr_records = Vec::with_capacity(total_seqs as usize);
    let mut seq_records = Vec::with_capacity(total_seqs as usize);
    let mut aln_records = Vec::with_capacity(num_clusters as usize);
    let mut tax_tsv = Vec::with_capacity((total_seqs as usize) * 12);

    for cid in 0..num_clusters {
        let base_mid = cid * members_per_cluster;
        let mut aln_buf = Vec::with_capacity((members_per_cluster as usize) * 48);
        let seq_len = 120usize;

        let mut centroid_seq = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let idx = ((cid as usize).wrapping_mul(31) + pos.wrapping_mul(17)) % alphabet.len();
            centroid_seq.push(alphabet[idx]);
        }

        for m in 0..members_per_cluster {
            let mid = base_mid + m;
            let sp = species[(mid as usize) % species.len()];
            let hash = mid.wrapping_mul(2_654_435_761);
            let tid = 562 + (mid % 256);
            let hdr = format!(
                "UniRef100_A0A{:07X}_{sp} Uncharacterized protein n=1 Tax=Org_{tid} TaxID={tid} PE=4 RepID=A0A{:07X}_{sp}",
                hash & 0x0FFF_FFFF,
                hash & 0x0FFF_FFFF
            );
            hdr_records.push((mid, hdr.into_bytes()));

            let mut m_seq = centroid_seq.clone();
            if m > 0 {
                let mut_pos = (m as usize * 7) % seq_len;
                m_seq[mut_pos] = alphabet[(mid as usize) % alphabet.len()];
            }
            seq_records.push((mid, m_seq));
            writeln!(tax_tsv, "{mid}\t{tid}")?;

            let last_pos = seq_len - 1;
            if m == 0 {
                writeln!(
                    aln_buf,
                    "{mid} 240 1.00 1.0E-50 0 {last_pos} {seq_len} 0 {last_pos} {seq_len} {seq_len}M"
                )?;
            } else {
                writeln!(
                    aln_buf,
                    "{mid} 220 0.95 1.0E-45 0 {last_pos} {seq_len} 0 {last_pos} {seq_len} {seq_len}M"
                )?;
            }
        }
        if aln_buf.last() == Some(&b'\n') {
            aln_buf.pop();
        }
        aln_records.push((cid, aln_buf));
    }

    write_synthetic_ffindex(dir, "synth_db_seq_h", &hdr_records)?;
    write_synthetic_ffindex(dir, "synth_db_seq", &seq_records)?;
    write_synthetic_ffindex(dir, "synth_db_aln", &aln_records)?;
    std::fs::write(dir.join("synth_db_mapping"), &tax_tsv)?;
    Ok(())
}

fn build_synthetic_gapped_stockholm(
    num_families: usize,
    seqs_per_family: usize,
    aln_cols: usize,
) -> Vec<u8> {
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let species = ["HUMAN", "MOUSE", "ECOLI", "YEAST", "ARATH", "DANRE"];
    let mut out = Vec::with_capacity(num_families * seqs_per_family * (aln_cols + 96));
    let mut row_buf = vec![b'.'; aln_cols];

    for fam in 0..num_families {
        writeln!(out, "# STOCKHOLM 1.0").expect("write");
        writeln!(out, "#=GF ID Synth_Fam_{fam:04}").expect("write");
        writeln!(out, "#=GF AC PF{:05}.12", 10_000 + fam).expect("write");
        writeln!(
            out,
            "#=GF CC See http://pfam.example.org/family/PF{:05}",
            10_000 + fam
        )
        .expect("write");

        for seq in 0..seqs_per_family {
            let sp = species[(fam + seq) % species.len()];
            let tid = 9606 + ((fam + seq) % 256);
            let acc_num = fam * seqs_per_family + seq;
            let name = format!("A0A{acc_num:07X}_{sp}/12-131");
            writeln!(out, "#=GS {name} AC A0A{acc_num:07X}.1").expect("write");
            writeln!(
                out,
                "#=GS {name} DE Synthetic domain protein {fam} variant {seq}"
            )
            .expect("write");
            writeln!(out, "#=GS {name} OS Organism_{tid} OX={tid}").expect("write");
            writeln!(out, "#=GS {name} DR PDB; 1ABC A; 12-131;").expect("write");
        }

        // Realistic homologous 90%-gapped Pfam alignment: 120 conserved match columns inside a
        // 1,200-column alignment, ~15% point substitutions, and occasional member insertions.
        let active_residues = (aln_cols / 10).max(16);
        for seq in 0..seqs_per_family {
            let sp = species[(fam + seq) % species.len()];
            let acc_num = fam * seqs_per_family + seq;
            let name = format!("A0A{acc_num:07X}_{sp}/12-131");
            for (c, slot) in row_buf.iter_mut().enumerate() {
                *slot = if c % 4 == 0 { b'-' } else { b'.' };
            }
            for r in 0..active_residues {
                let col = (r * 9 + 1) % aln_cols;
                let aa_idx = if (r + seq) % 7 == 0 {
                    (fam * 13 + seq * 3 + r * 7) % alphabet.len()
                } else {
                    (fam * 13 + r * 7) % alphabet.len()
                };
                row_buf[col] = alphabet[aa_idx];
            }
            if seq % 8 == 3 {
                row_buf[(seq * 17 + 4) % aln_cols] = b'g';
            }
            write!(out, "{name:<28} ").expect("write");
            out.extend_from_slice(&row_buf);
            out.push(b'\n');
        }
        out.extend_from_slice(b"//\n");
    }
    out
}

struct ArcCursor {
    data: std::sync::Arc<Vec<u8>>,
    pos: usize,
}

impl std::io::Read for ArcCursor {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let rem = &self.data[self.pos..];
        let n = rem.len().min(buf.len());
        buf[..n].copy_from_slice(&rem[..n]);
        self.pos += n;
        Ok(n)
    }
}

fn bench_stockholm_ingest(c: &mut Criterion) {
    let raw_sto = build_synthetic_gapped_stockholm(64, 256, 1_200);
    let gz_tmp = tempfile::tempdir().expect("gz_tmp");
    let gz_path = gz_tmp.path().join("synth_gapped_pfam.sto.gz");
    let gz_bytes = {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw_sto).expect("write gz");
        enc.finish().expect("finish gz")
    };
    std::fs::write(&gz_path, &gz_bytes).expect("write gz file");

    let mut group = c.benchmark_group("ingest_stockholm");
    group.sample_size(10);
    group.throughput(Throughput::Bytes(raw_sto.len() as u64));

    group.bench_function("ingest_stockholm_gapped_raw", |b| {
        b.iter(|| {
            let mut total_members = 0usize;
            let clusters = parse_stockholm_stream(Cursor::new(black_box(&raw_sto)), |cluster| {
                total_members += cluster.members.len();
                Ok(())
            })
            .expect("parse_stockholm_stream raw");
            black_box((clusters, total_members))
        });
    });

    group.bench_function("ingest_stockholm_gapped_gz", |b| {
        b.iter(|| {
            let reader = BufferedFileStream::open(&gz_path).expect("open gz");
            let mut total_members = 0usize;
            let clusters = parse_stockholm_stream(reader, |cluster| {
                total_members += cluster.members.len();
                Ok(())
            })
            .expect("parse_stockholm_stream gz");
            black_box((clusters, total_members))
        });
    });

    let gz_arc = std::sync::Arc::new(gz_bytes);
    group.bench_function("ingest_stockholm_gapped_gz_pipelined", |b| {
        b.iter(|| {
            let reader = open_pipelined_gzip_reader(ArcCursor {
                data: std::sync::Arc::clone(&gz_arc),
                pos: 0,
            });
            let mut total_members = 0usize;
            let clusters = parse_stockholm_stream(reader, |cluster| {
                total_members += cluster.members.len();
                Ok(())
            })
            .expect("parse_stockholm_stream pipelined gz");
            black_box((clusters, total_members))
        });
    });

    group.finish();
}

fn bench_ingest(c: &mut Criterion) {
    // 1. Phase 4 Section 4 MetadataIndex external merge + seq_tax + bitmaps + gene index
    let phase4_fx = build_phase4_fixture(8_192);
    c.bench_function("ingest_phase4_section4_external_merge_8k", |b| {
        let spool_tmp = tempfile::tempdir().expect("tempdir");
        let budget = ExternalRunBudget {
            acc_run_seqs: NonZeroU32::new(1_024).expect("non-zero"),
            tax_run_pairs: NonZeroU32::new(1_024).expect("non-zero"),
            max_open_runs_per_kind: NonZeroU16::new(16).expect("non-zero"),
        };
        b.iter(|| {
            let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4)
                .with_run_budget(spool_tmp.path(), budget);
            builder.set_family_mapping_mode(FamilyMappingMode::IdentityClusterCentroid);
            for item in &phase4_fx {
                builder
                    .push_sequence_pre_decomposed(
                        &item.acc,
                        &item.pre,
                        &item.desc,
                        item.tax_id,
                        item.family_id,
                        item.seq_len,
                    )
                    .expect("push_sequence_pre_decomposed");
            }
            let out = builder
                .finish_spooled_with_pack(CsrStringSpool::new(), None)
                .expect("finish_spooled_with_pack");
            black_box(out.byte_len())
        });
    });

    // 2. End-to-end synthetic UniRef30 bucketed 4-phase ingest (Pass 1 + Pass 2 + Pass 3 + Pass 4)
    let ff_tmp = tempfile::tempdir().expect("ff_tmp");
    build_synthetic_uniref30_ffindex_dir(ff_tmp.path(), 256, 8)
        .expect("build_synthetic_uniref30_ffindex_dir");
    let quartet = ColabFoldTsvQuartet {
        header: ff_tmp.path().join("synth_db_seq_h"),
        aln: ff_tmp.path().join("synth_db_aln"),
        seq: ff_tmp.path().join("synth_db_seq"),
    };

    c.bench_function("ingest_uniref30_synthetic_bucketed_2k", |b| {
        let out_tmp = tempfile::tempdir().expect("out_tmp");
        let vault_path = out_tmp.path().join("synth.pvault");
        // Force bucketed Pass 1 + Pass 2 + Pass 3 + Pass 4 path (same as UniRef30 on 32 GiB RAM)
        let bucketed_limits = QuartetCorpusLimits {
            max_in_memory_arena_bytes: 1,
            max_dense_mem_id: 1,
        };
        b.iter(|| {
            let mut writer =
                VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(out_tmp.path());
            let count = parse_colabfold_tsv_quartet_into_writer_with_limits(
                black_box(&quartet),
                out_tmp.path(),
                bucketed_limits,
                &mut writer,
            )
            .expect("parse_colabfold_tsv_quartet_into_writer_with_limits");
            writer.finish(&vault_path).expect("writer.finish");
            black_box(count)
        });
    });
}

criterion_group!(benches, bench_ingest, bench_stockholm_ingest);
criterion_main!(benches);
