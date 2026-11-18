//! Criterion benchmarks for `pvault_audit::VaultAuditExt::audit_construct`
//! against real production corpora (`pfam_a.pvault` Seed, `uniref30_2601.pvault`, `structures.p3d`).
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Criterion benchmark harness"
)]

use criterion::{Criterion, criterion_group, criterion_main};
use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::types::{PfamTier, Residue, SeqId};
use pvault_query::dsl::FilterExpr;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use pvault_storage::runtime::init_rayon_pool;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

fn data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("PVAULT_DATA_DIR") {
        return PathBuf::from(dir);
    }
    for rel in ["../../data", "../../../data", "data"] {
        let p = PathBuf::from(rel);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from("data")
}

fn bench_audit_construct(c: &mut Criterion) {
    init_rayon_pool(None);
    let data = data_dir();
    let p3d_path = data.join("structures.p3d");
    let pfam_path = data.join("pfam_a.pvault");
    if pfam_path.exists() && p3d_path.exists() {
        let p3d =
            Arc::new(StructureVaultReader::open_path(&p3d_path).expect("open structures.p3d"));
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("open pfam_a.pvault"))
                .expect("read pfam_a.pvault"),
        );
        let mut seed_svc = VaultService::new(Arc::clone(&pfam_reader)).with_structure_vault(p3d);
        if pfam_reader.domain_sidecar().is_some() {
            seed_svc = seed_svc
                .with_pfam_tier(PfamTier::Seed)
                .expect("PfamTier::Seed");
        }
        let has_3d_bm = seed_svc
            .evaluate_filter_expr(&FilterExpr::parse("has_3d = true").expect("parse has_3d"))
            .expect("eval has_3d");
        let target_residues = has_3d_bm
            .iter()
            .filter_map(SeqId::new)
            .find_map(|sid| {
                let res = seed_svc.reader().decode_sequence(sid).ok()?;
                let _ = seed_svc.resolve_sequence_ensemble_3d(sid, &res).ok()?;
                (res.len() >= 100).then_some(res)
            })
            .expect("at least one 3D sequence in pfam_a");
        let mut mutated = target_residues;
        if mutated.len() > 20 {
            mutated[10] = Residue::W;
            mutated[20] = Residue::C;
        }
        let seq_ascii: String = mutated
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let fasta = format!(">audit_bench_construct\n{seq_ascii}\n");
        let q = ConstructAuditQuery::new(&fasta);
        let _ = seed_svc.audit_construct(&q).expect("warm audit_construct");
        let mut grp = c.benchmark_group("pfam_seed_audit");
        grp.sample_size(20)
            .warm_up_time(Duration::from_secs(2))
            .measurement_time(Duration::from_secs(5));
        grp.bench_function("pfam_seed_audit_construct_with_3d", |b| {
            b.iter(|| {
                let rep = seed_svc
                    .audit_construct(black_box(&q))
                    .expect("audit_construct");
                black_box((rep.chains.len(), rep.diagnostics.len()))
            });
        });
        grp.finish();
    }

    let u30_path = data.join("uniref30_2601.pvault");
    if u30_path.exists() {
        let u30_reader = Arc::new(
            VaultReader::open(
                LocalMmapStorage::open(&u30_path).expect("open uniref30_2601.pvault"),
            )
            .expect("read uniref30_2601.pvault"),
        );
        let mut svc = VaultService::new(u30_reader);
        if p3d_path.exists() {
            let p3d =
                Arc::new(StructureVaultReader::open_path(&p3d_path).expect("open structures.p3d"));
            svc = svc.with_structure_vault(p3d);
        }
        let fasta = ">audit_u30_construct\nMKVLWALLVTFLAGCQAKVEMKVLWALLVTFLAGCQAKVE\n";
        let q = ConstructAuditQuery::new(fasta);
        let _ = svc.audit_construct(&q).expect("warm u30 audit_construct");
        let mut audit_grp = c.benchmark_group("vg_construct_audit");
        audit_grp
            .sample_size(10)
            .warm_up_time(Duration::from_secs(3))
            .measurement_time(Duration::from_secs(8));
        audit_grp.bench_function("u30_with_3d", |b| {
            b.iter(|| {
                let rep = svc
                    .audit_construct(black_box(&q))
                    .expect("u30 audit_construct");
                black_box((rep.chains.len(), rep.diagnostics.len()))
            });
        });
        audit_grp.finish();
    }
}

criterion_group!(benches, bench_audit_construct);
criterion_main!(benches);
