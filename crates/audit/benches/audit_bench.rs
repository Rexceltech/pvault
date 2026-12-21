//! Criterion benchmarks for `pvault_audit::VaultAuditExt::audit_construct`
//! across monomer and multimer regimes (`pfam_a.pvault` Seed, `sprot2503.pvault`,
//! `uniref30_2601.pvault`, and `structures.p3d`), covering default pre-flight audits,
//! opt-in 3D `PROSS`/`SERp` rescue (`include_rescue`), and APC epistasis (`include_epistasis`).
#![expect(
    clippy::expect_used,
    reason = "Criterion benchmark harness expects local vault corpora when present"
)]

use criterion::{Criterion, criterion_group, criterion_main};
use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{PfamTier, Residue, SeqId};
use pvault_query::dsl::FilterExpr;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use pvault_storage::runtime::init_rayon_pool;
use std::hint::black_box;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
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

fn residues_to_ascii(residues: &[Residue]) -> String {
    residues
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect()
}

fn shared_p3d_reader() -> Option<&'static Arc<StructureVaultReader>> {
    static P3D: OnceLock<Option<Arc<StructureVaultReader>>> = OnceLock::new();
    P3D.get_or_init(|| {
        let p3d_path = data_dir().join("structures.p3d");
        p3d_path.exists().then(|| {
            Arc::new(StructureVaultReader::open_path(&p3d_path).expect("open structures.p3d"))
        })
    })
    .as_ref()
}

fn lookup_sprot_sequence(
    reader: &VaultReader<LocalMmapStorage>,
    accession: &str,
) -> Option<String> {
    let meta = reader.metadata();
    let sid = meta.lookup_accession(accession).or_else(|| {
        meta.lookup_accession_stem_fast(accession, NonZeroU32::MIN)
            .into_iter()
            .next()
            .map(|(s, _)| s)
    })?;
    let residues = reader.decode_sequence(sid).ok()?;
    Some(residues_to_ascii(&residues))
}

fn load_p3d_selector_sequence(p3d: &StructureVaultReader, selector: &str) -> Option<String> {
    let cid = p3d.resolve_primary_chain_id_for_selector(selector)?;
    let chain = p3d.load_chain(cid).ok()?;
    Some(residues_to_ascii(&chain.residues))
}

fn first_3d_backed_residues(svc: &VaultService<LocalMmapStorage>, min_len: usize) -> Vec<Residue> {
    let has_3d_bm = svc
        .evaluate_filter_expr(&FilterExpr::parse("has_3d = true").expect("parse has_3d"))
        .expect("eval has_3d");
    has_3d_bm
        .iter()
        .filter_map(SeqId::new)
        .find_map(|sid| {
            let res = svc.reader().decode_sequence(sid).ok()?;
            let _ = svc.resolve_sequence_ensemble_3d(sid, &res).ok()?;
            (res.len() >= min_len).then_some(res)
        })
        .expect("at least one 3D-backed sequence in vault")
}

struct PfamSeedAuditFixture {
    svc: VaultService<LocalMmapStorage>,
    fasta: String,
}

fn pfam_seed_fixture() -> &'static PfamSeedAuditFixture {
    static FIXTURE: OnceLock<PfamSeedAuditFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        init_rayon_pool(None);
        let data = data_dir();
        let pfam_path = data.join("pfam_a.pvault");
        let p3d = Arc::clone(shared_p3d_reader().expect("structures.p3d required for pfam_seed"));
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("open pfam_a.pvault"))
                .expect("read pfam_a.pvault"),
        );
        let vep_bundle = pvault_query::service::resolve_vep_bundle_for_base_dir(
            &data,
            None,
            pvault_query::service::VepLoadPolicy::FailClosed,
        )
        .expect("PVVEP08 bundle required for pfam_seed audit_bench");
        let topo_bundle = pvault_query::service::resolve_topo_bundle_for_base_dir(
            &data,
            None,
            pvault_query::service::TopoLoadPolicy::FailClosed,
        )
        .expect("PVTOPO01 v2 bundle required for pfam_seed audit_bench");
        let mut seed_svc = VaultService::new(Arc::clone(&pfam_reader))
            .with_structure_vault(p3d)
            .with_vep_bundle(vep_bundle)
            .with_topo_bundle(topo_bundle);
        if pfam_reader.domain_sidecar().is_some() {
            seed_svc = seed_svc
                .with_pfam_tier(PfamTier::Seed)
                .expect("PfamTier::Seed");
        }
        let mut mutated = first_3d_backed_residues(&seed_svc, 100);
        if mutated.len() > 20 {
            mutated[10] = Residue::W;
            mutated[20] = Residue::C;
        }
        let seq_ascii = residues_to_ascii(&mutated);
        let fasta = format!(">audit_bench_construct\n{seq_ascii}\n");
        let warm_q = ConstructAuditQuery::new(&fasta).with_vault_name("pfam_a");
        let _ = seed_svc
            .audit_construct(&warm_q)
            .expect("warm pfam_seed audit_construct");
        PfamSeedAuditFixture {
            svc: seed_svc,
            fasta,
        }
    })
}

struct SprotAuditFixture {
    svc: VaultService<LocalMmapStorage>,
    p53_monomer_fasta: String,
    fab_1n8z_fasta: String,
    hb_a2b2_fasta: String,
    sod1_homodimer_fasta: String,
}

fn build_sprot_fastas(
    svc: &VaultService<LocalMmapStorage>,
    p3d: &StructureVaultReader,
) -> (String, String, String, String) {
    let reader = svc.reader();

    // Monomer: Human p53 (P04637, 393 aa) with 2 point mutations; fallback to first 3D chain.
    let mut p53_residues: Vec<Residue> = lookup_sprot_sequence(reader, "P04637").map_or_else(
        || first_3d_backed_residues(svc, 100),
        |s| s.bytes().filter_map(Residue::from_ascii).collect(),
    );
    if p53_residues.len() > 175 {
        p53_residues[119] = Residue::W;
        p53_residues[174] = Residue::C;
    } else if p53_residues.len() > 20 {
        p53_residues[10] = Residue::W;
        p53_residues[20] = Residue::C;
    }
    let p53_monomer_fasta = format!(">P04637_mut\n{}\n", residues_to_ascii(&p53_residues));

    // Solved heterodimer: Trastuzumab Fab (1N8Z heavy B + light A).
    let fab_h = load_p3d_selector_sequence(p3d, "1N8Z_B").expect("1N8Z_B chain in structures.p3d");
    let fab_l = load_p3d_selector_sequence(p3d, "1N8Z_A").expect("1N8Z_A chain in structures.p3d");
    let fab_1n8z_fasta = format!(">1N8Z_H_B\n{fab_h}\n>1N8Z_L_A\n{fab_l}\n");

    // Solved heterotetramer (A2B2): Human Hemoglobin alpha (P69905) x2 + beta (P68871) x2.
    let hba = lookup_sprot_sequence(reader, "P69905")
        .or_else(|| load_p3d_selector_sequence(p3d, "2DN1_A"))
        .expect("Hemoglobin alpha sequence");
    let hbb = lookup_sprot_sequence(reader, "P68871")
        .or_else(|| load_p3d_selector_sequence(p3d, "2DN1_B"))
        .expect("Hemoglobin beta sequence");
    let hb_a2b2_fasta = format!(">HBA_1\n{hba}\n>HBA_2\n{hba}\n>HBB_1\n{hbb}\n>HBB_2\n{hbb}\n");

    // Solved homodimer (A2): Human Cu-Zn SOD1 (P00441) x2.
    let sod1 = lookup_sprot_sequence(reader, "P00441")
        .unwrap_or_else(|| residues_to_ascii(&first_3d_backed_residues(svc, 100)));
    let sod1_homodimer_fasta = format!(">SOD1_A\n{sod1}\n>SOD1_B\n{sod1}\n");

    (
        p53_monomer_fasta,
        fab_1n8z_fasta,
        hb_a2b2_fasta,
        sod1_homodimer_fasta,
    )
}

fn sprot_fixture() -> &'static SprotAuditFixture {
    static FIXTURE: OnceLock<SprotAuditFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        init_rayon_pool(None);
        let sprot_path = data_dir().join("sprot2503.pvault");
        let p3d = Arc::clone(shared_p3d_reader().expect("structures.p3d required for sprot2503"));
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&sprot_path).expect("open sprot2503.pvault"))
                .expect("read sprot2503.pvault"),
        );
        let vep_bundle = pvault_query::service::resolve_vep_bundle_for_base_dir(
            &data_dir(),
            None,
            pvault_query::service::VepLoadPolicy::FailClosed,
        )
        .expect("PVVEP08 bundle required for sprot audit_bench");
        let topo_bundle = pvault_query::service::resolve_topo_bundle_for_base_dir(
            &data_dir(),
            None,
            pvault_query::service::TopoLoadPolicy::FailClosed,
        )
        .expect("PVTOPO01 v2 bundle required for sprot audit_bench");
        let svc = VaultService::new(reader)
            .with_structure_vault(Arc::clone(&p3d))
            .with_vep_bundle(vep_bundle)
            .with_topo_bundle(topo_bundle);
        let (p53_monomer_fasta, fab_1n8z_fasta, hb_a2b2_fasta, sod1_homodimer_fasta) =
            build_sprot_fastas(&svc, &p3d);

        // Warm up caches and verify structural multimer invariants outside measurement loop.
        let mut fab_q = ConstructAuditQuery::new(&fab_1n8z_fasta).with_vault_name("sprot2503");
        fab_q.intent = ConstructCompartmentIntent::Secreted;
        let fab_rep = svc.audit_construct(&fab_q).expect("warm 1N8Z Fab audit");
        assert_eq!(fab_rep.chains.len(), 2, "1N8Z Fab should audit 2 chains");
        assert!(
            !fab_rep.shared_pdb_assemblies.is_empty(),
            "1N8Z Fab should resolve shared experimental PDB assembly"
        );

        let hb_q = ConstructAuditQuery::new(&hb_a2b2_fasta).with_vault_name("sprot2503");
        let hb_rep = svc.audit_construct(&hb_q).expect("warm Hb A2B2 audit");
        assert_eq!(hb_rep.chains.len(), 4, "Hb A2B2 should audit 4 chains");

        let sod1_q = ConstructAuditQuery::new(&sod1_homodimer_fasta).with_vault_name("sprot2503");
        let sod1_rep = svc.audit_construct(&sod1_q).expect("warm SOD1 homodimer");
        assert_eq!(
            sod1_rep.chains.len(),
            2,
            "SOD1 homodimer should audit 2 chains"
        );

        SprotAuditFixture {
            svc,
            p53_monomer_fasta,
            fab_1n8z_fasta,
            hb_a2b2_fasta,
            sod1_homodimer_fasta,
        }
    })
}

struct U30AuditFixture {
    svc: VaultService<LocalMmapStorage>,
    short_monomer_fasta: String,
    cah2_p00918_fasta: Option<String>,
    cah2_p00918_mutated_fasta: Option<String>,
    fab_1n8z_fasta: Option<String>,
    hb_a2b2_fasta: Option<String>,
}

/// Deterministically introduces 3 non-wild-type point substitutions at well-structured interior
/// quartile offsets (`len/4`, `len/2`, `3*len/4`) so `cah2_p00918_parent_mutated` exercises live
/// `PVVEP08` neural inference without hardcoding a magic sequence (`INV-BENCH-LIVE-VEP-5`).
fn build_mutated_cah2_fasta(wt_fasta: &str) -> Option<String> {
    let mut seq: Vec<u8> = wt_fasta
        .lines()
        .filter(|line| !line.starts_with('>'))
        .flat_map(|line| line.trim().bytes())
        .collect();
    let len = seq.len();
    if len < 100 {
        return None;
    }
    for idx in [len / 4, len / 2, (3 * len) / 4] {
        seq[idx] = if seq[idx] == b'A' { b'V' } else { b'A' };
    }
    let mutated_ascii = std::str::from_utf8(&seq).ok()?;
    Some(format!(">CAH2_P00918_mut3\n{mutated_ascii}\n"))
}

fn u30_fixture() -> &'static U30AuditFixture {
    static FIXTURE: OnceLock<U30AuditFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        init_rayon_pool(None);
        let data = data_dir();
        let u30_path = data.join("uniref30_2601.pvault");
        let u30_reader = Arc::new(
            VaultReader::open(
                LocalMmapStorage::open(&u30_path).expect("open uniref30_2601.pvault"),
            )
            .expect("read uniref30_2601.pvault"),
        );
        let p3d_opt = shared_p3d_reader();
        let vep_bundle = pvault_query::service::resolve_vep_bundle_for_base_dir(
            &data,
            None,
            pvault_query::service::VepLoadPolicy::FailClosed,
        )
        .expect("PVVEP08 bundle resolution for u30 audit_bench");
        let topo_bundle = pvault_query::service::resolve_topo_bundle_for_base_dir(
            &data,
            None,
            pvault_query::service::TopoLoadPolicy::FailClosed,
        )
        .expect("PVTOPO01 v2 bundle resolution for u30 audit_bench");
        let mut svc = VaultService::new(u30_reader)
            .with_vep_bundle(vep_bundle)
            .with_topo_bundle(topo_bundle);
        let _ = p3d_opt;
        let mut cah2_p00918_fasta = lookup_sprot_sequence(svc.reader(), "UniRef100_P00918")
            .or_else(|| lookup_sprot_sequence(svc.reader(), "P00918"))
            .map(|seq| format!(">CAH2_P00918\n{seq}\n"));
        let mut fab_1n8z_fasta = None;
        let mut hb_a2b2_fasta = None;
        if let Some(p3d) = shared_p3d_reader() {
            svc = svc.with_structure_vault(Arc::clone(p3d));
            if let (Some(h), Some(l)) = (
                load_p3d_selector_sequence(p3d, "1N8Z_B"),
                load_p3d_selector_sequence(p3d, "1N8Z_A"),
            ) {
                fab_1n8z_fasta = Some(format!(">1N8Z_H_B\n{h}\n>1N8Z_L_A\n{l}\n"));
            }
            let sprot_path = data.join("sprot2503.pvault");
            let (hba, hbb) = if sprot_path.exists() {
                let sp = VaultReader::open(
                    LocalMmapStorage::open(&sprot_path).expect("open sprot2503.pvault"),
                )
                .expect("read sprot2503.pvault");
                if cah2_p00918_fasta.is_none() {
                    cah2_p00918_fasta = lookup_sprot_sequence(&sp, "P00918")
                        .map(|seq| format!(">CAH2_P00918\n{seq}\n"));
                }
                (
                    lookup_sprot_sequence(&sp, "P69905"),
                    lookup_sprot_sequence(&sp, "P68871"),
                )
            } else {
                (
                    load_p3d_selector_sequence(p3d, "2DN1_A"),
                    load_p3d_selector_sequence(p3d, "2DN1_B"),
                )
            };
            if let (Some(a), Some(b)) = (hba, hbb) {
                hb_a2b2_fasta = Some(format!(
                    ">HBA_1\n{a}\n>HBA_2\n{a}\n>HBB_1\n{b}\n>HBB_2\n{b}\n"
                ));
            }
        }
        let short_monomer_fasta =
            ">audit_u30_construct\nMKVLWALLVTFLAGCQAKVEMKVLWALLVTFLAGCQAKVE\n".to_owned();
        let warm_q =
            ConstructAuditQuery::new(&short_monomer_fasta).with_vault_name("uniref30_2601");
        let _ = svc
            .audit_construct(&warm_q)
            .expect("warm u30 audit_construct");
        let cah2_p00918_mutated_fasta = cah2_p00918_fasta
            .as_deref()
            .and_then(build_mutated_cah2_fasta);
        U30AuditFixture {
            svc,
            short_monomer_fasta,
            cah2_p00918_fasta,
            cah2_p00918_mutated_fasta,
            fab_1n8z_fasta,
            hb_a2b2_fasta,
        }
    })
}

fn run_query_iter(
    b: &mut criterion::Bencher<'_>,
    svc: &VaultService<LocalMmapStorage>,
    q: &ConstructAuditQuery<'_>,
) {
    let _ = svc.audit_construct(q).expect("warm audit_construct");
    b.iter(|| {
        let rep = svc.audit_construct(black_box(q)).expect("audit_construct");
        black_box((
            rep.chains.len(),
            rep.detected_conflicts + rep.observation_count,
            rep.shared_pdb_assemblies.len(),
        ))
    });
}

fn bench_pfam_seed_audit(c: &mut Criterion, data: &Path) {
    if !data.join("pfam_a.pvault").exists() || !data.join("structures.p3d").exists() {
        return;
    }
    let mut grp = c.benchmark_group("pfam_seed_audit");
    grp.sample_size(20)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(5));

    // Preserve exact historical benchmark ID `pfam_seed_audit/pfam_seed_audit_construct_with_3d`.
    grp.bench_function("pfam_seed_audit_construct_with_3d", |b| {
        let fx = pfam_seed_fixture();
        let q = ConstructAuditQuery::new(&fx.fasta).with_vault_name("pfam_a");
        run_query_iter(b, &fx.svc, &q);
    });
    grp.bench_function("pfam_seed_audit_construct_with_3d_epistasis", |b| {
        let fx = pfam_seed_fixture();
        let mut q = ConstructAuditQuery::new(&fx.fasta).with_vault_name("pfam_a");
        q.include_epistasis = true;
        run_query_iter(b, &fx.svc, &q);
    });
    grp.finish();
}

fn bench_sprot_monomer_audit(c: &mut Criterion, data: &Path) {
    if !data.join("sprot2503.pvault").exists() || !data.join("structures.p3d").exists() {
        return;
    }
    let mut grp = c.benchmark_group("sprot_monomer_audit");
    grp.sample_size(20)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(5));

    grp.bench_function("p53_default", |b| {
        let fx = sprot_fixture();
        let q = ConstructAuditQuery::new(&fx.p53_monomer_fasta).with_vault_name("sprot2503");
        run_query_iter(b, &fx.svc, &q);
    });
    grp.bench_function("p53_epistasis", |b| {
        let fx = sprot_fixture();
        let mut q = ConstructAuditQuery::new(&fx.p53_monomer_fasta).with_vault_name("sprot2503");
        q.include_epistasis = true;
        run_query_iter(b, &fx.svc, &q);
    });
    grp.finish();
}

fn bench_sprot_multimer_audit(c: &mut Criterion, data: &Path) {
    if !data.join("sprot2503.pvault").exists() || !data.join("structures.p3d").exists() {
        return;
    }
    let mut grp = c.benchmark_group("sprot_multimer_audit");
    grp.sample_size(20)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(5));

    grp.bench_function("heterodimer_1n8z_fab_default", |b| {
        let fx = sprot_fixture();
        let mut q = ConstructAuditQuery::new(&fx.fab_1n8z_fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Secreted;
        run_query_iter(b, &fx.svc, &q);
    });
    grp.bench_function("heterodimer_1n8z_fab_epistasis", |b| {
        let fx = sprot_fixture();
        let mut q = ConstructAuditQuery::new(&fx.fab_1n8z_fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Secreted;
        q.include_epistasis = true;
        run_query_iter(b, &fx.svc, &q);
    });
    grp.bench_function("heterotetramer_hb_a2b2_default", |b| {
        let fx = sprot_fixture();
        let q = ConstructAuditQuery::new(&fx.hb_a2b2_fasta).with_vault_name("sprot2503");
        run_query_iter(b, &fx.svc, &q);
    });
    grp.bench_function("homodimer_sod1_default", |b| {
        let fx = sprot_fixture();
        let q = ConstructAuditQuery::new(&fx.sod1_homodimer_fasta).with_vault_name("sprot2503");
        run_query_iter(b, &fx.svc, &q);
    });
    grp.finish();
}

fn bench_u30_monomer_audit(c: &mut Criterion, cah2_fasta: &str) {
    let mut mono_grp = c.benchmark_group("u30_monomer_audit");
    mono_grp
        .sample_size(10)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(8));
    mono_grp.bench_function("cah2_p00918_default", |b| {
        let fx = u30_fixture();
        let q = ConstructAuditQuery::new(cah2_fasta).with_vault_name("uniref30_2601");
        run_query_iter(b, &fx.svc, &q);
    });
    mono_grp.bench_function("cah2_p00918_parent", |b| {
        let fx = u30_fixture();
        let mut q = ConstructAuditQuery::new(cah2_fasta).with_vault_name("uniref30_2601");
        q.parent = Some("P00918");
        run_query_iter(b, &fx.svc, &q);
    });
    if let Some(cah2_mut_fasta) = u30_fixture().cah2_p00918_mutated_fasta.as_deref() {
        mono_grp.bench_function("cah2_p00918_parent_mutated", |b| {
            let fx = u30_fixture();
            let mut q = ConstructAuditQuery::new(cah2_mut_fasta).with_vault_name("uniref30_2601");
            q.parent = Some("P00918");
            // Verify live PVVEP08 neural inference strictly once outside the measurement loop.
            let warm = fx
                .svc
                .audit_construct(&q)
                .expect("warm cah2_p00918_parent_mutated audit");
            assert_eq!(warm.chains.len(), 1, "mutated CAH2 should audit 1 chain");
            let fit = warm.chains[0]
                .construct_fitness
                .as_ref()
                .expect("cah2_p00918_parent_mutated must populate construct_fitness");
            assert!(
                fit.mutated_positions >= 2,
                "cah2_p00918_parent_mutated must score >= 2 mutations, got {}",
                fit.mutated_positions
            );
            assert!(
                matches!(
                    fit.fitness_source,
                    Some(
                        pvault_core::epistasis::FitnessSource::PvvepDual3dEvo
                            | pvault_core::epistasis::FitnessSource::PvvepEvoOnly
                            | pvault_core::epistasis::FitnessSource::Pvvep3dOnly
                    )
                ),
                "cah2_p00918_parent_mutated must exercise live PVVEP08, got {:?}",
                fit.fitness_source
            );
            b.iter(|| {
                let rep = fx
                    .svc
                    .audit_construct(black_box(&q))
                    .expect("audit_construct");
                black_box((
                    rep.chains.len(),
                    rep.detected_conflicts + rep.observation_count,
                    rep.shared_pdb_assemblies.len(),
                ))
            });
        });
    }
    mono_grp.finish();
}

fn bench_u30_audit(c: &mut Criterion, data: &Path) {
    if !data.join("uniref30_2601.pvault").exists() {
        return;
    }

    // Preserve exact historical benchmark ID `vg_construct_audit/u30_with_3d`.
    let mut vg_grp = c.benchmark_group("vg_construct_audit");
    vg_grp
        .sample_size(10)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(8));
    vg_grp.bench_function("u30_with_3d", |b| {
        let fx = u30_fixture();
        let q = ConstructAuditQuery::new(&fx.short_monomer_fasta).with_vault_name("uniref30_2601");
        run_query_iter(b, &fx.svc, &q);
    });
    vg_grp.finish();

    if !data.join("structures.p3d").exists() {
        return;
    }
    if let Some(cah2_fasta) = u30_fixture().cah2_p00918_fasta.as_deref() {
        bench_u30_monomer_audit(c, cah2_fasta);
    }
    let mut multimer_grp = c.benchmark_group("u30_multimer_audit");
    multimer_grp
        .sample_size(10)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(8));
    multimer_grp.bench_function("heterodimer_1n8z_fab_default", |b| {
        let fx = u30_fixture();
        let fasta = fx
            .fab_1n8z_fasta
            .as_deref()
            .expect("1N8Z Fab FASTA from structures.p3d");
        let mut q = ConstructAuditQuery::new(fasta).with_vault_name("uniref30_2601");
        q.intent = ConstructCompartmentIntent::Secreted;
        run_query_iter(b, &fx.svc, &q);
    });
    multimer_grp.bench_function("heterotetramer_hb_a2b2_default", |b| {
        let fx = u30_fixture();
        let fasta = fx
            .hb_a2b2_fasta
            .as_deref()
            .expect("Hb A2B2 FASTA from sprot2503/structures.p3d");
        let q = ConstructAuditQuery::new(fasta).with_vault_name("uniref30_2601");
        run_query_iter(b, &fx.svc, &q);
    });
    multimer_grp.finish();
}

fn bench_audit_construct(c: &mut Criterion) {
    let data = data_dir();
    bench_pfam_seed_audit(c, &data);
    bench_sprot_monomer_audit(c, &data);
    bench_sprot_multimer_audit(c, &data);
    bench_u30_audit(c, &data);
}

criterion_group!(benches, bench_audit_construct);
criterion_main!(benches);
