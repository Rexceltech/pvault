//! Pillar 5: `#[ignore]` live-corpus metamorphic smoke test over local production corpora
//! (`data/sprot2503.pvault`, `data/pfam_a.pvault`, and `data/structures.p3d`).
//!
//! Resolves `data/` via `PVAULT_DATA_DIR` or relative workspace paths (zero hardcoded host
//! paths, upholding `INV-SPLIT-SANITIZE-3`) and skips cleanly when corpus files are absent.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;

use crate::dsl::{
    FilterExpr, FilterFloatPrecision, FilterPageRequest, FilterSortChain, FilterSortOrder,
    MetadataFilterSpec, QueryStatement, SCIENTIFIC_QUERY_PLAYBOOK,
};
use crate::service::{VaultService, federated_filter_metadata_with_summary};

fn locate_corpus_data_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("PVAULT_DATA_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    [
        PathBuf::from("data"),
        manifest_dir.join("../../../data"),
        manifest_dir.join("../../../../data"),
        manifest_dir.join("../../../../../data"),
    ]
    .into_iter()
    .find(|rel| rel.join("sprot2503.pvault").is_file() || rel.join("pfam_a.pvault").is_file())
}

fn eval_live(svc: &VaultService<LocalMmapStorage>, q: &str) -> RoaringBitmap {
    let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("live smoke parse `{q}`: {e}"));
    svc.evaluate_filter_expr(&expr)
        .unwrap_or_else(|e| panic!("live smoke eval `{q}`: {e}"))
}

fn run_sprot_live_assertions(svc: &VaultService<LocalMmapStorage>) {
    let u = eval_live(svc, "len >= 1");
    assert_eq!(u.len(), u64::from(svc.reader().metadata().num_seqs()));

    // ABS, centroid_len negation, mw Excluded Middle
    assert!(eval_live(svc, "ABS(charge - 0) < 0").is_empty());
    let _ = eval_live(svc, "ABS(gravy - 0.0) < 0.5");
    assert_eq!(
        eval_live(svc, "NOT (centroid_len < 200) AND len < 190"),
        eval_live(svc, "centroid_len >= 200 AND len < 190")
    );
    assert_eq!(eval_live(svc, "mw <= 655350 OR mw > 655350"), u);

    // UTF-8 EC, EC wildcards, species operators, tax_id NOT IN
    assert!(eval_live(svc, "ec = '€'").is_empty());
    assert!(!eval_live(svc, "ec = '2.*.*'").is_empty());
    let ec_star = eval_live(svc, "ec = '*'");
    let ec_not_star = eval_live(svc, "ec != '*'");
    assert!(!ec_star.is_empty() && ec_star.len() < u.len());
    assert_eq!(&ec_star | &ec_not_star, u);
    assert!(eval_live(svc, "species = 'sapiens'").is_empty());
    assert_eq!(
        eval_live(svc, "species = 'Homo sapiens'"),
        eval_live(svc, "species IN ('Homo sapiens')")
    );
    assert_eq!(
        eval_live(svc, "tax_id NOT IN 1..10000"),
        eval_live(svc, "NOT (tax_id IN 1..10000)")
    );

    // QueryStatement quoted clause keyword RHS (`gene = 'limit' LIMIT 5`); unquoted rejected
    assert!(QueryStatement::parse("FROM sprot2503 WHERE gene = limit LIMIT 5").is_err());
    let stmt = QueryStatement::parse("FROM sprot2503 WHERE gene = 'limit' LIMIT 5")
        .expect("quoted keyword value must parse");
    let _ = svc
        .evaluate_filter_expr(&stmt.where_expr)
        .expect("gene = 'limit' eval");

    // Set-algebra invariance & monotonic gravy_asc pagination (Quantized default)
    let g_only = eval_live(svc, "gravy > 0.123");
    let id_only = eval_live(svc, "seq_id IN 0..10000");
    assert_eq!(
        eval_live(svc, "gravy > 0.123 AND seq_id IN 0..10000"),
        &g_only & &id_only
    );
    let gp1 = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::GravyAsc,
            )),
        )
        .expect("gravy_asc p1")
        .summary
        .records;
    let gp2 = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                10,
                10,
                FilterSortOrder::GravyAsc,
            )),
        )
        .expect("gravy_asc p2")
        .summary
        .records;
    assert!(
        gp1.last().expect("gp1").biophysics.gravy <= gp2.first().expect("gp2").biophysics.gravy,
        "live sprot gravy_asc Page 1 last must be <= Page 2 first"
    );

    // Exact longest_idr > 255 u16 display (never clamped to 255)
    let idr_gt_255 = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::parse("longest_idr > 255").expect("idr"))
                .with_page(
                    FilterPageRequest::new(0, 5, FilterSortOrder::LongestIdrDesc)
                        .with_float_precision(FilterFloatPrecision::Quantized),
                ),
        )
        .expect("longest_idr > 255")
        .summary
        .records;
    assert!(!idr_gt_255.is_empty());
    assert!(idr_gt_255.iter().all(|r| r.biophysics.longest_idr > 255));

    run_sprot_live_sort_assertions(svc);
}

fn run_sprot_live_sort_assertions(svc: &VaultService<LocalMmapStorage>) {
    // mw_desc Page 1 >= Page 2 and multi-key longest_idr_desc,len_asc cross-page monotonicity
    let p1 = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::MwDesc,
            )),
        )
        .expect("mw_desc p1")
        .summary
        .records;
    let p2 = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                10,
                10,
                FilterSortOrder::MwDesc,
            )),
        )
        .expect("mw_desc p2")
        .summary
        .records;
    assert!(
        p1.last().expect("p1").biophysics.mw_da >= p2.first().expect("p2").biophysics.mw_da,
        "live sprot mw_desc Page 1 last must be >= Page 2 first"
    );

    let chain = FilterSortChain::parse_str("longest_idr_desc,len_asc").expect("chain");
    let fetch_idr = |offset: u64, limit: u16| -> Vec<u32> {
        let req = FilterPageRequest {
            offset,
            limit,
            sort: chain.primary(),
            sort_chain: chain,
            ..FilterPageRequest::default()
        };
        svc.filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(req))
            .expect("idr page")
            .summary
            .records
            .iter()
            .map(|r| r.seq_id)
            .collect()
    };
    let mut idr_concat = fetch_idr(0, 10);
    idr_concat.extend(fetch_idr(10, 10));
    assert_eq!(idr_concat, fetch_idr(0, 20));
}

fn run_p3d_live_assertions(svc: &VaultService<LocalMmapStorage>) {
    // .p3d De Morgan & 0 OR 0 union bound + chain(...) + chain_count partition
    assert_eq!(
        eval_live(svc, "NOT (source = 'pdb' AND plddt >= 90)"),
        eval_live(svc, "(NOT (source = 'pdb')) OR (NOT (plddt >= 90))")
    );
    let a = eval_live(svc, "source = 'pdb' AND plddt >= 90");
    let b = eval_live(svc, "source = 'pdb' AND min_plddt >= 70");
    let ab = eval_live(
        svc,
        "(source = 'pdb' AND plddt >= 90) OR (source = 'pdb' AND min_plddt >= 70)",
    );
    assert!(ab.len() <= a.len() + b.len());
    assert!(
        eval_live(
            svc,
            "chain(source = 'pdb' AND plddt >= 90) OR chain(source = 'pdb' AND min_plddt >= 70)"
        )
        .is_empty()
    );
    let _ = eval_live(
        svc,
        "len >= 1000 AND chain(source = 'pdb' AND resolution <= 2.0 AND len <= 350)",
    );
    let c0 = eval_live(svc, "chain_count = 0");
    let c1 = eval_live(svc, "chain_count = 1");
    let c2 = eval_live(svc, "chain_count >= 2");
    assert_eq!(c0, eval_live(svc, "has_3d = false"));
    assert!((&c1 & &c2).is_empty());
    assert_eq!(&c1 | &c2, eval_live(svc, "has_3d = true"));
    assert!(
        eval_live(svc, "ABS(plddt - 80) > 10").is_subset(&eval_live(svc, "ABS(plddt - 80) >= 10")),
        "ABS(plddt - 80) > 10 must be subset of ABS(plddt - 80) >= 10"
    );

    // Execute ALL 30 built-in @preset:* presets on live sprot2503 + structures.p3d
    for entry in SCIENTIFIC_QUERY_PLAYBOOK {
        let handle = format!("@preset:{}", entry.id);
        let expr = FilterExpr::parse(&handle)
            .unwrap_or_else(|e| panic!("live preset parse `{handle}`: {e}"));
        let res = svc.evaluate_filter_expr(&expr);
        if entry.where_expr.contains("arch") && svc.reader().domain_sidecar().is_none() {
            // `arch` presets require a .pdom vault (e.g. pfam_a); verified on pfam_a below
            continue;
        }
        res.unwrap_or_else(|e| panic!("live preset eval `{handle}` failed: {e}"));
    }
}

#[test]
#[ignore = "live production corpus smoke test (requires data/{sprot2503,pfam_a}.pvault + structures.p3d)"]
fn live_corpus_dsl_metamorphic_smoke() {
    let Some(data_dir) = locate_corpus_data_dir() else {
        eprintln!("[live_corpus_dsl_metamorphic_smoke] data/ corpus not found; skipping cleanly");
        return;
    };
    let p3d_opt = data_dir.join("structures.p3d").is_file().then(|| {
        Arc::new(
            StructureVaultReader::open_path(&data_dir.join("structures.p3d")).expect("open p3d"),
        )
    });

    let sprot_path = data_dir.join("sprot2503.pvault");
    let sprot_svc_opt = sprot_path.is_file().then(|| {
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&sprot_path).expect("mmap sprot"))
                .expect("open sprot"),
        );
        let mut svc = VaultService::new(reader);
        if let Some(p3d) = &p3d_opt {
            svc = svc.with_structure_vault(Arc::clone(p3d));
            let _ = svc.load_prebuilt_p3d_join_sidecar();
        }
        svc
    });

    if let Some(sprot_svc) = &sprot_svc_opt {
        run_sprot_live_assertions(sprot_svc);
        if sprot_svc.p3d_join_bitmaps().is_some() {
            run_p3d_live_assertions(sprot_svc);
        }
    }

    let pfam_path = data_dir.join("pfam_a.pvault");
    if pfam_path.is_file() {
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("mmap pfam"))
                .expect("open pfam"),
        );
        let pfam_svc = VaultService::new(pfam_reader);
        let arch_in = eval_live(&pfam_svc, "arch IN ('PF00017~PF00069', 'PF00018~PF00017')");
        let arch_or = eval_live(
            &pfam_svc,
            "arch = 'PF00017~PF00069' OR arch = 'PF00018~PF00017'",
        );
        assert_eq!(arch_in, arch_or);
        assert_eq!(
            eval_live(&pfam_svc, "arch != 'PF00017~PF00069'"),
            eval_live(&pfam_svc, "NOT (arch = 'PF00017~PF00069')")
        );
        for entry in SCIENTIFIC_QUERY_PLAYBOOK {
            if entry.where_expr.contains("arch") {
                let handle = format!("@preset:{}", entry.id);
                let _ = eval_live(&pfam_svc, &handle);
            }
        }

        if let Some(sprot_svc) = &sprot_svc_opt {
            let roster = [
                ("pfam_a", pfam_svc.clone()),
                ("sprot2503", sprot_svc.clone()),
            ];
            let expr =
                FilterExpr::parse("arch IN ('PF00017~PF00069', 'PF00018~PF00017')").expect("parse");
            let fed =
                federated_filter_metadata_with_summary(&roster, &MetadataFilterSpec::new(expr))
                    .expect("federated arch IN");
            assert_eq!(fed.matched_seq_count, arch_in.len());
        }
    }
}
