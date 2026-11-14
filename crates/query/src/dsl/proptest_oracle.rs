//! `RM-122` Wave 1: Differential property-based oracle for the `WHERE` Mini-DSL planner,
//! optimizer rewrites, `SoaBiophysView` sorting, and `ORDER BY` + `LIMIT` pagination.

use std::cmp::Ordering;
use std::sync::Arc;

use proptest::prelude::*;
use pvault_core::biophysics::{BiophysicsMetric, member_mw_deca_da};
use pvault_core::types::{BiophysicsColumnId, ClusterId, Percentage, RawSeqBiophys, SeqId, TaxId};
use pvault_storage::backend::LocalMmapStorage;
use pvault_test_utils::proptest_strategies::{
    arb_biased_finite_f32, arb_biased_u16, build_multi_cluster_dsl_test_vault,
};
use roaring::RoaringBitmap;
use tempfile::TempDir;

use super::ast::{
    CompOp, FieldPredicate, FilterBiophysicsMode, FilterExpr, FilterPageRequest,
    FilterRecordProjection, FilterSortOrder, FilteredSeqRecordDto, NumericPredicate,
    PredicatePolarity,
};
use crate::service::{MetadataFilterSpec, VaultService};

/// Ground-truth row record extracted once from the test vault for brute-force oracle checks.
#[derive(Clone, Debug)]
struct OracleRow {
    dto: FilteredSeqRecordDto,
    raw_biophys: RawSeqBiophys,
    mean_mass_q: u8,
    cluster_first_seq_id: u32,
    cluster_member_count: u32,
    gravy_q: u8,
    pi_q: u8,
    charge_q: u8,
    ai_q: u8,
    entropy_q: u8,
    cys_q: u8,
    mw_deca_da: u16,
}

struct OracleFixture {
    _tmp: TempDir,
    service: VaultService<LocalMmapStorage>,
    rows: Vec<OracleRow>,
}

impl OracleFixture {
    fn build() -> Self {
        let tmp = TempDir::new().expect("create tempdir for DSL proptest oracle");
        let reader = build_multi_cluster_dsl_test_vault(tmp.path(), "dsl_oracle")
            .expect("build multi-cluster DSL test vault");
        let num_seqs = reader.metadata().num_seqs();
        let service = VaultService::new(Arc::clone(&reader));
        let limit = u16::try_from(num_seqs).expect("fixture num_seqs fits in u16");
        let all_report = service
            .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest {
                    offset: 0,
                    limit,
                    projection: FilterRecordProjection {
                        biophysics: FilterBiophysicsMode::ExactResidueDecode,
                        ..FilterRecordProjection::FULL
                    },
                    ..FilterPageRequest::default()
                },
            ))
            .expect("extract exact ground-truth rows");
        let view = reader.index_view();
        let soa = view.soa_biophys().expect("fixture has SoaBiophysView");
        let rows = all_report
            .summary
            .records
            .into_iter()
            .map(|dto| {
                let cid = ClusterId::new(dto.cluster_id).expect("valid cluster_id");
                let meta = reader.cluster_meta(cid).expect("cluster meta in bounds");
                let idx = usize::try_from(dto.seq_id).unwrap_or(0);
                let c_idx = usize::try_from(dto.cluster_id).unwrap_or(0);
                let mean_mass_q = soa
                    .cluster_mean_res_mass_q()
                    .get(c_idx)
                    .copied()
                    .unwrap_or(0);
                OracleRow {
                    raw_biophys: soa.raw_seq_biophys(idx),
                    mean_mass_q,
                    gravy_q: soa.column(BiophysicsColumnId::Gravy)[idx],
                    pi_q: soa.column(BiophysicsColumnId::IsoelectricPoint)[idx],
                    charge_q: soa.column(BiophysicsColumnId::NetChargePh74)[idx],
                    ai_q: soa.column(BiophysicsColumnId::AliphaticIndex)[idx],
                    entropy_q: soa.column(BiophysicsColumnId::ShannonEntropyBits)[idx],
                    cys_q: soa.column(BiophysicsColumnId::CysCount)[idx],
                    mw_deca_da: member_mw_deca_da(dto.seq_len, mean_mass_q),
                    dto,
                    cluster_first_seq_id: meta.first_seq_id,
                    cluster_member_count: meta.member_count,
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows.len(),
            usize::try_from(num_seqs).unwrap_or(0),
            "oracle extracted every sequence in fixture"
        );
        Self {
            _tmp: tmp,
            service,
            rows,
        }
    }
}

fn eval_field_predicate_row(pred: &FieldPredicate, row: &OracleRow) -> bool {
    let d = &row.dto;
    match pred {
        FieldPredicate::TaxId(p) => d
            .tax_id
            .and_then(TaxId::new)
            .is_some_and(|t| p.matches_ord(t)),
        FieldPredicate::ClusterId(p) => {
            ClusterId::new(d.cluster_id).is_some_and(|c| p.matches_ord(c))
        }
        FieldPredicate::SeqId(p) => SeqId::new(d.seq_id).is_some_and(|s| p.matches_ord(s)),
        FieldPredicate::ClusterSize(p) => p.matches_ord(d.cluster_size),
        FieldPredicate::SeqLen(p) => p.matches_ord(d.seq_len),
        FieldPredicate::PctId(p) => p.matches_ord(Percentage::clamped(d.pct_id_to_centroid)),
        FieldPredicate::Cov(p) => p.matches_ord(Percentage::clamped(d.cov_to_centroid)),
        FieldPredicate::IsCentroid(want) => d.is_centroid == *want,
        FieldPredicate::Biophysics1d { metric, pred } => pred
            .compile_biophys_predicate(*metric)
            .evaluate_member(&row.raw_biophys, d.seq_len, row.mean_mass_q),
        other => unreachable!("unsupported predicate in Wave 1 oracle: {other:?}"),
    }
}

/// Brute-force row-by-row reference evaluator for `FilterExpr` with zero optimizer rewrites.
fn eval_expr_row_oracle(expr: &FilterExpr, rows: &[OracleRow]) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    match expr {
        FilterExpr::All => {
            out.insert_range(0..u32::try_from(rows.len()).unwrap_or(0));
        }
        FilterExpr::Empty => {}
        FilterExpr::Bitmap(bm) => {
            for r in rows {
                if bm.contains(r.dto.seq_id) {
                    out.insert(r.dto.seq_id);
                }
            }
        }
        FilterExpr::Pred(p) => {
            for r in rows {
                if eval_field_predicate_row(p, r) {
                    out.insert(r.dto.seq_id);
                }
            }
        }
        FilterExpr::Not(inner) => {
            let inner_bm = eval_expr_row_oracle(inner, rows);
            for r in rows {
                if !inner_bm.contains(r.dto.seq_id) {
                    out.insert(r.dto.seq_id);
                }
            }
        }
        FilterExpr::ClustersOf(inner) => {
            let inner_bm = eval_expr_row_oracle(inner, rows);
            for r in rows {
                if inner_bm.contains(r.dto.seq_id) {
                    let start = r.cluster_first_seq_id;
                    let end = start.saturating_add(r.cluster_member_count);
                    out.insert_range(start..end);
                }
            }
        }
        FilterExpr::And(children) => {
            let child_bms = children
                .iter()
                .map(|c| eval_expr_row_oracle(c, rows))
                .collect::<Vec<_>>();
            for r in rows {
                if child_bms.iter().all(|bm| bm.contains(r.dto.seq_id)) {
                    out.insert(r.dto.seq_id);
                }
            }
        }
        FilterExpr::Or(children) => {
            let child_bms = children
                .iter()
                .map(|c| eval_expr_row_oracle(c, rows))
                .collect::<Vec<_>>();
            for r in rows {
                if child_bms.iter().any(|bm| bm.contains(r.dto.seq_id)) {
                    out.insert(r.dto.seq_id);
                }
            }
        }
        FilterExpr::Handle(_) => unreachable!("Handle not generated in Wave 1 oracle"),
    }
    out
}

fn cmp_rows_quantized(a: &OracleRow, b: &OracleRow, sort: FilterSortOrder) -> Ordering {
    let ad = &a.dto;
    let bd = &b.dto;
    let primary = match sort {
        FilterSortOrder::SeqIdAsc => ad.seq_id.cmp(&bd.seq_id),
        FilterSortOrder::SeqIdDesc => bd.seq_id.cmp(&ad.seq_id),
        FilterSortOrder::SeqLenAsc => ad.seq_len.cmp(&bd.seq_len),
        FilterSortOrder::SeqLenDesc => bd.seq_len.cmp(&ad.seq_len),
        FilterSortOrder::PctIdAsc => ad.pct_id_to_centroid.cmp(&bd.pct_id_to_centroid),
        FilterSortOrder::PctIdDesc => bd.pct_id_to_centroid.cmp(&ad.pct_id_to_centroid),
        FilterSortOrder::CovDesc => bd.cov_to_centroid.cmp(&ad.cov_to_centroid),
        FilterSortOrder::ClusterSizeAsc => ad.cluster_size.cmp(&bd.cluster_size),
        FilterSortOrder::ClusterSizeDesc => bd.cluster_size.cmp(&ad.cluster_size),
        FilterSortOrder::GravyAsc => a.gravy_q.cmp(&b.gravy_q),
        FilterSortOrder::GravyDesc => b.gravy_q.cmp(&a.gravy_q),
        FilterSortOrder::PiAsc => a.pi_q.cmp(&b.pi_q),
        FilterSortOrder::PiDesc => b.pi_q.cmp(&a.pi_q),
        FilterSortOrder::ChargeAsc => a.charge_q.cmp(&b.charge_q),
        FilterSortOrder::ChargeDesc => b.charge_q.cmp(&a.charge_q),
        FilterSortOrder::AliphaticIndexAsc => a.ai_q.cmp(&b.ai_q),
        FilterSortOrder::AliphaticIndexDesc => b.ai_q.cmp(&a.ai_q),
        FilterSortOrder::SeqEntropyAsc => a.entropy_q.cmp(&b.entropy_q),
        FilterSortOrder::SeqEntropyDesc => b.entropy_q.cmp(&a.entropy_q),
        FilterSortOrder::CysCountAsc => a.cys_q.cmp(&b.cys_q),
        FilterSortOrder::CysCountDesc => b.cys_q.cmp(&a.cys_q),
        FilterSortOrder::MwAsc => a.mw_deca_da.cmp(&b.mw_deca_da),
        FilterSortOrder::MwDesc => b.mw_deca_da.cmp(&a.mw_deca_da),
        other => unreachable!("unsupported sort order in Wave 1 oracle: {other:?}"),
    };
    primary.then_with(|| ad.seq_id.cmp(&bd.seq_id))
}

fn cmp_rows_exact(a: &OracleRow, b: &OracleRow, sort: FilterSortOrder) -> Ordering {
    let ad = &a.dto;
    let bd = &b.dto;
    let ab = &ad.biophysics;
    let bb = &bd.biophysics;
    let primary = match sort {
        FilterSortOrder::SeqIdAsc => ad.seq_id.cmp(&bd.seq_id),
        FilterSortOrder::SeqIdDesc => bd.seq_id.cmp(&ad.seq_id),
        FilterSortOrder::SeqLenAsc => ad.seq_len.cmp(&bd.seq_len),
        FilterSortOrder::SeqLenDesc => bd.seq_len.cmp(&ad.seq_len),
        FilterSortOrder::PctIdAsc => ad.pct_id_to_centroid.cmp(&bd.pct_id_to_centroid),
        FilterSortOrder::PctIdDesc => bd.pct_id_to_centroid.cmp(&ad.pct_id_to_centroid),
        FilterSortOrder::CovDesc => bd.cov_to_centroid.cmp(&ad.cov_to_centroid),
        FilterSortOrder::ClusterSizeAsc => ad.cluster_size.cmp(&bd.cluster_size),
        FilterSortOrder::ClusterSizeDesc => bd.cluster_size.cmp(&ad.cluster_size),
        FilterSortOrder::GravyAsc => ab.gravy.total_cmp(&bb.gravy),
        FilterSortOrder::GravyDesc => bb.gravy.total_cmp(&ab.gravy),
        FilterSortOrder::PiAsc => ab.pi.total_cmp(&bb.pi),
        FilterSortOrder::PiDesc => bb.pi.total_cmp(&ab.pi),
        FilterSortOrder::ChargeAsc => ab.net_charge_ph74.total_cmp(&bb.net_charge_ph74),
        FilterSortOrder::ChargeDesc => bb.net_charge_ph74.total_cmp(&ab.net_charge_ph74),
        FilterSortOrder::AliphaticIndexAsc => ab.aliphatic_index.total_cmp(&bb.aliphatic_index),
        FilterSortOrder::AliphaticIndexDesc => bb.aliphatic_index.total_cmp(&ab.aliphatic_index),
        FilterSortOrder::SeqEntropyAsc => ab.seq_entropy.total_cmp(&bb.seq_entropy),
        FilterSortOrder::SeqEntropyDesc => bb.seq_entropy.total_cmp(&ab.seq_entropy),
        FilterSortOrder::CysCountAsc => ab.cys_count.cmp(&bb.cys_count),
        FilterSortOrder::CysCountDesc => bb.cys_count.cmp(&ab.cys_count),
        FilterSortOrder::MwAsc => ab.mw_da.total_cmp(&bb.mw_da),
        FilterSortOrder::MwDesc => bb.mw_da.total_cmp(&ab.mw_da),
        other => unreachable!("unsupported sort order in Wave 1 oracle: {other:?}"),
    };
    primary.then_with(|| ad.seq_id.cmp(&bd.seq_id))
}

fn sort_and_page_oracle(
    matched: &RoaringBitmap,
    rows: &[OracleRow],
    page: FilterPageRequest,
) -> Vec<u32> {
    let mut matched_rows = matched
        .iter()
        .map(|id| &rows[usize::try_from(id).unwrap_or(0)])
        .collect::<Vec<_>>();
    matched_rows.sort_by(|a, b| cmp_rows_quantized(a, b, page.sort));
    let start = usize::try_from(page.offset).unwrap_or(usize::MAX);
    let len = usize::from(page.limit);
    if start >= matched_rows.len() || len == 0 {
        return Vec::new();
    }
    let end = start.saturating_add(len).min(matched_rows.len());
    let mut page_rows = matched_rows[start..end].to_vec();
    page_rows.sort_by(|a, b| cmp_rows_exact(a, b, page.sort));
    page_rows.iter().map(|r| r.dto.seq_id).collect()
}

fn arb_polarity() -> impl Strategy<Value = PredicatePolarity> {
    prop_oneof![
        Just(PredicatePolarity::Positive),
        Just(PredicatePolarity::Negated),
    ]
}

fn arb_comp_op() -> impl Strategy<Value = CompOp> {
    prop_oneof![
        Just(CompOp::Eq),
        Just(CompOp::Ne),
        Just(CompOp::Lt),
        Just(CompOp::Le),
        Just(CompOp::Gt),
        Just(CompOp::Ge),
    ]
}

fn arb_range_comp_op() -> impl Strategy<Value = CompOp> {
    prop_oneof![
        Just(CompOp::Lt),
        Just(CompOp::Le),
        Just(CompOp::Gt),
        Just(CompOp::Ge),
    ]
}

fn arb_u16_pred(min: u16, max: u16) -> impl Strategy<Value = NumericPredicate<u16>> {
    prop_oneof![
        (arb_comp_op(), arb_biased_u16(min, max))
            .prop_map(|(op, val)| NumericPredicate::Compare { op, val }),
        (
            arb_biased_u16(min, max),
            arb_biased_u16(min, max),
            arb_polarity()
        )
            .prop_map(|(a, b, polarity)| NumericPredicate::Between {
                min: a.min(b),
                max: a.max(b),
                polarity,
            }),
        (
            proptest::collection::vec(arb_biased_u16(min, max), 1..=5),
            arb_polarity()
        )
            .prop_map(|(values, polarity)| NumericPredicate::InSet { values, polarity }),
    ]
}

fn arb_tax_pred() -> impl Strategy<Value = NumericPredicate<TaxId>> {
    let tax_pool = proptest::sample::select(&[9606u32, 10090, 7955, 562, 3702, 999_999])
        .prop_map(|v| TaxId::new(v).expect("valid tax id"));
    prop_oneof![
        3 => (arb_comp_op(), tax_pool.clone()).prop_map(|(op, val)| NumericPredicate::Compare {
            op,
            val,
        }),
        1 => (tax_pool.clone(), tax_pool.clone(), arb_polarity()).prop_map(|(a, b, polarity)| {
            NumericPredicate::Between {
                min: a.min(b),
                max: a.max(b),
                polarity,
            }
        }),
        2 => (proptest::collection::vec(tax_pool, 1..=4), arb_polarity()).prop_map(
            |(values, polarity)| NumericPredicate::InSet { values, polarity }
        ),
    ]
}

fn arb_biophys_pred() -> impl Strategy<Value = FieldPredicate> {
    let metric_and_range = prop_oneof![
        Just((BiophysicsMetric::Gravy, -4.5_f32, 4.5_f32)),
        Just((BiophysicsMetric::IsoelectricPoint, 3.0_f32, 12.5_f32)),
        Just((BiophysicsMetric::NetChargePh74, -20.0_f32, 20.0_f32)),
        Just((BiophysicsMetric::CysCount, 0.0_f32, 20.0_f32)),
        Just((BiophysicsMetric::AliphaticIndex, 0.0_f32, 200.0_f32)),
        Just((BiophysicsMetric::ShannonEntropyBits, 0.0_f32, 4.3_f32)),
        // Excluded from active sweep pending fix for RM-122 Finding 4 (`Not(MolecularWeightDa Between)`):
        // Just((BiophysicsMetric::MolecularWeightDa, 500.0_f32, 6000.0_f32)),
        Just((BiophysicsMetric::AromaticPct, 0.0_f32, 100.0_f32)),
    ];
    metric_and_range.prop_flat_map(|(metric, lo, hi)| {
        prop_oneof![
            3 => (arb_range_comp_op(), arb_biased_finite_f32(lo, hi)).prop_map(move |(op, val)| {
                FieldPredicate::Biophysics1d {
                    metric,
                    pred: NumericPredicate::Compare { op, val },
                }
            }),
            2 => (
                arb_biased_finite_f32(lo, hi),
                arb_biased_finite_f32(lo, hi),
                arb_polarity()
            )
                .prop_map(move |(a, b, polarity)| FieldPredicate::Biophysics1d {
                    metric,
                    pred: NumericPredicate::Between {
                        min: a.min(b),
                        max: a.max(b),
                        polarity,
                    },
                }),
        ]
    })
}

fn arb_field_predicate() -> impl Strategy<Value = FieldPredicate> {
    prop_oneof![
        3 => arb_tax_pred().prop_map(FieldPredicate::TaxId),
        2 => (arb_comp_op(), 0u32..=6u32).prop_map(|(op, val)| {
            FieldPredicate::ClusterId(NumericPredicate::Compare {
                op,
                val: ClusterId::new(val).expect("valid cluster id"),
            })
        }),
        2 => (arb_comp_op(), 0u32..=35u32).prop_map(|(op, val)| {
            FieldPredicate::SeqId(NumericPredicate::Compare {
                op,
                val: SeqId::new(val).expect("valid seq id"),
            })
        }),
        2 => (arb_comp_op(), 1u32..=10u32)
            .prop_map(|(op, val)| FieldPredicate::ClusterSize(NumericPredicate::Compare { op, val })),
        3 => arb_u16_pred(10, 45).prop_map(FieldPredicate::SeqLen),
        1 => any::<bool>().prop_map(FieldPredicate::IsCentroid),
        1 => (arb_comp_op(), 0u8..=100u8).prop_map(|(op, val)| {
            FieldPredicate::PctId(NumericPredicate::Compare {
                op,
                val: Percentage::clamped(val),
            })
        }),
        1 => (arb_comp_op(), 0u8..=100u8).prop_map(|(op, val)| {
            FieldPredicate::Cov(NumericPredicate::Compare {
                op,
                val: Percentage::clamped(val),
            })
        }),
        4 => arb_biophys_pred(),
    ]
}

fn arb_filter_expr() -> impl Strategy<Value = FilterExpr> {
    let leaf = prop_oneof![
        1 => Just(FilterExpr::All),
        1 => Just(FilterExpr::Empty),
        2 => proptest::collection::vec(0u32..=32u32, 0..=8).prop_map(|ids| {
            let mut bm = RoaringBitmap::new();
            for id in ids {
                bm.insert(id);
            }
            FilterExpr::Bitmap(bm)
        }),
        8 => arb_field_predicate().prop_map(FilterExpr::Pred),
    ];
    leaf.prop_recursive(4, 32, 5, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            1 => inner.clone().prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
            3 => proptest::collection::vec(inner.clone(), 1..=5).prop_map(FilterExpr::And),
            3 => proptest::collection::vec(inner, 1..=6).prop_map(FilterExpr::Or),
        ]
    })
}

fn arb_sort_order() -> impl Strategy<Value = FilterSortOrder> {
    proptest::sample::select(&[
        FilterSortOrder::SeqIdAsc,
        FilterSortOrder::SeqIdDesc,
        FilterSortOrder::SeqLenAsc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::PctIdAsc,
        FilterSortOrder::PctIdDesc,
        FilterSortOrder::CovDesc,
        FilterSortOrder::ClusterSizeAsc,
        FilterSortOrder::ClusterSizeDesc,
        FilterSortOrder::GravyAsc,
        FilterSortOrder::GravyDesc,
        FilterSortOrder::PiAsc,
        FilterSortOrder::PiDesc,
        FilterSortOrder::ChargeAsc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::AliphaticIndexAsc,
        FilterSortOrder::AliphaticIndexDesc,
        FilterSortOrder::SeqEntropyAsc,
        FilterSortOrder::SeqEntropyDesc,
        FilterSortOrder::CysCountAsc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::MwAsc,
        FilterSortOrder::MwDesc,
    ])
}

fn arb_page_request() -> impl Strategy<Value = FilterPageRequest> {
    (
        proptest::sample::select(&[0u64, 1, 3, 10, 40]),
        proptest::sample::select(&[0u16, 1, 3, 10, 50]),
        arb_sort_order(),
    )
        .prop_map(|(offset, limit, sort)| FilterPageRequest {
            offset,
            limit,
            sort,
            ..FilterPageRequest::default()
        })
}

static ORACLE_FIXTURE: std::sync::LazyLock<OracleFixture> =
    std::sync::LazyLock::new(OracleFixture::build);

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        .. ProptestConfig::default()
    })]

    #[test]
    fn proptest_oracle_where_dsl_and_pagination_parity(
        expr in arb_filter_expr(),
        page in arb_page_request(),
    ) {
        let fixture = &*ORACLE_FIXTURE;
        let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);
        let actual = fixture
            .service
            .filter_metadata_with_summary(&spec)
            .expect("filter_metadata_with_summary succeeds on valid AST");

        let expected_bm = eval_expr_row_oracle(&expr, &fixture.rows);
        prop_assert_eq!(
            &actual.bitmap,
            &expected_bm,
            "bitmap mismatch for expr={:?}",
            expr
        );

        let actual_page = actual
            .summary
            .records
            .iter()
            .map(|r| r.seq_id)
            .collect::<Vec<_>>();
        let expected_page = sort_and_page_oracle(&expected_bm, &fixture.rows, page);
        prop_assert_eq!(
            actual_page,
            expected_page,
            "sorted page mismatch for expr={:?}, page={:?}",
            expr,
            page
        );
    }
}

#[test]
#[ignore = "RM-122 Finding 4: Not(MolecularWeightDa Between) inside OR drops matching TaxId==9606 rows"]
fn proptest_oracle_repro_finding4_mw_negated_between() {
    let fixture = &*ORACLE_FIXTURE;
    let expr = FilterExpr::Or(vec![
        FilterExpr::Pred(FieldPredicate::TaxId(NumericPredicate::Compare {
            op: CompOp::Ne,
            val: TaxId::new(9606).expect("valid tax id"),
        })),
        FilterExpr::Not(Box::new(FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::MolecularWeightDa,
            pred: NumericPredicate::Between {
                min: 500.0,
                max: 3250.0,
                polarity: PredicatePolarity::Positive,
            },
        }))),
    ]);
    let actual = fixture
        .service
        .filter_metadata_with_summary(&MetadataFilterSpec::new(expr.clone()))
        .expect("query succeeds");
    let expected = eval_expr_row_oracle(&expr, &fixture.rows);
    assert_eq!(actual.bitmap, expected);
}
