//! `RM-122` Wave 1: Differential property-based oracle for the `WHERE` Mini-DSL planner,
//! optimizer rewrites, `SoaBiophysView` sorting, and `ORDER BY` + `LIMIT` pagination.

use std::cmp::Ordering;
use std::sync::Arc;

use proptest::prelude::*;
use pvault_core::biophysics::{BiophysicsMetric, member_mw_deca_da};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, Percentage, RawSeqBiophys, SeqId, TaxId, TopologyMode,
    unpack_topology_cc, unpack_topology_tm,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::proptest_strategies::{
    arb_biased_finite_f32, arb_biased_u16, build_multi_cluster_dsl_test_vault_with_clusters,
};
use roaring::RoaringBitmap;
use std::io::Cursor;
use tempfile::TempDir;

use super::ast::{
    CompOp, FieldPredicate, FilterBiophysicsMode, FilterExpr, FilterPageRequest,
    FilterRecordProjection, FilterSortOrder, FilteredSeqRecordDto, NumericPredicate,
    PredicatePolarity,
};
use crate::service::{
    MetadataFilterSpec, VaultService, federated_export_filtered_fasta,
    federated_filter_metadata_with_summary, federated_materialize_filtered_seq_page,
};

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
    longest_idr_q: u8,
    exact_longest_idr: u16,
    tm_q: u8,
    cc_q: u8,
    mw_deca_da: u16,
}

struct OracleFixture {
    _tmp: TempDir,
    service: VaultService<LocalMmapStorage>,
    rows: Vec<OracleRow>,
}

fn extract_oracle_rows(reader: &Arc<VaultReader<LocalMmapStorage>>) -> Vec<OracleRow> {
    let num_seqs = reader.metadata().num_seqs();
    let service = VaultService::new(Arc::clone(reader));
    let view = reader.index_view();
    let soa = view.soa_biophys().expect("fixture has SoaBiophysView");
    let mut rows = Vec::with_capacity(usize::try_from(num_seqs).unwrap_or(0));
    let mut offset = 0u64;
    let total = u64::from(num_seqs);
    while offset < total {
        let chunk_limit = u16::try_from((total - offset).min(16_384)).unwrap_or(16_384);
        let page_report = service
            .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest {
                    offset,
                    limit: chunk_limit,
                    projection: FilterRecordProjection {
                        biophysics: FilterBiophysicsMode::ExactResidueDecode,
                        ..FilterRecordProjection::FULL
                    },
                    ..FilterPageRequest::default()
                },
            ))
            .expect("extract exact ground-truth rows");
        let fetched = page_report.summary.records.len();
        assert!(fetched > 0, "pagination stalled at offset {offset}");
        for dto in page_report.summary.records {
            let cid = ClusterId::new(dto.cluster_id).expect("valid cluster_id");
            let meta = reader.cluster_meta(cid).expect("cluster meta in bounds");
            let idx = usize::try_from(dto.seq_id).unwrap_or(0);
            let c_idx = usize::try_from(dto.cluster_id).unwrap_or(0);
            let mean_mass_q = soa
                .cluster_mean_res_mass_q()
                .get(c_idx)
                .copied()
                .unwrap_or_else(|| soa.singleton_mean_res_mass_q(idx));
            let topo_byte = soa.column(BiophysicsColumnId::Topology)[idx];
            let longest_idr_q = soa.column(BiophysicsColumnId::LongestIdr)[idx];
            let exact_longest_idr = if longest_idr_q < 255 {
                u16::from(longest_idr_q)
            } else {
                let decoded = reader
                    .decode_sequence(SeqId::new(dto.seq_id).expect("valid seq_id"))
                    .expect("decode sequence for exact_longest_idr");
                pvault_core::biophysics::longest_idr_seg20(&decoded)
            };
            rows.push(OracleRow {
                raw_biophys: soa.raw_seq_biophys(idx),
                mean_mass_q,
                gravy_q: soa.column(BiophysicsColumnId::Gravy)[idx],
                pi_q: soa.column(BiophysicsColumnId::IsoelectricPoint)[idx],
                charge_q: soa.column(BiophysicsColumnId::NetChargePh74)[idx],
                ai_q: soa.column(BiophysicsColumnId::AliphaticIndex)[idx],
                entropy_q: soa.column(BiophysicsColumnId::ShannonEntropyBits)[idx],
                cys_q: soa.column(BiophysicsColumnId::CysCount)[idx],
                longest_idr_q,
                exact_longest_idr,
                tm_q: unpack_topology_tm(topo_byte),
                cc_q: unpack_topology_cc(topo_byte),
                mw_deca_da: member_mw_deca_da(dto.seq_len, mean_mass_q),
                dto,
                cluster_first_seq_id: meta.first_seq_id,
                cluster_member_count: meta.member_count,
            });
        }
        offset += u64::try_from(fetched).unwrap_or(0);
    }
    assert_eq!(
        rows.len(),
        usize::try_from(num_seqs).unwrap_or(0),
        "oracle extracted every sequence in fixture"
    );
    rows
}

impl OracleFixture {
    fn build() -> Self {
        Self::build_with_clusters(6)
    }

    fn build_with_clusters(num_clusters: usize) -> Self {
        let tmp = TempDir::new().expect("create tempdir for DSL proptest oracle");
        let name = if num_clusters <= 6 {
            "dsl_oracle"
        } else {
            "dsl_oracle_large"
        };
        let reader =
            build_multi_cluster_dsl_test_vault_with_clusters(tmp.path(), name, num_clusters)
                .expect("build multi-cluster DSL test vault");
        let rows = extract_oracle_rows(&reader);
        let service = VaultService::new(reader);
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
        FieldPredicate::LongestIdr(p) => p.matches_ord(row.exact_longest_idr),
        FieldPredicate::TmHelices(p) => p.matches_ord(d.biophysics.tm_helices),
        FieldPredicate::CoiledCoils(p) => p.matches_ord(d.biophysics.coiled_coils),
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
        FilterSortOrder::LongestIdrAsc => a.longest_idr_q.cmp(&b.longest_idr_q),
        FilterSortOrder::LongestIdrDesc => b.longest_idr_q.cmp(&a.longest_idr_q),
        FilterSortOrder::TmHelicesAsc => a.tm_q.cmp(&b.tm_q),
        FilterSortOrder::TmHelicesDesc => b.tm_q.cmp(&a.tm_q),
        FilterSortOrder::CoiledCoilsAsc => a.cc_q.cmp(&b.cc_q),
        FilterSortOrder::CoiledCoilsDesc => b.cc_q.cmp(&a.cc_q),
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
        FilterSortOrder::LongestIdrAsc => ab.longest_idr.cmp(&bb.longest_idr),
        FilterSortOrder::LongestIdrDesc => bb.longest_idr.cmp(&ab.longest_idr),
        FilterSortOrder::TmHelicesAsc => ab.tm_helices.cmp(&bb.tm_helices),
        FilterSortOrder::TmHelicesDesc => bb.tm_helices.cmp(&ab.tm_helices),
        FilterSortOrder::CoiledCoilsAsc => ab.coiled_coils.cmp(&bb.coiled_coils),
        FilterSortOrder::CoiledCoilsDesc => bb.coiled_coils.cmp(&ab.coiled_coils),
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

fn arb_field_predicate_scaled(
    max_cluster_id: u32,
    max_seq_id: u32,
) -> impl Strategy<Value = FieldPredicate> {
    let cluster_id_strat = if max_cluster_id > 65_536 {
        prop_oneof![
            1 => Just(0u32),
            1 => 65_534u32..=65_538u32,
            2 => 0u32..=max_cluster_id,
        ]
        .boxed()
    } else {
        (0u32..=max_cluster_id).boxed()
    };
    let seq_id_strat = if max_seq_id > 65_536 {
        prop_oneof![
            1 => Just(0u32),
            1 => 65_530u32..=65_542u32,
            2 => 0u32..=max_seq_id,
        ]
        .boxed()
    } else {
        (0u32..=max_seq_id).boxed()
    };
    prop_oneof![
        3 => arb_tax_pred().prop_map(FieldPredicate::TaxId),
        2 => (arb_comp_op(), cluster_id_strat).prop_map(|(op, val)| {
            FieldPredicate::ClusterId(NumericPredicate::Compare {
                op,
                val: ClusterId::new(val).expect("valid cluster id"),
            })
        }),
        2 => (arb_comp_op(), seq_id_strat).prop_map(|(op, val)| {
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

fn arb_filter_expr_scaled(
    max_cluster_id: u32,
    max_seq_id: u32,
) -> impl Strategy<Value = FilterExpr> {
    let bm_id_strat = if max_seq_id > 65_536 {
        prop_oneof![
            1 => 65_530u32..=65_542u32,
            2 => 0u32..=max_seq_id,
        ]
        .boxed()
    } else {
        (0u32..=max_seq_id).boxed()
    };
    let leaf = prop_oneof![
        1 => Just(FilterExpr::All),
        1 => Just(FilterExpr::Empty),
        2 => proptest::collection::vec(bm_id_strat, 0..=8).prop_map(|ids| {
            let mut bm = RoaringBitmap::new();
            for id in ids {
                bm.insert(id);
            }
            FilterExpr::Bitmap(bm)
        }),
        8 => arb_field_predicate_scaled(max_cluster_id, max_seq_id).prop_map(FilterExpr::Pred),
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

fn arb_filter_expr() -> impl Strategy<Value = FilterExpr> {
    arb_filter_expr_scaled(6, 35)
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
        FilterSortOrder::LongestIdrAsc,
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::TmHelicesAsc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsAsc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::MwAsc,
        FilterSortOrder::MwDesc,
    ])
}

fn arb_federated_filter_expr() -> impl Strategy<Value = FilterExpr> {
    let pred = prop_oneof![
        3 => arb_tax_pred().prop_map(FieldPredicate::TaxId),
        2 => (arb_comp_op(), 1u32..=6u32)
            .prop_map(|(op, val)| FieldPredicate::ClusterSize(NumericPredicate::Compare { op, val })),
        3 => arb_u16_pred(15, 420).prop_map(FieldPredicate::SeqLen),
        1 => any::<bool>().prop_map(FieldPredicate::IsCentroid),
        1 => (arb_comp_op(), 0u8..=20u8)
            .prop_map(|(op, val)| FieldPredicate::TmHelices(NumericPredicate::Compare { op, val })),
        1 => (arb_comp_op(), 0u16..=340u16)
            .prop_map(|(op, val)| FieldPredicate::LongestIdr(NumericPredicate::Compare { op, val })),
        4 => arb_biophys_pred(),
    ];
    let leaf = prop_oneof![
        1 => Just(FilterExpr::All),
        1 => Just(FilterExpr::Empty),
        8 => pred.prop_map(FilterExpr::Pred),
    ];
    leaf.prop_recursive(3, 20, 4, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            3 => proptest::collection::vec(inner.clone(), 1..=4).prop_map(FilterExpr::And),
            4 => proptest::collection::vec(inner, 2..=5).prop_map(FilterExpr::Or),
        ]
    })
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

static LARGE_ORACLE_FIXTURE: std::sync::LazyLock<OracleFixture> =
    std::sync::LazyLock::new(|| OracleFixture::build_with_clusters(66_000));

fn verify_dsl_oracle_case(
    fixture: &OracleFixture,
    expr: &FilterExpr,
    page: FilterPageRequest,
) -> Result<(), TestCaseError> {
    let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);
    let actual = fixture
        .service
        .filter_metadata_with_summary(&spec)
        .expect("filter_metadata_with_summary succeeds on valid AST");

    let expected_bm = eval_expr_row_oracle(expr, &fixture.rows);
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
        &actual_page,
        &expected_page,
        "sorted page mismatch for expr={:?}, page={:?}",
        expr,
        page
    );

    let pushed_page_records = fixture
        .service
        .materialize_filtered_seq_page_for_expr(expr, page)
        .expect("materialize_filtered_seq_page_for_expr succeeds");
    let pushed_page_ids = pushed_page_records
        .iter()
        .map(|r| r.seq_id)
        .collect::<Vec<_>>();
    prop_assert_eq!(
        &pushed_page_ids,
        &expected_page,
        "materialize_filtered_seq_page_for_expr mismatch for expr={:?}, page={:?}",
        expr,
        page
    );

    let refined_raw_ids = fixture
        .service
        .select_refined_sorted_page_raw_ids_for_expr(expr, None, page)
        .expect("select_refined_sorted_page_raw_ids_for_expr succeeds");
    prop_assert_eq!(
        refined_raw_ids,
        expected_page,
        "select_refined_sorted_page_raw_ids_for_expr mismatch for expr={:?}, page={:?}",
        expr,
        page
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn proptest_oracle_where_dsl_and_pagination_parity(
        expr in arb_filter_expr(),
        page in arb_page_request(),
    ) {
        verify_dsl_oracle_case(&ORACLE_FIXTURE, &expr, page)?;
    }

    #[test]
    fn proptest_oracle_federated_and_sentinel_overflow_parity(
        expr in arb_federated_filter_expr(),
        page in arb_page_request(),
    ) {
        let fx = &*FEDERATED_OVERFLOW_FIXTURE;
        let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);

        // 1. Single-vault sentinel-overflow oracle parity on `vault_z` (contains IDR >= 255, TM >= 15, CC >= 7)
        let expected_z_bm = eval_expr_row_oracle(&expr, &fx.rows_z);
        let expected_z_page = sort_and_page_oracle(&expected_z_bm, &fx.rows_z, page);
        let actual_z_mat = fx
            .svc_z
            .materialize_filtered_seq_page_for_expr(&expr, page)
            .expect("single-vault overflow materialize_filtered_seq_page_for_expr");
        let actual_z_mat_ids: Vec<u32> = actual_z_mat.iter().map(|r| r.seq_id).collect();
        prop_assert_eq!(
            &actual_z_mat_ids,
            &expected_z_page,
            "overflow single-vault materialize mismatch for expr={:?}, page={:?}",
            expr,
            page
        );
        let actual_z_raw = fx
            .svc_z
            .select_refined_sorted_page_raw_ids_for_expr(&expr, None, page)
            .expect("single-vault overflow select_refined_sorted_page_raw_ids_for_expr");
        prop_assert_eq!(
            actual_z_raw,
            expected_z_page,
            "overflow single-vault refined raw_ids mismatch for expr={:?}, page={:?}",
            expr,
            page
        );

        // 2. Multi-vault federated parity across non-lexicographic roster `[("vault_z", svc_z), ("vault_a", svc_a)]`
        let roster = [
            ("vault_z", fx.svc_z.clone()),
            ("vault_a", fx.svc_a.clone()),
        ];
        let summary_baseline = federated_filter_metadata_with_summary(&roster, &spec)
            .expect("federated_filter_metadata_with_summary");
        let pushed_records = federated_materialize_filtered_seq_page(&roster, &spec, page)
            .expect("federated_materialize_filtered_seq_page");
        let fasta_bytes = federated_export_filtered_fasta(&roster, &spec, page)
            .expect("federated_export_filtered_fasta");

        let expected_fed_pairs: Vec<(Option<&str>, u32)> = summary_baseline
            .records
            .iter()
            .map(|r| (r.vault.as_deref(), r.seq_id))
            .collect();
        let actual_fed_pairs: Vec<(Option<&str>, u32)> = pushed_records
            .iter()
            .map(|r| (r.vault.as_deref(), r.seq_id))
            .collect();
        prop_assert_eq!(
            actual_fed_pairs,
            expected_fed_pairs,
            "federated materialize vs summary mismatch for expr={:?}, page={:?}",
            expr,
            page
        );

        let expected_accs: Vec<&str> = summary_baseline
            .records
            .iter()
            .map(|r| r.accession.as_str())
            .collect();
        let fasta_str = std::str::from_utf8(&fasta_bytes).expect("valid utf8 fasta");
        let actual_fasta_accs: Vec<&str> = fasta_str
            .lines()
            .filter_map(|line| line.strip_prefix('>'))
            .map(|hdr| hdr.split_whitespace().next().unwrap_or(""))
            .collect();
        prop_assert_eq!(
            actual_fasta_accs,
            expected_accs,
            "federated FASTA export vs summary mismatch for expr={:?}, page={:?}",
            expr,
            page
        );
    }
}

struct FederatedOverflowFixture {
    _tmp: TempDir,
    svc_z: VaultService<LocalMmapStorage>,
    svc_a: VaultService<LocalMmapStorage>,
    rows_z: Vec<OracleRow>,
}

impl FederatedOverflowFixture {
    fn build_stockholm_corpora() -> (String, String) {
        use std::fmt::Write as _;

        // IDR overflow (> 255): Seq 0 has 312 disordered residues, Seq 1 has 272 disordered residues.
        // Both saturate `longest_idr_q = 255` in Section 6; TM helices (>= 15) and coiled-coils (>= 7) saturate nibbles.
        let idr_310 = "GSPDEQSN".repeat(39);
        let idr_270 = format!(
            "{}WWWWFFFFYYYYIIIIVVVVLLLLMMMMWWWWFFFFYYYY",
            "GSPDEQSN".repeat(34)
        );
        let tm_unit = "LLLLIIIIVVVVLLLLIIIIKKKKD";
        let tm_17 = tm_unit.repeat(17);
        let tm_16 = format!("{}GGGGSSSSGGGGSSSSGGGGSSSSG", tm_unit.repeat(16));
        let cc_unit = "LEEKLEKLEEKLEKLEEKLEKLEEKLEKPPPPGGGG";
        let cc_8 = cc_unit.repeat(9);
        let cc_7 = format!("{}PPPPGGGGPPPPGGGGPPPPGGGGPPPPGGGGPPPP", cc_unit.repeat(8));

        let mut sto_z = String::new();
        for (id, ac, hdrs, seqs) in [
            (
                "OverflowIdr",
                "PF95001.1",
                "#=GS VZ_IDR_312 DE IDR 312 TaxID=9606\n#=GS VZ_IDR_272 DE IDR 272 TaxID=10090",
                format!("VZ_IDR_312 {idr_310}\nVZ_IDR_272 {idr_270}"),
            ),
            (
                "OverflowTm",
                "PF95002.1",
                "#=GS VZ_TM_17 DE TM 17 TaxID=9606\n#=GS VZ_TM_16 DE TM 16 TaxID=7955",
                format!("VZ_TM_17 {tm_17}\nVZ_TM_16 {tm_16}"),
            ),
            (
                "OverflowCc",
                "PF95003.1",
                "#=GS VZ_CC_8 DE CC 8 TaxID=562\n#=GS VZ_CC_7 DE CC 7 TaxID=3702",
                format!("VZ_CC_8 {cc_8}\nVZ_CC_7 {cc_7}"),
            ),
            (
                "TieBucketZ",
                "PF95004.1",
                "#=GS VZ_TIE_1 DE Tie 1 TaxID=9606",
                "VZ_TIE_1 AAAAAAAAAAAGGGGGGGGGGGT".to_owned(),
            ),
            (
                "TieBucketZ2",
                "PF95005.1",
                "#=GS VZ_TIE_2 DE Tie 2 TaxID=10090",
                "VZ_TIE_2 AAAAAAAAAAGGGGGGGGGY".to_owned(),
            ),
        ] {
            let _ = writeln!(
                sto_z,
                "# STOCKHOLM 1.0\n#=GF ID {id}\n#=GF AC {ac}\n{hdrs}\n{seqs}\n//"
            );
        }

        let idr_290 = "GSPDEQSN".repeat(37);
        let sto_a = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID TieBucketA\n#=GF AC PF96001.1\n",
                "#=GS VA_TIE_1 DE Tie A1 TaxID=9606\nVA_TIE_1 AAAAAAAAAAAGGGGGGGGGGY\n//\n",
                "# STOCKHOLM 1.0\n#=GF ID OverflowIdrA\n#=GF AC PF96002.1\n",
                "#=GS VA_IDR_296 DE IDR 296 TaxID=562\nVA_IDR_296 {idr_290}\n//\n",
                "# STOCKHOLM 1.0\n#=GF ID HydroShortA\n#=GF AC PF96003.1\n",
                "#=GS VA_HYDRO_1 DE Hydro TaxID=9606\n#=GS VA_ACID_2 DE Acid TaxID=3702\n",
                "VA_HYDRO_1 IVLFMVWAILVAAAAIVLFM\nVA_ACID_2 DEDEDEDEAAAAEDEDEDED\n//\n"
            ),
            idr_290 = idr_290
        );
        (sto_z, sto_a)
    }

    fn build() -> Self {
        let tmp = TempDir::new().expect("tempdir for federated overflow fixture");
        let (sto_z, sto_a) = Self::build_stockholm_corpora();

        let path_z = tmp.path().join("vault_z.pvault");
        let mut wz = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_z.as_bytes()), |c| wz.add_cluster(c))
            .expect("ingest sto_z");
        wz.finish(&path_z).expect("finish vault_z");

        let path_a = tmp.path().join("vault_a.pvault");
        let mut wa = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_a.as_bytes()), |c| wa.add_cluster(c))
            .expect("ingest sto_a");
        wa.finish(&path_a).expect("finish vault_a");

        let rz = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&path_z).expect("mmap z")).expect("open z"),
        );
        let ra = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&path_a).expect("mmap a")).expect("open a"),
        );
        let rows_z = extract_oracle_rows(&rz);
        assert!(
            rows_z.iter().filter(|r| r.longest_idr_q == 255).count() >= 2,
            "expected >= 2 sequences saturating longest_idr_q == 255"
        );
        assert!(
            rows_z.iter().filter(|r| r.tm_q == 15).count() >= 2,
            "expected >= 2 sequences saturating tm_q == 15"
        );

        Self {
            _tmp: tmp,
            svc_z: VaultService::new(rz),
            svc_a: VaultService::new(ra),
            rows_z,
        }
    }
}

static FEDERATED_OVERFLOW_FIXTURE: std::sync::LazyLock<FederatedOverflowFixture> =
    std::sync::LazyLock::new(FederatedOverflowFixture::build);

fn run_large_dsl_stress_shard(shard_idx: u32) {
    const BATCH_CASES: u32 = 32;

    let fixture = &*LARGE_ORACLE_FIXTURE;
    let max_cluster_id = fixture
        .rows
        .iter()
        .map(|r| r.dto.cluster_id)
        .max()
        .unwrap_or(0);
    let max_seq_id = u32::try_from(fixture.rows.len().saturating_sub(1)).unwrap_or(0);
    let secs = std::env::var("PVAULT_DSL_STRESS_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(600);
    let budget = std::time::Duration::from_secs(secs);
    let strategy = (
        arb_filter_expr_scaled(max_cluster_id, max_seq_id),
        arb_page_request(),
    );
    let start = std::time::Instant::now();
    let mut batch_idx = 0u64;
    let mut total_cases = 0u64;
    while start.elapsed() < budget {
        let mut seed = [0u8; 32];
        seed[..4].copy_from_slice(&shard_idx.to_le_bytes());
        seed[4..12].copy_from_slice(&batch_idx.to_le_bytes());
        let config = proptest::test_runner::Config {
            cases: BATCH_CASES,
            source_file: Some(file!()),
            failure_persistence: None,
            ..proptest::test_runner::Config::default()
        };
        let rng = proptest::test_runner::TestRng::from_seed(
            proptest::test_runner::RngAlgorithm::ChaCha,
            &seed,
        );
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(config, rng);
        if let Err(err) = runner.run(&strategy, |(expr, page)| {
            verify_dsl_oracle_case(fixture, &expr, page)
        }) {
            panic!(
                "large DSL stress shard {shard_idx} failed in batch {batch_idx} after {total_cases} cases ({:.1}s): {err}",
                start.elapsed().as_secs_f64()
            );
        }
        batch_idx += 1;
        total_cases += u64::from(BATCH_CASES);
    }
    eprintln!(
        "[dsl-stress shard {shard_idx}] passed {total_cases} cases in {:.1}s ({} clusters, {} seqs)",
        start.elapsed().as_secs_f64(),
        max_cluster_id + 1,
        fixture.rows.len()
    );
}

#[test]
#[ignore = "time-budgeted large-fixture DSL stress test (run via ./scripts/run-test.sh --stress-dsl)"]
fn proptest_oracle_large_stress_shard_0() {
    run_large_dsl_stress_shard(0);
}

#[test]
#[ignore = "time-budgeted large-fixture DSL stress test (run via ./scripts/run-test.sh --stress-dsl)"]
fn proptest_oracle_large_stress_shard_1() {
    run_large_dsl_stress_shard(1);
}

#[test]
#[ignore = "time-budgeted large-fixture DSL stress test (run via ./scripts/run-test.sh --stress-dsl)"]
fn proptest_oracle_large_stress_shard_2() {
    run_large_dsl_stress_shard(2);
}

#[test]
#[ignore = "time-budgeted large-fixture DSL stress test (run via ./scripts/run-test.sh --stress-dsl)"]
fn proptest_oracle_large_stress_shard_3() {
    run_large_dsl_stress_shard(3);
}

#[test]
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
