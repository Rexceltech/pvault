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

use crate::dsl::{
    CompOp, FieldPredicate, FilterBiophysicsMode, FilterExpr, FilterPageRequest,
    FilterRecordProjection, FilterSortOrder, FilteredSeqRecordDto, MetadataFilterSpec,
    NumericPredicate, PredicatePolarity,
};
use crate::service::{
    ConformationFilter, VaultService, federated_export_filtered_fasta,
    federated_filter_metadata_with_summary, federated_materialize_filtered_seq_page,
};

/// Ground-truth row record extracted once from the test vault for brute-force oracle checks.
#[derive(Clone, Debug)]
struct OracleRow {
    dto: FilteredSeqRecordDto,
    exact_biophys: pvault_core::biophysics::BiophysicsSummaryDto,
    raw_biophys: RawSeqBiophys,
    has_pvovf1: bool,
    mean_mass_q: u8,
    centroid_len: u16,
    pe: u8,
    reviewed: bool,
    cluster_first_seq_id: u32,
    cluster_member_count: u32,
    gravy_q: u8,
    pi_q: u8,
    charge_q: u8,
    a280_q: u8,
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
    let decode_all_exact = num_seqs <= 16_384;
    let service = VaultService::new(Arc::clone(reader));
    let view = reader.index_view();
    let soa = view.soa_biophys().expect("fixture has SoaBiophysView");
    let has_pvovf1 = soa.overflow().is_some();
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
            rows.push(build_oracle_row(
                reader,
                &soa,
                has_pvovf1,
                decode_all_exact,
                dto,
            ));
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

fn build_oracle_row(
    reader: &VaultReader<LocalMmapStorage>,
    soa: &pvault_core::biophysics::SoaBiophysView<'_>,
    has_pvovf1: bool,
    decode_all_exact: bool,
    dto: FilteredSeqRecordDto,
) -> OracleRow {
    let cid = ClusterId::new(dto.cluster_id).expect("valid cluster_id");
    let meta = reader.cluster_meta(cid).expect("cluster meta in bounds");
    let sid = SeqId::new(dto.seq_id).expect("valid seq_id");
    let idx = usize::try_from(dto.seq_id).unwrap_or(0);
    let c_idx = usize::try_from(dto.cluster_id).unwrap_or(0);
    let mean_mass_q = soa
        .cluster_mean_res_mass_q()
        .get(c_idx)
        .copied()
        .unwrap_or_else(|| soa.singleton_mean_res_mass_q(idx));
    let topo_byte = soa.column(BiophysicsColumnId::Topology)[idx];
    let longest_idr_q = soa.column(BiophysicsColumnId::LongestIdr)[idx];
    let (exact_biophys, exact_longest_idr) = if decode_all_exact || longest_idr_q == 255 {
        let decoded = reader
            .decode_sequence(sid)
            .expect("decode sequence for non-circular oracle");
        let termini = reader.seq_termini_at(sid);
        let poly = pvault_core::types::PolypeptideSlice::with_termini(&decoded, termini);
        let bio = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly);
        if decode_all_exact {
            assert_eq!(
                dto.biophysics, bio,
                "ExactResidueDecode DTO must match independent sequence-decoded oracle at seq_id={}",
                dto.seq_id
            );
        }
        (bio, pvault_core::biophysics::longest_idr_seg20(poly))
    } else {
        (dto.biophysics, u16::from(longest_idr_q))
    };
    let pe = pvault_core::types::ProteinExistence::extract_from_description(&dto.description) as u8;
    let reviewed = dto.accession.starts_with("sp|");
    OracleRow {
        raw_biophys: soa.raw_seq_biophys(idx),
        exact_biophys,
        has_pvovf1,
        mean_mass_q,
        centroid_len: meta.centroid_len,
        pe,
        reviewed,
        gravy_q: soa.column(BiophysicsColumnId::Gravy)[idx],
        pi_q: soa.column(BiophysicsColumnId::IsoelectricPoint)[idx],
        charge_q: soa.column(BiophysicsColumnId::NetChargePh74)[idx],
        a280_q: soa.column(BiophysicsColumnId::Uv280Extinction)[idx],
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
    }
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

#[derive(Clone, Copy)]
enum FloatPrecisionMode {
    /// Vault has `<= 16_384` rows: every continuous float predicate evaluates strictly exact.
    Exact,
    /// Vault has `> 16_384` rows (`LARGE_ORACLE_FIXTURE`): broad continuous float predicates
    /// (and narrow leaves under effective `Or`, which `coalesce_f32_intervals` may merge into
    /// a broad predicate) use cell-closed 3-valued sound-sandwich bounds.
    LargeVaultSandwich { in_effective_or: bool },
}

struct BiophysEvalRowCtx<'a> {
    exact_biophys: &'a pvault_core::biophysics::BiophysicsSummaryDto,
    exact_longest_idr: u16,
    raw_biophys: &'a RawSeqBiophys,
    seq_len: u16,
    mean_mass_q: u8,
    mw_deca_da: u16,
    charge_q: u8,
    a280_q: u8,
    has_pvovf1: bool,
    precision_mode: FloatPrecisionMode,
}

fn raw_continuous_planar_byte(metric: BiophysicsMetric, raw: &RawSeqBiophys) -> Option<u8> {
    let bias = |v: i8| v.to_ne_bytes()[0] ^ 0x80;
    match metric {
        BiophysicsMetric::IsoelectricPoint => Some(raw.pi_q),
        BiophysicsMetric::Gravy => Some(bias(raw.gravy_q)),
        BiophysicsMetric::NetChargePh74 => Some(bias(raw.charge_q)),
        BiophysicsMetric::ShannonEntropyBits => Some(raw.entropy_q),
        BiophysicsMetric::AliphaticIndex => Some(raw.ai_q),
        BiophysicsMetric::AromaticPct => Some(raw.aromatic_pct_q),
        BiophysicsMetric::FractionChargedResidues => Some(raw.fcr_q),
        BiophysicsMetric::Uv280Extinction => Some(raw.a280_q),
        BiophysicsMetric::MaxHydropathyWindow19 => Some(bias(raw.max_hydro_19_q)),
        _ => None,
    }
}

fn is_narrow_float_pred(metric: BiophysicsMetric, pred: &NumericPredicate<f32>) -> bool {
    let step = pvault_core::predicates::biophys_metric_bin_step(metric);
    let syntactic_narrow = match pred {
        NumericPredicate::Compare { op: CompOp::Eq, .. }
        | NumericPredicate::InSet {
            polarity: PredicatePolarity::Positive,
            ..
        } => true,
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => min.is_finite() && max.is_finite() && *max >= *min && (*max - *min) < step,
        _ => false,
    };
    if syntactic_narrow {
        return true;
    }
    let hybrid = pred.compile_biophys_hybrid(metric);
    hybrid.quantized.is_always_false() && !hybrid.possible.is_always_false()
}

/// Non-circular exact sequence-decoded evaluator for `FieldPredicate::Biophysics1d`
/// (`INV-ORACLE-NONCIRCULAR-1`). Never delegates overflow columns or `<= 16_384`-row continuous
/// floats to `compile_biophys_predicate().evaluate_member(...)`.
///
/// Returns `(definite_hit, possible_hit)` where `definite_hit <= possible_hit`:
/// - For all `<= 16_384`-row fixtures, all discrete/overflow/`CysPct`/`ProPct` columns, and all
///   sub-bin narrow predicates at any scale: `definite == possible == exact`.
/// - For broad continuous-float predicates on `> 16_384`-row fixtures (`LARGE_ORACLE_FIXTURE`),
///   returns `(exact && quant, exact || quant)` so both exact Pass 3A (`cand_est <= 16_384` /
///   `boundary <= 16_384`) and quantized fallback satisfy the sound sandwich.
fn eval_biophys_1d_bounds(
    metric: BiophysicsMetric,
    pred: &NumericPredicate<f32>,
    ctx: &BiophysEvalRowCtx<'_>,
) -> (bool, bool) {
    let exact = match metric {
        BiophysicsMetric::CysCount => {
            let hit = pred.matches_f32(f32::from(ctx.exact_biophys.cys_count));
            return (hit, hit);
        }
        BiophysicsMetric::ProCount => {
            let hit = pred.matches_f32(f32::from(ctx.exact_biophys.pro_count));
            return (hit, hit);
        }
        BiophysicsMetric::TrpTyrCount => {
            let hit = pred.matches_f32(f32::from(ctx.exact_biophys.trp_tyr_count));
            return (hit, hit);
        }
        BiophysicsMetric::LongestIdr => {
            let hit = pred.matches_f32(f32::from(ctx.exact_longest_idr));
            return (hit, hit);
        }
        BiophysicsMetric::MolecularWeightDa => {
            let exact_round = ctx.exact_biophys.mw_da.round();
            let hit = if ctx.has_pvovf1 {
                if ctx.mw_deca_da == u16::MAX || exact_round >= 655_350.0 {
                    pred.matches_f32(exact_round)
                } else {
                    pred.matches_f32(f32::from(ctx.mw_deca_da) * 10.0)
                }
            } else if ctx.mw_deca_da == u16::MAX {
                pred.matches_f32(ctx.exact_biophys.mw_da)
            } else {
                pred.matches_f32(f32::from(ctx.mw_deca_da) * 10.0)
            };
            return (hit, hit);
        }
        BiophysicsMetric::CysPct | BiophysicsMetric::ProPct => {
            let hit = ctx
                .exact_biophys
                .metric_value(metric)
                .is_some_and(|v| pred.matches_f32(v));
            return (hit, hit);
        }
        BiophysicsMetric::NetChargePh74 => {
            if ctx.has_pvovf1 && (ctx.charge_q <= 1 || ctx.charge_q == u8::MAX) {
                let charge_x10 = (ctx.exact_biophys.net_charge_ph74 * 10.0).round() / 10.0;
                let hit = pred.matches_f32(charge_x10);
                return (hit, hit);
            }
            ctx.exact_biophys.net_charge_ph74
        }
        BiophysicsMetric::Uv280Extinction => {
            if ctx.has_pvovf1 && ctx.a280_q == u8::MAX {
                let a280_x100 = (ctx.exact_biophys.a280 * 100.0).round() / 100.0;
                let hit = pred.matches_f32(a280_x100);
                return (hit, hit);
            }
            ctx.exact_biophys.a280
        }
        BiophysicsMetric::IsoelectricPoint
        | BiophysicsMetric::Gravy
        | BiophysicsMetric::MaxHydropathyWindow19
        | BiophysicsMetric::AliphaticIndex
        | BiophysicsMetric::ShannonEntropyBits
        | BiophysicsMetric::FractionChargedResidues
        | BiophysicsMetric::AromaticPct => {
            let Some(v) = ctx.exact_biophys.metric_value(metric) else {
                return (false, false);
            };
            v
        }
        BiophysicsMetric::Topology => {
            unreachable!("Topology is evaluated via TmHelices/CoiledCoils")
        }
    };

    let exact_hit = pred.matches_f32(exact);
    let stay_exact = match ctx.precision_mode {
        FloatPrecisionMode::Exact => true,
        FloatPrecisionMode::LargeVaultSandwich { in_effective_or } => {
            !in_effective_or && is_narrow_float_pred(metric, pred)
        }
    };
    if stay_exact {
        (exact_hit, exact_hit)
    } else {
        let hybrid = pred.compile_biophys_hybrid(metric);
        let quant_hit =
            hybrid
                .quantized
                .evaluate_member(ctx.raw_biophys, ctx.seq_len, ctx.mean_mass_q);
        let poss_cell =
            hybrid
                .possible
                .evaluate_member(ctx.raw_biophys, ctx.seq_len, ctx.mean_mass_q);
        let def_cell = raw_continuous_planar_byte(metric, ctx.raw_biophys)
            .is_some_and(|b| ((hybrid.definite_lut[usize::from(b >> 6)] >> (b & 63)) & 1) != 0);
        (
            exact_hit && quant_hit && def_cell,
            exact_hit || quant_hit || poss_cell,
        )
    }
}

fn eval_biophys_1d_noncircular(
    metric: BiophysicsMetric,
    pred: &NumericPredicate<f32>,
    ctx: &BiophysEvalRowCtx<'_>,
) -> bool {
    let (def, poss) = eval_biophys_1d_bounds(metric, pred, ctx);
    assert_eq!(
        def, poss,
        "eval_biophys_1d_noncircular requires exact regime (FloatPrecisionMode::Exact)"
    );
    def
}

fn eval_field_predicate_row_bounds(
    pred: &FieldPredicate,
    row: &OracleRow,
    precision_mode: FloatPrecisionMode,
) -> (bool, bool) {
    if let FieldPredicate::Biophysics1d { metric, pred } = pred {
        return eval_biophys_1d_bounds(
            *metric,
            pred,
            &BiophysEvalRowCtx {
                exact_biophys: &row.exact_biophys,
                exact_longest_idr: row.exact_longest_idr,
                raw_biophys: &row.raw_biophys,
                seq_len: row.dto.seq_len,
                mean_mass_q: row.mean_mass_q,
                mw_deca_da: row.mw_deca_da,
                charge_q: row.charge_q,
                a280_q: row.a280_q,
                has_pvovf1: row.has_pvovf1,
                precision_mode,
            },
        );
    }
    let hit = eval_field_predicate_row(pred, row, precision_mode);
    (hit, hit)
}

fn eval_field_predicate_row(
    pred: &FieldPredicate,
    row: &OracleRow,
    precision_mode: FloatPrecisionMode,
) -> bool {
    let d = &row.dto;
    match pred {
        FieldPredicate::TaxId(p) => {
            let (pos_p, is_neg) = p.split_negation();
            let pos = d
                .tax_id
                .and_then(TaxId::new)
                .is_some_and(|t| pos_p.matches_ord(t));
            if is_neg { !pos } else { pos }
        }
        FieldPredicate::Pe(p) => {
            let (pos_p, is_neg) = p.split_negation();
            let pos = pos_p.matches_ord(row.pe);
            if is_neg { !pos } else { pos }
        }
        FieldPredicate::Reviewed(want) => row.reviewed == *want,
        FieldPredicate::ClusterId(p) => {
            ClusterId::new(d.cluster_id).is_some_and(|c| p.matches_ord(c))
        }
        FieldPredicate::SeqId(p) => SeqId::new(d.seq_id).is_some_and(|s| p.matches_ord(s)),
        FieldPredicate::ClusterSize(p) => p.matches_ord(d.cluster_size),
        FieldPredicate::CentroidLen(p) => p.matches_ord(row.centroid_len),
        FieldPredicate::SeqLen(p) => p.matches_ord(d.seq_len),
        FieldPredicate::PctId(p) => p.matches_ord(Percentage::clamped(d.pct_id_to_centroid)),
        FieldPredicate::Cov(p) => p.matches_ord(Percentage::clamped(d.cov_to_centroid)),
        FieldPredicate::IsCentroid(want) => d.is_centroid == *want,
        FieldPredicate::HasIntactNTerm(want) => d.has_intact_n_term() == *want,
        FieldPredicate::HasIntactCTerm(want) => d.has_intact_c_term() == *want,
        FieldPredicate::LongestIdr(p) => p.matches_ord(row.exact_longest_idr),
        FieldPredicate::TmHelices(p) => p.matches_ord(row.exact_biophys.tm_helices),
        FieldPredicate::CoiledCoils(p) => p.matches_ord(row.exact_biophys.coiled_coils),
        FieldPredicate::Biophysics1d { metric, pred } => eval_biophys_1d_noncircular(
            *metric,
            pred,
            &BiophysEvalRowCtx {
                exact_biophys: &row.exact_biophys,
                exact_longest_idr: row.exact_longest_idr,
                raw_biophys: &row.raw_biophys,
                seq_len: d.seq_len,
                mean_mass_q: row.mean_mass_q,
                mw_deca_da: row.mw_deca_da,
                charge_q: row.charge_q,
                a280_q: row.a280_q,
                has_pvovf1: row.has_pvovf1,
                precision_mode,
            },
        ),
        other => unreachable!("unsupported predicate in Wave 1 oracle: {other:?}"),
    }
}

fn expand_oracle_clusters(bm: &RoaringBitmap, rows: &[OracleRow]) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    for r in rows {
        if bm.contains(r.dto.seq_id) {
            let start = r.cluster_first_seq_id;
            let end = start.saturating_add(r.cluster_member_count);
            out.insert_range(start..end);
        }
    }
    out
}

fn eval_expr_row_oracle_bounds_ctx(
    expr: &FilterExpr,
    rows: &[OracleRow],
    negated: bool,
    in_effective_or: bool,
) -> (RoaringBitmap, RoaringBitmap) {
    let precision_mode = if rows.len() <= 16_384 {
        FloatPrecisionMode::Exact
    } else {
        FloatPrecisionMode::LargeVaultSandwich { in_effective_or }
    };
    let full_u = || {
        let mut u = RoaringBitmap::new();
        u.insert_range(0..u32::try_from(rows.len()).unwrap_or(0));
        u
    };
    match expr {
        FilterExpr::All => {
            let u = full_u();
            (u.clone(), u)
        }
        FilterExpr::Empty => (RoaringBitmap::new(), RoaringBitmap::new()),
        FilterExpr::Bitmap(bm) => {
            let mut out = RoaringBitmap::new();
            for r in rows {
                if bm.contains(r.dto.seq_id) {
                    out.insert(r.dto.seq_id);
                }
            }
            (out.clone(), out)
        }
        FilterExpr::Pred(p) => {
            let mut def = RoaringBitmap::new();
            let mut poss = RoaringBitmap::new();
            for r in rows {
                let (d, ps) = eval_field_predicate_row_bounds(p, r, precision_mode);
                if d {
                    def.insert(r.dto.seq_id);
                }
                if ps {
                    poss.insert(r.dto.seq_id);
                }
            }
            (def, poss)
        }
        FilterExpr::Not(inner) => {
            let (in_d, in_p) =
                eval_expr_row_oracle_bounds_ctx(inner, rows, !negated, in_effective_or);
            let u = full_u();
            (&u - &in_p, &u - &in_d)
        }
        FilterExpr::ClustersOf(inner) => {
            let (in_d, in_p) = eval_expr_row_oracle_bounds_ctx(inner, rows, false, false);
            (
                expand_oracle_clusters(&in_d, rows),
                expand_oracle_clusters(&in_p, rows),
            )
        }
        FilterExpr::And(children) => {
            let child_or = in_effective_or || negated;
            let mut def = full_u();
            let mut poss = full_u();
            for c in children {
                let (cd, cp) = eval_expr_row_oracle_bounds_ctx(c, rows, negated, child_or);
                def &= &cd;
                poss &= &cp;
            }
            (def, poss)
        }
        FilterExpr::Or(children) => {
            let child_or = in_effective_or || !negated;
            let mut def = RoaringBitmap::new();
            let mut poss = RoaringBitmap::new();
            for c in children {
                let (cd, cp) = eval_expr_row_oracle_bounds_ctx(c, rows, negated, child_or);
                def |= &cd;
                poss |= &cp;
            }
            (def, poss)
        }
        FilterExpr::Handle(_) | FilterExpr::Chain(_) | FilterExpr::Protein(_) => {
            unreachable!("Handle/Chain/Protein not generated in Wave 1 oracle")
        }
    }
}

/// Brute-force 3-valued sound-sandwich reference evaluator for `FilterExpr` with zero optimizer
/// rewrites (`INV-ORACLE-NONCIRCULAR-1`). Returns `(definite_bm, possible_bm)` with
/// `definite_bm ⊆ possible_bm`; on all `<= 16_384`-row fixtures, `definite_bm == possible_bm`.
fn eval_expr_row_oracle_bounds(
    expr: &FilterExpr,
    rows: &[OracleRow],
) -> (RoaringBitmap, RoaringBitmap) {
    eval_expr_row_oracle_bounds_ctx(expr, rows, false, false)
}

/// Exact row-by-row reference evaluator for `<= 16_384`-row fixtures (`definite == possible`).
fn eval_expr_row_oracle(expr: &FilterExpr, rows: &[OracleRow]) -> RoaringBitmap {
    let (def, poss) = eval_expr_row_oracle_bounds(expr, rows);
    assert_eq!(
        def, poss,
        "eval_expr_row_oracle expected exact bounds on <= 16_384 fixture"
    );
    def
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
        FilterSortOrder::ChargeAsc => {
            oracle_unified_charge_x10(a).cmp(&oracle_unified_charge_x10(b))
        }
        FilterSortOrder::ChargeDesc => {
            oracle_unified_charge_x10(b).cmp(&oracle_unified_charge_x10(a))
        }
        FilterSortOrder::AliphaticIndexAsc => a.ai_q.cmp(&b.ai_q),
        FilterSortOrder::AliphaticIndexDesc => b.ai_q.cmp(&a.ai_q),
        FilterSortOrder::SeqEntropyAsc => a.entropy_q.cmp(&b.entropy_q),
        FilterSortOrder::SeqEntropyDesc => b.entropy_q.cmp(&a.entropy_q),
        FilterSortOrder::CysCountAsc => oracle_unified_cys(a).cmp(&oracle_unified_cys(b)),
        FilterSortOrder::CysCountDesc => oracle_unified_cys(b).cmp(&oracle_unified_cys(a)),
        FilterSortOrder::LongestIdrAsc => a.exact_longest_idr.cmp(&b.exact_longest_idr),
        FilterSortOrder::LongestIdrDesc => b.exact_longest_idr.cmp(&a.exact_longest_idr),
        FilterSortOrder::TmHelicesAsc => ad.biophysics.tm_helices.cmp(&bd.biophysics.tm_helices),
        FilterSortOrder::TmHelicesDesc => bd.biophysics.tm_helices.cmp(&ad.biophysics.tm_helices),
        FilterSortOrder::CoiledCoilsAsc => oracle_unified_cc(a).cmp(&oracle_unified_cc(b)),
        FilterSortOrder::CoiledCoilsDesc => oracle_unified_cc(b).cmp(&oracle_unified_cc(a)),
        FilterSortOrder::MwAsc => a.mw_deca_da.cmp(&b.mw_deca_da),
        FilterSortOrder::MwDesc => b.mw_deca_da.cmp(&a.mw_deca_da),
        other => unreachable!("unsupported sort order in Wave 1 oracle: {other:?}"),
    };
    primary.then_with(|| ad.seq_id.cmp(&bd.seq_id))
}

fn oracle_unified_cys(row: &OracleRow) -> u16 {
    if row.cys_q == u8::MAX {
        row.dto.biophysics.cys_count
    } else {
        u16::from(row.cys_q)
    }
}

fn oracle_unified_cc(row: &OracleRow) -> u8 {
    if row.cc_q >= 7 {
        row.dto.biophysics.coiled_coils
    } else {
        row.cc_q
    }
}

fn oracle_unified_charge_x10(row: &OracleRow) -> i32 {
    if row.charge_q <= 1 || row.charge_q == u8::MAX {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped net charge * 10 fits in i32"
        )]
        let q = (row.dto.biophysics.net_charge_ph74 * 10.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i32;
        q
    } else {
        (i32::from(row.charge_q) - 128) * 5
    }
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
        FilterSortOrder::LongestIdrAsc => a.exact_longest_idr.cmp(&b.exact_longest_idr),
        FilterSortOrder::LongestIdrDesc => b.exact_longest_idr.cmp(&a.exact_longest_idr),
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
        Just((BiophysicsMetric::ProCount, 0.0_f32, 20.0_f32)),
        Just((BiophysicsMetric::TrpTyrCount, 0.0_f32, 20.0_f32)),
        Just((BiophysicsMetric::CysPct, 0.0_f32, 100.0_f32)),
        Just((BiophysicsMetric::ProPct, 0.0_f32, 100.0_f32)),
        Just((BiophysicsMetric::AromaticPct, 0.0_f32, 100.0_f32)),
        Just((BiophysicsMetric::AliphaticIndex, 0.0_f32, 200.0_f32)),
        Just((BiophysicsMetric::ShannonEntropyBits, 0.0_f32, 4.3_f32)),
        Just((BiophysicsMetric::MolecularWeightDa, 500.0_f32, 6000.0_f32)),
        Just((BiophysicsMetric::Uv280Extinction, 0.0_f32, 8.0_f32)),
        Just((BiophysicsMetric::FractionChargedResidues, 0.0_f32, 1.0_f32)),
        Just((BiophysicsMetric::MaxHydropathyWindow19, -4.5_f32, 4.5_f32)),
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
        1 => any::<bool>().prop_map(FieldPredicate::HasIntactNTerm),
        1 => any::<bool>().prop_map(FieldPredicate::HasIntactCTerm),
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
        1 => any::<bool>().prop_map(FieldPredicate::HasIntactNTerm),
        1 => any::<bool>().prop_map(FieldPredicate::HasIntactCTerm),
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

    let (definite_bm, possible_bm) = eval_expr_row_oracle_bounds(expr, &fixture.rows);
    if definite_bm == possible_bm {
        prop_assert_eq!(
            &actual.bitmap,
            &definite_bm,
            "bitmap mismatch for expr={:?}",
            expr
        );
    } else {
        prop_assert!(
            definite_bm.is_subset(&actual.bitmap) && actual.bitmap.is_subset(&possible_bm),
            "sound-sandwich violation for expr={:?}: |def|={}, |actual|={}, |poss|={}",
            expr,
            definite_bm.len(),
            actual.bitmap.len(),
            possible_bm.len()
        );
    }

    let actual_page = actual
        .summary
        .records
        .iter()
        .map(|r| r.seq_id)
        .collect::<Vec<_>>();
    let expected_page = sort_and_page_oracle(&actual.bitmap, &fixture.rows, page);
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

fn large_vault_or_coalescing_regression_exprs() -> [FilterExpr; 3] {
    let eq_neg1 = FieldPredicate::Biophysics1d {
        metric: BiophysicsMetric::NetChargePh74,
        pred: NumericPredicate::Between {
            min: -1.0,
            max: -1.0,
            polarity: PredicatePolarity::Positive,
        },
    };
    let gt_neg1 = FieldPredicate::Biophysics1d {
        metric: BiophysicsMetric::NetChargePh74,
        pred: NumericPredicate::Compare {
            op: CompOp::Gt,
            val: -1.0,
        },
    };
    let le_neg1 = FieldPredicate::Biophysics1d {
        metric: BiophysicsMetric::NetChargePh74,
        pred: NumericPredicate::Compare {
            op: CompOp::Le,
            val: -1.0,
        },
    };
    let eq_pos05 = FieldPredicate::Biophysics1d {
        metric: BiophysicsMetric::NetChargePh74,
        pred: NumericPredicate::Between {
            min: 0.5,
            max: 0.5,
            polarity: PredicatePolarity::Positive,
        },
    };
    let lt_pos05 = FieldPredicate::Biophysics1d {
        metric: BiophysicsMetric::NetChargePh74,
        pred: NumericPredicate::Compare {
            op: CompOp::Lt,
            val: 0.5,
        },
    };
    [
        FilterExpr::Or(vec![
            FilterExpr::Pred(eq_neg1.clone()),
            FilterExpr::Pred(gt_neg1),
        ]),
        FilterExpr::Or(vec![FilterExpr::Pred(eq_pos05), FilterExpr::Pred(lt_pos05)]),
        FilterExpr::Not(Box::new(FilterExpr::And(vec![
            FilterExpr::Not(Box::new(FilterExpr::Pred(eq_neg1))),
            FilterExpr::Pred(le_neg1),
        ]))),
    ]
}

#[test]
fn test_large_vault_or_coalescing_sound_sandwich_closure() {
    // Regression pin for `coalesce_f32_intervals`: a row with exact `net_charge_ph74 = -1.0099`
    // quantizing to bin `126` (`charge_q = -2`, bin center `-1.0`) must be excluded in exact
    // single-predicate mode, yet admitted into `possible` when `Between(-1.0, -1.0)` sits under
    // `Or` (or De Morgan `Not(And([Not(...), ...]))`) on a `> 16_384`-row vault.
    let exact_biophys = pvault_core::biophysics::BiophysicsSummaryDto {
        net_charge_ph74: -1.0099,
        ..pvault_core::biophysics::BiophysicsSummaryDto::default()
    };
    let raw_biophys = RawSeqBiophys {
        charge_q: -2,
        ..RawSeqBiophys::default()
    };
    let eq_neg1 = NumericPredicate::Between {
        min: -1.0,
        max: -1.0,
        polarity: PredicatePolarity::Positive,
    };
    let gt_neg1 = NumericPredicate::Compare {
        op: CompOp::Gt,
        val: -1.0,
    };
    let mk_ctx = |precision_mode| BiophysEvalRowCtx {
        exact_biophys: &exact_biophys,
        exact_longest_idr: 0,
        raw_biophys: &raw_biophys,
        seq_len: 32,
        mean_mass_q: 110,
        mw_deca_da: 350,
        charge_q: 126,
        a280_q: 50,
        has_pvovf1: true,
        precision_mode,
    };

    // Standalone narrow predicate stays strictly exact even on > 16_384 vaults
    assert_eq!(
        eval_biophys_1d_bounds(
            BiophysicsMetric::NetChargePh74,
            &eq_neg1,
            &mk_ctx(FloatPrecisionMode::LargeVaultSandwich {
                in_effective_or: false
            })
        ),
        (false, false)
    );
    // Inside effective Or, cell-interval closure admits bin 126 into `possible` so coalescing
    // `Between(-1.0, -1.0) OR Gt(-1.0) -> Ge(-1.0)` preserves `def ⊆ actual ⊆ poss`.
    let (d1, p1) = eval_biophys_1d_bounds(
        BiophysicsMetric::NetChargePh74,
        &eq_neg1,
        &mk_ctx(FloatPrecisionMode::LargeVaultSandwich {
            in_effective_or: true,
        }),
    );
    let (d2, p2) = eval_biophys_1d_bounds(
        BiophysicsMetric::NetChargePh74,
        &gt_neg1,
        &mk_ctx(FloatPrecisionMode::LargeVaultSandwich {
            in_effective_or: true,
        }),
    );
    assert!(!(d1 || d2));
    assert!(p1 || p2);
    // On `<= 16_384` fixtures, all 3 coalesced expressions stay exact on `ORACLE_FIXTURE`
    for expr in large_vault_or_coalescing_regression_exprs() {
        verify_dsl_oracle_case(&ORACLE_FIXTURE, &expr, FilterPageRequest::default())
            .expect("coalesced Or expressions must pass exact oracle on <= 16_384 fixture");
    }
}

fn run_large_dsl_stress_shard(shard_idx: u32) {
    const BATCH_CASES: u32 = 32;

    let fixture = &*LARGE_ORACLE_FIXTURE;
    if shard_idx == 0 {
        for expr in large_vault_or_coalescing_regression_exprs() {
            verify_dsl_oracle_case(fixture, &expr, FilterPageRequest::default())
                .expect("coalesced Or regression must satisfy LARGE_ORACLE_FIXTURE sound sandwich");
        }
    }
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

// ============================================================================
// Stage A2 Deep Termini, Topology, Anchored Motif & .p3d Fast-Path Oracle
// ============================================================================

#[derive(Clone, Debug)]
struct TerminiOracleRow {
    seq_id: u32,
    cluster_id: u32,
    cluster_first_seq_id: u32,
    cluster_member_count: u32,
    is_centroid: bool,
    tax_id: Option<u32>,
    seq_len: u16,
    pct_id: u8,
    cov: u8,
    has_3d: bool,
    termini: pvault_core::types::SequenceTermini,
    residues: Vec<pvault_core::types::Residue>,
    raw_biophys: RawSeqBiophys,
    mean_mass_q: u8,
    mw_deca_da: u16,
    charge_q: u8,
    a280_q: u8,
    has_pvovf1: bool,
    exact_longest_idr: u16,
    exact_biophys: pvault_core::biophysics::BiophysicsSummaryDto,
}

struct TerminiOracleFixture {
    _tmp: TempDir,
    entity_kind: pvault_core::types::VaultEntityKind,
    service: VaultService<LocalMmapStorage>,
    rows: Vec<TerminiOracleRow>,
    universe_bm: RoaringBitmap,
    has_3d_bm: RoaringBitmap,
    centroid_bm: RoaringBitmap,
}

fn parse_aa(s: &str) -> Vec<pvault_core::types::Residue> {
    s.bytes()
        .filter_map(pvault_core::types::Residue::from_ascii)
        .collect()
}

fn add_synthetic_p3d_chain(
    writer: &mut pvault_storage::p3d::StructureVaultWriter,
    accession: &str,
    secondary: Option<&str>,
    description: &str,
    residues: &[pvault_core::types::Residue],
    span_start_0based: u16,
    source: pvault_core::types::StructureSource,
) -> anyhow::Result<()> {
    let angles: Vec<(f32, f32, f32)> = (0..residues.len())
        .map(|i| {
            (
                -60.0 * std::f32::consts::PI / 180.0 + (i as f32) * 0.001,
                -45.0 * std::f32::consts::PI / 180.0,
                std::f32::consts::PI,
            )
        })
        .collect();
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(residues, &angles);
    let frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(residues, &atoms, None)?;
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&frame0.reconstruct_full(residues)?);
    let span = pvault_core::types::CanonicalSpan0::from_raw(
        span_start_0based,
        u16::try_from(residues.len())?,
    )
    .ok_or_else(|| anyhow::anyhow!("invalid CanonicalSpan0"))?;
    writer.add_chain(pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary.map(str::to_owned),
        description: description.to_owned(),
        tax_id: TaxId::new(9606),
        residues: residues.to_vec(),
        span,
        resolution: pvault_core::types::ExperimentalResolution::from_hundredths(180),
        source,
        col0_quality_q: if source.is_experimental() { 36 } else { 92 },
        col1_worst_quality_q: if source.is_experimental() { 44 } else { 84 },
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

fn build_ingest_cluster(
    family_ac: &str,
    centroid_spec: (&str, u32, pvault_core::types::SequenceTermini, &str),
    members_spec: &[(
        &str,
        u32,
        pvault_core::types::SequenceTermini,
        &str,
        &str,
        &str,
    )],
) -> pvault_storage::writer::IngestCluster {
    use std::fmt::Write as _;
    let c_len = centroid_spec.3.len();
    let mut a3m = String::new();
    let _ = writeln!(
        a3m,
        ">{} TaxID={}\n{}",
        centroid_spec.0, centroid_spec.1, centroid_spec.3
    );
    for &(acc, tax, _term, n_pre_str, core_str, c_suf_str) in members_spec {
        let mut padded_core = String::with_capacity(c_len);
        for idx in 0..c_len {
            let ch = core_str
                .as_bytes()
                .get(idx)
                .map_or('-', |&b| char::from(b.to_ascii_uppercase()));
            padded_core.push(ch);
        }
        let _ = writeln!(
            a3m,
            ">{acc} TaxID={tax}\n{}{padded_core}{}",
            n_pre_str.to_ascii_lowercase(),
            c_suf_str.to_ascii_lowercase()
        );
    }
    let mut cl = pvault_ingest::a3m_ingest::build_cluster_from_a3m_bytes(a3m.as_bytes(), family_ac)
        .expect("parse synthetic a3m")
        .expect("non-empty synthetic cluster");
    cl.members[0].termini = centroid_spec.2;
    for (idx, &(_acc, _tax, term, _, _, _)) in members_spec.iter().enumerate() {
        cl.members[1 + idx].termini = term;
    }
    cl
}

fn build_termini_oracle_pvault(
    dir: &std::path::Path,
    entity_kind: pvault_core::types::VaultEntityKind,
) -> Arc<pvault_storage::reader::VaultReader<LocalMmapStorage>> {
    use pvault_core::types::{SequenceTermini, TopologyMode};
    let pv_path = dir.join("termini_oracle.pvault");
    let sp_mature_c = "MKTIIALSYIFCLVFADYKDDDDKGGGGACDEFGHIKLMNPQRSTVWKDEL";
    let tm_idr_c = "MAGSGGGGGGGGGGGGGGGGGGGGSSSSIVLFVMAILLVVMFWAIILLVVMFKDEL";
    let cc_c = "MKTGLEEEKKKLEEEKKKLEEEKKKLEEEKKKACDEFGHIKDEL";
    let short_c = "MKTACDEFGHIKLMNPQRSKDEL";
    let is_slice = entity_kind == pvault_core::types::VaultEntityKind::DomainSlice;
    let c0_term = if is_slice {
        SequenceTermini::NONE
    } else {
        SequenceTermini::BOTH_INTACT
    };
    let clusters = vec![
        build_ingest_cluster(
            "PF90001.1",
            (
                if is_slice { "P80001/17-67" } else { "P80001" },
                9606,
                c0_term,
                sp_mature_c,
            ),
            &[
                (
                    if is_slice { "P80002/1-51" } else { "P80002" },
                    9606,
                    SequenceTermini::INTACT_N,
                    "",
                    sp_mature_c,
                    "",
                ),
                (
                    if is_slice { "P80003/10-67" } else { "P80003" },
                    10090,
                    SequenceTermini::BOTH_INTACT,
                    "MKTGGS",
                    &sp_mature_c[3..],
                    "GAAKDEL",
                ),
                (
                    "P80004/15-65",
                    562,
                    SequenceTermini::NONE,
                    "MKT",
                    &sp_mature_c[3..],
                    "KDEL",
                ),
            ],
        ),
        build_ingest_cluster(
            "PF90002.1",
            ("P80010/1-56", 9606, SequenceTermini::INTACT_C, tm_idr_c),
            &[
                (
                    "P80011",
                    7955,
                    SequenceTermini::BOTH_INTACT,
                    "",
                    tm_idr_c,
                    "",
                ),
                ("P80012/5-60", 3702, SequenceTermini::NONE, "", tm_idr_c, ""),
            ],
        ),
        build_ingest_cluster(
            "PF90003.1",
            ("P80020", 9606, SequenceTermini::BOTH_INTACT, cc_c),
            &[],
        ),
        build_ingest_cluster(
            "PF90004.1",
            ("P80030/8-30", 562, SequenceTermini::NONE, short_c),
            &[],
        ),
    ];

    let mut writer = pvault_storage::writer::VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(entity_kind);
    for cl in clusters {
        writer.add_cluster(cl).expect("add cluster");
    }
    writer.finish(&pv_path).expect("finish pvault");
    Arc::new(
        pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&pv_path).expect("open storage"),
        )
        .expect("open reader"),
    )
}

fn build_termini_oracle_p3d(
    dir: &std::path::Path,
    is_slice: bool,
    reader: &pvault_storage::reader::VaultReader<LocalMmapStorage>,
) -> Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    use pvault_core::types::StructureSource;
    let p3d_path = dir.join("termini_oracle.p3d");
    let sp_mature_c = "MKTIIALSYIFCLVFADYKDDDDKGGGGACDEFGHIKLMNPQRSTVWKDEL";
    let short_c = "MKTACDEFGHIKLMNPQRSKDEL";

    let mut p3d_writer = pvault_storage::p3d::StructureVaultWriter::new();
    let p80001_chain = if is_slice {
        format!("AAAAAAAAAAAAAAAA{sp_mature_c}GGGGGGGG")
    } else {
        sp_mature_c.to_owned()
    };
    add_synthetic_p3d_chain(
        &mut p3d_writer,
        "AF-P80001-F1",
        Some("P80001"),
        "P80001 chain",
        &parse_aa(&p80001_chain),
        0,
        StructureSource::AfdbSwissProt,
    )
    .expect("add p80001 p3d");
    let p80003_res = reader
        .decode_sequence(SeqId::new(2).expect("sid 2"))
        .expect("decode p80003");
    let p80003_pre = if is_slice {
        let mut v = parse_aa("AAAAAAAAA");
        v.extend_from_slice(&p80003_res);
        v
    } else {
        p80003_res
    };
    add_synthetic_p3d_chain(
        &mut p3d_writer,
        "AF-P80003-F1",
        Some("P80003"),
        "Member P80003",
        &p80003_pre,
        0,
        StructureSource::AfdbSwissProt,
    )
    .expect("add p80003 p3d");
    let p80011_res = reader
        .decode_sequence(SeqId::new(5).expect("sid 5"))
        .expect("decode p80011");
    add_synthetic_p3d_chain(
        &mut p3d_writer,
        "AF-P80011-F1",
        Some("P80011"),
        "Member P80011",
        &p80011_res,
        0,
        StructureSource::AfdbSwissProt,
    )
    .expect("add p80011 p3d");
    let p80030_pre = format!("GGGGGGG{short_c}GGGG");
    add_synthetic_p3d_chain(
        &mut p3d_writer,
        "9TST_A",
        Some("P80030"),
        "Crystal sub-chain (Fragment)",
        &parse_aa(&p80030_pre),
        0,
        StructureSource::AfdbSwissProt,
    )
    .expect("add p80030 p3d");
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"),
        )
        .expect("open p3d reader"),
    )
}

impl TerminiOracleFixture {
    fn build(entity_kind: pvault_core::types::VaultEntityKind) -> Self {
        let tmp = TempDir::new().expect("tempdir");
        let is_slice = entity_kind == pvault_core::types::VaultEntityKind::DomainSlice;
        let reader = build_termini_oracle_pvault(tmp.path(), entity_kind);
        let p3d_reader = build_termini_oracle_p3d(tmp.path(), is_slice, &reader);
        let service = VaultService::new(Arc::clone(&reader)).with_structure_vault(p3d_reader);
        service
            .rebuild_and_save_p3d_join_sidecar()
            .expect("save p3djoin");

        let num_seqs = u16::try_from(reader.metadata().num_seqs()).expect("num_seqs u16");
        let all_report = service
            .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest {
                    offset: 0,
                    limit: num_seqs,
                    projection: FilterRecordProjection {
                        biophysics: FilterBiophysicsMode::ExactResidueDecode,
                        ..FilterRecordProjection::FULL
                    },
                    ..FilterPageRequest::default()
                },
            ))
            .expect("extract exact rows");

        let view = reader.index_view();
        let soa = view.soa_biophys().expect("SoaBiophysView");
        let mut universe_bm = RoaringBitmap::new();
        let mut has_3d_bm = RoaringBitmap::new();
        let mut centroid_bm = RoaringBitmap::new();
        let mut rows = Vec::with_capacity(usize::from(num_seqs));

        for dto in all_report.summary.records {
            let sid = SeqId::new(dto.seq_id).expect("valid sid");
            let cid = ClusterId::new(dto.cluster_id).expect("valid cid");
            let meta = reader.cluster_meta(cid).expect("cluster meta");
            let residues = reader.decode_sequence(sid).expect("decode residues");
            let termini = reader.seq_termini_at(sid);
            assert_eq!(dto.has_intact_n_term(), termini.has_intact_n_term());
            assert_eq!(dto.has_intact_c_term(), termini.has_intact_c_term());
            let exact_biophys = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(
                pvault_core::types::PolypeptideSlice::with_termini(&residues, termini),
            );
            // INV-BIOPHYS-FULL-CHAIN-1: ExactResidueDecode page biophysics must match independent oracle 1:1
            assert_eq!(
                dto.biophysics, exact_biophys,
                "ExactResidueDecode biophysics mismatch at seq_id={} (entity_kind={:?})",
                dto.seq_id, entity_kind
            );
            let idx = dto.seq_id as usize;
            let mean_mass_q = soa
                .cluster_mean_res_mass_q()
                .get(dto.cluster_id as usize)
                .copied()
                .unwrap_or_else(|| soa.singleton_mean_res_mass_q(idx));
            universe_bm.insert(dto.seq_id);
            if dto.has_3d {
                has_3d_bm.insert(dto.seq_id);
            }
            if dto.is_centroid {
                centroid_bm.insert(dto.seq_id);
            }
            let exact_longest_idr = pvault_core::biophysics::longest_idr_seg20(
                pvault_core::types::PolypeptideSlice::with_termini(&residues, termini),
            );
            rows.push(TerminiOracleRow {
                seq_id: dto.seq_id,
                cluster_id: dto.cluster_id,
                cluster_first_seq_id: meta.first_seq_id,
                cluster_member_count: meta.member_count,
                is_centroid: dto.is_centroid,
                tax_id: dto.tax_id,
                seq_len: dto.seq_len,
                pct_id: dto.pct_id_to_centroid,
                cov: dto.cov_to_centroid,
                has_3d: dto.has_3d,
                termini,
                residues,
                raw_biophys: soa.raw_seq_biophys(idx),
                mean_mass_q,
                mw_deca_da: member_mw_deca_da(dto.seq_len, mean_mass_q),
                charge_q: soa.column(BiophysicsColumnId::NetChargePh74)[idx],
                a280_q: soa.column(BiophysicsColumnId::Uv280Extinction)[idx],
                has_pvovf1: soa.overflow().is_some(),
                exact_longest_idr,
                exact_biophys,
            });
        }

        Self {
            _tmp: tmp,
            entity_kind,
            service,
            rows,
            universe_bm,
            has_3d_bm,
            centroid_bm,
        }
    }
}

fn eval_termini_pred_row(pred: &FieldPredicate, row: &TerminiOracleRow) -> bool {
    match pred {
        FieldPredicate::TaxId(p) => {
            let (pos_p, is_neg) = p.split_negation();
            let pos = row
                .tax_id
                .and_then(TaxId::new)
                .is_some_and(|t| pos_p.matches_ord(t));
            if is_neg { !pos } else { pos }
        }
        FieldPredicate::ClusterId(p) => {
            ClusterId::new(row.cluster_id).is_some_and(|c| p.matches_ord(c))
        }
        FieldPredicate::SeqId(p) => SeqId::new(row.seq_id).is_some_and(|s| p.matches_ord(s)),
        FieldPredicate::SeqLen(p) => p.matches_ord(row.seq_len),
        FieldPredicate::PctId(p) => p.matches_ord(Percentage::clamped(row.pct_id)),
        FieldPredicate::Cov(p) => p.matches_ord(Percentage::clamped(row.cov)),
        FieldPredicate::IsCentroid(want) => row.is_centroid == *want,
        FieldPredicate::Has3d(cf) => cf.matches(row.has_3d),
        FieldPredicate::HasIntactNTerm(want) => row.termini.has_intact_n_term() == *want,
        FieldPredicate::HasIntactCTerm(want) => row.termini.has_intact_c_term() == *want,
        FieldPredicate::HasSignalPeptide(want) => row.exact_biophys.has_signal_peptide == *want,
        FieldPredicate::TmHelices(np) => np.matches_ord(row.exact_biophys.tm_helices),
        FieldPredicate::CoiledCoils(np) => np.matches_ord(row.exact_biophys.coiled_coils),
        FieldPredicate::LongestIdr(np) => np.matches_ord(row.exact_longest_idr),
        FieldPredicate::Biophysics1d { metric, pred } => eval_biophys_1d_noncircular(
            *metric,
            pred,
            &BiophysEvalRowCtx {
                exact_biophys: &row.exact_biophys,
                exact_longest_idr: row.exact_longest_idr,
                raw_biophys: &row.raw_biophys,
                seq_len: row.seq_len,
                mean_mass_q: row.mean_mass_q,
                mw_deca_da: row.mw_deca_da,
                charge_q: row.charge_q,
                a280_q: row.a280_q,
                has_pvovf1: row.has_pvovf1,
                precision_mode: FloatPrecisionMode::Exact,
            },
        ),
        FieldPredicate::TerminalBiophysics(tp) => {
            tp.matches_residues_with_termini(&row.residues, row.termini)
        }
        FieldPredicate::PrositeMotif {
            pattern, polarity, ..
        } => {
            let raw = pattern.is_match(pvault_core::types::PolypeptideSlice::with_termini(
                &row.residues,
                row.termini,
            ));
            match polarity {
                PredicatePolarity::Positive => raw,
                PredicatePolarity::Negated => !raw,
            }
        }
        other => unreachable!("unsupported predicate in termini oracle: {other:?}"),
    }
}

fn eval_termini_expr_oracle(expr: &FilterExpr, rows: &[TerminiOracleRow]) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    match expr {
        FilterExpr::All => {
            for r in rows {
                out.insert(r.seq_id);
            }
        }
        FilterExpr::Empty => {}
        FilterExpr::Pred(p) => {
            for r in rows {
                if eval_termini_pred_row(p, r) {
                    out.insert(r.seq_id);
                }
            }
        }
        FilterExpr::Not(inner) => {
            let inner_bm = eval_termini_expr_oracle(inner, rows);
            for r in rows {
                if !inner_bm.contains(r.seq_id) {
                    out.insert(r.seq_id);
                }
            }
        }
        FilterExpr::ClustersOf(inner) => {
            let inner_bm = eval_termini_expr_oracle(inner, rows);
            for r in rows {
                if inner_bm.contains(r.seq_id) {
                    let end = r
                        .cluster_first_seq_id
                        .saturating_add(r.cluster_member_count);
                    out.insert_range(r.cluster_first_seq_id..end);
                }
            }
        }
        FilterExpr::And(children) => {
            let child_bms: Vec<_> = children
                .iter()
                .map(|c| eval_termini_expr_oracle(c, rows))
                .collect();
            for r in rows {
                if child_bms.iter().all(|bm| bm.contains(r.seq_id)) {
                    out.insert(r.seq_id);
                }
            }
        }
        FilterExpr::Or(children) => {
            let child_bms: Vec<_> = children
                .iter()
                .map(|c| eval_termini_expr_oracle(c, rows))
                .collect();
            for r in rows {
                if child_bms.iter().any(|bm| bm.contains(r.seq_id)) {
                    out.insert(r.seq_id);
                }
            }
        }
        other => unreachable!("unsupported expr node in termini oracle: {other:?}"),
    }
    out
}

fn arb_generated_prosite_motif_str() -> impl Strategy<Value = String> {
    let tok_strat = prop_oneof![
        Just("A"),
        Just("C"),
        Just("D"),
        Just("E"),
        Just("G"),
        Just("I"),
        Just("K"),
        Just("L"),
        Just("M"),
        Just("P"),
        Just("R"),
        Just("V"),
        Just("W"),
        Just("Y"),
        Just("[DE]"),
        Just("[KR]"),
        Just("[IVL]"),
        Just("[CP]"),
        Just("{P}"),
        Just("x"),
        Just("x(0,2)"),
        Just("x(1,2)"),
    ];
    let branch_strat = (
        proptest::sample::select(&["", "<"]),
        proptest::collection::vec(tok_strat, 2..=5),
        proptest::sample::select(&["", ">"]),
    )
        .prop_map(|(pre, mut toks, suf)| {
            if toks.iter().all(|&t| t == "x(0,2)") {
                toks[0] = "A";
            }
            format!("{pre}{}{suf}", toks.join("-"))
        });
    prop_oneof![
        3 => branch_strat.clone(),
        2 => proptest::collection::vec(branch_strat, 2..=6)
            .prop_map(|branches| branches.join("|")),
    ]
}

fn arb_termini_motif_pred() -> impl Strategy<Value = FieldPredicate> {
    let curated_pool = proptest::sample::select(&[
        "<M-K-T",
        "^M-K-T",
        "<M-A-G",
        "K-D-E-L>",
        "K-D-E-L$",
        "<M-K-T-x(10,55)-K-D-E-L>",
        "G-G-S",
        "D-Y-K-D",
        "L-E-E-E-K",
        "I-V-L-F",
        "(MKT|GGS|DYKD|LEEEK|IVLF)",
        "K-D-E-L|H-D-E-L|R-D-E-L|G-G-S|C-x(2)-C|P-P",
        "I(9)-x(0,1)-I(10)",
        "[IVLF](19)",
        "A(35)-I(19)",
        "<[DE](4)-x(0,30)-[DE](2)>",
        "<[KR](3)-x(0,30)-[KR](2)>",
        "^[IVL]{5}.{0,40}[IVL]{5}$",
    ])
    .prop_map(str::to_owned);
    let raw_strat = prop_oneof![
        3 => curated_pool,
        2 => arb_generated_prosite_motif_str(),
    ];
    (raw_strat, arb_polarity()).prop_map(|(raw, polarity)| FieldPredicate::PrositeMotif {
        pattern: Box::new(crate::prosite::PrositePattern::compile(&raw).expect("valid motif")),
        raw,
        polarity,
    })
}

fn arb_terminal_window_pred() -> impl Strategy<Value = FieldPredicate> {
    let term_strat = prop_oneof![
        Just(pvault_core::biophysics::TerminusKind::NTerm),
        Just(pvault_core::biophysics::TerminusKind::CTerm),
    ];
    let metric_strat = prop_oneof![
        Just((
            pvault_core::biophysics::TerminalMetricKind::Gravy,
            -3.5_f32,
            3.5_f32
        )),
        Just((
            pvault_core::biophysics::TerminalMetricKind::NetChargePh74,
            -8.0_f32,
            8.0_f32,
        )),
    ];
    let win_strat = proptest::sample::select(&[8u8, 12, 16, 20, 24]);
    (term_strat, metric_strat, win_strat, arb_range_comp_op()).prop_flat_map(
        |(terminus, (metric, lo, hi), window_len, op)| {
            arb_biased_finite_f32(lo, hi).prop_map(move |val| {
                FieldPredicate::TerminalBiophysics(crate::dsl::TerminalWindowPredicate {
                    terminus,
                    metric,
                    window_len,
                    bounds: NumericPredicate::Compare { op, val },
                })
            })
        },
    )
}

fn arb_termini_field_pred() -> impl Strategy<Value = FieldPredicate> {
    prop_oneof![
        3 => any::<bool>().prop_map(FieldPredicate::HasIntactNTerm),
        3 => any::<bool>().prop_map(FieldPredicate::HasIntactCTerm),
        2 => any::<bool>().prop_map(FieldPredicate::HasSignalPeptide),
        2 => (arb_comp_op(), 0u8..=3u8)
            .prop_map(|(op, val)| FieldPredicate::TmHelices(NumericPredicate::Compare { op, val })),
        2 => (arb_comp_op(), 0u8..=2u8).prop_map(|(op, val)| {
            FieldPredicate::CoiledCoils(NumericPredicate::Compare { op, val })
        }),
        2 => (arb_comp_op(), proptest::sample::select(&[0u16, 15, 20, 24, 35]))
            .prop_map(|(op, val)| FieldPredicate::LongestIdr(NumericPredicate::Compare { op, val })),
        4 => arb_termini_motif_pred(),
        3 => arb_terminal_window_pred(),
        3 => arb_biophys_pred(),
        2 => any::<bool>().prop_map(|b| FieldPredicate::Has3d(ConformationFilter::from_bool(b))),
        2 => any::<bool>().prop_map(FieldPredicate::IsCentroid),
        2 => arb_u16_pred(20, 65).prop_map(FieldPredicate::SeqLen),
        1 => arb_tax_pred().prop_map(FieldPredicate::TaxId),
    ]
}

fn arb_termini_filter_expr() -> impl Strategy<Value = FilterExpr> {
    let leaf = arb_termini_field_pred().prop_map(FilterExpr::Pred);
    leaf.prop_recursive(3, 18, 4, |inner| {
        prop_oneof![
            2 => inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            1 => inner.clone().prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
            3 => proptest::collection::vec(inner.clone(), 1..=4).prop_map(FilterExpr::And),
            3 => proptest::collection::vec(inner, 1..=4).prop_map(FilterExpr::Or),
        ]
    })
}

fn format_num_pred_dsl_with<T, F: Fn(&T) -> String>(
    field: &str,
    np: &NumericPredicate<T>,
    fmt_val: F,
) -> String {
    match np {
        NumericPredicate::Compare { op, val } => {
            let op_s = match op {
                CompOp::Eq => "=",
                CompOp::Ne => "!=",
                CompOp::Lt => "<",
                CompOp::Le => "<=",
                CompOp::Gt => ">",
                CompOp::Ge => ">=",
            };
            format!("{field} {op_s} {}", fmt_val(val))
        }
        NumericPredicate::Between { min, max, polarity } => {
            let prefix = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT "
            } else {
                ""
            };
            format!(
                "{field} {prefix}BETWEEN {} AND {}",
                fmt_val(min),
                fmt_val(max)
            )
        }
        NumericPredicate::InSet { values, polarity } => {
            let prefix = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT "
            } else {
                ""
            };
            let list = values.iter().map(fmt_val).collect::<Vec<_>>().join(", ");
            format!("{field} {prefix}IN ({list})")
        }
    }
}

fn format_num_pred_dsl<T: core::fmt::Display>(field: &str, np: &NumericPredicate<T>) -> String {
    format_num_pred_dsl_with(field, np, ToString::to_string)
}

fn format_termini_field_pred_dsl(pred: &FieldPredicate) -> String {
    match pred {
        FieldPredicate::HasIntactNTerm(b) => format!("has_intact_n_term = {b}"),
        FieldPredicate::HasIntactCTerm(b) => format!("has_intact_c_term = {b}"),
        FieldPredicate::HasSignalPeptide(b) => format!("has_signal_peptide = {b}"),
        FieldPredicate::TmHelices(np) => format_num_pred_dsl("tm_helices", np),
        FieldPredicate::CoiledCoils(np) => format_num_pred_dsl("coiled_coils", np),
        FieldPredicate::LongestIdr(np) => format_num_pred_dsl("longest_idr", np),
        FieldPredicate::PrositeMotif { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("motif {op} '{raw}'")
        }
        FieldPredicate::TerminalBiophysics(tp) => {
            let name = match (tp.terminus, tp.metric) {
                (
                    pvault_core::biophysics::TerminusKind::NTerm,
                    pvault_core::biophysics::TerminalMetricKind::Gravy,
                ) => "n_term_gravy",
                (
                    pvault_core::biophysics::TerminusKind::CTerm,
                    pvault_core::biophysics::TerminalMetricKind::Gravy,
                ) => "c_term_gravy",
                (
                    pvault_core::biophysics::TerminusKind::NTerm,
                    pvault_core::biophysics::TerminalMetricKind::NetChargePh74,
                ) => "n_term_charge",
                (
                    pvault_core::biophysics::TerminusKind::CTerm,
                    pvault_core::biophysics::TerminalMetricKind::NetChargePh74,
                ) => "c_term_charge",
            };
            format_num_pred_dsl(&format!("{name}({})", tp.window_len), &tp.bounds)
        }
        FieldPredicate::Biophysics1d { metric, pred } => {
            let field = match metric {
                BiophysicsMetric::IsoelectricPoint => "pi",
                BiophysicsMetric::Gravy => "gravy",
                BiophysicsMetric::NetChargePh74 => "charge",
                BiophysicsMetric::CysCount => "cys",
                BiophysicsMetric::CysPct => "cys_pct",
                BiophysicsMetric::AromaticPct => "aromatic_pct",
                BiophysicsMetric::TrpTyrCount => "trp_tyr",
                BiophysicsMetric::ShannonEntropyBits => "seq_entropy",
                BiophysicsMetric::MolecularWeightDa => "mw",
                BiophysicsMetric::AliphaticIndex => "aliphatic_index",
                BiophysicsMetric::ProCount => "pro",
                BiophysicsMetric::ProPct => "pro_pct",
                BiophysicsMetric::Uv280Extinction => "a280",
                BiophysicsMetric::FractionChargedResidues => "fcr",
                BiophysicsMetric::MaxHydropathyWindow19 => "max_hydro_19",
                BiophysicsMetric::Topology => "tm_helices",
                BiophysicsMetric::LongestIdr => "longest_idr",
            };
            format_num_pred_dsl(field, pred)
        }
        FieldPredicate::Has3d(cf) => {
            let want = matches!(cf, ConformationFilter::With3dEnsemble);
            format!("has_3d = {want}")
        }
        FieldPredicate::IsCentroid(b) => format!("is_centroid = {b}"),
        FieldPredicate::SeqLen(np) => format_num_pred_dsl("len", np),
        FieldPredicate::TaxId(np) => {
            format_num_pred_dsl_with("tax_id", np, |t| t.get().to_string())
        }
        other => unreachable!("unsupported predicate in termini DSL formatter: {other:?}"),
    }
}

fn format_termini_expr_dsl(expr: &FilterExpr) -> String {
    match expr {
        FilterExpr::Pred(p) => format_termini_field_pred_dsl(p),
        FilterExpr::Not(inner) => format!("NOT ({})", format_termini_expr_dsl(inner)),
        FilterExpr::ClustersOf(inner) => {
            format!("clusters_of({})", format_termini_expr_dsl(inner))
        }
        FilterExpr::And(children) => children
            .iter()
            .map(|c| format!("({})", format_termini_expr_dsl(c)))
            .collect::<Vec<_>>()
            .join(" AND "),
        FilterExpr::Or(children) => children
            .iter()
            .map(|c| format!("({})", format_termini_expr_dsl(c)))
            .collect::<Vec<_>>()
            .join(" OR "),
        other => unreachable!("unsupported expr node in termini DSL formatter: {other:?}"),
    }
}

static TERMINI_ORACLE_FIXTURES: std::sync::LazyLock<[TerminiOracleFixture; 2]> =
    std::sync::LazyLock::new(|| {
        [
            TerminiOracleFixture::build(pvault_core::types::VaultEntityKind::FullLengthProtein),
            TerminiOracleFixture::build(pvault_core::types::VaultEntityKind::DomainSlice),
        ]
    });

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn proptest_oracle_termini_boolean_algebra_and_p3d_monotonicity(
        fx_idx in 0usize..2usize,
        expr in arb_termini_filter_expr(),
    ) {
        let fx = &TERMINI_ORACLE_FIXTURES[fx_idx];
        let expected = eval_termini_expr_oracle(&expr, &fx.rows);

        let actual = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(expr.clone()))
            .expect("filter_metadata succeeds");
        prop_assert_eq!(
            &actual,
            &expected,
            "oracle mismatch on entity_kind={:?} for expr={:?}",
            fx.entity_kind,
            expr
        );

        // 1. De Morgan / Excluded Middle: A OR NOT A == U and A AND NOT A == empty
        let neg_expr = FilterExpr::Not(Box::new(expr.clone()));
        let neg_actual = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(neg_expr.clone()))
            .expect("negated filter succeeds");
        prop_assert_eq!(
            &(&actual & &neg_actual),
            &RoaringBitmap::new(),
            "A AND NOT A must be empty for expr={:?}",
            expr
        );
        let union_expr = FilterExpr::Or(vec![expr.clone(), neg_expr]);
        let union_actual = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(union_expr))
            .expect("union filter succeeds");
        prop_assert_eq!(
            &union_actual,
            &fx.universe_bm,
            "A OR NOT A must equal full universe on entity_kind={:?} for expr={:?}",
            fx.entity_kind,
            expr
        );

        // 2. Subset Monotonicity across .p3d fast paths: WHERE (expr) AND has_3d = true <= WHERE (expr)
        let p3d_conj = FilterExpr::And(vec![
            expr.clone(),
            FilterExpr::Pred(FieldPredicate::Has3d(
                ConformationFilter::With3dEnsemble,
            )),
        ]);
        let p3d_actual = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(p3d_conj))
            .expect("has_3d conjunction succeeds");
        let expected_p3d = &expected & &fx.has_3d_bm;
        prop_assert!(p3d_actual.is_subset(&actual));
        prop_assert_eq!(
            &p3d_actual,
            &expected_p3d,
            "has_3d monotonicity mismatch on entity_kind={:?} for expr={:?}",
            fx.entity_kind,
            expr
        );

        // 3. Subset Monotonicity across Stage-1 centroid fast paths: WHERE (expr) AND is_centroid = true <= WHERE (expr)
        let cent_conj = FilterExpr::And(vec![
            expr.clone(),
            FilterExpr::Pred(FieldPredicate::IsCentroid(true)),
        ]);
        let cent_actual = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(cent_conj))
            .expect("is_centroid conjunction succeeds");
        let expected_cent = &expected & &fx.centroid_bm;
        prop_assert!(cent_actual.is_subset(&actual));
        prop_assert_eq!(
            &cent_actual,
            &expected_cent,
            "is_centroid monotonicity mismatch on entity_kind={:?} for expr={:?}",
            fx.entity_kind,
            expr
        );

        // 4. Canonical WHERE formatter -> parser round-trip parity & EXPLAIN non-panic
        let _explain = fx
            .service
            .explain_filter_metadata(&MetadataFilterSpec::new(expr.clone()), None, None);
        let formatted = format_termini_expr_dsl(&expr);
        let reparsed = FilterExpr::parse(&formatted).expect("formatted WHERE must reparse");
        let reparsed_bm = fx
            .service
            .filter_metadata(&MetadataFilterSpec::new(reparsed))
            .expect("reparsed WHERE must evaluate");
        prop_assert_eq!(
            &reparsed_bm,
            &expected,
            "format -> parse roundtrip mismatch for formatted='{}'",
            formatted
        );
    }
}

// ============================================================================
// Pillar 1: Non-Circular Biological-Extremes Oracle (PVOVF1 + Legacy Pre-PVOVF1)
// ============================================================================

struct BiologicalExtremesOracle {
    _tmp: TempDir,
    pvovf1_svc: VaultService<LocalMmapStorage>,
    pvovf1_rows: Vec<OracleRow>,
    legacy_svc: VaultService<LocalMmapStorage>,
    legacy_rows: Vec<OracleRow>,
}

impl BiologicalExtremesOracle {
    fn build() -> Self {
        let tmp = TempDir::new().expect("tempdir for biological extremes oracle");
        let corpus =
            pvault_test_utils::extremes_fixture::build_biological_extremes_corpus(tmp.path())
                .expect("build biological extremes corpus");
        let pvovf1_rows = extract_oracle_rows(&corpus.pvovf1_reader);
        let legacy_rows = extract_oracle_rows(&corpus.legacy_reader);
        Self {
            _tmp: tmp,
            pvovf1_svc: VaultService::new(corpus.pvovf1_reader),
            pvovf1_rows,
            legacy_svc: VaultService::new(corpus.legacy_reader),
            legacy_rows,
        }
    }
}

static BIOLOGICAL_EXTREMES_ORACLE: std::sync::LazyLock<BiologicalExtremesOracle> =
    std::sync::LazyLock::new(BiologicalExtremesOracle::build);

fn arb_extremes_biophys_pred() -> impl Strategy<Value = FieldPredicate> {
    let metric_and_range = prop_oneof![
        Just((
            BiophysicsMetric::MolecularWeightDa,
            500.0_f32,
            1_600_000.0_f32
        )),
        Just((BiophysicsMetric::CysCount, 0.0_f32, 420.0_f32)),
        Just((BiophysicsMetric::ProCount, 0.0_f32, 420.0_f32)),
        Just((BiophysicsMetric::TrpTyrCount, 0.0_f32, 420.0_f32)),
        Just((BiophysicsMetric::NetChargePh74, -180.0_f32, 180.0_f32)),
        Just((BiophysicsMetric::Uv280Extinction, 0.0_f32, 14.0_f32)),
        Just((BiophysicsMetric::ProPct, 0.0_f32, 40.0_f32)),
        Just((BiophysicsMetric::CysPct, 0.0_f32, 30.0_f32)),
        Just((BiophysicsMetric::Gravy, -4.5_f32, 4.5_f32)),
        Just((BiophysicsMetric::IsoelectricPoint, 2.5_f32, 13.0_f32)),
        Just((BiophysicsMetric::MaxHydropathyWindow19, -2.0_f32, 4.5_f32)),
        Just((BiophysicsMetric::AliphaticIndex, 0.0_f32, 200.0_f32)),
        Just((BiophysicsMetric::ShannonEntropyBits, 0.0_f32, 4.35_f32)),
        Just((BiophysicsMetric::FractionChargedResidues, 0.0_f32, 1.0_f32)),
        Just((BiophysicsMetric::AromaticPct, 0.0_f32, 60.0_f32)),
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
                arb_polarity(),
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

fn arb_extremes_field_pred() -> impl Strategy<Value = FieldPredicate> {
    let pe_strat = proptest::sample::select(&[1u8, 2, 3, 4, 5]);
    prop_oneof![
        5 => arb_extremes_biophys_pred(),
        2 => (arb_comp_op(), proptest::sample::select(&[0u16, 20, 254, 255, 256, 599, 600, 650]))
            .prop_map(|(op, val)| FieldPredicate::LongestIdr(NumericPredicate::Compare { op, val })),
        2 => (arb_comp_op(), proptest::sample::select(&[0u8, 1, 14, 15, 16, 20, 69, 70, 75]))
            .prop_map(|(op, val)| FieldPredicate::TmHelices(NumericPredicate::Compare { op, val })),
        2 => (arb_comp_op(), proptest::sample::select(&[0u8, 1, 6, 7, 8, 10, 69, 70, 75]))
            .prop_map(|(op, val)| FieldPredicate::CoiledCoils(NumericPredicate::Compare { op, val })),
        2 => (arb_comp_op(), proptest::sample::select(&[50u16, 150, 190, 200, 240, 1722, 13_000]))
            .prop_map(|(op, val)| FieldPredicate::SeqLen(NumericPredicate::Compare { op, val })),
        2 => (arb_comp_op(), proptest::sample::select(&[50u16, 150, 200, 240, 13_000]))
            .prop_map(|(op, val)| FieldPredicate::CentroidLen(NumericPredicate::Compare { op, val })),
        2 => arb_tax_pred().prop_map(FieldPredicate::TaxId),
        2 => (arb_comp_op(), pe_strat)
            .prop_map(|(op, val)| FieldPredicate::Pe(NumericPredicate::Compare { op, val })),
        1 => any::<bool>().prop_map(FieldPredicate::Reviewed),
        1 => any::<bool>().prop_map(FieldPredicate::IsCentroid),
    ]
}

fn arb_extremes_expr() -> impl Strategy<Value = FilterExpr> {
    let leaf = arb_extremes_field_pred().prop_map(FilterExpr::Pred);
    leaf.prop_recursive(3, 16, 4, |inner| {
        prop_oneof![
            2 => inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            3 => proptest::collection::vec(inner.clone(), 1..=4).prop_map(FilterExpr::And),
            3 => proptest::collection::vec(inner, 1..=4).prop_map(FilterExpr::Or),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn proptest_oracle_biological_extremes_pvovf1_and_legacy(expr in arb_extremes_expr()) {
        let fx = &*BIOLOGICAL_EXTREMES_ORACLE;
        let expected_pvovf1 = eval_expr_row_oracle(&expr, &fx.pvovf1_rows);
        let actual_pvovf1 = fx
            .pvovf1_svc
            .evaluate_filter_expr(&expr)
            .expect("PVOVF1 biological-extremes filter succeeds");
        prop_assert_eq!(
            &actual_pvovf1,
            &expected_pvovf1,
            "PVOVF1 biological-extremes mismatch for expr={:?}",
            expr
        );

        let expected_legacy = eval_expr_row_oracle(&expr, &fx.legacy_rows);
        let actual_legacy = fx
            .legacy_svc
            .evaluate_filter_expr(&expr)
            .expect("legacy pre-PVOVF1 biological-extremes filter succeeds");
        prop_assert_eq!(
            &actual_legacy,
            &expected_legacy,
            "legacy pre-PVOVF1 biological-extremes mismatch for expr={:?}",
            expr
        );
    }
}

fn assert_extremes_biophysics_and_topology(
    label: &str,
    eval: &dyn Fn(&str) -> RoaringBitmap,
    sid_of: &dyn Fn(&str) -> u32,
) {
    // Giant protein (`len = 13_000`, `mw > 1.4 MDa`) & all overflow columns
    assert!(
        eval("len = 13000 AND mw > 1400000").contains(sid_of("TTN_HUMAN")),
        "{label}"
    );
    assert!(
        eval("cys >= 300 AND pro >= 400 AND trp_tyr >= 300").contains(sid_of("OVF_HUMAN")),
        "{label}"
    );
    assert!(
        eval("charge <= -150").contains(sid_of("ACID_MOUSE")),
        "{label}"
    );
    assert!(
        eval("charge >= 120").contains(sid_of("BASE_MOUSE")),
        "{label}"
    );
    assert!(
        eval("longest_idr >= 600").contains(sid_of("IDR_HUMAN")),
        "{label}"
    );
    assert!(
        eval("tm_helices >= 20").contains(sid_of("TM22_HUMAN")),
        "{label}"
    );
    assert!(
        eval("tm_helices >= 70").contains(sid_of("TM70_DANRE")),
        "{label}"
    );
    assert!(
        eval("coiled_coils >= 10").contains(sid_of("CC12_HUMAN")),
        "{label}"
    );
    assert!(
        eval("coiled_coils >= 70").contains(sid_of("CC70_MOUSE")),
        "{label}"
    );
    assert!(eval("a280 >= 8.5").contains(sid_of("TRP_ECOLI")), "{label}");

    // FMN2_HUMAN regression: `pro = 310` with `pro_pct ≈ 18%` (NOT clamped 255/1722 = 14.8%!)
    assert!(
        eval("pro = 310 AND pro_pct >= 17.5 AND pro_pct <= 18.5").contains(sid_of("FMN2_HUMAN")),
        "{label}: FMN2_HUMAN pro_pct overflow regression"
    );

    // `max_hydro_19` tenths 301..=304 & `("VXX")*20` Hessa/KD19 independence
    assert!(
        eval("max_hydro_19 >= 1.58 AND max_hydro_19 < 1.60").len() >= 3,
        "{label}"
    );
    assert!(
        eval("max_hydro_19 >= 1.60").contains(sid_of("HYD304_HUMAN")),
        "{label}"
    );
    assert!(
        eval("gene = 'VXX1' AND tm_helices = 0").contains(sid_of("VXX_ECOLI")),
        "{label}"
    );
}

#[test]
fn test_biological_extremes_noncircular_regressions() {
    let fx = &*BIOLOGICAL_EXTREMES_ORACLE;
    let sid_of = |needle: &str| -> u32 {
        fx.pvovf1_rows
            .iter()
            .find(|r| r.dto.accession.contains(needle))
            .unwrap_or_else(|| panic!("missing biological-extremes row '{needle}'"))
            .dto
            .seq_id
    };
    for (label, svc) in [("PVOVF1", &fx.pvovf1_svc), ("legacy", &fx.legacy_svc)] {
        let eval = |q: &str| -> RoaringBitmap {
            let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("{label} parse `{q}`: {e}"));
            svc.evaluate_filter_expr(&expr)
                .unwrap_or_else(|e| panic!("{label} eval `{q}`: {e}"))
        };
        let u = eval("len >= 1");
        assert_eq!(u.len(), u64::try_from(fx.pvovf1_rows.len()).unwrap());

        assert_extremes_biophysics_and_topology(label, &eval, &sid_of);

        // Multi-member `seq_len != centroid_len` (`NOT (centroid_len < 200) AND len < 190`)
        let clen_not = eval("NOT (centroid_len < 200) AND len < 190");
        let clen_pos = eval("centroid_len >= 200 AND len < 190");
        assert_eq!(clen_not, clen_pos, "{label}");
        assert!(
            clen_not.len() >= 2,
            "{label}: expected delta members with len 160 & 180"
        );

        // Unannotated `tax_id = None` and `PE = 0` negation parity
        assert_eq!(
            eval("tax_id NOT IN 1..20000"),
            eval("NOT (tax_id IN 1..20000)"),
            "{label}"
        );
        assert!(eval("tax_id NOT IN 1..20000").len() >= 2, "{label}");
        assert_eq!(eval("pe != 1"), eval("NOT (pe = 1)"), "{label}");

        // Multi-byte UTF-8 metadata (`€`, `α`, `β`, `é`) in gene/species/ec/description/family
        for utf8_q in [
            "gene = 'αKIN€'",
            "species ~= 'α-sapiens'",
            "ec = '2.7.€'",
            "description ~= '€'",
            "description ~= 'β-fold'",
            "family = 'PF91027_α€βé.1'",
            "family ~= 'α€'",
            "ec = '€'",
        ] {
            let _ = eval(utf8_q);
        }
        assert!(!eval("description ~= '€'").is_empty(), "{label}");
        assert!(!eval("species ~= 'α-sapiens'").is_empty(), "{label}");
        assert!(!eval("family = 'PF91027_α€βé.1'").is_empty(), "{label}");
        assert!(!eval("family ~= 'α€'").is_empty(), "{label}");
        // `GeneSymbol` and `EcNumber` are ASCII-coded structured indices; multi-byte UTF-8
        // queries must cleanly return empty with zero panics (`INV-DSL-UTF8-SAFE-3`).
        assert!(eval("gene = 'αKIN€'").is_empty(), "{label}");
        assert!(eval("ec = '€'").is_empty(), "{label}");
    }
}
