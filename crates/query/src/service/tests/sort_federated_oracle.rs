//! Pillar 4: Cross-page & federated sort monotonicity proptest (all 25 Exact Phase-1 orders
//! and all 22 Two-Stage Continuous-`f32` orders, multi-key chains, `PVOVF1` + legacy pre-`PVOVF1`,
//! all 5 `.p3d` orders, and asymmetric `.pdom` Kleene-3VL federated count parity).

use std::cmp::Ordering;
use std::sync::{Arc, LazyLock};

use proptest::prelude::*;
use pvault_core::biophysics::{BiophysicsSummaryDto, longest_idr_seg20, member_mw_deca_da};
use pvault_core::types::{
    BiophysicsColumnId, P3dChainId, PolypeptideSlice, SeqId, StructureSource, unpack_topology_cc,
    unpack_topology_tm,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_test_utils::extremes_fixture::{
    build_biological_extremes_corpus, build_federated_pdom_pair,
};
use pvault_test_utils::p3d_oracle_fixture::build_multi_conformer_p3d_corpus;
use roaring::RoaringBitmap;
use tempfile::TempDir;

use crate::dsl::{
    FieldPredicate, FilterBiophysicsMode, FilterExpr, FilterFloatPrecision, FilterPageRequest,
    FilterRecordProjection, FilterSortChain, FilterSortOrder, MetadataFilterSpec,
};
use crate::service::{
    VaultService, federated_export_filtered_fasta, federated_filter_metadata_with_summary,
    federated_materialize_filtered_seq_page,
};

#[derive(Clone)]
struct SortOracleRow {
    seq_id: u32,
    accession: String,
    seq_len: u16,
    centroid_len: u16,
    pct_id: u8,
    cov: u8,
    cluster_size: u32,
    has_pvovf1: bool,
    exact_biophys: BiophysicsSummaryDto,
    exact_longest_idr: u16,
    mean_mass_q: u8,
    gravy_q: u8,
    pi_q: u8,
    charge_q: u8,
    ai_q: u8,
    entropy_q: u8,
    a280_q: u8,
    aromatic_pct_q: u8,
    fcr_q: u8,
    p3d_best_plddt: Option<u8>,
    p3d_min_plddt: Option<u8>,
    p3d_best_res_h: Option<u16>,
    p3d_max_res_h: Option<u16>,
    p3d_best_hinge_rmsd: Option<f32>,
    p3d_min_hinge_rmsd: Option<f32>,
    p3d_best_helix_q: Option<u8>,
    p3d_min_helix_q: Option<u8>,
    p3d_best_sheet_q: Option<u8>,
    p3d_min_sheet_q: Option<u8>,
}

struct SortOracleFixture {
    _tmp: TempDir,
    bio_pvovf1_svc: VaultService<LocalMmapStorage>,
    bio_pvovf1_rows: Vec<SortOracleRow>,
    bio_legacy_svc: VaultService<LocalMmapStorage>,
    bio_legacy_rows: Vec<SortOracleRow>,
    p3d_fl_svc: VaultService<LocalMmapStorage>,
    p3d_fl_rows: Vec<SortOracleRow>,
    p3d_slice_svc: VaultService<LocalMmapStorage>,
    p3d_slice_rows: Vec<SortOracleRow>,
    fed_pfam_svc: VaultService<LocalMmapStorage>,
    fed_unann_svc: VaultService<LocalMmapStorage>,
}

#[derive(Copy, Clone, Default)]
struct P3dBestSortMetrics {
    plddt: Option<u8>,
    plddt_min: Option<u8>,
    res_h: Option<u16>,
    res_h_max: Option<u16>,
    hinge_rmsd: Option<f32>,
    hinge_rmsd_min: Option<f32>,
    helix_q: Option<u8>,
    helix_q_min: Option<u8>,
    sheet_q: Option<u8>,
    sheet_q_min: Option<u8>,
}

fn extract_p3d_best_metrics(
    svc: &VaultService<LocalMmapStorage>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    sid: SeqId,
) -> P3dBestSortMetrics {
    let Some(join) = svc.p3d_join_bitmaps() else {
        return P3dBestSortMetrics::default();
    };
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let summaries = join.slice_summaries();
    let mut best = P3dBestSortMetrics::default();

    let mut e_idx = join.seq_to_chain.partition_point_seq_id(sid.get());
    while let Some(entry) = join.seq_to_chain.entry_at(e_idx) {
        if entry.pvault_seq_id != sid.get() {
            break;
        }
        let c_idx = entry.chain_id.get() as usize;
        let summary = summaries.and_then(|s| s.get(e_idx).copied());
        let plddt = summary.map_or_else(
            || soa.predicted_mean_plddt_at(c_idx),
            crate::p3d_join::RawSlice3dSummary::mean_plddt,
        );
        if let Some(p) = plddt {
            best.plddt = Some(best.plddt.map_or(p, |cur| cur.max(p)));
            best.plddt_min = Some(best.plddt_min.map_or(p, |cur| cur.min(p)));
        }
        if soa
            .source(c_idx)
            .is_some_and(StructureSource::is_experimental)
        {
            let res_h = soa.resolution_hundredths_at(c_idx);
            if res_h > 0 {
                best.res_h = Some(best.res_h.map_or(res_h, |cur| cur.min(res_h)));
                best.res_h_max = Some(best.res_h_max.map_or(res_h, |cur| cur.max(res_h)));
            }
        }
        if soa.conf_count(c_idx) >= 2
            && let Some(cid) = P3dChainId::new(entry.chain_id.get())
            && let Ok(rmsd) = p3d.chain_hinge_backbone_rmsd_with_view(&view, cid)
            && rmsd.is_finite()
            && rmsd >= 0.0
        {
            best.hinge_rmsd = Some(best.hinge_rmsd.map_or(rmsd, |cur| cur.max(rmsd)));
            best.hinge_rmsd_min = Some(best.hinge_rmsd_min.map_or(rmsd, |cur| cur.min(rmsd)));
        }
        let hq = summary.map_or_else(
            || soa.helix_pct_q(c_idx),
            |s| if s.has_dssp() { s.helix_pct_q } else { 255 },
        );
        if hq <= 200 {
            best.helix_q = Some(best.helix_q.map_or(hq, |cur| cur.max(hq)));
            best.helix_q_min = Some(best.helix_q_min.map_or(hq, |cur| cur.min(hq)));
        }
        let sq = summary.map_or_else(
            || soa.sheet_pct_q(c_idx),
            |s| if s.has_dssp() { s.sheet_pct_q } else { 255 },
        );
        if sq <= 200 {
            best.sheet_q = Some(best.sheet_q.map_or(sq, |cur| cur.max(sq)));
            best.sheet_q_min = Some(best.sheet_q_min.map_or(sq, |cur| cur.min(sq)));
        }
        e_idx += 1;
    }
    best
}

fn extract_sort_rows(
    svc: &VaultService<LocalMmapStorage>,
    reader: &VaultReader<LocalMmapStorage>,
    p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> Vec<SortOracleRow> {
    let view = reader.index_view();
    let soa = view.soa_biophys().expect("SoaBiophysView");
    let has_pvovf1 = soa.overflow().is_some();
    let num_seqs = reader.metadata().num_seqs();
    let mut out = Vec::with_capacity(usize::try_from(num_seqs).unwrap_or(0));
    for raw_id in 0..num_seqs {
        let sid = SeqId::new(raw_id).expect("valid sid");
        let cid = view.cluster_id_for_seq(sid).expect("cid");
        let cmeta = reader.cluster_meta(cid).expect("cmeta");
        let entry = view
            .seq_entry_in_cluster(cid, cmeta.first_seq_id, sid)
            .expect("entry");
        let idx = raw_id as usize;
        let mean_mass_q = soa
            .cluster_mean_res_mass_q()
            .get(cid.get() as usize)
            .copied()
            .unwrap_or_else(|| soa.singleton_mean_res_mass_q(idx));
        let decoded = reader.decode_sequence(sid).expect("decode seq");
        let poly = PolypeptideSlice::with_termini(&decoded, reader.seq_termini_at(sid));
        let exact_biophys = BiophysicsSummaryDto::from_polypeptide(poly);
        let exact_longest_idr = longest_idr_seg20(poly);
        let p3d_best = p3d.map_or_else(P3dBestSortMetrics::default, |p| {
            extract_p3d_best_metrics(svc, p, sid)
        });
        out.push(SortOracleRow {
            seq_id: raw_id,
            accession: reader.metadata().get_accession(sid).expect("seq accession"),
            seq_len: entry.seq_len,
            centroid_len: cmeta.centroid_len,
            pct_id: entry.pct_id_to_centroid,
            cov: entry.cov_to_centroid,
            cluster_size: cmeta.member_count,
            has_pvovf1,
            exact_biophys,
            exact_longest_idr,
            mean_mass_q,
            gravy_q: soa.column(BiophysicsColumnId::Gravy)[idx],
            pi_q: soa.column(BiophysicsColumnId::IsoelectricPoint)[idx],
            charge_q: soa.column(BiophysicsColumnId::NetChargePh74)[idx],
            ai_q: soa.column(BiophysicsColumnId::AliphaticIndex)[idx],
            entropy_q: soa.column(BiophysicsColumnId::ShannonEntropyBits)[idx],
            a280_q: soa.column(BiophysicsColumnId::Uv280Extinction)[idx],
            aromatic_pct_q: soa.column(BiophysicsColumnId::AromaticPct)[idx],
            fcr_q: soa.column(BiophysicsColumnId::FractionChargedResidues)[idx],
            p3d_best_plddt: p3d_best.plddt,
            p3d_min_plddt: p3d_best.plddt_min,
            p3d_best_res_h: p3d_best.res_h,
            p3d_max_res_h: p3d_best.res_h_max,
            p3d_best_hinge_rmsd: p3d_best.hinge_rmsd,
            p3d_min_hinge_rmsd: p3d_best.hinge_rmsd_min,
            p3d_best_helix_q: p3d_best.helix_q,
            p3d_min_helix_q: p3d_best.helix_q_min,
            p3d_best_sheet_q: p3d_best.sheet_q,
            p3d_min_sheet_q: p3d_best.sheet_q_min,
        });
    }
    let _ = (unpack_topology_tm(0), unpack_topology_cc(0));
    out
}

impl SortOracleFixture {
    fn build() -> Self {
        let tmp = TempDir::new().expect("tempdir for sort oracle");
        let bio = build_biological_extremes_corpus(tmp.path()).expect("bio extremes");
        let bio_pvovf1_svc = VaultService::new(Arc::clone(&bio.pvovf1_reader));
        let bio_pvovf1_rows = extract_sort_rows(&bio_pvovf1_svc, &bio.pvovf1_reader, None);
        let bio_legacy_svc = VaultService::new(Arc::clone(&bio.legacy_reader));
        let bio_legacy_rows = extract_sort_rows(&bio_legacy_svc, &bio.legacy_reader, None);

        let p3d = build_multi_conformer_p3d_corpus(tmp.path()).expect("p3d corpus");
        let p3d_fl_svc = VaultService::new(Arc::clone(&p3d.full_length_reader))
            .with_structure_vault(Arc::clone(&p3d.p3d_reader));
        p3d_fl_svc
            .rebuild_and_save_p3d_join_sidecar()
            .expect("fl join");
        let p3d_fl_rows =
            extract_sort_rows(&p3d_fl_svc, &p3d.full_length_reader, Some(&p3d.p3d_reader));

        let p3d_slice_svc = VaultService::new(Arc::clone(&p3d.domain_slice_reader))
            .with_structure_vault(Arc::clone(&p3d.p3d_reader));
        p3d_slice_svc
            .rebuild_and_save_p3d_join_sidecar()
            .expect("slice join");
        let p3d_slice_rows = extract_sort_rows(
            &p3d_slice_svc,
            &p3d.domain_slice_reader,
            Some(&p3d.p3d_reader),
        );

        let pair = build_federated_pdom_pair(tmp.path()).expect("pdom pair");
        Self {
            _tmp: tmp,
            bio_pvovf1_svc,
            bio_pvovf1_rows,
            bio_legacy_svc,
            bio_legacy_rows,
            p3d_fl_svc,
            p3d_fl_rows,
            p3d_slice_svc,
            p3d_slice_rows,
            fed_pfam_svc: VaultService::new(pair.pfam_reader),
            fed_unann_svc: VaultService::new(pair.unannotated_reader),
        }
    }
}

static SORT_ORACLE_FIXTURE: LazyLock<SortOracleFixture> = LazyLock::new(SortOracleFixture::build);

fn is_exact_phase1_order(sort: FilterSortOrder) -> bool {
    !sort.is_quantized_continuous_float()
        || matches!(
            sort,
            FilterSortOrder::CysCountAsc | FilterSortOrder::CysCountDesc
        )
}

fn phase1_unified_mw_da(r: &SortOracleRow) -> u32 {
    let mw_deca = member_mw_deca_da(r.seq_len, r.mean_mass_q);
    if r.has_pvovf1 && (mw_deca == u16::MAX || r.exact_biophys.mw_da.round() >= 655_350.0) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "exact_biophys.mw_da is finite and non-negative"
        )]
        return r.exact_biophys.mw_da.round() as u32;
    }
    if mw_deca < u16::MAX {
        return u32::from(mw_deca) * 10;
    }
    let mean_mass = 57.0_f64 + (f64::from(r.mean_mass_q) / 1.95);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped legacy Dalton MW fits in u32"
    )]
    let est = (18.015_28 + f64::from(r.seq_len) * mean_mass + 0.5)
        .clamp(655_350.0, f64::from(u32::MAX)) as u32;
    est
}

fn phase1_unified_charge_x10(r: &SortOracleRow) -> i32 {
    if r.charge_q <= 1 || r.charge_q == u8::MAX {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped net charge * 10 fits in i32"
        )]
        let q = (r.exact_biophys.net_charge_ph74 * 10.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i32;
        q
    } else {
        (i32::from(r.charge_q) - 128) * 5
    }
}

fn phase1_unified_a280_x100(r: &SortOracleRow) -> u32 {
    if r.a280_q == u8::MAX {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped a280 * 100 fits in u32"
        )]
        let q = (r.exact_biophys.a280_01pct * 100.0)
            .round()
            .clamp(0.0, f32::from(u16::MAX)) as u32;
        q
    } else {
        u32::from(r.a280_q) * 2
    }
}

fn phase1_unified_pct_bp(r: &SortOracleRow, is_pro: bool) -> u16 {
    let exact_count = if is_pro {
        r.exact_biophys.pro_count
    } else {
        r.exact_biophys.cys_count
    };
    crate::dsl::eval::sort::exact_residue_pct_bp(exact_count, r.seq_len)
}

fn cmp_phase1_field(a: &SortOracleRow, b: &SortOracleRow, sort: FilterSortOrder) -> Ordering {
    match sort {
        FilterSortOrder::SeqIdAsc => a.seq_id.cmp(&b.seq_id),
        FilterSortOrder::SeqIdDesc => b.seq_id.cmp(&a.seq_id),
        FilterSortOrder::SeqLenAsc => a.seq_len.cmp(&b.seq_len),
        FilterSortOrder::SeqLenDesc => b.seq_len.cmp(&a.seq_len),
        FilterSortOrder::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
        FilterSortOrder::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
        FilterSortOrder::PctIdAsc => a.pct_id.cmp(&b.pct_id),
        FilterSortOrder::PctIdDesc => b.pct_id.cmp(&a.pct_id),
        FilterSortOrder::CovAsc => a.cov.cmp(&b.cov),
        FilterSortOrder::CovDesc => b.cov.cmp(&a.cov),
        FilterSortOrder::ClusterSizeAsc => a.cluster_size.cmp(&b.cluster_size),
        FilterSortOrder::ClusterSizeDesc => b.cluster_size.cmp(&a.cluster_size),
        FilterSortOrder::LongestIdrAsc => a.exact_longest_idr.cmp(&b.exact_longest_idr),
        FilterSortOrder::LongestIdrDesc => b.exact_longest_idr.cmp(&a.exact_longest_idr),
        FilterSortOrder::TmHelicesAsc => {
            a.exact_biophys.tm_helices.cmp(&b.exact_biophys.tm_helices)
        }
        FilterSortOrder::TmHelicesDesc => {
            b.exact_biophys.tm_helices.cmp(&a.exact_biophys.tm_helices)
        }
        FilterSortOrder::CoiledCoilsAsc => a
            .exact_biophys
            .coiled_coils
            .cmp(&b.exact_biophys.coiled_coils),
        FilterSortOrder::CoiledCoilsDesc => b
            .exact_biophys
            .coiled_coils
            .cmp(&a.exact_biophys.coiled_coils),
        FilterSortOrder::CysCountAsc => a.exact_biophys.cys_count.cmp(&b.exact_biophys.cys_count),
        FilterSortOrder::CysCountDesc => b.exact_biophys.cys_count.cmp(&a.exact_biophys.cys_count),
        FilterSortOrder::MwAsc => phase1_unified_mw_da(a).cmp(&phase1_unified_mw_da(b)),
        FilterSortOrder::MwDesc => phase1_unified_mw_da(b).cmp(&phase1_unified_mw_da(a)),
        FilterSortOrder::ChargeAsc => {
            phase1_unified_charge_x10(a).cmp(&phase1_unified_charge_x10(b))
        }
        FilterSortOrder::ChargeDesc => {
            phase1_unified_charge_x10(b).cmp(&phase1_unified_charge_x10(a))
        }
        FilterSortOrder::A280Asc => phase1_unified_a280_x100(a).cmp(&phase1_unified_a280_x100(b)),
        FilterSortOrder::A280Desc => phase1_unified_a280_x100(b).cmp(&phase1_unified_a280_x100(a)),
        FilterSortOrder::ProPctAsc => {
            phase1_unified_pct_bp(a, true).cmp(&phase1_unified_pct_bp(b, true))
        }
        FilterSortOrder::ProPctDesc => {
            phase1_unified_pct_bp(b, true).cmp(&phase1_unified_pct_bp(a, true))
        }
        FilterSortOrder::CysPctAsc => {
            phase1_unified_pct_bp(a, false).cmp(&phase1_unified_pct_bp(b, false))
        }
        FilterSortOrder::CysPctDesc => {
            phase1_unified_pct_bp(b, false).cmp(&phase1_unified_pct_bp(a, false))
        }
        FilterSortOrder::GravyAsc => a.gravy_q.cmp(&b.gravy_q),
        FilterSortOrder::GravyDesc => b.gravy_q.cmp(&a.gravy_q),
        FilterSortOrder::PiAsc => a.pi_q.cmp(&b.pi_q),
        FilterSortOrder::PiDesc => b.pi_q.cmp(&a.pi_q),
        FilterSortOrder::AliphaticIndexAsc => a.ai_q.cmp(&b.ai_q),
        FilterSortOrder::AliphaticIndexDesc => b.ai_q.cmp(&a.ai_q),
        FilterSortOrder::SeqEntropyAsc => a.entropy_q.cmp(&b.entropy_q),
        FilterSortOrder::SeqEntropyDesc => b.entropy_q.cmp(&a.entropy_q),
        FilterSortOrder::AromaticPctAsc => a.aromatic_pct_q.cmp(&b.aromatic_pct_q),
        FilterSortOrder::AromaticPctDesc => b.aromatic_pct_q.cmp(&a.aromatic_pct_q),
        FilterSortOrder::FcrAsc => a.fcr_q.cmp(&b.fcr_q),
        FilterSortOrder::FcrDesc => b.fcr_q.cmp(&a.fcr_q),
        FilterSortOrder::PlddtDesc => cmp_opt_desc(a.p3d_best_plddt, b.p3d_best_plddt),
        FilterSortOrder::PlddtAsc => cmp_opt_asc(a.p3d_min_plddt, b.p3d_min_plddt),
        FilterSortOrder::ResolutionAsc => cmp_opt_asc(a.p3d_best_res_h, b.p3d_best_res_h),
        FilterSortOrder::ResolutionDesc => cmp_opt_desc(a.p3d_max_res_h, b.p3d_max_res_h),
        FilterSortOrder::HingeRmsdDesc => {
            cmp_opt_f32_desc(a.p3d_best_hinge_rmsd, b.p3d_best_hinge_rmsd)
        }
        FilterSortOrder::HingeRmsdAsc => {
            cmp_opt_f32_asc(a.p3d_min_hinge_rmsd, b.p3d_min_hinge_rmsd)
        }
        FilterSortOrder::HelixPctDesc => cmp_opt_desc(a.p3d_best_helix_q, b.p3d_best_helix_q),
        FilterSortOrder::HelixPctAsc => cmp_opt_asc(a.p3d_min_helix_q, b.p3d_min_helix_q),
        FilterSortOrder::SheetPctDesc => cmp_opt_desc(a.p3d_best_sheet_q, b.p3d_best_sheet_q),
        FilterSortOrder::SheetPctAsc => cmp_opt_asc(a.p3d_min_sheet_q, b.p3d_min_sheet_q),
    }
}

fn cmp_opt_f32_asc(a: Option<f32>, b: Option<f32>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_desc<T: Ord>(a: Option<T>, b: Option<T>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_asc<T: Ord>(a: Option<T>, b: Option<T>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_f32_desc(a: Option<f32>, b: Option<f32>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_exact_f32_field(a: &SortOracleRow, b: &SortOracleRow, sort: FilterSortOrder) -> Ordering {
    let ab = &a.exact_biophys;
    let bb = &b.exact_biophys;
    match sort {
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
        FilterSortOrder::MwAsc => ab.mw_da.total_cmp(&bb.mw_da),
        FilterSortOrder::MwDesc => bb.mw_da.total_cmp(&ab.mw_da),
        FilterSortOrder::A280Asc => ab.a280_01pct.total_cmp(&bb.a280_01pct),
        FilterSortOrder::A280Desc => bb.a280_01pct.total_cmp(&ab.a280_01pct),
        FilterSortOrder::CysPctAsc => {
            phase1_unified_pct_bp(a, false).cmp(&phase1_unified_pct_bp(b, false))
        }
        FilterSortOrder::CysPctDesc => {
            phase1_unified_pct_bp(b, false).cmp(&phase1_unified_pct_bp(a, false))
        }
        FilterSortOrder::ProPctAsc => {
            phase1_unified_pct_bp(a, true).cmp(&phase1_unified_pct_bp(b, true))
        }
        FilterSortOrder::ProPctDesc => {
            phase1_unified_pct_bp(b, true).cmp(&phase1_unified_pct_bp(a, true))
        }
        FilterSortOrder::AromaticPctAsc => ab.aromatic_pct.total_cmp(&bb.aromatic_pct),
        FilterSortOrder::AromaticPctDesc => bb.aromatic_pct.total_cmp(&ab.aromatic_pct),
        FilterSortOrder::FcrAsc => ab.fcr.total_cmp(&bb.fcr),
        FilterSortOrder::FcrDesc => bb.fcr.total_cmp(&ab.fcr),
        other => cmp_phase1_field(a, b, other),
    }
}

fn oracle_single_key_page(
    rows: &[SortOracleRow],
    matched: &RoaringBitmap,
    sort: FilterSortOrder,
    offset: u64,
    limit: u16,
    float_precision: FilterFloatPrecision,
) -> Vec<u32> {
    let mut cands: Vec<&SortOracleRow> = matched.iter().map(|id| &rows[id as usize]).collect();
    if float_precision.is_exact() {
        cands.sort_by(|a, b| cmp_exact_f32_field(a, b, sort).then_with(|| a.seq_id.cmp(&b.seq_id)));
    } else {
        cands.sort_by(|a, b| cmp_phase1_field(a, b, sort).then_with(|| a.seq_id.cmp(&b.seq_id)));
    }
    let start = usize::try_from(offset).unwrap_or(usize::MAX);
    let end = start.saturating_add(usize::from(limit)).min(cands.len());
    if start >= cands.len() || limit == 0 {
        return Vec::new();
    }
    cands[start..end].iter().map(|r| r.seq_id).collect()
}

fn verify_single_key_cross_page(
    svc: &VaultService<LocalMmapStorage>,
    rows: &[SortOracleRow],
    sort: FilterSortOrder,
    page_size: u16,
) -> Result<(), TestCaseError> {
    let all_bm = svc
        .evaluate_filter_expr(&FilterExpr::All)
        .expect("eval all");
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let fetch = |offset: u64, limit: u16| -> Vec<u32> {
            let req = FilterPageRequest {
                offset,
                limit,
                sort_chain: FilterSortChain::from_single(sort),
                float_precision: fp,
                projection: FilterRecordProjection {
                    biophysics: if fp.is_exact() {
                        FilterBiophysicsMode::ExactResidueDecode
                    } else {
                        FilterBiophysicsMode::SoaQuantizedFast
                    },
                    ..FilterRecordProjection::FULL
                },
                ..FilterPageRequest::default()
            };
            let rep = svc
                .filter_metadata_with_summary(
                    &MetadataFilterSpec::new(FilterExpr::All).with_page(req),
                )
                .expect("filter page");
            rep.summary.records.iter().map(|r| r.seq_id.get()).collect()
        };

        let p = u64::from(page_size);
        let p0 = fetch(0, page_size);
        let p1 = fetch(p, page_size);
        let p2 = fetch(2 * p, page_size);
        let combined_3p = fetch(0, page_size * 3);

        prop_assert_eq!(
            &p0,
            &oracle_single_key_page(rows, &all_bm, sort, 0, page_size, fp),
            "p0 mismatch for sort={:?}, fp={:?}",
            sort,
            fp
        );
        prop_assert_eq!(
            &p1,
            &oracle_single_key_page(rows, &all_bm, sort, p, page_size, fp),
            "p1 mismatch for sort={:?}, fp={:?}",
            sort,
            fp
        );
        prop_assert_eq!(
            &p2,
            &oracle_single_key_page(rows, &all_bm, sort, 2 * p, page_size, fp),
            "p2 mismatch for sort={:?}, fp={:?}",
            sort,
            fp
        );
        prop_assert_eq!(
            &combined_3p,
            &oracle_single_key_page(rows, &all_bm, sort, 0, page_size * 3, fp),
            "combined_3p mismatch for sort={:?}, fp={:?}",
            sort,
            fp
        );

        // Both Quantized and Exact MUST satisfy strict cross-page concatenation & global monotonicity
        // with ZERO page-local reshuffling (`INV-DSL-FLOAT-PRECISION-1`, `INV-SORT-ZERO-DECOMPRESS`).
        let mut concat = Vec::with_capacity(p0.len() + p1.len() + p2.len());
        concat.extend_from_slice(&p0);
        concat.extend_from_slice(&p1);
        concat.extend_from_slice(&p2);
        prop_assert_eq!(
            &concat,
            &combined_3p,
            "Cross-page concat mismatch for sort={:?}, fp={:?}, p={}",
            sort,
            fp,
            page_size
        );
        for w in concat.windows(2) {
            prop_assert_ne!(w[0], w[1], "duplicate seq_id in cross-page sort={:?}", sort);
            let ord = if fp.is_exact() {
                cmp_exact_f32_field(&rows[w[0] as usize], &rows[w[1] as usize], sort)
            } else {
                cmp_phase1_field(&rows[w[0] as usize], &rows[w[1] as usize], sort)
            }
            .then_with(|| w[0].cmp(&w[1]));
            prop_assert!(
                ord != Ordering::Greater,
                "non-monotonic cross-page order for sort={:?}, fp={:?}: {} before {}",
                sort,
                fp,
                w[0],
                w[1]
            );
        }
    }
    Ok(())
}

/// Kleene 3-valued rewrite of `expr` for an unannotated vault (`domain_sidecar == None && family_count == 0`)
/// matching `INV-FED-ARCH-PARTIAL-7`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum KleeneVal {
    True,
    False,
    Unknown,
}

fn kleene_eval_unannotated(
    expr: &FilterExpr,
    svc: &VaultService<LocalMmapStorage>,
    sid: u32,
) -> KleeneVal {
    match expr {
        FilterExpr::All => KleeneVal::True,
        FilterExpr::Empty => KleeneVal::False,
        FilterExpr::Pred(FieldPredicate::DomainArch(_)) => KleeneVal::Unknown,
        FilterExpr::Pred(_) => {
            let bm = svc.evaluate_filter_expr(expr).expect("eval leaf");
            if bm.contains(sid) {
                KleeneVal::True
            } else {
                KleeneVal::False
            }
        }
        FilterExpr::Not(inner) => match kleene_eval_unannotated(inner, svc, sid) {
            KleeneVal::True => KleeneVal::False,
            KleeneVal::False => KleeneVal::True,
            KleeneVal::Unknown => KleeneVal::Unknown,
        },
        FilterExpr::And(xs) => {
            let mut has_unknown = false;
            for x in xs {
                match kleene_eval_unannotated(x, svc, sid) {
                    KleeneVal::False => return KleeneVal::False,
                    KleeneVal::Unknown => has_unknown = true,
                    KleeneVal::True => {}
                }
            }
            if has_unknown {
                KleeneVal::Unknown
            } else {
                KleeneVal::True
            }
        }
        FilterExpr::Or(xs) => {
            let mut has_unknown = false;
            for x in xs {
                match kleene_eval_unannotated(x, svc, sid) {
                    KleeneVal::True => return KleeneVal::True,
                    KleeneVal::Unknown => has_unknown = true,
                    KleeneVal::False => {}
                }
            }
            if has_unknown {
                KleeneVal::Unknown
            } else {
                KleeneVal::False
            }
        }
        other => unreachable!("unexpected node in Kleene 3VL oracle: {other:?}"),
    }
}

fn arb_1d_sort_order() -> impl Strategy<Value = FilterSortOrder> {
    proptest::sample::select(&[
        FilterSortOrder::SeqIdAsc,
        FilterSortOrder::SeqIdDesc,
        FilterSortOrder::SeqLenAsc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::CentroidLenAsc,
        FilterSortOrder::CentroidLenDesc,
        FilterSortOrder::PctIdAsc,
        FilterSortOrder::PctIdDesc,
        FilterSortOrder::CovAsc,
        FilterSortOrder::CovDesc,
        FilterSortOrder::ClusterSizeAsc,
        FilterSortOrder::ClusterSizeDesc,
        FilterSortOrder::LongestIdrAsc,
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::TmHelicesAsc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsAsc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::CysCountAsc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::MwAsc,
        FilterSortOrder::MwDesc,
        FilterSortOrder::ChargeAsc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::A280Asc,
        FilterSortOrder::A280Desc,
        FilterSortOrder::ProPctAsc,
        FilterSortOrder::ProPctDesc,
        FilterSortOrder::CysPctAsc,
        FilterSortOrder::CysPctDesc,
        FilterSortOrder::GravyAsc,
        FilterSortOrder::GravyDesc,
        FilterSortOrder::PiAsc,
        FilterSortOrder::PiDesc,
        FilterSortOrder::AliphaticIndexAsc,
        FilterSortOrder::AliphaticIndexDesc,
        FilterSortOrder::SeqEntropyAsc,
        FilterSortOrder::SeqEntropyDesc,
        FilterSortOrder::AromaticPctAsc,
        FilterSortOrder::AromaticPctDesc,
        FilterSortOrder::FcrAsc,
        FilterSortOrder::FcrDesc,
    ])
}

fn arb_p3d_sort_order() -> impl Strategy<Value = FilterSortOrder> {
    proptest::sample::select(&[
        FilterSortOrder::PlddtDesc,
        FilterSortOrder::ResolutionAsc,
        FilterSortOrder::HingeRmsdDesc,
        FilterSortOrder::HelixPctDesc,
        FilterSortOrder::SheetPctDesc,
    ])
}

fn arb_asymmetric_fed_dsl() -> impl Strategy<Value = String> {
    let leaf = proptest::sample::select(&[
        "arch = 'PF00017~PF00069'",
        "arch = 'PF00018~PF00017~PF00069'",
        "arch IN ('PF00017~PF00069', 'PF00999')",
        "arch != 'PF00017~PF00069'",
        "motif = 'C-K-C-K'",
        "motif = 'K-D-E-L>'",
        "tax_id = 9606",
        "len >= 25",
    ])
    .prop_map(str::to_owned);
    leaf.prop_recursive(2, 6, 3, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
            2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
            2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn proptest_sort_cross_page_monotonicity_1d_pvovf1_and_legacy(
        sort in arb_1d_sort_order(),
        page_size in proptest::sample::select(&[3u16, 5, 11, 20]),
    ) {
        let fx = &*SORT_ORACLE_FIXTURE;
        verify_single_key_cross_page(&fx.bio_pvovf1_svc, &fx.bio_pvovf1_rows, sort, page_size)?;
        verify_single_key_cross_page(&fx.bio_legacy_svc, &fx.bio_legacy_rows, sort, page_size)?;
    }

    #[test]
    fn proptest_sort_cross_page_monotonicity_all_5_p3d_orders(
        sort in arb_p3d_sort_order(),
        page_size in proptest::sample::select(&[2u16, 3, 4]),
    ) {
        let fx = &*SORT_ORACLE_FIXTURE;
        verify_single_key_cross_page(&fx.p3d_fl_svc, &fx.p3d_fl_rows, sort, page_size)?;
        verify_single_key_cross_page(&fx.p3d_slice_svc, &fx.p3d_slice_rows, sort, page_size)?;
    }

    #[test]
    fn proptest_federated_asymmetric_pdom_kleene_count_and_motif_additivity(
        dsl in arb_asymmetric_fed_dsl(),
    ) {
        let fx = &*SORT_ORACLE_FIXTURE;
        let expr = FilterExpr::parse(&dsl).expect("parse asymmetric fed dsl");
        let roster = [
            ("pfam", fx.fed_pfam_svc.clone()),
            ("unann", fx.fed_unann_svc.clone()),
        ];
        let spec = MetadataFilterSpec::new(expr.clone());
        let fed_res = federated_filter_metadata_with_summary(&roster, &spec);
        // Standalone `arch != ...` / `NOT (arch = ...)` with zero support on v2 still succeeds on mixed roster!
        let fed_sum = fed_res.expect("mixed pdom+unannotated federated query must succeed");

        let count_v1 = fx
            .fed_pfam_svc
            .evaluate_filter_expr(&expr)
            .expect("eval v1")
            .len();
        let num_v2 = fx.fed_unann_svc.reader().metadata().num_seqs();
        let expected_v2: u64 = (0..num_v2)
            .filter(|&sid| {
                kleene_eval_unannotated(&expr, &fx.fed_unann_svc, sid) == KleeneVal::True
            })
            .count() as u64;
        prop_assert_eq!(
            fed_sum.matched_seq_count,
            count_v1 + expected_v2,
            "federated Kleene-3VL count mismatch for `{}` (v1={}, kleene_v2={})",
            dsl,
            count_v1,
            expected_v2
        );
    }
}

fn phase1_prefix_keys(chain: &FilterSortChain) -> &[FilterSortOrder] {
    let keys = chain.as_slice();
    for (i, &k) in keys.iter().enumerate() {
        if !is_exact_phase1_order(k) {
            return &keys[..=i];
        }
    }
    keys
}

fn cmp_phase1_keys(a: &SortOracleRow, b: &SortOracleRow, keys: &[FilterSortOrder]) -> Ordering {
    for &k in keys {
        let ord = cmp_phase1_field(a, b, k);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn cmp_exact_f32_chain(a: &SortOracleRow, b: &SortOracleRow, chain: FilterSortChain) -> Ordering {
    for &k in chain.as_slice() {
        let ord = cmp_exact_f32_field(a, b, k);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn oracle_multikey_page(
    rows: &[SortOracleRow],
    chain: FilterSortChain,
    offset: u64,
    limit: u16,
) -> Vec<u32> {
    let prefix = phase1_prefix_keys(&chain);
    let mut cands: Vec<&SortOracleRow> = rows.iter().collect();
    cands.sort_by(|a, b| cmp_phase1_keys(a, b, prefix).then_with(|| a.seq_id.cmp(&b.seq_id)));
    let start = usize::try_from(offset).unwrap_or(usize::MAX);
    let end = start.saturating_add(usize::from(limit)).min(cands.len());
    if start >= end {
        return Vec::new();
    }
    let needs_refine = chain.as_slice().iter().any(|&k| !is_exact_phase1_order(k));
    if !needs_refine {
        return cands[start..end].iter().map(|r| r.seq_id).collect();
    }
    let min_row = cands[start];
    let max_row = cands[end - 1];
    let band_start = cands.partition_point(|r| cmp_phase1_keys(r, min_row, prefix).is_lt());
    let band_end = cands.partition_point(|r| !cmp_phase1_keys(r, max_row, prefix).is_gt());
    let mut band = cands[band_start..band_end].to_vec();
    band.sort_by(|a, b| cmp_exact_f32_chain(a, b, chain).then_with(|| a.seq_id.cmp(&b.seq_id)));
    let rel_start = start.saturating_sub(band_start);
    let rel_take = end.saturating_sub(start);
    band.into_iter()
        .skip(rel_start)
        .take(rel_take)
        .map(|r| r.seq_id)
        .collect()
}

fn oracle_federated_page(
    vaults: &[(&str, &[SortOracleRow])],
    chain: FilterSortChain,
    offset: u64,
    limit: u16,
) -> Vec<(String, u32, String)> {
    let prefix = phase1_prefix_keys(&chain);
    let mut merged: Vec<(usize, &str, &SortOracleRow)> = Vec::new();
    for (v_idx, &(v_name, rows)) in vaults.iter().enumerate() {
        for r in rows {
            merged.push((v_idx, v_name, r));
        }
    }
    merged.sort_by(|(va, _, a), (vb, _, b)| {
        cmp_phase1_keys(a, b, prefix)
            .then_with(|| va.cmp(vb))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    });
    let start = usize::try_from(offset).unwrap_or(usize::MAX);
    let end = start.saturating_add(usize::from(limit)).min(merged.len());
    if start >= end {
        return Vec::new();
    }
    let needs_refine = chain.as_slice().iter().any(|&k| !is_exact_phase1_order(k));
    if !needs_refine {
        return merged[start..end]
            .iter()
            .map(|&(_, vn, r)| (vn.to_owned(), r.seq_id, r.accession.clone()))
            .collect();
    }
    let min_row = merged[start].2;
    let max_row = merged[end - 1].2;
    let band_start =
        merged.partition_point(|(_, _, r)| cmp_phase1_keys(r, min_row, prefix).is_lt());
    let band_end = merged.partition_point(|(_, _, r)| !cmp_phase1_keys(r, max_row, prefix).is_gt());
    let mut band = merged[band_start..band_end].to_vec();
    band.sort_by(|(va, _, a), (vb, _, b)| {
        cmp_exact_f32_chain(a, b, chain)
            .then_with(|| va.cmp(vb))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    });
    let rel_start = start.saturating_sub(band_start);
    let rel_take = end.saturating_sub(start);
    band.into_iter()
        .skip(rel_start)
        .take(rel_take)
        .map(|(_, vn, r)| (vn.to_owned(), r.seq_id, r.accession.clone()))
        .collect()
}

fn parse_fasta_accessions(bytes: &[u8]) -> Vec<String> {
    std::str::from_utf8(bytes)
        .expect("utf8 fasta")
        .lines()
        .filter_map(|line| {
            line.strip_prefix('>')
                .map(|hdr| hdr.split_whitespace().next().unwrap_or("").to_owned())
        })
        .collect()
}

fn fetch_multikey_page(
    svc: &VaultService<LocalMmapStorage>,
    chain: FilterSortChain,
    offset: u64,
    limit: u16,
) -> Vec<u32> {
    let page = FilterPageRequest {
        offset,
        limit,
        sort_chain: chain,
        projection: FilterRecordProjection {
            biophysics: FilterBiophysicsMode::ExactResidueDecode,
            ..FilterRecordProjection::FULL
        },
        ..FilterPageRequest::default()
    };
    svc.filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(page))
        .expect("multi-key page")
        .summary
        .records
        .iter()
        .map(|r| r.seq_id.get())
        .collect()
}

fn assert_distinct_overflow_cross_page(label: &str, svc: &VaultService<LocalMmapStorage>) {
    let fetch_one = |sort: FilterSortOrder, offset: u64| {
        let mut recs = svc
            .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest {
                    offset,
                    limit: 1,
                    sort_chain: FilterSortChain::from_single(sort),
                    projection: FilterRecordProjection {
                        biophysics: FilterBiophysicsMode::ExactResidueDecode,
                        ..FilterRecordProjection::FULL
                    },
                    ..FilterPageRequest::default()
                },
            ))
            .expect("overflow page")
            .summary
            .records;
        recs.pop().expect("non-empty overflow page")
    };

    // `mw_desc` at limit=1 straddles distinct > 655_350 Da overflow ranks (TTN ~1.43 MDa > MWHI ~680 kDa > MWLO ~615 kDa)
    let mw0 = fetch_one(FilterSortOrder::MwDesc, 0);
    let mw1 = fetch_one(FilterSortOrder::MwDesc, 1);
    let mw2 = fetch_one(FilterSortOrder::MwDesc, 2);
    assert_ne!(mw0.seq_id, mw1.seq_id, "{label}: mw_desc duplicate p0/p1");
    assert_ne!(mw1.seq_id, mw2.seq_id, "{label}: mw_desc duplicate p1/p2");
    assert!(
        mw0.biophysics.mw_da > 1_400_000.0 && mw1.biophysics.mw_da > 655_350.0,
        "{label}: mw_desc limit=1 must straddle two distinct >655_350 Da giants ({}, {})",
        mw0.biophysics.mw_da,
        mw1.biophysics.mw_da
    );
    assert!(mw0.biophysics.mw_da > mw1.biophysics.mw_da, "{label}");
    assert!(mw1.biophysics.mw_da >= mw2.biophysics.mw_da, "{label}");

    // `charge_desc`, `charge_asc`, `a280_desc` distinct-rank overflow cross-page monotonicity
    let ch_hi0 = fetch_one(FilterSortOrder::ChargeDesc, 0);
    let ch_hi1 = fetch_one(FilterSortOrder::ChargeDesc, 1);
    assert_ne!(ch_hi0.seq_id, ch_hi1.seq_id, "{label}: charge_desc dup");
    assert!(ch_hi0.biophysics.net_charge_ph74 >= 120.0, "{label}");
    assert!(
        ch_hi0.biophysics.net_charge_ph74 >= ch_hi1.biophysics.net_charge_ph74,
        "{label}"
    );

    let ch_lo0 = fetch_one(FilterSortOrder::ChargeAsc, 0);
    let ch_lo1 = fetch_one(FilterSortOrder::ChargeAsc, 1);
    assert_ne!(ch_lo0.seq_id, ch_lo1.seq_id, "{label}: charge_asc dup");
    assert!(ch_lo0.biophysics.net_charge_ph74 <= -150.0, "{label}");
    assert!(
        ch_lo0.biophysics.net_charge_ph74 <= ch_lo1.biophysics.net_charge_ph74,
        "{label}"
    );

    let a0 = fetch_one(FilterSortOrder::A280Desc, 0);
    let a1 = fetch_one(FilterSortOrder::A280Desc, 1);
    assert_ne!(a0.seq_id, a1.seq_id, "{label}: a280_01pct_desc dup");
    assert!(a0.biophysics.a280_01pct >= 8.5, "{label}");
    assert!(
        a0.biophysics.a280_01pct >= a1.biophysics.a280_01pct,
        "{label}"
    );
}

#[test]
fn test_multikey_and_federated_cross_page_exact_monotonicity() {
    let fx = &*SORT_ORACLE_FIXTURE;
    // 1. Multi-key Exact Phase-1 chains verified against independent `oracle_multikey_page` + pairwise monotonicity
    for (svc, rows, chain_str) in [
        (
            &fx.bio_pvovf1_svc,
            &fx.bio_pvovf1_rows,
            "longest_idr_desc,len_asc",
        ),
        (
            &fx.bio_legacy_svc,
            &fx.bio_legacy_rows,
            "longest_idr_desc,len_asc",
        ),
        (
            &fx.bio_pvovf1_svc,
            &fx.bio_pvovf1_rows,
            "tm_helices_asc,len_desc",
        ),
        (
            &fx.bio_legacy_svc,
            &fx.bio_legacy_rows,
            "tm_helices_asc,len_desc",
        ),
        (&fx.p3d_fl_svc, &fx.p3d_fl_rows, "plddt_desc,len_asc"),
        (&fx.p3d_slice_svc, &fx.p3d_slice_rows, "plddt_desc,len_asc"),
        (&fx.p3d_fl_svc, &fx.p3d_fl_rows, "resolution_asc,len_asc"),
        (&fx.p3d_fl_svc, &fx.p3d_fl_rows, "hinge_rmsd_desc,len_desc"),
    ] {
        let chain = FilterSortChain::parse_str(chain_str).expect("parse chain");
        let p = 3u16;
        let mut concat = Vec::new();
        concat.extend(fetch_multikey_page(svc, chain, 0, p));
        concat.extend(fetch_multikey_page(svc, chain, u64::from(p), p));
        concat.extend(fetch_multikey_page(svc, chain, 2 * u64::from(p), p));
        let full_3p = fetch_multikey_page(svc, chain, 0, p * 3);
        let expected_3p = oracle_multikey_page(rows, chain, 0, p * 3);
        assert_eq!(
            concat, full_3p,
            "multi-key cross-page concat mismatch for `{chain_str}`"
        );
        assert_eq!(
            full_3p, expected_3p,
            "multi-key ground-truth oracle mismatch for `{chain_str}`"
        );
        for w in full_3p.windows(2) {
            assert_ne!(w[0], w[1], "duplicate seq_id in `{chain_str}`");
            let ord = cmp_phase1_keys(&rows[w[0] as usize], &rows[w[1] as usize], chain.as_slice())
                .then_with(|| w[0].cmp(&w[1]));
            assert_eq!(
                ord,
                Ordering::Less,
                "non-monotonic multi-key order for `{chain_str}`: {} before {}",
                w[0],
                w[1]
            );
        }
    }

    // 2. Multi-key Two-Stage Continuous-f32 tie-band-expanded equivalence (`mw_desc,len_asc`, etc.)
    for (label, svc, rows) in [
        ("PVOVF1", &fx.bio_pvovf1_svc, &fx.bio_pvovf1_rows),
        ("legacy", &fx.bio_legacy_svc, &fx.bio_legacy_rows),
    ] {
        for chain_str in [
            "mw_desc,len_asc",
            "gravy_desc,len_asc",
            "charge_desc,len_asc",
        ] {
            let chain = FilterSortChain::parse_str(chain_str).expect("parse cont chain");
            for (offset, limit) in [(0u64, 4u16), (4, 4), (8, 4), (0, 12)] {
                let got = fetch_multikey_page(svc, chain, offset, limit);
                let expected = oracle_multikey_page(rows, chain, offset, limit);
                assert_eq!(
                    got, expected,
                    "{label}: multi-key continuous-f32 tie-band oracle mismatch for `{chain_str}` off={offset} lim={limit}"
                );
                for w in got.windows(2) {
                    assert_ne!(w[0], w[1], "{label}: duplicate in `{chain_str}`");
                    let ord =
                        cmp_exact_f32_chain(&rows[w[0] as usize], &rows[w[1] as usize], chain)
                            .then_with(|| w[0].cmp(&w[1]));
                    assert_eq!(
                        ord,
                        Ordering::Less,
                        "{label}: non-monotonic within-page `{chain_str}`"
                    );
                }
            }
        }
        assert_distinct_overflow_cross_page(label, svc);
    }
}

fn fetch_federated_triple(
    roster: &[(&str, VaultService<LocalMmapStorage>)],
    sort: FilterSortOrder,
    offset: u64,
    limit: u16,
) -> Vec<(String, u32, String)> {
    let page = FilterPageRequest {
        offset,
        limit,
        sort_chain: FilterSortChain::from_single(sort),
        projection: FilterRecordProjection {
            biophysics: FilterBiophysicsMode::ExactResidueDecode,
            ..FilterRecordProjection::FULL
        },
        ..FilterPageRequest::default()
    };
    let spec = MetadataFilterSpec::new(FilterExpr::All).with_page(page);
    let sum = federated_filter_metadata_with_summary(roster, &spec).expect("fed sum");
    let mat = federated_materialize_filtered_seq_page(roster, &spec, page).expect("fed mat");
    let fasta = federated_export_filtered_fasta(roster, &spec, page).expect("fed fasta");
    let sum_triples: Vec<(String, u32, String)> = sum
        .records
        .iter()
        .map(|r| {
            (
                r.vault.clone().unwrap_or_default(),
                r.seq_id.get(),
                r.accession.clone(),
            )
        })
        .collect();
    let mat_triples: Vec<(String, u32, String)> = mat
        .iter()
        .map(|r| {
            (
                r.vault.clone().unwrap_or_default(),
                r.seq_id.get(),
                r.accession.clone(),
            )
        })
        .collect();
    assert_eq!(
        sum_triples, mat_triples,
        "fed summary vs materialize mismatch for {sort:?} off={offset} lim={limit}"
    );
    let fasta_accs = parse_fasta_accessions(&fasta);
    let sum_accs: Vec<String> = sum_triples.iter().map(|(_, _, a)| a.clone()).collect();
    assert_eq!(
        fasta_accs, sum_accs,
        "fed FASTA accession order mismatch for {sort:?} off={offset} lim={limit}"
    );
    sum_triples
}

fn assert_federated_p3d_missing_last(
    fx: &SortOracleFixture,
    sort: FilterSortOrder,
    triples: &[(String, u32, String)],
) {
    let mut seen_missing = false;
    for (v_name, sid, _) in triples {
        let rows = if v_name == "p3d_fl" {
            &fx.p3d_fl_rows
        } else {
            &fx.bio_pvovf1_rows
        };
        let r = &rows[*sid as usize];
        let has_val = if sort == FilterSortOrder::PlddtDesc {
            r.p3d_best_plddt.is_some()
        } else {
            r.p3d_best_res_h.is_some()
        };
        if has_val {
            assert!(
                !seen_missing,
                "federated {sort:?}: present 3D metric appeared after missing-3D row"
            );
        } else {
            seen_missing = true;
        }
    }
}

fn assert_federated_continuous_f32_tie_bands(
    fx: &SortOracleFixture,
    roster: &[(&str, VaultService<LocalMmapStorage>)],
    oracle_vaults: &[(&str, &[SortOracleRow])],
) {
    for sort in [
        FilterSortOrder::MwDesc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::GravyDesc,
        FilterSortOrder::ProPctDesc,
    ] {
        let chain = FilterSortChain::from_single(sort);
        for (offset, limit) in [(0u64, 4u16), (4, 4), (8, 4), (0, 12)] {
            let got = fetch_federated_triple(roster, sort, offset, limit);
            let expected = oracle_federated_page(oracle_vaults, chain, offset, limit);
            assert_eq!(
                got, expected,
                "federated continuous-f32 tie-band oracle mismatch for {sort:?} off={offset} lim={limit}"
            );
            for w in got.windows(2) {
                assert_ne!((&w[0].0, w[0].1), (&w[1].0, w[1].1), "fed dup {sort:?}");
                let lookup = |v: &str, sid: u32| -> (usize, &SortOracleRow) {
                    if v == "bio_ovf" {
                        (0, &fx.bio_pvovf1_rows[sid as usize])
                    } else {
                        (1, &fx.p3d_fl_rows[sid as usize])
                    }
                };
                let (va, ra) = lookup(&w[0].0, w[0].1);
                let (vb, rb) = lookup(&w[1].0, w[1].1);
                let ord = cmp_exact_f32_field(ra, rb, sort)
                    .then_with(|| va.cmp(&vb))
                    .then_with(|| ra.seq_id.cmp(&rb.seq_id));
                assert_eq!(
                    ord,
                    Ordering::Less,
                    "federated within-page exact-f32 non-monotonic for {sort:?}"
                );
            }
        }
    }
}

#[test]
fn test_federated_cross_page_and_asymmetric_pdom_additivity() {
    let fx = &*SORT_ORACLE_FIXTURE;
    let roster = [
        ("bio_ovf", fx.bio_pvovf1_svc.clone()),
        ("p3d_fl", fx.p3d_fl_svc.clone()),
    ];
    let oracle_vaults: [(&str, &[SortOracleRow]); 2] = [
        ("bio_ovf", &fx.bio_pvovf1_rows),
        ("p3d_fl", &fx.p3d_fl_rows),
    ];

    // 3a. 2-vault federated Exact Phase-1 orders against independent 2-vault oracle + FASTA order + missing-3D last
    for sort in [
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::CentroidLenAsc,
        FilterSortOrder::CovAsc,
        FilterSortOrder::PlddtDesc,
        FilterSortOrder::ResolutionAsc,
    ] {
        let p = 4u16;
        let mut concat = Vec::new();
        concat.extend(fetch_federated_triple(&roster, sort, 0, p));
        concat.extend(fetch_federated_triple(&roster, sort, u64::from(p), p));
        concat.extend(fetch_federated_triple(&roster, sort, 2 * u64::from(p), p));
        let full_3p = fetch_federated_triple(&roster, sort, 0, p * 3);
        let expected_3p =
            oracle_federated_page(&oracle_vaults, FilterSortChain::from_single(sort), 0, p * 3);
        assert_eq!(
            concat, full_3p,
            "federated exact cross-page concat mismatch for {sort:?}"
        );
        assert_eq!(
            full_3p, expected_3p,
            "federated exact ground-truth oracle mismatch for {sort:?}"
        );
        if matches!(
            sort,
            FilterSortOrder::PlddtDesc | FilterSortOrder::ResolutionAsc
        ) {
            assert_federated_p3d_missing_last(fx, sort, &full_3p);
        }
    }

    // 3b. 2-vault federated Two-Stage Continuous-f32 tie-band-expanded equivalence across all 3 APIs
    assert_federated_continuous_f32_tie_bands(fx, &roster, &oracle_vaults);

    // 4. Positive `arch` + `motif` exact additivity across asymmetric `.pdom` + unannotated roster
    let asym = [
        ("pfam", fx.fed_pfam_svc.clone()),
        ("unann", fx.fed_unann_svc.clone()),
    ];
    for q in [
        "motif = 'C-K-C-K'",
        "arch = 'PF00017~PF00069'",
        "arch IN ('PF00017~PF00069', 'PF00999')",
    ] {
        let expr = FilterExpr::parse(q).expect("parse");
        let fed =
            federated_filter_metadata_with_summary(&asym, &MetadataFilterSpec::new(expr.clone()))
                .expect("fed");
        let c1 = fx
            .fed_pfam_svc
            .evaluate_filter_expr(&expr)
            .expect("c1")
            .len();
        let c2 = if q.contains("arch") {
            assert!(
                fx.fed_unann_svc.evaluate_filter_expr(&expr).is_err(),
                "unannotated vault without .pdom/families must fail closed on standalone `{q}`"
            );
            0
        } else {
            fx.fed_unann_svc
                .evaluate_filter_expr(&expr)
                .expect("c2")
                .len()
        };
        assert_eq!(
            fed.matched_seq_count,
            c1 + c2,
            "asymmetric additivity failed for `{q}`"
        );
    }
}

fn assert_dsl_hardening_r2_projection_and_exact_dto(fx: &SortOracleFixture) {
    // 3. Projection independence: `SELECT sequence` does NOT switch Quantized biophysics to Exact
    let mut catalog = crate::service::VaultCatalog::new("bio", fx.bio_pvovf1_svc.clone());
    catalog.insert_named_vault("bio", fx.bio_pvovf1_svc.clone());
    let out_no_seq = catalog
        .execute_query_statement(
            "FROM bio WHERE len >= 1 ORDER BY gravy_asc LIMIT 10 SELECT accession, gravy",
            crate::service::QueryStatementExecOptions::default(),
        )
        .expect("exec no seq");
    let out_with_seq = catalog
        .execute_query_statement(
            "FROM bio WHERE len >= 1 ORDER BY gravy_asc LIMIT 10 SELECT accession, gravy, sequence",
            crate::service::QueryStatementExecOptions::default(),
        )
        .expect("exec with seq");
    match (out_no_seq, out_with_seq) {
        (
            crate::service::QueryStatementOutcome::Vaults(a),
            crate::service::QueryStatementOutcome::Vaults(b),
        ) => {
            assert!(a.sequences.is_none());
            assert_eq!(
                b.sequences.as_ref().map(Vec::len),
                Some(b.summary.records.len()),
                "SELECT sequence must populate sequences"
            );
            let ga: Vec<f32> = a
                .summary
                .records
                .iter()
                .map(|r| r.biophysics.gravy)
                .collect();
            let gb: Vec<f32> = b
                .summary
                .records
                .iter()
                .map(|r| r.biophysics.gravy)
                .collect();
            assert_eq!(
                ga, gb,
                "SELECT sequence must not alter Quantized gravy values"
            );
        }
        _ => panic!("expected Vaults outcomes"),
    }

    // 4. Exact mode DTO consistency across continuous floats + cys_pct/pro_pct
    for (q, check) in [
        (
            "gravy > 0.123",
            Box::new(|b: &BiophysicsSummaryDto| b.gravy > 0.123)
                as Box<dyn Fn(&BiophysicsSummaryDto) -> bool>,
        ),
        ("pi >= 5.05", Box::new(|b| b.pi >= 5.05)),
        ("fcr <= 0.253", Box::new(|b| b.fcr <= 0.253)),
        ("a280_01pct >= 0.51", Box::new(|b| b.a280_01pct >= 0.51)),
        ("charge >= 1.2", Box::new(|b| b.net_charge_ph74 >= 1.2)),
        ("cys_pct >= 1.5", Box::new(|b| b.cys_pct >= 1.5)),
        ("pro_pct >= 5.5", Box::new(|b| b.pro_pct >= 5.5)),
    ] {
        let expr = FilterExpr::parse(q).expect(q);
        let res = fx
            .bio_pvovf1_svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(expr).with_page(
                    FilterPageRequest::new(0, 64, FilterSortOrder::SeqIdAsc)
                        .with_float_precision(FilterFloatPrecision::Exact),
                ),
            )
            .expect(q);
        for rec in &res.summary.records {
            assert!(
                check(&rec.biophysics),
                "Exact DTO failed `{q}`: {:?}",
                rec.biophysics
            );
        }
    }
}

fn assert_dsl_hardening_r2_mixed_federated_and_exact_budget(fx: &SortOracleFixture) {
    // 5. Mixed PVOVF1 + legacy pre-PVOVF1 federated sorts in BOTH Quantized and Exact
    let mixed = [
        ("pvovf1", fx.bio_pvovf1_svc.clone()),
        ("legacy", fx.bio_legacy_svc.clone()),
    ];
    for sort in [
        FilterSortOrder::CysPctDesc,
        FilterSortOrder::ProPctDesc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::A280Desc,
        FilterSortOrder::GravyAsc,
    ] {
        for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
            let p1 = federated_filter_metadata_with_summary(
                &mixed,
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 4, sort).with_float_precision(fp)),
            )
            .expect("mixed p1")
            .records;
            let p2 = federated_filter_metadata_with_summary(
                &mixed,
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(4, 4, sort).with_float_precision(fp)),
            )
            .expect("mixed p2")
            .records;
            let p12 = federated_filter_metadata_with_summary(
                &mixed,
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 8, sort).with_float_precision(fp)),
            )
            .expect("mixed p12")
            .records;
            let mut concat: Vec<(Option<String>, u32)> = p1
                .iter()
                .map(|r| (r.vault.clone(), r.seq_id.get()))
                .collect();
            concat.extend(p2.iter().map(|r| (r.vault.clone(), r.seq_id.get())));
            let full: Vec<(Option<String>, u32)> = p12
                .iter()
                .map(|r| (r.vault.clone(), r.seq_id.get()))
                .collect();
            assert_eq!(
                concat, full,
                "mixed PVOVF1+legacy federated concat failed for sort={sort:?} fp={fp:?}"
            );
        }
    }

    // 6. Fail-closed QueryBudgetScope budget-exceeded check in Exact mode (never downgrades to Quantized)
    {
        use pvault_storage::config::{PvaultResourceConfig, QueryBudgetScope};
        let cap = PvaultResourceConfig::global()
            .query
            .max_exact_scan_candidates
            .get()
            .get() as u64;
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(cap, 0);
        let err = fx
            .bio_pvovf1_svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All).with_page(
                    FilterPageRequest::new(0, 5, FilterSortOrder::GravyAsc)
                        .with_float_precision(FilterFloatPrecision::Exact),
                ),
            )
            .expect_err("Exact sort must fail closed when QueryBudgetScope exact_scan_candidates is exhausted");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("exact") || msg.contains("budget") || msg.contains("candidates"),
            "unexpected Exact budget error message: {msg}"
        );
    }
}

#[test]
fn test_dsl_hardening_r2_quantized_pvovf1_saturation_exact_dto_and_projection_independence() {
    let fx = &*SORT_ORACLE_FIXTURE;

    // 1. Quantized PVOVF1 saturation boundary queries (`SortDomainBounds` preserves sentinel bin)
    for (where_q, sort) in [
        ("a280_01pct <= 5.09", FilterSortOrder::A280Desc),
        ("charge <= 63.4", FilterSortOrder::ChargeDesc),
        ("charge >= -63.4", FilterSortOrder::ChargeAsc),
        ("gravy >= 0.059", FilterSortOrder::GravyAsc),
    ] {
        let expr = FilterExpr::parse(where_q).expect(where_q);
        for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
            let req = FilterPageRequest::new(0, 256, sort).with_float_precision(fp);
            let spec = MetadataFilterSpec::new(expr.clone()).with_page(req);
            let res = fx
                .bio_pvovf1_svc
                .filter_metadata_with_summary(&spec)
                .expect("filter_metadata_with_summary");
            let bm = fx
                .bio_pvovf1_svc
                .evaluate_filter_expr_with_precision(&expr, fp)
                .expect("eval");
            assert_eq!(
                res.summary.records.len() as u64,
                bm.len(),
                "SortDomainBounds dropped matching rows for `{where_q}` sort={sort:?} fp={fp:?}"
            );
            let p1 = fx
                .bio_pvovf1_svc
                .filter_metadata_with_summary(
                    &MetadataFilterSpec::new(expr.clone())
                        .with_page(FilterPageRequest::new(0, 3, sort).with_float_precision(fp)),
                )
                .expect("p1")
                .summary
                .records;
            let p2 = fx
                .bio_pvovf1_svc
                .filter_metadata_with_summary(
                    &MetadataFilterSpec::new(expr.clone())
                        .with_page(FilterPageRequest::new(3, 3, sort).with_float_precision(fp)),
                )
                .expect("p2")
                .summary
                .records;
            let p12 = fx
                .bio_pvovf1_svc
                .filter_metadata_with_summary(
                    &MetadataFilterSpec::new(expr.clone())
                        .with_page(FilterPageRequest::new(0, 6, sort).with_float_precision(fp)),
                )
                .expect("p12")
                .summary
                .records;
            let mut concat: Vec<u32> = p1.iter().map(|r| r.seq_id.get()).collect();
            concat.extend(p2.iter().map(|r| r.seq_id.get()));
            let full: Vec<u32> = p12.iter().map(|r| r.seq_id.get()).collect();
            assert_eq!(
                concat, full,
                "cross-page mismatch for `{where_q}` sort={sort:?} fp={fp:?}"
            );
        }
    }

    // 2. `longest_idr > 255` exact u16 DTO display without u8 clamping to 255
    let idr_expr = FilterExpr::parse("longest_idr > 255").expect("longest_idr > 255");
    let idr_res = fx
        .bio_pvovf1_svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(idr_expr).with_page(
            FilterPageRequest::new(0, 16, FilterSortOrder::LongestIdrDesc),
        ))
        .expect("longest_idr > 255");
    assert!(
        !idr_res.summary.records.is_empty(),
        "biological extremes fixture must contain longest_idr > 255"
    );
    for rec in &idr_res.summary.records {
        assert!(
            rec.biophysics.longest_idr > 255,
            "DTO longest_idr must report exact u16 > 255, got {}",
            rec.biophysics.longest_idr
        );
    }

    assert_dsl_hardening_r2_projection_and_exact_dto(fx);
    assert_dsl_hardening_r2_mixed_federated_and_exact_budget(fx);
}

fn build_r1_review_legacy_vs_pvovf1_vaults(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
) {
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::writer::VaultWriter;
    use std::fmt::Write as _;
    use std::io::Cursor;

    // 1. Legacy pre-PVOVF1 vault with >= 6 sentinel rows for +charge (+65 > +63.5), -charge (-65), and high A280 (> 5.10)
    let mut legacy_sto = String::from("# STOCKHOLM 1.0\n#=GF ID LEG_FAM\n#=GF AC PF90001.1\n");
    let pos_65 = format!("{}{}", "K".repeat(66), "A".repeat(34)); // charge ~ +65.9 (sentinel 255)
    let neg_65 = format!("{}{}", "D".repeat(66), "A".repeat(34)); // charge ~ -66.0 (sentinel 1)
    let high_a280_leg = format!("{}{}", "W".repeat(15), "A".repeat(85)); // a280 ~ 8.0 (sentinel 255)
    for i in 0..6 {
        let _ = writeln!(legacy_sto, "LEG_POS_{i}/1-100 {pos_65}");
        let _ = writeln!(legacy_sto, "LEG_NEG_{i}/1-100 {neg_65}");
        let _ = writeln!(legacy_sto, "LEG_A280_{i}/1-100 {high_a280_leg}");
    }
    legacy_sto.push_str("//\n");
    let legacy_raw_path = dir.join("r1_legacy_raw.pvault");
    let legacy_path = dir.join("r1_legacy.pvault");
    let mut w_leg = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(legacy_sto.as_bytes()), |c| w_leg.add_cluster(c))
        .expect("parse legacy sto");
    w_leg.finish(&legacy_raw_path).expect("finish legacy");
    pvault_test_utils::extremes_fixture::strip_pvovf1_tail(&legacy_raw_path, &legacy_path)
        .expect("strip pvovf1");
    let legacy_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&legacy_path).expect("mmap leg"))
            .expect("open leg"),
    ));

    // 2. PVOVF1 vault with strictly MORE extreme values (+100 charge, -100 charge, A280 ~ 20.0)
    let mut pvovf_sto = String::from("# STOCKHOLM 1.0\n#=GF ID OVF_FAM\n#=GF AC PF90002.1\n");
    let pos_100 = "K".repeat(100);
    let neg_100 = "D".repeat(100);
    let high_a280_ovf = format!("{}{}", "W".repeat(55), "A".repeat(45));
    for i in 0..6 {
        let _ = writeln!(pvovf_sto, "OVF_POS_{i}/1-100 {pos_100}");
        let _ = writeln!(pvovf_sto, "OVF_NEG_{i}/1-100 {neg_100}");
        let _ = writeln!(pvovf_sto, "OVF_A280_{i}/1-100 {high_a280_ovf}");
    }
    pvovf_sto.push_str("//\n");
    let pvovf_path = dir.join("r1_pvovf1.pvault");
    let mut w_ovf = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pvovf_sto.as_bytes()), |c| w_ovf.add_cluster(c))
        .expect("parse pvovf sto");
    w_ovf.finish(&pvovf_path).expect("finish pvovf");
    let pvovf_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pvovf_path).expect("mmap ovf"))
            .expect("open ovf"),
    ));

    // 3. Vault for sign-preserving `CysPct` bin 1 (`0.10%` = 10 bp vs `0.20%` = 20 bp) OR Top-K regression
    let mut cys_sto = String::from("# STOCKHOLM 1.0\n#=GF ID CYS_FAM1\n#=GF AC PF90003.1\n");
    let cys_10bp = format!("C{}", "A".repeat(999)); // 1/1000 = 0.10% = 10 bp (cys_pct_q == 1)
    let cys_20bp = format!("C{}", "A".repeat(499)); // 1/500  = 0.20% = 20 bp (cys_pct_q == 1)
    cys_sto.push_str("#=GS CYS_10BP/1-1000 DE Tax=Homo sapiens TaxID=9606\n");
    let _ = writeln!(cys_sto, "CYS_10BP/1-1000 {cys_10bp}");
    cys_sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID CYS_FAM2\n#=GF AC PF90004.1\n");
    for i in 0..6 {
        let _ = writeln!(
            cys_sto,
            "#=GS CYS_20BP_{i}/1-500 DE Tax=Mus musculus TaxID=10090"
        );
        let _ = writeln!(cys_sto, "CYS_20BP_{i}/1-500 {cys_20bp}");
    }
    cys_sto.push_str("//\n");
    let cys_path = dir.join("r1_cys_or.pvault");
    let mut w_cys = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(cys_sto.as_bytes()), |c| w_cys.add_cluster(c))
        .expect("parse cys sto");
    w_cys.finish(&cys_path).expect("finish cys");
    let cys_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&cys_path).expect("mmap cys")).expect("open cys"),
    ));
    (legacy_svc, pvovf_svc, cys_svc)
}

fn assert_r1_review_a280_asc_and_cys_pct_or_topk(
    roster: &[(&str, VaultService<LocalMmapStorage>)],
    cys_svc: &VaultService<LocalMmapStorage>,
) {
    use crate::dsl::FilterHistogramPolicy;

    // Also verify A280Asc over sentinel-only subset (`a280 >= 5.10`): legacy 8.0 vs PVOVF1 20.0 -> legacy 8.0 comes first,
    // and cross-page pagination is exact across all 12 rows.
    let a280_expr = FilterExpr::parse("a280_01pct >= 5.10").expect("a280_01pct >= 5.10");
    let a1 = federated_filter_metadata_with_summary(
        roster,
        &MetadataFilterSpec::new(a280_expr.clone()).with_page(
            FilterPageRequest::new(0, 5, FilterSortOrder::A280Asc)
                .with_float_precision(FilterFloatPrecision::Exact),
        ),
    )
    .expect("a1")
    .records;
    let a2 = federated_filter_metadata_with_summary(
        roster,
        &MetadataFilterSpec::new(a280_expr.clone()).with_page(
            FilterPageRequest::new(5, 5, FilterSortOrder::A280Asc)
                .with_float_precision(FilterFloatPrecision::Exact),
        ),
    )
    .expect("a2")
    .records;
    let a12 = federated_filter_metadata_with_summary(
        roster,
        &MetadataFilterSpec::new(a280_expr).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::A280Asc)
                .with_float_precision(FilterFloatPrecision::Exact),
        ),
    )
    .expect("a12")
    .records;
    let mut a_concat: Vec<String> = a1.iter().map(|r| r.accession.clone()).collect();
    a_concat.extend(a2.iter().map(|r| r.accession.clone()));
    let a_full: Vec<String> = a12.iter().map(|r| r.accession.clone()).collect();
    assert_eq!(a_concat, a_full);
    assert!(a1.iter().all(|r| r.accession.starts_with("LEG_A280_")));

    // 2. OR Top-K pushdown with `cys_pct > 0.0` (bin 1: 10 bp) vs `tax_id = 10090` (20 bp) MUST NOT prune 10 bp branch!
    let or_expr = FilterExpr::parse("(cys_pct > 0.0 AND tax_id = 9606) OR (tax_id = 10090)")
        .expect("parse or cys_pct");
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let req = FilterPageRequest::new(0, 3, FilterSortOrder::CysPctAsc)
            .with_histograms(FilterHistogramPolicy::SkipHistograms)
            .with_float_precision(fp);
        let page = cys_svc
            .materialize_filtered_seq_page_for_expr(&or_expr, req)
            .expect("materialize OR Top-K cys_pct_asc");
        assert_eq!(
            page.first().map(|r| r.accession.as_str()),
            Some("CYS_10BP/1-1000"),
            "OR Top-K cys_pct_asc pruned 0.10% (10 bp) bin-1 sequence under {fp:?}: {:?}",
            page.iter().map(|r| &r.accession).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_dsl_hardening_r2_r1_review_legacy_sentinel_upper_bound_and_cys_pct_or_topk() {
    let tmp = TempDir::new().expect("tempdir");
    let (legacy_svc, pvovf_svc, cys_svc) = build_r1_review_legacy_vs_pvovf1_vaults(tmp.path());
    assert!(
        legacy_svc
            .reader()
            .index_view()
            .soa_biophys()
            .expect("soa")
            .overflow()
            .is_none(),
        "legacy vault must lack PVOVF1"
    );
    let roster = [("legacy", legacy_svc), ("pvovf1", pvovf_svc)];

    // 1. Legacy sentinel rows (>= offset + limit) MUST NOT prune strictly better PVOVF1 rows in Exact mode
    for (sort, expected_prefix) in [
        (FilterSortOrder::ChargeDesc, "OVF_POS_"),
        (FilterSortOrder::ChargeAsc, "OVF_NEG_"),
        (FilterSortOrder::A280Desc, "OVF_A280_"),
    ] {
        let p1 = federated_filter_metadata_with_summary(
            &roster,
            &MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest::new(0, 5, sort)
                    .with_float_precision(FilterFloatPrecision::Exact),
            ),
        )
        .expect("p1")
        .records;
        assert_eq!(p1.len(), 5);
        for rec in &p1 {
            assert!(
                rec.accession.starts_with(expected_prefix),
                "sort={sort:?} dropped PVOVF1 extreme rows; got {}",
                rec.accession
            );
        }
        let p2 = federated_filter_metadata_with_summary(
            &roster,
            &MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest::new(5, 5, sort)
                    .with_float_precision(FilterFloatPrecision::Exact),
            ),
        )
        .expect("p2")
        .records;
        let p12 = federated_filter_metadata_with_summary(
            &roster,
            &MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest::new(0, 10, sort)
                    .with_float_precision(FilterFloatPrecision::Exact),
            ),
        )
        .expect("p12")
        .records;
        let mut concat: Vec<String> = p1.iter().map(|r| r.accession.clone()).collect();
        concat.extend(p2.iter().map(|r| r.accession.clone()));
        let full: Vec<String> = p12.iter().map(|r| r.accession.clone()).collect();
        assert_eq!(
            concat, full,
            "Exact legacy+PVOVF1 cross-page concat mismatch for {sort:?}"
        );
    }

    assert_r1_review_a280_asc_and_cys_pct_or_topk(&roster, &cys_svc);
}

fn build_divergent_mw_sort_vaults(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
) {
    use pvault_core::types::{EntropyBin, Residue, SequenceTermini, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let to_res = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let make_delta = |acc: &str, cent_len: u16, seq: &str| {
        let r = to_res(seq);
        let len = u16::try_from(r.len()).expect("len");
        let mut m = IngestMember::aligned_member(
            acc.to_owned(),
            "div".to_owned(),
            None,
            len,
            45,
            95,
            pvault_core::types::SequenceDelta {
                start_pos: 0,
                ops: vec![pvault_core::types::DeltaOp::Delete {
                    len: std::num::NonZeroU16::new(cent_len).expect("non-zero"),
                }],
            },
        )
        .with_termini(SequenceTermini::BOTH_INTACT);
        m.n_prefix = r;
        m
    };

    let build_one = |path: &std::path::Path, tag: &str, extra_trp: usize| {
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let cent = "A".repeat(250);
        let cent_r = to_res(&cent);
        let gly_m = "G".repeat(250);
        let trp_m = format!(
            "{}{}",
            "W".repeat(120 + extra_trp),
            "A".repeat(130 - extra_trp)
        );
        let arg_m = format!(
            "{}{}",
            "R".repeat(120 + extra_trp),
            "G".repeat(130 - extra_trp)
        );
        let glu_m = format!(
            "{}{}",
            "E".repeat(120 + extra_trp),
            "S".repeat(130 - extra_trp)
        );
        writer
            .add_cluster(IngestCluster {
                family_accession: format!("PF88{tag}01"),
                family_id_name: format!("MW_DIV_{tag}"),
                col_entropy_bins: vec![EntropyBin::Conserved; cent_r.len()],
                centroid: cent_r,
                members: vec![
                    IngestMember::centroid(format!("{tag}_ALA_CENT"), "c".to_owned(), None, 250),
                    make_delta(&format!("{tag}_GLY_250"), 250, &gly_m),
                    make_delta(&format!("{tag}_TRP_250"), 250, &trp_m),
                    make_delta(&format!("{tag}_ARG_250"), 250, &arg_m),
                    make_delta(&format!("{tag}_GLU_250"), 250, &glu_m),
                ],
            })
            .expect("cluster");
        for (i, seq) in [
            ("SING_250_Y", "Y".repeat(250)),
            ("SING_250_S", "S".repeat(250)),
            ("SING_300_V", "V".repeat(300)),
            ("SING_OVF", "W".repeat(3600 + extra_trp)),
        ]
        .into_iter()
        .enumerate()
        {
            let r = to_res(&seq.1);
            let len = u16::try_from(r.len()).expect("len");
            writer
                .add_cluster(IngestCluster {
                    family_accession: format!("PF88{tag}1{i}"),
                    family_id_name: format!("S_{tag}_{i}"),
                    col_entropy_bins: vec![EntropyBin::Conserved; r.len()],
                    centroid: r,
                    members: vec![IngestMember::centroid(
                        format!("{tag}_{}", seq.0),
                        "s".to_owned(),
                        None,
                        len,
                    )],
                })
                .expect("singleton");
        }
        writer.finish(path).expect("finish");
    };

    let p_ovf = dir.join("mw_sort_pvovf1.pvault");
    let p_leg_raw = dir.join("mw_sort_legacy_raw.pvault");
    let p_leg = dir.join("mw_sort_legacy.pvault");
    build_one(&p_ovf, "OVF", 5);
    build_one(&p_leg_raw, "LEG", 12);
    pvault_test_utils::extremes_fixture::strip_pvovf1_tail(&p_leg_raw, &p_leg).expect("strip");

    let svc_ovf = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&p_ovf).expect("mmap ovf")).expect("open ovf"),
    ));
    let svc_leg = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&p_leg).expect("mmap leg")).expect("open leg"),
    ));
    (svc_ovf, svc_leg)
}

fn assert_single_vault_exact_mw_chains(
    label: &str,
    svc: &VaultService<LocalMmapStorage>,
    chains: &[FilterSortChain],
) {
    for &chain in chains {
        let fetch = |off: u64, lim: u16| {
            svc.filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All).with_page(
                    FilterPageRequest::new(off, lim, chain.primary())
                        .with_sort_chain(chain)
                        .with_float_precision(FilterFloatPrecision::Exact),
                ),
            )
            .expect("single exact mw")
            .summary
            .records
        };
        let p_full = fetch(0, 64);
        for w in p_full.windows(2) {
            assert!(
                chain.compare_records(&w[0], &w[1]) != Ordering::Greater,
                "{label}: unsorted pair for chain={chain}: {:?} vs {:?}",
                w[0].biophysics.mw_da,
                w[1].biophysics.mw_da
            );
        }
        let mut concat: Vec<u32> = fetch(0, 4).iter().map(|r| r.seq_id.get()).collect();
        concat.extend(fetch(4, 4).iter().map(|r| r.seq_id.get()));
        let expected: Vec<u32> = p_full.iter().take(8).map(|r| r.seq_id.get()).collect();
        assert_eq!(
            concat, expected,
            "{label}: pagination concat failed for {chain}"
        );
    }
}

fn assert_federated_exact_mw_chains(
    roster: &[(&str, VaultService<LocalMmapStorage>)],
    chains: &[FilterSortChain],
) {
    for &chain in chains {
        let fetch = |off: u64, lim: u16| {
            federated_filter_metadata_with_summary(
                roster,
                &MetadataFilterSpec::new(FilterExpr::All).with_page(
                    FilterPageRequest::new(off, lim, chain.primary())
                        .with_sort_chain(chain)
                        .with_float_precision(FilterFloatPrecision::Exact),
                ),
            )
            .expect("fed exact mw")
            .records
        };
        let full = fetch(0, 64);
        for w in full.windows(2) {
            assert!(
                chain.compare_records(&w[0], &w[1]) != Ordering::Greater,
                "federated unsorted pair for {chain}: ({:?}, {}) vs ({:?}, {})",
                w[0].vault,
                w[0].biophysics.mw_da,
                w[1].vault,
                w[1].biophysics.mw_da
            );
        }
        let mut concat: Vec<(Option<String>, u32)> = fetch(0, 5)
            .iter()
            .map(|r| (r.vault.clone(), r.seq_id.get()))
            .collect();
        concat.extend(
            fetch(5, 5)
                .iter()
                .map(|r| (r.vault.clone(), r.seq_id.get())),
        );
        let expected: Vec<(Option<String>, u32)> = full
            .iter()
            .take(10)
            .map(|r| (r.vault.clone(), r.seq_id.get()))
            .collect();
        assert_eq!(
            concat, expected,
            "federated pagination concat failed for {chain}"
        );
    }
}

#[test]
fn test_mw_precision_exact_sort_divergent_cluster_single_federated_multikey_structures_and_budget()
{
    use pvault_storage::config::{PvaultResourceConfig, QueryBudgetScope};

    let tmp = TempDir::new().expect("tempdir");
    let (svc_ovf, svc_leg) = build_divergent_mw_sort_vaults(tmp.path());
    let chains = [
        FilterSortChain::from_single(FilterSortOrder::MwAsc),
        FilterSortChain::from_single(FilterSortOrder::MwDesc),
        FilterSortChain::parse_str("len DESC, mw ASC").expect("chain 1"),
        FilterSortChain::parse_str("mw DESC, pi ASC").expect("chain 2"),
        FilterSortChain::parse_str("pi ASC, mw DESC").expect("chain 3"),
    ];

    assert_single_vault_exact_mw_chains("pvovf1", &svc_ovf, &chains);
    assert_single_vault_exact_mw_chains("legacy", &svc_leg, &chains);

    let roster = [("a_ovf", svc_ovf.clone()), ("b_leg", svc_leg)];
    assert_federated_exact_mw_chains(&roster, &chains);

    // FROM structures (`select_sorted_p3d_chain_ids`) Exact MW monotonicity & pagination parity
    let fx = &*SORT_ORACLE_FIXTURE;
    let p3d = fx.p3d_fl_svc.structure_vault().expect("p3d");
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).expect("num_chains");
    let all_chains: RoaringBitmap = (0..num_chains).collect();
    for &chain in &[
        FilterSortChain::from_single(FilterSortOrder::MwAsc),
        FilterSortChain::from_single(FilterSortOrder::MwDesc),
        FilterSortChain::parse_str("len DESC, mw ASC").expect("p3d chain"),
    ] {
        let p3d_page = |off: u64, lim: u16| {
            crate::service::select_sorted_p3d_chain_ids(
                p3d,
                &all_chains,
                FilterPageRequest::new(off, lim, chain.primary())
                    .with_sort_chain(chain)
                    .with_float_precision(FilterFloatPrecision::Exact),
                chain,
            )
            .expect("p3d page")
        };
        let mut concat = p3d_page(0, 3);
        concat.extend(p3d_page(3, 3));
        assert_eq!(
            concat,
            p3d_page(0, 6),
            "FROM structures pagination concat failed for {chain}"
        );
    }

    // Fail-closed QueryBudgetScope check on ORDER BY mw DESC PRECISION EXACT
    let cap = PvaultResourceConfig::global()
        .query
        .max_exact_scan_candidates
        .get()
        .get() as u64;
    let _scope = QueryBudgetScope::enter();
    let _ = QueryBudgetScope::accumulate_exact_scan_candidates(cap, 0);
    let err = svc_ovf
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest::new(0, 4, FilterSortOrder::MwDesc)
                    .with_float_precision(FilterFloatPrecision::Exact),
            ),
        )
        .expect_err("ORDER BY mw DESC PRECISION EXACT must fail closed on budget exhaustion");
    assert!(format!("{err:#}").contains("budget"));
}
