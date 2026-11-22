//! Pillar 2: Multi-conformer `.p3d` + `DomainSlice` `.p3djoin` v9 brute-force oracle,
//! Option-A cross-lane integration tests, `chain(...)` & `protein(...)` scope parity,
//! and `structural_3di` filter pushdown tests.

use core::num::NonZeroU32;
use std::sync::{Arc, LazyLock};

use proptest::prelude::*;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{BiophysicsSummaryDto, longest_idr_seg20};
use pvault_core::types::{
    CofactorCode, LicenseKind, P3dChainId, PolypeptideSlice, Residue, SeqId, StructureSource,
    TaxId, VaultEntityKind,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_test_utils::p3d_oracle_fixture::build_multi_conformer_p3d_corpus;
use roaring::RoaringBitmap;
use tempfile::TempDir;

use crate::dsl::{
    FieldPredicate, FilterExpr, MetadataFilterSpec, NumericPredicate, PredicatePolarity,
    Structure3dMetric,
};
use crate::p3d_join::RawSlice3dSummary;
use crate::reader::Structural3DiSearchParams;
use crate::service::{VaultService, eval_p3d_chain_filter_expr};

#[derive(Clone)]
struct P3dChainGroundTruth {
    chain_id: u32,
    source: StructureSource,
    license: LicenseKind,
    resolution_h: u16,
    col0_q: u8,
    col1_q: u8,
    cofactors: Vec<CofactorCode>,
    conf_count: u16,
    hinge_residues: u16,
    hinge_rmsd: f32,
    helix_pct_q: u8,
    sheet_pct_q: u8,
    coil_pct_q: u8,
    span_start0: u16,
    residues: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    exact_biophys: BiophysicsSummaryDto,
    exact_longest_idr: u16,
    tax_id: Option<u32>,
}

#[derive(Clone, Copy)]
struct LinkedChainSpan {
    chain_idx: usize,
    seq_start_0based: u16,
    chain_start_0based: u16,
    chain_atom_len: u16,
    slice_summary: Option<RawSlice3dSummary>,
}

#[derive(Clone)]
struct P3dProteinGroundTruth {
    seq_id: u32,
    seq_len: u16,
    tax_id: Option<u32>,
    residues: Vec<Residue>,
    exact_biophys: BiophysicsSummaryDto,
    chains: Vec<LinkedChainSpan>,
}

struct P3dOracleFixture {
    _tmp: TempDir,
    p3d_reader: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    fl_service: VaultService<LocalMmapStorage>,
    slice_service: VaultService<LocalMmapStorage>,
    chains: Vec<P3dChainGroundTruth>,
    fl_proteins: Vec<P3dProteinGroundTruth>,
    slice_proteins: Vec<P3dProteinGroundTruth>,
}

fn extract_chain_ground_truth(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
) -> Vec<P3dChainGroundTruth> {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let num_chains = soa.num_chains();
    let p1d = p3d.companion_p1d();
    let mut out = Vec::with_capacity(num_chains);
    for idx in 0..num_chains {
        let cid = P3dChainId::new(u32::try_from(idx).expect("u32 chain")).expect("valid cid");
        let sid = SeqId::new(u32::try_from(idx).expect("u32")).expect("sid");
        let entry = view.chain_entry(cid).expect("chain entry");
        let (frame0, _plddt_q, source) = p3d.load_state0_frame(cid).expect("load state0");
        let residues = p1d.decode_sequence(sid).expect("decode chain residues");
        let atoms = frame0
            .reconstruct_full(&residues)
            .expect("reconstruct backbone");
        let poly = PolypeptideSlice::full_length(&residues);
        let exact_biophys = BiophysicsSummaryDto::from_polypeptide(poly);
        let exact_longest_idr = longest_idr_seg20(poly);
        let conf_count = soa.conf_count(idx);
        let (hinge_residues, hinge_rmsd) = if conf_count >= 2 {
            let h_res = u16::try_from(
                p3d.chain_active_hinge_residues_with_view(&view, cid)
                    .unwrap_or(0),
            )
            .unwrap_or(u16::MAX);
            let h_rmsd = p3d
                .chain_hinge_backbone_rmsd_with_view(&view, cid)
                .unwrap_or(0.0);
            (h_res, h_rmsd)
        } else {
            (0, 0.0)
        };
        let cofactors = p3d.chain_cofactors(cid);
        let tax_id = p1d.metadata().seq_tax_id(sid).map(TaxId::get);
        out.push(P3dChainGroundTruth {
            chain_id: cid.get(),
            source,
            license: soa
                .license_kind(idx)
                .unwrap_or(LicenseKind::Cc0PublicDomain),
            resolution_h: soa.resolution_hundredths_at(idx),
            col0_q: soa.mean_plddt_q(idx),
            col1_q: soa.min_plddt_q(idx),
            cofactors,
            conf_count,
            hinge_residues,
            hinge_rmsd,
            helix_pct_q: soa.helix_pct_q(idx),
            sheet_pct_q: soa.sheet_pct_q(idx),
            coil_pct_q: soa.coil_pct_q(idx),
            span_start0: entry.span_start,
            residues,
            atoms,
            exact_biophys,
            exact_longest_idr,
            tax_id,
        });
    }
    out
}

fn extract_protein_ground_truth(
    svc: &VaultService<LocalMmapStorage>,
    reader: &VaultReader<LocalMmapStorage>,
) -> Vec<P3dProteinGroundTruth> {
    let join = svc.p3d_join_bitmaps().expect("prebuilt v9 join");
    let summaries = join.slice_summaries();
    let num_seqs = reader.metadata().num_seqs();
    let mut out = Vec::with_capacity(usize::try_from(num_seqs).unwrap_or(0));
    for raw_id in 0..num_seqs {
        let sid = SeqId::new(raw_id).expect("valid sid");
        let residues = reader.decode_sequence(sid).expect("decode seq");
        let termini = reader.seq_termini_at(sid);
        let exact_biophys = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::with_termini(
            &residues, termini,
        ));
        let tax_id = reader.metadata().seq_tax_id(sid).map(TaxId::get);
        let mut chains = Vec::new();
        let mut entry_idx = join.seq_to_chain.partition_point_seq_id(raw_id);
        while let Some(e) = join.seq_to_chain.entry_at(entry_idx) {
            if e.pvault_seq_id != raw_id {
                break;
            }
            let s = summaries.and_then(|arr| arr.get(entry_idx).copied());
            chains.push(LinkedChainSpan {
                chain_idx: e.chain_id.get() as usize,
                seq_start_0based: e.seq_start_0based,
                chain_start_0based: e.chain_start_0based,
                chain_atom_len: e.chain_atom_len,
                slice_summary: s,
            });
            entry_idx += 1;
        }
        out.push(P3dProteinGroundTruth {
            seq_id: raw_id,
            seq_len: u16::try_from(residues.len()).expect("u16 len"),
            tax_id,
            residues,
            exact_biophys,
            chains,
        });
    }
    out
}

impl P3dOracleFixture {
    fn build() -> Self {
        let tmp = TempDir::new().expect("tempdir for p3d oracle");
        let corpus = build_multi_conformer_p3d_corpus(tmp.path()).expect("build p3d corpus");
        let fl_service = VaultService::new(Arc::clone(&corpus.full_length_reader))
            .with_structure_vault(Arc::clone(&corpus.p3d_reader));
        fl_service
            .rebuild_and_save_p3d_join_sidecar()
            .expect("build fl p3djoin");
        let slice_service = VaultService::new(Arc::clone(&corpus.domain_slice_reader))
            .with_structure_vault(Arc::clone(&corpus.p3d_reader));
        slice_service
            .rebuild_and_save_p3d_join_sidecar()
            .expect("build slice p3djoin");

        let chains = extract_chain_ground_truth(&corpus.p3d_reader);
        let fl_proteins = extract_protein_ground_truth(&fl_service, &corpus.full_length_reader);
        let slice_proteins =
            extract_protein_ground_truth(&slice_service, &corpus.domain_slice_reader);

        assert_eq!(
            corpus.full_length_reader.entity_kind(),
            VaultEntityKind::FullLengthProtein
        );
        assert_eq!(
            corpus.domain_slice_reader.entity_kind(),
            VaultEntityKind::DomainSlice
        );
        assert!(
            slice_service
                .p3d_join_bitmaps()
                .expect("join")
                .slice_summaries()
                .is_some()
        );

        Self {
            _tmp: tmp,
            p3d_reader: corpus.p3d_reader,
            fl_service,
            slice_service,
            chains,
            fl_proteins,
            slice_proteins,
        }
    }
}

static P3D_ORACLE_FIXTURE: LazyLock<P3dOracleFixture> = LazyLock::new(P3dOracleFixture::build);

fn eval_metric_on_chain(
    metric: Structure3dMetric,
    pred: &NumericPredicate<f32>,
    c: &P3dChainGroundTruth,
    slice: Option<RawSlice3dSummary>,
) -> bool {
    let is_exp = c.source.is_experimental();
    let val_opt: Option<f32> = match metric {
        Structure3dMetric::Plddt => {
            if is_exp {
                None
            } else {
                let q = slice.map_or(
                    Some(c.col0_q).filter(|&v| v <= 100),
                    RawSlice3dSummary::mean_plddt,
                );
                q.map(f32::from)
            }
        }
        Structure3dMetric::MinPlddt => {
            if is_exp {
                None
            } else {
                let q = slice.map_or(
                    Some(c.col1_q).filter(|&v| v <= 100),
                    RawSlice3dSummary::min_plddt,
                );
                q.map(f32::from)
            }
        }
        Structure3dMetric::BFactor => {
            if is_exp {
                slice.map_or_else(
                    || (c.col0_q > 0).then(|| f32::from(c.col0_q) * 0.5),
                    RawSlice3dSummary::mean_bfactor,
                )
            } else {
                None
            }
        }
        Structure3dMetric::MaxBFactor => {
            if is_exp {
                slice.map_or_else(
                    || (c.col1_q > 0).then(|| f32::from(c.col1_q) * 0.5),
                    RawSlice3dSummary::max_bfactor,
                )
            } else {
                None
            }
        }
        Structure3dMetric::Resolution => {
            (is_exp && c.resolution_h > 0).then(|| f32::from(c.resolution_h) / 100.0)
        }
        Structure3dMetric::Conformations => Some(f32::from(c.conf_count)),
        Structure3dMetric::HelixPct => {
            let q = slice.map_or(c.helix_pct_q, |s| {
                if s.has_dssp() { s.helix_pct_q } else { 255 }
            });
            (q <= 200).then(|| f32::from(q) * 0.5)
        }
        Structure3dMetric::SheetPct => {
            let q = slice.map_or(c.sheet_pct_q, |s| {
                if s.has_dssp() { s.sheet_pct_q } else { 255 }
            });
            (q <= 200).then(|| f32::from(q) * 0.5)
        }
        Structure3dMetric::CoilPct => {
            let q = slice.map_or(
                c.coil_pct_q,
                |s| if s.has_dssp() { s.coil_pct_q } else { 255 },
            );
            (q <= 200).then(|| f32::from(q) * 0.5)
        }
        Structure3dMetric::HingeResidues => {
            (c.conf_count >= 2).then(|| f32::from(c.hinge_residues))
        }
        Structure3dMetric::HingeRmsd => (c.conf_count >= 2).then_some(c.hinge_rmsd),
    };
    val_opt.is_some_and(|v| pred.matches_f32(v))
}

fn eval_chain_positive_pred(
    pred: &FieldPredicate,
    c: &P3dChainGroundTruth,
    link: Option<(LinkedChainSpan, &[Residue])>,
) -> bool {
    let slice = link.and_then(|(l, _)| l.slice_summary);
    match pred {
        FieldPredicate::StructureSource { sources, .. } => sources.contains(&c.source),
        FieldPredicate::StructureLicense { licenses, .. } => licenses.contains(&c.license),
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            ..
        } => {
            if *wildcard_any {
                !c.cofactors.is_empty()
            } else {
                cofactors.iter().any(|want| c.cofactors.contains(want))
            }
        }
        FieldPredicate::Structure3d { metric, pred } => {
            let (pos_p, _) = pred.split_negation();
            eval_metric_on_chain(
                *metric,
                &NumericPredicate::positive(pos_p.clone()),
                c,
                slice,
            )
        }
        FieldPredicate::StructureConstellation { spec, .. } => {
            if let Some((l, prot_res)) = link {
                let seq_s = usize::from(l.seq_start_0based);
                let ch_s = usize::from(l.chain_start_0based);
                let len = usize::from(l.chain_atom_len)
                    .min(prot_res.len().saturating_sub(seq_s))
                    .min(c.atoms.len().saturating_sub(ch_s));
                let span0 = c.span_start0.saturating_add(l.chain_start_0based);
                spec.matches_stage2_atoms(
                    &prot_res[seq_s..seq_s + len],
                    &c.atoms[ch_s..ch_s + len],
                    span0,
                )
            } else {
                spec.matches_stage2_atoms(&c.residues, &c.atoms, c.span_start0)
            }
        }
        FieldPredicate::SeqLen(np) => np.matches_ord(u16::try_from(c.residues.len()).unwrap_or(0)),
        FieldPredicate::TaxId(np) => {
            let (pos_p, polarity) = np.split_negation();
            let hit = c
                .tax_id
                .and_then(TaxId::new)
                .is_some_and(|t| pos_p.matches_ord(t));
            polarity.apply(hit)
        }
        FieldPredicate::LongestIdr(np) => np.matches_ord(c.exact_longest_idr),
        FieldPredicate::PrositeMotif {
            pattern, polarity, ..
        } => {
            let hit = pattern.is_match(PolypeptideSlice::full_length(&c.residues));
            polarity.apply(hit)
        }
        FieldPredicate::Biophysics1d { metric, pred } => c
            .exact_biophys
            .metric_value(*metric)
            .is_some_and(|v| pred.matches_f32(v)),
        other => unreachable!("unexpected chain predicate in p3d oracle: {other:?}"),
    }
}

fn pred_is_inline_negated(pred: &FieldPredicate) -> bool {
    match pred {
        FieldPredicate::StructureSource { polarity, .. }
        | FieldPredicate::StructureLicense { polarity, .. }
        | FieldPredicate::StructureCofactor { polarity, .. }
        | FieldPredicate::StructureConstellation { polarity, .. } => {
            matches!(polarity, PredicatePolarity::Negated)
        }
        FieldPredicate::Structure3d { pred, .. } => pred.is_negated(),
        _ => false,
    }
}

fn eval_chain_tree_bruteforce(
    expr: &FilterExpr,
    c: &P3dChainGroundTruth,
    linked_proteins: Option<&[&P3dProteinGroundTruth]>,
    all_chains: &[P3dChainGroundTruth],
) -> bool {
    match expr {
        FilterExpr::All => true,
        FilterExpr::Empty => false,
        FilterExpr::Not(inner) => {
            !eval_chain_tree_bruteforce(inner, c, linked_proteins, all_chains)
        }
        FilterExpr::And(xs) => xs
            .iter()
            .all(|x| eval_chain_tree_bruteforce(x, c, linked_proteins, all_chains)),
        FilterExpr::Or(xs) => xs
            .iter()
            .any(|x| eval_chain_tree_bruteforce(x, c, linked_proteins, all_chains)),
        FilterExpr::Protein(inner) => linked_proteins.is_some_and(|prots| {
            prots
                .iter()
                .any(|p| eval_protein_expr_bruteforce_single(inner, p, all_chains))
        }),
        FilterExpr::Pred(p) => {
            let pos = eval_chain_positive_pred(p, c, None);
            if pred_is_inline_negated(p) { !pos } else { pos }
        }
        other => unreachable!("unsupported node inside chain-space oracle: {other:?}"),
    }
}

fn eval_protein_pred_bruteforce(
    pred: &FieldPredicate,
    p: &P3dProteinGroundTruth,
    chains: &[P3dChainGroundTruth],
) -> bool {
    match pred {
        FieldPredicate::Has3d(cf) => cf.matches(!p.chains.is_empty()),
        FieldPredicate::ChainCount(np) => {
            np.matches_ord(u32::try_from(p.chains.len()).unwrap_or(0))
        }
        FieldPredicate::SeqLen(np) => np.matches_ord(p.seq_len),
        FieldPredicate::TaxId(np) => {
            let (pos_p, polarity) = np.split_negation();
            let hit = p
                .tax_id
                .and_then(TaxId::new)
                .is_some_and(|t| pos_p.matches_ord(t));
            polarity.apply(hit)
        }
        FieldPredicate::Biophysics1d { metric, pred } => p
            .exact_biophys
            .metric_value(*metric)
            .is_some_and(|v| pred.matches_f32(v)),
        FieldPredicate::StructureSource { .. }
        | FieldPredicate::StructureLicense { .. }
        | FieldPredicate::StructureCofactor { .. }
        | FieldPredicate::Structure3d { .. }
        | FieldPredicate::StructureConstellation { .. } => {
            // Bare .p3d predicate: positive = any chain matches (slice-local on DomainSlice);
            // inline negation = Option A complement over protein universe (`U - eval(P_pos)`).
            let any_pos = p.chains.iter().any(|&link| {
                eval_chain_positive_pred(pred, &chains[link.chain_idx], Some((link, &p.residues)))
            });
            if pred_is_inline_negated(pred) {
                !any_pos
            } else {
                any_pos
            }
        }
        other => unreachable!("unexpected protein predicate in p3d oracle: {other:?}"),
    }
}

fn eval_protein_expr_bruteforce_single(
    expr: &FilterExpr,
    p: &P3dProteinGroundTruth,
    chains: &[P3dChainGroundTruth],
) -> bool {
    match expr {
        FilterExpr::All => true,
        FilterExpr::Empty => false,
        FilterExpr::Not(inner) => !eval_protein_expr_bruteforce_single(inner, p, chains),
        FilterExpr::And(xs) => xs
            .iter()
            .all(|x| eval_protein_expr_bruteforce_single(x, p, chains)),
        FilterExpr::Or(xs) => xs
            .iter()
            .any(|x| eval_protein_expr_bruteforce_single(x, p, chains)),
        FilterExpr::Chain(inner) => p
            .chains
            .iter()
            .any(|&link| eval_chain_tree_bruteforce(inner, &chains[link.chain_idx], None, chains)),
        FilterExpr::Pred(pred) => eval_protein_pred_bruteforce(pred, p, chains),
        other => unreachable!("unexpected protein expr node in p3d oracle: {other:?}"),
    }
}

fn eval_protein_expr_bruteforce(
    expr: &FilterExpr,
    proteins: &[P3dProteinGroundTruth],
    chains: &[P3dChainGroundTruth],
) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    for p in proteins {
        if eval_protein_expr_bruteforce_single(expr, p, chains) {
            out.insert(p.seq_id);
        }
    }
    out
}

fn eval_chain_space_bruteforce(
    expr: &FilterExpr,
    chains: &[P3dChainGroundTruth],
    proteins: &[P3dProteinGroundTruth],
) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    for (c_idx, c) in chains.iter().enumerate() {
        let linked: Vec<&P3dProteinGroundTruth> = proteins
            .iter()
            .filter(|p| p.chains.iter().any(|l| l.chain_idx == c_idx))
            .collect();
        if eval_chain_tree_bruteforce(expr, c, Some(&linked), chains) {
            out.insert(c.chain_id);
        }
    }
    out
}

fn arb_p3d_atomic_dsl() -> impl Strategy<Value = String> {
    proptest::sample::select(&[
        "source = 'pdb'",
        "source != 'pdb'",
        "source = 'afdb'",
        "plddt >= 90",
        "plddt < 80",
        "plddt != 85",
        "min_plddt >= 70",
        "b_factor <= 25.0",
        "b_factor != 18.0",
        "max_b_factor <= 40.0",
        "resolution <= 2.0",
        "resolution > 2.5",
        "resolution NOT BETWEEN 1.5 AND 2.5",
        "cofactor = 'ZN'",
        "cofactor != 'ZN'",
        "cofactor = '*'",
        "cofactor != '*'",
        "cofactor = 'MG'",
        "conformations >= 2",
        "conformations = 1",
        "hinge_residues > 0",
        "hinge_rmsd > 0.1",
        "helix_pct >= 55",
        "sheet_pct >= 70",
        "sheet_pct >= 95",
        "triad = 'C#1-C#2:1.0..25.0'",
        "triad != 'C#1-C#2:1.0..25.0'",
        "triad = 'Ser1-His2:1.0..25.0'",
    ])
    .prop_map(str::to_owned)
}

fn arb_chain_inner_dsl() -> impl Strategy<Value = String> {
    let leaf = prop_oneof![
        4 => arb_p3d_atomic_dsl(),
        2 => proptest::sample::select(&[
            "len <= 350",
            "len >= 100",
            "motif = 'C-K-C-K'",
            "motif != 'C-K-C-K'",
            "gravy > -1.0",
        ]).prop_map(str::to_owned),
    ];
    leaf.prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
            2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
            2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
        ]
    })
}

fn arb_protein_p3d_dsl() -> impl Strategy<Value = String> {
    let leaf = prop_oneof![
        3 => arb_p3d_atomic_dsl(),
        3 => arb_chain_inner_dsl().prop_map(|e| format!("chain({e})")),
        2 => proptest::sample::select(&[
            "has_3d = true",
            "has_3d = false",
            "chain_count = 0",
            "chain_count = 1",
            "chain_count >= 2",
            "chain_count != 1",
            "len >= 1000",
            "len <= 120",
            "tax_id = 9606",
            "tax_id != 9606",
        ]).prop_map(str::to_owned),
    ];
    leaf.prop_recursive(2, 10, 3, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
            2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
            2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
        ]
    })
}

fn arb_chain_space_protein_dsl() -> impl Strategy<Value = String> {
    let prot_inner = proptest::sample::select(&[
        "len >= 1000",
        "len <= 120",
        "tax_id = 9606",
        "tax_id != 9606",
        "chain_count >= 2",
        "has_3d = true",
    ]);
    let leaf = prop_oneof![
        3 => arb_p3d_atomic_dsl(),
        3 => prot_inner.prop_map(|p| format!("protein({p})")),
        1 => Just("protein(len >= 1)".to_owned()),
    ];
    leaf.prop_recursive(2, 8, 3, |inner| {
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
    fn proptest_p3d_multi_conformer_and_domain_slice_bruteforce_oracle(
        is_slice in any::<bool>(),
        dsl in arb_protein_p3d_dsl(),
    ) {
        let fx = &*P3D_ORACLE_FIXTURE;
        let expr = FilterExpr::parse(&dsl).expect("generated p3d DSL must parse");
        let (svc, proteins) = if is_slice {
            (&fx.slice_service, &fx.slice_proteins)
        } else {
            (&fx.fl_service, &fx.fl_proteins)
        };
        let actual = svc.evaluate_filter_expr(&expr).expect("eval p3d expr");
        let expected = eval_protein_expr_bruteforce(&expr, proteins, &fx.chains);
        prop_assert_eq!(
            actual,
            expected,
            "p3d brute-force oracle mismatch (is_slice={}) for `{}`",
            is_slice,
            dsl
        );
    }

    #[test]
    fn proptest_p3d_chain_filter_and_protein_scope_bruteforce_oracle(
        dsl in arb_chain_space_protein_dsl(),
    ) {
        let fx = &*P3D_ORACLE_FIXTURE;
        let expr = FilterExpr::parse(&dsl).expect("generated chain-space DSL must parse");
        let actual = eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&fx.fl_service], &expr)
            .expect("eval_p3d_chain_filter_expr succeeds");
        let expected = eval_chain_space_bruteforce(&expr, &fx.chains, &fx.fl_proteins);
        prop_assert_eq!(
            actual,
            expected,
            "chain-space protein(...) brute-force oracle mismatch for `{}`",
            dsl
        );
    }
}

#[test]
fn test_wave2_cross_lane_option_a_chain_protein_and_3di_integration() {
    let fx = &*P3D_ORACLE_FIXTURE;
    let eval_fl = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        let actual = fx
            .fl_service
            .evaluate_filter_expr(&expr)
            .unwrap_or_else(|e| panic!("eval `{q}`: {e}"));
        let expected = eval_protein_expr_bruteforce(&expr, &fx.fl_proteins, &fx.chains);
        assert_eq!(actual, expected, "FL oracle mismatch for `{q}`");
        actual
    };
    let eval_sl = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        let actual = fx
            .slice_service
            .evaluate_filter_expr(&expr)
            .unwrap_or_else(|e| panic!("eval `{q}`: {e}"));
        let expected = eval_protein_expr_bruteforce(&expr, &fx.slice_proteins, &fx.chains);
        assert_eq!(actual, expected, "DomainSlice oracle mismatch for `{q}`");
        actual
    };

    // 1. Option-A cross-lane checks
    let _ = eval_fl("has_3d = true AND cofactor != '*'");
    let _ = eval_fl("len >= 1 AND cofactor != 'ZN'");
    assert_eq!(
        eval_fl("triad != 'C#1-C#2:1.0..25.0'"),
        eval_fl("NOT (triad = 'C#1-C#2:1.0..25.0')")
    );
    assert_eq!(
        eval_fl("triad != 'Ser1-His2:1.0..25.0'"),
        eval_fl("NOT (triad = 'Ser1-His2:1.0..25.0')")
    );

    // 2. `(source = 'pdb' AND plddt >= 90) OR (source = 'pdb' AND min_plddt >= 70)` union bound vs `chain(...)` == 0
    let a = eval_fl("source = 'pdb' AND plddt >= 90");
    let b = eval_fl("source = 'pdb' AND min_plddt >= 70");
    let ab = eval_fl("(source = 'pdb' AND plddt >= 90) OR (source = 'pdb' AND min_plddt >= 70)");
    assert!(ab.len() <= a.len() + b.len());
    assert!(
        eval_fl(
            "chain(source = 'pdb' AND plddt >= 90) OR chain(source = 'pdb' AND min_plddt >= 70)"
        )
        .is_empty()
    );

    // 3. Long protein + short experimental PDB fragment via `chain(...)`
    let giant_pdb =
        eval_fl("len >= 1000 AND chain(source = 'pdb' AND resolution <= 2.0 AND len <= 350)");
    assert_eq!(giant_pdb.len(), 1);

    // 4. `chain_count` exact partition (`0` == `has_3d = false`; `1` and `>= 2` disjoint)
    let c0 = eval_fl("chain_count = 0");
    let c1 = eval_fl("chain_count = 1");
    let c2 = eval_fl("chain_count >= 2");
    assert_eq!(c0, eval_fl("has_3d = false"));
    assert!((&c1 & &c2).is_empty());
    assert_eq!(&c1 | &c2, eval_fl("has_3d = true"));

    // 5. `DomainSlice` v9 contrast: all-beta 46-aa slice inside alpha-helical parent!
    let beta_in_helix = eval_sl("sheet_pct >= 95 AND chain(helix_pct >= 55)");
    assert!(
        !beta_in_helix.is_empty(),
        "DomainSlice all-beta slice must match bare sheet_pct >= 95 AND chain(helix_pct >= 55)"
    );

    // 6. `protein(...)` in `structural_3di` (`search_3di_with_params`) + orphan chain exclusion
    let all_prot_chains = eval_p3d_chain_filter_expr(
        &fx.p3d_reader,
        &[&fx.fl_service],
        &FilterExpr::parse("protein(len >= 1)").expect("parse"),
    )
    .expect("eval protein(len >= 1)");
    assert_eq!(
        all_prot_chains.len(),
        13,
        "orphan chain 9ORP_A must be excluded by protein(...)"
    );
    let params =
        Structural3DiSearchParams::from_min_3di_and_limit(0, NonZeroU32::new(20).expect("nz"));
    let filter = MetadataFilterSpec::parse_where(Some("protein(len >= 1000)")).expect("parse");
    let hits = fx
        .fl_service
        .search_3di_with_params("AF-P10000-F1", &params, &filter)
        .expect("3Di search with protein(len >= 1000)");
    assert!(
        !hits.is_empty(),
        "3Di search with protein(len >= 1000) must return P10000 chains"
    );
    for hit in &hits {
        let c_idx = fx
            .chains
            .iter()
            .position(|c| c.chain_id == hit.chain_id)
            .expect("valid hit chain");
        assert!(
            fx.fl_proteins[0]
                .chains
                .iter()
                .any(|l| l.chain_idx == c_idx),
            "every 3Di hit under protein(len >= 1000) must belong to P10000"
        );
    }
}

fn assert_dsl_hardening_r2_p3d_abs_monotonicity(fx: &P3dOracleFixture) {
    let has_3d = fx
        .fl_service
        .evaluate_filter_expr(&FilterExpr::parse("has_3d = true").expect("has_3d"))
        .expect("has_3d");
    for (gt_q, ge_q) in [
        ("ABS(plddt - 80) > 10", "ABS(plddt - 80) >= 10"),
        ("ABS(min_plddt - 70) > 5", "ABS(min_plddt - 70) >= 5"),
        ("ABS(b_factor - 25) > 5", "ABS(b_factor - 25) >= 5"),
        ("ABS(max_b_factor - 40) > 5", "ABS(max_b_factor - 40) >= 5"),
        (
            "ABS(resolution - 2.0) > 0.3",
            "ABS(resolution - 2.0) >= 0.3",
        ),
        ("ABS(helix_pct - 50) > 10", "ABS(helix_pct - 50) >= 10"),
        ("ABS(sheet_pct - 50) > 10", "ABS(sheet_pct - 50) >= 10"),
        ("ABS(coil_pct - 20) > 5", "ABS(coil_pct - 20) >= 5"),
        (
            "ABS(hinge_rmsd - 1.5) > 0.2",
            "ABS(hinge_rmsd - 1.5) >= 0.2",
        ),
    ] {
        let gt = fx
            .fl_service
            .evaluate_filter_expr(&FilterExpr::parse(gt_q).expect(gt_q))
            .expect(gt_q);
        let ge = fx
            .fl_service
            .evaluate_filter_expr(&FilterExpr::parse(ge_q).expect(ge_q))
            .expect(ge_q);
        assert!(
            gt.is_subset(&ge),
            "strict ABS 3D monotonicity violated: `{gt_q}` not subset of `{ge_q}`"
        );
        assert!(
            gt.is_subset(&has_3d),
            "`{gt_q}` must never leak non-3D proteins"
        );
    }
}

#[test]
fn test_dsl_hardening_r2_p3d_abs_monotonicity_orphan_explain_and_mixed_catalog_arch() {
    use pvault_test_utils::extremes_fixture::build_federated_pdom_pair;

    let fx = &*P3D_ORACLE_FIXTURE;
    assert_dsl_hardening_r2_p3d_abs_monotonicity(fx);

    // 2. FROM structures EXPLAIN soundness on orphan chains & 1:N relational fields
    let catalog = crate::service::VaultCatalog::new("fl", fx.fl_service.clone());
    for q in [
        "NOT (cluster_size >= 1)",
        "NOT (centroid_len <= 65535)",
        "is_centroid = true AND len > 500 AND centroid_len < 100",
        "is_centroid = true AND pct_id < 100",
        "centroid_len > 400 AND centroid_len < 150",
        "tax_id = 9606 AND tax_id = 10090",
        "family_id = 0 AND family_id = 1",
    ] {
        let raw_stmt = format!("FROM structures WHERE {q}");
        let stmt = crate::dsl::QueryStatement::parse(&raw_stmt).expect("parse structures stmt");
        let crate::service::QueryStatementOutcome::Explain { plan, .. } = catalog
            .execute_query_statement(
                &raw_stmt,
                crate::service::QueryStatementExecOptions {
                    explain: true,
                    ..Default::default()
                },
            )
            .expect("explain structures")
        else {
            panic!("expected Explain outcome");
        };
        let actual_bm =
            eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&fx.fl_service], &stmt.where_expr)
                .expect("eval structures");
        if plan.short_circuited_empty {
            assert!(
                actual_bm.is_empty(),
                "FROM structures EXPLAIN falsely short-circuited `{q}` when {} chains matched!",
                actual_bm.len()
            );
        }
    }

    // 3. Mixed-catalog FROM structures WHERE arch / protein(arch != ...) + federated EXPLAIN
    let tmp = tempfile::tempdir().expect("tempdir");
    let pair = build_federated_pdom_pair(tmp.path()).expect("pdom pair");
    let pfam_svc = VaultService::new(pair.pfam_reader);
    let unann_svc = VaultService::new(pair.unannotated_reader);

    // Mixed catalog [unann_svc, pfam_svc]: arch = '...' skips unann cleanly; zero-pdom fails cleanly
    for q in [
        "arch = 'PF00017~PF00069'",
        "protein(arch = 'PF00017~PF00069')",
        "protein(arch != 'PF00017~PF00069')",
    ] {
        let expr = FilterExpr::parse(q).expect(q);
        let mixed_bm = eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&unann_svc, &pfam_svc], &expr)
            .expect("mixed catalog arch must succeed");
        let pfam_only_bm = eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&pfam_svc], &expr)
            .expect("pfam-only arch");
        assert_eq!(
            mixed_bm, pfam_only_bm,
            "unannotated sibling vault must not leak rows for `{q}`"
        );
        assert!(
            eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&unann_svc], &expr).is_err(),
            "zero-.pdom catalog must reject `{q}`"
        );
    }

    // Federated EXPLAIN mirrors mixed-catalog Kleene-3VL arch rewriting
    let roster = [("unann", unann_svc), ("pfam", pfam_svc)];
    let arch_spec =
        MetadataFilterSpec::new(FilterExpr::parse("arch = 'PF00017~PF00069'").expect("arch parse"));
    let fed_plan = crate::service::federated_explain_filter_metadata(
        &roster,
        None,
        &arch_spec,
        Some("arch = 'PF00017~PF00069'"),
    )
    .expect("fed explain");
    assert!(
        !fed_plan.short_circuited_empty,
        "federated EXPLAIN with 1 .pdom vault must not short-circuit empty"
    );
}

#[test]
fn test_bugs_2_4_9_from_structures_abs_relational_tautologies_and_clusters_of_semantics() {
    let fx = &*P3D_ORACLE_FIXTURE;
    let both_svcs = [&fx.fl_service, &fx.slice_service];
    let eval_checked = |svcs: &[&VaultService<LocalMmapStorage>], q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        let opt = eval_p3d_chain_filter_expr(&fx.p3d_reader, svcs, &expr)
            .unwrap_or_else(|e| panic!("opt eval `{q}`: {e}"));
        let unopt = crate::service::p3d_chain_filter::eval_p3d_chain_filter_expr_unoptimized(
            &fx.p3d_reader,
            svcs,
            &expr,
        )
        .unwrap_or_else(|e| panic!("unopt eval `{q}`: {e}"));
        assert_eq!(opt, unopt, "opt vs unopt drift for `{q}`");
        opt
    };

    let orphan_id = fx
        .p3d_reader
        .companion_p1d()
        .metadata()
        .lookup_accession("9ORP_A")
        .expect("9ORP_A")
        .get();

    // Bug #2: Relational `ABS(...)` tautologies on `FROM structures` strictly exclude orphan chain
    // `9ORP_A` and match their direct positive presence predicates.
    for (abs_q, direct_q) in [
        ("ABS(cluster_size - 1) >= 0", "cluster_size >= 0"),
        ("ABS(centroid_len - 100) >= 0", "centroid_len >= 0"),
        ("ABS(pct_id - 50) >= 0", "pct_id >= 0"),
        ("ABS(cov - 50) >= 0", "cov >= 0"),
        (
            "ABS(conserved_pct - 50) >= 0",
            "conserved_pct BETWEEN 0.0 AND 100.0",
        ),
    ] {
        let abs_bm = eval_checked(&both_svcs, abs_q);
        let direct_bm = eval_checked(&both_svcs, direct_q);
        assert_eq!(abs_bm, direct_bm, "`{abs_q}` != `{direct_q}`");
        assert!(!abs_bm.contains(orphan_id), "orphan leaked into `{abs_q}`");
        assert_eq!(
            abs_bm.len(),
            13,
            "expected all 13 linked chains for `{abs_q}`"
        );
    }

    // Bug #4: `protein(P) ⊆ protein(clusters_of(P))`, Option A orphan exclusion & scope invariance.
    for pred in [
        "len >= 1000",
        "len >= 1000 AND gravy < 5.0",
        "source = 'afdb' AND len >= 50",
    ] {
        let p_bm = eval_checked(&both_svcs, &format!("protein({pred})"));
        let cl_bm = eval_checked(&both_svcs, &format!("protein(clusters_of({pred}))"));
        assert!(
            p_bm.is_subset(&cl_bm),
            "protein monotonicity failed for `{pred}`"
        );
        assert!(!cl_bm.contains(orphan_id));
        let narrow = eval_checked(
            &both_svcs,
            &format!("source = 'pdb' AND protein(clusters_of({pred}))"),
        );
        let pdb_bm = eval_checked(&both_svcs, "source = 'pdb'");
        assert_eq!(
            narrow,
            &cl_bm & &pdb_bm,
            "scope invariance failed for `{pred}`"
        );
    }

    // Bug #9: Root `clusters_of(P)` on `DomainSlice`-only catalog acts as exact identity.
    let slice_only = [&fx.slice_service];
    for q in ["accession = 'AF-P10000-F1'", "len >= 50"] {
        assert_eq!(
            eval_checked(&slice_only, &format!("clusters_of({q})")),
            eval_checked(&slice_only, q),
            "DomainSlice-only root clusters_of must act as identity for `{q}`"
        );
    }
}
