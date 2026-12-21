//! Unit & Property Tests for `p3d_chain_filter` (`U_p3d` & Option A `protein(...)`).

use super::*;
use crate::dsl::{CanonicalFilterField, FilterFloatPrecision};
use crate::reader::VaultReader;
use crate::service::VaultService;
use proptest::prelude::*;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, ExperimentalResolution, PfamTier, Residue, StructureSource,
    TaxId, TopologyMode, VaultEntityKind,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use roaring::RoaringBitmap;
use std::f32::consts::PI;
use std::io::Cursor;
use std::sync::Arc;

struct DeMorganTestFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    pfam_svc: VaultService<LocalMmapStorage>,
    u_p3d: RoaringBitmap,
}

fn build_synthetic_pvtax(dir: &std::path::Path) -> anyhow::Result<Arc<TaxPvtaxView>> {
    let tax_dir = dir.join("taxdump");
    std::fs::create_dir_all(&tax_dir)?;
    std::fs::write(
        tax_dir.join("nodes.dmp"),
        concat!(
            "1\t|\t1\t|\tno rank\t|\n",
            "2\t|\t1\t|\tsuperkingdom\t|\n",
            "2759\t|\t1\t|\tsuperkingdom\t|\n",
            "40674\t|\t2759\t|\tclass\t|\n",
            "9606\t|\t40674\t|\tspecies\t|\n",
            "562\t|\t2\t|\tspecies\t|\n",
        ),
    )?;
    std::fs::write(
        tax_dir.join("names.dmp"),
        concat!(
            "1\t|\troot\t|\t\t|\tscientific name\t|\n",
            "2\t|\tBacteria\t|\t\t|\tscientific name\t|\n",
            "2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n",
            "40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n",
            "9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
            "562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n",
        ),
    )?;
    let pvtax_path = dir.join("tax.pvtax");
    let src = TaxonomyInputSource::detect(&tax_dir)?;
    TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "test")?;
    Ok(Arc::new(TaxPvtaxView::open(
        &pvtax_path,
        IntegrityPolicy::VerifyAllCrc32c,
    )?))
}

#[derive(Clone, Copy)]
struct FixtureChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    seq_str: &'a str,
    tax: Option<u32>,
    src: StructureSource,
    qual_q: u8,
    cof: Option<&'a str>,
}

fn push_fixture_chain(
    pw: &mut StructureVaultWriter,
    spec: FixtureChainSpec<'_>,
) -> anyhow::Result<()> {
    let residues: Vec<Residue> = spec
        .seq_str
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
    pw.add_chain(P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Chain {} kinase catalytic", spec.acc),
        tax_id: spec.tax.and_then(TaxId::new),
        residues,
        span,
        resolution: spec
            .src
            .is_experimental()
            .then(|| ExperimentalResolution::from_hundredths(180))
            .flatten(),
        source: spec.src,
        col0_quality_q: spec.qual_q,
        col1_worst_quality_q: spec.qual_q.saturating_sub(8),
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: spec
            .cof
            .and_then(CofactorCode::from_ascii_trimmed)
            .into_iter()
            .collect(),
        cofactor_contact_positions: spec.cof.map_or_else(Vec::new, |_| vec![3, 6]),
    })?;
    Ok(())
}

fn build_demorgan_p3d(
    dir: &std::path::Path,
    seq_egfr: &str,
    seq_ecoli: &str,
    seq_orphan: &str,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let p3d_path = dir.join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    for spec in [
        FixtureChainSpec {
            acc: "AF-P00533-F1",
            sec: Some("EGFR_HUMAN"),
            seq_str: seq_egfr,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 93,
            cof: Some("ATP"),
        },
        FixtureChainSpec {
            acc: "1M17_A",
            sec: Some("P00533"),
            seq_str: seq_egfr,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 38,
            cof: Some("ZN"),
        },
        FixtureChainSpec {
            acc: "P0A6F5",
            sec: Some("CH60_ECOLI"),
            seq_str: seq_ecoli,
            tax: Some(562),
            src: StructureSource::AfdbSwissProt,
            qual_q: 78,
            cof: None,
        },
        FixtureChainSpec {
            acc: "7ORP_A",
            sec: None,
            seq_str: seq_orphan,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 52,
            cof: None,
        },
    ] {
        push_fixture_chain(&mut pw, spec)?;
    }
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

fn build_demorgan_fixture() -> anyhow::Result<DeMorganTestFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let seq_egfr = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
    let seq_ecoli = "MKTIILSYIFCLVFADDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHH";
    let seq_orphan = "MGGGGGGGGGGSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVVVLLLLLLLLL";
    let p3d = build_demorgan_p3d(tmp.path(), seq_egfr, seq_ecoli, seq_orphan)?;

    let sprot_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Sprot1\n#=GF AC PF90001.1\n",
            "#=GS sp|P00533|EGFR_HUMAN DE Receptor tyrosine-protein kinase EGFR OS=Homo sapiens OX=9606 GN=EGFR EC=2.7.10.1 SL=Cell_membrane PE=1 SV=2\n",
            "sp|P00533|EGFR_HUMAN {seq_egfr}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID Sprot2\n#=GF AC PF90002.1\n",
            "#=GS sp|P0A6F5|CH60_ECOLI DE Chaperonin GroEL OS=Escherichia coli OX=562 GN=groL EC=5.6.1.7 SL=Cytoplasm PE=1 SV=1\n",
            "sp|P0A6F5|CH60_ECOLI {seq_ecoli}\n//\n",
        ),
        seq_egfr = seq_egfr,
        seq_ecoli = seq_ecoli
    );
    let sprot_path = tmp.path().join("sprot.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    sw.set_taxonomy_fallback(Arc::clone(&pvtax));
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
    sw.finish(&sprot_path)?;
    let sprot_reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?.with_taxonomy(Arc::clone(&pvtax)),
    );
    let sprot_svc = VaultService::new(sprot_reader).with_structure_vault(Arc::clone(&p3d));

    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
            "#=GS P00533_HUMAN/1-30 DE Kinase N-lobe TaxID=9606\n",
            "P00533_HUMAN/1-30 {d1}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\n",
            "#=GS P00533_HUMAN/31-60 DE Kinase C-lobe TaxID=9606\n",
            "P00533_HUMAN/31-60 {d2}\n//\n",
        ),
        d1 = &seq_egfr[0..30],
        d2 = &seq_egfr[30..60],
    );
    let pfam_path = tmp.path().join("pfam_a.pvault");
    let mut fw = VaultWriter::new(TopologyMode::Monolithic);
    fw.set_taxonomy_fallback(Arc::clone(&pvtax));
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?.with_taxonomy(pvtax));
    let pfam_svc = VaultService::new(pfam_reader).with_structure_vault(Arc::clone(&p3d));

    let mut u_p3d = RoaringBitmap::new();
    u_p3d.insert_range(0..4);
    Ok(DeMorganTestFixture {
        _tmp: tmp,
        p3d,
        sprot_svc,
        pfam_svc,
        u_p3d,
    })
}

const ALL_67_CANONICAL_CLAUSE_PAIRS: &[(&str, Option<&str>)] = &[
    ("tax_id = 9606", Some("tax_id != 9606")),
    ("clade = 'Mammalia'", Some("clade != 'Mammalia'")),
    ("species = 'HUMAN'", Some("species != 'HUMAN'")),
    ("family = 'PF00069'", Some("family != 'PF00069'")),
    ("family_id = 0", Some("family_id != 0")),
    ("cluster_id = 0", Some("cluster_id != 0")),
    ("seq_id = 0", Some("seq_id != 0")),
    ("accession = 'P00533'", Some("accession != 'P00533'")),
    ("gene = 'EGFR'", Some("gene != 'EGFR'")),
    ("description ~= 'kinase'", Some("description !~= 'kinase'")),
    ("pe = 1", Some("pe != 1")),
    ("reviewed = true", Some("reviewed = false")),
    ("has_3d = true", Some("has_3d = false")),
    ("chain_count = 1", Some("chain_count != 1")),
    ("tier = 'seed'", Some("tier != 'seed'")),
    (
        "arch = 'PF00069~PF07714'",
        Some("arch != 'PF00069~PF07714'"),
    ),
    ("ec = '2.7.10.1'", Some("ec != '2.7.10.1'")),
    (
        "location = 'cell_membrane'",
        Some("location != 'cell_membrane'"),
    ),
    ("cluster_size = 1", Some("cluster_size != 1")),
    ("centroid_len = 60", Some("centroid_len != 60")),
    ("conserved_pct >= 50.0", None),
    ("len >= 60", None),
    ("pct_id = 100", Some("pct_id != 100")),
    ("cov = 100", Some("cov != 100")),
    ("is_centroid = true", Some("is_centroid = false")),
    ("pi >= 6.5", None),
    ("charge <= 0.0", None),
    ("gravy < 0.0", None),
    ("cys >= 1", None),
    ("cys_pct >= 1.0", None),
    ("aromatic_pct >= 5.0", None),
    ("trp_tyr >= 2", None),
    ("seq_entropy >= 2.0", None),
    ("mw >= 5000.0", None),
    ("aliphatic_index >= 50.0", None),
    ("pro >= 1", None),
    ("pro_pct >= 1.0", None),
    ("a280_01pct >= 0.5", None),
    ("fcr >= 0.1", None),
    ("max_hydro_19 >= 0.0", None),
    ("tm_helices = 0", Some("tm_helices != 0")),
    (
        "has_signal_peptide = false",
        Some("has_signal_peptide = true"),
    ),
    ("coiled_coils = 0", Some("coiled_coils != 0")),
    ("longest_idr >= 20", None),
    (
        "has_intact_n_term = true",
        Some("has_intact_n_term = false"),
    ),
    (
        "has_intact_c_term = true",
        Some("has_intact_c_term = false"),
    ),
    ("motif = 'C-x(1,4)-H'", Some("motif != 'C-x(1,4)-H'")),
    ("n_term_gravy >= -1.0", None),
    ("c_term_gravy >= -1.0", None),
    ("n_term_charge >= -5.0", None),
    ("c_term_charge >= -5.0", None),
    ("plddt >= 85", None),
    ("min_plddt >= 75", None),
    ("b_factor <= 25.0", None),
    ("max_b_factor <= 30.0", None),
    ("resolution <= 2.0", None),
    ("source = 'pdb'", Some("source != 'pdb'")),
    ("license = 'cc-by-4.0'", Some("license != 'cc-by-4.0'")),
    ("cofactor = 'ZN'", Some("cofactor != 'ZN'")),
    ("conformations >= 1", None),
    ("helix_pct >= 10.0", None),
    ("sheet_pct >= 0.0", None),
    ("coil_pct >= 0.0", None),
    ("motif_3di = 'S-x-S'", Some("motif_3di != 'S-x-S'")),
    ("hinge_residues >= 0", None),
    ("hinge_rmsd >= 0.0", None),
    ("triad = 'C-H:2.0..15.0'", Some("triad != 'C-H:2.0..15.0'")),
];

fn arb_chain_scope_inner() -> impl Strategy<Value = FilterExpr> {
    let allowed_clauses: Vec<&'static str> = ALL_67_CANONICAL_CLAUSE_PAIRS
        .iter()
        .flat_map(|&(pos, neg_opt)| {
            let is_allowed = FilterExpr::parse(&format!("chain({pos})")).is_ok();
            if is_allowed {
                neg_opt.into_iter().chain(std::iter::once(pos)).collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let leaf = (0..allowed_clauses.len()).prop_map(move |idx| {
        FilterExpr::parse(allowed_clauses[idx]).expect("valid chain-scope leaf")
    });
    leaf.prop_recursive(2, 8, 2, |inner| {
        prop_oneof![
            inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            prop::collection::vec(inner.clone(), 1..=2).prop_map(FilterExpr::And),
            prop::collection::vec(inner, 1..=2).prop_map(FilterExpr::Or),
        ]
    })
}

fn arb_protein_scope_inner() -> impl Strategy<Value = FilterExpr> {
    let leaf = (0..ALL_67_CANONICAL_CLAUSE_PAIRS.len(), any::<bool>()).prop_map(
        |(idx, use_inline_neg)| {
            let (pos_s, neg_opt) = ALL_67_CANONICAL_CLAUSE_PAIRS[idx];
            let raw = if use_inline_neg {
                neg_opt.unwrap_or(pos_s)
            } else {
                pos_s
            };
            FilterExpr::parse(raw).expect("valid canonical leaf")
        },
    );
    let chain_leaf = arb_chain_scope_inner().prop_map(|e| FilterExpr::Chain(Box::new(e)));
    prop_oneof![4 => leaf, 1 => chain_leaf].prop_recursive(2, 10, 2, |inner| {
        prop_oneof![
            inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            inner
                .clone()
                .prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
            prop::collection::vec(inner.clone(), 1..=2).prop_map(FilterExpr::And),
            prop::collection::vec(inner, 1..=2).prop_map(FilterExpr::Or),
        ]
    })
}

fn arb_chain_expr() -> impl Strategy<Value = FilterExpr> {
    let leaf = (0..ALL_67_CANONICAL_CLAUSE_PAIRS.len(), any::<bool>()).prop_map(
        |(idx, use_inline_neg)| {
            let (pos_s, neg_opt) = ALL_67_CANONICAL_CLAUSE_PAIRS[idx];
            let raw = if use_inline_neg {
                neg_opt.unwrap_or(pos_s)
            } else {
                pos_s
            };
            FilterExpr::parse(raw).expect("valid canonical leaf")
        },
    );
    let chain_leaf = arb_chain_scope_inner().prop_map(|e| FilterExpr::Chain(Box::new(e)));
    let protein_leaf = arb_protein_scope_inner().prop_map(|e| FilterExpr::Protein(Box::new(e)));
    prop_oneof![4 => leaf, 1 => chain_leaf, 1 => protein_leaf].prop_recursive(3, 16, 3, |inner| {
        prop_oneof![
            inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
            inner
                .clone()
                .prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
            prop::collection::vec(inner.clone(), 1..=3).prop_map(FilterExpr::And),
            prop::collection::vec(inner, 1..=3).prop_map(FilterExpr::Or),
        ]
    })
}

#[test]
fn test_all_67_canonical_fields_partition_u_p3d_and_inline_negation_matches_not()
-> anyhow::Result<()> {
    assert_eq!(
        ALL_67_CANONICAL_CLAUSE_PAIRS.len(),
        CanonicalFilterField::ALL.len(),
        "Clause table covers all 67 CanonicalFilterField variants"
    );
    let fx = build_demorgan_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc];

    for &(pos_raw, neg_opt) in ALL_67_CANONICAL_CLAUSE_PAIRS {
        let pos_expr = FilterExpr::parse(pos_raw)?;
        let not_pos_expr = FilterExpr::Not(Box::new(pos_expr.clone()));
        let pos_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &pos_expr)?;
        let not_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &not_pos_expr)?;
        assert!(
            (&pos_bm & &not_bm).is_empty(),
            "Overlap on {pos_raw}: pos={pos_bm:?}, not={not_bm:?}"
        );
        assert_eq!(
            &pos_bm | &not_bm,
            fx.u_p3d,
            "Non-exhaustive partition on {pos_raw}: pos={pos_bm:?}, not={not_bm:?}"
        );
        if let Some(neg_raw) = neg_opt {
            let neg_expr = FilterExpr::parse(neg_raw)?;
            let inline_neg_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &neg_expr)?;
            assert_eq!(
                inline_neg_bm, not_bm,
                "Inline negation '{neg_raw}' diverged from 'NOT ({pos_raw})'"
            );
        }
    }

    let mut expected_egfr = RoaringBitmap::new();
    for tok in ["1M17_A", "AF-P00533-F1"] {
        for sid in fx.p3d.companion_p1d().metadata().lookup_all_accessions(tok) {
            expected_egfr.insert(sid.get());
        }
    }
    assert_eq!(expected_egfr.len(), 2);
    let expected_non_egfr = &fx.u_p3d - &expected_egfr;
    let fam_pos = eval_p3d_chain_filter_expr(
        &fx.p3d,
        &services,
        &FilterExpr::parse("family = 'PF00069'")?,
    )?;
    let fam_neg = eval_p3d_chain_filter_expr(
        &fx.p3d,
        &services,
        &FilterExpr::parse("family != 'PF00069'")?,
    )?;
    assert_eq!(fam_pos, expected_egfr);
    assert_eq!(fam_neg, expected_non_egfr);
    Ok(())
}

#[test]
fn test_chain_count_protein_chain_and_species_pdb_parity() -> anyhow::Result<()> {
    let fx = build_demorgan_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };

    let mut expected_egfr = RoaringBitmap::new();
    for tok in ["1M17_A", "AF-P00533-F1"] {
        for sid in fx.p3d.companion_p1d().metadata().lookup_all_accessions(tok) {
            expected_egfr.insert(sid.get());
        }
    }
    let expected_non_egfr = &fx.u_p3d - &expected_egfr;

    // Fix `species` `is_tax_bound` PDB retain bug: PDB chain `1M17_A` MUST match `species = 'HUMAN'`!
    assert_eq!(eval("species = 'HUMAN'"), expected_egfr);

    // `chain_count` orphan-chain totality & NNF total-inversion laws:
    assert!(eval("chain_count = 0").is_empty());
    assert_eq!(eval("chain_count >= 1"), fx.u_p3d);
    assert_eq!(eval("chain_count != 0"), fx.u_p3d);
    assert_eq!(eval("chain_count >= 2"), expected_egfr);
    assert_eq!(eval("chain_count < 2"), expected_non_egfr);
    assert_eq!(eval("chain_count = 1"), expected_non_egfr);
    assert_eq!(eval("NOT (chain_count >= 2)"), eval("chain_count < 2"));

    // `FilterExpr::Protein` and `FilterExpr::Chain` on `.p3d`-rooted queries:
    let orphan_id = fx
        .p3d
        .companion_p1d()
        .metadata()
        .lookup_accession("7ORP_A")
        .expect("7ORP_A")
        .get();
    let prot_all = eval("protein(all)");
    assert!(!prot_all.contains(orphan_id));
    assert_eq!(prot_all.len(), 3);
    assert_eq!(
        eval("NOT protein(all)").iter().collect::<Vec<_>>(),
        vec![orphan_id]
    );
    assert_eq!(
        eval("protein(reviewed = true AND chain(source = 'pdb'))"),
        expected_egfr
    );

    let pdb_id = fx
        .p3d
        .companion_p1d()
        .metadata()
        .lookup_accession("1M17_A")
        .expect("1M17_A")
        .get();
    assert_eq!(
        eval("chain(source = 'pdb' AND cofactor = 'ZN')")
            .iter()
            .collect::<Vec<_>>(),
        vec![pdb_id]
    );

    // `clusters_of` prevents multi-service negation split-brain & protein-space leakage:
    assert_eq!(eval("clusters_of(family != 'PF00069')"), expected_non_egfr);
    assert!(eval("clusters_of(source = 'pdb' AND plddt >= 90)").is_empty());
    Ok(())
}

#[test]
fn test_clusters_of_retains_1d_only_seeds_and_guards_untaxed_clade() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let seq_1d_human = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
    let seq_3d_mouse = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVA";

    // Build `.p3d` containing ONLY `seq_3d_mouse` (`P99999_MOUSE`); `seq_1d_human` has NO 3D chain!
    let p3d_path = tmp.path().join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    push_fixture_chain(
        &mut pw,
        FixtureChainSpec {
            acc: "AF-P99999-F1",
            sec: Some("KIN_MOUSE"),
            seq_str: seq_3d_mouse,
            tax: Some(562),
            src: StructureSource::AfdbSwissProt,
            qual_q: 90,
            cof: None,
        },
    )?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    // Build `.pvault` cluster with BOTH 1D-only `P88888_HUMAN` and 3D-modeled `P99999_MOUSE` in cluster 0.
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID MixedCluster\n#=GF AC PF90010.1\n",
            "#=GS sp|P88888|KIN_HUMAN DE Human 1D-only kinase OS=Homo sapiens OX=9606 GN=KINH PE=1 SV=1\n",
            "#=GS sp|P99999|KIN_MOUSE DE Mouse 3D kinase OS=Escherichia coli OX=562 GN=KINM PE=1 SV=1\n",
            "sp|P88888|KIN_HUMAN {seq_1d_human}\n",
            "sp|P99999|KIN_MOUSE {seq_3d_mouse}\n",
            "//\n",
        ),
        seq_1d_human = seq_1d_human,
        seq_3d_mouse = seq_3d_mouse
    );
    let pv_path = tmp.path().join("mixed.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    vw.set_taxonomy_fallback(Arc::clone(&pvtax));
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let taxed_reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path)?)?.with_taxonomy(Arc::clone(&pvtax)),
    );
    let untaxed_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let taxed_svc = VaultService::new(taxed_reader).with_structure_vault(Arc::clone(&p3d));
    let untaxed_svc = VaultService::new(untaxed_reader).with_structure_vault(Arc::clone(&p3d));

    // 1D-only human seed expands to cluster 0 and projects to mouse 3D chain 0!
    let bm_species = eval_p3d_chain_filter_expr(
        &p3d,
        &[&taxed_svc],
        &FilterExpr::parse("clusters_of(species = 'HUMAN')")?,
    )?;
    assert_eq!(bm_species.iter().collect::<Vec<_>>(), vec![0]);

    // Scope invariance: narrowed `scope` matches full-universe result intersected with `scope`.
    let bm_narrow = eval_p3d_chain_filter_expr(
        &p3d,
        &[&taxed_svc],
        &FilterExpr::parse("source = 'afdb' AND clusters_of(species = 'HUMAN')")?,
    )?;
    assert_eq!(bm_narrow, bm_species);

    // Untaxed companion service must NOT trigger a missing-pvtax error when another service provides taxonomy.
    let bm_clade = eval_p3d_chain_filter_expr(
        &p3d,
        &[&taxed_svc, &untaxed_svc],
        &FilterExpr::parse("clusters_of(clade = 'Mammalia')")?,
    )?;
    assert_eq!(bm_clade.iter().collect::<Vec<_>>(), vec![0]);
    Ok(())
}

#[test]
fn test_chain_count_prebuilt_sidecar_only_missing_skips_exempt_fallback() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let p3d_path = tmp.path().join("non_exempt_260.p3d");
    let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut pw = StructureVaultWriter::new();
    // Add 260 chains (> 256 exempt threshold) with two chains mapping to P00001.
    for i in 0..260u32 {
        let acc = if i < 2 {
            format!("1TST_{i}")
        } else {
            format!("AF-P{i:05}-F1")
        };
        let sec = if i < 2 {
            Some("P00001".to_owned())
        } else {
            Some(format!("P{i:05}"))
        };
        let src = if i == 0 {
            StructureSource::WwPdb
        } else {
            StructureSource::AfdbSwissProt
        };
        push_fixture_chain(
            &mut pw,
            FixtureChainSpec {
                acc: &acc,
                sec: sec.as_deref(),
                seq_str: seq,
                tax: Some(9606),
                src,
                qual_q: if src.is_experimental() { 36 } else { 90 },
                cof: None,
            },
        )?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let sto = format!("# STOCKHOLM 1.0\nsp|P00001|T1_HUMAN {seq}\n//\n");
    let pv_path = tmp.path().join("non_exempt.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let svc = VaultService::new(reader)
        .with_p3d_join_policy(crate::service::P3dJoinLoadPolicy::PrebuiltSidecarOnly)
        .with_structure_vault(Arc::clone(&p3d));
    assert!(svc.requires_p3d_join_sidecar());
    assert!(svc.p3d_join_bitmaps().is_none());

    let mut u_p3d = RoaringBitmap::new();
    u_p3d.insert_range(0..260);
    assert!(
        eval_p3d_chain_filter_expr(&p3d, &[&svc], &FilterExpr::parse("chain_count >= 2")?)?
            .is_empty(),
        "Missing .p3djoin under PrebuiltSidecarOnly must NOT run exempt certification fallback"
    );
    assert_eq!(
        eval_p3d_chain_filter_expr(&p3d, &[&svc], &FilterExpr::parse("chain_count = 1")?)?,
        u_p3d
    );
    Ok(())
}

struct PeAuthorityFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    pfam_svc: VaultService<LocalMmapStorage>,
    uniref_svc: VaultService<LocalMmapStorage>,
}

fn build_pe_authority_p3d(
    dir: &std::path::Path,
    seq_c0: &str,
    seq_c1: &str,
    seq_c2: &str,
    seq_c3: &str,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let p3d_path = dir.join("pe_authority.p3d");
    let mut pw = StructureVaultWriter::new();
    for spec in [
        FixtureChainSpec {
            acc: "AF-P00533-F1",
            sec: Some("DOMX_HUMAN"),
            seq_str: seq_c0,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 92,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1ISO_A",
            sec: Some("DOMX_HUMAN"),
            seq_str: seq_c1,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 40,
            cof: None,
        },
        FixtureChainSpec {
            acc: "7ORP_A",
            sec: None,
            seq_str: seq_c2,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 50,
            cof: None,
        },
        FixtureChainSpec {
            acc: "2DOM_A",
            sec: Some("ONLYDOM_HUMAN"),
            seq_str: seq_c3,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 44,
            cof: None,
        },
    ] {
        push_fixture_chain(&mut pw, spec)?;
    }
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

fn build_pe_authority_fixture() -> anyhow::Result<PeAuthorityFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let dom_a = "MACDEFGHIKLMNPQRSTVWYACDEFGHIK";
    let seq_c0 = format!("{dom_a}LMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
    let seq_c1 = format!("{dom_a}GGGGGGGGGGSSSSSSSSSSTTTTTTTTTT");
    let seq_c2 = "MAAAAAAAAAANNNNNNNNNNCCCCCCCCCCDDDDDDDDDDEEEEEEEEEELLLLLLLLLL";
    let seq_c3 = format!("{dom_a}AAAAAAAAAAVVVVVVVVVVCCCCCCCCCC");
    let p3d = build_pe_authority_p3d(tmp.path(), &seq_c0, &seq_c1, seq_c2, &seq_c3)?;

    let sprot_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P00533|EGFR_HUMAN DE Receptor kinase OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2\n",
            "sp|P00533|EGFR_HUMAN {seq_c0}\n//\n",
        ),
        seq_c0 = seq_c0
    );
    let sprot_svc = build_test_vault_svc(
        tmp.path(),
        "sprot_pe.pvault",
        &sprot_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;

    let uniref_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS DOMX_HUMAN DE Unreviewed isoform OS=Homo sapiens OX=9606\n",
            "DOMX_HUMAN {seq_c1}\n//\n",
        ),
        seq_c1 = seq_c1
    );
    let uniref_svc = build_test_vault_svc(
        tmp.path(),
        "uniref_pe.pvault",
        &uniref_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;

    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
            "#=GS DOMX_HUMAN/1-30 DE Kinase domain TaxID=9606\n",
            "#=GS ONLYDOM_HUMAN/1-30 DE Domain-only kinase TaxID=9606\n",
            "DOMX_HUMAN/1-30 {dom_a}\n",
            "ONLYDOM_HUMAN/1-30 {dom_a}\n//\n",
        ),
        dom_a = dom_a
    );
    let pfam_svc = build_test_vault_svc(
        tmp.path(),
        "pfam_pe.pvault",
        &pfam_sto,
        VaultEntityKind::DomainSlice,
        Some(PfamTier::Seed),
        &pvtax,
        &p3d,
    )?;

    Ok(PeAuthorityFixture {
        _tmp: tmp,
        p3d,
        sprot_svc,
        pfam_svc,
        uniref_svc,
    })
}

fn build_test_vault_svc(
    dir: &std::path::Path,
    file_name: &str,
    sto: &str,
    kind: VaultEntityKind,
    tier_opt: Option<PfamTier>,
    pvtax: &Arc<TaxPvtaxView>,
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    let path = dir.join(file_name);
    let mut vw = VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(kind);
    vw.set_taxonomy_fallback(Arc::clone(pvtax));
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| {
        if let Some(tier) = tier_opt {
            let tiers = vec![tier as u8; c.members.len()];
            vw.add_cluster_with_tiers(c, &tiers)
        } else {
            vw.add_cluster(c)
        }
    })?;
    vw.finish(&path)?;
    Ok(VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&path)?)?.with_taxonomy(Arc::clone(pvtax)),
    ))
    .with_structure_vault(Arc::clone(p3d)))
}

#[test]
fn test_curated_pe_authority_masks_unannotated_pe0_including_mn_joins() -> anyhow::Result<()> {
    let fx = build_pe_authority_fixture()?;
    let p3d = &fx.p3d;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };
    let cid = |acc: &str| {
        p3d.companion_p1d()
            .metadata()
            .lookup_accession(acc)
            .expect(acc)
            .get()
    };
    let (c0, c1, c2, c3) = (
        cid("AF-P00533-F1"),
        cid("1ISO_A"),
        cid("7ORP_A"),
        cid("2DOM_A"),
    );

    // Top-level authoritative PE resolution (`INV-P3D-PE-AUTHORITY-5`):
    assert!(eval("pe = 0 AND pe >= 1").is_empty());
    assert_eq!(eval("pe = 0"), eval("NOT (pe >= 1)"));
    assert_eq!(eval("pe = 1").iter().collect::<Vec<_>>(), vec![c0]);
    let mut expected_pe0 = vec![c1, c2, c3];
    expected_pe0.sort_unstable();
    assert_eq!(eval("pe = 0").iter().collect::<Vec<_>>(), expected_pe0);

    // Inside `protein(...)` under Option A (`INV-P3D-PROTEIN-AUTHORITY-6`): universe is strictly
    // `full_length_scope` (`FullLengthProtein`-owned chains only), excluding `c3` (DomainSlice-only)
    // and `c2` (orphan) uniformly across both positive and negated predicates.
    assert!(eval("protein(pe = 0) AND protein(pe >= 1)").is_empty());
    assert!(eval("protein(pe = 0 AND pe >= 1)").is_empty());
    assert_eq!(eval("protein(pe = 1)").iter().collect::<Vec<_>>(), vec![c0]);
    assert_eq!(eval("protein(pe = 0)").iter().collect::<Vec<_>>(), vec![c1]);
    assert_eq!(
        eval("protein(NOT (pe >= 1))").iter().collect::<Vec<_>>(),
        vec![c1]
    );
    assert_eq!(eval("protein(pe = 0)"), eval("protein(NOT (pe >= 1))"));
    Ok(())
}

struct MultiVaultAuthorityFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    pfam_svc: VaultService<LocalMmapStorage>,
    uniref_svc: VaultService<LocalMmapStorage>,
    u_p3d: RoaringBitmap,
    c_shared: u32,
    c_uniref_only: u32,
    c_dom_only: u32,
    c_orphan: u32,
    c_chim: u32,
    c_n1: u32,
    c_n2: u32,
    c_sp_tax: u32,
    c_sp_notax: u32,
}

#[derive(Copy, Clone)]
struct AuthoritySeqs<'a> {
    shared: &'a str,
    uniref: &'a str,
    dom_only: &'a str,
    orphan: &'a str,
    chim_core: &'a str,
    multi: &'a str,
}

fn build_authority_p3d(
    dir: &std::path::Path,
    s: AuthoritySeqs<'_>,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let p3d_path = dir.join("authority.p3d");
    let mut pw = StructureVaultWriter::new();
    for spec in [
        FixtureChainSpec {
            acc: "AF-P10001-F1",
            sec: Some("KIN1_HUMAN"),
            seq_str: s.shared,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 94,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-Q20002-F1",
            sec: Some("UNR2_HUMAN"),
            seq_str: s.uniref,
            tax: Some(9606),
            src: StructureSource::AfdbProteome,
            qual_q: 85,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-D30003-F1",
            sec: Some("DOM3_HUMAN"),
            seq_str: s.dom_only,
            tax: Some(9606),
            src: StructureSource::AfdbProteome,
            qual_q: 80,
            cof: None,
        },
        FixtureChainSpec {
            acc: "7ORP_Z",
            sec: None,
            seq_str: s.orphan,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 40,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1CHM_A",
            sec: Some("P40004"),
            seq_str: s.chim_core,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 35,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-P50005-F1",
            sec: Some("MULT_HUMAN"),
            seq_str: s.multi,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 95,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1MN2_A",
            sec: Some("P50005"),
            seq_str: s.multi,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 38,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1TAX_A",
            sec: Some("FOO_ECOLI"),
            seq_str: s.orphan,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 42,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1NTX_A",
            sec: Some("BAR_ECOLI"),
            seq_str: s.orphan,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 42,
            cof: None,
        },
    ] {
        push_fixture_chain(&mut pw, spec)?;
    }
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

fn build_authority_vaults(
    dir: &std::path::Path,
    s: AuthoritySeqs<'_>,
    pvtax: &Arc<TaxPvtaxView>,
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
) -> anyhow::Result<(
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
)> {
    let seq_chim_a = format!("MIIIIIVVVV{}", s.chim_core); // len 50 (40/50 = 80% cov)
    let seq_chim_b = format!("MDDDDDDEEEEEEKKKKKKRRR{}", s.chim_core); // len 62 (40/62 = 65% cov)
    let sprot_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P10001|KIN1_HUMAN DE Curated kinase OS=Homo sapiens OX=9606 GN=KIN1 PE=1 SV=1\n",
            "sp|P10001|KIN1_HUMAN {seq_shared}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P40004|CHMA_HUMAN DE Alpha chimeric subunit OS=Homo sapiens OX=9606 GN=CHMA PE=1 SV=1\n",
            "sp|P40004|CHMA_HUMAN {seq_chim_a}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P40004|CHMB_HUMAN DE Beta chimeric subunit OS=Homo sapiens OX=9606 GN=CHMB PE=2 SV=1\n",
            "sp|P40004|CHMB_HUMAN {seq_chim_b}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P50005|MULT_HUMAN DE Multi-chain kinase OS=Homo sapiens OX=9606 GN=MULT PE=1 SV=1\n",
            "sp|P50005|MULT_HUMAN {seq_multi}\n//\n",
        ),
        seq_shared = s.shared,
        seq_chim_a = seq_chim_a,
        seq_chim_b = seq_chim_b,
        seq_multi = s.multi,
    );
    let sprot_svc = build_test_vault_svc(
        dir,
        "sprot_auth.pvault",
        &sprot_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        pvtax,
        p3d,
    )?;
    let uniref_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS UniRef100_P10001 DE Unreviewed copy OS=Homo sapiens OX=9606\n",
            "UniRef100_P10001 {seq_shared}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS UniRef100_Q20002 DE Unreviewed protein OS=Homo sapiens OX=9606\n",
            "UniRef100_Q20002 {seq_uniref}\n//\n",
        ),
        seq_shared = s.shared,
        seq_uniref = s.uniref,
    );
    let uniref_svc = build_test_vault_svc(
        dir,
        "uniref_auth.pvault",
        &uniref_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        pvtax,
        p3d,
    )?;
    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
            "#=GS P10001_HUMAN/21-50 DE Kinase dom TaxID=9606\n",
            "#=GS D30003_HUMAN/1-30 DE Dom-only kinase TaxID=9606\n",
            "#=GS P40004_HUMAN/1-30 DE Chimeric kinase TaxID=9606\n",
            "#=GS MULT_HUMAN/1-30 DE Multi-chain AFDB-only domain TaxID=9606\n",
            "P10001_HUMAN/21-50 {d_shared}\n",
            "D30003_HUMAN/1-30 {d_dom}\n",
            "P40004_HUMAN/1-30 {chim_core}\n",
            "MULT_HUMAN/1-30 {d_multi}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\n",
            "#=GS Q20002_HUMAN/1-30 DE Tyr kinase TaxID=9606\n",
            "#=GS P40004_HUMAN/1-30 DE Chimeric tyr TaxID=9606\n",
            "Q20002_HUMAN/1-30 {d_uniref}\n",
            "P40004_HUMAN/1-30 {chim_core}\n//\n",
        ),
        d_shared = &s.shared[20..50],
        d_dom = &s.dom_only[0..30],
        chim_core = &s.chim_core[0..30],
        d_multi = &s.multi[0..30],
        d_uniref = &s.uniref[0..30],
    );
    let pfam_svc = build_test_vault_svc(
        dir,
        "pfam_auth.pvault",
        &pfam_sto,
        VaultEntityKind::DomainSlice,
        Some(PfamTier::Full),
        pvtax,
        p3d,
    )?;
    Ok((sprot_svc, pfam_svc, uniref_svc))
}

fn build_multi_vault_authority_fixture() -> anyhow::Result<MultiVaultAuthorityFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let seqs = AuthoritySeqs {
        shared: "MKTIILSYIFCLVFADDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHH",
        uniref: "MDDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHHHHHHHGGGGGGGGG",
        dom_only: "MSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVVVLLLLLLLLLLIIIIIIIII",
        orphan: "MPPPPPPPPPPGGGGGGGGGGSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVV",
        chim_core: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        multi: "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDE",
    };
    let p3d = build_authority_p3d(tmp.path(), seqs)?;
    let (sprot_svc, pfam_svc, uniref_svc) = build_authority_vaults(tmp.path(), seqs, &pvtax, &p3d)?;

    let cid = |acc: &str| {
        p3d.companion_p1d()
            .metadata()
            .lookup_accession(acc)
            .expect(acc)
            .get()
    };
    let mut u_p3d = RoaringBitmap::new();
    u_p3d.insert_range(0..9);
    Ok(MultiVaultAuthorityFixture {
        _tmp: tmp,
        c_shared: cid("AF-P10001-F1"),
        c_uniref_only: cid("AF-Q20002-F1"),
        c_dom_only: cid("AF-D30003-F1"),
        c_orphan: cid("7ORP_Z"),
        c_chim: cid("1CHM_A"),
        c_n1: cid("AF-P50005-F1"),
        c_n2: cid("1MN2_A"),
        c_sp_tax: cid("1TAX_A"),
        c_sp_notax: cid("1NTX_A"),
        p3d,
        sprot_svc,
        pfam_svc,
        uniref_svc,
        u_p3d,
    })
}

#[test]
fn test_protein_scope_vault_authority_shadowing_and_domain_orthogonality() -> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    // Deliberately pass `uniref` and `pfam` BEFORE `sprot` to verify deterministic authority ordering.
    let services = [&fx.uniref_svc, &fx.pfam_svc, &fx.sprot_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };

    // 1. `sprot` shadows `uniref30` and `pfam_a` never leaks unreviewed/slice attributes:
    assert!(eval("protein(reviewed = true) AND protein(reviewed = false)").is_empty());
    assert!(
        eval("protein(has_signal_peptide = true) AND protein(has_signal_peptide = false)")
            .is_empty()
    );
    assert!(
        eval("protein(has_intact_n_term = true) AND protein(has_intact_n_term = false)").is_empty()
    );
    assert!(eval("protein(reviewed = true)").contains(fx.c_shared));
    assert!(!eval("protein(reviewed = false)").contains(fx.c_shared));
    assert!(eval("protein(reviewed = false)").contains(fx.c_uniref_only));
    assert!(!eval("protein(reviewed = false)").contains(fx.c_dom_only));

    // `protein(reviewed = false)` agrees with top-level `reviewed = false` on FullLength-owned chains
    let full_owned = eval("protein(len >= 0)");
    assert_eq!(
        eval("protein(reviewed = false)"),
        &eval("reviewed = false") & &full_owned
    );

    // 2. Orthogonal `DomainSlice` layer composes with `FullLengthProtein` under AND / NOT:
    let rev_and_kinase = eval("protein(reviewed = true AND arch = 'PF00069')");
    assert!(rev_and_kinase.contains(fx.c_shared));
    assert!(rev_and_kinase.contains(fx.c_chim));
    assert!(rev_and_kinase.contains(fx.c_n1));
    assert!(!rev_and_kinase.contains(fx.c_n2));
    assert!(!rev_and_kinase.contains(fx.c_dom_only));

    assert_eq!(
        eval("protein(len >= 50 AND NOT (arch = 'PF00069'))"),
        eval("protein(len >= 50 AND arch != 'PF00069')")
    );
    assert!(eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_uniref_only));
    assert!(eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_n2));
    assert!(!eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_shared));

    // 3. `species` secondary-accession `tax_id == 0` gate (`INV-SPECIES-MNEMONIC-UNIFIED-8`):
    let ecoli_chains = eval("species = 'ECOLI'");
    assert!(
        !ecoli_chains.contains(fx.c_sp_tax),
        "Chain with tax_id=9606 must NOT match stale _ECOLI secondary accession"
    );
    assert!(
        ecoli_chains.contains(fx.c_sp_notax),
        "Chain with tax_id=0 must still match _ECOLI secondary accession"
    );
    Ok(())
}

#[test]
fn test_protein_scope_chimeric_multichain_abs_and_optimizer_invariance() -> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let opt_cfg = crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
    let eval_checked = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap();
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &services, &expr).unwrap();
        let opt = crate::dsl::optimize_filter_expr_with_config(&expr, opt_cfg).expr;
        let after = eval_p3d_chain_filter_expr(&fx.p3d, &services, &opt).unwrap();
        assert_eq!(
            unopt, after,
            "optimizer invariance failed for `{q}` -> {opt:?}"
        );
        unopt
    };

    // 1. Chimeric M:1 row-coupling & native positive `pe` (Option A excludes `c_dom_only`):
    assert!(eval_checked("protein(pe = 1 AND len = 62)").is_empty());
    assert!(eval_checked("protein(ABS(pe - 1) <= 0 AND len = 62)").is_empty());
    assert!(eval_checked("protein(ABS(pe - 1) <= 0 AND ABS(len - 62) <= 0)").is_empty());
    assert_eq!(
        eval_checked("protein(len = 50 AND (ABS(len - 62) <= 0 OR arch = 'PF00069'))"),
        eval_checked("protein(len = 50 AND (len = 62 OR arch = 'PF00069'))")
    );
    assert!(eval_checked("protein(pe = 2 AND len = 62)").contains(fx.c_chim));
    assert!(!eval_checked("protein(pe = 1 OR arch = 'PF00069')").contains(fx.c_dom_only));

    // 2. Chimeric double-negation & nested Mixed And-of-Or invariance:
    for q in [
        "protein(len = 50 AND NOT (NOT (len = 62)))",
        "protein(len = 50 AND (NOT (NOT (len = 62)) OR len = 999))",
        "protein(NOT (NOT (len = 50) OR NOT (len = 62)))",
        "protein(len = 50 AND ((len = 62 AND arch = 'PF00069') OR gravy < -5.0))",
        "protein(len = 50 AND (len = 62 AND arch = 'PF00069'))",
        "protein(description ~= 'Alpha' AND description !~= 'Beta')",
        "protein(len NOT BETWEEN 0 AND 65535)",
        "protein(gravy NOT BETWEEN -5.0 AND 5.0)",
        "protein(tm_helices NOT BETWEEN 0 AND 255)",
        "protein(family_id NOT BETWEEN 0 AND 4294967294)",
        "protein(family_id = 0 AND family_id = 1)",
        "protein(gravy >= -5.0)",
        "protein(tm_helices >= 0)",
        "protein(longest_idr >= 0)",
        "protein(has_3d = false)",
        "protein(has_3d != true)",
        "protein(NOT (has_3d = true))",
        "protein(chain(ALL))",
        "protein(clusters_of(ALL))",
        "protein(clusters_of(arch = 'PF00069'))",
    ] {
        let _ = eval_checked(q);
    }
    assert!(eval_checked("protein(len = 50 AND NOT (NOT (len = 62)))").contains(fx.c_chim));
    assert!(eval_checked("protein(len NOT BETWEEN 0 AND 65535)").is_empty());
    assert!(eval_checked("protein(has_3d = false)").is_empty());
    assert!(eval_checked("protein(has_3d != true)").is_empty());
    assert!(eval_checked("protein(NOT (has_3d = true))").is_empty());
    assert!(eval_checked("protein(family_id = 0 AND family_id = 1)").contains(fx.c_chim));
    assert_eq!(
        eval_checked("protein(chain(ALL))"),
        eval_checked("protein(has_3d = true)")
    );

    // 3. Multi-chain 1:N zero-smearing & scope invariance (`s_multi -> {c_n1, c_n2}`):
    let mc_q = "protein(len = 65 AND (arch = 'PF00069' OR gravy > 10.0))";
    let mc_full = eval_checked(mc_q);
    assert!(mc_full.contains(fx.c_n1));
    assert!(
        !mc_full.contains(fx.c_n2),
        "1:N chain c_n2 (lacking PF00069) must NOT be smeared from c_n1"
    );
    let mut scope_n2 = RoaringBitmap::new();
    scope_n2.insert(fx.c_n2);
    let mc_narrow = eval_p3d_chain_filter_expr_with_precision(
        &fx.p3d,
        &services,
        &FilterExpr::parse(&format!("accession = '1MN2_A' AND ({mc_q})"))?,
        FilterFloatPrecision::Quantized,
    )?;
    assert_eq!(&mc_full & &scope_n2, mc_narrow);

    // 4. Positive `ABS(...)` parity & `FilterScope::Protein` tautology on DomainSlice-only + chimeric:
    assert_eq!(
        eval_checked("protein(ABS(len - 50) > 20)"),
        eval_checked("protein(ABS(len - 50) >= 21)")
    );
    assert_eq!(
        eval_checked("protein(ABS(gravy) >= 0)"),
        eval_checked("protein(ABS(gravy) > 0 OR ABS(gravy) = 0)")
    );
    assert_eq!(
        eval_checked("protein(ABS(len) >= 0)"),
        eval_checked("protein(len >= 0)")
    );
    assert!(!eval_checked("protein(ABS(gravy) >= 0)").contains(fx.c_dom_only));
    assert!(
        !eval_checked("protein(NOT (len = 40) AND NOT (arch = 'PF00069'))").contains(fx.c_orphan)
    );
    Ok(())
}

#[test]
fn test_protein_scope_universe_mask_preserves_secondary_joined_seq() -> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    // Mask out the first chimeric sequence `sp|P40004|CHMA_HUMAN` (len=50), keeping
    // `sp|P40004|CHMB_HUMAN` (len=62) active!
    let excluded_sid = fx
        .sprot_svc
        .reader()
        .metadata()
        .lookup_accession("sp|P40004|CHMA_HUMAN")
        .expect("P40004 CHMA")
        .get();
    let mut masked_sprot = fx.sprot_svc.clone();
    let mut mask = RoaringBitmap::new();
    for sid in 0..fx.sprot_svc.reader().metadata().num_seqs() {
        if sid != excluded_sid {
            mask.insert(sid);
        }
    }
    masked_sprot.universe_mask_len = Some(mask.len());
    masked_sprot.universe_mask = Some(Arc::new(mask));

    let services = [&masked_sprot, &fx.pfam_svc, &fx.uniref_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };
    // `c_chim` must remain in `linked_scope` and `protein_owned_slices` via its unmasked row (len = 62, pe = 2).
    assert!(eval("protein(ALL)").contains(fx.c_chim));
    assert!(eval("protein(len = 62)").contains(fx.c_chim));
    assert!(!eval("protein(len = 50)").contains(fx.c_chim));
    Ok(())
}

#[test]
fn proptest_protein_scope_multivault_boolean_and_optimizer_laws() -> anyhow::Result<()> {
    const LEAF_POOL: &[&str] = &[
        "reviewed = true",
        "reviewed = false",
        "reviewed != true",
        "reviewed != false",
        "is_centroid = true",
        "is_centroid != true",
        "has_signal_peptide = true",
        "has_signal_peptide != true",
        "has_intact_n_term = true",
        "has_intact_n_term != true",
        "has_intact_c_term = true",
        "has_intact_c_term != true",
        "has_3d = true",
        "has_3d != true",
        "pe = 1",
        "pe != 1",
        "len = 50",
        "len = 62",
        "len = 65",
        "len != 60",
        "gravy >= -5.0",
        "arch = 'PF00069'",
        "arch != 'PF00069'",
        "tier = 'full'",
        "description ~= 'Alpha'",
        "description !~= 'Beta'",
        "gene NOT IN ('KIN1', 'CHMA')",
        "chain(plddt >= 90)",
    ];
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let opt_cfg = crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
    let non_chim = {
        let mut bm = fx.u_p3d.clone();
        bm.remove(fx.c_chim);
        bm
    };

    let strat = proptest::sample::select(LEAF_POOL)
        .prop_map(str::to_owned)
        .prop_recursive(2, 6, 2, |inner| {
            prop_oneof![
                1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
                2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
                2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
            ]
        });

    let mut runner =
        proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(48));
    runner
        .run(&(strat.clone(), strat), |(a, b)| {
            let eval_p = |inner: &str| {
                let e = FilterExpr::parse(&format!("protein({inner})")).unwrap();
                let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &services, &e).unwrap();
                let opt = crate::dsl::optimize_filter_expr_with_config(&e, opt_cfg).expr;
                let after = eval_p3d_chain_filter_expr(&fx.p3d, &services, &opt).unwrap();
                prop_assert_eq!(
                    &unopt,
                    &after,
                    "opt mismatch for protein({}): {:?}",
                    inner,
                    opt
                );
                Ok(unopt)
            };
            let full_scope = eval_p("ALL")?;
            let pa = eval_p(&a)?;
            let pb = eval_p(&b)?;
            prop_assert!(pa.is_subset(&full_scope));
            prop_assert!(pb.is_subset(&full_scope));
            prop_assert!(!pa.contains(fx.c_orphan));
            prop_assert!(!pa.contains(fx.c_dom_only));

            // Inner disjunctive De Morgan holds unconditionally across ALL chains:
            let lhs_or = eval_p(&format!("NOT (({a}) OR ({b}))"))?;
            let rhs_or = eval_p(&format!("(NOT ({a})) AND (NOT ({b}))"))?;
            prop_assert_eq!(lhs_or, rhs_or);

            // Inner conjunctive negation: `NOT A OR NOT B ⊆ NOT (A AND B)` unconditionally,
            // and exact equality on non-chimeric chains:
            let not_and = eval_p(&format!("NOT (({a}) AND ({b}))"))?;
            let or_not = eval_p(&format!("(NOT ({a})) OR (NOT ({b}))"))?;
            prop_assert!(or_not.is_subset(&not_and));
            prop_assert_eq!(&or_not & &non_chim, &not_and & &non_chim);
            Ok(())
        })
        .expect("multi-vault protein(...) proptest");
    Ok(())
}

#[test]
fn proptest_67_field_u_p3d_boolean_algebra_and_de_morgan_laws() -> anyhow::Result<()> {
    let fx = build_demorgan_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc];
    let mut runner =
        proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(64));
    runner
        .run(&(arb_chain_expr(), arb_chain_expr()), |(a, b)| {
            let bm_a = eval_p3d_chain_filter_expr(&fx.p3d, &services, &a).unwrap();
            let bm_b = eval_p3d_chain_filter_expr(&fx.p3d, &services, &b).unwrap();
            let bm_not_a = eval_p3d_chain_filter_expr(
                &fx.p3d,
                &services,
                &FilterExpr::Not(Box::new(a.clone())),
            )
            .unwrap();
            prop_assert!((&bm_a & &bm_not_a).is_empty());
            prop_assert_eq!(&bm_a | &bm_not_a, fx.u_p3d.clone());

            // De Morgan: NOT (A AND B) == (NOT A) OR (NOT B)
            let lhs = eval_p3d_chain_filter_expr(
                &fx.p3d,
                &services,
                &FilterExpr::Not(Box::new(FilterExpr::And(vec![a.clone(), b.clone()]))),
            )
            .unwrap();
            let rhs = eval_p3d_chain_filter_expr(
                &fx.p3d,
                &services,
                &FilterExpr::Or(vec![
                    FilterExpr::Not(Box::new(a)),
                    FilterExpr::Not(Box::new(b)),
                ]),
            )
            .unwrap();
            prop_assert_eq!(lhs, rhs);
            let _ = bm_b;
            Ok(())
        })
        .expect("67-field U_p3d De Morgan proptest");
    Ok(())
}

#[test]
fn test_option_a_protein_scope_excludes_domain_only_and_zero_full_length_catalog()
-> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };

    // Option A: `c_dom_only` is strictly excluded from ALL `protein(...)` queries, while
    // remaining queryable at top-level `WHERE arch = 'PF00069'`.
    assert!(eval("arch = 'PF00069'").contains(fx.c_dom_only));
    for q in [
        "protein(ALL)",
        "protein(arch = 'PF00069')",
        "protein(arch != 'PF00069')",
        "protein(NOT (reviewed = true))",
        "protein(reviewed != true)",
        "protein(reviewed = false)",
        "protein(NOT (pe >= 1))",
        "protein(pe = 0)",
        "protein(NOT (has_3d = true))",
        "protein(has_3d != true)",
        "protein(has_3d = false)",
        "protein(len NOT BETWEEN 0 AND 65535)",
    ] {
        let bm = eval(q);
        assert!(
            !bm.contains(fx.c_dom_only),
            "DomainSlice-only chain must be excluded from `{q}`, got {bm:?}"
        );
        assert!(
            !bm.contains(fx.c_orphan),
            "Orphan chain must be excluded from `{q}`, got {bm:?}"
        );
    }

    // Zero `FullLengthProtein` vaults (`pfam_a` only): `protein(...)` cleanly returns empty,
    // while zero-`.pdom` vaults (`sprot`/`uniref` without Pfam families) MUST still fail closed on `arch`.
    for q in [
        "protein(ALL)",
        "protein(arch = 'PF00069')",
        "protein(arch != 'PF00069')",
        "protein(NOT (reviewed = true))",
    ] {
        let bm = eval_p3d_chain_filter_expr(&fx.p3d, &[&fx.pfam_svc], &FilterExpr::parse(q)?)?;
        assert!(bm.is_empty(), "pfam-only `{q}` must return empty");
    }
    assert!(
        eval_p3d_chain_filter_expr(
            &fx.p3d,
            &[&fx.sprot_svc],
            &FilterExpr::parse("protein(arch = 'PF00069')")?,
        )
        .is_err(),
        "zero-.pdom catalog must fail closed on `protein(arch = ...)`"
    );
    Ok(())
}

#[test]
fn test_all_67_canonical_fields_protein_scope_complement_and_boolean_polarity() -> anyhow::Result<()>
{
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };
    let full_scope = eval("protein(ALL)");
    let non_chim = {
        let mut bm = full_scope.clone();
        bm.remove(fx.c_chim);
        bm
    };

    // All 67 canonical fields satisfy `protein(f != v) == protein(NOT (f = v))` and stay within `full_length_scope`.
    for &(pos_raw, neg_opt) in ALL_67_CANONICAL_CLAUSE_PAIRS {
        let pos_bm = eval(&format!("protein({pos_raw})"));
        let not_bm = eval(&format!("protein(NOT ({pos_raw}))"));
        assert!(
            pos_bm.is_subset(&full_scope),
            "subset violated for {pos_raw}"
        );
        assert!(
            not_bm.is_subset(&full_scope),
            "subset violated for NOT {pos_raw}"
        );
        assert!((&pos_bm & &not_bm).is_empty(), "overlap for {pos_raw}");
        assert_eq!(&pos_bm | &not_bm, full_scope, "partition for {pos_raw}");
        if let Some(neg_raw) = neg_opt {
            // Skip `f = false` entries here (tested explicitly with `!=` below) because on chimeric chains
            // `f = false` is positive existential while `f != true` is negated.
            if !neg_raw.contains(" = false") && !neg_raw.contains(" = true") {
                let inline_bm = eval(&format!("protein({neg_raw})"));
                assert_eq!(
                    inline_bm, not_bm,
                    "protein({neg_raw}) diverged from protein(NOT ({pos_raw}))"
                );
            }
        }
    }

    // All 6 boolean fields satisfy `f != v == NOT (f = v)` unconditionally on both top-level `U_p3d` and `protein(...)`:
    for field in [
        "reviewed",
        "is_centroid",
        "has_3d",
        "has_signal_peptide",
        "has_intact_n_term",
        "has_intact_c_term",
    ] {
        for v in ["true", "false"] {
            assert_eq!(
                eval(&format!("{field} != {v}")),
                eval(&format!("NOT ({field} = {v})")),
                "top-level {field} != {v} vs NOT ({field} = {v})"
            );
            assert_eq!(
                eval(&format!("protein({field} != {v})")),
                eval(&format!("protein(NOT ({field} = {v}))")),
                "protein({field} != {v}) vs protein(NOT ({field} = {v}))"
            );
        }
    }

    // Key Option A identities:
    assert_eq!(eval("protein(pe = 0)"), eval("protein(NOT (pe >= 1))"));
    assert_eq!(
        &eval("protein(pe != 1)") & &non_chim,
        &eval("protein(pe = 0 OR pe >= 2)") & &non_chim
    );
    assert!(eval("protein(has_3d = false)").is_empty());
    assert!(eval("protein(has_3d != true)").is_empty());
    assert!(eval("protein(NOT (has_3d = true))").is_empty());
    assert!(eval("protein(len NOT BETWEEN 0 AND 65535)").is_empty());
    Ok(())
}

#[test]
fn test_chimeric_m1_boolean_polarity_and_optimizer_invariance() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let core = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"; // len 40
    // Row A: sp| reviewed=true, centroid=true, signal peptide (MKTIILSYIFCLVFA prefix), intact termini
    let seq_a = format!("MKTIILSYIFCLVFA{core}"); // len 55
    // Row B: tr| reviewed=false, delta member in same cluster (is_centroid=false), no signal peptide,
    // Fragment in description (so has_intact_n_term=false, has_intact_c_term=false)
    let seq_b = format!("DDDDDDDDDDDDDDD{core}"); // len 55

    let p3d_path = tmp.path().join("chim_bool.p3d");
    let mut pw = StructureVaultWriter::new();
    push_fixture_chain(
        &mut pw,
        FixtureChainSpec {
            acc: "1CHB_A",
            sec: Some("P77777"),
            seq_str: core,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 38,
            cof: None,
        },
    )?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P77777|CHM1_HUMAN DE Chimeric reviewed centroid OS=Homo sapiens OX=9606 PE=1 SV=1\n",
            "#=GS tr|P77777|CHM2_HUMAN DE Chimeric unreviewed (Fragment) OS=Homo sapiens OX=9606 PE=4 SV=1\n",
            "sp|P77777|CHM1_HUMAN {seq_a}\n",
            "tr|P77777|CHM2_HUMAN {seq_b}\n//\n",
        ),
        seq_a = seq_a,
        seq_b = seq_b,
    );
    let fl_svc = build_test_vault_svc(
        tmp.path(),
        "chim_bool.pvault",
        &sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    let services = [&fl_svc];
    let opt_cfg = crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
    let eval_checked = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap();
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&p3d, &services, &expr).unwrap();
        let opt = crate::dsl::optimize_filter_expr_with_config(&expr, opt_cfg).expr;
        let after = eval_p3d_chain_filter_expr(&p3d, &services, &opt).unwrap();
        assert_eq!(unopt, after, "optimizer drift on chimeric `{q}` -> {opt:?}");
        unopt
    };

    // Row A has reviewed=true & is_centroid=true; Row B has reviewed=false & is_centroid=false.
    // On this chimeric M:1 chain:
    //   - `protein(f = true)` matches (via Row A) AND `protein(f = false)` matches (via Row B)
    //   - `protein(f = true AND f = false)` is EMPTY (single-row coupling)
    //   - `protein(f != true) == protein(NOT (f = true)) == EMPTY` (Row A witnesses `true`!)
    //   - `protein(f != false) == protein(NOT (f = false)) == EMPTY` (Row B witnesses `false`!)
    //   - `protein(f = true AND f != false)` is EMPTY (and optimizer MUST NOT fold `f != false` into `f = true`!)
    for field in [
        "reviewed",
        "is_centroid",
        "has_signal_peptide",
        "has_intact_n_term",
        "has_intact_c_term",
    ] {
        let pos_t = eval_checked(&format!("protein({field} = true)"));
        let pos_f = eval_checked(&format!("protein({field} = false)"));
        let ne_t = eval_checked(&format!("protein({field} != true)"));
        let ne_f = eval_checked(&format!("protein({field} != false)"));
        let not_t = eval_checked(&format!("protein(NOT ({field} = true))"));
        let not_f = eval_checked(&format!("protein(NOT ({field} = false))"));
        assert_eq!(
            ne_t, not_t,
            "chimeric {field} != true vs NOT ({field} = true)"
        );
        assert_eq!(
            ne_f, not_f,
            "chimeric {field} != false vs NOT ({field} = false)"
        );
        assert!(
            eval_checked(&format!("protein({field} = true AND {field} = false)")).is_empty(),
            "chimeric single-row coupling for {field}"
        );
        // Optimizer invariance for mixed positive + negated boolean conjunctions:
        assert_eq!(
            eval_checked(&format!("protein({field} = true AND {field} != false)")),
            &pos_t & &ne_f
        );
        assert_eq!(
            eval_checked(&format!("protein({field} = false AND {field} != true)")),
            &pos_f & &ne_t
        );
    }
    // Confirm reviewed & is_centroid truly split across the two chimeric rows on chain 0:
    for field in ["reviewed", "is_centroid"] {
        assert!(eval_checked(&format!("protein({field} = true)")).contains(0));
        assert!(eval_checked(&format!("protein({field} = false)")).contains(0));
        assert!(eval_checked(&format!("protein({field} != true)")).is_empty());
        assert!(eval_checked(&format!("protein({field} != false)")).is_empty());
        assert!(eval_checked(&format!("protein({field} = true AND {field} != false)")).is_empty());
    }
    Ok(())
}

#[test]
fn test_warm_oncelock_narrow_scope_clipping() -> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let eval = |q: &str| {
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
    };

    // Broad `protein(ALL)` warms `JoinedVaultTopology::global_protein_ownership` (`OnceLock`),
    // followed by a narrow `accession = 'AF-P10001-F1' AND protein(...)` branch in the SAME query.
    let narrow_only = eval("accession = 'AF-P10001-F1' AND protein(reviewed = true)");
    assert_eq!(narrow_only.iter().collect::<Vec<_>>(), vec![fx.c_shared]);

    // Branch 1 warms OnceLock on `U_p3d`; Branch 2 enters `protein(...)` with `entry_scope = {c_shared}`.
    let warm_then_narrow_and =
        eval("protein(pe = 5) OR (accession = 'AF-P10001-F1' AND protein(reviewed = true))");
    assert_eq!(
        warm_then_narrow_and, narrow_only,
        "warm OnceLock must clip narrow entry_scope strictly to {{c_shared}}"
    );

    // Warm OnceLock followed by narrow branch targeting `c_dom_only` (must yield empty, never leak global slices):
    let warm_then_dom_only =
        eval("protein(pe = 5) OR (accession = 'AF-D30003-F1' AND protein(ALL))");
    assert!(
        warm_then_dom_only.is_empty(),
        "narrow DomainSlice-only branch must stay empty even with warm global OnceLock"
    );

    // Warm OnceLock followed by narrow negated & nested mixed protein(...) branches:
    let warm_then_neg =
        eval("protein(pe = 5) OR (accession = 'AF-Q20002-F1' AND protein(NOT (reviewed = true)))");
    assert_eq!(
        warm_then_neg.iter().collect::<Vec<_>>(),
        vec![fx.c_uniref_only]
    );
    Ok(())
}

#[test]
fn test_from_structures_abs_relational_tautologies_exclude_orphans_and_clusters_of_conformations()
-> anyhow::Result<()> {
    let fx = build_multi_vault_authority_fixture()?;
    let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
    let eval_both = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).unwrap();
        let opt_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &expr).unwrap();
        let unopt_bm = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &services, &expr).unwrap();
        assert_eq!(opt_bm, unopt_bm, "opt vs unopt drift for `{q}`");
        opt_bm
    };

    // Bug #2: Relational ABS tautologies on `FROM structures` MUST strictly exclude `fx.c_orphan`
    // and match their direct positive presence predicates identically.
    for (abs_q, direct_q) in [
        ("ABS(cluster_size - 10) >= 0", "cluster_size >= 0"),
        ("ABS(cluster_size - 10) > -1", "cluster_size >= 0"),
        ("ABS(centroid_len - 100) >= 0", "centroid_len >= 0"),
        ("ABS(pct_id - 50) >= 0", "pct_id >= 0"),
        ("ABS(cov - 50) >= 0", "cov >= 0"),
        (
            "ABS(conserved_pct - 50) >= 0",
            "conserved_pct BETWEEN 0.0 AND 100.0",
        ),
    ] {
        let abs_bm = eval_both(abs_q);
        let direct_bm = eval_both(direct_q);
        assert_eq!(abs_bm, direct_bm, "`{abs_q}` != `{direct_q}`");
        assert!(
            !abs_bm.contains(fx.c_orphan),
            "orphan chain must be excluded by `{abs_q}`"
        );
        assert!(!abs_bm.is_empty(), "joined chains must match `{abs_q}`");
    }

    // 1D-only cluster member parity for `clusters_of(... ABS(conformations - 1) >= 0 ...)`:
    // Build a 1-cluster vault containing linked chain `c0` (len=40) and unlinked 1D-only sibling
    // `s1` (len=500, has_3d=false).
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let long_seq = "A".repeat(500);
    let short_seq = "A".repeat(40);
    let p3d_path = tmp.path().join("clust_conf.p3d");
    let mut pw = StructureVaultWriter::new();
    push_fixture_chain(
        &mut pw,
        FixtureChainSpec {
            acc: "AF-P99001-F1",
            sec: Some("P99001"),
            seq_str: &short_seq,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 90,
            cof: None,
        },
    )?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let short_aligned = format!("{short_seq}{}", "-".repeat(460));
    let sto_linked = format!(
        "# STOCKHOLM 1.0\n#=GF ID ClustTest\n#=GF AC PF88888.1\nsp|P99001|CL0001_HUMAN {short_aligned}\nsp|P99002|CL0002_HUMAN {long_seq}\n//\n"
    );
    let svc = build_test_vault_svc(
        tmp.path(),
        "clust_conf.pvault",
        &sto_linked,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    let svcs = [&svc];
    assert_eq!(
        eval_p3d_chain_filter_expr(&p3d, &svcs, &FilterExpr::parse("cluster_size >= 2")?)?.len(),
        1,
        "linked chain must join to the 2-member cluster"
    );

    // False-positive guard: 1D-only member `CL0001_1D_ONLY` has len=500 but `has_3d=false` (NULL conformations)
    let fp_abs = eval_p3d_chain_filter_expr(
        &p3d,
        &svcs,
        &FilterExpr::parse("clusters_of(len >= 500 AND ABS(conformations - 1) >= 0)")?,
    )?;
    let fp_dir = eval_p3d_chain_filter_expr(
        &p3d,
        &svcs,
        &FilterExpr::parse("clusters_of(len >= 500 AND conformations >= 1)")?,
    )?;
    assert!(fp_abs.is_empty());
    assert_eq!(fp_abs, fp_dir);

    // False-negative guard: `NOT (ABS(conformations - 1) >= 0)` matches 1D-only sibling `CL0001_1D_ONLY`
    let fn_abs = eval_p3d_chain_filter_expr(
        &p3d,
        &svcs,
        &FilterExpr::parse("clusters_of(NOT (ABS(conformations - 1) >= 0))")?,
    )?;
    let fn_dir = eval_p3d_chain_filter_expr(
        &p3d,
        &svcs,
        &FilterExpr::parse("clusters_of(NOT (conformations >= 1))")?,
    )?;
    assert_eq!(fn_abs.len(), 1);
    assert_eq!(fn_abs, fn_dir);
    Ok(())
}

fn build_extended_pvtax(dir: &std::path::Path) -> anyhow::Result<Arc<TaxPvtaxView>> {
    let tax_dir = dir.join("taxdump_ext");
    std::fs::create_dir_all(&tax_dir)?;
    std::fs::write(
        tax_dir.join("nodes.dmp"),
        concat!(
            "1\t|\t1\t|\tno rank\t|\n",
            "2\t|\t1\t|\tsuperkingdom\t|\n",
            "2759\t|\t1\t|\tsuperkingdom\t|\n",
            "40674\t|\t2759\t|\tclass\t|\n",
            "9606\t|\t40674\t|\tspecies\t|\n",
            "10090\t|\t40674\t|\tspecies\t|\n",
            "562\t|\t2\t|\tspecies\t|\n",
            "300852\t|\t2\t|\tspecies\t|\n",
        ),
    )?;
    std::fs::write(
        tax_dir.join("names.dmp"),
        concat!(
            "1\t|\troot\t|\t\t|\tscientific name\t|\n",
            "2\t|\tBacteria\t|\t\t|\tscientific name\t|\n",
            "2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n",
            "40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n",
            "9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
            "10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
            "562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n",
            "300852\t|\tThermus thermophilus HB8\t|\t\t|\tscientific name\t|\n",
        ),
    )?;
    let pvtax_path = dir.join("tax_ext.pvtax");
    let src = TaxonomyInputSource::detect(&tax_dir)?;
    TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "test")?;
    Ok(Arc::new(TaxPvtaxView::open(
        &pvtax_path,
        IntegrityPolicy::VerifyAllCrc32c,
    )?))
}

struct Bug3SpeciesFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    svc_a: VaultService<LocalMmapStorage>,
    svc_b: VaultService<LocalMmapStorage>,
    c_human: u32,
    c_thermus: u32,
    c_untaxed: u32,
}

fn build_bug3_species_fixture() -> anyhow::Result<Bug3SpeciesFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_extended_pvtax(tmp.path())?;
    let seq_h = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
    let seq_t = "MDDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHHHHHHHGGGGGGGGG";
    let seq_u = "MSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVVVLLLLLLLLLLIIIIIIIII";

    let p3d_path = tmp.path().join("bug3_species.p3d");
    let mut pw = StructureVaultWriter::new();
    for spec in [
        FixtureChainSpec {
            acc: "AF-P11111-F1",
            sec: Some("KIN_MOUSE"),
            seq_str: seq_h,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 92,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-T30085-F1",
            sec: None,
            seq_str: seq_t,
            tax: Some(300_852),
            src: StructureSource::AfdbProteome,
            qual_q: 88,
            cof: None,
        },
        FixtureChainSpec {
            acc: "7NTX_A",
            sec: Some("P22222"),
            seq_str: seq_u,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 42,
            cof: None,
        },
    ] {
        push_fixture_chain(&mut pw, spec)?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let sto_a = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P11111|KIN_MOUSE DE Cross-species mouse join OS=Mus musculus OX=10090 PE=1 SV=1\n",
            "sp|P11111|KIN_MOUSE {seq_h}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|T30085|THRM_MOUSE DE Conflicting mouse join OS=Mus musculus OX=10090 PE=1 SV=1\n",
            "sp|T30085|THRM_MOUSE {seq_t}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P22222|UNTX_MOUSE DE Untaxed chain mouse join OS=Mus musculus OX=10090 PE=1 SV=1\n",
            "sp|P22222|UNTX_MOUSE {seq_u}\n//\n",
        ),
        seq_h = seq_h,
        seq_t = seq_t,
        seq_u = seq_u,
    );
    let sto_b = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|T30085|THRM_THET8 DE Thermus UniProt OS format OS=Thermus thermophilus (strain ATCC 27634 / DSM 579 / HB8) OX=300852 PE=1 SV=1\n",
            "sp|T30085|THRM_THET8 {seq_t}\n//\n",
        ),
        seq_t = seq_t,
    );
    let svc_a = build_test_vault_svc(
        tmp.path(),
        "bug3_a.pvault",
        &sto_a,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    let svc_b = build_test_vault_svc(
        tmp.path(),
        "bug3_b.pvault",
        &sto_b,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    let cid = |acc: &str| {
        p3d.companion_p1d()
            .metadata()
            .lookup_accession(acc)
            .expect(acc)
            .get()
    };
    Ok(Bug3SpeciesFixture {
        _tmp: tmp,
        c_human: cid("AF-P11111-F1"),
        c_thermus: cid("AF-T30085-F1"),
        c_untaxed: cid("7NTX_A"),
        p3d,
        svc_a,
        svc_b,
    })
}

#[test]
fn test_bug3_species_tax_authority_disjointness_and_non_top29_scientific_names()
-> anyhow::Result<()> {
    let fx = build_bug3_species_fixture()?;

    for services in [[&fx.svc_a, &fx.svc_b], [&fx.svc_b, &fx.svc_a]] {
        let eval_both = |q: &str| -> RoaringBitmap {
            let expr = FilterExpr::parse(q).expect(q);
            let opt = eval_p3d_chain_filter_expr(&fx.p3d, &services, &expr).expect(q);
            let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &services, &expr).expect(q);
            assert_eq!(opt, unopt, "opt vs unopt mismatch for `{q}`");
            opt
        };

        // Bug #3: authoritative `.p3d.p1d` `tax_id = 9606` masks cross-species `MOUSE` joins.
        assert!(eval_both("tax_id = 9606 AND species = 'MOUSE'").is_empty());
        assert!(eval_both("tax_id = 9606 AND species = 'Mus musculus'").is_empty());
        assert_eq!(
            eval_both("species = 'HUMAN'").iter().collect::<Vec<_>>(),
            vec![fx.c_human]
        );
        assert_eq!(
            eval_both("species = 'MOUSE'").iter().collect::<Vec<_>>(),
            vec![fx.c_untaxed]
        );
        assert_eq!(
            eval_both("species != 'MOUSE'"),
            eval_both("NOT (species = 'MOUSE')")
        );
        assert!(eval_both("species != 'MOUSE'").contains(fx.c_human));
        assert!(eval_both("species != 'MOUSE'").contains(fx.c_thermus));

        // Non-top-29 authoritative `tax_id = 300852` matches both NCBI pvtax & UniProt OS= strings
        // identically across service attachment permutations while rejecting conflicting `MOUSE`.
        for q in [
            "species = 'Thermus thermophilus HB8'",
            "species ~= 'Thermus'",
            "species ^= 'Thermus thermophilus'",
            "species = 'Thermus thermophilus (strain ATCC 27634 / DSM 579 / HB8)'",
        ] {
            assert_eq!(
                eval_both(q).iter().collect::<Vec<_>>(),
                vec![fx.c_thermus],
                "non-top-29 scientific name failed for `{q}`"
            );
        }
        assert!(eval_both("tax_id = 300852 AND species = 'MOUSE'").is_empty());
        assert_eq!(
            eval_both("tax_id = 10090").iter().collect::<Vec<_>>(),
            vec![fx.c_untaxed]
        );
    }
    Ok(())
}

struct ClustersSemanticsFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    uniref_svc: VaultService<LocalMmapStorage>,
    pfam_svc: VaultService<LocalMmapStorage>,
    c_long_kin: u32,
    c_mate: u32,
    c_other: u32,
    c_dom_only: u32,
    c_orphan: u32,
    c_chim: u32,
}

struct ClustersSemanticsSeqs {
    dom_kin: &'static str,
    long_kin: String,
    mate: String,
    unlinked_hum: String,
    other: String,
    unlinked_short: String,
    dom_only: String,
    orphan: &'static str,
    chim_core: &'static str,
    chim_a: String,
    chim_b: String,
}

impl ClustersSemanticsSeqs {
    fn new() -> Self {
        let dom_kin = "MACDEFGHIKLMNPQRSTVWYACDEFGHIK";
        let chim_core = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        Self {
            dom_kin,
            long_kin: format!("{dom_kin}{}", "A".repeat(90)),
            mate: format!("MGGGGGGGGGG{}", "V".repeat(59)),
            unlinked_hum: format!("MKKKKKKKKKK{}", "L".repeat(69)),
            other: format!("{dom_kin}{}", "S".repeat(45)),
            unlinked_short: format!("MTTTTTTTTTT{}", "I".repeat(39)),
            dom_only: format!("{dom_kin}{}", "N".repeat(30)),
            orphan: "MPPPPPPPPPPGGGGGGGGGGSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVV",
            chim_core,
            chim_a: format!("MIIIIIVVVV{chim_core}"),
            chim_b: format!("MDDDDDDEEEEEEKKKKKKRRR{chim_core}"),
        }
    }
}

fn build_clusters_semantics_p3d(
    dir: &std::path::Path,
    s: &ClustersSemanticsSeqs,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let p3d_path = dir.join("clusters_sem.p3d");
    let mut pw = StructureVaultWriter::new();
    for spec in [
        FixtureChainSpec {
            acc: "AF-P10001-F1",
            sec: Some("KIN1_HUMAN"),
            seq_str: &s.long_kin,
            tax: Some(9606),
            src: StructureSource::AfdbSwissProt,
            qual_q: 94,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-Q20002-F1",
            sec: Some("MATE_ECOLI"),
            seq_str: &s.mate,
            tax: Some(562),
            src: StructureSource::AfdbProteome,
            qual_q: 84,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-Q30003-F1",
            sec: Some("OTHR_ECOLI"),
            seq_str: &s.other,
            tax: Some(562),
            src: StructureSource::AfdbProteome,
            qual_q: 82,
            cof: None,
        },
        FixtureChainSpec {
            acc: "AF-D90009-F1",
            sec: Some("DOM9_HUMAN"),
            seq_str: &s.dom_only,
            tax: Some(9606),
            src: StructureSource::AfdbProteome,
            qual_q: 80,
            cof: None,
        },
        FixtureChainSpec {
            acc: "7ORP_X",
            sec: None,
            seq_str: s.orphan,
            tax: None,
            src: StructureSource::WwPdb,
            qual_q: 40,
            cof: None,
        },
        FixtureChainSpec {
            acc: "1CHM_A",
            sec: Some("P40004"),
            seq_str: s.chim_core,
            tax: Some(9606),
            src: StructureSource::WwPdb,
            qual_q: 38,
            cof: None,
        },
    ] {
        push_fixture_chain(&mut pw, spec)?;
    }
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

fn build_clusters_semantics_vaults(
    dir: &std::path::Path,
    s: &ClustersSemanticsSeqs,
    pvtax: &Arc<TaxPvtaxView>,
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
) -> anyhow::Result<(
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
)> {
    let sprot_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P10001|KIN1_HUMAN DE Long reviewed kinase OS=Homo sapiens OX=9606 GN=KIN1 PE=1 SV=1\n",
            "sp|P10001|KIN1_HUMAN {long_kin}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P40004|CHMA_HUMAN DE Alpha chimeric OS=Homo sapiens OX=9606 GN=CHMA PE=1 SV=1\n",
            "sp|P40004|CHMA_HUMAN {chim_a}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS sp|P40004|CHMB_HUMAN DE Beta chimeric OS=Homo sapiens OX=9606 GN=CHMB PE=2 SV=1\n",
            "sp|P40004|CHMB_HUMAN {chim_b}\n//\n",
        ),
        long_kin = s.long_kin,
        chim_a = s.chim_a,
        chim_b = s.chim_b,
    );
    let sprot_svc = build_test_vault_svc(
        dir,
        "sprot_cl.pvault",
        &sprot_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        pvtax,
        p3d,
    )?;

    let uniref_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GS UniRef100_P10001 DE Long kinase homolog OS=Homo sapiens OX=9606\n",
            "#=GS UniRef100_Q20002 DE Cluster mate OS=Escherichia coli OX=562\n",
            "#=GS UniRef100_U1D_HUM DE 1D-only human seed OS=Homo sapiens OX=9606\n",
            "UniRef100_P10001 {long_kin}\n",
            "UniRef100_Q20002 {mate}{pad_mate}\n",
            "UniRef100_U1D_HUM {unlinked_hum}{pad_1d_hum}\n//\n",
            "# STOCKHOLM 1.0\n",
            "#=GS UniRef100_Q30003 DE Unrelated bacterial protein OS=Escherichia coli OX=562\n",
            "#=GS UniRef100_U1D_SHORT DE 1D-only short bacterial sibling OS=Escherichia coli OX=562\n",
            "UniRef100_Q30003 {other}\n",
            "UniRef100_U1D_SHORT {unlinked_short}{pad_1d_short}\n//\n",
        ),
        long_kin = s.long_kin,
        mate = s.mate,
        pad_mate = "-".repeat(50),
        unlinked_hum = s.unlinked_hum,
        pad_1d_hum = "-".repeat(40),
        other = s.other,
        unlinked_short = s.unlinked_short,
        pad_1d_short = "-".repeat(25),
    );
    let uniref_svc = build_test_vault_svc(
        dir,
        "uniref_cl.pvault",
        &uniref_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        pvtax,
        p3d,
    )?;

    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
            "#=GS P10001_HUMAN/1-30 DE Kinase dom TaxID=9606\n",
            "#=GS Q30003_ECOLI/1-30 DE Unrelated shared-domain TaxID=562\n",
            "#=GS D90009_HUMAN/1-30 DE Domain-only kinase TaxID=9606\n",
            "P10001_HUMAN/1-30 {dom_kin}\n",
            "Q30003_ECOLI/1-30 {dom_kin}\n",
            "D90009_HUMAN/1-30 {dom_kin}\n//\n",
        ),
        dom_kin = s.dom_kin,
    );
    let pfam_svc = build_test_vault_svc(
        dir,
        "pfam_cl.pvault",
        &pfam_sto,
        VaultEntityKind::DomainSlice,
        Some(PfamTier::Seed),
        pvtax,
        p3d,
    )?;
    Ok((sprot_svc, uniref_svc, pfam_svc))
}

fn build_clusters_semantics_fixture() -> anyhow::Result<ClustersSemanticsFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_extended_pvtax(tmp.path())?;
    let seqs = ClustersSemanticsSeqs::new();
    let p3d = build_clusters_semantics_p3d(tmp.path(), &seqs)?;
    let (sprot_svc, uniref_svc, pfam_svc) =
        build_clusters_semantics_vaults(tmp.path(), &seqs, &pvtax, &p3d)?;
    let cid = |acc: &str| {
        p3d.companion_p1d()
            .metadata()
            .lookup_accession(acc)
            .expect(acc)
            .get()
    };
    Ok(ClustersSemanticsFixture {
        _tmp: tmp,
        c_long_kin: cid("AF-P10001-F1"),
        c_mate: cid("AF-Q20002-F1"),
        c_other: cid("AF-Q30003-F1"),
        c_dom_only: cid("AF-D90009-F1"),
        c_orphan: cid("7ORP_X"),
        c_chim: cid("1CHM_A"),
        p3d,
        sprot_svc,
        uniref_svc,
        pfam_svc,
    })
}

#[test]
fn test_bug4_protein_clusters_of_mixed_domain_full_length_monotonicity_k3_and_scope_invariance()
-> anyhow::Result<()> {
    let fx = build_clusters_semantics_fixture()?;
    let services = [&fx.sprot_svc, &fx.uniref_svc, &fx.pfam_svc];
    let eval_both = |q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).expect(q);
        let opt = eval_p3d_chain_filter_expr(&fx.p3d, &services, &expr).expect(q);
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &services, &expr).expect(q);
        assert_eq!(opt, unopt, "opt vs unopt drift for `{q}`");
        opt
    };

    let mut expected_cluster0 = RoaringBitmap::new();
    expected_cluster0.insert(fx.c_long_kin);
    expected_cluster0.insert(fx.c_mate);

    // 1. Mixed domain-layer + full-length monotonicity: `len > 100` evaluates on FullLengthProtein
    //    (NOT 30-aa DomainSlice) and expands within FullLengthProtein clusters only.
    for pred in [
        "family = 'PF00069' AND len > 100",
        "arch = 'PF00069' AND len > 100",
        "tier = 'seed' AND len > 100",
    ] {
        let p_bm = eval_both(&format!("protein({pred})"));
        let cl_bm = eval_both(&format!("protein(clusters_of({pred}))"));
        assert_eq!(p_bm.iter().collect::<Vec<_>>(), vec![fx.c_long_kin]);
        assert!(p_bm.is_subset(&cl_bm), "monotonicity failed for `{pred}`");
        assert_eq!(
            cl_bm, expected_cluster0,
            "cluster expansion mismatch for `{pred}`"
        );
        assert!(
            !cl_bm.contains(fx.c_other),
            "must not diffuse across pfam_a"
        );
        assert!(!cl_bm.contains(fx.c_dom_only));
        assert!(!cl_bm.contains(fx.c_orphan));
    }

    // 2. Disjunction monotonicity with 1D-only HUMAN seed (`UniRef100_U1D_HUM`, len=80):
    let pure_1d = eval_both("protein(clusters_of(species = 'HUMAN' AND len = 80))");
    assert_eq!(pure_1d, expected_cluster0);
    for domain_arm in ["family = 'PF00069'", "tier = 'seed'", "arch = 'PF00069'"] {
        let disj = eval_both(&format!(
            "protein(clusters_of((species = 'HUMAN' AND len = 80) OR {domain_arm}))"
        ));
        assert!(
            pure_1d.is_subset(&disj),
            "disjunction monotonicity failed for `{domain_arm}`"
        );
    }

    // 3. Strong Kleene K3: zero unannotated 1D-only negation leak, negated wrapper monotonicity,
    //    and `protein(...)` idempotence on Domain 2.
    assert!(!eval_both("protein(clusters_of(tier != 'seed'))").contains(fx.c_other));
    assert!(!eval_both("protein(clusters_of(family != 'PF00069'))").contains(fx.c_other));
    let neg_cl_a = eval_both("protein(clusters_of(NOT (clusters_of(len > 100))))");
    let neg_cl_b =
        eval_both("protein(clusters_of(NOT (clusters_of(len > 100 AND tier = 'seed'))))");
    assert!(neg_cl_a.contains(fx.c_other));
    assert!(neg_cl_a.is_subset(&neg_cl_b));
    let nested_prot_inner = FilterExpr::parse("len > 100 AND tier = 'seed'")?;
    let nested_prot_ast = FilterExpr::Protein(Box::new(FilterExpr::ClustersOf(Box::new(
        FilterExpr::Not(Box::new(FilterExpr::Protein(Box::new(nested_prot_inner)))),
    ))));
    assert_eq!(
        eval_p3d_chain_filter_expr(&fx.p3d, &services, &nested_prot_ast)?,
        eval_both("protein(clusters_of(NOT (len > 100 AND tier = 'seed')))")
    );

    // 4. Narrow entry_scope (< 25% of U_p3d) scope invariance (both cold and warm OnceLock):
    let narrow = eval_both(
        "accession = 'AF-Q20002-F1' AND protein(clusters_of(family = 'PF00069' AND len > 100))",
    );
    assert_eq!(narrow.iter().collect::<Vec<_>>(), vec![fx.c_mate]);
    let warm_narrow = eval_both(
        "protein(pe = 5) OR (accession = 'AF-Q20002-F1' AND protein(clusters_of(family = 'PF00069' AND len > 100)))",
    );
    assert_eq!(warm_narrow, narrow);

    // 5. Interaction with `AND` / nested `OR` and chimeric M:1 row-coupling:
    assert_eq!(
        eval_both("protein(len = 70 AND clusters_of(family = 'PF00069' AND len > 100))")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_mate]
    );
    assert!(
        eval_both(
            "protein(len = 50 AND (len = 62 OR clusters_of(family = 'PF00069' AND len > 100)))"
        )
        .is_empty()
    );
    assert_eq!(
        eval_both("protein(len = 50 AND (len = 62 OR clusters_of(pe = 1 AND len = 50)))")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_chim]
    );
    assert!(eval_both("protein(clusters_of(pe = 1 AND len = 62))").is_empty());
    Ok(())
}

#[test]
fn test_bug9_root_clusters_of_excludes_domain_slice_diffusion_and_preserves_full_length()
-> anyhow::Result<()> {
    let fx = build_clusters_semantics_fixture()?;
    let services = [&fx.sprot_svc, &fx.uniref_svc, &fx.pfam_svc];
    let eval_both = |svcs: &[&VaultService<LocalMmapStorage>], q: &str| -> RoaringBitmap {
        let expr = FilterExpr::parse(q).expect(q);
        let opt = eval_p3d_chain_filter_expr(&fx.p3d, svcs, &expr).expect(q);
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, svcs, &expr).expect(q);
        assert_eq!(opt, unopt, "opt vs unopt drift for `{q}`");
        opt
    };

    let mut expected_cluster0 = RoaringBitmap::new();
    expected_cluster0.insert(fx.c_long_kin);
    expected_cluster0.insert(fx.c_mate);

    // 1. Root `clusters_of(gene = 'KIN1')` expands in FullLengthProtein (`uniref`) ONLY and NEVER
    //    diffuses across `pfam_a` `DomainSlice` into `c_other` or `c_dom_only`.
    let kin_root = eval_both(&services, "clusters_of(gene = 'KIN1')");
    assert_eq!(kin_root, expected_cluster0);
    assert!(!kin_root.contains(fx.c_other));
    assert!(!kin_root.contains(fx.c_dom_only));

    // 2. 1D-only FullLengthProtein seed inclusion + K3 zero unannotated negation leakage:
    assert_eq!(
        eval_both(&services, "clusters_of(species = 'HUMAN' AND len = 80)"),
        expected_cluster0
    );
    assert!(!eval_both(&services, "clusters_of(tier != 'seed')").contains(fx.c_other));
    assert!(!eval_both(&services, "clusters_of(family != 'PF00069')").contains(fx.c_other));

    // 3. Scope invariance & monotonicity:
    let narrow = eval_both(
        &services,
        "accession = 'AF-Q20002-F1' AND clusters_of(gene = 'KIN1')",
    );
    assert_eq!(narrow.iter().collect::<Vec<_>>(), vec![fx.c_mate]);
    assert!(eval_both(&services, "gene = 'KIN1'").is_subset(&kin_root));

    // 4. DomainSlice-only catalog (`&[&fx.pfam_svc]`): identity expansion without pfam diffusion.
    let pfam_only = [&fx.pfam_svc];
    for q in [
        "accession = 'AF-P10001-F1'",
        "family = 'PF00069' AND len > 100",
    ] {
        assert_eq!(
            eval_both(&pfam_only, &format!("clusters_of({q})")),
            eval_both(&pfam_only, q),
            "DomainSlice-only root clusters_of must act as identity for `{q}`"
        );
    }
    Ok(())
}

struct ChimericH6Fixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    c_chim: u32,
    c_orp: u32,
}

fn build_chimeric_h6_fixture() -> anyhow::Result<ChimericH6Fixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let partner_a = "AAAAAAAAAAAAAAAAWWAA";
    let partner_b = "AACAHASAAAAAAAAAAAAAAAAAA";
    let chimeric_seq = format!("{partner_a}{partner_b}");
    let orphan_seq = "AACAHAAAAAAAAAAAAAAAAAAAA";

    let p3d_path = tmp.path().join("chimeric_h6.p3d");
    let mut pw = StructureVaultWriter::new();
    for (acc, sec, seq, start0) in [
        ("6IIH_A", Some("P10001"), chimeric_seq.as_str(), 0u16),
        ("7ORP_A", None, orphan_seq, 9u16),
    ] {
        let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &ang);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let s3di = extract_3di_sequence(&atoms);
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Chimeric test {acc}"),
            tax_id: TaxId::new(9606),
            residues: res.clone(),
            span: CanonicalSpan0::from_raw(start0, u16::try_from(res.len())?).unwrap(),
            resolution: ExperimentalResolution::from_hundredths(200),
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 48,
            states_3di: s3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let c_chim = p3d
        .companion_p1d()
        .metadata()
        .lookup_accession("6IIH_A")
        .expect("6IIH_A")
        .get();
    let c_orp = p3d
        .companion_p1d()
        .metadata()
        .lookup_accession("7ORP_A")
        .expect("7ORP_A")
        .get();

    let sprot_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID ChimA\n#=GF AC PF91001.1\n",
            "#=GS sp|P10001|CHIMA_HUMAN DE Partner A GN=CHIMA OS=Homo sapiens OX=9606 PE=1 SV=1\n",
            "sp|P10001|CHIMA_HUMAN {partner_a}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID ChimB\n#=GF AC PF91002.1\n",
            "#=GS sp|P10001|CHIMB_HUMAN DE Partner B GN=CHIMB OS=Homo sapiens OX=9606 PE=1 SV=1\n",
            "sp|P10001|CHIMB_HUMAN {partner_b}\n//\n",
        ),
        partner_a = partner_a,
        partner_b = partner_b,
    );
    let sprot_svc = build_test_vault_svc(
        tmp.path(),
        "sprot_chim.pvault",
        &sprot_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?
    .with_vault_name("sprot_chim");
    Ok(ChimericH6Fixture {
        _tmp: tmp,
        p3d,
        sprot_svc,
        c_chim,
        c_orp,
    })
}

#[test]
fn test_wave2_h6_chimeric_pdb_full_chain_and_multi_partner_anchored_triads() -> anyhow::Result<()> {
    let fx = build_chimeric_h6_fixture()?;
    let (p3d, sprot_svc, c_chim, c_orp) = (&fx.p3d, &fx.sprot_svc, fx.c_chim, fx.c_orp);
    let services = [sprot_svc];

    let mut u_p3d = RoaringBitmap::new();
    u_p3d.insert(c_chim);
    u_p3d.insert(c_orp);

    // 1. Unanchored FROM structures triad scans FullChainAtomWindow (0..45) -> matches Partner B
    //    `C-H` AND cross-partner `W-C` without primary-entry cropping.
    let unanch_ch = FilterExpr::parse("triad = 'C-H:1.0..20.0'")?;
    let bm_ch = eval_p3d_chain_filter_expr(p3d, &services, &unanch_ch)?;
    assert_eq!(bm_ch, u_p3d, "both 6IIH_A and orphan 7ORP_A contain C-H");
    let bm_wc = eval_p3d_chain_filter_expr(
        p3d,
        &services,
        &FilterExpr::parse("triad = 'W-C:1.0..45.0'")?,
    )?;
    assert_eq!(bm_wc.iter().collect::<Vec<_>>(), vec![c_chim]);

    // 2. Anchored Partner B coordinates (`3C-5H`) match `6IIH_A` even though Partner A is primary;
    //    orphan `7ORP_A` matches its raw span_start=9 (`12C-14H`).
    let anch_b = FilterExpr::parse("triad = '3C-5H:1.0..20.0'")?;
    assert_eq!(
        eval_p3d_chain_filter_expr(p3d, &services, &anch_b)?
            .iter()
            .collect::<Vec<_>>(),
        vec![c_chim]
    );
    let anch_orp = FilterExpr::parse("triad = '12C-14H:1.0..20.0'")?;
    assert_eq!(
        eval_p3d_chain_filter_expr(p3d, &services, &anch_orp)?
            .iter()
            .collect::<Vec<_>>(),
        vec![c_orp]
    );

    // 3. Exact Boolean complement parity (`NOT` and `!=`, opt vs unopt)
    for q in ["triad = 'C-H:1.0..20.0'", "triad = '3C-5H:1.0..20.0'"] {
        let pos = eval_p3d_chain_filter_expr(p3d, &services, &FilterExpr::parse(q)?)?;
        let neg_not =
            eval_p3d_chain_filter_expr(p3d, &services, &FilterExpr::parse(&format!("NOT ({q})"))?)?;
        let neg_ne = eval_p3d_chain_filter_expr(
            p3d,
            &services,
            &FilterExpr::parse(&q.replace(" = ", " != "))?,
        )?;
        assert_eq!(neg_not, neg_ne);
        assert_eq!(&pos | &neg_not, u_p3d);
        assert!((&pos & &neg_not).is_empty());
    }

    // 4. `chain(triad = ...)` on exempt `.pvault` preserves FullChainAtomWindow for unanchored
    //    AND Boolean Subset Monotonicity for anchored Partner B windows.
    let seq_a = sprot_svc
        .reader()
        .metadata()
        .lookup_accession("sp|P10001|CHIMA_HUMAN")
        .expect("CHIMA")
        .get();
    let seq_b = sprot_svc
        .reader()
        .metadata()
        .lookup_accession("sp|P10001|CHIMB_HUMAN")
        .expect("CHIMB")
        .get();
    let chain_unanch =
        sprot_svc.evaluate_filter_expr(&FilterExpr::parse("chain(triad = 'C-H:1.0..20.0')")?)?;
    assert!(chain_unanch.contains(seq_a) && chain_unanch.contains(seq_b));

    let chain_anch_all =
        sprot_svc.evaluate_filter_expr(&FilterExpr::parse("chain(triad = '3C-5H:1.0..20.0')")?)?;
    let acc_a = sprot_svc.evaluate_filter_expr(&FilterExpr::parse("gene = 'CHIMA'")?)?;
    let conj_a_chain = sprot_svc.evaluate_filter_expr(&FilterExpr::parse(
        "gene = 'CHIMA' AND chain(triad = '3C-5H:1.0..20.0')",
    )?)?;
    assert_eq!(
        conj_a_chain,
        &acc_a & &chain_anch_all,
        "exempt-vault Boolean Subset Monotonicity failed for anchored chain(triad)"
    );
    assert!(conj_a_chain.contains(seq_a));

    // 5. Bare `.pvault` `triad = ...` and `protein(triad = ...)` remain strictly ProteinJoinAtomWindow:
    //    Partner A (`CHIMA`) must NOT falsely match Partner B's `C-H`.
    let bare_ch = sprot_svc.evaluate_filter_expr(&unanch_ch)?;
    assert!(!bare_ch.contains(seq_a));
    assert!(bare_ch.contains(seq_b));
    let prot_a_ch = eval_p3d_chain_filter_expr(
        p3d,
        &services,
        &FilterExpr::parse("protein(gene = 'CHIMA' AND triad = 'C-H:1.0..20.0')")?,
    )?;
    assert!(
        prot_a_ch.is_empty(),
        "protein(P10001 AND triad='C-H') must stay scoped to Partner A's ProteinJoinAtomWindow"
    );
    Ok(())
}

fn assert_pvault_rejects_bad_scoped_bitmap(
    svc: &VaultService<LocalMmapStorage>,
    other_svc: &VaultService<LocalMmapStorage>,
    bad_expr: &FilterExpr,
    label: &str,
) {
    use crate::dsl::eval::{DslEval, EvalContext};
    use crate::dsl::{
        FilterClusterSortOrder, FilterPageRequest, FilterSortOrder, MetadataFilterSpec,
    };
    use crate::service::{
        FederatedClusterFilterPageRequest, federated_export_filtered_cluster_fasta,
        federated_export_filtered_fasta, federated_materialize_filtered_cluster_page,
    };

    assert!(
        svc.evaluate_filter_expr(bad_expr).is_err(),
        "{label}: evaluate_filter_expr must fail closed"
    );
    assert!(
        svc.evaluate_filter_expr(&FilterExpr::Not(Box::new(bad_expr.clone())))
            .is_err(),
        "{label}: NOT must fail closed"
    );
    let len_gt0 = FilterExpr::parse("len > 0").unwrap();
    assert!(
        svc.evaluate_filter_expr(&FilterExpr::And(vec![len_gt0.clone(), bad_expr.clone()]))
            .is_err(),
        "{label}: AND Pass-0 must fail closed"
    );
    let and_empty = FilterExpr::And(vec![FilterExpr::Empty, bad_expr.clone()]);
    assert!(
        svc.evaluate_filter_expr(&and_empty).is_err(),
        "{label}: And([Empty, bad]) must fail closed"
    );
    let or_all = FilterExpr::Or(vec![FilterExpr::All, bad_expr.clone()]);
    assert!(
        svc.evaluate_filter_expr(&or_all).is_err(),
        "{label}: Or([All, bad]) must fail closed"
    );

    let eval = DslEval::new(svc, EvalContext::quantized());
    let empty_cands = RoaringBitmap::new();
    assert!(
        eval.eval_expr_with_candidates(bad_expr, Some(&empty_cands))
            .is_err(),
        "{label}: empty candidates must fail closed"
    );
    let page0 = FilterPageRequest::new(0, 0, FilterSortOrder::SeqIdAsc);
    let topk_page = FilterPageRequest::new(0, 1, FilterSortOrder::GravyAsc);
    let or_topk_expr = FilterExpr::Or(vec![len_gt0, bad_expr.clone()]);
    assert!(
        eval.select_sorted_page_raw_ids_for_expr(&and_empty, None, page0)
            .is_err(),
        "{label}: select_sorted_page_raw_ids_for_expr LIMIT 0 must fail closed"
    );
    assert!(
        eval.select_sorted_page_raw_ids_for_expr(&or_topk_expr, None, topk_page)
            .is_err(),
        "{label}: select_sorted_page_raw_ids_for_expr OR Top-K must fail closed"
    );
    assert!(
        eval.select_sorted_page_multi_ranked_ids_for_expr(&and_empty, None, page0)
            .is_err(),
        "{label}: select_sorted_page_multi_ranked_ids_for_expr LIMIT 0 must fail closed"
    );
    assert!(
        svc.materialize_filtered_seq_page_for_expr(&and_empty, page0)
            .is_err(),
        "{label}: materialize_filtered_seq_page_for_expr LIMIT 0 must fail closed"
    );
    assert!(
        svc.materialize_filtered_seq_page_for_expr(&or_topk_expr, topk_page)
            .is_err(),
        "{label}: materialize_filtered_seq_page_for_expr OR Top-K must fail closed"
    );

    let spec = MetadataFilterSpec {
        expr: bad_expr.clone(),
        page: page0,
    };
    let cl_page0 =
        FederatedClusterFilterPageRequest::new(0, 0, FilterClusterSortOrder::ClusterIdAsc);
    let single = [("v1", svc.clone())];
    let multi = [("v1", svc.clone()), ("v2", other_svc.clone())];
    assert!(
        federated_export_filtered_fasta(&single, &spec, page0).is_err(),
        "{label}: single-vault LIMIT 0 federated_export_filtered_fasta must fail closed"
    );
    assert!(
        federated_export_filtered_fasta(&multi, &spec, page0).is_err(),
        "{label}: multi-vault LIMIT 0 federated_export_filtered_fasta must fail closed"
    );
    assert!(
        federated_materialize_filtered_cluster_page(&single, &spec, cl_page0).is_err(),
        "{label}: single-vault LIMIT 0 federated_materialize_filtered_cluster_page must fail closed"
    );
    assert!(
        federated_materialize_filtered_cluster_page(&multi, &spec, cl_page0).is_err(),
        "{label}: multi-vault LIMIT 0 federated_materialize_filtered_cluster_page must fail closed"
    );
    assert!(
        federated_export_filtered_cluster_fasta(&single, &spec, cl_page0).is_err(),
        "{label}: single-vault LIMIT 0 federated_export_filtered_cluster_fasta must fail closed"
    );
    assert!(
        federated_export_filtered_cluster_fasta(&multi, &spec, cl_page0).is_err(),
        "{label}: multi-vault LIMIT 0 federated_export_filtered_cluster_fasta must fail closed"
    );
}

#[test]
fn test_wave2_scoped_bitmap_namespace_validation_subscopes_and_k3() -> anyhow::Result<()> {
    use crate::dsl::ScopedBitmap;

    let fx = build_clusters_semantics_fixture()?;
    let sprot_named = fx.sprot_svc.clone().with_vault_name("sprot_cl");
    let uniref_named = fx.uniref_svc.clone().with_vault_name("uniref_cl");
    let pfam_named = fx.pfam_svc.clone().with_vault_name("pfam_cl");
    let unnamed_sprot = fx.sprot_svc.clone();
    let all_svcs = [&sprot_named, &uniref_named, &pfam_named];

    // 1. P3dChains on FROM structures with 0, 1, and 2 attached vaults
    let mut chain_bm = RoaringBitmap::new();
    chain_bm.insert(fx.c_long_kin);
    chain_bm.insert(fx.c_orphan);
    let p3d_expr = FilterExpr::Bitmap(ScopedBitmap::p3d_chains(chain_bm.clone()));
    for svcs in [
        &[][..],
        &[&sprot_named][..],
        &[&sprot_named, &uniref_named][..],
    ] {
        assert_eq!(
            eval_p3d_chain_filter_expr(&fx.p3d, svcs, &p3d_expr)?,
            chain_bm
        );
    }

    // 2. P3dChains & wrong-vault VaultSeqs fail closed on every .pvault / summary-free / federated path
    let mut seq0 = RoaringBitmap::new();
    seq0.insert(0);
    let sprot_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("sprot_cl")),
        seq0.clone(),
    ));
    let uniref_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("uniref_cl")),
        seq0.clone(),
    ));
    let missing_empty_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("missing_vault")),
        RoaringBitmap::new(),
    ));
    let unscoped_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(None, seq0.clone()));

    assert_pvault_rejects_bad_scoped_bitmap(&sprot_named, &uniref_named, &p3d_expr, "P3dChains");
    assert_pvault_rejects_bad_scoped_bitmap(&sprot_named, &uniref_named, &uniref_bm, "WrongVault");
    assert!(unnamed_sprot.evaluate_filter_expr(&sprot_bm).is_err());
    assert_eq!(sprot_named.evaluate_filter_expr(&sprot_bm)?, seq0);
    assert_eq!(sprot_named.evaluate_filter_expr(&unscoped_bm)?, seq0);

    // 3. VaultSeqs { vault: None } on FROM structures: valid iff exactly 1 relational vault attached
    assert!(eval_p3d_chain_filter_expr::<LocalMmapStorage>(&fx.p3d, &[], &unscoped_bm).is_err());
    assert!(
        eval_p3d_chain_filter_expr(&fx.p3d, &[&sprot_named, &uniref_named], &unscoped_bm).is_err()
    );
    assert!(!eval_p3d_chain_filter_expr(&fx.p3d, &[&sprot_named], &unscoped_bm)?.is_empty());

    // 4. VaultSeqs { vault: Some("missing_vault") } fails closed on FROM structures even when empty / And([Empty, ...])
    assert!(eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, &missing_empty_bm).is_err());
    assert!(
        eval_p3d_chain_filter_expr(
            &fx.p3d,
            &all_svcs,
            &FilterExpr::And(vec![FilterExpr::Empty, missing_empty_bm])
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn test_wave2_scoped_bitmap_protein_and_clusters_of_k3() -> anyhow::Result<()> {
    use crate::dsl::ScopedBitmap;

    let fx = build_clusters_semantics_fixture()?;
    let sprot_named = fx.sprot_svc.clone().with_vault_name("sprot_cl");
    let uniref_named = fx.uniref_svc.clone().with_vault_name("uniref_cl");
    let pfam_named = fx.pfam_svc.clone().with_vault_name("pfam_cl");
    let all_svcs = [&sprot_named, &uniref_named, &pfam_named];

    let mut chain_bm = RoaringBitmap::new();
    chain_bm.insert(fx.c_long_kin);
    chain_bm.insert(fx.c_orphan);
    let p3d_expr = FilterExpr::Bitmap(ScopedBitmap::p3d_chains(chain_bm));
    let mut seq0 = RoaringBitmap::new();
    seq0.insert(0);
    let sprot_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("sprot_cl")),
        seq0.clone(),
    ));

    // 5. Multi-vault FROM structures `protein(...)` with P3dChains, DomainSlice-named VaultSeqs,
    //    and compound OR across two FullLengthProtein vaults
    let prot_p3d = FilterExpr::Protein(Box::new(p3d_expr.clone()));
    assert_eq!(
        eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, &prot_p3d)?
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_long_kin],
        "protein(P3dChains) intersects chain_ids with full_length_scope (excluding orphan)"
    );

    let pfam_seq0 = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("pfam_cl")),
        seq0.clone(),
    ));
    let prot_dom_and_fl = FilterExpr::Protein(Box::new(FilterExpr::And(vec![
        pfam_seq0.clone(),
        FilterExpr::parse("len > 100")?,
    ])));
    assert_eq!(
        eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, &prot_dom_and_fl)?
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_long_kin]
    );

    let mut seq1 = RoaringBitmap::new();
    seq1.insert(1);
    let sprot_chim_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("sprot_cl")),
        seq1,
    ));
    let prot_compound_or = FilterExpr::Protein(Box::new(FilterExpr::Or(vec![
        FilterExpr::parse("gene = 'KIN1'")?,
        sprot_chim_bm,
    ])));
    let prot_or_res = eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, &prot_compound_or)?;
    assert!(prot_or_res.contains(fx.c_long_kin));
    assert!(prot_or_res.contains(fx.c_chim));

    // 6. Multi-vault `clusters_of(...)` K3 semantics & opt == unopt parity
    let eval_both = |expr: &FilterExpr| -> anyhow::Result<RoaringBitmap> {
        let opt = eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, expr)?;
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &all_svcs, expr)?;
        assert_eq!(opt, unopt, "opt vs unopt drift");
        Ok(opt)
    };
    let cl_p3d_opt = eval_both(&FilterExpr::ClustersOf(Box::new(p3d_expr.clone())))?;
    assert!(cl_p3d_opt.contains(fx.c_long_kin) && cl_p3d_opt.contains(fx.c_mate));

    let cl_not_p3d_opt = eval_both(&FilterExpr::ClustersOf(Box::new(FilterExpr::Not(
        Box::new(p3d_expr),
    ))))?;
    assert!(cl_not_p3d_opt.contains(fx.c_other));

    let mut all_pfam_seqs = RoaringBitmap::new();
    all_pfam_seqs.insert_range(0..3);
    let pfam_all_bm = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("pfam_cl")),
        all_pfam_seqs,
    ));
    let opt_pfam_not = eval_both(&FilterExpr::ClustersOf(Box::new(FilterExpr::Not(
        Box::new(pfam_all_bm),
    ))))?;
    assert!(!opt_pfam_not.contains(fx.c_other));

    let ecoli_1d = FilterExpr::parse("species = 'ECOLI' AND len = 50")?;
    let opt_fl_not = eval_both(&FilterExpr::ClustersOf(Box::new(FilterExpr::And(vec![
        ecoli_1d.clone(),
        FilterExpr::Not(Box::new(sprot_bm)),
    ]))))?;
    assert!(!opt_fl_not.contains(fx.c_other));

    let empty_sprot = FilterExpr::Bitmap(ScopedBitmap::vault_seqs(
        Some(Arc::<str>::from("sprot_cl")),
        RoaringBitmap::new(),
    ));
    let opt_ef = eval_both(&FilterExpr::ClustersOf(Box::new(FilterExpr::And(vec![
        ecoli_1d,
        FilterExpr::Not(Box::new(empty_sprot)),
    ]))))?;
    assert!(opt_ef.contains(fx.c_other));
    Ok(())
}

#[test]
fn test_dsl_spot_fixes_clusters_of_chain_count_zero_opt_unopt_parity() -> anyhow::Result<()> {
    let fx = build_clusters_semantics_fixture()?;
    let all_svcs = [&fx.sprot_svc, &fx.uniref_svc, &fx.pfam_svc];
    let eval_both = |q: &str| -> anyhow::Result<RoaringBitmap> {
        let expr = FilterExpr::parse(q)?;
        let opt = eval_p3d_chain_filter_expr(&fx.p3d, &all_svcs, &expr)?;
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &all_svcs, &expr)?;
        assert_eq!(opt, unopt, "opt vs unopt drift for `{q}`");
        Ok(opt)
    };

    let cl_cc0 = eval_both("clusters_of(chain_count = 0)")?;
    assert!(
        cl_cc0.contains(fx.c_other),
        "c_other shares its FullLengthProtein cluster with unlinked 1D-only ECOLI sibling (chain_count == 0)"
    );
    let cl_not0_ecoli =
        eval_both("clusters_of(chain_count NOT IN [0..0] AND species = 'ECOLI' AND len = 50)")?;
    assert!(
        !cl_not0_ecoli.contains(fx.c_other),
        "chain_count NOT IN [0..0] must NOT be elided to All inside clusters_of(...)"
    );
    Ok(())
}

#[test]
fn test_dsl_spot_fixes_p3d_whitespace_species_and_secondary_accession() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let p3d_path = tmp.path().join("ws_p3d.p3d");
    let mut pw = StructureVaultWriter::new();
    for (acc, sec, tid, seq) in [
        ("1MUS_A", Some("P00533.2"), 10090u32, "ACDEFGHIKLMNPQRSTVWY"),
        ("2FLY_A", Some("Q99999.1"), 7370u32, "MNPQRSTVWYACDEFGHIKL"),
    ] {
        let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &ang);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let s3di = extract_3di_sequence(&atoms);
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(tid),
            residues: res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).unwrap(),
            resolution: ExperimentalResolution::from_hundredths(200),
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 48,
            states_3di: s3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let c_mus = p3d
        .companion_p1d()
        .metadata()
        .lookup_accession("1MUS_A")
        .expect("1MUS_A")
        .get();

    // Attach a relational service carrying organism names for 10090 ("Mus musculus") and 7370 ("Musca domestica")
    let rel_sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID MusFam\n#=GF AC PF88001.1\n",
        "#=GS sp|P00533|MUS_MOUSE DE Mouse OS=Mus musculus OX=10090 PE=1 SV=1\n",
        "sp|P00533|MUS_MOUSE ACDEFGHIKLMNPQRSTVWY\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID FlyFam\n#=GF AC PF88002.1\n",
        "#=GS sp|Q99999|FLY_MUSCA DE Fly OS=Musca domestica OX=7370 PE=1 SV=1\n",
        "sp|Q99999|FLY_MUSCA MNPQRSTVWYACDEFGHIKL\n//\n",
    );
    let rel_svc = build_test_vault_svc(
        tmp.path(),
        "rel_ws.pvault",
        rel_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    let svcs = [&rel_svc];
    let eval = |q: &str| -> Vec<u32> {
        eval_p3d_chain_filter_expr(&p3d, &svcs, &FilterExpr::parse(q).unwrap())
            .unwrap()
            .iter()
            .collect()
    };

    // Species boundary whitespace in FROM structures `.p3d` path
    assert_eq!(eval("species ^= 'Mus '"), vec![c_mus]);
    assert_eq!(eval("species ^= ' '"), Vec::<u32>::new());
    assert_eq!(eval("species ENDS_WITH ' '"), Vec::<u32>::new());
    assert_eq!(eval("species = ' '"), Vec::<u32>::new());
    assert_eq!(eval("species ~= ' '").len(), 2);
    assert_eq!(eval("species = '*'").len(), 2);

    // Secondary-accession stem trailing-whitespace guard on FROM structures
    assert_eq!(eval("accession = 'P00533.2'"), vec![c_mus]);
    assert!(eval("accession = 'P00533.2 '").is_empty());
    assert!(eval("accession ^= 'P00533.2 '").is_empty());
    assert!(eval("accession ~= 'P00533.2 '").is_empty());
    Ok(())
}

struct DescIsolationChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    desc: &'a str,
    source: StructureSource,
    cofactors: &'a [&'a str],
    seq: &'a str,
}

struct DescIsolationFixture {
    _tmp: tempfile::TempDir,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    sprot_svc: VaultService<LocalMmapStorage>,
    c_halo: u32,
    c_dehyd: u32,
    c_empty: u32,
    u_p3d: RoaringBitmap,
}

fn build_desc_isolation_fixture() -> anyhow::Result<DescIsolationFixture> {
    let tmp = tempfile::tempdir()?;
    let pvtax = build_synthetic_pvtax(tmp.path())?;
    let p3d_path = tmp.path().join("desc_p1d_only.p3d");
    let mut pw = StructureVaultWriter::new();
    let specs = [
        DescIsolationChainSpec {
            acc: "1HAL_A",
            sec: Some("P11111"),
            desc: "FAD-dependent halogenase chain A",
            source: StructureSource::WwPdb,
            cofactors: &["FAD"],
            seq: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL",
        },
        DescIsolationChainSpec {
            acc: "2DEH_A",
            sec: Some("P22222"),
            desc: "NAD-dependent dehydrogenase chain A",
            source: StructureSource::WwPdb,
            cofactors: &["FAD"],
            seq: "MNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        },
        DescIsolationChainSpec {
            acc: "3EMP_A",
            sec: None,
            desc: "",
            source: StructureSource::AfdbSwissProt,
            cofactors: &[],
            seq: "GGGGGGGGGGAAAAAAAAAAVVVVVVVVVV",
        },
    ];
    for spec in &specs {
        let res: Vec<Residue> = spec.seq.bytes().filter_map(Residue::from_ascii).collect();
        let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &ang);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let s3di = extract_3di_sequence(&atoms);
        pw.add_chain(P3dChainInput {
            accession: spec.acc.to_owned(),
            secondary_accession: spec.sec.map(str::to_owned),
            description: spec.desc.to_owned(),
            tax_id: TaxId::new(9606),
            residues: res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).unwrap(),
            resolution: ExperimentalResolution::from_hundredths(180),
            source: spec.source,
            col0_quality_q: 36,
            col1_worst_quality_q: 48,
            states_3di: s3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: spec
                .cofactors
                .iter()
                .filter_map(|c| CofactorCode::from_ascii_trimmed(c))
                .collect(),
            cofactor_contact_positions: if spec.cofactors.is_empty() {
                Vec::new()
            } else {
                vec![5]
            },
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let p1d_meta = p3d.companion_p1d().metadata();
    let c_halo = p1d_meta.lookup_accession("1HAL_A").expect("1HAL_A").get();
    let c_dehyd = p1d_meta.lookup_accession("2DEH_A").expect("2DEH_A").get();
    let c_empty = p1d_meta.lookup_accession("3EMP_A").expect("3EMP_A").get();
    let mut u_p3d = RoaringBitmap::new();
    u_p3d.insert_range(0..3);

    // Relational vault deliberately carries different descriptions (no "halogenase", plus a unique
    // relational-only token) so any fan-out from top-level `FROM structures` is immediately exposed.
    let sprot_sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID HaloFam\n#=GF AC PF91001.1\n",
        "#=GS sp|P11111|HALO_HUMAN DE RelOnlyMagicToken OS=Homo sapiens OX=9606 PE=1 SV=1\n",
        "sp|P11111|HALO_HUMAN ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID DehFam\n#=GF AC PF91002.1\n",
        "#=GS sp|P22222|DEHY_HUMAN DE RelOnlyOtherToken OS=Homo sapiens OX=9606 PE=1 SV=1\n",
        "sp|P22222|DEHY_HUMAN MNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n",
    );
    let sprot_svc = build_test_vault_svc(
        tmp.path(),
        "sprot_desc.pvault",
        sprot_sto,
        VaultEntityKind::FullLengthProtein,
        None,
        &pvtax,
        &p3d,
    )?;
    Ok(DescIsolationFixture {
        _tmp: tmp,
        p3d,
        sprot_svc,
        c_halo,
        c_dehyd,
        c_empty,
        u_p3d,
    })
}

#[test]
fn test_from_structures_description_uses_p1d_only_and_preserves_protein_scope() -> anyhow::Result<()>
{
    let fx = build_desc_isolation_fixture()?;
    let svcs = [&fx.sprot_svc];
    let eval_checked = |q: &str| -> RoaringBitmap {
        let ast = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        let opt = eval_p3d_chain_filter_expr(&fx.p3d, &svcs, &ast)
            .unwrap_or_else(|e| panic!("eval opt `{q}`: {e}"));
        let unopt = eval_p3d_chain_filter_expr_unoptimized(&fx.p3d, &svcs, &ast)
            .unwrap_or_else(|e| panic!("eval unopt `{q}`: {e}"));
        assert_eq!(opt, unopt, "eval_optimized != eval_unoptimized for `{q}`");
        opt
    };

    // 1. Canonical P1-1 query resolves strictly against `.p3d.p1d` with attached relational vaults.
    let halo_hits =
        eval_checked("source = 'pdb100' AND cofactor = 'FAD' AND description ~= 'halogenase'");
    assert_eq!(halo_hits.iter().collect::<Vec<_>>(), vec![fx.c_halo]);

    // 2. Top-level `FROM structures` NEVER fans out `description` to relational vaults,
    //    whereas explicit `protein(description ~= ...)` preserves `INV-P3D-PROTEIN-AUTHORITY-6`.
    assert!(eval_checked("description ~= 'RelOnlyMagicToken'").is_empty());
    assert_eq!(
        eval_checked("protein(description ~= 'RelOnlyMagicToken')")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_halo]
    );

    // 3. Negated polarity, De Morgan totality, fused conjunctions, suffix, empty, wildcard, and InSet.
    for (pos_q, neg_q) in [
        (
            "description ~= 'halogenase'",
            "description !~= 'halogenase'",
        ),
        (
            "description = 'FAD-dependent halogenase chain A'",
            "description != 'FAD-dependent halogenase chain A'",
        ),
        (
            "description ^= 'FAD-dependent'",
            "description !^= 'FAD-dependent'",
        ),
        (
            "description ENDS_WITH 'chain A'",
            "description NOT ENDS_WITH 'chain A'",
        ),
        ("description = '*'", "description != '*'"),
        (
            "description IN ('FAD-dependent halogenase chain A', 'missing')",
            "description NOT IN ('FAD-dependent halogenase chain A', 'missing')",
        ),
    ] {
        let pos = eval_checked(pos_q);
        let neg = eval_checked(neg_q);
        let not_pos = eval_checked(&format!("NOT ({pos_q})"));
        assert_eq!(neg, not_pos, "negation parity mismatch for `{pos_q}`");
        assert!((&pos & &neg).is_empty(), "overlap for `{pos_q}`");
        assert_eq!(&pos | &neg, fx.u_p3d, "union != U_p3d for `{pos_q}`");
    }

    assert_eq!(
        eval_checked("description ~= 'dependent' AND description !~= 'dehydrogenase'")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_halo]
    );
    assert_eq!(
        eval_checked("description ~= 'FAD' AND description ~= 'halogenase'")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_halo]
    );
    assert_eq!(
        eval_checked("description != '*'")
            .iter()
            .collect::<Vec<_>>(),
        vec![fx.c_empty]
    );
    assert_eq!(
        eval_checked("description = '*'"),
        RoaringBitmap::from_iter([fx.c_halo, fx.c_dehyd])
    );

    // 4. `EXPLAIN` plan optimization round-trips inverted and fused description predicates cleanly.
    let neg_plan = crate::dsl::build_p3d_chain_explain_plan(
        &fx.p3d,
        &crate::service::MetadataFilterSpec::new(FilterExpr::parse(
            "NOT (description ~= 'halogenase')",
        )?),
        None,
    );
    assert!(neg_plan.optimized_where.contains("!~="));
    let fused_plan = crate::dsl::build_p3d_chain_explain_plan(
        &fx.p3d,
        &crate::service::MetadataFilterSpec::new(FilterExpr::parse(
            "description ~= 'FAD' AND description ~= 'halogenase'",
        )?),
        None,
    );
    assert!(!fused_plan.short_circuited_empty);
    assert!(FilterExpr::parse(&fused_plan.optimized_where).is_ok());

    // 5. Selective empty `.p3d` filter short-circuits before short `<3`-char description evaluation.
    assert!(
        eval_checked("source = 'pdb100' AND cofactor = 'HEM' AND description ~= 'x'").is_empty()
    );
    Ok(())
}

#[test]
fn test_p3d_chain_child_eval_order_key_defers_description_after_p3d_and_soa_before_triad()
-> anyhow::Result<()> {
    let p3d_src = FilterExpr::parse("source = 'pdb100'")?;
    let p3d_cof = FilterExpr::parse("cofactor = 'FAD'")?;
    let soa_len = FilterExpr::parse("len >= 50")?;
    let soa_pi = FilterExpr::parse("pi >= 6.0")?;
    let desc_pos = FilterExpr::parse("description ~= 'halogenase'")?;
    let desc_not = FilterExpr::parse("NOT (description ~= 'halogenase')")?;
    let desc_prot = FilterExpr::parse("protein(description ~= 'halogenase')")?;
    let desc_fused = crate::dsl::optimize_filter_expr_with_config(
        &FilterExpr::parse("description ~= 'FAD' AND description ~= 'halogenase'")?,
        crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized),
    )
    .expr;
    assert!(matches!(
        desc_fused,
        FilterExpr::Pred(FieldPredicate::DescriptionFused(_))
    ));
    let triad = FilterExpr::parse("triad = 'S-H:2.5..5.5'")?;

    for fast in [&p3d_src, &p3d_cof, &soa_len, &soa_pi] {
        for desc in [&desc_pos, &desc_not, &desc_prot, &desc_fused] {
            assert!(
                child_eval_order_key(fast) < child_eval_order_key(desc),
                "fast predicate `{fast:?}` must evaluate before cold description `{desc:?}`"
            );
            assert!(
                child_eval_order_key(desc) < child_eval_order_key(&triad),
                "description predicate `{desc:?}` must evaluate before 3D triad `{triad:?}`"
            );
        }
    }
    Ok(())
}
