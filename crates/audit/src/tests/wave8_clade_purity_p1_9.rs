//! End-to-End `tax.pvtax` Clade-Purity & Transgenic / Expression-Vector Outlier Filter Tests
//! (`RM-130` Part 2 / `P1-9`).
//!
//! Verifies all 6 acceptance scenarios across both multimer pairing (`audit_construct` +
//! `synthesize_paired_msa`) and soluble backup-ortholog selection (`backup_orthologs`) using
//! real `TaxPvtaxBuilder`-compiled `.pvtax` sidecars and `VaultWriter`-compiled `.pvault` vaults.

use super::super::*;
use pvault_core::types::{Percentage, Residue, SequenceTermini, TopologyMode, VaultEntityKind};
use pvault_query::colabfold::{
    ChainQuery, PairedMsaQuery, ParalogPairingStrategy, VaultColabFoldExt,
};
use pvault_query::reader::{MsaHeaderFormat, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::num::{NonZeroU16, NonZeroU32};
use std::sync::Arc;

const SEQ_A_CNIDARIA: &str =
    "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKCLPDGQFEVVHS";
const SEQ_B_CHORDATA: &str =
    "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFM";
const SEQ_C_CHORDATA: &str =
    "MNKLIERFGYTHVWKDSPQACVLMNRTYGFEWQSDAKLVMPQIRSTUVWYACDEFGHIKLMNPQRSTVWYAA";
const SEQ_D_BACTERIA: &str =
    "MAELKQVIASTGFDPRWNYHMLVKEAQDRITGFKSPLEQVNRTYDHKMGIAFSEWLPQTVNKDYRGMAEFQL";

const RICH_PVTAX_BASE_NODES: &str = "\
1\t|\t1\t|\tno rank\t|
131567\t|\t1\t|\tclade\t|
2\t|\t131567\t|\tdomain\t|
2157\t|\t131567\t|\tdomain\t|
2759\t|\t131567\t|\tdomain\t|
28384\t|\t1\t|\tno rank\t|
81077\t|\t28384\t|\tno rank\t|
32630\t|\t81077\t|\tspecies\t|
29278\t|\t28384\t|\tspecies\t|
32644\t|\t1\t|\tspecies\t|
33208\t|\t2759\t|\tkingdom\t|
6073\t|\t33208\t|\tphylum\t|
7711\t|\t33208\t|\tphylum\t|
1224\t|\t2\t|\tphylum\t|
1239\t|\t2\t|\tphylum\t|
200783\t|\t2\t|\tphylum\t|
28889\t|\t2157\t|\tphylum\t|
562\t|\t1224\t|\tspecies\t|
1423\t|\t1239\t|\tspecies\t|
224324\t|\t200783\t|\tspecies\t|
2287\t|\t28889\t|\tspecies\t|
9606\t|\t7711\t|\tspecies\t|
10090\t|\t7711\t|\tspecies\t|
9031\t|\t7711\t|\tspecies\t|
7955\t|\t7711\t|\tspecies\t|
6100\t|\t6073\t|\tspecies\t|
";

const RICH_PVTAX_BASE_NAMES: &str = "\
1\t|\troot\t|\t\t|\tscientific name\t|
131567\t|\tcellular organisms\t|\t\t|\tscientific name\t|
2\t|\tBacteria\t|\t\t|\tscientific name\t|
2157\t|\tArchaea\t|\t\t|\tscientific name\t|
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|
28384\t|\tother sequences\t|\t\t|\tscientific name\t|
81077\t|\tartificial sequences\t|\t\t|\tscientific name\t|
32630\t|\tsynthetic construct\t|\t\t|\tscientific name\t|
29278\t|\tCloning vector pUC19\t|\t\t|\tscientific name\t|
32644\t|\tunidentified\t|\t\t|\tscientific name\t|
33208\t|\tMetazoa\t|\t\t|\tscientific name\t|
6073\t|\tCnidaria\t|\t\t|\tscientific name\t|
7711\t|\tChordata\t|\t\t|\tscientific name\t|
1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|
1239\t|\tBacillota\t|\t\t|\tscientific name\t|
200783\t|\tAquificota\t|\t\t|\tscientific name\t|
28889\t|\tThermoproteota\t|\t\t|\tscientific name\t|
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|
1423\t|\tBacillus subtilis\t|\t\t|\tscientific name\t|
224324\t|\tAquifex aeolicus\t|\t\t|\tscientific name\t|
2287\t|\tSulfolobus acidocaldarius\t|\t\t|\tscientific name\t|
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|
10090\t|\tMus musculus\t|\t\t|\tscientific name\t|
9031\t|\tGallus gallus\t|\t\t|\tscientific name\t|
7955\t|\tDanio rerio\t|\t\t|\tscientific name\t|
6100\t|\tAequorea victoria\t|\t\t|\tscientific name\t|
";

fn build_rich_pvtax(dir: &std::path::Path) -> Arc<TaxPvtaxView> {
    let mut nodes = String::from(RICH_PVTAX_BASE_NODES);
    let mut names = String::from(RICH_PVTAX_BASE_NAMES);
    for i in 0..260u32 {
        let cni = 50_000 + i;
        let _ = writeln!(nodes, "{cni}\t|\t6073\t|\tspecies\t|");
        let _ = writeln!(
            names,
            "{cni}\t|\tCnidaria sp{i}\t|\t\t|\tscientific name\t|"
        );
        let cho = 60_000 + i;
        let _ = writeln!(nodes, "{cho}\t|\t7711\t|\tspecies\t|");
        let _ = writeln!(
            names,
            "{cho}\t|\tChordata sp{i}\t|\t\t|\tscientific name\t|"
        );
        let bac = 70_000 + i;
        let _ = writeln!(nodes, "{bac}\t|\t1224\t|\tspecies\t|");
        let _ = writeln!(
            names,
            "{bac}\t|\tBacteria sp{i}\t|\t\t|\tscientific name\t|"
        );
    }
    for i in 0..8u32 {
        let arc = 75_000 + i;
        let _ = writeln!(nodes, "{arc}\t|\t28889\t|\tspecies\t|");
        let _ = writeln!(names, "{arc}\t|\tArchaea sp{i}\t|\t\t|\tscientific name\t|");
    }

    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
    let tax_path = dir.join("tax.pvtax");
    let src = TaxonomyInputSource::detect(&taxdump).expect("detect");
    TaxPvtaxBuilder::build_to_file(&src, &tax_path, "2026_03").expect("build pvtax");
    Arc::new(
        TaxPvtaxView::open(
            &tax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("open pvtax"),
    )
}

fn build_vault_reader(
    dir: &std::path::Path,
    name: &str,
    sto: &str,
    pvtax: Option<Arc<TaxPvtaxView>>,
) -> Arc<VaultReader<LocalMmapStorage>> {
    let vault_path = dir.join(format!("{name}.pvault"));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish vault");
    let mut reader =
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader");
    if let Some(tax) = pvtax {
        reader.set_taxonomy(tax);
    }
    Arc::new(reader)
}

fn parse_residues(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

fn synthesize_pair_count(reader: &VaultReader<LocalMmapStorage>, chains: &[(&str, &str)]) -> usize {
    let parsed: Vec<Vec<Residue>> = chains.iter().map(|&(_, s)| parse_residues(s)).collect();
    let q_chains: Vec<ChainQuery<'_>> = chains
        .iter()
        .enumerate()
        .map(|(i, &(hdr, _))| ChainQuery {
            chain_id: u16::try_from(i).expect("chain_id"),
            header: hdr,
            residues: &parsed[i],
        })
        .collect();
    let paired = reader
        .synthesize_paired_msa(&PairedMsaQuery {
            chains: &q_chains,
            min_centroid_pct_id: Percentage::new(40).expect("40"),
            max_clusters_per_chain: NonZeroU16::new(16).expect("16"),
            max_paired_rows: NonZeroU32::new(512).expect("512"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
        })
        .expect("synthesize_paired_msa");
    paired.slab.len()
}

fn make_improving_variant(base: &str, salt: usize) -> String {
    let mut bytes = base.replace('C', "S").into_bytes();
    let pos = 10 + (salt % 20);
    bytes[pos] = b'D';
    bytes[pos + 1] = b'E';
    String::from_utf8(bytes).expect("ascii")
}

#[test]
fn wave8_p1_9_synthetic_and_vector_subtree_rejected_in_pairing_and_orthologs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());
    let better_vec = make_improving_variant(SEQ_A_CNIDARIA, 1);
    let better_syn = make_improving_variant(SEQ_A_CNIDARIA, 2);
    let better_unid = make_improving_variant(SEQ_A_CNIDARIA, 3);
    let better_native = make_improving_variant(SEQ_A_CNIDARIA, 4);

    // Chain A & B share ONLY synthetic/vector TaxIDs (29278 under 28384, 32630, 32644)
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS A_CENT DE Centroid TaxID=6100\n\
         #=GS A_VEC  DE Vector TaxID=29278\n\
         #=GS A_SYN  DE Synthetic TaxID=32630\n\
         #=GS A_UNID DE Unidentified TaxID=32644\n\
         #=GS A_NAT  DE NativeOrth TaxID=50000\n\
         A_CENT {SEQ_A_CNIDARIA}\n\
         A_VEC  {better_vec}\n\
         A_SYN  {better_syn}\n\
         A_UNID {better_unid}\n\
         A_NAT  {better_native}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS B_CENT DE Centroid TaxID=9606\n\
         #=GS B_VEC  DE Vector TaxID=29278\n\
         #=GS B_SYN  DE Synthetic TaxID=32630\n\
         #=GS B_UNID DE Unidentified TaxID=32644\n\
         B_CENT {SEQ_B_CHORDATA}\n\
         B_VEC  {SEQ_B_CHORDATA}\n\
         B_SYN  {SEQ_B_CHORDATA}\n\
         B_UNID {SEQ_B_CHORDATA}\n//\n"
    );
    let reader = build_vault_reader(tmp.path(), "vec_rej", &sto, Some(pvtax));
    let svc = VaultService::new(Arc::clone(&reader));
    let fasta = format!(">A OX=29278\n{SEQ_A_CNIDARIA}\n>B OX=29278\n{SEQ_B_CHORDATA}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");

    assert_eq!(
        rep.paired_species_count, 0,
        "28384 vector descendants, 32630, 32644, and synthetic OX headers must produce 0 paired species"
    );
    assert_eq!(
        synthesize_pair_count(
            &reader,
            &[
                ("A OX=29278", SEQ_A_CNIDARIA),
                ("B OX=29278", SEQ_B_CHORDATA)
            ]
        ),
        0
    );
    let orths = &rep.chains[0].backup_orthologs;
    assert_eq!(
        orths.len(),
        1,
        "Only genuine native ortholog must survive: {orths:?}"
    );
    assert_eq!(orths[0].accession, "A_NAT");
}

#[test]
fn wave8_p1_9_transgenic_multihost_cross_phylum_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // Multi-host transgenic GFP-like Cnidaria cluster (250 Cnidaria + 4 transgenic Chordata:
    // Mus musculus 10090, Homo sapiens 9606, Gallus gallus 9031, Danio rerio 7955 -> 1.57% <= 16)
    // paired with two native Chordata chains (LYSC-like + ADRB2-like, 50 Chordata each).
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID GfpCnidaria\n");
    sto.push_str("#=GS GFP_CENT DE GFP TaxID=6100\n");
    for i in 0..250u32 {
        let tid = 50_000 + i;
        let _ = writeln!(sto, "#=GS GFP_CNI_{i:03} DE Cnidaria TaxID={tid}");
    }
    for (tag, tid) in [
        ("GFP_MOUSE", 10090u32),
        ("GFP_HUMAN", 9606),
        ("GFP_CHICK", 9031),
        ("GFP_DANIO", 7955),
    ] {
        let _ = writeln!(sto, "#=GS {tag} DE Transgenic TaxID={tid}");
    }
    let _ = writeln!(sto, "GFP_CENT {SEQ_A_CNIDARIA}");
    for i in 0..250u32 {
        let _ = writeln!(sto, "GFP_CNI_{i:03} {SEQ_A_CNIDARIA}");
    }
    for tag in ["GFP_MOUSE", "GFP_HUMAN", "GFP_CHICK", "GFP_DANIO"] {
        let _ = writeln!(sto, "{tag} {SEQ_A_CNIDARIA}");
    }
    sto.push_str("//\n");

    for (fam, seq) in [
        ("LyscChord", SEQ_B_CHORDATA),
        ("Adrb2Chord", SEQ_C_CHORDATA),
    ] {
        let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID {fam}");
        for (tag, tid) in [
            ("MOUSE", 10090u32),
            ("HUMAN", 9606),
            ("CHICK", 9031),
            ("DANIO", 7955),
        ] {
            let _ = writeln!(sto, "#=GS {fam}_{tag} DE Chordata TaxID={tid}");
        }
        for i in 0..50u32 {
            let tid = 60_000 + i;
            let _ = writeln!(sto, "#=GS {fam}_C_{i:02} DE Chordata TaxID={tid}");
        }
        for tag in ["MOUSE", "HUMAN", "CHICK", "DANIO"] {
            let _ = writeln!(sto, "{fam}_{tag} {seq}");
        }
        for i in 0..50u32 {
            let _ = writeln!(sto, "{fam}_C_{i:02} {seq}");
        }
        sto.push_str("//\n");
    }

    let reader = build_vault_reader(tmp.path(), "transgenic_3chain", &sto, Some(pvtax));
    let svc = VaultService::new(Arc::clone(&reader));
    let fasta_abc =
        format!(">GFP\n{SEQ_A_CNIDARIA}\n>LYSC\n{SEQ_B_CHORDATA}\n>ADRB2\n{SEQ_C_CHORDATA}\n");
    let fasta_cab =
        format!(">ADRB2\n{SEQ_C_CHORDATA}\n>GFP\n{SEQ_A_CNIDARIA}\n>LYSC\n{SEQ_B_CHORDATA}\n");
    let rep_abc = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_abc))
        .expect("audit abc");
    let rep_cab = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_cab))
        .expect("audit cab");

    assert_eq!(rep_abc.paired_species_count, 0);
    assert_eq!(rep_cab.paired_species_count, 0);
    assert_eq!(
        synthesize_pair_count(
            &reader,
            &[
                ("GFP", SEQ_A_CNIDARIA),
                ("LYSC", SEQ_B_CHORDATA),
                ("ADRB2", SEQ_C_CHORDATA)
            ]
        ),
        0
    );
    let zero_diag = rep_abc
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES")
        .expect("MULTIMER_ZERO_PAIRED_SPECIES");
    assert!(
        zero_diag
            .message
            .contains("up to 2/3 chains share a common species"),
        "LYSC + ADRB2 Chordata subcomplex must still report 2/3 partial coverage: {}",
        zero_diag.message
    );
}

#[test]
fn wave8_p1_9_cross_kingdom_expression_vector_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // Cross-kingdom expression-vector contamination: P53 (250 Chordata + 4 Bacteria hosts) + MBP (50 Bacteria)
    let mut sto_pm = String::from("# STOCKHOLM 1.0\n#=GF ID P53Chord\n");
    sto_pm.push_str("#=GS P53_HUMAN DE P53 TaxID=9606\n");
    for i in 0..250u32 {
        let tid = 60_000 + i;
        let _ = writeln!(sto_pm, "#=GS P53_C_{i:03} DE Chordata TaxID={tid}");
    }
    for (idx, tid) in [562u32, 70_000, 70_001, 70_002].into_iter().enumerate() {
        let _ = writeln!(sto_pm, "#=GS P53_BAC_{idx} DE VectorHost TaxID={tid}");
    }
    let _ = writeln!(sto_pm, "P53_HUMAN {SEQ_B_CHORDATA}");
    for i in 0..250u32 {
        let _ = writeln!(sto_pm, "P53_C_{i:03} {SEQ_B_CHORDATA}");
    }
    for idx in 0..4 {
        let _ = writeln!(sto_pm, "P53_BAC_{idx} {SEQ_B_CHORDATA}");
    }
    sto_pm.push_str("//\n# STOCKHOLM 1.0\n#=GF ID MbpBac\n");
    sto_pm.push_str("#=GS MBP_ECOLI DE MBP TaxID=562\n");
    for i in 0..50u32 {
        let tid = 70_000 + i;
        let _ = writeln!(sto_pm, "#=GS MBP_B_{i:02} DE Bacteria TaxID={tid}");
    }
    let _ = writeln!(sto_pm, "MBP_ECOLI {SEQ_D_BACTERIA}");
    for i in 0..50u32 {
        let _ = writeln!(sto_pm, "MBP_B_{i:02} {SEQ_D_BACTERIA}");
    }
    sto_pm.push_str("//\n");

    let reader_pm = build_vault_reader(tmp.path(), "p53_mbp", &sto_pm, Some(pvtax));
    let svc_pm = VaultService::new(Arc::clone(&reader_pm));
    let rep_pm = svc_pm
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">P53\n{SEQ_B_CHORDATA}\n>MBP\n{SEQ_D_BACTERIA}\n"
        )))
        .expect("audit p53+mbp");
    assert_eq!(rep_pm.paired_species_count, 0);
    assert_eq!(
        synthesize_pair_count(
            &reader_pm,
            &[("P53", SEQ_B_CHORDATA), ("MBP", SEQ_D_BACTERIA)]
        ),
        0
    );
}

#[test]
fn wave8_p1_9_broad_multi_kingdom_and_native_same_clade_heteromers_100pct_preserved() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // 1. Universal ribosomal-like complex across Bacteria (12), Archaea (4), Chordata (4) = 20 shared species
    let mut shared_taxa: Vec<u32> = (70_000..70_012).collect();
    shared_taxa.extend(75_000..75_004);
    shared_taxa.extend(60_000..60_004);
    let mut sto_ribo = String::new();
    for (fam, seq) in [("RiboA", SEQ_B_CHORDATA), ("RiboB", SEQ_D_BACTERIA)] {
        let _ = writeln!(sto_ribo, "# STOCKHOLM 1.0\n#=GF ID {fam}");
        for &tid in &shared_taxa {
            let _ = writeln!(sto_ribo, "#=GS {fam}_{tid} DE Ribo TaxID={tid}");
        }
        for &tid in &shared_taxa {
            let _ = writeln!(sto_ribo, "{fam}_{tid} {seq}");
        }
        sto_ribo.push_str("//\n");
    }
    let reader_ribo = build_vault_reader(
        tmp.path(),
        "ribo_multi",
        &sto_ribo,
        Some(Arc::clone(&pvtax)),
    );
    let svc_ribo = VaultService::new(Arc::clone(&reader_ribo));
    let rep_ribo = svc_ribo
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">RiboA\n{SEQ_B_CHORDATA}\n>RiboB\n{SEQ_D_BACTERIA}\n"
        )))
        .expect("audit ribo");
    assert_eq!(
        rep_ribo.paired_species_count, 20,
        "Universal multi-kingdom family (>= 3 independent species per clade) must preserve 100% of pairs"
    );
    assert_eq!(
        synthesize_pair_count(
            &reader_ribo,
            &[("RiboA", SEQ_B_CHORDATA), ("RiboB", SEQ_D_BACTERIA)]
        ),
        20
    );

    // 2. Native same-clade heteromer (30 Chordata species) with permutation invariance
    let mut sto_native = String::new();
    for (fam, seq) in [("Hba", SEQ_B_CHORDATA), ("Hbb", SEQ_C_CHORDATA)] {
        let _ = writeln!(sto_native, "# STOCKHOLM 1.0\n#=GF ID {fam}");
        for i in 0..30u32 {
            let tid = 60_000 + i;
            let _ = writeln!(sto_native, "#=GS {fam}_{i:02} DE Globin TaxID={tid}");
        }
        for i in 0..30u32 {
            let _ = writeln!(sto_native, "{fam}_{i:02} {seq}");
        }
        sto_native.push_str("//\n");
    }
    let reader_nat = build_vault_reader(tmp.path(), "native_hb", &sto_native, Some(pvtax));
    let svc_nat = VaultService::new(Arc::clone(&reader_nat));
    let rep_ab = svc_nat
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Hba\n{SEQ_B_CHORDATA}\n>Hbb\n{SEQ_C_CHORDATA}\n"
        )))
        .expect("audit ab");
    let rep_ba = svc_nat
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Hbb\n{SEQ_C_CHORDATA}\n>Hba\n{SEQ_B_CHORDATA}\n"
        )))
        .expect("audit ba");
    assert_eq!(rep_ab.paired_species_count, 30);
    assert_eq!(rep_ba.paired_species_count, 30);
    assert_eq!(
        synthesize_pair_count(
            &reader_nat,
            &[("Hba", SEQ_B_CHORDATA), ("Hbb", SEQ_C_CHORDATA)]
        ),
        30
    );
}

#[test]
fn wave8_p1_9_backup_ortholog_purity_thermophile_and_ancestral_preservation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // 1. 14-species Cnidaria cluster + 1 super-hydrophilic 0-Cys transgenic Mouse (10090) + 1 native Cnidaria ortholog.
    //    Mouse must be rejected as IsolatedOutlierTaxon; native Cnidaria ortholog must win!
    let mouse_super_soluble = SEQ_A_CNIDARIA.replace('C', "S").replace("VV", "DD");
    let native_improving = make_improving_variant(SEQ_A_CNIDARIA, 5);
    let mut sto_gfp = String::from("# STOCKHOLM 1.0\n#=GF ID GfpOrth\n");
    sto_gfp.push_str("#=GS GFP_WT DE WT TaxID=6100\n");
    sto_gfp.push_str("#=GS GFP_TRANSGENIC_MOUSE DE MouseGFP TaxID=10090\n");
    sto_gfp.push_str("#=GS GFP_NATIVE_ORTH DE NativeCnidaria TaxID=50000\n");
    for i in 1..14u32 {
        let tid = 50_000 + i;
        let _ = writeln!(sto_gfp, "#=GS GFP_BG_{i:02} DE BgCnidaria TaxID={tid}");
    }
    let _ = writeln!(sto_gfp, "GFP_WT {SEQ_A_CNIDARIA}");
    let _ = writeln!(sto_gfp, "GFP_TRANSGENIC_MOUSE {mouse_super_soluble}");
    let _ = writeln!(sto_gfp, "GFP_NATIVE_ORTH {native_improving}");
    for i in 1..14u32 {
        let _ = writeln!(sto_gfp, "GFP_BG_{i:02} {SEQ_A_CNIDARIA}");
    }
    sto_gfp.push_str("//\n");

    let reader_gfp = build_vault_reader(tmp.path(), "orth_gfp", &sto_gfp, Some(Arc::clone(&pvtax)));
    let svc_gfp = VaultService::new(reader_gfp);
    let rep_gfp = svc_gfp
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">GFP\n{SEQ_A_CNIDARIA}\n"
        )))
        .expect("audit gfp");
    let orths = &rep_gfp.chains[0].backup_orthologs;
    assert_eq!(
        orths.len(),
        1,
        "Transgenic mouse must be filtered out: {orths:?}"
    );
    assert_eq!(orths[0].accession, "GFP_NATIVE_ORTH");

    // 2. Genuine bacterial clade (>= 3 bacterial species) + rare-phylum Aquifex thermophile inside
    //    a bacterial cluster + ancestral Metazoa(33208) member inside a Chordata cluster -> ALL preserved!
    let mut sto_thermo = String::from("# STOCKHOLM 1.0\n#=GF ID ThermoFam\n");
    sto_thermo.push_str("#=GS WT_CHORD DE Human TaxID=9606\n");
    sto_thermo.push_str("#=GS ORTH_AQUIFEX DE Aquifex TaxID=224324\n");
    sto_thermo.push_str("#=GS ORTH_METAZOA DE BroadMetazoa TaxID=33208\n");
    sto_thermo.push_str("#=GS BAC_2 DE Ecoli TaxID=562\n");
    sto_thermo.push_str("#=GS BAC_3 DE Bsubtilis TaxID=1423\n");
    for i in 0..55u32 {
        let tid = 60_000 + i;
        let _ = writeln!(sto_thermo, "#=GS CHORD_BG_{i:02} DE Chordata TaxID={tid}");
    }
    let _ = writeln!(sto_thermo, "WT_CHORD {SEQ_A_CNIDARIA}");
    let _ = writeln!(sto_thermo, "ORTH_AQUIFEX {mouse_super_soluble}");
    let _ = writeln!(sto_thermo, "ORTH_METAZOA {native_improving}");
    let _ = writeln!(sto_thermo, "BAC_2 {SEQ_A_CNIDARIA}");
    let _ = writeln!(sto_thermo, "BAC_3 {SEQ_A_CNIDARIA}");
    for i in 0..55u32 {
        let _ = writeln!(sto_thermo, "CHORD_BG_{i:02} {SEQ_A_CNIDARIA}");
    }
    sto_thermo.push_str("//\n");

    let reader_th = build_vault_reader(tmp.path(), "orth_thermo", &sto_thermo, Some(pvtax));
    let svc_th = VaultService::new(reader_th);
    let rep_th = svc_th
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">WT\n{SEQ_A_CNIDARIA}\n"
        )))
        .expect("audit thermo");
    let th_accs: Vec<&str> = rep_th.chains[0]
        .backup_orthologs
        .iter()
        .map(|o| o.accession.as_str())
        .collect();
    assert!(
        th_accs.contains(&"ORTH_AQUIFEX"),
        "Genuine bacterial clade (>= 3 bacterial species) must preserve thermophile ortholog: {th_accs:?}"
    );
    assert!(
        th_accs.contains(&"ORTH_METAZOA"),
        "Ancestral Metazoa(33208) member inside Chordata cluster must be preserved via Euler congruence: {th_accs:?}"
    );
}

#[test]
fn wave8_p1_9_taxonomy_unavailable_graceful_fallback() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let better_native = make_improving_variant(SEQ_A_CNIDARIA, 7);
    let better_syn = make_improving_variant(SEQ_A_CNIDARIA, 8);

    // No tax.pvtax attached! Scalar 32630/32644/28384 must still be excluded, while normal TaxIDs
    // (10090, 50000) pair and select backup orthologs gracefully without regression.
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID NoTaxA\n");
    sto.push_str("#=GS A_CENT DE Centroid TaxID=6100\n");
    sto.push_str("#=GS A_SYN  DE Synthetic TaxID=32630\n");
    sto.push_str("#=GS A_UNID DE Unidentified TaxID=32644\n");
    sto.push_str("#=GS A_MOUSE DE Mouse TaxID=10090\n");
    for i in 0..15u32 {
        let tid = 50_000 + i;
        let _ = writeln!(sto, "#=GS A_BG_{i:02} DE Bg TaxID={tid}");
    }
    let _ = writeln!(sto, "A_CENT {SEQ_A_CNIDARIA}");
    let _ = writeln!(sto, "A_SYN  {better_syn}");
    let _ = writeln!(sto, "A_UNID {better_syn}");
    let _ = writeln!(sto, "A_MOUSE {better_native}");
    for i in 0..15u32 {
        let _ = writeln!(sto, "A_BG_{i:02} {SEQ_A_CNIDARIA}");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID NoTaxB\n");
    sto.push_str("#=GS B_SYN DE Synthetic TaxID=32630\n");
    sto.push_str("#=GS B_MOUSE DE Mouse TaxID=10090\n");
    let _ = writeln!(sto, "B_SYN {SEQ_B_CHORDATA}");
    let _ = writeln!(sto, "B_MOUSE {SEQ_B_CHORDATA}");
    sto.push_str("//\n");

    let reader = build_vault_reader(tmp.path(), "no_tax", &sto, None);
    assert!(reader.metadata().taxonomy().is_none());
    let svc = VaultService::new(Arc::clone(&reader));
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A\n{SEQ_A_CNIDARIA}\n>B\n{SEQ_B_CHORDATA}\n"
        )))
        .expect("audit no tax");

    assert_eq!(
        rep.paired_species_count, 1,
        "Without tax.pvtax, 32630 must be rejected while 10090 pairs gracefully"
    );
    assert_eq!(
        synthesize_pair_count(&reader, &[("A", SEQ_A_CNIDARIA), ("B", SEQ_B_CHORDATA)]),
        1
    );
    let orths = &rep.chains[0].backup_orthologs;
    assert_eq!(orths.len(), 1);
    assert_eq!(orths[0].accession, "A_MOUSE");
}
