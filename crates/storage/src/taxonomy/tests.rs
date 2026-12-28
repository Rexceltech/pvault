use super::*;
use crate::format::IntegrityPolicy;
use pvault_core::types::TaxId;
use pvault_core::types::provenance::ProvenancePreset;
use std::path::Path;

#[test]
fn test_ncbi_taxdump_and_mmseqs_binary_roundtrip_and_euler_intervals() {
    let tmp = tempfile::tempdir().unwrap();
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir).unwrap();

    // Build a synthetic taxonomy tree:
    // 1 (root, no rank)
    // ├── 2 (Bacteria, superkingdom)
    // │   └── 562 (Escherichia coli, species)
    // │       └── 83333 (Escherichia coli K-12, strain)
    // └── 2759 (Eukaryota, superkingdom)
    //     └── 40674 (Mammalia, class)
    //         ├── 9606 (Homo sapiens, species)
    //         └── 10090 (Mus musculus, species)
    // Plus merged: 99999 -> 9606
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
          2\t|\t1\t|\tsuperkingdom\t|\n\
          562\t|\t2\t|\tspecies\t|\n\
          83333\t|\t562\t|\tstrain\t|\n\
          2759\t|\t1\t|\tsuperkingdom\t|\n\
          40674\t|\t2759\t|\tclass\t|\n\
          9606\t|\t40674\t|\tspecies\t|\n\
          10090\t|\t40674\t|\tspecies\t|\n\
          629395\t|\t2759\t|\tgenus\t|\n",
    )
    .unwrap();
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
          2\t|\tBacteria\t|\tBacteria <bacteria>\t|\tscientific name\t|\n\
          562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
          83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
          2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
          40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
          9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
          10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n\
          629395\t|\tBacteria\t|\tBacteria <walking sticks>\t|\tscientific name\t|\n",
    )
    .unwrap();
    std::fs::write(taxdump_dir.join("merged.dmp"), "99999\t|\t9606\t|\n").unwrap();

    let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
    let pvtax_path = tmp.path().join("tax.pvtax");
    let stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01").unwrap();
    assert_eq!(stats.num_nodes, 9);
    assert_eq!(stats.num_internal_clades, 5);

    let view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
    // Homonym "Bacteria" must resolve to superkingdom TaxId(2), not walking-stick genus TaxId(629395)
    assert_eq!(view.resolve_name_to_tax_id("Bacteria"), TaxId::new(2));
    assert_eq!(view.resolve_name_to_tax_id("bacteria"), TaxId::new(2));
    let prov = view.provenance().unwrap().unwrap();
    assert_eq!(prov.preset, ProvenancePreset::NcbiTaxonomy);
    assert_eq!(prov.release_version, "2026_01");

    // Verify scientific names and merged TaxId redirect
    let hs = TaxId::new(9606).unwrap();
    let merged_hs = TaxId::new(99999).unwrap();
    assert_eq!(view.scientific_name(hs), Some("Homo sapiens"));
    assert_eq!(view.scientific_name(merged_hs), Some("Homo sapiens"));

    // Verify strain-to-species normalization
    let k12 = TaxId::new(83333).unwrap();
    let ecoli = TaxId::new(562).unwrap();
    assert_eq!(view.normalize_to_species(k12), Some(ecoli));
    assert_eq!(view.normalize_to_species(ecoli), Some(ecoli));
    assert_eq!(view.superkingdom_tax_id(k12), TaxId::new(2));
    assert_eq!(view.superkingdom_tax_id(hs), TaxId::new(2759));

    // Verify root / unclassified taxa without species/genus/superkingdom ancestors return None, never Some(TaxId(0))
    let root_tax = TaxId::new(1).unwrap();
    assert_eq!(view.normalize_to_species(root_tax), None);
    assert_eq!(view.superkingdom_tax_id(root_tax), None);
    let root_node = view.resolve_tax_id(root_tax).unwrap();
    assert_eq!(root_node.species_tax_id, None);
    assert_eq!(root_node.genus_tax_id, None);
    assert_eq!(root_node.superkingdom_tax_id, None);

    // Verify Euler-tour interval containment for Mammalia (40674)
    let (mam_id, mam_euler, mam_name) = view
        .resolve_clade(&CladeSelector::ByName("mammalia".to_string()))
        .unwrap();
    assert_eq!(mam_id.get(), 40674);
    assert_eq!(mam_name, "Mammalia");
    assert!(mam_euler.contains(view.dfs_rank(hs).unwrap()));
    assert!(mam_euler.contains(view.dfs_rank(TaxId::new(10090).unwrap()).unwrap()));
    assert!(!mam_euler.contains(view.dfs_rank(k12).unwrap()));
}

fn write_synthetic_sk_taxdump(taxdump_dir: &Path) {
    std::fs::create_dir_all(taxdump_dir).unwrap();
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
          10239\t|\t1\t|\tacellular root\t|\n\
          2731341\t|\t10239\t|\trealm\t|\n\
          10710\t|\t2731341\t|\tspecies\t|\n\
          131567\t|\t1\t|\tcellular root\t|\n\
          2\t|\t131567\t|\tdomain\t|\n\
          562\t|\t2\t|\tspecies\t|\n\
          2759\t|\t131567\t|\tdomain\t|\n\
          9606\t|\t2759\t|\tspecies\t|\n",
    )
    .unwrap();
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
          10239\t|\tViruses\t|\t\t|\tscientific name\t|\n\
          2731341\t|\tDuplodnaviria\t|\t\t|\tscientific name\t|\n\
          10710\t|\tEscherichia virus Lambda\t|\t\t|\tscientific name\t|\n\
          131567\t|\tcellular organisms\t|\t\t|\tscientific name\t|\n\
          2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
          562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
          2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
          9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
    )
    .unwrap();
}

#[test]
fn test_pvtax_v2_sec5_vault_superkingdom_bitmaps_roundtrip() {
    use crate::backend::LocalMmapStorage;
    use crate::reader::VaultReader;
    use crate::writer::{IngestCluster, IngestMember, VaultWriter};
    use pvault_core::types::{EntropyBin, Residue, SequenceDelta, TopologyMode};

    let tmp = tempfile::tempdir().unwrap();
    let taxdump_dir = tmp.path().join("taxdump");
    write_synthetic_sk_taxdump(&taxdump_dir);

    let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
    let pvtax_path = tmp.path().join("tax.pvtax");
    // First build tax.pvtax before vault so VaultWriter sorts tax_dir by dfs_rank
    TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();

    let vault_path = tmp.path().join("test_sk.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let cluster = IngestCluster {
        family_accession: "PF00001".to_string(),
        family_id_name: "FamTest".to_string(),
        centroid: vec![Residue::A; 16],
        col_entropy_bins: vec![EntropyBin::Conserved; 16],
        members: vec![
            IngestMember::centroid(
                "S0".to_string(),
                "TaxID=9606".to_string(),
                TaxId::new(9606),
                16,
            ),
            IngestMember::aligned_member(
                "S1".to_string(),
                "TaxID=562".to_string(),
                TaxId::new(562),
                16,
                100,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ),
            IngestMember::aligned_member(
                "S2".to_string(),
                "TaxID=9606".to_string(),
                TaxId::new(9606),
                16,
                100,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ),
            IngestMember::aligned_member(
                "S3".to_string(),
                "TaxID=10710".to_string(),
                TaxId::new(10710),
                16,
                100,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ),
        ],
    };
    writer.add_cluster(cluster).unwrap();
    writer.finish(&vault_path).unwrap();

    let stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();
    assert_eq!(stats.num_vault_superkingdom_tables, 1);

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let meta = reader.metadata();
    let pvtax = meta.taxonomy().expect("auto-discovered tax.pvtax");
    assert_eq!(pvtax.num_vault_superkingdom_tables(), 1);
    let sk_bms = meta.superkingdom_bitmaps();
    assert_eq!(sk_bms.len(), 3);
    let euk = sk_bms
        .iter()
        .find(|(tid, _)| tid.get() == 2759)
        .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
        .unwrap();
    let bac = sk_bms
        .iter()
        .find(|(tid, _)| tid.get() == 2)
        .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
        .unwrap();
    let vir = sk_bms
        .iter()
        .find(|(tid, _)| tid.get() == 10239)
        .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
        .unwrap();
    assert_eq!(euk, vec![0, 2]);
    assert_eq!(bac, vec![1]);
    assert_eq!(vir, vec![3]);
}

#[test]
fn test_refresh_vault_superkingdom_tables_preserves_euler_tour() {
    use crate::writer::{IngestCluster, IngestMember, VaultWriter};
    use pvault_core::types::{EntropyBin, Residue, TopologyMode};

    let tmp = tempfile::tempdir().unwrap();
    let taxdump_dir = tmp.path().join("taxdump");
    write_synthetic_sk_taxdump(&taxdump_dir);
    let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
    let pvtax_path = tmp.path().join("tax.pvtax");
    let base_stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();
    assert_eq!(base_stats.num_vault_superkingdom_tables, 0);

    let before_bytes = std::fs::read(&pvtax_path).unwrap();
    let before_view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
    let sec4_end = align_up_64(
        usize::try_from(u64::from_le(before_view.header.sec4_names_offset)).unwrap()
            + usize::try_from(u64::from_le(before_view.header.sec4_names_len)).unwrap(),
    );

    let vault_path = tmp.path().join("refresh_sk.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF00001".to_string(),
            family_id_name: "FamTest".to_string(),
            centroid: vec![Residue::A; 16],
            col_entropy_bins: vec![EntropyBin::Conserved; 16],
            members: vec![IngestMember::centroid(
                "S0".to_string(),
                "TaxID=9606".to_string(),
                TaxId::new(9606),
                16,
            )],
        })
        .unwrap();
    writer.finish(&vault_path).unwrap();

    let refreshed_stats = TaxPvtaxBuilder::refresh_vault_superkingdom_tables(
        &pvtax_path,
        std::slice::from_ref(&vault_path),
    )
    .unwrap();
    assert_eq!(refreshed_stats.num_vault_superkingdom_tables, 1);
    let after_bytes = std::fs::read(&pvtax_path).unwrap();
    assert_eq!(&before_bytes[128..sec4_end], &after_bytes[128..sec4_end]);
    let after_view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
    assert_eq!(
        before_view.header.euler_tour_crc32c,
        after_view.header.euler_tour_crc32c
    );
}

#[test]
fn test_cyclic_taxonomy_parent_links_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let taxdump_dir = tmp.path().join("cyclic_taxdump");
    std::fs::create_dir_all(&taxdump_dir).unwrap();
    // Root (1 -> 1) plus a 2-node directed cycle (10 -> 20 -> 10).
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
          10\t|\t20\t|\tgenus\t|\n\
          20\t|\t10\t|\tfamily\t|\n",
    )
    .unwrap();
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
          10\t|\tCycleA\t|\t\t|\tscientific name\t|\n\
          20\t|\tCycleB\t|\t\t|\tscientific name\t|\n",
    )
    .unwrap();

    let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
    let err = TaxPvtaxBuilder::build_to_bytes(&source, "2026_03")
        .expect_err("cyclic taxonomy parent links must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("Cycle detected"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn test_ancestor_at_dominant_clade_rank_leaf_ascent_kingdom_phylum_domain_realm() {
    let tmp = tempfile::tempdir().unwrap();
    let taxdump_dir = tmp.path().join("clade_rank_taxdump");
    std::fs::create_dir_all(&taxdump_dir).unwrap();
    // Covers:
    // - Eukaryota (superkingdom 2759) -> Viridiplantae (kingdom 33090) -> Spinacia oleracea (species leaf 3562)
    // - Bacteria (domain 2, NCBI 2025/2026 rank) -> Pseudomonadota (phylum 1224) -> E. coli (species leaf 562)
    // - Archaea (domain 2157) -> leaf directly under domain (215700)
    // - Viruses (realm 10239) -> leaf directly under realm (1023900)
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         33090\t|\t2759\t|\tkingdom\t|\n\
         3562\t|\t33090\t|\tspecies\t|\n\
         2\t|\t1\t|\tdomain\t|\n\
         1224\t|\t2\t|\tphylum\t|\n\
         562\t|\t1224\t|\tspecies\t|\n\
         2157\t|\t1\t|\tdomain\t|\n\
         215700\t|\t2157\t|\tspecies\t|\n\
         10239\t|\t1\t|\trealm\t|\n\
         1023900\t|\t10239\t|\tspecies\t|\n",
    )
    .unwrap();
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
         3562\t|\tSpinacia oleracea\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
         2157\t|\tArchaea\t|\t\t|\tscientific name\t|\n\
         215700\t|\tUnclassified archaeon\t|\t\t|\tscientific name\t|\n\
         10239\t|\tViruses\t|\t\t|\tscientific name\t|\n\
         1023900\t|\tUnclassified virus\t|\t\t|\tscientific name\t|\n",
    )
    .unwrap();

    let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
    let bytes = TaxPvtaxBuilder::build_to_bytes(&source, "2026_03").unwrap();
    let pvtax =
        TaxPvtaxView::from_bytes(bytes, crate::format::IntegrityPolicy::VerifyAllCrc32c).unwrap();

    // Spinach leaf -> Viridiplantae (Kingdom 33090)
    assert_eq!(
        pvtax.ancestor_at_dominant_clade_rank(TaxId::new(3562).unwrap()),
        Some(TaxId::new(33090).unwrap())
    );
    // E. coli leaf -> Pseudomonadota (Phylum 1224)
    assert_eq!(
        pvtax.ancestor_at_dominant_clade_rank(TaxId::new(562).unwrap()),
        Some(TaxId::new(1224).unwrap())
    );
    // Archaeon leaf directly under Domain -> Archaea (Domain 2157)
    assert_eq!(
        pvtax.ancestor_at_dominant_clade_rank(TaxId::new(215_700).unwrap()),
        Some(TaxId::new(2157).unwrap())
    );
    // Virus leaf directly under Realm -> Viruses (Realm 10239)
    assert_eq!(
        pvtax.ancestor_at_dominant_clade_rank(TaxId::new(1_023_900).unwrap()),
        Some(TaxId::new(10239).unwrap())
    );
}
