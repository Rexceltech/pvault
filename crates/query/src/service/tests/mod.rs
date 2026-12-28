//! Unit and integration tests for `VaultService` (`pvault_query::service::tests`).

mod colabfold;
mod dsl_metamorphic;
mod federated;
mod filter;
mod live_corpus_smoke;
mod p3d_join;
mod p3d_oracle;
mod proptest_oracle;
mod sort_federated_oracle;

use super::*;
use crate::reader::{ClusterSelector, LookupQuery};
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    ClusterId, Percentage, Residue, SectionKind, SeqHash64, TaxId, TopologyMode,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::metadata::FamilyMappingMode;
use pvault_storage::p3d::{CrossTableJoinKey, EnsembleResolutionSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::f32::consts::PI;
use std::io::Cursor;

pub(super) fn build_test_ensemble(
    seq_residues: &[Residue],
    hinge_amplitude_rad: f32,
) -> anyhow::Result<StoredEnsemble3D> {
    let len = seq_residues.len();
    let angles0: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            (
                -60.0 * PI / 180.0 + (i as f32) * 0.002,
                -45.0 * PI / 180.0,
                PI,
            )
        })
        .collect();
    let atoms0 = synthesize_ideal_backbone(seq_residues, &angles0);
    let frame0 = AnchoredTorsionFrame::from_cartesian(seq_residues, &atoms0, None)?;

    let mut angles1 = angles0;
    let hinge_start = len / 3;
    let hinge_end = (hinge_start + 8).min(len);
    for a in &mut angles1[hinge_start..hinge_end] {
        a.0 += hinge_amplitude_rad;
        a.1 -= hinge_amplitude_rad * (5.0 / 6.0);
    }
    let atoms1 = synthesize_ideal_backbone(seq_residues, &angles1);
    let frame1 = AnchoredTorsionFrame::from_cartesian(seq_residues, &atoms1, None)?;
    let delta1 = ConformationDelta::extract(&frame0, &frame1, 0)?;

    Ok(StoredEnsemble3D {
        state0: frame0,
        variant_deltas: vec![delta1],
    })
}

#[test]
fn test_conformation_filter_adt() {
    let cf = ConformationFilter::from_bool(true);
    assert!(cf.matches(true));
    assert!(!cf.matches(false));
}

#[test]
fn test_vault_service_inspect_overview_filter_and_3d_geometry() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TestServiceFam\n",
        "#=GF AC PF00099.1\n",
        "#=GS P99901/1-20 DE Tax=Homo sapiens TaxID=9606 RepID=P99901_HUMAN\n",
        "#=GS P99902/1-20 DE Tax=Homo sapiens TaxID=9606 RepID=P99902_HUMAN\n",
        "#=GS P99903/1-20 DE Tax=Mus musculus TaxID=10090 RepID=P99903_MOUSE\n",
        "P99901/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P99902/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P99903/1-20 ACDEFGHIKLMNPQRSTVWF\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("service_test.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    assert_eq!(
        reader.metadata().family_mapping_mode(),
        FamilyMappingMode::ExplicitFamilyNames
    );
    assert_eq!(
        reader
            .metadata()
            .tax_organism_name(TaxId::new(9606).unwrap()),
        Some("Homo sapiens")
    );
    assert_eq!(
        reader
            .metadata()
            .tax_organism_name(TaxId::new(10090).unwrap()),
        Some("Mus musculus")
    );

    let service = VaultService::new(reader);

    let overview = service.vault_overview();
    assert_eq!(overview.total_clusters, 1);
    assert_eq!(overview.total_sequences, 3);
    assert_eq!(overview.total_residues, 60);
    assert_eq!(overview.sections.len(), 8);

    let inspect = service.inspect_cluster(ClusterSelector::ByFamily("PF00099"), 5)?;
    assert_eq!(inspect.cluster_id, 0);
    assert_eq!(inspect.member_count, 3);
    assert_eq!(inspect.centroid_len, 20);
    assert_eq!(inspect.most_conserved_columns.len(), 5);
    assert_eq!(inspect.consensus_preview, "ACDEFGHIKLMNPQRSTVWY");
    assert_eq!(
        inspect.centroid_description,
        "Tax=Homo sapiens TaxID=9606 RepID=P99901_HUMAN"
    );
    assert_eq!(inspect.top_tax_ids[0].taxon_label, "Homo sapiens (9606)");

    assert_service_metadata_and_spans(&service)?;

    let spec = MetadataFilterSpec::parse_where(Some("tax_id = 9606 AND len IN 15..25"))?;
    let filter_rep = service.filter_metadata_with_summary(&spec)?;
    assert_eq!(filter_rep.summary.matched_seq_count, 2);
    assert_eq!(filter_rep.summary.matched_cluster_count, 1);
    assert_eq!(filter_rep.summary.records.len(), 2);
    assert!(filter_rep.summary.records[0].biophysics.pi > 3.0);

    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:5,2:12")?;
    let geo_q = Geometry3dQuery::new(SeqId::new(0).unwrap(), pairs);
    assert!(
        service.measure_3d_geometry(&geo_q).is_err(),
        "measure_3d_geometry must fail fast when no .p3d structure vault is attached (INV-AUTHENTIC-3D-ONLY)"
    );
    assert!(inspect.spatial_conservation.is_none());

    Ok(())
}

fn assert_service_metadata_and_spans(
    service: &VaultService<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let lookup_recs = service.lookup(
        LookupQuery::ExactAccession("P99901/1-20"),
        crate::service::LookupEnrichment::FastSoa,
    )?;
    assert_eq!(lookup_recs.len(), 1);
    assert_eq!(
        lookup_recs[0].taxon_label.as_deref(),
        Some("Homo sapiens (9606)")
    );
    assert_eq!(
        lookup_recs[0].description,
        "Tax=Homo sapiens TaxID=9606 RepID=P99901_HUMAN"
    );

    let default_filter = MetadataFilterSpec::default();
    let limit_five = core::num::NonZeroU32::new(5).unwrap();
    let prosite_res = service.search_prosite("[AC]-C-D-E", &default_filter, limit_five)?;
    assert_eq!(prosite_res.matched_seq_count, 3);
    assert_eq!(
        prosite_res.sample_hits[0].taxon_label.as_deref(),
        Some("Homo sapiens (9606)")
    );
    assert!(!prosite_res.sample_hits[0].description.is_empty());

    let homolog_res = service.search_homologs(
        "ACDEFGHIKLMNPQRSTVWY",
        Percentage::new(50).unwrap(),
        &default_filter,
        limit_five,
    )?;
    let hit0 = &homolog_res.clusters[0];
    assert_eq!(
        (
            hit0.query_span.start_1based(),
            hit0.query_span.end_1based(),
            hit0.centroid_span.start_1based(),
            hit0.centroid_span.end_1based(),
            hit0.centroid_len
        ),
        (1, 20, 1, 20, 20)
    );
    assert_eq!(
        hit0.centroid_taxon_label.as_deref(),
        Some("Homo sapiens (9606)")
    );
    assert_eq!(
        hit0.centroid_description,
        "Tax=Homo sapiens TaxID=9606 RepID=P99901_HUMAN"
    );
    Ok(())
}

#[test]
fn test_identity_cluster_centroid_family_mode_and_pure1d_layout() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID UniRef100_P99901\n",
        "#=GF AC UniRef100_P99901\n",
        "#=GS UniRef100_P99901 DE Cluster: Kinase n=2 Tax=Homo sapiens TaxID=9606 RepID=P99901\n",
        "#=GS P99902/1-60 DE Homolog n=1 Tax=Homo sapiens TaxID=9606 RepID=P99902/1-60\n",
        "UniRef100_P99901 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "P99902/1-60      ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWF\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let pure_path = tmp.path().join("pure1d.pvault");

    let mut writer_pure = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer_pure.add_cluster(c))?;
    writer_pure.finish(&pure_path)?;

    let reader_pure = Arc::new(VaultReader::open(LocalMmapStorage::open(&pure_path)?)?);
    assert_eq!(
        reader_pure.metadata().family_mapping_mode(),
        FamilyMappingMode::IdentityClusterCentroid
    );
    assert_eq!(reader_pure.metadata().family_count(), 0);
    assert_eq!(
        reader_pure
            .metadata()
            .get_description(SeqId::new(0).unwrap())?,
        "Cluster: Kinase n=2 Tax=Homo sapiens TaxID=9606 RepID=P99901"
    );
    assert_eq!(
        reader_pure
            .metadata()
            .get_description(SeqId::new(1).unwrap())?,
        "Homolog n=1 Tax=Homo sapiens TaxID=9606 RepID=P99902/1-60"
    );

    let pure_sec3 = reader_pure
        .index_view()
        .header()
        .descriptor(SectionKind::CentroidArena)
        .byte_len;
    // De-Interleaved Section 3:
    // 60 residues: 3A (5-bit AA) = 46 B -> 64 B; 3B (checkpoint dir) = 16 B -> 64 B; 3C (entropy) = 15 B -> 64 B
    assert_eq!(pure_sec3, 192);
    assert_eq!(
        reader_pure
            .index_view()
            .centroid_entropy_slice(pvault_core::types::ClusterId::new(0).unwrap())
            .expect("entropy slice")
            .len(),
        15
    );

    let service = VaultService::new(reader_pure);
    let inspect = service.inspect_cluster(ClusterSelector::ByFamily("UniRef100_P99901"), 5)?;
    assert_eq!(inspect.cluster_id, 0);
    assert_eq!(
        inspect.family_name, None,
        "IdentityClusterCentroid vaults must omit family_name instead of fabricating centroid accession (INV-FAMILY-NAME-EXPLICIT-ONLY-1)"
    );
    assert_eq!(inspect.family_id, None);
    assert_eq!(inspect.centroid_accession, "UniRef100_P99901");

    let filter_rep = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(
        Some("family = 'UniRef100_P99901'"),
    )?)?;
    assert_eq!(filter_rep.summary.matched_seq_count, 2);
    // User-facing FilteredSeqRecordDto also omits fabricated centroid accession as family_name.
    let page = service
        .materialize_filter_page(&filter_rep.bitmap, crate::dsl::FilterPageRequest::default())?;
    assert!(
        page.iter()
            .all(|r| r.family_name.is_none() && r.family_id.is_none()),
        "FilteredSeqRecordDto on IdentityClusterCentroid vault must omit family_name/family_id"
    );

    Ok(())
}

#[test]
fn test_cluster_inspection_top_clades_and_centroid_is_fragment() -> anyhow::Result<()> {
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         33090\t|\t2759\t|\tkingdom\t|\n\
         3562\t|\t33090\t|\tspecies\t|\n\
         3563\t|\t33090\t|\tspecies\t|\n\
         3564\t|\t33090\t|\tspecies\t|\n\
         2\t|\t1\t|\tdomain\t|\n\
         1224\t|\t2\t|\tphylum\t|\n\
         562\t|\t1224\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
         3562\t|\tPlantA\t|\t\t|\tscientific name\t|\n\
         3563\t|\tPlantB\t|\t\t|\tscientific name\t|\n\
         3564\t|\tPlantC\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|\n\
         562\t|\tEcoliDup\t|\t\t|\tscientific name\t|\n",
    )?;
    let pvtax_path = tmp.path().join("tax.pvtax");
    let tax_src = TaxonomyInputSource::detect(&taxdump_dir)?;
    TaxPvtaxBuilder::build_to_file(&tax_src, &pvtax_path, "2026_03")?;
    let pvtax = Arc::new(pvault_storage::taxonomy::TaxPvtaxView::open(
        &pvtax_path,
        pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
    )?);

    // Cluster 0: Fragment centroid + 3 distinct plant species (Viridiplantae=3) + 2 duplicate E. coli (EcoliDup=2)
    // Cluster 1: Intact full-length centroid -> centroid_is_fragment == false
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let a3m_frag = format!(
        "#frag_cluster\n\
         >sp|P48701|RBL_DICAN Ribulose bisphosphate carboxylase (Fragment) OX=3562\n{seq}\n\
         >sp|P00875|RBL_SPIOL Ribulose bisphosphate carboxylase OX=3563\n{seq}\n\
         >sp|P00876|RBL_TOBAC Ribulose bisphosphate carboxylase OX=3564\n{seq}\n\
         >tr|B1|ECOLI_1 Rubisco-like OX=562\n{seq}\n\
         >tr|B2|ECOLI_2 Rubisco-like OX=562\n{seq}\n"
    );
    let a3m_intact = format!(
        "#intact_cluster\n\
         >sp|P00875|RBL_SPIOL Ribulose bisphosphate carboxylase OX=3563\n{seq}\n"
    );
    let vault_path = tmp.path().join("clade_dom.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_ingest::parse_a3m_stream(Cursor::new(a3m_frag.as_bytes()), "frag", |c| {
        writer.add_cluster(c)
    })?;
    pvault_ingest::parse_a3m_stream(Cursor::new(a3m_intact.as_bytes()), "intact", |c| {
        writer.add_cluster(c)
    })?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?.with_taxonomy(pvtax);
    let svc = VaultService::new(Arc::new(reader));

    let dto = svc.inspect_cluster(ClusterSelector::ById(ClusterId::ZERO), 5)?;
    assert!(
        dto.centroid_is_fragment,
        "centroid carrying '(Fragment)' must set centroid_is_fragment = true"
    );
    let dto_intact = svc.inspect_cluster(ClusterSelector::ById(ClusterId::new(1).unwrap()), 5)?;
    assert!(
        !dto_intact.centroid_is_fragment,
        "intact full-length centroid must set centroid_is_fragment = false"
    );
    // top_tax_ids puts duplicate E. coli (count=2) first, whereas top_clades & top_superkingdoms
    // correctly show Viridiplantae / Eukaryota (count=3) as dominant!
    assert_eq!(dto.top_tax_ids[0].tax_id.get(), 562);
    assert_eq!(dto.top_tax_ids[0].count, 2);
    assert_eq!(dto.top_clades[0].tax_id.get(), 33090);
    assert_eq!(dto.top_clades[0].count, 3);
    assert_eq!(dto.top_superkingdoms[0].tax_id.get(), 2759);
    assert_eq!(dto.top_superkingdoms[0].count, 3);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end integration test across .pvault + .p3d cross-table join and domain service methods"
)]
fn test_p3d_structure_vault_roundtrip_and_cross_table_join() -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, P3dChainId, StructureSource};
    use pvault_storage::p3d::{
        P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter,
    };

    let sto = "# STOCKHOLM 1.0\n#=GF ID TestJoinFam\n#=GF AC PF00888.1\n#=GS P99901/1-20 DE TaxID=9606 Human rep\n#=GS P99902/1-20 DE TaxID=10090 Mouse member\nP99901/1-20 ACDEFGHIKLMNPQRSTVWY\nP99902/1-20 ACDEFGHIKLMNPQRSTVWF\n//\n";
    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("seqs.pvault");
    let p3d_path = tmp.path().join("structures.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let seq0 = SeqId::new(0).unwrap();
    let seq0_residues = pvault_reader.decode_sequence(seq0)?;

    let ens0 = build_test_ensemble(
        &seq0_residues,
        0.25, // distinct 0.25 rad hinge perturbation
    )?;
    let span = CanonicalSpan0::from_raw(0, u16::try_from(seq0_residues.len())?).unwrap();
    let res = ExperimentalResolution::from_hundredths(185).unwrap(); // 1.85 A
    let states_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_residues)?);

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "P99901/1-20".to_owned(),
        secondary_accession: Some("TEST1_HUMAN".to_owned()),
        description: "Human crystal chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_residues.clone(),
        span,
        resolution: Some(res),
        source: StructureSource::WwPdb,
        col0_quality_q: 38,
        col1_worst_quality_q: 44,
        states_3di,
        state0_frame: ens0.state0.clone(),
        variants: vec![P3dVariantInput {
            delta: ens0.variant_deltas[0].clone(),
            condition_dict_id: 7,
            source: StructureSource::WwPdb,
            mean_quality_q: 40,
        }],
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let cid = P3dChainId::new(0).unwrap();
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    p3d_reader.verify_checksums()?;
    assert_eq!(p3d_reader.index_view().chains().len(), 1);

    let seq_hash = SeqHash64::compute(&seq0_residues);
    for key in [
        CrossTableJoinKey::BySeqHash(seq_hash),
        CrossTableJoinKey::BySeqHashAndSpan {
            hash: seq_hash,
            span,
        },
        CrossTableJoinKey::ByAccession("P99901/1-20"),
        CrossTableJoinKey::ByAccession("TEST1_HUMAN"),
    ] {
        assert_eq!(p3d_reader.resolve_join(key), vec![cid]);
    }

    let resolved_chain = p3d_reader.load_chain(cid)?;
    assert_eq!(resolved_chain.accession, "P99901/1-20");
    assert_eq!(resolved_chain.resolution, Some(res));
    assert_eq!(resolved_chain.residues, seq0_residues);
    assert_eq!(resolved_chain.state_roles.len(), 2);

    // Verify Pfam domain sub-segment slicing via secondary UniProt entry code (`TEST1_HUMAN/3-14`)
    let domain_slice = &seq0_residues[2..14];
    let domain_resolved = p3d_reader
        .resolve_and_load_matching_chain(pvault_storage::p3d::ChainLookupQuery {
            seq_hash: SeqHash64::compute(domain_slice),
            accession: Some("TEST1_HUMAN/3-14"),
            target_residues: domain_slice,
        })?
        .expect("Expected domain slice TEST1_HUMAN/3-14 to resolve from full-length .p3d chain");
    assert_eq!(domain_resolved.residues, domain_slice);
    assert_eq!(domain_resolved.ensemble.state0.len(), domain_slice.len());
    assert_eq!(domain_resolved.states_3di.len(), domain_slice.len());

    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);
    let resolved_ens = service.resolve_sequence_ensemble_3d(seq0, &seq0_residues)?;
    assert_eq!(
        resolved_ens.source,
        EnsembleResolutionSource::LinkedStructureVault { chain_id: cid }
    );
    assert!(resolved_ens.states_3di.is_some());

    let filter_with_3d = service.filter_metadata_with_summary(
        &MetadataFilterSpec::parse_where(
            Some("has_3d = true AND b_factor <= 25.0 AND max_b_factor <= 25.0 AND resolution <= 2.0 AND source = 'pdb' AND conformations >= 2"),
        )?,
    )?;
    assert_eq!(filter_with_3d.summary.matched_seq_count, 1);
    assert!(filter_with_3d.bitmap.contains(0));

    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:5,2:12")?;
    let geo_q = Geometry3dQuery::new(seq0, pairs);
    let geo = service.measure_3d_geometry(&geo_q)?;
    assert_eq!(geo.seq_id, 0);
    let comp = geo.conformation_comparison.unwrap();
    assert!(comp.global_lddt > 0.0 && comp.global_lddt <= 1.0);
    assert!(comp.tm_score > 0.0 && comp.tm_score <= 1.0);
    assert!(comp.superposed_rmsd_angstroms >= 0.0);
    assert!(geo.spatial_conservation.is_some());
    let inspect_with_3d = service.inspect_cluster(ClusterSelector::ByFamily("PF00888"), 5)?;
    assert!(inspect_with_3d.spatial_conservation.is_some());

    // Verify domain service capabilities
    let filter_ex = service
        .filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some("tax_id != 10090"))?)?;
    assert_eq!(filter_ex.summary.matched_seq_count, 1);

    let sdp_rules = crate::reader::ColumnConstraint::parse_rule_list("1A, 20Y")?;
    let sdp_bm = service.filter_cluster_by_column_constraints(
        ClusterSelector::ById(ClusterId::new(0).unwrap()),
        None,
        &sdp_rules,
    )?;
    assert_eq!(sdp_bm.len(), 1);
    assert!(sdp_bm.contains(0));

    let epi = service.compute_column_epistasis(
        ClusterSelector::ById(ClusterId::new(0).unwrap()),
        None,
        8,
        5,
    )?;
    assert_eq!(epi.evaluated_seqs, 2);

    let asr = service.reconstruct_ancestral_node(
        ClusterSelector::ById(ClusterId::new(0).unwrap()),
        None,
        None,
        crate::reader::TreeAlgorithm::NeighborJoining,
        crate::reader::TreeLeafLimit::DEFAULT_96,
        crate::reader::AsrSubstitutionModel::LgEmpirical,
    )?;
    assert_eq!(asr.ancestral_fasta_sequence.len(), 20);

    let doms = service.resolve_domain_architecture("P99901")?;
    assert_eq!(doms.bricks.len(), 1);
    assert_eq!(doms.bricks[0].accession, "P99901/1-20");

    Ok(())
}

#[test]
fn test_inspect_cluster_ranks_high_occupancy_conserved_columns_above_gapped_columns()
-> anyhow::Result<()> {
    // Use A3M stream where row 0 is explicitly the centroid (length 12):
    // Col 1 (0-based 0): all 3 members have 'W' -> occupancy = 3/3 (1.0), conservation = 1.0, H = 0.000
    // Col 2 (0-based 1): only centroid has 'A', 2 other members have '-' -> occupancy = 1/3 (0.333), conservation = 0.333, H = 0.000
    // Col 3 (0-based 2): 2 members have 'C', 1 has 'S' -> occupancy = 3/3 (1.0), conservation = 0.667, H > 0.0
    let a3m = concat!(
        "#GapVsCoreFam\n",
        ">SEQ1\n",
        "WACDEFGHIKLM\n",
        ">SEQ2\n",
        "W-CDEFGHIKLM\n",
        ">SEQ3\n",
        "W-SDEFGHIKLM\n",
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_ingest::parse_a3m_stream(Cursor::new(a3m.as_bytes()), "GapVsCoreFam", |c| {
        writer.add_cluster(c)
    })?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("gap_vs_core.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);
    let inspect = service.inspect_cluster(ClusterSelector::ById(ClusterId::new(0).unwrap()), 12)?;
    assert_eq!(inspect.most_conserved_columns.len(), 12);

    // Every 100%-occupied, 100%-conserved column (cols 1, 4..=12) comes first,
    // followed by col 3 (conservation = 0.667, occupancy = 1.0),
    // and the gapped col 2 (conservation = 0.333, occupancy = 0.333, H = 0.000) ranks LAST!
    assert_eq!(inspect.most_conserved_columns[0].col_1based.get(), 1);
    assert_eq!(inspect.most_conserved_columns[0].dominant_residue, "W");
    assert!((inspect.most_conserved_columns[0].conservation - 1.0).abs() < 1e-3);
    assert!((inspect.most_conserved_columns[0].occupancy - 1.0).abs() < 1e-3);

    let last = inspect.most_conserved_columns.last().unwrap();
    assert_eq!(last.col_1based.get(), 2);
    assert!((last.conservation - 0.333).abs() < 1e-2);
    assert!((last.occupancy - 0.333).abs() < 1e-2);

    let second_last = &inspect.most_conserved_columns[inspect.most_conserved_columns.len() - 2];
    assert_eq!(second_last.col_1based.get(), 3);
    assert!((second_last.conservation - 0.667).abs() < 1e-2);
    assert!((second_last.occupancy - 1.0).abs() < 1e-3);

    Ok(())
}

#[test]
fn test_lookup_enrichment_policies_and_section6_topology_reuse() -> anyhow::Result<()> {
    use crate::service::LookupEnrichment;
    use pvault_core::biophysics::BiophysicsSummaryDto;
    use pvault_core::types::{PolypeptideSlice, Residue, SequenceTermini};

    assert_eq!(
        LookupEnrichment::parse_str("fast"),
        Some(LookupEnrichment::FastSoa)
    );
    assert_eq!(
        LookupEnrichment::parse_str("EXACT"),
        Some(LookupEnrichment::ExactBiophysics)
    );
    assert_eq!(
        LookupEnrichment::parse_str("Motifs"),
        Some(LookupEnrichment::WithMotifs)
    );
    assert_eq!(LookupEnrichment::parse_str("bogus"), None);
    assert!(!LookupEnrichment::FastSoa.includes_motifs());
    assert!(!LookupEnrichment::ExactBiophysics.includes_motifs());
    assert!(LookupEnrichment::WithMotifs.includes_motifs());

    // Sequence containing @kinase_dfg motif ("VDFG") plus an unambiguous Hessa TM helix and polar low-complexity IDR tail
    let seq_str =
        "MKKLVVLLADFGVAAKKDEEFGHIKLMNPQRSTVWYLLLLLLLLLLLLLLLLLLLLLSSSSSSSSSSSSSSSSSSSSSSSSSSSS";
    let a3m = format!("#KinaseTestFam\n>P12345_KIN\n{seq_str}\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_ingest::parse_a3m_stream(Cursor::new(a3m.as_bytes()), "KinaseTestFam", |c| {
        writer.add_cluster(c)
    })?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("enrichment_test.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    let q = LookupQuery::ExactAccession("P12345_KIN");

    let fast_recs = service.lookup(q, LookupEnrichment::FastSoa)?;
    let exact_recs = service.lookup(q, LookupEnrichment::ExactBiophysics)?;
    let motif_recs = service.lookup(q, LookupEnrichment::WithMotifs)?;
    assert_eq!(fast_recs.len(), 1);
    assert_eq!(exact_recs.len(), 1);
    assert_eq!(motif_recs.len(), 1);

    // FastSoa and ExactBiophysics execute 0 PROSITE motif scans; WithMotifs populates matched_motifs
    assert!(fast_recs[0].matched_motifs.is_empty());
    assert!(exact_recs[0].matched_motifs.is_empty());
    assert!(!motif_recs[0].matched_motifs.is_empty());

    // Section 6 topology reuse in hydrate_biophysics_for_vault_seq is 100% bit-exact with from_polypeptide
    let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let view = reader.index_view();
    let termini = view
        .soa_biophys()
        .map_or(SequenceTermini::NONE, |s| s.seq_termini(0));
    let expected_exact =
        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::with_termini(&residues, termini));
    assert_eq!(exact_recs[0].biophysics, expected_exact);
    assert_eq!(motif_recs[0].biophysics, expected_exact);
    assert_eq!(
        fast_recs[0].biophysics.tm_helices,
        expected_exact.tm_helices
    );
    assert_eq!(
        fast_recs[0].biophysics.has_signal_peptide,
        expected_exact.has_signal_peptide
    );
    assert_eq!(
        fast_recs[0].biophysics.coiled_coils,
        expected_exact.coiled_coils
    );
    assert_eq!(
        fast_recs[0].biophysics.longest_idr,
        expected_exact.longest_idr
    );

    assert!(
        expected_exact.tm_helices >= 1 && expected_exact.longest_idr >= 20,
        "test fixture must carry non-zero Section 6 topology so empty-slice guard is exercised"
    );

    // Empty-residue slice must never inherit non-zero stored topology for either curated_sp = false or true
    for curated_sp in [false, true] {
        let empty_bio = crate::dsl::eval::hydrate_biophysics_for_vault_seq(
            PolypeptideSlice::with_termini(&[], SequenceTermini::NONE),
            view.soa_biophys().as_ref(),
            0,
            curated_sp,
        );
        assert!((empty_bio.pi - 7.0).abs() < 1e-6);
        assert_eq!(empty_bio.tm_helices, 0);
        assert!(!empty_bio.has_signal_peptide);
        assert_eq!(empty_bio.coiled_coils, 0);
        assert_eq!(empty_bio.longest_idr, 0);
    }

    Ok(())
}

const LANE_A_DOMAIN_SEQ: &str =
    "DQIRLWELERNRLKFTEGYLYKDFLSQADFEALRDYARELGVLLWENDKKRMFFVTKEGHEQVKAAKE";
const LANE_A_DOM2_SEQ: &str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";

fn build_lane_a_domain_p3d(
    dir: &std::path::Path,
) -> anyhow::Result<
    Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, CofactorCode, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let full_len = 447usize;
    let mut full_res = vec![Residue::A; full_len];
    for (k, b) in LANE_A_DOMAIN_SEQ.bytes().enumerate() {
        full_res[374 + k] = Residue::from_ascii(b).expect("aa");
    }
    let atoms: Vec<BackboneResidueAtoms> = (0..full_len)
        .map(|i| {
            let ca = if (374..442).contains(&i) {
                let k = (i - 374) as f32;
                let a = k * 0.95;
                [a.cos() * 5.0, a.sin() * 5.0, k * 0.65]
            } else {
                [-100.0 - (i as f32) * 3.8, 0.0, 0.0]
            };
            BackboneResidueAtoms {
                n: [ca[0] - 1.1, ca[1] - 0.4, ca[2]],
                ca,
                c: [ca[0] + 1.1, ca[1] + 0.4, ca[2]],
                o: [ca[0] + 1.1, ca[1] + 1.5, ca[2]],
                cb: [ca[0], ca[1] - 1.5, ca[2] + 0.2],
            }
        })
        .collect();
    let mut plddt = vec![40u8; full_len];
    plddt[374..442].fill(92);
    let mut state0 = AnchoredTorsionFrame::from_cartesian(&full_res, &atoms, None)?;
    state0.quality_q = plddt;
    let states_3di = extract_3di_sequence(&atoms);

    let p3d_path = dir.join("pfam_test.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(P3dChainInput {
        accession: "sp|P87303|TFB2_SCHPO".to_owned(),
        secondary_accession: Some("P87303".to_owned()),
        description: "TFB2_SCHPO".to_owned(),
        tax_id: TaxId::new(284_812),
        span: CanonicalSpan0::from_raw(0, u16::try_from(full_len)?).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 85,
        col1_worst_quality_q: 40,
        residues: full_res,
        states_3di,
        state0_frame: state0,
        variants: Vec::new(),
        bound_cofactors: vec![CofactorCode::from_ascii_const(b"ZN")],
        cofactor_contact_positions: vec![375],
    })?;
    pw.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

fn build_lane_a_vault_pair(
    dir: &std::path::Path,
) -> anyhow::Result<(
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
)> {
    use pvault_core::types::{TopologyMode, VaultEntityKind};

    let mut var_seq_a: Vec<u8> = LANE_A_DOMAIN_SEQ.as_bytes().to_vec();
    let mut var_seq_b: Vec<u8> = LANE_A_DOMAIN_SEQ.as_bytes().to_vec();
    let mut var_seq_c: Vec<u8> = LANE_A_DOMAIN_SEQ.as_bytes().to_vec();
    let alt_aa_a = b"ACDEFGHIKLMNPQRSTVWY";
    let alt_aa_b = b"VWYACDEFGHIKLMNPQRST";
    let alt_aa_c = b"LMNPQRSTVWYACDEFGHIK";
    for idx in 12..var_seq_a.len() {
        var_seq_a[idx] = alt_aa_a[idx % alt_aa_a.len()];
        var_seq_b[idx] = alt_aa_b[idx % alt_aa_b.len()];
        var_seq_c[idx] = alt_aa_c[idx % alt_aa_c.len()];
    }
    let var_str_a = std::str::from_utf8(&var_seq_a)?;
    let var_str_b = std::str::from_utf8(&var_seq_b)?;
    let var_str_c = std::str::from_utf8(&var_seq_c)?;

    let sto_pf = format!(
        "# STOCKHOLM 1.0\n#=GF ID PF18307_TEST\n#=GF AC PF18307.1\n\
         tr|S2JR12|S2JR12_MUCC1/397-464 {var_str_a}\n\
         tr|A0A001|VAR1_TEST/1-68       {var_str_b}\n\
         tr|A0A002|VAR2_TEST/1-68       {var_str_c}\n\
         sp|P87303|TFB2_SCHPO/375-442   {LANE_A_DOMAIN_SEQ}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID PF13738_TEST\n#=GF AC PF13738.1\n\
         sp|Q8IWF2|FXRD2_HUMAN/34-101   {LANE_A_DOMAIN_SEQ}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID PF32047_TEST\n#=GF AC PF32047.1\n\
         sp|Q8IWF2|FXRD2_HUMAN/401-440  {LANE_A_DOM2_SEQ}\n//\n"
    );
    let sto_sp = format!(
        "# STOCKHOLM 1.0\n#=GF ID FXRD2\n#=GF AC SP00001\n\
         sp|Q8IWF2|FXRD2_HUMAN {LANE_A_DOMAIN_SEQ}{LANE_A_DOM2_SEQ}\n//\n"
    );
    let pf_path = dir.join("pfam_test.pvault");
    let sp_path = dir.join("sprot_test.pvault");
    let mut w_pf =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pf.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&pf_path)?;
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sp_path)?;

    let p3d = build_lane_a_domain_p3d(dir)?;
    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pf_path)?)?);
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sp_path)?)?);
    let svc_pf = VaultService::new(r_pf).with_structure_vault(Arc::clone(&p3d));
    let svc_sp = VaultService::new(r_sp).with_structure_vault(p3d);
    Ok((svc_sp, svc_pf))
}

#[test]
fn lane_a_domain_slice_spatial_conservation_offset_and_member_projection() -> anyhow::Result<()> {
    use crate::service::Geometry3dQuery;

    let tmp = tempfile::tempdir()?;
    let (_svc_sp, svc_pf) = build_lane_a_vault_pair(tmp.path())?;

    let insp = svc_pf.inspect_cluster(ClusterSelector::ByFamily("PF18307"), 5)?;
    let sc = insp
        .spatial_conservation
        .as_ref()
        .expect("PF18307 spatial_conservation");
    assert!(sc.quadrant_counts.buried_core + sc.quadrant_counts.surface_hotspot > 0);
    assert!(!sc.top_surface_hotspots.is_empty());
    for h in &sc.top_surface_hotspots {
        assert!((375..=442).contains(&h.residue_num.get()));
        let col1 = h.centroid_col_1based.expect("centroid_col_1based").get();
        assert_eq!(
            usize::from(h.residue_num.get() - 375 + 1),
            usize::from(col1)
        );
        assert_eq!(
            h.aa,
            Some(char::from(
                LANE_A_DOMAIN_SEQ.as_bytes()[usize::from(col1 - 1)]
            ))
        );
    }
    assert_eq!(
        insp.cofactor_contact_positions
            .iter()
            .map(|c| c.get())
            .collect::<Vec<_>>(),
        vec![2]
    );

    let p87303_sid = svc_pf
        .reader()
        .metadata()
        .lookup_accession("sp|P87303|TFB2_SCHPO/375-442")
        .expect("P87303 sid");
    let geo = svc_pf.measure_3d_geometry(&Geometry3dQuery::new(p87303_sid, Vec::new()))?;
    let geo_sc = geo.spatial_conservation.as_ref().expect("geo spatial");
    // P1 #11a: measure_3d_geometry passes col_entropies: None so zero evolutionary hotspots leak.
    assert!(geo_sc.top_surface_hotspots.is_empty());
    assert!(geo_sc.morans_i_8a.is_none());
    let wire = crate::service::Measure3dGeometryReportWireDto::from_geometry_report(&geo);
    assert!(wire.surface_geometry.is_some());
    assert_eq!(wire.accession, geo.accession);
    Ok(())
}

#[test]
fn test_lane_e_lookup_sp_curated_only_resolution_2dp_domain_arch_and_histogram()
-> anyhow::Result<()> {
    use crate::dsl::label_length_bucket_histogram;
    use crate::reader::LookupQuery;
    use crate::service::{
        FederatedDedupMode, LookupBiophysicsWire, LookupEnrichment,
        federated_resolve_domain_architecture, round_resolution_angstroms_2dp,
    };
    use pvault_core::biophysics::SignalPeptideProvenance;

    // 1. LookupBiophysicsWire emits has_signal_peptide + signal_peptide_provenance for both Curated and Predicted.
    let tmp = tempfile::tempdir()?;
    let (svc_sp, svc_pf) = build_lane_a_vault_pair(tmp.path())?;
    let mut curated_rec = svc_sp.lookup(
        LookupQuery::ExactAccession("Q8IWF2"),
        LookupEnrichment::ExactBiophysics,
    )?[0]
        .clone();
    curated_rec.biophysics.has_signal_peptide = false;
    curated_rec.biophysics.signal_peptide_provenance = Some(SignalPeptideProvenance::Curated);
    assert!(LookupBiophysicsWire::is_curated(&curated_rec.biophysics));
    assert!(LookupBiophysicsWire::has_signal_peptide_provenance(
        &curated_rec.biophysics
    ));

    let mut uncurated_rec = curated_rec.clone();
    uncurated_rec.biophysics.has_signal_peptide = true;
    uncurated_rec.biophysics.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
    assert!(!LookupBiophysicsWire::is_curated(&uncurated_rec.biophysics));
    assert!(LookupBiophysicsWire::has_signal_peptide_provenance(
        &uncurated_rec.biophysics
    ));

    let mut unannotated_rec = curated_rec.clone();
    unannotated_rec.biophysics.signal_peptide_provenance = None;
    assert!(!LookupBiophysicsWire::has_signal_peptide_provenance(
        &unannotated_rec.biophysics
    ));

    // 2. P1 #11b: Exact 2-decimal resolution rounding (no f32 1.8299999 / 2.8999999 noise).
    for (hundredths, expected) in [(183_u16, 1.83_f64), (290_u16, 2.9_f64), (200_u16, 2.0_f64)] {
        let raw_mul = f32::from(hundredths) * 0.01_f32;
        let rounded = round_resolution_angstroms_2dp(raw_mul);
        assert_eq!(rounded.to_bits(), expected.to_bits());
    }
    assert_eq!(
        round_resolution_angstroms_2dp(f32::NAN).to_bits(),
        0.0_f64.to_bits()
    );

    // 3. P1 #11d: federated_resolve_domain_architecture excludes full-length sprot rows.
    let mixed = vec![
        ("sprot".to_owned(), svc_sp.clone()),
        ("pfam".to_owned(), svc_pf),
    ];
    let arch = federated_resolve_domain_architecture(
        &mixed,
        "Q8IWF2",
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    assert_eq!(arch.bricks.len(), 2);
    assert!(
        arch.bricks
            .iter()
            .all(|b| b.vault.as_deref() == Some("pfam"))
    );

    let full_only = vec![("sprot".to_owned(), svc_sp)];
    let empty_arch = federated_resolve_domain_architecture(
        &full_only,
        "Q8IWF2",
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    assert!(empty_arch.bricks.is_empty());

    // 4. P2 #14: Labeled length bucket histogram covers all 5 canonical LengthBucket strata.
    let labeled = label_length_bucket_histogram(&[1, 2, 3, 4, 5]);
    assert_eq!(labeled[0].label, "<100");
    assert_eq!(labeled[0].min_len, 0);
    assert_eq!(labeled[0].max_len, Some(99));
    assert_eq!(labeled[0].count, 1);
    assert_eq!(labeled[4].label, ">=1000");
    assert_eq!(labeled[4].min_len, 1000);
    assert_eq!(labeled[4].max_len, None);
    assert_eq!(labeled[4].count, 5);
    Ok(())
}

#[test]
fn lane_a_exact_lookup_domain_omission_and_arch_hint() -> anyhow::Result<()> {
    use crate::reader::LookupQuery;
    use crate::service::{
        FederatedDedupMode, LookupEnrichment, federated_exact_fallback_domain_omission,
        federated_lookup,
    };
    use pvault_core::types::TopologyMode;

    let tmp = tempfile::tempdir()?;
    let (svc_sp, svc_pf) = build_lane_a_vault_pair(tmp.path())?;

    let single_recs = svc_pf.lookup(
        LookupQuery::ExactAccession("Q8IWF2"),
        LookupEnrichment::FastSoa,
    )?;
    assert_eq!(single_recs.len(), 1);
    let single_om = svc_pf
        .exact_fallback_domain_omission("Q8IWF2", "pfam_test", false, &single_recs)
        .expect("must detect 1 omitted domain on pfam_test");
    assert_eq!(single_om.additional_domains_omitted, 1);
    assert_eq!(single_om.total_domains, 2);
    assert!(
        single_om
            .format_hint("Q8IWF2", false)
            .contains("domain_architecture")
    );

    let ranged_recs = svc_pf.lookup(
        LookupQuery::ExactAccession("sp|Q8IWF2|FXRD2_HUMAN/34-101"),
        LookupEnrichment::FastSoa,
    )?;
    assert!(
        svc_pf
            .exact_fallback_domain_omission(
                "sp|Q8IWF2|FXRD2_HUMAN/34-101",
                "pfam_test",
                false,
                &ranged_recs,
            )
            .is_none()
    );

    let fed_targets = vec![("sprot_test", svc_sp), ("pfam_test", svc_pf)];
    let fed_recs = federated_lookup(
        &fed_targets,
        LookupQuery::ExactAccession("Q8IWF2"),
        FederatedDedupMode::DeduplicateByAccessionAndLength,
        LookupEnrichment::FastSoa,
    )?;
    assert_eq!(fed_recs.len(), 2);
    let fed_om = federated_exact_fallback_domain_omission(&fed_targets, "Q8IWF2", &fed_recs)
        .expect("federated lookup must preserve pfam_test omission");
    assert_eq!(fed_om.additional_domains_omitted, 1);
    assert_eq!(fed_om.affected_vaults, vec!["pfam_test".to_owned()]);

    let no_fam_sto = "# STOCKHOLM 1.0\nsp|P00001|TEST_HUMAN ACDEFGHIKLMNPQRSTVWY\n//\n";
    let no_fam_path = tmp.path().join("no_fam.pvault");
    let mut w_nf = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(no_fam_sto.as_bytes()), |c| w_nf.add_cluster(c))?;
    w_nf.finish(&no_fam_path)?;
    let svc_nf = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &no_fam_path,
    )?)?));
    let arch_err = svc_nf
        .evaluate_filter_expr(&crate::dsl::FilterExpr::parse("arch = 'PF1~PF2'")?)
        .expect_err("arch without .pdom/family must fail closed");
    assert!(
        arch_err
            .to_string()
            .contains("(use FROM pfam_a WHERE arch = 'PF1~PF2')"),
        "arch error must include pfam_a hint: {arch_err}"
    );
    Ok(())
}

struct W2aHelixFixture {
    res: Vec<pvault_core::types::Residue>,
    atoms_a: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    atoms_b: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    states_3di_a: Vec<pvault_core::types::State3Di>,
    states_3di_b: Vec<pvault_core::types::State3Di>,
    frame_a_exp: pvault_3d::nerf::AnchoredTorsionFrame,
    frame_b_exp: pvault_3d::nerf::AnchoredTorsionFrame,
    span: pvault_core::types::CanonicalSpan0,
}

fn make_w2a_helix_fixture_data() -> anyhow::Result<W2aHelixFixture> {
    use pvault_core::types::{CanonicalSpan0, Residue};

    let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let res: Vec<Residue> = seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let deg = core::f32::consts::PI / 180.0;
    let angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); res.len()];
    let atoms_a = pvault_3d::nerf::synthesize_ideal_backbone(&res, &angles);
    let mut atoms_b = atoms_a.clone();
    for a in &mut atoms_b {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += 8.0;
        }
    }
    let states_3di_a = pvault_3d::state3di::extract_3di_sequence(&atoms_a);
    let states_3di_b = pvault_3d::state3di::extract_3di_sequence(&atoms_b);
    let mut frame_a_exp =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&res, &atoms_a, None)?;
    frame_a_exp.quality_q = vec![37u8; res.len()]; // B = 18.5
    let mut frame_b_exp =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&res, &atoms_b, None)?;
    frame_b_exp.quality_q = vec![44u8; res.len()]; // B = 22.0
    let span = CanonicalSpan0::from_raw(0, u16::try_from(res.len()).expect("len")).expect("span");
    Ok(W2aHelixFixture {
        res,
        atoms_a,
        atoms_b,
        states_3di_a,
        states_3di_b,
        frame_a_exp,
        frame_b_exp,
        span,
    })
}

#[test]
fn test_w2a_cross_chain_site_context_experimental_p3d() -> anyhow::Result<()> {
    use pvault_core::types::{ExperimentalResolution, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let tmp = tempfile::tempdir()?;
    let fx = make_w2a_helix_fixture_data()?;

    let p3d_path = tmp.path().join("w2a_cross_exp.p3d");
    let mut w_p3d = StructureVaultWriter::new();
    for (acc, desc, q, states, frame) in [
        (
            "7W2A_A",
            "Exp chain A",
            37u8,
            fx.states_3di_a,
            fx.frame_a_exp,
        ),
        (
            "7W2A_B",
            "Exp chain B",
            44u8,
            fx.states_3di_b,
            fx.frame_b_exp,
        ),
    ] {
        w_p3d.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: desc.to_owned(),
            tax_id: TaxId::new(9606),
            residues: fx.res.clone(),
            span: fx.span,
            resolution: ExperimentalResolution::from_angstroms(1.80),
            source: StructureSource::WwPdb,
            col0_quality_q: q,
            col1_worst_quality_q: q,
            states_3di: states,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    w_p3d.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let pair = ResidueContactQuery::new(
        pvault_core::types::CanonicalPos1::new(10).expect("pos 10"),
        pvault_core::types::CanonicalPos1::new(12).expect("pos 12"),
    );
    let partner = PartnerGeometrySpec::parse(Some("B"), None)?;
    let exp_rep = crate::service::measure_p3d_chain_geometry_with_options(
        &p3d,
        "7W2A_A",
        &[pair],
        None,
        partner.as_ref(),
    )?;
    assert_eq!(exp_rep.pair_distances.len(), 1);
    assert!(
        exp_rep.pair_distances[0]
            .r1_site
            .as_deref()
            .is_some_and(|s| s.contains(",H,B=18.5"))
    );
    assert!(
        exp_rep.pair_distances[0]
            .r2_site
            .as_deref()
            .is_some_and(|s| s.contains(",H,B=22.0"))
    );
    Ok(())
}

#[test]
fn test_w2a_cross_chain_site_context_predicted_staged() -> anyhow::Result<()> {
    use core::fmt::Write as _;

    let fx = make_w2a_helix_fixture_data()?;
    let pair = ResidueContactQuery::new(
        pvault_core::types::CanonicalPos1::new(10).expect("pos 10"),
        pvault_core::types::CanonicalPos1::new(12).expect("pos 12"),
    );
    let partner = PartnerGeometrySpec::parse(Some("B"), None)?;

    let mut pdb_pred = String::from("TITLE     ALPHAFOLD MULTIMER PREDICTED COMPLEX\n");
    let mut atom_serial = 1u32;
    for (chain_id, chain_atoms, plddt_val) in
        [('A', &fx.atoms_a, 94.0f32), ('B', &fx.atoms_b, 88.0f32)]
    {
        for (idx, a) in chain_atoms.iter().enumerate() {
            let res_seq = idx + 1;
            for (aname, pt) in [(" N  ", a.n), (" CA ", a.ca), (" C  ", a.c), (" O  ", a.o)] {
                let elem = aname.trim().chars().next().unwrap_or('C');
                let _ = writeln!(
                    pdb_pred,
                    "ATOM  {atom_serial:5} {aname} ALA {chain_id}{res_seq:4}    {:8.3}{:8.3}{:8.3}  1.00{plddt_val:6.2}           {elem}",
                    pt[0], pt[1], pt[2]
                );
                atom_serial += 1;
            }
        }
        pdb_pred.push_str("TER\n");
    }
    pdb_pred.push_str("END\n");
    let parsed_pred =
        pvault_3d::pdb_ingest::parse_inline_structure_chains(&pdb_pred, Some("af_multimer.pdb"))?;
    let bundle = crate::service::StagedStructureBundle::from_parsed_inline(&parsed_pred);
    let chain_a = bundle.select_chain(Some("A"))?;
    let pred_rep = crate::service::measure_staged_chain_geometry_with_partner(
        Some("@s_0123456789abcdef"),
        &bundle,
        chain_a,
        &[pair],
        None,
        partner.as_ref(),
    )?;
    assert_eq!(pred_rep.pair_distances.len(), 1);
    assert!(
        pred_rep.pair_distances[0]
            .r1_site
            .as_deref()
            .is_some_and(|s| s.contains(",H,pLDDT=94"))
    );
    assert!(
        pred_rep.pair_distances[0]
            .r2_site
            .as_deref()
            .is_some_and(|s| s.contains(",H,pLDDT=88"))
    );
    Ok(())
}

#[test]
fn test_w2a_gapped_cluster_column_3d_rebasing() -> anyhow::Result<()> {
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PolymerGapRun, Residue, StructureSource, TaxId,
        TopologyMode,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let tmp = tempfile::tempdir()?;
    // 45-aa canonical sequence with a 5-aa unmodeled loop (GGGGG) at canonical positions 11..=15.
    let seg_n = "MKTAYIAKQR";
    let seg_c = "QISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let modeled_seq = format!("{seg_n}{seg_c}"); // 40 modeled atoms
    let full_seq = format!("{seg_n}GGGGG{seg_c}"); // 45 canonical residues
    let full_seq_m1 = format!("{seg_n}GGGGGQISFVKSHFSRQLEERLGLIEVQAPILSRK");
    let modeled_res: Vec<Residue> = modeled_seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let deg = core::f32::consts::PI / 180.0;
    let angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); modeled_res.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&modeled_res, &angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let mut gapped_frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian_with_gaps(
        &modeled_res,
        &atoms,
        None,
        &[PolymerGapRun {
            atom_idx: 10,
            missing_residues: 5,
        }],
    )?;
    gapped_frame.quality_q = vec![37u8; modeled_res.len()];
    let span = CanonicalSpan0::from_raw(0, 40).expect("span");
    let p3d_gap_path = tmp.path().join("w2a_gapped.p3d");
    let mut w_gap = StructureVaultWriter::new();
    w_gap.add_chain(P3dChainInput {
        accession: "GAP_REP".to_owned(),
        secondary_accession: None,
        description: "Gapped representative".to_owned(),
        tax_id: TaxId::new(9606),
        residues: modeled_res,
        span,
        resolution: ExperimentalResolution::from_angstroms(2.0),
        source: StructureSource::WwPdb,
        col0_quality_q: 37,
        col1_worst_quality_q: 37,
        states_3di,
        state0_frame: gapped_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    w_gap.finish(&p3d_gap_path)?;
    let p3d_gap = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_gap_path,
    )?)?);

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GapFam\n#=GF AC PF88200.1\nGAP_REP {full_seq}\nGAP_M1  {full_seq_m1}\n//\n"
    );
    let vp = tmp.path().join("w2a_gapped.pvault");
    let mut wv = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| wv.add_cluster(c))?;
    wv.finish(&vp)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);
    let svc = VaultService::new(reader).with_structure_vault(p3d_gap);
    let inspected =
        svc.inspect_cluster_filtered_with_columns(ClusterSelector::ById(ClusterId::ZERO), 5, None)?;
    assert!(inspected.has_3d_mapping);
    assert_eq!(inspected.columns.len(), full_seq.len());
    // Before gap (atom 9 -> col 10): res_3d == 10; cols 11..=15 unmodeled (None);
    // after gap of +5 at atom 10 (atom 10 -> col 16): res_3d == 16.
    assert_eq!(
        inspected.columns[9]
            .context_3d
            .map(|c| c.residue_1based.get()),
        Some(10)
    );
    for col in &inspected.columns[10..15] {
        assert!(
            col.context_3d.is_none(),
            "unmodeled loop col {} must have no 3D context",
            col.col_1based.get()
        );
    }
    assert_eq!(
        inspected.columns[15]
            .context_3d
            .map(|c| c.residue_1based.get()),
        Some(16)
    );
    // Parity check against top_surface_hotspots[*].residue_num when any hotspots are present.
    if let Some(ref sc) = inspected.dto.spatial_conservation {
        for hs in &sc.top_surface_hotspots {
            if let Some(col1) = hs.centroid_col_1based {
                let row = &inspected.columns[usize::from(col1.get() - 1)];
                assert_eq!(
                    row.context_3d.map(|c| c.residue_1based),
                    Some(hs.residue_num)
                );
            }
        }
    }
    Ok(())
}
