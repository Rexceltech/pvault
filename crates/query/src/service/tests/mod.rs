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
fn test_length_window_and_conformation_filter_adts() {
    assert!(LengthWindow::from_optional_bounds(Some(50), Some(20)).is_err());
    let win = LengthWindow::from_optional_bounds(Some(10), Some(40))
        .unwrap()
        .unwrap();
    assert!(win.contains(10));
    assert!(win.contains(40));
    assert!(!win.contains(9));
    assert!(!win.contains(41));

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
    assert_eq!(inspect.family_name.as_deref(), Some("UniRef100_P99901"));

    let filter_rep = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(
        Some("family = 'UniRef100_P99901'"),
    )?)?;
    assert_eq!(filter_rep.summary.matched_seq_count, 2);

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
