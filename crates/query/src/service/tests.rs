//! Unit and integration tests for `VaultService` (`pvault_query::service::tests`).

use super::*;
use crate::backend::LocalMmapStorage;
use crate::metadata::FamilyMappingMode;
use crate::p3d::EnsembleResolutionSource;
use crate::reader::LookupQuery;
use crate::stockholm::parse_stockholm_stream;
use crate::writer::VaultWriter;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{MemberPos, Percentage, Residue, TopologyMode};
use std::f32::consts::PI;
use std::io::Cursor;

fn build_test_ensemble(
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
    let geo_q = Geometry3dQuery::new(SeqId::new(0).unwrap(), pairs, DEFAULT_HINGE_AMPLITUDE_RAD);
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
    let lookup_recs = service.lookup(LookupQuery::ExactAccession("P99901/1-20"))?;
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
            hit0.query_start,
            hit0.query_end,
            hit0.centroid_start,
            hit0.centroid_end,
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
    use crate::p3d::{P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter};
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, P3dChainId, ResidueSpan, StructureSource};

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
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(seq0_residues.len())?).unwrap(),
    );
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
        source: StructureSource::Experimental,
        mean_plddt: 95,
        states_3di,
        state0_frame: ens0.state0.clone(),
        variants: vec![P3dVariantInput {
            delta: ens0.variant_deltas[0].clone(),
            condition_dict_id: 7,
            source: StructureSource::Experimental,
            mean_plddt: 94,
        }],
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
        .resolve_and_load_matching_chain(crate::p3d::ChainLookupQuery {
            seq_hash: SeqHash64::compute(domain_slice),
            accession: Some("TEST1_HUMAN/3-14"),
            target_residues: domain_slice,
        })?
        .expect("Expected domain slice TEST1_HUMAN/3-14 to resolve from full-length .p3d chain");
    assert_eq!(domain_resolved.residues, domain_slice);
    assert_eq!(domain_resolved.ensemble.state0.len(), domain_slice.len());
    assert_eq!(domain_resolved.states_3di.len(), domain_slice.len());

    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);
    let resolved_ens =
        service.resolve_sequence_ensemble_3d(seq0, &seq0_residues, DEFAULT_HINGE_AMPLITUDE_RAD)?;
    assert_eq!(
        resolved_ens.source,
        EnsembleResolutionSource::LinkedStructureVault { chain_id: cid }
    );
    assert!(resolved_ens.states_3di.is_some());

    let filter_with_3d = service.filter_metadata_with_summary(
        &MetadataFilterSpec::parse_where(
            Some("has_3d = true AND plddt >= 90 AND resolution <= 2.0 AND source = 'pdb' AND conformations >= 2"),
        )?,
    )?;
    assert_eq!(filter_with_3d.summary.matched_seq_count, 1);
    assert!(filter_with_3d.bitmap.contains(0));

    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:5,2:12")?;
    let geo_q = Geometry3dQuery::new(seq0, pairs, DEFAULT_HINGE_AMPLITUDE_RAD);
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
        crate::reader::AsrSubstitutionModel::Blosum62Empirical,
    )?;
    assert_eq!(asr.ancestral_fasta_sequence.len(), 20);

    let doms = service.resolve_domain_architecture("P99901")?;
    assert_eq!(doms.bricks.len(), 1);
    assert_eq!(doms.bricks[0].accession, "P99901/1-20");

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 4-tier DSL, biophysics, and pagination verification suite"
)]
fn test_rm42_boolean_algebra_in_query_service() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00100.1\n",
        "#=GS A1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3/1-20 DE Tax=Mus musculus TaxID=10090\n",
        "A1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "A2/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "A3/1-20 ACDEFGHIKLMNPQRSTVWF\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00200.1\n",
        "#=GS B1/1-20 DE Tax=Danio rerio TaxID=7955\n",
        "#=GS B2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "B1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "B2/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("rm42_service.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    // 1. Expand single member (seq 1 in cluster 0) to full cluster 0 (seqs 0, 1, 2)
    let mut seed_a2 = RoaringBitmap::new();
    seed_a2.insert(1);
    let expanded = service.expand_bitmap_to_clusters(&seed_a2);
    assert_eq!(expanded.iter().collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(
        service
            .reader()
            .clusters_for_bitmap(&expanded)
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );

    // 2. Pure complement: NOT bitmap starts from full vault (0..5)
    let mut excl_bm = RoaringBitmap::new();
    excl_bm.insert(0);
    excl_bm.insert(3);
    let rep_not = service.filter_metadata_with_summary(&MetadataFilterSpec::new(
        FilterExpr::Bitmap(excl_bm).negated(),
    ))?;
    assert_eq!(rep_not.bitmap.iter().collect::<Vec<_>>(), vec![1, 2, 4]);
    assert_eq!(rep_not.summary.matched_seq_count, 3);

    // 3. Cluster-level exclusion (`NOT clusters_of(...)`) + `OR` (with out-of-bounds ID clamped)
    let mut union_with_oob = RoaringBitmap::new();
    union_with_oob.insert(0);
    union_with_oob.insert(999);
    let expr_cluster_not_plus_union =
        FilterExpr::ClustersOf(Box::new(FilterExpr::Bitmap(seed_a2.clone())))
            .negated()
            .or(FilterExpr::Bitmap(union_with_oob.clone()));
    let rep_cluster_not_plus_union = service
        .filter_metadata_with_summary(&MetadataFilterSpec::new(expr_cluster_not_plus_union))?;
    // Cluster 0 (0, 1, 2) excluded leaving (3, 4), then unioned with (0, 999) clamped to 0..5 -> (0, 3, 4)
    assert_eq!(
        rep_cluster_not_plus_union.bitmap.iter().collect::<Vec<_>>(),
        vec![0, 3, 4]
    );
    assert_eq!(rep_cluster_not_plus_union.summary.matched_seq_count, 3);

    // 4. Pure bitmap clamped to `0..num_seqs`
    let rep_pure_union = service.filter_metadata_with_summary(&MetadataFilterSpec::new(
        FilterExpr::Bitmap(union_with_oob),
    ))?;
    assert_eq!(rep_pure_union.bitmap.iter().collect::<Vec<_>>(), vec![0]);

    // 5. Pre-search pruning in `search_prosite_with_bitmap` and `search_homologs_with_bitmap`:
    // Excluding cluster 0 via `NOT clusters_of(@h_seed)` prevents cluster 0 from being matched or aligned!
    let limit = core::num::NonZeroU32::new(10).unwrap();
    let parsed_where =
        FilterExpr::parse("NOT clusters_of(@h_seed)")?.resolve_handles(&mut |h| {
            assert_eq!(h, "h_seed");
            Ok(seed_a2.clone())
        })?;
    let prosite_pruned = service.search_prosite_with_bitmap(
        "A-C-D-E",
        &MetadataFilterSpec::new(parsed_where.clone()),
        limit,
    )?;
    assert_eq!(
        prosite_pruned.matched_bitmap.iter().collect::<Vec<_>>(),
        vec![3, 4]
    );

    let homolog_pruned = service.search_homologs_with_bitmap(
        "ACDEFGHIKLMNPQRSTVWY",
        Percentage::new(80).unwrap(),
        &MetadataFilterSpec::new(parsed_where),
        limit,
    )?;
    assert_eq!(homolog_pruned.dto.matched_cluster_count, 1);
    assert_eq!(homolog_pruned.dto.clusters[0].cluster_id, 1);
    assert_eq!(
        homolog_pruned.matched_bitmap.iter().collect::<Vec<_>>(),
        vec![3, 4]
    );

    // 6. Test 4-tier WHERE evaluation + pagination (`offset` & `limit`)
    let bio_spec = MetadataFilterSpec::parse_where(Some(
        "cluster_size >= 2 AND conserved_pct >= 50.0 AND cys = 1 AND gravy < 0.0",
    ))?
    .with_page(FilterPageRequest::new_interactive(1, Some(2)));
    let bio_rep = service.filter_metadata_with_summary(&bio_spec)?;
    assert_eq!(bio_rep.summary.matched_seq_count, 5);
    assert_eq!(bio_rep.summary.offset, 1);
    assert_eq!(bio_rep.summary.limit, 2);
    assert!(bio_rep.summary.has_more);
    assert_eq!(bio_rep.summary.records.len(), 2);
    assert_eq!(bio_rep.summary.records[0].seq_id, 1);
    assert_eq!(bio_rep.summary.records[1].seq_id, 2);
    assert_eq!(bio_rep.summary.records[0].biophysics.cys_count, 1);

    // 7. Verify INV-FUSION-SEMANTIC-EQUIVALENCE: fused multi-predicate AND produces bit-identical
    // bitmaps to unfused pairwise intersections.
    let single_preds = [
        "len IN 15..25",
        "cluster_size >= 2",
        "centroid_len >= 18",
        "conserved_pct >= 50.0",
        "pct_id >= 80",
        "cov >= 80",
        "cys = 1",
        "pi BETWEEN 4.0 AND 10.0",
        "gravy < 0.0",
    ];
    let combined_where = single_preds.join(" AND ");
    let fused_bm = service.evaluate_filter_expr(&FilterExpr::parse(&combined_where)?)?;
    let mut unfused_bm: Option<RoaringBitmap> = None;
    for p_str in single_preds {
        let single_bm = service.evaluate_filter_expr(&FilterExpr::parse(p_str)?)?;
        unfused_bm = Some(match unfused_bm {
            Some(acc) => acc & single_bm,
            None => single_bm,
        });
    }
    assert_eq!(fused_bm, unfused_bm.unwrap());

    // 8. Verify INV-GALLOP-CLUSTER-CURSOR on sparse, single-cluster, and multi-cluster bitmaps
    let mut sparse_bm = RoaringBitmap::new();
    sparse_bm.insert(1);
    sparse_bm.insert(4);
    assert_eq!(service.reader().count_clusters_for_bitmap(&sparse_bm), 2);
    assert_eq!(
        service
            .reader()
            .clusters_for_bitmap(&sparse_bm)
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        service
            .reader()
            .expand_bitmap_to_clusters(&sparse_bm)
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end verification of 1D PROSITE motifs, 3Di structural motifs, MW/Aliphatic Index, and multi-state hinge predicates"
)]
fn test_dsl_motifs_biophysics_and_hinge_predicates() -> anyhow::Result<()> {
    use crate::p3d::{P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter};
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, ResidueSpan, StructureSource};

    // FamA: A1/A2/A3 have N-x-[ST] glycosylation site ("NQST" -> N-Q-S at pos 12..14) and A3 has C-terminal F.
    // FamB: B1/B2 replace N-Q-S-T with A-Q-R-A (de-glycosylated) and have higher Aliphatic Index (extra A/V/L).
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00100.1\n",
        "#=GS A1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3/1-20 DE Tax=Mus musculus TaxID=10090\n",
        "A1/1-20 ACDEFGHIKLMNQSTPVVWY\n",
        "A2/1-20 ACDEFGHIKLMNQSTPVVWY\n",
        "A3/1-20 ACDEFGHIKLMNQSTPVVWF\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00200.1\n",
        "#=GS B1/1-20 DE Tax=Danio rerio TaxID=7955\n",
        "#=GS B2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "B1/1-20 ACDEFGHIKLMAQRAPVVLL\n",
        "B2/1-20 AADEFGHIKLMAQRAPVVLL\n",
        "//\n"
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("motifs_test.pvault");
    let p3d_path = tmp.path().join("motifs_test.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let seq0_res = pvault_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let seq3_res = pvault_reader.decode_sequence(SeqId::new(3).unwrap())?;

    // Chain 0 (A1/1-20, seq 0): 2 conformations with 0.35 rad hinge perturbation
    let ens0 = build_test_ensemble(&seq0_res, 0.35)?;
    let states0_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_res)?);
    let span20 = ResidueSpan::new(MemberPos(0), NonZeroU16::new(20).unwrap());

    // Chain 1 (B1/1-20, seq 3): 1 conformation only (single-state static structure)
    let ens3 = build_test_ensemble(&seq3_res, 0.0)?;
    let mut states3_3di = vec![pvault_core::types::State3Di::S0; 20];
    states3_3di[0] = pvault_core::types::State3Di::S2; // 'C'
    states3_3di[1] = pvault_core::types::State3Di::S3; // 'D'
    states3_3di[2] = pvault_core::types::State3Di::S4; // 'E'

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "A1/1-20".to_owned(),
        secondary_accession: None,
        description: "Multi-state chain A1".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_res.clone(),
        span: span20,
        resolution: Some(ExperimentalResolution::from_hundredths(180).unwrap()),
        source: StructureSource::Experimental,
        mean_plddt: 92,
        states_3di: states0_3di,
        state0_frame: ens0.state0,
        variants: vec![P3dVariantInput {
            delta: ens0.variant_deltas[0].clone(),
            condition_dict_id: 1,
            source: StructureSource::Experimental,
            mean_plddt: 90,
        }],
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "B1/1-20".to_owned(),
        secondary_accession: None,
        description: "Single-state chain B1".to_owned(),
        tax_id: TaxId::new(7955),
        residues: seq3_res.clone(),
        span: span20,
        resolution: None,
        source: StructureSource::Af3OrBoltz2,
        mean_plddt: 88,
        states_3di: states3_3di,
        state0_frame: ens3.state0,
        variants: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);

    // 1. 1D PROSITE motif: `motif != "N-x-[ST]"` selects only FamB (seqs 3, 4)
    let deglyco = service.evaluate_filter_expr(&FilterExpr::parse("motif != 'N-x-[ST]'")?)?;
    assert_eq!(deglyco.iter().collect::<Vec<_>>(), vec![3, 4]);

    let anchored = service.evaluate_filter_expr(&FilterExpr::parse(
        "motif = 'A-C-D-E-F-G-H-I' AND motif != 'N-x-[ST]'",
    )?)?;
    assert_eq!(anchored.iter().collect::<Vec<_>>(), vec![3]);

    // Verify `cys = 0` + `motif` on non-centroid member B2 (seq 4 has cys=0, while centroid B1 has cys=1)
    // and verify `only_centroids` Syncmer-anchored motif evaluation (`INV-NO-SILENT-CENTROID-FALLBACK`).
    let cys_zero_bm = service.evaluate_filter_expr(&FilterExpr::parse("cys = 0")?)?;
    assert_eq!(cys_zero_bm.iter().collect::<Vec<_>>(), vec![4]);
    let fused_cys_zero_deglyco =
        service.evaluate_filter_expr(&FilterExpr::parse("cys = 0 AND motif != 'N-x-[ST]'")?)?;
    assert_eq!(fused_cys_zero_deglyco, &cys_zero_bm & &deglyco);
    assert_eq!(fused_cys_zero_deglyco.iter().collect::<Vec<_>>(), vec![4]);

    let centroid_anchored = service.evaluate_filter_expr(&FilterExpr::parse(
        "is_centroid = true AND motif = 'A-C-D-E-F-G-H-I-K-L-M-A-Q-R-A-P-V-V-L-L' AND motif != 'N-x-[ST]'",
    )?)?;
    assert_eq!(centroid_anchored.iter().collect::<Vec<_>>(), vec![3]);
    let fused_len_biophys_motif = service.evaluate_filter_expr(&FilterExpr::parse(
        "motif != 'N-x-[ST]' AND cys = 0 AND gravy < 2.0 AND len = 18..22",
    )?)?;
    assert_eq!(fused_len_biophys_motif.iter().collect::<Vec<_>>(), vec![4]);

    // 2. Exact member C-terminal residue (`V-W-F` only in seq 2, `P-V-V-W-Y` in seqs 0, 1 pushes min_pro=1, min_trp_tyr=2)
    let exact_vwf = service.evaluate_filter_expr(&FilterExpr::parse("motif = 'V-W-F'")?)?;
    assert_eq!(exact_vwf.iter().collect::<Vec<_>>(), vec![2]);
    let exact_pvvwy =
        service.evaluate_filter_expr(&FilterExpr::parse("motif = 'C-x(13)-P-V-V-W-Y'")?)?;
    assert_eq!(exact_pvvwy.iter().collect::<Vec<_>>(), vec![0, 1]);

    // 3. MW and Aliphatic Index in WHERE and BiophysicsSummaryDto
    let b_ai = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(
        "aliphatic_index >= 80.0 AND mw = 1500..3000",
    ))?)?;
    assert_eq!(b_ai.bitmap.iter().collect::<Vec<_>>(), vec![3, 4]);
    assert!(b_ai.summary.records[0].biophysics.mw_da > 2000.0);
    assert!(b_ai.summary.records[0].biophysics.aliphatic_index >= 80.0);

    // 4. 3Di structural motif (`3di = "C-D-E"` matches chain 1 -> seq 3 by accession)
    let m3di = service.evaluate_filter_expr(&FilterExpr::parse("3di = 'C-D-E'")?)?;
    assert_eq!(m3di.iter().collect::<Vec<_>>(), vec![3]);

    // 5. Multi-state hinge predicates (`hinge_residues` & `hinge_rmsd`):
    // Chain 0 (seq 0 & seq 1 via SeqHash64) has 2 conformations with active hinge residues > 0 and RMSD > 0.
    // Chain 1 (seq 3) has only 1 conformation -> hinge_residues == 0 and hinge_rmsd == 0.0.
    let hinge_active = service.evaluate_filter_expr(&FilterExpr::parse(
        "hinge_residues >= 1 AND hinge_rmsd > 0.05",
    )?)?;
    assert_eq!(hinge_active.iter().collect::<Vec<_>>(), vec![0, 1]);

    let hinge_zero = service.evaluate_filter_expr(&FilterExpr::parse(
        "has_3d = true AND hinge_residues = 0 AND hinge_rmsd = 0.0",
    )?)?;
    assert_eq!(hinge_zero.iter().collect::<Vec<_>>(), vec![3]);

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies J2 UniRef100_* monotonic cursor join and J3 cached-join cost model + multi-chain equivalence across >256 .p3d chains"
)]
fn test_j2_j3_large_p3d_cached_join_and_cost_model_equivalence() -> anyhow::Result<()> {
    use crate::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, ResidueSpan, StructureSource};
    use std::fmt::Write as _;

    // Build a Stockholm vault with 300 sequences mixing UniRef100_P* and bare P*_HUMAN entries
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID LargeJoinFam\n#=GF AC PF09999.1\n");
    for i in 0..300u32 {
        let name = if i % 2 == 0 {
            format!("UniRef100_P{i:05}")
        } else {
            format!("P{i:05}_HUMAN/1-20")
        };
        let _ = writeln!(sto, "#=GS {name} DE Tax=Homo sapiens TaxID=9606");
    }
    for i in 0..300u32 {
        let name = if i % 2 == 0 {
            format!("UniRef100_P{i:05}")
        } else {
            format!("P{i:05}_HUMAN/1-20")
        };
        let _ = writeln!(sto, "{name} ACDEFGHIKLMNPQRSTVWY");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("j2_j3_seqs.pvault");
    let p3d_path = tmp.path().join("j2_j3_structures.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let seq0_residues = pvault_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let ens0 = build_test_ensemble(&seq0_residues, 0.20)?;
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(seq0_residues.len())?).unwrap(),
    );
    let states_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_residues)?);

    // Build >256 .p3d chains (270 chains) so `is_large_proteome_p3d` (>256) activates `P3dJoinIndex`.
    // Include a multi-chain sequence (P00001_HUMAN linked via secondary accession to both chain 1 and chain 269)
    // where chain 1 has plddt=95, res=3.0A and chain 269 has plddt=70, res=1.5A.
    let mut p3d_writer = StructureVaultWriter::new();
    for i in 0..269u32 {
        let is_high_plddt = i % 3 != 0;
        let res_hundredths = if i == 1 { 300 } else { 180 };
        p3d_writer.add_chain(P3dChainInput {
            accession: format!("P{i:05}"),
            secondary_accession: Some(format!("P{i:05}_HUMAN")),
            description: format!("Chain {i}"),
            tax_id: TaxId::new(9606),
            residues: seq0_residues.clone(),
            span,
            resolution: ExperimentalResolution::from_hundredths(res_hundredths),
            source: if i % 4 == 0 {
                StructureSource::Experimental
            } else {
                StructureSource::Af3OrBoltz2
            },
            mean_plddt: if i == 1 {
                95
            } else if is_high_plddt {
                90
            } else {
                65
            },
            states_3di: states_3di.clone(),
            state0_frame: ens0.state0.clone(),
            variants: Vec::new(),
        })?;
    }
    // Chain 269 also links to P00001_HUMAN via secondary_accession, with plddt=70 and resolution=1.50A
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q99999".to_owned(),
        secondary_accession: Some("P00001_HUMAN".to_owned()),
        description: "Second isoform chain for P00001_HUMAN".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(150),
        source: StructureSource::Experimental,
        mean_plddt: 70,
        states_3di,
        state0_frame: ens0.state0,
        variants: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);

    // 1. Verify J2 cold join index matches all 269 sequences (both UniRef100_P* and P*_HUMAN/1-20)
    let has_3d_bm = service.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(has_3d_bm.len(), 269);

    // 2. Verify J3 unconstrained bulk path (`has_3d = true AND plddt >= 85`) matches unfused evaluation
    let fused_plddt =
        service.evaluate_filter_expr(&FilterExpr::parse("has_3d = true AND plddt >= 85")?)?;
    let unfused_plddt = service.evaluate_filter_expr(&FilterExpr::parse("plddt >= 85")?)?;
    assert_eq!(fused_plddt, &has_3d_bm & &unfused_plddt);

    // 3. Verify selective path (1 candidate: `seq_id = 1 AND ...`) and bulk path (`has_3d = true AND ...`)
    // both uphold `INV-P3D-JOIN-COUPLED` on multi-chain sequence 1 (which has plddt=95, res=3.00A on chain 1
    // and plddt=70, res=1.50A on chain 269):
    // - Split across chains (`plddt >= 85 AND resolution <= 2.0`) must NOT match sequence 1 in either path.
    // - Satisfied on the same chain (`plddt >= 70 AND resolution <= 2.0 AND source = 'experimental'`) MUST match sequence 1 in both paths.
    let multi_pred_query =
        "has_3d = true AND plddt >= 85 AND resolution <= 2.0 AND helix_pct >= 0.0";
    let bulk_multi_bm = service.evaluate_filter_expr(&FilterExpr::parse(multi_pred_query)?)?;
    assert!(
        !bulk_multi_bm.contains(1),
        "Multi-chain sequence 1 must NOT match split-chain predicates under INV-P3D-JOIN-COUPLED"
    );

    let selective_multi_bm = service.evaluate_filter_expr(&FilterExpr::parse(&format!(
        "seq_id = 1 AND {multi_pred_query}"
    ))?)?;
    assert!(selective_multi_bm.is_empty());

    let coupled_chain269_query =
        "has_3d = true AND plddt >= 70 AND resolution <= 2.0 AND source = 'experimental'";
    let bulk_coupled_bm =
        service.evaluate_filter_expr(&FilterExpr::parse(coupled_chain269_query)?)?;
    assert!(
        bulk_coupled_bm.contains(1),
        "Multi-chain sequence 1 must match when chain 269 satisfies all predicates under INV-P3D-JOIN-COUPLED"
    );
    let selective_coupled_bm = service.evaluate_filter_expr(&FilterExpr::parse(&format!(
        "seq_id = 1 AND {coupled_chain269_query}"
    ))?)?;
    assert_eq!(selective_coupled_bm.iter().collect::<Vec<_>>(), vec![1]);

    // Compare fused vs pairwise unfused intersection across all single-chain sequences (excluding multi-chain seq 1)
    let p1 = service.evaluate_filter_expr(&FilterExpr::parse("plddt >= 85")?)?;
    let p2 = service.evaluate_filter_expr(&FilterExpr::parse("resolution <= 2.0")?)?;
    let p3 = service.evaluate_filter_expr(&FilterExpr::parse("helix_pct >= 0.0")?)?;
    let mut uncoupled_intersection = &(&(&has_3d_bm & &p1) & &p2) & &p3;
    uncoupled_intersection.remove(1);
    assert_eq!(bulk_multi_bm, uncoupled_intersection);

    // 4. Verify `INV-OPT-SEMANTIC-EQUIVALENCE` between unoptimized (`eval_expr_with_candidates`) and
    // optimized (`evaluate_filter_expr`) evaluation across De Morgan, OR factoring, and domain bounds.
    for query in [
        "NOT (seq_id < 50 OR has_3d = false)",
        "(tax_id = 9606 AND seq_id < 20) OR (tax_id = 9606 AND seq_id >= 280)",
        "NOT (tax_id = 9606 AND plddt >= 85)",
        "mw = 1500..3000 AND pi = 4.0..10.0 AND is_centroid = true AND pct_id = 100",
        "seq_id >= 100 AND seq_id < 50",
        "cluster_id >= 0 AND seq_id != 5 AND pct_id >= 50 AND cov >= 50",
        "cys >= 0 AND pi = 2.0..13.0 AND motif = 'A-C-D'",
        "pi = 5.5",
        "NOT (pi = 5.5)",
        "len = 15..25 AND cys = 1 AND NOT (has_3d = false)",
    ] {
        let parsed = FilterExpr::parse(query)?;
        let opt_bm = service.evaluate_filter_expr(&parsed)?;
        let raw_bm = service.eval_expr_with_candidates(&parsed, None)?;
        assert_eq!(
            opt_bm, raw_bm,
            "INV-OPT-SEMANTIC-EQUIVALENCE mismatch for query '{query}'"
        );
    }

    // 5. Verify parallel ExactMember chunking (`base.len() >= 256` on 300-sequence vault) and
    // the 4 new precalculated biophysics metrics (`pro`, `a280`, `fcr`, `max_hydro_19`).
    let exact_300_expr = FilterExpr::parse(
        "cys = 1 AND pi = 3.0..12.0 AND gravy > -5.0 AND pro >= 0 AND a280 >= 0.0 AND fcr = 0.0..1.0 AND max_hydro_19 <= 4.5",
    )?;
    let par_exact_bm = service.evaluate_filter_expr(&exact_300_expr)?;
    assert_eq!(par_exact_bm.len(), 300);

    // 6. Verify Pipelined Pass 1 -> Pass 2 Operator Fusion (`INV-FUSED-CLUSTER-SEQ-SCAN`)
    // across both full-universe (`candidates == None`) and candidate-gallop (`tax_id = 9606`) paths,
    // comparing fused conjunction against pairwise intersection of individual predicates.
    for (cluster_q, seq_q, prefix_q) in [
        (
            "cluster_size >= 1 AND conserved_pct >= 0.0",
            "pct_id >= 90 AND cov >= 90",
            None,
        ),
        (
            "cluster_size >= 1 AND pi = 3.0..12.0 AND gravy > -5.0",
            "is_centroid = true AND pct_id = 100",
            Some("tax_id = 9606"),
        ),
    ] {
        let full_q = match prefix_q {
            Some(p) => format!("{p} AND {cluster_q} AND {seq_q}"),
            None => format!("{cluster_q} AND {seq_q}"),
        };
        let fused_bm = service.evaluate_filter_expr(&FilterExpr::parse(&full_q)?)?;
        let mut expected_bm = service.evaluate_filter_expr(&FilterExpr::parse(cluster_q)?)?;
        expected_bm &= service.evaluate_filter_expr(&FilterExpr::parse(seq_q)?)?;
        if let Some(p) = prefix_q {
            expected_bm &= service.evaluate_filter_expr(&FilterExpr::parse(p)?)?;
        }
        assert_eq!(
            fused_bm, expected_bm,
            "INV-FUSED-CLUSTER-SEQ-SCAN mismatch for '{full_q}'"
        );
    }

    // 7. Verify parallel page materialization (`take_count >= 8`, `INV-PARALLEL-PAGE-MATERIALIZE`)
    // preserves exact rank ordering compared to single-record materialization.
    let page_20 = service.materialize_filter_page(
        &par_exact_bm,
        FilterPageRequest::new_interactive(5, Some(20)),
    )?;
    assert_eq!(page_20.len(), 20);
    for (idx, rec) in page_20.iter().enumerate() {
        let single = service.materialize_filter_page(
            &par_exact_bm,
            FilterPageRequest::new_interactive(5 + idx as u64, Some(1)),
        )?;
        assert_eq!(single.len(), 1);
        assert_eq!(rec.seq_id, single[0].seq_id);
        assert_eq!(rec.accession, single[0].accession);
        assert_eq!(rec.biophysics, single[0].biophysics);
    }

    // 8. Verify sorted page materialization (`INV-SORT-ZERO-DECOMPRESS`, `INV-SORT-TOTAL-ORDER`, `INV-SORT-WINDOW-BOUND`)
    let sorted_gravy = service.materialize_filter_page(
        &par_exact_bm,
        FilterPageRequest::new_interactive(0, Some(25)).with_sort(FilterSortOrder::GravyAsc),
    )?;
    assert_eq!(sorted_gravy.len(), 25);
    for pair in sorted_gravy.windows(2) {
        let ord = FilterSortOrder::GravyAsc.compare_records(&pair[0], &pair[1]);
        assert!(
            ord.is_le(),
            "GravyAsc records out of order: {:?} vs {:?}",
            (pair[0].seq_id, pair[0].biophysics.gravy),
            (pair[1].seq_id, pair[1].biophysics.gravy)
        );
    }

    let sorted_len_desc = service.materialize_filter_page(
        &par_exact_bm,
        FilterPageRequest::new_interactive(0, Some(25)).with_sort(FilterSortOrder::SeqLenDesc),
    )?;
    for pair in sorted_len_desc.windows(2) {
        assert!(
            (pair[0].seq_len, std::cmp::Reverse(pair[0].seq_id))
                >= (pair[1].seq_len, std::cmp::Reverse(pair[1].seq_id))
        );
    }

    let sorted_id_desc = service.materialize_filter_page(
        &par_exact_bm,
        FilterPageRequest::new_interactive(0, Some(25)).with_sort(FilterSortOrder::SeqIdDesc),
    )?;
    for pair in sorted_id_desc.windows(2) {
        assert!(pair[0].seq_id > pair[1].seq_id);
    }

    // Window exceeding MAX_SORT_WINDOW (50,000) is rejected for non-ordinal sort orders
    let mut big_bm = RoaringBitmap::new();
    big_bm.insert_range(0..60_000);
    let over_window_err = service.select_sorted_page_raw_ids(
        &big_bm,
        FilterPageRequest::new_interactive(50_000, Some(10)).with_sort(FilterSortOrder::GravyAsc),
    );
    assert!(over_window_err.is_err());

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies Phase 1 .p3d 5-bit 1D motif fast-path across full-length, Pfam domain-range, and unanchored subfragment members plus .p3djoin sidecar persistence and CRC32C invalidation"
)]
fn test_phase1_p3d_5bit_motif_bridge_and_p3djoin_sidecar_cache() -> anyhow::Result<()> {
    use crate::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use crate::service::p3djoin_companion_path;
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, Residue, ResidueSpan, StructureSource};

    // Build a 1-cluster Stockholm alignment where:
    // - Seq 0 (centroid, consensus medoid at len 24): `UniRef100_P10000` (`ACDEFGHIKLMNPQRSTVWYACDE`)
    // - Seq 1 (member, full-length match, len 24): `UniRef100_P10001` (`ACDEFGHIKLMNPQRSTVWYCCHH`, has `C-C-H-H` at C-terminus, absent from centroid!)
    // - Seq 2 (member, Pfam domain slice `P10002_HUMAN/5-24` of a 28-aa chain, len 20): (`FGHIKLMNPQRSTVWYCCWH`, has `C-C-W-H` at C-terminus)
    // - Seq 3 (member, unanchored subfragment `UniRef100_P10003` of len 20 against a 28-aa chain `P10003` where `C-C-Y-H` is only at positions 24..28 of the chain, NOT in the 20-aa member!)
    // - Seq 4 (member, len 24): `UniRef100_P10004` (`ACDEFGHIKLMNPQRSTVWYACDE`, ensures `ACDE` is the majority consensus at cols 20..24 so Seq 0 is selected as medoid!)
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Phase1BridgeFam\n",
        "#=GF AC PF12345.1\n",
        "#=GS UniRef100_P10000 DE Centroid TaxID=9606\n",
        "#=GS UniRef100_P10001 DE FullLenMember TaxID=9606\n",
        "#=GS P10002_HUMAN/5-24 DE DomainSliceMember TaxID=9606\n",
        "#=GS UniRef100_P10003 DE UnanchoredSubfrag TaxID=9606\n",
        "#=GS UniRef100_P10004 DE ConsensusSupport TaxID=9606\n",
        "UniRef100_P10000    ACDEFGHIKLMNPQRSTVWYACDE\n",
        "UniRef100_P10001    ACDEFGHIKLMNPQRSTVWYCCHH\n",
        "P10002_HUMAN/5-24   ----FGHIKLMNPQRSTVWYCCWH\n",
        "UniRef100_P10003    ACDEFGHIKLMNPQRSTVWY----\n",
        "UniRef100_P10004    ACDEFGHIKLMNPQRSTVWYACDE\n",
        "//\n",
    );

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("phase1_bridge.pvault");
    let p3d_path = tmp.path().join("phase1_bridge.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);

    let make_chain =
        |acc: &str, sec: Option<&str>, seq_str: &str| -> anyhow::Result<P3dChainInput> {
            let residues: Vec<Residue> = seq_str
                .bytes()
                .map(|b| Residue::from_ascii(b).unwrap())
                .collect();
            let ens = build_test_ensemble(&residues, 0.15)?;
            let span = ResidueSpan::new(
                MemberPos(0),
                NonZeroU16::new(u16::try_from(residues.len())?).unwrap(),
            );
            let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&residues)?);
            Ok(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: sec.map(str::to_owned),
                description: format!("Chain {acc}"),
                tax_id: TaxId::new(9606),
                residues,
                span,
                resolution: ExperimentalResolution::from_hundredths(180),
                source: StructureSource::Af3OrBoltz2,
                mean_plddt: 92,
                states_3di,
                state0_frame: ens.state0,
                variants: Vec::new(),
            })
        };

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(make_chain(
        "P10000",
        Some("P10000_HUMAN"),
        "ACDEFGHIKLMNPQRSTVWYACDE",
    )?)?;
    p3d_writer.add_chain(make_chain(
        "P10001",
        Some("P10001_HUMAN"),
        "ACDEFGHIKLMNPQRSTVWYCCHH",
    )?)?;
    // Full 28-aa chain for P10002_HUMAN where 1-based 5..=24 is `FGHIKLMNPQRSTVWYCCWH` (and 1..=4 is `MKKK`, 25..=28 is `AAAA`)
    p3d_writer.add_chain(make_chain(
        "P10002",
        Some("P10002_HUMAN"),
        "MKKKFGHIKLMNPQRSTVWYCCWHAAAA",
    )?)?;
    // Full 28-aa chain for P10003 where the tail 25..=28 has `CCYH`, which is NOT in the 20-aa unanchored subfragment `UniRef100_P10003`
    p3d_writer.add_chain(make_chain(
        "P10003",
        Some("P10003_HUMAN"),
        "ACDEFGHIKLMNPQRSTVWYAAAACCYH",
    )?)?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    // Compare service without .p3d (pure .pvpack delta decode) vs service with .p3d (5-bit .p3d bridge)
    let svc_no_p3d = VaultService::new(Arc::clone(&pvault_reader));
    let svc_with_p3d =
        VaultService::new(Arc::clone(&pvault_reader)).with_structure_vault(Arc::clone(&p3d_reader));

    let sidecar_path = p3djoin_companion_path(&pvault_path);
    assert!(!sidecar_path.exists());
    svc_with_p3d.prewarm_p3d_join_index();
    assert!(
        sidecar_path.exists(),
        "Expected .p3djoin sidecar to be written on prewarm"
    );

    for motif_q in [
        "motif = 'C-C-H-H'",
        "motif = 'C-C-W-H'",
        "motif = 'M-K-K-K'",
        "motif = 'C-C-Y-H'",
        "motif = 'F-G-H-I-K-L'",
        "motif != 'C-C-[HW]-H'",
    ] {
        let expr = FilterExpr::parse(motif_q)?;
        let bm_pvpack = svc_no_p3d.evaluate_filter_expr(&expr)?;
        let bm_p3d_bridge = svc_with_p3d.evaluate_filter_expr(&expr)?;
        assert_eq!(
            bm_p3d_bridge, bm_pvpack,
            "Motif equivalence mismatch on '{motif_q}'"
        );
    }

    // Specifically verify:
    // - `C-C-H-H` matches only seq 1 (full-length non-centroid member)
    assert_eq!(
        svc_with_p3d
            .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-C-H-H' AND has_3d = true")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
    // - `C-C-W-H` matches only seq 2 (Pfam domain slice `P10002_HUMAN/5-24`)
    assert_eq!(
        svc_with_p3d
            .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-C-W-H' AND has_3d = true")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![2]
    );
    // - `M-K-K-K` (present in P10002 chain prefix 1..=4 outside `/5-24`) does NOT match seq 2
    assert!(
        svc_with_p3d
            .evaluate_filter_expr(&FilterExpr::parse("motif = 'M-K-K-K'")?)?
            .is_empty()
    );
    // - `C-C-Y-H` (present in P10003 chain suffix 25..=28 outside unanchored 20-aa subfragment seq 3) does NOT match seq 3,
    //   even though seq 3 has `has_3d = true`!
    assert!(
        svc_with_p3d
            .evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?
            .contains(3)
    );
    assert!(
        svc_with_p3d
            .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-C-Y-H'")?)?
            .is_empty()
    );

    // Verify page materialization biophysics equivalence between .p3d bridge and .pvpack
    let all_bm = svc_with_p3d.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    let page_req = FilterPageRequest::new_interactive(0, Some(10));
    let recs_p3d = svc_with_p3d.materialize_filter_page(&all_bm, page_req)?;
    let recs_pvpack = svc_no_p3d.materialize_filter_page(&all_bm, page_req)?;
    assert_eq!(recs_p3d.len(), 5);
    assert_eq!(recs_pvpack.len(), 5);
    for (r_p3d, r_pv) in recs_p3d.iter().zip(recs_pvpack.iter()) {
        assert_eq!(r_p3d.seq_id, r_pv.seq_id);
        assert_eq!(r_p3d.biophysics, r_pv.biophysics);
    }

    // Verify loading from the persisted .p3djoin sidecar on a fresh VaultService instance
    let svc_reloaded =
        VaultService::new(Arc::clone(&pvault_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let bm_reloaded = svc_reloaded
        .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-C-W-H' AND has_3d = true")?)?;
    assert_eq!(bm_reloaded.iter().collect::<Vec<_>>(), vec![2]);

    // Verify CRC32C tamper/staleness detection: corrupting a byte in `.p3djoin` transparently rebuilds the index
    let mut raw_sidecar = std::fs::read(&sidecar_path)?;
    raw_sidecar[64] ^= 0xFF;
    std::fs::write(&sidecar_path, &raw_sidecar)?;
    let svc_tampered =
        VaultService::new(Arc::clone(&pvault_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let bm_rebuilt = svc_tampered
        .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-C-W-H' AND has_3d = true")?)?;
    assert_eq!(bm_rebuilt.iter().collect::<Vec<_>>(), vec![2]);

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies Phase 3 Gene/PE/Reviewed indexing, Zipf top-K taxonomy summary, and unified .p3d.p1d + columnar PVAULT32 sidecar invariants"
)]
fn test_phase3_gene_pe_reviewed_indexing_and_columnar_p3d_sidecar() -> anyhow::Result<()> {
    use crate::p3d::{
        CrossTableJoinKey, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use core::num::NonZeroU16;
    use pvault_core::types::{
        ExperimentalResolution, PV3D_SIDECAR_MAGIC, Residue, ResidueSpan, SidecarKind,
        StructureSource,
    };

    // Build a Stockholm alignment with:
    // - Seq 0: `sp|P04637|P53_HUMAN` with `GN=TP53 PE=1 SV=4` (reviewed=true, gene=TP53, pe=1, tax=9606)
    // - Seq 1: `sp|P38398|BRCA1_HUMAN` with `GN=BRCA1 PE=1 SV=2` (reviewed=true, gene=BRCA1, pe=1, tax=9606)
    // - Seq 2: `tr|Q99999|Q99999_HUMAN` with `GN=BRCA2 PE=2 SV=1` (reviewed=false, gene=BRCA2, pe=2, tax=9606)
    // - Seq 3: `UniRef100_P24941` with `RepID=CDK2_HUMAN PE=3` (reviewed=false, gene=CDK2, pe=3, tax=9606)
    // - Seq 4: `EGFR_MOUSE/1-20` with `PE=4` (reviewed=false, gene=EGFR from mnemonic, pe=4, tax=10090)
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Phase3GenePeFam\n",
        "#=GF AC PF54321.1\n",
        "#=GS sp|P04637|P53_HUMAN DE Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4\n",
        "#=GS sp|P38398|BRCA1_HUMAN DE Breast cancer type 1 susceptibility protein OS=Homo sapiens OX=9606 GN=BRCA1 PE=1 SV=2\n",
        "#=GS tr|Q99999|Q99999_HUMAN DE BRCA2 isoform OS=Homo sapiens OX=9606 GN=BRCA2 PE=2 SV=1\n",
        "#=GS UniRef100_P24941 DE Cluster: Cyclin-dependent kinase 2 n=5 Tax=Homo sapiens TaxID=9606 RepID=CDK2_HUMAN PE=3\n",
        "#=GS EGFR_MOUSE/1-20 DE Epidermal growth factor receptor TaxID=10090 PE=4\n",
        "sp|P04637|P53_HUMAN     ACDEFGHIKLMNPQRSTVWY\n",
        "sp|P38398|BRCA1_HUMAN   ACDEFGHIKLMNPQRSTVWY\n",
        "tr|Q99999|Q99999_HUMAN  ACDEFGHIKLMNPQRSTVWY\n",
        "UniRef100_P24941        ACDEFGHIKLMNPQRSTVWY\n",
        "EGFR_MOUSE/1-20         ACDEFGHIKLMNPQRSTVWY\n",
        "//\n",
    );

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("phase3_gene_pe.pvault");
    let p3d_path = tmp.path().join("phase3_structures.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let service = VaultService::new(Arc::clone(&pvault_reader));

    // 1. Verify exact, IN-list, and prefix GeneSymbol queries (`INV-P3-GENE-PE-INDEX`)
    let tp53_bm = service.evaluate_filter_expr(&FilterExpr::parse("gene = 'TP53'")?)?;
    assert_eq!(tp53_bm.iter().collect::<Vec<_>>(), vec![0]);

    let tp53_lower_bm = service.evaluate_filter_expr(&FilterExpr::parse("gene = 'tp53'")?)?;
    assert_eq!(tp53_lower_bm, tp53_bm);

    let brca_prefix_bm = service.evaluate_filter_expr(&FilterExpr::parse("gene = 'BRCA*'")?)?;
    assert_eq!(brca_prefix_bm.iter().collect::<Vec<_>>(), vec![1, 2]);

    let multi_gene_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("gene = ('CDK2', 'EGFR')")?)?;
    assert_eq!(multi_gene_bm.iter().collect::<Vec<_>>(), vec![3, 4]);

    // 2. Verify ProteinExistence (`pe`) and `reviewed` bitmap queries
    let pe1_bm = service.evaluate_filter_expr(&FilterExpr::parse("pe = 1")?)?;
    assert_eq!(pe1_bm.iter().collect::<Vec<_>>(), vec![0, 1]);

    let pe_le2_bm = service.evaluate_filter_expr(&FilterExpr::parse("pe <= 2")?)?;
    assert_eq!(pe_le2_bm.iter().collect::<Vec<_>>(), vec![0, 1, 2]);

    let pe_range_bm = service.evaluate_filter_expr(&FilterExpr::parse("pe = 2..3")?)?;
    assert_eq!(pe_range_bm.iter().collect::<Vec<_>>(), vec![2, 3]);

    let reviewed_true_bm = service.evaluate_filter_expr(&FilterExpr::parse("reviewed = true")?)?;
    assert_eq!(reviewed_true_bm.iter().collect::<Vec<_>>(), vec![0, 1]);

    let reviewed_false_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("reviewed = false")?)?;
    assert_eq!(reviewed_false_bm.iter().collect::<Vec<_>>(), vec![2, 3, 4]);

    // 3. Verify unified .p3d.p1d + columnar PVAULT32 sidecar (`INV-P3-UNIFIED-PK`, `INV-P3-SOA-3D`, `INV-P3-3DI-ARENA`, `INV-P3-SECONDARY-ACC`)
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let ens = build_test_ensemble(&residues, 0.15)?;
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(residues.len())?).unwrap(),
    );
    let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&residues)?);

    let mut p3d_writer = StructureVaultWriter::new();
    // Add two chains sharing the same secondary accession `P53_HUMAN` to verify `resolve_all_family_names` (`INV-P3-SECONDARY-ACC`)
    p3d_writer.add_chain(P3dChainInput {
        accession: "P04637-1".to_owned(),
        secondary_accession: Some("P53_HUMAN".to_owned()),
        description: "Cellular tumor antigen p53 isoform 1 GN=TP53 PE=1".to_owned(),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span,
        resolution: ExperimentalResolution::from_hundredths(175),
        source: StructureSource::Experimental,
        mean_plddt: 94,
        states_3di: states_3di.clone(),
        state0_frame: ens.state0.clone(),
        variants: Vec::new(),
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "P04637-2".to_owned(),
        secondary_accession: Some("P53_HUMAN".to_owned()),
        description: "Cellular tumor antigen p53 isoform 2 GN=TP53 PE=1".to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(220),
        source: StructureSource::Af3OrBoltz2,
        mean_plddt: 88,
        states_3di,
        state0_frame: ens.state0,
        variants: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let companion_p1d_path = crate::format::p3d_p1d_companion_path(&p3d_path);
    assert!(
        companion_p1d_path.exists(),
        "Expected companion .p3d.p1d core to exist"
    );

    let p3d_reader = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
    p3d_reader.verify_checksums()?;

    let p3d_view = p3d_reader.index_view();
    assert_eq!(p3d_view.sidecar_header().sidecar_magic, PV3D_SIDECAR_MAGIC);
    assert_eq!(
        p3d_view.sidecar_header().sidecar_kind,
        SidecarKind::Structure3d.as_u16()
    );
    assert_eq!(p3d_view.soa_3d().num_chains(), 2);
    assert_eq!(p3d_view.soa_3d().mean_plddt_q(0), 94);
    assert_eq!(p3d_view.soa_3d().mean_plddt_q(1), 88);
    assert_eq!(p3d_view.soa_3d().resolution_hundredths_at(0), 175);
    assert_eq!(p3d_view.soa_3d().resolution_hundredths_at(1), 220);

    // Both chains sharing secondary_accession `P53_HUMAN` are resolved (`INV-P3-SECONDARY-ACC`)
    let joined_p53 = p3d_reader.resolve_join(CrossTableJoinKey::ByAccession("P53_HUMAN"));
    assert_eq!(joined_p53.len(), 2);

    // Companion .p3d.p1d also indexes gene=TP53 and pe=1 on the 3D chains!
    assert_eq!(
        p3d_reader
            .metadata()
            .bitmap_for_gene("TP53", None)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        p3d_reader
            .metadata()
            .bitmap_for_pe(pvault_core::types::ProteinExistence::ProteinLevel)
            .len(),
        2
    );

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
    assert_eq!(inspect.most_conserved_columns[0].col_1based, 1);
    assert_eq!(inspect.most_conserved_columns[0].dominant_residue, "W");
    assert!((inspect.most_conserved_columns[0].conservation - 1.0).abs() < 1e-3);
    assert!((inspect.most_conserved_columns[0].occupancy - 1.0).abs() < 1e-3);

    let last = inspect.most_conserved_columns.last().unwrap();
    assert_eq!(last.col_1based, 2);
    assert!((last.conservation - 0.333).abs() < 1e-2);
    assert!((last.occupancy - 0.333).abs() < 1e-2);

    let second_last = &inspect.most_conserved_columns[inspect.most_conserved_columns.len() - 2];
    assert_eq!(second_last.col_1based, 3);
    assert!((second_last.conservation - 0.667).abs() < 1e-2);
    assert!((second_last.occupancy - 1.0).abs() < 1e-3);

    Ok(())
}

#[test]
fn test_materialize_filtered_cluster_page_range_a_and_range_b_singletons() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00101.1\n",
        "#=GS M1_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS M2_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS M3_MOUSE/1-12 DE Tax=Mus musculus TaxID=10090\n",
        "M1_HUMAN/1-12 ACDEFGHIKLMN\n",
        "M2_HUMAN/1-12 ACDEFGHIKLMN\n",
        "M3_MOUSE/1-12 ACDEFGHIKLMQ\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleFamB\n",
        "#=GF AC PF00102.1\n",
        "#=GS S1_HUMAN/1-10 DE Tax=Homo sapiens TaxID=9606\n",
        "S1_HUMAN/1-10 MNPQRSTVWY\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("cluster_page.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    let expr = FilterExpr::parse("tax_id = 9606")?;
    let bm = service.evaluate_filter_expr(&expr)?;
    assert_eq!(bm.len(), 3);

    let clusters_by_matched = service.materialize_filtered_cluster_page(
        &bm,
        0,
        10,
        FilterClusterSortOrder::MatchedMembersDesc,
    );
    assert_eq!(clusters_by_matched.len(), 2);
    assert_eq!(clusters_by_matched[0].cluster_id, 0);
    assert_eq!(clusters_by_matched[0].matched_member_count, 2);
    assert_eq!(clusters_by_matched[0].member_count, 3);
    assert_eq!(clusters_by_matched[1].cluster_id, 1);
    assert_eq!(clusters_by_matched[1].matched_member_count, 1);
    assert_eq!(clusters_by_matched[1].member_count, 1);

    let clusters_by_id =
        service.materialize_filtered_cluster_page(&bm, 1, 1, FilterClusterSortOrder::ClusterIdAsc);
    assert_eq!(clusters_by_id.len(), 1);
    assert_eq!(clusters_by_id[0].cluster_id, 1);
    assert_eq!(clusters_by_id[0].centroid_accession, "S1_HUMAN/1-10");

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end verification of unified .p3d source/license columns, zero-redecode merge-3d, multi-hit accession ranking, per-chain PDB REMARK 800 provenance, standalone 1D license fallback, and INV-P3D-JOIN-COUPLED"
)]
fn test_unified_3d_source_license_merge_ranking_and_coupled_join() -> anyhow::Result<()> {
    use crate::p3d::{
        ChainLookupQuery, P3dChainInput, P3dIngestOptions, StructureVaultReader,
        StructureVaultWriter, merge_p3d_vaults,
    };
    use core::num::NonZeroU16;
    use pvault_core::types::{
        DatasetProvenance, ExperimentalResolution, LicenseKind, ProvenancePreset,
        RawSoaStructure3dHeader, ResidueSpan, SoaStructure3dView, Structure3dColumnId,
        StructureSource,
    };

    // 1. Verify ProvenancePreset::UniRef30 ColabFold URL & dual citation
    let uniref_prov = DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2023_02");
    assert_eq!(uniref_prov.source_url, "https://colabfold.mmseqs.com/");
    assert_eq!(
        uniref_prov.license_policy.as_borrowed().kind(),
        LicenseKind::CcBy4Attribution
    );
    assert!(
        uniref_prov
            .license_policy
            .as_borrowed()
            .citation()
            .contains("Mirdita et al.")
    );

    // 2. Verify RawSoaStructure3dHeader 64-byte layout and legacy 6-column backward compatibility
    assert_eq!(core::mem::size_of::<RawSoaStructure3dHeader>(), 64);
    assert_eq!(
        core::mem::offset_of!(RawSoaStructure3dHeader, license_col_offset),
        48
    );
    let mut legacy_blocks = vec![bytemuck::Zeroable::zeroed(); 9];
    legacy_blocks[0] = RawSoaStructure3dHeader {
        magic: *b"PV3DSOA2",
        num_chains: 2,
        u8_col_offsets: [64, 128, 192, 256, 320, 384],
        resolution_offset: 448,
        conf_count_offset: 512,
        license_col_offset: 0, // Legacy 6-column .p3d file
        reserved: [0; 12],
    };
    let legacy_buf: &mut [u8] = bytemuck::cast_slice_mut(&mut legacy_blocks);
    // SourceKind is column 2 (offset 192)
    legacy_buf[192] = StructureSource::WwPdb.as_u8();
    legacy_buf[193] = StructureSource::AlphaFold3.as_u8();
    let legacy_soa = SoaStructure3dView::from_bytes(legacy_buf, 2).unwrap();
    assert!(!legacy_soa.has_explicit_license_column());
    assert_eq!(
        legacy_soa.license_kind(0),
        Some(LicenseKind::Cc0PublicDomain)
    );
    assert_eq!(
        legacy_soa.license_kind(1),
        Some(LicenseKind::NonCommercialRestricted)
    );
    assert_eq!(
        legacy_soa.u8_column(Structure3dColumnId::LicenseKind),
        &[] as &[u8]
    );

    // 3. Build a 1D .pvault with 2 sequences (P00533 and Q14118) stamped with UniRef30 (CC-BY-4.0) provenance
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID KinFam\n",
        "#=GF AC PF00069.1\n",
        "#=GS P00533 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS Q14118 DE Tax=Homo sapiens TaxID=9606\n",
        "P00533 ACDEFGHIKLMNPQRSTVWY\n",
        "Q14118 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("seqs.pvault");
    let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_provenance(uniref_prov);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| v_writer.add_cluster(c))?;
    v_writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);

    // 4. Verify standalone 1D .pvault `license` filter (no .p3d attached) in top-level and AND paths
    let service_1d_only = VaultService::new(Arc::clone(&pvault_reader));
    assert_eq!(
        service_1d_only
            .evaluate_filter_expr(&FilterExpr::parse("license = 'cc_by_4'")?)?
            .len(),
        2
    );
    assert_eq!(
        service_1d_only
            .evaluate_filter_expr(&FilterExpr::parse("license = 'commercial_ok'")?)?
            .len(),
        2
    );
    assert_eq!(
        service_1d_only
            .evaluate_filter_expr(&FilterExpr::parse("license = 'cc0'")?)?
            .len(),
        0
    );
    assert_eq!(
        service_1d_only
            .evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606 AND license = 'cc_by_4'")?)?
            .len(),
        2
    );
    assert_eq!(
        service_1d_only
            .evaluate_filter_expr(&FilterExpr::parse(
                "has_3d = false AND license = 'cc_by_4'"
            )?)?
            .len(),
        2
    );

    // 5. Build two separate .p3d vaults and merge them via zero-redecode `merge_p3d_vaults`:
    // - Vault A (afdb_part.p3d): P00533 as AfdbSwissProt (plddt=95, CC-BY-4.0)
    // - Vault B (pdb_and_af3_part.p3d): P00533 as WwPdb (plddt=88, res=1.80A, CC0-1.0) + Q14118 as AlphaFold3 (plddt=92, NonCommercial)
    let seq_residues = pvault_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let ens = build_test_ensemble(&seq_residues, 0.15)?;
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(seq_residues.len())?).unwrap(),
    );
    let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&seq_residues)?);

    let p3d_a_path = tmp.path().join("afdb_part.p3d");
    let mut writer_a = StructureVaultWriter::new();
    writer_a.add_chain_with_license(
        P3dChainInput {
            accession: "P00533".to_owned(),
            secondary_accession: Some("EGFR_HUMAN".to_owned()),
            description: "AFDB EGFR prediction".to_owned(),
            tax_id: TaxId::new(9606),
            residues: seq_residues.clone(),
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            mean_plddt: 95,
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
        },
        LicenseKind::CcBy4Attribution,
    )?;
    writer_a.finish(&p3d_a_path)?;

    let p3d_b_path = tmp.path().join("pdb_and_af3_part.p3d");
    let mut writer_b = StructureVaultWriter::new();
    writer_b.add_chain_with_license(
        P3dChainInput {
            accession: "P00533".to_owned(),
            secondary_accession: Some("1IVO_A".to_owned()),
            description: "Experimental EGFR crystal structure".to_owned(),
            tax_id: TaxId::new(9606),
            residues: seq_residues.clone(),
            span,
            resolution: ExperimentalResolution::from_hundredths(180),
            source: StructureSource::WwPdb,
            mean_plddt: 88,
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
        },
        LicenseKind::Cc0PublicDomain,
    )?;
    writer_b.add_chain_with_license(
        P3dChainInput {
            accession: "Q14118".to_owned(),
            secondary_accession: Some("DAG1_HUMAN".to_owned()),
            description: "AF3 Dystroglycan model".to_owned(),
            tax_id: TaxId::new(9606),
            residues: seq_residues.clone(),
            span,
            resolution: None,
            source: StructureSource::AlphaFold3,
            mean_plddt: 92,
            states_3di,
            state0_frame: ens.state0,
            variants: Vec::new(),
        },
        LicenseKind::NonCommercialRestricted,
    )?;
    writer_b.finish(&p3d_b_path)?;

    let merged_p3d_path = tmp.path().join("structures.p3d");
    let merge_report = merge_p3d_vaults(
        &[p3d_a_path, p3d_b_path],
        &merged_p3d_path,
        &P3dIngestOptions::default(),
    )?;
    assert_eq!(merge_report.num_chains, 3);

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &merged_p3d_path,
    )?)?);

    // 6. Verify multi-hit primary accession lookup returns BOTH P00533 chains (chain 0 and chain 1)
    let p00533_hits = p3d_reader
        .companion_p1d()
        .metadata()
        .lookup_all_accessions("P00533");
    assert_eq!(
        p00533_hits.iter().map(|s| s.get()).collect::<Vec<_>>(),
        vec![0, 1]
    );

    // 7. Verify experimental-first candidate ranking selects the WwPdb chain (chain 0, plddt=88) over AfdbSwissProt (chain 1, plddt=95)
    let resolved_match = p3d_reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&seq_residues),
            accession: Some("P00533"),
            target_residues: &seq_residues,
        })?
        .expect("must resolve P00533");
    assert_eq!(resolved_match.chain_id.get(), 0);
    assert_eq!(resolved_match.source, StructureSource::WwPdb);
    assert_eq!(resolved_match.license, LicenseKind::Cc0PublicDomain);
    assert_eq!(resolved_match.mean_plddt, 88);

    let resolved_sel = p3d_reader.resolve_and_load_chain_by_selector("P00533")?;
    assert_eq!(resolved_sel.chain_id.get(), 0);
    assert_eq!(resolved_sel.source, StructureSource::WwPdb);
    assert_eq!(resolved_sel.license, LicenseKind::Cc0PublicDomain);

    // 8. Verify per-chain REMARK 800 provenance on PDB export
    let pdb_chain0 = p3d_reader.export_chain_pdb("chain_0", 0)?;
    assert!(pdb_chain0.contains("Worldwide Protein Data Bank (wwPDB / PDB100)"));
    assert!(pdb_chain0.contains("CC0-1.0"));

    let pdb_chain1 = p3d_reader.export_chain_pdb("chain_1", 0)?;
    assert!(pdb_chain1.contains("AlphaFold Protein Structure Database Swiss-Prot"));
    assert!(pdb_chain1.contains("CC-BY-4.0"));

    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);
    let seq0_pdb = service.export_sequence_pdb(SeqId::new(0).unwrap(), 0)?;
    assert!(seq0_pdb.contains("Worldwide Protein Data Bank (wwPDB / PDB100)"));
    assert!(seq0_pdb.contains("CC0-1.0"));

    // 9. Verify coupled per-chain existential join (`INV-P3D-JOIN-COUPLED`) and umbrella sets
    // P00533 (seq 0) has Chain 0 = (AfdbSwissProt, CC-BY-4.0, plddt=95) and Chain 1 = (WwPdb, CC0-1.0, plddt=88).
    // Split across chains (`source = 'pdb100' AND plddt >= 92` or `license = 'cc0' AND plddt >= 92`) MUST NOT match!
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("source = 'pdb100' AND plddt >= 92")?)?
            .is_empty()
    );
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("license = 'cc0' AND plddt >= 92")?)?
            .is_empty()
    );
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "seq_id = 0 AND source = 'pdb100' AND plddt >= 92"
            )?)?
            .is_empty()
    );

    // Coupled on the same chain MUST match!
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "source = 'pdb100' AND license = 'cc0' AND plddt >= 85"
            )?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "source = 'afdb_swissprot' AND license = 'cc_by_4' AND plddt >= 92"
            )?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "source = 'alphafold3' AND license = 'non_commercial'"
            )?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("source = 'predicted'")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("license = 'commercial_ok'")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive bitwise parity test across all 24 FilterSortOrder variants on Range A + Range B"
)]
fn test_all_24_filter_sort_orders_bitwise_parity_with_oracle() -> anyhow::Result<()> {
    use crate::dsl::{FilterPageRequest, FilterSortOrder};
    use pvault_core::biophysics::member_mw_deca_da;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00201.1\n",
        "A1_HUMAN/1-16 ACDEFGHIKLMNPQRS\n",
        "A2_HUMAN/1-15 ACDEFGHIKLMNPQR-\n",
        "A3_MOUSE/1-14 ACDEFGHIKLMNPQ--\n",
        "A4_RAT/1-16   CCCCCCCCCCCCCCCC\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamB\n",
        "#=GF AC PF00202.1\n",
        "B1_HUMAN/1-12 WWWWWWWWWWWW\n",
        "B2_MOUSE/1-12 DDDDDDDDDDDD\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleC\n",
        "#=GF AC PF00203.1\n",
        "S1_HUMAN/1-10 KKKKKKKKKK\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleD\n",
        "#=GF AC PF00204.1\n",
        "S2_MOUSE/1-20 VVVVVVVVVVIIIIIIIIII\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleE\n",
        "#=GF AC PF00205.1\n",
        "S3_YEAST/1-8  GGGGGGGG\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("sort_parity.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    let view = reader.index_view();

    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;
    assert_eq!(all_bm.len(), 9);

    let all_sorts = [
        FilterSortOrder::SeqIdAsc,
        FilterSortOrder::SeqIdDesc,
        FilterSortOrder::SeqLenAsc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::PctIdDesc,
        FilterSortOrder::PctIdAsc,
        FilterSortOrder::CovDesc,
        FilterSortOrder::ClusterSizeDesc,
        FilterSortOrder::ClusterSizeAsc,
        FilterSortOrder::GravyAsc,
        FilterSortOrder::GravyDesc,
        FilterSortOrder::PiAsc,
        FilterSortOrder::PiDesc,
        FilterSortOrder::ChargeAsc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::AliphaticIndexDesc,
        FilterSortOrder::AliphaticIndexAsc,
        FilterSortOrder::SeqEntropyDesc,
        FilterSortOrder::SeqEntropyAsc,
        FilterSortOrder::CysCountAsc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::MwAsc,
        FilterSortOrder::MwDesc,
        FilterSortOrder::A280Desc,
    ];

    let i8_biased = |v: i8| -> u32 { u32::from(v.cast_unsigned() ^ 0x80) };
    let oracle_key = |sort: FilterSortOrder, raw_id: u32| -> u64 {
        let sid = SeqId::new(raw_id).unwrap();
        let cid = view.cluster_id_for_seq(sid).unwrap();
        let cmeta = view.cluster_meta(cid).unwrap();
        let entry = view
            .seq_entry_in_cluster(cid, cmeta.first_seq_id, sid)
            .unwrap();
        let biophys = view.seq_biophys(sid).unwrap();
        let zone = view.cluster_biophys_zone(cid).unwrap();
        let primary: u32 = match sort {
            FilterSortOrder::SeqIdAsc => raw_id,
            FilterSortOrder::SeqIdDesc => !raw_id,
            FilterSortOrder::SeqLenAsc => u32::from(entry.seq_len),
            FilterSortOrder::SeqLenDesc => u32::from(!entry.seq_len),
            FilterSortOrder::PctIdDesc => u32::from(!entry.pct_id_to_centroid),
            FilterSortOrder::PctIdAsc => u32::from(entry.pct_id_to_centroid),
            FilterSortOrder::CovDesc => u32::from(!entry.cov_to_centroid),
            FilterSortOrder::ClusterSizeDesc => !cmeta.member_count,
            FilterSortOrder::ClusterSizeAsc => cmeta.member_count,
            FilterSortOrder::GravyAsc => i8_biased(biophys.gravy_q),
            FilterSortOrder::GravyDesc => !i8_biased(biophys.gravy_q),
            FilterSortOrder::PiAsc => u32::from(biophys.pi_q),
            FilterSortOrder::PiDesc => u32::from(!biophys.pi_q),
            FilterSortOrder::ChargeAsc => i8_biased(biophys.charge_q),
            FilterSortOrder::ChargeDesc => !i8_biased(biophys.charge_q),
            FilterSortOrder::AliphaticIndexDesc => u32::from(!biophys.ai_q),
            FilterSortOrder::AliphaticIndexAsc => u32::from(biophys.ai_q),
            FilterSortOrder::SeqEntropyDesc => u32::from(!biophys.entropy_q),
            FilterSortOrder::SeqEntropyAsc => u32::from(biophys.entropy_q),
            FilterSortOrder::CysCountAsc => u32::from(biophys.cys),
            FilterSortOrder::CysCountDesc => u32::from(!biophys.cys),
            FilterSortOrder::MwAsc => {
                u32::from(member_mw_deca_da(entry.seq_len, zone.mean_res_mass_q))
            }
            FilterSortOrder::MwDesc => {
                u32::from(!member_mw_deca_da(entry.seq_len, zone.mean_res_mass_q))
            }
            FilterSortOrder::A280Desc => u32::from(!biophys.a280_q),
        };
        (u64::from(primary) << 32) | u64::from(raw_id)
    };

    for sort in all_sorts {
        let mut expected_all: Vec<u32> = all_bm.iter().collect();
        expected_all.sort_by_key(|&id| oracle_key(sort, id));

        for &(offset, limit) in &[(0u64, 9u16), (0, 4), (2, 4), (5, 10), (0, 0), (9, 5)] {
            let page = FilterPageRequest {
                offset,
                limit,
                sort,
            };
            let actual = service.select_sorted_page_raw_ids(&all_bm, page)?;
            let start = usize::try_from(offset).unwrap().min(expected_all.len());
            let end = start
                .saturating_add(usize::from(limit))
                .min(expected_all.len());
            assert_eq!(
                actual,
                &expected_all[start..end],
                "Sort parity mismatch for sort={sort:?}, offset={offset}, limit={limit}"
            );
        }
    }

    Ok(())
}

#[test]
fn test_homolog_sort_clusters_permutation_parity_with_ties() {
    use crate::service::{HomologClusterHitDto, HomologSortOrder};

    let make_hit = |i: u32| -> HomologClusterHitDto {
        let score = 100 + ((i * 7) % 15).cast_signed();
        let bit_score = (score as f32) * 0.5 + ((i % 3) as f32) * 0.25;
        let e_value = match i % 6 {
            0 => 0.0,
            1 => 1e-50,
            2 => 1e-20,
            3 => 1e-5,
            4 => 0.01,
            _ => 1.5,
        };
        HomologClusterHitDto {
            vault: Some(if i.is_multiple_of(2) {
                "vault_a".to_owned()
            } else {
                "vault_b".to_owned()
            }),
            cluster_id: (200 - i) % 37,
            family_name: None,
            centroid_seq_id: i,
            centroid_accession: format!("ACC_{i}"),
            centroid_description: String::new(),
            centroid_tax_id: Some(9606),
            centroid_taxon_label: None,
            alignment_score: score,
            bit_score,
            e_value,
            pct_id_to_query: u8::try_from(50 + (i % 10)).unwrap_or(50),
            pct_id_aligned: 60,
            core_pct_id: 60,
            cov_query: u8::try_from(70 + (i % 8)).unwrap_or(70),
            cov_target: 75,
            query_start: 1,
            query_end: 100,
            centroid_start: 1,
            centroid_end: 100,
            centroid_len: u16::try_from(120 + (i % 12)).unwrap_or(120),
            cigar: String::new(),
            member_count: 1 + (i % 20),
            has_3d: false,
        }
    };

    let base_hits: Vec<HomologClusterHitDto> = (0..120).map(make_hit).collect();
    for order in [
        HomologSortOrder::ScoreDesc,
        HomologSortOrder::PctIdDesc,
        HomologSortOrder::CovQueryDesc,
        HomologSortOrder::MemberCountDesc,
        HomologSortOrder::CentroidLenAsc,
        HomologSortOrder::CentroidLenDesc,
    ] {
        // Compare N=120 (compact key-index + cycle permutation path) against reference sort_by
        let mut actual = base_hits.clone();
        order.sort_clusters(&mut actual);

        let mut expected = base_hits.clone();
        expected.sort_by(|a, b| {
            let mut pair = [a.clone(), b.clone()];
            order.sort_clusters(&mut pair);
            if pair[0].centroid_seq_id == a.centroid_seq_id {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            }
        });

        let actual_ids: Vec<u32> = actual.iter().map(|h| h.centroid_seq_id).collect();
        let expected_ids: Vec<u32> = expected.iter().map(|h| h.centroid_seq_id).collect();
        assert_eq!(
            actual_ids, expected_ids,
            "HomologSortOrder::{order:?} parity mismatch"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive bitwise parity test across all 6 FilterClusterSortOrder variants on Range A + Range B"
)]
fn test_all_6_filter_cluster_sort_orders_bitwise_parity_with_oracle() -> anyhow::Result<()> {
    use crate::dsl::FilterClusterSortOrder;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00301.1\n",
        "#=GS A1_HUMAN/1-16 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2_HUMAN/1-15 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3_MOUSE/1-14 DE Tax=Mus musculus TaxID=10090\n",
        "A1_HUMAN/1-16 ACDEFGHIKLMNPQRS\n",
        "A2_HUMAN/1-15 ACDEFGHIKLMNPQR-\n",
        "A3_MOUSE/1-14 ACDEFGHIKLMNPQ--\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamB\n",
        "#=GF AC PF00302.1\n",
        "#=GS B1_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS B2_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS B3_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "B1_HUMAN/1-12 WWWWWWWWWWWW\n",
        "B2_HUMAN/1-12 DDDDDDDDDDDD\n",
        "B3_HUMAN/1-12 EEEEEEEEEEEE\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleC\n",
        "#=GF AC PF00303.1\n",
        "#=GS S1_HUMAN/1-10 DE Tax=Homo sapiens TaxID=9606\n",
        "S1_HUMAN/1-10 KKKKKKKKKK\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleD\n",
        "#=GF AC PF00304.1\n",
        "#=GS S2_HUMAN/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "S2_HUMAN/1-20 VVVVVVVVVVIIIIIIIIII\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleE\n",
        "#=GF AC PF00305.1\n",
        "#=GS S3_MOUSE/1-8 DE Tax=Mus musculus TaxID=10090\n",
        "S3_MOUSE/1-8  GGGGGGGG\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("cluster_sort_parity.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    let human_bm = service.evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606")?)?;
    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;

    let cluster_sorts = [
        FilterClusterSortOrder::ClusterIdAsc,
        FilterClusterSortOrder::MatchedMembersDesc,
        FilterClusterSortOrder::MatchedMembersAsc,
        FilterClusterSortOrder::MembersDesc,
        FilterClusterSortOrder::CentroidLenDesc,
        FilterClusterSortOrder::CentroidLenAsc,
    ];

    for bm in [&human_bm, &all_bm] {
        let baseline_all = service.materialize_filtered_cluster_page(
            bm,
            0,
            100,
            FilterClusterSortOrder::ClusterIdAsc,
        );
        for csort in cluster_sorts {
            let mut expected = baseline_all.clone();
            expected.sort_by(|a, b| {
                let primary = match csort {
                    FilterClusterSortOrder::ClusterIdAsc => a.cluster_id.cmp(&b.cluster_id),
                    FilterClusterSortOrder::MatchedMembersDesc => {
                        b.matched_member_count.cmp(&a.matched_member_count)
                    }
                    FilterClusterSortOrder::MatchedMembersAsc => {
                        a.matched_member_count.cmp(&b.matched_member_count)
                    }
                    FilterClusterSortOrder::MembersDesc => b.member_count.cmp(&a.member_count),
                    FilterClusterSortOrder::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
                    FilterClusterSortOrder::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
                };
                primary.then_with(|| a.cluster_id.cmp(&b.cluster_id))
            });

            for &(offset, limit) in &[(0u64, 10u16), (0, 2), (1, 2), (2, 5), (0, 0), (10, 3)] {
                let actual = service.materialize_filtered_cluster_page(bm, offset, limit, csort);
                let start = usize::try_from(offset).unwrap().min(expected.len());
                let end = start.saturating_add(usize::from(limit)).min(expected.len());
                let actual_pairs: Vec<(u32, u32)> = actual
                    .iter()
                    .map(|r| (r.cluster_id, r.matched_member_count))
                    .collect();
                let expected_pairs: Vec<(u32, u32)> = expected[start..end]
                    .iter()
                    .map(|r| (r.cluster_id, r.matched_member_count))
                    .collect();
                assert_eq!(
                    actual_pairs, expected_pairs,
                    "Cluster sort parity mismatch for csort={csort:?}, offset={offset}, limit={limit}"
                );
            }
        }
    }

    Ok(())
}

#[test]
fn test_topk_u64_selector_merge_associativity_and_parity() {
    use pvault_core::sort::TopKU64Selector;

    let mut seq_sel = TopKU64Selector::with_capacity(16);
    let mut part_a = TopKU64Selector::with_capacity(16);
    let mut part_b = TopKU64Selector::with_capacity(16);
    let mut part_c = TopKU64Selector::with_capacity(16);

    for raw_id in 0..600_u32 {
        let primary = ((raw_id.wrapping_mul(2_654_435_761)) >> 24) % 37;
        seq_sel.push(primary, raw_id);
        match raw_id % 3 {
            0 => part_a.push(primary, raw_id),
            1 => part_b.push(primary, raw_id),
            _ => part_c.push(primary, raw_id),
        }
    }

    let merged = part_a.merge(part_b).merge(part_c);
    assert_eq!(
        seq_sel.clone().into_page(0, 16),
        merged.clone().into_page(0, 16)
    );
    assert_eq!(
        seq_sel.into_id_sorted_usize_vec(),
        merged.into_id_sorted_usize_vec()
    );
}

#[test]
fn test_exact_motif_candidate_budget_guard_and_len_soa_fusion() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, MAX_EXACT_MOTIF_CANDIDATES, MAX_EXACT_MOTIF_DELTA_CANDIDATES};
    use pvault_core::biophysics::eval_u16_range_mask64;
    use pvault_core::search::PrositePattern;

    // 1. Verify 64-wide u16 range mask helper across full 64-element and tail slices
    let lens: Vec<u16> = (50..130).collect();
    let mask64 = eval_u16_range_mask64(&lens[..64], 60, 75);
    assert_eq!(mask64.count_ones(), 16);
    for (bit, &len_val) in lens.iter().enumerate().take(64) {
        let in_range = ((mask64 >> bit) & 1) != 0;
        assert_eq!(in_range, (60..=75).contains(&len_val));
    }
    let tail_mask = eval_u16_range_mask64(&lens[64..], 114, 125);
    assert_eq!(tail_mask.count_ones(), 12);

    // 2. Verify fast-error candidate guard rejects oversized unanchored candidate sets
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TestBudgetFam\n",
        "#=GF AC PF00099.1\n",
        "P99901/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P99902/1-20 AADEFGHIKLMAPQRSAVWL\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("budget_test.pvault");
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);
    let pat = PrositePattern::compile("N-x-[ST]")?;
    crate::dsl::eval::fused::motif_eval::enforce_exact_motif_candidate_budget(
        MAX_EXACT_MOTIF_DELTA_CANDIDATES,
        MAX_EXACT_MOTIF_DELTA_CANDIDATES,
    )
    .expect("exact delta boundary must be accepted");
    let err_delta = crate::dsl::eval::fused::motif_eval::enforce_exact_motif_candidate_budget(
        MAX_EXACT_MOTIF_DELTA_CANDIDATES + 1,
        MAX_EXACT_MOTIF_DELTA_CANDIDATES + 1,
    )
    .expect_err("oversized delta candidate set must fail fast");
    let msg_delta = err_delta.to_string();
    assert!(
        msg_delta.contains("exceeding the interactive exact-member budget")
            && msg_delta.contains("is_centroid = true"),
        "unexpected error message: {msg_delta}"
    );
    crate::dsl::eval::fused::motif_eval::enforce_exact_motif_candidate_budget(
        MAX_EXACT_MOTIF_CANDIDATES,
        0,
    )
    .expect("up to MAX_EXACT_MOTIF_CANDIDATES centroid/singleton candidates must be accepted when delta_cands == 0");
    let err_total = crate::dsl::eval::fused::motif_eval::enforce_exact_motif_candidate_budget(
        MAX_EXACT_MOTIF_CANDIDATES + 1,
        0,
    )
    .expect_err("oversized total candidate set must fail fast");
    assert!(
        err_total
            .to_string()
            .contains("exceeding the interactive exact-member budget")
    );
    let _ = &pat;

    // 3. Verify fused seq_len_bounds + SoaBiophysView scan matches separate evaluation
    let separate_len = service.evaluate_filter_expr(&FilterExpr::parse("len = 4..30")?)?;
    let separate_biophys =
        service.evaluate_filter_expr(&FilterExpr::parse("cys >= 0 AND gravy < 5.0")?)?;
    let fused = service.evaluate_filter_expr(&FilterExpr::parse(
        "cys >= 0 AND gravy < 5.0 AND len = 4..30",
    )?)?;
    assert_eq!(fused, &separate_len & &separate_biophys);

    Ok(())
}

#[test]
fn test_rm79_motif_biophysics_and_swar_oracle_parity() -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;
    use pvault_core::search::PrositePattern;

    let rm79_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam1\n",
        "#=GF AC PF09901.1\n",
        "P90001/1-24 MIVLDAAKRRWWWWYYYYACDEFG\n",
        "P90002/1-24 MIVLEAARKKWWWWYYYYACDEFG\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam2\n",
        "#=GF AC PF09902.1\n",
        "P90003/1-20 LIVFWAVILLIVFWAVILLI\n",
        "P90004/1-20 WWWWWAVILWWWWWAVILWW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam3\n",
        "#=GF AC PF09903.1\n",
        "P90005/1-12 MAAAAAAAAKRR\n",
        "//\n",
    );
    let mut rm79_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(rm79_sto.as_bytes()), |c| {
        rm79_writer.add_cluster(c)
    })?;
    let tmp = tempfile::tempdir()?;
    let rm79_path = tmp.path().join("rm79_parity.pvault");
    rm79_writer.finish(&rm79_path)?;
    let rm79_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&rm79_path)?)?);
    let rm79_service = VaultService::new(Arc::clone(&rm79_reader));
    let raw_seqs: [&[u8]; 5] = [
        b"MIVLDAAKRRWWWWYYYYACDEFG",
        b"MIVLEAARKKWWWWYYYYACDEFG",
        b"LIVFWAVILLIVFWAVILLI",
        b"WWWWWAVILWWWWWAVILWW",
        b"MAAAAAAAAKRR",
    ];

    for motif_raw in [
        "[LIVM]-x(2)-[DE]-x(3)-[RK]",
        "[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)",
        "<M-x(8,10)-[RK](2)>",
        "W(4)-Y(4)",
        "[DE]-x-[RK]",
    ] {
        let pat = PrositePattern::compile(motif_raw)?;
        let mut oracle_bm = roaring::RoaringBitmap::new();
        for (idx, seq) in raw_seqs.iter().enumerate() {
            let residues: Vec<Residue> =
                seq.iter().filter_map(|&b| Residue::from_ascii(b)).collect();
            if pat.is_match(&residues) {
                oracle_bm.insert(u32::try_from(idx).unwrap());
            }
        }
        let dsl_str = format!("motif = '{motif_raw}'");
        let actual_bm = rm79_service.evaluate_filter_expr(&FilterExpr::parse(&dsl_str)?)?;
        assert_eq!(
            actual_bm, oracle_bm,
            "RM-79 motif bitmap mismatch against brute-force oracle for {motif_raw}"
        );
    }

    Ok(())
}

#[test]
fn test_p3d_join_uniprot_pipe_prefixes_and_structure_sources_breakdown() -> anyhow::Result<()> {
    use crate::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, P3dChainId, ResidueSpan, StructureSource};

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID PipeJoinFam\n",
        "#=GF AC PF09999.1\n",
        "sp|A0A0K2RVI7|9A024_PARPR ACDEFGHIKLMNPQRSTVWY\n",
        "tr|Q9Y6K9|IKKG_HUMAN      ACDEFGHIKLMNPQRSTVWF\n",
        "//\n",
    );
    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("sprot.pvault");
    let p3d_path = tmp.path().join("structures.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let seq0 = SeqId::new(0).unwrap();
    let seq1 = SeqId::new(1).unwrap();
    let seq0_residues = pvault_reader.decode_sequence(seq0)?;
    let seq1_residues = pvault_reader.decode_sequence(seq1)?;

    let ens0 = build_test_ensemble(&seq0_residues, 0.20)?;
    let ens1 = build_test_ensemble(&seq1_residues, 0.15)?;
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(seq0_residues.len())?).unwrap(),
    );

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "A0A0K2RVI7".to_owned(),
        secondary_accession: Some("9A024_PARPR".to_owned()),
        description: "AlphaFold chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_residues.clone(),
        span,
        resolution: None,
        source: StructureSource::AlphaFoldDb,
        mean_plddt: 91,
        states_3di: extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_residues)?),
        state0_frame: ens0.state0,
        variants: Vec::new(),
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q9Y6K9".to_owned(),
        secondary_accession: Some("IKKG_HUMAN".to_owned()),
        description: "PDB chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq1_residues.clone(),
        span,
        resolution: ExperimentalResolution::from_hundredths(190),
        source: StructureSource::Experimental,
        mean_plddt: 96,
        states_3di: extract_3di_sequence(&ens1.state0.reconstruct_full(&seq1_residues)?),
        state0_frame: ens1.state0,
        variants: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);

    // Verify cross-table join resolves both sp|<acc>|<entry_name> and tr|<acc>|<entry_name>
    let filter_3d = service
        .filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some("has_3d = true"))?)?;
    assert_eq!(filter_3d.summary.matched_seq_count, 2);
    assert!(filter_3d.bitmap.contains(0));
    assert!(filter_3d.bitmap.contains(1));

    let res0 =
        service.resolve_sequence_ensemble_3d(seq0, &seq0_residues, DEFAULT_HINGE_AMPLITUDE_RAD)?;
    assert_eq!(
        res0.source,
        EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(0).unwrap()
        }
    );

    let overview = service.vault_overview();
    assert_eq!(overview.structure_sources.len(), 2);
    assert_eq!(overview.structure_sources[0].source_id, "pdb100");
    assert_eq!(overview.structure_sources[0].chain_count, 1);
    assert_eq!(overview.structure_sources[1].source_id, "afdb_swissprot");
    assert_eq!(overview.structure_sources[1].chain_count, 1);

    Ok(())
}

#[test]
fn test_companion_pvtax_clade_predicates_and_superkingdom_summary() -> anyhow::Result<()> {
    use pvault_core::types::ProvenancePreset;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2\t|\t1\t|\tsuperkingdom\t|\n\
         562\t|\t2\t|\tspecies\t|\n\
         83333\t|\t562\t|\tstrain\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         40674\t|\t2759\t|\tclass\t|\n\
         9606\t|\t40674\t|\tspecies\t|\n\
         10090\t|\t40674\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
         83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
         10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
    )?;

    let pvtax_path = tmp.path().join("tax.pvtax");
    let source = TaxonomyInputSource::detect(&taxdump_dir)?;
    TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01")?;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID CladeFam\n",
        "#=GF AC PF00123.1\n",
        "#=GS SEQ_HUMAN DE Human TaxID=9606\n",
        "#=GS SEQ_MOUSE DE Mouse TaxID=10090\n",
        "#=GS SEQ_ECOLI DE EcoliK12 TaxID=83333\n",
        "SEQ_HUMAN ACDEFGHIKLMNPQRSTVWY\n",
        "SEQ_MOUSE ACDEFGHIKLMNPQRSTVWF\n",
        "SEQ_ECOLI ACDEFGHIKLMNPQRSTVWA\n",
        "//\n",
    );
    let pvault_path = tmp.path().join("clade_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(tmp.path());
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    // VaultReader::open auto-discovers `tax.pvtax` in `tmp.path()`
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let service = VaultService::new(reader);

    let overview = service.vault_overview();
    let tax_prov = overview
        .companion_taxonomy_provenance
        .expect("companion tax.pvtax provenance must be present");
    assert_eq!(tax_prov.preset, ProvenancePreset::NcbiTaxonomy);
    assert_eq!(tax_prov.release_version, "2026_01");

    // `clade = 'Mammalia'` and `clade_id = 40674` match seq 0 (9606) and seq 1 (10090)
    let mam_by_name = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(
        Some("clade = 'Mammalia'"),
    )?)?;
    assert_eq!(mam_by_name.bitmap.iter().collect::<Vec<_>>(), vec![0, 1]);
    let mam_by_id = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(
        Some("clade_id = 40674"),
    )?)?;
    assert_eq!(mam_by_id.bitmap, mam_by_name.bitmap);

    // `clade = 'Bacteria'` matches seq 2 (83333 E. coli K-12)
    let bac = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(
        "clade = 'Bacteria'",
    ))?)?;
    assert_eq!(bac.bitmap.iter().collect::<Vec<_>>(), vec![2]);

    // Unconstrained filter summary reports `top_superkingdoms` (Eukaryota: 2, Bacteria: 1)
    let all_rep = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(None)?)?;
    assert_eq!(all_rep.summary.top_superkingdoms.len(), 2);
    assert_eq!(all_rep.summary.top_superkingdoms[0].tax_id, 2759);
    assert_eq!(
        all_rep.summary.top_superkingdoms[0].taxon_label,
        "Eukaryota"
    );
    assert_eq!(all_rep.summary.top_superkingdoms[0].count, 2);
    assert_eq!(all_rep.summary.top_superkingdoms[1].tax_id, 2);
    assert_eq!(all_rep.summary.top_superkingdoms[1].taxon_label, "Bacteria");
    assert_eq!(all_rep.summary.top_superkingdoms[1].count, 1);

    Ok(())
}

#[test]
fn test_centroid_subset_cluster_count_fastpath_and_non_run_bitmaps() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00001.1\n",
        "A1_HUMAN/1-12  ACDEFGHIKLMN\n",
        "A2_HUMAN/1-12  ACDEFGHIKLMP\n",
        "A3_MOUSE/1-12  ACDEFGHIKLMQ\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00002.1\n",
        "B1_HUMAN/1-12  WVPQRSTVWYAC\n",
        "B2_ECOLI/1-12  WVPQRSTVWYAD\n",
        "//\n",
    );

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("centroid_fastpath.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));

    let centroid_spec = MetadataFilterSpec::parse_where(Some("is_centroid = true AND len >= 10"))?;
    assert!(centroid_spec.expr.is_centroid_subset());
    let centroid_rep = service.filter_metadata_with_summary(&centroid_spec)?;
    assert_eq!(centroid_rep.summary.matched_seq_count, 2);
    assert_eq!(
        centroid_rep.summary.matched_cluster_count,
        reader.count_clusters_for_bitmap(&centroid_rep.bitmap)
    );
    assert!(!centroid_rep.bitmap.clone().remove_run_compression());

    let motif_centroid_spec =
        MetadataFilterSpec::parse_where(Some("is_centroid = true AND motif = 'A-C-D'"))?;
    assert!(motif_centroid_spec.expr.is_centroid_subset());
    let motif_rep = service.filter_metadata_with_summary(&motif_centroid_spec)?;
    assert_eq!(motif_rep.summary.matched_seq_count, 1);
    assert_eq!(motif_rep.summary.matched_cluster_count, 1);

    let non_centroid_spec = MetadataFilterSpec::parse_where(Some("len >= 10"))?;
    assert!(!non_centroid_spec.expr.is_centroid_subset());
    let all_rep = service.filter_metadata_with_summary(&non_centroid_spec)?;
    assert_eq!(all_rep.summary.matched_seq_count, 5);
    assert_eq!(all_rep.summary.matched_cluster_count, 2);
    assert!(!all_rep.bitmap.clone().remove_run_compression());

    Ok(())
}

#[test]
fn test_high_cardinality_cluster_size_singleton_pruning_and_precomputed_cluster_count()
-> anyhow::Result<()> {
    use crate::reader::SingletonScanPolicy;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n2\t|\t1\t|\tsuperkingdom\t|\n562\t|\t2\t|\tspecies\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n9606\t|\t2759\t|\tspecies\t|\n10090\t|\t2759\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
    )?;
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump_dir)?,
        &tmp.path().join("tax.pvtax"),
        "2026_01",
    )?;

    let sto = "# STOCKHOLM 1.0\n#=GF ID FamFive\n#=GF AC PF00010.1\n\
        #=GS F1 DE TaxID=9606\n#=GS F2 DE TaxID=9606\n#=GS F3 DE TaxID=9606\n#=GS F4 DE TaxID=10090\n#=GS F5 DE TaxID=562\n\
        F1 ACDEFGHIKLMN\nF2 ACDEFGHIKLMP\nF3 ACDEFGHIKLMQ\nF4 ACDEFGHIKLMR\nF5 ACDEFGHIKLMS\n//\n\
        # STOCKHOLM 1.0\n#=GF ID FamTwo\n#=GF AC PF00020.1\n#=GS T1 DE TaxID=9606\n#=GS T2 DE TaxID=562\n\
        T1 WVPQRSTVWYAC\nT2 WVPQRSTVWYAD\n//\n\
        # STOCKHOLM 1.0\n#=GF ID SingOne\n#=GF AC PF00030.1\n#=GS S1 DE TaxID=10090\nS1 MNPQRSTVWYAC\n//\n\
        # STOCKHOLM 1.0\n#=GF ID SingTwo\n#=GF AC PF00040.1\n#=GS S2 DE TaxID=562\nS2 HIKLMNPQRSTV\n//\n";

    let pvault_path = tmp.path().join("cluster_opt.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(tmp.path());
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    assert_eq!(reader.index_view().header().num_clusters, 4);
    assert_eq!(reader.index_view().header().num_multi_clusters, 2);

    let out_inc = reader.filter_by_cluster_predicate_with_policy_opt(
        None,
        SingletonScanPolicy::IncludeSingletons,
        |_cid, cmeta| cmeta.member_count >= 2,
    );
    let out_skip = reader.filter_by_cluster_predicate_with_policy_opt(
        None,
        SingletonScanPolicy::SkipSingletons,
        |_cid, cmeta| cmeta.member_count >= 2,
    );
    assert_eq!(out_skip.bitmap, out_inc.bitmap);
    assert_eq!(out_skip.matched_cluster_count, 2);
    assert_eq!(
        out_skip.matched_cluster_count,
        reader.count_clusters_for_bitmap(&out_skip.bitmap)
    );

    let service = VaultService::new(Arc::clone(&reader));
    for (q, expected_seqs, expected_clusters) in [
        ("cluster_size >= 5", 5, 1),
        ("cluster_size >= 2", 7, 2),
        ("cluster_size = 1", 2, 2),
        ("cluster_size >= 2 AND pct_id >= 50", 7, 2),
    ] {
        let rep =
            service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(q))?)?;
        assert_eq!(rep.summary.matched_seq_count, expected_seqs);
        assert_eq!(rep.summary.matched_cluster_count, expected_clusters);
        assert_eq!(
            rep.summary.matched_cluster_count,
            reader.count_clusters_for_bitmap(&rep.bitmap)
        );
        assert!(!rep.bitmap.clone().remove_run_compression());
    }

    let ge5_rep = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(
        "cluster_size >= 5",
    ))?)?;
    assert_eq!(ge5_rep.summary.top_superkingdoms.len(), 2);
    assert_eq!(ge5_rep.summary.top_superkingdoms[0].tax_id, 2759);
    assert_eq!(ge5_rep.summary.top_superkingdoms[0].count, 4);
    assert_eq!(ge5_rep.summary.top_superkingdoms[1].tax_id, 2);
    assert_eq!(ge5_rep.summary.top_superkingdoms[1].count, 1);

    Ok(())
}
