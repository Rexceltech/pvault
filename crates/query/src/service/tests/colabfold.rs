//! `VaultCatalog<S>`, `VaultTargetQuery`, and `ColabFold` (`uniref30 + env_db`) auto-discovery tests (`pvault_query::service::tests::colabfold`).

use super::*;

#[test]
fn test_vault_target_query_classification_and_catalog_resolution() -> anyhow::Result<()> {
    assert_eq!(VaultTargetQuery::parse(None), VaultTargetQuery::Default);
    assert_eq!(
        VaultTargetQuery::parse(Some("  ")),
        VaultTargetQuery::Default
    );
    assert_eq!(
        VaultTargetQuery::parse(Some("default")),
        VaultTargetQuery::Default
    );
    assert_eq!(
        VaultTargetQuery::parse(Some("ALL")),
        VaultTargetQuery::AllLoaded
    );
    assert_eq!(
        VaultTargetQuery::parse(Some("pfam_a_seed")),
        VaultTargetQuery::PfamTierAlias {
            raw_alias: "pfam_a_seed",
            parent_vault: "pfam_a.pvault",
            tier: pvault_core::types::PfamTier::Seed,
        }
    );
    assert_eq!(
        VaultTargetQuery::parse(Some("uniref30")),
        VaultTargetQuery::Named("uniref30")
    );
    assert_eq!(
        VaultTargetQuery::parse(Some("uniref30,env_db")),
        VaultTargetQuery::CommaSeparated("uniref30,env_db")
    );

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID CatFam\n",
        "#=GF AC PF00500.1\n",
        "U1_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let uniref_path = tmp.path().join("uniref30_2302.pvault");
    let env_path = tmp.path().join("colabfold_envdb_202108.pvault");

    for path in [&uniref_path, &env_path] {
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(path)?;
    }

    let svc_u = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &uniref_path,
    )?)?));
    let svc_e = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &env_path,
    )?)?));

    let mut catalog = VaultCatalog::new("uniref30_2302", svc_u.clone());
    catalog.insert_named_vault("uniref30_2302", svc_u);
    catalog.insert_named_vault("colabfold_envdb_202108", svc_e);
    catalog.insert_vault_group(
        "colabfold",
        vec![
            "uniref30_2302".to_owned(),
            "colabfold_envdb_202108".to_owned(),
        ],
    );

    // Configured `colabfold` group resolves both vaults with AlwaysTagVaultName
    let resolved_cf = catalog.resolve_targets(Some("colabfold"))?;
    assert_eq!(resolved_cf.len(), 2);
    assert_eq!(
        resolved_cf.provenance_policy,
        VaultProvenancePolicy::AlwaysTagVaultName
    );

    // Single concrete vault resolves with OmitWhenSingleVault when configured
    let resolved_single = catalog
        .resolve_targets(Some("uniref30_2302"))?
        .with_provenance_policy(VaultProvenancePolicy::OmitWhenSingleVault);
    assert_eq!(resolved_single.len(), 1);
    assert_eq!(
        resolved_single.provenance_policy,
        VaultProvenancePolicy::OmitWhenSingleVault
    );

    // Explicit CSV resolves both with AlwaysTagVaultName and deduplicates repeated entries
    let resolved_csv =
        catalog.resolve_targets(Some("uniref30_2302,colabfold_envdb_202108,uniref30_2302"))?;
    assert_eq!(resolved_csv.len(), 2);
    assert_eq!(
        resolved_csv.provenance_policy,
        VaultProvenancePolicy::AlwaysTagVaultName
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end verification of unified .p3d source/license columns, zero-redecode merge-3d, multi-hit accession ranking, per-chain PDB REMARK 800 provenance, standalone 1D license fallback, and INV-P3D-JOIN-COUPLED"
)]
fn test_unified_3d_source_license_merge_ranking_and_coupled_join() -> anyhow::Result<()> {
    use pvault_core::types::{
        CanonicalSpan0, DatasetProvenance, ExperimentalResolution, LicenseKind, ProvenancePreset,
        RawSoaStructure3dHeader, SoaStructure3dView, StructureSource,
    };
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, merge_p3d_vaults};
    use pvault_storage::p3d::{
        ChainLookupQuery, P3dChainInput, StructureVaultReader, StructureVaultWriter,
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

    // 2. Verify RawSoaStructure3dHeader 128-byte PV3DSOA4 layout and fail-closed PV3DSOA3/PV3DSOA2 rejection
    {
        #[repr(C, align(64))]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Block64([u8; 64]);

        assert_eq!(core::mem::size_of::<RawSoaStructure3dHeader>(), 128);
        assert_eq!(
            core::mem::offset_of!(RawSoaStructure3dHeader, release_date_offset),
            40
        );
        assert_eq!(
            core::mem::offset_of!(RawSoaStructure3dHeader, license_col_offset),
            48
        );
        let (v7_hdr, v7_total_u64) =
            RawSoaStructure3dHeader::build_checked(2, 0, 0, 0, 0, 0).expect("PV3DSOA4 layout");
        let v7_total = usize::try_from(v7_total_u64)?;
        let mut v7_blocks = vec![Block64([0u8; 64]); v7_total / 64];
        let v7_buf: &mut [u8] = bytemuck::cast_slice_mut(&mut v7_blocks);
        v7_buf[..128].copy_from_slice(bytemuck::bytes_of(&v7_hdr));
        let src_off = usize::try_from(v7_hdr.u8_cols_offset)? + 2 * 64;
        let lic_off = usize::try_from(v7_hdr.license_col_offset)?;
        v7_buf[src_off] = StructureSource::WwPdb.as_u8();
        v7_buf[src_off + 1] = StructureSource::AlphaFold3.as_u8();
        v7_buf[lic_off] = LicenseKind::Cc0PublicDomain.as_u8();
        v7_buf[lic_off + 1] = LicenseKind::NonCommercialRestricted.as_u8();
        let v7_soa = SoaStructure3dView::from_bytes(v7_buf, 2).expect("valid PV3DSOA4");
        assert!(v7_soa.has_explicit_license_column());
        assert_eq!(v7_soa.license_kind(0), Some(LicenseKind::Cc0PublicDomain));
        assert_eq!(
            v7_soa.license_kind(1),
            Some(LicenseKind::NonCommercialRestricted)
        );
        assert_eq!(v7_soa.release_date(0), None);
        // Retired PV3DSOA3 and PV3DSOA2 headers fail closed cleanly
        for legacy_magic in [
            pvault_core::types::PV3D_SOA_LEGACY_V3_MAGIC,
            pvault_core::types::PV3D_SOA_LEGACY_V2_MAGIC,
        ] {
            v7_buf[..8].copy_from_slice(&legacy_magic);
            assert!(SoaStructure3dView::from_bytes(v7_buf, 2).is_none());
        }
    }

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
    let span = CanonicalSpan0::from_raw(0, u16::try_from(seq_residues.len())?).unwrap();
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
            col0_quality_q: 95,
            col1_worst_quality_q: 90,
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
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
            col0_quality_q: 40,
            col1_worst_quality_q: 48,
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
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
            col0_quality_q: 92,
            col1_worst_quality_q: 86,
            states_3di,
            state0_frame: ens.state0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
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
    assert_eq!(resolved_match.mean_plddt, None);
    assert_eq!(resolved_match.mean_b_factor, Some(20.0));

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

    // 9. Verify bare per-protein Boolean algebra vs. explicit `chain(...)` same-chain existential
    // (`INV-DSL-CHAIN-SCOPE-1`) and umbrella sets:
    // P00533 (seq 0) has Chain 0 = (AfdbSwissProt, CC-BY-4.0, plddt=95) and Chain 1 = (WwPdb, CC0-1.0, b_factor=20).
    // - Bare per-protein `source = 'pdb100' AND plddt >= 92` MATCHES seq 0 (has both a PDB chain and a plddt>=92 chain).
    // - Explicit `chain(source = 'pdb100' AND plddt >= 92)` MUST NOT match (no single chain satisfies both).
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("source = 'pdb100' AND plddt >= 92")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("license = 'cc0' AND plddt >= 92")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "seq_id = 0 AND source = 'pdb100' AND plddt >= 92"
            )?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "chain(source = 'pdb100' AND plddt >= 92)"
            )?)?
            .is_empty()
    );
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "chain(license = 'cc0' AND plddt >= 92)"
            )?)?
            .is_empty()
    );
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "seq_id = 0 AND chain(source = 'pdb100' AND plddt >= 92)"
            )?)?
            .is_empty()
    );

    // Coupled on the same chain MUST match both bare and inside `chain(...)`!
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "chain(source = 'pdb100' AND license = 'cc0' AND b_factor <= 25.0)"
            )?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        service
            .evaluate_filter_expr(&FilterExpr::parse(
                "source = 'pdb100' AND license = 'cc0' AND b_factor <= 25.0"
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
