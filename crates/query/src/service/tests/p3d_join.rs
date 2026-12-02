//! `.p3d` structure sidecar cross-table join, 5-bit motif bridge, and license/source merge tests (`pvault_query::service::tests::p3d_join`).

use super::*;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies J2 UniRef100_* monotonic cursor join and J3 cached-join cost model + multi-chain equivalence across >256 .p3d chains"
)]
fn test_j2_j3_large_p3d_cached_join_and_cost_model_equivalence() -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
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
    let span = CanonicalSpan0::from_raw(0, u16::try_from(seq0_residues.len())?).unwrap();
    let states_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_residues)?);

    // Build >256 .p3d chains (270 chains) so `is_large_proteome_p3d` (>256) activates `P3dJoinIndex`.
    // Include a multi-chain sequence (P00001_HUMAN linked via secondary accession to both chain 1 and chain 269)
    // where chain 1 is AfdbSwissProt (plddt=95, min_plddt=90, res=3.0A) and chain 269 is WwPdb (b_factor=20.0A^2, max_b_factor=24.0A^2, res=1.5A).
    let mut p3d_writer = StructureVaultWriter::new();
    for i in 0..269u32 {
        let is_high_plddt = i % 3 != 0;
        let is_exp = i % 4 == 0;
        let res_hundredths = if i == 1 { 300 } else { 180 };
        let (col0_quality_q, col1_worst_quality_q) = if is_exp {
            (40, 48)
        } else if i == 1 {
            (95, 90)
        } else if is_high_plddt {
            (90, 85)
        } else {
            (65, 55)
        };
        p3d_writer.add_chain(P3dChainInput {
            accession: format!("P{i:05}"),
            secondary_accession: Some(format!("P{i:05}_HUMAN")),
            description: format!("Chain {i}"),
            tax_id: TaxId::new(9606),
            residues: seq0_residues.clone(),
            span,
            resolution: ExperimentalResolution::from_hundredths(res_hundredths),
            source: if is_exp {
                StructureSource::WwPdb
            } else {
                StructureSource::AfdbSwissProt
            },
            col0_quality_q,
            col1_worst_quality_q,
            states_3di: states_3di.clone(),
            state0_frame: ens0.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: if i == 0 {
                vec![pvault_core::types::CofactorCode::from_hetatm_comp_id("ZN").unwrap()]
            } else {
                Vec::new()
            },
            cofactor_contact_positions: if i == 0 { vec![2, 5] } else { Vec::new() },
        })?;
    }
    // Chain 269 also links to P00001_HUMAN via secondary_accession, with WwPdb b_factor=20.0A^2 (q=40), max_b_factor=24.0A^2 (q=48), resolution=1.50A
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q99999".to_owned(),
        secondary_accession: Some("P00001_HUMAN".to_owned()),
        description: "Second isoform chain for P00001_HUMAN".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(150),
        source: StructureSource::WwPdb,
        col0_quality_q: 40,
        col1_worst_quality_q: 48,
        states_3di,
        state0_frame: ens0.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);

    // 1. Verify J2 cold join index matches all 269 sequences (both UniRef100_P* and P*_HUMAN/1-20)
    let has_3d_bm = service.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(has_3d_bm.len(), 269);

    let cof_zn_bm = service.evaluate_filter_expr(&FilterExpr::parse("cofactor = 'ZN'")?)?;
    assert_eq!(cof_zn_bm.iter().collect::<Vec<_>>(), vec![0]);
    let cof_any_bm = service.evaluate_filter_expr(&FilterExpr::parse("cofactor = '*'")?)?;
    assert_eq!(cof_any_bm.iter().collect::<Vec<_>>(), vec![0]);
    // Under Option A (`INV-DSL-CHAIN-SCOPE-1`), bare `cofactor != '*'` == `NOT (cofactor = '*')`
    // over the full 300-sequence protein universe (299 = 300 - 1, including the 31 `has_3d = false` sequences).
    let cof_none_bm = service.evaluate_filter_expr(&FilterExpr::parse("cofactor != '*'")?)?;
    assert_eq!(cof_none_bm.len(), 299);
    assert!(!cof_none_bm.contains(0));
    assert_eq!(
        cof_none_bm,
        service.evaluate_filter_expr(&FilterExpr::parse("NOT (cofactor = '*')")?)?
    );
    let cof_none_with_3d =
        service.evaluate_filter_expr(&FilterExpr::parse("chain(cofactor != '*')")?)?;
    assert_eq!(cof_none_with_3d.len(), 268);
    assert!(!cof_none_with_3d.contains(0));

    // 2. Verify J3 unconstrained bulk path (`has_3d = true AND plddt >= 85`) matches unfused evaluation
    let fused_plddt =
        service.evaluate_filter_expr(&FilterExpr::parse("has_3d = true AND plddt >= 85")?)?;
    let unfused_plddt = service.evaluate_filter_expr(&FilterExpr::parse("plddt >= 85")?)?;
    assert_eq!(fused_plddt, &has_3d_bm & &unfused_plddt);

    // 3. Verify selective path (1 candidate: `seq_id = 1 AND ...`) and bulk path (`has_3d = true AND ...`)
    // uphold `INV-DSL-CHAIN-SCOPE-1` on multi-chain sequence 1 (chain 1: AfdbSwissProt plddt=95, res=3.00A;
    // chain 269: WwPdb b_factor=20.0, res=1.50A):
    // - Bare per-protein `plddt >= 85 AND resolution <= 2.0 AND helix_pct >= 0.0` MUST match sequence 1
    //   in both bulk and selective paths (protein has a plddt>=85 chain AND a resolution<=2.0 chain).
    // - Explicit `chain(plddt >= 85 AND resolution <= 2.0 AND helix_pct >= 0.0)` MUST NOT match sequence 1
    //   (no single chain satisfies both).
    // - Explicit `chain(b_factor <= 25.0 AND max_b_factor <= 30.0 AND resolution <= 2.0 AND source = 'experimental')`
    //   MUST match sequence 1 via chain 269.
    let multi_pred_query =
        "has_3d = true AND plddt >= 85 AND resolution <= 2.0 AND helix_pct >= 0.0";
    let bulk_multi_bm = service.evaluate_filter_expr(&FilterExpr::parse(multi_pred_query)?)?;
    assert!(
        bulk_multi_bm.contains(1),
        "Multi-chain sequence 1 must match bare per-protein split-chain predicates under INV-DSL-CHAIN-SCOPE-1"
    );
    let selective_multi_bm = service.evaluate_filter_expr(&FilterExpr::parse(&format!(
        "seq_id = 1 AND {multi_pred_query}"
    ))?)?;
    assert_eq!(selective_multi_bm.iter().collect::<Vec<_>>(), vec![1]);

    let chain_split_query = "chain(plddt >= 85 AND resolution <= 2.0 AND helix_pct >= 0.0)";
    let bulk_chain_split_bm =
        service.evaluate_filter_expr(&FilterExpr::parse(chain_split_query)?)?;
    assert!(
        !bulk_chain_split_bm.contains(1),
        "Multi-chain sequence 1 must NOT match split-chain predicates inside chain(...)"
    );
    let selective_chain_split_bm = service.evaluate_filter_expr(&FilterExpr::parse(&format!(
        "seq_id = 1 AND {chain_split_query}"
    ))?)?;
    assert!(selective_chain_split_bm.is_empty());

    let coupled_chain269_query = "chain(b_factor <= 25.0 AND max_b_factor <= 30.0 AND resolution <= 2.0 AND source = 'experimental')";
    let bulk_coupled_bm =
        service.evaluate_filter_expr(&FilterExpr::parse(coupled_chain269_query)?)?;
    assert!(
        bulk_coupled_bm.contains(1),
        "Multi-chain sequence 1 must match when chain 269 satisfies all predicates inside chain(...)"
    );
    let selective_coupled_bm = service.evaluate_filter_expr(&FilterExpr::parse(&format!(
        "seq_id = 1 AND {coupled_chain269_query}"
    ))?)?;
    assert_eq!(selective_coupled_bm.iter().collect::<Vec<_>>(), vec![1]);
    assert!(
        service
            .evaluate_filter_expr(&FilterExpr::parse("seq_id = 0 AND plddt >= 0")?)?
            .is_empty(),
        "Experimental-only sequence 0 must never match predicted plddt predicate"
    );
    let not_plddt_bm = service.evaluate_filter_expr(&FilterExpr::parse("NOT (plddt >= 85)")?)?;
    assert!(
        not_plddt_bm.contains(0),
        "Experimental seq 0 must survive NOT (plddt >= 85)"
    );
    assert!(
        not_plddt_bm.contains(299),
        "Non-3D seq 299 must survive NOT (plddt >= 85)"
    );

    // Compare fused vs pairwise unfused intersection across all sequences (now 100% bit-identical
    // including multi-chain seq 1 under `INV-DSL-CHAIN-SCOPE-1`).
    let p1 = service.evaluate_filter_expr(&FilterExpr::parse("plddt >= 85")?)?;
    let p2 = service.evaluate_filter_expr(&FilterExpr::parse("resolution <= 2.0")?)?;
    let p3 = service.evaluate_filter_expr(&FilterExpr::parse("helix_pct >= 0.0")?)?;
    let uncoupled_intersection = &(&(&has_3d_bm & &p1) & &p2) & &p3;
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
        "cys = 1 AND pi = 3.0..12.0 AND gravy > -5.0 AND pro >= 0 AND a280_01pct >= 0.0 AND fcr = 0.0..1.0 AND max_hydro_19 <= 4.5",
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
    use crate::service::p3djoin_companion_path;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, Residue, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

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
            let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
            let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&residues)?);
            Ok(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: sec.map(str::to_owned),
                description: format!("Chain {acc}"),
                tax_id: TaxId::new(9606),
                residues,
                span,
                resolution: ExperimentalResolution::from_hundredths(180),
                source: StructureSource::AfdbSwissProt,
                col0_quality_q: 92,
                col1_worst_quality_q: 88,
                states_3di,
                state0_frame: ens.state0,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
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
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PV3D_SIDECAR_MAGIC, Residue, SidecarKind,
        StructureSource,
    };
    use pvault_storage::p3d::{
        CrossTableJoinKey, P3dChainInput, StructureVaultReader, StructureVaultWriter,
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
        service.evaluate_filter_expr(&FilterExpr::parse("gene IN ('CDK2', 'EGFR')")?)?;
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
    let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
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
        source: StructureSource::WwPdb,
        col0_quality_q: 40,
        col1_worst_quality_q: 48,
        states_3di: states_3di.clone(),
        state0_frame: ens.state0.clone(),
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "P04637-2".to_owned(),
        secondary_accession: Some("P53_HUMAN".to_owned()),
        description: "Cellular tumor antigen p53 isoform 2 GN=TP53 PE=1".to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(220),
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 82,
        states_3di,
        state0_frame: ens.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let companion_p1d_path = pvault_storage::format::p3d_p1d_companion_path(&p3d_path);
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
    assert_eq!(
        p3d_view.soa_3d().experimental_mean_bfactor_at(0),
        Some(20.0)
    );
    assert_eq!(p3d_view.soa_3d().predicted_mean_plddt_at(0), None);
    assert_eq!(p3d_view.soa_3d().predicted_mean_plddt_at(1), Some(88));
    assert_eq!(p3d_view.soa_3d().experimental_mean_bfactor_at(1), None);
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
fn test_p3d_join_uniprot_pipe_prefixes_and_structure_sources_breakdown() -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, P3dChainId, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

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
    let span = CanonicalSpan0::from_raw(0, u16::try_from(seq0_residues.len())?).unwrap();

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "A0A0K2RVI7".to_owned(),
        secondary_accession: Some("9A024_PARPR".to_owned()),
        description: "AlphaFold chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_residues.clone(),
        span,
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 91,
        col1_worst_quality_q: 86,
        states_3di: extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_residues)?),
        state0_frame: ens0.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q9Y6K9".to_owned(),
        secondary_accession: Some("IKKG_HUMAN".to_owned()),
        description: "PDB chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq1_residues.clone(),
        span,
        resolution: ExperimentalResolution::from_hundredths(190),
        source: StructureSource::WwPdb,
        col0_quality_q: 38,
        col1_worst_quality_q: 46,
        states_3di: extract_3di_sequence(&ens1.state0.reconstruct_full(&seq1_residues)?),
        state0_frame: ens1.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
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

    let res0 = service.resolve_sequence_ensemble_3d(seq0, &seq0_residues)?;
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

fn write_rm104_bidirectional_fixture()
-> anyhow::Result<(tempfile::TempDir, std::path::PathBuf, std::path::PathBuf)> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
    use std::fmt::Write as _;

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID FamSliced\n#=GF AC PF00001.1\n");
    for i in 0..260u32 {
        let _ = writeln!(sto, "P{i:05}_HUMAN/5-24 CDEFGHIKLMNPQRSTVWYA");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID FamUnanchored\n#=GF AC PF00002.1\n");
    sto.push_str("U00001_HUMAN       CDEFGHIKLMNPQRSTVWYA\n");
    sto.push_str("NOMATCH_HUMAN      CDEFGHIKLMNPQRSTVWYC\n");
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID FamNo3d\n#=GF AC PF00003.1\n");
    sto.push_str("NO3D1_HUMAN        MNPQRSTVWYACDEFGHIKL\n");
    sto.push_str("NO3D2_HUMAN        MNPQRSTVWYACDEFGHIKM\n//\n");

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("rm102_104.pvault");
    let p3d_path = tmp.path().join("rm102_104.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let full_30_str = "AAAACDEFGHIKLMNPQRSTVWYAGGGGGG";
    let full_30_res: Vec<Residue> = full_30_str
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ens30 = build_test_ensemble(&full_30_res, 0.15)?;
    let span30 = CanonicalSpan0::from_raw(0, 30).unwrap();
    let states30_3di = extract_3di_sequence(&ens30.state0.reconstruct_full(&full_30_res)?);

    let mut p3d_writer = StructureVaultWriter::new();
    for i in 0..260u32 {
        p3d_writer.add_chain(P3dChainInput {
            accession: format!("P{i:05}"),
            secondary_accession: Some(format!("P{i:05}_HUMAN")),
            description: format!("Full 30-aa chain {i}"),
            tax_id: TaxId::new(9606),
            residues: full_30_res.clone(),
            span: span30,
            resolution: ExperimentalResolution::from_hundredths(180),
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 48,
            states_3di: states30_3di.clone(),
            state0_frame: ens30.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    p3d_writer.add_chain(P3dChainInput {
        accession: "U00001".to_owned(),
        secondary_accession: Some("U00001_HUMAN".to_owned()),
        description: "Full 30-aa chain for unanchored subfragment".to_owned(),
        tax_id: TaxId::new(9606),
        residues: full_30_res,
        span: span30,
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 89,
        col1_worst_quality_q: 82,
        states_3di: states30_3di,
        state0_frame: ens30.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;
    Ok((tmp, pvault_path, p3d_path))
}

#[test]
fn test_rm102_rm104_bidirectional_p3djoin_and_fast_ensemble_resolution() -> anyhow::Result<()> {
    use pvault_core::types::P3dChainId;
    use pvault_storage::p3d::StructureVaultReader;

    let (_tmp, pvault_path, p3d_path) = write_rm104_bidirectional_fixture()?;

    // First service instance builds and saves `<vault>.p3djoin` (`P3DJOIN2`)
    {
        let pv_r = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
        let p3d_r = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);
        let svc = VaultService::new(pv_r).with_structure_vault(p3d_r);
        svc.prewarm_p3d_join_index();
    }
    let sidecar_path = super::p3djoin_companion_path(&pvault_path);
    assert!(
        sidecar_path.exists(),
        "Expected .p3djoin sidecar to be saved"
    );

    // Second service instance loads `<vault>.p3djoin` from disk via Mmap
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_reader);
    service.prewarm_p3d_join_index();

    // 1. Verify `clusters_with_3d`: Cluster 0 and Cluster 1 have 3D, Cluster 2 does not
    assert!(service.cluster_has_3d(ClusterId::new(0).unwrap()));
    assert!(service.cluster_has_3d(ClusterId::new(1).unwrap()));
    assert!(!service.cluster_has_3d(ClusterId::new(2).unwrap()));

    let (bm_has3d, cnt_src) =
        service.evaluate_filter_expr_with_cluster_count(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(bm_has3d.len(), 261);
    assert_eq!(cnt_src, crate::dsl::ClusterCountSource::Precomputed(2));

    let (bm_clusters_of, cnt_clusters_of) = service.evaluate_filter_expr_with_cluster_count(
        &FilterExpr::parse("clusters_of(has_3d = true)")?,
    )?;
    assert_eq!(bm_clusters_of.len(), 262);
    assert_eq!(
        cnt_clusters_of,
        crate::dsl::ClusterCountSource::Precomputed(2)
    );

    // 2. Verify `seq_id_for_p3d_chain` (`~2 ns` O(1) reverse map)
    let p10_sid = pv_reader
        .metadata()
        .lookup_accession("P00010_HUMAN/5-24")
        .unwrap();
    assert_eq!(
        service.seq_id_for_p3d_chain(P3dChainId::new(10).unwrap()),
        Some(p10_sid)
    );
    let u1_sid = pv_reader
        .metadata()
        .lookup_accession("U00001_HUMAN")
        .unwrap();
    assert_eq!(
        service.seq_id_for_p3d_chain(P3dChainId::new(260).unwrap()),
        Some(u1_sid)
    );

    // 3. Verify `resolve_p3d_chain_for_seq` & `resolve_sequence_ensemble_3d` on anchored domain slice (`P00010_HUMAN/5-24`)
    let entry10 = service
        .resolve_p3d_chain_for_seq(p10_sid)
        .expect("anchored join entry");
    assert_eq!(entry10.chain_id, P3dChainId::new(10).unwrap());
    assert_eq!(entry10.chain_start_0based, 4);
    assert_eq!(entry10.chain_atom_len, 20);
    let p10_res = pv_reader.decode_sequence(p10_sid)?;
    let ens10 = service.resolve_sequence_ensemble_3d(p10_sid, &p10_res)?;
    assert_eq!(ens10.full_chain_len, Some(30));
    assert_eq!(ens10.span.unwrap().start().get(), 4);
    assert_eq!(ens10.span.unwrap().len_u16(), 20);

    // 4. Verify `resolve_p3d_chain_for_seq` & `resolve_sequence_ensemble_3d` on subfragment (`U00001_HUMAN`, anchored at build time to `4..24`)
    let entry_u1 = service
        .resolve_p3d_chain_for_seq(u1_sid)
        .expect("anchored subfragment join entry");
    assert!(entry_u1.is_exact_1d_equiv());
    assert_eq!(entry_u1.chain_start_0based, 4);
    assert_eq!(entry_u1.chain_atom_len, 20);
    let u1_res = pv_reader.decode_sequence(u1_sid)?;
    let ens_u1 = service.resolve_sequence_ensemble_3d(u1_sid, &u1_res)?;
    assert_eq!(ens_u1.full_chain_len, Some(30));
    assert_eq!(ens_u1.span.unwrap().start().get(), 4);
    assert_eq!(ens_u1.span.unwrap().len_u16(), 20);

    Ok(())
}

#[test]
fn test_rm45_inline_pdb_cif_3di_query_and_rm46_constellation_triad_filter() -> anyhow::Result<()> {
    use core::num::NonZeroU32;
    use pvault_storage::p3d::StructureVaultReader;

    let (_tmp, pvault_path, p3d_path) = write_rm104_bidirectional_fixture()?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_reader);

    // 1. RM-45: Export both a 20-aa domain slice .pdb (`seq0`) and the full 30-aa chain .pdb (`P00000`),
    // then query `search_3di_by_query_str` directly with the inline PDB!
    let seq0 = SeqId::new(0).unwrap();
    let exported_slice_pdb = service.export_sequence_pdb(seq0, 0)?;
    assert!(exported_slice_pdb.contains("ATOM      1  N  "));

    let limit_10 = NonZeroU32::new(10).unwrap();
    let slice_hits = service.search_3di_by_query_str(&exported_slice_pdb, 50, limit_10)?;
    assert!(
        !slice_hits.is_empty(),
        "Inline 20-aa domain .pdb query must match homologous 30-aa .p3d chains"
    );
    assert!(
        slice_hits[0].tm_score >= 0.65 && slice_hits[0].lddt.unwrap_or(0.0) >= 0.95,
        "20-aa slice against 30-aa chain should have TM-score >= 0.65 (got {}) and lDDT >= 0.95 (got {:?})",
        slice_hits[0].tm_score,
        slice_hits[0].lddt
    );

    let exported_full_pdb = service.export_pdb_by_accession("P00000", 0)?;
    let full_hits = service.search_3di_by_query_str(&exported_full_pdb, 50, limit_10)?;
    assert!(!full_hits.is_empty());
    assert!(
        full_hits[0].tm_score >= 0.98 && full_hits[0].lddt.unwrap_or(0.0) >= 0.98,
        "Full 30-aa self-exported .pdb should have TM-score >= 0.98 (got {}) and lDDT >= 0.98 (got {:?})",
        full_hits[0].tm_score,
        full_hits[0].lddt
    );

    // 2. RM-45 LFI security boundary: passing a local filesystem path string must NOT open the file!
    for forbidden_path in [
        "/etc/passwd",
        "./nonexistent_structure.pdb",
        "../secret.cif",
    ] {
        let err = service
            .search_3di_by_query_str(forbidden_path, 0, limit_10)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("server-side file path loading is disabled")
                || msg.contains("did not match"),
            "Unexpected error message for path '{forbidden_path}': {msg}"
        );
    }

    // 3. RM-46: Measure exact Cβ-Cβ distances in seq 0 ("CDEFGHIKLMNPQRSTVWYA", canonical 5..=24) to construct a known triad
    // Slice-relative 1:2 is rejected with typed OutOfCanonicalSpan; canonical 5:6,6:10 succeeds!
    let slice_rel_err = service
        .measure_3d_geometry(&Geometry3dQuery::new(
            seq0,
            VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:2")?,
        ))
        .expect_err("slice-relative 1:2 on 5..=24 must return OutOfCanonicalSpan");
    assert_eq!(
        slice_rel_err.downcast_ref::<pvault_storage::p3d::GeometryCoordError>(),
        Some(
            &pvault_storage::p3d::GeometryCoordError::OutOfCanonicalSpan {
                requested_1based: 1,
                span_start_1based: 5,
                span_end_1based: 24,
            }
        )
    );
    let geo0 = service.measure_3d_geometry(&Geometry3dQuery::new(
        seq0,
        VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("5:6,6:10")?,
    ))?;
    let d_cd = geo0.pair_distances[0].cb_cb_angstroms;
    let d_dh = geo0.pair_distances[1].cb_cb_angstroms;

    let triad_spec_str = format!(
        "C-D:{:.1}..{:.1}, D-H:{:.1}..{:.1}",
        (d_cd - 0.5).max(0.5),
        d_cd + 0.5,
        (d_dh - 0.5).max(0.5),
        d_dh + 0.5
    );
    let where_triad = format!("seq_id < 10 AND triad = '{triad_spec_str}'");
    let triad_bm = service.evaluate_filter_expr(&FilterExpr::parse(&where_triad)?)?;
    assert_eq!(triad_bm.len(), 10);

    // Impossible distance window should filter out all candidates in Stage 2
    let impossible_where = "seq_id < 10 AND triad = 'C-H:0.1..0.5'";
    let imp_bm = service.evaluate_filter_expr(&FilterExpr::parse(impossible_where)?)?;
    assert!(imp_bm.is_empty());

    // Missing residue type ('W' count is 1, require W-W which needs two 'W' residues) should short-circuit in Stage 1
    let stage1_reject = "seq_id < 10 AND triad = 'W-W:2.0..10.0'";
    let s1_bm = service.evaluate_filter_expr(&FilterExpr::parse(stage1_reject)?)?;
    assert!(s1_bm.is_empty());

    // Batch constellation API returns detailed hit matches
    let batch_res =
        service.measure_3d_constellation_batch(&triad_spec_str, Some("seq_id < 5"), 10)?;
    assert_eq!(batch_res.dto.candidate_seq_count, 5);
    assert_eq!(batch_res.dto.stage1_passed_count, 5);
    assert_eq!(batch_res.dto.matched_seq_count, 5);
    assert_eq!(batch_res.dto.hits.len(), 5);
    assert_eq!(batch_res.dto.hits[0].constellation_matches.len(), 2);

    Ok(())
}

fn build_j6_pipe_prefixed_p3d_fixture(
    p3d_path: &std::path::Path,
) -> anyhow::Result<Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, Residue, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let ens = build_test_ensemble(&residues, 0.18)?;
    let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
    let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&residues)?);

    // Build 265 chains (>256 so `is_large_proteome_p3d` activates `P3dJoinIndex`):
    // - 0..260: `sp|P{i:05}|ENT{i:05}_HUMAN` (even i have `secondary_accession: None` to prove
    //   fallback `ENTRY_SPECIES` extraction directly from pipe primary accession; i == 5 uses `tr|Q00005|TRM00005_HUMAN`).
    // - 260..264: non-pipe `A0A00{k}` chains so bucket sorting interleaves `0x31` ("1TUP_A"), `0x41` ("A0A..."), and `0x73` ("sp|...").
    // - 264: experimental `1TUP_A` (`WwPdb`, `resolution = 1.60 A`, `b_factor = 18.0 A^2`) linked via `secondary_accession = Some("P00001")`.
    let mut writer = StructureVaultWriter::new();
    for i in 0..260u32 {
        let (accession, secondary_accession) = if i == 5 {
            ("tr|Q00005|TRM00005_HUMAN".to_owned(), None)
        } else {
            let entry = format!("ENT{i:05}_HUMAN");
            (format!("sp|P{i:05}|{entry}"), (i % 2 == 1).then_some(entry))
        };
        writer.add_chain(P3dChainInput {
            accession,
            secondary_accession,
            description: format!("AFDB pipe chain {i}"),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: if i % 4 == 0 { 65 } else { 92 },
            col1_worst_quality_q: if i % 4 == 0 { 55 } else { 86 },
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    for k in 0..4u32 {
        writer.add_chain(P3dChainInput {
            accession: format!("A0A00{k}"),
            secondary_accession: None,
            description: format!("Bare TrEMBL {k}"),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span,
            resolution: None,
            source: StructureSource::AfdbProteome,
            col0_quality_q: 88,
            col1_worst_quality_q: 80,
            states_3di: states_3di.clone(),
            state0_frame: ens.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    writer.add_chain(P3dChainInput {
        accession: "1TUP_A".to_owned(),
        secondary_accession: Some("P00001".to_owned()),
        description: "Experimental p53 crystal chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(160),
        source: StructureSource::WwPdb,
        col0_quality_q: 36,
        col1_worst_quality_q: 48,
        states_3di,
        state0_frame: ens.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    writer.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(p3d_path)?,
    )?))
}

fn write_stockholm_vault_from_names(
    pvault_path: &std::path::Path,
    names: &[String],
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    use std::fmt::Write as _;

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID J6JoinFam\n#=GF AC PF29999.1\n");
    for name in names {
        let _ = writeln!(sto, "#=GS {name} DE J6 member TaxID=9606");
    }
    for name in names {
        // Use slightly distinct residues (`Y` -> `F` at tail) so cross-table join relies on accession probes, not `SeqHash64`!
        let _ = writeln!(sto, "{name} ACDEFGHIKLMNPQRSTVWF");
    }
    sto.push_str("//\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(pvault_path)?;
    Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(
        pvault_path,
    )?)?))
}

fn assert_j6_point_and_search_parity(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>,
) -> anyhow::Result<()> {
    use pvault_storage::p3d::CrossTableJoinKey;

    assert!(p3d_reader.contains_join(CrossTableJoinKey::ByAccession("P00000")));
    assert!(p3d_reader.contains_join(CrossTableJoinKey::ByAccession("p00000")));
    assert!(p3d_reader.contains_join(CrossTableJoinKey::ByAccession("Q00005")));
    assert!(!p3d_reader.contains_join(CrossTableJoinKey::ByAccession("P0000")));
    assert_eq!(
        p3d_reader
            .resolve_and_load_chain_by_selector("P00000")?
            .accession,
        "sp|P00000|ENT00000_HUMAN"
    );
    assert_eq!(
        p3d_reader
            .resolve_and_load_chain_by_selector("UniRef100_Q00005")?
            .accession,
        "tr|Q00005|TRM00005_HUMAN"
    );
    // Experimental-first priority for `P00001` selects `1TUP_A`, and `resolve_linked_chains` discovers sibling `sp|P00001|ENT00001_HUMAN`!
    let resolved_p1 = p3d_reader.resolve_and_load_chain_by_selector("P00001")?;
    assert_eq!(resolved_p1.accession, "1TUP_A");
    let linked = p3d_reader.resolve_linked_chains(&resolved_p1, Some("P00001"));
    assert_eq!(linked.len(), 2);
    assert_eq!(linked[0].accession, "1TUP_A");
    assert_eq!(linked[1].accession, "sp|P00001|ENT00001_HUMAN");

    let search_hits = p3d_reader.search_chains_filtered("P0025", Some(85), None, 10);
    assert!(!search_hits.is_empty());
    assert!(
        search_hits
            .iter()
            .all(|h| h.accession.starts_with("sp|P0025") && h.mean_plddt.unwrap_or(0) >= 85)
    );
    Ok(())
}

#[test]
fn test_j6_pipe_prefixed_p3d_accession_joins_and_point_lookup_parity() -> anyhow::Result<()> {
    use crate::service::p3d_join_cache::{P3D_JOIN_VERSION, p3djoin_companion_path};

    let tmp = tempfile::tempdir()?;
    let p3d_path = tmp.path().join("j6_structures.p3d");
    let p3d_reader = build_j6_pipe_prefixed_p3d_fixture(&p3d_path)?;

    // 1. Exclusively `UniRef100_*` vault (models `uniref30_2601`): all 260 pipe-prefixed chains + 4 A0A chains join!
    let mut u100_names: Vec<String> = (0..260u32)
        .map(|i| {
            if i == 5 {
                "UniRef100_Q00005".to_owned()
            } else {
                format!("UniRef100_P{i:05}")
            }
        })
        .collect();
    for k in 0..4u32 {
        u100_names.push(format!("UniRef100_A0A00{k}"));
    }
    u100_names.push("UniRef100_ZZZZ99".to_owned());
    let u100_path = tmp.path().join("j6_u100.pvault");
    let u100_reader = write_stockholm_vault_from_names(&u100_path, &u100_names)?;
    let u100_svc =
        VaultService::new(Arc::clone(&u100_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let u100_has3d = u100_svc.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(u100_has3d.len(), 264);
    assert!(!u100_has3d.contains(264));

    // Verify `P3D_JOIN_VERSION == 5` sidecar persistence & automatic invalidation of `version = 4` sidecars
    let sidecar_path = p3djoin_companion_path(&u100_path);
    let mut raw_sidecar = std::fs::read(&sidecar_path)?;
    assert_eq!(
        u32::from_le_bytes(raw_sidecar[8..12].try_into().unwrap()),
        P3D_JOIN_VERSION
    );
    raw_sidecar[8..12].copy_from_slice(&4u32.to_le_bytes());
    let v4_crc = crc32c::crc32c(&raw_sidecar[..60]);
    raw_sidecar[60..64].copy_from_slice(&v4_crc.to_le_bytes());
    std::fs::write(&sidecar_path, &raw_sidecar)?;
    let u100_rebuilt =
        VaultService::new(Arc::clone(&u100_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    assert_eq!(
        u100_rebuilt
            .evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?
            .len(),
        264
    );
    let refreshed_sidecar = std::fs::read(&sidecar_path)?;
    assert_eq!(
        u32::from_le_bytes(refreshed_sidecar[8..12].try_into().unwrap()),
        P3D_JOIN_VERSION
    );

    // 2. Mixed `sp|...|`, `tr|...|`, and Pfam `ENTRY_SPECIES/1-20` vault (models `sprot2503` + `pfam_a`),
    //    including `secondary_accession == None` (`ENT00000_HUMAN/1-20` & `TRM00005_HUMAN/1-20`) and multi-chain `P00001` (`1TUP_A` + `sp|P00001|...`)!
    let mixed_names = vec![
        "ENT00000_HUMAN/1-20".to_owned(),
        "sp|P00001|ENT00001_HUMAN".to_owned(),
        "tr|Q00005|TRM00005_HUMAN".to_owned(),
        "TRM00005_HUMAN/1-20".to_owned(),
        "sp|P99999|UNMATCHED_HUMAN".to_owned(),
    ];
    let mixed_path = tmp.path().join("j6_mixed.pvault");
    let mixed_reader = write_stockholm_vault_from_names(&mixed_path, &mixed_names)?;
    let mixed_svc = VaultService::new(mixed_reader).with_structure_vault(Arc::clone(&p3d_reader));
    assert_eq!(
        mixed_svc
            .evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        mixed_svc
            .evaluate_filter_expr(&FilterExpr::parse("b_factor <= 20.0")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        mixed_svc
            .evaluate_filter_expr(&FilterExpr::parse("seq_id = 1 AND plddt >= 90")?)?
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
    // `1TUP_A` must NOT false-join a bare `"1TUP"` sequence (`1HHB_A` guard)!
    let guard_path = tmp.path().join("j6_pdb_guard.pvault");
    let guard_reader = write_stockholm_vault_from_names(
        &guard_path,
        &["1TUP".to_owned(), "UniRef100_1TUP".to_owned()],
    )?;
    let guard_svc = VaultService::new(guard_reader).with_structure_vault(Arc::clone(&p3d_reader));
    assert!(
        guard_svc
            .evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?
            .is_empty()
    );

    assert_j6_point_and_search_parity(&p3d_reader)
}

struct Wave2TestChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    span_start: u16,
    residues: Vec<Residue>,
    source: pvault_core::types::StructureSource,
    res_hundredths: Option<u16>,
    quality_q: u8,
}

fn push_wave2_test_chain(
    writer: &mut pvault_storage::p3d::StructureVaultWriter,
    spec: Wave2TestChainSpec<'_>,
) -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution};
    use pvault_storage::p3d::P3dChainInput;

    let ens = build_test_ensemble(&spec.residues, 0.15)?;
    let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(&spec.residues)?);
    let span =
        CanonicalSpan0::from_raw(spec.span_start, u16::try_from(spec.residues.len())?).unwrap();
    writer.add_chain(P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Wave 2 chain {}", spec.acc),
        tax_id: TaxId::new(9606),
        residues: spec.residues,
        span,
        resolution: spec
            .res_hundredths
            .and_then(ExperimentalResolution::from_hundredths),
        source: spec.source,
        col0_quality_q: spec.quality_q,
        col1_worst_quality_q: spec.quality_q,
        states_3di,
        state0_frame: ens.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

struct Wave2PartialChainFixtures {
    pv_reader: Arc<VaultReader<LocalMmapStorage>>,
    p3d_cryst: Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>,
    p3d_both: Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>,
}

fn build_wave2_partial_chain_fixtures(
    dir: &std::path::Path,
) -> anyhow::Result<Wave2PartialChainFixtures> {
    use pvault_core::types::StructureSource;
    use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};
    use std::fmt::Write as _;

    // Canonical 300-aa wild-type sequence with S-H-D triad at canonical 230, 231, 232 (0-based 229, 230, 231)
    let mut wt_300: Vec<Residue> = b"ACDEFGIKLMNPQRTV"
        .iter()
        .cycle()
        .take(300)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    wt_300[124] = Residue::Y; // canonical 125 (inside 120..=219)
    wt_300[229] = Residue::S; // canonical 230
    wt_300[230] = Residue::H; // canonical 231
    wt_300[231] = Residue::D; // canonical 232

    // Crystal chain covers canonical 100..=300 (span_start = 99, len = 201) with mutation Y->W at canonical 125 (local 25)
    let mut crystal_201 = wt_300[99..300].to_vec();
    crystal_201[25] = Residue::W;

    let to_ascii =
        |s: &[Residue]| -> String { s.iter().map(|r| char::from(r.to_ascii_upper())).collect() };
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID Wave2DomFam\n#=GF AC PF30001.1\n");
    let _ = writeln!(sto, "P12345/120-219 {}", to_ascii(&wt_300[119..219]));
    let _ = writeln!(sto, "TEST_HUMAN/200-299 {}", to_ascii(&wt_300[199..299]));
    let _ = writeln!(sto, "P12345/50-149 {}", to_ascii(&wt_300[49..149]));
    sto.push_str("//\n");

    let pv_path = dir.join("wave2_pfam.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);

    let p3d_cryst_path = dir.join("wave2_cryst.p3d");
    let mut w_cryst = StructureVaultWriter::new();
    push_wave2_test_chain(
        &mut w_cryst,
        Wave2TestChainSpec {
            acc: "P12345",
            sec: Some("TEST_HUMAN"),
            span_start: 99,
            residues: crystal_201.clone(),
            source: StructureSource::WwPdb,
            res_hundredths: Some(120),
            quality_q: 36,
        },
    )?;
    w_cryst.finish(&p3d_cryst_path)?;

    let p3d_both_path = dir.join("wave2_both.p3d");
    let mut w_both = StructureVaultWriter::new();
    push_wave2_test_chain(
        &mut w_both,
        Wave2TestChainSpec {
            acc: "P12345",
            sec: Some("TEST_HUMAN"),
            span_start: 99,
            residues: crystal_201,
            source: StructureSource::WwPdb,
            res_hundredths: Some(120),
            quality_q: 36,
        },
    )?;
    push_wave2_test_chain(
        &mut w_both,
        Wave2TestChainSpec {
            acc: "P12345",
            sec: Some("TEST_HUMAN"),
            span_start: 0,
            residues: wt_300,
            source: StructureSource::AfdbSwissProt,
            res_hundredths: None,
            quality_q: 90,
        },
    )?;
    w_both.finish(&p3d_both_path)?;

    Ok(Wave2PartialChainFixtures {
        pv_reader,
        p3d_cryst: Arc::new(StructureVaultReader::open_path(&p3d_cryst_path)?),
        p3d_both: Arc::new(StructureVaultReader::open_path(&p3d_both_path)?),
    })
}

#[test]
fn test_partial_chain_p3djoin_v6_mutated_domain_confinement_and_constellation_frame()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let Wave2PartialChainFixtures {
        pv_reader,
        p3d_cryst,
        p3d_both,
    } = build_wave2_partial_chain_fixtures(tmp.path())?;
    let svc_cryst = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_cryst);

    // 1. Out-of-bounds P12345/50-149 (seq 2) must NOT join 100..=300 partial chain; seq 0 & seq 1 join
    let has_3d = svc_cryst.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(has_3d.iter().collect::<Vec<_>>(), vec![0, 1]);

    // 2. seq 1 (TEST_HUMAN/200-299 via SecondaryStem) anchors at local 100..200 (NOT 199..299!)
    let e1 = svc_cryst
        .resolve_p3d_chain_for_seq(SeqId::new(1).unwrap())
        .expect("seq 1 joined");
    assert!(e1.is_exact_1d_equiv());
    assert_eq!((e1.chain_start_0based, e1.chain_atom_len), (100, 100));
    let ens1 = svc_cryst.resolve_sequence_ensemble_3d(
        SeqId::new(1).unwrap(),
        &pv_reader.decode_sequence(SeqId::new(1).unwrap())?,
    )?;
    assert_eq!(ens1.span.expect("span").start().get(), 199);

    // 3. seq 0 (P12345/120-219) carries crystal mutation Y->W: Stage 2 certifies local window (20, 100)
    //    with NEAR_EXACT_MUTANT (`!is_exact_1d_equiv()`), preserving 1D motif Y match (`INV-P1-EQUIV`),
    //    confining constellation away from sibling 230S-231H-232D, and slicing 120..=219 (`span.start == 119`) cleanly!
    let e0 = svc_cryst
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .expect("seq 0 joined");
    assert!(!e0.is_exact_1d_equiv());
    assert!(e0.flags.is_near_exact_mutant());
    assert_eq!((e0.chain_start_0based, e0.chain_atom_len), (20, 100));
    let motif_y = svc_cryst.evaluate_filter_expr(&FilterExpr::parse("motif = 'Y'")?)?;
    assert!(
        motif_y.contains(0),
        "1D motif must decode wild-type .pvpack Y"
    );

    let canon_triad = svc_cryst.evaluate_filter_expr(&FilterExpr::parse(
        "triad = '230S-231H:2.0..9.0@CB, 231H-232D:2.0..9.0@CB'",
    )?)?;
    assert_eq!(
        canon_triad.iter().collect::<Vec<_>>(),
        vec![1],
        "seq 0 (120-219) must not bleed into sibling 230-232 triad; seq 1 (200-299) must match canonical coords"
    );
    let slice_rel_triad = svc_cryst.evaluate_filter_expr(&FilterExpr::parse(
        "triad = '31S-32H:2.0..9.0@CB, 32H-33D:2.0..9.0@CB'",
    )?)?;
    assert!(
        slice_rel_triad.is_empty(),
        "slice-relative constellation coordinates must be rejected when span_start > 0"
    );

    let seq0_res = pv_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let ens0_cryst = svc_cryst.resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &seq0_res)?;
    assert_eq!(ens0_cryst.span.expect("span").start().get(), 119);
    assert_eq!(ens0_cryst.chain_residues.len(), 100);

    // 4. With both mutated crystal (NEAR_EXACT_MUTANT) and wild-type AFDB (EXACT_1D_EQUIV at 119, len 100),
    //    EXACT_1D_EQUIV wild-type AFDB entry wins sequence-exact priority (`!entry.is_exact_1d_equiv()` rank key)
    let _ = std::fs::remove_file(crate::service::p3djoin_companion_path(
        &tmp.path().join("wave2_pfam.pvault"),
    ));
    let svc_both = VaultService::new(pv_reader).with_structure_vault(p3d_both);
    let e0_both = svc_both
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .expect("joined both");
    assert!(e0_both.is_exact_1d_equiv());
    assert_eq!(
        (e0_both.chain_start_0based, e0_both.chain_atom_len),
        (119, 100)
    );
    Ok(())
}

#[test]
fn test_uniref100_mutated_experimental_and_tandem_repeat_no_hijack() -> anyhow::Result<()> {
    use pvault_core::types::StructureSource;
    use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};
    use std::fmt::Write as _;

    let tmp = tempfile::tempdir()?;
    let unit76: Vec<Residue> = b"ACDEFGIKLMNPQRTV"
        .iter()
        .cycle()
        .take(76)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut tandem152 = unit76.clone();
    tandem152[0] = Residue::W; // Repeat 1 (1..=76) mutated A->W; Repeat 2 (77..=152) wild-type!
    tandem152.extend_from_slice(&unit76);

    let mut mut100 = unit76.iter().copied().cycle().take(100).collect::<Vec<_>>();
    let wt100 = mut100.clone();
    mut100[0] = Residue::W;

    let p3d_path = tmp.path().join("tandem_u100.p3d");
    let mut pw = StructureVaultWriter::new();
    push_wave2_test_chain(
        &mut pw,
        Wave2TestChainSpec {
            acc: "P55555",
            sec: None,
            span_start: 0,
            residues: mut100,
            source: StructureSource::WwPdb,
            res_hundredths: Some(150),
            quality_q: 38,
        },
    )?;
    push_wave2_test_chain(
        &mut pw,
        Wave2TestChainSpec {
            acc: "UBC_HUMAN",
            sec: None,
            span_start: 0,
            residues: tandem152,
            source: StructureSource::WwPdb,
            res_hundredths: Some(140),
            quality_q: 36,
        },
    )?;
    pw.finish(&p3d_path)?;
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path)?);

    let to_ascii =
        |s: &[Residue]| -> String { s.iter().map(|r| char::from(r.to_ascii_upper())).collect() };
    // 1. Exclusively UniRef100_* vault (`Deferred` policy): mutated WwPdb construct must stay unanchored `(0, 0)`
    let mut sto_def = String::from("# STOCKHOLM 1.0\n#=GF ID U100Def\n#=GF AC PF30002.1\n");
    let _ = writeln!(sto_def, "UniRef100_P55555 {}", to_ascii(&wt100));
    sto_def.push_str("//\n");
    let def_path = tmp.path().join("u100_def.pvault");
    let mut w_def = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_def.as_bytes()), |c| w_def.add_cluster(c))?;
    w_def.finish(&def_path)?;
    let def_svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &def_path,
    )?)?))
    .with_structure_vault(Arc::clone(&p3d_reader));
    let def_e = def_svc
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .expect("joined");
    assert!(!def_e.is_exact_1d_equiv() && def_e.flags.is_near_exact_mutant());
    assert_eq!((def_e.chain_start_0based, def_e.chain_atom_len), (0, 100));
    assert!(
        def_svc
            .evaluate_filter_expr(&FilterExpr::parse("motif = 'W'")?)?
            .is_empty()
    );

    // 2. Mixed Immediate vault with UniRef100_P55555 + UBC_HUMAN/1-76: Repeat 1 must NOT hijack Repeat 2!
    let mut sto_imm = String::from("# STOCKHOLM 1.0\n#=GF ID U100ImmA\n#=GF AC PF30003.1\n");
    let _ = writeln!(sto_imm, "UniRef100_P55555 {}", to_ascii(&wt100));
    sto_imm.push_str("//\n# STOCKHOLM 1.0\n#=GF ID U100ImmB\n#=GF AC PF30004.1\n");
    let _ = writeln!(sto_imm, "UBC_HUMAN/1-76 {}", to_ascii(&unit76));
    sto_imm.push_str("//\n");
    let imm_path = tmp.path().join("u100_imm.pvault");
    let mut w_imm = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_imm.as_bytes()), |c| w_imm.add_cluster(c))?;
    w_imm.finish(&imm_path)?;
    let imm_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&imm_path)?)?);
    let imm_svc = VaultService::new(Arc::clone(&imm_reader)).with_structure_vault(p3d_reader);

    let e_imm = imm_svc
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .expect("joined");
    assert!(!e_imm.is_exact_1d_equiv() && e_imm.flags.is_near_exact_mutant());
    assert_eq!((e_imm.chain_start_0based, e_imm.chain_atom_len), (0, 100));
    let e_ubc = imm_svc
        .resolve_p3d_chain_for_seq(SeqId::new(1).unwrap())
        .expect("ubc joined");
    assert!(!e_ubc.is_exact_1d_equiv() && e_ubc.flags.is_near_exact_mutant());
    assert_eq!((e_ubc.chain_start_0based, e_ubc.chain_atom_len), (0, 76));
    let ens_ubc = imm_svc.resolve_sequence_ensemble_3d(SeqId::new(1).unwrap(), &unit76)?;
    assert_eq!(
        ens_ubc.span.expect("span").start().get(),
        0,
        "must slice Repeat 1 (0..76), never Repeat 2 (76..152)"
    );
    assert_eq!(ens_ubc.chain_residues[0], Residue::W);
    Ok(())
}

#[test]
fn test_prebuilt_sidecar_only_policy_and_colabfold_envdb_skip() -> anyhow::Result<()> {
    use crate::service::{P3dJoinLoadPolicy, p3djoin_companion_path};
    use pvault_core::types::{DatasetProvenance, ProvenancePreset};

    let tmp = tempfile::tempdir()?;
    let p3d_path = tmp.path().join("failfast_structures.p3d");
    let p3d_reader = build_j6_pipe_prefixed_p3d_fixture(&p3d_path)?;

    let pv_path = tmp.path().join("failfast_sprot.pvault");
    let pv_reader =
        write_stockholm_vault_from_names(&pv_path, &["sp|P00000|ENT00000_HUMAN".to_owned()])?;
    let sidecar_path = p3djoin_companion_path(&pv_path);

    // 1. Missing sidecar fails fast under PrebuiltSidecarOnly and never writes to disk
    let strict_missing = VaultService::new(Arc::clone(&pv_reader))
        .with_structure_vault(Arc::clone(&p3d_reader))
        .with_p3d_join_policy(P3dJoinLoadPolicy::PrebuiltSidecarOnly);
    let err_missing = strict_missing
        .load_prebuilt_p3d_join_sidecar()
        .expect_err("missing sidecar must fail fast");
    assert!(err_missing.to_string().contains("--refresh-p3djoin"));
    assert!(!sidecar_path.exists());

    // 2. Offline rebuild_and_save_p3d_join_sidecar writes v6 sidecar; strict load then succeeds
    let builder_svc =
        VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let stats = builder_svc
        .rebuild_and_save_p3d_join_sidecar()?
        .expect("sprot requires sidecar");
    assert_eq!(stats.matched_seqs, 1);
    assert!(stats.bytes_written >= 64);

    let strict_ok = VaultService::new(Arc::clone(&pv_reader))
        .with_structure_vault(Arc::clone(&p3d_reader))
        .with_p3d_join_policy(P3dJoinLoadPolicy::PrebuiltSidecarOnly);
    strict_ok.load_prebuilt_p3d_join_sidecar()?;

    // 3. Downgrading version 6 -> 5 causes fail-fast rejection
    let mut raw = std::fs::read(&sidecar_path)?;
    raw[8..12].copy_from_slice(&5u32.to_le_bytes());
    let v5_crc = crc32c::crc32c(&raw[..60]);
    raw[60..64].copy_from_slice(&v5_crc.to_le_bytes());
    std::fs::write(&sidecar_path, &raw)?;
    let strict_v5 = VaultService::new(pv_reader)
        .with_structure_vault(Arc::clone(&p3d_reader))
        .with_p3d_join_policy(P3dJoinLoadPolicy::PrebuiltSidecarOnly);
    assert!(strict_v5.load_prebuilt_p3d_join_sidecar().is_err());

    // 4. ColabFoldEnvDb vault skips .p3djoin requirement in both offline rebuild and strict server load
    let env_path = tmp.path().join("colabfold_envdb_2023.pvault");
    let mut env_w = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
        DatasetProvenance::from_preset(ProvenancePreset::ColabFoldEnvDb, "2023"),
    );
    parse_stockholm_stream(
        Cursor::new(
            b"# STOCKHOLM 1.0\n#=GF ID Env\n#=GF AC PF99999.1\nENV1 ACDEFGHIKLMNPQRSTVWY\n//\n",
        ),
        |c| env_w.add_cluster(c),
    )?;
    env_w.finish(&env_path)?;
    let env_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&env_path)?)?);
    let env_svc = VaultService::new(env_reader)
        .with_structure_vault(p3d_reader)
        .with_p3d_join_policy(P3dJoinLoadPolicy::PrebuiltSidecarOnly);
    assert!(!env_svc.requires_p3d_join_sidecar());
    assert!(env_svc.rebuild_and_save_p3d_join_sidecar()?.is_none());
    env_svc.load_prebuilt_p3d_join_sidecar()?;
    assert!(!p3djoin_companion_path(&env_path).exists());
    Ok(())
}

#[test]
fn test_uniref100_ranged_homolog_slices_join_and_anchor_without_prefix_leak() -> anyhow::Result<()>
{
    use pvault_core::types::StructureSource;
    use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};
    use std::fmt::Write as _;

    let tmp = tempfile::tempdir()?;
    let wt_120: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(120)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let p3d_path = tmp.path().join("u100_ranged.p3d");
    let mut pw = StructureVaultWriter::new();
    push_wave2_test_chain(
        &mut pw,
        Wave2TestChainSpec {
            acc: "P00533",
            sec: Some("EGFR_HUMAN"),
            span_start: 0,
            residues: wt_120.clone(),
            source: StructureSource::AfdbSwissProt,
            res_hundredths: None,
            quality_q: 92,
        },
    )?;
    push_wave2_test_chain(
        &mut pw,
        Wave2TestChainSpec {
            acc: "A0A8N5HVV6",
            sec: None,
            span_start: 19,
            residues: wt_120[19..100].to_vec(),
            source: StructureSource::WwPdb,
            res_hundredths: Some(180),
            quality_q: 35,
        },
    )?;
    push_wave2_test_chain(
        &mut pw,
        Wave2TestChainSpec {
            acc: "1TUP_A",
            sec: None,
            span_start: 0,
            residues: wt_120[0..40].to_vec(),
            source: StructureSource::WwPdb,
            res_hundredths: Some(200),
            quality_q: 30,
        },
    )?;
    pw.finish(&p3d_path)?;
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path)?);

    let to_ascii =
        |s: &[Residue]| -> String { s.iter().map(|r| char::from(r.to_ascii_upper())).collect() };
    let mut non_seqhash_40 = wt_120[0..40].to_vec();
    non_seqhash_40[39] = Residue::F;
    let seq_rows = [
        // 0: Ranged AFDB homolog slice (21..=80 -> local 20..80, len 60, VerifiedAnchored)
        ("UniRef100_P00533/21-80", to_ascii(&wt_120[20..80])),
        // 1: Full-length AFDB entry (1..=120 -> local 0..120)
        ("UniRef100_P00533", to_ascii(&wt_120)),
        // 2: Ranged partial crystal slice (30..=90 inside 20..=100 -> local 10..71, len 61)
        ("UniRef100_A0A8N5HVV6/30-90", to_ascii(&wt_120[29..90])),
        // 3: Out-of-bounds ranged slice (10..=69 starts before crystal 20..=100 -> must NOT join)
        ("UniRef100_A0A8N5HVV6/10-69", to_ascii(&wt_120[9..69])),
        // 4: Isoform -2 must NOT false-join canonical P00533
        ("UniRef100_P00533-2/21-80", to_ascii(&wt_120[20..80])),
        // 5: Bare 1TUP ranged slice must NOT false-join 1TUP_A
        ("UniRef100_1TUP/1-40", to_ascii(&non_seqhash_40)),
        // 6: Heterodimer sibling chain 1TUP_B must NOT false-join 1TUP_A
        ("UniRef100_1TUP_B/1-40", to_ascii(&non_seqhash_40)),
    ];
    let mut sto = String::new();
    for (idx, (acc, seq)) in seq_rows.iter().enumerate() {
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID U100Ranged{idx}\n#=GF AC PF30{idx:03}.1\n{acc} {seq}\n//"
        );
    }

    let pv_path = tmp.path().join("u100_ranged.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    assert!(pv_reader.metadata().is_exclusively_uniref100());

    let svc = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_reader);
    let join_bm = &svc.p3d_join_bitmaps().expect("p3d join index").acc_matches;
    assert_eq!(join_bm.iter().collect::<Vec<_>>(), vec![0, 1, 2]);
    let has_3d = svc.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
    assert_eq!(has_3d.iter().collect::<Vec<_>>(), vec![0, 1, 2]);

    let e0 = svc
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .expect("seq 0 anchored");
    assert_eq!((e0.chain_start_0based, e0.chain_atom_len), (20, 60));

    let e2 = svc
        .resolve_p3d_chain_for_seq(SeqId::new(2).unwrap())
        .expect("seq 2 anchored");
    assert_eq!((e2.chain_start_0based, e2.chain_atom_len), (10, 61));
    Ok(())
}

fn build_rpab4_guard_p3d(
    p3d_path: &std::path::Path,
    decoy_sub: &str,
    cah2_mut: &str,
    pad_chains: u32,
) -> anyhow::Result<Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>> {
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, StructureSource,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let mut pw = StructureVaultWriter::new();
    for (acc, sec, seq_s) in [
        ("6F3H_Z", Some("P53803"), decoy_sub),
        ("8GLP_S", Some("P63220"), decoy_sub),
        ("9MUT_A", Some("P00918"), cah2_mut),
    ] {
        let res: Vec<Residue> = seq_s.bytes().filter_map(Residue::from_ascii).collect();
        let ens = build_test_ensemble(&res, 0.15)?;
        let s3di = extract_3di_sequence(&ens.state0.reconstruct_full(&res)?);
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            residues: res,
            span: CanonicalSpan0::from_raw(0, 60).unwrap(),
            resolution: ExperimentalResolution::from_hundredths(210),
            source: StructureSource::WwPdb,
            col0_quality_q: 35,
            col1_worst_quality_q: 45,
            states_3di: s3di,
            state0_frame: ens.state0,
            variants: Vec::new(),
            bound_cofactors: vec![CofactorCode::from_ascii_trimmed("ZN").unwrap()],
            cofactor_contact_positions: vec![2, 3],
        })?;
    }
    for k in 0..pad_chains {
        push_wave2_test_chain(
            &mut pw,
            Wave2TestChainSpec {
                acc: &format!("A0A99{k:05}"),
                sec: None,
                span_start: 0,
                residues: decoy_sub.bytes().filter_map(Residue::from_ascii).collect(),
                source: StructureSource::AfdbProteome,
                res_hundredths: None,
                quality_q: 88,
            },
        )?;
    }
    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open_path(p3d_path)?))
}

#[test]
fn test_rpab4_rs21_non_homologous_rejection_at_all_vault_sizes_and_pass3a_isolation()
-> anyhow::Result<()> {
    use crate::reader::LookupQuery;
    use crate::service::MetadataFilterSpec;

    let cah2_wt = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRIL";
    let rpab4_wt = "MDDEEETYRLWKIRKTIMQLCHDRGYLVTQDELDQTLEEFKAQFGDKPSEGRPRRTDLTV";
    let rs21_wt = "MQNDAGEFVDLYVPRKCSASNRIIGAKDHASIQMNVAEVDKVTGRFNGQFKTYAICGAIR";
    let decoy_sub = "MHHHHHHHHWWWWWWWWCCCCCCCCGGGGGGGGTTTTTTTTAAAAAAAAVVVVVVVVLLL";
    let mut cah2_mut_bytes = cah2_wt.as_bytes().to_vec();
    cah2_mut_bytes[2] = b'A';
    let cah2_mut = String::from_utf8(cah2_mut_bytes)?;

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RPAB4_Fam\n#=GF AC PF03874.1\nsp|P53803|RPAB4_HUMAN {rpab4_wt}\n//\n# STOCKHOLM 1.0\n#=GF ID RS21_Fam\n#=GF AC PF01249.1\nsp|P63220|RS21_HUMAN {rs21_wt}\n//\n# STOCKHOLM 1.0\n#=GF ID CAH2_Fam\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {cah2_wt}\n//\n",
    );
    let tmp = tempfile::tempdir()?;
    let pv_path = tmp.path().join("sprot_guard.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
        }
        vw.add_cluster(c)
    })?;
    vw.finish(&pv_path)?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);

    for &pad_chains in &[0u32, 260u32] {
        let p3d_path = tmp.path().join(format!("guard_{pad_chains}.p3d"));
        let p3d_reader = build_rpab4_guard_p3d(&p3d_path, decoy_sub, &cah2_mut, pad_chains)?;
        let svc = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_reader);

        let has3d_bm = svc.evaluate_filter_expr(&FilterExpr::parse("has_3d = true")?)?;
        assert_eq!(has3d_bm.iter().collect::<Vec<_>>(), vec![2]);
        for (sid_raw, expected_3d) in [(0u32, false), (1, false), (2, true)] {
            let rec = &svc.lookup(
                LookupQuery::BySeqId(SeqId::new(sid_raw).unwrap()),
                crate::service::LookupEnrichment::FastSoa,
            )?[0];
            assert_eq!(rec.has_3d, expected_3d);
            let cid = pvault_core::types::ClusterId::new(sid_raw).unwrap();
            assert_eq!(svc.cluster_has_3d(cid), expected_3d);
            let insp = svc.inspect_cluster(crate::reader::ClusterSelector::ById(cid), 5)?;
            assert_eq!(insp.spatial_conservation.is_some(), expected_3d);
        }
        let zn_bm = svc.evaluate_filter_expr(&FilterExpr::parse("cofactor = 'ZN'")?)?;
        assert_eq!(zn_bm.iter().collect::<Vec<_>>(), vec![2]);
        let hh_bm = svc.evaluate_filter_expr(&FilterExpr::parse("triad = 'H-H:2.0..15.0'")?)?;
        assert_eq!(hh_bm.iter().collect::<Vec<_>>(), vec![2]);

        let spec_explain = MetadataFilterSpec::parse_where(Some("has_3d = true"))?;
        let plan = svc.explain_filter_metadata(&spec_explain, None, Some("has_3d = true"));
        assert!(!plan.short_circuited_empty);
        assert!(plan.p3d_num_chains >= 3);

        let hoist_where = "cofactor = 'MG' AND len >= 10 AND gravy >= -4.0";
        let spec_hoist = MetadataFilterSpec::parse_where(Some(hoist_where))?;
        let plan_hoist = svc.explain_filter_metadata(&spec_hoist, None, Some(hoist_where));
        assert_eq!(
            plan_hoist.fused_and.as_ref().map(|f| f.p3d_schedule),
            Some(crate::dsl::ExplainP3dSchedule::HoistBeforePass12),
        );

        let defer_where = "seq_id = 2 AND len >= 10 AND helix_pct >= 0";
        let spec_defer = MetadataFilterSpec::parse_where(Some(defer_where))?;
        let plan_defer = svc.explain_filter_metadata(&spec_defer, None, Some(defer_where));
        assert_eq!(
            plan_defer.fused_and.as_ref().map(|f| f.p3d_schedule),
            Some(crate::dsl::ExplainP3dSchedule::SeedAccInPass0ThenDefer),
        );

        let e2 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(2).unwrap())
            .expect("CAH2 joined");
        assert!(!e2.is_exact_1d_equiv());
        let motif_bm =
            svc.evaluate_filter_expr(&FilterExpr::parse("has_3d = true AND motif = '<M-S-H-H'")?)?;
        assert_eq!(motif_bm.iter().collect::<Vec<_>>(), vec![2]);
    }
    Ok(())
}

fn build_tag_gap_fixture(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, PolymerGapRun, StructureSource,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use std::f32::consts::PI;

    let cah2_wt = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRIL";
    let pdb_6s9z_seq = format!("GSPEF{}", &cah2_wt[1..]);
    let egfr_wt = concat!(
        "MRPSGTAGAALLALLAALCP",
        "ASRALEEKKVCQGTSNKLTQ",
        "LGTFEDHFLSLQRMFNNCEV",
        "VLGNLEITYVQRNYDLSFLK",
        "TIQEVAGYVLIALNTVERIP",
        "LENLQIIRGNMYYENSYALA"
    );
    let pdb_1m17_seq = format!("GSHMA{}{}", &egfr_wt[40..54], &egfr_wt[59..85]);

    let p3d_path = tmp.path().join("tagged_gapped.p3d");
    let mut pw = StructureVaultWriter::new();
    let res_6s9z: Vec<Residue> = pdb_6s9z_seq
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ang_6s9z = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res_6s9z.len()];
    let atoms_6s9z = synthesize_ideal_backbone(&res_6s9z, &ang_6s9z);
    let frame_6s9z = AnchoredTorsionFrame::from_cartesian(&res_6s9z, &atoms_6s9z, None)?;
    pw.add_chain(P3dChainInput {
        accession: "6S9Z_A".to_owned(),
        secondary_accession: Some("P00918".to_owned()),
        description: "Tagged CAH2 crystal".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_6s9z.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res_6s9z.len())?).unwrap(),
        resolution: ExperimentalResolution::from_hundredths(150),
        source: StructureSource::WwPdb,
        col0_quality_q: 28,
        col1_worst_quality_q: 36,
        states_3di: extract_3di_sequence(&atoms_6s9z),
        state0_frame: frame_6s9z,
        variants: Vec::new(),
        bound_cofactors: vec![CofactorCode::from_ascii_trimmed("ZN").unwrap()],
        cofactor_contact_positions: vec![6, 7],
    })?;

    let res_1m17: Vec<Residue> = pdb_1m17_seq
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ang_1m17 = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res_1m17.len()];
    let atoms_1m17 = synthesize_ideal_backbone(&res_1m17, &ang_1m17);
    let gaps_1m17 = [PolymerGapRun {
        atom_idx: 19,
        missing_residues: 5,
    }];
    let frame_1m17 =
        AnchoredTorsionFrame::from_cartesian_with_gaps(&res_1m17, &atoms_1m17, None, &gaps_1m17)?;
    pw.add_chain(P3dChainInput {
        accession: "1M17_A".to_owned(),
        secondary_accession: Some("P00533".to_owned()),
        description: "Tagged + gapped EGFR crystal".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_1m17.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res_1m17.len())?).unwrap(),
        resolution: ExperimentalResolution::from_hundredths(260),
        source: StructureSource::WwPdb,
        col0_quality_q: 44,
        col1_worst_quality_q: 60,
        states_3di: extract_3di_sequence(&atoms_1m17),
        state0_frame: frame_1m17,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path)?);

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID CAH2\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {cah2_wt}\n//\n# STOCKHOLM 1.0\n#=GF ID EGFR\n#=GF AC PF07714.1\nsp|P00533|EGFR_HUMAN {egfr_wt}\n//\n",
    );
    let pv_path = tmp.path().join("sprot_tag_gap.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    Ok(VaultService::new(pv_reader).with_structure_vault(p3d_reader))
}

#[test]
fn test_6s9z_reverse_tag_stripping_and_1m17_polymer_gap_geometry_coord_error() -> anyhow::Result<()>
{
    use pvault_storage::p3d::GeometryCoordError;

    let tmp = tempfile::tempdir()?;
    let svc = build_tag_gap_fixture(&tmp)?;

    let pairs_3_4 = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("3:4")?;
    for selector in ["P00918", "6S9Z_A"] {
        let rep =
            svc.measure_3d_by_accession_with_constellation(selector, pairs_3_4.clone(), None)?;
        let cspan = rep.canonical_span.expect("canonical_span");
        assert_eq!((cspan.start_1based(), cspan.end_1based()), (2, 60));
        assert_eq!(rep.seq_len, 59);
        assert_eq!(
            rep.cofactor_contact_positions
                .iter()
                .map(|p| p.get())
                .collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert_eq!(rep.pair_distances[0].r1.get(), 3);
        assert_eq!(rep.pair_distances[0].r2.get(), 4);
    }
    let pdb_6s9z = svc.export_pdb_by_accession("6S9Z_A", 0)?;
    let first_atom_line = pdb_6s9z
        .lines()
        .find(|l| l.starts_with("ATOM  "))
        .expect("ATOM line");
    assert_eq!(first_atom_line[22..26].trim(), "2");
    assert_eq!(&first_atom_line[17..20], "SER");

    let pairs_across_gap = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("54:60")?;
    let pairs_in_gap = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("56:60")?;
    let pairs_out = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("10:45")?;
    for selector in ["P00533", "1M17_A"] {
        let ok_rep = svc.measure_3d_by_accession_with_constellation(
            selector,
            pairs_across_gap.clone(),
            None,
        )?;
        let cspan = ok_rep.canonical_span.expect("canonical_span");
        assert_eq!((cspan.start_1based(), cspan.end_1based()), (41, 85));
        assert_eq!(ok_rep.seq_len, 40);
        assert_eq!(ok_rep.pair_distances[0].r1.get(), 54);
        assert_eq!(ok_rep.pair_distances[0].r2.get(), 60);

        let gap_err = svc
            .measure_3d_by_accession_with_constellation(selector, pairs_in_gap.clone(), None)
            .expect_err("gapped residue 56 must fail with UnmodeledPolymerGap");
        assert_eq!(
            gap_err.downcast_ref::<GeometryCoordError>(),
            Some(&GeometryCoordError::UnmodeledPolymerGap {
                requested_1based: 56,
                gap_start_1based: 55,
                gap_end_1based: 59,
            })
        );

        let out_err = svc
            .measure_3d_by_accession_with_constellation(selector, pairs_out.clone(), None)
            .expect_err("out-of-span residue 10 must fail with OutOfCanonicalSpan");
        assert_eq!(
            out_err.downcast_ref::<GeometryCoordError>(),
            Some(&GeometryCoordError::OutOfCanonicalSpan {
                requested_1based: 10,
                span_start_1based: 41,
                span_end_1based: 85,
            })
        );
    }
    Ok(())
}

type DomainTagConstFixture = (
    Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>,
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
);

fn build_domain_tag_const_p3d(
    p3d_path: &std::path::Path,
    egfr_no_his: &str,
    src_multi: &str,
) -> anyhow::Result<Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::{extract_3di_sequence, extract_3di_sequence_with_gaps};
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PolymerGapRun, StructureSource,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use std::f32::consts::PI;

    let m17_str = format!("GSHMA{}{}", &egfr_no_his[20..30], &egfr_no_his[34..50]);
    let gap_m17 = [PolymerGapRun::new(15, 4)];
    let src_tagged_str = format!("GSHMA{}LEHHHHHH", &src_multi[20..80]);
    let cleaved_met1_str = format!("GSPEF{}", &egfr_no_his[1..58]);

    let mut pw = StructureVaultWriter::new();
    for (acc, sec, s, start0, src, gaps) in [
        (
            "1M17_A",
            Some("P00533"),
            m17_str.as_str(),
            0u16,
            StructureSource::WwPdb,
            &gap_m17[..],
        ),
        (
            "2SRC_A",
            Some("P12931"),
            src_tagged_str.as_str(),
            0u16,
            StructureSource::WwPdb,
            &[][..],
        ),
        (
            "AF-P00533-F1",
            Some("P00533"),
            egfr_no_his,
            0u16,
            StructureSource::AfdbSwissProt,
            &[][..],
        ),
        (
            "1TUP_A",
            Some("P04637"),
            &egfr_no_his[19..51],
            19u16,
            StructureSource::WwPdb,
            &[][..],
        ),
        (
            "6S9Z_A",
            Some("P00918"),
            cleaved_met1_str.as_str(),
            0u16,
            StructureSource::WwPdb,
            &[][..],
        ),
    ] {
        let res: Vec<Residue> = s.bytes().filter_map(Residue::from_ascii).collect();
        let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &ang);
        let frame = AnchoredTorsionFrame::from_cartesian_with_gaps(&res, &atoms, None, gaps)?;
        let s3di = if gaps.is_empty() {
            extract_3di_sequence(&atoms)
        } else {
            extract_3di_sequence_with_gaps(&atoms, gaps)
        };
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            residues: res.clone(),
            span: CanonicalSpan0::from_raw(start0, u16::try_from(res.len())?).unwrap(),
            resolution: src
                .is_experimental()
                .then(|| ExperimentalResolution::from_hundredths(200))
                .flatten(),
            source: src,
            col0_quality_q: if src.is_experimental() { 36 } else { 92 },
            col1_worst_quality_q: if src.is_experimental() { 48 } else { 86 },
            states_3di: s3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open_path(p3d_path)?))
}

fn build_domain_tag_const_fixture(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<DomainTagConstFixture> {
    use pvault_core::types::PfamTier;

    let egfr_no_his = "MRPSGTAGAALLALLAALCPKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKEL";
    assert_eq!(egfr_no_his.len(), 60);
    assert!(!egfr_no_his[20..50].contains('H'));
    let src_multi = concat!(
        "MGSNKSKPKDASQRRRSLEP",
        "AENVHGAGGGAFPASQTPSK",
        "PASADGHRGPSAAFAPAAAE",
        "PKLFGGFNSSDTVTSPQRAG",
        "PLAGGVTTFV"
    );
    let p3d = build_domain_tag_const_p3d(
        &tmp.path().join("dom_tag_const.p3d"),
        egfr_no_his,
        src_multi,
    )?;

    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\n",
            "P00533/21-46 {egfr_dom}\nP04637/21-46 {egfr_dom}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID SH3_1\n#=GF AC PF00018.1\nP12931/21-45 {src_d1}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID SH2\n#=GF AC PF00017.1\nP12931/56-80 {src_d2}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID CleavedMet1\n#=GF AC PF00194.1\nP00918/4-55 {cah_dom}\n//\n",
        ),
        egfr_dom = &egfr_no_his[20..46],
        src_d1 = &src_multi[20..45],
        src_d2 = &src_multi[55..80],
        cah_dom = &egfr_no_his[3..55],
    );
    let pfam_path = tmp.path().join("pfam_a.pvault");
    let mut fw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;
    let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    assert!(pfam_reader.domain_sidecar().is_some());

    let sprot_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID EgfrFull\n#=GF AC PF90001.1\nsp|P00533|EGFR_HUMAN {egfr_no_his}\n//\n"
    );
    let sprot_path = tmp.path().join("sprot.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
    sw.finish(&sprot_path)?;
    let sprot_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);

    let pfam_svc = VaultService::new(pfam_reader).with_structure_vault(Arc::clone(&p3d));
    let sprot_svc = VaultService::new(sprot_reader).with_structure_vault(Arc::clone(&p3d));
    Ok((p3d, pfam_svc, sprot_svc))
}

#[test]
fn test_domain_slice_tag_stripping_multi_domain_envelope_and_constellation_parity()
-> anyhow::Result<()> {
    use crate::service::eval_p3d_chain_filter_expr;
    use pvault_storage::p3d::GeometryCoordError;

    let tmp = tempfile::tempdir()?;
    let (p3d, pfam_svc, sprot_svc) = build_domain_tag_const_fixture(&tmp)?;

    let pairs_16_25 = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("16:25")?;
    let err_16 = pfam_svc
        .measure_3d_by_accession_with_constellation("1M17_A", pairs_16_25, None)
        .expect_err("synthetic GSHMA residue 16 must fail with OutOfCanonicalSpan on pfam_a");
    assert_eq!(
        err_16.downcast_ref::<GeometryCoordError>(),
        Some(&GeometryCoordError::OutOfCanonicalSpan {
            requested_1based: 16,
            span_start_1based: 21,
            span_end_1based: 46,
        })
    );

    let resolved_src = pfam_svc.resolve_and_load_p3d_chain_canonical("2SRC_A", false)?;
    assert_eq!(resolved_src.residues.len(), 60);
    assert_eq!(resolved_src.span.start_1based(), 21);
    assert_eq!(resolved_src.span.end_1based(), 80);

    let resolved_af = pfam_svc.resolve_and_load_p3d_chain_canonical("AF-P00533-F1", false)?;
    assert_eq!(resolved_af.residues.len(), 60);
    assert_eq!(resolved_af.span.start_1based(), 1);
    let resolved_tup = pfam_svc.resolve_and_load_p3d_chain_canonical("1TUP_A", false)?;
    assert_eq!(resolved_tup.residues.len(), 32);
    assert_eq!(resolved_tup.span.start_1based(), 20);
    let resolved_cleaved = pfam_svc.resolve_and_load_p3d_chain_canonical("6S9Z_A", false)?;
    assert_eq!(resolved_cleaved.residues.len(), 52);
    assert_eq!(resolved_cleaved.span.start_1based(), 4);
    assert_eq!(resolved_cleaved.span.end_1based(), 55);

    let pos_expr = FilterExpr::parse("triad = '21K-22E:1.0..45.0'")?;
    assert!(
        eval_p3d_chain_filter_expr(&p3d, &[&pfam_svc], &pos_expr)?.contains(0),
        "1M17_A (chain 0) must match canonical 21K-22E under pfam_a"
    );
    // Position-anchored triads evaluate strictly over certified ProteinJoinAtomWindows (stripping
    // the synthetic GSHMA tag), while unanchored `protein(triad = ...)` / bare `.pvault` triads
    // also scope strictly to each protein's ProteinJoinAtomWindow.
    let anchored_tag_expr = FilterExpr::parse("triad = '18H-22E:1.0..45.0'")?;
    assert!(
        !eval_p3d_chain_filter_expr(&p3d, &[&pfam_svc], &anchored_tag_expr)?.contains(0),
        "1M17_A (chain 0) must NOT match anchored synthetic GSHMA His under pfam_a alone"
    );
    assert!(
        !eval_p3d_chain_filter_expr(&p3d, &[&pfam_svc, &sprot_svc], &anchored_tag_expr)?
            .contains(0),
        "1M17_A (chain 0) must NOT match anchored synthetic GSHMA His under [pfam_a, sprot]"
    );
    let protein_unanchored = FilterExpr::parse("protein(triad = 'H-K:1.0..45.0')")?;
    assert!(
        !eval_p3d_chain_filter_expr(&p3d, &[&pfam_svc, &sprot_svc], &protein_unanchored)?
            .contains(0),
        "protein(triad = 'H-K:1.0..45.0') must stay cropped to ProteinJoinAtomWindow (no GSHMA His)"
    );
    let bare_unanchored = FilterExpr::parse("triad = 'H-K:1.0..45.0'")?;
    assert!(
        sprot_svc.evaluate_filter_expr(&bare_unanchored)?.is_empty(),
        "bare .pvault triad = 'H-K:1.0..45.0' must stay cropped to ProteinJoinAtomWindow"
    );
    // Unanchored `FROM structures WHERE triad = ...` evaluates over FullChainAtomWindow (0..full_len)
    // with zero primary-entry cropping (INV-WAVE2-2), matching identically regardless of attached vaults.
    for svcs in [&[][..], &[&pfam_svc][..], &[&pfam_svc, &sprot_svc][..]] {
        assert!(
            eval_p3d_chain_filter_expr(&p3d, svcs, &bare_unanchored)?.contains(0),
            "unanchored FROM structures triad must scan FullChainAtomWindow consistently"
        );
    }
    Ok(())
}

fn build_mixed_helix_beta_chain(
    acc: &str,
    sec: &str,
    seq: &str,
    source: pvault_core::types::StructureSource,
    quality_q: Vec<u8>,
    col0_q: u8,
    col1_q: u8,
) -> anyhow::Result<pvault_storage::p3d::P3dChainInput> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, SecondaryStructure};
    use std::f32::consts::PI;

    let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &ang);
    let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
    for (i, t) in frame.torsions.iter_mut().enumerate() {
        let ss = if (40..86).contains(&i) {
            SecondaryStructure::Sheet
        } else {
            SecondaryStructure::Helix
        };
        t.packed_meta = t.packed_meta.with_secondary_structure(ss);
    }
    if !quality_q.is_empty() {
        frame = frame.with_quality_q(quality_q)?;
    }
    let s3di = extract_3di_sequence(&atoms);
    Ok(pvault_storage::p3d::P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(sec.to_owned()),
        description: format!("Synthetic {acc}"),
        tax_id: TaxId::new(9606),
        residues: res.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).unwrap(),
        resolution: source
            .is_experimental()
            .then(|| ExperimentalResolution::from_hundredths(190))
            .flatten(),
        source,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: s3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

fn build_slice_v9_test_p3d(
    p3d_path: &std::path::Path,
    parent_seq: &str,
) -> anyhow::Result<Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>> {
    use pvault_core::types::StructureSource;
    use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};

    let mut pred_q = vec![95u8; 120];
    for (i, slot) in pred_q[40..86].iter_mut().enumerate() {
        *slot = if i == 0 { 58 } else { 70 };
    }
    let mut exp_q = vec![24u8; 120];
    for (i, slot) in exp_q[40..86].iter_mut().enumerate() {
        *slot = if i == 0 { 120 } else { 96 };
    }

    let mut pw = StructureVaultWriter::new();
    pw.add_chain(build_mixed_helix_beta_chain(
        "AF-P10001-F1",
        "P10001",
        parent_seq,
        StructureSource::AfdbSwissProt,
        pred_q,
        85,
        58,
    )?)?;
    pw.add_chain(build_mixed_helix_beta_chain(
        "1EXP_A",
        "P10002",
        parent_seq,
        StructureSource::WwPdb,
        exp_q,
        52,
        120,
    )?)?;
    pw.add_chain(build_mixed_helix_beta_chain(
        "2NMR_A",
        "P10003",
        parent_seq,
        StructureSource::WwPdb,
        Vec::new(),
        0,
        0,
    )?)?;
    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open_path(p3d_path)?))
}

#[test]
fn test_p3djoin_v9_domain_slice_summaries_and_full_length_zero_overhead() -> anyhow::Result<()> {
    use crate::service::p3d_join_builder::summarize_slice_from_frame;
    use crate::service::{
        P3D_JOIN_VERSION, SLICE_FLAG_HAS_DSSP, SLICE_FLAG_HAS_QUALITY, SLICE_PLDDT_UNAVAILABLE,
        p3djoin_companion_path,
    };
    use pvault_core::types::{PfamTier, VaultEntityKind};

    let tmp = tempfile::tempdir()?;
    let parent_seq = "ACDEFGHIKLMNPQRSTVWY".repeat(6);
    let p3d = build_slice_v9_test_p3d(&tmp.path().join("slice_v9.p3d"), &parent_seq)?;

    let beta_sub = &parent_seq[40..86];
    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID BetaPred\n#=GF AC PF80001.1\nP10001/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID BetaExp\n#=GF AC PF80002.1\nP10002/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID BetaNmr\n#=GF AC PF80003.1\nP10003/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FullDom\n#=GF AC PF80004.1\nP10001/1-120 {parent_seq}\n//\n",
        ),
        beta_sub = beta_sub,
        parent_seq = parent_seq,
    );
    let pfam_path = tmp.path().join("pfam_slice.pvault");
    let mut fw =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;
    let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    assert_eq!(pfam_reader.entity_kind(), VaultEntityKind::DomainSlice);
    let pfam_svc =
        VaultService::new(Arc::clone(&pfam_reader)).with_structure_vault(Arc::clone(&p3d));
    let stats = pfam_svc
        .rebuild_and_save_p3d_join_sidecar()?
        .expect("sidecar stats");
    assert_eq!(stats.entries_count, 4);

    let sidecar_bytes = std::fs::read(p3djoin_companion_path(&pfam_path))?;
    assert_eq!(
        u32::from_le_bytes(sidecar_bytes[8..12].try_into().unwrap()),
        P3D_JOIN_VERSION
    );

    let pfam_reloaded = VaultService::new(pfam_reader).with_structure_vault(Arc::clone(&p3d));
    pfam_reloaded.load_prebuilt_p3d_join_sidecar()?;
    let join = pfam_reloaded.p3d_join_bitmaps().expect("loaded v9 join");
    let summaries = join
        .slice_summaries()
        .expect("DomainSlice v9 slice_summaries");
    assert_eq!(summaries.len(), 4);

    // Entry 0: P10001/41-86 (predicted sub-chain all-beta slice inside 61.7% helical parent!)
    let s0 = summaries[0];
    assert_eq!(s0.flags, SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY);
    assert_eq!((s0.helix_pct_q, s0.sheet_pct_q, s0.coil_pct_q), (0, 200, 0));
    assert_eq!(
        (s0.min_plddt(), s0.mean_plddt(), s0.mean_bfactor()),
        (Some(58), Some(70), None)
    );

    // Entry 1: P10002/41-86 (experimental X-ray sub-chain all-beta slice)
    let s1 = summaries[1];
    assert_eq!(s1.flags, SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY);
    assert_eq!((s1.helix_pct_q, s1.sheet_pct_q), (0, 200));
    assert_eq!(s1.mean_plddt_u8, SLICE_PLDDT_UNAVAILABLE);
    assert_eq!((s1.mean_bfactor_half_u8, s1.max_bfactor_half_u8), (97, 120));

    // Entry 2: P10003/41-86 (NMR elided quality_q -> DSSP populated, HAS_QUALITY == 0)
    let s2 = summaries[2];
    assert_eq!(s2.flags, SLICE_FLAG_HAS_DSSP);
    assert_eq!(s2.sheet_pct_q, 200);
    assert_eq!((s2.mean_plddt(), s2.mean_bfactor()), (None, None));

    // Entry 3: P10001/1-120 (full-chain fast-path vs summarize_slice_from_frame 0.0 ULP SS parity!)
    let s3 = summaries[3];
    let (frame0, _, src0) =
        p3d.load_state0_frame(pvault_core::types::P3dChainId::new(0).unwrap())?;
    let from_frame = summarize_slice_from_frame(&frame0, 0, 120, src0.is_experimental());
    assert_eq!(
        (s3.helix_pct_q, s3.sheet_pct_q, s3.coil_pct_q),
        (
            from_frame.helix_pct_q,
            from_frame.sheet_pct_q,
            from_frame.coil_pct_q
        )
    );
    assert!(s3.helix_pct_q > 120);

    // FullLengthProtein vault -> slice_summaries() == None (0 B overhead) & exact chain_count
    let fl_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FullProt\n#=GF AC PF80005.1\nsp|P10001|P1_HUMAN {parent_seq}\n//\n"
    );
    let fl_path = tmp.path().join("sprot_fl.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(fl_sto.as_bytes()), |c| sw.add_cluster(c))?;
    sw.finish(&fl_path)?;
    let fl_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&fl_path)?)?);
    assert_eq!(fl_reader.entity_kind(), VaultEntityKind::FullLengthProtein);
    let fl_svc = VaultService::new(fl_reader).with_structure_vault(p3d);
    fl_svc.rebuild_and_save_p3d_join_sidecar()?;
    let fl_join = fl_svc.p3d_join_bitmaps().expect("full-length v9 join");
    assert!(fl_join.slice_summaries().is_none());
    assert_eq!(fl_join.chain_count(SeqId::new(0).unwrap()), 1);
    Ok(())
}

fn build_v10_cluster_pdb_test_p3d(
    p3d_path: &std::path::Path,
    residues: &[pvault_core::types::Residue],
) -> anyhow::Result<Arc<pvault_storage::p3d::StructureVaultReader<LocalP3dMmapStorage>>> {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0,
        ExperimentalResolution, RawChainAssemblyMeta, StructureSource,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let ens = build_test_ensemble(residues, 0.15)?;
    let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
    let states_3di = extract_3di_sequence(&ens.state0.reconstruct_full(residues)?);
    let mut pw = StructureVaultWriter::new();
    let specs = [
        ("1ABC_A", StructureSource::WwPdb, Some(120), false),
        ("1ABC_B", StructureSource::WwPdb, Some(240), true),
        ("2DEF_A", StructureSource::WwPdb, None, false),
        ("2DEF_B", StructureSource::WwPdb, Some(190), false),
        ("AF-P00001-F1", StructureSource::AfdbSwissProt, None, false),
    ];
    for (acc, src, res_h, in_asm1) in specs {
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: Some("P00001".to_owned()),
                description: acc.to_owned(),
                tax_id: TaxId::new(9606),
                residues: residues.to_vec(),
                span,
                resolution: res_h.and_then(ExperimentalResolution::from_hundredths),
                source: src,
                col0_quality_q: if src.is_experimental() { 36 } else { 90 },
                col1_worst_quality_q: if src.is_experimental() { 44 } else { 85 },
                states_3di: states_3di.clone(),
                state0_frame: ens.state0.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )?;
        if in_asm1 {
            prep.common.assembly_meta = RawChainAssemblyMeta {
                assembly1_homomer_copies: 2,
                assembly1_total_chains: 4,
                flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
                reserved: [0; 3],
            };
        }
        pw.add_prepared_chain(prep)?;
    }
    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(p3d_path)?,
    )?))
}

const V10_TEST_SPROT_DAT: &str = "\
ID   SEC1_HUMAN              Reviewed;         100 AA.\n\
AC   P00001;\n\
CC   -!- SUBCELLULAR LOCATION: Secreted {ECO:0000269}. Note=Also reported in\n\
CC       Cytoplasm and Nucleus in synthetic overexpression assays.\n\
//\n\
ID   SEC2_HUMAN              Reviewed;         100 AA.\n\
AC   P00002;\n\
CC   -!- SUBCELLULAR LOCATION: Secreted.\n\
//\n\
ID   SEC3_HUMAN              Reviewed;         100 AA.\n\
AC   P00003;\n\
CC   -!- SUBCELLULAR LOCATION: Extracellular space.\n\
//\n\
ID   SEC4_HUMAN              Reviewed;         100 AA.\n\
AC   P00004;\n\
CC   -!- SUBCELLULAR LOCATION: Periplasm.\n\
//\n\
ID   CYT5_HUMAN              Reviewed;         100 AA.\n\
AC   P00005;\n\
CC   -!- SUBCELLULAR LOCATION: Cytoplasm.\n\
//\n\
ID   MIX1_HUMAN              Reviewed;         100 AA.\n\
AC   Q00001;\n\
CC   -!- SUBCELLULAR LOCATION: Cytoplasm.\n\
//\n\
ID   MIX2_HUMAN              Reviewed;         100 AA.\n\
AC   Q00002;\n\
CC   -!- SUBCELLULAR LOCATION: Nucleus.\n\
//\n\
ID   MIX3_HUMAN              Reviewed;         100 AA.\n\
AC   Q00003;\n\
CC   -!- SUBCELLULAR LOCATION: Mitochondrion.\n\
//\n\
ID   MIX4_HUMAN              Reviewed;         100 AA.\n\
AC   Q00004;\n\
CC   -!- SUBCELLULAR LOCATION: Cytoplasm. Secreted.\n\
//\n\
ID   TRAP_HUMAN              Reviewed;         100 AA.\n\
AC   P1234;\n\
CC   -!- SUBCELLULAR LOCATION: Secreted.\n\
//\n";

#[test]
fn test_p3djoin_v10_cluster_pdb_csr_and_compartment_consensus_end_to_end() -> anyhow::Result<()> {
    use pvault_core::types::{ClusterId, Residue};

    let tmp = tempfile::tempdir()?;
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let seq_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let p3d_path = tmp.path().join("v10_struct.p3d");
    let p3d = build_v10_cluster_pdb_test_p3d(&p3d_path, &residues)?;

    // Exclusively UniRef100_ vault with 3 clusters (distinct sequences so small-vault SeqHash64 join only hits Cluster 0!):
    // - Cluster 0 (5 members): 4 pure Secreted + 1 Cytoplasm (80% -> PASS, including a Note= mentioning Cytoplasm!)
    // - Cluster 1 (4 members): 3 pure Cytoplasm + 1 Dual-localized Cytoplasm+Secreted (75% -> ELIDED!)
    // - Cluster 2 (1 member): UniRef100_P12345 (prefix collision test against P1234 in uniprot_sprot.dat!)
    let seq_c1 = "WWWWWWWWWWGGGGGGGGGGCCCCCCCCCC";
    let seq_c2 = "KKKKKKKKKKDDDDDDDDDDEEEEEEEEEE";
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID SecCluster\n\
         #=GF AC PF90001.1\n\
         UniRef100_P00001 {seq_str}\n\
         UniRef100_P00002 {seq_str}\n\
         UniRef100_P00003 {seq_str}\n\
         UniRef100_P00004 {seq_str}\n\
         UniRef100_P00005 {seq_str}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID MixedCluster\n\
         #=GF AC PF90002.1\n\
         UniRef100_Q00001 {seq_c1}\n\
         UniRef100_Q00002 {seq_c1}\n\
         UniRef100_Q00003 {seq_c1}\n\
         UniRef100_Q00004 {seq_c1}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID PrefixCollisionCluster\n\
         #=GF AC PF90003.1\n\
         UniRef100_P12345 {seq_c2}\n\
         //\n"
    );
    let pv_path = tmp.path().join("uniref_test.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    // Case 1: Missing .reference/ -> graceful fallback (cluster_compartments == None), Cluster->PDB CSR populated!
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let svc_no_ref = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let stats_no_ref = svc_no_ref
        .rebuild_and_save_p3d_join_sidecar()?
        .expect("stats without reference");
    assert_eq!(stats_no_ref.cluster_pdb_clusters, 1);
    assert_eq!(stats_no_ref.cluster_pdb_entries, 2);
    assert_eq!(stats_no_ref.cluster_compartment_clusters, 0);
    assert!(
        svc_no_ref
            .cluster_compartment_consensus(ClusterId::new(0).unwrap())
            .is_none()
    );

    let c0_pdbs = svc_no_ref.cluster_pdb_entries(ClusterId::new(0).unwrap());
    assert_eq!(c0_pdbs.len(), 2);
    assert_eq!(c0_pdbs[0].pdb_id, *b"1ABC");
    assert_eq!(c0_pdbs[1].pdb_id, *b"2DEF");
    // Verify in_assembly1 winner (1ABC_B) and NULLS LAST resolution winner (2DEF_B).
    let acc_1abc = p3d
        .metadata()
        .get_accession(SeqId::new(c0_pdbs[0].chain_id).unwrap())?;
    let acc_2def = p3d
        .metadata()
        .get_accession(SeqId::new(c0_pdbs[1].chain_id).unwrap())?;
    assert_eq!(acc_1abc, "1ABC_B");
    assert_eq!(acc_2def, "2DEF_B");

    // Case 2: Write .reference/uniprot_sprot.dat with multi-line Note= & prefix collision trap!
    let ref_dir = tmp.path().join(".reference");
    std::fs::create_dir_all(&ref_dir)?;
    std::fs::write(ref_dir.join("uniprot_sprot.dat"), V10_TEST_SPROT_DAT)?;

    let svc_with_ref =
        VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let stats_ref = svc_with_ref
        .rebuild_and_save_p3d_join_sidecar()?
        .expect("stats with reference");
    assert_eq!(stats_ref.cluster_compartment_clusters, 1);

    // Reload strictly from mmap to verify v10 on-disk persistence!
    let svc_reloaded = VaultService::new(reader).with_structure_vault(p3d);
    svc_reloaded.load_prebuilt_p3d_join_sidecar()?;
    assert_eq!(
        svc_reloaded.cluster_compartment_consensus(ClusterId::new(0).unwrap()),
        Some((ClusterCompartmentConsensus::ExtracellularSecreted, 80, 5))
    );
    // 3/4 = 75% (dual-localized Q00004 stays in denominator) -> strictly elided!
    assert_eq!(
        svc_reloaded.cluster_compartment_consensus(ClusterId::new(1).unwrap()),
        None
    );
    // Prefix collision P1234 must NOT match UniRef100_P12345!
    assert_eq!(
        svc_reloaded.cluster_compartment_consensus(ClusterId::new(2).unwrap()),
        None
    );
    Ok(())
}

#[test]
fn test_p3djoin_v10_domain_slice_dssp_ssot_parity_on_upgraded_p3d() -> anyhow::Result<()> {
    use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
    use pvault_3d::nerf::BackboneResidueAtoms;
    use pvault_core::types::{
        CanonicalSpan0, PfamTier, Residue, SecondaryStructure, StructureSource, VaultEntityKind,
    };
    use pvault_storage::p3d::{
        P3dChainInput, StructureVaultReader, StructureVaultWriter,
        quantize_secondary_structure_pcts,
    };

    let tmp = tempfile::tempdir()?;
    // 40-residue unpaired extended strand: dihedral frame tags Sheet, Kabsch-Sander DSSP assigns Coil (0% sheet)!
    let residues: Vec<Residue> = vec![Residue::A; 40];
    let mut atoms = Vec::with_capacity(40);
    for r in 0..40usize {
        #[expect(clippy::cast_precision_loss, reason = "r < 40 exact in f32")]
        let x = (r as f32) * 3.35;
        let y = if r % 2 == 0 { 0.4 } else { -0.4 };
        atoms.push(BackboneResidueAtoms {
            n: [x - 1.2, y, 0.0],
            ca: [x, y, 0.0],
            c: [x + 1.2, y, 0.0],
            o: [x + 1.2, y + if r % 2 == 0 { 1.2 } else { -1.2 }, 0.0],
            cb: [x, y - if r % 2 == 0 { 1.5 } else { -1.5 }, 0.5],
        });
    }
    let mut frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    for t in &mut frame.torsions {
        t.packed_meta = t
            .packed_meta
            .with_secondary_structure(SecondaryStructure::Sheet);
    }
    let recon = frame.reconstruct_full(&residues)?;
    let dssp = compute_dssp_secondary_structure_with_gaps(&recon, Some(&residues), &frame.gap_runs);
    let (ks_h, ks_s, ks_c) = quantize_secondary_structure_pcts(dssp.secondary_structure_pcts());
    assert_eq!(ks_s, 0, "unpaired single strand has 0% Kabsch-Sander sheet");

    // Simulate a merge-3d-upgraded .p3d: state0 frame torsions retain legacy dihedral Sheet tags,
    // while SoaStructure3dView carries upgraded Kabsch-Sander DSSP percentages!
    let p3d_path = tmp.path().join("upgraded_ks.p3d");
    let states_3di = extract_3di_sequence(&recon);
    let mut pw = StructureVaultWriter::new();
    let prep = StructureVaultWriter::prepare_chain_input_with_license(
        P3dChainInput {
            accession: "P99991".to_owned(),
            secondary_accession: None,
            description: "Upgraded KS strand".to_owned(),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span: CanonicalSpan0::from_raw(0, 40).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 88,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        None,
    )?
    .with_secondary_structure_pcts_q(ks_h, ks_s, ks_c);
    pw.add_prepared_chain(prep)?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let sub_seq = "A".repeat(20);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SliceDom\n#=GF AC PF90010.1\nP99991/11-30 {sub_seq}\n//\n"
    );
    let pfam_path = tmp.path().join("slice_ks.pvault");
    let mut vw =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        vw.add_cluster_with_tiers(c, &tiers)
    })?;
    vw.finish(&pfam_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    svc.rebuild_and_save_p3d_join_sidecar()?;
    let join = svc.p3d_join_bitmaps().expect("v10 join");
    let s0 = join.slice_summaries().expect("slice summaries")[0];
    assert_eq!(
        s0.sheet_pct_q, 0,
        "Sub-chain DomainSlice summary must match Kabsch-Sander SSOT (0% sheet), not dihedral Sheet tags"
    );
    Ok(())
}
