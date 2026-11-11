//! `.p3d` structure sidecar cross-table join, 5-bit motif bridge, and license/source merge tests (`pvault_query::service::tests::p3d_join`).

use super::*;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies J2 UniRef100_* monotonic cursor join and J3 cached-join cost model + multi-chain equivalence across >256 .p3d chains"
)]
fn test_j2_j3_large_p3d_cached_join_and_cost_model_equivalence() -> anyhow::Result<()> {
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, ResidueSpan, StructureSource};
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
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(seq0_residues.len())?).unwrap(),
    );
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
    let cof_none_bm = service.evaluate_filter_expr(&FilterExpr::parse("cofactor != '*'")?)?;
    assert_eq!(cof_none_bm.len(), 268);
    assert!(!cof_none_bm.contains(0));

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

    let coupled_chain269_query = "has_3d = true AND b_factor <= 25.0 AND max_b_factor <= 30.0 AND resolution <= 2.0 AND source = 'experimental'";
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
    use crate::service::p3djoin_companion_path;
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, Residue, ResidueSpan, StructureSource};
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
    use core::num::NonZeroU16;
    use pvault_core::types::{
        ExperimentalResolution, PV3D_SIDECAR_MAGIC, Residue, ResidueSpan, SidecarKind,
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
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, P3dChainId, ResidueSpan, StructureSource};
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
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, ResidueSpan, StructureSource};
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
    let span30 = ResidueSpan::new(MemberPos(0), NonZeroU16::new(30).unwrap());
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
    assert_eq!(entry10.slice_len, 20);
    let p10_res = pv_reader.decode_sequence(p10_sid)?;
    let ens10 = service.resolve_sequence_ensemble_3d(p10_sid, &p10_res)?;
    assert_eq!(ens10.full_chain_len, Some(30));
    assert_eq!(ens10.span.unwrap().start, MemberPos(4));
    assert_eq!(ens10.span.unwrap().len.get(), 20);

    // 4. Verify `resolve_p3d_chain_for_seq` & `resolve_sequence_ensemble_3d` on subfragment (`U00001_HUMAN`, anchored at build time to `4..24`)
    let entry_u1 = service
        .resolve_p3d_chain_for_seq(u1_sid)
        .expect("anchored subfragment join entry");
    assert!(entry_u1.is_anchored());
    assert_eq!(entry_u1.chain_start_0based, 4);
    assert_eq!(entry_u1.slice_len, 20);
    let u1_res = pv_reader.decode_sequence(u1_sid)?;
    let ens_u1 = service.resolve_sequence_ensemble_3d(u1_sid, &u1_res)?;
    assert_eq!(ens_u1.full_chain_len, Some(30));
    assert_eq!(ens_u1.span.unwrap().start, MemberPos(4));
    assert_eq!(ens_u1.span.unwrap().len.get(), 20);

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

    // 3. RM-46: Measure exact Cβ-Cβ distances in seq 0 ("CDEFGHIKLMNPQRSTVWYA") to construct a known triad
    // In "CDEFGHIKLMNPQRSTVWYA": pos 1 is C (span pos 5 in full 30-aa chain), pos 2 is D (span pos 6), pos 5 is G (span pos 9), pos 6 is H (span pos 10).
    let geo0 = service.measure_3d_geometry(&Geometry3dQuery::new(
        seq0,
        VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:2,2:6")?,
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
    use core::num::NonZeroU16;
    use pvault_core::types::{ExperimentalResolution, Residue, ResidueSpan, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let ens = build_test_ensemble(&residues, 0.18)?;
    let span = ResidueSpan::new(
        MemberPos(0),
        NonZeroU16::new(u16::try_from(residues.len())?).unwrap(),
    );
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
