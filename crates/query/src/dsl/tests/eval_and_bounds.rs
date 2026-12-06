use super::super::*;

static GLOBAL_UNIPROT_REF_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn write_joint_uniprot_fixture_vault(vault_path: &std::path::Path) {
    use pvault_core::types::{
        DatasetProvenance, EntropyBin, OwnedInputArtifact, ProvenancePreset, Residue, Sha256Digest,
        TopologyMode,
    };
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    let _ref_guard = GLOBAL_UNIPROT_REF_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let speclist = b"ARATH E  3702: N=Arabidopsis thaliana\nHUMAN E  9606: N=Homo sapiens\n";
    let sprot_dat = b"ID   TPS11_ARATH             Reviewed;         862 AA.\nAC   Q9ZV48; O80732;\nDE            EC=2.4.1.15;\nGN   Name=TPS11;\nOX   NCBI_TaxID=3702;\nCC   -!- SUBCELLULAR LOCATION: Cytoplasm. Nucleus.\nPE   2: Evidence at transcript level;\n//\nID   NOTC1_HUMAN             Reviewed;        2555 AA.\nAC   P46531;\nGN   Name=NOTCH1;\nOX   NCBI_TaxID=9606;\nCC   -!- SUBCELLULAR LOCATION: Cell membrane; Single-pass type I membrane protein.\nCC   -!- SUBCELLULAR LOCATION: [Notch 1 intracellular domain]: Nucleus.\nPE   1: Evidence at protein level;\n//\n";
    let mut ref_table = UniProtReferenceTable::new();
    ref_table.parse_speclist_reader(&mut &speclist[..]).unwrap();
    ref_table
        .parse_sprot_dat_reader(&mut &sprot_dat[..])
        .unwrap();
    set_global_uniprot_reference(Some(Arc::new(ref_table)));

    let mut prov = DatasetProvenance::from_preset(ProvenancePreset::UniProtSwissProt, "2025_03");
    prov.reference_artifacts.push(OwnedInputArtifact {
        file_name: "uniprot_sprot.dat.gz".to_owned(),
        byte_len: NonZeroU64::new(sprot_dat.len() as u64).unwrap(),
        sha256: Some(Sha256Digest::from_bytes_lossless_non_zero([0x42; 32])),
    });
    prov.merkle_root_sha256 = prov.compute_combined_merkle_root();

    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_provenance(prov);
    for (fam_acc, fam_name, mem_acc, ascii) in [
        ("TPS11_ARATH", "", "TPS11_ARATH", "ACDEFGHIKLMNPQRSTVWY"),
        (
            "PF00008",
            "EGF",
            "P46531_HUMAN/19-56",
            "MNPQRSTVWYACDEFGHIKL",
        ),
    ] {
        let seq: Vec<Residue> = ascii.bytes().filter_map(Residue::from_ascii).collect();
        let slen = u16::try_from(seq.len()).unwrap();
        let member = IngestMember::centroid(mem_acc.to_owned(), "desc".to_owned(), None, slen);
        let cluster = IngestCluster {
            family_accession: fam_acc.to_owned(),
            family_id_name: fam_name.to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            centroid: seq,
            members: vec![member],
        };
        writer.add_cluster(cluster).unwrap();
    }
    writer.finish(vault_path).unwrap();
    set_global_uniprot_reference(None);
}

#[test]
fn test_joint_uniprot_ingest_ec_location_and_provenance_end_to_end() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("joint_test.pvault");
    write_joint_uniprot_fixture_vault(&vault_path);

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = ReaderOnlyDslEnv(Arc::clone(&reader));
    let svc = DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());
    let meta = reader.metadata();
    for (sid, expected_acc, probes) in [
        (0u32, "sp|Q9ZV48|TPS11_ARATH", ["Q9ZV48", "TPS11_ARATH"]),
        (
            1u32,
            "sp|P46531|NOTC1_HUMAN/19-56",
            ["P46531", "NOTC1_HUMAN"],
        ),
    ] {
        assert_eq!(
            meta.get_accession(pvault_core::types::SeqId::new(sid).unwrap())
                .unwrap(),
            expected_acc
        );
        for probe in probes {
            let hits = meta.lookup_accession_stem(probe, std::num::NonZeroU32::MIN);
            assert_eq!(hits.first().map(|(s, _)| s.get()), Some(sid));
        }
    }
    for (q, expected_sids) in [
        ("ec = '2.4.1.15'", &[0u32][..]),
        ("ec = 2.4.1.15", &[0]),
        ("ec ^= '2.4.'", &[0]),
        ("ec = 2.4.*", &[0]),
        ("ec = '2.4.1.*'", &[0]),
        ("ec ^= '2.4.1.'", &[0]),
        // Literal EC `'-'` (e.g. `2.4.1.-`) is NOT a wildcard: must not match `2.4.1.15`
        ("ec = '2.4.1.-'", &[]),
        ("ec ^= '2.4.1.-'", &[]),
        ("location = 'Cytoplasm'", &[0]),
        ("location = 'Cell membrane'", &[1]),
        ("location = 'Nucleus'", &[0, 1]),
        ("location IN ('Cytoplasm', 'Cell membrane')", &[0, 1]),
        ("gene = 'TPS11'", &[0]),
        ("gene = 'NOTCH1'", &[1]),
        ("tax_id = 3702 AND pe = 2 AND reviewed = true", &[0]),
        ("tax_id = 9606 AND pe = 1 AND reviewed = true", &[1]),
    ] {
        let expr = FilterExpr::parse(q).unwrap();
        let actual: Vec<u32> = svc.evaluate_filter_expr(&expr).unwrap().iter().collect();
        assert_eq!(actual, expected_sids, "mismatch for query '{q}'");
    }
    assert_eq!(
        reader.provenance().reference_artifacts[0].file_name,
        "uniprot_sprot.dat.gz"
    );
    assert!(reader.provenance().merkle_root_sha256.is_some());
}

#[test]
fn test_scientific_query_playbook_presets_and_named_motifs_in_where() {
    assert_eq!(SCIENTIFIC_QUERY_PLAYBOOK.len(), 30);
    for preset in &SCIENTIFIC_QUERY_PLAYBOOK {
        let standalone = format!("@preset:{}", preset.id);
        let parsed = FilterExpr::parse(&standalone).unwrap_or_else(|e| {
            panic!(
                "Preset @preset:{} ('{}') failed to parse: {e}",
                preset.id, preset.where_expr
            )
        });
        assert_ne!(parsed, FilterExpr::All);

        let composed = format!("@preset:{} AND tax_id = 9606", preset.id);
        let parsed_comp = FilterExpr::parse(&composed).unwrap_or_else(|e| {
            panic!("Composed preset @preset:{} failed to parse: {e}", preset.id)
        });
        assert!(matches!(parsed_comp, FilterExpr::And(_)));
    }

    // Quoted and unquoted @motif handles produce identical AST predicates
    let q1 = FilterExpr::parse("motif = '@walker_a' AND motif != '@n_glycosylation'").unwrap();
    let q2 = FilterExpr::parse("motif = @walker_a AND motif != @n_glycosylation").unwrap();
    assert_eq!(q1, q2);

    // Unknown @preset returns helpful suggestion
    let err = FilterExpr::parse("@preset:cytosolic_cys")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("@preset:cytosolic_cys_free"),
        "unexpected error: {err}"
    );
}

fn build_worst_case_invariants_test_env(
    tmp: &tempfile::TempDir,
) -> crate::dsl::eval::context::ReaderOnlyDslEnv<pvault_storage::backend::LocalMmapStorage> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    let mut sto = String::new();
    for c_idx in 0..8u32 {
        let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID Fam{}", c_idx + 1);
        let _ = writeln!(sto, "#=GF AC PF0000{}.1", c_idx + 1);
        for m_idx in 0..4u32 {
            let start = c_idx * 30 + 1;
            let end = start + 19;
            let tax_id = if m_idx == 0 { 9606 } else { 562 };
            let role = if c_idx % 2 == 0 {
                "tyrosine kinase catalytic domain"
            } else {
                "regulatory adaptor domain"
            };
            let _ = writeln!(
                sto,
                "#=GS P{m_idx:05}_HUMAN/{start}-{end} DE {role} Tax=Org TaxID={tax_id}"
            );
        }
        for m_idx in 0..4u32 {
            let start = c_idx * 30 + 1;
            let end = start + 19;
            let seq = match (c_idx % 2 == 0, m_idx) {
                (true, 0) => "ACDEFGHIKLMNPQRSTVWY",
                (true, 1) => "ACDEFGHIKLMNPQRSTVWF",
                (true, 2) => "ACDEFGHIKLMNPQRSTVWA",
                (true, _) => "ACDEFGHIKLMNPQRSTVWG",
                (false, 0) => "LLLLLLLLLLIIIIIIIIII",
                (false, 1) => "LLLLLLLLLLIIIIIIIIIV",
                (false, 2) => "LLLLLLLLLLIIIIIIIIIA",
                (false, _) => "LLLLLLLLLLIIIIIIIIIF",
            };
            let _ = writeln!(sto, "P{m_idx:05}_HUMAN/{start}-{end} {seq}");
        }
        let _ = writeln!(sto, "//");
    }

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    let vault_path = tmp.path().join("worst_case_invariants.pvault");
    writer.finish(&vault_path).unwrap();
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    crate::dsl::eval::context::ReaderOnlyDslEnv(reader)
}

#[test]
fn test_dsl_worst_case_invariants_pushdown_sort_and_arch_dp() {
    use crate::dsl::eval::DslEval;

    let tmp = tempfile::tempdir().unwrap();
    let env = build_worst_case_invariants_test_env(&tmp);
    let svc = DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

    // 1. INV-DSL-CLUSTERS-OF-PUSHDOWN & INV-DSL-NOT-CANDIDATE-PUSHDOWN
    let q_pos =
        FilterExpr::parse("tax_id = 9606 AND clusters_of(description ~= 'kinase' AND gravy < 0.5)")
            .unwrap();
    let bm_pos = svc.evaluate_filter_expr(&q_pos).unwrap();
    let bm_tax = svc
        .evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606").unwrap())
        .unwrap();
    let bm_cl = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("clusters_of(description ~= 'kinase' AND gravy < 0.5)").unwrap(),
        )
        .unwrap();
    assert_eq!(bm_pos, &bm_tax & &bm_cl);

    let q_neg = FilterExpr::parse(
        "tax_id = 9606 AND NOT clusters_of(description ~= 'adaptor' AND len >= 10)",
    )
    .unwrap();
    let bm_neg = svc.evaluate_filter_expr(&q_neg).unwrap();
    let bm_cl_neg = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("NOT clusters_of(description ~= 'adaptor' AND len >= 10)").unwrap(),
        )
        .unwrap();
    assert_eq!(bm_neg, &bm_tax & &bm_cl_neg);

    let q_not_compound =
        FilterExpr::parse("NOT (description ~= 'adaptor' AND gravy > -5.0) AND tax_id = 9606")
            .unwrap();
    let bm_not_compound = svc.evaluate_filter_expr(&q_not_compound).unwrap();
    let bm_inner = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("description ~= 'adaptor' AND gravy > -5.0").unwrap(),
        )
        .unwrap();
    assert_eq!(bm_not_compound, &bm_tax - &bm_inner);

    // 2. INV-SORT-DOMAIN-SATURATION
    let spec_sort = MetadataFilterSpec::parse_where(Some("gravy > -2.0 AND len >= 10"))
        .unwrap()
        .with_page(
            FilterPageRequest::new_interactive(0, Some(10)).with_sort(FilterSortOrder::GravyAsc),
        );
    let rep_sort = svc
        .build_filter_report_from_bitmap(
            svc.evaluate_filter_expr(&spec_sort.expr).unwrap(),
            spec_sort.page,
        )
        .unwrap();
    let ids_unbounded = svc
        .select_sorted_page_raw_ids(&rep_sort.bitmap, spec_sort.page)
        .unwrap();
    let ids_bounded = svc
        .select_sorted_page_raw_ids_with_expr(
            &rep_sort.bitmap,
            spec_sort.page,
            Some(&spec_sort.expr),
        )
        .unwrap();
    assert_eq!(ids_bounded, ids_unbounded);

    // 3. INV-ARCH-DP-LINEAR & INV-ARCH-FALLBACK-ANCHOR
    let q_arch_repeat = FilterExpr::parse("arch = 'PF00001~*{0,8}~*{0,8}~*{0,8}~PF00008'").unwrap();
    let bm_arch_repeat = svc.evaluate_filter_expr(&q_arch_repeat).unwrap();
    assert_eq!(bm_arch_repeat.len(), 32);

    let q_arch_wildcard = FilterExpr::parse("arch = 'PF00001~*'").unwrap();
    let bm_arch_wildcard = svc.evaluate_filter_expr(&q_arch_wildcard).unwrap();
    assert!(!bm_arch_wildcard.is_empty());
}

#[test]
fn test_tm_helices_short_hydrophobic_sequences_and_multi_predicate_bounds() {
    use crate::dsl::optimizer::optimize_filter_expr;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = "\
# STOCKHOLM 1.0
#=GF ID ShortHydro
#=GF AC PF90001.1
SHORT_HYDRO_1/1-12 IIIIIIIIIIII
SHORT_HYDRO_2/1-12 IIIIIIIIIIIV
//
# STOCKHOLM 1.0
#=GF ID Soluble20
#=GF AC PF90002.1
SOL_1/1-20 ACDEFGHIKLMNPQRSTVWY
SOL_2/1-20 ACDEFGHIKLMNPQRSTVWF
//
# STOCKHOLM 1.0
#=GF ID SingleTm20
#=GF AC PF90003.1
TM1_1/1-20 LLLLLLLLLLIIIIIIIIII
TM1_2/1-20 LLLLLLLLLLIIIIIIIIIV
//
# STOCKHOLM 1.0
#=GF ID DoubleTm42
#=GF AC PF90004.1
TM2_1/1-42 LLLLLLLLLLIIIIIIIIIIKKLLLLLLLLLLIIIIIIIIII
TM2_2/1-42 LLLLLLLLLLIIIIIIIIIVKKLLLLLLLLLLIIIIIIIIIV
//
";
    let tmp = tempfile::tempdir().unwrap();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    let vault_path = tmp.path().join("tm_helices_edge_cases.pvault");
    writer.finish(&vault_path).unwrap();
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = crate::dsl::eval::context::ReaderOnlyDslEnv(reader);
    let svc = crate::dsl::eval::DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

    let eval = |q: &str| -> Vec<u32> {
        let parsed = FilterExpr::parse(q).unwrap();
        let opt = optimize_filter_expr(&parsed);
        svc.evaluate_filter_expr(&opt.expr)
            .unwrap()
            .iter()
            .collect()
    };

    // Seq IDs: 0,1 = ShortHydro (len 12, max_hydro_19 = 4.5, tm_helices = 0)
    //          2,3 = Soluble20  (len 20, max_hydro_19 < 1.6, tm_helices = 0)
    //          4,5 = SingleTm20 (len 20, max_hydro_19 >= 1.6, tm_helices = 1)
    //          6,7 = DoubleTm42 (len 42, max_hydro_19 >= 1.6, tm_helices = 2)
    assert_eq!(eval("tm_helices = 0"), vec![0, 1, 2, 3]);
    assert_eq!(eval("NOT (tm_helices >= 1)"), vec![0, 1, 2, 3]);
    assert_eq!(eval("tm_helices >= 1"), vec![4, 5, 6, 7]);
    assert_eq!(
        eval("tm_helices >= 1 AND motif = 'I-I-I'"),
        vec![4, 5, 6, 7]
    );
    assert_eq!(eval("is_centroid = true AND tm_helices >= 1"), vec![4, 6]);
    assert_eq!(eval("tm_helices >= 1 AND len != 100"), vec![4, 5, 6, 7]);
    assert_eq!(eval("tm_helices = 1"), vec![4, 5]);
    assert_eq!(eval("tm_helices >= 2"), vec![6, 7]);
    assert_eq!(
        eval("len < 19 AND tm_helices = 0 AND max_hydro_19 >= 2.0"),
        vec![0, 1]
    );

    // Following retirement of `INV-TM-HELICES-HYDRO19-PRUNE` under Hessa et al. (2007) ΔG_app
    // (`INV-TM-HESSA-DG-APP`), Kyte-Doolittle `max_hydro_19` is an independent biophysical column
    // that no longer statically contradicts `tm_helices = 0` (e.g., Ala-rich / Trp-Tyr-rich
    // hydrophobic patches can exceed KD 2.0 while remaining ΔG_app > 0 kcal/mol).
    let opt_secreted_possible = optimize_filter_expr(
        &FilterExpr::parse("len >= 19 AND tm_helices = 0 AND max_hydro_19 >= 2.0").unwrap(),
    );
    assert!(!opt_secreted_possible.short_circuited_empty);

    let opt_no_sp_independent = optimize_filter_expr(
        &FilterExpr::parse(
            "len >= 19 AND has_signal_peptide = false AND tm_helices = 0 AND max_hydro_19 >= 2.0",
        )
        .unwrap(),
    );
    assert!(!opt_no_sp_independent.short_circuited_empty);

    let opt_short_len_independent = optimize_filter_expr(
        &FilterExpr::parse("len BETWEEN 19 AND 34 AND tm_helices = 0 AND max_hydro_19 >= 2.0")
            .unwrap(),
    );
    assert!(!opt_short_len_independent.short_circuited_empty);

    let opt_contra_multi =
        optimize_filter_expr(&FilterExpr::parse("tm_helices = 1 AND tm_helices = 2").unwrap());
    assert!(opt_contra_multi.short_circuited_empty);
}

#[test]
fn test_wave2_or_complement_clusters_of_and_not_ordering() {
    use crate::dsl::eval::fused::plan::is_complement_tier0_expr;

    let tmp = tempfile::tempdir().unwrap();
    let env = build_worst_case_invariants_test_env(&tmp);
    let svc = crate::dsl::eval::DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

    // 1. INV-DSL-OR-COMPLEMENT-THRESHOLD: tiny first OR branch followed by Tier-2/3 second branch
    let q_or_motif = FilterExpr::parse(
        "accession = 'P00000_HUMAN/1-20' OR (is_centroid = true AND motif = 'A-C-D')",
    )
    .unwrap();
    let bm_or_motif = svc.evaluate_filter_expr(&q_or_motif).unwrap();
    let bm_lhs = svc
        .evaluate_filter_expr(&FilterExpr::parse("accession = 'P00000_HUMAN/1-20'").unwrap())
        .unwrap();
    let bm_rhs = svc
        .evaluate_filter_expr(&FilterExpr::parse("is_centroid = true AND motif = 'A-C-D'").unwrap())
        .unwrap();
    assert_eq!(bm_or_motif, &bm_lhs | &bm_rhs);

    let q_or_1d =
        FilterExpr::parse("accession = 'P00000_HUMAN/1-20' OR (len >= 20 AND cys >= 1)").unwrap();
    let bm_or_1d = svc.evaluate_filter_expr(&q_or_1d).unwrap();
    let bm_rhs_1d = svc
        .evaluate_filter_expr(&FilterExpr::parse("len >= 20 AND cys >= 1").unwrap())
        .unwrap();
    assert_eq!(bm_or_1d, &bm_lhs | &bm_rhs_1d);

    // 2. INV-DSL-CLUSTERS-OF-PUSHDOWN: Tier-0 inner seed (`accession = ...`) skips outer pre-expansion
    let q_cl_tier0 =
        FilterExpr::parse("tax_id = 562 AND clusters_of(accession = 'P00000_HUMAN/1-20')").unwrap();
    let bm_cl_tier0 = svc.evaluate_filter_expr(&q_cl_tier0).unwrap();
    let bm_tax562 = svc
        .evaluate_filter_expr(&FilterExpr::parse("tax_id = 562").unwrap())
        .unwrap();
    let bm_cl_only = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("clusters_of(accession = 'P00000_HUMAN/1-20')").unwrap(),
        )
        .unwrap();
    assert_eq!(bm_cl_tier0, &bm_tax562 & &bm_cl_only);

    // 3. INV-DSL-NOT-CANDIDATE-PUSHDOWN: negated leaf predicates classify as complement expressions
    for neg_q in [
        "reviewed = false",
        "has_3d = false",
        "family != 'PF00001'",
        "tax_id != 9606",
        "seq_id != 0",
        "cluster_id != 0",
    ] {
        let expr = FilterExpr::parse(neg_q).unwrap();
        assert!(
            is_complement_tier0_expr(&expr),
            "expected '{neg_q}' to be classified as complement expression"
        );
    }
    for pos_q in [
        "reviewed = true",
        "has_3d = true",
        "family = 'PF00001'",
        "tax_id = 9606",
        "seq_id = 0",
        "cluster_id = 0",
    ] {
        let expr = FilterExpr::parse(pos_q).unwrap();
        assert!(
            !is_complement_tier0_expr(&expr),
            "expected '{pos_q}' NOT to be classified as complement expression"
        );
    }
    let q_rev_false = FilterExpr::parse("reviewed = false AND tax_id = 9606 AND cys >= 1").unwrap();
    let bm_rev_false = svc.evaluate_filter_expr(&q_rev_false).unwrap();
    let bm_pos_only = svc
        .evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606 AND cys >= 1").unwrap())
        .unwrap();
    assert_eq!(bm_rev_false, bm_pos_only);
}

#[test]
fn test_wave2_identity_cluster_centroid_family_predicates() {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::metadata::FamilyMappingMode;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    // INV-DSL-IDENTITY-FAMILY-INDEX: IdentityClusterCentroid mode (`family_accession == centroid_acc`)
    let tmp = tempfile::tempdir().unwrap();
    let mut id_sto = String::new();
    for c_idx in 0..6u32 {
        let acc = format!("UniRef100_P{c_idx:05}");
        let mem = format!("MEM_{c_idx:05}/1-20");
        let _ = writeln!(
            id_sto,
            "# STOCKHOLM 1.0\n#=GF ID {acc}\n#=GF AC {acc}\n{acc} ACDEFGHIKLMNPQRSTVWY\n{mem} ACDEFGHIKLMNPQRSTVWF\n//"
        );
    }
    let mut id_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(id_sto.as_bytes()), |c| id_writer.add_cluster(c)).unwrap();
    let id_path = tmp.path().join("identity_family.pvault");
    id_writer.finish(&id_path).unwrap();
    let id_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&id_path).unwrap()).unwrap());
    assert_eq!(
        id_reader.metadata().family_mapping_mode(),
        FamilyMappingMode::IdentityClusterCentroid
    );
    let id_env = crate::dsl::eval::context::ReaderOnlyDslEnv(id_reader);
    let id_svc =
        crate::dsl::eval::DslEval::new(&id_env, crate::dsl::eval::EvalContext::quantized());

    let eval_id = |q: &str| -> Vec<u32> {
        id_svc
            .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
            .unwrap()
            .iter()
            .collect()
    };
    assert_eq!(eval_id("family_id = 2"), vec![4, 5]);
    assert_eq!(eval_id("family_id IN (1, 3, 5)"), vec![2, 3, 6, 7, 10, 11]);
    assert_eq!(eval_id("family_id <= 2"), vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(eval_id("family_id >= 4"), vec![8, 9, 10, 11]);
    assert_eq!(eval_id("family_id >= 999"), Vec::<u32>::new());
    assert_eq!(eval_id("family_id BETWEEN 2 AND 4"), vec![4, 5, 6, 7, 8, 9]);
    assert_eq!(eval_id("family_id NOT BETWEEN 1 AND 4"), vec![0, 1, 10, 11]);
    assert_eq!(
        eval_id("family_id != 1 AND family_id <= 3"),
        vec![0, 1, 4, 5, 6, 7]
    );
    assert_eq!(eval_id("family ^= 'UniRef100_P00003'"), vec![6, 7]);
    assert_eq!(eval_id("family ~= 'P00004'"), vec![8, 9]);
}

#[test]
fn test_rm112_construct_topology_columns_sort_and_sentinel_fallback() {
    use crate::dsl::optimizer::optimize_filter_expr;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    // Seq 0: Secreted protein with canonical cleavable signal peptide ("MKK" + 10*'L' + "SSVAQA" + soluble body) -> has_sp = true, tm = 0
    let sp_seq = format!(
        "MKK{}SSVAQA{}",
        "L".repeat(10),
        "ACDEFGHIKLMNPQRSTVWY".repeat(2)
    );
    // Seq 1: Coiled-coil GCN4-like 42-aa heptad repeat -> cc >= 1, tm = 0, has_sp = false
    let cc_seq = "LEQKVEELLSKNYHLENEVARLKKLVGERLEQKVEELLSKNY";
    // Seq 2: Long IDR (260 'S' residues -> longest_idr = 260, saturating u8 sentinel 255 in SoA)
    let idr260_seq = "S".repeat(260);
    // Seq 3: Moderate IDR (40 'G' residues + 20 canonical -> longest_idr = 40)
    let idr40_seq = format!("{}ACDEFGHIKLMNPQRSTVWY", "G".repeat(40));

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Topo0\n#=GF AC PF91001.1\nSECRETED_1/1-{} {sp_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Topo1\n#=GF AC PF91002.1\nCOILED_1/1-{} {cc_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Topo2\n#=GF AC PF91003.1\nIDR260_1/1-260 {idr260_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Topo3\n#=GF AC PF91004.1\nIDR40_1/1-60 {idr40_seq}\n//\n",
        sp_seq.len(),
        cc_seq.len(),
    );

    let tmp = tempfile::tempdir().unwrap();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    let vault_path = tmp.path().join("rm112_topology.pvault");
    writer.finish(&vault_path).unwrap();
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = crate::dsl::eval::context::ReaderOnlyDslEnv(reader);
    let svc = crate::dsl::eval::DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

    let eval = |q: &str| -> Vec<u32> {
        let parsed = FilterExpr::parse(q).unwrap();
        let opt = optimize_filter_expr(&parsed);
        svc.evaluate_filter_expr(&opt.expr)
            .unwrap()
            .iter()
            .collect()
    };

    assert_eq!(eval("has_signal_peptide = true"), vec![0]);
    assert_eq!(
        eval("has_signal_peptide = true AND tm_helices = 0"),
        vec![0]
    );
    assert_eq!(eval("coiled_coils >= 1"), vec![1]);
    assert_eq!(eval("longest_idr >= 30"), vec![2, 3]);
    // Sentinel-splitting query (> 254): Seq 2 has longest_idr = 260 (SoA sentinel 255 -> exact Pass 3A unpack)
    assert_eq!(eval("longest_idr >= 258"), vec![2]);
    assert_eq!(eval("longest_idr >= 265"), Vec::<u32>::new());

    // Verify sorting by longest_idr_desc, tm_helices_desc, coiled_coils_desc
    let spec_idr = MetadataFilterSpec::parse_where(Some("len >= 1"))
        .unwrap()
        .with_page(
            FilterPageRequest::new_interactive(0, Some(10))
                .with_sort(FilterSortOrder::LongestIdrDesc),
        );
    let rep_idr = svc
        .build_filter_report_from_bitmap(
            svc.evaluate_filter_expr(&spec_idr.expr).unwrap(),
            spec_idr.page,
        )
        .unwrap();
    assert_eq!(rep_idr.summary.records[0].seq_id.get(), 2);
    assert_eq!(rep_idr.summary.records[0].biophysics.longest_idr, 260);
    assert!(
        rep_idr
            .summary
            .records
            .iter()
            .any(|r| r.seq_id.get() == 0 && r.biophysics.has_signal_peptide)
    );
    assert!(
        rep_idr
            .summary
            .records
            .iter()
            .any(|r| r.seq_id.get() == 1 && r.biophysics.coiled_coils >= 1)
    );

    let spec_cc = MetadataFilterSpec::parse_where(Some("len >= 1"))
        .unwrap()
        .with_page(
            FilterPageRequest::new_interactive(0, Some(10))
                .with_sort(FilterSortOrder::CoiledCoilsDesc),
        );
    let rep_cc = svc
        .build_filter_report_from_bitmap(
            svc.evaluate_filter_expr(&spec_cc.expr).unwrap(),
            spec_cc.page,
        )
        .unwrap();
    assert_eq!(rep_cc.summary.records[0].seq_id.get(), 1);
    assert_raw_ranked_parity(svc);
}

fn assert_raw_ranked_parity<
    S: pvault_storage::backend::VaultStorage,
    E: eval::DslVaultEnv<S> + ?Sized,
>(
    svc: eval::DslEval<'_, S, E>,
) {
    // Raw vs. ranked top-K output parity across single-key sort modes, OR pushdown, and MAX_SORT_WINDOW
    let all_bm = svc.evaluate_filter_expr(&FilterExpr::All).unwrap();
    for sort in [
        FilterSortOrder::SeqIdAsc,
        FilterSortOrder::SeqIdDesc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::GravyAsc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::ProPctDesc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::MwDesc,
        FilterSortOrder::ClusterSizeDesc,
        FilterSortOrder::PctIdDesc,
    ] {
        let page = FilterPageRequest::new_interactive(1, Some(3)).with_sort(sort);
        let raw = svc.select_sorted_page_raw_ids(&all_bm, page).unwrap();
        let ranked = svc
            .select_sorted_page_ranked_ids(&all_bm, page, None)
            .unwrap();
        assert_eq!(
            ranked.iter().map(|r| r.raw_seq_id).collect::<Vec<_>>(),
            raw,
            "raw vs ranked parity failed for {sort:?}"
        );
    }

    let or_expr = FilterExpr::parse("gravy > -0.5 OR tm_helices >= 1").unwrap();
    let or_page =
        FilterPageRequest::new_interactive(0, Some(4)).with_sort(FilterSortOrder::GravyAsc);
    let or_raw = svc
        .select_sorted_page_raw_ids_for_expr(&or_expr, None, or_page)
        .unwrap();
    let or_ranked = svc
        .select_sorted_page_ranked_ids_for_expr(&or_expr, None, or_page)
        .unwrap();
    assert_eq!(
        or_ranked.iter().map(|r| r.raw_seq_id).collect::<Vec<_>>(),
        or_raw
    );

    let over_window = FilterPageRequest::new(
        0,
        u16::try_from(MAX_SORT_WINDOW + 1).unwrap(),
        FilterSortOrder::GravyAsc,
    );
    assert!(
        svc.select_sorted_page_raw_ids(&all_bm, over_window)
            .is_err()
    );
    assert!(
        svc.select_sorted_page_ranked_ids(&all_bm, over_window, None)
            .is_err()
    );
}

fn build_curated_sprot_sp_test_vault(vault_path: &std::path::Path) -> (String, String) {
    use pvault_core::types::{
        DatasetProvenance, EntropyBin, ProvenancePreset, Residue, SequenceTermini, TopologyMode,
        VaultEntityKind,
    };
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use pvault_storage::writer::{
        CuratedSignalPeptideMode, IngestCluster, IngestMember, VaultWriter,
    };
    use std::sync::Arc;

    let _ref_guard = GLOBAL_UNIPROT_REF_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let sprot_dat = b"\
ID   LONGSP_HUMAN            Reviewed;         120 AA.
AC   P01308;
OX   NCBI_TaxID=9606;
FT   SIGNAL          1..60
//
ID   NOSP_HUMAN              Reviewed;          90 AA.
AC   Q9NOSP;
OX   NCBI_TaxID=9606;
FT   TRANSMEM        40..60
//
";
    let mut ref_table = UniProtReferenceTable::new();
    ref_table
        .parse_sprot_dat_reader(&mut &sprot_dat[..])
        .unwrap();
    set_global_uniprot_reference(Some(Arc::new(ref_table)));

    // 39 soluble + 19 'I' (positions 40..=58, inside FT SIGNAL 1..60) + 62 soluble = 120 aa
    let seq_long_sp_ascii = format!(
        "M{}{}{}",
        "DEK".repeat(12),
        "I".repeat(19),
        "DEK".repeat(21)
    );
    // Looks like a strong predicted von Heijne SP, but Swiss-Prot has NO FT SIGNAL -> curated false!
    let seq_false_pos_ascii = format!("MKK{}SSVAQA{}", "L".repeat(10), "DEK".repeat(23));

    let prov = DatasetProvenance::from_preset(ProvenancePreset::UniProtSwissProt, "2025_03");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(prov)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);

    for (acc, ascii) in [
        ("sp|P01308|LONGSP_HUMAN", &seq_long_sp_ascii),
        ("sp|Q9NOSP|NOSP_HUMAN", &seq_false_pos_ascii),
    ] {
        let seq: Vec<Residue> = ascii.bytes().filter_map(Residue::from_ascii).collect();
        let slen = u16::try_from(seq.len()).unwrap();
        let member = IngestMember::centroid(acc.to_owned(), "desc".to_owned(), None, slen)
            .with_termini(SequenceTermini::BOTH_INTACT);
        writer
            .add_cluster(IngestCluster {
                family_accession: acc.to_owned(),
                family_id_name: String::new(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq,
                members: vec![member],
            })
            .unwrap();
    }
    writer.finish(vault_path).unwrap();
    set_global_uniprot_reference(None);
    (seq_long_sp_ascii, seq_false_pos_ascii)
}

#[test]
fn test_curated_swissprot_sp_5path_hydration_and_motif_soundness() {
    use crate::dsl::ast::{FilterBiophysicsMode, FilterRecordProjection};
    use crate::service::VaultService;
    use pvault_core::biophysics::SignalPeptideProvenance;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("curated_sprot.pvault");
    let (_seq_long_sp_ascii, seq_false_pos_ascii) = build_curated_sprot_sp_test_vault(&vault_path);

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    assert!(reader.has_curated_signal_peptide());
    let svc = VaultService::new(Arc::new(reader));

    // 1. WHERE has_signal_peptide = true matches ONLY P01308 (seq 0), NOT Q9NOSP (seq 1).
    let sp_true = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(Some("has_signal_peptide = true")).unwrap(),
        )
        .unwrap();
    assert_eq!(sp_true.summary.matched_seq_count, 1);
    assert_eq!(sp_true.summary.records[0].seq_id.get(), 0);
    assert!(sp_true.summary.records[0].biophysics.has_signal_peptide);
    assert_eq!(sp_true.summary.records[0].biophysics.tm_helices, 0);
    assert_eq!(
        sp_true.summary.records[0]
            .biophysics
            .signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );

    // 2. ExactResidueDecode hydration must agree 100% with SoaQuantizedFast and WHERE!
    let exact_page =
        FilterPageRequest::new_interactive(0, Some(10)).with_projection(FilterRecordProjection {
            biophysics: FilterBiophysicsMode::ExactResidueDecode,
            ..FilterRecordProjection::HOT_INDEX_ONLY
        });
    let exact_rep = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(Some("len >= 1"))
                .unwrap()
                .with_page(exact_page),
        )
        .unwrap();
    assert_eq!(exact_rep.summary.records.len(), 2);
    assert!(exact_rep.summary.records[0].biophysics.has_signal_peptide);
    assert_eq!(exact_rep.summary.records[0].biophysics.tm_helices, 0);
    assert_eq!(
        exact_rep.summary.records[0]
            .biophysics
            .signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );
    assert!(!exact_rep.summary.records[1].biophysics.has_signal_peptide);
    assert_eq!(
        exact_rep.summary.records[1]
            .biophysics
            .signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );

    // 3. lookup (by accession and exact residues) preserves curated SP without ExactBiophysSignature false-negative!
    assert_curated_sp_lookup_paths(&svc, &seq_false_pos_ascii);

    // 4. Soundness on curated FT SIGNAL 1..60: `tm_helices = 0 AND motif = 'I(19)'` MUST match P01308,
    // and `tm_helices = 0 AND motif != 'I(19)'` MUST NOT match P01308!
    let pos_motif = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(Some("tm_helices = 0 AND motif = 'I(19)'")).unwrap(),
        )
        .unwrap();
    assert_eq!(pos_motif.summary.matched_seq_count, 1);
    assert_eq!(pos_motif.summary.records[0].seq_id.get(), 0);

    let neg_motif = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(Some("tm_helices = 0 AND motif != 'I(19)'")).unwrap(),
        )
        .unwrap();
    assert!(
        neg_motif
            .summary
            .records
            .iter()
            .all(|r| r.seq_id.get() != 0)
    );
}

fn assert_curated_sp_lookup_paths(
    svc: &crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    seq_false_pos_ascii: &str,
) {
    use crate::reader::LookupQuery;
    use crate::service::LookupEnrichment;
    use pvault_core::biophysics::SignalPeptideProvenance;
    use pvault_core::types::Residue;
    use std::num::NonZeroU32;

    let lim5 = NonZeroU32::new(5).unwrap();
    for enrichment in [LookupEnrichment::FastSoa, LookupEnrichment::ExactBiophysics] {
        let by_acc = svc
            .lookup(
                LookupQuery::AccessionStem {
                    stem: "Q9NOSP",
                    limit: lim5,
                },
                enrichment,
            )
            .unwrap();
        assert_eq!(by_acc.len(), 1);
        assert!(!by_acc[0].biophysics.has_signal_peptide);
        assert_eq!(
            by_acc[0].biophysics.signal_peptide_provenance,
            Some(SignalPeptideProvenance::Curated)
        );
    }

    let fp_res: Vec<Residue> = seq_false_pos_ascii
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let by_seq = svc
        .lookup(
            LookupQuery::BySequenceHash {
                residues: &fp_res,
                limit: lim5,
            },
            LookupEnrichment::ExactBiophysics,
        )
        .unwrap();
    assert_eq!(by_seq.len(), 1);
    assert_eq!(by_seq[0].seq_id, 1);
    assert!(!by_seq[0].biophysics.has_signal_peptide);
}

#[test]
fn test_suffix_eval_cold_deferral_and_ec_wildcard_end_to_end() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use crate::dsl::eval::fused::plan::FusedAndPlan;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("suffix_ec.pvault");
    write_joint_uniprot_fixture_vault(&vault_path);

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = ReaderOnlyDslEnv(Arc::clone(&reader));
    let eval = DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

    // 1. `ec = '2.*.*'` matches the same sequence(s) as `ec ^= '2.'` and `ec = '2.4.1.15'`.
    let bm_ec_star = eval
        .evaluate_filter_expr(&FilterExpr::parse("ec = '2.*.*'").unwrap())
        .unwrap();
    let bm_ec_prefix = eval
        .evaluate_filter_expr(&FilterExpr::parse("ec ^= '2.'").unwrap())
        .unwrap();
    assert_eq!(bm_ec_star, bm_ec_prefix);
    assert!(bm_ec_star.contains(0));
    assert!(!bm_ec_star.contains(1));

    // 2. Storage-frozen `Suffix` evaluation across `gene`, `ec`, `species`, `accession`, `description`.
    let bm_gene_suf = eval
        .evaluate_filter_expr(&FilterExpr::parse("gene LIKE '%11'").unwrap())
        .unwrap();
    assert_eq!(bm_gene_suf.iter().collect::<Vec<_>>(), vec![0]);

    let bm_ec_suf = eval
        .evaluate_filter_expr(&FilterExpr::parse("ec LIKE '%.15'").unwrap())
        .unwrap();
    assert_eq!(bm_ec_suf.iter().collect::<Vec<_>>(), vec![0]);

    let bm_species_suf = eval
        .evaluate_filter_expr(&FilterExpr::parse("species LIKE '%sapiens'").unwrap())
        .unwrap();
    assert_eq!(bm_species_suf.iter().collect::<Vec<_>>(), vec![1]);

    let bm_acc_suf = eval
        .evaluate_filter_expr(&FilterExpr::parse("accession LIKE '%_ARATH'").unwrap())
        .unwrap();
    assert_eq!(bm_acc_suf.iter().collect::<Vec<_>>(), vec![0]);

    let bm_desc_suf = eval
        .evaluate_filter_expr(&FilterExpr::parse("description LIKE '%esc'").unwrap())
        .unwrap();
    assert_eq!(bm_desc_suf.len(), 2);

    // 3. Cold deferral: `Suffix` on `description` / `accession` / `family` routes to `deferred_cold_desc_exprs`
    //    when paired with a selective 1D/Tier-0 predicate.
    let cold_expr =
        FilterExpr::parse("len >= 10 AND accession LIKE '%ARATH' AND description LIKE '%esc'")
            .unwrap();
    let FilterExpr::And(children) = &cold_expr else {
        panic!("expected And");
    };
    let flat: Vec<&FilterExpr> = children.iter().collect();
    let plan = FusedAndPlan::from_flat_conjuncts_with_context(flat, None, None);
    assert_eq!(
        plan.deferred_cold_desc_exprs.len(),
        2,
        "expected both accession and description Suffix predicates to defer after Pass 1/2"
    );
}

fn build_sort_and_wave2_test_service(
    vault_path: &std::path::Path,
) -> crate::service::VaultService<pvault_storage::backend::LocalMmapStorage> {
    use crate::service::VaultService;
    use pvault_core::types::{EntropyBin, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let c0_cent: Vec<Residue> = b"WWWWWWWWWWWWWWWWWWWW"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let c0_mem_delta = pvault_core::types::SequenceDelta {
        start_pos: 0,
        ops: vec![pvault_core::types::DeltaOp::Match {
            len: std::num::NonZeroU16::new(12).unwrap(),
        }],
    };
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF00001".to_owned(),
            family_id_name: "FAM1".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; c0_cent.len()],
            centroid: c0_cent,
            members: vec![
                IngestMember::centroid("C0_CENT".to_owned(), "d0".to_owned(), None, 20),
                IngestMember::aligned_member(
                    "C0_MEM".to_owned(),
                    "d1".to_owned(),
                    None,
                    12,
                    90,
                    60,
                    c0_mem_delta,
                ),
            ],
        })
        .unwrap();

    let c1_cent: Vec<Residue> = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF00002".to_owned(),
            family_id_name: "FAM2".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; c1_cent.len()],
            centroid: c1_cent,
            members: vec![IngestMember::centroid(
                "C1_CENT".to_owned(),
                "d2".to_owned(),
                None,
                35,
            )],
        })
        .unwrap();
    writer.finish(vault_path).unwrap();
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(vault_path).unwrap()).unwrap());
    VaultService::new(reader)
}

#[test]
fn test_wave2_fail_closed_execution() {
    let tmp = tempfile::tempdir().unwrap();
    let svc = build_sort_and_wave2_test_service(&tmp.path().join("wave2_fail.pvault"));

    for where_clause in [
        "chain(plddt >= 80)",
        "protein(reviewed = true)",
        "chain_count >= 1",
    ] {
        let spec = MetadataFilterSpec::parse_where(Some(where_clause)).unwrap();
        assert!(
            svc.filter_metadata(&spec).is_ok(),
            "Wave-2B clause '{where_clause}' must execute cleanly"
        );
    }
    for sort_wire in ["plddt_desc", "resolution_asc", "gravy_asc,plddt_desc"] {
        let chain = FilterSortChain::parse_str(sort_wire).unwrap();
        for limit in [0u16, 10u16] {
            let spec = MetadataFilterSpec::new(FilterExpr::All).with_page(
                FilterPageRequest::new(0, limit, chain.primary()).with_sort_chain(chain),
            );
            assert!(
                svc.filter_metadata_with_summary(&spec).is_ok(),
                "p3d sort '{sort_wire}' with limit={limit} is now supported in Wave 2C"
            );
        }
    }
}

#[test]
fn test_centroid_len_cov_a280_live_sorting() {
    let tmp = tempfile::tempdir().unwrap();
    let svc = build_sort_and_wave2_test_service(&tmp.path().join("sort_live.pvault"));

    let clen_desc = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::CentroidLenDesc),
        ))
        .unwrap();
    assert_eq!(clen_desc.summary.records[0].accession, "C1_CENT");
    assert_eq!(clen_desc.summary.records[0].centroid_len, 35);

    let clen_asc = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::CentroidLenAsc),
        ))
        .unwrap();
    assert_eq!(clen_asc.summary.records[0].centroid_len, 20);
    assert_eq!(clen_asc.summary.records[1].centroid_len, 20);
    assert_eq!(clen_asc.summary.records[2].centroid_len, 35);

    let multi_chain = FilterSortChain::parse_str("centroid_len_desc,gravy_asc").unwrap();
    let multi_res = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, multi_chain.primary()).with_sort_chain(multi_chain),
        ))
        .unwrap();
    assert_eq!(multi_res.summary.records[0].accession, "C1_CENT");

    let cov_asc = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::CovAsc,
            )),
        )
        .unwrap();
    assert_eq!(cov_asc.summary.records[0].accession, "C0_MEM");
    assert_eq!(cov_asc.summary.records[0].cov_to_centroid, 60);

    let a280_asc = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::A280Asc,
            )),
        )
        .unwrap();
    assert_eq!(a280_asc.summary.records[0].accession, "C1_CENT");
}

#[test]
fn test_multibranch_3di_syncmer_p3d_bridge_zero_false_negatives() {
    use crate::service::eval_p3d_chain_filter_expr;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{CanonicalSpan0, Residue, State3Di, StructureSource};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;
    use std::sync::Arc;

    let parse_3di = |s: &str| -> Vec<State3Di> {
        s.bytes()
            .map(|b| State3Di::from_ascii(b).unwrap())
            .collect()
    };

    let tmp = tempfile::tempdir().unwrap();
    let p3d_path = tmp.path().join("multi_3di.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());

    // Chain 0 carries branch-0 3Di states; Chain 1 carries branch-1 3Di states; Chain 2 carries neither.
    for (acc, s3di) in [
        ("CH0_A", "YYYYEGAAIMQYYYY"),
        ("CH1_A", "YYYYSVAAGIMYYYY"),
        ("CH2_A", "YYYYYYYYYYYYYYY"),
    ] {
        let residues: Vec<Residue> = std::iter::repeat_n(Residue::A, s3di.len()).collect();
        let angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap();
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Chain {acc}"),
            tax_id: None,
            residues,
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            states_3di: parse_3di(s3di),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .unwrap();
    }
    pw.finish(&p3d_path).unwrap();

    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    // Both branches yield strict syncmer anchors (`[ACD][ACD]` at offset 2 -> hash 0 open syncmer).
    let expr_both_anchored = FilterExpr::parse(
        "motif_3di = '[EF][GH][ACD][ACD][IKL][MNP][QR]|[ST][VWY][ACD][ACD][GH][IKL][MNP]'",
    )
    .unwrap();
    let hits_both =
        eval_p3d_chain_filter_expr::<LocalMmapStorage>(&p3d, &[], &expr_both_anchored).unwrap();
    assert_eq!(
        hits_both.iter().collect::<Vec<_>>(),
        vec![0, 1],
        "Multi-branch 3Di syncmer pruning MUST union all branches (zero false negatives on branch 1+)"
    );

    // Mixed: branch 0 has syncmer anchor, branch 1 (`SVAA` short) has NO syncmer plan -> must skip syncmer pruning!
    let expr_mixed =
        FilterExpr::parse("motif_3di = '[EF][GH][ACD][ACD][IKL][MNP][QR]|SVAA'").unwrap();
    let hits_mixed =
        eval_p3d_chain_filter_expr::<LocalMmapStorage>(&p3d, &[], &expr_mixed).unwrap();
    assert_eq!(
        hits_mixed.iter().collect::<Vec<_>>(),
        vec![0, 1],
        "Mixed anchored/unanchored multi-branch 3Di motif must not prune unanchored branch"
    );
}

fn build_lane2a_ops_fixture_vault(vpath: &std::path::Path) {
    use pvault_core::types::{EntropyBin, Residue, TaxId, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let cent_seq: Vec<Residue> = std::iter::repeat_n(Residue::A, 250).collect();
    let mem_cent = IngestMember::centroid(
        "P00001_HUMAN".to_owned(),
        "Human enzyme EC=1.1.1.1 OS=Homo sapiens OX=9606 PE=1".to_owned(),
        TaxId::new(9606),
        250,
    );
    let delta = pvault_core::types::SequenceDelta {
        start_pos: 0,
        ops: vec![pvault_core::types::DeltaOp::Match {
            len: std::num::NonZeroU16::new(150).unwrap(),
        }],
    };
    let mem_delta = IngestMember::aligned_member(
        "P00002_MOUSE".to_owned(),
        "Mouse enzyme OS=Mus musculus OX=10090 PE=2".to_owned(),
        TaxId::new(10090),
        150,
        90,
        60,
        delta,
    );
    writer
        .add_cluster(IngestCluster {
            family_accession: "FAM0".to_owned(),
            family_id_name: "Enzyme".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; 250],
            centroid: cent_seq,
            members: vec![mem_cent, mem_delta],
        })
        .unwrap();
    let short_seq = vec![Residue::A, Residue::C, Residue::D, Residue::E, Residue::F];
    let mem_null = IngestMember::centroid(
        "P00003_NULL".to_owned(),
        "Unannotated peptide".to_owned(),
        None,
        5,
    );
    writer
        .add_cluster(IngestCluster {
            family_accession: "FAM1".to_owned(),
            family_id_name: "Short".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; 5],
            centroid: short_seq,
            members: vec![mem_null],
        })
        .unwrap();
    writer.finish(vpath).unwrap();
}

#[test]
fn test_wave2_lane2a_ec_utf8_centroid_len_tax_pe_null_and_species_ops() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vpath = tmp.path().join("lane2a_ops.pvault");
    build_lane2a_ops_fixture_vault(&vpath);

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath).unwrap()).unwrap());
    let env = ReaderOnlyDslEnv(Arc::clone(&reader));
    let eval_q = |q: &str| -> Vec<u32> {
        let expr = FilterExpr::parse(q).expect(q);
        DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .with_float_precision(crate::dsl::FilterFloatPrecision::Exact)
            .evaluate_filter_expr(&expr)
            .expect(q)
            .iter()
            .collect()
    };

    // P0-1: Multi-byte UTF-8 EC queries never panic and return empty.
    for q in ["ec = '€'", "ec ^= 'aα'", "ec ~= '€'"] {
        assert_eq!(eval_q(q), Vec::<u32>::new(), "UTF-8 EC query failed: {q}");
    }
    assert_eq!(eval_q("ec = 'EC:1.1.1.1'"), vec![0]);

    // P0-4: `NOT (centroid_len < 200) AND len < 190` matches delta member (seq_id=1, len=150).
    let p04_not = eval_q("NOT (centroid_len < 200) AND len < 190");
    let p04_pos = eval_q("centroid_len >= 200 AND len < 190");
    assert_eq!(p04_not, vec![1]);
    assert_eq!(p04_not, p04_pos);

    // P1-3: `tax_id NOT BETWEEN` and `pe !=`/`NOT IN`/`NOT BETWEEN` include NULL (`seq_id=2`) == `NOT (...)`.
    assert_eq!(
        eval_q("tax_id NOT BETWEEN 1 AND 20000"),
        eval_q("NOT (tax_id BETWEEN 1 AND 20000)")
    );
    assert_eq!(eval_q("tax_id NOT BETWEEN 1 AND 20000"), vec![2]);
    assert_eq!(eval_q("pe != 1"), eval_q("NOT (pe = 1)"));
    assert_eq!(eval_q("pe != 1"), vec![1, 2]);
    assert_eq!(eval_q("pe NOT IN (1, 2)"), eval_q("NOT (pe IN (1, 2))"));
    assert_eq!(eval_q("pe NOT IN (1, 2)"), vec![2]);
    assert_eq!(
        eval_q("pe NOT BETWEEN 1 AND 2"),
        eval_q("NOT (pe BETWEEN 1 AND 2)")
    );
    assert_eq!(eval_q("pe NOT BETWEEN 1 AND 2"), vec![2]);

    // P1-6: True `species` operator fidelity (`LIKE` exact, `=`, `^=`, `~=`, `LIKE '%...'`, `IN`).
    for (q, expected) in [
        ("species LIKE 'Homo'", vec![]),
        ("species LIKE 'Homo sapiens'", vec![0]),
        ("species LIKE 'HUMAN'", vec![0]),
        ("species = 'Homo'", vec![]),
        ("species = 'Homo sapiens'", vec![0]),
        ("species = 'HUMAN'", vec![0]),
        ("species ^= 'Homo'", vec![0]),
        ("species ^= 'sapiens'", vec![]),
        ("species LIKE '%sapiens'", vec![0]),
        ("species LIKE '%Homo'", vec![]),
        ("species ~= 'sapiens'", vec![0]),
        ("species IN ('Homo', 'Mus')", vec![]),
        ("species IN ('HUMAN', 'Mus musculus')", vec![0, 1]),
    ] {
        assert_eq!(eval_q(q), expected, "species operator mismatch for {q}");
    }
    let exact_ast = FilterExpr::Pred(crate::dsl::ast::FieldPredicate::Species(
        crate::dsl::ast::StringMatchPredicate::Exact {
            pattern: "Homo".to_owned(),
            polarity: crate::dsl::ast::PredicatePolarity::Positive,
        },
    ));
    assert_eq!(
        DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&exact_ast)
            .expect("exact ast")
            .iter()
            .collect::<Vec<_>>(),
        Vec::<u32>::new()
    );

    // P2-5: Negated long motif does NOT prune shorter sequences via `collect_conjunctive_len_preds`.
    assert_eq!(eval_q("motif != 'A-C-D-E-F-G-H-I-K-L'"), vec![0, 1, 2]);
}

fn build_lane2a_pvovf1_fixture_vault(
    vpath: &std::path::Path,
) -> (Vec<pvault_core::biophysics::BiophysicsSummaryDto>, Vec<u16>) {
    use pvault_core::biophysics::BiophysicsSummaryDto;
    use pvault_core::types::{EntropyBin, PolypeptideSlice, Residue, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let mut giant_pos = Vec::with_capacity(7200);
    for _ in 0..400 {
        giant_pos.extend_from_slice(&[
            Residue::C,
            Residue::P,
            Residue::W,
            Residue::K,
            Residue::T,
            Residue::N,
            Residue::Q,
            Residue::A,
        ]);
    }
    for _ in 0..1000 {
        giant_pos.extend_from_slice(&[Residue::V, Residue::T, Residue::Q, Residue::N]);
    }

    let mut neg_idr = Vec::with_capacity(400);
    neg_idr.extend(std::iter::repeat_n(Residue::D, 100));
    neg_idr.extend(std::iter::repeat_n(Residue::S, 300));

    let mut multi_tm = Vec::with_capacity(17 * 32);
    for _ in 0..17 {
        multi_tm.extend(std::iter::repeat_n(Residue::L, 22));
        multi_tm.extend(std::iter::repeat_n(Residue::D, 5));
        multi_tm.extend(std::iter::repeat_n(Residue::K, 5));
    }

    let mut off_grid = Vec::new();
    off_grid.extend(std::iter::repeat_n(Residue::A, 11));
    off_grid.extend(std::iter::repeat_n(Residue::V, 2));
    off_grid.extend(std::iter::repeat_n(Residue::D, 8));

    let mut high_a280 = Vec::with_capacity(50);
    high_a280.extend(std::iter::repeat_n(Residue::W, 40));
    high_a280.extend(std::iter::repeat_n(Residue::A, 10));

    // Physiologically neutral chain (`12 H + 100 A`, `charge ≈ -0.00303 -> charge_q = -1`,
    // `dto.net_charge_ph74 == 0.00`) proving `q == ±1` preimage lower/upper bound `0.0` has
    // zero false positives on `< 0.0` / `> 0.0` and zero false negatives on `= 0.0` / `>= 0.0`.
    let mut neutral_hist = Vec::with_capacity(112);
    neutral_hist.extend(std::iter::repeat_n(Residue::H, 12));
    neutral_hist.extend(std::iter::repeat_n(Residue::A, 100));

    // Long low-density motif carrier (`DAAK + CAAC + 4092 A`, `len = 4,100`):
    // `fcr = 2/4100 = 0.000488 -> dto.fcr = 0.000` and `a280 = 125/mw ≈ 0.000428 -> dto.a280 = 0.000`.
    // Verifies `eval(optimize(E)) == eval(E)` on `motif = '[DE]-x(2)-[RK]' AND fcr = 0` and `motif = 'C-x(2)-C' AND a280 = 0`.
    let mut long_zero_display = Vec::with_capacity(4100);
    long_zero_display.extend_from_slice(&[
        Residue::D,
        Residue::A,
        Residue::A,
        Residue::K,
        Residue::C,
        Residue::A,
        Residue::A,
        Residue::C,
    ]);
    long_zero_display.extend(std::iter::repeat_n(Residue::A, 4092));

    let seqs = [
        ("GIANT_POS", giant_pos),
        ("NEG_IDR", neg_idr),
        ("MULTI_TM", multi_tm),
        ("OFF_GRID", off_grid),
        ("HIGH_A280", high_a280),
        ("NEUTRAL_H12", neutral_hist),
        ("LONG_ZERO_DISP", long_zero_display),
    ];
    let dtos: Vec<BiophysicsSummaryDto> = seqs
        .iter()
        .map(|(_, s)| BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(s)))
        .collect();
    let exact_idrs: Vec<u16> = seqs
        .iter()
        .map(|(_, s)| pvault_core::biophysics::longest_idr_seg20(PolypeptideSlice::full_length(s)))
        .collect();

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for (idx, (acc, seq)) in seqs.iter().enumerate() {
        let slen = u16::try_from(seq.len()).unwrap();
        let mem = IngestMember::centroid((*acc).to_owned(), format!("desc {idx}"), None, slen);
        writer
            .add_cluster(IngestCluster {
                family_accession: format!("F{idx}"),
                family_id_name: format!("Fam{idx}"),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq.clone(),
                members: vec![mem],
            })
            .unwrap();
    }
    writer.finish(vpath).unwrap();
    (dtos, exact_idrs)
}

#[test]
fn test_wave2_lane2a_pvovf1_all_capped_columns_and_hybrid_float_precision() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vpath = tmp.path().join("lane2a_pvovf1_float.pvault");
    let (dtos, exact_idrs) = build_lane2a_pvovf1_fixture_vault(&vpath);

    assert!(dtos[0].mw_da > 700_000.0);
    assert!(dtos[0].cys_count >= 400 && dtos[0].pro_count >= 400 && dtos[0].trp_tyr_count >= 400);
    assert_eq!(dtos[0].tm_helices, 0);
    assert!(dtos[0].net_charge_ph74 > 70.0 && dtos[1].net_charge_ph74 < -70.0);
    assert!(dtos[2].tm_helices >= 16);
    assert!(dtos[3].gravy > 0.0 && dtos[3].gravy < 0.04);
    assert!(
        dtos[4]
            .metric_value(pvault_core::biophysics::BiophysicsMetric::Uv280Extinction)
            .unwrap()
            > 10.0
    );

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath).unwrap()).unwrap());
    assert!(
        reader
            .index_view()
            .soa_biophys()
            .and_then(|s| s.overflow())
            .is_some(),
        "expected PVOVF1 overflow table to be written for saturated proteins"
    );
    let env = ReaderOnlyDslEnv(Arc::clone(&reader));
    let eval_q = |q: &str| -> Vec<u32> {
        let expr = FilterExpr::parse(q).expect(q);
        DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .with_float_precision(crate::dsl::FilterFloatPrecision::Exact)
            .evaluate_filter_expr(&expr)
            .expect(q)
            .iter()
            .collect()
    };

    // P0-6 & P1-1: Excluded middle & exact PVOVF1 queries across saturated columns.
    let all_ids = vec![0, 1, 2, 3, 4, 5, 6];
    for (q, expected) in [
        ("mw <= 655350 OR mw > 655350", all_ids.clone()),
        ("mw >= 700000", vec![0]),
        ("cys > 255", vec![0]),
        ("seq_id = 0 AND cys > 255", vec![0]),
        ("seq_id = 1 AND cys > 255", vec![]),
        ("cys <= 280 OR cys > 280", all_ids.clone()),
        ("pro > 255", vec![0]),
        ("trp_tyr > 255", vec![0]),
        ("charge > 70.0", vec![0]),
        ("charge < -70.0", vec![1]),
        ("charge <= 70.0 OR charge > 70.0", all_ids.clone()),
        ("tm_helices >= 16", vec![2]),
        ("tm_helices <= 15 OR tm_helices > 15", all_ids.clone()),
        ("longest_idr <= 255 OR longest_idr > 255", all_ids.clone()),
        ("a280_01pct > 10.0", vec![4]),
        ("a280_01pct <= 5.10 OR a280_01pct > 5.10", all_ids),
        // Exact CysPct & ProPct on `255`-saturated sequence 0 (400/7200 = 5.56% vs clamped 3.54%).
        ("cys_pct > 4.5", vec![0]),
        ("pro_pct > 4.5", vec![0]),
        // P1-2: Off-grid & sub-bin continuous float precision.
        ("gravy > 0.0 AND gravy < 0.04", vec![3]),
        ("gravy >= 0.0 AND gravy <= 0.04", vec![3]),
    ] {
        assert_eq!(eval_q(q), expected, "PVOVF1/float mismatch for {q}");
    }
    let expected_idr_ge_260: Vec<u32> = exact_idrs
        .iter()
        .enumerate()
        .filter_map(|(i, &idr)| (idr >= 260).then_some(u32::try_from(i).unwrap()))
        .collect();
    assert!(expected_idr_ge_260.contains(&1));
    assert_eq!(eval_q("longest_idr >= 260"), expected_idr_ge_260);
    // Unoptimized contradictory LongestIdr conjunction must NOT strip `longest_idr_mask == [0; 4]`
    // after PVOVF1 SentinelOnly prefiltering (`DslEval::evaluate_filter_expr` bypasses optimizer).
    assert_eq!(
        eval_q("longest_idr < 255 AND longest_idr >= 300"),
        Vec::<u32>::new()
    );
    assert_lane2a_hybrid_float_edge_cases(&dtos, &eval_q);
    assert_lane2a_long_motif_zero_display_opt_parity(&env, &dtos);
}

fn assert_lane2a_long_motif_zero_display_opt_parity(
    env: &crate::dsl::eval::context::ReaderOnlyDslEnv<pvault_storage::backend::LocalMmapStorage>,
    dtos: &[pvault_core::biophysics::BiophysicsSummaryDto],
) {
    use crate::dsl::eval::DslEval;
    use crate::dsl::optimizer::optimize_filter_expr;
    use pvault_core::biophysics::BiophysicsMetric;

    assert_eq!(
        dtos[6].metric_value(BiophysicsMetric::FractionChargedResidues),
        Some(0.0)
    );
    assert_eq!(
        dtos[6].metric_value(BiophysicsMetric::Uv280Extinction),
        Some(0.0)
    );
    let exact_cfg = crate::dsl::optimizer::OptimizerConfig::for_vault(
        true,
        crate::dsl::FilterFloatPrecision::Exact,
    );
    for q in [
        "motif = '[DE]-x(2)-[RK]' AND fcr = 0",
        "motif = '[DE]-x(2)-[RK]' AND fcr <= 0.00009",
        "motif = '[DE]-x(2)-[RK]' AND fcr <= 0.0001",
        "motif = 'C-x(2)-C' AND a280_01pct = 0",
    ] {
        let raw = FilterExpr::parse(q).expect(q);
        let opt_exact = crate::dsl::optimizer::optimize_filter_expr_with_config(&raw, exact_cfg);
        assert!(
            !opt_exact.short_circuited_empty,
            "Exact optimizer must not fold '{q}' to Empty"
        );
        let raw_exact: Vec<u32> = DslEval::new(env, crate::dsl::eval::EvalContext::quantized())
            .with_float_precision(crate::dsl::FilterFloatPrecision::Exact)
            .evaluate_filter_expr(&raw)
            .expect(q)
            .iter()
            .collect();
        let opt_exact_ids: Vec<u32> = DslEval::new(env, crate::dsl::eval::EvalContext::quantized())
            .with_float_precision(crate::dsl::FilterFloatPrecision::Exact)
            .evaluate_filter_expr(&opt_exact.expr)
            .expect(q)
            .iter()
            .collect();
        assert_eq!(
            raw_exact,
            vec![6],
            "expected seq 6 to match '{q}' in Exact mode"
        );
        assert_eq!(
            opt_exact_ids, raw_exact,
            "Exact optimizer-evaluator divergence on '{q}'"
        );

        // In Quantized mode, `quantize_u8_sign_preserving` maps strictly >0 values to q>=1,
        // so both raw and optimized Quantized evaluations agree identically (`[]`).
        let opt_q = optimize_filter_expr(&raw);
        let raw_q: Vec<u32> = DslEval::new(env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&raw)
            .expect(q)
            .iter()
            .collect();
        let opt_q_ids: Vec<u32> = DslEval::new(env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&opt_q.expr)
            .expect(q)
            .iter()
            .collect();
        assert_eq!(
            opt_q_ids, raw_q,
            "Quantized optimizer-evaluator divergence on '{q}'"
        );
    }
}

fn assert_lane2a_hybrid_float_edge_cases(
    dtos: &[pvault_core::biophysics::BiophysicsSummaryDto],
    eval_q: &impl Fn(&str) -> Vec<u32>,
) {
    // Physiologically neutral `12 H + 100 A` (`charge_q = -1, dto.net_charge_ph74 = 0.00`).
    assert_eq!(
        dtos[5].net_charge_ph74, 0.0,
        "12 H + 100 A must display-round to 0.00 net charge"
    );
    for (q, expected) in [
        ("seq_id = 5 AND charge = 0.0", vec![5]),
        ("seq_id = 5 AND charge >= 0.0", vec![5]),
        ("seq_id = 5 AND charge <= 0.0", vec![5]),
        ("seq_id = 5 AND charge < 0.0", vec![]),
        ("seq_id = 5 AND charge > 0.0", vec![]),
    ] {
        assert_eq!(eval_q(q), expected, "neutral charge mismatch for {q}");
    }
    assert_eq!(
        eval_q("gravy >= 0.0 AND gravy <= 0.02"),
        eval_q("gravy BETWEEN 0.0 AND 0.02")
    );
    let narrow_ge_le = FilterExpr::parse("gravy >= 0.0 AND gravy <= 0.02").unwrap();
    let FilterExpr::And(children) = &narrow_ge_le else {
        panic!("expected And");
    };
    let fused_narrow =
        crate::dsl::eval::fused::plan::FusedAndPlan::from_flat_conjuncts_with_context(
            children.iter().collect(),
            None,
            None,
        );
    assert_eq!(fused_narrow.float_boundary_specs.len(), 1);
    let crate::dsl::eval::fused::plan::FloatBoundaryKind::QuantizedByteLut {
        possible_lut,
        definite_lut,
        boundary_lut,
    } = fused_narrow.float_boundary_specs[0].kind
    else {
        panic!("expected QuantizedByteLut for gravy");
    };
    assert_eq!(
        boundary_lut,
        [
            possible_lut[0] & !definite_lut[0],
            possible_lut[1] & !definite_lut[1],
            possible_lut[2] & !definite_lut[2],
            possible_lut[3] & !definite_lut[3],
        ],
        "gravy >= 0.0 AND gravy <= 0.02 boundary_lut must equal possible_lut & !definite_lut"
    );
    let exact_gravy_q = format!("gravy = {:.3}", dtos[3].gravy);
    assert_eq!(eval_q(&exact_gravy_q), vec![3]);
    let exact_pi_q = format!("pi = {:.2}", dtos[3].pi);
    assert!(eval_q(&exact_pi_q).contains(&3));
}

fn build_lane2a_arch_reader(
    dir: &std::path::Path,
) -> std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>
{
    use pvault_core::types::{EntropyBin, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let vpath = dir.join("lane2a_arch.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    // Protein P1: A (1-50), B (56-105) [gap = 6], C (120-160).
    // Protein P2: A (1-50), C (60-90), B (100-150) [intervening C between A and B!].
    // Protein P3: A (1-50), B (101-150) [gap = 51].
    let seq: Vec<Residue> = std::iter::repeat_n(Residue::A, 30).collect();
    for (fam, members) in [
        ("DOM_A", vec!["P1/1-50", "P2/1-50", "P3/1-50"]),
        ("DOM_B", vec!["P1/56-105", "P2/100-150", "P3/101-150"]),
        ("DOM_C", vec!["P1/120-160", "P2/60-90"]),
    ] {
        let mut ing_members = Vec::new();
        for (i, acc) in members.into_iter().enumerate() {
            if i == 0 {
                ing_members.push(IngestMember::centroid(
                    acc.to_owned(),
                    "dom".to_owned(),
                    None,
                    30,
                ));
            } else {
                let delta = pvault_core::types::SequenceDelta {
                    start_pos: 0,
                    ops: vec![pvault_core::types::DeltaOp::Match {
                        len: std::num::NonZeroU16::new(30).unwrap(),
                    }],
                };
                ing_members.push(IngestMember::aligned_member(
                    acc.to_owned(),
                    "dom".to_owned(),
                    None,
                    30,
                    100,
                    100,
                    delta,
                ));
            }
        }
        writer
            .add_cluster(IngestCluster {
                family_accession: fam.to_owned(),
                family_id_name: fam.to_owned(),
                col_entropy_bins: vec![EntropyBin::Conserved; 30],
                centroid: seq.clone(),
                members: ing_members,
            })
            .unwrap();
    }
    writer.finish(&vpath).unwrap();
    std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath).unwrap()).unwrap())
}

#[test]
fn test_wave2_lane2a_domain_arch_gap_negation_and_fallback_intervening() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let reader = build_lane2a_arch_reader(tmp.path());
    let env = ReaderOnlyDslEnv(Arc::clone(&reader));
    let eval_accs = |q: &str| -> Vec<String> {
        let expr = FilterExpr::parse(q).expect(q);
        let bm = DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&expr)
            .expect(q);
        let mut out: Vec<String> = bm
            .iter()
            .map(|id| {
                reader
                    .metadata()
                    .get_accession(pvault_core::types::SeqId::new(id).unwrap())
                    .unwrap()
            })
            .collect();
        out.sort();
        out
    };

    // Fallback without `.pdom` sidecar MUST load intervening C on P2 (`A~C~B` must NOT match `DOM_A~DOM_B`),
    // and protein-scoped `arch` emission (`INV-ARCH-PROTEIN-SCOPED-7`) emits ALL active domains of matching proteins.
    assert_eq!(
        eval_accs("arch = 'DOM_A~DOM_B'"),
        vec![
            "P1/1-50",
            "P1/120-160",
            "P1/56-105",
            "P3/1-50",
            "P3/101-150"
        ]
    );
    // Subset monotonicity: `eval(arch = A~B~C) ⊆ eval(arch = A~B)`
    let abc = eval_accs("arch = 'DOM_A~DOM_B~DOM_C'");
    let ab = eval_accs("arch = 'DOM_A~DOM_B'");
    assert_eq!(abc, vec!["P1/1-50", "P1/120-160", "P1/56-105"]);
    assert!(abc.iter().all(|a| ab.contains(a)));

    // 0-rep wildcard linker gap propagation:
    // - `DOM_A-[0..8]->*{0,1}~DOM_B` matches P1 (0-rep gap 6 <= 8), rejects P2 (1-rep gap A->C = 10 > 8) and P3 (0-rep gap 51 > 8)!
    // - `DOM_A-[0..10]->*{0,1}~DOM_B` matches P1 (0-rep gap 6 <= 10) and P2 (1-rep gap A->C = 10 <= 10), still rejects P3 (0-rep gap 51 > 10)!
    assert_eq!(
        eval_accs("arch = 'DOM_A-[0..8]->*{0,1}~DOM_B'"),
        vec!["P1/1-50", "P1/120-160", "P1/56-105"]
    );
    assert_eq!(
        eval_accs("arch = 'DOM_A-[0..10]->*{0,1}~DOM_B'"),
        vec![
            "P1/1-50",
            "P1/120-160",
            "P1/56-105",
            "P2/1-50",
            "P2/100-150",
            "P2/60-90"
        ]
    );

    // Negated `arch != 'DOM_A~DOM_B'` MUST strictly equal `NOT (arch = 'DOM_A~DOM_B')`
    // (`INV-DSL-SEMANTIC-TOTALITY-4`, `INV-ARCH-PROTEIN-SCOPED-7`), retaining strictly non-matching protein P2.
    assert_eq!(
        eval_accs("arch != 'DOM_A~DOM_B'"),
        eval_accs("NOT (arch = 'DOM_A~DOM_B')")
    );
    assert_eq!(
        eval_accs("arch != 'DOM_A~DOM_B'"),
        vec!["P2/1-50", "P2/100-150", "P2/60-90"]
    );
}

#[test]
fn test_wave3_max_hydro_tenths_vxx_independence_and_fmn2_pro_pct_parity() {
    use crate::dsl::FilterFloatPrecision;
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;

    let tmp = tempfile::tempdir().expect("tempdir");
    let corpus = pvault_test_utils::extremes_fixture::build_biological_extremes_corpus(tmp.path())
        .expect("build biological extremes corpus");

    for (label, reader) in [
        ("PVOVF1", corpus.pvovf1_reader),
        ("legacy", corpus.legacy_reader),
    ] {
        let env = ReaderOnlyDslEnv(reader);
        let eval_q = |q: &str, prec: FilterFloatPrecision| -> roaring::RoaringBitmap {
            let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("{label} parse `{q}`: {e}"));
            DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
                .with_float_precision(prec)
                .evaluate_filter_expr(&expr)
                .unwrap_or_else(|e| panic!("{label} eval `{q}`: {e}"))
        };
        // FMN2_HUMAN regression: exact pro=310, pro_pct ≈ 18% in BOTH Quantized and Exact!
        for prec in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
            let fmn2 = eval_q(
                "gene = 'FMN2' AND pro = 310 AND pro_pct >= 17.5 AND pro_pct <= 18.5",
                prec,
            );
            assert_eq!(
                fmn2.len(),
                1,
                "{label} ({prec:?}): FMN2_HUMAN pro_pct overflow check"
            );
            let vxx = eval_q("gene = 'VXX1' AND tm_helices = 0", prec);
            assert_eq!(
                vxx.len(),
                1,
                "{label} ({prec:?}): expected VXX*20 tm_helices == 0"
            );
        }

        // Sub-bin tenths 301..=304 around KD19 = 1.60 boundary under Exact precision
        let t301_303 = eval_q(
            "gene ^= 'HYD30' AND max_hydro_19 < 1.60",
            FilterFloatPrecision::Exact,
        );
        assert_eq!(t301_303.len(), 3, "{label}: expected HYD301..HYD303 < 1.60");
        let t304 = eval_q(
            "gene = 'HYD304' AND max_hydro_19 >= 1.60",
            FilterFloatPrecision::Exact,
        );
        assert_eq!(t304.len(), 1, "{label}: expected HYD304 >= 1.60");
    }
}

#[test]
fn test_accession_stem_isolation_and_literal_ec_dash_monotonicity() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use crate::reader::VaultReader;
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("acc_ec_exact.pvault");
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TestFam\n",
        "#=GF AC PF90100.1\n",
        "#=GS sp|Q9Z0V6|PRDX3_RAT/219-254 DE Peroxiredoxin slice A EC=2.4.1.- TaxID=10116\n",
        "#=GS sp|Q9Z0V6|PRDX3_RAT/50-120 DE Peroxiredoxin slice B EC=2.4.1.15 TaxID=10116\n",
        "#=GS sp|Q9Z0V6|PRDX3_RAT DE Peroxiredoxin full EC=2.4.1.-1 TaxID=10116\n",
        "sp|Q9Z0V6|PRDX3_RAT/219-254 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS\n",
        "sp|Q9Z0V6|PRDX3_RAT/50-120  ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRA\n",
        "sp|Q9Z0V6|PRDX3_RAT         ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRC\n",
        "//\n",
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = ReaderOnlyDslEnv(reader);
    let eval = |q: &str| -> Vec<u32> {
        let expr = FilterExpr::parse(q).unwrap();
        DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&expr)
            .unwrap()
            .iter()
            .collect()
    };

    // 1. Accession stem vs explicit domain-slice / pipe-qualified isolation (`INV-DSL-ACCESSION-STEM-EXACT-8`)
    assert_eq!(eval("accession = 'Q9Z0V6'"), vec![0, 1, 2]);
    assert_eq!(eval("accession = 'PRDX3_RAT'"), vec![0, 1, 2]);
    assert_eq!(eval("accession = 'sp|Q9Z0V6|PRDX3_RAT/219-254'"), vec![0]);
    assert_eq!(eval("accession = 'sp|Q9Z0V6|PRDX3_RAT/50-120'"), vec![1]);
    assert_eq!(eval("accession = 'sp|Q9Z0V6|PRDX3_RAT'"), vec![2]);
    assert!(eval("accession = 'sp|Q9Z0V6|PRDX3_RAT/1-5'").is_empty());
    assert!(
        eval(
            "accession = 'sp|Q9Z0V6|PRDX3_RAT/219-254' AND accession = 'sp|Q9Z0V6|PRDX3_RAT/50-120'"
        )
        .is_empty()
    );

    // 2. Literal EC `'-'` exact & prefix monotonicity (`INV-DSL-SYNTAX-STRICT-AND-EXPLAIN-9`)
    let ec_eq = eval("ec = '2.4.1.-'");
    let ec_pref = eval("ec ^= '2.4.1.-'");
    let ec_sub = eval("ec ~= '2.4.1.-'");
    assert_eq!(ec_eq, vec![0]);
    assert_eq!(ec_pref, vec![0, 2]);
    assert_eq!(ec_sub, vec![0, 2]);
    assert!(
        !ec_eq.contains(&1),
        "`ec = '2.4.1.-'` must never match 2.4.1.15"
    );
    assert!(
        !ec_pref.contains(&1),
        "`ec ^= '2.4.1.-'` must never match 2.4.1.15"
    );
    assert_eq!(eval("ec = '2.4.1.*'"), vec![0, 1, 2]);
    assert_eq!(eval("ec ^= '2.4.1.'"), vec![0, 1, 2]);
}

#[test]
fn test_cytosolic_cys_free_preset_eval_excludes_neutral_pi_zone() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_core::biophysics::BiophysicsSummaryDto;
    use pvault_core::types::{EntropyBin, PolypeptideSlice, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    // Three Cys-free, soluble (GRAVY < -0.2, max_hydro_19 < 1.2), high-complexity (entropy >= 3.2)
    // synthetic proteins spanning acidic (pI < 6.5), neutral (6.5 <= pI <= 8.0), and basic (pI > 8.0).
    let sequences = [
        ("ACIDIC_1", "DEQNSGTYAPVDENQSKTGPEDQNSTHGAVDEQNSKT"),
        ("NEUTRAL_1", "DNQSKHGRTYAPVDEQNSKTHGRVDENQSKHGQTAV"),
        ("BASIC_1", "KRQNSGTYAPVKRQNSTGHAVKRQNSGTYAPVKRQN"),
    ];

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("cytosolic_pi_zone.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let mut computed_pis = Vec::new();
    for (acc, ascii) in sequences {
        let seq: Vec<Residue> = ascii.bytes().filter_map(Residue::from_ascii).collect();
        let bio = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&seq));
        assert_eq!(bio.cys_count, 0, "{acc} must be Cys-free");
        assert!(bio.gravy < -0.2, "{acc} gravy={} must be < -0.2", bio.gravy);
        assert!(
            bio.max_hydro_19 < 1.2,
            "{acc} max_hydro_19={} must be < 1.2",
            bio.max_hydro_19
        );
        assert!(
            bio.seq_entropy >= 3.2,
            "{acc} entropy={} must be >= 3.2",
            bio.seq_entropy
        );
        computed_pis.push(bio.pi);
        let slen = u16::try_from(seq.len()).unwrap();
        writer
            .add_cluster(IngestCluster {
                family_accession: acc.to_owned(),
                family_id_name: String::new(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq,
                members: vec![IngestMember::centroid(
                    acc.to_owned(),
                    "synthetic".to_owned(),
                    None,
                    slen,
                )],
            })
            .unwrap();
    }
    assert!(computed_pis[0] < 6.5, "acidic pI={}", computed_pis[0]);
    assert!(
        (6.5..=8.0).contains(&computed_pis[1]),
        "neutral pI={}",
        computed_pis[1]
    );
    assert!(computed_pis[2] > 8.0, "basic pI={}", computed_pis[2]);
    writer.finish(&vault_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let env = ReaderOnlyDslEnv(reader);
    let expr = FilterExpr::parse("@preset:cytosolic_cys_free").unwrap();
    for ctx in [
        crate::dsl::eval::EvalContext::quantized(),
        crate::dsl::eval::EvalContext::new(FilterFloatPrecision::Exact),
    ] {
        let hits: Vec<u32> = DslEval::new(&env, ctx)
            .evaluate_filter_expr(&expr)
            .unwrap()
            .iter()
            .collect();
        assert_eq!(
            hits,
            vec![0, 2],
            "cytosolic_cys_free must accept acidic/basic proteins and exclude neutral pI 6.5..=8.0"
        );
    }
}

fn write_zero_family_fixture_vault(vault_path: &std::path::Path) {
    use pvault_core::types::{EntropyBin, Residue, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for (idx, ascii) in [
        "ACDEFGHIKLMNPQRSTVWY",
        "MNPQRSTVWYACDEFGHIKL",
        "GHIKLMNPQRSTVWYACDEF",
    ]
    .into_iter()
    .enumerate()
    {
        let seq: Vec<Residue> = ascii.bytes().filter_map(Residue::from_ascii).collect();
        let slen = u16::try_from(seq.len()).unwrap();
        writer
            .add_cluster(IngestCluster {
                family_accession: String::new(),
                family_id_name: String::new(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq,
                members: vec![IngestMember::centroid(
                    format!("NOFAM_{idx}"),
                    "no family".to_owned(),
                    None,
                    slen,
                )],
            })
            .unwrap();
    }
    writer.finish(vault_path).unwrap();
}

#[test]
fn test_zero_family_vault_family_id_negation_parity() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::metadata::FamilyMappingMode;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::sync::Arc;

    // 1. Non-empty vault with 3 sequences and 0 assigned families (`family_count() == 0`).
    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("zero_families.pvault");
    write_zero_family_fixture_vault(&vault_path);

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    assert_eq!(reader.metadata().num_seqs(), 3);
    assert_eq!(reader.metadata().family_count(), 0);
    assert_eq!(
        reader.metadata().family_mapping_mode(),
        FamilyMappingMode::GeneralDisjointBitmaps
    );

    let env = ReaderOnlyDslEnv(reader);
    let eval = |q: &str| -> Vec<u32> {
        let expr = FilterExpr::parse(q).unwrap();
        DslEval::new(&env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&expr)
            .unwrap()
            .iter()
            .collect()
    };

    for pos_q in [
        "family_id = 0",
        "family_id = 1",
        "family_id IN (0, 1, 2)",
        "family_id BETWEEN 0 AND 5",
        "family_id >= 0",
        "seq_id IN (0, 2) AND family_id IN (1, 2)",
    ] {
        assert!(
            eval(pos_q).is_empty(),
            "expected empty result on zero-family vault for `{pos_q}`"
        );
    }

    for (neg_q, not_q, expected) in [
        ("family_id != 1", "NOT (family_id = 1)", vec![0, 1, 2]),
        (
            "family_id NOT IN (1, 2)",
            "NOT (family_id IN (1, 2))",
            vec![0, 1, 2],
        ),
        (
            "family_id NOT BETWEEN 1 AND 2",
            "NOT (family_id BETWEEN 1 AND 2)",
            vec![0, 1, 2],
        ),
        (
            "seq_id IN (0, 2) AND family_id != 1",
            "seq_id IN (0, 2) AND NOT (family_id = 1)",
            vec![0, 2],
        ),
        (
            "seq_id IN (0, 2) AND family_id NOT IN (1, 2)",
            "seq_id IN (0, 2) AND NOT (family_id IN (1, 2))",
            vec![0, 2],
        ),
        (
            "seq_id IN (0, 2) AND family_id NOT BETWEEN 0 AND 5",
            "seq_id IN (0, 2) AND NOT (family_id BETWEEN 0 AND 5)",
            vec![0, 2],
        ),
    ] {
        let neg_res = eval(neg_q);
        let not_res = eval(not_q);
        assert_eq!(neg_res, expected, "unexpected result for `{neg_q}`");
        assert_eq!(neg_res, not_res, "parity mismatch: `{neg_q}` vs `{not_q}`");
    }

    // 2. Completely empty vault (0 sequences, 0 families) returns empty for both positive & negated.
    let empty_path = tmp.path().join("empty_vault.pvault");
    VaultWriter::new(TopologyMode::Monolithic)
        .finish(&empty_path)
        .unwrap();
    let empty_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&empty_path).unwrap()).unwrap());
    assert_eq!(empty_reader.metadata().num_seqs(), 0);
    assert_eq!(empty_reader.metadata().family_count(), 0);
    let empty_env = ReaderOnlyDslEnv(empty_reader);
    for q in [
        "family_id = 1",
        "family_id != 1",
        "family_id NOT IN (1, 2)",
        "NOT (family_id IN (1, 2))",
    ] {
        let expr = FilterExpr::parse(q).unwrap();
        let hits = DslEval::new(&empty_env, crate::dsl::eval::EvalContext::quantized())
            .evaluate_filter_expr(&expr)
            .unwrap();
        assert!(hits.is_empty(), "empty vault must return empty for `{q}`");
    }
}

fn make_divergent_mw_delta_member(
    acc: &str,
    cent_len: u16,
    seq: &str,
) -> pvault_storage::writer::IngestMember {
    use pvault_core::types::{DeltaOp, Residue, SequenceDelta, SequenceTermini};
    use pvault_storage::writer::IngestMember;

    let r: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let len = u16::try_from(r.len()).unwrap();
    let mut m = IngestMember::aligned_member(
        acc.to_owned(),
        "divergent mw member".to_owned(),
        None,
        len,
        40,
        90,
        SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Delete {
                len: std::num::NonZeroU16::new(cent_len).unwrap(),
            }],
        },
    )
    .with_termini(SequenceTermini::BOTH_INTACT);
    m.n_prefix = r;
    m
}

fn add_divergent_mw_singletons(writer: &mut pvault_storage::writer::VaultWriter) {
    use pvault_core::types::{EntropyBin, Residue};
    use pvault_storage::writer::{IngestCluster, IngestMember};

    for (idx, (acc, seq)) in [
        (
            "SING_IN_43600",
            format!("{}{}", "D".repeat(375), "G".repeat(8)),
        ),
        (
            "SING_OUT_43400",
            format!("{}{}", "D".repeat(373), "G".repeat(8)),
        ),
        ("SING_SHORT_20", "ACDEFGHIKLMNPQRSTVWY".to_owned()),
        ("SING_OVF_3600", "Y".repeat(4100)),
    ]
    .into_iter()
    .enumerate()
    {
        let r: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let len = u16::try_from(r.len()).unwrap();
        writer
            .add_cluster(IngestCluster {
                family_accession: format!("PF9910{idx}"),
                family_id_name: format!("SING_{idx}"),
                col_entropy_bins: vec![EntropyBin::Conserved; r.len()],
                centroid: r,
                members: vec![IngestMember::centroid(
                    acc.to_owned(),
                    "s".to_owned(),
                    None,
                    len,
                )],
            })
            .unwrap();
    }
}

fn build_divergent_cluster_mw_fixture(
    dir: &std::path::Path,
) -> (
    std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
    std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
    Vec<f32>,
) {
    use pvault_core::biophysics::AaComposition;
    use pvault_core::types::{EntropyBin, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    let to_res = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);

    let c0_cent_r = to_res(&"A".repeat(300));
    let c0_mid_in = format!("{}{}", "D".repeat(370), "G".repeat(10));
    let c0_mid_out = format!("{}{}", "D".repeat(360), "G".repeat(20));
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF99001".to_owned(),
            family_id_name: "DIV_MW".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; c0_cent_r.len()],
            centroid: c0_cent_r,
            members: vec![
                IngestMember::centroid("C0_ALA_CENT".to_owned(), "cent".to_owned(), None, 300),
                make_divergent_mw_delta_member("C0_GLY_300", 300, &"G".repeat(300)),
                make_divergent_mw_delta_member("C0_TRP_300", 300, &"W".repeat(300)),
                make_divergent_mw_delta_member("C0_MID_IN_380", 300, &c0_mid_in),
                make_divergent_mw_delta_member("C0_MID_OUT_380", 300, &c0_mid_out),
            ],
        })
        .unwrap();

    let c1_cent_r = to_res(&"W".repeat(3600));
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF99002".to_owned(),
            family_id_name: "OVF_MW".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; c1_cent_r.len()],
            centroid: c1_cent_r,
            members: vec![
                IngestMember::centroid("C1_TRP_3600".to_owned(), "giant".to_owned(), None, 3600),
                make_divergent_mw_delta_member("C1_GLY_3600", 3600, &"G".repeat(3600)),
            ],
        })
        .unwrap();

    add_divergent_mw_singletons(&mut writer);

    let pvovf1_path = dir.join("mw_exact_pvovf1.pvault");
    let legacy_path = dir.join("mw_exact_legacy.pvault");
    writer.finish(&pvovf1_path).unwrap();
    pvault_test_utils::extremes_fixture::strip_pvovf1_tail(&pvovf1_path, &legacy_path).unwrap();

    let open = |p: &std::path::Path| {
        Arc::new(VaultReader::open(LocalMmapStorage::open(p).unwrap()).unwrap())
    };
    let (pvovf1_reader, legacy_reader) = (open(&pvovf1_path), open(&legacy_path));
    assert!(
        pvovf1_reader
            .index_view()
            .soa_biophys()
            .unwrap()
            .overflow()
            .is_some()
    );
    assert!(
        legacy_reader
            .index_view()
            .soa_biophys()
            .unwrap()
            .overflow()
            .is_none()
    );

    let exact_mws: Vec<f32> = (0..pvovf1_reader.metadata().num_seqs())
        .map(|raw_id| {
            let sid = pvault_core::types::SeqId::new(raw_id).unwrap();
            let comp = AaComposition::from_residues(&pvovf1_reader.decode_sequence(sid).unwrap());
            (comp.molecular_weight_da() * 100.0).round() / 100.0
        })
        .collect();
    (pvovf1_reader, legacy_reader, exact_mws)
}

fn oracle_matches_mw_expr(expr: &FilterExpr, mw: f32) -> bool {
    match expr {
        FilterExpr::Pred(FieldPredicate::Biophysics1d { pred, .. }) => pred.matches_f32(mw),
        FilterExpr::Not(inner) => !oracle_matches_mw_expr(inner, mw),
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::VaultSeq,
            );
            oracle_matches_mw_expr(&lowered, mw)
        }
        FilterExpr::And(children) => children.iter().all(|c| oracle_matches_mw_expr(c, mw)),
        _ => unreachable!("unexpected expr in mw oracle: {expr:?}"),
    }
}

#[test]
fn test_mw_precision_exact_divergent_cluster_negation_abs_fractional_overflow_and_budget() {
    use crate::dsl::eval::DslEval;
    use crate::dsl::eval::context::ReaderOnlyDslEnv;
    use pvault_storage::config::{PvaultResourceConfig, QueryBudgetScope};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let (pvovf1_reader, legacy_reader, exact_mws) = build_divergent_cluster_mw_fixture(tmp.path());
    assert_eq!(exact_mws.len(), 11);

    let mid_in_mw = exact_mws[3];
    let ovf_mw = exact_mws[5];
    assert!((43_000.0..=44_000.0).contains(&mid_in_mw));
    assert!(ovf_mw > 655_350.0);

    let exact_queries = [
        format!("mw BETWEEN {} AND {}", mid_in_mw - 50.0, mid_in_mw + 50.0),
        format!(
            "mw NOT BETWEEN {} AND {}",
            mid_in_mw - 50.0,
            mid_in_mw + 50.0
        ),
        format!(
            "NOT (mw BETWEEN {} AND {})",
            mid_in_mw - 50.0,
            mid_in_mw + 50.0
        ),
        format!("mw = {mid_in_mw}"),
        format!("mw != {mid_in_mw}"),
        format!("ABS(mw - {mid_in_mw}) < 75.0"),
        "mw > 655350".to_owned(),
        "mw > 655349.4".to_owned(),
        format!("mw BETWEEN {} AND {}", ovf_mw - 0.25, ovf_mw + 0.25),
        "mw BETWEEN 17000 AND 22000".to_owned(),
        "mw BETWEEN 50000 AND 60000".to_owned(),
        "mw BETWEEN 200000 AND 210000".to_owned(),
    ];

    for (label, reader) in [
        ("pvovf1", Arc::clone(&pvovf1_reader)),
        ("legacy", Arc::clone(&legacy_reader)),
    ] {
        let env = ReaderOnlyDslEnv(reader);
        let eval_exact = DslEval::new(
            &env,
            crate::dsl::eval::EvalContext::new(FilterFloatPrecision::Exact),
        );
        for q in &exact_queries {
            let expr = FilterExpr::parse(q).unwrap();
            let actual: Vec<u32> = eval_exact
                .evaluate_filter_expr(&expr)
                .unwrap()
                .iter()
                .collect();
            let expected: Vec<u32> = exact_mws
                .iter()
                .enumerate()
                .filter_map(|(i, &mw)| {
                    oracle_matches_mw_expr(&expr, mw).then_some(u32::try_from(i).unwrap())
                })
                .collect();
            assert_eq!(actual, expected, "{label}: Exact MW mismatch for `{q}`");
        }
        let p_bm = eval_exact
            .evaluate_filter_expr(&FilterExpr::parse(&exact_queries[0]).unwrap())
            .unwrap();
        let np_bm = eval_exact
            .evaluate_filter_expr(&FilterExpr::parse(&exact_queries[1]).unwrap())
            .unwrap();
        assert_eq!(p_bm.len() + np_bm.len(), exact_mws.len() as u64);
        assert!((&p_bm & &np_bm).is_empty());
    }

    // Quantized mode preserves cluster-approximate member_mw_deca_da; Exact rejects divergent C0_TRP_300
    let env_q = ReaderOnlyDslEnv(Arc::clone(&pvovf1_reader));
    let q_bm = DslEval::new(&env_q, crate::dsl::eval::EvalContext::quantized())
        .evaluate_filter_expr(&FilterExpr::parse("mw BETWEEN 21000 AND 22000").unwrap())
        .unwrap();
    assert!(q_bm.contains(2));
    let exact_bm = DslEval::new(
        &env_q,
        crate::dsl::eval::EvalContext::new(FilterFloatPrecision::Exact),
    )
    .evaluate_filter_expr(&FilterExpr::parse("mw BETWEEN 21000 AND 22000").unwrap())
    .unwrap();
    assert!(!exact_bm.contains(2));

    // Fail-closed QueryBudgetScope check before .pvpack decode
    let cap = PvaultResourceConfig::global()
        .query
        .max_exact_scan_candidates
        .get()
        .get() as u64;
    let _scope = QueryBudgetScope::enter();
    let _ = QueryBudgetScope::accumulate_exact_scan_candidates(cap, 0);
    let budget_err = DslEval::new(
        &env_q,
        crate::dsl::eval::EvalContext::new(FilterFloatPrecision::Exact),
    )
    .evaluate_filter_expr(&FilterExpr::parse(&exact_queries[0]).unwrap())
    .expect_err("Exact MW filter must fail closed when QueryBudgetScope is exhausted");
    assert!(format!("{budget_err:#}").contains("budget"));
}

#[test]
fn test_dsl_spot_fixes_literal_whitespace_species_accession_family_and_protein_chain_count()
-> anyhow::Result<()> {
    use crate::service::VaultService;
    use pvault_core::types::{EntropyBin, Residue, TaxId, TopologyMode, VaultEntityKind};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let to_res = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let mut writer =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    let seq = to_res("ACDEFGHIKLMNPQRSTVWY");
    let members_spec = [
        ("sp|P62970|TRH_MOUSE", "Mus musculus", 10090u32, "PKINASE"),
        ("sp|Q11111|FLY_MUSCA", "Musca domestica", 7370u32, "FLY1"),
        ("sp|Q22222|BAN_MUSA", "Musa acuminata", 4641u32, "BAN1"),
        ("sp|P00533|EGFR_HUMAN", "Homo sapiens", 9606u32, "EGFR"),
        ("sp|Q33333|VIR_SINGLE", "Viruses", 10239u32, "VIR1"),
    ];
    for (idx, (acc, org, tid, gene)) in members_spec.iter().enumerate() {
        let m = IngestMember::centroid(
            (*acc).to_owned(),
            format!("OS={org} OX={tid} GN={gene} PE=1 SV=1"),
            TaxId::new(*tid),
            20,
        );
        writer.add_cluster(IngestCluster {
            family_accession: if idx == 0 {
                "PF00069.25".to_owned()
            } else {
                format!("PF9900{idx}.1")
            },
            family_id_name: format!("FAM_{idx}"),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            centroid: seq.clone(),
            members: vec![m],
        })?;
    }
    let path = tmp.path().join("ws_spotfix.pvault");
    writer.finish(&path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
    let svc = VaultService::new(reader);

    let eval_ids = |q: &str| -> Vec<u32> {
        svc.evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
            .unwrap()
            .iter()
            .collect()
    };

    // 1. Species boundary whitespace: `Mus ` matches ONLY Mus musculus (seq 0), NOT Musca / Musa
    assert_eq!(eval_ids("species ^= 'Mus '"), vec![0]);
    assert_eq!(eval_ids("species ^= 'Mus'"), vec![0, 1, 2]);
    assert_eq!(eval_ids("species = 'HUMAN '"), Vec::<u32>::new());
    assert_eq!(eval_ids("species IN ('HUMAN ')"), Vec::<u32>::new());
    assert_eq!(eval_ids("species ^= ' '"), Vec::<u32>::new());
    assert_eq!(eval_ids("species ENDS_WITH ' '"), Vec::<u32>::new());
    assert_eq!(eval_ids("species = ' '"), Vec::<u32>::new());
    // `species ~= ' '` matches strictly multi-word organism names (excluding single-word "Viruses")
    assert_eq!(eval_ids("species ~= ' '"), vec![0, 1, 2, 3]);
    assert_eq!(eval_ids("species = '*'"), vec![0, 1, 2, 3, 4]);

    // 2. Accession literal whitespace & monotonicity `=` ⊆ `^=` ⊆ `~=`
    assert_eq!(eval_ids("accession = 'P62970'"), vec![0]);
    for q in [
        "accession = 'P62970 '",
        "accession IN ('P62970 ')",
        "accession ^= 'P62970 '",
        "accession ^= 'sp|P62970 '",
        "accession ^= ' '",
        "accession = ' '",
    ] {
        assert!(eval_ids(q).is_empty(), "`{q}` must return 0 matches");
    }
    assert_eq!(eval_ids("accession = '*'"), vec![0, 1, 2, 3, 4]);

    // 3. Family literal whitespace & stem leakage guard (`PF00069.25 `, `PKINASE `, `' '`)
    assert_eq!(eval_ids("family = 'PF00069.25'"), vec![0]);
    assert_eq!(eval_ids("family = 'PKINASE'"), vec![0]);
    for q in [
        "family = 'PF00069.25 '",
        "family IN ('PF00069.25 ')",
        "family = 'PKINASE '",
        "family ^= 'PKIN '",
        "family ^= ' '",
        "family = ' '",
    ] {
        assert!(eval_ids(q).is_empty(), "`{q}` must return 0 matches");
    }
    assert_eq!(eval_ids("family = '*'"), vec![0, 1, 2, 3, 4]);

    // 4. `.pvault` `protein(chain_count = 0)` remains satisfiable on has_3d = false sequences
    assert_eq!(eval_ids("protein(chain_count = 0)"), vec![0, 1, 2, 3, 4]);
    Ok(())
}

#[test]
fn test_pyrrolysine_mw_and_a280_dsl_soundness() -> anyhow::Result<()> {
    use crate::dsl::eval::sort::resolve_mw_sound_interval_for_seq;
    use crate::dsl::eval::{DslEval, EvalContext};
    use crate::dsl::optimizer::{OptimizerConfig, optimize_filter_expr_with_config};
    use crate::dsl::{FilterExpr, FilterFloatPrecision};
    use pvault_core::biophysics::{BiophysicsSummaryDto, MAX_SEQ_MW_DA};
    use pvault_core::types::{EntropyBin, PolypeptideSlice, Residue, TaxId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let mut seq_yo99 = vec![Residue::Y];
    seq_yo99.extend(std::iter::repeat_n(Residue::O, 99));
    let specs = [
        ("PYL_100", vec![Residue::O; 100]),
        ("Y_PYL_99", seq_yo99),
        ("PYL_3000", vec![Residue::O; 3_000]),
        ("ALA_100", vec![Residue::A; 100]),
    ];
    let mut exact_dtos = Vec::with_capacity(specs.len());
    for (idx, (acc, seq)) in specs.iter().enumerate() {
        exact_dtos.push(BiophysicsSummaryDto::from_polypeptide(
            PolypeptideSlice::full_length(seq),
        ));
        let m = IngestMember::centroid(
            (*acc).to_owned(),
            format!("desc {acc}"),
            TaxId::new(9606),
            u16::try_from(seq.len()).expect("len fits u16"),
        );
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF9800{idx}.1"),
            family_id_name: format!("PYLFAM_{idx}"),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            centroid: seq.clone(),
            members: vec![m],
        })?;
    }

    let path = tmp.path().join("pyrrolysine_soundness.pvault");
    writer.finish(&path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
    let view = reader.index_view();
    let soa = view.soa_biophys().expect("soa_biophys");

    // 1. Saturated mean_res_mass_q == 255 on O_100 must yield a sound Dalton interval enclosing dto.mw_da
    assert_eq!(soa.mean_res_mass_q_at(0, &[]), u8::MAX);
    let mut cursor = 0usize;
    let (lo_da, hi_da) = resolve_mw_sound_interval_for_seq(&view, &[], Some(&soa), 0, &mut cursor);
    assert!(
        lo_da <= exact_dtos[0].mw_da && exact_dtos[0].mw_da <= hi_da,
        "sound interval [{lo_da}, {hi_da}] must enclose O_100 exact mw_da={}",
        exact_dtos[0].mw_da
    );

    // 2. O_3000 (> 655_350 Da at len=3000 < old 3491) must be captured in PVOVF1::MwDa
    let ovf = soa.overflow().expect("PVOVF1 overflow table");
    let exact_o3000_ovf = ovf.lookup_mw_da(2).expect("O_3000 must be in PVOVF1::MwDa");
    assert!((f64::from(exact_o3000_ovf) - f64::from(exact_dtos[2].mw_da)).abs() <= 1.0);

    let env = crate::dsl::eval::context::ReaderOnlyDslEnv(Arc::clone(&reader));
    for precision in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let opt_cfg = OptimizerConfig::for_vault(true, precision);
        let eval_raw_and_opt = |q: &str| -> Vec<u32> {
            let expr = FilterExpr::parse(q).expect(q);
            let opt = optimize_filter_expr_with_config(&expr, opt_cfg);
            let run = |e: &FilterExpr| -> Vec<u32> {
                DslEval::new(&env, EvalContext::quantized())
                    .with_float_precision(precision)
                    .evaluate_filter_expr(e)
                    .expect(q)
                    .iter()
                    .collect()
            };
            let raw_ids = run(&expr);
            assert_eq!(
                run(&opt.expr),
                raw_ids,
                "divergence on '{q}' ({precision:?})"
            );
            raw_ids
        };
        let expected_mw_23_24k = match precision {
            // Quantized `mean_res_mass_q` saturates at 187.77 Da/aa (`100 * 187.77 = 18.8 kDa`);
            // Exact mode widens `q == 255` to `MAX_RESIDUE_MASS_DA` (237.298 Da) and finds O_100 & Y+O_99.
            FilterFloatPrecision::Quantized => Vec::new(),
            FilterFloatPrecision::Exact => vec![0, 1],
        };
        assert_eq!(
            eval_raw_and_opt("mw >= 23000 AND mw <= 24000"),
            expected_mw_23_24k
        );
        assert_eq!(eval_raw_and_opt("mw >= 700000"), vec![2]);
        assert_eq!(
            eval_raw_and_opt("len <= 100 AND a280_01pct < 0.070 AND motif = 'Y'"),
            vec![1]
        );
        let high_mw = FilterExpr::parse("mw > 13000000").expect("parse");
        let opt_high = optimize_filter_expr_with_config(&high_mw, opt_cfg);
        assert!(!opt_high.short_circuited_empty && MAX_SEQ_MW_DA > 13_000_000.0);
    }
    Ok(())
}
