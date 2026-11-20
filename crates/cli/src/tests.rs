//! Unit tests for `pvault` CLI argument parsing and subcommand dispatch.

use super::*;

#[test]
fn test_cli_subcommands_and_output_format_niche() {
    assert_eq!(core::mem::size_of::<Option<CliOutputFormat>>(), 1);
    let cli = Cli::try_parse_from([
        "pvault",
        "search",
        "--vault",
        "test.pvault",
        "--seq",
        "ACDEFGHIKLMNPQRSTVWY",
        "--min-id",
        "30",
        "--min-cov",
        "50",
        "--max-eval",
        "1e-5",
        "--entropy-weighted",
        "--format",
        "m8",
    ])
    .unwrap();
    assert!(matches!(cli.command, Commands::Search(_)));

    let cli_asr = Cli::try_parse_from([
        "pvault",
        "asr",
        "--vault",
        "test.pvault",
        "--cluster-id",
        "0",
        "--model",
        "blosum62",
    ])
    .unwrap();
    assert!(matches!(cli_asr.command, Commands::Asr(_)));

    let cli_filter = Cli::try_parse_from([
        "pvault",
        "filter",
        "--vault",
        "test.pvault",
        "--where",
        "species ~= 'HUMAN' AND tax_id != 562 AND plddt >= 80",
        "--offset",
        "0",
        "--limit",
        "50",
        "--format",
        "tsv",
    ])
    .unwrap();
    assert!(matches!(cli_filter.command, Commands::Filter(_)));

    let cli_ingest_3d = Cli::try_parse_from([
        "pvault",
        "ingest-3d",
        "--input",
        "UP000000625_83333_ECOLI_v4.tar",
        "--output",
        "afdb_ecoli.p3d",
        "--source",
        "afdb",
    ])
    .unwrap();
    assert!(matches!(cli_ingest_3d.command, Commands::Ingest3d(_)));

    let cli_export_pdb = Cli::try_parse_from([
        "pvault",
        "export-pdb",
        "--vault",
        "afdb_ecoli.p3d",
        "--accession",
        "CH60_ECOLI/19-524",
        "--state",
        "0",
        "--output",
        "/tmp/out.pdb",
    ])
    .unwrap();
    assert!(matches!(cli_export_pdb.command, Commands::ExportPdb(_)));

    let cli_audit = Cli::try_parse_from([
        "pvault",
        "audit",
        "--vault",
        "test.pvault",
        "--cluster-id",
        "0",
        "--intent",
        "secreted",
        "--batch-fasta",
        "candidates.fasta",
        "--dms-window",
        "1..32",
        "--max-active-cols",
        "24",
        "--json",
    ])
    .unwrap();
    match cli_audit.command {
        Commands::Audit(ref a) => assert_eq!(a.max_active_cols, 24),
        ref other => panic!("expected Audit subcommand, got {other:?}"),
    }
}

#[test]
fn test_cli_measure_3d_and_pairing_aliases() {
    for subcmd in ["measure-3d", "measure3d"] {
        let cli_m3d = Cli::try_parse_from([
            "pvault",
            subcmd,
            "--vault",
            "afdb_ecoli.p3d",
            "--seq-id",
            "0",
            "--pairs",
            "2:10,5:32",
        ]);
        assert!(matches!(
            cli_m3d.map(|c| c.command),
            Ok(Commands::Measure3d(_))
        ));
    }

    for pairing in ["greedy", "best", "GREEDY", "BEST"] {
        let cli_cf = Cli::try_parse_from([
            "pvault",
            "colabfold",
            "--vault",
            "test.pvault",
            "--fasta",
            r">101\nACDEFGHIKLMNPQRSTVWY",
            "--output",
            "/tmp/out.a3m",
            "--pairing",
            pairing,
        ]);
        match cli_cf.map(|c| c.command) {
            Ok(Commands::Colabfold(args)) => {
                assert_eq!(args.pairing, CliPairingStrategy::Greedy);
            }
            other => panic!("expected Colabfold subcommand, got {other:?}"),
        }
    }
}

#[test]
fn test_all_cli_subcommands_documented_in_oss_docs() {
    use clap::CommandFactory;
    let cli_guide = include_str!("../../../docs/cli-guide.md");
    let ingestion_guide = include_str!("../../../docs/ingestion.md");
    let cmd = Cli::command();
    let mut count = 0usize;
    for sub in cmd.get_subcommands() {
        let name = sub.get_name();
        if name == "help" {
            continue;
        }
        count += 1;
        let in_cli = cli_guide.contains(name);
        let in_ingest = ingestion_guide.contains(name);
        assert!(
            in_cli || in_ingest,
            "CLI subcommand '{name}' is missing from both pvault/docs/cli-guide.md and pvault/docs/ingestion.md (INV-DOC-SURFACE-SYNC-5)"
        );
    }
    assert_eq!(count, 18, "Expected 18 canonical pvault CLI subcommands");

    for flag in ["--include-rescue", "--rescue"] {
        let parsed = Cli::try_parse_from([
            "pvault",
            "audit",
            "--vault",
            "test.pvault",
            "--construct-seq",
            "MKTIILSYL",
            flag,
        ]);
        match parsed.map(|c| c.command) {
            Ok(Commands::Audit(args)) => assert!(args.include_rescue),
            other => panic!("expected Audit subcommand for {flag}, got {other:?}"),
        }
    }

    let refresh_parsed = Cli::try_parse_from([
        "pvault",
        "merge-3d",
        "--output",
        "data/structures.p3d",
        "--refresh-p3djoin",
        "--vault",
        "data/sprot2503.pvault,data/pfam_a.pvault",
    ]);
    match refresh_parsed.map(|c| c.command) {
        Ok(Commands::Merge3d(args)) => {
            assert!(args.refresh_p3djoin);
            assert!(args.input.is_empty());
            assert_eq!(args.vault.len(), 2);
        }
        other => panic!("expected Merge3d --refresh-p3djoin, got {other:?}"),
    }
}

#[test]
fn test_cli_filter_metric_sort_all_window_guard_and_seq_id_desc_stream() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("cli_filter_guard.pvault");
    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID CliFam\n#=GF AC PF97001.1\n",
        "C_SEQ0/1-12 ACDEFGHIKLMN\n",
        "C_SEQ1/1-12 ACDEFGHIKLMF\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    // 1. `--sort gravy_desc --all` must fail fast with MAX_SORT_WINDOW error
    let metric_all_args = FilterArgs {
        vault: vec![vault_path.clone()],
        where_clause: Some("len >= 10".to_owned()),
        sort: Some("gravy_desc".to_owned()),
        offset: 0,
        limit: 50,
        all: true,
        explain: false,
        float_precision: crate::CliFloatPrecision::Quantized,
        format: CliOutputFormat::Fasta,
    };
    let err = cmd_filter(&metric_all_args, None)
        .expect_err("metric sort with --all must fail MAX_SORT_WINDOW check");
    assert!(err.to_string().contains("MAX_SORT_WINDOW"));

    // 2. `--sort seq_id_desc --all` succeeds (unbounded ordinal reverse streaming)
    let ordinal_all_args = FilterArgs {
        sort: Some("seq_id_desc".to_owned()),
        ..metric_all_args
    };
    cmd_filter(&ordinal_all_args, None)?;

    Ok(())
}

#[test]
fn test_cli_refresh_pdom_and_search_3di_mode_aware_flags() -> anyhow::Result<()> {
    let pdom_cli = Cli::try_parse_from([
        "pvault",
        "refresh-pdom",
        "data/pfam_a.pvault",
        "--output",
        "/tmp/pfam_a.dom.pdom",
        "--no-reference-join",
        "--json",
    ])?;
    match pdom_cli.command {
        Commands::RefreshPdom(args) => {
            assert_eq!(args.vault_path()?, PathBuf::from("data/pfam_a.pvault"));
            assert_eq!(args.output, Some(PathBuf::from("/tmp/pfam_a.dom.pdom")));
            assert!(args.reference.no_reference_join);
            assert!(args.json);
        }
        other => panic!("expected RefreshPdom, got {other:?}"),
    }

    // `--chain-3d` defaults `min_pct_id` to 0 while `--seq` defaults `min_pct_id` to 20!
    let search_3di_default = Cli::try_parse_from([
        "pvault",
        "search",
        "--vault",
        "structures.p3d",
        "--chain-3d",
        "AF-P00533-F1",
        "--min-pct-id-3di",
        "35",
        "--max-e-value",
        "1e-3",
        "--dedup-by-protein",
    ])?;
    match search_3di_default.command {
        Commands::Search(args) => {
            assert_eq!(args.min_id, None);
            assert_eq!(args.min_pct_id_3di, 35);
            assert!(args.dedup_by_protein);
            match args.target.resolve(args.min_id, args.min_pct_id_3di)? {
                CliSearchMode::Structural3Di {
                    min_pct_id,
                    min_pct_id_3di,
                    ..
                } => {
                    assert_eq!(min_pct_id.get(), 0);
                    assert_eq!(min_pct_id_3di.get(), 35);
                }
                other => panic!("expected Structural3Di, got {other:?}"),
            }
        }
        other => panic!("expected Search, got {other:?}"),
    }

    let search_seq_default = Cli::try_parse_from([
        "pvault",
        "search",
        "--vault",
        "test.pvault",
        "--seq",
        "ACDEFGHIKLMNPQRSTVWY",
    ])?;
    match search_seq_default.command {
        Commands::Search(args) => match args.target.resolve(args.min_id, args.min_pct_id_3di)? {
            CliSearchMode::HomologQuery { min_pct_id, .. } => {
                assert_eq!(min_pct_id.get(), 20);
            }
            other => panic!("expected HomologQuery, got {other:?}"),
        },
        other => panic!("expected Search, got {other:?}"),
    }
    Ok(())
}

#[test]
fn test_cli_colabfold_pass_mode_and_two_pass_flags() -> anyhow::Result<()> {
    // `pvault colabfold`: defaults to TwoPassForced, honors --pass-mode & --two-pass, rejects conflicts
    assert_eq!(core::mem::size_of::<Option<CliPassMode>>(), 1);
    let cf_default = Cli::try_parse_from([
        "pvault",
        "colabfold",
        "--vault",
        "test.pvault",
        "--fasta",
        ">q\nACDEF",
        "--output",
        "/tmp/out.tar.gz",
    ])?;
    match cf_default.command {
        Commands::Colabfold(args) => {
            assert_eq!(
                args.resolve_pass_mode(),
                HomologSearchPassMode::TwoPassForced
            );
        }
        other => panic!("expected Colabfold, got {other:?}"),
    }
    for (flag_val, expected) in [
        ("fast", HomologSearchPassMode::SinglePassFast),
        ("adaptive", HomologSearchPassMode::TwoPassAdaptive),
        ("two_pass", HomologSearchPassMode::TwoPassForced),
        ("three_pass", HomologSearchPassMode::ThreePassIterative),
    ] {
        let parsed = Cli::try_parse_from([
            "pvault",
            "colabfold",
            "--vault",
            "test.pvault",
            "--fasta",
            ">q\nACDEF",
            "--output",
            "/tmp/out.tar.gz",
            "--pass-mode",
            flag_val,
        ])?;
        match parsed.command {
            Commands::Colabfold(args) => assert_eq!(args.resolve_pass_mode(), expected),
            other => panic!("expected Colabfold, got {other:?}"),
        }
    }
    let cf_two_pass = Cli::try_parse_from([
        "pvault",
        "colabfold",
        "--vault",
        "test.pvault",
        "--fasta",
        ">q\nACDEF",
        "--output",
        "/tmp/out.tar.gz",
        "--two-pass",
    ])?;
    match cf_two_pass.command {
        Commands::Colabfold(args) => {
            assert!(args.two_pass);
            assert_eq!(
                args.resolve_pass_mode(),
                HomologSearchPassMode::TwoPassForced
            );
        }
        other => panic!("expected Colabfold, got {other:?}"),
    }
    assert!(
        Cli::try_parse_from([
            "pvault",
            "colabfold",
            "--vault",
            "test.pvault",
            "--fasta",
            ">q\nACDEF",
            "--output",
            "/tmp/out.tar.gz",
            "--pass-mode",
            "fast",
            "--two-pass",
        ])
        .is_err(),
        "--pass-mode and --two-pass must conflict cleanly via clap"
    );
    Ok(())
}

fn write_cli_query_fixtures(tmp_dir: &std::path::Path) -> anyhow::Result<()> {
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let sto1 =
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF00069.1\nP10001 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let sto2 = "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF00001.1\nQ20002 ACDEFGHIKLMN\n//\n";
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto1.as_bytes()), |c| w1.add_cluster(c))?;
    w1.finish(&tmp_dir.join("sprot.pvault"))?;
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto2.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&tmp_dir.join("pfam_a.pvault"))?;

    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp_dir);
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    pw.add_chain(P3dChainInput {
        accession: "2XYZ_A".to_owned(),
        secondary_accession: None,
        description: "CLI query test structure".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.5),
        source: StructureSource::WwPdb,
        col0_quality_q: 24,
        col1_worst_quality_q: 36,
        residues,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&tmp_dir.join("structures.p3d"))?;
    Ok(())
}

#[test]
fn test_cli_query_subcommand_parse_and_execute_vault_union_and_structures() -> anyhow::Result<()> {
    let parsed = Cli::try_parse_from([
        "pvault",
        "query",
        "FROM sprot WHERE len >= 10 ORDER BY len_desc LIMIT 5 SELECT accession, len",
        "--data-dir",
        "data",
        "--explain",
        "--output",
        "out.json",
    ])?;
    match parsed.command {
        Commands::Query(args) => {
            assert!(args.explain);
            assert_eq!(args.data_dir, Some(PathBuf::from("data")));
            assert_eq!(args.output, Some(PathBuf::from("out.json")));
        }
        other => panic!("expected Query, got {other:?}"),
    }

    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;

    // 1. UNION query written to --output JSON
    let union_out = tmp.path().join("union.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE len >= 10 ORDER BY len_desc LIMIT 5 SELECT accession, len".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            explain: false,
            float_precision: None,
            output: Some(union_out.clone()),
        },
        None,
    )?;
    let union_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&union_out)?)?;
    assert_eq!(union_val["kind"].as_str(), Some("vaults"));
    assert_eq!(union_val["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(
        union_val["records"][0]["accession"].as_str(),
        Some("P10001")
    );

    // 2. FROM structures + --explain written to --output JSON
    let struct_out = tmp.path().join("struct.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM structures WHERE source = 'wwpdb' ORDER BY resolution_asc LIMIT 5"
                .to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            explain: false,
            float_precision: None,
            output: Some(struct_out.clone()),
        },
        None,
    )?;
    let struct_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&struct_out)?)?;
    assert_eq!(struct_val["kind"].as_str(), Some("structures"));
    assert_eq!(struct_val["matched_chain_count"].as_u64(), Some(1));
    assert_eq!(
        struct_val["chains"][0]["accession"].as_str(),
        Some("2XYZ_A")
    );

    let exp_out = tmp.path().join("struct_explain.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM structures WHERE plddt >= 80".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            explain: true,
            float_precision: None,
            output: Some(exp_out.clone()),
        },
        None,
    )?;
    let exp_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&exp_out)?)?;
    assert_eq!(exp_val["kind"].as_str(), Some("explain"));
    assert_eq!(
        exp_val["plan"]["top_level_strategy"].as_str(),
        Some("p3d_chain_universe")
    );
    Ok(())
}
