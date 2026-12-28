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
        "lg",
    ])
    .unwrap();
    assert!(matches!(cli_asr.command, Commands::Asr(_)));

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
        Commands::Audit(ref a) => {
            assert_eq!(a.max_active_cols, Some(24));
            assert_eq!(a.include_epistasis, None);
            assert_eq!(a.include_curves, None);
        }
        ref other => panic!("expected Audit subcommand, got {other:?}"),
    }
}

#[test]
fn test_cli_retired_subcommand_and_flags_rejected() {
    for argv in [
        &["pvault", "filter", "--vault", "test.pvault"][..],
        &[
            "pvault",
            "search",
            "--vault",
            "test.pvault",
            "--pattern",
            "C-x(2)-C",
        ],
        &[
            "pvault",
            "search",
            "--vault",
            "test.pvault",
            "--chain-3d",
            "1ABC_A",
            "--min-plddt",
            "80",
        ],
        &[
            "pvault",
            "search",
            "--vault",
            "test.pvault",
            "--chain-3d",
            "1ABC_A",
            "--max-b-factor",
            "30",
        ],
        &[
            "pvault",
            "msa",
            "--vault",
            "test.pvault",
            "--cluster-id",
            "0",
            "--output",
            "o.a3m",
            "--min-pct-id",
            "30",
        ],
        &[
            "pvault",
            "msa",
            "--vault",
            "test.pvault",
            "--cluster-id",
            "0",
            "--output",
            "o.a3m",
            "--min-cov",
            "70",
        ],
        &[
            "pvault",
            "measure-3d",
            "--vault",
            "structures.p3d",
            "--constellation",
            "S-H:2.5..5.5",
        ],
        &[
            "pvault",
            "score-dms",
            "--mode",
            "standalone",
            "--track",
            "dms-subs",
            "--reference",
            "ref.csv",
            "--assays-dir",
            "assays",
            "--out-dir",
            "out",
            "--msa-dir",
            "msa",
            "--msa-only-column",
            "pvault_msa_only",
        ],
    ] {
        assert!(
            Cli::try_parse_from(argv).is_err(),
            "retired CLI invocation must fail: {argv:?}"
        );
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

    // D1.8: leading-hyphen gapped construct sequence & visible `--pairing best` alias
    let cli_gapped = Cli::try_parse_from([
        "pvault",
        "audit",
        "--vault",
        "test.pvault",
        "--construct-seq",
        "---MNIFEMLRIDEGLRLKIY",
        "--pairing",
        "best",
    ]);
    match cli_gapped.map(|c| c.command) {
        Ok(Commands::Audit(args)) => {
            assert_eq!(args.construct_seq.as_deref(), Some("---MNIFEMLRIDEGLRLKIY"));
            assert_eq!(args.pairing, CliPairingStrategy::Greedy);
        }
        other => {
            panic!("expected Audit subcommand with leading-hyphen construct-seq, got {other:?}")
        }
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
fn test_extract_vep_train_cli_flags() {
    let vep_parsed = Cli::try_parse_from([
        "pvault",
        "extract-vep-train",
        "--p3d",
        "structures.p3d",
        "--u30-vault",
        "u30.pvault",
        "--sprot-vault",
        "sprot.pvault",
        "--tax",
        "tax.pvtax",
        "--out-dir",
        "vep_shards",
        "--limit",
        "1000",
        "--threads",
        "6",
        "--json",
    ]);
    match vep_parsed.map(|c| c.command) {
        Ok(Commands::ExtractVepTrain(args)) => {
            assert_eq!(args.limit, Some(1000));
            assert_eq!(args.threads, 6);
            assert!(args.json);
            assert_eq!(args.min_seq_len, 32);
            assert_eq!(args.max_seq_len, 2_048);
        }
        other => panic!("expected ExtractVepTrain subcommand, got {other:?}"),
    }
}

#[test]
fn test_extract_gemme34_sidecar_cli_parse() {
    let g34_parsed = Cli::try_parse_from([
        "pvault",
        "extract-gemme34-sidecar",
        "--shards-dir",
        "shards_v4",
        "--out-dir",
        "sidecars_g34",
        "--uniref30-vault",
        "uniref30.pvault",
        "--pfam-vault",
        "pfam_a.pvault",
        "--p3d-vault",
        "structures.p3d",
        "--verify-against-shard-sec34",
        "--threads",
        "8",
        "--json",
    ]);
    match g34_parsed.map(|c| c.command) {
        Ok(Commands::ExtractGemme34Sidecar(args)) => {
            assert!(args.verify_against_shard_sec34);
            assert_eq!(args.threads, 8);
            assert!(args.json);
        }
        other => panic!("expected ExtractGemme34Sidecar subcommand, got {other:?}"),
    }
}

#[test]
fn test_score_variants_subcommand_cli_parse() {
    let sv_parsed = Cli::try_parse_from([
        "pvault",
        "score-variants",
        "--seq",
        "ACDEFGHIKLMNPQRSTVWY",
        "--variants",
        "A1V,A1V:C2S,del5-7,ins5_GG,Y20*",
        "--format",
        "json",
    ])
    .expect("score-variants CLI parse");
    match sv_parsed.command {
        Commands::ScoreVariants(ref sv) => {
            assert_eq!(sv.target.seq.as_deref(), Some("ACDEFGHIKLMNPQRSTVWY"));
            assert_eq!(sv.format, CliScoreVariantsFormat::Json);
        }
        ref other => panic!("expected ScoreVariants subcommand, got {other:?}"),
    }
}

#[test]
fn test_optimize_construct_subcommand_cli_parse() {
    let parsed = Cli::try_parse_from([
        "pvault",
        "optimize-construct",
        "--seq",
        "ACDEFGHIKLMNPQRSTVWY",
        "--min-muts",
        "2",
        "--max-muts",
        "4",
        "--no-auto-lock-functional",
        "--lock-sites",
        "1,5-7",
        "--allowed-aas",
        "10=V,I,L",
        "--strategy",
        "beam",
        "--top-k",
        "6",
        "--min-hamming",
        "2",
        "--seed",
        "77",
        "--no-developability",
        "--enforce-developability-constraints",
        "--intent",
        "secreted",
        "--host",
        "mammalian",
        "--format",
        "fasta",
    ])
    .expect("optimize-construct CLI parse");
    match parsed.command {
        Commands::OptimizeConstruct(ref opt) => {
            assert_eq!(opt.target.seq.as_deref(), Some("ACDEFGHIKLMNPQRSTVWY"));
            assert_eq!(opt.min_muts, 2);
            assert_eq!(opt.max_muts, 4);
            assert!(opt.lock_flags.no_auto_lock_functional);
            assert_eq!(opt.lock_sites.as_deref(), Some("1,5-7"));
            assert_eq!(opt.allowed_aas.as_deref(), Some("10=V,I,L"));
            assert_eq!(opt.strategy, CliOptimizeStrategy::Beam);
            assert_eq!(opt.top_k, 6);
            assert_eq!(opt.min_hamming, 2);
            assert_eq!(opt.seed, 77);
            assert!(opt.no_developability);
            assert!(opt.enforce_developability_constraints);
            assert_eq!(opt.intent, CliCompartmentIntent::Secreted);
            assert_eq!(opt.host, Some(CliExpressionHost::Mammalian));
            assert_eq!(opt.format, CliOptimizeFormat::Fasta);
        }
        ref other => panic!("expected OptimizeConstruct subcommand, got {other:?}"),
    }
}

#[test]
fn test_standalone_topo_cli_flag_parsing() {
    let standalone_topo = Cli::try_parse_from([
        "pvault",
        "topo",
        "proteins.fasta",
        "--mode",
        "1d",
        "--lineage",
        "euk",
        "--format",
        "3line",
        "--topo-model",
        "models/pvtopo05_5fold.pvtopo",
        "--output",
        "out.3line",
    ])
    .expect("parse standalone pvault topo");
    match standalone_topo.command {
        Commands::Topo(t) => {
            assert_eq!(
                t.input.as_deref(),
                Some(std::path::Path::new("proteins.fasta"))
            );
            assert_eq!(t.mode, CliTopoMode::Seq1d);
            assert_eq!(t.lineage, CliTopoLineage::Euk);
            assert_eq!(t.format, CliTopoFormat::ThreeLine);
            assert!(!t.json);
            assert_eq!(t.output.as_deref(), Some(std::path::Path::new("out.3line")));
        }
        ref other => panic!("expected Topo subcommand, got {other:?}"),
    }
    let standalone_topo_json =
        Cli::try_parse_from(["pvault", "topo", "--seq", "MKTLLLTLVVVTIVCLDLGY", "--json"])
            .expect("parse pvault topo --json");
    match standalone_topo_json.command {
        Commands::Topo(t) => {
            assert!(t.json);
            assert_eq!(t.mode, CliTopoMode::Auto);
            assert_eq!(t.lineage, CliTopoLineage::Auto);
        }
        ref other => panic!("expected Topo subcommand, got {other:?}"),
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
    assert_eq!(count, 27, "Expected 27 canonical pvault CLI subcommands");

    let topo_parsed = Cli::try_parse_from([
        "pvault",
        "extract-topo-train",
        "--u30-vault",
        "u30.pvault",
        "--sprot-vault",
        "sprot.pvault",
        "--p3d",
        "structures.p3d",
        "--tax",
        "tax.pvtax",
        "--sorting-tm-tsv",
        "sorting.tsv",
        "--soluble-pe1-tsv",
        "soluble.tsv",
        "--exclude-tsv",
        "holdout_a.tsv",
        "--exclude-fasta",
        "holdout_b.3line.fasta",
        "--out-dir",
        "out_shards",
        "--bias-audit-report",
        "audit.md",
    ]);
    match topo_parsed.map(|c| c.command) {
        Ok(Commands::ExtractTopoTrain(args)) => {
            assert_eq!(args.exclude_tsv.len(), 1);
            assert_eq!(args.exclude_fasta.len(), 1);
            assert!(args.bias_audit_report.is_some());
            assert!(args.supplement_sorting_tsv.is_empty());
            assert!(!args.scan_p3d_beta_omp);
            assert_eq!(args.shard_format, CliTopoShardFormat::V4);
            assert_eq!(args.evidence_policy, CliTopoEvidencePolicy::StrictV4);
            assert_eq!(args.silver_slab_policy, CliTopoSilverSlabPolicy::Disabled);
            assert_eq!(args.cv_mode, CliTopoCvMode::PairwiseSw);
            assert!(args.loc10_tsv.is_empty());
            assert!(args.pfam_vault.is_none());
            assert!(args.pfam_clans.is_none());
        }
        other => panic!("expected ExtractTopoTrain subcommand, got {other:?}"),
    }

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
        assert!(
            parsed.is_err(),
            "retired rescue flag {flag} must be rejected by CLI parser"
        );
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
fn test_extract_topo_train_v2_additive_flags() {
    let topo_v2_parsed = Cli::try_parse_from([
        "pvault",
        "extract-topo-train",
        "--u30-vault",
        "u30.pvault",
        "--sprot-vault",
        "sprot.pvault",
        "--p3d",
        "structures.p3d",
        "--tax",
        "tax.pvtax",
        "--sorting-tm-tsv",
        "sorting.tsv",
        "--supplement-sorting-tsv",
        "supp1.tsv",
        "--supplement-sorting-tsv",
        "supp2.tsv",
        "--soluble-pe1-tsv",
        "soluble.tsv",
        "--extra-soluble-tsv",
        "hard_neg.tsv",
        "--memprotmd-tsv",
        "memprotmd.tsv",
        "--nag-anchors-tsv",
        "nag.tsv",
        "--loc10-tsv",
        "loc10.tsv",
        "--pfam-vault",
        "pfam_a.pvault",
        "--pfam-clans",
        "Pfam-A.clans.tsv.gz",
        "--out-dir",
        "out_v2",
        "--scan-p3d-beta-omp",
        "--shard-format",
        "v1",
        "--evidence-policy",
        "legacy-v2",
        "--silver-slab-policy",
        "pdb-beta-omp-only",
        "--cv-mode",
        "cluster-only",
    ]);
    match topo_v2_parsed.map(|c| c.command) {
        Ok(Commands::ExtractTopoTrain(args)) => {
            assert_eq!(args.supplement_sorting_tsv.len(), 2);
            assert_eq!(args.extra_soluble_tsv.len(), 1);
            assert_eq!(args.memprotmd_tsv.len(), 1);
            assert_eq!(args.nag_anchors_tsv.len(), 1);
            assert_eq!(args.loc10_tsv.len(), 1);
            assert!(args.pfam_vault.is_some());
            assert!(args.pfam_clans.is_some());
            assert!(args.scan_p3d_beta_omp);
            assert_eq!(args.shard_format, CliTopoShardFormat::V1);
            assert_eq!(args.evidence_policy, CliTopoEvidencePolicy::LegacyV2);
            assert_eq!(
                args.silver_slab_policy,
                CliTopoSilverSlabPolicy::PdbBetaOmpOnly
            );
            assert_eq!(args.cv_mode, CliTopoCvMode::ClusterOnly);
        }
        other => panic!("expected ExtractTopoTrain v2 flags, got {other:?}"),
    }
}

#[test]
fn test_cli_query_all_limit_conflict_ranked_guard_and_streaming() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;

    // 1. `--all` + explicit LIMIT must fail before touching output file
    let bad_out = tmp.path().join("never_created.json");
    let err = cmd_query(
        &QueryArgs {
            statement: "FROM sprot WHERE len >= 10 LIMIT 5".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(bad_out.clone()),
        },
        None,
    )
    .expect_err("--all with explicit LIMIT must fail");
    assert!(err.to_string().contains("Cannot combine --all"));
    assert!(!bad_out.exists());

    // 2. Ranked --all window guard rejects matched_count > MAX_SORT_WINDOW
    let win_err = crate::commands::query::validate_ranked_all_window(
        pvault_query::dsl::MAX_SORT_WINDOW + 1,
        "gravy_desc",
        "sequences",
    )
    .expect_err("must reject > MAX_SORT_WINDOW");
    assert!(win_err.to_string().contains("MAX_SORT_WINDOW"));

    // 3. `--all` ordinal streaming across UNION in JSON, TSV, and GROUP BY cluster
    let all_json = tmp.path().join("all_union.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE len >= 10 ORDER BY seq_id_desc".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: true,
            explain: false,
            output: Some(all_json.clone()),
        },
        None,
    )?;
    let parsed_all: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&all_json)?)?;
    assert_eq!(parsed_all["all"].as_bool(), Some(true));
    assert!(parsed_all["limit"].is_null());
    assert_eq!(parsed_all["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(parsed_all["records"].as_array().map(Vec::len), Some(2));
    assert!(parsed_all["length_bucket_histogram"].is_array());
    assert_eq!(parsed_all["length_bucket_histogram"][0]["label"], "<100");
    assert_eq!(parsed_all["length_bucket_histogram"][0]["count"], 2);

    // 4. GROUP BY cluster --all TSV with SELECT projection
    let grp_tsv = tmp.path().join("clusters_all.tsv");
    cmd_query(
        &QueryArgs {
            statement:
                "FROM sprot UNION pfam_a WHERE len >= 10 GROUP BY cluster SELECT vault, cluster_id, matched_members"
                    .to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Tsv,
            all: true,
            histograms: false,
            explain: false,
            output: Some(grp_tsv.clone()),
        },
        None,
    )?;
    let tsv_text = std::fs::read_to_string(&grp_tsv)?;
    assert_eq!(
        tsv_text.lines().next(),
        Some("vault\tcluster_id\tmatched_member_count")
    );
    assert_eq!(tsv_text.lines().count(), 3);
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
                other @ CliSearchMode::HomologQuery { .. } => {
                    panic!("expected Structural3Di, got {other:?}")
                }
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
            other @ CliSearchMode::Structural3Di { .. } => {
                panic!("expected HomologQuery, got {other:?}")
            }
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

    // 1. UNION query written to --output JSON (default histograms=false omits histograms)
    let union_out = tmp.path().join("union.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE len >= 10 ORDER BY len_desc LIMIT 5 SELECT accession, len".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: false,
            histograms: false,
            explain: false,
            output: Some(union_out.clone()),
        },
        None,
    )?;
    let union_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&union_out)?)?;
    assert_eq!(union_val["kind"].as_str(), Some("vaults"));
    assert_eq!(union_val["matched_seq_count"].as_u64(), Some(2));
    assert!(union_val.get("length_bucket_histogram").is_none());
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
            all: false,
            histograms: false,
            explain: false,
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
            all: false,
            histograms: false,
            explain: true,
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

#[test]
fn test_cli_query_reverse_p3d_sorts() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;
    for order in [
        "plddt_asc",
        "resolution_desc",
        "hinge_rmsd_asc",
        "helix_pct_asc",
        "sheet_pct_asc",
    ] {
        let rev_out = tmp.path().join(format!("struct_{order}.json"));
        cmd_query(
            &QueryArgs {
                statement: format!("FROM structures ORDER BY {order} LIMIT 5"),
                vault: Vec::new(),
                data_dir: Some(tmp.path().to_path_buf()),
                format: CliOutputFormat::Json,
                all: false,
                histograms: false,
                explain: false,
                output: Some(rev_out.clone()),
            },
            None,
        )?;
        let rev_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&rev_out)?)?;
        assert_eq!(rev_val["kind"].as_str(), Some("structures"));
        assert_eq!(rev_val["sort"].as_str(), Some(order));
        assert_eq!(rev_val["chains"][0]["accession"].as_str(), Some("2XYZ_A"));
    }
    Ok(())
}

#[test]
fn test_cli_query_federated_all_ordinals_ranked_and_arch() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;

    // 1. Federated `--all` rejects vault-local ordinals (`seq_id = 0`) cleanly.
    let ord_err = cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE seq_id = 0".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(tmp.path().join("ord_err.json")),
        },
        None,
    )
    .expect_err("federated --all must reject vault-local ordinal predicates");
    assert!(
        ord_err.to_string().contains("single concrete"),
        "expected federated ordinal rejection, got {ord_err}"
    );

    // 4. Federated `--all` ranked (`ORDER BY len_desc`) and reverse ordinal (`ORDER BY seq_id_desc`)
    //    stream cleanly in a single WHERE pass with accurate ordering & vault provenance.
    let ranked_all_out = tmp.path().join("ranked_all.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE len >= 10 ORDER BY len_desc".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(ranked_all_out.clone()),
        },
        None,
    )?;
    let ranked_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&ranked_all_out)?)?;
    assert_eq!(ranked_val["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(ranked_val["records"].as_array().map(Vec::len), Some(2));
    assert_eq!(
        ranked_val["records"][0]["accession"].as_str(),
        Some("P10001")
    );

    let desc_all_out = tmp.path().join("desc_all.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE len >= 10 ORDER BY seq_id_desc".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(desc_all_out.clone()),
        },
        None,
    )?;
    let desc_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&desc_all_out)?)?;
    assert_eq!(desc_val["records"].as_array().map(Vec::len), Some(2));
    assert_eq!(desc_val["records"][0]["vault"].as_str(), Some("pfam_a"));
    assert_eq!(desc_val["records"][1]["vault"].as_str(), Some("sprot"));

    // 5. Federated `--all` with `arch` on mixed annotated (`pfam_a`) + unannotated (`sprot`) vaults
    //    succeeds via Kleene 3-valued rewriting instead of failing on the unannotated vault.
    let arch_all_out = tmp.path().join("arch_all.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot UNION pfam_a WHERE arch = 'PF00001'".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(arch_all_out.clone()),
        },
        None,
    )?;
    let arch_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&arch_all_out)?)?;
    assert_eq!(arch_val["matched_seq_count"].as_u64(), Some(1));
    assert_eq!(arch_val["records"][0]["vault"].as_str(), Some("pfam_a"));
    Ok(())
}

#[test]
fn test_cli_query_single_vault_all_stamps_vault_for_select_vault() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;

    let seq_json = tmp.path().join("single_all_seq.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot SELECT accession, vault".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(seq_json.clone()),
        },
        None,
    )?;
    let seq_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&seq_json)?)?;
    assert_eq!(seq_val["records"][0]["vault"].as_str(), Some("sprot"));

    let seq_tsv = tmp.path().join("single_all_seq.tsv");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot SELECT accession, vault".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Tsv,
            all: true,
            histograms: false,
            explain: false,
            output: Some(seq_tsv.clone()),
        },
        None,
    )?;
    let seq_tsv_text = std::fs::read_to_string(&seq_tsv)?;
    assert!(
        seq_tsv_text
            .lines()
            .nth(1)
            .is_some_and(|l| l.ends_with("\tsprot")),
        "expected TSV row ending with \\tsprot, got:\n{seq_tsv_text}"
    );

    let grp_json = tmp.path().join("single_all_grp.json");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot GROUP BY cluster SELECT cluster_id, vault".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Json,
            all: true,
            histograms: false,
            explain: false,
            output: Some(grp_json.clone()),
        },
        None,
    )?;
    let grp_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&grp_json)?)?;
    assert_eq!(grp_val["clusters"][0]["vault"].as_str(), Some("sprot"));

    let grp_tsv = tmp.path().join("single_all_grp.tsv");
    cmd_query(
        &QueryArgs {
            statement: "FROM sprot GROUP BY cluster SELECT cluster_id, vault".to_owned(),
            vault: Vec::new(),
            data_dir: Some(tmp.path().to_path_buf()),
            format: CliOutputFormat::Tsv,
            all: true,
            histograms: false,
            explain: false,
            output: Some(grp_tsv.clone()),
        },
        None,
    )?;
    let grp_tsv_text = std::fs::read_to_string(&grp_tsv)?;
    assert!(
        grp_tsv_text
            .lines()
            .nth(1)
            .is_some_and(|l| l.ends_with("\tsprot")),
        "expected grouped TSV row ending with \\tsprot, got:\n{grp_tsv_text}"
    );
    Ok(())
}

#[test]
fn test_cli_query_single_vault_ranked_all_stamps_vault_for_select_vault() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    write_cli_query_fixtures(tmp.path())?;

    for (stmt, arr_key, tag) in [
        (
            "FROM sprot ORDER BY len_desc SELECT accession, vault",
            "records",
            "ranked_seq",
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY matched_members_desc SELECT cluster_id, vault",
            "clusters",
            "ranked_grp",
        ),
    ] {
        let json_out = tmp.path().join(format!("{tag}.json"));
        cmd_query(
            &QueryArgs {
                statement: stmt.to_owned(),
                vault: Vec::new(),
                data_dir: Some(tmp.path().to_path_buf()),
                format: CliOutputFormat::Json,
                all: true,
                histograms: false,
                explain: false,
                output: Some(json_out.clone()),
            },
            None,
        )?;
        let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json_out)?)?;
        assert_eq!(
            val[arr_key][0]["vault"].as_str(),
            Some("sprot"),
            "JSON `{stmt}` must stamp concrete vault name"
        );

        let tsv_out = tmp.path().join(format!("{tag}.tsv"));
        cmd_query(
            &QueryArgs {
                statement: stmt.to_owned(),
                vault: Vec::new(),
                data_dir: Some(tmp.path().to_path_buf()),
                format: CliOutputFormat::Tsv,
                all: true,
                histograms: false,
                explain: false,
                output: Some(tsv_out.clone()),
            },
            None,
        )?;
        let tsv_text = std::fs::read_to_string(&tsv_out)?;
        assert!(
            tsv_text
                .lines()
                .nth(1)
                .is_some_and(|l| l.ends_with("\tsprot")),
            "TSV `{stmt}` must end with \\tsprot, got:\n{tsv_text}"
        );
    }
    Ok(())
}

#[test]
fn test_cli_ms_subcommand_and_audit_mass_spec_flags() -> anyhow::Result<()> {
    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let parsed = Cli::try_parse_from([
        "pvault",
        "ms",
        "--seq",
        ubq,
        "--observed-mass",
        "8564.84",
        "--digest",
        "trypsin",
        "--oligomer",
        "2",
        "--cofactors",
        "zn:1",
        "--mutations",
        "V1=I3L",
        "--format",
        "json",
    ])?;
    let Commands::Ms(ms_args) = parsed.command else {
        panic!("expected Commands::Ms");
    };
    let report = crate::commands::evaluate_ms_args(&ms_args)?;
    assert_eq!(report.seq_len, 76);
    assert!(!report.proteoform_matches.is_empty());
    let digest = report.digest.expect("digest");
    assert_eq!(
        digest.protease,
        pvault_core::biophysics::DigestProteaseKind::Trypsin
    );
    assert_eq!(
        digest.variant_diffs[0].resolution_class,
        pvault_core::biophysics::VariantMsResolutionClass::IsobaricExact
    );

    // Ambiguous residue must fail closed
    let bad = Cli::try_parse_from(["pvault", "ms", "--seq", "MKVLXAA"])?;
    let Commands::Ms(bad_args) = bad.command else {
        panic!("expected Commands::Ms");
    };
    assert!(crate::commands::evaluate_ms_args(&bad_args).is_err());

    // Opt-in audit flags parse cleanly
    let audit_cli = Cli::try_parse_from([
        "pvault",
        "audit",
        "--vault",
        "test.pvault",
        "--construct-seq",
        ubq,
        "--observed-mass",
        "8564.84",
        "--digest",
        "cn_br",
    ])?;
    match audit_cli.command {
        Commands::Audit(a) => {
            assert_eq!(a.observed_mass, Some(8564.84));
            assert_eq!(a.digest.as_deref(), Some("cn_br"));
        }
        other => panic!("expected Commands::Audit, got {other:?}"),
    }
    Ok(())
}

#[test]
fn test_cli_contrast_subcommand_parses_and_executes_all_formats() -> anyhow::Result<()> {
    use pvault_ingest::parse_a3m_stream;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;

    let a3m = "\
#ContrastFam
>A1 OX=9606
ACDEFGHIKLMNPQRSTVWY
>A2 OX=9606
ACDEFGHIKLMNPQRSTVWY
>A3 OX=9606
ACDEFGHIKLMNPQRSTVWY
>B1 OX=7227
WWDEFGHIKLMNPQRSTVWY
>B2 OX=7227
WWDEFGHIKLMNPQRSTVWY
>B3 OX=7227
WWDEFGHIKLMNPQRSTVWY
";
    let dir = tempfile::tempdir()?;
    let vp = dir.path().join("cli_contrast.pvault");
    let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_a3m_stream(Cursor::new(a3m.as_bytes()), "ContrastFam", |c| {
        writer.add_cluster(c)
    })?;
    writer.finish(&vp)?;
    let vp_str = vp.to_string_lossy().to_string();

    for fmt in ["text", "tsv", "json"] {
        let parsed = Cli::try_parse_from([
            "pvault",
            "contrast",
            "--vault",
            &vp_str,
            "--target",
            "0",
            "--where-a",
            "tax_id = 9606",
            "--where-b",
            "tax_id = 7227",
            "--top-k",
            "10",
            "--min-occupancy",
            "0.5",
            "--format",
            fmt,
        ])?;
        let Commands::Contrast(args) = parsed.command else {
            panic!("expected Commands::Contrast");
        };
        crate::commands::cmd_contrast(&args, None)?;
    }
    Ok(())
}
