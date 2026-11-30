//! Unit tests for `pvault` CLI ingest, inspect, and construct audit handlers.

use super::audit::{build_cli_audit_report_and_json, format_audit_construct_text};
use super::ingest_3d::cmd_merge_3d;
use super::inspect::format_p3d_constituent_sources_text;
use crate::{Merge3dArgs, ReferenceJoinCliOpts};
use pvault_core::types::{
    DatasetProvenance, LicenseKind, ProvenancePreset, Residue, StructureSource,
    StructureSourceSummaryDto, TopologyMode,
};
use pvault_storage::writer::VaultWriter;
use std::path::PathBuf;

#[test]
fn format_p3d_constituent_sources_renders_each_source_provenance_card() {
    let sources = vec![
        StructureSourceSummaryDto::from_source(
            StructureSource::WwPdb,
            LicenseKind::Cc0PublicDomain,
            12_345,
        ),
        StructureSourceSummaryDto::from_source(
            StructureSource::AfdbSwissProt,
            LicenseKind::CcBy4Attribution,
            542_378,
        ),
        StructureSourceSummaryDto::from_source(
            StructureSource::AfdbProteome,
            LicenseKind::CcBy4Attribution,
            4_363,
        ),
        StructureSourceSummaryDto::from_source(
            StructureSource::EsmFold,
            LicenseKind::CcBy4Attribution,
            15_177,
        ),
    ];

    let rendered =
        format_p3d_constituent_sources_text("Constituent 3D Dataset Provenance", &sources);
    assert!(rendered.contains("Constituent 3D Dataset Provenance (4 sources):"));
    assert!(rendered.contains(
        "[1] pdb100: Worldwide Protein Data Bank (wwPDB / PDB100) (release pdb100, experimental, 12345 chains)"
    ));
    assert!(rendered.contains("URL:      https://www.wwpdb.org/"));
    assert!(
        rendered.contains("License:  CC0-1.0 (https://creativecommons.org/publicdomain/zero/1.0/)")
    );
    assert!(rendered.contains(
        "[2] afdb_swissprot: AlphaFold Protein Structure Database Swiss-Prot (EMBL-EBI / Google DeepMind) (release v4, predicted, 542378 chains)"
    ));
    assert!(rendered.contains(
        "[3] afdb_proteome: AlphaFold Protein Structure Database Reference Proteomes (EMBL-EBI / Google DeepMind) (release v4, predicted, 4363 chains)"
    ));
    assert!(rendered.contains(
        "[4] esmfold: ESMFold Metagenomic Atlas (Meta AI) (release 2023_02, predicted, 15177 chains)"
    ));
    assert!(rendered.contains("URL:      https://esmatlas.com/"));
    assert!(rendered.contains("Lin et al. (2023) Science 379:1123-1130"));
}

fn write_test_cli_vault() -> (tempfile::TempDir, PathBuf) {
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let sto = "\
# STOCKHOLM 1.0
#=GF ID TestFam
#=GF AC PF99999.1
seq1/1-24 MKVLWALLVTFLAGACDEFGHIKL
seq2/1-24 ARDNQELLVTFLAGACDEFGHIKL
seq3/1-24 MKVLWAIPQSTNAGACDEFGHIKL
seq4/1-24 MKVLWALLVTFLSTVRKMFGHIKL
//
";
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("cli_audit.pvault");
    writer.finish(&vault_path).expect("finish vault");
    (tmp, vault_path)
}

fn default_audit_args(vault: PathBuf) -> crate::AuditArgs {
    crate::AuditArgs {
        vault,
        cluster_id: None,
        family: None,
        parent: None,
        construct_seq: None,
        fasta: None,
        intent: crate::CliCompartmentIntent::Cytosolic,
        host: crate::CliExpressionHost::Auto,
        pairing: crate::CliPairingStrategy::Greedy,
        batch_fasta: None,
        mutations: None,
        mutations_file: None,
        dms_window: None,
        max_active_cols: None,
        top_k: 8,
        include_epistasis: None,
        include_rescue: true,
        detail: crate::CliAuditDetail::Standard,
        include_curves: None,
        dna_input_mode: crate::CliDnaInputMode::Off,
        emit_dna: false,
        avoid_enzymes: None,
        emit_dna_gb: None,
        emit_dna_csv: None,
        output_opts: crate::AuditOutputArgs {
            output: None,
            json: true,
            verbose: false,
        },
    }
}

#[test]
fn cmd_audit_flattens_canonical_dto_and_supports_de_novo_and_multimer() {
    let (_tmp, vault_path) = write_test_cli_vault();

    // 1. Homologous single-chain construct flattens ConstructAuditReportDto with zero "audit" wrapper
    let mut homolog_args = default_audit_args(vault_path.clone());
    homolog_args.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKL".to_owned());
    let (cid, _rep, val) =
        build_cli_audit_report_and_json(&homolog_args, None, None).expect("homolog audit");
    assert_eq!(cid, Some(0));
    assert_eq!(val["cluster_id"].as_u64(), Some(0));
    assert!(
        val.get("audit").is_none(),
        "legacy nested 'audit' wrapper must be absent"
    );
    assert!(
        val.get("construct_topology").is_none(),
        "legacy top-level 'construct_topology' shim must be absent"
    );
    assert_eq!(val["chains"].as_array().map(Vec::len), Some(1));
    assert_eq!(val["chains"][0]["chain_id"].as_u64(), Some(1));
    assert!(val["chains"][0].get("chain_index").is_none());
    assert_eq!(val["chains"][0]["cluster_id"].as_u64(), Some(0));

    // 2. De novo (<15% identity) construct succeeds without --cluster-id
    let mut denovo_args = default_audit_args(vault_path.clone());
    denovo_args.construct_seq = Some("WWWWYYYYWWWWYYYYWWWWYYYY".to_owned());
    let (denovo_cid, _denovo_rep, denovo_val) =
        build_cli_audit_report_and_json(&denovo_args, None, None).expect("de novo audit");
    assert_eq!(denovo_cid, None);
    assert!(denovo_val.get("cluster_id").is_none());
    assert_eq!(denovo_val["chains"].as_array().map(Vec::len), Some(1));

    // 3. Multi-chain FASTA succeeds without --cluster-id
    let mut multi_args = default_audit_args(vault_path);
    multi_args.fasta =
        Some(">subA\nMKVLWALLVTFLAGACDEFGHIKL\n>subB\nWWWWYYYYWWWWYYYYWWWWYYYY".to_owned());
    let (multi_cid, _multi_rep, multi_val) =
        build_cli_audit_report_and_json(&multi_args, None, None).expect("multimer audit");
    assert_eq!(multi_cid, None);
    assert_eq!(multi_val["chains"].as_array().map(Vec::len), Some(2));
    assert_eq!(multi_val["chains"][0]["chain_id"].as_u64(), Some(1));
    assert_eq!(multi_val["chains"][1]["chain_id"].as_u64(), Some(2));
    assert_eq!(multi_val["chains"][0]["cluster_id"].as_u64(), Some(0));
    assert!(multi_val["chains"][1]["cluster_id"].is_null());
}

#[test]
fn cmd_audit_propagates_max_active_cols_and_validates_bounds() {
    let (_tmp, vault_path) = write_test_cli_vault();
    let mut args = default_audit_args(vault_path);
    args.cluster_id = Some(0);
    args.max_active_cols = Some(3);
    let (_cid, _rep, val) =
        build_cli_audit_report_and_json(&args, None, None).expect("cluster audit");
    assert!(
        val.get("epistasis").is_none(),
        "root epistasis must be removed in favor of chains[i].epistasis"
    );
    let active_cols = val["chains"][0]["epistasis"]["active_columns"]
        .as_u64()
        .expect("chains[0].epistasis.active_columns");
    assert!(
        active_cols <= 3,
        "expected active_columns <= 3, got {active_cols}"
    );

    args.max_active_cols = Some(1);
    let err = build_cli_audit_report_and_json(&args, None, None)
        .expect_err("max_active_cols=1 must fail");
    assert!(err.to_string().contains("--max-active-cols"));
}

#[test]
fn cmd_audit_formats_info_count_multimer_chain_attribution_and_clean_fitness() {
    let (_tmp, vault_path) = write_test_cli_vault();
    let mut multi_args = default_audit_args(vault_path);
    multi_args.cluster_id = Some(0);
    multi_args.include_rescue = false;
    multi_args.fasta = Some(
        ">subA [COFACTOR=Zn(2+)]\nMKVLWALLVTFLAGACDEFGHIKW\n>subB\nMADEELLKKADEELLKKADEELLK"
            .to_owned(),
    );
    let (multi_cid, multi_rep, multi_val) =
        build_cli_audit_report_and_json(&multi_args, None, None).expect("multimer audit");
    assert!(multi_val["info_count"].as_u64().unwrap_or(0) >= 1);
    let rendered = format_audit_construct_text(&multi_args, multi_cid, &multi_rep);
    assert!(
        rendered.contains("info="),
        "CLI banner must include info=<N>: {rendered}"
    );
    assert!(
        rendered.contains("[Chain #1: subA]"),
        "Multimer CLI diagnostics must attribute 1-based subunit header: {rendered}"
    );
    assert!(
        rendered.contains("Chain #1 'subA'") && rendered.contains("Chain #2 'subB'"),
        "Multimer CLI sections must use 1-based Chain #1 / Chain #2 headings: {rendered}"
    );
    assert!(
        rendered.contains("ΔE_total =")
            && rendered.contains("muts = 1")
            && !rendered
                .contains("ΔE_total = +0.00 (ΔE_indep = +0.00, ΔE_epistatic = +0.00, muts = 0"),
        "CLI fitness line must format typed non-zero ΔE and muts=1 instead of zeroed keys: {rendered}"
    );
    assert!(
        rendered.contains("Z(EPPS pH 8.5)="),
        "CLI buffer line must render non-chelating EPPS pH 8.5 charge: {rendered}"
    );
}

#[test]
fn cmd_merge_3d_refresh_p3djoin_rebuilds_v6_and_skips_colabfold_envdb() {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};
    use pvault_query::service::{P3D_JOIN_VERSION, p3djoin_companion_path};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let sprot_path = tmp.path().join("sprot.pvault");
    let env_path = tmp.path().join("colabfold_envdb_2023.pvault");
    let p3d_path = tmp.path().join("structures.p3d");

    let sto = "# STOCKHOLM 1.0\n#=GF ID SprotFam\n#=GF AC PF10001.1\nsp|P12345|TEST_HUMAN ACDEFGHIKLMNPQRSTVWY\n//\n";
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| sw.add_cluster(c)).expect("parse");
    sw.finish(&sprot_path).expect("finish sprot");

    let mut ew = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
        DatasetProvenance::from_preset(ProvenancePreset::ColabFoldEnvDb, "2023"),
    );
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| ew.add_cluster(c)).expect("parse");
    ew.finish(&env_path).expect("finish envdb");

    let res: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    pw.add_chain(P3dChainInput {
        accession: "P12345".to_owned(),
        secondary_accession: Some("TEST_HUMAN".to_owned()),
        description: "Test chain".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        residues: res,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain");
    pw.finish(&p3d_path).expect("finish p3d");

    let args = Merge3dArgs {
        input: Vec::new(),
        output: p3d_path,
        refresh_p3djoin: true,
        vault: Vec::new(),
        recompute_3di: false,
        exclude_source: None,
        sifts: None,
        sifts_taxonomy: None,
        reference: ReferenceJoinCliOpts {
            speclist: None,
            uniprot_dat: None,
            no_reference_join: true,
        },
        json: true,
    };
    cmd_merge_3d(&args, 2).expect("refresh-p3djoin");

    let sprot_sidecar = p3djoin_companion_path(&sprot_path);
    assert!(sprot_sidecar.is_file(), "sprot.p3djoin must be created");
    let raw = std::fs::read(&sprot_sidecar).expect("read sidecar");
    assert_eq!(
        u32::from_le_bytes(raw[8..12].try_into().expect("ver")),
        P3D_JOIN_VERSION
    );
    assert!(
        !p3djoin_companion_path(&env_path).exists(),
        "ColabFoldEnvDb vault must be skipped during --refresh-p3djoin"
    );
}

#[test]
fn cmd_inspect_surfaces_section6_biophys_algo_fingerprint() {
    use crate::InspectArgs;
    use pvault_core::types::CURRENT_BIOPHYS_ALGO_FINGERPRINT;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("inspect_fp.pvault");
    let sto = "# STOCKHOLM 1.0\n#=GF ID InspectFam\n#=GF AC PF20001.1\nsp|P12345|TEST_HUMAN ACDEFGHIKLMNPQRSTVWY\n//\n";
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("parse");
    w.finish(&vault_path).expect("finish");

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open"))
        .expect("VaultReader::open");
    let view = reader.index_view();
    let (hex, status) =
        super::inspect::format_biophys_algo_fingerprint(view.soa_biophys().as_ref());
    assert_eq!(
        hex,
        Some(format!("0x{CURRENT_BIOPHYS_ALGO_FINGERPRINT:016x}"))
    );
    assert_eq!(status, "current");
    assert_eq!(
        super::inspect::format_biophys_algo_fingerprint(None),
        (None, "absent")
    );

    for json in [false, true] {
        let args = InspectArgs {
            vault: vault_path.clone(),
            cluster_id: None,
            family: None,
            epistasis: false,
            construct_seq: None,
            batch_fasta: None,
            dms_window: None,
            json,
        };
        super::cmd_inspect(&args, None).expect("cmd_inspect succeeds");
    }
}

#[test]
fn cmd_audit_host_flag_sets_dto_host_and_formats_non_default_header() {
    let (_tmp, vault_path) = write_test_cli_vault();
    let seq = "MDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA".to_owned();

    // Explicit non-default host (e_coli x secreted) stamps JSON host and shows Host in text header
    let mut args = default_audit_args(vault_path.clone());
    args.construct_seq = Some(seq.clone());
    args.intent = crate::CliCompartmentIntent::Secreted;
    args.host = crate::CliExpressionHost::EColi;
    let (_cid, report, val) =
        build_cli_audit_report_and_json(&args, None, None).expect("ecoli secreted audit");
    assert_eq!(val["host"].as_str(), Some("e_coli"));
    assert_eq!(report.host, pvault_core::biophysics::ExpressionHost::EColi);
    let rendered = format_audit_construct_text(&args, None, &report);
    assert!(
        rendered.contains("| Host: E. coli (secreted)"),
        "CLI header must display non-default host: {rendered}"
    );

    // Default Auto host keeps header clean without redundant Host tag
    let mut auto_args = default_audit_args(vault_path);
    auto_args.construct_seq = Some(seq);
    let (_cid2, auto_rep, auto_val) =
        build_cli_audit_report_and_json(&auto_args, None, None).expect("auto audit");
    assert_eq!(auto_val["host"].as_str(), Some("auto"));
    let auto_rendered = format_audit_construct_text(&auto_args, None, &auto_rep);
    assert!(
        !auto_rendered.contains("| Host:"),
        "Default auto host should not clutter CLI header: {auto_rendered}"
    );
}

#[test]
fn pr2_cli_syn5_empty_json_vault_sanitization_and_defaults_parity() {
    let (_tmp, vault_path) = write_test_cli_vault();

    // 1. SYN-5: explicit empty or whitespace --construct-seq yields structured JSON EMPTY_SEQUENCE
    //    and sanitized vault basename (never leaks host directory path or .pvault extension).
    for empty_input in ["", "   \n\t  "] {
        let mut args = default_audit_args(vault_path.clone());
        args.construct_seq = Some(empty_input.to_owned());
        let (_cid, rep, val) =
            build_cli_audit_report_and_json(&args, None, None).expect("SYN-5 structured report");
        assert_eq!(
            rep.status,
            pvault_core::biophysics::ConstructPreFlightStatus::Error
        );
        assert_eq!(val["status"].as_str(), Some("error"));
        assert_eq!(val["issues"][0]["code"].as_str(), Some("EMPTY_SEQUENCE"));
        let vlabel = val["vault"].as_str().expect("sanitized vault string");
        assert!(!vlabel.contains('/') && !vlabel.contains('\\') && !vlabel.ends_with(".pvault"));
    }

    // 2. Sequence audit defaults include_epistasis = false; --include-epistasis enables it;
    //    cluster-only defaults true and --include-epistasis=false disables it.
    let mut seq_default = default_audit_args(vault_path.clone());
    seq_default.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKL".to_owned());
    let (_, rep_no_epi, _) =
        build_cli_audit_report_and_json(&seq_default, None, None).expect("seq default");
    assert!(
        rep_no_epi.chains[0].epistasis.is_none(),
        "CLI sequence audit must default include_epistasis=false"
    );
    seq_default.include_epistasis = Some(true);
    let (_, rep_with_epi, _) =
        build_cli_audit_report_and_json(&seq_default, None, None).expect("seq opt-in epistasis");
    assert!(
        rep_with_epi.chains[0].epistasis.is_some(),
        "CLI --include-epistasis must populate chains[0].epistasis"
    );

    let mut cluster_off = default_audit_args(vault_path.clone());
    cluster_off.cluster_id = Some(0);
    cluster_off.include_epistasis = Some(false);
    let (_, rep_c_off, _) =
        build_cli_audit_report_and_json(&cluster_off, None, None).expect("cluster opt-out");
    assert!(
        rep_c_off.chains[0].epistasis.is_none(),
        "CLI --include-epistasis=false must override cluster-only default"
    );

    // 3. include_curves default parity across Standard vs Full + explicit --include-curves=false
    let mut std_args = default_audit_args(vault_path.clone());
    std_args.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKL".to_owned());
    let (_, rep_std, _) =
        build_cli_audit_report_and_json(&std_args, None, None).expect("std curves");
    assert!(
        rep_std.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_none())
    );
    std_args.detail = crate::CliAuditDetail::Full;
    let (_, rep_full, _) =
        build_cli_audit_report_and_json(&std_args, None, None).expect("full curves");
    assert!(
        rep_full.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_some())
    );
    std_args.include_curves = Some(false);
    let (_, rep_full_off, _) =
        build_cli_audit_report_and_json(&std_args, None, None).expect("full curves off");
    assert!(
        rep_full_off.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_none())
    );
}

#[test]
fn pr3_cli_parent_flag_forwards_auto_enables_epistasis_and_rejects_unknown() {
    use clap::Parser;

    let (_tmp, vault_path) = write_test_cli_vault();

    // 1. CLI clap parses `--parent` cleanly on `pvault audit`.
    let parsed_cli = crate::Cli::try_parse_from([
        "pvault",
        "audit",
        "--vault",
        vault_path.to_str().expect("utf8 path"),
        "--construct-seq",
        "MKVLWALLVTFLAGACDEFGHIKW",
        "--parent",
        "seq1/1-24",
    ])
    .expect("clap must accept --parent");
    let crate::Commands::Audit(cli_args) = parsed_cli.command else {
        panic!("expected Audit command");
    };
    assert_eq!(cli_args.parent.as_deref(), Some("seq1/1-24"));

    // 2. `--parent` auto-enables epistasis when `--include-epistasis` is omitted, while
    //    `--include-epistasis=false` explicitly disables it.
    let mut with_parent = default_audit_args(vault_path.clone());
    with_parent.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKW".to_owned());
    with_parent.parent = Some("seq1/1-24".to_owned());
    let (_, rep_auto, _) =
        build_cli_audit_report_and_json(&with_parent, None, None).expect("cli --parent");
    assert!(
        rep_auto.chains[0].epistasis.is_some(),
        "CLI --parent must auto-enable include_epistasis when omitted"
    );

    with_parent.include_epistasis = Some(false);
    let (_, rep_opt_out, _) =
        build_cli_audit_report_and_json(&with_parent, None, None).expect("cli --parent opt-out");
    assert!(
        rep_opt_out.chains[0].epistasis.is_none(),
        "CLI --include-epistasis=false must override --parent auto-epistasis"
    );

    // 3. Unknown `--parent` accession fails closed with clear error.
    let mut bad_parent = default_audit_args(vault_path);
    bad_parent.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKW".to_owned());
    bad_parent.parent = Some("UNKNOWN_PARENT_999".to_owned());
    let err = build_cli_audit_report_and_json(&bad_parent, None, None)
        .expect_err("unknown --parent must fail closed");
    assert!(
        err.to_string().contains("UNKNOWN_PARENT_999"),
        "error should cite unresolved parent token: {err}"
    );
}

#[test]
fn wave2_pr6_cli_dna_input_emit_and_atomic_gb_csv_exports() {
    use clap::Parser;
    use pvault_core::dna::{
        DnaCodonHost, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
    };

    let (tmp, vault_path) = write_test_cli_vault();
    let protein = "MKVLWALLVTFLAGACDEFGHIKL";
    let protein_res: Vec<Residue> = protein.bytes().filter_map(Residue::from_ascii).collect();
    let dna_seed = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &protein_res,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("seed dna");
    let raw_dna = dna_seed.optimized_dna.expect("dna");
    let gb_path = tmp.path().join("out_construct.gb");
    let csv_path = tmp.path().join("out_construct.csv");

    let parsed = crate::Cli::try_parse_from([
        "pvault",
        "audit",
        "--vault",
        vault_path.to_str().expect("utf8"),
        "--construct-seq",
        &raw_dna,
        "--host",
        "e_coli",
        "--dna-input-mode",
        "longest_orf",
        "--emit-dna",
        "--avoid-enzymes",
        "BsaI,EcoRI,GCTCTTC",
        "--emit-dna-gb",
        gb_path.to_str().expect("utf8"),
        "--emit-dna-csv",
        csv_path.to_str().expect("utf8"),
    ])
    .expect("clap must parse RM-143 DNA flags");
    let crate::Commands::Audit(cli_args) = parsed.command else {
        panic!("expected Audit command");
    };
    assert_eq!(cli_args.dna_input_mode, crate::CliDnaInputMode::LongestOrf);
    assert!(cli_args.emit_dna);
    assert_eq!(
        cli_args.avoid_enzymes.as_deref(),
        Some(&["BsaI".to_owned(), "EcoRI".to_owned(), "GCTCTTC".to_owned()][..])
    );

    let (cid, report, json_val) =
        build_cli_audit_report_and_json(&cli_args, None, None).expect("cli DNA audit");
    assert_eq!(report.chains.len(), 1);
    assert_eq!(report.chains[0].seq_len, protein.len());
    let dna_rep = report.dna.as_ref().expect("dna report present");
    assert_eq!(dna_rep.chains.len(), 1);
    assert!(dna_rep.chains[0].translation.is_some());
    assert!(dna_rep.chains[0].optimization.is_some());
    assert!(json_val.get("dna").is_some());

    let text = format_audit_construct_text(&cli_args, cid, &report);
    assert!(
        text.contains("DNA I/O"),
        "CLI text must render DNA summary: {text}"
    );
    assert!(text.contains("CAI="), "CLI text must show CAI: {text}");

    // Exercise atomic export writers through cmd_audit
    crate::commands::audit::cmd_audit(&cli_args, None, None).expect("cmd_audit writes .gb & .csv");
    let gb_text = std::fs::read_to_string(&gb_path).expect("read .gb");
    let csv_text = std::fs::read_to_string(&csv_path).expect("read .csv");
    assert!(gb_text.contains("LOCUS") && gb_text.contains("ORIGIN") && gb_text.contains("//"));
    assert!(csv_text.starts_with("Name,Sequence,Length_bp,Host,CAI,GC_pct,Synthesis_Ready\n"));
}

#[test]
fn rm168_cli_audit_mutations_and_mutations_file() {
    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";

    // 1. Inline --mutations with --parent
    let mut args = default_audit_args(vault_path.clone());
    args.parent = Some(wt.to_owned());
    args.mutations = Some(vec!["V01=K2R".to_owned(), "V02=K2R:W5I".to_owned()]);
    let (_cid, report, _json_val) =
        build_cli_audit_report_and_json(&args, None, None).expect("cli inline mutations");
    let lb = report.batch_leaderboard.as_ref().expect("leaderboard");
    assert_eq!(lb.len(), 2);

    // 2. --mutations-file with blank lines and # comments
    let mut_file = tmp.path().join("variants.txt");
    std::fs::write(&mut_file, "# variant list\n\nV01=K2R\nV02=K2R:W5I\n").expect("write mut file");
    let mut file_args = default_audit_args(vault_path);
    file_args.parent = Some(wt.to_owned());
    file_args.mutations_file = Some(mut_file);
    let (_cid2, report2, _) =
        build_cli_audit_report_and_json(&file_args, None, None).expect("cli mutations-file");
    assert_eq!(report2.batch_leaderboard.as_ref().map(Vec::len), Some(2));
}
