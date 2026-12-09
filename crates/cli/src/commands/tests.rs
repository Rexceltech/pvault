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
        host: None,
        pairing: crate::CliPairingStrategy::Greedy,
        batch_fasta: None,
        mutations: None,
        mutations_file: None,
        dms_window: None,
        max_active_cols: None,
        top_k: 8,
        include_epistasis: None,
        detail: crate::CliAuditDetail::Standard,
        include_curves: None,
        dna_input_mode: crate::CliDnaInputMode::Off,
        emit_dna: false,
        avoid_enzymes: None,
        emit_dna_gb: None,
        emit_dna_csv: None,
        allow_no_mpnn: false,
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
fn cmd_audit_formats_observations_multimer_chain_attribution_and_clean_fitness() {
    let (_tmp, vault_path) = write_test_cli_vault();
    let mut multi_args = default_audit_args(vault_path);
    multi_args.cluster_id = Some(0);
    multi_args.fasta = Some(
        ">subA [COFACTOR=Zn(2+)]\nMKVLWALLVTFLAGACDEFGHIKW\n>subB\nMADEELLKKADEELLKKADEELLK"
            .to_owned(),
    );
    let (multi_cid, multi_rep, multi_val) =
        build_cli_audit_report_and_json(&multi_args, None, None).expect("multimer audit");
    assert!(multi_val["observation_count"].as_u64().unwrap_or(0) >= 1);
    let rendered = format_audit_construct_text(&multi_args, multi_cid, &multi_rep);
    assert!(
        rendered.contains("observations="),
        "CLI banner must include observations=<N>: {rendered}"
    );
    assert!(
        rendered.contains("Evidence Coverage:"),
        "CLI banner must include Evidence Coverage: {rendered}"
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
        super::cmd_inspect(&args, None, None).expect("cmd_inspect succeeds");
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
    args.host = Some(crate::CliExpressionHost::EColi);
    let (_cid, report, val) =
        build_cli_audit_report_and_json(&args, None, None).expect("ecoli secreted audit");
    assert_eq!(val["host"].as_str(), Some("e_coli"));
    assert_eq!(
        report.host,
        Some(pvault_core::biophysics::ExpressionHost::EColi)
    );
    let rendered = format_audit_construct_text(&args, None, &report);
    assert!(
        rendered.contains("| Host: E. coli (secreted)"),
        "CLI header must display non-default host: {rendered}"
    );

    // Omitted host omits JSON host key and keeps header clean without redundant Host tag
    let mut omitted_args = default_audit_args(vault_path);
    omitted_args.construct_seq = Some(seq);
    let (_cid2, omitted_rep, omitted_val) =
        build_cli_audit_report_and_json(&omitted_args, None, None).expect("omitted host audit");
    assert!(omitted_val.get("host").is_none());
    assert_eq!(omitted_rep.host, None);
    let omitted_rendered = format_audit_construct_text(&omitted_args, None, &omitted_rep);
    assert!(
        !omitted_rendered.contains("| Host:"),
        "Omitted host should not clutter CLI header: {omitted_rendered}"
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
        assert_eq!(rep.detected_conflicts, 1);
        assert!(val.get("status").is_none());
        assert_eq!(val["conflicts"][0]["code"].as_str(), Some("EMPTY_SEQUENCE"));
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

    // 2. Bug 1.5 (`INV-CORE-UNIFIED-PIPELINE-3`): `--parent` no longer auto-enables Potts DCA
    //    `include_epistasis` when omitted (matches bare `--construct-seq`); explicit
    //    `--include-epistasis=true` enables it.
    let mut with_parent = default_audit_args(vault_path.clone());
    with_parent.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKW".to_owned());
    with_parent.parent = Some("seq1/1-24".to_owned());
    let (_, rep_default, _) =
        build_cli_audit_report_and_json(&with_parent, None, None).expect("cli --parent");
    assert!(
        rep_default.chains[0].epistasis.is_none(),
        "CLI --parent must keep Potts DCA include_epistasis off by default"
    );

    with_parent.include_epistasis = Some(true);
    let (_, rep_opt_in, _) =
        build_cli_audit_report_and_json(&with_parent, None, None).expect("cli --parent opt-in");
    assert!(
        rep_opt_in.chains[0].epistasis.is_some(),
        "CLI --include-epistasis=true must enable Potts DCA on --parent"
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
    let wt = ">WT\nMKVLWALLVTFLAGACDEFGHIKL";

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

fn write_test_cli_synthetic_mpnn_bundle(dir: &std::path::Path) {
    use pvault_3d::mpnn::{
        MPNN_VOCAB_SIZE, MpnnConfig, canonical_tensor_lengths_for_kind, serialize_mpnn_weights,
    };
    use pvault_query::service::CANONICAL_MPNN_BUNDLE_SLOTS;

    std::fs::create_dir_all(dir).expect("mkdir mpnn");
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    for (slot_idx, &(filename, kind)) in CANONICAL_MPNN_BUNDLE_SLOTS.iter().enumerate() {
        let lens = canonical_tensor_lengths_for_kind(cfg, kind);
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(t_idx, &n)| {
                (0..n)
                    .map(|i| {
                        let phase = ((t_idx * 97 + i * 13 + 7 + slot_idx * 31) as f32) * 0.17;
                        0.35 * phase.sin() + 0.15 * (phase * 0.5).cos()
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf = serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)")
            .expect("serialize .pvmpnn");
        std::fs::write(dir.join(filename), buf.as_bytes()).expect("write .pvmpnn");
    }
}

fn write_test_cli_companion_p3d(dir: &std::path::Path, seq_ascii: &str) -> PathBuf {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

    let residues: Vec<Residue> = seq_ascii
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let p3d_path = dir.join("structures.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(P3dChainInput {
        accession: "SEQ1".to_owned(),
        secondary_accession: None,
        description: "RM-172 CLI test chain".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        residues: residues.clone(),
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap(),
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add p3d chain");
    pw.finish(&p3d_path).expect("finish p3d");
    p3d_path
}

#[test]
fn rm172_cli_audit_fail_closed_allow_no_mpnn_and_inspect_diagnostic() {
    use super::inspect::cmd_inspect;
    use super::open_vault_service_with_mpnn;
    use pvault_query::service::{
        Mpnn3dSourcePresence, MpnnInspectStatus, MpnnLoadPolicy, MpnnRuntimeStatus,
    };

    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let _p3d_path = write_test_cli_companion_p3d(tmp.path(), wt);

    // 1. Companion `.p3d` with missing MPNN weights MUST fail closed on `pvault audit`.
    let mut args = default_audit_args(vault_path.clone());
    args.construct_seq = Some(wt.to_owned());
    let err = build_cli_audit_report_and_json(&args, None, None)
        .expect_err("3D-backed audit without MPNN weights must fail closed")
        .to_string();
    assert!(
        err.contains("proteinmpnn_v48_020.pvmpnn") && err.contains("--allow-no-mpnn"),
        "expected fail-closed error mentioning missing model and --allow-no-mpnn, got: {err}"
    );

    // 2. Contradictory explicit `--mpnn-dir` + `--allow-no-mpnn` MUST fail closed.
    let explicit_dir = tmp.path().join("explicit_mpnn");
    std::fs::create_dir_all(&explicit_dir).expect("mkdir explicit");
    let err_conflict = match open_vault_service_with_mpnn(
        &vault_path,
        None,
        Some(&explicit_dir),
        MpnnLoadPolicy::DisabledByFlag,
    ) {
        Ok(_) => panic!("explicit --mpnn-dir + --allow-no-mpnn must fail closed"),
        Err(err) => err.to_string(),
    };
    assert!(
        err_conflict.contains("Contradictory") || err_conflict.contains("--allow-no-mpnn"),
        "expected contradiction error, got: {err_conflict}"
    );

    // 3. `pvault inspect` is a non-failing read-only diagnostic (no `--allow-no-mpnn` needed).
    let inspect_args = crate::InspectArgs {
        vault: vault_path.clone(),
        cluster_id: None,
        family: None,
        epistasis: false,
        construct_seq: None,
        batch_fasta: None,
        dms_window: None,
        json: true,
    };
    cmd_inspect(&inspect_args, None, None).expect("inspect must succeed on missing MPNN");
    let probed_missing = pvault_query::service::probe_mpnn_inspect_status_with_env(
        tmp.path(),
        None,
        None,
        Mpnn3dSourcePresence::Present,
    );
    assert!(matches!(probed_missing, MpnnInspectStatus::NotFound { .. }));

    // 4. `--allow-no-mpnn` explicitly opts out -> audit succeeds with `DisabledByFlag`.
    args.allow_no_mpnn = true;
    let (_cid, _rep, _json) =
        build_cli_audit_report_and_json(&args, None, None).expect("audit with --allow-no-mpnn");
    let svc_disabled =
        open_vault_service_with_mpnn(&vault_path, None, None, MpnnLoadPolicy::DisabledByFlag)
            .expect("open disabled");
    assert!(matches!(
        svc_disabled.mpnn_status(),
        MpnnRuntimeStatus::DisabledByFlag
    ));
}

#[test]
fn rm172_cli_partial_vs_full_4_model_bundle_and_inspect_diagnostic() {
    use super::inspect::cmd_inspect;
    use super::open_vault_service_with_mpnn;
    use pvault_query::service::{
        Mpnn3dSourcePresence, MpnnInspectStatus, MpnnLoadPolicy, MpnnRuntimeStatus,
    };

    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let _p3d_path = write_test_cli_companion_p3d(tmp.path(), wt);
    let mut args = default_audit_args(vault_path.clone());
    args.construct_seq = Some(wt.to_owned());
    let inspect_args = crate::InspectArgs {
        vault: vault_path.clone(),
        cluster_id: None,
        family: None,
        epistasis: false,
        construct_seq: None,
        batch_fasta: None,
        dms_window: None,
        json: true,
    };

    // 1. Partial 2/4 bundle in `<dir>/mpnn/` -> audit fails closed, `inspect` reports IncompleteOrInvalid.
    let mpnn_dir = tmp.path().join("mpnn");
    write_test_cli_synthetic_mpnn_bundle(&mpnn_dir);
    std::fs::remove_file(mpnn_dir.join("solublempnn_v48_020.pvmpnn")).expect("rm soluble");
    std::fs::remove_file(mpnn_dir.join("membrane_mpnn_v48_020.pvmpnn")).expect("rm membrane");

    let err_partial = build_cli_audit_report_and_json(&args, None, None)
        .expect_err("partial 2/4 MPNN bundle must fail closed")
        .to_string();
    assert!(
        err_partial.contains("solublempnn_v48_020.pvmpnn")
            && err_partial.contains("membrane_mpnn_v48_020.pvmpnn"),
        "expected missing filenames in partial error, got: {err_partial}"
    );
    cmd_inspect(&inspect_args, None, None).expect("inspect must succeed on partial 2/4 bundle");
    let probed_partial = pvault_query::service::probe_mpnn_inspect_status_with_env(
        tmp.path(),
        None,
        None,
        Mpnn3dSourcePresence::Present,
    );
    assert!(matches!(
        probed_partial,
        MpnnInspectStatus::IncompleteOrInvalid { ref missing, .. } if missing.len() == 2
    ));

    // 2. Full 4/4 bundle in `<dir>/mpnn/` -> audit succeeds with `LoadedFullBundle`.
    write_test_cli_synthetic_mpnn_bundle(&mpnn_dir);
    let (_cid_ok, _rep_ok, _json_ok) =
        build_cli_audit_report_and_json(&args, None, None).expect("audit with full 4/4 bundle");
    let svc_loaded = open_vault_service_with_mpnn(
        &vault_path,
        None,
        None,
        MpnnLoadPolicy::RequireIf3dOrExplicit,
    )
    .expect("open loaded");
    assert!(matches!(
        svc_loaded.mpnn_status(),
        MpnnRuntimeStatus::LoadedFullBundle(inv) if inv.models.len() == 4
    ));
    assert!(matches!(
        svc_loaded.vault_overview().mpnn,
        MpnnRuntimeStatus::LoadedFullBundle(_)
    ));
}

fn default_score_dms_args(
    mode: crate::CliDmsMode,
    track: crate::CliDmsTrack,
    reference: PathBuf,
    assays_dir: PathBuf,
    out_dir: PathBuf,
) -> crate::ScoreDmsArgs {
    crate::ScoreDmsArgs {
        mode,
        track,
        reference,
        assays_dir,
        out_dir,
        msa_dir: None,
        pdb_dir: None,
        pdb_source: crate::CliPdbSourcePolicy::Auto,
        vault: None,
        sprot_vault: None,
        pfam_vault: None,
        env_vault: None,
        p3d_override: None,
        mpnn_weights: None,
        allow_no_mpnn: false,
        vep_model: None,
        msa_only: false,
        struct_3d_only: false,
        vep_indel_mode: None,
        score_column: "pvault_score".to_owned(),
        limit: None,
        dms_id: None,
        json: true,
    }
}

struct ScoreDmsTestFixture {
    tmp: tempfile::TempDir,
    vault_path: PathBuf,
    p3d_path: PathBuf,
    msa_dir: PathBuf,
    pdb_dir: PathBuf,
    assays_dir: PathBuf,
    out_dir: PathBuf,
    ref_csv: PathBuf,
}

fn setup_score_dms_test_fixture() -> ScoreDmsTestFixture {
    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let p3d_path = write_test_cli_companion_p3d(tmp.path(), wt);
    let msa_dir = tmp.path().join("msa");
    let pdb_dir = tmp.path().join("pdbs");
    let assays_dir = tmp.path().join("assays");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&msa_dir).expect("mkdir msa");
    std::fs::create_dir_all(&pdb_dir).expect("mkdir pdbs");
    std::fs::create_dir_all(&assays_dir).expect("mkdir assays");

    let ref_csv = tmp.path().join("ref.csv");
    std::fs::write(
        &ref_csv,
        format!(
            "DMS_id,DMS_filename,target_seq,MSA_filename,MSA_start,MSA_end\n\
             CLI_SUB,CLI_SUB.csv,{wt},CLI_SUB.a2m,1,{}\n",
            wt.len()
        ),
    )
    .expect("write ref");
    std::fs::write(
        msa_dir.join("CLI_SUB.a2m"),
        format!(">wt\n{wt}\n>h1\nMKVLWALLVTFLAGACDEFGHIKI\n>h2\nMKVLWALLVTFLAGACDEFGHIKV\n"),
    )
    .expect("write a2m");
    std::fs::write(
        assays_dir.join("CLI_SUB.csv"),
        "mutant,DMS_score\nM1A,-0.5\nL24V,0.2\n",
    )
    .expect("write assay");

    ScoreDmsTestFixture {
        tmp,
        vault_path,
        p3d_path,
        msa_dir,
        pdb_dir,
        assays_dir,
        out_dir,
        ref_csv,
    }
}

#[test]
fn score_dms_cli_enforces_symmetric_mode_isolation_and_pure_msa_env_immunity() {
    use super::score_dms::resolve_score_dms_preflight_with_env;
    use pvault_query::service::MpnnRuntimeStatus;
    use std::ffi::OsStr;

    let f = setup_score_dms_test_fixture();

    // 1. `--mode standalone` + `--p3d-vault` (or global `--p3d`) MUST fail closed.
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    sa.msa_dir = Some(f.msa_dir.clone());
    sa.p3d_override = Some(f.p3d_path.clone());
    let err_sa_p3d = resolve_score_dms_preflight_with_env(&sa, None, None, None, None)
        .expect_err("standalone + --p3d-vault must fail closed")
        .to_string();
    assert!(err_sa_p3d.contains("--p3d-vault") && err_sa_p3d.contains("standalone"));
    sa.p3d_override = None;
    let err_sa_global =
        resolve_score_dms_preflight_with_env(&sa, Some(&f.p3d_path), None, None, None)
            .expect_err("standalone + global --p3d must fail closed")
            .to_string();
    assert!(err_sa_global.contains("standalone"));

    // 2. `--mode vault` + `--pdb-dir` MUST fail closed.
    let mut v = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    v.vault = Some(f.vault_path.clone());
    v.pdb_dir = Some(f.pdb_dir.clone());
    let err_v_pdb = resolve_score_dms_preflight_with_env(&v, None, None, None, None)
        .expect_err("vault + --pdb-dir must fail closed")
        .to_string();
    assert!(err_v_pdb.contains("--pdb-dir") && err_v_pdb.contains("vault"));

    // 3. Pure-MSA `score-dms` (standalone & vault) ignores ambient `PVAULT_MPNN_DIR` (even broken!)
    //    and reports `MpnnRuntimeStatus::NotRequiredNo3d` with `0 B` mapped.
    let broken_env_mpnn = f.tmp.path().join("nonexistent_ambient_mpnn");
    let (_, sa_eff_p3d, sa_bundle) = resolve_score_dms_preflight_with_env(
        &sa,
        None,
        None,
        Some(&broken_env_mpnn),
        Some(OsStr::new("1")),
    )
    .expect("pure-MSA standalone must ignore ambient PVAULT_MPNN_DIR");
    assert!(sa_eff_p3d.is_none());
    assert!(sa_bundle.models.is_none());
    assert_eq!(sa_bundle.status, MpnnRuntimeStatus::NotRequiredNo3d);

    v.pdb_dir = None;
    let (_, v_eff_p3d, v_bundle) = resolve_score_dms_preflight_with_env(
        &v,
        None,
        None,
        Some(&broken_env_mpnn),
        Some(OsStr::new("1")),
    )
    .expect("pure-MSA vault must ignore ambient PVAULT_MPNN_DIR");
    assert!(v_eff_p3d.is_none());
    assert!(v_bundle.models.is_none());
    assert_eq!(v_bundle.status, MpnnRuntimeStatus::NotRequiredNo3d);
}

#[test]
fn score_dms_cli_enforces_mpnn_precedence_and_emits_two_column_csv_with_summary_json() {
    use super::score_dms::{cmd_score_dms, resolve_score_dms_preflight_with_env};
    use pvault_query::service::MpnnRuntimeStatus;

    let f = setup_score_dms_test_fixture();
    let mpnn_dir = f.tmp.path().join("valid_mpnn");
    write_test_cli_synthetic_mpnn_bundle(&mpnn_dir);

    // 1. Explicit `--mpnn-weights` on pure-MSA `score-dms` MUST fail closed.
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    sa.msa_dir = Some(f.msa_dir.clone());
    sa.mpnn_weights = Some(mpnn_dir.clone());
    let err_no_3d = resolve_score_dms_preflight_with_env(&sa, None, None, None, None)
        .expect_err("explicit --mpnn-weights on pure-MSA standalone must fail closed")
        .to_string();
    assert!(err_no_3d.contains("--pdb-dir"));

    // 2. Explicit `--mpnn-weights` + `--allow-no-mpnn` on 3D run MUST fail closed.
    sa.pdb_dir = Some(f.pdb_dir.clone());
    sa.allow_no_mpnn = true;
    let err_conflict = resolve_score_dms_preflight_with_env(&sa, None, None, None, None)
        .expect_err("explicit --mpnn-weights + --allow-no-mpnn must fail closed")
        .to_string();
    assert!(err_conflict.contains("Contradictory"));

    // 3. Standalone `--pdb-dir <P>` without `<P>/mpnn` fails closed with actionable hint;
    //    populating `<P>/mpnn` with 4-model bundle succeeds with `LoadedFullBundle`.
    sa.mpnn_weights = None;
    sa.allow_no_mpnn = false;
    let err_missing = resolve_score_dms_preflight_with_env(&sa, None, None, None, None)
        .expect_err("standalone --pdb-dir without MPNN must fail closed")
        .to_string();
    assert!(err_missing.contains("--mpnn-weights") && err_missing.contains("PVAULT_MPNN_DIR"));
    write_test_cli_synthetic_mpnn_bundle(&f.pdb_dir.join("mpnn"));
    let (_, _, sa_loaded) = resolve_score_dms_preflight_with_env(&sa, None, None, None, None)
        .expect("standalone --pdb-dir with <P>/mpnn 4-model bundle must succeed");
    assert!(matches!(
        sa_loaded.status,
        MpnnRuntimeStatus::LoadedFullBundle(ref inv) if inv.models.len() == 4
    ));

    // 4. Vault `--p3d-vault` + `--allow-no-mpnn` succeeds with `DisabledByFlag`.
    let mut v = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    v.vault = Some(f.vault_path.clone());
    v.p3d_override = Some(f.p3d_path.clone());
    v.allow_no_mpnn = true;
    let (_, _, v_disabled) = resolve_score_dms_preflight_with_env(&v, None, None, None, None)
        .expect("vault + --p3d-vault + --allow-no-mpnn must succeed");
    assert!(v_disabled.models.is_none());
    assert_eq!(v_disabled.status, MpnnRuntimeStatus::DisabledByFlag);

    // 5. End-to-end `cmd_score_dms` emits strict 2-column CSV and JSON includes `mpnn_status`.
    sa.pdb_dir = None;
    cmd_score_dms(&sa, None, None).expect("cmd_score_dms pure-MSA run succeeds");
    let csv_text = std::fs::read_to_string(f.out_dir.join("CLI_SUB.csv")).expect("read out csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], "mutant,pvault_score");
    assert_eq!(lines[1].split(',').count(), 2);
    assert_eq!(lines[2].split(',').count(), 2);

    let summary_out = pvault_query::dms_scoring::run_dms_scoring_benchmark(
        &pvault_query::dms_scoring::DmsScoreConfig {
            mode: pvault_query::dms_scoring::DmsScoringMode::Standalone,
            track: pvault_query::dms_scoring::DmsTrackKind::DmsSubstitutions,
            reference_csv: f.ref_csv,
            assays_dir: f.assays_dir,
            out_dir: f.tmp.path().join("out_json_check"),
            msa_dir: Some(f.msa_dir),
            pdb_dir: None,
            pdb_source: pvault_query::dms_scoring::PdbSourcePolicy::Auto,
            score_column: "pvault_score".to_owned(),
            limit: None,
            dms_id_filter: None,
        },
        &pvault_query::dms_scoring::DmsVaultBundle {
            mpnn_status: MpnnRuntimeStatus::DisabledByFlag,
            ..pvault_query::dms_scoring::DmsVaultBundle::default()
        },
    )
    .expect("run_dms_scoring_benchmark succeeds");
    let summary_json = serde_json::to_value(&summary_out).expect("serialize DmsScoringSummary");
    assert_eq!(
        summary_json["mpnn_status"]["status"].as_str(),
        Some("disabled_by_flag")
    );
}

#[test]
fn inspect_p3d_release_date_summary_formats_text_and_json() {
    use super::inspect::{format_p3d_release_dates_text, p3d_release_dates_json};
    use pvault_core::types::{ReleaseDateSummary, StructureReleaseDate};

    let empty = ReleaseDateSummary {
        populated_chains: 0,
        total_chains: 12,
        min_date: None,
        max_date: None,
    };
    assert_eq!(format_p3d_release_dates_text(empty), "0 / 12 chains (none)");
    let empty_j = p3d_release_dates_json(empty);
    assert_eq!(empty_j["populated_chains"], 0);
    assert_eq!(empty_j["total_chains"], 12);
    assert!(empty_j["min"].is_null());
    assert!(empty_j["max"].is_null());

    let d1 = StructureReleaseDate::parse_iso_ymd("1976-05-19").expect("d1");
    let d2 = StructureReleaseDate::parse_iso_ymd("2026-12-05").expect("d2");
    let populated = ReleaseDateSummary {
        populated_chains: 9,
        total_chains: 12,
        min_date: Some(d1),
        max_date: Some(d2),
    };
    assert_eq!(
        format_p3d_release_dates_text(populated),
        "9 / 12 chains (1976-05-19 .. 2026-12-05)"
    );
    let pop_j = p3d_release_dates_json(populated);
    assert_eq!(pop_j["populated_chains"], 9);
    assert_eq!(pop_j["total_chains"], 12);
    assert_eq!(pop_j["min"].as_str(), Some("1976-05-19"));
    assert_eq!(pop_j["max"].as_str(), Some("2026-12-05"));
}

#[test]
fn score_dms_vep_model_preflight_invariants() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;
    use pvault_core::biophysics::pvvep::build_synthetic_pvvep_buf;
    use std::path::Path;

    let f = setup_score_dms_test_fixture();
    let vep_path = f.tmp.path().join("synthetic_d32.pvvep");
    let vep_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 0xC0DE_1780);
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep");

    // 1. `--msa-only` without `--vep-model` fails closed.
    let mut legacy_msa_only = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    legacy_msa_only.msa_dir = Some(f.msa_dir.clone());
    legacy_msa_only.msa_only = true;
    let err = resolve_score_dms_full_preflight_with_env(&legacy_msa_only, None, None, None, None)
        .err()
        .expect("--msa-only without --vep-model must fail closed")
        .to_string();
    assert!(err.contains("--vep-model"), "unexpected err: {err}");

    // 2. `--vep-model` + explicit `--mpnn-weights` or global `--mpnn-dir` fails closed, while
    //    ambient `PVAULT_MPNN_DIR` is silently ignored (`0 B` MPNN mapped).
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_sa"),
    );
    sa.msa_dir = Some(f.msa_dir.clone());
    sa.vep_model = Some(vep_path.clone());
    sa.mpnn_weights = Some(f.tmp.path().join("mpnn_dummy"));
    let err_mpnn = resolve_score_dms_full_preflight_with_env(&sa, None, None, None, None)
        .err()
        .expect("--vep-model + --mpnn-weights must fail closed")
        .to_string();
    assert!(
        err_mpnn.contains("cannot be combined"),
        "unexpected: {err_mpnn}"
    );

    sa.mpnn_weights = None;
    let err_global_mpnn =
        resolve_score_dms_full_preflight_with_env(&sa, None, Some(f.tmp.path()), None, None)
            .err()
            .expect("--vep-model + global --mpnn-dir must fail closed")
            .to_string();
    assert!(
        err_global_mpnn.contains("cannot be combined"),
        "unexpected: {err_global_mpnn}"
    );

    let pre_ok = resolve_score_dms_full_preflight_with_env(
        &sa,
        None,
        None,
        Some(Path::new("/nonexistent/ambient/mpnn")),
        None,
    )
    .expect("ambient PVAULT_MPNN_DIR must be ignored under --vep-model");
    assert!(pre_ok.mpnn_bundle.models.is_none());
    assert!(pre_ok.vep_model.is_some());

    // 3. Corrupted `.pvvep` file fails closed upfront at preflight.
    let bad_path = f.tmp.path().join("corrupt.pvvep");
    let mut bad_bytes = vep_buf.as_bytes().to_vec();
    bad_bytes[300] ^= 0x55;
    std::fs::write(&bad_path, &bad_bytes).expect("write corrupt pvvep");
    let mut sa_bad = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_bad"),
    );
    sa_bad.msa_dir = Some(f.msa_dir.clone());
    sa_bad.vep_model = Some(bad_path);
    assert!(
        resolve_score_dms_full_preflight_with_env(&sa_bad, None, None, None, None).is_err(),
        "corrupted .pvvep must fail closed"
    );
}

#[test]
fn score_dms_vep_indel_mode_preflight_invariants() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;
    use pvault_core::biophysics::pvvep::build_synthetic_pvvep_buf;
    use pvault_query::dms_scoring::VepIndelScoringMode;

    let f = setup_score_dms_test_fixture();
    let vep_path = f.tmp.path().join("synthetic_indel_mode.pvvep");
    let vep_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 0xC0DE_1781);
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep");

    // 1. `--vep-indel-mode` without `--vep-model` fails closed at preflight.
    let mut legacy = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::ClinicalIndels,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    legacy.msa_dir = Some(f.msa_dir.clone());
    legacy.vep_indel_mode = Some(crate::CliVepIndelMode::Hybrid);
    let err = resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
        .err()
        .expect("--vep-indel-mode without --vep-model must fail closed")
        .to_string();
    assert!(
        err.contains("--vep-model") && err.contains("--vep-indel-mode"),
        "unexpected err: {err}"
    );

    // 2. Under `PVVEP01`, omitting `--vep-indel-mode` uses locked `Hybrid` default,
    //    and explicit `--vep-indel-mode pure-potts` selects `PurePotts`.
    legacy.vep_model = Some(vep_path);
    legacy.vep_indel_mode = None;
    let pre_default = resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
        .expect("default --vep-indel-mode on PVVEP01 succeeds");
    assert_eq!(pre_default.vep_indel_mode, VepIndelScoringMode::Hybrid);

    legacy.vep_indel_mode = Some(crate::CliVepIndelMode::PurePotts);
    let pre_pure = resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
        .expect("explicit pure-potts on PVVEP01 succeeds");
    assert_eq!(pre_pure.vep_indel_mode, VepIndelScoringMode::PurePotts);

    // 3. Under `PVVEP05`, omitting `--vep-indel-mode` delegates to the header's
    //    `default_indel_mode` (default `HybridS2` -> `Hybrid`), while explicit override and
    //    `PurePotts` header default both resolve cleanly.
    let v5_path = f.tmp.path().join("synthetic_indel_mode_v5.pvvep");
    write_synthetic_v5_model(
        &v5_path,
        1,
        1,
        0xC0DE_5001,
        pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode::HybridS2,
    );
    legacy.vep_model = Some(v5_path);
    legacy.vep_indel_mode = None;
    let pre_v5_default = resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
        .expect("default --vep-indel-mode on PVVEP05 succeeds");
    assert_eq!(pre_v5_default.vep_indel_mode, VepIndelScoringMode::Hybrid);

    legacy.vep_indel_mode = Some(crate::CliVepIndelMode::PurePotts);
    let pre_v5_pure = resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
        .expect("explicit pure-potts on PVVEP05 succeeds");
    assert_eq!(pre_v5_pure.vep_indel_mode, VepIndelScoringMode::PurePotts);

    let v5_pure_hdr_path = f.tmp.path().join("synthetic_indel_mode_v5_pure_hdr.pvvep");
    write_synthetic_v5_model(
        &v5_pure_hdr_path,
        1,
        1,
        0xC0DE_5002,
        pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode::PurePotts,
    );
    legacy.vep_model = Some(v5_pure_hdr_path);
    legacy.vep_indel_mode = None;
    let pre_v5_hdr_pure =
        resolve_score_dms_full_preflight_with_env(&legacy, None, None, None, None)
            .expect("PVVEP05 PurePotts header default succeeds");
    assert_eq!(
        pre_v5_hdr_pure.vep_indel_mode,
        VepIndelScoringMode::PurePotts
    );
}

#[test]
fn score_dms_vep_model_end_to_end_tracks() {
    use super::score_dms::{cmd_score_dms, resolve_score_dms_full_preflight_with_env};
    use pvault_core::biophysics::pvvep::build_synthetic_pvvep_buf;

    let f = setup_score_dms_test_fixture();
    let vep_path = f.tmp.path().join("synthetic_d32.pvvep");
    let vep_buf = build_synthetic_pvvep_buf(1, 32, 1, 16, 0xC0DE_1780);
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep");

    // 1. `--msa-only` suppresses 3D file opening (even if `--p3d-vault` points to missing path).
    let mut v_msa_only = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_vault_msa_only"),
    );
    v_msa_only.vault = Some(f.vault_path.clone());
    v_msa_only.p3d_override = Some(f.tmp.path().join("must_never_be_opened.p3d"));
    v_msa_only.vep_model = Some(vep_path.clone());
    v_msa_only.msa_only = true;
    let pre_msa_only =
        resolve_score_dms_full_preflight_with_env(&v_msa_only, None, None, None, None)
            .expect("vault --msa-only succeeds without touching nonexistent .p3d");
    assert!(pre_msa_only.effective_p3d.is_none());
    assert_eq!(
        pre_msa_only.vep_modality,
        pvault_query::dms_scoring::VepModalityPolicy::ForceMsaOnly
    );
    cmd_score_dms(&v_msa_only, None, None).expect("vault --msa-only cmd_score_dms succeeds");

    // 2. Orphan 3D-only (`--p3d-vault` with no `.pvault`) works cleanly in vault mode under `--vep-model`.
    let mut v_3d_only = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_3d_only"),
    );
    v_3d_only.p3d_override = Some(f.p3d_path.clone());
    v_3d_only.vep_model = Some(vep_path.clone());
    cmd_score_dms(&v_3d_only, None, None).expect("orphan 3D-only vault cmd_score_dms succeeds");
    let out_3d = std::fs::read_to_string(v_3d_only.out_dir.join("CLI_SUB.csv")).expect("read csv");
    assert_eq!(out_3d.lines().count(), 3);

    // 3. Standalone `dms-subs` and `clinical-indels` emit finite 2-column CSVs.
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_sa"),
    );
    sa.msa_dir = Some(f.msa_dir.clone());
    sa.vep_model = Some(vep_path.clone());
    cmd_score_dms(&sa, None, None).expect("standalone dms-subs --vep-model succeeds");
    let out_sa = std::fs::read_to_string(sa.out_dir.join("CLI_SUB.csv")).expect("read sa csv");
    assert_eq!(out_sa.lines().count(), 3);

    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let indel_ref = f.tmp.path().join("indel_ref.csv");
    std::fs::write(
        &indel_ref,
        format!(
            "DMS_id,DMS_filename,target_seq,MSA_filename,MSA_start,MSA_end\n\
             CLI_IND,CLI_IND.csv,{wt},CLI_SUB.a2m,1,{}\n",
            wt.len()
        ),
    )
    .expect("write indel ref");
    std::fs::write(
        f.assays_dir.join("CLI_IND.csv"),
        "mutated_sequence,label\nMKVLWALLVTLAGACDEFGHIKL,1\nMKVLWALLVTFLAGAAACDEFGHIKL,0\n",
    )
    .expect("write indel assay");
    let mut sa_ind = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref,
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_indels"),
    );
    sa_ind.msa_dir = Some(f.msa_dir.clone());
    sa_ind.vep_model = Some(vep_path);
    cmd_score_dms(&sa_ind, None, None).expect("standalone clinical-indels --vep-model succeeds");
    let out_ind =
        std::fs::read_to_string(sa_ind.out_dir.join("CLI_IND.csv")).expect("read indel csv");
    let ind_lines: Vec<&str> = out_ind.lines().collect();
    assert_eq!(ind_lines.len(), 3);
    assert_eq!(ind_lines[0], "mutated_sequence,pvault_score");
    for row in &ind_lines[1..] {
        let cols: Vec<&str> = row.split(',').collect();
        assert_eq!(cols.len(), 2);
        let s: f64 = cols[1].parse().expect("finite f64");
        assert!(s.is_finite());
    }
}

fn write_synthetic_v5_model(
    path: &std::path::Path,
    num_3d: usize,
    num_evo: usize,
    seed: u64,
    default_indel_mode: pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode,
) {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep05Spec, build_synthetic_pvvep05_buf};
    let buf = build_synthetic_pvvep05_buf(SyntheticPvvep05Spec {
        num_members_3d: num_3d,
        num_members_evo: num_evo,
        hidden_dim: 32,
        s3d_num_layers: usize::from(num_3d > 0),
        evo_num_layers: usize::from(num_evo > 0),
        k_neighbors: 16,
        partner_k_neighbors: 4,
        evo_use_gauss_dca_skip: false,
        default_indel_mode,
        seed,
        ..SyntheticPvvep05Spec::default()
    });
    std::fs::write(path, buf.as_bytes()).expect("write synthetic pvvep05");
}

fn parse_two_col_scores_csv(csv_path: &std::path::Path) -> Vec<f64> {
    let text = std::fs::read_to_string(csv_path).expect("read scores csv");
    text.lines()
        .skip(1)
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 2, "expected 2 columns, got: {line}");
            let s: f64 = cols[1].parse().expect("finite score");
            assert!(s.is_finite(), "non-finite score in: {line}");
            s
        })
        .collect()
}

#[test]
fn score_dms_vep_v5_3d_only_flag_preflight() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;
    use pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode;
    use pvault_query::dms_scoring::VepModalityPolicy;

    let f = setup_score_dms_test_fixture();
    let dual_path = f.tmp.path().join("v5_dual.pvvep");
    write_synthetic_v5_model(&dual_path, 1, 1, 42, Pvvep05DefaultIndelMode::HybridS2);

    // 1. `--3d-only` without `--vep-model` fails closed.
    let mut legacy_3d = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    legacy_3d.p3d_override = Some(f.p3d_path.clone());
    legacy_3d.struct_3d_only = true;
    let err = resolve_score_dms_full_preflight_with_env(&legacy_3d, None, None, None, None)
        .err()
        .expect("--3d-only without --vep-model must fail closed")
        .to_string();
    assert!(err.contains("--3d-only") && err.contains("--vep-model"));

    // 2. `--msa-only` + `--3d-only` mutually exclusive.
    let mut both = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    both.vault = Some(f.vault_path.clone());
    both.p3d_override = Some(f.p3d_path.clone());
    both.vep_model = Some(dual_path.clone());
    both.msa_only = true;
    both.struct_3d_only = true;
    let err_both = resolve_score_dms_full_preflight_with_env(&both, None, None, None, None)
        .err()
        .expect("--msa-only + --3d-only must fail closed")
        .to_string();
    assert!(err_both.contains("mutually exclusive"));

    // 3. `--3d-only` requires 3D source (`--pdb-dir` in Standalone, `--p3d-vault` in Vault).
    let mut sa_3d = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    sa_3d.msa_dir = Some(f.msa_dir.clone());
    sa_3d.vep_model = Some(dual_path.clone());
    sa_3d.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&sa_3d, None, None, None, None)
            .err()
            .expect("standalone --3d-only without --pdb-dir must fail closed")
            .to_string()
            .contains("--pdb-dir")
    );

    let mut v_no_p3d = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    v_no_p3d.vault = Some(f.vault_path.clone());
    v_no_p3d.vep_model = Some(dual_path);
    v_no_p3d.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&v_no_p3d, None, None, None, None)
            .err()
            .expect("vault --3d-only without --p3d-vault must fail closed")
            .to_string()
            .contains("--p3d-vault")
    );

    // 4. Dual-tower PVVEP05 with `--3d-only` clears `effective_msa_dir` and exposes V5 capabilities.
    sa_3d.pdb_dir = Some(f.pdb_dir);
    let pre_3d = resolve_score_dms_full_preflight_with_env(&sa_3d, None, None, None, None)
        .expect("standalone --3d-only with --pdb-dir succeeds");
    assert_eq!(pre_3d.vep_modality, VepModalityPolicy::Force3dOnly);
    assert!(pre_3d.effective_msa_dir.is_none());
    let model = pre_3d.vep_model.expect("v5 model");
    assert!(model.is_v5() && model.has_struct3d() && model.has_evo());
}

#[test]
fn score_dms_vep_v5_single_tower_preflight() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;
    use pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode;

    let f = setup_score_dms_test_fixture();
    let s3d_only_path = f.tmp.path().join("v5_s3d_only.pvvep");
    write_synthetic_v5_model(&s3d_only_path, 1, 0, 101, Pvvep05DefaultIndelMode::HybridS2);
    let evo_only_path = f.tmp.path().join("v5_evo_only.pvvep");
    write_synthetic_v5_model(&evo_only_path, 0, 1, 202, Pvvep05DefaultIndelMode::HybridS2);

    // Struct3d-only PVVEP05 rejects `--msa-only` and accepts `--3d-only`.
    let mut s3d_args = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    s3d_args.vault = Some(f.vault_path.clone());
    s3d_args.p3d_override = Some(f.p3d_path.clone());
    s3d_args.vep_model = Some(s3d_only_path);
    s3d_args.msa_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&s3d_args, None, None, None, None)
            .err()
            .expect("--msa-only with Struct3d-only PVVEP05 must fail closed")
            .to_string()
            .contains("EvoTower")
    );
    s3d_args.msa_only = false;
    s3d_args.struct_3d_only = true;
    let pre_s3d = resolve_score_dms_full_preflight_with_env(&s3d_args, None, None, None, None)
        .expect("--3d-only with Struct3d-only PVVEP05 succeeds");
    let m_s3d = pre_s3d.vep_model.expect("s3d model");
    assert!(m_s3d.is_v5() && m_s3d.has_struct3d() && !m_s3d.has_evo());

    // Evo-only PVVEP05 rejects `--3d-only` and accepts `--msa-only`.
    let mut evo_args = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv,
        f.assays_dir,
        f.out_dir,
    );
    evo_args.vault = Some(f.vault_path);
    evo_args.p3d_override = Some(f.p3d_path);
    evo_args.vep_model = Some(evo_only_path);
    evo_args.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&evo_args, None, None, None, None)
            .err()
            .expect("--3d-only with Evo-only PVVEP05 must fail closed")
            .to_string()
            .contains("Struct3dTower")
    );
    evo_args.struct_3d_only = false;
    evo_args.msa_only = true;
    let pre_evo = resolve_score_dms_full_preflight_with_env(&evo_args, None, None, None, None)
        .expect("--msa-only with Evo-only PVVEP05 succeeds");
    let m_evo = pre_evo.vep_model.expect("evo model");
    assert!(m_evo.is_v5() && !m_evo.has_struct3d() && m_evo.has_evo());
}

#[test]
fn score_dms_vep_v5_end_to_end_subs() {
    use super::score_dms::cmd_score_dms;
    use pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode;

    let f = setup_score_dms_test_fixture();
    std::fs::write(
        f.assays_dir.join("CLI_SUB.csv"),
        "mutant,DMS_score\nM1A,-0.5\nL24V,0.2\nM1A:L24V,-0.8\n",
    )
    .expect("write sub assay with multi-mutant");

    let v5_path = f.tmp.path().join("synthetic_v5_dual_subs.pvvep");
    write_synthetic_v5_model(
        &v5_path,
        1,
        1,
        0xC0DE_2026,
        Pvvep05DefaultIndelMode::HybridS2,
    );

    // 1. Dual-tower Auto (`vault` + `.p3d`).
    let mut v_auto = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_auto_subs"),
    );
    v_auto.vault = Some(f.vault_path.clone());
    v_auto.p3d_override = Some(f.p3d_path.clone());
    v_auto.vep_model = Some(v5_path.clone());
    cmd_score_dms(&v_auto, None, None).expect("v5 vault auto subs succeeds");
    let scores_auto = parse_two_col_scores_csv(&v_auto.out_dir.join("CLI_SUB.csv"));
    assert_eq!(scores_auto.len(), 3);

    // 2. `--msa-only` suppresses `.p3d` opening (even if pointing to a missing path).
    let mut v_msa = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_msa_subs"),
    );
    v_msa.vault = Some(f.vault_path);
    v_msa.p3d_override = Some(f.tmp.path().join("must_not_open_v5.p3d"));
    v_msa.vep_model = Some(v5_path.clone());
    v_msa.msa_only = true;
    cmd_score_dms(&v_msa, None, None).expect("v5 vault --msa-only subs succeeds");
    let scores_msa = parse_two_col_scores_csv(&v_msa.out_dir.join("CLI_SUB.csv"));
    assert_eq!(scores_msa.len(), 3);

    // 3. `--3d-only` suppresses `.pvault` opening (even if pointing to a missing path).
    let mut v_3d = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv,
        f.assays_dir,
        f.tmp.path().join("out_v5_3d_subs"),
    );
    v_3d.vault = Some(f.tmp.path().join("must_not_open_v5.pvault"));
    v_3d.p3d_override = Some(f.p3d_path);
    v_3d.vep_model = Some(v5_path);
    v_3d.struct_3d_only = true;
    cmd_score_dms(&v_3d, None, None).expect("v5 vault --3d-only subs succeeds");
    let scores_3d = parse_two_col_scores_csv(&v_3d.out_dir.join("CLI_SUB.csv"));
    assert_eq!(scores_3d.len(), 3);

    assert_ne!(scores_msa, scores_3d);
    assert_ne!(scores_auto, scores_3d);
}

#[test]
fn score_dms_vep_v5_end_to_end_indels() {
    use super::score_dms::cmd_score_dms;
    use pvault_core::biophysics::pvvep::Pvvep05DefaultIndelMode;

    let f = setup_score_dms_test_fixture();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let v5_path = f.tmp.path().join("synthetic_v5_dual_indels.pvvep");
    write_synthetic_v5_model(
        &v5_path,
        1,
        1,
        0xC0DE_2027,
        Pvvep05DefaultIndelMode::HybridS2,
    );

    let indel_ref = f.tmp.path().join("v5_indel_ref.csv");
    std::fs::write(
        &indel_ref,
        format!(
            "DMS_id,DMS_filename,target_seq,MSA_filename,MSA_start,MSA_end\n\
             CLI_IND,CLI_IND.csv,{wt},CLI_SUB.a2m,1,{}\n",
            wt.len()
        ),
    )
    .expect("write v5 indel ref");
    std::fs::write(
        f.assays_dir.join("CLI_IND.csv"),
        "mutated_sequence,label\nMKVLWALLVTLAGACDEFGHIKL,1\nMKVLWALLVTFLAGAAACDEFGHIKL,0\nAKVLWALLVTFLAGACDEFGHIKL,1\n",
    )
    .expect("write v5 indel assay");

    // Default (`vep_indel_mode = None`) on PVVEP05 with HybridS2 header selects `Hybrid`.
    let mut ind_default = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_ind_default"),
    );
    ind_default.vault = Some(f.vault_path.clone());
    ind_default.p3d_override = Some(f.p3d_path.clone());
    ind_default.vep_model = Some(v5_path.clone());
    cmd_score_dms(&ind_default, None, None).expect("v5 indels default HybridS2 succeeds");
    let scores_ind_default = parse_two_col_scores_csv(&ind_default.out_dir.join("CLI_IND.csv"));
    assert_eq!(scores_ind_default.len(), 3);

    let mut ind_hyb = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_ind_hyb"),
    );
    ind_hyb.vault = Some(f.vault_path.clone());
    ind_hyb.p3d_override = Some(f.p3d_path.clone());
    ind_hyb.vep_model = Some(v5_path.clone());
    ind_hyb.vep_indel_mode = Some(crate::CliVepIndelMode::Hybrid);
    cmd_score_dms(&ind_hyb, None, None).expect("v5 indels explicit hybrid succeeds");
    let scores_ind_hyb = parse_two_col_scores_csv(&ind_hyb.out_dir.join("CLI_IND.csv"));
    assert_eq!(scores_ind_default, scores_ind_hyb);

    let mut ind_pure = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_ind_pure"),
    );
    ind_pure.vault = Some(f.vault_path);
    ind_pure.p3d_override = Some(f.p3d_path.clone());
    ind_pure.vep_model = Some(v5_path.clone());
    ind_pure.vep_indel_mode = Some(crate::CliVepIndelMode::PurePotts);
    cmd_score_dms(&ind_pure, None, None).expect("v5 indels pure-potts succeeds");
    let scores_ind_pure = parse_two_col_scores_csv(&ind_pure.out_dir.join("CLI_IND.csv"));
    assert_eq!(scores_ind_pure.len(), 3);

    // Equal-length substitution (row 2) bypasses analytical penalty bit-identically;
    // true deletion (row 0) receives the Hybrid analytical adjustment.
    assert_eq!(scores_ind_pure[2].to_bits(), scores_ind_hyb[2].to_bits());
    assert_ne!(scores_ind_pure[0].to_bits(), scores_ind_hyb[0].to_bits());

    // Indels under `--3d-only` without touching `.pvault`.
    let mut ind_3d = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref,
        f.assays_dir,
        f.tmp.path().join("out_v5_ind_3d"),
    );
    ind_3d.vault = Some(f.tmp.path().join("never_open_ind.pvault"));
    ind_3d.p3d_override = Some(f.p3d_path);
    ind_3d.vep_model = Some(v5_path);
    ind_3d.struct_3d_only = true;
    cmd_score_dms(&ind_3d, None, None).expect("v5 indels --3d-only succeeds");
    assert_eq!(
        parse_two_col_scores_csv(&ind_3d.out_dir.join("CLI_IND.csv")).len(),
        3
    );
}
