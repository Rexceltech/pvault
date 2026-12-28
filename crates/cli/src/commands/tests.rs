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
        parent_chain: None,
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
        observed_mass: None,
        digest: None,
        allow_no_vep: true,
        allow_no_topo: true,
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
        build_cli_audit_report_and_json(&homolog_args, crate::CliModelOverrides::default())
            .expect("homolog audit");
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
        build_cli_audit_report_and_json(&denovo_args, crate::CliModelOverrides::default())
            .expect("de novo audit");
    assert_eq!(denovo_cid, None);
    assert!(denovo_val.get("cluster_id").is_none());
    assert_eq!(denovo_val["chains"].as_array().map(Vec::len), Some(1));

    // 3. Multi-chain FASTA succeeds without --cluster-id
    let mut multi_args = default_audit_args(vault_path);
    multi_args.fasta =
        Some(">subA\nMKVLWALLVTFLAGACDEFGHIKL\n>subB\nWWWWYYYYWWWWYYYYWWWWYYYY".to_owned());
    let (multi_cid, _multi_rep, multi_val) =
        build_cli_audit_report_and_json(&multi_args, crate::CliModelOverrides::default())
            .expect("multimer audit");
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
        build_cli_audit_report_and_json(&args, crate::CliModelOverrides::default())
            .expect("cluster audit");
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
    let err = build_cli_audit_report_and_json(&args, crate::CliModelOverrides::default())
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
        build_cli_audit_report_and_json(&multi_args, crate::CliModelOverrides::default())
            .expect("multimer audit");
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
            query: None,
            where_clause: None,
            anchor: None,
            algorithm: None,
            outgroup: None,
            newick_support: false,
            metric: None,
            max_leaves: 64,
            epistasis: false,
            construct_seq: None,
            batch_fasta: None,
            dms_window: None,
            json,
        };
        super::cmd_inspect(&args, crate::CliModelOverrides::default())
            .expect("cmd_inspect succeeds");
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
        build_cli_audit_report_and_json(&args, crate::CliModelOverrides::default())
            .expect("ecoli secreted audit");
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
        build_cli_audit_report_and_json(&omitted_args, crate::CliModelOverrides::default())
            .expect("omitted host audit");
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
            build_cli_audit_report_and_json(&args, crate::CliModelOverrides::default())
                .expect("SYN-5 structured report");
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
        build_cli_audit_report_and_json(&seq_default, crate::CliModelOverrides::default())
            .expect("seq default");
    assert!(
        rep_no_epi.chains[0].epistasis.is_none(),
        "CLI sequence audit must default include_epistasis=false"
    );
    seq_default.include_epistasis = Some(true);
    let (_, rep_with_epi, _) =
        build_cli_audit_report_and_json(&seq_default, crate::CliModelOverrides::default())
            .expect("seq opt-in epistasis");
    assert!(
        rep_with_epi.chains[0].epistasis.is_some(),
        "CLI --include-epistasis must populate chains[0].epistasis"
    );

    let mut cluster_off = default_audit_args(vault_path.clone());
    cluster_off.cluster_id = Some(0);
    cluster_off.include_epistasis = Some(false);
    let (_, rep_c_off, _) =
        build_cli_audit_report_and_json(&cluster_off, crate::CliModelOverrides::default())
            .expect("cluster opt-out");
    assert!(
        rep_c_off.chains[0].epistasis.is_none(),
        "CLI --include-epistasis=false must override cluster-only default"
    );

    // 3. include_curves default parity across Standard vs Full + explicit --include-curves=false
    let mut std_args = default_audit_args(vault_path.clone());
    std_args.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKL".to_owned());
    let (_, rep_std, _) =
        build_cli_audit_report_and_json(&std_args, crate::CliModelOverrides::default())
            .expect("std curves");
    assert!(
        rep_std.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_none())
    );
    std_args.detail = crate::CliAuditDetail::Full;
    let (_, rep_full, _) =
        build_cli_audit_report_and_json(&std_args, crate::CliModelOverrides::default())
            .expect("full curves");
    assert!(
        rep_full.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_some())
    );
    std_args.include_curves = Some(false);
    let (_, rep_full_off, _) =
        build_cli_audit_report_and_json(&std_args, crate::CliModelOverrides::default())
            .expect("full curves off");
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
        build_cli_audit_report_and_json(&with_parent, crate::CliModelOverrides::default())
            .expect("cli --parent");
    assert!(
        rep_default.chains[0].epistasis.is_none(),
        "CLI --parent must keep Potts DCA include_epistasis off by default"
    );

    with_parent.include_epistasis = Some(true);
    let (_, rep_opt_in, _) =
        build_cli_audit_report_and_json(&with_parent, crate::CliModelOverrides::default())
            .expect("cli --parent opt-in");
    assert!(
        rep_opt_in.chains[0].epistasis.is_some(),
        "CLI --include-epistasis=true must enable Potts DCA on --parent"
    );

    // 3. Unknown `--parent` accession fails closed with clear error.
    let mut bad_parent = default_audit_args(vault_path);
    bad_parent.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKW".to_owned());
    bad_parent.parent = Some("UNKNOWN_PARENT_999".to_owned());
    let err = build_cli_audit_report_and_json(&bad_parent, crate::CliModelOverrides::default())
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
        "--allow-no-vep",
        "--allow-no-topo",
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
        build_cli_audit_report_and_json(&cli_args, crate::CliModelOverrides::default())
            .expect("cli DNA audit");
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
    crate::commands::audit::cmd_audit(&cli_args, crate::CliModelOverrides::default())
        .expect("cmd_audit writes .gb & .csv");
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
        build_cli_audit_report_and_json(&args, crate::CliModelOverrides::default())
            .expect("cli inline mutations");
    let lb = report.batch_leaderboard.as_ref().expect("leaderboard");
    assert_eq!(lb.len(), 2);

    // 2. --mutations-file with blank lines and # comments
    let mut_file = tmp.path().join("variants.txt");
    std::fs::write(&mut_file, "# variant list\n\nV01=K2R\nV02=K2R:W5I\n").expect("write mut file");
    let mut file_args = default_audit_args(vault_path);
    file_args.parent = Some(wt.to_owned());
    file_args.mutations_file = Some(mut_file);
    let (_cid2, report2, _) =
        build_cli_audit_report_and_json(&file_args, crate::CliModelOverrides::default())
            .expect("cli mutations-file");
    assert_eq!(report2.batch_leaderboard.as_ref().map(Vec::len), Some(2));
}

fn write_test_cli_synthetic_models(dir: &std::path::Path) -> (PathBuf, PathBuf) {
    use pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    use pvault_query::service::{CANONICAL_TOPO_MODEL_FILENAME, CANONICAL_VEP_MODEL_FILENAME};

    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let vep_path = models_dir.join(CANONICAL_VEP_MODEL_FILENAME);
    let vep_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep08");
    let topo_path = models_dir.join(CANONICAL_TOPO_MODEL_FILENAME);
    let topo_buf =
        build_synthetic_pvtopo05_buf(1, 32, 1, &[1], [1.0; 4]).expect("build synthetic pvtopo05");
    std::fs::write(&topo_path, topo_buf.as_bytes()).expect("write synthetic pvtopo05");
    (vep_path, topo_path)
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
fn rm176_cli_audit_fail_closed_vep_topo_and_inspect_diagnostic() {
    use super::inspect::cmd_inspect;
    use super::open_vault_service_with_models;
    use crate::CliModelOverrides;
    use pvault_query::service::{
        TopoInspectStatus, TopoLoadPolicy, VepInspectStatus, VepLoadPolicy,
    };

    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let _p3d_path = write_test_cli_companion_p3d(tmp.path(), wt);

    // 1. Missing PVVEP07 fails closed unless `--allow-no-vep`; then missing PVTOPO01 fails closed.
    let mut args = default_audit_args(vault_path.clone());
    (args.allow_no_vep, args.allow_no_topo, args.construct_seq) =
        (false, false, Some(wt.to_owned()));
    let err_vep = build_cli_audit_report_and_json(&args, CliModelOverrides::default())
        .expect_err("audit without PVVEP07 must fail closed")
        .to_string();
    assert!(
        err_vep.contains("pvvep08_v82_poe_c2_fold1.pvvep") && err_vep.contains("--allow-no-vep")
    );

    args.allow_no_vep = true;
    let err_topo = build_cli_audit_report_and_json(&args, CliModelOverrides::default())
        .expect_err("audit without PVTOPO05 must fail closed")
        .to_string();
    assert!(err_topo.contains("pvtopo05_5fold.pvtopo") && err_topo.contains("--allow-no-topo"));

    // 3. Contradictory explicit `--vep-model` + `--allow-no-vep` fails closed.
    let explicit_vep = tmp.path().join("explicit.pvvep");
    let err_conflict = open_vault_service_with_models(
        &vault_path,
        CliModelOverrides {
            vep_model: Some(&explicit_vep),
            ..CliModelOverrides::default()
        },
        VepLoadPolicy::AllowMissingByFlag,
        TopoLoadPolicy::AllowMissingByFlag,
    )
    .err()
    .expect("explicit --vep-model + --allow-no-vep must fail closed")
    .to_string();
    assert!(
        err_conflict.contains("explicit.pvvep")
            || err_conflict.contains("Contradictory")
            || err_conflict.contains("--allow-no-vep"),
        "unexpected explicit+allow_no_vep error: {err_conflict}"
    );

    // 4. `pvault inspect` is a non-failing read-only diagnostic reporting both `vep` and `topo`.
    let inspect_args = crate::InspectArgs {
        vault: vault_path,
        cluster_id: None,
        family: None,
        query: None,
        where_clause: None,
        anchor: None,
        algorithm: None,
        outgroup: None,
        newick_support: false,
        metric: None,
        max_leaves: 64,
        epistasis: false,
        construct_seq: None,
        batch_fasta: None,
        dms_window: None,
        json: true,
    };
    cmd_inspect(&inspect_args, CliModelOverrides::default())
        .expect("inspect must succeed on missing models");
    assert!(matches!(
        pvault_query::service::probe_vep_inspect_status_with_env(tmp.path(), None, None),
        VepInspectStatus::NotFound { .. }
    ));
    assert!(matches!(
        pvault_query::service::probe_topo_inspect_status_with_env(tmp.path(), None, None),
        TopoInspectStatus::NotFound { .. }
    ));
}

#[test]
fn rm176_cli_audit_disabled_flag_and_canonical_dual_models_load() {
    use super::open_vault_service_with_models;
    use crate::CliModelOverrides;
    use pvault_query::service::{
        TopoLoadPolicy, TopoRuntimeStatus, VepLoadPolicy, VepRuntimeStatus,
    };

    let (tmp, vault_path) = write_test_cli_vault();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let _p3d_path = write_test_cli_companion_p3d(tmp.path(), wt);

    // 1. Explicit `--allow-no-vep --allow-no-topo` succeeds with `DisabledByFlag`.
    let mut args = default_audit_args(vault_path.clone());
    (args.allow_no_vep, args.allow_no_topo, args.construct_seq) = (true, true, Some(wt.to_owned()));
    build_cli_audit_report_and_json(&args, CliModelOverrides::default())
        .expect("audit with --allow-no-vep --allow-no-topo");
    let svc_disabled = open_vault_service_with_models(
        &vault_path,
        CliModelOverrides::default(),
        VepLoadPolicy::AllowMissingByFlag,
        TopoLoadPolicy::AllowMissingByFlag,
    )
    .expect("open disabled");
    assert!(
        svc_disabled.vep_status().is_disabled_by_flag()
            && svc_disabled.topo_status().is_disabled_by_flag()
    );

    // 2. Canonical `<dir>/models/{pvvep08_v82_poe_c2_fold1.pvvep,pvtopo01_v3_a1_5fold.pvtopo}` loads fail-closed.
    write_test_cli_synthetic_models(tmp.path());
    (args.allow_no_vep, args.allow_no_topo) = (false, false);
    build_cli_audit_report_and_json(&args, CliModelOverrides::default())
        .expect("audit with canonical PVVEP08 + PVTOPO01 models");
    let svc_loaded = open_vault_service_with_models(
        &vault_path,
        CliModelOverrides::default(),
        VepLoadPolicy::FailClosed,
        TopoLoadPolicy::FailClosed,
    )
    .expect("open loaded");
    assert!(matches!(
        svc_loaded.vep_status(),
        VepRuntimeStatus::Loaded(d) if d.format == "PVVEP08"
    ));
    assert!(matches!(
        svc_loaded.topo_status(),
        TopoRuntimeStatus::Loaded(d) if d.format == "PVTOPO05"
    ));
    let ov = svc_loaded.vault_overview();
    assert!(
        ov.vep.as_ref().is_some_and(VepRuntimeStatus::is_loaded)
            && ov.topo.as_ref().is_some_and(TopoRuntimeStatus::is_loaded)
    );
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
        msa_only: false,
        struct_3d_only: false,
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
fn score_dms_cli_enforces_symmetric_mode_isolation_and_fail_closed_vep_discovery() {
    use super::score_dms::{cmd_score_dms, resolve_score_dms_full_preflight_with_env};
    use crate::CliModelOverrides;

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
    let err_sa_p3d = resolve_score_dms_full_preflight_with_env(&sa, None, None, None)
        .err()
        .expect("standalone + --p3d-vault must fail closed")
        .to_string();
    assert!(err_sa_p3d.contains("--p3d-vault") && err_sa_p3d.contains("standalone"));
    sa.p3d_override = None;
    let err_sa_global =
        resolve_score_dms_full_preflight_with_env(&sa, Some(&f.p3d_path), None, None)
            .err()
            .expect("standalone + global --p3d must fail closed")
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
    let err_v_pdb = resolve_score_dms_full_preflight_with_env(&v, None, None, None)
        .err()
        .expect("vault + --pdb-dir must fail closed")
        .to_string();
    assert!(err_v_pdb.contains("--pdb-dir") && err_v_pdb.contains("vault"));

    // 3. Missing PVVEP07 always fails closed (score-dms is strictly VEP-mandatory).
    v.pdb_dir = None;
    let err_missing = resolve_score_dms_full_preflight_with_env(&v, None, None, None)
        .err()
        .expect("score-dms without PVVEP07 must fail closed")
        .to_string();
    assert!(err_missing.contains("PVVEP08") || err_missing.contains("pvvep08_v82_poe_c2_fold1"));

    // 4. Staging canonical `models/pvvep07_v72_fold1.pvvep` auto-discovers PVVEP06/PVVEP07 and emits
    //    2-col CSV + `vep_status: "loaded"`.
    let (vep_path, _topo_path) = write_test_cli_synthetic_models(f.tmp.path());
    cmd_score_dms(
        &sa,
        CliModelOverrides {
            vep_model: Some(&vep_path),
            ..CliModelOverrides::default()
        },
    )
    .expect("cmd_score_dms with PVVEP07 succeeds");
    let csv_text = std::fs::read_to_string(f.out_dir.join("CLI_SUB.csv")).expect("read out csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], "mutant,pvault_score");

    let vep_model = std::sync::Arc::new(
        pvault_query::service::MappedPvvepModel::open(&vep_path).expect("open synthetic pvvep07"),
    );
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
        &pvault_query::dms_scoring::DmsVaultBundle::new(
            pvault_query::dms_scoring::DmsScoringBackend::NeuralPvvep {
                model: vep_model,
                modality: pvault_query::dms_scoring::VepModalityPolicy::ForceMsaOnly,
            },
        ),
    )
    .expect("run_dms_scoring_benchmark succeeds");
    let summary_json = serde_json::to_value(&summary_out).expect("serialize DmsScoringSummary");
    assert_eq!(
        summary_json["vep_status"]["status"].as_str(),
        Some("loaded")
    );
}

#[test]
fn score_dms_env_vep_model_fails_closed_before_vault_open() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;

    let f = setup_score_dms_test_fixture();
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    sa.msa_dir = Some(f.msa_dir.clone());

    let missing_env = f.tmp.path().join("missing_env.pvvep");
    let err_env = resolve_score_dms_full_preflight_with_env(&sa, None, None, Some(&missing_env))
        .err()
        .expect("missing PVAULT_VEP_MODEL must fail closed")
        .to_string();
    assert!(
        err_env.contains("PVAULT_VEP_MODEL") && err_env.contains("missing_env.pvvep"),
        "unexpected error: {err_env}"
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
fn inspect_p3d_disulfide_sub_arena_formats_text_and_json_present_and_absent() {
    use super::inspect::{format_p3d_disulfides_text, p3d_disulfides_json};
    use pvault_core::types::{DisulfideSubArenaView, RawDisulfidePair};
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
    use pvault_test_utils::TestP3dChainSpec;

    assert_eq!(format_p3d_disulfides_text(None), "none (0 B overhead)");
    let absent_j = p3d_disulfides_json(None);
    assert_eq!(absent_j["present"], false);
    assert_eq!(absent_j["disulfide_chains"], 0);
    assert_eq!(absent_j["intra_chain_pairs"], 0);
    assert_eq!(absent_j["inter_chain_positions"], 0);

    let dir = tempfile::tempdir().expect("tempdir");
    let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let p3d_path = dir.path().join("ssbond.p3d");
    let mut writer = StructureVaultWriter::new();
    let ch = TestP3dChainSpec::new("1SSB_A", seq)
        .try_build()
        .expect("chain");
    writer
        .add_chain_with_disulfides(
            ch,
            vec![RawDisulfidePair {
                res_i: 1,
                res_j: 21,
            }],
            vec![25],
        )
        .expect("add disulfides");
    writer.finish(&p3d_path).expect("finish");
    let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap"))
        .expect("open");
    let view: Option<DisulfideSubArenaView<'_>> = reader.index_view().disulfide_sub_arena();
    assert!(view.is_some());
    assert_eq!(
        format_p3d_disulfides_text(view),
        "PV3DSSB1 (1 chains, 1 intra-chain pairs, 1 inter-chain Cys positions)"
    );
    let present_j = p3d_disulfides_json(view);
    assert_eq!(present_j["present"], true);
    assert_eq!(present_j["disulfide_chains"], 1);
    assert_eq!(present_j["intra_chain_pairs"], 1);
    assert_eq!(present_j["inter_chain_positions"], 1);
}

#[test]
fn score_dms_vep_model_preflight_invariants() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};

    let f = setup_score_dms_test_fixture();
    let vep_path = f.tmp.path().join("synthetic_v8.pvvep");
    let vep_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        seed: 0xC0DE_1780,
        ..SyntheticPvvep08Spec::default()
    });
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep08");

    // 1. Missing model fails closed upfront at preflight.
    let mut sa = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_sa"),
    );
    sa.msa_dir = Some(f.msa_dir.clone());
    assert!(
        resolve_score_dms_full_preflight_with_env(&sa, None, None, None).is_err(),
        "missing VEP model must fail closed"
    );

    // 2. Explicit `--vep-model` resolves cleanly.
    let pre_ok = resolve_score_dms_full_preflight_with_env(&sa, None, Some(&vep_path), None)
        .expect("explicit --vep-model succeeds");
    assert!(pre_ok.vep_bundle.model.is_some());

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
    assert!(
        resolve_score_dms_full_preflight_with_env(&sa_bad, None, Some(&bad_path), None).is_err(),
        "corrupted .pvvep must fail closed"
    );
}

#[test]
fn score_dms_vep_model_end_to_end_tracks() {
    use super::score_dms::{cmd_score_dms, resolve_score_dms_full_preflight_with_env};
    use crate::CliModelOverrides;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};

    let f = setup_score_dms_test_fixture();
    let vep_path = f.tmp.path().join("synthetic_v8.pvvep");
    let vep_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        seed: 0xC0DE_1780,
        ..SyntheticPvvep08Spec::default()
    });
    std::fs::write(&vep_path, vep_buf.as_bytes()).expect("write synthetic pvvep08");
    let vep_ov = CliModelOverrides {
        vep_model: Some(&vep_path),
        ..CliModelOverrides::default()
    };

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
    v_msa_only.msa_only = true;
    let pre_msa_only =
        resolve_score_dms_full_preflight_with_env(&v_msa_only, None, Some(&vep_path), None)
            .expect("vault --msa-only succeeds without touching nonexistent .p3d");
    assert!(pre_msa_only.effective_p3d.is_none());
    assert_eq!(
        pre_msa_only.vep_modality,
        pvault_query::dms_scoring::VepModalityPolicy::ForceMsaOnly
    );
    cmd_score_dms(&v_msa_only, vep_ov).expect("vault --msa-only cmd_score_dms succeeds");

    // 2. Orphan 3D-only (`--p3d-vault` with no `.pvault`) works cleanly in vault mode under `--vep-model`.
    let mut v_3d_only = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_vep_3d_only"),
    );
    v_3d_only.p3d_override = Some(f.p3d_path.clone());
    cmd_score_dms(&v_3d_only, vep_ov).expect("orphan 3D-only vault cmd_score_dms succeeds");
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
    cmd_score_dms(&sa, vep_ov).expect("standalone dms-subs --vep-model succeeds");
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
    cmd_score_dms(&sa_ind, vep_ov).expect("standalone clinical-indels --vep-model succeeds");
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

fn write_synthetic_v5_model(path: &std::path::Path, num_3d: usize, num_evo: usize, seed: u64) {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: num_3d,
        num_members_evo: num_evo,
        s3d_hidden_dim: 32,
        evo_hidden_dim: 32,
        s3d_num_layers: usize::from(num_3d > 0),
        evo_num_layers: usize::from(num_evo > 0),
        s3d_k_neighbors: 16,
        evo_k_neighbors: 16,
        partner_k_neighbors: 4,
        evo_use_gauss_dca_skip: false,
        seed,
        ..SyntheticPvvep08Spec::default()
    });
    std::fs::write(path, buf.as_bytes()).expect("write synthetic pvvep08");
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
    use pvault_query::dms_scoring::VepModalityPolicy;

    let f = setup_score_dms_test_fixture();
    let dual_path = f.tmp.path().join("v5_dual.pvvep");
    write_synthetic_v5_model(&dual_path, 1, 1, 42);

    // 1. `--msa-only` + `--3d-only` mutually exclusive.
    let mut both = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    both.vault = Some(f.vault_path.clone());
    both.p3d_override = Some(f.p3d_path.clone());
    both.msa_only = true;
    both.struct_3d_only = true;
    let err_both = resolve_score_dms_full_preflight_with_env(&both, None, Some(&dual_path), None)
        .err()
        .expect("--msa-only + --3d-only must fail closed")
        .to_string();
    assert!(err_both.contains("mutually exclusive"));

    // 2. `--3d-only` requires 3D source (`--pdb-dir` in Standalone, `--p3d-vault` in Vault).
    let mut sa_3d = default_score_dms_args(
        crate::CliDmsMode::Standalone,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    sa_3d.msa_dir = Some(f.msa_dir.clone());
    sa_3d.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&sa_3d, None, Some(&dual_path), None)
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
    v_no_p3d.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&v_no_p3d, None, Some(&dual_path), None)
            .err()
            .expect("vault --3d-only without --p3d-vault must fail closed")
            .to_string()
            .contains("--p3d-vault")
    );

    // 3. Dual-tower PVVEP08 with `--3d-only` clears `effective_msa_dir` and exposes tower capabilities.
    sa_3d.pdb_dir = Some(f.pdb_dir);
    let pre_3d = resolve_score_dms_full_preflight_with_env(&sa_3d, None, Some(&dual_path), None)
        .expect("standalone --3d-only with --pdb-dir succeeds");
    assert_eq!(pre_3d.vep_modality, VepModalityPolicy::Force3dOnly);
    assert!(pre_3d.effective_msa_dir.is_none());
    let model = pre_3d.vep_bundle.model.expect("v8 model");
    assert!(model.has_struct3d() && model.has_evo());
}

#[test]
fn score_dms_vep_v5_single_tower_preflight() {
    use super::score_dms::resolve_score_dms_full_preflight_with_env;

    let f = setup_score_dms_test_fixture();
    let s3d_only_path = f.tmp.path().join("v8_s3d_only.pvvep");
    write_synthetic_v5_model(&s3d_only_path, 1, 0, 101);
    let evo_only_path = f.tmp.path().join("v8_evo_only.pvvep");
    write_synthetic_v5_model(&evo_only_path, 0, 1, 202);

    // Struct3d-only PVVEP08 rejects `--msa-only` and accepts `--3d-only`.
    let mut s3d_args = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv.clone(),
        f.assays_dir.clone(),
        f.out_dir.clone(),
    );
    s3d_args.vault = Some(f.vault_path.clone());
    s3d_args.p3d_override = Some(f.p3d_path.clone());
    s3d_args.msa_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&s3d_args, None, Some(&s3d_only_path), None)
            .err()
            .expect("--msa-only with Struct3d-only PVVEP08 must fail closed")
            .to_string()
            .contains("EvoTower")
    );
    s3d_args.msa_only = false;
    s3d_args.struct_3d_only = true;
    let pre_s3d =
        resolve_score_dms_full_preflight_with_env(&s3d_args, None, Some(&s3d_only_path), None)
            .expect("--3d-only with Struct3d-only PVVEP08 succeeds");
    let m_s3d = pre_s3d.vep_bundle.model.expect("s3d model");
    assert!(m_s3d.has_struct3d() && !m_s3d.has_evo());

    // Evo-only PVVEP08 rejects `--3d-only` and accepts `--msa-only`.
    let mut evo_args = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::DmsSubs,
        f.ref_csv,
        f.assays_dir,
        f.out_dir,
    );
    evo_args.vault = Some(f.vault_path);
    evo_args.p3d_override = Some(f.p3d_path);
    evo_args.struct_3d_only = true;
    assert!(
        resolve_score_dms_full_preflight_with_env(&evo_args, None, Some(&evo_only_path), None)
            .err()
            .expect("--3d-only with Evo-only PVVEP08 must fail closed")
            .to_string()
            .contains("Struct3dTower")
    );
    evo_args.struct_3d_only = false;
    evo_args.msa_only = true;
    let pre_evo =
        resolve_score_dms_full_preflight_with_env(&evo_args, None, Some(&evo_only_path), None)
            .expect("--msa-only with Evo-only PVVEP08 succeeds");
    let m_evo = pre_evo.vep_bundle.model.expect("evo model");
    assert!(!m_evo.has_struct3d() && m_evo.has_evo());
}

#[test]
fn score_dms_vep_v5_end_to_end_subs() {
    use super::score_dms::cmd_score_dms;
    use crate::CliModelOverrides;

    let f = setup_score_dms_test_fixture();
    std::fs::write(
        f.assays_dir.join("CLI_SUB.csv"),
        "mutant,DMS_score\nM1A,-0.5\nL24V,0.2\nM1A:L24V,-0.8\n",
    )
    .expect("write sub assay with multi-mutant");

    let v5_path = f.tmp.path().join("synthetic_v5_dual_subs.pvvep");
    write_synthetic_v5_model(&v5_path, 1, 1, 0xC0DE_2026);
    let v5_ov = CliModelOverrides {
        vep_model: Some(&v5_path),
        ..CliModelOverrides::default()
    };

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
    cmd_score_dms(&v_auto, v5_ov).expect("v5 vault auto subs succeeds");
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
    v_msa.msa_only = true;
    cmd_score_dms(&v_msa, v5_ov).expect("v5 vault --msa-only subs succeeds");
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
    v_3d.struct_3d_only = true;
    cmd_score_dms(&v_3d, v5_ov).expect("v5 vault --3d-only subs succeeds");
    let scores_3d = parse_two_col_scores_csv(&v_3d.out_dir.join("CLI_SUB.csv"));
    assert_eq!(scores_3d.len(), 3);

    assert_ne!(scores_msa, scores_3d);
    assert_ne!(scores_auto, scores_3d);
}

#[test]
fn score_dms_vep_v5_end_to_end_indels() {
    use super::score_dms::cmd_score_dms;
    use crate::CliModelOverrides;

    let f = setup_score_dms_test_fixture();
    let wt = "MKVLWALLVTFLAGACDEFGHIKL";
    let v5_path = f.tmp.path().join("synthetic_v5_dual_indels.pvvep");
    write_synthetic_v5_model(&v5_path, 1, 1, 0xC0DE_2027);
    let v5_ov = CliModelOverrides {
        vep_model: Some(&v5_path),
        ..CliModelOverrides::default()
    };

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

    // `PVVEP07` unconditionally scores indels via `UnifiedMdi`.
    let mut ind_default = default_score_dms_args(
        crate::CliDmsMode::Vault,
        crate::CliDmsTrack::ClinicalIndels,
        indel_ref.clone(),
        f.assays_dir.clone(),
        f.tmp.path().join("out_v5_ind_default"),
    );
    ind_default.vault = Some(f.vault_path.clone());
    ind_default.p3d_override = Some(f.p3d_path.clone());
    cmd_score_dms(&ind_default, v5_ov).expect("v5 indels UnifiedMdi succeeds");
    let scores_ind_default = parse_two_col_scores_csv(&ind_default.out_dir.join("CLI_IND.csv"));
    assert_eq!(scores_ind_default.len(), 3);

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
    ind_3d.struct_3d_only = true;
    cmd_score_dms(&ind_3d, v5_ov).expect("v5 indels --3d-only succeeds");
    assert_eq!(
        parse_two_col_scores_csv(&ind_3d.out_dir.join("CLI_IND.csv")).len(),
        3
    );
}

fn write_e64_cli_union_vault() -> (tempfile::TempDir, PathBuf) {
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("e64_cli_union.pvault");
    let c0_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let c0_b = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVR";
    let c1_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKLK";
    let c1_b = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKLQ";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FormOne\n#=GF AC PF81001.1\nC0A/1-60 {c0_a}\nC0B/1-60 {c0_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FormTwo\n#=GF AC PF81002.1\nC1A/1-60 {c1_a}\nC1B/1-60 {c1_b}\n//\n"
    );
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("parse");
    w.finish(&vault_path).expect("finish");
    (tmp, vault_path)
}

#[test]
fn e64_cli_union_clap_parsing() {
    use crate::Cli;
    use clap::Parser;

    for argv in [
        vec![
            "pvault",
            "inspect",
            "--vault",
            "v.pvault",
            "--where",
            "len >= 50",
            "--anchor",
            "1",
            "--json",
        ],
        vec![
            "pvault",
            "msa",
            "--vault",
            "v.pvault",
            "--where",
            "len >= 50",
            "--anchor",
            "1",
            "--output",
            "u.a3m",
        ],
        vec![
            "pvault",
            "asr",
            "--vault",
            "v.pvault",
            "--where",
            "len >= 50",
            "--anchor",
            "1",
            "--json",
        ],
        vec![
            "pvault",
            "contrast",
            "--vault",
            "v.pvault",
            "--where-a",
            "cluster_id = 0",
            "--where-b",
            "cluster_id = 1",
            "--anchor",
            "1",
        ],
    ] {
        assert!(Cli::try_parse_from(argv).is_ok());
    }
}

#[test]
fn e64_cli_union_inspect_msa_asr_and_contrast() {
    use crate::{
        AsrArgs, CliContrastFormat, CliMsaHeaderFormat, ContrastArgs, InspectArgs, MsaArgs,
    };

    let (tmp, vault_path) = write_e64_cli_union_vault();
    let out_msa = tmp.path().join("union.a3m");

    super::cmd_inspect(
        &InspectArgs {
            vault: vault_path.clone(),
            cluster_id: None,
            family: None,
            query: None,
            where_clause: Some("len >= 50".to_owned()),
            anchor: Some("1".to_owned()),
            algorithm: None,
            outgroup: None,
            newick_support: false,
            metric: None,
            max_leaves: 64,
            epistasis: false,
            construct_seq: None,
            batch_fasta: None,
            dms_window: None,
            json: true,
        },
        crate::CliModelOverrides::default(),
    )
    .expect("union cmd_inspect");

    super::cmd_msa(
        &MsaArgs {
            vault: vault_path.clone(),
            target: crate::CliClusterTarget {
                cluster_id: None,
                family: None,
            },
            output: out_msa.clone(),
            query: None,
            where_clause: Some("len >= 50".to_owned()),
            anchor: Some("1".to_owned()),
            cols: None,
            max_seqs: None,
            headers: CliMsaHeaderFormat::Accession,
            subsample: None,
            sdp: None,
            min_query_pct_id: None,
            min_query_cov: None,
        },
        None,
    )
    .expect("union cmd_msa");
    let a3m_body = std::fs::read_to_string(&out_msa).expect("read union a3m");
    assert!(a3m_body.contains("C0A") && a3m_body.contains("C1A"));

    super::cmd_asr(
        &AsrArgs {
            vault: vault_path.clone(),
            target: crate::CliClusterTarget {
                cluster_id: None,
                family: None,
            },
            query: None,
            where_clause: Some("len >= 50".to_owned()),
            anchor: Some("1".to_owned()),
            node: None,
            model: "lg".to_owned(),
            algorithm: "nj".to_owned(),
            outgroup: None,
            metric: None,
            max_leaves: 64,
            json: true,
        },
        None,
    )
    .expect("union cmd_asr");

    let mut contrast = ContrastArgs {
        vault: vault_path,
        target: None,
        anchor: Some("1".to_owned()),
        where_a: "cluster_id = 0".to_owned(),
        where_b: "cluster_id = 1".to_owned(),
        top_k: 8,
        min_occupancy: 0.5,
        format: CliContrastFormat::Json,
    };
    super::cmd_contrast(&contrast, None).expect("union cmd_contrast");
    contrast.target = Some("0".to_owned());
    assert!(super::cmd_contrast(&contrast, None).is_err());
}

#[test]
fn e63_cli_converge_union_and_fail_closed() {
    use crate::CliContrastFormat;
    let (_tmp, vault_path) = write_e64_cli_union_vault();
    for fmt in [
        CliContrastFormat::Json,
        CliContrastFormat::Tsv,
        CliContrastFormat::Text,
    ] {
        super::cmd_converge(
            &crate::ConvergeArgs {
                vault: vault_path.clone(),
                target: None,
                query: None,
                where_clause: Some("len >= 50".to_owned()),
                anchor: Some("1".to_owned()),
                outgroup: None,
                foreground: Some("cluster_id = 0".to_owned()),
                background: Some("cluster_id = 1".to_owned()),
                algorithm: "ml_nni".to_owned(),
                metric: None,
                newick_support: true,
                max_leaves: 64,
                top_k: 10,
                format: fmt,
            },
            None,
        )
        .expect("union cmd_converge");
    }
    let err_unbounded = super::cmd_converge(
        &crate::ConvergeArgs {
            vault: vault_path,
            target: None,
            query: None,
            where_clause: None,
            anchor: None,
            outgroup: None,
            foreground: None,
            background: None,
            algorithm: "ml_nni".to_owned(),
            metric: None,
            newick_support: false,
            max_leaves: 64,
            top_k: 10,
            format: CliContrastFormat::Json,
        },
        None,
    );
    assert!(err_unbounded.is_err());
}
