//! Pre-Flight Construct Viability, Hoisted Batch Leaderboard, and In-Silico DMS CLI Handlers.

use super::open_vault_service_with_models;
use crate::CliModelOverrides;
use pvault_audit::{
    ChainViabilityDto, ConstructAuditQuery, ConstructAuditReportDto, VaultAuditExt,
};
use pvault_core::types::{ClusterId, Residue};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;

pub(crate) fn cmd_audit(
    args: &crate::AuditArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let (resolved_cid, report, val) = build_cli_audit_report_and_json(args, overrides)?;
    if args.output_opts.json {
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }
    print_audit_construct_text(args, resolved_cid, &report);
    Ok(())
}

struct CliDnaExportDetailPlan {
    needs_lossless_export: bool,
    engine_detail: pvault_audit::AuditDetailLevel,
    engine_include_curves: bool,
}

fn resolve_cli_dna_export_detail_plan(
    args: &crate::AuditArgs,
    detail: pvault_audit::AuditDetailLevel,
    include_curves: bool,
) -> CliDnaExportDetailPlan {
    // INV-W1B-6 (`RW-14`): When `--detail summary` is combined with `--emit-dna-gb` or
    // `--emit-dna-csv`, run the engine at `Standard` so full DNA strings, edits, domains, and
    // cleavage profiles are exported losslessly to disk before projecting the returned report
    // to `Summary` (`dna_spilled = true`).
    let needs_lossless_export = detail == pvault_audit::AuditDetailLevel::Summary
        && (args.emit_dna_gb.is_some() || args.emit_dna_csv.is_some());
    if needs_lossless_export {
        let engine_detail = pvault_audit::AuditDetailLevel::Standard;
        let engine_include_curves = pvault_audit::ConstructAuditDefaults::resolve_include_curves(
            args.include_curves,
            engine_detail,
        );
        CliDnaExportDetailPlan {
            needs_lossless_export: true,
            engine_detail,
            engine_include_curves,
        }
    } else {
        CliDnaExportDetailPlan {
            needs_lossless_export: false,
            engine_detail: detail,
            engine_include_curves: include_curves,
        }
    }
}

fn resolve_cli_audit_mutations(args: &crate::AuditArgs) -> anyhow::Result<Option<Vec<String>>> {
    let mut specs = Vec::new();
    let has_inline = args.mutations.is_some();
    let has_file = args.mutations_file.is_some();
    if !has_inline && !has_file {
        return Ok(None);
    }
    if let Some(ref inline) = args.mutations {
        for raw in inline {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                specs.push(trimmed.to_owned());
            }
        }
    }
    if let Some(path) = args.mutations_file.as_deref() {
        let content = std::fs::read_to_string(path)?;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            specs.push(trimmed.to_owned());
        }
    }
    Ok(Some(specs))
}

fn validate_cli_audit_bounds(args: &crate::AuditArgs) -> anyhow::Result<usize> {
    let max_active_cols = args
        .max_active_cols
        .unwrap_or(pvault_audit::ConstructAuditDefaults::MAX_ACTIVE_COLS);
    anyhow::ensure!(
        (2..=64).contains(&max_active_cols),
        "--max-active-cols must be in 2..=64 (got {max_active_cols})"
    );
    anyhow::ensure!(
        (1..=64).contains(&args.top_k),
        "--top-k must be in 1..=64 (got {})",
        args.top_k
    );
    Ok(max_active_cols)
}

fn resolve_cli_audit_parent_and_chain(
    args: &crate::AuditArgs,
) -> anyhow::Result<(Option<std::borrow::Cow<'_, str>>, Option<String>)> {
    let Some(raw_p) = args
        .parent
        .as_deref()
        .map(pvault_core::epistasis::trim_bom_and_whitespace)
        .filter(|s| !s.is_empty())
    else {
        let merged =
            pvault_query::service::merge_chain_selectors(args.parent_chain.as_deref(), None)?;
        return Ok((None, merged.map(str::to_owned)));
    };
    let (parent_cow, loaded_chain) =
        if pvault_query::service::looks_like_local_structure_path(raw_p) {
            let loaded = pvault_query::service::read_local_structure_file_bounded(raw_p)?;
            (std::borrow::Cow::Owned(loaded.text), loaded.chain_suffix)
        } else {
            (std::borrow::Cow::Borrowed(raw_p), None)
        };
    let merged = pvault_query::service::merge_chain_selectors(
        args.parent_chain.as_deref(),
        loaded_chain.as_deref(),
    )?;
    Ok((Some(parent_cow), merged.map(str::to_owned)))
}

fn resolve_cli_audit_mass_spec(
    args: &crate::AuditArgs,
) -> anyhow::Result<Option<pvault_audit::ConstructMassSpecQuery>> {
    if args.observed_mass.is_none() && args.digest.is_none() {
        return Ok(None);
    }
    let digest_protease = match args.digest.as_deref() {
        Some(raw) => Some(
            pvault_core::biophysics::DigestProteaseKind::parse(raw).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown --digest protease '{raw}'; supported: trypsin, lys_c, chymotrypsin, glu_c, asp_n, arg_c, cn_br"
                )
            })?,
        ),
        None => None,
    };
    let q = pvault_audit::ConstructMassSpecQuery {
        observed_mass_da: args.observed_mass,
        digest_protease,
        ..pvault_audit::ConstructMassSpecQuery::default()
    };
    q.validate_stage0()?;
    Ok(Some(q))
}

pub(super) fn build_cli_audit_report_and_json(
    args: &crate::AuditArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<(Option<u32>, ConstructAuditReportDto, serde_json::Value)> {
    use pvault_query::reader::{
        MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs, parse_dms_window_spec,
    };

    let max_active_cols = validate_cli_audit_bounds(args)?;

    let vep_policy = pvault_query::service::VepLoadPolicy::from_cli_and_env(args.allow_no_vep);
    let topo_policy = pvault_query::service::TopoLoadPolicy::from_cli_and_env(args.allow_no_topo);
    let service = open_vault_service_with_models(&args.vault, overrides, vep_policy, topo_policy)?;
    let sanitized_vault = pvault_audit::VaultLabel::from_path(&args.vault);
    let raw_fasta_or_seq = resolve_cli_audit_fasta_or_seq(args)?;
    let batch_seqs = match args.batch_fasta.as_deref() {
        Some(fasta_path) => {
            let raw_fasta = std::fs::read_to_string(fasta_path)?;
            Some(parse_batch_fasta_constructs(&raw_fasta)?)
        }
        None => None,
    };
    let mutations = resolve_cli_audit_mutations(args)?;
    let dms_span = match args.dms_window.as_deref() {
        Some(win_spec) => Some(parse_dms_window_spec(win_spec)?),
        None => None,
    };
    let explicit_cid = resolve_cli_audit_explicit_cluster(args, &service)?;
    let (parent_cow, parent_chain_owned) = resolve_cli_audit_parent_and_chain(args)?;
    let parent_opt = parent_cow.as_deref();
    let parent_chain_opt = parent_chain_owned.as_deref();
    // SYN-5: Fail fast only when NO target argument was supplied; explicit empty/whitespace
    // `--construct-seq ""` or `--fasta <empty>` flows into `audit_construct` to emit canonical
    // structured JSON (`status: "error"`, `EMPTY_SEQUENCE`).
    anyhow::ensure!(
        explicit_cid.is_some()
            || raw_fasta_or_seq.is_some()
            || parent_opt.is_some()
            || batch_seqs.is_some()
            || mutations.is_some()
            || dms_span.is_some(),
        "Provide --cluster-id, --family, --construct-seq, --fasta, --parent, --batch-fasta, --mutations, or --dms-window"
    );
    let effective_fasta = raw_fasta_or_seq.as_deref().unwrap_or("");

    let inline_top_k = args.top_k;
    let dms_top_k = (args.output_opts.output.is_some() && dms_span.is_some())
        .then_some(usize::from(MAX_DMS_WINDOW_COLS) * 19);

    let detail: pvault_audit::AuditDetailLevel = args.detail.into();
    let include_curves =
        pvault_audit::ConstructAuditDefaults::resolve_include_curves(args.include_curves, detail);
    let target_kind = pvault_audit::AuditTargetKind::classify(
        !pvault_core::epistasis::trim_bom_and_whitespace(effective_fasta).is_empty()
            || parent_opt.is_some(),
        batch_seqs.is_some() || mutations.is_some() || dms_span.is_some(),
        explicit_cid.is_some(),
    );
    let include_epistasis = pvault_audit::ConstructAuditDefaults::resolve_include_epistasis(
        pvault_audit::EpistasisResolutionInput {
            explicit_include_epistasis: args.include_epistasis,
            target: target_kind,
            has_explicit_max_active_cols: args.max_active_cols.is_some(),
        },
    );
    let emit_dna = args.emit_dna || args.emit_dna_gb.is_some() || args.emit_dna_csv.is_some();
    let dna_detail_plan = resolve_cli_dna_export_detail_plan(args, detail, include_curves);
    let mass_spec = resolve_cli_audit_mass_spec(args)?;
    let mut audit_report = service.audit_construct(&ConstructAuditQuery {
        fasta_or_seq: effective_fasta,
        vault_name: sanitized_vault.as_deref(),
        cluster_selector: explicit_cid.map(ClusterSelector::ById),
        parent: parent_opt,
        parent_chain: parent_chain_opt,
        staged_structure_resolver: None,
        candidate_seqs: None,
        intent: args.intent.into(),
        host: args.host.map(Into::into),
        pairing_strategy: args.pairing.into(),
        pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassAdaptive,
        max_active_cols,
        top_k: inline_top_k,
        dms_top_k,
        include_epistasis,
        detail: dna_detail_plan.engine_detail,
        include_curves: dna_detail_plan.engine_include_curves,
        batch_construct_seqs: batch_seqs.as_deref(),
        mutations: mutations.as_deref(),
        dms_span,
        dna_input_mode: args.dna_input_mode.into(),
        emit_dna: pvault_audit::DnaEmitMode::from_bool(emit_dna),
        avoid_enzymes: args.avoid_enzymes.as_deref(),
        mass_spec,
    })?;

    write_optional_cli_dna_exports(args, &audit_report)?;
    if dna_detail_plan.needs_lossless_export {
        pvault_audit::project_report_for_detail(&mut audit_report, detail, include_curves);
    }

    let resolved_cid = audit_report.resolved_top_level_cluster_id(explicit_cid);
    let val = finalize_cli_audit_json(
        &audit_report,
        sanitized_vault,
        resolved_cid,
        args.output_opts.output.as_deref(),
    )?;
    Ok((resolved_cid, audit_report, val))
}

fn write_atomic_text_file(target_path: &std::path::Path, content: &str) -> anyhow::Result<()> {
    if let Some(parent) = target_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pvault_dna_export");
    let tmp_name = format!(".tmp.{file_name}.{}", std::process::id());
    let tmp_path = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(
            || std::path::PathBuf::from(&tmp_name),
            |p| p.join(&tmp_name),
        );
    std::fs::write(&tmp_path, content.as_bytes())?;
    if let Err(err) = std::fs::rename(&tmp_path, target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn build_cli_dna_export_records<'a>(
    report: &'a ConstructAuditReportDto,
    feature_storage: &'a mut Vec<Vec<pvault_core::dna::GenBankFeatureAnnotation>>,
    prot_storage: &'a mut Vec<String>,
) -> Vec<pvault_core::dna::DnaExportRecord<'a>> {
    use pvault_core::dna::{DnaExportRecord, GenBankFeatureAnnotation, translate_frame1};

    let Some(ref dna_sec) = report.dna else {
        return Vec::new();
    };
    feature_storage.clear();
    prot_storage.clear();
    for ch_dna in &dna_sec.chains {
        let Some(ref opt) = ch_dna.optimization else {
            continue;
        };
        let Some(dna_str) = opt.optimized_dna.as_deref() else {
            continue;
        };
        let prot = translate_frame1(dna_str.as_bytes(), opt.transl_table)
            .map_or_else(String::new, |tr| {
                tr.residues.iter().map(|r| r.to_char()).collect::<String>()
            });
        prot_storage.push(prot);

        let mut feats = Vec::new();
        if let Some(chain_meta) = report.chains.iter().find(|c| c.chain_id == ch_dna.chain_id) {
            for dom in &chain_meta.domains {
                let s = u32::from(dom.span.start_1based().saturating_sub(1)) * 3 + 1;
                let e = u32::from(dom.span.end_1based()) * 3;
                feats.push(GenBankFeatureAnnotation {
                    label: dom.label.clone(),
                    feature_key: "misc_feature".to_owned(),
                    start_bp1: s,
                    end_bp1: e,
                    note: Some("Domain span".to_owned()),
                });
            }
            if let Some(ref cp) = chain_meta.cleavage_profile {
                for tag in &cp.detected_tags {
                    let s = u32::from(tag.span.start_1based().saturating_sub(1)) * 3 + 1;
                    let e = u32::from(tag.span.end_1based()) * 3;
                    feats.push(GenBankFeatureAnnotation {
                        label: format!("{:?} ({:?})", tag.kind, tag.terminus),
                        feature_key: "misc_feature".to_owned(),
                        start_bp1: s,
                        end_bp1: e,
                        note: Some("Terminal engineering tag".to_owned()),
                    });
                }
            }
        }
        for edit in &opt.edits {
            if matches!(
                edit.reason,
                pvault_core::dna::DnaEditReason::RestrictionSite
                    | pvault_core::dna::DnaEditReason::CrypticRbsOrSplice
                    | pvault_core::dna::DnaEditReason::RescueMutation
            ) {
                let s = u32::from(edit.codon_pos1.saturating_sub(1)) * 3 + 1;
                feats.push(GenBankFeatureAnnotation {
                    label: format!("codon_{}", edit.codon_pos1),
                    feature_key: "misc_feature".to_owned(),
                    start_bp1: s,
                    end_bp1: s + 2,
                    note: Some(edit.detail.clone()),
                });
            }
        }
        feature_storage.push(feats);
    }

    let mut out = Vec::with_capacity(prot_storage.len());
    let mut store_idx = 0usize;
    for ch_dna in &dna_sec.chains {
        let Some(ref opt) = ch_dna.optimization else {
            continue;
        };
        let Some(dna_str) = opt.optimized_dna.as_deref() else {
            continue;
        };
        out.push(DnaExportRecord {
            name: ch_dna.header.as_str(),
            dna: dna_str,
            protein_translation: prot_storage[store_idx].as_str(),
            host: opt.host,
            transl_table: opt.transl_table,
            cai: opt.after_qc.cai,
            gc_pct: opt.after_qc.gc_pct,
            synthesis_ready: opt.after_qc.synthesis_ready,
            features: feature_storage[store_idx].as_slice(),
        });
        store_idx += 1;
    }
    out
}

fn write_optional_cli_dna_exports(
    args: &crate::AuditArgs,
    report: &ConstructAuditReportDto,
) -> anyhow::Result<()> {
    if args.emit_dna_gb.is_none() && args.emit_dna_csv.is_none() {
        return Ok(());
    }
    let mut feature_storage = Vec::new();
    let mut prot_storage = Vec::new();
    let records = build_cli_dna_export_records(report, &mut feature_storage, &mut prot_storage);
    anyhow::ensure!(
        !records.is_empty(),
        "No valid codon-optimized DNA chains available to export"
    );
    if let Some(ref gb_path) = args.emit_dna_gb {
        let mut combined = String::new();
        for rec in &records {
            combined.push_str(&pvault_core::dna::format_dna_genbank(rec));
        }
        write_atomic_text_file(gb_path, &combined)?;
    }
    if let Some(ref csv_path) = args.emit_dna_csv {
        let csv = pvault_core::dna::format_dna_order_csv(&records);
        write_atomic_text_file(csv_path, &csv)?;
    }
    Ok(())
}

fn finalize_cli_audit_json(
    audit_report: &ConstructAuditReportDto,
    sanitized_vault: Option<pvault_audit::VaultLabel>,
    resolved_cid: Option<u32>,
    output_path: Option<&std::path::Path>,
) -> anyhow::Result<serde_json::Value> {
    let mut val = serde_json::to_value(audit_report)?;
    if let Some(obj) = val.as_object_mut() {
        if let Some(label) = sanitized_vault {
            obj.insert(
                "vault".to_owned(),
                serde_json::Value::String(label.into_string()),
            );
        }
        if let Some(cid_u32) = resolved_cid {
            obj.insert("cluster_id".to_owned(), serde_json::json!(cid_u32));
        }
    }
    if let Some(out_path) = output_path {
        let json_bytes = serde_json::to_vec_pretty(&val)?;
        std::fs::write(out_path, &json_bytes)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "exported_path".to_owned(),
                serde_json::Value::String(out_path.display().to_string()),
            );
            obj.insert(
                "exported_bytes".to_owned(),
                serde_json::json!(json_bytes.len()),
            );
        }
    }
    Ok(val)
}

fn resolve_cli_audit_explicit_cluster<S: pvault_storage::backend::VaultStorage>(
    args: &crate::AuditArgs,
    service: &VaultService<S>,
) -> anyhow::Result<Option<ClusterId>> {
    use pvault_query::service::{AuditRequestSelector, parse_audit_request_selector};
    match parse_audit_request_selector(args.cluster_id, args.family.as_deref())? {
        AuditRequestSelector::ClusterId(cid) => Ok(Some(
            service
                .reader()
                .resolve_cluster(ClusterSelector::ById(cid))?,
        )),
        AuditRequestSelector::FamilyName(fam) => Ok(Some(
            service
                .reader()
                .resolve_cluster(ClusterSelector::ByFamily(&fam))?,
        )),
        AuditRequestSelector::Auto => Ok(None),
    }
}

fn resolve_cli_audit_fasta_or_seq(args: &crate::AuditArgs) -> anyhow::Result<Option<String>> {
    if let Some(ref fasta_arg) = args.fasta {
        let candidate_path = std::path::Path::new(fasta_arg);
        if candidate_path.is_file() {
            return Ok(Some(std::fs::read_to_string(candidate_path)?));
        }
        return Ok(Some(fasta_arg.clone()));
    }
    Ok(args.construct_seq.clone())
}

pub(super) fn attach_cli_hoisted_suite(
    hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
    construct_seq: Option<&str>,
    batch_fasta: Option<&std::path::Path>,
    dms_window: Option<&str>,
    top_k: usize,
    full_dms_export: bool,
    val: &mut serde_json::Value,
) -> anyhow::Result<()> {
    use pvault_query::reader::{
        HoistedConstructSuiteRequest, MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs,
        parse_dms_window_spec,
    };

    let base_res: Option<Vec<Residue>> = construct_seq
        .map(|s| s.bytes().filter_map(Residue::from_ascii).collect())
        .filter(|v: &Vec<Residue>| !v.is_empty());
    let batch_seqs = match batch_fasta {
        Some(fasta_path) => {
            let raw_fasta = std::fs::read_to_string(fasta_path)?;
            Some(parse_batch_fasta_constructs(&raw_fasta)?)
        }
        None => None,
    };
    let dms_span = match dms_window {
        Some(win_spec) => Some(parse_dms_window_spec(win_spec)?),
        None => None,
    };
    let dms_top_k = if full_dms_export {
        usize::from(MAX_DMS_WINDOW_COLS) * 19
    } else {
        top_k.max(1)
    };
    let suite = hoisted.evaluate_suite(&HoistedConstructSuiteRequest {
        base_residues: base_res.as_deref(),
        include_single_fitness: base_res.is_some(),
        batch_construct_seqs: batch_seqs.as_deref(),
        dms_span,
        dms_top_k,
    })?;
    if let (Some(obj), Some(suite_obj)) = (
        val.as_object_mut(),
        serde_json::to_value(&suite)?.as_object(),
    ) {
        obj.extend(suite_obj.clone());
        if let Some(ref res) = base_res {
            let poly = pvault_core::types::PolypeptideSlice::full_length(res);
            let biophys = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly);
            let sp_cleavage_pos = pvault_core::biophysics::signal_peptide_cleavage_pos(poly);
            obj.insert(
                "construct_topology".to_owned(),
                serde_json::json!({
                    "has_signal_peptide": biophys.has_signal_peptide,
                    "signal_peptide_provenance": biophys.signal_peptide_provenance,
                    "signal_peptide_cleavage_pos": sp_cleavage_pos,
                    "tm_helices": biophys.tm_helices,
                    "coiled_coils": biophys.coiled_coils,
                }),
            );
        }
    }
    Ok(())
}

fn print_audit_construct_text(
    args: &crate::AuditArgs,
    resolved_cid: Option<u32>,
    report: &ConstructAuditReportDto,
) {
    print!(
        "{}",
        format_audit_construct_text(args, resolved_cid, report)
    );
}

fn epistasis_frame_label(frame: pvault_core::epistasis::EpistasisCoordinateFrame) -> &'static str {
    match frame {
        pvault_core::epistasis::EpistasisCoordinateFrame::Centroid => "centroid",
        pvault_core::epistasis::EpistasisCoordinateFrame::Construct => "construct",
    }
}

fn mutational_effect_label(class: pvault_core::epistasis::MutationalEffectClass) -> &'static str {
    class.as_str()
}

fn resolve_chain_header(chains: &[ChainViabilityDto], chain_id: u32) -> &str {
    chains
        .iter()
        .find(|c| c.chain_id == chain_id)
        .map_or("-", |c| c.header.as_str())
}

fn format_posterior_badge(prob: Option<f32>) -> String {
    match prob {
        Some(p) if p.is_finite() => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped finite probability in [0.0, 1.0] * 100.0 rounded fits exactly in u8 (0..=100)"
            )]
            let pct = (p.clamp(0.0, 1.0) * 100.0).round() as u8;
            format!(" ({pct}%)")
        }
        _ => String::new(),
    }
}

fn format_spans_badge(spans: &[pvault_core::types::ConstructSpan1]) -> String {
    if spans.is_empty() {
        return String::new();
    }
    let formatted = spans
        .iter()
        .map(|s| {
            let a = s.start_1based();
            let b = s.end_1based();
            if a == b {
                format!("{a}")
            } else {
                format!("{a}..={b}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(" [{formatted}]")
}

struct FindingRenderEntry<'a> {
    badge: &'static str,
    category: &'static str,
    chain_id: Option<u32>,
    code: &'static str,
    message: &'a str,
    spans: &'a [pvault_core::types::ConstructSpan1],
    posterior_probability: Option<f32>,
    evidence_terms: &'a [pvault_core::biophysics::DiagnosticEvidenceTermDto],
}

fn append_finding_entries_text(
    out: &mut String,
    heading: &str,
    entries: &[FindingRenderEntry<'_>],
    chains: &[ChainViabilityDto],
    verbose: bool,
) {
    use std::fmt::Write as _;

    if entries.is_empty() {
        return;
    }
    let n_chains = chains.len();
    let _ = writeln!(out, "  {heading} ({}):", entries.len());
    for entry in entries {
        let chain_prefix = if n_chains > 1
            && let Some(cid) = entry.chain_id
        {
            let c_hdr = resolve_chain_header(chains, cid);
            format!("[Chain #{cid}: {c_hdr}] ")
        } else {
            String::new()
        };
        let span_badge = format_spans_badge(entry.spans);
        let conf_badge = format_posterior_badge(entry.posterior_probability);
        let _ = writeln!(
            out,
            "    [{:<8}] ({:<9}) {chain_prefix}{}{span_badge}{conf_badge}: {}",
            entry.badge, entry.category, entry.code, entry.message
        );
        if verbose && !entry.evidence_terms.is_empty() {
            let _ = writeln!(out, "               Evidence:");
            for term in entry.evidence_terms {
                let _ = writeln!(
                    out,
                    "                 - {} ({:+.2} log-odds): {}",
                    term.source, term.delta_log_odds, term.detail
                );
            }
        }
    }
}

fn append_skipped_checks_text(
    out: &mut String,
    skipped: &[pvault_audit::SkippedCheckDto],
    chains: &[ChainViabilityDto],
) {
    use std::fmt::Write as _;

    if skipped.is_empty() {
        return;
    }
    let _ = writeln!(out, "  Skipped ({}):", skipped.len());
    for sk in skipped {
        let prefix = if chains.len() > 1
            && let Some(cid) = sk.chain_id
        {
            format!("[Chain #{cid}: {}] ", resolve_chain_header(chains, cid))
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "    [SKIPPED ] {prefix}{}: {}",
            sk.code.as_str(),
            sk.reason
        );
    }
}

fn append_audit_header_and_ledger_text(
    out: &mut String,
    args: &crate::AuditArgs,
    resolved_cid: Option<u32>,
    report: &ConstructAuditReportDto,
) {
    use std::fmt::Write as _;

    let n_chains = report.chains.len();
    let scope_label = match resolved_cid {
        Some(cid) => format!("Cluster {cid} in {}", args.vault.display()),
        None if n_chains > 1 => format!("{n_chains}-Chain Complex in {}", args.vault.display()),
        None => format!("De Novo in {}", args.vault.display()),
    };
    let host_suffix = match report.host {
        None => String::new(),
        Some(host) => format!(
            " | Host: {} ({})",
            host.display_label(),
            report.intent.as_str()
        ),
    };
    let _ = writeln!(
        out,
        "Pre-Flight Construct Audit ({scope_label}){host_suffix} [scope={}, detected_conflicts={}, partial={}, not_evaluated={}, observations={}, skipped={}]",
        report.audit_scope.as_str(),
        report.detected_conflicts,
        report.partial_checks,
        report.not_evaluated_checks,
        report.observation_count,
        report.skipped_count
    );
    let cov = report.evidence_coverage;
    let _ = writeln!(
        out,
        "  Evidence Coverage: homology={}, domains={}, structure_3d={}",
        cov.homology.as_str(),
        cov.domains.as_str(),
        cov.structure_3d.as_str(),
    );
    let chk = report.audit_checks;
    let quaternary_suffix = chk
        .quaternary_and_assembly
        .map_or_else(String::new, |q| format!(", quaternary={}", q.as_str()));
    let _ = writeln!(
        out,
        "  Audit Checks: input={}, leader_host={}, cleavage={}, topology={}, surface_3d={}, cofactors={}, buffer_pi={}, fitness={}{quaternary_suffix}",
        chk.input_and_translation.as_str(),
        chk.leader_and_host.as_str(),
        chk.cleavage_and_proteases.as_str(),
        chk.topology_and_fold.as_str(),
        chk.disulfides_and_surface_3d.as_str(),
        chk.cofactors_and_metals.as_str(),
        chk.buffer_and_pi.as_str(),
        chk.mutational_fitness.as_str(),
    );
    if !report.template_caveats.is_empty() {
        let caveats: Vec<&str> = report.template_caveats.iter().map(|c| c.as_str()).collect();
        let _ = writeln!(out, "  Template Caveats: {}", caveats.join(", "));
    }
}

pub(super) fn format_audit_construct_text(
    args: &crate::AuditArgs,
    resolved_cid: Option<u32>,
    report: &ConstructAuditReportDto,
) -> String {
    let n_chains = report.chains.len();
    let mut out = String::with_capacity(1536);
    append_audit_header_and_ledger_text(&mut out, args, resolved_cid, report);
    let conflict_entries: Vec<FindingRenderEntry<'_>> = report
        .conflicts
        .iter()
        .map(|c| FindingRenderEntry {
            badge: "CONFLICT",
            category: c.category.as_str(),
            chain_id: c.chain_id,
            code: c.code.as_str(),
            message: &c.message,
            spans: &c.spans,
            posterior_probability: c.posterior_probability,
            evidence_terms: &c.evidence_terms,
        })
        .collect();
    append_finding_entries_text(
        &mut out,
        "Conflicts",
        &conflict_entries,
        &report.chains,
        args.output_opts.verbose,
    );
    let obs_entries: Vec<FindingRenderEntry<'_>> = report
        .observations
        .iter()
        .map(|o| FindingRenderEntry {
            badge: "OBSERVE",
            category: o.category.as_str(),
            chain_id: o.chain_id,
            code: o.code.as_str(),
            message: &o.message,
            spans: &o.spans,
            posterior_probability: o.posterior_probability,
            evidence_terms: &o.evidence_terms,
        })
        .collect();
    append_finding_entries_text(
        &mut out,
        "Observations",
        &obs_entries,
        &report.chains,
        args.output_opts.verbose,
    );
    append_skipped_checks_text(&mut out, &report.skipped, &report.chains);
    append_report_cofactors_text(&mut out, &report.cofactors);
    append_shared_pdb_assemblies_text(&mut out, &report.shared_pdb_assemblies);
    if !report.covalent_complex_components.is_empty() {
        for comp in &report.covalent_complex_components {
            let chains_label = comp
                .member_chain_ids
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            let label = format!("Covalent Complex Buffer [{chains_label}]");
            append_chain_buffer_audit_text(&mut out, &label, &comp.buffer_audit);
        }
    } else if let Some(ref buf) = report.complex_buffer_audit {
        append_chain_buffer_audit_text(&mut out, "Covalent Complex Buffer", buf);
    }
    for ch in &report.chains {
        append_audit_chain_text(&mut out, ch, n_chains > 1);
    }
    if let Some(ref dna_sec) = report.dna {
        append_dna_audit_text(&mut out, dna_sec);
    }
    append_batch_and_dms_audit_text(&mut out, args.top_k.max(1), report);
    out
}

fn append_shared_pdb_assemblies_text(
    out: &mut String,
    shared_pdb_assemblies: &[pvault_audit::SharedPdbAssemblyDto],
) {
    use std::fmt::Write as _;

    if shared_pdb_assemblies.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "  Shared PDB Assemblies ({}):",
        shared_pdb_assemblies.len()
    );
    for asm in shared_pdb_assemblies {
        let mappings_str = asm
            .subunit_mappings
            .iter()
            .map(|m| {
                let tm_clause = m
                    .tm_score
                    .filter(|v| v.is_finite())
                    .map_or_else(String::new, |v| format!(", TM={v:.2}"));
                format!(
                    "Chain #{}->{}_{} (id={}%, cov={}%{tm_clause})",
                    m.query_chain_id, asm.pdb_id, m.pdb_chain, m.pct_id_1d, m.cov_query
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let max_tm_clause = asm
            .max_tm_score
            .filter(|v| v.is_finite())
            .map_or_else(String::new, |v| format!(", max_TM={v:.2}"));
        let res_clause = asm
            .resolution_angstroms
            .filter(|r| r.is_finite() && *r > 0.0)
            .map_or_else(String::new, |r| format!(", res={r:.2}A"));
        let _ = writeln!(
            out,
            "    - {} [max_id={}%, max_cov={}%{max_tm_clause}{res_clause}]: {mappings_str}",
            asm.pdb_id, asm.max_pct_id_1d, asm.max_cov_query
        );
    }
}

fn append_dna_audit_text(out: &mut String, dna_sec: &pvault_audit::ConstructDnaReportDto) {
    use std::fmt::Write as _;

    let _ = writeln!(
        out,
        "  DNA I/O & Codon Optimization (input_mode={}):",
        dna_sec.input_mode.as_str()
    );
    for ch in &dna_sec.chains {
        if let Some(ref tr) = ch.translation {
            let _ = writeln!(
                out,
                "    - Chain #{} ({}): translated frame {:+} (transl_table={}, CDS bp {}..={}, alt_start={})",
                ch.chain_id,
                ch.header,
                tr.frame.as_i8(),
                tr.transl_table.ncbi_id(),
                tr.cds_bp_span.start_bp1,
                tr.cds_bp_span.end_bp1,
                tr.alt_start_used
            );
        }
        if let Some(ref opt) = ch.optimization {
            let _ = writeln!(
                out,
                "      Optimized DNA ({}, {} bp): CAI={:.3}, GC={:.1}% (50bp {:.1}..{:.1}%), stalls={}, RE={}, cryptic={}, homopol={}, synthesis_ready={}{}",
                opt.host.display_label(),
                opt.length_bp,
                opt.after_qc.cai,
                opt.after_qc.gc_pct,
                opt.after_qc.min_window_gc_pct,
                opt.after_qc.max_window_gc_pct,
                opt.after_qc.rare_codon_stalls,
                opt.after_qc.restriction_hits,
                opt.after_qc.cryptic_motif_hits,
                opt.after_qc.homopolymer_runs,
                opt.after_qc.synthesis_ready,
                if opt.after_qc.synthesis_ready_blockers.is_empty() {
                    String::new()
                } else {
                    format!(
                        " [blockers: {}]",
                        opt.after_qc.synthesis_ready_blockers.join(", ")
                    )
                }
            );
        } else if let Some(ref reason) = ch.skipped_reason {
            let _ = writeln!(out, "      DNA skipped: {reason}");
        }
    }
}

fn append_report_cofactors_text(
    out: &mut String,
    cofactors: &[pvault_audit::CofactorAnnotationDto],
) {
    use pvault_audit::CofactorEvidenceTier;
    use std::fmt::Write as _;

    if cofactors.is_empty() {
        return;
    }
    let genuine: Vec<String> = cofactors
        .iter()
        .filter(|c| c.tier.is_biological_cofactor())
        .map(format_cofactor_annotation_text)
        .collect();
    let ligands: Vec<String> = cofactors
        .iter()
        .filter(|c| c.tier == CofactorEvidenceTier::SmallMoleculeOrInhibitor)
        .map(format_bound_ligand_annotation_text)
        .collect();
    let unvetted: Vec<String> = cofactors
        .iter()
        .filter(|c| c.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal)
        .map(format_bound_ligand_annotation_text)
        .collect();
    if !genuine.is_empty() {
        let _ = writeln!(out, "  Biological Cofactors: {}", genuine.join(", "));
    }
    if !ligands.is_empty() {
        let _ = writeln!(out, "  Bound Ligand / Pocket: {}", ligands.join(", "));
    }
    if !unvetted.is_empty() {
        let _ = writeln!(
            out,
            "  Low-Occupancy / Unvetted Crystal Ligands: {}",
            unvetted.join(", ")
        );
    }
}

fn format_cofactor_provenance_text(prov: pvault_audit::CofactorProvenance) -> &'static str {
    match prov {
        pvault_audit::CofactorProvenance::PdbHolo => "3D holo",
        pvault_audit::CofactorProvenance::Geometry3d => "3D geom",
        pvault_audit::CofactorProvenance::Motif1d => "1D motif",
    }
}

fn format_cofactor_tier_label(tier: pvault_audit::CofactorEvidenceTier) -> &'static str {
    match tier {
        pvault_audit::CofactorEvidenceTier::ProstheticOrVettedMetal => "prosthetic/vetted",
        pvault_audit::CofactorEvidenceTier::CatalyticNucleotideOrSubstrate => "catalytic substrate",
        pvault_audit::CofactorEvidenceTier::SmallMoleculeOrInhibitor => "small molecule",
        pvault_audit::CofactorEvidenceTier::LowOccupancyOrUnvettedMetal => "low-occ/unvetted",
        pvault_audit::CofactorEvidenceTier::FamilyOrSequencePrior => "family prior",
    }
}

fn format_cofactor_facts_suffix(c: &pvault_audit::CofactorAnnotationDto) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ref occ) = c.pdb_occupancy {
        parts.push(format!("{occ} PDB"));
    }
    if let Some(donors) = c.donor_count {
        parts.push(format!("{donors}d"));
    }
    if let Some(dist) = c.min_dist_a {
        parts.push(format!("{dist:.1}A"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(", {}", parts.join(" "))
    }
}

fn format_cofactor_annotation_text(c: &pvault_audit::CofactorAnnotationDto) -> String {
    let src = format_cofactor_provenance_text(c.provenance);
    let tier = format_cofactor_tier_label(c.tier);
    let facts = format_cofactor_facts_suffix(c);
    format!("{} [{tier}, {src}{facts}]", c.label)
}

fn format_bound_ligand_annotation_text(c: &pvault_audit::CofactorAnnotationDto) -> String {
    let src = format_cofactor_provenance_text(c.provenance);
    let facts = format_cofactor_facts_suffix(c);
    format!("{} ({src}{facts})", c.label)
}

fn append_batch_and_dms_audit_text(
    out: &mut String,
    top_k: usize,
    report: &ConstructAuditReportDto,
) {
    use std::fmt::Write as _;

    if let Some(ref lb) = report.batch_leaderboard {
        let mode_label = report
            .batch_leaderboard_meta
            .as_ref()
            .map_or("parent_anchored", |meta| meta.ranking_mode.as_str());
        let src_clause = report
            .batch_leaderboard_meta
            .as_ref()
            .map_or_else(String::new, |meta| {
                format!(", source={}", meta.fitness_source.as_str())
            });
        let _ = writeln!(
            out,
            "  Batch Construct Leaderboard ({} candidates, mode={mode_label}{src_clause}):",
            lb.len()
        );
        if let Some(note) = report
            .batch_leaderboard_meta
            .as_ref()
            .and_then(|meta| meta.epistemic_note.as_deref())
        {
            let _ = writeln!(out, "    Note: {note}");
        }
        for row in lb.iter().take(top_k) {
            let class_clause = match row.status {
                pvault_core::epistasis::BatchVariantStatus::Scored => {
                    row.effect_class.map_or_else(String::new, |cls| {
                        format!(" [{}]", mutational_effect_label(cls))
                    })
                }
                pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage => {
                    " [UNSCORED_OUTSIDE_COVERAGE]".to_owned()
                }
                pvault_core::epistasis::BatchVariantStatus::Outlier(kind) => {
                    format!(" [{}]", kind.as_str())
                }
            };
            let fmt_opt =
                |v: Option<f32>| v.map_or_else(|| "n/a".to_owned(), |x| format!("{x:+.3}"));
            let struct3d_clause = match (row.struct3d_delta_e, row.struct3d_status) {
                (Some(v), Some(st)) => format!(", struct3d={v:+.3} ({})", st.as_str()),
                (Some(v), None) => format!(", struct3d={v:+.3}"),
                (None, Some(st)) => format!(", struct3d=n/a ({})", st.as_str()),
                (None, None) => String::new(),
            };
            let mass_clause = row
                .delta_mass_da
                .map_or_else(String::new, |dm| format!(", dMW={dm:+.4} Da"));
            let site_clause = row
                .site
                .as_deref()
                .map_or_else(String::new, |s| format!(", site={s}"));
            let edit_disp = row.primary_edit.as_deref().unwrap_or(
                if row.status == pvault_core::epistasis::BatchVariantStatus::Scored
                    && row.mutated_sites == 0
                {
                    "WT"
                } else {
                    "-"
                },
            );
            let rank_disp = row.rank.map_or_else(|| "-".to_owned(), |r| format!("#{r}"));
            let _ = writeln!(
                out,
                "    {rank_disp:<4} {:<24} score={}{class_clause} (evo={}, epistatic={}{struct3d_clause}{mass_clause}, muts={}, ultra_viol={}, primary_edit={edit_disp}{site_clause})",
                row.construct_label,
                fmt_opt(row.composite_score),
                fmt_opt(row.evo_delta_e),
                fmt_opt(row.delta_e_epistatic),
                row.mutated_sites,
                row.ultraconserved_violations,
            );
        }
    }
    if let Some(ref dms) = report.dms_window {
        append_dms_window_text(out, top_k, dms);
    }
}

fn append_audit_chain_text(out: &mut String, ch: &ChainViabilityDto, multi_chain: bool) {
    use std::fmt::Write as _;

    if multi_chain {
        if let Some(rep_id) = ch.identical_to_chain_id {
            let _ = writeln!(
                out,
                "  Chain #{} '{}' (len={}, identical_to=#{}, cluster_id={:?}):",
                ch.chain_id, ch.header, ch.seq_len, rep_id, ch.cluster_id,
            );
        } else {
            let _ = writeln!(
                out,
                "  Chain #{} '{}' (len={}, cluster_id={:?}):",
                ch.chain_id, ch.header, ch.seq_len, ch.cluster_id,
            );
        }
    }
    if let Some(ref buf) = ch.buffer_audit {
        append_chain_buffer_audit_text(out, "Buffer & Isoelectric", buf);
    }
    append_chain_fitness_and_epistasis_text(out, ch);
    if let Some(ref cp) = ch.cleavage_profile {
        append_cleavage_profile_text(out, cp);
    }
    if let Some(ref em) = ch.exact_mass {
        append_exact_mass_profile_text(out, em);
    }
    let tm_orient_suffix = ch
        .tm_orientation
        .map_or(String::new(), |o| format!(" tm_orientation={}", o.as_str()));
    let _ = writeln!(
        out,
        "  Construct Topology: has_signal_peptide={} cleavage_pos={:?} tm_helices={}{tm_orient_suffix} coiled_coils={}",
        ch.has_signal_peptide,
        ch.signal_peptide_cleavage_pos
            .map(pvault_core::types::Pos1::get),
        ch.tm_helices,
        ch.coiled_coils,
    );
    if let Some(ref loc) = ch.subcellular_localization {
        let comps = loc
            .top_compartments
            .iter()
            .map(|c| {
                let span_suffix = c.motif_span.map_or_else(String::new, |sp| {
                    format!(" [motif {}..={}]", sp.start_1based(), sp.end_1based())
                });
                format!(
                    "{} ({:.1}%){span_suffix}",
                    c.compartment.as_str(),
                    f64::from(c.probability) * 100.0
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "  Subcellular Localization: {comps} | Membrane: {} ({:.1}%)",
            loc.primary_membrane_association.as_str(),
            f64::from(loc.primary_membrane_association_probability) * 100.0,
        );
    }
    if !ch.unmodeled_3d_spans.is_empty() {
        let spans = ch
            .unmodeled_3d_spans
            .iter()
            .map(|s| format!("{}..={}", s.start_1based(), s.end_1based()))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  Unmodeled / Low-Confidence 3D Spans: {spans}");
    }
    if !ch.nglyc_sequon_spans.is_empty() {
        let spans = ch
            .nglyc_sequon_spans
            .iter()
            .map(|s| format!("{}..={}", s.start_1based(), s.end_1based()))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  N-Glycosylation Sequons (N-X-S/T): {spans}");
    }
    if let Some(ref surf) = ch.surface_audit {
        append_surface_audit_provenance_text(out, surf);
    }
}

fn append_chain_fitness_and_epistasis_text(out: &mut String, ch: &ChainViabilityDto) {
    use std::fmt::Write as _;

    if let Some(ref fit) = ch.construct_fitness {
        let effect = fit
            .effect_class
            .map_or("unanchored", mutational_effect_label);
        let ref_clause = fit.reference_accession.as_deref().map_or_else(
            || format!(", ref_id={:.1}%", fit.reference_pct_id),
            |acc| format!(", ref={acc} ({:.1}% id)", fit.reference_pct_id),
        );
        let struct3d_clause = fit
            .struct3d_delta_e
            .map_or_else(String::new, |v| format!(", ΔE_3d = {v:+.2}"));
        let evo_clause = fit
            .evo_delta_e
            .map_or_else(String::new, |v| format!(", ΔE_evo = {v:+.2}"));
        let src_clause = fit
            .fitness_source
            .map_or_else(String::new, |s| format!(", source = {}", s.as_str()));
        let scope_clause = match fit.fitness_scope {
            Some(pvault_core::epistasis::FitnessScope::DomainScoped {
                scored_span,
                cargo_coverage_pct,
            }) => {
                let unscored = if fit.unscored_out_of_domain_positions.is_empty() {
                    String::new()
                } else {
                    format!(
                        ", +{} unscored out-of-domain",
                        fit.unscored_out_of_domain_positions.len()
                    )
                };
                format!(
                    ", scope = domain_scoped (aa {}..={}, {cargo_coverage_pct:.1}% cargo{unscored})",
                    scored_span.start_1based(),
                    scored_span.end_1based()
                )
            }
            Some(pvault_core::epistasis::FitnessScope::WholeCargo) | None => String::new(),
        };
        let _ = writeln!(
            out,
            "  Single Construct Fitness: ΔE_total = {:+.2} (ΔE_indep = {:+.2}, ΔE_epistatic = {:+.2}{struct3d_clause}{evo_clause}, muts = {}, effect = {effect}{src_clause}{scope_clause}{ref_clause})",
            fit.delta_e_total, fit.delta_e_indep, fit.delta_e_epistatic, fit.mutated_positions,
        );
    }
    if let Some(ref ep) = ch.epistasis {
        let _ = writeln!(
            out,
            "  Cluster Epistasis: cluster_id={} frame={} evaluated_seqs={} active_cols={} top_couplings={}",
            ep.cluster_id.get(),
            epistasis_frame_label(ep.coordinate_frame),
            ep.evaluated_seqs,
            ep.active_columns,
            ep.top_couplings.len(),
        );
    }
}

fn append_surface_audit_provenance_text(
    out: &mut String,
    surf: &pvault_audit::ChainSurfaceAuditDto,
) {
    use std::fmt::Write as _;

    let cov_suffix = surf
        .template_coverage_pct
        .map_or_else(String::new, |cov| format!(" ({cov}% cov)"));
    match (&surf.template_accession, surf.template_source) {
        (Some(acc), Some(src)) => {
            let src_label = src.as_str();
            let _ = writeln!(
                out,
                "  3D Surface Template: {acc} [{src_label}]{cov_suffix}"
            );
        }
        (Some(acc), None) => {
            let _ = writeln!(out, "  3D Surface Template: {acc}{cov_suffix}");
        }
        (None, Some(src)) => {
            let src_label = src.as_str();
            let _ = writeln!(out, "  3D Surface Template: [{src_label}]{cov_suffix}");
        }
        (None, None) if !cov_suffix.is_empty() => {
            let _ = writeln!(out, "  3D Surface Template:{cov_suffix}");
        }
        (None, None) => {}
    }
    if surf.interchain_disulfide_cysteines_count > 0 {
        let _ = writeln!(
            out,
            "  Inter-Chain 3D Disulfide Cysteines: {} (covalent partner-bridged; excluded from free-Cys count)",
            surf.interchain_disulfide_cysteines_count,
        );
    }
    if !surf.projected_domains.is_empty() {
        let _ = writeln!(
            out,
            "  Composite Multi-Domain 3D Templates ({}):",
            surf.projected_domains.len()
        );
        for dom in &surf.projected_domains {
            let _ = writeln!(
                out,
                "    - {}..={} -> {} [{}] ({}% id, {} mapped aa)",
                dom.query_span.start_1based(),
                dom.query_span.end_1based(),
                dom.template_accession,
                dom.template_source
                    .map_or("unknown", pvault_core::types::StructureSource::as_str),
                dom.identity_pct,
                dom.mapped_residues,
            );
        }
    }
}

fn append_chain_buffer_audit_text(
    out: &mut String,
    label: &str,
    buf: &pvault_query::service::IsoelectricBufferAuditDto,
) {
    use std::fmt::Write as _;

    let acidic_esc = match (buf.recommended_acidic_buffer, buf.recommended_acidic_charge) {
        (Some(name), Some(z)) => format!("{name} (Z={z:+.2})"),
        _ => "abstained".to_owned(),
    };
    let basic_esc = match (buf.recommended_basic_buffer, buf.recommended_basic_charge) {
        (Some(name), Some(z)) => format!("{name} (Z={z:+.2})"),
        _ => "abstained".to_owned(),
    };
    let _ = writeln!(
        out,
        "  {label}: pI={:.2} Z(pH 7.4)={:+.2} Z(MES pH 6.0)={:+.2} Z(EPPS pH 8.5)={:+.2} crash_ph74={} [acidic={acidic_esc}, basic={basic_esc}]",
        buf.active_pi,
        buf.net_charge_ph74,
        buf.charge_mes_ph60,
        buf.charge_epps_ph85,
        buf.in_precipitation_zone,
    );
}

fn append_cleavage_profile_text(
    out: &mut String,
    cp: &pvault_core::biophysics::CleavageMatureProfileDto,
) {
    use std::fmt::Write as _;

    if cp.detected_tags.is_empty()
        && !cp.has_any_protease_site()
        && cp.blocked_protease_sites.is_empty()
    {
        return;
    }
    let tag_str = if cp.detected_tags.is_empty() {
        "none".to_owned()
    } else {
        cp.detected_tags
            .iter()
            .copied()
            .map(pvault_core::biophysics::DetectedTerminalTagDto::display_string)
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let (m_s, m_e) = cp
        .mature_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    let (c_s, c_e) = cp
        .target_core_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    if let Some(ps) = cp.display_protease_sites() {
        let _ = writeln!(
            out,
            "  Cleavage & Tags: tags=[{tag_str}] protease={ps} mature={m_s}..={m_e} target_core={c_s}..={c_e}"
        );
    } else if !cp.blocked_protease_sites.is_empty() {
        let blocked_str = cp
            .blocked_protease_sites
            .iter()
            .map(|b| {
                format!(
                    "{} ({}..={}, P1'={})",
                    b.label,
                    b.motif_span.start_1based(),
                    b.motif_span.end_1based(),
                    b.p1_prime.to_char()
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "  Cleavage & Tags: tags=[{tag_str}] blocked_protease=[{blocked_str}] (uncleaved; mature=1..={m_e}, target_core={c_s}..={c_e})"
        );
    } else {
        let _ = writeln!(
            out,
            "  Cleavage & Tags: tags=[{tag_str}] (retained, uncleaved; mature=1..={m_e}, target_core={c_s}..={c_e})"
        );
    }
}

fn append_exact_mass_profile_text(
    out: &mut String,
    em: &pvault_core::biophysics::ConstructExactMassProfileDto,
) {
    use std::fmt::Write as _;

    let _ = writeln!(
        out,
        "  Exact Mass (LC-MS, neutral, reduced): expressed mono={:.4} Da, avg={:.2} Da [{}]",
        em.expressed.monoisotopic_da, em.expressed.average_da, em.expressed.formula,
    );
    if let Some(ref mr) = em.mature_reduced {
        let _ = writeln!(
            out,
            "    Mature Reduced: mono={:.4} Da, avg={:.2} Da [{}]",
            mr.monoisotopic_da, mr.average_da, mr.formula,
        );
    }
    if em.met1_excised_mono_da.is_some() || em.pyroglu_mono_da.is_some() {
        let mut notes = Vec::new();
        if let Some(m1) = em.met1_excised_mono_da {
            notes.push(format!("-Met1={m1:.4} Da"));
        }
        if let Some(pg) = em.pyroglu_mono_da {
            notes.push(format!("pyroGlu={pg:.4} Da"));
        }
        let _ = writeln!(out, "    LC-MS Proteoforms: {}", notes.join(", "));
    }
}

fn append_dms_window_text(
    out: &mut String,
    top_k: usize,
    dms: &pvault_query::reader::WindowedDmsReport,
) {
    use std::fmt::Write as _;

    let frame = dms.coordinate_frame().as_str();
    let (span_start, span_end) = match dms.target {
        pvault_core::epistasis::DmsWindowTarget::Construct { span } => {
            (span.start_1based(), span.end_1based())
        }
        pvault_core::epistasis::DmsWindowTarget::Centroid { span } => {
            (span.start_1based(), span.end_1based())
        }
    };
    let cols_suffix = match dms.centroid_span {
        Some(cs) if frame == "construct" => {
            format!(", cols={}..={}", cs.start_1based(), cs.end_1based())
        }
        _ => String::new(),
    };
    let locked_clause = if dms.locked_positions.is_empty() {
        String::new()
    } else {
        let list = dms
            .locked_positions
            .iter()
            .map(u16::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!(" (locked=[{list}])")
    };
    let unaligned_clause = if dms.unaligned_positions.is_empty() {
        String::new()
    } else {
        let list = dms
            .unaligned_positions
            .iter()
            .map(u16::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!(", unaligned=[{list}]")
    };
    let src_suffix = dms
        .fitness_source
        .map_or_else(String::new, |s| format!(", source={}", s.as_str()));
    let _ = writeln!(
        out,
        "  Windowed In-Silico DMS [{span_start}..={span_end}] (frame={frame}{cols_suffix}{src_suffix}): mutable_cols={}, locked_cols={}{locked_clause}{unaligned_clause}",
        dms.mutable_columns_count, dms.locked_columns_count,
    );
    let fmt_opt = |v: Option<f32>| v.map_or_else(|| "n/a".to_owned(), |x| format!("{x:+.3}"));
    if !dms.top_single_mutants.is_empty() {
        let _ = writeln!(
            out,
            "    Top Single Mutants ({}):",
            dms.top_single_mutants.len()
        );
        if let Some(ref note) = dms.rank_note {
            let _ = writeln!(out, "      Note: {note}");
        }
        for m in dms.top_single_mutants.iter().take(top_k) {
            let struct3d_clause = m
                .struct3d_delta_e
                .map_or_else(String::new, |v| format!(", struct3d={v:+.3}"));
            let _ = writeln!(
                out,
                "      #{:<2} {:<8} score={:+.3} (evo={}, epistatic={}{struct3d_clause}, locked={})",
                m.rank,
                m.mutation_code,
                m.composite_score,
                fmt_opt(m.evo_delta_e),
                fmt_opt(m.delta_e_epistatic),
                m.ultraconserved,
            );
        }
    }
    if !dms.most_deleterious_sites.is_empty() {
        let _ = writeln!(
            out,
            "    Most Deleterious / Intolerant Sites ({}):",
            dms.most_deleterious_sites.len()
        );
        for site in &dms.most_deleterious_sites {
            let pos = site
                .construct_pos
                .map(pvault_core::types::ConstructPos1::get)
                .or_else(|| site.centroid_col.map(pvault_core::types::CentroidCol1::get))
                .unwrap_or(0);
            let _ = writeln!(
                out,
                "      {}{pos:<4} mean={:+.3} worst={} ({:+.3}) deleterious={}/{}",
                site.wt_aa,
                site.mean_delta_e,
                site.worst_mutation,
                site.worst_delta_e,
                site.deleterious_count,
                site.evaluated_count,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_audit::{
        AuditConflictCode, AuditConflictDto, AuditObservationCode, AuditObservationDto,
        ChainSurfaceAuditDto,
    };
    use pvault_core::types::{ConstructSpan1, StructureSource};

    fn make_minimal_audit_args() -> crate::AuditArgs {
        crate::AuditArgs {
            vault: std::path::PathBuf::from("test.pvault"),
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
            top_k: 16,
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
                json: false,
                verbose: false,
            },
        }
    }

    #[test]
    fn format_audit_text_renders_posterior_badge_and_verbose_evidence_ledger() {
        let mut args = make_minimal_audit_args();
        let prob_conflict = AuditConflictDto::for_chain(
            1,
            vec![ConstructSpan1::from_raw_1based(10, 30).expect("span")],
            AuditConflictCode::TmInCytosolic,
            "1 predicted transmembrane helix detected.".to_owned(),
        )
        .with_calibrated_evidence(pvault_core::biophysics::CalibratedDiagnosticEvidence {
            posterior_probability: Some(0.94),
            evidence_terms: vec![
                pvault_core::biophysics::DiagnosticEvidenceTermDto {
                    source: "hessa_dg_app".to_owned(),
                    delta_log_odds: 3.12,
                    detail: "Hessa apparent membrane insertion dG".to_owned(),
                },
                pvault_core::biophysics::DiagnosticEvidenceTermDto {
                    source: "prior".to_owned(),
                    delta_log_odds: -0.37,
                    detail: "Baseline TM prior".to_owned(),
                },
            ],
        });
        let det_conflict = AuditConflictDto::for_chain(
            1,
            Vec::new(),
            AuditConflictCode::InternalStopCodon,
            "Internal stop codon '*' found.".to_owned(),
        );
        let report = ConstructAuditReportDto {
            detected_conflicts: 2,
            conflicts: vec![det_conflict, prob_conflict],
            ..ConstructAuditReportDto::default()
        };

        let compact = format_audit_construct_text(&args, None, &report);
        assert!(
            compact.contains("Evidence Coverage: homology=none, domains=none, structure_3d=none")
        );
        assert!(compact.contains("TM_IN_CYTOSOLIC [10..=30] (94%):"));
        assert!(compact.contains("INTERNAL_STOP_CODON:"));
        assert!(!compact.contains("INTERNAL_STOP_CODON ("));
        assert!(!compact.contains("hessa_dg_app"));

        args.output_opts.verbose = true;
        let verbose = format_audit_construct_text(&args, None, &report);
        assert!(verbose.contains("TM_IN_CYTOSOLIC [10..=30] (94%):"));
        assert!(verbose.contains("Evidence:"));
        assert!(
            verbose.contains("hessa_dg_app (+3.12 log-odds): Hessa apparent membrane insertion dG")
        );
        assert!(verbose.contains("prior (-0.37 log-odds): Baseline TM prior"));

        // Verify JSON wire omission on deterministic findings and full fields on probabilistic findings
        let json_val = serde_json::to_value(&report).expect("serialize report");
        let conflicts_arr = json_val["conflicts"].as_array().expect("conflicts array");
        assert!(conflicts_arr[0].get("posterior_probability").is_none());
        assert!(conflicts_arr[0].get("evidence_terms").is_none());
        let prob = conflicts_arr[1]["posterior_probability"]
            .as_f64()
            .expect("posterior_probability float");
        assert!((prob - 0.94).abs() < 1e-6, "prob={prob}");
        assert_eq!(
            conflicts_arr[1]["evidence_terms"]
                .as_array()
                .expect("evidence_terms")
                .len(),
            2
        );
    }

    #[test]
    fn format_audit_text_renders_factual_spans_and_3d_template_provenance() {
        let args = make_minimal_audit_args();
        let mut chain = make_wave5a_test_chain();
        chain.unmodeled_3d_spans = vec![ConstructSpan1::from_raw_1based(1, 18).expect("span")];
        chain.nglyc_sequon_spans = vec![ConstructSpan1::from_raw_1based(42, 44).expect("span")];
        let report = ConstructAuditReportDto {
            detected_conflicts: 1,
            conflicts: vec![AuditConflictDto::for_chain(
                1,
                Vec::new(),
                AuditConflictCode::DisulfideInCytosolic,
                "3D disulfide detected under cytosolic intent.".to_owned(),
            )],
            chains: vec![chain],
            ..ConstructAuditReportDto::default()
        };

        let text = format_audit_construct_text(&args, None, &report);
        assert!(text.contains("Conflicts (1):"));
        assert!(text.contains("DISULFIDE_IN_CYTOSOLIC"));
        assert!(text.contains("Unmodeled / Low-Confidence 3D Spans: 1..=18"));
        assert!(text.contains("N-Glycosylation Sequons (N-X-S/T): 42..=44"));
        assert!(!text.contains("Post-Crop Preview"));

        let mut surf_out = String::new();
        append_surface_audit_provenance_text(
            &mut surf_out,
            &ChainSurfaceAuditDto {
                template_accession: Some("AF-P07203-F1".to_owned()),
                template_source: Some(StructureSource::AfdbSwissProt),
                ..ChainSurfaceAuditDto::default()
            },
        );
        assert!(surf_out.contains("3D Surface Template: AF-P07203-F1 [afdb_swissprot]"));

        let mut surf_cov_out = String::new();
        append_surface_audit_provenance_text(
            &mut surf_cov_out,
            &ChainSurfaceAuditDto {
                template_accession: Some("1N8Z_A".to_owned()),
                template_source: Some(StructureSource::WwPdb),
                template_coverage_pct: Some(84),
                ..ChainSurfaceAuditDto::default()
            },
        );
        assert!(
            surf_cov_out.contains("3D Surface Template: 1N8Z_A [pdb100] (84% cov)"),
            "Expected template_coverage_pct in CLI output: {surf_cov_out}"
        );
    }

    fn make_wave5a_test_chain() -> pvault_audit::ChainViabilityDto {
        use pvault_core::biophysics::{
            ConstructCompartmentIntent, evaluate_cleavage_and_mature_profile,
        };
        use pvault_core::epistasis::EpistasisCoordinateFrame;
        use pvault_core::types::PolypeptideSlice;
        use pvault_query::reader::ColumnEpistasisReport;

        let empty_poly = PolypeptideSlice::full_length(&[]);
        let mut ch = pvault_audit::ChainViabilityDto::new_stub(
            1,
            None,
            "Q9WAVE4".to_owned(),
            100,
            pvault_audit::EvidenceCoverageDto::default(),
        );
        ch.cluster_id = Some(3);
        ch.cluster_neff = Some(32.0);
        ch.homolog_count = 64;
        ch.max_hydro_19 = Some(0.0);
        ch.gravy = Some(-0.2);
        ch.aliphatic_index = Some(80.0);
        ch.cleavage_profile = Some(evaluate_cleavage_and_mature_profile(
            empty_poly,
            ConstructCompartmentIntent::Cytosolic,
        ));
        ch.buffer_audit = Some(pvault_core::biophysics::IsoelectricBufferAuditDto::default());
        ch.surface_audit = Some(ChainSurfaceAuditDto {
            template_accession: Some("2SRC_A".to_owned()),
            template_source: Some(StructureSource::WwPdb),
            template_coverage_pct: Some(72),
            ..ChainSurfaceAuditDto::default()
        });
        ch.epistasis = Some(ColumnEpistasisReport {
            cluster_id: ClusterId::new(3).expect("cid"),
            evaluated_seqs: 64,
            active_columns: 24,
            coordinate_frame: EpistasisCoordinateFrame::Construct,
            top_couplings: Vec::new(),
        });
        ch
    }

    #[test]
    fn format_audit_text_renders_epistasis_coordinate_frame_and_wave4_codes() {
        let args = make_minimal_audit_args();
        let chain = make_wave5a_test_chain();

        let report = ConstructAuditReportDto {
            observation_count: 3,
            observations: vec![
                AuditObservationDto::for_complex(
                    AuditObservationCode::EvolutionaryFitnessDestabilizing,
                    "Severely destabilizing ΔE.".to_owned(),
                ),
                AuditObservationDto::for_complex(
                    AuditObservationCode::LowComplexityHomopolymer,
                    "Low-complexity tract detected.".to_owned(),
                ),
                AuditObservationDto::for_complex(
                    AuditObservationCode::BatchHeterogeneousFamiliesWarn,
                    "Batch contains unrelated families.".to_owned(),
                ),
            ],
            chains: vec![chain],
            ..ConstructAuditReportDto::default()
        };

        let text = format_audit_construct_text(&args, Some(3), &report);
        assert!(
            text.contains("Cluster Epistasis: cluster_id=3 frame=construct"),
            "Expected epistasis frame=construct in CLI output: {text}"
        );
        assert!(
            text.contains("3D Surface Template: 2SRC_A [pdb100] (72% cov)"),
            "Expected template_coverage_pct in CLI output: {text}"
        );
        for code in [
            "EVOLUTIONARY_FITNESS_DESTABILIZING",
            "LOW_COMPLEXITY_HOMOPOLYMER",
            "BATCH_HETEROGENEOUS_FAMILIES_WARN",
        ] {
            assert!(
                text.contains(code),
                "Expected diagnostic code {code} in CLI output: {text}"
            );
        }
    }

    #[test]
    fn cli_audit_rejects_conflicting_cluster_and_family_and_out_of_range_top_k() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("cli_conflict.pvault");
        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID ConflictFam\n",
            "#=GF AC PF00001.1\n",
            "P12345.1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
            "//\n"
        );
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::stockholm::parse_stockholm_stream(
            std::io::Cursor::new(sto.as_bytes()),
            |c| writer.add_cluster(c),
        )
        .expect("parse sto");
        writer.finish(&vault_path).expect("finish vault");

        let mut args_conflict = make_minimal_audit_args();
        args_conflict.vault = vault_path;
        args_conflict.cluster_id = Some(0);
        args_conflict.family = Some("PF00001.1".to_owned());
        let err = build_cli_audit_report_and_json(&args_conflict, CliModelOverrides::default())
            .expect_err("CLI audit must reject conflicting --cluster-id and --family");
        assert_eq!(
            err.to_string(),
            "Specify either cluster_id or family_name, not both"
        );

        for bad_top_k in [0usize, 65usize] {
            let mut args_bad_topk = make_minimal_audit_args();
            args_bad_topk.top_k = bad_top_k;
            let err_topk =
                build_cli_audit_report_and_json(&args_bad_topk, CliModelOverrides::default())
                    .expect_err("out-of-range --top-k must fail closed");
            assert!(
                err_topk.to_string().contains("--top-k must be in 1..=64"),
                "unexpected --top-k error: {err_topk}"
            );
        }
    }

    #[test]
    fn w1b_cli_summary_detail_preserves_lossless_dna_gb_and_csv_exports() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("cli_dna_summary.pvault");
        let seq = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRIL";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID SummaryDnaFam\n#=GF AC PF99888.1\nP99888.1/1-60 {seq}\n//\n"
        );
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::stockholm::parse_stockholm_stream(
            std::io::Cursor::new(sto.as_bytes()),
            |c| writer.add_cluster(c),
        )
        .expect("parse sto");
        writer.finish(&vault_path).expect("finish vault");

        let gb_path = tmp.path().join("out.gb");
        let csv_path = tmp.path().join("out.csv");
        let mut args = make_minimal_audit_args();
        args.vault = vault_path;
        args.construct_seq = Some(format!("\u{feff}>CAH2_frag\n{seq}"));
        args.detail = crate::CliAuditDetail::Summary;
        args.host = Some(crate::CliExpressionHost::EColi);
        args.emit_dna = true;
        args.emit_dna_gb = Some(gb_path.clone());
        args.emit_dna_csv = Some(csv_path.clone());

        let (_, report, val) = build_cli_audit_report_and_json(&args, CliModelOverrides::default())
            .expect("summary + --emit-dna-gb + --emit-dna-csv must succeed");
        let gb_text = std::fs::read_to_string(&gb_path).expect("read gb");
        let csv_text = std::fs::read_to_string(&csv_path).expect("read csv");
        assert!(gb_text.contains("LOCUS") && gb_text.contains("ORIGIN"));
        assert!(csv_text.contains("CAH2_frag"));

        let dna = report.dna.as_ref().expect("report.dna preserved");
        let opt = dna.chains[0]
            .optimization
            .as_ref()
            .expect("optimization preserved");
        assert!(opt.dna_spilled, "Summary CLI report must mark dna_spilled");
        assert!(
            opt.optimized_dna.is_none(),
            "Summary must omit optimized_dna"
        );
        assert!(opt.edits.is_empty(), "Summary must clear edits[]");
        assert_eq!(opt.length_bp, (seq.len() + 1) * 3);
        assert_eq!(
            val["dna"]["chains"][0]["optimization"]["dna_spilled"],
            serde_json::json!(true)
        );
    }

    fn mk_test_batch_row(
        rank: Option<u32>,
        construct_idx: u16,
        label: &str,
        status: pvault_core::epistasis::BatchVariantStatus,
        score_edit: (u16, Option<f32>, Option<&str>),
    ) -> pvault_core::epistasis::ConstructBatchRankEntry {
        let (mutated_sites, score, primary_edit) = score_edit;
        pvault_core::epistasis::ConstructBatchRankEntry {
            rank,
            construct_idx,
            construct_label: label.to_owned(),
            status,
            mutated_sites,
            composite_score: score,
            evo_delta_e: score,
            delta_e_epistatic: None,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            struct3d_delta_e: None,
            ultraconserved_violations: 0,
            effect_class: score
                .map(|_| pvault_core::epistasis::MutationalEffectClass::NearlyNeutral),
            unscored_positions: Vec::new(),
            primary_edit: primary_edit.map(str::to_owned),
            site: None,
            delta_mass_da: None,
            breaks_3d_disulfide: false,
            struct3d_status: None,
            unmodeled_3d_sites: Vec::new(),
        }
    }

    #[test]
    fn wave4c_cli_batch_primary_edit_renders_wt_only_for_scored_zero_mut_rows() {
        use pvault_core::epistasis::{BatchOutlierKind, BatchVariantStatus};

        let report = ConstructAuditReportDto {
            batch_leaderboard: Some(vec![
                mk_test_batch_row(
                    Some(1),
                    0,
                    "BEN",
                    BatchVariantStatus::Scored,
                    (1, Some(2.05), Some("M180T (+2.05)")),
                ),
                mk_test_batch_row(
                    Some(2),
                    1,
                    "WT_ROW",
                    BatchVariantStatus::Scored,
                    (0, Some(0.0), None),
                ),
                mk_test_batch_row(
                    None,
                    2,
                    "DNA_OUTLIER",
                    BatchVariantStatus::Outlier(BatchOutlierKind::NucleotideLike),
                    (0, None, None),
                ),
                mk_test_batch_row(
                    None,
                    3,
                    "BAD_INPUT",
                    BatchVariantStatus::Outlier(BatchOutlierKind::InvalidSequenceInput),
                    (0, None, None),
                ),
                mk_test_batch_row(
                    None,
                    4,
                    "UNSCORED_FLANK",
                    BatchVariantStatus::UnscoredOutsideCoverage,
                    (1, None, None),
                ),
            ]),
            ..ConstructAuditReportDto::default()
        };

        let mut out = String::new();
        append_batch_and_dms_audit_text(&mut out, 16, &report);
        let line_for = |lbl: &str| {
            out.lines()
                .find(|l| l.contains(lbl))
                .unwrap_or_else(|| panic!("missing line for {lbl} in:\n{out}"))
        };
        assert!(
            line_for("BEN").contains("#1")
                && line_for("BEN").contains("primary_edit=M180T (+2.05)")
        );
        assert!(
            line_for("WT_ROW").contains("#2") && line_for("WT_ROW").contains("primary_edit=WT")
        );
        for lbl in ["DNA_OUTLIER", "BAD_INPUT", "UNSCORED_FLANK"] {
            let line = line_for(lbl);
            assert!(
                line.trim_start().starts_with("- "),
                "{lbl} must render '-' rank: {line}"
            );
            assert!(
                line.contains("primary_edit=-") && !line.contains("primary_edit=WT"),
                "{lbl} must render primary_edit=-, got: {line}"
            );
        }
    }

    #[test]
    fn rm197_cli_audit_text_renders_factual_subcellular_localization() {
        use pvault_core::biophysics::pvtopo::{
            Loc10Prediction, LocMotifSpan, MemAssoc4Prediction, MembraneAssociationKind,
            SubcellularCompartment,
        };

        let mut loc10 = Loc10Prediction::default();
        loc10.probs[SubcellularCompartment::Nucleus.index()] = 0.875;
        loc10.probs[SubcellularCompartment::Cytoplasm.index()] = 0.340;
        loc10.motif_spans[SubcellularCompartment::Nucleus.index()] = Some(LocMotifSpan {
            start_1based: 12,
            end_1based: 26,
            attention_mass: 0.65,
        });
        let mut mem4 = MemAssoc4Prediction::default();
        mem4.probs[MembraneAssociationKind::Soluble.index()] = 0.960;

        let mut ch = make_wave5a_test_chain();
        ch.subcellular_localization = Some(
            pvault_audit::SubcellularLocalizationDto::from_pvtopo_predictions(&loc10, &mem4, 100),
        );
        let mut out = String::new();
        append_audit_chain_text(&mut out, &ch, false);
        assert!(
            out.contains("Subcellular Localization: nucleus (87.5%) [motif 12..=26], cytoplasm (34.0%) | Membrane: soluble (96.0%)"),
            "CLI audit text must render factual localization and expressed-frame motif span:\n{out}"
        );
    }
}
