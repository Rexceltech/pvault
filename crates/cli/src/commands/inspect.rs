//! `.pvault`, `.p3d`, and `tax.pvtax` Inspection & Provenance Rendering CLI Handlers.

use super::audit::attach_cli_hoisted_suite;
use super::open_vault_service;
use crate::{CliModelOverrides, InspectArgs, InspectScope};
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::types::{
    CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterId, DatasetProvenance, P3dSectionKind,
    StructureSourceSummaryDto,
};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::{
    TopoInspectStatus, VaultService, VepInspectStatus, probe_topo_inspect_status,
    probe_vep_inspect_status,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{P3D_FLAG_HAS_PACKED_RESIDUES, StructureVaultReader};

pub(super) fn format_biophys_algo_fingerprint(
    soa_opt: Option<&SoaBiophysView<'_>>,
) -> (Option<String>, &'static str) {
    match soa_opt {
        Some(soa) => {
            let fp = soa.biophys_algo_fingerprint();
            let status = if fp == CURRENT_BIOPHYS_ALGO_FINGERPRINT {
                "current"
            } else {
                "mismatch"
            };
            (Some(format!("0x{fp:016x}")), status)
        }
        None => (None, "absent"),
    }
}

fn compute_p3d_source_and_license_breakdown(
    p3d: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) -> (
    serde_json::Map<String, serde_json::Value>,
    serde_json::Map<String, serde_json::Value>,
) {
    let mut sources_json = serde_json::Map::new();
    for dto in p3d.source_breakdown() {
        if dto.chain_count > 0 {
            sources_json.insert(
                dto.source_id.clone(),
                serde_json::Value::from(dto.chain_count),
            );
        }
    }
    let mut licenses_json = serde_json::Map::new();
    for (lic, cnt) in p3d.index_view().soa_3d().summarize_licenses() {
        if cnt > 0 {
            licenses_json.insert(
                lic.default_spdx_id().to_owned(),
                serde_json::Value::from(cnt),
            );
        }
    }
    (sources_json, licenses_json)
}

fn format_provenance_block_text(prov: &DatasetProvenance) -> String {
    use core::fmt::Write as _;
    let pol = prov.license_policy.as_borrowed();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "  Provenance ({:?}):\n    Source:      {} (release {})\n    URL:         {}\n    License:     {} ({})",
        prov.origin,
        prov.source_name,
        prov.release_version,
        prov.source_url,
        pol.spdx_id(),
        pol.license_url(),
    );
    if !pol.citation().is_empty() {
        let _ = writeln!(out, "    Citation:    {}", pol.citation());
    }
    if let Some(bio) = prov.biological_content_digest {
        let _ = writeln!(out, "    Bio Digest:  {}", bio.to_hex());
    }
    if let Some(merkle) = prov.merkle_root_sha256 {
        let _ = writeln!(out, "    Merkle Root: {}", merkle.to_hex());
    }
    if let Some(ref topo) = prov.topology {
        for art in topo.artifacts() {
            let _ = writeln!(
                out,
                "    Input File:  {} ({} bytes, sha256={})",
                art.file_name,
                art.byte_len.get(),
                art.sha256.map_or_else(
                    || "none".to_owned(),
                    pvault_core::types::Sha256Digest::to_hex
                )
            );
        }
    }
    out
}

pub(super) fn format_p3d_constituent_sources_text(
    heading: &str,
    sources: &[StructureSourceSummaryDto],
) -> String {
    use core::fmt::Write as _;
    if sources.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "  {heading} ({} sources):", sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let modality = if src.is_experimental {
            "experimental"
        } else {
            "predicted"
        };
        let _ = writeln!(
            out,
            "    [{}] {}: {} (release {}, {}, {} chains)\n        URL:      {}\n        License:  {} ({})\n        Citation: {}",
            idx + 1,
            src.source_id,
            src.source_name,
            src.source_version,
            modality,
            src.chain_count,
            src.source_url,
            src.spdx_license,
            src.license_kind.default_license_url(),
            src.attribution_text,
        );
    }
    out
}

fn format_vep_inspect_status_text(status: &VepInspectStatus) -> String {
    use core::fmt::Write as _;
    let mut out = String::new();
    match status {
        VepInspectStatus::Loaded(d) => {
            let mib = (d.file_bytes as f64) / (1024.0 * 1024.0);
            let _ = writeln!(
                out,
                "  Neural VEP Model ({}): loaded ({} v{}, {mib:.2} MiB, 3d={}, evo={}, indel={})",
                d.filename,
                d.format,
                d.version,
                d.num_members_3d,
                d.num_members_evo,
                d.default_indel_mode,
            );
        }
        VepInspectStatus::Invalid { path, error } => {
            let _ = writeln!(out, "  Neural VEP Model: INVALID ({path}): {error}");
        }
        VepInspectStatus::NotFound { probed_paths } => {
            let _ = writeln!(
                out,
                "  Neural VEP Model: NOT FOUND (probed: {})",
                probed_paths.join(", ")
            );
        }
    }
    out
}

fn format_topo_inspect_status_text(status: &TopoInspectStatus) -> String {
    use core::fmt::Write as _;
    let mut out = String::new();
    match status {
        TopoInspectStatus::Loaded(d) => {
            let mib = (d.file_bytes as f64) / (1024.0 * 1024.0);
            let _ = writeln!(
                out,
                "  Neural Topology Model ({}): loaded ({} v{} {}, {mib:.2} MiB, {} folds, {}ch)",
                d.filename, d.format, d.version, d.arch, d.num_members, d.channels,
            );
        }
        TopoInspectStatus::Invalid { path, error } => {
            let _ = writeln!(out, "  Neural Topology Model: INVALID ({path}): {error}");
        }
        TopoInspectStatus::NotFound { probed_paths } => {
            let _ = writeln!(
                out,
                "  Neural Topology Model: NOT FOUND (probed: {})",
                probed_paths.join(", ")
            );
        }
    }
    out
}

fn collect_p3d_sections_json(
    header: &pvault_storage::p3d::RawP3dHeader,
    total_residues: u64,
) -> Vec<serde_json::Value> {
    let mut sections_json = Vec::with_capacity(P3dSectionKind::COUNT);
    for kind in P3dSectionKind::ALL {
        let desc = header.descriptor(kind);
        let mb = (desc.byte_len as f64) / (1024.0 * 1024.0);
        let bpr = if total_residues > 0 {
            ((desc.byte_len * 8) as f64) / (total_residues as f64)
        } else {
            0.0
        };
        sections_json.push(serde_json::json!({
            "index": kind.as_usize(),
            "name": kind.name(),
            "byte_len": desc.byte_len,
            "megabytes": mb,
            "bits_per_residue": bpr,
            "crc32c": format!("0x{:08x}", desc.crc32c),
        }));
    }
    sections_json
}

pub(super) fn format_p3d_release_dates_text(
    summary: pvault_core::types::ReleaseDateSummary,
) -> String {
    match (summary.min_date, summary.max_date) {
        (Some(min_d), Some(max_d)) if summary.populated_chains > 0 => format!(
            "{} / {} chains ({min_d} .. {max_d})",
            summary.populated_chains, summary.total_chains
        ),
        _ => format!(
            "{} / {} chains (none)",
            summary.populated_chains, summary.total_chains
        ),
    }
}

pub(super) fn p3d_release_dates_json(
    summary: pvault_core::types::ReleaseDateSummary,
) -> serde_json::Value {
    serde_json::json!({
        "populated_chains": summary.populated_chains,
        "total_chains": summary.total_chains,
        "min": summary.min_date.map(|d| d.to_string()),
        "max": summary.max_date.map(|d| d.to_string()),
    })
}

pub(super) fn p3d_disulfides_json(
    view: Option<pvault_core::types::DisulfideSubArenaView<'_>>,
) -> serde_json::Value {
    match view {
        Some(v) => serde_json::json!({
            "present": true,
            "disulfide_chains": v.num_disulfide_chains(),
            "intra_chain_pairs": v.total_intra_pairs(),
            "inter_chain_positions": v.total_inter_positions(),
        }),
        None => serde_json::json!({
            "present": false,
            "disulfide_chains": 0,
            "intra_chain_pairs": 0,
            "inter_chain_positions": 0,
        }),
    }
}

pub(super) fn format_p3d_disulfides_text(
    view: Option<pvault_core::types::DisulfideSubArenaView<'_>>,
) -> String {
    match view {
        Some(v) => format!(
            "PV3DSSB1 ({} chains, {} intra-chain pairs, {} inter-chain Cys positions)",
            v.num_disulfide_chains(),
            v.total_intra_pairs(),
            v.total_inter_positions(),
        ),
        None => "none (0 B overhead)".to_owned(),
    }
}

fn inspect_standalone_p3d(
    args: &InspectArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let p3d = StructureVaultReader::open_path(&args.vault)?;
    let view = p3d.index_view();
    let header = view.header();
    let total_residues: u64 = view.chains().iter().map(|c| u64::from(c.span_len)).sum();
    let has_packed_residues = (header.flags & P3D_FLAG_HAS_PACKED_RESIDUES) != 0;
    let prov = p3d.provenance();
    let sections_json = collect_p3d_sections_json(header, total_residues);

    let (sources_json, licenses_json) = compute_p3d_source_and_license_breakdown(&p3d);
    let release_dates = view.soa_3d().summarize_release_dates();
    let disulfides = view.disulfide_sub_arena();
    let p1d_view = p3d.companion_p1d().index_view();
    let (biophys_fp_hex, biophys_fp_status) =
        format_biophys_algo_fingerprint(p1d_view.soa_biophys().as_ref());
    let base_dir = args
        .vault
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let vep_inspect = probe_vep_inspect_status(base_dir, overrides.vep_model);
    let topo_inspect = probe_topo_inspect_status(base_dir, overrides.topo_model);

    if args.json {
        let val = serde_json::json!({
            "vault_type": "p3d",
            "version": header.version,
            "flags": header.flags,
            "has_packed_residues": has_packed_residues,
            "total_chains": header.num_chains,
            "total_conformations": header.num_conformations,
            "total_residues": total_residues,
            "biophys_algo_fingerprint": biophys_fp_hex,
            "biophys_algo_fingerprint_status": biophys_fp_status,
            "release_dates": p3d_release_dates_json(release_dates),
            "disulfides": p3d_disulfides_json(disulfides),
            "sources": sources_json,
            "licenses": licenses_json,
            "structure_sources": p3d.source_breakdown(),
            "sections": sections_json,
            "provenance": prov,
            "vep": vep_inspect,
            "topo": topo_inspect,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }

    println!(
        "3D Structure Vault (.p3d): {}\n  Version:              {}\n  Chains:               {}\n  Conformations:        {}\n  Total Residues:       {}\n  Packed 5-bit Seq:     {}\n  BiophysAlgo:          {} ({})\n  Release Dates:        {}\n  Disulfides (SSBOND):  {}",
        args.vault.display(),
        header.version,
        header.num_chains,
        header.num_conformations,
        total_residues,
        has_packed_residues,
        biophys_fp_hex.as_deref().unwrap_or("none"),
        biophys_fp_status,
        format_p3d_release_dates_text(release_dates),
        format_p3d_disulfides_text(disulfides),
    );
    if !sources_json.is_empty() {
        println!("  Dataset Sources:");
        for (name, cnt) in &sources_json {
            println!("    {name:<20}: {cnt:>10} chains");
        }
    }
    if !licenses_json.is_empty() {
        println!("  License Breakdown:");
        for (spdx, cnt) in &licenses_json {
            println!("    {spdx:<20}: {cnt:>10} chains");
        }
    }
    println!("  Section Breakdown:");
    for kind in P3dSectionKind::ALL {
        let desc = header.descriptor(kind);
        let mb = (desc.byte_len as f64) / (1024.0 * 1024.0);
        let bpr = if total_residues > 0 {
            ((desc.byte_len * 8) as f64) / (total_residues as f64)
        } else {
            0.0
        };
        println!(
            "    Section {} ({:<24}): {:>10} bytes ({:>6.2} MiB, {:>5.2} bits/residue)",
            kind.as_usize(),
            kind.name(),
            desc.byte_len,
            mb,
            bpr
        );
    }
    print!("{}", format_provenance_block_text(&prov));
    print!(
        "{}",
        format_p3d_constituent_sources_text(
            "Constituent 3D Dataset Provenance",
            p3d.source_breakdown()
        )
    );
    print!("{}", format_vep_inspect_status_text(&vep_inspect));
    print!("{}", format_topo_inspect_status_text(&topo_inspect));
    Ok(())
}

fn inspect_standalone_pvtax(args: &InspectArgs) -> anyhow::Result<()> {
    let pvtax = pvault_storage::taxonomy::TaxPvtaxView::open(
        &args.vault,
        pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
    )?;
    let prov = pvtax.provenance()?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "vault": args.vault.display().to_string(),
                "format": "PVTAX10",
                "num_nodes": pvtax.num_nodes(),
                "num_internal_clades": pvtax.num_internal_clades(),
                "max_tax_id": pvtax.max_tax_id(),
                "provenance": prov,
            }))?
        );
        return Ok(());
    }
    println!(
        "Taxonomy Side-Table (PVTAX10): {}\n  Nodes:           {}\n  Internal Clades: {}\n  Max TaxId:       {}",
        args.vault.display(),
        pvtax.num_nodes(),
        pvtax.num_internal_clades(),
        pvtax.max_tax_id(),
    );
    if let Some(ref p) = prov {
        print!("{}", format_provenance_block_text(p));
    }
    Ok(())
}

fn inspect_vault_overview(
    args: &InspectArgs,
    service: &VaultService<LocalMmapStorage>,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let overview = service.vault_overview();
    let res_cfg = pvault_storage::config::PvaultResourceConfig::global();
    let meta = service.reader().metadata();
    let sb_count = meta.superblock_count();
    let bucket_count = meta.bucket_count();
    let view = service.reader().index_view();
    let (biophys_fp_hex, biophys_fp_status) =
        format_biophys_algo_fingerprint(view.soa_biophys().as_ref());
    let dom_opt = service.reader().domain_sidecar();
    let base_dir = args
        .vault
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let vep_inspect = probe_vep_inspect_status(base_dir, overrides.vep_model);
    let topo_inspect = probe_topo_inspect_status(base_dir, overrides.topo_model);
    if args.json {
        let mut val = serde_json::to_value(&overview)?;
        val["biophys_algo_fingerprint"] = serde_json::to_value(&biophys_fp_hex)?;
        val["biophys_algo_fingerprint_status"] = serde_json::Value::from(biophys_fp_status);
        val["resource_config"] = serde_json::to_value(res_cfg)?;
        val["superblock_fences"] = serde_json::json!({
            "superblock_count": sb_count,
            "bucket_count": bucket_count,
        });
        val["vep"] = serde_json::to_value(&vep_inspect)?;
        val["topo"] = serde_json::to_value(&topo_inspect)?;
        if let Some(dom) = dom_opt {
            val["dom_sidecar"] = serde_json::json!({
                "format": "PVDOM23",
                "num_proteins": dom.num_proteins(),
                "num_loci": dom.num_loci(),
                "num_families": dom.num_families(),
            });
        }
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }
    println!(
        "Vault: {}\n  EntityKind:   {}\n  TopologyMode: {}\n  Clusters:     {}\n  Sequences:    {}\n  Residues:     {}\n  BiophysAlgo:  {} ({})\n  Superblock-LCP Fences: superblocks={}, buckets={}",
        args.vault.display(),
        overview.entity_kind.as_str(),
        overview.topology_mode,
        overview.total_clusters,
        overview.total_sequences,
        overview.total_residues,
        biophys_fp_hex.as_deref().unwrap_or("none"),
        biophys_fp_status,
        sb_count,
        bucket_count,
    );
    println!(
        "  Resource Governance (physical_cores={}, effective_mem={}, encode_batch={} [{}], syncmer_transpose={} [{}]):",
        res_cfg.topology.physical_cores.get(),
        res_cfg.topology.effective_memory,
        res_cfg.ingest.writer_encode_batch_bytes.get(),
        res_cfg.ingest.writer_encode_batch_bytes.source,
        res_cfg.ingest.syncmer_transpose_bytes.get(),
        res_cfg.ingest.syncmer_transpose_bytes.source,
    );
    println!("  Section Breakdown:");
    for sec in &overview.sections {
        println!(
            "    Section {} ({:<24}): {:>10} bytes ({:>6.2} MiB, {:>5.2} bits/residue)",
            sec.index, sec.name, sec.byte_len, sec.megabytes, sec.bits_per_residue
        );
    }
    print!("{}", format_provenance_block_text(&overview.provenance));
    if let Some(dom) = dom_opt {
        println!(
            "  Companion Domain Sidecar (.pdom, PVDOM23): proteins={}, loci={}, families={}",
            dom.num_proteins(),
            dom.num_loci(),
            dom.num_families(),
        );
    }
    if let Some(ref tax_prov) = overview.companion_taxonomy_provenance {
        println!(
            "  Companion Taxonomy (tax.pvtax): {} (release {}, {} [{}])",
            tax_prov.source_name,
            tax_prov.release_version,
            tax_prov.license_policy.as_borrowed().spdx_id(),
            tax_prov.source_url,
        );
    }
    print!(
        "{}",
        format_p3d_constituent_sources_text(
            "Companion 3D Structure Sources",
            &overview.structure_sources
        )
    );
    print!("{}", format_vep_inspect_status_text(&vep_inspect));
    print!("{}", format_topo_inspect_status_text(&topo_inspect));
    Ok(())
}

fn attach_cli_single_cluster_tree(
    service: &VaultService<LocalMmapStorage>,
    args: &InspectArgs,
    cid: ClusterId,
    val: &mut serde_json::Value,
) -> anyhow::Result<()> {
    use pvault_query::reader::VaultTreeExt as _;
    let where_spec =
        pvault_query::service::MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;
    let where_bm = service.resolve_candidate_bitmap(&where_spec)?;
    let og_spec =
        pvault_query::service::resolve_outgroup_spec(service, args.outgroup.as_deref(), Some(cid))?;
    let mut tq = pvault_query::reader::TreeBuildQuery::new(cid);
    tq.filtered_seqs = where_bm.as_ref();
    tq.algorithm = pvault_query::reader::TreeAlgorithm::parse(args.algorithm.as_deref());
    tq.metric = pvault_query::reader::EvolutionaryDistanceMetric::parse(args.metric.as_deref());
    tq.max_leaves = pvault_query::reader::TreeLeafLimit::new_clamped(args.max_leaves);
    tq.outgroup = og_spec
        .as_ref()
        .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed);
    tq.newick_label_mode = if args.newick_support {
        pvault_query::reader::NewickInternalLabelMode::Support
    } else {
        pvault_query::reader::NewickInternalLabelMode::NodeId
    };
    let tree = service.reader().compute_cluster_phylogeny(&tq)?;
    val["algorithm"] = serde_json::Value::from(tree.algorithm.as_str());
    val["metric"] = serde_json::Value::from(tree.metric.as_str());
    val["sampled_leaf_count"] = serde_json::Value::from(tree.sampled_leaf_count);
    val["outgroup_rooted"] = serde_json::Value::from(tree.outgroup_rooted);
    if let Some(ll) = tree.log_likelihood {
        val["log_likelihood"] = serde_json::Value::from(ll);
    }
    if let Some(alpha) = tree.gamma_alpha {
        val["gamma_alpha"] = serde_json::Value::from(alpha);
    }
    val["empirical_freqs_used"] = serde_json::Value::from(tree.empirical_freqs_used);
    if let Some(fb) = tree.ml_nni_fallback_reason {
        val["ml_nni_fallback_reason"] = serde_json::Value::from(fb.as_str());
    }
    val["newick"] = serde_json::Value::from(tree.newick);
    Ok(())
}

pub(crate) fn cmd_inspect(
    args: &InspectArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
    {
        return inspect_standalone_p3d(args, overrides);
    }
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pvtax"))
    {
        return inspect_standalone_pvtax(args);
    }
    let service = open_vault_service(&args.vault, overrides.p3d)?;

    match args.resolve_scope()? {
        InspectScope::SingleCluster(sel) => {
            let dto = service.inspect_cluster(sel, 8)?;
            let mut val = serde_json::to_value(&dto)?;
            let cid = ClusterId::new(dto.cluster_id)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            let wants_tree = args.algorithm.is_some()
                || args.outgroup.is_some()
                || args.newick_support
                || args.metric.is_some();
            if wants_tree {
                attach_cli_single_cluster_tree(&service, args, cid, &mut val)?;
            }
            let needs_hoisted = args.epistasis
                || args.construct_seq.is_some()
                || args.batch_fasta.is_some()
                || args.dms_window.is_some();
            if needs_hoisted {
                let potts_policy = if args.epistasis || args.dms_window.is_some() {
                    pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly
                } else {
                    pvault_core::epistasis::PottsSolvePolicy::Skip
                };
                let hoisted = service.build_hoisted_epistasis_table_with_policy(
                    ClusterSelector::ById(cid),
                    None,
                    64,
                    16,
                    potts_policy,
                )?;
                if args.epistasis {
                    val["epistasis"] = serde_json::to_value(&hoisted.epistasis_report)?;
                }
                attach_cli_hoisted_suite(
                    &hoisted,
                    args.construct_seq.as_deref(),
                    args.batch_fasta.as_deref(),
                    args.dms_window.as_deref(),
                    16,
                    false,
                    &mut val,
                )?;
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        }
        InspectScope::CrossClusterQuery(query_seq) => {
            inspect_cross_cluster_query(&service, args, query_seq)?;
        }
        InspectScope::UnionClusters(where_str) => {
            inspect_union_clusters(&service, args, where_str)?;
        }
        InspectScope::VaultOverview => inspect_vault_overview(args, &service, overrides)?,
    }
    Ok(())
}

fn inspect_cross_cluster_query(
    service: &VaultService<LocalMmapStorage>,
    args: &InspectArgs,
    query_seq: &str,
) -> anyhow::Result<()> {
    let where_spec =
        pvault_query::service::MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;
    let (residues, hits, mut cand_bm) =
        service.resolve_cross_cluster_search_context(query_seq, &where_spec)?;
    let og_spec =
        pvault_query::service::resolve_outgroup_spec(service, args.outgroup.as_deref(), None)?;
    if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
        cand_bm |= og_bm;
    }
    let algorithm = pvault_query::reader::TreeAlgorithm::parse(args.algorithm.as_deref());
    let metric = args.metric.as_deref().map_or(
        pvault_query::reader::EvolutionaryDistanceMetric::LgGamma4Ml,
        |m| pvault_query::reader::EvolutionaryDistanceMetric::parse(Some(m)),
    );
    let newick_label_mode = if args.newick_support {
        pvault_query::reader::NewickInternalLabelMode::Support
    } else {
        pvault_query::reader::NewickInternalLabelMode::NodeId
    };
    let ctx = pvault_query::service::CrossClusterQueryContext::provenance_query(
        &residues,
        "query",
        &hits,
        Some(&cand_bm),
        None,
    );
    let opts = pvault_query::service::CrossClusterInspectOptions {
        top_k_cols: 8,
        algorithm,
        metric,
        max_leaves: pvault_query::reader::TreeLeafLimit::new_clamped(args.max_leaves),
        outgroup: og_spec
            .as_ref()
            .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed),
        newick_label_mode,
        ..pvault_query::service::CrossClusterInspectOptions::default()
    };
    let outcome = service.inspect_cross_cluster_query(&ctx, &opts)?;
    print_cross_cluster_inspect_outcome(outcome)
}

fn inspect_union_clusters(
    service: &VaultService<LocalMmapStorage>,
    args: &InspectArgs,
    where_str: &str,
) -> anyhow::Result<()> {
    let where_spec = pvault_query::service::MetadataFilterSpec::parse_where(Some(where_str))?;
    let mut cand_bm = service
        .resolve_candidate_bitmap(&where_spec)?
        .ok_or_else(|| {
            anyhow::anyhow!(
                "--where '{where_str}' must narrow sequences for multi-cluster union inspection"
            )
        })?;
    let og_spec =
        pvault_query::service::resolve_outgroup_spec(service, args.outgroup.as_deref(), None)?;
    if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
        cand_bm |= og_bm;
    }
    let explicit_anchor = args
        .anchor
        .as_deref()
        .map(|raw| {
            let sel = super::contrast::parse_target_selector(raw)?;
            service.reader().resolve_cluster(sel)
        })
        .transpose()?;
    let algorithm = pvault_query::reader::TreeAlgorithm::parse(args.algorithm.as_deref());
    let metric = args.metric.as_deref().map_or(
        pvault_query::reader::EvolutionaryDistanceMetric::LgGamma4Ml,
        |m| pvault_query::reader::EvolutionaryDistanceMetric::parse(Some(m)),
    );
    let newick_label_mode = if args.newick_support {
        pvault_query::reader::NewickInternalLabelMode::Support
    } else {
        pvault_query::reader::NewickInternalLabelMode::NodeId
    };
    let opts = pvault_query::service::CrossClusterInspectOptions {
        top_k_cols: 8,
        algorithm,
        metric,
        max_leaves: pvault_query::reader::TreeLeafLimit::new_clamped(args.max_leaves),
        outgroup: og_spec
            .as_ref()
            .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed),
        newick_label_mode,
        ..pvault_query::service::CrossClusterInspectOptions::default()
    };
    let outcome = service.inspect_union_clusters(
        &pvault_query::service::CrossClusterUnionAnchorSpec {
            candidate_seqs: &cand_bm,
            explicit_anchor,
        },
        &opts,
    )?;
    print_cross_cluster_inspect_outcome(outcome)
}

fn print_cross_cluster_inspect_outcome(
    outcome: pvault_query::service::CrossClusterInspectionOutcome,
) -> anyhow::Result<()> {
    let mut val = serde_json::to_value(&outcome.dto)?;
    val["algorithm"] = serde_json::Value::from(outcome.tree.algorithm.as_str());
    val["metric"] = serde_json::Value::from(outcome.tree.metric.as_str());
    val["sampled_leaf_count"] = serde_json::Value::from(outcome.tree.sampled_leaf_count);
    val["outgroup_rooted"] = serde_json::Value::from(outcome.tree.outgroup_rooted);
    if let Some(ll) = outcome.tree.log_likelihood {
        val["log_likelihood"] = serde_json::Value::from(ll);
    }
    if let Some(alpha) = outcome.tree.gamma_alpha {
        val["gamma_alpha"] = serde_json::Value::from(alpha);
    }
    val["empirical_freqs_used"] = serde_json::Value::from(outcome.tree.empirical_freqs_used);
    val["newick"] = serde_json::Value::from(outcome.tree.newick);
    println!("{}", serde_json::to_string_pretty(&val)?);
    Ok(())
}
