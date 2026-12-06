//! `.pvault`, `.p3d`, and `tax.pvtax` Inspection & Provenance Rendering CLI Handlers.

use super::audit::attach_cli_hoisted_suite;
use super::open_vault_service;
use crate::{InspectArgs, InspectScope};
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::types::{
    CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterId, DatasetProvenance, P3dSectionKind,
    StructureSourceSummaryDto,
};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::{
    Mpnn3dSourcePresence, MpnnInspectStatus, VaultService, probe_mpnn_inspect_status,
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

fn format_mpnn_inspect_status_text(status: &MpnnInspectStatus) -> String {
    use core::fmt::Write as _;
    let mut out = String::new();
    match status {
        MpnnInspectStatus::LoadedFullBundle(inv) => {
            let total_mib = (inv.total_bytes() as f64) / (1024.0 * 1024.0);
            let _ = writeln!(
                out,
                "  3D Inverse-Folding Weights (MPNN): loaded (4/4 models, {total_mib:.2} MiB)"
            );
            for m in &inv.models {
                let mib = (m.byte_len as f64) / (1024.0 * 1024.0);
                let _ = writeln!(
                    out,
                    "    - {:<30} [{:<13}] {:>8} bytes ({:.2} MiB)",
                    m.filename,
                    m.kind.as_str(),
                    m.byte_len,
                    mib
                );
            }
        }
        MpnnInspectStatus::IncompleteOrInvalid {
            dir,
            missing,
            invalid,
        } => {
            let _ = writeln!(
                out,
                "  3D Inverse-Folding Weights (MPNN): INCOMPLETE OR INVALID in {dir}"
            );
            if !missing.is_empty() {
                let _ = writeln!(
                    out,
                    "    Missing ({}/4): {}",
                    missing.len(),
                    missing.join(", ")
                );
            }
            for detail in invalid {
                let _ = writeln!(out, "    Invalid ({}): {}", detail.filename, detail.error);
            }
        }
        MpnnInspectStatus::NotFound { probed_dirs } => {
            let _ = writeln!(
                out,
                "  3D Inverse-Folding Weights (MPNN): NOT FOUND (probed: {})",
                probed_dirs.join(", ")
            );
        }
        MpnnInspectStatus::NotApplicableNo3d => {
            let _ = writeln!(
                out,
                "  3D Inverse-Folding Weights (MPNN): not_applicable_no_3d"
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

fn inspect_standalone_p3d(
    args: &InspectArgs,
    explicit_mpnn_dir: Option<&std::path::Path>,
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
    let p1d_view = p3d.companion_p1d().index_view();
    let (biophys_fp_hex, biophys_fp_status) =
        format_biophys_algo_fingerprint(p1d_view.soa_biophys().as_ref());
    let base_dir = args
        .vault
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mpnn_inspect =
        probe_mpnn_inspect_status(base_dir, explicit_mpnn_dir, Mpnn3dSourcePresence::Present);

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
            "sources": sources_json,
            "licenses": licenses_json,
            "structure_sources": p3d.source_breakdown(),
            "sections": sections_json,
            "provenance": prov,
            "mpnn": mpnn_inspect,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }

    println!(
        "3D Structure Vault (.p3d): {}\n  Version:              {}\n  Chains:               {}\n  Conformations:        {}\n  Total Residues:       {}\n  Packed 5-bit Seq:     {}\n  BiophysAlgo:          {} ({})\n  Release Dates:        {}",
        args.vault.display(),
        header.version,
        header.num_chains,
        header.num_conformations,
        total_residues,
        has_packed_residues,
        biophys_fp_hex.as_deref().unwrap_or("none"),
        biophys_fp_status,
        format_p3d_release_dates_text(release_dates),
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
    print!("{}", format_mpnn_inspect_status_text(&mpnn_inspect));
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
    explicit_mpnn_dir: Option<&std::path::Path>,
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
    let mpnn_inspect = probe_mpnn_inspect_status(
        base_dir,
        explicit_mpnn_dir,
        Mpnn3dSourcePresence::from_bool(service.structure_vault().is_some()),
    );
    if args.json {
        let mut val = serde_json::to_value(&overview)?;
        val["biophys_algo_fingerprint"] = serde_json::to_value(&biophys_fp_hex)?;
        val["biophys_algo_fingerprint_status"] = serde_json::Value::from(biophys_fp_status);
        val["resource_config"] = serde_json::to_value(res_cfg)?;
        val["superblock_fences"] = serde_json::json!({
            "superblock_count": sb_count,
            "bucket_count": bucket_count,
        });
        val["mpnn"] = serde_json::to_value(&mpnn_inspect)?;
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
    print!("{}", format_mpnn_inspect_status_text(&mpnn_inspect));
    Ok(())
}

pub(crate) fn cmd_inspect(
    args: &InspectArgs,
    explicit_p3d: Option<&std::path::Path>,
    explicit_mpnn_dir: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
    {
        return inspect_standalone_p3d(args, explicit_mpnn_dir);
    }
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pvtax"))
    {
        return inspect_standalone_pvtax(args);
    }
    let service = open_vault_service(&args.vault, explicit_p3d)?;

    match args.resolve_scope()? {
        InspectScope::SingleCluster(sel) => {
            let dto = service.inspect_cluster(sel, 8)?;
            let mut val = serde_json::to_value(&dto)?;
            let cid = ClusterId::new(dto.cluster_id)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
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
        InspectScope::VaultOverview => inspect_vault_overview(args, &service, explicit_mpnn_dir)?,
    }
    Ok(())
}
