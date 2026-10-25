//! Search, 3D Geometry, `ColabFold`, and MCP Server Subcommand Handlers (`crates/cli/src/commands_search.rs`).

use crate::commands::{open_companion_p3d, open_vault_service, open_vault_services};
use crate::{
    CliColabFoldMode, CliOutputFormat, CliSearchMode, ColabfoldArgs, Measure3dArgs, SearchArgs,
    ServeMcpArgs,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::TaxId;
use pvault_mcp::McpServer;
use pvault_query::colabfold::{ColabFoldEnvMode, ColabFoldSearchMode, parse_colabfold_fasta};
use pvault_query::reader::{HomologSearchParams, MsaSubsamplingMode, PrositeScanMode};
use pvault_query::service::{
    FederatedDedupMode, Geometry3dQuery, MetadataFilterSpec, VaultService,
    federated_search_3di_by_query_str, federated_search_homologs, federated_search_prosite,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use std::io::Write;
use std::sync::Arc;

#[expect(
    clippy::too_many_lines,
    reason = "CLI search dispatcher supporting PROSITE motifs, homolog alignments, and JSON/TSV/M8/FASTA/A3M output formats"
)]
pub(crate) fn cmd_search(
    args: &SearchArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let mut out = std::io::stdout().lock();
    let want_json = args.json || matches!(args.format, Some(CliOutputFormat::Json));
    let is_standalone_p3d = args.vault.len() == 1
        && args.vault[0]
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"));

    let resolved_mode = args.target.resolve(args.min_id)?;
    if let CliSearchMode::Structural3Di {
        query,
        min_pct_id_3di,
    } = resolved_mode
    {
        let hits = if is_standalone_p3d {
            let p3d = pvault_storage::p3d::StructureVaultReader::open_path(&args.vault[0])?;
            let trimmed = query.trim();
            if let Some(sel) = pvault_storage::p3d::P3dChainSelector::parse(trimmed)
                && p3d.resolve_and_load_chain_by_p3d_selector(sel).is_ok()
            {
                p3d.search_3di_homologs(
                    pvault_storage::p3d::P3dStructuralQueryInput::ByChainSelector(sel),
                    min_pct_id_3di.get(),
                    args.limit,
                )?
            } else {
                let residues: Vec<pvault_core::types::Residue> = trimmed
                    .bytes()
                    .filter_map(pvault_core::types::Residue::from_ascii)
                    .collect();
                if residues.is_empty() {
                    anyhow::bail!(
                        "Query '{trimmed}' did not match any .p3d chain or valid sequence"
                    );
                }
                p3d.search_3di_homologs(
                    pvault_storage::p3d::P3dStructuralQueryInput::BySequenceOnly {
                        residues: &residues,
                    },
                    min_pct_id_3di.get(),
                    args.limit,
                )?
            }
        } else {
            let services = open_vault_services(&args.vault, explicit_p3d)?;
            if services.len() == 1 {
                services[0]
                    .1
                    .search_3di_by_query_str(query, min_pct_id_3di.get(), args.limit)?
            } else {
                let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
                    .iter()
                    .map(|(n, s)| (n.as_str(), s.clone()))
                    .collect();
                federated_search_3di_by_query_str(&refs, query, min_pct_id_3di.get(), args.limit)?
            }
        };

        if want_json {
            let _ = writeln!(out, "{}", serde_json::to_string_pretty(&hits)?);
            return Ok(());
        }
        if matches!(args.format, Some(CliOutputFormat::Tsv)) {
            for h in &hits {
                writeln!(
                    out,
                    "{}\t{}\t{:.3}\t{}\t{}\t{:.1}\t{:.2e}\t{}\t{}",
                    h.chain_id,
                    h.accession,
                    h.tm_score,
                    h.pct_id_3di,
                    h.pct_id_1d,
                    h.bit_score,
                    h.e_value,
                    h.fold_similarity_class,
                    h.cigar
                )?;
            }
            return Ok(());
        }
        writeln!(out, "Found {} 3Di structural homologs", hits.len())?;
        for h in &hits {
            let rmsd_str = h
                .superposed_rmsd_angstroms
                .map_or_else(|| "-".to_owned(), |r| format!("{r:.2}A"));
            let lddt_str = h.lddt.map_or_else(|| "-".to_owned(), |l| format!("{l:.3}"));
            writeln!(
                out,
                "  chain_id={} acc={} tm={:.3} ({}) rmsd={rmsd_str} lddt={lddt_str} 3di_id={}% 1d_id={}% score={} bits={:.1} eval={:.2e} span=Q:{}-{}..T:{}-{}/{} desc=\"{}\"",
                h.chain_id,
                h.accession,
                h.tm_score,
                h.fold_similarity_class,
                h.pct_id_3di,
                h.pct_id_1d,
                h.alignment_score,
                h.bit_score,
                h.e_value,
                h.query_start,
                h.query_end,
                h.target_start,
                h.target_end,
                h.span_len,
                h.description
            )?;
        }
        return Ok(());
    }

    let services = open_vault_services(&args.vault, explicit_p3d)?;

    let tax_id = args
        .tax_id
        .map(|raw| TaxId::new(raw).ok_or_else(|| anyhow::anyhow!("Invalid --tax-id {raw}")))
        .transpose()?;
    let exclude_tax_ids: Vec<TaxId> = args
        .exclude_tax_id
        .iter()
        .copied()
        .filter_map(TaxId::new)
        .collect();
    let filter = MetadataFilterSpec {
        tax_id,
        exclude_tax_ids: &exclude_tax_ids,
        species_mnemonic: args.species.as_deref(),
        family_name: args.family.as_deref(),
        ..Default::default()
    };

    match resolved_mode {
        CliSearchMode::Structural3Di { .. } => unreachable!(),
        CliSearchMode::PrositeMotif(pattern) => {
            let scan_mode = if args.deep_members {
                PrositeScanMode::DeepClusterMembers
            } else {
                PrositeScanMode::CentroidFast
            };
            let dto = if services.len() == 1 {
                services[0]
                    .1
                    .search_prosite_with_mode(pattern, &filter, args.limit, scan_mode)?
                    .dto
            } else {
                let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
                    .iter()
                    .map(|(n, s)| (n.as_str(), s.clone()))
                    .collect();
                federated_search_prosite(
                    &refs,
                    pattern,
                    &filter,
                    args.limit,
                    scan_mode,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?
            };
            if want_json {
                let _ = writeln!(out, "{}", serde_json::to_string_pretty(&dto)?);
                return Ok(());
            }
            if matches!(args.format, Some(CliOutputFormat::Tsv)) {
                for hit in &dto.sample_hits {
                    writeln!(
                        out,
                        "{}\t{}\t{}\t{}\t{}",
                        hit.seq_id,
                        hit.cluster_id.unwrap_or(0),
                        hit.accession,
                        hit.seq_len,
                        hit.description
                    )?;
                }
                return Ok(());
            }
            if let Err(e) = writeln!(
                out,
                "Found {} matching member sequences",
                dto.matched_seq_count
            ) && e.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
            for hit in &dto.sample_hits {
                let tax_str = hit.taxon_label.as_deref().unwrap_or("-");
                let cid_str = hit
                    .cluster_id
                    .map_or_else(|| "-".to_owned(), |c| c.to_string());
                if let Err(e) = writeln!(
                    out,
                    "  seq_id={} cluster_id={cid_str} accession={} len={} tax={tax_str} desc=\"{}\"",
                    hit.seq_id, hit.accession, hit.seq_len, hit.description
                ) {
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        break;
                    }
                    return Err(e.into());
                }
            }
        }
        CliSearchMode::HomologQuery {
            query_seq,
            min_pct_id,
        } => {
            let search_params = HomologSearchParams {
                min_pct_id: min_pct_id.get(),
                min_cov: args.min_cov.min(100),
                max_e_value: args.max_eval.and_then(EValueThreshold::new),
                comp_bias: if args.no_comp_bias {
                    CompositionBiasMode::Disabled
                } else {
                    CompositionBiasMode::LocalSlidingWindow20
                },
                scoring_mode: if args.entropy_weighted {
                    ScoringMode::EntropyWeightedCore
                } else {
                    ScoringMode::StandardBlosum62
                },
                pass_mode: if args.two_pass {
                    HomologSearchPassMode::TwoPassForced
                } else {
                    HomologSearchPassMode::SinglePassFast
                },
                candidate_seqs: None,
            };
            let dto = if services.len() == 1 {
                services[0]
                    .1
                    .search_homologs_with_params(query_seq, &search_params, &filter, args.limit)?
                    .dto
            } else {
                let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
                    .iter()
                    .map(|(n, s)| (n.as_str(), s.clone()))
                    .collect();
                federated_search_homologs(
                    &refs,
                    query_seq,
                    &search_params,
                    &filter,
                    args.limit,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?
            };
            if want_json {
                let _ = writeln!(out, "{}", serde_json::to_string_pretty(&dto)?);
                return Ok(());
            }
            if matches!(args.format, Some(CliOutputFormat::BlastM8)) {
                for c in &dto.clusters {
                    let aln_len = c
                        .query_end
                        .saturating_sub(c.query_start)
                        .max(c.centroid_end.saturating_sub(c.centroid_start));
                    let mismatches = u32::from(aln_len) * u32::from(100 - c.pct_id_to_query) / 100;
                    writeln!(
                        out,
                        "query\t{}\t{:.1}\t{}\t{}\t0\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}",
                        c.centroid_accession,
                        f32::from(c.pct_id_to_query),
                        aln_len,
                        mismatches,
                        c.query_start + 1,
                        c.query_end,
                        c.centroid_start + 1,
                        c.centroid_end,
                        c.e_value,
                        c.bit_score
                    )?;
                }
                return Ok(());
            }
            if matches!(args.format, Some(CliOutputFormat::Tsv)) {
                for c in &dto.clusters {
                    writeln!(
                        out,
                        "{}\t{}\t{}\t{:.1}\t{:.2e}\t{}\t{}\t{}",
                        c.cluster_id,
                        c.centroid_accession,
                        c.pct_id_to_query,
                        c.bit_score,
                        c.e_value,
                        c.cov_query,
                        c.member_count,
                        c.cigar
                    )?;
                }
                return Ok(());
            }
            if let Err(e) = writeln!(
                out,
                "Found {} homologous clusters ({} total member sequences)",
                dto.matched_cluster_count, dto.total_homolog_seqs
            ) && e.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
            for c in &dto.clusters {
                let tax_str = c.centroid_taxon_label.as_deref().unwrap_or("-");
                let fam_str = c.family_name.as_deref().unwrap_or("-");
                if let Err(e) = writeln!(
                    out,
                    "  cluster_id={} family={fam_str} centroid={} score={} bits={:.1} eval={:.2e} pct_id={}% core_id={}% cov={}% span=Q:{}-{}..C:{}-{}/{} members={} tax={tax_str} desc=\"{}\"",
                    c.cluster_id,
                    c.centroid_accession,
                    c.alignment_score,
                    c.bit_score,
                    c.e_value,
                    c.pct_id_to_query,
                    c.core_pct_id,
                    c.cov_query,
                    c.query_start,
                    c.query_end,
                    c.centroid_start,
                    c.centroid_end,
                    c.centroid_len,
                    c.member_count,
                    c.centroid_description
                ) {
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        break;
                    }
                    return Err(e.into());
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn cmd_measure_3d(
    args: &Measure3dArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs(&args.pairs)?;
    let is_standalone_p3d = args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"));

    let target = args.target.to_measure_3d_target()?;
    let report = if is_standalone_p3d {
        let p3d = pvault_storage::p3d::StructureVaultReader::open_path(&args.vault)?;
        let selector = match target {
            pvault_query::service::Measure3dTarget::BySeqId(sid) => {
                let cid = pvault_core::types::P3dChainId::new(sid.get())
                    .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", sid.get()))?;
                pvault_storage::p3d::P3dChainSelector::ByChainId(cid)
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                pvault_storage::p3d::P3dChainSelector::ByAccession(acc.as_str())
            }
        };
        p3d.measure_chain_geometry_by_selector(selector, &pairs, args.hinge_rad)?
    } else {
        let service = open_vault_service(&args.vault, explicit_p3d)?;
        match target {
            pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                let query = Geometry3dQuery::new(seq_id, pairs, args.hinge_rad);
                service.measure_3d_geometry(&query)?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                service.measure_3d_by_accession(acc, pairs, args.hinge_rad)?
            }
        }
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!(
        "3D Geometry Report: seq_id={} ({}) len={} anchor_stride={} 3Di_prefix={}",
        report.seq_id,
        report.accession,
        report.seq_len,
        report.anchor_stride,
        report.state3di_prefix_32
    );
    if let Some(ref cmp) = report.conformation_comparison {
        println!(
            "  Conformational Hinge (State 0 vs 1): active_hinge_residues={} backbone_rmsd={:.3} A superposed_rmsd={:.3} A tm_score={:.3} ({:?}) lddt={:.3}",
            cmp.active_hinge_residues,
            cmp.backbone_rmsd_angstroms,
            cmp.superposed_rmsd_angstroms,
            cmp.tm_score,
            cmp.fold_similarity_class,
            cmp.global_lddt
        );
    }
    for p in &report.pair_distances {
        println!(
            "  Pair ({}, {}): Ca-Ca={:.3} A, Cb-Cb={:.3} A, contact_8A={} [anchors={:?}]",
            p.r1, p.r2, p.ca_ca_angstroms, p.cb_cb_angstroms, p.contact_8a, p.anchor_blocks_decoded
        );
    }
    Ok(())
}

pub(crate) fn cmd_colabfold(
    args: &ColabfoldArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    if args.vault.is_empty() {
        anyhow::bail!("At least one --vault path is required");
    }
    let mut service = open_vault_service(&args.vault[0], explicit_p3d)?;
    for env_path in &args.vault[1..] {
        let env_storage = LocalMmapStorage::open(env_path)?;
        let env_reader = Arc::new(VaultReader::open(env_storage)?);
        service = service.with_env_vault(env_reader);
    }
    if let Some(ref env_path) = args.env_vault {
        let env_storage = LocalMmapStorage::open(env_path)?;
        let env_reader = Arc::new(VaultReader::open(env_storage)?);
        service = service.with_env_vault(env_reader);
    }

    let fasta_q = if std::path::Path::new(&args.fasta).exists() {
        std::fs::read_to_string(&args.fasta)?
    } else {
        args.fasta.clone()
    };
    let chains = parse_colabfold_fasta(&fasta_q)?;
    let wire_mode = match args.mode {
        CliColabFoldMode::All => "all",
        CliColabFoldMode::Unpaired => "unpaired",
        CliColabFoldMode::Paired => "paired",
    };
    let cf_mode = ColabFoldSearchMode::from_wire_mode(wire_mode, chains.len());
    let env_mode = ColabFoldEnvMode::from_wire_mode(wire_mode, !service.env_vaults().is_empty());
    let pass_mode = if args.two_pass {
        HomologSearchPassMode::TwoPassForced
    } else {
        HomologSearchPassMode::TwoPassAdaptive
    };
    let subsampling = args
        .subsample
        .as_deref()
        .map_or(Ok(MsaSubsamplingMode::TopIdentity), |s| {
            MsaSubsamplingMode::parse_spec(s, 128)
        })?;
    let bundle = service.synthesize_colabfold_with_options(
        &fasta_q,
        cf_mode,
        env_mode,
        args.max_seqs,
        args.pairing.into(),
        subsampling,
        pass_mode,
    )?;

    if args
        .output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("a3m"))
    {
        std::fs::write(&args.output, &bundle.uniref_a3m)?;
        println!(
            "Wrote ColabFold A3M ({} chains, {} bytes) to {}",
            bundle.num_chains,
            bundle.uniref_a3m.len(),
            args.output.display()
        );
    } else {
        std::fs::write(&args.output, &bundle.tarball_gz)?;
        println!(
            "Wrote ColabFold .tar.gz bundle ({} chains, {} bytes) to {}",
            bundle.num_chains,
            bundle.tarball_gz.len(),
            args.output.display()
        );
    }
    Ok(())
}

pub(crate) fn cmd_serve_mcp(
    args: &ServeMcpArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let storage = LocalMmapStorage::open(&args.vault)?;
    let reader = VaultReader::open(storage)?;
    let mut server = McpServer::new(reader);
    if let Some(p3d) = open_companion_p3d(&args.vault, explicit_p3d)? {
        server = server.with_structure_vault(p3d);
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}
