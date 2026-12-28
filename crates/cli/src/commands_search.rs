//! Search, 3D Geometry, `ColabFold`, and MCP Server Subcommand Handlers (`crates/cli/src/commands_search.rs`).

use crate::CliModelOverrides;
use crate::commands::{open_vault_group, open_vault_service, open_vault_service_with_models};
use crate::{
    CliColabFoldMode, CliOutputFormat, CliSearchMode, ColabfoldArgs, Measure3dArgs, SearchArgs,
    ServeMcpArgs,
};
use pvault_core::search::{CompositionBiasMode, EValueThreshold};
use pvault_core::types::Percentage;
use pvault_mcp::McpServer;
use pvault_query::colabfold::{ColabFoldEnvMode, ColabFoldSearchMode, parse_colabfold_fasta};
use pvault_query::reader::{
    HomologSearchParams, MsaSubsamplingMode, Structural3DiSearchParams,
    Structural3DiSignificanceGate,
};
use pvault_query::service::{
    ColabFoldSynthesisOptions, FederatedDedupMode, Geometry3dQuery, MetadataFilterSpec, VaultGroup,
    VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use std::io::Write;
use std::sync::Arc;

impl SearchArgs {
    fn wants_json(&self) -> bool {
        self.json || matches!(self.format, Some(CliOutputFormat::Json))
    }
}

fn write_3di_search_results(
    args: &SearchArgs,
    outcome: &pvault_query::service::Structural3DiSearchOutcome,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    if args.wants_json() {
        let mut envelope = serde_json::json!({
            "effective_mode": outcome.effective_mode,
            "hits": &outcome.hits,
        });
        if let Some(ref reason) = outcome.fallback_reason {
            envelope["fallback_reason"] = serde_json::json!(reason);
        }
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(&envelope)?);
        return Ok(());
    }
    if let Some(ref reason) = outcome.fallback_reason {
        eprintln!("Note: [sequence_1d_fallback] {reason}");
    }
    let hits = &outcome.hits;
    if matches!(args.format, Some(CliOutputFormat::Tsv)) {
        for h in hits {
            let tm_str = h
                .tm_score
                .map_or_else(|| "-".to_owned(), |tm| format!("{tm:.3}"));
            let tm_q_str = h
                .tm_score_query
                .map_or_else(|| "-".to_owned(), |tm| format!("{tm:.3}"));
            let fold_str = h
                .fold_similarity_class
                .map_or("-", pvault_3d::FoldSimilarityClass::as_str);
            writeln!(
                out,
                "{}\t{}\t{tm_str}\t{tm_q_str}\t{}\t{}\t{:.1}\t{:.2e}\t{fold_str}\t{}",
                h.chain_id, h.accession, h.pct_id_3di, h.pct_id_1d, h.bit_score, h.e_value, h.cigar
            )?;
        }
        return Ok(());
    }
    writeln!(out, "Found {} 3Di structural homologs", hits.len())?;
    for h in hits {
        let tm_str = h
            .tm_score
            .map_or_else(|| "-".to_owned(), |tm| format!("{tm:.3}"));
        let tm_q_str = h
            .tm_score_query
            .map_or_else(|| "-".to_owned(), |tm| format!("{tm:.3}"));
        let fold_str = h
            .fold_similarity_class
            .map_or("unverified", pvault_3d::FoldSimilarityClass::as_str);
        let pfold_str = h
            .fold_probability
            .map_or_else(|| "-".to_owned(), |p| format!("{p:.3}"));
        let rmsd_str = h
            .superposed_rmsd_angstroms
            .map_or_else(|| "-".to_owned(), |r| format!("{r:.2}A"));
        let lddt_str = h.lddt.map_or_else(|| "-".to_owned(), |l| format!("{l:.3}"));
        let quality_str = if let Some(p) = h.mean_plddt {
            format!("plddt={p}")
        } else if let Some(b) = h.mean_b_factor {
            format!("b_factor={b:.1}A^2")
        } else {
            "quality=unannotated".to_owned()
        };
        writeln!(
            out,
            "  chain_id={} acc={} tm={tm_str} tm_q={tm_q_str} p_fold={pfold_str} ({fold_str}) rmsd={rmsd_str} lddt={lddt_str} {quality_str} 3di_id={}% 1d_id={}% score={} bits={:.1} eval={:.2e} span=Q:{}-{}..T:{}-{}/{} desc=\"{}\"",
            h.chain_id,
            h.accession,
            h.pct_id_3di,
            h.pct_id_1d,
            h.alignment_score,
            h.bit_score,
            h.e_value,
            h.query_span.start_1based(),
            h.query_span.end_1based(),
            h.target_span.start_1based(),
            h.target_span.end_1based(),
            h.span_len,
            h.description
        )?;
    }
    Ok(())
}

fn run_search_3di(
    args: &SearchArgs,
    group: &VaultGroup<LocalMmapStorage>,
    filter: &MetadataFilterSpec,
    query: &str,
    min_ids: (Percentage, Percentage),
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let params_3di = Structural3DiSearchParams {
        min_pct_id: min_ids.0.get(),
        min_pct_id_3di: min_ids.1.get(),
        min_cov: args.min_cov,
        significance_gate: Structural3DiSignificanceGate::from_user_max_e_value(args.max_eval),
        dedup_by_protein: args.dedup_by_protein,
        limit: args.limit,
    };
    params_3di.validate()?;
    let trimmed = query.trim();
    let (loaded_text, loaded_chain) =
        if pvault_query::service::looks_like_local_structure_path(trimmed) {
            let loaded = pvault_query::service::read_local_structure_file_bounded(trimmed)?;
            (Some(loaded.text), loaded.chain_suffix)
        } else {
            (None, None)
        };
    let effective_query = loaded_text.as_deref().unwrap_or(trimmed);
    let query_chain = pvault_query::service::merge_chain_selectors(
        args.chain.as_deref(),
        loaded_chain.as_deref(),
    )?;
    let outcome = group.search_3di_outcome_with_options(
        effective_query,
        &params_3di,
        filter,
        pvault_query::service::Structural3DiQueryOptions {
            query_chain,
            staged_resolver: None,
        },
    )?;

    write_3di_search_results(args, &outcome, out)
}

fn format_homolog_member_tags(c: &pvault_query::service::HomologClusterHitDto) -> String {
    use std::fmt::Write as _;

    let mut tags = String::new();
    if c.exact_member_match {
        let acc = c.exact_member_accession.as_deref().unwrap_or("true");
        let _ = write!(tags, " exact_member={acc}");
    }
    if let (Some(acc), Some(pct)) = (c.best_member_accession.as_deref(), c.best_member_pct_id)
        && !(c.exact_member_match && c.exact_member_accession.as_deref() == Some(acc))
    {
        let _ = write!(tags, " best_member={acc}({pct}%)");
    }
    tags
}

fn write_homolog_search_results(
    args: &SearchArgs,
    dto: &pvault_query::service::HomologSearchDto,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    if args.wants_json() {
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(dto)?);
        return Ok(());
    }
    if matches!(args.format, Some(CliOutputFormat::BlastM8)) {
        for c in &dto.clusters {
            let (aln_len, pident, mismatches, gap_opens) = if c.aln_len > 0 {
                let pct = (f64::from(c.matches_1d) * 100.0) / f64::from(c.aln_len);
                (c.aln_len, pct, u32::from(c.mismatches_1d), c.gap_opens)
            } else {
                let q_span = c.query_span.len_u16();
                let c_span = c.centroid_span.len_u16();
                let len = u32::from(q_span.max(c_span));
                let pct_aligned = c.pct_id_aligned.min(100);
                let mm = len * u32::from(100 - pct_aligned) / 100;
                (len, f64::from(pct_aligned), mm, 0)
            };
            writeln!(
                out,
                "query\t{}\t{pident:.1}\t{aln_len}\t{mismatches}\t{gap_opens}\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}",
                c.centroid_accession,
                c.query_span.start_1based(),
                c.query_span.end_1based(),
                c.centroid_span.start_1based(),
                c.centroid_span.end_1based(),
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
        let member_tags = format_homolog_member_tags(c);
        if let Err(e) = writeln!(
            out,
            "  cluster_id={} family={fam_str} centroid={}{member_tags} score={} bits={:.1} eval={:.2e} pct_id={}% core_id={}% cov={}% span=Q:{}-{}..C:{}-{}/{} members={} tax={tax_str} desc=\"{}\"",
            c.cluster_id,
            c.centroid_accession,
            c.alignment_score,
            c.bit_score,
            c.e_value,
            c.pct_id_to_query,
            c.core_pct_id,
            c.cov_query,
            c.query_span.start_1based(),
            c.query_span.end_1based(),
            c.centroid_span.start_1based(),
            c.centroid_span.end_1based(),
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
    Ok(())
}

fn run_search_sequence(
    args: &SearchArgs,
    group: &VaultGroup<LocalMmapStorage>,
    filter: &MetadataFilterSpec,
    query_seq: &str,
    min_pct_id: Percentage,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let search_params = HomologSearchParams::msa_parity_default()
        .with_min_pct_id(min_pct_id.get())
        .with_min_cov(args.min_cov.min(100))
        .with_max_e_value(args.max_eval.and_then(EValueThreshold::new))
        .with_comp_bias(if args.scoring.no_comp_bias {
            CompositionBiasMode::Disabled
        } else {
            CompositionBiasMode::LocalSlidingWindow20
        })
        .with_pass_mode(args.scoring.resolve_pass_mode());
    let dto = group.search_homologs(
        query_seq,
        &search_params,
        filter,
        args.limit,
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    write_homolog_search_results(args, &dto, out)
}

pub(crate) fn cmd_search(
    args: &SearchArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let mut out = std::io::stdout().lock();

    let resolved_mode = args.target.resolve(args.min_id, args.min_pct_id_3di)?;
    let group = open_vault_group(&args.vault, explicit_p3d)?;
    let filter = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;

    match resolved_mode {
        CliSearchMode::Structural3Di {
            query,
            min_pct_id,
            min_pct_id_3di,
        } => run_search_3di(
            args,
            &group,
            &filter,
            query,
            (min_pct_id, min_pct_id_3di),
            &mut out,
        ),
        CliSearchMode::HomologQuery {
            query_seq,
            min_pct_id,
        } => run_search_sequence(args, &group, &filter, query_seq, min_pct_id, &mut out),
    }
}

pub(crate) fn cmd_measure_3d(
    args: &Measure3dArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let raw_constellation = args
        .constellation
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs(&args.pairs)?;
    let parsed_constellation = raw_constellation
        .map(pvault_3d::ConstellationSpec::parse)
        .transpose()?;
    let parsed_partner = pvault_query::service::PartnerGeometrySpec::parse(
        args.partner.as_deref(),
        args.interface_cutoff_a,
    )?;
    let report = if let Some(raw_id) = args.target.seq_id {
        let seq_id = pvault_core::types::SeqId::new(raw_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
        let mut query = Geometry3dQuery::new(seq_id, pairs);
        query.constellation = parsed_constellation;
        query.partner = parsed_partner;
        service.measure_3d_geometry(&query)?
    } else if let Some(ref acc) = args.target.accession
        && !acc.trim().is_empty()
    {
        service.measure_3d_by_accession_with_options(
            acc,
            pairs,
            parsed_constellation,
            parsed_partner,
        )?
    } else {
        anyhow::bail!(
            "Provide --seq-id or --accession (for vault-wide 3D constellation screening use `pvault query \"FROM ... WHERE triad = '...'\"`)"
        )
    };

    if args.json {
        let wire =
            pvault_query::service::Measure3dGeometryReportWireDto::from_geometry_report(&report);
        println!("{}", serde_json::to_string_pretty(&wire)?);
        return Ok(());
    }

    println!(
        "3D Geometry Report: seq_id={} ({}) len={} modeled_len={} frame={} anchor_stride={} 3Di_prefix={}",
        report.seq_id,
        report.accession,
        report.seq_len,
        report.modeled_len,
        report.coordinate_frame.as_str(),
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
    print_measure_3d_pairs_and_interchain(&report);
    if let Some(matched) = report.constellation_matched {
        println!(
            "  Constellation Match: matched={matched} primary_edges={} alternatives={}",
            report.constellation_matches.len(),
            report.constellation_alternatives.len()
        );
    }
    for m in &report.constellation_matches {
        println!(
            "  Constellation {}({})-{}({}) [{}]: {:.3} A",
            m.res_a, m.pos_a_1based, m.res_b, m.pos_b_1based, m.atom_anchor, m.distance_angstroms
        );
    }
    for (alt_idx, alt) in report.constellation_alternatives.iter().enumerate() {
        println!("  Constellation Alternative #{}:", alt_idx + 2);
        for m in alt {
            println!(
                "    {}({})-{}({}) [{}]: {:.3} A",
                m.res_a,
                m.pos_a_1based,
                m.res_b,
                m.pos_b_1based,
                m.atom_anchor,
                m.distance_angstroms
            );
        }
    }
    Ok(())
}

fn print_measure_3d_pairs_and_interchain(report: &pvault_query::service::Geometry3dReportDto) {
    for p in &report.pair_distances {
        let partner_tag = p
            .partner_chain
            .as_deref()
            .map_or_else(String::new, |ch| format!(" [partner={ch}]"));
        let heavy_tag = match (
            p.min_heavy_atom_dist_a,
            p.self_atom.as_deref(),
            p.partner_atom.as_deref(),
        ) {
            (Some(d), Some(sa), Some(pa)) => format!(", min_heavy={d:.3} A ({sa}-{pa})"),
            _ => String::new(),
        };
        let dse_tag = p.disulfide_dse.map_or_else(String::new, |d| {
            format!(
                ", disulfide_dse={:.2} kJ/mol (SG-SG={:.3} A, chi=[{:.1},{:.1},{:.1},{:.1},{:.1}])",
                d.dse_kj_mol, d.sg_sg_dist_a, d.chi1_i, d.chi2_i, d.chi3, d.chi2_j, d.chi1_j
            )
        });
        let site_tag = match (p.r1_site.as_deref(), p.r2_site.as_deref()) {
            (Some(s1), Some(s2)) => format!(" [r1={s1}; r2={s2}]"),
            (Some(s1), None) => format!(" [r1={s1}]"),
            (None, Some(s2)) => format!(" [r2={s2}]"),
            (None, None) => String::new(),
        };
        println!(
            "  Pair ({}{}, {}{}){partner_tag}: Ca-Ca={:.3} A, Cb-Cb={:.3} A, contact_8A={}{heavy_tag}{dse_tag}{site_tag} [anchors={:?}]",
            p.r1_aa,
            p.r1,
            p.r2_aa,
            p.r2,
            p.ca_ca_angstroms,
            p.cb_cb_angstroms,
            p.contact_8a,
            p.anchor_blocks_decoded
        );
    }
    if let Some(ref sc) = report.spatial_conservation
        && sc.buried_free_cysteines_count > 0
    {
        let pos_list: Vec<String> = sc
            .buried_free_cysteine_positions
            .iter()
            .map(ToString::to_string)
            .collect();
        println!(
            "  Buried Free Cysteines: count={} positions=[{}]",
            sc.buried_free_cysteines_count,
            pos_list.join(", ")
        );
    }
    if !report.unresolved_spans.is_empty() {
        let spans_txt: Vec<String> = report
            .unresolved_spans
            .iter()
            .map(|s| {
                format!(
                    "{}..{} ({} aa)",
                    s.start_1based, s.end_1based, s.missing_len
                )
            })
            .collect();
        println!("  Unresolved Spans: {}", spans_txt.join(", "));
    }
    if let Some(ref partner_acc) = report.partner_accession {
        let cutoff_a = report.interface_cutoff_a.unwrap_or(4.5);
        let total = report
            .total_interchain_contacts
            .unwrap_or(report.interchain_contacts.len());
        println!(
            "  Inter-Chain Heavy-Atom Contacts (partner={partner_acc}, cutoff={cutoff_a:.2} A): total={total}"
        );
        for c in &report.interchain_contacts {
            let cb_txt = c
                .cb_dist_a
                .map_or_else(|| "n/a".to_owned(), |d| format!("{d:.3} A"));
            println!(
                "    {}{}:{} <-> {}:{}{}:{} min_heavy={:.3} A (Ca={:.3} A, Cb={cb_txt})",
                c.self_res,
                c.r_self_1based,
                c.self_atom,
                c.partner_chain,
                c.partner_res,
                c.r_partner_1based,
                c.partner_atom,
                c.min_heavy_atom_dist_a,
                c.ca_dist_a
            );
        }
    }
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
    let (cf_mode, env_mode) = match args.mode {
        CliColabFoldMode::All => (
            if chains.len() >= 2 {
                ColabFoldSearchMode::UnpairedAndPaired
            } else {
                ColabFoldSearchMode::UnpairedOnly
            },
            if service.env_vaults().is_empty() {
                ColabFoldEnvMode::PrimaryOnly
            } else {
                ColabFoldEnvMode::IncludeEnvDb
            },
        ),
        CliColabFoldMode::Unpaired => (
            ColabFoldSearchMode::UnpairedOnly,
            ColabFoldEnvMode::PrimaryOnly,
        ),
        CliColabFoldMode::Paired => (
            ColabFoldSearchMode::PairedOnly,
            ColabFoldEnvMode::PrimaryOnly,
        ),
    };
    let pass_mode = args.resolve_pass_mode();
    let subsampling = args
        .subsample
        .as_deref()
        .map_or(Ok(MsaSubsamplingMode::TopIdentity), |s| {
            MsaSubsamplingMode::parse_spec(s, 128)
        })?;
    let bundle = service.synthesize_colabfold_with_options(
        &fasta_q,
        ColabFoldSynthesisOptions {
            mode: cf_mode,
            env_mode,
            template_mode: pvault_query::colabfold::ColabFoldTemplateMode::M8AndCif,
            max_seqs: args.max_seqs,
            pairing_strategy: args.pairing.into(),
            pair_coverage: pvault_query::colabfold::MultimerPairCoverage::default(),
            filter_mode: pvault_query::colabfold::ColabFoldFilterMode::default(),
            subsampling,
            pass_mode,
            template_seed_policy: pvault_query::TemplateSeedPolicy::AllowProjected3DiSeed,
        },
    )?;

    if args
        .output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("a3m"))
    {
        let a3m_slice = if bundle.mode == ColabFoldSearchMode::PairedOnly {
            bundle.pair_a3m.as_deref().unwrap_or(&bundle.uniref_a3m)
        } else {
            &bundle.uniref_a3m
        };
        std::fs::write(&args.output, a3m_slice)?;
        println!(
            "Wrote ColabFold A3M ({} chains, {} bytes) to {}",
            bundle.num_chains,
            a3m_slice.len(),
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
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let default_vault_alias = (!args.vault.exists())
        .then(|| args.vault.file_name().and_then(|s| s.to_str()))
        .flatten()
        .filter(|name| {
            VaultService::<LocalMmapStorage>::parse_pfam_tier_vault_alias(name).is_some()
        })
        .map(str::to_owned)
        .or_else(|| {
            pvault_audit::VaultLabel::from_path(&args.vault)
                .map(pvault_audit::VaultLabel::into_string)
        });
    let vep_policy = pvault_query::service::VepLoadPolicy::from_cli_and_env(args.allow_no_vep);
    let topo_policy = pvault_query::service::TopoLoadPolicy::from_cli_and_env(args.allow_no_topo);
    let service = open_vault_service_with_models(&args.vault, overrides, vep_policy, topo_policy)?;
    let mut server = McpServer::with_shared(Arc::clone(service.reader()))
        .with_domain_vaults(service.domain_vaults().iter().cloned());
    if let Some(ref_vault) = service.reviewed_reference_vault() {
        server = server.with_reviewed_reference_vault(Arc::clone(ref_vault));
    }
    if let Some(alias) = default_vault_alias {
        server = server.with_default_vault_name(alias);
    }
    if let Some(p3d) = service.structure_vault() {
        server = server.with_structure_vault(Arc::clone(p3d));
    }
    server = server
        .with_vep_bundle(service.vep_bundle())
        .with_topo_bundle(service.topo_bundle());
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}

#[cfg(test)]
mod tests {
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use pvault_query::service::read_local_structure_file_bounded;
    use std::io::Write;

    #[test]
    fn test_load_cli_3di_query_plain_and_gzip_pdb() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pdb_text =
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n";

        let plain_path = dir.path().join("query.pdb");
        std::fs::write(&plain_path, pdb_text).expect("write plain");
        let loaded_plain = read_local_structure_file_bounded(plain_path.to_str().expect("utf8"))
            .expect("load plain");
        assert_eq!(loaded_plain.text, pdb_text);
        assert_eq!(loaded_plain.chain_suffix, None);

        let with_chain = format!("{}#B", plain_path.display());
        let loaded_chain =
            read_local_structure_file_bounded(&with_chain).expect("load plain with #B");
        assert_eq!(loaded_chain.text, pdb_text);
        assert_eq!(loaded_chain.chain_suffix.as_deref(), Some("B"));

        let gz_path = dir.path().join("query.pdb.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(pdb_text.as_bytes()).expect("gz write");
        let gz_bytes = enc.finish().expect("gz finish");
        std::fs::write(&gz_path, gz_bytes).expect("write gz");
        let loaded_gz =
            read_local_structure_file_bounded(gz_path.to_str().expect("utf8")).expect("load gz");
        assert_eq!(loaded_gz.text, pdb_text);

        let missing = dir.path().join("1QYS.pdb");
        let err = read_local_structure_file_bounded(missing.to_str().expect("utf8"))
            .expect_err("missing local structure file must fail closed");
        assert!(err.to_string().contains("not found on disk"));
    }

    #[test]
    fn test_write_homolog_search_blast_m8_1based_inclusive_spans() {
        use super::write_homolog_search_results;
        use crate::{CliOutputFormat, CliSearchTarget, SearchArgs, SearchScoringArgs};
        use pvault_query::service::{HomologClusterHitDto, HomologSearchDto};
        use std::num::NonZeroU32;
        use std::path::PathBuf;

        let args = SearchArgs {
            vault: vec![PathBuf::from("dummy.pvault")],
            target: CliSearchTarget {
                seq: Some("ACDEFGHIKLMNPQRSTVWY".to_owned()),
                chain_3d: None,
            },
            min_id: Some(25),
            min_pct_id_3di: 0,
            min_cov: 0,
            max_eval: None,
            scoring: SearchScoringArgs {
                no_comp_bias: false,
                pass_mode: None,
                single_pass: false,
                two_pass: false,
            },
            where_clause: None,
            dedup_by_protein: false,
            chain: None,
            limit: NonZeroU32::new(25).expect("nonzero"),
            format: Some(CliOutputFormat::BlastM8),
            json: false,
        };

        let make_hit = |acc: &str, qs: u16, qe: u16, cs: u16, ce: u16| {
            let len = qe.saturating_sub(qs).saturating_add(1);
            HomologClusterHitDto {
                vault: None,
                cluster_id: 0,
                family_name: None,
                centroid_seq_id: 0,
                centroid_accession: acc.to_owned(),
                centroid_description: String::new(),
                centroid_tax_id: None,
                centroid_taxon_label: None,
                alignment_score: 100,
                bit_score: 48.5,
                e_value: 1.0e-12,
                pct_id_to_query: 100,
                pct_id_aligned: 100,
                core_pct_id: 100,
                cov_query: 100,
                cov_target: 100,
                query_span: pvault_core::types::ConstructSpan1::from_raw_1based(qs, qe)
                    .expect("qs..=qe"),
                centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(cs, ce)
                    .expect("cs..=ce"),
                centroid_len: 20,
                aln_len: u32::from(len),
                matches_1d: len,
                mismatches_1d: 0,
                gap_opens: 0,
                cigar: format!("{len}M"),
                member_count: 10,
                has_3d: false,
                exact_member_match: false,
                exact_member_seq_id: None,
                exact_member_accession: None,
                best_member_seq_id: None,
                best_member_accession: None,
                best_member_pct_id: None,
            }
        };

        let dto = HomologSearchDto {
            query_len: 20,
            min_pct_id: 25,
            matched_cluster_count: 2,
            total_homolog_seqs: 20,
            clusters: vec![
                make_hit("HIT_FULL_20", 1, 20, 1, 20),
                make_hit("HIT_SINGLE_AA", 5, 5, 8, 8),
            ],
        };

        let mut buf = Vec::new();
        write_homolog_search_results(&args, &dto, &mut buf).expect("m8 write");
        let text = String::from_utf8(buf).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);

        let cols0: Vec<&str> = lines[0].split('\t').collect();
        assert_eq!(cols0[1], "HIT_FULL_20");
        assert_eq!(
            cols0[3], "20",
            "1..=20 inclusive span must report aln_len=20"
        );
        assert_eq!(cols0[6], "1", "qstart must remain 1 (no +1 double-shift)");
        assert_eq!(cols0[7], "20");
        assert_eq!(cols0[8], "1", "sstart must remain 1 (no +1 double-shift)");
        assert_eq!(cols0[9], "20");

        let cols1: Vec<&str> = lines[1].split('\t').collect();
        assert_eq!(cols1[1], "HIT_SINGLE_AA");
        assert_eq!(cols1[3], "1", "5..=5 1-aa span must report aln_len=1");
        assert_eq!(cols1[6], "5");
        assert_eq!(cols1[7], "5");
        assert_eq!(cols1[8], "8");
        assert_eq!(cols1[9], "8");
    }

    #[test]
    fn test_write_homolog_search_blast_m8_fallback_pct_id_aligned() {
        use super::write_homolog_search_results;
        use crate::{CliOutputFormat, CliSearchTarget, SearchArgs, SearchScoringArgs};
        use pvault_query::service::{HomologClusterHitDto, HomologSearchDto};
        use std::num::NonZeroU32;
        use std::path::PathBuf;

        let args = SearchArgs {
            vault: vec![PathBuf::from("dummy.pvault")],
            target: CliSearchTarget {
                seq: Some("ACDEFGHIKLMNPQRSTVWY".to_owned()),
                chain_3d: None,
            },
            min_id: None,
            min_pct_id_3di: 0,
            min_cov: 0,
            max_eval: None,
            scoring: SearchScoringArgs {
                no_comp_bias: false,
                pass_mode: None,
                single_pass: false,
                two_pass: false,
            },
            where_clause: None,
            dedup_by_protein: false,
            chain: None,
            limit: NonZeroU32::new(25).expect("nonzero"),
            format: Some(CliOutputFormat::BlastM8),
            json: false,
        };
        let fallback_hit = HomologClusterHitDto {
            vault: None,
            cluster_id: 0,
            family_name: None,
            centroid_seq_id: 0,
            centroid_accession: "HIT_FALLBACK_ALIGNED".to_owned(),
            centroid_description: String::new(),
            centroid_tax_id: None,
            centroid_taxon_label: None,
            alignment_score: 100,
            bit_score: 48.5,
            e_value: 1.0e-12,
            pct_id_to_query: 42,
            pct_id_aligned: 85,
            core_pct_id: 85,
            cov_query: 50,
            cov_target: 100,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 20).expect("1..=20"),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 20)
                .expect("1..=20"),
            centroid_len: 20,
            aln_len: 0,
            matches_1d: 0,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: String::new(),
            member_count: 10,
            has_3d: false,
            exact_member_match: false,
            exact_member_seq_id: None,
            exact_member_accession: None,
            best_member_seq_id: None,
            best_member_accession: None,
            best_member_pct_id: None,
        };
        let fallback_dto = HomologSearchDto {
            query_len: 40,
            min_pct_id: 20,
            matched_cluster_count: 1,
            total_homolog_seqs: 10,
            clusters: vec![fallback_hit],
        };
        let mut fb_buf = Vec::new();
        write_homolog_search_results(&args, &fallback_dto, &mut fb_buf).expect("fallback m8");
        let fb_text = String::from_utf8(fb_buf).expect("utf8");
        let fb_cols: Vec<&str> = fb_text.trim().split('\t').collect();
        assert_eq!(
            fb_cols[2], "85.0",
            "BlastM8 fallback pident must use pct_id_aligned (85.0), got {}",
            fb_cols[2]
        );
        assert_eq!(fb_cols[4], "3");
    }

    #[test]
    fn test_e59_cli_search_scoring_args_default_two_pass_and_overrides() {
        use crate::{CliPassMode, SearchScoringArgs};
        use pvault_core::search::HomologSearchPassMode;

        let default_scoring = SearchScoringArgs {
            no_comp_bias: false,
            pass_mode: None,
            single_pass: false,
            two_pass: false,
        };
        assert_eq!(
            default_scoring.resolve_pass_mode(),
            HomologSearchPassMode::TwoPassForced
        );

        let single_flag = SearchScoringArgs {
            single_pass: true,
            ..default_scoring
        };
        assert_eq!(
            single_flag.resolve_pass_mode(),
            HomologSearchPassMode::SinglePassFast
        );

        let adaptive_flag = SearchScoringArgs {
            pass_mode: Some(CliPassMode::Adaptive),
            ..default_scoring
        };
        assert_eq!(
            adaptive_flag.resolve_pass_mode(),
            HomologSearchPassMode::TwoPassAdaptive
        );
    }
}
