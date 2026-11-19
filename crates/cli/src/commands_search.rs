//! Search, 3D Geometry, `ColabFold`, and MCP Server Subcommand Handlers (`crates/cli/src/commands_search.rs`).

use crate::commands::{open_vault_group, open_vault_service};
use crate::{
    CliColabFoldMode, CliOutputFormat, CliSearchMode, ColabfoldArgs, Measure3dArgs, SearchArgs,
    ServeMcpArgs,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::Percentage;
use pvault_mcp::McpServer;
use pvault_query::colabfold::{ColabFoldEnvMode, ColabFoldSearchMode, parse_colabfold_fasta};
use pvault_query::reader::{
    HomologSearchParams, MsaSubsamplingMode, PrositeScanMode, Structural3DiSearchParams,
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
    hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
    out: &mut impl Write,
) -> anyhow::Result<()> {
    if args.wants_json() {
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(hits)?);
        return Ok(());
    }
    if matches!(args.format, Some(CliOutputFormat::Tsv)) {
        for h in hits {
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
    for h in hits {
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
            "  chain_id={} acc={} tm={:.3} ({}) rmsd={rmsd_str} lddt={lddt_str} {quality_str} 3di_id={}% 1d_id={}% score={} bits={:.1} eval={:.2e} span=Q:{}-{}..T:{}-{}/{} desc=\"{}\"",
            h.chain_id,
            h.accession,
            h.tm_score,
            h.fold_similarity_class,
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

fn load_cli_3di_query_or_inline(raw_query: &str) -> anyhow::Result<std::borrow::Cow<'_, str>> {
    use std::io::{BufRead, BufReader, Read};
    let trimmed = raw_query.trim();
    if trimmed.is_empty() || trimmed.contains('\n') {
        return Ok(std::borrow::Cow::Borrowed(raw_query));
    }
    let path = std::path::Path::new(trimmed);
    if !path.is_file() {
        return Ok(std::borrow::Cow::Borrowed(raw_query));
    }
    let max_bytes = pvault_3d::pdb_ingest::MAX_INLINE_STRUCTURE_BYTES;
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let header_peek = reader.fill_buf()?;
    let is_gz = header_peek.len() >= 2 && header_peek[0] == 0x1f && header_peek[1] == 0x8b
        || path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    let mut buf = Vec::new();
    let cap = (max_bytes as u64).saturating_add(1);
    if is_gz {
        flate2::read::MultiGzDecoder::new(reader)
            .take(cap)
            .read_to_end(&mut buf)?;
    } else {
        reader.take(cap).read_to_end(&mut buf)?;
    }
    if buf.len() > max_bytes {
        anyhow::bail!(
            "Local structure file '{}' exceeds MAX_INLINE_STRUCTURE_BYTES ({max_bytes} B)",
            path.display()
        );
    }
    let text = String::from_utf8(buf).map_err(|_| {
        anyhow::anyhow!(
            "Local structure file '{}' is not valid UTF-8 (.pdb or .cif text expected)",
            path.display()
        )
    })?;
    Ok(std::borrow::Cow::Owned(text))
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
        max_e_value: args.max_eval,
        min_plddt: args.min_plddt,
        max_b_factor: args.max_b_factor,
        dedup_by_protein: args.dedup_by_protein,
        limit: args.limit,
    };
    params_3di.validate()?;
    let resolved_query = load_cli_3di_query_or_inline(query)?;
    let hits = group.search_3di_with_params(&resolved_query, &params_3di, filter)?;

    write_3di_search_results(args, &hits, out)
}

fn run_search_motif(
    args: &SearchArgs,
    group: &VaultGroup<LocalMmapStorage>,
    filter: &MetadataFilterSpec,
    pattern: &str,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let scan_mode = if args.deep_members {
        PrositeScanMode::DeepClusterMembers
    } else {
        PrositeScanMode::CentroidFast
    };
    let dto = group.search_prosite(
        pattern,
        filter,
        args.limit,
        scan_mode,
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    if args.wants_json() {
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
    Ok(())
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
    let search_params = HomologSearchParams {
        min_pct_id: min_pct_id.get(),
        min_cov: args.min_cov.min(100),
        max_e_value: args.max_eval.and_then(EValueThreshold::new),
        comp_bias: if args.scoring.no_comp_bias {
            CompositionBiasMode::Disabled
        } else {
            CompositionBiasMode::LocalSlidingWindow20
        },
        scoring_mode: if args.scoring.entropy_weighted {
            ScoringMode::EntropyWeightedCore
        } else {
            ScoringMode::StandardBlosum62
        },
        pass_mode: if args.scoring.two_pass {
            HomologSearchPassMode::TwoPassForced
        } else {
            HomologSearchPassMode::SinglePassFast
        },
        candidate_seqs: None,
        external_seed_centroids: &[],
    };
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
        CliSearchMode::PrositeMotif(pattern) => {
            run_search_motif(args, &group, &filter, pattern, &mut out)
        }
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
    let has_single_target = args.seq_id.is_some()
        || args
            .accession
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());

    if !has_single_target && let Some(const_str) = raw_constellation {
        return cmd_measure_3d_constellation_batch(&service, args, const_str);
    }

    let pairs = VaultService::<LocalMmapStorage>::parse_residue_contact_pairs(&args.pairs)?;
    let parsed_constellation = raw_constellation
        .map(pvault_3d::ConstellationSpec::parse)
        .transpose()?;
    let report = if let Some(raw_id) = args.seq_id {
        let seq_id = pvault_core::types::SeqId::new(raw_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
        let mut query = Geometry3dQuery::new(seq_id, pairs);
        query.constellation = parsed_constellation;
        service.measure_3d_geometry(&query)?
    } else if let Some(ref acc) = args.accession
        && !acc.trim().is_empty()
    {
        service.measure_3d_by_accession_with_constellation(acc, pairs, parsed_constellation)?
    } else {
        anyhow::bail!("Provide --seq-id, --accession, or --constellation")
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

fn cmd_measure_3d_constellation_batch(
    service: &VaultService<LocalMmapStorage>,
    args: &Measure3dArgs,
    const_str: &str,
) -> anyhow::Result<()> {
    let batch = service.measure_3d_constellation_batch(
        const_str,
        args.where_clause.as_deref(),
        args.limit.max(1),
    )?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&batch.dto)?);
        return Ok(());
    }
    println!(
        "3D Constellation Batch Filter: spec=\"{}\" candidates={} stage1_passed={} matched={}",
        batch.dto.constellation,
        batch.dto.candidate_seq_count,
        batch.dto.stage1_passed_count,
        batch.dto.matched_seq_count
    );
    for hit in &batch.dto.hits {
        let quality_str = if let Some(p) = hit.mean_plddt {
            format!("plddt={p}")
        } else if let Some(b) = hit.mean_b_factor {
            format!("b_factor={b:.1}A^2")
        } else {
            "quality=unannotated".to_owned()
        };
        println!(
            "  seq_id={} chain_id={} acc={} len={} {quality_str}",
            hit.seq_id, hit.chain_id, hit.accession, hit.seq_len
        );
        for m in &hit.constellation_matches {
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
            subsampling,
            pass_mode,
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
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let default_vault_alias = (!args.vault.exists())
        .then(|| args.vault.file_name().and_then(|s| s.to_str()))
        .flatten()
        .filter(|name| {
            VaultService::<LocalMmapStorage>::parse_pfam_tier_vault_alias(name).is_some()
        })
        .map(str::to_owned);
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let mut server = McpServer::with_shared(Arc::clone(service.reader()))
        .with_domain_vaults(service.domain_vaults().iter().cloned());
    if let Some(alias) = default_vault_alias {
        server = server.with_default_vault_name(alias);
    }
    if let Some(p3d) = service.structure_vault() {
        server = server.with_structure_vault(Arc::clone(p3d));
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}

#[cfg(test)]
mod tests {
    use super::load_cli_3di_query_or_inline;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn test_load_cli_3di_query_plain_and_gzip_pdb() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pdb_text =
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n";

        let plain_path = dir.path().join("query.pdb");
        std::fs::write(&plain_path, pdb_text).expect("write plain");
        let loaded_plain =
            load_cli_3di_query_or_inline(plain_path.to_str().expect("utf8")).expect("load plain");
        assert_eq!(loaded_plain, pdb_text);

        let gz_path = dir.path().join("query.pdb.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(pdb_text.as_bytes()).expect("gz write");
        let gz_bytes = enc.finish().expect("gz finish");
        std::fs::write(&gz_path, gz_bytes).expect("write gz");
        let loaded_gz =
            load_cli_3di_query_or_inline(gz_path.to_str().expect("utf8")).expect("load gz");
        assert_eq!(loaded_gz, pdb_text);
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
                pattern: None,
                seq: Some("ACDEFGHIKLMNPQRSTVWY".to_owned()),
                chain_3d: None,
            },
            min_id: Some(25),
            min_pct_id_3di: 0,
            min_cov: 0,
            max_eval: None,
            scoring: SearchScoringArgs {
                no_comp_bias: false,
                entropy_weighted: false,
                two_pass: false,
            },
            deep_members: false,
            where_clause: None,
            min_plddt: None,
            max_b_factor: None,
            dedup_by_protein: false,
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
                pattern: None,
                seq: Some("ACDEFGHIKLMNPQRSTVWY".to_owned()),
                chain_3d: None,
            },
            min_id: None,
            min_pct_id_3di: 0,
            min_cov: 0,
            max_eval: None,
            scoring: SearchScoringArgs {
                no_comp_bias: false,
                entropy_weighted: false,
                two_pass: false,
            },
            deep_members: false,
            where_clause: None,
            min_plddt: None,
            max_b_factor: None,
            dedup_by_protein: false,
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
}
