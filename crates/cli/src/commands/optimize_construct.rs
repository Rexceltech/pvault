//! CLI subcommand handler for `pvault optimize-construct` (`RM-179`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
//!
//! Runs single-pass `PVVEP08` Potts + Hopfield multi-mutant construct optimization with automatic
//! functional/apo-metal/epistemic site locking and hoisted 1D/3D developability cross-checks,
//! formatting results as `table`, `json`, or `fasta`.

use super::score_variants::{load_cli_target_buffer, load_standalone_vep_model};
use super::{open_companion_p3d, open_vault_service_with_models};
use crate::{CliModelOverrides, CliOptimizeFormat, OptimizeConstructArgs};
use pvault_audit::vep_landscape::VepDriverContext;
use pvault_audit::vep_optimize::{
    ConstructOptimizeResponseDto, DevelopabilityCheckMode, DevelopabilityConstraintPolicy,
    FunctionalLockPolicy, PvvepOptimizeRequest, PvvepOptimizeService,
};
use pvault_query::service::{TopoLoadPolicy, VepLoadPolicy};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

pub(crate) fn cmd_optimize_construct(
    args: &OptimizeConstructArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let report = run_optimize_construct_cli(args, overrides)?;
    let rendered = format_optimize_construct_output(&report, args.format)?;
    if let Some(ref out_path) = args.output {
        std::fs::write(out_path, rendered.as_bytes())?;
    } else {
        print!("{rendered}");
    }
    Ok(())
}

pub(crate) fn run_optimize_construct_cli(
    args: &OptimizeConstructArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<ConstructOptimizeResponseDto> {
    let eff_p3d = args.p3d.as_deref().or(overrides.p3d);
    let eff_vep = args.vep_model.as_deref().or(overrides.vep_model);
    let eff_overrides = CliModelOverrides {
        p3d: eff_p3d,
        vep_model: eff_vep,
        topo_model: overrides.topo_model,
    };

    let target_buf = load_cli_target_buffer(&args.target)?;
    let target = target_buf.as_input(args.pdb_chain.as_deref());
    let req = PvvepOptimizeRequest {
        target,
        min_mutations: args.min_muts,
        max_mutations: args.max_muts,
        lock_policy: FunctionalLockPolicy::from_bool(!args.lock_flags.no_auto_lock_functional),
        lock_sites: args.lock_sites.as_deref(),
        allowed_aas: args.allowed_aas.as_deref(),
        strategy: args.strategy.into(),
        top_k: args.top_k,
        min_pairwise_hamming: args.min_hamming,
        seed: args.seed,
        developability_mode: DevelopabilityCheckMode::from_bool(!args.no_developability),
        developability_constraints: DevelopabilityConstraintPolicy::from_bool(
            args.enforce_developability_constraints,
        ),
        intent: args.intent.into(),
        host: args.host.map(Into::into),
        staged_resolver: None,
    };

    if let Some(ref vault_path) = args.vault {
        let service = open_vault_service_with_models(
            vault_path,
            eff_overrides,
            VepLoadPolicy::FailClosed,
            TopoLoadPolicy::AllowMissingByFlag,
        )?;
        let ctx = VepDriverContext::from_service(&service)?;
        return PvvepOptimizeService::optimize(&ctx, &req);
    }

    let vep_model = load_standalone_vep_model(eff_vep, eff_p3d, "optimize-construct")?;
    let p3d_reader = if let Some(p3d_path) = eff_p3d {
        let storage = LocalP3dMmapStorage::open(p3d_path)?;
        Some(Arc::new(StructureVaultReader::open(storage)?))
    } else {
        open_companion_p3d(Path::new("."), None)?
    };
    let ctx = VepDriverContext::<LocalMmapStorage>::standalone(vep_model.as_ref(), p3d_reader);
    PvvepOptimizeService::optimize(&ctx, &req)
}

pub(crate) fn format_optimize_construct_output(
    report: &ConstructOptimizeResponseDto,
    format: CliOptimizeFormat,
) -> anyhow::Result<String> {
    match format {
        CliOptimizeFormat::Json => {
            let mut s = serde_json::to_string_pretty(report)?;
            s.push('\n');
            Ok(s)
        }
        CliOptimizeFormat::Fasta => Ok(format_optimize_fasta(report)),
        CliOptimizeFormat::Table => Ok(format_optimize_table(report)),
    }
}

fn format_optimize_fasta(report: &ConstructOptimizeResponseDto) -> String {
    let mut out = String::new();
    for cand in &report.candidates {
        let _ = write!(
            out,
            ">{}_opt{} {} total_dE={:+.4} add_dE={:+.4} epi_dE={:+.4}",
            report.target_label,
            cand.rank,
            cand.mutation_summary,
            cand.total_delta_e,
            cand.additive_delta_e,
            cand.epistatic_delta_e,
        );
        if let Some(evo) = cand.evo_delta_e {
            let _ = write!(out, " evo_dE={evo:+.4}");
        }
        if let Some(s3d) = cand.struct3d_delta_e {
            let _ = write!(out, " s3d_dE={s3d:+.4}");
        }
        let _ = writeln!(
            out,
            " unit={} hamming={}",
            report.score_unit, cand.hamming_from_wt
        );
        for chunk in cand.mutated_sequence.as_bytes().chunks(80) {
            if let Ok(line) = std::str::from_utf8(chunk) {
                let _ = writeln!(out, "{line}");
            }
        }
    }
    out
}

fn format_candidate_developability_columns(
    cand: &pvault_audit::vep_optimize::OptimizedConstructCandidateDto,
) -> (String, String, String, String) {
    let Some(ref dev) = cand.developability else {
        return (
            "-".to_owned(),
            "-".to_owned(),
            "-".to_owned(),
            "skipped".to_owned(),
        );
    };
    let mut parts = Vec::new();
    if dev.introduced_free_cys_count > 0 {
        parts.push(format!("+{}Cys", dev.introduced_free_cys_count));
    }
    let non_cys = dev
        .introduced_liabilities
        .iter()
        .filter(|l| l.kind != pvault_audit::vep_optimize::IntroducedLiabilityKind::FreeCys)
        .count();
    if non_cys > 0 {
        parts.push(format!("+{non_cys}motif"));
    }
    if let Some(ref sn) = dev.surface_note {
        parts.push(sn.clone());
    }
    if !dev.developability_warnings.is_empty() {
        parts.push(format!("WARN: {}", dev.developability_warnings.join(" | ")));
    }
    let summary = if parts.is_empty() {
        "clean".to_owned()
    } else {
        parts.join("; ")
    };
    (
        format!("{:+.2}", dev.pi_delta),
        format!("{:+.2}", dev.net_charge_ph74_delta),
        format!("{:+.3}", dev.solubility_delta),
        summary,
    )
}

fn format_optimize_table(report: &ConstructOptimizeResponseDto) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Target: {} ({} aa) | Regime: {:?} | MSA: {} (msa_neff={}, cluster_neff={}) | Model: {} | Strategy: {} | Budget: {}..={} | Seed: {} | Locked: {}/{} (auto_lock={}) | Unit: {}",
        report.target_label,
        report.seq_len,
        report.regime,
        report.msa_source.as_str(),
        report
            .msa_neff
            .map_or_else(|| "-".to_owned(), |n| format!("{n:.1}")),
        report
            .cluster_neff
            .map_or_else(|| "-".to_owned(), |n| format!("{n:.1}")),
        report.vep_model_label,
        report.strategy.as_str(),
        report.min_mutations,
        report.max_mutations,
        report.seed,
        report.total_locked_sites,
        report.seq_len,
        report.auto_lock_functional,
        report.score_unit
    );
    if let Some(span) = report.developability_span {
        let _ = writeln!(
            out,
            "Objective: {} | Developability span: {}..={}",
            report.objective,
            span.start_1based(),
            span.end_1based()
        );
    } else {
        let _ = writeln!(out, "Objective: {}", report.objective);
    }
    if let Some(ref note) = report.lock_coverage_note {
        let _ = writeln!(out, "Note: {note}");
    }
    let _ = writeln!(
        out,
        "{:<5} {:<28} {:>3} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8} Developability",
        "Rank",
        "Mutations",
        "H",
        "Total_dE",
        "Add_dE",
        "Epi_dE",
        "Evo_dE",
        "3D_dE",
        "d_pI",
        "d_Q7.4",
        "d_Sol"
    );
    for cand in &report.candidates {
        let evo_col = cand
            .evo_delta_e
            .map_or_else(|| "-".to_owned(), |v| format!("{v:+.4}"));
        let s3d_col = cand
            .struct3d_delta_e
            .map_or_else(|| "-".to_owned(), |v| format!("{v:+.4}"));
        let (dpi, dq, dsol, note) = format_candidate_developability_columns(cand);
        let _ = writeln!(
            out,
            "{:<5} {:<28} {:>3} {:>+10.4} {:>+10.4} {:>+10.4} {:>10} {:>10} {:>8} {:>8} {:>8} {}",
            cand.rank,
            cand.mutation_summary,
            cand.hamming_from_wt,
            cand.total_delta_e,
            cand.additive_delta_e,
            cand.epistatic_delta_e,
            evo_col,
            s3d_col,
            dpi,
            dq,
            dsol,
            note
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CliCompartmentIntent, CliOptimizeStrategy, CliScoreVariantsTarget};
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};

    fn build_synthetic_helix_pdb(seq: &str) -> String {
        let mut pdb = String::from("EXPDTA    X-RAY DIFFRACTION\n");
        let mut serial = 1usize;
        for (i, ch) in seq.chars().enumerate() {
            let res3 = match ch {
                'C' => "CYS",
                'D' => "ASP",
                'E' => "GLU",
                'F' => "PHE",
                'G' => "GLY",
                'H' => "HIS",
                'I' => "ILE",
                'K' => "LYS",
                'L' => "LEU",
                'M' => "MET",
                'N' => "ASN",
                'P' => "PRO",
                'Q' => "GLN",
                'R' => "ARG",
                'S' => "SER",
                'T' => "THR",
                'V' => "VAL",
                'W' => "TRP",
                'Y' => "TYR",
                _ => "ALA",
            };
            let idx_f = i as f64;
            let angle = idx_f * (100.0_f64.to_radians());
            let cx = 2.3_f64 * angle.cos();
            let cy = 2.3_f64 * angle.sin();
            let z = idx_f * 1.5_f64;
            for (aname, dx, dy, dz) in [
                ("N  ", -0.8, -0.4, -0.5),
                ("CA ", 0.0, 0.0, 0.0),
                ("C  ", 0.8, 0.4, 0.5),
                ("O  ", 1.4, 1.0, 0.6),
            ] {
                let _ = writeln!(
                    pdb,
                    "ATOM  {serial:>5}  {aname} {res3} A{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                    i + 1,
                    cx + dx,
                    cy + dy,
                    z + dz
                );
                serial += 1;
            }
        }
        pdb.push_str("END\n");
        pdb
    }

    #[test]
    fn test_cli_optimize_construct_standalone_pdb_all_formats() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            s3d_hidden_dim: 16,
            evo_hidden_dim: 16,
            s3d_num_layers: 1,
            evo_num_layers: 1,
            evo_hopfield_rank: 2,
            ..SyntheticPvvep08Spec::default()
        });
        let model_path = dir.path().join("opt_cli.pvvep");
        std::fs::write(&model_path, model_buf.as_bytes()).expect("write model");

        let pdb = build_synthetic_helix_pdb("ACDEFGHIKLMNPQRSTVWYACDEFGHIKL");
        let pdb_path = dir.path().join("target.pdb");
        std::fs::write(&pdb_path, &pdb).expect("write pdb");

        let args = OptimizeConstructArgs {
            target: CliScoreVariantsTarget {
                accession: None,
                seq: None,
                fasta: None,
                pdb: Some(pdb_path),
            },
            pdb_chain: Some("A".to_owned()),
            vault: None,
            p3d: None,
            vep_model: Some(model_path),
            min_muts: 1,
            max_muts: 2,
            lock_flags: crate::CliOptimizeLockFlags {
                auto_lock_functional: true,
                no_auto_lock_functional: false,
            },
            lock_sites: Some("1,2".to_owned()),
            allowed_aas: None,
            strategy: CliOptimizeStrategy::BeamThenMcmc,
            top_k: 3,
            min_hamming: 1,
            seed: 42,
            no_developability: false,
            enforce_developability_constraints: false,
            intent: CliCompartmentIntent::Cytosolic,
            host: None,
            format: CliOptimizeFormat::Table,
            output: None,
        };
        let report = run_optimize_construct_cli(&args, CliModelOverrides::default())
            .expect("optimize-construct standalone PDB");
        assert!(!report.candidates.is_empty());
        assert!(
            report
                .candidates
                .iter()
                .all(|c| c.mutations.iter().all(|m| m.pos_1based > 2))
        );

        let table = format_optimize_construct_output(&report, CliOptimizeFormat::Table)
            .expect("format table");
        assert!(table.contains("calibrated_nats"));
        assert!(table.contains("Objective: maximize_pvvep08_total_delta_e_nats"));
        assert!(table.contains("Developability span: 1..=30"));
        assert!(table.contains("Evo_dE"));
        assert!(table.contains("3D_dE"));
        let json_str = format_optimize_construct_output(&report, CliOptimizeFormat::Json)
            .expect("format json");
        let parsed: ConstructOptimizeResponseDto =
            serde_json::from_str(&json_str).expect("parse JSON output");
        assert_eq!(parsed.candidates.len(), report.candidates.len());
        assert_eq!(
            parsed.objective,
            pvault_audit::vep_optimize::OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS
        );
        assert!(parsed.candidates[0].struct3d_delta_e.is_some());
        let fasta = format_optimize_construct_output(&report, CliOptimizeFormat::Fasta)
            .expect("format fasta");
        assert!(fasta.starts_with('>'));
        assert!(fasta.contains("total_dE="));
        assert!(fasta.contains("s3d_dE="));
    }
}
