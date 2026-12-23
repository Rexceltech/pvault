//! `pvault ms` Offline LC-MS Intact-Mass Proteoform Matcher, Native-MS Holo Stoichiometry,
//! Multi-Protease Digest, Blind-Spot Auditor & Variant-Panel Diagnostic Peptide Diff CLI
//! (`pvault_cli::commands::ms`, `E30` + `E31`).

use crate::MsArgs;
use anyhow::Context as _;
use pvault_core::biophysics::{
    DigestProteaseKind, MassBasis, MassSpecAnalysisDto, MassSpecAnalysisRequest,
    NativeMsCofactorBindingSpec, NativeMsCofactorKind, analyze_mass_spec,
};
use std::io::{self, Read as _};

fn read_ms_sequence_input(args: &MsArgs) -> anyhow::Result<String> {
    if let Some(ref seq) = args.seq {
        return Ok(seq.clone());
    }
    if let Some(ref path) = args.fasta {
        return std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read FASTA file '{}'", path.display()));
    }
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .context("Failed to read sequence from stdin")?;
    if buf.trim().is_empty() {
        anyhow::bail!("Provide a sequence via --seq, --fasta <path>, or stdin");
    }
    Ok(buf)
}

fn parse_cofactor_specs(raw_items: &[String]) -> anyhow::Result<Vec<NativeMsCofactorBindingSpec>> {
    let mut out = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (code_str, copies) = if let Some((code, count_str)) = trimmed.split_once(':') {
            let parsed = count_str.trim().parse::<u8>().map_err(|_| {
                anyhow::anyhow!(
                    "Invalid cofactor stoichiometry '{trimmed}'; expected '<CODE>' or '<CODE>:<1..=16>'"
                )
            })?;
            (code.trim(), parsed)
        } else {
            (trimmed, 1u8)
        };
        let kind = NativeMsCofactorKind::parse(code_str).ok_or_else(|| {
            anyhow::anyhow!(
                "Unknown cofactor '{code_str}'; supported: ZN, MG, CA, FES (Fe2S2), SF4 (Fe4S4), HEM (Heme B), NAD, FAD, FMN, ATP, GDP"
            )
        })?;
        out.push(NativeMsCofactorBindingSpec {
            kind,
            copies_per_monomer: copies,
        });
    }
    Ok(out)
}

fn format_text_report(rep: &MassSpecAnalysisDto) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Exact Mass ({} aa, basis={}): mono={:.4} Da | avg={:.4} Da | formula={}",
        rep.seq_len,
        rep.mass_basis.as_str(),
        rep.exact_mass.monoisotopic_da,
        rep.exact_mass.average_da,
        rep.exact_mass.formula
    );
    let _ = writeln!(
        out,
        "ESI Ladder: basic_sites={} | Rayleigh z_max={:.2} | denatured_peaks={} | native_peaks={}",
        rep.esi_ladder.basic_site_count,
        rep.esi_ladder.rayleigh_z_max,
        rep.esi_ladder.denatured_peaks.len(),
        rep.esi_ladder.native_peaks.len()
    );
    if !rep.proteoform_matches.is_empty() {
        let _ = writeln!(
            out,
            "\nProteoform Matches ({}):",
            rep.proteoform_matches.len()
        );
        for (i, m) in rep.proteoform_matches.iter().enumerate() {
            let _ = writeln!(
                out,
                "  #{:<2} {:<24} theo={:.4} Da  delta={:+.4} Da ({:+.2} ppm)  {}",
                i + 1,
                m.variant_code,
                m.theoretical_mass_da,
                m.delta_da,
                m.delta_ppm,
                m.formula_hill
            );
        }
    }
    if !rep.native_ms_stoichiometry.is_empty() {
        let _ = writeln!(out, "\nNative-MS Stoichiometry:");
        for row in &rep.native_ms_stoichiometry {
            let _ = writeln!(
                out,
                "  {:<36} avg={:.4} Da  mono={:.4} Da  native z=+{} (m/z {:.4})",
                row.label,
                row.average_mass_da,
                row.monoisotopic_mass_da,
                row.native_z_center,
                row.native_mz_center
            );
        }
    }
    if let Some(ref dig) = rep.digest {
        let _ = writeln!(
            out,
            "\nProteolytic Digest ({}, mc={}, CAM={}, detectable={}..{} aa):",
            dig.protease.as_str(),
            dig.missed_cleavages,
            dig.carbamidomethyl_cys,
            dig.detectable_window[0],
            dig.detectable_window[1]
        );
        let _ = writeln!(
            out,
            "  total_peptides={} | observable_coverage={:.2}% | blind_spots={}",
            dig.total_peptides,
            dig.observable_coverage_pct,
            dig.blind_spot_spans.len()
        );
        if !dig.recommended_proteases.is_empty() {
            let _ = write!(out, "  recommended_alternates:");
            for rec in &dig.recommended_proteases {
                let _ = write!(
                    out,
                    " {} ({:.1}%, rescued={}/{})",
                    rec.protease.as_str(),
                    rec.observable_coverage_pct,
                    rec.rescued_target_sites,
                    rec.total_target_blind_spots
                );
            }
            out.push('\n');
        }
        if !dig.variant_diffs.is_empty() {
            let _ = writeln!(out, "  variant_diffs ({}):", dig.variant_diffs.len());
            for v in &dig.variant_diffs {
                let _ = writeln!(
                    out,
                    "    {:<16} {:<16} intact_delta={:+.4} Da  class={:?}  blind_spot={}  groups={}",
                    v.variant_label,
                    v.mutation_summary,
                    v.intact_delta_mass_da,
                    v.resolution_class,
                    v.in_blind_spot,
                    v.diagnostic_groups.len()
                );
            }
        }
    }
    out
}

pub(crate) fn evaluate_ms_args(args: &MsArgs) -> anyhow::Result<MassSpecAnalysisDto> {
    let sequence = read_ms_sequence_input(args)?;
    let mass_basis = MassBasis::parse(&args.mass_basis).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid --mass-basis '{}'; expected 'average' or 'monoisotopic'",
            args.mass_basis
        )
    })?;
    let digest_protease = match args.digest.as_deref() {
        Some(raw) => Some(DigestProteaseKind::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Unknown --digest protease '{raw}'; supported: trypsin, lys_c, chymotrypsin, glu_c, asp_n, arg_c, cn_br"
            )
        })?),
        None => None,
    };
    let cofactors = parse_cofactor_specs(&args.cofactors)?;

    let req = MassSpecAnalysisRequest {
        sequence,
        observed_mass_da: args.observed_mass,
        mass_basis,
        tolerance_da: args.tolerance_da,
        tolerance_ppm: args.tolerance_ppm,
        max_disulfides: args.max_disulfides,
        has_his_tag: args.his_tag,
        allow_met1_excision: true,
        oligomer_copies: args.oligomer,
        cofactors,
        digest_protease,
        missed_cleavages: args.missed_cleavages,
        carbamidomethyl_cys: !args.no_cam,
        detectable_min_aa: args.detectable_min,
        detectable_max_aa: args.detectable_max,
        target_positions_1based: args.sites.clone(),
        variants: args.mutations.clone(),
    };
    analyze_mass_spec(&req).map_err(|e| anyhow::anyhow!("{e}"))
}

pub(crate) fn cmd_ms(args: &MsArgs) -> anyhow::Result<()> {
    let report = evaluate_ms_args(args)?;

    if args.format.eq_ignore_ascii_case("json") {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.format.eq_ignore_ascii_case("text") {
        print!("{}", format_text_report(&report));
    } else {
        anyhow::bail!(
            "Invalid --format '{}'; expected 'text' or 'json'",
            args.format
        );
    }
    Ok(())
}
