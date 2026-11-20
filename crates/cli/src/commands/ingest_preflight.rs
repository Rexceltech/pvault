//! Pre-Ingest Preflight Validation (`INV-INGEST-PREFLIGHT-DAG`).
//!
//! Validates input existence, `0`-byte evicted source stubs, `UniProt` `.reference/*` tables,
//! companion `.p3d` + `.p3d.p1d` schema compatibility, `st_nlink > 1` hardlink shadows, and
//! `statvfs` disk headroom *before* allocating `VaultWriter` / `StructureVaultWriter` spools
//! or scanning multi-gigabyte archives.

use super::open_companion_p3d;
use pvault_core::types::ProvenancePreset;
use pvault_ingest::a3m_ingest::{IngestFormat, IngestSource, find_evicted_source_stubs_in_dir};
use pvault_ingest::p3d_ingest::scan_directory_structure_files;
use pvault_storage::format::{
    dom_sidecar_companion_path, p3d_companion_quartet_paths, pvpack_companion_path,
};
use pvault_storage::p3d::{StructureVaultReader, resolve_companion_p3d_path};
use pvault_storage::spool::{DiskHeadroomPolicy, detect_hardlink_shadows, probe_filesystem_space};
use std::fs;
use std::path::{Path, PathBuf};

const SPECLIST_CANDIDATES: &[&str] = &[".reference/speclist.txt", "speclist.txt"];
const UNIPROT_DAT_CANDIDATES: &[&str] = &[
    ".reference/uniprot_sprot.dat.gz",
    "uniprot_sprot.dat.gz",
    ".reference/uniprot_sprot.dat",
    "uniprot_sprot.dat",
];

/// Closed policy governing `UniProt` reference table (`speclist.txt` + `uniprot_sprot.dat[.gz]`) resolution.
#[derive(Copy, Clone, Debug)]
pub(crate) enum ReferenceJoinPolicy<'a> {
    /// `--no-reference-join` was passed; skip reference table discovery and loading.
    Disabled,
    /// Discover/validate reference tables, requiring both when `preset` is a canonical 1D sequence preset.
    Enabled {
        explicit_speclist: Option<&'a Path>,
        explicit_uniprot_dat: Option<&'a Path>,
        preset: Option<ProvenancePreset>,
    },
}

/// Verified non-empty reference table paths ready for `UniProtReferenceTable::load_from_paths`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ValidatedReferencePaths {
    pub(crate) speclist: Option<PathBuf>,
    pub(crate) uniprot_dat: Option<PathBuf>,
}

/// Cohesive preflight input context for `pvault ingest` (`cmd_ingest`).
pub(crate) struct SeqIngestPreflightCtx<'a> {
    pub(crate) raw_inputs: &'a [PathBuf],
    pub(crate) format: IngestFormat,
    pub(crate) clusters_tsv: Option<&'a Path>,
    pub(crate) ffindex: Option<&'a Path>,
    pub(crate) output_path: &'a Path,
    pub(crate) explicit_p3d: Option<&'a Path>,
    pub(crate) preset: Option<ProvenancePreset>,
    pub(crate) reference_policy: ReferenceJoinPolicy<'a>,
    pub(crate) headroom_policy: DiskHeadroomPolicy,
}

/// Validated output returned by [`run_seq_ingest_preflight`].
pub(crate) struct SeqIngestPreflightReport<'a> {
    pub(crate) source: IngestSource<'a>,
    pub(crate) reference_paths: ValidatedReferencePaths,
}

/// Cohesive preflight input context for `pvault ingest-3d` (`cmd_ingest_3d`).
pub(crate) struct StructureIngestPreflightCtx<'a> {
    pub(crate) raw_inputs: &'a [PathBuf],
    pub(crate) output_path: &'a Path,
    pub(crate) sifts_uniprot: Option<&'a Path>,
    pub(crate) sifts_taxonomy: Option<&'a Path>,
    pub(crate) preset: Option<ProvenancePreset>,
    pub(crate) reference_policy: ReferenceJoinPolicy<'a>,
}

/// Cohesive preflight input context for `pvault merge-3d` (`cmd_merge_3d`).
pub(crate) struct Merge3dPreflightCtx<'a> {
    pub(crate) input_vaults: &'a [PathBuf],
    pub(crate) output_path: &'a Path,
    pub(crate) sifts_uniprot: Option<&'a Path>,
    pub(crate) sifts_taxonomy: Option<&'a Path>,
    pub(crate) reference_policy: ReferenceJoinPolicy<'a>,
}

const fn preset_fetch_hint(
    preset: Option<ProvenancePreset>,
) -> Option<(&'static str, &'static str)> {
    match preset {
        Some(ProvenancePreset::UniProtSwissProt) => Some(("sprot", "swissprot")),
        Some(ProvenancePreset::PfamA) => Some(("pfam", "pfam")),
        Some(ProvenancePreset::UniRef30) => Some(("uniref30", "uniref30")),
        Some(ProvenancePreset::ColabFoldEnvDb) => Some(("envdb", "envdb")),
        Some(ProvenancePreset::WwPdb) => Some(("wwpdb", "wwpdb")),
        Some(ProvenancePreset::AlphaFoldDbV4) => Some(("afdb-v4", "afdb")),
        Some(ProvenancePreset::AlphaFoldDbV6) => Some(("afdb-v6", "afdb")),
        Some(ProvenancePreset::UnifiedStructures3d) => Some(("structures-3d", "structures")),
        Some(ProvenancePreset::NcbiTaxonomy) => Some(("taxonomy", "taxonomy")),
        Some(ProvenancePreset::Custom) | None => None,
    }
}

const fn preset_requires_reference_tables(preset: Option<ProvenancePreset>) -> bool {
    matches!(
        preset,
        Some(
            ProvenancePreset::UniProtSwissProt
                | ProvenancePreset::PfamA
                | ProvenancePreset::UniRef30
                | ProvenancePreset::ColabFoldEnvDb
        )
    )
}

fn format_evicted_or_empty_source_error(
    path: &Path,
    preset: Option<ProvenancePreset>,
) -> anyhow::Error {
    if let Some((preset_name, dataset)) = preset_fetch_hint(preset) {
        anyhow::anyhow!(
            "Source files for preset '{preset_name}' were previously evicted (0 bytes: {}); run './scripts/fetch-corpus.sh --dataset {dataset}' first.",
            path.display()
        )
    } else {
        anyhow::anyhow!(
            "Input source file is empty (0 bytes: {}, possibly evicted by --evict-source); restore non-empty source files before ingesting.",
            path.display()
        )
    }
}

fn validate_optional_aux_file(path: Option<&Path>, flag_name: &str) -> anyhow::Result<()> {
    let Some(p) = path else {
        return Ok(());
    };
    let meta = fs::metadata(p).map_err(|e| {
        anyhow::anyhow!(
            "{flag_name} file '{}' does not exist or is unreadable: {e}",
            p.display()
        )
    })?;
    if !meta.is_file() {
        anyhow::bail!("{flag_name} path '{}' is not a regular file", p.display());
    }
    if meta.len() == 0 {
        anyhow::bail!("{flag_name} file '{}' is empty (0 bytes)", p.display());
    }
    Ok(())
}

pub(crate) fn output_parent_dir(output_path: &Path) -> &Path {
    output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Discovers a reference table file in `output_dir`, probing `output_dir.parent()` when `output_dir`
/// is a dot-prefixed staging subdirectory (e.g. `data/.p3d_staging`), and falling back to `./data`
/// only when `output_dir` itself is `.` or `data`.
pub(crate) fn discover_reference_file(
    explicit: Option<&Path>,
    output_dir: &Path,
    candidates: &[&str],
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    for rel in candidates {
        let p = output_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    if output_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| name.starts_with('.') && name != "." && name != "..")
    {
        let parent = output_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        for rel in candidates {
            let p = parent.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if output_dir == Path::new(".") || output_dir == Path::new("data") {
        for rel in candidates {
            let p = Path::new("data").join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub(crate) fn validate_reference_join_policy(
    policy: ReferenceJoinPolicy<'_>,
    output_dir: &Path,
) -> anyhow::Result<ValidatedReferencePaths> {
    let ReferenceJoinPolicy::Enabled {
        explicit_speclist,
        explicit_uniprot_dat,
        preset,
    } = policy
    else {
        return Ok(ValidatedReferencePaths::default());
    };

    validate_optional_aux_file(explicit_speclist, "--speclist")?;
    validate_optional_aux_file(explicit_uniprot_dat, "--uniprot-dat")?;

    let speclist = discover_reference_file(explicit_speclist, output_dir, SPECLIST_CANDIDATES);
    let uniprot_dat =
        discover_reference_file(explicit_uniprot_dat, output_dir, UNIPROT_DAT_CANDIDATES);

    if let Some(ref p) = speclist
        && fs::metadata(p)?.len() == 0
    {
        anyhow::bail!(
            "UniProt reference table '{}' is empty (0 bytes); run './scripts/fetch-corpus.sh --dataset reference' first or pass '--no-reference-join'.",
            p.display()
        );
    }
    if let Some(ref p) = uniprot_dat
        && fs::metadata(p)?.len() == 0
    {
        anyhow::bail!(
            "UniProt reference table '{}' is empty (0 bytes); run './scripts/fetch-corpus.sh --dataset reference' first or pass '--no-reference-join'.",
            p.display()
        );
    }

    if preset_requires_reference_tables(preset) && (speclist.is_none() || uniprot_dat.is_none()) {
        let preset_label = preset_fetch_hint(preset).map_or("preset", |(label, _)| label);
        let mut missing = Vec::new();
        if speclist.is_none() {
            missing.push("speclist.txt");
        }
        if uniprot_dat.is_none() {
            missing.push("uniprot_sprot.dat.gz");
        }
        anyhow::bail!(
            "Missing UniProt reference table(s) for preset '{preset_label}' ({} not found under '{}/.reference'); run './scripts/fetch-corpus.sh --dataset reference' first, pass '--speclist' / '--uniprot-dat', or opt out with '--no-reference-join'.",
            missing.join(", "),
            output_dir.display()
        );
    }

    Ok(ValidatedReferencePaths {
        speclist,
        uniprot_dat,
    })
}

fn validate_companion_p3d_before_seq_ingest(
    output_path: &Path,
    explicit_p3d: Option<&Path>,
) -> anyhow::Result<()> {
    match open_companion_p3d(output_path, explicit_p3d) {
        Ok(maybe_reader) => {
            drop(maybe_reader);
            Ok(())
        }
        Err(err) => {
            let p3d_hint = explicit_p3d
                .map(Path::to_path_buf)
                .or_else(|| resolve_companion_p3d_path(output_path, None));
            let p3d_disp = p3d_hint
                .as_deref()
                .map_or_else(|| "structures.p3d".to_owned(), |p| p.display().to_string());
            anyhow::bail!(
                "Companion 3D vault validation failed before sequence ingestion ({p3d_disp}: {err:#}); upgrade it first via 'pvault merge-3d --input {p3d_disp} --output structures_new.p3d' (or pass '--p3d <valid.p3d>')."
            )
        }
    }
}

fn format_bytes_human(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", (bytes as f64) / GIB)
    } else {
        format!("{:.1} MiB", (bytes as f64) / MIB)
    }
}

fn warn_hardlink_shadows_and_check_disk_space(
    target_paths: &[PathBuf],
    output_dir: &Path,
    input_bytes: u64,
    policy: DiskHeadroomPolicy,
) -> anyhow::Result<()> {
    for warning in detect_hardlink_shadows(target_paths) {
        eprintln!(
            "WARN: Existing output artifact '{}' has st_nlink={} ({}) — overwriting or unlinking this path alone will NOT reclaim filesystem blocks until sibling hardlinks are removed.",
            warning.path.display(),
            warning.nlink,
            format_bytes_human(warning.byte_len)
        );
    }

    let Some(space) = probe_filesystem_space(output_dir) else {
        return Ok(());
    };
    let min_free = policy.min_free_bytes(input_bytes);
    let warn_free = policy.warn_free_bytes(input_bytes);
    if space.available_bytes < min_free {
        anyhow::bail!(
            "Insufficient free disk space on '{}': {} available, require at least {} for {} of input data.",
            output_dir.display(),
            format_bytes_human(space.available_bytes),
            format_bytes_human(min_free),
            format_bytes_human(input_bytes)
        );
    }
    if space.available_bytes < warn_free {
        eprintln!(
            "WARN: Tight free disk space on '{}': {} available (recommended >= {} for {} of input data).",
            output_dir.display(),
            format_bytes_human(space.available_bytes),
            format_bytes_human(warn_free),
            format_bytes_human(input_bytes)
        );
    }
    Ok(())
}

/// Runs all `INV-INGEST-PREFLIGHT-DAG` checks before `cmd_ingest` allocates spools or parses sequences.
pub(crate) fn run_seq_ingest_preflight<'a>(
    ctx: &SeqIngestPreflightCtx<'a>,
) -> anyhow::Result<SeqIngestPreflightReport<'a>> {
    if ctx.raw_inputs.is_empty() {
        anyhow::bail!("At least one --input path is required");
    }
    for raw in ctx.raw_inputs {
        let meta = fs::metadata(raw).map_err(|e| {
            anyhow::anyhow!(
                "Input path '{}' does not exist or is unreadable: {e}",
                raw.display()
            )
        })?;
        if meta.is_dir() {
            let stubs = find_evicted_source_stubs_in_dir(raw);
            if let Some(stub) = stubs.first() {
                return Err(format_evicted_or_empty_source_error(stub, ctx.preset));
            }
        } else if meta.is_file() && meta.len() == 0 {
            return Err(format_evicted_or_empty_source_error(raw, ctx.preset));
        }
    }
    validate_optional_aux_file(ctx.clusters_tsv, "--clusters-tsv")?;
    validate_optional_aux_file(ctx.ffindex, "--ffindex")?;

    let source =
        IngestSource::resolve_multi(ctx.raw_inputs, ctx.format, ctx.clusters_tsv, ctx.ffindex)?;
    let mut total_input_bytes = 0u64;
    for comp in source.resolved_input_files() {
        let meta = fs::metadata(&comp).map_err(|e| {
            anyhow::anyhow!(
                "Resolved input component '{}' does not exist or is unreadable: {e}",
                comp.display()
            )
        })?;
        if !meta.is_file() {
            anyhow::bail!(
                "Resolved input component '{}' is not a regular file",
                comp.display()
            );
        }
        if meta.len() == 0 {
            return Err(format_evicted_or_empty_source_error(&comp, ctx.preset));
        }
        total_input_bytes = total_input_bytes.saturating_add(meta.len());
    }

    let out_dir = output_parent_dir(ctx.output_path);
    let reference_paths = validate_reference_join_policy(ctx.reference_policy, out_dir)?;
    validate_companion_p3d_before_seq_ingest(ctx.output_path, ctx.explicit_p3d)?;

    let target_paths = [
        ctx.output_path.to_path_buf(),
        pvpack_companion_path(ctx.output_path),
        dom_sidecar_companion_path(ctx.output_path),
    ];
    warn_hardlink_shadows_and_check_disk_space(
        &target_paths,
        out_dir,
        total_input_bytes,
        ctx.headroom_policy,
    )?;

    Ok(SeqIngestPreflightReport {
        source,
        reference_paths,
    })
}

/// Runs all `INV-INGEST-PREFLIGHT-DAG` checks before `cmd_ingest_3d` allocates spools or parses structures.
pub(crate) fn run_structure_ingest_preflight(
    ctx: &StructureIngestPreflightCtx<'_>,
) -> anyhow::Result<ValidatedReferencePaths> {
    if ctx.raw_inputs.is_empty() {
        anyhow::bail!("At least one --input structure path is required");
    }
    let mut total_input_bytes = 0u64;
    for inp in ctx.raw_inputs {
        let meta = fs::metadata(inp).map_err(|e| {
            anyhow::anyhow!(
                "Structure input '{}' does not exist or is unreadable: {e}",
                inp.display()
            )
        })?;
        if meta.is_dir() {
            let scan = scan_directory_structure_files(inp)?;
            if let Some(zero) = scan.zero_byte_files.first() {
                return Err(format_evicted_or_empty_source_error(zero, ctx.preset));
            }
            if scan.files.is_empty() {
                anyhow::bail!(
                    "Structure input directory '{}' contains no .cif/.mmcif/.pdb structure files",
                    inp.display()
                );
            }
            total_input_bytes = total_input_bytes.saturating_add(scan.total_bytes);
        } else if meta.is_file() {
            if meta.len() == 0 {
                return Err(format_evicted_or_empty_source_error(inp, ctx.preset));
            }
            total_input_bytes = total_input_bytes.saturating_add(meta.len());
        } else {
            anyhow::bail!(
                "Structure input '{}' is neither a regular file nor a directory",
                inp.display()
            );
        }
    }

    validate_optional_aux_file(ctx.sifts_uniprot, "--sifts")?;
    validate_optional_aux_file(ctx.sifts_taxonomy, "--sifts-taxonomy")?;

    let out_dir = output_parent_dir(ctx.output_path);
    let reference_paths = validate_reference_join_policy(ctx.reference_policy, out_dir)?;
    let target_paths = p3d_companion_quartet_paths(ctx.output_path);
    warn_hardlink_shadows_and_check_disk_space(
        &target_paths,
        out_dir,
        total_input_bytes,
        DiskHeadroomPolicy::RetainSource,
    )?;

    Ok(reference_paths)
}

fn paths_alias_on_disk(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        return ca == cb;
    }
    false
}

/// Runs all `INV-INGEST-PREFLIGHT-DAG` checks before `cmd_merge_3d` allocates spools or copies frames.
pub(crate) fn run_merge_3d_preflight(
    ctx: &Merge3dPreflightCtx<'_>,
) -> anyhow::Result<ValidatedReferencePaths> {
    if ctx.input_vaults.is_empty() {
        anyhow::bail!("At least one --input .p3d vault path is required");
    }
    for vault_path in ctx.input_vaults {
        if paths_alias_on_disk(ctx.output_path, vault_path) {
            anyhow::bail!(
                "merge-3d --output '{}' cannot alias --input '{}'; write to a distinct staged path (e.g. '--output structures_new.p3d') and atomically rename the 4 companion files onto '{}' after merge completes.",
                ctx.output_path.display(),
                vault_path.display(),
                vault_path.display()
            );
        }
    }
    validate_optional_aux_file(ctx.sifts_uniprot, "--sifts")?;
    validate_optional_aux_file(ctx.sifts_taxonomy, "--sifts-taxonomy")?;

    let out_dir = output_parent_dir(ctx.output_path);
    let reference_paths = validate_reference_join_policy(ctx.reference_policy, out_dir)?;

    let mut total_input_bytes = 0u64;
    for vault_path in ctx.input_vaults {
        let reader = StructureVaultReader::open_path_for_merge(vault_path).map_err(|e| {
            anyhow::anyhow!(
                "Input .p3d vault '{}' failed preflight validation: {e:#}",
                vault_path.display()
            )
        })?;
        drop(reader);
        for qpath in p3d_companion_quartet_paths(vault_path) {
            let meta = fs::metadata(&qpath).map_err(|e| {
                anyhow::anyhow!(
                    "Missing companion .p3d file '{}' for '{}': {e}",
                    qpath.display(),
                    vault_path.display()
                )
            })?;
            total_input_bytes = total_input_bytes.saturating_add(meta.len());
        }
    }

    let target_paths = p3d_companion_quartet_paths(ctx.output_path);
    warn_hardlink_shadows_and_check_disk_space(
        &target_paths,
        out_dir,
        total_input_bytes,
        DiskHeadroomPolicy::Merge3dCopy,
    )?;

    Ok(reference_paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, ingest_3d_paths};
    use pvault_storage::format::simulate_stale_p3d_p1d_section6;

    const MINIMAL_CIF: &[u8] = br"data_1TST
_entry.id 1TST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
";

    #[test]
    fn evicted_zero_byte_quartet_stubs_fail_fast_with_fetch_corpus_remediation() {
        let dir = tempfile::tempdir().unwrap();
        let uniref_dir = dir.path().join("uniref30");
        fs::create_dir_all(&uniref_dir).unwrap();
        // Case 1: Full quartet with 0-byte _seq data file
        fs::write(uniref_dir.join("uniref30_2601_seq_h"), b">A\n\0").unwrap();
        fs::write(uniref_dir.join("uniref30_2601_seq_h.index"), b"0\t0\t4\n").unwrap();
        fs::write(uniref_dir.join("uniref30_2601_aln"), b"0\t0\n\0").unwrap();
        fs::write(uniref_dir.join("uniref30_2601_aln.index"), b"0\t0\t5\n").unwrap();
        fs::write(uniref_dir.join("uniref30_2601_seq"), b"").unwrap();
        fs::write(uniref_dir.join("uniref30_2601_seq.index"), b"0\t0\t4\n").unwrap();

        let out = dir.path().join("uniref30_2601.pvault");
        let inputs = vec![uniref_dir.clone()];
        let ctx = SeqIngestPreflightCtx {
            raw_inputs: &inputs,
            format: IngestFormat::Auto,
            clusters_tsv: None,
            ffindex: None,
            output_path: &out,
            explicit_p3d: None,
            preset: Some(ProvenancePreset::UniRef30),
            reference_policy: ReferenceJoinPolicy::Disabled,
            headroom_policy: DiskHeadroomPolicy::EvictSource,
        };
        let err1 = run_seq_ingest_preflight(&ctx).err().unwrap();
        assert!(
            err1.to_string()
                .contains("./scripts/fetch-corpus.sh --dataset uniref30"),
            "unexpected error: {err1:#}"
        );

        // Case 2: Partially evicted directory where .index files were deleted
        fs::remove_file(uniref_dir.join("uniref30_2601_aln.index")).unwrap();
        let err2 = run_seq_ingest_preflight(&ctx).err().unwrap();
        assert!(
            err2.to_string().contains("previously evicted (0 bytes"),
            "unexpected error: {err2:#}"
        );
    }

    #[test]
    fn reference_table_policy_enforces_presets_and_discovers_parent_for_staging_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let staging_dir = data_dir.join(".p3d_staging");
        fs::create_dir_all(&staging_dir).unwrap();

        // Preset without .reference/* fails fast unless --no-reference-join
        let err_missing = validate_reference_join_policy(
            ReferenceJoinPolicy::Enabled {
                explicit_speclist: None,
                explicit_uniprot_dat: None,
                preset: Some(ProvenancePreset::UniProtSwissProt),
            },
            &data_dir,
        )
        .unwrap_err();
        assert!(
            err_missing.to_string().contains("--dataset reference"),
            "unexpected error: {err_missing:#}"
        );

        // Standalone (preset = None) without .reference/* succeeds cleanly
        let standalone = validate_reference_join_policy(
            ReferenceJoinPolicy::Enabled {
                explicit_speclist: None,
                explicit_uniprot_dat: None,
                preset: None,
            },
            &data_dir,
        )
        .unwrap();
        assert_eq!(standalone, ValidatedReferencePaths::default());

        // Populate data/.reference/* and verify both data_dir and data/.p3d_staging discover them
        let ref_dir = data_dir.join(".reference");
        fs::create_dir_all(&ref_dir).unwrap();
        let spec_path = ref_dir.join("speclist.txt");
        let dat_path = ref_dir.join("uniprot_sprot.dat");
        fs::write(&spec_path, b"HUMAN E 9606: N=Homo sapiens\n").unwrap();
        fs::write(&dat_path, b"ID   HBA_HUMAN\n//\n").unwrap();

        let from_staging = validate_reference_join_policy(
            ReferenceJoinPolicy::Enabled {
                explicit_speclist: None,
                explicit_uniprot_dat: None,
                preset: None,
            },
            &staging_dir,
        )
        .unwrap();
        assert_eq!(from_staging.speclist.as_deref(), Some(spec_path.as_path()));
        assert_eq!(
            from_staging.uniprot_dat.as_deref(),
            Some(dat_path.as_path())
        );

        // Zero-byte .reference/speclist.txt fails fast even on standalone runs
        fs::write(&spec_path, b"").unwrap();
        let err_zero = validate_reference_join_policy(
            ReferenceJoinPolicy::Enabled {
                explicit_speclist: None,
                explicit_uniprot_dat: None,
                preset: None,
            },
            &staging_dir,
        )
        .unwrap_err();
        assert!(err_zero.to_string().contains("0 bytes"));
    }

    #[test]
    fn stale_companion_p3d_fails_seq_preflight_but_passes_merge_3d_preflight() {
        let dir = tempfile::tempdir().unwrap();
        let cif = dir.path().join("1tst.cif");
        fs::write(&cif, MINIMAL_CIF).unwrap();

        let p3d_path = dir.path().join("structures.p3d");
        ingest_3d_paths(&[cif], &p3d_path, &P3dIngestOptions::default()).unwrap();

        simulate_stale_p3d_p1d_section6(&p3d_path).unwrap();

        // Sequence ingest preflight in same directory rejects the stale companion structures.p3d
        let a3m = dir.path().join("cluster.a3m");
        fs::write(&a3m, b">P1\nMAS\n").unwrap();
        let seq_out = dir.path().join("sprot2503.pvault");
        let seq_inputs = vec![a3m];
        let seq_err = run_seq_ingest_preflight(&SeqIngestPreflightCtx {
            raw_inputs: &seq_inputs,
            format: IngestFormat::A3m,
            clusters_tsv: None,
            ffindex: None,
            output_path: &seq_out,
            explicit_p3d: None,
            preset: None,
            reference_policy: ReferenceJoinPolicy::Disabled,
            headroom_policy: DiskHeadroomPolicy::RetainSource,
        })
        .err()
        .unwrap();
        assert!(
            seq_err.to_string().contains("pvault merge-3d"),
            "unexpected error: {seq_err:#}"
        );

        // Merge-3d preflight rejects aliased --input / --output *before* loading reference tables
        let merge_inputs = vec![p3d_path];
        let alias_err = run_merge_3d_preflight(&Merge3dPreflightCtx {
            input_vaults: &merge_inputs,
            output_path: &merge_inputs[0],
            sifts_uniprot: None,
            sifts_taxonomy: None,
            reference_policy: ReferenceJoinPolicy::Enabled {
                explicit_speclist: Some(Path::new("/nonexistent/speclist.txt")),
                explicit_uniprot_dat: None,
                preset: None,
            },
        })
        .unwrap_err();
        assert!(
            alias_err.to_string().contains("cannot alias --input"),
            "unexpected alias error: {alias_err:#}"
        );

        // Merge-3d preflight accepts the stale-Section-6 structures.p3d for staged zero-redecode upgrade
        let merge_out = dir.path().join("structures_new.p3d");
        run_merge_3d_preflight(&Merge3dPreflightCtx {
            input_vaults: &merge_inputs,
            output_path: &merge_out,
            sifts_uniprot: None,
            sifts_taxonomy: None,
            reference_policy: ReferenceJoinPolicy::Disabled,
        })
        .unwrap();
    }

    #[test]
    fn empty_structure_directory_fails_structure_ingest_preflight() {
        let dir = tempfile::tempdir().unwrap();
        let empty_wwpdb = dir.path().join("wwpdb_mmcif");
        fs::create_dir_all(empty_wwpdb.join("ab")).unwrap();
        let inputs = vec![empty_wwpdb];
        let out = dir.path().join("wwpdb.p3d");
        let err = run_structure_ingest_preflight(&StructureIngestPreflightCtx {
            raw_inputs: &inputs,
            output_path: &out,
            sifts_uniprot: None,
            sifts_taxonomy: None,
            preset: Some(ProvenancePreset::WwPdb),
            reference_policy: ReferenceJoinPolicy::Disabled,
        })
        .unwrap_err();
        assert!(err.to_string().contains("contains no .cif/.mmcif/.pdb"));
    }
}
