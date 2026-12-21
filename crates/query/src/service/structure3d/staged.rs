//! In-Memory Staged 3D Structure Bundles, OSS `StagedStructureResolver` Trait, and Bounded Local
//! Workspace `.pdb`/`.cif` File Loader (`pvault_query::service::structure3d::staged`).
//!
//! Architecture & Invariants:
//! - `INV-SPLIT-DAG-1`: The `StagedStructureResolver` trait lives in inner OSS `pvault-query` so
//!   `pvault-audit` and `pvault-mcp` resolve tenant-scoped `@s_<16-hex>[#<chain>]` handles without
//!   any upward dependency on external HTTP server hosts.
//! - `INV-STAGED-STRUCT-TENANT-BOUND-4`: `StagedStructureBundle::estimated_heap_bytes()` accounts
//!   for both eager buffers and a deterministic per-residue allowance (`LAZY_CACHE_BYTES_PER_RESIDUE`)
//!   covering `PrecomputedCluster3d`'s lazy `OnceLock` caches (`dssp_cache`, `disorder_contacts_cache`).
//! - `INV-PARENT-ZERO-FALLTHROUGH-1`: `looks_like_local_structure_path` distinguishes local
//!   filesystem paths (with optional `#<chain>` suffix) from vault domain-slice accessions
//!   (`<acc>/<start>-<end>`).

use crate::service::discovery::{PrecomputedCluster3d, SameFrameBundleId};
use pvault_3d::pdb_ingest::{
    MAX_INLINE_STRUCTURE_BYTES, ParsedInlineChain, ParsedInlineStructure, StructureInputFormat,
    is_valid_chain_selector, looks_like_inline_structure_text, split_structure_chain_suffix,
};
pub use pvault_3d::pdb_ingest::{
    StagedStructureRef, looks_like_staged_structure_handle, parse_staged_structure_ref,
};
use pvault_core::types::{Residue, State3Di, StructureSource};
use pvault_storage::p3d::has_structure_file_extension;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

/// Conservative deterministic per-residue heap allowance (`64 B/residue`) covering
/// `PrecomputedCluster3d`'s lazily initialized `OnceLock` caches (`dssp_cache` +
/// `disorder_contacts_cache`) so `StagedStructureStore` per-tenant and global memory ceilings remain
/// strictly conserved after downstream audits (`INV-STAGED-STRUCT-TENANT-BOUND-4`).
pub const LAZY_CACHE_BYTES_PER_RESIDUE: usize = 64;

/// Maximum length of the human-readable `sequence_preview` stored per staged chain.
pub const STAGED_SEQUENCE_PREVIEW_LEN: usize = 32;

/// Compact parsed polypeptide chain held inside a [`StagedStructureBundle`].
pub struct StagedChainEntry {
    pub chain_id: String,
    pub accession: String,
    pub seq_len: u16,
    pub sequence_preview: String,
    pub mean_plddt: Option<u8>,
    pub mean_b_factor: Option<f32>,
    pub resolution_angstroms: Option<f32>,
    pub source: StructureSource,
    pub precomputed_3d: Arc<PrecomputedCluster3d>,
    pub states_3di: Arc<[State3Di]>,
}

impl StagedChainEntry {
    fn from_chain_and_precomputed(
        chain: &ParsedInlineChain,
        precomputed_3d: Arc<PrecomputedCluster3d>,
    ) -> Self {
        let seq_len = u16::try_from(chain.residues.len()).unwrap_or(u16::MAX);
        let preview_len = chain.residues.len().min(STAGED_SEQUENCE_PREVIEW_LEN);
        let sequence_preview: String = chain.residues[..preview_len]
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let states_3di: Arc<[State3Di]> = Arc::from(chain.states_3di.as_slice());
        Self {
            chain_id: chain.chain_label.clone(),
            accession: chain.accession.clone(),
            seq_len,
            sequence_preview,
            mean_plddt: chain.mean_plddt,
            mean_b_factor: chain.mean_b_factor,
            resolution_angstroms: chain.resolution_angstroms,
            source: chain.source,
            precomputed_3d,
            states_3di,
        }
    }

    /// Builds a compact [`StagedChainEntry`] from a parsed inline chain (retaining zero raw text).
    #[must_use]
    pub fn from_parsed_inline(chain: &ParsedInlineChain) -> Self {
        let precomputed_3d = Arc::new(PrecomputedCluster3d::from_inline_chain(chain));
        Self::from_chain_and_precomputed(chain, precomputed_3d)
    }

    /// Deterministic upper-bound heap footprint of this staged chain including lazy `OnceLock`
    /// audit caches and any attached multi-chain same-frame oligomer partner context
    /// (`INV-STAGED-STRUCT-TENANT-BOUND-4`).
    #[must_use]
    pub fn estimated_heap_bytes(&self) -> usize {
        let n = self.precomputed_3d.atoms0.len();
        let eager_per_res = core::mem::size_of::<pvault_3d::nerf::BackboneResidueAtoms>()
            + core::mem::size_of::<Residue>() * 2
            + core::mem::size_of::<State3Di>() * 2
            + 32; // torsion frame + quality + anchors
        let oligomer_bytes = self
            .precomputed_3d
            .inline_oligomer_context()
            .map_or(0, |ctx| {
                let mask_b = ctx.interface_mask.as_ref().map_or(0, Vec::len);
                let contacts_b = ctx.interface_contacts.as_ref().map_or(0, |c| {
                    c.len().saturating_mul(core::mem::size_of::<
                        Option<(pvault_core::epistasis::SmallAsciiTag, u16)>,
                    >())
                });
                let partner_b = ctx.partner_context.as_ref().map_or(0, |p| {
                    let pn = p.atoms.len();
                    pn.saturating_mul(
                        core::mem::size_of::<pvault_3d::nerf::BackboneResidueAtoms>()
                            + core::mem::size_of::<Residue>()
                            + core::mem::size_of::<u16>() * 2
                            + usize::from(p.membrane_labels.is_some()),
                    )
                    .saturating_add(
                        p.partner_gap_runs
                            .len()
                            .saturating_mul(core::mem::size_of::<pvault_3d::nerf::PolymerGapRun>()),
                    )
                });
                core::mem::size_of::<crate::service::structure3d::Pv3dAsm2OligomerContext>()
                    .saturating_add(mask_b)
                    .saturating_add(contacts_b)
                    .saturating_add(partner_b)
            });
        let bundle_id_bytes = self
            .precomputed_3d
            .same_frame_bundle()
            .map_or(0, |b| b.chain_label.capacity());
        let fixed = core::mem::size_of::<Self>()
            + core::mem::size_of::<PrecomputedCluster3d>()
            + self.chain_id.capacity()
            + self.accession.capacity()
            + self.sequence_preview.capacity()
            + self
                .precomputed_3d
                .resolved_3d
                .cofactor_contact_positions
                .len()
                * 2
            + self.precomputed_3d.resolved_3d.bound_cofactors.len() * 4
            + oligomer_bytes
            + bundle_id_bytes;
        fixed.saturating_add(n.saturating_mul(eager_per_res + LAZY_CACHE_BYTES_PER_RESIDUE))
    }
}

/// Compact multi-chain structure bundle stored in a tenant-isolated `StagedStructureStore`
/// (retaining zero raw multi-MB `.pdb`/`.cif` text).
pub struct StagedStructureBundle {
    pub format: StructureInputFormat,
    pub chains: Vec<StagedChainEntry>,
}

impl StagedStructureBundle {
    /// Converts a parsed inline structure into a compact [`StagedStructureBundle`], attaching
    /// same-frame multi-chain partner context and bundle identity when `parsed.chains.len() > 1`
    /// (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`, `INV-MONOMER-ZERO-OVERHEAD-4`).
    #[must_use]
    pub fn from_parsed_inline(parsed: &ParsedInlineStructure) -> Self {
        let chains = if parsed.chains.len() <= 1 {
            parsed
                .chains
                .iter()
                .map(StagedChainEntry::from_parsed_inline)
                .collect()
        } else {
            let bundle_id = SameFrameBundleId::from_parsed_inline_structure(parsed);
            parsed
                .chains
                .iter()
                .enumerate()
                .filter_map(|(idx, chain)| {
                    let precomputed_3d =
                        Arc::new(PrecomputedCluster3d::from_inline_chain_in_bundle(
                            &parsed.chains,
                            idx,
                            bundle_id,
                        )?);
                    Some(StagedChainEntry::from_chain_and_precomputed(
                        chain,
                        precomputed_3d,
                    ))
                })
                .collect()
        };
        Self {
            format: parsed.format,
            chains,
        }
    }

    /// Returns a comma-separated list of available chain labels for fail-closed diagnostics.
    #[must_use]
    pub fn available_chain_labels(&self) -> String {
        self.chains
            .iter()
            .map(|c| c.chain_id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Selects a single chain by optional `chain_id` (exact case-sensitive match first, then
    /// unambiguous case-insensitive match), failing closed listing available chains when missing.
    pub fn select_chain(&self, chain_id: Option<&str>) -> anyhow::Result<&StagedChainEntry> {
        let Some(req) = chain_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return self.chains.first().ok_or_else(|| {
                anyhow::anyhow!("Staged structure contains no valid polypeptide chains")
            });
        };
        if let Some(exact) = self.chains.iter().find(|c| c.chain_id == req) {
            return Ok(exact);
        }
        let mut ci_matches = self
            .chains
            .iter()
            .filter(|c| c.chain_id.eq_ignore_ascii_case(req));
        if let Some(first) = ci_matches.next()
            && ci_matches.next().is_none()
        {
            return Ok(first);
        }
        anyhow::bail!(
            "Chain '{}' not found in staged structure (available chains: [{}])",
            req,
            self.available_chain_labels()
        )
    }

    /// Total conservative heap footprint of this staged bundle including lazy `OnceLock` caches.
    #[must_use]
    pub fn estimated_heap_bytes(&self) -> usize {
        core::mem::size_of::<Self>().saturating_add(self.chains.iter().fold(0usize, |acc, c| {
            acc.saturating_add(c.estimated_heap_bytes())
        }))
    }
}

/// Clean OSS trait injected by HTTP hosts to resolve tenant-isolated
/// `@s_<16-hex>` staged structure handles inside `pvault-query`, `pvault-audit`, and `pvault-mcp`
/// with zero upward crate dependency (`INV-SPLIT-DAG-1`, `INV-STAGED-STRUCT-TENANT-BOUND-4`).
pub trait StagedStructureResolver: Send + Sync {
    /// Resolves a canonical 19-byte `@s_<16-lowercase-hex>` handle strictly within the caller's
    /// tenant scope, returning `Err` if unknown, expired, or owned by another tenant.
    fn resolve_staged_structure(&self, handle: &str) -> anyhow::Result<Arc<StagedStructureBundle>>;
}

/// Merges an explicit chain selector parameter (`parent_chain` / `query_chain` / `--chain`) with
/// an optional `#<chain>` suffix parsed from a path or `@s_<16-hex>#<chain>` handle, failing
/// closed if both are provided and unequal or if either is syntactically invalid.
pub fn merge_chain_selectors<'a>(
    explicit: Option<&'a str>,
    suffix: Option<&'a str>,
) -> anyhow::Result<Option<&'a str>> {
    let clean_explicit = explicit.map(str::trim).filter(|s| !s.is_empty());
    let clean_suffix = suffix.map(str::trim).filter(|s| !s.is_empty());
    if let Some(ch) = clean_explicit
        && !is_valid_chain_selector(ch)
    {
        anyhow::bail!(
            "Invalid chain selector '{ch}'; expected 1..=16 ASCII [A-Za-z0-9_-] characters"
        );
    }
    if let Some(ch) = clean_suffix
        && !is_valid_chain_selector(ch)
    {
        anyhow::bail!(
            "Invalid chain selector '#{ch}'; expected 1..=16 ASCII [A-Za-z0-9_-] characters"
        );
    }
    match (clean_explicit, clean_suffix) {
        (Some(a), Some(b)) if !a.eq_ignore_ascii_case(b) => {
            anyhow::bail!(
                "Conflicting chain selectors: explicit chain '{a}' conflicts with '#{b}' suffix"
            )
        }
        (Some(a), _) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

/// Returns `true` iff `s` is a vault domain-slice accession (`<acc>/<start>-<end>` with a single
/// `/` and positive `u16` endpoints, where `<acc>` does not end in a structure file extension).
#[must_use]
pub fn is_vault_domain_slice_token(s: &str) -> bool {
    let Some((prefix, range_str)) = s.rsplit_once('/') else {
        return false;
    };
    if prefix.is_empty()
        || prefix.contains('/')
        || prefix.contains('\\')
        || has_structure_file_extension(prefix)
    {
        return false;
    }
    range_str.split_once('-').is_some_and(|(start, end)| {
        start.parse::<u16>().is_ok_and(|v| v > 0) && end.parse::<u16>().is_ok_and(|v| v > 0)
    })
}

/// Returns `true` iff `raw` lexically denotes a local `.pdb`/`.cif`/`.mmcif`/`.ent[.gz]` file
/// path (with optional `#<chain>` suffix) or contains filesystem path separators (`/` or `\`,
/// excluding vault domain-slice `<acc>/<start>-<end>` syntax) (`INV-PARENT-ZERO-FALLTHROUGH-1`).
#[must_use]
pub fn looks_like_local_structure_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('>')
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || looks_like_staged_structure_handle(trimmed)
        || looks_like_inline_structure_text(trimmed)
    {
        return false;
    }
    let (path_part, _) = split_structure_chain_suffix(trimmed);
    if has_structure_file_extension(path_part) {
        return true;
    }
    if path_part.contains('\\') {
        return true;
    }
    path_part.contains('/') && !is_vault_domain_slice_token(path_part)
}

/// Loaded local workspace `.pdb`/`.cif` file payload returned by [`read_local_structure_file_bounded`].
#[derive(Clone, Debug)]
pub struct LoadedLocalStructure {
    pub text: String,
    pub chain_suffix: Option<String>,
    pub display_path: String,
}

/// Reads a local `.pdb`/`.cif`/`.mmcif`/`.ent` (optionally `.gz`-compressed) file with optional
/// `#<chain>` suffix, enforcing `MAX_INLINE_STRUCTURE_BYTES` (`4 MiB`) on both raw and
/// decompressed streams, UTF-8 validation, and fail-closed missing-file diagnostics
/// (`INV-PARENT-ZERO-FALLTHROUGH-1`).
pub fn read_local_structure_file_bounded(
    raw_with_optional_chain: &str,
) -> anyhow::Result<LoadedLocalStructure> {
    let trimmed = raw_with_optional_chain.trim();
    let (path_str, chain_suffix) = split_structure_chain_suffix(trimmed);
    if let Some(ch) = chain_suffix
        && !is_valid_chain_selector(ch)
    {
        anyhow::bail!(
            "Invalid chain selector '#{ch}' on local structure path '{trimmed}'; expected 1..=16 ASCII [A-Za-z0-9_-] characters"
        );
    }
    let path = Path::new(path_str);
    if !path.is_file() {
        let stem_hint = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map_or_default(|s| format!(" (if you meant a .p3d archive accession, pass e.g. '{s}_A' or '1QYS_A' without a file extension)"));
        anyhow::bail!(
            "Local structure file '{}' not found on disk{stem_hint}",
            path.display()
        );
    }
    let max_bytes = MAX_INLINE_STRUCTURE_BYTES;
    let file = std::fs::File::open(path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to open local structure file '{}': {e}",
            path.display()
        )
    })?;
    let mut reader = BufReader::new(file);
    let header_peek = reader.fill_buf()?;
    let is_gz = (header_peek.len() >= 2 && header_peek[0] == 0x1f && header_peek[1] == 0x8b)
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
            "Local structure file '{}' exceeds MAX_INLINE_STRUCTURE_BYTES ({max_bytes} B / 4 MiB)",
            path.display()
        );
    }
    let text = String::from_utf8(buf).map_err(|_| {
        anyhow::anyhow!(
            "Local structure file '{}' is not valid UTF-8 (.pdb or .cif coordinate text expected)",
            path.display()
        )
    })?;
    Ok(LoadedLocalStructure {
        text,
        chain_suffix: chain_suffix.map(str::to_owned),
        display_path: path.display().to_string(),
    })
}
