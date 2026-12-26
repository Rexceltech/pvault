//! NCBI Taxdump & `MMseqs2` Taxonomy Builder (`pvault_storage::taxonomy::builder`).

use super::format::{
    PVTAX_HEADER_CRC_BYTES, PVTAX_MAGIC, PVTAX_SECTION0_BYTES, PVTAX_VERSION, ParsedTaxNode,
    RawCladeNode, RawPvtaxHeader, RawPvtaxSkBitmapEntry, RawPvtaxVaultSkDirEntry, RawTaxNodeEntry,
    TaxPvtaxBuildStats, TaxRankKind, TaxonomyInputSource, align_up_64, cmp_ascii_case_insensitive,
    map_readonly_file,
};
use super::reader::TaxPvtaxView;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use crc32c::crc32c;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::provenance::{
    BiologicalContentDigest, DatasetProvenance, OwnedInputArtifact, OwnedInputLineageTopology,
    ProvenancePreset, RawProvenanceBlock,
};

use crate::format::IntegrityPolicy;
use crate::metadata::MetadataIndex;
use roaring::RoaringBitmap;

/// Persists `.pvtax` bytes atomically via a unique sibling `.tmp_<name>.<rand>` file,
/// `sync_data()`, `persist()` (`rename(2)`), and parent directory `fsync`.
fn write_atomic_pvtax(target_path: &Path, bytes: &[u8]) -> Result<()> {
    let parent_dir = match target_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tax.pvtax");
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".tmp_{file_name}."))
        .tempfile_in(parent_dir)
        .with_context(|| {
            format!(
                "Failed to create staging temp file in {}",
                parent_dir.display()
            )
        })?;
    {
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, tmp.as_file_mut());
        writer.write_all(bytes)?;
        writer.flush()?;
    }
    tmp.as_file().sync_data()?;
    tmp.persist(target_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to atomically swap {} -> {}: {}",
            e.file.path().display(),
            target_path.display(),
            e.error
        )
    })?;
    crate::spool::sync_parent_dir(target_path);
    Ok(())
}

/// Builder that compiles an [`TaxonomyInputSource`] into a 64-byte-aligned `.pvtax` file (`RM-89`).
pub struct TaxPvtaxBuilder;

impl TaxPvtaxBuilder {
    /// Compiles `source` into `output_path` with embedded Section 0 `ProvenancePreset::NcbiTaxonomy`
    /// and auto-discovered sibling `*.pvault` Section 5 superkingdom bitmaps.
    ///
    /// Writes atomically via a sibling `.tmp_<name>` file and renames onto `output_path`.
    ///
    /// # Errors
    /// Returns an error if the input taxonomy source is malformed or cannot be written.
    pub fn build_to_file(
        source: &TaxonomyInputSource,
        output_path: &Path,
        release_version: &str,
    ) -> Result<TaxPvtaxBuildStats> {
        let discovered = Self::discover_sibling_pvault_paths(output_path);
        Self::build_to_file_with_vaults(source, output_path, release_version, &discovered)
    }

    /// Compiles `source` into `output_path` with explicit `.pvault` paths for Section 5
    /// (`VaultSuperkingdomBitmaps`). If `explicit_vaults` is empty, auto-discovers `*.pvault` files
    /// in `output_path.parent()`.
    ///
    /// # Errors
    /// Returns an error if the input taxonomy source is malformed or cannot be written.
    pub fn build_to_file_with_vaults(
        source: &TaxonomyInputSource,
        output_path: &Path,
        release_version: &str,
        explicit_vaults: &[PathBuf],
    ) -> Result<TaxPvtaxBuildStats> {
        let vault_paths = if explicit_vaults.is_empty() {
            Self::discover_sibling_pvault_paths(output_path)
        } else {
            explicit_vaults.to_vec()
        };
        let (nodes, merged_lookup, max_tax_id, artifact) = match source {
            TaxonomyInputSource::MmseqsBinaryDump(p) => Self::parse_mmseqs_binary(p)?,
            TaxonomyInputSource::NcbiTaxdumpDir(p) => Self::parse_ncbi_taxdump_dir(p)?,
            TaxonomyInputSource::NcbiTaxdumpTarGz(p) => Self::parse_ncbi_taxdump_tar_gz(p)?,
        };
        let bytes = Self::compile_bytes(
            &nodes,
            &merged_lookup,
            max_tax_id,
            release_version,
            artifact,
            &vault_paths,
        )?;
        write_atomic_pvtax(output_path, &bytes)?;
        let view = TaxPvtaxView::open(output_path, IntegrityPolicy::VerifyAllCrc32c)?;
        Ok(TaxPvtaxBuildStats {
            num_nodes: view.num_nodes(),
            num_internal_clades: view.num_internal_clades(),
            max_tax_id: view.max_tax_id(),
            num_vault_superkingdom_tables: view.num_vault_superkingdom_tables(),
            total_bytes: bytes.len() as u64,
        })
    }

    /// Rebuilds Section 5 (`VaultSuperkingdomBitmaps`) of an existing `PVTAX10` v2 `.pvtax` file
    /// across `explicit_vaults` (or auto-discovered sibling `*.pvault` files when empty) while
    /// preserving Section 0 (`RawProvenanceBlock`) and Sections 1–4 (`InternalCladeTable`,
    /// `TaxNodeTable`, `TaxIdLookupTable`, `ScientificNameCsr`) and `euler_tour_crc32c` byte-for-byte
    /// (`INV-PVTAX-DFS-IMMUTABLE-REFRESH`).
    ///
    /// Writes atomically via a sibling `.tmp_<name>` file and renames onto `pvtax_path`.
    ///
    /// # Errors
    /// Returns an error if `pvtax_path` cannot be opened/validated or if writing the refreshed file fails.
    pub fn refresh_vault_superkingdom_tables(
        pvtax_path: &Path,
        explicit_vaults: &[PathBuf],
    ) -> Result<TaxPvtaxBuildStats> {
        let vault_paths = if explicit_vaults.is_empty() {
            Self::discover_sibling_pvault_paths(pvtax_path)
        } else {
            explicit_vaults.to_vec()
        };
        let existing_view = TaxPvtaxView::open(pvtax_path, IntegrityPolicy::VerifyAllCrc32c)?;
        let existing_bytes = existing_view.backing.as_bytes();
        let mut hdr = existing_view.header;
        let max_tax_id = existing_view.max_tax_id();

        let lookup: Vec<u32> = existing_view
            .raw_lookup()
            .iter()
            .map(|&v| u32::from_le(v))
            .collect();
        let superkingdom_by_node: Vec<u32> = existing_view
            .raw_nodes()
            .iter()
            .map(|n| u32::from_le(n.superkingdom_tax_id_le))
            .collect();

        let (sec5_bytes, num_vault_sk_tables) = Self::build_sec5_vault_superkingdom_bytes(
            &vault_paths,
            &lookup,
            &superkingdom_by_node,
            max_tax_id,
        )?;
        let sec4_off = usize::try_from(u64::from_le(hdr.sec4_names_offset))
            .context("sec4_names_offset overflow")?;
        let sec4_len =
            usize::try_from(u64::from_le(hdr.sec4_names_len)).context("sec4_names_len overflow")?;
        let sec5_off = align_up_64(
            sec4_off
                .checked_add(sec4_len)
                .context("sec5_off overflow")?,
        );
        ensure!(
            sec5_off <= existing_bytes.len(),
            ".pvtax Section 4 end {sec5_off} exceeds file length {}",
            existing_bytes.len()
        );

        let sec5_slice = &sec5_bytes[..];
        let sec5_crc = if sec5_slice.is_empty() {
            0
        } else {
            crc32c(sec5_slice)
        };
        let sec5_off_div64 = if sec5_slice.is_empty() {
            0u32
        } else {
            u32::try_from(sec5_off / 64).context("sec5_off_div64 overflow")?
        };
        let sec5_len_u32 = u32::try_from(sec5_slice.len()).context("sec5_len overflow")?;
        let total_len = align_up_64(sec5_off + sec5_slice.len());

        hdr.num_vault_sk_tables = num_vault_sk_tables.to_le();
        hdr.sec5_vault_sk_offset_div64 = sec5_off_div64.to_le();
        hdr.sec5_vault_sk_len = sec5_len_u32.to_le();
        hdr.sec5_vault_sk_crc32c = sec5_crc.to_le();
        hdr.header_crc32c = 0;
        let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c(&hdr_bytes_pre[..PVTAX_HEADER_CRC_BYTES]).to_le();

        let mut out = vec![0u8; total_len];
        out[..sec5_off].copy_from_slice(&existing_bytes[..sec5_off]);
        out[..128].copy_from_slice(bytemuck::bytes_of(&hdr));
        if !sec5_slice.is_empty() {
            out[sec5_off..sec5_off + sec5_slice.len()].copy_from_slice(sec5_slice);
        }
        drop(existing_view);

        write_atomic_pvtax(pvtax_path, &out)?;
        let refreshed_view = TaxPvtaxView::open(pvtax_path, IntegrityPolicy::VerifyAllCrc32c)?;
        Ok(TaxPvtaxBuildStats {
            num_nodes: refreshed_view.num_nodes(),
            num_internal_clades: refreshed_view.num_internal_clades(),
            max_tax_id: refreshed_view.max_tax_id(),
            num_vault_superkingdom_tables: refreshed_view.num_vault_superkingdom_tables(),
            total_bytes: out.len() as u64,
        })
    }

    fn discover_sibling_pvault_paths(output_path: &Path) -> Vec<PathBuf> {
        let Some(parent_dir) = output_path.parent() else {
            return Vec::new();
        };
        let dir = if parent_dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent_dir
        };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut paths = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pvault"))
                && !path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.starts_with('.'))
            {
                paths.push(path);
            }
        }
        paths.sort();
        paths
    }

    /// Compiles `source` directly into an in-memory `.pvtax` buffer (useful for unit tests).
    ///
    /// # Errors
    /// Returns an error if the input source cannot be parsed.
    pub fn build_to_bytes(
        source: &TaxonomyInputSource,
        release_version: &str,
    ) -> Result<Arc<[u8]>> {
        let (nodes, merged_lookup, max_tax_id, artifact) = match source {
            TaxonomyInputSource::MmseqsBinaryDump(p) => Self::parse_mmseqs_binary(p)?,
            TaxonomyInputSource::NcbiTaxdumpDir(p) => Self::parse_ncbi_taxdump_dir(p)?,
            TaxonomyInputSource::NcbiTaxdumpTarGz(p) => Self::parse_ncbi_taxdump_tar_gz(p)?,
        };
        let bytes = Self::compile_bytes(
            &nodes,
            &merged_lookup,
            max_tax_id,
            release_version,
            artifact,
            &[],
        )?;
        Ok(Arc::from(bytes))
    }

    fn parse_mmseqs_binary(
        path: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open MMseqs2 taxonomy dump {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(
            file_len >= 32,
            "MMseqs2 taxonomy dump {} is too small ({} B)",
            path.display(),
            file_len
        );
        let mmap = map_readonly_file(&file)?;
        let bytes = &mmap[..];
        let layout = MmseqsTaxDumpLayout::parse(bytes, path)?;
        let str_data = &bytes[layout.off_str_data..layout.off_str_data + layout.byte_cap];
        let str_offsets_bytes = &bytes[layout.off_str_offsets..layout.end_str_offsets];

        let read_cstr = |idx: usize| -> Result<&str> {
            ensure!(
                idx < layout.entry_count,
                "StringBlock index {idx} out of bounds ({})",
                layout.entry_count
            );
            let off_pos = idx * 4;
            let str_off = u32::from_le_bytes([
                str_offsets_bytes[off_pos],
                str_offsets_bytes[off_pos + 1],
                str_offsets_bytes[off_pos + 2],
                str_offsets_bytes[off_pos + 3],
            ]) as usize;
            ensure!(
                str_off < str_data.len(),
                "StringBlock offset {str_off} out of bounds"
            );
            let tail = &str_data[str_off..];
            let nul_pos = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            std::str::from_utf8(&tail[..nul_pos]).context("Invalid UTF-8 in MMseqs2 StringBlock")
        };

        let mut parsed_nodes = Vec::with_capacity(layout.n_nodes);
        for i in 0..layout.n_nodes {
            let p = layout.off_nodes + i * 32;
            let tax_id_i32 =
                i32::from_le_bytes([bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]]);
            let parent_i32 =
                i32::from_le_bytes([bytes[p + 8], bytes[p + 9], bytes[p + 10], bytes[p + 11]]);
            let rank_idx = usize::try_from(u64::from_le_bytes([
                bytes[p + 16],
                bytes[p + 17],
                bytes[p + 18],
                bytes[p + 19],
                bytes[p + 20],
                bytes[p + 21],
                bytes[p + 22],
                bytes[p + 23],
            ]))
            .context("rank_idx overflow")?;
            let name_idx = usize::try_from(u64::from_le_bytes([
                bytes[p + 24],
                bytes[p + 25],
                bytes[p + 26],
                bytes[p + 27],
                bytes[p + 28],
                bytes[p + 29],
                bytes[p + 30],
                bytes[p + 31],
            ]))
            .context("name_idx overflow")?;
            let tax_id = u32::try_from(tax_id_i32).unwrap_or(0);
            let parent_tax_id = u32::try_from(parent_i32).unwrap_or(tax_id);
            let rank_str = read_cstr(rank_idx)?;
            let sci_name = read_cstr(name_idx)?;
            parsed_nodes.push(ParsedTaxNode {
                tax_id,
                parent_tax_id,
                rank: TaxRankKind::from_rank_str(rank_str),
                scientific_name: sci_name.to_string(),
            });
        }

        let mut lookup = vec![0u32; layout.d_len];
        let d_slice = &bytes[layout.off_d..layout.off_d + layout.d_bytes];
        for (tid, slot) in lookup.iter_mut().enumerate() {
            let pos = tid * 4;
            let idx = i32::from_le_bytes([
                d_slice[pos],
                d_slice[pos + 1],
                d_slice[pos + 2],
                d_slice[pos + 3],
            ]);
            if let Ok(idx_u32) = u32::try_from(idx)
                && (idx_u32 as usize) < layout.n_nodes
            {
                *slot = idx_u32 + 1;
            }
        }

        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("taxonomy");
        let head_digest = Sha256Hasher::digest(&bytes[..bytes.len().min(65536)]);
        let artifact = OwnedInputArtifact::new(file_name, file_len, Some(head_digest));
        Ok((parsed_nodes, lookup, layout.max_tax_id, artifact))
    }

    fn parse_ncbi_names_dmp<R: BufRead>(
        reader: R,
    ) -> Result<std::collections::HashMap<u32, String>> {
        let mut sci_names = std::collections::HashMap::<u32, String>::new();
        for line in reader.lines() {
            let line = line?;
            let mut parts = line.split('|').map(str::trim);
            let Some(tid_str) = parts.next() else {
                continue;
            };
            let Some(name_txt) = parts.next() else {
                continue;
            };
            let _unique = parts.next();
            let Some(name_class) = parts.next() else {
                continue;
            };
            if name_class == "scientific name"
                && let Ok(tid) = tid_str.parse::<u32>()
            {
                sci_names.insert(tid, name_txt.to_string());
            }
        }
        Ok(sci_names)
    }

    fn parse_ncbi_taxdump_readers<R1: BufRead, R2: BufRead, R3: BufRead>(
        source_label: &Path,
        nodes_reader: R1,
        names_reader: R2,
        merged_reader: Option<R3>,
        artifact: OwnedInputArtifact,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let mut sci_names = Self::parse_ncbi_names_dmp(names_reader)?;
        let mut nodes = Vec::<ParsedTaxNode>::new();
        let mut max_tax_id = 0u32;
        for line in nodes_reader.lines() {
            let line = line?;
            let mut parts = line.split('|').map(str::trim);
            let Some(tid_str) = parts.next() else {
                continue;
            };
            let Some(parent_str) = parts.next() else {
                continue;
            };
            let Some(rank_str) = parts.next() else {
                continue;
            };
            let Ok(tax_id) = tid_str.parse::<u32>() else {
                continue;
            };
            let parent_tax_id = parent_str.parse::<u32>().unwrap_or(tax_id);
            max_tax_id = max_tax_id.max(tax_id);
            let scientific_name = sci_names
                .remove(&tax_id)
                .unwrap_or_else(|| format!("Taxon {tax_id}"));
            nodes.push(ParsedTaxNode {
                tax_id,
                parent_tax_id,
                rank: TaxRankKind::from_rank_str(rank_str),
                scientific_name,
            });
        }
        ensure!(
            !nodes.is_empty(),
            "No taxonomy nodes parsed from {}",
            source_label.display()
        );

        let mut merged_pairs = Vec::<(u32, u32)>::new();
        if let Some(m_reader) = merged_reader {
            for line in m_reader.lines() {
                let line = line?;
                let mut parts = line.split('|').map(str::trim);
                if let (Some(old_s), Some(new_s)) = (parts.next(), parts.next())
                    && let (Ok(old_id), Ok(new_id)) = (old_s.parse::<u32>(), new_s.parse::<u32>())
                {
                    max_tax_id = max_tax_id.max(old_id).max(new_id);
                    merged_pairs.push((old_id, new_id));
                }
            }
        }

        let mut lookup = vec![0u32; (max_tax_id as usize) + 1];
        for (idx, n) in nodes.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < nodes.len() <= u32::MAX - 1"
            )]
            {
                lookup[n.tax_id as usize] = (idx as u32) + 1;
            }
        }
        for (old_id, new_id) in merged_pairs {
            let target = lookup.get(new_id as usize).copied().unwrap_or(0);
            if target != 0 {
                lookup[old_id as usize] = target;
            }
        }
        Ok((nodes, lookup, max_tax_id, artifact))
    }

    fn parse_ncbi_taxdump_dir(
        dir: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let nodes_path = dir.join("nodes.dmp");
        let names_path = dir.join("names.dmp");
        let merged_path = dir.join("merged.dmp");
        ensure!(
            nodes_path.is_file() && names_path.is_file(),
            "NCBI taxdump directory {} must contain nodes.dmp and names.dmp",
            dir.display()
        );
        let nodes_len = std::fs::metadata(&nodes_path)?.len();
        let artifact = OwnedInputArtifact::new("nodes.dmp", nodes_len, None);
        let nodes_reader =
            BufReader::with_capacity(crate::spool::STREAM_BUF_CAPACITY, File::open(&nodes_path)?);
        let names_reader =
            BufReader::with_capacity(crate::spool::STREAM_BUF_CAPACITY, File::open(&names_path)?);
        let merged_reader = if merged_path.is_file() {
            Some(BufReader::with_capacity(
                crate::spool::STREAM_BUF_CAPACITY,
                File::open(&merged_path)?,
            ))
        } else {
            None
        };
        Self::parse_ncbi_taxdump_readers(dir, nodes_reader, names_reader, merged_reader, artifact)
    }

    fn parse_ncbi_taxdump_tar_gz(
        tar_gz_path: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        use std::io::Read as _;
        let file = File::open(tar_gz_path)
            .with_context(|| format!("Failed to open {}", tar_gz_path.display()))?;
        let file_len = file.metadata()?.len();
        let mut gz = flate2::read::GzDecoder::new(BufReader::with_capacity(
            crate::spool::STREAM_BUF_CAPACITY,
            file,
        ));
        let mut nodes_bytes = Vec::<u8>::new();
        let mut names_bytes = Vec::<u8>::new();
        let mut merged_bytes = Vec::<u8>::new();
        let mut hdr = [0u8; 512];

        loop {
            match gz.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            if hdr.iter().all(|&b| b == 0) {
                continue;
            }
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let entry_name = std::str::from_utf8(&hdr[..name_end]).unwrap_or("");
            let base_name = Path::new(entry_name)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(entry_name);
            let size_end = hdr[124..136]
                .iter()
                .position(|&b| b == 0 || b == b' ')
                .unwrap_or(12);
            let size_str = std::str::from_utf8(&hdr[124..124 + size_end])
                .unwrap_or("0")
                .trim();
            let entry_size = usize::from_str_radix(size_str, 8).unwrap_or(0);
            let padded_size = (entry_size + 511) & !511;

            match base_name {
                "nodes.dmp" => {
                    nodes_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut nodes_bytes)?;
                }
                "names.dmp" => {
                    names_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut names_bytes)?;
                }
                "merged.dmp" => {
                    merged_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut merged_bytes)?;
                }
                _ => {
                    std::io::copy(&mut (&mut gz).take(entry_size as u64), &mut std::io::sink())?;
                }
            }
            let rem_pad = padded_size.saturating_sub(entry_size);
            if rem_pad > 0 {
                std::io::copy(&mut (&mut gz).take(rem_pad as u64), &mut std::io::sink())?;
            }
        }
        ensure!(
            !nodes_bytes.is_empty() && !names_bytes.is_empty(),
            "Archive {} is missing nodes.dmp or names.dmp",
            tar_gz_path.display()
        );
        let file_name = tar_gz_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("taxdump.tar.gz");
        let artifact = OwnedInputArtifact::new(file_name, file_len, None);
        let merged_opt = (!merged_bytes.is_empty()).then(|| std::io::Cursor::new(merged_bytes));
        Self::parse_ncbi_taxdump_readers(
            tar_gz_path,
            std::io::Cursor::new(nodes_bytes),
            std::io::Cursor::new(names_bytes),
            merged_opt,
            artifact,
        )
    }

    fn compute_euler_tour(nodes: &[ParsedTaxNode], lookup: &[u32]) -> Result<EulerTourState> {
        let n_nodes = nodes.len();
        let mut first_child = vec![u32::MAX; n_nodes];
        let mut next_sibling = vec![u32::MAX; n_nodes];
        let mut parent_idx = vec![u32::MAX; n_nodes];
        let mut root_idx = 0usize;

        for (i, node) in nodes.iter().enumerate() {
            if node.tax_id == 1 || node.parent_tax_id == node.tax_id {
                root_idx = i;
            }
        }
        for i in (0..n_nodes).rev() {
            if i == root_idx {
                continue;
            }
            let p_tid = nodes[i].parent_tax_id as usize;
            let p_slot = lookup.get(p_tid).copied().unwrap_or(0);
            let p_idx = if p_slot > 0 && (p_slot as usize - 1) != i {
                (p_slot as usize) - 1
            } else {
                root_idx
            };
            #[expect(clippy::cast_possible_truncation, reason = "n_nodes < 2^24")]
            {
                parent_idx[i] = p_idx as u32;
                next_sibling[i] = first_child[p_idx];
                first_child[p_idx] = i as u32;
            }
        }

        let adj = TaxonomyAdjacency {
            nodes,
            parent_idx: &parent_idx,
            first_child: &first_child,
            next_sibling: &next_sibling,
        };
        let mut tour = EulerTourState::new(n_nodes);
        let mut stack = Vec::<(usize, u32)>::with_capacity(256);

        run_euler_dfs(root_idx, &adj, &mut tour, &mut stack)?;

        for start_u in 0..n_nodes {
            if tour.dfs_start[start_u] != 0 {
                continue;
            }
            run_euler_dfs(start_u, &adj, &mut tour, &mut stack)?;
        }

        for (c_pos, &u) in tour.node_indices_by_clade.iter().enumerate() {
            tour.clade_nodes[c_pos].dfs_end_le = tour.dfs_end[u].to_le();
        }
        Ok(tour)
    }

    fn build_sec4_names_bytes(nodes: &[ParsedTaxNode], tour: &EulerTourState) -> Vec<u8> {
        let n_nodes = nodes.len();
        let mut sec4_bytes = Vec::<u8>::with_capacity(n_nodes * 28);
        sec4_bytes.extend_from_slice(&(n_nodes as u64).to_le_bytes());
        let mut cur_str_off = 0u64;
        for node in nodes {
            sec4_bytes.extend_from_slice(&cur_str_off.to_le_bytes());
            cur_str_off += node.scientific_name.len() as u64;
        }
        sec4_bytes.extend_from_slice(&cur_str_off.to_le_bytes());
        for node in nodes {
            sec4_bytes.extend_from_slice(node.scientific_name.as_bytes());
        }
        while !sec4_bytes.len().is_multiple_of(4) {
            sec4_bytes.push(0);
        }
        #[expect(clippy::cast_possible_truncation, reason = "n_nodes < 2^24")]
        let mut name_order: Vec<u32> = (0..n_nodes as u32).collect();
        name_order.sort_unstable_by(|&a, &b| {
            let ua = a as usize;
            let ub = b as usize;
            let span_a = tour.dfs_end[ua].saturating_sub(tour.dfs_start[ua]);
            let span_b = tour.dfs_end[ub].saturating_sub(tour.dfs_start[ub]);
            cmp_ascii_case_insensitive(&nodes[ua].scientific_name, &nodes[ub].scientific_name)
                .then_with(|| span_b.cmp(&span_a))
                .then_with(|| nodes[ua].tax_id.cmp(&nodes[ub].tax_id))
        });
        for idx in &name_order {
            sec4_bytes.extend_from_slice(&idx.to_le_bytes());
        }
        sec4_bytes
    }

    fn build_sec5_vault_superkingdom_bytes(
        vault_paths: &[PathBuf],
        lookup: &[u32],
        superkingdom_by_node: &[u32],
        max_tax_id: u32,
    ) -> Result<(Vec<u8>, u32)> {
        let mut sec5 = Vec::<u8>::new();
        let mut num_tables = 0u32;
        for vault_path in vault_paths {
            let Some(block_bytes) = Self::build_single_vault_sk_block(
                vault_path,
                lookup,
                superkingdom_by_node,
                max_tax_id,
            )?
            else {
                continue;
            };
            sec5.extend_from_slice(&block_bytes);
            num_tables = num_tables.saturating_add(1);
        }
        Ok((sec5, num_tables))
    }

    fn open_vault_metadata_for_sk_block(vault_path: &Path) -> Option<MetadataIndex> {
        let file = File::open(vault_path).ok()?;
        let mmap_raw = map_readonly_file(&file).ok()?;
        let mmap = Arc::new(mmap_raw);
        let view = crate::format::PinnedIndexView::parse_and_validate(
            &mmap,
            IntegrityPolicy::HeaderOnlyFastOpen,
        )
        .ok()?;
        let meta_desc = view
            .header()
            .descriptor(pvault_core::types::SectionKind::MetadataArena);
        let meta_off = usize::try_from(meta_desc.offset).ok()?;
        let meta_len = usize::try_from(meta_desc.byte_len).ok()?;
        if meta_len == 0 || meta_off.saturating_add(meta_len) > mmap.len() {
            return None;
        }
        let meta_bytes = crate::backend::MmapSliceOwner::slice_bytes(&mmap, meta_off, meta_len);
        let meta = MetadataIndex::from_owned_bytes(meta_bytes).ok()?;
        (meta.tax_count() > 0).then_some(meta)
    }

    fn populate_vault_sk_builders(
        meta: &MetadataIndex,
        slot_by_rank1: &[u8],
        num_slots: usize,
    ) -> Vec<crate::metadata::MonotonicRunBitmap> {
        use roaring::MultiOps;
        let mut builders: Vec<crate::metadata::MonotonicRunBitmap> = (0..num_slots)
            .map(|_| crate::metadata::MonotonicRunBitmap::new())
            .collect();
        if let Some(u16_slice) = meta.seq_tax_u16_raw_slice() {
            for (seq_idx, chunk) in u16_slice.as_chunks::<2>().0.iter().enumerate() {
                let r1 = usize::from(u16::from_le_bytes(*chunk));
                if let Some(&slot) = slot_by_rank1.get(r1)
                    && slot != u8::MAX
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    builders[slot as usize].push_monotonic(seq_idx as u32);
                }
            }
        } else if let Some(u32_slice) = meta.seq_tax_u32_raw_slice() {
            for (seq_idx, chunk) in u32_slice.as_chunks::<4>().0.iter().enumerate() {
                let r1 = u32::from_le_bytes(*chunk) as usize;
                if let Some(&slot) = slot_by_rank1.get(r1)
                    && slot != u8::MAX
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    builders[slot as usize].push_monotonic(seq_idx as u32);
                }
            }
        } else {
            let n_tax = meta.tax_count();
            let mut slot_bms: Vec<Vec<RoaringBitmap>> = vec![Vec::new(); num_slots];
            for rank_idx in 0..n_tax {
                let slot = slot_by_rank1[rank_idx + 1];
                if slot != u8::MAX
                    && let Some(bm) = meta.bitmap_for_tax_rank(rank_idx)
                {
                    slot_bms[slot as usize].push(bm);
                }
            }
            for (slot_idx, bms) in slot_bms.into_iter().enumerate() {
                let merged = match bms.len() {
                    0 => RoaringBitmap::new(),
                    1 => bms.into_iter().next().unwrap_or_default(),
                    _ => bms.union(),
                };
                builders[slot_idx] = crate::metadata::MonotonicRunBitmap::with_bitmap(merged);
            }
        }
        builders
    }

    fn build_single_vault_sk_block(
        vault_path: &Path,
        lookup: &[u32],
        superkingdom_by_node: &[u32],
        max_tax_id: u32,
    ) -> Result<Option<Vec<u8>>> {
        let Some(meta) = Self::open_vault_metadata_for_sk_block(vault_path) else {
            return Ok(None);
        };
        let n_tax = meta.tax_count();
        let mut sk_ids: Vec<u32> = Vec::with_capacity(8);
        let mut slot_by_rank1 = vec![u8::MAX; n_tax + 1];
        for rank_idx in 0..n_tax {
            let Some((tid, _)) = meta.tax_entry_by_index(rank_idx) else {
                break;
            };
            let raw_tid = tid.get();
            if raw_tid > max_tax_id {
                continue;
            }
            let Some(&node_slot) = lookup.get(raw_tid as usize) else {
                continue;
            };
            if node_slot == 0 {
                continue;
            }
            let sk_raw = superkingdom_by_node
                .get((node_slot as usize) - 1)
                .copied()
                .unwrap_or(0);
            if sk_raw == 0 {
                continue;
            }
            let slot_idx = if let Some(pos) = sk_ids.iter().position(|&id| id == sk_raw) {
                pos
            } else if sk_ids.len() < 8 {
                let pos = sk_ids.len();
                sk_ids.push(sk_raw);
                pos
            } else {
                continue;
            };
            #[expect(clippy::cast_possible_truncation, reason = "slot_idx < 8 fits in u8")]
            {
                slot_by_rank1[rank_idx + 1] = slot_idx as u8;
            }
        }
        if sk_ids.is_empty() {
            return Ok(None);
        }

        let num_slots = sk_ids.len();
        let builders = Self::populate_vault_sk_builders(&meta, &slot_by_rank1, num_slots);
        let dir_and_slots_len = std::mem::size_of::<RawPvtaxVaultSkDirEntry>()
            + num_slots * std::mem::size_of::<RawPvtaxSkBitmapEntry>();
        let mut block = vec![0u8; dir_and_slots_len];
        let mut slot_entries = Vec::<RawPvtaxSkBitmapEntry>::with_capacity(num_slots);

        for (slot_idx, builder) in builders.into_iter().enumerate() {
            let mut bm = builder.into_bitmap();
            bm.remove_run_compression();
            let rel_off = u32::try_from(block.len()).context("vault sk block offset overflow")?;
            bm.serialize_into(&mut block)?;
            let byte_len =
                u32::try_from(block.len() - (rel_off as usize)).context("bitmap len overflow")?;
            let bm_crc = crc32c(&block[rel_off as usize..]);
            slot_entries.push(RawPvtaxSkBitmapEntry {
                superkingdom_tax_id_le: sk_ids[slot_idx].to_le(),
                bitmap_rel_offset_le: rel_off.to_le(),
                bitmap_byte_len_le: byte_len.to_le(),
                bitmap_crc32c_le: bm_crc.to_le(),
            });
        }
        let aligned_block_len = align_up_64(block.len());
        block.resize(aligned_block_len, 0);

        let slots_slice: &[u8] = bytemuck::cast_slice(&slot_entries);
        block[24..dir_and_slots_len].copy_from_slice(slots_slice);

        #[expect(
            clippy::cast_possible_truncation,
            reason = "n_tax <= num_seqs <= u32::MAX and num_slots <= 8"
        )]
        let mut dir_entry = RawPvtaxVaultSkDirEntry {
            num_seqs_le: meta.num_seqs().to_le(),
            tax_dir_count_le: (n_tax as u32).to_le(),
            tax_dir_crc32c_le: meta.tax_dir_crc32c().to_le(),
            num_slots_le: (num_slots as u32).to_le(),
            vault_block_byte_len_le: u32::try_from(aligned_block_len)
                .context("vault_block_byte_len overflow")?
                .to_le(),
            block_crc32c_le: 0,
        };
        block[..24].copy_from_slice(bytemuck::bytes_of(&dir_entry));
        let block_crc = crc32c(&block[24..]);
        dir_entry.block_crc32c_le = block_crc.to_le();
        block[..24].copy_from_slice(bytemuck::bytes_of(&dir_entry));
        Ok(Some(block))
    }

    fn build_raw_provenance_block(
        release_version: &str,
        artifact: OwnedInputArtifact,
        sec1_slice: &[u8],
    ) -> Result<RawProvenanceBlock> {
        let mut prov =
            DatasetProvenance::from_preset(ProvenancePreset::NcbiTaxonomy, release_version);
        prov.ingested_at_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let topo = OwnedInputLineageTopology::SingleStream(artifact);
        prov.merkle_root_sha256 = topo.compute_merkle_root();
        prov.topology = Some(topo);

        let sha = Sha256Hasher::digest(sec1_slice);
        let digest_bytes = sha.to_bytes();
        prov.biological_content_digest = Some(
            BiologicalContentDigest::from_bytes_lossless_non_zero(digest_bytes),
        );
        RawProvenanceBlock::encode(&prov)
    }

    fn compile_bytes(
        nodes: &[ParsedTaxNode],
        lookup: &[u32],
        max_tax_id: u32,
        release_version: &str,
        artifact: OwnedInputArtifact,
        vault_paths: &[PathBuf],
    ) -> Result<Vec<u8>> {
        let n_nodes = nodes.len();
        ensure!(
            n_nodes > 0 && n_nodes < (1 << 24),
            "n_nodes={n_nodes} exceeds 24-bit limit"
        );
        let tour = Self::compute_euler_tour(nodes, lookup)?;

        let mut raw_nodes = Vec::<RawTaxNodeEntry>::with_capacity(n_nodes);
        for (i, node) in nodes.iter().enumerate() {
            let rank_u8 = u32::from(TaxRankKind::to_raw_u8(node.rank));
            let c_idx = tour.node_clade_idx[i] & 0x00FF_FFFF;
            raw_nodes.push(RawTaxNodeEntry {
                tax_id_le: node.tax_id.to_le(),
                parent_tax_id_le: node.parent_tax_id.to_le(),
                dfs_start_le: tour.dfs_start[i].to_le(),
                dfs_end_le: tour.dfs_end[i].to_le(),
                species_tax_id_le: tour.species_tax_id[i].to_le(),
                genus_tax_id_le: tour.genus_tax_id[i].to_le(),
                superkingdom_tax_id_le: tour.superkingdom_tax_id[i].to_le(),
                clade_u24_and_rank_u8: (c_idx | (rank_u8 << 24)).to_le(),
            });
        }

        let sec4_bytes = Self::build_sec4_names_bytes(nodes, &tour);
        let (sec5_bytes, num_vault_sk_tables) = Self::build_sec5_vault_superkingdom_bytes(
            vault_paths,
            lookup,
            &tour.superkingdom_tax_id,
            max_tax_id,
        )?;

        let sec1_slice: &[u8] = bytemuck::cast_slice(&tour.clade_nodes);
        let sec2_slice: &[u8] = bytemuck::cast_slice(&raw_nodes);
        let sec3_slice: &[u8] = bytemuck::cast_slice(lookup);
        let sec4_slice: &[u8] = &sec4_bytes;
        let sec5_slice: &[u8] = &sec5_bytes;

        let sec1_crc = crc32c(sec1_slice);
        let sec2_crc = crc32c(sec2_slice);
        let sec3_crc = crc32c(sec3_slice);
        let sec4_crc = crc32c(sec4_slice);
        let sec5_crc = if sec5_slice.is_empty() {
            0
        } else {
            crc32c(sec5_slice)
        };

        let sec1_off = align_up_64(PVTAX_SECTION0_BYTES);
        let sec2_off = align_up_64(sec1_off + sec1_slice.len());
        let sec3_off = align_up_64(sec2_off + sec2_slice.len());
        let sec4_off = align_up_64(sec3_off + sec3_slice.len());
        let sec5_off = align_up_64(sec4_off + sec4_slice.len());
        let total_len = align_up_64(sec5_off + sec5_slice.len());
        let sec5_off_div64 = if sec5_slice.is_empty() {
            0u32
        } else {
            u32::try_from(sec5_off / 64).context("sec5_off_div64 overflow")?
        };
        let sec5_len_u32 = u32::try_from(sec5_slice.len()).context("sec5_len overflow")?;
        let raw_prov = Self::build_raw_provenance_block(release_version, artifact, sec1_slice)?;

        #[expect(
            clippy::cast_possible_truncation,
            reason = "n_nodes and clade_nodes.len() < 2^24"
        )]
        let mut hdr = RawPvtaxHeader {
            magic: PVTAX_MAGIC,
            version: PVTAX_VERSION.to_le(),
            num_vault_sk_tables: num_vault_sk_tables.to_le(),
            num_nodes: (n_nodes as u32).to_le(),
            num_internal_clades: (tour.clade_nodes.len() as u32).to_le(),
            max_tax_id: max_tax_id.to_le(),
            euler_tour_crc32c: sec1_crc.to_le(),
            sec1_clades_offset: (sec1_off as u64).to_le(),
            sec1_clades_len: (sec1_slice.len() as u64).to_le(),
            sec2_nodes_offset: (sec2_off as u64).to_le(),
            sec2_nodes_len: (sec2_slice.len() as u64).to_le(),
            sec3_lookup_offset: (sec3_off as u64).to_le(),
            sec3_lookup_len: (sec3_slice.len() as u64).to_le(),
            sec4_names_offset: (sec4_off as u64).to_le(),
            sec4_names_len: (sec4_slice.len() as u64).to_le(),
            sec1_clades_crc32c: sec1_crc.to_le(),
            sec2_nodes_crc32c: sec2_crc.to_le(),
            sec3_lookup_crc32c: sec3_crc.to_le(),
            sec4_names_crc32c: sec4_crc.to_le(),
            sec5_vault_sk_offset_div64: sec5_off_div64.to_le(),
            sec5_vault_sk_len: sec5_len_u32.to_le(),
            sec5_vault_sk_crc32c: sec5_crc.to_le(),
            header_crc32c: 0,
        };
        let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c(&hdr_bytes_pre[..PVTAX_HEADER_CRC_BYTES]).to_le();

        let mut out = vec![0u8; total_len];
        out[..128].copy_from_slice(bytemuck::bytes_of(&hdr));
        out[128..PVTAX_SECTION0_BYTES].copy_from_slice(bytemuck::bytes_of(&raw_prov));
        out[sec1_off..sec1_off + sec1_slice.len()].copy_from_slice(sec1_slice);
        out[sec2_off..sec2_off + sec2_slice.len()].copy_from_slice(sec2_slice);
        out[sec3_off..sec3_off + sec3_slice.len()].copy_from_slice(sec3_slice);
        out[sec4_off..sec4_off + sec4_slice.len()].copy_from_slice(sec4_slice);
        if !sec5_slice.is_empty() {
            out[sec5_off..sec5_off + sec5_slice.len()].copy_from_slice(sec5_slice);
        }
        Ok(out)
    }
}

struct MmseqsTaxDumpLayout {
    n_nodes: usize,
    max_tax_id: u32,
    off_nodes: usize,
    off_d: usize,
    d_len: usize,
    d_bytes: usize,
    entry_count: usize,
    off_str_data: usize,
    byte_cap: usize,
    off_str_offsets: usize,
    end_str_offsets: usize,
}

impl MmseqsTaxDumpLayout {
    fn parse(bytes: &[u8], path: &Path) -> Result<Self> {
        let version = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        ensure!(
            version == 2,
            "Unsupported MMseqs2 taxonomy serialization version {version} in {} (expected 2)",
            path.display()
        );
        let n_nodes_u64 = u64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        let n_nodes = usize::try_from(n_nodes_u64).context("n_nodes overflow")?;
        let max_tax_id_i32 = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        ensure!(
            n_nodes > 0 && max_tax_id_i32 > 0,
            "Invalid MMseqs2 taxonomy counts (n_nodes={n_nodes}, max_tax_id={max_tax_id_i32})"
        );
        let max_tax_id = u32::try_from(max_tax_id_i32).context("max_tax_id negative")?;

        let off_nodes = 16usize;
        let nodes_bytes = n_nodes.checked_mul(32).context("nodes_bytes overflow")?;
        let off_d = off_nodes
            .checked_add(nodes_bytes)
            .context("off_d overflow")?;
        let d_len = (max_tax_id as usize)
            .checked_add(1)
            .context("d_len overflow")?;
        let d_bytes = d_len.checked_mul(4).context("d_bytes overflow")?;

        let n2 = n_nodes.checked_mul(2).context("2*n_nodes overflow")?;
        let k = (n2.ilog2() as usize) + 1;
        let rmq_ints = n2
            .checked_add(n2)
            .and_then(|v| v.checked_add(n_nodes))
            .and_then(|v| v.checked_add(n2.checked_mul(k)?))
            .context("rmq_ints overflow")?;
        let rmq_bytes = rmq_ints.checked_mul(4).context("rmq_bytes overflow")?;
        let off_sb = off_d
            .checked_add(d_bytes)
            .and_then(|v| v.checked_add(rmq_bytes))
            .context("off_sb overflow")?;
        ensure!(
            off_sb + 16 <= bytes.len(),
            "MMseqs2 taxonomy dump {} truncated before StringBlock (off_sb={off_sb}, len={})",
            path.display(),
            bytes.len()
        );

        let sb_hdr = &bytes[off_sb..off_sb + 16];
        let byte_cap = usize::try_from(u64::from_le_bytes([
            sb_hdr[0], sb_hdr[1], sb_hdr[2], sb_hdr[3], sb_hdr[4], sb_hdr[5], sb_hdr[6], sb_hdr[7],
        ]))
        .context("byte_cap overflow")?;
        let entry_count =
            u32::from_le_bytes([sb_hdr[12], sb_hdr[13], sb_hdr[14], sb_hdr[15]]) as usize;
        let off_str_data = off_sb + 16;
        let off_str_offsets = off_str_data
            .checked_add(byte_cap)
            .context("off_str_offsets overflow")?;
        let end_str_offsets = off_str_offsets
            .checked_add(entry_count.checked_mul(4).context("str_offsets overflow")?)
            .context("end_str_offsets overflow")?;
        ensure!(
            end_str_offsets <= bytes.len(),
            "MMseqs2 StringBlock truncated in {} (expected {end_str_offsets}, len={})",
            path.display(),
            bytes.len()
        );

        Ok(Self {
            n_nodes,
            max_tax_id,
            off_nodes,
            off_d,
            d_len,
            d_bytes,
            entry_count,
            off_str_data,
            byte_cap,
            off_str_offsets,
            end_str_offsets,
        })
    }
}

struct TaxonomyAdjacency<'a> {
    nodes: &'a [ParsedTaxNode],
    parent_idx: &'a [u32],
    first_child: &'a [u32],
    next_sibling: &'a [u32],
}

fn run_euler_dfs(
    start_u: usize,
    adj: &TaxonomyAdjacency<'_>,
    tour: &mut EulerTourState,
    stack: &mut Vec<(usize, u32)>,
) -> Result<()> {
    tour.visit_node(start_u, adj.nodes, adj.parent_idx, adj.first_child);
    stack.clear();
    stack.push((start_u, adj.first_child[start_u]));

    while let Some((u, child_cursor)) = stack.last_mut() {
        let u_val = *u;
        let c = *child_cursor;
        if c == u32::MAX {
            tour.dfs_end[u_val] = tour.dfs_counter;
            stack.pop();
        } else {
            let c_idx = c as usize;
            *child_cursor = adj.next_sibling[c_idx];
            if tour.dfs_start[c_idx] != 0 {
                bail!(
                    "Cycle detected in taxonomy parent links at tax_id={}",
                    adj.nodes[c_idx].tax_id
                );
            }
            tour.visit_node(c_idx, adj.nodes, adj.parent_idx, adj.first_child);
            stack.push((c_idx, adj.first_child[c_idx]));
        }
    }
    Ok(())
}

struct EulerTourState {
    dfs_counter: u32,
    dfs_start: Vec<u32>,
    dfs_end: Vec<u32>,
    species_tax_id: Vec<u32>,
    genus_tax_id: Vec<u32>,
    superkingdom_tax_id: Vec<u32>,
    node_clade_idx: Vec<u32>,
    clade_nodes: Vec<RawCladeNode>,
    node_indices_by_clade: Vec<usize>,
}

impl EulerTourState {
    fn new(n_nodes: usize) -> Self {
        Self {
            dfs_counter: 0,
            dfs_start: vec![0u32; n_nodes],
            dfs_end: vec![0u32; n_nodes],
            species_tax_id: vec![0u32; n_nodes],
            genus_tax_id: vec![0u32; n_nodes],
            superkingdom_tax_id: vec![0u32; n_nodes],
            node_clade_idx: vec![0u32; n_nodes],
            clade_nodes: Vec::new(),
            node_indices_by_clade: Vec::new(),
        }
    }

    fn visit_node(
        &mut self,
        u: usize,
        nodes: &[ParsedTaxNode],
        parent_idx: &[u32],
        first_child: &[u32],
    ) {
        self.dfs_counter += 1;
        self.dfs_start[u] = self.dfs_counter;
        let p = parent_idx[u];
        let (mut sp, mut gn, mut sk) = if p == u32::MAX {
            (0, 0, 0)
        } else {
            let p_idx = p as usize;
            (
                self.species_tax_id[p_idx],
                self.genus_tax_id[p_idx],
                self.superkingdom_tax_id[p_idx],
            )
        };
        match nodes[u].rank {
            Some(TaxRankKind::Species) => sp = nodes[u].tax_id,
            Some(TaxRankKind::Genus) => gn = nodes[u].tax_id,
            Some(TaxRankKind::Superkingdom | TaxRankKind::Domain) => {
                sk = nodes[u].tax_id;
            }
            Some(TaxRankKind::Realm) if sk == 0 => {
                sk = nodes[u].tax_id;
            }
            _ => {}
        }
        self.species_tax_id[u] = sp;
        self.genus_tax_id[u] = gn;
        self.superkingdom_tax_id[u] = sk;

        if first_child[u] != u32::MAX {
            let parent_clade = if p == u32::MAX {
                0
            } else {
                self.node_clade_idx[p as usize]
            };
            let rank_u8 = u32::from(TaxRankKind::to_raw_u8(nodes[u].rank));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clade_nodes.len() < n_nodes < 2^24"
            )]
            let c_idx_1based = (self.clade_nodes.len() as u32) + 1;
            self.node_clade_idx[u] = c_idx_1based;
            self.node_indices_by_clade.push(u);
            self.clade_nodes.push(RawCladeNode {
                tax_id_le: nodes[u].tax_id.to_le(),
                dfs_start_le: self.dfs_start[u].to_le(),
                dfs_end_le: 0,
                parent_clade_u24_and_rank_u8: ((parent_clade & 0x00FF_FFFF) | (rank_u8 << 24))
                    .to_le(),
            });
        }
    }
}
