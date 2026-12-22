//! 5-Axis Transitive Oracle Quarantine & Fail-Closed Staged Verifier (`INV-TOPO-ZERO-LEAKAGE-1`).
//!
//! Parses repeatable `--exclude-tsv` and `--exclude-fasta` files (auto-detecting 3-line topology
//! FASTA files whose label lines may start with `>` vs. standard wrapped FASTA), seeds normalized
//! accession stems, canonical `SeqHash64` sets, and deduplicated oracle sequence arenas, maps them
//! to `<30%`-ID `uniref30_2601.pvault` and `sprot2503.pvault` cluster IDs via sequential
//! `SortedStemJoinCursor` scans, propagates transitive cluster closures for renamed/obsolete
//! identical-sequence entries, builds the Axis-5 flat 1D CSR local-alignment homology index
//! (`>= 30%` local identity over `>= 40 aa` OR `>= 30%` over N-terminal `70 aa`), and
//! independently re-verifies every staged `.tmp_shard_*.pvtshd` file across all 5 axes before
//! atomic commit.

use crate::quarantine_homolog::{LocalHomologIndex, LocalHomologScratch};
use crate::types::UNMAPPED_CLUSTER_ID;
use crate::uniprot_tsv::normalize_accession_stem;
use anyhow::{Context, Result, bail};
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::{Residue, SeqHash64, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::SortedStemJoinCursor;
use pvault_storage::reader::VaultReader;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::num::NonZeroU32;
use std::path::Path;

/// Audit provenance for a single quarantined exclusion file (`--exclude-tsv` or `--exclude-fasta`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuarantineFileReceipt {
    pub filename: String,
    pub format: String,
    pub sha256_hex: String,
    pub records_parsed: usize,
}

/// Post-build 5-axis verification counts over all staged shards (must be all `0`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineOverlapReceipt {
    pub overlap_acc: usize,
    pub overlap_seq_hash: usize,
    pub overlap_u30_cluster: usize,
    pub overlap_sprot_cluster: usize,
    #[serde(default)]
    pub overlap_local_homolog_30pct: usize,
}

impl QuarantineOverlapReceipt {
    /// Returns `true` iff zero overlaps occurred across all five quarantine axes.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.overlap_acc == 0
            && self.overlap_seq_hash == 0
            && self.overlap_u30_cluster == 0
            && self.overlap_sprot_cluster == 0
            && self.overlap_local_homolog_30pct == 0
    }
}

/// Complete quarantine audit summary persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct QuarantineSummary {
    pub excluded_files: Vec<QuarantineFileReceipt>,
    pub acc_stem_count: usize,
    pub seq_hash_count: usize,
    pub u30_cluster_count: usize,
    pub sprot_cluster_count: usize,
    #[serde(default)]
    pub oracle_seq_count: usize,
    pub dropped_by_acc: usize,
    pub dropped_by_seq_hash: usize,
    pub dropped_by_u30_cluster: usize,
    pub dropped_by_sprot_cluster: usize,
    #[serde(default)]
    pub dropped_by_local_homolog_30pct: usize,
    #[serde(default)]
    pub dropped_by_exhaustive_sw: usize,
    pub post_build_verification: QuarantineOverlapReceipt,
}

/// Reason a candidate protein was dropped by [`QuarantineIndex`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuarantineHitReason {
    AccessionStem = 0,
    SeqHash64 = 1,
    UniRef30Cluster = 2,
    SprotCluster = 3,
    LocalHomolog30Pct = 4,
}

/// In-memory 5-axis exclusion set enforcing `INV-TOPO-ZERO-LEAKAGE-1`.
#[derive(Clone, Debug, Default)]
pub struct QuarantineIndex {
    pub acc_stems: HashSet<String>,
    pub seq_hashes: HashSet<u64>,
    pub u30_clusters: HashSet<u32>,
    pub sprot_clusters: HashSet<u32>,
    pub files: Vec<QuarantineFileReceipt>,
    acc_stems_with_seq: HashSet<String>,
    oracle_seq_hashes: HashSet<u64>,
    oracle_seq_offsets: Vec<u32>,
    oracle_seq_residues: Vec<Residue>,
    homolog_index: Option<LocalHomologIndex>,
}

impl QuarantineIndex {
    /// Builds a [`QuarantineIndex`] from repeatable `--exclude-tsv` and `--exclude-fasta` files
    /// and compiles its Axis-5 local-alignment homology index.
    pub fn from_files(
        exclude_tsvs: &[impl AsRef<Path>],
        exclude_fastas: &[impl AsRef<Path>],
    ) -> Result<Self> {
        let mut idx = Self::default();
        for p in exclude_tsvs {
            idx.ingest_exclude_tsv(p.as_ref())?;
        }
        for p in exclude_fastas {
            idx.ingest_exclude_fasta(p.as_ref())?;
        }
        idx.build_homolog_index()?;
        Ok(idx)
    }

    /// Appends one deduplicated oracle sequence (by canonical `SeqHash64`) to the Axis-5 CSR
    /// arena and invalidates any previously compiled homology index.
    pub fn add_oracle_sequence(&mut self, seq: &[Residue]) -> Result<()> {
        if seq.is_empty() {
            return Ok(());
        }
        let hash = SeqHash64::compute(seq).get();
        self.seq_hashes.insert(hash);
        if !self.oracle_seq_hashes.insert(hash) {
            return Ok(());
        }
        if self.oracle_seq_offsets.is_empty() {
            self.oracle_seq_offsets.push(0);
        }
        let next_end = self
            .oracle_seq_residues
            .len()
            .checked_add(seq.len())
            .ok_or_else(|| anyhow::anyhow!("Axis-5 oracle sequence arena length overflow"))?;
        let next_end_u32 = u32::try_from(next_end).map_err(|_| {
            anyhow::anyhow!("Axis-5 oracle sequence arena length {next_end} exceeds u32::MAX")
        })?;
        self.oracle_seq_residues.extend_from_slice(seq);
        self.oracle_seq_offsets.push(next_end_u32);
        self.homolog_index = None;
        Ok(())
    }

    /// Number of unique quarantined oracle sequences available for Axis-5 homology screening.
    #[inline]
    #[must_use]
    pub fn oracle_seq_count(&self) -> usize {
        self.oracle_seq_hashes.len()
    }

    /// Returns `true` iff Axis-5 screening is ready (either zero oracle sequences or compiled).
    #[inline]
    #[must_use]
    pub fn is_homolog_index_ready(&self) -> bool {
        self.oracle_seq_hashes.is_empty() || self.homolog_index.is_some()
    }

    /// Compiles the flat 1D CSR Axis-5 local-alignment homology index over all deduplicated
    /// oracle sequences currently registered in this [`QuarantineIndex`].
    pub fn build_homolog_index(&mut self) -> Result<()> {
        if self.oracle_seq_hashes.is_empty() {
            self.homolog_index = None;
            return Ok(());
        }
        let built = LocalHomologIndex::build(
            self.oracle_seq_offsets.clone(),
            self.oracle_seq_residues.clone(),
        )?;
        self.homolog_index = Some(built);
        Ok(())
    }

    /// Maps all seeded accession stems to `<30%`-ID `uniref30_2601` and `sprot2503` cluster IDs
    /// via sorted sequential [`SortedStemJoinCursor`] scans, decodes fallback vault sequences for
    /// any excluded accession stem lacking an inline sequence, and refreshes the Axis-5 index.
    pub fn expand_vault_clusters<S: VaultStorage>(
        &mut self,
        u30_reader: &VaultReader<S>,
        sprot_reader: &VaultReader<S>,
    ) -> Result<()> {
        let mut sorted_stems: Vec<String> = self.acc_stems.iter().cloned().collect();
        sorted_stems.sort_unstable();
        sorted_stems.dedup();

        let u30_map = batch_resolve_vault_clusters(u30_reader, &sorted_stems);
        for &(_, cid) in u30_map.values() {
            self.u30_clusters.insert(cid);
        }

        let sprot_map = batch_resolve_vault_clusters(sprot_reader, &sorted_stems);
        for &(_, cid) in sprot_map.values() {
            self.sprot_clusters.insert(cid);
        }

        // Fallback vault sequence decode for excluded stems that lacked inline TSV/FASTA sequences.
        let mut added_any = false;
        for stem in &sorted_stems {
            if self.acc_stems_with_seq.contains(stem) {
                continue;
            }
            let decoded = sprot_map
                .get(stem)
                .and_then(|&(sid, _)| sprot_reader.decode_sequence(sid).ok())
                .or_else(|| {
                    u30_map
                        .get(stem)
                        .and_then(|&(sid, _)| u30_reader.decode_sequence(sid).ok())
                });
            if let Some(seq) = decoded {
                let before = self.oracle_seq_hashes.len();
                self.add_oracle_sequence(&seq)?;
                if self.oracle_seq_hashes.len() > before {
                    added_any = true;
                }
                self.acc_stems_with_seq.insert(stem.clone());
            }
        }
        if added_any || !self.is_homolog_index_ready() {
            self.build_homolog_index()?;
        }
        Ok(())
    }

    /// Propagates transitive cluster closure: any candidate matching `acc_stems` or `seq_hashes`
    /// (including obsolete/renamed accessions with identical sequence) adds its mapped `u30` and
    /// `sprot` cluster IDs to the quarantine sets before the final drop pass.
    pub fn propagate_transitive_candidate(
        &mut self,
        acc_stem: &str,
        seq_hash64: u64,
        u30_cid: Option<u32>,
        sprot_cid: Option<u32>,
    ) {
        if self.acc_stems.contains(acc_stem) || self.seq_hashes.contains(&seq_hash64) {
            if let Some(c) = u30_cid.filter(|&c| c != UNMAPPED_CLUSTER_ID) {
                self.u30_clusters.insert(c);
            }
            if let Some(c) = sprot_cid.filter(|&c| c != UNMAPPED_CLUSTER_ID) {
                self.sprot_clusters.insert(c);
            }
        }
    }

    /// Checks whether a candidate hits any of the first 4 exact/cluster quarantine axes.
    #[must_use]
    pub fn check_candidate(
        &self,
        acc_stem: &str,
        seq_hash64: u64,
        u30_cid: Option<u32>,
        sprot_cid: Option<u32>,
    ) -> Option<QuarantineHitReason> {
        if self.acc_stems.contains(acc_stem) {
            return Some(QuarantineHitReason::AccessionStem);
        }
        if self.seq_hashes.contains(&seq_hash64) {
            return Some(QuarantineHitReason::SeqHash64);
        }
        if let Some(c) = u30_cid.filter(|&c| c != UNMAPPED_CLUSTER_ID)
            && self.u30_clusters.contains(&c)
        {
            return Some(QuarantineHitReason::UniRef30Cluster);
        }
        if let Some(c) = sprot_cid.filter(|&c| c != UNMAPPED_CLUSTER_ID)
            && self.sprot_clusters.contains(&c)
        {
            return Some(QuarantineHitReason::SprotCluster);
        }
        None
    }

    /// Checks Axis 5 (`>= 30%` local sequence identity over `>= 40 aa` OR `>= 30%` over N-terminal
    /// `70 aa`) via the fast non-SEG seeded index using reusable per-thread scratch.
    #[must_use]
    pub fn check_local_homolog(&self, seq: &[Residue], scratch: &mut LocalHomologScratch) -> bool {
        self.find_local_homolog_match(seq, scratch).is_some()
    }

    /// Checks Axis 5 exhaustively via hoisted SIMD Pass-1 SW against EVERY indexed oracle sequence
    /// (zero seeding, zero SEG-20, 21-letter `aa_u8` alphabet parity; `INV-TOPO-V4-NONSEG-QUARANTINE-3`).
    #[must_use]
    pub fn check_local_homolog_exhaustive(
        &self,
        seq: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> bool {
        self.homolog_index
            .as_ref()
            .and_then(|idx| idx.find_oracle_match_exhaustive(seq, scratch))
            .is_some()
    }

    /// Returns the first Axis-5 oracle match detail for `seq`, if any.
    #[must_use]
    pub fn find_local_homolog_match(
        &self,
        seq: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<crate::quarantine_homolog::LocalHomologMatch> {
        self.homolog_index
            .as_ref()
            .and_then(|idx| idx.find_oracle_match(seq, scratch))
    }

    /// Checks all 5 quarantine axes (Axes 1–4 exact/cluster + Axis 5 local alignment).
    #[must_use]
    pub fn check_candidate_with_seq(
        &self,
        acc_stem: &str,
        seq_hash64: u64,
        u30_cid: Option<u32>,
        sprot_cid: Option<u32>,
        seq: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<QuarantineHitReason> {
        if let Some(reason) = self.check_candidate(acc_stem, seq_hash64, u30_cid, sprot_cid) {
            return Some(reason);
        }
        if self.check_local_homolog(seq, scratch) {
            return Some(QuarantineHitReason::LocalHomolog30Pct);
        }
        None
    }

    fn ingest_ascii_oracle_seq(&mut self, acc_stem: Option<&str>, seq_ascii: &str) -> Result<()> {
        let residues: Vec<Residue> = seq_ascii.bytes().filter_map(Residue::from_ascii).collect();
        if residues.is_empty() {
            return Ok(());
        }
        self.add_oracle_sequence(&residues)?;
        if let Some(stem) = acc_stem
            && !stem.is_empty()
        {
            self.acc_stems_with_seq.insert(stem.to_owned());
        }
        Ok(())
    }

    fn ingest_exclude_tsv(&mut self, path: &Path) -> Result<()> {
        let sha256_hex = sha256_file_hex(path)?;
        let file = File::open(path)
            .with_context(|| format!("Failed to open quarantine TSV {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            bail!("Quarantine TSV {} is empty", path.display());
        }
        let col_map: HashMap<String, usize> = header
            .split('\t')
            .enumerate()
            .map(|(i, s)| (s.trim().to_ascii_lowercase(), i))
            .collect();
        let entry_col = col_map
            .get("entry")
            .or_else(|| col_map.get("accession"))
            .copied()
            .with_context(|| {
                format!(
                    "Quarantine TSV {} must contain an 'Entry' or 'Accession' column",
                    path.display()
                )
            })?;
        let entry_name_col = col_map.get("entry name").copied();
        let seq_col = col_map.get("sequence").copied();

        let mut records_parsed = 0usize;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            let mut primary_stem: Option<String> = None;
            if let Some(acc_raw) = cols.get(entry_col) {
                let norm = normalize_accession_stem(acc_raw);
                if !norm.is_empty() {
                    primary_stem = Some(norm.clone());
                    self.acc_stems.insert(norm);
                    records_parsed += 1;
                }
            }
            if let Some(name_idx) = entry_name_col
                && let Some(name_raw) = cols.get(name_idx)
            {
                let norm = normalize_accession_stem(name_raw);
                if !norm.is_empty() {
                    self.acc_stems.insert(norm);
                }
            }
            if let Some(seq_idx) = seq_col
                && let Some(seq_raw) = cols.get(seq_idx)
            {
                self.ingest_ascii_oracle_seq(primary_stem.as_deref(), seq_raw)?;
            }
            line.clear();
        }
        self.files.push(QuarantineFileReceipt {
            filename: file_basename(path),
            format: "tsv".to_owned(),
            sha256_hex,
            records_parsed,
        });
        Ok(())
    }

    fn ingest_exclude_fasta(&mut self, path: &Path) -> Result<()> {
        let sha256_hex = sha256_file_hex(path)?;
        let file = File::open(path)
            .with_context(|| format!("Failed to open quarantine FASTA {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut lines: Vec<String> = Vec::new();
        for raw_line in reader.lines() {
            let l = raw_line.with_context(|| {
                format!("I/O error reading quarantine FASTA {}", path.display())
            })?;
            let t = l.trim();
            if !t.is_empty() {
                lines.push(t.to_owned());
            }
        }
        if lines.is_empty() {
            bail!("Quarantine FASTA {} is empty", path.display());
        }
        let is_three_line = detect_three_line_fasta(path, &lines);
        let records_parsed = if is_three_line {
            self.parse_three_line_fasta(path, &lines)?
        } else {
            self.parse_standard_fasta(path, &lines)?
        };
        self.files.push(QuarantineFileReceipt {
            filename: file_basename(path),
            format: if is_three_line {
                "3line_fasta".to_owned()
            } else {
                "fasta".to_owned()
            },
            sha256_hex,
            records_parsed,
        });
        Ok(())
    }

    fn parse_three_line_fasta(&mut self, path: &Path, lines: &[String]) -> Result<usize> {
        if !lines.len().is_multiple_of(3) {
            bail!(
                "3-line quarantine FASTA {} has {} non-empty lines (must be a multiple of 3)",
                path.display(),
                lines.len()
            );
        }
        let mut count = 0usize;
        for (rec_idx, chunk) in lines.as_chunks::<3>().0.iter().enumerate() {
            let hdr = &chunk[0];
            let seq = &chunk[1];
            let lbl = &chunk[2];
            if !hdr.starts_with('>') {
                bail!(
                    "3-line quarantine FASTA {} record {} header missing leading '>': '{}'",
                    path.display(),
                    rec_idx + 1,
                    hdr
                );
            }
            if seq.len() != lbl.len() {
                bail!(
                    "3-line quarantine FASTA {} record {} ('{}') sequence length {} != label length {}",
                    path.display(),
                    rec_idx + 1,
                    hdr,
                    seq.len(),
                    lbl.len()
                );
            }
            let stem = normalize_accession_stem(hdr);
            if !stem.is_empty() {
                self.acc_stems.insert(stem.clone());
            }
            self.ingest_ascii_oracle_seq(Some(&stem), seq)?;
            count += 1;
        }
        Ok(count)
    }

    fn parse_standard_fasta(&mut self, path: &Path, lines: &[String]) -> Result<usize> {
        let mut count = 0usize;
        let mut cur_hdr: Option<&str> = None;
        let mut cur_seq = String::new();
        for (line_idx, line) in lines.iter().enumerate() {
            if line.starts_with('>') {
                if let Some(hdr) = cur_hdr.take() {
                    let stem = normalize_accession_stem(hdr);
                    if !stem.is_empty() {
                        self.acc_stems.insert(stem.clone());
                    }
                    self.ingest_ascii_oracle_seq(Some(&stem), &cur_seq)?;
                    cur_seq.clear();
                    count += 1;
                }
                cur_hdr = Some(line.as_str());
            } else {
                if cur_hdr.is_none() {
                    bail!(
                        "Quarantine FASTA {} line {} appeared before any '>' header",
                        path.display(),
                        line_idx + 1
                    );
                }
                cur_seq.push_str(line);
            }
        }
        if let Some(hdr) = cur_hdr {
            let stem = normalize_accession_stem(hdr);
            if !stem.is_empty() {
                self.acc_stems.insert(stem.clone());
            }
            self.ingest_ascii_oracle_seq(Some(&stem), &cur_seq)?;
            count += 1;
        }
        Ok(count)
    }
}

/// Detects whether a FASTA file uses the 3-line `(>header, sequence, label)` format
/// (immune to transit-peptide label lines beginning with `>`).
fn detect_three_line_fasta(path: &Path, lines: &[String]) -> bool {
    if path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("3line"))
    {
        return true;
    }
    if lines.len() >= 3
        && lines.len().is_multiple_of(3)
        && lines[0].starts_with('>')
        && !lines[1].starts_with('>')
        && lines[1].len() == lines[2].len()
        && (lines.len() == 3 || lines[3].starts_with('>'))
    {
        let label_has_topology_sig = lines[2].bytes().any(|b| {
            matches!(
                b,
                b'>' | b'<' | b'i' | b'o' | b'd' | b'e' | b'g' | b'm' | b'p' | b's' | b't' | b'u'
            )
        }) || lines[2].bytes().all(|b| {
            matches!(
                b,
                b'I' | b'O'
                    | b'M'
                    | b'S'
                    | b'B'
                    | b'P'
                    | b'D'
                    | b'd'
                    | b'E'
                    | b'e'
                    | b'G'
                    | b'g'
                    | b'U'
                    | b'u'
                    | b'T'
                    | b't'
                    | b'C'
                    | b'c'
                    | b'>'
                    | b'<'
            )
        });
        return label_has_topology_sig;
    }
    false
}

/// Computes canonical `SeqHash64` from an ASCII amino acid string (`None` if empty).
#[must_use]
pub fn seq_hash64_from_ascii(seq: &str) -> Option<u64> {
    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    if residues.is_empty() {
        return None;
    }
    Some(SeqHash64::compute(&residues).get())
}

/// Computes lowercase hex SHA-256 of a file using `pvault_core::sha256::Sha256Hasher`.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 8_192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.to_hex())
}

/// Encodes a byte slice as lowercase ASCII hex.
#[must_use]
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0F)] as char);
    }
    out
}

fn file_basename(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_owned()
}

/// Resolves a sorted slice of normalized accession stems against a `.pvault` reader using
/// sequential [`SortedStemJoinCursor`] scans, returning `stem -> (SeqId, ClusterId_u32)`.
#[must_use]
pub fn batch_resolve_vault_clusters<S: VaultStorage>(
    reader: &VaultReader<S>,
    sorted_stems: &[String],
) -> HashMap<String, (SeqId, u32)> {
    let mut result = HashMap::new();
    if sorted_stems.is_empty() {
        return result;
    }
    let meta = reader.metadata();
    let view = reader.index_view();
    let has_uniref100 = meta.has_accession_prefix("UniRef100_");
    let mut cursor = SortedStemJoinCursor::new(meta);
    let mut uniref_probe = String::with_capacity(32);

    if has_uniref100 {
        for stem in sorted_stems {
            uniref_probe.clear();
            uniref_probe.push_str("UniRef100_");
            uniref_probe.push_str(stem);
            if let Some(sid) = cursor.lookup_exact_monotonic(&uniref_probe)
                && let Some(cid) = view.cluster_id_for_seq(sid)
            {
                result.insert(stem.clone(), (sid, cid.get()));
            }
        }
    }

    // Second sequential pass for bare stems / `sp|<ACC>|` vaults (or misses from UniRef100).
    let mut bare_cursor = SortedStemJoinCursor::new(meta);
    let mut sp_cursor = SortedStemJoinCursor::new(meta);
    let mut sp_probe = String::with_capacity(32);
    let limit = NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN);

    for stem in sorted_stems {
        if result.contains_key(stem) {
            continue;
        }
        if let Some(sid) = bare_cursor.lookup_exact_monotonic(stem)
            && let Some(cid) = view.cluster_id_for_seq(sid)
        {
            result.insert(stem.clone(), (sid, cid.get()));
            continue;
        }
        let mut found: Option<SeqId> = None;
        sp_probe.clear();
        sp_probe.push_str("sp|");
        sp_probe.push_str(stem);
        sp_probe.push('|');
        sp_cursor.scan_stem_matches(&sp_probe, limit, |hit| {
            if found.is_none() {
                found = Some(hit.seq_id);
            }
        });
        if found.is_none()
            && let Some((sid, _)) = meta.lookup_accession_stem(stem, limit).into_iter().next()
        {
            found = Some(sid);
        }
        if let Some(sid) = found
            && let Some(cid) = view.cluster_id_for_seq(sid)
        {
            result.insert(stem.clone(), (sid, cid.get()));
        }
    }
    result
}
