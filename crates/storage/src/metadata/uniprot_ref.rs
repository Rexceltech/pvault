//! Upstream `UniProt` Reference Tables (`speclist.txt` & `uniprot_sprot.dat.gz`) for Joint Ingestion
//! (`pvault_storage::metadata::uniprot_ref`, `INV-UNIPROT-JOINT-PROVENANCE-4`).
//!
//! Provides a compact, zero-heap-string-per-entry in-memory reference table (`< 55 MiB` for
//! all `~572,000` reviewed `Swiss-Prot` entries + `~25,000` `speclist.txt` organism codes) that
//! enriches `.pvault` ingestion across `sprot`, `pfam`, and `uniref30`:
//! - Maps all `~25,000` 5-letter `UniProt` organism mnemonics (`ARATH`, `HUMAN`, `ECOLI`, ...)
//!   to exact NCBI `TaxId`s (`0` synthetic `>= 100_000_000` fallback IDs on valid `UniProt` codes).
//! - Normalizes bare `Swiss-Prot` entry-name headers (`>TPS11_ARATH ...`) in `ColabFold` `sprot`
//!   quartets into canonical `sp|<PRIMARY_ACC>|<ENTRY_NAME>` (`sp|Q9ZV48|TPS11_ARATH`).
//! - Enriches `PreDecomposedMemberMeta` with untruncated `GeneSymbol` (`NOTCH1`, `TP53BP1`),
//!   `ProteinExistence` (`PE 1..5`), `Reviewed` status, `EcNumber` (`DE EC=...`), and
//!   12-compartment `SubcellularLocationSet` (`CC -!- SUBCELLULAR LOCATION:`).
//! - Computes streaming FIPS 180-4 SHA-256 digests (`OwnedInputArtifact`) over the reference
//!   files during loading so Section 0 (`RawProvenanceBlock`) records cryptographic lineage.

use crate::metadata::accession::{
    SpeciesBuildHasher, SpeciesMnemonic, strip_canonical_accession_range_bytes,
};
use flate2::read::MultiGzDecoder;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::{
    CanonicalSpan0, EcNumber, GeneSymbol, OwnedInputArtifact, PolymerGapRun, ProteinExistence,
    Residue, SequenceTermini, Sha256Digest, StructureSource, SubcellularLocationSet, TaxId,
    VaultEntityKind,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

/// Stack-inline 16-byte uppercase ASCII key for `UniProt` accessions (`Q9ZV48`, `A0A024RBG1`)
/// and entry names (`TPS11_ARATH`, `1433B_HUMAN`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EntryKey16 {
    bytes: [u8; 16],
    len: u8,
}

impl std::hash::Hash for EntryKey16 {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let w0 = u64::from_ne_bytes([
            self.bytes[0],
            self.bytes[1],
            self.bytes[2],
            self.bytes[3],
            self.bytes[4],
            self.bytes[5],
            self.bytes[6],
            self.bytes[7],
        ]);
        let w1 = u64::from_ne_bytes([
            self.bytes[8],
            self.bytes[9],
            self.bytes[10],
            self.bytes[11],
            self.bytes[12],
            self.bytes[13],
            self.bytes[14],
            self.bytes[15],
        ]);
        state.write_u64(w0 ^ w1.rotate_left(31));
    }
}

impl EntryKey16 {
    #[inline]
    #[must_use]
    pub fn from_ascii_str(raw: &str) -> Option<Self> {
        Self::from_ascii_bytes(raw.trim().as_bytes())
    }

    #[inline]
    #[must_use]
    pub fn from_ascii_bytes(raw: &[u8]) -> Option<Self> {
        let trimmed = raw.trim_ascii();
        if trimmed.is_empty() || trimmed.len() > 16 {
            return None;
        }
        let mut bytes = [0u8; 16];
        for (idx, &b) in trimmed.iter().enumerate() {
            if !b.is_ascii_alphanumeric() && b != b'_' && b != b'-' {
                return None;
            }
            bytes[idx] = b.to_ascii_uppercase();
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "trimmed.len() is explicitly verified to be in 1..=16"
        )]
        let len = trimmed.len() as u8;
        Some(Self { bytes, len })
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// Compact fixed-size curated `Swiss-Prot` reference record (`INV-TERMINUS-PROVENANCE-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UniProtRefRecord {
    pub primary_acc: EntryKey16,
    pub entry_name: EntryKey16,
    pub gene_symbol: Option<GeneSymbol>,
    pub ec: Option<EcNumber>,
    pub tax_id: Option<TaxId>,
    pub locations: SubcellularLocationSet,
    pub pe: ProteinExistence,
    pub seq_len_aa: u32,
    pub is_fragment: bool,
    /// `true` iff `uniprot_sprot.dat` carries a curated `FT   SIGNAL` feature line (`FT TRANSMEM` ignored).
    pub has_curated_signal_peptide: bool,
    /// Exact 1-based cleavage end coordinate from `FT   SIGNAL   1..N` (`0` when absent or uncertain `?`).
    pub curated_signal_peptide_end: u16,
}

struct HashingReader<R> {
    inner: R,
    hasher: Sha256Hasher,
}

impl<R: Read> HashingReader<R> {
    #[inline]
    const fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256Hasher::new(),
        }
    }

    #[inline]
    fn into_artifact(self, file_name: String) -> OwnedInputArtifact {
        let byte_len = core::num::NonZeroU64::new(self.hasher.total_bytes())
            .unwrap_or(core::num::NonZeroU64::MIN);
        let raw = self.hasher.finalize_raw();
        OwnedInputArtifact {
            file_name,
            byte_len,
            sha256: Some(Sha256Digest::from_bytes_lossless_non_zero(raw)),
        }
    }
}

impl<R: Read> Read for HashingReader<R> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

/// Restorable rare genetically-encoded amino acid recorded from `uniprot_sprot.dat` `SQ` blocks
/// (`INV-UNIPROT-SEC-PYL-RESTORE-8`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecialResidueKind {
    /// Selenocysteine (`U`, 21st genetically encoded amino acid).
    Selenocysteine = 0,
    /// Pyrrolysine (`O`, 22nd genetically encoded amino acid).
    Pyrrolysine = 1,
}

impl SpecialResidueKind {
    #[inline]
    #[must_use]
    pub const fn into_residue(self) -> Residue {
        match self {
            Self::Selenocysteine => Residue::U,
            Self::Pyrrolysine => Residue::O,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_ascii_upper(self) -> u8 {
        match self {
            Self::Selenocysteine => b'U',
            Self::Pyrrolysine => b'O',
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_ascii_lower(self) -> u8 {
        match self {
            Self::Selenocysteine => b'u',
            Self::Pyrrolysine => b'o',
        }
    }
}

/// 0-based position and exact identity of a `U`/`O` residue inside a canonical `Swiss-Prot` sequence.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpecialResidueSite {
    pub pos: u16,
    pub residue: SpecialResidueKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SpecialResidueSpan {
    seq_len: u16,
    start: u32,
    len: u16,
}

/// In-memory reference lookup table populated from `speclist.txt` and `uniprot_sprot.dat[.gz]`.
#[derive(Debug, Default)]
pub struct UniProtReferenceTable {
    mnemonic_to_tax: HashMap<SpeciesMnemonic, TaxId, SpeciesBuildHasher>,
    records: Vec<UniProtRefRecord>,
    by_acc: HashMap<EntryKey16, u32, SpeciesBuildHasher>,
    by_entry: HashMap<EntryKey16, u32, SpeciesBuildHasher>,
    /// Flat 1D CSR payload of canonical `Swiss-Prot` Selenocysteine (`U`) & Pyrrolysine (`O`) sites
    /// (`< 64 KiB` RAM across all of `Swiss-Prot`, zero per-entry heap `Vec`s).
    special_sites_data: Vec<SpecialResidueSite>,
    /// Sparse `record_idx -> SpecialResidueSpan` index populated strictly for entries with `U`/`O`.
    special_sites_by_rec: HashMap<u32, SpecialResidueSpan, SpeciesBuildHasher>,
    artifacts: Vec<OwnedInputArtifact>,
}

static GLOBAL_UNIPROT_REF: OnceLock<RwLock<Option<Arc<UniProtReferenceTable>>>> = OnceLock::new();

/// Installs (or clears when `None`) the process-wide [`UniProtReferenceTable`] consulted during
/// `.pvault` ingestion.
pub fn set_global_uniprot_reference(table: Option<Arc<UniProtReferenceTable>>) {
    let lock = GLOBAL_UNIPROT_REF.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = lock.write() {
        *guard = table;
    }
}

/// Returns a clone of the active process-wide [`UniProtReferenceTable`], if installed.
#[inline]
#[must_use]
pub fn global_uniprot_reference() -> Option<Arc<UniProtReferenceTable>> {
    let lock = GLOBAL_UNIPROT_REF.get()?;
    lock.read().ok().and_then(|g| g.clone())
}

impl UniProtReferenceTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads `speclist.txt` and/or `uniprot_sprot.dat[.gz]` from `<dir>/.reference/` (or `<dir>/` directly)
    /// when present on disk. Returns `Ok(None)` if neither file exists.
    pub fn auto_discover(output_dir: &Path) -> anyhow::Result<Option<Arc<Self>>> {
        let ref_dir = output_dir.join(".reference");
        let speclist_path = [
            ref_dir.join("speclist.txt"),
            output_dir.join("speclist.txt"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        let sprot_dat_path = [
            ref_dir.join("uniprot_sprot.dat.gz"),
            ref_dir.join("uniprot_sprot.dat"),
            output_dir.join("uniprot_sprot.dat.gz"),
            output_dir.join("uniprot_sprot.dat"),
        ]
        .into_iter()
        .find(|p| p.is_file());

        if speclist_path.is_none() && sprot_dat_path.is_none() {
            return Ok(None);
        }

        let mut table = Self::new();
        if let Some(ref sp_path) = speclist_path {
            table.load_speclist_file(sp_path)?;
        }
        if let Some(ref dat_path) = sprot_dat_path {
            table.load_sprot_dat_file(dat_path)?;
        }
        Ok(Some(Arc::new(table)))
    }

    /// Loads `speclist.txt` and/or `uniprot_sprot.dat[.gz]` from explicit optional paths.
    pub fn load_from_paths(
        speclist_path: Option<&Path>,
        sprot_dat_path: Option<&Path>,
    ) -> anyhow::Result<Self> {
        let mut table = Self::new();
        if let Some(sp_path) = speclist_path {
            table.load_speclist_file(sp_path)?;
        }
        if let Some(dat_path) = sprot_dat_path {
            table.load_sprot_dat_file(dat_path)?;
        }
        Ok(table)
    }

    #[inline]
    #[must_use]
    pub fn mnemonic_count(&self) -> usize {
        self.mnemonic_to_tax.len()
    }

    #[inline]
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    #[inline]
    #[must_use]
    pub fn has_special_residues(&self) -> bool {
        !self.special_sites_by_rec.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn special_residue_entry_count(&self) -> usize {
        self.special_sites_by_rec.len()
    }

    #[inline]
    #[must_use]
    pub fn artifacts(&self) -> &[OwnedInputArtifact] {
        &self.artifacts
    }

    /// Parses `speclist.txt` from disk, recording its streaming SHA-256 [`OwnedInputArtifact`].
    pub fn load_speclist_file(&mut self, path: &Path) -> anyhow::Result<()> {
        let file = File::open(path)?;
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("speclist.txt")
            .to_string();
        let mut hashing = HashingReader::new(file);
        self.parse_speclist_reader(&mut hashing)?;
        // Drain any trailing unread bytes so the SHA-256 covers the exact file.
        let _ = std::io::copy(&mut hashing, &mut std::io::sink())?;
        self.artifacts.push(hashing.into_artifact(filename));
        Ok(())
    }

    /// Parses `speclist.txt` lines from any `Read` stream.
    pub fn parse_speclist_reader<R: Read>(&mut self, reader: R) -> anyhow::Result<()> {
        let mut buf_reader = BufReader::with_capacity(64 * 1024, reader);
        let mut line = String::with_capacity(256);
        while buf_reader.read_line(&mut line)? > 0 {
            self.parse_speclist_line(&line);
            line.clear();
        }
        Ok(())
    }

    fn parse_speclist_line(&mut self, line: &str) {
        let first_byte = line.as_bytes().first().copied().unwrap_or(b' ');
        if !first_byte.is_ascii_uppercase() && !first_byte.is_ascii_digit() {
            return;
        }
        let mut iter = line.split_ascii_whitespace();
        let (Some(code_tok), Some(kingdom_tok), Some(tax_tok)) =
            (iter.next(), iter.next(), iter.next())
        else {
            return;
        };
        if code_tok.len() > 5
            || kingdom_tok.len() != 1
            || !matches!(kingdom_tok.as_bytes()[0], b'A' | b'B' | b'E' | b'V' | b'O')
        {
            return;
        }
        let Some(tax_str) = tax_tok.strip_suffix(':') else {
            return;
        };
        let Ok(raw_tax) = tax_str.parse::<u32>() else {
            return;
        };
        if let (Some(mnemonic), Some(tid)) = (
            SpeciesMnemonic::from_ascii_str(code_tok),
            TaxId::new(raw_tax),
        ) {
            self.mnemonic_to_tax.insert(mnemonic, tid);
        }
    }

    /// Stream-parses `uniprot_sprot.dat.gz` (or uncompressed `.dat`) from disk, recording its
    /// streaming SHA-256 [`OwnedInputArtifact`].
    pub fn load_sprot_dat_file(&mut self, path: &Path) -> anyhow::Result<()> {
        let file = File::open(path)?;
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("uniprot_sprot.dat.gz")
            .to_string();
        let is_gz = Path::new(&filename)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
        let mut hashing = HashingReader::new(file);
        if is_gz {
            let gz = MultiGzDecoder::new(&mut hashing);
            self.parse_sprot_dat_reader(gz)?;
        } else {
            self.parse_sprot_dat_reader(&mut hashing)?;
        }
        let _ = std::io::copy(&mut hashing, &mut std::io::sink())?;
        self.artifacts.push(hashing.into_artifact(filename));
        Ok(())
    }

    /// Stream-parses `Swiss-Prot` `.dat` entries from an uncompressed `Read` stream.
    pub fn parse_sprot_dat_reader<R: Read>(&mut self, reader: R) -> anyhow::Result<()> {
        let mut buf_reader = BufReader::with_capacity(128 * 1024, reader);
        let mut line = Vec::with_capacity(256);
        let mut builder = SprotEntryBuilder::default();

        while buf_reader.read_until(b'\n', &mut line)? > 0 {
            if let Ok(s) = core::str::from_utf8(&line) {
                let trimmed = s.trim_end_matches(['\r', '\n']);
                if trimmed == "//" {
                    builder.finish_into(self);
                } else {
                    builder.feed_line(trimmed);
                }
            }
            line.clear();
        }
        if builder.has_data() {
            builder.finish_into(self);
        }
        Ok(())
    }

    /// Resolves a `1..=5` char `UniProt` organism mnemonic (e.g. `"ARATH"`, `"HUMAN"`) to its
    /// NCBI [`TaxId`].
    #[inline]
    #[must_use]
    pub fn lookup_mnemonic_tax_id(&self, mnemonic: &str) -> Option<TaxId> {
        let mut upper = [0u8; 8];
        let bytes = mnemonic.trim().as_bytes();
        if bytes.is_empty() || bytes.len() > 5 {
            return None;
        }
        for (i, &b) in bytes.iter().enumerate() {
            upper[i] = b.to_ascii_uppercase();
        }
        let key = SpeciesMnemonic::from_ascii_bytes(&upper[..bytes.len()])?;
        self.mnemonic_to_tax.get(&key).copied()
    }

    /// Collects all NCBI `TaxId`s whose `UniProt` mnemonic satisfies `pred` in a single
    /// $O(N_{\text{speclist}})$ pass with zero per-entry heap allocations (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
    pub fn collect_matching_mnemonic_tax_ids(
        &self,
        mut pred: impl FnMut(&str) -> bool,
        out: &mut Vec<u32>,
    ) {
        for (mnemonic, &tid) in &self.mnemonic_to_tax {
            if pred(mnemonic.as_str()) {
                out.push(tid.get());
            }
        }
    }

    #[inline]
    #[must_use]
    fn lookup_index_by_token(&self, token: &str) -> Option<u32> {
        let key = EntryKey16::from_ascii_str(token)?;
        self.by_acc
            .get(&key)
            .or_else(|| self.by_entry.get(&key))
            .copied()
    }

    /// Looks up a [`UniProtRefRecord`] by exact primary/secondary accession (`"Q9ZV48"`) or
    /// entry name (`"TPS11_ARATH"`).
    #[inline]
    #[must_use]
    pub fn lookup_by_token(&self, token: &str) -> Option<&UniProtRefRecord> {
        let idx = self.lookup_index_by_token(token)?;
        self.records.get(idx as usize)
    }

    #[must_use]
    fn lookup_member_index(&self, accession: &str, description: &str) -> Option<u32> {
        if self.records.is_empty() {
            return None;
        }
        let trimmed = accession.trim();
        let (base_bytes, _) = strip_canonical_accession_range_bytes(trimmed.as_bytes());
        let base = &trimmed[..base_bytes.len()];
        let base_no_ver = base.split('.').next().unwrap_or(base);

        // 1. `sp|<ACC>|<ENTRY>` or `tr|<ACC>|<ENTRY>`
        if let Some(after_db) = base_no_ver
            .strip_prefix("sp|")
            .or_else(|| base_no_ver.strip_prefix("tr|"))
        {
            if let Some((acc_part, entry_part)) = after_db.split_once('|') {
                let acc_clean = acc_part.split('.').next().unwrap_or(acc_part);
                if let Some(idx) = self.lookup_index_by_token(acc_clean) {
                    return Some(idx);
                }
                if let Some(idx) = self.lookup_index_by_token(entry_part) {
                    return Some(idx);
                }
            } else if let Some(idx) = self.lookup_index_by_token(after_db) {
                return Some(idx);
            }
        }

        // 2. Strip optional `UniRef100_` / `UniRef90_` / `UniRef50_` prefix
        let uniref_stripped = base_no_ver
            .strip_prefix("UniRef100_")
            .or_else(|| base_no_ver.strip_prefix("UniRef90_"))
            .or_else(|| base_no_ver.strip_prefix("UniRef50_"))
            .unwrap_or(base_no_ver);

        if let Some(idx) = self.lookup_index_by_token(uniref_stripped) {
            return Some(idx);
        }

        // 3. `<ACC>_<SPECIES>` (e.g. Pfam `Q9ZV48_ARATH` where `<ACC>` is the primary accession)
        if let Some((stem, _)) = uniref_stripped.rsplit_once('_')
            && let Some(idx) = self.lookup_index_by_token(stem)
        {
            return Some(idx);
        }

        // 4. Fallback: `RepID=<ENTRY>` in UniRef description
        if let Some(rep_pos) = description.find("RepID=") {
            let after = &description[rep_pos + 6..];
            let rep_tok = after.split_whitespace().next().unwrap_or(after);
            if let Some(idx) = self.lookup_index_by_token(rep_tok) {
                return Some(idx);
            }
        }

        None
    }

    /// Resolves a sequence's [`UniProtRefRecord`] from its header `accession` (`sp|Q9ZV48|TPS11_ARATH`,
    /// `UniRef100_Q9ZV48`, `Q9ZV48_ARATH/1-120`, or bare `TPS11_ARATH`) and optional `description`
    /// (`RepID=TPS11_ARATH`).
    #[must_use]
    pub fn lookup_member(&self, accession: &str, description: &str) -> Option<&UniProtRefRecord> {
        let idx = self.lookup_member_index(accession, description)?;
        self.records.get(idx as usize)
    }

    /// Resolves the canonical `(seq_len, &[SpecialResidueSite])` slice for a full-length sequence,
    /// failing closed on non-canonical splice isoforms (`-<N>`, `N >= 2`), shifted `/start-end`
    /// domain slices (`start != 1`), or entries lacking `U`/`O` sites (`INV-UNIPROT-SEC-PYL-RESTORE-8`).
    #[must_use]
    pub fn lookup_canonical_special_sites(
        &self,
        accession: &str,
        description: &str,
    ) -> Option<(u16, &[SpecialResidueSite])> {
        if self.special_sites_by_rec.is_empty() {
            return None;
        }
        let trimmed = accession.trim();
        let (base_bytes, range_opt) = strip_canonical_accession_range_bytes(trimmed.as_bytes());
        if range_opt.is_some_and(|r| r.start != 1) {
            return None;
        }
        let base = &trimmed[..base_bytes.len()];
        let lookup_acc: Cow<'_, str> = match inspect_uniprot_isoform_suffix(base) {
            IsoformCheck::NonCanonical => return None,
            IsoformCheck::CanonicalIsoform1(stripped) => Cow::Owned(stripped),
            IsoformCheck::None => Cow::Borrowed(base),
        };
        let rec_idx = self.lookup_member_index(&lookup_acc, description)?;
        let span = self.special_sites_by_rec.get(&rec_idx)?;
        let start = span.start as usize;
        let end = start.checked_add(usize::from(span.len))?;
        let sites = self.special_sites_data.get(start..end)?;
        Some((span.seq_len, sites))
    }

    /// Restores canonical `Swiss-Prot` Selenocysteine (`U`) and Pyrrolysine (`O`) residues at masked
    /// `Residue::X` positions in `residues` when `(accession, description)` resolves to a reviewed
    /// canonical entry with exact matching `seq_len` (`INV-UNIPROT-SEC-PYL-RESTORE-8`).
    ///
    /// Fast-path: returns `0` immediately in $O(1)$ when `special_sites_by_rec` is empty or
    /// `residues` contains no `Residue::X`.
    #[inline]
    pub fn restore_special_residues_in_place(
        &self,
        accession: &str,
        description: &str,
        residues: &mut [Residue],
    ) -> usize {
        if self.special_sites_by_rec.is_empty() || !residues.contains(&Residue::X) {
            return 0;
        }
        let Some((expected_len, sites)) =
            self.lookup_canonical_special_sites(accession, description)
        else {
            return 0;
        };
        if residues.len() != usize::from(expected_len) {
            return 0;
        }
        let mut restored = 0usize;
        for &site in sites {
            if let Some(slot) = residues.get_mut(usize::from(site.pos))
                && *slot == Residue::X
            {
                *slot = site.residue.into_residue();
                restored += 1;
            }
        }
        restored
    }

    /// Case-preserving `.a3m` ASCII restoration helper (`INV-UNIPROT-SEC-PYL-RESTORE-8`):
    /// returns `Some(patched_bytes)` iff `slices` contains an `'X'`/`'x'` at a canonical `U`/`O`
    /// non-gap residue index (`A..=Z | a..=z`, ignoring gaps `'-'`, `'.'`, whitespace) and the total
    /// non-gap residue count equals `expected_len`. Preserves uppercase match (`X -> U/O`) and
    /// lowercase insertion (`x -> u/o`) casing identically.
    #[must_use]
    pub fn restore_special_residues_a3m_slices(
        &self,
        accession: &str,
        description: &str,
        slices: &[&[u8]],
    ) -> Option<Vec<u8>> {
        if self.special_sites_by_rec.is_empty()
            || !slices
                .iter()
                .any(|s| s.iter().any(|&b| b == b'X' || b == b'x'))
        {
            return None;
        }
        let (expected_len, sites) = self.lookup_canonical_special_sites(accession, description)?;
        let expected_usize = usize::from(expected_len);

        let mut total_bytes = 0usize;
        let mut res_count = 0usize;
        let mut site_idx = 0usize;
        let mut any_match = false;
        for &slice in slices {
            total_bytes += slice.len();
            for &b in slice {
                if b.is_ascii_alphabetic() {
                    if site_idx < sites.len() && usize::from(sites[site_idx].pos) == res_count {
                        if b == b'X' || b == b'x' {
                            any_match = true;
                        }
                        site_idx += 1;
                    }
                    res_count += 1;
                }
            }
        }
        if res_count != expected_usize || !any_match {
            return None;
        }

        let mut patched = Vec::with_capacity(total_bytes);
        let mut res_pos = 0usize;
        let mut patch_idx = 0usize;
        for &slice in slices {
            for &b in slice {
                if b.is_ascii_alphabetic() {
                    let out_b = if patch_idx < sites.len()
                        && usize::from(sites[patch_idx].pos) == res_pos
                    {
                        let kind = sites[patch_idx].residue;
                        patch_idx += 1;
                        if b == b'X' {
                            kind.to_ascii_upper()
                        } else if b == b'x' {
                            kind.to_ascii_lower()
                        } else {
                            b
                        }
                    } else {
                        b
                    };
                    patched.push(out_b);
                    res_pos += 1;
                } else {
                    patched.push(b);
                }
            }
        }
        Some(patched)
    }

    /// Resolves the [`UniProtRefRecord`] for a `.p3d` structural chain, probing
    /// `secondary_accession` then `accession` via [`Self::lookup_member`] with an automatic
    /// fallback to AFDB-stripped tokens (`AF-`, `-model_v*`, and `-F<N>` multi-window suffixes).
    #[must_use]
    pub fn lookup_p3d_chain(
        &self,
        accession: &str,
        secondary_accession: Option<&str>,
        description: &str,
    ) -> Option<&UniProtRefRecord> {
        secondary_accession
            .filter(|s| !s.trim().is_empty())
            .and_then(|sec| {
                self.lookup_member(sec, description)
                    .or_else(|| self.lookup_by_token(strip_afdb_accession_decorations(sec)))
            })
            .or_else(|| {
                self.lookup_member(accession, description)
                    .or_else(|| self.lookup_by_token(strip_afdb_accession_decorations(accession)))
            })
    }

    /// Resolves the authoritative [`pvault_core::biophysics::SignalPeptideOverride`] for a member
    /// being ingested into a curated `Swiss-Prot` (`sprot2503`) vault (`INV-SP-CURATED-HYDRATION-PARITY`).
    ///
    /// Reviewed entries with `FT   SIGNAL   1..N` receive `Curated { has_signal_peptide: true, cleavage_end: Some(N) }`;
    /// entries with `FT   SIGNAL   1..?` receive `Curated { has_signal_peptide: true, cleavage_end: None }`;
    /// entries without `FT   SIGNAL` receive `Curated { has_signal_peptide: false, cleavage_end: None }`.
    #[inline]
    #[must_use]
    pub fn resolve_curated_signal_peptide_override(
        &self,
        accession: &str,
        description: &str,
    ) -> pvault_core::biophysics::SignalPeptideOverride {
        match self.lookup_member(accession, description) {
            Some(rec) => pvault_core::biophysics::SignalPeptideOverride::curated_with_end(
                rec.has_curated_signal_peptide,
                rec.curated_signal_peptide_end,
            ),
            None => pvault_core::biophysics::SignalPeptideOverride::curated_flag(false),
        }
    }

    /// Rewrites a bare `Swiss-Prot` entry name (`"TPS11_ARATH"`, `"TPS11_ARATH/1-300"`) or Pfam
    /// `<ACC>_<SPECIES>` header (`"P46531_HUMAN/19-56"`) into canonical
    /// `"sp|<PRIMARY_ACC>|<ENTRY_NAME>[/<START>-<END>]"` (`INV-SPROT-CANONICAL-PIPE-ACC-2`).
    #[must_use]
    pub fn normalize_sprot_accession<'a>(&self, accession: &'a str) -> Cow<'a, str> {
        let leading_ws_len = accession.len() - accession.trim_start().len();
        let trimmed = accession.trim();
        let (base_bytes, _) = strip_canonical_accession_range_bytes(trimmed.as_bytes());
        let base = &trimmed[..base_bytes.len()];
        let range_suffix = &trimmed[base_bytes.len()..];
        if base.is_empty()
            || base.starts_with("sp|")
            || base.starts_with("tr|")
            || base.starts_with("UniRef")
            || base.contains('/')
            || base.contains('|')
        {
            return Cow::Borrowed(accession);
        }
        let base_no_ver = base.split('.').next().unwrap_or(base);
        let rec_opt = EntryKey16::from_ascii_str(base_no_ver)
            .and_then(|key| self.by_entry.get(&key).or_else(|| self.by_acc.get(&key)))
            .and_then(|&idx| self.records.get(idx as usize))
            .or_else(|| {
                let (stem, sp) = base_no_ver.rsplit_once('_')?;
                let rec = self.lookup_by_token(stem)?;
                rec.entry_name
                    .as_str()
                    .rsplit_once('_')
                    .filter(|(_, entry_sp)| entry_sp.eq_ignore_ascii_case(sp))
                    .map(|_| rec)
            });
        let Some(rec) = rec_opt else {
            return Cow::Borrowed(accession);
        };
        let primary = rec.primary_acc.as_str();
        let entry = rec.entry_name.as_str();
        if primary.is_empty() || entry.is_empty() {
            return Cow::Borrowed(accession);
        }
        let prefix_ws = &accession[..leading_ws_len];
        Cow::Owned(format!("{prefix_ws}sp|{primary}|{entry}{range_suffix}"))
    }
}

/// Zero-allocation header enrichment helper that returns `Cow::Borrowed(accession)` in the common
/// case when `accession` is not rewritten to `sp|<ACC>|<ENTRY>`, while still upgrading missing or
/// synthetic `tax_id`s from the active [`UniProtReferenceTable`].
#[inline]
#[must_use]
pub fn enrich_borrowed_header<'a>(
    accession: &'a str,
    description: &str,
    tax_id: &mut Option<TaxId>,
) -> Cow<'a, str> {
    let Some(ref_table) = global_uniprot_reference() else {
        return Cow::Borrowed(accession);
    };
    let norm = ref_table.normalize_sprot_accession(accession);
    let needs_tax =
        tax_id.is_none_or(|t| t.get() >= crate::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE);
    if needs_tax {
        if let Some(rec) = ref_table.lookup_member(&norm, description)
            && rec.tax_id.is_some()
        {
            *tax_id = rec.tax_id;
            return norm;
        }
        if let Some(tid) = crate::metadata::extract_uniprot_mnemonic_tax_id(&norm)
            && tid.get() < crate::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
        {
            *tax_id = Some(tid);
        }
    }
    norm
}

/// Enriches `(accession, tax_id)` in-place using the active global [`UniProtReferenceTable`] when
/// installed:
/// 1. Normalizes bare `Swiss-Prot` entry-name accessions (`TPS11_ARATH` -> `sp|Q9ZV48|TPS11_ARATH`).
/// 2. Upgrades missing (`None`) or synthetic (`>= 100_000_000`) `tax_id`s to the exact curated
///    NCBI `TaxId` from `uniprot_sprot.dat` or `speclist.txt`.
#[inline]
pub fn enrich_member_header_in_place(
    accession: &mut String,
    description: &str,
    tax_id: &mut Option<TaxId>,
) {
    if let Cow::Owned(normalized) = enrich_borrowed_header(accession, description, tax_id) {
        *accession = normalized;
    }
}

#[derive(Debug, PartialEq, Eq)]
enum IsoformCheck {
    None,
    CanonicalIsoform1(String),
    NonCanonical,
}

#[inline]
fn classify_token_isoform(tok: &str) -> Option<(&str, u32)> {
    let clean = tok.split('.').next().unwrap_or(tok);
    let (head, iso_str) = clean.rsplit_once('-')?;
    if head.is_empty() || iso_str.is_empty() || !iso_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let iso_num = iso_str.parse::<u32>().ok()?;
    Some((head, iso_num))
}

/// Inspects a range-stripped accession token for an explicit `UniProt` splice isoform suffix (`-<N>`).
/// Returns [`IsoformCheck::NonCanonical`] for `N >= 2` (or `0`) so `U`/`O` restoration fails closed
/// instead of falling back to canonical `entry_name`, and [`IsoformCheck::CanonicalIsoform1`] with
/// `-1` stripped for explicit canonical isoform 1 (`P07203-1`, `sp|P07203-1|GPX1_HUMAN`).
fn inspect_uniprot_isoform_suffix(base: &str) -> IsoformCheck {
    if let Some(prefix) = base
        .get(..3)
        .filter(|p| p.eq_ignore_ascii_case("sp|") || p.eq_ignore_ascii_case("tr|"))
    {
        let after = &base[3..];
        let (acc_part, rest) = after
            .split_once('|')
            .map_or((after, None), |(a, r)| (a, Some(r)));
        if let Some((head, iso_num)) = classify_token_isoform(acc_part) {
            if iso_num == 1 {
                let stripped = match rest {
                    Some(entry) => format!("{prefix}{head}|{entry}"),
                    None => format!("{prefix}{head}"),
                };
                return IsoformCheck::CanonicalIsoform1(stripped);
            }
            return IsoformCheck::NonCanonical;
        }
        return IsoformCheck::None;
    }

    let (uniref_prefix, body) = if let Some(rest) = base.strip_prefix("UniRef100_") {
        ("UniRef100_", rest)
    } else if let Some(rest) = base.strip_prefix("UniRef90_") {
        ("UniRef90_", rest)
    } else if let Some(rest) = base.strip_prefix("UniRef50_") {
        ("UniRef50_", rest)
    } else {
        ("", base)
    };

    if let Some((head, iso_num)) = classify_token_isoform(body) {
        return if iso_num == 1 {
            IsoformCheck::CanonicalIsoform1(format!("{uniref_prefix}{head}"))
        } else {
            IsoformCheck::NonCanonical
        };
    }
    if let Some((stem, sp)) = body.rsplit_once('_')
        && let Some((head, iso_num)) = classify_token_isoform(stem)
    {
        return if iso_num == 1 {
            IsoformCheck::CanonicalIsoform1(format!("{uniref_prefix}{head}_{sp}"))
        } else {
            IsoformCheck::NonCanonical
        };
    }
    IsoformCheck::None
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum SprotParserSection {
    #[default]
    Header,
    SubcellularLocation,
    Sequence,
}

#[derive(Default)]
struct SprotEntryBuilder {
    entry_name: Option<EntryKey16>,
    primary_acc: Option<EntryKey16>,
    secondary_accs: Vec<EntryKey16>,
    gene_symbol: Option<GeneSymbol>,
    fallback_locus_gene: Option<GeneSymbol>,
    ec: Option<EcNumber>,
    tax_id: Option<TaxId>,
    locations: SubcellularLocationSet,
    pe: ProteinExistence,
    seq_len_aa: u32,
    is_fragment: bool,
    has_curated_signal_peptide: bool,
    curated_signal_peptide_end: u16,
    section: SprotParserSection,
    sq_pos: u32,
    special_residues: Vec<SpecialResidueSite>,
}

impl SprotEntryBuilder {
    #[inline]
    const fn has_data(&self) -> bool {
        self.entry_name.is_some() || self.primary_acc.is_some()
    }

    fn reset(&mut self) {
        self.entry_name = None;
        self.primary_acc = None;
        self.secondary_accs.clear();
        self.gene_symbol = None;
        self.fallback_locus_gene = None;
        self.ec = None;
        self.tax_id = None;
        self.locations = SubcellularLocationSet::EMPTY;
        self.pe = ProteinExistence::Unknown;
        self.seq_len_aa = 0;
        self.is_fragment = false;
        self.has_curated_signal_peptide = false;
        self.curated_signal_peptide_end = 0;
        self.section = SprotParserSection::Header;
        self.sq_pos = 0;
        self.special_residues.clear();
    }

    fn feed_line(&mut self, line: &str) {
        if line.len() < 5 {
            return;
        }
        let tag = &line.as_bytes()[..5];
        let body = &line[5..];
        if tag == b"     " {
            if self.section == SprotParserSection::Sequence {
                self.feed_sq_sequence_line(body);
            }
            return;
        }
        if tag == b"CC   " {
            self.feed_cc_line(body);
            return;
        }
        self.section = SprotParserSection::Header;
        match tag {
            b"ID   " => self.feed_id_line(body),
            b"AC   " => self.feed_ac_line(body),
            b"DE   " => {
                if self.ec.is_none() {
                    self.ec = EcNumber::extract_from_description(body);
                }
                if !self.is_fragment && de_line_has_fragment_flag(body) {
                    self.is_fragment = true;
                }
            }
            b"GN   " => {
                if self.gene_symbol.is_none()
                    && let Some(sym) = extract_gn_field_token(body, "Name=")
                {
                    self.gene_symbol = Some(sym);
                }
                if self.fallback_locus_gene.is_none() {
                    self.fallback_locus_gene = extract_gn_field_token(body, "OrderedLocusNames=")
                        .or_else(|| extract_gn_field_token(body, "ORFNames="));
                }
            }
            b"OX   " => self.feed_ox_line(body),
            b"PE   " => {
                if self.pe == ProteinExistence::Unknown
                    && let Some(&first_b) = body.trim_start().as_bytes().first()
                    && first_b.is_ascii_digit()
                    && let Some(pe) = ProteinExistence::from_u8(first_b - b'0')
                {
                    self.pe = pe;
                }
            }
            b"FT   " => self.feed_ft_line(body),
            b"SQ   " => {
                self.section = SprotParserSection::Sequence;
                self.sq_pos = 0;
                self.special_residues.clear();
            }
            _ => {}
        }
    }

    fn feed_id_line(&mut self, body: &str) {
        if self.entry_name.is_none()
            && let Some(first_tok) = body.split_ascii_whitespace().next()
        {
            let clean = first_tok.trim_end_matches(';');
            self.entry_name = EntryKey16::from_ascii_str(clean);
        }
        if self.seq_len_aa == 0 {
            self.seq_len_aa = parse_id_line_seq_len_aa(body);
        }
    }

    fn feed_ac_line(&mut self, body: &str) {
        for raw_tok in body.split(';') {
            let tok = raw_tok.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some(key) = EntryKey16::from_ascii_str(tok) {
                if self.primary_acc.is_none() {
                    self.primary_acc = Some(key);
                } else {
                    self.secondary_accs.push(key);
                }
            }
        }
    }

    fn feed_ox_line(&mut self, body: &str) {
        if self.tax_id.is_none()
            && let Some(pos) = body.find("NCBI_TaxID=")
        {
            let after = &body[pos + 11..];
            let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits_len > 0
                && let Ok(raw_tid) = after[..digits_len].parse::<u32>()
            {
                self.tax_id = TaxId::new(raw_tid);
            }
        }
    }

    #[inline]
    fn feed_sq_sequence_line(&mut self, body: &str) {
        for &b in body.as_bytes() {
            if b.is_ascii_alphabetic() {
                let up = b.to_ascii_uppercase();
                let kind = if up == b'U' {
                    Some(SpecialResidueKind::Selenocysteine)
                } else if up == b'O' {
                    Some(SpecialResidueKind::Pyrrolysine)
                } else {
                    None
                };
                if let Some(residue) = kind
                    && let Ok(pos) = u16::try_from(self.sq_pos)
                {
                    self.special_residues
                        .push(SpecialResidueSite { pos, residue });
                }
                self.sq_pos = self.sq_pos.saturating_add(1);
            }
        }
    }

    fn feed_cc_line(&mut self, body: &str) {
        let cc_trimmed = body.trim_start();
        if let Some(topic_rest) = cc_trimmed.strip_prefix("-!- ") {
            if let Some(loc_rest) = topic_rest.strip_prefix("SUBCELLULAR LOCATION:") {
                self.section = if loc_rest.contains("Note=") {
                    SprotParserSection::Header
                } else {
                    SprotParserSection::SubcellularLocation
                };
                self.locations.add_from_uniprot_cc_line(loc_rest);
            } else {
                self.section = SprotParserSection::Header;
            }
        } else if self.section == SprotParserSection::SubcellularLocation {
            self.locations.add_from_uniprot_cc_line(cc_trimmed);
            if cc_trimmed.contains("Note=") {
                self.section = SprotParserSection::Header;
            }
        }
    }

    fn feed_ft_line(&mut self, body: &str) {
        // Parse strictly curated `FT   SIGNAL` lines (NEVER `FT   TRANSMEM`).
        if let Some(after_sig) = body.strip_prefix("SIGNAL")
            && after_sig
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_whitespace)
        {
            self.has_curated_signal_peptide = true;
            if self.curated_signal_peptide_end == 0
                && let Some(end_pos) = parse_ft_signal_end_pos(after_sig)
            {
                self.curated_signal_peptide_end = end_pos;
            }
        }
    }

    fn finish_into(&mut self, table: &mut UniProtReferenceTable) {
        let primary_acc = self.primary_acc.or(self.entry_name);
        let entry_name = self.entry_name.or(self.primary_acc);
        if let (Some(primary_acc), Some(entry_name)) = (primary_acc, entry_name)
            && let Ok(idx) = u32::try_from(table.records.len())
        {
            let tax_id = self.tax_id.or_else(|| {
                let (_, mnemonic) = entry_name.as_str().rsplit_once('_')?;
                table.lookup_mnemonic_tax_id(mnemonic)
            });
            let rec = UniProtRefRecord {
                primary_acc,
                entry_name,
                gene_symbol: self.gene_symbol.or(self.fallback_locus_gene),
                ec: self.ec,
                tax_id,
                locations: self.locations,
                pe: self.pe,
                seq_len_aa: self.seq_len_aa,
                is_fragment: self.is_fragment,
                has_curated_signal_peptide: self.has_curated_signal_peptide,
                curated_signal_peptide_end: self.curated_signal_peptide_end,
            };
            table.records.push(rec);
            table.by_acc.insert(primary_acc, idx);
            table.by_entry.insert(entry_name, idx);
            for &sec in &self.secondary_accs {
                table.by_acc.entry(sec).or_insert(idx);
            }
            if !self.special_residues.is_empty()
                && self.sq_pos > 0
                && (self.seq_len_aa == 0 || self.sq_pos == self.seq_len_aa)
                && let Ok(seq_len) = u16::try_from(self.sq_pos)
                && let Ok(start) = u32::try_from(table.special_sites_data.len())
                && let Ok(len) = u16::try_from(self.special_residues.len())
            {
                table
                    .special_sites_data
                    .extend_from_slice(&self.special_residues);
                table.special_sites_by_rec.insert(
                    idx,
                    SpecialResidueSpan {
                        seq_len,
                        start,
                        len,
                    },
                );
            }
        }
        self.reset();
    }
}

/// Extracts the exact 1-based end coordinate from a `UniProt` `FT   SIGNAL` location body:
/// supports both modern range syntax (`"  1..24"`, `"  <1..20"`, `"  1..?"`) and legacy
/// fixed-column syntax (`"  1  24"`). Returns `None` when uncertain (`?`, `>N`) or invalid.
#[inline]
fn parse_ft_signal_end_pos(after_signal: &str) -> Option<u16> {
    let mut toks = after_signal.split_ascii_whitespace();
    let first = toks.next()?;
    let end_str = if let Some((_, rhs)) = first.split_once("..") {
        rhs
    } else {
        toks.next()?
    };
    if end_str.is_empty() || !end_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val: u16 = end_str.parse().ok()?;
    (val > 0).then_some(val)
}

#[inline]
fn parse_id_line_seq_len_aa(body: &str) -> u32 {
    let mut prev = "";
    for tok in body.split_ascii_whitespace() {
        if (tok.eq_ignore_ascii_case("AA.")
            || tok.eq_ignore_ascii_case("AA")
            || tok.eq_ignore_ascii_case("AA;"))
            && let Ok(n) = prev.parse::<u32>()
        {
            return n;
        }
        prev = tok;
    }
    0
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    crate::metadata::index::contains_ascii_case_insensitive(haystack, needle_lower)
}

/// Returns `true` when a FASTA / `UniProt` / `UniRef` / Stockholm description carries an explicit
/// `(Fragment)` or `(Fragments)` completeness marker (`INV-TERMINUS-PROVENANCE-1`).
#[inline]
#[must_use]
pub fn has_fragment_flag_in_description(description: &str) -> bool {
    let bytes = description.as_bytes();
    contains_ascii_case_insensitive(bytes, b"(fragment)")
        || contains_ascii_case_insensitive(bytes, b"(fragments)")
}

#[inline]
fn de_line_has_fragment_flag(body: &str) -> bool {
    let trimmed = body.trim_start();
    if let Some(flags_rest) = trimmed.strip_prefix("Flags:") {
        return flags_rest.split(';').any(|tok| {
            let head = tok.split_ascii_whitespace().next().unwrap_or("");
            head.eq_ignore_ascii_case("Fragment") || head.eq_ignore_ascii_case("Fragments")
        });
    }
    has_fragment_flag_in_description(trimmed)
}

/// Resolves biological [`SequenceTermini`] for a `.pvault` entry according to its
/// [`VaultEntityKind`], accession coordinate suffix (`/start-end`), prose description
/// (`(Fragment)` / `(Fragments)`), and optional [`UniProtReferenceTable`] (`INV-TERMINUS-PROVENANCE-1`).
#[must_use]
pub fn resolve_sequence_termini(
    entity_kind: VaultEntityKind,
    accession: &str,
    description: &str,
    ref_table: Option<&UniProtReferenceTable>,
) -> SequenceTermini {
    if has_fragment_flag_in_description(description) {
        return SequenceTermini::NONE;
    }
    let ref_record = ref_table.and_then(|t| t.lookup_member(accession, description));
    if ref_record.is_some_and(|r| r.is_fragment) {
        return SequenceTermini::NONE;
    }
    let (_, range_opt) = strip_canonical_accession_range_bytes(accession.trim().as_bytes());
    match (entity_kind, range_opt) {
        (_, Some(range)) => {
            let intact_n = range.start == 1;
            let intact_c = ref_record.is_some_and(|r| {
                !r.is_fragment && r.seq_len_aa > 0 && u32::from(range.end()) == r.seq_len_aa
            });
            SequenceTermini::from_flags(intact_n, intact_c)
        }
        (VaultEntityKind::DomainSlice, None) => SequenceTermini::NONE,
        (VaultEntityKind::FullLengthProtein, None) => SequenceTermini::BOTH_INTACT,
    }
}

/// Returns `true` when `accession` identifies an `AlphaFold` multi-window tile at window `>= 2`
/// (e.g. `P0A6F5-F2`, `AF-P0A6F5-F2`, or `AF-P0A6F5-F12-model_v4`).
#[must_use]
pub fn is_afdb_multi_window_tile(accession: &str) -> bool {
    let trimmed = accession.trim();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'-' && matches!(bytes[i + 1], b'F' | b'f') {
            let d_start = i + 2;
            let mut d_end = d_start;
            while d_end < bytes.len() && bytes[d_end].is_ascii_digit() {
                d_end += 1;
            }
            if d_end > d_start
                && (d_end == bytes.len() || bytes[d_end] == b'-')
                && let Ok(frag_num) = trimmed[d_start..d_end].parse::<u32>()
                && frag_num >= 2
            {
                return true;
            }
            i = d_end;
        } else {
            i += 1;
        }
    }
    false
}

#[inline]
fn strip_afdb_accession_decorations(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("AF-").or_else(|| s.strip_prefix("af-")) {
        s = rest;
    }
    if let Some((before_model, _)) = s.split_once("-model_") {
        s = before_model;
    }
    if let Some(dash) = s.rfind('-') {
        let tail = &s[dash + 1..];
        if let Some(digits) = tail.strip_prefix('F').or_else(|| tail.strip_prefix('f'))
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            return &s[..dash];
        }
    }
    s
}

/// Cohesive input descriptor for resolving `.p3d` / `.p3d.p1d` chain [`SequenceTermini`]
/// (`INV-TERMINUS-PROVENANCE-1`).
#[derive(Copy, Clone, Debug)]
pub struct P3dChainTerminiInput<'a> {
    pub span: CanonicalSpan0,
    pub gap_runs: &'a [PolymerGapRun],
    pub full_chain_len: u32,
    pub source: StructureSource,
    pub accession: &'a str,
    pub secondary_accession: Option<&'a str>,
    pub description: &'a str,
}

/// Resolves biological [`SequenceTermini`] for a 3D structural chain in `.p3d` / `.p3d.p1d`
/// from its canonical span, internal unmodeled gap runs, entity polymer length, structure source,
/// prose description, and optional [`UniProtReferenceTable`] (`INV-TERMINUS-PROVENANCE-1`).
#[must_use]
pub fn resolve_p3d_chain_termini(
    input: P3dChainTerminiInput<'_>,
    ref_table: Option<&UniProtReferenceTable>,
) -> SequenceTermini {
    if has_fragment_flag_in_description(input.description) {
        return SequenceTermini::NONE;
    }
    let ref_record = ref_table.and_then(|t| {
        t.lookup_p3d_chain(
            input.accession,
            input.secondary_accession,
            input.description,
        )
    });
    if ref_record.is_some_and(|r| r.is_fragment) {
        return SequenceTermini::NONE;
    }

    let is_f2_plus = is_afdb_multi_window_tile(input.accession);
    let start_0based = input.span.start().get();
    let intact_n = start_0based == 0 && !is_f2_plus;

    let internal_missing: u32 = input
        .gap_runs
        .iter()
        .map(|g| u32::from(g.missing_residues))
        .sum();
    let polymer_span_len = u32::from(input.span.len_u16()).saturating_add(internal_missing);
    let canonical_end_1based = u32::from(start_0based).saturating_add(polymer_span_len);

    let intact_c = if let Some(r) = ref_record {
        !r.is_fragment && r.seq_len_aa > 0 && canonical_end_1based == r.seq_len_aa
    } else if input.full_chain_len > 0 {
        canonical_end_1based == input.full_chain_len && !is_f2_plus
    } else {
        matches!(
            input.source,
            StructureSource::AfdbSwissProt | StructureSource::AfdbProteome
        ) && start_0based == 0
            && !is_f2_plus
    };

    SequenceTermini::from_flags(intact_n, intact_c)
}

fn extract_gn_field_token(body: &str, key: &str) -> Option<GeneSymbol> {
    let pos = body.find(key)?;
    let after = body[pos + key.len()..].trim_start();
    let end = after
        .find(|c: char| c == ';' || c == ',' || c == '{' || c.is_ascii_whitespace())
        .unwrap_or(after.len());
    GeneSymbol::from_ascii_token(&after[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::SubcellularLocation;

    #[test]
    fn test_speclist_and_sprot_dat_parsing_and_normalization() -> anyhow::Result<()> {
        let speclist_sample = "\
Code    Taxon    Official (scientific) name
_____   _____    __________________________
ARATH E   3702: N=Arabidopsis thaliana
                C=Mouse-ear cress
HUMAN E   9606: N=Homo sapiens
ECOLI B  83333: N=Escherichia coli (strain K12)
";
        let sprot_dat_sample = "\
ID   TPS11_ARATH             Reviewed;         862 AA.
AC   Q9ZV48; O80732;
DE   RecName: Full=Probable alpha,alpha-trehalose-phosphate synthase [UDP-forming] 11;
DE            EC=2.4.1.15 {ECO:0000250|UniProtKB:Q9SHG0};
DE            EC=3.1.3.12;
GN   Name=TPS11 {ECO:0000303}; OrderedLocusNames=At2g18700;
OX   NCBI_TaxID=3702;
CC   -!- SUBCELLULAR LOCATION: Cytoplasm, cytosol {ECO:0000250}. Nucleus. Note=Secreted in stress.
PE   2: Evidence at transcript level;
//
ID   NOTC1_HUMAN             Reviewed;        2555 AA.
AC   P46531;
DE   RecName: Full=Neurogenic locus notch homolog protein 1;
GN   Name=NOTCH1; Synonyms=TAN1;
OX   NCBI_TaxID=9606;
CC   -!- SUBCELLULAR LOCATION: Cell membrane {ECO:0000269}; Single-pass type I membrane protein.
CC       Nucleus {ECO:0000269}.
PE   1: Evidence at protein level;
//
";

        let mut table = UniProtReferenceTable::new();
        table.parse_speclist_reader(speclist_sample.as_bytes())?;
        table.parse_sprot_dat_reader(sprot_dat_sample.as_bytes())?;

        assert_eq!(table.mnemonic_count(), 3);
        assert_eq!(table.record_count(), 2);
        assert_eq!(
            table.lookup_mnemonic_tax_id("ARATH").map(TaxId::get),
            Some(3702)
        );

        // Lookup by bare entry name (`TPS11_ARATH`), primary acc (`Q9ZV48`), or secondary acc (`O80732`)
        let tps11 = table
            .lookup_member("TPS11_ARATH", "")
            .expect("TPS11_ARATH resolved");
        assert_eq!(tps11.primary_acc.as_str(), "Q9ZV48");
        assert_eq!(tps11.entry_name.as_str(), "TPS11_ARATH");
        assert_eq!(
            tps11.gene_symbol.as_ref().map(GeneSymbol::as_str),
            Some("TPS11")
        );
        assert_eq!(tps11.ec.as_ref().map(EcNumber::as_str), Some("2.4.1.15"));
        assert_eq!(tps11.tax_id.map(TaxId::get), Some(3702));
        assert_eq!(tps11.pe, ProteinExistence::TranscriptLevel);
        assert!(tps11.locations.contains(SubcellularLocation::Cytoplasm));
        assert!(tps11.locations.contains(SubcellularLocation::Nucleus));
        assert!(!tps11.locations.contains(SubcellularLocation::Secreted));

        assert_eq!(
            table.normalize_sprot_accession("TPS11_ARATH").as_ref(),
            "sp|Q9ZV48|TPS11_ARATH"
        );
        assert_eq!(
            table.normalize_sprot_accession(" TPS11_ARATH").as_ref(),
            " sp|Q9ZV48|TPS11_ARATH"
        );

        // Lookup Pfam domain accession (`P46531_HUMAN/19-526` or `NOTC1_HUMAN/19-526`)
        let notch1 = table
            .lookup_member("NOTC1_HUMAN/19-526", "")
            .expect("NOTC1_HUMAN resolved");
        assert_eq!(
            notch1.gene_symbol.as_ref().map(GeneSymbol::as_str),
            Some("NOTCH1")
        );
        assert_eq!(notch1.seq_len_aa, 2555);
        assert!(!notch1.is_fragment);
        assert!(notch1.locations.contains(SubcellularLocation::CellMembrane));
        assert!(notch1.locations.contains(SubcellularLocation::Nucleus));
        Ok(())
    }

    #[test]
    fn test_sequence_termini_resolution_rules() -> anyhow::Result<()> {
        let sprot_dat = "\
ID   EGFR_HUMAN              Reviewed;        1210 AA.
AC   P00533;
DE   RecName: Full=Epidermal growth factor receptor;
OX   NCBI_TaxID=9606;
PE   1: Evidence at protein level;
//
ID   FRAG_ECOLI              Reviewed;         180 AA.
AC   P99999;
DE   RecName: Full=Truncated test protein;
DE   Flags: Precursor; Fragment;
OX   NCBI_TaxID=83333;
PE   4: Predicted;
//
";
        let mut table = UniProtReferenceTable::new();
        table.parse_sprot_dat_reader(sprot_dat.as_bytes())?;

        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::DomainSlice,
                "P00533_HUMAN/1-620",
                "Receptor domain",
                Some(&table),
            ),
            SequenceTermini::INTACT_N
        );
        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::DomainSlice,
                "P00533_HUMAN/672-1210",
                "Kinase + C-tail",
                Some(&table),
            ),
            SequenceTermini::INTACT_C
        );
        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::DomainSlice,
                "P00533_HUMAN/1-1210",
                "Full span",
                Some(&table),
            ),
            SequenceTermini::BOTH_INTACT
        );
        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::DomainSlice,
                "P99999_ECOLI/1-180",
                "Truncated test protein",
                Some(&table),
            ),
            SequenceTermini::NONE
        );
        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::FullLengthProtein,
                "sp|P00533|EGFR_HUMAN",
                "Epidermal growth factor receptor",
                Some(&table),
            ),
            SequenceTermini::BOTH_INTACT
        );
        assert_eq!(
            resolve_sequence_termini(
                VaultEntityKind::FullLengthProtein,
                "tr|A0A000|A0A000_HUMAN",
                "Putative kinase (Fragment) OS=Homo sapiens",
                Some(&table),
            ),
            SequenceTermini::NONE
        );
        Ok(())
    }

    #[test]
    fn test_p3d_chain_termini_resolution_rules() -> anyhow::Result<()> {
        let sprot_dat = "\
ID   EGFR_HUMAN              Reviewed;        1210 AA.
AC   P00533;
DE   RecName: Full=Epidermal growth factor receptor;
OX   NCBI_TaxID=9606;
PE   1: Evidence at protein level;
//
";
        let mut table = UniProtReferenceTable::new();
        table.parse_sprot_dat_reader(sprot_dat.as_bytes())?;

        let pdb_sub = CanonicalSpan0::from_raw(671, 327).expect("valid span");
        assert_eq!(
            resolve_p3d_chain_termini(
                P3dChainTerminiInput {
                    span: pdb_sub,
                    gap_runs: &[],
                    full_chain_len: 327,
                    source: StructureSource::WwPdb,
                    accession: "1M17_A",
                    secondary_accession: Some("P00533"),
                    description: "EGFR kinase domain",
                },
                Some(&table),
            ),
            SequenceTermini::NONE
        );

        let af_f1 = CanonicalSpan0::from_raw(0, 1210).expect("valid span");
        assert_eq!(
            resolve_p3d_chain_termini(
                P3dChainTerminiInput {
                    span: af_f1,
                    gap_runs: &[],
                    full_chain_len: 1210,
                    source: StructureSource::AfdbSwissProt,
                    accession: "P00533",
                    secondary_accession: Some("EGFR_HUMAN"),
                    description: "EGFR",
                },
                Some(&table),
            ),
            SequenceTermini::BOTH_INTACT
        );

        let af_f2 = CanonicalSpan0::from_raw(200, 1400).expect("valid span");
        assert_eq!(
            resolve_p3d_chain_termini(
                P3dChainTerminiInput {
                    span: af_f2,
                    gap_runs: &[],
                    full_chain_len: 0,
                    source: StructureSource::AfdbSwissProt,
                    accession: "Q8WZ42-F2",
                    secondary_accession: None,
                    description: "Titin window 2",
                },
                None,
            ),
            SequenceTermini::NONE
        );

        let unref_pdb = CanonicalSpan0::from_raw(0, 150).expect("valid span");
        assert_eq!(
            resolve_p3d_chain_termini(
                P3dChainTerminiInput {
                    span: unref_pdb,
                    gap_runs: &[],
                    full_chain_len: 0,
                    source: StructureSource::WwPdb,
                    accession: "9XYZ_A",
                    secondary_accession: None,
                    description: "Synthetic crystal structure",
                },
                None,
            ),
            SequenceTermini::INTACT_N
        );
        Ok(())
    }

    #[test]
    fn test_uniprot_sprot_dat_ft_signal_parsing_ignores_ft_transmem() -> anyhow::Result<()> {
        let dat = "\
ID   INS_HUMAN               Reviewed;         110 AA.
AC   P01308;
OX   NCBI_TaxID=9606;
FT   SIGNAL          1..24
FT                   /evidence=\"ECO:0000269\"
FT   CHAIN           25..110
//
ID   UNLOC_HUMAN             Reviewed;         200 AA.
AC   Q9UNL1;
OX   NCBI_TaxID=9606;
FT   SIGNAL          1..?
//
ID   TMONLY_HUMAN            Reviewed;         300 AA.
AC   Q9TM01;
OX   NCBI_TaxID=9606;
FT   TRANSMEM        15..35
FT                   /note=\"Helical\"
//
";
        let dir = tempfile::tempdir()?;
        let dat_path = dir.path().join("sprot_ft_test.dat");
        std::fs::write(&dat_path, dat)?;
        let table = UniProtReferenceTable::load_from_paths(None, Some(&dat_path))?;

        let ins = table.lookup_by_token("P01308").expect("P01308");
        assert!(ins.has_curated_signal_peptide);
        assert_eq!(ins.curated_signal_peptide_end, 24);
        assert_eq!(
            table.resolve_curated_signal_peptide_override("sp|P01308|INS_HUMAN", ""),
            pvault_core::biophysics::SignalPeptideOverride::Curated {
                has_signal_peptide: true,
                cleavage_end: core::num::NonZeroU16::new(24),
            }
        );

        let unloc = table.lookup_by_token("Q9UNL1").expect("Q9UNL1");
        assert!(unloc.has_curated_signal_peptide);
        assert_eq!(unloc.curated_signal_peptide_end, 0);
        assert_eq!(
            table.resolve_curated_signal_peptide_override("Q9UNL1", ""),
            pvault_core::biophysics::SignalPeptideOverride::Curated {
                has_signal_peptide: true,
                cleavage_end: None,
            }
        );

        // User-locked invariant: FT TRANSMEM is NEVER ingested or treated as signal peptide.
        let tm_only = table.lookup_by_token("Q9TM01").expect("Q9TM01");
        assert!(!tm_only.has_curated_signal_peptide);
        assert_eq!(tm_only.curated_signal_peptide_end, 0);
        assert_eq!(
            table.resolve_curated_signal_peptide_override("Q9TM01", ""),
            pvault_core::biophysics::SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                cleavage_end: None,
            }
        );
        // Missing accession in curated vault fails closed to curated false.
        assert_eq!(
            table.resolve_curated_signal_peptide_override("P99999", ""),
            pvault_core::biophysics::SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                cleavage_end: None,
            }
        );
        Ok(())
    }

    #[test]
    fn test_sprot_sq_special_residue_restoration_isoform_and_a3m_guards() -> anyhow::Result<()> {
        let dat = "\
ID   GPX1_HUMAN              Reviewed;         203 AA.
AC   P07203; E9PAS1;
OX   NCBI_TaxID=9606;
PE   1: Evidence at protein level;
SQ   SEQUENCE   203 AA;  22088 MW;  5DB11579C66FE8E5 CRC64;
     MCAARLAAAA AAAQSVYAFS ARPLAGGEPV SLGSLRGKVL LIENVASLUG TTVRDYTQMN
     ELQRRLGPRG LVVLGFPCNQ FGHQENAKNE EILNSLKYVR PGGGFEPNFM LFEKCEVNGA
     GAHPLFAFLR EALPAPSDDA TALMTDPKLI TWSPVCRNDV AWNFEKFLVG PDGVPLRRYS
     RRFQTIDIEP DIEALLSQGP SCA
//
ID   MTMB1_METBA             Reviewed;          10 AA.
AC   Q9P999;
OX   NCBI_TaxID=2208;
SQ   SEQUENCE   10 AA;  1200 MW;  0000000000000000 CRC64;
     ACDOEFGHIK
//
ID   BADLEN_HUMAN            Reviewed;          20 AA.
AC   Q9BAD1;
OX   NCBI_TaxID=9606;
SQ   SEQUENCE   20 AA;  2000 MW;  0000000000000000 CRC64;
     ACDUFGHIKL
//
";
        let mut table = UniProtReferenceTable::new();
        table.parse_sprot_dat_reader(dat.as_bytes())?;

        // BADLEN_HUMAN has ID seq_len_aa=20 != SQ len=10 -> must fail closed (not recorded!)
        assert!(table.has_special_residues());
        assert_eq!(table.special_residue_entry_count(), 2);

        let canonical_gpx1 = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";
        assert_eq!(canonical_gpx1.len(), 203);
        let mut masked_gpx1: Vec<Residue> = canonical_gpx1
            .bytes()
            .map(|b| {
                if b == b'U' {
                    Residue::X
                } else {
                    Residue::from_ascii(b).unwrap()
                }
            })
            .collect();
        assert_eq!(masked_gpx1[48], Residue::X);

        // 1. Canonical primary accession, entry name, and explicit `-1` isoform restore X49 -> U49
        let mut seq_a = masked_gpx1.clone();
        assert_eq!(
            table.restore_special_residues_in_place("sp|P07203|GPX1_HUMAN", "", &mut seq_a),
            1
        );
        assert_eq!(seq_a[48], Residue::U);

        let mut seq_iso1 = masked_gpx1.clone();
        assert_eq!(
            table.restore_special_residues_in_place("sp|P07203-1|GPX1_HUMAN", "", &mut seq_iso1),
            1
        );
        assert_eq!(seq_iso1[48], Residue::U);

        // 2. Non-canonical splice isoform (`-2`) MUST fail closed even with matching length and entry_name fallback!
        let mut seq_iso2 = masked_gpx1.clone();
        assert_eq!(
            table.restore_special_residues_in_place("sp|P07203-2|GPX1_HUMAN", "", &mut seq_iso2),
            0
        );
        assert_eq!(seq_iso2[48], Residue::X);

        // 3. Shifted domain slice (`/2-203`) and wrong-length sequence fail closed
        let mut seq_shifted = masked_gpx1.clone();
        assert_eq!(
            table.restore_special_residues_in_place("P07203_HUMAN/2-203", "", &mut seq_shifted),
            0
        );
        assert_eq!(seq_shifted[48], Residue::X);
        masked_gpx1.pop();
        assert_eq!(
            table.restore_special_residues_in_place("P07203", "", &mut masked_gpx1),
            0
        );

        // 4. Non-X canonical residue (engineered U49C mutant) must NEVER be overwritten
        let mut mutant_c49 = seq_a.clone();
        mutant_c49[48] = Residue::C;
        assert_eq!(
            table.restore_special_residues_in_place("P07203", "", &mut mutant_c49),
            0
        );
        assert_eq!(mutant_c49[48], Residue::C);

        // 5. Pyrrolysine (`O`) restoration + case-preserving `.a3m` member restoration (gaps + lowercase `x -> o`)
        let mut pyl: Vec<Residue> = b"ACDXEFGHIK"
            .iter()
            .map(|&b| Residue::from_ascii(b).unwrap())
            .collect();
        assert_eq!(
            table.restore_special_residues_in_place("Q9P999", "", &mut pyl),
            1
        );
        assert_eq!(pyl[3], Residue::O);

        let a3m_lower = table
            .restore_special_residues_a3m_slices("Q9P999", "", &[b"--ACDx", b"-EFGHIK"])
            .expect("lowercase x at pos 3 must restore to lowercase o");
        assert_eq!(a3m_lower, b"--ACDo-EFGHIK");

        let a3m_upper = table
            .restore_special_residues_a3m_slices("Q9P999", "", &[b"ACD-XEFGHIK"])
            .expect("uppercase X at pos 3 must restore to uppercase O");
        assert_eq!(a3m_upper, b"ACD-OEFGHIK");

        Ok(())
    }
}
