//! Zero-Leakage `SCOPe40` Exclusion Filtering, `CATH` v4.3.0 H-Superfamily `SEQRES` Domain
//! Joining, Held-Out `S35`-Deduplicated Validation Panel, and Altschul-Gish Gumbel EVD
//! Calibration (`pvault_3d_train::cath`).

use super::{DomainPairOrigin, JoinedDomainSlice, SplitMix64};
use pvault_3d::state3di::{
    Chiral3DiDescriptor, encode_descriptor_with_transposed_weights,
    extract_3di_descriptors_with_gaps,
};
use pvault_3d::state3di_weights::{
    AlignedTransposedVqVaeWeights, VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights,
};
use pvault_core::search::{
    AlignerScratch, JointScoringWeights, KarlinAltschulParams,
    compute_local_pairwise_karlin_altschul_stats, score_joint_1d_3di_with_scores_into_scratch,
};
use pvault_core::types::{
    ByteExtent, P3dChainId, PolymerGapRun, Residue, SeqHash64, SeqId, State3Di, StructureSource,
    polymer_offset_0based_slice, polymer_span_len_slice,
    translate_canonical_1based_modeled_subspan,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Maximum `S35`-deduplicated domains held in [`CathValidationPanel`] (`INV-3DI-TRAIN-MEM-6`).
pub const MAX_CATH_VAL_DOMAINS: usize = 2_048;

/// Maximum evaluated queries in [`CathValidationPanel`] (exact all-vs-all Stage-2 Local SW).
pub const MAX_CATH_VAL_QUERIES: usize = 512;

/// Minimum modeled residue length for a joined CATH domain slice.
pub const MIN_CATH_DOMAIN_LEN: usize = 35;

/// Minimum modeled coverage percentage (`75%`) of the nominal CATH `SEQRES` domain span.
pub const MIN_CATH_COVERAGE_PCT: usize = 75;

/// Maximum experimental resolution (`3.50 Å`) admitted for CATH v4.3.0 training/validation domains.
pub const MAX_CATH_RESOLUTION_HUNDREDTHS: u16 = 350;

/// 4-level CATH classification key (`C.A.T.H`, `8 bytes`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CathSuperfamilyKey {
    pub class: u8,
    pub arch: u16,
    pub topo: u16,
    pub homol: u16,
}

impl CathSuperfamilyKey {
    /// Returns `true` when `self` and `other` share the same CATH Topology (`C.A.T`).
    #[inline]
    #[must_use]
    pub const fn same_topology(self, other: Self) -> bool {
        self.class == other.class && self.arch == other.arch && self.topo == other.topo
    }

    /// Returns `true` when `self` and `other` belong to the same CATH Homologous Superfamily (`C.A.T.H`).
    #[inline]
    #[must_use]
    pub const fn same_superfamily(self, other: Self) -> bool {
        self.same_topology(other) && self.homol == other.homol
    }

    /// Deterministic hash bucket (`0..100`) for whole-superfamily `train / val` partitioning.
    #[inline]
    #[must_use]
    pub fn split_bucket_pct(self) -> u8 {
        let packed = (u64::from(self.class) << 48)
            | (u64::from(self.arch) << 32)
            | (u64::from(self.topo) << 16)
            | u64::from(self.homol);
        let mut rng = SplitMix64::new(packed ^ 0x4341_5448_5350_4C54);
        (rng.next_u64() % 100) as u8
    }
}

/// CATH `S35` (<35% sequence identity) cluster identifier within a [`CathSuperfamilyKey`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CathS35ClusterId(pub u32);

/// Parsed single-segment CATH v4.3.0 domain record joined with its `SEQRES` chopping bounds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CathDomainSpec {
    pub pdb4_lower: [u8; 4],
    pub chain_byte: u8,
    pub h_key: CathSuperfamilyKey,
    pub s35: CathS35ClusterId,
    pub resolution_hundredths: u16,
    pub seqres_start1: u16,
    pub seqres_end1: u16,
}

/// CATH domain slice joined onto an experimental `.p3d` chain (`INV-P3D-BIOLIP2-VALENCE-SEQRES-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JoinedCathDomain {
    pub slice: JoinedDomainSlice,
    pub pdb4_lower: [u8; 4],
    pub h_key: CathSuperfamilyKey,
    pub s35: CathS35ClusterId,
    pub resolution_hundredths: u16,
}

/// Zero-leakage exclusion telemetry recorded in [`super::Train3diReport`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZeroLeakageStats {
    pub excluded_scope40_pdb_ids: usize,
    pub excluded_scope40_uniprot_acs: usize,
    pub excluded_p3d_chains_by_source: usize,
    pub excluded_p3d_chains_by_pdb: usize,
    pub excluded_p3d_chains_by_uniprot: usize,
    pub excluded_p3d_chains_by_seq_hash: usize,
    pub excluded_cath_val_chains: usize,
    pub excluded_domain_slices_by_seq_hash: usize,
}

/// Extracts a 4-character ASCII-lowercased PDB ID from a `SCOPe` SID (e.g., `"d1dlwa_"` -> `*b"1dlw"`).
#[inline]
#[must_use]
pub fn extract_pdb4_from_scope_sid(raw: &str) -> Option<[u8; 4]> {
    let tok = raw
        .split_whitespace()
        .next()
        .unwrap_or(raw)
        .rsplit('|')
        .next()
        .unwrap_or(raw)
        .trim();
    let bytes = tok.as_bytes();
    if bytes.len() >= 5
        && (bytes[0] == b'd' || bytes[0] == b'D' || bytes[0] == b'g' || bytes[0] == b'G')
        && bytes[1].is_ascii_digit()
        && bytes[2..5].iter().all(u8::is_ascii_alphanumeric)
    {
        return Some([
            bytes[1].to_ascii_lowercase(),
            bytes[2].to_ascii_lowercase(),
            bytes[3].to_ascii_lowercase(),
            bytes[4].to_ascii_lowercase(),
        ]);
    }
    None
}

/// Extracts a 4-character ASCII-lowercased PDB ID from a `.p3d` experimental accession (`"1OAI_A"` -> `*b"1oai"`).
#[inline]
#[must_use]
pub fn extract_pdb4_from_p3d_acc(raw: &str) -> Option<[u8; 4]> {
    let tok = raw.split_whitespace().next().unwrap_or(raw).trim();
    let (pdb_part, _chain) = tok.split_once('_')?;
    let bytes = pdb_part.as_bytes();
    if bytes.len() == 4
        && bytes[0].is_ascii_digit()
        && bytes[1..4].iter().all(u8::is_ascii_alphanumeric)
    {
        return Some([
            bytes[0].to_ascii_lowercase(),
            bytes[1].to_ascii_lowercase(),
            bytes[2].to_ascii_lowercase(),
            bytes[3].to_ascii_lowercase(),
        ]);
    }
    None
}

/// **Exclusion Normalizer** (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`):
/// Aggressively strips `sp|`/`tr|` prefixes, trailing `|ENTRY`, `/range`, `.version`, isoform
/// `-<N>`, and AFDB fragment tile `-F<M>` suffixes to a canonical uppercase bare `UniProt` AC stem.
///
/// Strictly reserved for exclusion sets (`Scope40ExclusionFilter` / `TrainingExclusionSet`) so no
/// isoform or AFDB fragment tile of an excluded protein can leak into training.
#[must_use]
pub fn normalize_uniprot_ac_for_exclusion(raw: &str) -> Option<String> {
    let tok = raw.split_whitespace().next().unwrap_or(raw).trim();
    if tok.is_empty() {
        return None;
    }
    // Reject PDB_CHAIN accessions, SCOPe SIDs, and SCOPe sccs strings (e.g. a.1.1.1)
    if extract_pdb4_from_p3d_acc(tok).is_some() || extract_pdb4_from_scope_sid(tok).is_some() {
        return None;
    }
    let inner = if let Some(rest) = tok.strip_prefix("sp|").or_else(|| tok.strip_prefix("tr|")) {
        rest.split('|').next().unwrap_or(rest)
    } else if tok.contains('|') {
        tok.split('|').nth(1).unwrap_or(tok)
    } else {
        tok
    };
    let no_range = inner.split('/').next().unwrap_or(inner);
    let no_ver = no_range.split('.').next().unwrap_or(no_range);
    // Strip trailing AFDB tile `-F<digits>` and/or isoform `-<digits>` repeatedly
    let mut stem = no_ver;
    while let Some((prefix, suffix)) = stem.rsplit_once('-') {
        let is_tile = suffix
            .strip_prefix('F')
            .or_else(|| suffix.strip_prefix('f'))
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        let is_isoform = !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit());
        if (is_tile || is_isoform) && prefix.len() >= 6 {
            stem = prefix;
        } else {
            break;
        }
    }
    // Canonical UniProt ACs are 6 or 10 uppercase alphanumeric chars (no underscores/dots)
    let len = stem.len();
    if (len == 6 || len == 10)
        && stem.bytes().all(|b| b.is_ascii_alphanumeric())
        && stem.as_bytes()[0].is_ascii_alphabetic()
    {
        Some(stem.to_ascii_uppercase())
    } else {
        None
    }
}

/// **Positive Pfam Probe Normalizer** (`INV-P3D-PIPE-ACCESSION-JOIN-3`, `INV-AFDB-V6-ISOFORM-1`):
/// Strips strictly `sp|`/`tr|` pipe envelopes (`sp|ACC|ENTRY` -> `ACC`, optional fallback `ENTRY`)
/// while preserving isoform `-<N>` and AFDB fragment tile `-F<M>` suffixes intact so unverified
/// coordinate-based Pfam slicing never collapses isoforms or tiles onto canonical coordinates.
#[inline]
#[must_use]
pub fn positive_pfam_probe_stems(raw: &str) -> (&str, Option<&str>) {
    let tok = raw.split_whitespace().next().unwrap_or(raw).trim();
    if let Some(rest) = tok.strip_prefix("sp|").or_else(|| tok.strip_prefix("tr|")) {
        let mut parts = rest.split('|');
        let acc = parts.next().unwrap_or(rest);
        let entry = parts.next().filter(|s| !s.is_empty());
        (acc, entry)
    } else {
        (tok, None)
    }
}

/// Parses all unique 4-character ASCII-lowercased PDB IDs from `dir.cla.scope.2.08-stable.txt`.
pub fn parse_scope40_pdb_exclusions(path: &Path) -> anyhow::Result<HashSet<[u8; 4]>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut pdb4s = HashSet::with_capacity(110_000);
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let sid = cols.next().unwrap_or("");
        if let Some(pdb_col) = cols.next().map(str::trim) {
            let b = pdb_col.as_bytes();
            if b.len() == 4 && b.iter().all(u8::is_ascii_alphanumeric) {
                pdb4s.insert([
                    b[0].to_ascii_lowercase(),
                    b[1].to_ascii_lowercase(),
                    b[2].to_ascii_lowercase(),
                    b[3].to_ascii_lowercase(),
                ]);
                continue;
            }
        }
        if let Some(p4) = extract_pdb4_from_scope_sid(sid) {
            pdb4s.insert(p4);
        }
    }
    Ok(pdb4s)
}

/// Strict zero-leakage filter blocking `SCOPe40` chains, PDB4 IDs, SIFTS `UniProt` stems (including
/// isoforms & AFDB tiles via the Exclusion Normalizer), and `SeqHash64` matches (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`).
#[derive(Clone, Debug, Default)]
pub struct Scope40ExclusionFilter {
    pub excluded_pdb4: HashSet<[u8; 4]>,
    pub excluded_uniprot_acs: HashSet<String>,
    pub excluded_seq_hashes: HashSet<SeqHash64>,
}

/// Reason a `.p3d` chain was rejected by [`Scope40ExclusionFilter`] or [`TrainingExclusionSet`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChainExclusionReason {
    Scope40Source = 1,
    ExcludedPdb4 = 2,
    ExcludedUniProtAc = 3,
    ExcludedSeqHash = 4,
    HeldOutCathValChain = 5,
}

impl Scope40ExclusionFilter {
    /// Builds the two-pass `SCOPe40` exclusion filter from optional `--exclude-scope40` plus
    /// unconditional inspection of `StructureSource::Scope40` and matching experimental `.p3d` chains.
    pub fn build(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        scope40_cla_path: Option<&Path>,
    ) -> anyhow::Result<Self> {
        let mut excluded_pdb4 = match scope40_cla_path {
            Some(path) => parse_scope40_pdb_exclusions(path)?,
            None => HashSet::new(),
        };
        let mut excluded_seq_hashes = HashSet::new();
        let mut excluded_uniprot_acs = HashSet::new();

        let view = p3d.index_view();
        let chains = view.chains();
        let soa = view.soa_3d();
        let meta = p3d.metadata();

        // Pass A: unconditionally collect all StructureSource::Scope40 SeqHash64s + SID pdb4s
        for (idx, entry) in chains.iter().enumerate() {
            if soa.source(idx) != Some(StructureSource::Scope40) {
                continue;
            }
            if let Some(sh) = entry.seq_hash() {
                excluded_seq_hashes.insert(sh);
            }
            if let Ok(idx_u32) = u32::try_from(idx)
                && let Some(sid) = SeqId::new(idx_u32)
                && let Ok(acc) = meta.get_accession(sid)
                && let Some(p4) = extract_pdb4_from_scope_sid(&acc)
            {
                excluded_pdb4.insert(p4);
            }
        }

        // Pass B: harvest SeqHash64 + Exclusion-Normalized UniProt stems from all matching chains
        for (idx, entry) in chains.iter().enumerate() {
            let Ok(idx_u32) = u32::try_from(idx) else {
                continue;
            };
            let (Some(cid), Some(sid)) = (P3dChainId::new(idx_u32), SeqId::new(idx_u32)) else {
                continue;
            };
            let is_scope_src = soa.source(idx) == Some(StructureSource::Scope40);
            let acc = meta.get_accession(sid).unwrap_or_default();
            let matches_pdb = extract_pdb4_from_p3d_acc(&acc)
                .or_else(|| extract_pdb4_from_scope_sid(&acc))
                .is_some_and(|p4| excluded_pdb4.contains(&p4));
            if !is_scope_src && !matches_pdb {
                continue;
            }
            if let Some(sh) = entry.seq_hash() {
                excluded_seq_hashes.insert(sh);
            }
            if let Some(ac) = normalize_uniprot_ac_for_exclusion(&acc) {
                excluded_uniprot_acs.insert(ac);
            }
            if let Some(sec) = p3d.secondary_accession(cid)
                && let Some(ac) = normalize_uniprot_ac_for_exclusion(sec)
            {
                excluded_uniprot_acs.insert(ac);
            }
        }

        Ok(Self {
            excluded_pdb4,
            excluded_uniprot_acs,
            excluded_seq_hashes,
        })
    }

    /// Evaluates whether a `.p3d` chain is excluded under `INV-3DI-TRAIN-ZERO-LEAKAGE-1`.
    #[must_use]
    pub fn check_chain(
        &self,
        source: StructureSource,
        primary_acc: &str,
        secondary_acc: Option<&str>,
        seq_hash: Option<SeqHash64>,
    ) -> Option<ChainExclusionReason> {
        if source == StructureSource::Scope40 {
            return Some(ChainExclusionReason::Scope40Source);
        }
        if let Some(p4) = extract_pdb4_from_p3d_acc(primary_acc)
            .or_else(|| extract_pdb4_from_scope_sid(primary_acc))
            && self.excluded_pdb4.contains(&p4)
        {
            return Some(ChainExclusionReason::ExcludedPdb4);
        }
        if let Some(sh) = seq_hash
            && self.excluded_seq_hashes.contains(&sh)
        {
            return Some(ChainExclusionReason::ExcludedSeqHash);
        }
        if let Some(ac) = normalize_uniprot_ac_for_exclusion(primary_acc)
            && self.excluded_uniprot_acs.contains(&ac)
        {
            return Some(ChainExclusionReason::ExcludedUniProtAc);
        }
        if let Some(sec) = secondary_acc
            && let Some(ac) = normalize_uniprot_ac_for_exclusion(sec)
            && self.excluded_uniprot_acs.contains(&ac)
        {
            return Some(ChainExclusionReason::ExcludedUniProtAc);
        }
        None
    }
}

/// Complete training exclusion set unioning [`Scope40ExclusionFilter`] with **100% of raw held-out
/// CATH validation domains** (strictly prior to S35 deduplication and panel capping).
#[derive(Clone, Debug, Default)]
pub struct TrainingExclusionSet {
    pub scope40: Scope40ExclusionFilter,
    pub held_out_val_chains: HashSet<P3dChainId>,
    pub excluded_pdb4: HashSet<[u8; 4]>,
    pub excluded_uniprot_acs: HashSet<String>,
    pub excluded_seq_hashes: HashSet<SeqHash64>,
}

impl TrainingExclusionSet {
    /// Initializes from [`Scope40ExclusionFilter`] alone (before CATH validation domains are added).
    #[must_use]
    pub fn from_scope40(scope40: Scope40ExclusionFilter) -> Self {
        let excluded_pdb4 = scope40.excluded_pdb4.clone();
        let excluded_uniprot_acs = scope40.excluded_uniprot_acs.clone();
        let excluded_seq_hashes = scope40.excluded_seq_hashes.clone();
        Self {
            scope40,
            held_out_val_chains: HashSet::new(),
            excluded_pdb4,
            excluded_uniprot_acs,
            excluded_seq_hashes,
        }
    }

    /// Registers **100% of raw joined CATH domains** belonging to held-out validation superfamilies
    /// strictly before S35 deduplication or `<= 2_048` panel capping, capturing `p3d_chain_id`,
    /// `pdb4`, Exclusion-Normalized `UniProt` stems, full-chain `SeqHash64`, and sliced domain `SeqHash64`.
    pub fn add_raw_held_out_cath_domains(
        &mut self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        raw_val_domains: &[JoinedCathDomain],
    ) {
        let view = p3d.index_view();
        let chains = view.chains();
        let meta = p3d.metadata();

        let mut unique_cids: HashSet<P3dChainId> = HashSet::with_capacity(raw_val_domains.len());
        for dom in raw_val_domains {
            self.held_out_val_chains.insert(dom.slice.p3d_chain_id);
            self.excluded_pdb4.insert(dom.pdb4_lower);
            unique_cids.insert(dom.slice.p3d_chain_id);
        }

        // Collect full-chain metadata + Exclusion-Normalized UniProt ACs for all raw held-out chains
        for &cid in &unique_cids {
            let idx = cid.get() as usize;
            if let Some(entry) = chains.get(idx)
                && let Some(sh) = entry.seq_hash()
            {
                self.excluded_seq_hashes.insert(sh);
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(acc) = meta.get_accession(sid)
                && let Some(ac) = normalize_uniprot_ac_for_exclusion(&acc)
            {
                self.excluded_uniprot_acs.insert(ac);
            }
            if let Some(sec) = p3d.secondary_accession(cid)
                && let Some(ac) = normalize_uniprot_ac_for_exclusion(sec)
            {
                self.excluded_uniprot_acs.insert(ac);
            }
        }

        // Compute sliced domain SeqHash64 in parallel across all raw held-out validation domains
        let slice_hashes: Vec<SeqHash64> = raw_val_domains
            .par_iter()
            .filter_map(|dom| {
                let residues = p3d.unpack_chain_residues(dom.slice.p3d_chain_id).ok()?;
                let start = usize::from(dom.slice.dom_start0);
                let end = start.saturating_add(usize::from(dom.slice.dom_len));
                let sub = residues.get(start..end)?;
                (!sub.is_empty()).then(|| SeqHash64::compute(sub))
            })
            .collect();
        self.excluded_seq_hashes.extend(slice_hashes);
    }

    /// Evaluates whether a `.p3d` chain is excluded from training (Pfam or CATH).
    #[must_use]
    pub fn check_chain(
        &self,
        cid: P3dChainId,
        source: StructureSource,
        primary_acc: &str,
        secondary_acc: Option<&str>,
        seq_hash: Option<SeqHash64>,
    ) -> Option<ChainExclusionReason> {
        if source == StructureSource::Scope40 {
            return Some(ChainExclusionReason::Scope40Source);
        }
        if self.held_out_val_chains.contains(&cid) {
            return Some(ChainExclusionReason::HeldOutCathValChain);
        }
        if let Some(p4) = extract_pdb4_from_p3d_acc(primary_acc)
            .or_else(|| extract_pdb4_from_scope_sid(primary_acc))
            && self.excluded_pdb4.contains(&p4)
        {
            return Some(ChainExclusionReason::ExcludedPdb4);
        }
        if let Some(sh) = seq_hash
            && self.excluded_seq_hashes.contains(&sh)
        {
            return Some(ChainExclusionReason::ExcludedSeqHash);
        }
        if let Some(ac) = normalize_uniprot_ac_for_exclusion(primary_acc)
            && self.excluded_uniprot_acs.contains(&ac)
        {
            return Some(ChainExclusionReason::ExcludedUniProtAc);
        }
        if let Some(sec) = secondary_acc
            && let Some(ac) = normalize_uniprot_ac_for_exclusion(sec)
            && self.excluded_uniprot_acs.contains(&ac)
        {
            return Some(ChainExclusionReason::ExcludedUniProtAc);
        }
        None
    }

    /// Returns `true` if a sliced domain's canonical `SeqHash64` collides with any excluded chain or
    /// held-out validation domain slice.
    #[inline]
    #[must_use]
    pub fn is_slice_hash_excluded(&self, slice_hash: SeqHash64) -> bool {
        self.excluded_seq_hashes.contains(&slice_hash)
    }
}

/// Parses contiguous single-segment CATH `SEQRES` chopping bounds from
/// `cath-domain-boundaries-seqreschopping-v4_3_0.txt` into a map `domain_id -> (start1, end1)`.
pub fn parse_cath_boundaries_seqreschopping(
    path: &Path,
) -> anyhow::Result<HashMap<String, (u16, u16)>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut bounds = HashMap::with_capacity(460_000);
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let Some(dom_id) = cols.next().map(str::trim) else {
            continue;
        };
        let Some(span_col) = cols.next().map(str::trim) else {
            continue;
        };
        // Skip discontinuous multi-segment domains (e.g. "2-78,187-208")
        if span_col.contains(',') {
            continue;
        }
        let Some((s_str, e_str)) = span_col.split_once('-') else {
            continue;
        };
        if let (Ok(s1), Ok(e1)) = (s_str.parse::<u16>(), e_str.parse::<u16>())
            && s1 >= 1
            && e1 >= s1
        {
            bounds.insert(dom_id.to_owned(), (s1, e1));
        }
    }
    Ok(bounds)
}

/// Parses high-resolution (`<= 3.50 Å`) single-segment CATH v4.3.0 domain specifications from
/// `cath-domain-list-v4_3_0.txt` joined against [`parse_cath_boundaries_seqreschopping`].
pub fn parse_cath_domain_specs(
    cath_list_path: &Path,
    cath_boundaries_path: &Path,
) -> anyhow::Result<Vec<CathDomainSpec>> {
    let bounds = parse_cath_boundaries_seqreschopping(cath_boundaries_path)?;
    let file = File::open(cath_list_path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut specs = Vec::with_capacity(bounds.len().min(450_000));

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split_whitespace();
        let Some(dom_id) = cols.next() else {
            continue;
        };
        let Some(&(seqres_start1, seqres_end1)) = bounds.get(dom_id) else {
            continue;
        };
        let dom_bytes = dom_id.as_bytes();
        if dom_bytes.len() < 7 || !dom_bytes[0..4].iter().all(u8::is_ascii_alphanumeric) {
            continue;
        }
        let (Some(c_s), Some(a_s), Some(t_s), Some(h_s), Some(s35_s)) = (
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
        ) else {
            continue;
        };
        // Skip S60, S95, S100, D100, domain_len; column 11 is resolution
        let Some(res_s) = cols.nth(5) else {
            continue;
        };
        let Ok(res_f) = res_s.parse::<f32>() else {
            continue;
        };
        if !res_f.is_finite() || res_f <= 0.0 || res_f > 3.50 {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "res_f is strictly bounded in (0.0, 3.50], so (res_f * 100.0).round() is in 1..=350"
        )]
        let resolution_hundredths = (res_f * 100.0).round() as u16;
        if resolution_hundredths > MAX_CATH_RESOLUTION_HUNDREDTHS {
            continue;
        }
        if let (Ok(class), Ok(arch), Ok(topo), Ok(homol), Ok(s35_raw)) = (
            c_s.parse::<u8>(),
            a_s.parse::<u16>(),
            t_s.parse::<u16>(),
            h_s.parse::<u16>(),
            s35_s.parse::<u32>(),
        ) {
            specs.push(CathDomainSpec {
                pdb4_lower: [
                    dom_bytes[0].to_ascii_lowercase(),
                    dom_bytes[1].to_ascii_lowercase(),
                    dom_bytes[2].to_ascii_lowercase(),
                    dom_bytes[3].to_ascii_lowercase(),
                ],
                chain_byte: dom_bytes[4],
                h_key: CathSuperfamilyKey {
                    class,
                    arch,
                    topo,
                    homol,
                },
                s35: CathS35ClusterId(s35_raw),
                resolution_hundredths,
                seqres_start1,
                seqres_end1,
            });
        }
    }
    Ok(specs)
}

/// Projects a 1-based inclusive CATH `SEQRES` domain `[seqres_start1..=seqres_end1]` onto a `.p3d`
/// chain's modeled residue range `[dom_start0 .. dom_start0 + dom_len)`, enforcing the strict
/// fail-closed `decode_validated_seqres_metrics` envelope invariant (`INV-P3D-BIOLIP2-VALENCE-SEQRES-1`).
#[must_use]
pub fn project_cath_seqres_domain_slice(
    span_len: usize,
    seqres_full_len: u16,
    seqres_n_lead: u16,
    gap_runs: &[PolymerGapRun],
    seqres_start1: u16,
    seqres_end1: u16,
) -> Option<(u16, u16)> {
    if span_len == 0 || seqres_full_len == 0 || seqres_start1 == 0 || seqres_start1 > seqres_end1 {
        return None;
    }
    let full_len = usize::from(seqres_full_len);
    let n_lead = usize::from(seqres_n_lead);
    let s1 = usize::from(seqres_start1);
    let e1 = usize::from(seqres_end1);
    let polymer_span_len = polymer_span_len_slice(gap_runs, span_len);
    // Strict fail-closed SEQRES envelope invariant (matches decode_validated_seqres_metrics)
    if n_lead.saturating_add(polymer_span_len) > full_len || e1 > full_len {
        return None;
    }

    let chain_start1 = n_lead + 1;
    let chain_end1 =
        chain_start1.saturating_add(polymer_offset_0based_slice(gap_runs, span_len - 1));
    let eff_s1 = s1.max(chain_start1);
    let eff_e1 = e1.min(chain_end1);
    if eff_s1 > eff_e1 {
        return None;
    }

    let local_range = translate_canonical_1based_modeled_subspan(
        seqres_n_lead,
        span_len,
        gap_runs,
        eff_s1,
        eff_e1,
    )?;
    let modeled_len = local_range.len();
    let nominal_len = e1 - s1 + 1;
    if modeled_len < MIN_CATH_DOMAIN_LEN || modeled_len * 100 < MIN_CATH_COVERAGE_PCT * nominal_len
    {
        return None;
    }
    let dom_start0 = u16::try_from(local_range.start).ok()?;
    let dom_len = u16::try_from(modeled_len).ok()?;
    Some((dom_start0, dom_len))
}

/// Joins CATH v4.3.0 domain specifications against experimental `WwPdb` chains in `.p3d`, strictly
/// excluding every chain rejected by `scope40_filter` (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`).
pub fn join_p3d_with_cath(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    specs: &[CathDomainSpec],
    scope40_filter: &Scope40ExclusionFilter,
    stats: &mut ZeroLeakageStats,
) -> HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>> {
    // Index CATH specs by exact ([pdb4_lower; 4], exact_case_chain_byte)
    let mut by_pdb_chain: HashMap<([u8; 4], u8), Vec<&CathDomainSpec>> =
        HashMap::with_capacity(specs.len() / 2);
    for spec in specs {
        if scope40_filter.excluded_pdb4.contains(&spec.pdb4_lower) {
            continue;
        }
        by_pdb_chain
            .entry((spec.pdb4_lower, spec.chain_byte))
            .or_default()
            .push(spec);
    }

    let view = p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let soa = view.soa_3d();
    let meta = p3d.metadata();

    let mut by_superfamily: HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>> =
        HashMap::with_capacity(4_096);

    for (idx, entry) in chains.iter().enumerate() {
        let src = soa.source(idx).unwrap_or(StructureSource::AfdbSwissProt);
        if src != StructureSource::WwPdb {
            continue;
        }
        let Ok(idx_u32) = u32::try_from(idx) else {
            continue;
        };
        let (Some(cid), Some(sid)) = (P3dChainId::new(idx_u32), SeqId::new(idx_u32)) else {
            continue;
        };
        let Ok(acc) = meta.get_accession(sid) else {
            continue;
        };
        let sec = p3d.secondary_accession(cid);
        if let Some(reason) = scope40_filter.check_chain(src, &acc, sec, entry.seq_hash()) {
            match reason {
                ChainExclusionReason::Scope40Source => stats.excluded_p3d_chains_by_source += 1,
                ChainExclusionReason::ExcludedPdb4 => stats.excluded_p3d_chains_by_pdb += 1,
                ChainExclusionReason::ExcludedUniProtAc => {
                    stats.excluded_p3d_chains_by_uniprot += 1;
                }
                ChainExclusionReason::ExcludedSeqHash => stats.excluded_p3d_chains_by_seq_hash += 1,
                ChainExclusionReason::HeldOutCathValChain => stats.excluded_cath_val_chains += 1,
            }
            continue;
        }

        let Some((pdb_part, chain_part)) = acc.split_once('_') else {
            continue;
        };
        let pb = pdb_part.as_bytes();
        let cb = chain_part.as_bytes();
        if pb.len() != 4 || cb.len() != 1 {
            continue;
        }
        let pdb4_lower = [
            pb[0].to_ascii_lowercase(),
            pb[1].to_ascii_lowercase(),
            pb[2].to_ascii_lowercase(),
            pb[3].to_ascii_lowercase(),
        ];
        let Some(dom_specs) = by_pdb_chain.get(&(pdb4_lower, cb[0])) else {
            continue;
        };
        let Some(c0) = confs.get(entry.first_conf_id as usize) else {
            continue;
        };
        let seqres_full_len = c0.seqres_full_len();
        let seqres_n_lead = c0.seqres_n_lead();
        let gap_runs = soa.chain_gap_runs(idx);
        let span_len = usize::from(entry.span_len);

        for spec in dom_specs {
            let Some((dom_start0, dom_len)) = project_cath_seqres_domain_slice(
                span_len,
                seqres_full_len,
                seqres_n_lead,
                gap_runs,
                spec.seqres_start1,
                spec.seqres_end1,
            ) else {
                continue;
            };
            let priority_key = view.chain_priority_key(cid, Some(dom_len));
            by_superfamily
                .entry(spec.h_key)
                .or_default()
                .push(JoinedCathDomain {
                    slice: JoinedDomainSlice {
                        p3d_chain_id: cid,
                        dom_start0,
                        dom_len,
                        priority_key,
                    },
                    pdb4_lower,
                    h_key: spec.h_key,
                    s35: spec.s35,
                    resolution_hundredths: spec.resolution_hundredths,
                });
        }
    }

    by_superfamily
}

/// Deterministic whole-superfamily split into CATH training superfamilies (`100 - val_pct`) and
/// raw held-out CATH validation domains (`val_pct`), retaining only multi-`S35` superfamilies for
/// held-out validation.
#[must_use]
pub fn split_cath_train_and_validation<S: std::hash::BuildHasher + Default>(
    all_cath: HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>, S>,
    val_fraction_pct: u8,
) -> (
    HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>, S>,
    Vec<JoinedCathDomain>,
) {
    let val_pct = val_fraction_pct.min(50);
    let mut train_map = HashMap::with_capacity_and_hasher(all_cath.len(), S::default());
    let mut raw_val_domains = Vec::new();

    for (h_key, doms) in all_cath {
        let distinct_s35: HashSet<CathS35ClusterId> = doms.iter().map(|d| d.s35).collect();
        if val_pct > 0 && distinct_s35.len() >= 2 && h_key.split_bucket_pct() < val_pct {
            raw_val_domains.extend(doms);
        } else {
            train_map.insert(h_key, doms);
        }
    }
    (train_map, raw_val_domains)
}

/// Samples remote cross-`S35` pairs (same `C.A.T.H`, strictly different `S35` cluster -> `< 35%`
/// sequence identity), balanced deterministically across superfamilies so large superfamilies do
/// not dominate the corpus.
#[must_use]
pub fn sample_cath_cross_s35_pairs<S: std::hash::BuildHasher>(
    train_cath: &HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>, S>,
    max_pairs: usize,
) -> Vec<(JoinedDomainSlice, JoinedDomainSlice, DomainPairOrigin)> {
    if max_pairs == 0 || train_cath.is_empty() {
        return Vec::new();
    }
    let mut h_keys: Vec<CathSuperfamilyKey> = train_cath.keys().copied().collect();
    h_keys.sort_unstable();

    let mut all_pairs = Vec::with_capacity(max_pairs.min(64_000));
    for h_key in h_keys {
        let doms = &train_cath[&h_key];
        // Pick best-priority representative per S35 cluster (up to 2 diverse reps for rich S35s)
        let mut by_s35: BTreeMap<CathS35ClusterId, Vec<JoinedCathDomain>> = BTreeMap::new();
        for &d in doms {
            by_s35.entry(d.s35).or_default().push(d);
        }
        if by_s35.len() < 2 {
            continue;
        }
        let mut reps: Vec<JoinedCathDomain> = Vec::with_capacity(by_s35.len());
        for list in by_s35.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.resolution_hundredths
                    .cmp(&b.resolution_hundredths)
                    .then_with(|| a.slice.priority_key.cmp(&b.slice.priority_key))
                    .then_with(|| a.slice.p3d_chain_id.get().cmp(&b.slice.p3d_chain_id.get()))
                    .then_with(|| a.slice.dom_start0.cmp(&b.slice.dom_start0))
            });
            reps.push(list[0]);
        }

        let mut added = 0usize;
        let max_per_sfam = 32usize;
        for i in 0..reps.len() {
            for j in (i + 1)..reps.len() {
                let da = reps[i].slice;
                let db = reps[j].slice;
                if da.p3d_chain_id == db.p3d_chain_id {
                    continue;
                }
                let len_ratio = f32::from(da.dom_len.min(db.dom_len))
                    / f32::from(da.dom_len.max(db.dom_len).max(1));
                if len_ratio < 0.65 {
                    continue;
                }
                all_pairs.push((da, db, DomainPairOrigin::CathCrossS35));
                added += 1;
                if added >= max_per_sfam {
                    break;
                }
            }
            if added >= max_per_sfam {
                break;
            }
        }
    }

    if all_pairs.len() <= max_pairs {
        return all_pairs;
    }
    let step = (all_pairs.len() as f64) / (max_pairs as f64);
    let mut sampled = Vec::with_capacity(max_pairs);
    for k in 0..max_pairs {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "k * step is bounded by all_pairs.len()"
        )]
        let idx = ((k as f64) * step) as usize;
        if let Some(&item) = all_pairs.get(idx) {
            sampled.push(item);
        }
    }
    sampled
}

/// Pre-extracted, `S35`-deduplicated held-out CATH validation domain (`BackboneResidueAtoms`
/// discarded before seed training, `INV-3DI-TRAIN-MEM-6`).
pub struct CathValDomain {
    pub h_key: CathSuperfamilyKey,
    pub s35: CathS35ClusterId,
    pub residues: Vec<Residue>,
    pub descriptors: Vec<Option<Chiral3DiDescriptor>>,
}

/// Bounded (`<= 2_048` domains, `<= 512` queries) `S35`-deduplicated held-out CATH H-superfamily
/// validation panel for zero-leakage model/seed/architecture selection.
pub struct CathValidationPanel {
    pub domains: Vec<CathValDomain>,
    pub query_indices: Vec<usize>,
    pub sfam_sibling_counts: Vec<u32>,
}

/// Report produced by evaluating a candidate VQ-VAE + substitution matrix on [`CathValidationPanel`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CathValidationReport {
    pub total_domains: usize,
    pub evaluated_queries: usize,
    pub joint_superfamily_roc1: f64,
    pub pure_3di_superfamily_roc1: f64,
    pub lambda_joint: f64,
    pub k_joint: f64,
    pub lambda_pure_3di: f64,
    pub k_pure_3di: f64,
}

fn select_dedup_cath_val_reps(raw_val_domains: &[JoinedCathDomain]) -> Vec<JoinedCathDomain> {
    let mut by_h_s35: BTreeMap<(CathSuperfamilyKey, CathS35ClusterId), JoinedCathDomain> =
        BTreeMap::new();
    for &dom in raw_val_domains {
        let key = (dom.h_key, dom.s35);
        by_h_s35
            .entry(key)
            .and_modify(|best| {
                let cand_ord = (
                    dom.resolution_hundredths,
                    dom.slice.priority_key,
                    dom.slice.p3d_chain_id.get(),
                    dom.slice.dom_start0,
                );
                let best_ord = (
                    best.resolution_hundredths,
                    best.slice.priority_key,
                    best.slice.p3d_chain_id.get(),
                    best.slice.dom_start0,
                );
                if cand_ord < best_ord {
                    *best = dom;
                }
            })
            .or_insert(dom);
    }

    let mut sfam_reps: BTreeMap<CathSuperfamilyKey, Vec<JoinedCathDomain>> = BTreeMap::new();
    for dom in by_h_s35.into_values() {
        sfam_reps.entry(dom.h_key).or_default().push(dom);
    }
    let mut selected_reps: Vec<JoinedCathDomain> = Vec::new();
    for reps in sfam_reps.into_values() {
        if reps.len() >= 2 {
            selected_reps.extend(reps.into_iter().take(24));
        }
    }
    if selected_reps.len() <= MAX_CATH_VAL_DOMAINS {
        return selected_reps;
    }
    let step = (selected_reps.len() as f64) / (MAX_CATH_VAL_DOMAINS as f64);
    let mut sub = Vec::with_capacity(MAX_CATH_VAL_DOMAINS);
    for k in 0..MAX_CATH_VAL_DOMAINS {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "k * step is bounded by selected_reps.len()"
        )]
        let idx = ((k as f64) * step) as usize;
        if let Some(&d) = selected_reps.get(idx) {
            sub.push(d);
        }
    }
    sub
}

fn extract_cath_val_domain_descriptors(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    selected_reps: &[JoinedCathDomain],
) -> Vec<CathValDomain> {
    let view = p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let mut extents: Vec<ByteExtent> = selected_reps
        .iter()
        .filter_map(|d| {
            let entry = chains.get(d.slice.p3d_chain_id.get() as usize)?;
            confs
                .get(entry.first_conf_id as usize)
                .and_then(pvault_core::types::RawConformationEntry::frame_extent)
        })
        .collect();
    extents.sort_unstable_by_key(|e| e.offset);
    extents.dedup_by_key(|e| e.offset);
    let _ = p3d.storage().fetch_extents(&extents);

    selected_reps
        .par_iter()
        .filter_map(|dom| {
            let (frame, _, _) = p3d.load_state0_frame(dom.slice.p3d_chain_id).ok()?;
            let full_res = p3d.unpack_chain_residues(dom.slice.p3d_chain_id).ok()?;
            let start = usize::from(dom.slice.dom_start0);
            let end = start.saturating_add(usize::from(dom.slice.dom_len));
            if start >= end || end > frame.len() || full_res.len() != frame.len() {
                return None;
            }
            let atoms = frame.reconstruct_segment(&full_res, start..end).ok()?;
            let rebased_gaps: Vec<PolymerGapRun> = frame
                .gap_runs
                .iter()
                .filter_map(|g| {
                    let idx = usize::from(g.atom_idx);
                    (idx > start && idx < end)
                        .then(|| u16::try_from(idx - start).ok())
                        .flatten()
                        .map(|rel| PolymerGapRun {
                            atom_idx: rel,
                            missing_residues: g.missing_residues,
                        })
                })
                .collect();
            let descriptors = extract_3di_descriptors_with_gaps(&atoms, &rebased_gaps);
            if descriptors.iter().all(Option::is_none) {
                return None;
            }
            Some(CathValDomain {
                h_key: dom.h_key,
                s35: dom.s35,
                residues: full_res[start..end].to_vec(),
                descriptors,
            })
        })
        .collect()
}

impl CathValidationPanel {
    /// Builds a bounded, `S35`-deduplicated validation panel from raw held-out CATH domains,
    /// pre-extracting model-independent 18D `Chiral3DiDescriptor`s once and dropping 3D coordinates.
    #[must_use]
    pub fn build(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        raw_val_domains: &[JoinedCathDomain],
    ) -> Option<Self> {
        if raw_val_domains.is_empty() {
            return None;
        }
        let selected_reps = select_dedup_cath_val_reps(raw_val_domains);
        if selected_reps.len() < 4 {
            return None;
        }
        let domains = extract_cath_val_domain_descriptors(p3d, &selected_reps);
        let mut sfam_totals: HashMap<CathSuperfamilyKey, u32> = HashMap::new();
        for d in &domains {
            *sfam_totals.entry(d.h_key).or_insert(0) += 1;
        }
        let sfam_sibling_counts: Vec<u32> = domains
            .iter()
            .map(|d| sfam_totals[&d.h_key].saturating_sub(1))
            .collect();
        let eligible: Vec<usize> = (0..domains.len())
            .filter(|&i| sfam_sibling_counts[i] > 0)
            .collect();
        if eligible.is_empty() {
            return None;
        }
        let q_cap = eligible.len().min(MAX_CATH_VAL_QUERIES);
        let q_step = (eligible.len() as f64) / (q_cap as f64);
        let query_indices: Vec<usize> = (0..q_cap)
            .map(|k| {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "k * q_step is bounded by eligible.len()"
                )]
                let idx = ((k as f64) * q_step) as usize;
                eligible[idx.min(eligible.len() - 1)]
            })
            .collect();

        Some(Self {
            domains,
            query_indices,
            sfam_sibling_counts,
        })
    }
}

/// Exact permutation-invariant tie-grouping key for Stage-2 EVD-ranked hits (strictly excludes IDs).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CathStage2TieKey {
    e_value_bits: u64,
    bit_score_bits: u32,
    dp_score: i32,
}

/// Computes exact permutation-invariant, tie-averaged CATH H-superfamily ROC1:
/// - **TP** = same `C.A.T.H` superfamily (distinct `S35` cluster)
/// - **Ignored** = same `C.A.T` Topology with different `H`
/// - **First FP** = different `C.A.T` Topology (with exact hypergeometric `n_tp / (n_fp + 1)` tie averaging)
#[must_use]
pub fn compute_cath_tie_averaged_roc1(
    q_h: CathSuperfamilyKey,
    ranked_best_first: &[(u64, u32, i32, CathSuperfamilyKey)],
    total_sfam_siblings: u32,
) -> Option<f64> {
    if total_sfam_siblings == 0 {
        return None;
    }
    let mut tp = 0.0f64;
    let mut i = 0usize;
    while i < ranked_best_first.len() {
        let g_key = CathStage2TieKey {
            e_value_bits: ranked_best_first[i].0,
            bit_score_bits: ranked_best_first[i].1,
            dp_score: ranked_best_first[i].2,
        };
        let mut j = i + 1;
        while j < ranked_best_first.len() {
            let next_key = CathStage2TieKey {
                e_value_bits: ranked_best_first[j].0,
                bit_score_bits: ranked_best_first[j].1,
                dp_score: ranked_best_first[j].2,
            };
            if next_key != g_key {
                break;
            }
            j += 1;
        }
        let mut g_tp = 0u32;
        let mut g_fp = 0u32;
        for &(_, _, _, t_h) in &ranked_best_first[i..j] {
            if q_h.same_superfamily(t_h) {
                g_tp += 1;
            } else if !q_h.same_topology(t_h) {
                g_fp += 1;
            }
        }
        if g_fp == 0 {
            tp += f64::from(g_tp);
        } else {
            tp += f64::from(g_tp) / f64::from(g_fp + 1);
            break;
        }
        i = j;
    }
    Some((tp / f64::from(total_sfam_siblings)).clamp(0.0, 1.0))
}

fn sample_categorical_20(cdf: &[f64; VQVAE_NUM_CENTROIDS], rng: &mut SplitMix64) -> usize {
    #[expect(
        clippy::cast_precision_loss,
        reason = "53-bit uniform mantissa maps cleanly to [0, 1)"
    )]
    let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
    for (idx, &c) in cdf.iter().enumerate() {
        if u <= c {
            return idx;
        }
    }
    VQVAE_NUM_CENTROIDS - 1
}

fn build_normalized_cdf<const N: usize>(probs: &[f64; N], floor: f64) -> [f64; N] {
    let mut cdf = [0.0f64; N];
    let mut acc = 0.0f64;
    for (slot, &p) in cdf.iter_mut().zip(probs.iter()) {
        acc += p.max(floor);
        *slot = acc;
    }
    if acc > 0.0 {
        for slot in &mut cdf {
            *slot /= acc;
        }
    }
    cdf
}

fn fit_gumbel_mle_from_scores(scores: &[f64], seq_len: usize) -> KarlinAltschulParams {
    #[expect(
        clippy::cast_precision_loss,
        reason = "EVD sample count is <= 4096, exact in f64"
    )]
    let n_f = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / n_f;
    let var = scores
        .iter()
        .map(|&s| {
            let d = s - mean;
            d * d
        })
        .sum::<f64>()
        / n_f;
    let std_dev = var.sqrt().max(1.0);
    // Method-of-moments initial guess for Gumbel scale lambda = pi / (sqrt(6) * sigma)
    let mut lambda = (core::f64::consts::PI / (6.0f64.sqrt() * std_dev)).clamp(0.02, 1.5);

    // 16 Newton-Raphson MLE iterations solving: 1/lambda - mean + (sum s e^{-lambda s}) / (sum e^{-lambda s}) = 0
    for _ in 0..16 {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for &x in scores {
            let shifted = (x - mean).clamp(-400.0, 400.0);
            let e = (-lambda * shifted).exp();
            s0 += e;
            s1 += shifted * e;
            s2 += shifted * shifted * e;
        }
        if s0 <= 1e-30 || !s0.is_finite() {
            break;
        }
        let ratio1 = s1 / s0;
        let ratio2 = s2 / s0;
        let f = (1.0 / lambda) + ratio1;
        let df = -(1.0 / (lambda * lambda)) - (ratio2 - ratio1 * ratio1);
        if df.abs() < 1e-12 || !df.is_finite() {
            break;
        }
        let next = (lambda - f / df).clamp(0.02, 1.5);
        if (next - lambda).abs() < 1e-6 {
            lambda = next;
            break;
        }
        lambda = next;
    }

    let mut sum_exp = 0.0f64;
    for &x in scores {
        let shifted = (x - mean).clamp(-400.0, 400.0);
        sum_exp += (-lambda * shifted).exp();
    }
    let mu = mean - (sum_exp / n_f).max(1e-300).ln() / lambda;
    #[expect(
        clippy::cast_precision_loss,
        reason = "EVD sequence length is 200, exact in f64"
    )]
    let m_n = (seq_len as f64) * (seq_len as f64);
    let k = ((lambda * mu).exp() / m_n).clamp(0.005, 0.25);

    KarlinAltschulParams {
        lambda,
        k,
        h: 0.140,
    }
}

/// Calibrates Altschul-Gish (1996) Gumbel extreme-value distribution parameters `(\lambda, K, H)`
/// for a candidate `scores_3di` matrix and `(w_1d, w_3di)` weighting via Newton-Raphson Gumbel MLE
/// over deterministic random non-homologous Local Smith-Waterman alignments.
#[must_use]
pub fn calibrate_gumbel_evd_params(
    scores_3di: &[[i8; 21]; 21],
    marginal_3di_probs: &[f64; VQVAE_NUM_CENTROIDS],
    w_1d: i32,
    w_3di: i32,
    num_samples: usize,
) -> KarlinAltschulParams {
    const SEQ_LEN: usize = 200;
    let cdf_3di = build_normalized_cdf(marginal_3di_probs, 1e-6);
    let mut aa_probs = [0.0f64; 20];
    for (slot, &p) in aa_probs
        .iter_mut()
        .zip(pvault_core::blosum::BLOSUM62_BG_PROBS.iter().take(20))
    {
        *slot = f64::from(p);
    }
    let cdf_aa = build_normalized_cdf(&aa_probs, 0.0);

    let n = num_samples.clamp(128, 4_096);
    let weights = JointScoringWeights {
        w_1d,
        w_3di,
        scores_3di,
    };

    let scores: Vec<f64> = (0..n)
        .into_par_iter()
        .map_init(AlignerScratch::new, |scratch, sample_idx| {
            let mut rng = SplitMix64::new(
                0x6E65_7745_5644_4341u64
                    ^ ((sample_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut q_aa = [Residue::A; SEQ_LEN];
            let mut t_aa = [Residue::A; SEQ_LEN];
            let mut q_3di = [State3Di::S0; SEQ_LEN];
            let mut t_3di = [State3Di::S0; SEQ_LEN];
            for k in 0..SEQ_LEN {
                q_aa[k] = Residue::ALL[sample_categorical_20(&cdf_aa, &mut rng)];
                t_aa[k] = Residue::ALL[sample_categorical_20(&cdf_aa, &mut rng)];
                q_3di[k] = State3Di::ALL[sample_categorical_20(&cdf_3di, &mut rng)];
                t_3di[k] = State3Di::ALL[sample_categorical_20(&cdf_3di, &mut rng)];
            }
            let dp = score_joint_1d_3di_with_scores_into_scratch(
                &q_aa, &q_3di, &t_aa, &t_3di, weights, scratch,
            )
            .map_or(0, |s| s.0);
            f64::from(dp)
        })
        .collect();

    fit_gumbel_mle_from_scores(&scores, SEQ_LEN)
}

struct CathEvalContext<'a> {
    panel: &'a CathValidationPanel,
    encoded_3di: &'a [Vec<State3Di>],
    w_joint: JointScoringWeights<'a>,
    w_pure: JointScoringWeights<'a>,
    ka_joint: KarlinAltschulParams,
    ka_pure: KarlinAltschulParams,
    db_seqs: u64,
}

fn evaluate_single_cath_query(
    ctx: &CathEvalContext<'_>,
    q_idx: usize,
    scratch: &mut AlignerScratch,
) -> (Option<f64>, Option<f64>) {
    let q = &ctx.panel.domains[q_idx];
    let q_3di = &ctx.encoded_3di[q_idx];
    let q_len = u16::try_from(q_3di.len()).unwrap_or(u16::MAX);
    let mut joint_hits: Vec<(u64, u32, i32, CathSuperfamilyKey)> =
        Vec::with_capacity(ctx.panel.domains.len());
    let mut pure_hits: Vec<(u64, u32, i32, CathSuperfamilyKey)> =
        Vec::with_capacity(ctx.panel.domains.len());

    for (t_idx, t) in ctx.panel.domains.iter().enumerate() {
        if t_idx == q_idx {
            continue;
        }
        let t_3di = &ctx.encoded_3di[t_idx];
        let t_len = u16::try_from(t_3di.len()).unwrap_or(u16::MAX);

        let dp_j = score_joint_1d_3di_with_scores_into_scratch(
            &q.residues,
            q_3di,
            &t.residues,
            t_3di,
            ctx.w_joint,
            scratch,
        )
        .map_or(0, |s| s.0);
        let st_j = compute_local_pairwise_karlin_altschul_stats(
            dp_j,
            q_len,
            t_len,
            ctx.db_seqs,
            ctx.ka_joint,
        );
        joint_hits.push((
            st_j.e_value.to_bits(),
            st_j.bit_score.to_bits(),
            dp_j,
            t.h_key,
        ));

        let dp_p = score_joint_1d_3di_with_scores_into_scratch(
            &q.residues,
            q_3di,
            &t.residues,
            t_3di,
            ctx.w_pure,
            scratch,
        )
        .map_or(0, |s| s.0);
        let st_p = compute_local_pairwise_karlin_altschul_stats(
            dp_p,
            q_len,
            t_len,
            ctx.db_seqs,
            ctx.ka_pure,
        );
        pure_hits.push((
            st_p.e_value.to_bits(),
            st_p.bit_score.to_bits(),
            dp_p,
            t.h_key,
        ));
    }

    let cmp_best = |a: &(u64, u32, i32, CathSuperfamilyKey),
                    b: &(u64, u32, i32, CathSuperfamilyKey)| {
        f64::from_bits(a.0)
            .total_cmp(&f64::from_bits(b.0))
            .then_with(|| f32::from_bits(b.1).total_cmp(&f32::from_bits(a.1)))
            .then_with(|| b.2.cmp(&a.2))
    };
    joint_hits.sort_unstable_by(cmp_best);
    pure_hits.sort_unstable_by(cmp_best);

    let n_sibs = ctx.panel.sfam_sibling_counts[q_idx];
    (
        compute_cath_tie_averaged_roc1(q.h_key, &joint_hits, n_sibs),
        compute_cath_tie_averaged_roc1(q.h_key, &pure_hits, n_sibs),
    )
}

/// Evaluates a candidate VQ-VAE model + substitution matrix on [`CathValidationPanel`] using
/// exact all-vs-all Stage-2 Local SW + candidate-calibrated Karlin-Altschul E-values (`INV-3DI-KA-PAIRWISE-LEN-NORM-1`).
#[must_use]
pub fn evaluate_cath_validation_panel(
    panel: &CathValidationPanel,
    weights: &VqVaeEncoderWeights,
    scores_3di: &[[i8; 21]; 21],
    marginal_3di_probs: &[f64; VQVAE_NUM_CENTROIDS],
) -> CathValidationReport {
    let trans = AlignedTransposedVqVaeWeights::from_weights(weights);
    let encoded_3di: Vec<Vec<State3Di>> = panel
        .domains
        .par_iter()
        .map(|dom| {
            dom.descriptors
                .iter()
                .map(|opt_d| match opt_d {
                    Some(desc) => encode_descriptor_with_transposed_weights(desc, weights, &trans),
                    None => State3Di::Unknown,
                })
                .collect()
        })
        .collect();

    let ka_joint = calibrate_gumbel_evd_params(scores_3di, marginal_3di_probs, 1, 2, 512);
    let ka_pure = calibrate_gumbel_evd_params(scores_3di, marginal_3di_probs, 0, 2, 512);
    let ctx = CathEvalContext {
        panel,
        encoded_3di: &encoded_3di,
        w_joint: JointScoringWeights {
            w_1d: 1,
            w_3di: 2,
            scores_3di,
        },
        w_pure: JointScoringWeights {
            w_1d: 0,
            w_3di: 2,
            scores_3di,
        },
        ka_joint,
        ka_pure,
        db_seqs: panel.domains.len() as u64,
    };

    let per_query: Vec<(Option<f64>, Option<f64>)> = panel
        .query_indices
        .par_iter()
        .map_init(AlignerScratch::new, |scratch, &q_idx| {
            evaluate_single_cath_query(&ctx, q_idx, scratch)
        })
        .collect();

    let mean_opt = |vals: Vec<f64>| -> f64 {
        if vals.is_empty() {
            0.0
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "query count is bounded by panel size (< 10k), exact in f64"
            )]
            let denom = vals.len() as f64;
            vals.iter().sum::<f64>() / denom
        }
    };
    let joint_roc1 = mean_opt(per_query.iter().filter_map(|x| x.0).collect());
    let pure_roc1 = mean_opt(per_query.iter().filter_map(|x| x.1).collect());

    CathValidationReport {
        total_domains: panel.domains.len(),
        evaluated_queries: panel.query_indices.len(),
        joint_superfamily_roc1: (joint_roc1 * 10_000.0).round() / 10_000.0,
        pure_3di_superfamily_roc1: (pure_roc1 * 10_000.0).round() / 10_000.0,
        lambda_joint: (ka_joint.lambda * 10_000.0).round() / 10_000.0,
        k_joint: (ka_joint.k * 10_000.0).round() / 10_000.0,
        lambda_pure_3di: (ka_pure.lambda * 10_000.0).round() / 10_000.0,
        k_pure_3di: (ka_pure.k * 10_000.0).round() / 10_000.0,
    }
}
