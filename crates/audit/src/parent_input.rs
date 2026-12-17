//! Zero-Fallthrough Polymorphic `parent` Classification (`ParentInputKind`) & Multi-Chain Inline
//! `.pdb`/`.cif` / `@s_<16-hex>` Parent Binding (`pvault_audit::parent_input`).
//!
//! Architecture & Invariants:
//! - `INV-PARENT-ZERO-FALLTHROUGH-1`: `ParentInputKind::classify` is a total, disjoint 6-way
//!   lexical partition (`StagedHandle`, `InlineStructureText`, `InlineFasta`, `LocalStructurePath`,
//!   `SingleTokenAccession`, `BareRawSequence`). Staged handles, inline structures, and local paths
//!   never fall through to accession lookup or bare amino-acid parsing.
//! - `INV-INLINE-3D-CHAIN-MATCH-3`: Deterministic 4-rule chain binding for inline/staged `.pdb`/`.cif`
//!   parents, enforcing coverage-gated BLOSUM62 auto-matching (`>= 75%` cov, `>= 80%` unique id with
//!   `> 0.5%` margin) and fail-closed `MAX_AUDIT_CHAINS` (`16`) ceiling on `parent`-only audits.

use crate::dto::{ResolvedParentChain, ResolvedParentSource};
use crate::fasta_input::MAX_AUDIT_CHAINS;
use crate::stage0::validate_parent_chain_length;
use pvault_3d::pdb_ingest::{
    ParsedInlineChain, ParsedInlineStructure, looks_like_inline_structure_text,
    looks_like_staged_structure_handle, parse_staged_structure_ref, split_structure_chain_suffix,
};
use pvault_core::epistasis::compute_pairwise_indel_consistent_identity;
use pvault_core::types::Residue;
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{
    StagedChainEntry, StagedStructureBundle, looks_like_local_structure_path,
};
use std::sync::Arc;

/// Minimum glocal query and min-length coverage (`75%`) required for automatic single-chain
/// matching against a multi-chain `.pdb`/`.cif` parent (`INV-INLINE-3D-CHAIN-MATCH-3`).
const MIN_INLINE_AUTO_MATCH_COV_PCT: usize = 75;

/// Minimum pairwise indel-consistent identity (`80.0%`) required for automatic single-chain
/// matching against a multi-chain `.pdb`/`.cif` parent (`INV-INLINE-3D-CHAIN-MATCH-3`).
const MIN_INLINE_AUTO_MATCH_PCT_ID: f32 = 80.0;

/// Minimum identity separation (`> 0.5%`) above the runner-up qualifying chain required for
/// unambiguous single-chain auto-matching (`INV-INLINE-3D-CHAIN-MATCH-3`).
const MIN_INLINE_AUTO_MATCH_MARGIN_PCT: f32 = 0.5;

/// Closed, strictly disjoint 6-way lexical classifier for polymorphic `ConstructAuditQuery::parent`
/// (`INV-PARENT-ZERO-FALLTHROUGH-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParentInputKind<'a> {
    /// Tenant-isolated staged structure handle (`@s_<16-hex>[#<chain>]`, or malformed `@s_*`).
    StagedHandle(&'a str),
    /// Inline `.pdb` or `.cif`/`mmCIF` coordinate payload (`<= MAX_INLINE_STRUCTURE_BYTES`).
    InlineStructureText(&'a str),
    /// Inline FASTA record(s) starting with `>`.
    InlineFasta(&'a str),
    /// Local filesystem `.pdb`/`.cif`/`.mmcif`/`.ent[.gz][#<chain>]` or slash-delimited path
    /// (excluding vault domain-slice `<acc>/<start>-<end>` tokens).
    LocalStructurePath {
        path: &'a str,
        chain: Option<&'a str>,
    },
    /// Single-token vault or `.p3d` accession (falling back to bare `>= 25 aa` canonical AA only
    /// if absent from both vault and `.p3d`, `INV-W1-BARE-PARENT-FAILCLOSED-3`).
    SingleTokenAccession(&'a str),
    /// Multi-chain `:`-delimited or whitespace-containing bare amino-acid sequence (`>= 25 aa`).
    BareRawSequence(&'a str),
}

impl<'a> ParentInputKind<'a> {
    /// Classifies a trimmed, non-empty `parent` string into one of 6 strictly disjoint variants.
    #[must_use]
    pub fn classify(raw: &'a str) -> Self {
        if looks_like_staged_structure_handle(raw) {
            return Self::StagedHandle(raw);
        }
        if looks_like_inline_structure_text(raw) {
            return Self::InlineStructureText(raw);
        }
        if raw.starts_with('>') {
            return Self::InlineFasta(raw);
        }
        if looks_like_local_structure_path(raw) {
            let (path, chain) = split_structure_chain_suffix(raw);
            return Self::LocalStructurePath { path, chain };
        }
        if !raw.contains(':') && !raw.bytes().any(|b| b.is_ascii_whitespace()) {
            return Self::SingleTokenAccession(raw);
        }
        Self::BareRawSequence(raw)
    }
}

/// Validates and parses a `@s_<16-hex>[#<chain>]` token for [`ParentInputKind::StagedHandle`].
pub(crate) fn parse_parent_staged_handle(
    raw: &str,
) -> anyhow::Result<pvault_3d::pdb_ingest::StagedStructureRef<'_>> {
    parse_staged_structure_ref(raw)
}

struct InlineParentCandidate {
    label: String,
    chain_label: String,
    residues: Vec<Residue>,
    precomputed_3d: Arc<PrecomputedCluster3d>,
}

impl InlineParentCandidate {
    fn from_parsed_inline(chain: &ParsedInlineChain) -> Self {
        let precomputed_3d = Arc::new(PrecomputedCluster3d::from_inline_chain(chain));
        let label = format_inline_parent_label(&chain.accession, &chain.chain_label);
        Self {
            label,
            chain_label: chain.chain_label.clone(),
            residues: chain.residues.clone(),
            precomputed_3d,
        }
    }

    fn from_staged_entry(entry: &StagedChainEntry) -> Self {
        let label = format_inline_parent_label(&entry.accession, &entry.chain_id);
        Self {
            label,
            chain_label: entry.chain_id.clone(),
            residues: entry.precomputed_3d.active_3d_residues().to_vec(),
            precomputed_3d: Arc::clone(&entry.precomputed_3d),
        }
    }

    fn into_resolved_parent(self) -> anyhow::Result<ResolvedParentChain> {
        validate_parent_chain_length(&self.label, self.residues.len())?;
        Ok(ResolvedParentChain {
            label: self.label.clone(),
            residues: self.residues,
            source: ResolvedParentSource::InlineStructure {
                label: self.label,
                chain_label: self.chain_label,
                precomputed_3d: self.precomputed_3d,
            },
            domain_slice_span: None,
        })
    }
}

fn format_inline_parent_label(accession: &str, chain_label: &str) -> String {
    let clean_acc = accession.trim();
    if clean_acc.is_empty() {
        format!("inline_chain_{chain_label}")
    } else if clean_acc.ends_with(&format!("_{chain_label}")) || clean_acc == chain_label {
        clean_acc.to_owned()
    } else {
        format!("{clean_acc}_{chain_label}")
    }
}

fn format_available_chains(cands: &[InlineParentCandidate]) -> String {
    cands
        .iter()
        .map(|c| format!("{} ({} aa)", c.chain_label, c.residues.len()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn find_candidate_by_chain_label(cands: &[InlineParentCandidate], req: &str) -> Option<usize> {
    if let Some(idx) = cands.iter().position(|c| c.chain_label == req) {
        return Some(idx);
    }
    let mut ci = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.chain_label.eq_ignore_ascii_case(req));
    let (first_idx, _) = ci.next()?;
    ci.next().is_none().then_some(first_idx)
}

#[derive(Copy, Clone)]
struct ChainAutoMatchScore {
    idx: usize,
    pct_id: f32,
    query_cov_pct: f32,
    qualifies: bool,
}

fn score_chain_for_auto_match(
    idx: usize,
    query_res: &[Residue],
    cand_res: &[Residue],
) -> ChainAutoMatchScore {
    if query_res.is_empty() || cand_res.is_empty() {
        return ChainAutoMatchScore {
            idx,
            pct_id: 0.0,
            query_cov_pct: 0.0,
            qualifies: false,
        };
    }
    let homologous =
        crate::linkers_orthologs::are_sequences_homologous_blosum62(query_res, cand_res);
    let pair = compute_pairwise_indel_consistent_identity(query_res, cand_res);
    let aligned = usize::from(pair.aligned_positions);
    let min_len = query_res.len().min(cand_res.len()).max(1);
    let pct_id = pair.pct_id_rounded_1dp();
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence lengths are <= MAX_AUDIT_RESIDUES (16384), exact in f32"
    )]
    let query_cov_pct = (aligned as f32 * 100.0) / (query_res.len() as f32);
    let cov_ok = aligned.saturating_mul(100) >= MIN_INLINE_AUTO_MATCH_COV_PCT * query_res.len()
        && aligned.saturating_mul(100) >= MIN_INLINE_AUTO_MATCH_COV_PCT * min_len;
    let qualifies = homologous && cov_ok && pct_id >= MIN_INLINE_AUTO_MATCH_PCT_ID;
    ChainAutoMatchScore {
        idx,
        pct_id,
        query_cov_pct,
        qualifies,
    }
}

fn auto_match_single_query_to_multichain_parent(
    query_res: &[Residue],
    mut cands: Vec<InlineParentCandidate>,
) -> anyhow::Result<Vec<ResolvedParentChain>> {
    let scores: Vec<ChainAutoMatchScore> = cands
        .iter()
        .enumerate()
        .map(|(idx, c)| score_chain_for_auto_match(idx, query_res, &c.residues))
        .collect();
    let mut qualifying: Vec<ChainAutoMatchScore> =
        scores.iter().copied().filter(|s| s.qualifies).collect();
    qualifying.sort_by(|a, b| {
        b.pct_id
            .total_cmp(&a.pct_id)
            .then_with(|| b.query_cov_pct.total_cmp(&a.query_cov_pct))
    });
    if let Some(best) = qualifying.first().copied() {
        let ambiguous = qualifying.get(1).is_some_and(|second| {
            (best.pct_id - second.pct_id) <= MIN_INLINE_AUTO_MATCH_MARGIN_PCT
        });
        if !ambiguous {
            let chosen = cands.swap_remove(best.idx);
            return Ok(vec![chosen.into_resolved_parent()?]);
        }
    }
    let summary = scores
        .iter()
        .map(|s| {
            format!(
                "{} (id={:.1}%, cov={:.0}%)",
                cands[s.idx].chain_label, s.pct_id, s.query_cov_pct
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    anyhow::bail!(
        "Multi-chain 3D parent could not unambiguously auto-match query sequence (requires BLOSUM62 homology, >= {MIN_INLINE_AUTO_MATCH_COV_PCT}% coverage, and unique >= {MIN_INLINE_AUTO_MATCH_PCT_ID:.0}% identity); available chains: [{summary}]. Specify 'parent_chain' or append '#<chain>'."
    )
}

fn select_candidates_for_audit(
    mut cands: Vec<InlineParentCandidate>,
    explicit_chain: Option<&str>,
    query_chains: &[ParsedFastaChain],
) -> anyhow::Result<Vec<ResolvedParentChain>> {
    if cands.is_empty() {
        anyhow::bail!("3D parent structure contains no valid polypeptide chains");
    }
    // Rule 1: Explicit chain selector picks exact chain (fail closed listing available chains).
    if let Some(req) = explicit_chain.map(str::trim).filter(|s| !s.is_empty()) {
        let Some(idx) = find_candidate_by_chain_label(&cands, req) else {
            anyhow::bail!(
                "Requested parent_chain '{}' not found in 3D parent structure (available chains: [{}])",
                req,
                format_available_chains(&cands)
            );
        };
        let chosen = cands.swap_remove(idx);
        return Ok(vec![chosen.into_resolved_parent()?]);
    }
    // Single-chain structure: always binds cleanly (Rule 2/3/4 degenerate case).
    if cands.len() == 1 {
        let only = cands.swap_remove(0);
        return Ok(vec![only.into_resolved_parent()?]);
    }
    // Rule 4: Omitted `sequence` (`parent` alone) seeds all chains up to `MAX_AUDIT_CHAINS` (`16`).
    if query_chains.is_empty() {
        if cands.len() > MAX_AUDIT_CHAINS {
            anyhow::bail!(
                "3D parent structure has {} chains, exceeding MAX_AUDIT_CHAINS ({MAX_AUDIT_CHAINS}) for parent-only audit; available chains: [{}]. Select a chain via 'parent_chain' or '#<chain>'.",
                cands.len(),
                format_available_chains(&cands)
            );
        }
        return cands
            .into_iter()
            .map(InlineParentCandidate::into_resolved_parent)
            .collect();
    }
    // Rule 2: Multi-chain PDB with N chains matching an N-chain query FASTA binds 1:1.
    if query_chains.len() == cands.len() {
        return cands
            .into_iter()
            .map(InlineParentCandidate::into_resolved_parent)
            .collect();
    }
    // Rule 3: Single-chain query sequence against multi-chain PDB auto-matches unambiguously.
    if query_chains.len() == 1 {
        return auto_match_single_query_to_multichain_parent(&query_chains[0].residues, cands);
    }
    anyhow::bail!(
        "Multi-chain 3D parent has {} chains ({}) which does not match {}-chain construct query; supply matching chain count or specify 'parent_chain' / '#<chain>'.",
        cands.len(),
        format_available_chains(&cands),
        query_chains.len()
    )
}

/// Resolves selected [`ResolvedParentChain`]s from a parsed inline `.pdb`/`.cif` structure.
pub(crate) fn select_inline_structure_parent_chains(
    parsed: &ParsedInlineStructure,
    explicit_chain: Option<&str>,
    query_chains: &[ParsedFastaChain],
) -> anyhow::Result<Vec<ResolvedParentChain>> {
    let cands: Vec<InlineParentCandidate> = parsed
        .chains
        .iter()
        .map(InlineParentCandidate::from_parsed_inline)
        .collect();
    select_candidates_for_audit(cands, explicit_chain, query_chains)
}

/// Resolves selected [`ResolvedParentChain`]s from a tenant-scoped [`StagedStructureBundle`].
pub(crate) fn select_staged_structure_parent_chains(
    bundle: &StagedStructureBundle,
    explicit_chain: Option<&str>,
    query_chains: &[ParsedFastaChain],
) -> anyhow::Result<Vec<ResolvedParentChain>> {
    let cands: Vec<InlineParentCandidate> = bundle
        .chains
        .iter()
        .map(InlineParentCandidate::from_staged_entry)
        .collect();
    select_candidates_for_audit(cands, explicit_chain, query_chains)
}
