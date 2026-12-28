//! Sequence Lookup, Multi-Domain Architecture Resolution, & Delta-Space Column Constraints
//! (`pvault_query::reader::lookup`).

use crate::reader::search::VaultSearchExt;
use core::ops::ControlFlow;
use pvault_codec::delta_codec::{
    DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    decode_record_to_sequence_and_span_with_lut_into, drive_rans_delta_visitor,
};
use pvault_core::biophysics::{SoaBiophysView, member_cys_pct_q, member_mw_deca_da};
use pvault_core::blosum::decode_sub_rank;
use pvault_core::packed::{pack_residues_5bit, packed_5bit_byte_len};
use pvault_core::search::extract_open_syncmers_residues;
use pvault_core::types::{
    AlignedCoreSpan, CLUSTER_TERMINI_ZONE_ANY_N_FALSE, CLUSTER_TERMINI_ZONE_ANY_N_TRUE,
    CanonicalSpan1, CentroidCol0, CentroidCol1, ClusterBiophysZone, ClusterId, ClusterMemberRole,
    FamilyId, Percentage, PolypeptideSlice, RawSeqBiophys, RawSyncmerShardMeta, Residue,
    SYNCMER_SHARD_CLUSTERS, SeqId, SubRank, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::global_uniprot_reference;
use pvault_storage::metadata::index::parse_accession_residue_span;
use pvault_storage::pdom::extract_uniprot_protein_stem;
use pvault_storage::reader::{CentroidProfile, VaultReader};
use pvault_storage::syncmer_index::SyncmerIndexView;
use roaring::RoaringBitmap;
use std::num::{NonZeroU16, NonZeroU32};

/// Specificity-Determining Position (SDP) / active-site column predicate evaluated directly on
/// `SequenceDelta` operations without dynamic programming.
#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ColumnConstraint {
    /// Centroid column `col` (0-based) must carry one of the residues in the 26-bit `allowed_mask`.
    ResidueIn {
        col: CentroidCol0,
        allowed_mask: u32,
    },
    /// Centroid column `col` (0-based) must not carry any residue in the 26-bit `forbidden_mask`.
    ResidueNotIn {
        col: CentroidCol0,
        forbidden_mask: u32,
    },
    /// Centroid column `col` (0-based) must have an insertion of length `>= min_len`.
    HasInsertionAt {
        col: CentroidCol0,
        min_len: NonZeroU16,
    },
    /// Centroid column `col` (0-based) must be deleted (gap `-`) in the member sequence.
    HasDeletionAt { col: CentroidCol0 },
}

impl ColumnConstraint {
    /// Parses a comma- or whitespace-separated SDP rule expression (e.g. `"189D, 216G, 226[GA], !74A, +120, -45"`)
    /// using 1-based centroid column coordinates into a list of [`ColumnConstraint`]s.
    pub fn parse_rule_list(spec: &str) -> anyhow::Result<Vec<Self>> {
        let mut rules = Vec::new();
        for raw_token in spec.split([',', ';']) {
            let token = raw_token.trim();
            if token.is_empty() {
                continue;
            }
            rules.push(Self::parse_single_rule(token)?);
        }
        Ok(rules)
    }

    pub fn parse_single_rule(token: &str) -> anyhow::Result<Self> {
        let t = token.trim();
        if t.is_empty() {
            anyhow::bail!("Empty SDP column constraint");
        }
        if let Some(prefix_rule) = Self::parse_prefix_indel_sdp_rule(t, token)? {
            return Ok(prefix_rule);
        }

        let (prefix_negated, body) = if let Some(stripped) = t.strip_prefix('!') {
            (true, stripped.trim())
        } else {
            (false, t)
        };

        let num_end = body.find(|c: char| !c.is_ascii_digit()).ok_or_else(|| {
            anyhow::anyhow!("Missing residue specification in SDP rule '{token}'")
        })?;
        let col = Self::parse_1based_sdp_col(&body[..num_end], token)?;
        let raw_spec = body[num_end..].trim();
        let (inline_negated, spec_part) = if let Some(rest) = raw_spec.strip_prefix("=!") {
            (true, rest.trim())
        } else if let Some(rest) = raw_spec.strip_prefix("!=") {
            (true, rest.trim())
        } else if let Some(rest) = raw_spec.strip_prefix('=') {
            (false, rest.trim())
        } else if let Some(rest) = raw_spec.strip_prefix('!') {
            (true, rest.trim())
        } else {
            (false, raw_spec)
        };
        if prefix_negated && inline_negated {
            anyhow::bail!("Double negation is not permitted in SDP rule '{token}'");
        }
        Self::parse_column_spec_part(col, prefix_negated || inline_negated, spec_part, token)
    }

    fn parse_1based_sdp_col(col_str: &str, token: &str) -> anyhow::Result<CentroidCol0> {
        let col_1based: u16 = col_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid 1-based column in '{token}'"))?;
        let col1 = CentroidCol1::new(col_1based).ok_or_else(|| {
            anyhow::anyhow!("SDP column coordinates are 1-based (got 0 in '{token}')")
        })?;
        Ok(col1.to_0based())
    }

    fn parse_prefix_indel_sdp_rule(t: &str, token: &str) -> anyhow::Result<Option<Self>> {
        if let Some(rest) = t.strip_prefix('+') {
            let (col_str, min_str) = rest.split_once(':').unwrap_or((rest, "1"));
            let col = Self::parse_1based_sdp_col(col_str, token)?;
            let min_val: u16 = min_str
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid insertion min_len in '{token}'"))?;
            let min_len = NonZeroU16::new(min_val.max(1)).unwrap_or(NonZeroU16::MIN);
            return Ok(Some(Self::HasInsertionAt { col, min_len }));
        }
        if let Some(rest) = t.strip_prefix('-') {
            let col = Self::parse_1based_sdp_col(rest, token)?;
            return Ok(Some(Self::HasDeletionAt { col }));
        }
        Ok(None)
    }

    fn parse_column_spec_part(
        col: CentroidCol0,
        negated: bool,
        spec_part: &str,
        token: &str,
    ) -> anyhow::Result<Self> {
        if spec_part == "-" {
            if negated {
                anyhow::bail!("Negated indel constraints are not supported in SDP rule '{token}'");
            }
            return Ok(Self::HasDeletionAt { col });
        }
        if let Some(ins_part) = spec_part.strip_prefix('+') {
            if negated {
                anyhow::bail!("Negated indel constraints are not supported in SDP rule '{token}'");
            }
            let trimmed_ins = ins_part.trim();
            let min_val = if trimmed_ins.is_empty() {
                1u16
            } else {
                let parsed = trimmed_ins
                    .parse::<u16>()
                    .map_err(|_| anyhow::anyhow!("Invalid insertion min_len in '{token}'"))?;
                if parsed == 0 {
                    anyhow::bail!("Insertion min_len must be >= 1 in SDP rule '{token}'");
                }
                parsed
            };
            return Ok(Self::HasInsertionAt {
                col,
                min_len: NonZeroU16::new(min_val).unwrap_or(NonZeroU16::MIN),
            });
        }

        let letters = if spec_part.starts_with('[') && spec_part.ends_with(']') {
            &spec_part[1..spec_part.len() - 1]
        } else {
            spec_part
        };
        if letters.is_empty() {
            anyhow::bail!("Empty residue set in SDP rule '{token}'");
        }
        let mut mask = 0u32;
        for b in letters.bytes() {
            let res = Residue::from_ascii(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid IUPAC residue '{}' in SDP rule '{token}'",
                    b as char
                )
            })?;
            mask |= 1u32 << res.as_u8();
        }
        if negated {
            Ok(Self::ResidueNotIn {
                col,
                forbidden_mask: mask,
            })
        } else {
            Ok(Self::ResidueIn {
                col,
                allowed_mask: mask,
            })
        }
    }
}

/// Single domain brick within a stitched multi-domain protein architecture.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "DomainBrickDto")
)]
pub struct DomainBrick {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub seq_id: SeqId,
    pub cluster_id: ClusterId,
    pub family_id: FamilyId,
    pub family_name: String,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<CanonicalSpan1>,
    pub seq_len: u16,
}

/// Ordered N-to-C domain architecture for a protein stem across the vault.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProteinDomainArchitecture {
    pub uniprot_stem: String,
    pub organism: Option<String>,
    pub tax_id: Option<TaxId>,
    pub bricks: Vec<DomainBrick>,
}

/// Closed domain query selector for sub-millisecond sequence & header retrieval.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LookupQuery<'a> {
    ExactAccession(&'a str),
    AccessionPrefix {
        prefix: &'a str,
        limit: NonZeroU32,
    },
    AccessionStem {
        stem: &'a str,
        limit: NonZeroU32,
    },
    BySeqId(SeqId),
    BySequenceHash {
        residues: &'a [Residue],
        limit: NonZeroU32,
    },
}

/// Cohesive domain record returned by [`VaultReader::lookup_sequences`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceLookupRecord {
    pub seq_id: SeqId,
    pub cluster_id: ClusterId,
    pub member_role: ClusterMemberRole,
    pub accession: String,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub family_id: Option<FamilyId>,
    pub family_name: Option<String>,
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    pub seq_len: u16,
    pub aligned_span: Option<AlignedCoreSpan>,
    pub canonical_span: Option<CanonicalSpan1>,
    pub residues: Vec<Residue>,
}

impl SequenceLookupRecord {
    #[must_use]
    pub fn residues_ascii(&self) -> String {
        self.residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect()
    }
}

/// Pre-analyzed column constraint horizon, sparse column indices, and 4-byte header rejection bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CompiledColumnConstraints {
    /// At least one rule targets a column `>= c_len`, which evaluates to `false` for all members.
    OutOfBoundsRule,
    /// Active rule set bounded to `0..=max_constrained_col` and sorted by `(finalized_after_col, col_idx)`.
    Active(ActiveColumnConstraints),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveColumnConstraints {
    rules: Vec<ColumnConstraint>,
    constrained_cols: Vec<usize>,
    insertion_cols: Vec<usize>,
    min_required_residue_col: Option<usize>,
    min_required_insertion_col: Option<usize>,
    max_valid_start_pos: usize,
    requires_nonempty_ops: bool,
    max_constrained_col: usize,
}

impl ActiveColumnConstraints {
    #[inline]
    const fn rejects_header(&self, start_pos: usize, op_count: usize) -> bool {
        (self.requires_nonempty_ops && op_count == 0) || start_pos > self.max_valid_start_pos
    }
}

impl ColumnConstraint {
    #[inline]
    const fn col_idx(self) -> usize {
        match self {
            Self::ResidueIn { col, .. }
            | Self::ResidueNotIn { col, .. }
            | Self::HasInsertionAt { col, .. }
            | Self::HasDeletionAt { col } => col.as_usize(),
        }
    }

    #[inline]
    const fn finalized_after_col(self) -> usize {
        match self {
            Self::ResidueIn { col, .. }
            | Self::ResidueNotIn { col, .. }
            | Self::HasDeletionAt { col } => col.as_usize(),
            Self::HasInsertionAt { col, .. } => col.as_usize() + 1,
        }
    }
}

impl CompiledColumnConstraints {
    fn compile(rules: &[ColumnConstraint], c_len: usize) -> Self {
        let mut min_required_residue_col: Option<usize> = None;
        let mut min_required_insertion_col: Option<usize> = None;
        let mut max_constrained_col = 0usize;
        let mut constrained_cols = Vec::with_capacity(rules.len());
        let mut insertion_cols = Vec::new();

        for &rule in rules {
            let col = match rule {
                ColumnConstraint::ResidueIn { col, .. }
                | ColumnConstraint::ResidueNotIn { col, .. } => {
                    let c = col.as_usize();
                    min_required_residue_col =
                        Some(min_required_residue_col.map_or(c, |prev| prev.min(c)));
                    constrained_cols.push(c);
                    c
                }
                ColumnConstraint::HasInsertionAt { col, .. } => {
                    let c = col.as_usize();
                    min_required_insertion_col =
                        Some(min_required_insertion_col.map_or(c, |prev| prev.min(c)));
                    insertion_cols.push(c);
                    c
                }
                ColumnConstraint::HasDeletionAt { col } => {
                    let c = col.as_usize();
                    constrained_cols.push(c);
                    c
                }
            };
            if col >= c_len {
                return Self::OutOfBoundsRule;
            }
            if col > max_constrained_col {
                max_constrained_col = col;
            }
        }

        let mut sorted_rules = rules.to_vec();
        sorted_rules.sort_by_key(|r| (r.finalized_after_col(), r.col_idx()));
        constrained_cols.sort_unstable();
        constrained_cols.dedup();
        insertion_cols.sort_unstable();
        insertion_cols.dedup();

        let max_valid_start_pos = match (min_required_residue_col, min_required_insertion_col) {
            (Some(r), Some(i)) => r.min(i),
            (Some(r), None) => r,
            (None, Some(i)) => i,
            (None, None) => usize::MAX,
        };
        let requires_nonempty_ops =
            min_required_residue_col.is_some() || min_required_insertion_col.is_some();

        Self::Active(ActiveColumnConstraints {
            rules: sorted_rules,
            constrained_cols,
            insertion_cols,
            min_required_residue_col,
            min_required_insertion_col,
            max_valid_start_pos,
            requires_nonempty_ops,
            max_constrained_col,
        })
    }
}

/// Zero-allocation streaming rANS visitor that resets and populates only constrained columns (`O(|R|)`)
/// and evaluates finalized rules inside `should_continue` to abort rANS decoding on the first failing column
/// (`INV-COL-CONSTRAINT-STREAM-EARLY-EXIT-14`).
struct ColumnConstraintVisitor<'a> {
    c_len: usize,
    compiled: &'a ActiveColumnConstraints,
    next_rule_idx: usize,
    has_aligned_col: bool,
    failed: bool,
    col_residues: &'a mut [Option<Residue>],
    col_ins_len: &'a mut [u16],
}

impl DeltaOpVisitor for ColumnConstraintVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        _c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if self.compiled.rejects_header(start_pos, op_count) {
            self.failed = true;
            return Ok(ControlFlow::Break(()));
        }
        self.next_rule_idx = 0;
        self.has_aligned_col = false;
        self.failed = false;
        for &c in &self.compiled.constrained_cols {
            if let Some(slot) = self.col_residues.get_mut(c) {
                *slot = None;
            }
        }
        for &c in &self.compiled.insertion_cols {
            if let Some(slot) = self.col_ins_len.get_mut(c) {
                *slot = 0;
            }
        }
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, c_pos: usize) -> ControlFlow<()> {
        if self.failed || self.next_rule_idx == self.compiled.rules.len() {
            return ControlFlow::Break(());
        }
        while let Some(&rule) = self.compiled.rules.get(self.next_rule_idx) {
            if c_pos <= rule.finalized_after_col() {
                break;
            }
            if !evaluate_column_constraint(rule, self.col_residues, self.col_ins_len) {
                self.failed = true;
                return ControlFlow::Break(());
            }
            self.next_rule_idx += 1;
        }
        if self.next_rule_idx == self.compiled.rules.len() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        if run_len > 0 {
            self.has_aligned_col = true;
        }
        let end = (c_pos + run_len).min(centroid.len());
        for &col in &self.compiled.constrained_cols {
            if col < c_pos {
                continue;
            }
            if col >= end {
                break;
            }
            if let Some(slot) = self.col_residues.get_mut(col) {
                *slot = centroid.get(col).copied();
            }
        }
        Ok(())
    }

    #[inline]
    fn on_sub_start(&mut self, _c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if run_len > 0 {
            self.has_aligned_col = true;
        }
        Ok(())
    }

    #[inline]
    fn resolve_sub_ref(&self, col: usize, centroid: &[Residue]) -> anyhow::Result<Residue> {
        Ok(centroid.get(col).copied().unwrap_or(Residue::A))
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.has_aligned_col = true;
        if let Some(slot) = self.col_residues.get_mut(col) {
            *slot = Some(decode_sub_rank(ref_aa, rank));
        }
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if self.has_aligned_col
            && c_pos >= 1
            && (c_pos - 1) < self.c_len
            && let Some(slot) = self.col_ins_len.get_mut(c_pos - 1)
        {
            let ins_n = u16::try_from(run_len).unwrap_or(u16::MAX);
            *slot = slot.saturating_add(ins_n);
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, _c_pos: usize, _run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

struct ClusterColumnConstraintEvaluator<'a> {
    cursor: pvault_storage::format::SequentialClusterMemberCursor<'a>,
    tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
    centroid_residues: &'a [Residue],
    centroid_entropy_bins: &'a [pvault_core::types::EntropyBin],
    block_bytes: &'a [u8],
    c_len: usize,
    compiled: ActiveColumnConstraints,
    col_residues: Vec<Option<Residue>>,
    col_ins_len: Vec<u16>,
}

impl ClusterColumnConstraintEvaluator<'_> {
    #[inline]
    fn matches_member(&mut self, raw_id: u32) -> bool {
        let Some((pct_id_to_centroid, role)) = self.cursor.resolve_role_and_pct_id(raw_id) else {
            return false;
        };
        match role {
            ClusterMemberRole::Centroid => {
                for &c in &self.compiled.constrained_cols {
                    if let Some(slot) = self.col_residues.get_mut(c) {
                        *slot = self.centroid_residues.get(c).copied();
                    }
                }
                for &c in &self.compiled.insertion_cols {
                    if let Some(slot) = self.col_ins_len.get_mut(c) {
                        *slot = 0;
                    }
                }
                self.compiled.rules.iter().all(|&rule| {
                    evaluate_column_constraint(rule, &self.col_residues, &self.col_ins_len)
                })
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(self.block_bytes) else {
                    return false;
                };
                let Ok(frame) = MemberFrameView::parse_unbounded(rec) else {
                    return false;
                };
                let start_pos = usize::from(frame.core_delta.start_pos());
                let op_count = usize::from(frame.core_delta.op_count());
                if self.compiled.rejects_header(start_pos, op_count) {
                    return false;
                }
                let ctx = DeltaDecodeContext {
                    tables: self.tables,
                    luts: self.luts,
                    centroid: self.centroid_residues,
                    col_entropy_bins: self.centroid_entropy_bins,
                    pct_id_to_centroid,
                };
                let mut visitor = ColumnConstraintVisitor {
                    c_len: self.c_len,
                    compiled: &self.compiled,
                    next_rule_idx: 0,
                    has_aligned_col: false,
                    failed: false,
                    col_residues: &mut self.col_residues,
                    col_ins_len: &mut self.col_ins_len,
                };
                if drive_rans_delta_visitor(&ctx, frame.core_delta, &mut visitor).is_err()
                    || visitor.failed
                {
                    return false;
                }
                self.compiled.rules[visitor.next_rule_idx..]
                    .iter()
                    .all(|&rule| {
                        evaluate_column_constraint(rule, &self.col_residues, &self.col_ins_len)
                    })
            }
        }
    }
}

pub trait VaultLookupExt<S: VaultStorage> {
    fn filter_cluster_by_column_constraints(
        &self,
        cluster_id: ClusterId,
        candidates: &RoaringBitmap,
        rules: &[ColumnConstraint],
    ) -> anyhow::Result<RoaringBitmap>;

    fn resolve_domain_architecture(
        &self,
        uniprot_stem: &str,
    ) -> anyhow::Result<ProteinDomainArchitecture>;

    fn resolve_domain_architecture_masked(
        &self,
        uniprot_stem: &str,
        universe_mask: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ProteinDomainArchitecture>;

    fn lookup_sequences(&self, query: LookupQuery<'_>)
    -> anyhow::Result<Vec<SequenceLookupRecord>>;

    /// Stage 1a (`INV-D1-EXACT-ANCHOR-4`): Pass-1 zero-DP exact centroid probe in Section 3
    /// `CentroidArena` via compact syncmer run headers (`INV-SYNCMER-COMPACT-RUN-HDR`) and
    /// bounded fallback (`INV-SEARCH-BOUNDED-SCAN-1`), honoring `candidate_seqs` inline.
    fn find_exact_centroid_seq_id(
        &self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)>;

    /// Stage 1b (`INV-D1-EXACT-ANCHOR-4`): Bounded compact-vault (`num_clusters <= 512_000` and
    /// Section 6 `BiophysIndex` present) zone-pruned exact non-centroid member lookup over Range A
    /// multi-member clusters (`0..num_multi_clusters`), returning `None` in $O(1)$ on large vaults.
    fn find_exact_member_in_compact_vault(
        &self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)>;

    /// Stage 2 (`INV-D1-EXACT-ANCHOR-4`): Post-search cluster-local exact member lookup over
    /// candidate clusters using `ExactBiophysSignature` + `SoaBiophysView` pruning before
    /// `decode_sequence`, honoring `candidate_seqs` inline.
    fn find_exact_member_in_clusters(
        &self,
        cluster_ids: &[ClusterId],
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)>;
}

impl<S: VaultStorage> VaultLookupExt<S> for VaultReader<S> {
    /// Filters `candidates` inside `cluster_id` by evaluating [`ColumnConstraint`] rules
    /// directly on `SequenceDelta` operations without dynamic programming (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`).
    fn filter_cluster_by_column_constraints(
        &self,
        cluster_id: ClusterId,
        candidates: &RoaringBitmap,
        rules: &[ColumnConstraint],
    ) -> anyhow::Result<RoaringBitmap> {
        if rules.is_empty() || candidates.is_empty() {
            return Ok(candidates.clone());
        }
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let seq_range = meta.seq_id_range();
        if seq_range.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();

        let CompiledColumnConstraints::Active(compiled) =
            CompiledColumnConstraints::compile(rules, c_len)
        else {
            return Ok(RoaringBitmap::new());
        };

        let block_bytes = if meta.member_count > 1 {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        } else {
            bytes::Bytes::new()
        };

        let active_len = compiled.max_constrained_col + 1;
        let has_ins = compiled.min_required_insertion_col.is_some();
        let mut eval = ClusterColumnConstraintEvaluator {
            cursor: view.sequential_cluster_member_cursor(cluster_id, &meta),
            tables: &view.header().global_rans_cdfs,
            luts: self.decode_luts(),
            centroid_residues: &profile.residues,
            centroid_entropy_bins: &profile.entropy_bins,
            block_bytes: &block_bytes,
            c_len,
            compiled,
            col_residues: vec![None; active_len],
            col_ins_len: if has_ins {
                vec![0u16; active_len]
            } else {
                Vec::new()
            },
        };
        let mut matched = pvault_storage::metadata::MonotonicRunBitmap::new();
        if candidates.range_cardinality(seq_range.clone()) == u64::from(meta.member_count) {
            for raw_id in seq_range {
                if eval.matches_member(raw_id) {
                    matched.push_monotonic(raw_id);
                }
            }
        } else {
            for raw_id in candidates.range(seq_range) {
                if eval.matches_member(raw_id) {
                    matched.push_monotonic(raw_id);
                }
            }
        }

        Ok(matched.into_bitmap())
    }

    /// Stitches all domain bricks sharing a `UniProt` accession stem across the vault.
    fn resolve_domain_architecture(
        &self,
        uniprot_stem: &str,
    ) -> anyhow::Result<ProteinDomainArchitecture> {
        self.resolve_domain_architecture_masked(uniprot_stem, None)
    }

    /// Stitches all domain bricks sharing a `UniProt` accession stem or unified `.pdom` `ProteinId`,
    /// pivoting via unmasked Section 4 seed lookup into `.pdom` `PVDOM23` CSR (`INV-PDOM-LOCUS-COALESCE-1`).
    fn resolve_domain_architecture_masked(
        &self,
        uniprot_stem: &str,
        universe_mask: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ProteinDomainArchitecture> {
        let base_stem = extract_uniprot_protein_stem(uniprot_stem).to_owned();
        if base_stem.is_empty() {
            return Ok(ProteinDomainArchitecture {
                uniprot_stem: base_stem,
                organism: None,
                tax_id: None,
                bricks: Vec::new(),
            });
        }

        let dom = self.domain_sidecar();
        if let Some(loci) = collect_pdom_csr_loci_for_stem(
            self,
            &base_stem,
            &[],
            universe_mask,
            PdomSeedLookupMode::AllowPipeScan,
        ) {
            return Ok(build_csr_domain_architecture(
                self,
                dom.as_ref(),
                base_stem,
                &loci,
            ));
        }

        Ok(build_fallback_stem_domain_architecture(
            self,
            dom.as_ref(),
            base_stem,
            universe_mask,
        ))
    }

    /// Executes a sub-millisecond [`LookupQuery`] (`ExactAccession`, `AccessionPrefix`, `AccessionStem`,
    /// `BySeqId`, or `BySequenceHash`), coalescing Section 5 reads by cluster.
    fn lookup_sequences(
        &self,
        query: LookupQuery<'_>,
    ) -> anyhow::Result<Vec<SequenceLookupRecord>> {
        let matched: Vec<(SeqId, String)> = match query {
            LookupQuery::ExactAccession(acc) => match self.metadata().lookup_accession(acc) {
                Some(seq_id) => vec![(seq_id, acc.to_string())],
                None if pvault_core::types::accession::extract_explicit_uniprot_isoform_base(
                    acc,
                )
                .is_some() =>
                {
                    Vec::new()
                }
                None => self
                    .metadata()
                    .lookup_accession_stem(acc, NonZeroU32::MIN)
                    .into_iter()
                    .take(1)
                    .collect(),
            },
            LookupQuery::AccessionPrefix { prefix, limit } => {
                self.metadata().scan_accession_prefix(prefix, limit)
            }
            LookupQuery::AccessionStem { stem, limit } => {
                self.metadata().lookup_accession_stem(stem, limit)
            }
            LookupQuery::BySeqId(seq_id) => {
                if self.seq_entry(seq_id).is_none() {
                    return Ok(Vec::new());
                }
                let acc = self
                    .metadata()
                    .get_accession(seq_id)
                    .unwrap_or_else(|_| format!("seq_{}", seq_id.get()));
                vec![(seq_id, acc)]
            }
            LookupQuery::BySequenceHash { residues, limit } => {
                return lookup_by_exact_residues(self, residues, limit);
            }
        };

        if matched.is_empty() {
            return Ok(Vec::new());
        }

        let mut cluster_cache: std::collections::HashMap<
            ClusterId,
            (CentroidProfile, bytes::Bytes),
        > = std::collections::HashMap::new();
        let mut out = Vec::with_capacity(matched.len());
        for (seq_id, accession) in matched {
            out.push(decode_lookup_record(
                self,
                seq_id,
                accession,
                &mut cluster_cache,
            )?);
        }
        Ok(out)
    }

    fn find_exact_centroid_seq_id(
        &self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)> {
        let target_len = u16::try_from(residues.len()).ok()?;
        if target_len == 0 {
            return None;
        }
        let view = self.index_view();
        let mut matched_ids = Vec::with_capacity(1);
        collect_exact_centroid_matches(
            &view,
            residues,
            target_len,
            1,
            candidate_seqs,
            &mut matched_ids,
        );
        let sid = matched_ids.into_iter().next()?;
        let cid = view.cluster_id_for_seq(sid)?;
        Some((cid, sid))
    }

    fn find_exact_member_in_compact_vault(
        &self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)> {
        const COMPACT_VAULT_MAX_CLUSTERS: usize = 512_000;
        const COMPACT_VAULT_MAX_SEQS: u32 = 2_000_000;
        let target_len = u16::try_from(residues.len()).ok()?;
        if target_len == 0 {
            return None;
        }
        let view = self.index_view();
        if view.num_clusters() > COMPACT_VAULT_MAX_CLUSTERS
            || self.metadata().num_seqs() > COMPACT_VAULT_MAX_SEQS
        {
            return None;
        }
        let soa = view.soa_biophys()?;
        let curated_sp = self.has_curated_signal_peptide();
        let sig = ExactBiophysSignature::from_residues(residues, target_len);
        let spec = ExactMemberScanSpec {
            sig: &sig,
            soa: Some(&soa),
            curated_sp,
            residues,
            target_len,
            candidate_seqs,
            skip_centroid: true,
        };
        let num_multi = view.num_multi_clusters();
        for c_idx in 0..num_multi {
            let cid = u32::try_from(c_idx).ok().and_then(ClusterId::new)?;
            if let Some(sid) = scan_cluster_for_exact_member(self, &view, cid, &spec) {
                return Some((cid, sid));
            }
        }
        None
    }

    fn find_exact_member_in_clusters(
        &self,
        cluster_ids: &[ClusterId],
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, SeqId)> {
        let target_len = u16::try_from(residues.len()).ok()?;
        if target_len == 0 || cluster_ids.is_empty() {
            return None;
        }
        let view = self.index_view();
        let soa = view.soa_biophys();
        let curated_sp = self.has_curated_signal_peptide();
        let sig = ExactBiophysSignature::from_residues(residues, target_len);
        let spec = ExactMemberScanSpec {
            sig: &sig,
            soa: soa.as_ref(),
            curated_sp,
            residues,
            target_len,
            candidate_seqs,
            skip_centroid: false,
        };
        let mut seen: Vec<ClusterId> = Vec::with_capacity(cluster_ids.len());
        for &cid in cluster_ids {
            if seen.contains(&cid) {
                continue;
            }
            seen.push(cid);
            if let Some(sid) = scan_cluster_for_exact_member(self, &view, cid, &spec) {
                return Some((cid, sid));
            }
        }
        None
    }
}

/// Precomputed 32-byte dual-terminus biophysical equality signature for exact-residue lookup pruning
/// (`INV-LOOKUP-EXACT-SYNCMER-BIOPHYS-1` & `INV-BIOPHYS-FULL-CHAIN-1`).
///
/// Because an unannotated query sequence string may correspond either to a full-length protein
/// (`has_intact_n_term == true`, where a von Heijne signal peptide is cleaved before `tm_helices` /
/// `longest_idr`) or an internal domain slice (`has_intact_n_term == false`, where no SP cleavage
/// occurs), `ExactBiophysSignature` stores both `raw_intact` and `raw_uncleaved`, selecting the
/// exact variant in $O(1)$ via `Section 6` `intact_n_term_bits` and `cluster_termini_zones`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExactBiophysSignature {
    pub raw_intact: RawSeqBiophys,    // 14 B
    pub raw_uncleaved: RawSeqBiophys, // 14 B
    pub target_len: u16,              // 2 B
    pub cys_pct_q: u8,                // 1 B
    pub _pad: u8,                     // 1 B -> 32 B total
}

const _: () = assert!(core::mem::size_of::<ExactBiophysSignature>() == 32);
const _: () = assert!(core::mem::align_of::<ExactBiophysSignature>() == 16);

impl ExactBiophysSignature {
    #[inline]
    #[must_use]
    pub(crate) fn from_residues(residues: &[Residue], target_len: u16) -> Self {
        let raw_intact = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(residues));
        let raw_uncleaved = if raw_intact.has_signal_peptide() {
            RawSeqBiophys::from_polypeptide(PolypeptideSlice::cropped(residues))
        } else {
            raw_intact
        };
        let cys_pct_q = member_cys_pct_q(raw_intact.cys, target_len);
        Self {
            raw_intact,
            raw_uncleaved,
            target_len,
            cys_pct_q,
            _pad: 0,
        }
    }

    #[inline]
    fn zone_contains_raw(
        &self,
        raw: &RawSeqBiophys,
        zone: &ClusterBiophysZone,
        curated_sp: bool,
    ) -> bool {
        let mw_deca = member_mw_deca_da(self.target_len, zone.mean_res_mass_q);
        let raw_cols = ClusterBiophysZone::extract_u8_cols(raw, self.cys_pct_q);
        // On curated Swiss-Prot SP vaults (`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`), columns 13
        // (`topology_q`) and 14 (`longest_idr`) depend on curated `FT SIGNAL` rather than
        // predicted von Heijne SP, so exact-sequence lookup must skip them (`INV-SP-CURATED-HYDRATION-PARITY`).
        let col_limit = if curated_sp { 13 } else { raw_cols.len() };
        raw_cols[..col_limit]
            .iter()
            .enumerate()
            .all(|(i, &v)| (zone.min_cols[i]..=zone.max_cols[i]).contains(&v))
            && (zone.min_mw_deca_da..=zone.max_mw_deca_da).contains(&mw_deca)
    }

    /// Returns `true` iff every quantized metric in the terminus-eligible variant(s) of `self`
    /// falls inside `zone`'s `[min, max]` envelope (`0` false negatives).
    #[inline]
    #[must_use]
    pub(crate) fn zone_contains(
        &self,
        zone: &ClusterBiophysZone,
        termini_zone: Option<u8>,
        curated_sp: bool,
    ) -> bool {
        if let Some(tz) = termini_zone {
            let any_n_true = (tz & CLUSTER_TERMINI_ZONE_ANY_N_TRUE) != 0;
            let any_n_false = (tz & CLUSTER_TERMINI_ZONE_ANY_N_FALSE) != 0;
            match (any_n_true, any_n_false) {
                (true, false) => return self.zone_contains_raw(&self.raw_intact, zone, curated_sp),
                (false, true) => {
                    return self.zone_contains_raw(&self.raw_uncleaved, zone, curated_sp);
                }
                _ => {}
            }
        }
        self.zone_contains_raw(&self.raw_intact, zone, curated_sp)
            || (self.raw_uncleaved != self.raw_intact
                && self.zone_contains_raw(&self.raw_uncleaved, zone, curated_sp))
    }

    /// Returns `true` iff member `seq_idx` in `soa` has identical quantized biophysical metrics
    /// for its stored `has_intact_n_term` bit (relaxing `topology_q` and `longest_idr` on
    /// curated Swiss-Prot SP vaults).
    #[inline]
    #[must_use]
    pub(crate) fn matches_soa_member(
        &self,
        soa: &SoaBiophysView<'_>,
        seq_idx: usize,
        curated_sp: bool,
    ) -> bool {
        if seq_idx >= soa.num_seqs() || soa.cys_pct_q(seq_idx) != self.cys_pct_q {
            return false;
        }
        let expected = if soa.has_intact_n_term(seq_idx) {
            &self.raw_intact
        } else {
            &self.raw_uncleaved
        };
        let actual = soa.raw_seq_biophys(seq_idx);
        if curated_sp {
            actual.pi_q == expected.pi_q
                && actual.gravy_q == expected.gravy_q
                && actual.charge_q == expected.charge_q
                && actual.entropy_q == expected.entropy_q
                && actual.ai_q == expected.ai_q
                && actual.cys == expected.cys
                && actual.pro == expected.pro
                && actual.trp_tyr == expected.trp_tyr
                && actual.aromatic_pct_q == expected.aromatic_pct_q
                && actual.fcr_q == expected.fcr_q
                && actual.a280_q == expected.a280_q
                && actual.max_hydro_19_q == expected.max_hydro_19_q
        } else {
            actual == *expected
        }
    }
}

/// Strategy for locating exact centroid matches in Pass 1 of `lookup_by_exact_residues`
/// (`INV-LOOKUP-EXACT-SYNCMER-BIOPHYS-1`).
pub(crate) enum CentroidExactScanPlan<'a> {
    /// At least one extracted query Open Syncmer bucket has an empty postings list in `SyncmerIndex`,
    /// proving that 0 centroids in the vault equal `residues`.
    NoMatch,
    /// Intersect up to 3 rarest Open Syncmer bucket postings streams shard-by-shard, gated by
    /// `(shard.min_centroid_len..=shard.max_centroid_len).contains(&target_len)`.
    SyncmerBuckets {
        shards: &'a [RawSyncmerShardMeta],
        primary: &'a [u16],
        secondary: Option<&'a [u16]>,
        tertiary: Option<&'a [u16]>,
    },
    /// Short query (`< 12 aa`, 0 syncmers extracted) or vault without `SyncmerIndex`: scan `0..num_clusters`.
    FullClusterScan,
}

impl<'a> CentroidExactScanPlan<'a> {
    #[must_use]
    pub(crate) fn build(syncmer_view: Option<SyncmerIndexView<'a>>, residues: &[Residue]) -> Self {
        let Some(sv) = syncmer_view else {
            return Self::FullClusterScan;
        };
        if sv.shards().is_empty() {
            return Self::FullClusterScan;
        }
        let mut buckets = Vec::with_capacity(residues.len());
        extract_open_syncmers_residues(residues, &mut buckets);
        if buckets.is_empty() {
            return Self::FullClusterScan;
        }
        let mut rarest: [Option<&'a [u16]>; 3] = [None, None, None];
        for b in buckets {
            let words = sv.bucket_words(b);
            if words.is_empty() {
                return Self::NoMatch;
            }
            if rarest.iter().any(|slot| {
                slot.is_some_and(|s| {
                    core::ptr::eq(s.as_ptr(), words.as_ptr()) && s.len() == words.len()
                })
            }) {
                continue;
            }
            if rarest[0].is_none_or(|s| words.len() < s.len()) {
                rarest[2] = rarest[1];
                rarest[1] = rarest[0];
                rarest[0] = Some(words);
            } else if rarest[1].is_none_or(|s| words.len() < s.len()) {
                rarest[2] = rarest[1];
                rarest[1] = Some(words);
            } else if rarest[2].is_none_or(|s| words.len() < s.len()) {
                rarest[2] = Some(words);
            }
        }
        match rarest[0] {
            Some(primary) => Self::SyncmerBuckets {
                shards: sv.shards(),
                primary,
                secondary: rarest[1],
                tertiary: rarest[2],
            },
            None => Self::FullClusterScan,
        }
    }
}

/// Advances a bucket's compact `1/2/3`-word postings stream (`INV-SYNCMER-COMPACT-RUN-HDR`)
/// to `target_shard`, returning `Some(local_ids)` if `target_shard` is present.
#[inline]
fn advance_postings_to_shard<'a>(words: &mut &'a [u16], target_shard: u16) -> Option<&'a [u16]> {
    while let Some((shard_id, count, payload_pos)) =
        pvault_storage::syncmer_index::decode_syncmer_run_header(words, 0)
    {
        let frame_end = payload_pos.saturating_add(count);
        if frame_end > words.len() {
            *words = &[];
            return None;
        }
        if shard_id < target_shard {
            *words = &words[frame_end..];
            continue;
        }
        if shard_id == target_shard {
            let local_ids = &words[payload_pos..frame_end];
            *words = &words[frame_end..];
            return Some(local_ids);
        }
        return None;
    }
    None
}

#[inline]
fn check_exact_centroid_candidate(
    view: &PinnedIndexView<'_>,
    cid: ClusterId,
    target_len: u16,
    aa_bytes: usize,
    packed_target: &[u8],
    candidate_seqs: Option<&RoaringBitmap>,
) -> Option<SeqId> {
    if view.cluster_centroid_len(cid) == Some(target_len)
        && let Some(off) = view.canonical_seq_offset(cid)
        && let Ok(off_usize) = usize::try_from(off)
        && view.centroid_arena().get(off_usize..off_usize + aa_bytes) == Some(packed_target)
        && let range = view.cluster_seq_id_range(cid)
        && !range.is_empty()
    {
        let sid = SeqId::new(range.start)?;
        candidate_seqs
            .is_none_or(|bm| bm.contains(sid.get()))
            .then_some(sid)
    } else {
        None
    }
}

struct ExactMemberScanSpec<'a> {
    sig: &'a ExactBiophysSignature,
    soa: Option<&'a SoaBiophysView<'a>>,
    curated_sp: bool,
    residues: &'a [Residue],
    target_len: u16,
    candidate_seqs: Option<&'a RoaringBitmap>,
    skip_centroid: bool,
}

fn check_exact_member_candidate<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &PinnedIndexView<'_>,
    cid: ClusterId,
    first_seq_id: u32,
    raw_id: u32,
    spec: &ExactMemberScanSpec<'_>,
) -> Option<SeqId> {
    if let Some(soa_view) = spec.soa
        && !spec
            .sig
            .matches_soa_member(soa_view, raw_id as usize, spec.curated_sp)
    {
        return None;
    }
    let sid = SeqId::new(raw_id)?;
    let entry = view.seq_entry_in_cluster(cid, first_seq_id, sid)?;
    if entry.seq_len != spec.target_len {
        return None;
    }
    (reader.decode_sequence(sid).ok().as_deref() == Some(spec.residues)).then_some(sid)
}

fn scan_cluster_for_exact_member<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &PinnedIndexView<'_>,
    cid: ClusterId,
    spec: &ExactMemberScanSpec<'_>,
) -> Option<SeqId> {
    let meta = view.cluster_meta(cid)?;
    let seq_range = meta.seq_id_range();
    if let Some(bm) = spec.candidate_seqs
        && bm.range_cardinality(seq_range.clone()) == 0
    {
        return None;
    }
    let termini_zone = spec
        .soa
        .and_then(|s| s.cluster_termini_zone(cid.get() as usize));
    if let Some(zone) = view.cluster_biophys_zone(cid)
        && !spec.sig.zone_contains(&zone, termini_zone, spec.curated_sp)
    {
        return None;
    }
    let start_id = if spec.skip_centroid {
        meta.first_seq_id.saturating_add(1)
    } else {
        seq_range.start
    };
    if let Some(bm) = spec.candidate_seqs {
        for raw_id in bm.range(start_id..seq_range.end) {
            if let Some(sid) =
                check_exact_member_candidate(reader, view, cid, meta.first_seq_id, raw_id, spec)
            {
                return Some(sid);
            }
        }
    } else {
        for raw_id in start_id..seq_range.end {
            if let Some(sid) =
                check_exact_member_candidate(reader, view, cid, meta.first_seq_id, raw_id, spec)
            {
                return Some(sid);
            }
        }
    }
    None
}

struct ExactCentroidCheckCtx<'a> {
    view: &'a PinnedIndexView<'a>,
    target_len: u16,
    aa_bytes: usize,
    packed_target: &'a [u8],
    candidate_seqs: Option<&'a RoaringBitmap>,
    max_hits: usize,
}

impl ExactCentroidCheckCtx<'_> {
    fn check_and_push(&self, c_idx: usize, matched_ids: &mut Vec<SeqId>) -> bool {
        let Some(cid) = u32::try_from(c_idx).ok().and_then(ClusterId::new) else {
            return matched_ids.len() >= self.max_hits;
        };
        if let Some(sid) = check_exact_centroid_candidate(
            self.view,
            cid,
            self.target_len,
            self.aa_bytes,
            self.packed_target,
            self.candidate_seqs,
        ) {
            matched_ids.push(sid);
        }
        matched_ids.len() >= self.max_hits
    }
}

fn collect_exact_centroid_from_syncmer_buckets(
    ctx: &ExactCentroidCheckCtx<'_>,
    shards: &[RawSyncmerShardMeta],
    mut primary: &[u16],
    mut secondary: Option<&[u16]>,
    mut tertiary: Option<&[u16]>,
    matched_ids: &mut Vec<SeqId>,
) {
    while let Some((shard_id, count, payload_pos)) =
        pvault_storage::syncmer_index::decode_syncmer_run_header(primary, 0)
        && matched_ids.len() < ctx.max_hits
    {
        let frame_end = payload_pos.saturating_add(count);
        if frame_end > primary.len() {
            break;
        }
        let pri_local_ids = &primary[payload_pos..frame_end];
        primary = &primary[frame_end..];

        let Some(&shard_meta) = shards.get(shard_id as usize) else {
            continue;
        };
        if ctx.target_len < shard_meta.min_centroid_len
            || ctx.target_len > shard_meta.max_centroid_len
        {
            continue;
        }
        let sec_local_ids = match secondary.as_mut() {
            Some(sec_words) => {
                let Some(ids) = advance_postings_to_shard(sec_words, shard_id) else {
                    continue;
                };
                Some(ids)
            }
            None => None,
        };
        let ter_local_ids = match tertiary.as_mut() {
            Some(ter_words) => {
                let Some(ids) = advance_postings_to_shard(ter_words, shard_id) else {
                    continue;
                };
                Some(ids)
            }
            None => None,
        };

        let shard_base = (shard_id as usize) * SYNCMER_SHARD_CLUSTERS;
        for &local_cid in pri_local_ids {
            if sec_local_ids.is_some_and(|s| s.binary_search(&local_cid).is_err())
                || ter_local_ids.is_some_and(|t| t.binary_search(&local_cid).is_err())
            {
                continue;
            }
            if ctx.check_and_push(shard_base + (local_cid as usize), matched_ids) {
                break;
            }
        }
    }
}

fn collect_exact_centroid_matches(
    view: &PinnedIndexView<'_>,
    residues: &[Residue],
    target_len: u16,
    max_hits: usize,
    candidate_seqs: Option<&RoaringBitmap>,
    matched_ids: &mut Vec<SeqId>,
) {
    use crate::reader::search::dp_refine::{NarrowedClusterScan, classify_cluster_scan_scope};

    let packed_target = pack_residues_5bit(residues);
    let ctx = ExactCentroidCheckCtx {
        view,
        target_len,
        aa_bytes: packed_5bit_byte_len(target_len as usize),
        packed_target: &packed_target,
        candidate_seqs,
        max_hits,
    };

    match CentroidExactScanPlan::build(view.syncmer_index(), residues) {
        CentroidExactScanPlan::NoMatch => {}
        CentroidExactScanPlan::SyncmerBuckets {
            shards,
            primary,
            secondary,
            tertiary,
        } => {
            collect_exact_centroid_from_syncmer_buckets(
                &ctx,
                shards,
                primary,
                secondary,
                tertiary,
                matched_ids,
            );
        }
        CentroidExactScanPlan::FullClusterScan => match classify_cluster_scan_scope(
            view,
            candidate_seqs,
            pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE,
        ) {
            NarrowedClusterScan::SmallVaultFullScan => {
                for c_idx in 0..view.num_clusters() {
                    if ctx.check_and_push(c_idx, matched_ids) {
                        break;
                    }
                }
            }
            NarrowedClusterScan::NarrowedSubset(cids) => {
                for c_idx in cids {
                    if ctx.check_and_push(c_idx, matched_ids) {
                        break;
                    }
                }
            }
            NarrowedClusterScan::UnboundedLargeVault => {}
        },
    }
}

fn lookup_by_exact_residues<S: VaultStorage>(
    reader: &VaultReader<S>,
    residues: &[Residue],
    limit: NonZeroU32,
) -> anyhow::Result<Vec<SequenceLookupRecord>> {
    let Ok(target_len) = u16::try_from(residues.len()) else {
        return Ok(Vec::new());
    };
    if target_len == 0 {
        return Ok(Vec::new());
    }
    let max_hits = limit.get() as usize;
    let view = reader.index_view();
    let mut matched_ids: Vec<SeqId> = Vec::new();

    // Fast Pass 1: check exact centroid matches via SyncmerIndexView bucket intersection
    // (or bounded FullClusterScan for short queries < 12 aa / unindexed vaults) in Section 3 CentroidArena (0 I/O).
    collect_exact_centroid_matches(
        &view,
        residues,
        target_len,
        max_hits,
        None,
        &mut matched_ids,
    );

    // Pass 2: check homologous clusters for member matches, pruning via 16-byte ExactBiophysSignature
    // (RawClusterBiophysZone + SoaBiophysView) before touching DeltaArena.
    if matched_ids.len() < max_hits {
        let curated_sp = reader.has_curated_signal_peptide();
        let sig = ExactBiophysSignature::from_residues(residues, target_len);
        let soa = view.soa_biophys();
        let cand_clusters = reader.search_homologous_clusters(residues, 50, None);
        for hit in cand_clusters {
            let termini_zone = soa
                .as_ref()
                .and_then(|s| s.cluster_termini_zone(hit.cluster_id.get() as usize));
            if let Some(zone) = view.cluster_biophys_zone(hit.cluster_id)
                && !sig.zone_contains(&zone, termini_zone, curated_sp)
            {
                continue;
            }
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            for raw_id in meta.seq_id_range() {
                let Some(sid) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some(entry) = view.seq_entry_in_cluster(hit.cluster_id, meta.first_seq_id, sid)
                else {
                    continue;
                };
                if entry.seq_len != target_len {
                    continue;
                }
                if let Some(soa_view) = soa
                    && !sig.matches_soa_member(&soa_view, raw_id as usize, curated_sp)
                {
                    continue;
                }
                if matched_ids.contains(&sid) {
                    continue;
                }
                if let Ok(decoded) = reader.decode_sequence(sid)
                    && decoded == residues
                {
                    matched_ids.push(sid);
                    if matched_ids.len() >= max_hits {
                        break;
                    }
                }
            }
            if matched_ids.len() >= max_hits {
                break;
            }
        }
    }

    let mut cluster_cache = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(matched_ids.len());
    for sid in matched_ids {
        let acc = reader
            .metadata()
            .get_accession(sid)
            .unwrap_or_else(|_| format!("seq_{}", sid.get()));
        out.push(decode_lookup_record(reader, sid, acc, &mut cluster_cache)?);
    }
    Ok(out)
}

fn decode_lookup_record<S: VaultStorage>(
    reader: &VaultReader<S>,
    seq_id: SeqId,
    accession: String,
    cluster_cache: &mut std::collections::HashMap<ClusterId, (CentroidProfile, bytes::Bytes)>,
) -> anyhow::Result<SequenceLookupRecord> {
    let view = reader.index_view();
    let cluster_id = view
        .cluster_id_for_seq(seq_id)
        .ok_or_else(|| anyhow::anyhow!("SeqId {} has no owning cluster", seq_id.get()))?;
    let meta = view
        .cluster_meta(cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
    let (entry, role) = view
        .resolve_cluster_member(cluster_id, &meta, seq_id)
        .ok_or_else(|| anyhow::anyhow!("SeqId {} out of cluster bounds", seq_id.get()))?;

    let (profile, block_bytes) = match cluster_cache.entry(cluster_id) {
        std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
        std::collections::hash_map::Entry::Vacant(vac) => {
            let profile = reader.unpack_centroid_profile(cluster_id)?;
            let initial_block = match role {
                ClusterMemberRole::Centroid => bytes::Bytes::new(),
                ClusterMemberRole::DeltaRecord { .. } => {
                    let extent = meta
                        .delta_extent()
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                    match reader.storage().fetch_extent(extent) {
                        Ok(b) => b,
                        Err(_) if reader.storage().external_page_pack_bytes().is_none() => {
                            bytes::Bytes::new()
                        }
                        Err(e) => return Err(e),
                    }
                }
            };
            vac.insert((profile, initial_block))
        }
    };

    let (residues, aligned_span) = match role {
        ClusterMemberRole::Centroid => (
            profile.residues.clone(),
            (entry.seq_len > 0).then_some(AlignedCoreSpan::full_length(entry.seq_len)),
        ),
        ClusterMemberRole::DeltaRecord { .. } => {
            if block_bytes.is_empty() {
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                match reader.storage().fetch_extent(extent) {
                    Ok(b) => *block_bytes = b,
                    Err(_) if reader.storage().external_page_pack_bytes().is_none() => {}
                    Err(e) => return Err(e),
                }
            }
            if block_bytes.is_empty() {
                (Vec::new(), None)
            } else {
                let rec = role
                    .slice_from_block(block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: reader.decode_luts(),
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut seq = Vec::with_capacity(entry.seq_len as usize);
                let span = decode_record_to_sequence_and_span_with_lut_into(
                    &ctx,
                    rec,
                    entry.seq_len,
                    &mut seq,
                )?;
                (seq, Some(span))
            }
        }
    };

    let description = reader
        .metadata()
        .get_description(seq_id)
        .unwrap_or_default();
    let tax_id = reader.metadata().seq_tax_id(seq_id);
    let (family_id, family_name) = match reader.explicit_family_for_cluster(cluster_id) {
        Some((fid, fname)) => (Some(fid), Some(fname.into_owned())),
        None => (None, None),
    };

    let canonical_span = resolve_seq_canonical_span1(reader, seq_id, &accession);
    Ok(SequenceLookupRecord {
        seq_id,
        cluster_id,
        member_role: role,
        accession,
        description,
        tax_id,
        family_id,
        family_name,
        pct_id_to_centroid: Percentage::new(entry.pct_id_to_centroid).unwrap_or(Percentage::FULL),
        cov_to_centroid: Percentage::new(entry.cov_to_centroid).unwrap_or(Percentage::FULL),
        seq_len: entry.seq_len,
        aligned_span,
        canonical_span,
        residues,
    })
}

#[inline]
pub(crate) fn resolve_seq_canonical_span1<S: VaultStorage>(
    reader: &VaultReader<S>,
    seq_id: SeqId,
    accession: &str,
) -> Option<CanonicalSpan1> {
    reader
        .domain_sidecar()
        .and_then(|d| d.domain_span1_for_seq(seq_id))
        .or_else(|| parse_accession_residue_span(accession).map(CanonicalSpan1::from))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PdomResolvedLocus {
    pub seq_id: SeqId,
    pub canon_span_1based: Option<CanonicalSpan1>,
    pub family_id: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PdomSeedLookupMode {
    AllowPipeScan,
    FastPrefixOnly,
}

/// Resolves all active `.pdom` `PVDOM23` CSR loci sharing the protein containing `seed_seq_id`,
/// returning `None` when the vault has no protein CSR or `seed_seq_id` is unmapped.
#[must_use]
pub fn collect_pdom_csr_loci_for_seq_id<S: VaultStorage>(
    reader: &VaultReader<S>,
    seed_seq_id: SeqId,
    universe_mask: Option<&RoaringBitmap>,
) -> Option<Vec<PdomResolvedLocus>> {
    let dom = reader.domain_sidecar()?;
    if !dom.has_protein_csr() {
        return None;
    }
    let pid = dom.protein_id_for_seq(seed_seq_id)?;
    let locus_range = dom.protein_locus_range(pid);
    let all_loci = dom.loci();
    let mut out = Vec::with_capacity(locus_range.len());
    for locus_idx in locus_range {
        let Some(locus) = all_loci.get(locus_idx) else {
            continue;
        };
        let Some((seq_id, canon_span_1based)) =
            dom.resolve_active_locus_for_mask(locus_idx, locus, universe_mask)
        else {
            continue;
        };
        out.push(PdomResolvedLocus {
            seq_id,
            canon_span_1based,
            family_id: locus.family_id,
        });
    }
    Some(out)
}

/// Resolves all active `.pdom` `PVDOM23` CSR loci for a `UniProt` accession/stem probe (with optional
/// alternate bridged stems), returning `None` when no `.pdom` protein CSR seed resolves.
#[must_use]
pub fn collect_pdom_csr_loci_for_stem<S: VaultStorage>(
    reader: &VaultReader<S>,
    raw_probe: &str,
    alt_stems: &[String],
    universe_mask: Option<&RoaringBitmap>,
    mode: PdomSeedLookupMode,
) -> Option<Vec<PdomResolvedLocus>> {
    let dom = reader.domain_sidecar()?;
    if !dom.has_protein_csr() {
        return None;
    }
    let stem = extract_uniprot_protein_stem(raw_probe);
    if stem.is_empty() {
        return None;
    }
    let allow_pipe_scan = matches!(mode, PdomSeedLookupMode::AllowPipeScan);
    let seed_sid = resolve_unmasked_protein_seed_seq_id_inner(reader, stem, allow_pipe_scan)
        .or_else(|| {
            alt_stems.iter().find_map(|alt| {
                resolve_unmasked_protein_seed_seq_id_inner(reader, alt, allow_pipe_scan)
            })
        })?;
    collect_pdom_csr_loci_for_seq_id(reader, seed_sid, universe_mask)
}

/// Resolves an unmasked seed `SeqId` for `base_stem` in $O(\log N)$ time without triggering
/// full-vault `scan_accession_contains` bucket scans on multi-million-sequence vaults.
#[must_use]
pub fn resolve_unmasked_protein_seed_seq_id_fast<S: VaultStorage>(
    reader: &VaultReader<S>,
    base_stem: &str,
) -> Option<SeqId> {
    resolve_unmasked_protein_seed_seq_id_inner(reader, base_stem, false)
}

fn resolve_unmasked_protein_seed_seq_id_inner<S: VaultStorage>(
    reader: &VaultReader<S>,
    base_stem: &str,
    allow_unbounded_pipe_scan: bool,
) -> Option<SeqId> {
    let meta = reader.metadata();
    let probe_stem = |probe: &str| -> Option<SeqId> {
        if probe.is_empty() {
            return None;
        }
        meta.lookup_accession(probe).or_else(|| {
            let hits = if allow_unbounded_pipe_scan {
                meta.lookup_accession_stem(probe, NonZeroU32::MIN)
            } else {
                meta.lookup_accession_stem_fast(probe, NonZeroU32::MIN)
            };
            hits.into_iter().next().map(|(sid, _)| sid)
        })
    };

    if let Some(sid) = probe_stem(base_stem) {
        return Some(sid);
    }
    if let Some(ref_table) = global_uniprot_reference()
        && let Some(rec) = ref_table.lookup_member(base_stem, "")
    {
        let primary = rec.primary_acc.as_str();
        let entry = rec.entry_name.as_str();
        if primary != base_stem
            && let Some(sid) = probe_stem(primary)
        {
            return Some(sid);
        }
        if entry != base_stem
            && entry != primary
            && let Some(sid) = probe_stem(entry)
        {
            return Some(sid);
        }
        if let Some((_, sp)) = entry.rsplit_once('_') {
            let acc_sp = format!("{primary}_{sp}");
            if acc_sp != base_stem
                && acc_sp != entry
                && let Some(sid) = probe_stem(&acc_sp)
            {
                return Some(sid);
            }
        }
    }
    None
}

/// Constructs a single-brick [`ProteinDomainArchitecture`] for a known `seq_id` on a non-`.pdom`
/// full-length vault in $O(1)$ time without re-probing `acc_bucket_arena` (`INV-SEQ-DOMAINS-O1-FULLLEN-4`).
#[must_use]
pub fn build_single_seq_domain_architecture<S: VaultStorage>(
    reader: &VaultReader<S>,
    seq_id: SeqId,
    accession: &str,
) -> Option<ProteinDomainArchitecture> {
    let base_stem = extract_uniprot_protein_stem(accession).to_owned();
    if base_stem.is_empty() {
        return None;
    }
    let view = reader.index_view();
    let cluster_id = view.cluster_id_for_seq(seq_id)?;
    let entry = reader.seq_entry(seq_id)?;
    let tax_id = reader.metadata().seq_tax_id(seq_id);
    let organism = tax_id.map(|tid| reader.metadata().taxon_display_label(tid));
    let canonical_span = parse_accession_residue_span(accession)
        .map(CanonicalSpan1::from)
        .or_else(|| {
            (entry.seq_len > 0)
                .then(|| CanonicalSpan1::from_raw_1based(1, entry.seq_len))
                .flatten()
        });
    let (family_id, family_name) = resolve_brick_family(reader, None, seq_id, cluster_id, None);
    Some(ProteinDomainArchitecture {
        uniprot_stem: base_stem,
        organism,
        tax_id,
        bricks: vec![DomainBrick {
            vault: None,
            seq_id,
            cluster_id,
            family_id,
            family_name,
            accession: accession.to_owned(),
            canonical_span,
            seq_len: entry.seq_len,
        }],
    })
}

fn resolve_brick_family<S: VaultStorage>(
    reader: &VaultReader<S>,
    dom: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    seq_id: SeqId,
    cluster_id: ClusterId,
    locus_fam_id: Option<FamilyId>,
) -> (FamilyId, String) {
    if let Some(fid) = locus_fam_id.or_else(|| dom.and_then(|d| d.family_id_for_seq(seq_id)))
        && let Some(fname) = reader.metadata().family_name(fid)
    {
        return (fid, fname.to_string());
    }
    match reader.explicit_family_for_cluster(cluster_id) {
        Some((fid, fname)) => (fid, fname.into_owned()),
        None => (
            FamilyId::new(cluster_id.get()).unwrap_or(FamilyId::MIN),
            format!("Cluster {}", cluster_id.get()),
        ),
    }
}

fn build_csr_domain_architecture<S: VaultStorage>(
    reader: &VaultReader<S>,
    dom: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    base_stem: String,
    loci: &[PdomResolvedLocus],
) -> ProteinDomainArchitecture {
    let view = reader.index_view();
    let mut bricks = Vec::with_capacity(loci.len());
    let mut first_tax: Option<TaxId> = None;

    for &locus in loci {
        let seq_id = locus.seq_id;
        let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
            continue;
        };
        let Some(entry) = reader.seq_entry(seq_id) else {
            continue;
        };
        if first_tax.is_none() {
            first_tax = reader.metadata().seq_tax_id(seq_id);
        }
        let accession = reader
            .metadata()
            .get_accession(seq_id)
            .unwrap_or_else(|_| format!("seq_{}", seq_id.get()));
        let canonical_span = locus
            .canon_span_1based
            .or_else(|| parse_accession_residue_span(&accession).map(CanonicalSpan1::from));
        let (family_id, family_name) = resolve_brick_family(
            reader,
            dom,
            seq_id,
            cluster_id,
            FamilyId::new(locus.family_id),
        );
        bricks.push(DomainBrick {
            vault: None,
            seq_id,
            cluster_id,
            family_id,
            family_name,
            accession,
            canonical_span,
            seq_len: entry.seq_len,
        });
    }

    sort_domain_bricks_n_to_c(&mut bricks);
    let organism = first_tax.map(|tid| reader.metadata().taxon_display_label(tid));
    ProteinDomainArchitecture {
        uniprot_stem: base_stem,
        organism,
        tax_id: first_tax,
        bricks,
    }
}

fn build_fallback_stem_domain_architecture<S: VaultStorage>(
    reader: &VaultReader<S>,
    dom: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    base_stem: String,
    universe_mask: Option<&RoaringBitmap>,
) -> ProteinDomainArchitecture {
    let hits = reader
        .metadata()
        .lookup_accession_stem(&base_stem, NonZeroU32::MAX);
    let view = reader.index_view();
    let mut bricks = Vec::with_capacity(hits.len());
    let mut first_tax: Option<TaxId> = None;

    for (seq_id, accession) in hits {
        if universe_mask.is_some_and(|m| !m.contains(seq_id.get())) {
            continue;
        }
        let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
            continue;
        };
        let Some(entry) = reader.seq_entry(seq_id) else {
            continue;
        };
        if first_tax.is_none() {
            first_tax = reader.metadata().seq_tax_id(seq_id);
        }
        let has_pdom_row = dom.is_some();
        let canonical_span = dom
            .and_then(|d| d.domain_span1_for_seq(seq_id))
            .or_else(|| parse_accession_residue_span(&accession).map(CanonicalSpan1::from))
            .or_else(|| {
                (!has_pdom_row && entry.seq_len > 0)
                    .then(|| CanonicalSpan1::from_raw_1based(1, entry.seq_len))
                    .flatten()
            });
        let (family_id, family_name) = resolve_brick_family(reader, dom, seq_id, cluster_id, None);
        bricks.push(DomainBrick {
            vault: None,
            seq_id,
            cluster_id,
            family_id,
            family_name,
            accession,
            canonical_span,
            seq_len: entry.seq_len,
        });
    }

    sort_domain_bricks_n_to_c(&mut bricks);
    let organism = first_tax.map(|tid| reader.metadata().taxon_display_label(tid));
    ProteinDomainArchitecture {
        uniprot_stem: base_stem,
        organism,
        tax_id: first_tax,
        bricks,
    }
}

fn sort_domain_bricks_n_to_c(bricks: &mut [DomainBrick]) {
    bricks.sort_unstable_by_key(|b| {
        let is_unranged = b.canonical_span.is_none();
        let (s, e) = b
            .canonical_span
            .map_or((0, b.seq_len), |sp| (sp.start().get(), sp.end().get()));
        (is_unranged, s, e, b.family_id.get(), b.seq_id.get())
    });
}

pub use pvault_core::delta::project_delta_columns;

#[inline]
#[must_use]
pub fn evaluate_column_constraint(
    rule: ColumnConstraint,
    col_residues: &[Option<Residue>],
    col_ins_len: &[u16],
) -> bool {
    match rule {
        ColumnConstraint::ResidueIn { col, allowed_mask } => col_residues
            .get(col.as_usize())
            .copied()
            .flatten()
            .is_some_and(|r| (allowed_mask & (1u32 << r.as_u8())) != 0),
        ColumnConstraint::ResidueNotIn {
            col,
            forbidden_mask,
        } => col_residues
            .get(col.as_usize())
            .copied()
            .flatten()
            .is_some_and(|r| (forbidden_mask & (1u32 << r.as_u8())) == 0),
        ColumnConstraint::HasInsertionAt { col, min_len } => col_ins_len
            .get(col.as_usize())
            .copied()
            .is_some_and(|len| len >= min_len.get()),
        ColumnConstraint::HasDeletionAt { col } => col_residues
            .get(col.as_usize())
            .copied()
            .is_some_and(|opt| opt.is_none()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_codec::delta_codec::DeltaOpVisitor;
    use std::num::NonZeroU16;

    #[test]
    fn column_constraint_visitor_streams_early_exit_and_sparse_state() {
        let centroid = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
        ];
        let rules = [
            ColumnConstraint::ResidueIn {
                col: CentroidCol0::new(1).expect("valid col"),
                allowed_mask: 1u32 << Residue::C.as_u8(),
            },
            ColumnConstraint::HasInsertionAt {
                col: CentroidCol0::new(3).expect("valid col"),
                min_len: NonZeroU16::new(2).expect("nonzero"),
            },
        ];
        let CompiledColumnConstraints::Active(active) =
            CompiledColumnConstraints::compile(&rules, centroid.len())
        else {
            panic!("expected ActiveColumnConstraints");
        };
        assert_eq!(active.constrained_cols, vec![1]);
        assert_eq!(active.insertion_cols, vec![3]);
        assert_eq!(active.rules.len(), 2);
        assert_eq!(active.rules[0].finalized_after_col(), 1); // ResidueIn at col 1 finalized after col 1
        assert_eq!(active.rules[1].finalized_after_col(), 4); // HasInsertionAt at col 3 finalized after col 4

        let mut col_residues = vec![None; centroid.len()];
        let mut col_ins_len = vec![0u16; centroid.len()];

        // Case 1: deletion at col 1 triggers Break as soon as c_pos advances past 1 (c_pos == 2).
        {
            let mut vis = ColumnConstraintVisitor {
                c_len: centroid.len(),
                compiled: &active,
                next_rule_idx: 0,
                has_aligned_col: false,
                failed: false,
                col_residues: &mut col_residues,
                col_ins_len: &mut col_ins_len,
            };
            assert_eq!(
                vis.on_header(0, 2, centroid.len()).expect("header"),
                ControlFlow::Continue(())
            );
            vis.on_match(0, 1, &centroid).expect("match"); // col 0 matches A
            assert_eq!(vis.should_continue(1), ControlFlow::Continue(()));
            vis.on_del(1, 1, centroid.len()).expect("del"); // col 1 deleted -> fails ResidueIn(col=1, C)
            assert_eq!(vis.should_continue(2), ControlFlow::Break(()));
            assert!(vis.failed);
        }

        // Case 2: col 1 matches C and col 3 gets insertion of len 2 -> early exit Break once all rules pass!
        {
            let mut vis = ColumnConstraintVisitor {
                c_len: centroid.len(),
                compiled: &active,
                next_rule_idx: 0,
                has_aligned_col: false,
                failed: false,
                col_residues: &mut col_residues,
                col_ins_len: &mut col_ins_len,
            };
            assert_eq!(
                vis.on_header(0, 3, centroid.len()).expect("header"),
                ControlFlow::Continue(())
            );
            vis.on_match(0, 4, &centroid).expect("match"); // cols 0..4 match centroid (col 1 == C)
            assert_eq!(vis.should_continue(4), ControlFlow::Continue(()));
            // Insertion at c_pos == 4 attaches to target_col = 4 - 1 = 3:
            vis.on_ins_start(4, 2).expect("ins");
            vis.on_match(4, 1, &centroid).expect("match");
            // At c_pos == 5 (> 4), both rules are finalized and satisfied -> Break early with !vis.failed!
            assert_eq!(vis.should_continue(5), ControlFlow::Break(()));
            assert!(!vis.failed);
            assert_eq!(vis.next_rule_idx, 2);
        }
    }

    fn sample_i0_and_overhang_deltas() -> [pvault_core::types::SequenceDelta; 4] {
        use pvault_core::types::{DeltaOp, SequenceDelta};
        [
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Insert {
                        residues: vec![Residue::G, Residue::S],
                    },
                    DeltaOp::Match {
                        len: NonZeroU16::new(6).expect("nz"),
                    },
                ],
            },
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Match {
                        len: NonZeroU16::MIN,
                    },
                    DeltaOp::Insert {
                        residues: vec![Residue::G, Residue::S],
                    },
                    DeltaOp::Match {
                        len: NonZeroU16::new(5).expect("nz"),
                    },
                ],
            },
            SequenceDelta {
                start_pos: 2,
                ops: vec![
                    DeltaOp::Insert {
                        residues: vec![Residue::A, Residue::A, Residue::A],
                    },
                    DeltaOp::Match {
                        len: NonZeroU16::new(4).expect("nz"),
                    },
                ],
            },
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Insert {
                        residues: vec![Residue::G],
                    },
                    DeltaOp::Substitute {
                        ranks: vec![SubRank::R0],
                    },
                    DeltaOp::Insert {
                        residues: vec![Residue::P, Residue::P],
                    },
                    DeltaOp::Match {
                        len: NonZeroU16::new(5).expect("nz"),
                    },
                ],
            },
        ]
    }

    #[test]
    fn column_constraint_visitor_matches_project_delta_columns_on_i0_and_overhangs() {
        use pvault_codec::delta_codec::encode_delta_record;
        use pvault_codec::tables::FrozenStaticCdfTables;
        use pvault_core::types::EntropyBin;

        let centroid = [
            Residue::M,
            Residue::K,
            Residue::W,
            Residue::V,
            Residue::T,
            Residue::F,
        ];
        let ent = [EntropyBin::Conserved; 6];
        let tables = FrozenStaticCdfTables::default_biological();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let cases = sample_i0_and_overhang_deltas();

        let candidate_rules = [
            ColumnConstraint::HasInsertionAt {
                col: CentroidCol0::new(0).expect("col 0"),
                min_len: NonZeroU16::MIN,
            },
            ColumnConstraint::HasInsertionAt {
                col: CentroidCol0::new(0).expect("col 0"),
                min_len: NonZeroU16::new(2).expect("nz 2"),
            },
            ColumnConstraint::HasInsertionAt {
                col: CentroidCol0::new(1).expect("col 1"),
                min_len: NonZeroU16::MIN,
            },
            ColumnConstraint::HasDeletionAt {
                col: CentroidCol0::new(1).expect("col 1"),
            },
        ];

        for (case_idx, delta) in cases.iter().enumerate() {
            let rec = encode_delta_record(&tables, &centroid, &ent, 90, delta);
            let mut ast_res = vec![None; centroid.len()];
            let mut ast_ins = vec![0u16; centroid.len()];
            let _n_term = project_delta_columns(&centroid, delta, &mut ast_res, &mut ast_ins);

            for &rule in &candidate_rules {
                let expected = evaluate_column_constraint(rule, &ast_res, &ast_ins);
                let CompiledColumnConstraints::Active(active) =
                    CompiledColumnConstraints::compile(&[rule], centroid.len())
                else {
                    panic!("expected active compiled rule");
                };
                let start_pos = usize::from(u16::from_le_bytes([rec[0], rec[1]]));
                let op_count = usize::from(u16::from_le_bytes([rec[2], rec[3]]));
                let actual = if active.rejects_header(start_pos, op_count) {
                    false
                } else {
                    let ctx = DeltaDecodeContext {
                        tables: &tables,
                        luts,
                        centroid: &centroid,
                        col_entropy_bins: &ent,
                        pct_id_to_centroid: 90,
                    };
                    let mut vis_res = vec![None; centroid.len()];
                    let mut vis_ins = vec![0u16; centroid.len()];
                    let mut vis = ColumnConstraintVisitor {
                        c_len: centroid.len(),
                        compiled: &active,
                        next_rule_idx: 0,
                        has_aligned_col: false,
                        failed: false,
                        col_residues: &mut vis_res,
                        col_ins_len: &mut vis_ins,
                    };
                    let frame = MemberFrameView::parse_unbounded(&rec).expect("member frame");
                    drive_rans_delta_visitor(&ctx, frame.core_delta, &mut vis)
                        .expect("rans decode");
                    !vis.failed
                        && active.rules[vis.next_rule_idx..]
                            .iter()
                            .all(|&r| evaluate_column_constraint(r, &vis_res, &vis_ins))
                };
                assert_eq!(
                    actual, expected,
                    "case {case_idx} mismatch on rule {rule:?}"
                );
            }
        }
    }

    #[test]
    fn column_constraint_parse_supports_equals_and_negated_sdp_syntax() {
        let parsed = ColumnConstraint::parse_rule_list(
            "42C, 42=C, 8=[KR], !12P, !12=P, 12=!P, 12!=P, 12!P, 42=-, 42=+2",
        )
        .expect("all documented SDP forms must parse");
        assert_eq!(parsed.len(), 10);
        assert_eq!(parsed[0], parsed[1]);
        assert_eq!(
            parsed[2],
            ColumnConstraint::ResidueIn {
                col: CentroidCol0::new(7).expect("valid col"),
                allowed_mask: (1u32 << Residue::K.as_u8()) | (1u32 << Residue::R.as_u8()),
            }
        );
        for neg_rule in &parsed[3..8] {
            assert_eq!(
                *neg_rule,
                ColumnConstraint::ResidueNotIn {
                    col: CentroidCol0::new(11).expect("valid col"),
                    forbidden_mask: 1u32 << Residue::P.as_u8(),
                }
            );
        }
        assert_eq!(
            parsed[8],
            ColumnConstraint::HasDeletionAt {
                col: CentroidCol0::new(41).expect("valid col")
            }
        );
        assert_eq!(
            parsed[9],
            ColumnConstraint::HasInsertionAt {
                col: CentroidCol0::new(41).expect("valid col"),
                min_len: NonZeroU16::new(2).expect("nonzero"),
            }
        );

        assert!(
            ColumnConstraint::parse_rule_list("!12=!P").is_err(),
            "double negation must be rejected"
        );
        assert!(
            ColumnConstraint::parse_rule_list("12!=-").is_err(),
            "negated gap must be rejected"
        );
        assert!(
            ColumnConstraint::parse_rule_list("12!=+2").is_err(),
            "negated insertion must be rejected"
        );
        assert!(
            ColumnConstraint::parse_rule_list("0=C").is_err(),
            "0-based SDP column must be rejected"
        );
    }

    #[test]
    fn exact_centroid_compact_syncmer_header_and_stage1b_member_and_candidate_filter()
    -> anyhow::Result<()> {
        use pvault_core::types::TopologyMode;
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        // Cluster 0 (Range A multi-member): centroid + divergent non-centroid member (same length, >=60% id)
        // Cluster 1 (Range B singleton): 1-member cluster with compact 1-word syncmer run header (count=1 <= 15)
        // Cluster 2 (Range B singleton): duplicate sequence to Cluster 1 for inline candidate_seqs filter check
        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamA\n",
            "#=GF AC PF90101.1\n",
            "CENT_A MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ\n",
            "MEMB_A MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTAANLSGAEKAVQVKVKALPDAQFEVVHSLAKWKKQ\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamB\n",
            "#=GF AC PF90102.1\n",
            "SING_B1 MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamC\n",
            "#=GF AC PF90103.1\n",
            "SING_B2 MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL\n",
            "//\n",
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("wave_d1_exact_compact.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };

        // 1. Stage 1a exact centroid on Range A multi-member cluster (compact run header count=1)
        let cent_a = parse(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ",
        );
        let (cid_a, sid_a) = reader
            .find_exact_centroid_seq_id(&cent_a, None)
            .expect("Range A centroid must match via compact syncmer run header");
        assert_eq!(reader.metadata().get_accession(sid_a)?, "CENT_A");

        // 2. Stage 1a exact centroid on Range B singleton cluster (compact run header count=2)
        let sing_b = parse(
            "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL",
        );
        let (_, sid_b1) = reader
            .find_exact_centroid_seq_id(&sing_b, None)
            .expect("Range B singleton must match via compact syncmer run header");
        assert_eq!(reader.metadata().get_accession(sid_b1)?, "SING_B1");

        // 3. Inline candidate_seqs filtering must return SING_B2 when SING_B1 is excluded!
        let sid_b2_expected = reader
            .metadata()
            .lookup_accession("SING_B2")
            .expect("SING_B2 seq_id");
        let mut only_b2 = RoaringBitmap::new();
        only_b2.insert(sid_b2_expected.get());
        let (_, sid_b2) = reader
            .find_exact_centroid_seq_id(&sing_b, Some(&only_b2))
            .expect("inline candidate_seqs must find duplicate SING_B2");
        assert_eq!(sid_b2, sid_b2_expected);

        // 4. Stage 1b compact-vault zone-pruned member probe resolves non-centroid MEMB_A
        let memb_a = parse(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTAANLSGAEKAVQVKVKALPDAQFEVVHSLAKWKKQ",
        );
        assert!(reader.find_exact_centroid_seq_id(&memb_a, None).is_none());
        let (cid_m, sid_m) = reader
            .find_exact_member_in_compact_vault(&memb_a, None)
            .expect("Stage 1b compact vault scan must resolve non-centroid member");
        assert_eq!(cid_m, cid_a);
        assert_eq!(reader.metadata().get_accession(sid_m)?, "MEMB_A");

        // 5. Stage 2 cluster-local member probe resolves MEMB_A given candidate cluster list
        let (cid_m2, sid_m2) = reader
            .find_exact_member_in_clusters(&[cid_a], &memb_a, None)
            .expect("Stage 2 cluster scan must resolve MEMB_A");
        assert_eq!((cid_m2, sid_m2), (cid_a, sid_m));

        // 6. INV-SEARCH-BOUNDED-SCAN-1 gate: when gate < num_clusters and candidate_seqs is None,
        // classify_cluster_scan_scope returns UnboundedLargeVault.
        let view = reader.index_view();
        assert!(matches!(
            crate::reader::search::dp_refine::classify_cluster_scan_scope(&view, None, 1),
            crate::reader::search::dp_refine::NarrowedClusterScan::UnboundedLargeVault
        ));
        Ok(())
    }
}
