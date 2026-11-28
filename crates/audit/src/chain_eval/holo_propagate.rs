//! Zero-Reingest 3D-Spatially-Clustered Holo Cofactor Validation & `pdb100` Propagation Guards
//! (`pvault_audit::chain_eval::holo_propagate`).
//!
//! Enforces `INV-5`:
//! - Partitions `.p3d` Section 4 `PV3DCOF1` flat `cofactor_contact_positions` into 3D spatially
//!   coherent contact clusters ($d_{C_\beta} \le 10.5\text{ \AA}$) so distant co-bound ligands
//!   cannot rescue crystal-packing surface metals or bypass pocket conservation checks.
//! - Applies the runtime metal crystal-artifact proxy across monoatomic transition metals,
//!   polynuclear Fe-S clusters, and catalytic/alkaline-earth cations (`MG`/`MN`/`MN3`/`CA`).
//! - Applies the query-side pseudoenzyme transfer guard via certified `FrameProjection` before
//!   propagating holo ligands from `>= 85%`-identity experimental PDB templates onto apo primary
//!   models (such as AFDB), keeping `cofactor_pocket_mask` strictly separate from
//!   `quaternary_interface_mask`.

use super::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    is_unmodeled_or_low_complexity_p3d_template,
};
use crate::projection::AtomConstructProjection;
use pvault_core::types::{
    CofactorClass, CofactorCode, P3dChainId, RawRefSeqSegment, Residue, SeqId, StructureSource,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;

/// Minimum experimental PDB sequence identity (`%`) required to propagate holo `PV3DCOF1`
/// ligands onto an apo primary structure (`INV-5`).
pub(crate) const HOLO_PROPAGATION_MIN_PCT_ID: u8 = 85;

/// Maximum number of `>= 85%`-id experimental PDB hits scanned per chain when searching for a
/// biological holo structure (`>= HOLO_CONSENSUS_MIN_EXP_ENTRIES`, `INV-P1-1-HOLO-PRECISION`).
pub(crate) const MAX_HOLO_PROPAGATION_SCAN_HITS: usize = 12;

/// Minimum number of distinct domain-covering experimental PDB entries required before activating
/// the cross-PDB experimental holo consensus gate (`INV-W2B-HOLO-CONSENSUS-1`).
pub(crate) const HOLO_CONSENSUS_MIN_EXP_ENTRIES: usize = 10;

/// Minimum cross-PDB experimental entry occupancy (`%`, lossless integer threshold) required to
/// retain consensus-gated reversible substrates and porphyrin hemes once
/// `total_distinct_exp_entries >= HOLO_CONSENSUS_MIN_EXP_ENTRIES` (`INV-W2B-HOLO-CONSENSUS-1`).
pub(crate) const HOLO_CONSENSUS_MIN_OCCUPANCY_PCT: usize = 10;

/// Validated 3D biological cofactor entry pairing the canonical PDB ligand code with its optional
/// expressed/construct-frame 1-based coordinating pocket span (`P1-5`) and optional internal
/// Bayesian posterior carrier (`RM-128` Phase 2B).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct VerifiedHoloCofactor {
    pub(crate) code: CofactorCode,
    pub(crate) binding_span: Option<pvault_core::types::ConstructSpan1>,
    pub(crate) bayesian_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
}

/// Deterministic merge precedence for two optional [`pvault_core::biophysics::CofactorBayesianPosterior`]
/// records: prefers `Some` with higher `p_cofactor`, tie-breaking by richer `evidence_terms.len()`.
#[inline]
#[must_use]
pub(crate) fn merge_cofactor_bayesian_posterior(
    a: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    b: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
) -> Option<pvault_core::biophysics::CofactorBayesianPosterior> {
    match (a, b) {
        (Some(pa), Some(pb)) => {
            let b_better = pb.p_cofactor.total_cmp(&pa.p_cofactor).is_gt()
                || (pb.p_cofactor.total_cmp(&pa.p_cofactor).is_eq()
                    && pb.evidence_terms.len() > pa.evidence_terms.len());
            Some(if b_better { pb } else { pa })
        }
        (Some(p), None) | (None, Some(p)) => Some(p),
        (None, None) => None,
    }
}

/// Deterministic `Option<ConstructSpan1>` tie-break key placing `Some(span)` (ordered by
/// ascending `(start_1based, end_1based)`) strictly ahead of `None`.
#[inline]
const fn span_tiebreak_key(span: Option<pvault_core::types::ConstructSpan1>) -> (u8, u16, u16) {
    match span {
        Some(sp) => (0, sp.start_1based(), sp.end_1based()),
        None => (1, u16::MAX, u16::MAX),
    }
}

/// Returns `true` iff `cand` has a strictly stronger Bayesian posterior than `cur`
/// (higher `p_cofactor`, then richer `evidence_terms.len()`).
#[inline]
fn is_posterior_strictly_better(
    cand: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    cur: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
) -> bool {
    match (cand, cur) {
        (Some(pb), Some(pa)) => {
            pb.p_cofactor.total_cmp(&pa.p_cofactor).is_gt()
                || (pb.p_cofactor.total_cmp(&pa.p_cofactor).is_eq()
                    && pb.evidence_terms.len() > pa.evidence_terms.len())
        }
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// Inserts or merges `entry` into `dst` by per-chain `code` identity, retaining the highest-confidence
/// representative (`bayesian_posterior`, breaking ties deterministically by lowest `binding_span`).
pub(crate) fn upsert_verified_holo_cofactor_span(
    dst: &mut Vec<VerifiedHoloCofactor>,
    entry: VerifiedHoloCofactor,
) {
    if let Some(existing) = dst.iter_mut().find(|e| e.code == entry.code) {
        let merged_post = merge_cofactor_bayesian_posterior(
            existing.bayesian_posterior,
            entry.bayesian_posterior,
        );
        let entry_preferred =
            is_posterior_strictly_better(entry.bayesian_posterior, existing.bayesian_posterior)
                || (existing.bayesian_posterior == entry.bayesian_posterior
                    && span_tiebreak_key(entry.binding_span)
                        < span_tiebreak_key(existing.binding_span));
        if entry_preferred {
            existing.binding_span = entry.binding_span;
        }
        existing.bayesian_posterior = merged_post;
    } else {
        dst.push(entry);
    }
}

/// Canonically sorts `spans` by `(code, binding_span)` and deduplicates identical `code` entries
/// per chain, retaining the single highest-confidence representative (`bayesian_posterior`, breaking
/// ties deterministically by lowest `binding_span`).
pub(crate) fn sort_and_dedup_verified_holo_cofactors(spans: &mut Vec<VerifiedHoloCofactor>) {
    spans.sort_unstable_by_key(|e| (e.code, span_tiebreak_key(e.binding_span)));
    let mut write = 0usize;
    for read in 0..spans.len() {
        let cur = spans[read];
        if write > 0 && spans[write - 1].code == cur.code {
            let prev = &mut spans[write - 1];
            let cur_preferred =
                is_posterior_strictly_better(cur.bayesian_posterior, prev.bayesian_posterior)
                    || (prev.bayesian_posterior == cur.bayesian_posterior
                        && span_tiebreak_key(cur.binding_span)
                            < span_tiebreak_key(prev.binding_span));
            if cur_preferred {
                prev.binding_span = cur.binding_span;
            }
            prev.bayesian_posterior =
                merge_cofactor_bayesian_posterior(prev.bayesian_posterior, cur.bayesian_posterior);
        } else {
            spans[write] = cur;
            write += 1;
        }
    }
    spans.truncate(write);
}

impl VerifiedHoloCofactor {
    #[inline]
    #[must_use]
    pub(crate) fn shift_by(self, offset0: usize, max_len: usize) -> Self {
        let binding_span = self.binding_span.and_then(|sp| {
            let s1 = usize::from(sp.start_1based())
                .saturating_add(offset0)
                .min(max_len);
            let e1 = usize::from(sp.end_1based())
                .saturating_add(offset0)
                .min(max_len);
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(s1).unwrap_or(u16::MAX),
                u16::try_from(e1).unwrap_or(u16::MAX),
            )
        });
        Self {
            code: self.code,
            binding_span,
            bayesian_posterior: self.bayesian_posterior,
        }
    }

    /// Projects a domain-local [`VerifiedHoloCofactor`] onto construct coordinates via
    /// [`crate::structural_model::DomainResidueMap`], splitting any binding span cleanly at
    /// internal excision seams so no cofactor span bridges an inserted domain.
    #[must_use]
    pub(crate) fn project_with_map(
        self,
        map: &crate::structural_model::DomainResidueMap,
        max_len: usize,
    ) -> Vec<Self> {
        let Some(local_span) = self.binding_span else {
            return vec![Self {
                code: self.code,
                binding_span: None,
                bayesian_posterior: self.bayesian_posterior,
            }];
        };
        let projected = map.project_local_span_to_construct_segments(local_span, max_len);
        if projected.is_empty() {
            return vec![Self {
                code: self.code,
                binding_span: None,
                bayesian_posterior: self.bayesian_posterior,
            }];
        }
        projected
            .into_iter()
            .map(|sp| Self {
                code: self.code,
                binding_span: Some(sp),
                bayesian_posterior: self.bayesian_posterior,
            })
            .collect()
    }
}

/// Zero-cost borrowed construct-frame 0-based vetted cofactor contact positions
/// (`INV-COF-SSOT-1`).
///
/// Construction is private to `holo_propagate` (aside from [`Self::empty`]), making accidental
/// downstream reads of raw `.p3d` `resolved_3d.cofactor_contact_positions` a compile-time error.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedCofactorContacts<'a>(&'a [u16]);

impl<'a> VettedCofactorContacts<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(&[])
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_slice(self) -> &'a [u16] {
        self.0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

/// Owned, sorted, deduplicated construct-frame 0-based vetted cofactor contact positions
/// (`INV-COF-SSOT-1`), strictly empty whenever `verified_cofactors.is_empty()`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedCofactorContactsBuf(Vec<u16>);

impl VettedCofactorContactsBuf {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(Vec::new())
    }

    fn from_unsorted(mut raw: Vec<u16>) -> Self {
        raw.sort_unstable();
        raw.dedup();
        Self(raw)
    }

    fn extend_merge(&mut self, other: &Self) {
        if other.0.is_empty() {
            return;
        }
        self.0.extend_from_slice(&other.0);
        self.0.sort_unstable();
        self.0.dedup();
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_ref(&self) -> VettedCofactorContacts<'_> {
        VettedCofactorContacts(self.0.as_slice())
    }

    #[inline]
    #[must_use]
    pub(crate) fn shift_by(&self, offset0: usize, max_len: usize) -> Self {
        if self.0.is_empty()
            || (offset0 == 0 && self.0.last().is_none_or(|&p| usize::from(p) < max_len))
        {
            return self.clone();
        }
        let shifted: Vec<u16> = self
            .0
            .iter()
            .filter_map(|&p| {
                let q = usize::from(p).checked_add(offset0)?;
                (q < max_len).then(|| u16::try_from(q).ok()).flatten()
            })
            .collect();
        Self(shifted)
    }

    /// Projects domain-local 0-based contact indices into sorted, deduplicated construct-frame
    /// 0-based indices via [`crate::structural_model::DomainResidueMap`].
    #[must_use]
    pub(crate) fn project_with_map(
        &self,
        map: &crate::structural_model::DomainResidueMap,
        max_len: usize,
    ) -> Self {
        if self.0.is_empty() {
            return Self::empty();
        }
        Self(map.project_local_contacts_to_construct(&self.0, max_len))
    }

    /// Unions `other` into `self` in sorted, deduplicated construct-frame order.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.extend_merge(other);
    }
}

/// Zero-cost borrowed primary-template `ModelAtom` 0-based vetted cofactor contact positions
/// paired strictly with direct-primary-verified cofactors (`INV-COF-SSOT-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedPrimaryAtomContacts<'a>(&'a [u16]);

impl<'a> VettedPrimaryAtomContacts<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(&[])
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_slice(self) -> &'a [u16] {
        self.0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

/// Owned, sorted, deduplicated primary-template `ModelAtom` 0-based vetted cofactor contact
/// positions populated strictly from direct `primary_3d` validation (`INV-COF-SSOT-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedPrimaryAtomContactsBuf(Vec<u16>);

impl VettedPrimaryAtomContactsBuf {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(Vec::new())
    }

    fn from_unsorted(mut raw: Vec<u16>) -> Self {
        raw.sort_unstable();
        raw.dedup();
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_ref(&self) -> VettedPrimaryAtomContacts<'_> {
        VettedPrimaryAtomContacts(self.0.as_slice())
    }
}

/// Validated 3D biological cofactors and construct-frame pocket protection masks for a chain.
#[derive(Clone, Debug, Default)]
pub(crate) struct ValidatedHoloCofactorResult {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    /// Per-pocket localized validated cofactors (`P1-5`), preserving separate entries when the same
    /// ligand binds non-overlapping spatial pockets on a multi-domain chain.
    pub(crate) verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) cofactor_pocket_mask: Vec<bool>,
    /// Construct-frame 0-based `Cys` positions coordinated by a validated `ProstheticMetalOrRedox`
    /// transition metal or Fe-S cluster (used for metal-Cys masking when propagated onto apo AFDB).
    pub(crate) propagated_metal_cys_construct_indices: Vec<usize>,
    /// Sorted, deduplicated construct-frame 0-based vetted cofactor contact positions
    /// (`INV-COF-SSOT-1`), strictly empty whenever `verified_cofactors.is_empty()`.
    pub(crate) vetted_construct_contacts: VettedCofactorContactsBuf,
    /// Sorted, deduplicated primary-template `ModelAtom` 0-based vetted cofactor contact positions
    /// populated strictly from direct `primary_3d` validation (never propagated templates).
    pub(crate) vetted_primary_atom_contacts: VettedPrimaryAtomContactsBuf,
    /// Direct-primary-verified cofactor codes corresponding 1:1 with `vetted_primary_atom_contacts`
    /// (never merged with sibling/homolog-propagated metal codes across `merge_direct_inhibitor_cofactors`).
    pub(crate) direct_primary_verified_cofactors: Vec<CofactorCode>,
}

/// Closed 1-byte Stage-1 secretory redox compartment context derived strictly in the cargo frame
/// (`INV-CMM-3`, `INV-W4C-CARGO-NORM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SecretoryRedoxContext {
    /// Reducing intracellular compartment (cytosol / nucleus / matrix) where glutathione (`GSH`) is physiological.
    #[default]
    ReducingIntracellular = 1,
    /// Oxidizing secretory pathway (ER / Golgi / extracellular) where sparse unpaired-Cys `GSH` adducts are refolding artifacts.
    OxidizingSecretory = 2,
}

const _: () = assert!(core::mem::size_of::<SecretoryRedoxContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SecretoryRedoxContext>>() == 1);

impl SecretoryRedoxContext {
    #[inline]
    #[must_use]
    pub(crate) const fn from_has_signal_peptide(has_signal_peptide: bool) -> Self {
        if has_signal_peptide {
            Self::OxidizingSecretory
        } else {
            Self::ReducingIntracellular
        }
    }
}

/// Closed 1-byte cross-PDB experimental `GSH` recurrence classification (`INV-CMM-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GshExperimentalOccupancy {
    /// Cross-PDB occupancy cannot be verified (`p3d == None`, empty probes, or `0` join-matched
    /// `GSH` records) OR `GSH` recurs across `>= 3` distinct covering experimental PDB entries
    /// (conservative pass-through).
    #[default]
    UnverifiableOrRecurrent = 1,
    /// Verified attached `.p3d` index with strictly `1..=2` distinct covering experimental PDB
    /// entries carrying `GSH`.
    SparseObserved = 2,
}

const _: () = assert!(core::mem::size_of::<GshExperimentalOccupancy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GshExperimentalOccupancy>>() == 1);

/// Cohesive Stage-1 redox-buffer S-glutathionylation adduct guard (`INV-CMM-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GshRedoxGuard {
    pub(crate) redox_ctx: SecretoryRedoxContext,
    pub(crate) occupancy: GshExperimentalOccupancy,
}

impl GshRedoxGuard {
    #[inline]
    #[must_use]
    pub(crate) const fn should_reject_unpaired_cys_gsh(self) -> bool {
        matches!(self.redox_ctx, SecretoryRedoxContext::OxidizingSecretory)
            && matches!(self.occupancy, GshExperimentalOccupancy::SparseObserved)
    }
}

#[inline]
const fn is_transition_metal_donor(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H | Residue::D | Residue::E)
}

#[inline]
const fn is_soft_or_borderline_metal_donor(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H)
}

#[inline]
const fn is_alkaline_earth_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
    )
}

#[inline]
const fn is_acidic_carboxylate_donor(res: Residue) -> bool {
    matches!(res, Residue::D | Residue::E)
}

#[inline]
const fn is_manganese_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::H | Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
    )
}

#[inline]
const fn is_manganese_strong_donor(res: Residue) -> bool {
    matches!(res, Residue::H | Residue::D | Residue::E)
}

/// Canonical axial protein ligands coordinating heme/porphyrin iron (`His`, `Cys` [P450/NOS],
/// `Tyr` [catalase], and `Met` [cytochrome *c* `Met80`]; Bowman & Bren 2008; Poulos 2014).
#[inline]
const fn is_heme_axial_ligand(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H | Residue::Y | Residue::M)
}

/// Maximum pairwise $C_\beta\text{–}C_\beta$ distance (`10.50 Å`) from a shared donor anchor for a
/// compact mononuclear/cluster metal coordination shell (`INV-CMM-1`, Harding 2004).
const COMPACT_METAL_SHELL_CB_MAX_SQ: f32 = 10.50 * 10.50;

/// Squared $C_\alpha\text{–}C_\alpha$ radius (`10.0 Å`) used to measure non-local pocket burial of
/// conserved alkaline-earth (`MG`/`CA`) donor residues (`INV-CMM-1`, Zheng et al. 2014).
const ALKALINE_BURIAL_CA_RADIUS_SQ: f32 = 10.0 * 10.0;

#[derive(Default)]
struct ClusterResidueProfile {
    template_cluster_size: usize,
    metal_summary: pvault_3d::MetalShellGeometrySummary,
    query_heme_axials: usize,
    mapped_count: usize,
    exact_query_matches: usize,
    has_pocket_gtpase_motif: bool,
    has_unpaired_template_cys: bool,
    binding_span: Option<pvault_core::types::ConstructSpan1>,
}

/// Checks whether a canonical `GTPase` pocket motif overlaps within `±3` query residues of any
/// mapped contact atom in the 3D spatial cluster (`INV-P1-1-HOLO-PRECISION`):
/// - Canonical PROSITE `PS00017` Walker-A / P-loop: `[AG]-x(4)-G-K-[ST]` (Walker et al. 1982; Saraste et al. 1990)
/// - Canonical PROSITE `PS00227` + `FtsZ` Tubulin GTP loop: `[SAG]-G-G-T-G-[STA]-G`
/// - Pocket-localized G4 guanine-specificity motif: `[NT]-K-x-D`
fn cluster_has_pocket_localized_gtpase_motif(
    construct_residues: &[Residue],
    mapped_query_indices: &[usize],
) -> bool {
    if construct_residues.len() < 4 || mapped_query_indices.is_empty() {
        return false;
    }
    let overlaps_cluster = |motif_start: usize, motif_end_excl: usize| -> bool {
        let lo = motif_start.saturating_sub(3);
        let hi = motif_end_excl.saturating_add(3);
        mapped_query_indices.iter().any(|&q| q >= lo && q < hi)
    };
    let n = construct_residues.len();
    for i in 0..n {
        // Walker-A / P-loop (PS00017): [AG]-x(4)-G-K-[ST]
        if i + 8 <= n
            && matches!(construct_residues[i], Residue::A | Residue::G)
            && construct_residues[i + 5] == Residue::G
            && construct_residues[i + 6] == Residue::K
            && matches!(construct_residues[i + 7], Residue::S | Residue::T)
            && overlaps_cluster(i, i + 8)
        {
            return true;
        }
        // Tubulin / FtsZ GTP-binding loop (PS00227 + FtsZ): [SAG]-G-G-T-G-[STA]-G
        if i + 7 <= n
            && matches!(construct_residues[i], Residue::S | Residue::A | Residue::G)
            && construct_residues[i + 1] == Residue::G
            && construct_residues[i + 2] == Residue::G
            && construct_residues[i + 3] == Residue::T
            && construct_residues[i + 4] == Residue::G
            && matches!(
                construct_residues[i + 5],
                Residue::S | Residue::T | Residue::A
            )
            && construct_residues[i + 6] == Residue::G
            && overlaps_cluster(i, i + 7)
        {
            return true;
        }
        // Pocket-localized G4 guanine-specificity motif: [NT]-K-x-D
        if i + 4 <= n
            && matches!(construct_residues[i], Residue::N | Residue::T)
            && construct_residues[i + 1] == Residue::K
            && construct_residues[i + 3] == Residue::D
            && overlaps_cluster(i, i + 4)
        {
            return true;
        }
    }
    false
}

fn has_compact_3donor_shell(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donor_atom_indices: &[usize],
) -> bool {
    if donor_atom_indices.len() < 3 {
        return false;
    }
    for &anchor_idx in donor_atom_indices {
        let Some(anchor) = atoms0.get(anchor_idx) else {
            continue;
        };
        let mut within_shell = 0usize;
        for &other_idx in donor_atom_indices {
            let Some(other) = atoms0.get(other_idx) else {
                continue;
            };
            let dx = anchor.cb[0] - other.cb[0];
            let dy = anchor.cb[1] - other.cb[1];
            let dz = anchor.cb[2] - other.cb[2];
            let sq = dx * dx + dy * dy + dz * dz;
            if sq.is_finite() && sq <= COMPACT_METAL_SHELL_CB_MAX_SQ {
                within_shell += 1;
            }
        }
        if within_shell >= 3 {
            return true;
        }
    }
    false
}

/// Computes the mean non-local $C_\alpha$ neighbor count within $10.0\text{ \AA}$ (`|i - j| > 1`)
/// across conserved alkaline-earth (`MG`/`CA`) donor residues (`INV-CMM-1`; Zheng et al. 2014).
///
/// Fails closed to `0.0` if `donor_atom_indices` is empty or any anchor coordinate is non-finite.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Mean neighbor count per residue is bounded in [0.0, 65535.0], fitting cleanly in f32"
)]
fn compute_alkaline_mean_ca_neighbors_10a(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donor_atom_indices: &[usize],
) -> f32 {
    if donor_atom_indices.is_empty() || atoms0.is_empty() {
        return 0.0;
    }
    let mut total_neighbors = 0u64;
    let mut counted_donors = 0u32;
    for &a_idx in donor_atom_indices {
        let Some(anchor) = atoms0.get(a_idx) else {
            continue;
        };
        if !anchor.ca.iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let mut local_neighbors = 0u64;
        for (other_idx, other) in atoms0.iter().enumerate() {
            if a_idx.abs_diff(other_idx) <= 1 {
                continue;
            }
            let dx = anchor.ca[0] - other.ca[0];
            let dy = anchor.ca[1] - other.ca[1];
            let dz = anchor.ca[2] - other.ca[2];
            let sq = dx * dx + dy * dy + dz * dz;
            if sq.is_finite() && sq <= ALKALINE_BURIAL_CA_RADIUS_SQ {
                local_neighbors += 1;
            }
        }
        total_neighbors += local_neighbors;
        counted_donors = counted_donors.saturating_add(1);
    }
    if counted_donors == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "total_neighbors <= 65535 * 65535 < 2^32, fitting losslessly in f64 mantissa"
    )]
    let mean = (total_neighbors as f64) / f64::from(counted_donors);
    mean as f32
}

struct ClusterProfileInput<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &'a [Residue],
    template_sg_disulfide_mask: &'a [bool],
    construct_residues: &'a [Residue],
    proj: &'a AtomConstructProjection,
    compute_alkaline_burial: bool,
}

fn evaluate_cluster_profile(
    cluster_atoms: &[usize],
    inp: &ClusterProfileInput<'_>,
) -> ClusterResidueProfile {
    let mut prof = ClusterResidueProfile {
        template_cluster_size: cluster_atoms.len(),
        ..ClusterResidueProfile::default()
    };
    let mut query_transition_atoms: Vec<usize> = Vec::with_capacity(cluster_atoms.len());
    let mut query_mn_atoms: Vec<usize> = Vec::with_capacity(cluster_atoms.len());
    let mut query_alkaline_atoms: Vec<usize> = Vec::with_capacity(cluster_atoms.len());
    let mut mapped_query_indices: Vec<usize> = Vec::with_capacity(cluster_atoms.len());
    let ms = &mut prof.metal_summary;
    for &a_idx in cluster_atoms {
        let Some(&t_res) = inp.template_residues.get(a_idx) else {
            continue;
        };
        let is_template_disulfide_cys = t_res == Residue::C
            && inp
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false);
        if t_res == Residue::C && !is_template_disulfide_cys {
            prof.has_unpaired_template_cys = true;
        }
        let t_is_trans = is_transition_metal_donor(t_res) && !is_template_disulfide_cys;
        let t_is_soft = is_soft_or_borderline_metal_donor(t_res) && !is_template_disulfide_cys;
        if t_is_trans {
            ms.template_transition_donors = ms.template_transition_donors.saturating_add(1);
        }
        if t_is_soft {
            ms.template_soft_ch_donors = ms.template_soft_ch_donors.saturating_add(1);
        }
        if is_alkaline_earth_donor(t_res) {
            ms.template_alkaline_donors = ms.template_alkaline_donors.saturating_add(1);
        }
        if is_acidic_carboxylate_donor(t_res) {
            ms.template_acidic_de_donors = ms.template_acidic_de_donors.saturating_add(1);
        }
        if is_manganese_donor(t_res) {
            ms.template_mn_donors = ms.template_mn_donors.saturating_add(1);
        }
        if is_manganese_strong_donor(t_res) {
            ms.template_mn_strong_donors = ms.template_mn_strong_donors.saturating_add(1);
        }
        if let Some(q_idx) = inp.proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = inp.construct_residues.get(q_idx)
        {
            prof.mapped_count += 1;
            mapped_query_indices.push(q_idx);
            if q_res == t_res {
                prof.exact_query_matches += 1;
            }
            if t_is_trans && is_transition_metal_donor(q_res) {
                ms.query_transition_donors = ms.query_transition_donors.saturating_add(1);
                query_transition_atoms.push(a_idx);
            }
            if t_is_soft && is_soft_or_borderline_metal_donor(q_res) {
                ms.query_soft_ch_donors = ms.query_soft_ch_donors.saturating_add(1);
            }
            if is_alkaline_earth_donor(t_res) && is_alkaline_earth_donor(q_res) {
                ms.query_alkaline_donors = ms.query_alkaline_donors.saturating_add(1);
                query_alkaline_atoms.push(a_idx);
            }
            if is_acidic_carboxylate_donor(t_res) && is_acidic_carboxylate_donor(q_res) {
                ms.query_acidic_de_donors = ms.query_acidic_de_donors.saturating_add(1);
            }
            if is_manganese_donor(t_res) && is_manganese_donor(q_res) {
                ms.query_mn_donors = ms.query_mn_donors.saturating_add(1);
                query_mn_atoms.push(a_idx);
            }
            if is_manganese_strong_donor(t_res) && is_manganese_strong_donor(q_res) {
                ms.query_mn_strong_donors = ms.query_mn_strong_donors.saturating_add(1);
            }
            if is_heme_axial_ligand(t_res)
                && !is_template_disulfide_cys
                && is_heme_axial_ligand(q_res)
            {
                prof.query_heme_axials += 1;
            }
        }
    }
    ms.compact_shells = pvault_3d::CompactShellFlags::EMPTY
        .with_transition(has_compact_3donor_shell(
            inp.atoms0,
            &query_transition_atoms,
        ))
        .with_manganese(has_compact_3donor_shell(inp.atoms0, &query_mn_atoms))
        .with_alkaline_earth(has_compact_3donor_shell(inp.atoms0, &query_alkaline_atoms));
    if inp.compute_alkaline_burial {
        ms.alkaline_mean_ca_neighbors_10a =
            compute_alkaline_mean_ca_neighbors_10a(inp.atoms0, &query_alkaline_atoms);
    }
    prof.has_pocket_gtpase_motif =
        cluster_has_pocket_localized_gtpase_motif(inp.construct_residues, &mapped_query_indices);
    prof.binding_span = compute_mapped_query_binding_span(&mapped_query_indices);
    prof
}

#[inline]
fn compute_mapped_query_binding_span(
    mapped_query_indices: &[usize],
) -> Option<pvault_core::types::ConstructSpan1> {
    let min_q0 = *mapped_query_indices.iter().min()?;
    let max_q0 = *mapped_query_indices.iter().max()?;
    pvault_core::types::ConstructSpan1::from_raw_1based(
        u16::try_from(min_q0.saturating_add(1)).unwrap_or(u16::MAX),
        u16::try_from(max_q0.saturating_add(1)).unwrap_or(u16::MAX),
    )
}

impl ClusterResidueProfile {
    #[inline]
    const fn passes_template_pocket_coverage(&self) -> bool {
        self.mapped_count.saturating_mul(2) >= self.template_cluster_size
    }

    #[inline]
    const fn passes_organic_pocket_identity(&self) -> bool {
        self.mapped_count >= 2
            && self.passes_template_pocket_coverage()
            && self.exact_query_matches.saturating_mul(10) >= self.mapped_count.saturating_mul(7)
    }

    #[inline]
    const fn passes_heme(&self) -> bool {
        self.passes_template_pocket_coverage()
            && ((self.query_heme_axials >= 2 && self.mapped_count >= 2)
                || (self.query_heme_axials >= 1
                    && self.mapped_count >= 3
                    && self.passes_organic_pocket_identity()))
    }
}

/// Sorted `.rodata` table of crystallographic cryoprotectant / buffer free sugars excluded from
/// biological holo-cofactor propagation and `COFACTOR_SUBSTRATE_NOTE` (`RW-11`):
/// - `FRU` (β-D-fructofuranose, crystallization cryoprotectant / sucrose hydrolysis byproduct, e.g. `5DK3` Pembrolizumab Fc)
/// - `TRE` (α,α-trehalose, crystallographic cryoprotectant / lyoprotectant disaccharide)
///
/// Kept strictly orthogonal to `pvault-core`'s `BIOLIP2_ARTIFACT_CODES` (`463`) and
/// `ENDOGENOUS_SUBSTRATE_CCD_CODES` (`55`) so Oracle 8 table parity remains bit-identical.
const CRYSTALLOGRAPHIC_BUFFER_SUGAR_CCD_CODES: [CofactorCode; 2] = [
    CofactorCode::from_ascii_const(b"FRU"),
    CofactorCode::from_ascii_const(b"TRE"),
];

/// Returns `true` iff `code` is a crystallographic cryoprotectant / buffer free sugar (`FRU`, `TRE`)
/// that must neither emit `COFACTOR_SUBSTRATE_NOTE` nor rescue crystallographic cations (`RW-11`).
#[inline]
#[must_use]
pub(crate) fn is_crystallographic_buffer_sugar(code: CofactorCode) -> bool {
    CRYSTALLOGRAPHIC_BUFFER_SUGAR_CCD_CODES
        .binary_search(&code)
        .is_ok()
}

/// Returns `true` iff `code` is a covalent glycan monosaccharide or crystallographic cryoprotectant
/// free sugar excluded from holo cofactor/substrate emission.
#[inline]
#[must_use]
fn is_excluded_glycan_or_buffer_sugar(code: CofactorCode) -> bool {
    code.is_covalent_glycan_monosaccharide() || is_crystallographic_buffer_sugar(code)
}

#[inline]
fn is_organic_non_heme_cofactor(code: CofactorCode) -> bool {
    code.classify_cofactor().is_some()
        && !is_excluded_glycan_or_buffer_sugar(code)
        && pvault_3d::MetalClass::from_code(code).is_none()
        && !code.is_porphyrin_heme()
}

#[inline]
fn is_propagatable_cofactor_class(code: CofactorCode) -> bool {
    matches!(
        code.classify_cofactor(),
        Some(CofactorClass::ProstheticMetalOrRedox | CofactorClass::FoldingEssentialLigand)
    ) || matches!(
        code.as_str(),
        "NAD" | "NAI" | "NAP" | "NDP" | "SAM" | "SAH" | "COA" | "ACO"
    )
}

#[inline]
fn is_nucleoside_or_coenzyme_for_cation_support(code: CofactorCode) -> bool {
    is_propagatable_cofactor_class(code)
        || matches!(
            code.as_str(),
            "ATP" | "ADP" | "AMP" | "ANP" | "ACP" | "AGS" | "APC"
        )
}

struct EvaluatedClusterFlags {
    verified_cofactors: Vec<CofactorCode>,
    verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
    verified_donor_shell_grades: Vec<(
        CofactorCode,
        pvault_core::biophysics::ApoDonorShellGeometryGrade,
    )>,
    validated_cluster_flags: Vec<bool>,
    validated_metal_cluster_flags: Vec<bool>,
}

/// Maps an apo donor-shell coordination verdict (`INV-CMM-1`) onto the canonical Bayesian geometry
/// evidence grade (`CRIT-01`).
#[inline]
const fn donor_shell_grade_from_metal_verdict(
    verdict: pvault_3d::MetalCoordinationVerdict,
) -> pvault_core::biophysics::ApoDonorShellGeometryGrade {
    use pvault_3d::MetalCoordinationVerdict;
    use pvault_core::biophysics::ApoDonorShellGeometryGrade;
    match verdict {
        MetalCoordinationVerdict::PhysiologicalShell { donor_count, .. } if donor_count >= 4 => {
            ApoDonorShellGeometryGrade::CanonicalVetted
        }
        MetalCoordinationVerdict::PhysiologicalShell { .. }
        | MetalCoordinationVerdict::OrganicCoAssisted { .. } => {
            ApoDonorShellGeometryGrade::PartialCoordination
        }
        MetalCoordinationVerdict::RejectedInsufficientDonors
        | MetalCoordinationVerdict::RejectedNonCompactShell
        | MetalCoordinationVerdict::RejectedCrystalSurfaceExposure
        | MetalCoordinationVerdict::RejectedUnconservedQuery => {
            ApoDonorShellGeometryGrade::RejectedStericOrArtifact
        }
    }
}

#[inline]
const fn donor_shell_grade_rank(grade: pvault_core::biophysics::ApoDonorShellGeometryGrade) -> u8 {
    use pvault_core::biophysics::ApoDonorShellGeometryGrade;
    match grade {
        ApoDonorShellGeometryGrade::CanonicalVetted => 3,
        ApoDonorShellGeometryGrade::PartialCoordination => 2,
        ApoDonorShellGeometryGrade::Unavailable => 1,
        ApoDonorShellGeometryGrade::RejectedStericOrArtifact => 0,
    }
}

fn upsert_verified_donor_shell_grade(
    grades: &mut Vec<(
        CofactorCode,
        pvault_core::biophysics::ApoDonorShellGeometryGrade,
    )>,
    code: CofactorCode,
    grade: pvault_core::biophysics::ApoDonorShellGeometryGrade,
) {
    if let Some((_, existing)) = grades.iter_mut().find(|(c, _)| *c == code) {
        if donor_shell_grade_rank(grade) > donor_shell_grade_rank(*existing) {
            *existing = grade;
        }
    } else {
        grades.push((code, grade));
    }
}

/// Maximum sequence-separation gap (`30 aa`) within a single `.p3d` template chain for merging
/// sub-pocket spatial contact clusters of the same cofactor code (`P1-5`), preventing duplicate
/// rows for one binding site (`81..118` + `125..128` -> `81..128`) before per-code representative
/// selection.
const SAME_TEMPLATE_COFACTOR_SPAN_MERGE_GAP: u16 = 30;

#[derive(Copy, Clone)]
struct CandidatePocketSpan {
    span: Option<pvault_core::types::ConstructSpan1>,
    grade_rank: u8,
    exact_matches: usize,
    mapped_count: usize,
}

fn push_candidate_pocket_span(
    candidates: &mut Vec<CandidatePocketSpan>,
    cand: CandidatePocketSpan,
) {
    if let Some(new_sp) = cand.span {
        for existing in candidates.iter_mut() {
            if let Some(ex_sp) = existing.span {
                let lo = ex_sp.start_1based().min(new_sp.start_1based());
                let hi = ex_sp.end_1based().max(new_sp.end_1based());
                let gap = new_sp
                    .start_1based()
                    .saturating_sub(ex_sp.end_1based())
                    .max(ex_sp.start_1based().saturating_sub(new_sp.end_1based()));
                if gap <= SAME_TEMPLATE_COFACTOR_SPAN_MERGE_GAP {
                    existing.span = pvault_core::types::ConstructSpan1::from_raw_1based(lo, hi);
                    existing.grade_rank = existing.grade_rank.max(cand.grade_rank);
                    existing.exact_matches =
                        existing.exact_matches.saturating_add(cand.exact_matches);
                    existing.mapped_count = existing.mapped_count.saturating_add(cand.mapped_count);
                    return;
                }
            }
        }
    }
    candidates.push(cand);
}

fn elect_best_pocket_span(
    candidates: &[CandidatePocketSpan],
) -> Option<pvault_core::types::ConstructSpan1> {
    candidates
        .iter()
        .max_by(|a, b| {
            a.grade_rank
                .cmp(&b.grade_rank)
                .then_with(|| a.exact_matches.cmp(&b.exact_matches))
                .then_with(|| a.mapped_count.cmp(&b.mapped_count))
                .then_with(|| span_tiebreak_key(b.span).cmp(&span_tiebreak_key(a.span)))
        })
        .and_then(|c| c.span)
}

fn evaluate_organic_cofactors_against_clusters(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
    eval: &mut EvaluatedClusterFlags,
) -> Vec<bool> {
    // INV-D2-PDB-HOLO-COORDINATION-4: track validated non-glycan organic ligands PER spatial
    // cluster so a distant organic cofactor or covalent glycan cannot rescue buffer `CA`/`MG`.
    let mut cluster_has_validated_organic = vec![false; profiles.len()];
    for &code in bio_cofactors {
        if !is_organic_non_heme_cofactor(code) {
            continue;
        }
        if is_propagated_template && !is_nucleoside_or_coenzyme_for_cation_support(code) {
            continue;
        }
        let emit_code = !is_propagated_template || is_propagatable_cofactor_class(code);
        let is_gtp_initiator_guarded = code.as_str() == "GTP";
        let guard_unpaired_gsh =
            code.as_str() == "GSH" && gsh_guard.should_reject_unpaired_cys_gsh();
        let mut matched_any = false;
        let mut pocket_cands: Vec<CandidatePocketSpan> = Vec::new();
        for (idx, prof) in profiles.iter().enumerate() {
            if prof.passes_organic_pocket_identity()
                && (!is_gtp_initiator_guarded || prof.has_pocket_gtpase_motif)
                && (!guard_unpaired_gsh || !prof.has_unpaired_template_cys)
            {
                cluster_has_validated_organic[idx] = true;
                if emit_code {
                    eval.validated_cluster_flags[idx] = true;
                    matched_any = true;
                    push_candidate_pocket_span(
                        &mut pocket_cands,
                        CandidatePocketSpan {
                            span: prof.binding_span,
                            grade_rank: donor_shell_grade_rank(
                                pvault_core::biophysics::ApoDonorShellGeometryGrade::Unavailable,
                            ),
                            exact_matches: prof.exact_query_matches,
                            mapped_count: prof.mapped_count,
                        },
                    );
                }
            }
        }
        if emit_code && matched_any {
            if !eval.verified_cofactors.contains(&code) {
                eval.verified_cofactors.push(code);
            }
            upsert_verified_holo_cofactor_span(
                &mut eval.verified_cofactor_spans,
                VerifiedHoloCofactor {
                    code,
                    binding_span: elect_best_pocket_span(&pocket_cands),
                    bayesian_posterior: None,
                },
            );
            upsert_verified_donor_shell_grade(
                &mut eval.verified_donor_shell_grades,
                code,
                pvault_core::biophysics::ApoDonorShellGeometryGrade::Unavailable,
            );
        }
    }
    cluster_has_validated_organic
}

fn evaluate_metal_and_heme_cofactors_against_clusters(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
    cluster_has_validated_organic: &[bool],
    eval: &mut EvaluatedClusterFlags,
) {
    for &code in bio_cofactors {
        if let Some(metal_class) = pvault_3d::MetalClass::from_code(code) {
            let is_prosthetic_metal = matches!(
                metal_class,
                pvault_3d::MetalClass::TransitionThiolateImidazole
                    | pvault_3d::MetalClass::IronSulfurCluster
            );
            let mut matched_any = false;
            let mut pocket_cands: Vec<CandidatePocketSpan> = Vec::new();
            for (idx, prof) in profiles.iter().enumerate() {
                let organic_support = if cluster_has_validated_organic[idx] {
                    pvault_3d::ClusterOrganicSupport::CoLocalizedValidatedOrganic
                } else {
                    pvault_3d::ClusterOrganicSupport::Absent
                };
                let verdict = pvault_3d::evaluate_holo_metal_coordination(
                    metal_class,
                    &prof.metal_summary,
                    organic_support,
                );
                if verdict.is_accepted() {
                    eval.validated_cluster_flags[idx] = true;
                    if is_prosthetic_metal {
                        eval.validated_metal_cluster_flags[idx] = true;
                    }
                    matched_any = true;
                    let grade = donor_shell_grade_from_metal_verdict(verdict);
                    upsert_verified_donor_shell_grade(
                        &mut eval.verified_donor_shell_grades,
                        code,
                        grade,
                    );
                    push_candidate_pocket_span(
                        &mut pocket_cands,
                        CandidatePocketSpan {
                            span: prof.binding_span,
                            grade_rank: donor_shell_grade_rank(grade),
                            exact_matches: prof.exact_query_matches,
                            mapped_count: prof.mapped_count,
                        },
                    );
                }
            }
            if matched_any {
                if !eval.verified_cofactors.contains(&code) {
                    eval.verified_cofactors.push(code);
                }
                upsert_verified_holo_cofactor_span(
                    &mut eval.verified_cofactor_spans,
                    VerifiedHoloCofactor {
                        code,
                        binding_span: elect_best_pocket_span(&pocket_cands),
                        bayesian_posterior: None,
                    },
                );
            }
        } else if code.is_porphyrin_heme() {
            let mut matched_any = false;
            let mut pocket_cands: Vec<CandidatePocketSpan> = Vec::new();
            for (idx, prof) in profiles.iter().enumerate() {
                if prof.passes_heme() {
                    eval.validated_cluster_flags[idx] = true;
                    matched_any = true;
                    push_candidate_pocket_span(
                        &mut pocket_cands,
                        CandidatePocketSpan {
                            span: prof.binding_span,
                            grade_rank: donor_shell_grade_rank(
                                pvault_core::biophysics::ApoDonorShellGeometryGrade::Unavailable,
                            ),
                            exact_matches: prof.exact_query_matches,
                            mapped_count: prof.mapped_count,
                        },
                    );
                }
            }
            if matched_any {
                if !eval.verified_cofactors.contains(&code) {
                    eval.verified_cofactors.push(code);
                }
                upsert_verified_holo_cofactor_span(
                    &mut eval.verified_cofactor_spans,
                    VerifiedHoloCofactor {
                        code,
                        binding_span: elect_best_pocket_span(&pocket_cands),
                        bayesian_posterior: None,
                    },
                );
                upsert_verified_donor_shell_grade(
                    &mut eval.verified_donor_shell_grades,
                    code,
                    pvault_core::biophysics::ApoDonorShellGeometryGrade::Unavailable,
                );
            }
        }
    }
}

fn evaluate_cofactors_against_clusters(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
) -> EvaluatedClusterFlags {
    let mut eval = EvaluatedClusterFlags {
        verified_cofactors: Vec::new(),
        verified_cofactor_spans: Vec::new(),
        verified_donor_shell_grades: Vec::new(),
        validated_cluster_flags: vec![false; profiles.len()],
        validated_metal_cluster_flags: vec![false; profiles.len()],
    };
    let cluster_has_validated_organic = evaluate_organic_cofactors_against_clusters(
        bio_cofactors,
        profiles,
        is_propagated_template,
        gsh_guard,
        &mut eval,
    );
    evaluate_metal_and_heme_cofactors_against_clusters(
        bio_cofactors,
        profiles,
        &cluster_has_validated_organic,
        &mut eval,
    );
    eval
}

#[derive(Copy, Clone, Default)]
struct HoloValidationFilter<'a> {
    allowed_codes: Option<&'a [CofactorCode]>,
    consensus: Option<&'a SpanHoloConsensus>,
    gsh_guard: GshRedoxGuard,
    biotin_pdom_corroborated: bool,
}

/// Evaluates a single candidate holo `.p3d` chain against `construct_residues`, applying
/// 3D spatial contact clustering ($d_{C_\beta} \le 10.5\text{ \AA}$), apo donor-shell coordination
/// geometry (`INV-CMM-1`), template `SG-SG` disulfide exclusion, and the query-side pseudoenzyme
/// conservation guard (`INV-5`, `INV-D2-PDB-HOLO-COORDINATION-4`).
pub(crate) fn validate_holo_chain_cofactors(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
) -> ValidatedHoloCofactorResult {
    validate_holo_chain_cofactors_filtered(
        holo_ctx,
        construct_residues,
        is_propagated_template,
        HoloValidationFilter::default(),
        None,
    )
}

#[cfg(test)]
pub(crate) fn validate_holo_chain_cofactors_with_gsh_guard(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
) -> ValidatedHoloCofactorResult {
    validate_holo_chain_cofactors_filtered(
        holo_ctx,
        construct_residues,
        is_propagated_template,
        HoloValidationFilter {
            allowed_codes: None,
            consensus: None,
            gsh_guard,
            biotin_pdom_corroborated: false,
        },
        None,
    )
}

/// Returns `true` iff `construct_residues` carries a canonical biological biotinylation site:
/// - `AMKM` biotinyl-lysine attachment tetrapeptide (Samols et al. 1988; Cronan 2014),
/// - Canonical PROSITE `PS00188` (`BIOTIN`) 6-residue core `[LIVM]-x-[AIV]-M-K-[LVMAT]`
///   preserving the obligate `M-K` dipeptide, or
/// - Engineered `BirA` `AviTag` (`GLNDIFEAQKIEWHE`; Beckett et al. 1999).
pub(crate) fn is_biotin_sequence_corroborated(construct_residues: &[Residue]) -> bool {
    const AVITAG: [Residue; 15] = [
        Residue::G,
        Residue::L,
        Residue::N,
        Residue::D,
        Residue::I,
        Residue::F,
        Residue::E,
        Residue::A,
        Residue::Q,
        Residue::K,
        Residue::I,
        Residue::E,
        Residue::W,
        Residue::H,
        Residue::E,
    ];
    let n = construct_residues.len();
    if n < 4 {
        return false;
    }
    if construct_residues
        .windows(4)
        .any(|w| w == [Residue::A, Residue::M, Residue::K, Residue::M])
    {
        return true;
    }
    if n >= 6
        && construct_residues.windows(6).any(|w| {
            matches!(w[0], Residue::L | Residue::I | Residue::V | Residue::M)
                && matches!(w[2], Residue::A | Residue::I | Residue::V)
                && w[3] == Residue::M
                && w[4] == Residue::K
                && matches!(
                    w[5],
                    Residue::L | Residue::V | Residue::M | Residue::A | Residue::T
                )
        })
    {
        return true;
    }
    n >= AVITAG.len()
        && construct_residues
            .windows(AVITAG.len())
            .any(|w| w == AVITAG)
}

/// Returns `true` iff `family_label` matches a canonical biotin-binding or biotinyl Pfam family
/// (covering both `pfam_cofactors.rs` EB Biotin families and non-EB `PF01382` `Avidin`/Streptavidin,
/// `PF00364` `Biotin_lipoyl`/BCCP, and `PF03099` `BPL_LplA_LipB`/`BirA`).
pub(crate) fn is_biotin_pdom_family_label(family_label: &str) -> bool {
    if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(family_label)
        && canonical_cofactor_chemical_group(cf.label, cf.cofactor_class)
            == Some(CanonicalCofactorGroup::Biotin)
    {
        return true;
    }
    family_label
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';' | '.'))
        .any(|tok| {
            tok.eq_ignore_ascii_case("PF01382")
                || tok.eq_ignore_ascii_case("PF00364")
                || tok.eq_ignore_ascii_case("PF03099")
                || tok.eq_ignore_ascii_case("Avidin")
                || tok.eq_ignore_ascii_case("Biotin_lipoyl")
                || tok.eq_ignore_ascii_case("BPL_LplA_LipB")
        })
}

fn has_span_compatible_biotin_pdom(
    biotin_pdom_spans: &[Option<CanonicalDomainSpan>],
    query_span: CanonicalDomainSpan,
    has_canonical_query_span: bool,
) -> bool {
    biotin_pdom_spans.iter().any(|sp_opt| match sp_opt {
        None => true,
        Some(sp) => !has_canonical_query_span || sp.overlaps(query_span),
    })
}

fn collect_filtered_bio_cofactors(
    bound_cofactors: &[CofactorCode],
    construct_residues: &[Residue],
    is_propagated_template: bool,
    filter: HoloValidationFilter<'_>,
) -> Vec<CofactorCode> {
    let mut biotin_corroborated_cache: Option<bool> = None;
    bound_cofactors
        .iter()
        .copied()
        .filter(|c| {
            if c.as_str() == "BTN" {
                let corroborated = *biotin_corroborated_cache.get_or_insert_with(|| {
                    filter.biotin_pdom_corroborated
                        || is_biotin_sequence_corroborated(construct_residues)
                });
                if !corroborated {
                    return false;
                }
            }
            c.classify_cofactor().is_some()
                && !is_excluded_glycan_or_buffer_sugar(*c)
                && filter.consensus.is_none_or(|cons| cons.admits_code(*c))
                && filter.allowed_codes.is_none_or(|allowed| {
                    allowed.contains(c)
                        || (is_propagated_template
                            && is_organic_non_heme_cofactor(*c)
                            && is_nucleoside_or_coenzyme_for_cation_support(*c)
                            && !is_propagatable_cofactor_class(*c))
                })
        })
        .collect()
}

fn partition_and_filter_clusters_for_query(
    holo_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
) -> Vec<Vec<usize>> {
    let atoms0 = &holo_ctx.atoms0;
    let mut clusters = pvault_3d::partition_cofactor_contact_clusters(
        atoms0,
        &holo_ctx.resolved_3d.cofactor_contact_positions,
    );
    if !holo_ctx.resolved_3d.ref_segments.is_empty()
        && let Some(target_acc) = elect_query_aligned_ref_accession(
            &holo_ctx.resolved_3d.ref_segments,
            proj,
            atoms0.len(),
        )
    {
        filter_clusters_to_ref_accession(
            &mut clusters,
            &holo_ctx.resolved_3d.ref_segments,
            &target_acc,
            atoms0.len(),
        );
    }
    clusters
}

/// Compact `Copy` span-scoped Empirical Bayes Pfam obligate-cofactor prior resolved once per chain
/// strictly from `.pdom`-backed readers (`CRIT-01`, `INV-W2B-HOLO-CONSENSUS-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PfamEbSpanPrior {
    canonical_span: Option<CanonicalDomainSpan>,
    cofactor: &'static pvault_core::types::PfamObligateCofactor,
}

/// Logistic occupancy transition midpoint (`9.85%` holo occupancy) aligned to
/// `INV-W2B-HOLO-CONSENSUS-1`'s `10%` floor (`CRIT-01`).
const BAYESIAN_HOLO_OCC_MIDPOINT: f64 = 0.0985;
const BAYESIAN_APO_OCC_MIDPOINT: f64 = 1.0 - BAYESIAN_HOLO_OCC_MIDPOINT;
const BAYESIAN_OCC_LOGISTIC_K: f64 = 3000.0;
const BAYESIAN_OCC_LOGISTIC_CLAMP: f64 = 40.0;

#[inline]
fn logistic_occ_weight(occ: f64, midpoint: f64) -> f64 {
    let z = (BAYESIAN_OCC_LOGISTIC_K * (occ - midpoint))
        .clamp(-BAYESIAN_OCC_LOGISTIC_CLAMP, BAYESIAN_OCC_LOGISTIC_CLAMP);
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn pfam_cofactor_matches_group(
    cf: &pvault_core::types::PfamObligateCofactor,
    target_group: CanonicalCofactorGroup,
) -> bool {
    if canonical_cofactor_chemical_group(cf.label, cf.cofactor_class) == Some(target_group) {
        return true;
    }
    cf.label.contains('/')
        && cf.label.split('/').any(|part| {
            let trimmed = part.trim();
            !trimmed.is_empty()
                && canonical_cofactor_chemical_group(trimmed, cf.cofactor_class)
                    == Some(target_group)
        })
}

fn lookup_pfam_eb_prior_for_code(
    code: CofactorCode,
    pfam_eb_cofactors: &[PfamEbSpanPrior],
    query_span: CanonicalDomainSpan,
    has_canonical_query_span: bool,
) -> Option<f32> {
    let target_group = canonical_group_from_ccd(code)?;
    let max_permille = pfam_eb_cofactors
        .iter()
        .filter(|entry| {
            let span_ok = match entry.canonical_span {
                None => true,
                Some(sp) => !has_canonical_query_span || sp.overlaps(query_span),
            };
            span_ok && pfam_cofactor_matches_group(entry.cofactor, target_group)
        })
        .map(|entry| entry.cofactor.posterior_permille)
        .max()?;
    Some((f32::from(max_permille) / 1000.0).clamp(0.0, 1.0))
}

struct BayesianHoloGate<'a> {
    p3d_opt: Option<&'a pvault_storage::p3d::StructureVaultReader>,
    query_span: CanonicalDomainSpan,
    has_canonical_query_span: bool,
    is_primary_apo_exp: bool,
    pfam_eb_cofactors: &'a [PfamEbSpanPrior],
    consensus_cache: &'a mut AccessionHoloConsensusCache,
}

fn projection_identity_pct(
    proj: &AtomConstructProjection,
    template_slice: &[Residue],
    construct_residues: &[Residue],
) -> f32 {
    let mut aligned = 0u32;
    let mut identical = 0u32;
    for (a_idx, &t_res) in template_slice.iter().enumerate() {
        if let Some(q_idx) = proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = construct_residues.get(q_idx)
        {
            aligned = aligned.saturating_add(1);
            if q_res == t_res {
                identical = identical.saturating_add(1);
            }
        }
    }
    if aligned == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "aligned and identical are bounded residue counts <= u16::MAX, exact in f32"
    )]
    {
        (identical as f32) * 100.0 / (aligned as f32)
    }
}

/// Evaluates a single pocket-validated biological cofactor through unmodified
/// [`pvault_core::biophysics::fuse_cofactor_posterior`] using occupancy-weighted holo/apo evidence,
/// actual [`pvault_core::biophysics::ApoDonorShellGeometryGrade`], and span-scoped `pfam_eb_prior`
/// (`CRIT-01`).
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "holo_hit_count and apo_hit_count <= u16::MAX fit losslessly in f64; effective identity percentages lie in [0.0, 100.0]"
)]
fn evaluate_single_cofactor_bayesian_posterior(
    donor_shell_geometry: pvault_core::biophysics::ApoDonorShellGeometryGrade,
    pfam_eb_prior: Option<f32>,
    id_pct: f32,
    holo_hits: u16,
    total_entries: u16,
    is_primary_apo_exp: bool,
) -> (
    pvault_core::biophysics::CofactorBayesianPosterior,
    u16,
    usize,
) {
    use pvault_core::biophysics::{
        CofactorBayesianInput, DecisionCostProfile, ExperimentalApoEvidence,
        PdbHoloHomologEvidence, fuse_cofactor_posterior,
    };

    let safe_id_pct = if id_pct.is_finite() {
        id_pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let (holo_hit_count, apo_hit_count) = if total_entries == 0 {
        (1u16, u16::from(is_primary_apo_exp))
    } else {
        (holo_hits.max(1), total_entries.saturating_sub(holo_hits))
    };
    let effective_total = usize::from(holo_hit_count).saturating_add(usize::from(apo_hit_count));
    let (eff_holo_id_pct, eff_apo_id_pct) = if apo_hit_count == 0 {
        (safe_id_pct, 0.0_f32)
    } else {
        let total_f = effective_total.max(1) as f64;
        let holo_occ = f64::from(holo_hit_count) / total_f;
        let apo_occ = f64::from(apo_hit_count) / total_f;
        let w_h = logistic_occ_weight(holo_occ, BAYESIAN_HOLO_OCC_MIDPOINT);
        let w_a = logistic_occ_weight(apo_occ, BAYESIAN_APO_OCC_MIDPOINT);
        (
            (f64::from(safe_id_pct) * w_h.sqrt()) as f32,
            (100.0 * w_a.sqrt()) as f32,
        )
    };
    let posterior = fuse_cofactor_posterior(CofactorBayesianInput {
        pfam_eb_prior,
        donor_shell_geometry,
        pdb_holo: PdbHoloHomologEvidence {
            holo_hit_count,
            max_seq_identity_pct: eff_holo_id_pct,
        },
        experimental_apo: ExperimentalApoEvidence {
            apo_hit_count,
            max_seq_identity_pct: eff_apo_id_pct,
        },
        cost_profile: DecisionCostProfile::LowCostInfoHint,
    });
    (posterior, holo_hit_count, effective_total)
}

/// Evaluates each pocket-verified cofactor code through closed-form
/// [`pvault_core::biophysics::fuse_cofactor_posterior`] strictly AFTER apo donor-shell geometry,
/// `SpanHoloConsensus`, and `GshRedoxGuard` (`CRIT-01`, `INV-CMM-1`, `INV-W2B-HOLO-CONSENSUS-1`,
/// `INV-CMM-2`, `INV-CMM-3`), returning the retained codes paired with their optional posterior.
///
/// Direct-primary (`!is_propagated_template`) `SmallMoleculeLigandOrInhibitor` ligands are exempt
/// from cross-PDB obligate-cofactor apo eviction (`INV-S3A-RW14-POLISH-9`) and returned with
/// `bayesian_posterior: None`.
fn filter_codes_by_bayesian_cofactor_posterior(
    codes: &[CofactorCode],
    donor_shell_grades: &[(
        CofactorCode,
        pvault_core::biophysics::ApoDonorShellGeometryGrade,
    )],
    is_propagated_template: bool,
    id_pct: f32,
    gate: &mut BayesianHoloGate<'_>,
) -> Vec<(
    CofactorCode,
    Option<pvault_core::biophysics::CofactorBayesianPosterior>,
)> {
    use pvault_core::biophysics::{ApoDonorShellGeometryGrade, BayesianDecisionTier};

    let mut kept = Vec::with_capacity(codes.len());
    for &code in codes {
        if !is_propagated_template
            && code.classify_cofactor() == Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
        {
            kept.push((code, None));
            continue;
        }
        let donor_shell_geometry = donor_shell_grades
            .iter()
            .find(|&&(c, _)| c == code)
            .map_or(ApoDonorShellGeometryGrade::Unavailable, |&(_, g)| g);
        let pfam_eb_prior = lookup_pfam_eb_prior_for_code(
            code,
            gate.pfam_eb_cofactors,
            gate.query_span,
            gate.has_canonical_query_span,
        );
        let (holo_hits, raw_total_entries) = gate.p3d_opt.map_or((1u16, 1u16), |p3d| {
            gate.consensus_cache
                .count_group_occupancy_for_span(p3d, gate.query_span, code)
        });
        // O2-labile polynuclear Fe-S clusters (`SF4`, `FES`, `F3S`, etc.) are routinely lost
        // during aerobic crystallization (`INV-W2B-HOLO-CONSENSUS-1`): aerobic apo PDB crystals
        // do not refute an anaerobic apo-donor-shell-vetted Fe-S cluster, so treat apo entries as
        // non-contradictory while still fusing donor-shell geometry, Pfam EB prior, and holo hits cleanly.
        let (total_entries, effective_primary_apo_exp) = if code.is_polynuclear_fe_s_cluster() {
            (holo_hits, false)
        } else {
            (raw_total_entries, gate.is_primary_apo_exp)
        };
        let (posterior, holo_hit_count, effective_total) =
            evaluate_single_cofactor_bayesian_posterior(
                donor_shell_geometry,
                pfam_eb_prior,
                id_pct,
                holo_hits,
                total_entries,
                effective_primary_apo_exp,
            );
        let direct_primary_non_evicted = !is_propagated_template
            && consensus_occupancy_meets_floor(effective_total, usize::from(holo_hit_count));
        if posterior.tier != BayesianDecisionTier::ConfidentNegative || direct_primary_non_evicted {
            kept.push((code, Some(posterior)));
        }
    }
    kept
}

fn stamp_bayesian_posteriors_on_spans(
    spans: &mut [VerifiedHoloCofactor],
    kept: &[(
        CofactorCode,
        Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    )],
) {
    for entry in spans {
        if let Some((_, Some(post))) = kept.iter().find(|(c, _)| *c == entry.code) {
            entry.bayesian_posterior =
                merge_cofactor_bayesian_posterior(entry.bayesian_posterior, Some(*post));
        }
    }
}

fn apply_bayesian_eval_filter(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
    id_pct: f32,
    gate: &mut BayesianHoloGate<'_>,
    eval: &mut EvaluatedClusterFlags,
) {
    if eval.verified_cofactors.is_empty() {
        return;
    }
    let kept = filter_codes_by_bayesian_cofactor_posterior(
        &eval.verified_cofactors,
        &eval.verified_donor_shell_grades,
        is_propagated_template,
        id_pct,
        gate,
    );
    if kept.len() == eval.verified_cofactors.len() {
        stamp_bayesian_posteriors_on_spans(&mut eval.verified_cofactor_spans, &kept);
        return;
    }
    // Re-evaluate cluster flags strictly on the Bayesian-retained subset BEFORE populating
    // `cofactor_pocket_mask` and `propagated_metal_cys_construct_indices` so partial pruning
    // never leaks rejected metal pockets or Cys masks.
    let retained_bio: Vec<CofactorCode> = bio_cofactors
        .iter()
        .copied()
        .filter(|c| {
            kept.iter().any(|(kc, _)| kc == c)
                || (is_propagated_template
                    && is_organic_non_heme_cofactor(*c)
                    && is_nucleoside_or_coenzyme_for_cation_support(*c)
                    && !is_propagatable_cofactor_class(*c))
        })
        .collect();
    *eval = evaluate_cofactors_against_clusters(
        &retained_bio,
        profiles,
        is_propagated_template,
        gsh_guard,
    );
    stamp_bayesian_posteriors_on_spans(&mut eval.verified_cofactor_spans, &kept);
}

fn populate_no_cluster_organic_cofactors(
    bio_cofactors: Vec<CofactorCode>,
    proj: &AtomConstructProjection,
    template_slice: &[Residue],
    construct_residues: &[Residue],
    is_propagated_template: bool,
    bayesian_gate: Option<&mut BayesianHoloGate<'_>>,
    out: &mut ValidatedHoloCofactorResult,
) {
    if is_propagated_template || !proj.is_identity {
        return;
    }
    let mut organic: Vec<CofactorCode> = bio_cofactors
        .into_iter()
        .filter(|&c| is_organic_non_heme_cofactor(c))
        .collect();
    organic.dedup();
    let kept_with_post: Vec<(
        CofactorCode,
        Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    )> = if let Some(gate) = bayesian_gate
        && !organic.is_empty()
    {
        let id_pct = projection_identity_pct(proj, template_slice, construct_residues);
        filter_codes_by_bayesian_cofactor_posterior(
            &organic,
            &[],
            is_propagated_template,
            id_pct,
            gate,
        )
    } else {
        organic.into_iter().map(|c| (c, None)).collect()
    };
    for (code, post) in kept_with_post {
        out.verified_cofactors.push(code);
        upsert_verified_holo_cofactor_span(
            &mut out.verified_cofactor_spans,
            VerifiedHoloCofactor {
                code,
                binding_span: None,
                bayesian_posterior: post,
            },
        );
    }
}

fn evaluate_holo_clusters_with_optional_bayesian_gate(
    bio_cofactors: &[CofactorCode],
    clusters: &[Vec<usize>],
    prof_inp: &ClusterProfileInput<'_>,
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
    bayesian_gate: Option<&mut BayesianHoloGate<'_>>,
) -> EvaluatedClusterFlags {
    let profiles: Vec<ClusterResidueProfile> = clusters
        .iter()
        .map(|cl| evaluate_cluster_profile(cl, prof_inp))
        .collect();
    let mut eval = evaluate_cofactors_against_clusters(
        bio_cofactors,
        &profiles,
        is_propagated_template,
        gsh_guard,
    );
    if let Some(gate) = bayesian_gate {
        let id_pct = projection_identity_pct(
            prof_inp.proj,
            prof_inp.template_residues,
            prof_inp.construct_residues,
        );
        apply_bayesian_eval_filter(
            bio_cofactors,
            &profiles,
            is_propagated_template,
            gsh_guard,
            id_pct,
            gate,
            &mut eval,
        );
    }
    eval
}

fn validate_holo_chain_cofactors_filtered(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
    filter: HoloValidationFilter<'_>,
    bayesian_gate: Option<&mut BayesianHoloGate<'_>>,
) -> ValidatedHoloCofactorResult {
    let mut out = ValidatedHoloCofactorResult {
        verified_cofactors: Vec::new(),
        verified_cofactor_spans: Vec::new(),
        cofactor_pocket_mask: vec![false; construct_residues.len()],
        propagated_metal_cys_construct_indices: Vec::new(),
        vetted_construct_contacts: VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts: VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
    };
    let bio_cofactors = collect_filtered_bio_cofactors(
        &holo_ctx.resolved_3d.bound_cofactors,
        construct_residues,
        is_propagated_template,
        filter,
    );
    if bio_cofactors.is_empty() {
        return out;
    }

    let atoms0 = &holo_ctx.atoms0;
    let active_template = holo_ctx.active_3d_residues();
    let template_slice = &active_template[..atoms0.len().min(active_template.len())];
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(
        holo_ctx,
        construct_residues,
    );
    let clusters = partition_and_filter_clusters_for_query(holo_ctx, &proj);
    if clusters.is_empty() {
        populate_no_cluster_organic_cofactors(
            bio_cofactors,
            &proj,
            template_slice,
            construct_residues,
            is_propagated_template,
            bayesian_gate,
            &mut out,
        );
        return out;
    }

    let gap_runs = holo_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let template_sg_disulfide_mask = pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
        &pvault_3d::HseSapInput {
            residues: Some(template_slice),
            polymer_gap_runs: gap_runs,
            chi_frame: Some(&holo_ctx.resolved_3d.ensemble.state0),
            ..pvault_3d::HseSapInput::new(atoms0)
        },
        None,
    );

    let compute_alkaline_burial = bio_cofactors.iter().any(|&c| {
        pvault_3d::MetalClass::from_code(c) == Some(pvault_3d::MetalClass::AlkalineEarthHard)
    });
    let prof_inp = ClusterProfileInput {
        atoms0,
        template_residues: template_slice,
        template_sg_disulfide_mask: &template_sg_disulfide_mask,
        construct_residues,
        proj: &proj,
        compute_alkaline_burial,
    };
    let eval = evaluate_holo_clusters_with_optional_bayesian_gate(
        &bio_cofactors,
        &clusters,
        &prof_inp,
        is_propagated_template,
        filter.gsh_guard,
        bayesian_gate,
    );
    finalize_validated_cluster_outputs(
        holo_ctx,
        &clusters,
        eval,
        &FinalizeClusterContactsCtx {
            template_slice,
            gap_runs,
            template_sg_disulfide_mask: &template_sg_disulfide_mask,
            construct_residues,
            proj: &proj,
            is_propagated_template,
        },
        &mut out,
    );
    out
}

struct FinalizeClusterContactsCtx<'a> {
    template_slice: &'a [Residue],
    gap_runs: &'a [pvault_3d::PolymerGapRun],
    template_sg_disulfide_mask: &'a [bool],
    construct_residues: &'a [Residue],
    proj: &'a AtomConstructProjection,
    is_propagated_template: bool,
}

fn finalize_validated_cluster_outputs(
    holo_ctx: &PrecomputedCluster3d,
    clusters: &[Vec<usize>],
    eval: EvaluatedClusterFlags,
    ctx: &FinalizeClusterContactsCtx<'_>,
    out: &mut ValidatedHoloCofactorResult,
) {
    let CollectedValidatedContacts {
        construct,
        primary_atom,
        mut propagated_metal,
    } = collect_validated_pocket_and_metal_contacts(
        clusters,
        &eval,
        ctx.proj,
        ctx.is_propagated_template,
        &mut out.cofactor_pocket_mask,
    );
    out.verified_cofactors = eval.verified_cofactors;
    out.verified_cofactor_spans = eval.verified_cofactor_spans;
    if out.verified_cofactors.is_empty() {
        out.cofactor_pocket_mask.fill(false);
    } else {
        out.vetted_construct_contacts = VettedCofactorContactsBuf::from_unsorted(construct);
        if !ctx.is_propagated_template {
            out.vetted_primary_atom_contacts =
                VettedPrimaryAtomContactsBuf::from_unsorted(primary_atom);
            out.direct_primary_verified_cofactors
                .clone_from(&out.verified_cofactors);
        }
    }

    // INV-D2-DISULFIDE-METAL-PRECEDENCE-1 + INV-3D-HOLO-COFACTOR-METAL-MASK-5:
    // On propagated templates (`is_propagated_template == true`), derive metal-coordinated `Cys`
    // positions strictly via `build_holo_cofactor_metal_masks` (preserving mixed-cofactor subcore
    // isolation by retaining non-coordinating organic ligands from `template_bound_cofactors`)
    // and exclude template `SG-SG` covalent disulfide cysteines.
    if ctx.is_propagated_template && !propagated_metal.is_empty() {
        out.propagated_metal_cys_construct_indices = collect_propagated_metal_cys_indices(
            &PropagatedMetalCysInputs {
                atoms0: &holo_ctx.atoms0,
                template_slice: ctx.template_slice,
                gap_runs: ctx.gap_runs,
                verified_cofactors: &out.verified_cofactors,
                template_bound_cofactors: &holo_ctx.resolved_3d.bound_cofactors,
                template_sg_disulfide_mask: ctx.template_sg_disulfide_mask,
                proj: ctx.proj,
                construct_residues: ctx.construct_residues,
            },
            &mut propagated_metal,
        );
    }
}

struct CollectedValidatedContacts {
    construct: Vec<u16>,
    primary_atom: Vec<u16>,
    propagated_metal: Vec<u16>,
}

fn collect_validated_pocket_and_metal_contacts(
    clusters: &[Vec<usize>],
    eval: &EvaluatedClusterFlags,
    proj: &AtomConstructProjection,
    is_propagated_template: bool,
    cofactor_pocket_mask: &mut [bool],
) -> CollectedValidatedContacts {
    let mut construct = Vec::new();
    let mut primary_atom = Vec::new();
    let mut propagated_metal = Vec::new();
    for (cl, (&val, &is_metal_cl)) in clusters.iter().zip(
        eval.validated_cluster_flags
            .iter()
            .zip(eval.validated_metal_cluster_flags.iter()),
    ) {
        if !val {
            continue;
        }
        for &a_idx in cl {
            if let Some(q_idx) = proj.atom_to_construct_usize(a_idx)
                && let Some(slot) = cofactor_pocket_mask.get_mut(q_idx)
            {
                *slot = true;
                if let Ok(q_u16) = u16::try_from(q_idx) {
                    construct.push(q_u16);
                }
            }
            if let Ok(pos0) = u16::try_from(a_idx) {
                if !is_propagated_template {
                    primary_atom.push(pos0);
                } else if is_metal_cl {
                    propagated_metal.push(pos0);
                }
            }
        }
    }
    CollectedValidatedContacts {
        construct,
        primary_atom,
        propagated_metal,
    }
}

struct PropagatedMetalCysInputs<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    template_slice: &'a [Residue],
    gap_runs: &'a [pvault_3d::PolymerGapRun],
    verified_cofactors: &'a [CofactorCode],
    template_bound_cofactors: &'a [CofactorCode],
    template_sg_disulfide_mask: &'a [bool],
    proj: &'a AtomConstructProjection,
    construct_residues: &'a [Residue],
}

fn collect_propagated_metal_cys_indices(
    inp: &PropagatedMetalCysInputs<'_>,
    validated_contact_positions_0b: &mut Vec<u16>,
) -> Vec<usize> {
    validated_contact_positions_0b.sort_unstable();
    validated_contact_positions_0b.dedup();
    let mut mask_bound_cofactors: Vec<CofactorCode> = inp
        .verified_cofactors
        .iter()
        .copied()
        .filter(|c| c.is_structural_transition_metal() || c.is_polynuclear_fe_s_cluster())
        .collect();
    if mask_bound_cofactors.is_empty() {
        return Vec::new();
    }
    // Preserve non-coordinating organic ligands from the template so `build_holo_cofactor_metal_masks`
    // activates `INV-3D-HOLO-COFACTOR-METAL-MASK-5` mixed-cofactor subcore isolation (`6.80 A` / `8.20 A`)
    // whenever the template's contact clusters can mix organic-pocket residues with metal ligands.
    for &code in inp.template_bound_cofactors {
        if !code.is_coordinating_metal_or_cluster() && !mask_bound_cofactors.contains(&code) {
            mask_bound_cofactors.push(code);
        }
    }
    let masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: inp.atoms0,
            template_residues: inp.template_slice,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: inp.gap_runs,
            bound_cofactors: &mask_bound_cofactors,
            raw_cofactor_contacts_0based: validated_contact_positions_0b,
        });
    let mut indices = Vec::new();
    for (a_idx, &is_metal) in masks.motif_metal_ligand_mask.iter().enumerate() {
        if !is_metal
            || inp
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        if let Some(q_idx) = inp.proj.atom_to_construct_usize(a_idx)
            && inp.construct_residues.get(q_idx) == Some(&Residue::C)
        {
            indices.push(q_idx);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// Elects the query-aligned target `ref_accession` on a chimeric `PV3DREF1` template by summing
/// mapped-atom counts **grouped by `ref_accession`** across all segments sharing that accession,
/// breaking ties deterministically by `(total_mapped_atoms DESC, has_primary_flag DESC,
/// ref_accession ASC)` (`INV-P1-1-HOLO-PRECISION`).
fn elect_query_aligned_ref_accession(
    segments: &[RawRefSeqSegment],
    proj: &AtomConstructProjection,
    atoms_len: usize,
) -> Option<[u8; 16]> {
    if segments.is_empty() {
        return None;
    }
    let mut grouped: Vec<([u8; 16], usize, bool)> = Vec::new();
    for seg in segments {
        let s = usize::from(seg.chain_atom_start).min(atoms_len);
        let e = usize::from(seg.chain_atom_end).min(atoms_len);
        if e <= s {
            continue;
        }
        let mapped = (s..e)
            .filter(|&a| proj.atom_to_construct_usize(a).is_some())
            .count();
        let is_prim = seg.is_primary_accession();
        if let Some(slot) = grouped
            .iter_mut()
            .find(|(acc, _, _)| *acc == seg.ref_accession)
        {
            slot.1 = slot.1.saturating_add(mapped);
            slot.2 |= is_prim;
        } else {
            grouped.push((seg.ref_accession, mapped, is_prim));
        }
    }
    grouped
        .into_iter()
        .filter(|&(_, mapped, _)| mapped > 0)
        .min_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        })
        .map(|(acc, _, _)| acc)
}

/// Retains only 3D spatial contact clusters whose atoms lie predominantly (`>= 50%`) within the
/// union of `[chain_atom_start, chain_atom_end)` ranges sharing `target_acc`
/// (`INV-P1-1-HOLO-PRECISION`).
fn filter_clusters_to_ref_accession(
    clusters: &mut Vec<Vec<usize>>,
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
    atoms_len: usize,
) {
    clusters.retain(|cl| {
        if cl.is_empty() {
            return false;
        }
        let in_target = cl
            .iter()
            .filter(|&&a| {
                a < atoms_len
                    && segments.iter().any(|seg| {
                        &seg.ref_accession == target_acc
                            && a >= usize::from(seg.chain_atom_start)
                            && a < usize::from(seg.chain_atom_end)
                    })
            })
            .count();
        in_target.saturating_mul(2) >= cl.len()
    });
}

/// Computes the exact 0-based `CanonicalDomainSpan` union across ALL `PV3DREF1` segments sharing
/// `target_acc` (1-based closed `[ref_start_1based, ref_end_1based]` -> 0-based `(start, len)`,
/// `INV-P1-1-HOLO-PRECISION`).
fn canonical_domain_span_from_ref_segments_union(
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
) -> Option<CanonicalDomainSpan> {
    let mut min_start1 = u16::MAX;
    let mut max_end1 = 0u16;
    let mut matched = false;
    for seg in segments {
        if &seg.ref_accession == target_acc
            && seg.ref_start_1based >= 1
            && seg.ref_end_1based >= seg.ref_start_1based
        {
            min_start1 = min_start1.min(seg.ref_start_1based);
            max_end1 = max_end1.max(seg.ref_end_1based);
            matched = true;
        }
    }
    if !matched {
        return None;
    }
    let start = min_start1.saturating_sub(1);
    let len = max_end1.saturating_sub(start);
    (len > 0).then_some(CanonicalDomainSpan { start, len })
}

/// Zero-copy canonical `UniProt` domain span `(span_start, span_len)` used for asymmetric
/// queried-span consensus denominator scoping (`INV-W2B-HOLO-CONSENSUS-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CanonicalDomainSpan {
    pub(crate) start: u16,
    pub(crate) len: u16,
}

impl CanonicalDomainSpan {
    #[inline]
    pub(crate) fn from_precomputed(ctx: &PrecomputedCluster3d) -> Self {
        if let Some(span) = ctx.resolved_3d.span {
            Self {
                start: span.start().get(),
                len: span.len_u16(),
            }
        } else {
            Self {
                start: 0,
                len: u16::try_from(ctx.atoms0.len()).unwrap_or(u16::MAX),
            }
        }
    }

    /// Chimeric `PV3DREF1`-aware post-load domain span paired with a boolean indicating whether
    /// the span originates from canonical UniProt/ref-segment coordinates (`true`) rather than a
    /// local atom-length fallback (`false`).
    pub(crate) fn from_precomputed_for_query_with_provenance(
        ctx: &PrecomputedCluster3d,
        construct_residues: &[Residue],
    ) -> (Self, bool) {
        if !ctx.resolved_3d.ref_segments.is_empty() {
            let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(
                ctx,
                construct_residues,
            );
            if let Some(target_acc) = elect_query_aligned_ref_accession(
                &ctx.resolved_3d.ref_segments,
                &proj,
                ctx.atoms0.len(),
            ) && let Some(span) = canonical_domain_span_from_ref_segments_union(
                &ctx.resolved_3d.ref_segments,
                &target_acc,
            ) {
                return (span, true);
            }
        }
        (Self::from_precomputed(ctx), ctx.resolved_3d.span.is_some())
    }

    /// Returns `true` iff two non-empty half-open 0-based canonical spans overlap (`a_start < b_end && b_start < a_end`).
    #[inline]
    #[must_use]
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return false;
        }
        let a_start = self.start as usize;
        let a_end = a_start.saturating_add(self.len as usize);
        let b_start = other.start as usize;
        let b_end = b_start.saturating_add(other.len as usize);
        a_start < b_end && b_start < a_end
    }

    #[inline]
    fn from_p3d_chain(
        p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        cid: P3dChainId,
    ) -> Self {
        p3d_view
            .chain_entry(cid)
            .map_or(Self { start: 0, len: 0 }, |e| Self {
                start: e.span_start,
                len: e.span_len,
            })
    }

    /// Zero-copy pre-load `PV3DREF1` `ref_accession`-union domain span matched against
    /// `consensus_cache.probes` (`INV-P1-1-HOLO-PRECISION`).
    fn from_p3d_chain_for_probes(
        p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        cid: P3dChainId,
        probes: &[String],
    ) -> Self {
        let segs = p3d_view.chain_ref_segments(cid);
        if !segs.is_empty() {
            for probe in probes {
                if let Some(encoded) = RawRefSeqSegment::encode_ref_accession(probe)
                    && let Some(span) =
                        canonical_domain_span_from_ref_segments_union(segs, &encoded)
                {
                    return span;
                }
            }
        }
        Self::from_p3d_chain(p3d_view, cid)
    }

    /// Asymmetric queried-span coverage predicate (`INV-W2B-HOLO-CONSENSUS-1`): returns `true`
    /// iff `self` covers `>= 50%` of `query.len` with zero `start == 0` short-circuits, keeping
    /// full-length structures in isolated-domain denominators while excluding short epitope
    /// peptides and isolated non-catalytic domains from diluting full-length templates.
    #[inline]
    #[must_use]
    pub(crate) const fn covers_queried_span(self, query: Self) -> bool {
        if self.len == 0 || query.len == 0 {
            return false;
        }
        let q_start = query.start as usize;
        let q_end = q_start.saturating_add(query.len as usize);
        let c_start = self.start as usize;
        let c_end = c_start.saturating_add(self.len as usize);
        let lo = if q_start >= c_start { q_start } else { c_start };
        let hi = if q_end <= c_end { q_end } else { c_end };
        let overlap = hi.saturating_sub(lo);
        overlap.saturating_mul(100) >= (query.len as usize).saturating_mul(50)
    }
}

/// Closed distinct experimental PDB entry key prioritizing 4-character PDB stems over `PV3DASM2`
/// entry ordinals so monomeric crystals (`assembly_entry_id == None`) and `!in_assembly1` ASU
/// decoys never double-count or collapse (`INV-W2B-HOLO-CONSENSUS-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ExperimentalEntryKey {
    Pdb4([u8; 4]),
    AssemblyEntry(u32),
    Chain(u32),
}

/// Closed chemical-species key for consensus-gated cofactors (porphyrin hemes and non-glycan
/// `ReversibleCatalyticSubstrate` ligands; `INV-W2B-HOLO-CONSENSUS-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ConsensusCofactorKey {
    Group(CanonicalCofactorGroup),
    ExactCode(CofactorCode),
}

impl ConsensusCofactorKey {
    #[inline]
    pub(crate) fn from_code(code: CofactorCode) -> Option<Self> {
        let class = code.classify_cofactor()?;
        if code.is_porphyrin_heme() {
            return Some(Self::Group(CanonicalCofactorGroup::Heme));
        }
        let group_opt = canonical_group_from_ccd(code);
        if matches!(
            group_opt,
            Some(
                CanonicalCofactorGroup::GuanineNucleotide
                    | CanonicalCofactorGroup::Biotin
                    | CanonicalCofactorGroup::Zinc
                    | CanonicalCofactorGroup::Iron
                    | CanonicalCofactorGroup::Copper
                    | CanonicalCofactorGroup::Magnesium
                    | CanonicalCofactorGroup::Manganese
                    | CanonicalCofactorGroup::Calcium
                    | CanonicalCofactorGroup::Cobalt
            )
        ) {
            return group_opt.map(Self::Group);
        }
        if !is_excluded_glycan_or_buffer_sugar(code)
            && class == CofactorClass::ReversibleCatalyticSubstrate
        {
            return Some(group_opt.map_or(Self::ExactCode(code), Self::Group));
        }
        None
    }
}

/// Exact lossless integer occupancy floor predicate (`INV-W2B-HOLO-CONSENSUS-1`):
/// `ligand_entries / total_entries >= HOLO_CONSENSUS_MIN_OCCUPANCY_PCT / 100`.
#[inline]
#[must_use]
const fn consensus_occupancy_meets_floor(total_entries: usize, ligand_entries: usize) -> bool {
    total_entries < HOLO_CONSENSUS_MIN_EXP_ENTRIES
        || ligand_entries.saturating_mul(100)
            >= total_entries.saturating_mul(HOLO_CONSENSUS_MIN_OCCUPANCY_PCT)
}

/// Domain-scoped cross-PDB experimental occupancy gate for a queried [`CanonicalDomainSpan`]
/// (`INV-W2B-HOLO-CONSENSUS-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SpanHoloConsensus {
    Inactive,
    /// Full count table for direct threshold & monotonicity unit testing.
    #[cfg(test)]
    Active {
        total_distinct_exp_entries: usize,
        group_entry_counts: Vec<(ConsensusCofactorKey, usize)>,
    },
    /// Lazy per-key exact admission decisions computed via monotone early exit
    /// (`matched_entries >= ceil(total * 10 / 100)` iff `matched_entries * 100 >= total * 10`).
    KeyDecisions(Vec<(ConsensusCofactorKey, bool)>),
}

impl SpanHoloConsensus {
    /// Returns `true` iff `code` is ungated, consensus is inactive (`< 10` covering experimental
    /// PDB entries), or `code`'s chemical-species occupancy meets the exact lossless `>= 10%`
    /// threshold (`ligand_entries * 100 >= total_entries * 10`).
    #[inline]
    #[must_use]
    pub(crate) fn admits_code(&self, code: CofactorCode) -> bool {
        let Some(key) = ConsensusCofactorKey::from_code(code) else {
            return true;
        };
        match self {
            Self::Inactive => true,
            #[cfg(test)]
            Self::Active {
                total_distinct_exp_entries,
                group_entry_counts,
            } => {
                let ligand_entries = group_entry_counts
                    .binary_search_by_key(&key, |&(k, _)| k)
                    .map_or(0, |idx| group_entry_counts[idx].1);
                consensus_occupancy_meets_floor(*total_distinct_exp_entries, ligand_entries)
            }
            Self::KeyDecisions(decisions) => decisions
                .binary_search_by_key(&key, |&(k, _)| k)
                .is_ok_and(|idx| decisions[idx].1),
        }
    }
}

#[derive(Copy, Clone)]
struct ExpChainConsensusRecord {
    cid: P3dChainId,
    entry_key: ExperimentalEntryKey,
    span: CanonicalDomainSpan,
}

fn normalize_canonical_acc_probe(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_range = trimmed.split('/').next().unwrap_or(trimmed).trim();
    if without_range.is_empty() {
        return None;
    }
    if let Some(rest) = without_range
        .strip_prefix("AF-")
        .or_else(|| without_range.strip_prefix("af-"))
    {
        let core = rest.split('-').next().unwrap_or(rest).trim();
        if !core.is_empty() {
            return Some(core);
        }
    }
    if let Some(rest) = without_range
        .strip_prefix("sp|")
        .or_else(|| without_range.strip_prefix("tr|"))
        .or_else(|| without_range.strip_prefix("SP|"))
        .or_else(|| without_range.strip_prefix("TR|"))
    {
        let core = rest.split('|').next().unwrap_or(rest).trim();
        if !core.is_empty() {
            return Some(core);
        }
    }
    Some(without_range)
}

fn collect_canonical_accession_probes(
    primary_3d: Option<&PrecomputedCluster3d>,
    afdb_disorder_3d: Option<&PrecomputedCluster3d>,
) -> Vec<String> {
    let is_primary_exp = primary_3d.is_some_and(|p3d_ctx| {
        p3d_ctx
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
    });
    let raw_probes = [
        primary_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
        (!is_primary_exp)
            .then(|| primary_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()))
            .flatten(),
        afdb_disorder_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
        afdb_disorder_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()),
    ];
    let mut probes = Vec::with_capacity(4);
    for raw in raw_probes.into_iter().flatten() {
        if let Some(norm) = normalize_canonical_acc_probe(raw)
            && !probes.iter().any(|p: &String| p.eq_ignore_ascii_case(norm))
        {
            probes.push(norm.to_owned());
        }
    }
    probes
}

fn pdb4_from_acc_str(acc: &str) -> Option<[u8; 4]> {
    let stem = acc.split('_').next().unwrap_or(acc);
    let bytes = stem.as_bytes();
    if bytes.len() == 4 && bytes.iter().all(u8::is_ascii_alphanumeric) {
        Some([
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
            bytes[3].to_ascii_uppercase(),
        ])
    } else {
        None
    }
}

fn experimental_entry_key_for_cid(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    cid: P3dChainId,
    prefer_assembly_fastpath: bool,
) -> ExperimentalEntryKey {
    if prefer_assembly_fastpath
        && p3d_view
            .chain_assembly_meta(cid)
            .is_some_and(|m| m.has_assembly1_meta() && m.in_assembly1())
        && let Some(eid) = p3d_view.assembly_entry_id(cid)
    {
        return ExperimentalEntryKey::AssemblyEntry(eid);
    }
    if let Some(sid) = SeqId::new(cid.get())
        && let Ok(acc) = p3d.metadata().get_accession(sid)
        && let Some(pdb4) = pdb4_from_acc_str(&acc)
    {
        return ExperimentalEntryKey::Pdb4(pdb4);
    }
    if let Some(eid) = p3d_view.assembly_entry_id(cid) {
        return ExperimentalEntryKey::AssemblyEntry(eid);
    }
    ExperimentalEntryKey::Chain(cid.get())
}

/// Lazy zero-`.p3d.pack` per-accession experimental holo consensus cache keyed by
/// [`CanonicalDomainSpan`] and [`ConsensusCofactorKey`] (`INV-W2B-HOLO-CONSENSUS-1`).
pub(crate) struct AccessionHoloConsensusCache {
    probes: Vec<String>,
    records: Option<Vec<ExpChainConsensusRecord>>,
    span_totals: Vec<(CanonicalDomainSpan, usize)>,
    decision_cache: Vec<(CanonicalDomainSpan, ConsensusCofactorKey, bool)>,
}

impl AccessionHoloConsensusCache {
    pub(crate) fn new(
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
    ) -> Self {
        Self {
            probes: collect_canonical_accession_probes(primary_3d, afdb_disorder_3d),
            records: None,
            span_totals: Vec::new(),
            decision_cache: Vec::new(),
        }
    }

    fn matches_probe(&self, acc: Option<&str>) -> bool {
        let Some(raw) = acc.and_then(normalize_canonical_acc_probe) else {
            return false;
        };
        self.probes.iter().any(|p| p.eq_ignore_ascii_case(raw))
    }

    fn ensure_records(&mut self, p3d: &pvault_storage::p3d::StructureVaultReader) {
        if self.records.is_some() {
            return;
        }
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let mut cids = Vec::new();
        for probe in &self.probes {
            for cid in p3d.resolve_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(probe))
            {
                if soa
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                {
                    cids.push(cid);
                }
            }
        }
        cids.sort_unstable();
        cids.dedup();
        // Fast path: when no experimental chain is an excluded `!in_assembly1` ASU decoy lacking
        // a `PV3DASM2` entry ordinal, `AssemblyEntry(eid)` and monomeric `Pdb4` keys belong to
        // strictly disjoint PDB entries, avoiding per-chain `MetadataArena` accession decoding.
        let has_excluded_non_asm1 = cids.iter().any(|&cid| {
            p3d_view.assembly_entry_id(cid).is_none()
                && p3d_view
                    .chain_assembly_meta(cid)
                    .is_some_and(|m| m.has_assembly1_meta() && !m.in_assembly1())
        });
        let prefer_assembly_fastpath = !has_excluded_non_asm1;
        let mut records = Vec::with_capacity(cids.len());
        for cid in cids {
            let span = CanonicalDomainSpan::from_p3d_chain_for_probes(&p3d_view, cid, &self.probes);
            if span.len == 0 {
                continue;
            }
            let entry_key =
                experimental_entry_key_for_cid(p3d, &p3d_view, cid, prefer_assembly_fastpath);
            records.push(ExpChainConsensusRecord {
                cid,
                entry_key,
                span,
            });
        }
        records.sort_unstable_by_key(|r| (r.entry_key, r.cid));
        self.records = Some(records);
    }

    fn distinct_entry_count_for_span(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
    ) -> usize {
        if let Some(&(_, total)) = self.span_totals.iter().find(|&&(sp, _)| sp == query_span) {
            return total;
        }
        self.ensure_records(p3d);
        let mut total = 0usize;
        let mut prev_entry: Option<ExperimentalEntryKey> = None;
        if let Some(recs) = self.records.as_deref() {
            for rec in recs {
                if !rec.span.covers_queried_span(query_span) {
                    continue;
                }
                if prev_entry != Some(rec.entry_key) {
                    total += 1;
                    prev_entry = Some(rec.entry_key);
                }
            }
        }
        self.span_totals.push((query_span, total));
        total
    }

    fn admits_key_for_span(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
        target_key: ConsensusCofactorKey,
    ) -> bool {
        if let Some(&(_, _, admitted)) = self
            .decision_cache
            .iter()
            .find(|&&(sp, k, _)| sp == query_span && k == target_key)
        {
            return admitted;
        }
        let total = self.distinct_entry_count_for_span(p3d, query_span);
        if total < HOLO_CONSENSUS_MIN_EXP_ENTRIES {
            self.decision_cache.push((query_span, target_key, true));
            return true;
        }
        let required_entries = total
            .saturating_mul(HOLO_CONSENSUS_MIN_OCCUPANCY_PCT)
            .div_ceil(100);
        let soa = p3d.index_view().soa_3d();
        let mut matched_entries = 0usize;
        let mut last_matched_entry: Option<ExperimentalEntryKey> = None;
        if let Some(recs) = self.records.as_deref() {
            for rec in recs {
                if !rec.span.covers_queried_span(query_span)
                    || last_matched_entry == Some(rec.entry_key)
                {
                    continue;
                }
                if soa
                    .chain_cofactors(rec.cid.get() as usize)
                    .into_iter()
                    .any(|code| ConsensusCofactorKey::from_code(code) == Some(target_key))
                {
                    matched_entries += 1;
                    last_matched_entry = Some(rec.entry_key);
                    if matched_entries >= required_entries {
                        break;
                    }
                }
            }
        }
        let admitted = consensus_occupancy_meets_floor(total, matched_entries);
        self.decision_cache.push((query_span, target_key, admitted));
        admitted
    }

    pub(crate) fn build_span_consensus_for_codes(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
        codes: &[CofactorCode],
    ) -> SpanHoloConsensus {
        let mut gated_keys: Vec<ConsensusCofactorKey> = codes
            .iter()
            .filter_map(|&c| ConsensusCofactorKey::from_code(c))
            .collect();
        if gated_keys.is_empty() {
            return SpanHoloConsensus::Inactive;
        }
        gated_keys.sort_unstable();
        gated_keys.dedup();
        if self.distinct_entry_count_for_span(p3d, query_span) < HOLO_CONSENSUS_MIN_EXP_ENTRIES {
            return SpanHoloConsensus::Inactive;
        }
        let mut decisions = Vec::with_capacity(gated_keys.len());
        for key in gated_keys {
            let admitted = self.admits_key_for_span(p3d, query_span, key);
            decisions.push((key, admitted));
        }
        SpanHoloConsensus::KeyDecisions(decisions)
    }

    /// Counts `(holo_hit_count, total_covering_entries)` across domain-covering experimental PDB
    /// entries for ANY biological cofactor `code` via zero-`.p3d.pack` `SoA` scans, keyed by
    /// `canonical_group_from_ccd(code)` (falling back to exact `CofactorCode` equality).
    pub(crate) fn count_group_occupancy_for_span(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
        code: CofactorCode,
    ) -> (u16, u16) {
        let total = self.distinct_entry_count_for_span(p3d, query_span);
        if total == 0 {
            return (0, 0);
        }
        let target_group = canonical_group_from_ccd(code);
        let soa = p3d.index_view().soa_3d();
        let mut matched_entries = 0usize;
        let mut last_matched_entry: Option<ExperimentalEntryKey> = None;
        if let Some(recs) = self.records.as_deref() {
            for rec in recs {
                if !rec.span.covers_queried_span(query_span)
                    || last_matched_entry == Some(rec.entry_key)
                {
                    continue;
                }
                let has_match =
                    soa.chain_cofactors(rec.cid.get() as usize)
                        .into_iter()
                        .any(|cand| {
                            if let Some(g) = target_group {
                                canonical_group_from_ccd(cand) == Some(g)
                            } else {
                                cand == code
                            }
                        });
                if has_match {
                    matched_entries += 1;
                    last_matched_entry = Some(rec.entry_key);
                }
            }
        }
        (
            u16::try_from(matched_entries).unwrap_or(u16::MAX),
            u16::try_from(total).unwrap_or(u16::MAX),
        )
    }

    fn consensus_for_bound_cofactors(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
        bound_cofactors: &[CofactorCode],
    ) -> Option<SpanHoloConsensus> {
        has_any_consensus_gated_cofactor(bound_cofactors)
            .then(|| self.build_span_consensus_for_codes(p3d, query_span, bound_cofactors))
    }

    /// Classifies cross-PDB experimental `GSH` occupancy across domain-covering experimental PDB
    /// entries in $O(N_{\text{entries}})$ zero-`.p3d.pack` `SoA` scans with early exit at `3`
    /// distinct entries (`INV-CMM-3`).
    ///
    /// Returns [`GshExperimentalOccupancy::SparseObserved`] **iff** `!self.probes.is_empty()` and
    /// strictly `1..=2` distinct covering experimental PDB entries carry `GSH`; fails safe to
    /// [`GshExperimentalOccupancy::UnverifiableOrRecurrent`] when `probes.is_empty()`, `0`
    /// covering entries carry `GSH` (accession join miss / unindexed homolog), or `>= 3` distinct
    /// entries carry `GSH`.
    pub(crate) fn classify_gsh_occupancy_for_span(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader,
        query_span: CanonicalDomainSpan,
    ) -> GshExperimentalOccupancy {
        if self.probes.is_empty() {
            return GshExperimentalOccupancy::UnverifiableOrRecurrent;
        }
        self.ensure_records(p3d);
        let soa = p3d.index_view().soa_3d();
        let mut gsh_entries = 0usize;
        let mut last_matched_entry: Option<ExperimentalEntryKey> = None;
        if let Some(recs) = self.records.as_deref() {
            for rec in recs {
                if !rec.span.covers_queried_span(query_span)
                    || last_matched_entry == Some(rec.entry_key)
                {
                    continue;
                }
                if soa
                    .chain_cofactors(rec.cid.get() as usize)
                    .into_iter()
                    .any(|code| code.as_str() == "GSH")
                {
                    gsh_entries += 1;
                    last_matched_entry = Some(rec.entry_key);
                    if gsh_entries >= 3 {
                        return GshExperimentalOccupancy::UnverifiableOrRecurrent;
                    }
                }
            }
        }
        if gsh_entries >= 1 {
            GshExperimentalOccupancy::SparseObserved
        } else {
            GshExperimentalOccupancy::UnverifiableOrRecurrent
        }
    }

    fn gsh_guard_for_bound_cofactors(
        &mut self,
        p3d_opt: Option<&pvault_storage::p3d::StructureVaultReader>,
        query_span: CanonicalDomainSpan,
        bound_cofactors: &[CofactorCode],
        redox_ctx: SecretoryRedoxContext,
    ) -> GshRedoxGuard {
        let occupancy = if redox_ctx == SecretoryRedoxContext::OxidizingSecretory
            && bound_cofactors.iter().any(|c| c.as_str() == "GSH")
            && let Some(p3d) = p3d_opt
        {
            self.classify_gsh_occupancy_for_span(p3d, query_span)
        } else {
            GshExperimentalOccupancy::UnverifiableOrRecurrent
        };
        GshRedoxGuard {
            redox_ctx,
            occupancy,
        }
    }
}

#[inline]
fn has_any_consensus_gated_cofactor(cofactors: &[CofactorCode]) -> bool {
    cofactors
        .iter()
        .any(|&c| ConsensusCofactorKey::from_code(c).is_some())
}

fn has_candidate_propagatable_cofactor_with_consensus(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    cid: P3dChainId,
    query_span: CanonicalDomainSpan,
    consensus_cache: &mut AccessionHoloConsensusCache,
) -> bool {
    let cofs = p3d.chain_cofactors(cid);
    // Fast path: any non-gated propagatable cofactor (e.g., SF4, FAD, FMN, PLP, TPP, B12; BTN is
    // consensus-gated and corroborated via biotinylation/Pfam consensus) passes in O(1) without
    // materializing the cross-PDB consensus cache.
    if cofs.iter().any(|&c| {
        !is_excluded_glycan_or_buffer_sugar(c)
            && is_propagatable_cofactor_class(c)
            && ConsensusCofactorKey::from_code(c).is_none()
    }) {
        return true;
    }
    let mut gated_keys: Vec<ConsensusCofactorKey> = cofs
        .iter()
        .filter(|&&c| !is_excluded_glycan_or_buffer_sugar(c) && is_propagatable_cofactor_class(c))
        .filter_map(|&c| ConsensusCofactorKey::from_code(c))
        .collect();
    if gated_keys.is_empty() {
        return false;
    }
    gated_keys.sort_unstable();
    gated_keys.dedup();
    gated_keys
        .into_iter()
        .any(|key| consensus_cache.admits_key_for_span(p3d, query_span, key))
}

fn projection_meets_holo_identity_floor(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
) -> bool {
    let active = holo_ctx.active_3d_residues();
    let template_slice = &active[..holo_ctx.atoms0.len().min(active.len())];
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(
        holo_ctx,
        construct_residues,
    );
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (a_idx, &t_res) in template_slice.iter().enumerate() {
        if let Some(q_idx) = proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = construct_residues.get(q_idx)
        {
            aligned += 1;
            if q_res == t_res {
                exact += 1;
            }
        }
    }
    aligned >= 30
        && exact.saturating_mul(100)
            >= aligned.saturating_mul(usize::from(HOLO_PROPAGATION_MIN_PCT_ID))
}

fn collect_sibling_experimental_holo_cids(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    consensus_cache: &mut AccessionHoloConsensusCache,
    construct_len: usize,
) -> Vec<P3dChainId> {
    if consensus_cache.probes.is_empty() {
        return Vec::new();
    }
    let seq_len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
    let p3d_view = p3d.index_view();
    let soa = p3d_view.soa_3d();
    let mut exp_cids: Vec<P3dChainId> = if let Some(recs) = consensus_cache.records.as_deref() {
        recs.iter().map(|r| r.cid).collect()
    } else {
        let mut raw = Vec::new();
        for probe in &consensus_cache.probes {
            for cid in p3d.resolve_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(probe))
            {
                if soa
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                {
                    raw.push(cid);
                }
            }
        }
        raw
    };
    exp_cids.sort_unstable();
    exp_cids.dedup();
    let mut cids = Vec::new();
    for cid in exp_cids {
        if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
            continue;
        }
        let cid_span =
            CanonicalDomainSpan::from_p3d_chain_for_probes(&p3d_view, cid, &consensus_cache.probes);
        if has_candidate_propagatable_cofactor_with_consensus(p3d, cid, cid_span, consensus_cache) {
            cids.push(cid);
        }
    }
    if cids.len() > 1 {
        cids.sort_unstable_by_key(|&cid| p3d_view.chain_priority_key(cid, Some(seq_len_u16)));
        // Deduplicate homo-oligomer chains sharing the same `PV3DASM2` entry ordinal so an
        // 8-chain homo-octamer never starves distinct PDB entries required for cross-PDB
        // monoatomic metal replication (`MAX_HOLO_PROPAGATION_SCAN_HITS = 8`).
        let mut seen_entries: Vec<u32> = Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS);
        let mut distinct_cids = Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS);
        for cid in cids {
            if let Some(eid) = p3d_view.assembly_entry_id(cid) {
                if seen_entries.contains(&eid) {
                    continue;
                }
                seen_entries.push(eid);
            }
            distinct_cids.push(cid);
            if distinct_cids.len() >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
        }
        return distinct_cids;
    }
    cids.truncate(MAX_HOLO_PROPAGATION_SCAN_HITS);
    cids
}

fn is_monoatomic_metal_only(cofactors: &[CofactorCode]) -> bool {
    !cofactors.is_empty()
        && cofactors
            .iter()
            .all(|c| c.is_structural_transition_metal() || c.is_catalytic_alkaline_earth_cation())
}

fn pdb4_stem_of(holo_ctx: &PrecomputedCluster3d) -> Option<[u8; 4]> {
    let acc = holo_ctx.resolved_3d.primary_accession.as_deref()?;
    pdb4_from_acc_str(acc)
}

#[cfg(test)]
pub(crate) fn accept_propagated_holo_candidate(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_primary_apo_exp: bool,
    seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
) -> Option<ValidatedHoloCofactorResult> {
    accept_propagated_holo_candidate_with_consensus(
        holo_ctx,
        construct_residues,
        is_primary_apo_exp,
        HoloValidationFilter::default(),
        None,
        seen_metal_pdb4s,
    )
}

fn accept_propagated_holo_candidate_with_consensus(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_primary_apo_exp: bool,
    filter: HoloValidationFilter<'_>,
    mut bayesian_gate: Option<&mut BayesianHoloGate<'_>>,
    seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
) -> Option<ValidatedHoloCofactorResult> {
    let propagated = validate_holo_chain_cofactors_filtered(
        holo_ctx,
        construct_residues,
        true,
        filter,
        bayesian_gate.as_deref_mut(),
    );
    if propagated.verified_cofactors.is_empty() {
        return None;
    }
    if !is_primary_apo_exp || !is_monoatomic_metal_only(&propagated.verified_cofactors) {
        return Some(propagated);
    }
    let pdb4 = pdb4_stem_of(holo_ctx)?;
    let mut replicated = Vec::new();
    for &code in &propagated.verified_cofactors {
        let has_distinct_pdb = seen_metal_pdb4s
            .iter()
            .any(|&(prev_code, prev_pdb4)| prev_code == code && prev_pdb4 != pdb4);
        if has_distinct_pdb {
            replicated.push(code);
        } else if !seen_metal_pdb4s.contains(&(code, pdb4)) {
            seen_metal_pdb4s.push((code, pdb4));
        }
    }
    if replicated.is_empty() {
        return None;
    }
    if replicated.len() < propagated.verified_cofactors.len() {
        let filtered = validate_holo_chain_cofactors_filtered(
            holo_ctx,
            construct_residues,
            true,
            HoloValidationFilter {
                allowed_codes: Some(&replicated),
                ..filter
            },
            bayesian_gate,
        );
        return (!filtered.verified_cofactors.is_empty()).then_some(filtered);
    }
    Some(propagated)
}

fn merge_direct_inhibitor_cofactors(
    mut prop: ValidatedHoloCofactorResult,
    inhibitor_only_direct: Option<&ValidatedHoloCofactorResult>,
) -> ValidatedHoloCofactorResult {
    if let Some(direct) = inhibitor_only_direct {
        for &code in &direct.verified_cofactors {
            if !prop.verified_cofactors.contains(&code) {
                prop.verified_cofactors.push(code);
            }
        }
        for &entry in &direct.verified_cofactor_spans {
            upsert_verified_holo_cofactor_span(&mut prop.verified_cofactor_spans, entry);
        }
        for (dst, &src) in prop
            .cofactor_pocket_mask
            .iter_mut()
            .zip(direct.cofactor_pocket_mask.iter())
        {
            *dst |= src;
        }
        prop.vetted_construct_contacts
            .extend_merge(&direct.vetted_construct_contacts);
        // INV-COF-SSOT-1: retain strictly direct-primary atom contacts & direct-primary verified
        // codes so sibling-propagated metal codes never pair with direct inhibitor atom contacts.
        prop.vetted_primary_atom_contacts
            .clone_from(&direct.vetted_primary_atom_contacts);
        prop.direct_primary_verified_cofactors
            .clone_from(&direct.direct_primary_verified_cofactors);
    }
    prop
}

#[derive(Default)]
struct ResolvedPdomHoloContext {
    pfam_eb_cofactors: Vec<PfamEbSpanPrior>,
    biotin_pdom_spans: Vec<Option<CanonicalDomainSpan>>,
}

struct SiblingHoloScanCtx<'a> {
    p3d: &'a pvault_storage::p3d::StructureVaultReader,
    sibling_cids: &'a [P3dChainId],
    construct_residues: &'a [Residue],
    is_primary_apo_exp: bool,
    redox_ctx: SecretoryRedoxContext,
    pdom_ctx: &'a ResolvedPdomHoloContext,
}

struct HomologHoloScanCtx<'a> {
    p3d: &'a pvault_storage::p3d::StructureVaultReader,
    construct_residues: &'a [Residue],
    primary_span: Option<(CanonicalDomainSpan, bool)>,
    is_primary_apo_exp: bool,
    redox_ctx: SecretoryRedoxContext,
    sibling_cids: &'a [P3dChainId],
    chain_p3d_hits: &'a [P3dStructuralSearchHitDto],
    pdom_ctx: &'a ResolvedPdomHoloContext,
}

fn collect_pfam_eb_priors_from_pdom_reader<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    probes: &[String],
    out: &mut ResolvedPdomHoloContext,
) {
    let Some(dom) = reader.domain_sidecar() else {
        return;
    };
    let resolve_label = |family_id: u32, seq_id: SeqId| -> Option<String> {
        if let Some(fid) = pvault_core::types::FamilyId::new(family_id)
            && let Some(name) = reader.metadata().family_name(fid)
            && !name.is_empty()
        {
            return Some(name.to_owned());
        }
        reader
            .index_view()
            .cluster_id_for_seq(seq_id)
            .and_then(|cid| reader.family_for_cluster(cid))
            .map(|(_, name)| name.into_owned())
            .filter(|n| !n.is_empty())
    };
    let push_family_span =
        |out: &mut ResolvedPdomHoloContext,
         label: Option<String>,
         sp1: Option<pvault_core::types::CanonicalSpan1>| {
            let Some(name) = label else {
                return;
            };
            let canonical_span = sp1.and_then(|s| {
                let start = s.start_1based().saturating_sub(1);
                let len = s.end_1based().saturating_sub(start);
                (len > 0).then_some(CanonicalDomainSpan { start, len })
            });
            if is_biotin_pdom_family_label(&name)
                && !out.biotin_pdom_spans.contains(&canonical_span)
            {
                out.biotin_pdom_spans.push(canonical_span);
            }
            let Some(cofactor) = pvault_core::types::lookup_pfam_obligate_cofactor(&name) else {
                return;
            };
            let entry = PfamEbSpanPrior {
                canonical_span,
                cofactor,
            };
            if !out.pfam_eb_cofactors.contains(&entry) {
                out.pfam_eb_cofactors.push(entry);
            }
        };
    for probe in probes {
        if probe.is_empty() {
            continue;
        }
        if let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
            reader,
            probe,
            &[],
            None,
            pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
        ) && !loci.is_empty()
        {
            for locus in loci {
                let label = resolve_label(locus.family_id, locus.seq_id);
                push_family_span(out, label, locus.canon_span_1based);
            }
            continue;
        }
        let limit = std::num::NonZeroU32::new(64).unwrap_or(std::num::NonZeroU32::MIN);
        for (sid, acc) in reader.metadata().scan_accession_prefix(probe, limit) {
            let acc_stem = pvault_storage::pdom::extract_uniprot_protein_stem(&acc);
            if !acc_stem.eq_ignore_ascii_case(probe) {
                continue;
            }
            let sp1 = dom.domain_span1_for_seq(sid);
            let label = resolve_label(0, sid);
            push_family_span(out, label, sp1);
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_pfam_eb_cofactors_for_probes(self, probes: &[String]) -> ResolvedPdomHoloContext {
        if probes.is_empty() {
            return ResolvedPdomHoloContext::default();
        }
        let mut out = ResolvedPdomHoloContext::default();
        collect_pfam_eb_priors_from_pdom_reader(self.reader(), probes, &mut out);
        for dom_reader in self.domain_vaults() {
            collect_pfam_eb_priors_from_pdom_reader(dom_reader.as_ref(), probes, &mut out);
        }
        if let Some(ref_reader) = self.reviewed_reference_vault() {
            collect_pfam_eb_priors_from_pdom_reader(ref_reader.as_ref(), probes, &mut out);
        }
        out
    }
}

struct LoadedHoloEvalCtx<'a> {
    p3d: &'a pvault_storage::p3d::StructureVaultReader,
    construct_residues: &'a [Residue],
    is_primary_apo_exp: bool,
    redox_ctx: SecretoryRedoxContext,
    pdom_ctx: &'a ResolvedPdomHoloContext,
}

fn evaluate_loaded_holo_candidate(
    holo_ctx: &PrecomputedCluster3d,
    eval: &LoadedHoloEvalCtx<'_>,
    post_span: CanonicalDomainSpan,
    post_has_canon: bool,
    consensus_cache: &mut AccessionHoloConsensusCache,
    seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
) -> Option<ValidatedHoloCofactorResult> {
    let cons_opt = consensus_cache.consensus_for_bound_cofactors(
        eval.p3d,
        post_span,
        &holo_ctx.resolved_3d.bound_cofactors,
    );
    let gsh_guard = consensus_cache.gsh_guard_for_bound_cofactors(
        Some(eval.p3d),
        post_span,
        &holo_ctx.resolved_3d.bound_cofactors,
        eval.redox_ctx,
    );
    let mut bayesian_gate = BayesianHoloGate {
        p3d_opt: Some(eval.p3d),
        query_span: post_span,
        has_canonical_query_span: post_has_canon,
        is_primary_apo_exp: eval.is_primary_apo_exp,
        pfam_eb_cofactors: &eval.pdom_ctx.pfam_eb_cofactors,
        consensus_cache,
    };
    let biotin_pdom_corroborated = has_span_compatible_biotin_pdom(
        &eval.pdom_ctx.biotin_pdom_spans,
        post_span,
        post_has_canon,
    );
    accept_propagated_holo_candidate_with_consensus(
        holo_ctx,
        eval.construct_residues,
        eval.is_primary_apo_exp,
        HoloValidationFilter {
            allowed_codes: None,
            consensus: cons_opt.as_ref(),
            gsh_guard,
            biotin_pdom_corroborated,
        },
        Some(&mut bayesian_gate),
        seen_metal_pdb4s,
    )
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn scan_homolog_hits_for_propagated_holo(
        self,
        ctx: &HomologHoloScanCtx<'_>,
        consensus_cache: &mut AccessionHoloConsensusCache,
        seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
    ) -> Option<ValidatedHoloCofactorResult> {
        let p3d_view = ctx.p3d.index_view();
        let eval_ctx = LoadedHoloEvalCtx {
            p3d: ctx.p3d,
            construct_residues: ctx.construct_residues,
            is_primary_apo_exp: ctx.is_primary_apo_exp,
            redox_ctx: ctx.redox_ctx,
            pdom_ctx: ctx.pdom_ctx,
        };
        let mut scanned = 0usize;
        for hit in ctx.chain_p3d_hits {
            if scanned >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
            if hit.pct_id_1d < HOLO_PROPAGATION_MIN_PCT_ID {
                continue;
            }
            let Some(cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if ctx.sibling_cids.contains(&cid) {
                continue;
            }
            let is_exp = p3d_view
                .soa_3d()
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental);
            if !is_exp || is_unmodeled_or_low_complexity_p3d_chain_packed(ctx.p3d, cid) {
                continue;
            }
            let cid_span = CanonicalDomainSpan::from_p3d_chain_for_probes(
                &p3d_view,
                cid,
                &consensus_cache.probes,
            );
            let same_acc = consensus_cache.matches_probe(ctx.p3d.secondary_accession(cid))
                || p3d_view
                    .chain_ref_segments(cid)
                    .iter()
                    .any(|seg| consensus_cache.matches_probe(Some(seg.ref_accession_str())));
            let (query_span, has_canon_query_span) = if same_acc {
                (cid_span, cid_span.len > 0)
            } else {
                ctx.primary_span.unwrap_or((cid_span, false))
            };
            if !has_candidate_propagatable_cofactor_with_consensus(
                ctx.p3d,
                cid,
                query_span,
                consensus_cache,
            ) {
                continue;
            }
            scanned += 1;
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty()
                || is_unmodeled_or_low_complexity_p3d_template(&holo_ctx)
            {
                continue;
            }
            let (post_span, post_has_canon) = if same_acc {
                CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
                    &holo_ctx,
                    ctx.construct_residues,
                )
            } else {
                (query_span, has_canon_query_span)
            };
            if let Some(res) = evaluate_loaded_holo_candidate(
                &holo_ctx,
                &eval_ctx,
                post_span,
                post_has_canon,
                consensus_cache,
                seen_metal_pdb4s,
            ) {
                return Some(res);
            }
        }
        None
    }

    fn scan_sibling_cids_for_propagated_holo(
        self,
        ctx: &SiblingHoloScanCtx<'_>,
        consensus_cache: &mut AccessionHoloConsensusCache,
        seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
    ) -> Option<ValidatedHoloCofactorResult> {
        let eval_ctx = LoadedHoloEvalCtx {
            p3d: ctx.p3d,
            construct_residues: ctx.construct_residues,
            is_primary_apo_exp: ctx.is_primary_apo_exp,
            redox_ctx: ctx.redox_ctx,
            pdom_ctx: ctx.pdom_ctx,
        };
        for &cid in ctx.sibling_cids {
            if is_unmodeled_or_low_complexity_p3d_chain_packed(ctx.p3d, cid) {
                continue;
            }
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty()
                || is_unmodeled_or_low_complexity_p3d_template(&holo_ctx)
                || !projection_meets_holo_identity_floor(&holo_ctx, ctx.construct_residues)
            {
                continue;
            }
            let (post_span, post_has_canon) =
                CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
                    &holo_ctx,
                    ctx.construct_residues,
                );
            if let Some(res) = evaluate_loaded_holo_candidate(
                &holo_ctx,
                &eval_ctx,
                post_span,
                post_has_canon,
                consensus_cache,
                seen_metal_pdb4s,
            ) {
                return Some(res);
            }
        }
        None
    }

    fn validate_direct_primary_holo_cofactors(
        p3d_ctx: &PrecomputedCluster3d,
        construct_residues: &[Residue],
        p3d_opt: Option<&pvault_storage::p3d::StructureVaultReader>,
        consensus_cache: &mut AccessionHoloConsensusCache,
        redox_ctx: SecretoryRedoxContext,
        pdom_ctx: &ResolvedPdomHoloContext,
    ) -> ValidatedHoloCofactorResult {
        let (direct_span, has_canon_span) =
            CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
                p3d_ctx,
                construct_residues,
            );
        let direct_cons = p3d_opt.and_then(|p3d| {
            consensus_cache.consensus_for_bound_cofactors(
                p3d,
                direct_span,
                &p3d_ctx.resolved_3d.bound_cofactors,
            )
        });
        let gsh_guard = consensus_cache.gsh_guard_for_bound_cofactors(
            p3d_opt,
            direct_span,
            &p3d_ctx.resolved_3d.bound_cofactors,
            redox_ctx,
        );
        let biotin_pdom_corroborated = has_span_compatible_biotin_pdom(
            &pdom_ctx.biotin_pdom_spans,
            direct_span,
            has_canon_span,
        );
        let mut bayesian_gate = BayesianHoloGate {
            p3d_opt,
            query_span: direct_span,
            has_canonical_query_span: has_canon_span,
            is_primary_apo_exp: false,
            pfam_eb_cofactors: &pdom_ctx.pfam_eb_cofactors,
            consensus_cache,
        };
        validate_holo_chain_cofactors_filtered(
            p3d_ctx,
            construct_residues,
            false,
            HoloValidationFilter {
                allowed_codes: None,
                consensus: direct_cons.as_ref(),
                gsh_guard,
                biotin_pdom_corroborated,
            },
            Some(&mut bayesian_gate),
        )
    }

    /// Resolves validated 3D biological cofactors and `cofactor_pocket_mask` for a chain.
    ///
    /// - Applies the lazy domain-scoped cross-PDB experimental holo consensus gate
    ///   (`INV-W2B-HOLO-CONSENSUS-1`, `INV-CMM-2`: `>= 10` covering experimental PDBs, `< 10%`
    ///   chemical-group occupancy demotes rare crystallization-additive `ReversibleCatalyticSubstrate`
    ///   ligands, monoatomic soak metals, and plasma-carrier porphyrin hemes) across direct
    ///   `primary_3d` validation, $O(1)$ `SoA` sibling/hit prefiltering, and propagated validation.
    /// - Applies apo donor-shell coordination geometry (`INV-CMM-1`), span-scoped `.pdom` Pfam EB
    ///   priors (`CRIT-01`), and Stage-1 `GshRedoxGuard` (`INV-CMM-3`) across direct and
    ///   propagated templates.
    pub(crate) fn resolve_validated_chain_holo_cofactors(
        self,
        construct_residues: &[Residue],
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
        chain_p3d_hits: &[P3dStructuralSearchHitDto],
        redox_ctx: SecretoryRedoxContext,
    ) -> ValidatedHoloCofactorResult {
        if is_low_complexity_sequence(construct_residues) {
            return ValidatedHoloCofactorResult {
                cofactor_pocket_mask: vec![false; construct_residues.len()],
                ..ValidatedHoloCofactorResult::default()
            };
        }
        let mut consensus_cache = AccessionHoloConsensusCache::new(primary_3d, afdb_disorder_3d);
        let pdom_ctx = self.resolve_pfam_eb_cofactors_for_probes(&consensus_cache.probes);
        let p3d_opt = self.structure_vault().map(std::sync::Arc::as_ref);
        let mut inhibitor_only_direct: Option<ValidatedHoloCofactorResult> = None;
        if let Some(p3d_ctx) = primary_3d
            && !p3d_ctx.resolved_3d.bound_cofactors.is_empty()
            && !is_unmodeled_or_low_complexity_p3d_template(p3d_ctx)
        {
            let direct = Self::validate_direct_primary_holo_cofactors(
                p3d_ctx,
                construct_residues,
                p3d_opt,
                &mut consensus_cache,
                redox_ctx,
                &pdom_ctx,
            );
            if !direct.verified_cofactors.is_empty() {
                let has_bio_cofactor = direct.verified_cofactors.iter().any(|c| {
                    c.classify_cofactor()
                        .is_some_and(|cl| cl != CofactorClass::SmallMoleculeLigandOrInhibitor)
                });
                if has_bio_cofactor {
                    return direct;
                }
                inhibitor_only_direct = Some(direct);
            }
        }

        let Some(p3d) = p3d_opt else {
            return inhibitor_only_direct.unwrap_or_else(|| ValidatedHoloCofactorResult {
                cofactor_pocket_mask: vec![false; construct_residues.len()],
                ..ValidatedHoloCofactorResult::default()
            });
        };
        let is_primary_apo_exp = primary_3d.is_some_and(|p3d_ctx| {
            p3d_ctx
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        });
        let sibling_cids = collect_sibling_experimental_holo_cids(
            p3d,
            &mut consensus_cache,
            construct_residues.len(),
        );
        let mut seen_metal_pdb4s: Vec<(CofactorCode, [u8; 4])> = Vec::new();
        let sibling_ctx = SiblingHoloScanCtx {
            p3d,
            sibling_cids: &sibling_cids,
            construct_residues,
            is_primary_apo_exp,
            redox_ctx,
            pdom_ctx: &pdom_ctx,
        };
        if let Some(res) = self.scan_sibling_cids_for_propagated_holo(
            &sibling_ctx,
            &mut consensus_cache,
            &mut seen_metal_pdb4s,
        ) {
            return merge_direct_inhibitor_cofactors(res, inhibitor_only_direct.as_ref());
        }

        let homolog_ctx = HomologHoloScanCtx {
            p3d,
            construct_residues,
            primary_span: primary_3d.map(|p| {
                CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
                    p,
                    construct_residues,
                )
            }),
            is_primary_apo_exp,
            redox_ctx,
            sibling_cids: &sibling_cids,
            chain_p3d_hits,
            pdom_ctx: &pdom_ctx,
        };
        if let Some(res) = self.scan_homolog_hits_for_propagated_holo(
            &homolog_ctx,
            &mut consensus_cache,
            &mut seen_metal_pdb4s,
        ) {
            return merge_direct_inhibitor_cofactors(res, inhibitor_only_direct.as_ref());
        }

        inhibitor_only_direct.unwrap_or_else(|| ValidatedHoloCofactorResult {
            cofactor_pocket_mask: vec![false; construct_residues.len()],
            ..ValidatedHoloCofactorResult::default()
        })
    }
}

/// Closed 1-byte canonical chemical-species group for permutation-invariant cofactor deduplication
/// (`INV-W1B-COFACTOR-MOTIF-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CanonicalCofactorGroup {
    Heme = 1,
    Zinc = 2,
    Iron = 3,
    Copper = 4,
    Magnesium = 5,
    Manganese = 6,
    Calcium = 7,
    Cobalt = 8,
    IronSulfur = 9,
    Flavin = 10,
    Plp = 11,
    Thiamine = 12,
    Biotin = 13,
    Cobalamin = 14,
    GuanineNucleotide = 15,
    AdenineNucleotide = 16,
    Nad = 17,
    Sam = 18,
    Coa = 19,
    Molybdopterin = 20,
    Pqq = 21,
    Tetrahydrobiopterin = 22,
    Phosphopantetheine = 23,
    Nickel = 24,
}

const _: () = assert!(core::mem::size_of::<CanonicalCofactorGroup>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CanonicalCofactorGroup>>() == 1);

fn canonical_group_from_ccd(code: CofactorCode) -> Option<CanonicalCofactorGroup> {
    if code.is_porphyrin_heme() {
        return Some(CanonicalCofactorGroup::Heme);
    }
    if code.is_polynuclear_fe_s_cluster() {
        return Some(CanonicalCofactorGroup::IronSulfur);
    }
    match code.as_str() {
        "ZN" => Some(CanonicalCofactorGroup::Zinc),
        "FE" | "FE2" => Some(CanonicalCofactorGroup::Iron),
        "CU" | "CU1" | "CU3" => Some(CanonicalCofactorGroup::Copper),
        "MG" => Some(CanonicalCofactorGroup::Magnesium),
        "MN" | "MN3" => Some(CanonicalCofactorGroup::Manganese),
        "CA" => Some(CanonicalCofactorGroup::Calcium),
        "CO" | "CO3" => Some(CanonicalCofactorGroup::Cobalt),
        "FAD" | "FMN" => Some(CanonicalCofactorGroup::Flavin),
        "PLP" | "PMP" => Some(CanonicalCofactorGroup::Plp),
        "TPP" | "TDP" => Some(CanonicalCofactorGroup::Thiamine),
        "BTN" => Some(CanonicalCofactorGroup::Biotin),
        "B12" | "CNC" | "COB" => Some(CanonicalCofactorGroup::Cobalamin),
        "GDP" | "GTP" | "GNP" | "GSP" | "GCP" => Some(CanonicalCofactorGroup::GuanineNucleotide),
        "ATP" | "ADP" | "AMP" | "ANP" | "ACP" | "AGS" | "APC" => {
            Some(CanonicalCofactorGroup::AdenineNucleotide)
        }
        "NAD" | "NAI" | "NAP" | "NDP" => Some(CanonicalCofactorGroup::Nad),
        "SAM" | "SAH" => Some(CanonicalCofactorGroup::Sam),
        "COA" | "ACO" => Some(CanonicalCofactorGroup::Coa),
        "MGD" | "MCD" | "MCN" => Some(CanonicalCofactorGroup::Molybdopterin),
        "PQQ" => Some(CanonicalCofactorGroup::Pqq),
        "H4B" | "THB" => Some(CanonicalCofactorGroup::Tetrahydrobiopterin),
        "PNS" => Some(CanonicalCofactorGroup::Phosphopantetheine),
        _ => None,
    }
}

/// Maps unambiguous single-species cofactor CCD codes and text hints to a canonical chemical group
/// (`INV-W1B-COFACTOR-MOTIF-7`). Returns `None` for multi-metal heteronuclear labels (e.g.
/// `"Cu2+ / Zn2+"`, `"Mg2+ / Mn2+"`, `"GDP / GTP / Mg2+"`) and novel small-molecule inhibitors so
/// distinct species are never collapsed.
#[must_use]
pub(crate) fn canonical_cofactor_chemical_group(
    label: &str,
    class: CofactorClass,
) -> Option<CanonicalCofactorGroup> {
    let trimmed = label.trim();
    if let Some(code) = CofactorCode::from_ascii_trimmed(trimmed)
        && let Some(group) = canonical_group_from_ccd(code)
    {
        return Some(group);
    }
    if class == CofactorClass::SmallMoleculeLigandOrInhibitor {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains('/') {
        if lower == "zn2+ / structural metal" {
            return Some(CanonicalCofactorGroup::Zinc);
        }
        if lower.contains("gtp") && lower.contains("gdp") && !lower.contains("mg") {
            return Some(CanonicalCofactorGroup::GuanineNucleotide);
        }
        return None;
    }
    if lower.contains("mo-3fe-4s") || lower.contains("femo") {
        return None;
    }
    if lower.contains("fe-s")
        || lower.contains("4fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("3fe-4s")
        || lower.contains("iron-sulfur")
        || lower.contains("iron sulfur")
        || lower.contains("rieske")
        || lower.contains("radical sam")
    {
        Some(CanonicalCofactorGroup::IronSulfur)
    } else if lower.contains("heme")
        || lower.contains("haem")
        || lower.contains("porphyrin")
        || lower.contains("siroheme")
        || lower.contains("cytochrome c")
        || lower.contains("cytochrome p450")
    {
        Some(CanonicalCofactorGroup::Heme)
    } else if lower.contains("zn2+") || lower.contains("zinc") {
        Some(CanonicalCofactorGroup::Zinc)
    } else if lower.contains("fe2+") || lower.contains("fe3+") || lower.contains("iron") {
        Some(CanonicalCofactorGroup::Iron)
    } else if lower.contains("cu2+") || lower.contains("cu+") || lower.contains("copper") {
        Some(CanonicalCofactorGroup::Copper)
    } else if lower.contains("mg2+") || lower.contains("magnesium") {
        Some(CanonicalCofactorGroup::Magnesium)
    } else if lower.contains("mn2+") || lower.contains("manganese") {
        Some(CanonicalCofactorGroup::Manganese)
    } else if lower.contains("ca2+") || lower.contains("calcium") {
        Some(CanonicalCofactorGroup::Calcium)
    } else if lower.contains("co2+") || lower.contains("cobalt") {
        Some(CanonicalCofactorGroup::Cobalt)
    } else if lower.contains("ni2+")
        || lower.contains("ni(2+)")
        || lower.contains("nickel")
        || lower.contains("coenzyme f430")
    {
        Some(CanonicalCofactorGroup::Nickel)
    } else if lower.contains("flavin") || lower == "fad" || lower == "fmn" {
        Some(CanonicalCofactorGroup::Flavin)
    } else if lower.contains("plp") || lower.contains("pyridoxal") {
        Some(CanonicalCofactorGroup::Plp)
    } else if lower.contains("thiamine") || lower.contains("tpp") {
        Some(CanonicalCofactorGroup::Thiamine)
    } else if lower.contains("biotin") {
        Some(CanonicalCofactorGroup::Biotin)
    } else if lower.contains("cobalamin") || lower.contains("b12") {
        Some(CanonicalCofactorGroup::Cobalamin)
    } else if lower.contains("molybdopterin") {
        Some(CanonicalCofactorGroup::Molybdopterin)
    } else if lower == "pqq" || lower.contains("pyrroloquinoline") {
        Some(CanonicalCofactorGroup::Pqq)
    } else if lower.contains("tetrahydrobiopterin") {
        Some(CanonicalCofactorGroup::Tetrahydrobiopterin)
    } else if lower.contains("phosphopantetheine") {
        Some(CanonicalCofactorGroup::Phosphopantetheine)
    } else if lower.contains("nad(p)") || lower.contains("nadp") || lower.contains("nadh") {
        Some(CanonicalCofactorGroup::Nad)
    } else if lower.contains("s-adenosyl") {
        Some(CanonicalCofactorGroup::Sam)
    } else if lower.contains("coenzyme a") {
        Some(CanonicalCofactorGroup::Coa)
    } else {
        None
    }
}

/// Permutation-invariant, `PdbHolo`-preserving canonical cofactor upsert (`INV-W1B-COFACTOR-MOTIF-7`):
/// - Exact `(label, cofactor_class)` duplicates merge by taking the higher provenance (and evicting
///   strictly lower-provenance peers in the same `CanonicalCofactorGroup`).
/// - Higher provenance (`PdbHolo > Geometry3d > Motif1d`) removes/supersedes all lower-provenance
///   entries in the same `CanonicalCofactorGroup` regardless of insertion order (`Heme (b-type)` +
///   `HEM` -> `HEM [PdbHolo]`; `Zn2+` + `ZN` -> `ZN [PdbHolo]`).
/// - Distinct `PdbHolo` CCD codes within the same group (e.g., co-bound `HEM`+`HEC`, `FAD`+`FMN`,
///   `SF4`+`FES`) are all preserved (merging strictly on exact `(label, cofactor_class)`).
/// - Equal-provenance non-`PdbHolo` entries (`Motif1d` vs `Motif1d`, `Geometry3d` vs `Geometry3d`)
///   sharing the same `Some(CanonicalCofactorGroup)` resolve via deterministic total order
///   `(label.len(), label.as_str())`.
fn merge_chain_ids_sorted(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    dst.extend(src.iter().copied().filter(|&id| id > 0));
    dst.sort_unstable();
    dst.dedup();
}

#[inline]
fn cofactor_binding_spans_overlap(
    a: pvault_core::types::ConstructSpan1,
    b: pvault_core::types::ConstructSpan1,
) -> bool {
    a.start_1based() <= b.end_1based() && b.start_1based() <= a.end_1based()
}

#[inline]
fn merge_overlapping_binding_spans(
    a: Option<pvault_core::types::ConstructSpan1>,
    b: Option<pvault_core::types::ConstructSpan1>,
) -> Option<pvault_core::types::ConstructSpan1> {
    match (a, b) {
        (Some(sa), Some(sb)) => pvault_core::types::ConstructSpan1::from_raw_1based(
            sa.start_1based().min(sb.start_1based()),
            sa.end_1based().max(sb.end_1based()),
        ),
        (Some(s), None) | (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

fn absorb_lower_provenance_group_entries(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    group: CanonicalCofactorGroup,
    min_provenance: crate::dto::CofactorProvenance,
    target_chain_ids: &mut Vec<u32>,
    target_posterior: &mut Option<pvault_core::biophysics::CofactorBayesianPosterior>,
) {
    let mut absorbed_ids = Vec::new();
    for e in cofactors.iter() {
        if e.provenance < min_provenance
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        {
            absorbed_ids.extend_from_slice(&e.chain_ids);
            *target_posterior =
                merge_cofactor_bayesian_posterior(*target_posterior, e.bayesian_posterior);
        }
    }
    merge_chain_ids_sorted(target_chain_ids, &absorbed_ids);
    cofactors.retain(|e| {
        !(e.provenance < min_provenance
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group))
    });
}

fn merge_equal_provenance_cofactor_entry(
    existing: &mut crate::dto::CofactorAnnotationDto,
    mut ann: crate::dto::CofactorAnnotationDto,
) {
    let merged_post =
        merge_cofactor_bayesian_posterior(existing.bayesian_posterior, ann.bayesian_posterior);
    if (ann.label.len(), ann.label.as_str()) < (existing.label.len(), existing.label.as_str()) {
        merge_chain_ids_sorted(&mut ann.chain_ids, &existing.chain_ids);
        ann.binding_span = merge_overlapping_binding_spans(ann.binding_span, existing.binding_span);
        ann.bayesian_posterior = merged_post;
        *existing = ann;
    } else {
        merge_chain_ids_sorted(&mut existing.chain_ids, &ann.chain_ids);
        existing.binding_span =
            merge_overlapping_binding_spans(existing.binding_span, ann.binding_span);
        existing.bayesian_posterior = merged_post;
    }
}

pub(crate) fn upsert_cofactor_annotation_canonical(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    mut ann: crate::dto::CofactorAnnotationDto,
) {
    ann.chain_ids.retain(|&id| id > 0);
    ann.chain_ids.sort_unstable();
    ann.chain_ids.dedup();
    let group_opt = canonical_cofactor_chemical_group(&ann.label, ann.cofactor_class);
    // P1-5: When two `PdbHolo`/`Geometry3d` annotations on a single chain bind the same ligand
    // in disjoint pockets (`binding_span` non-overlapping), keep separate per-pocket entries so
    // domain cropping drops excised pockets accurately; otherwise merge/upgrade into the match.
    let existing_idx_opt = cofactors.iter().position(|e| {
        if e.label != ann.label || e.cofactor_class != ann.cofactor_class {
            return false;
        }
        match (e.binding_span, ann.binding_span) {
            (Some(sa), Some(sb)) if e.provenance == ann.provenance => {
                cofactor_binding_spans_overlap(sa, sb)
            }
            _ => true,
        }
    });
    if let Some(existing_idx) = existing_idx_opt {
        merge_chain_ids_sorted(&mut cofactors[existing_idx].chain_ids, &ann.chain_ids);
        cofactors[existing_idx].bayesian_posterior = merge_cofactor_bayesian_posterior(
            cofactors[existing_idx].bayesian_posterior,
            ann.bayesian_posterior,
        );
        if ann.provenance > cofactors[existing_idx].provenance {
            let upgraded = ann.provenance;
            cofactors[existing_idx].provenance = upgraded;
            cofactors[existing_idx].verified_3d = upgraded.is_verified_3d();
            if ann.binding_span.is_some() {
                cofactors[existing_idx].binding_span = ann.binding_span;
            }
            if let Some(group) = group_opt {
                let mut absorbed_ids = Vec::new();
                let mut absorbed_post = cofactors[existing_idx].bayesian_posterior;
                absorb_lower_provenance_group_entries(
                    cofactors,
                    group,
                    upgraded,
                    &mut absorbed_ids,
                    &mut absorbed_post,
                );
                if let Some(entry) = cofactors
                    .iter_mut()
                    .find(|e| e.label == ann.label && e.cofactor_class == ann.cofactor_class)
                {
                    merge_chain_ids_sorted(&mut entry.chain_ids, &absorbed_ids);
                    entry.bayesian_posterior = absorbed_post;
                }
            }
        } else if ann.provenance == cofactors[existing_idx].provenance {
            cofactors[existing_idx].binding_span = merge_overlapping_binding_spans(
                cofactors[existing_idx].binding_span,
                ann.binding_span,
            );
        }
        return;
    }
    let Some(group) = group_opt else {
        cofactors.push(ann);
        return;
    };
    let mut had_higher = false;
    for e in cofactors.iter_mut() {
        if e.provenance > ann.provenance
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        {
            merge_chain_ids_sorted(&mut e.chain_ids, &ann.chain_ids);
            e.bayesian_posterior =
                merge_cofactor_bayesian_posterior(e.bayesian_posterior, ann.bayesian_posterior);
            had_higher = true;
        }
    }
    if had_higher {
        return;
    }
    absorb_lower_provenance_group_entries(
        cofactors,
        group,
        ann.provenance,
        &mut ann.chain_ids,
        &mut ann.bayesian_posterior,
    );
    if ann.provenance != crate::dto::CofactorProvenance::PdbHolo
        && let Some(existing) = cofactors.iter_mut().find(|e| {
            e.provenance == ann.provenance
                && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        })
    {
        merge_equal_provenance_cofactor_entry(existing, ann);
        return;
    }
    cofactors.push(ann);
}

/// Maps a validated [`CofactorCode`] into a [`crate::dto::CofactorAnnotationDto`]
/// (`provenance = PdbHolo`, `verified_3d = true`).
#[inline]
#[must_use]
pub(crate) fn annotation_from_verified_3d_code(
    code: CofactorCode,
) -> Option<crate::dto::CofactorAnnotationDto> {
    annotation_from_verified_3d_entry(VerifiedHoloCofactor {
        code,
        binding_span: None,
        bayesian_posterior: None,
    })
}

/// Maps a localized [`VerifiedHoloCofactor`] into a [`crate::dto::CofactorAnnotationDto`]
/// preserving its 3D coordinating pocket `binding_span` (`P1-5`).
#[inline]
#[must_use]
pub(crate) fn annotation_from_verified_3d_entry(
    entry: VerifiedHoloCofactor,
) -> Option<crate::dto::CofactorAnnotationDto> {
    let cofactor_class = entry.code.classify_cofactor()?;
    let provenance = crate::dto::CofactorProvenance::PdbHolo;
    Some(crate::dto::CofactorAnnotationDto {
        label: entry.code.as_str().to_owned(),
        cofactor_class,
        provenance,
        verified_3d: provenance.is_verified_3d(),
        binding_span: entry.binding_span,
        chain_ids: Vec::new(),
        bayesian_posterior: entry.bayesian_posterior,
    })
}

/// Classifies a sequence/UniProt cofactor hint string into a [`crate::dto::CofactorAnnotationDto`]
/// with explicit [`crate::dto::CofactorProvenance`] (`verified_3d` strictly derived from `provenance`).
#[inline]
#[must_use]
pub(crate) fn annotation_from_cofactor_hint(
    hint: &str,
    provenance: crate::dto::CofactorProvenance,
) -> crate::dto::CofactorAnnotationDto {
    let cofactor_class: CofactorClass = pvault_core::types::classify_cofactor_hint(hint);
    crate::dto::CofactorAnnotationDto {
        label: hint.to_owned(),
        cofactor_class,
        provenance,
        verified_3d: provenance.is_verified_3d(),
        binding_span: None,
        chain_ids: Vec::new(),
        bayesian_posterior: None,
    }
}

#[cfg(test)]
mod commit6_bayesian_holo_gate_tests {
    use super::*;

    #[test]
    fn partial_bayesian_pruning_clears_rejected_metal_cluster_and_preserves_retained_pocket() {
        // Two spatial clusters: cluster 0 = HEM (retained), cluster 1 = ZN (pruned under
        // low-identity apo-refuted gate). Re-evaluating cluster flags strictly on the retained
        // subset must clear cluster 1's `validated_cluster_flags` and `validated_metal_cluster_flags`
        // so neither `cofactor_pocket_mask` nor `propagated_metal_cys_construct_indices` leaks ZN.
        let hem = CofactorCode::from_ascii_const(b"HEM");
        let zn = CofactorCode::from_ascii_const(b"ZN");
        let bio_cofactors = [hem, zn];

        let hem_profile = ClusterResidueProfile {
            template_cluster_size: 4,
            metal_summary: pvault_3d::MetalShellGeometrySummary::default(),
            query_heme_axials: 1,
            mapped_count: 4,
            exact_query_matches: 4,
            has_pocket_gtpase_motif: false,
            has_unpaired_template_cys: false,
            binding_span: pvault_core::types::ConstructSpan1::from_raw_1based(10, 40),
        };
        let zn_profile = ClusterResidueProfile {
            template_cluster_size: 4,
            metal_summary: pvault_3d::MetalShellGeometrySummary {
                template_transition_donors: 4,
                query_transition_donors: 4,
                template_soft_ch_donors: 4,
                query_soft_ch_donors: 4,
                compact_shells: pvault_3d::CompactShellFlags::EMPTY.with_transition(true),
                ..pvault_3d::MetalShellGeometrySummary::default()
            },
            query_heme_axials: 0,
            mapped_count: 4,
            exact_query_matches: 4,
            has_pocket_gtpase_motif: false,
            has_unpaired_template_cys: true,
            binding_span: pvault_core::types::ConstructSpan1::from_raw_1based(80, 100),
        };
        let profiles = [hem_profile, zn_profile];
        let mut eval = evaluate_cofactors_against_clusters(
            &bio_cofactors,
            &profiles,
            true,
            GshRedoxGuard::default(),
        );
        assert_eq!(eval.verified_cofactors, vec![hem, zn]);
        assert_eq!(eval.validated_cluster_flags, vec![true, true]);
        assert_eq!(eval.validated_metal_cluster_flags, vec![false, true]);

        // Re-run on retained subset `[hem]` (simulating Bayesian pruning of `zn`):
        let retained_only =
            evaluate_cofactors_against_clusters(&[hem], &profiles, true, GshRedoxGuard::default());
        assert_eq!(retained_only.verified_cofactors, vec![hem]);
        assert_eq!(retained_only.validated_cluster_flags, vec![true, false]);
        assert_eq!(
            retained_only.validated_metal_cluster_flags,
            vec![false, false]
        );
        eval = retained_only;
        assert_eq!(eval.verified_cofactor_spans.len(), 1);
        assert_eq!(eval.verified_cofactor_spans[0].code, hem);
    }

    #[test]
    fn crit01_donor_shell_grades_and_organic_neutrality() {
        use pvault_core::biophysics::ApoDonorShellGeometryGrade;

        let hem = CofactorCode::from_ascii_const(b"HEM");
        let fad = CofactorCode::from_ascii_const(b"FAD");
        let zn = CofactorCode::from_ascii_const(b"ZN");

        let organic_profile = ClusterResidueProfile {
            template_cluster_size: 4,
            metal_summary: pvault_3d::MetalShellGeometrySummary::default(),
            query_heme_axials: 1,
            mapped_count: 4,
            exact_query_matches: 4,
            has_pocket_gtpase_motif: false,
            has_unpaired_template_cys: false,
            binding_span: pvault_core::types::ConstructSpan1::from_raw_1based(10, 40),
        };
        let zn4_profile = ClusterResidueProfile {
            template_cluster_size: 4,
            metal_summary: pvault_3d::MetalShellGeometrySummary {
                template_transition_donors: 4,
                query_transition_donors: 4,
                template_soft_ch_donors: 4,
                query_soft_ch_donors: 4,
                compact_shells: pvault_3d::CompactShellFlags::EMPTY.with_transition(true),
                ..pvault_3d::MetalShellGeometrySummary::default()
            },
            query_heme_axials: 0,
            mapped_count: 4,
            exact_query_matches: 4,
            has_pocket_gtpase_motif: false,
            has_unpaired_template_cys: true,
            binding_span: pvault_core::types::ConstructSpan1::from_raw_1based(80, 100),
        };
        let eval_4 = evaluate_cofactors_against_clusters(
            &[fad, hem, zn],
            &[organic_profile, zn4_profile],
            false,
            GshRedoxGuard::default(),
        );
        let grade_of = |eval: &EvaluatedClusterFlags, code: CofactorCode| {
            eval.verified_donor_shell_grades
                .iter()
                .find(|&&(c, _)| c == code)
                .map(|&(_, g)| g)
        };
        assert_eq!(
            grade_of(&eval_4, fad),
            Some(ApoDonorShellGeometryGrade::Unavailable)
        );
        assert_eq!(
            grade_of(&eval_4, hem),
            Some(ApoDonorShellGeometryGrade::Unavailable)
        );
        assert_eq!(
            grade_of(&eval_4, zn),
            Some(ApoDonorShellGeometryGrade::CanonicalVetted)
        );

        let zn3_profile = ClusterResidueProfile {
            template_cluster_size: 3,
            metal_summary: pvault_3d::MetalShellGeometrySummary {
                template_transition_donors: 3,
                query_transition_donors: 3,
                template_soft_ch_donors: 3,
                query_soft_ch_donors: 3,
                compact_shells: pvault_3d::CompactShellFlags::EMPTY.with_transition(true),
                ..pvault_3d::MetalShellGeometrySummary::default()
            },
            query_heme_axials: 0,
            mapped_count: 3,
            exact_query_matches: 3,
            has_pocket_gtpase_motif: false,
            has_unpaired_template_cys: true,
            binding_span: pvault_core::types::ConstructSpan1::from_raw_1based(80, 100),
        };
        let eval_3 = evaluate_cofactors_against_clusters(
            &[zn],
            &[zn3_profile],
            false,
            GshRedoxGuard::default(),
        );
        assert_eq!(
            grade_of(&eval_3, zn),
            Some(ApoDonorShellGeometryGrade::PartialCoordination)
        );
    }

    #[test]
    fn crit01_posterior_metal_vs_organic_evidence_terms() {
        use pvault_core::biophysics::{
            ApoDonorShellGeometryGrade, BayesianDecisionTier, EvidenceTermKind,
        };

        let (zn_holo, _, _) = evaluate_single_cofactor_bayesian_posterior(
            ApoDonorShellGeometryGrade::CanonicalVetted,
            None,
            100.0,
            1,
            1,
            false,
        );
        assert_eq!(zn_holo.tier, BayesianDecisionTier::ConfidentPositive);
        assert!(zn_holo.p_cofactor > 0.90);
        assert!(
            zn_holo
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::ApoDonorShell3dGeometry)
        );

        let (fad_holo, _, _) = evaluate_single_cofactor_bayesian_posterior(
            ApoDonorShellGeometryGrade::Unavailable,
            None,
            100.0,
            2,
            2,
            false,
        );
        assert!(
            !fad_holo
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::ApoDonorShell3dGeometry),
            "Organic ligand FAD must never receive a spurious ApoDonorShell3dGeometry LLR term"
        );
    }

    #[test]
    fn crit01_bayesian_apo_rejection_and_occupancy_calibration() {
        use pvault_core::biophysics::{
            ApoDonorShellGeometryGrade, BayesianDecisionTier, CHOW_CONFIDENT_NEGATIVE_MAX,
        };

        // Strong experimental apo consensus (< 10% occupancy) rejects BOTH CanonicalVetted
        // metals and organic ligands strictly below CHOW_CONFIDENT_NEGATIVE_MAX (0.20).
        for (holo_hits, total_entries, id_pct) in [
            (0u16, 10u16, 100.0f32),
            (1, 11, 100.0),
            (2, 21, 100.0),
            (3, 31, 100.0),
            (9, 100, 100.0),
            (1, 1001, 100.0),
            (1, 11, 85.0),
        ] {
            let (metal_post, _, _) = evaluate_single_cofactor_bayesian_posterior(
                ApoDonorShellGeometryGrade::CanonicalVetted,
                None,
                id_pct,
                holo_hits,
                total_entries,
                true,
            );
            assert_eq!(
                metal_post.tier,
                BayesianDecisionTier::ConfidentNegative,
                "Strong apo consensus ({holo_hits}/{total_entries} @ {id_pct}%) must reject metal transfer, got p={:.4}",
                metal_post.p_cofactor
            );
            assert!(metal_post.p_cofactor <= CHOW_CONFIDENT_NEGATIVE_MAX);

            let (org_post, _, _) = evaluate_single_cofactor_bayesian_posterior(
                ApoDonorShellGeometryGrade::Unavailable,
                None,
                id_pct,
                holo_hits,
                total_entries,
                true,
            );
            assert_eq!(
                org_post.tier,
                BayesianDecisionTier::ConfidentNegative,
                "Strong apo consensus ({holo_hits}/{total_entries} @ {id_pct}%) must reject organic transfer, got p={:.4}",
                org_post.p_cofactor
            );
        }

        // All >= 10% INV-W2B-HOLO-CONSENSUS-1 regimes are preserved (never falsely ConfidentNegative).
        for (holo_hits, total_entries, id_pct) in [
            (1u16, 2u16, 85.0f32),
            (1, 3, 85.0),
            (1, 9, 85.0),
            (1, 10, 85.0),
            (2, 15, 100.0),
            (2, 20, 100.0),
            (3, 15, 100.0),
            (10, 100, 100.0),
        ] {
            let (org_ok, _, _) = evaluate_single_cofactor_bayesian_posterior(
                ApoDonorShellGeometryGrade::Unavailable,
                None,
                id_pct,
                holo_hits,
                total_entries,
                true,
            );
            assert_ne!(
                org_ok.tier,
                BayesianDecisionTier::ConfidentNegative,
                "Valid >=10% occupancy organic regime ({holo_hits}/{total_entries} @ {id_pct}%) must survive, got p={:.4}",
                org_ok.p_cofactor
            );
        }
    }

    #[test]
    fn crit01_pfam_eb_span_scoping_and_direct_inhibitor_exemption() {
        use pvault_core::biophysics::{
            ApoDonorShellGeometryGrade, BayesianDecisionTier, EvidenceTermKind,
        };

        let fad = CofactorCode::from_ascii_const(b"FAD");
        let zn = CofactorCode::from_ascii_const(b"ZN");
        let mg = CofactorCode::from_ascii_const(b"MG");
        let mn = CofactorCode::from_ascii_const(b"MN");
        let sti = CofactorCode::from_ascii_const(b"STI");

        let mg_mn_pfam = pvault_core::types::PFAM_OBLIGATE_COFACTOR_FAMILIES
            .iter()
            .find(|f| f.label.contains('/') && f.label.to_ascii_lowercase().contains("mg2+"))
            .expect("Mg2+ / Mn2+ obligate Pfam family");
        let flavin_pfam = pvault_core::types::PFAM_OBLIGATE_COFACTOR_FAMILIES
            .iter()
            .find(|f| f.label.to_ascii_lowercase().contains("flavin") || f.label == "FAD")
            .expect("Flavin obligate Pfam family");
        let pfam_priors = [
            PfamEbSpanPrior {
                canonical_span: Some(CanonicalDomainSpan { start: 0, len: 100 }),
                cofactor: mg_mn_pfam,
            },
            PfamEbSpanPrior {
                canonical_span: Some(CanonicalDomainSpan {
                    start: 200,
                    len: 100,
                }),
                cofactor: flavin_pfam,
            },
        ];
        let dom_a = CanonicalDomainSpan { start: 10, len: 80 };
        let dom_b = CanonicalDomainSpan {
            start: 210,
            len: 80,
        };
        assert!(lookup_pfam_eb_prior_for_code(mg, &pfam_priors, dom_a, true).is_some());
        assert!(lookup_pfam_eb_prior_for_code(mn, &pfam_priors, dom_a, true).is_some());
        assert!(lookup_pfam_eb_prior_for_code(mg, &pfam_priors, dom_b, true).is_none());
        assert!(lookup_pfam_eb_prior_for_code(zn, &pfam_priors, dom_a, true).is_none());
        assert!(lookup_pfam_eb_prior_for_code(fad, &pfam_priors, dom_a, true).is_none());
        assert!(lookup_pfam_eb_prior_for_code(fad, &pfam_priors, dom_b, true).is_some());

        let (mg_pfam_rescued, _, _) = evaluate_single_cofactor_bayesian_posterior(
            ApoDonorShellGeometryGrade::CanonicalVetted,
            Some(0.90),
            100.0,
            1,
            11,
            true,
        );
        assert_eq!(
            mg_pfam_rescued.tier,
            BayesianDecisionTier::ConfidentPositive
        );
        assert!(
            mg_pfam_rescued
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::PfamEmpiricalBayesPrior)
        );

        // Direct-primary SmallMoleculeLigandOrInhibitor (STI) is exempt from Bayesian apo eviction.
        let mut cache = AccessionHoloConsensusCache::new(None, None);
        let mut gate = BayesianHoloGate {
            p3d_opt: None,
            query_span: dom_a,
            has_canonical_query_span: true,
            is_primary_apo_exp: true,
            pfam_eb_cofactors: &[],
            consensus_cache: &mut cache,
        };
        let direct_sti =
            filter_codes_by_bayesian_cofactor_posterior(&[sti], &[], false, 100.0, &mut gate);
        assert_eq!(direct_sti, vec![(sti, None)]);
    }

    #[test]
    fn crit01_o2_labile_fes_cluster_zero_holo_hits_emits_zero_apo_evidence() {
        use pvault_core::biophysics::{
            ApoDonorShellGeometryGrade, BayesianDecisionTier, EvidenceTermKind,
        };

        let sf4 = CofactorCode::from_ascii_const(b"SF4");
        let (sf4_post, sf4_h, sf4_eff_total) = evaluate_single_cofactor_bayesian_posterior(
            ApoDonorShellGeometryGrade::CanonicalVetted,
            None,
            100.0,
            0,
            0,
            false,
        );
        assert_eq!((sf4_h, sf4_eff_total), (1, 1));
        assert_eq!(sf4_post.tier, BayesianDecisionTier::ConfidentPositive);
        assert!(
            !sf4_post
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::ExperimentalApoNegativeEvidence),
            "O2-labile SF4 with holo_hits == 0 must never emit a phantom ExperimentalApoNegativeEvidence term"
        );

        let mut cache = AccessionHoloConsensusCache::new(None, None);
        let mut gate = BayesianHoloGate {
            p3d_opt: None,
            query_span: CanonicalDomainSpan { start: 0, len: 100 },
            has_canonical_query_span: true,
            is_primary_apo_exp: true,
            pfam_eb_cofactors: &[],
            consensus_cache: &mut cache,
        };
        let kept_sf4 = filter_codes_by_bayesian_cofactor_posterior(
            &[sf4],
            &[(sf4, ApoDonorShellGeometryGrade::CanonicalVetted)],
            true,
            100.0,
            &mut gate,
        );
        assert_eq!(kept_sf4.len(), 1);
        let sf4_gate_post = kept_sf4[0].1.expect("SF4 posterior");
        assert!(
            !sf4_gate_post
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::ExperimentalApoNegativeEvidence),
            "SF4 filtered through gate with is_primary_apo_exp=true must emit zero apo negative evidence"
        );
    }
}
