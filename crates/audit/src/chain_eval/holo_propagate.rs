//! Zero-Copy `PV3DCOF2` Per-Ligand Holo Cofactor Validation, First-Principles Crystal-Salt
//! Metal Vetting (`RW-7`), 3-Cys `[4Fe-4S]` Recovery (`RW-3`), & `pdb100` Propagation Guards
//! (`pvault_audit::chain_eval::holo_propagate`).
//!
//! Consumes `.p3d` Section 4 `PV3DCOF2` per-ligand `(CofactorCode, RawLigandChemistryDesc,
//! &[u16])` entries directly (`INV-W2A-ZERO-COPY-1`..`INV-W2A-COLLAPSE-HYGIENE-6`), enforcing:
//! - Exact per-ligand `binding_span` & pocket isolation (`CAH2` `ZN` vs. `B22`, `RW-7`);
//! - First-principles heavy-atom (`<= 2.8 Å`, Harding 2004/2006) crystal-salt metal valence gating
//!   and valence-/overlap-filtered cross-PDB `>= 10%` monoatomic metal occupancy consensus;
//! - Canonical 3-Cys/4-Cys `[4Fe-4S]` recovery (`PF00330` Aconitase / `PF04055` Radical SAM,
//!   Beinert et al. 1996, Sofia et al. 2001) on apo AFDB primaries via conserved `>= 50%` ID,
//!   `>= 80%` cov experimental PDB hits (`RW-3`).

use super::frames::{
    expand_bool_mask_at_offset, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_chain_with_table,
    is_unmodeled_or_low_complexity_p3d_template, shift_usize_indices_at_offset,
};
use crate::projection::AtomConstructProjection;
use pvault_3d::math::dist_sq;
use pvault_core::biophysics::{ApoDonorShellGeometryGrade, CofactorBayesianPosterior};
pub(crate) use pvault_core::types::CanonicalCofactorGroup;
use pvault_core::types::{
    CofactorClass, CofactorCode, Construct, ConstructSpan1, FrameMask, LIGAND_MIN_DIST_UNKNOWN,
    LigandContactEntry, P3dChainId, RawLigandChemistryDesc, RawRefSeqSegment, Residue, SeqId,
    StructureSource,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{P3dPinnedIndexView, P3dStructuralSearchHitDto, StructureVaultReader};
use std::borrow::Cow;
use std::marker::PhantomData;

pub(super) const HOLO_PROPAGATION_MIN_PCT_ID: u8 = 85;
const MAX_HOLO_PROPAGATION_SCAN_HITS: usize = 12;
const HOLO_CONSENSUS_MIN_EXP_ENTRIES: usize = 10;
const HOLO_CONSENSUS_MIN_OCCUPANCY_PCT: usize = 10;

const FES_HOMOLOG_MIN_PCT_ID: u8 = 50;
const FES_HOMOLOG_MIN_COV_QUERY: u8 = 80;
const COMPACT_METAL_SHELL_CB_MAX_SQ: f32 = 10.50 * 10.50;
const ALKALINE_BURIAL_CA_RADIUS_SQ: f32 = 10.0 * 10.0;
/// Conservative AABB prune threshold absorbing up to 2 ULPs (~1.53e-5 at 100.0) of rounding
/// difference between non-FMA `CaBlockAabb::min_dist_sq_to_point` and FMA `pvault_3d::math::dist_sq`
/// so block pruning is a mathematically sound 0-ULP lower bound on `dist_sq <= 100.0`
/// (`INV-L9-CABLOCK-EXACT-3`, matching `MPNN_CROP_AABB_PRUNE_SQ_A2`).
const ALKALINE_BURIAL_CA_AABB_PRUNE_SQ: f32 = ALKALINE_BURIAL_CA_RADIUS_SQ + 1e-3;
const CRYSTALLOGRAPHIC_BUFFER_SUGAR_CCD_CODES: [CofactorCode; 2] = [
    CofactorCode::from_ascii_const(b"FRU"),
    CofactorCode::from_ascii_const(b"TRE"),
];
const FES_3CYS_CODES: [CofactorCode; 2] = [
    CofactorCode::from_ascii_const(b"F3S"),
    CofactorCode::from_ascii_const(b"SF4"),
];

/// Verbatim experimental PDB holo occupancy `(k, N)` across mapped homologous experimental PDB
/// entries (`INV-4`). Strictly 4 bytes (`Copy`, zero-allocation).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PdbHoloOccupancy {
    pub(crate) holo_entries: u16,
    pub(crate) total_entries: u16,
}

const _: () = assert!(core::mem::size_of::<PdbHoloOccupancy>() == 4);

impl PdbHoloOccupancy {
    /// Returns `true` iff `1 <= k <= N` (well-formed non-zero occupancy observation).
    #[inline]
    #[must_use]
    const fn is_valid(self) -> bool {
        self.holo_entries >= 1 && self.holo_entries <= self.total_entries
    }

    /// Strict display guard (`INV-4`): surfaces `"{label} ({k}/{N} PDB)"` in prose strictly when
    /// `1 <= k <= N && N >= 2`, never printing `0/N PDB` or `1/1 PDB`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_displayable_ratio(self) -> bool {
        self.holo_entries >= 1 && self.total_entries >= 2 && self.holo_entries <= self.total_entries
    }

    /// Overflow-free widened `u32` check for verbatim `k / N >= 10%` (admitting when `N < 10`).
    #[inline]
    #[must_use]
    pub(crate) const fn meets_floor(self) -> bool {
        consensus_occupancy_meets_floor(self.total_entries as usize, self.holo_entries as usize)
    }

    /// Strict commutative/associative exact-rational total order (`INV-4`):
    /// valid (`1 <= k <= N`) beats invalid; among valid, higher exact rational `k / N` via
    /// widened `u32` cross-multiplication (`k1 * N2` vs `k2 * N1`), tie-break larger `N`, then
    /// larger `k`.
    #[inline]
    #[must_use]
    const fn is_strictly_better_than(self, other: Self) -> bool {
        match (self.is_valid(), other.is_valid()) {
            (true, false) => true,
            (false, _) => false,
            (true, true) => {
                let lhs = (self.holo_entries as u32) * (other.total_entries as u32);
                let rhs = (other.holo_entries as u32) * (self.total_entries as u32);
                lhs > rhs
                    || (lhs == rhs
                        && (self.total_entries > other.total_entries
                            || (self.total_entries == other.total_entries
                                && self.holo_entries > other.holo_entries)))
            }
        }
    }
}

/// Permutation-invariant commutative/associative merge for [`PdbHoloOccupancy`] (`INV-4`).
#[inline]
#[must_use]
pub(crate) const fn merge_pdb_holo_occupancy(
    a: Option<PdbHoloOccupancy>,
    b: Option<PdbHoloOccupancy>,
) -> Option<PdbHoloOccupancy> {
    let a_valid = match a {
        Some(oa) if oa.is_valid() => Some(oa),
        _ => None,
    };
    let b_valid = match b {
        Some(ob) if ob.is_valid() => Some(ob),
        _ => None,
    };
    match (a_valid, b_valid) {
        (Some(oa), Some(ob)) => {
            if ob.is_strictly_better_than(oa) {
                Some(ob)
            } else {
                Some(oa)
            }
        }
        (Some(oa), None) => Some(oa),
        (None, Some(ob)) => Some(ob),
        (None, None) => None,
    }
}

#[inline]
const fn is_occupancy_strictly_better(
    cand: Option<PdbHoloOccupancy>,
    cur: Option<PdbHoloOccupancy>,
) -> bool {
    match (cand, cur) {
        (Some(ob), Some(oa)) => ob.is_strictly_better_than(oa),
        (Some(ob), None) => ob.is_valid(),
        (None, _) => false,
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedHoloCofactor {
    pub(crate) code: CofactorCode,
    pub(crate) binding_span: Option<ConstructSpan1>,
    pub(crate) pdb_holo_occupancy: Option<PdbHoloOccupancy>,
}

#[inline]
fn is_posterior_strictly_better(
    cand: Option<CofactorBayesianPosterior>,
    cur: Option<CofactorBayesianPosterior>,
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

#[inline]
#[must_use]
fn merge_cofactor_bayesian_posterior(
    a: Option<CofactorBayesianPosterior>,
    b: Option<CofactorBayesianPosterior>,
) -> Option<CofactorBayesianPosterior> {
    if is_posterior_strictly_better(b, a) {
        b
    } else {
        a
    }
}

#[inline]
const fn span_tiebreak_key(span: Option<ConstructSpan1>) -> (u8, u16, u16) {
    match span {
        Some(sp) => (0, sp.start_1based(), sp.end_1based()),
        None => (1, u16::MAX, u16::MAX),
    }
}

fn merge_verified_entry_into(dst: &mut VerifiedHoloCofactor, cand: VerifiedHoloCofactor) {
    let prefer = is_occupancy_strictly_better(cand.pdb_holo_occupancy, dst.pdb_holo_occupancy)
        || (dst.pdb_holo_occupancy == cand.pdb_holo_occupancy
            && span_tiebreak_key(cand.binding_span) < span_tiebreak_key(dst.binding_span));
    if prefer {
        dst.binding_span = cand.binding_span;
    }
    dst.pdb_holo_occupancy =
        merge_pdb_holo_occupancy(dst.pdb_holo_occupancy, cand.pdb_holo_occupancy);
}

pub(crate) fn upsert_verified_holo_cofactor_span(
    dst: &mut Vec<VerifiedHoloCofactor>,
    entry: VerifiedHoloCofactor,
) {
    if let Some(existing) = dst.iter_mut().find(|e| e.code == entry.code) {
        merge_verified_entry_into(existing, entry);
    } else {
        dst.push(entry);
    }
}

pub(crate) fn sort_and_dedup_verified_holo_cofactors(spans: &mut Vec<VerifiedHoloCofactor>) {
    spans.sort_unstable_by_key(|e| (e.code, span_tiebreak_key(e.binding_span)));
    let mut write = 0usize;
    for read in 0..spans.len() {
        let cur = spans[read];
        if write > 0 && spans[write - 1].code == cur.code {
            merge_verified_entry_into(&mut spans[write - 1], cur);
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
            ConstructSpan1::from_raw_1based(
                u16::try_from(s1).unwrap_or(u16::MAX),
                u16::try_from(e1).unwrap_or(u16::MAX),
            )
        });
        Self {
            binding_span,
            ..self
        }
    }

    #[must_use]
    pub(crate) fn project_with_map(
        self,
        map: &crate::structural_model::DomainResidueMap,
        max_len: usize,
    ) -> Vec<Self> {
        let Some(local_span) = self.binding_span else {
            return vec![self];
        };
        let projected = map.project_local_span_to_construct_segments(local_span, max_len);
        if projected.is_empty() {
            return vec![Self {
                binding_span: None,
                ..self
            }];
        }
        projected
            .into_iter()
            .map(|sp| Self {
                binding_span: Some(sp),
                ..self
            })
            .collect()
    }
}

/// Zero-sized coordinate-space marker for vetted cofactor contacts in construct space.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConstructContactSpace;

/// Zero-sized coordinate-space marker for vetted cofactor contacts in primary `.p3d` atom space.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrimaryAtomContactSpace;

/// Zero-cost phantom-typed sorted/deduplicated `u16` contact slice preventing construct/atom mixups.
#[repr(transparent)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SortedU16Contacts<'a, Space>(&'a [u16], PhantomData<fn() -> Space>);

impl<Space> Copy for SortedU16Contacts<'_, Space> {}

impl<Space> Clone for SortedU16Contacts<'_, Space> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Space> Default for SortedU16Contacts<'_, Space> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<'a, Space> SortedU16Contacts<'a, Space> {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(&[], PhantomData)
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

/// Owned sorted/deduplicated `u16` contact buffer tagged by coordinate `Space`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SortedU16ContactsBuf<Space>(Vec<u16>, PhantomData<fn() -> Space>);

impl<Space> Clone for SortedU16ContactsBuf<Space> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<Space> Default for SortedU16ContactsBuf<Space> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<Space> SortedU16ContactsBuf<Space> {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self(Vec::new(), PhantomData)
    }

    fn from_unsorted(mut raw: Vec<u16>) -> Self {
        raw.sort_unstable();
        raw.dedup();
        Self(raw, PhantomData)
    }

    fn extend_merge(&mut self, other: &Self) {
        if !other.0.is_empty() {
            self.0.extend_from_slice(&other.0);
            self.0.sort_unstable();
            self.0.dedup();
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_ref(&self) -> SortedU16Contacts<'_, Space> {
        SortedU16Contacts(&self.0, PhantomData)
    }
}

impl SortedU16ContactsBuf<ConstructContactSpace> {
    #[inline]
    #[must_use]
    pub(crate) fn shift_by(&self, offset0: usize, max_len: usize) -> Self {
        if self.0.is_empty()
            || (offset0 == 0 && self.0.last().is_none_or(|&p| usize::from(p) < max_len))
        {
            return self.clone();
        }
        Self(
            self.0
                .iter()
                .filter_map(|&p| {
                    let q = usize::from(p).checked_add(offset0)?;
                    (q < max_len).then(|| u16::try_from(q).ok()).flatten()
                })
                .collect(),
            PhantomData,
        )
    }

    #[must_use]
    pub(crate) fn project_with_map(
        &self,
        map: &crate::structural_model::DomainResidueMap,
        max_len: usize,
    ) -> Self {
        if self.0.is_empty() {
            Self::empty()
        } else {
            Self(
                map.project_local_contacts_to_construct(&self.0, max_len),
                PhantomData,
            )
        }
    }

    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.extend_merge(other);
    }
}

pub(crate) type VettedCofactorContacts<'a> = SortedU16Contacts<'a, ConstructContactSpace>;
pub(crate) type VettedCofactorContactsBuf = SortedU16ContactsBuf<ConstructContactSpace>;
pub(crate) type VettedPrimaryAtomContacts<'a> = SortedU16Contacts<'a, PrimaryAtomContactSpace>;
pub(crate) type VettedPrimaryAtomContactsBuf = SortedU16ContactsBuf<PrimaryAtomContactSpace>;

#[derive(Clone, Debug, Default)]
pub(crate) struct ValidatedHoloCofactorResult {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    pub(crate) verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) cofactor_pocket_mask: FrameMask<Construct>,
    pub(crate) propagated_metal_cys_construct_indices: Vec<usize>,
    pub(crate) vetted_construct_contacts: VettedCofactorContactsBuf,
    pub(crate) vetted_primary_atom_contacts: VettedPrimaryAtomContactsBuf,
    pub(crate) direct_primary_verified_cofactors: Vec<CofactorCode>,
}

impl ValidatedHoloCofactorResult {
    #[inline]
    #[must_use]
    pub(crate) fn empty(len: usize) -> Self {
        Self {
            cofactor_pocket_mask: FrameMask::falses(len),
            ..Self::default()
        }
    }

    /// Rebases construct-frame fields from cargo coordinates into an enclosing `eval_len` frame
    /// at 0-based offset `cargo_offset0` (no-op when `cargo_offset0 == 0` and lengths match).
    #[must_use]
    pub(crate) fn into_eval_frame(mut self, cargo_offset0: usize, eval_len: usize) -> Self {
        if cargo_offset0 == 0 && self.cofactor_pocket_mask.len() == eval_len {
            return self;
        }
        self.cofactor_pocket_mask = FrameMask::from_vec(expand_bool_mask_at_offset(
            self.cofactor_pocket_mask.as_bool_slice(),
            cargo_offset0,
            eval_len,
        ));
        self.propagated_metal_cys_construct_indices = shift_usize_indices_at_offset(
            &self.propagated_metal_cys_construct_indices,
            cargo_offset0,
            eval_len,
        );
        self.verified_cofactor_spans = self
            .verified_cofactor_spans
            .into_iter()
            .map(|e| e.shift_by(cargo_offset0, eval_len))
            .collect();
        self.vetted_construct_contacts = self
            .vetted_construct_contacts
            .shift_by(cargo_offset0, eval_len);
        self
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SecretoryRedoxContext {
    #[default]
    ReducingIntracellular = 1,
    OxidizingSecretory = 2,
}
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

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GshExperimentalOccupancy {
    #[default]
    UnverifiableOrRecurrent = 1,
    SparseObserved = 2,
}
const _: () = assert!(core::mem::size_of::<Option<GshExperimentalOccupancy>>() == 1);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GshRedoxGuard {
    pub(crate) redox_ctx: SecretoryRedoxContext,
    pub(crate) occupancy: GshExperimentalOccupancy,
}

impl GshRedoxGuard {
    #[inline]
    #[must_use]
    const fn should_reject_unpaired_cys_gsh(self) -> bool {
        matches!(self.redox_ctx, SecretoryRedoxContext::OxidizingSecretory)
            && matches!(self.occupancy, GshExperimentalOccupancy::SparseObserved)
    }
}

// =============================================================================
// Closed Domain ADTs & Zero-Copy PV3DCOF2 Site Resolution
// =============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MetalValenceDecision {
    VerifiedHeavyAtom = 1,
    VerifiedFeS3Cys = 2,
    CoAssistedHeavyAtom = 3,
    SyntheticFallbackDefer = 4,
    RejectedCrystalSalt = 5,
}
const _: () = assert!(core::mem::size_of::<Option<MetalValenceDecision>>() == 1);

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HoloPropagationTrack {
    StandardHighId = 1,
    ConservedFeSClusterHomolog = 2,
}
const _: () = assert!(core::mem::size_of::<Option<HoloPropagationTrack>>() == 1);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ConsensusEntryPredicate {
    GatedKey(ConsensusCofactorKey),
    ExactOrGroup {
        code: CofactorCode,
        group: Option<CanonicalCofactorGroup>,
    },
    GshOnly,
}

struct ResolvedLigandSite<'a> {
    code: CofactorCode,
    chemistry: RawLigandChemistryDesc,
    atoms: Cow<'a, [u16]>,
    originally_empty_contacts: bool,
}

#[inline]
#[must_use]
pub(crate) fn is_crystallographic_buffer_sugar(code: CofactorCode) -> bool {
    CRYSTALLOGRAPHIC_BUFFER_SUGAR_CCD_CODES
        .binary_search(&code)
        .is_ok()
}

#[inline]
fn is_excluded_glycan_or_buffer_sugar(code: CofactorCode) -> bool {
    code.is_covalent_glycan_monosaccharide() || is_crystallographic_buffer_sugar(code)
}

#[inline]
fn is_colocalized_molybdopterin_mo_center(code: CofactorCode) -> bool {
    code.as_str() == "6MO"
}

#[inline]
fn is_organic_non_heme_cofactor(code: CofactorCode) -> bool {
    code.classify_cofactor().is_some()
        && !is_excluded_glycan_or_buffer_sugar(code)
        && !is_colocalized_molybdopterin_mo_center(code)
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

#[inline]
fn sorted_u16_slices_intersect(a: &[u16], b: &[u16]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

/// Shared zero-copy `PV3DCOF2` heavy-atom monoatomic metal valence predicate used identically by
/// `AccessionHoloConsensusCache` and `StandardHighId` prefilters (`INV-W2A-CRYSTAL-SALT-METAL-3`).
fn metal_entry_qualifies_with_lazy_co_assist(
    code: CofactorCode,
    chem: RawLigandChemistryDesc,
    check_organic_co_assist: impl FnOnce() -> bool,
) -> bool {
    if !code.is_structural_transition_metal() && !code.is_catalytic_alkaline_earth_cation() {
        return true;
    }
    if classify_metal_valence(code, chem, false) != MetalValenceDecision::RejectedCrystalSalt {
        return true;
    }
    if !code.is_catalytic_alkaline_earth_cation() || chem.donor_atom_count < 1 {
        return false;
    }
    classify_metal_valence(code, chem, check_organic_co_assist())
        != MetalValenceDecision::RejectedCrystalSalt
}

fn p3d_entry_qualifies_metal_valence(
    entry: LigandContactEntry<'_>,
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    chain_idx: usize,
) -> bool {
    metal_entry_qualifies_with_lazy_co_assist(entry.code, entry.chemistry, || {
        soa.chain_ligand_entries_iter(chain_idx).any(|other| {
            is_organic_non_heme_cofactor(other.code)
                && sorted_u16_slices_intersect(entry.contact_positions, other.contact_positions)
        })
    })
}

fn classify_metal_valence(
    code: CofactorCode,
    chem: RawLigandChemistryDesc,
    co_assisted: bool,
) -> MetalValenceDecision {
    if chem.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
        return MetalValenceDecision::SyntheticFallbackDefer;
    }
    if matches!(code.as_str(), "SF4" | "F3S") && chem.cys_donors >= 3 {
        return MetalValenceDecision::VerifiedFeS3Cys;
    }
    let primary_sc = chem.cys_donors.saturating_add(chem.his_asp_glu_donors);
    if code.is_catalytic_alkaline_earth_cation() {
        if chem.donor_atom_count >= 3 && primary_sc >= 2 {
            return MetalValenceDecision::VerifiedHeavyAtom;
        }
        if co_assisted && chem.donor_atom_count >= 1 {
            return MetalValenceDecision::CoAssistedHeavyAtom;
        }
        return MetalValenceDecision::RejectedCrystalSalt;
    }
    if chem.donor_atom_count >= 3 && primary_sc >= 2 {
        MetalValenceDecision::VerifiedHeavyAtom
    } else {
        MetalValenceDecision::RejectedCrystalSalt
    }
}

fn find_slice_start_offset(
    p3d: &StructureVaultReader,
    cid: P3dChainId,
    holo_ctx: &PrecomputedCluster3d,
    full_span_start: u16,
) -> Option<usize> {
    let full_res = p3d.unpack_chain_residues(cid).ok()?;
    let active = holo_ctx.active_3d_residues();
    let slice_len = holo_ctx.atoms0.len();
    if slice_len == 0 || active.len() < slice_len || full_res.len() < slice_len {
        return None;
    }
    let needle = &active[..slice_len];
    let expected_delta = holo_ctx.resolved_3d.span.map_or(0usize, |sp| {
        usize::from(sp.start().get().saturating_sub(full_span_start))
    });
    let raw_flat = &holo_ctx.resolved_3d.cofactor_contact_positions;
    let mut best: Option<(bool, usize, usize)> = None;
    for start in 0..=full_res.len() - slice_len {
        if &full_res[start..start + slice_len] != needle {
            continue;
        }
        let exact_contacts = !raw_flat.is_empty()
            && p3d.chain_ligand_entries_iter(cid).any(|e| {
                e.contact_positions.iter().any(|&pos| {
                    let p = usize::from(pos);
                    p >= start
                        && p < start + slice_len
                        && u16::try_from(p - start)
                            .is_ok_and(|shifted| raw_flat.binary_search(&shifted).is_ok())
                })
            });
        let delta_err = start.abs_diff(expected_delta);
        let rank = (!exact_contacts, delta_err, start);
        if best.is_none_or(|b| rank < b) {
            best = Some(rank);
        }
    }
    best.map(|(_, _, start)| start)
}

fn resolve_ligand_sites<'a>(
    holo_ctx: &'a PrecomputedCluster3d,
    p3d_opt: Option<&'a StructureVaultReader>,
    bio_cofactors: &[CofactorCode],
    proj: &AtomConstructProjection,
) -> Vec<ResolvedLigandSite<'a>> {
    let atoms_len = holo_ctx.atoms0.len();
    let target_acc = (!holo_ctx.resolved_3d.ref_segments.is_empty())
        .then(|| {
            elect_query_aligned_ref_accession(&holo_ctx.resolved_3d.ref_segments, proj, atoms_len)
        })
        .flatten();

    if let Some(p3d) = p3d_opt
        && let Some(sites) =
            try_resolve_p3d_cof2_sites(p3d, holo_ctx, bio_cofactors, target_acc.as_ref())
    {
        return sites;
    }

    // Legacy synthetic fallback strictly for p3d_opt.is_none(), in-memory mutated fixtures, or
    // legacy StructureVaultWriter::add_chain UNKNOWN multi-ligand vaults.
    let mut clusters = pvault_3d::partition_cofactor_contact_clusters(
        &holo_ctx.atoms0,
        &holo_ctx.resolved_3d.cofactor_contact_positions,
    );
    if let Some(acc) = target_acc.as_ref() {
        filter_clusters_to_ref_accession(
            &mut clusters,
            &holo_ctx.resolved_3d.ref_segments,
            acc,
            atoms_len,
        );
    }
    let orig_empty = holo_ctx.resolved_3d.cofactor_contact_positions.is_empty();
    let mut out = Vec::new();
    for &code in bio_cofactors {
        if clusters.is_empty() {
            if orig_empty {
                out.push(ResolvedLigandSite {
                    code,
                    chemistry: RawLigandChemistryDesc::UNKNOWN,
                    atoms: Cow::Borrowed(&[]),
                    originally_empty_contacts: true,
                });
            }
            continue;
        }
        for cl in &clusters {
            let atoms: Vec<u16> = cl.iter().filter_map(|&a| u16::try_from(a).ok()).collect();
            out.push(ResolvedLigandSite {
                code,
                chemistry: RawLigandChemistryDesc::UNKNOWN,
                atoms: Cow::Owned(atoms),
                originally_empty_contacts: false,
            });
        }
    }
    out
}

fn try_resolve_p3d_cof2_sites<'a>(
    p3d: &'a StructureVaultReader,
    holo_ctx: &'a PrecomputedCluster3d,
    bio_cofactors: &[CofactorCode],
    target_acc: Option<&[u8; 16]>,
) -> Option<Vec<ResolvedLigandSite<'a>>> {
    let chain_id = holo_ctx.chain_id();
    let p3d_view = p3d.index_view();
    let chain_entry = p3d_view.chain_entry(chain_id)?;
    let entries: Vec<LigandContactEntry<'a>> = p3d.chain_ligand_entries_iter(chain_id).collect();
    if entries.is_empty() {
        return None;
    }
    if !bio_cofactors
        .iter()
        .all(|c| entries.iter().any(|e| e.code == *c))
    {
        return None;
    }
    let all_unknown_identical = entries.len() > 1
        && entries.iter().all(|e| {
            e.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
                && e.contact_positions == entries[0].contact_positions
        });
    if all_unknown_identical {
        return None;
    }

    let atoms_len = holo_ctx.atoms0.len();
    let full_len = usize::from(chain_entry.span_len);
    let slice_start = match atoms_len.cmp(&full_len) {
        std::cmp::Ordering::Equal => 0usize,
        std::cmp::Ordering::Less => {
            find_slice_start_offset(p3d, chain_id, holo_ctx, chain_entry.span_start)?
        }
        std::cmp::Ordering::Greater => return None,
    };
    let slice_end = slice_start.saturating_add(atoms_len);

    let mut sites = Vec::with_capacity(bio_cofactors.len());
    for entry in entries {
        if !bio_cofactors.contains(&entry.code) {
            continue;
        }
        let originally_empty = entry.contact_positions.is_empty();
        let mut atoms: Cow<'a, [u16]> = if slice_start == 0 && atoms_len == full_len {
            Cow::Borrowed(entry.contact_positions)
        } else {
            let rebased: Vec<u16> = entry
                .contact_positions
                .iter()
                .filter_map(|&pos| {
                    let p = usize::from(pos);
                    (p >= slice_start && p < slice_end)
                        .then(|| u16::try_from(p - slice_start).ok())
                        .flatten()
                })
                .collect();
            Cow::Owned(rebased)
        };
        if !originally_empty && atoms.is_empty() {
            continue;
        }
        if let Some(acc) = target_acc
            && !atoms.is_empty()
        {
            let segs = &holo_ctx.resolved_3d.ref_segments;
            let in_seg: Vec<u16> = atoms
                .iter()
                .copied()
                .filter(|&a| is_atom_in_ref_acc(segs, acc, usize::from(a), atoms_len))
                .collect();
            if in_seg.len().saturating_mul(2) < atoms.len() || in_seg.is_empty() {
                continue;
            }
            if in_seg.len() < atoms.len() {
                atoms = Cow::Owned(in_seg);
            }
        }
        sites.push(ResolvedLigandSite {
            code: entry.code,
            chemistry: entry.chemistry,
            atoms,
            originally_empty_contacts: originally_empty,
        });
    }
    Some(sites)
}

// =============================================================================
// Per-Ligand Evaluation, Coordination Geometry, & Bayesian Gate
// =============================================================================

struct SiteResidueStats {
    template_size: usize,
    metal_summary: pvault_3d::MetalShellGeometrySummary,
    template_non_disulfide_cys: usize,
    query_conserved_non_disulfide_cys: usize,
    query_heme_axials: usize,
    mapped_count: usize,
    exact_query_matches: usize,
    has_pocket_gtpase_motif: bool,
    has_unpaired_template_cys: bool,
    binding_span: Option<ConstructSpan1>,
}

struct SiteEvalEnv<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &'a [Residue],
    template_sg_disulfide_mask: &'a [bool],
    construct_residues: &'a [Residue],
    proj: &'a AtomConstructProjection,
    is_propagated_template: bool,
    gsh_guard: GshRedoxGuard,
    ca_blocks: std::cell::OnceCell<Vec<pvault_3d::state3di::CaBlockAabb>>,
}

impl SiteEvalEnv<'_> {
    #[inline]
    fn ca_blocks_if_large(&self) -> Option<&[pvault_3d::state3di::CaBlockAabb]> {
        if self.atoms0.len() < pvault_3d::state3di::CA_BLOCK_MIN_CHAIN_LEN {
            return None;
        }
        Some(
            self.ca_blocks
                .get_or_init(|| {
                    pvault_3d::state3di::CaBlockAabb::from_points_with(self.atoms0, |a| a.ca)
                })
                .as_slice(),
        )
    }
}

fn has_compact_3donor_shell(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donors: &[usize],
) -> bool {
    if donors.len() < 3 {
        return false;
    }
    donors.iter().any(|&a| {
        let Some(anchor) = atoms0.get(a) else {
            return false;
        };
        donors
            .iter()
            .filter(|&&b| {
                atoms0.get(b).is_some_and(|other| {
                    let sq = dist_sq(anchor.cb, other.cb);
                    sq.is_finite() && sq <= COMPACT_METAL_SHELL_CB_MAX_SQ
                })
            })
            .count()
            >= 3
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "neighbor totals <= 65535^2 fit losslessly in f64; mean in [0.0, 65535.0] fits in f32"
)]
fn compute_alkaline_mean_ca_neighbors_10a(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donors: &[usize],
    ca_blocks: Option<&[pvault_3d::state3di::CaBlockAabb]>,
) -> f32 {
    if donors.is_empty() || atoms0.is_empty() {
        return 0.0;
    }
    let (mut total, mut counted) = (0u64, 0u32);
    for &a_idx in donors {
        let Some(anchor) = atoms0.get(a_idx) else {
            continue;
        };
        if !pvault_3d::math::is_finite_xyz(anchor.ca) {
            return 0.0;
        }
        let local = if let Some(blocks) = ca_blocks {
            let mut n_local = 0u64;
            for (b_idx, block) in blocks.iter().enumerate() {
                if block.min_dist_sq_to_point(anchor.ca) > ALKALINE_BURIAL_CA_AABB_PRUNE_SQ {
                    continue;
                }
                let j_start = b_idx * pvault_3d::state3di::CA_BLOCK_LEN;
                let j_end = (j_start + pvault_3d::state3di::CA_BLOCK_LEN).min(atoms0.len());
                for (offset, o) in atoms0[j_start..j_end].iter().enumerate() {
                    let j = j_start + offset;
                    if a_idx.abs_diff(j) > 1 {
                        let sq = dist_sq(anchor.ca, o.ca);
                        if sq.is_finite() && sq <= ALKALINE_BURIAL_CA_RADIUS_SQ {
                            n_local += 1;
                        }
                    }
                }
            }
            n_local
        } else {
            atoms0
                .iter()
                .enumerate()
                .filter(|&(j, o)| {
                    a_idx.abs_diff(j) > 1 && {
                        let sq = dist_sq(anchor.ca, o.ca);
                        sq.is_finite() && sq <= ALKALINE_BURIAL_CA_RADIUS_SQ
                    }
                })
                .count() as u64
        };
        total += local;
        counted = counted.saturating_add(1);
    }
    if counted == 0 {
        0.0
    } else {
        ((total as f64) / f64::from(counted)) as f32
    }
}

fn site_has_pocket_gtpase_motif(res: &[Residue], mapped_q: &[usize]) -> bool {
    if res.len() < 4 || mapped_q.is_empty() {
        return false;
    }
    let hits = |s: usize, e: usize| {
        let (lo, hi) = (s.saturating_sub(3), e.saturating_add(3));
        mapped_q.iter().any(|&q| q >= lo && q < hi)
    };
    for i in 0..res.len() {
        if (i + 8 <= res.len()
            && matches!(res[i], Residue::A | Residue::G)
            && res[i + 5] == Residue::G
            && res[i + 6] == Residue::K
            && matches!(res[i + 7], Residue::S | Residue::T)
            && hits(i, i + 8))
            || (i + 7 <= res.len()
                && matches!(res[i], Residue::S | Residue::A | Residue::G)
                && res[i + 1] == Residue::G
                && res[i + 2] == Residue::G
                && res[i + 3] == Residue::T
                && res[i + 4] == Residue::G
                && matches!(res[i + 5], Residue::S | Residue::T | Residue::A)
                && res[i + 6] == Residue::G
                && hits(i, i + 7))
            || (i + 4 <= res.len()
                && matches!(res[i], Residue::N | Residue::T)
                && res[i + 1] == Residue::K
                && res[i + 3] == Residue::D
                && hits(i, i + 4))
        {
            return true;
        }
    }
    false
}

fn tally_template_metal_donors(
    ms: &mut pvault_3d::MetalShellGeometrySummary,
    t_res: Residue,
    is_ss: bool,
) {
    use pvault_3d::MetalClass;
    if MetalClass::TransitionThiolateImidazole.accepts_donor(t_res) && !is_ss {
        ms.template_transition_donors = ms.template_transition_donors.saturating_add(1);
    }
    if matches!(t_res, Residue::C | Residue::H) && !is_ss {
        ms.template_soft_ch_donors = ms.template_soft_ch_donors.saturating_add(1);
    }
    if MetalClass::AlkalineEarthHard.accepts_donor(t_res) {
        ms.template_alkaline_donors = ms.template_alkaline_donors.saturating_add(1);
    }
    if matches!(t_res, Residue::D | Residue::E) {
        ms.template_acidic_de_donors = ms.template_acidic_de_donors.saturating_add(1);
    }
    if MetalClass::ManganeseRedox.accepts_donor(t_res) {
        ms.template_mn_donors = ms.template_mn_donors.saturating_add(1);
    }
    if matches!(t_res, Residue::H | Residue::D | Residue::E) {
        ms.template_mn_strong_donors = ms.template_mn_strong_donors.saturating_add(1);
    }
}

#[derive(Default)]
struct QueryMetalDonorIndices {
    trans: Vec<usize>,
    mn: Vec<usize>,
    alk: Vec<usize>,
}

fn tally_query_metal_donors(
    ms: &mut pvault_3d::MetalShellGeometrySummary,
    t_res: Residue,
    q_res: Residue,
    is_ss: bool,
    a_idx: usize,
    out: &mut QueryMetalDonorIndices,
) {
    use pvault_3d::MetalClass;
    if MetalClass::TransitionThiolateImidazole.accepts_donor(t_res)
        && !is_ss
        && MetalClass::TransitionThiolateImidazole.accepts_donor(q_res)
    {
        ms.query_transition_donors = ms.query_transition_donors.saturating_add(1);
        out.trans.push(a_idx);
    }
    if matches!(t_res, Residue::C | Residue::H)
        && !is_ss
        && matches!(q_res, Residue::C | Residue::H)
    {
        ms.query_soft_ch_donors = ms.query_soft_ch_donors.saturating_add(1);
    }
    if MetalClass::AlkalineEarthHard.accepts_donor(t_res)
        && MetalClass::AlkalineEarthHard.accepts_donor(q_res)
    {
        ms.query_alkaline_donors = ms.query_alkaline_donors.saturating_add(1);
        out.alk.push(a_idx);
    }
    if matches!(t_res, Residue::D | Residue::E) && matches!(q_res, Residue::D | Residue::E) {
        ms.query_acidic_de_donors = ms.query_acidic_de_donors.saturating_add(1);
    }
    if MetalClass::ManganeseRedox.accepts_donor(t_res)
        && MetalClass::ManganeseRedox.accepts_donor(q_res)
    {
        ms.query_mn_donors = ms.query_mn_donors.saturating_add(1);
        out.mn.push(a_idx);
    }
    if matches!(t_res, Residue::H | Residue::D | Residue::E)
        && matches!(q_res, Residue::H | Residue::D | Residue::E)
    {
        ms.query_mn_strong_donors = ms.query_mn_strong_donors.saturating_add(1);
    }
}

fn compute_site_stats(
    atoms: &[u16],
    env: &SiteEvalEnv<'_>,
    need_alkaline_burial: bool,
) -> SiteResidueStats {
    let mut ms = pvault_3d::MetalShellGeometrySummary::default();
    let (mut t_cys, mut q_cys, mut q_heme, mut mapped, mut exact) = (0, 0, 0, 0, 0);
    let mut has_unpaired_cys = false;
    let mut donor_idx = QueryMetalDonorIndices::default();
    let mut mapped_q = Vec::with_capacity(atoms.len());

    for &raw_a in atoms {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = env.template_residues.get(a_idx) else {
            continue;
        };
        let is_ss = t_res == Residue::C
            && env
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false);
        if t_res == Residue::C && !is_ss {
            has_unpaired_cys = true;
            t_cys += 1;
        }
        tally_template_metal_donors(&mut ms, t_res, is_ss);
        if let Some(q_idx) = env.proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = env.construct_residues.get(q_idx)
        {
            mapped += 1;
            mapped_q.push(q_idx);
            if q_res == t_res {
                exact += 1;
            }
            if t_res == Residue::C && !is_ss && q_res == Residue::C {
                q_cys += 1;
            }
            tally_query_metal_donors(&mut ms, t_res, q_res, is_ss, a_idx, &mut donor_idx);
            if pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(t_res)
                && !is_ss
                && pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(q_res)
            {
                q_heme += 1;
            }
        }
    }
    ms.compact_shells = pvault_3d::CompactShellFlags::EMPTY
        .with_transition(has_compact_3donor_shell(env.atoms0, &donor_idx.trans))
        .with_manganese(has_compact_3donor_shell(env.atoms0, &donor_idx.mn))
        .with_alkaline_earth(has_compact_3donor_shell(env.atoms0, &donor_idx.alk));
    if need_alkaline_burial {
        ms.alkaline_mean_ca_neighbors_10a = compute_alkaline_mean_ca_neighbors_10a(
            env.atoms0,
            &donor_idx.alk,
            env.ca_blocks_if_large(),
        );
    }
    let binding_span = mapped_q
        .iter()
        .min()
        .zip(mapped_q.iter().max())
        .and_then(|(&lo, &hi)| {
            ConstructSpan1::from_raw_1based(
                u16::try_from(lo.saturating_add(1)).unwrap_or(u16::MAX),
                u16::try_from(hi.saturating_add(1)).unwrap_or(u16::MAX),
            )
        });
    SiteResidueStats {
        template_size: atoms.len(),
        metal_summary: ms,
        template_non_disulfide_cys: t_cys,
        query_conserved_non_disulfide_cys: q_cys,
        query_heme_axials: q_heme,
        mapped_count: mapped,
        exact_query_matches: exact,
        has_pocket_gtpase_motif: site_has_pocket_gtpase_motif(env.construct_residues, &mapped_q),
        has_unpaired_template_cys: has_unpaired_cys,
        binding_span,
    }
}

impl SiteResidueStats {
    #[inline]
    const fn passes_coverage(&self) -> bool {
        self.mapped_count.saturating_mul(2) >= self.template_size
    }
    #[inline]
    const fn passes_organic(&self) -> bool {
        self.mapped_count >= 2
            && self.passes_coverage()
            && self.exact_query_matches.saturating_mul(10) >= self.mapped_count.saturating_mul(7)
    }
    #[inline]
    const fn passes_heme(&self) -> bool {
        self.passes_coverage()
            && ((self.query_heme_axials >= 2 && self.mapped_count >= 2)
                || (self.query_heme_axials >= 1 && self.mapped_count >= 3 && self.passes_organic()))
    }
}

fn sites_spatially_colocalized(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    a: &[u16],
    b: &[u16],
) -> bool {
    if sorted_u16_slices_intersect(a, b) {
        return true;
    }
    a.iter().any(|&ia| {
        let Some(ba) = atoms0.get(usize::from(ia)) else {
            return false;
        };
        b.iter().any(|&ib| {
            atoms0.get(usize::from(ib)).is_some_and(|bb| {
                let sq = dist_sq(ba.cb, bb.cb);
                sq.is_finite() && sq <= COMPACT_METAL_SHELL_CB_MAX_SQ
            })
        })
    })
}

#[derive(Debug)]
struct AcceptedSite {
    site_idx: usize,
    code: CofactorCode,
    binding_span: Option<ConstructSpan1>,
    grade: ApoDonorShellGeometryGrade,
    is_prosthetic_metal: bool,
    is_direct_fes_3cys: bool,
    co_assisted_only: bool,
    exact_matches: usize,
    mapped_count: usize,
}

#[derive(Copy, Clone, Debug)]
struct AcceptedSiteMeta {
    grade: ApoDonorShellGeometryGrade,
    is_prosthetic_metal: bool,
    is_direct_fes_3cys: bool,
    co_assisted_only: bool,
}

impl AcceptedSiteMeta {
    const NON_METAL: Self = Self {
        grade: ApoDonorShellGeometryGrade::Unavailable,
        is_prosthetic_metal: false,
        is_direct_fes_3cys: false,
        co_assisted_only: false,
    };
    const DIRECT_FES_3CYS: Self = Self {
        grade: ApoDonorShellGeometryGrade::CanonicalVetted,
        is_prosthetic_metal: true,
        is_direct_fes_3cys: true,
        co_assisted_only: false,
    };
    const MOLYBDOPTERIN_MO: Self = Self {
        grade: ApoDonorShellGeometryGrade::Unavailable,
        is_prosthetic_metal: true,
        is_direct_fes_3cys: false,
        co_assisted_only: true,
    };
}

impl AcceptedSite {
    #[inline]
    const fn from_stats(
        site_idx: usize,
        code: CofactorCode,
        st: &SiteResidueStats,
        meta: AcceptedSiteMeta,
    ) -> Self {
        Self {
            site_idx,
            code,
            binding_span: st.binding_span,
            grade: meta.grade,
            is_prosthetic_metal: meta.is_prosthetic_metal,
            is_direct_fes_3cys: meta.is_direct_fes_3cys,
            co_assisted_only: meta.co_assisted_only,
            exact_matches: st.exact_query_matches,
            mapped_count: st.mapped_count,
        }
    }

    #[inline]
    const fn empty_identity_organic(site_idx: usize, code: CofactorCode) -> Self {
        Self {
            site_idx,
            code,
            binding_span: None,
            grade: ApoDonorShellGeometryGrade::Unavailable,
            is_prosthetic_metal: false,
            is_direct_fes_3cys: false,
            co_assisted_only: false,
            exact_matches: 0,
            mapped_count: 0,
        }
    }
}

#[inline]
const fn grade_from_verdict(v: pvault_3d::MetalCoordinationVerdict) -> ApoDonorShellGeometryGrade {
    use pvault_3d::MetalCoordinationVerdict as V;
    match v {
        V::PhysiologicalShell { donor_count, .. } if donor_count >= 4 => {
            ApoDonorShellGeometryGrade::CanonicalVetted
        }
        V::PhysiologicalShell { .. } | V::OrganicCoAssisted { .. } => {
            ApoDonorShellGeometryGrade::PartialCoordination
        }
        _ => ApoDonorShellGeometryGrade::RejectedStericOrArtifact,
    }
}

#[inline]
const fn grade_rank(g: ApoDonorShellGeometryGrade) -> u8 {
    match g {
        ApoDonorShellGeometryGrade::CanonicalVetted => 3,
        ApoDonorShellGeometryGrade::PartialCoordination => 2,
        ApoDonorShellGeometryGrade::Unavailable => 1,
        ApoDonorShellGeometryGrade::RejectedStericOrArtifact => 0,
    }
}

fn evaluate_organic_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) -> Vec<usize> {
    let mut validated_organic_indices = Vec::new();
    for (idx, site) in sites.iter().enumerate() {
        if !is_organic_non_heme_cofactor(site.code)
            || (env.is_propagated_template
                && !is_nucleoside_or_coenzyme_for_cation_support(site.code))
        {
            continue;
        }
        let emit = !env.is_propagated_template || is_propagatable_cofactor_class(site.code);
        if site.atoms.is_empty() {
            if site.originally_empty_contacts
                && emit
                && !env.is_propagated_template
                && env.proj.is_identity
            {
                accepted.push(AcceptedSite::empty_identity_organic(idx, site.code));
            }
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false);
        let gtp_ok = site.code.as_str() != "GTP" || st.has_pocket_gtpase_motif;
        let gsh_ok = site.code.as_str() != "GSH"
            || !env.gsh_guard.should_reject_unpaired_cys_gsh()
            || !st.has_unpaired_template_cys;
        if st.passes_organic() && gtp_ok && gsh_ok {
            validated_organic_indices.push(idx);
            if emit {
                accepted.push(AcceptedSite::from_stats(
                    idx,
                    site.code,
                    &st,
                    AcceptedSiteMeta::NON_METAL,
                ));
            }
        }
    }
    validated_organic_indices
}

fn evaluate_metal_and_heme_sites(
    sites: &[ResolvedLigandSite<'_>],
    validated_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for (idx, site) in sites.iter().enumerate() {
        if site.atoms.is_empty() {
            continue;
        }
        if let Some(mc) = pvault_3d::MetalClass::from_code(site.code) {
            let co_assisted = validated_organic_indices.iter().any(|&o_idx| {
                sites_spatially_colocalized(env.atoms0, &site.atoms, &sites[o_idx].atoms)
            });
            let val_dec = classify_metal_valence(site.code, site.chemistry, co_assisted);
            if val_dec == MetalValenceDecision::RejectedCrystalSalt {
                continue;
            }
            let st = compute_site_stats(
                &site.atoms,
                env,
                mc == pvault_3d::MetalClass::AlkalineEarthHard,
            );
            let is_prosthetic = matches!(
                mc,
                pvault_3d::MetalClass::TransitionThiolateImidazole
                    | pvault_3d::MetalClass::IronSulfurCluster
            );
            if val_dec == MetalValenceDecision::VerifiedFeS3Cys {
                let req_cys = usize::from(site.chemistry.cys_donors)
                    .min(st.template_non_disulfide_cys)
                    .max(3);
                if st.template_non_disulfide_cys >= 3
                    && st.query_conserved_non_disulfide_cys >= req_cys
                {
                    accepted.push(AcceptedSite::from_stats(
                        idx,
                        site.code,
                        &st,
                        AcceptedSiteMeta::DIRECT_FES_3CYS,
                    ));
                }
                continue;
            }
            let support = if co_assisted {
                pvault_3d::ClusterOrganicSupport::CoLocalizedValidatedOrganic
            } else {
                pvault_3d::ClusterOrganicSupport::Absent
            };
            let verdict =
                pvault_3d::evaluate_holo_metal_coordination(mc, &st.metal_summary, support);
            if verdict.is_accepted() {
                let standalone_ok = pvault_3d::evaluate_holo_metal_coordination(
                    mc,
                    &st.metal_summary,
                    pvault_3d::ClusterOrganicSupport::Absent,
                )
                .is_accepted();
                accepted.push(AcceptedSite::from_stats(
                    idx,
                    site.code,
                    &st,
                    AcceptedSiteMeta {
                        grade: grade_from_verdict(verdict),
                        is_prosthetic_metal: is_prosthetic,
                        is_direct_fes_3cys: false,
                        co_assisted_only: val_dec == MetalValenceDecision::CoAssistedHeavyAtom
                            || !standalone_ok,
                    },
                ));
            }
        } else if site.code.is_porphyrin_heme() {
            let st = compute_site_stats(&site.atoms, env, false);
            if st.passes_heme() {
                accepted.push(AcceptedSite::from_stats(
                    idx,
                    site.code,
                    &st,
                    AcceptedSiteMeta::NON_METAL,
                ));
            }
        }
    }
}

fn evaluate_colocalized_molybdopterin_mo_sites(
    sites: &[ResolvedLigandSite<'_>],
    validated_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for (idx, site) in sites.iter().enumerate() {
        if !is_colocalized_molybdopterin_mo_center(site.code) || site.atoms.is_empty() {
            continue;
        }
        let colocalized_with_pterin = validated_organic_indices.iter().any(|&o_idx| {
            sites[o_idx].code.canonical_group() == Some(CanonicalCofactorGroup::Molybdopterin)
                && sites_spatially_colocalized(env.atoms0, &site.atoms, &sites[o_idx].atoms)
        });
        if !colocalized_with_pterin {
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false);
        // Bis-MGD / Moco enzymes such as TorA (9H4T) coordinate Mo(VI) via four pterin dithiolene
        // sulfurs plus a single protein ligand (e.g. Ser192); require spatial co-localization with
        // a validated pterin plus >= 1 conserved mapped protein contact (`INV-T1-3`).
        if st.mapped_count >= 1
            && st.passes_coverage()
            && st.exact_query_matches.saturating_mul(10) >= st.mapped_count.saturating_mul(7)
        {
            accepted.push(AcceptedSite::from_stats(
                idx,
                site.code,
                &st,
                AcceptedSiteMeta::MOLYBDOPTERIN_MO,
            ));
        }
    }
}

fn evaluate_resolved_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
) -> (Vec<AcceptedSite>, Vec<usize>) {
    let mut accepted = Vec::new();
    let validated_organic_indices = evaluate_organic_sites(sites, env, &mut accepted);
    evaluate_colocalized_molybdopterin_mo_sites(
        sites,
        &validated_organic_indices,
        env,
        &mut accepted,
    );
    evaluate_metal_and_heme_sites(sites, &validated_organic_indices, env, &mut accepted);
    (accepted, validated_organic_indices)
}

#[derive(Copy, Clone, Default)]
pub(crate) struct HoloValidationFilter<'a> {
    pub(crate) allowed_codes: Option<&'a [CofactorCode]>,
    pub(crate) consensus: Option<&'a SpanHoloConsensus>,
    pub(crate) gsh_guard: GshRedoxGuard,
    pub(crate) biotin_pdom_corroborated: bool,
    pub(crate) prebuilt_proj: Option<&'a AtomConstructProjection>,
}

fn is_biotin_sequence_corroborated(construct_residues: &[Residue]) -> bool {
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
    (n >= 4
        && construct_residues
            .windows(4)
            .any(|w| w == [Residue::A, Residue::M, Residue::K, Residue::M]))
        || (n >= 6
            && construct_residues.windows(6).any(|w| {
                matches!(w[0], Residue::L | Residue::I | Residue::V | Residue::M)
                    && matches!(w[2], Residue::A | Residue::I | Residue::V)
                    && w[3] == Residue::M
                    && w[4] == Residue::K
                    && matches!(
                        w[5],
                        Residue::L | Residue::V | Residue::M | Residue::A | Residue::T
                    )
            }))
        || (n >= AVITAG.len()
            && construct_residues
                .windows(AVITAG.len())
                .any(|w| w == AVITAG))
}

fn is_biotin_pdom_family_label(family_label: &str) -> bool {
    if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(family_label)
        && canonical_cofactor_chemical_group(cf.label, cf.cofactor_class)
            == Some(CanonicalCofactorGroup::Biotin)
    {
        return true;
    }
    family_label
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';' | '.'))
        .any(|t| {
            [
                "PF01382",
                "PF00364",
                "PF03099",
                "Avidin",
                "Biotin_lipoyl",
                "BPL_LplA_LipB",
            ]
            .iter()
            .any(|k| t.eq_ignore_ascii_case(k))
        })
}

fn collect_filtered_bio_cofactors(
    bound_cofactors: &[CofactorCode],
    construct_residues: &[Residue],
    is_propagated_template: bool,
    filter: HoloValidationFilter<'_>,
) -> Vec<CofactorCode> {
    let mut biotin_cache: Option<bool> = None;
    bound_cofactors
        .iter()
        .copied()
        .filter(|c| {
            if c.as_str() == "BTN"
                && !*biotin_cache.get_or_insert_with(|| {
                    filter.biotin_pdom_corroborated
                        || is_biotin_sequence_corroborated(construct_residues)
                })
            {
                return false;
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

pub(crate) struct HoloOccupancyGate<'a> {
    p3d_opt: Option<&'a StructureVaultReader>,
    query_span: CanonicalDomainSpan,
    consensus_cache: &'a mut AccessionHoloConsensusCache,
}

/// Evaluates plain verbatim `k / N >= 10%` PDB holo occupancy (`INV-4`) with zero fake-Bayesian
/// logistic calibration, retaining polynuclear Fe-S apo-crystal exemption, primary direct
/// small-molecule ligand retention, and orphaned co-assisted cation cascade eviction.
fn apply_occupancy_gate_and_cascade_eviction(
    sites: &[ResolvedLigandSite<'_>],
    accepted: &mut Vec<AcceptedSite>,
    validated_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    gate: &mut HoloOccupancyGate<'_>,
) -> Vec<(CofactorCode, Option<PdbHoloOccupancy>)> {
    let mut unique_codes: Vec<CofactorCode> = Vec::new();
    for a in accepted.iter() {
        if !unique_codes.contains(&a.code) {
            unique_codes.push(a.code);
        }
    }
    let mut kept_occ: Vec<(CofactorCode, Option<PdbHoloOccupancy>)> = Vec::new();
    for code in unique_codes {
        if !env.is_propagated_template
            && code.classify_cofactor() == Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
        {
            kept_occ.push((code, None));
            continue;
        }
        let (h_hits, raw_tot) = gate.p3d_opt.map_or((0u16, 0u16), |p3d| {
            gate.consensus_cache
                .count_group_occupancy_for_span(p3d, gate.query_span, code)
        });
        if code.is_polynuclear_fe_s_cluster() {
            let occ = (h_hits >= 1 && raw_tot >= h_hits).then_some(PdbHoloOccupancy {
                holo_entries: h_hits,
                total_entries: raw_tot,
            });
            kept_occ.push((code, occ));
            continue;
        }
        let (k, n) = if !env.is_propagated_template && raw_tot > 0 {
            let k = h_hits.max(1);
            (k, raw_tot.max(k))
        } else {
            (h_hits, raw_tot)
        };
        let raw_occ = PdbHoloOccupancy {
            holo_entries: k,
            total_entries: n,
        };
        if raw_occ.meets_floor() {
            let occ = raw_occ.is_valid().then_some(raw_occ);
            kept_occ.push((code, occ));
        }
    }
    accepted.retain(|a| kept_occ.iter().any(|(c, _)| *c == a.code));

    // INV-W2A-CRYSTAL-SALT-METAL-3: cascade eviction to orphaned co-assisted cations.
    let surviving_organic_indices: Vec<usize> = validated_organic_indices
        .iter()
        .copied()
        .filter(|&o_idx| {
            let code = sites[o_idx].code;
            let non_emitted_support =
                env.is_propagated_template && !is_propagatable_cofactor_class(code);
            non_emitted_support || accepted.iter().any(|a| a.site_idx == o_idx)
        })
        .collect();
    accepted.retain(|a| {
        !a.co_assisted_only
            || surviving_organic_indices.iter().any(|&o_idx| {
                sites_spatially_colocalized(
                    env.atoms0,
                    &sites[a.site_idx].atoms,
                    &sites[o_idx].atoms,
                )
            })
    });
    kept_occ.retain(|(c, _)| accepted.iter().any(|a| a.code == *c));
    kept_occ
}

pub(crate) fn validate_holo_chain_cofactors_filtered(
    holo_ctx: &PrecomputedCluster3d,
    p3d_opt: Option<&StructureVaultReader>,
    construct_residues: &[Residue],
    is_propagated_template: bool,
    filter: HoloValidationFilter<'_>,
    occupancy_gate: Option<&mut HoloOccupancyGate<'_>>,
) -> ValidatedHoloCofactorResult {
    let mut out = ValidatedHoloCofactorResult::empty(construct_residues.len());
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
    let active = holo_ctx.active_3d_residues();
    let template_slice = &active[..atoms0.len().min(active.len())];
    let owned_proj;
    let proj: &AtomConstructProjection = if let Some(pre) = filter.prebuilt_proj {
        pre
    } else {
        owned_proj = AtomConstructProjection::<Construct>::build(holo_ctx, construct_residues);
        &owned_proj
    };
    let sites = resolve_ligand_sites(holo_ctx, p3d_opt, &bio_cofactors, proj);
    if sites.is_empty() {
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
    let env = SiteEvalEnv {
        atoms0,
        template_residues: template_slice,
        template_sg_disulfide_mask: &template_sg_disulfide_mask,
        construct_residues,
        proj,
        is_propagated_template,
        gsh_guard: filter.gsh_guard,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let (mut accepted, validated_organic_indices) = evaluate_resolved_sites(&sites, &env);
    if accepted.is_empty() {
        return out;
    }
    let kept_occ = if let Some(gate) = occupancy_gate {
        apply_occupancy_gate_and_cascade_eviction(
            &sites,
            &mut accepted,
            &validated_organic_indices,
            &env,
            gate,
        )
    } else {
        Vec::new()
    };
    finalize_accepted_sites(holo_ctx, &sites, &accepted, &kept_occ, &env, &mut out);
    out
}

fn append_std_propagated_metal_cys(
    holo_ctx: &PrecomputedCluster3d,
    sites: &[ResolvedLigandSite<'_>],
    accepted: &[AcceptedSite],
    env: &SiteEvalEnv<'_>,
    mut std_metal_atom_contacts: Vec<u16>,
    mut std_metal_codes: Vec<CofactorCode>,
    out_cys: &mut Vec<usize>,
) {
    if !env.is_propagated_template || std_metal_atom_contacts.is_empty() {
        return;
    }
    std_metal_atom_contacts.sort_unstable();
    std_metal_atom_contacts.dedup();
    let has_legacy_unknown = accepted.iter().any(|a| {
        a.is_prosthetic_metal
            && sites[a.site_idx].chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
    });
    if has_legacy_unknown {
        for &code in &holo_ctx.resolved_3d.bound_cofactors {
            if !code.is_coordinating_metal_or_cluster() && !std_metal_codes.contains(&code) {
                std_metal_codes.push(code);
            }
        }
    }
    let masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: env.atoms0,
            template_residues: env.template_residues,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &holo_ctx.resolved_3d.ensemble.state0.gap_runs,
            bound_cofactors: &std_metal_codes,
            raw_cofactor_contacts_0based: &std_metal_atom_contacts,
        });
    for (a_idx, &is_m) in masks.motif_metal_ligand_mask.iter().enumerate() {
        if is_m
            && !env
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false)
            && let Some(q_idx) = env.proj.atom_to_construct_usize(a_idx)
            && env.construct_residues.get(q_idx) == Some(&Residue::C)
        {
            out_cys.push(q_idx);
        }
    }
}

fn accepted_site_beats(cand: &AcceptedSite, cur: &AcceptedSite) -> bool {
    grade_rank(cand.grade)
        .cmp(&grade_rank(cur.grade))
        .then_with(|| cand.exact_matches.cmp(&cur.exact_matches))
        .then_with(|| cand.mapped_count.cmp(&cur.mapped_count))
        .then_with(|| {
            span_tiebreak_key(cur.binding_span).cmp(&span_tiebreak_key(cand.binding_span))
        })
        .is_gt()
}

fn finalize_accepted_sites(
    holo_ctx: &PrecomputedCluster3d,
    sites: &[ResolvedLigandSite<'_>],
    accepted: &[AcceptedSite],
    kept_occ: &[(CofactorCode, Option<PdbHoloOccupancy>)],
    env: &SiteEvalEnv<'_>,
    out: &mut ValidatedHoloCofactorResult,
) {
    if accepted.is_empty() {
        return;
    }
    let mut construct_contacts = Vec::new();
    let mut primary_atom_contacts = Vec::new();
    let mut std_metal_atom_contacts = Vec::new();
    let mut direct_fes_cys_q: Vec<usize> = Vec::new();
    let mut std_metal_codes: Vec<CofactorCode> = Vec::new();
    let mut best_by_code: Vec<(CofactorCode, &AcceptedSite)> = Vec::new();
    let pocket_bits = out.cofactor_pocket_mask.as_bool_mut_slice();

    for acc in accepted {
        if let Some((_, best)) = best_by_code.iter_mut().find(|(c, _)| *c == acc.code) {
            if accepted_site_beats(acc, best) {
                *best = acc;
            }
        } else {
            out.verified_cofactors.push(acc.code);
            best_by_code.push((acc.code, acc));
        }
        for &pos0 in sites[acc.site_idx].atoms.as_ref() {
            let a_idx = usize::from(pos0);
            if let Some(q_idx) = env.proj.atom_to_construct_usize(a_idx)
                && let Some(slot) = pocket_bits.get_mut(q_idx)
            {
                *slot = true;
                if let Ok(q16) = u16::try_from(q_idx) {
                    construct_contacts.push(q16);
                }
                if acc.is_direct_fes_3cys
                    && env.template_residues.get(a_idx) == Some(&Residue::C)
                    && !env
                        .template_sg_disulfide_mask
                        .get(a_idx)
                        .copied()
                        .unwrap_or(false)
                    && env.construct_residues.get(q_idx) == Some(&Residue::C)
                {
                    direct_fes_cys_q.push(q_idx);
                }
            }
            if !env.is_propagated_template {
                primary_atom_contacts.push(pos0);
            } else if acc.is_prosthetic_metal && !acc.is_direct_fes_3cys {
                std_metal_atom_contacts.push(pos0);
                if !std_metal_codes.contains(&acc.code) {
                    std_metal_codes.push(acc.code);
                }
            }
        }
    }
    for (code, best) in best_by_code {
        let occ = kept_occ
            .iter()
            .find(|(c, _)| *c == code)
            .and_then(|&(_, o)| o);
        upsert_verified_holo_cofactor_span(
            &mut out.verified_cofactor_spans,
            VerifiedHoloCofactor {
                code,
                binding_span: best.binding_span,
                pdb_holo_occupancy: occ,
            },
        );
    }
    out.vetted_construct_contacts = VettedCofactorContactsBuf::from_unsorted(construct_contacts);
    if !env.is_propagated_template {
        out.vetted_primary_atom_contacts =
            VettedPrimaryAtomContactsBuf::from_unsorted(primary_atom_contacts);
        out.direct_primary_verified_cofactors
            .clone_from(&out.verified_cofactors);
    }
    append_std_propagated_metal_cys(
        holo_ctx,
        sites,
        accepted,
        env,
        std_metal_atom_contacts,
        std_metal_codes,
        &mut direct_fes_cys_q,
    );
    direct_fes_cys_q.sort_unstable();
    direct_fes_cys_q.dedup();
    out.propagated_metal_cys_construct_indices = direct_fes_cys_q;
}

// =============================================================================
// Chimeric PV3DREF1 Helpers, CanonicalDomainSpan & AccessionHoloConsensusCache
// =============================================================================

fn elect_query_aligned_ref_accession(
    segments: &[RawRefSeqSegment],
    proj: &AtomConstructProjection,
    atoms_len: usize,
) -> Option<[u8; 16]> {
    let mut grouped: Vec<([u8; 16], usize, bool)> = Vec::new();
    for seg in segments {
        let (s, e) = (
            usize::from(seg.chain_atom_start).min(atoms_len),
            usize::from(seg.chain_atom_end).min(atoms_len),
        );
        if e <= s {
            continue;
        }
        let mapped = (s..e)
            .filter(|&a| proj.atom_to_construct_usize(a).is_some())
            .count();
        let prim = seg.is_primary_accession();
        if let Some(slot) = grouped.iter_mut().find(|(a, _, _)| *a == seg.ref_accession) {
            slot.1 = slot.1.saturating_add(mapped);
            slot.2 |= prim;
        } else {
            grouped.push((seg.ref_accession, mapped, prim));
        }
    }
    grouped
        .into_iter()
        .filter(|&(_, m, _)| m > 0)
        .min_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        })
        .map(|(acc, _, _)| acc)
}

#[inline]
fn is_atom_in_ref_acc(
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
    atom_idx: usize,
    atoms_len: usize,
) -> bool {
    atom_idx < atoms_len
        && segments.iter().any(|s| {
            &s.ref_accession == target_acc
                && atom_idx >= usize::from(s.chain_atom_start)
                && atom_idx < usize::from(s.chain_atom_end)
        })
}

fn filter_clusters_to_ref_accession(
    clusters: &mut Vec<Vec<usize>>,
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
    atoms_len: usize,
) {
    clusters.retain(|cl| {
        !cl.is_empty()
            && cl
                .iter()
                .filter(|&&a| is_atom_in_ref_acc(segments, target_acc, a, atoms_len))
                .count()
                .saturating_mul(2)
                >= cl.len()
    });
}

fn canonical_domain_span_from_ref_segments_union(
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
) -> Option<CanonicalDomainSpan> {
    let (mut min_s1, mut max_e1, mut matched) = (u16::MAX, 0u16, false);
    for seg in segments {
        if &seg.ref_accession == target_acc
            && seg.ref_start_1based >= 1
            && seg.ref_end_1based >= seg.ref_start_1based
        {
            min_s1 = min_s1.min(seg.ref_start_1based);
            max_e1 = max_e1.max(seg.ref_end_1based);
            matched = true;
        }
    }
    if !matched {
        return None;
    }
    let start = min_s1.saturating_sub(1);
    let len = max_e1.saturating_sub(start);
    (len > 0).then_some(CanonicalDomainSpan { start, len })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CanonicalDomainSpan {
    pub(crate) start: u16,
    pub(crate) len: u16,
}

impl CanonicalDomainSpan {
    #[inline]
    fn from_precomputed(ctx: &PrecomputedCluster3d) -> Self {
        ctx.resolved_3d.span.map_or(
            Self {
                start: 0,
                len: u16::try_from(ctx.atoms0.len()).unwrap_or(u16::MAX),
            },
            |sp| Self {
                start: sp.start().get(),
                len: sp.len_u16(),
            },
        )
    }

    fn from_precomputed_with_projection(
        ctx: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
    ) -> (Self, bool) {
        if !ctx.resolved_3d.ref_segments.is_empty()
            && let Some(acc) = elect_query_aligned_ref_accession(
                &ctx.resolved_3d.ref_segments,
                proj,
                ctx.atoms0.len(),
            )
            && let Some(span) =
                canonical_domain_span_from_ref_segments_union(&ctx.resolved_3d.ref_segments, &acc)
        {
            return (span, true);
        }
        (Self::from_precomputed(ctx), ctx.resolved_3d.span.is_some())
    }

    fn from_precomputed_for_query_with_provenance(
        ctx: &PrecomputedCluster3d,
        construct_residues: &[Residue],
    ) -> (Self, bool) {
        if !ctx.resolved_3d.ref_segments.is_empty() {
            let proj = AtomConstructProjection::<Construct>::build(ctx, construct_residues);
            return Self::from_precomputed_with_projection(ctx, &proj);
        }
        (Self::from_precomputed(ctx), ctx.resolved_3d.span.is_some())
    }

    #[inline]
    #[must_use]
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return false;
        }
        let (a0, b0) = (self.start as usize, other.start as usize);
        a0 < b0.saturating_add(other.len as usize) && b0 < a0.saturating_add(self.len as usize)
    }

    fn from_p3d_chain_for_encoded_probes(
        p3d_view: &P3dPinnedIndexView<'_>,
        cid: P3dChainId,
        encoded_probes: &[[u8; 16]],
    ) -> Self {
        let segs = p3d_view.chain_ref_segments(cid);
        if !segs.is_empty() {
            for enc in encoded_probes {
                if let Some(sp) = canonical_domain_span_from_ref_segments_union(segs, enc) {
                    return sp;
                }
            }
        }
        p3d_view
            .chain_entry(cid)
            .map_or(Self { start: 0, len: 0 }, |e| Self {
                start: e.span_start,
                len: e.span_len,
            })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn covers_queried_span(self, query: Self) -> bool {
        if self.len == 0 || query.len == 0 {
            return false;
        }
        let (qs, qe) = (
            query.start as usize,
            (query.start as usize).saturating_add(query.len as usize),
        );
        let (cs, ce) = (
            self.start as usize,
            (self.start as usize).saturating_add(self.len as usize),
        );
        let lo = if qs >= cs { qs } else { cs };
        let hi = if qe <= ce { qe } else { ce };
        hi.saturating_sub(lo).saturating_mul(100) >= (query.len as usize).saturating_mul(50)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ExperimentalEntryKey {
    Pdb4([u8; 4]),
    AssemblyEntry(u32),
    Chain(u32),
}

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
        let g = code.canonical_group();
        if matches!(
            g,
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
            return g.map(Self::Group);
        }
        if !is_excluded_glycan_or_buffer_sugar(code)
            && class == CofactorClass::ReversibleCatalyticSubstrate
        {
            return Some(g.map_or(Self::ExactCode(code), Self::Group));
        }
        None
    }
}

#[inline]
#[must_use]
const fn consensus_occupancy_meets_floor(total_entries: usize, ligand_entries: usize) -> bool {
    total_entries < HOLO_CONSENSUS_MIN_EXP_ENTRIES
        || ligand_entries.saturating_mul(100)
            >= total_entries.saturating_mul(HOLO_CONSENSUS_MIN_OCCUPANCY_PCT)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SpanHoloConsensus {
    Inactive,
    KeyDecisions(Vec<(ConsensusCofactorKey, bool)>),
}

impl SpanHoloConsensus {
    #[inline]
    #[must_use]
    pub(crate) fn admits_code(&self, code: CofactorCode) -> bool {
        let Some(key) = ConsensusCofactorKey::from_code(code) else {
            return true;
        };
        match self {
            Self::Inactive => true,
            Self::KeyDecisions(d) => d
                .binary_search_by_key(&key, |&(k, _)| k)
                .is_ok_and(|i| d[i].1),
        }
    }
}

#[derive(Copy, Clone)]
struct ExpChainConsensusRecord {
    cid: P3dChainId,
    entry_key: ExperimentalEntryKey,
    span: CanonicalDomainSpan,
}

pub(crate) struct AccessionHoloConsensusCache {
    probes: Vec<String>,
    encoded_probes: Vec<[u8; 16]>,
    records: Option<Vec<ExpChainConsensusRecord>>,
    span_totals: Vec<(CanonicalDomainSpan, usize)>,
    decision_cache: Vec<(CanonicalDomainSpan, ConsensusCofactorKey, bool)>,
    full_count_cache: Vec<(CanonicalDomainSpan, ConsensusCofactorKey, usize)>,
}

impl AccessionHoloConsensusCache {
    pub(crate) fn new(
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
    ) -> Self {
        let is_exp = primary_3d.is_some_and(|p| {
            p.resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        });
        let raw = [
            primary_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
            (!is_exp)
                .then(|| primary_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()))
                .flatten(),
            afdb_disorder_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
            afdb_disorder_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        ];
        let mut probes = Vec::with_capacity(4);
        for r in raw.into_iter().flatten() {
            if let Some(n) = pvault_core::types::normalize_accession_probe(r)
                && !probes.iter().any(|p: &String| p.eq_ignore_ascii_case(n))
            {
                probes.push(n.to_owned());
            }
        }
        let encoded_probes = probes
            .iter()
            .filter_map(|p| RawRefSeqSegment::encode_ref_accession(p))
            .collect();
        Self {
            probes,
            encoded_probes,
            records: None,
            span_totals: Vec::new(),
            decision_cache: Vec::new(),
            full_count_cache: Vec::new(),
        }
    }

    fn matches_probe(&self, acc: Option<&str>) -> bool {
        acc.and_then(pvault_core::types::normalize_accession_probe)
            .is_some_and(|n| self.probes.iter().any(|p| p.eq_ignore_ascii_case(n)))
    }

    fn ensure_records(&mut self, p3d: &StructureVaultReader) {
        if self.records.is_some() {
            return;
        }
        let view = p3d.index_view();
        let soa = view.soa_3d();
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
        let prefer_asm = !cids.iter().any(|&cid| {
            view.assembly_entry_id(cid).is_none()
                && view
                    .chain_assembly_meta(cid)
                    .is_some_and(|m| m.has_assembly1_meta() && !m.in_assembly1())
        });
        let mut recs = Vec::with_capacity(cids.len());
        for cid in cids {
            let span = CanonicalDomainSpan::from_p3d_chain_for_encoded_probes(
                &view,
                cid,
                &self.encoded_probes,
            );
            if span.len == 0 {
                continue;
            }
            let entry_key = if prefer_asm
                && view
                    .chain_assembly_meta(cid)
                    .is_some_and(|m| m.has_assembly1_meta() && m.in_assembly1())
                && let Some(eid) = view.assembly_entry_id(cid)
            {
                ExperimentalEntryKey::AssemblyEntry(eid)
            } else if let Some(sid) = SeqId::new(cid.get())
                && let Ok(acc) = p3d.metadata().get_accession(sid)
                && let Some(pdb4) =
                    crate::multimer::parse_pdb_id_4_upper(acc.split('_').next().unwrap_or(&acc))
            {
                ExperimentalEntryKey::Pdb4(pdb4)
            } else if let Some(eid) = view.assembly_entry_id(cid) {
                ExperimentalEntryKey::AssemblyEntry(eid)
            } else {
                ExperimentalEntryKey::Chain(cid.get())
            };
            recs.push(ExpChainConsensusRecord {
                cid,
                entry_key,
                span,
            });
        }
        recs.sort_unstable_by_key(|r| (r.entry_key, r.cid));
        self.records = Some(recs);
    }

    fn distinct_entry_count_for_span(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
    ) -> usize {
        if let Some(&(_, tot)) = self.span_totals.iter().find(|&&(sp, _)| sp == query_span) {
            return tot;
        }
        self.ensure_records(p3d);
        let (mut total, mut prev) = (0usize, None);
        if let Some(recs) = self.records.as_deref() {
            for r in recs {
                if r.span.covers_queried_span(query_span) && prev != Some(r.entry_key) {
                    total += 1;
                    prev = Some(r.entry_key);
                }
            }
        }
        self.span_totals.push((query_span, total));
        total
    }

    fn count_matching_entries_for_span(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
        pred: ConsensusEntryPredicate,
        early_stop: Option<usize>,
    ) -> usize {
        self.ensure_records(p3d);
        let soa = p3d.index_view().soa_3d();
        let (mut matched, mut last_entry) = (0usize, None);
        if let Some(recs) = self.records.as_deref() {
            for r in recs {
                if !r.span.covers_queried_span(query_span) || last_entry == Some(r.entry_key) {
                    continue;
                }
                let c_idx = r.cid.get() as usize;
                let hit = soa
                    .chain_ligand_entries_iter(c_idx)
                    .any(|entry| match pred {
                        ConsensusEntryPredicate::GatedKey(k) => {
                            ConsensusCofactorKey::from_code(entry.code) == Some(k)
                                && p3d_entry_qualifies_metal_valence(entry, &soa, c_idx)
                        }
                        ConsensusEntryPredicate::ExactOrGroup { code, group } => {
                            let code_match = group.map_or(entry.code == code, |g| {
                                entry.code.canonical_group() == Some(g)
                            });
                            code_match && p3d_entry_qualifies_metal_valence(entry, &soa, c_idx)
                        }
                        ConsensusEntryPredicate::GshOnly => entry.code.as_str() == "GSH",
                    });
                if hit {
                    matched += 1;
                    last_entry = Some(r.entry_key);
                    if early_stop.is_some_and(|lim| matched >= lim) {
                        break;
                    }
                }
            }
        }
        matched
    }

    fn admits_key_for_span(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
        key: ConsensusCofactorKey,
    ) -> bool {
        if let Some(&(_, _, ok)) = self
            .decision_cache
            .iter()
            .find(|&&(sp, k, _)| sp == query_span && k == key)
        {
            return ok;
        }
        let total = self.distinct_entry_count_for_span(p3d, query_span);
        if total < HOLO_CONSENSUS_MIN_EXP_ENTRIES {
            self.decision_cache.push((query_span, key, true));
            return true;
        }
        let req = total
            .saturating_mul(HOLO_CONSENSUS_MIN_OCCUPANCY_PCT)
            .div_ceil(100);
        let matched = self.count_matching_entries_for_span(
            p3d,
            query_span,
            ConsensusEntryPredicate::GatedKey(key),
            Some(req),
        );
        let ok = consensus_occupancy_meets_floor(total, matched);
        self.decision_cache.push((query_span, key, ok));
        ok
    }

    pub(crate) fn build_span_consensus_for_codes(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
        codes: &[CofactorCode],
    ) -> SpanHoloConsensus {
        let mut keys: Vec<ConsensusCofactorKey> = codes
            .iter()
            .filter_map(|&c| ConsensusCofactorKey::from_code(c))
            .collect();
        if keys.is_empty()
            || self.distinct_entry_count_for_span(p3d, query_span) < HOLO_CONSENSUS_MIN_EXP_ENTRIES
        {
            return SpanHoloConsensus::Inactive;
        }
        keys.sort_unstable();
        keys.dedup();
        SpanHoloConsensus::KeyDecisions(
            keys.into_iter()
                .map(|k| (k, self.admits_key_for_span(p3d, query_span, k)))
                .collect(),
        )
    }

    pub(crate) fn count_group_occupancy_for_span(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
        code: CofactorCode,
    ) -> (u16, u16) {
        let total = self.distinct_entry_count_for_span(p3d, query_span);
        if total == 0 {
            return (0, 0);
        }
        let key_opt = ConsensusCofactorKey::from_code(code);
        if let Some(key) = key_opt
            && let Some(&(_, _, cached)) = self
                .full_count_cache
                .iter()
                .find(|&&(sp, k, _)| sp == query_span && k == key)
        {
            return (
                u16::try_from(cached).unwrap_or(u16::MAX),
                u16::try_from(total).unwrap_or(u16::MAX),
            );
        }
        let matched = self.count_matching_entries_for_span(
            p3d,
            query_span,
            ConsensusEntryPredicate::ExactOrGroup {
                code,
                group: code.canonical_group(),
            },
            None,
        );
        if let Some(key) = key_opt {
            self.full_count_cache.push((query_span, key, matched));
            if !self
                .decision_cache
                .iter()
                .any(|&(sp, k, _)| sp == query_span && k == key)
            {
                self.decision_cache.push((
                    query_span,
                    key,
                    consensus_occupancy_meets_floor(total, matched),
                ));
            }
        }
        (
            u16::try_from(matched).unwrap_or(u16::MAX),
            u16::try_from(total).unwrap_or(u16::MAX),
        )
    }

    pub(crate) fn classify_gsh_occupancy_for_span(
        &mut self,
        p3d: &StructureVaultReader,
        query_span: CanonicalDomainSpan,
    ) -> GshExperimentalOccupancy {
        if self.probes.is_empty() {
            return GshExperimentalOccupancy::UnverifiableOrRecurrent;
        }
        let n = self.count_matching_entries_for_span(
            p3d,
            query_span,
            ConsensusEntryPredicate::GshOnly,
            Some(3),
        );
        if (1..=2).contains(&n) {
            GshExperimentalOccupancy::SparseObserved
        } else {
            GshExperimentalOccupancy::UnverifiableOrRecurrent
        }
    }

    fn gsh_guard_for_codes(
        &mut self,
        p3d_opt: Option<&StructureVaultReader>,
        query_span: CanonicalDomainSpan,
        codes: &[CofactorCode],
        redox_ctx: SecretoryRedoxContext,
    ) -> GshRedoxGuard {
        let occupancy = if redox_ctx == SecretoryRedoxContext::OxidizingSecretory
            && codes.iter().any(|c| c.as_str() == "GSH")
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

// =============================================================================
// Sibling & Homolog Propagation (StandardHighId + ConservedFeSClusterHomolog)
// =============================================================================

fn has_candidate_propagatable_cofactor_with_consensus(
    p3d: &StructureVaultReader,
    cid: P3dChainId,
    query_span: CanonicalDomainSpan,
    consensus_cache: &mut AccessionHoloConsensusCache,
) -> bool {
    let soa = p3d.index_view().soa_3d();
    let c_idx = cid.get() as usize;
    let mut gated: Vec<ConsensusCofactorKey> = Vec::new();
    for entry in soa.chain_ligand_entries_iter(c_idx) {
        if is_excluded_glycan_or_buffer_sugar(entry.code)
            || !is_propagatable_cofactor_class(entry.code)
            || !p3d_entry_qualifies_metal_valence(entry, &soa, c_idx)
        {
            continue;
        }
        match ConsensusCofactorKey::from_code(entry.code) {
            None => return true,
            Some(k) => gated.push(k),
        }
    }
    gated.sort_unstable();
    gated.dedup();
    gated
        .into_iter()
        .any(|k| consensus_cache.admits_key_for_span(p3d, query_span, k))
}

fn has_candidate_3cys_fes_cluster(p3d: &StructureVaultReader, cid: P3dChainId) -> bool {
    p3d.chain_ligand_entries_iter(cid).any(|e| {
        matches!(e.code.as_str(), "SF4" | "F3S")
            && e.chemistry.min_dist_tenth_a != LIGAND_MIN_DIST_UNKNOWN
            && e.chemistry.cys_donors >= 3
    })
}

fn collect_sibling_experimental_holo_cids(
    p3d: &StructureVaultReader,
    consensus_cache: &mut AccessionHoloConsensusCache,
    construct_len: usize,
) -> Vec<P3dChainId> {
    if consensus_cache.probes.is_empty() {
        return Vec::new();
    }
    consensus_cache.ensure_records(p3d);
    let exp_cids: Vec<P3dChainId> = consensus_cache
        .records
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|r| r.cid)
        .collect();
    let view = p3d.index_view();
    let packed_table = p3d.packed_residue_table();
    let mut cids: Vec<P3dChainId> = exp_cids
        .into_iter()
        .filter(|&cid| {
            !is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid) && {
                let sp = CanonicalDomainSpan::from_p3d_chain_for_encoded_probes(
                    &view,
                    cid,
                    &consensus_cache.encoded_probes,
                );
                has_candidate_propagatable_cofactor_with_consensus(p3d, cid, sp, consensus_cache)
            }
        })
        .collect();
    if cids.len() > 1 {
        let len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
        cids.sort_unstable_by_key(|&cid| view.chain_priority_key(cid, Some(len_u16)));
        let (mut seen_entries, mut out) = (
            Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS),
            Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS),
        );
        for cid in cids {
            if let Some(eid) = view.assembly_entry_id(cid) {
                if seen_entries.contains(&eid) {
                    continue;
                }
                seen_entries.push(eid);
            }
            out.push(cid);
            if out.len() >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
        }
        return out;
    }
    cids.truncate(MAX_HOLO_PROPAGATION_SCAN_HITS);
    cids
}

pub(crate) fn accept_propagated_holo_candidate_with_consensus(
    holo_ctx: &PrecomputedCluster3d,
    p3d_opt: Option<&StructureVaultReader>,
    construct_residues: &[Residue],
    is_primary_apo_exp: bool,
    filter: HoloValidationFilter<'_>,
    mut occupancy_gate: Option<&mut HoloOccupancyGate<'_>>,
    seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
) -> Option<ValidatedHoloCofactorResult> {
    let prop = validate_holo_chain_cofactors_filtered(
        holo_ctx,
        p3d_opt,
        construct_residues,
        true,
        filter,
        occupancy_gate.as_deref_mut(),
    );
    if prop.verified_cofactors.is_empty() {
        return None;
    }
    let monoatomic_only = prop
        .verified_cofactors
        .iter()
        .all(|c| c.is_structural_transition_metal() || c.is_catalytic_alkaline_earth_cation());
    if !is_primary_apo_exp || !monoatomic_only {
        return Some(prop);
    }
    let pdb4 = holo_ctx
        .resolved_3d
        .primary_accession
        .as_deref()
        .and_then(|acc| {
            crate::multimer::parse_pdb_id_4_upper(acc.split('_').next().unwrap_or(acc))
        })?;
    let mut replicated = Vec::new();
    for &code in &prop.verified_cofactors {
        if seen_metal_pdb4s
            .iter()
            .any(|&(pc, pp)| pc == code && pp != pdb4)
        {
            replicated.push(code);
        } else if !seen_metal_pdb4s.contains(&(code, pdb4)) {
            seen_metal_pdb4s.push((code, pdb4));
        }
    }
    if replicated.is_empty() {
        return None;
    }
    if replicated.len() < prop.verified_cofactors.len() {
        let filtered = validate_holo_chain_cofactors_filtered(
            holo_ctx,
            p3d_opt,
            construct_residues,
            true,
            HoloValidationFilter {
                allowed_codes: Some(&replicated),
                ..filter
            },
            occupancy_gate,
        );
        return (!filtered.verified_cofactors.is_empty()).then_some(filtered);
    }
    Some(prop)
}

fn merge_direct_inhibitor_cofactors(
    mut prop: ValidatedHoloCofactorResult,
    inhibitor_only_direct: Option<&ValidatedHoloCofactorResult>,
) -> ValidatedHoloCofactorResult {
    if let Some(direct) = inhibitor_only_direct {
        for &c in &direct.verified_cofactors {
            if !prop.verified_cofactors.contains(&c) {
                prop.verified_cofactors.push(c);
            }
        }
        for &e in &direct.verified_cofactor_spans {
            upsert_verified_holo_cofactor_span(&mut prop.verified_cofactor_spans, e);
        }
        prop.cofactor_pocket_mask
            .union_assign(direct.cofactor_pocket_mask.as_ref());
        prop.vetted_construct_contacts
            .extend_merge(&direct.vetted_construct_contacts);
        prop.vetted_primary_atom_contacts
            .clone_from(&direct.vetted_primary_atom_contacts);
        prop.direct_primary_verified_cofactors
            .clone_from(&direct.direct_primary_verified_cofactors);
    }
    prop
}

#[derive(Default)]
struct ResolvedPdomHoloContext {
    has_fes_pdom: bool,
    biotin_pdom_spans: Vec<Option<CanonicalDomainSpan>>,
}

struct HoloResolutionState {
    consensus_cache: AccessionHoloConsensusCache,
    pdom_ctx: Option<ResolvedPdomHoloContext>,
    seen_metal_pdb4s: Vec<(CofactorCode, [u8; 4])>,
}

impl HoloResolutionState {
    fn new(
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
    ) -> Self {
        Self {
            consensus_cache: AccessionHoloConsensusCache::new(primary_3d, afdb_disorder_3d),
            pdom_ctx: None,
            seen_metal_pdb4s: Vec::new(),
        }
    }
}

struct HoloScanEnv<'a> {
    p3d: &'a StructureVaultReader,
    construct_residues: &'a [Residue],
    primary_span: Option<(CanonicalDomainSpan, bool)>,
    is_primary_apo_exp: bool,
    redox_ctx: SecretoryRedoxContext,
}

fn collect_pfam_eb_priors_from_pdom_reader<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    probes: &[String],
    out: &mut ResolvedPdomHoloContext,
) {
    let Some(dom) = reader.domain_sidecar() else {
        return;
    };
    let resolve_label = |fid_raw: u32, sid: SeqId| -> Option<String> {
        pvault_core::types::FamilyId::new(fid_raw)
            .and_then(|fid| reader.metadata().family_name(fid))
            .filter(|n| !n.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                reader
                    .index_view()
                    .cluster_id_for_seq(sid)
                    .and_then(|cid| reader.family_for_cluster(cid))
                    .map(|(_, n)| n.into_owned())
                    .filter(|n| !n.is_empty())
            })
    };
    let mut push = |label: Option<String>, sp1: Option<pvault_core::types::CanonicalSpan1>| {
        let Some(name) = label else {
            return;
        };
        let span = sp1.and_then(|s| {
            let start = s.start_1based().saturating_sub(1);
            let len = s.end_1based().saturating_sub(start);
            (len > 0).then_some(CanonicalDomainSpan { start, len })
        });
        if is_biotin_pdom_family_label(&name) && !out.biotin_pdom_spans.contains(&span) {
            out.biotin_pdom_spans.push(span);
        }
        if !out.has_fes_pdom
            && let Some(cofactor) = pvault_core::types::lookup_pfam_obligate_cofactor(&name)
            && canonical_cofactor_chemical_group(cofactor.label, cofactor.cofactor_class)
                == Some(CanonicalCofactorGroup::IronSulfur)
        {
            out.has_fes_pdom = true;
        }
    };
    for probe in probes.iter().filter(|p| !p.is_empty()) {
        if let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
            reader,
            probe,
            &[],
            None,
            pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
        ) && !loci.is_empty()
        {
            for l in loci {
                push(resolve_label(l.family_id, l.seq_id), l.canon_span_1based);
            }
            continue;
        }
        let lim = std::num::NonZeroU32::new(64).unwrap_or(std::num::NonZeroU32::MIN);
        for (sid, acc) in reader.metadata().scan_accession_prefix(probe, lim) {
            if pvault_storage::pdom::extract_uniprot_protein_stem(&acc).eq_ignore_ascii_case(probe)
            {
                push(resolve_label(0, sid), dom.domain_span1_for_seq(sid));
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_pfam_eb_cofactors_for_probes(self, probes: &[String]) -> ResolvedPdomHoloContext {
        let mut out = ResolvedPdomHoloContext::default();
        if probes.is_empty() {
            return out;
        }
        collect_pfam_eb_priors_from_pdom_reader(self.reader(), probes, &mut out);
        for dom in self.domain_vaults() {
            collect_pfam_eb_priors_from_pdom_reader(dom.as_ref(), probes, &mut out);
        }
        if let Some(rev) = self.reviewed_reference_vault() {
            collect_pfam_eb_priors_from_pdom_reader(rev.as_ref(), probes, &mut out);
        }
        out
    }

    fn ensure_pdom_holo_ctx(self, state: &mut HoloResolutionState) -> &ResolvedPdomHoloContext {
        state.pdom_ctx.get_or_insert_with(|| {
            self.resolve_pfam_eb_cofactors_for_probes(&state.consensus_cache.probes)
        })
    }

    fn prepare_span_validation_gates(
        self,
        codes: &[CofactorCode],
        p3d_opt: Option<&StructureVaultReader>,
        span: (CanonicalDomainSpan, bool),
        redox_ctx: SecretoryRedoxContext,
        state: &mut HoloResolutionState,
    ) -> (Option<SpanHoloConsensus>, GshRedoxGuard, bool) {
        let cons_opt = p3d_opt.and_then(|p3d| {
            codes
                .iter()
                .any(|&c| ConsensusCofactorKey::from_code(c).is_some())
                .then(|| {
                    state
                        .consensus_cache
                        .build_span_consensus_for_codes(p3d, span.0, codes)
                })
        });
        let gsh_guard = state
            .consensus_cache
            .gsh_guard_for_codes(p3d_opt, span.0, codes, redox_ctx);
        let biotin_ok = codes.iter().any(|c| c.as_str() == "BTN")
            && self
                .ensure_pdom_holo_ctx(state)
                .biotin_pdom_spans
                .iter()
                .any(|sp| sp.is_none_or(|s| !span.1 || s.overlaps(span.0)));
        (cons_opt, gsh_guard, biotin_ok)
    }

    fn evaluate_loaded_holo_candidate(
        self,
        holo_ctx: &PrecomputedCluster3d,
        env: &HoloScanEnv<'_>,
        span: (CanonicalDomainSpan, bool),
        allowed_codes: Option<&[CofactorCode]>,
        prebuilt_proj: Option<&AtomConstructProjection>,
        state: &mut HoloResolutionState,
    ) -> Option<ValidatedHoloCofactorResult> {
        let (cons_opt, gsh_guard, biotin_ok) = self.prepare_span_validation_gates(
            &holo_ctx.resolved_3d.bound_cofactors,
            Some(env.p3d),
            span,
            env.redox_ctx,
            state,
        );
        let HoloResolutionState {
            consensus_cache,
            seen_metal_pdb4s,
            ..
        } = state;
        let mut gate = HoloOccupancyGate {
            p3d_opt: Some(env.p3d),
            query_span: span.0,
            consensus_cache,
        };
        accept_propagated_holo_candidate_with_consensus(
            holo_ctx,
            Some(env.p3d),
            env.construct_residues,
            env.is_primary_apo_exp,
            HoloValidationFilter {
                allowed_codes,
                consensus: cons_opt.as_ref(),
                gsh_guard,
                biotin_pdom_corroborated: biotin_ok,
                prebuilt_proj,
            },
            Some(&mut gate),
            seen_metal_pdb4s,
        )
    }

    fn scan_homolog_hits(
        self,
        env: &HoloScanEnv<'_>,
        sibling_cids: &[P3dChainId],
        hits: &[P3dStructuralSearchHitDto],
        track: HoloPropagationTrack,
        state: &mut HoloResolutionState,
    ) -> Option<ValidatedHoloCofactorResult> {
        let view = env.p3d.index_view();
        let packed_table = env.p3d.packed_residue_table();
        let mut scanned = 0usize;
        for hit in hits {
            if scanned >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
            let hit_ok = match track {
                HoloPropagationTrack::StandardHighId => {
                    hit.pct_id_1d >= HOLO_PROPAGATION_MIN_PCT_ID
                }
                HoloPropagationTrack::ConservedFeSClusterHomolog => {
                    hit.pct_id_1d >= FES_HOMOLOG_MIN_PCT_ID
                        && hit.cov_query >= FES_HOMOLOG_MIN_COV_QUERY
                }
            };
            if !hit_ok {
                continue;
            }
            let Some(cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if sibling_cids.contains(&cid)
                || !view
                    .soa_3d()
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                || is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid)
            {
                continue;
            }
            let cid_span = CanonicalDomainSpan::from_p3d_chain_for_encoded_probes(
                &view,
                cid,
                &state.consensus_cache.encoded_probes,
            );
            let same_acc = state
                .consensus_cache
                .matches_probe(env.p3d.secondary_accession(cid))
                || view.chain_ref_segments(cid).iter().any(|s| {
                    state
                        .consensus_cache
                        .matches_probe(Some(s.ref_accession_str()))
                });
            let pre_span = if same_acc {
                (cid_span, cid_span.len > 0)
            } else {
                env.primary_span.unwrap_or((cid_span, false))
            };
            let prefilter_ok = match track {
                HoloPropagationTrack::StandardHighId => {
                    has_candidate_propagatable_cofactor_with_consensus(
                        env.p3d,
                        cid,
                        pre_span.0,
                        &mut state.consensus_cache,
                    )
                }
                HoloPropagationTrack::ConservedFeSClusterHomolog => {
                    has_candidate_3cys_fes_cluster(env.p3d, cid)
                }
            };
            if !prefilter_ok {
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
            let post_span = if same_acc {
                CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
                    &holo_ctx,
                    env.construct_residues,
                )
            } else {
                pre_span
            };
            let allowed = match track {
                HoloPropagationTrack::StandardHighId => None,
                HoloPropagationTrack::ConservedFeSClusterHomolog => Some(FES_3CYS_CODES.as_slice()),
            };
            if let Some(res) =
                self.evaluate_loaded_holo_candidate(&holo_ctx, env, post_span, allowed, None, state)
            {
                return Some(res);
            }
        }
        None
    }

    fn validate_direct_primary_cofactors(
        self,
        p3d_ctx: &PrecomputedCluster3d,
        p3d_opt: Option<&StructureVaultReader>,
        construct_residues: &[Residue],
        redox_ctx: SecretoryRedoxContext,
        state: &mut HoloResolutionState,
    ) -> ValidatedHoloCofactorResult {
        let span = CanonicalDomainSpan::from_precomputed_for_query_with_provenance(
            p3d_ctx,
            construct_residues,
        );
        let (direct_cons, gsh_guard, biotin_ok) = self.prepare_span_validation_gates(
            &p3d_ctx.resolved_3d.bound_cofactors,
            p3d_opt,
            span,
            redox_ctx,
            state,
        );
        let mut gate = HoloOccupancyGate {
            p3d_opt,
            query_span: span.0,
            consensus_cache: &mut state.consensus_cache,
        };
        validate_holo_chain_cofactors_filtered(
            p3d_ctx,
            p3d_opt,
            construct_residues,
            false,
            HoloValidationFilter {
                allowed_codes: None,
                consensus: direct_cons.as_ref(),
                gsh_guard,
                biotin_pdom_corroborated: biotin_ok,
                prebuilt_proj: None,
            },
            Some(&mut gate),
        )
    }

    fn scan_sibling_cids(
        self,
        env: &HoloScanEnv<'_>,
        sibling_cids: &[P3dChainId],
        state: &mut HoloResolutionState,
    ) -> Option<ValidatedHoloCofactorResult> {
        for &cid in sibling_cids {
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty()
                || is_unmodeled_or_low_complexity_p3d_template(&holo_ctx)
            {
                continue;
            }
            let active = holo_ctx.active_3d_residues();
            let tpl = &active[..holo_ctx.atoms0.len().min(active.len())];
            let proj =
                AtomConstructProjection::<Construct>::build(&holo_ctx, env.construct_residues);
            let cov = proj.projected_identity_and_coverage(tpl, env.construct_residues, 0);
            if cov.aligned_pairs < 30
                || cov.exact_matches.saturating_mul(100)
                    < cov
                        .aligned_pairs
                        .saturating_mul(usize::from(HOLO_PROPAGATION_MIN_PCT_ID))
            {
                continue;
            }
            let sp = CanonicalDomainSpan::from_precomputed_with_projection(&holo_ctx, &proj);
            if let Some(res) =
                self.evaluate_loaded_holo_candidate(&holo_ctx, env, sp, None, Some(&proj), state)
            {
                return Some(res);
            }
        }
        None
    }

    pub(crate) fn resolve_validated_chain_holo_cofactors(
        self,
        construct_residues: &[Residue],
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
        chain_p3d_hits: &[P3dStructuralSearchHitDto],
        redox_ctx: SecretoryRedoxContext,
    ) -> ValidatedHoloCofactorResult {
        if is_low_complexity_sequence(construct_residues) {
            return ValidatedHoloCofactorResult::empty(construct_residues.len());
        }
        let mut state = HoloResolutionState::new(primary_3d, afdb_disorder_3d);
        let p3d_opt = self.structure_vault().map(std::sync::Arc::as_ref);
        let mut inhibitor_only_direct: Option<ValidatedHoloCofactorResult> = None;

        if let Some(p3d_ctx) = primary_3d
            && !p3d_ctx.resolved_3d.bound_cofactors.is_empty()
            && !is_unmodeled_or_low_complexity_p3d_template(p3d_ctx)
        {
            let direct = self.validate_direct_primary_cofactors(
                p3d_ctx,
                p3d_opt,
                construct_residues,
                redox_ctx,
                &mut state,
            );
            if !direct.verified_cofactors.is_empty() {
                if direct.verified_cofactors.iter().any(|c| {
                    c.classify_cofactor()
                        .is_some_and(|cl| cl != CofactorClass::SmallMoleculeLigandOrInhibitor)
                }) {
                    return direct;
                }
                inhibitor_only_direct = Some(direct);
            }
        }

        let Some(p3d) = p3d_opt else {
            return inhibitor_only_direct
                .unwrap_or_else(|| ValidatedHoloCofactorResult::empty(construct_residues.len()));
        };
        let is_primary_apo_exp = primary_3d.is_some_and(|p| {
            p.resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        });
        let env = HoloScanEnv {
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
        };
        if let Some(res) =
            self.propagate_holo_from_p3d(&env, primary_3d, chain_p3d_hits, &mut state)
        {
            return merge_direct_inhibitor_cofactors(res, inhibitor_only_direct.as_ref());
        }
        inhibitor_only_direct
            .unwrap_or_else(|| ValidatedHoloCofactorResult::empty(construct_residues.len()))
    }

    fn propagate_holo_from_p3d(
        self,
        env: &HoloScanEnv<'_>,
        primary_3d: Option<&PrecomputedCluster3d>,
        chain_p3d_hits: &[P3dStructuralSearchHitDto],
        state: &mut HoloResolutionState,
    ) -> Option<ValidatedHoloCofactorResult> {
        let sibling_cids = collect_sibling_experimental_holo_cids(
            env.p3d,
            &mut state.consensus_cache,
            env.construct_residues.len(),
        );
        if let Some(res) = self.scan_sibling_cids(env, &sibling_cids, state) {
            return Some(res);
        }
        if let Some(res) = self.scan_homolog_hits(
            env,
            &sibling_cids,
            chain_p3d_hits,
            HoloPropagationTrack::StandardHighId,
            state,
        ) {
            return Some(res);
        }
        if !env.is_primary_apo_exp {
            return self
                .scan_homolog_hits(
                    env,
                    &sibling_cids,
                    chain_p3d_hits,
                    HoloPropagationTrack::ConservedFeSClusterHomolog,
                    state,
                )
                .or_else(|| {
                    self.scan_fes_pdom_experimental_homologs(env, primary_3d, &sibling_cids, state)
                });
        }
        None
    }

    fn scan_fes_pdom_experimental_homologs(
        self,
        env: &HoloScanEnv<'_>,
        primary_3d: Option<&PrecomputedCluster3d>,
        sibling_cids: &[P3dChainId],
        state: &mut HoloResolutionState,
    ) -> Option<ValidatedHoloCofactorResult> {
        use pvault_query::reader::search_3di::StructureVaultSearchExt;
        use pvault_storage::p3d::{P3dSourceFilter, P3dStructuralQueryInput};

        if !self.ensure_pdom_holo_ctx(state).has_fes_pdom {
            return None;
        }
        let query_input = if let Some(p) = primary_3d
            && let Some(states_3di) = p.resolved_3d.states_3di.as_deref()
            && states_3di.len() == env.construct_residues.len()
        {
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues: env.construct_residues,
                states_3di,
                query_frame: Some(&p.resolved_3d.ensemble.state0),
            }
        } else {
            P3dStructuralQueryInput::BySequenceOnly {
                residues: env.construct_residues,
            }
        };
        let limit = std::num::NonZeroU32::new(16).unwrap_or(std::num::NonZeroU32::MIN);
        let exp_hits = env
            .p3d
            .search_3di_homologs_with_filter(
                query_input,
                0,
                limit,
                P3dSourceFilter::ExperimentalOnly,
            )
            .ok()?;
        self.scan_homolog_hits(
            env,
            sibling_cids,
            &exp_hits,
            HoloPropagationTrack::ConservedFeSClusterHomolog,
            state,
        )
    }
}

// =============================================================================
// Canonical Chemical-Species Grouping & Permutation-Invariant Cofactor Upsert
// =============================================================================

const COFACTOR_TEXT_GROUP_RULES: &[(&[&str], CanonicalCofactorGroup)] = &[
    (
        &[
            "fe-s",
            "4fe-4s",
            "2fe-2s",
            "3fe-4s",
            "iron-sulfur",
            "iron sulfur",
            "rieske",
            "radical sam",
        ],
        CanonicalCofactorGroup::IronSulfur,
    ),
    (
        &[
            "heme",
            "haem",
            "porphyrin",
            "siroheme",
            "cytochrome c",
            "cytochrome p450",
        ],
        CanonicalCofactorGroup::Heme,
    ),
    (&["zn2+", "zn(2+)", "zinc"], CanonicalCofactorGroup::Zinc),
    (&["fe2+", "fe3+", "iron"], CanonicalCofactorGroup::Iron),
    (&["cu2+", "cu+", "copper"], CanonicalCofactorGroup::Copper),
    (&["mg2+", "magnesium"], CanonicalCofactorGroup::Magnesium),
    (&["mn2+", "manganese"], CanonicalCofactorGroup::Manganese),
    (&["ca2+", "calcium"], CanonicalCofactorGroup::Calcium),
    (&["co2+", "cobalt"], CanonicalCofactorGroup::Cobalt),
    (
        &["ni2+", "ni(2+)", "nickel", "coenzyme f430"],
        CanonicalCofactorGroup::Nickel,
    ),
    (&["flavin"], CanonicalCofactorGroup::Flavin),
    (&["plp", "pyridoxal"], CanonicalCofactorGroup::Plp),
    (&["thiamine", "tpp"], CanonicalCofactorGroup::Thiamine),
    (&["biotin"], CanonicalCofactorGroup::Biotin),
    (&["cobalamin", "b12"], CanonicalCofactorGroup::Cobalamin),
    (&["molybdopterin"], CanonicalCofactorGroup::Molybdopterin),
    (&["pyrroloquinoline"], CanonicalCofactorGroup::Pqq),
    (
        &["tetrahydrobiopterin"],
        CanonicalCofactorGroup::Tetrahydrobiopterin,
    ),
    (
        &["phosphopantetheine"],
        CanonicalCofactorGroup::Phosphopantetheine,
    ),
    (&["nad(p)", "nadp", "nadh"], CanonicalCofactorGroup::Nad),
    (&["s-adenosyl"], CanonicalCofactorGroup::Sam),
    (&["coenzyme a"], CanonicalCofactorGroup::Coa),
];

#[must_use]
pub(crate) fn canonical_cofactor_chemical_group(
    label: &str,
    class: CofactorClass,
) -> Option<CanonicalCofactorGroup> {
    use CanonicalCofactorGroup as G;
    let trimmed = label.trim();
    if let Some(g) = CofactorCode::from_ascii_trimmed(trimmed).and_then(|c| c.canonical_group()) {
        return Some(g);
    }
    if class == CofactorClass::SmallMoleculeLigandOrInhibitor {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    if low.contains('/') {
        if low == "zn2+ / structural metal" {
            return Some(G::Zinc);
        }
        return (low.contains("gtp") && low.contains("gdp") && !low.contains("mg"))
            .then_some(G::GuanineNucleotide);
    }
    if low.contains("mo-3fe-4s") || low.contains("femo") {
        return None;
    }
    if matches!(low.as_str(), "fad" | "fmn") {
        return Some(G::Flavin);
    }
    if low == "pqq" {
        return Some(G::Pqq);
    }
    COFACTOR_TEXT_GROUP_RULES
        .iter()
        .find_map(|&(needles, g)| needles.iter().any(|n| low.contains(n)).then_some(g))
}

pub(crate) fn extend_unique_sorted_chain_ids(dst: &mut Vec<u32>, src: &[u32]) {
    if !src.is_empty() {
        dst.extend(src.iter().copied().filter(|&id| id > 0));
        dst.sort_unstable();
        dst.dedup();
    }
}

fn merge_cofactor_metadata(
    dst: &mut crate::dto::CofactorAnnotationDto,
    src: &crate::dto::CofactorAnnotationDto,
) {
    extend_unique_sorted_chain_ids(&mut dst.chain_ids, &src.chain_ids);
    dst.bayesian_posterior =
        merge_cofactor_bayesian_posterior(dst.bayesian_posterior, src.bayesian_posterior);
    dst.pdb_holo_occupancy =
        merge_pdb_holo_occupancy(dst.pdb_holo_occupancy, src.pdb_holo_occupancy);
    dst.fe_s_ligation_support = dst
        .fe_s_ligation_support
        .merge_stronger(src.fe_s_ligation_support);
}

#[derive(Default)]
struct AbsorbedCofactorMeta {
    chain_ids: Vec<u32>,
    bayesian_posterior: Option<CofactorBayesianPosterior>,
    pdb_holo_occupancy: Option<PdbHoloOccupancy>,
    fe_s_ligation_support: Option<crate::dto::FeSLigationSupport>,
}

impl AbsorbedCofactorMeta {
    fn absorb(&mut self, src: &crate::dto::CofactorAnnotationDto) {
        self.chain_ids.extend_from_slice(&src.chain_ids);
        self.bayesian_posterior =
            merge_cofactor_bayesian_posterior(self.bayesian_posterior, src.bayesian_posterior);
        self.pdb_holo_occupancy =
            merge_pdb_holo_occupancy(self.pdb_holo_occupancy, src.pdb_holo_occupancy);
        self.fe_s_ligation_support = Some(match self.fe_s_ligation_support {
            Some(cur) => cur.merge_stronger(src.fe_s_ligation_support),
            None => src.fe_s_ligation_support,
        });
    }

    fn apply_into(self, dst: &mut crate::dto::CofactorAnnotationDto) {
        extend_unique_sorted_chain_ids(&mut dst.chain_ids, &self.chain_ids);
        dst.bayesian_posterior =
            merge_cofactor_bayesian_posterior(dst.bayesian_posterior, self.bayesian_posterior);
        dst.pdb_holo_occupancy =
            merge_pdb_holo_occupancy(dst.pdb_holo_occupancy, self.pdb_holo_occupancy);
        if let Some(sup) = self.fe_s_ligation_support {
            dst.fe_s_ligation_support = dst.fe_s_ligation_support.merge_stronger(sup);
        }
    }
}

fn absorb_lower_provenance_group(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    group: CanonicalCofactorGroup,
    min_prov: crate::dto::CofactorProvenance,
) -> AbsorbedCofactorMeta {
    let mut absorbed = AbsorbedCofactorMeta::default();
    for e in cofactors.iter() {
        if e.provenance < min_prov
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        {
            absorbed.absorb(e);
        }
    }
    cofactors.retain(|e| {
        !(e.provenance < min_prov
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group))
    });
    absorbed
}

fn merge_into_existing_cofactor_annotation(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    idx: usize,
    ann: &crate::dto::CofactorAnnotationDto,
    group_opt: Option<CanonicalCofactorGroup>,
) {
    merge_cofactor_metadata(&mut cofactors[idx], ann);
    if ann.provenance > cofactors[idx].provenance {
        let up = ann.provenance;
        cofactors[idx].provenance = up;
        cofactors[idx].verified_3d = up.is_verified_3d();
        if ann.binding_span.is_some() {
            cofactors[idx].binding_span = ann.binding_span;
        }
        if let Some(group) = group_opt {
            let absorbed = absorb_lower_provenance_group(cofactors, group, up);
            if let Some(e) = cofactors
                .iter_mut()
                .find(|e| e.label == ann.label && e.cofactor_class == ann.cofactor_class)
            {
                absorbed.apply_into(e);
            }
        }
    } else if ann.provenance == cofactors[idx].provenance {
        cofactors[idx].binding_span =
            ConstructSpan1::union_opt(cofactors[idx].binding_span, ann.binding_span);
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
    let existing_idx = cofactors.iter().position(|e| {
        e.label == ann.label
            && e.cofactor_class == ann.cofactor_class
            && match (e.binding_span, ann.binding_span) {
                (Some(sa), Some(sb)) if e.provenance == ann.provenance => {
                    sa.start_1based() <= sb.end_1based() && sb.start_1based() <= sa.end_1based()
                }
                _ => true,
            }
    });
    if let Some(idx) = existing_idx {
        merge_into_existing_cofactor_annotation(cofactors, idx, &ann, group_opt);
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
            merge_cofactor_metadata(e, &ann);
            had_higher = true;
        }
    }
    if had_higher {
        return;
    }
    absorb_lower_provenance_group(cofactors, group, ann.provenance).apply_into(&mut ann);
    if ann.provenance != crate::dto::CofactorProvenance::PdbHolo
        && let Some(ex) = cofactors.iter_mut().find(|e| {
            e.provenance == ann.provenance
                && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        })
    {
        if (ann.label.len(), ann.label.as_str()) < (ex.label.len(), ex.label.as_str()) {
            merge_cofactor_metadata(&mut ann, ex);
            ann.binding_span = ConstructSpan1::union_opt(ann.binding_span, ex.binding_span);
            *ex = ann;
        } else {
            merge_cofactor_metadata(ex, &ann);
            ex.binding_span = ConstructSpan1::union_opt(ex.binding_span, ann.binding_span);
        }
        return;
    }
    cofactors.push(ann);
}

#[inline]
#[must_use]
pub(crate) fn annotation_from_verified_3d_code(
    code: CofactorCode,
) -> Option<crate::dto::CofactorAnnotationDto> {
    annotation_from_verified_3d_entry(VerifiedHoloCofactor {
        code,
        binding_span: None,
        pdb_holo_occupancy: None,
    })
}

#[inline]
#[must_use]
pub(super) fn annotation_from_verified_3d_entry(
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
        bayesian_posterior: None,
        pdb_holo_occupancy: entry.pdb_holo_occupancy,
        fe_s_ligation_support: crate::dto::FeSLigationSupport::VerifiedOrMotifSupported,
    })
}

#[inline]
#[must_use]
pub(super) fn annotation_from_cofactor_hint(
    hint: &str,
    provenance: crate::dto::CofactorProvenance,
) -> crate::dto::CofactorAnnotationDto {
    crate::dto::CofactorAnnotationDto {
        label: hint.to_owned(),
        cofactor_class: pvault_core::types::classify_cofactor_hint(hint),
        provenance,
        verified_3d: provenance.is_verified_3d(),
        binding_span: None,
        chain_ids: Vec::new(),
        bayesian_posterior: None,
        pdb_holo_occupancy: None,
        fe_s_ligation_support: crate::dto::FeSLigationSupport::VerifiedOrMotifSupported,
    }
}

/// Returns `true` when a cofactor label denotes an O2-labile Fe-S cluster that triggers
/// `FE_S_CLUSTER_O2_LABILE_WARN` (`INV-SEAM-7`, `INV-W2A-FES-3CYS-4` single source of truth).
///
/// Explicitly excludes aerobic mu-oxo-diiron (`FEO`, e.g. RNR R2 / hemerythrin / sMMO), which
/// requires dioxygen rather than being O2-labile.
#[inline]
#[must_use]
pub(crate) fn is_o2_labile_fes_hint(raw: &str) -> bool {
    let trimmed = raw.trim();
    if let Some(code) = pvault_core::types::CofactorCode::from_ascii_trimmed(trimmed)
        && code.is_polynuclear_fe_s_cluster()
        && code.as_str() != "FEO"
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("radical sam")
        || lower.contains("4fe-4s")
        || lower.contains("3fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("rieske")
}

/// Returns `true` iff a single `'/'`-delimited prosthetic metal label token denotes a soft $d^{10}$
/// `Zn`/`Cd`/`Cu` (including dinuclear `CUA`) or explicit mononuclear `Fe`-thiolate center
/// (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`), intentionally excluding generic non-thiolate `"iron"`
/// prose (e.g., `"non-heme iron"`, `"di-iron"`).
fn token_is_soft_thiolate_metal(tok: &str, class: CofactorClass) -> bool {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return false;
    }
    if matches!(
        canonical_cofactor_chemical_group(trimmed, class),
        Some(CanonicalCofactorGroup::Zinc | CanonicalCofactorGroup::Copper)
    ) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(lower.as_str(), "cd" | "cua" | "fe" | "fe2")
        || lower.contains("cd2+")
        || lower.contains("cadmium")
        || lower.contains("fe2+")
        || lower.contains("fe3+")
        || lower.contains("fe(2+)")
        || lower.contains("rubredoxin")
}

/// Exempts soft $d^{10}$ `Zn`/`Cd`/`Cu` and mononuclear `Fe`-thiolate cages from oxidizing
/// `SHuffle`/`Origami` recommendations (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
#[must_use]
pub(super) fn has_soft_thiolate_metal_cage(
    cofactors: &[crate::dto::CofactorAnnotationDto],
    surf: &crate::dto::ChainSurfaceAuditDto,
) -> bool {
    if surf.metal_coordinated_cysteines_count >= 3 {
        return true;
    }
    surf.metal_coordinated_cysteines_count >= 2
        && cofactors.iter().any(|cf| {
            cf.cofactor_class == CofactorClass::ProstheticMetalOrRedox
                && cf
                    .label
                    .split('/')
                    .any(|tok| token_is_soft_thiolate_metal(tok, cf.cofactor_class))
        })
}

/// Returns `true` iff `cofactors` contains a flavin prosthetic cofactor (`FAD`, `FMN`, or
/// `"flavin"`) via canonical chemical-group matching (`RW-7`).
#[inline]
#[must_use]
pub(super) fn has_flavin_prosthetic_cofactor(
    cofactors: &[crate::dto::CofactorAnnotationDto],
) -> bool {
    cofactors.iter().any(|cf| {
        canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
            == Some(CanonicalCofactorGroup::Flavin)
    })
}

/// Returns `true` iff `cofactors` contains a pyridine nucleotide cofactor (`NAD`, `NAP`, `NAI`,
/// `NDP`, or `"NAD(P)"`) via canonical chemical-group matching (`RW-7`).
#[inline]
#[must_use]
pub(super) fn has_nad_cofactor(cofactors: &[crate::dto::CofactorAnnotationDto]) -> bool {
    cofactors.iter().any(|cf| {
        canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
            == Some(CanonicalCofactorGroup::Nad)
    })
}

#[cfg(test)]
mod tier1_molybdopterin_tests {
    use super::*;
    use pvault_core::types::{CanonicalCofactorGroup, CofactorCode, Construct, Residue};

    fn make_atom(x: f32, y: f32, z: f32) -> pvault_3d::nerf::BackboneResidueAtoms {
        pvault_3d::nerf::BackboneResidueAtoms {
            n: [x - 1.2, y, z],
            ca: [x, y, z],
            c: [x + 1.2, y, z],
            o: [x + 1.2, y + 1.2, z],
            cb: [x, y - 1.4, z],
        }
    }

    #[test]
    fn tier1_6mo_pgd_colocalized_single_ligand_verified_and_standalone_6mo_rejected() {
        let code_6mo = CofactorCode::from_ascii_trimmed("6MO").expect("6MO");
        let code_pgd = CofactorCode::from_ascii_trimmed("PGD").expect("PGD");
        assert_eq!(
            code_6mo.canonical_group(),
            Some(CanonicalCofactorGroup::Molybdopterin)
        );
        assert_eq!(
            code_pgd.canonical_group(),
            Some(CanonicalCofactorGroup::Molybdopterin)
        );
        assert!(is_colocalized_molybdopterin_mo_center(code_6mo));
        assert!(is_organic_non_heme_cofactor(code_pgd));
        assert!(!is_organic_non_heme_cofactor(code_6mo));

        // 12-residue synthetic pocket: Ser5 coordinates 6MO, atoms 0..8 coordinate PGD (spatially
        // co-localized within 4.5 A), and atom 11 is far away (60 A) for a standalone 6MO check.
        let mut atoms0 = Vec::new();
        for i in 0..11 {
            atoms0.push(make_atom((i as f32) * 1.5, 0.0, 0.0));
        }
        atoms0.push(make_atom(60.0, 0.0, 0.0));
        let seq = vec![
            Residue::A,
            Residue::G,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::S, // Ser5 coordinating 6MO
            Residue::T,
            Residue::N,
            Residue::D,
            Residue::K,
            Residue::R,
            Residue::S, // distant Ser11
        ];
        let proj = AtomConstructProjection::<Construct>::identity(seq.len());
        let template_sg_disulfide_mask = vec![false; seq.len()];
        let env = SiteEvalEnv {
            atoms0: &atoms0,
            template_residues: &seq,
            template_sg_disulfide_mask: &template_sg_disulfide_mask,
            construct_residues: &seq,
            proj: &proj,
            is_propagated_template: false,
            gsh_guard: GshRedoxGuard::default(),
            ca_blocks: std::cell::OnceCell::new(),
        };

        let make_pgd_site = || ResolvedLigandSite {
            code: code_pgd,
            chemistry: RawLigandChemistryDesc::default(),
            atoms: Cow::Owned(vec![0, 1, 2, 3, 4, 5, 6, 7]),
            originally_empty_contacts: false,
        };
        let colocalized_6mo = ResolvedLigandSite {
            code: code_6mo,
            chemistry: RawLigandChemistryDesc::default(),
            atoms: Cow::Owned(vec![5]),
            originally_empty_contacts: false,
        };
        let sites_coloc = vec![make_pgd_site(), colocalized_6mo];
        let (accepted_coloc, organic_coloc) = evaluate_resolved_sites(&sites_coloc, &env);
        assert_eq!(organic_coloc, vec![0]);
        assert!(
            accepted_coloc.iter().any(|a| a.code == code_pgd),
            "PGD pterin site must validate: {accepted_coloc:?}"
        );
        assert!(
            accepted_coloc
                .iter()
                .any(|a| a.code == code_6mo && a.co_assisted_only),
            "Co-localized 1-ligand Ser192-style 6MO must validate alongside PGD: {accepted_coloc:?}"
        );

        // Standalone distant 6MO without a spatially co-localized pterin MUST NOT validate.
        let distant_6mo = ResolvedLigandSite {
            code: code_6mo,
            chemistry: RawLigandChemistryDesc::default(),
            atoms: Cow::Owned(vec![11]),
            originally_empty_contacts: false,
        };
        let (accepted_distant, _) = evaluate_resolved_sites(&[make_pgd_site(), distant_6mo], &env);
        assert!(
            !accepted_distant.iter().any(|a| a.code == code_6mo),
            "Non-colocalized 6MO must be rejected: {accepted_distant:?}"
        );
        let standalone_6mo = ResolvedLigandSite {
            code: code_6mo,
            chemistry: RawLigandChemistryDesc::default(),
            atoms: Cow::Owned(vec![5]),
            originally_empty_contacts: false,
        };
        let (accepted_alone, _) = evaluate_resolved_sites(&[standalone_6mo], &env);
        assert!(
            accepted_alone.is_empty(),
            "Standalone 6MO without pterin cofactor must be rejected: {accepted_alone:?}"
        );
    }

    #[test]
    fn metal_valence_delegation_matches_classify_and_lazily_checks_organic_co_assist() {
        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        let mg = CofactorCode::from_ascii_trimmed("MG").expect("MG");
        let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
        let unknown = RawLigandChemistryDesc {
            min_dist_tenth_a: LIGAND_MIN_DIST_UNKNOWN,
            ..RawLigandChemistryDesc::default()
        };
        let strong_3 = RawLigandChemistryDesc {
            min_dist_tenth_a: 21,
            donor_atom_count: 3,
            his_asp_glu_donors: 2,
            ..RawLigandChemistryDesc::default()
        };
        let weak_1 = RawLigandChemistryDesc {
            min_dist_tenth_a: 22,
            donor_atom_count: 1,
            his_asp_glu_donors: 1,
            ..RawLigandChemistryDesc::default()
        };
        let zero = RawLigandChemistryDesc {
            min_dist_tenth_a: 22,
            ..RawLigandChemistryDesc::default()
        };
        let check = |code, chem, assist_val: bool, expect_ok: bool, expect_probed: bool| {
            let mut probed = false;
            let got = metal_entry_qualifies_with_lazy_co_assist(code, chem, || {
                probed = true;
                assist_val
            });
            assert_eq!(got, expect_ok, "code={code:?} assist={assist_val}");
            assert_eq!(probed, expect_probed, "lazy probe mismatch for {code:?}");
        };
        check(fad, zero, false, true, false);
        check(mg, unknown, false, true, false);
        check(mg, strong_3, false, true, false);
        check(zn, strong_3, false, true, false);
        check(zn, weak_1, true, false, false);
        check(mg, zero, true, false, false);
        check(mg, weak_1, true, true, true);
        check(mg, weak_1, false, false, true);
    }

    #[test]
    fn alkaline_ca_neighbors_10a_block_aabb_matches_linear_scan_large_and_nonfinite() {
        let n = 450usize;
        let mut atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
            .map(|i| {
                let angle = (i as f32) * 0.37;
                let r = ((i % 19) as f32) * 2.4;
                let z = ((i / 19) as f32) * 3.9;
                let ca = [r * angle.cos(), r * angle.sin(), z];
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [ca[0] - 1.0, ca[1], ca[2]],
                    ca,
                    c: [ca[0] + 1.0, ca[1], ca[2]],
                    o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
                    cb: [ca[0], ca[1] + 1.5, ca[2]],
                }
            })
            .collect();
        // Exact 10.0 Å boundary neighbor plus NaN/Inf atoms inside populated blocks.
        atoms0[300].ca = [atoms0[40].ca[0] + 10.0, atoms0[40].ca[1], atoms0[40].ca[2]];
        atoms0[45].ca = [f32::NAN, 1.0, 2.0];
        atoms0[180].ca = [f32::NEG_INFINITY, 0.0, 0.0];
        let blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&atoms0, |a| a.ca);

        let donors = [40usize, 120, 240, 399];
        let linear = compute_alkaline_mean_ca_neighbors_10a(&atoms0, &donors, None);
        let pruned = compute_alkaline_mean_ca_neighbors_10a(&atoms0, &donors, Some(&blocks));
        assert_eq!(
            pruned.to_bits(),
            linear.to_bits(),
            "0-ULP CaBlockAabb parity failed: pruned={pruned} linear={linear}"
        );
        assert!(pruned > 0.0);

        // Non-finite donor anchor must return exact 0.0 in both modes.
        let nonfinite_donors = [40usize, 45];
        assert_eq!(
            compute_alkaline_mean_ca_neighbors_10a(&atoms0, &nonfinite_donors, Some(&blocks))
                .to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            compute_alkaline_mean_ca_neighbors_10a(&atoms0, &nonfinite_donors, None).to_bits(),
            0.0f32.to_bits()
        );

        // Regression test for FMA (dist_sq) vs. non-FMA (CaBlockAabb::min_dist_sq_to_point)
        // 2-ULP rounding divergence right on the 100.0 Å² boundary:
        //   dist_sq(b, origin) == 100.0 (0x42c8_0000), while non-FMA block distance == 100.000015 (0x42c8_0002).
        let origin = [0.0_f32, 0.0, 0.0];
        let fma_boundary = [
            f32::from_bits(0x40b8_c075),
            f32::from_bits(0x40b8_c089),
            f32::from_bits(0x40b8_c09d),
        ];
        assert!(
            dist_sq(fma_boundary, origin) <= ALKALINE_BURIAL_CA_RADIUS_SQ,
            "FMA dist_sq must accept exact 100.0 boundary counterexample"
        );
        let far = [1000.0_f32, 1000.0, 1000.0];
        let mut fma_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
            .map(|_| pvault_3d::nerf::BackboneResidueAtoms {
                n: far,
                ca: far,
                c: far,
                o: far,
                cb: far,
            })
            .collect();
        fma_atoms[40].ca = origin;
        // Isolate the FMA boundary point in its own 16-atom block (block 25 = atoms 400..416)
        // with all other block atoms >= fma_boundary so block.min == fma_boundary.
        fma_atoms[400].ca = fma_boundary;
        let fma_blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&fma_atoms, |a| a.ca);
        assert!(
            fma_blocks[25].min_dist_sq_to_point(origin) > ALKALINE_BURIAL_CA_RADIUS_SQ,
            "block 25 non-FMA min_dist_sq_to_point must exceed 100.0 to exercise FMA prune margin"
        );
        let fma_linear = compute_alkaline_mean_ca_neighbors_10a(&fma_atoms, &[40], None);
        let fma_pruned =
            compute_alkaline_mean_ca_neighbors_10a(&fma_atoms, &[40], Some(&fma_blocks));
        assert_eq!(fma_linear.to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            fma_pruned.to_bits(),
            fma_linear.to_bits(),
            "FMA/non-FMA 2-ULP rounding must never falsely prune a 10.0 Å boundary neighbor"
        );
    }

    fn mk_cofactor(
        label: &str,
        cofactor_class: CofactorClass,
    ) -> crate::dto::CofactorAnnotationDto {
        crate::dto::CofactorAnnotationDto {
            label: label.to_owned(),
            cofactor_class,
            provenance: crate::dto::CofactorProvenance::PdbHolo,
            verified_3d: false,
            binding_span: None,
            chain_ids: Vec::new(),
            bayesian_posterior: None,
            pdb_holo_occupancy: None,
            fe_s_ligation_support: crate::dto::FeSLigationSupport::default(),
        }
    }

    #[test]
    fn soft_thiolate_metal_cage_parity_and_negative_controls() {
        let surf_2 = crate::tests::fixtures::make_surface_audit(0, 2);
        let surf_1 = crate::tests::fixtures::make_surface_audit(0, 1);
        let surf_3 = crate::tests::fixtures::make_surface_audit(0, 3);
        assert!(has_soft_thiolate_metal_cage(&[], &surf_3));
        assert!(!has_soft_thiolate_metal_cage(
            &[mk_cofactor("ZN", CofactorClass::ProstheticMetalOrRedox)],
            &surf_1
        ));
        for pos in [
            "ZN",
            "Zn(2+)",
            "CD",
            "CU",
            "CUA",
            "FE",
            "Fe2+/Fe3+",
            "Cu+/Cu2+",
            "Zn2+/Cu2+",
            "rubredoxin",
        ] {
            let c = [mk_cofactor(pos, CofactorClass::ProstheticMetalOrRedox)];
            assert!(
                has_soft_thiolate_metal_cage(&c, &surf_2),
                "expected soft-thiolate metal match for {pos}"
            );
        }
        // Non-ProstheticMetalOrRedox class must be rejected even for ZN.
        let transient_zn = [mk_cofactor("ZN", CofactorClass::FoldingEssentialLigand)];
        assert!(!has_soft_thiolate_metal_cage(&transient_zn, &surf_2));

        // Non-thiolate metals and generic non-heme/di-iron must be rejected.
        for neg in ["non-heme iron", "di-iron", "iron", "MG", "CA", "MN", "ATP"] {
            let c = [mk_cofactor(neg, CofactorClass::ProstheticMetalOrRedox)];
            assert!(
                !has_soft_thiolate_metal_cage(&c, &surf_2),
                "unexpected soft-thiolate match for {neg}"
            );
        }
    }

    #[test]
    fn flavin_and_nad_cofactor_predicates_match_canonical_groups() {
        assert!(has_flavin_prosthetic_cofactor(&[mk_cofactor(
            "FAD",
            CofactorClass::ProstheticMetalOrRedox
        )]));
        assert!(has_flavin_prosthetic_cofactor(&[mk_cofactor(
            "FMN",
            CofactorClass::ProstheticMetalOrRedox
        )]));
        assert!(!has_flavin_prosthetic_cofactor(&[mk_cofactor(
            "NAD",
            CofactorClass::FoldingEssentialLigand
        )]));
        assert!(has_nad_cofactor(&[mk_cofactor(
            "NAD",
            CofactorClass::FoldingEssentialLigand
        )]));
        assert!(has_nad_cofactor(&[mk_cofactor(
            "NAD(P)",
            CofactorClass::FoldingEssentialLigand
        )]));
        assert!(!has_nad_cofactor(&[mk_cofactor(
            "FAD",
            CofactorClass::ProstheticMetalOrRedox
        )]));
    }
}
