//! Lean Direct-Template `PV3DCOF2` Prosthetic Metal & Cofactor Reader (`pvault_audit::chain_eval::holo_propagate`).
//!
//! Consumes the primary resolved `.p3d` template's `PV3DCOF2` per-ligand `(CofactorCode,
//! RawLigandChemistryDesc, &[u16])` entries directly (with legacy `PV3DCOF1` flat-contact fallback
//! for synthetic fixtures lacking `PV3DCOF2`), enforcing:
//! - Strict isolation of coordinating prosthetic metal/heme/Fe-S atom contacts
//!   (`vetted_primary_metal_atom_contacts`) from `SmallMoleculeLigandOrInhibitor` contacts
//!   (e.g., `2FOU` `B22` vs. `ZN`, `INV-CORE-METAL-INHIBITOR-ISO-4`, `RW-7`);
//! - Exclusion of `SmallMoleculeLigandOrInhibitor` from organic co-assistance of crystal-soaked
//!   cations (`CU`, `CA`, `MG`);
//! - First-principles heavy-atom (`<= 2.8 Å`, Harding 2004/2006) crystal-salt metal valence gating
//!   and canonical 3-Cys `[4Fe-4S]` recovery (`RW-3`);
//! - Canonical chemical-group deduplication and Pfam prosthetic cofactor supplementation helpers.

use super::frames::{
    expand_bool_mask_at_offset, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_template, shift_usize_indices_at_offset,
};
use crate::dto::CofactorEvidenceTier;
use crate::projection::AtomConstructProjection;
use pvault_3d::math::dist_sq;
pub(crate) use pvault_core::types::CanonicalCofactorGroup;
use pvault_core::types::{
    CofactorClass, CofactorCode, Construct, ConstructSpan1, FrameMask, FrameProjection,
    LIGAND_MIN_DIST_UNKNOWN, LigandContactEntry, ModelAtom, P3dChainId, Pos0,
    RawLigandChemistryDesc, RawRefSeqSegment, Residue,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{CrossTableJoinKey, LocalP3dMmapStorage, StructureVaultReader};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::marker::PhantomData;

const MAX_SIBLING_PDB_ENTRIES: usize = 128;
const MAX_SIBLING_RAW_CHAINS: usize = 2_048;
const MAX_CONSENSUS_COFACTORS_TO_UNPACK: usize = 4;
const SIBLING_HIGH_RES_MAX_HUNDREDTHS: u16 = 300;
/// Maximum heavy-atom contact distance (`3.8 Å = 38 tenths`) for chain-local ligand contact proof
/// when `PV3DCOF2` `min_dist_tenth_a` is annotated (`INV-W3-5`).
const MAX_CHAIN_LOCAL_CONTACT_TENTH_A: u8 = 38;
/// Minimum mapped pocket contacts required for non-heme organic ligands on heteromeric Assembly-1
/// chains to guard against partner-chain ligand bleed (e.g., kinase `ADP` on Calmodulin `9PCQ_B00A`).
const HETEROMER_ORGANIC_MIN_MAPPED_CONTACTS: usize = 4;
/// Minimum covering PDB entries before applying the `>= 25%` multi-PDB chemical-family consensus
/// gate to `ProstheticMetalOrRedox | FoldingEssentialLigand` primary-template cofactors.
const PRIMARY_PROSTHETIC_CONSENSUS_MIN_PDBS: u16 = 4;
/// Minimum covering PDB entries before applying the `>= 10%` multi-PDB chemical-family consensus
/// gate to `ReversibleCatalyticSubstrate` primary-template organic cofactors.
const PRIMARY_SUBSTRATE_CONSENSUS_MIN_PDBS: u16 = 5;

pub(super) const COMPACT_METAL_SHELL_CB_MAX_SQ: f32 = 10.50 * 10.50;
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

/// Verbatim experimental PDB holo occupancy `(k, N)` across mapped homologous experimental PDB
/// entries (`INV-4`). Strictly 4 bytes (`Copy`, zero-allocation).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PdbHoloOccupancy {
    pub(crate) holo_entries: u16,
    pub(crate) total_entries: u16,
}

const _: () = assert!(core::mem::size_of::<PdbHoloOccupancy>() == 4);

impl PdbHoloOccupancy {
    #[inline]
    #[must_use]
    pub(crate) const fn is_valid(self) -> bool {
        self.holo_entries >= 1 && self.holo_entries <= self.total_entries
    }

    /// Strict display guard (`INV-4`): surfaces `"{label} ({k}/{N} PDB)"` in prose strictly when
    /// `1 <= k <= N && N >= 2`, never printing `0/N PDB` or `1/1 PDB`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_displayable_ratio(self) -> bool {
        self.holo_entries >= 1 && self.total_entries >= 2 && self.holo_entries <= self.total_entries
    }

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

/// Strict total-order sort key over [`RawLigandChemistryDesc`] for atomic `INV-C5` semilattice
/// merging (`(is_valid DESC, donor_atom_count DESC, cys_donors DESC, min_dist_tenth_a ASC,
/// his_asp_glu_donors DESC, flags ASC)`). Preserves `cys_donors <= donor_atom_count` unconditionally.
#[inline]
const fn chemistry_join_key(c: RawLigandChemistryDesc) -> (u8, u8, u8, u8, u8, u16) {
    let is_valid = if c.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
        0u8
    } else {
        1u8
    };
    (
        is_valid,
        c.donor_atom_count,
        c.cys_donors,
        u8::MAX - c.min_dist_tenth_a,
        c.his_asp_glu_donors,
        u16::MAX - c.flags,
    )
}

/// Commutative, associative, idempotent atomic join over two [`RawLigandChemistryDesc`] descriptors
/// (`INV-C5`). Never mixes fields across distinct crystal observations.
#[inline]
#[must_use]
pub(crate) fn join_ligand_chemistry(
    a: RawLigandChemistryDesc,
    b: RawLigandChemistryDesc,
) -> RawLigandChemistryDesc {
    if chemistry_join_key(a) >= chemistry_join_key(b) {
        a
    } else {
        b
    }
}

/// Stack-allocated `Copy` carrier for every BioLiP2-filtered experimental PDB ligand observed on
/// the primary template or recovered from same-accession consensus siblings (`INV-C1`..`INV-C5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObservedHoloLigand {
    pub(crate) code: CofactorCode,
    pub(crate) tier: CofactorEvidenceTier,
    pub(crate) in_primary_template: bool,
    pub(crate) binding_span: Option<ConstructSpan1>,
    pub(crate) pdb_holo_occupancy: Option<PdbHoloOccupancy>,
    pub(crate) chemistry: RawLigandChemistryDesc,
}

#[inline]
const fn span_tiebreak_key(span: Option<ConstructSpan1>) -> (u8, u16, u16) {
    match span {
        Some(sp) => (0, sp.start_1based(), sp.end_1based()),
        None => (1, u16::MAX, u16::MAX),
    }
}

/// Strictly associative tier-isolated semilattice merge over [`ObservedHoloLigand`] (`INV-C5`):
/// higher `dominance_rank` retains its own `(tier, in_primary_template, binding_span,
/// pdb_holo_occupancy, chemistry)` unconditionally; equal tiers join atomically.
fn merge_observed_entry_into(dst: &mut ObservedHoloLigand, cand: ObservedHoloLigand) {
    match cand.tier.dominance_rank().cmp(&dst.tier.dominance_rank()) {
        std::cmp::Ordering::Greater => {
            *dst = cand;
        }
        std::cmp::Ordering::Less => {}
        std::cmp::Ordering::Equal => {
            let prefer_span =
                is_occupancy_strictly_better(cand.pdb_holo_occupancy, dst.pdb_holo_occupancy)
                    || (dst.pdb_holo_occupancy == cand.pdb_holo_occupancy
                        && span_tiebreak_key(cand.binding_span)
                            < span_tiebreak_key(dst.binding_span));
            if prefer_span {
                dst.binding_span = cand.binding_span;
            }
            dst.in_primary_template |= cand.in_primary_template;
            dst.pdb_holo_occupancy =
                merge_pdb_holo_occupancy(dst.pdb_holo_occupancy, cand.pdb_holo_occupancy);
            dst.chemistry = join_ligand_chemistry(dst.chemistry, cand.chemistry);
        }
    }
}

pub(crate) fn upsert_observed_holo_ligand(
    dst: &mut Vec<ObservedHoloLigand>,
    entry: ObservedHoloLigand,
) {
    if let Some(existing) = dst.iter_mut().find(|e| e.code == entry.code) {
        merge_observed_entry_into(existing, entry);
    } else {
        dst.push(entry);
    }
}

pub(crate) fn sort_and_dedup_observed_holo_ligands(spans: &mut Vec<ObservedHoloLigand>) {
    spans.sort_unstable_by_key(|e| (e.code, span_tiebreak_key(e.binding_span)));
    let mut write = 0usize;
    for read in 0..spans.len() {
        let cur = spans[read];
        if write > 0 && spans[write - 1].code == cur.code {
            merge_observed_entry_into(&mut spans[write - 1], cur);
        } else {
            spans[write] = cur;
            write += 1;
        }
    }
    spans.truncate(write);
}

impl ObservedHoloLigand {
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

    pub(crate) fn from_unsorted(mut raw: Vec<u16>) -> Self {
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

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[u16] {
        &self.0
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

/// Partitioned borrowed slice of vetted primary-template metal-coordinating atom contacts
/// (`INV-COF2-DIRECT-METAL-1`, `CRIT-4`): strictly separates non-porphyrin metal/Fe-S contacts
/// from porphyrin/tetrapyrrole central-metal axial donor contacts (`<= 2.70 Å` / covalent `HEC`
/// thioether) so `MetalLigandClass::PorphyrinHeme` never shields macrocycle-edge pocket cysteines
/// (e.g., Hemoglobin β `Cys93`) or cross-contaminates dual-cofactor (`HEM + FAD/NAD`) pockets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedPrimaryMetalAtomContacts<'a> {
    non_porphyrin_atoms: &'a [u16],
    porphyrin_direct_metal_atoms: &'a [u16],
}

impl<'a> VettedPrimaryMetalAtomContacts<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self {
            non_porphyrin_atoms: &[],
            porphyrin_direct_metal_atoms: &[],
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn non_porphyrin_slice(self) -> &'a [u16] {
        self.non_porphyrin_atoms
    }

    #[inline]
    #[must_use]
    pub(crate) const fn porphyrin_direct_metal_slice(self) -> &'a [u16] {
        self.porphyrin_direct_metal_atoms
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.non_porphyrin_atoms.is_empty() && self.porphyrin_direct_metal_atoms.is_empty()
    }

    #[inline]
    pub(crate) fn iter_all(self) -> impl Iterator<Item = u16> + 'a {
        self.non_porphyrin_atoms
            .iter()
            .copied()
            .chain(self.porphyrin_direct_metal_atoms.iter().copied())
    }

    #[must_use]
    pub(crate) fn to_merged_vec(self) -> Vec<u16> {
        let mut out = Vec::with_capacity(
            self.non_porphyrin_atoms.len() + self.porphyrin_direct_metal_atoms.len(),
        );
        out.extend_from_slice(self.non_porphyrin_atoms);
        out.extend_from_slice(self.porphyrin_direct_metal_atoms);
        out.sort_unstable();
        out.dedup();
        out
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn as_slice(self) -> &'a [u16] {
        if self.non_porphyrin_atoms.is_empty() {
            self.porphyrin_direct_metal_atoms
        } else {
            self.non_porphyrin_atoms
        }
    }
}

/// Partitioned owned buffer of vetted primary-template metal-coordinating atom contacts
/// (`INV-COF2-DIRECT-METAL-1`, `CRIT-4`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VettedPrimaryMetalAtomContactsBuf {
    non_porphyrin_atoms: Vec<u16>,
    porphyrin_direct_metal_atoms: Vec<u16>,
}

impl VettedPrimaryMetalAtomContactsBuf {
    #[inline]
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self {
            non_porphyrin_atoms: Vec::new(),
            porphyrin_direct_metal_atoms: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) fn from_partitioned_unsorted(
        mut non_porphyrin_atoms: Vec<u16>,
        mut porphyrin_direct_metal_atoms: Vec<u16>,
    ) -> Self {
        non_porphyrin_atoms.sort_unstable();
        non_porphyrin_atoms.dedup();
        porphyrin_direct_metal_atoms.sort_unstable();
        porphyrin_direct_metal_atoms.dedup();
        Self {
            non_porphyrin_atoms,
            porphyrin_direct_metal_atoms,
        }
    }

    fn extend_merge_partitioned(&mut self, non_porphyrin: &[u16], porphyrin_direct: &[u16]) {
        if !non_porphyrin.is_empty() {
            self.non_porphyrin_atoms.extend_from_slice(non_porphyrin);
            self.non_porphyrin_atoms.sort_unstable();
            self.non_porphyrin_atoms.dedup();
        }
        if !porphyrin_direct.is_empty() {
            self.porphyrin_direct_metal_atoms
                .extend_from_slice(porphyrin_direct);
            self.porphyrin_direct_metal_atoms.sort_unstable();
            self.porphyrin_direct_metal_atoms.dedup();
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_ref(&self) -> VettedPrimaryMetalAtomContacts<'_> {
        VettedPrimaryMetalAtomContacts {
            non_porphyrin_atoms: &self.non_porphyrin_atoms,
            porphyrin_direct_metal_atoms: &self.porphyrin_direct_metal_atoms,
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[u16] {
        self.as_ref().as_slice()
    }
}

/// Closed 1-byte cross-stage carrier indicating whether `SameAccessionCofactorCensus` found at
/// least one high-resolution (`<= 3.00 Å`) unoccupied experimental apo sibling crystal covering the
/// primary domain span (`INV-W12-COFACTOR-SSOT-1`, `OmpF` `6ZHP_B` vs. `3POQ_A` reconciliation).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SiblingApoCorroboration {
    #[default]
    None = 1,
    VerifiedHighResApoSibling = 2,
}

const _: () = assert!(core::mem::size_of::<SiblingApoCorroboration>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SiblingApoCorroboration>>() == 1);

/// Minimum independent high-resolution (`<= 3.00 Å`) non-inhibitor experimental PDB entries
/// covering a domain required to refute an uncorroborated bare 1D Pfam-EB obligate prosthetic
/// prior (`p >= 0.85`): `P(0 holo / N >= 3 | p >= 0.85) <= 0.15^3 = 0.0034 < 0.005`
/// (`INV-W14A-PFAM-EXP-REFUTE-3`).
pub(crate) const MIN_REPLICATED_PDBS_FOR_PFAM_REFUTATION: u16 = 3;

/// Compact 8-byte experimental same-accession PDB cofactor summary derived once per chain from
/// [`SameAccessionCofactorCensus`] (`INV-W14A-PFAM-EXP-REFUTE-3`) with zero extra `.p3d` I/O.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ExpPdbCofactorCensusSummary {
    /// Distinct `<= 3.00 Å` covering non-inhibitor PDB entries in the same-accession census.
    pub(crate) high_res_non_inhibitor_pdb_count: u16,
    /// Bitmask (`1u32 << (group as u8)`) of every valence-vetted [`CanonicalCofactorGroup`]
    /// observed in any covering experimental PDB entry of this accession (before Stage-3 sibling
    /// occupancy thresholds).
    pub(crate) observed_holo_group_mask: u32,
}

impl ExpPdbCofactorCensusSummary {
    #[inline]
    #[must_use]
    pub(crate) const fn has_observed_group(self, group: CanonicalCofactorGroup) -> bool {
        (self.observed_holo_group_mask & (1u32 << (group as u8))) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn refutes_uncorroborated_prosthetic_group(
        self,
        group: CanonicalCofactorGroup,
    ) -> bool {
        !group.is_covalent_polymer_ptm_in_pdb()
            && self.high_res_non_inhibitor_pdb_count >= MIN_REPLICATED_PDBS_FOR_PFAM_REFUTATION
            && !self.has_observed_group(group)
    }

    /// Combines per-domain summaries across a multi-domain cover: unions observed holo groups
    /// (preserving any domain-corroborated cofactor) and takes the minimum replicated PDB count
    /// (requiring every admitted domain to carry replicated experimental coverage before refuting
    /// a chain-level Pfam-EB prior).
    #[inline]
    #[must_use]
    pub(crate) const fn merge_domain(self, other: Self) -> Self {
        Self {
            high_res_non_inhibitor_pdb_count: if self.high_res_non_inhibitor_pdb_count
                <= other.high_res_non_inhibitor_pdb_count
            {
                self.high_res_non_inhibitor_pdb_count
            } else {
                other.high_res_non_inhibitor_pdb_count
            },
            observed_holo_group_mask: self.observed_holo_group_mask
                | other.observed_holo_group_mask,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ValidatedHoloCofactorResult {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    pub(crate) verified_cofactor_spans: Vec<ObservedHoloLigand>,
    pub(crate) cofactor_pocket_mask: FrameMask<Construct>,
    /// Construct-frame Cys indices directly verified by a primary-template 3-Cys `[4Fe-4S]`
    /// `PV3DCOF2` site (`RW-3`, spanning `> 10.50 Å` Cβ-Cβ).
    pub(crate) direct_fes_cys_construct_indices: Vec<usize>,
    pub(crate) vetted_construct_contacts: VettedCofactorContactsBuf,
    /// Primary-template atom indices strictly from accepted Cys-coordinating physiological metals,
    /// hemes, and Fe-S clusters (`is_cys_shielding_metal_or_cluster`), strictly excluding
    /// alkaline-earth cations (`MG`/`CA`), `SmallMoleculeLigandOrInhibitor`, and non-metal organics
    /// (`INV-C4`, `INV-CORE-METAL-INHIBITOR-ISO-4`).
    pub(crate) vetted_primary_metal_atom_contacts: VettedPrimaryMetalAtomContactsBuf,
    /// Construct-frame donor positions of vetted primary-template alkaline-earth metals (`MG`/`CA`),
    /// tracked strictly for Stage-3 same-site isomorphous metal-substitution exclusion without
    /// entering `vetted_primary_metal_atom_contacts` or `direct_primary_verified_cofactors` (`INV-C4`).
    pub(crate) vetted_primary_alkaline_metal_construct_contacts: VettedCofactorContactsBuf,
    pub(crate) direct_primary_verified_cofactors: Vec<CofactorCode>,
    /// Cross-stage carrier recording whether a high-resolution unoccupied apo sibling crystal
    /// corroborated zero biological cofactors on an inhibitor-occupied primary template.
    pub(crate) sibling_apo_corroboration: SiblingApoCorroboration,
    /// Compact same-accession experimental PDB census summary for binomial Pfam-EB prosthetic
    /// prior refutation (`INV-W14A-PFAM-EXP-REFUTE-3`).
    pub(crate) exp_pdb_cofactor_census: ExpPdbCofactorCensusSummary,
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
        self.direct_fes_cys_construct_indices = shift_usize_indices_at_offset(
            &self.direct_fes_cys_construct_indices,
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
        self.vetted_primary_alkaline_metal_construct_contacts = self
            .vetted_primary_alkaline_metal_construct_contacts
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

// =============================================================================
// Closed Domain ADTs & Direct-Template PV3DCOF2 Site Resolution
// =============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum MetalValenceDecision {
    VerifiedHeavyAtom = 1,
    VerifiedFeS3Cys = 2,
    CoAssistedHeavyAtom = 3,
    SyntheticFallbackDefer = 4,
    RejectedCrystalSalt = 5,
    AlkalineEarthBackboneCandidate = 6,
    VerifiedLinear2CysCu = 7,
}
const _: () = assert!(core::mem::size_of::<Option<MetalValenceDecision>>() == 1);

struct ResolvedLigandSite<'a> {
    code: CofactorCode,
    chemistry: RawLigandChemistryDesc,
    atoms: Cow<'a, [u16]>,
    direct_metal_atoms: Cow<'a, [u16]>,
    direct_metal_atoms_complete: bool,
    originally_empty_contacts: bool,
}

/// Closed 1-byte marker indicating whether a 3D template chain (scoped to `target_acc` on
/// chimeric fusions) carries any covalent N-/O-glycan core/linker monosaccharide
/// (`NAG`, `NDG`, `NGA`, `XYP`, `BMA`) in its full unsliced `PV3DCOF2` ligand list
/// (`INV-W14A-GLYCAN-SSOT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum SugarChainPresence {
    NoGlycanCore = 0,
    HasGlycanCore = 1,
}

struct ResolvedP3dSites<'a> {
    sites: Vec<ResolvedLigandSite<'a>>,
    glycan_core_sites: Vec<Cow<'a, [u16]>>,
    glycan_core_presence: SugarChainPresence,
}

/// Squared $C_\beta\text{–}C_\beta$ distance ceiling (`10.0 Å`) from the pocket contact centroid
/// to a polymer-continuous template `N-X-[S/T]` (`X != Pro`) N-glycosylation sequon `Asn`
/// (`INV-W1B-CCD-ORTHOGONALITY-4`).
const GLYCAN_SEQUON_CENTROID_MAX_DIST_SQ: f32 = 10.0 * 10.0;
/// Squared $C_\beta\text{–}C_\beta$ glycan-tree hop ceiling (`18.0 Å`) linking adjacent sugars
/// on the same N-glycan oligosaccharide across one purged `NAG` pyranose bridge (`~5.2 Å` ring
/// span + two `<= 6.0 Å` sugar-to-$C_\beta$ contact shells; e.g., `5JII_B` / `6VSL_A` `IgG1` Fc
/// `MAN -> [purged NAG] -> GAL` at `12.04 Å`, `INV-W14A-GLYCAN-SSOT-1`).
const GLYCAN_TREE_HOP_CB_MAX_SQ: f32 = 18.0 * 18.0;

#[inline]
#[must_use]
pub(crate) fn is_crystallographic_buffer_sugar(code: CofactorCode) -> bool {
    CRYSTALLOGRAPHIC_BUFFER_SUGAR_CCD_CODES
        .binary_search(&code)
        .is_ok()
}

/// Returns `true` for obligate covalent N-/O-glycan core/linker monosaccharides (`XYP`, `NAG`,
/// `NDG`, `NGA`) and the canonical eukaryotic N-glycan core $\beta$-1,4-mannose branch point (`BMA`).
#[inline]
pub(super) fn is_glycan_core_marker(code: CofactorCode) -> bool {
    code.is_obligate_covalent_glycan() || code.as_str() == "BMA"
}

/// Shared SSOT predicate (`INV-W9B-3`, `B2`): returns `true` iff `code` is a genuine bound
/// synthetic small-molecule drug/inhibitor ligand occupying a binding pocket, strictly excluding
/// obligate covalent N/O-linked glycan monosaccharides and crystallographic buffer sugars (`FRU`, `TRE`).
#[inline]
#[must_use]
pub(crate) fn is_genuine_small_molecule_inhibitor(code: CofactorCode) -> bool {
    code.classify_cofactor() == Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
        && !code.is_obligate_covalent_glycan()
        && !is_crystallographic_buffer_sugar(code)
}

#[inline]
fn is_colocalized_molybdopterin_mo_center(code: CofactorCode) -> bool {
    code.as_str() == "6MO"
}

/// Returns `true` iff `code` is a canonical biological ribo-/deoxyribonucleotide or nucleotide
/// analog (`GTP`, `GDP`, `GNP`, `GCP`, `GSP`, `DGP`, `ATP`, `ADP`, `ANP`, `ACP`, `AGS`, `APC`,
/// `AMP`, `DTP`, `DCP`, `IMP`, `GMP`, `XMP`, `CTP`, `CDP`, `CMP`, `UTP`, `UDP`, `UMP`, `TTP`, `TMP`).
#[inline]
pub(super) fn is_catalytic_nucleotide_code(code: CofactorCode) -> bool {
    matches!(
        code.as_str(),
        "GTP"
            | "GDP"
            | "GNP"
            | "GCP"
            | "GSP"
            | "DGP"
            | "ATP"
            | "ADP"
            | "ANP"
            | "ACP"
            | "AGS"
            | "APC"
            | "AMP"
            | "DTP"
            | "DCP"
            | "IMP"
            | "GMP"
            | "XMP"
            | "CTP"
            | "CDP"
            | "CMP"
            | "UTP"
            | "UDP"
            | "UMP"
            | "TTP"
            | "TMP"
            | "5GP"
            | "C5P"
            | "U5P"
    )
}

#[inline]
fn is_audit_cofactor_class(class: CofactorClass) -> bool {
    class != CofactorClass::SmallMoleculeLigandOrInhibitor
}

/// Returns `true` iff `code` is a biological organic non-heme cofactor permitted to co-assist
/// catalytic metal ions (`ATP`/`ADP`/`GTP`/`GDP`/coenzymes), strictly excluding all covalent and
/// potential glycan monosaccharides (`INV-W1B-CCD-ORTHOGONALITY-4`).
#[inline]
pub(super) fn is_metal_coassist_organic_cofactor(code: CofactorCode) -> bool {
    code.classify_cofactor()
        .is_some_and(is_audit_cofactor_class)
        && !code.is_covalent_glycan_monosaccharide()
        && !is_crystallographic_buffer_sugar(code)
        && !is_colocalized_molybdopterin_mo_center(code)
        && pvault_3d::MetalClass::from_code(code).is_none()
        && !code.is_porphyrin_heme()
}

/// Returns `true` iff `code` is a standalone organic non-heme candidate (including dual-role
/// monosaccharides gated downstream by [`is_excluded_site_sugar_3d`], while excluding obligate
/// covalent glycans, `BMA`, and crystallographic buffer sugars `FRU`/`TRE`).
#[inline]
fn is_standalone_organic_non_heme_candidate(code: CofactorCode) -> bool {
    code.classify_cofactor()
        .is_some_and(is_audit_cofactor_class)
        && !is_glycan_core_marker(code)
        && !is_crystallographic_buffer_sugar(code)
        && !is_colocalized_molybdopterin_mo_center(code)
        && pvault_3d::MetalClass::from_code(code).is_none()
        && !code.is_porphyrin_heme()
}

/// Optional 3D backbone/sequon spatial context for [`is_excluded_site_sugar_3d`].
/// `Some` on primary-template evaluation / pocket-occupancy / holo-overlap paths; `None` on
/// lightweight sibling-chain scans that do not decode full backbone coordinates.
pub(super) struct SiteSugarSpatialCtx<'a> {
    pub(super) atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    pub(super) template_residues: &'a [Residue],
    pub(super) canon_gaps: &'a [pvault_core::types::PolymerGapRun],
    pub(super) glycan_core_sites: &'a [Cow<'a, [u16]>],
    pub(super) ca_blocks: Option<&'a [pvault_3d::state3di::CaBlockAabb]>,
}

pub(super) struct SiteSugarGateCtx<'a> {
    pub(super) code: CofactorCode,
    pub(super) chemistry: RawLigandChemistryDesc,
    pub(super) contact_atoms: &'a [u16],
    pub(super) glycan_core_presence: SugarChainPresence,
    pub(super) spatial: Option<SiteSugarSpatialCtx<'a>>,
}

/// Returns `true` iff `contact_atoms` directly contact or sit within `<= 10.0 Å` $C_\beta$
/// centroid distance of any polymer-continuous template `N-X-[S/T]` (`X != Pro`) N-glycosylation
/// sequon `Asn` (Marshall 1972; gap-aware per `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
/// Fails closed (`true`) when `contact_atoms` is empty or coordinates are non-finite.
fn is_near_polymer_continuous_nglyc_sequon(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &[Residue],
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    contact_atoms: &[u16],
) -> bool {
    if contact_atoms.is_empty() {
        return true;
    }
    let mut c_sum = [0.0f64; 3];
    let mut valid = 0u32;
    for &raw_a in contact_atoms {
        let Some(atom) = atoms0.get(usize::from(raw_a)) else {
            return true;
        };
        let cb = pvault_3d::state3di::resolve_residue_cb(atom);
        if !pvault_3d::math::is_finite_xyz(cb) {
            return true;
        }
        c_sum[0] += f64::from(cb[0]);
        c_sum[1] += f64::from(cb[1]);
        c_sum[2] += f64::from(cb[2]);
        valid = valid.saturating_add(1);
    }
    if valid == 0 {
        return true;
    }
    let inv = 1.0 / f64::from(valid);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Centroid of finite f32 protein coordinates fits cleanly in finite f32"
    )]
    let centroid = [
        (c_sum[0] * inv) as f32,
        (c_sum[1] * inv) as f32,
        (c_sum[2] * inv) as f32,
    ];
    if !pvault_3d::math::is_finite_xyz(centroid) {
        return true;
    }
    let len = atoms0.len().min(template_residues.len());
    for i in 0..len.saturating_sub(2) {
        if template_residues[i] != Residue::N
            || template_residues[i + 1] == Residue::P
            || !matches!(template_residues[i + 2], Residue::S | Residue::T)
        {
            continue;
        }
        if pvault_core::types::has_gap_run_at_slice(canon_gaps, i + 1)
            || pvault_core::types::has_gap_run_at_slice(canon_gaps, i + 2)
        {
            continue;
        }
        if contact_atoms.iter().any(|&a| usize::from(a) == i) {
            return true;
        }
        let asn_cb = pvault_3d::state3di::resolve_residue_cb(&atoms0[i]);
        if pvault_3d::math::is_finite_xyz(asn_cb)
            && dist_sq(asn_cb, centroid) <= GLYCAN_SEQUON_CENTROID_MAX_DIST_SQ
        {
            return true;
        }
    }
    false
}

/// Expands initial `glycan_core_sites` (`XYP`/`NAG`/`NDG`/`NGA`/`BMA`) with any
/// `POTENTIAL_GLYCAN_SUGAR_CCD_CODES` site anchored to a covalent bond or a polymer-continuous
/// `N-X-[S/T]` N-glycosylation sequon (`<= 10.0 Å` $C_\beta$ centroid), then computes the
/// transitive spatial closure (`sites_within_cb_radius_sq` at `GLYCAN_TREE_HOP_CB_MAX_SQ`,
/// `18.0 Å` $C_\beta\text{–}C_\beta$ across one purged `NAG` ring bridge) over remaining
/// `POTENTIAL_GLYCAN_SUGAR_CCD_CODES` sites on the chain (`INV-W14A-GLYCAN-SSOT-1`).
///
/// Even when core `NAG` is excluded at `.p3d` ingest (`BIOLIP2_ARTIFACT_CODES`), a eukaryotic
/// complex N-glycan tree (`Asn-X-[S/T] -> [NAG-NAG-BMA] -> FUC/MAN -> [NAG] -> GAL -> SIA`, e.g.
/// `5JII_B` / `6VSL_A` `IgG1` Fc) anchors via `FUC`/`MAN` at the sequon and propagates to distal
/// branch `GAL`/`SIA` while preserving independent free monosaccharide enzyme/lectin pockets on
/// distant faces of the chain.
fn collect_glycan_tree_sites<'a, I>(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &[Residue],
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    initial_core_sites: Vec<Cow<'a, [u16]>>,
    sugar_candidates: I,
) -> Vec<Cow<'a, [u16]>>
where
    I: IntoIterator<Item = (CofactorCode, RawLigandChemistryDesc, Cow<'a, [u16]>)>,
{
    let mut tree_sites = initial_core_sites;
    let mut pending_sugars: Vec<Cow<'a, [u16]>> = Vec::new();
    for (code, chemistry, atoms) in sugar_candidates {
        if atoms.is_empty() || !code.is_potential_glycan_sugar() {
            continue;
        }
        if is_glycan_core_marker(code)
            || chemistry.is_covalent_link()
            || is_near_polymer_continuous_nglyc_sequon(
                atoms0,
                template_residues,
                canon_gaps,
                &atoms,
            )
        {
            tree_sites.push(atoms);
        } else {
            pending_sugars.push(atoms);
        }
    }
    if tree_sites.is_empty() || pending_sugars.is_empty() {
        return tree_sites;
    }
    let mut changed = true;
    while changed && !pending_sugars.is_empty() {
        changed = false;
        let mut remaining = Vec::with_capacity(pending_sugars.len());
        for cand in pending_sugars {
            let connected = tree_sites.iter().any(|anchor| {
                sites_within_cb_radius_sq(
                    atoms0,
                    cand.as_ref(),
                    anchor.as_ref(),
                    GLYCAN_TREE_HOP_CB_MAX_SQ,
                )
            });
            if connected {
                tree_sites.push(cand);
                changed = true;
            } else {
                remaining.push(cand);
            }
        }
        pending_sugars = remaining;
    }
    tree_sites
}

/// Fail-closed SSOT biophysical gate distinguishing genuine non-covalent monosaccharide
/// enzyme/lectin substrate pockets (`GLC`, `GAL`, `MAN`, `FUC`, `SIA`, `BGC`, `GLA`) from covalent
/// or distal N-/O-glycan tree residues across all primary and sibling ligand paths
/// (`INV-W1B-CCD-ORTHOGONALITY-4`, `INV-W14A-GLYCAN-SSOT-1`).
pub(super) fn is_excluded_site_sugar_3d(ctx: &SiteSugarGateCtx<'_>) -> bool {
    if is_glycan_core_marker(ctx.code) || is_crystallographic_buffer_sugar(ctx.code) {
        return true;
    }
    if !ctx.code.is_potential_glycan_sugar() {
        return false;
    }
    if ctx.glycan_core_presence == SugarChainPresence::HasGlycanCore
        || ctx.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
        || ctx.chemistry.is_covalent_link()
        || ctx.contact_atoms.len() < HETEROMER_ORGANIC_MIN_MAPPED_CONTACTS
    {
        return true;
    }
    let Some(spatial) = ctx.spatial.as_ref() else {
        return false;
    };
    if spatial.glycan_core_sites.iter().any(|core_atoms| {
        sites_spatially_colocalized(spatial.atoms0, ctx.contact_atoms, core_atoms.as_ref())
    }) {
        return true;
    }
    if is_near_polymer_continuous_nglyc_sequon(
        spatial.atoms0,
        spatial.template_residues,
        spatial.canon_gaps,
        ctx.contact_atoms,
    ) {
        return true;
    }
    let contact_usize: Vec<usize> = ctx.contact_atoms.iter().map(|&a| usize::from(a)).collect();
    let mean_ca =
        compute_alkaline_mean_ca_neighbors_10a(spatial.atoms0, &contact_usize, spatial.ca_blocks);
    !mean_ca.is_finite() || mean_ca < pvault_3d::ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A
}

/// Resolves whether a `.p3d` chain carries any covalent N-/O-glycan core marker
/// (`NAG`/`NDG`/`NGA`/`XYP`/`BMA`) in its full unsliced `PV3DCOF2` ligand list.
/// When `target_acc` is supplied on a chimeric multi-segment chain, checks glycan-core contact
/// overlap strictly in unsliced chain coordinates against `soa.chain_ref_segments(chain_id)`
/// (`INV-W14A-GLYCAN-SSOT-1`).
pub(super) fn resolve_chain_glycan_core_presence(
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    c_idx: usize,
    target_acc: Option<&[u8; 16]>,
) -> SugarChainPresence {
    let unsliced_segs = soa.chain_ref_segments(c_idx);
    let full_len = unsliced_segs
        .iter()
        .map(|s| usize::from(s.chain_atom_end))
        .max()
        .unwrap_or(0);
    let has_core = soa.chain_ligand_entries_iter(c_idx).any(|entry| {
        if !is_glycan_core_marker(entry.code) {
            return false;
        }
        if let (Some(acc), false) = (target_acc, unsliced_segs.is_empty())
            && !entry.contact_positions.is_empty()
        {
            let in_seg = entry
                .contact_positions
                .iter()
                .filter(|&&a| is_atom_in_ref_acc(unsliced_segs, acc, usize::from(a), full_len))
                .count();
            return in_seg > 0 && in_seg.saturating_mul(2) >= entry.contact_positions.len();
        }
        true
    });
    if has_core {
        SugarChainPresence::HasGlycanCore
    } else {
        SugarChainPresence::NoGlycanCore
    }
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

pub(super) fn classify_metal_valence(
    code: CofactorCode,
    chem: RawLigandChemistryDesc,
    co_assisted: bool,
) -> MetalValenceDecision {
    if chem.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
        return MetalValenceDecision::SyntheticFallbackDefer;
    }
    if code.is_polynuclear_fe_s_cluster() && chem.cys_donors >= 3 {
        return MetalValenceDecision::VerifiedFeS3Cys;
    }
    if matches!(code.as_str(), "CU" | "CU1")
        && chem.cys_donors >= 2
        && chem.donor_atom_count >= 2
        && !chem.is_interchain_bridge()
    {
        return MetalValenceDecision::VerifiedLinear2CysCu;
    }
    let primary_sc = chem.cys_donors.saturating_add(chem.his_asp_glu_donors);
    if code.is_alkaline_earth_cation() || code.is_redox_manganese_metal() {
        if chem.donor_atom_count >= 3 && primary_sc >= 2 {
            return MetalValenceDecision::VerifiedHeavyAtom;
        }
        if code.is_alkaline_earth_cation()
            && chem.donor_atom_count >= 3
            && chem.his_asp_glu_donors >= 1
            && chem.has_backbone_donor()
        {
            return MetalValenceDecision::AlkalineEarthBackboneCandidate;
        }
        if co_assisted && chem.donor_atom_count >= 1 {
            return MetalValenceDecision::CoAssistedHeavyAtom;
        }
        return MetalValenceDecision::RejectedCrystalSalt;
    }
    if chem.donor_atom_count >= 3
        && (primary_sc >= 2 || (primary_sc >= 1 && !chem.has_backbone_donor()))
    {
        return MetalValenceDecision::VerifiedHeavyAtom;
    }
    if co_assisted && chem.donor_atom_count >= 2 && primary_sc >= 1 {
        return MetalValenceDecision::CoAssistedHeavyAtom;
    }
    MetalValenceDecision::RejectedCrystalSalt
}

fn find_slice_start_offset<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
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

#[inline]
pub(super) fn elect_query_aligned_ref_accession(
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
pub(super) fn is_atom_in_ref_acc(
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

/// Single-source-of-truth slice-rebased `PV3DCOF2` ligand contact entry aligned strictly to
/// `PrecomputedCluster3d::atoms0` (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `P0-3a`, `INV-COF2-DIRECT-METAL-1`).
#[derive(Clone)]
pub(crate) struct RebasedLigandContactEntry<'a> {
    pub(crate) code: CofactorCode,
    pub(crate) chemistry: RawLigandChemistryDesc,
    pub(crate) contact_positions: Cow<'a, [u16]>,
    pub(crate) direct_metal_contact_positions: Cow<'a, [u16]>,
    pub(crate) direct_metal_atoms_complete: bool,
}

/// Returns `true` iff `r` is a soft thiolate/selenolate residue (`Cys` or `Sec`/`Residue::U`;
/// `INV-PDB-MODIFIED-DONOR-1`).
#[inline]
#[must_use]
pub(super) const fn is_thiolate_or_selenolate(r: Residue) -> bool {
    matches!(r, Residue::C | Residue::U)
}

/// Returns `true` iff `r` is a soft/borderline thiolate, selenolate, or imidazole anchor
/// (`Cys`, `Sec`, `His`; `INV-PDB-MODIFIED-DONOR-1`).
#[inline]
#[must_use]
pub(super) const fn is_soft_ch_or_sec_donor(r: Residue) -> bool {
    matches!(r, Residue::C | Residue::U | Residue::H)
}

/// Cohesive input for [`resolve_credited_modified_acidic_atoms`] (`INV-PDB-MODIFIED-DONOR-1`).
pub(super) struct ModifiedAcidicDirectMetalInput<'a> {
    pub(super) code: CofactorCode,
    pub(super) chemistry: RawLigandChemistryDesc,
    pub(super) direct_metal_atoms: &'a [u16],
    pub(super) direct_metal_atoms_complete: bool,
    pub(super) template_residues: &'a [Residue],
}

/// Resolves template atom indices in `direct_metal_atoms` credited as modified acidic-oxygen
/// metal donors (`KCX` -> `K`, `SEP`/`TPO`/`PTR` -> `S`/`T`/`Y`) via the exact monoatomic-metal
/// pigeonhole excess invariant (`his_asp_glu_donors - direct_standard_hde_count`), failing closed
/// on polyatomic clusters, incomplete/sliced/chimeric direct-metal sets, and unknown chemistry
/// (`INV-PDB-MODIFIED-DONOR-1`, `INV-CMM-1`).
///
/// Returned indices are sorted ascending and strictly deduplicated for $O(\log k)$ membership checks.
pub(super) fn resolve_credited_modified_acidic_atoms(
    inp: &ModifiedAcidicDirectMetalInput<'_>,
) -> Vec<usize> {
    if !inp.code.is_monoatomic_biological_metal()
        || !inp.direct_metal_atoms_complete
        || inp.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
        || inp.direct_metal_atoms.is_empty()
    {
        return Vec::new();
    }
    let mut unique_direct: Vec<usize> = inp
        .direct_metal_atoms
        .iter()
        .map(|&a| usize::from(a))
        .filter(|&a| a < inp.template_residues.len())
        .collect();
    unique_direct.sort_unstable();
    unique_direct.dedup();
    let direct_standard_hde_count = unique_direct
        .iter()
        .filter(|&&a| {
            matches!(
                inp.template_residues[a],
                Residue::H | Residue::D | Residue::E
            )
        })
        .count();
    let unexplained_acidic =
        usize::from(inp.chemistry.his_asp_glu_donors).saturating_sub(direct_standard_hde_count);
    if unexplained_acidic == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<(bool, usize)> = unique_direct
        .into_iter()
        .filter_map(|a| {
            let r = inp.template_residues[a];
            matches!(r, Residue::K | Residue::S | Residue::T | Residue::Y)
                .then_some((r != Residue::K, a))
        })
        .collect();
    candidates.sort_unstable();
    candidates.truncate(unexplained_acidic);
    let mut credited: Vec<usize> = candidates.into_iter().map(|(_, a)| a).collect();
    credited.sort_unstable();
    credited
}

/// Iterates and rebases raw `PV3DCOF2` ligand entries for `p3d` into `p3d.atoms0` coordinates via
/// [`pvault_query::service::discovery::P3dChainSliceFrame`]:
/// - When `(Some(reader), Some(chain_id))` is present (`.p3d`-backed chain), iterates zero-copy
///   `PV3DCOF2` entries from `reader`.
/// - When `p3d.p3d_chain_id().is_none()` (inline/staged `@s_xxxx` uploads, whether or not a live
///   server `p3d_reader` is attached) or `p3d_reader.is_none()`, borrows directly from
///   `p3d.resolved_3d.ligand_contacts` (`INV-6`).
/// - `FullChain` -> $O(1)$ zero-copy `Cow::Borrowed` slices.
/// - `Subrange { start_0based }` -> filters contacts to `[start_0based, start_0based + atoms0.len())`,
///   rebases by `-start_0based`, and drops ligands whose rebased contact set is empty (excluding
///   ligands bound exclusively to truncated fusion partners).
/// - `SubrangeUnresolvedOffset` -> fails closed (returns empty `Vec`).
pub(crate) fn rebased_chain_ligand_entries<'a, S: VaultStorage>(
    p3d_reader: Option<&'a StructureVaultReader<S>>,
    p3d: &'a PrecomputedCluster3d,
) -> Vec<RebasedLigandContactEntry<'a>> {
    use pvault_query::service::discovery::P3dChainSliceFrame;

    let atoms_len = p3d.atoms0.len();
    let (is_subrange, slice_start) = match p3d.slice_frame() {
        P3dChainSliceFrame::FullChain => (false, 0usize),
        P3dChainSliceFrame::Subrange { start_0based, .. } => (true, usize::from(start_0based)),
        P3dChainSliceFrame::SubrangeUnresolvedOffset => return Vec::new(),
    };
    let mut out = Vec::new();
    if let (Some(reader), Some(chain_id)) = (p3d_reader, p3d.p3d_chain_id()) {
        let slice_end = slice_start.saturating_add(atoms_len);
        let rebase_positions = |raw: &'a [u16]| -> Cow<'a, [u16]> {
            if is_subrange {
                Cow::Owned(
                    raw.iter()
                        .filter_map(|&pos| {
                            let p = usize::from(pos);
                            (p >= slice_start && p < slice_end)
                                .then(|| u16::try_from(p - slice_start).ok())
                                .flatten()
                        })
                        .collect(),
                )
            } else {
                Cow::Borrowed(raw)
            }
        };
        for entry in reader.chain_ligand_entries_iter(chain_id) {
            let originally_empty = entry.contact_positions.is_empty();
            let contact_positions = rebase_positions(entry.contact_positions);
            if !originally_empty && contact_positions.is_empty() {
                continue;
            }
            let direct_metal_contact_positions =
                rebase_positions(entry.direct_metal_contact_positions);
            let direct_metal_atoms_complete =
                direct_metal_contact_positions.len() == entry.direct_metal_contact_positions.len();
            out.push(RebasedLigandContactEntry {
                code: entry.code,
                chemistry: entry.chemistry,
                contact_positions,
                direct_metal_contact_positions,
                direct_metal_atoms_complete,
            });
        }
    } else {
        // `p3d.resolved_3d.ligand_contacts` is already in `p3d.atoms0` coordinates for both
        // inline/staged uploads (`FullChain`) and `ResolvedP3dChain::slice_to_range` slices
        // (`Subrange`): never subtract `slice_start` a second time; only guard `< atoms_len`.
        let is_full_chain = matches!(p3d.slice_frame(), P3dChainSliceFrame::FullChain);
        let bound_positions = |raw: &'a [u16]| -> Cow<'a, [u16]> {
            if raw.iter().all(|&pos| usize::from(pos) < atoms_len) {
                Cow::Borrowed(raw)
            } else {
                Cow::Owned(
                    raw.iter()
                        .copied()
                        .filter(|&pos| usize::from(pos) < atoms_len)
                        .collect(),
                )
            }
        };
        for entry in &p3d.resolved_3d.ligand_contacts {
            let originally_empty = entry.contact_positions.is_empty();
            let contact_positions = bound_positions(&entry.contact_positions);
            if !originally_empty && contact_positions.is_empty() {
                continue;
            }
            let direct_metal_contact_positions =
                bound_positions(&entry.direct_metal_contact_positions);
            let direct_metal_atoms_complete = is_full_chain
                && direct_metal_contact_positions.len()
                    == entry.direct_metal_contact_positions.len();
            out.push(RebasedLigandContactEntry {
                code: entry.code,
                chemistry: entry.chemistry,
                contact_positions,
                direct_metal_contact_positions,
                direct_metal_atoms_complete,
            });
        }
    }
    out
}

/// Classifies the 4-variant [`crate::structural_model::PocketOccupancyAuthority`] of `p3d` strictly
/// inside `pvault-audit` using slice-rebased `PV3DCOF2` chemistry (`classify_metal_valence !=
/// RejectedCrystalSalt`, `passes_chain_local_contact_dist`, `co_assisted` organic awareness),
/// falling back to `p3d.resolved_3d.bound_cofactors` strictly when `p3d_reader` is absent or when
/// `PV3DCOF2` entries are absent/unannotated (`INV-W12-COFACTOR-SSOT-1`).
pub(super) fn build_rebased_glycan_tree_sites<'a>(
    p3d: &PrecomputedCluster3d,
    template_res: &[Residue],
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    entries: &'a [RebasedLigandContactEntry<'a>],
) -> Vec<Cow<'a, [u16]>> {
    let initial_core_sites: Vec<Cow<'a, [u16]>> = entries
        .iter()
        .filter(|e| is_glycan_core_marker(e.code) && !e.contact_positions.is_empty())
        .map(|e| Cow::Borrowed(e.contact_positions.as_ref()))
        .collect();
    collect_glycan_tree_sites(
        &p3d.atoms0,
        template_res,
        canon_gaps,
        initial_core_sites,
        entries.iter().map(|e| {
            (
                e.code,
                e.chemistry,
                Cow::Borrowed(e.contact_positions.as_ref()),
            )
        }),
    )
}

#[must_use]
pub(crate) fn classify_template_pocket_occupancy<S: VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
) -> crate::structural_model::PocketOccupancyAuthority {
    use crate::structural_model::PocketOccupancyAuthority;

    let entries = rebased_chain_ligand_entries(p3d_reader, p3d);
    if entries.is_empty() {
        let raw_has_cof2 = p3d_reader
            .zip(p3d.p3d_chain_id())
            .is_some_and(|(reader, cid)| reader.chain_ligand_entries_iter(cid).next().is_some())
            || !p3d.resolved_3d.ligand_contacts.is_empty();
        if matches!(
            p3d.slice_frame(),
            pvault_query::service::discovery::P3dChainSliceFrame::Subrange { .. }
        ) && raw_has_cof2
        {
            return PocketOccupancyAuthority::ApoUnoccupied;
        }
        return PocketOccupancyAuthority::from_bound_cofactors(&p3d.resolved_3d.bound_cofactors);
    }
    let has_non_inhibitor_organic = entries.iter().any(|e| {
        is_metal_coassist_organic_cofactor(e.code) && passes_chain_local_contact_dist(e.chemistry)
    });
    let glycan_core_presence = p3d_reader.zip(p3d.p3d_chain_id()).map_or_else(
        || {
            if entries.iter().any(|e| is_glycan_core_marker(e.code)) {
                SugarChainPresence::HasGlycanCore
            } else {
                SugarChainPresence::NoGlycanCore
            }
        },
        |(reader, cid)| {
            resolve_chain_glycan_core_presence(
                &reader.index_view().soa_3d(),
                cid.get() as usize,
                None,
            )
        },
    );
    let active = p3d.active_3d_residues();
    let template_res = &active[..p3d.atoms0.len().min(active.len())];
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(
        p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
        p3d.atoms0.len(),
    );
    let glycan_core_sites =
        build_rebased_glycan_tree_sites(p3d, template_res, &canon_gaps, &entries);
    let mut has_bio_holo = false;
    let mut has_inhibitor = false;
    for e in &entries {
        if !passes_chain_local_contact_dist(e.chemistry)
            || is_excluded_site_sugar_3d(&SiteSugarGateCtx {
                code: e.code,
                chemistry: e.chemistry,
                contact_atoms: e.contact_positions.as_ref(),
                glycan_core_presence,
                spatial: Some(SiteSugarSpatialCtx {
                    atoms0: &p3d.atoms0,
                    template_residues: template_res,
                    canon_gaps: &canon_gaps,
                    glycan_core_sites: &glycan_core_sites,
                    ca_blocks: None,
                }),
            })
        {
            continue;
        }
        if is_genuine_small_molecule_inhibitor(e.code) {
            has_inhibitor = true;
            continue;
        }
        let Some(class) = e.code.classify_cofactor() else {
            continue;
        };
        if !is_audit_cofactor_class(class) {
            continue;
        }
        if pvault_3d::MetalClass::from_code(e.code).is_some()
            && classify_metal_valence(e.code, e.chemistry, has_non_inhibitor_organic)
                == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        has_bio_holo = true;
    }
    PocketOccupancyAuthority::from_flags(has_bio_holo, has_inhibitor)
}

fn fallback_template_holo_overlap_from_target_cov(
    p3d: &PrecomputedCluster3d,
    proj: &crate::projection::AtomConstructProjection,
) -> crate::structural_model::TemplateHoloOverlapOutcome {
    use crate::structural_model::{PocketOccupancyAuthority, TemplateHoloOverlapOutcome};

    if !PocketOccupancyAuthority::from_bound_cofactors(&p3d.resolved_3d.bound_cofactors)
        .has_biological_cofactor()
    {
        return TemplateHoloOverlapOutcome::None;
    }
    let tpl_len = p3d.atoms0.len();
    if tpl_len == 0 {
        return TemplateHoloOverlapOutcome::NonOverlappingTruncated;
    }
    let mapped = (0..tpl_len)
        .filter(|&a| proj.atom_to_construct_usize(a).is_some())
        .count();
    if mapped.saturating_mul(100) >= tpl_len.saturating_mul(80) {
        TemplateHoloOverlapOutcome::OverlappingVettedOut
    } else {
        TemplateHoloOverlapOutcome::NonOverlappingTruncated
    }
}

/// Single-pass `PV3DCOF2` classification of [`crate::structural_model::TemplateHoloOverlapOutcome`]
/// (`INV-W13-HOLO-OVERLAP-ADT-3`), distinguishing truncated constructs whose biological holo pocket
/// contacts do not overlap the construct (`< 50%` mapped contacts -> `NonOverlappingTruncated`, e.g.,
/// `HBA 1..50`/`77..142`) from full-coverage templates whose overlapping biological ligands were
/// vetted out downstream (`>= 50%` mapped contacts -> `OverlappingVettedOut`, e.g., `HSA 1N5U_A`).
#[must_use]
pub(crate) fn classify_template_holo_overlap<S: VaultStorage>(
    p3d: &PrecomputedCluster3d,
    proj: &crate::projection::AtomConstructProjection,
    p3d_reader: Option<&StructureVaultReader<S>>,
) -> crate::structural_model::TemplateHoloOverlapOutcome {
    use crate::structural_model::TemplateHoloOverlapOutcome;

    let entries = rebased_chain_ligand_entries(p3d_reader, p3d);
    if entries.is_empty() {
        let raw_has_cof2 = p3d_reader
            .zip(p3d.p3d_chain_id())
            .is_some_and(|(reader, cid)| reader.chain_ligand_entries_iter(cid).next().is_some())
            || !p3d.resolved_3d.ligand_contacts.is_empty();
        if matches!(
            p3d.slice_frame(),
            pvault_query::service::discovery::P3dChainSliceFrame::Subrange { .. }
        ) && raw_has_cof2
        {
            return TemplateHoloOverlapOutcome::None;
        }
        return fallback_template_holo_overlap_from_target_cov(p3d, proj);
    }
    let has_non_inhibitor_organic = entries.iter().any(|e| {
        is_metal_coassist_organic_cofactor(e.code) && passes_chain_local_contact_dist(e.chemistry)
    });
    let target_acc = (!p3d.resolved_3d.ref_segments.is_empty())
        .then(|| {
            elect_query_aligned_ref_accession(&p3d.resolved_3d.ref_segments, proj, p3d.atoms0.len())
        })
        .flatten();
    let glycan_core_presence = p3d_reader.zip(p3d.p3d_chain_id()).map_or_else(
        || {
            if entries.iter().any(|e| is_glycan_core_marker(e.code)) {
                SugarChainPresence::HasGlycanCore
            } else {
                SugarChainPresence::NoGlycanCore
            }
        },
        |(reader, cid)| {
            resolve_chain_glycan_core_presence(
                &reader.index_view().soa_3d(),
                cid.get() as usize,
                target_acc.as_ref(),
            )
        },
    );
    let active = p3d.active_3d_residues();
    let template_res = &active[..p3d.atoms0.len().min(active.len())];
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(
        p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
        p3d.atoms0.len(),
    );
    let glycan_core_sites =
        build_rebased_glycan_tree_sites(p3d, template_res, &canon_gaps, &entries);
    let mut outcome = TemplateHoloOverlapOutcome::None;
    for e in &entries {
        if !passes_chain_local_contact_dist(e.chemistry)
            || is_excluded_site_sugar_3d(&SiteSugarGateCtx {
                code: e.code,
                chemistry: e.chemistry,
                contact_atoms: e.contact_positions.as_ref(),
                glycan_core_presence,
                spatial: Some(SiteSugarSpatialCtx {
                    atoms0: &p3d.atoms0,
                    template_residues: template_res,
                    canon_gaps: &canon_gaps,
                    glycan_core_sites: &glycan_core_sites,
                    ca_blocks: None,
                }),
            })
            || is_genuine_small_molecule_inhibitor(e.code)
        {
            continue;
        }
        let Some(class) = e.code.classify_cofactor() else {
            continue;
        };
        if !is_audit_cofactor_class(class) {
            continue;
        }
        if pvault_3d::MetalClass::from_code(e.code).is_some()
            && classify_metal_valence(e.code, e.chemistry, has_non_inhibitor_organic)
                == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        let total_contacts = e.contact_positions.len();
        let mapped_contacts = e
            .contact_positions
            .iter()
            .filter(|&&a| proj.atom_to_construct_usize(usize::from(a)).is_some())
            .count();
        let entry_outcome = if total_contacts == 0 {
            fallback_template_holo_overlap_from_target_cov(p3d, proj)
        } else if mapped_contacts.saturating_mul(2) >= total_contacts {
            TemplateHoloOverlapOutcome::OverlappingVettedOut
        } else {
            TemplateHoloOverlapOutcome::NonOverlappingTruncated
        };
        outcome = outcome.merge(entry_outcome);
    }
    outcome
}

fn rebase_slice_u16_positions(
    raw: &[u16],
    is_subrange: bool,
    slice_start: usize,
    slice_end: usize,
) -> Cow<'_, [u16]> {
    if !is_subrange {
        return Cow::Borrowed(raw);
    }
    Cow::Owned(
        raw.iter()
            .filter_map(|&pos| {
                let p = usize::from(pos);
                (p >= slice_start && p < slice_end)
                    .then(|| u16::try_from(p - slice_start).ok())
                    .flatten()
            })
            .collect(),
    )
}

fn filter_site_atoms_to_ref_acc<'a>(
    segs: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
    atoms_len: usize,
    atoms: &mut Cow<'a, [u16]>,
    direct_metal_atoms: &mut Cow<'a, [u16]>,
) -> bool {
    if atoms.is_empty() {
        return true;
    }
    let in_seg: Vec<u16> = atoms
        .iter()
        .copied()
        .filter(|&a| is_atom_in_ref_acc(segs, target_acc, usize::from(a), atoms_len))
        .collect();
    if in_seg.len().saturating_mul(2) < atoms.len() || in_seg.is_empty() {
        return false;
    }
    if in_seg.len() < atoms.len() {
        *atoms = Cow::Owned(in_seg);
    }
    if !direct_metal_atoms.is_empty() {
        let dm_in_seg: Vec<u16> = direct_metal_atoms
            .iter()
            .copied()
            .filter(|&a| is_atom_in_ref_acc(segs, target_acc, usize::from(a), atoms_len))
            .collect();
        if dm_in_seg.len() < direct_metal_atoms.len() {
            *direct_metal_atoms = Cow::Owned(dm_in_seg);
        }
    }
    true
}

fn try_resolve_p3d_cof2_sites<'a, S: VaultStorage>(
    p3d: &'a StructureVaultReader<S>,
    holo_ctx: &'a PrecomputedCluster3d,
    bio_cofactors: &[CofactorCode],
    target_acc: Option<&[u8; 16]>,
) -> Option<ResolvedP3dSites<'a>> {
    if matches!(
        holo_ctx.slice_frame(),
        pvault_query::service::discovery::P3dChainSliceFrame::SubrangeUnresolvedOffset
    ) {
        return None;
    }
    let chain_id = holo_ctx.p3d_chain_id()?;
    let p3d_view = p3d.index_view();
    let chain_entry = p3d_view.chain_entry(chain_id)?;
    let entries: Vec<LigandContactEntry<'a>> = p3d.chain_ligand_entries_iter(chain_id).collect();
    if entries.is_empty()
        || !bio_cofactors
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
        std::cmp::Ordering::Less => holo_ctx
            .slice_frame()
            .start_0based()
            .map(usize::from)
            .or_else(|| find_slice_start_offset(p3d, chain_id, holo_ctx, chain_entry.span_start))?,
        std::cmp::Ordering::Greater => return None,
    };
    let is_subrange = !(slice_start == 0 && atoms_len == full_len);
    let slice_end = slice_start.saturating_add(atoms_len);

    let mut sites = Vec::with_capacity(bio_cofactors.len());
    let mut glycan_core_sites: Vec<Cow<'a, [u16]>> = Vec::new();
    for entry in entries {
        let is_core_marker = is_glycan_core_marker(entry.code);
        let in_bio = bio_cofactors.contains(&entry.code);
        if !in_bio && !is_core_marker {
            continue;
        }
        let originally_empty = entry.contact_positions.is_empty();
        let orig_dm_len = entry.direct_metal_contact_positions.len();
        let mut atoms = rebase_slice_u16_positions(
            entry.contact_positions,
            is_subrange,
            slice_start,
            slice_end,
        );
        let mut direct_metal_atoms = rebase_slice_u16_positions(
            entry.direct_metal_contact_positions,
            is_subrange,
            slice_start,
            slice_end,
        );
        if !originally_empty && atoms.is_empty() {
            continue;
        }
        if let Some(acc) = target_acc
            && !filter_site_atoms_to_ref_acc(
                &holo_ctx.resolved_3d.ref_segments,
                acc,
                atoms_len,
                &mut atoms,
                &mut direct_metal_atoms,
            )
        {
            continue;
        }
        if is_core_marker && !atoms.is_empty() {
            glycan_core_sites.push(atoms.clone());
        }
        if in_bio {
            let direct_metal_atoms_complete = direct_metal_atoms.len() == orig_dm_len;
            sites.push(ResolvedLigandSite {
                code: entry.code,
                chemistry: entry.chemistry,
                atoms,
                direct_metal_atoms,
                direct_metal_atoms_complete,
                originally_empty_contacts: originally_empty,
            });
        }
    }
    let glycan_core_presence =
        resolve_chain_glycan_core_presence(&p3d_view.soa_3d(), chain_id.get() as usize, target_acc);
    Some(ResolvedP3dSites {
        sites,
        glycan_core_sites,
        glycan_core_presence,
    })
}

fn try_resolve_inline_cof2_sites<'a>(
    holo_ctx: &'a PrecomputedCluster3d,
    bio_cofactors: &[CofactorCode],
    target_acc: Option<&[u8; 16]>,
) -> Option<ResolvedP3dSites<'a>> {
    use pvault_query::service::discovery::P3dChainSliceFrame;

    if matches!(
        holo_ctx.slice_frame(),
        P3dChainSliceFrame::SubrangeUnresolvedOffset
    ) {
        return None;
    }
    let atoms_len = holo_ctx.atoms0.len();
    let entries = &holo_ctx.resolved_3d.ligand_contacts;
    if entries.is_empty()
        || !bio_cofactors
            .iter()
            .all(|c| entries.iter().any(|e| e.code == *c))
        || entries.iter().any(|e| {
            e.contact_positions
                .iter()
                .chain(e.direct_metal_contact_positions.iter())
                .any(|&pos| usize::from(pos) >= atoms_len)
        })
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
    let is_full_chain = matches!(holo_ctx.slice_frame(), P3dChainSliceFrame::FullChain);
    let mut sites = Vec::with_capacity(bio_cofactors.len());
    let mut glycan_core_sites: Vec<Cow<'a, [u16]>> = Vec::new();
    let mut has_glycan_core = false;
    for entry in entries {
        let is_core_marker = is_glycan_core_marker(entry.code);
        let in_bio = bio_cofactors.contains(&entry.code);
        if is_core_marker {
            has_glycan_core = true;
        }
        if !in_bio && !is_core_marker {
            continue;
        }
        let originally_empty = entry.contact_positions.is_empty();
        let orig_dm_len = entry.direct_metal_contact_positions.len();
        let mut atoms: Cow<'a, [u16]> = Cow::Borrowed(&entry.contact_positions);
        let mut direct_metal_atoms: Cow<'a, [u16]> =
            Cow::Borrowed(&entry.direct_metal_contact_positions);
        if let Some(acc) = target_acc
            && !filter_site_atoms_to_ref_acc(
                &holo_ctx.resolved_3d.ref_segments,
                acc,
                atoms_len,
                &mut atoms,
                &mut direct_metal_atoms,
            )
        {
            continue;
        }
        if is_core_marker && !atoms.is_empty() {
            glycan_core_sites.push(atoms.clone());
        }
        if in_bio {
            let direct_metal_atoms_complete =
                is_full_chain && direct_metal_atoms.len() == orig_dm_len;
            sites.push(ResolvedLigandSite {
                code: entry.code,
                chemistry: entry.chemistry,
                atoms,
                direct_metal_atoms,
                direct_metal_atoms_complete,
                originally_empty_contacts: originally_empty,
            });
        }
    }
    Some(ResolvedP3dSites {
        sites,
        glycan_core_sites,
        glycan_core_presence: if has_glycan_core {
            SugarChainPresence::HasGlycanCore
        } else {
            SugarChainPresence::NoGlycanCore
        },
    })
}

fn resolve_ligand_sites<'a>(
    holo_ctx: &'a PrecomputedCluster3d,
    p3d_opt: Option<&'a StructureVaultReader>,
    bio_cofactors: &[CofactorCode],
    proj: &AtomConstructProjection,
) -> ResolvedP3dSites<'a> {
    let atoms_len = holo_ctx.atoms0.len();
    let target_acc = (!holo_ctx.resolved_3d.ref_segments.is_empty())
        .then(|| {
            elect_query_aligned_ref_accession(&holo_ctx.resolved_3d.ref_segments, proj, atoms_len)
        })
        .flatten();

    match (p3d_opt, holo_ctx.p3d_chain_id()) {
        (Some(p3d), Some(_)) => {
            if let Some(resolved) =
                try_resolve_p3d_cof2_sites(p3d, holo_ctx, bio_cofactors, target_acc.as_ref())
            {
                return resolved;
            }
        }
        _ => {
            if let Some(resolved) =
                try_resolve_inline_cof2_sites(holo_ctx, bio_cofactors, target_acc.as_ref())
            {
                return resolved;
            }
        }
    }

    // Legacy synthetic fallback strictly for `p3d_opt.is_none()`, in-memory mutated fixtures, or
    // legacy `StructureVaultWriter::add_chain` UNKNOWN multi-ligand vaults.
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
                    direct_metal_atoms: Cow::Borrowed(&[]),
                    direct_metal_atoms_complete: false,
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
                direct_metal_atoms: Cow::Borrowed(&[]),
                direct_metal_atoms_complete: false,
                originally_empty_contacts: false,
            });
        }
    }
    let glycan_core_presence = if holo_ctx
        .resolved_3d
        .bound_cofactors
        .iter()
        .copied()
        .any(is_glycan_core_marker)
    {
        SugarChainPresence::HasGlycanCore
    } else {
        SugarChainPresence::NoGlycanCore
    };
    ResolvedP3dSites {
        sites: out,
        glycan_core_sites: Vec::new(),
        glycan_core_presence,
    }
}

/// Extracts primary-template `PV3DCOF2` codes and atom contacts strictly belonging to
/// valence-vetted thiolate/imidazole metals, porphyrin hemes, and Fe-S clusters, excluding:
/// - `SmallMoleculeLigandOrInhibitor` (e.g. `2FOU` `B22`) and non-metal organics;
/// - Hard alkaline-earth cations (`CA`, `MG`) excluded by `pvault_3d::build_holo_cofactor_metal_masks`;
/// - Heavy-atom crystal-salt cations rejected by `classify_metal_valence` (e.g. `2FOU` 1-donor `CU`).
///
/// Preserves `INV-CORE-METAL-INHIBITOR-ISO-4` and `INV-COF-SSOT-1` single-source-of-truth parity
/// with `surface_and_rescue.rs`.
///
/// Returns `None` strictly when `PV3DCOF2` entries are absent/incompatible (signaling callers like
/// `compute_cofactor_blind_atom_mask` to fall back to flat `PV3DCOF1`), and `Some((codes, contacts))`
/// whenever `PV3DCOF2` is present — even if empty after rejecting crystal salts/inhibitors.
pub(crate) fn extract_direct_metal_cof2_atom_contacts<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<S>>,
    p3d_ctx: &PrecomputedCluster3d,
) -> Option<(Vec<CofactorCode>, VettedPrimaryMetalAtomContactsBuf)> {
    let resolved = match (p3d_reader, p3d_ctx.p3d_chain_id()) {
        (Some(reader), Some(_)) => {
            try_resolve_p3d_cof2_sites(reader, p3d_ctx, &p3d_ctx.resolved_3d.bound_cofactors, None)
        }
        _ => try_resolve_inline_cof2_sites(p3d_ctx, &p3d_ctx.resolved_3d.bound_cofactors, None),
    }?;
    let mut accepted_codes = Vec::new();
    let mut non_porphyrin = Vec::new();
    let mut porphyrin_direct = Vec::new();
    for site in resolved.sites {
        let is_thiolate_imidazole_or_heme = site.code.is_porphyrin_heme()
            || (site.code.is_non_porphyrin_metal_or_cluster()
                && !site.code.is_alkaline_earth_cation());
        if !is_thiolate_imidazole_or_heme {
            continue;
        }
        if pvault_3d::MetalClass::from_code(site.code).is_some()
            && classify_metal_valence(site.code, site.chemistry, false)
                == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        if !accepted_codes.contains(&site.code) {
            accepted_codes.push(site.code);
        }
        if site.code.is_porphyrin_heme() {
            porphyrin_direct.extend_from_slice(site.direct_metal_atoms.as_ref());
        } else {
            non_porphyrin.extend_from_slice(site.atoms.as_ref());
        }
    }
    Some((
        accepted_codes,
        VettedPrimaryMetalAtomContactsBuf::from_partitioned_unsorted(
            non_porphyrin,
            porphyrin_direct,
        ),
    ))
}

// =============================================================================
// Per-Ligand Evaluation & Coordination Geometry
// =============================================================================

struct SiteResidueStats {
    template_size: usize,
    metal_summary: pvault_3d::MetalShellGeometrySummary,
    template_non_disulfide_cys: usize,
    query_conserved_non_disulfide_cys: usize,
    query_heme_axials: usize,
    mapped_count: usize,
    exact_query_matches: usize,
    has_unpaired_template_cys: bool,
    binding_span: Option<ConstructSpan1>,
}

struct SiteEvalEnv<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &'a [Residue],
    template_sg_disulfide_mask: &'a [bool],
    construct_residues: &'a [Residue],
    proj: &'a AtomConstructProjection,
    redox_ctx: SecretoryRedoxContext,
    chi_frame: Option<&'a pvault_3d::nerf::AnchoredTorsionFrame>,
    canon_gaps: &'a [pvault_core::types::PolymerGapRun],
    glycan_core_sites: &'a [Cow<'a, [u16]>],
    glycan_core_presence: SugarChainPresence,
    is_heteromeric_assembly1: bool,
    biotin_corroborated: bool,
    census: Option<&'a SameAccessionCofactorCensus>,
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

pub(super) fn has_compact_3donor_shell(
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

/// Returns `true` iff at least two distinct donor atoms lie within `COMPACT_METAL_SHELL_CB_MAX_SQ`
/// (`10.50 Å`) of each other (used for linear bis-thiolate `Cu+` chaperone shells, `HA-15`).
pub(super) fn has_compact_2donor_shell(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donors: &[usize],
) -> bool {
    if donors.len() < 2 {
        return false;
    }
    for (i, &a) in donors.iter().enumerate() {
        let Some(anchor) = atoms0.get(a) else {
            continue;
        };
        for &b in &donors[i + 1..] {
            if a == b {
                continue;
            }
            if atoms0.get(b).is_some_and(|other| {
                let sq = dist_sq(anchor.cb, other.cb);
                sq.is_finite() && sq <= COMPACT_METAL_SHELL_CB_MAX_SQ
            }) {
                return true;
            }
        }
    }
    false
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "neighbor totals <= 65535^2 fit losslessly in f64; mean in [0.0, 65535.0] fits in f32"
)]
pub(super) fn compute_alkaline_mean_ca_neighbors_10a(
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

fn tally_template_metal_donors(
    ms: &mut pvault_3d::MetalShellGeometrySummary,
    t_res: Residue,
    is_ss: bool,
    is_credited_modified_acidic: bool,
) {
    use pvault_3d::MetalClass;
    let std_trans = MetalClass::TransitionThiolateImidazole.accepts_donor(t_res) && !is_ss;
    if std_trans || is_credited_modified_acidic {
        ms.template_transition_donors = ms.template_transition_donors.saturating_add(1);
    }
    if MetalClass::IronSulfurCluster.accepts_donor(t_res) && !is_ss {
        ms.template_fes_donors = ms.template_fes_donors.saturating_add(1);
    }
    if is_thiolate_or_selenolate(t_res) && !is_ss {
        ms.template_cys_donors = ms.template_cys_donors.saturating_add(1);
    }
    if is_soft_ch_or_sec_donor(t_res) && !is_ss {
        ms.template_soft_ch_donors = ms.template_soft_ch_donors.saturating_add(1);
    }
    if MetalClass::AlkalineEarthHard.accepts_donor(t_res) || is_credited_modified_acidic {
        ms.template_alkaline_donors = ms.template_alkaline_donors.saturating_add(1);
    }
    if matches!(t_res, Residue::D | Residue::E) || is_credited_modified_acidic {
        ms.template_acidic_de_donors = ms.template_acidic_de_donors.saturating_add(1);
    }
    if MetalClass::ManganeseRedox.accepts_donor(t_res) || is_credited_modified_acidic {
        ms.template_mn_donors = ms.template_mn_donors.saturating_add(1);
    }
    if matches!(t_res, Residue::H | Residue::D | Residue::E) || is_credited_modified_acidic {
        ms.template_mn_strong_donors = ms.template_mn_strong_donors.saturating_add(1);
    }
}

#[derive(Default)]
struct QueryMetalDonorIndices {
    trans: Vec<usize>,
    fes: Vec<usize>,
    cys: Vec<usize>,
    mn: Vec<usize>,
    alk: Vec<usize>,
}

fn tally_query_metal_donors(
    ms: &mut pvault_3d::MetalShellGeometrySummary,
    t_res: Residue,
    q_res: Residue,
    is_ss: bool,
    is_credited_modified_acidic: bool,
    a_idx: usize,
    out: &mut QueryMetalDonorIndices,
) {
    use pvault_3d::MetalClass;
    let std_trans_ok = MetalClass::TransitionThiolateImidazole.accepts_donor(t_res)
        && !is_ss
        && MetalClass::TransitionThiolateImidazole.accepts_donor(q_res);
    let mod_trans_ok = is_credited_modified_acidic
        && !MetalClass::TransitionThiolateImidazole.accepts_donor(t_res)
        && q_res == t_res;
    if std_trans_ok || mod_trans_ok {
        ms.query_transition_donors = ms.query_transition_donors.saturating_add(1);
        out.trans.push(a_idx);
    }
    if MetalClass::IronSulfurCluster.accepts_donor(t_res)
        && !is_ss
        && MetalClass::IronSulfurCluster.accepts_donor(q_res)
    {
        ms.query_fes_donors = ms.query_fes_donors.saturating_add(1);
        out.fes.push(a_idx);
    }
    if is_thiolate_or_selenolate(t_res) && !is_ss && is_thiolate_or_selenolate(q_res) {
        ms.query_cys_donors = ms.query_cys_donors.saturating_add(1);
        out.cys.push(a_idx);
    }
    if is_soft_ch_or_sec_donor(t_res) && !is_ss && is_soft_ch_or_sec_donor(q_res) {
        ms.query_soft_ch_donors = ms.query_soft_ch_donors.saturating_add(1);
    }
    let std_alk_ok = MetalClass::AlkalineEarthHard.accepts_donor(t_res)
        && MetalClass::AlkalineEarthHard.accepts_donor(q_res);
    let mod_alk_ok = is_credited_modified_acidic
        && !MetalClass::AlkalineEarthHard.accepts_donor(t_res)
        && q_res == t_res;
    if std_alk_ok || mod_alk_ok {
        ms.query_alkaline_donors = ms.query_alkaline_donors.saturating_add(1);
        out.alk.push(a_idx);
    }
    if (matches!(t_res, Residue::D | Residue::E) && matches!(q_res, Residue::D | Residue::E))
        || (is_credited_modified_acidic && q_res == t_res)
    {
        ms.query_acidic_de_donors = ms.query_acidic_de_donors.saturating_add(1);
    }
    let std_mn_ok = MetalClass::ManganeseRedox.accepts_donor(t_res)
        && MetalClass::ManganeseRedox.accepts_donor(q_res);
    let mod_mn_ok = is_credited_modified_acidic
        && !MetalClass::ManganeseRedox.accepts_donor(t_res)
        && q_res == t_res;
    if std_mn_ok || mod_mn_ok {
        ms.query_mn_donors = ms.query_mn_donors.saturating_add(1);
        out.mn.push(a_idx);
    }
    if (matches!(t_res, Residue::H | Residue::D | Residue::E)
        && matches!(q_res, Residue::H | Residue::D | Residue::E))
        || (is_credited_modified_acidic && q_res == t_res)
    {
        ms.query_mn_strong_donors = ms.query_mn_strong_donors.saturating_add(1);
    }
}

fn wire_site_alkaline_carbonyl_donors(
    env: &SiteEvalEnv<'_>,
    tpl_non_alk: &[usize],
    tpl_alk_anchors: &[usize],
    ms: &mut pvault_3d::MetalShellGeometrySummary,
    qry_alk_donors: &mut Vec<usize>,
) {
    let mut tpl_carb = Vec::new();
    ms.template_backbone_carbonyl_donors =
        pvault_3d::hse::collect_convergent_backbone_carbonyl_donors(
            env.atoms0,
            tpl_non_alk,
            tpl_alk_anchors,
            &mut tpl_carb,
        );
    let qry_carb_cands: Vec<usize> = tpl_carb
        .iter()
        .copied()
        .filter(|&a_idx| env.proj.atom_to_construct_usize(a_idx).is_some())
        .collect();
    let mut qry_carb = Vec::new();
    ms.query_backbone_carbonyl_donors = pvault_3d::hse::collect_convergent_backbone_carbonyl_donors(
        env.atoms0,
        &qry_carb_cands,
        qry_alk_donors,
        &mut qry_carb,
    );
    qry_alk_donors.extend_from_slice(&qry_carb);
}

fn finalize_site_metal_shell_and_span(
    env: &SiteEvalEnv<'_>,
    need_alkaline_burial: bool,
    tpl_non_alk: &[usize],
    tpl_alk_anchors: &[usize],
    donor_idx: &mut QueryMetalDonorIndices,
    mapped_q: &[usize],
    ms: &mut pvault_3d::MetalShellGeometrySummary,
) -> Option<ConstructSpan1> {
    if need_alkaline_burial {
        wire_site_alkaline_carbonyl_donors(
            env,
            tpl_non_alk,
            tpl_alk_anchors,
            ms,
            &mut donor_idx.alk,
        );
    }
    ms.compact_shells = pvault_3d::CompactShellFlags::EMPTY
        .with_transition(has_compact_3donor_shell(env.atoms0, &donor_idx.trans))
        .with_iron_sulfur(has_compact_3donor_shell(env.atoms0, &donor_idx.fes))
        .with_linear_2cys(has_compact_2donor_shell(env.atoms0, &donor_idx.cys))
        .with_manganese(has_compact_3donor_shell(env.atoms0, &donor_idx.mn))
        .with_alkaline_earth(has_compact_3donor_shell(env.atoms0, &donor_idx.alk));
    if need_alkaline_burial {
        ms.alkaline_mean_ca_neighbors_10a = compute_alkaline_mean_ca_neighbors_10a(
            env.atoms0,
            &donor_idx.alk,
            env.ca_blocks_if_large(),
        );
    }
    mapped_q
        .iter()
        .min()
        .zip(mapped_q.iter().max())
        .and_then(|(&lo, &hi)| {
            ConstructSpan1::from_raw_1based(
                u16::try_from(lo.saturating_add(1)).unwrap_or(u16::MAX),
                u16::try_from(hi.saturating_add(1)).unwrap_or(u16::MAX),
            )
        })
}

fn compute_site_stats(
    atoms: &[u16],
    env: &SiteEvalEnv<'_>,
    need_alkaline_burial: bool,
    credited_modified_acidic: &[usize],
) -> SiteResidueStats {
    let mut ms = pvault_3d::MetalShellGeometrySummary::default();
    let (mut t_cys, mut q_cys, mut q_heme, mut mapped, mut exact) = (0, 0, 0, 0, 0);
    let mut has_unpaired_cys = false;
    let mut donor_idx = QueryMetalDonorIndices::default();
    let mut tpl_alk_anchors: Vec<usize> = Vec::new();
    let mut tpl_non_alk: Vec<usize> = Vec::new();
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
        let is_credited_modified_acidic = credited_modified_acidic.binary_search(&a_idx).is_ok();
        if t_res == Residue::C && !is_ss {
            has_unpaired_cys = true;
        }
        if is_thiolate_or_selenolate(t_res) && !is_ss {
            t_cys += 1;
        }
        tally_template_metal_donors(&mut ms, t_res, is_ss, is_credited_modified_acidic);
        if need_alkaline_burial {
            if pvault_3d::MetalClass::AlkalineEarthHard.accepts_donor(t_res)
                || is_credited_modified_acidic
            {
                tpl_alk_anchors.push(a_idx);
            } else {
                tpl_non_alk.push(a_idx);
            }
        }
        if let Some(q_idx) = env.proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = env.construct_residues.get(q_idx)
        {
            mapped += 1;
            mapped_q.push(q_idx);
            if q_res == t_res {
                exact += 1;
            }
            if is_thiolate_or_selenolate(t_res) && !is_ss && is_thiolate_or_selenolate(q_res) {
                q_cys += 1;
            }
            tally_query_metal_donors(
                &mut ms,
                t_res,
                q_res,
                is_ss,
                is_credited_modified_acidic,
                a_idx,
                &mut donor_idx,
            );
            if pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(t_res)
                && !is_ss
                && pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(q_res)
            {
                q_heme += 1;
            }
        }
    }
    let binding_span = finalize_site_metal_shell_and_span(
        env,
        need_alkaline_burial,
        &tpl_non_alk,
        &tpl_alk_anchors,
        &mut donor_idx,
        &mapped_q,
        &mut ms,
    );
    SiteResidueStats {
        template_size: atoms.len(),
        metal_summary: ms,
        template_non_disulfide_cys: t_cys,
        query_conserved_non_disulfide_cys: q_cys,
        query_heme_axials: q_heme,
        mapped_count: mapped,
        exact_query_matches: exact,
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

fn sites_within_cb_radius_sq(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    a: &[u16],
    b: &[u16],
    max_dist_sq: f32,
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
                sq.is_finite() && sq <= max_dist_sq
            })
        })
    })
}

pub(super) fn sites_spatially_colocalized(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    a: &[u16],
    b: &[u16],
) -> bool {
    sites_within_cb_radius_sq(atoms0, a, b, COMPACT_METAL_SHELL_CB_MAX_SQ)
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SiteGeometryTier {
    RejectedStericOrArtifact = 0,
    Unavailable = 1,
    PartialCoordination = 2,
    CanonicalVetted = 3,
}

#[derive(Debug)]
struct AcceptedSite {
    site_idx: usize,
    code: CofactorCode,
    tier: CofactorEvidenceTier,
    binding_span: Option<ConstructSpan1>,
    grade: SiteGeometryTier,
    is_direct_fes_3cys: bool,
    exact_matches: usize,
    mapped_count: usize,
}

#[inline]
const fn grade_from_verdict(v: pvault_3d::MetalCoordinationVerdict) -> SiteGeometryTier {
    use pvault_3d::MetalCoordinationVerdict as V;
    match v {
        V::PhysiologicalShell { donor_count, .. } if donor_count >= 4 => {
            SiteGeometryTier::CanonicalVetted
        }
        V::PhysiologicalShell { .. } | V::OrganicCoAssisted { .. } => {
            SiteGeometryTier::PartialCoordination
        }
        _ => SiteGeometryTier::RejectedStericOrArtifact,
    }
}

#[inline]
pub(super) const fn passes_chain_local_contact_dist(chem: RawLigandChemistryDesc) -> bool {
    chem.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
        || chem.min_dist_tenth_a <= MAX_CHAIN_LOCAL_CONTACT_TENTH_A
}

/// Evaluates genuine synthetic small-molecule drugs and inhibitors on the primary experimental
/// template (`INV-C2`), surfacing them factually under [`CofactorEvidenceTier::SmallMoleculeOrInhibitor`]
/// without ever admitting them into `validated_coassist_organic_indices`, `cofactor_pocket_mask`,
/// or `vetted_primary_metal_atom_contacts`.
fn evaluate_small_molecule_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for (idx, site) in sites.iter().enumerate() {
        if !is_genuine_small_molecule_inhibitor(site.code)
            || !passes_chain_local_contact_dist(site.chemistry)
        {
            continue;
        }
        if site.atoms.is_empty() {
            if site.originally_empty_contacts && env.proj.is_identity {
                accepted.push(AcceptedSite {
                    site_idx: idx,
                    code: site.code,
                    tier: CofactorEvidenceTier::SmallMoleculeOrInhibitor,
                    binding_span: None,
                    grade: SiteGeometryTier::Unavailable,
                    is_direct_fes_3cys: false,
                    exact_matches: 0,
                    mapped_count: 0,
                });
            }
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false, &[]);
        if st.mapped_count >= 1 {
            accepted.push(AcceptedSite {
                site_idx: idx,
                code: site.code,
                tier: CofactorEvidenceTier::SmallMoleculeOrInhibitor,
                binding_span: st.binding_span,
                grade: SiteGeometryTier::Unavailable,
                is_direct_fes_3cys: false,
                exact_matches: st.exact_query_matches,
                mapped_count: st.mapped_count,
            });
        }
    }
}

/// Evaluates organic non-heme biological ligands (`INV-C2`, `INV-C3`):
/// - Prosthetic redox/covalent cofactors (`FAD`, `FMN`, `PLP`, `BTN`, `MGD`, `PQQ`, `H4B`, etc.)
///   passing consensus & conservation emit [`CofactorEvidenceTier::ProstheticOrVettedMetal`] and
///   enter `validated_coassist_organic_indices`.
/// - Biological nucleotides/coenzymes/substrates (`GTP`, `GDP`, `GNP`, `GCP`, `DGP`, `ATP`, `ADP`,
///   `IMP`, `NAD`, `SAM`, `COA`, etc.) passing unified `10%` substrate consensus & conservation emit
///   [`CofactorEvidenceTier::CatalyticNucleotideOrSubstrate`] and enter `validated_coassist_organic_indices`.
/// - Sites failing consensus, biotin corroboration, heteromer contact guard, or conservation still
///   surface transparently under [`CofactorEvidenceTier::LowOccupancyOrUnvettedMetal`] (zero silent
///   drops), while never entering `validated_coassist_organic_indices`.
fn evaluate_organic_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) -> Vec<usize> {
    let mut validated_coassist_organic_indices = Vec::new();
    for (idx, site) in sites.iter().enumerate() {
        if !is_standalone_organic_non_heme_candidate(site.code)
            || !passes_chain_local_contact_dist(site.chemistry)
        {
            continue;
        }
        if is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: site.code,
            chemistry: site.chemistry,
            contact_atoms: site.atoms.as_ref(),
            glycan_core_presence: env.glycan_core_presence,
            spatial: Some(SiteSugarSpatialCtx {
                atoms0: env.atoms0,
                template_residues: env.template_residues,
                canon_gaps: env.canon_gaps,
                glycan_core_sites: env.glycan_core_sites,
                ca_blocks: env.ca_blocks_if_large(),
            }),
        }) {
            continue;
        }
        let is_prosthetic =
            site.code.classify_cofactor() == Some(CofactorClass::ProstheticMetalOrRedox);
        let biotin_ok = site.code.as_str() != "BTN" || env.biotin_corroborated;
        let consensus_ok = env.census.is_none_or(|c| {
            if is_prosthetic {
                c.passes_primary_prosthetic_consensus(site.code)
            } else {
                c.passes_primary_substrate_consensus(site.code)
            }
        });
        if site.atoms.is_empty() {
            if site.originally_empty_contacts && env.proj.is_identity {
                let tier = if biotin_ok && consensus_ok {
                    if is_prosthetic {
                        CofactorEvidenceTier::ProstheticOrVettedMetal
                    } else {
                        CofactorEvidenceTier::CatalyticNucleotideOrSubstrate
                    }
                } else {
                    CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
                };
                accepted.push(AcceptedSite {
                    site_idx: idx,
                    code: site.code,
                    tier,
                    binding_span: None,
                    grade: SiteGeometryTier::Unavailable,
                    is_direct_fes_3cys: false,
                    exact_matches: 0,
                    mapped_count: 0,
                });
            }
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false, &[]);
        if st.mapped_count == 0 {
            continue;
        }
        let heteromer_ok = !env.is_heteromeric_assembly1
            || is_catalytic_nucleotide_code(site.code)
            || st.mapped_count >= HETEROMER_ORGANIC_MIN_MAPPED_CONTACTS;
        let gsh_ok = site.code.as_str() != "GSH"
            || env.redox_ctx != SecretoryRedoxContext::OxidizingSecretory
            || !st.has_unpaired_template_cys;
        let vetted = biotin_ok && consensus_ok && heteromer_ok && st.passes_organic() && gsh_ok;
        let tier = if vetted {
            if is_metal_coassist_organic_cofactor(site.code) {
                validated_coassist_organic_indices.push(idx);
            }
            if is_prosthetic {
                CofactorEvidenceTier::ProstheticOrVettedMetal
            } else {
                CofactorEvidenceTier::CatalyticNucleotideOrSubstrate
            }
        } else {
            CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
        };
        accepted.push(AcceptedSite {
            site_idx: idx,
            code: site.code,
            tier,
            binding_span: st.binding_span,
            grade: SiteGeometryTier::Unavailable,
            is_direct_fes_3cys: false,
            exact_matches: st.exact_query_matches,
            mapped_count: st.mapped_count,
        });
    }
    validated_coassist_organic_indices
}

/// Applies per-site Fe-S `SG` iterative peeling (`pvault_3d::hse::prune_holo_metal_component_by_sg_geometry`)
/// to each individual Fe-S `ResolvedLigandSite` before stats computation and before flattening into
/// `vetted_primary_metal_atom_contacts` / `direct_fes_cys_construct_indices`, removing non-coordinating
/// outward-pointing spectator cysteines (e.g., `P0A9R4` `Cys46` at `5.34 Å`).
fn prune_fe_s_site_spectator_cysteines(site: &mut ResolvedLigandSite<'_>, env: &SiteEvalEnv<'_>) {
    if site.code.canonical_group() != Some(CanonicalCofactorGroup::IronSulfur)
        || site.atoms.len() < 3
        || env.chi_frame.is_none()
    {
        return;
    }
    let chelators: Vec<usize> = site
        .atoms
        .iter()
        .map(|&a| usize::from(a))
        .filter(|&a_idx| {
            let Some(&res) = env.template_residues.get(a_idx) else {
                return false;
            };
            let is_ss = res == Residue::C
                && env
                    .template_sg_disulfide_mask
                    .get(a_idx)
                    .copied()
                    .unwrap_or(false);
            !is_ss && matches!(res, Residue::C | Residue::H | Residue::D | Residue::E)
        })
        .collect();
    if chelators.len() < 3 {
        return;
    }
    let kept_groups = pvault_3d::hse::prune_holo_metal_component_by_sg_geometry(
        env.atoms0,
        env.template_residues,
        env.chi_frame,
        env.canon_gaps,
        chelators,
        true,
    );
    let mut kept_atoms: Vec<usize> = kept_groups.into_iter().flatten().collect();
    kept_atoms.sort_unstable();
    kept_atoms.dedup();
    let any_cys_dropped = site.atoms.iter().any(|&raw_a| {
        let a_idx = usize::from(raw_a);
        env.template_residues.get(a_idx) == Some(&Residue::C)
            && !env
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false)
            && kept_atoms.binary_search(&a_idx).is_err()
    });
    if any_cys_dropped {
        let filtered: Vec<u16> = site
            .atoms
            .iter()
            .copied()
            .filter(|&raw_a| {
                let a_idx = usize::from(raw_a);
                let is_free_cys = env.template_residues.get(a_idx) == Some(&Residue::C)
                    && !env
                        .template_sg_disulfide_mask
                        .get(a_idx)
                        .copied()
                        .unwrap_or(false);
                !is_free_cys || kept_atoms.binary_search(&a_idx).is_ok()
            })
            .collect();
        site.atoms = Cow::Owned(filtered);
    }
}

/// Evaluates a single primary-template non-porphyrin metal/Fe-S site under `INV-C2` and `INV-C3`:
/// - Nucleotide-co-assisted `MG` uses unified `10%` catalytic consensus and admits either standard
///   `OrganicCoAssisted` donor conservation OR backbone-only P-loop coordination (`template_alkaline_donors == 0 && chem.has_backbone_donor() && chem.donor_atom_count >= 1 && exact_query_matches >= 1`).
/// - Standalone metals remain strictly gated by `INV-CMM-1` (`evaluate_holo_metal_coordination`)
///   and `25%` consensus.
/// - Any site with `mapped_count >= 1` failing valence, burial, conservation, or consensus surfaces
///   transparently as [`CofactorEvidenceTier::LowOccupancyOrUnvettedMetal`] instead of being dropped.
fn evaluate_single_metal_site(
    idx: usize,
    site: &mut ResolvedLigandSite<'_>,
    mc: pvault_3d::MetalClass,
    co_assisted: bool,
    env: &SiteEvalEnv<'_>,
) -> Option<AcceptedSite> {
    prune_fe_s_site_spectator_cysteines(site, env);
    if site.atoms.is_empty() {
        return None;
    }
    let code = site.code;
    let is_coassisted_mg = code.as_str() == "MG" && co_assisted;
    let consensus_ok = env.census.is_none_or(|c| {
        if is_coassisted_mg {
            c.passes_primary_substrate_consensus(code)
        } else {
            c.passes_primary_prosthetic_consensus(code)
        }
    });
    let val_dec = classify_metal_valence(code, site.chemistry, co_assisted);
    let credited_modified =
        resolve_credited_modified_acidic_atoms(&ModifiedAcidicDirectMetalInput {
            code,
            chemistry: site.chemistry,
            direct_metal_atoms: site.direct_metal_atoms.as_ref(),
            direct_metal_atoms_complete: site.direct_metal_atoms_complete,
            template_residues: env.template_residues,
        });
    let st = compute_site_stats(
        &site.atoms,
        env,
        mc == pvault_3d::MetalClass::AlkalineEarthHard,
        &credited_modified,
    );
    if st.mapped_count == 0 {
        return None;
    }
    if val_dec == MetalValenceDecision::VerifiedFeS3Cys {
        let req_cys = usize::from(site.chemistry.cys_donors)
            .min(st.template_non_disulfide_cys)
            .max(3);
        let vetted = consensus_ok
            && st.template_non_disulfide_cys >= 3
            && st.query_conserved_non_disulfide_cys >= req_cys;
        return Some(AcceptedSite {
            site_idx: idx,
            code,
            tier: if vetted {
                CofactorEvidenceTier::ProstheticOrVettedMetal
            } else {
                CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
            },
            binding_span: st.binding_span,
            grade: if vetted {
                SiteGeometryTier::CanonicalVetted
            } else {
                SiteGeometryTier::RejectedStericOrArtifact
            },
            is_direct_fes_3cys: vetted,
            exact_matches: st.exact_query_matches,
            mapped_count: st.mapped_count,
        });
    }
    let support = if co_assisted {
        pvault_3d::ClusterOrganicSupport::CoLocalizedValidatedOrganic
    } else {
        pvault_3d::ClusterOrganicSupport::Absent
    };
    let verdict = pvault_3d::evaluate_holo_metal_coordination(mc, &st.metal_summary, support);
    let backbone_only_ploop_mg = is_coassisted_mg
        && val_dec != MetalValenceDecision::RejectedCrystalSalt
        && st.metal_summary.template_alkaline_donors == 0
        && site.chemistry.has_backbone_donor()
        && site.chemistry.donor_atom_count >= 1
        && st.exact_query_matches >= 1;
    let vetted = consensus_ok
        && val_dec != MetalValenceDecision::RejectedCrystalSalt
        && (verdict.is_accepted() || backbone_only_ploop_mg);
    Some(AcceptedSite {
        site_idx: idx,
        code,
        tier: if vetted {
            CofactorEvidenceTier::ProstheticOrVettedMetal
        } else {
            CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
        },
        binding_span: st.binding_span,
        grade: if vetted {
            if verdict.is_accepted() {
                grade_from_verdict(verdict)
            } else {
                SiteGeometryTier::PartialCoordination
            }
        } else {
            SiteGeometryTier::RejectedStericOrArtifact
        },
        is_direct_fes_3cys: false,
        exact_matches: st.exact_query_matches,
        mapped_count: st.mapped_count,
    })
}

fn evaluate_metal_and_heme_sites(
    sites: &mut [ResolvedLigandSite<'_>],
    validated_coassist_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for idx in 0..sites.len() {
        if sites[idx].atoms.is_empty() || !passes_chain_local_contact_dist(sites[idx].chemistry) {
            continue;
        }
        let code = sites[idx].code;
        if let Some(mc) = pvault_3d::MetalClass::from_code(code) {
            let co_assisted = validated_coassist_organic_indices.iter().any(|&o_idx| {
                sites_spatially_colocalized(env.atoms0, &sites[idx].atoms, &sites[o_idx].atoms)
            });
            if let Some(acc) =
                evaluate_single_metal_site(idx, &mut sites[idx], mc, co_assisted, env)
            {
                accepted.push(acc);
            }
        } else if code.is_porphyrin_heme() {
            let st = compute_site_stats(&sites[idx].atoms, env, false, &[]);
            if st.mapped_count == 0 {
                continue;
            }
            let consensus_ok = env
                .census
                .is_none_or(|c| c.passes_primary_prosthetic_consensus(code));
            let vetted = consensus_ok && st.passes_heme();
            accepted.push(AcceptedSite {
                site_idx: idx,
                code,
                tier: if vetted {
                    CofactorEvidenceTier::ProstheticOrVettedMetal
                } else {
                    CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
                },
                binding_span: st.binding_span,
                grade: SiteGeometryTier::Unavailable,
                is_direct_fes_3cys: false,
                exact_matches: st.exact_query_matches,
                mapped_count: st.mapped_count,
            });
        }
    }
}

fn evaluate_colocalized_molybdopterin_mo_sites(
    sites: &[ResolvedLigandSite<'_>],
    validated_coassist_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for (idx, site) in sites.iter().enumerate() {
        if !is_colocalized_molybdopterin_mo_center(site.code)
            || site.atoms.is_empty()
            || !passes_chain_local_contact_dist(site.chemistry)
        {
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false, &[]);
        if st.mapped_count == 0 {
            continue;
        }
        let colocalized_with_pterin = validated_coassist_organic_indices.iter().any(|&o_idx| {
            sites[o_idx].code.canonical_group() == Some(CanonicalCofactorGroup::Molybdopterin)
                && sites_spatially_colocalized(env.atoms0, &site.atoms, &sites[o_idx].atoms)
        });
        let vetted = colocalized_with_pterin
            && st.passes_coverage()
            && st.exact_query_matches.saturating_mul(10) >= st.mapped_count.saturating_mul(7);
        accepted.push(AcceptedSite {
            site_idx: idx,
            code: site.code,
            tier: if vetted {
                CofactorEvidenceTier::ProstheticOrVettedMetal
            } else {
                CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
            },
            binding_span: st.binding_span,
            grade: SiteGeometryTier::Unavailable,
            is_direct_fes_3cys: false,
            exact_matches: st.exact_query_matches,
            mapped_count: st.mapped_count,
        });
    }
}

fn evaluate_resolved_sites(
    sites: &mut [ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
) -> (Vec<AcceptedSite>, Vec<usize>) {
    let mut accepted = Vec::new();
    evaluate_small_molecule_sites(sites, env, &mut accepted);
    let validated_coassist = evaluate_organic_sites(sites, env, &mut accepted);
    evaluate_colocalized_molybdopterin_mo_sites(sites, &validated_coassist, env, &mut accepted);
    evaluate_metal_and_heme_sites(sites, &validated_coassist, env, &mut accepted);
    (accepted, validated_coassist)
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

fn accepted_site_beats(cand: &AcceptedSite, cur: &AcceptedSite) -> bool {
    cand.tier
        .dominance_rank()
        .cmp(&cur.tier.dominance_rank())
        .then_with(|| cand.grade.cmp(&cur.grade))
        .then_with(|| cand.exact_matches.cmp(&cur.exact_matches))
        .then_with(|| cand.mapped_count.cmp(&cur.mapped_count))
        .then_with(|| {
            span_tiebreak_key(cur.binding_span).cmp(&span_tiebreak_key(cand.binding_span))
        })
        .is_gt()
}

/// Returns `true` iff `code` is a Cys-coordinating physiological metal, metallocluster, or
/// metalloporphyrin (`ZN`, `FE`, `CU`, `MN`, `SF4`/`FES`, `HEM`, etc.) — strictly excluding
/// alkaline-earth cations (`MG`, `CA`) and non-coordinating organics (`INV-C4`).
#[inline]
fn is_cys_shielding_metal_or_cluster(code: CofactorCode) -> bool {
    code.is_coordinating_metal_or_cluster()
        && !matches!(
            pvault_3d::MetalClass::from_code(code),
            Some(pvault_3d::MetalClass::AlkalineEarthHard)
        )
}

fn finalize_accepted_sites(
    sites: &[ResolvedLigandSite<'_>],
    accepted: &[AcceptedSite],
    env: &SiteEvalEnv<'_>,
    out: &mut ValidatedHoloCofactorResult,
) {
    if accepted.is_empty() {
        return;
    }
    let mut construct_contacts = Vec::new();
    let mut primary_non_porphyrin_metal_atoms = Vec::new();
    let mut primary_porphyrin_direct_metal_atoms = Vec::new();
    let mut primary_alkaline_metal_construct_contacts = Vec::new();
    let mut direct_fes_cys_q: Vec<usize> = Vec::new();
    let mut best_by_code: Vec<(CofactorCode, &AcceptedSite)> = Vec::new();
    let pocket_bits = out.cofactor_pocket_mask.as_bool_mut_slice();

    for acc in accepted {
        if let Some((_, best)) = best_by_code.iter_mut().find(|(c, _)| *c == acc.code) {
            if accepted_site_beats(acc, best) {
                *best = acc;
            }
        } else {
            best_by_code.push((acc.code, acc));
        }
        // INV-C4 & INV-CORE-METAL-INHIBITOR-ISO-4 & INV-COF2-DIRECT-METAL-1: strictly vetted
        // biological holo tiers populate `cofactor_pocket_mask` / `vetted_construct_contacts`;
        // strictly `ProstheticOrVettedMetal` non-porphyrin Cys-coordinating metals/Fe-S populate
        // `non_porphyrin_atoms` while porphyrin/tetrapyrrole cofactors populate ONLY their
        // `direct_metal_atoms` (`<= 2.70 Å` axial donors / covalent `HEC` thioether) into
        // `porphyrin_direct_metal_atoms`, never shielding macrocycle-edge pocket cysteines!
        if !acc.tier.is_vetted_holo() {
            continue;
        }
        let is_vetted_coordinating_metal =
            acc.tier.is_prosthetic_or_vetted_metal() && is_cys_shielding_metal_or_cluster(acc.code);
        let is_porphyrin = acc.code.is_porphyrin_heme();
        let is_vetted_alkaline_metal = acc.tier.is_prosthetic_or_vetted_metal()
            && pvault_3d::MetalClass::from_code(acc.code)
                == Some(pvault_3d::MetalClass::AlkalineEarthHard);
        for &pos0 in sites[acc.site_idx].atoms.as_ref() {
            let a_idx = usize::from(pos0);
            if let Some(q_idx) = env.proj.atom_to_construct_usize(a_idx)
                && let Some(slot) = pocket_bits.get_mut(q_idx)
            {
                *slot = true;
                if let Ok(q16) = u16::try_from(q_idx) {
                    construct_contacts.push(q16);
                    if is_vetted_alkaline_metal {
                        primary_alkaline_metal_construct_contacts.push(q16);
                    }
                }
                if acc.is_direct_fes_3cys
                    && env
                        .template_residues
                        .get(a_idx)
                        .is_some_and(|&r| is_thiolate_or_selenolate(r))
                    && !env
                        .template_sg_disulfide_mask
                        .get(a_idx)
                        .copied()
                        .unwrap_or(false)
                    && env
                        .construct_residues
                        .get(q_idx)
                        .is_some_and(|&r| is_thiolate_or_selenolate(r))
                {
                    direct_fes_cys_q.push(q_idx);
                }
            }
            if is_vetted_coordinating_metal && !is_porphyrin {
                primary_non_porphyrin_metal_atoms.push(pos0);
            }
        }
        if is_vetted_coordinating_metal && is_porphyrin {
            primary_porphyrin_direct_metal_atoms
                .extend_from_slice(sites[acc.site_idx].direct_metal_atoms.as_ref());
        }
    }
    for (code, best) in best_by_code {
        if best.tier.is_vetted_holo() {
            out.verified_cofactors.push(code);
        }
        if best.tier.is_prosthetic_or_vetted_metal() && is_cys_shielding_metal_or_cluster(code) {
            out.direct_primary_verified_cofactors.push(code);
        }
        let occ = env.census.and_then(|c| c.valid_occupancy_for_code(code));
        upsert_observed_holo_ligand(
            &mut out.verified_cofactor_spans,
            ObservedHoloLigand {
                code,
                tier: best.tier,
                in_primary_template: true,
                binding_span: best.binding_span,
                pdb_holo_occupancy: occ,
                chemistry: sites[best.site_idx].chemistry,
            },
        );
    }
    out.vetted_construct_contacts = VettedCofactorContactsBuf::from_unsorted(construct_contacts);
    out.vetted_primary_metal_atom_contacts =
        VettedPrimaryMetalAtomContactsBuf::from_partitioned_unsorted(
            primary_non_porphyrin_metal_atoms,
            primary_porphyrin_direct_metal_atoms,
        );
    out.vetted_primary_alkaline_metal_construct_contacts =
        VettedCofactorContactsBuf::from_unsorted(primary_alkaline_metal_construct_contacts);
    direct_fes_cys_q.sort_unstable();
    direct_fes_cys_q.dedup();
    out.direct_fes_cys_construct_indices = direct_fes_cys_q;
}

struct DirectTemplateValidationSpec<'a> {
    holo_ctx: &'a PrecomputedCluster3d,
    p3d_opt: Option<&'a StructureVaultReader>,
    construct_residues: &'a [Residue],
    proj_override: Option<&'a AtomConstructProjection>,
    redox_ctx: SecretoryRedoxContext,
    biotin_pdom_corroborated: bool,
    target_code: Option<CofactorCode>,
    census: Option<&'a SameAccessionCofactorCensus>,
}

/// Validates biological cofactors bound directly on `holo_ctx` against `construct_residues`,
/// keeping `vetted_primary_metal_atom_contacts` strictly isolated to coordinating metals/hemes/Fe-S
/// (`INV-CORE-METAL-INHIBITOR-ISO-4`).
#[cfg(test)]
pub(crate) fn validate_direct_template_cofactors(
    holo_ctx: &PrecomputedCluster3d,
    p3d_opt: Option<&StructureVaultReader>,
    construct_residues: &[Residue],
    redox_ctx: SecretoryRedoxContext,
    biotin_pdom_corroborated: bool,
) -> ValidatedHoloCofactorResult {
    validate_direct_template_cofactors_scoped(&DirectTemplateValidationSpec {
        holo_ctx,
        p3d_opt,
        construct_residues,
        proj_override: None,
        redox_ctx,
        biotin_pdom_corroborated,
        target_code: None,
        census: None,
    })
}

/// Evaluates primary-template prosthetic metal/heme/Fe-S donor atom indices directly against
/// `parent` residues using the exact Stage-3 `SameAccessionCofactorCensus` + `PV3DCOF2` valence +
/// `pvault_3d::build_holo_cofactor_metal_masks` SSOT (`A6`, `INV-CORE-METAL-INHIBITOR-ISO-4`,
/// `INV-W13-SINGLE-BATCH-GUARD-PARITY-6`).
///
/// Ensures single-construct (`parent + sequence`) structural-guard reconciliation matches batch
/// (`mutations`) mode even when the mutant construct itself abolished metal coordination (e.g.,
/// `CA2 H94A:H96A`, where mutant-frame Stage-3 vets `ZN` out).
pub(crate) fn collect_parent_frame_vetted_metal_atom_indices(
    p3d_opt: Option<&StructureVaultReader>,
    p3d_ctx: &PrecomputedCluster3d,
    parent: &[Residue],
    redox_ctx: SecretoryRedoxContext,
) -> Vec<u16> {
    if parent.is_empty()
        || p3d_ctx.atoms0.is_empty()
        || is_unmodeled_or_low_complexity_p3d_template(p3d_ctx)
        || !p3d_ctx
            .resolved_3d
            .bound_cofactors
            .iter()
            .any(CofactorCode::is_coordinating_metal_or_cluster)
    {
        return Vec::new();
    }
    let proj = AtomConstructProjection::<Construct>::build(p3d_ctx, parent);
    let policy = SiblingConsensusPolicy::from_primary_template(p3d_ctx, p3d_opt);
    let target_opt = resolve_sibling_target_accession_and_span(p3d_ctx, &proj);
    let census = p3d_opt.and_then(|p3d_reader| {
        let target = target_opt.as_ref()?;
        let scope = SiblingCensusScope {
            target_acc_bytes: target.acc_bytes.as_ref(),
            primary_canon_span: target.canonical_span,
            primary_atoms_len: p3d_ctx.atoms0.len(),
        };
        collect_same_accession_cofactor_census(p3d_reader, &target.accession, &scope, policy)
    });
    let holo = validate_direct_template_cofactors_scoped(&DirectTemplateValidationSpec {
        holo_ctx: p3d_ctx,
        p3d_opt,
        construct_residues: parent,
        proj_override: Some(&proj),
        redox_ctx,
        biotin_pdom_corroborated: false,
        target_code: None,
        census: census.as_ref(),
    });
    if holo.vetted_primary_metal_atom_contacts.as_ref().is_empty()
        || holo.direct_primary_verified_cofactors.is_empty()
    {
        return Vec::new();
    }
    let mut mask_bound_cofactors: Vec<CofactorCode> = holo
        .direct_primary_verified_cofactors
        .iter()
        .copied()
        .filter(CofactorCode::is_coordinating_metal_or_cluster)
        .collect();
    if mask_bound_cofactors.is_empty() {
        return Vec::new();
    }
    for &code in &p3d_ctx.resolved_3d.bound_cofactors {
        if !code.is_coordinating_metal_or_cluster() && !mask_bound_cofactors.contains(&code) {
            mask_bound_cofactors.push(code);
        }
    }
    let atoms0 = &p3d_ctx.atoms0;
    let active = p3d_ctx.active_3d_residues();
    let template_slice = &active[..atoms0.len().min(active.len())];
    let mut parent_atom_residues: Vec<Residue> = Vec::with_capacity(template_slice.len());
    for (a_idx, &tpl_res) in template_slice.iter().enumerate() {
        let res = proj
            .atom_to_construct_usize(a_idx)
            .and_then(|q0| parent.get(q0).copied())
            .unwrap_or(tpl_res);
        parent_atom_residues.push(res);
    }
    let unmapped_mask = proj.unmapped_atom_exclude_mask(atoms0.len(), parent.len());
    let holo_masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: atoms0,
            template_residues: template_slice,
            construct_atom_residues: Some(&parent_atom_residues),
            unmapped_atom_exclude_mask: unmapped_mask.as_deref(),
            polymer_gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
            chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(
                p3d_ctx,
            ),
            bound_cofactors: &mask_bound_cofactors,
            raw_cofactor_contacts_0based: holo
                .vetted_primary_metal_atom_contacts
                .as_ref()
                .non_porphyrin_slice(),
            porphyrin_direct_metal_contacts_0based: holo
                .vetted_primary_metal_atom_contacts
                .as_ref()
                .porphyrin_direct_metal_slice(),
        });
    holo_masks
        .verified_atom_indices
        .into_iter()
        .filter_map(|a| u16::try_from(a).ok())
        .collect()
}

fn validate_direct_template_cofactors_scoped(
    spec: &DirectTemplateValidationSpec<'_>,
) -> ValidatedHoloCofactorResult {
    let holo_ctx = spec.holo_ctx;
    let construct_residues = spec.construct_residues;
    let mut out = ValidatedHoloCofactorResult::empty(construct_residues.len());
    let candidate_cofactors: Vec<CofactorCode> = holo_ctx
        .resolved_3d
        .bound_cofactors
        .iter()
        .copied()
        .filter(|c| {
            if let Some(tc) = spec.target_code
                && *c != tc
                && !is_metal_coassist_organic_cofactor(*c)
            {
                return false;
            }
            c.classify_cofactor().is_some()
                && !is_glycan_core_marker(*c)
                && !is_crystallographic_buffer_sugar(*c)
        })
        .collect();
    if candidate_cofactors.is_empty()
        || spec
            .target_code
            .is_some_and(|tc| !candidate_cofactors.contains(&tc))
    {
        return out;
    }
    let biotin_corroborated = candidate_cofactors.iter().any(|c| c.as_str() == "BTN")
        && (spec.biotin_pdom_corroborated || is_biotin_sequence_corroborated(construct_residues));
    let atoms0 = &holo_ctx.atoms0;
    let active = holo_ctx.active_3d_residues();
    let template_slice = &active[..atoms0.len().min(active.len())];
    let owned_proj;
    let proj = if let Some(p) = spec.proj_override {
        p
    } else {
        owned_proj = AtomConstructProjection::<Construct>::build(holo_ctx, construct_residues);
        &owned_proj
    };
    let mut resolved = resolve_ligand_sites(holo_ctx, spec.p3d_opt, &candidate_cofactors, proj);
    if resolved.sites.is_empty() {
        return out;
    }

    let gap_runs = holo_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(gap_runs, atoms0.len());
    let glycan_tree_sites = collect_glycan_tree_sites(
        atoms0,
        template_slice,
        &canon_gaps,
        std::mem::take(&mut resolved.glycan_core_sites),
        resolved
            .sites
            .iter()
            .map(|s| (s.code, s.chemistry, s.atoms.clone())),
    );
    let chi_frame =
        crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(holo_ctx);
    let template_sg_disulfide_mask = pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
        &pvault_3d::HseSapInput {
            residues: Some(template_slice),
            polymer_gap_runs: gap_runs,
            chi_frame,
            authoritative_disulfide_pairs: &holo_ctx.resolved_3d.disulfide_pairs,
            authoritative_interchain_disulfide_positions: &holo_ctx
                .resolved_3d
                .interchain_disulfide_positions,
            ..pvault_3d::HseSapInput::new(atoms0)
        },
        None,
    );
    let is_heteromeric_assembly1 =
        crate::structural_model::is_p3d_chain_heteromeric_assembly1(spec.p3d_opt, holo_ctx);
    let env = SiteEvalEnv {
        atoms0,
        template_residues: template_slice,
        template_sg_disulfide_mask: &template_sg_disulfide_mask,
        construct_residues,
        proj,
        redox_ctx: spec.redox_ctx,
        chi_frame,
        canon_gaps: &canon_gaps,
        glycan_core_sites: &glycan_tree_sites,
        glycan_core_presence: resolved.glycan_core_presence,
        is_heteromeric_assembly1,
        biotin_corroborated,
        census: spec.census,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let (mut accepted, _) = evaluate_resolved_sites(&mut resolved.sites, &env);
    if let Some(tc) = spec.target_code {
        accepted.retain(|a| a.code == tc);
    }
    finalize_accepted_sites(&resolved.sites, &accepted, &env, &mut out);
    out
}

/// Minimum distinct experimental PDB entries (`>= 4`) and occupancy floor (`>= 25%`, matching
/// [`PRIMARY_PROSTHETIC_CONSENSUS_MIN_PDBS`]) allowing Stage-3 sibling recovery of a native
/// prosthetic/folding cofactor when apo/mutant/metal-depleted structures depress occupancy below
/// 50% (e.g., Cu/Zn SOD1 `P00441` where `CU` is present in ~37% of PDBs alongside `2C9V`).
const SIBLING_PROSTHETIC_MULTI_PDB_MIN_HOLO: u16 = 4;
/// Minimum distinct unoccupied coordinating construct residues required before Stage-3 sibling
/// recovery may admit a second coordinating metal onto a construct that already holds a verified
/// coordinating metal, admitting bridged heterobimetallic centers (e.g., `SOD1` `CU` sharing only
/// bridging `His64` with `ZN` and retaining 3 unique donors) while rejecting same-site isomorphous
/// substitutions (`Co2+`/`Cd2+`/`Mn2+` soaked into an occupied `Zn2+`/`Mg2+` donor shell).
const MIN_DISJOINT_SIBLING_METAL_DONORS: usize = 2;

#[inline]
#[must_use]
const fn passes_sibling_prosthetic_consensus(holo_entries: u16, total_entries: u16) -> bool {
    if total_entries < 2 || holo_entries < 2 {
        return false;
    }
    let holo = holo_entries as u32;
    let total = total_entries as u32;
    holo.saturating_mul(2) >= total
        || (holo_entries >= SIBLING_PROSTHETIC_MULTI_PDB_MIN_HOLO
            && holo.saturating_mul(4) >= total)
}

#[derive(Default)]
struct VerifiedFamilyMask {
    group_mask: u32,
    exact_codes: Vec<CofactorCode>,
}

impl VerifiedFamilyMask {
    fn from_verified_codes(codes: &[CofactorCode]) -> Self {
        let mut mask = Self::default();
        for &code in codes {
            match CofactorOccupancyFamily::from_code(code) {
                CofactorOccupancyFamily::Group(g) => {
                    mask.group_mask |= 1u32 << (g as u8);
                }
                CofactorOccupancyFamily::Exact(c) => {
                    if !mask.exact_codes.contains(&c) {
                        mask.exact_codes.push(c);
                    }
                }
            }
        }
        mask
    }

    #[inline]
    fn contains_family(&self, family: CofactorOccupancyFamily) -> bool {
        match family {
            CofactorOccupancyFamily::Group(g) => (self.group_mask & (1u32 << (g as u8))) != 0,
            CofactorOccupancyFamily::Exact(c) => self.exact_codes.contains(&c),
        }
    }
}

struct OccupiedMetalConstructState {
    occupied: Vec<bool>,
    any_occupied: bool,
}

impl OccupiedMetalConstructState {
    fn from_primary(
        primary_proj: &AtomConstructProjection,
        out: &ValidatedHoloCofactorResult,
        construct_len: usize,
    ) -> Self {
        let mut occupied = vec![false; construct_len];
        let mut any_occupied = false;
        for atom_u16 in out.vetted_primary_metal_atom_contacts.as_ref().iter_all() {
            if let Some(q_idx) = primary_proj.atom_to_construct_usize(usize::from(atom_u16))
                && let Some(slot) = occupied.get_mut(q_idx)
            {
                *slot = true;
                any_occupied = true;
            }
        }
        for &q_u16 in out
            .vetted_primary_alkaline_metal_construct_contacts
            .as_ref()
            .as_slice()
        {
            if let Some(slot) = occupied.get_mut(usize::from(q_u16)) {
                *slot = true;
                any_occupied = true;
            }
        }
        Self {
            occupied,
            any_occupied,
        }
    }

    fn has_disjoint_donors(&self, cand_positions: &[usize]) -> bool {
        if !self.any_occupied {
            return true;
        }
        cand_positions
            .iter()
            .filter(|&&q_idx| !self.occupied[q_idx])
            .count()
            >= MIN_DISJOINT_SIBLING_METAL_DONORS
    }

    fn mark_admitted(&mut self, positions: &[usize]) {
        for &q_idx in positions {
            if let Some(slot) = self.occupied.get_mut(q_idx) {
                *slot = true;
                self.any_occupied = true;
            }
        }
    }
}

#[inline]
fn spans_overlap_1based(a: (u16, u16), b: (u16, u16)) -> bool {
    a.0 <= b.1 && b.0 <= a.1
}

#[inline]
fn union_span_opt(cur: Option<(u16, u16)>, add: Option<(u16, u16)>) -> Option<(u16, u16)> {
    match (cur, add) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn target_acc_canonical_span_for_segments(
    segments: &[RawRefSeqSegment],
    target_acc: &[u8; 16],
) -> Option<(u16, u16)> {
    let mut lo = u16::MAX;
    let mut hi = 0u16;
    for seg in segments {
        if &seg.ref_accession == target_acc
            && seg.ref_start_1based > 0
            && seg.ref_end_1based >= seg.ref_start_1based
        {
            lo = lo.min(seg.ref_start_1based);
            hi = hi.max(seg.ref_end_1based);
        }
    }
    (lo <= hi && hi > 0).then_some((lo, hi))
}

fn project_atoms_to_target_acc_canonical_span(
    segments: &[RawRefSeqSegment],
    gap_runs: &[pvault_core::types::PolymerGapRun],
    target_acc: &[u8; 16],
    contacts: &[u16],
) -> Option<(u16, u16)> {
    if contacts.is_empty() {
        return None;
    }
    let mut in_target = 0usize;
    let mut lo = u16::MAX;
    let mut hi = 0u16;
    for &atom_u16 in contacts {
        for seg in segments {
            if &seg.ref_accession == target_acc
                && atom_u16 >= seg.chain_atom_start
                && atom_u16 < seg.chain_atom_end
            {
                let cpos = pvault_core::types::canonical_pos_1based_for_atom_in_segment(
                    seg,
                    gap_runs,
                    usize::from(atom_u16),
                );
                if let Ok(cpos_u16) = u16::try_from(cpos)
                    && cpos_u16 > 0
                {
                    in_target += 1;
                    lo = lo.min(cpos_u16);
                    hi = hi.max(cpos_u16);
                }
                break;
            }
        }
    }
    if in_target == 0 || in_target.saturating_mul(2) < contacts.len() || lo > hi {
        None
    } else {
        Some((lo, hi))
    }
}

struct ResolvedSiblingTarget {
    accession: String,
    acc_bytes: Option<[u8; 16]>,
    canonical_span: Option<(u16, u16)>,
}

fn resolve_sibling_target_accession_and_span(
    primary_3d: &PrecomputedCluster3d,
    primary_proj: &AtomConstructProjection,
) -> Option<ResolvedSiblingTarget> {
    let atoms_len = primary_3d.atoms0.len();
    if !primary_3d.resolved_3d.ref_segments.is_empty()
        && let Some(acc_bytes) = elect_query_aligned_ref_accession(
            &primary_3d.resolved_3d.ref_segments,
            primary_proj,
            atoms_len,
        )
    {
        let end = acc_bytes.iter().position(|&b| b == 0).unwrap_or(16);
        if let Ok(acc_str) = core::str::from_utf8(&acc_bytes[..end])
            && !acc_str.is_empty()
        {
            let mapped_atoms: Vec<u16> = (0..atoms_len)
                .filter(|&a| primary_proj.atom_to_construct_usize(a).is_some())
                .filter_map(|a| u16::try_from(a).ok())
                .collect();
            let span = project_atoms_to_target_acc_canonical_span(
                &primary_3d.resolved_3d.ref_segments,
                &primary_3d.resolved_3d.ensemble.state0.gap_runs,
                &acc_bytes,
                &mapped_atoms,
            )
            .or_else(|| {
                target_acc_canonical_span_for_segments(
                    &primary_3d.resolved_3d.ref_segments,
                    &acc_bytes,
                )
            });
            return Some(ResolvedSiblingTarget {
                accession: acc_str.to_owned(),
                acc_bytes: Some(acc_bytes),
                canonical_span: span,
            });
        }
    }
    for raw in [
        primary_3d.resolved_3d.secondary_accession.as_deref(),
        primary_3d.resolved_3d.primary_accession.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(stem) = pvault_core::types::extract_canonical_uniprot_stem(raw) {
            let encoded = RawRefSeqSegment::encode_ref_accession(stem);
            return Some(ResolvedSiblingTarget {
                accession: stem.to_owned(),
                acc_bytes: encoded,
                canonical_span: None,
            });
        }
    }
    None
}

fn sibling_pdb_entry_key(
    meta: &pvault_storage::metadata::MetadataIndex,
    cid: P3dChainId,
) -> [u8; 4] {
    if let Some(sid) = pvault_core::types::SeqId::new(cid.get())
        && let Ok(raw) = meta.get_accession(sid)
    {
        let b = raw.trim().as_bytes();
        if b.len() >= 4
            && b[0].is_ascii_digit()
            && b[1..4].iter().all(u8::is_ascii_alphanumeric)
            && (b.len() == 4 || matches!(b[4], b'_' | b'.' | b':' | b' ' | b'-'))
        {
            return [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
                b[3].to_ascii_uppercase(),
            ];
        }
    }
    cid.get().to_le_bytes()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CofactorOccupancyFamily {
    Group(CanonicalCofactorGroup),
    Exact(CofactorCode),
}

impl CofactorOccupancyFamily {
    #[inline]
    fn from_code(code: CofactorCode) -> Self {
        match code.canonical_group() {
            Some(group) => Self::Group(group),
            None => Self::Exact(code),
        }
    }
}

#[derive(Default)]
struct SiblingPdbEntryAcc {
    /// Merged high-resolution canonical span observed across chains of this PDB entry (inline,
    /// zero per-PDB `Vec` allocation).
    high_res_span: Option<(u16, u16)>,
    has_high_res_unscoped: bool,
    /// Bitmask over `CanonicalCofactorGroup` discriminants (`1..=24` -> bit `1u32 << (g as u8)`),
    /// eliminating per-PDB `Vec` allocations for all standard chemical families.
    holo_group_mask: u32,
    /// Fallback list for rare non-grouped `CofactorOccupancyFamily::Exact` codes (stays empty /
    /// zero-allocation for all standard metals, hemes, Fe-S, nucleotides, flavins, etc.).
    holo_exact_codes: Vec<CofactorCode>,
    /// Canonical contact spans of genuine synthetic small-molecule inhibitors bound in this PDB
    /// entry (stays empty / zero-allocation on all apo and native-cofactor-only PDB entries),
    /// used strictly under [`SiblingConsensusPolicy::ExperimentalInhibitorOccupied`] for
    /// orthosteric pocket-competition denominator censoring (`B2`).
    inhibitor_spans: Vec<(u16, u16)>,
    has_inhibitor_unscoped: bool,
}

impl SiblingPdbEntryAcc {
    #[inline]
    fn record_high_res_span(&mut self, span: Option<(u16, u16)>) {
        match span {
            Some(sp) => self.high_res_span = union_span_opt(self.high_res_span, Some(sp)),
            None => self.has_high_res_unscoped = true,
        }
    }

    #[inline]
    fn record_inhibitor_span(&mut self, span: Option<(u16, u16)>) {
        match span {
            Some(sp) => {
                if let Some(existing) = self
                    .inhibitor_spans
                    .iter_mut()
                    .find(|cur| spans_overlap_1based(**cur, sp))
                {
                    existing.0 = existing.0.min(sp.0);
                    existing.1 = existing.1.max(sp.1);
                } else if self.inhibitor_spans.len() < 8 {
                    self.inhibitor_spans.push(sp);
                }
            }
            None => self.has_inhibitor_unscoped = true,
        }
    }

    #[inline]
    fn has_orthosteric_inhibitor_for(
        &self,
        fam_span: Option<(u16, u16)>,
        allow_unscoped: bool,
    ) -> bool {
        if let Some(f_sp) = fam_span
            && !self.inhibitor_spans.is_empty()
        {
            return self
                .inhibitor_spans
                .iter()
                .any(|&isp| spans_overlap_1based(isp, f_sp));
        }
        allow_unscoped && (self.has_inhibitor_unscoped || !self.inhibitor_spans.is_empty())
    }

    #[inline]
    fn covers_high_res_for_span(&self, fam_span: Option<(u16, u16)>) -> bool {
        if self.has_high_res_unscoped {
            return true;
        }
        match (fam_span, self.high_res_span) {
            (Some(l_sp), Some(e_sp)) => spans_overlap_1based(l_sp, e_sp),
            (None, Some(_)) => true,
            (_, None) => false,
        }
    }

    /// Returns `true` iff this sibling PDB entry covers `primary_canon_span` at high resolution
    /// (`<= 3.00 Å`), carries zero valence-vetted biological holo cofactor families, and carries
    /// zero overlapping or unscoped synthetic small-molecule inhibitors (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    fn is_unoccupied_high_res_apo_for_span(&self, primary_canon_span: Option<(u16, u16)>) -> bool {
        self.covers_high_res_for_span(primary_canon_span)
            && self.holo_group_mask == 0
            && self.holo_exact_codes.is_empty()
            && !self.has_orthosteric_inhibitor_for(primary_canon_span, true)
    }

    #[inline]
    fn contains_family(&self, family: CofactorOccupancyFamily) -> bool {
        match family {
            CofactorOccupancyFamily::Group(g) => (self.holo_group_mask & (1u32 << (g as u8))) != 0,
            CofactorOccupancyFamily::Exact(c) => self.holo_exact_codes.contains(&c),
        }
    }

    #[inline]
    fn insert_family(&mut self, family: CofactorOccupancyFamily) -> bool {
        match family {
            CofactorOccupancyFamily::Group(g) => {
                let bit = 1u32 << (g as u8);
                let is_new = (self.holo_group_mask & bit) == 0;
                self.holo_group_mask |= bit;
                is_new
            }
            CofactorOccupancyFamily::Exact(c) => {
                if self.holo_exact_codes.contains(&c) {
                    false
                } else {
                    self.holo_exact_codes.push(c);
                    true
                }
            }
        }
    }
}

struct FamilyCofactorAgg {
    family: CofactorOccupancyFamily,
    canon_span: Option<(u16, u16)>,
    holo_entries: u16,
    /// Best `(res_hundredths, cid_raw, code)` representative across `ProstheticMetalOrRedox |
    /// FoldingEssentialLigand` observations in this chemical family for Stage-3 sibling recovery.
    best_prosthetic_rep: Option<(u16, u32, CofactorCode)>,
    /// Best `(res_hundredths, cid_raw, code)` representative across `ReversibleCatalyticSubstrate`
    /// observations in this chemical family, consumed strictly under
    /// [`SiblingConsensusPolicy::ExperimentalInhibitorOccupied`] (`B2`).
    best_substrate_rep: Option<(u16, u32, CofactorCode)>,
}

/// Closed 1-byte policy governing Stage-3 same-accession sibling prosthetic cofactor recovery
/// (`INV-W7-1`, `B2`, `size_of == 1`, `size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SiblingConsensusPolicy {
    /// Experimental primary template (PDB / cryo-EM / NMR) with an unoccupied pocket: enforces
    /// multi-PDB consensus (`>= 2` covering PDB entries, `>= 2` holo entries) over prosthetic and
    /// folding-essential cofactors so apo experimental crystals resist single-soak carrier artifacts.
    ExperimentalApoUnoccupied = 1,
    /// Non-experimental primary template (AFDB / `ESMFold`, zero negative apo evidence): permits
    /// unanimous `1/1` single-PDB prosthetic/folding-essential holo recovery (`Cytochrome b5 P00167`
    /// `2I96_A` `HEM`) while enforcing identical multi-PDB consensus whenever `total_entries >= 2`
    /// (preserving `apo_cofactor_fpr = 0.0000` on multi-PDB carriers like HSA `1N5U`).
    NonExperimentalTemplate = 2,
    /// Experimental primary template occupied by a genuine synthetic small-molecule drug/inhibitor
    /// (`PocketOccupancyAuthority::InhibitorOccupied`, e.g., `3AGL` on PKA `P17612` or inhibitor-bound
    /// kinases): censors orthosteric inhibitor-occupied sibling crystals from the candidate's
    /// denominator and admits multi-PDB consensus `ReversibleCatalyticSubstrate` (`ATP`/`ANP`/`ADP`)
    /// alongside prosthetic/folding-essential cofactors (`MG`/`MN`).
    ExperimentalInhibitorOccupied = 3,
}

const _: () = assert!(core::mem::size_of::<SiblingConsensusPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SiblingConsensusPolicy>>() == 1);

impl SiblingConsensusPolicy {
    #[inline]
    #[must_use]
    fn from_primary_template<S: VaultStorage>(
        primary_3d: &PrecomputedCluster3d,
        p3d_reader: Option<&StructureVaultReader<S>>,
    ) -> Self {
        if primary_3d
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
        {
            if classify_template_pocket_occupancy(primary_3d, p3d_reader).has_inhibitor() {
                Self::ExperimentalInhibitorOccupied
            } else {
                Self::ExperimentalApoUnoccupied
            }
        } else {
            Self::NonExperimentalTemplate
        }
    }

    #[inline]
    #[must_use]
    const fn min_pdb_entries(self) -> usize {
        match self {
            Self::ExperimentalApoUnoccupied | Self::ExperimentalInhibitorOccupied => 2,
            Self::NonExperimentalTemplate => 1,
        }
    }

    #[inline]
    #[must_use]
    fn accepts_sibling_occupancy(self, occ: PdbHoloOccupancy, rep_code: CofactorCode) -> bool {
        match self {
            Self::ExperimentalApoUnoccupied | Self::ExperimentalInhibitorOccupied => {
                occ.holo_entries >= 2
                    && passes_sibling_prosthetic_consensus(occ.holo_entries, occ.total_entries)
            }
            Self::NonExperimentalTemplate => {
                if occ.total_entries <= 1 {
                    // Unanimous 1/1 recovery from a lone sibling PDB is restricted strictly to
                    // polyatomic prosthetic redox/covalent cofactors (`ProstheticMetalOrRedox`
                    // excluding monoatomic metals: `HEM`/`HEC`, `SF4`/`FES`, `FAD`/`FMN`, `PLP`,
                    // `BTN`, `B12`, `TPP`, `PQQ`, `MGD`, `H4B`) so single-PDB crystallographic
                    // metal-salt (`ZN`/`CA`/`MG`) or nucleotide soaks never inflate
                    // `holo3d_cofactor_fpr`.
                    occ.total_entries == 1
                        && occ.holo_entries == 1
                        && rep_code.classify_cofactor()
                            == Some(CofactorClass::ProstheticMetalOrRedox)
                        && !rep_code.is_monoatomic_biological_metal()
                } else {
                    occ.holo_entries >= 2
                        && passes_sibling_prosthetic_consensus(occ.holo_entries, occ.total_entries)
                }
            }
        }
    }
}

struct SiblingConsensusCandidate {
    code: CofactorCode,
    occupancy: PdbHoloOccupancy,
    rep_cid: P3dChainId,
}

/// Single-pass zero-copy `soa_3d()` multi-PDB cofactor census shared by Stage 1 (organic vetting),
/// Stage 2 (metal/heme vetting), and Stage 3 (pooled chemical-family prosthetic/folding sibling
/// recovery) with zero duplicate `.p3d` scans (`INV-W3-2`, Requirement 4).
pub(super) struct SameAccessionCofactorCensus {
    pdb_entries: BTreeMap<[u8; 4], SiblingPdbEntryAcc>,
    family_aggs: Vec<FamilyCofactorAgg>,
}

impl SameAccessionCofactorCensus {
    /// Returns `true` iff at least one sibling PDB entry in this accession census is a genuine
    /// high-resolution (`<= 3.00 Å`) unoccupied apo crystal covering `primary_canon_span`
    /// (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub(super) fn has_high_res_unoccupied_apo_sibling(
        &self,
        primary_canon_span: Option<(u16, u16)>,
    ) -> bool {
        self.pdb_entries
            .values()
            .any(|entry| entry.is_unoccupied_high_res_apo_for_span(primary_canon_span))
    }

    /// Summarizes replicated `<= 3.00 Å` non-inhibitor PDB coverage and all valence-vetted
    /// biological holo groups observed across this accession's experimental PDB census
    /// (`INV-W14A-PFAM-EXP-REFUTE-3`).
    #[must_use]
    pub(super) fn summarize_for_pfam_refutation(
        &self,
        primary_canon_span: Option<(u16, u16)>,
    ) -> ExpPdbCofactorCensusSummary {
        let mut high_res_non_inhibitor_pdb_count = 0u16;
        let mut observed_holo_group_mask = 0u32;
        for entry in self.pdb_entries.values() {
            observed_holo_group_mask |= entry.holo_group_mask;
            if entry.covers_high_res_for_span(primary_canon_span)
                && !entry.has_orthosteric_inhibitor_for(primary_canon_span, true)
            {
                high_res_non_inhibitor_pdb_count =
                    high_res_non_inhibitor_pdb_count.saturating_add(1);
            }
        }
        ExpPdbCofactorCensusSummary {
            high_res_non_inhibitor_pdb_count,
            observed_holo_group_mask,
        }
    }

    fn family_occupancy_for_parts(
        &self,
        fam: CofactorOccupancyFamily,
        holo_entries: u16,
        fam_span: Option<(u16, u16)>,
    ) -> PdbHoloOccupancy {
        let mut total_entries = 0u16;
        for entry in self.pdb_entries.values() {
            if entry.contains_family(fam) || entry.covers_high_res_for_span(fam_span) {
                total_entries = total_entries.saturating_add(1);
            }
        }
        PdbHoloOccupancy {
            holo_entries,
            total_entries,
        }
    }

    fn family_occupancy(&self, code: CofactorCode) -> PdbHoloOccupancy {
        let fam = CofactorOccupancyFamily::from_code(code);
        let (holo_entries, fam_span) = self
            .family_aggs
            .iter()
            .find(|a| a.family == fam)
            .map_or((0u16, None), |a| (a.holo_entries, a.canon_span));
        self.family_occupancy_for_parts(fam, holo_entries, fam_span)
    }

    pub(crate) fn valid_occupancy_for_code(&self, code: CofactorCode) -> Option<PdbHoloOccupancy> {
        let occ = self.family_occupancy(code);
        occ.is_valid().then_some(occ)
    }

    /// Primary-template prosthetic/metal `>= 25%` consensus gate across `>= 4` covering PDBs.
    pub(crate) fn passes_primary_prosthetic_consensus(&self, code: CofactorCode) -> bool {
        let occ = self.family_occupancy(code);
        occ.total_entries < PRIMARY_PROSTHETIC_CONSENSUS_MIN_PDBS
            || u32::from(occ.holo_entries).saturating_mul(4) >= u32::from(occ.total_entries)
    }

    /// Unified `>= 10%` catalytic nucleotide/substrate/co-assisted-`MG` consensus gate across
    /// `>= 5` covering PDBs (`INV-C3`, `INV-C6`).
    pub(crate) fn passes_primary_substrate_consensus(&self, code: CofactorCode) -> bool {
        let occ = self.family_occupancy(code);
        occ.total_entries < PRIMARY_SUBSTRATE_CONSENSUS_MIN_PDBS
            || u32::from(occ.holo_entries).saturating_mul(10) >= u32::from(occ.total_entries)
    }

    pub(crate) fn passes_primary_consensus(&self, code: CofactorCode) -> bool {
        let Some(class) = code.classify_cofactor() else {
            return true;
        };
        match class {
            CofactorClass::SmallMoleculeLigandOrInhibitor => false,
            CofactorClass::ProstheticMetalOrRedox => self.passes_primary_prosthetic_consensus(code),
            CofactorClass::FoldingEssentialLigand => {
                if code.is_alkaline_earth_cation() {
                    self.passes_primary_prosthetic_consensus(code)
                } else {
                    self.passes_primary_substrate_consensus(code)
                }
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                self.passes_primary_substrate_consensus(code)
            }
        }
    }

    fn family_occupancy_excluding_orthosteric_inhibitors(
        &self,
        fam: CofactorOccupancyFamily,
        holo_entries: u16,
        fam_span: Option<(u16, u16)>,
        rep_code: CofactorCode,
    ) -> PdbHoloOccupancy {
        let allow_unscoped = rep_code.classify_cofactor()
            == Some(CofactorClass::ReversibleCatalyticSubstrate)
            || rep_code.is_divalent_nucleotide_bridge_cation();
        let mut total_entries = 0u16;
        for entry in self.pdb_entries.values() {
            if entry.contains_family(fam)
                || (entry.covers_high_res_for_span(fam_span)
                    && !entry.has_orthosteric_inhibitor_for(fam_span, allow_unscoped))
            {
                total_entries = total_entries.saturating_add(1);
            }
        }
        PdbHoloOccupancy {
            holo_entries,
            total_entries,
        }
    }

    fn finalize_sibling_candidates(
        &self,
        already_verified: &VerifiedFamilyMask,
        policy: SiblingConsensusPolicy,
    ) -> Vec<SiblingConsensusCandidate> {
        let mut passing: Vec<SiblingConsensusCandidate> = Vec::new();
        for agg in &self.family_aggs {
            if already_verified.contains_family(agg.family) {
                continue;
            }
            let rep = match policy {
                SiblingConsensusPolicy::ExperimentalInhibitorOccupied => {
                    agg.best_prosthetic_rep.or(agg.best_substrate_rep)
                }
                SiblingConsensusPolicy::ExperimentalApoUnoccupied
                | SiblingConsensusPolicy::NonExperimentalTemplate => agg.best_prosthetic_rep,
            };
            let Some((_, rep_raw, rep_code)) = rep else {
                continue;
            };
            let occupancy = match policy {
                SiblingConsensusPolicy::ExperimentalInhibitorOccupied => self
                    .family_occupancy_excluding_orthosteric_inhibitors(
                        agg.family,
                        agg.holo_entries,
                        agg.canon_span,
                        rep_code,
                    ),
                SiblingConsensusPolicy::ExperimentalApoUnoccupied
                | SiblingConsensusPolicy::NonExperimentalTemplate => {
                    self.family_occupancy_for_parts(agg.family, agg.holo_entries, agg.canon_span)
                }
            };
            if !policy.accepts_sibling_occupancy(occupancy, rep_code) {
                continue;
            }
            if let Some(rep_cid) = P3dChainId::new(rep_raw) {
                passing.push(SiblingConsensusCandidate {
                    code: rep_code,
                    occupancy,
                    rep_cid,
                });
            }
        }
        passing.sort_unstable_by(|a, b| {
            b.occupancy
                .holo_entries
                .cmp(&a.occupancy.holo_entries)
                .then_with(|| a.code.cmp(&b.code))
        });
        passing.truncate(MAX_CONSENSUS_COFACTORS_TO_UNPACK);
        passing
    }
}

fn upsert_family_cofactor_agg(
    aggs: &mut Vec<FamilyCofactorAgg>,
    family: CofactorOccupancyFamily,
    canon_span: Option<(u16, u16)>,
    is_new_pdb_for_family: bool,
    prosthetic_rep: Option<(u16, u32, CofactorCode)>,
    substrate_rep: Option<(u16, u32, CofactorCode)>,
) {
    if let Some(slot) = aggs.iter_mut().find(|a| a.family == family) {
        slot.canon_span = union_span_opt(slot.canon_span, canon_span);
        if is_new_pdb_for_family {
            slot.holo_entries = slot.holo_entries.saturating_add(1);
        }
        if let Some(cand) = prosthetic_rep
            && slot
                .best_prosthetic_rep
                .is_none_or(|cur| (cand.0, cand.1) < (cur.0, cur.1))
        {
            slot.best_prosthetic_rep = Some(cand);
        }
        if let Some(cand) = substrate_rep
            && slot
                .best_substrate_rep
                .is_none_or(|cur| (cand.0, cand.1) < (cur.0, cur.1))
        {
            slot.best_substrate_rep = Some(cand);
        }
    } else {
        aggs.push(FamilyCofactorAgg {
            family,
            canon_span,
            holo_entries: u16::from(is_new_pdb_for_family),
            best_prosthetic_rep: prosthetic_rep,
            best_substrate_rep: substrate_rep,
        });
    }
}

struct SiblingCensusScope<'a> {
    target_acc_bytes: Option<&'a [u8; 16]>,
    primary_canon_span: Option<(u16, u16)>,
    primary_atoms_len: usize,
}

struct SiblingChainScanItem<'a> {
    c_idx: usize,
    segs: &'a [RawRefSeqSegment],
    rep_key: (u16, u32),
}

fn scan_sibling_chain_ligands(
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    item: &SiblingChainScanItem<'_>,
    scope: &SiblingCensusScope<'_>,
    pdb_entry: &mut SiblingPdbEntryAcc,
    family_aggs: &mut Vec<FamilyCofactorAgg>,
) {
    let c_idx = item.c_idx;
    if soa.chain_ligand_entries(c_idx).is_empty() {
        return;
    }
    let has_non_inhibitor_organic = soa.chain_ligand_entries_iter(c_idx).any(|e| {
        is_metal_coassist_organic_cofactor(e.code) && passes_chain_local_contact_dist(e.chemistry)
    });
    let glycan_core_presence =
        resolve_chain_glycan_core_presence(soa, c_idx, scope.target_acc_bytes);
    let mut cached_gap_runs: Option<&[pvault_core::types::PolymerGapRun]> = None;
    for lig in soa.chain_ligand_entries_iter(c_idx) {
        let excluded_sugar = is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: lig.code,
            chemistry: lig.chemistry,
            contact_atoms: lig.contact_positions,
            glycan_core_presence,
            spatial: None,
        });
        if excluded_sugar || !passes_chain_local_contact_dist(lig.chemistry) {
            continue;
        }
        if is_genuine_small_molecule_inhibitor(lig.code) {
            if let (Some(acc_b), false) = (scope.target_acc_bytes, item.segs.is_empty()) {
                let gap_runs = *cached_gap_runs.get_or_insert_with(|| soa.chain_gap_runs(c_idx));
                if let Some(i_sp) = project_atoms_to_target_acc_canonical_span(
                    item.segs,
                    gap_runs,
                    acc_b,
                    lig.contact_positions,
                ) && scope
                    .primary_canon_span
                    .is_none_or(|p_sp| spans_overlap_1based(i_sp, p_sp))
                {
                    pdb_entry.record_inhibitor_span(Some(i_sp));
                }
            } else {
                pdb_entry.record_inhibitor_span(None);
            }
            continue;
        }
        let Some(class) = lig
            .code
            .classify_cofactor()
            .filter(|&c| is_audit_cofactor_class(c))
        else {
            continue;
        };
        if pvault_3d::MetalClass::from_code(lig.code).is_some()
            && classify_metal_valence(lig.code, lig.chemistry, has_non_inhibitor_organic)
                == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        let lig_span = if let (Some(acc_b), false) = (scope.target_acc_bytes, item.segs.is_empty())
        {
            let gap_runs = *cached_gap_runs.get_or_insert_with(|| soa.chain_gap_runs(c_idx));
            let Some(l_sp) = project_atoms_to_target_acc_canonical_span(
                item.segs,
                gap_runs,
                acc_b,
                lig.contact_positions,
            ) else {
                continue;
            };
            if let Some(p_sp) = scope.primary_canon_span
                && !spans_overlap_1based(l_sp, p_sp)
            {
                continue;
            }
            Some(l_sp)
        } else {
            None
        };
        let family = CofactorOccupancyFamily::from_code(lig.code);
        let is_new_pdb_for_family = pdb_entry.insert_family(family);
        let prosthetic_rep = matches!(
            class,
            CofactorClass::ProstheticMetalOrRedox | CofactorClass::FoldingEssentialLigand
        )
        .then_some((item.rep_key.0, item.rep_key.1, lig.code));
        let substrate_rep = (class == CofactorClass::ReversibleCatalyticSubstrate).then_some((
            item.rep_key.0,
            item.rep_key.1,
            lig.code,
        ));
        upsert_family_cofactor_agg(
            family_aggs,
            family,
            lig_span,
            is_new_pdb_for_family,
            prosthetic_rep,
            substrate_rep,
        );
    }
}

/// Zero-copy `soa_3d()` same-accession cofactor census (`INV-3`, `INV-W3-2`, Requirement 4):
/// scans up to `128` distinct experimental PDB entries (`<= 2,048` raw chains) ONCE with zero
/// coordinate/sequence unpacking, tallying all 3 non-inhibitor classes by
/// [`CofactorOccupancyFamily`] for primary-template vetting AND pooled-family Stage-3 sibling
/// recovery restricted to `ProstheticMetalOrRedox | FoldingEssentialLigand`.
/// Builds a zero-copy same-accession primary cofactor census for `primary_3d` (when available)
/// so template-side metal site vetting shares the exact `SameAccessionCofactorCensus` consensus
/// gate (`INV-CMM-1`, `INV-W9-EXCISED-SITE`).
pub(super) fn build_template_primary_census<S: VaultStorage>(
    p3d_reader: &StructureVaultReader<S>,
    primary_3d: &PrecomputedCluster3d,
    primary_proj: &AtomConstructProjection,
) -> Option<SameAccessionCofactorCensus> {
    let target = resolve_sibling_target_accession_and_span(primary_3d, primary_proj)?;
    let scope = SiblingCensusScope {
        target_acc_bytes: target.acc_bytes.as_ref(),
        primary_canon_span: target.canonical_span,
        primary_atoms_len: primary_3d.atoms0.len(),
    };
    collect_same_accession_cofactor_census_generic(
        p3d_reader,
        &target.accession,
        &scope,
        SiblingConsensusPolicy::ExperimentalApoUnoccupied,
    )
}

fn collect_same_accession_cofactor_census_generic<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    target_acc_str: &str,
    scope: &SiblingCensusScope<'_>,
    policy: SiblingConsensusPolicy,
) -> Option<SameAccessionCofactorCensus> {
    let min_pdb_entries = policy.min_pdb_entries();
    let raw_cids = p3d.resolve_join(CrossTableJoinKey::ByAccession(target_acc_str));
    if raw_cids.len() < min_pdb_entries {
        return None;
    }
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let chains = view.chains();
    let meta = p3d.metadata();
    let mut pdb_entries: BTreeMap<[u8; 4], SiblingPdbEntryAcc> = BTreeMap::new();
    let mut family_aggs: Vec<FamilyCofactorAgg> = Vec::new();
    let mut last_pdb_key: Option<[u8; 4]> = None;

    for cid in raw_cids.into_iter().take(MAX_SIBLING_RAW_CHAINS) {
        let c_idx = cid.get() as usize;
        if !soa
            .source(c_idx)
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
        {
            continue;
        }
        let pdb_key = sibling_pdb_entry_key(meta, cid);
        if pdb_entries.len() >= MAX_SIBLING_PDB_ENTRIES
            && Some(pdb_key) != last_pdb_key
            && !pdb_entries.contains_key(&pdb_key)
        {
            break;
        }
        last_pdb_key = Some(pdb_key);
        let segs = soa.chain_ref_segments(c_idx);
        let (chain_canon_span, covers_primary_without_ref) =
            if let (Some(acc_b), false) = (scope.target_acc_bytes, segs.is_empty()) {
                let Some(sp) = target_acc_canonical_span_for_segments(segs, acc_b) else {
                    continue;
                };
                if let Some(p_sp) = scope.primary_canon_span
                    && !spans_overlap_1based(sp, p_sp)
                {
                    continue;
                }
                (Some(sp), true)
            } else {
                let span_len = chains.get(c_idx).map_or(0, |e| usize::from(e.span_len));
                (
                    None,
                    scope.primary_atoms_len == 0
                        || span_len.saturating_mul(2) >= scope.primary_atoms_len,
                )
            };

        let res_h = soa.resolution_hundredths_at(c_idx);
        let is_high_res =
            covers_primary_without_ref && res_h > 0 && res_h <= SIBLING_HIGH_RES_MAX_HUNDREDTHS;
        let rep_key = (if res_h > 0 { res_h } else { u16::MAX }, cid.get());
        let pdb_entry = pdb_entries.entry(pdb_key).or_default();
        if is_high_res {
            pdb_entry.record_high_res_span(chain_canon_span);
        }
        scan_sibling_chain_ligands(
            &soa,
            &SiblingChainScanItem {
                c_idx,
                segs,
                rep_key,
            },
            scope,
            pdb_entry,
            &mut family_aggs,
        );
    }

    if pdb_entries.len() < min_pdb_entries {
        return None;
    }
    Some(SameAccessionCofactorCensus {
        pdb_entries,
        family_aggs,
    })
}

fn collect_same_accession_cofactor_census(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target_acc_str: &str,
    scope: &SiblingCensusScope<'_>,
    policy: SiblingConsensusPolicy,
) -> Option<SameAccessionCofactorCensus> {
    collect_same_accession_cofactor_census_generic(p3d, target_acc_str, scope, policy)
}

/// Reprojects sibling metal donor contacts into `primary_3d.atoms0` via both construct-mapped
/// donors (`primary_proj`) and direct template-to-template `FrameProjection(rep_p3d -> primary_3d)`
/// so even a deleted metal-coordinating donor on an AFDB + holo-propagated template (e.g.,
/// `P18146 ΔC350`) is preserved in primary template coordinates for Stage-4 parent-frame
/// `METAL_LIGAND` lock reconciliation (`INV-W11-DISCORDANT-3D-STABILIZING-8`).
fn reproject_sibling_metal_donors_to_primary(
    cand_metal_construct_positions: &[usize],
    rep_p3d: &PrecomputedCluster3d,
    rep_contacts: VettedPrimaryMetalAtomContacts<'_>,
    is_porphyrin: bool,
    primary_proj: &AtomConstructProjection,
    primary_3d: &PrecomputedCluster3d,
    out: &mut ValidatedHoloCofactorResult,
) {
    let rep_atoms_slice = if is_porphyrin {
        rep_contacts.porphyrin_direct_metal_slice()
    } else {
        rep_contacts.non_porphyrin_slice()
    };
    let mut reprojected_primary_atoms: Vec<u16> = Vec::new();
    for &q_idx in cand_metal_construct_positions {
        if let Some(prim_a) = primary_proj.construct_to_atom_usize(q_idx)
            && let Ok(prim_u16) = u16::try_from(prim_a)
        {
            reprojected_primary_atoms.push(prim_u16);
        }
    }
    let rep_res = rep_p3d.active_3d_residues();
    let prim_res = primary_3d.active_3d_residues();
    if !rep_atoms_slice.is_empty() && !rep_res.is_empty() && !prim_res.is_empty() {
        let tpl_proj = FrameProjection::<ModelAtom, ModelAtom>::build(rep_res, prim_res);
        for &rep_atom_u16 in rep_atoms_slice {
            let rep_idx = usize::from(rep_atom_u16);
            if let Some(rep_p0) = Pos0::<ModelAtom>::try_from_usize(rep_idx)
                && let Some(prim_p0) = tpl_proj.project_0based(rep_p0)
                && prim_p0.as_usize() < primary_3d.atoms0.len()
                && rep_res.get(rep_idx) == prim_res.get(prim_p0.as_usize())
                && let Ok(prim_u16) = u16::try_from(prim_p0.as_usize())
            {
                reprojected_primary_atoms.push(prim_u16);
            }
        }
    }
    if !reprojected_primary_atoms.is_empty() {
        if is_porphyrin {
            out.vetted_primary_metal_atom_contacts
                .extend_merge_partitioned(&[], &reprojected_primary_atoms);
        } else {
            out.vetted_primary_metal_atom_contacts
                .extend_merge_partitioned(&reprojected_primary_atoms, &[]);
        }
    }
}

fn merge_verified_sibling_cofactor_into_primary(
    cand: &SiblingConsensusCandidate,
    rep_p3d: &PrecomputedCluster3d,
    rep_holo: &ValidatedHoloCofactorResult,
    spec: &SiblingProstheticAugmentSpec<'_>,
    metal_occupancy: &mut OccupiedMetalConstructState,
    out: &mut ValidatedHoloCofactorResult,
) {
    let construct_residues = spec.construct_residues;
    let primary_proj = spec.primary_proj;
    let primary_3d = spec.primary_3d;
    let Some(&rep_span_entry) = rep_holo
        .verified_cofactor_spans
        .iter()
        .find(|e| e.code == cand.code && e.tier.is_vetted_holo())
    else {
        return;
    };
    let is_metal = pvault_3d::MetalClass::from_code(cand.code).is_some();
    let is_cys_metal = is_cys_shielding_metal_or_cluster(cand.code);
    let mut cand_metal_construct_positions: Vec<usize> = Vec::new();
    if is_cys_metal {
        let rproj = AtomConstructProjection::<Construct>::build(rep_p3d, construct_residues);
        for rep_atom_u16 in rep_holo
            .vetted_primary_metal_atom_contacts
            .as_ref()
            .iter_all()
        {
            if let Some(q_idx) = rproj.atom_to_construct_usize(usize::from(rep_atom_u16))
                && q_idx < metal_occupancy.occupied.len()
            {
                cand_metal_construct_positions.push(q_idx);
            }
        }
    } else if is_metal {
        for &q_u16 in rep_holo
            .vetted_primary_alkaline_metal_construct_contacts
            .as_ref()
            .as_slice()
        {
            let q_idx = usize::from(q_u16);
            if q_idx < metal_occupancy.occupied.len() {
                cand_metal_construct_positions.push(q_idx);
            }
        }
    }
    if !cand_metal_construct_positions.is_empty() {
        cand_metal_construct_positions.sort_unstable();
        cand_metal_construct_positions.dedup();
    }
    // Atomic construct-space same-site isomorphous metal substitution guard strictly BEFORE
    // mutating `out`: requires >= 2 distinct unoccupied coordinating construct residues when a
    // coordinating metal is already verified (preserves disordered apo-loop donors & bridged
    // heterobimetallic centers like Cu/Zn SOD1 while rejecting same-site Co/Cd/Mn soaks).
    if is_metal && !metal_occupancy.has_disjoint_donors(&cand_metal_construct_positions) {
        return;
    }

    if !out.verified_cofactors.contains(&cand.code) {
        out.verified_cofactors.push(cand.code);
    }
    upsert_observed_holo_ligand(
        &mut out.verified_cofactor_spans,
        ObservedHoloLigand {
            code: cand.code,
            tier: rep_span_entry.tier,
            in_primary_template: false,
            binding_span: rep_span_entry.binding_span,
            pdb_holo_occupancy: Some(cand.occupancy),
            chemistry: rep_span_entry.chemistry,
        },
    );
    let pocket_dst = out.cofactor_pocket_mask.as_bool_mut_slice();
    for (dst, &src) in pocket_dst
        .iter_mut()
        .zip(rep_holo.cofactor_pocket_mask.as_bool_slice())
    {
        *dst |= src;
    }
    out.vetted_construct_contacts
        .merge_from(&rep_holo.vetted_construct_contacts);
    if !rep_holo.direct_fes_cys_construct_indices.is_empty() {
        out.direct_fes_cys_construct_indices
            .extend_from_slice(&rep_holo.direct_fes_cys_construct_indices);
        out.direct_fes_cys_construct_indices.sort_unstable();
        out.direct_fes_cys_construct_indices.dedup();
    }
    if is_cys_metal {
        if !out.direct_primary_verified_cofactors.contains(&cand.code) {
            out.direct_primary_verified_cofactors.push(cand.code);
        }
        metal_occupancy.mark_admitted(&cand_metal_construct_positions);
        reproject_sibling_metal_donors_to_primary(
            &cand_metal_construct_positions,
            rep_p3d,
            rep_holo.vetted_primary_metal_atom_contacts.as_ref(),
            cand.code.is_porphyrin_heme(),
            primary_proj,
            primary_3d,
            out,
        );
    } else if is_metal {
        metal_occupancy.mark_admitted(&cand_metal_construct_positions);
    }
}

struct SiblingProstheticAugmentSpec<'a> {
    p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    primary_3d: &'a PrecomputedCluster3d,
    primary_proj: &'a AtomConstructProjection,
    census: &'a SameAccessionCofactorCensus,
    policy: SiblingConsensusPolicy,
    construct_residues: &'a [Residue],
    redox_ctx: SecretoryRedoxContext,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn augment_with_same_accession_sibling_prosthetic_cofactors(
        self,
        spec: &SiblingProstheticAugmentSpec<'_>,
        out: &mut ValidatedHoloCofactorResult,
    ) {
        let already_verified = VerifiedFamilyMask::from_verified_codes(&out.verified_cofactors);
        let consensus = spec
            .census
            .finalize_sibling_candidates(&already_verified, spec.policy);
        if consensus.is_empty() {
            return;
        }
        let mut metal_occupancy = OccupiedMetalConstructState::from_primary(
            spec.primary_proj,
            out,
            spec.construct_residues.len(),
        );
        for cand in consensus {
            let Some(rep_p3d) = self.load_p3d_chain_as_precomputed(cand.rep_cid) else {
                continue;
            };
            let biotin_ok =
                cand.code.as_str() == "BTN" && self.has_biotin_pdom_corroboration(&rep_p3d);
            let rep_holo =
                validate_direct_template_cofactors_scoped(&DirectTemplateValidationSpec {
                    holo_ctx: &rep_p3d,
                    p3d_opt: Some(spec.p3d_reader),
                    construct_residues: spec.construct_residues,
                    proj_override: None,
                    redox_ctx: spec.redox_ctx,
                    biotin_pdom_corroborated: biotin_ok,
                    target_code: Some(cand.code),
                    census: None,
                });
            merge_verified_sibling_cofactor_into_primary(
                &cand,
                &rep_p3d,
                &rep_holo,
                spec,
                &mut metal_occupancy,
                out,
            );
        }
    }

    fn has_biotin_pdom_corroboration(self, p3d_ctx: &PrecomputedCluster3d) -> bool {
        let probes = [
            p3d_ctx.resolved_3d.secondary_accession.as_deref(),
            p3d_ctx.resolved_3d.primary_accession.as_deref(),
        ];
        for dom_reader in self.domain_vaults() {
            for raw in probes.into_iter().flatten() {
                let stem = raw.split(['.', '/', '_']).next().unwrap_or(raw).trim();
                if stem.is_empty() {
                    continue;
                }
                let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
                    dom_reader,
                    stem,
                    &[],
                    None,
                    pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
                ) else {
                    continue;
                };
                for locus in loci {
                    let label = super::frames::resolve_pdom_family_label(
                        dom_reader,
                        locus.family_id,
                        locus.seq_id,
                    );
                    if label.as_deref().is_some_and(is_biotin_pdom_family_label) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Standalone accession-scoped holo-PDB prosthetic/folding-essential cofactor resolver
    /// decoupled from whether `primary_3d` is experimental or AFDB (`Cytochrome b5 P00167` `2I96_A`).
    pub(crate) fn resolve_accession_holo_cofactors(
        self,
        p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
        primary_3d: &PrecomputedCluster3d,
        primary_proj: &AtomConstructProjection,
        construct_residues: &[Residue],
        redox_ctx: SecretoryRedoxContext,
        out: &mut ValidatedHoloCofactorResult,
    ) {
        let policy = SiblingConsensusPolicy::from_primary_template(primary_3d, Some(p3d_reader));
        let Some(target) = resolve_sibling_target_accession_and_span(primary_3d, primary_proj)
        else {
            return;
        };
        let scope = SiblingCensusScope {
            target_acc_bytes: target.acc_bytes.as_ref(),
            primary_canon_span: target.canonical_span,
            primary_atoms_len: primary_3d.atoms0.len(),
        };
        if let Some(census) =
            collect_same_accession_cofactor_census(p3d_reader, &target.accession, &scope, policy)
        {
            self.augment_with_same_accession_sibling_prosthetic_cofactors(
                &SiblingProstheticAugmentSpec {
                    p3d_reader,
                    primary_3d,
                    primary_proj,
                    census: &census,
                    policy,
                    construct_residues,
                    redox_ctx,
                },
                out,
            );
            out.exp_pdb_cofactor_census =
                census.summarize_for_pfam_refutation(target.canonical_span);
            if out.verified_cofactors.is_empty()
                && census.has_high_res_unoccupied_apo_sibling(target.canonical_span)
            {
                out.sibling_apo_corroboration = SiblingApoCorroboration::VerifiedHighResApoSibling;
            }
        }
    }

    /// Unified 3-stage holo cofactor validation SSOT (`INV-CORE-METAL-INHIBITOR-ISO-4`, `INV-3`,
    /// Requirement 4): computes ONE zero-copy `soa_3d()` chemical-family census per chain audit
    /// and validates both primary-template ligands (Stage 1 organics before co-assistance, Stage 2
    /// metals/Fe-S/hemes with per-site Fe-S `SG` peeling) and Stage-3 prosthetic sibling recovery.
    pub(crate) fn resolve_validated_chain_holo_cofactors(
        self,
        construct_residues: &[Residue],
        primary_3d: Option<&PrecomputedCluster3d>,
        redox_ctx: SecretoryRedoxContext,
    ) -> ValidatedHoloCofactorResult {
        if is_low_complexity_sequence(construct_residues) {
            return ValidatedHoloCofactorResult::empty(construct_residues.len());
        }
        let Some(p3d_ctx) = primary_3d else {
            return ValidatedHoloCofactorResult::empty(construct_residues.len());
        };
        if is_unmodeled_or_low_complexity_p3d_template(p3d_ctx) {
            return ValidatedHoloCofactorResult::empty(construct_residues.len());
        }
        let p3d_opt = self.structure_vault().map(std::sync::Arc::as_ref);
        let primary_proj = AtomConstructProjection::<Construct>::build(p3d_ctx, construct_residues);
        if p3d_ctx.resolved_3d.bound_cofactors.is_empty() {
            let mut out = ValidatedHoloCofactorResult::empty(construct_residues.len());
            if let Some(p3d_reader) = p3d_opt {
                self.resolve_accession_holo_cofactors(
                    p3d_reader,
                    p3d_ctx,
                    &primary_proj,
                    construct_residues,
                    redox_ctx,
                    &mut out,
                );
            }
            return out;
        }
        let policy = SiblingConsensusPolicy::from_primary_template(p3d_ctx, p3d_opt);
        let target_opt = resolve_sibling_target_accession_and_span(p3d_ctx, &primary_proj);
        let census = p3d_opt.and_then(|p3d_reader| {
            let target = target_opt.as_ref()?;
            let scope = SiblingCensusScope {
                target_acc_bytes: target.acc_bytes.as_ref(),
                primary_canon_span: target.canonical_span,
                primary_atoms_len: p3d_ctx.atoms0.len(),
            };
            collect_same_accession_cofactor_census(p3d_reader, &target.accession, &scope, policy)
        });
        let biotin_ok = p3d_ctx
            .resolved_3d
            .bound_cofactors
            .iter()
            .any(|c| c.as_str() == "BTN")
            && self.has_biotin_pdom_corroboration(p3d_ctx);
        let mut out = validate_direct_template_cofactors_scoped(&DirectTemplateValidationSpec {
            holo_ctx: p3d_ctx,
            p3d_opt,
            construct_residues,
            proj_override: Some(&primary_proj),
            redox_ctx,
            biotin_pdom_corroborated: biotin_ok,
            target_code: None,
            census: census.as_ref(),
        });
        if let (Some(p3d_reader), Some(c)) = (p3d_opt, census.as_ref()) {
            self.augment_with_same_accession_sibling_prosthetic_cofactors(
                &SiblingProstheticAugmentSpec {
                    p3d_reader,
                    primary_3d: p3d_ctx,
                    primary_proj: &primary_proj,
                    census: c,
                    policy,
                    construct_residues,
                    redox_ctx,
                },
                &mut out,
            );
            let primary_canon_span = target_opt.as_ref().and_then(|t| t.canonical_span);
            out.exp_pdb_cofactor_census = c.summarize_for_pfam_refutation(primary_canon_span);
            if out.verified_cofactors.is_empty()
                && c.has_high_res_unoccupied_apo_sibling(primary_canon_span)
            {
                out.sibling_apo_corroboration = SiblingApoCorroboration::VerifiedHighResApoSibling;
            }
        }
        out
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

#[inline]
fn same_cofactor_code_label(a: &str, b: &str) -> bool {
    match (
        CofactorCode::from_ascii_trimmed(a),
        CofactorCode::from_ascii_trimmed(b),
    ) {
        (Some(ca), Some(cb)) => ca == cb,
        _ => a.trim().eq_ignore_ascii_case(b.trim()),
    }
}

#[inline]
const fn biological_rank_key(ann: &crate::dto::CofactorAnnotationDto) -> (u8, u8) {
    (ann.tier.dominance_rank(), ann.provenance as u8)
}

#[inline]
fn spans_overlap_for_equal_tier(a: Option<ConstructSpan1>, b: Option<ConstructSpan1>) -> bool {
    match (a, b) {
        (Some(sa), Some(sb)) => {
            sa.start_1based() <= sb.end_1based() && sb.start_1based() <= sa.end_1based()
        }
        _ => true,
    }
}

/// Equal-tier commutative, associative, idempotent merge (`INV-C5`).
fn merge_equal_tier_cofactor_into(
    dst: &mut crate::dto::CofactorAnnotationDto,
    src: &crate::dto::CofactorAnnotationDto,
) {
    extend_unique_sorted_chain_ids(&mut dst.chain_ids, &src.chain_ids);
    dst.in_primary_template |= src.in_primary_template;
    dst.pdb_holo_occupancy =
        merge_pdb_holo_occupancy(dst.pdb_holo_occupancy, src.pdb_holo_occupancy);
    dst.chemistry = join_ligand_chemistry(dst.chemistry, src.chemistry);
    dst.binding_span = ConstructSpan1::union_opt(dst.binding_span, src.binding_span);
    dst.fe_s_ligation_support = dst
        .fe_s_ligation_support
        .merge_stronger(src.fe_s_ligation_support);
    dst.sync_wire_facts();
}

/// Strictly dominant merge (`INV-C5`): dominant entry retains its own `(chemistry,
/// in_primary_template, pdb_holo_occupancy, binding_span)` unconditionally, absorbing ONLY
/// `chain_ids` and (between biological tiers) `fe_s_ligation_support`.
fn absorb_subordinate_into_dominant(
    dominant: &mut crate::dto::CofactorAnnotationDto,
    subordinate: &crate::dto::CofactorAnnotationDto,
) {
    extend_unique_sorted_chain_ids(&mut dominant.chain_ids, &subordinate.chain_ids);
    if dominant.tier.is_biological_cofactor() && subordinate.tier.is_biological_cofactor() {
        dominant.fe_s_ligation_support = dominant
            .fe_s_ligation_support
            .merge_stronger(subordinate.fe_s_ligation_support);
    }
}

fn upsert_non_biological_cofactor(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    ann: crate::dto::CofactorAnnotationDto,
) {
    if ann.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal {
        let mut dominated = false;
        for e in cofactors.iter_mut() {
            if e.tier.is_vetted_holo() && same_cofactor_code_label(&e.label, &ann.label) {
                absorb_subordinate_into_dominant(e, &ann);
                dominated = true;
            }
        }
        if dominated {
            return;
        }
    }
    if let Some(ex) = cofactors.iter_mut().find(|e| {
        e.tier == ann.tier
            && e.label == ann.label
            && e.cofactor_class == ann.cofactor_class
            && spans_overlap_for_equal_tier(e.binding_span, ann.binding_span)
    }) {
        merge_equal_tier_cofactor_into(ex, &ann);
    } else {
        cofactors.push(ann);
    }
}

/// Strictly commutative, associative, idempotent tier-isolated canonical cofactor upsert (`INV-C5`).
pub(crate) fn upsert_cofactor_annotation_canonical(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    mut ann: crate::dto::CofactorAnnotationDto,
) {
    ann.chain_ids.retain(|&id| id > 0);
    ann.chain_ids.sort_unstable();
    ann.chain_ids.dedup();
    ann.sync_wire_facts();

    if !ann.tier.is_biological_cofactor() {
        upsert_non_biological_cofactor(cofactors, ann);
        return;
    }

    if ann.tier.is_vetted_holo() {
        for e in cofactors.iter() {
            if e.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
                && same_cofactor_code_label(&e.label, &ann.label)
            {
                absorb_subordinate_into_dominant(&mut ann, e);
            }
        }
        cofactors.retain(|e| {
            !(e.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
                && same_cofactor_code_label(&e.label, &ann.label))
        });
    }

    let ann_rank = biological_rank_key(&ann);
    let group_opt = canonical_cofactor_chemical_group(&ann.label, ann.cofactor_class);

    // 1. Check if any existing biological entry strictly dominates `ann` (same label or same group).
    let mut had_strictly_higher = false;
    for e in cofactors.iter_mut() {
        if !e.tier.is_biological_cofactor() {
            continue;
        }
        let matches = (e.label == ann.label && e.cofactor_class == ann.cofactor_class)
            || group_opt.is_some_and(|g| {
                canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(g)
            });
        if matches && biological_rank_key(e) > ann_rank {
            absorb_subordinate_into_dominant(e, &ann);
            had_strictly_higher = true;
        }
    }
    if had_strictly_higher {
        return;
    }

    // 2. Absorb any existing strictly subordinate biological entries (same label or same group).
    for e in cofactors.iter() {
        if !e.tier.is_biological_cofactor() {
            continue;
        }
        let matches = (e.label == ann.label && e.cofactor_class == ann.cofactor_class)
            || group_opt.is_some_and(|g| {
                canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(g)
            });
        if matches && biological_rank_key(e) < ann_rank {
            absorb_subordinate_into_dominant(&mut ann, e);
        }
    }
    cofactors.retain(|e| {
        if !e.tier.is_biological_cofactor() {
            return true;
        }
        let matches = (e.label == ann.label && e.cofactor_class == ann.cofactor_class)
            || group_opt.is_some_and(|g| {
                canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(g)
            });
        !(matches && biological_rank_key(e) < ann_rank)
    });

    // 3. Equal-rank merge on exact same (label, class) with overlapping span.
    if let Some(ex) = cofactors.iter_mut().find(|e| {
        e.tier == ann.tier
            && e.provenance == ann.provenance
            && e.label == ann.label
            && e.cofactor_class == ann.cofactor_class
            && spans_overlap_for_equal_tier(e.binding_span, ann.binding_span)
    }) {
        merge_equal_tier_cofactor_into(ex, &ann);
        return;
    }

    // 4. Equal-rank non-PdbHolo group deduplication (canonical shortest-label tiebreak).
    if ann.provenance != crate::dto::CofactorProvenance::PdbHolo
        && let Some(group) = group_opt
        && let Some(ex) = cofactors.iter_mut().find(|e| {
            e.tier == ann.tier
                && e.provenance == ann.provenance
                && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        })
    {
        if (ann.label.len(), ann.label.as_str()) < (ex.label.len(), ex.label.as_str()) {
            merge_equal_tier_cofactor_into(&mut ann, ex);
            *ex = ann;
        } else {
            merge_equal_tier_cofactor_into(ex, &ann);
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
    let class = code.classify_cofactor()?;
    let tier = CofactorEvidenceTier::default_for(
        code.as_str(),
        class,
        crate::dto::CofactorProvenance::PdbHolo,
    );
    annotation_from_observed_holo_ligand(ObservedHoloLigand {
        code,
        tier,
        in_primary_template: true,
        binding_span: None,
        pdb_holo_occupancy: None,
        chemistry: RawLigandChemistryDesc::UNKNOWN,
    })
}

#[inline]
#[must_use]
pub(super) fn annotation_from_observed_holo_ligand(
    entry: ObservedHoloLigand,
) -> Option<crate::dto::CofactorAnnotationDto> {
    let cofactor_class = entry.code.classify_cofactor()?;
    let provenance = crate::dto::CofactorProvenance::PdbHolo;
    let mut dto = crate::dto::CofactorAnnotationDto {
        label: entry.code.as_str().to_owned(),
        cofactor_class,
        tier: entry.tier,
        provenance,
        verified_3d: provenance.is_verified_3d(),
        in_primary_template: entry.in_primary_template,
        pdb_occupancy: None,
        donor_count: None,
        cys_donors: None,
        min_dist_a: None,
        binding_span: entry.binding_span,
        chain_ids: Vec::new(),
        pdb_holo_occupancy: entry.pdb_holo_occupancy,
        chemistry: entry.chemistry,
        fe_s_ligation_support: crate::dto::FeSLigationSupport::VerifiedOrMotifSupported,
    };
    dto.sync_wire_facts();
    Some(dto)
}

#[inline]
#[must_use]
pub(super) fn annotation_from_cofactor_hint(
    hint: &str,
    provenance: crate::dto::CofactorProvenance,
) -> crate::dto::CofactorAnnotationDto {
    let cofactor_class = pvault_core::types::classify_cofactor_hint(hint);
    let tier = CofactorEvidenceTier::default_for(hint, cofactor_class, provenance);
    crate::dto::CofactorAnnotationDto {
        label: hint.to_owned(),
        cofactor_class,
        tier,
        provenance,
        verified_3d: provenance.is_verified_3d(),
        in_primary_template: false,
        pdb_occupancy: None,
        donor_count: None,
        cys_donors: None,
        min_dist_a: None,
        binding_span: None,
        chain_ids: Vec::new(),
        pdb_holo_occupancy: None,
        chemistry: RawLigandChemistryDesc::UNKNOWN,
        fe_s_ligation_support: crate::dto::FeSLigationSupport::VerifiedOrMotifSupported,
    }
}

/// Returns `true` when a cofactor label denotes an O2-labile Fe-S cluster that triggers
/// `FE_S_CLUSTER_O2_LABILE_WARN` (`INV-SEAM-7`, `INV-W2A-FES-3CYS-4` single source of truth).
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
/// `SHuffle`/`Origami` recommendations (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-C4`).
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
            cf.tier.is_biological_cofactor()
                && cf.cofactor_class == CofactorClass::ProstheticMetalOrRedox
                && cf
                    .label
                    .split('/')
                    .any(|tok| token_is_soft_thiolate_metal(tok, cf.cofactor_class))
        })
}

/// Returns `true` iff `cofactors` contains a biological flavin prosthetic cofactor (`FAD`, `FMN`,
/// or `"flavin"`) via canonical chemical-group matching (`RW-7`, `INV-C4`).
#[inline]
#[must_use]
pub(crate) fn has_flavin_prosthetic_cofactor(
    cofactors: &[crate::dto::CofactorAnnotationDto],
) -> bool {
    cofactors.iter().any(|cf| {
        cf.tier.is_biological_cofactor()
            && canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
                == Some(CanonicalCofactorGroup::Flavin)
    })
}

/// Returns `true` iff `cofactors` contains a biological pyridine nucleotide cofactor (`NAD`,
/// `NAP`, `NAI`, `NDP`, or `"NAD(P)"`) via canonical chemical-group matching (`RW-7`, `INV-C4`).
#[inline]
#[must_use]
pub(crate) fn has_nad_cofactor(cofactors: &[crate::dto::CofactorAnnotationDto]) -> bool {
    cofactors.iter().any(|cf| {
        cf.tier.is_biological_cofactor()
            && canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
                == Some(CanonicalCofactorGroup::Nad)
    })
}

#[cfg(test)]
#[path = "holo_propagate_tests.rs"]
mod tier1_molybdopterin_tests;
