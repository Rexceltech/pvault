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
use crate::projection::AtomConstructProjection;
use pvault_3d::math::dist_sq;
use pvault_core::biophysics::{ApoDonorShellGeometryGrade, CofactorBayesianPosterior};
pub(crate) use pvault_core::types::CanonicalCofactorGroup;
use pvault_core::types::{
    CofactorClass, CofactorCode, Construct, ConstructSpan1, FrameMask, LIGAND_MIN_DIST_UNKNOWN,
    LigandContactEntry, P3dChainId, RawLigandChemistryDesc, RawRefSeqSegment, Residue,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{CrossTableJoinKey, LocalP3dMmapStorage, StructureVaultReader};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::marker::PhantomData;

const MAX_SIBLING_PDB_ENTRIES: usize = 512;
const MAX_SIBLING_RAW_CHAINS: usize = 8_192;
const MAX_CONSENSUS_COFACTORS_TO_UNPACK: usize = 4;
const SIBLING_HIGH_RES_MAX_HUNDREDTHS: u16 = 300;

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

/// Zero-sized coordinate-space marker for vetted coordinating-metal contacts in primary `.p3d` atom space.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrimaryMetalAtomContactSpace;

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
pub(crate) type VettedPrimaryMetalAtomContacts<'a> =
    SortedU16Contacts<'a, PrimaryMetalAtomContactSpace>;
pub(crate) type VettedPrimaryMetalAtomContactsBuf =
    SortedU16ContactsBuf<PrimaryMetalAtomContactSpace>;

#[derive(Clone, Debug, Default)]
pub(crate) struct ValidatedHoloCofactorResult {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    pub(crate) verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) cofactor_pocket_mask: FrameMask<Construct>,
    /// Construct-frame Cys indices directly verified by a primary-template 3-Cys `[4Fe-4S]`
    /// `PV3DCOF2` site (`RW-3`, spanning `> 10.50 Å` Cβ-Cβ).
    pub(crate) direct_fes_cys_construct_indices: Vec<usize>,
    pub(crate) vetted_construct_contacts: VettedCofactorContactsBuf,
    /// Primary-template atom indices strictly from accepted coordinating metals, hemes, and Fe-S
    /// clusters (`code.is_coordinating_metal_or_cluster()`), strictly excluding
    /// `SmallMoleculeLigandOrInhibitor` (e.g., `2FOU` `B22`) and non-metal organics
    /// (`INV-CORE-METAL-INHIBITOR-ISO-4`).
    pub(crate) vetted_primary_metal_atom_contacts: VettedPrimaryMetalAtomContactsBuf,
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
enum MetalValenceDecision {
    VerifiedHeavyAtom = 1,
    VerifiedFeS3Cys = 2,
    CoAssistedHeavyAtom = 3,
    SyntheticFallbackDefer = 4,
    RejectedCrystalSalt = 5,
}
const _: () = assert!(core::mem::size_of::<Option<MetalValenceDecision>>() == 1);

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

fn try_resolve_p3d_cof2_sites<'a, S: VaultStorage>(
    p3d: &'a StructureVaultReader<S>,
    holo_ctx: &'a PrecomputedCluster3d,
    bio_cofactors: &[CofactorCode],
    target_acc: Option<&[u8; 16]>,
) -> Option<Vec<ResolvedLigandSite<'a>>> {
    let chain_id = holo_ctx.chain_id();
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
    p3d_reader: &StructureVaultReader<S>,
    p3d_ctx: &PrecomputedCluster3d,
) -> Option<(Vec<CofactorCode>, Vec<u16>)> {
    let sites = try_resolve_p3d_cof2_sites(
        p3d_reader,
        p3d_ctx,
        &p3d_ctx.resolved_3d.bound_cofactors,
        None,
    )?;
    let mut accepted_codes = Vec::new();
    let mut contacts = Vec::new();
    for site in sites {
        let is_thiolate_imidazole_or_heme = site.code.is_porphyrin_heme()
            || (site.code.is_non_porphyrin_metal_or_cluster()
                && !matches!(site.code.as_str(), "CA" | "MG"));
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
        contacts.extend_from_slice(site.atoms.as_ref());
    }
    contacts.sort_unstable();
    contacts.dedup();
    Some((accepted_codes, contacts))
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
    redox_ctx: SecretoryRedoxContext,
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
    is_direct_fes_3cys: bool,
    exact_matches: usize,
    mapped_count: usize,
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

/// Evaluates organic non-heme ligands and returns indices of non-inhibitor organic cofactors
/// eligible to co-assist catalytic cations (`INV-CORE-METAL-INHIBITOR-ISO-4`: strictly excludes
/// `CofactorClass::SmallMoleculeLigandOrInhibitor` such as `2FOU` `B22` from co-assisting
/// crystal-soaked cations like `CU`).
fn evaluate_organic_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) -> Vec<usize> {
    let mut validated_coassist_organic_indices = Vec::new();
    for (idx, site) in sites.iter().enumerate() {
        if !is_organic_non_heme_cofactor(site.code) {
            continue;
        }
        if site.atoms.is_empty() {
            if site.originally_empty_contacts && env.proj.is_identity {
                accepted.push(AcceptedSite {
                    site_idx: idx,
                    code: site.code,
                    binding_span: None,
                    grade: ApoDonorShellGeometryGrade::Unavailable,
                    is_direct_fes_3cys: false,
                    exact_matches: 0,
                    mapped_count: 0,
                });
            }
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false);
        let gtp_ok = site.code.as_str() != "GTP" || st.has_pocket_gtpase_motif;
        let gsh_ok = site.code.as_str() != "GSH"
            || env.redox_ctx != SecretoryRedoxContext::OxidizingSecretory
            || !st.has_unpaired_template_cys;
        if st.passes_organic() && gtp_ok && gsh_ok {
            if site.code.classify_cofactor() != Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
            {
                validated_coassist_organic_indices.push(idx);
            }
            accepted.push(AcceptedSite {
                site_idx: idx,
                code: site.code,
                binding_span: st.binding_span,
                grade: ApoDonorShellGeometryGrade::Unavailable,
                is_direct_fes_3cys: false,
                exact_matches: st.exact_query_matches,
                mapped_count: st.mapped_count,
            });
        }
    }
    validated_coassist_organic_indices
}

fn evaluate_metal_and_heme_sites(
    sites: &[ResolvedLigandSite<'_>],
    validated_coassist_organic_indices: &[usize],
    env: &SiteEvalEnv<'_>,
    accepted: &mut Vec<AcceptedSite>,
) {
    for (idx, site) in sites.iter().enumerate() {
        if site.atoms.is_empty() {
            continue;
        }
        if let Some(mc) = pvault_3d::MetalClass::from_code(site.code) {
            let co_assisted = validated_coassist_organic_indices.iter().any(|&o_idx| {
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
            if val_dec == MetalValenceDecision::VerifiedFeS3Cys {
                let req_cys = usize::from(site.chemistry.cys_donors)
                    .min(st.template_non_disulfide_cys)
                    .max(3);
                if st.template_non_disulfide_cys >= 3
                    && st.query_conserved_non_disulfide_cys >= req_cys
                {
                    accepted.push(AcceptedSite {
                        site_idx: idx,
                        code: site.code,
                        binding_span: st.binding_span,
                        grade: ApoDonorShellGeometryGrade::CanonicalVetted,
                        is_direct_fes_3cys: true,
                        exact_matches: st.exact_query_matches,
                        mapped_count: st.mapped_count,
                    });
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
                accepted.push(AcceptedSite {
                    site_idx: idx,
                    code: site.code,
                    binding_span: st.binding_span,
                    grade: grade_from_verdict(verdict),
                    is_direct_fes_3cys: false,
                    exact_matches: st.exact_query_matches,
                    mapped_count: st.mapped_count,
                });
            }
        } else if site.code.is_porphyrin_heme() {
            let st = compute_site_stats(&site.atoms, env, false);
            if st.passes_heme() {
                accepted.push(AcceptedSite {
                    site_idx: idx,
                    code: site.code,
                    binding_span: st.binding_span,
                    grade: ApoDonorShellGeometryGrade::Unavailable,
                    is_direct_fes_3cys: false,
                    exact_matches: st.exact_query_matches,
                    mapped_count: st.mapped_count,
                });
            }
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
        if !is_colocalized_molybdopterin_mo_center(site.code) || site.atoms.is_empty() {
            continue;
        }
        let colocalized_with_pterin = validated_coassist_organic_indices.iter().any(|&o_idx| {
            sites[o_idx].code.canonical_group() == Some(CanonicalCofactorGroup::Molybdopterin)
                && sites_spatially_colocalized(env.atoms0, &site.atoms, &sites[o_idx].atoms)
        });
        if !colocalized_with_pterin {
            continue;
        }
        let st = compute_site_stats(&site.atoms, env, false);
        if st.mapped_count >= 1
            && st.passes_coverage()
            && st.exact_query_matches.saturating_mul(10) >= st.mapped_count.saturating_mul(7)
        {
            accepted.push(AcceptedSite {
                site_idx: idx,
                code: site.code,
                binding_span: st.binding_span,
                grade: ApoDonorShellGeometryGrade::Unavailable,
                is_direct_fes_3cys: false,
                exact_matches: st.exact_query_matches,
                mapped_count: st.mapped_count,
            });
        }
    }
}

fn evaluate_resolved_sites(
    sites: &[ResolvedLigandSite<'_>],
    env: &SiteEvalEnv<'_>,
) -> (Vec<AcceptedSite>, Vec<usize>) {
    let mut accepted = Vec::new();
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
    sites: &[ResolvedLigandSite<'_>],
    accepted: &[AcceptedSite],
    env: &SiteEvalEnv<'_>,
    out: &mut ValidatedHoloCofactorResult,
) {
    if accepted.is_empty() {
        return;
    }
    let mut construct_contacts = Vec::new();
    let mut primary_metal_atom_contacts = Vec::new();
    let mut direct_fes_cys_q: Vec<usize> = Vec::new();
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
        // INV-CORE-METAL-INHIBITOR-ISO-4: only coordinating prosthetic metals, porphyrin hemes,
        // and Fe-S clusters populate `vetted_primary_metal_atom_contacts` — strictly excluding
        // `SmallMoleculeLigandOrInhibitor` (e.g. `2FOU` `B22`) and non-metal organics.
        let is_coordinating_metal = acc.code.is_coordinating_metal_or_cluster();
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
            if is_coordinating_metal {
                primary_metal_atom_contacts.push(pos0);
            }
        }
    }
    for (code, best) in best_by_code {
        upsert_verified_holo_cofactor_span(
            &mut out.verified_cofactor_spans,
            VerifiedHoloCofactor {
                code,
                binding_span: best.binding_span,
                pdb_holo_occupancy: None,
            },
        );
    }
    out.vetted_construct_contacts = VettedCofactorContactsBuf::from_unsorted(construct_contacts);
    out.vetted_primary_metal_atom_contacts =
        VettedPrimaryMetalAtomContactsBuf::from_unsorted(primary_metal_atom_contacts);
    out.direct_primary_verified_cofactors
        .clone_from(&out.verified_cofactors);
    direct_fes_cys_q.sort_unstable();
    direct_fes_cys_q.dedup();
    out.direct_fes_cys_construct_indices = direct_fes_cys_q;
}

/// Validates biological cofactors bound directly on `holo_ctx` against `construct_residues`,
/// keeping `vetted_primary_metal_atom_contacts` strictly isolated to coordinating metals/hemes/Fe-S
/// (`INV-CORE-METAL-INHIBITOR-ISO-4`).
pub(crate) fn validate_direct_template_cofactors(
    holo_ctx: &PrecomputedCluster3d,
    p3d_opt: Option<&StructureVaultReader>,
    construct_residues: &[Residue],
    redox_ctx: SecretoryRedoxContext,
    biotin_pdom_corroborated: bool,
) -> ValidatedHoloCofactorResult {
    validate_direct_template_cofactors_scoped(
        holo_ctx,
        p3d_opt,
        construct_residues,
        redox_ctx,
        biotin_pdom_corroborated,
        None,
    )
}

fn validate_direct_template_cofactors_scoped(
    holo_ctx: &PrecomputedCluster3d,
    p3d_opt: Option<&StructureVaultReader>,
    construct_residues: &[Residue],
    redox_ctx: SecretoryRedoxContext,
    biotin_pdom_corroborated: bool,
    target_code: Option<CofactorCode>,
) -> ValidatedHoloCofactorResult {
    let mut out = ValidatedHoloCofactorResult::empty(construct_residues.len());
    let mut biotin_cache: Option<bool> = None;
    let bio_cofactors: Vec<CofactorCode> = holo_ctx
        .resolved_3d
        .bound_cofactors
        .iter()
        .copied()
        .filter(|c| {
            if let Some(tc) = target_code
                && *c != tc
                && !(is_organic_non_heme_cofactor(*c)
                    && c.classify_cofactor() != Some(CofactorClass::SmallMoleculeLigandOrInhibitor))
            {
                return false;
            }
            if c.as_str() == "BTN"
                && !*biotin_cache.get_or_insert_with(|| {
                    biotin_pdom_corroborated || is_biotin_sequence_corroborated(construct_residues)
                })
            {
                return false;
            }
            c.classify_cofactor().is_some() && !is_excluded_glycan_or_buffer_sugar(*c)
        })
        .collect();
    if bio_cofactors.is_empty() || target_code.is_some_and(|tc| !bio_cofactors.contains(&tc)) {
        return out;
    }
    let atoms0 = &holo_ctx.atoms0;
    let active = holo_ctx.active_3d_residues();
    let template_slice = &active[..atoms0.len().min(active.len())];
    let proj = AtomConstructProjection::<Construct>::build(holo_ctx, construct_residues);
    let sites = resolve_ligand_sites(holo_ctx, p3d_opt, &bio_cofactors, &proj);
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
        proj: &proj,
        redox_ctx,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let (mut accepted, _) = evaluate_resolved_sites(&sites, &env);
    if let Some(tc) = target_code {
        accepted.retain(|a| a.code == tc);
    }
    finalize_accepted_sites(&sites, &accepted, &env, &mut out);
    out
}

#[inline]
fn has_accepted_prosthetic_or_folding_cofactor(res: &ValidatedHoloCofactorResult) -> bool {
    res.verified_cofactors.iter().any(|c| {
        matches!(
            c.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox | CofactorClass::FoldingEssentialLigand)
        )
    })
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

#[derive(Default)]
struct SiblingPdbEntryAcc {
    high_res_spans: Vec<Option<(u16, u16)>>,
    holo_codes: Vec<CofactorCode>,
}

struct SiblingCofactorAgg {
    code: CofactorCode,
    canon_span: Option<(u16, u16)>,
    holo_entries: u16,
    best_rep: (u16, u32),
}

struct SiblingConsensusCandidate {
    code: CofactorCode,
    occupancy: PdbHoloOccupancy,
    rep_cid: P3dChainId,
}

fn upsert_sibling_cofactor_agg(
    aggs: &mut Vec<SiblingCofactorAgg>,
    code: CofactorCode,
    canon_span: Option<(u16, u16)>,
    rep_key: (u16, u32),
    is_new_pdb_for_code: bool,
) {
    if let Some(slot) = aggs.iter_mut().find(|a| a.code == code) {
        slot.canon_span = union_span_opt(slot.canon_span, canon_span);
        if is_new_pdb_for_code {
            slot.holo_entries = slot.holo_entries.saturating_add(1);
        }
        if rep_key < slot.best_rep {
            slot.best_rep = rep_key;
        }
    } else {
        aggs.push(SiblingCofactorAgg {
            code,
            canon_span,
            holo_entries: u16::from(is_new_pdb_for_code),
            best_rep: rep_key,
        });
    }
}

struct SiblingCensusScope<'a> {
    target_acc_bytes: Option<&'a [u8; 16]>,
    primary_canon_span: Option<(u16, u16)>,
}

fn scan_sibling_chain_prosthetic_ligands(
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    c_idx: usize,
    segs: &[RawRefSeqSegment],
    scope: &SiblingCensusScope<'_>,
    rep_key: (u16, u32),
    pdb_entry: &mut SiblingPdbEntryAcc,
    code_aggs: &mut Vec<SiblingCofactorAgg>,
) {
    let has_non_inhibitor_organic = soa.chain_ligand_entries_iter(c_idx).any(|e| {
        is_organic_non_heme_cofactor(e.code)
            && e.code.classify_cofactor() != Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
    });
    let mut cached_gap_runs: Option<&[pvault_core::types::PolymerGapRun]> = None;
    for lig in soa.chain_ligand_entries_iter(c_idx) {
        if is_excluded_glycan_or_buffer_sugar(lig.code)
            || !matches!(
                lig.code.classify_cofactor(),
                Some(CofactorClass::ProstheticMetalOrRedox | CofactorClass::FoldingEssentialLigand)
            )
        {
            continue;
        }
        if pvault_3d::MetalClass::from_code(lig.code).is_some()
            && classify_metal_valence(lig.code, lig.chemistry, has_non_inhibitor_organic)
                == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        let lig_span = if let (Some(acc_b), false) = (scope.target_acc_bytes, segs.is_empty()) {
            let gap_runs = *cached_gap_runs.get_or_insert_with(|| soa.chain_gap_runs(c_idx));
            let Some(l_sp) = project_atoms_to_target_acc_canonical_span(
                segs,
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
        let is_new_pdb_for_code = !pdb_entry.holo_codes.contains(&lig.code);
        if is_new_pdb_for_code {
            pdb_entry.holo_codes.push(lig.code);
        }
        upsert_sibling_cofactor_agg(code_aggs, lig.code, lig_span, rep_key, is_new_pdb_for_code);
    }
}

fn finalize_sibling_consensus_candidates(
    pdb_entries: &BTreeMap<[u8; 4], SiblingPdbEntryAcc>,
    code_aggs: Vec<SiblingCofactorAgg>,
) -> Vec<SiblingConsensusCandidate> {
    let mut passing: Vec<SiblingConsensusCandidate> = Vec::new();
    for agg in code_aggs {
        if agg.holo_entries < 2 {
            continue;
        }
        let mut total_entries = 0u16;
        for entry in pdb_entries.values() {
            let is_holo = entry.holo_codes.contains(&agg.code);
            let covers_high_res =
                entry
                    .high_res_spans
                    .iter()
                    .any(|sp_opt| match (agg.canon_span, *sp_opt) {
                        (Some(l_sp), Some(e_sp)) => spans_overlap_1based(l_sp, e_sp),
                        _ => true,
                    });
            if is_holo || covers_high_res {
                total_entries = total_entries.saturating_add(1);
            }
        }
        if total_entries < 2
            || u32::from(agg.holo_entries).saturating_mul(2) < u32::from(total_entries)
        {
            continue;
        }
        if let Some(rep_cid) = P3dChainId::new(agg.best_rep.1) {
            passing.push(SiblingConsensusCandidate {
                code: agg.code,
                occupancy: PdbHoloOccupancy {
                    holo_entries: agg.holo_entries,
                    total_entries,
                },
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

/// Zero-copy `soa_3d()` same-accession sibling prosthetic cofactor census (`INV-3`):
/// scans up to `512` distinct experimental PDB entries (`<= 8,192` raw chains) with zero
/// coordinate/sequence unpacking, enforcing `target_acc`-scoped `PV3DREF1` span overlap,
/// `classify_metal_valence` (non-inhibitor co-assistance only, `INV-CORE-METAL-INHIBITOR-ISO-4`),
/// ion-blind `> 3.0 Å`/NMR apo denominator exclusion, and deterministic `(res_hundredths, cid)`
/// representative selection.
fn collect_same_accession_sibling_consensus(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target_acc_str: &str,
    scope: &SiblingCensusScope<'_>,
) -> Vec<SiblingConsensusCandidate> {
    let raw_cids = p3d.resolve_join(CrossTableJoinKey::ByAccession(target_acc_str));
    if raw_cids.len() < 2 {
        return Vec::new();
    }
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let meta = p3d.metadata();
    let mut pdb_entries: BTreeMap<[u8; 4], SiblingPdbEntryAcc> = BTreeMap::new();
    let mut code_aggs: Vec<SiblingCofactorAgg> = Vec::new();

    for cid in raw_cids.into_iter().take(MAX_SIBLING_RAW_CHAINS) {
        let c_idx = cid.get() as usize;
        if !soa
            .source(c_idx)
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
        {
            continue;
        }
        let pdb_key = sibling_pdb_entry_key(meta, cid);
        if !pdb_entries.contains_key(&pdb_key) && pdb_entries.len() >= MAX_SIBLING_PDB_ENTRIES {
            continue;
        }
        let segs = soa.chain_ref_segments(c_idx);
        let chain_canon_span =
            if let (Some(acc_b), false) = (scope.target_acc_bytes, segs.is_empty()) {
                let Some(sp) = target_acc_canonical_span_for_segments(segs, acc_b) else {
                    continue;
                };
                if let Some(p_sp) = scope.primary_canon_span
                    && !spans_overlap_1based(sp, p_sp)
                {
                    continue;
                }
                Some(sp)
            } else {
                None
            };

        let res_h = soa.resolution_hundredths_at(c_idx);
        let is_high_res = res_h > 0 && res_h <= SIBLING_HIGH_RES_MAX_HUNDREDTHS;
        let rep_key = (if res_h > 0 { res_h } else { u16::MAX }, cid.get());
        let pdb_entry = pdb_entries.entry(pdb_key).or_default();
        if is_high_res && !pdb_entry.high_res_spans.contains(&chain_canon_span) {
            pdb_entry.high_res_spans.push(chain_canon_span);
        }
        scan_sibling_chain_prosthetic_ligands(
            &soa,
            c_idx,
            segs,
            scope,
            rep_key,
            pdb_entry,
            &mut code_aggs,
        );
    }

    finalize_sibling_consensus_candidates(&pdb_entries, code_aggs)
}

fn merge_verified_sibling_cofactor_into_primary(
    cand: &SiblingConsensusCandidate,
    rep_p3d: &PrecomputedCluster3d,
    rep_holo: &ValidatedHoloCofactorResult,
    construct_residues: &[Residue],
    primary_proj: &AtomConstructProjection,
    out: &mut ValidatedHoloCofactorResult,
) {
    let Some(&rep_span_entry) = rep_holo
        .verified_cofactor_spans
        .iter()
        .find(|e| e.code == cand.code)
    else {
        return;
    };
    if !out.verified_cofactors.contains(&cand.code) {
        out.verified_cofactors.push(cand.code);
    }
    upsert_verified_holo_cofactor_span(
        &mut out.verified_cofactor_spans,
        VerifiedHoloCofactor {
            code: cand.code,
            binding_span: rep_span_entry.binding_span,
            pdb_holo_occupancy: Some(cand.occupancy),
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
    if cand.code.is_coordinating_metal_or_cluster() {
        if !out.direct_primary_verified_cofactors.contains(&cand.code) {
            out.direct_primary_verified_cofactors.push(cand.code);
        }
        // Reproject sibling metal donor contacts strictly through construct space into
        // `primary_3d.atoms0`, eliminating sibling-to-primary atom index aliasing (`INV-3`).
        let rep_proj = AtomConstructProjection::<Construct>::build(rep_p3d, construct_residues);
        let mut reprojected_primary_atoms: Vec<u16> = Vec::new();
        for &rep_atom_u16 in rep_holo
            .vetted_primary_metal_atom_contacts
            .as_ref()
            .as_slice()
        {
            if let Some(q_idx) = rep_proj.atom_to_construct_usize(usize::from(rep_atom_u16))
                && let Some(prim_a) = primary_proj.construct_to_atom_usize(q_idx)
                && let Ok(prim_u16) = u16::try_from(prim_a)
            {
                reprojected_primary_atoms.push(prim_u16);
            }
        }
        if !reprojected_primary_atoms.is_empty() {
            out.vetted_primary_metal_atom_contacts.extend_merge(
                &VettedPrimaryMetalAtomContactsBuf::from_unsorted(reprojected_primary_atoms),
            );
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn augment_with_same_accession_sibling_prosthetic_cofactors(
        self,
        p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
        primary_3d: &PrecomputedCluster3d,
        construct_residues: &[Residue],
        redox_ctx: SecretoryRedoxContext,
        out: &mut ValidatedHoloCofactorResult,
    ) {
        let primary_proj =
            AtomConstructProjection::<Construct>::build(primary_3d, construct_residues);
        let Some(target) = resolve_sibling_target_accession_and_span(primary_3d, &primary_proj)
        else {
            return;
        };
        let scope = SiblingCensusScope {
            target_acc_bytes: target.acc_bytes.as_ref(),
            primary_canon_span: target.canonical_span,
        };
        let consensus =
            collect_same_accession_sibling_consensus(p3d_reader, &target.accession, &scope);
        for cand in consensus {
            let Some(rep_p3d) = self.load_p3d_chain_as_precomputed(cand.rep_cid) else {
                continue;
            };
            let biotin_ok =
                cand.code.as_str() == "BTN" && self.has_biotin_pdom_corroboration(&rep_p3d);
            let rep_holo = validate_direct_template_cofactors_scoped(
                &rep_p3d,
                Some(p3d_reader),
                construct_residues,
                redox_ctx,
                biotin_ok,
                Some(cand.code),
            );
            merge_verified_sibling_cofactor_into_primary(
                &cand,
                &rep_p3d,
                &rep_holo,
                construct_residues,
                &primary_proj,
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

    /// Direct-template prosthetic metal & cofactor reader with bounded same-accession sibling
    /// prosthetic cofactor consensus fallback when `primary_3d` carries no direct prosthetic holo
    /// ligand (`INV-CORE-METAL-INHIBITOR-ISO-4`, `INV-3`).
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
        let mut out = if p3d_ctx.resolved_3d.bound_cofactors.is_empty() {
            ValidatedHoloCofactorResult::empty(construct_residues.len())
        } else {
            let biotin_ok = p3d_ctx
                .resolved_3d
                .bound_cofactors
                .iter()
                .any(|c| c.as_str() == "BTN")
                && self.has_biotin_pdom_corroboration(p3d_ctx);
            validate_direct_template_cofactors(
                p3d_ctx,
                p3d_opt,
                construct_residues,
                redox_ctx,
                biotin_ok,
            )
        };
        if !has_accepted_prosthetic_or_folding_cofactor(&out)
            && let Some(p3d_reader) = p3d_opt
        {
            self.augment_with_same_accession_sibling_prosthetic_cofactors(
                p3d_reader,
                p3d_ctx,
                construct_residues,
                redox_ctx,
                &mut out,
            );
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
#[path = "holo_propagate_tests.rs"]
mod tier1_molybdopterin_tests;
