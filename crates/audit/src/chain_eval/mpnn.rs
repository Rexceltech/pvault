//! Conditioning-Keyed Per-Chain `ProteinMPNN` / `SolubleMPNN` Inference Cache & Audit Helpers
//! (`pvault_audit::chain_eval::mpnn`, `INV-MPNN-WAVE2-BOUNDED-MEM-3`,
//! `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).

use super::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use crate::dto::canonical_f32_bits;
use pvault_3d::hse::{
    SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_conserved_surface_patch_onto_reliability,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{
    BaseIndel3dAtomGeom, build_base_indel_3d_geom, finalize_indel_3d_atom_sites,
};
use pvault_3d::math::dist_sq;
use pvault_3d::mpnn::{
    ComplexTargetSlice, DEFAULT_MULTINOISE_COMPANION_WEIGHT, DEFAULT_MULTINOISE_PRIMARY_WEIGHT,
    MAX_MPNN_RESIDUES, MembraneResidueLabel, MpnnBackboneInput, MpnnEncodedBackbone, MpnnModelKind,
    MpnnScratch, MpnnTiedDdgOutput, PreparedBackboneFeatures, assemble_complex_backbone,
    build_atom_membrane_labels, combine_tied_ddg_outputs, dauparas_virtual_cb,
    encode_backbone_from_prepared, encode_backbone_with_scratch, prepare_backbone_features,
    score_single_mutants_tied_ddg_from_encoded,
    score_single_mutants_tied_ddg_target_only_from_encoded, tied_tree_bits,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::state3di::{CA_BLOCK_LEN, CaBlockAabb};
use pvault_3d::{PerResidue3dQuality, SURFACE_LIABILITY_HSE_UP_MAX};
use pvault_core::epistasis::{
    CompartmentRedoxRegime, ConstructFitnessSummary, EpistasisSiteSafetyContext, FitnessSource,
    HoistedClusterEpistasisTable, Indel3dAtomSite, Indel3dContext, IndelSsClass,
    MIN_MPNN_3D_COVERAGE_FRAC, Mpnn3dOnlyOptions, Mpnn3dSingleConstructResult,
    MpnnComplexConditioningMode, MpnnConditioningProvenance, MpnnEnsembleScale,
    MpnnMembranePriorMode, MpnnScaleInput, MsaFusionContext, MsaMpnnConstructInput,
    MutationalEffectClass, SiteFusionReliability, SiteStructuralConfidence,
    apply_msa_plus_mpnn_to_construct_fitness, build_tm_helix_mask,
    compute_pairwise_indel_consistent_identity, evaluate_mpnn_3d_only_construct_with_options,
    project_seq_mask_to_atoms, project_table_patch_conservation_to_atoms,
};
use pvault_core::types::{
    Construct, ConstructSpan1, FrameProjection, ModelAtom, PolymerGapRun, Residue,
    canonicalize_polymer_gap_runs,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AssemblyPartnerFilter, Pv3dAsm2OligomerContext,
    compute_pv3dasm2_oligomer_interface_mask_with_filter,
    resolve_pv3dasm2_oligomer_context_with_filter,
};
use pvault_query::service::{MappedMpnnWeights, MpnnModelSet};
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::taxonomy::TaxPvtaxView;
use std::borrow::Cow;
use std::sync::Arc;

/// Minimum aligned identity (`90.0%`) required for single-construct `Mpnn3dOnly` scoring.
const MIN_MPNN_3D_ONLY_IDENTITY_PCT: f32 = 90.0;

/// Minimum mature-cargo coverage (`75.0%`) required for single-construct `Mpnn3dOnly` scoring.
const MIN_MPNN_3D_ONLY_COVERAGE_FRAC: f32 = 0.75;

/// Maximum cached encoded backbones per model family (`ProteinMPNN` / `SolubleMPNN`).
const MAX_CACHED_BACKBONE_SLOTS: usize = 2;

/// Combined `h_e` float budget across both `protein` and `soluble` slots
/// (`2 * 2,048 * 48 * 128 = 25,165,824` floats = `96.0 MiB` exact; `INV-MPNN-WAVE2-BOUNDED-MEM-3`).
const MAX_COMBINED_CACHED_HE_FLOATS: usize = 2 * MAX_MPNN_RESIDUES * 48 * 128;

/// Maximum cached conditioning sequences per cached backbone entry.
const MAX_CACHED_SEQS_PER_BACKBONE: usize = 8;

/// Minimum 3D separation (`15.0 Å`) required between every excised atom and every retained core
/// atom (checked on both `C_alpha` and Dauparas virtual `C_beta`) before a cropped sub-slice may
/// reuse cached MPNN state (`INV-MPNN-CROP-ISOLATION-6`).
const MPNN_CROP_ISOLATION_CUTOFF_A: f32 = 15.0;
const MPNN_CROP_ISOLATION_CUTOFF_SQ_A2: f32 =
    MPNN_CROP_ISOLATION_CUTOFF_A * MPNN_CROP_ISOLATION_CUTOFF_A;
const MPNN_CROP_AABB_PRUNE_SQ_A2: f32 = 225.001;

#[inline]
const fn mix_splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

use pvault_3d::math::is_finite_xyz;

struct Digest128 {
    lo: u64,
    hi: u64,
}

impl Digest128 {
    #[inline]
    const fn new(domain: u64) -> Self {
        Self {
            lo: mix_splitmix64(domain ^ 0x243f_6a88_85a3_08d3),
            hi: mix_splitmix64(domain ^ 0x1319_8a2e_0370_7344),
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.lo = mix_splitmix64(self.lo ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15));
        self.hi = mix_splitmix64(self.hi.rotate_left(17) ^ v.wrapping_mul(0xd6e8_feb8_6659_fd93));
    }

    #[inline]
    fn write_xyz_norm(&mut self, p: [f32; 3]) {
        let a = u64::from(canonical_f32_bits(p[0]));
        let b = u64::from(canonical_f32_bits(p[1]));
        let c = u64::from(canonical_f32_bits(p[2]));
        self.write_u64(a | (b << 32));
        self.write_u64(c);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.write_u64(u64::from_le_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        (self.lo, self.hi)
    }
}

/// Content-addressed identity key for a sequence- and quality-independent `(N, Ca, C, O)` backbone
/// + canonical `PolymerGapRun` list (`INV-MPNN-CACHE-IDENTITY-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct BackboneIdentityKey {
    atom_len: u32,
    gap_run_count: u16,
    _pad: u16,
    hash_lo: u64,
    hash_hi: u64,
}

const _: () = assert!(core::mem::size_of::<BackboneIdentityKey>() == 24);

impl BackboneIdentityKey {
    fn from_atoms_and_gaps(atoms: &[BackboneResidueAtoms], canon_gaps: &[PolymerGapRun]) -> Self {
        Self::from_backbone_input(atoms, canon_gaps, None, atoms.len(), None)
    }

    fn from_backbone_input(
        atoms: &[BackboneResidueAtoms],
        canon_gaps: &[PolymerGapRun],
        chain_ids: Option<&[u16]>,
        target_len: usize,
        membrane_labels: Option<&[MembraneResidueLabel]>,
    ) -> Self {
        let mut h = Digest128::new(0x4d50_4e4e_4242_0001);
        h.write_u64(atoms.len() as u64);
        h.write_u64(canon_gaps.len() as u64);
        for atom in atoms {
            h.write_xyz_norm(atom.n);
            h.write_xyz_norm(atom.ca);
            h.write_xyz_norm(atom.c);
            h.write_xyz_norm(atom.o);
        }
        for run in canon_gaps {
            let packed = (u64::from(run.atom_idx) << 32) | u64::from(run.missing_residues);
            h.write_u64(packed);
        }
        if chain_ids.is_some() || target_len != atoms.len() {
            h.write_u64(0x4d43_4841_494e_0006);
            h.write_u64(target_len as u64);
            if let Some(cids) = chain_ids {
                h.write_u64(cids.len() as u64);
                for &cid in cids {
                    h.write_u64(u64::from(cid));
                }
            }
        }
        if let Some(labels) = membrane_labels {
            h.write_u64(0x4d45_4d42_4c42_0005);
            h.write_u64(labels.len() as u64);
            for &lbl in labels {
                h.write_u64(u64::from(lbl as u8));
            }
        }
        let (hash_lo, hash_hi) = h.finish();
        Self {
            atom_len: u32::try_from(atoms.len()).unwrap_or(u32::MAX),
            gap_run_count: u16::try_from(canon_gaps.len()).unwrap_or(u16::MAX),
            _pad: 0,
            hash_lo,
            hash_hi,
        }
    }
}

/// Content-addressed key for `base_indel_3d_geom`, extending [`BackboneIdentityKey`] with
/// `active_3d_residues()` (required because Kabsch–Sander DSSP excludes Proline amide H).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct IndelGeomCacheKey {
    backbone: BackboneIdentityKey,
    seq_hash_lo: u64,
    seq_hash_hi: u64,
}

const _: () = assert!(core::mem::size_of::<IndelGeomCacheKey>() == 40);

impl IndelGeomCacheKey {
    fn from_p3d(p3d: &PrecomputedCluster3d) -> Self {
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let backbone = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let active_res = p3d.active_3d_residues();
        let mut h = Digest128::new(0x494e_4445_4c33_0002);
        h.write_u64(active_res.len() as u64);
        for &r in active_res {
            h.write_u64(u64::from(r as u8));
        }
        let (seq_hash_lo, seq_hash_hi) = h.finish();
        Self {
            backbone,
            seq_hash_lo,
            seq_hash_hi,
        }
    }
}

/// Content-addressed key for `base_atom_reliability`, extending [`IndelGeomCacheKey`] with
/// normalized `atoms0[..].cb` (used by `HSE-up`), `quality_track()` modality + bytes, and
/// `p3d_chain_id_tag` (`0` when no `p3d_reader` is attached, else `chain_id.get() + 1` from
/// `EnsembleResolutionSource::LinkedStructureVault`, preventing cross-chain `PV3DASM2` poisoning).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct AtomReliabilityCacheKey {
    indel: IndelGeomCacheKey,
    cb_hash_lo: u64,
    cb_hash_hi: u64,
    qual_hash_lo: u64,
    qual_hash_hi: u64,
    p3d_chain_id_tag: u64,
}

const _: () = assert!(core::mem::size_of::<AtomReliabilityCacheKey>() == 80);

impl AtomReliabilityCacheKey {
    fn from_p3d(p3d: &PrecomputedCluster3d, has_p3d_reader: bool) -> Self {
        let indel = IndelGeomCacheKey::from_p3d(p3d);
        let mut cb_h = Digest128::new(0x4342_5859_5a00_0003);
        cb_h.write_u64(p3d.atoms0.len() as u64);
        for atom in &p3d.atoms0 {
            cb_h.write_xyz_norm(atom.cb);
        }
        let (cb_hash_lo, cb_hash_hi) = cb_h.finish();

        let mut q_h = Digest128::new(0x5155_414c_5452_0004);
        match p3d.quality_track() {
            PerResidue3dQuality::Unannotated => {
                q_h.write_u64(0);
            }
            PerResidue3dQuality::PredictedPlddt(qs) => {
                q_h.write_u64(1);
                q_h.write_bytes(qs);
            }
            PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
                q_h.write_u64(2);
                q_h.write_bytes(qs);
            }
        }
        let (qual_hash_lo, qual_hash_hi) = q_h.finish();
        let p3d_chain_id_tag = if has_p3d_reader {
            u64::from(p3d.chain_id().get()) + 1
        } else {
            0
        };
        Self {
            indel,
            cb_hash_lo,
            cb_hash_hi,
            qual_hash_lo,
            qual_hash_hi,
            p3d_chain_id_tag,
        }
    }
}

#[inline]
fn xyz_norm_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    canonical_f32_bits(a[0]) == canonical_f32_bits(b[0])
        && canonical_f32_bits(a[1]) == canonical_f32_bits(b[1])
        && canonical_f32_bits(a[2]) == canonical_f32_bits(b[2])
}

#[inline]
fn atoms_ncaco_norm_eq(a: &BackboneResidueAtoms, b: &BackboneResidueAtoms) -> bool {
    xyz_norm_eq(a.n, b.n)
        && xyz_norm_eq(a.ca, b.ca)
        && xyz_norm_eq(a.c, b.c)
        && xyz_norm_eq(a.o, b.o)
}

fn atoms_slice_ncaco_norm_eq(a: &[BackboneResidueAtoms], b: &[BackboneResidueAtoms]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| atoms_ncaco_norm_eq(x, y))
}

/// Fail-closed pre-validation matching `pvault_3d::mpnn::features::validate_and_build_indices`
/// strictly before canonicalization or cache probing (`INV-MPNN-CACHE-IDENTITY-5`).
fn validate_backbone_atoms_and_gaps(
    atoms: &[BackboneResidueAtoms],
    raw_gap_runs: &[PolymerGapRun],
) -> bool {
    let len = atoms.len();
    if len == 0 || len > MAX_MPNN_RESIDUES {
        return false;
    }
    for run in raw_gap_runs {
        let idx = usize::from(run.atom_idx);
        if idx == 0 || idx >= len {
            return false;
        }
    }
    atoms.iter().all(|a| {
        is_finite_xyz(a.n) && is_finite_xyz(a.ca) && is_finite_xyz(a.c) && is_finite_xyz(a.o)
    })
}

/// Returns `true` iff the interior gaps of `full_canon_gaps` within `start..end` (rebased by
/// `-start`) match `crop_canon_gaps` exactly.
fn interior_gaps_match(
    full_canon_gaps: &[PolymerGapRun],
    start: usize,
    end: usize,
    crop_canon_gaps: &[PolymerGapRun],
) -> bool {
    let mut interior = full_canon_gaps.iter().filter(|run| {
        let idx = usize::from(run.atom_idx);
        idx > start && idx < end
    });
    for expected in crop_canon_gaps {
        let Some(actual) = interior.next() else {
            return false;
        };
        if usize::from(actual.atom_idx) - start != usize::from(expected.atom_idx)
            || actual.missing_residues != expected.missing_residues
        {
            return false;
        }
    }
    interior.next().is_none()
}

fn point_is_isolated_from_blocks(
    pt: [f32; 3],
    core_pts: impl Fn(usize) -> [f32; 3],
    core_len: usize,
    blocks: &[CaBlockAabb],
) -> bool {
    for (b_idx, block) in blocks.iter().enumerate() {
        let min_d2 = block.min_dist_sq_to_point(pt);
        if !min_d2.is_finite() || min_d2 <= MPNN_CROP_AABB_PRUNE_SQ_A2 {
            let j_lo = b_idx * CA_BLOCK_LEN;
            let j_hi = (j_lo + CA_BLOCK_LEN).min(core_len);
            for j in j_lo..j_hi {
                let d2 = dist_sq(pt, core_pts(j));
                if !d2.is_finite() || d2 <= MPNN_CROP_ISOLATION_CUTOFF_SQ_A2 {
                    return false;
                }
            }
        }
    }
    true
}

/// Returns `true` iff every excised residue in `[0..start) ∪ [end..full_atoms.len())` is strictly
/// farther than `15.0 Å` from every retained core residue in `start..end` on BOTH `C_alpha` and
/// Dauparas virtual `C_beta` coordinates, failing closed on any non-finite coordinate or distance
/// (`INV-MPNN-CROP-ISOLATION-6`).
fn is_cropped_slice_3d_isolated(
    full_atoms: &[BackboneResidueAtoms],
    start: usize,
    end: usize,
) -> bool {
    if start >= end || end > full_atoms.len() {
        return false;
    }
    let core = &full_atoms[start..end];
    let mut core_cb = Vec::with_capacity(core.len());
    for atom in core {
        let cb = dauparas_virtual_cb(atom);
        if !is_finite_xyz(atom.ca) || !is_finite_xyz(cb) {
            return false;
        }
        core_cb.push(cb);
    }
    let core_ca_blocks = CaBlockAabb::from_points_with(core, |a| a.ca);
    let core_cb_blocks = CaBlockAabb::from_points_with(&core_cb, |&p| p);
    let excised = full_atoms[..start].iter().chain(&full_atoms[end..]);
    for atom in excised {
        let t_ca = atom.ca;
        let t_cb = dauparas_virtual_cb(atom);
        if !is_finite_xyz(t_ca) || !is_finite_xyz(t_cb) {
            return false;
        }
        if !point_is_isolated_from_blocks(t_ca, |j| core[j].ca, core.len(), &core_ca_blocks) {
            return false;
        }
        if !point_is_isolated_from_blocks(t_cb, |j| core_cb[j], core_cb.len(), &core_cb_blocks) {
            return false;
        }
    }
    true
}

struct CachedBackboneEntry {
    identity: BackboneIdentityKey,
    target_len: usize,
    atoms: Vec<BackboneResidueAtoms>,
    chain_ids: Option<Vec<u16>>,
    gap_runs: Vec<PolymerGapRun>,
    membrane_labels: Option<Vec<MembraneResidueLabel>>,
    encoded: Arc<MpnnEncodedBackbone>,
    ddg_by_seq: Vec<(Vec<Residue>, Arc<MpnnTiedDdgOutput>)>,
}

/// Cohesive borrowed backbone descriptor for cache matching (`INV-MPNN-CACHE-IDENTITY-5`).
#[derive(Copy, Clone)]
struct EvalBackboneSlice<'a> {
    atoms: &'a [BackboneResidueAtoms],
    raw_gaps: &'a [PolymerGapRun],
    chain_ids: Option<&'a [u16]>,
    target_len: usize,
    conditioning_residues: &'a [Residue],
    membrane_labels: Option<&'a [MembraneResidueLabel]>,
}

impl<'a> EvalBackboneSlice<'a> {
    #[inline]
    fn single_chain(
        p3d: &'a PrecomputedCluster3d,
        conditioning_residues: &'a [Residue],
        membrane_labels: Option<&'a [MembraneResidueLabel]>,
    ) -> Self {
        Self {
            atoms: &p3d.atoms0,
            raw_gaps: &p3d.resolved_3d.ensemble.state0.gap_runs,
            chain_ids: None,
            target_len: p3d.atoms0.len(),
            conditioning_residues,
            membrane_labels,
        }
    }

    #[inline]
    const fn is_single_chain(self) -> bool {
        self.chain_ids.is_none() && self.target_len == self.atoms.len()
    }

    #[inline]
    fn without_membrane_labels(mut self) -> Self {
        self.membrane_labels = None;
        self
    }

    fn identity_with_gaps(self, canon_gaps: &[PolymerGapRun]) -> BackboneIdentityKey {
        BackboneIdentityKey::from_backbone_input(
            self.atoms,
            canon_gaps,
            self.chain_ids,
            self.target_len,
            self.membrane_labels,
        )
    }

    fn to_mpnn_backbone_input(self) -> MpnnBackboneInput<'a> {
        let mut bb = MpnnBackboneInput::single_chain(self.atoms).with_gap_runs(self.raw_gaps);
        if let Some(cids) = self.chain_ids {
            bb = bb.with_chain_ids(cids);
        }
        if let Some(labels) = self.membrane_labels {
            bb = bb.with_membrane_labels(labels);
        }
        bb
    }
}

/// Pre-validated backbone slice with canonicalized `PolymerGapRun`s and 128-bit content-addressed
/// [`BackboneIdentityKey`], computed once across `MembraneMPNN + Protein020 + Protein002`.
struct PreparedSliceKey<'a> {
    slice: EvalBackboneSlice<'a>,
    canon_gaps: Cow<'a, [PolymerGapRun]>,
    identity: BackboneIdentityKey,
}

impl<'a> PreparedSliceKey<'a> {
    fn prepare(slice: EvalBackboneSlice<'a>) -> Option<Self> {
        let atoms = slice.atoms;
        let raw_gaps = slice.raw_gaps;
        if slice.target_len == 0
            || slice.target_len > atoms.len()
            || slice.conditioning_residues.len() != atoms.len()
            || !validate_backbone_atoms_and_gaps(atoms, raw_gaps)
            || slice
                .chain_ids
                .is_some_and(|cids| cids.len() != atoms.len())
            || slice
                .membrane_labels
                .is_some_and(|labels| labels.len() != atoms.len())
        {
            return None;
        }
        let canon_gaps = canonicalize_polymer_gap_runs(raw_gaps, atoms.len());
        let identity = slice.identity_with_gaps(&canon_gaps);
        Some(Self {
            slice,
            canon_gaps,
            identity,
        })
    }

    fn without_membrane_labels(&self) -> PreparedSliceKey<'_> {
        let prot_slice = self.slice.without_membrane_labels();
        let identity = if self.slice.membrane_labels.is_some() {
            prot_slice.identity_with_gaps(&self.canon_gaps)
        } else {
            self.identity
        };
        PreparedSliceKey {
            slice: prot_slice,
            canon_gaps: Cow::Borrowed(&self.canon_gaps),
            identity,
        }
    }
}

impl CachedBackboneEntry {
    fn from_prepared(
        key: &PreparedSliceKey<'_>,
        encoded: Arc<MpnnEncodedBackbone>,
        out: &Arc<MpnnTiedDdgOutput>,
    ) -> Self {
        Self {
            identity: key.identity,
            target_len: key.slice.target_len,
            atoms: key.slice.atoms.to_vec(),
            chain_ids: key.slice.chain_ids.map(<[u16]>::to_vec),
            gap_runs: key.canon_gaps.as_ref().to_vec(),
            membrane_labels: key
                .slice
                .membrane_labels
                .map(<[MembraneResidueLabel]>::to_vec),
            encoded,
            ddg_by_seq: vec![(key.slice.conditioning_residues.to_vec(), Arc::clone(out))],
        }
    }

    #[inline]
    fn he_floats(&self) -> usize {
        self.encoded.h_e().len()
    }

    fn matches_backbone(
        &self,
        identity: BackboneIdentityKey,
        slice: EvalBackboneSlice<'_>,
        canon_gaps: &[PolymerGapRun],
    ) -> bool {
        self.identity == identity
            && self.target_len == slice.target_len
            && self.chain_ids.as_deref() == slice.chain_ids
            && self.gap_runs.as_slice() == canon_gaps
            && self.membrane_labels.as_deref() == slice.membrane_labels
            && atoms_slice_ncaco_norm_eq(&self.atoms, slice.atoms)
    }

    fn push_ddg(&mut self, conditioning_residues: &[Residue], out: Arc<MpnnTiedDdgOutput>) {
        if let Some((_, existing)) = self
            .ddg_by_seq
            .iter_mut()
            .find(|(seq, _)| seq.as_slice() == conditioning_residues)
        {
            *existing = out;
            return;
        }
        if self.ddg_by_seq.len() >= MAX_CACHED_SEQS_PER_BACKBONE {
            self.ddg_by_seq.remove(0);
        }
        self.ddg_by_seq.push((conditioning_residues.to_vec(), out));
    }
}

#[derive(Default)]
struct ModelBackboneCache {
    entries: Vec<CachedBackboneEntry>,
}

impl ModelBackboneCache {
    fn total_he_floats(&self) -> usize {
        self.entries
            .iter()
            .map(CachedBackboneEntry::he_floats)
            .sum()
    }

    fn find_exact(
        &self,
        identity: BackboneIdentityKey,
        slice: EvalBackboneSlice<'_>,
        canon_gaps: &[PolymerGapRun],
    ) -> Option<usize> {
        self.entries
            .iter()
            .rposition(|e| e.matches_backbone(identity, slice, canon_gaps))
    }

    fn find_isolated_crop_plan(
        &self,
        slice: EvalBackboneSlice<'_>,
        canon_gaps: &[PolymerGapRun],
    ) -> Option<IsolatedCropReusePlan> {
        if !slice.is_single_chain() {
            return None;
        }
        let atoms = slice.atoms;
        let crop_len = atoms.len();
        if crop_len == 0 {
            return None;
        }
        let first_atom = &atoms[0];
        let last_atom = &atoms[crop_len - 1];
        for (source_idx, entry) in self.entries.iter().enumerate().rev() {
            if entry.chain_ids.is_some()
                || entry.target_len != entry.atoms.len()
                || crop_len >= entry.atoms.len()
            {
                continue;
            }
            let max_start = entry.atoms.len() - crop_len;
            for start in 0..=max_start {
                let end = start + crop_len;
                let labels_match = match (entry.membrane_labels.as_deref(), slice.membrane_labels) {
                    (None, None) => true,
                    (Some(full_labels), Some(crop_labels)) => {
                        &full_labels[start..end] == crop_labels
                    }
                    _ => false,
                };
                if !labels_match
                    || !atoms_ncaco_norm_eq(&entry.atoms[start], first_atom)
                    || !atoms_ncaco_norm_eq(&entry.atoms[end - 1], last_atom)
                    || !atoms_slice_ncaco_norm_eq(&entry.atoms[start..end], atoms)
                    || !interior_gaps_match(&entry.gap_runs, start, end, canon_gaps)
                {
                    continue;
                }
                if !is_cropped_slice_3d_isolated(&entry.atoms, start, end)
                    || !entry.encoded.is_range_knn_isolated(start, end)
                {
                    continue;
                }
                let b_crop = tied_tree_bits(crop_len);
                let subtree_aligned = (start & ((1usize << b_crop) - 1)) == 0;
                if subtree_aligned
                    && let Some((_, full_ddg)) = entry
                        .ddg_by_seq
                        .iter()
                        .find(|(seq, _)| &seq[start..end] == slice.conditioning_residues)
                {
                    return Some(IsolatedCropReusePlan::DirectTiedDdgSlice(Arc::new(
                        MpnnTiedDdgOutput {
                            log_probs: full_ddg.log_probs[start..end].to_vec(),
                            ddg_log_odds: full_ddg.ddg_log_odds[start..end].to_vec(),
                            wt_tokens: full_ddg.wt_tokens[start..end].to_vec(),
                        },
                    )));
                }
                return Some(IsolatedCropReusePlan::SlicedEncodedBackbone {
                    source_idx,
                    start,
                    end,
                });
            }
        }
        None
    }
}

/// Closed dispatch plan for referentially transparent isolated-crop MPNN reuse
/// (`INV-MPNN-CROP-ISOLATION-6`).
enum IsolatedCropReusePlan {
    /// Subtree-aligned (`(start & ((1 << tied_tree_bits(end - start)) - 1)) == 0`) isolated crop
    /// with identical conditioning sequence slice: slices cached `MpnnTiedDdgOutput` directly.
    DirectTiedDdgSlice(Arc<MpnnTiedDdgOutput>),
    /// Unaligned isolated crop or fresh conditioning sequence: reuses `MpnnEncodedBackbone` via
    /// `slice_isolated` and runs the tied decoder for exact `0.0 ULP` cold-vs-warm parity.
    SlicedEncodedBackbone {
        source_idx: usize,
        start: usize,
        end: usize,
    },
}

/// Closed 4-slot cache selector partitioning `ChainMpnnCache` across `v_48_020`, `v_48_002`,
/// `SolubleMPNN`, and `MembraneMPNN` under the unified `<= 96.0 MiB` combined `h_e` budget
/// (`INV-MPNN-WAVE2-BOUNDED-MEM-3`, `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MpnnCacheSlot {
    Protein020,
    Protein002,
    Soluble,
    Membrane,
}

impl MpnnCacheSlot {
    #[cfg(test)]
    #[inline]
    const fn from_model_kind(kind: MpnnModelKind) -> Self {
        match kind {
            MpnnModelKind::ProteinMpnn | MpnnModelKind::ThermoDdgHead => Self::Protein020,
            MpnnModelKind::SolubleMpnn => Self::Soluble,
            MpnnModelKind::MembraneMpnn => Self::Membrane,
        }
    }

    #[inline]
    const fn siblings(self) -> [Self; 3] {
        match self {
            Self::Protein020 => [Self::Soluble, Self::Membrane, Self::Protein002],
            Self::Protein002 => [Self::Soluble, Self::Membrane, Self::Protein020],
            Self::Soluble => [Self::Membrane, Self::Protein002, Self::Protein020],
            Self::Membrane => [Self::Soluble, Self::Protein002, Self::Protein020],
        }
    }
}

/// Cohesive output of [`ChainMpnnCache::eval_protein_mpnn`] carrying both the tied-ddG table and
/// the exact [`MpnnConditioningProvenance`] so `SiteFusionReliability` lifts legacy `0.55×` TM
/// attenuation under `MembraneMPNN` and `m_iface` attenuation under multi-chain Biological Assembly 1
/// conditioning (`INV-MPNN-MEMBRANE-1`, `INV-MPNN-MULTICHAIN-ASM-1`).
struct EvaluatedFitnessMpnn {
    pub(crate) ddg: Arc<MpnnTiedDdgOutput>,
    pub(crate) provenance: MpnnConditioningProvenance,
}

/// Cohesive query context for `ChainMpnnCache::get_or_eval_tied_ddg_in_slot`.
struct SlotDdgQuery<'a> {
    slot: MpnnCacheSlot,
    weights: &'a MappedMpnnWeights,
    key: &'a PreparedSliceKey<'a>,
    prepared: Option<&'a PreparedBackboneFeatures>,
}

/// Per-chain, per-model MPNN inference cache (`INV-MPNN-WAVE2-BOUNDED-MEM-3`,
/// `INV-MPNN-CACHE-IDENTITY-5`, `INV-MPNN-CROP-ISOLATION-6`, `INV-MPNN-SITE-GATE-MULTINOISE-1`,
/// `INV-MPNN-MEMBRANE-1`, `INV-MPNN-MULTICHAIN-ASM-1`).
///
/// Keys cached backbones by content-addressed [`BackboneIdentityKey`] (verified by exact
/// normalized coordinate, canonical `gap_runs`, `chain_ids`, `target_len`, and `membrane_labels`
/// equality), enforces a combined `<= 96.0 MiB` `h_e` pre-allocation budget across `protein +
/// protein_002 + soluble + membrane`, caches Dutton (2024) single-mutant `tied_ddg` outputs per
/// conditioning sequence, shares fused `PV3DASM2` Biological Assembly 1 partner resolution between
/// multi-chain MPNN and `base_atom_reliability`, and supports referentially transparent `15.0 Å`
/// dual-AABB + `k`-NN-guarded cropped-slice reuse strictly on single-chain entries.
#[derive(Default)]
pub(crate) struct ChainMpnnCache {
    protein: ModelBackboneCache,
    protein_002: ModelBackboneCache,
    soluble: ModelBackboneCache,
    membrane: ModelBackboneCache,
    scratch: MpnnScratch,
    p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    tax_reader: Option<Arc<TaxPvtaxView>>,
    partner_filter: AssemblyPartnerFilter,
    oligomer_ctx_key: Option<(BackboneIdentityKey, u64)>,
    oligomer_ctx: Option<Arc<Pv3dAsm2OligomerContext>>,
    base_rel_key: Option<AtomReliabilityCacheKey>,
    base_atom_reliability: Vec<SiteFusionReliability>,
    base_indel_geom_key: Option<IndelGeomCacheKey>,
    base_indel_3d_geom: Vec<BaseIndel3dAtomGeom>,
    cofactor_blind_key: Option<AtomReliabilityCacheKey>,
    cofactor_blind_atom_mask: Vec<bool>,
}

impl ChainMpnnCache {
    /// Creates a fresh cache attached to an optional `.p3d` vault reader, optional `.pvtax`
    /// taxonomy view, and explicit [`AssemblyPartnerFilter`] policy
    /// (`INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
    #[must_use]
    pub(crate) fn with_p3d_and_policy(
        p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
        tax_reader: Option<Arc<TaxPvtaxView>>,
        partner_filter: AssemblyPartnerFilter,
    ) -> Self {
        Self {
            p3d_reader,
            tax_reader,
            partner_filter,
            ..Self::default()
        }
    }

    /// Returns cached template-invariant [`BaseIndel3dAtomGeom`] (`ca_xyz`, `u32` `chain_seg_id`,
    /// break-aware Kabsch–Sander DSSP `IndelSsClass`) for `p3d`, keyed by [`IndelGeomCacheKey`].
    fn base_indel_3d_geom(&mut self, p3d: &PrecomputedCluster3d) -> &[BaseIndel3dAtomGeom] {
        let key = IndelGeomCacheKey::from_p3d(p3d);
        if self.base_indel_geom_key != Some(key)
            || self.base_indel_3d_geom.len() != p3d.atoms0.len()
        {
            self.base_indel_geom_key = Some(key);
            self.base_indel_3d_geom = build_base_indel_3d_geom(
                &p3d.atoms0,
                Some(p3d.active_3d_residues()),
                &p3d.resolved_3d.ensemble.state0.gap_runs,
            );
        }
        &self.base_indel_3d_geom
    }

    /// Finalizes a per-reference [`Indel3dAtomSite`] vector from cached template-invariant
    /// geometry plus freshly overlaid per-ref `reliability` and optional `mpnn_ddg_nats`,
    /// preventing cross-reference cache poisoning between single-construct and batch paths.
    pub(crate) fn finalize_indel_3d_sites(
        &mut self,
        p3d: &PrecomputedCluster3d,
        reliability: &[SiteFusionReliability],
        mpnn_ddg_nats: Option<&[[f32; 20]]>,
    ) -> Vec<Indel3dAtomSite> {
        let base_geom = self.base_indel_3d_geom(p3d).to_vec();
        finalize_indel_3d_atom_sites(&base_geom, reliability, mpnn_ddg_nats)
    }

    /// Returns a cached 0-based `p3d` atom mask of verified 3D metal-coordinating ligands and
    /// 3D disulfide-bridged cysteines where cofactor-blind apo-`ProteinMPNN` positive $\Delta\Delta G$
    /// credit must be suppressed (`INV-T1-7`, `INV-CORE-METAL-INHIBITOR-ISO-4`,
    /// `INV-MPNN-CACHE-IDENTITY-5`).
    pub(crate) fn cofactor_blind_atom_mask(&mut self, p3d: &PrecomputedCluster3d) -> Vec<bool> {
        let key = AtomReliabilityCacheKey::from_p3d(p3d, self.p3d_reader.is_some());
        if self.cofactor_blind_key != Some(key)
            || self.cofactor_blind_atom_mask.len() != p3d.atoms0.len()
        {
            self.cofactor_blind_key = Some(key);
            self.cofactor_blind_atom_mask =
                compute_cofactor_blind_atom_mask(p3d, self.p3d_reader.as_deref());
        }
        self.cofactor_blind_atom_mask.clone()
    }

    /// Resolves and caches the fused `PV3DASM2` Biological Assembly 1 oligomer context
    /// (`8.0 Å` interface mask + `15.0 Å` MPNN partner backbone context) for `p3d` when a
    /// `.p3d` reader is attached (`O(1)` zero-allocation fast-exit on monomers or `None` reader).
    pub(crate) fn resolve_or_cache_oligomer_context(
        &mut self,
        p3d: &PrecomputedCluster3d,
    ) -> Option<Arc<Pv3dAsm2OligomerContext>> {
        let reader = self.p3d_reader.as_deref()?;
        let chain_id = p3d.chain_id();
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let bb_key = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let cache_key = (bb_key, u64::from(chain_id.get()) + 1);
        if self.oligomer_ctx_key == Some(cache_key) {
            return self.oligomer_ctx.clone();
        }
        let resolved = resolve_pv3dasm2_oligomer_context_with_filter(
            reader,
            chain_id,
            &p3d.atoms0,
            MAX_MPNN_RESIDUES,
            self.partner_filter,
            self.tax_reader.as_deref(),
        )
        .map(Arc::new);
        self.oligomer_ctx_key = Some(cache_key);
        self.oligomer_ctx.clone_from(&resolved);
        resolved
    }

    /// Returns cached `(hse_up, circular_variance, SiteStructuralConfidence, oligomer_interface)`
    /// per-atom base reliability for `p3d`, keyed by [`AtomReliabilityCacheKey`].
    fn base_atom_reliability(&mut self, p3d: &PrecomputedCluster3d) -> &[SiteFusionReliability] {
        let key = AtomReliabilityCacheKey::from_p3d(p3d, self.p3d_reader.is_some());
        if self.base_rel_key != Some(key) || self.base_atom_reliability.len() != p3d.atoms0.len() {
            self.base_rel_key = Some(key);
            let mut track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
                atoms: &p3d.atoms0,
                residues: Some(p3d.active_3d_residues()),
                gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
                quality: p3d.quality_track(),
                tm_atom_mask: None,
                atom_conservation: None,
            });
            let cached_key = (key.indel.backbone, key.p3d_chain_id_tag);
            if self.oligomer_ctx_key == Some(cached_key) {
                if let Some(iface_mask) = self
                    .oligomer_ctx
                    .as_deref()
                    .and_then(|c| c.interface_mask.as_deref())
                {
                    overlay_oligomeric_interface_onto_reliability(iface_mask, &mut track);
                }
            } else if let Some(reader) = self.p3d_reader.as_deref() {
                let chain_id = p3d.chain_id();
                if let Some(iface_mask) = compute_pv3dasm2_oligomer_interface_mask_with_filter(
                    reader,
                    chain_id,
                    &p3d.atoms0,
                    self.partner_filter,
                    self.tax_reader.as_deref(),
                ) {
                    overlay_oligomeric_interface_onto_reliability(&iface_mask, &mut track);
                }
            }
            self.base_atom_reliability = track;
        }
        &self.base_atom_reliability
    }

    /// Derives the per-atom buried folded-core mask (`HSE-up > 12`, DSSP `Helix`/`Sheet`,
    /// `pLDDT >= 70` or non-mobile experimental B) in $O(L)$ directly from cached
    /// `base_atom_reliability(p3d)` and `base_indel_3d_geom(p3d)` tracks with exact mathematical
    /// bijection to DSSP + HSE + quality evaluation.
    pub(crate) fn buried_core_atom_mask(&mut self, p3d: &PrecomputedCluster3d) -> Vec<bool> {
        let atoms0 = &p3d.atoms0;
        if atoms0.is_empty() || p3d.active_3d_residues().len() != atoms0.len() {
            return Vec::new();
        }
        let _ = self.base_atom_reliability(p3d);
        let _ = self.base_indel_3d_geom(p3d);
        self.base_atom_reliability
            .iter()
            .zip(&self.base_indel_3d_geom)
            .map(|(rel, geom)| {
                let is_core_ss = matches!(
                    geom.ss_class,
                    IndelSsClass::HelixCap
                        | IndelSsClass::HelixInterior
                        | IndelSsClass::SheetCap
                        | IndelSsClass::SheetInterior
                );
                let is_globular_structured = match rel.confidence {
                    SiteStructuralConfidence::PredictedPlddt(q) => q >= 70,
                    SiteStructuralConfidence::ExperimentalMobile => false,
                    SiteStructuralConfidence::ExperimentalOrdered
                    | SiteStructuralConfidence::ExperimentalLongCoil(_) => true,
                };
                is_core_ss && is_globular_structured && rel.hse_up > SURFACE_LIABILITY_HSE_UP_MAX
            })
            .collect()
    }

    /// Builds a per-atom [`SiteFusionReliability`] track for `(p3d, ref_residues, ref_to_atom)`,
    /// reusing cached `(hse_up, circular_variance, confidence, oligomer_interface)` and overlaying
    /// any Hessa et al. (2007) TM helix mask (via idempotent `with_transmembrane()` lattice join),
    /// inverse-folding conditioning `provenance` (`MembraneMPNN` + multi-chain Biological Assembly 1), and
    /// $8.0\text{ \AA}$ `PC_i` conserved surface patch scores.
    fn build_atom_reliability_for_ref(
        &mut self,
        p3d: &PrecomputedCluster3d,
        ref_residues: &[Residue],
        ref_to_atom: &[Option<usize>],
        msa_patch: Option<(&HoistedClusterEpistasisTable, &[Option<usize>])>,
        provenance: MpnnConditioningProvenance,
    ) -> Vec<SiteFusionReliability> {
        let mut rel = self.base_atom_reliability(p3d).to_vec();
        let ref_tm = build_tm_helix_mask(ref_residues);
        if let Some(atom_tm) = project_seq_mask_to_atoms(ref_tm.as_deref(), ref_to_atom, rel.len())
        {
            for (slot, is_tm) in rel.iter_mut().zip(atom_tm) {
                if is_tm {
                    slot.membrane = slot.membrane.with_transmembrane();
                }
            }
        }
        for slot in &mut rel {
            slot.membrane = slot.membrane.with_provenance(provenance);
        }
        if let Some((table, ref_to_col)) = msa_patch
            && let Some(atom_cons) =
                project_table_patch_conservation_to_atoms(table, ref_to_col, ref_to_atom, rel.len())
        {
            overlay_conserved_surface_patch_onto_reliability(&p3d.atoms0, &atom_cons, &mut rel);
        }
        rel
    }

    fn slot_ref(&self, slot: MpnnCacheSlot) -> &ModelBackboneCache {
        match slot {
            MpnnCacheSlot::Protein020 => &self.protein,
            MpnnCacheSlot::Protein002 => &self.protein_002,
            MpnnCacheSlot::Soluble => &self.soluble,
            MpnnCacheSlot::Membrane => &self.membrane,
        }
    }

    fn slot_mut(&mut self, slot: MpnnCacheSlot) -> &mut ModelBackboneCache {
        match slot {
            MpnnCacheSlot::Protein020 => &mut self.protein,
            MpnnCacheSlot::Protein002 => &mut self.protein_002,
            MpnnCacheSlot::Soluble => &mut self.soluble,
            MpnnCacheSlot::Membrane => &mut self.membrane,
        }
    }

    fn combined_he_floats(&self) -> usize {
        self.protein.total_he_floats()
            + self.protein_002.total_he_floats()
            + self.soluble.total_he_floats()
            + self.membrane.total_he_floats()
    }

    /// Unified pre-allocation eviction enforcing `target.entries.len() < MAX_CACHED_BACKBONE_SLOTS`
    /// and `combined_he_floats + incoming_he_floats <= MAX_COMBINED_CACHED_HE_FLOATS` strictly
    /// before allocating any new `MpnnEncodedBackbone` (`encode_backbone_with_scratch`,
    /// `encode_backbone_from_prepared`, or `slice_isolated`), preserving an optional
    /// `protected_idx` inside the target slot.
    fn evict_before_backbone_alloc_slot(
        &mut self,
        target_slot: MpnnCacheSlot,
        incoming_he_floats: usize,
        mut protected_idx: Option<usize>,
    ) -> Option<usize> {
        loop {
            let combined = self.combined_he_floats();
            let target_len = self.slot_ref(target_slot).entries.len();
            let over_slots = target_len >= MAX_CACHED_BACKBONE_SLOTS;
            let over_budget =
                combined.saturating_add(incoming_he_floats) > MAX_COMBINED_CACHED_HE_FLOATS;
            if !over_slots && !over_budget {
                break;
            }
            let target = self.slot_mut(target_slot);
            if let Some(evict_idx) = (0..target.entries.len()).find(|&i| Some(i) != protected_idx) {
                target.entries.remove(evict_idx);
                if let Some(pi) = &mut protected_idx
                    && evict_idx < *pi
                {
                    *pi -= 1;
                }
                continue;
            }
            if !over_budget {
                break;
            }
            let mut evicted_sibling = false;
            for sib in target_slot.siblings() {
                let sibling = self.slot_mut(sib);
                if !sibling.entries.is_empty() {
                    sibling.entries.remove(0);
                    evicted_sibling = true;
                    break;
                }
            }
            if !evicted_sibling {
                break;
            }
        }
        protected_idx
    }

    fn eval_isolated_crop_plan(
        &mut self,
        query: &SlotDdgQuery<'_>,
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let key = query.key;
        if !key.slice.is_single_chain() {
            return None;
        }
        let plan = self
            .slot_ref(query.slot)
            .find_isolated_crop_plan(key.slice, &key.canon_gaps)?;
        match plan {
            IsolatedCropReusePlan::DirectTiedDdgSlice(sliced_ddg) => Some(sliced_ddg),
            IsolatedCropReusePlan::SlicedEncodedBackbone {
                source_idx,
                start,
                end,
            } => {
                let view = query.weights.primary_view().ok()?;
                let incoming_he = {
                    let src_enc = &self.slot_ref(query.slot).entries[source_idx].encoded;
                    (end - start) * src_enc.k_eff() * src_enc.hidden_dim()
                };
                let updated_src = self.evict_before_backbone_alloc_slot(
                    query.slot,
                    incoming_he,
                    Some(source_idx),
                )?;
                let sliced_enc = self.slot_ref(query.slot).entries[updated_src]
                    .encoded
                    .slice_isolated(start, end)?;
                let out = Arc::new(
                    score_single_mutants_tied_ddg_from_encoded(
                        &view,
                        &sliced_enc,
                        key.slice.conditioning_residues,
                        &mut self.scratch,
                    )
                    .ok()?,
                );
                self.slot_mut(query.slot)
                    .entries
                    .push(CachedBackboneEntry::from_prepared(
                        key,
                        Arc::new(sliced_enc),
                        &out,
                    ));
                Some(out)
            }
        }
    }

    #[cfg(test)]
    fn get_or_eval_tied_ddg(
        &mut self,
        weights: &MappedMpnnWeights,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let slot = MpnnCacheSlot::from_model_kind(weights.model_kind());
        let key = PreparedSliceKey::prepare(EvalBackboneSlice::single_chain(
            p3d,
            conditioning_residues,
            None,
        ))?;
        self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
            slot,
            weights,
            key: &key,
            prepared: None,
        })
    }

    fn get_or_eval_tied_ddg_in_slot(
        &mut self,
        query: &SlotDdgQuery<'_>,
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let key = query.key;
        let slice = key.slice;
        let atoms = slice.atoms;

        if let Some(entry_idx) =
            self.slot_ref(query.slot)
                .find_exact(key.identity, slice, &key.canon_gaps)
        {
            if let Some((_, cached)) = self.slot_ref(query.slot).entries[entry_idx]
                .ddg_by_seq
                .iter()
                .find(|(seq, _)| seq.as_slice() == slice.conditioning_residues)
            {
                return Some(Arc::clone(cached));
            }
            let view = query.weights.primary_view().ok()?;
            let encoded = Arc::clone(&self.slot_ref(query.slot).entries[entry_idx].encoded);
            let out = Arc::new(
                score_single_mutants_tied_ddg_target_only_from_encoded(
                    &view,
                    &encoded,
                    slice.conditioning_residues,
                    slice.target_len,
                    &mut self.scratch,
                )
                .ok()?,
            );
            self.slot_mut(query.slot).entries[entry_idx]
                .push_ddg(slice.conditioning_residues, Arc::clone(&out));
            return Some(out);
        }

        if let Some(sliced) = self.eval_isolated_crop_plan(query) {
            return Some(sliced);
        }

        let view = query.weights.primary_view().ok()?;
        let cfg = view.config();
        let incoming_he = atoms.len() * cfg.k_neighbors.min(atoms.len()) * cfg.hidden_dim;
        self.evict_before_backbone_alloc_slot(query.slot, incoming_he, None);
        let encoded = if let Some(prep) = query.prepared {
            Arc::new(encode_backbone_from_prepared(&view, prep, &mut self.scratch).ok()?)
        } else {
            let bb = slice.to_mpnn_backbone_input();
            Arc::new(encode_backbone_with_scratch(&view, &bb, &mut self.scratch).ok()?)
        };
        let out = Arc::new(
            score_single_mutants_tied_ddg_target_only_from_encoded(
                &view,
                &encoded,
                slice.conditioning_residues,
                slice.target_len,
                &mut self.scratch,
            )
            .ok()?,
        );
        self.slot_mut(query.slot)
            .entries
            .push(CachedBackboneEntry::from_prepared(key, encoded, &out));
        Some(out)
    }

    /// Evaluates or fetches cached Dutton (2024) `score_single_mutants_tied_ddg` conditioned on
    /// `conditioning_residues` (`len == p3d.atoms0.len()`) over `p3d` using `weights`.
    ///
    fn eval_protein_mpnn_aqueous(
        &mut self,
        set: &MpnnModelSet,
        prot_key: &PreparedSliceKey<'_>,
        shared_prepared: Option<&PreparedBackboneFeatures>,
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let w020 = set.protein_mpnn()?;
        if w020.model_kind() != MpnnModelKind::ProteinMpnn {
            return None;
        }
        let Some(w002) = set.protein_mpnn_002() else {
            return self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
                slot: MpnnCacheSlot::Protein020,
                weights: w020,
                key: prot_key,
                prepared: shared_prepared,
            });
        };

        let needs_020 = self.slot_needs_encode(MpnnCacheSlot::Protein020, prot_key);
        let needs_002 = self.slot_needs_encode(MpnnCacheSlot::Protein002, prot_key);

        let owned_prepared = if shared_prepared.is_none() && needs_020 && needs_002 {
            let cfg = w020.config();
            let bb = prot_key.slice.to_mpnn_backbone_input();
            Some(
                prepare_backbone_features(&bb, cfg.k_neighbors, cfg.max_rel_pos, &mut self.scratch)
                    .ok()?,
            )
        } else {
            None
        };
        let prep_ref = shared_prepared.or(owned_prepared.as_ref());

        let out_020 = self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
            slot: MpnnCacheSlot::Protein020,
            weights: w020,
            key: prot_key,
            prepared: prep_ref,
        })?;
        let out_002 = self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
            slot: MpnnCacheSlot::Protein002,
            weights: w002,
            key: prot_key,
            prepared: prep_ref,
        })?;
        let combined = combine_tied_ddg_outputs(&[
            (out_020.as_ref(), DEFAULT_MULTINOISE_PRIMARY_WEIGHT),
            (out_002.as_ref(), DEFAULT_MULTINOISE_COMPANION_WEIGHT),
        ])
        .ok()?;
        Some(Arc::new(combined))
    }

    fn slot_needs_encode(&self, slot: MpnnCacheSlot, key: &PreparedSliceKey<'_>) -> bool {
        let cache = self.slot_ref(slot);
        cache
            .find_exact(key.identity, key.slice, &key.canon_gaps)
            .is_none()
            && cache
                .find_isolated_crop_plan(key.slice, &key.canon_gaps)
                .is_none()
    }

    fn prepare_shared_membrane_and_protein_features(
        &mut self,
        set: &MpnnModelSet,
        w_mem: &MappedMpnnWeights,
        w020: &MappedMpnnWeights,
        mem_key: &PreparedSliceKey<'_>,
        prot_key: &PreparedSliceKey<'_>,
    ) -> Result<Option<PreparedBackboneFeatures>, ()> {
        let misses = usize::from(self.slot_needs_encode(MpnnCacheSlot::Membrane, mem_key))
            + usize::from(self.slot_needs_encode(MpnnCacheSlot::Protein020, prot_key))
            + usize::from(
                set.protein_mpnn_002()
                    .is_some_and(|_| self.slot_needs_encode(MpnnCacheSlot::Protein002, prot_key)),
            );
        let m_cfg = w_mem.config();
        let p_cfg = w020.config();
        if misses >= 2
            && m_cfg.k_neighbors == p_cfg.k_neighbors
            && m_cfg.max_rel_pos == p_cfg.max_rel_pos
        {
            let bb = mem_key.slice.to_mpnn_backbone_input();
            let prep = prepare_backbone_features(
                &bb,
                m_cfg.k_neighbors,
                m_cfg.max_rel_pos,
                &mut self.scratch,
            )
            .map_err(|_| ())?;
            Ok(Some(prep))
        } else {
            Ok(None)
        }
    }

    fn eval_protein_mpnn_on_slice(
        &mut self,
        set: &MpnnModelSet,
        slice: EvalBackboneSlice<'_>,
        complex_conditioning: MpnnComplexConditioningMode,
    ) -> Option<EvaluatedFitnessMpnn> {
        let prepared_key = PreparedSliceKey::prepare(slice)?;
        if let (Some(labels), Some(w_mem)) = (slice.membrane_labels, set.membrane_mpnn())
            && w_mem.model_kind() == MpnnModelKind::MembraneMpnn
        {
            let prot_opt = set
                .protein_mpnn()
                .filter(|p| p.model_kind() == MpnnModelKind::ProteinMpnn);
            if let Some(w020) = prot_opt {
                let prot_key = prepared_key.without_membrane_labels();
                let shared_prepared = self
                    .prepare_shared_membrane_and_protein_features(
                        set,
                        w_mem,
                        w020,
                        &prepared_key,
                        &prot_key,
                    )
                    .ok()?;
                let mem_out = self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
                    slot: MpnnCacheSlot::Membrane,
                    weights: w_mem,
                    key: &prepared_key,
                    prepared: shared_prepared.as_ref(),
                })?;
                let prot_out =
                    self.eval_protein_mpnn_aqueous(set, &prot_key, shared_prepared.as_ref())?;
                let combined = pvault_3d::mpnn::combine_per_site_membrane_and_soluble_tied_ddg(
                    mem_out.as_ref(),
                    prot_out.as_ref(),
                    &labels[..slice.target_len],
                )
                .ok()?;
                return Some(EvaluatedFitnessMpnn {
                    ddg: Arc::new(combined),
                    provenance: MpnnConditioningProvenance::new(
                        MpnnMembranePriorMode::MembraneConditioned,
                        complex_conditioning,
                    ),
                });
            }

            let ddg = self.get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
                slot: MpnnCacheSlot::Membrane,
                weights: w_mem,
                key: &prepared_key,
                prepared: None,
            })?;
            return Some(EvaluatedFitnessMpnn {
                ddg,
                provenance: MpnnConditioningProvenance::new(
                    MpnnMembranePriorMode::MembraneConditioned,
                    complex_conditioning,
                ),
            });
        }

        let prot_key = prepared_key.without_membrane_labels();
        let ddg = self.eval_protein_mpnn_aqueous(set, &prot_key, None)?;
        Some(EvaluatedFitnessMpnn {
            ddg,
            provenance: MpnnConditioningProvenance::new(
                MpnnMembranePriorMode::AqueousFallback,
                complex_conditioning,
            ),
        })
    }

    /// Convenience wrapper running fitness MPNN from `models` if installed:
    /// - Resolves optional `PV3DASM2` Biological Assembly 1 partner backbones (`<= 15.0 Å` $C_\alpha$,
    ///   `target_len + partner_len <= MAX_MPNN_RESIDUES`) when `p3d_reader` is attached (`O(1)`
    ///   zero-allocation fast-exit on monomers), sharing the cached oligomer context with
    ///   `base_atom_reliability`.
    /// - Routes TM constructs through `MembraneMPNN` + `ProteinMPNN` per-site blending when
    ///   installed (`INV-MPNN-MEMBRANE-1`), sharing one `PreparedBackboneFeatures` extraction.
    /// - Returns [`EvaluatedFitnessMpnn`] carrying both `ddg` (`len == p3d.atoms0.len()`) and exact
    ///   [`MpnnConditioningProvenance`] (`INV-MPNN-MULTICHAIN-ASM-1`).
    fn eval_protein_mpnn(
        &mut self,
        models: Option<&MpnnModelSet>,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
        atom_membrane_labels: Option<&[MembraneResidueLabel]>,
    ) -> Option<EvaluatedFitnessMpnn> {
        let set = models?;
        if let Some(olig_ctx) = self.resolve_or_cache_oligomer_context(p3d)
            && let Some(partner) = olig_ctx.partner_context.as_ref()
            && let Some(assembled) = assemble_complex_backbone(
                &ComplexTargetSlice {
                    atoms: &p3d.atoms0,
                    gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
                    residues: conditioning_residues,
                    membrane_labels: atom_membrane_labels,
                },
                partner,
                MAX_MPNN_RESIDUES,
            )
        {
            let slice = EvalBackboneSlice {
                atoms: &assembled.atoms,
                raw_gaps: &assembled.gap_runs,
                chain_ids: Some(&assembled.chain_ids),
                target_len: assembled.target_len,
                conditioning_residues: &assembled.residues,
                membrane_labels: assembled.membrane_labels.as_deref(),
            };
            return self.eval_protein_mpnn_on_slice(
                set,
                slice,
                MpnnComplexConditioningMode::BioAssemblyComplex,
            );
        }

        let slice =
            EvalBackboneSlice::single_chain(p3d, conditioning_residues, atom_membrane_labels);
        self.eval_protein_mpnn_on_slice(set, slice, MpnnComplexConditioningMode::MonomericFallback)
    }
}

/// Primary-chain 3D + MPNN cache handoff from `evaluate_all_audit_chains` into
/// `finalize_optional_primary_batch_and_dms` (`INV-MPNN-WAVE2-BOUNDED-MEM-3`).
pub(crate) struct PrimaryChainMpnnHandoff {
    pub(crate) mpnn_cache: ChainMpnnCache,
    pub(crate) primary_3d: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) cargo_residues: Vec<Residue>,
    pub(crate) site_track: pvault_core::epistasis::PerResidue3dSiteTrack,
}

/// Overlays `ref_residues` onto `p3d.active_3d_residues()` via `FrameProjection<Construct, ModelAtom>`,
/// returning `(overlaid_template_residues, ref_to_atom)` where `overlaid.len() == p3d.atoms0.len()`.
#[must_use]
fn overlay_reference_onto_p3d_template(
    p3d: &PrecomputedCluster3d,
    ref_residues: &[Residue],
) -> Option<(Vec<Residue>, Vec<Option<usize>>)> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms || ref_residues.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Construct, ModelAtom>::build(ref_residues, active_3d);
    let mut overlaid = active_3d.to_vec();
    let mut ref_to_atom = vec![None; ref_residues.len()];
    for (r_idx, &aa) in ref_residues.iter().enumerate() {
        if let Some(atom_pos0) = proj.project_raw_0based(r_idx) {
            let a_idx = atom_pos0.as_usize();
            if a_idx < n_atoms {
                overlaid[a_idx] = aa;
                ref_to_atom[r_idx] = Some(a_idx);
            }
        }
    }
    Some((overlaid, ref_to_atom))
}

/// Builds a `0..ref_residues.len()` -> `Option<centroid_col0>` mapping against `table.centroid_residues`.
#[must_use]
fn project_ref_to_centroid_cols(
    ref_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<Option<usize>> {
    if ref_residues.is_empty() || centroid_residues.is_empty() {
        return Vec::new();
    }
    if ref_residues == centroid_residues {
        return (0..ref_residues.len()).map(Some).collect();
    }
    let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        ref_residues,
        centroid_residues,
    );
    (0..ref_residues.len())
        .map(|r_idx| {
            proj.project_raw_0based(r_idx)
                .map(pvault_core::types::Pos0::as_usize)
        })
        .collect()
}

/// Cohesive inputs for Mode 1 (`MsaPlusMpnn3d`) single-construct fitness ensembling.
pub(super) struct MsaPlusMpnnSingleInput<'a> {
    pub(crate) table: &'a HoistedClusterEpistasisTable,
    pub(crate) msa_summary: &'a ConstructFitnessSummary,
    pub(crate) query_residues: &'a [Residue],
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) mpnn_models: &'a MpnnModelSet,
}

/// Resolves direct-template holo metal masks for `compute_cofactor_blind_atom_mask`, isolating
/// coordinating metals from `SmallMoleculeLigandOrInhibitor` contacts (e.g. `2FOU` `B22` -> `His10`)
/// whenever `PV3DCOF2` per-ligand contacts are present via `p3d_reader`
/// (`INV-CORE-METAL-INHIBITOR-ISO-4`), and falling back to flat `PV3DCOF1` otherwise
/// (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
fn build_cofactor_blind_holo_masks<S: pvault_storage::backend::VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
    template_residues: &[Residue],
) -> pvault_3d::HoloCofactorMetalMasks {
    let cof2_metal = p3d_reader.and_then(|reader| {
        super::holo_propagate::extract_direct_metal_cof2_atom_contacts(reader, p3d)
    });
    let (bound_cofactors, raw_contacts): (&[pvault_core::types::CofactorCode], &[u16]) =
        if let Some((ref accepted_codes, ref metal_contacts)) = cof2_metal {
            if accepted_codes.is_empty() || metal_contacts.is_empty() {
                return pvault_3d::HoloCofactorMetalMasks::default();
            }
            (accepted_codes.as_slice(), metal_contacts.as_slice())
        } else {
            (
                &p3d.resolved_3d.bound_cofactors,
                &p3d.resolved_3d.cofactor_contact_positions,
            )
        };
    pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
        atoms: &p3d.atoms0,
        template_residues,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
        chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(p3d),
        bound_cofactors,
        raw_cofactor_contacts_0based: raw_contacts,
    })
}

fn compute_cofactor_blind_atom_mask<S: pvault_storage::backend::VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
) -> Vec<bool> {
    let n = p3d.atoms0.len();
    let seq = p3d.active_3d_residues();
    let len = n.min(seq.len());
    if len == 0 {
        return vec![false; n];
    }
    let has_metal_holo = p3d
        .resolved_3d
        .bound_cofactors
        .iter()
        .any(pvault_core::types::CofactorCode::is_coordinating_metal_or_cluster);
    let has_cys_or_his = seq[..len]
        .iter()
        .filter(|&&r| matches!(r, Residue::C | Residue::H))
        .count()
        >= 2;
    if !has_metal_holo && !has_cys_or_his {
        return vec![false; n];
    }
    let holo_masks =
        has_metal_holo.then(|| build_cofactor_blind_holo_masks(p3d, p3d_reader, &seq[..len]));
    let is_experimental = p3d
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let apo_metal_trilateration_mode =
        pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
            is_experimental,
            &p3d.resolved_3d.bound_cofactors,
        );
    let (per_res, summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_with_input(&pvault_3d::HseSapInput {
            residues: Some(&seq[..len]),
            native_residues: Some(&seq[..len]),
            chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(
                p3d,
            ),
            polymer_gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            motif_metal_ligand_mask: holo_masks
                .as_ref()
                .map(|m| m.motif_metal_ligand_mask.as_slice()),
            motif_binuclear_ligand_mask: holo_masks
                .as_ref()
                .map(|m| m.motif_binuclear_ligand_mask.as_slice()),
            apo_metal_trilateration_mode,
            ..pvault_3d::HseSapInput::new(&p3d.atoms0)
        });
    let mut mask = vec![false; n];
    if let Some(hm) = holo_masks.as_ref() {
        for (slot, &flag) in mask.iter_mut().zip(hm.motif_metal_ligand_mask.iter()) {
            if flag {
                *slot = true;
            }
        }
        for &atom_idx in &hm.verified_atom_indices {
            if let Some(slot) = mask.get_mut(atom_idx) {
                *slot = true;
            }
        }
    }
    for pos1 in summary.metal_coordinated_residues {
        let idx = pos1.to_0based().as_usize();
        if let Some(slot) = mask.get_mut(idx) {
            *slot = true;
        }
    }
    for (idx, spot) in per_res.iter().enumerate() {
        if matches!(
            spot.cys_redox_state,
            Some(
                pvault_3d::CysRedoxState::DisulfideBridged
                    | pvault_3d::CysRedoxState::MetalCoordinated
            )
        ) && let Some(slot) = mask.get_mut(idx)
        {
            *slot = true;
        }
    }
    mask
}

/// Projects per-reference centroid columns (`ref_to_col`) and `.p3d` atom indices (`ref_to_atom`)
/// into a centroid-column-indexed `col_to_atom` map (first-writer-wins on duplicate columns).
#[must_use]
fn project_col_to_atom(
    centroid_len: usize,
    ref_to_col: &[Option<usize>],
    ref_to_atom: &[Option<usize>],
) -> Vec<Option<usize>> {
    let mut col_to_atom = vec![None; centroid_len];
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate() {
        if let (Some(col_idx), Some(atom_idx)) = (opt_col, ref_to_atom[r_idx])
            && col_idx < col_to_atom.len()
            && col_to_atom[col_idx].is_none()
        {
            col_to_atom[col_idx] = Some(atom_idx);
        }
    }
    col_to_atom
}

/// Builds a `p3d.atoms0.len()` mask marking every mapped template atom where the crystallized
/// template residue disagrees with the reference residue (`active_3d[a_idx] != ref_residues[r_idx]`),
/// returning an empty zero-allocation `Vec` when all mapped sites are WT-matched
/// (`INV-CORE-TEMPLATE-MUT-COMP-3`).
#[must_use]
fn build_mutant_backbone_atom_mask(
    active_3d: &[Residue],
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
) -> Vec<bool> {
    let mut mask: Vec<bool> = Vec::new();
    for (r_idx, &atom_opt) in ref_to_atom.iter().enumerate() {
        let Some(a_idx) = atom_opt else {
            continue;
        };
        let Some(&t_aa) = active_3d.get(a_idx) else {
            continue;
        };
        let Some(&r_aa) = ref_residues.get(r_idx) else {
            continue;
        };
        if t_aa != r_aa {
            if mask.is_empty() {
                mask.resize(active_3d.len(), false);
            }
            mask[a_idx] = true;
        }
    }
    mask
}

/// Verifies in $O(1)$ (zero GNN execution) that `set` exposes a valid, readable fitness MPNN
/// model stack matching `ChainMpnnCache::eval_protein_mpnn_on_slice` for `has_membrane_labels`.
fn has_eligible_fitness_mpnn_model(set: &MpnnModelSet, has_membrane_labels: bool) -> bool {
    let prot_ok = set.protein_mpnn().is_some_and(|w020| {
        w020.model_kind() == MpnnModelKind::ProteinMpnn
            && w020.primary_view().is_ok()
            && set
                .protein_mpnn_002()
                .is_none_or(|w002| w002.primary_view().is_ok())
    });
    if has_membrane_labels
        && let Some(w_mem) = set.membrane_mpnn()
        && w_mem.model_kind() == MpnnModelKind::MembraneMpnn
    {
        if w_mem.primary_view().is_err() {
            return false;
        }
        let has_prot = set
            .protein_mpnn()
            .is_some_and(|p| p.model_kind() == MpnnModelKind::ProteinMpnn);
        return !has_prot || prot_ok;
    }
    prot_ok
}

/// Builds the mutant-backbone-guarded calibration map `cal_ref_to_atom` matching
/// `compute_mpnn_ensemble_scale_guarded` (`INV-CORE-TEMPLATE-MUT-COMP-3`): omits mutant-backbone
/// atoms iff WT-matched aligned positions remain `>= 50%` of total aligned positions, else falls
/// back to unmasked `ref_to_atom`.
fn build_guarded_calibration_ref_to_atom<'a>(
    ref_to_col: &[Option<usize>],
    ref_to_atom: &'a [Option<usize>],
    mutant_backbone_atom_mask: &[bool],
) -> Cow<'a, [Option<usize>]> {
    if mutant_backbone_atom_mask.is_empty() {
        return Cow::Borrowed(ref_to_atom);
    }
    let mut total_aligned = 0usize;
    let mut wt_matched_aligned = 0usize;
    for (&opt_col, &opt_atom) in ref_to_col.iter().zip(ref_to_atom) {
        if opt_col.is_some() {
            total_aligned += 1;
            if let Some(a_idx) = opt_atom
                && !mutant_backbone_atom_mask
                    .get(a_idx)
                    .copied()
                    .unwrap_or(false)
            {
                wt_matched_aligned += 1;
            }
        }
    }
    if total_aligned > 0 && wt_matched_aligned.saturating_mul(2) >= total_aligned {
        Cow::Owned(
            ref_to_atom
                .iter()
                .map(|&opt_a| {
                    opt_a.filter(|&a| !mutant_backbone_atom_mask.get(a).copied().unwrap_or(false))
                })
                .collect(),
        )
    } else {
        Cow::Borrowed(ref_to_atom)
    }
}

/// Calibrates `MpnnEnsembleScale` using **raw unzeroed** `ddg_log_odds` (preventing `[0.0; 20]`
/// rows from biasing $\sigma_{\text{MPNN}}$ downward and inflating $\alpha$). Omits
/// mutant-backbone atoms from `cal_ref_to_atom` iff WT-matched aligned positions remain `>= 50%`
/// of total aligned positions (`MIN_MPNN_3D_COVERAGE_FRAC`), falling back to unmasked
/// `ref_to_atom` otherwise (`INV-CORE-TEMPLATE-MUT-COMP-3`).
fn compute_mpnn_ensemble_scale_guarded(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    ctx: &PreparedConditionedRef,
    raw_ddg_log_odds: &[[f32; 20]],
) -> Option<MpnnEnsembleScale> {
    let cal_ref_to_atom = build_guarded_calibration_ref_to_atom(
        &ctx.ref_to_col,
        &ctx.ref_to_atom,
        &ctx.mutant_backbone_atom_mask,
    );
    MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table,
        ref_residues,
        ref_to_col: &ctx.ref_to_col,
        ref_to_mpnn_atom: cal_ref_to_atom.as_ref(),
        mpnn_ddg_nats: raw_ddg_log_odds,
        atom_reliability: Some(&ctx.atom_reliability),
    })
}

#[derive(Default)]
struct WeightedWelfordMsa {
    count: usize,
    sum_w: f64,
    mean: f64,
    m2: f64,
}

impl WeightedWelfordMsa {
    fn accumulate_position(
        &mut self,
        table: &HoistedClusterEpistasisTable,
        msa_context: MsaFusionContext,
        col_idx: usize,
        ref_aa: Residue,
        site_opt: Option<&SiteFusionReliability>,
    ) {
        let q_r = site_opt.map_or(1.0_f64, |s| f64::from(s.confidence.confidence_factor()));
        if !q_r.is_finite() || q_r <= 0.0 {
            return;
        }
        let Some(wt_idx) = Residue::ALL[..20].iter().position(|&a| a == ref_aa) else {
            return;
        };
        let (wt_indep, wt_epi) = table.site_delta_e_parts(col_idx, ref_aa);
        if !wt_indep.is_finite() || !wt_epi.is_finite() {
            return;
        }
        let col_cons = table.column_conservation(col_idx);
        let rsalor_r = site_opt.map_or(1.0_f64, |s| {
            f64::from(s.rsalor_msa_scale(msa_context, col_cons))
        });
        let epi_conf_r = site_opt.map_or(1.0_f64, |s| f64::from(s.epi_fold_confidence()));
        for (alt_idx, &alt_aa) in Residue::ALL[..20].iter().enumerate() {
            if alt_idx == wt_idx {
                continue;
            }
            let (alt_indep, alt_epi) = table.site_delta_e_parts(col_idx, alt_aa);
            if !alt_indep.is_finite() || !alt_epi.is_finite() {
                continue;
            }
            let x = rsalor_r
                * (f64::from(alt_indep - wt_indep) + epi_conf_r * f64::from(alt_epi - wt_epi));
            if !x.is_finite() {
                continue;
            }
            self.sum_w += q_r;
            let dx = x - self.mean;
            self.mean += (q_r / self.sum_w) * dx;
            self.m2 += q_r * dx * (x - self.mean);
            self.count += 1;
        }
    }

    fn has_valid_msa_scale(&self) -> bool {
        if self.count < 20 || self.sum_w < 2.0 {
            return false;
        }
        let var_x = self.m2 / self.sum_w;
        var_x.is_finite() && var_x > 0.0 && var_x.sqrt() >= 1e-6
    }
}

/// $O(20 L)$ zero-GNN MSA-side calibration eligibility check mirroring
/// `MpnnEnsembleScale::compute_from_input` for exact-WT (`query_residues == ref_residues`) single
/// constructs (`INV-6`): enforces `>= 50%` 3D coverage over `cal_ref_to_atom`, `count >= 20`,
/// `sum_w >= 2.0`, and finite `sigma_msa >= 1e-6`.
fn is_exact_wt_msa_mpnn_scale_eligible(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    ref_to_col: &[Option<usize>],
    cal_ref_to_atom: &[Option<usize>],
    n_atoms: usize,
    atom_reliability: &[SiteFusionReliability],
) -> bool {
    let len = ref_residues
        .len()
        .min(ref_to_col.len())
        .min(cal_ref_to_atom.len());
    if len == 0 || table.dms_delta_e.is_empty() || n_atoms == 0 {
        return false;
    }
    let mut total_aligned_positions = 0usize;
    let mut identical_aligned_positions = 0usize;
    for r in 0..len {
        let Some(col_idx) = ref_to_col[r] else {
            continue;
        };
        if col_idx >= table.dms_delta_e.len() {
            continue;
        }
        total_aligned_positions += 1;
        if table.centroid_residues.get(col_idx) == Some(&ref_residues[r]) {
            identical_aligned_positions += 1;
        }
    }
    if total_aligned_positions == 0 {
        return false;
    }
    let wt_id_frac = (identical_aligned_positions as f32) / (total_aligned_positions as f32);
    let msa_context = MsaFusionContext::from_table(table, wt_id_frac);

    let mut mapped_positions = 0usize;
    let mut welford = WeightedWelfordMsa::default();
    for r in 0..len {
        let Some(col_idx) = ref_to_col[r] else {
            continue;
        };
        if col_idx >= table.dms_delta_e.len() {
            continue;
        }
        let Some(atom_idx) = cal_ref_to_atom[r] else {
            continue;
        };
        if atom_idx >= n_atoms {
            continue;
        }
        mapped_positions += 1;
        welford.accumulate_position(
            table,
            msa_context,
            col_idx,
            ref_residues[r],
            atom_reliability.get(atom_idx),
        );
    }

    (mapped_positions as f32) / (total_aligned_positions as f32) >= MIN_MPNN_3D_COVERAGE_FRAC
        && welford.has_valid_msa_scale()
}

/// Composes the effective per-atom site-safety mask (`cofactor_blind_mask | mutant_backbone_mask`)
/// and returns a shallow-cloned `Arc<MpnnTiedDdgOutput>` whose mutant-backbone rows are zeroed
/// (`[0.0; 20]`, finite non-`NaN`) when `mutant_backbone_mask` is non-empty, without mutating
/// `ChainMpnnCache`'s cached `Arc` (`INV-CORE-TEMPLATE-MUT-COMP-3`).
pub(super) fn apply_mutant_backbone_guard_for_scoring(
    mut cofactor_blind_mask: Vec<bool>,
    mutant_backbone_mask: &[bool],
    raw_ddg_out: &Arc<MpnnTiedDdgOutput>,
) -> (Vec<bool>, Arc<MpnnTiedDdgOutput>) {
    if mutant_backbone_mask.is_empty() {
        return (cofactor_blind_mask, Arc::clone(raw_ddg_out));
    }
    if cofactor_blind_mask.len() < mutant_backbone_mask.len() {
        cofactor_blind_mask.resize(mutant_backbone_mask.len(), false);
    }
    let mut ddg_log_odds = raw_ddg_out.ddg_log_odds.clone();
    for (a_idx, &is_mut) in mutant_backbone_mask.iter().enumerate() {
        if is_mut {
            cofactor_blind_mask[a_idx] = true;
            if let Some(row) = ddg_log_odds.get_mut(a_idx) {
                *row = [0.0; 20];
            }
        }
    }
    let masked_ddg = Arc::new(MpnnTiedDdgOutput {
        log_probs: raw_ddg_out.log_probs.clone(),
        ddg_log_odds,
        wt_tokens: raw_ddg_out.wt_tokens.clone(),
    });
    (cofactor_blind_mask, masked_ddg)
}

/// Shared conditioned reference MPNN + reliability context produced by
/// [`prepare_conditioned_ref_context`].
pub(super) struct PreparedConditionedRef {
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    pub(crate) ref_to_col: Vec<Option<usize>>,
    pub(crate) ddg_out: Option<Arc<MpnnTiedDdgOutput>>,
    pub(crate) atom_reliability: Vec<SiteFusionReliability>,
    pub(crate) mutant_backbone_atom_mask: Vec<bool>,
    pub(crate) mpnn_model: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ConditionedMpnnMode {
    /// Require MPNN evaluation (returns `None` when `atoms0.len() > MAX_MPNN_RESIDUES` or eval fails).
    Required,
    /// Optional MPNN evaluation (degrades cleanly to geometry-only `ddg_out = None`).
    Optional { allow_mpnn: bool },
}

/// Shared reference-conditioning setup for Mode-1 single/batch/indel and orphan batch scoring.
pub(super) fn prepare_conditioned_ref_context(
    p3d: &PrecomputedCluster3d,
    ref_residues: &[Residue],
    table: Option<&HoistedClusterEpistasisTable>,
    mpnn_models: Option<&MpnnModelSet>,
    mpnn_mode: ConditionedMpnnMode,
    cache: &mut ChainMpnnCache,
) -> Option<PreparedConditionedRef> {
    if p3d.atoms0.is_empty() || ref_residues.is_empty() {
        return None;
    }
    if mpnn_mode == ConditionedMpnnMode::Required && p3d.atoms0.len() > MAX_MPNN_RESIDUES {
        return None;
    }
    let (overlaid_ref, ref_to_atom) = overlay_reference_onto_p3d_template(p3d, ref_residues)?;
    let run_mpnn = match mpnn_mode {
        ConditionedMpnnMode::Required => true,
        ConditionedMpnnMode::Optional { allow_mpnn } => {
            allow_mpnn && p3d.atoms0.len() <= MAX_MPNN_RESIDUES
        }
    };
    let (eval_opt, has_membrane_prior) = if run_mpnn {
        let atom_membrane_labels =
            build_atom_membrane_labels(ref_residues, &ref_to_atom, p3d.atoms0.len());
        let has_mem = atom_membrane_labels.is_some();
        let eval = cache.eval_protein_mpnn(
            mpnn_models,
            p3d,
            &overlaid_ref,
            atom_membrane_labels.as_deref(),
        );
        if mpnn_mode == ConditionedMpnnMode::Required && eval.is_none() {
            return None;
        }
        (eval, has_mem)
    } else {
        (None, false)
    };
    let (ddg_out, provenance) = match eval_opt {
        Some(eval) => (Some(eval.ddg), eval.provenance),
        None => (None, MpnnConditioningProvenance::MONOMERIC_AQUEOUS),
    };
    let ref_to_col =
        table.map_or_default(|t| project_ref_to_centroid_cols(ref_residues, &t.centroid_residues));
    let msa_patch = table.map(|t| (t, ref_to_col.as_slice()));
    let atom_reliability = cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        msa_patch,
        provenance,
    );
    let mutant_backbone_atom_mask =
        build_mutant_backbone_atom_mask(p3d.active_3d_residues(), ref_residues, &ref_to_atom);
    let mpnn_model = if has_membrane_prior {
        "MembraneMPNN"
    } else {
        "ProteinMPNN"
    };
    Some(PreparedConditionedRef {
        ref_to_atom,
        ref_to_col,
        ddg_out,
        atom_reliability,
        mutant_backbone_atom_mask,
        mpnn_model,
    })
}

/// Zero-GNN exact-WT fast path for Mode 1 (`MsaPlusMpnn3d`) when `query_residues == ref_residues`
/// (`INV-6`): enforces every precondition of `prepare_conditioned_ref_context` +
/// `compute_mpnn_ensemble_scale_guarded` without executing the ProteinMPNN/MembraneMPNN GNN.
fn try_apply_msa_plus_mpnn_exact_wt_fast_path(
    inp: &MsaPlusMpnnSingleInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    if inp.p3d.atoms0.is_empty()
        || inp.ref_residues.is_empty()
        || inp.p3d.atoms0.len() > MAX_MPNN_RESIDUES
        || !validate_backbone_atoms_and_gaps(
            &inp.p3d.atoms0,
            &inp.p3d.resolved_3d.ensemble.state0.gap_runs,
        )
    {
        return None;
    }
    let (_, ref_to_atom) = overlay_reference_onto_p3d_template(inp.p3d, inp.ref_residues)?;
    let atom_membrane_labels =
        build_atom_membrane_labels(inp.ref_residues, &ref_to_atom, inp.p3d.atoms0.len());
    if !has_eligible_fitness_mpnn_model(inp.mpnn_models, atom_membrane_labels.is_some()) {
        return None;
    }
    let ref_to_col = project_ref_to_centroid_cols(inp.ref_residues, &inp.table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        inp.p3d,
        inp.ref_residues,
        &ref_to_atom,
        Some((inp.table, &ref_to_col)),
        MpnnConditioningProvenance::MONOMERIC_AQUEOUS,
    );
    let mutant_backbone_atom_mask = build_mutant_backbone_atom_mask(
        inp.p3d.active_3d_residues(),
        inp.ref_residues,
        &ref_to_atom,
    );
    let cal_ref_to_atom = build_guarded_calibration_ref_to_atom(
        &ref_to_col,
        &ref_to_atom,
        &mutant_backbone_atom_mask,
    );
    if !is_exact_wt_msa_mpnn_scale_eligible(
        inp.table,
        inp.ref_residues,
        &ref_to_col,
        cal_ref_to_atom.as_ref(),
        inp.p3d.atoms0.len(),
        &atom_reliability,
    ) {
        return None;
    }
    let mut out = inp.msa_summary.clone();
    out.fitness_source = Some(FitnessSource::MsaPlusMpnn3d);
    out.mpnn_3d_delta_e = Some(0.0);
    Some(out)
}

/// Evaluates Mode 1 (`MsaPlusMpnn3d`) scale-equalized single-construct fitness conditioned on
/// `P_overlaid` (`ref_residues`), returning `None` cleanly if `p3d` exceeds `MAX_MPNN_RESIDUES`,
/// coverage `< 50%`, or ensemble scale abstains.
pub(super) fn try_apply_msa_plus_mpnn_single_fitness(
    inp: &MsaPlusMpnnSingleInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    if inp.query_residues == inp.ref_residues {
        return try_apply_msa_plus_mpnn_exact_wt_fast_path(inp, cache);
    }
    let ctx = prepare_conditioned_ref_context(
        inp.p3d,
        inp.ref_residues,
        Some(inp.table),
        Some(inp.mpnn_models),
        ConditionedMpnnMode::Required,
        cache,
    )?;
    let ddg_out = ctx.ddg_out.as_ref()?;
    let cofactor_blind_mask = cache.cofactor_blind_atom_mask(inp.p3d);
    let scale = compute_mpnn_ensemble_scale_guarded(
        inp.table,
        inp.ref_residues,
        &ctx,
        &ddg_out.ddg_log_odds,
    )?;
    let (site_safety_mask, scoring_ddg) = apply_mutant_backbone_guard_for_scoring(
        cofactor_blind_mask,
        &ctx.mutant_backbone_atom_mask,
        ddg_out,
    );
    Some(apply_msa_plus_mpnn_to_construct_fitness(
        &MsaMpnnConstructInput {
            table: inp.table,
            scale,
            msa_summary: inp.msa_summary,
            query_residues: inp.query_residues,
            ref_residues: inp.ref_residues,
            ref_to_col: &ctx.ref_to_col,
            ref_to_mpnn_atom: &ctx.ref_to_atom,
            mpnn_ddg_nats: &scoring_ddg.ddg_log_odds,
            atom_reliability: Some(&ctx.atom_reliability),
            site_safety: EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!site_safety_mask.is_empty())
                    .then_some(&site_safety_mask),
                redox_regime: CompartmentRedoxRegime::ReducingCytosol,
            },
        },
    ))
}

/// Terminal overhang length (`>= 30 aa`) trimmed symmetrically during explicit-parent glocal
/// `Mpnn3dOnly` sub-slicing (`INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3`).
const GLOCAL_OVERHANG_TRIM_LEN: usize = 30;
/// Minimum aligned overlap (`30 aa`) for restricting a multi-domain parent slice to a single
/// crystallized 3D domain (`INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3`).
const MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS: usize = 30;

/// Cohesive inputs for standalone Mode 2 (`Mpnn3dOnly`) single-construct fitness evaluation.
pub(crate) struct Mpnn3dOnlyEvalInput<'a> {
    pub(crate) mature_residues: &'a [Residue],
    pub(crate) mature_start_offset0: usize,
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) mpnn_models: &'a MpnnModelSet,
    pub(crate) explicit_parent: Option<&'a crate::dto::ResolvedParentChain>,
}

/// Single-pass Gotoh alignment summary over `(slice.mature_sub, slice.parent_sub)` combining
/// modeled-mutation presence and 3D-modeled span/column counts (`INV-3`).
struct Modeled3dParentAlignmentStats {
    has_modeled_mutation: bool,
    modeled_cols: usize,
    modeled_span: Option<ConstructSpan1>,
}

fn analyze_modeled_3d_parent_alignment(
    slice: &GlocalMpnnParentSlice<'_>,
    mature_start_offset0: usize,
) -> Modeled3dParentAlignmentStats {
    let proj = FrameProjection::<Construct, Construct>::build(slice.mature_sub, slice.parent_sub);
    let mut parent_mapped = vec![false; slice.parent_sub.len()];
    let mut prev_pair: Option<(usize, usize)> = None;
    let mut has_modeled_mutation = false;
    let mut modeled_cols = 0usize;
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;

    for (qi, &q_aa) in slice.mature_sub.iter().enumerate() {
        let Some(p0) = proj.project_raw_0based(qi) else {
            continue;
        };
        let pi = p0.as_usize();
        if pi >= slice.parent_sub.len() {
            continue;
        }
        parent_mapped[pi] = true;
        let pi_modeled = slice.ref_to_atom.get(pi).copied().flatten().is_some();
        if pi_modeled {
            modeled_cols = modeled_cols.saturating_add(1);
            first_q.get_or_insert(qi);
            last_q = qi;
            if q_aa != slice.parent_sub[pi] {
                has_modeled_mutation = true;
            }
        }
        if !has_modeled_mutation
            && let Some((prev_q, prev_p)) = prev_pair
            && qi > prev_q + 1
            && (pi_modeled || slice.ref_to_atom.get(prev_p).copied().flatten().is_some())
        {
            has_modeled_mutation = true;
        }
        prev_pair = Some((qi, pi));
    }
    if !has_modeled_mutation {
        for (pi, &mapped) in parent_mapped.iter().enumerate() {
            if !mapped && slice.ref_to_atom.get(pi).copied().flatten().is_some() {
                has_modeled_mutation = true;
                break;
            }
        }
    }
    let modeled_span = first_q.and_then(|fq| {
        let s1 = u16::try_from(
            mature_start_offset0
                .saturating_add(slice.q_lo)
                .saturating_add(fq)
                .saturating_add(1),
        )
        .ok()?;
        let e1 = u16::try_from(
            mature_start_offset0
                .saturating_add(slice.q_lo)
                .saturating_add(last_q)
                .saturating_add(1),
        )
        .ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    });
    Modeled3dParentAlignmentStats {
        has_modeled_mutation,
        modeled_cols,
        modeled_span,
    }
}

struct GlocalMpnnParentSlice<'a> {
    q_lo: usize,
    mature_sub: &'a [Residue],
    parent_sub: &'a [Residue],
    overlaid_parent: Vec<Residue>,
    ref_to_atom: Vec<Option<usize>>,
    initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
}

fn p3d_parent_overlay_stats(
    parent_sub: &[Residue],
    ref_to_atom: &[Option<usize>],
    active_3d: &[Residue],
) -> (usize, usize, f32) {
    let mut mapped_parent_atoms = 0usize;
    let mut p3d_parent_exact = 0usize;
    for (r_idx, &atom_opt) in ref_to_atom.iter().enumerate() {
        if let Some(a_idx) = atom_opt
            && let Some(&t_aa) = active_3d.get(a_idx)
        {
            mapped_parent_atoms += 1;
            if parent_sub[r_idx] == t_aa {
                p3d_parent_exact += 1;
            }
        }
    }
    let parent_cov_frac = (mapped_parent_atoms as f32) / (parent_sub.len().max(1) as f32);
    (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac)
}

/// When a full-length explicit parent + query span exceeds a single crystallized 3D domain
/// (`parent_cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC`), narrows `(q_lo..=q_hi, p_lo..=p_hi)` to
/// the contiguous 3D-modeled domain span so `DomainScoped` MPNN scoring still evaluates modeled
/// mutations while tracking out-of-domain query mutations in `unscored_out_of_domain_positions`.
fn restrict_parent_slice_to_3d_domain<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    proj: &FrameProjection<Construct, Construct>,
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    bounds: (usize, usize, usize),
    ref_to_atom: &[Option<usize>],
) -> Option<GlocalMpnnParentSlice<'a>> {
    let (q_lo, q_hi, p_lo) = bounds;
    let first_m = ref_to_atom.iter().position(Option::is_some)?;
    let last_m = ref_to_atom.iter().rposition(Option::is_some)?;
    if first_m == 0 && last_m + 1 >= ref_to_atom.len() {
        return None;
    }
    let new_p_lo = p_lo + first_m;
    let new_p_hi = p_lo + last_m;
    if new_p_hi.saturating_sub(new_p_lo).saturating_add(1) < MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS {
        return None;
    }
    let (mut fq_m, mut lq_m, mut mapped_q_cols) = (None, 0usize, 0usize);
    for qi in q_lo..=q_hi {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if (new_p_lo..=new_p_hi).contains(&pi) {
                fq_m.get_or_insert(qi);
                lq_m = qi;
                mapped_q_cols += 1;
            }
        }
    }
    let new_q_lo = fq_m?;
    if mapped_q_cols < MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS {
        return None;
    }
    let parent_sub = &p_res[new_p_lo..=new_p_hi];
    let (overlaid_parent, narrowed_ref_to_atom) =
        overlay_reference_onto_p3d_template(p3d, parent_sub)?;
    let (mapped, exact, cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &narrowed_ref_to_atom, active_3d);
    if mapped == 0 || cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC || exact.saturating_mul(2) < mapped
    {
        return None;
    }
    Some(GlocalMpnnParentSlice {
        q_lo: new_q_lo,
        mature_sub: &mature[new_q_lo..=lq_m],
        parent_sub,
        overlaid_parent,
        ref_to_atom: narrowed_ref_to_atom,
        initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption::None,
    })
}

fn extract_glocal_mpnn_explicit_parent_slice<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    mature_start_offset0: usize,
) -> Option<GlocalMpnnParentSlice<'a>> {
    let (aln, proj) = super::domain_cover::align_query_slice_to_explicit_parent_with_proj(
        mature,
        p_res,
        None,
        mature_start_offset0 == 0,
    )?;
    let initiator_m1_exemption = aln.initiator_m1_exemption;
    let (fq, last_q, fp, last_p) = (aln.q_lo, aln.q_hi, aln.p_lo, aln.p_hi);
    let q_lo = if initiator_m1_exemption.is_exempt() || fq >= GLOCAL_OVERHANG_TRIM_LEN {
        fq
    } else {
        0
    };
    let q_hi = if mature.len().saturating_sub(1).saturating_sub(last_q) >= GLOCAL_OVERHANG_TRIM_LEN
    {
        last_q
    } else {
        mature.len() - 1
    };
    let p_lo_pre = if initiator_m1_exemption.is_exempt() || fp >= GLOCAL_OVERHANG_TRIM_LEN {
        fp
    } else {
        0
    };
    let p_hi_pre =
        if p_res.len().saturating_sub(1).saturating_sub(last_p) >= GLOCAL_OVERHANG_TRIM_LEN {
            last_p
        } else {
            p_res.len() - 1
        };
    let (pre_overlaid, pre_ref_to_atom) =
        overlay_reference_onto_p3d_template(p3d, &p_res[p_lo_pre..=p_hi_pre])?;
    let mut p_lo = p_lo_pre;
    while p_lo < fp && pre_ref_to_atom[p_lo - p_lo_pre].is_none() {
        p_lo += 1;
    }
    let mut p_hi = p_hi_pre;
    while p_hi > last_p && pre_ref_to_atom[p_hi - p_lo_pre].is_none() {
        p_hi -= 1;
    }
    let mature_sub = &mature[q_lo..=q_hi];
    let parent_sub = &p_res[p_lo..=p_hi];
    let (overlaid_parent, ref_to_atom) = if p_lo == p_lo_pre && p_hi == p_hi_pre {
        (pre_overlaid, pre_ref_to_atom)
    } else {
        overlay_reference_onto_p3d_template(p3d, parent_sub)?
    };
    let (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &ref_to_atom, active_3d);
    if mapped_parent_atoms == 0
        || parent_cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
        || p3d_parent_exact.saturating_mul(2) < mapped_parent_atoms
    {
        return restrict_parent_slice_to_3d_domain(
            mature,
            p_res,
            &proj,
            p3d,
            active_3d,
            (q_lo, q_hi, p_lo),
            &ref_to_atom,
        )
        .map(|mut s| {
            s.initiator_m1_exemption = initiator_m1_exemption;
            s
        });
    }
    Some(GlocalMpnnParentSlice {
        q_lo,
        mature_sub,
        parent_sub,
        overlaid_parent,
        ref_to_atom,
        initiator_m1_exemption,
    })
}

/// Cohesive inputs for [`eval_mpnn_3d_only_prepared`] shared by explicit-parent and standalone
/// Mode-2 (`Mpnn3dOnly`) single-construct scoring.
struct PreparedMpnn3dOnlySpec<'a> {
    query_residues: &'a [Residue],
    ref_residues: &'a [Residue],
    conditioning_residues: &'a [Residue],
    ref_to_atom: &'a [Option<usize>],
    p3d: &'a PrecomputedCluster3d,
    mpnn_models: &'a MpnnModelSet,
    reference_accession: Option<String>,
}

fn eval_mpnn_3d_only_prepared(
    spec: &PreparedMpnn3dOnlySpec<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<Mpnn3dSingleConstructResult> {
    let atom_membrane_labels =
        build_atom_membrane_labels(spec.ref_residues, spec.ref_to_atom, spec.p3d.atoms0.len());
    let eval = cache.eval_protein_mpnn(
        Some(spec.mpnn_models),
        spec.p3d,
        spec.conditioning_residues,
        atom_membrane_labels.as_deref(),
    )?;
    let atom_reliability = cache.build_atom_reliability_for_ref(
        spec.p3d,
        spec.ref_residues,
        spec.ref_to_atom,
        None,
        eval.provenance,
    );
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(spec.p3d, &atom_reliability, Some(&eval.ddg.ddg_log_odds));
    let buried_core_mask = cache.buried_core_atom_mask(spec.p3d);
    let cofactor_blind_mask = cache.cofactor_blind_atom_mask(spec.p3d);
    let mutant_backbone_mask = build_mutant_backbone_atom_mask(
        spec.p3d.active_3d_residues(),
        spec.ref_residues,
        spec.ref_to_atom,
    );
    let (site_safety_mask, scoring_ddg) = apply_mutant_backbone_guard_for_scoring(
        cofactor_blind_mask,
        &mutant_backbone_mask,
        &eval.ddg,
    );
    Some(evaluate_mpnn_3d_only_construct_with_options(
        spec.query_residues,
        spec.ref_residues,
        spec.ref_to_atom,
        &scoring_ddg.ddg_log_odds,
        Mpnn3dOnlyOptions {
            buried_core_atom_mask: (!buried_core_mask.is_empty()).then_some(&buried_core_mask),
            parent_folded_core_span: None,
            indel_3d_sites: Some(&indel_3d_sites),
            atom_reliability: Some(&atom_reliability),
            model_label: Some(if atom_membrane_labels.is_some() {
                "MembraneMPNN"
            } else {
                "ProteinMPNN"
            }),
            invalid_entry_indices: &[],
            site_track: None,
            expressed_parent_residues: None,
            site_safety: EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!site_safety_mask.is_empty())
                    .then_some(&site_safety_mask),
                redox_regime: CompartmentRedoxRegime::ReducingCytosol,
            },
            ..Mpnn3dOnlyOptions::default()
        },
        spec.reference_accession.clone(),
    ))
}

fn build_exact_wt_mpnn_3d_only_result(
    pair_id: pvault_core::epistasis::PairwiseIndelIdentity,
    query_len: usize,
    reference_accession: Option<String>,
) -> Mpnn3dSingleConstructResult {
    let template_coverage_frac = if query_len == 0 {
        0.0
    } else {
        f32::from(pair_id.aligned_positions) / (query_len as f32)
    };
    Mpnn3dSingleConstructResult {
        summary: ConstructFitnessSummary {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_total: 0.0,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession,
            reference_pct_id: pair_id.pct_id_rounded_1dp(),
            mpnn_3d_delta_e: Some(0.0),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        aligned_positions: pair_id.aligned_positions,
        template_coverage_frac,
        worst_buried_core_site_bits: None,
    }
}

fn mpnn_3d_only_backbone_and_model_eligible(
    p3d: &PrecomputedCluster3d,
    mpnn_models: &MpnnModelSet,
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
) -> bool {
    validate_backbone_atoms_and_gaps(&p3d.atoms0, &p3d.resolved_3d.ensemble.state0.gap_runs)
        && has_eligible_fitness_mpnn_model(
            mpnn_models,
            build_atom_membrane_labels(ref_residues, ref_to_atom, p3d.atoms0.len()).is_some(),
        )
}

fn evaluate_mpnn_3d_only_with_explicit_parent(
    inp: &Mpnn3dOnlyEvalInput<'_>,
    parent: &crate::dto::ResolvedParentChain,
    active_3d: &[Residue],
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    let slice = extract_glocal_mpnn_explicit_parent_slice(
        inp.mature_residues,
        &parent.residues,
        inp.p3d,
        active_3d,
        inp.mature_start_offset0,
    )?;
    let pair_id = compute_pairwise_indel_consistent_identity(slice.mature_sub, slice.parent_sub);
    if pair_id.aligned_positions == 0
        || pair_id.pct_id_rounded_1dp() < MIN_MPNN_3D_ONLY_IDENTITY_PCT
    {
        return None;
    }
    let is_exact_wt = slice.mature_sub == slice.parent_sub
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == slice.parent_sub.len());
    let res = if is_exact_wt {
        if !mpnn_3d_only_backbone_and_model_eligible(
            inp.p3d,
            inp.mpnn_models,
            slice.parent_sub,
            &slice.ref_to_atom,
        ) {
            return None;
        }
        build_exact_wt_mpnn_3d_only_result(
            pair_id,
            slice.mature_sub.len(),
            Some(parent.label.clone()),
        )
    } else {
        eval_mpnn_3d_only_prepared(
            &PreparedMpnn3dOnlySpec {
                query_residues: slice.mature_sub,
                ref_residues: slice.parent_sub,
                conditioning_residues: &slice.overlaid_parent,
                ref_to_atom: &slice.ref_to_atom,
                p3d: inp.p3d,
                mpnn_models: inp.mpnn_models,
                reference_accession: Some(parent.label.clone()),
            },
            cache,
        )?
    };
    if res.aligned_positions == 0 || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT {
        return None;
    }
    // Single-pass Gotoh alignment over `(slice.mature_sub, slice.parent_sub)` producing both
    // modeled-mutation presence and 3D-modeled span/column counts (`INV-1`, `INV-3`).
    let aln_stats = analyze_modeled_3d_parent_alignment(&slice, inp.mature_start_offset0);
    if res.summary.mutated_positions > 0 && !aln_stats.has_modeled_mutation {
        return None;
    }
    let mut summary = res.summary;
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let (parent_scored_cols, scored_span) = (aln_stats.modeled_cols, aln_stats.modeled_span);
    let Some(fitness_scope) = super::domain_cover::resolve_explicit_parent_fitness_scope(
        inp.mature_residues.len(),
        parent_scored_cols,
        scored_span,
    ) else {
        let aligned_cov_pct = super::domain_cover::aligned_coverage_pct(
            parent_scored_cols,
            inp.mature_residues.len(),
        );
        return Some(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: anchor,
        });
    };
    let scope_inp = super::domain_cover::ParentDomainScopeInput {
        mature_residues: inp.mature_residues,
        mature_start_offset0: inp.mature_start_offset0,
        parent_residues: &parent.residues,
        fitness_scope,
        actual_scored_span: scored_span,
        scored_cols: parent_scored_cols,
        m1_exempt: slice.initiator_m1_exemption,
        summary_mutated_positions: summary.mutated_positions,
        summary_delta_e_total: summary.delta_e_total,
    };
    super::domain_cover::apply_parent_domain_scope_to_summary(&mut summary, &scope_inp, &anchor)
        .ok()?;
    summary.fitness_source = Some(FitnessSource::Mpnn3dOnly);
    if super::domain_cover::is_exact_wt_zero_point(&summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
    let modeled_aligned_u16 = u16::try_from(parent_scored_cols).unwrap_or(u16::MAX);
    Some(FitnessEvalOutcome::scored_with_aligned_cols(
        summary,
        anchor,
        modeled_aligned_u16,
    ))
}

/// Evaluates Mode 2 (`Mpnn3dOnly`) single-construct fitness when MSA abstained
/// (`NoCluster` / `ShallowClade` / `UnalignedMismatch` / `Abstained*`), enforcing
/// `INV-PR3-ANCHOR-COMPILE-TIME-1` (`ReferenceAnchor::StructureTemplate` or `ExplicitParent`),
/// `INV-PR3-WT-MPNN-ZERO-FPR-2` (zero unanchored WT false positives on engineered crystals), and
/// `INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3` (glocal explicit-parent conditioning).
pub(crate) fn try_evaluate_mpnn_3d_only_fitness_outcome(
    inp: &Mpnn3dOnlyEvalInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    let active_3d = inp.p3d.active_3d_residues();
    if inp.mature_residues.is_empty()
        || active_3d.is_empty()
        || active_3d.len() != inp.p3d.atoms0.len()
        || inp.p3d.atoms0.len() > MAX_MPNN_RESIDUES
    {
        return None;
    }
    if let Some(parent) = inp.explicit_parent {
        return evaluate_mpnn_3d_only_with_explicit_parent(inp, parent, active_3d, cache);
    }
    let ref_to_atom: Vec<Option<usize>> = (0..active_3d.len()).map(Some).collect();
    let template_acc = inp.p3d.resolved_3d.primary_accession.clone();
    let pair_id = compute_pairwise_indel_consistent_identity(inp.mature_residues, active_3d);
    let reference_pct_id = pair_id.pct_id_rounded_1dp();
    let template_coverage_frac =
        f32::from(pair_id.aligned_positions) / (inp.mature_residues.len() as f32);
    if pair_id.aligned_positions == 0
        || reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT
        || template_coverage_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }
    let anchor = ReferenceAnchor::StructureTemplate {
        template_acc: template_acc.clone(),
    };
    let is_exact_wt = inp.mature_residues == active_3d
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == active_3d.len());
    if is_exact_wt || pair_id.total_mutated_positions > 0 {
        if !mpnn_3d_only_backbone_and_model_eligible(
            inp.p3d,
            inp.mpnn_models,
            active_3d,
            &ref_to_atom,
        ) {
            return None;
        }
        if is_exact_wt {
            let mut res = build_exact_wt_mpnn_3d_only_result(
                pair_id,
                inp.mature_residues.len(),
                template_acc,
            );
            res.summary.fitness_scope = Some(pvault_core::epistasis::FitnessScope::WholeCargo);
            return Some(FitnessEvalOutcome::scored_with_aligned_cols(
                res.summary,
                anchor,
                res.aligned_positions,
            ));
        }
        return Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id: reference_pct_id,
            reference: anchor,
        });
    }

    // Unanchored terminal-truncation-only subcase (`total_mutated_positions == 0 && aligned_positions
    // < active_3d.len()`): route through standard `eval_mpnn_3d_only_prepared` so
    // `score_terminal_mpnn_truncations` (`mpnn_info_unit`) and `is_exact_wt_zero_point`
    // (`delta_e_total >= -0.05`) remain bit-for-bit identical (`INV-6`).
    let mut res = eval_mpnn_3d_only_prepared(
        &PreparedMpnn3dOnlySpec {
            query_residues: inp.mature_residues,
            ref_residues: active_3d,
            conditioning_residues: active_3d,
            ref_to_atom: &ref_to_atom,
            p3d: inp.p3d,
            mpnn_models: inp.mpnn_models,
            reference_accession: template_acc,
        },
        cache,
    )?;
    if res.aligned_positions == 0
        || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT
        || res.template_coverage_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }

    res.summary.fitness_scope = Some(pvault_core::epistasis::FitnessScope::WholeCargo);
    if super::domain_cover::is_exact_wt_zero_point(&res.summary) {
        res.summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        res.summary.fitness_source = Some(FitnessSource::Mpnn3dOnly);
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ));
    }

    Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
        aligned_pct_id: res.summary.reference_pct_id,
        reference: anchor,
    })
}

/// Owned 3D indel physics bundle backing [`Indel3dContext`] for single-construct and batch scoring
/// both with and without installed `ProteinMPNN` weights (`INV-INDEL-3D-PHYSICS-1`).
pub(crate) struct PreparedIndel3dBundle {
    pub(crate) sites: Vec<Indel3dAtomSite>,
    pub(crate) col_to_atom: Vec<Option<usize>>,
    pub(crate) msa_context: MsaFusionContext,
}

impl PreparedIndel3dBundle {
    #[inline]
    pub(crate) fn as_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.sites,
            col_to_atom: &self.col_to_atom,
            msa_context: self.msa_context,
        }
    }
}

/// Computes `MsaFusionContext` (`eff_neff`, `wt_id_frac`) from `ref_residues` aligned to `table`.
fn compute_msa_fusion_context(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    ref_to_col: &[Option<usize>],
) -> MsaFusionContext {
    let mut aligned = 0usize;
    let mut identical = 0usize;
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate().take(ref_residues.len()) {
        if let Some(col_idx) = opt_col
            && let Some(&cent_aa) = table.centroid_residues.get(col_idx)
        {
            aligned += 1;
            if cent_aa == ref_residues[r_idx] {
                identical += 1;
            }
        }
    }
    let wt_id_frac = if aligned == 0 {
        0.0
    } else {
        (identical as f32) / (aligned as f32)
    };
    MsaFusionContext::from_table(table, wt_id_frac)
}

/// Prepares a per-reference [`PreparedIndel3dBundle`] for `(table, ref_residues, p3d)`.
///
/// Works for any chain length (including `> MAX_MPNN_RESIDUES`) and when `mpnn_models` is `None`
/// or `allow_mpnn == false`, degrading cleanly to geometry-only `Indel3dAtomSite` scoring with
/// `mpnn_info_unit = OptionalUnitQ8::NONE` (`INV-INDEL-3D-PHYSICS-1`).
pub(crate) fn prepare_indel_3d_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: Option<&MpnnModelSet>,
    allow_mpnn: bool,
    cache: &mut ChainMpnnCache,
) -> Option<PreparedIndel3dBundle> {
    if table.centroid_residues.is_empty() {
        return None;
    }
    let ctx = prepare_conditioned_ref_context(
        p3d,
        ref_residues,
        Some(table),
        mpnn_models,
        ConditionedMpnnMode::Optional { allow_mpnn },
        cache,
    )?;
    let sites = cache.finalize_indel_3d_sites(
        p3d,
        &ctx.atom_reliability,
        ctx.ddg_out.as_deref().map(|o| o.ddg_log_odds.as_slice()),
    );
    let col_to_atom = project_col_to_atom(
        table.centroid_residues.len(),
        &ctx.ref_to_col,
        &ctx.ref_to_atom,
    );
    let msa_context = compute_msa_fusion_context(table, ref_residues, &ctx.ref_to_col);
    Some(PreparedIndel3dBundle {
        sites,
        col_to_atom,
        msa_context,
    })
}

/// Owned bundle backing [`pvault_core::epistasis::BatchMpnnContext`] and [`Indel3dContext`] for
/// Mode 1 (`MsaPlusMpnn3d`) hoisted batch leaderboard and windowed DMS scoring conditioned on
/// `Q_overlaid`.
pub(super) struct PreparedBatchMpnnBundle {
    pub(crate) scale: MpnnEnsembleScale,
    pub(crate) col_to_mpnn_atom: Vec<Option<usize>>,
    pub(crate) ref_to_mpnn_atom: Vec<Option<usize>>,
    pub(crate) ddg_out: Arc<MpnnTiedDdgOutput>,
    pub(crate) atom_reliability: Vec<SiteFusionReliability>,
    pub(crate) indel_3d_sites: Vec<Indel3dAtomSite>,
    pub(crate) cofactor_blind_atom_mask: Vec<bool>,
    pub(crate) mpnn_model: &'static str,
}

impl PreparedBatchMpnnBundle {
    #[inline]
    pub(crate) fn as_batch_context(&self) -> pvault_core::epistasis::BatchMpnnContext<'_> {
        pvault_core::epistasis::BatchMpnnContext {
            scale: self.scale,
            col_to_mpnn_atom: &self.col_to_mpnn_atom,
            ref_to_mpnn_atom: Some(&self.ref_to_mpnn_atom),
            ddg_log_odds: &self.ddg_out.ddg_log_odds,
            atom_reliability: Some(&self.atom_reliability),
            model_label: Some(self.mpnn_model),
            site_safety: EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!self.cofactor_blind_atom_mask.is_empty())
                    .then_some(&self.cofactor_blind_atom_mask),
                redox_regime: CompartmentRedoxRegime::ReducingCytosol,
            },
        }
    }

    #[inline]
    pub(crate) fn as_indel_3d_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.indel_3d_sites,
            col_to_atom: &self.col_to_mpnn_atom,
            msa_context: self.scale.msa_context,
        }
    }
}

/// Prepares scale-equalized `MsaPlusMpnn3d` batch/DMS context conditioned on `ref_residues`
/// (`Q_overlaid`, or `table.centroid_residues` when cluster-only).
pub(super) fn prepare_batch_mpnn_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: &MpnnModelSet,
    cache: &mut ChainMpnnCache,
) -> Option<PreparedBatchMpnnBundle> {
    let ctx = prepare_conditioned_ref_context(
        p3d,
        ref_residues,
        Some(table),
        Some(mpnn_models),
        ConditionedMpnnMode::Required,
        cache,
    )?;
    let ddg_out = ctx.ddg_out.as_ref()?;
    let scale =
        compute_mpnn_ensemble_scale_guarded(table, ref_residues, &ctx, &ddg_out.ddg_log_odds)?;
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(p3d, &ctx.atom_reliability, Some(&ddg_out.ddg_log_odds));
    let cofactor_blind_atom_mask = cache.cofactor_blind_atom_mask(p3d);
    let (cofactor_blind_atom_mask, scoring_ddg_out) = apply_mutant_backbone_guard_for_scoring(
        cofactor_blind_atom_mask,
        &ctx.mutant_backbone_atom_mask,
        ddg_out,
    );
    let col_to_mpnn_atom = project_col_to_atom(
        table.centroid_residues.len(),
        &ctx.ref_to_col,
        &ctx.ref_to_atom,
    );
    Some(PreparedBatchMpnnBundle {
        scale,
        col_to_mpnn_atom,
        ref_to_mpnn_atom: ctx.ref_to_atom,
        ddg_out: scoring_ddg_out,
        atom_reliability: ctx.atom_reliability,
        indel_3d_sites,
        cofactor_blind_atom_mask,
        mpnn_model: ctx.mpnn_model,
    })
}

#[cfg(test)]
#[path = "mpnn_tests.rs"]
mod tests;
