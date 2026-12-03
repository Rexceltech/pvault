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
use pvault_3d::{PerResidue3dQuality, ResidueEvolutionaryPrior, SURFACE_LIABILITY_HSE_UP_MAX};
use pvault_core::epistasis::{
    CompartmentRedoxRegime, ConstructFitnessSummary, EpistasisSiteSafetyContext, FitnessSource,
    HoistedClusterEpistasisTable, Indel3dAtomSite, Indel3dContext, IndelSsClass, Mpnn3dOnlyOptions,
    Mpnn3dSingleConstructResult, MpnnComplexConditioningMode, MpnnConditioningProvenance,
    MpnnEnsembleScale, MpnnMembranePriorMode, MpnnScaleInput, MsaFusionContext,
    MsaMpnnConstructInput, MutationalEffectClass, SiteFusionReliability, SiteStructuralConfidence,
    apply_msa_plus_mpnn_to_construct_fitness, build_tm_helix_mask,
    evaluate_mpnn_3d_only_construct_with_options, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms,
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
    #[inline]
    const fn from_model_kind(kind: MpnnModelKind) -> Self {
        match kind {
            MpnnModelKind::SolubleMpnn => Self::Soluble,
            MpnnModelKind::MembraneMpnn => Self::Membrane,
            MpnnModelKind::ProteinMpnn | MpnnModelKind::ThermoDdgHead => Self::Protein020,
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
    /// credit must be suppressed (`INV-T1-7`).
    pub(crate) fn cofactor_blind_atom_mask(&mut self, p3d: &PrecomputedCluster3d) -> Vec<bool> {
        let key = AtomReliabilityCacheKey::from_p3d(p3d, false);
        if self.cofactor_blind_key != Some(key)
            || self.cofactor_blind_atom_mask.len() != p3d.atoms0.len()
        {
            self.cofactor_blind_key = Some(key);
            self.cofactor_blind_atom_mask = compute_cofactor_blind_atom_mask(p3d);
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
    /// Fails closed to `None` when `p3d.atoms0` is empty, exceeds `MAX_MPNN_RESIDUES`, has
    /// non-finite `(n, ca, c, o)` coordinates, has an out-of-bounds `PolymerGapRun`, has
    /// mismatched `conditioning_residues.len()`, or inference returns an error.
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

    /// Convenience wrapper running `SolubleMPNN` (falling back to `ProteinMPNN`) for `PROSS` rescue.
    pub(crate) fn eval_rescue_mpnn(
        &mut self,
        models: Option<&MpnnModelSet>,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
    ) -> Option<(Arc<MpnnTiedDdgOutput>, MpnnModelKind)> {
        let (weights, kind) = models?.rescue_weights()?;
        let out = self.get_or_eval_tied_ddg(weights, p3d, conditioning_residues)?;
        Some((out, kind))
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

/// Overlays construct wild-type residues from `priors` onto `p3d.active_3d_residues()` for
/// `PROSS` conditioning (`Q_overlaid`) without repeating sequence alignment.
#[must_use]
pub(crate) fn overlay_priors_onto_p3d_template(
    p3d: &PrecomputedCluster3d,
    priors: &[ResidueEvolutionaryPrior],
) -> Option<Vec<Residue>> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms {
        return None;
    }
    let mut overlaid = active_3d.to_vec();
    for (idx, prior) in priors.iter().enumerate().take(n_atoms) {
        if prior.construct_pos.is_some() {
            overlaid[idx] = prior.wt_residue;
        }
    }
    Some(overlaid)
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

fn compute_cofactor_blind_atom_mask(p3d: &PrecomputedCluster3d) -> Vec<bool> {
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
    // Pass the FULL `bound_cofactors` slice alongside `cofactor_contact_positions` so
    // `build_holo_cofactor_metal_masks` retains exact `has_organic_ligand` /
    // `requires_mixed_shell_gate` semantics (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    let holo_masks = has_metal_holo.then(|| {
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: &p3d.atoms0,
            template_residues: &seq[..len],
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            bound_cofactors: &p3d.resolved_3d.bound_cofactors,
            raw_cofactor_contacts_0based: &p3d.resolved_3d.cofactor_contact_positions,
        })
    });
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
            chi_frame: Some(&p3d.resolved_3d.ensemble.state0),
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

/// Shared conditioned reference MPNN + reliability context produced by
/// [`prepare_conditioned_ref_context`].
pub(super) struct PreparedConditionedRef {
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    pub(crate) ref_to_col: Vec<Option<usize>>,
    pub(crate) ddg_out: Option<Arc<MpnnTiedDdgOutput>>,
    pub(crate) atom_reliability: Vec<SiteFusionReliability>,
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
        mpnn_model,
    })
}

/// Evaluates Mode 1 (`MsaPlusMpnn3d`) scale-equalized single-construct fitness conditioned on
/// `P_overlaid` (`ref_residues`), returning `None` cleanly if `p3d` exceeds `MAX_MPNN_RESIDUES`,
/// coverage `< 50%`, or ensemble scale abstains.
pub(super) fn try_apply_msa_plus_mpnn_single_fitness(
    inp: &MsaPlusMpnnSingleInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    let ctx = prepare_conditioned_ref_context(
        inp.p3d,
        inp.ref_residues,
        Some(inp.table),
        Some(inp.mpnn_models),
        ConditionedMpnnMode::Required,
        cache,
    )?;
    let ddg_out = ctx.ddg_out?;
    let cofactor_blind_mask = cache.cofactor_blind_atom_mask(inp.p3d);
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: inp.table,
        ref_residues: inp.ref_residues,
        ref_to_col: &ctx.ref_to_col,
        ref_to_mpnn_atom: &ctx.ref_to_atom,
        mpnn_ddg_nats: &ddg_out.ddg_log_odds,
        atom_reliability: Some(&ctx.atom_reliability),
    })?;
    Some(apply_msa_plus_mpnn_to_construct_fitness(
        &MsaMpnnConstructInput {
            table: inp.table,
            scale,
            msa_summary: inp.msa_summary,
            query_residues: inp.query_residues,
            ref_residues: inp.ref_residues,
            ref_to_col: &ctx.ref_to_col,
            ref_to_mpnn_atom: &ctx.ref_to_atom,
            mpnn_ddg_nats: &ddg_out.ddg_log_odds,
            atom_reliability: Some(&ctx.atom_reliability),
            site_safety: EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!cofactor_blind_mask.is_empty())
                    .then_some(&cofactor_blind_mask),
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
    Some(evaluate_mpnn_3d_only_construct_with_options(
        spec.query_residues,
        spec.ref_residues,
        spec.ref_to_atom,
        &eval.ddg.ddg_log_odds,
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
                cofactor_blind_mpnn_atom_mask: (!cofactor_blind_mask.is_empty())
                    .then_some(&cofactor_blind_mask),
                redox_regime: CompartmentRedoxRegime::ReducingCytosol,
            },
        },
        spec.reference_accession.clone(),
    ))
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
    let res = eval_mpnn_3d_only_prepared(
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
    )?;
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
    let mut res = eval_mpnn_3d_only_prepared(
        &PreparedMpnn3dOnlySpec {
            query_residues: inp.mature_residues,
            ref_residues: active_3d,
            conditioning_residues: active_3d,
            ref_to_atom: &ref_to_atom,
            p3d: inp.p3d,
            mpnn_models: inp.mpnn_models,
            reference_accession: template_acc.clone(),
        },
        cache,
    )?;
    if res.aligned_positions == 0
        || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT
        || res.template_coverage_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }
    // INV-PR3-ANCHOR-COMPILE-TIME-1 & INV-P0-1-MPNN-TEMPLATE-AUTHORITY-1: standalone 3D scoring
    // without explicit `parent` ALWAYS emits `ReferenceAnchor::StructureTemplate` (`Unanchored`),
    // making "cluster centroid", "Hopf et al., 2017", and "Parent-anchored" unrepresentable.
    let anchor = ReferenceAnchor::StructureTemplate { template_acc };

    res.summary.fitness_scope = Some(pvault_core::epistasis::FitnessScope::WholeCargo);
    // 1. Exact 100% identity to `.p3d` template (with zero terminal truncation penalty) -> NearlyNeutral zero-point.
    if super::domain_cover::is_exact_wt_zero_point(&res.summary) {
        res.summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        res.summary.fitness_source = Some(FitnessSource::Mpnn3dOnly);
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ));
    }

    // 2. INV-PR3-WT-MPNN-ZERO-FPR-2 & INV-P0-1-MPNN-TEMPLATE-AUTHORITY-1: Non-exact `.p3d`
    // template comparisons without an explicit `parent` NEVER escalate into
    // `EVOLUTIONARY_FITNESS_DESTABILIZING` (even when `--cluster-id`/`--family` is supplied),
    // protecting intact WT proteins (e.g. eGFP vs. `6L27_A`, CAH2 vs. `4YWP_A`, SOD1 vs. `2WYZ_A`)
    // against engineered mutant PDB crystals (`wt_destabilizing_fpr == 0.0000`).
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
    let ddg_out = ctx.ddg_out?;
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table,
        ref_residues,
        ref_to_col: &ctx.ref_to_col,
        ref_to_mpnn_atom: &ctx.ref_to_atom,
        mpnn_ddg_nats: &ddg_out.ddg_log_odds,
        atom_reliability: Some(&ctx.atom_reliability),
    })?;
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(p3d, &ctx.atom_reliability, Some(&ddg_out.ddg_log_odds));
    let cofactor_blind_atom_mask = cache.cofactor_blind_atom_mask(p3d);
    let col_to_mpnn_atom = project_col_to_atom(
        table.centroid_residues.len(),
        &ctx.ref_to_col,
        &ctx.ref_to_atom,
    );
    Some(PreparedBatchMpnnBundle {
        scale,
        col_to_mpnn_atom,
        ref_to_mpnn_atom: ctx.ref_to_atom,
        ddg_out,
        atom_reliability: ctx.atom_reliability,
        indel_3d_sites,
        cofactor_blind_atom_mask,
        mpnn_model: ctx.mpnn_model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::compute_spatial_conservation_and_hse;
    use pvault_3d::mpnn::{
        MPNN_VOCAB_SIZE, MpnnConfig, canonical_tensor_lengths_for_kind, serialize_mpnn_weights,
    };

    fn build_buried_core_atom_mask(p3d: &PrecomputedCluster3d) -> Vec<bool> {
        let atoms0 = &p3d.atoms0;
        let active_res = p3d.active_3d_residues();
        if atoms0.is_empty() || active_res.len() != atoms0.len() {
            return Vec::new();
        }
        let dssp = p3d.dssp();
        let (hotspots, _) = compute_spatial_conservation_and_hse(atoms0, None);
        let quality = p3d.quality_track();
        let exp_z = quality.exp_bfactor_z_scores(atoms0.len());
        (0..atoms0.len())
            .map(|a_idx| {
                dssp.is_core(a_idx)
                    && quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
                    && hotspots
                        .get(a_idx)
                        .is_some_and(|h| h.hse_up > SURFACE_LIABILITY_HSE_UP_MAX)
            })
            .collect()
    }
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{CanonicalSpan0, P3dChainId, SequenceTermini, StructureSource};
    use pvault_query::service::{PROTEIN_MPNN_WEIGHTS_FILENAME, SOLUBLE_MPNN_WEIGHTS_FILENAME};
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };
    use std::f32::consts::PI;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn write_tiny_deterministic_pvmpnn(path: &std::path::Path, kind: MpnnModelKind, seed: u64) {
        let cfg = MpnnConfig {
            hidden_dim: 16,
            num_enc_layers: 1,
            num_dec_layers: 2,
            k_neighbors: 4,
            num_rbf: 2,
            max_rel_pos: 4,
            pos_emb_dim: 16,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = canonical_tensor_lengths_for_kind(cfg, kind);
        let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|_| {
                        st = mix_splitmix64(st.wrapping_add(1));
                        let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
                        (u - 0.5) * 0.2
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf =
            serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)").expect("serialize");
        std::fs::write(path, buf.as_bytes()).expect("write pvmpnn");
    }

    fn load_tiny_models(dir: &std::path::Path) -> MpnnModelSet {
        use pvault_query::service::{
            MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
        };
        write_tiny_deterministic_pvmpnn(
            &dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            11,
        );
        write_tiny_deterministic_pvmpnn(
            &dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            73,
        );
        write_tiny_deterministic_pvmpnn(
            &dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
            29,
        );
        write_tiny_deterministic_pvmpnn(
            &dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            91,
        );
        MpnnModelSet::discover_from_dir_strict(dir).expect("discover 4-model bundle")
    }

    fn translate_atom(a: BackboneResidueAtoms, shift: [f32; 3]) -> BackboneResidueAtoms {
        let add = |p: [f32; 3]| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
        BackboneResidueAtoms {
            n: add(a.n),
            ca: add(a.ca),
            c: add(a.c),
            o: add(a.o),
            cb: add(a.cb),
        }
    }

    fn make_p3d_from_atoms(
        seq: &[Residue],
        atoms: Vec<BackboneResidueAtoms>,
        gap_runs: Vec<PolymerGapRun>,
        source: StructureSource,
        quality_q: Vec<u8>,
    ) -> PrecomputedCluster3d {
        let mut frame0 =
            AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).unwrap_or_else(|_| {
                let deg = PI / 180.0;
                let ideal = synthesize_ideal_backbone(
                    seq,
                    &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()],
                );
                AnchoredTorsionFrame::from_cartesian(seq, &ideal, None).expect("fallback frame")
            });
        frame0.gap_runs = gap_runs;
        frame0.quality_q = quality_q;
        PrecomputedCluster3d::new(
            seq.to_vec(),
            ResolvedSequenceEnsemble3D {
                source: EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: P3dChainId::new(0).expect("cid"),
                },
                structure_source: Some(source),
                license: None,
                chain_residues: seq.to_vec(),
                ensemble: StoredEnsemble3D {
                    state0: frame0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")),
                full_chain_len: u16::try_from(seq.len()).ok(),
                termini: SequenceTermini::BOTH_INTACT,
                ref_segments: Vec::new(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: Some(90),
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: Some("TEST_P3D".to_owned()),
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            atoms,
        )
    }

    fn make_helix_atoms(seq: &[Residue]) -> Vec<BackboneResidueAtoms> {
        let deg = PI / 180.0;
        synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()])
    }

    fn assert_tied_ddg_bitwise_eq(a: &MpnnTiedDdgOutput, b: &MpnnTiedDdgOutput) {
        assert_eq!(a.wt_tokens, b.wt_tokens);
        assert_eq!(a.log_probs.len(), b.log_probs.len());
        assert_eq!(a.ddg_log_odds.len(), b.ddg_log_odds.len());
        for (i, (la, lb)) in a.log_probs.iter().zip(&b.log_probs).enumerate() {
            for c in 0..MPNN_VOCAB_SIZE {
                assert_eq!(
                    la[c].to_bits(),
                    lb[c].to_bits(),
                    "log_probs bitwise mismatch at pos={i} tok={c}: {} vs {}",
                    la[c],
                    lb[c]
                );
            }
        }
        for (i, (da, db)) in a.ddg_log_odds.iter().zip(&b.ddg_log_odds).enumerate() {
            for c in 0..20 {
                assert_eq!(
                    da[c].to_bits(),
                    db[c].to_bits(),
                    "ddg_log_odds bitwise mismatch at pos={i} aa={c}: {} vs {}",
                    da[c],
                    db[c]
                );
            }
        }
    }

    #[test]
    fn backbone_identity_hits_across_distinct_wrappers_and_reuses_encoded_for_new_seq() {
        let tmp = tempfile::tempdir().expect("tmp");
        let models = load_tiny_models(tmp.path());
        let weights = models.protein_mpnn().expect("protein");

        let seq1 = parse_seq("MKTAYIAKQRQISFVK");
        let mut seq2 = seq1.clone();
        seq2[4] = Residue::W;
        let atoms = make_helix_atoms(&seq1);

        let p3d_a = make_p3d_from_atoms(
            &seq1,
            atoms.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq1.len()],
        );
        let p3d_b = make_p3d_from_atoms(
            &seq1,
            atoms,
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq1.len()],
        );
        assert_ne!(std::ptr::from_ref(&p3d_a), std::ptr::from_ref(&p3d_b));

        let mut cache = ChainMpnnCache::default();
        let out_a = cache
            .get_or_eval_tied_ddg(weights, &p3d_a, &seq1)
            .expect("first eval");
        let enc_ptr = Arc::clone(&cache.protein.entries[0].encoded);

        let out_b = cache
            .get_or_eval_tied_ddg(weights, &p3d_b, &seq1)
            .expect("second wrapper hit");
        assert!(
            Arc::ptr_eq(&out_a, &out_b),
            "distinct wrappers with identical backbone must hit cached Arc<MpnnTiedDdgOutput>"
        );
        assert_eq!(cache.protein.entries.len(), 1);

        let out_seq2 = cache
            .get_or_eval_tied_ddg(weights, &p3d_b, &seq2)
            .expect("same backbone new seq");
        assert!(
            Arc::ptr_eq(&enc_ptr, &cache.protein.entries[0].encoded),
            "same backbone + new conditioning sequence must reuse encoded Arc"
        );
        assert_eq!(cache.protein.entries.len(), 1);
        assert_eq!(cache.protein.entries[0].ddg_by_seq.len(), 2);

        let mut cold_cache = ChainMpnnCache::default();
        let cold_seq2 = cold_cache
            .get_or_eval_tied_ddg(weights, &p3d_b, &seq2)
            .expect("cold eval");
        assert_tied_ddg_bitwise_eq(&out_seq2, &cold_seq2);
    }

    #[test]
    fn pre_lookup_validation_fails_closed_on_oob_gap_or_nan_even_when_warm() {
        let tmp = tempfile::tempdir().expect("tmp");
        let models = load_tiny_models(tmp.path());
        let weights = models.protein_mpnn().expect("protein");

        let seq = parse_seq("MKTAYIAKQRQISFVK");
        let atoms = make_helix_atoms(&seq);
        let valid_p3d = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        let mut cache = ChainMpnnCache::default();
        assert!(
            cache
                .get_or_eval_tied_ddg(weights, &valid_p3d, &seq)
                .is_some()
        );

        let oob_zero_p3d = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            vec![PolymerGapRun::new(0, 2)],
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        assert!(
            cache
                .get_or_eval_tied_ddg(weights, &oob_zero_p3d, &seq)
                .is_none(),
            "atom_idx == 0 must fail closed even when clean backbone is warm"
        );

        let oob_end_p3d = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            vec![PolymerGapRun::new(
                u16::try_from(seq.len()).expect("u16"),
                1,
            )],
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        assert!(
            cache
                .get_or_eval_tied_ddg(weights, &oob_end_p3d, &seq)
                .is_none(),
            "atom_idx >= len must fail closed even when clean backbone is warm"
        );

        let mut nan_atoms = atoms;
        nan_atoms[3].ca[1] = f32::NAN;
        let nan_p3d = make_p3d_from_atoms(
            &seq,
            nan_atoms,
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        assert!(
            cache
                .get_or_eval_tied_ddg(weights, &nan_p3d, &seq)
                .is_none(),
            "non-finite coordinates must fail closed before cache lookup"
        );
    }

    #[test]
    fn reliability_and_indel_geom_keys_isolate_cb_quality_and_active_residues() {
        let seq_a = parse_seq("AAAAAAAAAAAAAAAAAAAA");
        let mut seq_pro = seq_a.clone();
        seq_pro[8] = Residue::P;
        seq_pro[9] = Residue::P;
        let atoms_a = make_helix_atoms(&seq_a);
        let mut atoms_cb_flipped = atoms_a.clone();
        for a in &mut atoms_cb_flipped {
            a.cb = [
                2.0 * a.ca[0] - a.cb[0],
                2.0 * a.ca[1] - a.cb[1],
                2.0 * a.ca[2] - a.cb[2],
            ];
        }

        let p3d_base = make_p3d_from_atoms(
            &seq_a,
            atoms_a.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![95; seq_a.len()],
        );
        let p3d_pro = make_p3d_from_atoms(
            &seq_pro,
            atoms_a.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![95; seq_a.len()],
        );
        let p3d_cb = make_p3d_from_atoms(
            &seq_a,
            atoms_cb_flipped,
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![95; seq_a.len()],
        );
        let p3d_low_q = make_p3d_from_atoms(
            &seq_a,
            atoms_a.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![40; seq_a.len()],
        );
        let p3d_exp = make_p3d_from_atoms(
            &seq_a,
            atoms_a,
            Vec::new(),
            StructureSource::WwPdb,
            vec![40; seq_a.len()],
        );

        assert_ne!(
            IndelGeomCacheKey::from_p3d(&p3d_base),
            IndelGeomCacheKey::from_p3d(&p3d_pro)
        );
        assert_ne!(
            AtomReliabilityCacheKey::from_p3d(&p3d_base, false),
            AtomReliabilityCacheKey::from_p3d(&p3d_cb, false)
        );
        assert_ne!(
            AtomReliabilityCacheKey::from_p3d(&p3d_base, false),
            AtomReliabilityCacheKey::from_p3d(&p3d_low_q, false)
        );
        assert_ne!(
            AtomReliabilityCacheKey::from_p3d(&p3d_low_q, false),
            AtomReliabilityCacheKey::from_p3d(&p3d_exp, false)
        );

        let mut cache = ChainMpnnCache::default();
        let rel_base = cache.base_atom_reliability(&p3d_base).to_vec();
        let rel_low_q = cache.base_atom_reliability(&p3d_low_q).to_vec();
        assert_ne!(
            rel_base[10].confidence, rel_low_q[10].confidence,
            "quality_track change must invalidate base_atom_reliability"
        );
    }

    #[test]
    fn isolated_crops_match_cold_cache_bitwise_and_respect_subtree_alignment() {
        let tmp = tempfile::tempdir().expect("tmp");
        let models = load_tiny_models(tmp.path());
        let weights = models.protein_mpnn().expect("protein");

        // Build 3 spatially isolated segments (> 100 Å apart):
        // [0..3] N-tail at x = -200, [3..11] core (len=8) at origin, [11..16] C-tail at x = +200.
        let n_seq = parse_seq("AAA");
        let core_seq = parse_seq("MKTAYIAK");
        let c_seq = parse_seq("GGGGG");
        let mut full_seq = Vec::new();
        full_seq.extend_from_slice(&n_seq);
        full_seq.extend_from_slice(&core_seq);
        full_seq.extend_from_slice(&c_seq);

        let n_atoms: Vec<_> = make_helix_atoms(&n_seq)
            .into_iter()
            .map(|a| translate_atom(a, [-200.0, 0.0, 0.0]))
            .collect();
        let core_atoms = make_helix_atoms(&core_seq);
        let c_atoms: Vec<_> = make_helix_atoms(&c_seq)
            .into_iter()
            .map(|a| translate_atom(a, [200.0, 0.0, 0.0]))
            .collect();

        // Case A: Subtree-aligned C-terminal crop (`s == 0`, core at 0..8, excised tail at 8..13).
        let mut c_crop_full_seq = core_seq.clone();
        c_crop_full_seq.extend_from_slice(&c_seq);
        let mut c_crop_full_atoms = core_atoms.clone();
        c_crop_full_atoms.extend_from_slice(&c_atoms);
        let p3d_full_c = make_p3d_from_atoms(
            &c_crop_full_seq,
            c_crop_full_atoms,
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; c_crop_full_seq.len()],
        );
        let p3d_core = make_p3d_from_atoms(
            &core_seq,
            core_atoms.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; core_seq.len()],
        );

        let mut warm_c = ChainMpnnCache::default();
        assert!(
            warm_c
                .get_or_eval_tied_ddg(weights, &p3d_full_c, &c_crop_full_seq)
                .is_some()
        );
        assert_eq!(warm_c.protein.entries.len(), 1);
        let warm_c_core = warm_c
            .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
            .expect("DirectTiedDdgSlice");
        assert_eq!(
            warm_c.protein.entries.len(),
            1,
            "DirectTiedDdgSlice must NOT allocate a second cached encoded backbone"
        );
        let mut cold = ChainMpnnCache::default();
        let cold_core = cold
            .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
            .expect("cold core");
        assert_tied_ddg_bitwise_eq(&warm_c_core, &cold_core);

        // Case B: Unaligned N+C crop (`s = 3`, core at 3..11; `3 & 7 != 0`) -> SlicedEncodedBackbone.
        let mut full_atoms = n_atoms;
        full_atoms.extend_from_slice(&core_atoms);
        full_atoms.extend_from_slice(&c_atoms);
        let p3d_full_nc = make_p3d_from_atoms(
            &full_seq,
            full_atoms,
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; full_seq.len()],
        );
        let mut warm_nc = ChainMpnnCache::default();
        assert!(
            warm_nc
                .get_or_eval_tied_ddg(weights, &p3d_full_nc, &full_seq)
                .is_some()
        );
        let warm_nc_core = warm_nc
            .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
            .expect("SlicedEncodedBackbone");
        assert_eq!(
            warm_nc.protein.entries.len(),
            2,
            "unaligned isolated crop caches sliced encoded entry for O(1) subsequent hits"
        );
        assert_tied_ddg_bitwise_eq(&warm_nc_core, &cold_core);

        let warm_nc_core_repeat = warm_nc
            .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
            .expect("exact hit on cached sliced entry");
        assert!(Arc::ptr_eq(&warm_nc_core, &warm_nc_core_repeat));
    }

    #[test]
    fn crop_isolation_rejects_covalent_cb_only_and_non_finite_contacts() {
        let seq = parse_seq("MKTAYIAKQRQISFVK");
        let atoms = make_helix_atoms(&seq);
        // Contiguous helix cut has covalent d(Ca, Ca) ~= 3.8 Å <= 15.0 Å -> must reject.
        assert!(!is_cropped_slice_3d_isolated(&atoms, 0, 8));

        // Construct a 2-residue pair where d(Ca, Ca) = 16.0 Å (> 15.0 Å) but their Dauparas
        // virtual C_beta vectors point toward each other so d(Cb_virt, Cb_virt) <= 15.0 Å!
        let base_atom = atoms[0];
        let base_cb = dauparas_virtual_cb(&base_atom);
        let dir = [
            base_cb[0] - base_atom.ca[0],
            base_cb[1] - base_atom.ca[1],
            base_cb[2] - base_atom.ca[2],
        ];
        let dir_norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let u = [dir[0] / dir_norm, dir[1] / dir_norm, dir[2] / dir_norm];
        // Reflect `base_atom` through the midpoint M = ca + 8.0 * u so the mirror residue's
        // virtual C_beta points back toward `base_atom` (wait: reflection flips handedness of
        // cross(b, c), so rotate 180 deg around an axis perpendicular to u instead!).
        let perp = if u[0].abs() < 0.9 {
            let p = [0.0, -u[2], u[1]];
            let n = (p[1] * p[1] + p[2] * p[2]).sqrt();
            [0.0, p[1] / n, p[2] / n]
        } else {
            let p = [-u[2], 0.0, u[0]];
            let n = (p[0] * p[0] + p[2] * p[2]).sqrt();
            [p[0] / n, 0.0, p[2] / n]
        };
        let rot180_around_perp = |p: [f32; 3]| -> [f32; 3] {
            let rel = [
                p[0] - base_atom.ca[0],
                p[1] - base_atom.ca[1],
                p[2] - base_atom.ca[2],
            ];
            let dot = rel[0] * perp[0] + rel[1] * perp[1] + rel[2] * perp[2];
            // R_180(v) = 2*(v.a)*a - v, then shift by 16.0 * u.
            [
                base_atom.ca[0] + (2.0 * dot * perp[0] - rel[0]) + 16.0 * u[0],
                base_atom.ca[1] + (2.0 * dot * perp[1] - rel[1]) + 16.0 * u[1],
                base_atom.ca[2] + (2.0 * dot * perp[2] - rel[2]) + 16.0 * u[2],
            ]
        };
        let facing_atom = BackboneResidueAtoms {
            n: rot180_around_perp(base_atom.n),
            ca: rot180_around_perp(base_atom.ca),
            c: rot180_around_perp(base_atom.c),
            o: rot180_around_perp(base_atom.o),
            cb: rot180_around_perp(base_atom.cb),
        };
        let ca_d = dist_sq(base_atom.ca, facing_atom.ca).sqrt();
        let cb_d = dist_sq(
            dauparas_virtual_cb(&base_atom),
            dauparas_virtual_cb(&facing_atom),
        )
        .sqrt();
        assert!(ca_d > 15.5, "expected d(Ca, Ca) > 15.5 Å, got {ca_d}");
        assert!(
            cb_d < 14.5,
            "expected d(Cb_virt, Cb_virt) < 14.5 Å, got {cb_d}"
        );
        assert!(
            !is_cropped_slice_3d_isolated(&[base_atom, facing_atom], 0, 1),
            "dual-AABB guard must reject d(Cb_virt, Cb_virt) <= 15.0 Å even when d(Ca, Ca) > 15.0 Å"
        );

        // Huge finite coordinates that overflow `cross(b, c)` in `dauparas_virtual_cb` -> fail closed.
        let huge_atom = BackboneResidueAtoms {
            n: [1.0e20, 0.0, 0.0],
            ca: [0.0, 0.0, 0.0],
            c: [0.0, 1.0e20, 0.0],
            o: [0.0, 1.0e20, 1.0],
            cb: [0.0, 0.0, 0.0],
        };
        let far_normal = translate_atom(base_atom, [500.0, 0.0, 0.0]);
        assert!(
            !is_cropped_slice_3d_isolated(&[huge_atom, far_normal], 0, 1),
            "overflowed core virtual Cb must fail closed"
        );
        assert!(
            !is_cropped_slice_3d_isolated(&[far_normal, huge_atom], 0, 1),
            "overflowed excised virtual Cb must fail closed"
        );
    }

    #[test]
    fn combined_he_budget_and_pre_allocation_eviction_preserve_protected_source() {
        let tmp = tempfile::tempdir().expect("tmp");
        let models = load_tiny_models(tmp.path());
        let p_weights = models.protein_mpnn().expect("protein");
        let s_weights = models.soluble_mpnn().expect("soluble");

        let seq_a = parse_seq("MKTAYIAKQRQI");
        let seq_b = parse_seq("ACDEFGHIKLMN");
        let seq_c = parse_seq("PQRSTVWYACDE");
        let p3d_a = make_p3d_from_atoms(
            &seq_a,
            make_helix_atoms(&seq_a),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq_a.len()],
        );
        let p3d_b = make_p3d_from_atoms(
            &seq_b,
            make_helix_atoms(&seq_b)
                .into_iter()
                .map(|a| translate_atom(a, [50.0, 0.0, 0.0]))
                .collect(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq_b.len()],
        );
        let p3d_c = make_p3d_from_atoms(
            &seq_c,
            make_helix_atoms(&seq_c)
                .into_iter()
                .map(|a| translate_atom(a, [100.0, 0.0, 0.0]))
                .collect(),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq_c.len()],
        );

        let mut cache = ChainMpnnCache::default();
        assert!(
            cache
                .get_or_eval_tied_ddg(p_weights, &p3d_a, &seq_a)
                .is_some()
        );
        assert!(
            cache
                .get_or_eval_tied_ddg(p_weights, &p3d_b, &seq_b)
                .is_some()
        );
        assert!(
            cache
                .get_or_eval_tied_ddg(s_weights, &p3d_a, &seq_a)
                .is_some()
        );
        assert_eq!(cache.protein.entries.len(), MAX_CACHED_BACKBONE_SLOTS);
        assert_eq!(cache.soluble.entries.len(), 1);

        // Inserting a 3rd distinct backbone into `protein` pre-evicts oldest (`seq_a`) so len stays <= 2.
        assert!(
            cache
                .get_or_eval_tied_ddg(p_weights, &p3d_c, &seq_c)
                .is_some()
        );
        assert_eq!(cache.protein.entries.len(), MAX_CACHED_BACKBONE_SLOTS);
        assert!(cache.combined_he_floats() <= MAX_COMBINED_CACHED_HE_FLOATS);

        // Requesting an incoming allocation that fills the combined budget while protecting index 1
        // in `protein` MUST evict index 0 (shifting protected 1 -> 0) and sibling `soluble[0]`.
        let protected_enc = Arc::clone(&cache.protein.entries[1].encoded);
        let prot_he = protected_enc.h_e().len();
        let incoming_budget_test = MAX_COMBINED_CACHED_HE_FLOATS - prot_he;
        let updated_idx = cache
            .evict_before_backbone_alloc_slot(
                MpnnCacheSlot::from_model_kind(MpnnModelKind::ProteinMpnn),
                incoming_budget_test,
                Some(1),
            )
            .expect("protected index preserved");
        assert_eq!(updated_idx, 0);
        assert_eq!(cache.protein.entries.len(), 1);
        assert_eq!(cache.soluble.entries.len(), 0);
        assert!(Arc::ptr_eq(
            &protected_enc,
            &cache.protein.entries[updated_idx].encoded
        ));
        assert!(cache.combined_he_floats() + incoming_budget_test <= MAX_COMBINED_CACHED_HE_FLOATS);
    }

    #[test]
    fn multinoise_two_checkpoint_cache_cold_vs_warm_and_three_slot_budget() {
        use pvault_query::service::{
            MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
        };

        let tmp = tempfile::tempdir().expect("tempdir");
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            11,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            73,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
            29,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            91,
        );
        let models = MpnnModelSet::discover_from_dir_strict(tmp.path()).expect("4-model set");
        assert_eq!(models.protein_mpnn_checkpoint_count(), 2);

        let seq_a = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let mut seq_b = seq_a.clone();
        seq_b[4] = Residue::W;
        let p3d = make_p3d_from_atoms(
            &seq_a,
            make_helix_atoms(&seq_a),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq_a.len()],
        );

        let mut warm = ChainMpnnCache::default();
        let warm_a = warm
            .eval_protein_mpnn(Some(&models), &p3d, &seq_a, None)
            .expect("warm a");
        assert_eq!(
            warm_a.provenance,
            MpnnConditioningProvenance::MONOMERIC_AQUEOUS
        );
        assert_eq!(warm.protein.entries.len(), 1);
        assert_eq!(warm.protein_002.entries.len(), 1);

        // Second conditioning sequence reuses both encoded backbones without re-encoding.
        let enc_020_ptr = Arc::clone(&warm.protein.entries[0].encoded);
        let enc_002_ptr = Arc::clone(&warm.protein_002.entries[0].encoded);
        let warm_b = warm
            .eval_protein_mpnn(Some(&models), &p3d, &seq_b, None)
            .expect("warm b");
        assert!(Arc::ptr_eq(&enc_020_ptr, &warm.protein.entries[0].encoded));
        assert!(Arc::ptr_eq(
            &enc_002_ptr,
            &warm.protein_002.entries[0].encoded
        ));

        // Exact 0.0 ULP parity against a brand-new cold cache on seq_b.
        let mut cold = ChainMpnnCache::default();
        let cold_b = cold
            .eval_protein_mpnn(Some(&models), &p3d, &seq_b, None)
            .expect("cold b");
        for i in 0..seq_b.len() {
            for a in 0..20 {
                assert_eq!(
                    warm_b.ddg.ddg_log_odds[i][a].to_bits(),
                    cold_b.ddg.ddg_log_odds[i][a].to_bits()
                );
            }
        }
        // Verify 2-checkpoint output differs from 1-checkpoint v_48_020 alone.
        let single_a = warm
            .get_or_eval_tied_ddg(models.protein_mpnn().expect("w020"), &p3d, &seq_a)
            .expect("single");
        assert!(
            warm_a
                .ddg
                .ddg_log_odds
                .iter()
                .zip(&single_a.ddg_log_odds)
                .any(|(r1, r2)| (r1[0] - r2[0]).abs() > 1e-6)
        );
    }

    #[test]
    fn atom_reliability_cache_key_distinguishes_p3d_chain_id() {
        let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let atoms = make_helix_atoms(&seq);
        let mut p3d_1 = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            Vec::new(),
            StructureSource::WwPdb,
            vec![36; seq.len()],
        );
        let mut p3d_2 = make_p3d_from_atoms(
            &seq,
            atoms,
            Vec::new(),
            StructureSource::WwPdb,
            vec![36; seq.len()],
        );
        p3d_1.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(10).expect("cid 10"),
        };
        p3d_2.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(11).expect("cid 11"),
        };

        assert_eq!(
            AtomReliabilityCacheKey::from_p3d(&p3d_1, false),
            AtomReliabilityCacheKey::from_p3d(&p3d_2, false)
        );
        assert_ne!(
            AtomReliabilityCacheKey::from_p3d(&p3d_1, true),
            AtomReliabilityCacheKey::from_p3d(&p3d_2, true)
        );
    }

    #[test]
    fn membrane_mpnn_cache_label_isolation_four_slot_budget_and_routing() {
        use pvault_query::service::MEMBRANE_MPNN_WEIGHTS_FILENAME;

        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_path = tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME);
        write_tiny_deterministic_pvmpnn(&mem_path, MpnnModelKind::MembraneMpnn, 91);
        let mem_w = MappedMpnnWeights::open_path(&mem_path, Some(MpnnModelKind::MembraneMpnn))
            .expect("open mem");
        let mem_only =
            MpnnModelSet::with_multi_noise(None, None, None, Some(mem_w)).expect("mem-only");

        let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let p3d = make_p3d_from_atoms(
            &seq,
            make_helix_atoms(&seq),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        let labels_a = vec![MembraneResidueLabel::Buried; seq.len()];
        let mut labels_b = vec![MembraneResidueLabel::Soluble; seq.len()];
        labels_b[10] = MembraneResidueLabel::Buried;

        let mut cache = ChainMpnnCache::default();
        // Standalone membrane_mpnn-only abstains on soluble (None labels) and routes TM labels.
        assert!(
            cache
                .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, None)
                .is_none()
        );
        let eval_a = cache
            .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, Some(&labels_a))
            .expect("mem eval a");
        assert_eq!(
            eval_a.provenance.membrane_prior,
            MpnnMembranePriorMode::MembraneConditioned
        );
        assert_eq!(cache.membrane.entries.len(), 1);

        // Identical backbone with different membrane_labels MUST NOT poison/hit labels_a cache.
        let enc_a_ptr = Arc::clone(&cache.membrane.entries[0].encoded);
        let eval_b = cache
            .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, Some(&labels_b))
            .expect("mem eval b");
        assert_eq!(cache.membrane.entries.len(), 2);
        assert!(!Arc::ptr_eq(&enc_a_ptr, &cache.membrane.entries[1].encoded));
        assert!(
            eval_a
                .ddg
                .ddg_log_odds
                .iter()
                .zip(&eval_b.ddg.ddg_log_odds)
                .any(|(ra, rb)| (ra[0] - rb[0]).abs() > 1e-6)
        );

        // Unified 4-slot budget eviction: evicting for Protein020 evicts sibling Membrane entries.
        let budget_fill = MAX_COMBINED_CACHED_HE_FLOATS;
        cache.evict_before_backbone_alloc_slot(
            MpnnCacheSlot::from_model_kind(MpnnModelKind::ProteinMpnn),
            budget_fill,
            None,
        );
        assert_eq!(cache.membrane.entries.len(), 0);
        assert_eq!(cache.combined_he_floats(), 0);
    }

    #[test]
    fn prepare_shared_membrane_features_uses_labeled_membrane_identity() {
        use pvault_query::service::{
            MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
            PROTEIN_MPNN_WEIGHTS_FILENAME,
        };

        let tmp = tempfile::tempdir().expect("tempdir");
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            11,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            22,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
            29,
        );
        write_tiny_deterministic_pvmpnn(
            &tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            33,
        );
        let set = MpnnModelSet::discover_from_dir_strict(tmp.path()).expect("4-model set");
        let w_mem = set.membrane_mpnn().expect("membrane");
        let w020 = set.protein_mpnn().expect("protein020");

        let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let p3d = make_p3d_from_atoms(
            &seq,
            make_helix_atoms(&seq),
            Vec::new(),
            StructureSource::AlphaFold3,
            vec![92; seq.len()],
        );
        let mut labels = vec![MembraneResidueLabel::Soluble; seq.len()];
        labels[8..14].fill(MembraneResidueLabel::Buried);

        let labeled_slice = EvalBackboneSlice::single_chain(&p3d, &seq, Some(&labels));
        let mem_key = PreparedSliceKey::prepare(labeled_slice).expect("mem key");
        let prot_key = mem_key.without_membrane_labels();
        assert_ne!(
            mem_key.identity, prot_key.identity,
            "membrane-labeled and aqueous PreparedSliceKey identities must be disjoint"
        );
        let mut cache = ChainMpnnCache::default();
        // Cold cache: all 3 slots miss -> builds shared PreparedBackboneFeatures once.
        assert!(
            cache
                .prepare_shared_membrane_and_protein_features(
                    &set, w_mem, w020, &mem_key, &prot_key
                )
                .expect("cold ok")
                .is_some()
        );
        // Populate all 3 slots via eval_protein_mpnn.
        assert!(
            cache
                .eval_protein_mpnn(Some(&set), &p3d, &seq, Some(&labels))
                .is_some()
        );
        // All 3 slots warm -> 0 misses -> skips PreparedBackboneFeatures.
        assert!(
            cache
                .prepare_shared_membrane_and_protein_features(
                    &set, w_mem, w020, &mem_key, &prot_key
                )
                .expect("warm ok")
                .is_none()
        );
        // Evict ONLY Protein002 while Membrane + Protein020 stay warm -> 1 miss -> skips shared prep.
        cache.protein_002.entries.clear();
        assert!(
            cache
                .prepare_shared_membrane_and_protein_features(
                    &set, w_mem, w020, &mem_key, &prot_key
                )
                .expect("single-miss ok")
                .is_none()
        );
        // Evict Protein020 too (2 misses: Protein020 + Protein002; Membrane still warm) -> builds prep.
        cache.protein.entries.clear();
        assert!(
            cache
                .prepare_shared_membrane_and_protein_features(
                    &set, w_mem, w020, &mem_key, &prot_key
                )
                .expect("two-miss ok")
                .is_some()
        );
    }

    #[test]
    fn multichain_cache_isolates_monomer_vs_complex_and_declines_isolated_crop_reuse() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let models = load_tiny_models(tmp.path());
        let w020 = models.protein_mpnn().expect("w020");

        let t_seq = parse_seq("ACDEFGHIKLMN");
        let p_seq = parse_seq("PQRSTVWYACDE");
        let t_atoms = make_helix_atoms(&t_seq);
        let p_atoms: Vec<BackboneResidueAtoms> = make_helix_atoms(&p_seq)
            .into_iter()
            .map(|a| translate_atom(a, [0.0, 6.0, 0.0]))
            .collect();
        let mut c_atoms = t_atoms.clone();
        c_atoms.extend_from_slice(&p_atoms);
        let mut c_seq = t_seq.clone();
        c_seq.extend_from_slice(&p_seq);
        let mut c_chain_ids = vec![0u16; t_seq.len()];
        c_chain_ids.resize(c_seq.len(), 1u16);

        let mut cache = ChainMpnnCache::default();
        let mono_slice = EvalBackboneSlice {
            atoms: &t_atoms,
            raw_gaps: &[],
            chain_ids: None,
            target_len: t_atoms.len(),
            conditioning_residues: &t_seq,
            membrane_labels: None,
        };
        let complex_slice = EvalBackboneSlice {
            atoms: &c_atoms,
            raw_gaps: &[],
            chain_ids: Some(&c_chain_ids),
            target_len: t_atoms.len(),
            conditioning_residues: &c_seq,
            membrane_labels: None,
        };

        let mono_key = PreparedSliceKey::prepare(mono_slice).expect("mono key");
        let complex_key = PreparedSliceKey::prepare(complex_slice).expect("complex key");
        let out_mono = cache
            .get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
                slot: MpnnCacheSlot::Protein020,
                weights: w020,
                key: &mono_key,
                prepared: None,
            })
            .expect("mono eval");
        let out_complex = cache
            .get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
                slot: MpnnCacheSlot::Protein020,
                weights: w020,
                key: &complex_key,
                prepared: None,
            })
            .expect("complex eval");
        assert_eq!(out_mono.ddg_log_odds.len(), t_atoms.len());
        assert_eq!(out_complex.ddg_log_odds.len(), t_atoms.len());
        assert_eq!(cache.protein.entries.len(), 2);
        // Same target atoms with vs without partner context must produce distinct scores and cache entries.
        assert!(
            out_mono
                .ddg_log_odds
                .iter()
                .zip(&out_complex.ddg_log_odds)
                .any(|(a, b)| (a[0] - b[0]).abs() > 1e-6)
        );
        // Multi-chain entries MUST NOT match find_isolated_crop_plan for a single-chain sub-slice.
        let mut complex_only_cache = ModelBackboneCache::default();
        complex_only_cache
            .entries
            .push(cache.protein.entries.remove(1));
        assert!(
            complex_only_cache
                .find_isolated_crop_plan(mono_slice, &[])
                .is_none()
        );
    }

    #[test]
    fn tier1_cofactor_blind_atom_mask_respects_mixed_cofactor_shell_gate_and_experimental_holo_mode()
     {
        use pvault_core::types::{CofactorCode, Residue, StructureSource};

        let make_atom = |x: f32, y: f32, z: f32| pvault_3d::nerf::BackboneResidueAtoms {
            n: [x - 1.2, y, z],
            ca: [x, y, z],
            c: [x + 1.2, y, z],
            o: [x + 1.2, y + 1.2, z],
            cb: [x, y - 1.4, z],
        };
        let make_p3d = |atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
                        seq: &[Residue],
                        bound_cofactors: &[CofactorCode],
                        contacts: &[u16],
                        source: StructureSource| {
            let mut ctx = crate::tests::fixtures::build_synthetic_precomputed_3d(seq, atoms0, None);
            ctx.resolved_3d.structure_source = Some(source);
            ctx.resolved_3d.bound_cofactors = bound_cofactors.to_vec();
            ctx.resolved_3d.cofactor_contact_positions = contacts.to_vec();
            ctx
        };

        // Case A: Mixed `NAD + ZN` experimental holo template (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
        // Atoms 0..4 form a compact 4-ligand tetrahedral ZN shell (C, C, H, H within ~4.5 A),
        // while atoms 8 and 9 are a distant NAD organic pocket (`H` and `D` 40 A away).
        let atoms_a = vec![
            make_atom(0.0, 0.0, 0.0),  // 0: C (ZN shell)
            make_atom(3.8, 0.0, 0.0),  // 1: C (ZN shell)
            make_atom(1.9, 3.3, 0.0),  // 2: H (ZN shell)
            make_atom(1.9, 1.1, 3.1),  // 3: H (ZN shell)
            make_atom(15.0, 0.0, 0.0), // 4: A
            make_atom(18.5, 0.0, 0.0), // 5: A
            make_atom(22.0, 0.0, 0.0), // 6: A
            make_atom(25.5, 0.0, 0.0), // 7: A
            make_atom(40.0, 0.0, 0.0), // 8: H (distant NAD pocket contact)
            make_atom(44.0, 0.0, 0.0), // 9: D (distant NAD pocket contact)
        ];
        let seq_a = [
            Residue::C,
            Residue::C,
            Residue::H,
            Residue::H,
            Residue::A,
            Residue::A,
            Residue::A,
            Residue::A,
            Residue::H,
            Residue::D,
        ];
        let p3d_mixed = make_p3d(
            atoms_a,
            &seq_a,
            &[
                CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
                CofactorCode::from_ascii_trimmed("NAD").expect("NAD"),
            ],
            &[0, 1, 2, 3, 8, 9],
            StructureSource::WwPdb,
        );
        let mask_mixed = compute_cofactor_blind_atom_mask(&p3d_mixed);
        assert!(
            mask_mixed[0] && mask_mixed[1] && mask_mixed[2] && mask_mixed[3],
            "Compact ZN shell atoms 0..4 must be marked cofactor-blind: {mask_mixed:?}"
        );
        assert!(
            !mask_mixed[8] && !mask_mixed[9],
            "Distant NAD organic-pocket contacts (atoms 8, 9) must NOT be falsely marked as metal ligands: {mask_mixed:?}"
        );

        // Case B: Experimental `HEM` holo PDB with a speculative 3-ligand non-heme apo clique
        // (`H, H, D` at 30 A away from HEM) MUST disable speculative apo trilateration
        // (`INV-S3B-COFACTOR-STEREOCHEM-2`).
        let atoms_b = vec![
            make_atom(0.0, 0.0, 0.0),  // 0: A
            make_atom(3.8, 0.0, 0.0),  // 1: C (HEM axial ligand)
            make_atom(12.0, 0.0, 0.0), // 2: A
            make_atom(30.0, 0.0, 0.0), // 3: H (speculative apo clique)
            make_atom(33.5, 0.0, 0.0), // 4: H (speculative apo clique)
            make_atom(31.7, 3.0, 0.0), // 5: D (speculative apo clique)
        ];
        let seq_b = [
            Residue::A,
            Residue::C,
            Residue::A,
            Residue::H,
            Residue::H,
            Residue::D,
        ];
        let p3d_hem = make_p3d(
            atoms_b,
            &seq_b,
            &[CofactorCode::from_ascii_trimmed("HEM").expect("HEM")],
            &[1],
            StructureSource::WwPdb,
        );
        let mask_hem = compute_cofactor_blind_atom_mask(&p3d_hem);
        assert!(
            mask_hem[1],
            "HEM axial Cys1 must remain marked cofactor-blind: {mask_hem:?}"
        );
        assert!(
            !mask_hem[3] && !mask_hem[4] && !mask_hem[5],
            "Experimental HEM holo crystal must NOT run speculative apo trilateration on atoms 3..=5: {mask_hem:?}"
        );
    }

    #[test]
    fn cached_buried_core_atom_mask_exact_bijection_across_quality_modalities() {
        let seq = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL");
        // Compact 3-helix bundle so inner residues achieve HSE-up > 12 and DSSP Helix core.
        let mut atoms = make_helix_atoms(&seq);
        let base_len = seq.len();
        for (idx, atom) in atoms.iter_mut().enumerate() {
            if (18..34).contains(&idx) {
                *atom = translate_atom(*atom, [0.0, 5.5, -24.0]);
            } else if idx >= 34 {
                *atom = translate_atom(*atom, [5.5, 2.5, -48.0]);
            }
        }
        let mut plddt = vec![92u8; base_len];
        plddt[5] = 69; // below 70 -> excluded
        plddt[6] = 70; // exact boundary -> included if core+buried
        plddt[7] = u8::MAX; // unannotated sentinel -> included in is_globular_structured_at
        let p3d_afdb = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            Vec::new(),
            StructureSource::AlphaFold3,
            plddt,
        );
        let mut b_half = vec![40u8; base_len];
        b_half[10] = 240; // extreme mobile crystallographic outlier (B = 120 A^2, z > 3.5)
        let p3d_exp = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            Vec::new(),
            StructureSource::WwPdb,
            b_half,
        );
        let p3d_unann =
            make_p3d_from_atoms(&seq, atoms, Vec::new(), StructureSource::WwPdb, Vec::new());

        let mut cache = ChainMpnnCache::default();
        for (label, p3d) in [
            ("afdb", &p3d_afdb),
            ("exp_bfactor", &p3d_exp),
            ("unannotated", &p3d_unann),
        ] {
            let expected = build_buried_core_atom_mask(p3d);
            let actual = cache.buried_core_atom_mask(p3d);
            assert_eq!(
                actual, expected,
                "buried_core_atom_mask mismatch for modality {label}"
            );
        }
    }
}
