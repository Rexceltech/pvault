//! Single-Pass `PVVEP08` Dual-Tower Protein Landscape Cache, Generic Storage MSA/3D
//! Feature Extraction, and Construct Audit Fitness/Batch/DMS Scorer
//! (`pvault_audit::chain_eval::pvvep`, `INV-VEP-CALIBRATION-UNITS-1`,
//! `INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-NO-DUP-SEARCH-1`, `INV-V82-POE-FUSION-1`).

use super::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use crate::dto::{ConstructAuditQuery, ResolvedParentChain, canonical_f32_bits};
use pvault_3d::PerResidue3dQuality;
use pvault_3d::hse::{
    SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_conserved_surface_patch_onto_reliability,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{
    BaseIndel3dAtomGeom, build_base_indel_3d_geom, finalize_indel_3d_atom_sites,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::pvvep::{
    AuditIndelPolicy, IndelRegisterPolicy, MAX_VEP_SEQ_LEN, Pvvep07DecomposedVariantScore,
    Pvvep07ProteinInput, Pvvep07Scratch, Pvvep08FusedOutput, Pvvep08WeightsProof,
    Pvvep08WeightsView, fuse_pvvep08_towers, run_pvvep08_evo_forward, run_pvvep08_struct3d_forward,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy,
    score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy,
};
use pvault_core::epistasis::{
    BatchLeaderboardMeta, BatchOutlierKind, BatchRankingMode, BatchVariantStatus,
    ChromophoreTriadCheckMode, CompartmentRedoxRegime, ConstructBatchRankEntry,
    ConstructFitnessSummary, ConstructMutationEvent, DisulfideBreakSite, DisulfideRedoxState,
    DmsSingleMutantEntry, DmsWindowTarget, EffectClassStructuralGuards,
    ExplicitParentEditAlignment, FitnessSource, HoistedClusterEpistasisTable, Indel3dAtomSite,
    Indel3dContext, MIN_BATCH_CLADE_HOMOLOGY_PCT, MsaFusionContext, MutationalEffectClass,
    MutationalEffectClassInput, ParentAnchoredAxisScores, PottsSolvePolicy, PrimaryEditCandidate,
    PrimaryEditIndelKind, PrimaryEditSubStyle, PrimaryEditTracker, Residue3dSiteEntry,
    ScoredBatchEntrySpec, Site1dFlags, SiteFusionReliability, SiteTrackFrameSpan,
    UnscoredBatchEntrySpec, WindowedDmsReport, build_tm_helix_mask, clean_zero_f32,
    compute_cand_delta_mass_da_with_redox, compute_pairwise_indel_consistent_identity,
    count_distinct_broken_intrachain_disulfides_aligned, detect_batch_multi_mutant_mode,
    effective_dms_top_k, finalize_dms_redox_cys_note, finalize_dms_single_mutant_spectrum,
    min_batch_aligned_cols, monoisotopic_mass_da_for_residues,
    parse_labeled_construct_sequence_tolerant, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms, resolve_batch_site_annotation_with_chromophore,
    scored_batch_rank_entry, site_track_offset0_aligned, sort_and_rank_batch_entries,
    strip_non_homologous_terminal_cassette_detailed, unscored_batch_rank_entry,
    validate_batch_construct_seqs, validate_dms_window_span,
};
use pvault_core::types::{
    CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1, ConstructSpan1,
    FrameProjection, ModelAtom, PolymerGapRun, Residue, SeqId, canonicalize_polymer_gap_runs,
};
use pvault_query::dms_scoring::vep_features::{
    MAX_VEP_V4_POOL_ROWS, OwnedAnalyticalIndel3d, OwnedPvvepStruct3d, PrecomputedVepBackboneInput,
    VepPhyloMsaScratch, build_vep_struct_3d_from_precomputed_cluster_3d,
    extract_aa_agnostic_cofactor_pocket, summarize_evo_v5_from_staged_pool,
};
use pvault_query::reader::PrecomputedPrimarySearchHits;
use pvault_query::reader::epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, PooledEpistasisParams, StagedSequencePool,
    stage_pooled_sequence_msa_with_env_vaults,
};
use pvault_query::service::MappedPvvepModel;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AssemblyPartnerFilter, Pv3dAsm2OligomerContext,
    compute_pv3dasm2_oligomer_interface_mask_with_filter,
    resolve_pv3dasm2_oligomer_context_with_filter,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use std::sync::Arc;

/// Hard upper bound on cached [`PvvepProteinLandscape`] entries per chain
/// (`INV-VEP-LANDSCAPE-REUSE-1`).
const MAX_CACHED_LANDSCAPES: usize = 2;

/// Minimum aligned identity (`90.0%`) required for standalone `Pvvep3dOnly` scoring.
const MIN_VEP_3D_ONLY_IDENTITY_PCT: f32 = 90.0;

/// Minimum mature-cargo coverage (`75.0%`) required for standalone `Pvvep3dOnly` scoring.
const MIN_VEP_3D_ONLY_COVERAGE_FRAC: f32 = 0.75;

/// Terminal overhang length (`>= 30 aa`) trimmed symmetrically during explicit-parent glocal
/// `Pvvep3dOnly` sub-slicing.
const GLOCAL_OVERHANG_TRIM_LEN: usize = 30;

/// Minimum aligned overlap (`30 aa`) for restricting a multi-domain parent slice to a single
/// crystallized 3D domain.
const MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS: usize = 30;

/// Minimum length (`30 aa`, matching `INV-W11-CLEAVED-PDB-GUARD-4`) at which an unmodeled
/// terminal segment on a partial experimental PDB requires explicit AFDB low-`pLDDT < 70` or
/// `LowComplexityIdr` disorder corroboration before qualifying as `confirmed_terminal_overhang`
/// (`INV-AUDIT-OVERHANG-MASK-2`).
const UNCORROBORATED_PARTIAL_PDB_OVERHANG_CAP_AA: usize = 30;

/// Closed 1-byte `PVTOPO01` N-terminal cleaved sorting-leader taxonomy driving Construct Audit
/// Layer-2 intent-aware leader excision and provenance (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AuditPredictedLeaderKind {
    SecSpi = 1,
    Mtp = 2,
    Ctp = 3,
    Tat = 4,
    SecSpii = 5,
}

const _: () = assert!(core::mem::size_of::<AuditPredictedLeaderKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditPredictedLeaderKind>>() == 1);

impl AuditPredictedLeaderKind {
    #[inline]
    #[must_use]
    pub(crate) const fn site_tag(self) -> &'static str {
        match self {
            Self::SecSpi => "SP",
            Self::Mtp => "mTP",
            Self::Ctp => "cTP",
            Self::Tat => "Tat",
            Self::SecSpii => "SecSPII",
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn display_label(self) -> &'static str {
        match self {
            Self::SecSpi => "Sec/SPI signal peptide",
            Self::Mtp => "mitochondrial transit peptide (mTP)",
            Self::Ctp => "chloroplast transit peptide (cTP)",
            Self::Tat => "Tat export leader",
            Self::SecSpii => "Sec/SPII lipoprotein leader",
        }
    }
}

/// Validated cargo-frame N-terminal `PVTOPO01` cleaved leader `[1..=end_1based]`
/// (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AuditPredictedLeaderSpan {
    pub(crate) kind: AuditPredictedLeaderKind,
    pub(crate) end_1based: ConstructPos1,
}

impl AuditPredictedLeaderSpan {
    #[inline]
    #[must_use]
    pub(crate) const fn end0(self) -> usize {
        self.end_1based.get() as usize
    }
}

/// Closed outcome of classifying a deletion edit against a parent's predicted `PVTOPO01` cleaved
/// leader under `ConstructCompartmentIntent::Cytosolic` (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LeaderExcisionOutcome {
    NotApplicable,
    PureLeaderExcision {
        leader: AuditPredictedLeaderSpan,
    },
    LeaderPlusMatureRemainder {
        leader: AuditPredictedLeaderSpan,
        remainder_del_start: usize,
        remainder_del_end: usize,
    },
}

/// Classifies an N-terminal deletion edit `(del_start..del_end, ins_residues)` in reference cargo
/// coordinates against a predicted `PVTOPO01` leader strictly under `Cytosolic` intent
/// (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
///
/// Recognizes exact `del1-k` (`del_start == 0`), Met1-preserving recombinant strips `del2-k`
/// (`del_start == 1 && wt_residues[0] == Residue::M`), and non-Met `del1-k + ins M`, within
/// `±2 aa` cleavage tolerance (`del_end >= leader_end0.saturating_sub(2)`).
#[must_use]
pub(crate) fn classify_cytosolic_leader_excision(
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    predicted_leader: Option<AuditPredictedLeaderSpan>,
    wt_residues: &[Residue],
    del_start: usize,
    del_end: usize,
    ins_residues: &[Residue],
) -> LeaderExcisionOutcome {
    if intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
        return LeaderExcisionOutcome::NotApplicable;
    }
    let Some(leader) = predicted_leader else {
        return LeaderExcisionOutcome::NotApplicable;
    };
    let leader_end0 = leader.end0().min(wt_residues.len());
    if leader_end0 < 10 || leader_end0 >= wt_residues.len() {
        return LeaderExcisionOutcome::NotApplicable;
    }
    let is_nterm_del =
        del_start == 0 || (del_start == 1 && wt_residues.first() == Some(&Residue::M));
    let is_valid_ins = ins_residues.is_empty() || (del_start == 0 && ins_residues == [Residue::M]);
    if !is_nterm_del || !is_valid_ins || del_end <= del_start {
        return LeaderExcisionOutcome::NotApplicable;
    }
    let min_excise_end = leader_end0.saturating_sub(2);
    if del_end < min_excise_end {
        return LeaderExcisionOutcome::NotApplicable;
    }
    if del_end <= leader_end0 {
        LeaderExcisionOutcome::PureLeaderExcision { leader }
    } else {
        LeaderExcisionOutcome::LeaderPlusMatureRemainder {
            leader,
            remainder_del_start: leader_end0,
            remainder_del_end: del_end,
        }
    }
}

/// Maximum N-terminal explicit-parent truncation offset (`<= 100 aa`) that can correspond to a
/// predicted `PVTOPO01` cleaved sorting leader (`SP` / `mTP` / `cTP` / `Tat` / `SecSPII`).
pub(crate) const STAGE2_MAX_LEADER_TRUNCATION_AA: usize = 100;

/// Returns `Some(leader.end0())` iff `p_lo` is a genuine N-terminal excised sorting-leader
/// truncation (`0 < p_lo <= STAGE2_MAX_LEADER_TRUNCATION_AA` and
/// `p_lo >= leader.end0().saturating_sub(2)`). Enforces the `<= 100 aa` upper bound so
/// C-terminal domain extracts (`p_lo > 100`) from leader-bearing parents never misfire as
/// excised leaders (`INV-PR3-PARENT-EXACT-DIFF-5`).
#[must_use]
#[inline]
pub(crate) fn stage2_excised_leader_end0(
    p_lo: usize,
    parent_leader: Option<AuditPredictedLeaderSpan>,
) -> Option<usize> {
    parent_leader
        .map(AuditPredictedLeaderSpan::end0)
        .filter(|&le| {
            p_lo > 0 && p_lo <= STAGE2_MAX_LEADER_TRUNCATION_AA && p_lo >= le.saturating_sub(2)
        })
}

/// Cohesive inputs for constructing the audit-verified `confirmed_terminal_overhang` mask in
/// reference cargo coordinates (`INV-AUDIT-OVERHANG-MASK-2`).
pub(crate) struct OverhangMaskBuildInput<'a> {
    pub(crate) cargo_len: usize,
    pub(crate) cargo_offset0: usize,
    /// Expressed-frame structured-3D mask (`true` iff covered by an admitted experimental domain
    /// OR an admitted AFDB domain with `pLDDT >= 70`).
    pub(crate) structured_3d_mask: &'a [bool],
    /// Expressed-frame AFDB low-`pLDDT < 70` mask (`true` iff covered by AFDB `pLDDT < 70` and
    /// NOT covered by an experimental domain).
    pub(crate) afdb_low_plddt_mask: &'a [bool],
    /// Mapped Pfam `.pdom` spans in expressed coordinates (`cargo_offset0 == 0` for cargo frame).
    pub(crate) pfam_spans_expressed: &'a [ConstructSpan1],
    /// `TransmembraneHelix` spans in expressed coordinates.
    pub(crate) tm_spans_expressed: &'a [ConstructSpan1],
    /// `true` iff the chain is an outer-membrane β-barrel (`BetaOmp`); fails closed to all `false`.
    pub(crate) has_beta_omp: bool,
    /// `LowComplexityIdr` spans in expressed coordinates (corroborating `>= 30 aa` PDB tails).
    pub(crate) idr_spans_expressed: &'a [ConstructSpan1],
    /// Validated N-terminal `PVTOPO01` sorting leader in cargo coordinates (masked `false` so
    /// leaders are governed exclusively by intent-aware excision).
    pub(crate) predicted_leader: Option<AuditPredictedLeaderSpan>,
}

/// Construct Audit Layer-2 indel context carrying the parent's predicted `PVTOPO01` cleaved leader
/// and audit-verified `confirmed_terminal_overhang` mask (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`,
/// `INV-AUDIT-OVERHANG-MASK-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AuditIndelLayer2Context {
    pub(crate) predicted_leader: Option<AuditPredictedLeaderSpan>,
    pub(crate) confirmed_terminal_overhang: Vec<bool>,
}

impl AuditIndelLayer2Context {
    #[inline]
    #[must_use]
    pub(crate) fn overhang_slice_for_len(&self, expected_len: usize) -> Option<&[bool]> {
        (self.confirmed_terminal_overhang.len() == expected_len
            && self.confirmed_terminal_overhang.iter().any(|&b| b))
        .then_some(self.confirmed_terminal_overhang.as_slice())
    }

    /// Derives the per-residue `confirmed_terminal_overhang` mask in reference cargo coordinates
    /// strictly gated on `3d_authority && no_pfam_domain && no_tm_helix && no_structured_3d &&
    /// no_sorting_leader`, applying the conservative `>= 30 aa` uncorroborated partial-PDB guard
    /// (`INV-AUDIT-OVERHANG-MASK-2`).
    #[must_use]
    pub(crate) fn build(inp: &OverhangMaskBuildInput<'_>) -> Self {
        let len = inp.cargo_len;
        let cargo_end0 = inp
            .cargo_offset0
            .saturating_add(len)
            .min(inp.structured_3d_mask.len());
        let cargo_has_3d = inp
            .structured_3d_mask
            .get(inp.cargo_offset0..cargo_end0)
            .is_some_and(|s| s.iter().any(|&b| b));
        if len == 0 || inp.has_beta_omp || !cargo_has_3d {
            return Self {
                predicted_leader: inp.predicted_leader,
                confirmed_terminal_overhang: vec![false; len],
            };
        }
        let mut mask = vec![true; len];
        let mut corroborated_idr = vec![false; len];

        for i in 0..len {
            let exp0 = inp.cargo_offset0.saturating_add(i);
            if inp.structured_3d_mask.get(exp0).copied().unwrap_or(false) {
                mask[i] = false;
            }
            if inp.afdb_low_plddt_mask.get(exp0).copied().unwrap_or(false) {
                corroborated_idr[i] = true;
            }
        }
        let clear_expressed_spans = |spans: &[ConstructSpan1], target: &mut [bool], val: bool| {
            for &sp in spans {
                let s0 = usize::from(sp.start_1based().saturating_sub(1));
                let e0 = usize::from(sp.end_1based());
                let lo = s0.saturating_sub(inp.cargo_offset0).min(len);
                let hi = e0.saturating_sub(inp.cargo_offset0).min(len);
                for slot in &mut target[lo..hi] {
                    *slot = val;
                }
            }
        };
        clear_expressed_spans(inp.pfam_spans_expressed, &mut mask, false);
        clear_expressed_spans(inp.tm_spans_expressed, &mut mask, false);
        clear_expressed_spans(inp.idr_spans_expressed, &mut corroborated_idr, true);

        if let Some(leader) = inp.predicted_leader {
            let leader_end0 = leader.end0().min(len);
            for slot in &mut mask[..leader_end0] {
                *slot = false;
            }
        }

        // Restrict strictly to the contiguous N-terminal prefix `[0..n_run)` and C-terminal
        // suffix `[c_start..len)` — internal unmodeled loops/stalks (e.g., TfR1 89..121 between
        // TM 68..88 and PDB 122..760) can never qualify as confirmed terminal overhangs.
        let mut n_run = 0usize;
        while n_run < len && mask[n_run] {
            n_run += 1;
        }
        let mut c_start = len;
        while c_start > n_run && mask[c_start - 1] {
            c_start -= 1;
        }
        for slot in &mut mask[n_run..c_start] {
            *slot = false;
        }

        // Conservative partial-PDB guard (`>= 30 aa` unmodeled terminal segment lacking both
        // AFDB low-pLDDT < 70 and 1D IDR corroboration fails closed to `false` from the first
        // uncorroborated residue inward so the overhang remains a contiguous terminal prefix/suffix).
        if n_run >= UNCORROBORATED_PARTIAL_PDB_OVERHANG_CAP_AA {
            let mut keep_n = 0usize;
            while keep_n < n_run && corroborated_idr[keep_n] {
                keep_n += 1;
            }
            for slot in &mut mask[keep_n..n_run] {
                *slot = false;
            }
        }
        if len.saturating_sub(c_start) >= UNCORROBORATED_PARTIAL_PDB_OVERHANG_CAP_AA {
            let mut keep_c = len;
            while keep_c > c_start && corroborated_idr[keep_c - 1] {
                keep_c -= 1;
            }
            for slot in &mut mask[c_start..keep_c] {
                *slot = false;
            }
        }

        Self {
            predicted_leader: inp.predicted_leader,
            confirmed_terminal_overhang: mask,
        }
    }
}

/// Minimum batch pairwise identity (`90.0%`) for contextual (non-explicit-parent) batches to stay
/// in `ParentAnchored` mode instead of routing to clade-level `DivergentOrtholog`.
const MIN_CONTEXTUAL_BATCH_PARENT_ID_PCT: f32 = 90.0;

#[inline]
const fn mix_splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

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

    fn write_residues(&mut self, residues: &[Residue]) {
        self.write_u64(residues.len() as u64);
        for &r in residues {
            self.write_u64(u64::from(r.as_u8()));
        }
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        (self.lo, self.hi)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct BackboneIdentityKey {
    atom_len: u32,
    gap_run_count: u16,
    _pad: u16,
    hash_lo: u64,
    hash_hi: u64,
}

impl BackboneIdentityKey {
    fn from_atoms_and_gaps(atoms: &[BackboneResidueAtoms], canon_gaps: &[PolymerGapRun]) -> Self {
        let mut h = Digest128::new(0x5645_5035_4242_0001);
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

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct IndelGeomCacheKey {
    backbone: BackboneIdentityKey,
    seq_hash_lo: u64,
    seq_hash_hi: u64,
}

impl IndelGeomCacheKey {
    fn from_p3d(p3d: &PrecomputedCluster3d) -> Self {
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let backbone = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let mut h = Digest128::new(0x494e_4445_4c33_0002);
        h.write_residues(p3d.active_3d_residues());
        let (seq_hash_lo, seq_hash_hi) = h.finish();
        Self {
            backbone,
            seq_hash_lo,
            seq_hash_hi,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct OligomerCtxCacheKey {
    backbone: BackboneIdentityKey,
    p3d_chain_id_tag: u64,
    inline_oligomer_hash_lo: u64,
    inline_oligomer_hash_hi: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct AtomReliabilityCacheKey {
    indel: IndelGeomCacheKey,
    cb_hash_lo: u64,
    cb_hash_hi: u64,
    qual_hash_lo: u64,
    qual_hash_hi: u64,
    p3d_chain_id_tag: u64,
    inline_oligomer_hash_lo: u64,
    inline_oligomer_hash_hi: u64,
}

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
            PerResidue3dQuality::Unannotated => q_h.write_u64(0),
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
            p3d.p3d_chain_id().map_or(0, |cid| u64::from(cid.get()) + 1)
        } else {
            0
        };
        let (inline_oligomer_hash_lo, inline_oligomer_hash_hi) = p3d.inline_oligomer_hash();
        Self {
            indel,
            cb_hash_lo,
            cb_hash_hi,
            qual_hash_lo,
            qual_hash_hi,
            p3d_chain_id_tag,
            inline_oligomer_hash_lo,
            inline_oligomer_hash_hi,
        }
    }
}

#[inline]
fn write_f32_pair(h: &mut Digest128, a: f32, b: f32) {
    h.write_u64(u64::from(canonical_f32_bits(a)) | (u64::from(canonical_f32_bits(b)) << 32));
}

#[inline]
fn write_indel_reg_policy(h: &mut Digest128, policy: IndelRegisterPolicy) {
    match policy {
        IndelRegisterPolicy::BoltzmannMarginalized { half_window, beta } => {
            h.write_u64(u64::from(half_window));
            let beta_bits = if beta == 0.0_f64 {
                0_u64
            } else if beta.is_nan() {
                f64::NAN.to_bits()
            } else {
                beta.to_bits()
            };
            h.write_u64(beta_bits);
        }
    }
}

/// Content-addressed zero-allocation 128-bit identity hash over a validated [`Pvvep08WeightsProof`]
/// (`payload_sha256`, flags, and all fusion/indel/calibration hyperparameters) so distinct models
/// (`C1` vs `C2`, re-calibrated temperatures, or atomically replaced checkpoints) never collide in
/// [`ChainVepCache`].
fn hash_vep_model_proof(proof: &Pvvep08WeightsProof) -> (u64, u64) {
    let mut h = Digest128::new(0x5056_5645_504D_0008);
    h.write_bytes(&proof.payload_sha256());
    let cfg = proof.config();
    let f = cfg.fusion;
    h.write_u64(8);
    h.write_u64(u64::from(cfg.flags.bits()));
    h.write_u64(u64::from(f.fusion_mode.as_u8()) | (u64::from(f.indel_phys_mode.as_u8()) << 8));
    write_indel_reg_policy(&mut h, f.indel_reg_policy);
    write_f32_pair(&mut h, f.rms_eps, f.rms_min_scale);
    write_f32_pair(&mut h, f.fusion_indel_phys3d_alpha, f.s3d_potts_temp);
    write_f32_pair(&mut h, f.evo_potts_temp, 0.0_f32);
    h.finish()
}

/// Closed 1-byte MSA pooling scope passed into [`PvvepMsaStageCtx`] and [`LandscapeCacheKey`]
/// (`INV-F2-EXPLICIT-CLUSTER-PIN-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum MsaPoolScope {
    /// Strictly single-cluster MSA restricted to the explicitly pinned `ClusterId`
    /// (`max_clusters = 1`, cluster-scoped `RoaringBitmap`, `Pass1Only`, `NativeLengthBoundsOnly`,
    /// zero `env_vaults`).
    PinnedSingleCluster = 1,
    /// Default 5-shell multi-cluster `PVVEP08` pooling matching `EvoTower` training distribution.
    #[default]
    MultiClusterPooled = 2,
}

const _: () = assert!(core::mem::size_of::<MsaPoolScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MsaPoolScope>>() == 1);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct LandscapeCacheKey {
    ref_len: u32,
    crop_start: u32,
    orig_len: u32,
    ref_hash_lo: u64,
    ref_hash_hi: u64,
    p3d_key: Option<AtomReliabilityCacheKey>,
    cluster_id_tag: u64,
    pool_scope: MsaPoolScope,
    pass2_policy: EpistasisPoolPass2Policy,
    pinned_seq_id: Option<SeqId>,
    allow_msa: bool,
    allow_3d: bool,
    model_hash_lo: u64,
    model_hash_hi: u64,
}

impl LandscapeCacheKey {
    fn build<S: VaultStorage>(
        req: &PvvepLandscapeRequest<'_, S>,
        has_p3d_reader: bool,
        cluster_id: Option<ClusterId>,
        model_proof: &Pvvep08WeightsProof,
    ) -> Self {
        let mut h = Digest128::new(0x5056_5645_5035_0007);
        h.write_residues(req.ref_residues);
        let (ref_hash_lo, ref_hash_hi) = h.finish();
        let (model_hash_lo, model_hash_hi) = hash_vep_model_proof(model_proof);
        let orig_len = if req.orig_len == 0 {
            req.ref_residues.len()
        } else {
            req.orig_len
        };
        Self {
            ref_len: u32::try_from(req.ref_residues.len()).unwrap_or(u32::MAX),
            crop_start: u32::try_from(req.crop_start).unwrap_or(u32::MAX),
            orig_len: u32::try_from(orig_len).unwrap_or(u32::MAX),
            ref_hash_lo,
            ref_hash_hi,
            p3d_key: req
                .p3d
                .map(|p| AtomReliabilityCacheKey::from_p3d(p, has_p3d_reader)),
            cluster_id_tag: cluster_id.map_or(0, |c| u64::from(c.get()) + 1),
            pool_scope: req
                .msa_ctx
                .map_or(MsaPoolScope::MultiClusterPooled, |c| c.pool_scope),
            pass2_policy: req
                .msa_ctx
                .map_or(EpistasisPoolPass2Policy::FullAdaptive, |c| c.pass2_policy),
            pinned_seq_id: req.msa_ctx.and_then(|c| c.pinned_seq_id),
            allow_msa: req.allow_msa,
            allow_3d: req.allow_3d,
            model_hash_lo,
            model_hash_hi,
        }
    }
}

struct DualTowerWindowSpec<'a> {
    ref_residues: &'a [Residue],
    crop_start: usize,
    orig_len: usize,
    staged_pool: Option<&'a StagedSequencePool<'a>>,
    pool_scope: MsaPoolScope,
}

fn resolve_landscape_evo_provenance(
    run_evo: bool,
    seq_len: usize,
    evo_bundle_opt: Option<&pvault_query::dms_scoring::vep_features::EvoV5FeatureBundle>,
    staged_pool: Option<&StagedSequencePool<'_>>,
    pool_scope: MsaPoolScope,
) -> (f32, Option<u32>, Vec<bool>, crate::dto::MsaSourceKind) {
    if !run_evo {
        return (1.0, None, Vec::new(), crate::dto::MsaSourceKind::None);
    }
    let neff = evo_bundle_opt.map_or(1.0, |b| b.n_eff_full.max(1.0));
    let msa_pool_rows = staged_pool
        .map(|p| u32::try_from(p.msa_view().n_rows).unwrap_or(u32::MAX))
        .filter(|&n| n > 0);
    let msa_col_covered =
        evo_bundle_opt.map_or_else(|| vec![false; seq_len], |b| b.has_msa_col.clone());
    let msa_source = if pool_scope == MsaPoolScope::PinnedSingleCluster {
        crate::dto::MsaSourceKind::PinnedCluster
    } else if staged_pool.is_some_and(|p| p.pooled_cluster_count() > 1) {
        crate::dto::MsaSourceKind::PooledMultiCluster
    } else {
        crate::dto::MsaSourceKind::SingleCluster
    };
    (neff, msa_pool_rows, msa_col_covered, msa_source)
}

/// Reusable single-pass neural `PVVEP08` mutational landscape for one parent protein
/// (`INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-CALIBRATION-UNITS-1`).
pub(crate) struct PvvepProteinLandscape {
    pub(crate) ref_residues: Vec<Residue>,
    pub(crate) wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
    pub(crate) fused: Box<Pvvep08FusedOutput>,
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    pub(crate) struct3d_col_covered: Vec<bool>,
    pub(crate) msa_col_covered: Vec<bool>,
    pub(crate) analytical_3d: Option<OwnedAnalyticalIndel3d>,
    pub(crate) gnm_dynamics_f16: Option<Vec<u16>>,
    pub(crate) gnm_valid_components: u16,
    pub(crate) gnm_max_component_size: u16,
    pub(crate) cofactor_blind_atom_mask: Vec<bool>,
    pub(crate) template_mismatch_atom_mask: Vec<bool>,
    pub(crate) fitness_source: FitnessSource,
    pub(crate) vep_model_label: String,
    pub(crate) neff: f32,
    pub(crate) msa_pool_rows: Option<u32>,
    pub(crate) msa_source: crate::dto::MsaSourceKind,
}

/// Safety-adjusted substitution scoring result produced from a [`PvvepProteinLandscape`].
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct LandscapeSubScore {
    pub(crate) delta_e_indep: f32,
    pub(crate) delta_e_epistatic: f32,
    pub(crate) delta_e_epi_struct3d: Option<f32>,
    pub(crate) delta_e_epi_evo: Option<f32>,
    pub(crate) delta_e_total: f32,
    pub(crate) evo_indep_nats: Option<f32>,
    pub(crate) evo_total_nats: Option<f32>,
    pub(crate) struct3d_delta_e: Option<f32>,
    pub(crate) has_template_mismatch_abstained: bool,
}

impl PvvepProteinLandscape {
    #[inline]
    #[must_use]
    pub(crate) fn seq_len(&self) -> usize {
        self.ref_residues.len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_evo(&self) -> bool {
        matches!(
            self.fitness_source,
            FitnessSource::PvvepDual3dEvo | FitnessSource::PvvepEvoOnly
        )
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_3d(&self) -> bool {
        matches!(
            self.fitness_source,
            FitnessSource::PvvepDual3dEvo | FitnessSource::Pvvep3dOnly
        )
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_template_mismatch(&self, pos0: usize) -> bool {
        self.ref_to_atom
            .get(pos0)
            .copied()
            .flatten()
            .is_some_and(|a| {
                self.template_mismatch_atom_mask
                    .get(a)
                    .copied()
                    .unwrap_or(false)
            })
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_cofactor_blind(&self, pos0: usize) -> bool {
        self.ref_to_atom
            .get(pos0)
            .copied()
            .flatten()
            .is_some_and(|a| {
                self.cofactor_blind_atom_mask
                    .get(a)
                    .copied()
                    .unwrap_or(false)
            })
    }

    /// Returns `true` iff `pos0` is mapped on a primary 3D template under `PvvepDual3dEvo` whose
    /// physical 3D confidence weight `c_3d[pos0]` is zero/non-positive (e.g., `AlphaFoldDB` IDR
    /// `pLDDT <= 40.0`), matching WASM `vep_batch_dms.rs` and `vep_optimize.rs`
    /// (`INV-V82-POE-FUSION-1`).
    #[inline]
    #[must_use]
    pub(crate) fn is_site_primary_zero_c3d_dual(&self, pos0: usize) -> bool {
        self.fitness_source == FitnessSource::PvvepDual3dEvo
            && self.ref_to_atom.get(pos0).copied().flatten().is_some()
            && !self
                .fused
                .c_3d
                .get(pos0)
                .copied()
                .is_some_and(|w| w.is_finite() && w > 0.0)
    }

    #[inline]
    #[must_use]
    fn is_site_unmodeled_3d(&self, pos0: usize) -> bool {
        self.has_3d()
            && (!self.is_site_covered_by_3d(pos0) || self.is_site_primary_zero_c3d_dual(pos0))
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_covered_by_msa(&self, pos0: usize) -> bool {
        self.has_evo() && self.msa_col_covered.get(pos0).copied().unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_covered_by_3d(&self, pos0: usize) -> bool {
        self.has_3d()
            && self.ref_to_atom.get(pos0).copied().flatten().is_some()
            && self.struct3d_col_covered.get(pos0).copied().unwrap_or(true)
    }

    #[inline]
    fn f64_to_clean_f32(v: f64) -> f32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "finite VEP log-odds scores in bits/nats fit in f32 without overflow"
        )]
        let narrow = v as f32;
        clean_zero_f32(narrow)
    }

    fn eval_raw_substitution_score(
        &self,
        mutations: &[(usize, u8)],
    ) -> Pvvep07DecomposedVariantScore {
        self.fused.score_substitutions_decomposed_with_masks(
            &self.wt_aa,
            mutations,
            self.has_3d()
                .then_some(self.struct3d_col_covered.as_slice()),
            self.has_evo().then_some(self.msa_col_covered.as_slice()),
        )
    }

    /// Returns `true` iff single-site substitution scoring at `pos0` has at least one unmasked
    /// authoritative modality (`MSA` or unmismatched `3D`), staying in `1:1` lockstep with
    /// [`Self::score_substitutions`].
    #[inline]
    #[must_use]
    pub(crate) fn can_score_site(&self, pos0: usize) -> bool {
        if self.is_site_template_mismatch(pos0) {
            self.has_evo() && self.is_site_covered_by_msa(pos0)
        } else {
            self.is_site_covered_by_msa(pos0) || self.is_site_covered_by_3d(pos0)
        }
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with exact wire-unit calibration
    /// and cofactor-blind / template-mismatch safety masks (`INV-VEP-CALIBRATION-UNITS-1`).
    #[must_use]
    pub(crate) fn score_substitutions(
        &self,
        mutations: &[(usize, u8)],
    ) -> Option<LandscapeSubScore> {
        if mutations.is_empty() {
            return Some(LandscapeSubScore {
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_epi_struct3d: None,
                delta_e_epi_evo: None,
                delta_e_total: 0.0,
                evo_indep_nats: self.has_evo().then_some(0.0),
                evo_total_nats: self.has_evo().then_some(0.0),
                struct3d_delta_e: self.has_3d().then_some(0.0),
                has_template_mismatch_abstained: false,
            });
        }
        let is_multi_mutant = mutations.len() >= 2;

        let mut any_template_mismatch = false;
        let mut any_cofactor_blind = false;
        let mut unmodeled_3d_count = 0usize;
        let mut covered_msa_count = 0usize;
        let mut covered_3d_count = 0usize;
        for &(pos, alt) in mutations {
            if pos >= self.wt_aa.len() || alt >= 20 || self.wt_aa[pos] >= 20 {
                return None;
            }
            any_template_mismatch |= self.is_site_template_mismatch(pos);
            any_cofactor_blind |= self.is_site_cofactor_blind(pos);
            if self.is_site_unmodeled_3d(pos) {
                unmodeled_3d_count += 1;
            }
            if self.is_site_covered_by_msa(pos) {
                covered_msa_count += 1;
            }
            if self.is_site_covered_by_3d(pos) {
                covered_3d_count += 1;
            }
        }
        // Epistemic abstention: never fabricate neural scores when zero mutated sites are covered
        // by either MSA homologs or 3D structure coordinates (`INV-SCI-EXTERNAL-ORACLE-1`).
        if covered_msa_count == 0 && covered_3d_count == 0 {
            return None;
        }

        let raw = self.eval_raw_substitution_score(mutations);
        if !raw.delta_e_total_nats.is_finite() {
            return None;
        }

        if any_template_mismatch {
            return self.score_template_mismatch_fallback(&raw, covered_msa_count, is_multi_mutant);
        }

        let all_sites_unmodeled_3d = self.has_3d() && unmodeled_3d_count == mutations.len();
        let struct3d_nats = if all_sites_unmodeled_3d {
            None
        } else {
            raw.struct3d_total_nats
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32)
        };
        let delta_e_indep = Self::f64_to_clean_f32(raw.delta_e_indep_nats);
        let delta_e_epistatic = Self::f64_to_clean_f32(raw.delta_e_epistatic_nats);
        let delta_e_total = Self::f64_to_clean_f32(raw.delta_e_total_nats);
        let has_active_evo =
            self.has_evo() && covered_msa_count > 0 && raw.evo_total_nats.is_some();
        let delta_e_epi_struct3d = (is_multi_mutant
            && self.has_3d()
            && !all_sites_unmodeled_3d
            && raw.delta_e_epi_struct3d_nats.is_finite())
        .then(|| Self::f64_to_clean_f32(raw.delta_e_epi_struct3d_nats));
        let delta_e_epi_evo =
            (is_multi_mutant && has_active_evo && raw.delta_e_epi_evo_nats.is_finite())
                .then(|| Self::f64_to_clean_f32(raw.delta_e_epi_evo_nats));
        let mut score = LandscapeSubScore {
            delta_e_indep,
            delta_e_epistatic,
            delta_e_epi_struct3d,
            delta_e_epi_evo,
            delta_e_total,
            evo_indep_nats: raw
                .evo_indep_nats
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32),
            evo_total_nats: raw
                .evo_total_nats
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32),
            struct3d_delta_e: struct3d_nats,
            has_template_mismatch_abstained: false,
        };
        if any_cofactor_blind {
            Self::clamp_cofactor_blind_scores(has_active_evo, is_multi_mutant, &raw, &mut score);
        }

        Some(score)
    }

    fn score_template_mismatch_fallback(
        &self,
        raw: &Pvvep07DecomposedVariantScore,
        covered_msa_count: usize,
        is_multi_mutant: bool,
    ) -> Option<LandscapeSubScore> {
        if !self.has_evo() || covered_msa_count == 0 {
            return None;
        }
        let evo_indep = raw.evo_indep_nats.filter(|v| v.is_finite())?;
        let evo_tot = raw.evo_total_nats.filter(|v| v.is_finite())?;
        let evo_epi = Self::f64_to_clean_f32(evo_tot - evo_indep);
        Some(LandscapeSubScore {
            delta_e_indep: Self::f64_to_clean_f32(evo_indep),
            delta_e_epistatic: evo_epi,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: is_multi_mutant.then_some(evo_epi),
            delta_e_total: Self::f64_to_clean_f32(evo_tot),
            evo_indep_nats: Some(Self::f64_to_clean_f32(evo_indep)),
            evo_total_nats: Some(Self::f64_to_clean_f32(evo_tot)),
            struct3d_delta_e: None,
            has_template_mismatch_abstained: true,
        })
    }

    fn clamp_cofactor_blind_scores(
        has_evo: bool,
        is_multi_mutant: bool,
        raw: &Pvvep07DecomposedVariantScore,
        score: &mut LandscapeSubScore,
    ) {
        if let Some(s3) = score.struct3d_delta_e.as_mut()
            && *s3 > 0.0
        {
            *s3 = 0.0;
        }
        if !has_evo && score.delta_e_total > 0.0 {
            score.delta_e_total = 0.0;
            score.delta_e_indep = score.delta_e_indep.min(0.0);
            score.delta_e_epistatic = 0.0;
            score.delta_e_epi_struct3d = is_multi_mutant.then_some(0.0);
            score.delta_e_epi_evo = None;
        } else if let (Some(evo_indep), Some(evo_tot)) = (raw.evo_indep_nats, raw.evo_total_nats)
            && f64::from(score.delta_e_total) > evo_tot
        {
            let evo_epi = Self::f64_to_clean_f32(evo_tot - evo_indep);
            score.delta_e_indep = Self::f64_to_clean_f32(evo_indep);
            score.delta_e_epistatic = evo_epi;
            score.delta_e_epi_struct3d = None;
            score.delta_e_epi_evo = is_multi_mutant.then_some(evo_epi);
            score.delta_e_total = Self::f64_to_clean_f32(evo_tot);
        }
    }

    /// Evaluates an arbitrary in-frame deletion, insertion, truncation, or mixed indel via
    /// `PVVEP08` `UnifiedMdi` in canonical wire bits (`INV-VEP-CALIBRATION-UNITS-1`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn score_indel_bits(&self, query_residues: &[Residue]) -> Option<f32> {
        self.score_indel_bits_with_span(query_residues, None)
    }

    /// Evaluates a single contiguous indel edit `(del_start..del_end, ins_residues)` in 0-based
    /// cargo coordinates in canonical wire bits (`INV-VEP-CALIBRATION-UNITS-1`,
    /// `INV-V60-UNIFIED-SCALE-1`, `INV-V60-AUDIT-INDEL-4`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn score_indel_span_bits(
        &self,
        del_start: usize,
        del_end: usize,
        ins_residues: &[Residue],
    ) -> Option<f32> {
        self.score_indel_span_bits_with_policy(
            del_start,
            del_end,
            ins_residues,
            AuditIndelPolicy::NONE,
        )
    }

    /// Evaluates a single contiguous indel edit with an opt-in Layer-2 [`AuditIndelPolicy`] in
    /// canonical wire bits (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`, `INV-AUDIT-OVERHANG-MATH-3`).
    #[must_use]
    pub(crate) fn score_indel_span_bits_with_policy(
        &self,
        del_start: usize,
        del_end: usize,
        ins_residues: &[Residue],
        audit_policy: AuditIndelPolicy<'_>,
    ) -> Option<f32> {
        let ds0 = del_start.min(self.wt_ascii.len());
        let de0 = del_end.max(ds0).min(self.wt_ascii.len());
        let del_len = de0.saturating_sub(ds0);
        let ins_len = ins_residues.len();
        if del_len == 0 && ins_len == 0 {
            return Some(0.0);
        }
        let ins_ascii: Vec<u8> = ins_residues.iter().map(|r| r.to_char() as u8).collect();
        let bundle = self
            .analytical_3d
            .as_ref()
            .map(OwnedAnalyticalIndel3d::as_bundle);
        let score_nats = score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy(
            &self.fused,
            &self.wt_aa,
            (ds0, de0),
            &ins_ascii,
            bundle.as_ref().map(|b| (self.ref_residues.as_slice(), b)),
            audit_policy,
        );
        if !score_nats.is_finite() {
            return None;
        }
        Some(Self::f64_to_clean_f32(score_nats))
    }

    /// Evaluates an arbitrary sequence edit (single or multi-edit substitutions, deletions, and
    /// insertions) with an opt-in Layer-2 [`AuditIndelPolicy`] in canonical wire bits
    /// (`INV-V83-MULTIEDIT-GOTOH-1`, `INV-AUDIT-OVERHANG-MATH-3`).
    #[must_use]
    pub(crate) fn score_sequence_edit_bits_with_policy(
        &self,
        query_residues: &[Residue],
        audit_policy: AuditIndelPolicy<'_>,
    ) -> Option<f32> {
        if query_residues.is_empty() {
            return None;
        }
        if query_residues == self.ref_residues.as_slice() {
            return Some(0.0);
        }
        let mut_ascii: Vec<u8> = query_residues.iter().map(|r| r.to_char() as u8).collect();
        let bundle = self
            .analytical_3d
            .as_ref()
            .map(OwnedAnalyticalIndel3d::as_bundle);
        let score_nats = score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy(
            &self.fused,
            &self.wt_aa,
            &mut_ascii,
            bundle.as_ref().map(|b| (self.ref_residues.as_slice(), b)),
            audit_policy,
        );
        if !score_nats.is_finite() {
            return None;
        }
        Some(Self::f64_to_clean_f32(score_nats))
    }

    /// Evaluates an indel edit with an optional explicit 0-based `(del_start, del_end, ins_end)`
    /// span in cargo coordinates, preserving exact flank-homologous deletion spans without
    /// prefix/suffix byte re-alignment (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`).
    /// When `explicit_span` is `None`, routes through the canonical multi-edit Gotoh sequence
    /// scorer (`INV-V83-MULTIEDIT-GOTOH-1`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn score_indel_bits_with_span(
        &self,
        query_residues: &[Residue],
        explicit_span: Option<(usize, usize, usize)>,
    ) -> Option<f32> {
        if query_residues.is_empty() {
            return None;
        }
        let Some((ds, de, ie)) = explicit_span else {
            return self
                .score_sequence_edit_bits_with_policy(query_residues, AuditIndelPolicy::NONE);
        };
        let ds0 = ds.min(self.wt_ascii.len());
        let de0 = de.max(ds0).min(self.wt_ascii.len());
        let ie0 = ie.max(ds0).min(query_residues.len());
        let ins_slice = &query_residues[ds0..ie0];
        self.score_indel_span_bits_with_policy(ds0, de0, ins_slice, AuditIndelPolicy::NONE)
    }
}

/// Generic `S: VaultStorage` MSA staging context passed into [`ChainVepCache::get_or_build_landscape`]
/// so `AuditSvc<S>` never depends on `LocalMmapStorage` or `DmsVaultBundle`
/// (`INV-VEP-NO-DUP-SEARCH-1`).
pub(crate) struct PvvepMsaStageCtx<'a, S: VaultStorage> {
    pub(crate) reader: &'a VaultReader<S>,
    pub(crate) env_vaults: &'a [Arc<VaultReader<S>>],
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) filtered_seqs: Option<std::borrow::Cow<'a, roaring::RoaringBitmap>>,
    pub(crate) pinned_seq_id: Option<SeqId>,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
    pub(crate) pool_scope: MsaPoolScope,
}

impl<'a, S: VaultStorage> PvvepMsaStageCtx<'a, S> {
    /// Builds a `RoaringBitmap` strictly restricted to `primary_cid`'s `seq_id_range()` intersected
    /// with any caller `filtered_seqs` / `universe_mask`, failing closed to `None` when the cluster
    /// is missing or the intersection is empty (`INV-F2-EXPLICIT-CLUSTER-PIN-1`).
    #[must_use]
    pub(crate) fn build_pinned_cluster_bitmap(
        reader: &VaultReader<S>,
        primary_cid: ClusterId,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
    ) -> Option<roaring::RoaringBitmap> {
        let meta = reader.index_view().cluster_meta(primary_cid)?;
        let range = meta.seq_id_range();
        if range.is_empty() {
            return None;
        }
        let mut bm = roaring::RoaringBitmap::new();
        bm.insert_range(range);
        if let Some(mask) = filtered_seqs {
            bm &= mask;
        }
        (!bm.is_empty()).then_some(bm)
    }
    /// Intersects optional user `WHERE` `candidate_seqs` with the service's tenant/tier
    /// `universe_mask()` with zero cloning in the common single-mask or unmasked cases.
    #[inline]
    #[must_use]
    pub(crate) fn intersect_filtered_seqs(
        candidate_seqs: Option<&'a roaring::RoaringBitmap>,
        universe_mask: Option<&'a roaring::RoaringBitmap>,
    ) -> Option<std::borrow::Cow<'a, roaring::RoaringBitmap>> {
        match (candidate_seqs, universe_mask) {
            (Some(f), Some(u)) => Some(std::borrow::Cow::Owned(f & u)),
            (Some(f), None) => Some(std::borrow::Cow::Borrowed(f)),
            (None, Some(u)) => Some(std::borrow::Cow::Borrowed(u)),
            (None, None) => None,
        }
    }
}

/// Request specification for [`ChainVepCache::get_or_build_landscape`].
pub(crate) struct PvvepLandscapeRequest<'a, S: VaultStorage> {
    pub(crate) model: &'a MappedPvvepModel,
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) p3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) msa_ctx: Option<&'a PvvepMsaStageCtx<'a, S>>,
    pub(crate) allow_msa: bool,
    pub(crate) allow_3d: bool,
    /// 0-based start offset inside the full parent protein (`0` when unwindowed).
    pub(crate) crop_start: usize,
    /// Full parent protein length (`0` defaults to `ref_residues.len()`).
    pub(crate) orig_len: usize,
}

impl<'a, S: VaultStorage> PvvepLandscapeRequest<'a, S> {
    #[inline]
    pub(crate) const fn unwindowed(
        model: &'a MappedPvvepModel,
        ref_residues: &'a [Residue],
        p3d: Option<&'a PrecomputedCluster3d>,
        msa_ctx: Option<&'a PvvepMsaStageCtx<'a, S>>,
        allow_msa: bool,
        allow_3d: bool,
    ) -> Self {
        Self {
            model,
            ref_residues,
            p3d,
            msa_ctx,
            allow_msa,
            allow_3d,
            crop_start: 0,
            orig_len: ref_residues.len(),
        }
    }
}

/// Optional pre-projected 3D window payload produced by `ResolvedGiantVep3d::project_window_struct_3d_and_indel`
/// for giant chains (`L > MAX_VEP_SEQ_LEN`, `INV-VEP-GIANT-STREAM-3`).
pub(crate) struct PreprojectedWindow3dInput {
    pub(crate) struct_3d: OwnedPvvepStruct3d,
    pub(crate) analytical_3d: Option<OwnedAnalyticalIndel3d>,
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    pub(crate) cofactor_blind_atom_mask: Vec<bool>,
    pub(crate) template_mismatch_atom_mask: Vec<bool>,
}

/// Per-chain `PVVEP08` landscape and shared 3D geometry/oligomer cache
/// (`INV-VEP-LANDSCAPE-REUSE-1`, replacing `ChainMpnnCache`).
#[derive(Default)]
pub(crate) struct ChainVepCache {
    landscapes: Vec<(LandscapeCacheKey, Arc<PvvepProteinLandscape>)>,
    msa_scratch: VepPhyloMsaScratch,
    dual_tower_scratch: Pvvep07Scratch,
    p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    tax_reader: Option<Arc<TaxPvtaxView>>,
    partner_filter: AssemblyPartnerFilter,
    oligomer_ctx_key: Option<OligomerCtxCacheKey>,
    oligomer_ctx: Option<Arc<Pv3dAsm2OligomerContext>>,
    base_rel_key: Option<AtomReliabilityCacheKey>,
    base_atom_reliability: Vec<SiteFusionReliability>,
    base_indel_geom_key: Option<IndelGeomCacheKey>,
    base_indel_3d_geom: Vec<BaseIndel3dAtomGeom>,
    cofactor_blind_key: Option<AtomReliabilityCacheKey>,
    cofactor_blind_atom_mask: Vec<bool>,
}

struct PreparedLandscapeInputs {
    wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
    struct_3d_opt: Option<OwnedPvvepStruct3d>,
    analytical_3d: Option<OwnedAnalyticalIndel3d>,
    ref_to_atom: Vec<Option<usize>>,
    cofactor_blind: Vec<bool>,
    template_mismatch: Vec<bool>,
    has_3d: bool,
}

impl ChainVepCache {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cached_landscape_count(&self) -> usize {
        self.landscapes.len()
    }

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

    pub(crate) fn finalize_indel_3d_sites(
        &mut self,
        p3d: &PrecomputedCluster3d,
        reliability: &[SiteFusionReliability],
        struct3d_ddg_nats: Option<&[[f32; 20]]>,
    ) -> Vec<Indel3dAtomSite> {
        let base_geom = self.base_indel_3d_geom(p3d).to_vec();
        finalize_indel_3d_atom_sites(&base_geom, reliability, struct3d_ddg_nats)
    }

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

    /// Resolves and caches the fused oligomer context (`8.0 Å` interface mask + `15.0 Å` partner
    /// backbone context) shared between `PVVEP` `Struct3dTower` and
    /// `surface_and_rescue::build_per_residue_3d_site_track`, preferring pre-attached same-frame
    /// inline/staged complex context (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`) before falling back
    /// to `.p3d` `PV3DASM2` Biological Assembly 1 lookup.
    pub(crate) fn resolve_or_cache_oligomer_context(
        &mut self,
        p3d: &PrecomputedCluster3d,
    ) -> Option<Arc<Pv3dAsm2OligomerContext>> {
        if let Some(inline_ctx) = p3d.inline_oligomer_context() {
            let canon_gaps = canonicalize_polymer_gap_runs(
                &p3d.resolved_3d.ensemble.state0.gap_runs,
                p3d.atoms0.len(),
            );
            let backbone = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
            let (inline_oligomer_hash_lo, inline_oligomer_hash_hi) = p3d.inline_oligomer_hash();
            let cache_key = OligomerCtxCacheKey {
                backbone,
                p3d_chain_id_tag: 0,
                inline_oligomer_hash_lo,
                inline_oligomer_hash_hi,
            };
            if self.oligomer_ctx_key == Some(cache_key) {
                return self.oligomer_ctx.clone();
            }
            let resolved = Some(Arc::clone(inline_ctx));
            self.oligomer_ctx_key = Some(cache_key);
            self.oligomer_ctx.clone_from(&resolved);
            return resolved;
        }
        let reader = self.p3d_reader.as_deref()?;
        let chain_id = p3d.p3d_chain_id()?;
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let backbone = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let cache_key = OligomerCtxCacheKey {
            backbone,
            p3d_chain_id_tag: u64::from(chain_id.get()) + 1,
            inline_oligomer_hash_lo: 0,
            inline_oligomer_hash_hi: 0,
        };
        if self.oligomer_ctx_key == Some(cache_key) {
            return self.oligomer_ctx.clone();
        }
        let resolved = resolve_pv3dasm2_oligomer_context_with_filter(
            reader,
            chain_id,
            &p3d.atoms0,
            MAX_VEP_SEQ_LEN,
            self.partner_filter,
            self.tax_reader.as_deref(),
        )
        .map(Arc::new);
        self.oligomer_ctx_key = Some(cache_key);
        self.oligomer_ctx.clone_from(&resolved);
        resolved
    }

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
            let cached_key = OligomerCtxCacheKey {
                backbone: key.indel.backbone,
                p3d_chain_id_tag: key.p3d_chain_id_tag,
                inline_oligomer_hash_lo: key.inline_oligomer_hash_lo,
                inline_oligomer_hash_hi: key.inline_oligomer_hash_hi,
            };
            if let Some(inline_ctx) = p3d.inline_oligomer_context() {
                if let Some(iface_mask) = inline_ctx.interface_mask.as_deref() {
                    overlay_oligomeric_interface_onto_reliability(iface_mask, &mut track);
                }
            } else if self.oligomer_ctx_key == Some(cached_key) {
                if let Some(iface_mask) = self
                    .oligomer_ctx
                    .as_deref()
                    .and_then(|c| c.interface_mask.as_deref())
                {
                    overlay_oligomeric_interface_onto_reliability(iface_mask, &mut track);
                }
            } else if let Some(reader) = self.p3d_reader.as_deref()
                && let Some(chain_id) = p3d.p3d_chain_id()
                && let Some(iface_mask) = compute_pv3dasm2_oligomer_interface_mask_with_filter(
                    reader,
                    chain_id,
                    &p3d.atoms0,
                    self.partner_filter,
                    self.tax_reader.as_deref(),
                )
            {
                overlay_oligomeric_interface_onto_reliability(&iface_mask, &mut track);
            }
            self.base_atom_reliability = track;
        }
        &self.base_atom_reliability
    }

    fn build_atom_reliability_for_ref(
        &mut self,
        p3d: &PrecomputedCluster3d,
        ref_residues: &[Residue],
        ref_to_atom: &[Option<usize>],
        msa_patch: Option<(&HoistedClusterEpistasisTable, &[Option<usize>])>,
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
        if let Some((table, ref_to_col)) = msa_patch
            && let Some(atom_cons) =
                project_table_patch_conservation_to_atoms(table, ref_to_col, ref_to_atom, rel.len())
        {
            overlay_conserved_surface_patch_onto_reliability(&p3d.atoms0, &atom_cons, &mut rel);
        }
        rel
    }

    /// Returns `(msa_neff, msa_pool_rows, msa_source)` from the most recently built
    /// [`PvvepProteinLandscape`] in this chain cache (`msa_neff` is strictly `None` when
    /// `!landscape.has_evo()`, `INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`, `INV-NEFF-BASIS-TRANSPARENCY-4`).
    #[must_use]
    pub(crate) fn last_landscape_msa_provenance(
        &self,
    ) -> Option<(Option<f32>, Option<u32>, crate::dto::MsaSourceKind)> {
        self.landscapes.last().map(|(_, l)| {
            (
                l.has_evo().then_some(l.neff),
                l.has_evo().then_some(l.msa_pool_rows).flatten(),
                l.msa_source,
            )
        })
    }

    /// Computes or returns the cached single-pass [`PvvepProteinLandscape`] for `req.ref_residues`
    /// (`INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-NO-DUP-SEARCH-1`), enforcing the `<= 2` slot cap.
    pub(crate) fn get_or_build_landscape<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
    ) -> Option<Arc<PvvepProteinLandscape>> {
        let l = req.ref_residues.len();
        if l == 0 || l > MAX_VEP_SEQ_LEN {
            return None;
        }
        let cluster_id = req.msa_ctx.and_then(|c| c.primary_cluster_id);
        let model_proof = req.model.proof();
        let key =
            LandscapeCacheKey::build(req, self.p3d_reader.is_some(), cluster_id, &model_proof);
        if let Some((_, existing)) = self.landscapes.iter().rev().find(|(k, _)| *k == key) {
            return Some(Arc::clone(existing));
        }

        let built = Arc::new(self.build_landscape_uncached(req, None)?);
        if self.landscapes.len() >= MAX_CACHED_LANDSCAPES {
            self.landscapes.remove(0);
        }
        self.landscapes.push((key, Arc::clone(&built)));
        Some(built)
    }

    /// Uncached single-pass landscape builder accepting an optional giant-chain pre-projected 3D
    /// window (`INV-VEP-GIANT-STREAM-3`), preserving exact `(crop_start, orig_len)` positional
    /// encodings without retaining multiple `<= 105 MiB` landscapes concurrently.
    pub(crate) fn build_landscape_uncached_with_preprojected<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
        preprojected_3d: Option<PreprojectedWindow3dInput>,
    ) -> Option<PvvepProteinLandscape> {
        let l = req.ref_residues.len();
        if l == 0 || l > MAX_VEP_SEQ_LEN {
            return None;
        }
        self.build_landscape_uncached(req, preprojected_3d)
    }

    fn build_struct_3d_for_landscape(
        &mut self,
        ref_residues: &[Residue],
        p3d: &PrecomputedCluster3d,
    ) -> Option<(OwnedPvvepStruct3d, Option<OwnedAnalyticalIndel3d>)> {
        let active_3d = p3d.active_3d_residues();
        if p3d.atoms0.is_empty()
            || p3d.atoms0.len() > MAX_VEP_SEQ_LEN
            || active_3d.len() != p3d.atoms0.len()
        {
            return None;
        }
        let oligomer_ctx = self.resolve_or_cache_oligomer_context(p3d);
        let is_experimental = p3d
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        let quality_q: &[u8] = match p3d.quality_track() {
            PerResidue3dQuality::PredictedPlddt(q)
            | PerResidue3dQuality::ExperimentalHalfBFactor(q) => q,
            PerResidue3dQuality::Unannotated => &[],
        };
        let cofactor_pocket = is_experimental
            .then(|| {
                let rebased = crate::chain_eval::holo_propagate::rebased_chain_ligand_entries(
                    self.p3d_reader.as_deref(),
                    p3d,
                );
                if rebased.is_empty() {
                    return None;
                }
                let chain_to_self: Vec<Option<usize>> = (0..p3d.atoms0.len()).map(Some).collect();
                let entries = rebased
                    .iter()
                    .map(|e| pvault_core::types::LigandContactEntry {
                        code: e.code,
                        chemistry: e.chemistry,
                        contact_positions: e.contact_positions.as_ref(),
                        direct_metal_contact_positions: e.direct_metal_contact_positions.as_ref(),
                    });
                let track =
                    extract_aa_agnostic_cofactor_pocket(p3d.atoms0.len(), entries, &chain_to_self);
                track.has_any_cofactor.then_some(track)
            })
            .flatten();

        let states_3di_slice = p3d.resolved_3d.states_3di.as_deref();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped resolution in [0.0, 600.0] Å * 100 fits strictly in 0..=60000 (u16)"
        )]
        let resolution_hundredths = p3d
            .resolved_3d
            .resolution_angstroms
            .filter(|r| r.is_finite() && *r >= 0.0)
            .map_or(0u16, |r| (r.clamp(0.0, 600.0) * 100.0).round() as u16);

        let bb_input = PrecomputedVepBackboneInput {
            residues: active_3d,
            atoms0: &p3d.atoms0,
            gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            is_experimental,
            quality_q,
            states_3di: states_3di_slice,
            resolution_hundredths,
            oligomer_interface_mask: oligomer_ctx
                .as_deref()
                .and_then(|c| c.interface_mask.as_deref()),
            oligomer_partner_context: oligomer_ctx
                .as_deref()
                .and_then(|c| c.partner_context.as_ref()),
            cofactor_pocket: cofactor_pocket.as_ref(),
        };
        build_vep_struct_3d_from_precomputed_cluster_3d(ref_residues, &bb_input, true)
    }

    fn build_landscape_uncached<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
        preprojected_3d: Option<PreprojectedWindow3dInput>,
    ) -> Option<PvvepProteinLandscape> {
        let view = req.model.view().ok()?;
        let ref_residues = req.ref_residues;
        let prep = if let Some(pre) = preprojected_3d {
            let wt_aa = residues_to_aa_u8(ref_residues);
            let wt_ascii: Vec<u8> = ref_residues.iter().map(|r| r.to_char() as u8).collect();
            let has_3d = req.allow_3d
                && req.model.has_struct3d()
                && pre.struct_3d.coord_mask.iter().any(|&m| m);
            PreparedLandscapeInputs {
                wt_aa,
                wt_ascii,
                struct_3d_opt: has_3d.then_some(pre.struct_3d),
                analytical_3d: has_3d.then_some(pre.analytical_3d).flatten(),
                ref_to_atom: pre.ref_to_atom,
                cofactor_blind: pre.cofactor_blind_atom_mask,
                template_mismatch: pre.template_mismatch_atom_mask,
                has_3d,
            }
        } else {
            self.prepare_landscape_inputs(req, ref_residues)
        };
        let pool_scope = req
            .msa_ctx
            .map_or(MsaPoolScope::MultiClusterPooled, |c| c.pool_scope);
        let pinned_cluster_bm = (req.allow_msa && req.model.has_evo())
            .then_some(req.msa_ctx)
            .flatten()
            .filter(|ctx| ctx.pool_scope == MsaPoolScope::PinnedSingleCluster)
            .and_then(|ctx| {
                let cid = ctx.primary_cluster_id?;
                PvvepMsaStageCtx::build_pinned_cluster_bitmap(
                    ctx.reader,
                    cid,
                    ctx.filtered_seqs.as_deref(),
                )
            });
        let mut pooled_env_refs: Vec<&VaultReader<S>> = Vec::new();
        let staged_params_and_ctx = (req.allow_msa && req.model.has_evo())
            .then_some(req.msa_ctx)
            .flatten()
            .and_then(|msa_ctx| match msa_ctx.pool_scope {
                MsaPoolScope::PinnedSingleCluster => {
                    let cid = msa_ctx.primary_cluster_id?;
                    let bm = pinned_cluster_bm.as_ref()?;
                    let params = PooledEpistasisParams {
                        primary_cluster_id: Some(cid),
                        filtered_seqs: Some(bm),
                        pinned_seq_id: msa_ctx.pinned_seq_id,
                        max_clusters: 1,
                        max_seqs_per_cluster: MAX_VEP_V4_POOL_ROWS - 1,
                        potts_policy: PottsSolvePolicy::Skip,
                        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
                        excised_host_policy: ExcisedHostSearchPolicy::NativeLengthBoundsOnly,
                        precomputed_primary_hits: None,
                        ..PooledEpistasisParams::default()
                    };
                    Some((msa_ctx.reader, params))
                }
                MsaPoolScope::MultiClusterPooled => {
                    pooled_env_refs.extend(msa_ctx.env_vaults.iter().map(Arc::as_ref));
                    let params = PooledEpistasisParams {
                        primary_cluster_id: msa_ctx.primary_cluster_id,
                        filtered_seqs: msa_ctx.filtered_seqs.as_deref(),
                        pinned_seq_id: msa_ctx.pinned_seq_id,
                        max_seqs_per_cluster: MAX_VEP_V4_POOL_ROWS - 1,
                        potts_policy: PottsSolvePolicy::Skip,
                        pass2_policy: msa_ctx.pass2_policy,
                        excised_host_policy: ExcisedHostSearchPolicy::ExpandIfShallow,
                        precomputed_primary_hits: msa_ctx.precomputed_primary_hits,
                        ..PooledEpistasisParams::default()
                    };
                    Some((msa_ctx.reader, params))
                }
            });
        let staged_pool = staged_params_and_ctx.as_ref().and_then(|(reader, params)| {
            stage_pooled_sequence_msa_with_env_vaults(
                reader,
                &pooled_env_refs,
                ref_residues,
                params,
            )
            .filter(|pool| pool.msa_view().n_rows > 1)
        });
        let orig_len = if req.orig_len == 0 {
            ref_residues.len()
        } else {
            req.orig_len
        };
        self.build_dual_tower_landscape(
            &view,
            &DualTowerWindowSpec {
                ref_residues,
                crop_start: req.crop_start,
                orig_len,
                staged_pool: staged_pool.as_ref(),
                pool_scope,
            },
            prep,
        )
    }

    fn prepare_landscape_inputs<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
        ref_residues: &[Residue],
    ) -> PreparedLandscapeInputs {
        let wt_aa = residues_to_aa_u8(ref_residues);
        let wt_ascii: Vec<u8> = ref_residues.iter().map(|r| r.to_char() as u8).collect();
        let (struct_3d_opt, analytical_3d, ref_to_atom, cofactor_blind, template_mismatch) = if req
            .allow_3d
            && req.model.has_struct3d()
            && let Some(p3d) = req.p3d
        {
            let ref_to_atom = project_ref_to_p3d_atoms(p3d, ref_residues);
            let cofactor_blind = self.cofactor_blind_atom_mask(p3d);
            let template_mismatch = build_mutant_backbone_atom_mask(
                p3d.active_3d_residues(),
                ref_residues,
                &ref_to_atom,
            );
            let (s3d, a3d) = self
                .build_struct_3d_for_landscape(ref_residues, p3d)
                .map_or((None, None), |(s, a)| (Some(s), a));
            (s3d, a3d, ref_to_atom, cofactor_blind, template_mismatch)
        } else {
            (None, None, Vec::new(), Vec::new(), Vec::new())
        };
        let has_3d = struct_3d_opt
            .as_ref()
            .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
        PreparedLandscapeInputs {
            wt_aa,
            wt_ascii,
            struct_3d_opt,
            analytical_3d,
            ref_to_atom,
            cofactor_blind,
            template_mismatch,
            has_3d,
        }
    }

    fn run_v8_towers_and_fuse(
        &mut self,
        v8_view: &Pvvep08WeightsView<'_>,
        input: &Pvvep07ProteinInput<'_>,
        wt_aa: &[u8],
    ) -> Option<Pvvep08FusedOutput> {
        let seq_len = wt_aa.len();
        let s3d_out = if input.struct_3d.is_some() {
            Some(run_pvvep08_struct3d_forward(v8_view, input, &mut self.dual_tower_scratch).ok()?)
        } else {
            None
        };
        let evo_out = if input.evo_msa.is_some() {
            Some(run_pvvep08_evo_forward(v8_view, input, &mut self.dual_tower_scratch).ok()?)
        } else {
            None
        };
        let fused =
            fuse_pvvep08_towers(s3d_out, evo_out, wt_aa, input, v8_view.config().fusion).ok()?;
        self.dual_tower_scratch.release_oversized(seq_len);
        Some(fused)
    }

    fn build_dual_tower_landscape(
        &mut self,
        v8_view: &Pvvep08WeightsView<'_>,
        spec: &DualTowerWindowSpec<'_>,
        prep: PreparedLandscapeInputs,
    ) -> Option<PvvepProteinLandscape> {
        let &DualTowerWindowSpec {
            ref_residues,
            crop_start,
            orig_len,
            staged_pool,
            pool_scope,
        } = spec;
        let l = ref_residues.len();
        let evo_bundle_opt = staged_pool.and_then(|pool| {
            // Pass `0.0_f32` so `PVVEP08` receives strictly WT-free tracks (`tier_scalars`
            // populated for `v8.2` `cons_i` with `gap_frac < 1.0`), maintaining parity with
            // `dms_scoring::vep` and `sci-oracles::fitness_shared`.
            summarize_evo_v5_from_staged_pool(
                ref_residues,
                pool,
                0.0_f32,
                self.msa_scratch.mi_scratch_mut(),
            )
        });
        let has_evo = evo_bundle_opt
            .as_ref()
            .is_some_and(|b| b.n_eff_full.is_finite() && b.n_eff_full > 0.0);
        let v8_cfg = v8_view.config();
        let run_3d = v8_cfg.has_struct3d() && prep.has_3d;
        let run_evo = v8_cfg.has_evo() && has_evo;
        let fitness_source = match (run_3d, run_evo) {
            (true, true) => FitnessSource::PvvepDual3dEvo,
            (false, true) => FitnessSource::PvvepEvoOnly,
            (true, false) => FitnessSource::Pvvep3dOnly,
            (false, false) => return None,
        };
        let s3d_opt = run_3d.then_some(prep.struct_3d_opt.as_ref()).flatten();
        let evo_opt = run_evo.then_some(evo_bundle_opt.as_ref()).flatten();
        let input = Pvvep07ProteinInput {
            seq_len: l,
            crop_start,
            orig_len: orig_len.max(crop_start.saturating_add(l)),
            struct_3d: s3d_opt.map(OwnedPvvepStruct3d::as_input),
            struct_3d_extra: s3d_opt.map(OwnedPvvepStruct3d::as_v5_extra),
            evo_msa: evo_opt
                .map(pvault_query::dms_scoring::vep_features::EvoV5FeatureBundle::as_v5_input),
            regime_override: None,
        };
        let fused = Box::new(self.run_v8_towers_and_fuse(v8_view, &input, &prep.wt_aa)?);
        let struct3d_col_covered: Vec<bool> = if run_3d {
            let coord_mask = prep.struct_3d_opt.as_ref().map(|s| s.coord_mask.as_slice());
            (0..l)
                .map(|i| {
                    prep.ref_to_atom.get(i).copied().flatten().is_some()
                        && coord_mask.is_none_or(|cm| cm.get(i).copied().unwrap_or(false))
                })
                .collect()
        } else {
            Vec::new()
        };
        let (gnm_dynamics_f16, gnm_valid_components, gnm_max_component_size) =
            if run_3d && let Some(s3d) = prep.struct_3d_opt {
                (
                    s3d.gnm_dynamics_f16,
                    s3d.gnm_valid_components,
                    s3d.gnm_max_component_size,
                )
            } else {
                (None, 0, 0)
            };
        let (neff, msa_pool_rows, msa_col_covered, msa_source) = resolve_landscape_evo_provenance(
            run_evo,
            l,
            evo_bundle_opt.as_ref(),
            staged_pool,
            pool_scope,
        );
        Some(PvvepProteinLandscape {
            ref_residues: ref_residues.to_vec(),
            wt_aa: prep.wt_aa,
            wt_ascii: prep.wt_ascii,
            fused,
            ref_to_atom: prep.ref_to_atom,
            struct3d_col_covered,
            msa_col_covered,
            analytical_3d: run_3d.then_some(prep.analytical_3d).flatten(),
            gnm_dynamics_f16,
            gnm_valid_components,
            gnm_max_component_size,
            cofactor_blind_atom_mask: prep.cofactor_blind,
            template_mismatch_atom_mask: prep.template_mismatch,
            fitness_source,
            vep_model_label: "PVVEP08".to_owned(),
            neff,
            msa_pool_rows,
            msa_source,
        })
    }
}

/// Primary-chain 3D + VEP cache handoff from `evaluate_all_audit_chains` into
/// `finalize_optional_primary_batch_and_dms` (`INV-VEP-LANDSCAPE-REUSE-1`).
pub(crate) struct PrimaryChainVepHandoff {
    pub(crate) vep_cache: ChainVepCache,
    pub(crate) primary_3d: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) primary_cluster_id: Option<ClusterId>,
    /// Exact pinned vault sequence ID resolved in Stage 2, forwarded into Stage-4
    /// `PvvepMsaStageCtx` for 1:1 MSA stratification parity with `VepLandscapeDriver` /
    /// `optimize_construct` (`INV-W3B-MSA-PINNED-SEQID-5`, `INV-VEP-UNITS-HOMOGENEITY-6`).
    pub(crate) pinned_seq_id: Option<SeqId>,
    pub(crate) cargo_residues: Vec<Residue>,
    pub(crate) site_track: pvault_core::epistasis::PerResidue3dSiteTrack,
    /// Stage-4 primary-cargo Layer-2 leader & confirmed-overhang context, borrowed into
    /// `PvvepBatchEvalInput` strictly when `landscape.ref_residues == cargo_residues`.
    pub(crate) layer2_ctx: Option<AuditIndelLayer2Context>,
}

#[inline]
fn residues_to_aa_u8(residues: &[Residue]) -> Vec<u8> {
    residues
        .iter()
        .map(|r| {
            let idx = r.as_usize();
            if idx < 20 {
                u8::try_from(idx).unwrap_or(20)
            } else {
                20
            }
        })
        .collect()
}

fn find_indel_edit_span_bytes(wt: &[u8], mut_seq: &[u8]) -> (usize, usize, usize) {
    let min_len = wt.len().min(mut_seq.len());
    let mut prefix = 0usize;
    while prefix < min_len && wt[prefix] == mut_seq[prefix] {
        prefix += 1;
    }
    let rem_wt = wt.len() - prefix;
    let rem_mut = mut_seq.len() - prefix;
    let max_suffix = rem_wt.min(rem_mut);
    let mut suffix = 0usize;
    while suffix < max_suffix && wt[wt.len() - 1 - suffix] == mut_seq[mut_seq.len() - 1 - suffix] {
        suffix += 1;
    }
    let del_end = wt.len() - suffix;
    let ins_end = mut_seq.len() - suffix;
    (prefix, del_end, ins_end)
}

#[must_use]
fn project_ref_to_p3d_atoms(
    p3d: &PrecomputedCluster3d,
    ref_residues: &[Residue],
) -> Vec<Option<usize>> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms || ref_residues.is_empty() {
        return Vec::new();
    }
    let proj = FrameProjection::<Construct, ModelAtom>::build(ref_residues, active_3d);
    (0..ref_residues.len())
        .map(|r_idx| {
            proj.project_raw_0based(r_idx)
                .map(pvault_core::types::Pos0::as_usize)
                .filter(|&a| a < n_atoms)
        })
        .collect()
}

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

#[must_use]
fn project_col_to_atom(
    centroid_len: usize,
    ref_to_col: &[Option<usize>],
    ref_to_atom: &[Option<usize>],
) -> Vec<Option<usize>> {
    let mut col_to_atom = vec![None; centroid_len];
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate() {
        if let (Some(col_idx), Some(atom_idx)) =
            (opt_col, ref_to_atom.get(r_idx).copied().flatten())
            && col_idx < col_to_atom.len()
            && col_to_atom[col_idx].is_none()
        {
            col_to_atom[col_idx] = Some(atom_idx);
        }
    }
    col_to_atom
}

#[must_use]
pub(crate) fn build_mutant_backbone_atom_mask(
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

fn build_cofactor_blind_holo_masks<S: VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
    template_residues: &[Residue],
) -> pvault_3d::HoloCofactorMetalMasks {
    let cof2_metal =
        super::holo_propagate::extract_direct_metal_cof2_atom_contacts(p3d_reader, p3d);
    let (bound_cofactors, raw_contacts, porphyrin_direct): (
        &[pvault_core::types::CofactorCode],
        &[u16],
        &[u16],
    ) = if let Some((ref accepted_codes, ref metal_contacts)) = cof2_metal {
        if accepted_codes.is_empty() || metal_contacts.as_ref().is_empty() {
            return pvault_3d::HoloCofactorMetalMasks::default();
        }
        (
            accepted_codes.as_slice(),
            metal_contacts.as_ref().non_porphyrin_slice(),
            metal_contacts.as_ref().porphyrin_direct_metal_slice(),
        )
    } else {
        (
            &p3d.resolved_3d.bound_cofactors,
            &p3d.resolved_3d.cofactor_contact_positions,
            &[],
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
        porphyrin_direct_metal_contacts_0based: porphyrin_direct,
    })
}

fn compute_cofactor_blind_atom_mask<S: VaultStorage>(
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
            authoritative_disulfide_pairs: &p3d.resolved_3d.disulfide_pairs,
            authoritative_interchain_disulfide_positions: &p3d
                .resolved_3d
                .interchain_disulfide_positions,
            apo_metal_trilateration_mode,
            sap_mode: pvault_3d::SapComputeMode::Disabled,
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

/// Owned 3D indel physics bundle backing [`Indel3dContext`] for the `--allow-no-vep`
/// `AnalyticalMsaFallback` path (`INV-INDEL-3D-PHYSICS-1`).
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

/// Prepares a geometry-only [`PreparedIndel3dBundle`] for the analytical MSA fallback path
/// (or when a landscape exceeds `MAX_VEP_SEQ_LEN`).
pub(crate) fn prepare_indel_3d_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    cache: &mut ChainVepCache,
) -> Option<PreparedIndel3dBundle> {
    if table.centroid_residues.is_empty() || p3d.atoms0.is_empty() || ref_residues.is_empty() {
        return None;
    }
    let ref_to_atom = project_ref_to_p3d_atoms(p3d, ref_residues);
    let ref_to_col = project_ref_to_centroid_cols(ref_residues, &table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        Some((table, &ref_to_col)),
    );
    let sites = cache.finalize_indel_3d_sites(p3d, &atom_reliability, None);
    let col_to_atom = project_col_to_atom(table.centroid_residues.len(), &ref_to_col, &ref_to_atom);
    let msa_context = compute_msa_fusion_context(table, ref_residues, &ref_to_col);
    Some(PreparedIndel3dBundle {
        sites,
        col_to_atom,
        msa_context,
    })
}

/// Extracted substitution or indel edit classification between `query` and `ref_residues`.
enum PairwiseEditClassification {
    ExactWt,
    PureSubstitutions(Vec<(usize, u8)>),
    IndelOrMixed {
        mutated_positions: u16,
        reference_pct_id: f32,
    },
}

fn classify_pairwise_edits(query: &[Residue], reference: &[Residue]) -> PairwiseEditClassification {
    if query == reference {
        return PairwiseEditClassification::ExactWt;
    }
    if query.len() == reference.len() {
        let mut muts = Vec::new();
        for (idx, (&q, &r)) in query.iter().zip(reference).enumerate() {
            if q != r {
                let alt_u8 = u8::try_from(q.as_usize()).unwrap_or(20);
                muts.push((idx, alt_u8));
            }
        }
        return if muts.is_empty() {
            PairwiseEditClassification::ExactWt
        } else {
            PairwiseEditClassification::PureSubstitutions(muts)
        };
    }
    let pair_id = compute_pairwise_indel_consistent_identity(query, reference);
    let global =
        super::outcomes::GlobalIndelEditStats::from_pairwise(query.len(), reference.len(), pair_id);
    PairwiseEditClassification::IndelOrMixed {
        mutated_positions: global.mutated_positions.max(1),
        reference_pct_id: global.pct_id_rounded_1dp(),
    }
}

/// Cohesive inputs for live `PVVEP07` single-construct evaluation on a clustered protein
/// (`PvvepDual3dEvo` or `PvvepEvoOnly`).
pub(super) struct PvvepSingleConstructInput<'a, S: VaultStorage> {
    pub(crate) model: &'a MappedPvvepModel,
    pub(crate) query_residues: &'a [Residue],
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) reference_accession: Option<String>,
    pub(crate) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(crate) msa_ctx: &'a PvvepMsaStageCtx<'a, S>,
    pub(crate) preserve_exact_wt_zero_nn: bool,
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
    pub(crate) layer2_ctx: Option<&'a AuditIndelLayer2Context>,
}

/// Result of scoring a single construct against a cached [`PvvepProteinLandscape`].
pub(super) struct PvvepSingleScoredResult {
    pub(crate) summary: ConstructFitnessSummary,
    pub(crate) evo_indep_nats: Option<f32>,
    pub(crate) evo_total_nats: Option<f32>,
    pub(crate) stage2_guards: EffectClassStructuralGuards,
}

/// Evaluates single-construct mutational fitness using `PVVEP07` (`PvvepDual3dEvo` /
/// `PvvepEvoOnly` / `Pvvep3dOnly`), bypassing the neural forward pass on exact-WT single-construct
/// queries when `preserve_exact_wt_zero_nn == true` (`INV-VEP-LANDSCAPE-REUSE-1`).
pub(super) fn try_evaluate_pvvep_single_fitness<S: VaultStorage>(
    inp: &PvvepSingleConstructInput<'_, S>,
    cache: &mut ChainVepCache,
) -> Option<PvvepSingleScoredResult> {
    let ref_len = inp.ref_residues.len();
    if ref_len == 0 || ref_len > MAX_VEP_SEQ_LEN || inp.query_residues.is_empty() {
        return None;
    }

    // Zero-NN exact-WT fast path (`INV-VEP-LANDSCAPE-REUSE-1`): preserves ~42 ms WT latency
    // when neither batch ranking nor windowed DMS needs the `[L, 20]` landscape downstream.
    if inp.query_residues == inp.ref_residues && inp.preserve_exact_wt_zero_nn {
        let has_3d = inp.model.has_struct3d()
            && inp
                .p3d_opt
                .is_some_and(|p| !p.atoms0.is_empty() && p.atoms0.len() <= MAX_VEP_SEQ_LEN);
        let has_evo = inp.model.has_evo();
        if !has_3d && !has_evo {
            return None;
        }
        let fitness_source = match (has_3d, has_evo) {
            (true, true) => FitnessSource::PvvepDual3dEvo,
            (false, true) => FitnessSource::PvvepEvoOnly,
            (true, false) => FitnessSource::Pvvep3dOnly,
            (false, false) => return None,
        };
        return Some(PvvepSingleScoredResult {
            summary: ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_epi_struct3d: None,
                delta_e_epi_evo: None,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession: inp.reference_accession.clone(),
                reference_pct_id: 100.0,
                struct3d_delta_e: has_3d.then_some(0.0),
                evo_delta_e: has_evo.then_some(0.0),
                fitness_source: Some(fitness_source),
                fitness_scope: None,
                unscored_out_of_domain_positions: Vec::new(),
            },
            evo_indep_nats: has_evo.then_some(0.0),
            evo_total_nats: has_evo.then_some(0.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        });
    }

    let landscape = cache.get_or_build_landscape(&PvvepLandscapeRequest::unwindowed(
        inp.model,
        inp.ref_residues,
        inp.p3d_opt,
        Some(inp.msa_ctx),
        true,
        inp.p3d_opt.is_some(),
    ))?;
    score_single_construct_on_landscape(
        &landscape,
        inp.query_residues,
        inp.reference_accession.clone(),
        inp.intent,
        inp.layer2_ctx,
    )
}

fn pure_substitution_pct_id_1dp(ref_len: usize, num_muts: usize) -> f32 {
    if ref_len == 0 {
        return 0.0;
    }
    let exact = ref_len.saturating_sub(num_muts);
    #[expect(
        clippy::cast_precision_loss,
        reason = "protein sequence lengths are <= MAX_SEQ_LEN (32768), well within exact f32 mantissa (2^24)"
    )]
    let pct = (exact as f32) * 100.0 / (ref_len as f32);
    ((pct.clamp(0.0, 100.0)) * 10.0).round() / 10.0
}

fn score_single_construct_on_landscape(
    landscape: &PvvepProteinLandscape,
    query_residues: &[Residue],
    reference_accession: Option<String>,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    layer2_ctx: Option<&AuditIndelLayer2Context>,
) -> Option<PvvepSingleScoredResult> {
    let res = match classify_pairwise_edits(query_residues, &landscape.ref_residues) {
        PairwiseEditClassification::ExactWt => {
            build_exact_wt_single_result(landscape, reference_accession, 100.0)
        }
        PairwiseEditClassification::PureSubstitutions(muts) => {
            let pct_id = pure_substitution_pct_id_1dp(landscape.ref_residues.len(), muts.len());
            score_pure_substitutions_single_result(landscape, &muts, reference_accession, pct_id)?
        }
        PairwiseEditClassification::IndelOrMixed {
            mutated_positions,
            reference_pct_id,
        } => score_indel_single_result(
            landscape,
            query_residues,
            mutated_positions,
            reference_accession,
            reference_pct_id,
            intent,
            layer2_ctx,
        )?,
    };
    Some(res)
}

fn build_exact_wt_single_result(
    landscape: &PvvepProteinLandscape,
    reference_accession: Option<String>,
    pct_id: f32,
) -> PvvepSingleScoredResult {
    PvvepSingleScoredResult {
        summary: ConstructFitnessSummary {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: 0.0,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession,
            reference_pct_id: pct_id,
            struct3d_delta_e: landscape.has_3d().then_some(0.0),
            evo_delta_e: landscape.has_evo().then_some(0.0),
            fitness_source: Some(landscape.fitness_source),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        evo_indep_nats: landscape.has_evo().then_some(0.0),
        evo_total_nats: landscape.has_evo().then_some(0.0),
        stage2_guards: EffectClassStructuralGuards::EMPTY,
    }
}

fn score_pure_substitutions_single_result(
    landscape: &PvvepProteinLandscape,
    muts: &[(usize, u8)],
    reference_accession: Option<String>,
    pct_id: f32,
) -> Option<PvvepSingleScoredResult> {
    if landscape.has_evo()
        && muts
            .iter()
            .all(|&(pos, _)| !landscape.is_site_covered_by_msa(pos))
    {
        return None;
    }
    let scored = landscape.score_substitutions(muts)?;
    let mutated_positions = u16::try_from(muts.len()).unwrap_or(u16::MAX);
    let any_unmodeled_3d = landscape.fitness_source == FitnessSource::PvvepDual3dEvo
        && muts.iter().any(|&(p, _)| landscape.is_site_unmodeled_3d(p));
    let guards = if any_unmodeled_3d {
        EffectClassStructuralGuards::UNMODELED_3D_GAP
    } else {
        EffectClassStructuralGuards::EMPTY
    };
    let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: scored.delta_e_total,
        msa_total_delta_e: scored.evo_total_nats,
        struct3d_delta_e: scored.struct3d_delta_e,
        fitness_source: landscape.fitness_source,
        guards,
    });
    Some(PvvepSingleScoredResult {
        summary: ConstructFitnessSummary {
            mutated_positions,
            delta_e_indep: scored.delta_e_indep,
            delta_e_epistatic: scored.delta_e_epistatic,
            delta_e_epi_struct3d: scored.delta_e_epi_struct3d,
            delta_e_epi_evo: scored.delta_e_epi_evo,
            delta_e_total: scored.delta_e_total,
            effect_class: Some(effect_class),
            reference_accession,
            reference_pct_id: pct_id,
            struct3d_delta_e: scored.struct3d_delta_e,
            evo_delta_e: scored.evo_total_nats,
            fitness_source: Some(landscape.fitness_source),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        evo_indep_nats: scored.evo_indep_nats,
        evo_total_nats: scored.evo_total_nats,
        stage2_guards: guards,
    })
}

fn score_indel_single_result(
    landscape: &PvvepProteinLandscape,
    query_residues: &[Residue],
    mutated_positions: u16,
    reference_accession: Option<String>,
    pct_id: f32,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    layer2_ctx: Option<&AuditIndelLayer2Context>,
) -> Option<PvvepSingleScoredResult> {
    let overhang_mask =
        layer2_ctx.and_then(|ctx| ctx.overhang_slice_for_len(landscape.ref_residues.len()));
    let mut_ascii: Vec<u8> = query_residues.iter().map(|r| r.to_char() as u8).collect();
    let (ds0, de0, ie0) = find_indel_edit_span_bytes(&landscape.wt_ascii, &mut_ascii);
    let ins_slice = &query_residues[ds0..ie0.min(query_residues.len())];
    let predicted_leader = layer2_ctx.and_then(|ctx| ctx.predicted_leader);
    let total_bits = match classify_cytosolic_leader_excision(
        intent,
        predicted_leader,
        &landscape.ref_residues,
        ds0,
        de0,
        ins_slice,
    ) {
        LeaderExcisionOutcome::PureLeaderExcision { .. } => 0.0_f32,
        LeaderExcisionOutcome::LeaderPlusMatureRemainder {
            remainder_del_start,
            remainder_del_end,
            ..
        } => landscape.score_indel_span_bits_with_policy(
            remainder_del_start,
            remainder_del_end,
            &[],
            AuditIndelPolicy {
                overhang_mask,
                exempt_n_prefix_end: remainder_del_start,
            },
        )?,
        LeaderExcisionOutcome::NotApplicable => landscape.score_sequence_edit_bits_with_policy(
            query_residues,
            AuditIndelPolicy {
                overhang_mask,
                exempt_n_prefix_end: 0,
            },
        )?,
    };
    let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: total_bits,
        msa_total_delta_e: None,
        struct3d_delta_e: None,
        fitness_source: landscape.fitness_source,
        guards: EffectClassStructuralGuards::EMPTY,
    });
    Some(PvvepSingleScoredResult {
        summary: ConstructFitnessSummary {
            mutated_positions,
            delta_e_indep: total_bits,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: total_bits,
            effect_class: Some(effect_class),
            reference_accession,
            reference_pct_id: pct_id,
            struct3d_delta_e: None,
            evo_delta_e: landscape.has_evo().then_some(total_bits),
            fitness_source: Some(landscape.fitness_source),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        evo_indep_nats: landscape.has_evo().then_some(total_bits),
        evo_total_nats: landscape.has_evo().then_some(total_bits),
        stage2_guards: EffectClassStructuralGuards::EMPTY,
    })
}

/// Cohesive inputs for standalone `Pvvep3dOnly` single-construct fitness evaluation (orphan /
/// shallow-clade / synthetic / outside-domain fallback).
pub(crate) struct Pvvep3dOnlyEvalInput<'a> {
    pub(crate) mature_residues: &'a [Residue],
    pub(crate) mature_start_offset0: usize,
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) vep_model: &'a MappedPvvepModel,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) preserve_exact_wt_zero_nn: bool,
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
    pub(crate) parent_layer2_ctx: Option<&'a AuditIndelLayer2Context>,
    pub(crate) expressed_leader: super::outcomes::ExpressedLeaderContext<'a>,
}

/// Cohesive return type for standalone `Pvvep3dOnly` evaluation pairing the resolved
/// [`FitnessEvalOutcome`] with its construct-vs-parent [`ExplicitParentGlocalCrop`] (invariant
/// under 3D-template domain narrowing; `RCA-2`).
pub(crate) struct Pvvep3dOnlyOutcome {
    pub(crate) outcome: FitnessEvalOutcome,
    pub(crate) glocal_crop: super::outcomes::ExplicitParentGlocalCrop,
}

struct GlocalVepParentSlice<'a> {
    q_lo: usize,
    p_lo: usize,
    p_hi: usize,
    mature_sub: &'a [Residue],
    parent_sub: &'a [Residue],
    ref_to_atom: Vec<Option<usize>>,
    initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
    glocal_crop: super::outcomes::ExplicitParentGlocalCrop,
}

struct Modeled3dParentAlignmentStats {
    has_modeled_mutation: bool,
    modeled_cols: usize,
    modeled_span: Option<ConstructSpan1>,
}

fn analyze_modeled_3d_parent_alignment(
    slice: &GlocalVepParentSlice<'_>,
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

fn restrict_parent_slice_to_3d_domain<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    proj: &FrameProjection<Construct, Construct>,
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    bounds: (usize, usize, usize),
    ref_to_atom: &[Option<usize>],
) -> Option<GlocalVepParentSlice<'a>> {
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
    let narrowed_ref_to_atom = project_ref_to_p3d_atoms(p3d, parent_sub);
    let (mapped, exact, cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &narrowed_ref_to_atom, active_3d);
    if mapped == 0 || cov_frac < MIN_VEP_3D_ONLY_COVERAGE_FRAC || exact.saturating_mul(2) < mapped {
        return None;
    }
    Some(GlocalVepParentSlice {
        q_lo: new_q_lo,
        p_lo: new_p_lo,
        p_hi: new_p_hi,
        mature_sub: &mature[new_q_lo..=lq_m],
        parent_sub,
        ref_to_atom: narrowed_ref_to_atom,
        initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption::None,
        glocal_crop: super::outcomes::ExplicitParentGlocalCrop::default(),
    })
}

/// Cohesive input specification for [`resolve_glocal_vep_pre_bounds`] and
/// `stage2_eval::resolve_stage2_explicit_parent_slice_bounds` (`RCA-1`, `RCA-2`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExplicitParentSliceBoundsInput<'a> {
    pub(crate) mature_len: usize,
    pub(crate) parent_residues: &'a [Residue],
    pub(crate) aln: &'a super::domain_cover::AlignedExplicitParentSlice,
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
    pub(crate) parent_leader: Option<AuditPredictedLeaderSpan>,
    pub(crate) expressed_leader: super::outcomes::ExpressedLeaderContext<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GlocalVepPreBounds {
    pub(crate) q_lo: usize,
    pub(crate) q_hi: usize,
    pub(crate) p_lo_pre: usize,
    pub(crate) p_hi_pre: usize,
    pub(crate) retain_secreted_leader: bool,
    pub(crate) initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
    pub(crate) glocal_crop: super::outcomes::ExplicitParentGlocalCrop,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedExplicitParentNTerm {
    pub(crate) q_lo: usize,
    pub(crate) p_lo: usize,
    pub(crate) retain_secreted_leader: bool,
    pub(crate) initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
    pub(crate) omitted_n_aa: usize,
}

struct ExplicitParentNTermLeaderPlan {
    severe_post_leader_trunc: bool,
    post_leader_omitted: usize,
    retain_secreted_leader: bool,
    leader_exempt_end0: Option<usize>,
    short_n_trunc: bool,
}

fn plan_explicit_parent_n_term_leader(
    inp: &ExplicitParentSliceBoundsInput<'_>,
) -> ExplicitParentNTermLeaderPlan {
    use super::outcomes::{ExpressedLeaderRetention, ResolvedExpressedLeader};

    let fp = inp.aln.p_lo;
    let m1_exempt = inp.aln.initiator_m1_exemption.is_exempt();
    let excised_leader_end0 = stage2_excised_leader_end0(fp, inp.parent_leader);
    let resolved_leader = ResolvedExpressedLeader::resolve(
        inp.expressed_leader,
        inp.parent_residues,
        fp,
        excised_leader_end0,
    );
    let leader_boundary_end0 = match resolved_leader.retention {
        ExpressedLeaderRetention::RetainedNative => {
            Some(resolved_leader.native_parent_cleaved_end0)
        }
        ExpressedLeaderRetention::RetainedCompatibleCanonical
        | ExpressedLeaderRetention::Absent => excised_leader_end0,
    };
    let post_leader_omitted = leader_boundary_end0.map_or(0, |lb| fp.saturating_sub(lb));
    let severe_post_leader_trunc =
        leader_boundary_end0.is_some() && post_leader_omitted >= GLOCAL_OVERHANG_TRIM_LEN;
    let retain_secreted_leader = excised_leader_end0.is_some()
        && !severe_post_leader_trunc
        && inp.intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic
        && !resolved_leader.retention.is_retained();
    let leader_exempt_end0 = if severe_post_leader_trunc || retain_secreted_leader {
        None
    } else {
        match resolved_leader.retention {
            ExpressedLeaderRetention::RetainedNative => {
                Some(resolved_leader.native_parent_cleaved_end0)
            }
            ExpressedLeaderRetention::RetainedCompatibleCanonical => excised_leader_end0,
            ExpressedLeaderRetention::Absent => (inp.intent
                == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic)
                .then_some(excised_leader_end0)
                .flatten(),
        }
    };
    let short_n_trunc =
        leader_boundary_end0.is_none() && !m1_exempt && fp > 0 && fp < GLOCAL_OVERHANG_TRIM_LEN;
    ExplicitParentNTermLeaderPlan {
        severe_post_leader_trunc,
        post_leader_omitted,
        retain_secreted_leader,
        leader_exempt_end0,
        short_n_trunc,
    }
}

/// Single-source N-terminal explicit-parent slice-bound resolver shared across Stage-2 MSA/VEP
/// (`resolve_stage2_explicit_parent_slice_bounds`) and standalone 3D-only VEP
/// (`resolve_glocal_vep_pre_bounds`) (`RCA-1`, `RCA-2`).
#[must_use]
pub(crate) fn resolve_explicit_parent_n_term_bounds(
    inp: &ExplicitParentSliceBoundsInput<'_>,
    preserve_untrimmed_q_lo_on_crop: bool,
) -> ResolvedExplicitParentNTerm {
    let (fq, fp) = (inp.aln.q_lo, inp.aln.p_lo);
    let m1_exempt = inp.aln.initiator_m1_exemption.is_exempt();
    let plan = plan_explicit_parent_n_term_leader(inp);

    let (q_lo, p_lo, initiator_m1_exemption, omitted_n_aa) = if plan.severe_post_leader_trunc {
        let eff_q_lo =
            if preserve_untrimmed_q_lo_on_crop || m1_exempt || fq >= GLOCAL_OVERHANG_TRIM_LEN {
                fq
            } else {
                0
            };
        (
            eff_q_lo,
            fp,
            inp.aln.initiator_m1_exemption,
            plan.post_leader_omitted,
        )
    } else if plan.retain_secreted_leader || plan.short_n_trunc {
        let keep_q0 = fq < GLOCAL_OVERHANG_TRIM_LEN;
        (
            if keep_q0 { 0 } else { fq },
            0,
            if keep_q0 {
                super::domain_cover::InitiatorMet1Exemption::None
            } else {
                inp.aln.initiator_m1_exemption
            },
            0,
        )
    } else if let Some(exempt_end) = plan.leader_exempt_end0 {
        let eff_q_lo = if m1_exempt || fq >= GLOCAL_OVERHANG_TRIM_LEN {
            fq
        } else {
            0
        };
        (
            eff_q_lo,
            fp.min(exempt_end),
            inp.aln.initiator_m1_exemption,
            0,
        )
    } else {
        let eff_q_lo =
            if preserve_untrimmed_q_lo_on_crop || m1_exempt || fq >= GLOCAL_OVERHANG_TRIM_LEN {
                fq
            } else {
                0
            };
        let eff_p_lo =
            if preserve_untrimmed_q_lo_on_crop || m1_exempt || fp >= GLOCAL_OVERHANG_TRIM_LEN {
                fp
            } else {
                0
            };
        let omitted = if eff_p_lo >= GLOCAL_OVERHANG_TRIM_LEN {
            eff_p_lo
        } else {
            0
        };
        (eff_q_lo, eff_p_lo, inp.aln.initiator_m1_exemption, omitted)
    };
    ResolvedExplicitParentNTerm {
        q_lo,
        p_lo,
        retain_secreted_leader: plan.retain_secreted_leader,
        initiator_m1_exemption,
        omitted_n_aa,
    }
}

pub(crate) fn resolve_glocal_vep_pre_bounds(
    inp: &ExplicitParentSliceBoundsInput<'_>,
) -> GlocalVepPreBounds {
    let n_term = resolve_explicit_parent_n_term_bounds(inp, false);
    let parent_len = inp.parent_residues.len();
    let last_q = inp.aln.q_hi;
    let last_p = inp.aln.p_hi;
    let q_hi =
        if inp.mature_len.saturating_sub(1).saturating_sub(last_q) >= GLOCAL_OVERHANG_TRIM_LEN {
            last_q
        } else {
            inp.mature_len.saturating_sub(1)
        };
    let raw_c_tail_missing = parent_len.saturating_sub(1).saturating_sub(last_p);
    let retained_c_len = inp
        .expressed_leader
        .retained_parent_c_tail_len(inp.parent_residues);
    let effective_c_tail_missing = raw_c_tail_missing.saturating_sub(retained_c_len);
    let (p_hi_pre, omitted_c_aa) = if effective_c_tail_missing >= GLOCAL_OVERHANG_TRIM_LEN {
        (last_p, effective_c_tail_missing)
    } else if effective_c_tail_missing == 0 && retained_c_len > 0 {
        (last_p, 0)
    } else {
        (
            parent_len
                .saturating_sub(1)
                .saturating_sub(retained_c_len)
                .max(last_p),
            0,
        )
    };
    GlocalVepPreBounds {
        q_lo: n_term.q_lo,
        q_hi,
        p_lo_pre: n_term.p_lo,
        p_hi_pre,
        retain_secreted_leader: n_term.retain_secreted_leader,
        initiator_m1_exemption: n_term.initiator_m1_exemption,
        glocal_crop: super::outcomes::ExplicitParentGlocalCrop::from_counts(
            n_term.omitted_n_aa,
            omitted_c_aa,
        ),
    }
}

fn extract_glocal_vep_explicit_parent_slice<'a>(
    inp: &Pvvep3dOnlyEvalInput<'a>,
    p_res: &'a [Residue],
    active_3d: &[Residue],
) -> Option<GlocalVepParentSlice<'a>> {
    let mature = inp.mature_residues;
    let p3d = inp.p3d;
    let parent_leader = inp.parent_layer2_ctx.and_then(|ctx| ctx.predicted_leader);
    let (aln, proj) = super::domain_cover::align_query_slice_to_explicit_parent_with_proj(
        mature,
        p_res,
        None,
        inp.mature_start_offset0 == 0,
    )?;
    let (fq, fp, last_p) = (aln.q_lo, aln.p_lo, aln.p_hi);
    let pre = resolve_glocal_vep_pre_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: mature.len(),
        parent_residues: p_res,
        aln: &aln,
        intent: inp.intent,
        parent_leader,
        expressed_leader: inp.expressed_leader,
    });
    let pre_ref_to_atom = project_ref_to_p3d_atoms(p3d, &p_res[pre.p_lo_pre..=pre.p_hi_pre]);
    if pre_ref_to_atom.is_empty() {
        return None;
    }
    let mut p_lo = pre.p_lo_pre;
    if !pre.retain_secreted_leader {
        while p_lo < fp && pre_ref_to_atom[p_lo - pre.p_lo_pre].is_none() {
            p_lo += 1;
        }
    }
    let q_lo = if !pre.retain_secreted_leader && p_lo == fp && fq > pre.q_lo {
        fq
    } else {
        pre.q_lo
    };
    let mut p_hi = pre.p_hi_pre;
    while p_hi > last_p && pre_ref_to_atom[p_hi - pre.p_lo_pre].is_none() {
        p_hi -= 1;
    }
    let mature_sub = &mature[q_lo..=pre.q_hi];
    let parent_sub = &p_res[p_lo..=p_hi];
    let ref_to_atom = if p_lo == pre.p_lo_pre && p_hi == pre.p_hi_pre {
        pre_ref_to_atom
    } else {
        project_ref_to_p3d_atoms(p3d, parent_sub)
    };
    let (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &ref_to_atom, active_3d);
    if mapped_parent_atoms == 0
        || parent_cov_frac < MIN_VEP_3D_ONLY_COVERAGE_FRAC
        || p3d_parent_exact.saturating_mul(2) < mapped_parent_atoms
    {
        // Propagate `pre.glocal_crop` unchanged (strictly invariant under 3D-template narrowing).
        return restrict_parent_slice_to_3d_domain(
            mature,
            p_res,
            &proj,
            p3d,
            active_3d,
            (q_lo, pre.q_hi, p_lo),
            &ref_to_atom,
        )
        .filter(|s| !pre.retain_secreted_leader || s.p_lo == 0)
        .map(|mut s| {
            s.initiator_m1_exemption = pre.initiator_m1_exemption;
            s.glocal_crop = pre.glocal_crop;
            s
        });
    }
    Some(GlocalVepParentSlice {
        q_lo,
        p_lo,
        p_hi,
        mature_sub,
        parent_sub,
        ref_to_atom,
        initiator_m1_exemption: pre.initiator_m1_exemption,
        glocal_crop: pre.glocal_crop,
    })
}

fn build_exact_wt_vep_3d_only_summary(
    pct_id: f32,
    reference_accession: Option<String>,
) -> ConstructFitnessSummary {
    ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession,
        reference_pct_id: pct_id,
        struct3d_delta_e: Some(0.0),
        evo_delta_e: None,
        fitness_source: Some(FitnessSource::Pvvep3dOnly),
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    }
}

pub(crate) fn slice_layer2_ctx_to_parent_sub(
    ctx: &AuditIndelLayer2Context,
    p_lo: usize,
    p_hi_inclusive: usize,
) -> AuditIndelLayer2Context {
    let end_excl = p_hi_inclusive.saturating_add(1);
    let confirmed_terminal_overhang = ctx
        .confirmed_terminal_overhang
        .get(p_lo..end_excl)
        .map_or_default(<[bool]>::to_vec);
    let predicted_leader = if p_lo == 0 {
        ctx.predicted_leader
            .filter(|l| l.end0() < confirmed_terminal_overhang.len())
    } else {
        None
    };
    AuditIndelLayer2Context {
        predicted_leader,
        confirmed_terminal_overhang,
    }
}

fn score_3d_only_parent_slice<S: VaultStorage>(
    inp: &Pvvep3dOnlyEvalInput<'_>,
    parent_label: &str,
    slice: &GlocalVepParentSlice<'_>,
    cache: &mut ChainVepCache,
) -> Option<ConstructFitnessSummary> {
    let landscape = cache.get_or_build_landscape::<S>(&PvvepLandscapeRequest::unwindowed(
        inp.vep_model,
        slice.parent_sub,
        Some(inp.p3d),
        None,
        false,
        true,
    ))?;
    let sub_layer2 = inp
        .parent_layer2_ctx
        .map(|ctx| slice_layer2_ctx_to_parent_sub(ctx, slice.p_lo, slice.p_hi));
    score_single_construct_on_landscape(
        &landscape,
        slice.mature_sub,
        Some(parent_label.to_owned()),
        inp.intent,
        sub_layer2.as_ref(),
    )
    .map(|r| r.summary)
}

fn evaluate_pvvep_3d_only_with_explicit_parent<S: VaultStorage>(
    inp: &Pvvep3dOnlyEvalInput<'_>,
    parent: &ResolvedParentChain,
    active_3d: &[Residue],
    cache: &mut ChainVepCache,
) -> Option<Pvvep3dOnlyOutcome> {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let zero_crop = super::outcomes::ExplicitParentGlocalCrop::default();
    let Some(slice) = extract_glocal_vep_explicit_parent_slice(inp, &parent.residues, active_3d)
    else {
        let parent_has_3d = !parent.residues.is_empty()
            && (parent.residues.as_slice() == active_3d
                || project_ref_to_p3d_atoms(inp.p3d, &parent.residues)
                    .iter()
                    .any(Option::is_some));
        if parent_has_3d {
            let pair_id =
                compute_pairwise_indel_consistent_identity(inp.mature_residues, &parent.residues);
            let pct_id = pair_id.pct_id_rounded_1dp();
            if pct_id < MIN_VEP_3D_ONLY_IDENTITY_PCT {
                return Some(Pvvep3dOnlyOutcome {
                    outcome: FitnessEvalOutcome::AbstainedLowIdentity {
                        aligned_pct_id: pct_id,
                        reference: anchor,
                    },
                    glocal_crop: zero_crop,
                });
            }
        }
        return None;
    };
    let aln_stats = analyze_modeled_3d_parent_alignment(&slice, inp.mature_start_offset0);
    let pair_id = compute_pairwise_indel_consistent_identity(slice.mature_sub, slice.parent_sub);
    let pct_id = pair_id.pct_id_rounded_1dp();
    if pair_id.total_mutated_positions > 0 && !aln_stats.has_modeled_mutation {
        return None;
    }
    if pair_id.aligned_positions == 0 || pct_id < MIN_VEP_3D_ONLY_IDENTITY_PCT {
        return Some(Pvvep3dOnlyOutcome {
            outcome: FitnessEvalOutcome::AbstainedLowIdentity {
                aligned_pct_id: pct_id,
                reference: anchor,
            },
            glocal_crop: zero_crop,
        });
    }
    let is_exact_wt = slice.mature_sub == slice.parent_sub;
    let mut summary = if is_exact_wt && inp.preserve_exact_wt_zero_nn {
        build_exact_wt_vep_3d_only_summary(100.0, Some(parent.label.clone()))
    } else {
        score_3d_only_parent_slice::<S>(inp, &parent.label, &slice, cache)?
    };

    if summary.mutated_positions > 0 && !aln_stats.has_modeled_mutation {
        return None;
    }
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
        return Some(Pvvep3dOnlyOutcome {
            outcome: FitnessEvalOutcome::AbstainedLowCoverage {
                aligned_cov_pct,
                reference: anchor,
            },
            glocal_crop: zero_crop,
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
    summary.fitness_source = Some(FitnessSource::Pvvep3dOnly);
    if super::domain_cover::is_exact_wt_zero_point(&summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
    let modeled_aligned_u16 = u16::try_from(parent_scored_cols).unwrap_or(u16::MAX);
    Some(Pvvep3dOnlyOutcome {
        outcome: FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, modeled_aligned_u16),
        glocal_crop: slice.glocal_crop,
    })
}

/// Evaluates standalone `Pvvep3dOnly` single-construct fitness strictly when an explicit
/// `parent` anchor is supplied (`INV-W15A-EXPLICIT-ANCHOR-VEP-2`), returning `None` for
/// unanchored single-sequence queries so auto-matched template differences are never scored
/// as engineered mutations.
pub(crate) fn try_evaluate_pvvep_3d_only_fitness_outcome<S: VaultStorage>(
    inp: &Pvvep3dOnlyEvalInput<'_>,
    cache: &mut ChainVepCache,
) -> Option<Pvvep3dOnlyOutcome> {
    let parent = inp.explicit_parent?;
    if !inp.vep_model.has_struct3d() {
        return None;
    }
    let active_3d = inp.p3d.active_3d_residues();
    if inp.mature_residues.is_empty()
        || active_3d.is_empty()
        || active_3d.len() != inp.p3d.atoms0.len()
        || inp.p3d.atoms0.len() > MAX_VEP_SEQ_LEN
    {
        return None;
    }
    evaluate_pvvep_3d_only_with_explicit_parent::<S>(inp, parent, active_3d, cache)
}

/// Cohesive inputs for Stage-4 `ParentAnchored` `PVVEP08` batch leaderboard scoring.
pub(crate) struct PvvepBatchEvalInput<'a> {
    pub(crate) landscape: &'a PvvepProteinLandscape,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) seqs: &'a [String],
    pub(crate) expressed_parent_residues: Option<&'a [Residue]>,
    pub(crate) site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    pub(crate) invalid_entry_indices: &'a [usize],
    pub(crate) explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
    pub(crate) is_explicit_parent_anchor: bool,
    pub(crate) hoisted_for_ultraconserved: Option<&'a HoistedClusterEpistasisTable>,
    pub(crate) layer2_ctx: Option<&'a AuditIndelLayer2Context>,
}

fn find_cargo_offset_in_expressed(expressed_opt: Option<&[Residue]>, cargo: &[Residue]) -> usize {
    let Some(exp) = expressed_opt else {
        return 0;
    };
    if exp.len() < cargo.len() || cargo.is_empty() {
        return 0;
    }
    exp.windows(cargo.len())
        .position(|w| w == cargo)
        .unwrap_or(0)
}

/// Normalizes a raw batch candidate into the cargo frame of `ref_res` by stripping matching
/// expressed-parent N/C wrappers first and then any non-homologous terminal engineering cassette
/// (`INV-BATCH-TAG-FRAME-1`).
fn normalize_batch_cand_to_cargo_frame<'a>(
    expressed_opt: Option<&[Residue]>,
    cargo_offset0: usize,
    ref_res: &[Residue],
    cand_res: &'a [Residue],
) -> &'a [Residue] {
    if let Some(exp) = expressed_opt
        && exp.len() > ref_res.len()
        && exp.get(cargo_offset0..cargo_offset0 + ref_res.len()) == Some(ref_res)
    {
        let n_prefix = &exp[..cargo_offset0];
        let c_suffix = &exp[cargo_offset0 + ref_res.len()..];
        let mut s = cand_res;
        if !n_prefix.is_empty() && s.len() > n_prefix.len() && s.starts_with(n_prefix) {
            s = &s[n_prefix.len()..];
        }
        if !c_suffix.is_empty() && s.len() > c_suffix.len() && s.ends_with(c_suffix) {
            s = &s[..s.len() - c_suffix.len()];
        }
        if s.len() != cand_res.len() {
            return strip_non_homologous_terminal_cassette_detailed(s, ref_res).slice;
        }
    }
    strip_non_homologous_terminal_cassette_detailed(cand_res, ref_res).slice
}

fn lookup_aligned_site_entry(
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    exp_pos1: ConstructPos1,
) -> Option<Residue3dSiteEntry> {
    let track = site_track?;
    let off = u16::try_from(site_track_offset0_aligned(
        track,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
    )?)
    .ok()?;
    let local1 = exp_pos1
        .get()
        .checked_sub(off)
        .and_then(ConstructPos1::new)?;
    track.get_1based(local1).copied()
}

fn record_sub_disulfide_site(
    disulfide_site: &mut Option<DisulfideBreakSite>,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    exp_pos1: ConstructPos1,
    wt: Residue,
    alt: Residue,
) {
    if disulfide_site.is_none()
        && lookup_aligned_site_entry(site_track, span, exp_pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
    {
        *disulfide_site = Some(DisulfideBreakSite::Sub {
            ref_aa: wt,
            pos: exp_pos1,
            cand_aa: alt,
        });
    }
}

struct ResolvedBatchCandFrame<'a> {
    cand_cargo: &'a [Residue],
    explicit_cargo_pairs: Option<Vec<(u16, u16)>>,
    cassette_edit_positions: Vec<ConstructPos1>,
}

/// Collects sorted, deduplicated expressed-parent 1-based positions of edits occurring strictly
/// outside the cargo window `[cargo_offset0 .. cargo_offset0 + cargo_len)` from an exact
/// [`ExplicitParentEditAlignment`] (`INV-BATCH-TAG-FRAME-1`).
fn collect_cassette_edit_positions(
    edit_align: &ExplicitParentEditAlignment,
    expressed_parent: &[Residue],
    cand_res: &[Residue],
    cargo_offset0: usize,
    cargo_len: usize,
) -> Vec<ConstructPos1> {
    let cargo_end0 = cargo_offset0.saturating_add(cargo_len);
    if cargo_offset0 == 0 && cargo_end0 >= expressed_parent.len() {
        return Vec::new();
    }
    let mut positions: Vec<ConstructPos1> = Vec::new();
    let mut mapped_parent = vec![false; expressed_parent.len()];
    let mut prev_q: Option<usize> = None;
    for &(q_u16, p_u16) in &edit_align.cand_to_parent_pairs {
        let q = usize::from(q_u16);
        let p = usize::from(p_u16);
        if p < mapped_parent.len() {
            mapped_parent[p] = true;
        }
        let in_cassette = p < cargo_offset0 || p >= cargo_end0;
        if let Some(pq) = prev_q
            && q > pq + 1
            && (p <= cargo_offset0 || p > cargo_end0)
            && let Some(anchor) = ConstructPos1::try_from_usize(p.max(1))
        {
            positions.push(anchor);
        }
        if in_cassette
            && let (Some(&c_aa), Some(&p_aa)) = (cand_res.get(q), expressed_parent.get(p))
            && c_aa != p_aa
            && let Some(pos1) = ConstructPos1::try_from_usize(p + 1)
        {
            positions.push(pos1);
        }
        prev_q = Some(q);
    }
    for (p, &mapped) in mapped_parent.iter().enumerate() {
        if !mapped
            && (p < cargo_offset0 || p >= cargo_end0)
            && let Some(pos1) = ConstructPos1::try_from_usize(p + 1)
        {
            positions.push(pos1);
        }
    }
    positions.sort_unstable();
    positions.dedup();
    positions
}

fn resolve_batch_candidate_frame<'a>(
    inp: &PvvepBatchEvalInput<'_>,
    entry_idx: usize,
    track_span: SiteTrackFrameSpan,
    ref_res: &[Residue],
    cand_res: &'a [Residue],
) -> ResolvedBatchCandFrame<'a> {
    if let Some(edit_align) = inp.explicit_edits.and_then(|e| e.get(entry_idx))
        && edit_align.matches_lengths(track_span.raw_parent_len, cand_res.len())
    {
        let expressed_parent = inp.expressed_parent_residues.unwrap_or(ref_res);
        let cassette_edit_positions = collect_cassette_edit_positions(
            edit_align,
            expressed_parent,
            cand_res,
            track_span.cargo_offset0,
            ref_res.len(),
        );
        let mut pairs = Vec::new();
        let win_end0 = track_span.cargo_offset0.saturating_add(ref_res.len());
        if let Some(rebased) =
            edit_align.rebase_for_parent_window(track_span.cargo_offset0..win_end0, &mut pairs)
        {
            let cand_cargo = cand_res
                .get(rebased.cand_start0..rebased.cand_end0)
                .unwrap_or(&[]);
            return ResolvedBatchCandFrame {
                cand_cargo,
                explicit_cargo_pairs: Some(pairs),
                cassette_edit_positions,
            };
        }
        return ResolvedBatchCandFrame {
            cand_cargo: &[],
            explicit_cargo_pairs: Some(Vec::new()),
            cassette_edit_positions,
        };
    }
    let cand_cargo = normalize_batch_cand_to_cargo_frame(
        inp.expressed_parent_residues,
        track_span.cargo_offset0,
        ref_res,
        cand_res,
    );
    ResolvedBatchCandFrame {
        cand_cargo,
        explicit_cargo_pairs: None,
        cassette_edit_positions: Vec::new(),
    }
}

/// Collects strictly increasing 0-based `(cand_cargo_idx, ref_cargo_idx)` anchor pairs uniformly
/// from either `explicit_cargo_pairs` (`mutations`) or `FrameProjection` (`construct_seqs`),
/// guaranteeing `mutations` vs. `construct_seqs` parity (`INV-V60-AUDIT-INDEL-4`).
fn collect_aligned_anchor_pairs(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
) -> Vec<(usize, usize)> {
    let mut anchors = Vec::with_capacity(cand_cargo.len().min(ref_residues.len()));
    let mut next_q = 0usize;
    let mut next_p = 0usize;
    if let Some(pairs) = explicit_cargo_pairs {
        for &(q_u16, p_u16) in pairs {
            let (qi, pi) = (usize::from(q_u16), usize::from(p_u16));
            if qi < cand_cargo.len() && pi < ref_residues.len() && qi >= next_q && pi >= next_p {
                anchors.push((qi, pi));
                next_q = qi + 1;
                next_p = pi + 1;
            }
        }
    } else {
        let proj = FrameProjection::<Construct, Construct>::build(cand_cargo, ref_residues);
        for qi in 0..cand_cargo.len() {
            let Some(p0) = proj.project_raw_0based(qi) else {
                continue;
            };
            let pi = p0.as_usize();
            if pi < ref_residues.len() && qi >= next_q && pi >= next_p {
                anchors.push((qi, pi));
                next_q = qi + 1;
                next_p = pi + 1;
            }
        }
    }
    anchors
}

/// Decomposed per-event representation of an `IndelOrMixed` batch candidate: aligned cargo
/// substitutions (`subs`, scored jointly with full Potts/Hopfield epistasis) plus distinct
/// contiguous `(del_start, del_end, ins_residues)` gap edits (`INV-V60-AUDIT-INDEL-4`).
struct DecomposedBatchIndelEdits {
    subs: Vec<(usize, u8)>,
    gap_edits: Vec<(usize, usize, Vec<Residue>)>,
}

fn decompose_indel_or_mixed_edits(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
) -> DecomposedBatchIndelEdits {
    let anchors = collect_aligned_anchor_pairs(ref_residues, cand_cargo, explicit_cargo_pairs);
    let mut subs = Vec::new();
    let mut gap_edits = Vec::new();
    let mut prev_q_end = 0usize;
    let mut prev_p_end = 0usize;

    for (qi, pi) in anchors {
        if pi > prev_p_end || qi > prev_q_end {
            gap_edits.push((prev_p_end, pi, cand_cargo[prev_q_end..qi].to_vec()));
        }
        if cand_cargo[qi] != ref_residues[pi] {
            let alt_u8 = u8::try_from(cand_cargo[qi].as_usize()).unwrap_or(20);
            subs.push((pi, alt_u8));
        }
        prev_q_end = qi + 1;
        prev_p_end = pi + 1;
    }
    if ref_residues.len() > prev_p_end || cand_cargo.len() > prev_q_end {
        gap_edits.push((
            prev_p_end,
            ref_residues.len(),
            cand_cargo[prev_q_end..].to_vec(),
        ));
    }

    DecomposedBatchIndelEdits { subs, gap_edits }
}

fn collect_mutation_events_from_anchor_pairs(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    anchors: &[(usize, usize)],
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    events: &mut Vec<ConstructMutationEvent>,
    disulfide_site: &mut Option<DisulfideBreakSite>,
) {
    let mut ref_mapped = vec![false; ref_residues.len()];
    let mut prev_q: Option<usize> = None;
    let mut prev_p: Option<usize> = None;
    for &(qi, pi) in anchors {
        if qi >= cand_cargo.len() || pi >= ref_residues.len() {
            continue;
        }
        ref_mapped[pi] = true;
        match prev_q {
            None if qi > 0 => {
                if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(pi)) {
                    events.push(ConstructMutationEvent::InsJunction {
                        after_pos1,
                        inserted_len: u16::try_from(qi).unwrap_or(u16::MAX),
                    });
                }
            }
            Some(pq) if qi > pq + 1 => {
                if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(pi)) {
                    events.push(ConstructMutationEvent::InsJunction {
                        after_pos1,
                        inserted_len: u16::try_from(qi - pq - 1).unwrap_or(u16::MAX),
                    });
                }
            }
            _ => {}
        }
        let q_aa = cand_cargo[qi];
        if q_aa != ref_residues[pi]
            && let Some(exp_pos1) =
                ConstructPos1::try_from_usize(span.cargo_offset0.saturating_add(pi + 1))
        {
            events.push(ConstructMutationEvent::Sub { pos1: exp_pos1 });
            record_sub_disulfide_site(
                disulfide_site,
                site_track,
                span,
                exp_pos1,
                ref_residues[pi],
                q_aa,
            );
        }
        prev_q = Some(qi);
        prev_p = Some(pi);
    }
    match (prev_q, prev_p) {
        (Some(lq), Some(lp)) if lq + 1 < cand_cargo.len() => {
            if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(lp + 1)) {
                events.push(ConstructMutationEvent::InsJunction {
                    after_pos1,
                    inserted_len: u16::try_from(cand_cargo.len() - (lq + 1)).unwrap_or(u16::MAX),
                });
            }
        }
        (None, None) if !cand_cargo.is_empty() => {
            if let Ok(after_pos1) = u16::try_from(span.cargo_offset0) {
                events.push(ConstructMutationEvent::InsJunction {
                    after_pos1,
                    inserted_len: u16::try_from(cand_cargo.len()).unwrap_or(u16::MAX),
                });
            }
        }
        _ => {}
    }
    let mut i = 0usize;
    while i < ref_mapped.len() {
        if ref_mapped[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < ref_mapped.len() && !ref_mapped[i] {
            i += 1;
        }
        if let Ok(start1) = u16::try_from(span.cargo_offset0.saturating_add(start + 1))
            && let Ok(end1) = u16::try_from(span.cargo_offset0.saturating_add(i))
            && start1 <= end1
        {
            events.push(ConstructMutationEvent::DelSpan { start1, end1 });
            if disulfide_site.is_none()
                && (start1..=end1).any(|p| {
                    ConstructPos1::new(p).is_some_and(|exp_pos1| {
                        lookup_aligned_site_entry(site_track, span, exp_pos1)
                            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
                    })
                })
                && let Some(del_span) = ConstructSpan1::from_raw_1based(start1, end1)
            {
                *disulfide_site = Some(DisulfideBreakSite::DelSpan { span: del_span });
            }
        }
    }
}

/// Emits mutation events in **expressed-parent 1-based coordinates** (`1..=span.raw_parent_len`),
/// resolves the first broken 3D disulfide site using frame-checked track alignment, and counts
/// distinct broken intra-chain disulfides via canonical
/// [`count_distinct_broken_intrachain_disulfides_aligned`] (`INV-TRUST-DISULFIDE-LOCK-1`,
/// `INV-W8-3`).
fn collect_mutation_events_and_disulfide_site(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
) -> (Vec<ConstructMutationEvent>, Option<DisulfideBreakSite>, u16) {
    let mut events = Vec::new();
    let mut disulfide_site: Option<DisulfideBreakSite> = None;
    if explicit_cargo_pairs.is_some() || ref_residues.len() != cand_cargo.len() {
        let anchors = collect_aligned_anchor_pairs(ref_residues, cand_cargo, explicit_cargo_pairs);
        collect_mutation_events_from_anchor_pairs(
            ref_residues,
            cand_cargo,
            &anchors,
            site_track,
            span,
            &mut events,
            &mut disulfide_site,
        );
    } else {
        for (idx, (&wt, &alt)) in ref_residues.iter().zip(cand_cargo).enumerate() {
            if wt != alt
                && let Some(exp_pos1) =
                    ConstructPos1::try_from_usize(span.cargo_offset0.saturating_add(idx + 1))
            {
                events.push(ConstructMutationEvent::Sub { pos1: exp_pos1 });
                record_sub_disulfide_site(&mut disulfide_site, site_track, span, exp_pos1, wt, alt);
            }
        }
    }
    let broken_disulfides = site_track.map_or(0, |track| {
        count_distinct_broken_intrachain_disulfides_aligned(
            track,
            &events,
            span.raw_parent_len,
            span.cargo_offset0,
            span.cargo_len,
        )
    });
    (events, disulfide_site, broken_disulfides)
}

/// Single-source-of-truth ultraconserved violation counter across both substitution and indel
/// (`DelSpan { start1, end1 }`) batch VEP scoring paths (`INV-W10-5`).
pub(crate) fn count_ultraconserved_del_span_violations(
    events: &[ConstructMutationEvent],
    cargo_offset0: usize,
    ref_len: usize,
    is_ultraconserved_cargo_pos: impl Fn(usize) -> bool,
) -> u16 {
    let mut count = 0u16;
    for ev in events {
        let ConstructMutationEvent::DelSpan { start1, end1 } = *ev else {
            continue;
        };
        if start1 == 0 || end1 < start1 {
            continue;
        }
        let s0 = usize::from(start1).saturating_sub(1);
        let e0 = usize::from(end1).saturating_sub(1);
        for exp0 in s0..=e0 {
            let Some(cargo_pos) = exp0.checked_sub(cargo_offset0) else {
                continue;
            };
            if cargo_pos < ref_len && is_ultraconserved_cargo_pos(cargo_pos) {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

fn is_del_pos_in_confirmed_terminal_overhang(
    ref_residues: &[Residue],
    overhang_mask: Option<&[bool]>,
    events: &[ConstructMutationEvent],
    cargo_offset0: usize,
    cargo_pos: usize,
) -> bool {
    let Some(mask) = overhang_mask else {
        return false;
    };
    let ref_len = ref_residues.len();
    if mask.len() != ref_len || cargo_pos >= ref_len || !mask[cargo_pos] {
        return false;
    }
    let cargo_end0 = cargo_offset0.saturating_add(ref_len);
    let wt_starts_met = ref_residues.first() == Some(&Residue::M);
    events.iter().any(|ev| {
        let ConstructMutationEvent::DelSpan { start1, end1 } = *ev else {
            return false;
        };
        if start1 == 0 || end1 < start1 {
            return false;
        }
        let s0 = usize::from(start1).saturating_sub(1);
        let e0 = usize::from(end1).saturating_sub(1);
        if e0 < cargo_offset0 || s0 >= cargo_end0 {
            return false;
        }
        let s_cargo = s0.saturating_sub(cargo_offset0);
        let e_cargo_excl = e0
            .saturating_sub(cargo_offset0)
            .min(ref_len.saturating_sub(1))
            .saturating_add(1);
        if cargo_pos < s_cargo || cargo_pos >= e_cargo_excl {
            return false;
        }
        let touches_n = s_cargo == 0 || (s_cargo == 1 && wt_starts_met);
        if touches_n {
            let mut n_end = s_cargo;
            while n_end < e_cargo_excl && mask[n_end] {
                n_end += 1;
            }
            if cargo_pos < n_end {
                return true;
            }
        }
        if e_cargo_excl == ref_len {
            let mut c_start = e_cargo_excl;
            while c_start > s_cargo && mask[c_start - 1] {
                c_start -= 1;
            }
            if cargo_pos >= c_start {
                return true;
            }
        }
        false
    })
}

fn count_ultraconserved_violations(
    ctx: &BatchEntrySharedCtx<'_>,
    substitutions: &[(usize, u8)],
    events: &[ConstructMutationEvent],
    exempt_leader_prefix_end0: usize,
) -> u16 {
    let Some(table) = ctx.inp.hoisted_for_ultraconserved else {
        return 0;
    };
    let landscape = ctx.inp.landscape;
    let ref_residues = &landscape.ref_residues;
    let ref_to_col = ctx.ref_to_col;
    let mut count = 0u16;
    for &(pos, alt_u8) in substitutions {
        let Some(col) = ref_to_col.get(pos).copied().flatten() else {
            continue;
        };
        if pos >= ref_residues.len() {
            continue;
        }
        let Some(alt_aa) = Residue::from_u8(alt_u8) else {
            continue;
        };
        if table
            .ultraconserved_flags
            .get(col)
            .copied()
            .unwrap_or(false)
            && alt_aa
                != table
                    .dominant_residues
                    .get(col)
                    .copied()
                    .unwrap_or(ref_residues[pos])
        {
            count = count.saturating_add(1);
        }
    }
    let cargo_offset0 = ctx.track_span.cargo_offset0;
    let ref_len = ref_residues.len();
    let overhang_mask = ctx
        .inp
        .layer2_ctx
        .and_then(|c| c.overhang_slice_for_len(ref_len));
    let del_count =
        count_ultraconserved_del_span_violations(events, cargo_offset0, ref_len, |cargo_pos| {
            let exempt_leader = cargo_pos < exempt_leader_prefix_end0;
            let exempt_overhang = is_del_pos_in_confirmed_terminal_overhang(
                ref_residues,
                overhang_mask,
                events,
                cargo_offset0,
                cargo_pos,
            );
            !exempt_leader
                && !exempt_overhang
                && ref_to_col
                    .get(cargo_pos)
                    .copied()
                    .flatten()
                    .is_some_and(|col| {
                        table
                            .ultraconserved_flags
                            .get(col)
                            .copied()
                            .unwrap_or(false)
                    })
        });
    count.saturating_add(del_count)
}

fn should_route_batch_to_divergent_ortholog(
    inp: &PvvepBatchEvalInput<'_>,
    cargo_offset0: usize,
    parsed_seqs: &[Option<(String, Vec<Residue>)>],
) -> bool {
    if inp.is_explicit_parent_anchor
        || inp
            .hoisted_for_ultraconserved
            .is_none_or(|h| h.sampled_rows < 2)
    {
        return false;
    }
    let ref_res = &inp.landscape.ref_residues;
    let mut valid_count = 0usize;
    let mut divergent_count = 0usize;
    for item in parsed_seqs.iter().flatten() {
        if item.1.is_empty()
            || pvault_core::biophysics::evaluate_nucleotide_like_sequence(&item.1).is_some()
        {
            continue;
        }
        valid_count += 1;
        let cand_cargo = normalize_batch_cand_to_cargo_frame(
            inp.expressed_parent_residues,
            cargo_offset0,
            ref_res,
            &item.1,
        );
        let pair_id = compute_pairwise_indel_consistent_identity(cand_cargo, ref_res);
        if pair_id.aligned_positions == 0
            || pair_id.pct_id_rounded_1dp() < MIN_CONTEXTUAL_BATCH_PARENT_ID_PCT
        {
            divergent_count += 1;
        }
    }
    valid_count > 0 && divergent_count.saturating_mul(2) >= valid_count
}

fn outlier_batch_entry(
    construct_idx: u16,
    construct_label: String,
    kind: BatchOutlierKind,
) -> ConstructBatchRankEntry {
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx,
        construct_label,
        status: BatchVariantStatus::Outlier(kind),
        mutated_sites: 0,
        ultraconserved_violations: 0,
        unscored_positions: Vec::new(),
        delta_mass_da: None,
        unmodeled_3d_sites: Vec::new(),
        has_outside_primary_3d_domain: false,
        has_template_mismatch_abstained: false,
        site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
    })
}

fn classify_batch_candidate_outlier(
    raw_cand: &[Residue],
    cand_cargo: &[Residue],
    ref_res: &[Residue],
    min_aligned_cols: usize,
) -> Option<BatchOutlierKind> {
    if raw_cand.is_empty() {
        return Some(BatchOutlierKind::EmptySequence);
    }
    if pvault_core::biophysics::evaluate_nucleotide_like_sequence(raw_cand).is_some() {
        return Some(BatchOutlierKind::NucleotideLike);
    }
    if cand_cargo.is_empty() {
        return Some(BatchOutlierKind::UnalignedOutlier);
    }
    let pair_id = compute_pairwise_indel_consistent_identity(cand_cargo, ref_res);
    if usize::from(pair_id.aligned_positions) < min_aligned_cols
        || pair_id.pct_id_rounded_1dp() < MIN_BATCH_CLADE_HOMOLOGY_PCT
    {
        return Some(BatchOutlierKind::UnalignedOutlier);
    }
    None
}

/// Evaluates a `ParentAnchored` batch construct leaderboard (`<= 256` variants) against a single
/// cached [`PvvepProteinLandscape`], returning `Ok(None)` cleanly when an unanchored batch is
/// `DivergentOrtholog` so the caller routes to clade-level analytical MSA scoring.
pub(crate) fn evaluate_pvvep_batch_leaderboard(
    inp: &PvvepBatchEvalInput<'_>,
) -> anyhow::Result<Option<(BatchLeaderboardMeta, Vec<ConstructBatchRankEntry>)>> {
    validate_batch_construct_seqs(inp.seqs)?;

    let mut parsed_entries: Vec<Option<(String, Vec<Residue>)>> =
        Vec::with_capacity(inp.seqs.len());
    for (idx, raw) in inp.seqs.iter().enumerate() {
        if inp.invalid_entry_indices.binary_search(&idx).is_ok() {
            parsed_entries.push(None);
        } else {
            let (label, residues) = parse_labeled_construct_sequence_tolerant(raw, idx)?;
            parsed_entries.push(Some((label, residues)));
        }
    }

    let landscape = inp.landscape;
    let ref_res = &landscape.ref_residues;
    let cargo_offset0 = find_cargo_offset_in_expressed(inp.expressed_parent_residues, ref_res);
    if should_route_batch_to_divergent_ortholog(inp, cargo_offset0, &parsed_entries) {
        return Ok(None);
    }

    let raw_parent_len = inp
        .expressed_parent_residues
        .map_or(ref_res.len(), <[Residue]>::len);
    let track_span = SiteTrackFrameSpan {
        raw_parent_len,
        cargo_offset0,
        cargo_len: ref_res.len(),
    };
    let disulfide_redox = DisulfideRedoxState::from_oxidizing(
        inp.query.intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
    );
    let ref_to_col = inp
        .hoisted_for_ultraconserved
        .map_or_default(|h| project_ref_to_centroid_cols(ref_res, &h.centroid_residues));
    let entry_ctx = BatchEntrySharedCtx {
        inp,
        track_span,
        ref_to_col: &ref_to_col,
        parent_mono_da: monoisotopic_mass_da_for_residues(
            inp.expressed_parent_residues.unwrap_or(ref_res),
        ),
        disulfide_redox,
        min_aligned_cols: usize::from(min_batch_aligned_cols(ref_res.len())),
    };
    let mut entries = Vec::with_capacity(inp.seqs.len());
    for (idx, parsed_opt) in parsed_entries.into_iter().enumerate() {
        entries.push(evaluate_one_batch_candidate(&entry_ctx, idx, parsed_opt));
    }

    sort_and_rank_batch_entries(&mut entries);
    let multi_mutant_mode =
        detect_batch_multi_mutant_mode(&entries, landscape.has_evo() || landscape.has_3d());
    let mut epistemic_note =
        BatchLeaderboardMeta::build_epistemic_note(landscape.fitness_source, &entries);
    let any_cytosolic_leader_excised = entries.iter().any(|e| {
        e.site
            .as_deref()
            .is_some_and(|s| s.contains("cytosolic_leader_excision_exempt"))
    });
    if any_cytosolic_leader_excised
        && let Some(leader) = inp.layer2_ctx.and_then(|c| c.predicted_leader)
    {
        let leader_note = format!(
            "Intent-aware cytosolic leader excision exempted predicted {} {} (1..={}) deletion(s) from trafficking-loss evolutionary penalty; full evolutionary penalty applies under secreted/membrane intent.",
            pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL,
            leader.kind.display_label(),
            leader.end_1based.get(),
        );
        epistemic_note = Some(match epistemic_note {
            Some(existing) => format!("{existing} {leader_note}"),
            None => leader_note,
        });
    }
    let meta = BatchLeaderboardMeta {
        ranking_mode: BatchRankingMode::ParentAnchored,
        fitness_source: landscape.fitness_source,
        msa_neff: landscape.has_evo().then_some(landscape.neff),
        vep_model: Some(landscape.vep_model_label.clone()),
        multi_mutant_mode,
        epistemic_note,
        score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
        score_thresholds_nats: Some(pvault_core::epistasis::ScoreThresholdsNatsDto::canonical()),
        site_legend: BatchLeaderboardMeta::build_site_legend(&entries),
    };
    Ok(Some((meta, entries)))
}

fn evaluate_one_batch_candidate(
    ctx: &BatchEntrySharedCtx<'_>,
    idx: usize,
    parsed_opt: Option<(String, Vec<Residue>)>,
) -> ConstructBatchRankEntry {
    let construct_idx = u16::try_from(idx).unwrap_or(u16::MAX);
    let Some((label, cand_res)) = parsed_opt else {
        return outlier_batch_entry(
            construct_idx,
            format!("variant_{}", idx + 1),
            BatchOutlierKind::InvalidSequenceInput,
        );
    };
    let ref_res = &ctx.inp.landscape.ref_residues;
    let resolved = resolve_batch_candidate_frame(ctx.inp, idx, ctx.track_span, ref_res, &cand_res);
    if let Some(outlier_kind) = classify_batch_candidate_outlier(
        &cand_res,
        resolved.cand_cargo,
        ref_res,
        ctx.min_aligned_cols,
    ) {
        return outlier_batch_entry(construct_idx, label, outlier_kind);
    }

    let (events, disulfide_break_site, broken_disulfides) =
        collect_mutation_events_and_disulfide_site(
            ref_res,
            resolved.cand_cargo,
            resolved.explicit_cargo_pairs.as_deref(),
            ctx.inp.site_track,
            ctx.track_span,
        );
    let delta_mass_da = compute_cand_delta_mass_da_with_redox(
        &cand_res,
        ctx.parent_mono_da,
        broken_disulfides,
        ctx.disulfide_redox,
    );
    score_single_batch_entry(
        ctx,
        BatchCandidateView {
            construct_idx,
            construct_label: label,
            cand_res: resolved.cand_cargo,
            events: &events,
            explicit_cargo_pairs: resolved.explicit_cargo_pairs.as_deref(),
            cassette_edit_positions: &resolved.cassette_edit_positions,
            disulfide_break_site,
            delta_mass_da,
        },
    )
}

struct BatchEntrySharedCtx<'a> {
    inp: &'a PvvepBatchEvalInput<'a>,
    track_span: SiteTrackFrameSpan,
    ref_to_col: &'a [Option<usize>],
    parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
    min_aligned_cols: usize,
}

struct BatchCandidateView<'a> {
    construct_idx: u16,
    construct_label: String,
    cand_res: &'a [Residue],
    events: &'a [ConstructMutationEvent],
    explicit_cargo_pairs: Option<&'a [(u16, u16)]>,
    cassette_edit_positions: &'a [ConstructPos1],
    disulfide_break_site: Option<DisulfideBreakSite>,
    delta_mass_da: Option<f64>,
}

fn classify_batch_candidate_edits(
    cand: &BatchCandidateView<'_>,
    ref_residues: &[Residue],
) -> PairwiseEditClassification {
    let has_indel = cand.events.iter().any(|ev| {
        matches!(
            ev,
            ConstructMutationEvent::DelSpan { .. } | ConstructMutationEvent::InsJunction { .. }
        )
    });
    if has_indel || cand.cand_res.len() != ref_residues.len() {
        let mutated_positions: u16 = cand
            .events
            .iter()
            .map(|ev| match *ev {
                ConstructMutationEvent::Sub { .. } => 1u16,
                ConstructMutationEvent::DelSpan { start1, end1 } => {
                    end1.saturating_sub(start1).saturating_add(1)
                }
                ConstructMutationEvent::InsJunction { inserted_len, .. } => inserted_len,
            })
            .fold(0u16, u16::saturating_add)
            .max(1);
        return PairwiseEditClassification::IndelOrMixed {
            mutated_positions,
            reference_pct_id: 0.0,
        };
    }
    classify_pairwise_edits(cand.cand_res, ref_residues)
}

fn score_single_batch_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    match classify_batch_candidate_edits(&cand, &landscape.ref_residues) {
        PairwiseEditClassification::ExactWt => {
            // Cassette-only mutations (zero cargo edits, >= 1 outside-cargo edit) MUST report
            // `UnscoredOutsideCoverage` with expressed-frame `unscored_positions`, never false WT.
            if !cand.cassette_edit_positions.is_empty() {
                return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
                    construct_idx: cand.construct_idx,
                    construct_label: cand.construct_label,
                    status: BatchVariantStatus::UnscoredOutsideCoverage,
                    mutated_sites: u16::try_from(cand.cassette_edit_positions.len())
                        .unwrap_or(u16::MAX),
                    ultraconserved_violations: 0,
                    unscored_positions: cand.cassette_edit_positions.to_vec(),
                    delta_mass_da: cand.delta_mass_da,
                    unmodeled_3d_sites: Vec::new(),
                    has_outside_primary_3d_domain: false,
                    has_template_mismatch_abstained: false,
                    site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
                });
            }
            scored_batch_rank_entry(ScoredBatchEntrySpec {
                construct_idx: cand.construct_idx,
                construct_label: cand.construct_label,
                ranking_mode: BatchRankingMode::ParentAnchored,
                mutated_sites: 0,
                scored_edit_count: 0,
                scores: ParentAnchoredAxisScores {
                    evo_delta_e: landscape.has_evo().then_some(0.0),
                    delta_e_epistatic: Some(0.0),
                    delta_e_epi_struct3d: None,
                    delta_e_epi_evo: None,
                    struct3d_delta_e: landscape.has_3d().then_some(0.0),
                    composite_score: Some(0.0),
                },
                ultraconserved_violations: 0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                unscored_positions: Vec::new(),
                primary_edit: None,
                disulfide_break_site: None,
                disulfide_break_individual_score: None,
                site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
                delta_mass_da: cand.delta_mass_da,
                unmodeled_3d_sites: Vec::new(),
                has_outside_primary_3d_domain: false,
                has_template_mismatch_abstained: false,
            })
        }
        PairwiseEditClassification::PureSubstitutions(muts) => {
            score_batch_substitution_entry(ctx, cand, &muts)
        }
        PairwiseEditClassification::IndelOrMixed {
            mutated_positions, ..
        } => score_batch_indel_entry(ctx, cand, mutated_positions),
    }
}

/// Applies apo-barrel 3D abstention for batch substitutions whose mutated sites all disrupt a
/// `COVALENT_PTM_CHROMOPHORE` triad (`INV-W11B-GFP-TRIAD-GUARD-4`):
/// - When Evo/MSA is active & finite, clears `struct3d_delta_e` to `None` and restores exact
///   unblended `delta_e_indep + delta_e_epistatic == delta_e_total` so triad-breaking mutations
///   (`Y66A`, `G67A`) retain strongly deleterious ranking and returns `true`.
/// - When Evo/MSA is absent (`Pvvep3dOnly`), returns `false` so the caller fails closed to
///   `UnscoredOutsideCoverage` without leaking a rejected apo-barrel 3D score.
#[must_use]
fn apply_batch_chromophore_triad_abstention(scored: &mut LandscapeSubScore) -> bool {
    if let (Some(evo_indep), Some(evo_tot)) = (
        scored.evo_indep_nats.filter(|v| v.is_finite()),
        scored.evo_total_nats.filter(|v| v.is_finite()),
    ) {
        scored.struct3d_delta_e = None;
        scored.delta_e_indep = evo_indep;
        scored.delta_e_epistatic =
            PvvepProteinLandscape::f64_to_clean_f32(f64::from(evo_tot) - f64::from(evo_indep));
        scored.delta_e_epi_struct3d = None;
        scored.delta_e_epi_evo = scored.delta_e_epi_evo.map(|_| scored.delta_e_epistatic);
        scored.delta_e_total = evo_tot;
        true
    } else {
        false
    }
}

fn collect_sorted_batch_unscored_positions(
    cassette_edit_positions: &[ConstructPos1],
    cargo_offset0: usize,
    muts: impl Iterator<Item = usize>,
) -> Vec<ConstructPos1> {
    let mut unscored_positions: Vec<ConstructPos1> = cassette_edit_positions.to_vec();
    unscored_positions
        .extend(muts.filter_map(|p| ConstructPos1::try_from_usize(cargo_offset0 + p + 1)));
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    unscored_positions
}

fn score_batch_sub_with_chromophore_guard(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    muts: &[(usize, u8)],
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> Option<LandscapeSubScore> {
    let all_muts_disrupt_chromophore =
        batch_events_all_disrupt_chromophore(ctx, cand, guards, triad_mode);
    ctx.inp
        .landscape
        .score_substitutions(muts)
        .and_then(|mut s| {
            if all_muts_disrupt_chromophore && !apply_batch_chromophore_triad_abstention(&mut s) {
                return None;
            }
            Some(s)
        })
}

/// Closed 1-byte per-site 3D coverage classifier (`INV-W13-OUTSIDE-PRIMARY-3D-5`, `A5`):
/// distinguishes residues scored in the primary `PVVEP07` 3D landscape, residues modeled by a
/// secondary projected domain (e.g., `TP53` tetramerization helix `1C26_A` while `PVVEP07` scores
/// DBD `5MCT_A`), and true unmodeled backbone/IDR gaps (e.g., `TP53 P72R`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Site3dCoverageState {
    Primary3dScored = 1,
    SecondaryProjected3dDomain = 2,
    UnmodeledBackboneGap = 3,
}

const _: () = assert!(core::mem::size_of::<Site3dCoverageState>() == 1);

#[inline]
#[must_use]
fn classify_site_3d_coverage_state(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    cargo_pos0: usize,
) -> Site3dCoverageState {
    if !landscape.has_3d() {
        return Site3dCoverageState::Primary3dScored;
    }
    // Primary AFDB low-pLDDT (`c_3d <= 0.0`) sites mapped onto the primary template under
    // `PvvepDual3dEvo` MUST remain `UnmodeledBackboneGap` and NEVER be misclassified as a
    // `SecondaryProjected3dDomain` (`INV-V82-POE-FUSION-1`).
    if landscape.is_site_primary_zero_c3d_dual(cargo_pos0) {
        return Site3dCoverageState::UnmodeledBackboneGap;
    }
    if landscape.is_site_covered_by_3d(cargo_pos0) {
        return Site3dCoverageState::Primary3dScored;
    }
    let exp0 = cargo_offset0.saturating_add(cargo_pos0);
    if site_track.is_some_and(|t| t.has_modeled_3d_at_0based(exp0)) {
        Site3dCoverageState::SecondaryProjected3dDomain
    } else {
        Site3dCoverageState::UnmodeledBackboneGap
    }
}

struct Batch3dSiteCoveragePartition {
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_outside_primary_3d_domain: bool,
}

fn partition_batch_3d_coverage_sites(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    muts: &[(usize, u8)],
) -> Batch3dSiteCoveragePartition {
    if !landscape.has_3d() {
        return Batch3dSiteCoveragePartition {
            unmodeled_3d_sites: Vec::new(),
            has_outside_primary_3d_domain: false,
        };
    }
    let mut unmodeled_3d_sites = Vec::new();
    let mut has_outside_primary_3d_domain = false;
    for &(p, _) in muts {
        match classify_site_3d_coverage_state(landscape, site_track, cargo_offset0, p) {
            Site3dCoverageState::Primary3dScored => {}
            Site3dCoverageState::SecondaryProjected3dDomain => {
                has_outside_primary_3d_domain = true;
            }
            Site3dCoverageState::UnmodeledBackboneGap => {
                if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + p + 1) {
                    unmodeled_3d_sites.push(pos1);
                }
            }
        }
    }
    Batch3dSiteCoveragePartition {
        unmodeled_3d_sites,
        has_outside_primary_3d_domain,
    }
}

fn build_unscored_batch_sub_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    muts: &[(usize, u8)],
    total_mutated_sites: u16,
    ultra_viol: u16,
    coverage: Batch3dSiteCoveragePartition,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let unscored_positions = collect_sorted_batch_unscored_positions(
        cand.cassette_edit_positions,
        ctx.track_span.cargo_offset0,
        muts.iter().map(|&(p, _)| p),
    );
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        status: BatchVariantStatus::UnscoredOutsideCoverage,
        mutated_sites: total_mutated_sites,
        ultraconserved_violations: ultra_viol,
        unscored_positions,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: muts
            .iter()
            .any(|&(p, _)| landscape.is_site_template_mismatch(p)),
        site_annotation,
    })
}

#[inline]
fn classify_batch_sub_effect_class(
    landscape: &PvvepProteinLandscape,
    scored: &LandscapeSubScore,
    base_guards: EffectClassStructuralGuards,
    has_unmodeled_3d_sites: bool,
) -> MutationalEffectClass {
    let guards =
        if landscape.fitness_source == FitnessSource::PvvepDual3dEvo && has_unmodeled_3d_sites {
            base_guards.with_unmodeled_3d_gap()
        } else {
            base_guards
        };
    MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: scored.delta_e_total,
        msa_total_delta_e: scored.evo_total_nats,
        struct3d_delta_e: scored.struct3d_delta_e,
        fitness_source: landscape.fitness_source,
        guards,
    })
}

fn score_batch_substitution_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    muts: &[(usize, u8)],
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let ref_res = &landscape.ref_residues;
    let total_mutated_sites = u16::try_from(
        muts.len()
            .saturating_add(cand.cassette_edit_positions.len()),
    )
    .unwrap_or(u16::MAX);
    let triad_mode = ChromophoreTriadCheckMode::BatchParentTrack {
        parent_cargo_residues: ref_res,
        cargo_offset0: ctx.track_span.cargo_offset0,
        cargo_subs: muts,
    };
    let site_annotation = resolve_batch_site_annotation_with_chromophore(
        ctx.inp.site_track,
        cand.events,
        total_mutated_sites,
        ctx.track_span,
        triad_mode,
    );
    let coverage = partition_batch_3d_coverage_sites(
        landscape,
        ctx.inp.site_track,
        ctx.track_span.cargo_offset0,
        muts,
    );
    let ultra_viol = count_ultraconserved_violations(ctx, muts, &[], 0);
    let Some(scored) = score_batch_sub_with_chromophore_guard(
        ctx,
        &cand,
        muts,
        site_annotation.guards,
        triad_mode,
    ) else {
        return build_unscored_batch_sub_entry(
            ctx,
            cand,
            muts,
            total_mutated_sites,
            ultra_viol,
            coverage,
            site_annotation,
        );
    };
    let unscored_positions = collect_sorted_batch_unscored_positions(
        cand.cassette_edit_positions,
        ctx.track_span.cargo_offset0,
        muts.iter()
            .filter(|&&(p, _)| !landscape.can_score_site(p))
            .map(|&(p, _)| p),
    );
    let scored_edit_count = total_mutated_sites
        .saturating_sub(u16::try_from(unscored_positions.len()).unwrap_or(u16::MAX));
    let effect_class = classify_batch_sub_effect_class(
        landscape,
        &scored,
        site_annotation.guards,
        !coverage.unmodeled_3d_sites.is_empty(),
    );
    let (primary_edit, worst_sub_disulfide) = select_batch_substitution_primary_edit(
        landscape,
        ref_res,
        ctx.inp.site_track,
        ctx.track_span,
        muts,
        &scored,
    );
    let (disulfide_break_site, disulfide_break_individual_score) = worst_sub_disulfide
        .map_or((cand.disulfide_break_site, None), |(s, d)| {
            (Some(s), Some(d))
        });
    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        ranking_mode: BatchRankingMode::ParentAnchored,
        mutated_sites: total_mutated_sites,
        scored_edit_count,
        scores: ParentAnchoredAxisScores {
            evo_delta_e: scored.evo_total_nats,
            delta_e_epistatic: Some(scored.delta_e_epistatic),
            delta_e_epi_struct3d: scored.delta_e_epi_struct3d,
            delta_e_epi_evo: scored.delta_e_epi_evo,
            struct3d_delta_e: scored.struct3d_delta_e,
            composite_score: Some(scored.delta_e_total),
        },
        ultraconserved_violations: ultra_viol,
        effect_class: Some(effect_class),
        unscored_positions,
        primary_edit,
        disulfide_break_site,
        disulfide_break_individual_score,
        site_annotation,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: scored.has_template_mismatch_abstained,
    })
}

/// Selects the canonical `primary_edit` and worst individual SS-break substitution (if any) for
/// single- and multi-mutant `ParentAnchored` batch substitutions (`INV-W4C-PRIMARY-EDIT-4`,
/// `INV-VEP-CALIBRATION-UNITS-1`, `INV-W12-UNANCHORED-AND-VEP-HONESTY-6`):
/// - Single substitution: uses the variant's exact unit-homogeneous display score (`struct3d_delta_e`
///   in nats under `Pvvep3dOnly`, `delta_e_total` in bits otherwise).
/// - Multi-mutant (`>= 2` edits): evaluates each individual substitution through polarity-aware
///   [`PrimaryEditTracker::resolve_for_combined`] so beneficial multi-mutants (e.g., eGFP
///   `F64L:S65T`) attribute the strongest positive driver while deleterious multi-mutants attribute
///   the worst negative driver, AND tracks the worst individual SS-break site with its own single-
///   edit display score (e.g., TEM-1 `C75A:C121A` -> `C121A` with its own score, never the combined
///   double-mutant total).
fn select_batch_substitution_primary_edit(
    landscape: &PvvepProteinLandscape,
    ref_res: &[Residue],
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    muts: &[(usize, u8)],
    combined: &LandscapeSubScore,
) -> (
    Option<PrimaryEditCandidate>,
    Option<(DisulfideBreakSite, f32)>,
) {
    let style = if landscape.fitness_source == FitnessSource::Pvvep3dOnly {
        PrimaryEditSubStyle::Struct3dOnlyNats
    } else {
        PrimaryEditSubStyle::Nats
    };
    let display_for = |score: &LandscapeSubScore| -> f32 {
        if style == PrimaryEditSubStyle::Struct3dOnlyNats {
            score.struct3d_delta_e.unwrap_or(score.delta_e_total)
        } else {
            score.delta_e_total
        }
    };
    if let &[first] = muts {
        let (pos, alt_u8) = first;
        let Some(pos1) = ConstructPos1::try_from_usize(span.cargo_offset0 + pos + 1) else {
            return (None, None);
        };
        let Some(alt) = Residue::from_u8(alt_u8) else {
            return (None, None);
        };
        let disp = display_for(combined);
        let ss_site = lookup_aligned_site_entry(site_track, span, pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
            .then_some((
                DisulfideBreakSite::Sub {
                    ref_aa: ref_res[pos],
                    pos: pos1,
                    cand_aa: alt,
                },
                disp,
            ));
        return (
            Some(PrimaryEditCandidate::Substitution {
                ref_aa: ref_res[pos],
                pos: pos1,
                cand_aa: alt,
                score_bits: combined.delta_e_total,
                display_score: disp,
                style,
            }),
            ss_site,
        );
    }
    let mut tracker = PrimaryEditTracker::default();
    let mut worst_ss: Option<(DisulfideBreakSite, f32, f32)> = None;
    for &(pos, alt_u8) in muts {
        let Some(pos1) = ConstructPos1::try_from_usize(span.cargo_offset0 + pos + 1) else {
            continue;
        };
        let Some(alt) = Residue::from_u8(alt_u8) else {
            continue;
        };
        let Some(mut site) = landscape.score_substitutions(&[(pos, alt_u8)]) else {
            continue;
        };
        if combined.struct3d_delta_e.is_none()
            && landscape.has_3d()
            && let (Some(evo_indep), Some(evo_tot)) = (
                site.evo_indep_nats.filter(|v| v.is_finite()),
                site.evo_total_nats.filter(|v| v.is_finite()),
            )
        {
            site.struct3d_delta_e = None;
            site.delta_e_indep = evo_indep;
            site.delta_e_epistatic =
                PvvepProteinLandscape::f64_to_clean_f32(f64::from(evo_tot) - f64::from(evo_indep));
            site.delta_e_total = evo_tot;
        }
        let disp = display_for(&site);
        if lookup_aligned_site_entry(site_track, span, pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
        {
            let cand_ss = DisulfideBreakSite::Sub {
                ref_aa: ref_res[pos],
                pos: pos1,
                cand_aa: alt,
            };
            let replace_ss = worst_ss
                .as_ref()
                .is_none_or(|(_, prev_bits, _)| site.delta_e_total.total_cmp(prev_bits).is_lt());
            if replace_ss {
                worst_ss = Some((cand_ss, site.delta_e_total, disp));
            }
        }
        tracker.observe(PrimaryEditCandidate::Substitution {
            ref_aa: ref_res[pos],
            pos: pos1,
            cand_aa: alt,
            score_bits: site.delta_e_total,
            display_score: disp,
            style,
        });
    }
    (
        tracker.resolve_for_combined(combined.delta_e_total),
        worst_ss.map(|(s, _, disp)| (s, disp)),
    )
}

fn extend_batch_3d_coverage_with_indel_events(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    events: &[ConstructMutationEvent],
    exempt_leader_prefix_end0: usize,
    coverage: &mut Batch3dSiteCoveragePartition,
) {
    if !landscape.has_3d() {
        return;
    }
    let mut observe = |cargo_pos0: usize| match classify_site_3d_coverage_state(
        landscape,
        site_track,
        cargo_offset0,
        cargo_pos0,
    ) {
        Site3dCoverageState::Primary3dScored => {}
        Site3dCoverageState::SecondaryProjected3dDomain => {
            coverage.has_outside_primary_3d_domain = true;
        }
        Site3dCoverageState::UnmodeledBackboneGap => {
            if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + cargo_pos0 + 1) {
                coverage.unmodeled_3d_sites.push(pos1);
            }
        }
    };
    for ev in events {
        match *ev {
            ConstructMutationEvent::DelSpan { start1, end1 } if start1 > 0 && end1 >= start1 => {
                let s0 = usize::from(start1).saturating_sub(1);
                let e0 = usize::from(end1).saturating_sub(1);
                for exp0 in s0..=e0 {
                    if let Some(p) = exp0.checked_sub(cargo_offset0)
                        && p >= exempt_leader_prefix_end0
                    {
                        observe(p);
                    }
                }
            }
            ConstructMutationEvent::InsJunction { after_pos1, .. } if after_pos1 > 0 => {
                if let Some(p) = usize::from(after_pos1)
                    .saturating_sub(1)
                    .checked_sub(cargo_offset0)
                {
                    observe(p);
                }
            }
            _ => {}
        }
    }
    coverage.unmodeled_3d_sites.sort_unstable();
    coverage.unmodeled_3d_sites.dedup();
}

struct BatchIndelPrimaryEditInput<'a> {
    landscape: &'a PvvepProteinLandscape,
    site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    subs: &'a [(usize, u8)],
    sub_scored_opt: Option<LandscapeSubScore>,
    gap_edits: &'a [(usize, usize, Vec<Residue>)],
    gap_scores: &'a [f32],
    combined_score: f32,
}

fn select_batch_indel_primary_edit(
    inp: &BatchIndelPrimaryEditInput<'_>,
) -> (
    Option<PrimaryEditCandidate>,
    Option<(DisulfideBreakSite, f32)>,
) {
    let landscape = inp.landscape;
    let cargo_offset0 = inp.span.cargo_offset0;
    let mut tracker = PrimaryEditTracker::default();
    let mut worst_sub_ss = None;
    if let Some(sub_combined) = inp.sub_scored_opt {
        let (sub_primary, sub_ss) = select_batch_substitution_primary_edit(
            landscape,
            &landscape.ref_residues,
            inp.site_track,
            inp.span,
            inp.subs,
            &sub_combined,
        );
        worst_sub_ss = sub_ss;
        if let Some(sp) = sub_primary {
            tracker.observe(sp);
        }
    }
    for (&(del_start, del_end, ref ins_residues), &gap_bits) in
        inp.gap_edits.iter().zip(inp.gap_scores.iter())
    {
        if del_end > del_start {
            if let (Ok(start1), Ok(end1)) = (
                u16::try_from(cargo_offset0.saturating_add(del_start + 1)),
                u16::try_from(cargo_offset0.saturating_add(del_end)),
            ) && let Some(span) = ConstructSpan1::from_raw_1based(start1, end1)
            {
                let kind = if landscape.fitness_source == FitnessSource::Pvvep3dOnly {
                    PrimaryEditIndelKind::Struct3dCoreDel { span }
                } else {
                    PrimaryEditIndelKind::Del { span }
                };
                tracker.observe(PrimaryEditCandidate::Indel {
                    kind,
                    score_bits: gap_bits,
                });
            }
        } else if !ins_residues.is_empty()
            && let Ok(after_raw) = u16::try_from(cargo_offset0.saturating_add(del_start).max(1))
            && let Some(after) = ConstructPos1::new(after_raw)
            && let Some(ins_len) =
                core::num::NonZeroU16::new(u16::try_from(ins_residues.len()).unwrap_or(u16::MAX))
        {
            tracker.observe(PrimaryEditCandidate::Indel {
                kind: PrimaryEditIndelKind::Ins {
                    after,
                    inserted_len: ins_len,
                },
                score_bits: gap_bits,
            });
        }
    }
    (
        tracker.resolve_for_combined(inp.combined_score),
        worst_sub_ss,
    )
}

struct UnscoredIndelEntryInput<'a> {
    cand: BatchCandidateView<'a>,
    total_mutated_sites: u16,
    ultra_viol: u16,
    unscored_subs: &'a [(usize, u8)],
    cargo_offset0: usize,
    coverage: Batch3dSiteCoveragePartition,
    has_template_mismatch: bool,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
}

fn unscored_indel_batch_entry(inp: UnscoredIndelEntryInput<'_>) -> ConstructBatchRankEntry {
    let mut unscored_positions = inp.cand.cassette_edit_positions.to_vec();
    if !inp.unscored_subs.is_empty() {
        unscored_positions.extend(
            inp.unscored_subs
                .iter()
                .filter_map(|&(p, _)| ConstructPos1::try_from_usize(inp.cargo_offset0 + p + 1)),
        );
        unscored_positions.sort_unstable();
        unscored_positions.dedup();
    }
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx: inp.cand.construct_idx,
        construct_label: inp.cand.construct_label,
        status: BatchVariantStatus::UnscoredOutsideCoverage,
        mutated_sites: inp.total_mutated_sites,
        ultraconserved_violations: inp.ultra_viol,
        unscored_positions,
        delta_mass_da: inp.cand.delta_mass_da,
        unmodeled_3d_sites: inp.coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: inp.coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: inp.has_template_mismatch,
        site_annotation: inp.site_annotation,
    })
}

struct BatchIndelLayer2Resolution {
    excised_leader: Option<AuditPredictedLeaderSpan>,
    exempt_leader_prefix_end0: usize,
    all_gaps_pure_leader_excision: bool,
}

fn resolve_batch_indel_layer2(
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    predicted_leader: Option<AuditPredictedLeaderSpan>,
    ref_residues: &[Residue],
    gap_edits: &[(usize, usize, Vec<Residue>)],
) -> BatchIndelLayer2Resolution {
    let mut excised_leader = None;
    let mut exempt_leader_prefix_end0 = 0usize;
    let mut all_pure = !gap_edits.is_empty();
    for (del_start, del_end, ins_residues) in gap_edits {
        match classify_cytosolic_leader_excision(
            intent,
            predicted_leader,
            ref_residues,
            *del_start,
            *del_end,
            ins_residues,
        ) {
            LeaderExcisionOutcome::PureLeaderExcision { leader } => {
                excised_leader = Some(leader);
                exempt_leader_prefix_end0 = exempt_leader_prefix_end0.max(*del_end);
            }
            LeaderExcisionOutcome::LeaderPlusMatureRemainder {
                leader,
                remainder_del_start,
                ..
            } => {
                excised_leader = Some(leader);
                exempt_leader_prefix_end0 = exempt_leader_prefix_end0.max(remainder_del_start);
                all_pure = false;
            }
            LeaderExcisionOutcome::NotApplicable => {
                all_pure = false;
            }
        }
    }
    BatchIndelLayer2Resolution {
        excised_leader,
        exempt_leader_prefix_end0,
        all_gaps_pure_leader_excision: all_pure,
    }
}

fn format_site_with_cytosolic_leader_provenance(
    existing: Option<String>,
    kind: AuditPredictedLeaderKind,
) -> String {
    const EXEMPT_TOKEN: &str = "cytosolic_leader_excision_exempt";
    let tag = kind.site_tag();
    let mut out = existing.unwrap_or_default();
    let has_tag = out
        .split([',', ';', ' '])
        .any(|tok| tok.trim().eq_ignore_ascii_case(tag));
    if !has_tag {
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(tag);
    }
    if !out.contains(EXEMPT_TOKEN) {
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(EXEMPT_TOKEN);
    }
    out
}

fn format_pure_leader_excision_primary_edit(
    cargo_offset0: usize,
    gap_edits: &[(usize, usize, Vec<Residue>)],
) -> Option<String> {
    let &(del_start, del_end, _) = gap_edits.first()?;
    if del_end <= del_start {
        return None;
    }
    let s1 = cargo_offset0.saturating_add(del_start + 1);
    let e1 = cargo_offset0.saturating_add(del_end);
    if s1 == e1 {
        Some(format!("del{s1} (leader_excised, +0.00)"))
    } else {
        Some(format!("del{s1}-{e1} (leader_excised, +0.00)"))
    }
}

struct DecomposedIndelScores {
    sub_scored: Option<LandscapeSubScore>,
    total_bits: f32,
    gap_scores: Vec<f32>,
}

fn score_decomposed_indel_events(
    landscape: &PvvepProteinLandscape,
    subs: &[(usize, u8)],
    gap_edits: &[(usize, usize, Vec<Residue>)],
    abstain_sub_3d_chromophore: bool,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    layer2_ctx: Option<&AuditIndelLayer2Context>,
) -> Result<DecomposedIndelScores, bool> {
    let sub_scored = if subs.is_empty() {
        None
    } else {
        let mut s = landscape.score_substitutions(subs).ok_or(true)?;
        if abstain_sub_3d_chromophore && !apply_batch_chromophore_triad_abstention(&mut s) {
            return Err(true);
        }
        Some(s)
    };
    let overhang_mask =
        layer2_ctx.and_then(|c| c.overhang_slice_for_len(landscape.ref_residues.len()));
    let predicted_leader = layer2_ctx.and_then(|c| c.predicted_leader);
    let mut total_bits_f64 = sub_scored.map_or(0.0_f64, |s| f64::from(s.delta_e_total));
    let mut gap_scores: Vec<f32> = Vec::with_capacity(gap_edits.len());
    for (del_start, del_end, ins_residues) in gap_edits {
        let gap_bits = match classify_cytosolic_leader_excision(
            intent,
            predicted_leader,
            &landscape.ref_residues,
            *del_start,
            *del_end,
            ins_residues,
        ) {
            LeaderExcisionOutcome::PureLeaderExcision { .. } => 0.0_f32,
            LeaderExcisionOutcome::LeaderPlusMatureRemainder {
                remainder_del_start,
                remainder_del_end,
                ..
            } => landscape
                .score_indel_span_bits_with_policy(
                    remainder_del_start,
                    remainder_del_end,
                    &[],
                    AuditIndelPolicy {
                        overhang_mask,
                        exempt_n_prefix_end: remainder_del_start,
                    },
                )
                .ok_or(false)?,
            LeaderExcisionOutcome::NotApplicable => landscape
                .score_indel_span_bits_with_policy(
                    *del_start,
                    *del_end,
                    ins_residues,
                    AuditIndelPolicy {
                        overhang_mask,
                        exempt_n_prefix_end: 0,
                    },
                )
                .ok_or(false)?,
        };
        total_bits_f64 += f64::from(gap_bits);
        gap_scores.push(gap_bits);
    }
    if !total_bits_f64.is_finite() {
        return Err(false);
    }
    Ok(DecomposedIndelScores {
        sub_scored,
        total_bits: PvvepProteinLandscape::f64_to_clean_f32(total_bits_f64),
        gap_scores,
    })
}

fn collect_indel_sub_unscored_and_count(
    landscape: &PvvepProteinLandscape,
    cargo_offset0: usize,
    cassette_edit_positions: &[ConstructPos1],
    subs: &[(usize, u8)],
) -> (Vec<ConstructPos1>, usize) {
    let mut unscored_positions = cassette_edit_positions.to_vec();
    let mut scored_sub_count = 0usize;
    for &(p, _) in subs {
        if landscape.can_score_site(p) {
            scored_sub_count += 1;
        } else if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + p + 1) {
            unscored_positions.push(pos1);
        }
    }
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    (unscored_positions, scored_sub_count)
}

fn batch_events_all_disrupt_chromophore(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> bool {
    guards.hits_covalent_ptm_gap()
        && cand.cassette_edit_positions.is_empty()
        && ctx.inp.site_track.is_some_and(|track| {
            track.all_events_hit_disrupted_chromophore_triad_aligned(
                cand.events,
                ctx.track_span.raw_parent_len,
                ctx.track_span.cargo_offset0,
                ctx.track_span.cargo_len,
                triad_mode,
            )
        })
}

fn score_batch_indel_with_chromophore_guard(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    subs: &[(usize, u8)],
    gap_edits: &[(usize, usize, Vec<Residue>)],
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> Result<DecomposedIndelScores, bool> {
    let all_muts_disrupt_chromophore =
        batch_events_all_disrupt_chromophore(ctx, cand, guards, triad_mode);
    if all_muts_disrupt_chromophore && !ctx.inp.landscape.has_evo() {
        return Err(true);
    }
    score_decomposed_indel_events(
        ctx.inp.landscape,
        subs,
        gap_edits,
        all_muts_disrupt_chromophore,
        ctx.inp.query.intent,
        ctx.inp.layer2_ctx,
    )
}

struct ScoredIndelFinalizeInput<'a> {
    landscape: &'a PvvepProteinLandscape,
    site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    track_span: SiteTrackFrameSpan,
    cand: BatchCandidateView<'a>,
    total_mutated_sites: u16,
    ultra_viol: u16,
    subs: &'a [(usize, u8)],
    gap_edits: &'a [(usize, usize, Vec<Residue>)],
    scored: DecomposedIndelScores,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
    coverage: Batch3dSiteCoveragePartition,
    layer2_res: BatchIndelLayer2Resolution,
}

fn finalize_scored_batch_indel_entry(inp: ScoredIndelFinalizeInput<'_>) -> ConstructBatchRankEntry {
    let ScoredIndelFinalizeInput {
        landscape,
        site_track,
        track_span,
        cand,
        total_mutated_sites,
        ultra_viol,
        subs,
        gap_edits,
        scored,
        mut site_annotation,
        coverage,
        layer2_res,
    } = inp;
    let cargo_offset0 = track_span.cargo_offset0;
    let (unscored_positions, scored_sub_count) = collect_indel_sub_unscored_and_count(
        landscape,
        cargo_offset0,
        cand.cassette_edit_positions,
        subs,
    );
    let scored_edit_count = u16::try_from(scored_sub_count.saturating_add(gap_edits.len()))
        .unwrap_or(u16::MAX)
        .max(1);
    if let Some(leader) = layer2_res.excised_leader {
        site_annotation.site = Some(format_site_with_cytosolic_leader_provenance(
            site_annotation.site,
            leader.kind,
        ));
    }
    let mut guards = site_annotation.guards;
    if landscape.fitness_source == FitnessSource::PvvepDual3dEvo
        && !coverage.unmodeled_3d_sites.is_empty()
    {
        guards = guards.with_unmodeled_3d_gap();
    }
    let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: scored.total_bits,
        msa_total_delta_e: None,
        struct3d_delta_e: None,
        fitness_source: landscape.fitness_source,
        guards,
    });
    let (primary_edit, worst_sub_disulfide) =
        select_batch_indel_primary_edit(&BatchIndelPrimaryEditInput {
            landscape,
            site_track,
            span: track_span,
            subs,
            sub_scored_opt: scored.sub_scored,
            gap_edits,
            gap_scores: &scored.gap_scores,
            combined_score: scored.total_bits,
        });
    let (disulfide_break_site, disulfide_break_individual_score) = match worst_sub_disulfide {
        Some((site, indiv_score)) => (Some(site), Some(indiv_score)),
        None => (cand.disulfide_break_site, None),
    };
    let mut entry = scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        ranking_mode: BatchRankingMode::ParentAnchored,
        mutated_sites: total_mutated_sites,
        scored_edit_count,
        scores: ParentAnchoredAxisScores {
            evo_delta_e: landscape.has_evo().then_some(scored.total_bits),
            delta_e_epistatic: Some(scored.sub_scored.map_or(0.0, |s| s.delta_e_epistatic)),
            delta_e_epi_struct3d: scored.sub_scored.and_then(|s| s.delta_e_epi_struct3d),
            delta_e_epi_evo: scored.sub_scored.and_then(|s| s.delta_e_epi_evo),
            struct3d_delta_e: None,
            composite_score: Some(scored.total_bits),
        },
        ultraconserved_violations: ultra_viol,
        effect_class: Some(effect_class),
        unscored_positions,
        primary_edit,
        disulfide_break_site,
        disulfide_break_individual_score,
        site_annotation,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: scored
            .sub_scored
            .is_some_and(|s| s.has_template_mismatch_abstained),
    });
    if subs.is_empty() && layer2_res.all_gaps_pure_leader_excision {
        entry.primary_edit = format_pure_leader_excision_primary_edit(cargo_offset0, gap_edits);
    }
    entry
}

fn score_batch_indel_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    mutated_positions: u16,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let cargo_offset0 = ctx.track_span.cargo_offset0;
    let total_mutated_sites = mutated_positions
        .saturating_add(u16::try_from(cand.cassette_edit_positions.len()).unwrap_or(u16::MAX));
    let DecomposedBatchIndelEdits { subs, gap_edits } = decompose_indel_or_mixed_edits(
        &landscape.ref_residues,
        cand.cand_res,
        cand.explicit_cargo_pairs,
    );
    let layer2_res = resolve_batch_indel_layer2(
        ctx.inp.query.intent,
        ctx.inp.layer2_ctx.and_then(|c| c.predicted_leader),
        &landscape.ref_residues,
        &gap_edits,
    );
    let triad_mode = ChromophoreTriadCheckMode::BatchParentTrack {
        parent_cargo_residues: &landscape.ref_residues,
        cargo_offset0,
        cargo_subs: &subs,
    };
    let site_annotation = resolve_batch_site_annotation_with_chromophore(
        ctx.inp.site_track,
        cand.events,
        total_mutated_sites,
        ctx.track_span,
        triad_mode,
    );
    let mut coverage =
        partition_batch_3d_coverage_sites(landscape, ctx.inp.site_track, cargo_offset0, &subs);
    extend_batch_3d_coverage_with_indel_events(
        landscape,
        ctx.inp.site_track,
        cargo_offset0,
        cand.events,
        layer2_res.exempt_leader_prefix_end0,
        &mut coverage,
    );
    let ultra_viol = count_ultraconserved_violations(
        ctx,
        &subs,
        cand.events,
        layer2_res.exempt_leader_prefix_end0,
    );
    let scored = match score_batch_indel_with_chromophore_guard(
        ctx,
        &cand,
        &subs,
        &gap_edits,
        site_annotation.guards,
        triad_mode,
    ) {
        Ok(s) => s,
        Err(include_subs) => {
            return unscored_indel_batch_entry(UnscoredIndelEntryInput {
                cand,
                total_mutated_sites,
                ultra_viol,
                unscored_subs: if include_subs { &subs } else { &[] },
                cargo_offset0,
                coverage,
                has_template_mismatch: subs
                    .iter()
                    .any(|&(p, _)| landscape.is_site_template_mismatch(p)),
                site_annotation,
            });
        }
    };
    finalize_scored_batch_indel_entry(ScoredIndelFinalizeInput {
        landscape,
        site_track: ctx.inp.site_track,
        track_span: ctx.track_span,
        cand,
        total_mutated_sites,
        ultra_viol,
        subs: &subs,
        gap_edits: &gap_edits,
        scored,
        site_annotation,
        coverage,
        layer2_res,
    })
}

/// Coordinate frame for [`scan_pvvep_windowed_dms`] (`INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PvvepDmsTargetFrame {
    /// Construct-anchored scan (`DmsWindowTarget::Construct`, `construct_pos = Some`, plus
    /// projected `centroid_col` / `centroid_span` when `hoisted` is present).
    Construct,
    /// Cluster-centroid scan (`DmsWindowTarget::Centroid`, `centroid_span = Some`,
    /// `centroid_col = Some`, `construct_pos = None`).
    Centroid,
}

/// Cohesive inputs for [`scan_pvvep_windowed_dms`].
pub(crate) struct PvvepWindowedDmsRequest<'a> {
    pub(crate) landscape: &'a PvvepProteinLandscape,
    pub(crate) target_frame: PvvepDmsTargetFrame,
    pub(crate) span_start_1idx: u16,
    pub(crate) span_end_1idx: u16,
    pub(crate) top_k: usize,
    pub(crate) hoisted: Option<&'a HoistedClusterEpistasisTable>,
    pub(crate) extra_locked_construct_mask: Option<&'a [bool]>,
    pub(crate) redox_regime: CompartmentRedoxRegime,
}

fn push_pvvep_dms_site_singles(
    req: &PvvepWindowedDmsRequest<'_>,
    pos0: usize,
    pos1_raw: u16,
    wt_res: Residue,
    centroid_col: Option<CentroidCol1>,
    singles: &mut Vec<DmsSingleMutantEntry>,
) -> usize {
    let wt_idx = wt_res.as_usize();
    let construct_pos = match req.target_frame {
        PvvepDmsTargetFrame::Construct => ConstructPos1::new(pos1_raw),
        PvvepDmsTargetFrame::Centroid => None,
    };
    let mut evaluated = 0usize;
    for (alt_idx, &alt_res) in Residue::ALL[..20].iter().enumerate() {
        if alt_idx == wt_idx {
            continue;
        }
        let alt_u8 = u8::try_from(alt_idx).unwrap_or(20);
        let Some(scored) = req.landscape.score_substitutions(&[(pos0, alt_u8)]) else {
            continue;
        };
        evaluated += 1;
        let redox_cys_warning =
            req.redox_regime == CompartmentRedoxRegime::OxidizingDisulfide && alt_res == Residue::C;
        singles.push(DmsSingleMutantEntry {
            rank: 0,
            construct_pos,
            centroid_col,
            wt_aa: wt_res.to_char(),
            mut_aa: alt_res.to_char(),
            mutation_code: format!("{}{pos1_raw}{}", wt_res.to_char(), alt_res.to_char()),
            composite_score: scored.delta_e_total,
            evo_delta_e: scored.evo_total_nats,
            delta_e_epistatic: Some(scored.delta_e_epistatic),
            struct3d_delta_e: scored.struct3d_delta_e,
            ultraconserved: false,
            redox_cys_warning,
        });
    }
    evaluated
}

fn resolve_pvvep_dms_target_and_centroid_span(
    target_frame: PvvepDmsTargetFrame,
    start_1idx: u16,
    end_1idx: u16,
    min_centroid_col: Option<u16>,
    max_centroid_col: Option<u16>,
) -> anyhow::Result<(DmsWindowTarget, Option<CentroidColSpan1>)> {
    match target_frame {
        PvvepDmsTargetFrame::Construct => {
            let span = ConstructSpan1::from_raw_1based(start_1idx, end_1idx)
                .ok_or_else(|| anyhow::anyhow!("Invalid DMS span"))?;
            let c_span = min_centroid_col
                .zip(max_centroid_col)
                .and_then(|(lo, hi)| CentroidColSpan1::from_raw_1based(lo, hi));
            Ok((DmsWindowTarget::Construct { span }, c_span))
        }
        PvvepDmsTargetFrame::Centroid => {
            let span = CentroidColSpan1::from_raw_1based(start_1idx, end_1idx)
                .ok_or_else(|| anyhow::anyhow!("Invalid centroid DMS span"))?;
            Ok((DmsWindowTarget::Centroid { span }, Some(span)))
        }
    }
}

/// Evaluates windowed single-mutant saturation mutagenesis (`<= 50 × 19` variants) in $O(1)$ per
/// mutant directly from a cached [`PvvepProteinLandscape`] (`INV-VEP-LANDSCAPE-REUSE-1`,
/// `INV-DMS-FRAME-PARITY-1`).
pub(crate) fn scan_pvvep_windowed_dms(
    req: &PvvepWindowedDmsRequest<'_>,
) -> anyhow::Result<WindowedDmsReport> {
    let landscape = req.landscape;
    let frame_label = match req.target_frame {
        PvvepDmsTargetFrame::Construct => "construct",
        PvvepDmsTargetFrame::Centroid => "centroid",
    };
    let validated = validate_dms_window_span(
        landscape.seq_len(),
        req.span_start_1idx,
        req.span_end_1idx,
        frame_label,
    )?;
    let effective_k = effective_dms_top_k(req.top_k);
    let ref_to_col = req.hoisted.map_or_default(|h| {
        project_ref_to_centroid_cols(&landscape.ref_residues, &h.centroid_residues)
    });

    let mut locked_positions = Vec::new();
    let mut unaligned_positions = Vec::new();
    let mut singles = Vec::with_capacity(usize::from(validated.width) * 19);
    let mut mutable_columns_count = 0usize;
    let mut min_centroid_col: Option<u16> = None;
    let mut max_centroid_col: Option<u16> = None;

    for pos1_raw in validated.start_1idx..=validated.end_1idx {
        let pos0 = usize::from(pos1_raw - 1);
        let Some(&wt_res) = landscape.ref_residues.get(pos0) else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        if wt_res.as_usize() >= 20 {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        let mapped_col0 = match req.target_frame {
            PvvepDmsTargetFrame::Centroid => Some(pos0),
            PvvepDmsTargetFrame::Construct => ref_to_col.get(pos0).copied().flatten(),
        };
        let centroid_col = mapped_col0
            .and_then(|c| u16::try_from(c + 1).ok())
            .and_then(CentroidCol1::new);
        let is_ultraconserved = mapped_col0.is_some_and(|col| {
            req.hoisted
                .is_some_and(|h| h.ultraconserved_flags.get(col).copied().unwrap_or(false))
        });
        let is_locked = is_ultraconserved
            || req
                .extra_locked_construct_mask
                .and_then(|m| m.get(pos0).copied())
                .unwrap_or(false)
            || landscape.is_site_cofactor_blind(pos0);
        if is_locked {
            locked_positions.push(pos1_raw);
            if let Some(c1) = centroid_col.map(CentroidCol1::get) {
                min_centroid_col = Some(min_centroid_col.map_or(c1, |m| m.min(c1)));
                max_centroid_col = Some(max_centroid_col.map_or(c1, |m| m.max(c1)));
            }
            continue;
        }
        if !landscape.can_score_site(pos0) {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        mutable_columns_count += 1;
        if let Some(c1) = centroid_col.map(CentroidCol1::get) {
            min_centroid_col = Some(min_centroid_col.map_or(c1, |m| m.min(c1)));
            max_centroid_col = Some(max_centroid_col.map_or(c1, |m| m.max(c1)));
        }
        let _ =
            push_pvvep_dms_site_singles(req, pos0, pos1_raw, wt_res, centroid_col, &mut singles);
    }

    let spectrum = finalize_dms_single_mutant_spectrum(singles, effective_k);
    let oxidizing_redox_cys_note =
        finalize_dms_redox_cys_note(req.redox_regime, &spectrum.top_single_mutants);
    let mutable_u16 = u16::try_from(mutable_columns_count).unwrap_or(u16::MAX);
    let locked_u16 = u16::try_from(locked_positions.len()).unwrap_or(u16::MAX);
    let (target, centroid_span) = resolve_pvvep_dms_target_and_centroid_span(
        req.target_frame,
        validated.start_1idx,
        validated.end_1idx,
        min_centroid_col,
        max_centroid_col,
    )?;
    Ok(WindowedDmsReport {
        target,
        centroid_span,
        window_cols: mutable_u16.saturating_add(locked_u16),
        evaluated_single_mutants: spectrum.evaluated_single_mutants,
        beneficial_single_count: Some(spectrum.beneficial_single_count),
        max_entries_per_site: pvault_core::epistasis::MAX_DMS_SINGLES_PER_SITE_U8,
        rank_note: spectrum.rank_note,
        mutable_columns_count: mutable_u16,
        locked_columns_count: locked_u16,
        locked_positions,
        unaligned_positions,
        fitness_source: Some(landscape.fitness_source),
        score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
        top_single_mutants: spectrum.top_single_mutants,
        most_deleterious_sites: spectrum.most_deleterious_sites,
        all_single_mutants: spectrum.all_single_mutants,
        oxidizing_redox_cys_note,
    })
}

#[cfg(test)]
#[path = "pvvep_tests.rs"]
mod tests;
