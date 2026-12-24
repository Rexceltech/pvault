//! Biological Label Classification, `StrictV4` Evidence Gating, `MemProtMD` Whole-Chain
//! Admission, and Eukaryotic `AlphaTM` `NAG` Orientation Anchoring
//! (`INV-TOPO-V4-CLEAN-LABELS-1`, `INV-TOPO-V4-MEMPROTMD-AND-NAG-1`).

use crate::bias_audit::{BiasAuditSample, SlabAuditObs};
use crate::crf_labels::{
    CrfMaskBuildSpec, SilverSlabNonTmPolicy, SortingPrefixSpec, Span1Based, build_crf_label_masks,
    build_partial_gold_sp_tm_masks,
};
use crate::features_3d::{
    Afdb3dFeaturesV2, Protein3dEval, SlabConfidenceGate, evaluate_protein_3d,
    passes_silver_slab_gate, passes_strict_unannotated_beta_barrel_gate,
};
use crate::memprotmd::{
    MemProtMdRecord, NagOrientationAnchor, NagOrientationContext,
    synthesize_nag_oriented_topo_doms, validate_memprotmd_whole_chain,
};
use crate::p3d_beta_scan::DirectBetaOmpHit;
use crate::types::{
    CanonicalClusterKey, CoarseTaxonomy, EvidenceAdmissionPolicy, LabelSourceTier, LineageTax6,
    NO_AFDB_PLDDT_SENTINEL, PvtshdFormatVersion, SilverSlabPolicy, SlabSourceKind,
    TopoProteinClass, crf_state, loc10_bits, mem_assoc4_bits, presence_flags, v5_supervision_flags,
};
use crate::uniprot_tsv::{
    FtEvidenceTier, ParsedIntramemFt, ParsedSignalFt, ParsedTopoDomFt, SignalKind,
    SortingTmCandidate, TransitKind, TransmemKind, has_twin_arginine_motif,
    matches_canonical_lipobox,
};
use pvault_3d::membrane_slab::MembraneSlabClass;
use pvault_core::types::{Residue, SeqHash64, SeqId, State3Di};
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use std::collections::HashMap;

/// Provenance origin of an admitted protein record for coverage telemetry.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AdmitOrigin {
    SwissProtTsv = 0,
    RescuedNoFtTmBetaOmp = 1,
    DirectP3dBetaOmp = 2,
    MemProtMd = 3,
    Loc10Only = 4,
    PartialGoldSpTm = 5,
    PdbBetaOmp = 6,
}

/// Decoded candidate source variant carrying joined `UniProtKB` and/or `MemProtMD` metadata.
pub(crate) enum CandidateKind {
    SortingTm {
        row: Box<SortingTmCandidate>,
        memprotmd: Option<Box<MemProtMdRecord>>,
    },
    MemProtMdOnly(Box<MemProtMdRecord>),
    Soluble {
        is_hard_negative_domain: bool,
        is_hard_neg_solenoid: bool,
    },
    Loc10Only,
}

/// Raw pre-extraction candidate carrying its decoded precursor sequence and vault mappings.
pub(crate) struct ResolvedCandidate {
    pub accession: String,
    pub entry_name: String,
    pub tax_id: u32,
    pub coarse_tax: CoarseTaxonomy,
    pub lineage_tax6: LineageTax6,
    pub seq: Vec<Residue>,
    pub seq_hash64: u64,
    pub u30_seq_id: Option<SeqId>,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub loc10_mask: u16,
    pub mem_assoc4_mask: u8,
    pub source: CandidateKind,
}

/// Compact 1-byte bitfield of provenance/diagnostic annotations on [`AdmittedProtein`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdmittedMetaFlags(u8);

impl AdmittedMetaFlags {
    pub(crate) const HARD_NEGATIVE_GLOBULAR: u8 = 1 << 0;
    pub(crate) const MEMPROTMD_NAG_ORIENTED: u8 = 1 << 1;
    pub(crate) const UNANNOTATED_OR_250_SILVER: u8 = 1 << 2;
    pub(crate) const N_TERM_SORTING_MARGINALIZED: u8 = 1 << 3;
    pub(crate) const ADJACENT_TM_JUNCTION: u8 = 1 << 4;

    #[inline]
    pub(crate) const fn new(bits: u8) -> Self {
        Self(bits)
    }

    #[inline]
    pub(crate) const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

/// Classification outcome for a single 3D-evaluated candidate.
pub(crate) struct AdmittedProtein {
    pub accession: String,
    pub tax_id: u32,
    pub coarse_tax: CoarseTaxonomy,
    pub lineage_tax6: LineageTax6,
    pub seq: Vec<Residue>,
    pub seq_hash64: u64,
    pub u30_seq_id: Option<SeqId>,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub cluster_key: CanonicalClusterKey,
    pub primary_class: TopoProteinClass,
    pub label_tier: LabelSourceTier,
    pub cleavage_pos: u16,
    pub presence_flags: u16,
    pub tm_span_count: u16,
    pub slab_orientation_score: f32,
    pub slab_source: SlabSourceKind,
    pub afdb_mean_plddt: u8,
    pub afdb_slab_class: MembraneSlabClass,
    pub origin: AdmitOrigin,
    pub meta_flags: AdmittedMetaFlags,
    pub loc10_mask: u16,
    pub mem_assoc4_mask: u8,
    pub v5_supervision_flags: u8,
    pub label_masks: Vec<u16>,
    pub struct_3d: Vec<f32>,
    pub has_3d_col: Vec<bool>,
    pub states_3di: Vec<State3Di>,
}

pub(crate) enum EvalOutcome {
    Admitted(Box<AdmittedProtein>, Option<BiasAuditSample>),
    Skipped(SkipReason, Option<BiasAuditSample>),
}

#[repr(u8)]
#[derive(Copy, Clone, Debug)]
pub(crate) enum SkipReason {
    RuleOnlyWithoutSlab,
    MixedRuleTm,
    SlabLowCoverage,
    AmbiguousDualTransit,
    UnsatisfiableMask,
    StrictV4Evidence,
    MemProtMdInvalidChain,
}

/// Read-only context shared across parallel candidate classification workers.
#[derive(Copy, Clone)]
pub(crate) struct ClassifyContext<'a> {
    pub p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub slab_gate: &'a SlabConfidenceGate,
    pub shard_format: PvtshdFormatVersion,
    pub evidence_policy: EvidenceAdmissionPolicy,
    pub silver_slab_policy: SilverSlabPolicy,
    pub nag_anchors_by_acc: &'a HashMap<String, Vec<NagOrientationAnchor>>,
}

#[derive(Copy, Clone)]
struct SortingResolution {
    class: TopoProteinClass,
    tier: LabelSourceTier,
    prefix: SortingPrefixSpec,
    presence_bit: u16,
    cleavage_is_gold269: bool,
    is_unannotated_or_250_silver: bool,
}

pub(crate) fn evaluate_and_classify_candidate(
    cand: ResolvedCandidate,
    ctx: &ClassifyContext<'_>,
) -> EvalOutcome {
    let seq_hash =
        SeqHash64::from_raw(cand.seq_hash64).unwrap_or_else(|| SeqHash64::compute(&cand.seq));
    let eval_3d = evaluate_protein_3d(
        ctx.p3d_reader,
        &cand.accession,
        &cand.entry_name,
        &cand.seq,
        seq_hash,
    );

    match &cand.source {
        CandidateKind::Soluble {
            is_hard_negative_domain,
            is_hard_neg_solenoid,
        } => {
            let hard_neg = *is_hard_negative_domain;
            let hard_solenoid = *is_hard_neg_solenoid;
            let audit = build_soluble_audit_sample(&eval_3d);
            let admitted =
                build_globular_admitted(cand, eval_3d, ctx.shard_format, hard_neg, hard_solenoid);
            EvalOutcome::Admitted(Box::new(admitted), audit)
        }
        CandidateKind::Loc10Only => {
            if cand.loc10_mask == 0 && cand.mem_assoc4_mask == 0 {
                return EvalOutcome::Skipped(SkipReason::StrictV4Evidence, None);
            }
            let admitted = build_loc10_only_admitted(cand, eval_3d, ctx.shard_format);
            EvalOutcome::Admitted(Box::new(admitted), None)
        }
        CandidateKind::SortingTm { row, .. } => {
            let audit = build_tm_audit_sample(row, &eval_3d, ctx.evidence_policy);
            classify_sorting_tm_candidate(cand, eval_3d, ctx, audit)
        }
        CandidateKind::MemProtMdOnly(_) => classify_memprotmd_only_candidate(cand, eval_3d, ctx),
    }
}

fn compose_v5_flags(
    shard_format: PvtshdFormatVersion,
    base_flags: u8,
    loc10_mask: u16,
    mem_assoc4_mask: u8,
) -> (u16, u8, u8) {
    if shard_format != PvtshdFormatVersion::V4 {
        return (0, 0, 0);
    }
    let mut flags = base_flags;
    if loc10_mask != 0 {
        flags |= v5_supervision_flags::HAS_LOC10_LABEL;
    }
    if mem_assoc4_mask != 0 {
        flags |= v5_supervision_flags::HAS_MEM_ASSOC4_LABEL;
    }
    (loc10_mask, mem_assoc4_mask, flags)
}

pub(crate) fn admitted_from_direct_beta_hit(
    hit: DirectBetaOmpHit,
    lineage_tax6: LineageTax6,
    shard_format: PvtshdFormatVersion,
) -> AdmittedProtein {
    let len = hit.seq.len();
    let unpacked = unpack_afdb_3d_features_opt(hit.afdb_features, len, shard_format);
    let mut flags = unpacked.f3d_flag | presence_flags::HAS_BETA_OMP;
    match hit.slab.source {
        SlabSourceKind::Pdb100 => flags |= presence_flags::HAS_PDB_SLAB_LABEL,
        SlabSourceKind::Afdb => flags |= presence_flags::HAS_AFDB_SLAB_LABEL,
        SlabSourceKind::None => {}
    }
    let cluster_key = canonical_cluster_key(hit.u30_cid, hit.sprot_cid, hit.seq_hash64);
    let tm_span_count = u16::try_from(hit.slab.spans.len()).unwrap_or(u16::MAX);
    let mut meta_bits = 0u8;
    if hit.n_term_sorting_marginalized {
        meta_bits |= AdmittedMetaFlags::N_TERM_SORTING_MARGINALIZED;
    }
    if hit.has_adjacent_tm_junction {
        meta_bits |= AdmittedMetaFlags::ADJACENT_TM_JUNCTION;
    }
    AdmittedProtein {
        accession: hit.accession,
        tax_id: hit.tax_id,
        coarse_tax: lineage_tax6.coarse_taxonomy(),
        lineage_tax6,
        seq: hit.seq,
        seq_hash64: hit.seq_hash64,
        u30_seq_id: hit.u30_seq_id,
        u30_cid: hit.u30_cid,
        sprot_cid: hit.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::BetaOmp,
        label_tier: LabelSourceTier::SilverSlab3d,
        cleavage_pos: 0,
        presence_flags: flags,
        tm_span_count,
        slab_orientation_score: hit.slab.slab_orientation_score,
        slab_source: hit.slab.source,
        afdb_mean_plddt: unpacked.mean_plddt,
        afdb_slab_class: unpacked.slab_class,
        origin: AdmitOrigin::DirectP3dBetaOmp,
        meta_flags: AdmittedMetaFlags::new(meta_bits),
        loc10_mask: 0,
        mem_assoc4_mask: 0,
        v5_supervision_flags: if shard_format == PvtshdFormatVersion::V4 {
            v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL
        } else {
            0
        },
        label_masks: hit.label_masks,
        struct_3d: unpacked.struct_3d,
        has_3d_col: unpacked.has_3d_col,
        states_3di: unpacked.states_3di,
    }
}

fn build_soluble_audit_sample(eval_3d: &Protein3dEval) -> Option<BiasAuditSample> {
    if eval_3d.pdb_slab.is_none() && eval_3d.afdb_slab.is_none() {
        return None;
    }
    Some(BiasAuditSample {
        is_gold269: true,
        is_soluble_negative: true,
        true_is_beta: false,
        true_spans: Vec::new(),
        pdb_slab: eval_3d.pdb_slab.as_ref().map(SlabAuditObs::from_projected),
        afdb_slab: eval_3d.afdb_slab.as_ref().map(SlabAuditObs::from_projected),
    })
}

fn build_tm_audit_sample(
    row: &SortingTmCandidate,
    eval_3d: &Protein3dEval,
    policy: EvidenceAdmissionPolicy,
) -> Option<BiasAuditSample> {
    if row.transmems.is_empty() || (eval_3d.pdb_slab.is_none() && eval_3d.afdb_slab.is_none()) {
        return None;
    }
    if !row
        .transmems
        .iter()
        .all(|t| t.evidence.is_admitted_under(policy))
    {
        return None;
    }
    let is_gold269 = row
        .transmems
        .iter()
        .any(|t| t.evidence == FtEvidenceTier::Gold269);
    let true_is_beta = row
        .transmems
        .iter()
        .any(|t| t.kind == TransmemKind::BetaStranded);
    let true_spans = row
        .transmems
        .iter()
        .map(|t| Span1Based {
            start_1based: t.start_1based,
            end_1based: t.end_1based,
        })
        .collect();
    Some(BiasAuditSample {
        is_gold269,
        is_soluble_negative: false,
        true_is_beta,
        true_spans,
        pdb_slab: eval_3d.pdb_slab.as_ref().map(SlabAuditObs::from_projected),
        afdb_slab: eval_3d.afdb_slab.as_ref().map(SlabAuditObs::from_projected),
    })
}

fn build_globular_admitted(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    shard_format: PvtshdFormatVersion,
    is_hard_negative_globular: bool,
    is_hard_neg_solenoid: bool,
) -> AdmittedProtein {
    let len = cand.seq.len();
    let unpacked = unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let meta_bits = if is_hard_negative_globular || is_hard_neg_solenoid {
        AdmittedMetaFlags::HARD_NEGATIVE_GLOBULAR
    } else {
        0
    };
    let mut base_v5 = v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL;
    if is_hard_neg_solenoid {
        base_v5 |= v5_supervision_flags::IS_HARD_NEG_SOLENOID;
    }
    let eff_mem = if cand.mem_assoc4_mask != 0 {
        cand.mem_assoc4_mask
    } else if cand.loc10_mask != 0 {
        mem_assoc4_bits::SOLUBLE
    } else {
        0
    };
    let (loc10_mask, mem_assoc4_mask, v5_flags) =
        compose_v5_flags(shard_format, base_v5, cand.loc10_mask, eff_mem);
    AdmittedProtein {
        accession: cand.accession,
        tax_id: cand.tax_id,
        coarse_tax: cand.coarse_tax,
        lineage_tax6: cand.lineage_tax6,
        seq: cand.seq,
        seq_hash64: cand.seq_hash64,
        u30_seq_id: cand.u30_seq_id,
        u30_cid: cand.u30_cid,
        sprot_cid: cand.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::Globular,
        label_tier: LabelSourceTier::Gold269,
        cleavage_pos: 0,
        presence_flags: unpacked.f3d_flag,
        tm_span_count: 0,
        slab_orientation_score: 0.0,
        slab_source: SlabSourceKind::None,
        afdb_mean_plddt: unpacked.mean_plddt,
        afdb_slab_class: unpacked.slab_class,
        origin: AdmitOrigin::SwissProtTsv,
        meta_flags: AdmittedMetaFlags::new(meta_bits),
        loc10_mask,
        mem_assoc4_mask,
        v5_supervision_flags: v5_flags,
        label_masks: vec![crf_state::INSIDE; len],
        struct_3d: unpacked.struct_3d,
        has_3d_col: unpacked.has_3d_col,
        states_3di: unpacked.states_3di,
    }
}

fn build_loc10_only_admitted(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    shard_format: PvtshdFormatVersion,
) -> AdmittedProtein {
    let len = cand.seq.len();
    let unpacked = unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let loc10_clean = cand.loc10_mask & loc10_bits::tax_mask(cand.lineage_tax6);
    let (loc10_mask, mem_assoc4_mask, v5_flags) =
        compose_v5_flags(shard_format, 0, loc10_clean, cand.mem_assoc4_mask);
    AdmittedProtein {
        accession: cand.accession,
        tax_id: cand.tax_id,
        coarse_tax: cand.coarse_tax,
        lineage_tax6: cand.lineage_tax6,
        seq: cand.seq,
        seq_hash64: cand.seq_hash64,
        u30_seq_id: cand.u30_seq_id,
        u30_cid: cand.u30_cid,
        sprot_cid: cand.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::Globular,
        label_tier: LabelSourceTier::Gold269,
        cleavage_pos: 0,
        presence_flags: unpacked.f3d_flag,
        tm_span_count: 0,
        slab_orientation_score: 0.0,
        slab_source: SlabSourceKind::None,
        afdb_mean_plddt: unpacked.mean_plddt,
        afdb_slab_class: unpacked.slab_class,
        origin: AdmitOrigin::Loc10Only,
        meta_flags: AdmittedMetaFlags::default(),
        loc10_mask,
        mem_assoc4_mask,
        v5_supervision_flags: v5_flags,
        label_masks: vec![crf_state::ALL_VALID_MASK; len],
        struct_3d: unpacked.struct_3d,
        has_3d_col: unpacked.has_3d_col,
        states_3di: unpacked.states_3di,
    }
}

fn fallback_loc10_or_skip(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    shard_format: PvtshdFormatVersion,
    reason: SkipReason,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    if shard_format == PvtshdFormatVersion::V4
        && (cand.loc10_mask != 0 || cand.mem_assoc4_mask != 0)
    {
        return EvalOutcome::Admitted(
            Box::new(build_loc10_only_admitted(cand, eval_3d, shard_format)),
            audit,
        );
    }
    EvalOutcome::Skipped(reason, audit)
}

fn classify_memprotmd_only_candidate(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: &ClassifyContext<'_>,
) -> EvalOutcome {
    let CandidateKind::MemProtMdOnly(ref mpm) = cand.source else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, None);
    };
    let mpm_owned = (**mpm).clone();
    admit_memprotmd_protein(
        cand,
        eval_3d,
        &mpm_owned,
        MemProtMdJoinContext {
            verified_sorting: None,
            has_rule_only_sorting: false,
            parsed_transits: &[],
            admitted_topo_doms: &[],
            admitted_intramems: &[],
        },
        ctx,
        None,
    )
}

fn resolve_verified_sorting(
    row: &SortingTmCandidate,
    seq: &[Residue],
    coarse_tax: CoarseTaxonomy,
    policy: EvidenceAdmissionPolicy,
) -> Result<Option<SortingResolution>, SkipReason> {
    if let Some(sig) = row.signals.iter().find(|s| !s.not_cleaved) {
        return Ok(resolve_verified_signal(row, sig, seq, coarse_tax, policy));
    }
    resolve_verified_transit(row, coarse_tax, policy)
}

const MIN_EXACT_SORTING_PREFIX_AA: u16 = 8;

fn resolve_verified_signal(
    row: &SortingTmCandidate,
    sig: &ParsedSignalFt,
    seq: &[Residue],
    coarse_tax: CoarseTaxonomy,
    policy: EvidenceAdmissionPolicy,
) -> Option<SortingResolution> {
    if sig
        .end_1based
        .is_some_and(|end| end < MIN_EXACT_SORTING_PREFIX_AA)
    {
        return None;
    }
    if sig.kind == SignalKind::Tat {
        if !coarse_tax.is_prokaryote() {
            return None;
        }
        let (tier, is_legacy_silver) = resolve_motif_or_curated_tier(
            sig.evidence,
            policy,
            row.review_status.is_reviewed() && has_twin_arginine_motif(seq, sig.end_1based),
            LabelSourceTier::SilverTatSprot,
        )?;
        return Some(SortingResolution {
            class: TopoProteinClass::Tat,
            tier,
            prefix: SortingPrefixSpec {
                state_bit: crate::types::crf_state::TAT,
                exact_end_1based: sig.end_1based,
            },
            presence_bit: presence_flags::HAS_TAT,
            cleavage_is_gold269: sig.end_1based.is_some()
                && sig.evidence == FtEvidenceTier::Gold269,
            is_unannotated_or_250_silver: is_legacy_silver,
        });
    }

    // Prokaryotic lipoproteins MUST NOT fall through to `Sec/SPI` when cleavage is uncertain
    // or `+1 Cys` is unverified.
    if coarse_tax.is_prokaryote() && (row.has_lipoprotein_kw || !row.lipid_cys.is_empty()) {
        let cleave_end = sig.end_1based?;
        let cys_pos_1based = cleave_end.saturating_add(1);
        let lipid_hit = row
            .lipid_cys
            .iter()
            .find(|l| l.pos_1based == cys_pos_1based);
        let is_cys_at_p1 = seq
            .get(usize::from(cleave_end))
            .is_some_and(|&r| r == Residue::C);
        if !is_cys_at_p1 {
            return None;
        }
        let best_ev = lipid_hit.map_or(sig.evidence, |l| sig.evidence.min(l.evidence));
        let motif_ok = row.review_status.is_reviewed()
            && lipid_hit.is_some()
            && matches_canonical_lipobox(seq, cleave_end);
        let (tier, is_legacy_silver) = resolve_motif_or_curated_tier(
            best_ev,
            policy,
            motif_ok,
            LabelSourceTier::SilverLipoboxMotif,
        )?;
        return Some(SortingResolution {
            class: TopoProteinClass::SecSpii,
            tier,
            prefix: SortingPrefixSpec {
                state_bit: crate::types::crf_state::SEC_SPII,
                exact_end_1based: Some(cleave_end),
            },
            presence_bit: presence_flags::HAS_SEC_SPII,
            cleavage_is_gold269: best_ev == FtEvidenceTier::Gold269,
            is_unannotated_or_250_silver: is_legacy_silver,
        });
    }

    let (tier, is_legacy_silver) = resolve_curated_only_tier(sig.evidence, policy)?;
    Some(SortingResolution {
        class: TopoProteinClass::SecSpi,
        tier,
        prefix: SortingPrefixSpec {
            state_bit: crate::types::crf_state::SEC_SPI,
            exact_end_1based: sig.end_1based,
        },
        presence_bit: presence_flags::HAS_SEC_SPI,
        cleavage_is_gold269: sig.end_1based.is_some() && sig.evidence == FtEvidenceTier::Gold269,
        is_unannotated_or_250_silver: is_legacy_silver,
    })
}

fn resolve_verified_transit(
    row: &SortingTmCandidate,
    coarse_tax: CoarseTaxonomy,
    policy: EvidenceAdmissionPolicy,
) -> Result<Option<SortingResolution>, SkipReason> {
    let Some(tr) = row.transits.iter().find(|t| !t.not_cleaved) else {
        return Ok(None);
    };
    if tr
        .end_1based
        .is_some_and(|end| end < MIN_EXACT_SORTING_PREFIX_AA)
    {
        return Ok(None);
    }
    if tr.kind == TransitKind::DualMitoChloro {
        return Err(SkipReason::AmbiguousDualTransit);
    }
    if coarse_tax != CoarseTaxonomy::Euk {
        return Ok(None);
    }
    let Some((tier, is_legacy_silver)) = resolve_curated_only_tier(tr.evidence, policy) else {
        return Ok(None);
    };
    let (class, state_bit, presence_bit) = match tr.kind {
        TransitKind::Mtp => (
            TopoProteinClass::Mtp,
            crate::types::crf_state::MTP,
            presence_flags::HAS_MTP,
        ),
        TransitKind::Ctp => (
            TopoProteinClass::Ctp,
            crate::types::crf_state::CTP,
            presence_flags::HAS_CTP,
        ),
        TransitKind::DualMitoChloro | TransitKind::OtherOrganelle => return Ok(None),
    };
    Ok(Some(SortingResolution {
        class,
        tier,
        prefix: SortingPrefixSpec {
            state_bit,
            exact_end_1based: tr.end_1based,
        },
        presence_bit,
        cleavage_is_gold269: tr.end_1based.is_some() && tr.evidence == FtEvidenceTier::Gold269,
        is_unannotated_or_250_silver: is_legacy_silver,
    }))
}

fn resolve_curated_only_tier(
    ev: FtEvidenceTier,
    policy: EvidenceAdmissionPolicy,
) -> Option<(LabelSourceTier, bool)> {
    match (policy, ev) {
        (_, FtEvidenceTier::Gold269) => Some((LabelSourceTier::Gold269, false)),
        (_, FtEvidenceTier::Curated305) => Some((LabelSourceTier::SilverNonRule, false)),
        (EvidenceAdmissionPolicy::LegacyV2, FtEvidenceTier::SimilarityOrLegacy) => {
            Some((LabelSourceTier::SilverNonRule, true))
        }
        (EvidenceAdmissionPolicy::StrictV4, FtEvidenceTier::SimilarityOrLegacy)
        | (_, FtEvidenceTier::RuleOnly) => None,
    }
}

fn resolve_motif_or_curated_tier(
    ev: FtEvidenceTier,
    policy: EvidenceAdmissionPolicy,
    motif_verified_reviewed: bool,
    motif_tier: LabelSourceTier,
) -> Option<(LabelSourceTier, bool)> {
    if let Some(curated) = resolve_curated_only_tier(ev, policy) {
        return Some(curated);
    }
    // Monotonicity: under `StrictV4`, BOTH `SimilarityOrLegacy` and `RuleOnly` reviewed Swiss-Prot
    // entries passing exact motif verification admit at `motif_tier`.
    motif_verified_reviewed.then_some((motif_tier, false))
}

fn classify_sorting_tm_candidate(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: &ClassifyContext<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let CandidateKind::SortingTm {
        ref row,
        ref memprotmd,
    } = cand.source
    else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let verified_sorting =
        match resolve_verified_sorting(row, &cand.seq, cand.coarse_tax, ctx.evidence_policy) {
            Ok(s) => s,
            Err(reason) => {
                return fallback_loc10_or_skip(cand, eval_3d, ctx.shard_format, reason, audit);
            }
        };
    let has_rule_only_sorting = verified_sorting.is_none()
        && (row.signals.iter().any(|s| !s.not_cleaved)
            || row
                .transits
                .iter()
                .any(|t| !t.not_cleaved && matches!(t.kind, TransitKind::Mtp | TransitKind::Ctp)));

    let has_any_tm = !row.transmems.is_empty() || memprotmd.is_some();
    if has_any_tm {
        return classify_transmem_protein(
            cand,
            eval_3d,
            ctx,
            verified_sorting,
            has_rule_only_sorting,
            audit,
        );
    }

    // Commercial-clean `CC0-1.0` experimental `PDB100` `BetaOMP` rescue (0 AFDB slabs) when
    // `SilverSlabPolicy::PdbBetaOmpOnly` is active.
    if ctx.silver_slab_policy == SilverSlabPolicy::PdbBetaOmpOnly
        && (row.has_beta_omp_kw || row.has_outer_membrane_cc)
        && let Some(outcome) = try_admit_pdb_beta_omp(
            &cand,
            &eval_3d,
            row,
            ctx,
            verified_sorting.as_ref(),
            has_rule_only_sorting,
            audit.clone(),
        )
    {
        return outcome;
    }

    // Legacy no-FT-TM β-OMP slab rescue is ONLY permitted under `SilverSlabPolicy::EnabledLegacy`.
    if ctx.silver_slab_policy == SilverSlabPolicy::EnabledLegacy
        && let Some(outcome) = try_admit_legacy_no_ft_tm_beta_slab(
            &cand,
            &eval_3d,
            row,
            ctx,
            verified_sorting.as_ref(),
            has_rule_only_sorting,
            audit.clone(),
        )
    {
        return outcome;
    }

    // Anti-TM-Poisoning for `KW-1134` entries lacking `FT TRANSMEM` and `MemProtMD`:
    // admit as partial-label gold `SP+TM` (`ANY_MATURE` on `cs..L`) if gold `Sec/SPI` exists!
    if row.has_beta_omp_kw {
        if ctx.shard_format == PvtshdFormatVersion::V4
            && let Some(ref sort) = verified_sorting
            && let Some(admitted) = try_admit_partial_gold_sp_tm(&cand, &eval_3d, sort, ctx)
        {
            return EvalOutcome::Admitted(Box::new(admitted), audit);
        }
        return fallback_loc10_or_skip(
            cand,
            eval_3d,
            ctx.shard_format,
            SkipReason::RuleOnlyWithoutSlab,
            audit,
        );
    }

    let Some(sort) = verified_sorting else {
        let saw_similarity = row
            .signals
            .iter()
            .any(|s| s.evidence == FtEvidenceTier::SimilarityOrLegacy)
            || row
                .transits
                .iter()
                .any(|t| t.evidence == FtEvidenceTier::SimilarityOrLegacy);
        let reason = if ctx.evidence_policy == EvidenceAdmissionPolicy::StrictV4 && saw_similarity {
            SkipReason::StrictV4Evidence
        } else {
            SkipReason::RuleOnlyWithoutSlab
        };
        return fallback_loc10_or_skip(cand, eval_3d, ctx.shard_format, reason, audit);
    };
    admit_pure_sorting_protein(cand, eval_3d, &sort, ctx.shard_format, audit)
}

fn clone_resolved_candidate_shell(cand: &ResolvedCandidate) -> ResolvedCandidate {
    ResolvedCandidate {
        accession: cand.accession.clone(),
        entry_name: cand.entry_name.clone(),
        tax_id: cand.tax_id,
        coarse_tax: cand.coarse_tax,
        lineage_tax6: cand.lineage_tax6,
        seq: cand.seq.clone(),
        seq_hash64: cand.seq_hash64,
        u30_seq_id: cand.u30_seq_id,
        u30_cid: cand.u30_cid,
        sprot_cid: cand.sprot_cid,
        loc10_mask: cand.loc10_mask,
        mem_assoc4_mask: cand.mem_assoc4_mask,
        source: CandidateKind::Loc10Only,
    }
}

fn try_admit_legacy_no_ft_tm_beta_slab(
    cand: &ResolvedCandidate,
    eval_3d: &Protein3dEval,
    row: &SortingTmCandidate,
    ctx: &ClassifyContext<'_>,
    verified_sorting: Option<&SortingResolution>,
    has_rule_only_sorting: bool,
    audit: Option<BiasAuditSample>,
) -> Option<EvalOutcome> {
    let beta_slab = select_silver_slab(eval_3d, cand.seq.len(), ctx.slab_gate)?;
    if beta_slab.class != MembraneSlabClass::BetaOmp {
        return None;
    }
    let eligible = (row.has_beta_omp_kw || row.has_outer_membrane_cc)
        || (verified_sorting.is_none()
            && cand.coarse_tax == CoarseTaxonomy::Bac
            && passes_strict_unannotated_beta_barrel_gate(beta_slab));
    if !eligible {
        return None;
    }
    let slab_spans = beta_slab.spans.clone();
    let slab_observed = beta_slab.slab_observed.clone();
    let slab_orientation_score = beta_slab.slab_orientation_score;
    let slab_source = beta_slab.source;
    let admitted_topo_doms: Vec<_> = row
        .topo_doms
        .iter()
        .copied()
        .filter(|d| d.evidence.is_admitted_under(ctx.evidence_policy))
        .collect();
    let marginalize_sp = has_rule_only_sorting || verified_sorting.is_none();
    let cloned_eval = Protein3dEval {
        afdb_features: eval_3d.afdb_features.clone(),
        pdb_slab: None,
        afdb_slab: None,
        rejected_truncated_afdb: eval_3d.rejected_truncated_afdb,
    };
    Some(finalize_membrane_admitted(
        clone_resolved_candidate_shell(cand),
        cloned_eval,
        MembraneAdmitSpec {
            primary_class: TopoProteinClass::BetaOmp,
            label_tier: LabelSourceTier::SilverSlab3d,
            verified_sorting: verified_sorting.copied(),
            has_rule_only_sorting: marginalize_sp,
            tm_spans: &slab_spans,
            topo_doms: &admitted_topo_doms,
            intramems: &[],
            slab_observed: Some(&slab_observed),
            slab_orientation_score,
            slab_source,
            origin: AdmitOrigin::RescuedNoFtTmBetaOmp,
            shard_format: ctx.shard_format,
            protected_loop_positions_1based: &[],
            is_memprotmd_nag_oriented: false,
            is_unannotated_or_250_silver: false,
        },
        audit,
    ))
}

fn try_admit_pdb_beta_omp(
    cand: &ResolvedCandidate,
    eval_3d: &Protein3dEval,
    row: &SortingTmCandidate,
    ctx: &ClassifyContext<'_>,
    verified_sorting: Option<&SortingResolution>,
    has_rule_only_sorting: bool,
    audit: Option<BiasAuditSample>,
) -> Option<EvalOutcome> {
    let pdb = eval_3d.pdb_slab.as_ref()?;
    if pdb.class != MembraneSlabClass::BetaOmp
        || !passes_silver_slab_gate(pdb, cand.seq.len(), ctx.slab_gate)
    {
        return None;
    }
    let slab_spans = pdb.spans.clone();
    let slab_observed = pdb.slab_observed.clone();
    let slab_orientation_score = pdb.slab_orientation_score;
    let admitted_topo_doms: Vec<_> = row
        .topo_doms
        .iter()
        .copied()
        .filter(|d| d.evidence.is_admitted_under(ctx.evidence_policy))
        .collect();
    let marginalize_sp = has_rule_only_sorting || verified_sorting.is_none();
    let cloned_eval = Protein3dEval {
        afdb_features: eval_3d.afdb_features.clone(),
        pdb_slab: None,
        afdb_slab: None,
        rejected_truncated_afdb: eval_3d.rejected_truncated_afdb,
    };
    let res = finalize_membrane_admitted(
        clone_resolved_candidate_shell(cand),
        cloned_eval,
        MembraneAdmitSpec {
            primary_class: TopoProteinClass::BetaOmp,
            label_tier: LabelSourceTier::SilverSlab3d,
            verified_sorting: verified_sorting.copied(),
            has_rule_only_sorting: marginalize_sp,
            tm_spans: &slab_spans,
            topo_doms: &admitted_topo_doms,
            intramems: &[],
            slab_observed: Some(&slab_observed),
            slab_orientation_score,
            slab_source: SlabSourceKind::Pdb100,
            origin: AdmitOrigin::PdbBetaOmp,
            shard_format: ctx.shard_format,
            protected_loop_positions_1based: &[],
            is_memprotmd_nag_oriented: false,
            is_unannotated_or_250_silver: false,
        },
        audit,
    );
    matches!(res, EvalOutcome::Admitted(_, _)).then_some(res)
}

fn try_admit_partial_gold_sp_tm(
    cand: &ResolvedCandidate,
    eval_3d: &Protein3dEval,
    sort: &SortingResolution,
    ctx: &ClassifyContext<'_>,
) -> Option<AdmittedProtein> {
    if sort.class != TopoProteinClass::SecSpi || !sort.cleavage_is_gold269 {
        return None;
    }
    let cs = sort.prefix.exact_end_1based?;
    let masks = build_partial_gold_sp_tm_masks(
        cand.seq.len(),
        cs,
        pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    )?;
    let len = cand.seq.len();
    let unpacked =
        unpack_afdb_3d_features_opt(eval_3d.afdb_features.clone(), len, ctx.shard_format);
    let flags = presence_flags::HAS_SEC_SPI
        | presence_flags::HAS_EXACT_CLEAVAGE
        | presence_flags::HAS_GOLD269_CLEAVAGE
        | unpacked.f3d_flag;
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let base_v5 =
        v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL | v5_supervision_flags::IS_PARTIAL_GOLD_SP_TM;
    let (loc10_mask, mem_assoc4_mask, v5_flags) = compose_v5_flags(
        ctx.shard_format,
        base_v5,
        cand.loc10_mask,
        cand.mem_assoc4_mask,
    );
    Some(AdmittedProtein {
        accession: cand.accession.clone(),
        tax_id: cand.tax_id,
        coarse_tax: cand.coarse_tax,
        lineage_tax6: cand.lineage_tax6,
        seq: cand.seq.clone(),
        seq_hash64: cand.seq_hash64,
        u30_seq_id: cand.u30_seq_id,
        u30_cid: cand.u30_cid,
        sprot_cid: cand.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::SecSpi,
        label_tier: LabelSourceTier::Gold269,
        cleavage_pos: cs,
        presence_flags: flags,
        tm_span_count: 0,
        slab_orientation_score: 0.0,
        slab_source: SlabSourceKind::None,
        afdb_mean_plddt: unpacked.mean_plddt,
        afdb_slab_class: unpacked.slab_class,
        origin: AdmitOrigin::PartialGoldSpTm,
        meta_flags: AdmittedMetaFlags::default(),
        loc10_mask,
        mem_assoc4_mask,
        v5_supervision_flags: v5_flags,
        label_masks: masks,
        struct_3d: unpacked.struct_3d,
        has_3d_col: unpacked.has_3d_col,
        states_3di: unpacked.states_3di,
    })
}

fn extract_uniprot_tm_class_and_spans(
    row: &SortingTmCandidate,
) -> (TopoProteinClass, Vec<Span1Based>) {
    let primary_class = if row
        .transmems
        .iter()
        .any(|t| t.kind == TransmemKind::BetaStranded)
    {
        TopoProteinClass::BetaOmp
    } else {
        TopoProteinClass::AlphaTm
    };
    let spans: Vec<Span1Based> = row
        .transmems
        .iter()
        .map(|t| Span1Based {
            start_1based: t.start_1based,
            end_1based: t.end_1based,
        })
        .collect();
    (primary_class, spans)
}

fn filter_admitted_topo_and_intramem(
    row: &SortingTmCandidate,
    policy: EvidenceAdmissionPolicy,
) -> (Vec<ParsedTopoDomFt>, Vec<ParsedIntramemFt>) {
    let topo = row
        .topo_doms
        .iter()
        .copied()
        .filter(|d| d.evidence.is_admitted_under(policy))
        .collect();
    let intramem = row
        .intramems
        .iter()
        .copied()
        .filter(|m| m.evidence.is_admitted_under(policy))
        .collect();
    (topo, intramem)
}

fn disabled_slab_tm_skip_reason(
    row: &SortingTmCandidate,
    policy: EvidenceAdmissionPolicy,
    is_mixed_rule_tm: bool,
) -> SkipReason {
    let saw_similarity = row
        .transmems
        .iter()
        .any(|t| t.evidence == FtEvidenceTier::SimilarityOrLegacy);
    if policy == EvidenceAdmissionPolicy::StrictV4 && saw_similarity {
        SkipReason::StrictV4Evidence
    } else if is_mixed_rule_tm {
        SkipReason::MixedRuleTm
    } else {
        SkipReason::RuleOnlyWithoutSlab
    }
}

fn classify_transmem_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: &ClassifyContext<'_>,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let CandidateKind::SortingTm {
        ref row,
        ref memprotmd,
    } = cand.source
    else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let admitted_tm_cnt = row
        .transmems
        .iter()
        .filter(|t| t.evidence.is_admitted_under(ctx.evidence_policy))
        .count();
    let all_admitted_tm = !row.transmems.is_empty() && admitted_tm_cnt == row.transmems.len();
    let has_gold269_tm = row
        .transmems
        .iter()
        .any(|t| t.evidence == FtEvidenceTier::Gold269);
    let is_mixed_rule_tm = admitted_tm_cnt > 0 && !all_admitted_tm;
    let (admitted_topo_doms, admitted_intramems) =
        filter_admitted_topo_and_intramem(row, ctx.evidence_policy);

    // Precedence (`INV-TOPO-V4-MEMPROTMD-AND-NAG-1`):
    // 1. Complete Gold269 FT TRANSMEM
    // 2. GoldMemProtMd (supersedes Curated305, incomplete/mixed, SimilarityOrLegacy, RuleOnly)
    // 3. Complete Curated305 (or LegacyV2 non-rule) FT TRANSMEM
    // 4. Legacy SilverSlab3d (ONLY when `SilverSlabPolicy::EnabledLegacy`)
    if all_admitted_tm && has_gold269_tm {
        let (primary_class, spans) = extract_uniprot_tm_class_and_spans(row);
        return admit_uniprot_tm_protein(
            cand,
            eval_3d,
            UniprotTmContext {
                primary_class,
                spans: &spans,
                label_tier: LabelSourceTier::Gold269,
                is_unannotated_or_250_silver: false,
                verified_sorting,
                has_rule_only_sorting,
                admitted_topo_doms: &admitted_topo_doms,
                admitted_intramems: &admitted_intramems,
                shard_format: ctx.shard_format,
            },
            audit,
        );
    }
    if let Some(mpm) = memprotmd {
        let mpm_owned = (**mpm).clone();
        let parsed_transits = row.transits.clone();
        return admit_memprotmd_protein(
            cand,
            eval_3d,
            &mpm_owned,
            MemProtMdJoinContext {
                verified_sorting,
                has_rule_only_sorting,
                parsed_transits: &parsed_transits,
                admitted_topo_doms: &admitted_topo_doms,
                admitted_intramems: &admitted_intramems,
            },
            ctx,
            audit,
        );
    }
    if all_admitted_tm {
        let (primary_class, spans) = extract_uniprot_tm_class_and_spans(row);
        let is_legacy_silver = row
            .transmems
            .iter()
            .any(|t| t.evidence == FtEvidenceTier::SimilarityOrLegacy);
        return admit_uniprot_tm_protein(
            cand,
            eval_3d,
            UniprotTmContext {
                primary_class,
                spans: &spans,
                label_tier: LabelSourceTier::SilverNonRule,
                is_unannotated_or_250_silver: is_legacy_silver,
                verified_sorting,
                has_rule_only_sorting,
                admitted_topo_doms: &admitted_topo_doms,
                admitted_intramems: &admitted_intramems,
                shard_format: ctx.shard_format,
            },
            audit,
        );
    }
    classify_transmem_fallback(
        cand,
        eval_3d,
        ctx,
        TransmemFallbackState {
            verified_sorting,
            has_rule_only_sorting,
            is_mixed_rule_tm,
            admitted_topo_doms: &admitted_topo_doms,
            admitted_intramems: &admitted_intramems,
        },
        audit,
    )
}

#[derive(Copy, Clone)]
struct TransmemFallbackState<'a> {
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    is_mixed_rule_tm: bool,
    admitted_topo_doms: &'a [ParsedTopoDomFt],
    admitted_intramems: &'a [ParsedIntramemFt],
}

fn classify_transmem_fallback(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: &ClassifyContext<'_>,
    state: TransmemFallbackState<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let CandidateKind::SortingTm { ref row, .. } = cand.source else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };
    if ctx.silver_slab_policy == SilverSlabPolicy::PdbBetaOmpOnly
        && (row.has_beta_omp_kw
            || row.has_outer_membrane_cc
            || row
                .transmems
                .iter()
                .any(|t| t.kind == TransmemKind::BetaStranded))
        && let Some(outcome) = try_admit_pdb_beta_omp(
            &cand,
            &eval_3d,
            row,
            ctx,
            state.verified_sorting.as_ref(),
            state.has_rule_only_sorting,
            audit.clone(),
        )
    {
        return outcome;
    }
    if ctx.shard_format == PvtshdFormatVersion::V4
        && let Some(ref sort) = state.verified_sorting
        && let Some(admitted) = try_admit_partial_gold_sp_tm(&cand, &eval_3d, sort, ctx)
    {
        return EvalOutcome::Admitted(Box::new(admitted), audit);
    }
    if matches!(
        ctx.silver_slab_policy,
        SilverSlabPolicy::Disabled | SilverSlabPolicy::PdbBetaOmpOnly
    ) {
        let reason = disabled_slab_tm_skip_reason(row, ctx.evidence_policy, state.is_mixed_rule_tm);
        return fallback_loc10_or_skip(cand, eval_3d, ctx.shard_format, reason, audit);
    }
    admit_silver_slab_protein(
        cand,
        eval_3d,
        SilverSlabContext {
            slab_gate: ctx.slab_gate,
            shard_format: ctx.shard_format,
            verified_sorting: state.verified_sorting,
            has_rule_only_sorting: state.has_rule_only_sorting,
            is_mixed_rule_tm: state.is_mixed_rule_tm,
            admitted_topo_doms: state.admitted_topo_doms,
            admitted_intramems: state.admitted_intramems,
        },
        audit,
    )
}

#[derive(Copy, Clone)]
struct UniprotTmContext<'a> {
    primary_class: TopoProteinClass,
    spans: &'a [Span1Based],
    label_tier: LabelSourceTier,
    is_unannotated_or_250_silver: bool,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    admitted_topo_doms: &'a [ParsedTopoDomFt],
    admitted_intramems: &'a [ParsedIntramemFt],
    shard_format: PvtshdFormatVersion,
}

fn admit_uniprot_tm_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    u_ctx: UniprotTmContext<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let is_legacy_silver = u_ctx.is_unannotated_or_250_silver
        || u_ctx
            .verified_sorting
            .as_ref()
            .is_some_and(|s| s.is_unannotated_or_250_silver);
    finalize_membrane_admitted(
        cand,
        eval_3d,
        MembraneAdmitSpec {
            primary_class: u_ctx.primary_class,
            label_tier: u_ctx.label_tier,
            verified_sorting: u_ctx.verified_sorting,
            has_rule_only_sorting: u_ctx.has_rule_only_sorting,
            tm_spans: u_ctx.spans,
            topo_doms: u_ctx.admitted_topo_doms,
            intramems: u_ctx.admitted_intramems,
            slab_observed: None,
            slab_orientation_score: 0.0,
            slab_source: SlabSourceKind::None,
            origin: AdmitOrigin::SwissProtTsv,
            shard_format: u_ctx.shard_format,
            protected_loop_positions_1based: &[],
            is_memprotmd_nag_oriented: false,
            is_unannotated_or_250_silver: is_legacy_silver,
        },
        audit,
    )
}

#[derive(Copy, Clone)]
struct MemProtMdJoinContext<'a> {
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    parsed_transits: &'a [crate::uniprot_tsv::ParsedTransitFt],
    admitted_topo_doms: &'a [ParsedTopoDomFt],
    admitted_intramems: &'a [ParsedIntramemFt],
}

fn admit_memprotmd_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    mpm: &MemProtMdRecord,
    join: MemProtMdJoinContext<'_>,
    ctx: &ClassifyContext<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let Some(validated) = validate_memprotmd_whole_chain(mpm, cand.seq.len()) else {
        return EvalOutcome::Skipped(SkipReason::MemProtMdInvalidChain, audit);
    };
    let primary_class = match mpm.tm_class {
        TransmemKind::AlphaHelical => TopoProteinClass::AlphaTm,
        TransmemKind::BetaStranded => TopoProteinClass::BetaOmp,
    };
    let compatible_sorting = join.verified_sorting.filter(|s| {
        if primary_class == TopoProteinClass::BetaOmp {
            s.prefix.state_bit == crate::types::crf_state::SEC_SPI
        } else {
            true
        }
    });
    let marginalize_sp = join.has_rule_only_sorting
        || (compatible_sorting.is_none() && validated.earliest_modeled_1based > 1)
        || (primary_class == TopoProteinClass::BetaOmp && compatible_sorting.is_none());

    let mut synthesized_nag = Vec::new();
    let mut protected_nag_positions: Vec<u16> = Vec::new();
    let mut is_nag_oriented = false;
    let effective_topo_doms: &[ParsedTopoDomFt] = if join.admitted_topo_doms.is_empty() {
        if let Some(anchors) = ctx.nag_anchors_by_acc.get(&cand.accession) {
            synthesized_nag = synthesize_nag_oriented_topo_doms(&NagOrientationContext {
                seq: &cand.seq,
                coarse_tax: cand.coarse_tax,
                primary_class,
                parsed_transits: join.parsed_transits,
                verified_sorting: compatible_sorting.as_ref().map(|s| s.prefix),
                has_rule_only_sorting: join.has_rule_only_sorting,
                tm_spans: &mpm.spans,
                slab_observed: &validated.slab_observed,
                earliest_modeled_1based: validated.earliest_modeled_1based,
                anchors,
            });
            is_nag_oriented = !synthesized_nag.is_empty();
            if is_nag_oriented {
                protected_nag_positions.extend(anchors.iter().map(|a| a.pos_1based));
            }
        }
        &synthesized_nag
    } else {
        join.admitted_topo_doms
    };

    let is_legacy_silver = compatible_sorting
        .as_ref()
        .is_some_and(|s| s.is_unannotated_or_250_silver);

    finalize_membrane_admitted(
        cand,
        eval_3d,
        MembraneAdmitSpec {
            primary_class,
            label_tier: LabelSourceTier::GoldMemProtMd,
            verified_sorting: compatible_sorting,
            has_rule_only_sorting: marginalize_sp,
            tm_spans: &mpm.spans,
            topo_doms: effective_topo_doms,
            intramems: join.admitted_intramems,
            slab_observed: Some(&validated.slab_observed),
            slab_orientation_score: 0.0,
            slab_source: SlabSourceKind::None,
            origin: AdmitOrigin::MemProtMd,
            shard_format: ctx.shard_format,
            protected_loop_positions_1based: &protected_nag_positions,
            is_memprotmd_nag_oriented: is_nag_oriented,
            is_unannotated_or_250_silver: is_legacy_silver,
        },
        audit,
    )
}

fn admit_pure_sorting_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    sort: &SortingResolution,
    shard_format: PvtshdFormatVersion,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let spec = CrfMaskBuildSpec {
        seq_len: cand.seq.len(),
        primary_class: sort.class,
        coarse_tax: cand.coarse_tax,
        verified_sorting: Some(sort.prefix),
        has_rule_only_sorting: false,
        tm_spans: &[],
        topo_doms: &[],
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    };
    let Some(mask_res) = build_crf_label_masks(&spec) else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let len = cand.seq.len();
    let unpacked = unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let mut flags = sort.presence_bit | unpacked.f3d_flag;
    let cleavage_pos = sort.prefix.exact_end_1based.unwrap_or(0);
    if cleavage_pos > 0 {
        flags |= presence_flags::HAS_EXACT_CLEAVAGE;
        if sort.cleavage_is_gold269 {
            flags |= presence_flags::HAS_GOLD269_CLEAVAGE;
        }
    }
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let meta_bits = if sort.is_unannotated_or_250_silver {
        AdmittedMetaFlags::UNANNOTATED_OR_250_SILVER
    } else {
        0
    };
    let (loc10_mask, mem_assoc4_mask, v5_flags) = compose_v5_flags(
        shard_format,
        v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
        cand.loc10_mask,
        cand.mem_assoc4_mask,
    );
    EvalOutcome::Admitted(
        Box::new(AdmittedProtein {
            accession: cand.accession,
            tax_id: cand.tax_id,
            coarse_tax: cand.coarse_tax,
            lineage_tax6: cand.lineage_tax6,
            seq: cand.seq,
            seq_hash64: cand.seq_hash64,
            u30_seq_id: cand.u30_seq_id,
            u30_cid: cand.u30_cid,
            sprot_cid: cand.sprot_cid,
            cluster_key,
            primary_class: sort.class,
            label_tier: sort.tier,
            cleavage_pos,
            presence_flags: flags,
            tm_span_count: 0,
            slab_orientation_score: 0.0,
            slab_source: SlabSourceKind::None,
            afdb_mean_plddt: unpacked.mean_plddt,
            afdb_slab_class: unpacked.slab_class,
            origin: AdmitOrigin::SwissProtTsv,
            meta_flags: AdmittedMetaFlags::new(meta_bits),
            loc10_mask,
            mem_assoc4_mask,
            v5_supervision_flags: v5_flags,
            label_masks: mask_res.label_masks,
            struct_3d: unpacked.struct_3d,
            has_3d_col: unpacked.has_3d_col,
            states_3di: unpacked.states_3di,
        }),
        audit,
    )
}

#[derive(Copy, Clone)]
struct SilverSlabContext<'a> {
    slab_gate: &'a SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    is_mixed_rule_tm: bool,
    admitted_topo_doms: &'a [ParsedTopoDomFt],
    admitted_intramems: &'a [ParsedIntramemFt],
}

fn admit_silver_slab_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: SilverSlabContext<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let len = cand.seq.len();
    let preferred_slab = select_silver_slab(&eval_3d, len, ctx.slab_gate);
    let Some(slab) = preferred_slab else {
        let has_any_slab_under_coverage = eval_3d
            .pdb_slab
            .as_ref()
            .or(eval_3d.afdb_slab.as_ref())
            .is_some_and(|s| s.class != MembraneSlabClass::Soluble && !s.spans.is_empty());
        let reason = if ctx.is_mixed_rule_tm {
            SkipReason::MixedRuleTm
        } else if has_any_slab_under_coverage {
            SkipReason::SlabLowCoverage
        } else {
            SkipReason::RuleOnlyWithoutSlab
        };
        return EvalOutcome::Skipped(reason, audit);
    };

    let primary_class = match slab.class {
        MembraneSlabClass::AlphaTm => TopoProteinClass::AlphaTm,
        MembraneSlabClass::BetaOmp => TopoProteinClass::BetaOmp,
        MembraneSlabClass::Soluble => {
            return EvalOutcome::Skipped(SkipReason::RuleOnlyWithoutSlab, audit);
        }
    };
    let slab_spans = slab.spans.clone();
    let slab_observed = slab.slab_observed.clone();
    let slab_orientation_score = slab.slab_orientation_score;
    let slab_source = slab.source;
    let marginalize_sp = ctx.has_rule_only_sorting
        || (primary_class == TopoProteinClass::BetaOmp && ctx.verified_sorting.is_none());

    finalize_membrane_admitted(
        cand,
        eval_3d,
        MembraneAdmitSpec {
            primary_class,
            label_tier: LabelSourceTier::SilverSlab3d,
            verified_sorting: ctx.verified_sorting,
            has_rule_only_sorting: marginalize_sp,
            tm_spans: &slab_spans,
            topo_doms: ctx.admitted_topo_doms,
            intramems: ctx.admitted_intramems,
            slab_observed: Some(&slab_observed),
            slab_orientation_score,
            slab_source,
            origin: AdmitOrigin::SwissProtTsv,
            shard_format: ctx.shard_format,
            protected_loop_positions_1based: &[],
            is_memprotmd_nag_oriented: false,
            is_unannotated_or_250_silver: false,
        },
        audit,
    )
}

fn select_silver_slab<'a>(
    eval_3d: &'a Protein3dEval,
    seq_len: usize,
    gate: &SlabConfidenceGate,
) -> Option<&'a crate::features_3d::ProjectedChainSlab> {
    if let Some(ref pdb) = eval_3d.pdb_slab
        && passes_silver_slab_gate(pdb, seq_len, gate)
    {
        return Some(pdb);
    }
    if let Some(ref afdb) = eval_3d.afdb_slab
        && passes_silver_slab_gate(afdb, seq_len, gate)
    {
        return Some(afdb);
    }
    None
}

#[derive(Copy, Clone)]
struct MembraneAdmitSpec<'a> {
    primary_class: TopoProteinClass,
    label_tier: LabelSourceTier,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    tm_spans: &'a [Span1Based],
    topo_doms: &'a [ParsedTopoDomFt],
    intramems: &'a [ParsedIntramemFt],
    slab_observed: Option<&'a [bool]>,
    slab_orientation_score: f32,
    slab_source: SlabSourceKind,
    origin: AdmitOrigin,
    shard_format: PvtshdFormatVersion,
    protected_loop_positions_1based: &'a [u16],
    is_memprotmd_nag_oriented: bool,
    is_unannotated_or_250_silver: bool,
}

fn compute_membrane_presence_flags(
    primary_class: TopoProteinClass,
    label_tier: LabelSourceTier,
    compatible_sorting: Option<&SortingResolution>,
    has_oriented_topo_dom: bool,
    has_intramem: bool,
    slab_source: SlabSourceKind,
    f3d_flag: u16,
) -> (u16, u16) {
    let mut flags = f3d_flag;
    if primary_class == TopoProteinClass::BetaOmp {
        flags |= presence_flags::HAS_BETA_OMP;
    } else {
        flags |= presence_flags::HAS_ALPHA_TM;
    }
    if label_tier == LabelSourceTier::GoldMemProtMd {
        flags |= presence_flags::HAS_MEMPROTMD_LABEL;
    }
    let cleavage_pos = if let Some(s) = compatible_sorting {
        flags |= s.presence_bit;
        let cp = s.prefix.exact_end_1based.unwrap_or(0);
        if cp > 0 {
            flags |= presence_flags::HAS_EXACT_CLEAVAGE;
            if s.cleavage_is_gold269 {
                flags |= presence_flags::HAS_GOLD269_CLEAVAGE;
            }
        }
        cp
    } else {
        0
    };
    if has_oriented_topo_dom {
        flags |= presence_flags::HAS_ORIENTED_TOPO_DOM;
    }
    if has_intramem {
        flags |= presence_flags::HAS_INTRAMEM;
    }
    match slab_source {
        SlabSourceKind::Pdb100 => flags |= presence_flags::HAS_PDB_SLAB_LABEL,
        SlabSourceKind::Afdb => flags |= presence_flags::HAS_AFDB_SLAB_LABEL,
        SlabSourceKind::None => {}
    }
    (flags, cleavage_pos)
}

fn finalize_membrane_admitted(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    admit: MembraneAdmitSpec<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let compatible_sorting = admit.verified_sorting.filter(|s| {
        if admit.primary_class == TopoProteinClass::BetaOmp {
            s.prefix.state_bit == crate::types::crf_state::SEC_SPI
        } else {
            true
        }
    });

    let silver_slab_non_tm_policy = match (admit.label_tier, admit.primary_class) {
        (LabelSourceTier::SilverSlab3d, _) => SilverSlabNonTmPolicy::DEFAULT_V3,
        (LabelSourceTier::GoldMemProtMd, TopoProteinClass::AlphaTm) => {
            SilverSlabNonTmPolicy::MEMPROTMD_ALPHA_COLLAR
        }
        (LabelSourceTier::GoldMemProtMd, TopoProteinClass::BetaOmp) => {
            SilverSlabNonTmPolicy::MEMPROTMD_BETA_COLLAR
        }
        _ => SilverSlabNonTmPolicy::StrictLoop,
    };
    let spec = CrfMaskBuildSpec {
        seq_len: cand.seq.len(),
        primary_class: admit.primary_class,
        coarse_tax: cand.coarse_tax,
        verified_sorting: compatible_sorting.as_ref().map(|s| s.prefix),
        has_rule_only_sorting: admit.has_rule_only_sorting,
        tm_spans: admit.tm_spans,
        topo_doms: admit.topo_doms,
        intramems: admit.intramems,
        slab_observed: admit.slab_observed,
        silver_slab_non_tm_policy,
        protected_loop_positions_1based: admit.protected_loop_positions_1based,
        min_tm_duration_aa: pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    };
    let Some(mask_res) = build_crf_label_masks(&spec) else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let len = cand.seq.len();
    let unpacked = unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, admit.shard_format);
    let (flags, cleavage_pos) = compute_membrane_presence_flags(
        admit.primary_class,
        admit.label_tier,
        compatible_sorting.as_ref(),
        mask_res.has_oriented_topo_dom,
        !admit.intramems.is_empty(),
        admit.slab_source,
        unpacked.f3d_flag,
    );

    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let tm_span_count = u16::try_from(admit.tm_spans.len()).unwrap_or(u16::MAX);
    let meta_flags = build_membrane_meta_flags(&admit, &mask_res);
    let eff_mem = if cand.loc10_mask != 0 || cand.mem_assoc4_mask != 0 {
        (cand.mem_assoc4_mask & !mem_assoc4_bits::SOLUBLE) | mem_assoc4_bits::TRANSMEMBRANE
    } else {
        0
    };
    let (loc10_mask, mem_assoc4_mask, v5_flags) = compose_v5_flags(
        admit.shard_format,
        v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
        cand.loc10_mask,
        eff_mem,
    );
    EvalOutcome::Admitted(
        Box::new(AdmittedProtein {
            accession: cand.accession,
            tax_id: cand.tax_id,
            coarse_tax: cand.coarse_tax,
            lineage_tax6: cand.lineage_tax6,
            seq: cand.seq,
            seq_hash64: cand.seq_hash64,
            u30_seq_id: cand.u30_seq_id,
            u30_cid: cand.u30_cid,
            sprot_cid: cand.sprot_cid,
            cluster_key,
            primary_class: admit.primary_class,
            label_tier: admit.label_tier,
            cleavage_pos,
            presence_flags: flags,
            tm_span_count,
            slab_orientation_score: admit.slab_orientation_score,
            slab_source: admit.slab_source,
            afdb_mean_plddt: unpacked.mean_plddt,
            afdb_slab_class: unpacked.slab_class,
            origin: admit.origin,
            meta_flags,
            loc10_mask,
            mem_assoc4_mask,
            v5_supervision_flags: v5_flags,
            label_masks: mask_res.label_masks,
            struct_3d: unpacked.struct_3d,
            has_3d_col: unpacked.has_3d_col,
            states_3di: unpacked.states_3di,
        }),
        audit,
    )
}

fn build_membrane_meta_flags(
    admit: &MembraneAdmitSpec<'_>,
    mask_res: &crate::crf_labels::CrfMaskBuildResult,
) -> AdmittedMetaFlags {
    let mut meta_bits = 0u8;
    if admit.is_memprotmd_nag_oriented && mask_res.has_oriented_topo_dom {
        meta_bits |= AdmittedMetaFlags::MEMPROTMD_NAG_ORIENTED;
    }
    if admit.is_unannotated_or_250_silver {
        meta_bits |= AdmittedMetaFlags::UNANNOTATED_OR_250_SILVER;
    }
    if mask_res.n_term_sorting_marginalized {
        meta_bits |= AdmittedMetaFlags::N_TERM_SORTING_MARGINALIZED;
    }
    if mask_res.adjacent_tm_junctions_relaxed > 0 {
        meta_bits |= AdmittedMetaFlags::ADJACENT_TM_JUNCTION;
    }
    AdmittedMetaFlags::new(meta_bits)
}

struct UnpackedAfdb3d {
    struct_3d: Vec<f32>,
    has_3d_col: Vec<bool>,
    states_3di: Vec<State3Di>,
    mean_plddt: u8,
    slab_class: MembraneSlabClass,
    f3d_flag: u16,
}

fn unpack_afdb_3d_features_opt(
    afdb_features: Option<Afdb3dFeaturesV2>,
    len: usize,
    shard_format: PvtshdFormatVersion,
) -> UnpackedAfdb3d {
    if let Some(afdb) = afdb_features {
        let slab_class = afdb.slab_class;
        let mean_plddt = afdb.mean_plddt;
        let (struct_3d, has_3d_col, states_3di) = match shard_format {
            PvtshdFormatVersion::V2 => (afdb.struct_3d, afdb.has_3d_col, afdb.states_3di),
            PvtshdFormatVersion::V1 | PvtshdFormatVersion::V3 | PvtshdFormatVersion::V4 => {
                let v1 = afdb.to_v1();
                (v1.struct_3d, v1.has_3d_col, v1.states_3di)
            }
        };
        UnpackedAfdb3d {
            struct_3d,
            has_3d_col,
            states_3di,
            mean_plddt,
            slab_class,
            f3d_flag: presence_flags::HAS_3D_FEATURES,
        }
    } else {
        UnpackedAfdb3d {
            struct_3d: vec![0.0f32; len * shard_format.struct3d_channels()],
            has_3d_col: vec![false; len],
            states_3di: vec![State3Di::Unknown; len],
            mean_plddt: NO_AFDB_PLDDT_SENTINEL,
            slab_class: MembraneSlabClass::Soluble,
            f3d_flag: 0,
        }
    }
}

#[inline]
pub(crate) const fn canonical_cluster_key(
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    seq_hash64: u64,
) -> CanonicalClusterKey {
    if let Some(c) = u30_cid {
        CanonicalClusterKey::UniRef30(c)
    } else if let Some(c) = sprot_cid {
        CanonicalClusterKey::Sprot2503(c)
    } else {
        CanonicalClusterKey::Singleton(seq_hash64)
    }
}
