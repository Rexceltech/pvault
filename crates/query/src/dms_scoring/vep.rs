//! `PVVEP01` Multimodal Neural DMS & Clinical Variant Scoring Driver (`pvault_query::dms_scoring::vep`).
//!
//! Executes pure-Rust zero-copy `PVVEP01` inference across all 4 benchmark tracks (`dms-subs`,
//! `dms-indels`, `clinical-subs`, `clinical-indels`) in both `--mode standalone` and `--mode vault`,
//! enforcing:
//! - Strict modality isolation and `--msa-only` 0-3D execution,
//! - Deterministic zero-modality fallback (`BLOSUM62` / `-|len(mut) - len(wt)|`) with explicit
//!   `fallback_variants` accounting (never evaluating a sequence-blind neural pass),
//! ## Score Unit Transparency (`score-dms` vs. `pvault audit`)
//! * **`score-dms` (`PVVEP07` dual-tower)**: emits cross-gene unit-RMS standardized scores
//!   ([`VepScoreUnit::CrossGeneUnitRmsZ`]) for direct Spearman/AUROC ranking across `ProteinGym` and
//!   `ClinVar` cohorts.
//! * **`score-dms` (`PVVEP01` legacy Potts)**: emits Potts log-energy differences in nats
//!   ([`VepScoreUnit::LegacyPottsNats`]).
//! * **`pvault audit` (`ConstructFitnessSummary::delta_e_total`)**: converts the exact same
//!   underlying tower outputs into calibrated log-odds bits ([`VepScoreUnit::CalibratedLogOddsBits`])
//!   via the exact affine map `audit_bits = score_dms_z * fused.scale_bits()` (`PVVEP07`) or
//!   `audit_bits = score_dms_nats * std::f64::consts::LOG2_E` (`PVVEP01`), guaranteeing identical
//!   within-protein variant ordering (zero silent unit divergence).

use super::scorers::{
    build_giant_indel_windows, find_indel_edit_span, parse_csv_line, parse_mutant_spec,
    seq_str_to_residues, slice_variant_to_window, write_score_csv_row,
};
use super::vep_features::{
    EvoV5FeatureBundle, OwnedAnalyticalIndel3d, OwnedPvvepPhyloMsa, OwnedPvvepStruct3d,
    OwnedVepAnalyticalMsa, ResolvedVepBackbone, StandaloneEvoV5MsaSpec, VepPhyloMsaScratch,
    build_vep_struct_3d_and_indel_from_backbone, build_vep_struct_3d_from_backbone,
    extract_standalone_a2m_phylo_msa_for_vep_with_analytical, extract_standalone_evo_v5_features,
    extract_vault_evo_v5_features, extract_vault_phylo_msa_for_vep_with_analytical,
    resolve_giant_vep_assay_3d, resolve_giant_vep_assay_3d_with_indel, resolve_vep_assay_backbone,
};
use super::{
    AssayScoringDiag, DmsScoreConfig, DmsScoringMode, DmsVaultBundle, ManifestEntry,
    VepModalityPolicy, read_indel_variant_sequences,
};
use crate::service::MappedPvvepModel;
use pvault_core::biophysics::pvvep::{
    MAX_VEP_SEQ_LEN, Pvvep07FusedOutput, Pvvep07ProteinInput, Pvvep07Scratch, Pvvep08FusedOutput,
    Pvvep08WeightsView, PvvepAnyWeightsView, PvvepModalityRegime, PvvepPottsOutput,
    PvvepProteinInput, PvvepScratch, fuse_pvvep07_towers, fuse_pvvep08_towers, infer_pvvep,
    resolve_pvvep_regime, run_pvvep07_evo_forward, run_pvvep07_struct3d_forward,
    run_pvvep08_evo_forward, run_pvvep08_struct3d_forward, score_indel_edit,
    score_multi_mutant_delta_e, score_pvvep07_indel_edit_span_unified_mdi_with_3d,
    score_pvvep07_multi_mutant, score_pvvep07_single_mutant,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d, score_single_mutant_delta_e,
};
use pvault_core::epistasis::{Indel3dBundle, score_analytical_indel_edit_bits};
use pvault_core::types::Residue;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Closed 1-byte score unit discriminator explicitly distinguishing `score-dms` cross-gene
/// benchmark units from `pvault audit` calibrated bit units (`size_of == 1`, `size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum VepScoreUnit {
    /// `PVVEP07` `score-dms` cross-gene unit-RMS standardized score (`z`; convert to `pvault audit`
    /// bits via `z * fused.scale_bits()`).
    CrossGeneUnitRmsZ = 1,
    /// Legacy `PVVEP01` Potts `score-dms` score in natural log units (`nats`; convert to `pvault
    /// audit` bits via `nats * LOG2_E`).
    LegacyPottsNats = 2,
    /// `pvault audit` calibrated log-odds mutational fitness units (`bits`, `delta_e_total`).
    CalibratedLogOddsBits = 3,
}

const _: () = assert!(core::mem::size_of::<VepScoreUnit>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepScoreUnit>>() == 1);

impl VepScoreUnit {
    /// Returns the explicit unit emitted by `score-dms` for `model`.
    #[inline]
    #[must_use]
    pub fn for_score_dms_model(model: &MappedPvvepModel) -> Self {
        if model.is_v7() || model.is_v8() {
            Self::CrossGeneUnitRmsZ
        } else {
            Self::LegacyPottsNats
        }
    }

    /// Converts a `score-dms` raw score into exact `pvault audit` calibrated log-odds bits.
    #[inline]
    #[must_use]
    pub fn to_audit_calibrated_bits(self, raw_score: f64, pvvep07_scale_bits: f64) -> f64 {
        match self {
            Self::CrossGeneUnitRmsZ => raw_score * pvvep07_scale_bits,
            Self::LegacyPottsNats => raw_score * core::f64::consts::LOG2_E,
            Self::CalibratedLogOddsBits => raw_score,
        }
    }
}

/// Fixed power-of-two scale factor converting canonical analytical indel bits (`LN_2 * bits`)
/// into legacy `PVVEP01` Potts nat units (`INV-VEP-INDEL-HYBRID-1`).
pub const VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT: f64 = 2.0;

/// Per-worker reusable inference scratch bundle covering both `PVVEP01` and `PVVEP07`.
struct VepModelScratch {
    v1: PvvepScratch,
    v5: Pvvep07Scratch,
}

impl VepModelScratch {
    fn new() -> Self {
        Self {
            v1: PvvepScratch::new(),
            v5: Pvvep07Scratch::new(),
        }
    }
}

/// Closed 3-variant per-window neural output unifying `PVVEP01`, `PVVEP07`, and `PVVEP08` scoring.
enum WindowNeuralOutput {
    V1(Box<PvvepPottsOutput>),
    V7(Box<Pvvep07FusedOutput>),
    V8(Box<Pvvep08FusedOutput>),
}

impl WindowNeuralOutput {
    #[inline]
    fn seq_len(&self) -> usize {
        match self {
            Self::V1(p) => p.seq_len,
            Self::V7(f) => f.seq_len,
            Self::V8(f) => f.seq_len,
        }
    }
}

/// Cohesive assay-level dispatch bundle for `score_{substitution,indel}_assay_vep`.
#[derive(Copy, Clone)]
pub(super) struct VepAssayDispatch<'a> {
    pub cfg: &'a DmsScoreConfig,
    pub vaults: &'a DmsVaultBundle,
    pub model: &'a MappedPvvepModel,
    pub modality: VepModalityPolicy,
    pub entry: &'a ManifestEntry,
    pub in_csv: &'a Path,
    pub out_csv: &'a Path,
}

/// Half-open `[start..end)` residue window span inside the full target protein.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct VepWindowSpan {
    start: usize,
    end: usize,
}

/// Closed 1-byte task mode differentiating substitution scoring from indel scoring.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VepTaskMode {
    Substitution = 1,
    Indel = 2,
}

impl VepTaskMode {
    #[inline]
    #[must_use]
    const fn is_indel(self) -> bool {
        matches!(self, Self::Indel)
    }

    #[inline]
    #[must_use]
    const fn hoist_v1_analytical(self, model: &MappedPvvepModel) -> bool {
        self.is_indel() && !(model.is_v7() || model.is_v8())
    }

    #[inline]
    #[must_use]
    const fn hoist_3d_indel(self, model: &MappedPvvepModel) -> bool {
        self.is_indel()
            && (!(model.is_v7() || model.is_v8()) || model.fusion_indel_phys3d_alpha() > 0.0)
    }
}

/// Borrowed execution context shared across per-window `PVVEP01` / `PVVEP07` MSA resolution and inference.
#[derive(Copy, Clone)]
struct VepRunContext<'a> {
    cfg: &'a DmsScoreConfig,
    vaults: &'a DmsVaultBundle,
    model: &'a MappedPvvepModel,
    entry: &'a ManifestEntry,
    wt: &'a [Residue],
    modality: VepModalityPolicy,
    task: VepTaskMode,
}

/// Borrowed per-window Potts + optional analytical indel evaluation context.
#[derive(Copy, Clone)]
struct VepIndelEvalCtx<'a> {
    output: &'a WindowNeuralOutput,
    wt_aa: &'a [u8],
    single_de: &'a [[f32; 20]],
    wt_str: &'a str,
    wt_residues: &'a [Residue],
    analytical_msa: Option<&'a OwnedVepAnalyticalMsa>,
    analytical_3d: Option<&'a Indel3dBundle<'a>>,
}

/// Parsed substitution assay row preserving exact input order and fallback score.
struct ParsedSubRow {
    raw_mutant: String,
    parsed: Option<(Vec<(usize, u8)>, f64)>,
}

/// Output of a single `PVVEP01` / `PVVEP07` window forward pass.
struct WindowPottsResult {
    wt_aa: Vec<u8>,
    output: WindowNeuralOutput,
    single_de: Vec<[f32; 20]>,
    used_msa: bool,
    used_3d: bool,
    neff: f32,
    analytical_msa: Option<OwnedVepAnalyticalMsa>,
    analytical_3d: Option<OwnedAnalyticalIndel3d>,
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

fn read_substitution_rows(in_csv: &Path, wt: &[Residue]) -> anyhow::Result<Vec<ParsedSubRow>> {
    let file = File::open(in_csv)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    anyhow::ensure!(
        reader.read_line(&mut line)? > 0,
        "Empty assay CSV '{}'",
        in_csv.display()
    );
    let header = parse_csv_line(&line);
    let i_mut = header
        .iter()
        .position(|c| c.trim() == "mutant")
        .ok_or_else(|| anyhow::anyhow!("Missing 'mutant' column in '{}'", in_csv.display()))?;

    let mut rows = Vec::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line);
        let Some(raw_mut) = fields.get(i_mut).map(|s| s.trim()) else {
            continue;
        };
        if raw_mut.is_empty() {
            continue;
        }
        let parsed = parse_mutant_spec(raw_mut, wt).map(|(muts, blosum)| {
            let conv: Vec<(usize, u8)> = muts
                .into_iter()
                .map(|(p, r)| {
                    let idx = r.as_usize();
                    (
                        p,
                        if idx < 20 {
                            u8::try_from(idx).unwrap_or(20)
                        } else {
                            20
                        },
                    )
                })
                .collect();
            (conv, blosum)
        });
        rows.push(ParsedSubRow {
            raw_mutant: raw_mut.to_owned(),
            parsed,
        });
    }
    Ok(rows)
}

fn resolve_window_msa(
    ctx: VepRunContext<'_>,
    span: VepWindowSpan,
    anchor_cid: Option<pvault_core::types::P3dChainId>,
    msa_scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let hoist_analytical = ctx.task.hoist_v1_analytical(ctx.model);
    match ctx.cfg.mode {
        DmsScoringMode::Standalone => ctx.cfg.msa_dir.as_deref().and_then(|d| {
            let win_override = if span.start == 0 && span.end == ctx.wt.len() {
                None
            } else {
                Some((span.start, span.end))
            };
            extract_standalone_a2m_phylo_msa_for_vep_with_analytical(
                d,
                ctx.entry,
                ctx.wt,
                win_override,
                hoist_analytical,
                msa_scratch,
            )
        }),
        DmsScoringMode::Vault => {
            let win_wt = &ctx.wt[span.start..span.end];
            let full_len = span.start == 0 && span.end == ctx.wt.len();
            extract_vault_phylo_msa_for_vep_with_analytical(
                win_wt,
                full_len
                    .then_some(ctx.entry.uniprot_id.as_deref())
                    .flatten(),
                full_len.then_some(anchor_cid).flatten(),
                ctx.vaults,
                hoist_analytical,
                msa_scratch,
            )
        }
    }
}

fn resolve_window_msa_v5(
    ctx: VepRunContext<'_>,
    span: VepWindowSpan,
    msa_scratch: &mut VepPhyloMsaScratch,
) -> Option<(EvoV5FeatureBundle, Option<OwnedVepAnalyticalMsa>)> {
    // `PVVEP07` unconditionally executes `UnifiedMdi` and never consumes bolt-on `OwnedVepAnalyticalMsa`.
    let hoist_analytical = false;
    // Pass `boltz_wt_gamma0 = 0.0` into live MSA extraction so `kernel_v2.rs` applies
    // `header.boltz_wt_gamma0` post-hoc on the `f16`-rounded `b4`/`b16` tracks (exact Stage 1
    // Python <-> Live Rust parity for both `gamma0 = 0.0` and `gamma0 > 0.0`).
    // Single-pass hoisting computes `prod_gemme_delta_e` AND optional `RowCsr` Durbin
    // analytical indel profiles over the exact same fetched `<= 2,048`-row pool with zero
    // duplicate disk reads or vault queries (`INV-V50-FUSION-3`).
    match ctx.cfg.mode {
        DmsScoringMode::Standalone => {
            let msa_dir = ctx.cfg.msa_dir.as_deref()?;
            let msa_filename = ctx.entry.msa_filename.as_deref()?;
            let win_override = if span.start == 0 && span.end == ctx.wt.len() {
                None
            } else {
                Some((span.start, span.end))
            };
            extract_standalone_evo_v5_features(
                StandaloneEvoV5MsaSpec {
                    msa_dir,
                    msa_filename,
                    msa_start_1based: ctx.entry.msa_start_1based,
                    msa_end_1based: ctx.entry.msa_end_1based,
                },
                ctx.wt,
                win_override,
                0.0_f32,
                hoist_analytical,
                msa_scratch.mi_scratch_mut(),
            )
        }
        DmsScoringMode::Vault => {
            let win_wt = &ctx.wt[span.start..span.end];
            extract_vault_evo_v5_features(
                win_wt,
                ctx.vaults,
                0.0_f32,
                hoist_analytical,
                msa_scratch.mi_scratch_mut(),
            )
        }
    }
}

/// Wire-version-dispatched window MSA payload (`PVVEP01` 3-shell vs `PVVEP07` 5-shell `EvoV5`).
enum WindowResolvedMsa {
    V1(Box<OwnedPvvepPhyloMsa>),
    V7(Box<EvoV5FeatureBundle>),
}

impl WindowResolvedMsa {
    #[inline]
    fn n_eff_full(&self) -> f32 {
        match self {
            Self::V1(m) => m.n_eff_full,
            Self::V7(b) => b.n_eff_full,
        }
    }
}

/// Per-window 3D input discriminator preserving the exact normal-length (`L <= MAX_VEP_SEQ_LEN`)
/// unwindowed path while allowing giant-protein (`L > MAX_VEP_SEQ_LEN`) windows to consume
/// $O(L_{\text{win}})$ pre-projected single-fragment 3D payloads directly.
enum WindowStruct3dSource<'a> {
    NormalBackbone(Option<&'a ResolvedVepBackbone>),
    GiantPreprojected {
        struct_3d: Option<Box<OwnedPvvepStruct3d>>,
        p3d_chain_id: Option<pvault_core::types::P3dChainId>,
    },
}

type WindowInferenceTuple = (WindowNeuralOutput, Vec<[f32; 20]>, bool, bool);

#[derive(Copy, Clone)]
struct WindowPreparedInputs<'a> {
    span: VepWindowSpan,
    struct_3d: Option<&'a OwnedPvvepStruct3d>,
    phylo_msa: Option<&'a OwnedPvvepPhyloMsa>,
    evo_v5: Option<&'a EvoV5FeatureBundle>,
    has_3d: bool,
    has_msa: bool,
    wt_aa: &'a [u8],
}

fn run_window_pvvep_v1(
    ctx: VepRunContext<'_>,
    v1_view: &pvault_core::biophysics::pvvep::PvvepWeightsView<'_>,
    prep: WindowPreparedInputs<'_>,
    scratch: &mut PvvepScratch,
) -> anyhow::Result<WindowInferenceTuple> {
    let win_len = prep.span.end - prep.span.start;
    let regime = match ctx.modality {
        VepModalityPolicy::ForceMsaOnly => PvvepModalityRegime::MsaOnly,
        VepModalityPolicy::Force3dOnly => PvvepModalityRegime::Struct3dOnly,
        VepModalityPolicy::Auto => resolve_pvvep_regime(prep.has_3d, prep.has_msa, None),
    };
    let s3d_input = prep.struct_3d.map(OwnedPvvepStruct3d::as_input);
    let msa_input = prep.phylo_msa.map(OwnedPvvepPhyloMsa::as_input);
    let input = PvvepProteinInput {
        seq_len: win_len,
        crop_start: prep.span.start,
        orig_len: ctx.wt.len(),
        struct_3d: if regime.uses_3d() { s3d_input } else { None },
        phylo_msa: if regime.uses_msa() { msa_input } else { None },
        regime_override: Some(regime),
    };
    let potts = infer_pvvep(v1_view, &input, scratch).map_err(|err| {
        anyhow::anyhow!("PVVEP01 inference failed for '{}': {err}", ctx.entry.dms_id)
    })?;
    scratch.release_oversized(win_len);
    let single_de = score_single_mutant_delta_e(&potts, prep.wt_aa);
    let used_msa = regime.uses_msa() && prep.has_msa;
    let used_3d = regime.uses_3d() && prep.has_3d;
    Ok((
        WindowNeuralOutput::V1(Box::new(potts)),
        single_de,
        used_msa,
        used_3d,
    ))
}

fn run_window_pvvep_v5(
    ctx: VepRunContext<'_>,
    v5_view: &pvault_core::biophysics::pvvep::Pvvep07WeightsView<'_>,
    prep: WindowPreparedInputs<'_>,
    scratch: &mut Pvvep07Scratch,
) -> anyhow::Result<Option<WindowInferenceTuple>> {
    let win_len = prep.span.end - prep.span.start;
    let v5_cfg = v5_view.config();
    let run_3d = match ctx.modality {
        VepModalityPolicy::ForceMsaOnly => false,
        VepModalityPolicy::Force3dOnly | VepModalityPolicy::Auto => {
            v5_cfg.has_struct3d() && prep.has_3d
        }
    };
    let run_evo = match ctx.modality {
        VepModalityPolicy::Force3dOnly => false,
        VepModalityPolicy::ForceMsaOnly | VepModalityPolicy::Auto => {
            v5_cfg.has_evo() && prep.has_msa
        }
    };
    if !run_3d && !run_evo {
        return Ok(None);
    }

    let s3d_input = run_3d
        .then(|| prep.struct_3d.map(OwnedPvvepStruct3d::as_input))
        .flatten();
    let s3d_extra = run_3d
        .then(|| prep.struct_3d.map(OwnedPvvepStruct3d::as_v5_extra))
        .flatten();
    let evo_input = run_evo
        .then(|| prep.evo_v5.map(EvoV5FeatureBundle::as_v5_input))
        .flatten();

    let input = Pvvep07ProteinInput {
        seq_len: win_len,
        crop_start: prep.span.start,
        orig_len: ctx.wt.len(),
        struct_3d: s3d_input,
        struct_3d_extra: s3d_extra,
        evo_msa: evo_input,
        regime_override: None,
    };

    let s3d_out = if run_3d {
        Some(
            run_pvvep07_struct3d_forward(v5_view, &input, scratch).map_err(|err| {
                anyhow::anyhow!(
                    "PVVEP07 Struct3dTowerV3 inference failed for '{}': {err}",
                    ctx.entry.dms_id
                )
            })?,
        )
    } else {
        None
    };
    let evo_out = if run_evo {
        Some(
            run_pvvep07_evo_forward(v5_view, &input, Some(prep.wt_aa), scratch).map_err(|err| {
                anyhow::anyhow!(
                    "PVVEP07 EvoTowerV4 inference failed for '{}': {err}",
                    ctx.entry.dms_id
                )
            })?,
        )
    } else {
        None
    };
    let fused = fuse_pvvep07_towers(s3d_out, evo_out, prep.wt_aa, &input, v5_cfg.fusion).map_err(
        |err| {
            anyhow::anyhow!(
                "PVVEP07 dual-tower fusion failed for '{}': {err}",
                ctx.entry.dms_id
            )
        },
    )?;
    scratch.release_oversized(win_len);
    let single_de = score_pvvep07_single_mutant(&fused).to_vec();
    Ok(Some((
        WindowNeuralOutput::V7(Box::new(fused)),
        single_de,
        run_evo,
        run_3d,
    )))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "unit-RMS standardized single-mutant z scores fit cleanly in f32 without range loss"
)]
fn run_window_pvvep_v8(
    ctx: VepRunContext<'_>,
    v8_view: &Pvvep08WeightsView<'_>,
    prep: WindowPreparedInputs<'_>,
    scratch: &mut Pvvep07Scratch,
) -> anyhow::Result<Option<WindowInferenceTuple>> {
    let win_len = prep.span.end - prep.span.start;
    let v8_cfg = v8_view.config();
    let run_3d = match ctx.modality {
        VepModalityPolicy::ForceMsaOnly => false,
        VepModalityPolicy::Force3dOnly | VepModalityPolicy::Auto => {
            v8_cfg.has_struct3d() && prep.has_3d
        }
    };
    let run_evo = match ctx.modality {
        VepModalityPolicy::Force3dOnly => false,
        VepModalityPolicy::ForceMsaOnly | VepModalityPolicy::Auto => {
            v8_cfg.has_evo() && prep.has_msa
        }
    };
    if !run_3d && !run_evo {
        return Ok(None);
    }

    let s3d_input = run_3d
        .then(|| prep.struct_3d.map(OwnedPvvepStruct3d::as_input))
        .flatten();
    let s3d_extra = run_3d
        .then(|| prep.struct_3d.map(OwnedPvvepStruct3d::as_v5_extra))
        .flatten();
    let evo_input = run_evo
        .then(|| prep.evo_v5.map(EvoV5FeatureBundle::as_v5_input))
        .flatten();

    let input = Pvvep07ProteinInput {
        seq_len: win_len,
        crop_start: prep.span.start,
        orig_len: ctx.wt.len(),
        struct_3d: s3d_input,
        struct_3d_extra: s3d_extra,
        evo_msa: evo_input,
        regime_override: None,
    };

    let s3d_out = if run_3d {
        Some(
            run_pvvep08_struct3d_forward(v8_view, &input, scratch).map_err(|err| {
                anyhow::anyhow!(
                    "PVVEP08 Struct3dTowerV4 inference failed for '{}': {err}",
                    ctx.entry.dms_id
                )
            })?,
        )
    } else {
        None
    };
    let evo_out = if run_evo {
        Some(
            run_pvvep08_evo_forward(v8_view, &input, scratch).map_err(|err| {
                anyhow::anyhow!(
                    "PVVEP08 EvoTowerV6 inference failed for '{}': {err}",
                    ctx.entry.dms_id
                )
            })?,
        )
    } else {
        None
    };
    let fused = fuse_pvvep08_towers(s3d_out, evo_out, prep.wt_aa, &input, v8_cfg.fusion).map_err(
        |err| {
            anyhow::anyhow!(
                "PVVEP08 dual-tower fusion failed for '{}': {err}",
                ctx.entry.dms_id
            )
        },
    )?;
    scratch.release_oversized(win_len);
    let inv_sigma = 1.0_f64 / fused.sigma_fused_nats();
    let single_de: Vec<[f32; 20]> = fused
        .fused_single_de_nats()
        .iter()
        .map(|row| core::array::from_fn(|a| (row[a] * inv_sigma) as f32))
        .collect();
    Ok(Some((
        WindowNeuralOutput::V8(Box::new(fused)),
        single_de,
        run_evo,
        run_3d,
    )))
}

fn resolve_window_struct_3d(
    ctx: VepRunContext<'_>,
    win_wt: &[Residue],
    struct_source: WindowStruct3dSource<'_>,
) -> (
    Option<OwnedPvvepStruct3d>,
    Option<pvault_core::types::P3dChainId>,
    Option<OwnedAnalyticalIndel3d>,
) {
    if ctx.modality.is_force_msa_only() || !ctx.model.has_struct3d() {
        return (None, None, None);
    }
    match struct_source {
        WindowStruct3dSource::NormalBackbone(bb_opt) => {
            let anchor_cid = bb_opt.and_then(|bb| bb.p3d_chain_id);
            let hoist_3d_indel = ctx.task.hoist_3d_indel(ctx.model);
            if hoist_3d_indel {
                let (s3d, a3d) = bb_opt
                    .and_then(|bb| build_vep_struct_3d_and_indel_from_backbone(win_wt, bb))
                    .map_or((None, None), |(s, a)| (Some(s), Some(a)));
                (s3d, anchor_cid, a3d)
            } else {
                (
                    bb_opt.and_then(|bb| build_vep_struct_3d_from_backbone(win_wt, bb)),
                    anchor_cid,
                    None,
                )
            }
        }
        WindowStruct3dSource::GiantPreprojected {
            struct_3d,
            p3d_chain_id,
        } => (struct_3d.map(|b| *b), p3d_chain_id, None),
    }
}

fn run_window_pvvep(
    ctx: VepRunContext<'_>,
    span: VepWindowSpan,
    struct_source: WindowStruct3dSource<'_>,
    msa_scratch: &mut VepPhyloMsaScratch,
    vep_scratch: &mut VepModelScratch,
) -> anyhow::Result<Option<WindowPottsResult>> {
    let win_wt = &ctx.wt[span.start..span.end];
    let win_len = win_wt.len();
    if win_len == 0 || win_len > MAX_VEP_SEQ_LEN {
        return Ok(None);
    }

    let (struct_3d, anchor_cid, analytical_3d) =
        resolve_window_struct_3d(ctx, win_wt, struct_source);
    let skip_msa = ctx.modality.is_force_3d_only() || !ctx.model.has_evo();
    let (resolved_msa, analytical_msa) = if skip_msa {
        (None, None)
    } else if ctx.model.is_v7() || ctx.model.is_v8() {
        resolve_window_msa_v5(ctx, span, msa_scratch).map_or((None, None), |(b, a)| {
            (Some(WindowResolvedMsa::V7(Box::new(b))), a)
        })
    } else {
        resolve_window_msa(ctx, span, anchor_cid, msa_scratch).map_or((None, None), |(m, a)| {
            (Some(WindowResolvedMsa::V1(Box::new(m))), a)
        })
    };

    let has_3d = struct_3d
        .as_ref()
        .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
    let has_msa = resolved_msa
        .as_ref()
        .is_some_and(|m| m.n_eff_full().is_finite() && m.n_eff_full() > 0.0_f32);

    // Zero-modality fail-safe: NEVER run a sequence-blind neural pass.
    let modality_ready = match ctx.modality {
        VepModalityPolicy::Auto => has_3d || has_msa,
        VepModalityPolicy::ForceMsaOnly => has_msa,
        VepModalityPolicy::Force3dOnly => has_3d,
    };
    if !modality_ready {
        return Ok(None);
    }

    let wt_aa = residues_to_aa_u8(win_wt);
    let (phylo_msa_ref, evo_v5_ref) = match resolved_msa.as_ref() {
        Some(WindowResolvedMsa::V1(m)) => (Some(m.as_ref()), None),
        Some(WindowResolvedMsa::V7(b)) => (None, Some(b.as_ref())),
        None => (None, None),
    };
    let prep = WindowPreparedInputs {
        span,
        struct_3d: struct_3d.as_ref(),
        phylo_msa: phylo_msa_ref,
        evo_v5: evo_v5_ref,
        has_3d,
        has_msa,
        wt_aa: &wt_aa,
    };
    let view = ctx
        .model
        .view()
        .map_err(|err| anyhow::anyhow!("PVVEP view construction failed: {err}"))?;

    let (output, single_de, used_msa, used_3d) = match view {
        PvvepAnyWeightsView::V1(v1_view) => {
            run_window_pvvep_v1(ctx, &v1_view, prep, &mut vep_scratch.v1)?
        }
        PvvepAnyWeightsView::V7(v5_view) => {
            let Some(tuple) = run_window_pvvep_v5(ctx, &v5_view, prep, &mut vep_scratch.v5)? else {
                return Ok(None);
            };
            tuple
        }
        PvvepAnyWeightsView::V8(v8_view) => {
            let Some(tuple) = run_window_pvvep_v8(ctx, &v8_view, prep, &mut vep_scratch.v5)? else {
                return Ok(None);
            };
            tuple
        }
    };

    let neff = if used_msa {
        resolved_msa
            .as_ref()
            .map_or(0.0, WindowResolvedMsa::n_eff_full)
    } else {
        0.0
    };
    Ok(Some(WindowPottsResult {
        wt_aa,
        output,
        single_de,
        used_msa,
        used_3d,
        neff,
        analytical_msa: if used_msa { analytical_msa } else { None },
        analytical_3d: if used_3d { analytical_3d } else { None },
    }))
}

fn score_mutations_in_window(win: &WindowPottsResult, local_muts: &[(usize, u8)]) -> Option<f64> {
    if local_muts.is_empty() {
        return Some(0.0);
    }
    for &(p, aa) in local_muts {
        if p >= win.wt_aa.len() || aa >= 20 || win.wt_aa[p] >= 20 {
            return None;
        }
    }
    let raw_val = if local_muts.len() == 1 {
        let (p, aa) = local_muts[0];
        f64::from(win.single_de[p][usize::from(aa)])
    } else {
        match &win.output {
            WindowNeuralOutput::V1(potts) => {
                score_multi_mutant_delta_e(potts, &win.wt_aa, &win.single_de, local_muts)
            }
            WindowNeuralOutput::V7(fused) => {
                score_pvvep07_multi_mutant(fused, &win.wt_aa, local_muts)
            }
            WindowNeuralOutput::V8(fused) => {
                fused.score_multi_mutant_nats(&win.wt_aa, local_muts) / fused.sigma_fused_nats()
            }
        }
    };
    // Return cross-gene unit-RMS standardized scores in `score-dms` (`INV-V72-CROSS-GENE-UNIT-RMS-1`),
    // preserving exact within-protein ranking while preventing high-sigma genes from swamping
    // shallow/IDR genes in multi-gene pooled ROC curves (single-construct `pvault audit` scales to nats/bits).
    raw_val.is_finite().then_some(raw_val)
}

/// Greedily covers mutated 0-based positions and in-span multi-mutants of a giant protein
/// (`wt_len > MAX_VEP_SEQ_LEN`) with minimal `<= MAX_VEP_SEQ_LEN` residue windows
/// (`INV-VEP-RUST-GIANT-WINDOW-1`).
fn build_giant_sub_windows(wt_len: usize, rows: &[ParsedSubRow]) -> Vec<(usize, usize)> {
    let max_win = MAX_VEP_SEQ_LEN;
    let half = max_win / 2;
    let mut windows: Vec<(usize, usize)> = Vec::new();

    // 1. Ensure every in-span multi-mutant (`max_p - min_p < MAX_VEP_SEQ_LEN`) fits jointly in one
    //    window so exact intra-window Potts epistasis is preserved.
    for row in rows {
        let Some((muts, _)) = row.parsed.as_ref() else {
            continue;
        };
        if muts.len() < 2 {
            continue;
        }
        let mut min_p = usize::MAX;
        let mut max_p = 0usize;
        for &(p, _) in muts {
            if p >= wt_len {
                min_p = usize::MAX;
                break;
            }
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        if min_p == usize::MAX {
            continue;
        }
        let span_end = max_p + 1;
        let span_len = span_end - min_p;
        if span_len > max_win {
            continue;
        }
        if windows
            .iter()
            .any(|&(ws, we)| ws <= min_p && span_end <= we)
        {
            continue;
        }
        let center = usize::midpoint(min_p, span_end);
        let mut ws = center.saturating_sub(half);
        let mut we = (ws + max_win).min(wt_len);
        if we - ws < max_win && wt_len >= max_win {
            ws = we - max_win;
        }
        if ws > min_p {
            ws = min_p;
            we = (ws + max_win).min(wt_len);
        }
        if we < span_end {
            we = span_end;
            ws = we.saturating_sub(max_win);
        }
        windows.push((ws, we));
    }

    // 2. Cover all remaining unique mutated positions with padded windows.
    let mut positions: Vec<usize> = rows
        .iter()
        .filter_map(|r| r.parsed.as_ref())
        .flat_map(|(muts, _)| muts.iter().map(|&(p, _)| p))
        .filter(|&p| p < wt_len)
        .collect();
    positions.sort_unstable();
    positions.dedup();

    let pad = 64usize;
    for pos in positions {
        let need_s = pos.saturating_sub(pad);
        let need_e = (pos + 1 + pad).min(wt_len);
        if windows.iter().any(|&(ws, we)| ws <= need_s && need_e <= we) {
            continue;
        }
        let mut ws = pos.saturating_sub(half);
        let mut we = (ws + max_win).min(wt_len);
        if we - ws < max_win && wt_len >= max_win {
            ws = we - max_win;
        }
        we = we.max(need_e).min(wt_len);
        if we - ws > max_win {
            ws = we - max_win;
        }
        windows.push((ws, we));
    }
    windows
}

/// Pre-assigns each parsed substitution row's mutations to window index(es) using only `(ws, we)`
/// coordinates so giant proteins stream one `WindowPottsResult` (`<= 105 MiB`) at a time instead
/// of retaining `O(W × 105 MiB)` concurrently.
type WindowSubAssignments = Vec<Vec<(usize, Vec<(usize, u8)>)>>;

fn assign_rows_to_sub_windows(
    windows: &[(usize, usize)],
    rows: &[ParsedSubRow],
) -> (WindowSubAssignments, Vec<bool>) {
    let mut per_win: WindowSubAssignments = vec![Vec::new(); windows.len()];
    let mut row_failed = vec![false; rows.len()];

    for (row_idx, row) in rows.iter().enumerate() {
        let Some((muts, _)) = row.parsed.as_ref() else {
            row_failed[row_idx] = true;
            continue;
        };
        if muts.is_empty() {
            continue;
        }
        // Fast path: if any single window contains all mutations, score exact joint Potts ΔE.
        if let Some(w_idx) = windows
            .iter()
            .position(|&(ws, we)| muts.iter().all(|&(p, _)| p >= ws && p < we))
        {
            let ws = windows[w_idx].0;
            let local: Vec<(usize, u8)> = muts.iter().map(|&(p, a)| (p - ws, a)).collect();
            per_win[w_idx].push((row_idx, local));
            continue;
        }

        // Cross-window multi-mutant: partition deterministically to the first containing window
        // per mutation (preserving exact intra-window Potts epistasis on each subset).
        let mut buckets: Vec<(usize, Vec<(usize, u8)>)> = Vec::new();
        let mut all_assigned = true;
        for &(p, a) in muts {
            let Some(w_idx) = windows.iter().position(|&(ws, we)| p >= ws && p < we) else {
                all_assigned = false;
                break;
            };
            let local_p = p - windows[w_idx].0;
            if let Some((_, list)) = buckets.iter_mut().find(|(wi, _)| *wi == w_idx) {
                list.push((local_p, a));
            } else {
                buckets.push((w_idx, vec![(local_p, a)]));
            }
        }
        if !all_assigned {
            row_failed[row_idx] = true;
            continue;
        }
        for (w_idx, local) in buckets {
            per_win[w_idx].push((row_idx, local));
        }
    }

    (per_win, row_failed)
}

fn write_substitution_scores_csv(
    out_csv: &Path,
    score_column: &str,
    rows: &[ParsedSubRow],
    scores: &[f64],
    row_failed: &[bool],
) -> anyhow::Result<usize> {
    let mut out = BufWriter::with_capacity(64 * 1024, File::create(out_csv)?);
    writeln!(out, "mutant,{score_column}")?;
    let mut fallback_variants = 0usize;
    for (idx, row) in rows.iter().enumerate() {
        let score = if !row_failed[idx] && scores[idx].is_finite() {
            scores[idx]
        } else {
            fallback_variants += 1;
            row.parsed.as_ref().map_or(0.0, |(_, blosum)| *blosum)
        };
        write_score_csv_row(&mut out, &row.raw_mutant, score)?;
    }
    out.flush()?;
    Ok(fallback_variants)
}

fn resolve_sub_window_struct_source<'a>(
    is_giant: bool,
    normal_bb_opt: Option<&'a ResolvedVepBackbone>,
    giant_3d_opt: Option<&super::vep_features::ResolvedGiantVep3d>,
    span: VepWindowSpan,
    wt: &[Residue],
) -> WindowStruct3dSource<'a> {
    if is_giant {
        let (struct_3d, p3d_chain_id) = giant_3d_opt
            .and_then(|g| {
                g.project_window_struct_3d(span.start, span.end, &wt[span.start..span.end])
            })
            .map_or((None, None), |(s, cid)| (Some(Box::new(s)), cid));
        WindowStruct3dSource::GiantPreprojected {
            struct_3d,
            p3d_chain_id,
        }
    } else {
        WindowStruct3dSource::NormalBackbone(normal_bb_opt)
    }
}

/// Scores a substitution DMS or Clinical assay (`dms-subs` / `clinical-subs`) using `PVVEP01`,
/// streaming at most one `WindowPottsResult` at a time to bound peak per-worker RSS even on
/// multi-window giant proteins (`L > 2048`).
pub(super) fn score_substitution_assay_vep(
    assay: VepAssayDispatch<'_>,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&assay.entry.target_seq);
    let rows = read_substitution_rows(assay.in_csv, &wt)?;
    let mut msa_scratch = VepPhyloMsaScratch::new();
    let mut vep_scratch = VepModelScratch::new();
    let skip_3d = assay.modality.is_force_msa_only() || !assay.model.has_struct3d();
    let run_ctx = VepRunContext {
        cfg: assay.cfg,
        vaults: assay.vaults,
        model: assay.model,
        entry: assay.entry,
        wt: &wt,
        modality: assay.modality,
        task: VepTaskMode::Substitution,
    };

    let is_giant = wt.len() > MAX_VEP_SEQ_LEN;
    let windows = if is_giant {
        build_giant_sub_windows(wt.len(), &rows)
    } else if wt.is_empty() {
        Vec::new()
    } else {
        vec![(0, wt.len())]
    };
    let (per_win_work, mut row_failed) = assign_rows_to_sub_windows(&windows, &rows);
    let mut scores = vec![0.0_f64; rows.len()];

    let normal_bb_opt = if windows.is_empty() || is_giant {
        None
    } else {
        resolve_vep_assay_backbone(
            assay.cfg,
            assay.vaults,
            assay.entry,
            &wt,
            MAX_VEP_SEQ_LEN,
            skip_3d,
        )
    };
    let giant_3d_opt = if windows.is_empty() || !is_giant {
        None
    } else {
        resolve_giant_vep_assay_3d(assay.cfg, assay.vaults, assay.entry, &wt, skip_3d)
    };

    let mut used_msa = false;
    let mut used_3d = false;
    let mut max_neff = 0.0_f32;

    for (w_idx, &(ws, we)) in windows.iter().enumerate() {
        let work = &per_win_work[w_idx];
        if work.is_empty() {
            continue;
        }
        let span = VepWindowSpan { start: ws, end: we };
        let struct_source = resolve_sub_window_struct_source(
            is_giant,
            normal_bb_opt.as_ref(),
            giant_3d_opt.as_ref(),
            span,
            &wt,
        );
        let res_opt = run_window_pvvep(
            run_ctx,
            span,
            struct_source,
            &mut msa_scratch,
            &mut vep_scratch,
        )?;
        if let Some(res) = res_opt {
            used_msa |= res.used_msa;
            used_3d |= res.used_3d;
            max_neff = max_neff.max(res.neff);
            for (row_idx, local_muts) in work {
                if row_failed[*row_idx] {
                    continue;
                }
                if let Some(delta) = score_mutations_in_window(&res, local_muts) {
                    scores[*row_idx] += delta;
                } else {
                    row_failed[*row_idx] = true;
                }
            }
            // `res` (and its `j_ij` slab) drops here before the next giant window starts.
        } else {
            for (row_idx, _) in work {
                row_failed[*row_idx] = true;
            }
        }
    }

    let fallback_variants = write_substitution_scores_csv(
        assay.out_csv,
        &assay.cfg.score_column,
        &rows,
        &scores,
        &row_failed,
    )?;

    Ok(AssayScoringDiag {
        dms_id: assay.entry.dms_id.clone(),
        variants_written: rows.len(),
        used_msa,
        used_3d_contacts: used_3d,
        used_3d_vep_or_indel: used_3d,
        fallback_variants,
        effective_neff: max_neff,
    })
}

fn score_single_indel_in_potts(
    eval: &VepIndelEvalCtx<'_>,
    mut_seq: &str,
    ins_buf: &mut Vec<Residue>,
) -> Option<f64> {
    if eval.wt_str.len() != eval.output.seq_len()
        || eval.wt_residues.len() != eval.output.seq_len()
        || mut_seq.is_empty()
    {
        return None;
    }
    let wb = eval.wt_str.as_bytes();
    let mb = mut_seq.as_bytes();
    let (del_start, del_end) = find_indel_edit_span(eval.wt_str, mut_seq);
    let del_len = del_end - del_start;
    let suffix = wb.len() - del_end;
    let ins_end = mb.len().saturating_sub(suffix).max(del_start);
    let ins_len = ins_end - del_start;

    // Identity invariant: `mut_seq == wt_seq => 0.0`.
    if del_len == 0 && ins_len == 0 {
        return Some(0.0);
    }

    // `PVVEP07` & `PVVEP08` unconditionally use `UnifiedMdi` (`INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`).
    if let WindowNeuralOutput::V7(fused) = eval.output {
        let phys3d = eval.analytical_3d.map(|bundle| (eval.wt_residues, bundle));
        let score = score_pvvep07_indel_edit_span_unified_mdi_with_3d(
            fused,
            eval.wt_aa,
            (del_start, del_end),
            &mb[del_start..ins_end],
            phys3d,
        );
        return score.is_finite().then_some(score);
    }
    if let WindowNeuralOutput::V8(fused) = eval.output {
        let phys3d = eval.analytical_3d.map(|bundle| (eval.wt_residues, bundle));
        let score_nats = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            fused,
            eval.wt_aa,
            (del_start, del_end),
            &mb[del_start..ins_end],
            phys3d,
        );
        let score = score_nats / fused.sigma_fused_nats();
        return score.is_finite().then_some(score);
    }

    // Legacy `PVVEP01` retains its single default hybrid path.
    let WindowNeuralOutput::V1(potts) = eval.output else {
        return None;
    };
    let score_potts_nats = score_indel_edit(potts, eval.wt_aa, eval.single_de, wb, mb);
    if !score_potts_nats.is_finite() {
        return None;
    }
    if del_len == ins_len {
        return Some(score_potts_nats);
    }

    ins_buf.clear();
    for &b in &mb[del_start..ins_end] {
        ins_buf.push(Residue::from_ascii(b.to_ascii_uppercase()).unwrap_or(Residue::X));
    }
    let (msa_profiles, r_msa) = match eval.analytical_msa {
        Some(a) => (
            Some((a.profiles.as_slice(), a.cov_start, a.cov_end)),
            a.r_msa,
        ),
        None => (None, 0.0),
    };
    let analytical_bits = score_analytical_indel_edit_bits(
        eval.wt_residues,
        (del_start, del_end),
        ins_buf,
        msa_profiles,
        r_msa,
        eval.analytical_3d,
    );
    let score_hybrid = score_potts_nats
        + VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT * (core::f64::consts::LN_2 * analytical_bits);
    score_hybrid.is_finite().then_some(score_hybrid)
}

fn score_giant_indel_windows_vep(
    ctx: VepRunContext<'_>,
    mut_seqs: &[String],
    msa_scratch: &mut VepPhyloMsaScratch,
    vep_scratch: &mut VepModelScratch,
    scores: &mut [f64],
) -> anyhow::Result<(bool, bool, f32)> {
    let mut used_msa = false;
    let mut used_3d = false;
    let mut max_neff = 0.0_f32;
    let hoist_3d_indel = ctx.task.hoist_3d_indel(ctx.model);
    let skip_3d = ctx.modality.is_force_msa_only() || !ctx.model.has_struct3d();
    let giant_3d_opt = resolve_giant_vep_assay_3d_with_indel(
        ctx.cfg,
        ctx.vaults,
        ctx.entry,
        ctx.wt,
        skip_3d,
        hoist_3d_indel,
    );
    let mut ins_buf: Vec<Residue> = Vec::with_capacity(32);

    for ((ws, we), member_indices) in
        build_giant_indel_windows(&ctx.entry.target_seq, mut_seqs, MAX_VEP_SEQ_LEN)
    {
        let (struct_3d, p3d_chain_id, giant_indel_opt) = giant_3d_opt
            .as_ref()
            .and_then(|g| g.project_window_struct_3d_and_indel(ws, we, &ctx.wt[ws..we]))
            .map_or((None, None, None), |p| {
                (Some(Box::new(p.struct_3d)), p.p3d_chain_id, p.indel_3d)
            });
        let Some(res) = run_window_pvvep(
            ctx,
            VepWindowSpan { start: ws, end: we },
            WindowStruct3dSource::GiantPreprojected {
                struct_3d,
                p3d_chain_id,
            },
            msa_scratch,
            vep_scratch,
        )?
        else {
            continue;
        };
        used_msa |= res.used_msa;
        used_3d |= res.used_3d;
        max_neff = max_neff.max(res.neff);
        let win_wt_str = &ctx.entry.target_seq[ws..we];
        let win_wt_res = &ctx.wt[ws..we];
        let giant_bundle = if res.used_3d {
            giant_indel_opt.as_ref().map(|(sites, w2a)| Indel3dBundle {
                sites,
                wt_to_atom: w2a,
            })
        } else {
            None
        };
        let eval_ctx = VepIndelEvalCtx {
            output: &res.output,
            wt_aa: &res.wt_aa,
            single_de: &res.single_de,
            wt_str: win_wt_str,
            wt_residues: win_wt_res,
            analytical_msa: res.analytical_msa.as_ref(),
            analytical_3d: giant_bundle.as_ref(),
        };
        for &orig_i in &member_indices {
            let (es, ee) = find_indel_edit_span(&ctx.entry.target_seq, &mut_seqs[orig_i]);
            if ws > es || ee > we {
                continue;
            }
            if let Some(sub) =
                slice_variant_to_window(&ctx.entry.target_seq, &mut_seqs[orig_i], ws, we)
                && let Some(sv) = score_single_indel_in_potts(&eval_ctx, sub, &mut ins_buf)
            {
                scores[orig_i] = sv;
            }
        }
    }
    Ok((used_msa, used_3d, max_neff))
}

/// Scores an indel DMS or Clinical assay (`dms-indels` / `clinical-indels`) using `PVVEP07` `UnifiedMdi`
/// (or legacy `PVVEP01` default hybrid path).
fn score_indel_variants_batch(
    eval_ctx: &VepIndelEvalCtx<'_>,
    mut_seqs: &[String],
    scores: &mut [f64],
) {
    const PAR_INDEL_MIN_VARIANTS: usize = 1024;
    if mut_seqs.len() >= PAR_INDEL_MIN_VARIANTS {
        scores
            .par_iter_mut()
            .zip(mut_seqs.par_iter())
            .for_each_init(
                || Vec::with_capacity(32),
                |ins_buf, (slot, seq)| {
                    if let Some(sv) = score_single_indel_in_potts(eval_ctx, seq, ins_buf) {
                        *slot = sv;
                    }
                },
            );
    } else {
        let mut ins_buf: Vec<Residue> = Vec::with_capacity(32);
        for (idx, seq) in mut_seqs.iter().enumerate() {
            if let Some(sv) = score_single_indel_in_potts(eval_ctx, seq, &mut ins_buf) {
                scores[idx] = sv;
            }
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64"
)]
pub(super) fn score_indel_assay_vep(
    assay: VepAssayDispatch<'_>,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&assay.entry.target_seq);
    let mut_seqs = read_indel_variant_sequences(
        assay.in_csv,
        assay.entry.mutated_seq_col_override.as_deref(),
    )?;
    let mut scores = vec![f64::NAN; mut_seqs.len()];
    let mut msa_scratch = VepPhyloMsaScratch::new();
    let mut vep_scratch = VepModelScratch::new();
    let skip_3d = assay.modality.is_force_msa_only() || !assay.model.has_struct3d();
    let run_ctx = VepRunContext {
        cfg: assay.cfg,
        vaults: assay.vaults,
        model: assay.model,
        entry: assay.entry,
        wt: &wt,
        modality: assay.modality,
        task: VepTaskMode::Indel,
    };

    let (used_msa, used_3d, max_neff) = if wt.len() <= MAX_VEP_SEQ_LEN {
        let backbone_opt = resolve_vep_assay_backbone(
            assay.cfg,
            assay.vaults,
            assay.entry,
            &wt,
            MAX_VEP_SEQ_LEN,
            skip_3d,
        );
        if let Some(res) = run_window_pvvep(
            run_ctx,
            VepWindowSpan {
                start: 0,
                end: wt.len(),
            },
            WindowStruct3dSource::NormalBackbone(backbone_opt.as_ref()),
            &mut msa_scratch,
            &mut vep_scratch,
        )? {
            let bundle_opt = res
                .analytical_3d
                .as_ref()
                .map(OwnedAnalyticalIndel3d::as_bundle);
            let eval_ctx = VepIndelEvalCtx {
                output: &res.output,
                wt_aa: &res.wt_aa,
                single_de: &res.single_de,
                wt_str: &assay.entry.target_seq,
                wt_residues: &wt,
                analytical_msa: res.analytical_msa.as_ref(),
                analytical_3d: bundle_opt.as_ref(),
            };
            score_indel_variants_batch(&eval_ctx, &mut_seqs, &mut scores);
            (res.used_msa, res.used_3d, res.neff)
        } else {
            (false, false, 0.0_f32)
        }
    } else {
        score_giant_indel_windows_vep(
            run_ctx,
            &mut_seqs,
            &mut msa_scratch,
            &mut vep_scratch,
            &mut scores,
        )?
    };

    let mut fallbacks = 0usize;
    for (idx, sv) in scores.iter_mut().enumerate() {
        if !sv.is_finite() {
            *sv = -(mut_seqs[idx].len().abs_diff(wt.len()) as f64);
            fallbacks += 1;
        }
    }

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(assay.out_csv)?);
    writeln!(out, "mutated_sequence,{}", assay.cfg.score_column)?;
    for (seq, &sv) in mut_seqs.iter().zip(scores.iter()) {
        write_score_csv_row(&mut out, seq, sv)?;
    }
    out.flush()?;

    Ok(AssayScoringDiag {
        dms_id: assay.entry.dms_id.clone(),
        variants_written: mut_seqs.len(),
        used_msa,
        used_3d_contacts: used_3d,
        used_3d_vep_or_indel: used_3d,
        fallback_variants: fallbacks,
        effective_neff: max_neff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giant_sub_windowing_covers_in_span_jointly_and_partitions_cross_window() {
        let wt_len = 4_500usize;
        let rows = vec![
            // Row 0: single mutant near start
            ParsedSubRow {
                raw_mutant: "A10V".to_owned(),
                parsed: Some((vec![(9, 17)], -1.0)),
            },
            // Row 1: in-span multi-mutant (span 1900 < 2048) MUST be jointly assigned to 1 window
            ParsedSubRow {
                raw_mutant: "A1100V:A2950G".to_owned(),
                parsed: Some((vec![(1099, 17), (2949, 5)], -2.0)),
            },
            // Row 2: cross-window multi-mutant (span 4400 > 2048) partitioned cleanly across windows
            ParsedSubRow {
                raw_mutant: "A10V:A4410G".to_owned(),
                parsed: Some((vec![(9, 17), (4409, 5)], -2.0)),
            },
            // Row 3: unparseable row marked failed upfront
            ParsedSubRow {
                raw_mutant: "INVALID".to_owned(),
                parsed: None,
            },
        ];
        let windows = build_giant_sub_windows(wt_len, &rows);
        assert!(
            windows
                .iter()
                .all(|&(ws, we)| we > ws && we - ws <= MAX_VEP_SEQ_LEN && we <= wt_len),
            "every giant window must respect 1 <= len <= MAX_VEP_SEQ_LEN"
        );
        let (per_win, failed) = assign_rows_to_sub_windows(&windows, &rows);
        assert!(!failed[0] && !failed[1] && !failed[2] && failed[3]);

        // Row 1 (in-span multi-mutant) appears in exactly one window with both local mutations.
        let r1_hits: Vec<usize> = per_win
            .iter()
            .flat_map(|w| w.iter())
            .filter(|(idx, _)| *idx == 1)
            .map(|(_, m)| m.len())
            .collect();
        assert_eq!(r1_hits, vec![2]);

        // Row 2 (cross-window multi-mutant) is partitioned into two single-mutation window slices.
        let r2_hits: Vec<usize> = per_win
            .iter()
            .flat_map(|w| w.iter())
            .filter(|(idx, _)| *idx == 2)
            .map(|(_, m)| m.len())
            .collect();
        assert_eq!(r2_hits, vec![1, 1]);
    }

    #[test]
    fn giant_indel_windowing_strictly_contains_2000aa_edits_and_skips_oversized() {
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        let wt_len = 3_000usize;
        let wt: String = (0..wt_len)
            .map(|i| alphabet[(i * 7 + (i / 17) * 3 + (i / 251)) % 20] as char)
            .collect();
        // Edit 0: 2000-aa deletion inside [400..2400) -> 1920 < edit_len <= 2048 -> strictly contained
        let del_2000 = format!("{}{}", &wt[..400], &wt[2_400..]);
        // Edit 1: 2100-aa deletion inside [400..2500) -> > 2048 -> skipped for fallback
        let del_2100 = format!("{}{}", &wt[..400], &wt[2_500..]);
        let mut_seqs = vec![del_2000, del_2100];
        let windows = build_giant_indel_windows(&wt, &mut_seqs, MAX_VEP_SEQ_LEN);
        assert_eq!(windows.len(), 1);
        let ((ws, we), members) = &windows[0];
        assert_eq!(members.as_slice(), &[0]);
        let (es, ee) = find_indel_edit_span(&wt, &mut_seqs[0]);
        assert_eq!(ee - es, 2_000);
        assert!(*ws <= es && ee <= *we && *we - *ws <= MAX_VEP_SEQ_LEN);
    }

    fn make_synthetic_potts(seq_len: usize) -> PvvepPottsOutput {
        use pvault_core::biophysics::pvvep::DualGraphTensors;
        let k = 2usize;
        let mut h_i = vec![[0.0_f32; 20]; seq_len];
        for (i, row) in h_i.iter_mut().enumerate() {
            row[i % 20] = 1.5;
        }
        PvvepPottsOutput {
            seq_len,
            k_neighbors: k,
            regime: PvvepModalityRegime::Dual3dMsa,
            h_i,
            j_ij: vec![0.0_f32; seq_len * k * 400],
            indel_logits: vec![[-0.5_f32, -1.0_f32]; seq_len],
            graph: DualGraphTensors {
                seq_len,
                k_neighbors: k,
                nbr_idx: vec![0u32; seq_len * k],
                edge_mask: vec![false; seq_len * k],
                has_3d_edge: vec![false; seq_len * k],
                rev_edge_slot: vec![-1i16; seq_len * k],
                apc_mi_val: vec![0.0_f32; seq_len * k],
            },
        }
    }

    fn make_test_partial_msa_and_sites(
        seq_len: usize,
    ) -> (
        OwnedVepAnalyticalMsa,
        Vec<pvault_core::epistasis::Indel3dAtomSite>,
        Vec<Option<usize>>,
    ) {
        use pvault_core::epistasis::{
            ColumnIndelProfile, Indel3dAtomSite, IndelSsClass, OptionalUnitQ8,
            SiteFusionReliability, SiteMembraneContext, SiteStructuralConfidence,
        };
        let prof = ColumnIndelProfile {
            match_occupancy: 0.95,
            del_open_bits: -4.0,
            del_extend_bits: -0.6,
            del_close_bits: -1.2,
            junction_co_occ: 0.95,
            match_info_bits: 1.8,
            ins_open_bits: -5.0,
            ins_extend_bits: -1.0,
            ins_close_bits: -1.0,
        };
        let partial_msa = OwnedVepAnalyticalMsa {
            profiles: vec![prof; 6],
            cov_start: 6,
            cov_end: 12,
            r_msa: 0.65,
        };
        let sites: Vec<Indel3dAtomSite> = (0..seq_len)
            .map(|i| Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability {
                    hse_up: 18,
                    confidence: SiteStructuralConfidence::ExperimentalOrdered,
                    membrane: SiteMembraneContext::SOLUBLE,
                    circular_variance: OptionalUnitQ8::NONE,
                    patch_conservation: OptionalUnitQ8::NONE,
                },
                ss_class: IndelSsClass::HelixInterior,
                struct3d_info_unit: OptionalUnitQ8::NONE,
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..seq_len).map(Some).collect();
        (partial_msa, sites, wt_to_atom)
    }

    #[test]
    fn hybrid_indel_identity_sub_bypass_and_partial_span() {
        let wt_str = "ACDEFGHIKLMNPQRS";
        let wt = seq_str_to_residues(wt_str);
        let potts = make_synthetic_potts(wt.len());
        let wt_aa = residues_to_aa_u8(&wt);
        let single_de = score_single_mutant_delta_e(&potts, &wt_aa);
        let (partial_msa, sites, wt_to_atom) = make_test_partial_msa_and_sites(wt.len());
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };
        let mut ins_buf = Vec::new();
        let output = WindowNeuralOutput::V1(Box::new(potts));
        let eval = |seq: &str, msa, b3d, buf: &mut Vec<Residue>| {
            let ctx = VepIndelEvalCtx {
                output: &output,
                wt_aa: &wt_aa,
                single_de: &single_de,
                wt_str,
                wt_residues: &wt,
                analytical_msa: msa,
                analytical_3d: b3d,
            };
            score_single_indel_in_potts(&ctx, seq, buf).expect("finite score")
        };

        assert_eq!(
            eval(wt_str, Some(&partial_msa), Some(&bundle), &mut ins_buf),
            0.0
        );
        let sub_seq = format!("{}VV{}", &wt_str[..8], &wt_str[10..]);
        let s_sub_no_an = eval(&sub_seq, None, None, &mut ins_buf);
        let s_sub_hyb = eval(&sub_seq, Some(&partial_msa), Some(&bundle), &mut ins_buf);
        assert_eq!(s_sub_no_an.to_bits(), s_sub_hyb.to_bits());

        let del_flank = format!("{}{}", &wt_str[..2], &wt_str[3..]);
        let s_flank_partial = eval(&del_flank, Some(&partial_msa), Some(&bundle), &mut ins_buf);
        let s_flank_3d_only = eval(&del_flank, None, Some(&bundle), &mut ins_buf);
        let s_flank_no_an = eval(&del_flank, None, None, &mut ins_buf);
        assert_eq!(s_flank_partial.to_bits(), s_flank_3d_only.to_bits());
        assert!(s_flank_partial < s_flank_no_an);
    }

    #[test]
    fn hybrid_indel_giant_window_projection_preserves_full_chain_dssp() {
        use super::super::backbone::ResolvedBackbone;
        use super::super::vep_features::{
            ResolvedGiantVep3d, build_resolved_vep_fragment_with_indel_3d,
        };
        use pvault_3d::nerf::synthesize_ideal_backbone;
        use pvault_core::epistasis::IndelSsClass;

        let giant_len = MAX_VEP_SEQ_LEN + 152;
        let giant_wt_str: String = (0..giant_len).map(|_| 'A').collect();
        let giant_wt = seq_str_to_residues(&giant_wt_str);
        let angles = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            giant_len
        ];
        let atoms0 = synthesize_ideal_backbone(&giant_wt, &angles);
        let resolved_giant_bb = ResolvedVepBackbone {
            backbone: ResolvedBackbone {
                residues: giant_wt.clone(),
                atoms0,
                gap_runs: Vec::new(),
                is_experimental: true,
                quality_q: vec![20u8; giant_len],
                oligomer_interface_mask: None,
                oligomer_partner_context: None,
            },
            p3d_chain_id: None,
            states_3di: None,
            resolution_hundredths: 200,
            cofactor_pocket: None,
        };
        let frag = build_resolved_vep_fragment_with_indel_3d(&giant_wt, &resolved_giant_bb, true)
            .expect("giant fragment with indel_3d");
        let full_sites = frag
            .indel_3d_sites
            .as_ref()
            .expect("precomputed full-fragment indel_3d_sites");
        assert_eq!(full_sites[152].ss_class, IndelSsClass::HelixInterior);

        let giant_3d = ResolvedGiantVep3d {
            fragments: vec![frag],
        };
        let ws = 152usize;
        let we = giant_len;
        let proj = giant_3d
            .project_window_struct_3d_and_indel(ws, we, &giant_wt[ws..we])
            .expect("giant window projection");
        let (proj_sites, proj_w2a) = proj.indel_3d.expect("projected giant indel bundle");
        assert_eq!(proj_w2a.len(), we - ws);
        assert_eq!(proj_w2a[0], Some(ws));
        assert_eq!(
            proj_sites[proj_w2a[0].expect("mapped")].ss_class,
            IndelSsClass::HelixInterior
        );

        let win_wt_str = &giant_wt_str[ws..we];
        let win_wt = &giant_wt[ws..we];
        let win_potts = make_synthetic_potts(win_wt.len());
        let win_wt_aa = residues_to_aa_u8(win_wt);
        let win_single_de = score_single_mutant_delta_e(&win_potts, &win_wt_aa);
        let win_bundle = Indel3dBundle {
            sites: proj_sites,
            wt_to_atom: &proj_w2a,
        };
        let mut ins_buf = Vec::new();
        let del_win = format!("{}{}", &win_wt_str[..500], &win_wt_str[503..]);
        let win_output = WindowNeuralOutput::V1(Box::new(win_potts));
        let eval_win = |b3d, buf: &mut Vec<Residue>| {
            score_single_indel_in_potts(
                &VepIndelEvalCtx {
                    output: &win_output,
                    wt_aa: &win_wt_aa,
                    single_de: &win_single_de,
                    wt_str: win_wt_str,
                    wt_residues: win_wt,
                    analytical_msa: None,
                    analytical_3d: b3d,
                },
                &del_win,
                buf,
            )
            .expect("giant score")
        };
        let g_no_3d = eval_win(None, &mut ins_buf);
        let g_hyb = eval_win(Some(&win_bundle), &mut ins_buf);
        assert!(
            g_hyb < g_no_3d - 1.0,
            "giant windowed hybrid deletion in helix interior must add negative 3D penalty: g_hyb={g_hyb}, g_no_3d={g_no_3d}"
        );
    }

    fn build_synthetic_evo_v5_test_bundle(l: usize) -> EvoV5FeatureBundle {
        use pvault_core::biophysics::pvvep::{f32_to_f16_bits, quantize_simplex_20_u8};

        let mut shell0 = Vec::with_capacity(l * 20);
        let mut shell2 = Vec::with_capacity(l * 20);
        let mut scalars = Vec::with_capacity(l * 4);
        let mut clade_jump = vec![80u8; l * 20];
        let mut clade_depth = vec![120u8; l * 20];
        let mut b4_f16 = Vec::with_capacity(l * 20);
        let mut b16_f16 = Vec::with_capacity(l * 20);
        let mut eind_f16 = Vec::with_capacity(l * 20);
        let mut tkf91_f16 = Vec::with_capacity(l * 4);
        for i in 0..l {
            let mut p0 = [0.01_f64; 20];
            p0[i % 20] = 0.81;
            shell0.extend_from_slice(&quantize_simplex_20_u8(&p0));
            let mut p2 = [0.02_f64; 20];
            p2[(i + 3) % 20] = 0.62;
            shell2.extend_from_slice(&quantize_simplex_20_u8(&p2));
            scalars.extend_from_slice(&[0.75, 0.15, 0.05, 0.01]);
            tkf91_f16.extend_from_slice(&[
                f32_to_f16_bits(-0.5),
                f32_to_f16_bits(-0.8),
                f32_to_f16_bits(0.1),
                f32_to_f16_bits(0.05),
            ]);
            for a in 0..20 {
                let centered = (a as f32) - 9.5_f32;
                b4_f16.push(f32_to_f16_bits(0.4_f32 * centered));
                b16_f16.push(f32_to_f16_bits(0.25_f32 * centered));
                eind_f16.push(f32_to_f16_bits(-0.3_f32 * centered));
                clade_jump[i * 20 + a] = u8::try_from((i * 3 + a * 7) % 200 + 20).unwrap_or(50);
                clade_depth[i * 20 + a] = u8::try_from((i * 5 + a * 9) % 200 + 10).unwrap_or(50);
            }
        }
        EvoV5FeatureBundle {
            seq_len: l,
            n_eff_full: 64.0,
            msa_depth_raw: 128,
            msa_depth_compressed: 96,
            shell_log1p_neff: [4.0, 0.0, 3.2, 0.0, 0.0],
            shell_profiles_u8: [Some(shell0), None, Some(shell2), None, None],
            tier_scalars: scalars,
            has_msa_col: vec![true; l],
            evo_clade_jump_u8: clade_jump,
            evo_clade_depth_u8: clade_depth,
            boltz_loo_b4_f16: b4_f16,
            boltz_loo_b16_f16: b16_f16,
            e_ind_wtfree_f16: eind_f16,
            tkf91_indel_f16: tkf91_f16,
            has_boltz_loo: true,
            has_tkf91_indel: true,
            apc_row_offsets: vec![0u32; l + 1],
            apc_edge_dst: Vec::new(),
            apc_edge_val: Vec::new(),
            gauss_dca_row_offsets: vec![0u32; l + 1],
            gauss_dca_edge_dst: Vec::new(),
            gauss_dca_edge_frob_f16: Vec::new(),
            gauss_dca_j_pairs: Vec::new(),
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }
    }

    #[test]
    fn pvvep07_live_query_wires_evo_v5_bundle_boltz_loo_hopfield_and_s2_indels() {
        use pvault_core::biophysics::pvvep::{
            Pvvep07WeightsView, SyntheticPvvep07Spec, build_synthetic_pvvep07_buf, infer_pvvep07,
        };

        let l = 24usize;
        let bundle = build_synthetic_evo_v5_test_bundle(l);
        let evo_in = bundle.as_v5_input();
        assert_eq!(evo_in.boltz_loo_b4_f16.map(<[u16]>::len), Some(l * 20));
        assert_eq!(evo_in.boltz_loo_b16_f16.map(<[u16]>::len), Some(l * 20));
        assert_eq!(evo_in.e_ind_wtfree_f16.map(<[u16]>::len), Some(l * 20));
        assert_eq!(evo_in.tkf91_indel_f16.map(<[u16]>::len), Some(l * 4));

        let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
            num_members_3d: 0,
            num_members_evo: 1,
            evo_use_gauss_dca_skip: false,
            boltz_wt_gamma0: 0.25,
            ..SyntheticPvvep07Spec::default()
        });
        let view = Pvvep07WeightsView::from_bytes(buf.as_bytes()).expect("valid v5 view");
        let wt_aa: Vec<u8> = (0..l).map(|i| u8::try_from(i % 20).unwrap_or(0)).collect();
        let input = Pvvep07ProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: None,
            struct_3d_extra: None,
            evo_msa: Some(evo_in),
            regime_override: None,
        };
        let mut scratch = Pvvep07Scratch::new();
        let fused_with_boltz =
            infer_pvvep07(&view, &input, &wt_aa, &mut scratch).expect("v5 infer with boltz");
        let mut evo_no_boltz = evo_in;
        evo_no_boltz.boltz_loo_b4_f16 = None;
        evo_no_boltz.boltz_loo_b16_f16 = None;
        evo_no_boltz.e_ind_wtfree_f16 = None;
        let input_no_boltz = Pvvep07ProteinInput {
            evo_msa: Some(evo_no_boltz),
            ..input
        };
        let fused_no_boltz = infer_pvvep07(&view, &input_no_boltz, &wt_aa, &mut scratch)
            .expect("v5 infer without boltz");
        let de_with = score_pvvep07_single_mutant(&fused_with_boltz);
        let de_without = score_pvvep07_single_mutant(&fused_no_boltz);
        let mut max_diff = 0.0_f32;
        for i in 0..l {
            for a in 0..20 {
                max_diff = max_diff.max((de_with[i][a] - de_without[i][a]).abs());
            }
        }
        assert!(
            max_diff > 1e-2,
            "live EvoV5FeatureBundle Boltz-LOO/E_ind tracks must visibly influence EvoTowerV4 scores (max_diff={max_diff})"
        );
        let wt_str: String = wt_aa
            .iter()
            .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)] as char)
            .collect();
        let del_str = format!("{}{}", &wt_str[..8], &wt_str[10..]);
        let ins_str = format!("{}AG{}", &wt_str[..8], &wt_str[8..]);
        let s_del = pvault_core::biophysics::pvvep::score_pvvep07_indel_edit(
            &fused_with_boltz,
            &wt_aa,
            wt_str.as_bytes(),
            del_str.as_bytes(),
        );
        let s_ins = pvault_core::biophysics::pvvep::score_pvvep07_indel_edit(
            &fused_with_boltz,
            &wt_aa,
            wt_str.as_bytes(),
            ins_str.as_bytes(),
        );
        assert!(
            s_del.is_finite() && s_del != 0.0,
            "UnifiedMdi deletion={s_del}"
        );
        assert!(
            s_ins.is_finite() && s_ins != 0.0,
            "UnifiedMdi insertion={s_ins}"
        );
        assert_unified_mdi_bypasses_bolt_on_analytical(
            fused_with_boltz,
            &wt_aa,
            &wt_str,
            &del_str,
            s_del,
        );
    }

    fn assert_unified_mdi_bypasses_bolt_on_analytical(
        fused_umdi: Pvvep07FusedOutput,
        wt_aa: &[u8],
        wt_str: &str,
        del_str: &str,
        s_del_expected: f64,
    ) {
        let wt_res = seq_str_to_residues(wt_str);
        let single_de = fused_umdi.fused_single_de.clone();
        let win_out = WindowNeuralOutput::V7(Box::new(fused_umdi));
        let mut ins_buf = Vec::new();
        let eval = |msa: Option<&OwnedVepAnalyticalMsa>, buf: &mut Vec<Residue>| {
            score_single_indel_in_potts(
                &VepIndelEvalCtx {
                    output: &win_out,
                    wt_aa,
                    single_de: &single_de,
                    wt_str,
                    wt_residues: &wt_res,
                    analytical_msa: msa,
                    analytical_3d: None,
                },
                del_str,
                buf,
            )
            .expect("finite score")
        };
        let (dummy_msa, _, _) = make_test_partial_msa_and_sites(wt_str.len());
        let umdi_no_an = eval(None, &mut ins_buf);
        let umdi_with_an = eval(Some(&dummy_msa), &mut ins_buf);
        assert_eq!(
            umdi_no_an.to_bits(),
            umdi_with_an.to_bits(),
            "UnifiedMdi must bypass bolt-on analytical_bits completely"
        );
        assert_eq!(
            umdi_no_an.to_bits(),
            s_del_expected.to_bits(),
            "PVVEP07 indel dispatch must route directly to UnifiedMdi"
        );
    }

    #[test]
    fn vep_score_unit_exact_affine_parity_with_pvault_audit_bits() {
        let scale_bits = 1.75_f64;
        let z_sub = -2.4_f64;
        let z_indel = -1.85_f64;
        assert!(
            (VepScoreUnit::CrossGeneUnitRmsZ.to_audit_calibrated_bits(z_sub, scale_bits)
                - z_sub * scale_bits)
                .abs()
                <= 1e-12
        );
        assert!(
            (VepScoreUnit::CrossGeneUnitRmsZ.to_audit_calibrated_bits(z_indel, scale_bits)
                - z_indel * scale_bits)
                .abs()
                <= 1e-12
        );
        let nats = -3.1_f64;
        assert!(
            (VepScoreUnit::LegacyPottsNats.to_audit_calibrated_bits(nats, scale_bits)
                - nats * core::f64::consts::LOG2_E)
                .abs()
                <= 1e-12
        );
        assert_eq!(
            VepScoreUnit::CalibratedLogOddsBits
                .to_audit_calibrated_bits(-4.25, scale_bits)
                .to_bits(),
            (-4.25_f64).to_bits()
        );
    }
}
