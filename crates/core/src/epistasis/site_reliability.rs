//! Per-Site 3D Structural Reliability, `RSALOR`-Inspired / `ESCOTT` Geometry Physics, & Compartment
//! Redox Safety Context (`pvault_core::epistasis::site_reliability`).
//!
//! Provides compact zero-heap per-atom reliability descriptors used by analytical 3D
//! indels (`pvault_3d::indel_3d`, `pvault_core::epistasis::indel_3d`), `PVVEP07` site-safety
//! guardrails (`CompartmentRedoxRegime`, `EpistasisSiteSafetyContext`), and `MsaFusionContext`.

use super::EpistaticFitnessModel;
use super::evaluator::HoistedClusterEpistasisTable;
use crate::biophysics::{
    TopologySpanKind, compute_soluble_core_crop_with_anchors, count_tm_helices_19,
};
use crate::types::{PolypeptideSlice, Residue, decode_predicted_plddt_q};

/// Canonical Hopf et al. (2017) evolutionary saturation scale (`N_0 = 64.0`, matching
/// [`super::MIN_EPISTASIS_PAIRWISE_NEFF`]) governing smooth Michaelis-Menten MSA depth saturation
/// $f_{\text{depth}}(N_{\text{eff}})$.
pub const ADAPTIVE_FUSION_NEFF_HALF_SAT: f32 = super::MIN_EPISTASIS_PAIRWISE_NEFF;

/// Rost (1999) twilight-zone sequence-identity midpoint (`u_0 = 0.25`) governing the normalized
/// Hill-4 twilight-zone attenuation factor `g_Rost(u)` inside [`MsaFusionContext::reliability`]
/// (`INV-MSA-POOL-QUALITY-1`).
pub const ADAPTIVE_FUSION_ROST_TWILIGHT_ID: f32 = 0.25;

/// `AlphaFold2` globular fold confidence midpoint (`pLDDT = 70.0`, Jumper et al. 2021).
const ADAPTIVE_FUSION_PLDDT_MIDPOINT: f64 = 70.0;

/// Smooth logistic temperature (`10.0` pLDDT units) across the `AlphaFold2` `[50, 90]` transition band.
const ADAPTIVE_FUSION_PLDDT_TEMP: f64 = 10.0;

/// Structural confidence factor for hyper-mobile crystallographic loops (`Carugo & Argos 1997`:
/// `z > 3.5 && B >= 80.0 Å²`).
const ADAPTIVE_FUSION_EXP_MOBILE_CONF: f32 = 0.25;

/// Minimum contiguous Kabsch–Sander DSSP coil run length (`> 5 aa`, `ESCOTT`, Tekpinar et al. 2024)
/// above which experimental PDB / NMR templates lacking `pLDDT` are smoothly down-weighted
/// (`INV-3D-ESCOTT-PATCH-CV-1`).
pub const ADAPTIVE_FUSION_LONG_COIL_MIN_LEN: u8 = 5;

/// Smooth exponential relaxation length (`5.0 aa`) controlling experimental long-coil decay.
const ADAPTIVE_FUSION_LONG_COIL_DECAY_LEN: f64 = 5.0;

/// Poisson hemisphere ray-occlusion decay scale (`6.0` upper-hemisphere $C_\alpha$ neighbors,
/// Hamelryck 2005 empirical $10\text{ \AA}$ `HSE-up` calibration).
const ADAPTIVE_FUSION_HSE_DECAY: f32 = 6.0;

/// Exposed-surface floor (`0.10`) of the normalized 3D burial prior $b_{\text{burial}}(h)$.
const ADAPTIVE_FUSION_BURIAL_MIN: f32 = 0.10;

/// Deep hydrophobic-core ceiling (`1.00`) of the normalized 3D burial prior $b_{\text{burial}}(h)$.
const ADAPTIVE_FUSION_BURIAL_MAX: f32 = 1.00;

/// Solvent-accessibility attenuation amplitude ($\theta = 0.75$, giving a `[0.25, 1.00]` affine
/// floor) for the empirically modified `RSALOR`-inspired site-reliability scaling in
/// [`SiteFusionReliability::rsalor_msa_scale`].
const RSALOR_RSA_ATTENUATION: f32 = 0.75;

/// Sublinear coalescent-branch scale (`1.0`) mapping `sqrt(sampled_rows)` of GEMME-active clades
/// onto effective fusion depth (`INV-GEMME-VIRAL-ACTIVATION-10`).
pub const ADAPTIVE_FUSION_VIRAL_CLADE_SQRT_SCALE: f32 = 1.0;

/// Compact 1-byte optional unit-interval scalar (`[0.0, 1.0]` quantized linearly across `0..=254`,
/// sentinel `255` = `NONE`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OptionalUnitQ8(u8);

const _: () = assert!(core::mem::size_of::<OptionalUnitQ8>() == 1);

impl Default for OptionalUnitQ8 {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl OptionalUnitQ8 {
    /// Absent / unannotated sentinel (`255`).
    pub const NONE: Self = Self(u8::MAX);

    /// Quantizes a finite scalar in `[0.0, 1.0]` to `0..=254` (`0 -> 0.0`, `254 -> 1.0`),
    /// failing closed to [`Self::NONE`] on non-finite (`NaN`/`±Inf`) inputs.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Clamped value in [0.0, 1.0] * 254.0 rounds strictly into 0..=254 < u8::MAX"
    )]
    pub fn from_unit_f32(val: f32) -> Self {
        if !val.is_finite() {
            return Self::NONE;
        }
        Self((val.clamp(0.0, 1.0) * 254.0).round() as u8)
    }

    /// Decodes the stored unit-interval scalar, returning `None` when [`Self::NONE`].
    #[inline]
    #[must_use]
    pub fn get(self) -> Option<f32> {
        (self.0 < u8::MAX).then(|| f32::from(self.0) / 254.0)
    }

    /// Returns `true` when a quantized value is present (`!= 255`).
    #[inline]
    #[must_use]
    pub const fn is_some(self) -> bool {
        self.0 < u8::MAX
    }

    /// Returns `true` when unannotated (`== 255`).
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == u8::MAX
    }
}

/// Closed 4-variant per-residue 3D coordinate reliability ADT (`2 B`,
/// `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SiteStructuralConfidence {
    /// Predicted structure (`AlphaFold2` / `ESMFold`) raw `pLDDT` byte (`0..=100` valid; `> 100`
    /// sentinel decodes via [`decode_predicted_plddt_q`] to fail-closed `c_3D = 0.0`).
    PredictedPlddt(u8),
    /// Well-ordered experimental crystal, cryo-EM, or unannotated NMR coordinate frame (`c_3D = 1.0`).
    ExperimentalOrdered,
    /// Hyper-mobile crystallographic loop (`Carugo & Argos 1997`: `z > 3.5 && B >= 80.0 Å²`, `c_3D = 0.25`).
    ExperimentalMobile,
    /// Contiguous `> 5 aa` Kabsch–Sander DSSP coil (`Loop | Turn`) segment strictly on an
    /// experimental PDB / NMR template lacking `pLDDT` (`ESCOTT`, Tekpinar et al. 2024;
    /// `INV-3D-ESCOTT-PATCH-CV-1`), storing saturated contiguous coil run length (`u8`).
    ExperimentalLongCoil(u8),
}

const _: () = assert!(core::mem::size_of::<SiteStructuralConfidence>() == 2);

impl SiteStructuralConfidence {
    /// Evaluates the smooth, strictly monotonic structural confidence factor $c_{\text{3D}} \in [0, 1]$
    /// (`Jumper et al. 2021`; `Carugo & Argos 1997`; `Tekpinar et al. 2024`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Normalized logistic and exponential decay ratios lie strictly in [0.0, 1.0] and fit exactly in f32"
    )]
    pub fn confidence_factor(self) -> f32 {
        match self {
            Self::ExperimentalOrdered => 1.0,
            Self::ExperimentalMobile => ADAPTIVE_FUSION_EXP_MOBILE_CONF,
            Self::ExperimentalLongCoil(run_len) => {
                if run_len <= ADAPTIVE_FUSION_LONG_COIL_MIN_LEN {
                    return 1.0;
                }
                let excess = f64::from(run_len - ADAPTIVE_FUSION_LONG_COIL_MIN_LEN);
                let c_min = f64::from(ADAPTIVE_FUSION_EXP_MOBILE_CONF);
                let c =
                    c_min + (1.0 - c_min) * (-excess / ADAPTIVE_FUSION_LONG_COIL_DECAY_LEN).exp();
                (c as f32).clamp(ADAPTIVE_FUSION_EXP_MOBILE_CONF, 1.0)
            }
            Self::PredictedPlddt(raw_q) => {
                let Some(p_u8) = decode_predicted_plddt_q(raw_q) else {
                    return 0.0;
                };
                if p_u8 == 0 {
                    return 0.0;
                }
                if p_u8 == 100 {
                    return 1.0;
                }
                let sig = |x: f64| {
                    1.0 / (1.0
                        + (-(x - ADAPTIVE_FUSION_PLDDT_MIDPOINT) / ADAPTIVE_FUSION_PLDDT_TEMP)
                            .exp())
                };
                let s0 = sig(0.0);
                let s100 = sig(100.0);
                let norm = (sig(f64::from(p_u8)) - s0) / (s100 - s0);
                (norm as f32).clamp(0.0, 1.0)
            }
        }
    }
}

/// Compact 1-byte Boolean lattice over per-residue transmembrane helix and `PV3DASM2` Biological
/// Assembly 1 oligomeric interface context (`1 B`, `size_of::<Option<Self>>() == 1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SiteMembraneContext(core::num::NonZeroU8);

const _: () = assert!(core::mem::size_of::<SiteMembraneContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SiteMembraneContext>>() == 1);

impl Default for SiteMembraneContext {
    #[inline]
    fn default() -> Self {
        Self::SOLUBLE
    }
}

impl SiteMembraneContext {
    const SENTINEL_BIT: u8 = 0x80;
    const TM_BIT: u8 = 0x01;
    const OLIGOMER_IFACE_BIT: u8 = 0x02;

    #[inline]
    const fn from_bits_unchecked_nonzero(bits: u8) -> Self {
        match core::num::NonZeroU8::new(bits | Self::SENTINEL_BIT) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    /// Aqueous globular/soluble residue.
    pub const SOLUBLE: Self = Self::from_bits_unchecked_nonzero(0);

    /// Transmembrane $\alpha$-helix residue (non-interface).
    pub const TRANSMEMBRANE_HELIX: Self = Self::from_bits_unchecked_nonzero(Self::TM_BIT);

    /// Soluble residue at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface.
    pub const SOLUBLE_OLIGOMER_INTERFACE: Self =
        Self::from_bits_unchecked_nonzero(Self::OLIGOMER_IFACE_BIT);

    /// Transmembrane $\alpha$-helix residue at a verified `PV3DASM2` Biological Assembly 1
    /// oligomeric interface.
    pub const TRANSMEMBRANE_OLIGOMER_INTERFACE: Self =
        Self::from_bits_unchecked_nonzero(Self::TM_BIT | Self::OLIGOMER_IFACE_BIT);

    /// Returns `true` iff this residue lies inside a detected transmembrane $\alpha$-helix.
    #[inline]
    #[must_use]
    pub const fn is_transmembrane(self) -> bool {
        (self.0.get() & Self::TM_BIT) != 0
    }

    /// Returns `true` iff this residue sits at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface.
    #[inline]
    #[must_use]
    pub const fn is_oligomer_interface(self) -> bool {
        (self.0.get() & Self::OLIGOMER_IFACE_BIT) != 0
    }

    /// Idempotent lattice join upgrading `self` with transmembrane $\alpha$-helix provenance.
    #[inline]
    #[must_use]
    pub const fn with_transmembrane(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::TM_BIT)
    }

    /// Idempotent lattice join upgrading `self` with `PV3DASM2` Biological Assembly 1 oligomeric
    /// interface provenance.
    #[inline]
    #[must_use]
    pub const fn with_oligomer_interface(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::OLIGOMER_IFACE_BIT)
    }
}

/// Compact per-atom 3D structural reliability descriptor (`6 B`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SiteFusionReliability {
    /// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count (`HSE-up`, Hamelryck 2005).
    pub hse_up: u8,
    /// Per-residue 3D coordinate confidence provenance.
    pub confidence: SiteStructuralConfidence,
    /// Per-residue lipid-bilayer and oligomeric interface context.
    pub membrane: SiteMembraneContext,
    /// Optional $12.0\text{ \AA}$ $C_\alpha$ Circular Variance (`CV_i` in `[0, 1]`, `Mezei 2003`).
    pub circular_variance: OptionalUnitQ8,
    /// Optional $8.0\text{ \AA}$ surface-only 3D conserved patch score (`PC_i` in `[0, 1]`).
    pub patch_conservation: OptionalUnitQ8,
}

const _: () = assert!(core::mem::size_of::<SiteFusionReliability>() == 6);

impl SiteFusionReliability {
    /// Neutral mid-burial, ordered, soluble fallback used when per-site 3D metadata is omitted (`None`).
    pub const NEUTRAL: Self = Self {
        hse_up: 12,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::NONE,
        patch_conservation: OptionalUnitQ8::NONE,
    };

    /// Maximally solvent-exposed, zero-3D-confidence descriptor representing an unmodeled
    /// intrinsically disordered residue (`INV-KI08-IDR-FUSION-SCALE-1`).
    pub const UNMODELED_DISORDERED: Self = Self {
        hse_up: 0,
        confidence: SiteStructuralConfidence::PredictedPlddt(0),
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::NONE,
        patch_conservation: OptionalUnitQ8::NONE,
    };

    /// Evaluates the continuous 3D fold-confidence factor in `[0.0, 1.0]` (`INV-KI08-IDR-FUSION-SCALE-1`).
    #[inline]
    #[must_use]
    pub fn epi_fold_confidence(self) -> f32 {
        match self.confidence {
            SiteStructuralConfidence::PredictedPlddt(raw_q) => {
                if decode_predicted_plddt_q(raw_q).is_none() {
                    1.0
                } else {
                    self.confidence.confidence_factor()
                }
            }
            SiteStructuralConfidence::ExperimentalOrdered
            | SiteStructuralConfidence::ExperimentalMobile
            | SiteStructuralConfidence::ExperimentalLongCoil(_) => 1.0,
        }
    }

    /// Evaluates the continuous 3D burial fraction `beta_eff(h_i, CV_i)` in `[0, 1]`.
    #[inline]
    #[must_use]
    pub fn burial_fraction(self) -> f32 {
        let h = f32::from(self.hse_up);
        let beta_hse = (1.0 - (-h / ADAPTIVE_FUSION_HSE_DECAY).exp()).clamp(0.0, 1.0);
        match self.circular_variance.get() {
            Some(cv) => (beta_hse * (0.65 + 0.35 * cv)).clamp(0.0, 1.0),
            None => beta_hse,
        }
    }

    #[inline]
    #[must_use]
    fn effective_conservation_with_patch(
        self,
        msa: MsaFusionContext,
        col_conservation: f32,
    ) -> f32 {
        let c_col = if col_conservation.is_finite() && col_conservation > 0.0 {
            col_conservation.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let c_site = match self.patch_conservation.get() {
            Some(pc) => c_col.max(pc),
            None => c_col,
        };
        if c_site <= 0.0 {
            return 0.0;
        }
        (msa.reliability() * (c_site * c_site)).clamp(0.0, 1.0)
    }

    /// Returns `true` iff this residue sits at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface.
    #[inline]
    #[must_use]
    pub const fn is_oligomer_interface(self) -> bool {
        self.membrane.is_oligomer_interface()
    }

    /// Returns a copy of `self` upgraded with `PV3DASM2` Biological Assembly 1 oligomeric interface provenance.
    #[inline]
    #[must_use]
    pub const fn with_oligomer_interface(mut self) -> Self {
        self.membrane = self.membrane.with_oligomer_interface();
        self
    }

    /// Evaluates an empirically modified conservation-protected solvent-accessibility amplitude
    /// factor in `[0.25, 1.00]` **inspired by** `RSALOR` (Tsishyn et al. 2025, `LOR * (1 - RSA)`)
    /// and `ESCOTT` (Tekpinar et al. 2024), rather than the literal `LOR * (1 - RSA)` equation:
    ///
    /// - `beta_rsalor = burial_fraction() * epi_fold_confidence()`
    /// - `c_eff_raw = clamp(r_msa * max(col_conservation, patch_conservation)^2, 0, 1)`
    /// - `c_eff = sqrt(c_eff_raw)` on verified `PV3DASM2` oligomeric interfaces, else `c_eff_raw`
    /// - `psi_var = (1 - beta_rsalor) * (1 - c_eff)`
    /// - `scale = clamp(1 - 0.75 * psi_var, 0, 1) in [0.25, 1.00]` (failing closed to `1.0` on
    ///   unannotated `PredictedPlddt` sentinels `> 100`).
    #[inline]
    #[must_use]
    pub fn rsalor_msa_scale(self, msa: MsaFusionContext, col_conservation: f32) -> f32 {
        if let SiteStructuralConfidence::PredictedPlddt(raw_q) = self.confidence
            && decode_predicted_plddt_q(raw_q).is_none()
        {
            return 1.0;
        }
        let c_eff_raw = self.effective_conservation_with_patch(msa, col_conservation);
        let c_eff = if self.is_oligomer_interface() {
            c_eff_raw.sqrt()
        } else {
            c_eff_raw
        };
        let beta_rsalor = self.burial_fraction() * self.epi_fold_confidence();
        let psi_var = (1.0 - beta_rsalor) * (1.0 - c_eff);
        (1.0 - RSALOR_RSA_ATTENUATION * psi_var).clamp(0.0, 1.0)
    }

    /// Evaluates the unit-normalized quadratic 3D burial prior $b_{\text{burial}} \in [0.10, 1.00]$.
    #[inline]
    #[must_use]
    pub fn burial_prior(self) -> f32 {
        let beta = self.burial_fraction();
        ADAPTIVE_FUSION_BURIAL_MIN
            + (ADAPTIVE_FUSION_BURIAL_MAX - ADAPTIVE_FUSION_BURIAL_MIN) * (beta * beta)
    }
}

/// Chain-level MSA evolutionary reliability context (`8 B`, `INV-MSA-POOL-QUALITY-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MsaFusionContext {
    /// Sanitized non-negative finite effective MSA depth ($N_{\text{eff}} \ge 0.0$).
    pub eff_neff: f32,
    /// Reference-to-centroid aligned sequence identity fraction $u \in [0.0, 1.0]$.
    pub wt_id_frac: f32,
}

impl MsaFusionContext {
    /// Absent-MSA boundary context (`eff_neff = 0.0`, `wt_id_frac = 0.0`, $r_{\text{MSA}} = 0.0$).
    pub const ZERO: Self = Self {
        eff_neff: 0.0,
        wt_id_frac: 0.0,
    };

    /// Constructs a sanitized [`Self`], clamping negative/non-finite inputs cleanly to `0.0`.
    #[inline]
    #[must_use]
    pub const fn new_sanitized(eff_neff: f32, wt_id_frac: f32) -> Self {
        let neff = if eff_neff.is_finite() && eff_neff > 0.0 {
            eff_neff
        } else {
            0.0
        };
        let id = if wt_id_frac.is_finite() && wt_id_frac > 0.0 {
            if wt_id_frac > 1.0 { 1.0 } else { wt_id_frac }
        } else {
            0.0
        };
        Self {
            eff_neff: neff,
            wt_id_frac: id,
        }
    }

    /// Constructs [`Self`] from a [`HoistedClusterEpistasisTable`].
    #[inline]
    #[must_use]
    pub fn from_table(table: &HoistedClusterEpistasisTable, wt_id_frac: f32) -> Self {
        let clean_neff = if table.effective_neff.is_finite() && table.effective_neff > 0.0 {
            table.effective_neff
        } else {
            0.0
        };
        let fusion_neff = match table.fitness_model() {
            EpistaticFitnessModel::IndependentDirichlet => clean_neff,
            EpistaticFitnessModel::GemmeTraceAndMinDist => {
                let clade_support =
                    ADAPTIVE_FUSION_VIRAL_CLADE_SQRT_SCALE * f32::from(table.sampled_rows).sqrt();
                clean_neff.max(clade_support)
            }
        };
        Self::new_sanitized(fusion_neff, wt_id_frac)
    }

    /// Evaluates the smooth MSA evolutionary precision $r_{\text{MSA}} \in [0.0, 1.0]$
    /// (`Hopf et al. 2017`; `Notin et al. 2023`; `Rost 1999`, `INV-MSA-POOL-QUALITY-1`).
    #[inline]
    #[must_use]
    pub fn reliability(self) -> f32 {
        let clean = Self::new_sanitized(self.eff_neff, self.wt_id_frac);
        if clean.eff_neff <= 0.0 || clean.wt_id_frac <= 0.0 {
            return 0.0;
        }
        let f_depth = clean.eff_neff / (clean.eff_neff + ADAPTIVE_FUSION_NEFF_HALF_SAT);
        let u2 = clean.wt_id_frac * clean.wt_id_frac;
        let u4 = u2 * u2;
        let u0_2 = ADAPTIVE_FUSION_ROST_TWILIGHT_ID * ADAPTIVE_FUSION_ROST_TWILIGHT_ID;
        let u0_4 = u0_2 * u0_2;
        let g_rost = (u4 / (u4 + u0_4)) * (1.0 + u0_4);
        let f_id = (u2 * g_rost).clamp(0.0, 1.0);
        (f_depth * f_id).clamp(0.0, 1.0)
    }
}

/// Builds a `0-based` per-residue boolean transmembrane $\alpha$-helix mask (`len == residues.len()`)
/// using a zero-allocation `count_tm_helices_19` fast path.
#[must_use]
pub fn build_tm_helix_mask(residues: &[Residue]) -> Option<Vec<bool>> {
    if residues.is_empty() {
        return None;
    }
    let slice = PolypeptideSlice::full_length(residues);
    if count_tm_helices_19(slice) == 0 {
        return None;
    }
    let crop = compute_soluble_core_crop_with_anchors(slice, &[]);
    let mut mask = vec![false; residues.len()];
    let mut any_tm = false;
    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(residues.len());
        let e0 = usize::from(ts.span.end_1based()).min(residues.len());
        if e0 > s0 {
            mask[s0..e0].fill(true);
            any_tm = true;
        }
    }
    any_tm.then_some(mask)
}

/// Projects a sequence-frame boolean mask (`ref_mask`, `len == ref_to_atom.len()`) onto model-atom
/// indices (`len == n_atoms`), returning `None` when `ref_mask` is absent.
#[must_use]
pub fn project_seq_mask_to_atoms(
    ref_mask: Option<&[bool]>,
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<bool>> {
    let src = ref_mask?;
    if n_atoms == 0 {
        return None;
    }
    let mut out = vec![false; n_atoms];
    let mut any_set = false;
    for (r_idx, &is_set) in src.iter().enumerate() {
        if is_set
            && let Some(atom_idx) = ref_to_atom.get(r_idx).copied().flatten()
            && atom_idx < n_atoms
        {
            out[atom_idx] = true;
            any_set = true;
        }
    }
    any_set.then_some(out)
}

/// Projects occupancy-gated per-column evolutionary conservation
/// ([`HoistedClusterEpistasisTable::column_patch_conservation`]) onto model-atom indices
/// (`len == n_atoms`), initializing unmapped or low-occupancy atoms to `f32::NAN`.
#[must_use]
pub fn project_table_patch_conservation_to_atoms(
    table: &HoistedClusterEpistasisTable,
    ref_to_col: &[Option<usize>],
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<f32>> {
    if n_atoms == 0 {
        return None;
    }
    let len = ref_to_col.len().min(ref_to_atom.len());
    let mut out = vec![f32::NAN; n_atoms];
    let mut any_set = false;
    for r_idx in 0..len {
        if let (Some(col_idx), Some(atom_idx)) = (ref_to_col[r_idx], ref_to_atom[r_idx])
            && atom_idx < n_atoms
            && let Some(cons) = table.column_patch_conservation(col_idx)
        {
            out[atom_idx] = cons;
            any_set = true;
        }
    }
    any_set.then_some(out)
}

/// Closed 1-byte compartment disulfide redox regime (`size_of == 1`, `Option == 1`, `INV-T1-8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompartmentRedoxRegime {
    /// Reducing cytosolic / intracellular environment; unpaired `-> Cys` substitutions do not carry
    /// an oxidizing disulfide-scrambling warning.
    #[default]
    ReducingCytosol = 1,
    /// Oxidizing secretory / periplasmic or verified 3D disulfide-bonded fold; introducing a new
    /// unpaired `Cys` (`wt_aa != C && mut_aa == C`) sets `redox_cys_warning = true` on DMS entries
    /// without altering raw biophysical scores.
    OxidizingDisulfide = 2,
}

const _: () = assert!(core::mem::size_of::<CompartmentRedoxRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CompartmentRedoxRegime>>() == 1);

impl CompartmentRedoxRegime {
    #[inline]
    #[must_use]
    pub const fn flags_unpaired_cys(self, wt_aa: Residue, mut_aa: Residue) -> bool {
        matches!(self, Self::OxidizingDisulfide)
            && !matches!(wt_aa, Residue::C)
            && matches!(mut_aa, Residue::C)
    }
}

/// Cohesive borrowed site-safety context threaded across `audit -> epistasis` (`INV-T1-8`):
/// - `cofactor_blind_3d_atom_mask`: `true` on every verified 3D metal-coordinating residue or
///   verified 3D disulfide-bridged cysteine atom.
/// - `template_mismatch_3d_atom_mask`: `true` on modeled template atoms whose native crystal
///   residue differs from the wild-type parent residue (`template_aa != wt_parent_aa`).
/// - `redox_regime`: flags unpaired `-> Cys` substitutions under oxidizing/disulfide folds in DMS.
#[derive(Copy, Clone, Debug, Default)]
pub struct EpistasisSiteSafetyContext<'a> {
    pub cofactor_blind_3d_atom_mask: Option<&'a [bool]>,
    pub template_mismatch_3d_atom_mask: Option<&'a [bool]>,
    pub redox_regime: CompartmentRedoxRegime,
}

impl EpistasisSiteSafetyContext<'_> {
    #[inline]
    #[must_use]
    pub fn is_cofactor_blind_atom(self, atom_idx: usize) -> bool {
        self.cofactor_blind_3d_atom_mask
            .and_then(|mask| mask.get(atom_idx).copied())
            .unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub fn is_template_mismatched_atom(self, atom_idx: usize) -> bool {
        self.template_mismatch_3d_atom_mask
            .and_then(|mask| mask.get(atom_idx).copied())
            .unwrap_or(false)
    }
}

/// Canonical advisory prose emitted on `WindowedDmsReport::oxidizing_redox_cys_note` when at least
/// one reported DMS single or double mutant introduces an unpaired `Cys` under
/// [`CompartmentRedoxRegime::OxidizingDisulfide`].
pub const OXIDIZING_DMS_REDOX_CYS_NOTE: &str = "One or more top-ranked DMS substitutions introduce an unpaired Cysteine (-> Cys) in an oxidizing/disulfide-bonded compartment (`redox_cys_warning = true`), risking non-native disulfide scrambling and aggregation; raw physics scores are preserved unpenalized.";
