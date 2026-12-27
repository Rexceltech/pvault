//! Opt-In Construct Audit Mass-Spectrometry & Proteolytic Digest Orchestration
//! (`pvault_audit::mass_spec`, `INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`).
//!
//! Strictly zero-compute and zero-allocation (`None`, `0 B` on wire) when
//! `query.mass_spec.is_none()`. When enabled, wires `.p3d` `PV3DASM2` `BioAssembly` 1 oligomer
//! stoichiometry and vetted `PV3DCOF2` cofactors into `E30` Native-MS intact-mass matching,
//! honors dual-frame `Mature` vs. `Expressed` intact-mass matching (`INV-EXACT-MASS-HILL-1`),
//! injects `cleavage_profile` tag-junction coordinates into `E31` blind-spot auditing, and
//! threads `query.mutations` / `query.batch_construct_seqs` with per-variant fault isolation.

use crate::ChainEvaluatedSummary;
use crate::chain_eval::frames::PreparedChainState;
use crate::dto::{ChainViabilityDto, ConstructAuditQuery};
use pvault_core::biophysics::{
    DEFAULT_DETECTABLE_MAX_AA, DEFAULT_DETECTABLE_MIN_AA, DigestProteaseKind,
    MAX_MS_OLIGOMER_COPIES, MAX_PROTEOFORM_MATCHES_MCP_INLINE, MassBasis, MassSpecAnalysisDto,
    MassSpecAnalysisRequest, MassSpecScalarValidation, MassSpecSequenceFrame,
    NativeMsCofactorBindingSpec, NativeMsCofactorKind, VariantPanelDigestInput,
    analyze_mass_spec_residues_with_native_disulfides, compute_proteolytic_digest_with_isolation,
    validate_mass_spec_scalars,
};
use pvault_core::types::{P3dChainId, Residue};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::StructureVaultReader;
use serde::{Deserialize, Serialize};

/// Opt-in mass-spectrometry & proteolytic digest query parameters attached to
/// [`ConstructAuditQuery`] (`None` by default -> `0` compute & `0 B` wire overhead).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructMassSpecQuery {
    #[serde(default)]
    pub observed_mass_da: Option<f64>,
    #[serde(default)]
    pub digest_protease: Option<DigestProteaseKind>,
    #[serde(default)]
    pub mass_basis: MassBasis,
    #[serde(default)]
    pub tolerance_da: Option<f64>,
    #[serde(default)]
    pub tolerance_ppm: Option<f64>,
    #[serde(default)]
    pub missed_cleavages: u8,
    #[serde(default = "default_cam_true")]
    pub carbamidomethyl_cys: bool,
    #[serde(default)]
    pub oligomer_copies: Option<u8>,
    #[serde(default)]
    pub cofactors: Vec<NativeMsCofactorBindingSpec>,
}

const fn default_cam_true() -> bool {
    true
}

impl Default for ConstructMassSpecQuery {
    fn default() -> Self {
        Self {
            observed_mass_da: None,
            digest_protease: None,
            mass_basis: MassBasis::Average,
            tolerance_da: None,
            tolerance_ppm: None,
            missed_cleavages: 0,
            carbamidomethyl_cys: true,
            oligomer_copies: None,
            cofactors: Vec::new(),
        }
    }
}

impl ConstructMassSpecQuery {
    /// Fail-fast Stage-0 validation executed strictly before vault search / chain evaluation
    /// (`INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`).
    pub fn validate_stage0(&self) -> anyhow::Result<()> {
        validate_mass_spec_scalars(MassSpecScalarValidation {
            observed_mass_da: self.observed_mass_da,
            tolerance_da: self.tolerance_da,
            tolerance_ppm: self.tolerance_ppm,
            oligomer_copies: self.oligomer_copies,
            cofactors: &self.cofactors,
            missed_cleavages: self.missed_cleavages,
            detectable_min_aa: DEFAULT_DETECTABLE_MIN_AA,
            detectable_max_aa: DEFAULT_DETECTABLE_MAX_AA,
        })
        .map_err(|e| anyhow::anyhow!("Invalid mass_spec query: {e}"))
    }
}

/// Per-chain `E30` + `E31` mass-spectrometry report embedded in [`ConstructMassSpecReportDto`].
///
/// Explicit frame ownership (`INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`):
/// - `intact_frame` governs `analysis.{seq_len, exact_mass, proteoform_matches, esi_ladder, native_ms_stoichiometry}`.
/// - `digest_frame` governs `analysis.digest.{seq_len, peptides, blind_spot_spans, target_site_blind_spots, variant_diffs}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainMassSpecReportDto {
    pub chain_id: u32,
    pub header: String,
    pub intact_frame: MassSpecSequenceFrame,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intact_frame_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest_frame: Option<MassSpecSequenceFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oligomer_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<MassSpecAnalysisDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Construct-level opt-in LC-MS & proteolytic digest report on [`crate::ConstructAuditReportDto`].
///
/// Completely omitted (`None`, `0 B`) on default audits when `query.mass_spec.is_none()`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructMassSpecReportDto {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chains: Vec<ChainMassSpecReportDto>,
    /// Optional MCP drill-down URI (`pvault://audit/@a_xxxx/raw?offset=0`) set during Buffer-2
    /// compaction strictly when a session audit handle was minted (`None` under `Disabled`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_spec_resource_uri: Option<String>,
}

fn resolve_p3d_homomer_copies<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<S>>,
    p3d_chain_id: Option<P3dChainId>,
) -> Option<u16> {
    let reader = p3d_reader?;
    let cid = p3d_chain_id?;
    let meta = reader
        .index_view()
        .soa_3d()
        .chain_assembly_meta(cid.get() as usize)?;
    if meta.has_assembly1_meta() && meta.in_assembly1() && meta.assembly1_homomer_copies > 0 {
        Some(meta.assembly1_homomer_copies)
    } else {
        None
    }
}

/// Safely resolves `(oligomer_copies in 1..=12, oligomer_source)` with zero lossy `u8` truncation
/// and clean fallback to `1x` for giant oligomers (`k > 12`, e.g. GroEL/Ferritin/capsids).
pub(crate) fn resolve_safe_oligomer_stoichiometry(
    user_override: Option<u8>,
    p3d_homomer_copies: Option<u16>,
    multimer_identical_copies: usize,
) -> (u8, Option<String>) {
    if let Some(copies) = user_override {
        return (copies, Some(format!("user_specified ({copies}x)")));
    }
    if let Some(k) = p3d_homomer_copies
        && k > 0
    {
        if let Ok(k_u8) = u8::try_from(k)
            && k_u8 <= MAX_MS_OLIGOMER_COPIES
        {
            return (k_u8, Some(format!("PV3DASM2 BioAssembly 1 ({k}x)")));
        }
        return (
            1,
            Some(format!(
                "PV3DASM2 BioAssembly 1 ({k}x exceeds 1..={MAX_MS_OLIGOMER_COPIES} native-MS table cap; reporting 1x monomer)"
            )),
        );
    }
    if multimer_identical_copies >= 2 {
        if let Ok(k_u8) = u8::try_from(multimer_identical_copies)
            && k_u8 <= MAX_MS_OLIGOMER_COPIES
        {
            return (
                k_u8,
                Some(format!("submitted_homomer ({multimer_identical_copies}x)")),
            );
        }
        return (
            1,
            Some(format!(
                "submitted_homomer ({multimer_identical_copies}x exceeds 1..={MAX_MS_OLIGOMER_COPIES} native-MS table cap; reporting 1x monomer)"
            )),
        );
    }
    (1, None)
}

/// Deduplicates vetted 3D/holo `ChainViabilityDto::cofactors` mapped to canonical
/// [`NativeMsCofactorKind`] (`<= 11 <= 32`) when the user supplied no explicit cofactor list.
pub(crate) fn resolve_chain_native_cofactors(
    user_cofactors: &[NativeMsCofactorBindingSpec],
    chain_dto: &ChainViabilityDto,
) -> Vec<NativeMsCofactorBindingSpec> {
    if !user_cofactors.is_empty() {
        return user_cofactors.to_vec();
    }
    let mut seen = [false; 12];
    let mut out = Vec::new();
    for cof in &chain_dto.cofactors {
        if !(cof.verified_3d || cof.tier.is_vetted_holo()) {
            continue;
        }
        let Some(kind) = NativeMsCofactorKind::parse(&cof.label) else {
            continue;
        };
        let slot = usize::from(kind as u8);
        if slot < seen.len() && !seen[slot] {
            seen[slot] = true;
            out.push(NativeMsCofactorBindingSpec {
                kind,
                copies_per_monomer: 1,
            });
        }
    }
    out.sort_by_key(|spec| spec.kind);
    out
}

fn collect_tag_junction_target_positions(
    chain_dto: &ChainViabilityDto,
    expressed_len: usize,
) -> Vec<u16> {
    let mut targets = Vec::new();
    let Ok(max_pos) = u16::try_from(expressed_len) else {
        return targets;
    };
    let Some(cp) = chain_dto.cleavage_profile.as_ref() else {
        return targets;
    };
    if let Some(pos) = cp.cleavage_pos {
        let p = pos.get();
        if p >= 1 && p <= max_pos {
            targets.push(p);
        }
        let p_next = p.saturating_add(1);
        if p_next >= 1 && p_next <= max_pos {
            targets.push(p_next);
        }
    }
    if let Some(pos) = cp.c_cleavage_pos {
        let p = pos.get();
        if p >= 1 && p <= max_pos {
            targets.push(p);
        }
    }
    for tag in &cp.detected_tags {
        let s = tag.span.start_1based();
        let e = tag.span.end_1based();
        if s >= 1 && s <= max_pos {
            targets.push(s);
        }
        if e >= 1 && e <= max_pos {
            targets.push(e);
        }
    }
    targets.sort_unstable();
    targets.dedup();
    targets.truncate(pvault_core::biophysics::MAX_MS_TARGET_POSITIONS);
    targets
}

fn extract_mature_slice<'a>(
    expressed: &'a [Residue],
    chain_dto: &ChainViabilityDto,
) -> Option<&'a [Residue]> {
    let span = chain_dto.cleavage_profile.as_ref()?.mature_span?;
    let s0 = usize::from(span.start_1based()).saturating_sub(1);
    let e0 = usize::from(span.end_1based()).min(expressed.len());
    if s0 < e0 && (s0 > 0 || e0 < expressed.len()) {
        Some(&expressed[s0..e0])
    } else {
        None
    }
}

fn resolve_native_ms_disulfide_bonds(
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    chain_dto: &ChainViabilityDto,
    intact_frame: MassSpecSequenceFrame,
) -> u16 {
    if intent == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
        return 0;
    }
    let active_frame_span = match intact_frame {
        MassSpecSequenceFrame::Mature => chain_dto
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.mature_span),
        MassSpecSequenceFrame::Expressed => None,
    };
    crate::chain_eval::outcomes::ResolvedDisulfideState::from_surface_in_mature_span(
        chain_dto.surface_audit.as_ref(),
        active_frame_span,
    )
    .structural_intra_pairs_count
}

fn evaluate_valid_chain_mass_spec(
    ms_q: &ConstructMassSpecQuery,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    expressed: &[Residue],
    chain_dto: &ChainViabilityDto,
    oligomer_copies: u8,
    oligomer_source: Option<String>,
    variants_for_chain: &[String],
) -> ChainMassSpecReportDto {
    let cofactors = resolve_chain_native_cofactors(&ms_q.cofactors, chain_dto);
    let mature_opt = extract_mature_slice(expressed, chain_dto);
    let has_n_cleavage = chain_dto
        .cleavage_profile
        .as_ref()
        .is_some_and(|cp| cp.cleavage_pos.is_some());

    let (primary_intact_res, mut intact_frame, allow_met1) = match mature_opt {
        Some(mature) => (mature, MassSpecSequenceFrame::Mature, !has_n_cleavage),
        None => (expressed, MassSpecSequenceFrame::Expressed, true),
    };

    let build_e30_req = |allow_met1_flag: bool| MassSpecAnalysisRequest {
        observed_mass_da: ms_q.observed_mass_da,
        mass_basis: ms_q.mass_basis,
        tolerance_da: ms_q.tolerance_da,
        tolerance_ppm: ms_q.tolerance_ppm,
        allow_met1_excision: allow_met1_flag,
        oligomer_copies: Some(oligomer_copies),
        cofactors: cofactors.clone(),
        digest_protease: None,
        missed_cleavages: ms_q.missed_cleavages,
        carbamidomethyl_cys: ms_q.carbamidomethyl_cys,
        ..MassSpecAnalysisRequest::default()
    };

    let primary_native_disulfides =
        resolve_native_ms_disulfide_bonds(intent, chain_dto, intact_frame);
    let mut analysis = match analyze_mass_spec_residues_with_native_disulfides(
        primary_intact_res,
        &build_e30_req(allow_met1),
        primary_native_disulfides,
    ) {
        Ok(a) => a,
        Err(e) => {
            return ChainMassSpecReportDto {
                chain_id: chain_dto.chain_id,
                header: chain_dto.header.clone(),
                intact_frame,
                intact_frame_note: None,
                digest_frame: None,
                oligomer_source,
                analysis: None,
                skipped_reason: Some(e.to_string()),
            };
        }
    };

    let mut intact_frame_note = None;
    let expressed_native_disulfides =
        resolve_native_ms_disulfide_bonds(intent, chain_dto, MassSpecSequenceFrame::Expressed);
    if intact_frame == MassSpecSequenceFrame::Mature
        && ms_q.observed_mass_da.is_some()
        && analysis.proteoform_matches.is_empty()
        && let Ok(expressed_analysis) = analyze_mass_spec_residues_with_native_disulfides(
            expressed,
            &build_e30_req(true),
            expressed_native_disulfides,
        )
        && !expressed_analysis.proteoform_matches.is_empty()
    {
        analysis = expressed_analysis;
        intact_frame = MassSpecSequenceFrame::Expressed;
        intact_frame_note = Some(
            "Matched uncleaved expressed polypeptide rather than post-cleavage mature chain."
                .to_owned(),
        );
    }

    let mut digest_frame = None;
    if let Some(protease) = ms_q.digest_protease {
        let targets = collect_tag_junction_target_positions(chain_dto, expressed.len());
        let digest_input = VariantPanelDigestInput {
            protease,
            missed_cleavages: ms_q.missed_cleavages,
            carbamidomethyl_cys: ms_q.carbamidomethyl_cys,
            detectable_min_aa: DEFAULT_DETECTABLE_MIN_AA,
            detectable_max_aa: DEFAULT_DETECTABLE_MAX_AA,
            target_positions_1based: &targets,
            variants: variants_for_chain,
        };
        match compute_proteolytic_digest_with_isolation(expressed, &digest_input, true) {
            Ok(dig) => {
                analysis.digest = Some(dig);
                digest_frame = Some(MassSpecSequenceFrame::Expressed);
            }
            Err(e) => {
                intact_frame_note = Some(match intact_frame_note {
                    Some(prev) => format!("{prev} Digest skipped: {e}"),
                    None => format!("Digest skipped: {e}"),
                });
            }
        }
    }

    ChainMassSpecReportDto {
        chain_id: chain_dto.chain_id,
        header: chain_dto.header.clone(),
        intact_frame,
        intact_frame_note,
        digest_frame,
        oligomer_source,
        analysis: Some(analysis),
        skipped_reason: None,
    }
}

/// Builds the opt-in [`ConstructMassSpecReportDto`] for a finalized construct audit.
/// Returns `None` with zero allocations and zero compute when `query.mass_spec.is_none()`.
pub(crate) fn build_construct_mass_spec_report<S: VaultStorage>(
    query: &ConstructAuditQuery<'_>,
    prepared: &[PreparedChainState],
    report_chains: &[ChainViabilityDto],
    chain_summaries: &[ChainEvaluatedSummary],
    p3d_reader: Option<&StructureVaultReader<S>>,
) -> Option<ConstructMassSpecReportDto> {
    let ms_q = query.mass_spec.as_ref()?;
    let primary_variants: &[String] = query
        .mutations
        .or(query.batch_construct_seqs)
        .unwrap_or(&[]);

    let mut out_chains = Vec::with_capacity(report_chains.len());
    for (idx, chain_dto) in report_chains.iter().enumerate() {
        if let Some(rep_id) = chain_dto.identical_to_chain_id {
            out_chains.push(ChainMassSpecReportDto {
                chain_id: chain_dto.chain_id,
                header: chain_dto.header.clone(),
                intact_frame: MassSpecSequenceFrame::Expressed,
                intact_frame_note: None,
                digest_frame: None,
                oligomer_source: None,
                analysis: None,
                skipped_reason: Some(format!(
                    "Sequence-identical homomer copy of Chain #{rep_id}; see Chain #{rep_id} mass_spec."
                )),
            });
            continue;
        }
        let multimer_copies = 1usize
            + report_chains
                .iter()
                .filter(|c| c.identical_to_chain_id == Some(chain_dto.chain_id))
                .count();
        let p3d_cid = chain_summaries
            .get(idx)
            .and_then(|s| s.primary_template_p3d_chain_id);
        let p3d_homomer_copies = resolve_p3d_homomer_copies(p3d_reader, p3d_cid);
        let (oligomer_copies, oligomer_source) = resolve_safe_oligomer_stoichiometry(
            ms_q.oligomer_copies,
            p3d_homomer_copies,
            multimer_copies,
        );

        let Some(prep) = prepared.get(idx) else {
            continue;
        };
        let Some((_, valid)) = prep.as_valid() else {
            out_chains.push(ChainMassSpecReportDto {
                chain_id: chain_dto.chain_id,
                header: chain_dto.header.clone(),
                intact_frame: MassSpecSequenceFrame::Expressed,
                intact_frame_note: None,
                digest_frame: None,
                oligomer_source,
                analysis: None,
                skipped_reason: Some(
                    "Chain failed pre-flight sequence validation; mass-spec analysis skipped."
                        .to_owned(),
                ),
            });
            continue;
        };

        let variants_for_chain = if idx == 0 { primary_variants } else { &[] };
        out_chains.push(evaluate_valid_chain_mass_spec(
            ms_q,
            query.intent,
            &valid.expressed_chain.residues,
            chain_dto,
            oligomer_copies,
            oligomer_source,
            variants_for_chain,
        ));
    }

    if out_chains.is_empty() {
        return None;
    }

    Some(ConstructMassSpecReportDto {
        chains: out_chains,
        mass_spec_resource_uri: None,
    })
}

/// Compacts a [`ConstructMassSpecReportDto`] in-place for [`crate::dto::AuditDetailLevel::Summary`]
/// or MCP Buffer-2 inline budgets (`INV-MS-MCP-BUDGET-4`), capping `proteoform_matches` to `<= 8`
/// and stripping raw peptide rows while preserving coverage %, blind spots, protease
/// recommendations, and variant diffs.
pub fn compact_mass_spec_report_for_summary(ms: &mut ConstructMassSpecReportDto) {
    for ch in &mut ms.chains {
        let Some(ref mut analysis) = ch.analysis else {
            continue;
        };
        if analysis.proteoform_matches.len() > MAX_PROTEOFORM_MATCHES_MCP_INLINE {
            analysis
                .proteoform_matches
                .truncate(MAX_PROTEOFORM_MATCHES_MCP_INLINE);
        }
        if let Some(ref mut digest) = analysis.digest
            && !digest.peptides.is_empty()
        {
            digest.peptides.clear();
            digest.peptides_truncated = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dto::{CofactorAnnotationDto, CofactorProvenance};
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, CleavageMechanism, ElementalFormula, NativeMsCofactorKind,
    };
    use pvault_core::types::{CofactorClass, ConstructPos1, ConstructSpan1, Residue};

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn stage0_mass_spec_validation_fails_closed_on_invalid_scalars() {
        let bad_obs = ConstructMassSpecQuery {
            observed_mass_da: Some(-10.0),
            ..Default::default()
        };
        assert!(bad_obs.validate_stage0().is_err());

        let both_tol = ConstructMassSpecQuery {
            observed_mass_da: Some(10_000.0),
            tolerance_da: Some(1.0),
            tolerance_ppm: Some(20.0),
            ..Default::default()
        };
        assert!(both_tol.validate_stage0().is_err());

        let bad_oligo = ConstructMassSpecQuery {
            oligomer_copies: Some(13),
            ..Default::default()
        };
        assert!(bad_oligo.validate_stage0().is_err());
    }

    #[test]
    fn auto_inferred_oligomer_handles_zero_valid_and_ferritin_24mer_fallback() {
        // assembly1_homomer_copies == 0 (!in_assembly1) -> falls back to monomer 1x
        assert_eq!(
            resolve_safe_oligomer_stoichiometry(None, Some(0), 1),
            (1, None)
        );
        // assembly1_homomer_copies == 4 -> uses 4x from PV3DASM2
        let (k4, src4) = resolve_safe_oligomer_stoichiometry(None, Some(4), 1);
        assert_eq!(k4, 4);
        assert!(src4.expect("src").contains("PV3DASM2"));
        // Ferritin-class 24-mer (> 12) -> falls back cleanly to 1x with note, never panics/aborts!
        let (k24, src24) = resolve_safe_oligomer_stoichiometry(None, Some(24), 1);
        assert_eq!(k24, 1);
        assert!(src24.expect("src").contains("24x exceeds"));
        // 16-copy homomer FASTA (> 12) -> falls back cleanly to 1x with note
        let (k16, src16) = resolve_safe_oligomer_stoichiometry(None, None, 16);
        assert_eq!(k16, 1);
        assert!(src16.expect("src").contains("16x exceeds"));
    }

    #[test]
    fn auto_inferred_cofactors_deduplicate_and_filter_vetted_holo() {
        let mut dto = ChainViabilityDto::new_stub(
            1,
            None,
            "cof_test".to_owned(),
            50,
            crate::dto::EvidenceCoverageDto::default(),
        );
        dto.cofactors = vec![
            CofactorAnnotationDto::new(
                "ZN",
                CofactorClass::ProstheticMetalOrRedox,
                CofactorProvenance::PdbHolo,
                true,
            ),
            CofactorAnnotationDto::new(
                "ZN",
                CofactorClass::ProstheticMetalOrRedox,
                CofactorProvenance::PdbHolo,
                true,
            ),
            CofactorAnnotationDto::new(
                "HEM",
                CofactorClass::ProstheticMetalOrRedox,
                CofactorProvenance::PdbHolo,
                true,
            ),
        ];
        let resolved = resolve_chain_native_cofactors(&[], &dto);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].kind, NativeMsCofactorKind::Zn);
        assert_eq!(resolved[1].kind, NativeMsCofactorKind::HemeB);
    }

    #[test]
    fn dual_frame_mature_fallback_and_batch_variant_fault_isolation() {
        // Expressed = N-term His6-TEV (19 aa) + Ubiquitin (76 aa)
        let tag = "MGSSHHHHHHSSGENLYFQ";
        let cargo = "SMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
        let expressed_str = format!("{tag}{cargo}");
        let expressed = parse_res(&expressed_str);
        let expressed_avg = ElementalFormula::from_residues(&expressed)
            .expect("exp")
            .average_mass_da();

        let mut dto = ChainViabilityDto::new_stub(
            1,
            None,
            "tagged_ubiq".to_owned(),
            expressed.len(),
            crate::dto::EvidenceCoverageDto::default(),
        );
        dto.cleavage_profile = Some(CleavageMatureProfileDto {
            cleavage_pos: ConstructPos1::new(19),
            n_cleavage_mechanism: CleavageMechanism::EngineeredTagProtease {
                protease: pvault_core::biophysics::EngineeredProteaseKind::Tev,
                p1_prime_blocked: false,
            },
            mature_span: ConstructSpan1::from_raw_1based(20, 96),
            ..Default::default()
        });

        let ms_q = ConstructMassSpecQuery {
            observed_mass_da: Some(expressed_avg),
            digest_protease: Some(DigestProteaseKind::Trypsin),
            ..Default::default()
        };
        let variants = vec!["good_iso=I23L".to_owned(), "bad_entry=INVALID".to_owned()];
        let ch_rep = evaluate_valid_chain_mass_spec(
            &ms_q,
            pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
            &expressed,
            &dto,
            1,
            None,
            &variants,
        );
        // Mature had 0 matches for full expressed mass -> fell back cleanly to Expressed!
        assert_eq!(ch_rep.intact_frame, MassSpecSequenceFrame::Expressed);
        assert!(ch_rep.intact_frame_note.is_some());
        assert_eq!(ch_rep.digest_frame, Some(MassSpecSequenceFrame::Expressed));
        let analysis = ch_rep.analysis.expect("analysis");
        assert!(!analysis.proteoform_matches.is_empty());
        let dig = analysis.digest.expect("digest");
        assert_eq!(dig.seq_len, expressed.len());
        // Valid sibling variant succeeded while invalid batch variant was isolated into skipped_variants!
        assert_eq!(dig.variant_diffs.len(), 1);
        assert_eq!(dig.skipped_variants.len(), 1);
    }
}
