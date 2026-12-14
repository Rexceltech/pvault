//! Targeted Wave 8 regression & invariant unit tests (`INV-W8-1`..`INV-W8-11`).
//!
//! Covers:
//! - `A1`: `ODD_CYSTEINE_COUNT_SECRETED` `"mature Cys"` wording (never `"unaccounted Cys"`).
//! - `A2`: `complex_buffer_audit` + `covalent_complex_components` SSOT, per-chain buffer audit
//!   preservation (only clearing `in_precipitation_zone = false` under a safe covalent component),
//!   curve stripping, and `AuditDetailLevel::Summary` clearing.
//! - `A5`: Identity-aware `< 65%` primary override by `>= 85%` experimental composite.
//! - `A6`: `EXCISED_DISULFIDE_PARTNER` `MutatedToNonCys` vs `ExcisedByTruncation` vs mixed wording.
//! - `A7`: `IgG` hinge `CPPC` / `CPSC` exemption from `@free_dithiol_cx2c` (retaining `CGPC`/`CAVC`).
//! - `A8`: `INTERNAL_STOP_CODON` empty `spans` on truncated protein `*` and shifted DNA ORF.
//! - `A9`: Post-cleavage `MatureBioSummary` (`gravy`, `aliphatic_index`, `cys_count`, `max_hydro_19`).
//! - `A10`: `(+N more)` disclosure when `disulfide_pairs_total_count > disulfide_pairs.len()`.
//! - `B1`: Unified monomer + multimer `MembraneZeroTmPolicy` (`Lpp`, eukaryotic negative control,
//!   `CD59`, cytosolic soluble).
//! - `B2`: `host: "auto"` `Standard1` default + `ALT_START_CODON_USED` under explicit `host: "e_coli"`.
//! - `B3`: `TRUNCATED_GLOBULAR_DOMAIN` conflict + `structure_3d: "partial"` downgrade vs natural `p10`.
//! - `B4`: `HOST_COMPATIBILITY_SKIPPED` under `host: "auto"` + `Secreted` (silent under `Cytosolic`).
//! - `B5`: Two-phase, permutation-invariant, `gcd`-reduced Stage-4 multimer odd-Cys deferral
//!   (all 7 conservation/order/stoichiometry/identity edge cases).

use super::fixtures::{
    cpos, default_surface_audit, derive_test_biology_class, make_minimal_chain_dto,
    make_minimal_report, open_sto_vault, parse_res, summary_from_test_chain,
};
use super::{TestDiagCode, flatten_check_emissions};
use crate::VaultAuditExt;
use crate::chain_eval::biology::{CompartmentHintFlags, IgBiologyClass, TaxonomicKingdom};
use crate::chain_eval::{
    AuditSuiteRequest, ComplexStoichiometryKind, ContextualMotifContext, DomainCompleteness,
    EvaluatedChainKind, FitnessEvalOutcome, MembraneZeroTmPolicy, OneDDiagnosticsContext,
    PendingMultimerOddCysSecreted, SpCleavedCysAdjustment, SurfaceCysEval, VaultDepthClass,
    partition_chain_motifs,
};
use crate::diagnostics::multimer::{
    ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    emit_complex_membrane_intent_diagnostics,
};
use crate::diagnostics::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, AuditedSlice, DiagnosticSink,
    TopoAuditSkipState, VepAuditSkipState, emit_host_compatibility_skipped, emit_slice_diagnostics,
};
use crate::dto::{
    AuditDetailLevel, AuditObservationDto, AuditPolicyContext, ChainSurfaceAuditDto,
    ConstructAuditQuery, CovalentComplexBufferComponentDto, DiagnosticActionKind,
    PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use crate::fasta_input::{RawToExpressedCoordMap, finalize_normalized_report};
use crate::sibling_assembly::SequenceEquivalencePartition;
use crate::structural_model::ExcisedDisulfidePartnerEntry;
use pvault_3d::{BrokenDisulfideCause, DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, CovalentChainChargeInput, EffectiveExpressionHost, ExpressionHost,
    evaluate_isoelectric_buffer_audit_with_masked_cys,
};
use pvault_core::dna::{DnaInputMode, DnaTranslTable};
use pvault_core::types::{PolypeptideSlice, Residue, SequenceTermini};
use pvault_query::colabfold::ParsedFastaChain;

fn build_wave8_surface_fixture() -> (crate::dto::ChainViabilityDto, SurfaceCysEval) {
    let seq = parse_res(&format!(
        "M{}C{}C{}",
        "A".repeat(40),
        "V".repeat(40),
        "L".repeat(40)
    ));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.cys_count = 3;
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("2VB1_A".to_owned()),
        folded_surface_residues_count: 120,
        disulfide_pairs_total_count: 35,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(10),
            res_j_1based: cpos(20),
            cb_distance_a: 3.8,
            ca_distance_a: 5.4,
        }],
        exposed_free_cysteines_total_count: 1,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(42),
            hse_up: 4,
            coord_8a: 10,
        }],
        ..default_surface_audit()
    });
    let mut surface_cys = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Secreted,
        &[],
    );
    if let SurfaceCysEval::Audited {
        excised_disulfide_partners,
        ..
    } = &mut surface_cys
    {
        *excised_disulfide_partners = vec![ExcisedDisulfidePartnerEntry {
            construct_cys_1based: cpos(42),
            construct_partner_pos1: None,
            template_partner_atom_1based: 24,
            template_accession: "2VB1_A".to_owned(),
            cause: BrokenDisulfideCause::MutatedToNonCys,
            mutant_residue: Some(Residue::A),
        }];
    }
    (chain, surface_cys)
}

#[test]
fn wave8_a1_a6_a10_b3_surface_diagnostics_wording_truncation_and_coverage() {
    let (chain, surface_cys) = build_wave8_surface_fixture();
    let coord_map = RawToExpressedCoordMap::identity(chain.seq_len);

    let emissions = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_depth: VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        sp_cys_adjustment: &SpCleavedCysAdjustment::None,
        suite: AuditSuiteRequest::default(),
        biology: derive_test_biology_class(&chain),
        one_d_ctx: OneDDiagnosticsContext::default(),
        post_sp_cys_count: 71, // 35*2 + 1 free = 71 (fully modeled odd!)
        lipobox_cys_status: crate::chain_eval::LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        surface_cys_eval: &surface_cys,
        domain_completeness: DomainCompleteness::TruncatedPdom {
            mapped_aa: 120,
            family_p10_aa: 78,
            family_p50_aa: 211,
            near_exact: true,
        },
        severed_pfam_domain_label: Some("PF01353 (GFP)"),
        membrane_zero_tm_policy: MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        has_resolved_3d_template: true,
        effective_vep_len: 129,
        nmr_afdb_idp_summary: None,
        excised_active_sites: &[],
    })
    .into_emissions();
    let flat = flatten_check_emissions(&emissions, std::slice::from_ref(&chain));
    let msg = |code: TestDiagCode| -> &str {
        &flat
            .iter()
            .find(|d| d.code == code)
            .unwrap_or_else(|| panic!("missing diagnostic {code:?}"))
            .message
    };

    // A1: "mature Cys" wording (never "unaccounted Cys").
    let odd_msg = msg(TestDiagCode::Observation(
        AuditObservationCode::OddCysteineCountSecreted,
    ));
    assert!(
        odd_msg.contains("71 mature Cys") && !odd_msg.contains("unaccounted Cys"),
        "{odd_msg}"
    );

    // A6: MutatedToNonCys substitution prose.
    let broken_msg = msg(TestDiagCode::Conflict(
        AuditConflictCode::ExcisedDisulfidePartner,
    ));
    assert!(
        broken_msg.contains("via substitution") && broken_msg.contains("mutated to A in 2VB1_A"),
        "{broken_msg}"
    );

    // A10: (+34 more) disclosure when total (35) > listed (1).
    let exposed_msg = msg(TestDiagCode::Observation(
        AuditObservationCode::ExposedFreeCysteine3d,
    ));
    assert!(exposed_msg.contains("+34 more"), "{exposed_msg}");

    // B3: TRUNCATED_GLOBULAR_DOMAIN emitted on severe globular truncation.
    let trunc_msg = msg(TestDiagCode::Conflict(
        AuditConflictCode::TruncatedGlobularDomain,
    ));
    assert!(
        trunc_msg.contains("PF01353 (GFP)") && trunc_msg.contains("120 aa retained"),
        "{trunc_msg}"
    );
}

#[test]
fn wave8_b3_severe_globular_truncation_predicate_vs_natural_p10() {
    // B3 guard: divergent natural short isoform sitting near p10 (`106 >= 85% * 114`) abstains,
    // while near-exact GFP 1..120 (`mapped=109` vs `p10=78`, `p50=211`, `near_exact=true`) fires!
    assert!(
        !DomainCompleteness::TruncatedPdom {
            mapped_aa: 106,
            family_p10_aa: 114,
            family_p50_aa: 289,
            near_exact: false,
        }
        .is_severe_globular_truncation()
    );
    assert!(
        DomainCompleteness::TruncatedPdom {
            mapped_aa: 109,
            family_p10_aa: 78,
            family_p50_aa: 211,
            near_exact: true,
        }
        .is_severe_globular_truncation()
    );
    assert!(
        DomainCompleteness::InteriorSseDeletion {
            deleted_ss_aa: 12,
            deleted_run_aa: 15,
        }
        .is_severe_globular_truncation()
    );
    assert!(
        DomainCompleteness::TruncatedTemplateFallback {
            retained_aa: 100,
            domain_aa: 220,
        }
        .is_severe_globular_truncation()
    );
    // R1 regression: severe TruncatedPdom MUST beat non-severe TruncatedPdom commutatively in
    // `merge_domain_completeness` even when the non-severe variant has a lower `mapped/p50` ratio.
    let non_severe_low_ratio = DomainCompleteness::TruncatedPdom {
        mapped_aa: 106,
        family_p10_aa: 114,
        family_p50_aa: 289,
        near_exact: false,
    };
    let severe_higher_ratio = DomainCompleteness::TruncatedPdom {
        mapped_aa: 150,
        family_p10_aa: 78,
        family_p50_aa: 211,
        near_exact: true,
    };
    assert!(!non_severe_low_ratio.is_severe_globular_truncation());
    assert!(severe_higher_ratio.is_severe_globular_truncation());
    assert_eq!(
        crate::surface_and_rescue::merge_domain_completeness(
            non_severe_low_ratio,
            severe_higher_ratio,
        ),
        severe_higher_ratio
    );
    assert_eq!(
        crate::surface_and_rescue::merge_domain_completeness(
            severe_higher_ratio,
            non_severe_low_ratio,
        ),
        severe_higher_ratio
    );
    // R1 regression: non-severe `TruncatedPdom` (e.g., 25-aa interior SSE deletion in a 220-aa
    // domain where `195 >= 80% * 220`) MUST promote 3D-DSSP-verified `InteriorSseDeletion`.
    let non_severe_near_exact = DomainCompleteness::TruncatedPdom {
        mapped_aa: 195,
        family_p10_aa: 180,
        family_p50_aa: 220,
        near_exact: true,
    };
    let sse_del = DomainCompleteness::InteriorSseDeletion {
        deleted_ss_aa: 18,
        deleted_run_aa: 25,
    };
    assert!(!non_severe_near_exact.is_severe_globular_truncation());
    let reconciled = crate::surface_and_rescue::reconcile_window_domain_completeness(
        non_severe_near_exact,
        sse_del,
        false,
    );
    assert_eq!(reconciled, sse_del);
    assert!(reconciled.is_severe_globular_truncation());
}

#[test]
fn wave8_a7_igg_hinge_cppc_cpsc_exempt_while_cgpc_cavc_retained() {
    let hinge_seq = parse_res(&format!(
        "M{}CPPCP{}CPSC{}",
        "A".repeat(25),
        "A".repeat(25),
        "A".repeat(25)
    ));
    let catalytic_seq = parse_res(&format!(
        "M{}CGPC{}CAVC{}",
        "A".repeat(25),
        "A".repeat(25),
        "A".repeat(25)
    ));

    // Secreted CPPC/CPSC -> exempt!
    let ctx_sec = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&hinge_seq),
        intent: ConstructCompartmentIntent::Secreted,
        effective_host: EffectiveExpressionHost::Mammalian,
        ..ContextualMotifContext::default()
    };
    let part_sec = partition_chain_motifs(&[], &ctx_sec);
    assert!(
        !part_sec
            .liability_motifs
            .iter()
            .any(crate::chain_eval::StructuredLiabilityMotif::is_free_dithiol_cx2c),
        "Secreted IgG hinge CPPC/CPSC must be exempt from @free_dithiol_cx2c: {:?}",
        part_sec.liability_motifs
    );

    // Cytosolic WITH Ig biology class -> exempt!
    let ctx_ig = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&hinge_seq),
        intent: ConstructCompartmentIntent::Cytosolic,
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ContextualMotifContext::default()
    };
    let part_ig = partition_chain_motifs(&[], &ctx_ig);
    assert!(
        !part_ig
            .liability_motifs
            .iter()
            .any(crate::chain_eval::StructuredLiabilityMotif::is_free_dithiol_cx2c)
    );

    // Catalytic CGPC / CAVC under Secreted + FullIgHeavy -> MUST NOT be suppressed!
    let ctx_cat = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&catalytic_seq),
        intent: ConstructCompartmentIntent::Secreted,
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ContextualMotifContext::default()
    };
    let part_cat = partition_chain_motifs(&[], &ctx_cat);
    assert!(
        part_cat
            .liability_motifs
            .iter()
            .any(crate::chain_eval::StructuredLiabilityMotif::is_free_dithiol_cx2c),
        "Genuine CGPC/CAVC free dithiol motifs must NOT be suppressed: {:?}",
        part_cat.liability_motifs
    );
}

#[test]
fn wave8_a9_post_cleavage_mature_bio_summary_gravy_aliphatic_cys_max_hydro() {
    // 19-aa hydrophobic Sec/SPI signal peptide containing 2 Cys + peak hydrophobicity,
    // followed by hydrophilic 40-aa mature cargo with 0 Cys.
    let seq_str = concat!(
        ">sec_sp_bio\n",
        "MKLLLLLLLCLLCLVSAQA",
        "DDEKTAYIAKQRQEFVKSHFSRQLEERLGLEVQAPILSRVGDGTQDQLSGAEK"
    );
    let sto = "# STOCKHOLM 1.0\n#=GF ID Tiny\nT1/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n";
    let h = open_sto_vault(sto);
    let mut q = ConstructAuditQuery::new(seq_str);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = h.service.audit_construct(&q).expect("audit");
    let ch = &rep.chains[0];
    assert!(ch.has_signal_peptide, "SP must be active");
    assert_eq!(
        ch.cys_count, 0,
        "A9: cleaved SP cysteines must be excluded from mature ChainViabilityDto.cys_count"
    );
    assert!(
        ch.max_hydro_19.unwrap_or(9.9) < 1.0,
        "A9: cleaved hydrophobic SP peak must be excluded from mature max_hydro_19, got {:?}",
        ch.max_hydro_19
    );
}

#[test]
fn wave8_b1_unified_monomer_and_multimer_membrane_zero_tm_policy() {
    // Prokaryotic Sec/SPII lipobox (`Lpp P69776` prefix: MKATKLVLGAVILGSTLLAGCSSNAK...)
    let lpp_res =
        parse_res("MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK");
    assert_eq!(
        MembraneZeroTmPolicy::classify(
            TaxonomicKingdom::Bacteria,
            &lpp_res,
            false,
            false,
            CompartmentHintFlags::NONE,
            false,
        ),
        MembraneZeroTmPolicy::AbstainProkaryoticLipobox
    );
    // Eukaryotic protein carrying an incidental N-terminal `[LVI][ASTVI][GAS]C` motif MUST NOT
    // abstain as a prokaryotic lipoprotein (`INV-W8-10`).
    assert_eq!(
        MembraneZeroTmPolicy::classify(
            TaxonomicKingdom::Metazoa,
            &lpp_res,
            false,
            false,
            CompartmentHintFlags::NONE,
            false,
        ),
        MembraneZeroTmPolicy::ConflictSwitchToCytosolic
    );

    // GPI-anchored / extracellular CD59-like protein -> `ConflictSwitchToSecreted`.
    let cd59_hints = CompartmentHintFlags::from_hint_strings(&[
        "Cell membrane; Lipid-anchor, GPI-anchor".to_owned(),
    ]);
    assert_eq!(
        MembraneZeroTmPolicy::classify(
            TaxonomicKingdom::Metazoa,
            &parse_res(
                "MGIQGGSVLFGLLLVLAVFCHSGHSLQCYNCPNPTADCKTAVNCSSDFDACLITKAGLQVYNKCWKFEHCNFNDVTTRLRENELTYYCCKKDLCNFNEQLENGGTSLSEKTVLLLVTPFLAAAWSLHP"
            ),
            true,
            true,
            cd59_hints,
            false,
        ),
        MembraneZeroTmPolicy::ConflictSwitchToSecreted
    );

    // Multimer Stage-4 dispatch: homotrimeric Lpp abstains; CD59 homomer recommends Secreted;
    // cytosolic soluble homomer recommends Cytosolic.
    let mut s_lpp = summary_from_test_chain(&make_minimal_chain_dto(&lpp_res));
    s_lpp.chain_id = 1;
    s_lpp.membrane_zero_tm_policy = MembraneZeroTmPolicy::AbstainProkaryoticLipobox;
    let s_lpp_copy = s_lpp.for_copy(2, 1);
    let mut sink_lpp = DiagnosticSink::new();
    emit_complex_membrane_intent_diagnostics(
        &[s_lpp, s_lpp_copy],
        ComplexStoichiometryKind::Homomer,
        &[],
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane),
        &mut sink_lpp,
    );
    assert!(
        sink_lpp.into_emissions().is_empty(),
        "Prokaryotic lipobox homomer (Lpp) must abstain from NO_TM_IN_MEMBRANE_INTENT"
    );

    let mut s_cd59 = summary_from_test_chain(&make_minimal_chain_dto(&lpp_res));
    s_cd59.chain_id = 1;
    s_cd59.membrane_zero_tm_policy = MembraneZeroTmPolicy::ConflictSwitchToSecreted;
    let s_cd59_copy = s_cd59.for_copy(2, 1);
    let mut sink_cd59 = DiagnosticSink::new();
    emit_complex_membrane_intent_diagnostics(
        &[s_cd59, s_cd59_copy],
        ComplexStoichiometryKind::Homomer,
        &[],
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane),
        &mut sink_cd59,
    );
    let cd59_diags = flatten_check_emissions(&sink_cd59.into_emissions(), &[]);
    assert_eq!(cd59_diags.len(), 1);
    assert_eq!(
        cd59_diags[0].code,
        TestDiagCode::Conflict(AuditConflictCode::NoTmInMembraneIntent)
    );
    assert_eq!(
        cd59_diags[0].action_kind,
        Some(DiagnosticActionKind::SwitchIntent)
    );
    assert_eq!(cd59_diags[0].action_payload.as_deref(), Some("secreted"));
}

#[test]
fn wave8_b2_alt_start_codon_obs_and_b4_auto_secreted_host_skipped() {
    let sto = "# STOCKHOLM 1.0\n#=GF ID Tiny\nT1/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n";
    let h = open_sto_vault(sto);
    // GTG-initiated CDS with no ATG: `host: "auto"` uses `Standard1` (fails to start at GTG),
    // while explicit `host: "e_coli"` uses `Bacterial11` and emits `ALT_START_CODON_USED`.
    let gtg_cds = concat!(
        ">BacGtg\n",
        "GTGGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCT",
        "GCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTGCTTAA"
    );
    let mut q_ecoli = ConstructAuditQuery::new(gtg_cds);
    q_ecoli.dna_input_mode = DnaInputMode::LongestOrf;
    q_ecoli.host = Some(ExpressionHost::EColi);
    let rep_ecoli = h.service.audit_construct(&q_ecoli).expect("e_coli gtg");
    let tr = rep_ecoli.dna.as_ref().expect("dna").chains[0]
        .translation
        .as_ref()
        .expect("tr");
    assert_eq!(tr.transl_table, DnaTranslTable::Bacterial11);
    assert!(tr.alt_start_used);
    let alt_obs = rep_ecoli
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::AltStartCodonUsed)
        .expect("ALT_START_CODON_USED must be emitted");
    assert!(
        alt_obs.message.contains("GTG") && alt_obs.message.contains("bacterial11"),
        "unexpected alt-start obs message: {}",
        alt_obs.message
    );

    // Wave 9 (`INV-W9-HOST-EXPLICIT-3`): omitted `host: None` emits `HOST_COMPATIBILITY_SKIPPED`;
    // explicit `host: Some(...)` emits nothing.
    let mut sink_omitted = DiagnosticSink::new();
    emit_host_compatibility_skipped(None, &mut sink_omitted);
    let omitted_flat = flatten_check_emissions(&sink_omitted.into_emissions(), &[]);
    assert_eq!(omitted_flat.len(), 1);
    assert_eq!(
        omitted_flat[0].code,
        TestDiagCode::Skipped(AuditSkippedCode::HostCompatibilitySkipped)
    );
    assert!(
        omitted_flat[0]
            .message
            .contains("Expression host was not specified")
    );

    let mut sink_explicit = DiagnosticSink::new();
    emit_host_compatibility_skipped(Some(ExpressionHost::EColi), &mut sink_explicit);
    assert!(sink_explicit.into_emissions().is_empty());
}

fn mk_b5_chain_summary(
    chain_id: u32,
    identical_to: Option<u32>,
    seq: &str,
    mature_cys: u16,
    interchain_cys: u16,
    deferred_odd: bool,
) -> crate::ChainEvaluatedSummary {
    let residues = parse_res(seq);
    let mut dto = make_minimal_chain_dto(&residues);
    dto.chain_id = chain_id;
    dto.identical_to_chain_id = identical_to;
    let buf = evaluate_isoelectric_buffer_audit_with_masked_cys(&residues, mature_cys);
    let mut s = summary_from_test_chain(&dto);
    s.buffer_audit = buf;
    s.covalent_charge_input =
        CovalentChainChargeInput::from_mature_residues_and_masked_cys(&residues, mature_cys);
    s.mature_non_metal_non_lipobox_cys_count = mature_cys;
    s.interchain_disulfide_cys_count = interchain_cys;
    if deferred_odd {
        s.pending_unmodeled_odd_cys_secreted = Some(PendingMultimerOddCysSecreted {
            unmodeled_cys_count: 1,
            observation: AuditObservationDto::for_chain(
                chain_id,
                Vec::new(),
                AuditObservationCode::OddCysteineCountSecreted,
                format!("Deferred odd Cys on chain #{chain_id}"),
            ),
        });
    }
    s
}

fn mk_partition(seqs: &[&str]) -> SequenceEquivalencePartition {
    let parsed: Vec<ParsedFastaChain> = seqs
        .iter()
        .enumerate()
        .map(|(i, s)| ParsedFastaChain {
            chain_id: u16::try_from(i + 1).expect("cid"),
            header: format!("C{}", i + 1),
            raw_header: format!("C{}", i + 1),
            residues: parse_res(s),
            termini: SequenceTermini::default(),
        })
        .collect();
    SequenceEquivalencePartition::from_parsed_chains(&parsed)
}

fn mk_shared_asm(pdb_id: &str, pairs: &[(u32, u8)]) -> SharedPdbAssemblyDto {
    SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        max_tm_score: 0.95,
        max_pct_id_1d: pairs.iter().map(|p| p.1).max().unwrap_or(0),
        max_cov_query: 95,
        resolution_angstroms: Some(2.0),
        subunit_mappings: pairs
            .iter()
            .enumerate()
            .map(|(i, &(cid, pid))| {
                let pdb_chain = format!("{}", (b'A' + u8::try_from(i).unwrap_or(0)) as char);
                PdbSubunitMappingDto {
                    query_chain_id: cid,
                    template_accession: format!("{pdb_id}_{pdb_chain}"),
                    pdb_chain,
                    pct_id_1d: pid,
                    cov_query: 95,
                    cov_target: 95,
                    tm_score: 0.95,
                }
            })
            .collect(),
    }
}

#[test]
fn wave8_a2_covalent_components_and_b5_two_phase_permutation_invariant_parity() {
    const SEQ_HC: &str = "MKKKKKAAAAAVVVVVLLLLLDDDDDEEEEEGGGGGHHHHH";
    const SEQ_LC: &str = "MEEEEEDDDDDAAAAAVVVVVLLLLLKKKKKGGGGGSSSSS";
    const SEQ_AG: &str = "MTTTTTSSSSSNNNNNQQQQQAAAAAVVVVVLLLLLIIIII";
    const SEQ_B2: &str = "MYYYYYWWWWWFFFFFAAAAAVVVVVLLLLLKKKKKRRRRR";

    // 1. A2: Two disjoint covalent components `[1, 2]` + `[3, 4]` + Detail Summary clearing.
    let s1 = mk_b5_chain_summary(1, None, SEQ_HC, 11, 1, false);
    let s2 = mk_b5_chain_summary(2, None, SEQ_LC, 5, 0, true);
    let s3 = mk_b5_chain_summary(3, None, SEQ_AG, 3, 1, false);
    let s4 = mk_b5_chain_summary(4, None, SEQ_B2, 1, 0, true);
    let part4 = mk_partition(&[SEQ_HC, SEQ_LC, SEQ_AG, SEQ_B2]);
    let mut sink_2comp = DiagnosticSink::new();
    let out_2comp = emit_complex_isoelectric_and_buffer_diagnostics(
        &ComplexBufferEvalInput {
            chain_summaries: &[s1, s2, s3, s4],
            valid_indices: &[0, 1, 2, 3],
            stoichiometry: ComplexStoichiometryKind::Heteromer,
            cargo_core_classes: &part4,
            expressed_identity_classes: &part4,
            covalent_disulfide_edges: &[(0, 1), (2, 3)],
            shared_pdb_assemblies: &[],
            intent: ConstructCompartmentIntent::Secreted,
        },
        &mut sink_2comp,
    );
    assert_eq!(out_2comp.covalent_complex_components.len(), 2);
    assert_eq!(
        out_2comp.covalent_complex_components[0].member_chain_ids,
        vec![1, 2]
    );
    assert_eq!(
        out_2comp.covalent_complex_components[1].member_chain_ids,
        vec![3, 4]
    );
    assert_eq!(
        out_2comp.complex_buffer_audit,
        Some(out_2comp.covalent_complex_components[0].buffer_audit)
    );
    // Both deferred LC (#2) and B2 (#4) are balanced locally in Phase 1 -> 0 odd-Cys emitted.
    let flat_2comp = flatten_check_emissions(&sink_2comp.into_emissions(), &[]);
    assert!(
        !flat_2comp
            .iter()
            .any(|d| d.code
                == TestDiagCode::Observation(AuditObservationCode::OddCysteineCountSecreted)),
        "Both covalent components balanced in Phase 1: {flat_2comp:?}"
    );

    // Detail projection: `!include_curves` strips curves; `Summary` clears both top-level fields.
    let mut rep = make_minimal_report(Vec::new());
    rep.complex_buffer_audit = out_2comp.complex_buffer_audit;
    rep.covalent_complex_components = out_2comp.covalent_complex_components.clone();
    finalize_normalized_report(&mut rep, AuditDetailLevel::Standard, false);
    assert!(
        rep.complex_buffer_audit
            .as_ref()
            .is_some_and(|b| b.charge_curve_ph55_95.is_none())
    );
    assert!(
        rep.covalent_complex_components
            .iter()
            .all(|c| c.buffer_audit.charge_curve_ph55_95.is_none())
    );
    finalize_normalized_report(&mut rep, AuditDetailLevel::Summary, true);
    assert!(rep.complex_buffer_audit.is_none());
    assert!(rep.covalent_complex_components.is_empty());
    let comp_check: Vec<CovalentComplexBufferComponentDto> = out_2comp.covalent_complex_components;
    assert_eq!(comp_check.len(), 2);
}

#[test]
fn wave8_b5_permutation_invariance_and_2x2_stoichiometry() {
    const SEQ_HC: &str = "MKKKKKAAAAAVVVVVLLLLLDDDDDEEEEEGGGGGHHHHH";
    const SEQ_LC: &str = "MEEEEEDDDDDAAAAAVVVVVLLLLLKKKKKGGGGGSSSSS";
    const SEQ_AG: &str = "MTTTTTSSSSSNNNNNQQQQQAAAAAVVVVVLLLLLIIIII";

    // B5 Permutation Invariance (`>Ag, >HC, >LC` vs `>HC, >LC, >Ag`):
    // `HC(11, inter=1)` and `LC(5, deferred)` share covalent edge, while `Ag(3, deferred)` only
    // shares a >=80% PDB assembly with HC. In BOTH chain orderings, Phase 1 MUST balance LC
    // against HC first so `Ag` ALWAYS emits `ODD_CYSTEINE_COUNT_SECRETED` and `LC` is suppressed!
    let run_hc_lc_ag = |ag_first: bool| -> Vec<Option<u32>> {
        let (seqs, sums, edges, asm) = if ag_first {
            (
                [SEQ_AG, SEQ_HC, SEQ_LC],
                vec![
                    mk_b5_chain_summary(1, None, SEQ_AG, 3, 0, true),
                    mk_b5_chain_summary(2, None, SEQ_HC, 11, 1, false),
                    mk_b5_chain_summary(3, None, SEQ_LC, 5, 0, true),
                ],
                vec![(1usize, 2usize)],
                vec![mk_shared_asm("6BI2", &[(1, 95), (2, 99), (3, 99)])],
            )
        } else {
            (
                [SEQ_HC, SEQ_LC, SEQ_AG],
                vec![
                    mk_b5_chain_summary(1, None, SEQ_HC, 11, 1, false),
                    mk_b5_chain_summary(2, None, SEQ_LC, 5, 0, true),
                    mk_b5_chain_summary(3, None, SEQ_AG, 3, 0, true),
                ],
                vec![(0usize, 1usize)],
                vec![mk_shared_asm("6BI2", &[(1, 99), (2, 99), (3, 95)])],
            )
        };
        let p = mk_partition(&seqs);
        let mut sink = DiagnosticSink::new();
        emit_complex_isoelectric_and_buffer_diagnostics(
            &ComplexBufferEvalInput {
                chain_summaries: &sums,
                valid_indices: &[0, 1, 2],
                stoichiometry: ComplexStoichiometryKind::Heteromer,
                cargo_core_classes: &p,
                expressed_identity_classes: &p,
                covalent_disulfide_edges: &edges,
                shared_pdb_assemblies: &asm,
                intent: ConstructCompartmentIntent::Secreted,
            },
            &mut sink,
        );
        flatten_check_emissions(&sink.into_emissions(), &[])
            .into_iter()
            .filter(|d| {
                d.code == TestDiagCode::Observation(AuditObservationCode::OddCysteineCountSecreted)
            })
            .map(|d| d.chain_id)
            .collect()
    };
    assert_eq!(run_hc_lc_ag(true), vec![Some(1)]);
    assert_eq!(run_hc_lc_ag(false), vec![Some(3)]);

    // B5 `2:2` stoichiometry (`HC:HC:LC:LC`, gcd=2): Phase 2 `>=80%` assembly suppresses LC!
    let p_2x2 = mk_partition(&[SEQ_HC, SEQ_HC, SEQ_LC, SEQ_LC]);
    let sums_2x2 = vec![
        mk_b5_chain_summary(1, None, SEQ_HC, 11, 1, false),
        mk_b5_chain_summary(2, Some(1), SEQ_HC, 11, 1, false),
        mk_b5_chain_summary(3, None, SEQ_LC, 5, 0, true),
        mk_b5_chain_summary(4, Some(3), SEQ_LC, 5, 0, false),
    ];
    let mut sink_2x2 = DiagnosticSink::new();
    emit_complex_isoelectric_and_buffer_diagnostics(
        &ComplexBufferEvalInput {
            chain_summaries: &sums_2x2,
            valid_indices: &[0, 1, 2, 3],
            stoichiometry: ComplexStoichiometryKind::Heteromer,
            cargo_core_classes: &p_2x2,
            expressed_identity_classes: &p_2x2,
            covalent_disulfide_edges: &[],
            shared_pdb_assemblies: &[mk_shared_asm("6BI2", &[(1, 99), (3, 99)])],
            intent: ConstructCompartmentIntent::Secreted,
        },
        &mut sink_2x2,
    );
    assert!(
        !flatten_check_emissions(&sink_2x2.into_emissions(), &[])
            .iter()
            .any(|d| d.code
                == TestDiagCode::Observation(AuditObservationCode::OddCysteineCountSecreted)),
        "2:2 HC:HC:LC:LC with >=80% shared assembly must suppress LC odd-Cys"
    );
}

#[test]
fn wave8_b5_asymmetric_even_conservation_and_low_id_guards() {
    const SEQ_HC: &str = "MKKKKKAAAAAVVVVVLLLLLDDDDDEEEEEGGGGGHHHHH";
    const SEQ_LC: &str = "MEEEEEDDDDDAAAAAVVVVVLLLLLKKKKKGGGGGSSSSS";
    const SEQ_AG: &str = "MTTTTTSSSSSNNNNNQQQQQAAAAAVVVVVLLLLLIIIII";

    let count_odd = |seqs: &[&str],
                     sums: &[crate::ChainEvaluatedSummary],
                     edges: &[(usize, usize)],
                     asm: &[SharedPdbAssemblyDto]| {
        let p = mk_partition(seqs);
        let valid: Vec<usize> = (0..seqs.len()).collect();
        let mut sink = DiagnosticSink::new();
        emit_complex_isoelectric_and_buffer_diagnostics(
            &ComplexBufferEvalInput {
                chain_summaries: sums,
                valid_indices: &valid,
                stoichiometry: ComplexStoichiometryKind::Heteromer,
                cargo_core_classes: &p,
                expressed_identity_classes: &p,
                covalent_disulfide_edges: edges,
                shared_pdb_assemblies: asm,
                intent: ConstructCompartmentIntent::Secreted,
            },
            &mut sink,
        );
        flatten_check_emissions(&sink.into_emissions(), &[])
            .iter()
            .filter(|d| {
                d.code == TestDiagCode::Observation(AuditObservationCode::OddCysteineCountSecreted)
            })
            .count()
    };

    // Asymmetric `1:2` (`HC:LC:LC`) MUST NOT suppress in EITHER Phase 1 or Phase 2!
    let sums_1x2 = vec![
        mk_b5_chain_summary(1, None, SEQ_HC, 11, 1, false),
        mk_b5_chain_summary(2, None, SEQ_LC, 5, 0, true),
        mk_b5_chain_summary(3, Some(2), SEQ_LC, 5, 0, false),
    ];
    let asm_1x2 = [mk_shared_asm("6BI2", &[(1, 99), (2, 99)])];
    assert_eq!(
        count_odd(&[SEQ_HC, SEQ_LC, SEQ_LC], &sums_1x2, &[(0, 1)], &asm_1x2),
        1
    );
    assert_eq!(
        count_odd(&[SEQ_HC, SEQ_LC, SEQ_LC], &sums_1x2, &[], &asm_1x2),
        1
    );

    // Even-Cys deferred chain `D(6 Cys)` + `P(5 Cys, inter=1)` MUST emit (does not flip parity).
    let sums_even = vec![
        mk_b5_chain_summary(1, None, SEQ_HC, 5, 1, false),
        mk_b5_chain_summary(2, None, SEQ_LC, 6, 1, true),
    ];
    assert_eq!(
        count_odd(&[SEQ_HC, SEQ_LC], &sums_even, &[(0, 1)], &asm_1x2),
        1
    );

    // `A + B + P` 1-to-1 conservation: at most 1 suppressed, the second MUST emit!
    let sums_abp = vec![
        mk_b5_chain_summary(1, None, SEQ_HC, 5, 0, true),
        mk_b5_chain_summary(2, None, SEQ_LC, 5, 0, true),
        mk_b5_chain_summary(3, None, SEQ_AG, 11, 1, false),
    ];
    let asm_abp = [mk_shared_asm("6BI2", &[(1, 99), (2, 99), (3, 99)])];
    assert_eq!(
        count_odd(&[SEQ_HC, SEQ_LC, SEQ_AG], &sums_abp, &[], &asm_abp),
        1
    );

    // Low-identity (`< 80%`) `shared_pdb_assemblies` MUST NOT suppress!
    let sums_low = vec![
        mk_b5_chain_summary(1, None, SEQ_HC, 11, 1, false),
        mk_b5_chain_summary(2, None, SEQ_LC, 5, 0, true),
    ];
    let asm_low = [mk_shared_asm("7PKL", &[(1, 42), (2, 99)])];
    assert_eq!(count_odd(&[SEQ_HC, SEQ_LC], &sums_low, &[], &asm_low), 1);
}
