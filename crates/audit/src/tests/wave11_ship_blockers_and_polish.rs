//! Wave 11 Ship-Blockers & Polish Deterministic `proptest` Suites and Targeted Regressions
//! (`INV-W11-EMIT-DNA-FAILCLOSED-1` through `INV-W11-EXACT-MEMBER-CLUSTER-PARITY-10`).

use super::fixtures::{
    CANONICAL_EGFP, TestVaultBuilder, assert_coherent, assert_has_code, assert_no_code,
    audit_fasta, audit_with_intent, build_synthetic_precomputed_3d, cpos, cspan, default_motif_ctx,
    parse_res, test_stub_chain,
};
use crate::audit_ledger::{
    ApoPredictedCofactorAuthority, AuditCheckModality, AuditCheckStatus, AuditScope,
    EpistemicLedgerContext, TemplateCaveatKind, finalize_epistemic_ledger,
};
use crate::chain_eval::biology::{
    PredictedSpClampOutcome, apply_predicted_sp_clamp_to_topology, evaluate_predicted_sp_clamp,
};
use crate::chain_eval::motifs::{
    ContextualMotifContext, StructuredLiabilityMotif, partition_chain_motifs,
};
use crate::chain_eval::pvtopo::{
    PvTopoSpineCache, SP_HARD_CONFLICT_MIN_POSTERIOR, validated_sec_spi_cleavage_end,
};
use crate::chain_eval::{
    FitnessVerdict, SingleConstructGuardReconcileInput,
    reconcile_single_construct_structural_guards_core,
};
use crate::diagnostics::{UnscoredNtermLeaderKind, format_pvtopo_non_sec_spi_message};
use crate::dto::{
    CofactorAnnotationDto, CofactorProvenance, ConstructAuditQuery, ConstructAuditReportDto,
    ConstructNoveltyStatus, DnaEmitMode, PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use crate::linkers_orthologs::LabeledDomainSpan;
use crate::multimer::{
    MonomerAssemblyOutcome, PdbNoveltyEvaluation, reconcile_post_stage2_novelty,
};
use crate::structural_model::{
    Domain3dModality, DomainResidueMap, DomainTopologySpan, ProjectedDomain3d,
};
use crate::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, ChainEvaluatedSummary,
    ComplexStoichiometryKind, SevereGlobularTruncationSummary, VaultAuditExt,
    validate_audit_request_stage0,
};
use proptest::prelude::*;
use pvault_core::biophysics::pvtopo::{
    CrfState, ModalityRegime, PVTOPO_NUM_CRF_STATES, PvTopoPrediction, PvTopoSortingSignal,
    TopoProteinClass, TopoSortingKind,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ExpressionHost, MembraneNTermTopology, SolubleCoreCropDto,
    TagTerminus, TerminalTagKind, TopologySpanDto, TopologySpanKind, compute_soluble_core_crop,
};
use pvault_core::dna::{DnaInputMode, DnaTranslTable, ProkaryoticAltStartCodon};
use pvault_core::epistasis::{
    ConstructFitnessSummary, DISULFIDE_BREAK_MAX_COMPOSITE_NATS, EffectClassStructuralGuards,
    FitnessSource, MutationalEffectClass, MutationalEffectClassInput, PerResidue3dSiteTrack,
    Residue3dSiteEntry, Site1dFlags,
};
use pvault_core::types::{
    CofactorClass, Construct, ConstructSpan1, PolypeptideSlice, Residue, StructureSource,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

fn mk_tm(start: u16, end: u16) -> TopologySpanDto {
    TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(start, end),
        peak_score: 2.5,
        provenance: None,
        heptad_stutters: None,
    }
}

fn make_mock_pvtopo_sec_spi(len: usize, cleavage_end0: u16, p_sec_spi: f32) -> PvTopoPrediction {
    let mut state_path = vec![CrfState::Inside; len];
    let end = usize::from(cleavage_end0).min(len);
    for st in &mut state_path[..end] {
        *st = CrfState::SecSpi;
    }
    let mut state_posteriors = vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; len];
    for (i, row) in state_posteriors.iter_mut().enumerate() {
        if i < end {
            row[CrfState::SecSpi.index()] = p_sec_spi;
            row[CrfState::Inside.index()] = if p_sec_spi.is_finite() {
                (1.0 - p_sec_spi).clamp(0.0, 1.0)
            } else {
                0.0
            };
        } else {
            row[CrfState::Inside.index()] = 0.95;
        }
    }
    PvTopoPrediction {
        primary_class: TopoProteinClass::SecSpi,
        sorting_signal: Some(PvTopoSortingSignal {
            kind: TopoSortingKind::SecSpi,
            cleavage_end0,
        }),
        cleavage_end0: Some(cleavage_end0),
        alpha_tm_spans: Vec::new(),
        beta_omp_spans: Vec::new(),
        state_path,
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        state_posteriors,
        cs_posteriors: Vec::new(),
        emissions: Vec::new(),
        class_posteriors: [0.0f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dOnly,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: p_sec_spi,
    }
}

// =============================================================================
// 1. Four New Deterministic `proptest` Suites (Plan Section 5.1)
// =============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Wave 11 Suite 1 (`INV-W11-EMIT-DNA-FAILCLOSED-1`): `emit_dna=true` combined with
    /// `mutations` or `construct_seqs` MUST fail closed pre-execution across arbitrary valid
    /// parents, mutations, sequences, intents, and hosts (never returning `Ok` with WT DNA).
    #[test]
    fn prop_wave11_emit_dna_batch_fail_closed(
        use_mutations in any::<bool>(),
        parent_acc in prop_oneof![Just("P00698"), Just("P42212"), Just("P04637"), Just("P68871")],
        pos in 2u16..=80u16,
        intent_idx in 0u8..3u8,
        host_idx in 0u8..5u8,
        batch_count in 1usize..=4usize,
    ) {
        let intent = match intent_idx {
            0 => ConstructCompartmentIntent::Cytosolic,
            1 => ConstructCompartmentIntent::Secreted,
            _ => ConstructCompartmentIntent::Membrane,
        };
        let host = match host_idx {
            0 => Some(ExpressionHost::EColi),
            1 => Some(ExpressionHost::Mammalian),
            2 => Some(ExpressionHost::Yeast),
            3 => Some(ExpressionHost::Insect),
            _ => None,
        };
        let muts: Vec<String> = (0..batch_count)
            .map(|i| format!("v{i}=A{}G", pos + u16::try_from(i).unwrap_or(0)))
            .collect();
        let seqs: Vec<String> = (0..batch_count)
            .map(|i| format!(">v{i}\nMSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGK"))
            .collect();

        let mut q = ConstructAuditQuery::new("");
        q.parent = Some(parent_acc);
        q.intent = intent;
        q.host = host;
        q.emit_dna = DnaEmitMode::from_bool(true);
        if use_mutations {
            q.mutations = Some(&muts);
        } else {
            q.batch_construct_seqs = Some(&seqs);
        }
        let err = validate_audit_request_stage0(&q)
            .expect_err("emit_dna=true + mutations/construct_seqs must fail closed");
        let msg = err.to_string();
        prop_assert!(
            msg.contains("emit_dna") && msg.contains("INV-W11-EMIT-DNA-FAILCLOSED-1"),
            "missing actionable emit_dna diagnostic in: {msg}"
        );
    }

    /// Wave 11 Suite 2 (`INV-W11-SP-POSTERIOR-SSOT-2`):
    /// (a) `PVTOPO01` `SecSpi` predictions with calibrated `p_sec_spi < 0.50` NEVER activate
    ///     `cleavage_end0` or `has_sec_spi()`.
    /// (b) `evaluate_predicted_sp_clamp` + `apply_predicted_sp_clamp_to_topology` enforce
    ///     `sp_len >= 15` relative to `sp_start1` and keep `signal_peptide_cleavage_pos` and
    ///     `topology_spans[SignalPeptide]` in exact lockstep for both leading and behind-tag SPs.
    #[test]
    fn prop_wave11_sp_posterior_gate_and_span_ssot(
        tag_len in 0u16..=35u16,
        raw_sp_len in 5u16..=40u16,
        dom_offset in 0u16..=45u16,
        p_sec_spi_bps in 0u16..=1000u16,
    ) {
        let p_sec_spi = f32::from(p_sec_spi_bps) / 1000.0;
        let pred = make_mock_pvtopo_sec_spi(120, raw_sp_len.max(1), p_sec_spi);
        let gated = validated_sec_spi_cleavage_end(&pred);
        let cache = PvTopoSpineCache::from_cargo_prediction(&pred, tag_len, 120 + usize::from(tag_len), None);
        if p_sec_spi < SP_HARD_CONFLICT_MIN_POSTERIOR {
            prop_assert_eq!(gated, None);
            prop_assert!(!cache.has_sec_spi());
            prop_assert_eq!(cache.cleavage_end0, None);
        } else {
            prop_assert_eq!(gated, Some(raw_sp_len.max(1)));
            prop_assert!(cache.has_sec_spi());
            prop_assert_eq!(cache.cleavage_end0, Some(raw_sp_len.max(1) + tag_len));
        }

        let sp_start1 = tag_len.saturating_add(1);
        let raw_end = sp_start1.saturating_add(raw_sp_len.saturating_sub(1));
        let seq_len = raw_end.saturating_add(120);
        let dom_start = sp_start1.saturating_add(dom_offset);
        let pdom = [LabeledDomainSpan {
            span: cspan(dom_start, seq_len.saturating_sub(5)),
            family_name: Some("PF_TEST".to_owned()),
            canonical_len_bounds: None,
        }];
        let outcome = evaluate_predicted_sp_clamp(sp_start1, cpos(raw_end), seq_len, &pdom, &[]);
        let seq = vec![Residue::A; usize::from(seq_len)];
        let mut topo = SolubleCoreCropDto {
            signal_peptide_cleavage_pos: Some(cpos(raw_end)),
            topology_spans: vec![TopologySpanDto {
                kind: TopologySpanKind::SignalPeptide,
                span: cspan(sp_start1, raw_end),
                peak_score: f32::from(raw_sp_len),
                provenance: None,
                heptad_stutters: None,
            }],
            ..compute_soluble_core_crop(PolypeptideSlice::full_length(&seq))
        };
        apply_predicted_sp_clamp_to_topology(&mut topo, outcome, PolypeptideSlice::full_length(&seq));

        let sp_topo = topo
            .topology_spans
            .iter()
            .find(|s| s.kind == TopologySpanKind::SignalPeptide);
        match outcome {
            PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
                prop_assert_eq!(topo.signal_peptide_cleavage_pos, None);
                prop_assert!(sp_topo.is_none());
            }
            PredictedSpClampOutcome::Clamped { new_cleavage_pos, .. } => {
                prop_assert_eq!(topo.signal_peptide_cleavage_pos, Some(new_cleavage_pos));
                let sp = sp_topo.expect("clamped SP span present");
                prop_assert_eq!(sp.span.start_1based(), sp_start1);
                prop_assert_eq!(sp.span.end_1based(), new_cleavage_pos.get());
                prop_assert!(sp.span.len() >= 15);
            }
            PredictedSpClampOutcome::Unchanged => {
                prop_assert_eq!(topo.signal_peptide_cleavage_pos, Some(cpos(raw_end)));
                let sp = sp_topo.expect("unchanged SP span present");
                prop_assert_eq!(sp.span.end_1based(), raw_end);
                prop_assert!(sp.span.len() >= 15);
            }
        }
    }

    /// Wave 11 Suite 3 (`INV-W11-DNA-5P-TRUNC-3`): Across arbitrary coding DNA lengths and
    /// 5'-upstream leaders (with optional in-frame `GTG`/`TTG` at bp `1..=9`), discarding
    /// `>= 30 bp` and `>= 10%` of `input_dna_bp >= 90` ALWAYS triggers
    /// `is_partial_frameshift_or_flank_risk` and emits `PARTIAL_DNA_ORF_COVERAGE` (mentioning
    /// skipped prokaryotic alt-start + `host="e_coli"` under `Standard1`).
    #[test]
    fn prop_wave11_dna_5p_truncation_and_alt_start(
        upstream_codons in 0usize..=40usize,
        orf_codons in 30usize..=140usize,
        alt_kind in 0u8..3u8,
        use_bacterial11 in any::<bool>(),
    ) {
        // Non-ATG, non-stop coding codons: GCT (Ala), GGC (Gly), CTG (Leu), ACC (Thr).
        let safe_codons = ["GCT", "GGC", "CTG", "ACC"];
        let mut dna = String::with_capacity((upstream_codons + orf_codons + 2) * 3);
        if upstream_codons > 0 {
            let lead = match alt_kind {
                1 => "GTG",
                2 => "TTG",
                _ => "GCT",
            };
            dna.push_str(lead);
            for i in 1..upstream_codons {
                dna.push_str(safe_codons[i % safe_codons.len()]);
            }
        }
        dna.push_str("ATG");
        for i in 0..orf_codons {
            dna.push_str(safe_codons[(i + 1) % safe_codons.len()]);
        }
        dna.push_str("TAA");

        let table = if use_bacterial11 {
            DnaTranslTable::Bacterial11
        } else {
            DnaTranslTable::Standard1
        };
        let tr = pvault_core::dna::translate_longest_orf(dna.as_bytes(), table)
            .expect("valid coding ORF translates");
        let cov = tr.orf_coverage();
        let total_bp = u32::try_from(dna.len()).unwrap_or(u32::MAX);
        let expected_upstream_bp = if use_bacterial11 && alt_kind > 0 && upstream_codons > 0 {
            0u32
        } else {
            u32::try_from(upstream_codons * 3).unwrap_or(u32::MAX)
        };
        prop_assert_eq!(cov.upstream_5p_bp, expected_upstream_bp);
        if total_bp >= 90
            && expected_upstream_bp >= 30
            && u64::from(expected_upstream_bp) * 100 >= u64::from(total_bp) * 10
        {
            prop_assert!(cov.has_significant_5p_truncation());
            prop_assert!(cov.is_partial_frameshift_or_flank_risk());
            if !use_bacterial11 && alt_kind > 0 {
                let alt = tr
                    .skipped_prokaryotic_alt_start
                    .expect("Standard1 must detect uninterrupted in-frame GTG/TTG at bp 1");
                prop_assert_eq!(alt.bp1, 1);
                prop_assert_eq!(
                    alt.codon,
                    if alt_kind == 1 {
                        ProkaryoticAltStartCodon::Gtg
                    } else {
                        ProkaryoticAltStartCodon::Ttg
                    }
                );
            }
        }
    }

    /// Wave 11 Suite 4 (`INV-W11-TM-NGLYC-TOPOLOGY-7` + `INV-W11-DISCORDANT-3D-STABILIZING-8`):
    /// (a) Known TM topology excludes 100% of cytosolic/TM sequons and preserves 100% of
    ///     extracellular/lumenal sequons; `Indeterminate` preserves 100%.
    /// (b) `MutationalEffectClass::classify` in `PvvepDual3dEvo` classifies `s3d >= 1.0 && msa < -1.0`
    ///     as `DiscordantMsa3d` without structural locks, while protecting `DISULFIDE_BREAK`,
    ///     `METAL_LIGAND`, and `ACTIVE_SITE` locks strictly.
    #[test]
    fn prop_wave11_tm_nglyc_topology_and_discordant_3d(
        n_tm in 1usize..=7usize,
        n_term_idx in 0u8..3u8,
        msa_i in -120i16..=40i16,
        s3d_i in -60i16..=50i16,
        comp_i in -120i16..=40i16,
        guard_bits in 0u8..32u8,
    ) {
        // Part A: synthetic 1..=7-TM membrane protein with 1 N-X-T sequon per loop + 1 inside TM1.
        let loop_len = 30usize;
        let tm_len = 20usize;
        let total_len = n_tm * (loop_len + tm_len) + loop_len;
        let mut seq = vec![Residue::A; total_len];
        let mut tm_spans = Vec::with_capacity(n_tm);
        let mut loop_sequon_starts = Vec::with_capacity(n_tm + 1);
        for k in 0..=n_tm {
            let loop_s0 = k * (loop_len + tm_len);
            let n_pos0 = loop_s0 + 14;
            seq[n_pos0..n_pos0 + 3].copy_from_slice(&[Residue::N, Residue::A, Residue::T]);
            loop_sequon_starts.push((k, u16::try_from(n_pos0 + 1).expect("u16")));
            if k < n_tm {
                let tm_s1 = u16::try_from(loop_s0 + loop_len + 1).expect("u16");
                let tm_e1 = tm_s1 + u16::try_from(tm_len - 1).expect("u16");
                tm_spans.push(mk_tm(tm_s1, tm_e1));
                if k == 0 {
                    let in_tm0 = usize::from(tm_s1) + 5;
                    seq[in_tm0..in_tm0 + 3].copy_from_slice(&[Residue::N, Residue::A, Residue::S]);
                }
            }
        }
        let n_topo = match n_term_idx {
            0 => MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            1 => MembraneNTermTopology::CytosolicInside,
            _ => MembraneNTermTopology::Indeterminate,
        };
        let ctx = ContextualMotifContext {
            tm_helices: u8::try_from(n_tm).unwrap_or(7),
            raw_membrane_n_term_topology: n_topo,
            topology_spans: &tm_spans,
            ..default_motif_ctx(
                PolypeptideSlice::full_length(&seq),
                ConstructCompartmentIntent::Membrane,
            )
        };
        let spans = partition_chain_motifs(&[], &ctx).nglyc_sequon_spans;
        match n_topo {
            MembraneNTermTopology::Indeterminate => {
                // INV-CRIT5-TM-NGLYC-CLEARANCE-1: intramembrane `in_tm0` is physically excluded
                // even when orientation is Indeterminate; all `n_tm + 1` loop sequons (>= 15 aa
                // C-flank and >= 16 aa N-flank clearance) remain retained.
                prop_assert_eq!(spans.len(), n_tm + 1);
            }
            MembraneNTermTopology::LumenalOrPeriplasmicOutside
            | MembraneNTermTopology::CytosolicInside => {
                let n_is_out = n_topo == MembraneNTermTopology::LumenalOrPeriplasmicOutside;
                let expected: Vec<ConstructSpan1> = loop_sequon_starts
                    .iter()
                    .filter(|&&(k, _)| (k % 2 == 0) == n_is_out)
                    .map(|&(_, s1)| cspan(s1, s1 + 2))
                    .collect();
                prop_assert_eq!(spans, expected);
            }
        }

        // Part B: MutationalEffectClass::classify 8-step precedence in PvvepDual3dEvo.
        let msa = f32::from(msa_i) / 10.0;
        let s3d = f32::from(s3d_i) / 10.0;
        let comp = f32::from(comp_i) / 10.0;
        let mut guards = EffectClassStructuralGuards::EMPTY;
        if (guard_bits & 1) != 0 {
            guards = guards.with_disulfide_break();
        }
        if (guard_bits & 2) != 0 {
            guards = guards.with_covalent_ptm_gap();
        }
        if (guard_bits & 4) != 0 {
            guards = guards.with_metal_ligand();
        }
        if (guard_bits & 8) != 0 {
            guards = guards.with_unmodeled_3d_gap();
        }
        if (guard_bits & 16) != 0 {
            guards = guards.with_active_site();
        }
        let class = MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: comp,
            msa_total_delta_e: Some(msa),
            struct3d_delta_e: Some(s3d),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards,
        });
        if guards.breaks_3d_disulfide() {
            prop_assert_eq!(class, MutationalEffectClass::Destabilizing3d);
        } else if comp < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && (guards.hits_metal_ligand() || guards.hits_active_site())
        {
            prop_assert_eq!(class, MutationalEffectClass::ActiveSiteDisruption);
        } else if !guards.hits_covalent_ptm_gap()
            && s3d >= MutationalEffectClass::DISCORDANT_DIR_B_STRONG_STRUCT3D_NATS
            && msa < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
        {
            if guards.hits_metal_ligand() || guards.hits_active_site() {
                prop_assert_eq!(class, MutationalEffectClass::EvolutionarilyIntolerant);
            } else {
                prop_assert_eq!(class, MutationalEffectClass::DiscordantMsa3d);
            }
        } else if !guards.hits_covalent_ptm_gap()
            && s3d >= MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS
            && msa < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && (guards.hits_metal_ligand() || guards.hits_active_site())
        {
            prop_assert_eq!(class, MutationalEffectClass::EvolutionarilyIntolerant);
        } else if !guards.hits_covalent_ptm_gap()
            && s3d >= MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS
            && msa >= MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && comp >= MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
        {
            prop_assert!(!class.is_deleterious());
        }
    }
}

// =============================================================================
// 2. Targeted Unit & Regression Tests (Plan Section 5.2)
// =============================================================================

#[test]
fn wave11_tandem_gfp_zero_false_sp_and_internal_tag_protease_collision() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_FAM", "GFP_WT", CANONICAL_EGFP)
        .build();
    let tandem_gfp = format!(
        ">tandem_gfp\nMGSSHHHHHHSSGENLYFQS{CANONICAL_EGFP}GGGGSENLYFQSGGGGS{CANONICAL_EGFP}"
    );
    let rep = audit_fasta(&svc, &tandem_gfp);
    assert_coherent(&rep, "wave11_tandem_gfp");
    let diags = rep.all_diagnostics();
    assert_no_code(
        &diags,
        AuditConflictCode::SignalPeptideInCytosolic,
        "tandem GFP must never fire SIGNAL_PEPTIDE_IN_CYTOSOLIC",
    );
    assert_has_code(
        &diags,
        AuditConflictCode::InternalTagProteaseCollision,
        "tandem GFP with internal TEV must fire INTERNAL_TAG_PROTEASE_COLLISION",
    );
    assert_no_code(
        &diags,
        AuditConflictCode::EndogenousProteaseCleavageSite,
        "exogenous TEV collision must not emit ENDOGENOUS_PROTEASE_CLEAVAGE_SITE",
    );
    let cp = rep.chains[0].cleavage_profile.as_ref().expect("cp");
    assert!(
        !cp.detected_tags
            .iter()
            .any(|t| t.kind == TerminalTagKind::SignalPeptide),
        "retracted/absent SP must leave zero SignalPeptide detected_tags"
    );
}

#[test]
fn wave11_enterokinase_flag_non_self_collision_and_five_protease_coverage() {
    let seq = parse_res(&format!(
        "MDYKDDDDK{}DDDDK{}IEGR{}",
        "A".repeat(25),
        "G".repeat(25),
        "A".repeat(25)
    ));
    let mut c = test_stub_chain(1, "ek_flag", seq.len());
    c.cleavage_profile = Some(pvault_core::biophysics::CleavageMatureProfileDto {
        n_protease_site: Some("Enterokinase (DDDDK↓)".to_owned()),
        mature_span: Some(cspan(10, u16::try_from(seq.len()).expect("u16"))),
        detected_tags: vec![pvault_core::biophysics::DetectedTerminalTagDto {
            kind: TerminalTagKind::Flag,
            terminus: TagTerminus::NTerm,
            span: cspan(2, 9),
        }],
        ..Default::default()
    });
    // Terminal FLAG-embedded DDDDK (5..=9) must NOT self-collide even if mature_span started at 1.
    let mut c_flag_only = c.clone();
    c_flag_only
        .cleavage_profile
        .as_mut()
        .expect("cp")
        .mature_span = Some(cspan(1, 90));
    let flag_motif = StructuredLiabilityMotif::from_parts(
        "enterokinase_site",
        "Enterokinase Site",
        Some(cspan(5, 9)),
    );
    assert!(
        flag_motif
            .colliding_active_tag_protease(
                c_flag_only
                    .cleavage_profile
                    .as_ref()
                    .and_then(|cp| cp.n_protease_site.as_deref()),
                None,
                c_flag_only
                    .cleavage_profile
                    .as_ref()
                    .and_then(|cp| cp.mature_span),
                &c_flag_only
                    .cleavage_profile
                    .as_ref()
                    .expect("cp")
                    .detected_tags,
            )
            .is_none(),
        "terminal FLAG-embedded DDDDK must not self-collide with Enterokinase"
    );
    // Internal cargo DDDDK (35..=39) MUST collide with Enterokinase.
    let internal_ek = StructuredLiabilityMotif::from_parts(
        "enterokinase_site",
        "Enterokinase Site",
        Some(cspan(35, 39)),
    );
    assert_eq!(
        internal_ek.colliding_active_tag_protease(
            Some("Enterokinase (DDDDK↓)"),
            None,
            Some(cspan(10, 90)),
            &c.cleavage_profile.as_ref().expect("cp").detected_tags,
        ),
        Some("Enterokinase")
    );
    // Internal cargo IEGR (65..=68) MUST collide with Factor Xa.
    let internal_fxa = StructuredLiabilityMotif::from_parts(
        "factor_xa_site",
        "Factor Xa Site",
        Some(cspan(65, 68)),
    );
    assert_eq!(
        internal_fxa.colliding_active_tag_protease(
            Some("Factor Xa (I[DE]GR↓)"),
            None,
            Some(cspan(10, 90)),
            &[],
        ),
        Some("Factor Xa")
    );
}

#[test]
fn wave11_sp_posterior_nan_and_sub_50_rejected_and_behind_tag_pelb_ssot_preserved() {
    for bad_p in [0.0_f32, 0.4168, 0.4999, f32::NAN, f32::NEG_INFINITY] {
        let pred = make_mock_pvtopo_sec_spi(100, 22, bad_p);
        assert_eq!(validated_sec_spi_cleavage_end(&pred), None);
        let cache = PvTopoSpineCache::from_cargo_prediction(&pred, 20, 120, None);
        assert!(!cache.has_sec_spi());
    }
    // Cytosolic His6-TEV-pelB-GFP MUST still emit SIGNAL_PEPTIDE_IN_CYTOSOLIC with unified span SSOT.
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_FAM", "GFP_WT", CANONICAL_EGFP)
        .build();
    let his6_tev_pelb_gfp = format!(
        ">his6_tev_pelb_gfp\nMGSSHHHHHHSSGENLYFQSMKYLLPTAAAGLLLLAAQPAMA{}",
        &CANONICAL_EGFP[1..]
    );
    let rep = audit_with_intent(
        &svc,
        &his6_tev_pelb_gfp,
        ConstructCompartmentIntent::Cytosolic,
    );
    let diags = rep.all_diagnostics();
    let sp_conflict = diags
        .iter()
        .find(|d| d.code == AuditConflictCode::SignalPeptideInCytosolic)
        .expect("His6-TEV-pelB-GFP must still emit SIGNAL_PEPTIDE_IN_CYTOSOLIC");
    let ch = &rep.chains[0];
    let sp_pos = ch
        .signal_peptide_cleavage_pos
        .expect("signal_peptide_cleavage_pos present");
    let sp_tag = ch
        .cleavage_profile
        .as_ref()
        .expect("cp")
        .detected_tags
        .iter()
        .find(|t| t.kind == TerminalTagKind::SignalPeptide)
        .expect("SignalPeptide tag present in detected_tags");
    assert_eq!(sp_tag.span.end_1based(), sp_pos.get());
    assert_eq!(sp_conflict.spans[0].end_1based(), sp_pos.get());
    assert_eq!(sp_tag.span, sp_conflict.spans[0]);
}

#[test]
fn wave11_dna_5p_truncation_gtg_hint_and_intervening_stop_negative() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_FAM", "GFP_WT", CANONICAL_EGFP)
        .build();
    // 18 codons (54 bp) upstream starting with in-frame GTG, followed by ATG + 60 codons + TAA.
    let mut dna = String::from("GTG");
    for _ in 0..17 {
        dna.push_str("GCT");
    }
    dna.push_str("ATG");
    for _ in 0..60 {
        dna.push_str("GGC");
    }
    dna.push_str("TAA");

    let mut q_mamm = ConstructAuditQuery::new(&dna);
    q_mamm.dna_input_mode = DnaInputMode::LongestOrf;
    q_mamm.host = Some(ExpressionHost::Mammalian);
    let err_mamm = svc
        .audit_construct(&q_mamm)
        .expect_err("Wave 14B: prokaryotic GTG start under Mammalian (Standard1) must fail closed")
        .to_string();
    assert!(
        err_mamm.contains("GTG") && err_mamm.contains("host=\"e_coli\""),
        "expected fail-closed GTG + e_coli hint, got: {err_mamm}"
    );

    // Under EColi (Bacterial11), GTG IS the start codon -> 0 bp discarded upstream -> no 5' warning.
    let mut q_ecoli = ConstructAuditQuery::new(&dna);
    q_ecoli.dna_input_mode = DnaInputMode::LongestOrf;
    q_ecoli.host = Some(ExpressionHost::EColi);
    let rep_ecoli = svc.audit_construct(&q_ecoli).expect("audit ecoli dna");
    assert!(
        !rep_ecoli
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::PartialDnaOrfCoverage),
        "Bacterial11 should translate from GTG with 0 bp discarded"
    );

    // Intervening stop codon between GTG (bp 1) and ATG (bp 55): must NOT report skipped GTG.
    let mut dna_stop = String::from("GTGGCTTGAGCT");
    for _ in 0..14 {
        dna_stop.push_str("GCT");
    }
    dna_stop.push_str("ATG");
    for _ in 0..60 {
        dna_stop.push_str("GGC");
    }
    dna_stop.push_str("TAA");
    let tr_stop =
        pvault_core::dna::translate_longest_orf(dna_stop.as_bytes(), DnaTranslTable::Standard1)
            .expect("orf");
    assert_eq!(tr_stop.skipped_prokaryotic_alt_start, None);
}

#[test]
fn wave11_cleaved_pdb_novelty_subject_binding_and_interior_sse_deletion() {
    // Case A: LengthShortenedFullLengthTemplate whose top shared PDB assembly is a cleaved fragment (cov_target = 93 >= 85).
    let mut sum_short = ChainEvaluatedSummary::short_circuit(1, None);
    sum_short.severe_globular_truncation =
        SevereGlobularTruncationSummary::LengthShortenedFullLengthTemplate;
    sum_short.primary_template_source = Some(StructureSource::WwPdb);
    sum_short.primary_template_accession = Some("2G2S_B".to_owned());
    let mut nov_cleaved = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note: String::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "2G2S".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "B".to_owned(),
                template_accession: "2G2S_B".to_owned(),
                pct_id_1d: 99,
                cov_query: 95,
                cov_target: 93,
                tm_score: Some(0.96),
            }],
            max_pct_id_1d: 99,
            max_cov_query: 95,
            max_tm_score: Some(0.96),
            resolution_angstroms: Some(1.9),
        }],
        resolved_assembly_chains: BTreeMap::new(),
        unrebased_cargo_cov_query: BTreeMap::new(),
        paralog_competitions: Vec::new(),
        homolog_denom_clause: None,
    };
    reconcile_post_stage2_novelty(
        ComplexStoichiometryKind::Monomer,
        &[sum_short],
        &mut nov_cleaved,
    );
    assert_eq!(
        nov_cleaved.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    assert!(
        nov_cleaved.novelty_note.contains("cleaved/split fragment")
            && !nov_cleaved
                .novelty_note
                .contains("covers the intact reference fold"),
        "unexpected novelty note: {}",
        nov_cleaved.novelty_note
    );

    // Case B: InteriorSseDeletion against an intact full-length crystal at cov_target = 94% MUST retain full-length prose.
    let mut sum_interior = ChainEvaluatedSummary::short_circuit(1, None);
    sum_interior.severe_globular_truncation = SevereGlobularTruncationSummary::InteriorSseDeletion;
    sum_interior.primary_template_source = Some(StructureSource::WwPdb);
    sum_interior.primary_template_accession = Some("1EMA_A".to_owned());
    let mut nov_intact = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note: String::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "1EMA".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1EMA_A".to_owned(),
                pct_id_1d: 99,
                cov_query: 98,
                cov_target: 94,
                tm_score: Some(0.95),
            }],
            max_pct_id_1d: 99,
            max_cov_query: 98,
            max_tm_score: Some(0.95),
            resolution_angstroms: Some(1.9),
        }],
        resolved_assembly_chains: BTreeMap::new(),
        unrebased_cargo_cov_query: BTreeMap::new(),
        paralog_competitions: Vec::new(),
        homolog_denom_clause: None,
    };
    reconcile_post_stage2_novelty(
        ComplexStoichiometryKind::Monomer,
        &[sum_interior],
        &mut nov_intact,
    );
    assert!(
        nov_intact
            .novelty_note
            .contains("full-length PDB 1EMA, which covers the intact reference fold"),
        "InteriorSseDeletion must not mislabel intact crystal as cleaved/split: {}",
        nov_intact.novelty_note
    );
}

#[test]
fn wave11_apo_predicted_pdb_holo_cofactor_authority_monomer_and_negative_controls() {
    let mk_cof = |name: &str, verified_3d: bool, provenance: CofactorProvenance| {
        CofactorAnnotationDto::new(
            name,
            CofactorClass::ProstheticMetalOrRedox,
            provenance,
            verified_3d,
        )
    };
    let mut p18146 = ChainEvaluatedSummary::short_circuit(1, None);
    p18146.template_caveats = vec![TemplateCaveatKind::ApoPredictedTemplate];
    p18146.cofactors = vec![mk_cof("ZN", true, CofactorProvenance::PdbHolo)];
    assert_eq!(
        ApoPredictedCofactorAuthority::from_chain_summaries(&[p18146.clone()]),
        ApoPredictedCofactorAuthority::AllApoChainsVerifiedPdbHolo
    );

    let mut rep_ok = ConstructAuditReportDto {
        chains: vec![test_stub_chain(1, "P18146", 200)],
        cofactors: p18146.cofactors.clone(),
        ..Default::default()
    };
    finalize_epistemic_ledger(
        &mut rep_ok,
        vec![TemplateCaveatKind::ApoPredictedTemplate],
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::from_chain_summaries(
                &[p18146.clone()],
            ),
        },
    );
    assert!(
        !rep_ok
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::CofactorCheckSkipped),
        "P18146 with universal verified PdbHolo ZN must suppress COFACTOR_CHECK_SKIPPED"
    );
    assert_eq!(
        rep_ok
            .audit_checks
            .get(AuditCheckModality::CofactorsAndMetals),
        Some(AuditCheckStatus::NoModeledFlags)
    );

    // Negative 1: mixed heteromer with a second AFDB-only chain without holo cofactors retains COFACTOR_CHECK_SKIPPED.
    let mut apo_only = ChainEvaluatedSummary::short_circuit(2, None);
    apo_only.template_caveats = vec![TemplateCaveatKind::ApoPredictedTemplate];
    assert_eq!(
        ApoPredictedCofactorAuthority::from_chain_summaries(&[p18146.clone(), apo_only]),
        ApoPredictedCofactorAuthority::UnverifiedApoTemplate
    );

    // Negative 2: single apo-predicted chain with 1 PdbHolo + 1 unverified Motif1d cofactor retains COFACTOR_CHECK_SKIPPED.
    let mut mixed_cof = p18146;
    mixed_cof
        .cofactors
        .push(mk_cof("HEM", false, CofactorProvenance::Motif1d));
    assert_eq!(
        ApoPredictedCofactorAuthority::from_chain_summaries(&[mixed_cof]),
        ApoPredictedCofactorAuthority::UnverifiedApoTemplate
    );
}

#[test]
fn wave11_precursor_mw_disclosure_and_tem1_structural_disulfide_active_site_guard() {
    for (kind, expected_uncleaved) in [
        (
            UnscoredNtermLeaderKind::EukaryoticOrganelleTransit,
            "uncleaved input",
        ),
        (
            UnscoredNtermLeaderKind::BacterialNonSecSpi,
            "uncleaved precursor",
        ),
    ] {
        let msg = kind.format_skipped_message(cspan(1, 24));
        assert!(
            msg.contains("mature_mw_da")
                && msg.contains("mature_len")
                && msg.contains(expected_uncleaved),
            "missing uncleaved MW disclosure in: {msg}"
        );
    }
    let pvtopo_msg = format_pvtopo_non_sec_spi_message(PvTopoSortingSignal {
        kind: TopoSortingKind::Mtp,
        cleavage_end0: 24,
    });
    assert!(
        pvtopo_msg.contains("mature_mw_da")
            && pvtopo_msg.contains("mature_len")
            && pvtopo_msg.contains("uncleaved precursor"),
        "missing precursor MW disclosure in pvtopo msg: {pvtopo_msg}"
    );

    // TEM-1 PS00146 active site (64..=75) with long-range structural disulfide C75-C121 vs
    // Thioredoxin CXXC (32..=35) intra-motif catalytic disulfide.
    let mut track = PerResidue3dSiteTrack {
        entries: vec![Residue3dSiteEntry::default(); 140],
    };
    track.entries[74].flags.set(Site1dFlags::DISULFIDE);
    track.entries[74].disulfide_partner_pos1 = Some(cpos(121));
    track.entries[120].flags.set(Site1dFlags::DISULFIDE);
    track.entries[120].disulfide_partner_pos1 = Some(cpos(75));
    track.entries[31].flags.set(Site1dFlags::DISULFIDE);
    track.entries[31].disulfide_partner_pos1 = Some(cpos(35));
    track.entries[34].flags.set(Site1dFlags::DISULFIDE);
    track.entries[34].disulfide_partner_pos1 = Some(cpos(32));

    let motifs = vec![
        pvault_query::prosite::MatchedCatalogMotifDto {
            handle: "@ps00146".to_owned(),
            id: "PS00146".to_owned(),
            secondary_id: None,
            name: "Beta-lactamase class-A active site".to_owned(),
            pattern: String::new(),
            category: pvault_query::prosite::MotifCategory::PrositeOfficial,
            category_label: "prosite_official".to_owned(),
            source: pvault_core::prosite::MotifCatalogSource::Prosite,
            description: String::new(),
            is_3di: false,
            high_frequency: false,
            spans: vec![cspan(64, 75)],
        },
        pvault_query::prosite::MatchedCatalogMotifDto {
            handle: "@ps00194".to_owned(),
            id: "PS00194".to_owned(),
            secondary_id: None,
            name: "Thioredoxin family active site".to_owned(),
            pattern: String::new(),
            category: pvault_query::prosite::MotifCategory::PrositeOfficial,
            category_label: "prosite_official".to_owned(),
            source: pvault_core::prosite::MotifCatalogSource::Prosite,
            description: String::new(),
            is_3di: false,
            high_frequency: false,
            spans: vec![cspan(30, 38)],
        },
    ];
    let _ =
        crate::chain_eval::stamp_active_site_flags_on_site_track_for_test(&motifs, 0, &mut track);
    assert!(
        track.entries[67].flags.contains(Site1dFlags::ACTIVE_SITE),
        "S68 keeps ACTIVE_SITE"
    );
    assert!(
        track.entries[70].flags.contains(Site1dFlags::ACTIVE_SITE),
        "K71 keeps ACTIVE_SITE"
    );
    assert!(
        !track.entries[74].flags.contains(Site1dFlags::ACTIVE_SITE),
        "TEM-1 structural disulfide C75 (partner C121 outside PS00146) must NOT receive ACTIVE_SITE"
    );
    assert!(
        track.entries[74].flags.contains(Site1dFlags::DISULFIDE),
        "C75 keeps DISULFIDE"
    );
    assert!(
        track.entries[31].flags.contains(Site1dFlags::ACTIVE_SITE)
            && track.entries[34].flags.contains(Site1dFlags::ACTIVE_SITE),
        "intra-motif Thioredoxin CXXC catalytic disulfide keeps ACTIVE_SITE on both Cys"
    );
}

#[test]
fn wave11_single_construct_catalytic_and_n239y_discordant_parity() {
    // 1. p53 N239Y (non-catalytic stabilizing 3D + intolerant MSA + negative composite) -> DiscordantMsa3d.
    let n239y = MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: -4.96,
        msa_total_delta_e: Some(-10.79),
        struct3d_delta_e: Some(1.33),
        fitness_source: FitnessSource::PvvepDual3dEvo,
        guards: EffectClassStructuralGuards::EMPTY,
    });
    assert_eq!(n239y, MutationalEffectClass::DiscordantMsa3d);

    // 2. PvvepDual3dEvo catalytic substitution (TEM-1 PS00146 FPMMSTFKVLLC: S->A destroys motif on mutant)
    //    with unblended MSA < -1.0, favorable 3D > +0.5, and blended composite >= -1.0 MUST yield
    //    EvolutionarilyIntolerant (never NearlyNeutral or DiscordantMsa3d).
    let parent_tem1 = parse_res(&format!(
        "{}FPMMSTFKVLLCGAVL{}",
        "A".repeat(40),
        "A".repeat(40)
    ));
    let mut mut_s45a = parent_tem1.clone();
    mut_s45a[44] = Residue::A; // S->A breaks PS00146 on mutant
    let mut summary = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -0.2, // blended composite >= -1.0
        delta_e_epistatic: 0.0,
        delta_e_total: -0.2,
        struct3d_delta_e: Some(0.9),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::DiscordantMsa3d),
        ..Default::default()
    };
    let mut verdict = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &mut_s45a,
            parent: &parent_tem1,
            site_track: &PerResidue3dSiteTrack::empty(mut_s45a.len()),
            domains: &[],
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-3.5),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut summary,
        &mut verdict,
    );
    assert_eq!(
        summary.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant),
        "parent-frame PS00146 catalytic knockout with unblended MSA < -1.0 must lock to EvolutionarilyIntolerant"
    );

    // 3. Deleted catalytic residue in PS00146 ALSO locks to EvolutionarilyIntolerant.
    let mut del_s45 = parent_tem1.clone();
    del_s45.remove(44);
    let mut del_summary = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -0.3,
        struct3d_delta_e: Some(1.2),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::DiscordantMsa3d),
        ..Default::default()
    };
    let mut del_verdict = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &del_s45,
            parent: &parent_tem1,
            site_track: &PerResidue3dSiteTrack::empty(del_s45.len()),
            domains: &[],
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-4.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut del_summary,
        &mut del_verdict,
    );
    assert_eq!(
        del_summary.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant),
        "parent-frame catalytic deletion must lock to EvolutionarilyIntolerant"
    );
}

#[test]
fn wave11_single_construct_metal_deletion_and_inhibitor_isolation() {
    // 4. Metal donor substitution AND deletion lock via `vetted_metal_atom_contacts`, while an
    //    organic inhibitor contact in `vetted_cofactor_contacts` MUST NOT trigger METAL_LIGAND
    //    (`INV-CORE-METAL-INHIBITOR-ISO-4`).
    let metal_parent = parse_res(&format!(
        "{}C{}H{}",
        "A".repeat(25),
        "G".repeat(15),
        "L".repeat(25)
    ));
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &metal_parent,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); metal_parent.len()],
    );
    let tpl = Arc::new(build_synthetic_precomputed_3d(&metal_parent, atoms, None));
    let dom_len = metal_parent.len();
    let dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, u16::try_from(dom_len).expect("u16"))),
        residue_map: DomainResidueMap::identity(dom_len),
        template: Arc::clone(&tpl),
        projection: crate::projection::AtomConstructProjection::<Construct>::identity(dom_len),
        // Pos 50 is an organic inhibitor pocket contact ONLY (NOT in vetted_metal_atom_contacts).
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::from_unsorted(vec![50]),
        // Pos 25 is a coordinating metal donor atom.
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::from_partitioned_unsorted(
                vec![25],
                Vec::new(),
            ),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality: Domain3dModality::classify(&tpl, false),
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    };
    // Deleted metal donor at pos 25 -> EvolutionarilyIntolerant.
    let mut metal_del = metal_parent.clone();
    metal_del.remove(25);
    let mut sum_mdel = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -0.4,
        struct3d_delta_e: Some(1.4),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::DiscordantMsa3d),
        ..Default::default()
    };
    let mut verd_mdel = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &metal_del,
            parent: &metal_parent,
            site_track: &PerResidue3dSiteTrack::empty(metal_del.len()),
            domains: std::slice::from_ref(&dom),
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-5.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_mdel,
        &mut verd_mdel,
    );
    assert_eq!(
        sum_mdel.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant),
        "deleted coordinating metal donor must lock to EvolutionarilyIntolerant"
    );

    // Organic inhibitor pocket substitution at pos 50 must NOT trigger METAL_LIGAND (stays DiscordantMsa3d).
    let mut inhib_mut = metal_parent.clone();
    inhib_mut[50] = Residue::V;
    let mut sum_inhib = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -2.0,
        struct3d_delta_e: Some(1.5),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::DiscordantMsa3d),
        ..Default::default()
    };
    let mut verd_inhib = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &inhib_mut,
            parent: &metal_parent,
            site_track: &PerResidue3dSiteTrack::empty(inhib_mut.len()),
            domains: std::slice::from_ref(&dom),
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-5.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_inhib,
        &mut verd_inhib,
    );
    assert_eq!(
        sum_inhib.effect_class,
        Some(MutationalEffectClass::DiscordantMsa3d),
        "INV-CORE-METAL-INHIBITOR-ISO-4: organic inhibitor contact must NOT trigger METAL_LIGAND lock"
    );
}

#[test]
fn wave11_single_construct_double_cys_disulfide_knockout_parity() {
    // 5. Double-Cys disulfide knockout (C10A/C20A) locks to Destabilizing3d + disulfide penalty.
    let mut ss_parent = vec![Residue::A; 40];
    ss_parent[10] = Residue::C;
    ss_parent[20] = Residue::C;
    let mut ss_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &ss_parent,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); 40],
    );
    // Place Cys10 and Cys20 in canonical Petersen disulfide geometry (Calpha ~ 5.0 Å, Cbeta ~ 3.8 Å).
    ss_atoms[10].ca = [0.0, 0.0, 0.0];
    ss_atoms[10].cb = [1.5, 0.0, 0.0];
    ss_atoms[20].ca = [5.2, 0.0, 0.0];
    ss_atoms[20].cb = [3.7, 0.0, 0.0];
    let ss_tpl = Arc::new(build_synthetic_precomputed_3d(&ss_parent, ss_atoms, None));
    let ss_dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, 40)),
        residue_map: DomainResidueMap::identity(40),
        template: Arc::clone(&ss_tpl),
        projection: crate::projection::AtomConstructProjection::<Construct>::identity(40),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality: Domain3dModality::classify(&ss_tpl, false),
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    };
    let mut double_cys_mut = ss_parent.clone();
    double_cys_mut[10] = Residue::A;
    double_cys_mut[20] = Residue::A;
    let mut sum_ss = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_total: -0.5,
        struct3d_delta_e: Some(0.2),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        ..Default::default()
    };
    let mut verd_ss = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &double_cys_mut,
            parent: &ss_parent,
            site_track: &PerResidue3dSiteTrack::empty(40),
            domains: std::slice::from_ref(&ss_dom),
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-0.5),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_ss,
        &mut verd_ss,
    );
    assert_eq!(
        sum_ss.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    assert!(sum_ss.delta_e_total <= DISULFIDE_BREAK_MAX_COMPOSITE_NATS);
}

#[test]
fn wave11_exact_member_canonical_cluster_anchoring_parity() {
    // Cluster 0 (canonical, 132-aa slightly divergent centroid) contains exact full-length member
    // P68871 (147 aa, aligned_span 1..=147); Cluster 1 (147-aa centroid) is a smaller paralog cluster.
    // Exact-member lookup on P68871 MUST anchor to Cluster 0 (`INV-W11-EXACT-MEMBER-CLUSTER-PARITY-10`).
    let hbb_wt = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH";
    assert_eq!(hbb_wt.len(), 147);
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID CANON_HBB\n");
    // 132-aa centroid matching core of HBB with moderate divergence + exact 147-aa member P68871
    let mut centroid_132: Vec<u8> = hbb_wt.as_bytes()[..132].to_vec();
    for i in (0..132).step_by(3) {
        centroid_132[i] = match centroid_132[i] {
            b'A' => b'V',
            b'L' => b'I',
            b'V' => b'L',
            b'K' => b'R',
            b'E' => b'D',
            other => other,
        };
    }
    let centroid_132_str = String::from_utf8(centroid_132).expect("ascii");
    let _ = writeln!(sto, "CENTROID_132/1-132 {centroid_132_str}---------------");
    let _ = writeln!(sto, "P68871/1-147       {hbb_wt}");
    sto.push_str("//\n");

    // Cluster 1: closer 147-aa paralog centroid (1-point diff from HBB) without P68871.
    let mut paralog = hbb_wt.as_bytes().to_vec();
    paralog[10] = b'I';
    let paralog_str = String::from_utf8(paralog).expect("ascii");
    sto.push_str("# STOCKHOLM 1.0\n#=GF ID PARALOG_HBB\n");
    let _ = writeln!(sto, "PARALOG_147/1-147 {paralog_str}");
    sto.push_str("//\n");

    let svc = TestVaultBuilder::new().stockholm(&sto).build();
    let mut q = ConstructAuditQuery::new("");
    q.parent = Some("P68871");
    let rep = svc.audit_construct(&q).expect("audit P68871");
    assert_eq!(
        rep.chains[0].cluster_id,
        Some(0),
        "INV-W11-EXACT-MEMBER-CLUSTER-PARITY-10: exact full-coverage member P68871 must anchor to canonical cluster 0"
    );
}
