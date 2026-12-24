//! Focused regression tests for Phase 1 Lane B (`P1-2b` `PVTOPO01 v3` SP Clamp Authority +
//! `RM-187` Stage-2 Explicit-Parent Layer-2 Leader Excision & Terminal Overhang).

use super::fixtures::{cpos, cspan, parse_res};
use crate::chain_eval::biology::{PredictedSpClampOutcome, ResolvedSignalPeptide};
use crate::chain_eval::frames::CargoToExpressedFrame;
use crate::chain_eval::outcomes::{
    ExpressedLeaderContext, ExpressedLeaderRetention, ResolvedExpressedLeader,
};
use crate::chain_eval::pvtopo::PvTopoSpineCache;
use crate::chain_eval::pvvep::{
    AuditPredictedLeaderKind, AuditPredictedLeaderSpan, ExplicitParentSliceBoundsInput,
};
use crate::chain_eval::{
    PrecomputedChainSpine, align_query_slice_to_explicit_parent, evaluate_chain_predicted_sp_clamp,
    resolve_stage2_explicit_parent_slice_bounds,
};
use crate::linkers_orthologs::{LabeledDomainSpan, PdomSpanOrigin, PreDomakPdomResult};
use crate::terminal_arch::SpCleavageCompetence;
use crate::{AuditObservationCode, ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::pvtopo::{
    CrfState, ModalityRegime, PVTOPO_NUM_CRF_STATES, PvTopoPrediction, PvTopoSortingSignal,
    TopoProteinClass, TopoSortingKind,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, ProtectedCoreAnchor};
use pvault_core::types::Residue;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::LocalP3dMmapStorage;
use pvault_storage::reader::VaultReader;
use std::path::PathBuf;
use std::sync::Arc;

fn synth_pvtopo_sp_cache(seq_len: usize, sp_end: u16) -> PvTopoSpineCache {
    let mut state_posteriors = vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; seq_len];
    for (i, row) in state_posteriors.iter_mut().enumerate() {
        if i < usize::from(sp_end) {
            row[CrfState::SecSpi.index()] = 0.96;
            row[CrfState::Outside.index()] = 0.04;
        } else {
            row[CrfState::Outside.index()] = 0.98;
            row[CrfState::Inside.index()] = 0.02;
        }
    }
    let pred = PvTopoPrediction {
        primary_class: TopoProteinClass::Globular,
        sorting_signal: Some(PvTopoSortingSignal {
            kind: TopoSortingKind::SecSpi,
            cleavage_end0: sp_end,
        }),
        cleavage_end0: Some(sp_end),
        alpha_tm_spans: Vec::new(),
        beta_omp_spans: Vec::new(),
        state_path: vec![CrfState::Outside; seq_len],
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        state_posteriors,
        cs_posteriors: Vec::new(),
        emissions: Vec::new(),
        class_posteriors: [0.0_f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dMsa3d,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 0.96,
    };
    PvTopoSpineCache::from_cargo_prediction_with_residues(&pred, None, 0, seq_len, None)
}

#[test]
fn p1_2b_afdb_preproprotein_npb_human_like_retains_sp_and_wt_mutant_continuity() {
    // Q8NG41 (NPB_HUMAN)-like 125-aa AFDB-only preproprotein:
    //   - PVTOPO01 v3 predicted Sec/SPI SP 1..24 (Cys15 inside SP)
    //   - Pfam PF15180 homology-projected span 6..124 starting inside the SP
    //   - Zero physical 3D disulfide anchors inside 1..24
    let pre_domak_pdom = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: cspan(6, 124),
            family_name: Some("PF15180".to_owned()),
            canonical_len_bounds: None,
        }],
        origin: PdomSpanOrigin::HomologyProjected,
        ..PreDomakPdomResult::default()
    };
    let resolved_sp = ResolvedSignalPeptide::Active {
        cleavage_pos: cpos(24),
        cleavage_competence: SpCleavageCompetence::Cleavable,
    };

    let mut spine_pvtopo = PrecomputedChainSpine::empty_short_circuit(125);
    spine_pvtopo.pvtopo = Some(synth_pvtopo_sp_cache(125, 24));

    let wt_outcome = evaluate_chain_predicted_sp_clamp(
        CargoToExpressedFrame::from_fusion(None, 125),
        resolved_sp,
        1,
        125,
        &pre_domak_pdom,
        &spine_pvtopo,
    );
    assert_eq!(
        wt_outcome,
        PredictedSpClampOutcome::Unchanged,
        "PVTOPO01 v3 authority must not retract preproprotein SP 1..24 on PF15180 6..124 overlap"
    );

    // 1-distant mature-core mutant carries identical PVTOPO01 v3 SP + Pfam framing -> 0.0000 flip.
    let mut spine_mut = PrecomputedChainSpine::empty_short_circuit(125);
    spine_mut.pvtopo = Some(synth_pvtopo_sp_cache(125, 24));
    let mut_outcome = evaluate_chain_predicted_sp_clamp(
        CargoToExpressedFrame::from_fusion(None, 125),
        resolved_sp,
        1,
        125,
        &pre_domak_pdom,
        &spine_mut,
    );
    assert_eq!(wt_outcome, mut_outcome);
}

#[test]
fn p1_2b_negative_controls_disulfide_anchor_and_1d_fallback_pfam_clamp() {
    let pre_domak_pdom = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: cspan(6, 124),
            family_name: Some("PF15180".to_owned()),
            canonical_len_bounds: None,
        }],
        origin: PdomSpanOrigin::HomologyProjected,
        ..PreDomakPdomResult::default()
    };
    let resolved_sp = ResolvedSignalPeptide::Active {
        cleavage_pos: cpos(24),
        cleavage_competence: SpCleavageCompetence::Cleavable,
    };

    // 1. Physical 3D disulfide anchor at Cys20 MUST still clamp SP under PVTOPO01 v3 authority!
    let mut spine_disulf = PrecomputedChainSpine::empty_short_circuit(125);
    spine_disulf.pvtopo = Some(synth_pvtopo_sp_cache(125, 24));
    spine_disulf
        .core
        .anchors
        .push(ProtectedCoreAnchor::disulfide_bridge(20, 60, 125));
    let disulf_outcome = evaluate_chain_predicted_sp_clamp(
        CargoToExpressedFrame::from_fusion(None, 125),
        resolved_sp,
        1,
        125,
        &pre_domak_pdom,
        &spine_disulf,
    );
    assert_eq!(
        disulf_outcome,
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(24),
            new_cleavage_pos: cpos(17),
        },
        "verified 3D disulfide anchor Cys20 (±2aa cap -> start 18) must clamp SP to 17"
    );

    // 2. Legacy 1D HMM fallback (`spine.pvtopo.is_none()`) still applies Pfam overlap clamping.
    let spine_1d = PrecomputedChainSpine::empty_short_circuit(125);
    let fallback_outcome = evaluate_chain_predicted_sp_clamp(
        CargoToExpressedFrame::from_fusion(None, 125),
        resolved_sp,
        1,
        125,
        &pre_domak_pdom,
        &spine_1d,
    );
    assert!(
        matches!(
            fallback_outcome,
            PredictedSpClampOutcome::RetractedBelowMinLength { .. }
        ),
        "legacy 1D HMM fallback must preserve Pfam-overlap SP retraction, got {fallback_outcome:?}"
    );

    // 3. Cytosolic globular / N-TM negative control (`ResolvedSignalPeptide::Absent`) stays Unchanged.
    let no_sp_outcome = evaluate_chain_predicted_sp_clamp(
        CargoToExpressedFrame::from_fusion(None, 125),
        ResolvedSignalPeptide::Absent,
        1,
        125,
        &pre_domak_pdom,
        &spine_disulf,
    );
    assert_eq!(no_sp_outcome, PredictedSpClampOutcome::Unchanged);
}

#[test]
fn rm187_stage2_explicit_parent_slice_and_clade_guard_lockstep_sod2_tfr1_erfad() {
    // 1. ERFAD (SecSpi 1..26) & SOD2 (Mtp 1..24): Cytosolic crops to leader end; Secreted retains p_lo=0.
    let parent_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEGHRFVYVTDVQGKL";
    let parent_res = parse_res(parent_str);
    let del1_26_res = &parent_res[26..];
    let mut del2_26_res = vec![Residue::M];
    del2_26_res.extend_from_slice(&parent_res[26..]);

    let erfad_leader = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(26),
    });
    for var_res in [del1_26_res, del2_26_res.as_slice()] {
        let aln =
            align_query_slice_to_explicit_parent(var_res, &parent_res, None, true).expect("align");
        let cyto_b = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: var_res.len(),
            parent_residues: &parent_res,
            aln: &aln,
            intent: ConstructCompartmentIntent::Cytosolic,
            parent_leader: erfad_leader,
            expressed_leader: ExpressedLeaderContext::default(),
        });
        assert_eq!(
            cyto_b.p_lo, 26,
            "Cytosolic leader excision must advance p_lo to 26"
        );
        let sec_b = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: var_res.len(),
            parent_residues: &parent_res,
            aln: &aln,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: erfad_leader,
            expressed_leader: ExpressedLeaderContext::default(),
        });
        assert_eq!(
            (sec_b.q_lo, sec_b.p_lo),
            (0, 0),
            "Secreted leader excision must retain (0, 0)"
        );
    }

    // 2. SOD2 mTP 1..24: Cytosolic advances p_lo to 24; Secreted retains (0, 0).
    let sod2_del = &parent_res[24..];
    let sod2_aln =
        align_query_slice_to_explicit_parent(sod2_del, &parent_res, None, true).expect("sod2");
    let sod2_leader = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::Mtp,
        end_1based: cpos(24),
    });
    let sod2_cyto = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: sod2_del.len(),
        parent_residues: &parent_res,
        aln: &sod2_aln,
        intent: ConstructCompartmentIntent::Cytosolic,
        parent_leader: sod2_leader,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    let sod2_sec = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: sod2_del.len(),
        parent_residues: &parent_res,
        aln: &sod2_aln,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sod2_leader,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    assert_eq!((sod2_cyto.p_lo, sod2_sec.p_lo), (24, 0));

    // 3. TfR1 ectodomain crop (>= 30 aa, no leader): preserves INV-PR3-PARENT-EXACT-DIFF-5 glocal crop.
    let tfr1_ecto = &parent_res[45..];
    let tfr1_aln =
        align_query_slice_to_explicit_parent(tfr1_ecto, &parent_res, None, true).expect("tfr1");
    let ecto_b = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: tfr1_ecto.len(),
        parent_residues: &parent_res,
        aln: &tfr1_aln,
        intent: ConstructCompartmentIntent::Cytosolic,
        parent_leader: None,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    assert_eq!(ecto_b.p_lo, 45);
    assert_eq!(ecto_b.glocal_crop.omitted_n_aa, 45);

    // 4. Short non-leader C-terminal overhang (< 30 aa, e.g., GFP del231-238): retained on parent_sub.
    let gfp_short_c = &parent_res[..parent_res.len() - 8];
    let gfp_aln =
        align_query_slice_to_explicit_parent(gfp_short_c, &parent_res, None, true).expect("gfp");
    let gfp_b = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: gfp_short_c.len(),
        parent_residues: &parent_res,
        aln: &gfp_aln,
        intent: ConstructCompartmentIntent::Cytosolic,
        parent_leader: None,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    assert_eq!(gfp_b.p_hi, parent_res.len() - 1);
    assert_eq!(gfp_b.glocal_crop.omitted_c_aa, 0);
}

#[test]
fn p1_2b_live_corpus_q8ng41_npb_human_retains_sp_no_odd_cys() {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("PVAULT_DATA_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(PathBuf::from("/build/data"));
    candidates.push(PathBuf::from("../../../data"));
    candidates.push(PathBuf::from("../../../../data"));
    let Some(data_dir) = candidates.into_iter().find(|p| {
        p.join("uniref30_2601.pvault").exists()
            && p.join("structures.p3d").exists()
            && p.join("pfam_a.pdom").exists()
            && p.join("models/pvtopo04_5fold.pvtopo").exists()
    }) else {
        return;
    };

    let reader = Arc::new(
        VaultReader::open(
            LocalMmapStorage::open(&data_dir.join("uniref30_2601.pvault")).expect("u30"),
        )
        .expect("open u30"),
    );
    let p3d = Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            LocalP3dMmapStorage::open(&data_dir.join("structures.p3d")).expect("p3d"),
        )
        .expect("open p3d"),
    );
    let topo = Arc::new(
        pvault_query::service::MappedPvTopoModel::open(
            &data_dir.join("models/pvtopo04_5fold.pvtopo"),
        )
        .expect("open pvtopo"),
    );
    let svc = VaultService::new(reader)
        .with_structure_vault(p3d)
        .with_topo_model(topo);

    // UniProt Q8NG41 (NPB_HUMAN, 125 aa, curated SP 1..24 with Cys15 inside SP, PF15180 6..124).
    let q8ng41_seq = concat!(
        "MARSAPLLLLLLLLCAGAAAWAGAWYKPAAGHSSYSVGRAAGLLSGLRRSPYAERRAA",
        "PLPRGGPPGLLAGAPGAAQPAPPPGGVRAVAAPSPPLPAAPEPASPGVAAARGLGLLG",
        "LRRSRALGP",
    );
    let mut query = ConstructAuditQuery::new(q8ng41_seq);
    query.intent = ConstructCompartmentIntent::Secreted;
    let report = svc.audit_construct(&query).expect("Q8NG41 audit");
    let chain = &report.chains[0];
    let sp_pos = chain
        .signal_peptide_cleavage_pos
        .map(pvault_core::types::ConstructPos1::get);
    assert!(
        sp_pos.is_some_and(|p| (18..=28).contains(&p)),
        "Q8NG41 NPB_HUMAN must retain PVTOPO01 v3 predicted SP cleavage (got {sp_pos:?})"
    );
    assert!(
        !report
            .observations
            .iter()
            .any(|o| o.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Q8NG41 NPB_HUMAN must emit zero false ODD_CYSTEINE_COUNT_SECRETED observations"
    );
}

fn synth_test_p3d_for_rm187(
    seq: &[Residue],
    acc: &str,
    wwpdb: bool,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    use super::fixtures::build_synthetic_precomputed_3d;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::{CanonicalSpan0, StructureSource};

    let deg = core::f32::consts::PI / 180.0;
    let torsions = vec![(-60.0 * deg, -45.0 * deg, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(seq, &torsions);
    let n = u16::try_from(seq.len()).unwrap_or(u16::MAX);
    let mut p = build_synthetic_precomputed_3d(seq, atoms, CanonicalSpan0::from_raw(0, n));
    p.resolved_3d.ensemble.state0.quality_q = vec![92u8; seq.len()];
    p.resolved_3d.primary_accession = Some(acc.to_owned());
    p.resolved_3d.secondary_accession = None;
    p.resolved_3d.states_3di = None;
    if wwpdb {
        p.resolved_3d.structure_source = Some(StructureSource::WwPdb);
        p.resolved_3d.mean_plddt = None;
        p.resolved_3d.mean_b_factor = Some(18.0);
        p.resolved_3d.resolution_angstroms = Some(1.8);
    } else {
        p.resolved_3d.structure_source = Some(StructureSource::AfdbSwissProt);
        p.resolved_3d.mean_plddt = Some(92);
    }
    p
}

fn eval_pvvep_3d_only_for_rm187(
    var: &[Residue],
    p3d: &pvault_query::service::discovery::PrecomputedCluster3d,
    model: &pvault_query::service::MappedPvvepModel,
    parent: &crate::dto::ResolvedParentChain,
    intent: ConstructCompartmentIntent,
    ctx: &crate::chain_eval::pvvep::AuditIndelLayer2Context,
    cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> Option<crate::chain_eval::FitnessEvalOutcome> {
    use crate::chain_eval::pvvep::{
        Pvvep3dOnlyEvalInput, try_evaluate_pvvep_3d_only_fitness_outcome,
    };
    try_evaluate_pvvep_3d_only_fitness_outcome::<LocalMmapStorage>(
        &Pvvep3dOnlyEvalInput {
            mature_residues: var,
            mature_start_offset0: 0,
            p3d,
            vep_model: model,
            explicit_parent: Some(parent),
            preserve_exact_wt_zero_nn: true,
            intent,
            parent_layer2_ctx: Some(ctx),
            expressed_leader: ExpressedLeaderContext::default(),
        },
        cache,
    )
    .map(|r| r.outcome)
}

fn rm187_lysozyme_like_parent_str() -> &'static str {
    concat!(
        "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNT",
        "RATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKR",
        "VVSDPQGIRAWVAWRNRCQNRDVRQYVQGCGV",
    )
}

#[test]
fn rm187_pvvep3d_only_unmodeled_sp_pdb_abstains_under_secreted_and_exempts_cytosolic() {
    use super::fixtures::write_tiny_pvvep07_model;
    use crate::chain_eval::pvvep::{
        AuditIndelLayer2Context, ChainVepCache, OverhangMaskBuildInput,
    };
    use crate::dto::{ResolvedParentChain, ResolvedParentSource};
    use pvault_core::epistasis::MutationalEffectClass;

    let tmp = tempfile::tempdir().expect("tempdir");
    let model = write_tiny_pvvep07_model(tmp.path());
    let parent_res = parse_res(rm187_lysozyme_like_parent_str());
    let del1_18 = parent_res[18..].to_vec();
    let mut del2_18 = vec![Residue::M];
    del2_18.extend_from_slice(&parent_res[18..]);

    let parent_chain = ResolvedParentChain {
        label: "P00698".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "P00698".to_owned(),
        },
        residues: parent_res.clone(),
        domain_slice_span: None,
    };
    let leader = AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(18),
    };
    // Experimental crystal PDB modeling ONLY mature 19..148 (SP 1..18 unmodeled in 3D).
    let pdb_unmodeled_sp = synth_test_p3d_for_rm187(&parent_res[18..], "1LZ1_A", true);
    let mut pdb_structured = vec![true; parent_res.len()];
    pdb_structured[..18].fill(false);
    let pdb_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: parent_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &pdb_structured,
        afdb_low_plddt_mask: &vec![false; parent_res.len()],
        pfam_spans_expressed: &[cspan(19, 148)],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: Some(leader),
    });

    let mut cache = ChainVepCache::default();
    for (label, var) in [("del1-18", &del1_18), ("del2-18", &del2_18)] {
        let sec_out = eval_pvvep_3d_only_for_rm187(
            var,
            &pdb_unmodeled_sp,
            &model,
            &parent_chain,
            ConstructCompartmentIntent::Secreted,
            &pdb_ctx,
            &mut cache,
        );
        assert!(
            sec_out.is_none(),
            "Pvvep3dOnly on unmodeled-SP PDB must honestly abstain under Secreted for {label}, got {sec_out:?}"
        );
        let cyto_out = eval_pvvep_3d_only_for_rm187(
            var,
            &pdb_unmodeled_sp,
            &model,
            &parent_chain,
            ConstructCompartmentIntent::Cytosolic,
            &pdb_ctx,
            &mut cache,
        )
        .expect("cytosolic SP excision scored");
        let sum = cyto_out.scored().expect("cytosolic scored summary");
        assert_eq!(sum.delta_e_total, 0.0);
        assert_eq!(sum.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    }
}

#[test]
fn rm187_pvvep3d_only_afdb_modeled_sp_penalizes_under_secreted() {
    use super::fixtures::write_tiny_pvvep07_model;
    use crate::chain_eval::pvvep::{
        AuditIndelLayer2Context, ChainVepCache, OverhangMaskBuildInput,
    };
    use crate::dto::{ResolvedParentChain, ResolvedParentSource};

    let tmp = tempfile::tempdir().expect("tempdir");
    let model = write_tiny_pvvep07_model(tmp.path());
    // Full-length AFDB model covering SP 1..18 (200-aa protein so del1-18 keeps >=90% ID).
    let long_parent_str = format!(
        "{}EALQKVSDFLAKYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALL",
        rm187_lysozyme_like_parent_str()
    );
    let long_parent_res = parse_res(&long_parent_str);
    let long_del1_18 = long_parent_res[18..].to_vec();
    let long_parent_chain = ResolvedParentChain {
        label: "AF-P00698".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "AF-P00698".to_owned(),
        },
        residues: long_parent_res.clone(),
        domain_slice_span: None,
    };
    let leader = AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(18),
    };
    let afdb_full = synth_test_p3d_for_rm187(&long_parent_res, "AF-P00698", false);
    let afdb_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: long_parent_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &vec![true; long_parent_res.len()],
        afdb_low_plddt_mask: &vec![false; long_parent_res.len()],
        pfam_spans_expressed: &[cspan(19, 200)],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: Some(leader),
    });
    let mut cache = ChainVepCache::default();
    let afdb_sec = eval_pvvep_3d_only_for_rm187(
        &long_del1_18,
        &afdb_full,
        &model,
        &long_parent_chain,
        ConstructCompartmentIntent::Secreted,
        &afdb_ctx,
        &mut cache,
    )
    .expect("AFDB modeled SP must score under Secreted");
    assert!(
        afdb_sec
            .scored()
            .expect("AFDB secreted summary")
            .delta_e_total
            < 0.0
    );
}

fn rm187_multidomain_two_domain_parent() -> Vec<Residue> {
    // 220-aa two-domain parent: mTP 1..24, Domain1 (25..120), Domain2 (121..212), C-tail (213..220).
    parse_res(concat!(
        "MLSLRQSIRFFKPATRTLCSSRYL",
        "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACA",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEGHRFVYVTDV",
        "QGKLGSGS",
    ))
}

#[test]
fn rm187_multidomain_explicit_parent_slice_bounds() {
    use crate::chain_eval::resolve_multidomain_window_parent_slice_bounds;
    use crate::structural_model::DomainResidueMap;

    let parent_res = rm187_multidomain_two_domain_parent();
    let construct_res = parent_res[24..parent_res.len() - 8].to_vec();
    let mature_bounds = Some((0usize, construct_res.len()));
    let dom1_map = DomainResidueMap::contiguous(0, 96);
    let dom2_map = DomainResidueMap::contiguous(96, construct_res.len());
    let mid_map = DomainResidueMap::contiguous(40, 140);
    let mtp = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::Mtp,
        end_1based: cpos(24),
    });

    // 1. N-terminal window (Domain 1): Secreted retains p_lo=0; Cytosolic advances p_lo=24.
    let dom1_win = dom1_map.extract_residues(&construct_res);
    let aln1 = align_query_slice_to_explicit_parent(&dom1_win, &parent_res, Some(50), true)
        .expect("dom1 aln");
    let sec1 = resolve_multidomain_window_parent_slice_bounds(
        &dom1_map,
        mature_bounds,
        &ExplicitParentSliceBoundsInput {
            mature_len: dom1_win.len(),
            parent_residues: &parent_res,
            aln: &aln1,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: mtp,
            expressed_leader: ExpressedLeaderContext::default(),
        },
    );
    assert_eq!((sec1.q_lo, sec1.p_lo, sec1.p_hi), (0, 0, aln1.p_hi));
    let cyto1 = resolve_multidomain_window_parent_slice_bounds(
        &dom1_map,
        mature_bounds,
        &ExplicitParentSliceBoundsInput {
            mature_len: dom1_win.len(),
            parent_residues: &parent_res,
            aln: &aln1,
            intent: ConstructCompartmentIntent::Cytosolic,
            parent_leader: mtp,
            expressed_leader: ExpressedLeaderContext::default(),
        },
    );
    assert_eq!(cyto1.p_lo, 24);

    // 2. C-terminal window (Domain 2): retains short 8-aa C-tail while keeping interior p_lo.
    let dom2_win = dom2_map.extract_residues(&construct_res);
    let aln2 = align_query_slice_to_explicit_parent(&dom2_win, &parent_res, Some(50), false)
        .expect("dom2 aln");
    let cyto2 = resolve_multidomain_window_parent_slice_bounds(
        &dom2_map,
        mature_bounds,
        &ExplicitParentSliceBoundsInput {
            mature_len: dom2_win.len(),
            parent_residues: &parent_res,
            aln: &aln2,
            intent: ConstructCompartmentIntent::Cytosolic,
            parent_leader: mtp,
            expressed_leader: ExpressedLeaderContext::default(),
        },
    );
    assert_eq!((cyto2.p_lo, cyto2.p_hi), (aln2.p_lo, parent_res.len() - 1));

    // 3. Interior window touching neither terminus preserves exact (aln.q_lo..=q_hi, aln.p_lo..=p_hi).
    let mid_win = mid_map.extract_residues(&construct_res);
    let aln_mid = align_query_slice_to_explicit_parent(&mid_win, &parent_res, Some(50), false)
        .expect("mid aln");
    let mid = resolve_multidomain_window_parent_slice_bounds(
        &mid_map,
        mature_bounds,
        &ExplicitParentSliceBoundsInput {
            mature_len: mid_win.len(),
            parent_residues: &parent_res,
            aln: &aln_mid,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: mtp,
            expressed_leader: ExpressedLeaderContext::default(),
        },
    );
    assert_eq!(
        (mid.q_lo, mid.q_hi, mid.p_lo, mid.p_hi),
        (aln_mid.q_lo, aln_mid.q_hi, aln_mid.p_lo, aln_mid.p_hi)
    );
}

#[test]
fn rm187_multidomain_mtp_clade_guard_n_terminal_only() {
    use crate::chain_eval::frames::{ExpressedPolypeptide, TargetCoreView};
    use crate::chain_eval::multidomain_cleaved_exempt_n_cols_for_test;
    use crate::structural_model::DomainResidueMap;
    use pvault_query::colabfold::ParsedFastaChain;

    let parent_res = rm187_multidomain_two_domain_parent();
    let construct_res = parent_res[24..parent_res.len() - 8].to_vec();
    let dom1_map = DomainResidueMap::contiguous(0, 96);
    let dom2_map = DomainResidueMap::contiguous(96, construct_res.len());
    let parsed = ParsedFastaChain {
        chain_id: 1,
        header: "SOD2_MULTI".to_owned(),
        raw_header: "SOD2_MULTI".to_owned(),
        residues: construct_res.clone(),
        termini: pvault_core::types::SequenceTermini::default(),
    };
    let tc = TargetCoreView::full_expressed(ExpressedPolypeptide::from_parsed_chain(&parsed))
        .expect("target core");
    assert_eq!(
        multidomain_cleaved_exempt_n_cols_for_test(
            tc,
            &dom1_map,
            &construct_res,
            &parent_res,
            24,
            24
        ),
        24
    );
    assert_eq!(
        multidomain_cleaved_exempt_n_cols_for_test(
            tc,
            &dom2_map,
            &construct_res,
            &parent_res,
            24,
            24
        ),
        0
    );
}

#[test]
fn rm187_cterm_domain_extract_and_nterm_fusion_preserve_glocal_bounds() {
    use crate::chain_eval::pvvep::resolve_glocal_vep_pre_bounds;
    use crate::chain_eval::resolve_stage2_explicit_parent_slice_bounds;

    // 260-aa secreted parent: hydrophobic SP 1..24 + aperiodic mature region 25..260.
    let mut rng = 0x5eed_cafe_u32;
    let mut parent_res = parse_res("MKALIVLGLVLLSVTVQGLLVAAA");
    parent_res.extend((0usize..236).map(|_| {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Residue::from_u8(u8::try_from((rng >> 16) % 20).expect("aa idx")).expect("aa")
    }));
    let sp_leader = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(24),
    });

    // (a) C-terminal domain extract (p_lo = 130 > 100) with short 8-aa C-tail trim (< 30 aa).
    let cterm_extract = parent_res[130..252].to_vec();
    let aln_cterm = align_query_slice_to_explicit_parent(&cterm_extract, &parent_res, None, true)
        .expect("cterm extract alignment");
    assert_eq!((aln_cterm.p_lo, aln_cterm.p_hi), (130, 251));
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Cytosolic,
    ] {
        let bounds_inp = ExplicitParentSliceBoundsInput {
            mature_len: cterm_extract.len(),
            parent_residues: &parent_res,
            aln: &aln_cterm,
            intent,
            parent_leader: sp_leader,
            expressed_leader: ExpressedLeaderContext::default(),
        };
        let s2 = resolve_stage2_explicit_parent_slice_bounds(&bounds_inp);
        assert_eq!(
            (s2.p_lo, s2.p_hi),
            (130, 259),
            "Stage-2 must keep p_lo=130 on C-term domain extract under {intent:?}"
        );
        let pre = resolve_glocal_vep_pre_bounds(&bounds_inp);
        assert_eq!(
            (pre.p_lo_pre, pre.p_hi_pre, pre.retain_secreted_leader),
            (130, 259, false),
            "Pvvep3dOnly pre-bounds must keep p_lo=130 on C-term domain extract under {intent:?}"
        );
    }

    // (b) N-terminal fusion (60-aa fusion partner + parent[24..]) under Secreted intent:
    // q_lo >= 30 must remain trimmed to 60 while p_lo resets to 0 to retain the missing SP.
    let aln_fus = crate::chain_eval::AlignedExplicitParentSlice::for_test(60, 295, 24, 259);
    let fus_inp = ExplicitParentSliceBoundsInput {
        mature_len: 296,
        parent_residues: &parent_res,
        aln: &aln_fus,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp_leader,
        expressed_leader: ExpressedLeaderContext::default(),
    };
    let s2_fus = resolve_stage2_explicit_parent_slice_bounds(&fus_inp);
    assert_eq!((s2_fus.q_lo, s2_fus.p_lo), (60, 0));
    let pre_fus = resolve_glocal_vep_pre_bounds(&fus_inp);
    assert_eq!(
        (
            pre_fus.q_lo,
            pre_fus.p_lo_pre,
            pre_fus.retain_secreted_leader
        ),
        (60, 0, true)
    );
}

#[test]
fn rm187_overhang_mask_scopes_3d_authority_strictly_to_cargo_slice() {
    use crate::chain_eval::pvvep::{AuditIndelLayer2Context, OverhangMaskBuildInput};

    // Folded 50-aa N-terminal fusion tag (structured_3d = true) + 25-aa 1D-only cargo (false).
    let mut structured = vec![false; 75];
    structured[..50].fill(true);
    let ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: 25,
        cargo_offset0: 50,
        structured_3d_mask: &structured,
        afdb_low_plddt_mask: &[false; 75],
        pfam_spans_expressed: &[],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: None,
    });
    assert!(
        ctx.confirmed_terminal_overhang.iter().all(|&b| !b),
        "folded tag 3D atoms must never unlock confirmed_terminal_overhang on a 1D-only cargo"
    );
}

fn rca1_synth_secreted_parent() -> Vec<Residue> {
    let mut rng = 0x7777_beef_u32;
    let mut parent_res = parse_res("MSIQHFRVALIPFFAAFCLPVFA"); // P62593 native 23-aa SP
    parent_res.extend((0usize..237).map(|_| {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Residue::from_u8(u8::try_from((rng >> 16) % 20).expect("aa")).expect("aa")
    }));
    parent_res
}

#[test]
fn rca1_expressed_leader_retention_wt_matrix() {
    use crate::chain_eval::pvvep::resolve_glocal_vep_pre_bounds;

    let parent_res = rca1_synth_secreted_parent();

    // Metamorphic WT self-identity across Sec/SPI, Sec/SPII, Tat, mTP, OMP (Membrane), Cytosolic.
    for (label, leader_len, kind_opt, intent) in [
        (
            "Sec/SPI",
            23usize,
            Some(AuditPredictedLeaderKind::SecSpi),
            ConstructCompartmentIntent::Secreted,
        ),
        (
            "Sec/SPII",
            20,
            Some(AuditPredictedLeaderKind::SecSpii),
            ConstructCompartmentIntent::Secreted,
        ),
        (
            "Tat",
            32,
            Some(AuditPredictedLeaderKind::Tat),
            ConstructCompartmentIntent::Secreted,
        ),
        (
            "mTP",
            24,
            Some(AuditPredictedLeaderKind::Mtp),
            ConstructCompartmentIntent::Cytosolic,
        ),
        (
            "OMP",
            21,
            Some(AuditPredictedLeaderKind::SecSpi),
            ConstructCompartmentIntent::Membrane,
        ),
        ("Cytosolic", 0, None, ConstructCompartmentIntent::Cytosolic),
    ] {
        let mature = &parent_res[leader_len..];
        let aln = align_query_slice_to_explicit_parent(mature, &parent_res, None, leader_len == 0)
            .expect("align");
        assert_eq!(aln.p_lo, leader_len, "{label}");
        let parent_leader = kind_opt.map(|kind| AuditPredictedLeaderSpan {
            kind,
            end_1based: cpos(u16::try_from(leader_len).expect("u16")),
        });
        let inp = ExplicitParentSliceBoundsInput {
            mature_len: mature.len(),
            parent_residues: &parent_res,
            aln: &aln,
            intent,
            parent_leader,
            expressed_leader: ExpressedLeaderContext {
                n_cleaved: &parent_res[..leader_len],
                ..ExpressedLeaderContext::default()
            },
        };
        let s2 = resolve_stage2_explicit_parent_slice_bounds(&inp);
        let pre = resolve_glocal_vep_pre_bounds(&inp);
        assert_eq!(
            (s2.q_lo, s2.p_lo, s2.glocal_crop.omitted_n_aa),
            (0, leader_len, 0),
            "{label}"
        );
        assert_eq!(
            (
                pre.q_lo,
                pre.p_lo_pre,
                pre.retain_secreted_leader,
                pre.glocal_crop.omitted_n_aa
            ),
            (0, leader_len, false, 0),
            "{label}"
        );
        assert_eq!(
            &mature[s2.q_lo..=s2.q_hi],
            &parent_res[s2.p_lo..=s2.p_hi],
            "{label}"
        );
    }
}

#[test]
fn rca1_expressed_leader_retention_canonical_leaders() {
    let parent_res = rca1_synth_secreted_parent();

    // Canonical-leader WT self-audits (OmpA 21, HSA 18, pelB 22, MFα 85) with `parent_leader == None`
    // MUST resolve Native-first (`RetainedNative`) with `omitted_n_aa == 0`.
    for (label, leader_len) in [("OmpA", 21usize), ("HSA", 18), ("pelB", 22), ("MFa", 85)] {
        let mature = &parent_res[leader_len..];
        let aln =
            align_query_slice_to_explicit_parent(mature, &parent_res, None, false).expect("aln");
        let expressed_leader = ExpressedLeaderContext {
            n_cleaved: &parent_res[..leader_len],
            compatible_canonical_leader: true,
            ..ExpressedLeaderContext::default()
        };
        let resolved =
            ResolvedExpressedLeader::resolve(expressed_leader, &parent_res, aln.p_lo, None);
        assert_eq!(
            resolved.retention,
            ExpressedLeaderRetention::RetainedNative,
            "{label}"
        );
        assert_eq!(resolved.native_parent_cleaved_end0, leader_len, "{label}");
        let s2 = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: mature.len(),
            parent_residues: &parent_res,
            aln: &aln,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: None,
            expressed_leader,
        });
        assert_eq!(
            (s2.q_lo, s2.p_lo, s2.glocal_crop.omitted_n_aa),
            (0, leader_len, 0),
            "{label}"
        );
    }
}

#[test]
fn rca1_expressed_leader_retention_jitter_tagged_parents_and_controls() {
    let parent_res = rca1_synth_secreted_parent();
    let sp23 = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(23),
    });

    // 1. +1 aa Stage-1 SP cleavage jitter (`n_cleaved = parent[..24]`, `parent_leader = 23`).
    let mature_j24 = &parent_res[24..];
    let aln_j24 =
        align_query_slice_to_explicit_parent(mature_j24, &parent_res, None, false).expect("j24");
    let s2_j24 = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: mature_j24.len(),
        parent_residues: &parent_res,
        aln: &aln_j24,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp23,
        expressed_leader: ExpressedLeaderContext {
            n_cleaved: &parent_res[..24],
            ..ExpressedLeaderContext::default()
        },
    });
    assert_eq!(
        (s2_j24.q_lo, s2_j24.p_lo, s2_j24.glocal_crop.omitted_n_aa),
        (0, 24, 0)
    );

    // 2. 6..=9 aa N-terminally tagged parent (`MHHHHHH` + cargo, `excised_leader_end0 == None`):
    //    exact WT, mature-pos-1 sub, and <30 aa post-tag del preserve continuity; `His6-TEV + Met1-del` -> `Absent`.
    let mut his_parent = parse_res("MHHHHHH");
    his_parent.extend_from_slice(&parent_res[23..]);
    let his_ctx = ExpressedLeaderContext {
        n_cleaved: &his_parent[..7],
        ..ExpressedLeaderContext::default()
    };
    for (tag, aln_case) in [
        (
            "his_wt",
            crate::chain_eval::AlignedExplicitParentSlice::for_test(0, 236, 7, 243),
        ),
        (
            "his_sub1",
            crate::chain_eval::AlignedExplicitParentSlice::for_test(1, 236, 8, 243),
        ),
        (
            "his_del25",
            crate::chain_eval::AlignedExplicitParentSlice::for_test(0, 211, 32, 243),
        ),
    ] {
        let s2 = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: aln_case.q_hi + 1,
            parent_residues: &his_parent,
            aln: &aln_case,
            intent: ConstructCompartmentIntent::Cytosolic,
            parent_leader: None,
            expressed_leader: his_ctx,
        });
        assert_eq!(
            (s2.q_lo, s2.p_lo, s2.glocal_crop.omitted_n_aa),
            (0, 7, 0),
            "{tag}"
        );
    }
    let his_tev_tag = parse_res("MHHHHHHENLYFQM");
    let resolved_m1_del = ResolvedExpressedLeader::resolve(
        ExpressedLeaderContext {
            n_cleaved: &his_tev_tag,
            ..ExpressedLeaderContext::default()
        },
        &parent_res,
        1,
        None,
    );
    assert_eq!(resolved_m1_del.retention, ExpressedLeaderRetention::Absent);

    // 3. WT with intact SP + mature pos-1 sub (`aln.q_lo=1, aln.p_lo=24`) & 5-aa mature del (`aln.p_lo=28`).
    let wt_sp_ctx = ExpressedLeaderContext {
        n_cleaved: &parent_res[..23],
        ..ExpressedLeaderContext::default()
    };
    let aln_sub1 = crate::chain_eval::AlignedExplicitParentSlice::for_test(1, 236, 24, 259);
    let s2_sub1 = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 237,
        parent_residues: &parent_res,
        aln: &aln_sub1,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp23,
        expressed_leader: wt_sp_ctx,
    });
    assert_eq!((s2_sub1.q_lo, s2_sub1.p_lo), (0, 23));
    let aln_del5 = crate::chain_eval::AlignedExplicitParentSlice::for_test(0, 231, 28, 259);
    let s2_del5 = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 232,
        parent_residues: &parent_res,
        aln: &aln_del5,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp23,
        expressed_leader: wt_sp_ctx,
    });
    assert_eq!(
        (s2_del5.q_lo, s2_del5.p_lo, s2_del5.glocal_crop.omitted_n_aa),
        (0, 23, 0)
    );
}

#[test]
fn rca1_expressed_leader_retention_swaps_and_tag_negative_controls() {
    let parent_res = rca1_synth_secreted_parent();
    let sp23 = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: cpos(23),
    });
    let pelb = parse_res("MKYLLPTAAAGLLLLAAQPAMA");
    let his_tev_tag = parse_res("MHHHHHHENLYFQM");
    let aln_wt23 = crate::chain_eval::AlignedExplicitParentSlice::for_test(0, 236, 23, 259);
    let pelb_ctx = ExpressedLeaderContext {
        n_cleaved: &pelb,
        compatible_canonical_leader: true,
        ..ExpressedLeaderContext::default()
    };

    // 1. Heterologous leader-swap (`pelB + parent[23..]`) under Secreted -> p_lo == 23.
    let s2_swap = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 237,
        parent_residues: &parent_res,
        aln: &aln_wt23,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp23,
        expressed_leader: pelb_ctx,
    });
    assert_eq!((s2_swap.q_lo, s2_swap.p_lo), (0, 23));

    // 2. Cytosolic-parent 10-aa deletion behind pelB (`parent_leader == None`) -> still penalized (p_lo == 0).
    let aln_cyto_del10 = crate::chain_eval::AlignedExplicitParentSlice::for_test(0, 249, 10, 259);
    let s2_cyto = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 250,
        parent_residues: &parent_res,
        aln: &aln_cyto_del10,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: None,
        expressed_leader: pelb_ctx,
    });
    assert_eq!(s2_cyto.p_lo, 0);

    // 3. Host-incompatible leader & His6-TEV replacing SP -> RM-187 penalty preserved (p_lo == 0);
    //    His6-TEV + intact native SP -> RetainedNative (p_lo == 23).
    let s2_incompat =
        resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: 237,
            parent_residues: &parent_res,
            aln: &aln_wt23,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: sp23,
            expressed_leader: ExpressedLeaderContext::default(),
        });
    assert_eq!(s2_incompat.p_lo, 0);
    let s2_tag_only =
        resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: 237,
            parent_residues: &parent_res,
            aln: &aln_wt23,
            intent: ConstructCompartmentIntent::Secreted,
            parent_leader: sp23,
            expressed_leader: ExpressedLeaderContext {
                n_cleaved: &his_tev_tag,
                ..ExpressedLeaderContext::default()
            },
        });
    assert_eq!(s2_tag_only.p_lo, 0);
    let mut tag_plus_sp = his_tev_tag;
    tag_plus_sp.extend_from_slice(&parent_res[..23]);
    let s2_tag_sp = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 237,
        parent_residues: &parent_res,
        aln: &aln_wt23,
        intent: ConstructCompartmentIntent::Secreted,
        parent_leader: sp23,
        expressed_leader: ExpressedLeaderContext {
            n_cleaved: &tag_plus_sp,
            ..ExpressedLeaderContext::default()
        },
    });
    assert_eq!(s2_tag_sp.p_lo, 23);
}

fn rca2_make_scored_fixture(
    mutated_positions: u16,
    delta_e: f32,
) -> crate::chain_eval::outcomes::FitnessEvalOutcome {
    use crate::chain_eval::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
    use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};

    FitnessEvalOutcome::scored_with_aligned_cols(
        ConstructFitnessSummary {
            mutated_positions,
            delta_e_total: delta_e,
            effect_class: Some(if mutated_positions == 0 {
                MutationalEffectClass::NearlyNeutral
            } else {
                MutationalEffectClass::EvolutionarilyIntolerant
            }),
            reference_accession: Some("P00918".to_owned()),
            reference_pct_id: if mutated_positions == 0 { 100.0 } else { 98.9 },
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            ..ConstructFitnessSummary::default()
        },
        ReferenceAnchor::ExplicitParent {
            label: "P00918".to_owned(),
        },
        90,
    )
}

#[test]
fn rca2_post_stage3_abstention_on_severed_domain_and_ledger_status() {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditScope, EpistemicLedgerContext,
        finalize_epistemic_ledger,
    };
    use crate::chain_eval::outcomes::{
        DomainCompleteness, ExplicitParentGlocalCrop, FitnessEvalOutcome,
    };
    use crate::chain_eval::reconcile_truncated_domain_explicit_parent_fitness;
    use crate::diagnostics::DiagnosticSink;
    use crate::diagnostics::surface_and_evolution::append_fitness_outcome_diagnostic;
    use crate::dto::{ChainViabilityDto, ConstructAuditReportDto, EvidenceCoverageDto};
    use crate::structural_model::ChainStructuralModel;
    use crate::{AuditCheckStatus, AuditSkippedCode};

    let severe_c170 = ExplicitParentGlocalCrop::from_counts(0, 170);
    let model_pdom = ChainStructuralModel {
        domain_completeness: DomainCompleteness::TruncatedPdom {
            mapped_aa: 90,
            family_p10_aa: 230,
            family_p50_aa: 259,
            near_exact: true,
        },
        ..ChainStructuralModel::default()
    };

    // (a) Severe >= 30 aa truncation severing Pfam domain -> abstains + NotEvaluated ledger status.
    let mut out_pdom = rca2_make_scored_fixture(0, 0.0);
    reconcile_truncated_domain_explicit_parent_fitness(&model_pdom, severe_c170, &mut out_pdom);
    assert!(matches!(
        out_pdom,
        FitnessEvalOutcome::AbstainedTruncatedDomain {
            omitted_c_aa: 170,
            severed_globular_domain: true,
            ..
        }
    ));
    let chain_stub = ChainViabilityDto::new_stub(
        1,
        None,
        "ca2_90".to_owned(),
        90,
        EvidenceCoverageDto::default(),
    );
    let mut sink = DiagnosticSink::default();
    append_fitness_outcome_diagnostic(
        &chain_stub,
        &out_pdom,
        crate::VaultDepthClass::DeepHomologOrMetagenomic,
        crate::chain_eval::AuditSuiteRequest::default(),
        Some("PVVEP08"),
        &mut sink,
    );
    let (_, _, skipped) = crate::diagnostics::partition_check_emissions(sink.into_emissions());
    assert!(skipped.iter().any(|s| {
        s.code == AuditSkippedCode::EpistasisFitnessSkipped
            && s.reason.contains("TRUNCATED_GLOBULAR_DOMAIN")
    }));
    let mut report = ConstructAuditReportDto {
        chains: vec![chain_stub],
        skipped,
        ..ConstructAuditReportDto::default()
    };
    finalize_epistemic_ledger(
        &mut report,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::default(),
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::default(),
        },
    );
    assert_eq!(
        report.audit_checks.mutational_fitness,
        AuditCheckStatus::NotEvaluated
    );

    // (b) Severe >= 30 aa truncation + interior point mutation in surviving stub -> still abstains.
    let mut out_stub_mut = rca2_make_scored_fixture(1, -3.4);
    reconcile_truncated_domain_explicit_parent_fitness(&model_pdom, severe_c170, &mut out_stub_mut);
    assert!(out_stub_mut.scored().is_none());

    // (c) 3D TruncatedTemplateFallback abstains; short < 30 aa deletion (`omitted == 0`) stays Scored.
    let model_3d = ChainStructuralModel {
        domain_completeness: DomainCompleteness::TruncatedTemplateFallback {
            retained_aa: 90,
            domain_aa: 259,
        },
        ..ChainStructuralModel::default()
    };
    let mut out_3d = rca2_make_scored_fixture(0, 0.0);
    reconcile_truncated_domain_explicit_parent_fitness(&model_3d, severe_c170, &mut out_3d);
    assert!(out_3d.scored().is_none());
    let mut out_short20 = rca2_make_scored_fixture(20, -6.5);
    reconcile_truncated_domain_explicit_parent_fitness(
        &model_pdom,
        ExplicitParentGlocalCrop::default(),
        &mut out_short20,
    );
    assert!(out_short20.scored().is_some());
}

#[test]
fn rca2_post_stage3_active_site_physical_excision_vs_intact_domain_substitutions() {
    use crate::chain_eval::excised_active_site::{ExcisedActiveSiteEntry, ExcisedActiveSiteKind};
    use crate::chain_eval::outcomes::{DomainCompleteness, ExplicitParentGlocalCrop};
    use crate::chain_eval::reconcile_truncated_domain_explicit_parent_fitness;
    use crate::structural_model::ChainStructuralModel;

    let severe_c170 = ExplicitParentGlocalCrop::from_counts(0, 170);

    // 1. Physical Zn2+ excision on Complete model -> abstains.
    let model_zn_exc = ChainStructuralModel {
        domain_completeness: DomainCompleteness::Complete,
        excised_active_sites: vec![ExcisedActiveSiteEntry {
            kind: ExcisedActiveSiteKind::HoloMetalSite,
            template_accession: "2CBA_A".to_owned(),
            site_label: "ZN".to_owned(),
            retained_donors: 0,
            total_donors: 3,
            spans: Vec::new(),
        }],
        ..ChainStructuralModel::default()
    };
    let mut out_zn_exc = rca2_make_scored_fixture(0, 0.0);
    reconcile_truncated_domain_explicit_parent_fitness(&model_zn_exc, severe_c170, &mut out_zn_exc);
    assert!(out_zn_exc.scored().is_none());

    // 2. Clean >= 30 aa intact-domain extraction (`Complete`, 0 excised sites) -> stays Scored.
    let model_clean = ChainStructuralModel {
        domain_completeness: DomainCompleteness::Complete,
        ..ChainStructuralModel::default()
    };
    let mut out_clean = rca2_make_scored_fixture(0, 0.0);
    reconcile_truncated_domain_explicit_parent_fitness(&model_clean, severe_c170, &mut out_clean);
    assert!(out_clean.scored().is_some());

    // 3. Clean >= 30 aa intact-domain extraction with IN-PLACE Zn2+ point substitution (`H94A`) -> stays Scored.
    let model_zn_sub = ChainStructuralModel {
        domain_completeness: DomainCompleteness::Complete,
        excised_active_sites: vec![ExcisedActiveSiteEntry {
            kind: ExcisedActiveSiteKind::HoloMetalSite,
            template_accession: "2CBA_A".to_owned(),
            site_label: "ZN".to_owned(),
            retained_donors: 2,
            total_donors: 3,
            spans: vec![cspan(94, 94)],
        }],
        ..ChainStructuralModel::default()
    };
    let mut out_zn_sub = rca2_make_scored_fixture(1, -4.8);
    reconcile_truncated_domain_explicit_parent_fitness(&model_zn_sub, severe_c170, &mut out_zn_sub);
    assert!(out_zn_sub.scored().is_some());

    // 4. Clean >= 30 aa intact-domain extraction with IN-PLACE AlkalineEarthHard (`CA`/`MG`) sidechain
    //    knockout causing backbone-carbonyl convergence loss (`retained + spans < total`, non-empty `spans`) -> stays Scored!
    let model_ca_sub = ChainStructuralModel {
        domain_completeness: DomainCompleteness::Complete,
        excised_active_sites: vec![ExcisedActiveSiteEntry {
            kind: ExcisedActiveSiteKind::HoloMetalSite,
            template_accession: "1CLL_A".to_owned(),
            site_label: "CA".to_owned(),
            retained_donors: 2,
            total_donors: 5,
            spans: vec![cspan(20, 20)],
        }],
        ..ChainStructuralModel::default()
    };
    let mut out_ca_sub = rca2_make_scored_fixture(1, -3.1);
    reconcile_truncated_domain_explicit_parent_fitness(&model_ca_sub, severe_c170, &mut out_ca_sub);
    assert!(out_ca_sub.scored().is_some());
}

fn open_live_sprot_audit_service() -> Option<(
    Arc<VaultReader<LocalMmapStorage>>,
    VaultService<LocalMmapStorage>,
)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("PVAULT_DATA_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(PathBuf::from("/build/data"));
    candidates.push(PathBuf::from("../../../data"));
    candidates.push(PathBuf::from("../../../../data"));
    let data_dir = candidates.into_iter().find(|p| {
        p.join("sprot2503.pvault").exists()
            && p.join("structures.p3d").exists()
            && p.join("pfam_a.pdom").exists()
            && p.join("models/pvtopo04_5fold.pvtopo").exists()
            && p.join("models/pvvep08_v82_poe_c2_fold1.pvvep").exists()
    })?;
    let reader = Arc::new(
        VaultReader::open(
            LocalMmapStorage::open(&data_dir.join("sprot2503.pvault")).expect("sprot"),
        )
        .expect("open sprot"),
    );
    let p3d = Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            LocalP3dMmapStorage::open(&data_dir.join("structures.p3d")).expect("p3d"),
        )
        .expect("open p3d"),
    );
    let topo = Arc::new(
        pvault_query::service::MappedPvTopoModel::open(
            &data_dir.join("models/pvtopo04_5fold.pvtopo"),
        )
        .expect("open pvtopo"),
    );
    let vep = Arc::new(
        pvault_query::service::MappedPvvepModel::open(
            &data_dir.join("models/pvvep08_v82_poe_c2_fold1.pvvep"),
        )
        .expect("open pvvep"),
    );
    let svc = VaultService::new(Arc::clone(&reader))
        .with_structure_vault(p3d)
        .with_topo_model(topo)
        .with_vep_model(vep);
    Some((reader, svc))
}

fn fetch_live_sprot_seq(reader: &VaultReader<LocalMmapStorage>, acc: &str) -> Option<String> {
    use pvault_query::reader::{LookupQuery, VaultLookupExt};
    let recs = reader
        .lookup_sequences(LookupQuery::ExactAccession(acc))
        .ok()?;
    let res = reader.decode_sequence(recs.first()?.seq_id).ok()?;
    Some(res.iter().map(|r| r.to_char()).collect())
}

#[test]
fn rca1_live_corpus_wt_sec_spi_and_sp_deletion_regression() {
    use pvault_core::biophysics::ExpressionHost;
    use pvault_core::epistasis::MutationalEffectClass;

    let Some((reader, svc)) = open_live_sprot_audit_service() else {
        return;
    };
    for (acc, intent, host) in [
        (
            "P62593",
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
        ),
        (
            "P01308",
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Mammalian,
        ),
        (
            "P02768",
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::Mammalian,
        ),
        (
            "P01730",
            ConstructCompartmentIntent::Membrane,
            ExpressionHost::Mammalian,
        ),
        (
            "P0A910",
            ConstructCompartmentIntent::Membrane,
            ExpressionHost::EColi,
        ),
    ] {
        let Some(seq) = fetch_live_sprot_seq(&reader, acc) else {
            continue;
        };
        let mut q = ConstructAuditQuery::new(&seq);
        q.parent = Some(acc);
        q.intent = intent;
        q.host = Some(host);
        let rep = svc.audit_construct(&q).expect("wt audit");
        let fit = rep.chains[0]
            .construct_fitness
            .as_ref()
            .unwrap_or_else(|| panic!("{acc} WT must have construct_fitness"));
        assert_eq!(fit.mutated_positions, 0, "{acc} WT mutated_positions");
        assert_eq!(fit.delta_e_total, 0.0, "{acc} WT delta_e_total");
        assert_eq!(
            fit.effect_class,
            Some(MutationalEffectClass::NearlyNeutral),
            "{acc}"
        );
        assert!(
            !rep.observations
                .iter()
                .any(|o| o.code == AuditObservationCode::EvolutionaryFitnessDestabilizing),
            "{acc} WT must not emit EVOLUTIONARY_FITNESS_DESTABILIZING"
        );
    }

    if let Some(p62593) = fetch_live_sprot_seq(&reader, "P62593") {
        let mut q = ConstructAuditQuery::new(&p62593[23..]);
        q.parent = Some("P62593");
        q.intent = ConstructCompartmentIntent::Secreted;
        q.host = Some(ExpressionHost::EColi);
        let rep = svc.audit_construct(&q).expect("p62593 del_sp audit");
        let fit = rep.chains[0]
            .construct_fitness
            .as_ref()
            .expect("P62593 SP-del fitness");
        assert_eq!(fit.mutated_positions, 23);
        assert!(fit.reference_pct_id < 100.0);
        assert!(fit.delta_e_total < -5.0);
        assert!(
            rep.observations
                .iter()
                .any(|o| o.code == AuditObservationCode::EvolutionaryFitnessDestabilizing)
        );
    }
}

#[test]
fn rca2_live_corpus_ca2_truncation_abstains_while_short_del_scores() {
    use crate::{AuditCheckStatus, AuditConflictCode, AuditSkippedCode};

    let Some((reader, svc)) = open_live_sprot_audit_service() else {
        return;
    };
    let Some(ca2) = fetch_live_sprot_seq(&reader, "P00918") else {
        return;
    };
    let mut q90 = ConstructAuditQuery::new(&ca2[..90]);
    q90.parent = Some("P00918");
    let rep90 = svc.audit_construct(&q90).expect("ca2[:90] audit");
    assert!(
        rep90
            .conflicts
            .iter()
            .any(|c| c.code == AuditConflictCode::TruncatedGlobularDomain)
    );
    assert!(rep90.chains[0].construct_fitness.is_none());
    assert!(
        rep90
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::EpistasisFitnessSkipped)
    );
    assert_ne!(
        rep90.audit_checks.mutational_fitness,
        AuditCheckStatus::NoModeledFlags
    );

    let mut q240 = ConstructAuditQuery::new(&ca2[..240]);
    q240.parent = Some("P00918");
    let rep240 = svc.audit_construct(&q240).expect("ca2[:240] audit");
    let fit240 = rep240.chains[0]
        .construct_fitness
        .as_ref()
        .expect("ca2[:240] 20-aa deletion must stay scored");
    assert_eq!(fit240.mutated_positions, 20);
    assert!(fit240.delta_e_total < 0.0);
}
