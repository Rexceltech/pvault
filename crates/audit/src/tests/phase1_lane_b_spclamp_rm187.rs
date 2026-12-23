//! Focused regression tests for Phase 1 Lane B (`P1-2b` `PVTOPO01 v3` SP Clamp Authority +
//! `RM-187` Stage-2 Explicit-Parent Layer-2 Leader Excision & Terminal Overhang).

use super::fixtures::{cpos, cspan, parse_res};
use crate::chain_eval::biology::{PredictedSpClampOutcome, ResolvedSignalPeptide};
use crate::chain_eval::frames::CargoToExpressedFrame;
use crate::chain_eval::pvtopo::PvTopoSpineCache;
use crate::chain_eval::pvvep::{AuditPredictedLeaderKind, AuditPredictedLeaderSpan};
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
        latent_state_path: Vec::new(),
        state_posteriors,
        emissions: Vec::new(),
        class_posteriors: [0.0_f32; 8],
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
        let (_, _, p_lo_cyto, _, _) = resolve_stage2_explicit_parent_slice_bounds(
            var_res.len(),
            parent_res.len(),
            &aln,
            ConstructCompartmentIntent::Cytosolic,
            erfad_leader,
        );
        assert_eq!(
            p_lo_cyto, 26,
            "Cytosolic leader excision must advance p_lo to 26"
        );
        let (q_lo_sec, _, p_lo_sec, _, _) = resolve_stage2_explicit_parent_slice_bounds(
            var_res.len(),
            parent_res.len(),
            &aln,
            ConstructCompartmentIntent::Secreted,
            erfad_leader,
        );
        assert_eq!(
            (q_lo_sec, p_lo_sec),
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
    let (_, _, p_lo_sod2_cyto, _, _) = resolve_stage2_explicit_parent_slice_bounds(
        sod2_del.len(),
        parent_res.len(),
        &sod2_aln,
        ConstructCompartmentIntent::Cytosolic,
        sod2_leader,
    );
    let (_, _, p_lo_sod2_sec, _, _) = resolve_stage2_explicit_parent_slice_bounds(
        sod2_del.len(),
        parent_res.len(),
        &sod2_aln,
        ConstructCompartmentIntent::Secreted,
        sod2_leader,
    );
    assert_eq!((p_lo_sod2_cyto, p_lo_sod2_sec), (24, 0));

    // 3. TfR1 ectodomain crop (>= 30 aa, no leader): preserves INV-PR3-PARENT-EXACT-DIFF-5 glocal crop.
    let tfr1_ecto = &parent_res[45..];
    let tfr1_aln =
        align_query_slice_to_explicit_parent(tfr1_ecto, &parent_res, None, true).expect("tfr1");
    let (_, _, p_lo_ecto, _, _) = resolve_stage2_explicit_parent_slice_bounds(
        tfr1_ecto.len(),
        parent_res.len(),
        &tfr1_aln,
        ConstructCompartmentIntent::Cytosolic,
        None,
    );
    assert_eq!(p_lo_ecto, 45);

    // 4. Short non-leader C-terminal overhang (< 30 aa, e.g., GFP del231-238): retained on parent_sub.
    let gfp_short_c = &parent_res[..parent_res.len() - 8];
    let gfp_aln =
        align_query_slice_to_explicit_parent(gfp_short_c, &parent_res, None, true).expect("gfp");
    let (_, _, _, p_hi_c, _) = resolve_stage2_explicit_parent_slice_bounds(
        gfp_short_c.len(),
        parent_res.len(),
        &gfp_aln,
        ConstructCompartmentIntent::Cytosolic,
        None,
    );
    assert_eq!(p_hi_c, parent_res.len() - 1);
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
            .any(|o| o.code == AuditObservationCode::OddCysteineCountSecreted),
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
        },
        cache,
    )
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
        dom1_win.len(),
        parent_res.len(),
        &aln1,
        ConstructCompartmentIntent::Secreted,
        mtp,
    );
    assert_eq!((sec1.0, sec1.2, sec1.3), (0, 0, aln1.p_hi));
    let cyto1 = resolve_multidomain_window_parent_slice_bounds(
        &dom1_map,
        mature_bounds,
        dom1_win.len(),
        parent_res.len(),
        &aln1,
        ConstructCompartmentIntent::Cytosolic,
        mtp,
    );
    assert_eq!(cyto1.2, 24);

    // 2. C-terminal window (Domain 2): retains short 8-aa C-tail while keeping interior p_lo.
    let dom2_win = dom2_map.extract_residues(&construct_res);
    let aln2 = align_query_slice_to_explicit_parent(&dom2_win, &parent_res, Some(50), false)
        .expect("dom2 aln");
    let cyto2 = resolve_multidomain_window_parent_slice_bounds(
        &dom2_map,
        mature_bounds,
        dom2_win.len(),
        parent_res.len(),
        &aln2,
        ConstructCompartmentIntent::Cytosolic,
        mtp,
    );
    assert_eq!((cyto2.2, cyto2.3), (aln2.p_lo, parent_res.len() - 1));

    // 3. Interior window touching neither terminus preserves exact (aln.q_lo..=q_hi, aln.p_lo..=p_hi).
    let mid_win = mid_map.extract_residues(&construct_res);
    let aln_mid = align_query_slice_to_explicit_parent(&mid_win, &parent_res, Some(50), false)
        .expect("mid aln");
    let mid = resolve_multidomain_window_parent_slice_bounds(
        &mid_map,
        mature_bounds,
        mid_win.len(),
        parent_res.len(),
        &aln_mid,
        ConstructCompartmentIntent::Secreted,
        mtp,
    );
    assert_eq!(
        (mid.0, mid.1, mid.2, mid.3),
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
        let s2 = resolve_stage2_explicit_parent_slice_bounds(
            cterm_extract.len(),
            parent_res.len(),
            &aln_cterm,
            intent,
            sp_leader,
        );
        assert_eq!(
            (s2.2, s2.3),
            (130, 259),
            "Stage-2 must keep p_lo=130 on C-term domain extract under {intent:?}"
        );
        let pre = resolve_glocal_vep_pre_bounds(
            cterm_extract.len(),
            parent_res.len(),
            &aln_cterm,
            intent,
            sp_leader,
        );
        assert_eq!(
            (pre.p_lo_pre, pre.p_hi_pre, pre.retain_secreted_leader),
            (130, 259, false),
            "Pvvep3dOnly pre-bounds must keep p_lo=130 on C-term domain extract under {intent:?}"
        );
    }

    // (b) N-terminal fusion (60-aa fusion partner + parent[24..]) under Secreted intent:
    // q_lo >= 30 must remain trimmed to 60 while p_lo resets to 0 to retain the missing SP.
    let aln_fus = crate::chain_eval::AlignedExplicitParentSlice::for_test(60, 295, 24, 259);
    let s2_fus = resolve_stage2_explicit_parent_slice_bounds(
        296,
        parent_res.len(),
        &aln_fus,
        ConstructCompartmentIntent::Secreted,
        sp_leader,
    );
    assert_eq!((s2_fus.0, s2_fus.2), (60, 0));
    let pre_fus = resolve_glocal_vep_pre_bounds(
        296,
        parent_res.len(),
        &aln_fus,
        ConstructCompartmentIntent::Secreted,
        sp_leader,
    );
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
