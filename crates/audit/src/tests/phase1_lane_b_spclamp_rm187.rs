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
        state_posteriors,
        emissions: vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; seq_len],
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
            && p.join("models/pvtopo01_v3_a1_5fold.pvtopo").exists()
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
            &data_dir.join("models/pvtopo01_v3_a1_5fold.pvtopo"),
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
