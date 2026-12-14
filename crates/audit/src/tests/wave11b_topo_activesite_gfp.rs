//! Wave 11b Deterministic `proptest` Suites & Targeted Regressions
//! (`INV-W11B-TOPO-ORIENTATION-ANCHOR-1`, `INV-W11B-ACTIVE-SITE-CLASS-2`,
//! `INV-W11B-PARENT-TEMPLATE-FITNESS-SSOT-3`, `INV-W11B-GFP-TRIAD-GUARD-4`).

use super::fixtures::{build_synthetic_precomputed_3d, cpos, cspan, default_motif_ctx, parse_res};
use crate::chain_eval::motifs::partition_chain_motifs;
use crate::chain_eval::pvtopo::{
    DisulfideSidednessAnchor, PVTOPO_ORIENTATION_MIN_CONFIDENCE, PvTopoSpineCache,
    evaluate_disulfide_sidedness_anchor,
};
use crate::chain_eval::{
    FitnessVerdict, SingleConstructGuardReconcileInput, SingleGuardReconcileAction,
    reconcile_single_construct_structural_guards_core,
};
use crate::cys_partition::{RedoxCxxcPolicy, RedoxCxxcScope};
use crate::structural_model::{
    Domain3dModality, DomainResidueMap, DomainTopologySpan, ProjectedDomain3d,
};
use crate::surface_and_rescue::apply_covalent_ptm_chromophore_gap_flags;
use proptest::prelude::*;
use pvault_3d::{DisulfideCysPairDto, ResidueSpatialHotspot};
use pvault_core::biophysics::pvtopo::{
    CrfState, ModalityRegime, PVTOPO_NUM_CRF_STATES, PvTopoPrediction, TopoProteinClass,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, MembraneNTermTopology, TmOrientation, TopologySpanDto,
    TopologySpanKind,
};
use pvault_core::epistasis::{
    ChromophoreTriadCheckMode, ConstructFitnessSummary, ConstructMutationEvent,
    EffectClassStructuralGuards, FitnessSource, MutationalEffectClass, MutationalEffectClassInput,
    PerResidue3dSiteTrack, Residue3dSiteEntry, Site1dFlags, is_gfp_chromophore_triplet,
};
use pvault_core::types::{Construct, ConstructSpan1, PolypeptideSlice, Residue};
use std::sync::Arc;

fn make_disulfide_pair(i1: u16, j1: u16) -> DisulfideCysPairDto {
    DisulfideCysPairDto {
        res_i_1based: cpos(i1),
        res_j_1based: cpos(j1),
        ca_distance_a: 5.2,
        cb_distance_a: 3.8,
    }
}

fn make_pvtopo_orientation_prediction(
    seq_len: usize,
    tm1_start0: usize,
    tm1_end0: usize,
    p_tm_in_to_out: f32,
    p_tm_out_to_in: f32,
    p_ntail_out: f32,
    p_ntail_in: f32,
) -> PvTopoPrediction {
    let mut state_path = vec![CrfState::Inside; seq_len];
    let mut state_posteriors = vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; seq_len];
    let tm_dir_state = if p_tm_in_to_out >= p_tm_out_to_in {
        CrfState::AlphaTmInToOut
    } else {
        CrfState::AlphaTmOutToIn
    };
    let ntail_state = if p_ntail_out >= p_ntail_in {
        CrfState::Outside
    } else {
        CrfState::Inside
    };
    for pos in 0..seq_len {
        if pos >= tm1_start0 && pos < tm1_end0 {
            state_path[pos] = tm_dir_state;
            state_posteriors[pos][CrfState::AlphaTmInToOut.index()] = p_tm_in_to_out;
            state_posteriors[pos][CrfState::AlphaTmOutToIn.index()] = p_tm_out_to_in;
        } else if pos < tm1_start0 {
            state_path[pos] = ntail_state;
            state_posteriors[pos][CrfState::Outside.index()] = p_ntail_out;
            state_posteriors[pos][CrfState::Inside.index()] = p_ntail_in;
        } else {
            // Post-TM1 opposite-side loop: verify RM-177 overhangs cannot corrupt TM1 polarity.
            state_path[pos] = if ntail_state == CrfState::Outside {
                CrfState::Inside
            } else {
                CrfState::Outside
            };
            state_posteriors[pos][CrfState::Outside.index()] = p_ntail_in;
            state_posteriors[pos][CrfState::Inside.index()] = p_ntail_out;
        }
    }
    PvTopoPrediction {
        primary_class: TopoProteinClass::AlphaTm,
        sorting_signal: None,
        cleavage_end0: None,
        alpha_tm_spans: Vec::new(),
        beta_omp_spans: Vec::new(),
        state_path,
        state_posteriors,
        emissions: vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; seq_len],
        regime: ModalityRegime::Seq1dOnly,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 1.0,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Wave 11b Proptest Suite 1 (`INV-W11B-TOPO-ORIENTATION-ANCHOR-1`):
    /// Verifies (a) 3D disulfide sidedness parity (`even` -> `NOut`, `odd` -> `NIn`,
    /// conflicting both-sides / cross-TM pair -> `Indeterminate`, metal/inside-TM exclusion),
    /// (b) Chow reject-option `PVTOPO01` confidence floor (`>= 0.85` vs `< 0.85` -> `Indeterminate`)
    /// with `RM-177` overhang immunity and stripped N-tag exclusion, and
    /// (c) N-glyc sequon preservation whenever orientation abstains to `Indeterminate`.
    #[test]
    fn prop_wave11b_disulfide_sidedness_and_pvtopo_confidence_abstention(
        has_active_sp in any::<bool>(),
        mode in 0u8..6u8,
        p_dominant_pct in 50u8..=100u8,
        ntail_out_dominant in any::<bool>(),
        tag_offset in 0usize..=20usize,
    ) {
        // Construct a 200-aa 2-TM architecture: TM1 = 41..=60, TM2 = 121..=140.
        // Segments: seg0 = 1..=40 (even), seg1 = 61..=120 (odd), seg2 = 141..=200 (even).
        let tm_spans = vec![cspan(41, 60), cspan(121, 140)];
        let (pairs, metal_res, expected_anchor) = match mode {
            0 => (vec![make_disulfide_pair(10, 25)], vec![], DisulfideSidednessAnchor::ConsistentOutsideEven),
            1 => (vec![make_disulfide_pair(70, 95)], vec![], DisulfideSidednessAnchor::ConsistentOutsideOdd),
            2 => (
                vec![make_disulfide_pair(10, 25), make_disulfide_pair(70, 95)],
                vec![],
                DisulfideSidednessAnchor::Conflicting,
            ),
            3 => (
                // Cross-TM pair bridging seg0 (even) and seg1 (odd) -> Conflicting.
                vec![make_disulfide_pair(20, 80)],
                vec![],
                DisulfideSidednessAnchor::Conflicting,
            ),
            4 => (
                // Metal-coordinated cytosolic pair must be ignored -> None.
                vec![make_disulfide_pair(70, 85)],
                vec![cpos(70)],
                DisulfideSidednessAnchor::None,
            ),
            _ => (
                // Pair touching a residue inside TM1 must be ignored -> None.
                vec![make_disulfide_pair(50, 80)],
                vec![],
                DisulfideSidednessAnchor::None,
            ),
        };
        let anchor = evaluate_disulfide_sidedness_anchor(
            &pairs,
            &tm_spans,
            &metal_res,
            &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
        );
        prop_assert_eq!(anchor, expected_anchor);

        // Build PVTOPO01 prediction in cargo coordinates (200 aa) and rebase by `tag_offset` into
        // `eval_len = tag_offset + 200` coordinates (mirrors stripped N-terminal tag rebasing).
        let p_dom = f32::from(p_dominant_pct) / 100.0;
        let p_other = (1.0 - p_dom).max(0.0);
        let (p_in2out, p_out2in, p_out, p_in) = if ntail_out_dominant {
            (p_other, p_dom, p_dom, p_other)
        } else {
            (p_dom, p_other, p_other, p_dom)
        };
        let eval_len = tag_offset + 200;
        let pred = make_pvtopo_orientation_prediction(
            200,
            40,
            60,
            p_in2out,
            p_out2in,
            p_out,
            p_in,
        );
        let tag_offset_u16 = u16::try_from(tag_offset).expect("tag_offset u16");
        let cache = PvTopoSpineCache::from_cargo_prediction(&pred, tag_offset_u16, eval_len, None);
        let shifted_tm_spans: Vec<ConstructSpan1> = tm_spans
            .iter()
            .map(|s| cspan(s.start_1based() + tag_offset_u16, s.end_1based() + tag_offset_u16))
            .collect();
        let resolved = cache.n_term_membrane_topology(&shifted_tm_spans, has_active_sp, anchor);

        if has_active_sp {
            prop_assert_eq!(resolved, MembraneNTermTopology::LumenalOrPeriplasmicOutside);
            prop_assert_eq!(TmOrientation::from(resolved), TmOrientation::NOut);
        } else if let Some(anchored) = anchor.resolve_topology() {
            prop_assert_eq!(resolved, anchored);
        } else {
            // Note: u8 quantization (`round(p * 255) / 255`) has max error 0.5/255 < 0.002.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "p_dom is in [0.50, 1.00], so round(p_dom * 255.0) fits in u8"
            )]
            let q_u8 = (p_dom * 255.0).round() as u8;
            let q_dom = f32::from(q_u8) / 255.0;
            if q_dom >= PVTOPO_ORIENTATION_MIN_CONFIDENCE {
                let expected = if ntail_out_dominant {
                    MembraneNTermTopology::LumenalOrPeriplasmicOutside
                } else {
                    MembraneNTermTopology::CytosolicInside
                };
                prop_assert_eq!(resolved, expected);
            } else {
                prop_assert_eq!(resolved, MembraneNTermTopology::Indeterminate);
                prop_assert_eq!(TmOrientation::from(resolved), TmOrientation::Indeterminate);
            }
        }

        // When orientation is Indeterminate, N-glyc filtering via `partition_chain_motifs` MUST
        // preserve sequons on BOTH sides (even seg0 & odd seg1 & even seg2).
        if resolved == MembraneNTermTopology::Indeterminate {
            let mut seq = vec![Residue::A; 200];
            for start0 in [11usize, 87, 159] {
                seq[start0] = Residue::N;
                seq[start0 + 1] = Residue::G;
                seq[start0 + 2] = Residue::T;
            }
            let tm_dtos: Vec<TopologySpanDto> = tm_spans
                .iter()
                .map(|&span| TopologySpanDto {
                    kind: TopologySpanKind::TransmembraneHelix,
                    span,
                    peak_score: 2.5,
                    provenance: None,
                    oligomer_state: None,
                    heptad_stutters: None,
                })
                .collect();
            let mut mctx = default_motif_ctx(
                PolypeptideSlice::full_length(&seq),
                ConstructCompartmentIntent::Membrane,
            );
            mctx.topology_spans = &tm_dtos;
            mctx.raw_membrane_n_term_topology = resolved;
            let part = partition_chain_motifs(&[], &mctx);
            prop_assert_eq!(part.nglyc_sequon_spans, vec![cspan(12, 14), cspan(88, 90), cspan(160, 162)]);
        }
    }

    /// Wave 11b Proptest Suite 2 (`INV-W11B-ACTIVE-SITE-CLASS-2`):
    /// Exhaustive 9-state `MutationalEffectClass::classify` totality, strict precedence
    /// (`breaks_3d_disulfide` > `ActiveSiteDisruption` for `composite < -1.0` > `Destabilizing3d`
    /// > `CovalentPtmGap`), zero false `ActiveSiteDisruption` at `composite >= -1.0`, and
    /// exact 3-variant `is_deleterious()` partition.
    #[test]
    fn prop_wave11b_active_site_disruption_totality_and_precedence(
        comp_tenths in -80i16..=40i16,
        msa_tenths in prop::option::of(-80i16..=40i16),
        s3d_tenths in prop::option::of(-80i16..=40i16),
        src_idx in 0u8..4u8,
        guard_bits in 0u8..32u8,
    ) {
        let composite_score = f32::from(comp_tenths) * 0.1;
        let msa_total_delta_e = msa_tenths.map(|v| f32::from(v) * 0.1);
        let struct3d_delta_e = s3d_tenths.map(|v| f32::from(v) * 0.1);
        let fitness_source = match src_idx {
            0 => FitnessSource::PvvepDual3dEvo,
            1 => FitnessSource::PvvepEvoOnly,
            2 => FitnessSource::Pvvep3dOnly,
            _ => FitnessSource::AnalyticalMsaFallback,
        };
        let mut guards = EffectClassStructuralGuards::EMPTY;
        if (guard_bits & 1) != 0 {
            guards = guards.with_disulfide_break();
        }
        if (guard_bits & 2) != 0 {
            guards = guards.with_metal_ligand();
        }
        if (guard_bits & 4) != 0 {
            guards = guards.with_covalent_ptm_gap();
        }
        if (guard_bits & 8) != 0 {
            guards = guards.with_unmodeled_3d_gap();
        }
        if (guard_bits & 16) != 0 {
            guards = guards.with_active_site();
        }

        let cls = MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score,
            msa_total_delta_e,
            struct3d_delta_e,
            fitness_source,
            guards,
        });

        // 1. Disulfide break ALWAYS wins as Destabilizing3d (e.g. TEM-1 C75A).
        if guards.breaks_3d_disulfide() {
            prop_assert_eq!(cls, MutationalEffectClass::Destabilizing3d);
        } else if composite_score < -1.0
            && (guards.hits_active_site() || guards.hits_metal_ligand())
        {
            // 2. Catalytic active-site or direct 3D metal ligand disruption with composite < -1.0
            //    wins as ActiveSiteDisruption BEFORE finite_3d < -1.0 (TEM-1 S68A/K71A/E164A, CA2 H94A).
            prop_assert_eq!(cls, MutationalEffectClass::ActiveSiteDisruption);
        } else {
            // 3. ActiveSiteDisruption is NEVER emitted without composite < -1.0 and active/metal guard.
            prop_assert_ne!(cls, MutationalEffectClass::ActiveSiteDisruption);
        }

        // 4. Exact 3-variant is_deleterious partition.
        prop_assert_eq!(
            cls.is_deleterious(),
            matches!(
                cls,
                MutationalEffectClass::Destabilizing3d
                    | MutationalEffectClass::ActiveSiteDisruption
                    | MutationalEffectClass::EvolutionarilyIntolerant
            )
        );
    }

    /// Wave 11b Proptest Suite 3 (`INV-W11B-GFP-TRIAD-GUARD-4`):
    /// Biochemically exact GFP `PF01353` `[STG]YG` chromophore triad preservation vs. disruption
    /// across both `BatchParentTrack` (substitutions, deletions, flanking vs. internal insertions)
    /// and `ExpressedConstructTrack` (including Evo/MSA fallback conservation and `Pvvep3dOnly`
    /// fail-closed abstention).
    #[test]
    fn prop_wave11b_gfp_chromophore_triad_preservation_vs_disruption(
        wt_p0_idx in 0usize..3usize,
        edit_kind in 0u8..8u8,
        evo_indep_tenths in -70i16..=-20i16,
        evo_epi_tenths in -20i16..=5i16,
        is_3d_only in any::<bool>(),
    ) {
        let wt_p0 = [Residue::S, Residue::T, Residue::G][wt_p0_idx];
        let mut parent = vec![Residue::A; 40];
        // Chromophore triad at 0-based indices 15, 16, 17 (`[STG]YG`).
        parent[15] = wt_p0;
        parent[16] = Residue::Y;
        parent[17] = Residue::G;

        let mut track = PerResidue3dSiteTrack::empty(40);
        for entry in &mut track.entries[15..=17] {
            *entry = Residue3dSiteEntry {
                flags: Site1dFlags::COVALENT_PTM_CHROMOPHORE,
                ..Residue3dSiteEntry::default()
            };
        }

        // Construct batch event + expressed mutant for each biochemical case (1-based event coords).
        let (event, mut_sub, expressed, expect_disrupted) = match edit_kind {
            0 => {
                // Preserving pos0 substitution: S->T, T->G, G->S (still canonical [STG]YG).
                let alt = [Residue::T, Residue::G, Residue::S][wt_p0_idx];
                let mut e = parent.clone();
                e[15] = alt;
                (
                    ConstructMutationEvent::Sub { pos1: cpos(16) },
                    vec![(15usize, u8::try_from(alt.as_usize()).expect("aa u8"))],
                    e,
                    false,
                )
            }
            1 => {
                // Breaking pos0 substitution: [STG] -> A (AYG cannot cyclize).
                let mut e = parent.clone();
                e[15] = Residue::A;
                (
                    ConstructMutationEvent::Sub { pos1: cpos(16) },
                    vec![(15usize, u8::try_from(Residue::A.as_usize()).expect("aa u8"))],
                    e,
                    true,
                )
            }
            2 => {
                // Breaking pos0 substitution: [STG] -> P (PYG cannot cyclize).
                let mut e = parent.clone();
                e[15] = Residue::P;
                (
                    ConstructMutationEvent::Sub { pos1: cpos(16) },
                    vec![(15usize, u8::try_from(Residue::P.as_usize()).expect("aa u8"))],
                    e,
                    true,
                )
            }
            3 => {
                // Breaking pos1 substitution: Y66A.
                let mut e = parent.clone();
                e[16] = Residue::A;
                (
                    ConstructMutationEvent::Sub { pos1: cpos(17) },
                    vec![(16usize, u8::try_from(Residue::A.as_usize()).expect("aa u8"))],
                    e,
                    true,
                )
            }
            4 => {
                // Breaking pos2 substitution: G67A.
                let mut e = parent.clone();
                e[17] = Residue::A;
                (
                    ConstructMutationEvent::Sub { pos1: cpos(18) },
                    vec![(17usize, u8::try_from(Residue::A.as_usize()).expect("aa u8"))],
                    e,
                    true,
                )
            }
            5 => {
                // Breaking deletion inside triad: Y66del (1-based pos 17..=17).
                let mut e = parent.clone();
                e.remove(16);
                (
                    ConstructMutationEvent::DelSpan { start1: 17, end1: 17 },
                    vec![],
                    e,
                    true,
                )
            }
            6 => {
                // Strictly-internal insertion after 1-based pos 16 (between pos0 and pos1) splits triad.
                let mut e = parent.clone();
                e.insert(16, Residue::L);
                (
                    ConstructMutationEvent::InsJunction { after_pos1: 16, inserted_len: 1 },
                    vec![],
                    e,
                    true,
                )
            }
            _ => {
                // Flanking insertion immediately BEFORE pos0 (after_pos1 == 15) keeps triad intact!
                let mut e = parent.clone();
                e.insert(15, Residue::L);
                (
                    ConstructMutationEvent::InsJunction { after_pos1: 15, inserted_len: 1 },
                    vec![],
                    e,
                    false,
                )
            }
        };

        // 1. BatchParentTrack check.
        let batch_mode = ChromophoreTriadCheckMode::BatchParentTrack {
            parent_cargo_residues: &parent,
            cargo_offset0: 0,
            cargo_subs: &mut_sub,
        };
        let batch_guards = track.extract_structural_guards_for_events_with_mode(
            &[event],
            parent.len(),
            0,
            parent.len(),
            batch_mode,
        );
        prop_assert_eq!(batch_guards.hits_covalent_ptm_gap(), expect_disrupted);
        prop_assert_eq!(
            track.all_events_hit_disrupted_chromophore_triad_aligned(
                &[event],
                parent.len(),
                0,
                parent.len(),
                batch_mode,
            ),
            expect_disrupted
        );

        // 2. Single-construct ExpressedConstructTrack reconciliation + Evo/MSA fallback & 3D-only fail-closed.
        let evo_indep = f32::from(evo_indep_tenths) * 0.1;
        let evo_epi = f32::from(evo_epi_tenths) * 0.1;
        let evo_tot = evo_indep + evo_epi;
        // Build expressed-aligned site track (mirrors Stage-3 expressed projection for same-length subs).
        if expressed.len() == parent.len() {
            let mut summary = ConstructFitnessSummary {
                mutated_positions: 1,
                delta_e_indep: 0.4,
                delta_e_epistatic: 0.0,
                delta_e_total: if is_3d_only { 1.24 } else { -0.4 },
                struct3d_delta_e: Some(1.24),
                fitness_source: Some(if is_3d_only {
                    FitnessSource::Pvvep3dOnly
                } else {
                    FitnessSource::PvvepDual3dEvo
                }),
                effect_class: Some(MutationalEffectClass::Beneficial),
                ..Default::default()
            };
            let mut verdict = FitnessVerdict::NeutralOrBeneficial;
            let action = reconcile_single_construct_structural_guards_core(
                &SingleConstructGuardReconcileInput {
                    expressed: &expressed,
                    parent: &parent,
                    site_track: &track,
                    domains: &[],
                    parent_fitness_3d: None,
                    p3d_reader: None,
                    redox_ctx: crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
                    parent_pf01353_spans: &[cspan(1, 40)],
                    unblended_msa_indep: (!is_3d_only).then_some(evo_indep),
                    unblended_msa_total: (!is_3d_only).then_some(evo_tot),
                    stage2_guards: EffectClassStructuralGuards::EMPTY,
                },
                &mut summary,
                &mut verdict,
            );
            if expect_disrupted {
                if is_3d_only {
                    prop_assert_eq!(action, SingleGuardReconcileAction::AbstainCovalentPtmGap3dOnly);
                } else {
                    prop_assert_eq!(action, SingleGuardReconcileAction::KeepScored);
                    prop_assert_eq!(summary.effect_class, Some(MutationalEffectClass::CovalentPtmGap));
                    prop_assert_eq!(summary.struct3d_delta_e, None);
                    prop_assert!((summary.delta_e_total - evo_tot).abs() < 1e-4);
                    prop_assert!(((summary.delta_e_indep + summary.delta_e_epistatic) - summary.delta_e_total).abs() < 1e-4);
                    prop_assert!(summary.delta_e_total < -1.0);
                }
            } else {
                prop_assert_eq!(action, SingleGuardReconcileAction::KeepScored);
                prop_assert_eq!(summary.effect_class, Some(MutationalEffectClass::Beneficial));
                prop_assert_eq!(summary.struct3d_delta_e, Some(1.24));
            }
        }
    }
}

#[test]
fn wave11b_beta_lactamase_omega_loop_motif_hits_tem1_e164() {
    // Class-A β-lactamase Ω-loop motif (`[DE]-R-[WYF]-E-[PT]-[DEQ]-L-N`) matches TEM-1 E164.
    let omega_motif = pvault_core::prosite::CURATED_MOTIFS
        .iter()
        .find(|m| m.id == "beta_lactamase_a_omega")
        .expect("beta_lactamase_a_omega curated motif");
    let tem1_omega = parse_res("RLDRWEPELNEAI");
    let control_seq = parse_res("AAAAAAAALLLLLL");
    let compiled = pvault_core::prosite::PrositePattern::compile(omega_motif.pattern)
        .expect("valid prosite pattern");
    let hits = compiled.find_all_spans(PolypeptideSlice::full_length(&tem1_omega));
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].start_pos.get(), hits[0].end_pos.get()), (3, 10)); // DRWEPELN covering catalytic Glu166 (TEM-1 E164)
    assert!(
        compiled
            .find_all_spans(PolypeptideSlice::full_length(&control_seq))
            .is_empty()
    );
}

#[test]
fn wave11b_buried_gfp_pf01353_excludes_surface_tyg_turn() {
    // Buried modeled-backbone experimental PF01353 GFP flags interior S65-Y66-G67 ([bnd, bnd, core])
    // while excluding exterior surface T38-Y39-G40 ([surf, bnd, bnd]).
    assert!(is_gfp_chromophore_triplet(
        Residue::S,
        Residue::Y,
        Residue::G
    ));
    assert!(is_gfp_chromophore_triplet(
        Residue::T,
        Residue::Y,
        Residue::G
    ));
    assert!(!is_gfp_chromophore_triplet(
        Residue::S,
        Residue::A,
        Residue::G
    ));

    let mut seq = parse_res(&"A".repeat(80));
    // Surface TYG at 0-based 10..12
    seq[10] = Residue::T;
    seq[11] = Residue::Y;
    seq[12] = Residue::G;
    // Buried SYG at 0-based 50..52
    seq[50] = Residue::S;
    seq[51] = Residue::Y;
    seq[52] = Residue::G;
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &seq,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); 80],
    );
    let mut tpl_raw = build_synthetic_precomputed_3d(&seq, atoms, None);
    tpl_raw.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    let tpl = Arc::new(tpl_raw);
    let mut per_res_hse = vec![
        ResidueSpatialHotspot {
            residue_idx: 1,
            hse_up: 4,
            hse_down: 4,
            coord_8a: 4,
            coord_10a: 8,
            shannon_entropy_bits: 0.0,
            contact_entropy_8a: 0.0,
            quadrant: pvault_3d::HotspotQuadrant::BuriedVariable,
            sap_8a: 0.0,
            cys_redox_state: None,
        };
        80
    ];
    // Exterior surface turn: [surf (4), bnd (14), bnd (14)]
    per_res_hse[10].hse_up = 4;
    per_res_hse[11].hse_up = 14;
    per_res_hse[12].hse_up = 14;
    // Interior chromophore: [bnd (16), bnd (18), core (24)]
    per_res_hse[50].hse_up = 16;
    per_res_hse[51].hse_up = 18;
    per_res_hse[52].hse_up = 24;

    let dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, 80)),
        residue_map: DomainResidueMap::identity(80),
        template: Arc::clone(&tpl),
        projection: crate::projection::AtomConstructProjection::<Construct>::identity(80),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse,
        modality: Domain3dModality::classify(&tpl, false),
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
    };
    let labeled = vec![crate::linkers_orthologs::LabeledDomainSpan {
        span: cspan(1, 80),
        family_name: Some("PF01353".to_owned()),
        canonical_len_bounds: None,
    }];
    let mut track = PerResidue3dSiteTrack::empty(80);
    apply_covalent_ptm_chromophore_gap_flags(&dom, &seq, None, &labeled, &mut track);

    for (offset, entry) in track.entries[10..=12].iter().enumerate() {
        let p = 10 + offset;
        assert!(
            !entry.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE),
            "surface TYG at pos {p} must NOT be flagged as chromophore"
        );
    }
    for (offset, entry) in track.entries[50..=52].iter().enumerate() {
        let p = 50 + offset;
        assert!(
            entry.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE),
            "buried PF01353 SYG at pos {p} MUST be flagged as chromophore"
        );
    }
}

fn make_buried_sy_g_template_and_domain(
    seq: &[Residue],
    buried_start0: usize,
) -> (
    Arc<pvault_query::service::discovery::PrecomputedCluster3d>,
    ProjectedDomain3d,
) {
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        seq,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); seq.len()],
    );
    let mut tpl_raw = build_synthetic_precomputed_3d(seq, atoms, None);
    tpl_raw.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    let tpl = Arc::new(tpl_raw);
    let mut per_res_hse = vec![
        ResidueSpatialHotspot {
            residue_idx: 1,
            hse_up: 4,
            hse_down: 4,
            coord_8a: 4,
            coord_10a: 8,
            shannon_entropy_bits: 0.0,
            contact_entropy_8a: 0.0,
            quadrant: pvault_3d::HotspotQuadrant::BuriedVariable,
            sap_8a: 0.0,
            cys_redox_state: None,
        };
        seq.len()
    ];
    per_res_hse[buried_start0].hse_up = 16;
    per_res_hse[buried_start0 + 1].hse_up = 18;
    per_res_hse[buried_start0 + 2].hse_up = 24;
    let len_u16 = u16::try_from(seq.len()).expect("len u16");
    let dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, len_u16)),
        residue_map: DomainResidueMap::identity(seq.len()),
        template: Arc::clone(&tpl),
        projection: crate::projection::AtomConstructProjection::<Construct>::identity(seq.len()),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse,
        modality: Domain3dModality::classify(&tpl, false),
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
    };
    (tpl, dom)
}

#[test]
fn wave11b_chimera_non_pf01353_partner_syg_and_insertion_parity_guards() {
    // 1. Multi-domain GFP+partner chimera: PF01353 spans aa 1..=60, non-PF01353 partner spans
    //    aa 61..=120 with a buried SYG at 0-based 90..=92. Mutating partner Y91A MUST NOT fire
    //    CovalentPtmGap.
    let mut chimera_parent = parse_res(&"A".repeat(120));
    chimera_parent[20] = Residue::S;
    chimera_parent[21] = Residue::Y;
    chimera_parent[22] = Residue::G;
    chimera_parent[90] = Residue::S;
    chimera_parent[91] = Residue::Y;
    chimera_parent[92] = Residue::G;
    let (_partner_tpl, partner_dom) = make_buried_sy_g_template_and_domain(&chimera_parent, 90);
    let mut partner_mut = chimera_parent.clone();
    partner_mut[91] = Residue::A;
    let mut sum_partner = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -2.0,
        struct3d_delta_e: Some(-1.8),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::Destabilizing3d),
        ..Default::default()
    };
    let mut verd_partner = FitnessVerdict::DeleteriousWarning;
    let act_partner = reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &partner_mut,
            parent: &chimera_parent,
            site_track: &PerResidue3dSiteTrack::empty(120),
            domains: std::slice::from_ref(&partner_dom),
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            parent_pf01353_spans: &[cspan(1, 60)],
            unblended_msa_indep: Some(-2.0),
            unblended_msa_total: Some(-2.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_partner,
        &mut verd_partner,
    );
    assert_eq!(act_partner, SingleGuardReconcileAction::KeepScored);
    assert_eq!(
        sum_partner.effect_class,
        Some(MutationalEffectClass::Destabilizing3d),
        "buried SYG in non-PF01353 partner domain must NOT trigger CovalentPtmGap"
    );
}

fn make_diverse_gfp_test_parent(len: usize, triad_start0: usize) -> Vec<Residue> {
    const NON_TRIAD_AA: [Residue; 16] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::V,
        Residue::W,
    ];
    let mut seq: Vec<Residue> = (0..len)
        .map(|i| NON_TRIAD_AA[(i * 7 + 3) % NON_TRIAD_AA.len()])
        .collect();
    seq[triad_start0] = Residue::S;
    seq[triad_start0 + 1] = Residue::Y;
    seq[triad_start0 + 2] = Residue::G;
    seq
}

#[test]
fn wave11b_chromophore_insertion_parity_mixed_does_not_abstain() {
    let chimera_parent = make_diverse_gfp_test_parent(120, 20);
    // Mixed chromophore substitution + external insertion (`Y22A + ins100L`) under Pvvep3dOnly
    // must NOT falsely abstain to AbstainCovalentPtmGap3dOnly because an external edit exists.
    let (gfp_tpl, gfp_dom) = make_buried_sy_g_template_and_domain(&chimera_parent, 20);
    let mut mixed_expr = chimera_parent.clone();
    mixed_expr[21] = Residue::A;
    mixed_expr.insert(100, Residue::L);
    let mut sum_mixed = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_total: -0.4,
        struct3d_delta_e: Some(-0.4),
        fitness_source: Some(FitnessSource::Pvvep3dOnly),
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        ..Default::default()
    };
    let mut verd_mixed = FitnessVerdict::NeutralOrBeneficial;
    let act_mixed = reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &mixed_expr,
            parent: &chimera_parent,
            site_track: &PerResidue3dSiteTrack::empty(mixed_expr.len()),
            domains: std::slice::from_ref(&gfp_dom),
            parent_fitness_3d: Some(gfp_tpl.as_ref()),
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            parent_pf01353_spans: &[cspan(1, 60)],
            unblended_msa_indep: None,
            unblended_msa_total: None,
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_mixed,
        &mut verd_mixed,
    );
    assert_eq!(
        act_mixed,
        SingleGuardReconcileAction::KeepScored,
        "Y22A + external ins100L must NOT falsely trigger AbstainCovalentPtmGap3dOnly"
    );
}

#[test]
fn wave11b_cross_template_chromophore_insertion_fails_closed_under_3d_only() {
    let chimera_parent = make_diverse_gfp_test_parent(120, 20);
    let (gfp_tpl, gfp_dom) = make_buried_sy_g_template_and_domain(&chimera_parent, 20);
    // Pure strictly-internal chromophore insertion (`ins21_22L`) with empty expressed site_track
    // (cross-template mismatch: expressed site_track is unflagged while parent_fitness_3d is an
    // experimental CRO-gap template or buried PF01353 domain) MUST fail closed to
    // AbstainCovalentPtmGap3dOnly under Pvvep3dOnly.
    let mut cro_gap_seq = chimera_parent.clone();
    cro_gap_seq.drain(20..=22); // 3-aa experimental CRO backbone gap at parent pos 20..=22
    let cro_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &cro_gap_seq,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); cro_gap_seq.len()],
    );
    let mut cro_tpl_raw = build_synthetic_precomputed_3d(&cro_gap_seq, cro_atoms, None);
    cro_tpl_raw.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    let cro_tpl = Arc::new(cro_tpl_raw);

    let mut ins_expr = chimera_parent.clone();
    ins_expr.insert(21, Residue::L);
    let mut sum_ins_3d = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: 0.8,
        struct3d_delta_e: Some(0.8),
        fitness_source: Some(FitnessSource::Pvvep3dOnly),
        effect_class: Some(MutationalEffectClass::Beneficial),
        ..Default::default()
    };
    let mut verd_ins_3d = FitnessVerdict::NeutralOrBeneficial;
    let act_ins_3d = reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &ins_expr,
            parent: &chimera_parent,
            site_track: &PerResidue3dSiteTrack::empty(ins_expr.len()),
            domains: &[],
            parent_fitness_3d: Some(cro_tpl.as_ref()),
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            parent_pf01353_spans: &[cspan(1, 60)],
            unblended_msa_indep: None,
            unblended_msa_total: None,
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_ins_3d,
        &mut verd_ins_3d,
    );
    assert_eq!(
        act_ins_3d,
        SingleGuardReconcileAction::AbstainCovalentPtmGap3dOnly,
        "cross-template pure strictly-internal chromophore insertion under Pvvep3dOnly must fail closed"
    );

    // Also verify buried modeled-backbone PF01353 domain (HSE reuse path) catches ins21_22L.
    let mut sum_ins_dom = sum_ins_3d.clone();
    let mut verd_ins_dom = FitnessVerdict::NeutralOrBeneficial;
    let act_ins_dom = reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &ins_expr,
            parent: &chimera_parent,
            site_track: &PerResidue3dSiteTrack::empty(ins_expr.len()),
            domains: std::slice::from_ref(&gfp_dom),
            parent_fitness_3d: Some(gfp_tpl.as_ref()),
            p3d_reader: None,
            redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            parent_pf01353_spans: &[cspan(1, 60)],
            unblended_msa_indep: None,
            unblended_msa_total: None,
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_ins_dom,
        &mut verd_ins_dom,
    );
    assert_eq!(
        act_ins_dom,
        SingleGuardReconcileAction::AbstainCovalentPtmGap3dOnly,
        "buried PF01353 domain HSE reuse path must also catch pure strictly-internal chromophore insertion"
    );
}
