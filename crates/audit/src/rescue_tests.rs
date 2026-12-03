use super::*;

#[test]
fn serp_colloidal_filtering_runs_before_max_patches_truncation() {
    // Construct a chain with:
    // - 4 higher-scoring 3-residue `EEE` patches (removing 3 negative charges collapses net
    //   charge from -4 toward ~-1 right into the pH 7.4 pI crash zone -> colloidal-blocked!)
    // - 1 lower-scoring 2-residue neutral `QQA` patch (5th by Derewenda score, zero charge
    //   change -> colloidal-safe!).
    // Also add 9 buried/spacer K + 3 buried H residues so initial state is Safe (pI ~ 5.57)
    // and neutralizing ANY single EEE patch lands at pI ~ 7.08 inside [6.90, 7.90]
    // -> colloidal-blocked under canonical Bjellqvist SSOT!
    let seq_str = "AAKAAEEEAAKAAEEEAAKAAEEEAAKAAEEEAAKAAKAAKAAKAAKAAHHHAAQQA";
    let construct_residues: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect();
    let n = construct_residues.len();
    let atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let x = (i as f32) * 3.8;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, -1.5, 0.0],
            }
        })
        .collect();
    let hse_sap_slice: Vec<pvault_3d::ResidueSpatialHotspot> = (0..n)
        .map(|i| pvault_3d::ResidueSpatialHotspot {
            residue_idx: u16::try_from(i).expect("idx"),
            hse_up: if matches!(construct_residues[i], Residue::K | Residue::H) {
                14 // buried spacer K/H so neither is picked as a SERp residue
            } else {
                3
            },
            hse_down: 3,
            coord_8a: 3,
            coord_10a: 6,
            shannon_entropy_bits: 2.2,
            contact_entropy_8a: 2.2,
            quadrant: pvault_3d::HotspotQuadrant::SurfaceMutable,
            sap_8a: 0.10,
            cys_redox_state: None,
        })
        .collect();
    let priors: Vec<pvault_3d::ResidueEvolutionaryPrior> = construct_residues
        .iter()
        .enumerate()
        .map(|(i, &wt)| pvault_3d::ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
            wt_residue: wt,
            shannon_entropy_bits: 2.2,
            occupancy: 0.95,
            has_msa_coverage: true,
            ..pvault_3d::ResidueEvolutionaryPrior::default()
        })
        .collect();

    // Confirm raw untruncated scored pool has 5 patches with the 4 `EEE` patches ranked #1..#4
    // and the neutral `QQA` patch ranked #5.
    let scored = pvault_3d::detect_serp_crystallization_patches_scored(
        &atoms0,
        &hse_sap_slice,
        &priors,
        pvault_3d::PerResidue3dQuality::Unannotated,
        &[],
    );
    assert_eq!(
        scored.len(),
        5,
        "Expected 4 EEE + 1 QQA patches: {scored:?}"
    );
    assert!(
        scored[..4].iter().all(|(_, p)| p.motif.contains("EEE")),
        "Top 4 ranked patches must be the 3-mutation EEE patches: {scored:?}"
    );
    assert!(
        scored[4].1.motif.contains("QQ"),
        "5th ranked patch must be the neutral QQ patch: {scored:?}"
    );

    let (filtered, abstention) = merge_unified_serp_patches(
        scored,
        UnifiedSerpDepthSummary {
            any_globular_domain: true,
            any_globular_deep_clade: true,
            any_real_clade: true,
            max_shallow_neff: 0.0,
            max_shallow_rows: 0,
        },
        &construct_residues,
        0,
        pvault_3d::MAX_REPORTED_SERP_PATCHES,
    );
    assert!(
        abstention.is_none(),
        "5th-ranked colloidal-safe QQ patch must survive instead of abstaining as ColloidalChargeBlocked"
    );
    assert!(
        filtered.iter().any(|p| p.motif.contains("QQ")),
        "Colloidal-safe 5th-ranked QQ patch must survive after top-4 EEE patches are blocked: {filtered:?}"
    );
}

#[test]
fn colloidal_charge_guard_updates_terminal_pka_on_position_0_and_last_edits() {
    // Construct starting at 1-based position 10 (cropped core slice) with Met at N-term and Leu at C-term.
    let wt: Vec<Residue> = b"MKKKDDDDAAAAL"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let guard = ColloidalChargeGuard::new_in_frame(ColloidalSliceFrame::at(&wt, 10), 0)
        .expect("non-empty frame");
    // Mutating pos 10 (N-term M -> P) and pos 22 (C-term L -> E) must yield exact AaComposition::from_residues parity.
    let next = guard
        .can_accept_positioned_substitutions(&[
            PositionedSub {
                pos_1based: Some(10),
                wt: Residue::M,
                target: Residue::P,
            },
            PositionedSub {
                pos_1based: Some(22),
                wt: Residue::L,
                target: Residue::E,
            },
        ])
        .expect("safe terminal edit");
    let mut expected_seq = wt;
    expected_seq[0] = Residue::P;
    *expected_seq.last_mut().unwrap() = Residue::E;
    let expected_comp = pvault_core::biophysics::AaComposition::from_residues(&expected_seq);
    assert_eq!(next, expected_comp);
    assert_eq!(next.n_term(), Some(Residue::P));
    assert_eq!(next.c_term(), Some(Residue::E));
}

#[test]
fn tier1_clean_surface_with_buried_raw_sap_returns_none_needed_not_all_gated_out() {
    // Regression for INV-SAP-MAX-PATCH-PARITY-1 / INV-T1-4:
    // When a domain's canonical `max_sap_8a < 0.85` (e.g. 0.42) and `sap_qualifying_sites == 0`,
    // an `hse_up == 13` buried atom in `dom.per_res_hse` carrying raw `sap_8a = 1.85` must NOT
    // pollute `acc.max_domain_sap_8a` or trigger a self-contradictory `AllCandidatesGatedOut`.
    let wt: Vec<Residue> = b"MKKKDDDDAAAALKKKDDDD"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..wt.len())
        .map(|i| {
            let x = (i as f32) * 3.8;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, -1.4, 0.0],
            }
        })
        .collect();
    let p3d = std::sync::Arc::new(crate::tests::fixtures::build_synthetic_precomputed_3d(
        &wt, atoms, None,
    ));
    let (mut per_res_hse, _) = pvault_3d::compute_spatial_conservation_hse_sap_with_input(
        &pvault_3d::HseSapInput::new(&p3d.atoms0),
    );
    // Simulate a buried (`hse_up == 13`) residue whose unfiltered raw `sap_8a` exceeds 0.85.
    per_res_hse[5].hse_up = 13;
    per_res_hse[5].sap_8a = 1.85;
    let dom = ProjectedDomain3d {
        topology: crate::structural_model::DomainTopologySpan::Contiguous(
            pvault_core::types::ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(wt.len()).expect("len"),
            )
            .expect("span"),
        ),
        residue_map: crate::structural_model::DomainResidueMap::identity(wt.len()),
        template: p3d,
        projection: crate::projection::AtomConstructProjection::identity(wt.len()),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse,
        max_sap_8a: 0.42, // canonical `win_surf.max_sap_8a` (< 0.85)
        atom_topo_mask: pvault_core::types::FrameMask::falses(wt.len()),
        fold_authority: GlobularFoldAuthority::GlobularCompact,
    };
    let evaluated = [(dom, None)];
    let ctx = UnifiedRescueCtx {
        rescue_eligibility: RescueEligibility::Eligible,
        intent: ConstructCompartmentIntent::Cytosolic,
        vault_name: Some("sprot2503"),
        rescue_caps: (5, 4),
        antibody_ig_v: false,
        topology_class: ChainTopologyClass::Globular,
        construct_residues: &wt,
        evaluated_domains: &evaluated,
        quaternary_interface_mask: FrameMaskRef::new(&[]),
        merged_cofactor_pocket_mask: FrameMaskRef::new(&[]),
        full_topo_mask: FrameMaskRef::new(&[]),
        merged_metal_positions: &[],
        raw_non_titratable_cys_masked: 0,
        mpnn_models: None,
    };
    let mut acc = UnifiedDomainRescueAccumulator::default();
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    accumulate_domain_pross_candidates(
        &evaluated[0].0,
        &ctx,
        vec![pvault_3d::ResidueEvolutionaryPrior::default(); wt.len()],
        (true, true, 80.0, 80),
        pvault_3d::ProssColloidalChargeSignPolicy::AllowAll,
        &mut acc,
        &mut mpnn_cache,
    );
    assert!(
        acc.max_domain_sap_8a < pvault_3d::SAP_8A_PATCH_THRESHOLD,
        "Buried raw per_res_hse.sap_8a=1.85 must NOT pollute acc.max_domain_sap_8a (got {})",
        acc.max_domain_sap_8a
    );
    let (props, _src, abstention, _note) = finalize_unified_pross_proposals(
        acc.all_ranked_pross,
        acc.pross_gate_rejections,
        acc.max_domain_sap_8a,
        None,
        &ctx,
    );
    assert!(props.is_empty());
    assert!(
        abstention.is_none(),
        "Clean surface with canonical max_sap_8a=0.42 and 0 qualifying sites must yield NoneNeeded (abstention=None), got {abstention:?}"
    );
}

#[test]
fn nit4_colloidal_charge_sign_policy_derivation() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let pos_near_pi = parse(&format!(
        "{}{}{}{}",
        "A".repeat(40),
        "H".repeat(6),
        "K".repeat(6),
        "D".repeat(5)
    ));
    let neg_near_pi = parse(&format!(
        "{}{}{}{}",
        "A".repeat(40),
        "H".repeat(6),
        "K".repeat(5),
        "D".repeat(6)
    ));
    let acidic_safe = parse(&format!("{}{}", "A".repeat(40), "D".repeat(12)));
    assert_eq!(
        ColloidalChargeGuard::new(&pos_near_pi, 0)
            .expect("pos")
            .derive_pross_charge_sign_policy(),
        pvault_3d::ProssColloidalChargeSignPolicy::ExcludeAcidic
    );
    assert_eq!(
        ColloidalChargeGuard::new(&neg_near_pi, 0)
            .expect("neg")
            .derive_pross_charge_sign_policy(),
        pvault_3d::ProssColloidalChargeSignPolicy::ExcludeBasic
    );
    assert_eq!(
        ColloidalChargeGuard::new(&acidic_safe, 0)
            .expect("safe")
            .derive_pross_charge_sign_policy(),
        pvault_3d::ProssColloidalChargeSignPolicy::AllowAll
    );
}

#[test]
fn nit4_colloidal_abstention_preservation_and_high_sap_telemetry() {
    let acidic_safe: Vec<Residue> = format!("{}{}", "A".repeat(40), "D".repeat(12))
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ctx = UnifiedRescueCtx {
        rescue_eligibility: RescueEligibility::Eligible,
        intent: ConstructCompartmentIntent::Cytosolic,
        vault_name: Some("uniref30_2601"),
        rescue_caps: (8, 4),
        antibody_ig_v: false,
        topology_class: ChainTopologyClass::Globular,
        construct_residues: &acidic_safe,
        evaluated_domains: &[],
        quaternary_interface_mask: FrameMaskRef::new(&[]),
        merged_cofactor_pocket_mask: FrameMaskRef::new(&[]),
        full_topo_mask: FrameMaskRef::new(&[]),
        merged_metal_positions: &[],
        raw_non_titratable_cys_masked: 0,
        mpnn_models: None,
    };

    // 1. Empty deduped + colloidal_charge_blocked > 0 preserves ColloidalChargeBlocked.
    let (props_blocked, _, abs_blocked, note_blocked) = finalize_unified_pross_proposals(
        Vec::new(),
        pvault_3d::ProssGateRejectionCounts {
            sap_qualifying_sites: 3,
            colloidal_charge_blocked: 2,
            mpnn_vetoed: 1,
            ..pvault_3d::ProssGateRejectionCounts::default()
        },
        1.45,
        None,
        &ctx,
    );
    assert!(props_blocked.is_empty());
    assert_eq!(
        abs_blocked,
        Some(ProssRescueAbstention::ColloidalChargeBlocked)
    );
    assert!(
        note_blocked
            .as_deref()
            .is_some_and(|n| n.contains("colloidally-blocked"))
    );

    // 2. High-SAP partial rescue emits concise rejected-site telemetry in rescue_note.
    let survivor = TaggedProssCandidate {
        dto: pvault_3d::ProssRescueMutationDto {
            position_1based: ConstructPos1::new(5).expect("pos"),
            wt_aa: 'A',
            target_aa: 'N',
            wt_sap_8a: 1.60,
            predicted_delta_sap_8a: -0.55,
            pssm_log2_odds: Some(1.2),
            homolog_freq_pct: Some(15),
            shannon_entropy_bits: Some(1.50),
            mpnn_ddg_log_odds: Some(0.6),
        },
        source: pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn,
    };
    let (props_partial, _, abs_partial, note_partial) = finalize_unified_pross_proposals(
        vec![survivor],
        pvault_3d::ProssGateRejectionCounts {
            sap_qualifying_sites: 6,
            mpnn_vetoed: 3,
            colloidal_charge_blocked: 2,
            ..pvault_3d::ProssGateRejectionCounts::default()
        },
        1.60,
        None,
        &ctx,
    );
    assert_eq!(props_partial.len(), 1);
    assert!(abs_partial.is_none());
    let note_str = note_partial.expect("high-SAP partial rescue telemetry note");
    assert!(
        note_str.contains("selected 1 of 6")
            && note_str.contains("mpnn_vetoed=3")
            && note_str.contains("colloidal_charge_blocked=2"),
        "unexpected partial rescue note: {note_str}"
    );
}
