use super::*;
use pvault_core::epistasis::{
    AlignmentFrameMode, ApcMiInitMode, EpistasisCoordinateFrame, HoistedEpistasisBuildInput,
    Indel3dAtomSite, Indel3dContext, IndelSsClass, MsaFusionContext, OptionalUnitQ8,
    SampledRowBitmask, SiteFusionReliability,
};
use pvault_query::reader::{
    ConstructViolationEvalSpec, evaluate_construct_domain_violations_with_3d_core,
};

use pvault_test_utils::parse_res;

fn needs_3d_reference(
    construct: &[Residue],
    parent: Option<&[Residue]>,
    centroid: &[Residue],
) -> bool {
    if !is_seq_ungapped_1to1_via_frame_projection(construct, centroid) {
        return true;
    }
    parent.is_some_and(|p| !is_seq_ungapped_1to1_via_frame_projection(p, centroid))
}

fn phase_a_aligned_cols(query: &[Residue], centroid: &[Residue]) -> Vec<Option<CentroidCol0>> {
    evaluate_construct_domain_violations_with_3d_core(
        &ConstructViolationEvalSpec {
            query,
            centroid,
            clade_profile: None,
            contact_positions: &[],
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        },
        Vec::new,
    )
    .expect("valid Phase-A evaluation")
    .query_to_centroid_col
}

fn build_synthetic_hoisted_and_indel_3d(
    centroid: &[Residue],
) -> (
    HoistedClusterEpistasisTable,
    Vec<Indel3dAtomSite>,
    Vec<Option<usize>>,
) {
    let len = centroid.len();
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; len];
    for (col_idx, &res) in centroid.iter().enumerate() {
        let aa_idx = res.as_usize().min(20);
        for row in 0..32 {
            col_residue_masks[col_idx][aa_idx].set(row);
        }
    }
    let hoisted = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.to_vec(),
        sampled_rows: 32,
        effective_neff: 24.0,
        col_residue_masks,
        dms_delta_e: vec![[-1.25; 20]; len],
        ultraconserved_flags: vec![false; len],
        dominant_residues: centroid.to_vec(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::ZERO,
            evaluated_seqs: 32,
            active_columns: 0,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    let sites: Vec<Indel3dAtomSite> = (0..len)
        .map(|i| Indel3dAtomSite {
            ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
            chain_seg_id: 0,
            reliability: SiteFusionReliability::NEUTRAL,
            ss_class: IndelSsClass::HelixInterior,
            struct3d_info_unit: OptionalUnitQ8::NONE,
        })
        .collect();
    let col_to_atom: Vec<Option<usize>> = (0..len).map(Some).collect();
    (hoisted, sites, col_to_atom)
}

#[test]
fn needs_3d_indel_context_matches_frame_projection_reference_for_constructs() {
    let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let exact_cols = phase_a_aligned_cols(&centroid, &centroid);

    // 1. Empty sequences (`0/0` vs `0/N` vs `N/0`)
    assert_eq!(
        needs_3d_indel_context(&[], Some(&[]), None, &[]),
        needs_3d_reference(&[], None, &[])
    );
    assert_eq!(
        needs_3d_indel_context(&[], None, None, &centroid),
        needs_3d_reference(&[], None, &centroid)
    );
    assert_eq!(
        needs_3d_indel_context(&centroid, None, None, &[]),
        needs_3d_reference(&centroid, None, &[])
    );

    // 2. Exact identity (`construct == centroid`) with and without parent
    assert!(!needs_3d_indel_context(
        &centroid,
        Some(&exact_cols),
        None,
        &centroid
    ));
    assert!(!needs_3d_indel_context(
        &centroid,
        Some(&exact_cols),
        Some(&centroid),
        &centroid
    ));

    // 3. Ungapped point substitutions (`D_2 <= 64`, 1..3 mutations)
    let mut sub_mut = centroid.clone();
    sub_mut[10] = Residue::V;
    sub_mut[25] = Residue::A;
    let sub_cols = phase_a_aligned_cols(&sub_mut, &centroid);
    assert_eq!(
        needs_3d_indel_context(&sub_mut, Some(&sub_cols), None, &centroid),
        needs_3d_reference(&sub_mut, None, &centroid)
    );
    assert!(!needs_3d_indel_context(
        &sub_mut,
        Some(&sub_cols),
        None,
        &centroid
    ));
    assert_eq!(
        needs_3d_indel_context(&sub_mut, None, None, &centroid),
        needs_3d_reference(&sub_mut, None, &centroid)
    );

    // 4. Construct internal deletion, internal insertion, and equal-length paired del+ins
    let mut del_seq = centroid.clone();
    del_seq.remove(30);
    let mut ins_seq = centroid.clone();
    ins_seq.insert(30, Residue::G);
    let mut paired_indel = centroid[2..].to_vec();
    paired_indel.extend_from_slice(&[Residue::G, Residue::G]);

    for gapped_construct in [&del_seq, &ins_seq, &paired_indel] {
        let cols = phase_a_aligned_cols(gapped_construct, &centroid);
        assert!(needs_3d_indel_context(
            gapped_construct,
            Some(&cols),
            None,
            &centroid
        ));
        assert_eq!(
            needs_3d_indel_context(gapped_construct, Some(&cols), None, &centroid),
            needs_3d_reference(gapped_construct, None, &centroid)
        );
    }
}

#[test]
fn needs_3d_indel_context_matches_frame_projection_reference_for_parents() {
    let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut sub_mut = centroid.clone();
    sub_mut[10] = Residue::V;
    sub_mut[25] = Residue::A;
    let sub_cols = phase_a_aligned_cols(&sub_mut, &centroid);

    let mut distinct_ungapped_parent = centroid.clone();
    distinct_ungapped_parent[15] = Residue::S;
    let mut del_seq = centroid.clone();
    del_seq.remove(30);
    let mut ins_seq = centroid.clone();
    ins_seq.insert(30, Residue::G);
    let mut paired_indel = centroid[2..].to_vec();
    paired_indel.extend_from_slice(&[Residue::G, Residue::G]);

    assert!(!needs_3d_indel_context(
        &sub_mut,
        Some(&sub_cols),
        Some(&sub_mut),
        &centroid
    ));
    assert_eq!(
        needs_3d_indel_context(
            &sub_mut,
            Some(&sub_cols),
            Some(&distinct_ungapped_parent),
            &centroid
        ),
        needs_3d_reference(&sub_mut, Some(&distinct_ungapped_parent), &centroid)
    );
    for gapped_parent in [&del_seq, &ins_seq, &paired_indel] {
        assert!(needs_3d_indel_context(
            &sub_mut,
            Some(&sub_cols),
            Some(gapped_parent),
            &centroid
        ));
        assert_eq!(
            needs_3d_indel_context(&sub_mut, Some(&sub_cols), Some(gapped_parent), &centroid),
            needs_3d_reference(&sub_mut, Some(gapped_parent), &centroid)
        );
    }
}

#[test]
fn needs_3d_indel_context_rejects_gaps_clips_shifts_and_non_monotonic_cols() {
    let centroid = parse_res("ACDEFGHIKLMNPQRSTVWY");
    let mut mut_seq = centroid.clone();
    mut_seq[5] = Residue::A;
    let base_cols: Vec<Option<CentroidCol0>> = (0..centroid.len())
        .map(CentroidCol0::try_from_usize)
        .collect();
    assert!(!needs_3d_indel_context(
        &mut_seq,
        Some(&base_cols),
        None,
        &centroid
    ));

    // Internal gap (`None`)
    let mut gapped = base_cols.clone();
    gapped[7] = None;
    assert!(needs_3d_indel_context(
        &mut_seq,
        Some(&gapped),
        None,
        &centroid
    ));

    // Boundary clip (`cols.len() != construct.len()`)
    assert!(needs_3d_indel_context(
        &mut_seq,
        Some(&base_cols[..centroid.len() - 1]),
        None,
        &centroid
    ));

    // Shifted coordinates (`Some(i + 1)`)
    let shifted: Vec<Option<CentroidCol0>> = (0..centroid.len())
        .map(|i| CentroidCol0::try_from_usize(i + 1))
        .collect();
    assert!(needs_3d_indel_context(
        &mut_seq,
        Some(&shifted),
        None,
        &centroid
    ));

    // Non-monotonic swap (`[.., Some(6), Some(5), ..]`)
    let mut swapped = base_cols.clone();
    swapped.swap(5, 6);
    assert!(needs_3d_indel_context(
        &mut_seq,
        Some(&swapped),
        None,
        &centroid
    ));

    // Duplicate column index (`Some(5), Some(5)`)
    let mut dup = base_cols;
    dup[6] = dup[5];
    assert!(needs_3d_indel_context(
        &mut_seq,
        Some(&dup),
        None,
        &centroid
    ));
}

#[test]
fn high_divergence_ungapped_homolog_skips_3d_with_zero_ulp_fitness_parity() {
    let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    // Introduce 12 spread-out substitutions (`D_2 > 64`, forcing `FrameProjection::build`
    // onto `Aligned` where `.is_one_to_one() == false`), yet still strictly ungapped 1:1.
    let mut diverged = centroid.clone();
    for idx in (3..centroid.len()).step_by(5) {
        diverged[idx] = if diverged[idx] == Residue::W {
            Residue::A
        } else {
            Residue::W
        };
    }
    assert!(
        !pvault_core::types::FrameProjection::<
            pvault_core::types::Construct,
            pvault_core::types::CentroidCol,
        >::build(&diverged, &centroid)
        .is_one_to_one(),
        "test precondition: D_2 > 64 must fall off FrameProjection::is_one_to_one()"
    );
    let cols = phase_a_aligned_cols(&diverged, &centroid);
    assert!(
        is_aligned_cols_ungapped_1to1(&cols, diverged.len(), centroid.len()),
        "Phase-A Gotoh alignment must remain strictly 1:1 on spread substitutions"
    );
    assert!(!needs_3d_indel_context(
        &diverged,
        Some(&cols),
        None,
        &centroid
    ));

    let (hoisted, sites, col_to_atom) = build_synthetic_hoisted_and_indel_3d(&centroid);
    let ctx = Indel3dContext {
        sites: &sites,
        col_to_atom: &col_to_atom,
        msa_context: MsaFusionContext::new_sanitized(24.0, 0.8),
    };
    let without_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
        &diverged,
        AlignmentFrameMode::GlocalDomainOverhang,
        None,
    );
    let with_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
        &diverged,
        AlignmentFrameMode::GlocalDomainOverhang,
        Some(ctx),
    );
    assert_eq!(
        without_3d.delta_e_indep.to_bits(),
        with_3d.delta_e_indep.to_bits()
    );
    assert_eq!(
        without_3d.delta_e_epistatic.to_bits(),
        with_3d.delta_e_epistatic.to_bits()
    );
    assert_eq!(
        without_3d.delta_e_total.to_bits(),
        with_3d.delta_e_total.to_bits()
    );
    assert_eq!(without_3d.mutated_positions, with_3d.mutated_positions);
}

#[test]
fn exact_phase_a_provenance_blocks_four_terminus_overhang_subslice_false_negative() {
    // Adversarial four-terminus overlap Gotoh DP counterexample (`INV-DP-SYMMETRIC-OVERHANG-1`):
    // - `N30 = non-repetitive 30 aa` (prevents homopolymer shift shortcuts)
    // - `C = N30 + C*10 + W*21` (len = 61)
    // - `sub = N30 + G + C*10 + W*20` (len = 61)
    // - `full_query = sub + D*5` (len = 66)
    // Phase A (`full_query` vs `C`) aligns `full_query[0..61]` 1:1 onto `C[0..61]` with `D*5`
    // as `None` C-overhang (`S_N30 + 296` vs `S_N30 + 294` with forced `D->W`), whereas
    // `FrameProjection::build(sub, C)` inserts `G` at pos 30 and takes a free C-terminal
    // centroid overhang `C[60] = W` (`S_N30 + 298 > S_N30 + 296`)!
    let n30 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let mut c_str = String::from(n30);
    c_str.push_str(&"C".repeat(10));
    c_str.push_str(&"W".repeat(21));
    let centroid = parse_res(&c_str);

    let mut sub_str = String::from(n30);
    sub_str.push('G');
    sub_str.push_str(&"C".repeat(10));
    sub_str.push_str(&"W".repeat(20));
    let sub = parse_res(&sub_str);

    let mut full_str = sub_str;
    full_str.push_str("DDDDD");
    let full_query = parse_res(&full_str);

    let full_cols = phase_a_aligned_cols(&full_query, &centroid);
    assert_eq!(full_cols.len(), 66);
    assert!(
        is_aligned_cols_ungapped_1to1(&full_cols[0..61], 61, 61),
        "test precondition: Phase-A full_query aligns [0..61] 1:1 to C[0..61]"
    );
    assert!(full_cols[61..66].iter().all(Option::is_none));

    // Exact Phase-A provenance MUST reject the strict C-cropped subslice (`eval_hi = 61 < 66`)!
    let extracted =
        extract_exact_phase_a_aligned_cols(Some(&full_cols), full_query.len(), 0, 61, false);
    assert!(
        extracted.is_none(),
        "strict subslice must be rejected under INV-DP-SYMMETRIC-OVERHANG-1"
    );
    assert!(needs_3d_indel_context(&sub, extracted, None, &centroid));
    assert_eq!(
        needs_3d_indel_context(&sub, extracted, None, &centroid),
        needs_3d_reference(&sub, None, &centroid)
    );

    // Verify that `sub` genuinely triggers 3D insertion physics (so skipping `Indel3dContext`
    // would have broken 0-ULP parity!).
    let (hoisted, sites, col_to_atom) = build_synthetic_hoisted_and_indel_3d(&centroid);
    let ctx = Indel3dContext {
        sites: &sites,
        col_to_atom: &col_to_atom,
        msa_context: MsaFusionContext::new_sanitized(24.0, 0.8),
    };
    let without_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
        &sub,
        AlignmentFrameMode::GlocalDomainOverhang,
        None,
    );
    let with_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
        &sub,
        AlignmentFrameMode::GlocalDomainOverhang,
        Some(ctx),
    );
    assert_ne!(
        without_3d.delta_e_total.to_bits(),
        with_3d.delta_e_total.to_bits(),
        "counterexample subslice must exercise 3D insertion physics when Indel3dContext is active"
    );

    // M1-exemption provenance checks:
    let m1_cols: Vec<Option<CentroidCol0>> = std::iter::once(None)
        .chain((0..5).map(CentroidCol0::try_from_usize))
        .collect();
    // Proven Phase-A M1 strip with `cols[0] == None` succeeds.
    assert_eq!(
        extract_exact_phase_a_aligned_cols(Some(&m1_cols), 6, 1, 6, true).map(<[_]>::len),
        Some(5)
    );
    // Unproven Phase-A M1 strip (`phase_a_stripped_leading_m1 = false`) rejects `eval_lo = 1`.
    assert!(extract_exact_phase_a_aligned_cols(Some(&m1_cols), 6, 1, 6, false).is_none());
    // Claiming Phase-A M1 strip when `cols[0].is_some()` rejects defensively.
    let non_m1_cols: Vec<Option<CentroidCol0>> = (0..6).map(CentroidCol0::try_from_usize).collect();
    assert!(extract_exact_phase_a_aligned_cols(Some(&non_m1_cols), 6, 1, 6, true).is_none());
}

#[test]
fn multidomain_fitness_accumulator_sums_pvvep_epistasis_and_taints_on_unattributed_window() {
    use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource};

    let mut acc = MultiDomainFitnessAccumulator::default();
    let w1 = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -1.0,
        delta_e_epistatic: 0.45,
        delta_e_epi_struct3d: Some(0.15),
        delta_e_epi_evo: Some(0.30),
        delta_e_total: -0.55,
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        ..ConstructFitnessSummary::default()
    };
    let w2 = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -0.5,
        delta_e_epistatic: -0.20,
        delta_e_epi_struct3d: Some(0.05),
        delta_e_epi_evo: Some(-0.25),
        delta_e_total: -0.70,
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        ..ConstructFitnessSummary::default()
    };
    acc.push(&w1);
    acc.push(&w2);
    let s3 = acc.summary.delta_e_epi_struct3d.expect("s3d epi");
    let ev = acc.summary.delta_e_epi_evo.expect("evo epi");
    assert!((s3 - 0.20).abs() < 1e-5);
    assert!((ev - 0.05).abs() < 1e-5);
    assert!(((s3 + ev) - acc.summary.delta_e_epistatic).abs() < 1e-5);

    // Heterogeneous analytical window with non-zero unattributed epistasis taints fail-closed to (None, None).
    let w3_analytical = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -0.4,
        delta_e_epistatic: -0.35,
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        delta_e_total: -0.75,
        fitness_source: Some(FitnessSource::AnalyticalMsaFallback),
        ..ConstructFitnessSummary::default()
    };
    acc.push(&w3_analytical);
    assert_eq!(acc.summary.delta_e_epi_struct3d, None);
    assert_eq!(acc.summary.delta_e_epi_evo, None);
}

#[test]
fn rca1_multidomain_explicit_parent_dual_denominator_terminal_deletion_parity() {
    use crate::dto::{ResolvedParentChain, ResolvedParentSource};
    use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};

    // 286-aa parent with 23-aa N-terminal SP deleted -> 263 aligned matches out of 263 aligned-span
    // columns (100.0% aligned identity passes >= 90% gate), while global terminal-inclusive denominator
    // is 286 (263 / 286 = 91.958% -> 92.0%, upholding exact + mutated == total_alignment_cols).
    let parent_res = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(15)[..286]);
    let parent = ResolvedParentChain {
        label: "P62593_MULTI".to_owned(),
        residues: parent_res,
        source: ResolvedParentSource::RawSequence {
            label: "P62593_MULTI".to_owned(),
        },
        domain_slice_span: None,
    };
    let mut acc = MultiDomainFitnessAccumulator::default();
    acc.push(&ConstructFitnessSummary {
        mutated_positions: 23,
        delta_e_indep: -12.5,
        delta_e_epistatic: 0.0,
        delta_e_total: -12.5,
        effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
        reference_pct_id: 92.0,
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        ..ConstructFitnessSummary::default()
    });
    let outcome = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 30.0,
        aligned_pct_id: 98.0,
        mature_len: 263,
        mature_fitness_aligned_cols: 263,
        scored_span: ConstructSpan1::from_raw_1based(1, 263),
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("P62593_MULTI".to_owned()),
        acc_fitness: acc,
        fitness_guard: ExplicitFitnessGuard {
            anchoring: FitnessAnchoringMode::ExplicitParent,
            has_ultraconserved_deletion: false,
            violation_cap: FitnessViolationSeverityCap::None,
        },
        explicit_parent: Some(&parent),
        mature_view: None,
        parent_exact: 263,
        parent_denom: 263,
        parent_global_denom: 286,
        parent_scored_cols: 263,
        parent_scored_span: ConstructSpan1::from_raw_1based(1, 263),
        parent_m1_exempt: false,
    });
    let summary = outcome
        .scored()
        .expect("aligned-span identity 100% must pass >= 90% gate");
    assert_eq!(summary.mutated_positions, 23);
    assert!(
        (summary.reference_pct_id - 92.0).abs() < 0.05,
        "multi-domain reference_pct_id must use terminal-inclusive parent_global_denom (expected 92.0%, got {})",
        summary.reference_pct_id
    );
}
