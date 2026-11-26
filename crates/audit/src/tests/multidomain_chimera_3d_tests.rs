//! Unit tests for Wave 3A PR 5 (`RW-4` Multi-Domain Fusion & Insertion Chimera 3D,
//! `DomainTopologySpan`, `DomainResidueMap` totality, local-register 3D disulfide gating,
//! `.pdom` discontinuous splitting & boundary-touch clamping, and coherence Rules 25–26).

use super::fixtures::make_minimal_chain_dto;
use crate::chain_eval::{
    aligned_intervals_from_cols_with_map, compute_domain_cover_topologies,
    extract_effective_domain_topology, find_uncovered_domain_segments,
    select_non_overlapping_domain_cover,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::dto::{ChainSurfaceAuditDto, ConstructAuditReportDto, ProjectedDomainTemplateDto};
use crate::linkers_orthologs::{LabeledDomainSpan, normalize_non_overlapping_labeled_domains};
use crate::projection::{
    AtomConstructProjection, DisulfideLocalRegisterCtx, has_clean_5col_window_with_map,
};
use crate::structural_model::DomainResidueMap;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{
    CentroidCol0, CentroidColSpan1, ClusterId, Construct, ConstructPos0, ConstructPos1,
    ConstructSpan1, DeltaOp, ModelAtomIdx0, PolymerGapRun, Residue, SeqId, SequenceDelta,
    StructureSource,
};
use pvault_query::reader::search::TransitiveClusterHit;
use std::num::NonZeroU16;

fn nz16(v: u16) -> NonZeroU16 {
    NonZeroU16::new(v).expect("non-zero u16")
}

fn make_hit(
    cluster_id: u32,
    start_1: u16,
    end_1: u16,
    start_pos: u16,
    ops: Vec<DeltaOp>,
) -> TransitiveClusterHit {
    let span_len = end_1.saturating_sub(start_1).saturating_add(1);
    TransitiveClusterHit {
        cluster_id: ClusterId::new(cluster_id).expect("valid cluster_id"),
        centroid_seq_id: SeqId::new(cluster_id.saturating_add(1)).expect("valid seq_id"),
        alignment_score: 500,
        bit_score: 200.0,
        e_value: 1e-30,
        pct_id_to_query: 90,
        pct_id_aligned: 90,
        core_pct_id: 90,
        cov_query: 80,
        cov_target: 80,
        query_span: ConstructSpan1::from_raw_1based(start_1, end_1).expect("valid span"),
        centroid_span: CentroidColSpan1::from_raw_1based(1, span_len).expect("centroid span"),
        centroid_len: span_len,
        member_count: 10,
        aln_len: u32::from(span_len),
        matches_1d: span_len,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{span_len}="),
        query_to_centroid: SequenceDelta { start_pos, ops },
    }
}

fn make_proj_from_pairs(
    atoms_len: usize,
    construct_len: usize,
    pairs: &[(usize, usize)],
) -> AtomConstructProjection {
    let mut atom_to_construct = vec![None; atoms_len];
    let mut construct_to_atom = vec![None; construct_len];
    for &(a, q) in pairs {
        atom_to_construct[a] = ConstructPos0::try_from_usize(q);
        construct_to_atom[q] = ModelAtomIdx0::try_from_usize(a);
    }
    AtomConstructProjection {
        atom_to_construct,
        construct_to_atom,
        is_identity: false,
    }
}

fn make_minimal_report(seq_len: usize) -> ConstructAuditReportDto {
    let residues = vec![Residue::A; seq_len];
    let chain = make_minimal_chain_dto(&residues);
    ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    }
}

#[test]
fn test_domain_topology_extraction_monomer_discontinuous_and_micro_islands() {
    // 1. Monomer fast path (total query insertions < 45 aa) returns Contiguous.
    let mono = make_hit(
        1,
        1,
        200,
        0,
        vec![
            DeltaOp::Match { len: nz16(100) },
            DeltaOp::Delete { len: nz16(12) },
            DeltaOp::Match { len: nz16(88) },
        ],
    );
    let mono_topo = extract_effective_domain_topology(&mono, 200);
    assert!(!mono_topo.is_discontinuous());
    assert_eq!(mono_topo.segments().len(), 1);
    assert_eq!(
        mono_topo.segments()[0],
        ConstructSpan1::from_raw_1based(1, 200).expect("span")
    );

    // 2. ADRB2-T4L style: interior micro-islands (8M, 3M, 11M) flanked by >= 10 aa query gaps
    // inside a 160-aa ICL3 insertion are stripped, recovering Discontinuous([1..=230, 391..=492]).
    let adrb2_ops = vec![
        DeltaOp::Match { len: nz16(230) },
        DeltaOp::Delete { len: nz16(35) },
        DeltaOp::Match { len: nz16(8) },
        DeltaOp::Delete { len: nz16(42) },
        DeltaOp::Match { len: nz16(3) },
        DeltaOp::Delete { len: nz16(30) },
        DeltaOp::Match { len: nz16(11) },
        DeltaOp::Delete { len: nz16(31) },
        DeltaOp::Match { len: nz16(102) },
    ];
    let adrb2_hit = make_hit(2, 1, 492, 0, adrb2_ops);
    let adrb2_topo = extract_effective_domain_topology(&adrb2_hit, 492);
    assert!(adrb2_topo.is_discontinuous());
    assert_eq!(adrb2_topo.segments().len(), 2);
    assert_eq!(adrb2_topo.segments()[0].start_1based(), 1);
    assert_eq!(adrb2_topo.segments()[0].end_1based(), 230);
    assert_eq!(adrb2_topo.segments()[1].start_1based(), 391);
    assert_eq!(adrb2_topo.segments()[1].end_1based(), 492);

    // Uncovered segment must expose the internal 160-aa T4L insertion [230..390).
    let uncovered = find_uncovered_domain_segments(&[&adrb2_hit], 492, 45, 3);
    assert_eq!(uncovered, vec![(230, 390)]);

    // Segment-wise overlap admits T4L (231..=390) inside discontinuous ADRB2 without conflict!
    let t4l_hit = make_hit(3, 231, 390, 230, vec![DeltaOp::Match { len: nz16(160) }]);
    let adrb2_and_t4l = [adrb2_hit, t4l_hit];
    let cover = select_non_overlapping_domain_cover(&adrb2_and_t4l, 492);
    assert_eq!(cover.len(), 2);

    // 3. GFP-KRAS 4867775 style: terminal 1M dots separated by >= 25 aa gaps are stripped,
    // collapsing cleanly to Contiguous(1..=247) so KRAS [247..421) is uncovered.
    let gfp_noisy = make_hit(
        4,
        1,
        346,
        0,
        vec![
            DeltaOp::Match { len: nz16(247) },
            DeltaOp::Delete { len: nz16(50) },
            DeltaOp::Match { len: nz16(1) },
            DeltaOp::Delete { len: nz16(47) },
            DeltaOp::Match { len: nz16(1) },
        ],
    );
    let gfp_topo = extract_effective_domain_topology(&gfp_noisy, 421);
    assert!(!gfp_topo.is_discontinuous());
    assert_eq!(gfp_topo.segments()[0].start_1based(), 1);
    assert_eq!(gfp_topo.segments()[0].end_1based(), 247);
    let gfp_uncov = find_uncovered_domain_segments(&[&gfp_noisy], 421, 45, 3);
    assert_eq!(gfp_uncov, vec![(247, 421)]);

    // 4. Legitimate 12-aa terminal helix separated by a 15-aa loop (< 25 aa) is preserved!
    let term_helix = make_hit(
        5,
        1,
        177,
        0,
        vec![
            DeltaOp::Match { len: nz16(150) },
            DeltaOp::Delete { len: nz16(15) },
            DeltaOp::Match { len: nz16(12) },
        ],
    );
    let term_topo = extract_effective_domain_topology(&term_helix, 177);
    assert!(!term_topo.is_discontinuous());
    assert_eq!(term_topo.segments()[0].end_1based(), 177);
}

#[test]
fn test_domain_topology_sub_twilight_overextension_vs_remote_homolog() {
    use pvault_core::types::SubRank;
    // Sub-twilight-zone (< 25% exact identity) SW over-extension onto an unrelated fusion
    // partner (GFP-KRAS 4867775 / KRAS-GFP 29382523) is stripped, while uniform 20% remote
    // homologs (no >= 50% core block) remain intact.
    let sub_twilight_tail = make_hit(
        6,
        1,
        404,
        0,
        vec![
            DeltaOp::Match { len: nz16(243) },
            DeltaOp::Delete { len: nz16(18) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 10],
            },
            DeltaOp::Delete { len: nz16(19) },
            DeltaOp::Match { len: nz16(12) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 90],
            },
            DeltaOp::Delete { len: nz16(12) },
        ],
    );
    let trimmed_topo = extract_effective_domain_topology(&sub_twilight_tail, 421);
    assert!(!trimmed_topo.is_discontinuous());
    assert_eq!(trimmed_topo.segments()[0].start_1based(), 1);
    assert_eq!(trimmed_topo.segments()[0].end_1based(), 243);

    let uniform_remote = make_hit(
        7,
        1,
        360,
        0,
        vec![
            DeltaOp::Match { len: nz16(30) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 120],
            },
            DeltaOp::Delete { len: nz16(50) },
            DeltaOp::Match { len: nz16(30) },
            DeltaOp::Substitute {
                ranks: vec![SubRank::R1; 130],
            },
        ],
    );
    let remote_topo = extract_effective_domain_topology(&uniform_remote, 360);
    assert!(remote_topo.is_discontinuous());
    assert_eq!(remote_topo.segments().len(), 2);
}

#[test]
fn test_global_flattened_midpoint_clamping_exterior_only_slack() {
    // ADRB2 [1..=230, 383..=492] slightly touching/overlapping T4L [230..=389] at both junctions.
    let adrb2 = make_hit(
        10,
        1,
        492,
        0,
        vec![
            DeltaOp::Match { len: nz16(230) },
            DeltaOp::Delete { len: nz16(152) },
            DeltaOp::Match { len: nz16(110) },
        ],
    );
    let t4l = make_hit(11, 230, 389, 229, vec![DeltaOp::Match { len: nz16(160) }]);
    let cover = vec![&adrb2, &t4l];
    let topos = compute_domain_cover_topologies(&cover, 492);
    assert_eq!(topos.len(), 2);
    assert!(topos[0].0.is_discontinuous());
    assert!(!topos[1].0.is_discontinuous());

    // Flatten all constituent segments across both domains and assert strict pairwise disjointness!
    let mut flat: Vec<(usize, usize)> = Vec::new();
    for (_, map) in &topos {
        for seg in map.segments() {
            flat.push((seg.construct_start0, seg.construct_end0()));
        }
    }
    flat.sort_unstable();
    assert_eq!(flat.len(), 3);
    for pair in flat.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0,
            "flattened clamped segments must be strictly pairwise disjoint: {flat:?}"
        );
    }
}

#[test]
fn test_domain_residue_map_totality_and_excision_seam_isolation() {
    // Discontinuous map: seg0 = construct [10..60) (local 0..50), seg1 = construct [220..270) (local 50..100).
    let map = DomainResidueMap::from_segments_0based(&[(10, 60), (220, 270)], 300);
    assert_eq!(map.domain_len(), 100);
    assert!(!map.is_contiguous());

    // Bijection round-trip across both segments.
    for l0 in 0..100 {
        let q0 = map.local_to_construct0(l0).expect("valid local0");
        assert_eq!(map.construct0_to_local(q0), Some(l0));
    }
    assert_eq!(map.construct0_to_local(100), None);

    // Excision seam lies between local 49 (construct 59) and local 50 (construct 220).
    assert!(map.are_contiguous_in_construct(45, 49));
    assert!(map.are_contiguous_in_construct(50, 54));
    assert!(!map.are_contiguous_in_construct(48, 52));

    // Span crossing local 40..=60 splits cleanly into two non-overlapping construct spans.
    let split = map.project_local_span_to_construct_segments(
        ConstructSpan1::from_raw_1based(41, 60).expect("span"),
        300,
    );
    assert_eq!(split.len(), 2);
    assert_eq!(
        split[0],
        ConstructSpan1::from_raw_1based(51, 60).expect("s0")
    );
    assert_eq!(
        split[1],
        ConstructSpan1::from_raw_1based(221, 230).expect("s1")
    );

    // 5-column PROSS/SERp window must reject atoms spanning the excision seam (local 49/50).
    let col_map: Vec<Option<usize>> = (0..100).map(Some).collect();
    assert!(has_clean_5col_window_with_map(&col_map, 25, Some(&map)).is_some());
    assert!(has_clean_5col_window_with_map(&col_map, 49, Some(&map)).is_none());
    assert!(has_clean_5col_window_with_map(&col_map, 50, Some(&map)).is_none());

    // aligned_intervals_from_cols_with_map must split strictly at the excision seam into two intervals.
    let cols: Vec<Option<CentroidCol0>> = (0..100).map(CentroidCol0::try_from_usize).collect();
    let intervals = aligned_intervals_from_cols_with_map(Some(&cols), &map, 45);
    assert_eq!(intervals, vec![(10, 60), (220, 270)]);
}

#[test]
fn test_local_register_disulfide_gating_identity_indels_polymer_gaps_tags_and_seams() {
    // 1. Identity fast path always passes.
    let id_proj = AtomConstructProjection::<Construct>::identity(20);
    let seq20 = vec![Residue::A; 20];
    assert!(id_proj.has_confident_disulfide_local_register(
        10,
        10,
        DisulfideLocalRegisterCtx {
            template_residues: &seq20,
            construct_residues: &seq20,
            canon_gaps: &[],
            modeled_q_bounds: (0, 19),
            seg_q_bounds: (0, 20),
        },
    ));

    // 2. Non-identity projection: exact 4/10 (40%) flanking identity passes; 3/10 (30%) fails.
    let mut tmpl = vec![Residue::A; 25];
    let mut query = vec![Residue::L; 25];
    tmpl[12] = Residue::C;
    query[12] = Residue::C;
    for &idx in &[8usize, 9, 14, 15] {
        query[idx] = Residue::A;
    }
    let pairs: Vec<(usize, usize)> = (0..25).map(|i| (i, i)).collect();
    let proj = make_proj_from_pairs(25, 25, &pairs);
    assert!(proj.has_confident_disulfide_local_register(
        12,
        12,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl,
            construct_residues: &query,
            canon_gaps: &[],
            modeled_q_bounds: (0, 24),
            seg_q_bounds: (0, 25),
        },
    ));
    // Drop to 3/10 (30% < 40%) -> fails.
    query[15] = Residue::L;
    assert!(!proj.has_confident_disulfide_local_register(
        12,
        12,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl,
            construct_residues: &query,
            canon_gaps: &[],
            modeled_q_bounds: (0, 24),
            seg_q_bounds: (0, 25),
        },
    ));

    // 3. Adjacent alignment indel immediately next to Cys fails even at 100% identity elsewhere.
    let mut indel_pairs = Vec::new();
    for i in 0..12 {
        indel_pairs.push((i, i));
    }
    for i in 12..24 {
        indel_pairs.push((i, i + 1));
    }
    let tmpl_i = vec![Residue::A; 24];
    let query_i = vec![Residue::A; 25];
    let proj_indel = make_proj_from_pairs(24, 25, &indel_pairs);
    assert!(!proj_indel.has_confident_disulfide_local_register(
        12,
        13,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl_i,
            construct_residues: &query_i,
            canon_gaps: &[],
            modeled_q_bounds: (0, 24),
            seg_q_bounds: (0, 25),
        },
    ));
}

#[test]
fn test_local_register_disulfide_gating_polymer_gaps_and_unmodeled_tags() {
    let tmpl_i = vec![Residue::A; 24];
    // 1. Crystallographic PolymerGapRun missing-density break right before Cys must NOT be falsely
    // rejected as an alignment indel!
    let gap_runs = [PolymerGapRun {
        atom_idx: 12,
        missing_residues: 3,
    }];
    let mut crystal_pairs = Vec::new();
    for i in 0..12 {
        crystal_pairs.push((i, i));
    }
    for i in 12..24 {
        crystal_pairs.push((i, i + 3));
    }
    let query_gap = vec![Residue::A; 27];
    let proj_gap = make_proj_from_pairs(24, 27, &crystal_pairs);
    assert!(proj_gap.has_confident_disulfide_local_register(
        12,
        15,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl_i,
            construct_residues: &query_gap,
            canon_gaps: &gap_runs,
            modeled_q_bounds: (0, 26),
            seg_q_bounds: (0, 27),
        },
    ));

    // 2. Unmodeled N-terminal tag before modeled_q_bounds.0 must NOT inflate flank_len.
    let mut tagged_pairs = Vec::new();
    for i in 0..20 {
        tagged_pairs.push((i, i + 10));
    }
    let tmpl_tag = vec![Residue::A; 20];
    let query_tag = vec![Residue::A; 30];
    let proj_tag = make_proj_from_pairs(20, 30, &tagged_pairs);
    assert!(proj_tag.has_confident_disulfide_local_register(
        0,
        10,
        DisulfideLocalRegisterCtx {
            template_residues: &tmpl_tag,
            construct_residues: &query_tag,
            canon_gaps: &[],
            modeled_q_bounds: (10, 29),
            seg_q_bounds: (0, 30),
        },
    ));
}

#[test]
fn test_pdom_boundary_touch_clamping_preserves_both_domains() {
    // Two domains touching/overlapping by 4 aa (<= 5 aa): GFP [1..=238] and KRAS [235..=402].
    let raw = vec![
        LabeledDomainSpan {
            span: [1, 238],
            family_name: Some("PF01353".to_owned()),
        },
        LabeledDomainSpan {
            span: [235, 402],
            family_name: Some("PF00071".to_owned()),
        },
    ];
    let normalized = normalize_non_overlapping_labeled_domains(raw, 421);
    assert_eq!(normalized.len(), 2);
    assert_eq!(normalized[0].family_name.as_deref(), Some("PF01353"));
    assert_eq!(normalized[1].family_name.as_deref(), Some("PF00071"));
    assert!(
        normalized[0].span[1] < normalized[1].span[0],
        "clamped domains must be strictly non-overlapping: {:?}",
        normalized.iter().map(|d| d.span).collect::<Vec<_>>()
    );
}

#[test]
fn test_coherence_rules_25_and_26_projected_domains_and_composite_surface() {
    assert_eq!(core::mem::size_of::<CoherenceViolationKind>(), 1);
    assert_eq!(core::mem::size_of::<Option<CoherenceViolationKind>>(), 1);

    // Valid composite surface audit passes Rules 25 and 26 cleanly.
    let mut rep = make_minimal_report(421);
    rep.chains[0].surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("2QLE_B+9IAY_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(92),
        buried_free_cysteines_count: 4,
        exposed_free_cysteines_total_count: 1,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: ConstructPos1::new(370).expect("pos"),
            hse_up: 3,
            coord_8a: 5,
        }],
        disulfide_pairs_total_count: 1,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: ConstructPos1::new(48).expect("i"),
            res_j_1based: ConstructPos1::new(70).expect("j"),
            cb_distance_a: 3.9,
            ca_distance_a: 5.4,
        }],
        projected_domains: vec![
            ProjectedDomainTemplateDto {
                query_span: ConstructSpan1::from_raw_1based(1, 238).expect("s0"),
                template_accession: "2QLE_B".to_owned(),
                template_source: Some(StructureSource::WwPdb),
                mapped_residues: 229,
                identity_pct: 99,
            },
            ProjectedDomainTemplateDto {
                query_span: ConstructSpan1::from_raw_1based(254, 421).expect("s1"),
                template_accession: "9IAY_A".to_owned(),
                template_source: Some(StructureSource::WwPdb),
                mapped_residues: 161,
                identity_pct: 99,
            },
        ],
        ..ChainSurfaceAuditDto::default()
    });
    let ok_viols = check_report_coherence(&rep);
    assert!(
        !ok_viols.iter().any(|v| matches!(
            v.kind,
            CoherenceViolationKind::ProjectedDomainsInvalid
                | CoherenceViolationKind::Composite3dSurfaceInconsistent
        )),
        "valid composite surface should have zero Rules 25-26 violations: {ok_viols:?}"
    );

    // Trigger Rule 25 (overlapping projected_domains + identity > 100) and Rule 26
    // (disulfide_pairs_total_count < disulfide_pairs.len() + missing template_accession).
    let sa = rep.chains[0].surface_audit.as_mut().expect("sa");
    sa.template_accession = None;
    sa.disulfide_pairs_total_count = 0;
    sa.projected_domains[1].query_span = ConstructSpan1::from_raw_1based(230, 421).expect("ov");
    sa.projected_domains[1].identity_pct = 105;

    let bad_viols = check_report_coherence(&rep);
    assert!(
        bad_viols
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::ProjectedDomainsInvalid)
    );
    assert!(
        bad_viols
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Composite3dSurfaceInconsistent)
    );
}

fn pos1(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("non-zero construct pos")
}

fn make_rebasable_composite_model(
    cargo_len: usize,
) -> crate::structural_model::ChainStructuralModel {
    use crate::chain_eval::holo_propagate::VettedCofactorContactsBuf;
    use crate::crop_3d::GlobularFoldAuthority;
    use crate::structural_model::{ChainStructuralModel, DomainTopologySpan, ProjectedDomain3d};
    use pvault_core::types::{FrameMask, ModelAtom};
    use std::sync::Arc;

    let dom_seq = vec![Residue::A; 20];
    let deg = std::f32::consts::PI / 180.0;
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &dom_seq,
        &vec![(-57.0 * deg, -47.0 * deg, std::f32::consts::PI); dom_seq.len()],
    );
    let tpl = Arc::new(super::fixtures::build_synthetic_precomputed_3d(
        &dom_seq, atoms, None,
    ));

    let make_dom = |s0: usize, e0: usize, acc: &str| {
        let map = DomainResidueMap::from_segments_0based(&[(s0, e0)], cargo_len);
        let topo = map.to_topology_span(cargo_len).expect("valid topology");
        let span = match topo {
            DomainTopologySpan::Contiguous(sp) => sp,
            DomainTopologySpan::Discontinuous(ref segs) => segs[0],
        };
        ProjectedDomain3d {
            topology: topo,
            residue_map: map,
            template: Arc::clone(&tpl),
            projection: AtomConstructProjection {
                construct_to_atom: vec![None; e0 - s0],
                atom_to_construct: vec![None; dom_seq.len()],
                is_identity: false,
            },
            vetted_cofactor_contacts: VettedCofactorContactsBuf::default(),
            verified_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: vec![s0 + 2],
            provenance_segments: vec![ProjectedDomainTemplateDto {
                query_span: span,
                template_accession: acc.to_owned(),
                template_source: Some(StructureSource::WwPdb),
                mapped_residues: 90,
                identity_pct: 95,
            }],
            per_res_hse: Vec::new(),
            atom_topo_mask: FrameMask::<ModelAtom>::from_vec(vec![false; dom_seq.len()]),
            fold_authority: GlobularFoldAuthority::GlobularCompact,
        }
    };

    let dom_a = make_dom(0, 100, "6L27_A");
    let dom_b = make_dom(115, 215, "9IAY_A");
    let surface_audit = ChainSurfaceAuditDto {
        max_sap_8a: 0.45,
        folded_surface_residues_count: 140,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: pos1(20),
            res_j_1based: pos1(75),
            cb_distance_a: 3.9,
            ca_distance_a: 5.4,
        }],
        disulfide_pairs_total_count: 1,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: pos1(130),
            hse_up: 3,
            coord_8a: 5,
        }],
        exposed_free_cysteines_total_count: 1,
        metal_coordinated_cysteines_count: 1,
        metal_coordinated_residues: vec![pos1(160)],
        template_accession: Some("6L27_A+9IAY_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(90),
        projected_domains: vec![
            dom_a.provenance_segments[0].clone(),
            dom_b.provenance_segments[0].clone(),
        ],
        ..ChainSurfaceAuditDto::default()
    };

    let mut pocket_vec = vec![false; cargo_len];
    pocket_vec[125] = true;
    ChainStructuralModel {
        domains: vec![dom_a, dom_b],
        surface_audit: Some(surface_audit),
        cofactor_pocket_mask: FrameMask::from_vec(pocket_vec),
        disulfide_bonded_cys_1based: vec![pos1(20), pos1(75)],
        redox_occupied_cys_1based: vec![pos1(20), pos1(75), pos1(160)],
        raw_tail_exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: pos1(218),
            hse_up: 2,
            coord_8a: 4,
        }],
        ..ChainStructuralModel::default()
    }
}

#[test]
fn structural_model_rebase_shifts_all_construct_fields_and_passes_coherence() {
    let cargo_len = 220usize;
    let offset0 = 40usize;
    let expressed_len = cargo_len + offset0;
    let mut model = make_rebasable_composite_model(cargo_len);

    model.rebase_construct_positions(offset0, expressed_len);

    assert_eq!(
        model.domains[0].provenance_segments[0].query_span,
        ConstructSpan1::from_raw_1based(41, 140).expect("span")
    );
    assert_eq!(
        model.domains[1].provenance_segments[0].query_span,
        ConstructSpan1::from_raw_1based(156, 255).expect("span")
    );
    assert_eq!(
        model.domains[0].propagated_metal_cys_construct_indices,
        vec![42]
    );
    assert_eq!(
        model.domains[1].propagated_metal_cys_construct_indices,
        vec![157]
    );
    assert_eq!(model.disulfide_bonded_cys_1based, vec![pos1(60), pos1(115)]);
    assert_eq!(
        model.redox_occupied_cys_1based,
        vec![pos1(60), pos1(115), pos1(200)]
    );
    assert_eq!(model.raw_tail_exposed_free_cysteines.len(), 1);
    assert_eq!(
        model.raw_tail_exposed_free_cysteines[0].residue_1based,
        pos1(258)
    );
    assert_eq!(
        model.cofactor_pocket_mask.as_bool_slice().len(),
        expressed_len
    );
    assert!(model.cofactor_pocket_mask.as_bool_slice()[165]);
    assert!(!model.cofactor_pocket_mask.as_bool_slice()[125]);

    let surf = model.surface_audit.expect("rebased surface_audit");
    assert_eq!(surf.disulfide_pairs.len(), 1);
    assert_eq!(surf.disulfide_pairs[0].res_i_1based, pos1(60));
    assert_eq!(surf.disulfide_pairs[0].res_j_1based, pos1(115));
    assert_eq!(surf.disulfide_pairs_total_count, 1);
    assert_eq!(surf.exposed_free_cysteines.len(), 1);
    assert_eq!(surf.exposed_free_cysteines[0].residue_1based, pos1(170));
    assert_eq!(surf.exposed_free_cysteines_total_count, 1);
    assert_eq!(surf.metal_coordinated_residues, vec![pos1(200)]);
    assert_eq!(
        surf.projected_domains[0].query_span,
        ConstructSpan1::from_raw_1based(41, 140).expect("span")
    );
    assert_eq!(
        surf.projected_domains[1].query_span,
        ConstructSpan1::from_raw_1based(156, 255).expect("span")
    );

    let mut report = make_minimal_report(expressed_len);
    report.chains[0].surface_audit = Some(surf);
    let viols = check_report_coherence(&report);
    assert!(
        !viols.iter().any(|v| matches!(
            v.kind,
            CoherenceViolationKind::ProjectedDomainsInvalid
                | CoherenceViolationKind::Composite3dSurfaceInconsistent
        )),
        "rebased composite surface_audit must pass coherence Rules 25-26: {viols:?}"
    );
}
