//! Wave 3 producer-spine consolidation, `RW-2` chimera bimodal trimming, `RW-6` Stage 3
//! reordering & `resolved_3d_mask`, `RW-12` `CladeEvalOutcome::Audited { neff }`, and
//! `N = 1` / `N >= 2` unified evaluator regression tests (`INV-W3-*`).

use crate::ConstructDefectKind;
use crate::chain_eval::{
    ChainTopologyClass, CladeAlignmentStats, CladeEvalOutcome, PrecomputedChainSpine,
    RescueTrackOutcome, compute_aligned_span_and_unaudited_segments_with_topology,
    extract_effective_domain_topology,
};
use crate::crop_3d::{FourLayerCropInput, resolve_4layer_3d_soluble_core_crop};
use crate::dto::ConstructColumnViolationDto;
use crate::projection::AtomConstructProjection;
use crate::rescue::ProssRescueAbstention;
use crate::structural_model::{
    AdmittedDomainTemplate, ChainStructuralModel, DomainEvoView, DomainResidueMap,
    DomainTopologySpan, WindowHoloVetting,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, PrecomputedChainSpineCore, UnifiedDomain3dEvalInput,
};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, MembraneNTermTopology, TopologySpanDto,
    TopologySpanKind, compute_soluble_core_crop, evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, CentroidCol1, CentroidColSpan1, ClusterId, ConstructPos1,
    ConstructSpan1, DeltaOp, FrameMask, P3dChainId, PolypeptideSlice, Residue, SequenceDelta,
    SequenceTermini, StructureSource, SubRank,
};
use pvault_query::reader::{TransitiveClusterHit, ViolationSeverityTier};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};
use std::num::NonZeroU16;
use std::sync::Arc;

fn nz(n: u16) -> NonZeroU16 {
    NonZeroU16::new(n).expect("non-zero u16")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("valid pos")
}

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect()
}

fn build_hit_with_ops(
    ops: Vec<DeltaOp>,
    start_1based: u16,
    end_1based: u16,
) -> TransitiveClusterHit {
    let len = end_1based.saturating_sub(start_1based).saturating_add(1);
    TransitiveClusterHit {
        cluster_id: ClusterId::new(1).expect("cid"),
        centroid_seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
        alignment_score: 500,
        bit_score: 250.0,
        e_value: 1e-60,
        pct_id_to_query: 55,
        pct_id_aligned: 55,
        core_pct_id: 55,
        cov_query: 100,
        cov_target: 100,
        query_span: cspan(start_1based, end_1based),
        centroid_span: CentroidColSpan1::from_raw_1based(1, len).expect("cspan"),
        centroid_len: len,
        member_count: 20,
        aln_len: u32::from(len),
        matches_1d: len / 2,
        mismatches_1d: len / 2,
        gap_opens: 0,
        cigar: String::new(),
        query_to_centroid: SequenceDelta {
            start_pos: start_1based.saturating_sub(1),
            ops,
        },
    }
}

fn push_periodic_id_ops(ops: &mut Vec<DeltaOp>, len: usize, match_every: usize) {
    let mut i = 0usize;
    while i < len {
        let is_match = i.is_multiple_of(match_every);
        let mut run = 1usize;
        while i + run < len && (i + run).is_multiple_of(match_every) == is_match {
            run += 1;
        }
        let n = u16::try_from(run).expect("run fits u16");
        if is_match {
            ops.push(DeltaOp::Match { len: nz(n) });
        } else {
            ops.push(DeltaOp::Substitute {
                ranks: vec![SubRank::from_u8(1).expect("subrank"); run],
            });
        }
        i += run;
    }
}

fn build_synthetic_p3d(
    residues: &[Residue],
    quality_q: Vec<u8>,
    source: StructureSource,
    acc: &str,
) -> Arc<PrecomputedCluster3d> {
    let n = residues.len();
    let deg = core::f32::consts::PI / 180.0;
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        residues,
        &vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); n],
    );
    // Pack high-quality residues into a compact 3D globular lattice so `GlobularFoldAuthority`
    // classifies them as `GlobularCompact` while low-pLDDT tails extend out linearly.
    for (idx, atom) in atoms.iter_mut().enumerate() {
        if quality_q.get(idx).copied().unwrap_or(0) >= 70 {
            atom.ca = [
                ((idx % 4) as f32) * 4.5,
                (((idx / 4) % 5) as f32) * 4.5,
                ((idx / 20) as f32) * 4.5,
            ];
        } else {
            atom.ca = [100.0 + (idx as f32) * 3.8, 0.0, 0.0];
        }
    }
    let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(residues, &atoms, None)
        .expect("valid frame");
    frame0.quality_q = quality_q;
    let n_u16 = u16::try_from(n).expect("len u16");
    Arc::new(PrecomputedCluster3d {
        rep_residues: residues.to_vec(),
        resolved_3d: ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(source),
            license: None,
            chain_residues: residues.to_vec(),
            ensemble: StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, n_u16),
            full_chain_len: Some(n_u16),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(85),
            mean_b_factor: None,
            resolution_angstroms: (source == StructureSource::WwPdb).then_some(1.8),
            primary_accession: Some(acc.to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    })
}

#[test]
fn w3_rw2_bimodal_trim_forward_reverse_mirror_uniform_and_discontinuous() {
    // 1. Forward chimera (GFP 238 aa @ 98% ID + HaloTag 260 aa @ 17% ID): right tail trimmed!
    let mut ops_fwd = Vec::new();
    ops_fwd.push(DeltaOp::Match { len: nz(238) });
    push_periodic_id_ops(&mut ops_fwd, 260, 6); // 16.7% ID
    let hit_fwd = build_hit_with_ops(ops_fwd, 1, 498);
    let topo_fwd = extract_effective_domain_topology(&hit_fwd, 498);
    let spans_fwd = topo_fwd.segments();
    assert_eq!(spans_fwd.len(), 1);
    assert_eq!(spans_fwd[0].start_1based(), 1);
    assert!(
        spans_fwd[0].end_1based() <= 245 && spans_fwd[0].end_1based() >= 235,
        "Forward bimodal tail must trim near aa 238, got {:?}",
        spans_fwd[0]
    );

    // 2. Reversed chimera (CKAP5 260 aa @ 17% ID + GFP 238 aa @ 98% ID): left tail trimmed!
    let mut ops_rev = Vec::new();
    push_periodic_id_ops(&mut ops_rev, 260, 6);
    ops_rev.push(DeltaOp::Match { len: nz(238) });
    let hit_rev = build_hit_with_ops(ops_rev, 1, 498);
    let topo_rev = extract_effective_domain_topology(&hit_rev, 498);
    let spans_rev = topo_rev.segments();
    assert_eq!(spans_rev.len(), 1);
    assert_eq!(spans_rev[0].end_1based(), 498);
    assert!(
        spans_rev[0].start_1based() >= 254 && spans_rev[0].start_1based() <= 264,
        "Reversed bimodal tail must trim symmetrically near aa 261, got {:?}",
        spans_rev[0]
    );

    // 3. Exact mirror symmetry with zero-sum 25%-ID flank (`1 Match + 3 Sub` -> +3 - 3 = 0).
    let mut ops_z_fwd = vec![DeltaOp::Match { len: nz(160) }];
    push_periodic_id_ops(&mut ops_z_fwd, 160, 4); // exact 25% ID, zero net Kadane score
    let mut ops_z_rev = ops_z_fwd.clone();
    ops_z_rev.reverse();
    let t_zf = extract_effective_domain_topology(&build_hit_with_ops(ops_z_fwd, 1, 320), 320);
    let t_zr = extract_effective_domain_topology(&build_hit_with_ops(ops_z_rev, 1, 320), 320);
    let sf = t_zf.segments()[0];
    let sr = t_zr.segments()[0];
    assert_eq!(
        (sf.start_1based(), sf.end_1based()),
        (321 - sr.end_1based(), 321 - sr.start_1based()),
        "Zero-sum 25%-ID flanks must trim with exact mirror symmetry: fwd={sf:?}, rev={sr:?}"
    );

    // 4. Uniform 35%-ID divergent homolog across 300 aa -> ZERO trimming!
    let mut ops_uniform = Vec::new();
    push_periodic_id_ops(&mut ops_uniform, 300, 3); // 33.3% ID uniform
    let t_uni = extract_effective_domain_topology(&build_hit_with_ops(ops_uniform, 1, 300), 300);
    assert_eq!(
        t_uni.segments(),
        &[cspan(1, 300)],
        "Uniform 33% divergent homolog must NEVER be trimmed"
    );

    // 5. Discontinuous insertion chimera (`230M + 238D + 75M`): both lobes preserved!
    let ops_ins = vec![
        DeltaOp::Match { len: nz(230) },
        DeltaOp::Delete { len: nz(238) },
        DeltaOp::Match { len: nz(75) },
    ];
    let t_ins = extract_effective_domain_topology(&build_hit_with_ops(ops_ins, 1, 543), 543);
    assert_eq!(
        t_ins.segments(),
        &[cspan(1, 230), cspan(469, 543)],
        "Discontinuous insertion chimera lobes must stay intact"
    );
}

#[test]
fn w3_rw2_exact_set_difference_unaudited_segments_uses_stage1_topology() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK".repeat(5));
    let seq_len = seq.len(); // 300 aa
    // Aligned only on [1..=100] and [201..=300]; internal [101..=200] is globular unaligned.
    let (aligned_span, unaudited) = compute_aligned_span_and_unaudited_segments_with_topology(
        &seq,
        None,
        &[(0, 100), (200, 300)],
        Some(&[]),
    );
    assert_eq!(aligned_span, Some(cspan(1, 300)));
    assert_eq!(unaudited, vec![cspan(101, 200)]);

    // When Stage-1 marks [1..=60] as LowComplexityIdr overhang and [61..=300] is aligned,
    // [1..=60] is filtered as an IDR overhang rather than emitted as UNAUDITED_UNALIGNED_SEGMENT.
    let idr_span = TopologySpanDto {
        kind: TopologySpanKind::LowComplexityIdr,
        span: cspan(1, 60),
        peak_score: 0.95,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    };
    let (_, unaudited_idr) = compute_aligned_span_and_unaudited_segments_with_topology(
        &seq,
        None,
        &[(60, seq_len)],
        Some(&[idr_span]),
    );
    assert!(
        unaudited_idr.is_empty(),
        "Stage-1 LowComplexityIdr flank must be excluded from unaudited_segments: {unaudited_idr:?}"
    );
}

#[test]
fn w3_rw6_resolved_3d_mask_excludes_afdb_disorder_track_and_rebases_cleanly() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK".repeat(2));
    // Mature experimental PDB covers aa 21..=120 (100 aa); parallel AFDB covers full 1..=120.
    let pdb_p3d = build_synthetic_p3d(
        &seq[20..120],
        vec![20u8; 100],
        StructureSource::WwPdb,
        "1MAT_A",
    );
    let afdb_p3d = build_synthetic_p3d(
        &seq,
        vec![92u8; 120],
        StructureSource::AfdbSwissProt,
        "AF-MAT",
    );
    let pdb_proj = AtomConstructProjection::build(&pdb_p3d, &seq);
    let afdb_proj = AtomConstructProjection::build(&afdb_p3d, &seq);
    let dom = AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(cspan(1, 120)),
        residue_map: DomainResidueMap::identity(120),
        p3d: pdb_p3d,
        afdb_disorder_track: Some(AfdbDisorderTrack {
            p3d: afdb_p3d,
            projection: afdb_proj,
        }),
        proj: pdb_proj,
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: true,
    };
    let mask = ChainStructuralModel::compute_resolved_3d_mask(&[dom], 120);
    assert!(
        mask.as_bool_slice()[..20].iter().all(|&b| !b),
        "SP/unmodeled 1..=20 covered ONLY by afdb_disorder_track must remain false in resolved_3d_mask"
    );
    assert!(
        mask.as_bool_slice()[20..120].iter().all(|&b| b),
        "Primary PDB-mapped 21..=120 must be true in resolved_3d_mask"
    );

    // Rebase with offset0 = 15 (N-term tag) and verify both masks shift accurately.
    let mut model = ChainStructuralModel {
        resolved_3d_mask: mask.clone(),
        cofactor_pocket_mask: FrameMask::from_vec((0..120).map(|i| i == 50).collect()),
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(15, 140);
    assert_eq!(model.resolved_3d_mask.len(), 140);
    assert!(!model.resolved_3d_mask.as_bool_slice()[34]);
    assert!(model.resolved_3d_mask.as_bool_slice()[35]);
    assert!(model.cofactor_pocket_mask.as_bool_slice()[65]);

    // Rebase with offset0 = 0 (C-term tag expansion) must pad both masks to new length.
    let mut model_c = ChainStructuralModel {
        resolved_3d_mask: mask,
        cofactor_pocket_mask: FrameMask::from_vec((0..120).map(|i| i == 50).collect()),
        ..ChainStructuralModel::default()
    };
    model_c.rebase_construct_positions(0, 150);
    assert_eq!(model_c.resolved_3d_mask.len(), 150);
    assert_eq!(model_c.cofactor_pocket_mask.len(), 150);
    assert!(!model_c.resolved_3d_mask.as_bool_slice()[120]);
}

#[test]
fn w3_rw6_composite_2domain_crop_uses_unioned_masks_and_stage31_holo_isolation() {
    // Construct (270 aa): 35-aa N-IDR (1..=35) + 95-aa DomA (36..=130) + 10-aa linker (131..=140)
    // + 95-aa DomB (141..=235) + 35-aa C-IDR (236..=270).
    let idr = "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQ"; // 35 aa
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHAAVKLVAA"; // 95 aa
    let dom_b = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFAA"; // 95 aa
    let full = format!("{idr}{dom_a}GGGGSGGGGS{dom_b}{idr}");
    let seq = parse_res(&full);
    assert_eq!(seq.len(), 270);
    let poly = PolypeptideSlice::full_length(&seq);

    // Domain 1 covers [0..=130) with low pLDDT 32 on 0..35 and high pLDDT 92 on 35..130.
    let mut q1 = vec![32u8; 130];
    q1[35..130].fill(92);
    let p3d_1 = build_synthetic_p3d(&seq[0..130], q1, StructureSource::AlphaFold3, "AF-DOM1");
    let proj_1 = AtomConstructProjection::identity(130);

    // Domain 2 covers [140..=270) with high pLDDT 92 on 0..95 (construct 140..235) and low pLDDT 32 on 95..130 (construct 235..270).
    let mut q2 = vec![32u8; 130];
    q2[0..95].fill(92);
    let p3d_2 = build_synthetic_p3d(&seq[140..270], q2, StructureSource::AlphaFold3, "AF-DOM2");
    let proj_2 = AtomConstructProjection::identity(130);

    // Poison spine cofactor_pocket_mask at N-term aa 5 (must be IGNORED on composite N >= 2!).
    let mut spine = PrecomputedChainSpine::empty_short_circuit(270);
    spine.cofactor_pocket_mask.as_bool_mut_slice()[4] = true;

    let mut base_crop = compute_soluble_core_crop(poly);
    for (s, e) in [(1u16, 35u16), (236, 270)] {
        base_crop.topology_spans.push(TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span: cspan(s, e),
            peak_score: 0.95,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );

    // Put a Stage-3.1 terminal cofactor pocket on Domain 2 at local index 110 (= construct 250, 1-based 251)
    // to verify C-term crop halts BEFORE aa 251 while N-term trims freely despite poisoned spine[4]!
    let mut local_cof_2 = vec![false; 130];
    local_cof_2[110] = true;
    let holo_2 = WindowHoloVetting {
        verified_cofactors: Vec::new(),
        construct_verified_cofactor_spans: Vec::new(),
        local_cofactor_pocket_mask: local_cof_2,
        construct_vetted_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        local_propagated_metal_cys: Vec::new(),
        construct_propagated_metal_cys: Vec::new(),
    };
    let admitted = vec![
        AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(1, 130)),
            residue_map: DomainResidueMap::contiguous(0, 130),
            p3d: p3d_1,
            afdb_disorder_track: None,
            proj: proj_1,
            provenance_segments: Vec::new(),
            evo: None,
            holo: None,
            from_primary_spine: false,
            surface_eligible: true,
        },
        AdmittedDomainTemplate {
            topology: DomainTopologySpan::Contiguous(cspan(141, 270)),
            residue_map: DomainResidueMap::contiguous(140, 270),
            p3d: p3d_2,
            afdb_disorder_track: None,
            proj: proj_2,
            provenance_segments: Vec::new(),
            evo: None,
            holo: Some(holo_2),
            from_primary_spine: false,
            surface_eligible: true,
        },
    ];
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop,
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &admitted,
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cleavage,
    });
    assert!(
        out.crop.crop_applied,
        "Composite 2-domain IDR crop must apply"
    );
    let rec = out.crop.recommended_span.expect("recommended span");
    assert!(
        rec.start_1based() >= 25 && rec.start_1based() <= 35,
        "N-term IDR must trim past poisoned spine[4] to DomA loop cushion, got {rec:?}"
    );
    assert!(
        rec.end_1based() >= 251,
        "C-term must preserve Stage-3.1 DomB terminal cofactor pocket (aa 251), got {rec:?}"
    );
}

#[test]
fn w3_rw12_audited_clade_outcome_never_allows_zero_or_nan_neff() {
    let viol = ConstructColumnViolationDto {
        query_pos_1based: Some(cpos(10)),
        centroid_col_1based: CentroidCol1::new(10).expect("col1"),
        conserved_residue: "H".to_owned(),
        actual_residue: Some("A".to_owned()),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.0,
        clade_occupancy: 1.0,
        in_cofactor_contact: false,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };
    for bad_neff in [0.0_f32, -5.0_f32, f32::NAN, f32::INFINITY] {
        let outcome = CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols: 100,
                aligned_pct_id: 95.0,
                cluster_homologs: 20,
                aligned_homologs: 20,
                aligned_neff: bad_neff,
            },
            vec![viol.clone()],
        );
        match &outcome {
            CladeEvalOutcome::Audited { neff, .. } => {
                assert!(
                    neff.is_finite() && *neff >= 1.0,
                    "RW-12 invariant violated for bad_neff={bad_neff}: Audited neff={neff}"
                );
            }
            CladeEvalOutcome::ShallowClade { neff, .. } => {
                assert!(
                    neff.is_finite() && *neff >= 1.0,
                    "RW-12 invariant violated for bad_neff={bad_neff}: ShallowClade neff={neff}"
                );
            }
            other => panic!("Expected Audited or ShallowClade, got {other:?}"),
        }
        assert!(outcome.neff().is_some_and(|n| n.is_finite() && n >= 1.0));
    }
    assert_eq!(CladeEvalOutcome::NoCluster.neff(), None);
    assert_eq!(CladeEvalOutcome::EmptyWhereFilter.neff(), None);
}

fn open_tiny_single_seq_service(
    dir: &std::path::Path,
    seq_str: &str,
) -> pvault_query::service::VaultService<LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Tiny\nTINY_1/1-60 {seq_str}\n//\n");
    let pv_path = dir.join("tiny.pvault");
    let mut vw =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        vw.add_cluster(c)
    })
    .expect("sto");
    vw.finish(&pv_path).expect("finish");
    let reader = Arc::new(
        pvault_query::reader::VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap"))
            .expect("open"),
    );
    pvault_query::service::VaultService::new(reader)
}

#[test]
fn w3_unified_n1_partial_coverage_and_empty_fail_closed_preserving_spine_holo() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq = parse_res(seq_str);
    let svc = open_tiny_single_seq_service(tmp.path(), seq_str);
    let audit = crate::AuditSvc(&svc);

    let poly = PolypeptideSlice::full_length(&seq);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let zn = pvault_core::types::CofactorCode::from_ascii_const(b"ZN");
    let mut spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    spine.verified_3d_cofactors = vec![zn];
    spine.propagated_metal_cys_construct_indices = vec![10];
    spine.core = PrecomputedChainSpineCore::empty_short_circuit();

    // `surface_eligible = false` (e.g., < 50% partial coverage N = 1) must fail closed on
    // `surface_audit`, `resolved_3d_mask`, and rescue while preserving spine holo/redox!
    let p3d = build_synthetic_p3d(&seq[..20], vec![90u8; 20], StructureSource::WwPdb, "1TIN_A");
    let proj = AtomConstructProjection::build(&p3d, &seq);
    let dom = AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(cspan(1, 60)),
        residue_map: DomainResidueMap::identity(60),
        p3d,
        afdb_disorder_track: None,
        proj,
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: false,
    };
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let out = audit.evaluate_chain_domains_surface_and_rescue(
        vec![dom],
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: true,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            resolved_3d_mask: FrameMask::falses(seq.len()),
            single_track_fold_authority: None,
        },
        &mut mpnn_cache,
    );
    assert!(out.structural_model.surface_audit.is_none());
    assert!(
        out.structural_model
            .resolved_3d_mask
            .as_bool_slice()
            .iter()
            .all(|&b| !b)
    );
    assert_eq!(out.structural_model.verified_3d_cofactors, vec![zn]);
    assert_eq!(
        out.structural_model.redox_occupied_cys_1based,
        vec![cpos(11)]
    );
    assert_eq!(
        out.pross_outcome,
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d)
    );
}

#[test]
fn w3_unified_n1_valid_surface_keeps_projected_domains_empty() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq = parse_res(seq_str);
    let svc = open_tiny_single_seq_service(tmp.path(), seq_str);
    let audit = crate::AuditSvc(&svc);
    let poly = PolypeptideSlice::full_length(&seq);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();

    // Valid `N = 1` (`surface_eligible = true`) keeps `projected_domains` empty and populates
    // `template_accession`, `template_source`, and `template_coverage_pct`!
    let p3d_full = build_synthetic_p3d(&seq, vec![92u8; 60], StructureSource::WwPdb, "2FUL_A");
    let proj_full = AtomConstructProjection::identity(60);
    let (clade_1, hoisted_1) = crate::rescue::build_single_sequence_clade_and_hoisted(&seq);
    let dom_full = AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(cspan(1, 60)),
        residue_map: DomainResidueMap::identity(60),
        p3d: p3d_full,
        afdb_disorder_track: None,
        proj: proj_full,
        provenance_segments: Vec::new(),
        evo: Some(DomainEvoView {
            clade_profile: &clade_1,
            hoisted: &hoisted_1,
            aligned_cols: None,
        }),
        holo: None,
        from_primary_spine: true,
        surface_eligible: true,
    };
    let out_full = audit.evaluate_chain_domains_surface_and_rescue(
        vec![dom_full],
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: false,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            labeled_domains: &[],
            resolved_3d_mask: FrameMask::from_vec(vec![true; seq.len()]),
            single_track_fold_authority: None,
        },
        &mut mpnn_cache,
    );
    let surf = out_full
        .structural_model
        .surface_audit
        .expect("N=1 surface audit");
    assert!(
        surf.projected_domains.is_empty(),
        "N=1 must emit empty projected_domains"
    );
    assert_eq!(surf.template_accession.as_deref(), Some("2FUL_A"));
    assert_eq!(surf.template_source, Some(StructureSource::WwPdb));
    assert_eq!(surf.template_coverage_pct, Some(100));
    let _ = CentroidCol0::new(0);
}
