use super::*;
use crate::tests::fixtures::make_surface_audit;

#[test]
fn test_oxidizing_compartment_guard_on_speculative_geometry3d_metal() {
    // Disulfide-rich secreted ectodomain (SP + 5 disulfides) with speculative 2-Cys Geometry3d
    // call must NOT announce "Zn2+ / structural metal" without PdbHolo or conserved C4 shell.
    let mut cofactors = Vec::new();
    let sa_spec = make_surface_audit(5, 2);
    merge_extra_cofactors(
        &mut cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_spec),
            has_signal_peptide: true,
            clade_neff: Some(5.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert!(
        cofactors.is_empty(),
        "Speculative Geometry3d metal on disulfide-rich secreted ectodomain must be suppressed"
    );

    // Conserved 4-Cys tetrahedral shell (Neff >= 20) IS preserved even with signal peptide.
    let sa_c4 = make_surface_audit(4, 4);
    merge_extra_cofactors(
        &mut cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_c4),
            has_signal_peptide: true,
            clade_neff: Some(35.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cofactors.len(), 1);
    assert_eq!(cofactors[0].provenance, CofactorProvenance::Geometry3d);

    // Cytosolic protein (no signal peptide) with 2-Cys C2H2 zinc finger IS preserved.
    let mut cyto_cofactors = Vec::new();
    merge_extra_cofactors(
        &mut cyto_cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_spec),
            has_signal_peptide: false,
            clade_neff: Some(5.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cyto_cofactors.len(), 1);
    assert_eq!(cyto_cofactors[0].provenance, CofactorProvenance::Geometry3d);
}

#[test]
fn test_cmm3_single_cys_hx3h_spillover_rejected_and_two_cys_preserved() {
    let mut cofactors_1 = Vec::new();
    let sa_1 = make_surface_audit(0, 1);
    merge_extra_cofactors(
        &mut cofactors_1,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_1),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert!(
        cofactors_1.is_empty(),
        "metal_coordinated_cysteines_count == 1 (HxxxH spillover) must NOT emit Zn2+ / structural metal"
    );

    // Low-resolution cryo-EM (`has_full_cov_resolved_exp_pdb == false`) must NOT suppress Geometry3d,
    // whereas high-resolution apo PDB (`has_full_cov_resolved_exp_pdb == true`) DOES suppress it.
    let mut low_res_cofs = Vec::new();
    merge_extra_cofactors(
        &mut low_res_cofs,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&make_surface_audit(0, 4)),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(low_res_cofs.len(), 1);
    let mut high_res_cofs = Vec::new();
    merge_extra_cofactors(
        &mut high_res_cofs,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&make_surface_audit(0, 4)),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: true,
        },
    );
    assert!(high_res_cofs.is_empty());

    let mut cofactors_2 = Vec::new();
    let sa_2 = make_surface_audit(0, 2);
    merge_extra_cofactors(
        &mut cofactors_2,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_2),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cofactors_2.len(), 1);
    assert_eq!(cofactors_2[0].provenance, CofactorProvenance::Geometry3d);
}

#[test]
fn test_apo_oxidizing_1_span_level_cytosolic_sidedness_guard() {
    use pvault_core::prosite::MotifCatalogSource;
    use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCategory};

    static TYPE1_TM: [TopologySpanDto; 1] = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: match ConstructSpan1::from_raw_1based(50, 70) {
            Some(s) => s,
            None => unreachable!(),
        },
        peak_score: 2.5,
        heptad_stutters: None,
        provenance: None,
    }];

    let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(120)
        .map(|&b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let poly = PolypeptideSlice::full_length(&seq);
    let mk_motif = |id: &str, name: &str, s: u16, e: u16| MatchedCatalogMotifDto {
        id: id.to_owned(),
        secondary_id: None,
        handle: format!("@{id}"),
        name: name.to_owned(),
        pattern: String::new(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Curated,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![ConstructSpan1::from_raw_1based(s, e).expect("span")],
    };
    let mk_ctx = |topo_spans: &'static [TopologySpanDto]| ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        has_signal_peptide: true,
        tm_helices: u8::try_from(topo_spans.len()).unwrap_or(0),
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        topology_spans: topo_spans,
        ..ContextualMotifContext::default()
    };

    // 1. Pure secreted SP+ protein (0 TMs): uncorroborated Motif1d suppressed
    let gata_ecto = mk_motif("gata_zinc_finger", "GATA / FCS-Like C4 Zinc Finger", 30, 55);
    assert!(
        partition_chain_motifs(&[gata_ecto], &mk_ctx(&[]))
            .cofactors
            .is_empty()
    );

    // 2. Type-I TM (SP + TM 50..=70, N-term outside): ecto, straddle, intramembrane suppressed;
    //    strictly cytosolic RING (80..=110) preserved.
    let type1_ctx = mk_ctx(&TYPE1_TM);
    for (s, e, desc) in [
        (20, 40, "ectodomain"),
        (60, 85, "TM-straddling"),
        (52, 68, "intramembrane"),
    ] {
        let m = mk_motif("ring_finger_c3hc4", "RING Finger C3HC4 Zinc Finger", s, e);
        assert!(
            partition_chain_motifs(&[m], &type1_ctx)
                .cofactors
                .is_empty(),
            "{desc} Motif1d must be suppressed"
        );
    }
    let ring_cyto = mk_motif(
        "ring_finger_c3hc4",
        "RING Finger C3HC4 Zinc Finger",
        80,
        110,
    );
    let preserved = partition_chain_motifs(&[ring_cyto], &type1_ctx);
    assert_eq!(preserved.cofactors.len(), 1);
}

#[test]
fn class1_oxidoreductase_cxxxxc_hexapeptide_and_ig_constant_tail_predicates() {
    let gsr: Vec<Residue> = b"GGTCVNVGCVPK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    // Order-invariant match at 1-based positions 4..=9 (`CVNVGC`).
    assert!(matches_class1_oxidoreductase_cxxxxc_hexapeptide(&gsr, 4, 9));
    assert!(matches_class1_oxidoreductase_cxxxxc_hexapeptide(&gsr, 9, 4));
    // Wrong spacing, zero/OOB index, and non-matching hexapeptide must return false.
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 4, 8
    ));
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 0, 5
    ));
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 8, 13
    ));
    let non_match: Vec<Residue> = b"GGTCANAGCVPK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &non_match, 4, 9
    ));

    let sp = ConstructSpan1::from_raw_1based(110, 206).expect("valid span");
    let pos = |p: u16| pvault_core::types::ConstructPos1::new(p).expect("pos");
    assert!(!is_in_ig_constant_or_tail(&[sp], pos(109)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(110)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(206)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(214)));
    assert!(!is_in_ig_constant_or_tail(&[sp], pos(215)));
}

fn make_test_projected_domain_3d(
    s0: usize,
    e0: usize,
    secondary_acc: Option<&str>,
) -> crate::structural_model::ProjectedDomain3d {
    use crate::projection::AtomConstructProjection;
    use crate::structural_model::{DomainResidueMap, DomainTopologySpan, ProjectedDomain3d};
    use pvault_core::types::Construct;
    use std::sync::Arc;

    let dom_len = e0 - s0;
    let res = vec![Residue::A; dom_len];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &res,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); dom_len],
    );
    let mut pre = crate::tests::fixtures::build_synthetic_precomputed_3d(&res, atoms, None);
    pre.resolved_3d.secondary_accession = secondary_acc.map(str::to_owned);
    let proj = AtomConstructProjection::<Construct>::build(&pre, &res);
    let map = DomainResidueMap::contiguous(s0, e0);
    let topo = DomainTopologySpan::from_segments_0based(&[(s0, e0)], e0).expect("topo");
    let modality = crate::structural_model::Domain3dModality::classify_with_fold(
        pre.resolved_3d.structure_source,
        pre.resolved_3d.resolution_angstroms,
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    ProjectedDomain3d {
        topology: topo,
        residue_map: map,
        template: Arc::new(pre),
        projection: proj,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality,
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    }
}

#[test]
fn item8_secreted_synthetic_and_chimeric_linker_furin_positive_and_negative_gates() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "DOM".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };

    // 1. Positive (Gate 1): EPO-GGGSGRRKRGGGS-LYZ synthetic Gly-Ser spacer under Secreted emits
    //    Furin motif; Cytosolic abstains.
    let seq_syn = parse(&format!(
        "{}GGGSGRRKRGGGS{}",
        "A".repeat(40),
        "V".repeat(40)
    ));
    let doms_syn = [mk_dom(1, 40), mk_dom(54, 93)];
    let mut out_sec = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_syn,
            intent: ConstructCompartmentIntent::Secreted,
            domains: &doms_syn,
            projected_domains_3d: &[],
            stage2_aligned_query_cols: None,
            detected_tags: &[],
            target_core_span: None,
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_sec,
    );
    assert_eq!(out_sec.len(), 1);
    assert!(out_sec[0].is_secreted_synthetic_linker_furin());
    assert_eq!(out_sec[0].span, ConstructSpan1::from_raw_1based(46, 49));

    let mut out_cyto = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_syn,
            intent: ConstructCompartmentIntent::Cytosolic,
            domains: &doms_syn,
            projected_domains_3d: &[],
            stage2_aligned_query_cols: None,
            detected_tags: &[],
            target_core_span: None,
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_cyto,
    );
    assert!(out_cyto.is_empty(), "Cytosolic intent must abstain");
}

#[test]
fn item8_secreted_chimeric_junction_and_negative_furin_gates() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
    use pvault_core::types::CentroidCol0;

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "DOM".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };

    let run_furin = |seq: &[Residue],
                     doms: &[ConstructDomainSpanDto],
                     proj: &[crate::structural_model::ProjectedDomain3d],
                     cols: Option<&[Option<CentroidCol0>]>| {
        let mut out = Vec::new();
        append_secreted_synthetic_linker_furin_motifs(
            &SecretedFurinScanCtx {
                expressed_residues: seq,
                intent: ConstructCompartmentIntent::Secreted,
                domains: doms,
                projected_domains_3d: proj,
                stage2_aligned_query_cols: cols,
                detected_tags: &[],
                target_core_span: None,
                sp_cleavage_pos: None,
                has_canonical_leader: false,
                effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
            },
            &mut out,
        );
        out
    };

    // 2. Positive (Gate 2): Distinct canonical UniProt accessions on flanking 3D templates with
    //    non-synthetic 8-aa junction (`AARRKRAA`) and NO single native cluster spanning both.
    let seq_chim = parse(&format!("{}AARRKRAA{}", "A".repeat(40), "V".repeat(40)));
    let doms_chim = [mk_dom(1, 40), mk_dom(49, 88)];
    let proj_diff = [
        make_test_projected_domain_3d(0, 40, Some("P01588")),
        make_test_projected_domain_3d(48, 88, Some("P61626")),
    ];
    let out_chim = run_furin(&seq_chim, &doms_chim, &proj_diff, None);
    assert_eq!(out_chim.len(), 1, "Cross-gene chimeric junction must fire");

    // 3. Negative (Single-native-cluster guard): Same cross-species ortholog 3D templates covered
    //    by ONE full-length native cluster alignment MUST abstain!
    let full_cols: Vec<Option<CentroidCol0>> = (0..seq_chim.len())
        .map(|i| CentroidCol0::new(u16::try_from(i).expect("u16")))
        .collect();
    let out_native_orth = run_furin(&seq_chim, &doms_chim, &proj_diff, Some(&full_cols));
    assert!(
        out_native_orth.is_empty(),
        "Single full-length native cluster covering both domains must NOT trigger chimeric Gate 2"
    );

    // 3b. Negative (N-terminally fusion-tagged expressed frame, e.g. MBP-TEV- prefix of 100 aa):
    //     `stage2_aligned_query_cols` is ALREADY rebased to expressed coordinates with leading
    //     `None` padding (`0..offset0`), so shifted native domains must still abstain (no double shift).
    let fusion_offset0: usize = 100;
    let seq_fused = parse(&format!(
        "{}{}AARRKRAA{}",
        "M".repeat(fusion_offset0),
        "A".repeat(40),
        "V".repeat(40)
    ));
    let doms_fused = [mk_dom(101, 140), mk_dom(149, 188)];
    let proj_fused = [
        make_test_projected_domain_3d(100, 140, Some("P01588")),
        make_test_projected_domain_3d(148, 188, Some("P61626")),
    ];
    let mut fused_cols: Vec<Option<CentroidCol0>> = vec![None; fusion_offset0];
    fused_cols
        .extend((0..seq_chim.len()).map(|i| CentroidCol0::new(u16::try_from(i).expect("u16"))));
    let out_fused_native = run_furin(&seq_fused, &doms_fused, &proj_fused, Some(&fused_cols));
    assert!(
        out_fused_native.is_empty(),
        "N-terminally fusion-tagged native multi-domain protein with expressed-frame None-padded cols must NOT trigger chimeric Furin"
    );

    // 4. Negative: Same-gene 2-template composite-3D (`P01588` + `P01588`) abstains.
    let proj_same = [
        make_test_projected_domain_3d(0, 40, Some("P01588")),
        make_test_projected_domain_3d(48, 88, Some("P01588")),
    ];
    let out_same_gene = run_furin(&seq_chim, &doms_chim, &proj_same, None);
    assert!(
        out_same_gene.is_empty(),
        "Same-gene composite 3D templates must abstain"
    );
}

#[test]
fn item8_secreted_natural_loop_and_over60aa_furin_negative_gates() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "DOM".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };

    // 5. Negative: Natural {G, S, A, P, T}-rich (>=40%) loop + single `GS` + `RRKR` abstains,
    //    and `> 60 aa` gap with `GGGSGRRKRGGGS` abstains.
    let seq_nat = parse(&format!(
        "{}AAPTPGSRRKRPAPST{}",
        "A".repeat(40),
        "V".repeat(40)
    ));
    let doms_nat = [mk_dom(1, 40), mk_dom(57, 96)];
    let mut out_nat = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_nat,
            intent: ConstructCompartmentIntent::Secreted,
            domains: &doms_nat,
            projected_domains_3d: &[],
            stage2_aligned_query_cols: None,
            detected_tags: &[],
            target_core_span: None,
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_nat,
    );
    assert!(
        out_nat.is_empty(),
        "Natural G/S/A/P/T-rich loop with single GS + Furin must abstain"
    );

    let seq_wide = parse(&format!(
        "{}{}GGGSGRRKRGGGS{}{}",
        "A".repeat(40),
        "G".repeat(30),
        "S".repeat(30),
        "V".repeat(40)
    ));
    let doms_wide = [mk_dom(1, 40), mk_dom(114, 153)];
    let mut out_wide = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_wide,
            intent: ConstructCompartmentIntent::Secreted,
            domains: &doms_wide,
            projected_domains_3d: &[],
            stage2_aligned_query_cols: None,
            detected_tags: &[],
            target_core_span: None,
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_wide,
    );
    assert!(out_wide.is_empty(), "> 60 aa gap must abstain");
}

#[test]
fn wave1_secreted_cterm_tag_linker_furin_positive_negative_and_dedup() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
    use pvault_core::biophysics::{DetectedTerminalTagDto, TagTerminus, TerminalTagKind};

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "CARGO".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };
    let mk_ctag = |kind: TerminalTagKind, s1: u16, e1: u16| DetectedTerminalTagDto {
        kind,
        terminus: TagTerminus::CTerm,
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("ctag span"),
    };
    let cargo = "A".repeat(100);
    let run_ctag = |seq: &[Residue],
                    intent: ConstructCompartmentIntent,
                    doms: &[ConstructDomainSpanDto],
                    tag: DetectedTerminalTagDto,
                    core_end1: u16| {
        let mut out = Vec::new();
        append_secreted_synthetic_linker_furin_motifs(
            &SecretedFurinScanCtx {
                expressed_residues: seq,
                intent,
                domains: doms,
                projected_domains_3d: &[],
                stage2_aligned_query_cols: None,
                detected_tags: &[tag],
                target_core_span: ConstructSpan1::from_raw_1based(1, core_end1),
                sp_cleavage_pos: None,
                has_canonical_leader: false,
                effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
            },
            &mut out,
        );
        out
    };

    // 1. Positive: cargo(1..=100)-GGGGS(101..=105)-RKKR(106..=109)-GGGGS(110..=114)-His6(115..=120)
    let seq_gs_his = parse(&format!("{cargo}GGGGSRKKRGGGGSHHHHHH"));
    let out_gs_his = run_ctag(
        &seq_gs_his,
        ConstructCompartmentIntent::Secreted,
        &[mk_dom(1, 100)],
        mk_ctag(TerminalTagKind::HisTag, 115, 120),
        114,
    );
    assert_eq!(out_gs_his.len(), 1, "cargo-GGGGS-RKKR-GGGGS-His6 must fire");
    assert_eq!(
        out_gs_his[0].span,
        ConstructSpan1::from_raw_1based(106, 109)
    );

    // 2. Positive: direct cargo(1..=100)-RKKR(101..=104)-AviTag(105..=119) with ZERO GS spacer
    let seq_avi = parse(&format!("{cargo}RKKRGLNDIFEAQKIEWHE"));
    let out_avi = run_ctag(
        &seq_avi,
        ConstructCompartmentIntent::Secreted,
        &[mk_dom(1, 100)],
        mk_ctag(TerminalTagKind::AviTag, 105, 119),
        104,
    );
    assert_eq!(out_avi.len(), 1, "cargo-RKKR-AviTag must fire");
    assert_eq!(out_avi[0].span, ConstructSpan1::from_raw_1based(101, 104));

    // 3. Negative: P1' Proline (`RKKRP`) rejected by Duckert {P} rule
    let seq_pro = parse(&format!("{cargo}RKKRPGLNDIFEAQKIEWHE"));
    let out_pro = run_ctag(
        &seq_pro,
        ConstructCompartmentIntent::Secreted,
        &[mk_dom(1, 100)],
        mk_ctag(TerminalTagKind::AviTag, 106, 120),
        105,
    );
    assert!(out_pro.is_empty(), "RKKRP (P1' Pro) must abstain");

    // 4. Negative: Cytosolic intent abstains
    let out_cyto = run_ctag(
        &seq_avi,
        ConstructCompartmentIntent::Cytosolic,
        &[mk_dom(1, 100)],
        mk_ctag(TerminalTagKind::AviTag, 105, 119),
        104,
    );
    assert!(out_cyto.is_empty(), "Cytosolic intent must abstain");

    // 5. Deduplication: folded C-term fusion (e.g., cargo-GGGGS-RKKR-GGGGS-MBP where both
    //    inter-domain AND C-term tag scan cover 106..=109) emits ONCE!
    let seq_mbp = parse(&format!("{cargo}GGGGSRKKRGGGGS{}", "V".repeat(50)));
    let out_dedup = run_ctag(
        &seq_mbp,
        ConstructCompartmentIntent::Secreted,
        &[mk_dom(1, 100), mk_dom(115, 164)],
        mk_ctag(TerminalTagKind::Mbp, 115, 164),
        114,
    );
    assert_eq!(
        out_dedup.len(),
        1,
        "Folded C-term fusion hit must be deduplicated by ConstructSpan1"
    );
}

#[test]
fn wave1_secreted_cterm_tag_linker_furin_sw_soft_extension_synthetic_vs_native() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
    use pvault_core::biophysics::{DetectedTerminalTagDto, TagTerminus, TerminalTagKind};
    use pvault_core::types::CentroidCol0;

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "CARGO".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };
    let mk_ctag = |kind: TerminalTagKind, s1: u16, e1: u16| DetectedTerminalTagDto {
        kind,
        terminus: TagTerminus::CTerm,
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("ctag span"),
    };
    let cargo = "A".repeat(100);

    // 1. SW soft-extension over engineered C-terminal synthetic spacer strictly outside folded
    //    domain MUST still fire (`synthetic == true`).
    let seq_gs_his = parse(&format!("{cargo}GGGGSRKKRGGGGSHHHHHH"));
    let full_cols_gs: Vec<Option<CentroidCol0>> = (0..seq_gs_his.len())
        .map(|i| CentroidCol0::new(u16::try_from(i).expect("u16")))
        .collect();
    let mut out_sw_syn = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_gs_his,
            intent: ConstructCompartmentIntent::Secreted,
            domains: &[mk_dom(1, 100)],
            projected_domains_3d: &[],
            stage2_aligned_query_cols: Some(&full_cols_gs),
            detected_tags: &[mk_ctag(TerminalTagKind::HisTag, 115, 120)],
            target_core_span: ConstructSpan1::from_raw_1based(1, 114),
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_sw_syn,
    );
    assert_eq!(
        out_sw_syn.len(),
        1,
        "Engineered GGGGS-RKKR-GGGGS-His6 outside domain must fire even if SW soft-extends"
    );

    // 2. Native aligned C-terminal tail without synthetic spacer MUST abstain (0% FPR preserved).
    let seq_native_tail = parse(&format!("{cargo}AAAARKKRAAAAHHHHHH"));
    let full_cols_nat: Vec<Option<CentroidCol0>> = (0..seq_native_tail.len())
        .map(|i| CentroidCol0::new(u16::try_from(i).expect("u16")))
        .collect();
    let mut out_sw_nat = Vec::new();
    append_secreted_synthetic_linker_furin_motifs(
        &SecretedFurinScanCtx {
            expressed_residues: &seq_native_tail,
            intent: ConstructCompartmentIntent::Secreted,
            domains: &[mk_dom(1, 100)],
            projected_domains_3d: &[],
            stage2_aligned_query_cols: Some(&full_cols_nat),
            detected_tags: &[mk_ctag(TerminalTagKind::HisTag, 113, 118)],
            target_core_span: ConstructSpan1::from_raw_1based(1, 112),
            sp_cleavage_pos: None,
            has_canonical_leader: false,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
        },
        &mut out_sw_nat,
    );
    assert!(
        out_sw_nat.is_empty(),
        "Aligned native non-synthetic C-terminal tail must abstain"
    );
}

#[test]
fn wave5a_req6_secreted_nterm_sp_linker_furin_positive_and_negative_gates() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
    use pvault_core::types::{CentroidCol0, ConstructPos1};

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_dom = |s1: u16, e1: u16| ConstructDomainSpanDto {
        span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
        label: "CARGO".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    };
    let run_scan = |seq: &[Residue],
                    intent: ConstructCompartmentIntent,
                    dom_s1: u16,
                    cols: Option<&[Option<CentroidCol0>]>,
                    canon_leader: bool| {
        let mut out = Vec::new();
        append_secreted_synthetic_linker_furin_motifs(
            &SecretedFurinScanCtx {
                expressed_residues: seq,
                intent,
                domains: &[mk_dom(dom_s1, 130)],
                projected_domains_3d: &[],
                stage2_aligned_query_cols: cols,
                detected_tags: &[],
                target_core_span: ConstructSpan1::from_raw_1based(19, 130),
                sp_cleavage_pos: ConstructPos1::new(18),
                has_canonical_leader: canon_leader,
                effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
            },
            &mut out,
        );
        out
    };
    let sp18 = "MRSLLILVLCFLPLAALG";
    let cargo = "A".repeat(100);

    // 1. Positive: SP(1..=18) + GGGSRKKRGGGS(19..=30) + cargo(31..=130) under Secreted.
    let seq_sp_furin = parse(&format!("{sp18}GGGSRKKRGGGS{cargo}"));
    let mut partial_cols: Vec<Option<CentroidCol0>> = vec![None; seq_sp_furin.len()];
    for (i, slot) in partial_cols.iter_mut().enumerate().skip(28) {
        *slot = CentroidCol0::new(u16::try_from(i).expect("u16"));
    }
    let out_pos = run_scan(
        &seq_sp_furin,
        ConstructCompartmentIntent::Secreted,
        31,
        Some(&partial_cols),
        false,
    );
    assert_eq!(out_pos.len(), 1, "SP-GGGSRKKRGGGS-cargo must trigger Furin");
    assert_eq!(out_pos[0].span, ConstructSpan1::from_raw_1based(23, 26));

    // 2. Negative: Cytosolic abstains; 3. Negative: folded domain overlapping gap_s0 exits cleanly.
    assert!(
        run_scan(
            &seq_sp_furin,
            ConstructCompartmentIntent::Cytosolic,
            31,
            None,
            false
        )
        .is_empty()
    );
    assert!(
        run_scan(
            &seq_sp_furin,
            ConstructCompartmentIntent::Secreted,
            19,
            None,
            false
        )
        .is_empty()
    );

    // 4. Negative: native propeptide with mature-only alignment abstains; 5. Positive: canonical leader fires.
    let seq_pro = parse(&format!("{sp18}AAAARKKRAAAA{cargo}"));
    let mut mature_only_cols: Vec<Option<CentroidCol0>> = vec![None; seq_pro.len()];
    for (i, slot) in mature_only_cols.iter_mut().enumerate().skip(30) {
        *slot = CentroidCol0::new(u16::try_from(i).expect("u16"));
    }
    assert!(
        run_scan(
            &seq_pro,
            ConstructCompartmentIntent::Secreted,
            31,
            Some(&mature_only_cols),
            false
        )
        .is_empty()
    );
    let out_canon = run_scan(
        &seq_pro,
        ConstructCompartmentIntent::Secreted,
        31,
        Some(&mature_only_cols),
        true,
    );
    assert_eq!(
        out_canon.len(),
        1,
        "Canonical engineered leader + unaligned post-SP RKKR must fire"
    );
}

#[test]
fn lane_b_p3_22_c4_zinc_finger_emits_taxonomy_neutral_metal_class_and_p1_4_pf13738_fad() {
    use crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary;
    use crate::structural_model::ExpPdbCoverageAuthority;
    use pvault_core::types::CofactorClass;
    use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory};

    let mk_motif = |id: &str, name: &str, s: u16, e: u16| MatchedCatalogMotifDto {
        id: id.to_owned(),
        secondary_id: None,
        handle: format!("@{id}"),
        name: name.to_owned(),
        pattern: String::new(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Curated,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![ConstructSpan1::from_raw_1based(s, e).expect("span")],
    };

    let dummy_seq: Vec<Residue> = "MDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYAC"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let zn_pos = [
        pvault_core::types::ConstructPos1::new(20).expect("pos"),
        pvault_core::types::ConstructPos1::new(23).expect("pos"),
        pvault_core::types::ConstructPos1::new(37).expect("pos"),
        pvault_core::types::ConstructPos1::new(40).expect("pos"),
    ];

    // 1. P3-22: Bacterial prophage YonO (`O31945`) C4 zinc finger matching `nuclear_receptor_c4`
    //    must emit taxonomy-neutral `"C4 Zinc Finger (Zn2+)"` with `ProstheticMetalOrRedox` —
    //    NEVER `"Nuclear Hormone Receptor C4 Finger"` or `SmallMoleculeLigandOrInhibitor`.
    let nr_c4 = mk_motif(
        "nuclear_receptor_c4",
        "Nuclear Hormone Receptor C4 Finger",
        20,
        40,
    );
    let mut ctx_zn = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&dummy_seq),
        metal_coordinated_residues: &zn_pos,
        ..ContextualMotifContext::default()
    };
    let res_zn = partition_chain_motifs(&[nr_c4], &ctx_zn);
    assert_eq!(res_zn.cofactors.len(), 1);
    assert_eq!(res_zn.cofactors[0].label, "C4 Zinc Finger (Zn2+)");
    assert_eq!(
        res_zn.cofactors[0].cofactor_class,
        CofactorClass::ProstheticMetalOrRedox
    );
    assert!(!res_zn.cofactors[0].label.contains("Nuclear Hormone"));

    // 2. P1-4: `@rossmann_gxggxg` uncorroborated MUST remain suppressed (0% apo FPR).
    assert!(is_fad_oxidoreductase_pfam_domain_label(
        "PF13738 (Pyr_redox_3)"
    ));
    assert!(!is_fad_oxidoreductase_pfam_domain_label(
        "PF00069 (Pkinase)"
    ));
    let rossmann = mk_motif(
        "rossmann_gxggxg",
        "Rossmann NAD(P)/FAD Dinucleotide Loop",
        30,
        42,
    );
    ctx_zn.metal_coordinated_residues = &[];
    assert!(
        partition_chain_motifs(std::slice::from_ref(&rossmann), &ctx_zn)
            .cofactors
            .is_empty(),
        "uncorroborated @rossmann_gxggxg must not emit FAD"
    );

    // 3. P1-4: `@rossmann_gxggxg` overlapping `PF13738` (`Pyr_redox_3`) emits `"FAD"`.
    let pf13738_span = [ConstructSpan1::from_raw_1based(20, 110).expect("span")];
    ctx_zn.pdom_fad_oxidoreductase_spans = &pf13738_span;
    let res_fad = partition_chain_motifs(std::slice::from_ref(&rossmann), &ctx_zn);
    assert_eq!(res_fad.cofactors.len(), 1);
    assert_eq!(res_fad.cofactors[0].label, "FAD");
    assert_eq!(
        res_fad.cofactors[0].cofactor_class,
        CofactorClass::ProstheticMetalOrRedox
    );

    // 4. Unified experimental PDB refutation (`INV-W14A-PFAM-EXP-REFUTE-3`):
    //    high-res apo PDB OR replicated census refutation suppresses 1D FAD promotion.
    ctx_zn.exp_pdb_authority = ExpPdbCoverageAuthority::HighResApoAuthority;
    assert!(
        partition_chain_motifs(std::slice::from_ref(&rossmann), &ctx_zn)
            .cofactors
            .is_empty(),
        "full-coverage high-res apo PDB must refute 1D FAD promotion"
    );

    ctx_zn.exp_pdb_authority = ExpPdbCoverageAuthority::LowResOrUnannotated;
    ctx_zn.exp_pdb_cofactor_census = ExpPdbCofactorCensusSummary {
        high_res_non_inhibitor_pdb_count: 4,
        observed_holo_group_mask: 0,
    };
    assert!(
        partition_chain_motifs(std::slice::from_ref(&rossmann), &ctx_zn)
            .cofactors
            .is_empty(),
        "replicated experimental PDB census absence (0/4) must refute 1D FAD promotion"
    );
}

#[test]
fn lane_d_myristoylation_n_gly_suppressed_under_active_sec_spi_preserving_rossmann() {
    use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory};

    let make_hit = |id: &str, cat: MotifCategory, span: ConstructSpan1| MatchedCatalogMotifDto {
        handle: format!("@{id}"),
        id: id.to_owned(),
        secondary_id: None,
        name: id.to_owned(),
        pattern: String::new(),
        category: cat,
        category_label: cat.label().to_owned(),
        source: MotifCatalogSource::Curated,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![span],
    };

    let mut motifs_cyto = vec![
        make_hit(
            "myristoylation_n_gly",
            MotifCategory::Trafficking,
            ConstructSpan1::from_raw_1based(1, 7).expect("span"),
        ),
        make_hit(
            "rossmann_gxggxg",
            MotifCategory::CofactorMetal,
            ConstructSpan1::from_raw_1based(35, 40).expect("span"),
        ),
    ];
    filter_biophysically_impossible_sp_motifs(&mut motifs_cyto, false);
    assert!(
        motifs_cyto.iter().any(|m| m.id == "myristoylation_n_gly"),
        "cytosolic protein without active Sec/SPI must retain @myristoylation_n_gly"
    );
    assert!(motifs_cyto.iter().any(|m| m.id == "rossmann_gxggxg"));

    let mut motifs_sp = motifs_cyto.clone();
    filter_biophysically_impossible_sp_motifs(&mut motifs_sp, true);
    assert!(
        !motifs_sp.iter().any(|m| m.id == "myristoylation_n_gly"),
        "active cleaved Sec/SPI must suppress @myristoylation_n_gly"
    );
    assert!(
        motifs_sp.iter().any(|m| m.id == "rossmann_gxggxg"),
        "@rossmann_gxggxg must remain untouched when suppressing @myristoylation_n_gly"
    );
}
