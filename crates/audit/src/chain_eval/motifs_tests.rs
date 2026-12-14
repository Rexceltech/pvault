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
        oligomer_state: None,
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
fn pdom_cofactor_uses_actual_apo_template_identity_and_fails_closed_on_uncalibrated_ece() {
    use pvault_core::biophysics::{BayesianDecisionTier, EvidenceTermKind};
    use pvault_core::types::{StructureSource, lookup_pfam_obligate_cofactor};

    let pf00067 = lookup_pfam_obligate_cofactor("PF00067").expect("PF00067 heme");
    let seq = vec![Residue::A; 80];
    let mut dom40 = make_test_projected_domain_3d(0, 80, Some("1ABC_A"));
    dom40.modality = crate::structural_model::Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(2.0),
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    dom40.provenance_segments = vec![crate::dto::ProjectedDomainTemplateDto {
        query_span: ConstructSpan1::from_raw_1based(1, 80).expect("span"),
        template_accession: "1ABC_A".to_owned(),
        template_source: Some(StructureSource::WwPdb),
        identity_pct: 40,
        mapped_residues: 80,
    }];

    let ctx40 = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Cytosolic,
        exp_pdb_authority: ExpPdbCoverageAuthority::HighResApoAuthority,
        pdom_cofactors: &[pf00067],
        domains: &[dom40],
        ..ContextualMotifContext::default()
    };
    let out40 = partition_chain_motifs(&[], &ctx40);
    assert_eq!(out40.cofactors.len(), 1);
    let post40 = out40.cofactors[0]
        .bayesian_posterior
        .expect("bayesian posterior");
    // Uncalibrated CofactorFusion (ECE=1.0) must fail closed to AmbiguousAbstain.
    assert_eq!(post40.tier, BayesianDecisionTier::AmbiguousAbstain);
    // 40%-ID apo template must weight by 0.40^2 = 0.16 (`-1.80 * ln(2) * 0.16 ≈ -0.1996`),
    // NEVER fabricated 100%-ID (`-1.248`).
    let apo_term = post40
        .evidence_terms
        .as_slice()
        .iter()
        .find(|t| t.kind == EvidenceTermKind::ExperimentalApoNegativeEvidence)
        .expect("apo term present");
    let expected_apo_llr = -1.80_f64 * 2.0_f64.ln() * 0.16;
    assert!(
        (f64::from(apo_term.log_odds_delta) - expected_apo_llr).abs() <= 1e-3,
        "Expected 40%-ID apo LLR ≈ {expected_apo_llr:.4}, got {}",
        apo_term.log_odds_delta
    );

    // Without experimental domain provenance, apo_ev must NOT fabricate 100% identity.
    let ctx_no_dom = ContextualMotifContext {
        domains: &[],
        ..ctx40
    };
    let out_no_dom = partition_chain_motifs(&[], &ctx_no_dom);
    let post_no_dom = out_no_dom.cofactors[0]
        .bayesian_posterior
        .expect("bayesian posterior");
    assert!(
        !post_no_dom
            .evidence_terms
            .as_slice()
            .iter()
            .any(|t| t.kind == EvidenceTermKind::ExperimentalApoNegativeEvidence),
        "Missing domain provenance must not fabricate 100%-ID experimental apo negative evidence"
    );
}

#[test]
fn single_spine_empty_provenance_derives_apo_identity() {
    use pvault_core::biophysics::EvidenceTermKind;
    use pvault_core::types::{StructureSource, lookup_pfam_obligate_cofactor};

    let pf00067 = lookup_pfam_obligate_cofactor("PF00067").expect("PF00067 heme");
    // SingleSpine apo experimental PDB (`provenance_segments = []`) with 50% exact identity
    // (40 Ala + 40 Val aligned against an all-Ala template): derives 50% (`0.50^2 = 0.25`).
    let mut seq50 = vec![Residue::A; 40];
    seq50.extend(std::iter::repeat_n(Residue::V, 40));
    let mut dom_single_apo = make_test_projected_domain_3d(0, 80, Some("1APO_A"));
    dom_single_apo.modality = crate::structural_model::Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(1.8),
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    assert!(dom_single_apo.provenance_segments.is_empty());

    let ctx_single_apo = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq50),
        intent: ConstructCompartmentIntent::Cytosolic,
        exp_pdb_authority: ExpPdbCoverageAuthority::HighResApoAuthority,
        pdom_cofactors: &[pf00067],
        domains: &[dom_single_apo],
        ..ContextualMotifContext::default()
    };
    let out_apo = partition_chain_motifs(&[], &ctx_single_apo);
    let post_apo = out_apo.cofactors[0]
        .bayesian_posterior
        .expect("bayesian posterior");
    let apo_term = post_apo
        .evidence_terms
        .as_slice()
        .iter()
        .find(|t| t.kind == EvidenceTermKind::ExperimentalApoNegativeEvidence)
        .expect("SingleSpine experimental apo evidence must not be dropped");
    let expected_apo_50 = -1.80_f64 * 2.0_f64.ln() * 0.25;
    assert!(
        (f64::from(apo_term.log_odds_delta) - expected_apo_50).abs() <= 1e-3,
        "Expected SingleSpine 50%-ID apo LLR ≈ {expected_apo_50:.4}, got {}",
        apo_term.log_odds_delta
    );
}

#[test]
fn single_spine_empty_provenance_derives_holo_identity_and_gates_afdb() {
    use pvault_core::biophysics::EvidenceTermKind;
    use pvault_core::types::{CofactorCode, StructureSource, lookup_pfam_obligate_cofactor};

    let pf00067 = lookup_pfam_obligate_cofactor("PF00067").expect("PF00067 heme");
    // 1. SingleSpine holo experimental PDB (`provenance_segments = []`) with 80% exact identity
    //    (64 Ala + 16 Val against all-Ala template): derives 80% (`0.80^2 = 0.64`).
    let hem = CofactorCode(*b"HEM\0\0\0\0\0");
    let mut seq80 = vec![Residue::A; 64];
    seq80.extend(std::iter::repeat_n(Residue::V, 16));
    let mut dom_single_holo = make_test_projected_domain_3d(0, 80, Some("1HLO_A"));
    dom_single_holo.modality = crate::structural_model::Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(1.8),
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    dom_single_holo.verified_cofactor_spans.push(
        crate::chain_eval::holo_propagate::VerifiedHoloCofactor {
            code: hem,
            binding_span: ConstructSpan1::from_raw_1based(10, 40),
            pdb_holo_occupancy: None,
        },
    );
    assert!(dom_single_holo.provenance_segments.is_empty());

    let ctx_single_holo = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq80),
        intent: ConstructCompartmentIntent::Cytosolic,
        exp_pdb_authority: ExpPdbCoverageAuthority::HighResApoAuthority,
        verified_3d_cofactors: &[hem],
        pdom_cofactors: &[pf00067],
        domains: &[dom_single_holo],
        ..ContextualMotifContext::default()
    };
    let out_holo = partition_chain_motifs(&[], &ctx_single_holo);
    let post_holo = out_holo.cofactors[0]
        .bayesian_posterior
        .expect("bayesian posterior");
    let holo_term = post_holo
        .evidence_terms
        .as_slice()
        .iter()
        .find(|t| t.kind == EvidenceTermKind::PdbHoloHomologEvidence)
        .expect("SingleSpine experimental holo evidence must be populated");
    let expected_holo_80 = 2.60_f64 * 2.0_f64.ln() * 0.64;
    assert!(
        (f64::from(holo_term.log_odds_delta) - expected_holo_80).abs() <= 1e-3,
        "Expected SingleSpine 80%-ID holo LLR ≈ {expected_holo_80:.4}, got {}",
        holo_term.log_odds_delta
    );

    // 3. Non-experimental AlphaFold domain with `template_source: None` must NOT supply holo
    //    experimental identity (`max_seq_identity_pct` must remain 0.0 -> 0.0 LLR / omitted).
    let mut dom_afdb = make_test_projected_domain_3d(0, 80, Some("AF-P12345-F1"));
    dom_afdb.modality = crate::structural_model::Domain3dModality::classify_with_fold(
        Some(StructureSource::AfdbSwissProt),
        None,
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    dom_afdb.provenance_segments = vec![crate::dto::ProjectedDomainTemplateDto {
        query_span: ConstructSpan1::from_raw_1based(1, 80).expect("span"),
        template_accession: "AF-P12345-F1".to_owned(),
        template_source: None,
        identity_pct: 95,
        mapped_residues: 80,
    }];
    dom_afdb.verified_cofactor_spans.push(
        crate::chain_eval::holo_propagate::VerifiedHoloCofactor {
            code: hem,
            binding_span: ConstructSpan1::from_raw_1based(10, 40),
            pdb_holo_occupancy: None,
        },
    );
    let ctx_afdb = ContextualMotifContext {
        domains: &[dom_afdb],
        ..ctx_single_holo
    };
    let out_afdb = partition_chain_motifs(&[], &ctx_afdb);
    let post_afdb = out_afdb.cofactors[0]
        .bayesian_posterior
        .expect("bayesian posterior");
    assert!(
        !post_afdb
            .evidence_terms
            .as_slice()
            .iter()
            .any(|t| t.kind == EvidenceTermKind::PdbHoloHomologEvidence
                && t.log_odds_delta.abs() > 1e-6),
        "Non-experimental domain with template_source=None must yield 0.0 holo LLR: {:?}",
        post_afdb.evidence_terms.as_slice()
    );
}
