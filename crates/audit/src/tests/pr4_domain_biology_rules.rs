//! PR 4 Domain-Biology Rules Regression Suite (`RW-3`, `RW-6`, `RW-7`, `RW-11`, `RW-13`):
//! 1. Closed 1-byte `IgBiologyClass` ADT, non-overlapping IMGT V-domain triads, and `H1L1` `IgG`
//!    core-hinge `C-x(2)-C` stoichiometry guidance (`RW-3`).
//! 2. Per-span 3D globular-burial & homolog TM refutation with `Tm3dRefutationOutcome` state
//!    coherence and multi-pass membrane bundle protection (`RW-6`).
//! 3. Cytosolic `C-x(4)-C` flavoprotein oxidoreductase exemption (`DisulfideClass::CatalyticFlavoproteinCxxxxC`,
//!    Pai & Schulz 1983 / Argyrou & Blanchard 2004; `RW-7`).
//! 4. Crystallization buffer sugar (`FRU`/`TRE`) exclusion & pure-antibody `ReversibleCatalyticSubstrate`
//!    gating with `INV-COF-SSOT-1` pocket-mask parity (`RW-11`).
//! 5. Clean GenBank/UniProt numbered-block stripping at `Info` severity & line-aware prose guard (`RW-13`).

use super::fixtures::{build_synthetic_precomputed_3d, cpos, cspan, make_minimal_chain_dto};
use crate::chain_eval::holo_propagate::{
    is_crystallographic_buffer_sugar, validate_holo_chain_cofactors,
};
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass,
    CladeEvalOutcome, ComplexStoichiometryKind, CropDecision, DomainCompleteness, IgBiologyClass,
    InterchainDisulfideCoverage, LinkerEvalOutcome, RescueTrackOutcome, ResolvedSignalPeptide,
    SurfaceCysEval, SurfaceCysEvalContext, apply_pure_antibody_substrate_gate,
};
use crate::diagnostics::{
    AuditSuiteRequestFlags, AuditedSlice, OneDDiagnosticsContext, OrthologComplexContext,
    emit_slice_diagnostics,
};
use crate::dto::{
    AuditIssueSeverity, AuditPolicyContext, ChainSurfaceAuditDto, CofactorAnnotationDto,
    CofactorProvenance, ConstructAuditQuery, ConstructDomainSource, ConstructDomainSpanDto,
};
use crate::fasta_input::parse_audit_chains_tolerant;
use crate::linkers_orthologs::{IgClassifyInput, PdomFamilySummary, classify_ig_biology_class};
use crate::projection::AtomConstructProjection;
use crate::structural_model::ChainStructuralModel;
use crate::surface_and_rescue::{Tm3dRefutationOutcome, build_spine_crop_with_3d_tm_guard};
use crate::{
    AuditDiagnosticCode, DisulfideClass, DisulfideRedoxContext, VaultAuditExt,
    classify_disulfide_pair, classify_disulfide_pair_with_context,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ExpressionHost, MembraneNTermTopology, SignalPeptideOverride,
    TopologySpanKind, compute_soluble_core_crop,
};
use pvault_core::types::{
    CofactorClass, CofactorCode, FrameMask, FrameMaskRef, PolypeptideSlice, Residue,
    StructureSource, TopologyMode,
};
use pvault_query::VaultService;
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn open_sto_service(
    tmp: &tempfile::TempDir,
    name: &str,
    sto: &str,
) -> VaultService<LocalMmapStorage> {
    let pv_path = tmp.path().join(name);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&pv_path).expect("finish pvault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap pvault"))
            .expect("open pvault"),
    );
    VaultService::new(reader)
}

const TRASTUZUMAB_VH: &str = "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS";
const TRASTUZUMAB_VL: &str = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK";
const CAMELID_VHH: &str = "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRGSYYSDYWGQGTQVTVSS";
// Dromedary VHH (1MEL-like) carrying an extra non-canonical CDR1 cysteine (`Cys33`) within 11..=18 aa of `Trp41`.
const DROMEDARY_EXTRA_CDR1_CYS_VHH: &str = "QVQLQESGGGSVQAGGSLRLSCAASGYTYSCYCMGWFRQAPGKEREGVAAIYTDGSTYYADSVKGRFTISQDNAKNTVYLQMNSLKPEDTAMYYCAAGYGCYDYWGQGTQVTVSS";

fn mk_domain(label: &str, start: u16, end: u16) -> ConstructDomainSpanDto {
    ConstructDomainSpanDto {
        span: cspan(start, end),
        label: label.to_owned(),
        source: ConstructDomainSource::PfamPdom,
    }
}

fn build_pem_like_full_igg4_heavy() -> Vec<Residue> {
    // 120 aa VH + 100 aa CH1 + IgG4-S228P hinge (`ESKYGPPCPPCPAPEFLG`) + 210 aa Fc (~448 aa).
    let mut seq = String::from(TRASTUZUMAB_VH);
    seq.push_str("ASTKGPSVFPLAPCSRSTSESTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTKTYTCNVDHKPSNTKVDKRV");
    seq.push_str("ESKYGPPCPPCPAPEFLG");
    seq.push_str(&"GPSVFLFPPKPKDTLMISRTPEVTCVVVDVSQEDPEVQFNWYVDGVEVHNAKTKPREEQFNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKGLPSSIEKTISKAK".repeat(2));
    parse_res(&seq)
}

fn run_surface_diag_fixture(
    chain: &crate::ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    surface_cys_eval: &SurfaceCysEval,
) -> Vec<crate::ConstructDiagnosticItemDto> {
    let clade = CladeEvalOutcome::NoCluster;
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let linker = LinkerEvalOutcome::Unannotated;
    let crop_dec = CropDecision::NotNeeded;
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: AuditPolicyContext::new(intent, ExpressionHost::Auto, false, false),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology,
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &clade,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        surface_cys_eval,
        domain_completeness: DomainCompleteness::default(),
        linker_eval: &linker,
        crop_decision: &crop_dec,
        one_d_ctx: OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        suite_flags: AuditSuiteRequestFlags::default(),
    })
}

#[test]
fn pr4_req1_ig_biology_class_adt_precedence_vhh_extra_cys_and_negative_controls() {
    assert_eq!(core::mem::size_of::<IgBiologyClass>(), 1);
    assert_eq!(core::mem::size_of::<Option<IgBiologyClass>>(), 1);
    assert_eq!(core::mem::size_of::<ChainCopyStoichiometry>(), 1);
    assert_eq!(core::mem::size_of::<Option<ChainCopyStoichiometry>>(), 1);
    assert_eq!(core::mem::size_of::<PdomFamilySummary>(), 3);

    // 1. Camelid VHH (FR2 hallmark tetrad, anonymous header) -> Vhh
    let vhh_res = parse_res(CAMELID_VHH);
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::from_ig_counts(true, false, 1, 0),
            domains: &[],
            matched_motifs: &[],
            residues: &vhh_res,
            annotation_cues: &[],
        }),
        IgBiologyClass::Vhh
    );

    // 2. Dromedary VHH with extra CDR1 cysteine (`Cys33`) within 11..=18 aa of Trp41 -> still Vhh (non-overlapping triad count == 1)
    let extra_cys_vhh = parse_res(DROMEDARY_EXTRA_CDR1_CYS_VHH);
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &extra_cys_vhh,
            annotation_cues: &[],
        }),
        IgBiologyClass::Vhh,
        "Extra CDR1 Cys in dromedary VHH must not double-count IMGT V-domain triad"
    );

    // 3. Trastuzumab scFv (VH-linker-VL) -> ScFv
    let scfv_res = parse_res(&format!("{TRASTUZUMAB_VH}GGGGSGGGGSGGGGS{TRASTUZUMAB_VL}"));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &scfv_res,
            annotation_cues: &[],
        }),
        IgBiologyClass::ScFv
    );

    // 4. FabHeavy (VH + CH1, ~220 aa) & FabLight (VL + CL, ~215 aa)
    let fab_heavy_res = parse_res(&format!(
        "{TRASTUZUMAB_VH}ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKV"
    ));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::from_ig_counts(true, false, 1, 1),
            domains: &[],
            matched_motifs: &[],
            residues: &fab_heavy_res,
            annotation_cues: &[],
        }),
        IgBiologyClass::FabHeavy
    );
    let fab_light_res = parse_res(&format!(
        "{TRASTUZUMAB_VL}RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC"
    ));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::from_ig_counts(true, false, 1, 1),
            domains: &[],
            matched_motifs: &[],
            residues: &fab_light_res,
            annotation_cues: &[],
        }),
        IgBiologyClass::FabLight
    );

    // 5. FullIgHeavy (IgG4 heavy chain with CPPC core hinge, ~448 aa)
    let full_igg4 = build_pem_like_full_igg4_heavy();
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &full_igg4,
            annotation_cues: &[],
        }),
        IgBiologyClass::FullIgHeavy
    );
}

#[test]
fn pr4_req1_ig_biology_class_negative_controls_and_cropped_slice() {
    // 6. Tandem VHH (~250 aa, 2 VHH triads) -> OtherIgDomain (NOT FabHeavy or ScFv)
    let tandem_vhh = parse_res(&format!("{CAMELID_VHH}GGGGSGGGGS{CAMELID_VHH}"));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &tandem_vhh,
            annotation_cues: &[],
        }),
        IgBiologyClass::OtherIgDomain
    );

    // 7. Chimeric VHH-small-enzyme (~250 aa, VHH FR2 hallmark) -> OtherIgDomain (NOT FabHeavy)
    let vhh_enzyme = parse_res(&format!(
        "{CAMELID_VHH}{}",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3)
    ));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &vhh_enzyme,
            annotation_cues: &[],
        }),
        IgBiologyClass::OtherIgDomain
    );

    // 8. Multi-Ig RTK (3x PF00047 + PF07714 Pkinase_Tyr, 650 aa) -> OtherIgDomain (NOT FullIgHeavy)
    let rtk_seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(16));
    let mut rtk_summary = PdomFamilySummary::default();
    rtk_summary.record_family_name("PF00047");
    rtk_summary.record_family_name("PF00047");
    rtk_summary.record_family_name("PF00047");
    rtk_summary.record_family_name("PF07714");
    assert!(rtk_summary.has_ig_domain());
    assert!(rtk_summary.has_non_ig_domain());
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: rtk_summary,
            domains: &[
                mk_domain("PF00047", 40, 120),
                mk_domain("PF00047", 140, 220),
                mk_domain("PF00047", 240, 320),
                mk_domain("PF07714", 380, 620),
            ],
            matched_motifs: &[],
            residues: &rtk_seq,
            annotation_cues: &[Some("Fibroblast growth factor receptor 1")],
        }),
        IgBiologyClass::OtherIgDomain
    );

    // 9. Negative controls (FabI, Protein G, Fc receptor, Q9VHH3, A0A0SCFV1) -> None
    let generic_seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &generic_seq,
            annotation_cues: &[
                Some("Enoyl-[acyl-carrier-protein] reductase [NADH] FabI"),
                Some("Immunoglobulin G-binding protein G"),
                Some("High affinity immunoglobulin gamma Fc receptor I"),
                Some("Q9VHH3"),
                Some("A0A0SCFV1"),
            ],
        }),
        IgBiologyClass::None
    );

    // 10. `for_cropped_slice` preserves FullIgHeavy when SP-trimmed (>= 350 aa) and downgrades when < 350 aa
    let full_bio = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: IgBiologyClass::FullIgHeavy,
    };
    assert_eq!(
        full_bio.for_cropped_slice(0, cspan(20, 448)).ig_class,
        IgBiologyClass::FullIgHeavy
    );
    assert_eq!(
        full_bio.for_cropped_slice(0, cspan(1, 120)).ig_class,
        IgBiologyClass::OtherIgDomain
    );
}

#[test]
fn pr4_req1_pdom_tandem_vhh_and_short_peptide_bounds() {
    // `.pdom`-annotated tandem VHH (`v_set_count == 2`) must NOT misclassify as `ScFv` (`INV-2`).
    let tandem_vhh = parse_res(&format!("{CAMELID_VHH}GGGGSGGGGS{CAMELID_VHH}"));
    for cues in [&[][..], &[Some("Bivalent anti-GFP VHH")][..]] {
        assert_eq!(
            classify_ig_biology_class(&IgClassifyInput {
                pdom_summary: PdomFamilySummary::from_ig_counts(true, false, 2, 0),
                domains: &[mk_domain("PF07686", 1, 120), mk_domain("PF07686", 131, 250)],
                matched_motifs: &[],
                residues: &tandem_vhh,
                annotation_cues: cues,
            }),
            IgBiologyClass::OtherIgDomain
        );
    }

    // Degenerate `< 70 aa` / empty sequences always return `IgBiologyClass::None` even with Ig cues.
    let short_pep = parse_res("QVQLVESGGGLVQAG");
    for seq in [&[][..], &short_pep[..]] {
        assert_eq!(
            classify_ig_biology_class(&IgClassifyInput {
                pdom_summary: PdomFamilySummary::from_ig_counts(true, false, 1, 0),
                domains: &[mk_domain("PF07686", 1, 15)],
                matched_motifs: &[],
                residues: seq,
                annotation_cues: &[Some("anti-GFP nanobody scFv")],
            }),
            IgBiologyClass::None
        );
    }
}

fn make_full_igg4_surface(exposed: Vec<ExposedFreeCysDto>) -> ChainSurfaceAuditDto {
    ChainSurfaceAuditDto {
        max_sap_8a: 0.2,
        folded_surface_residues_count: 350,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(22),
            res_j_1based: cpos(96),
            cb_distance_a: 3.8,
            ca_distance_a: 5.5,
        }],
        disulfide_pairs_total_count: 1,
        interchain_disulfide_cysteines_count: 0,
        exposed_free_cysteines_total_count: u16::try_from(exposed.len()).expect("len"),
        exposed_free_cysteines: exposed,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        protected_interface_residues_count: 0,
        template_accession: Some("5DK3_B".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(95),
        projected_domains: Vec::new(),
    }
}

fn eval_full_igg4_surface(
    full_igg4: &[Residue],
    exposed: Vec<ExposedFreeCysDto>,
    copy_stoichiometry: ChainCopyStoichiometry,
) -> Vec<crate::ConstructDiagnosticItemDto> {
    let mut chain = make_minimal_chain_dto(full_igg4);
    let surf = make_full_igg4_surface(exposed);
    chain.surface_audit = Some(surf.clone());
    let biology = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: IgBiologyClass::FullIgHeavy,
    };
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::CoComplexEvaluated,
            ig_class: IgBiologyClass::FullIgHeavy,
            copy_stoichiometry,
            expressed_residues: full_igg4,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: crate::chain_eval::UnmodeledSecretedCysGuard::None,
        },
    );
    run_surface_diag_fixture(&chain, ConstructCompartmentIntent::Secreted, biology, &eval)
}

#[test]
fn pr4_req1_full_ig_heavy_h1l1_hinge_stoichiometry_vs_genuine_free_cys_and_h2l2() {
    let full_igg4 = build_pem_like_full_igg4_heavy();
    let hinge_c1_idx = full_igg4
        .windows(4)
        .position(|w| w == [Residue::C, Residue::P, Residue::P, Residue::C])
        .expect("CPPC hinge present");
    let hinge_c1 = cpos(u16::try_from(hinge_c1_idx + 1).expect("pos1"));
    let hinge_c2 = cpos(u16::try_from(hinge_c1_idx + 4).expect("pos2"));
    let free = |pos| ExposedFreeCysDto {
        residue_1based: pos,
        hse_up: 4,
        coord_8a: 5,
    };

    // Case A: H1L1 (SingleCopy) with ONLY native hinge CPPC cysteines exposed -> H2L2 advice, NOT Ser/Ala mutation!
    let diags_h1l1 = eval_full_igg4_surface(
        &full_igg4,
        vec![free(hinge_c1), free(hinge_c2)],
        ChainCopyStoichiometry::SingleCopy,
    );
    let cys_warn = diags_h1l1
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("EXPOSED_FREE_CYSTEINE_3D emitted");
    let rem = cys_warn.remediation.as_deref().unwrap_or("");
    assert!(
        rem.contains("H2L2") && rem.contains("rather than mutating native hinge cysteines"),
        "H1L1 hinge Cys must recommend H2L2 stoichiometry instead of Ser/Ala mutation: {rem}"
    );

    // Case B: H1L1 with BOTH hinge CPPC Cys AND a genuine non-hinge free Cys -> preserves Ser/Ala for non-hinge Cys!
    let diags_mixed = eval_full_igg4_surface(
        &full_igg4,
        vec![free(cpos(50)), free(hinge_c1), free(hinge_c2)],
        ChainCopyStoichiometry::SingleCopy,
    );
    let mixed_warn = diags_mixed
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("EXPOSED_FREE_CYSTEINE_3D emitted");
    let mixed_rem = mixed_warn.remediation.as_deref().unwrap_or("");
    assert!(
        mixed_rem.contains("H2L2") && mixed_rem.contains("Cys50") && mixed_rem.contains("Ser/Ala"),
        "Mixed hinge + non-hinge free Cys must advise H2L2 for hinge AND Ser/Ala for Cys50: {mixed_rem}"
    );

    // Case C: H2L2 (MultiCopy) with paired hinge disulfides (0 exposed free Cys) -> passes cleanly
    let diags_h2l2 =
        eval_full_igg4_surface(&full_igg4, Vec::new(), ChainCopyStoichiometry::MultiCopy);
    assert!(
        !diags_h2l2
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d),
        "Resolved H2L2 tetramer must not emit EXPOSED_FREE_CYSTEINE_3D"
    );
}

fn make_atom(x: f32, y: f32, z: f32) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [x - 1.0, y, z],
        ca: [x, y, z],
        c: [x + 1.0, y, z],
        o: [x + 1.0, y + 1.2, z],
        cb: [x, y - 1.5, z],
    }
}

fn build_two_tm_soluble_buried_str() -> String {
    // 280 aa cytosolic-like sequence containing two borderline internal hydrophobic helices
    // (peak_score in (0.0, 2.50)) well inside (aa 61..=80 and aa 181..=200).
    let polar_chunk = "DEKRQSTNGHDEKRQSTNGHDEKRQSTNGH"; // 30 aa
    let borderline_tm = "AALAVALAVALAVALAVALA"; // 20 aa, Hessa ΔG_app ~ -0.6 to -1.5 (peak_score < 2.50)
    format!(
        "{polar_chunk}{polar_chunk}{borderline_tm}{polar_chunk}{polar_chunk}{polar_chunk}{borderline_tm}{polar_chunk}{polar_chunk}DEKRQSTNGH"
    )
}

fn build_two_tm_soluble_buried_seq() -> Vec<Residue> {
    parse_res(&build_two_tm_soluble_buried_str())
}

fn place_buried_tm_core(
    atoms: &mut [BackboneResidueAtoms],
    s0: usize,
    e0: usize,
    base_x: f32,
    shell_start: usize,
) {
    for (k, slot) in atoms[s0..e0].iter_mut().enumerate() {
        *slot = make_atom(base_x + (k as f32) * 0.4, 0.0, 0.0);
    }
    for (k, slot) in atoms[shell_start..shell_start + 24].iter_mut().enumerate() {
        *slot = make_atom(
            base_x + 3.0 + ((k % 4) as f32),
            3.0 + (((k / 4) % 3) as f32),
            2.0,
        );
    }
}

#[test]
fn pr4_req2_per_span_3d_burial_refutes_two_tm_soluble_core_and_protects_bundle_and_sp() {
    assert_eq!(core::mem::size_of::<Tm3dRefutationOutcome>(), 1);
    assert_eq!(core::mem::size_of::<Option<Tm3dRefutationOutcome>>(), 1);

    let seq = build_two_tm_soluble_buried_seq();
    let raw_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let raw_tms: Vec<_> = raw_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .copied()
        .collect();
    assert_eq!(
        raw_tms.len(),
        2,
        "Expected 2 borderline TM spans: {raw_tms:?}"
    );
    assert!(raw_tms.iter().all(|s| s.peak_score < 2.50));

    let proj = AtomConstructProjection::identity(seq.len());
    let (s0, e0) = (
        usize::from(raw_tms[0].span.start_1based() - 1),
        usize::from(raw_tms[0].span.end_1based()),
    );
    let (s1, e1) = (
        usize::from(raw_tms[1].span.start_1based() - 1),
        usize::from(raw_tms[1].span.end_1based()),
    );

    // 1. Both spans densely buried in soluble core -> Tm3dRefutationOutcome::All
    let mut buried_atoms = vec![make_atom(200.0, 200.0, 200.0); seq.len()];
    place_buried_tm_core(&mut buried_atoms, s0, e0, 0.0, 0);
    place_buried_tm_core(&mut buried_atoms, s1, e1, 80.0, 90);
    let (refuted_crop, outcome_all) = build_spine_crop_with_3d_tm_guard(
        PolypeptideSlice::full_length(&seq),
        &[],
        (&buried_atoms, &[]),
        &proj,
        SignalPeptideOverride::curated_flag(false),
    );
    assert_eq!(outcome_all, Tm3dRefutationOutcome::All);
    assert_eq!(
        refuted_crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count(),
        0
    );

    // 2. Partial refutation: bury ONLY span 0, leave span 1 exposed -> Tm3dRefutationOutcome::Partial, 1 TM retained!
    let mut partial_atoms = vec![make_atom(300.0, 300.0, 300.0); seq.len()];
    place_buried_tm_core(&mut partial_atoms, s0, e0, 0.0, 0);
    for (k, slot) in partial_atoms[s1..e1].iter_mut().enumerate() {
        *slot = make_atom(120.0, 0.0, (k as f32) * 1.5);
    }
    let (partial_crop, outcome_partial) = build_spine_crop_with_3d_tm_guard(
        PolypeptideSlice::full_length(&seq),
        &[],
        (&partial_atoms, &[]),
        &proj,
        SignalPeptideOverride::curated_flag(false),
    );
    assert_eq!(outcome_partial, Tm3dRefutationOutcome::Partial);
    assert_eq!(
        partial_crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count(),
        1
    );

    // 3. Negative control: true 2-TM bilayer-aligned 3D bundle -> NOT refuted!
    let mut bundle_atoms = vec![make_atom(300.0, 300.0, 300.0); seq.len()];
    for (k, slot) in bundle_atoms[s0..e0].iter_mut().enumerate() {
        *slot = make_atom(0.0, 0.0, (k as f32) * 1.5);
    }
    for (k, slot) in bundle_atoms[s1..e1].iter_mut().enumerate() {
        *slot = make_atom(8.0, 0.0, (k as f32) * 1.5);
    }
    let (bundle_crop, outcome_bundle) = build_spine_crop_with_3d_tm_guard(
        PolypeptideSlice::full_length(&seq),
        &[],
        (&bundle_atoms, &[]),
        &proj,
        SignalPeptideOverride::curated_flag(false),
    );
    assert_eq!(outcome_bundle, Tm3dRefutationOutcome::None);
    assert_eq!(
        bundle_crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count(),
        2
    );

    // 4. Negative control: active SignalPeptide present -> 3D burial guard abstains (protects Type-I receptors)
    let (_sp_crop, outcome_sp) = build_spine_crop_with_3d_tm_guard(
        PolypeptideSlice::full_length(&seq),
        &[],
        (&buried_atoms, &[]),
        &proj,
        SignalPeptideOverride::curated_with_end(true, 20),
    );
    assert_eq!(outcome_sp, Tm3dRefutationOutcome::None);
}

#[test]
fn pr4_req2_per_span_homolog_refutation_clears_two_tm_soluble_and_preserves_gpcr() {
    let query_str = build_two_tm_soluble_buried_str();
    // Create 4 full-length 0-TM soluble orthologs (~85% identity) by replacing central Leu/Val in
    // both borderline spans with hydrophilic Asp/Glu/Lys so each ortholog has 0 TM helices.
    let mut orth_base = query_str.clone().into_bytes();
    for pos in [65usize, 68, 71, 74, 185, 188, 191, 194] {
        orth_base[pos] = b'D';
    }
    let orth_str = String::from_utf8(orth_base).expect("ascii");
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID HTT_SOLUBLE_CLUSTER\n");
    let _ = writeln!(sto, "P42858_HUMAN {query_str}");
    for idx in 1..=4 {
        let mut mutated = orth_str.clone().into_bytes();
        mutated[5 + idx] = b'E';
        let s = String::from_utf8(mutated).expect("ascii");
        let _ = writeln!(sto, "ORTH{idx}_FISH {s}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = open_sto_service(&tmp, "htt_refute.pvault", &sto);
    let mut q = ConstructAuditQuery::new(&query_str);
    q.intent = ConstructCompartmentIntent::Cytosolic;
    let rep = svc.audit_construct(&q).expect("audit");
    assert_eq!(
        rep.chains[0].tm_helices, 0,
        "2-TM soluble cytosolic protein backed by 0-TM covering orthologs must refute to 0 TM: {:?}",
        rep.issues
    );
    assert!(
        !rep.issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::TmInCytosolic),
        "Refuted 2-TM soluble protein must not emit TM_IN_CYTOSOLIC: {:?}",
        rep.issues
    );

    // Negative control: 7-TM GPCR cluster where all homologs are true multi-pass TM proteins -> NOT refuted!
    let mut gpcr_seq = String::from("MGQPGNITSAFLLAPNR");
    for idx in 0..7 {
        gpcr_seq.push_str("LLIVLAIVFGNVLVITAIAVLL");
        gpcr_seq.push_str(if idx % 2 == 0 {
            "KKRRFKTVKRRKAAEEGG"
        } else {
            "DDESEGQDTAAEEGGQSD"
        });
    }
    let mut gpcr_sto = String::from("# STOCKHOLM 1.0\n#=GF ID GPCR_7TM_CLUSTER\n");
    for idx in 0..5 {
        let mut s = gpcr_seq.clone().into_bytes();
        s[2] = b"QNEKD"[idx];
        let _ = writeln!(
            gpcr_sto,
            "GPCR{idx}_HUM {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    gpcr_sto.push_str("//\n");
    let gpcr_svc = open_sto_service(&tmp, "gpcr_7tm.pvault", &gpcr_sto);
    let mut gq = ConstructAuditQuery::new(&gpcr_seq);
    gq.intent = ConstructCompartmentIntent::Cytosolic;
    let grep = gpcr_svc.audit_construct(&gq).expect("audit gpcr");
    assert!(
        grep.chains[0].tm_helices >= 5,
        "True 7-TM GPCR must retain multi-pass TM helices: {}",
        grep.chains[0].tm_helices
    );
    assert!(
        grep.issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::TmInCytosolic),
        "True 7-TM GPCR under Cytosolic intent must still emit TM_IN_CYTOSOLIC"
    );
}

#[test]
fn pr4_req3_disulfide_class_adt_and_symmetry() {
    assert_eq!(core::mem::size_of::<DisulfideClass>(), 1);
    assert_eq!(core::mem::size_of::<Option<DisulfideClass>>(), 1);
    assert_eq!(core::mem::size_of::<DisulfideRedoxContext>(), 1);
    assert_eq!(core::mem::size_of::<Option<DisulfideRedoxContext>>(), 1);

    // Symmetry & overflow safety across u16 bounds
    assert_eq!(
        classify_disulfide_pair(59, 64),
        DisulfideClass::Structural,
        "Default Standard context must classify |i-j|==5 as Structural"
    );
    assert_eq!(
        classify_disulfide_pair_with_context(
            59,
            64,
            DisulfideRedoxContext::FlavoproteinOxidoreductase
        ),
        DisulfideClass::CatalyticFlavoproteinCxxxxC
    );
    assert_eq!(
        classify_disulfide_pair_with_context(
            64,
            59,
            DisulfideRedoxContext::FlavoproteinOxidoreductase
        ),
        DisulfideClass::CatalyticFlavoproteinCxxxxC
    );
    assert_eq!(
        classify_disulfide_pair_with_context(
            u16::MAX - 5,
            u16::MAX,
            DisulfideRedoxContext::FlavoproteinOxidoreductase
        ),
        DisulfideClass::CatalyticFlavoproteinCxxxxC
    );
    assert_eq!(
        classify_disulfide_pair_with_context(
            32,
            35,
            DisulfideRedoxContext::FlavoproteinOxidoreductase
        ),
        DisulfideClass::CatalyticVicinalCxxC
    );
}

fn make_gr_fixture() -> (
    Vec<Residue>,
    ChainSurfaceAuditDto,
    CofactorAnnotationDto,
    CofactorAnnotationDto,
) {
    let gr_seq = parse_res(&format!(
        "{}LGGTCVNVGCVPKK{}",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKA",
        "DEKRQSTNGH".repeat(6)
    ));
    assert_eq!(gr_seq[58], Residue::C);
    assert_eq!(gr_seq[63], Residue::C);
    let gr_surf = ChainSurfaceAuditDto {
        max_sap_8a: 0.2,
        folded_surface_residues_count: 100,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(59),
            res_j_1based: cpos(64),
            cb_distance_a: 3.7,
            ca_distance_a: 5.4,
        }],
        disulfide_pairs_total_count: 1,
        interchain_disulfide_cysteines_count: 0,
        exposed_free_cysteines: Vec::new(),
        exposed_free_cysteines_total_count: 0,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        protected_interface_residues_count: 0,
        template_accession: Some("3DK9_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(98),
        projected_domains: Vec::new(),
    };
    let fad_cof = CofactorAnnotationDto {
        label: "FAD".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: Some(cspan(30, 90)),
        chain_ids: vec![1],
        bayesian_posterior: None,
    };
    let nad_cof = CofactorAnnotationDto {
        label: "NAP".to_owned(),
        cofactor_class: CofactorClass::ReversibleCatalyticSubstrate,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: Some(cspan(30, 90)),
        chain_ids: vec![1],
        bayesian_posterior: None,
    };
    (gr_seq, gr_surf, fad_cof, nad_cof)
}

fn eval_cytosolic_disulfide(
    seq: &[Residue],
    surf: &ChainSurfaceAuditDto,
    cofactors: &[CofactorAnnotationDto],
) -> Vec<crate::ConstructDiagnosticItemDto> {
    let mut chain = make_minimal_chain_dto(seq);
    chain.surface_audit = Some(surf.clone());
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Cytosolic,
            cofactors,
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: crate::chain_eval::UnmodeledSecretedCysGuard::None,
        },
    );
    run_surface_diag_fixture(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        &eval,
    )
}

#[test]
fn pr4_req3_flavoprotein_cxxxxc_disulfide_exemption_and_non_flavoprotein_negative_control() {
    let (gr_seq, gr_surf, fad_cof, nad_cof) = make_gr_fixture();

    // 1. Cytosolic GR with FAD -> exempted, zero DISULFIDE_IN_CYTOSOLIC, pass cites C-x(4)-C
    let diags_fad = eval_cytosolic_disulfide(&gr_seq, &gr_surf, std::slice::from_ref(&fad_cof));
    assert!(
        !diags_fad
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic),
        "Cytosolic GR (C-x(4)-C + FAD) must NOT emit DISULFIDE_IN_CYTOSOLIC: {diags_fad:?}"
    );
    assert!(
        diags_fad.iter().any(|d| {
            d.code == AuditDiagnosticCode::Surface3dAndCysPass
                && d.message.contains("C-x(4)-C")
                && d.message.contains("Cys59-Cys64")
        }),
        "Pass diagnostic must document flavoprotein C-x(4)-C exemption: {diags_fad:?}"
    );

    // 2. Cytosolic GR with NAP + canonical CVNVGC active site -> also exempted
    let diags_nad_cvnvgc =
        eval_cytosolic_disulfide(&gr_seq, &gr_surf, std::slice::from_ref(&nad_cof));
    assert!(
        !diags_nad_cvnvgc
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic),
        "Cytosolic GR (NAP + CVNVGC) must NOT emit DISULFIDE_IN_CYTOSOLIC"
    );

    // 3. Mixed flavoprotein: catalytic Cys59-Cys64 + structural Cys10-Cys110 -> warns strictly for Cys10-Cys110
    let mut mixed_surf = gr_surf.clone();
    mixed_surf.disulfide_pairs.push(DisulfideCysPairDto {
        res_i_1based: cpos(10),
        res_j_1based: cpos(110),
        cb_distance_a: 3.9,
        ca_distance_a: 5.7,
    });
    mixed_surf.disulfide_pairs_total_count = 2;
    let diags_mixed =
        eval_cytosolic_disulfide(&gr_seq, &mixed_surf, std::slice::from_ref(&fad_cof));
    let mixed_ss = diags_mixed
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic)
        .expect("Mixed flavoprotein must still warn on structural Cys10-Cys110");
    assert!(
        mixed_ss.message.contains("Cys10-Cys110") && !mixed_ss.message.contains("Cys59-Cys64"),
        "Structural warning must exclude catalytic Cys59-Cys64: {}",
        mixed_ss.message
    );

    // 4. Negative controls: non-flavoprotein |i-j|==5 without FAD (and with NAD on non-CVNVGC sequence) -> STILL fires!
    let plain_seq = parse_res(&format!(
        "{}AAAACAAAACAAAA{}",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKA",
        "DEKRQSTNGH".repeat(6)
    ));
    for cofs in [&[][..], std::slice::from_ref(&nad_cof)] {
        let diags_plain = eval_cytosolic_disulfide(&plain_seq, &gr_surf, cofs);
        assert!(
            diags_plain
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic),
            "Non-flavoprotein |i-j|==5 disulfide must STILL emit DISULFIDE_IN_CYTOSOLIC"
        );
    }
}

#[test]
fn pr4_req4_exclude_buffer_sugars_and_pure_antibody_substrate_gate_ssot() {
    assert!(is_crystallographic_buffer_sugar(
        CofactorCode::from_ascii_const(b"FRU")
    ));
    assert!(is_crystallographic_buffer_sugar(
        CofactorCode::from_ascii_const(b"TRE")
    ));
    for keep in ["ATP", "GTP", "GDP", "NAD", "FAD", "HEM", "ZN", "G6P", "UDP"] {
        let code = CofactorCode::from_ascii_trimmed(keep).expect("code");
        assert!(
            !is_crystallographic_buffer_sugar(code),
            "Genuine biological cofactor/substrate {keep} must not be excluded as buffer sugar"
        );
    }

    // 1. Pembrolizumab Fc-like 3D template carrying crystallographic FRU + TRE -> 0 verified cofactors, empty pocket mask
    let fc_seq = parse_res(&"GPSVFLFPPKPKDTLMISRTPEVTCVVVDVSQEDPEVQFNWYVDGVEVHNAKTKPREEQFNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKGLPSSIEKTISKAK".repeat(2));
    let fc_atoms: Vec<BackboneResidueAtoms> = (0..fc_seq.len())
        .map(|i| make_atom((i as f32) * 1.5, 0.0, 0.0))
        .collect();
    let mut fc_p3d = build_synthetic_precomputed_3d(&fc_seq, fc_atoms.clone(), None);
    fc_p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"FRU"),
        CofactorCode::from_ascii_const(b"TRE"),
    ];
    fc_p3d.resolved_3d.cofactor_contact_positions = vec![20, 21, 22, 23, 24];
    let holo_fc = validate_holo_chain_cofactors(&fc_p3d, &fc_seq, false);
    assert!(
        holo_fc.verified_cofactors.is_empty(),
        "FRU/TRE must be excluded from verified cofactors on Pembrolizumab Fc: {:?}",
        holo_fc.verified_cofactors
    );
    assert!(
        holo_fc.cofactor_pocket_mask.iter().all(|&b| !b),
        "Excluded buffer sugars must not populate cofactor_pocket_mask"
    );

    // 2. Positive control: genuine enzyme template with ATP + FAD + NAD -> preserved!
    let mut enz_p3d = build_synthetic_precomputed_3d(&fc_seq, fc_atoms, None);
    enz_p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"ATP"),
        CofactorCode::from_ascii_const(b"FAD"),
        CofactorCode::from_ascii_const(b"NAD"),
    ];
    enz_p3d.resolved_3d.cofactor_contact_positions = vec![20, 21, 22, 23, 24];
    let holo_enz = validate_holo_chain_cofactors(&enz_p3d, &fc_seq, false);
    assert_eq!(holo_enz.verified_cofactors.len(), 3);
}

#[test]
fn pr4_req4_pure_antibody_substrate_gate_ssot_and_chimera_controls() {
    let atp_ann = CofactorAnnotationDto {
        label: "ATP".to_owned(),
        cofactor_class: CofactorClass::ReversibleCatalyticSubstrate,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: Some(cspan(10, 40)),
        chain_ids: vec![1],
        bayesian_posterior: None,
    };
    let drug_ann = CofactorAnnotationDto {
        label: "VDO".to_owned(),
        cofactor_class: CofactorClass::SmallMoleculeLigandOrInhibitor,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: Some(cspan(50, 80)),
        chain_ids: vec![1],
        bayesian_posterior: None,
    };
    let ab_bio = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: IgBiologyClass::FullIgHeavy,
    };
    let pure_ig_summary = PdomFamilySummary::from_ig_counts(true, false, 1, 3);

    // Case 3a: Pure antibody with ONLY substrate -> stripped AND pocket mask cleared (INV-COF-SSOT-1)
    let mut cofs_ab = vec![atp_ann.clone()];
    let mut model_ab = ChainStructuralModel {
        verified_3d_cofactors: vec![CofactorCode::from_ascii_const(b"ATP")],
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 20]),
        ..ChainStructuralModel::default()
    };
    let cleared =
        apply_pure_antibody_substrate_gate(ab_bio, 0, pure_ig_summary, &mut cofs_ab, &mut model_ab);
    assert!(cleared);
    assert!(cofs_ab.is_empty());
    assert!(model_ab.verified_3d_cofactors.is_empty());
    assert!(
        model_ab
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .all(|&b| !b)
    );

    // Case 3b: Pure antibody with substrate + small-molecule hapten/drug -> substrate stripped, drug + pocket mask retained!
    let mut cofs_ab_drug = vec![atp_ann.clone(), drug_ann];
    let mut model_ab_drug = ChainStructuralModel {
        verified_3d_cofactors: vec![
            CofactorCode::from_ascii_const(b"ATP"),
            CofactorCode::from_ascii_const(b"VDO"),
        ],
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 20]),
        ..ChainStructuralModel::default()
    };
    let cleared_drug = apply_pure_antibody_substrate_gate(
        ab_bio,
        0,
        pure_ig_summary,
        &mut cofs_ab_drug,
        &mut model_ab_drug,
    );
    assert!(!cleared_drug);
    assert_eq!(cofs_ab_drug.len(), 1);
    assert_eq!(cofs_ab_drug[0].label, "VDO");
    assert!(
        model_ab_drug
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .any(|&b| b)
    );

    // Case 3c: Negative controls — Ig-domain RTK (OtherIgDomain) AND antibody-enzyme chimera retain ATP!
    let mut cofs_rtk = vec![atp_ann];
    let mut model_rtk = ChainStructuralModel::default();
    let rtk_bio = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: IgBiologyClass::OtherIgDomain,
    };
    let mut chimera_summary = PdomFamilySummary::default();
    chimera_summary.record_family_name("PF07686");
    chimera_summary.record_family_name("PF07714");
    assert!(!apply_pure_antibody_substrate_gate(
        rtk_bio,
        0,
        chimera_summary,
        &mut cofs_rtk,
        &mut model_rtk,
    ));
    assert_eq!(cofs_rtk.len(), 1);
    assert!(!apply_pure_antibody_substrate_gate(
        ab_bio,
        0,
        chimera_summary,
        &mut cofs_rtk,
        &mut model_rtk,
    ));
    assert_eq!(cofs_rtk.len(), 1);
}

#[test]
fn pr4_req5_genbank_uniprot_numbered_blocks_info_and_line_aware_prose_guard() {
    // 1. Raw GenBank lowercase 10-aa numbered block -> clean Info (0 Warnings, exact sequence)
    let genbank_raw = "\
        1 mskgeelftg vvpilveldg dvnghkfsvs gegegdatyg kltlkfictt gklpvpwptl\n\
       61 vttfsygvqc fsrypdhmkq hdffksampe gyvqertiff kddgnyktra evkfegdtlv\n\
      121 nrielkgidf kedgnilghk leynynshnv yimadkqkng ikvnfkirhn iedgsvqlad";
    let parsed_gb = parse_audit_chains_tolerant(genbank_raw);
    assert_eq!(parsed_gb.chains.len(), 1);
    assert_eq!(parsed_gb.chains[0].residues.len(), 180);
    assert_eq!(parsed_gb.chains[0].header, "query_1");
    assert!(
        !parsed_gb
            .issues
            .iter()
            .any(|i| i.severity >= AuditIssueSeverity::Warning),
        "Clean GenBank numbered block must produce zero Warning/Error issues: {:?}",
        parsed_gb.issues
    );
    assert!(
        parsed_gb.issues.iter().any(|i| {
            i.code == AuditDiagnosticCode::NonIupacCharactersStripped
                && i.severity == AuditIssueSeverity::Info
                && i.message.contains("from chain 'query_1'")
        }),
        "Clean GenBank numbered block must emit Info normalization note naming 'query_1': {:?}",
        parsed_gb.issues
    );

    // 2. FASTA-headed GenBank numbered block (verifies preserved '\n' does not glue line 1 end onto '61')
    let genbank_fasta = format!(">GFP_genbank\n{genbank_raw}");
    let parsed_gb_fa = parse_audit_chains_tolerant(&genbank_fasta);
    assert_eq!(parsed_gb_fa.chains.len(), 1);
    assert_eq!(parsed_gb_fa.chains[0].residues.len(), 180);
    assert!(
        !parsed_gb_fa
            .issues
            .iter()
            .any(|i| i.severity >= AuditIssueSeverity::Warning),
        "FASTA-headed GenBank numbered block must produce zero warnings: {:?}",
        parsed_gb_fa.issues
    );

    // 3. ExPASy/UniProt step-10 ruler + trailing-numbered block + uniform 5-aa lowercase block
    let uniprot_ruler = "\
        10         20         30         40         50         60\n\
MSKGEELFTG VVPILVELDG DVNGHKFSVS GEGEGDATYG KLTLKFICTT GKLPVPWPTL 60\n\
        70         80         90        100        110        120\n\
VTTFSYGVQC FSRYPDHMKQ HDFFKSAMPE GYVQERTIFF KDDGNYKTRA EVKFEGDTLV 120";
    let parsed_uni = parse_audit_chains_tolerant(uniprot_ruler);
    assert_eq!(parsed_uni.chains.len(), 1);
    assert_eq!(parsed_uni.chains[0].residues.len(), 120);
    assert!(
        !parsed_uni
            .issues
            .iter()
            .any(|i| i.severity >= AuditIssueSeverity::Warning),
        "UniProt ruler + trailing numbers must produce zero warnings: {:?}",
        parsed_uni.issues
    );

    let five_aa_blocks = "1 mskge elftg vvpil veldg\n21 dvngh kfsvs gegeg datyg";
    let parsed_5aa = parse_audit_chains_tolerant(five_aa_blocks);
    assert_eq!(parsed_5aa.chains.len(), 1);
    assert_eq!(parsed_5aa.chains[0].residues.len(), 40);
    assert_eq!(parsed_5aa.chains[0].header, "query_1");
    assert!(
        !parsed_5aa
            .issues
            .iter()
            .any(|i| i.severity >= AuditIssueSeverity::Warning),
        "Uniform 5-aa lowercase numbered blocks must produce zero warnings: {:?}",
        parsed_5aa.issues
    );
}

#[test]
fn pr1_headerless_default_chain_names_unpinned_and_preserve_explicit_headers() {
    // 1. Headerless GenBank block starting at residue 101 must default to 'query_1' (never '101')
    let gb_101 = "\
      101 mskgeelftg vvpilveldg dvnghkfsvs gegegdatyg kltlkfictt gklpvpwptl\n\
      161 vttfsygvqc fsrypdhmkq hdffksampe gyvqertiff kddgnyktra evkfegdtlv";
    let parsed_101 = parse_audit_chains_tolerant(gb_101);
    assert_eq!(parsed_101.chains.len(), 1);
    assert_eq!(parsed_101.chains[0].residues.len(), 120);
    assert_eq!(parsed_101.chains[0].header, "query_1");
    assert!(
        parsed_101.issues.iter().any(|i| {
            i.code == AuditDiagnosticCode::NonIupacCharactersStripped
                && i.severity == AuditIssueSeverity::Info
                && i.message.contains("from chain 'query_1'")
                && !i.message.contains("from chain '101'")
        }),
        "Info normalization note must cite 'query_1', got {:?}",
        parsed_101.issues
    );
    assert!(
        !parsed_101
            .issues
            .iter()
            .any(|i| i.severity >= AuditIssueSeverity::Warning),
        "Headerless 101-indexed GenBank block must produce zero warnings: {:?}",
        parsed_101.issues
    );

    // 2. Raw colon-delimited multi-chain and empty FASTA headers default to query_1, query_2
    let raw_multi = parse_audit_chains_tolerant("MKTAYIAKQR:QISFVKSHFS");
    assert_eq!(raw_multi.chains.len(), 2);
    assert_eq!(raw_multi.chains[0].header, "query_1");
    assert_eq!(raw_multi.chains[1].header, "query_2");

    let empty_fasta = parse_audit_chains_tolerant(">\nMKTAYIAKQR\n>\nQISFVKSHFS");
    assert_eq!(empty_fasta.chains.len(), 2);
    assert_eq!(empty_fasta.chains[0].header, "query_1");
    assert_eq!(empty_fasta.chains[1].header, "query_2");

    // 3. Explicit FASTA >headers (including numeric >101) are preserved verbatim
    let explicit_101 = parse_audit_chains_tolerant(">101\nMKTAYIAKQR");
    assert_eq!(explicit_101.chains.len(), 1);
    assert_eq!(explicit_101.chains[0].header, "101");

    let explicit_gb = parse_audit_chains_tolerant(&format!(">GFP_genbank\n{gb_101}"));
    assert_eq!(explicit_gb.chains.len(), 1);
    assert_eq!(explicit_gb.chains[0].header, "GFP_genbank");

    // 4. Synthetic default headers MUST classify as HeaderTemplatePin::Unpinned (never ExplicitChainOrPdb)
    for idx in 1..=crate::MAX_AUDIT_CHAINS {
        let hdr = format!("query_{idx}");
        assert_eq!(
            crate::chain_eval::HeaderTemplatePin::classify(&hdr).0,
            crate::chain_eval::HeaderTemplatePin::Unpinned,
            "Default synthetic header '{hdr}' must never trigger ExplicitChainOrPdb pinning"
        );
    }
}

#[test]
fn pr4_req5_multiline_fasta_and_corrupted_negative_controls() {
    // 4. Multi-line FASTA regressions under preserved '\n': lowercase u/x, short-wrapped lines, soft-masked titlecase
    for (label, fasta) in [
        (
            "lowercase u/x",
            ">seleno\nmskgeelftguvvpilveldg\ndvnghkfsvsxgegegdatyg",
        ),
        (
            "short-wrapped lowercase",
            ">short_wrap\nmskgee\nlftgvv\npilvel\ndgdvng",
        ),
        (
            "soft-masked titlecase",
            ">soft_masked\nMskgeelftgvvpilveldg\nDvnghkfsvsgegegdatyg",
        ),
    ] {
        let p = parse_audit_chains_tolerant(fasta);
        assert_eq!(
            p.chains.len(),
            1,
            "Valid multi-line FASTA ({label}) must not be rejected as prose: {:?}",
            p.issues
        );
        assert!(
            !p.issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput),
            "Valid multi-line FASTA ({label}) must not emit InvalidSequenceInput: {:?}",
            p.issues
        );
    }

    // 5. Negative controls: genuine inline digits, interior numbers, misaligned prefix, symbols -> WARNING!
    for (label, bad_input) in [
        ("inline digit", ">bad1\nM5KGEELFTGVVPILVELDG"),
        ("interior number", ">bad2\nMSKGEELFTG 42 VVPILVELDG"),
        ("misaligned prefix", ">bad3\n42 MKLAFVGSTWY"),
        ("non-IUPAC symbol", ">bad4\nMSKGE@LFTGVVPIL#ELDG?"),
    ] {
        let p = parse_audit_chains_tolerant(bad_input);
        assert!(
            p.issues.iter().any(|i| {
                i.code == AuditDiagnosticCode::NonIupacCharactersStripped
                    && i.severity == AuditIssueSeverity::Warning
            }),
            "Corrupted input ({label}) must emit WARNING NON_IUPAC_CHARACTERS_STRIPPED: {:?}",
            p.issues
        );
    }

    // 6. Negative controls: English prose (including 2-3 word phrases & numbered Titlecase) -> InvalidSequenceInput
    for prose in [
        "hello world",
        "Hello world",
        "Please audit",
        "Please audit human EGFR",
        "Audit human EGFR",
        "Check human EGFR",
        "Protein fold",
        "Sequence check",
        "Insulin chain",
        "1 Hello world",
        "1 hello world",
        "hemoglobin alpha",
        "1 hemoglobin alpha",
        "hello world this is not a protein",
    ] {
        let p = parse_audit_chains_tolerant(prose);
        assert!(
            p.chains.is_empty(),
            "English prose '{prose}' must produce 0 chains, got {:?}",
            p.chains
        );
        assert!(
            p.issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput),
            "English prose '{prose}' must remain rejected as InvalidSequenceInput: {:?}",
            p.issues
        );
    }
}
