//! Wave 7 Construct Audit Consistency & Guardrails unit & regression tests
//! (`INV-W7-1` through `INV-W7-14`).

use super::fixtures::{
    TestBackboneGeometry, TestDiagFixtureSpec, TestP3dChainSpec, TestP3dChainSpecExt,
    assert_has_code, assert_no_code, build_service_in_dir, cpos, default_surface_audit, find_code,
    make_minimal_chain_dto, open_sto_vault, parse_res,
};
use crate::chain_eval::outcomes::{LipoboxMatureCysStatus, SecretedOddCysParity};
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, ContextualMotifContext, FitnessEvalOutcome,
    InterchainDisulfideCoverage, SurfaceCysEval, SurfaceCysEvalContext, UnmodeledSecretedCysGuard,
    partition_chain_motifs,
};
use crate::dto::ChainSurfaceAuditDto;
use crate::fasta_input::parse_audit_chains_tolerant;
use crate::sibling_assembly::{
    MIN_QUATERNARY_INTERFACE_RESIDUES, required_quaternary_interface_residues,
};
use crate::structural_model::{LowResGuardScope, SidechainGuardState};
use crate::{AuditConflictCode, AuditObservationCode, ConstructAuditQuery, VaultAuditExt};
use pvault_3d::hse::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{ConstructCompartmentIntent, EffectiveExpressionHost};
use pvault_core::types::{ConstructSpan1, PolypeptideSlice, StructureSource};
use std::num::NonZeroU16;

#[test]
fn wave7_inv7_internal_stop_leading_stop_vs_lone_stop_and_post_stop_isolation() {
    // 1. Leading stop (`*MKVL...`) retains a 0-aa chain record, emits INTERNAL_STOP_CODON with
    //    empty spans (`span.end <= seq_len`), short-circuits Stages 1-5 (`MW = None`), and NEVER
    //    emits EMPTY_SEQUENCE.
    let leading = parse_audit_chains_tolerant(">lead_stop\n*MKVLAFGHIKLMNPQRSTVWY");
    assert_eq!(leading.chains.len(), 1);
    assert_eq!(leading.chains[0].residues.len(), 0);
    let stop = leading
        .conflicts
        .iter()
        .find(|d| d.code == AuditConflictCode::InternalStopCodon)
        .expect("leading stop must emit INTERNAL_STOP_CODON");
    assert!(
        stop.spans.is_empty(),
        "0-aa leading stop must emit empty spans: {:?}",
        stop.spans
    );
    assert!(
        stop.message.contains("position(s) 1") && stop.message.contains("0 aa"),
        "{}",
        stop.message
    );
    assert!(
        !leading
            .conflicts
            .iter()
            .any(|d| d.code == AuditConflictCode::EmptySequence)
    );

    // End-to-end audit on `*MKVL...` short-circuits cleanly with MW=None & exact_mass=None.
    let sto = "# STOCKHOLM 1.0\n#=GF ID DummyFam\nDUM_1 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE\n//\n";
    let h = open_sto_vault(sto);
    let rep_lead = h
        .service
        .audit_construct(&ConstructAuditQuery::new(">lead\n*MKVLAFGHIKLMNPQRSTVWY"))
        .expect("leading stop audit");
    assert_eq!(rep_lead.chains.len(), 1);
    assert_eq!(rep_lead.chains[0].seq_len, 0);
    assert!(
        rep_lead.chains[0]
            .cleavage_profile
            .as_ref()
            .is_none_or(|cp| cp.expressed_mw_da.is_none())
    );
    assert!(rep_lead.chains[0].exact_mass.is_none());
    assert_has_code(
        &rep_lead.all_diagnostics(),
        AuditConflictCode::InternalStopCodon,
        "lead_e2e",
    );
    assert_no_code(
        &rep_lead.all_diagnostics(),
        AuditConflictCode::EmptySequence,
        "lead_e2e",
    );

    // 2. Internal `*` followed by untranslated X/B/Z garbage truncates strictly to pre-stop prefix
    //    and isolates post-stop garbage from AmbiguousResidueDetected / AmbiguousResidueSequence.
    let pre = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let rep_trunc = h
        .service
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">trunc\n{pre}*XXXXXXXXXXXX"
        )))
        .expect("internal stop truncation audit");
    assert_eq!(rep_trunc.chains[0].seq_len, pre.len());
    assert_has_code(
        &rep_trunc.all_diagnostics(),
        AuditConflictCode::InternalStopCodon,
        "trunc_e2e",
    );
    assert_no_code(
        &rep_trunc.all_diagnostics(),
        AuditObservationCode::AmbiguousResidueDetected,
        "trunc_e2e",
    );
    assert_no_code(
        &rep_trunc.all_diagnostics(),
        AuditObservationCode::AmbiguousResidueSequence,
        "trunc_e2e",
    );

    // 3. Lone stop-only input (`*`, `**`) still yields EmptySequence with 0 chains.
    for lone in ["*", "**"] {
        let p = parse_audit_chains_tolerant(&format!(">lone\n{lone}"));
        assert!(p.chains.is_empty());
        assert!(
            p.conflicts
                .iter()
                .any(|d| d.code == AuditConflictCode::EmptySequence)
        );
    }

    // 4. Trailing `*` strips silently with zero conflicts.
    let trail = parse_audit_chains_tolerant(&format!(">trail\n{pre}*"));
    assert_eq!(trail.chains[0].residues.len(), pre.len());
    assert!(trail.conflicts.is_empty());
}

#[test]
fn wave7_inv8_spase_i_cleavage_blocked_mutual_exclusivity_with_sp_deleted() {
    // Hen egg-white lysozyme P00698 (SP 1..=18 `MRSLLILVLCFLPLAALG`, mature 19..=147).
    let wt_hewl = "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";
    let g18r_hewl = format!("{}R{}", &wt_hewl[..17], &wt_hewl[18..]);
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID LysozymeFam\nP00698 {wt_hewl}\n//\n");
    let h = open_sto_vault(&sto);

    let q_fasta = format!(">P00698_G18R\n{g18r_hewl}");
    let mut q = ConstructAuditQuery::new(&q_fasta);
    q.intent = ConstructCompartmentIntent::Secreted;
    q.parent = Some(wt_hewl);
    let rep = h.service.audit_construct(&q).expect("G18R audit");

    assert_has_code(
        &rep.all_diagnostics(),
        AuditConflictCode::SignalPeptideCleavageBlocked,
        "hewl_g18r",
    );
    assert_no_code(
        &rep.all_diagnostics(),
        AuditConflictCode::SecretedSignalPeptideDeleted,
        "hewl_g18r_mutex",
    );
    assert!(
        rep.chains[0].signal_peptide_cleavage_pos.is_none(),
        "cleavage-blocked SP must withhold endogenous cleavage"
    );
    let cp = rep.chains[0].cleavage_profile.as_ref().expect("cp");
    assert_eq!(
        cp.mature_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(g18r_hewl.len()).expect("len")),
        "cleavage-blocked SP must keep intact preprotein mature_span"
    );
}

#[test]
fn wave7_inv9_surface_cys_cxxc_reconciliation_boundary_active_site_and_ecoli_motif_gate() {
    // 1. Cytosolic disulfide reconciliation explicitly notes excluded catalytic CXXC pairs.
    let seq = parse_res(&format!(
        "M{}C{}C{}C{}C{}A",
        "A".repeat(10),
        "A".repeat(2),
        "V".repeat(20),
        "L".repeat(15),
        "G".repeat(10)
    ));
    let mut chain = make_minimal_chain_dto(&seq);
    let surf = ChainSurfaceAuditDto {
        folded_surface_residues_count: u16::try_from(seq.len()).expect("len"),
        disulfide_pairs_total_count: 2,
        disulfide_pairs: vec![
            DisulfideCysPairDto {
                res_i_1based: cpos(12),
                res_j_1based: cpos(15), // vicinal CXXC catalytic pair
                cb_distance_a: 3.8,
                ca_distance_a: 5.1,
            },
            DisulfideCysPairDto {
                res_i_1based: cpos(36),
                res_j_1based: cpos(52), // structural disulfide
                cb_distance_a: 3.9,
                ca_distance_a: 5.5,
            },
        ],
        exposed_free_cysteines_total_count: 1,
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(36),
            hse_up: 8, // Boundary (6..=12), NOT Surface (<= 5)
            coord_8a: 10,
        }],
        template_accession: Some("1ABC_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        ..default_surface_audit()
    };
    chain.surface_audit = Some(surf.clone());
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Cytosolic,
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            sidechain_guard: SidechainGuardState::AllTrusted,
            excised_disulfide_partners: &[],
            ambiguous_cryoem_disulfide_cys_count: 0,
            lipobox_cys_status: LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
            redox_scope: &crate::cys_partition::RedoxCxxcScope::chain_wide(
                crate::cys_partition::RedoxCxxcPolicy::RedoxFoldAnnotated,
            ),
        },
    );
    let diags = TestDiagFixtureSpec::new(&chain)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(ChainBiologyClass::default())
        .post_sp_cys(10)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(eval)
        .emit();

    let ss_diag = find_code(&diags, AuditConflictCode::DisulfideInCytosolic).expect("disulfide");
    assert!(
        ss_diag.message.contains("catalytic CXXC"),
        "expected catalytic CXXC reconciliation note: {}",
        ss_diag.message
    );
}

#[test]
fn wave7_inv9_metal_cys_suppresses_free_dithiol_and_ecoli_suppresses_eukaryotic_motifs() {
    let motif_seq = parse_res(&format!(
        "{}CGAC{}RGD{}KK",
        "A".repeat(20),
        "V".repeat(15),
        "L".repeat(15)
    ));
    let slice = PolypeptideSlice::full_length(&motif_seq);
    let metal_pos = [cpos(21)]; // first Cys of CGAC at 21..=24
    let matched_motifs = pvault_query::prosite::scan_sequence_motifs(slice, None, false);
    let ctx_ecoli = ContextualMotifContext {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Secreted,
        effective_host: EffectiveExpressionHost::EColi,
        metal_coordinated_residues: &metal_pos,
        ..ContextualMotifContext::default()
    };
    let part_ecoli = partition_chain_motifs(&matched_motifs, &ctx_ecoli);
    assert!(
        !part_ecoli
            .liability_motifs
            .iter()
            .any(crate::chain_eval::StructuredLiabilityMotif::is_free_dithiol_cx2c),
        "metal-coordinated Cys endpoint must suppress @free_dithiol_cx2c: {:?}",
        part_ecoli.liability_motifs
    );
    assert!(
        !part_ecoli
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("@integrin_rgd")
                || m.display.contains("@c_term_lys_clipping")),
        "E. coli host must suppress eukaryotic-only @integrin_rgd / @c_term_lys_clipping: {:?}",
        part_ecoli.liability_motifs
    );

    let ctx_mamm = ContextualMotifContext {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Secreted,
        effective_host: EffectiveExpressionHost::Mammalian,
        ..ContextualMotifContext::default()
    };
    let part_mamm = partition_chain_motifs(&matched_motifs, &ctx_mamm);
    assert!(
        part_mamm
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("@integrin_rgd")),
        "Mammalian secreted host must retain @integrin_rgd: {:?}",
        part_mamm.liability_motifs
    );
}

#[test]
fn wave7_inv11_secreted_odd_cys_full_3d_lipobox_and_abstention_guards() {
    let seq = parse_res(&format!(
        "M{}C{}C{}C{}C{}C{}C{}C{}",
        "A".repeat(10),
        "V".repeat(5),
        "L".repeat(5),
        "I".repeat(5),
        "G".repeat(5),
        "S".repeat(5),
        "T".repeat(5),
        "D".repeat(10)
    ));
    let surf = ChainSurfaceAuditDto {
        folded_surface_residues_count: u16::try_from(seq.len()).expect("len"),
        disulfide_pairs_total_count: 3,
        buried_free_cysteines_count: 1,
        template_accession: Some("2VB1_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        ..default_surface_audit()
    };
    let eval_case = |lipobox: LipoboxMatureCysStatus,
                     cov: InterchainDisulfideCoverage,
                     guard: SidechainGuardState| {
        SurfaceCysEval::from_surface_audit_with_context(
            Some(&surf),
            &SurfaceCysEvalContext {
                intent: ConstructCompartmentIntent::Secreted,
                interchain_disulfide_coverage: cov,
                unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
                sidechain_guard: guard,
                excised_disulfide_partners: &[],
                ambiguous_cryoem_disulfide_cys_count: 0,
                lipobox_cys_status: lipobox,
                redox_scope: &crate::cys_partition::RedoxCxxcScope::chain_wide(
                    crate::cys_partition::RedoxCxxcPolicy::NonRedoxFold,
                ),
            },
        )
        .evaluate_secreted_odd_cys_parity(ConstructCompartmentIntent::Secreted, 7)
    };

    // 1. Full 3D (7 Cys = 3 disulfides + 1 buried free Cys, high-res) -> FullyModeledUnpaired.
    assert!(matches!(
        eval_case(
            LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
            InterchainDisulfideCoverage::MonomerNotApplicable,
            SidechainGuardState::AllTrusted
        ),
        Some(SecretedOddCysParity::FullyModeledUnpaired {
            unaccounted_cys: 7,
            ..
        })
    ));
    // 2. Disjoint lipobox Cys exclusion (`Lpp P69776` 1 Cys -> even) -> abstains.
    assert!(
        eval_case(
            LipoboxMatureCysStatus::ModeledFreeIn3d,
            InterchainDisulfideCoverage::MonomerNotApplicable,
            SidechainGuardState::AllTrusted
        )
        .is_none()
    );
    // 3. Low-res (> 3.50 A) abstains (`INV-1B-5`).
    assert!(
        eval_case(
            LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
            InterchainDisulfideCoverage::MonomerNotApplicable,
            SidechainGuardState::LowResGuarded {
                scope: LowResGuardScope::AllDomains,
                abstained_free_cys: 0,
                worst_res_x100: NonZeroU16::new(410),
            }
        )
        .is_none()
    );
    // 4. Multimer without co-complex template abstains.
    assert!(
        eval_case(
            LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
            InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            SidechainGuardState::AllTrusted
        )
        .is_none()
    );
}

fn eval_lipobox_parity_case(
    _seq: &[pvault_core::types::Residue],
    surf: &ChainSurfaceAuditDto,
    total: u16,
    status: LipoboxMatureCysStatus,
    guard: SidechainGuardState,
) -> Option<SecretedOddCysParity> {
    SurfaceCysEval::from_surface_audit_with_context(
        Some(surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            sidechain_guard: guard,
            excised_disulfide_partners: &[],
            ambiguous_cryoem_disulfide_cys_count: 0,
            lipobox_cys_status: status,
            redox_scope: &crate::cys_partition::RedoxCxxcScope::chain_wide(
                crate::cys_partition::RedoxCxxcPolicy::NonRedoxFold,
            ),
        },
    )
    .evaluate_secreted_odd_cys_parity(ConstructCompartmentIntent::Secreted, total)
}

#[test]
fn wave7_r2_lipobox_disjoint_3d_cys_partition_conservation() {
    let seq = parse_res(&format!(
        "M{}C{}C{}C{}C",
        "A".repeat(10),
        "V".repeat(5),
        "L".repeat(5),
        "I".repeat(5)
    ));
    let surf_with = |ss: u16, buried: u16, acc: &str, src: StructureSource| ChainSurfaceAuditDto {
        folded_surface_residues_count: 30,
        disulfide_pairs_total_count: ss,
        buried_free_cysteines_count: buried,
        template_accession: Some(acc.to_owned()),
        template_source: Some(src),
        ..default_surface_audit()
    };

    // Case 1: Modeled free lipobox Cys + 3 unmodeled Cys -> unmodeled_cys = 3 (no double-sub).
    assert_eq!(
        eval_lipobox_parity_case(
            &seq,
            &surf_with(0, 1, "AF-P99999-F1", StructureSource::AfdbSwissProt),
            4,
            LipoboxMatureCysStatus::ModeledFreeIn3d,
            SidechainGuardState::AllTrusted,
        ),
        Some(SecretedOddCysParity::Unmodeled {
            accounted_3d_cys: 1,
            unmodeled_cys: 3,
        })
    );
    // Case 2: Modeled free lipobox Cys + 1 unmodeled Cys under low-res sidechain_guard -> Unmodeled(1).
    assert_eq!(
        eval_lipobox_parity_case(
            &seq,
            &surf_with(0, 0, "1LOW_A", StructureSource::WwPdb),
            2,
            LipoboxMatureCysStatus::ModeledFreeIn3d,
            SidechainGuardState::LowResGuarded {
                scope: LowResGuardScope::AllDomains,
                abstained_free_cys: 1,
                worst_res_x100: NonZeroU16::new(410),
            },
        ),
        Some(SecretedOddCysParity::Unmodeled {
            accounted_3d_cys: 1,
            unmodeled_cys: 1,
        })
    );
    // Case 3: Lipobox Cys paired in intra-chain 3D disulfide -> AbsentOrAlreadyBonded -> None.
    assert_eq!(
        eval_lipobox_parity_case(
            &seq,
            &surf_with(1, 0, "2SSB_A", StructureSource::WwPdb),
            2,
            LipoboxMatureCysStatus::AbsentOrAlreadyBonded,
            SidechainGuardState::AllTrusted,
        ),
        None
    );
    // Case 4: Full-3D lipoprotein (1 lipobox free + 1 disulfide + 1 non-lipobox free = 4 Cys).
    assert_eq!(
        eval_lipobox_parity_case(
            &seq,
            &surf_with(1, 2, "2LPP_A", StructureSource::WwPdb),
            4,
            LipoboxMatureCysStatus::ModeledFreeIn3d,
            SidechainGuardState::AllTrusted,
        ),
        Some(SecretedOddCysParity::FullyModeledUnpaired {
            unaccounted_cys: 3,
            disulfide_pairs_total: 1,
            free_cys_3d: 1,
        })
    );
}

#[test]
fn wave7_inv12_quaternary_distinct_residue_floor_scaling() {
    assert_eq!(
        required_quaternary_interface_residues(141, 141),
        MIN_QUATERNARY_INTERFACE_RESIDUES
    );
    assert_eq!(required_quaternary_interface_residues(21, 30), 7);
    assert_eq!(required_quaternary_interface_residues(12, 12), 4);
    assert_eq!(required_quaternary_interface_residues(6, 100), 3);
}

#[test]
fn wave7_r1_site_track_preserves_active_site_flag_in_batch_context() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 60 aa synthetic globular construct containing canonical PROSITE PS01122 CASPASE_CYS
    // active-site motif `KPKLFFIQACRG` at 1-based positions 25..=36 (catalytic Cys at pos 34).
    let wt_str = "MKTAYIAKQRQISFVKSHFSRQLEKPKLFFIQACRGILSRVGDGTQDNLSGAEKAVQVKV";
    assert_eq!(wt_str.len(), 60);
    assert_eq!(wt_str.as_bytes()[33], b'C');
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID CASP_TEST\n#=GF AC PF99701\n\
         P99701/1-60 {wt_str}\nS2/1-60 {wt_str}\nS3/1-60 {wt_str}\n\
         S4/1-60 {wt_str}\nS5/1-60 {wt_str}\nS6/1-60 {wt_str}\n//\n"
    );
    let p3d_chain = TestP3dChainSpec::new("7CAS_A", wt_str)
        .secondary("P99701")
        .geometry(TestBackboneGeometry::CompactGlobular)
        .build();
    let svc = build_service_in_dir(tmp.path(), &sto, vec![p3d_chain], true);
    let mutations = ["c34a=C34A".to_owned()];
    let mut query = ConstructAuditQuery::new(wt_str);
    query.mutations = Some(&mutations);
    let report = svc.audit_construct(&query).expect("batch mutation audit");
    let entries = report
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard");
    let c34a = entries
        .iter()
        .find(|e| e.construct_label == "c34a")
        .expect("c34a entry");
    assert!(
        c34a.site
            .as_deref()
            .is_some_and(|s| s.contains("active_site")),
        "SingleChainAuditOutput::site_track must retain Site1dFlags::ACTIVE_SITE so batch/DMS context emits 'active_site', got {:?}",
        c34a.site
    );
}

#[test]
fn wave7_r1_lipobox_ssot_rejects_hydrophilic_incidental_4mer_and_accepts_lpp() {
    // 1. Canonical bacterial lipoprotein Lpp (`P69776`) has basic n-region + hydrophobic h-region
    //    upstream of `LAGC` (Cys21) -> detected by biophysical SSOT and suppresses odd-Cys.
    let lpp_str = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let lpp_res = parse_res(lpp_str);
    assert_eq!(
        pvault_core::biophysics::detect_prokaryotic_lipobox_cys_pos1_residues(&lpp_res),
        Some(21)
    );

    // 2. Hydrophilic / non-lipoprotein sequence with an incidental `VAGC` 4-mer at residues 18..=21
    //    lacks a basic n-region + hydrophobic h-region -> MUST NOT be classified as a lipobox.
    let fake_lipo_str =
        "MDEQSTGNEQSTGNEQSVAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let fake_lipo_res = parse_res(fake_lipo_str);
    assert_eq!(
        pvault_core::biophysics::detect_prokaryotic_lipobox_cys_pos1_residues(&fake_lipo_res),
        None
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let dummy_sto = "# STOCKHOLM 1.0\n#=GF ID DUMMY\n#=GF AC PF99702\n\
         S1/1-40 MWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n//\n";
    let svc = build_service_in_dir(tmp.path(), dummy_sto, Vec::new(), false);

    let mut fake_q = ConstructAuditQuery::new(fake_lipo_str);
    fake_q.intent = ConstructCompartmentIntent::Secreted;
    let fake_rep = svc.audit_construct(&fake_q).expect("fake lipo audit");
    assert_has_code(
        &fake_rep.all_diagnostics(),
        AuditObservationCode::OddCysteineCountSecreted,
        "hydrophilic construct with incidental VAGC 4-mer must NOT suppress ODD_CYSTEINE_COUNT_SECRETED",
    );

    let mut lpp_q = ConstructAuditQuery::new(lpp_str);
    lpp_q.intent = ConstructCompartmentIntent::Secreted;
    let lpp_rep = svc.audit_construct(&lpp_q).expect("lpp audit");
    assert_no_code(
        &lpp_rep.all_diagnostics(),
        AuditObservationCode::OddCysteineCountSecreted,
        "canonical bacterial Lpp lipoprotein must suppress ODD_CYSTEINE_COUNT_SECRETED",
    );
}

#[test]
fn lane_b_p1_3_cytosolic_sp_wording_never_calls_cleavage_blocked_site_cleavable() {
    use crate::diagnostics::DiagnosticSink;
    use crate::dto::AuditPolicyContext;
    use crate::terminal_arch::{
        SignalPeptideOrderStatus, SpCleavageCompetence, TerminalArchitecture,
    };
    use crate::tests::fixtures::cspan;
    use crate::tests::flatten_check_emissions;

    let seq = parse_res("MFSGFNVFRVGISFVIMCIFYMPTVNSLPELSPQKYFSTLQPGKASLAYFCQADSPRTSV");
    let mut chain = make_minimal_chain_dto(&seq);
    chain.has_signal_peptide = true;
    chain.signal_peptide_cleavage_pos = Some(cpos(25));

    let blocked_arch = TerminalArchitecture {
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        blocked_protease_sites: &[],
        signal_peptide: SignalPeptideOrderStatus::NativeLeading {
            span: cspan(1, 25),
            cleavage_competence: SpCleavageCompetence::Blocked,
        },
    };
    let mut sink = DiagnosticSink::new();
    crate::diagnostics::append_signal_peptide_diagnostics(
        &chain,
        &blocked_arch,
        crate::chain_eval::biology::CompartmentHintFlags::NONE,
        None,
        crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        &mut sink,
    );
    let flat = flatten_check_emissions(&sink.into_emissions(), std::slice::from_ref(&chain));
    let diag = find_code(&flat, AuditConflictCode::SignalPeptideInCytosolic)
        .expect("Cytosolic blocked SP must still emit SIGNAL_PEPTIDE_IN_CYTOSOLIC");
    assert!(
        !diag.message.contains("Cleavable"),
        "blocked SP under Cytosolic intent must NEVER be labeled 'Cleavable': {}",
        diag.message
    );
    assert!(
        diag.message.contains("SPase I cleavage blocked"),
        "blocked SP wording must note cleavage-blocked status: {}",
        diag.message
    );

    // 2. Bifurcated N-terminal fusion (`reconcile_rebased_expressed_sp`) must preserve
    //    `SpCleavageCompetence::Blocked` when a rebased cargo SP has a blocked (-3, -1) site.
    let mut fused_blocked_str = "MHHHHHHSSGENLYFQG".to_owned(); // 17-aa tag
    fused_blocked_str.push_str("MLLLLLLLLLLLLLLLLLPPPPP"); // cargo 1..=23 ends on P (expressed pos 40)
    fused_blocked_str.push_str("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAK");
    let fused_res = parse_res(&fused_blocked_str);
    let mut bio = pvault_core::BiophysicsSummaryDto::default();
    let mut resolved = crate::chain_eval::biology::ResolvedSignalPeptide::Absent;
    let sp_ctx = crate::chain_eval::frames::ExpressedSpContext::default();
    crate::chain_eval::reconcile_rebased_expressed_sp(
        &fused_res,
        Some(&sp_ctx),
        &[],
        Some(cpos(40)),
        &mut bio,
        &mut resolved,
    );
    assert_eq!(
        resolved,
        crate::chain_eval::biology::ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(40),
            cleavage_competence: SpCleavageCompetence::Blocked,
        },
        "rebased blocked cargo SP behind N-terminal fusion must resolve as Blocked"
    );
}
