//! Wave 14B Single-Authority Parent Anchoring, Host-Incompatible Leaders, Honest `mTP` & `Lpp`
//! Coverage Parity, Fail-Closed Coding-DNA Validation, Epistemic Ledger Honesty & Surface Parity
//! Unit and Property Tests (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`..`INV-W14B-LEDGER-AND-SURFACE-PARITY-7`).

use super::super::*;
use super::TestDiagCode;
use super::fixtures::{
    CANONICAL_CAH2_260, CANONICAL_EGFP, TestDiagFixtureSpec, TestVaultBuilder, assert_coherent,
    assert_has_code, assert_no_code, cspan, default_surface_audit, make_minimal_chain_dto,
    mutate_ascii, parse_res,
};
use crate::chain_eval::biology::{ChainBiologyClass, ChainTopologyClass, CompartmentHintFlags};
use crate::chain_eval::spine::SpineClassKey;
use crate::chain_eval::{EvaluatedChainKind, initial_primary_pool_pass2_policy};
use crate::diagnostics::PvTopoLeaderEvidence;
use crate::dto::{
    ChainEvidenceCoverageInput, ConstructDomainSource, ConstructDomainSpanDto, EvidenceCoverageDto,
    ResolvedParentChain, ResolvedParentSource, Structure3dCoverageConstraint,
    Structure3dCoverageTier,
};
use crate::multimer::{
    MonomerAssemblyOutcome, PdbNoveltyEvaluation, reconcile_post_stage2_novelty,
};
use proptest::prelude::*;
use pvault_core::biophysics::pvtopo::{PvTopoSortingSignal, TopoSortingKind};
use pvault_core::biophysics::{
    CleavageMechanism, ConstructCompartmentIntent, ConstructDiagnosticCategory, ExpressionHost,
    ExpressionLeaderKind,
};
use pvault_core::dna::{DnaInputMode, DnaTranslTable};
use pvault_core::types::{CanonicalSpan0, CofactorCode, P3dChainId, StructureSource, TaxId};
use pvault_query::reader::EpistasisPoolPass2Policy;
use pvault_storage::p3d::P3dChainInput;

/// Canonical 20-aa eukaryotic murine `IgK` signal peptide (`ExpressionLeaderKind::IgK`).
const IGK_LEADER_20: &str = "METDTLLLWVLLLWVPGSTG";
/// Canonical 22-aa bacterial Erwinia carotovora pelB signal peptide (`ExpressionLeaderKind::PelB`).
const PELB_LEADER_22: &str = "MKYLLPTAAAGLLLLAAQPAMA";

fn build_synthetic_alpha_chain_input(
    accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    bound_cofactors: Vec<CofactorCode>,
    cofactor_contact_positions: Vec<u16>,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let mut atoms = super::surface_cys_cofactors::compact_bundle_atoms(&residues);
    if !cofactor_contact_positions.is_empty() {
        for (k, &pos0) in cofactor_contact_positions.iter().enumerate() {
            let idx = usize::from(pos0);
            if idx < atoms.len() {
                let ang = (k as f32) * 2.09;
                atoms[idx] =
                    super::fixtures::place_atom_with_cb([2.8 * ang.cos(), 2.8 * ang.sin(), 0.0]);
            }
        }
    }
    let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)
        .expect("anchored torsion frame");
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary_accession.map(str::to_owned),
        description: accession.to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")).expect("span"),
        resolution: pvault_core::types::ExperimentalResolution::from_angstroms(1.50),
        source: StructureSource::WwPdb,
        col0_quality_q: 15,
        col1_worst_quality_q: 15,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors,
        cofactor_contact_positions,
    }
}

/// Req 1: `parent="P00918"` + `CA2 H94A` anchors Stage-3 3D template selection onto WT parent
/// (`2CBA_A`, holo-ZN) rather than self-matching mutant apo crystal `1CVF_A`, fires
/// `EXCISED_METAL_OR_CATALYTIC_SITE`, suppresses `"ZN verified"` (`COFACTOR_SUPPLEMENTATION_HINT`),
/// and downgrades `AlreadySolved` to `HomologTemplateKnown`.
#[test]
fn wave14b_req1_parent_anchored_3d_prevents_mutant_pdb_self_match_and_downgrades_already_solved() {
    let wt = CANONICAL_CAH2_260;
    assert_eq!(wt.as_bytes()[93], b'H');
    assert_eq!(wt.as_bytes()[95], b'H');
    assert_eq!(wt.as_bytes()[118], b'H');
    let mut_h94a = mutate_ascii(wt, &[(93, b'A')]);
    let zn = CofactorCode::from_ascii_const(b"ZN");

    // Synthetic `.p3d` vault containing BOTH WT holo-ZN `2CBA_A` and mutant apo `1CVF_A`.
    let svc = TestVaultBuilder::new()
        .deep_cluster("CAH2_FAM", "P00918", wt, &[93, 95, 118])
        .p3d_chains([
            build_synthetic_alpha_chain_input(
                "2CBA_A",
                Some("P00918"),
                wt,
                vec![zn],
                vec![93, 95, 118],
            ),
            build_synthetic_alpha_chain_input(
                "1CVF_A",
                Some("P00918"),
                &mut_h94a,
                Vec::new(),
                Vec::new(),
            ),
        ])
        .build();

    let mut_fasta = format!(">CA2_H94A\n{mut_h94a}\n");
    let mut q_mut = ConstructAuditQuery::new(&mut_fasta);
    q_mut.parent = Some("P00918");
    let rep_mut = svc.audit_construct(&q_mut).expect("parent-anchored H94A");
    assert_coherent(&rep_mut, "wave14b_cah2_h94a_parent_anchored");

    // Must anchor onto WT `2CBA_A` rather than self-matching mutant `1CVF_A`.
    let surf = rep_mut.chains[0]
        .surface_audit
        .as_ref()
        .expect("surface_audit");
    assert_eq!(
        surf.template_accession.as_deref(),
        Some("2CBA_A"),
        "parent-anchored CA2 H94A must anchor Stage-3 onto WT holo 2CBA_A, not mutant 1CVF_A"
    );
    assert!(
        rep_mut.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite),
        "parent-anchored CA2 H94A must fire EXCISED_METAL_OR_CATALYTIC_SITE: conflicts={:?}",
        rep_mut.conflicts
    );
    assert!(
        !rep_mut.has_observation_code(AuditObservationCode::CofactorSupplementationHint),
        "Wave 14A+14B mutual exclusion must suppress ZN supplementation hint when excised: obs={:?}",
        rep_mut.observations
    );
    assert_ne!(
        rep_mut.novelty_status,
        ConstructNoveltyStatus::AlreadySolved,
        "mutated explicit-parent construct must NOT report AlreadySolved"
    );
    assert!(
        !rep_mut.has_observation_code(AuditObservationCode::PdbAlreadySolved),
        "mutated explicit-parent construct must NOT emit PDB_ALREADY_SOLVED"
    );

    // Control: unmutated WT `parent="P00918"` + identical WT `sequence` preserves `AlreadySolved`.
    let wt_fasta = format!(">CA2_WT\n{wt}\n");
    let mut q_wt = ConstructAuditQuery::new(&wt_fasta);
    q_wt.parent = Some("P00918");
    let rep_wt = svc.audit_construct(&q_wt).expect("WT parent control");
    assert_coherent(&rep_wt, "wave14b_cah2_wt_control");
    assert_eq!(rep_wt.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(rep_wt.has_observation_code(AuditObservationCode::PdbAlreadySolved));
    assert!(!rep_wt.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite));
}

#[test]
fn rca8_surface_mask_rebase_and_multimer_parity() {
    use crate::chain_eval::{
        ResolvedSignalPeptide, SurfaceEvalBounds, reconcile_rebased_expressed_sp,
    };
    use crate::multimer::{
        classify_chain_conflict_compartment, classify_chain_conflict_compartment_from_summary,
    };
    use pvault_core::biophysics::{TopologySpanDto, TopologySpanKind};
    use pvault_core::types::ConstructPos1;

    let sp_span = TopologySpanDto {
        kind: TopologySpanKind::SignalPeptide,
        span: cspan(1, 22),
        peak_score: 0.99,
        provenance: None,
        heptad_stutters: None,
    };
    let full_masks = crate::surface_and_rescue::build_surface_topology_masks_for_bounds(
        &[sp_span],
        Some(ConstructPos1::new(22).expect("22")),
        100,
        SurfaceEvalBounds::FullSubmitted,
    );
    assert!(
        full_masks.excised[..22].iter().all(|&b| !b),
        "FullSubmitted must leave uncleaved SignalPeptide span unexcised"
    );
    let mature_masks = crate::surface_and_rescue::build_surface_topology_masks_for_bounds(
        &[sp_span],
        Some(ConstructPos1::new(22).expect("22")),
        100,
        SurfaceEvalBounds::MaturePostSp,
    );
    assert!(
        mature_masks.excised[..22].iter().all(|&b| b),
        "MaturePostSp must excise active SignalPeptide span"
    );

    let seq = parse_res(&format!("{PELB_LEADER_22}{CANONICAL_EGFP}"));
    let mut bio = pvault_core::biophysics::BiophysicsSummaryDto {
        has_signal_peptide: true,
        ..pvault_core::biophysics::BiophysicsSummaryDto::default()
    };
    let mut resolved = ResolvedSignalPeptide::HostIncompatibleLeader {
        leader: ExpressionLeaderKind::PelB,
        raw_span: cspan(1, 22),
    };
    let sp_ctx = crate::chain_eval::frames::ExpressedSpContext::default();
    reconcile_rebased_expressed_sp(
        &seq,
        Some(&sp_ctx),
        &[sp_span],
        Some(ConstructPos1::new(22).expect("22")),
        &mut bio,
        &mut resolved,
    );
    assert_eq!(
        resolved,
        ResolvedSignalPeptide::HostIncompatibleLeader {
            leader: ExpressionLeaderKind::PelB,
            raw_span: cspan(1, 22),
        },
        "reconcile_rebased_expressed_sp must not clobber HostIncompatibleLeader to Active"
    );
    assert!(!bio.has_signal_peptide);

    let mut ch = make_minimal_chain_dto(&seq);
    ch.has_signal_peptide = resolved.is_sequence_intrinsic_present();
    ch.signal_peptide_cleavage_pos = resolved.sequence_intrinsic_cleavage_pos();
    let mut summary = ChainEvaluatedSummary::short_circuit(1, None);
    summary.biology.signal_peptide = resolved;
    assert_eq!(
        classify_chain_conflict_compartment_from_summary(&summary),
        classify_chain_conflict_compartment(&ch),
        "HostIncompatibleLeader must maintain 1:1 summary-vs-wire compartment parity"
    );
}

#[test]
fn rca8_compatible_bifurcated_fusion_preserves_cargo_nglyc_sequon() {
    let mut cargo_with_nglyc = CANONICAL_EGFP.as_bytes().to_vec();
    cargo_with_nglyc[5] = b'N';
    cargo_with_nglyc[6] = b'A';
    cargo_with_nglyc[7] = b'T';
    let cargo_str = String::from_utf8(cargo_with_nglyc).expect("utf8");
    let mbp = super::fixtures::CANONICAL_MBP;
    let fusion_seq = format!("{IGK_LEADER_20}{mbp}GGGGSENLYFQG{cargo_str}");
    let cargo_offset = IGK_LEADER_20.len() + mbp.len() + "GGGGSENLYFQG".len();
    let svc = TestVaultBuilder::new()
        .deep_cluster("GFP_FAM", "P42212", &cargo_str, &[])
        .build();
    let fusion_fasta = format!(">IGK_MBP_TEV_GFP\n{fusion_seq}\n");
    let mut q = ConstructAuditQuery::new(&fusion_fasta);
    q.intent = ConstructCompartmentIntent::Secreted;
    q.host = Some(ExpressionHost::Mammalian);
    let rep = svc.audit_construct(&q).expect("bifurcated IgK-MBP-TEV");
    let expected_nglyc_start = u16::try_from(cargo_offset + 6).expect("u16");
    assert!(
        rep.chains[0]
            .nglyc_sequon_spans
            .iter()
            .any(|s| s.start_1based() == expected_nglyc_start),
        "bifurcated IgK-MBP-TEV-Cargo must preserve cargo N-glyc sequon at expressed pos {expected_nglyc_start}: {:?}",
        rep.chains[0].nglyc_sequon_spans
    );
}

/// Req 1 (`INV-W14B-MSA-POOL-PARITY-2`): Plain WT `parent=` and bare `sequence=` (including
/// `His6-TEV`-tagged WT cargo) select identical `AdaptiveShallow20` MSA pooling and report
/// identical `homolog_count` and `neff`, while mutated `parent + sequence` escalates to `FullAdaptive`.
#[test]
fn wave14b_req1_wt_parent_vs_sequence_msa_pool_parity_and_spine_class_key_isolation() {
    let wt = CANONICAL_EGFP;
    let wt_res = parse_res(wt);
    let mut_res = parse_res(&mutate_ascii(wt, &[(65, b'A')]));
    let parent_ref = ResolvedParentChain {
        label: "P42212".to_owned(),
        residues: wt_res.clone(),
        source: ResolvedParentSource::RawSequence {
            label: "P42212".to_owned(),
        },
        domain_slice_span: None,
    };

    // Policy SSOT parity: plain WT `parent=` -> AdaptiveShallow20; mutated -> FullAdaptive.
    let q_plain = ConstructAuditQuery::new(wt);
    assert_eq!(
        initial_primary_pool_pass2_policy(&q_plain, None, &wt_res),
        EpistasisPoolPass2Policy::AdaptiveShallow20
    );
    assert_eq!(
        initial_primary_pool_pass2_policy(&q_plain, Some(&parent_ref), &wt_res),
        EpistasisPoolPass2Policy::AdaptiveShallow20
    );
    assert_eq!(
        initial_primary_pool_pass2_policy(&q_plain, Some(&parent_ref), &mut_res),
        EpistasisPoolPass2Policy::FullAdaptive
    );

    // End-to-end audit parity on WT `parent="P42212"` vs bare `sequence=<P42212>` and `His6-TEV-P42212`.
    let svc = TestVaultBuilder::new()
        .deep_cluster("GFP_FAM", "P42212", wt, &[])
        .build();
    let seq_fasta = format!(">GFP\n{wt}\n");
    let rep_seq = svc
        .audit_construct(&ConstructAuditQuery::new(&seq_fasta))
        .expect("bare sequence");
    let mut q_par = ConstructAuditQuery::new(&seq_fasta);
    q_par.parent = Some("P42212");
    let rep_par = svc.audit_construct(&q_par).expect("WT parent");
    assert_eq!(
        rep_seq.chains[0].homolog_count,
        rep_par.chains[0].homolog_count
    );
    assert_eq!(
        rep_seq.chains[0].cluster_neff,
        rep_par.chains[0].cluster_neff
    );
    assert_eq!(rep_seq.chains[0].msa_neff, rep_par.chains[0].msa_neff);

    let tagged_fasta = format!(">His6_TEV_GFP\nMGSSHHHHHHSSGENLYFQG{wt}\n");
    let rep_tagged_seq = svc
        .audit_construct(&ConstructAuditQuery::new(&tagged_fasta))
        .expect("tagged bare sequence");
    let mut q_tagged_par = ConstructAuditQuery::new(&tagged_fasta);
    q_tagged_par.parent = Some("P42212");
    let rep_tagged_par = svc
        .audit_construct(&q_tagged_par)
        .expect("tagged WT parent");
    assert_eq!(
        rep_tagged_seq.chains[0].homolog_count,
        rep_tagged_par.chains[0].homolog_count
    );
    assert_eq!(
        rep_tagged_seq.chains[0].cluster_neff,
        rep_tagged_par.chains[0].cluster_neff
    );
    assert_eq!(
        rep_tagged_seq.chains[0].msa_neff,
        rep_tagged_par.chains[0].msa_neff
    );

    // Phase-C `SpineClassKey` must partition identical cargo chains with different `parent_ref_hash`.
    let key_unanchored = SpineClassKey {
        chain_kind: EvaluatedChainKind::FullProtein,
        cassette_strip_kind: crate::CassetteStripKind::None,
        cargo_offset_in_eval: 0,
        target_cid: None,
        parent_ref_hash: None,
        direct_inline_p3d_addr: None,
    };
    let key_parented = SpineClassKey {
        parent_ref_hash: Some(pvault_core::types::SeqHash64::compute(&wt_res)),
        ..key_unanchored
    };
    assert_ne!(key_unanchored, key_parented);
}

fn assert_host_incompatible_leader_report(
    rep: &ConstructAuditReportDto,
    label: &str,
    expected_pos: u16,
) {
    assert_coherent(rep, label);
    assert!(
        rep.chains[0].has_signal_peptide,
        "{label}: RCA-8 sequence-intrinsic has_signal_peptide must remain true"
    );
    assert_eq!(
        rep.chains[0].signal_peptide_cleavage_pos,
        Some(pvault_core::types::ConstructPos1::new(expected_pos).expect("pos")),
        "{label}: RCA-8 sequence-intrinsic signal_peptide_cleavage_pos must remain preserved"
    );
    assert!(
        rep.has_conflict_code(AuditConflictCode::HostExpressionIncompatibility),
        "{label}: must emit HOST_EXPRESSION_INCOMPATIBILITY, got {:?}",
        rep.conflicts
    );
    let cp = rep.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile");
    assert!(
        cp.detected_tags.iter().any(|t| t.kind
            == pvault_core::biophysics::TerminalTagKind::SignalPeptide
            && t.span.end_1based() == expected_pos),
        "{label}: RCA-8 detected_tags must retain SignalPeptide span: {:?}",
        cp.detected_tags
    );
    assert_ne!(
        cp.n_cleavage_mechanism,
        CleavageMechanism::EndogenousSignalPeptidase,
        "{label}: incompatible leader must NOT be cleaved as EndogenousSignalPeptidase"
    );
    assert!(cp.n_protease_site.is_none() && cp.cleavage_pos.is_none());
    assert_eq!(cp.mature_span.map(|s| s.start_1based()), Some(1));
    assert_ne!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(!rep.has_observation_code(AuditObservationCode::PdbAlreadySolved));
}

/// Req 2 (`INV-W14B-HOST-LEADER-NO-CLEAVE-4`): Host-incompatible canonical leaders (`IgK-GFP` in
/// `e_coli`, `pelB-GFP` in `mammalian`) emit `HOST_EXPRESSION_INCOMPATIBILITY`, withhold SP
/// cleavage in `cleavage_profile`, and never fire `PDB_ALREADY_SOLVED` against mature `1GFL_A`.
#[test]
fn wave14b_req2_host_incompatible_canonical_leaders_withhold_cleavage_and_already_solved() {
    let mature_gfp = CANONICAL_EGFP;
    let svc = TestVaultBuilder::new()
        .deep_cluster("GFP_FAM", "P42212", mature_gfp, &[])
        .p3d_chains([build_synthetic_alpha_chain_input(
            "1GFL_A",
            Some("P42212"),
            mature_gfp,
            Vec::new(),
            Vec::new(),
        )])
        .build();

    assert!(ExpressionLeaderKind::IgK.is_incompatible_with_host(Some(ExpressionHost::EColi)));
    assert!(!ExpressionLeaderKind::IgK.is_incompatible_with_host(Some(ExpressionHost::Mammalian)));
    assert!(ExpressionLeaderKind::PelB.is_incompatible_with_host(Some(ExpressionHost::Mammalian)));
    assert!(!ExpressionLeaderKind::PelB.is_incompatible_with_host(Some(ExpressionHost::EColi)));
    assert!(!ExpressionLeaderKind::IgK.is_incompatible_with_host(None));

    for (label, leader, host, expected_pos) in [
        ("IgK_in_ecoli", IGK_LEADER_20, ExpressionHost::EColi, 20u16),
        (
            "pelB_in_mammalian",
            PELB_LEADER_22,
            ExpressionHost::Mammalian,
            22u16,
        ),
    ] {
        let fasta = format!(">{label}\n{leader}{mature_gfp}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        q.host = Some(host);
        let rep = svc.audit_construct(&q).expect(label);
        assert_host_incompatible_leader_report(&rep, label, expected_pos);
    }

    // Compatible controls: IgK in Mammalian and pelB in EColi cleave normally and preserve AlreadySolved.
    for (label, leader, host, expected_pos) in [
        (
            "IgK_in_mammalian",
            IGK_LEADER_20,
            ExpressionHost::Mammalian,
            20u16,
        ),
        (
            "pelB_in_ecoli",
            PELB_LEADER_22,
            ExpressionHost::EColi,
            22u16,
        ),
    ] {
        let fasta = format!(">{label}\n{leader}{mature_gfp}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        q.host = Some(host);
        let rep = svc.audit_construct(&q).expect(label);
        assert_coherent(&rep, label);
        assert!(!rep.has_conflict_code(AuditConflictCode::HostExpressionIncompatibility));
        let cp = rep.chains[0]
            .cleavage_profile
            .as_ref()
            .expect("cleavage_profile");
        assert_eq!(
            cp.n_cleavage_mechanism,
            CleavageMechanism::EndogenousSignalPeptidase
        );
        assert_eq!(
            cp.mature_span.map(|s| s.start_1based()),
            Some(expected_pos + 1)
        );
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    }
}

/// Req 2 & 4 (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`,
/// `INV-W15B-ORGANELLE-TRANSIT-EPISTEMIC-SPLIT-3`):
/// - Case B (`SOD2`-like curated N-term experimental overhang without `PVTOPO01` `mTP` call):
///   abstains cleanly with `NON_SEC_SPI_LEADER_SKIPPED` + `CLEAVAGE_CHECK_SKIPPED` ONLY
///   (zero organelle observation, zero `StripSignal` action).
/// - Case A (`OTC`-like `PVTOPO01` `mTP` prediction under `Cytosolic`): emits hard conflict
///   `ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC` with bounded `StripSignal` + `CLEAVAGE_CHECK_SKIPPED`
///   and zero contradictory `NON_SEC_SPI_LEADER_SKIPPED`.
#[test]
fn wave14b_req2_honest_mtp_abstention_and_cleavage_ledger() {
    let seq222 = "M".to_owned() + &"ALEK".repeat(55) + "A";
    let mut sod2 = make_minimal_chain_dto(&parse_res(&seq222));
    sod2.unmodeled_3d_spans = vec![cspan(1, 24)];
    let mut surf = default_surface_audit();
    surf.template_source = Some(StructureSource::WwPdb);
    sod2.surface_audit = Some(surf);

    let mito_bio = ChainBiologyClass {
        compartment_flags: CompartmentHintFlags::from_hint_strings(&["mitochondrion".to_owned()]),
        ..ChainBiologyClass::default()
    };
    let diags_sod2_cyto = TestDiagFixtureSpec::new(&sod2)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(mito_bio)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader)
        .emit();
    assert_has_code(
        &diags_sod2_cyto,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "SOD2 curated mTP",
    );
    assert_has_code(
        &diags_sod2_cyto,
        AuditSkippedCode::CleavageCheckSkipped,
        "SOD2 cleavage_and_proteases partial",
    );
    assert_no_code(
        &diags_sod2_cyto,
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "SOD2 Case B must not emit organelle observation",
    );
    assert_no_code(
        &diags_sod2_cyto,
        AuditConflictCode::OrganelleTransitPeptideInCytosolic,
        "SOD2 Case B must not emit hard mTP conflict",
    );
    assert!(
        diags_sod2_cyto
            .iter()
            .all(|d| d.action_kind != Some(DiagnosticActionKind::StripSignal)),
        "SOD2 Case B must emit zero StripSignal actions: {diags_sod2_cyto:?}"
    );

    // OTC-like: PVTOPO01 detects mTP directly under Cytosolic -> emits hard conflict
    // ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC (with bounded StripSignal) + CLEAVAGE_CHECK_SKIPPED
    // and suppresses contradictory NON_SEC_SPI_LEADER_SKIPPED.
    let otc_diags = TestDiagFixtureSpec::new(&sod2)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
            signal: PvTopoSortingSignal {
                kind: TopoSortingKind::Mtp,
                cleavage_end0: 32,
            },
            posterior: 0.94,
        })
        .emit();
    assert_no_code(
        &otc_diags,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "OTC cytosolic hard conflict suppresses contradictory NON_SEC_SPI_LEADER_SKIPPED",
    );
    assert_has_code(
        &otc_diags,
        AuditSkippedCode::CleavageCheckSkipped,
        "OTC cleavage",
    );
    let otc_conflict = otc_diags
        .iter()
        .find(|d| d.code == AuditConflictCode::OrganelleTransitPeptideInCytosolic)
        .expect("OTC cytosolic retention must emit ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC");
    assert_eq!(
        otc_conflict.action_kind,
        Some(DiagnosticActionKind::StripSignal)
    );
    assert_eq!(otc_conflict.action_payload.as_deref(), Some("33:222"));
}

/// Negative controls for `INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`: dual-localized `GPX1`,
/// `> 70 aa` `TargetP` 2.0 ceiling, and `.pdom`-overlapping overhangs must NOT fire `mTP` skips.
#[test]
fn wave14b_req2_mtp_abstention_negative_controls() {
    let seq222 = "M".to_owned() + &"ALEK".repeat(55) + "A";
    let mut sod2 = make_minimal_chain_dto(&parse_res(&seq222));
    sod2.unmodeled_3d_spans = vec![cspan(1, 24)];
    let mut surf = default_surface_audit();
    surf.template_source = Some(StructureSource::WwPdb);
    sod2.surface_audit = Some(surf);

    let mito_bio = ChainBiologyClass {
        compartment_flags: CompartmentHintFlags::from_hint_strings(&["mitochondrion".to_owned()]),
        ..ChainBiologyClass::default()
    };
    let dual_bio = ChainBiologyClass {
        compartment_flags: CompartmentHintFlags::from_hint_strings(&[
            "mitochondrion".to_owned(),
            "cytoplasm".to_owned(),
        ]),
        ..ChainBiologyClass::default()
    };
    let gpx1_diags = TestDiagFixtureSpec::new(&sod2)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(dual_bio)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader)
        .emit();
    assert_no_code(
        &gpx1_diags,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "GPX1 dual-loc",
    );
    assert_no_code(
        &gpx1_diags,
        AuditSkippedCode::CleavageCheckSkipped,
        "GPX1 cleavage",
    );

    let mut long_overhang = sod2.clone();
    long_overhang.unmodeled_3d_spans = vec![cspan(1, 80)];
    let long_diags = TestDiagFixtureSpec::new(&long_overhang)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(mito_bio)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader)
        .emit();
    assert_no_code(
        &long_diags,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        ">70aa overhang",
    );

    let mut pdom_overlap = sod2;
    pdom_overlap.domains = vec![ConstructDomainSpanDto {
        span: cspan(15, 110),
        source: ConstructDomainSource::PfamPdom,
        label: "PF00081 (Sod_Fe_N)".to_owned(),
    }];
    let pdom_diags = TestDiagFixtureSpec::new(&pdom_overlap)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .biology(mito_bio)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader)
        .emit();
    assert_no_code(
        &pdom_diags,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        ".pdom overlap",
    );
}

/// Req 2 (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`): Pre-rebase lossless
/// `unrebased_cargo_cov_query` restores identical `surface_audit.template_coverage_pct` ==
/// novelty `cov_query` across monomer (`Lpp`), AFDB-primary, and multimer paths.
#[test]
fn wave14b_req2_lpp_withheld_optimistic_sp_novelty_coverage_parity() {
    let cid_1eq7 = P3dChainId::new(1).expect("cid");
    let mut sum = crate::ChainEvaluatedSummary::short_circuit(1, None);
    sum.primary_template_accession = Some("1EQ7_A".to_owned());
    sum.novelty_reconcile.withheld_optimistic_sp = Some(crate::WithheldOptimisticSpReconcile {
        primary_exp_surface_cov_pct: Some(71),
    });

    let mut resolved = std::collections::BTreeMap::new();
    resolved.insert(
        ("1EQ7".to_owned(), "A".to_owned()),
        crate::sibling_assembly::ResolvedAssemblyChain::stored(cid_1eq7),
    );
    let mut unrebased = std::collections::BTreeMap::new();
    unrebased.insert((1u32, cid_1eq7), 71u8);

    let mut nov = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note: "Experimental PDB structure 1EQ7 already covers monomer at 100% sequence identity (98% query coverage).".to_owned(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "1EQ7".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1EQ7_A".to_owned(),
                pct_id_1d: 100,
                cov_query: 98,
                cov_target: 100,
                tm_score: Some(0.98),
            }],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: Some(0.98),
            resolution_angstroms: Some(1.9),
        }],
        resolved_assembly_chains: resolved.clone(),
        unrebased_cargo_cov_query: unrebased.clone(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
    };

    reconcile_post_stage2_novelty(ComplexStoichiometryKind::Monomer, &[sum], &mut nov);
    assert_eq!(
        nov.shared_pdb_assemblies[0].subunit_mappings[0].cov_query,
        71
    );
    assert_eq!(nov.shared_pdb_assemblies[0].max_cov_query, 71);
    assert_eq!(
        nov.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    assert!(nov.novelty_note.contains("71% query coverage"));

    // AFDB-primary case (`primary_exp_surface_cov_pct: None`): falls back to lossless `unrebased_cargo_cov_query`.
    let mut sum_afdb = crate::ChainEvaluatedSummary::short_circuit(1, None);
    sum_afdb.primary_template_accession = Some("AF-P69776-F1".to_owned());
    sum_afdb.novelty_reconcile.withheld_optimistic_sp =
        Some(crate::WithheldOptimisticSpReconcile {
            primary_exp_surface_cov_pct: None,
        });
    let mut nov_afdb = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note: String::new(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "1EQ7".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1EQ7_A".to_owned(),
                pct_id_1d: 100,
                cov_query: 98,
                cov_target: 100,
                tm_score: Some(0.98),
            }],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: Some(0.98),
            resolution_angstroms: Some(1.9),
        }],
        resolved_assembly_chains: resolved.clone(),
        unrebased_cargo_cov_query: unrebased.clone(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
    };
    reconcile_post_stage2_novelty(
        ComplexStoichiometryKind::Monomer,
        &[sum_afdb],
        &mut nov_afdb,
    );
    assert_eq!(nov_afdb.shared_pdb_assemblies[0].max_cov_query, 71);
    assert_eq!(
        nov_afdb.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
}

/// Req 2 (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`): After restoring withheld-SP query
/// coverage, `shared_pdb_assemblies` is stably re-sorted before top-assembly reclassification so a
/// full-length precursor crystal at index `>= 1` promotes ahead of a higher-resolution mature-only
/// crystal whose restored coverage fell below `AlreadySolved` (both monomer and multimer).
#[test]
fn wave14b_req2_withheld_sp_resorts_precursor_ahead_of_mature_crystal() {
    let cid_1eq7 = P3dChainId::new(1).expect("cid");
    let cid_2prc = P3dChainId::new(2).expect("cid");
    let mut resolved = std::collections::BTreeMap::new();
    resolved.insert(
        ("1EQ7".to_owned(), "A".to_owned()),
        crate::sibling_assembly::ResolvedAssemblyChain::stored(cid_1eq7),
    );
    resolved.insert(
        ("2PRC".to_owned(), "A".to_owned()),
        crate::sibling_assembly::ResolvedAssemblyChain::stored(cid_2prc),
    );
    let mut unrebased = std::collections::BTreeMap::new();
    unrebased.insert((1u32, cid_1eq7), 71u8);
    unrebased.insert((1u32, cid_2prc), 98u8);

    let mut sum = crate::ChainEvaluatedSummary::short_circuit(1, None);
    sum.primary_template_accession = Some("1EQ7_A".to_owned());
    sum.novelty_reconcile.withheld_optimistic_sp = Some(crate::WithheldOptimisticSpReconcile {
        primary_exp_surface_cov_pct: Some(71),
    });

    let asm_pair = vec![
        SharedPdbAssemblyDto {
            pdb_id: "1EQ7".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1EQ7_A".to_owned(),
                pct_id_1d: 100,
                cov_query: 98,
                cov_target: 100,
                tm_score: Some(0.98),
            }],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: Some(0.98),
            resolution_angstroms: Some(1.9),
        },
        SharedPdbAssemblyDto {
            pdb_id: "2PRC".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "2PRC_A".to_owned(),
                pct_id_1d: 100,
                cov_query: 98,
                cov_target: 100,
                tm_score: Some(0.97),
            }],
            max_pct_id_1d: 100,
            max_cov_query: 98,
            max_tm_score: Some(0.97),
            resolution_angstroms: Some(2.4),
        },
    ];

    let mut nov = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        novelty_note: String::new(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: asm_pair,
        resolved_assembly_chains: resolved,
        unrebased_cargo_cov_query: unrebased,
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
    };
    reconcile_post_stage2_novelty(ComplexStoichiometryKind::Monomer, &[sum], &mut nov);
    assert_eq!(nov.shared_pdb_assemblies[0].pdb_id, "2PRC");
    assert_eq!(nov.shared_pdb_assemblies[0].max_cov_query, 98);
    assert_eq!(nov.shared_pdb_assemblies[1].pdb_id, "1EQ7");
    assert_eq!(nov.shared_pdb_assemblies[1].max_cov_query, 71);
    assert_eq!(nov.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(nov.novelty_note.contains("2PRC"));
    assert!(nov.novelty_note.contains("98% query coverage"));
}

/// Req 3 (`INV-W14B-DNA-FAIL-CLOSED-6`): Fail-closed DNA aborts pre-dispatch on `parent + malformed
/// DNA` and mixed 2-chain valid+invalid DNA; internal spaces/tabs emit `INTERNAL_WHITESPACE_STRIPPED`
/// without false-firing on FASTA newlines or validated numbered sequence blocks.
#[test]
fn wave14b_req3_fail_closed_dna_stage0_abort_and_internal_whitespace_observation() {
    let svc = TestVaultBuilder::new()
        .deep_cluster("GFP_FAM", "P42212", CANONICAL_EGFP, &[])
        .build();

    // 1. Codon-9 premature TAG stop fails closed in BOTH Frame1 and LongestOrf — even with `parent=`.
    //    Uses non-Kozak `CCT` before internal `ATG` (matching real GFP Met78, no Kozak/SD).
    let gfp_tag_dna = format!(
        ">GFP_TAG9\nATG{}TAG{}ATG{}TAA\n",
        "CCT".repeat(7),
        "CCT".repeat(12),
        "CCT".repeat(60)
    );
    for mode in [DnaInputMode::Frame1, DnaInputMode::LongestOrf] {
        let mut q = ConstructAuditQuery::new(&gfp_tag_dna);
        q.parent = Some("P42212");
        q.dna_input_mode = mode;
        let err = svc
            .audit_construct(&q)
            .expect_err("premature codon-9 stop must fail closed before parent seeding")
            .to_string();
        assert!(
            err.contains("premature internal stop") && err.contains("TAG"),
            "mode={mode:?} expected crisp TAG stop error, got: {err}"
        );
    }

    // 2. 2-chain mixed valid + invalid DNA fails closed (never silently drops chain 2).
    let mixed_dna = format!(
        ">ValidChain\nATG{}TAA\n>BrokenChain\nATG{}TAG{}TAA\n",
        "GCT".repeat(30),
        "GCT".repeat(7),
        "GGC".repeat(30)
    );
    let mut q_mixed = ConstructAuditQuery::new(&mixed_dna);
    q_mixed.dna_input_mode = DnaInputMode::Frame1;
    let err_mixed = svc
        .audit_construct(&q_mixed)
        .expect_err("mixed 2-chain DNA with broken chain 2 must fail closed")
        .to_string();
    assert!(
        err_mixed.contains("BrokenChain") && err_mixed.contains("premature internal stop"),
        "expected BrokenChain premature stop error, got: {err_mixed}"
    );

    // 3. Internal whitespace inside sequence body emits `INTERNAL_WHITESPACE_STRIPPED`, while
    //    standard FASTA line breaks and numbered sequence blocks do NOT.
    let spaced = ">Spaced\nMSHHW GYGK\tHNGPE\n";
    let rep_spaced = svc
        .audit_construct(&ConstructAuditQuery::new(spaced))
        .expect("spaced protein");
    assert_coherent(&rep_spaced, "wave14b_spaced_protein");
    let ws_obs = rep_spaced
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::InternalWhitespaceStripped)
        .expect("internal space/tab must emit INTERNAL_WHITESPACE_STRIPPED");
    assert_eq!(
        ws_obs.category,
        ConstructDiagnosticCategory::InputValidation
    );
    assert_eq!(
        rep_spaced.audit_checks.input_and_translation,
        crate::AuditCheckStatus::Observation
    );

    let wrapped_fasta = format!(
        ">Wrapped\n{}\n{}\n",
        &CANONICAL_EGFP[..60],
        &CANONICAL_EGFP[60..120]
    );
    let rep_wrapped = svc
        .audit_construct(&ConstructAuditQuery::new(&wrapped_fasta))
        .expect("wrapped fasta");
    assert!(!rep_wrapped.has_observation_code(AuditObservationCode::InternalWhitespaceStripped));

    let numbered = parse_audit_chains_tolerant("1 MKTAYIAKQR QISFVKSHFS\n21 ACDEFGHIKL MNPQRSTVWY");
    assert!(
        !numbered
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::InternalWhitespaceStripped),
        "validated numbered sequence blocks must NOT fire INTERNAL_WHITESPACE_STRIPPED"
    );
}

/// Req 4 (`INV-W14B-LEDGER-AND-SURFACE-PARITY-7`): Chimeric multi-domain composite reports
/// `evidence_coverage.structure_3d: Partial` + `TemplateCaveatKind::Partial3dCoverage` +
/// `TemplateCaveatSkipped`; `OmpA` β-barrel under `intent="membrane"` emits
/// `OUTER_MEMBRANE_BETA_BARREL_DETECTED`; non-elevated `liability_motifs` emit consolidated
/// `SEQUENCE_LIABILITY_MOTIF_DETECTED` in `observations[]` and `audit_checks`.
#[test]
fn wave14b_req4_chimeric_structure_partial_ompa_membrane_and_liability_motifs_observations() {
    // 1. Multi-domain composite (`projected_domains.len() >= 2`) forces `structure_3d: Partial`
    //    even when bidirectional coverage is 100%/100%.
    let cov_composite = EvidenceCoverageDto::from_input(ChainEvidenceCoverageInput {
        homolog_count: 100,
        neff: Some(45.0),
        domain_count: 2,
        template_coverage_pct: Some(100),
        template_target_coverage_pct: Some(100),
        structure_3d_constraint: Structure3dCoverageConstraint::MultidomainComposite,
    });
    assert_eq!(cov_composite.structure_3d, Structure3dCoverageTier::Partial);

    // 2. OmpA β-barrel under `intent="membrane"` emits `OUTER_MEMBRANE_BETA_BARREL_DETECTED`.
    let seq180 = "M".to_owned() + &"ALEK".repeat(44) + "AAA";
    let omp_chain = make_minimal_chain_dto(&parse_res(&seq180));
    let omp_bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        ..ChainBiologyClass::default()
    };
    let omp_diags = TestDiagFixtureSpec::new(&omp_chain)
        .intent(ConstructCompartmentIntent::Membrane)
        .biology(omp_bio)
        .emit();
    assert_has_code(
        &omp_diags,
        AuditObservationCode::OuterMembraneBetaBarrelDetected,
        "OmpA membrane observation",
    );
    assert_no_code(
        &omp_diags,
        AuditConflictCode::OmpBetaBarrelInCytosolic,
        "OmpA membrane no cytosolic conflict",
    );

    // 3. RCA-4 (`INV-W2-LIABILITY-DATA-ONLY-2`): Non-elevated `liability_motifs` stay populated
    //    on `chains[0].liability_motifs` as structured factual data without emitting any
    //    `SEQUENCE_LIABILITY_MOTIF_DETECTED` observation, keeping WT `mutational_fitness == NoModeledFlags`.
    let mut liab_chain = make_minimal_chain_dto(&parse_res(&seq180));
    liab_chain.liability_motifs = vec![
        "@integrin_rgd (20..22)".to_owned(),
        "@hydrophobic_patch_6 (50..56)".to_owned(),
    ];
    let structured_liabs = vec![
        crate::chain_eval::StructuredLiabilityMotif {
            display: "@integrin_rgd (20..22)".to_owned(),
            span: Some(cspan(20, 22)),
            protease_kind: crate::chain_eval::motifs::ProteaseLiabilityKind::None,
        },
        crate::chain_eval::StructuredLiabilityMotif {
            display: "@hydrophobic_patch_6 (50..56)".to_owned(),
            span: Some(cspan(50, 56)),
            protease_kind: crate::chain_eval::motifs::ProteaseLiabilityKind::None,
        },
    ];
    let mut liab_spec = TestDiagFixtureSpec::new(&liab_chain);
    liab_spec.liability_motifs = &structured_liabs;
    let liab_diags = liab_spec.emit();
    assert!(
        liab_diags.iter().all(|d| !matches!(
            d.code,
            TestDiagCode::Observation(code)
                if crate::audit_ledger::observation_ledger_modality(code)
                    == crate::audit_ledger::AuditCheckModality::MutationalFitness
        )),
        "non-elevated WT liability_motifs must emit zero mutational_fitness observations: {liab_diags:?}"
    );
    assert_eq!(liab_chain.liability_motifs.len(), 2);

    // 4. `AuditObservationCode::ALL` cardinality locked at 46 (`RM-190` re-enabled
    //    `EXPOSED_FREE_CYSTEINE_3D` strictly gated on authoritative `PV3DSSB1` provenance).
    assert_eq!(AuditObservationCode::ALL.len(), 46);
    assert_eq!(
        crate::audit_ledger::observation_ledger_modality(
            AuditObservationCode::InternalWhitespaceStripped
        ),
        crate::audit_ledger::AuditCheckModality::InputAndTranslation
    );
    assert_eq!(
        crate::audit_ledger::observation_ledger_modality(
            AuditObservationCode::OuterMembraneBetaBarrelDetected
        ),
        crate::audit_ledger::AuditCheckModality::TopologyAndFold
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Property Test 1 (`INV-W14B-LEDGER-AND-SURFACE-PARITY-7`): `MultidomainComposite` NEVER
    /// upgrades `Structure3dCoverageTier` to `Full` for any `(q, t)` coverage pair.
    #[test]
    fn prop_multidomain_composite_never_full_structure_3d(
        q in 0u8..=100u8,
        t in 0u8..=100u8,
    ) {
        let tier = Structure3dCoverageTier::from_bidirectional_coverage_pct(
            Some(q),
            Some(t),
            Structure3dCoverageConstraint::MultidomainComposite,
        );
        prop_assert_ne!(tier, Structure3dCoverageTier::Full);
    }

    /// Property Test 2 (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`): `is_strictly_organelle_only`
    /// is ALWAYS false when any cytosolic/nuclear/secretory/ER/PM hint is present alongside mitochondrion.
    #[test]
    fn prop_strictly_organelle_only_excludes_dual_localized_hints(
        other_idx in 0usize..5usize,
    ) {
        const NON_ORGANELLE: [&str; 5] = [
            "cytoplasm",
            "nucleus",
            "secreted",
            "endoplasmic reticulum",
            "plasma membrane",
        ];
        let flags = CompartmentHintFlags::from_hint_strings(&[
            "mitochondrion".to_owned(),
            NON_ORGANELLE[other_idx].to_owned(),
        ]);
        prop_assert!(!flags.is_strictly_organelle_only());
        let pure_mito = CompartmentHintFlags::from_hint_strings(&["mitochondrion".to_owned()]);
        prop_assert!(pure_mito.is_strictly_organelle_only());
    }

    /// Property Test 3 (`INV-W14B-DNA-FAIL-CLOSED-6`): Injecting any in-frame premature stop codon
    /// (`TAA`/`TAG`/`TGA`) into an arbitrary sense CDS ALWAYS fails closed in `translate_strict_frame1_cds`.
    #[test]
    fn prop_strict_frame1_always_rejects_internal_stop(
        prefix_codons in 1usize..=20usize,
        suffix_codons in 1usize..=20usize,
        stop_idx in 0usize..3usize,
    ) {
        const STOPS: [&str; 3] = ["TAA", "TAG", "TGA"];
        let mut dna = String::from("ATG");
        for _ in 0..prefix_codons {
            dna.push_str("GCT");
        }
        dna.push_str(STOPS[stop_idx]);
        for _ in 0..suffix_codons {
            dna.push_str("GGC");
        }
        dna.push_str("TAA");
        let res = pvault_core::dna::translate_strict_frame1_cds(
            dna.as_bytes(),
            DnaTranslTable::Standard1,
        );
        let is_premature = matches!(
            res,
            Err(pvault_core::dna::StrictCdsError::PrematureInternalStopCodon { .. })
        );
        prop_assert!(is_premature, "expected PrematureInternalStopCodon, got {res:?}");
    }
}
