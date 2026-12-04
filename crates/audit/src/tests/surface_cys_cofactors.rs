//! Domain 4: 3D Surface, HSE/SAP, Disulfides, Secreted-Monomer Cys (RW-1) & Cofactors/Metals (RW-3/RW-7) Tests.

use super::super::*;
use super::fixtures::{
    CAMELID_VHH, CANONICAL_GST, CANONICAL_MBP, KRAS_188, LigandContactSpec, TRASTUZUMAB_VH,
    TRASTUZUMAB_VL, TestBackboneGeometry, TestDiagFixtureSpec, TestP3dChainSpec,
    TestP3dChainSpecExt, TestVaultHandle, assert_coherent, assert_has_code, assert_has_code_sev,
    assert_has_code_str, assert_has_issue, assert_no_code, assert_no_code_str, assert_no_issue,
    audit_fasta, audit_with_intent, build_partial_domain_rescue_fixture,
    build_polymorphic_audit_test_service, build_service_in_dir, build_synthetic_precomputed_3d,
    build_test_chain_diagnostics, build_test_chain_diagnostics_with_motifs,
    build_wave6_p3d_vault_chain, classify_disulfide_pair, compact_globular_torsion_angles, cpos,
    cspan, dag1_human_residues, default_motif_ctx, default_stub_chain, default_surface_audit,
    empty_crop_dto, evaluate_mature_buffer_and_boundary_caps, find_code, has_code, has_code_sev,
    has_issue_sev, make_assembly_meta as asm_meta, make_biomt_op, make_lig_contact,
    make_minimal_chain_dto, make_minimal_report, make_pdb_hit, make_unconserved_cys_clade,
    mk_pfam_domain_span as mk_domain, mutate_ascii, open_sto_p3d_vault_unwarmed, open_sto_vault,
    parse_res, place_atom_with_cb, run_4layer_confirmed_3d_idr_for_test,
    scan_and_partition_chain_motifs, shift_atoms, summary_from_test_chain,
    synthesize_chain_variant_panel, synthesize_compact_core_with_extended_tails,
    synthesize_compact_globular_backbone, topo_span, validate_holo_chain_cofactors,
    validate_holo_chain_cofactors_with_gsh_guard, write_p3d_vault_with_ligands,
    write_stockholm_pvault,
};
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::holo_propagate::{
    CanonicalCofactorGroup, CanonicalDomainSpan, ConsensusCofactorKey, SpanHoloConsensus,
    is_crystallographic_buffer_sugar,
};
use crate::chain_eval::{
    ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass, CladeEvalOutcome,
    ComplexStoichiometryKind, ContextualMotifContext, DomainCompleteness, EvaluatedChainKind,
    FitnessEvalOutcome, IgBiologyClass, InterchainDisulfideCoverage, LinkerEvalOutcome,
    MonomericSecretedCysGuardReason, NglycSiteRole, ReferenceAnchor, RescueTrackOutcome,
    ResolvedSignalPeptide, SurfaceCysEval, SurfaceCysEvalContext, Type1SecretedOrientationInput,
    UnmodeledSecretedCysGuard, apply_pure_antibody_substrate_gate,
    apply_secreted_type1_cterm_tm_orientation, partition_chain_motifs,
};
use crate::linkers_orthologs::{
    IgClassifyInput, LabeledDomainSpan, PdomFamilySummary, classify_ig_biology_class,
};
use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use crate::rescue::protect_camelid_vhh_fr2_hallmark_priors;
use crate::structural_model::ChainStructuralModel;
use crate::surface_and_rescue::{
    MsaAtomConservationCtx, PutativeConservedDisulfidePair, PutativeLowResDisulfideInput,
    Tm3dRefutationOutcome, any_atom_is_covalent_sg_disulfide, build_spine_crop_with_3d_tm_guard,
    detect_putative_lowres_conserved_disulfides, project_msa_cys_his_freq_to_atoms,
};
use crate::tests::fixtures::{
    Chain3dSurfaceAndContacts, RescueEval3dContext, evaluate_standalone_3d_rescue_without_cluster,
};
use crate::variants::VariantProtectedCys;
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun, synthesize_ideal_backbone};
use pvault_3d::{CysRedoxState, DisulfideCysPairDto, ExposedFreeCysDto, ResidueSpatialHotspot};
use pvault_core::biophysics::{
    BayesianDecisionTier, BiophysicsSummaryDto, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent as Intent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity as Sev, ConstructPreFlightStatus, DecisionCostProfile,
    EvidenceTermKind, ExpressionHost, IsoelectricBufferAuditDto, LoopEvidenceInput,
    MembraneNTermTopology, SignalPeptideOverride, TailAnchoredPrior, Tm3dSlabEvidence,
    TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext, TmTopologyFusionInput,
    TopologySpanKind, compute_soluble_core_crop, evaluate_cleavage_and_mature_profile,
    evaluate_cleavage_and_mature_profile_with_options, fuse_tm_helix_and_loop_sidedness,
};
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CanonicalSpan0,
    CentroidCol0, CentroidCol1, ClusterId, CofactorCode, ConstructPos1, ConstructSpan1, FrameMask,
    FrameMaskRef, LogoResidueCount, ModelAtomSpan1, P3D_NO_ASSEMBLY_ENTRY, P3dChainId,
    PolypeptideSlice, Pos1, RawAssemblyOp, RawChainAssemblyMeta, RawP3dChainEntry, Residue,
    SequenceTermini, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::{
    CladeConservationProfile, ClusterSelector, ColumnConservationStats, FoldabilityTier,
    VaultReader, ViolationSeverityTier,
};
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::template_resolver::{
    SeqHashProbePolicy, UniqueSeqCandidateBuffer,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, P3dSourceFilter,
    P3dStructuralSearchHitDto, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

// --- Cofactor SSOT, PV3DCOF2 & Post-3D Redox ---

fn build_clustered_holo_p3d_chain(
    acc: &str,
    seq: &str,
    cofactors: Vec<CofactorCode>,
    contacts: Vec<u16>,
    clustered_sites: &[(usize, [f32; 3])],
) -> P3dChainInput {
    let res = parse_res(seq);
    let mut atoms = synthesize_compact_core_with_extended_tails(&res, 0, res.len());
    for &(idx, [x, y, z]) in clustered_sites {
        let b = &mut atoms[idx];
        (b.n, b.ca, b.c, b.o) = (
            [x - 1.4, y, z],
            [x, y, z],
            [x + 1.4, y, z],
            [x + 1.4, y + 1.2, z],
        );
    }
    TestP3dChainSpec::new(acc, seq)
        .secondary(acc)
        .no_resolution()
        .quality(88)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .cofactors(cofactors, contacts)
        .build()
}

fn build_service_with_pv3dcof2(
    sto: &str,
    chains: Vec<(
        P3dChainInput,
        Vec<pvault_core::types::P3dLigandContactInput>,
    )>,
) -> TestVaultHandle {
    let tmp = tempfile::tempdir().expect("tempdir");
    let r = write_stockholm_pvault(tmp.path(), "cof2", sto).expect("write pv");
    let p3d = write_p3d_vault_with_ligands(tmp.path(), "cof2", chains).expect("write p3d");
    TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(r).with_structure_vault(p3d),
    }
}

fn mk_lig_contact(
    code: &[u8],
    donors: (u8, u8, u8),
    dist_tenth_a: u8,
    flags: u16,
    contacts: Vec<u16>,
) -> pvault_core::types::P3dLigandContactInput {
    make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(code),
        donor_atom_count: donors.0,
        cys_donors: donors.1,
        his_asp_glu_donors: donors.2,
        min_dist_tenth_a: dist_tenth_a,
        flags,
        contact_positions: contacts,
    })
}

#[test]
fn rw5_unvetted_raw_p3d_contacts_never_leak_and_remote_unanchored_caps_at_info() {
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID RemoteFam\n#=GF AC PF99201.1\n");
    for idx in 0..6usize {
        let _ = writeln!(sto, "REM_{idx:02}/1-60 {base}");
    }
    sto.push_str("//\n");

    let (_, mut chain) = build_wave6_p3d_vault_chain("REM_00", base, 1..=60, (0, 60));
    chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"EDO")];
    chain.cofactor_contact_positions = vec![10, 11, 12, 13, 14, 15];
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![chain]);

    let mut q_bytes = base.as_bytes().to_vec();
    q_bytes[10..13].copy_from_slice(b"WWW");
    q_bytes.drain(25..28);
    let query_seq = String::from_utf8(q_bytes).expect("utf8");
    let rep = audit_fasta(&svc, &format!(">DENOVO_3HB\n{query_seq}"));

    assert!(rep.chains[0].cofactors.is_empty());
    assert!(
        rep.chains[0]
            .violations
            .iter()
            .all(|v| !v.in_cofactor_contact),
        "EDO no leak"
    );
    assert_no_issue(
        &rep,
        AuditIssueCode::UltraconservedViolation,
        "remote unanchored",
    );
    assert!(!has_issue_sev(
        &rep.issues,
        AuditIssueCode::ConservedColumnViolation,
        AuditIssueSeverity::Warning
    ));
    assert_coherent(&rep, "rw5_unvetted_raw");
}

#[test]
fn rw2_pocket_deletion_preserves_in_cofactor_contact_via_vetted_primary_atom_contacts() {
    let mut base_bytes = *b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    for idx in [10, 14, 26, 30] {
        base_bytes[idx] = b'H';
    }
    let base = std::str::from_utf8(&base_bytes).expect("ascii");
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID ZnPocketDel\n#=GF AC PF99202.1\n");
    let alt_flank = *b"AVLIMFWPSTNQYKRDE";
    for row in 0..40usize {
        let mut s = base_bytes;
        if row > 0 {
            for col in [
                2usize, 4, 6, 8, 18, 20, 22, 24, 36, 38, 40, 42, 46, 48, 52, 54,
            ] {
                s[col] = alt_flank[(row + col) % alt_flank.len()];
            }
        }
        if (34..40).contains(&row) {
            s[14] = b'D';
        }
        let _ = writeln!(
            sto,
            "ZND_{row:02}/1-60 {}",
            std::str::from_utf8(&s).expect("ascii")
        );
    }
    sto.push_str("//\n");

    let chain = build_clustered_holo_p3d_chain(
        "ZND_00",
        base,
        vec![CofactorCode::from_ascii_const(b"ZN")],
        vec![10, 14, 26, 30],
        &[
            (10, [-2.5, 0.0, 0.0]),
            (14, [2.5, 0.0, 0.0]),
            (26, [0.0, -2.5, 0.0]),
            (30, [0.0, 2.5, 0.0]),
        ],
    );
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![chain]);
    let fasta = format!(">DEL_H15\n{}{}", &base[..14], &base[15..]);
    let mut q = ConstructAuditQuery::new(&fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("audit pocket del");

    assert!(
        !rep.chains[0].cofactors.is_empty(),
        "3 remaining His keep ZN vetted"
    );
    let col14_1b = CentroidCol0::new(14).expect("c14").to_1based();
    let v = rep.chains[0]
        .violations
        .iter()
        .find(|v| v.centroid_col_1based == col14_1b)
        .expect("col 14 violation");
    assert!(
        v.in_cofactor_contact,
        "deleted pocket col 14 retains in_cofactor_contact"
    );
    assert_eq!(v.severity_tier, ViolationSeverityTier::UltraconservedError);
    assert_coherent(&rep, "rw2_pocket_del");
}

#[test]
fn rw17_post_3d_redox_reconciliation_disulfide_over_16_metal_bifurcated_and_secondary_free() {
    use super::super::chain_eval::{PrecomputedChainSpine, StructuredLiabilityMotif};

    let mut seq = vec![Residue::A; 80];
    for idx in [10, 13, 60, 63] {
        seq[idx] = Residue::C;
    }
    let poly = PolypeptideSlice::full_length(&seq);
    let hits = pvault_query::prosite::scan_sequence_motifs(poly, None, false);
    let run = |occ: &[ConstructPos1]| {
        let ctx = ContextualMotifContext {
            redox_occupied_cys_1based: occ,
            ..default_motif_ctx(poly, Intent::Cytosolic)
        };
        partition_chain_motifs(&hits, &ctx)
    };

    let occ_first = [cpos(11), cpos(14)];
    let out_first = run(&occ_first);
    let dithiol: Vec<_> = out_first
        .liability_motifs
        .iter()
        .filter(|m| m.is_free_dithiol_cx2c())
        .collect();
    assert_eq!(dithiol.len(), 1);
    assert_eq!(dithiol[0].span, Some(cspan(61, 64)));

    let out_both = run(&[cpos(11), cpos(14), cpos(61), cpos(64)]);
    assert!(
        !out_both
            .liability_motifs
            .iter()
            .any(StructuredLiabilityMotif::is_free_dithiol_cx2c)
    );

    let out_half = run(&[cpos(11)]);
    assert!(
        out_half
            .liability_motifs
            .iter()
            .any(|m| m.is_free_dithiol_cx2c() && m.span == Some(cspan(11, 14)))
    );

    let mut spine = PrecomputedChainSpine::empty_short_circuit(80);
    spine.propagated_metal_cys_construct_indices = vec![10, 13];
    let (mut ss, mut collected) = (Vec::new(), Vec::new());
    super::super::surface_and_rescue::collect_spine_disulfide_and_redox_cys(
        &spine,
        true,
        &mut ss,
        &mut collected,
    );
    collected.sort_unstable();
    collected.dedup();
    assert_eq!(collected, occ_first);
}

#[test]
fn direct_primary_heme_and_mn_retain_metal_masking_and_inhibitor_stays_isolated() {
    use super::super::surface_and_rescue::{PrecomputedChainSpineCore, SpineCoreBuildSpec};

    let mut seq = vec![Residue::A; 45];
    (seq[10], seq[13], seq[14]) = (Residue::C, Residue::C, Residue::H);
    let seq_str: String = seq.iter().map(|r| char::from(r.to_ascii_upper())).collect();
    let hem_chain = build_clustered_holo_p3d_chain(
        "HEM_01",
        &seq_str,
        vec![CofactorCode::from_ascii_const(b"HEM")],
        vec![10, 13, 14],
        &[
            (10, [0.0, 0.0, 0.0]),
            (13, [3.8, 0.0, 0.0]),
            (14, [1.9, 3.2, 0.0]),
        ],
    );
    let sto =
        format!("# STOCKHOLM 1.0\n#=GF ID HemFam\n#=GF AC PF99203.1\nHEM_01/1-45 {seq_str}\n//\n");
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![hem_chain]);
    let mut p3d = svc
        .resolve_precomputed_cluster_3d(ClusterId::ZERO)
        .expect("hem p3d");

    let build_core = |p: &PrecomputedCluster3d| {
        let holo = validate_holo_chain_cofactors(p, &seq, false);
        let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice: PolypeptideSlice::full_length(&seq),
            pre_resolved_3d: Some(p),
            afdb_disorder_track: None,
            sp_override: SignalPeptideOverride::Predicted,
            propagated_metal_cys_construct_indices: &[],
            vetted_cofactor_contacts: holo.vetted_construct_contacts.as_ref(),
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        (holo, core)
    };

    let (holo, core) = build_core(&p3d);
    assert!(
        holo.direct_primary_verified_cofactors
            .contains(&CofactorCode::from_ascii_const(b"HEM"))
    );
    assert!(!holo.vetted_primary_atom_contacts.as_ref().is_empty());
    assert!(
        core.motif_metal_ligand_mask[10] || core.motif_metal_ligand_mask[13],
        "HEM masks Cys"
    );

    p3d.resolved_3d.bound_cofactors = vec![CofactorCode::from_ascii_const(b"ATP")];
    let (_, core_atp) = build_core(&p3d);
    assert!(
        !core_atp.motif_metal_ligand_mask[10] && !core_atp.motif_metal_ligand_mask[13],
        "ATP no metal mask"
    );
}

#[test]
fn rw1_end_to_end_audit_dms_excludes_locked_columns_and_passes_coherence() {
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let alt_aas = *b"VLISTNQKREDF";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DmsLockFam\n#=GF AC PF99204.1\n");
    for row in 0..32usize {
        let mut s = base.as_bytes().to_vec();
        for col in 10..20usize {
            s[col] = alt_aas[(row + col) % alt_aas.len()];
        }
        let _ = writeln!(
            sto,
            "DMS_{row:02}/1-40 {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let fasta = format!(">WT_DMS\n{base}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.dms_span = Some(cspan(6, 15));
    let rep = svc.audit_construct(&q).expect("audit dms");
    let dms = rep.dms_window.as_ref().expect("dms_window");
    assert_eq!(
        (dms.locked_columns_count, dms.mutable_columns_count),
        (5, 5)
    );
    assert!(!dms.top_single_mutants.is_empty());
    assert!(
        dms.top_single_mutants
            .iter()
            .all(|m| !m.ultraconserved && m.construct_pos.is_some_and(|p| p.get() >= 11))
    );
    assert_coherent(&rep, "rw1_dms");

    let fasta_locked = format!(">WT_DMS_LOCKED\n{base}");
    let mut q_locked = ConstructAuditQuery::new(&fasta_locked);
    q_locked.dms_span = Some(cspan(1, 5));
    let rep_locked = svc.audit_construct(&q_locked).expect("audit dms locked");
    let dms_locked = rep_locked.dms_window.as_ref().expect("dms locked");
    assert_eq!(
        (
            dms_locked.locked_columns_count,
            dms_locked.mutable_columns_count
        ),
        (5, 0)
    );
    assert!(dms_locked.top_single_mutants.is_empty() && dms_locked.top_double_mutants.is_empty());
    assert_coherent(&rep_locked, "rw1_dms_locked");
}

#[test]
fn pv3dcof2_cah2_separates_zn_and_b22_binding_spans_and_rejects_abl1_crystal_salt_zn() {
    use pvault_core::types::LIGAND_FLAG_COORD_VALENCE_VERIFIED;

    let mut base_bytes = *b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    for idx in [20, 24, 30] {
        base_bytes[idx] = b'H';
    }
    let seq = std::str::from_utf8(&base_bytes).expect("ascii");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Cah2Test\nCAH2_01/1-60 {seq}\n//\n");
    let chain = build_clustered_holo_p3d_chain(
        "CAH2_01",
        seq,
        vec![
            CofactorCode::from_ascii_const(b"B22"),
            CofactorCode::from_ascii_const(b"ZN"),
        ],
        vec![4, 20, 22, 24, 30, 32],
        &[
            (4, [0.5, 0.0, 0.0]),
            (20, [0.0, 0.0, 0.0]),
            (22, [1.5, 0.5, 0.0]),
            (24, [2.5, 0.0, 0.0]),
            (30, [1.2, 2.2, 0.0]),
            (32, [2.0, 1.5, 0.0]),
        ],
    );
    let ligs = vec![
        mk_lig_contact(b"B22", (4, 0, 1), 25, 0, vec![4, 22, 32]),
        mk_lig_contact(
            b"ZN",
            (3, 0, 3),
            20,
            LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            vec![20, 24, 30],
        ),
    ];
    let svc = build_service_with_pv3dcof2(&sto, vec![(chain.clone(), ligs)]);
    let rep = audit_fasta(&svc, &format!(">CAH2\n{seq}"));
    let zn = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "ZN")
        .expect("ZN");
    let b22 = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "B22")
        .expect("B22");
    assert_eq!(zn.binding_span, Some(cspan(21, 31)));
    assert_eq!(b22.binding_span, Some(cspan(5, 33)));
    assert_ne!(zn.binding_span, b22.binding_span);

    let salt_ligs = vec![mk_lig_contact(b"ZN", (2, 0, 1), 24, 0, vec![20, 24, 30])];
    let svc_salt = build_service_with_pv3dcof2(&sto, vec![(chain, salt_ligs)]);
    let rep_salt = audit_fasta(&svc_salt, &format!(">ABL1_SALT\n{seq}"));
    assert!(
        !rep_salt.chains[0].cofactors.iter().any(|c| c.label == "ZN"),
        "salt ZN rejected"
    );
}

#[test]
fn pv3dcof2_excised_domain_slice_rejects_out_of_slice_ligand_and_domain_map_no_underflow() {
    use crate::structural_model::DomainResidueMap;

    let map = DomainResidueMap::contiguous(20, 60);
    for (q0, exp) in [
        (5, None),
        (19, None),
        (20, Some(0)),
        (59, Some(39)),
        (60, None),
    ] {
        assert_eq!(map.construct0_to_local(q0), exp);
    }

    let n_dom = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let c_dom = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGST";
    let full = format!("{n_dom}{c_dom}");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID ExcisedDom\nDOM_01/1-120 {full}\n//\n");
    let chain = build_clustered_holo_p3d_chain(
        "DOM_01",
        &full,
        vec![CofactorCode::from_ascii_const(b"ATP")],
        vec![10, 12, 14],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (14, [1.5, 2.5, 0.0]),
        ],
    );
    let ligs = vec![mk_lig_contact(b"ATP", (8, 0, 2), 26, 0, vec![10, 12, 14])];
    let svc = build_service_with_pv3dcof2(&sto, vec![(chain, ligs)]);
    let rep = audit_fasta(&svc, &format!(">EXCISED_C\n{c_dom}"));
    assert!(
        !rep.cofactors.iter().any(|c| c.label == "ATP"),
        "excised C no N-term ATP leak"
    );
}

// --- DAG1, 3D Surface, Projection, IDR/TM Refutation & Coverage Floor ---

fn build_test_dag1_chain_dto_with_motifs(
    dag1: &[Residue],
) -> (
    ChainViabilityDto,
    Vec<super::super::chain_eval::StructuredLiabilityMotif>,
) {
    let poly = PolypeptideSlice::full_length(dag1);
    let mut dto = make_minimal_chain_dto(dag1);
    let len_u16 = u16::try_from(dag1.len()).unwrap_or(u16::MAX);
    let full_span = Some(cspan(1, len_u16));
    let crop = dto.soluble_core_crop.as_ref().expect("crop");
    let dag1_motifs = partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            has_signal_peptide: dto.has_signal_peptide,
            sp_cleavage_pos: crop.signal_peptide_cleavage_pos,
            tm_helices: dto.tm_helices,
            target_core_bounds: full_span,
            mature_span: full_span,
            topology_spans: &crop.topology_spans,
            pdom_sea_spans: &[cspan(550, 670)],
            ..default_motif_ctx(poly, Intent::Cytosolic)
        },
    );
    dto.header = "DAG1_HUMAN".to_owned();
    dto.matched_accession = Some("Q14118".to_owned());
    dto.matched_seq_id = Some(1);
    dto.cluster_id = Some(1);
    dto.neff = Some(64.0);
    dto.homolog_count = 120;
    dto.net_charge_ph74 = Some(BiophysicsSummaryDto::from_polypeptide(poly).net_charge_ph74);
    dto.status = ConstructPreFlightStatus::Error;
    dto.liability_motifs = dag1_motifs
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    dto.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.92,
        disulfide_pairs: vec![
            DisulfideCysPairDto {
                res_i_1based: cpos(182),
                res_j_1based: cpos(264),
                cb_distance_a: 5.19,
                ca_distance_a: 5.58,
            },
            DisulfideCysPairDto {
                res_i_1based: cpos(669),
                res_j_1based: cpos(713),
                cb_distance_a: 5.18,
                ca_distance_a: 5.61,
            },
        ],
        buried_free_cysteines_count: 1,
        protected_interface_residues_count: 52,
        ..default_surface_audit()
    });
    dto.recommended_variants = synthesize_chain_variant_panel(dag1, &dto);
    (dto, dag1_motifs.liability_motifs)
}

fn build_test_dag1_chain_dto(dag1: &[Residue]) -> ChainViabilityDto {
    build_test_dag1_chain_dto_with_motifs(dag1).0
}

#[test]
fn wave1_dag1_human_diagnostics_and_cropped_variant() {
    let dag1 = dag1_human_residues();
    let (dag1_dto, dag1_motifs) = build_test_dag1_chain_dto_with_motifs(&dag1);
    let wt_crop = dag1_dto
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core");
    assert_eq!(wt_crop.crop_span, cspan(28, 753));
    assert_eq!(wt_crop.sequence.as_deref().map(str::len), Some(726));

    let diags = build_test_chain_diagnostics_with_motifs(
        &dag1_dto,
        Intent::Cytosolic,
        true,
        &dag1_motifs,
        &[],
        &[],
    );
    let tm = find_code(&diags, AuditIssueCode::TmInCytosolic).expect("TM_IN_CYTOSOLIC");
    assert_eq!(tm.action_payload.as_deref(), Some("28:753"));
    for code in [
        TestDiagCode::Issue(AuditIssueCode::EndogenousProteaseCleavageSite),
        TestDiagCode::Issue(AuditIssueCode::DisulfideInCytosolic),
        TestDiagCode::Issue(AuditIssueCode::LongDisorderedSegment),
        TestDiagCode::Skipped(AuditSkippedCode::TerminalBoundaryCapSkipped),
        TestDiagCode::Pass(AuditPassCode::BufferSolubilityPh74Pass),
    ] {
        assert_has_code(&diags, code, "dag1_wave1");
    }
    assert_no_code_str(&diags, "ISOELECTRIC_3D_SHIFT_CRASH", "dag1_wave1");
    assert!(dag1_dto.buf().active_pi > 8.0);
}

fn synthesize_dag1_two_domain_bundle_atoms(dag1: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); dag1.len()];
    let mut atoms0 = synthesize_ideal_backbone(dag1, &angles);
    let pack = |k: usize, x0: f32, cols: usize| -> [f32; 3] {
        let (seg, rem) = (
            k / 25,
            if (k / 25).is_multiple_of(2) {
                k % 25
            } else {
                24 - (k % 25)
            },
        );
        [
            x0 + ((seg * 7) % cols) as f32 * 4.0,
            ((seg * 5) % 3) as f32 * 4.0,
            rem as f32 * 0.5,
        ]
    };
    for (idx, atom) in atoms0.iter_mut().enumerate() {
        let target = if idx < 313 {
            pack(idx, 0.0, 4)
        } else if idx < 485 {
            [40.0 + (idx - 313) as f32 * 2.2, 0.0, 0.0]
        } else if idx < 718 {
            pack(idx - 485, 450.0, 3)
        } else {
            [600.0 + (idx - 718) as f32 * 1.5, 0.0, 0.0]
        };
        let s = [
            target[0] - atom.ca[0],
            target[1] - atom.ca[1],
            target[2] - atom.ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            (pt[0], pt[1], pt[2]) = (pt[0] + s[0], pt[1] + s[1], pt[2] + s[2]);
        }
    }
    atoms0
}

#[test]
fn wave2_dag1_human_3d_compartment_isolation_and_mucin_dipole() {
    let dag1 = dag1_human_residues();
    let mut p3d_ctx =
        build_synthetic_precomputed_3d(&dag1, synthesize_dag1_two_domain_bundle_atoms(&dag1), None);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[313..485].fill(35);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[718..].fill(35);

    let mut iface_mask = vec![false; dag1.len()];
    compute_soluble_core_crop(PolypeptideSlice::full_length(&dag1))
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut iface_mask);
    assert!(!iface_mask.iter().any(|&b| b));

    let surf_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ctx),
        PolypeptideSlice::full_length(&dag1),
        Intent::Cytosolic,
        &iface_mask,
    );
    let surf = surf_ctx.surface_audit.as_ref().expect("3D surface");
    assert_eq!(surf.protected_interface_residues_count, 0);
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .all(|c| (30..=718).contains(&c.residue_1based.get()))
    );
    assert!(
        surf.disulfide_pairs
            .iter()
            .all(|d| d.res_i_1based.get() <= 718 && d.res_j_1based.get() <= 718)
    );

    let rescue = evaluate_standalone_3d_rescue_without_cluster(
        &dag1,
        Intent::Cytosolic,
        Some(&p3d_ctx),
        &surf_ctx,
        &iface_mask,
        &[],
    );
    assert!(
        rescue
            .pross_rescue_mutations
            .iter()
            .all(|m| (30..=718).contains(&m.position_1based.get()))
    );
    assert!(
        rescue
            .serp_patches
            .iter()
            .all(|p| p.span.start_1based() >= 30 && p.span.end_1based() <= 718)
    );
}

#[test]
fn wave2_dag1_human_unified_snap_and_offending_diagnostic_spans() {
    let dag1 = dag1_human_residues();
    let iface_mask = vec![false; dag1.len()];
    let (cleavage, buffer, cap, crop) =
        evaluate_mature_buffer_and_boundary_caps(&dag1, Intent::Cytosolic, 0);
    let mut dag1_dto = build_test_dag1_chain_dto(&dag1);
    (
        dag1_dto.cleavage_profile,
        dag1_dto.buffer_audit,
        dag1_dto.boundary_cap_audit,
        dag1_dto.soluble_core_crop,
    ) = (Some(cleavage), Some(buffer), Some(cap), Some(crop));
    dag1_dto.recommended_variants = synthesize_chain_variant_panel(&dag1, &dag1_dto);

    let diags = build_test_chain_diagnostics(&dag1_dto, Intent::Cytosolic, true, &[], &iface_mask);
    assert_no_code(
        &diags,
        AuditIssueCode::CropDisruptsOligomerInterface,
        "monomeric dag1",
    );
    let cap_d =
        find_code(&diags, AuditSkippedCode::TerminalBoundaryCapSkipped).expect("cap skipped");
    assert_eq!(cap_d.span, None);
    assert!(cap_d.message.contains("28..=753") && !cap_d.message.contains("887"));
    let tm_d = find_code(&diags, AuditIssueCode::TmInCytosolic).expect("tm");
    assert_eq!(
        (tm_d.span, tm_d.action_payload.as_deref()),
        (Some(cspan(754, 776)), Some("28:753"))
    );
    assert_ne!(
        find_code(&diags, AuditIssueCode::LongDisorderedSegment)
            .expect("idr")
            .span,
        Some(cspan(28, 753))
    );
    let sp_d = find_code(&diags, AuditIssueCode::SignalPeptideInCytosolic).expect("sp");
    assert_eq!(sp_d.span, Some(cspan(1, 27)));
    assert!(
        sp_d.remediation
            .as_deref()
            .is_some_and(|r| r.contains("28..=753"))
    );
}

#[test]
fn wave2_bidirectional_projection_partial_template_and_cys_scrubbed() {
    let mut dag1 = dag1_human_residues();
    dag1[38] = Residue::C;
    let cropped_689 = dag1[29..718].to_vec();
    assert_eq!((cropped_689.len(), cropped_689[9]), (689, Residue::C));

    let spaced: Vec<BackboneResidueAtoms> = (0..dag1.len())
        .map(|idx| {
            let x = (idx as f32) * 20.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let full_p3d = build_synthetic_precomputed_3d(&dag1, spaced.clone(), None);
    let surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&full_p3d),
        PolypeptideSlice::cropped(&cropped_689),
        Intent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("projected 3D");
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 10)
    );
    let crop_dto = compute_soluble_core_crop(PolypeptideSlice::cropped(&cropped_689));
    let no_clade = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &cropped_689,
        raw_termini: PolypeptideSlice::cropped(&cropped_689).termini(),
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop_dto,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &CropDecision::NotNeeded,
        protected_cys: VariantProtectedCys::NONE,
    });
    assert!(!no_clade.iter().any(|v| v.variant_id == "cys_scrubbed"));

    let (clade, aligned_cols) = make_unconserved_cys_clade(&cropped_689);
    let variants = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &cropped_689,
        raw_termini: PolypeptideSlice::cropped(&cropped_689).termini(),
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop_dto,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &CropDecision::NotNeeded,
        protected_cys: VariantProtectedCys::NONE,
    });
    let cys_seq = variants
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed")
        .sequence
        .as_deref()
        .expect("seq");
    assert_eq!((cys_seq.len(), cys_seq.as_bytes()[9]), (689, b'S'));

    let partial_p3d = build_synthetic_precomputed_3d(
        &dag1[29..529],
        spaced[29..529].to_vec(),
        CanonicalSpan0::from_raw(29, 500),
    );
    let partial_surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&partial_p3d),
        PolypeptideSlice::full_length(&dag1),
        Intent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("partial 3D");
    assert_eq!(partial_surf.protected_interface_residues_count, 0);
}

#[test]
fn pr3_binary_cys_masking_shifts_1d_pi_and_titration_curve_across_intents() {
    let c4 = parse_res("MKAVCGKCGAHGAYGKGHAYGVAGCGKCGAHGAYGKA");
    let (_, unmasked, _, _) = evaluate_mature_buffer_and_boundary_caps(&c4, Intent::Cytosolic, 0);
    let (_, masked, _, _) = evaluate_mature_buffer_and_boundary_caps(&c4, Intent::Cytosolic, 4);
    assert_eq!(
        (
            unmasked.non_titratable_cys_masked,
            masked.non_titratable_cys_masked
        ),
        (0, 4)
    );
    assert!(masked.active_pi > unmasked.active_pi + 0.25, "pI shift");
    let (mc, uc) = (
        masked.charge_curve_ph55_95.expect("mc"),
        unmasked.charge_curve_ph55_95.expect("uc"),
    );
    assert!(
        mc[16] > uc[16] + 2.0 && mc[12] > uc[12] + 0.8,
        "titration shift pH 8.5/9.5"
    );
}

#[test]
fn wave2_oligomer_interface_wording_and_offending_span_cases() {
    let mut dag1 = dag1_human_residues();
    let mut dto = build_test_dag1_chain_dto(&dag1);
    let mut mask_3d = vec![false; dag1.len()];
    for i in [754, 755, 756, 757, 790, 792, 794] {
        mask_3d[i] = true;
    }
    let diags_3d = build_test_chain_diagnostics(&dto, Intent::Cytosolic, true, &[], &mask_3d);
    let olig_3d =
        find_code(&diags_3d, AuditIssueCode::CropDisruptsOligomerInterface).expect("3d contact");
    assert_eq!(olig_3d.span, Some(cspan(791, 795)));
    assert!(
        olig_3d
            .message
            .contains("removes 3 protected inter-chain oligomerization interface residues")
    );
    assert!(!olig_3d.message.contains("coiled-coil heptad core"));

    let gcn4 = parse_res("MKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGER");
    dag1.splice(820..884, gcn4);
    let poly = PolypeptideSlice::full_length(&dag1);
    dto.coiled_coils = BiophysicsSummaryDto::from_polypeptide(poly).coiled_coils;
    let mut crop = compute_soluble_core_crop(poly);
    (crop.recommended_span, crop.crop_applied) = (Some(cspan(30, 718)), true);
    dto.soluble_core_crop = Some(crop);
    let mut gcn4_mask = vec![false; dag1.len()];
    dto.crop()
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut gcn4_mask);
    let diags_cc = build_test_chain_diagnostics(&dto, Intent::Cytosolic, true, &[], &gcn4_mask);
    let olig_cc =
        find_code(&diags_cc, AuditIssueCode::CropDisruptsOligomerInterface).expect("gcn4");
    assert!(olig_cc.message.contains("coiled-coil heptad core"));
    let sp = olig_cc.span.expect("span");
    assert!(sp.start_1based() >= 805 && sp.end_1based() <= 895 && sp != cspan(30, 718));
}

#[test]
fn wave2_partial_p3d_chain_local_span_full_and_cropped_rescue_parity() {
    let fx = build_partial_domain_rescue_fixture();
    let eval_priors = |construct: &[Residue], surf: &Chain3dSurfaceAndContacts| {
        build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
            active_3d_residues: &fx.partial_seq,
            construct_residues: construct,
            residue_map: None,
            clade_profile: &fx.full_clade,
            hoisted: &fx.full_hoisted,
            resolved_3d: &fx.partial_p3d.resolved_3d,
            projection: surf.projection.as_ref(),
            quaternary_interface_mask: None,
            cofactor_pocket_mask: None,
            construct_topology_exclude_mask: Some(surf.construct_topo_mask.as_ref()),
            atom_topology_exclude_mask: Some(surf.atom_topo_mask.as_ref()),
            metal_coordinated_construct_positions: surf
                .surface_audit
                .as_ref()
                .map(|s| s.metal_coordinated_residues.as_slice()),
        })
    };

    // Full construct
    let surf_full = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        PolypeptideSlice::full_length(&fx.dag1),
        Intent::Cytosolic,
        &[],
    );
    let priors_full = eval_priors(&fx.dag1, &surf_full);
    for (idx, p) in priors_full.iter().enumerate() {
        assert_eq!(
            (p.construct_pos.map(|c| usize::from(c.get())), p.wt_residue),
            (Some(30 + idx), fx.dag1[29 + idx])
        );
    }
    let pross_full = pvault_3d::propose_pross_surface_rescue(
        surf_full.cached_active_hse.as_deref().expect("hse"),
        &priors_full,
    );
    assert!(!pross_full.is_empty());
    for m in &pross_full {
        assert!((30..=529).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
    let orphan = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        Intent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_full,
        &[],
        &[],
    );
    assert!(
        orphan
            .serp_patches
            .iter()
            .all(|p| (30..=529).contains(&p.span.start_1based())
                && (30..=529).contains(&p.span.end_1based()))
    );
    for m in &orphan.pross_rescue_mutations {
        assert!((30..=529).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }

    // Cropped construct
    let cropped_689 = fx.dag1[29..718].to_vec();
    let surf_crop = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        PolypeptideSlice::cropped(&cropped_689),
        Intent::Cytosolic,
        &[],
    );
    let priors_crop = eval_priors(&cropped_689, &surf_crop);
    for (idx, p) in priors_crop.iter().enumerate().take(391).skip(2) {
        assert_eq!(
            (p.construct_pos.map(|c| usize::from(c.get())), p.wt_residue),
            (Some(1 + idx), cropped_689[idx])
        );
    }
    let pross_crop = pvault_3d::propose_pross_surface_rescue(
        surf_crop.cached_active_hse.as_deref().expect("hse"),
        &priors_crop,
    );
    assert!(!pross_crop.is_empty());
    for m in &pross_crop {
        assert!((1..=500).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            cropped_689[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
}

#[test]
fn rm120_experimental_crystal_serp_mobility_parity_between_audit_and_overview() {
    let mut fx = build_partial_domain_rescue_fixture();
    for (off, aa) in [Residue::K, Residue::E, Residue::Q, Residue::K]
        .into_iter()
        .enumerate()
    {
        (
            fx.partial_seq[12 + off],
            fx.dag1[41 + off],
            fx.full_hoisted.centroid_residues[41 + off],
        ) = (aa, aa, aa);
    }
    let mut angles = compact_globular_torsion_angles(fx.partial_seq.len());
    angles[10..20].fill((1.1, 0.4, std::f32::consts::PI));
    fx.partial_p3d = build_synthetic_precomputed_3d(
        &fx.partial_seq,
        synthesize_ideal_backbone(&fx.partial_seq, &angles),
        CanonicalSpan0::from_raw(0, 500),
    );
    fx.partial_p3d.rep_residues.clone_from(&fx.dag1);
    let r3d = &mut fx.partial_p3d.resolved_3d;
    (
        r3d.structure_source,
        r3d.mean_plddt,
        r3d.mean_b_factor,
        r3d.resolution_angstroms,
    ) = (Some(StructureSource::WwPdb), None, Some(22.5), Some(1.85));
    let mut q = vec![36u8; fx.partial_seq.len()];
    q[10..20].fill(110);
    r3d.ensemble.state0.quality_q = q;

    let dag1_slice = PolypeptideSlice::full_length(&fx.dag1);
    let surf_cached = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        dag1_slice,
        Intent::Cytosolic,
        &[],
    );
    assert!(
        pvault_3d::compute_experimental_bfactor_z_scores(
            &fx.partial_p3d.resolved_3d.ensemble.state0.quality_q,
            fx.partial_seq.len()
        )
        .iter()
        .any(|&z| z > 1.5)
    );
    let orphan = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        Intent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_cached,
        &[],
        &[],
    );
    assert!(orphan.serp_patches.is_empty());

    let run = |cached: bool| {
        let ctx = RescueEval3dContext {
            precomputed_3d: Some(&fx.partial_p3d),
            cached_active_hse: cached
                .then_some(surf_cached.cached_active_hse.as_deref())
                .flatten(),
            projection: cached.then_some(surf_cached.projection.as_ref()).flatten(),
            quaternary_interface_mask: None,
            cofactor_pocket_mask: None,
            construct_topology_exclude_mask: cached
                .then_some(surf_cached.construct_topo_mask.as_ref()),
            atom_topology_exclude_mask: cached.then_some(surf_cached.atom_topo_mask.as_ref()),
            metal_coordinated_construct_positions: None,
            intent: Intent::Cytosolic,
            fold_authority: None,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            active_vault_name: None,
            mpnn_models: None,
            raw_non_titratable_cys_masked: if cached {
                surf_cached.raw_non_titratable_cys_masked
            } else {
                0
            },
        };
        crate::AuditSvc::<LocalMmapStorage>::evaluate_construct_rescue_report_with_3d(
            dag1_slice,
            &fx.full_clade,
            &fx.full_hoisted,
            &ctx,
            (8, 8),
        )
    };
    let (via_cached, via_uncached) = (run(true), run(false));
    assert!(!via_cached.serp_patches.is_empty());
    assert_eq!(via_cached.serp_patches, via_uncached.serp_patches);
    assert_eq!(
        via_cached.pross_rescue_mutations,
        via_uncached.pross_rescue_mutations
    );
}

#[test]
fn wave5_globular_tm_refutation_preserves_full_3d_surface() {
    let seq = parse_res(concat!(
        "MKWQEYHNRDFTPKLSQACVGIMNPWYFHDERKSTQACVGIMNPWYFHDERK",
        "ALVALVVALVALVVALVAA",
        "MKWQEYHNRDFTPKLSQACVGIMNP"
    ));
    assert_eq!(seq.len(), 96);
    let seq_slice = PolypeptideSlice::full_length(&seq);
    let raw_crop = compute_soluble_core_crop(seq_slice);
    assert!(raw_crop.has_any_transmembrane_span() && raw_crop.crop_applied);

    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            let (x, y, z) = (
                ((i % 4) as f32) * 4.2,
                (((i / 4) % 4) as f32) * 4.2,
                ((i / 16) as f32) * 4.2,
            );
            BackboneResidueAtoms {
                n: [x - 1.1, y, z],
                ca: [x, y, z],
                c: [x + 1.1, y, z],
                o: [x + 1.6, y + 0.9, z],
                cb: [x, y + 1.5, z],
            }
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(seq_slice, Some(&p3d));
    assert!(
        spine.tm_refutation == Tm3dRefutationOutcome::All
            && !spine.soluble_core_crop.has_any_transmembrane_span()
    );
    let surf =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d),
            seq_slice,
            Intent::Cytosolic,
            &spine,
            &[],
        );
    assert!(surf.construct_topo_mask.as_bool_slice().iter().all(|&b| !b));
}

#[test]
fn test_3d_modeled_idr_refutation_cah2_membrane_cluster_parity_and_disordered_slim_control() {
    let tm_ecto = concat!(
        "MVILLLLLLLLLLLLLLLLLV",
        "GGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSS",
        "ACDEFGHIKLMNPQRSTVWY"
    );
    let residues = parse_res(tm_ecto);
    assert!(
        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&residues))
            .longest_idr
            >= 50
    );
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Cah2Rigid\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {tm_ecto}\n//\n"
    );

    let rigid_chain = TestP3dChainSpec::afdb("AF-P00918-F1", tm_ecto)
        .secondary("CAH2_HUMAN")
        .quality(97)
        .build();
    let svc_rigid = open_sto_p3d_vault_unwarmed(&sto, vec![rigid_chain]);
    for intent in [Intent::Cytosolic, Intent::Membrane] {
        let mut q = ConstructAuditQuery::new(tm_ecto);
        (q.cluster_selector, q.intent) = (Some(ClusterSelector::ById(ClusterId::ZERO)), intent);
        let rep = svc_rigid.audit_construct(&q).expect("rigid audit");
        assert_eq!(rep.chains[0].longest_idr, 0);
        assert_no_code(
            &rep.all_diagnostics(),
            AuditIssueCode::LongDisorderedSegment,
            "rigid idr",
        );
        let (_, ce_crop) = crate::AuditSvc(&svc_rigid)
            .evaluate_cluster_3d_surface_and_crop_for_test(&Cluster3dConstructEvalRequest {
                cluster_id: ClusterId::ZERO,
                construct_residues: &residues,
                intent,
                rescue_spec: None,
            });
        assert!(
            !ce_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        );
    }

    let pi = std::f32::consts::PI;
    let mut dis_angles = compact_globular_torsion_angles(residues.len());
    dis_angles[21..85].fill((-120.0 * pi / 180.0, 140.0 * pi / 180.0, pi));
    let mut dis_q = vec![92u8; residues.len()];
    dis_q[21..85].fill(38);
    let dis_chain = TestP3dChainSpec::afdb("AF-P00918-F1", tm_ecto)
        .secondary("CAH2_HUMAN")
        .geometry(TestBackboneGeometry::CustomAtoms(
            synthesize_ideal_backbone(&residues, &dis_angles),
        ))
        .quality(60)
        .quality_vec(dis_q)
        .build();
    let svc_dis = open_sto_p3d_vault_unwarmed(&sto, vec![dis_chain]);
    let mut q_dis = ConstructAuditQuery::new(tm_ecto);
    (q_dis.cluster_selector, q_dis.intent) = (
        Some(ClusterSelector::ById(ClusterId::ZERO)),
        Intent::Membrane,
    );
    let rep_dis = svc_dis.audit_construct(&q_dis).expect("dis audit");
    assert!(rep_dis.chains[0].longest_idr >= 45);
    assert_has_code(
        &rep_dis.all_diagnostics(),
        AuditIssueCode::LongDisorderedSegment,
        "disordered idr",
    );
}

#[test]
fn test_domain_slice_centroid_audit_suppresses_false_signal_peptide_and_n_anchored_motifs() {
    let sp_mimic_dom = "MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNN";
    let anchored_motif_dom = "QGAEDDDDDKKKKKEEEEERRRRRQQQQQNNNNNACDEFGHIKLMNPSTK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SpMimicDom\n#=GF AC PF90001.1\nP00533.2/201-250 {sp_mimic_dom}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AnchoredMotifDom\n#=GF AC PF90002.1\nP00534.1/101-150 {anchored_motif_dom}\n//\n"
    );
    let svc = open_sto_vault(&sto);
    assert_eq!(
        svc.reader().cluster_centroid_termini(ClusterId::ZERO),
        SequenceTermini::NONE
    );
    assert_eq!(
        svc.reader()
            .cluster_centroid_termini(ClusterId::new(1).expect("c1")),
        SequenceTermini::NONE
    );

    let mut q0 = ConstructAuditQuery::new("");
    (q0.cluster_selector, q0.intent) = (
        Some(ClusterSelector::ById(ClusterId::ZERO)),
        Intent::Cytosolic,
    );
    let rep0 = svc.audit_construct(&q0).expect("dom0");
    assert!(
        !rep0.chains[0].has_signal_peptide && rep0.chains[0].signal_peptide_cleavage_pos.is_none()
    );
    assert_eq!(rep0.chains[0].crop().signal_peptide_cleavage_pos, None);
    assert!(
        !rep0
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditIssueCode::SignalPeptideInCytosolic
                || d.message.contains("uncleaved hydrophobic signal peptide"))
    );

    let (_, ce_crop) = crate::AuditSvc(&svc).evaluate_cluster_3d_surface_and_crop_for_test(
        &Cluster3dConstructEvalRequest {
            cluster_id: ClusterId::ZERO,
            construct_residues: &parse_res(sp_mimic_dom),
            intent: Intent::Cytosolic,
            rescue_spec: None,
        },
    );
    assert_eq!(ce_crop.signal_peptide_cleavage_pos, None);

    let rep_raw0 = audit_fasta(&svc, sp_mimic_dom);
    assert!(
        rep_raw0.chains[0].has_signal_peptide
            && rep_raw0.chains[0].signal_peptide_cleavage_pos == Some(cpos(20))
    );

    let mut q1 = ConstructAuditQuery::new("");
    (q1.cluster_selector, q1.intent) = (
        Some(ClusterSelector::ById(ClusterId::new(1).expect("c1"))),
        Intent::Secreted,
    );
    let rep1 = svc.audit_construct(&q1).expect("dom1");
    assert!(
        !rep1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln") || m.starts_with("@c_term_lys_clipping"))
    );

    let rep_raw1 = audit_with_intent(&svc, anchored_motif_dom, Intent::Secreted);
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln"))
    );
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@c_term_lys_clipping"))
    );
}

#[test]
fn rca1a_raw_numeric_header_101_and_homology_guard() {
    let wt_str = concat!(
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
        "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL"
    );
    let mut_str = mutate_ascii(wt_str, &[(11, b'D')]);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RasFamily\n#=GF AC PF00071.1\nsp|P01116|RASK_HUMAN {wt_str}\n//\n"
    );

    let mut chains = Vec::with_capacity(102);
    chains.push(
        TestP3dChainSpec::afdb("AF-P01116-F1", wt_str)
            .secondary("RASK_HUMAN")
            .quality(95)
            .build(),
    );
    let filler = TestP3dChainSpec::afdb("FILLER_001", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN")
        .geometry(TestBackboneGeometry::IdealHelix)
        .quality(80)
        .build();
    for idx in 1..=100u32 {
        let mut f = filler.clone();
        f.accession = format!("FILLER_{idx:03}");
        chains.push(f);
    }
    let bad_seq = "GGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGG";
    let bad_res = parse_res(bad_seq);
    let pi = std::f32::consts::PI;
    let bad_atoms = synthesize_ideal_backbone(
        &bad_res,
        &vec![(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); bad_res.len()],
    );
    chains.push(
        TestP3dChainSpec::afdb("UNRELATED_101", bad_seq)
            .geometry(TestBackboneGeometry::CustomAtoms(bad_atoms))
            .quality(30)
            .build(),
    );
    let svc = open_sto_p3d_vault_unwarmed(&sto, chains);
    let run = |fasta: &str| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        svc.audit_construct(&q).expect("audit")
    };
    let rep_ctrl = run(&format!(">RASK_HUMAN\n{mut_str}"));
    let ctrl_surf = rep_ctrl.chains[0].surface_audit.as_ref().expect("ctrl 3D");
    for (label, fasta) in [
        ("raw_101", mut_str.clone()),
        ("chain_101", format!(">chain_101\n{mut_str}")),
        ("unrelated_101", format!(">UNRELATED_101\n{mut_str}")),
    ] {
        let rep = run(&fasta);
        let surf = rep.chains[0].surface_audit.as_ref().expect(label);
        assert_eq!(
            surf.folded_surface_residues_count,
            ctrl_surf.folded_surface_residues_count
        );
        assert!((surf.max_sap_8a - ctrl_surf.max_sap_8a).abs() < 1e-4);
        assert_eq!(rep.chains[0].longest_idr, 0);
        assert_no_code(
            &rep.all_diagnostics(),
            AuditSkippedCode::Surface3dSkipped,
            label,
        );
    }
}

#[test]
fn rca1a_surface_3d_coverage_floor_and_rescue_abstention() {
    let dag1 = dag1_human_residues();
    let short_partial = dag1[29..422].to_vec();
    let pi = std::f32::consts::PI;
    let short_atoms = synthesize_ideal_backbone(
        &short_partial,
        &vec![(-58.0 * pi / 180.0, -47.0 * pi / 180.0, pi); short_partial.len()],
    );
    let partial_p3d = build_synthetic_precomputed_3d(
        &short_partial,
        short_atoms,
        CanonicalSpan0::from_raw(29, 393),
    );
    let low_cov_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&partial_p3d),
        PolypeptideSlice::full_length(&dag1),
        Intent::Cytosolic,
        &[],
    );
    assert!(low_cov_ctx.surface_audit.is_none());
    let mut low_cov_dto = build_test_dag1_chain_dto(&dag1);
    low_cov_dto.surface_audit = None;
    let diags = build_test_chain_diagnostics(&low_cov_dto, Intent::Cytosolic, false, &[], &[]);
    assert_has_code(&diags, AuditSkippedCode::Surface3dSkipped, "low_cov");
    assert_no_code(&diags, AuditPassCode::Surface3dAndCysPass, "low_cov");
    let rescue = evaluate_standalone_3d_rescue_without_cluster(
        &dag1,
        Intent::Cytosolic,
        Some(&partial_p3d),
        &low_cov_ctx,
        &[],
        &[],
    );
    assert!(rescue.serp_patches.is_empty() && rescue.pross_rescue_mutations.is_empty());

    let tiny_str = "ACDEFGHIKLMNPQRSTVWYACDEF";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Cah2Rigid\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {tiny_str}\n//\n"
    );
    let tiny_chain = TestP3dChainSpec::afdb("AF-P00918-F1", tiny_str)
        .secondary("CAH2_HUMAN")
        .geometry(TestBackboneGeometry::IdealHelix)
        .quality(95)
        .build();
    let tiny_svc = open_sto_p3d_vault_unwarmed(&sto, vec![tiny_chain]);
    let mut q_tiny = ConstructAuditQuery::new(tiny_str);
    (q_tiny.cluster_selector, q_tiny.include_rescue) =
        (Some(ClusterSelector::ById(ClusterId::ZERO)), true);
    let rep_tiny = tiny_svc.audit_construct(&q_tiny).expect("tiny audit");
    assert!(rep_tiny.chains[0].surface_audit.is_none());
    let td = rep_tiny.all_diagnostics();
    assert_has_code(&td, AuditSkippedCode::Surface3dSkipped, "tiny");
    assert_no_code(&td, AuditPassCode::Surface3dAndCysPass, "tiny");
    assert_has_code(&td, AuditSkippedCode::ProssRescueSkipped, "tiny");
}

// --- Motifs, Metals, Cys Scrubbing, Colysis pH & Clade Scoping ---

fn make_wave3_metal_atom(
    zn: [f32; 3],
    dir_raw: [f32; 3],
    r_cb: f32,
    cos_u: f32,
) -> BackboneResidueAtoms {
    let len_d = (dir_raw[0].powi(2) + dir_raw[1].powi(2) + dir_raw[2].powi(2)).sqrt();
    let d_out = [dir_raw[0] / len_d, dir_raw[1] / len_d, dir_raw[2] / len_d];
    let d_to_zn = [-d_out[0], -d_out[1], -d_out[2]];
    let cb = [
        zn[0] + r_cb * d_out[0],
        zn[1] + r_cb * d_out[1],
        zn[2] + r_cb * d_out[2],
    ];
    let seed = if d_to_zn[0].abs() < 0.8 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    let p = pvault_3d::nerf::cross(d_to_zn, seed);
    let pl = (p[0].powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt();
    let perp = [p[0] / pl, p[1] / pl, p[2] / pl];
    let sin_u = (1.0 - cos_u * cos_u).max(0.0).sqrt();
    let u = [
        cos_u * d_to_zn[0] + sin_u * perp[0],
        cos_u * d_to_zn[1] + sin_u * perp[1],
        cos_u * d_to_zn[2] + sin_u * perp[2],
    ];
    let ca = [
        cb[0] - 1.521 * u[0],
        cb[1] - 1.521 * u[1],
        cb[2] - 1.521 * u[2],
    ];
    BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1] + 0.7, ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
        o: [ca[0] + 2.0, ca[1] + 1.2, ca[2]],
        cb,
    }
}

fn synth_cys_panel(
    _header: &str,
    seq: &[Residue],
    surf: &ChainSurfaceAuditDto,
    clade: &CladeConservationProfile,
    aligned_cols: &[Option<CentroidCol0>],
    iface_mask: &[bool],
) -> Vec<SynthesizedConstructVariantDto> {
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(seq));
    synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(surf),
        construct_rescue: None,
        clade_profile: Some(clade),
        aligned_query_cols: Some(aligned_cols),
        quaternary_interface_mask: FrameMaskRef::new(iface_mask),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &CropDecision::NotNeeded,
        protected_cys: VariantProtectedCys::NONE,
    })
}

#[test]
fn wave3_metal_serde_crop_recount_and_c2h2_pross_serp_protection() {
    let zn = [0.0_f32, 0.0, 0.0];
    let dirs = [
        [1.0_f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let mut seq = vec![Residue::K; 36];
    (seq[5], seq[8], seq[21], seq[25]) = (Residue::C, Residue::C, Residue::H, Residue::H);
    let mut atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 18.0 + 100.0, 1.5, 0.0]))
        .collect();
    atoms[5] = make_wave3_metal_atom(zn, dirs[0], 3.40, 0.45);
    atoms[8] = make_wave3_metal_atom(zn, dirs[1], 3.40, 0.45);
    atoms[21] = make_wave3_metal_atom(zn, dirs[2], 5.55, 0.55);
    atoms[25] = make_wave3_metal_atom(zn, dirs[3], 5.55, 0.55);

    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let surf_full = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        PolypeptideSlice::full_length(&seq),
        Intent::Cytosolic,
        &[],
    );
    let sa = surf_full.surface_audit.as_ref().expect("surface");
    assert_eq!(sa.metal_coordinated_cysteines_count, 2);
    assert_eq!(
        sa.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![6, 9, 22, 26]
    );
    assert!(sa.exposed_free_cysteines.is_empty());

    let cropped = seq[11..].to_vec();
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(&p3d, &cropped);
    let (_, raw_sum) = pvault_3d::compute_spatial_conservation_hse_sap_in::<
        pvault_core::types::ModelAtom,
    >(&pvault_3d::HseSapInput {
        residues: Some(&seq),
        ..pvault_3d::HseSapInput::new(&p3d.atoms0)
    });
    let cropped_sa = proj.project_surface_summary(raw_sum, &cropped);
    assert_eq!(cropped_sa.metal_coordinated_cysteines_count, 0);
    assert_eq!(
        cropped_sa
            .metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![11, 15]
    );

    let rescue = evaluate_standalone_3d_rescue_without_cluster(
        &seq,
        Intent::Cytosolic,
        Some(&p3d),
        &surf_full,
        &[],
        &[],
    );
    assert!(
        rescue
            .pross_rescue_mutations
            .iter()
            .all(|m| ![6u16, 9, 22, 26].contains(&m.position_1based.get()))
    );
    for p in &rescue.serp_patches {
        assert!(
            (p.span.start_1based()..=p.span.end_1based())
                .all(|pos| ![6u16, 9, 22, 26].contains(&pos))
        );
    }
}

#[test]
fn wave3_contextual_motifs_sea_ploop_nglyc_and_deamidation_warn_code() {
    let kin10 = parse_res(concat!(
        "MDGSGTGSRSGVESILPNYKLGRTLGIGSFGRVKIAEHALTGHKVAIKILNRRKIKNMEM",
        "EEKVRREIKILRLFMHPHIIRLYEVIETPTDIYLVMEYVNSGELFDYIVEKGRLQEDEAR",
        "NFFQQIISGVEYCHRNMVVHRDLKPENLLLDSKCNVKIADFGLSNIMRDGHFLKTSCGSP",
        "NYAAPEVISGKLYAGPEVDVWSCGVILYALLCGTLPFDDENIPNLFKKIKGGIYTLPSHL",
        "SPGARDLIPRMLVVDPMKRVTIPEIRQHPWFQAHLPRYLAVPPPDTVQQAKKIDEEILQE",
        "VINMGFDRNHLIESLRNRTQNDGTVTYYLILDNRFRASSGYLGAEFQETMEGTPRMHPAE",
        "SVASPVSHRLPGLMEYQGVGLRSQYPVERKWALGLQSRAHPREIMTEVLKALQDLNVCWK",
        "KIGHYNMKCRWVPNSSADGMLSNSMHDNNYFGDESSIIENEAAVKSPNVVKFEIQLYKTR",
        "DDKYLLDLQRVQGPQFLFLDLCAAFLAQLRVL"
    ));
    let flz1 = parse_res(concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    ));

    let kin10_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&kin10));
    for intent in [Intent::Cytosolic, Intent::Secreted] {
        let m = scan_and_partition_chain_motifs(
            &kin10,
            intent,
            false,
            0,
            &kin10_crop.topology_spans,
            None,
        );
        assert!(
            !m.liability_motifs
                .iter()
                .any(|s| s.display.contains("sea_autoproteolysis"))
        );
        assert_eq!(m.nglyc_sites.len(), 2);
    }

    let flz1_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&flz1));
    let flz1_m = scan_and_partition_chain_motifs(
        &flz1,
        Intent::Cytosolic,
        false,
        0,
        &flz1_crop.topology_spans,
        None,
    );
    assert_eq!(flz1_m.nglyc_sites.len(), 3);
    let nglyc_spans: Vec<ConstructSpan1> = flz1_m.nglyc_sites.iter().map(|s| s.span).collect();
    let mut flz1_dto = build_test_dag1_chain_dto(&flz1);
    (
        flz1_dto.has_signal_peptide,
        flz1_dto.tm_helices,
        flz1_dto.soluble_core_crop,
    ) = (false, 0, Some(flz1_crop));
    let d_cyto =
        build_test_chain_diagnostics(&flz1_dto, Intent::Cytosolic, true, &nglyc_spans, &[]);
    assert!(
        find_code(&d_cyto, AuditSkippedCode::SecretedNglycSkipped)
            .expect("skip")
            .message
            .contains("(3 N-X-[S/T] motif(s) inactive)")
    );
    let d_sec = build_test_chain_diagnostics(&flz1_dto, Intent::Secreted, true, &nglyc_spans, &[]);
    assert_has_code_sev(
        &d_sec,
        AuditIssueCode::SecretedNGlycosylation,
        Sev::Info,
        "flz1_sec",
    );
}

#[test]
fn wave3_hx3h_bare_helix_vs_third_ligand_3d_gate() {
    let bare_hx3h = parse_res("AAAHQKHHAAAAAAAA");
    let pi = std::f32::consts::PI;
    let bare_atoms = synthesize_ideal_backbone(
        &bare_hx3h,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); bare_hx3h.len()],
    );
    let bare_p3d = build_synthetic_precomputed_3d(&bare_hx3h, bare_atoms.clone(), None);
    let bare_m = scan_and_partition_chain_motifs(
        &bare_hx3h,
        Intent::Cytosolic,
        false,
        0,
        &[],
        Some(&bare_p3d),
    );
    assert!(!bare_m.cofactors.iter().any(|h| h.label.contains("metal")));

    let mut site_hx3h = bare_hx3h;
    site_hx3h[14] = Residue::E;
    let mut site_atoms = bare_atoms;
    let mid = [
        f32::midpoint(site_atoms[3].cb[0], site_atoms[7].cb[0]),
        f32::midpoint(site_atoms[3].cb[1], site_atoms[7].cb[1]),
        f32::midpoint(site_atoms[3].cb[2], site_atoms[7].cb[2]),
    ];
    let ax = [
        site_atoms[7].cb[0] - site_atoms[3].cb[0],
        site_atoms[7].cb[1] - site_atoms[3].cb[1],
    ];
    let norm = (ax[0] * ax[0] + ax[1] * ax[1]).sqrt();
    let perp = if norm > 1e-4 {
        [-ax[1] / norm, ax[0] / norm, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    site_atoms[14].cb = [mid[0] + 4.5 * perp[0], mid[1] + 4.5 * perp[1], mid[2]];
    site_atoms[14].ca = [mid[0] + 6.0 * perp[0], mid[1] + 6.0 * perp[1], mid[2]];
    let site_p3d = build_synthetic_precomputed_3d(&site_hx3h, site_atoms, None);
    let site_m = scan_and_partition_chain_motifs(
        &site_hx3h,
        Intent::Cytosolic,
        false,
        0,
        &[],
        Some(&site_p3d),
    );
    assert!(site_m.cofactors.is_empty(), "retired his_metal_hx3h");
    let spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        PolypeptideSlice::full_length(&site_hx3h),
        Some(&site_p3d),
    );
    assert!(
        spine.motif_metal_ligand_mask[3]
            && spine.motif_metal_ligand_mask[7]
            && spine.motif_metal_ligand_mask[14]
            && spine
                .anchors
                .iter()
                .any(|a| a.start_pos <= 4 && a.end_pos >= 8)
    );
}

#[test]
fn wave3_cys_scrubbed_enforces_conservation_hse6_interface_and_cap4() {
    let mut seq = vec![Residue::A; 30];
    for p in [2usize, 5, 8, 11, 14, 17, 20, 23] {
        seq[p - 1] = Residue::C;
    }
    let (mut clade, aligned_cols) = make_unconserved_cys_clade(&seq);
    let mut c1 = [0u32; Residue::COUNT];
    (c1[Residue::C.as_usize()], c1[Residue::S.as_usize()]) = (16, 4);
    clade.columns[1] = ColumnConservationStats::from_counts(
        CentroidCol0::new(1).expect("c1"),
        &c1,
        20,
        Residue::C,
    );
    let mut iface_mask = vec![false; seq.len()];
    iface_mask[7] = true;
    let exposed: Vec<ExposedFreeCysDto> = [
        (2u16, 2u8),
        (5, 9),
        (8, 1),
        (11, 5),
        (14, 2),
        (17, 1),
        (20, 4),
        (23, 3),
    ]
    .into_iter()
    .map(|(p, hse_up)| ExposedFreeCysDto {
        residue_1based: cpos(p),
        hse_up,
        coord_8a: 2,
    })
    .collect();
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: exposed,
        ..default_surface_audit()
    };
    let panel = synth_cys_panel(
        "TPS11_LIKE",
        &seq,
        &surf,
        &clade,
        &aligned_cols,
        &iface_mask,
    );
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed");
    assert_eq!(cys_var.mutation_count, 4);
    assert_eq!(
        cys_var
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["C14S", "C17S", "C20S", "C23S"]
    );
}

#[test]
fn wave5_info_tier_rollup_and_opt_in_rescue_default() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    assert!(!ConstructAuditQuery::new(&seqs[0]).include_rescue);

    let div = mutate_ascii(&seqs[0], &[(0, b'M'), (19, b'A')]);
    let rep = audit_fasta(
        &svc,
        &format!(">unanchored_ortholog [COFACTOR=Zn(2+)]\n{div}"),
    );
    assert_eq!((rep.error_count, rep.warning_count), (0, 0));
    assert!(rep.info_count >= 2);
    assert_eq!(
        (rep.status, rep.chains[0].status),
        (
            ConstructPreFlightStatus::NoIssuesFound,
            ConstructPreFlightStatus::NoIssuesFound
        )
    );
    let diags = rep.all_diagnostics();
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditIssueCode::ConservedCladeDivergenceInfo
                && d.severity == Sev::Info
                && d.message.contains("Query A20 != consensus"))
    );
    assert_has_code_sev(
        &diags,
        AuditIssueCode::CofactorSupplementationHint,
        Sev::Info,
        "cofactor hint",
    );
}

#[test]
fn wave5_unanchored_internal_conserved_deletion_caps_at_warning_and_never_emits_error() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    let del = format!("{}{}", &seqs[0][..14], &seqs[0][18..]);
    let rep = audit_fasta(&svc, &del);
    let d = rep.all_diagnostics();
    assert!(!has_code_sev(
        &d,
        AuditIssueCode::UltraconservedViolation,
        Sev::Error
    ));
    assert!(
        has_code(&d, AuditIssueCode::ConservedColumnViolation)
            || has_code(&d, AuditIssueCode::ConservedCladeDivergenceInfo)
    );

    let mut anchored_q = ConstructAuditQuery::new(&del);
    anchored_q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let anchored_rep = svc.audit_construct(&anchored_q).expect("anchored del");
    assert_has_code_sev(
        &anchored_rep.all_diagnostics(),
        AuditIssueCode::UltraconservedViolation,
        Sev::Error,
        "anchored del",
    );
}

#[test]
fn wave5_compartment_proteases_1d_hx3h_pruning_and_radical_sam_fes() {
    let nifb = parse_res("MAKRDKRLGTSAAAHVGKHAAACNIQCNYCAAAKL");
    let m = scan_and_partition_chain_motifs(&nifb, Intent::Cytosolic, false, 0, &[], None);
    assert!(
        !m.liability_motifs
            .iter()
            .any(|s| s.display.contains("sea_autoproteolysis"))
    );
    assert!(
        !m.cofactors
            .iter()
            .any(|h| h.label.contains("His") || h.label.contains("H-x(3)-H"))
    );
    let raw = pvault_query::prosite::scan_sequence_motifs(
        PolypeptideSlice::full_length(&nifb),
        None,
        false,
    );
    assert!(raw.iter().any(|m| m.id == "radical_sam_cxxxcyyc"));
    assert!(
        !m.cofactors
            .iter()
            .any(|h| h.label.to_ascii_lowercase().contains("radical sam"))
    );
}

#[test]
fn wave5_bipartite_monomer_template_rejection_and_colysis_ph_conflict() {
    let mk_hit = |acc: &str, cid: u32| P3dStructuralSearchHitDto {
        span_len: 300,
        mean_b_factor: Some(20.0),
        alignment_score: 600,
        bit_score: 280.0,
        e_value: 1e-50,
        pct_id_1d: 48,
        pct_id_3di: 55,
        cov_query: 85,
        cov_target: 85,
        query_span: cspan(1, 280),
        target_span: ModelAtomSpan1::from_raw_1based(1, 280).expect("s"),
        aln_len: 280,
        matches_1d: 134,
        mismatches_1d: 146,
        cigar: "280M".to_owned(),
        tm_score: 0.82,
        superposed_rmsd_angstroms: Some(1.8),
        lddt: Some(0.80),
        ..make_pdb_hit(cid, acc, 280)
    };
    let parsed_ab = parse_audit_chains_tolerant(
        ">chain_A\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>chain_B\nMHHHHHHKRDEDKRDEDKRDEDKRDEDHHHHHH\n",
    );
    let mut csr_mono =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    let nov_mono = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_mono,
        None,
    );
    assert!(nov_mono.shared_pdb_assemblies.is_empty());
    let mut mono_sink = crate::diagnostics::DiagnosticSink::new();
    crate::diagnostics::multimer::emit_pdb_novelty_and_assembly_diagnostics(
        &nov_mono,
        false,
        &mut mono_sink,
    );
    assert_has_code(
        &flatten_check_emissions(&mono_sink.into_emissions(), &[]),
        AuditIssueCode::ParalogousSubunitCompetition,
        "mono",
    );

    let mut csr_het =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_het.push_chain_hits(vec![mk_hit("3PDI_A", 0)]);
    csr_het.push_chain_hits(vec![mk_hit("3PDI_B", 1)]);
    let nov_het = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_het,
        None,
    );
    assert_eq!(nov_het.shared_pdb_assemblies.len(), 1);
    assert_eq!(nov_het.shared_pdb_assemblies[0].pdb_id, "3PDI");
}

#[test]
fn wave5_colysis_ph_demotes_chain_isoelectric_crash_with_typed_cross_ref() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">acidic_subunit\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n>neutral_pi_subunit\nMKKKKRRRRDDDDEEEEHHHHHHCFGILMNPQSTVW\n";
    let rep = audit_fasta(&svc, fasta);
    let diags = rep.all_diagnostics();
    assert!(!has_code_sev(
        &diags,
        AuditIssueCode::IsoelectricCrashPh74,
        Sev::Warning
    ));
    let demoted: Vec<_> = diags
        .iter()
        .filter(|d| d.code == AuditIssueCode::IsoelectricCrashPh74)
        .collect();
    assert!(!demoted.is_empty());
    for d in demoted {
        assert_eq!(d.severity, Sev::Info);
    }
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str().starts_with("COMPLEX_BUFFER_PH_"))
    );
}

#[test]
fn wave5_nifq_mofes_hint_and_conserved_cys_local_knuckle_promotion() {
    let nifq = parse_res(concat!(
        "METQGHIRTTCTSWSRSATNGRLTRPASIVQSMDLEPPLNCEVDFDRYVLTGVLLHAFEK",
        "GAARSMTARRSKGFSATELDDALCPSTPLSQAFAMPNLQTAESSVEEEDLLGLLLAHTRP",
        "DNAMSAFFAAIIAGTAMSHDHLWLAVGLYDWSELSHLLGAHVPTLAAGNTNSMRWKKYLY",
        "RKLCEADGHISMGCTKLPTAHGAPDLLRTRRRRKTCKKPVGERSPSLLPVNGRRERFGTYKEERQ"
    ));
    let m = scan_and_partition_chain_motifs(&nifq, Intent::Cytosolic, false, 0, &[], None);
    assert!(
        m.cofactors
            .iter()
            .any(|h| h.label.contains("NifQ [Mo-3Fe-4S]"))
    );
}

#[test]
fn wave5_contact_3d_gating_enforces_seq_sep_and_falls_back_when_zero_couplings_pass() {
    use pvault_core::epistasis::{ColumnEpistasisCoupling, EpistasisColIndex, EpistasisGatingMode};

    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let (_, mut hoisted) = svc
        .build_hoisted_epistasis_table_with_clade_and_given_3d(ClusterId::ZERO, None, 12, 8, None)
        .expect("hoisted");
    let mut ca = vec![None; hoisted.centroid_residues.len()];
    (ca[0], ca[2], ca[5], ca[10]) = (
        Some([0.0, 0.0, 0.0]),
        Some([5.5, 0.0, 0.0]),
        Some([6.0, 0.0, 0.0]),
        Some([30.0, 0.0, 0.0]),
    );
    let mk_pair = |i: u16, j: u16, d: f32| ColumnEpistasisCoupling {
        col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(i).expect("ci")),
        col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(j).expect("cj")),
        raw_mi_bits: 0.45,
        mi_apc_bits: 0.32,
        potts_frob_apc: None,
        distance_angstroms: Some(d),
    };
    hoisted.epistasis_report.top_couplings = vec![mk_pair(0, 2, 5.5), mk_pair(0, 10, 30.0)];
    let mut fb = hoisted.clone();
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(&mut fb, &ca);
    assert_eq!(fb.gating_mode, EpistasisGatingMode::ApcBackgroundCorrected);
    assert_eq!(fb.epistasis_report.top_couplings.len(), 2);
    assert!(fb.contacts_3d.is_none());

    hoisted
        .epistasis_report
        .top_couplings
        .push(mk_pair(0, 5, 6.0));
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(&mut hoisted, &ca);
    assert_eq!(hoisted.gating_mode, EpistasisGatingMode::Contact3dGated);
    assert_eq!(hoisted.epistasis_report.top_couplings.len(), 1);
    assert_eq!(
        (
            hoisted.epistasis_report.top_couplings[0].col_i.raw(),
            hoisted.epistasis_report.top_couplings[0].col_j.raw()
        ),
        (0, 5)
    );
}

#[test]
fn test_wave6_flz13_apo_3d_tetrahedral_valence_4_and_rieske_disulfide() {
    let flz13 = parse_res(concat!(
        "MILERFEIEIDRVCSGLTIRIRSYVKYGSNTFKRSLVRSDGHSVGIELKLSSSNRGSVNSVDRTLLFPSSPSSSLTFPPP",
        "FDRICACSLNLPPLSPPSSSSVPKSLSRSTSMKSASALAPTVASSEETKKPEAPAPAPVVVESKPKVVESKSSCCLCDEV",
        "GKVPEESGVILVFCSAECRGPSAGDDDCDSRSRLSAGLGSFGSGSFGRGNSAGVFVF"
    ));
    let mut flz_atoms: Vec<BackboneResidueAtoms> = (0..flz13.len())
        .map(|i| place_atom_with_cb([(i as f32) * 3.8, 0.0, 25.0]))
        .collect();
    for (idx, cb) in [
        (153, [0.0, 0.0, 0.0]),
        (154, [-6.5, -6.5, -4.0]),
        (156, [8.0, 0.0, 0.0]),
        (173, [4.0, 6.93, 0.0]),
        (177, [4.0, 2.31, 6.53]),
    ] {
        flz_atoms[idx] = place_atom_with_cb(cb);
    }
    let flz_p3d = build_synthetic_precomputed_3d(&flz13, flz_atoms, None);
    let surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&flz_p3d),
        PolypeptideSlice::full_length(&flz13),
        Intent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("FLZ13 surface");
    assert_eq!(surf.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        surf.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![154, 157, 174, 178]
    );
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 155)
    );

    let rieske = parse_res("AAVPCTHLGCVVPLAGEEDGGVVCPCHGSAA");
    let mut r_atoms: Vec<BackboneResidueAtoms> = (0..rieske.len())
        .map(|i| place_atom_with_cb([(i as f32) * 3.8, 0.0, 20.0]))
        .collect();
    for (idx, cb) in [
        (4, [0.0, 0.0, 0.0]),
        (6, [3.8, 0.0, 0.0]),
        (23, [1.9, 3.3, 0.0]),
        (26, [1.9, 1.1, 3.1]),
        (9, [12.0, 0.0, 0.0]),
        (25, [12.0, 3.9, 0.0]),
    ] {
        r_atoms[idx] = place_atom_with_cb(cb);
    }
    let r_p3d = build_synthetic_precomputed_3d(&rieske, r_atoms, None);
    let r_surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&r_p3d),
        PolypeptideSlice::full_length(&rieske),
        Intent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("Rieske surface");
    assert_eq!(r_surf.disulfide_pairs.len(), 1);
    assert_eq!(
        (
            r_surf.disulfide_pairs[0].res_i_1based.get(),
            r_surf.disulfide_pairs[0].res_j_1based.get()
        ),
        (10, 26)
    );
}

#[test]
fn test_wave6_construct_fitness_abstains_below_90pct_centroid_identity() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let centroid = svc
        .reader()
        .unpack_centroid_profile(ClusterId::ZERO)
        .expect("centroid")
        .residues;
    let to_str = |rs: &[Residue]| -> String { rs.iter().map(|r| r.to_char()).collect() };
    let audit_anchored = |fasta: &str| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        svc.audit_construct(&q).expect("anchored")
    };

    let mut pm = centroid.clone();
    pm[0] = if pm[0] == Residue::A {
        Residue::V
    } else {
        Residue::A
    };
    let pm_s = to_str(&pm);
    assert!(
        audit_fasta(&svc, &format!(">pm\n{pm_s}")).chains[0]
            .construct_fitness
            .is_none()
    );
    assert!(
        audit_anchored(&format!(">pm\n{pm_s}")).chains[0]
            .construct_fitness
            .is_some()
    );
    assert!(
        audit_anchored(&format!(">tagged_pm\nMGSSHHHHHHSSENLYFQG{pm_s}")).chains[0]
            .construct_fitness
            .is_some()
    );

    let mut div = centroid;
    for (idx, r) in div.iter_mut().enumerate() {
        if idx % 5 == 2 {
            *r = if *r == Residue::A {
                Residue::S
            } else {
                Residue::A
            };
        }
    }
    let div_rep = audit_anchored(&format!(">ortholog\n{}", to_str(&div)));
    assert!(div_rep.chains[0].homolog_count > 0 && div_rep.chains[0].construct_fitness.is_none());
    assert_has_code_sev(
        &div_rep.all_diagnostics(),
        AuditSkippedCode::EpistasisFitnessSkipped,
        Sev::Skipped,
        "div_ortholog",
    );
}

#[test]
fn wave5_monomer_and_multimer_1d_ph74_crash_parity_and_retired_pi3d_code() {
    let fasta = ">sub_1d_crash\nMDKDKDKDKHHHHHHHHHHHGGSSAAGGSSAA\n>sub_acidic\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n";
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(fasta).with_include_curves(true))
        .expect("audit");
    assert_eq!(rep.chains.len(), 2);
    assert!(rep.chains[0].buf().in_precipitation_zone);

    let mono = build_test_chain_diagnostics(&rep.chains[0], Intent::Cytosolic, true, &[], &[]);
    assert_has_code_sev(
        &mono,
        AuditIssueCode::IsoelectricCrashPh74,
        Sev::Warning,
        "mono crash",
    );
    assert_no_code_str(&mono, "ISOELECTRIC_3D_SHIFT_CRASH", "retired pi3d");
    assert_no_code(
        &mono,
        AuditPassCode::BufferSolubilityPh74Pass,
        "no pass on crash",
    );

    let run_multi = |ch: &ChainViabilityDto| {
        TestDiagFixtureSpec::new(ch)
            .stoichiometry(ComplexStoichiometryKind::Heteromer)
            .raw_membrane_topo(MembraneNTermTopology::CytosolicInside)
            .pross(RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
            ))
            .serp(RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
            ))
            .emit_raw()
    };
    let mut multi_sink = crate::diagnostics::DiagnosticSink::new();
    for em in run_multi(&rep.chains[0]) {
        multi_sink.push_test_emission(em);
    }
    for em in run_multi(&rep.chains[1]) {
        multi_sink.push_test_emission(em);
    }
    let mut post_sink = crate::diagnostics::DiagnosticSink::new();
    let summaries: Vec<_> = rep.chains.iter().map(summary_from_test_chain).collect();
    crate::diagnostics::complex_buffer::emit_multimer_buffer_and_colysis_diagnostics(
        &summaries,
        ComplexStoichiometryKind::Heteromer,
        AuditPolicyContext::for_intent(Intent::Cytosolic),
        &mut multi_sink,
        &mut post_sink,
    );
    let multi_flat = flatten_check_emissions(&multi_sink.into_emissions(), &rep.chains);
    // Neutral+acidic heteromer where Chain #1 crashes at pH 7.40 MUST emit Info shift directive
    // (`COMPLEX_BUFFER_PH_CONFLICT`), NEVER `COMPLEX_BUFFER_PH_PASS` alongside `ISOELECTRIC_CRASH_PH74`!
    assert_has_code_sev(
        &multi_flat,
        AuditIssueCode::ComplexBufferPhConflict,
        Sev::Info,
        "neutral+acidic heteromer shift directive",
    );
    assert_no_code(
        &multi_flat,
        AuditPassCode::ComplexBufferPhPass,
        "must not emit COMPLEX_BUFFER_PH_PASS when subunit crashes at pH 7.40",
    );
    assert_has_code_sev(
        &multi_flat,
        AuditIssueCode::IsoelectricCrashPh74,
        Sev::Info,
        "multi demote",
    );
    assert_no_code_str(&multi_flat, "ISOELECTRIC_3D_SHIFT_CRASH", "multi retired");
}

#[test]
fn wave5_cropped_construct_hx3h_masks_excised_third_ligand_and_finds_retained() {
    let tpl_seq = parse_res("MKVHAALHKQFNPWYRSTVGDEKLNAMTVEQRW");
    let pi = core::f32::consts::PI;
    let mut atoms = synthesize_ideal_backbone(
        &tpl_seq,
        &vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), pi); tpl_seq.len()],
    );
    let mid = [
        f32::midpoint(atoms[3].cb[0], atoms[7].cb[0]),
        f32::midpoint(atoms[3].cb[1], atoms[7].cb[1]),
        f32::midpoint(atoms[3].cb[2], atoms[7].cb[2]),
    ];
    for (idx, target) in [
        (21usize, [mid[0] + 4.2, mid[1], mid[2]]),
        (29usize, [mid[0], mid[1] + 5.4, mid[2]]),
    ] {
        let a = &mut atoms[idx];
        let s = [
            target[0] - a.cb[0],
            target[1] - a.cb[1],
            target[2] - a.cb[2],
        ];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            (p[0], p[1], p[2]) = (p[0] + s[0], p[1] + s[1], p[2] + s[2]);
        }
    }
    let p3d = build_synthetic_precomputed_3d(&tpl_seq, atoms, None);
    let has_hx3h_anchor = |sl: PolypeptideSlice<'_>| {
        let sp = crate::surface_and_rescue::PrecomputedChainSpineCore::build(sl, Some(&p3d));
        sp.motif_metal_ligand_mask.get(3).copied().unwrap_or(false)
            && sp.motif_metal_ligand_mask.get(7).copied().unwrap_or(false)
            && sp
                .anchors
                .iter()
                .any(|a| a.start_pos <= 4 && a.end_pos >= 8)
    };
    assert!(has_hx3h_anchor(PolypeptideSlice::full_length(&tpl_seq)));
    assert!(!has_hx3h_anchor(PolypeptideSlice::with_termini(
        &tpl_seq[..16],
        SequenceTermini::INTACT_N
    )));
    let mut del = tpl_seq[..20].to_vec();
    del.extend_from_slice(&tpl_seq[23..]);
    assert!(has_hx3h_anchor(PolypeptideSlice::full_length(&del)));
}

#[test]
fn wave5_distant_curated_metal_clusters_preserve_intervening_internal_idr_linker() {
    let seq = parse_res(concat!(
        "MKVLIFWCAACIVCYKQFNPWYRSTVGD",
        "GSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGS",
        "MKVLIFWCAACIVCYKQFNPWYRSTVGDEKLN"
    ));
    let spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        PolypeptideSlice::full_length(&seq),
        None,
    );
    assert!(
        spine.soluble_core_crop.max_idr_span_len_q() >= 50 && !spine.soluble_core_crop.crop_applied
    );
}

fn assert_short_metal_3d_corroborated_vs_rod(
    seq_str: &str,
    placements: &[(usize, [f32; 3])],
    motif_id: &str,
    expected_ligands: usize,
) {
    let seq = parse_res(seq_str);
    let mut compact: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 3.8, 0.0, 25.0]))
        .collect();
    for &(idx, cb) in placements {
        compact[idx] = place_atom_with_cb(cb);
    }
    let p3d_ok = build_synthetic_precomputed_3d(&seq, compact, None);
    let surf_ok = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ok),
        PolypeptideSlice::full_length(&seq),
        Intent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("compact surface");
    assert_eq!(surf_ok.metal_coordinated_residues.len(), expected_ligands);

    let pi = std::f32::consts::PI;
    let rod_atoms = synthesize_ideal_backbone(
        &seq,
        &vec![(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); seq.len()],
    );
    let p3d_rod = build_synthetic_precomputed_3d(&seq, rod_atoms, None);
    let spine_rod = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        PolypeptideSlice::full_length(&seq),
        Some(&p3d_rod),
    );
    assert!(
        spine_rod
            .refuted_3d_metal_spans
            .iter()
            .any(|&(id, _)| id == motif_id)
    );
    let surf_rod =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d_rod),
            PolypeptideSlice::full_length(&seq),
            Intent::Cytosolic,
            &spine_rod,
            &[],
        )
        .surface_audit
        .expect("rod surface");
    assert!(surf_rod.metal_coordinated_residues.is_empty());
}

#[test]
fn batch5b_short_metal_spans_enforce_3d_geometry_and_reject_unfolded_rods() {
    assert_short_metal_3d_corroborated_vs_rod(
        "AAKLCSECISCSKVCAAKLAAKLAAGGAAGK",
        &[
            (4, [0.0, 0.0, 0.0]),
            (7, [7.0, 0.0, 0.0]),
            (10, [3.5, 6.06, 0.0]),
            (14, [3.5, 2.02, 5.72]),
        ],
        "fe4s4_ferredoxin",
        4,
    );
    assert_short_metal_3d_corroborated_vs_rod(
        "AAKLCNIQCNYCAAKLAAKLAAGGAAGKAAKL",
        &[
            (4, [0.0, 0.0, 0.0]),
            (8, [6.5, 0.0, 0.0]),
            (11, [3.25, 5.6, 0.0]),
        ],
        "radical_sam_cxxxcyyc",
        3,
    );
    assert_short_metal_3d_corroborated_vs_rod(
        "AAKLCKHVLCKACAAKLAAKLAAGGAAGKAAK",
        &[
            (4, [0.0, 0.0, 0.0]),
            (6, [5.5, 0.0, 0.0]),
            (9, [11.0, 4.0, 0.0]),
            (12, [15.0, 1.0, 0.0]),
        ],
        "ring_finger_c3hc4",
        4,
    );
}

#[test]
fn batch5b_orphan_construct_abstains_from_pross_without_synthetic_3di_priors() {
    let seq = parse_res("ALVWFILVWYALVWFILVWYALVWFILVWY");
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (single_clade, single_hoisted) =
        crate::rescue::build_single_sequence_clade_and_hoisted(&seq);
    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        residue_map: None,
        clade_profile: &single_clade,
        hoisted: &single_hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
    });
    assert!(
        priors
            .iter()
            .all(|p| !p.has_msa_coverage && p.aa_log2_odds.iter().all(|&v| !v.is_finite()))
    );
    for intent in [Intent::Cytosolic, Intent::Membrane] {
        let surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(&p3d),
            PolypeptideSlice::full_length(&seq),
            intent,
            &[],
        );
        let rescue = evaluate_standalone_3d_rescue_without_cluster(
            &seq,
            intent,
            Some(&p3d),
            &surf,
            &[],
            &[],
        );
        assert!(rescue.pross_rescue_mutations.is_empty());
    }
}

#[test]
fn batch5b_orphan_and_singleton_cys_scrub_requires_clade_mutability() {
    let mut seq = vec![Residue::A; 24];
    (seq[4], seq[10]) = (Residue::C, Residue::C);
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(5),
                hse_up: 1,
                coord_8a: 1,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(11),
                hse_up: 2,
                coord_8a: 1,
            },
        ],
        ..default_surface_audit()
    };
    let (singleton_clade, _) = crate::rescue::build_single_sequence_clade_and_hoisted(&seq);
    let aligned_all: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    assert!(
        !synth_cys_panel(
            "SINGLETON",
            &seq,
            &surf,
            &singleton_clade,
            &aligned_all,
            &[]
        )
        .iter()
        .any(|v| v.variant_id == "cys_scrubbed")
    );

    let (clade, mut partial_cols) = make_unconserved_cys_clade(&seq);
    partial_cols[4] = None;
    let panel = synth_cys_panel("UNALIGNED_POS5", &seq, &surf, &clade, &partial_cols, &[]);
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("C11 scrubs");
    assert_eq!(
        cys_var
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["C11S".to_owned()]
    );
}

#[test]
fn batch5b_structured_liability_motif_crop_and_protease_span() {
    let seq = parse_res("MAKRQKRAAAGSIIVAAAAAA");
    let poly = PolypeptideSlice::full_length(&seq);
    let motifs = partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            target_core_bounds: Some(cspan(1, 21)),
            mature_span: Some(cspan(1, 21)),
            pdom_sea_spans: &[cspan(1, 21)],
            ..default_motif_ctx(poly, Intent::Secreted)
        },
    );
    assert!(
        motifs
            .liability_motifs
            .iter()
            .any(|m| m.is_actionable_endogenous_protease() && m.span == Some(cspan(11, 15)))
    );
    let filtered = super::super::chain_eval::filter_liability_motifs_to_bounds(
        &motifs.liability_motifs,
        Some(cspan(1, 10)),
    );
    assert!(
        filtered
            .iter()
            .all(|m| m.span.is_none_or(|sp| sp.end_1based() <= 10))
    );
}

#[test]
fn rca4_cluster_id_clade_scope_respects_90pct_fitness_gate_and_preserves_dms_batch() {
    let centroid = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RasClade\n#=GF AC PF00071.1\nsp|P01119|RAS1_PHYPO {centroid}\n"
    );
    let alt_aas = *b"AVILSTNQ";
    for idx in 1..=15usize {
        let mut s = centroid.as_bytes().to_vec();
        for k in 0..14usize {
            let pos = (idx * 5 + k * 4) % 58;
            if pos != 11 {
                s[pos] = alt_aas[(idx + k) % alt_aas.len()];
            }
        }
        let _ = writeln!(sto, "MEM_{idx:02} {}", String::from_utf8(s).expect("utf8"));
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let mut ortho_b = centroid.as_bytes().to_vec();
    for pos in (0..54).step_by(3) {
        ortho_b[pos] = if ortho_b[pos] == b'A' { b'W' } else { b'A' };
    }
    let ortho_seq = String::from_utf8(ortho_b).expect("utf8");
    let batch_seqs = vec![mutate_ascii(&ortho_seq, &[(11, b'D')])];
    let mut q_div = ConstructAuditQuery::new(&ortho_seq);
    (
        q_div.cluster_selector,
        q_div.include_epistasis,
        q_div.dms_span,
        q_div.batch_construct_seqs,
    ) = (
        Some(ClusterSelector::ById(ClusterId::ZERO)),
        true,
        Some(cspan(10, 14)),
        Some(batch_seqs.as_slice()),
    );
    let rep_div = svc.audit_construct(&q_div).expect("div audit");
    assert!(rep_div.chains[0].construct_fitness.is_none());
    let div_diags = rep_div.all_diagnostics();
    let skip_d = find_code(&div_diags, AuditSkippedCode::EpistasisFitnessSkipped).expect("skip");
    assert!(skip_d.message.contains("RAS1_PHYPO") && skip_d.message.contains("90.0%"));
    assert!(
        rep_div.dms_window.is_some()
            && rep_div
                .batch_leaderboard
                .as_ref()
                .is_some_and(|b| !b.is_empty())
    );

    let near_seq = mutate_ascii(centroid, &[(11, b'D')]);
    let mut q_near = ConstructAuditQuery::new(&near_seq);
    (q_near.cluster_selector, q_near.include_epistasis) =
        (Some(ClusterSelector::ById(ClusterId::ZERO)), true);
    let rep_near = svc.audit_construct(&q_near).expect("near audit");
    let fit = rep_near.chains[0]
        .construct_fitness
        .as_ref()
        .expect("fitness");
    assert_eq!(
        fit.reference_accession.as_deref(),
        Some("sp|P01119|RAS1_PHYPO")
    );
    assert!(fit.reference_pct_id >= 95.0);
}

#[test]
fn test_wave_a1_furin_secreted_only_and_selenocysteine() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let furin_ok = ">furin_pos\nMDEKTAYIAKQRQISFVKSHFSRQRAKRSLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    let furin_pro = ">furin_pro\nMDEKTAYIAKQRQISFVKSHFSRQRAKRPLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    for (fasta, intent) in [
        (furin_ok, Intent::Cytosolic),
        (furin_ok, Intent::Membrane),
        (furin_ok, Intent::Secreted),
        (furin_pro, Intent::Secreted),
    ] {
        let rep = audit_with_intent(&svc, fasta, intent);
        assert_no_code(
            &rep.all_diagnostics(),
            AuditIssueCode::EndogenousProteaseCleavageSite,
            "furin",
        );
    }
    let seleno = ">seleno_chain\nMDEKTAYIAKQRQISFVKSHFSUQRLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    assert_has_code_sev(
        &audit_fasta(&svc, seleno).all_diagnostics(),
        AuditIssueCode::SelenocysteineUgaStopRisk,
        Sev::Warning,
        "seleno",
    );
    assert_no_code(
        &audit_fasta(&svc, furin_ok).all_diagnostics(),
        AuditIssueCode::SelenocysteineUgaStopRisk,
        "no_seleno",
    );
}

#[test]
fn test_wave_a1_ndegron_compartment_and_neo_nterm_gating() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let d_sec = audit_with_intent(
        &svc,
        ">f\nMDEKTAYIAKQRQISFVKSHFSRQRAKRSLEERLGLIEVQAPILSRVGDGTQDQLSGAEK",
        Intent::Secreted,
    )
    .all_diagnostics();
    assert_has_code_sev(
        &d_sec,
        AuditSkippedCode::NDegronSkipped,
        Sev::Skipped,
        "sec",
    );
    assert_no_code(&d_sec, AuditIssueCode::NDegronHalfLifeRisk, "sec");

    let d_mem = audit_with_intent(
        &svc,
        ">m\nMDDDDEEEEALLLLIIIIVVVVLLLLIIIIVVVAAAKKKRRRRRDEKTAYIAKQRQISFVK",
        Intent::Membrane,
    )
    .all_diagnostics();
    assert_has_code_sev(
        &d_mem,
        AuditSkippedCode::NDegronSkipped,
        Sev::Skipped,
        "mem_nout",
    );

    let d_mr = audit_fasta(
        &svc,
        ">mr\nMRDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLSGAEK",
    )
    .all_diagnostics();
    assert!(!has_code_sev(
        &d_mr,
        AuditIssueCode::NDegronHalfLifeRisk,
        Sev::Warning
    ));

    let d_phe = audit_fasta(
        &svc,
        ">phe\nMGSSHHHHHHSSGENLYFQFDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS",
    )
    .all_diagnostics();
    let phe_nd = find_code(&d_phe, AuditIssueCode::NDegronHalfLifeRisk).expect("phe");
    assert_eq!(phe_nd.severity, Sev::Info);
    assert!(phe_nd.message.contains("in vitro"));

    let cleaved_asp = ">asp\nMGSSHHHHHHSSGENLYFQDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS";
    let mut q_asp = ConstructAuditQuery::new(cleaved_asp);
    q_asp.host = ExpressionHost::Mammalian;
    let d_asp = svc.audit_construct(&q_asp).expect("asp").all_diagnostics();
    let asp_nd = find_code(&d_asp, AuditIssueCode::NDegronHalfLifeRisk).expect("asp_mam");
    assert_eq!(asp_nd.severity, Sev::Info);
    assert!(asp_nd.message.contains("in vitro"));
    assert_no_code(
        &audit_fasta(&svc, cleaved_asp).all_diagnostics(),
        AuditIssueCode::NDegronHalfLifeRisk,
        "asp_ecoli",
    );

    let mut q_asn = ConstructAuditQuery::new(
        ">asn\nMGSSHHHHHHSSGENLYFQNDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS",
    );
    q_asn.host = ExpressionHost::Mammalian;
    let d_asn = svc.audit_construct(&q_asn).expect("asn").all_diagnostics();
    assert_has_code_sev(
        &d_asn,
        AuditIssueCode::NDegronHalfLifeRisk,
        Sev::Info,
        "asn_mam",
    );
    assert!(!has_code_sev(
        &d_asn,
        AuditIssueCode::NDegronHalfLifeRisk,
        Sev::Warning
    ));

    let d_pro = audit_fasta(
        &svc,
        ">pro\nMGSSHHHHHHSSGWELQPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS",
    )
    .all_diagnostics();
    assert!(!has_code_sev(
        &d_pro,
        AuditIssueCode::NDegronHalfLifeRisk,
        Sev::Warning
    ));
}

pub(super) fn build_deep_clade_w12_test_service(
    centroid_col11_aa: u8,
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>, Vec<u8>) {
    let base = b"ACDEFGHIKLMWPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut centroid = base.to_vec();
    centroid[11] = centroid_col11_aa;
    let alt_aas = *b"AILMVSTNQEDKR";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DeepCladeA1\n#=GF AC PF99001.1\nMEM_000/1-60 {}\n",
        std::str::from_utf8(&centroid).expect("ascii")
    );
    for row in 1..200usize {
        let mut s = base.to_vec();
        let mut_pct = 20 + (row % 50);
        for (col, slot) in s.iter_mut().enumerate().take(60) {
            if col == 11 {
                continue;
            }
            let h = row
                .wrapping_mul(37)
                .wrapping_add(col.wrapping_mul(17))
                .wrapping_add((row ^ col).wrapping_mul(13));
            if h % 100 < mut_pct {
                *slot = alt_aas[(h / 7) % alt_aas.len()];
            }
        }
        let _ = writeln!(
            sto,
            "MEM_{row:03}/1-60 {}",
            String::from_utf8(s).expect("utf8")
        );
    }
    sto.push_str("//\n");
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service_in_dir(tmp.path(), &sto, Vec::new(), false);
    (tmp, svc, base.to_vec())
}

#[test]
fn test_wave_a1_unanchored_delta_e_scoping_impossible_site_and_x_centroid_parity() {
    use pvault_core::epistasis::MutationalEffectClass;

    let (_tmp, svc, base) = build_deep_clade_w12_test_service(b'W');
    let run = |s: &VaultService<LocalMmapStorage>, hdr: &str, bytes: &[u8]| {
        let fasta = format!(">{hdr}\n{}", std::str::from_utf8(bytes).expect("ascii"));
        let mut q = ConstructAuditQuery::new(&fasta);
        q.include_epistasis = true;
        s.audit_construct(&q).expect(hdr)
    };

    let mut wt_var = base.clone();
    (wt_var[0], wt_var[1]) = (b'V', b'L');
    if let Some(fit) = &run(&svc, "wt_var", &wt_var).chains[0].construct_fitness {
        assert_eq!(fit.effect_class, None);
    }

    let mut imp = base;
    imp[11] = b'D';
    let rep_imp = run(&svc, "imp_w12d", &imp);
    assert_eq!(
        rep_imp.chains[0]
            .construct_fitness
            .as_ref()
            .expect("fit")
            .effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    assert!(
        rep_imp.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(Pos1::get) == Some(12))
    );

    let (_tmp_x, svc_x, mut imp_x) = build_deep_clade_w12_test_service(b'X');
    imp_x[11] = b'D';
    let rep_x = run(&svc_x, "imp_w12d_x", &imp_x);
    assert_eq!(
        rep_x.chains[0]
            .construct_fitness
            .as_ref()
            .expect("fit_x")
            .effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
}

// --- CAID2 / 3D IDR, Holo Propagation, Small-Molecule Ligands, GSH & 4Fe-4S ---

fn compact_bundle_atoms(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let mut atoms = synthesize_ideal_backbone(
        residues,
        &vec![(-58.0 * pi / 180.0, -47.0 * pi / 180.0, pi); residues.len()],
    );
    for (idx, atom) in atoms.iter_mut().enumerate() {
        let (seg, rem) = (
            idx / 20,
            if (idx / 20) % 2 == 0 {
                idx % 20
            } else {
                19 - (idx % 20)
            },
        );
        let target = [
            ((seg % 3) as f32) * 5.2,
            ((seg / 3) as f32) * 5.2,
            (rem as f32) * 1.4,
        ];
        let s = [
            target[0] - atom.ca[0],
            target[1] - atom.ca[1],
            target[2] - atom.ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            (pt[0], pt[1], pt[2]) = (pt[0] + s[0], pt[1] + s[1], pt[2] + s[2]);
        }
    }
    atoms
}

fn single_chain_sto(acc: &str, seq: &str) -> String {
    format!("# STOCKHOLM 1.0\n#=GF ID TestFam\n{acc} {seq}\n//\n")
}

fn make_experimental_pdb_chain(
    seq: &str,
    atoms: Vec<BackboneResidueAtoms>,
    gap_runs: Vec<PolymerGapRun>,
) -> P3dChainInput {
    let mut ch = TestP3dChainSpec::new("4OBE_A", seq)
        .secondary("4OBE_A")
        .resolution(1.6)
        .quality(40)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    ch.state0_frame.gap_runs = gap_runs;
    ch
}

#[test]
fn pr3_caid2_kras_rigid_core_clears_while_afdb_disordered_tail_warns_and_1d_stays_info() {
    let tail55 = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP";
    let kras_tailed = format!("{}{tail55}", &KRAS_188[..165]);
    let res = parse_res(&kras_tailed);
    let mut atoms = compact_bundle_atoms(&res);
    for (k, atom) in atoms[165..].iter_mut().enumerate() {
        *atom = place_atom_with_cb([80.0 + (k as f32) * 3.8, 80.0, 80.0]);
    }
    let qv: Vec<u8> = (0..res.len())
        .map(|i| if i < 165 { 94 } else { 32 })
        .collect();
    let p3d_in = TestP3dChainSpec::afdb("AF-P01116-F1", &kras_tailed)
        .secondary("P01116")
        .quality(84)
        .quality_vec(qv)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    let sto = single_chain_sto("P01116", &kras_tailed);
    let fasta = format!(">KRAS\n{kras_tailed}");

    let svc_3d = open_sto_p3d_vault_unwarmed(&sto, vec![p3d_in]);
    let rep_3d = audit_fasta(&svc_3d, &fasta);
    assert!(rep_3d.chains[0].crop().trimmed_c_term_residues >= 40);
    let diags_3d = rep_3d.all_diagnostics();
    let idr_3d = find_code(&diags_3d, AuditIssueCode::LongDisorderedSegment).expect("3d idr");
    assert_eq!(idr_3d.severity, Sev::Warning);
    assert!(idr_3d.span.is_some_and(|sp| sp.start_1based() > 110));

    let svc_1d = open_sto_vault(&sto);
    let rep_1d = audit_fasta(&svc_1d, &fasta);
    assert_eq!(rep_1d.chains[0].crop().trimmed_c_term_residues, 0);
    assert_has_code_sev(
        &rep_1d.all_diagnostics(),
        AuditIssueCode::LongDisorderedSegment,
        Sev::Info,
        "1d idr",
    );
}

#[test]
fn pr3_caid2_experimental_pdb_proportional_gap_vs_engineered_insertion_and_truncated_overhang() {
    let n_lobe = format!("MEEDK{}", &KRAS_188[5..70]);
    let loop55 = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP";
    let c_lobe = &KRAS_188[70..140];
    let full_seq = format!("{n_lobe}{loop55}{c_lobe}");
    let modeled_seq = format!("{n_lobe}{c_lobe}");
    let modeled_atoms = compact_bundle_atoms(&parse_res(&modeled_seq));

    for (gap_len, expected_sev, ctx) in [
        (55u16, Sev::Warning, "pdb_gap"),
        (2u16, Sev::Info, "eng_ins"),
    ] {
        let ch = make_experimental_pdb_chain(
            &modeled_seq,
            modeled_atoms.clone(),
            vec![PolymerGapRun {
                atom_idx: 70,
                missing_residues: gap_len,
            }],
        );
        let svc = open_sto_p3d_vault_unwarmed(&single_chain_sto("4OBE_A", &full_seq), vec![ch]);
        let rep = audit_fasta(&svc, &format!(">Q\n{full_seq}"));
        assert_has_code_sev(
            &rep.all_diagnostics(),
            AuditIssueCode::LongDisorderedSegment,
            expected_sev,
            ctx,
        );
    }

    let trunc_q = format!("{modeled_seq}{loop55}");
    let ch_c = make_experimental_pdb_chain(&modeled_seq, modeled_atoms, Vec::new());
    let svc_c = open_sto_p3d_vault_unwarmed(&single_chain_sto("4OBE_A", &trunc_q), vec![ch_c]);
    let rep_c = audit_fasta(&svc_c, &format!(">Q\n{trunc_q}"));
    assert!(!rep_c.chains[0].crop().crop_applied);
    assert_has_code(
        &rep_c.all_diagnostics(),
        AuditSkippedCode::SolubleCoreCropSkipped,
        "trunc_crop",
    );
    assert_has_code_sev(
        &rep_c.all_diagnostics(),
        AuditIssueCode::LongDisorderedSegment,
        Sev::Info,
        "trunc_idr",
    );
}

#[test]
fn pr3_cofactor_3class_taxonomy_metal_artifact_proxy_pseudoenzyme_guard_and_apo_skip() {
    let mut seq = vec![Residue::A; 40];
    for i in [4usize, 7, 10, 13] {
        seq[i] = Residue::C;
    }
    (seq[25], seq[26]) = (Residue::D, Residue::K);
    let mut atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 15.0 + 100.0, 0.0, 0.0]))
        .collect();
    for (idx, cb) in [
        (4, [0.0, 0.0, 0.0]),
        (7, [5.0, 0.0, 0.0]),
        (10, [2.5, 4.3, 0.0]),
        (13, [2.5, 1.4, 4.1]),
        (25, [40.0, 0.0, 0.0]),
        (26, [44.0, 0.0, 0.0]),
    ] {
        atoms[idx] = place_atom_with_cb(cb);
    }
    let run = |codes: &[&[u8]], contacts: &[u16]| {
        let mut p3d = build_synthetic_precomputed_3d(&seq, atoms.clone(), None);
        p3d.resolved_3d.bound_cofactors = codes
            .iter()
            .map(|c| CofactorCode::from_ascii_const(c))
            .collect();
        p3d.resolved_3d.cofactor_contact_positions = contacts.to_vec();
        validate_holo_chain_cofactors(&p3d, &seq, false)
    };

    let kept = run(&[b"ZN", b"GDP", b"UPG", b"GOL"], &[4, 7, 10, 13]);
    assert_eq!(kept.verified_cofactors.len(), 3);
    for (label, cls) in [
        ("ZN", CofactorClass::ProstheticMetalOrRedox),
        ("GDP", CofactorClass::FoldingEssentialLigand),
        ("UPG", CofactorClass::ReversibleCatalyticSubstrate),
    ] {
        assert!(
            kept.verified_cofactors
                .iter()
                .any(|c| c.as_str() == label && c.classify_cofactor() == Some(cls))
        );
    }
    assert!(run(&[b"ZN"], &[25, 26]).verified_cofactors.is_empty());
    assert!(run(&[b"MG"], &[25, 26]).verified_cofactors.is_empty());
    let mg_gdp = run(&[b"MG", b"GDP"], &[25, 26]);
    assert_eq!(mg_gdp.verified_cofactors.len(), 2);
    assert!(
        mg_gdp
            .verified_cofactors
            .iter()
            .all(|c| c.classify_cofactor() == Some(CofactorClass::FoldingEssentialLigand))
    );
}

#[test]
fn pr3_holo_pdb100_propagation_vs_pseudoenzyme_abstention_and_apo_skip() {
    let wt_str = "MKTAYIAKQRDEKHCDVSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let wt_res = parse_res(wt_str);
    let mut pseudo_b = wt_str.as_bytes().to_vec();
    pseudo_b[10..16].copy_from_slice(b"AGAGAG");
    let pseudo_str = String::from_utf8(pseudo_b).expect("utf8");

    let wt_atoms = compact_bundle_atoms(&wt_res);
    let mut holo_atoms = wt_atoms.clone();
    for (k, idx) in (10..16).enumerate() {
        let ang = (k as f32) * 1.05;
        holo_atoms[idx] = place_atom_with_cb([3.0 * ang.cos(), 3.0 * ang.sin(), 0.0]);
    }
    let chains = vec![
        TestP3dChainSpec::afdb("AF-P99999-F1", wt_str)
            .secondary("P99999")
            .quality(92)
            .geometry(TestBackboneGeometry::CustomAtoms(wt_atoms))
            .build(),
        TestP3dChainSpec::new("6HLO_A", wt_str)
            .secondary("6HLO_A")
            .resolution(1.8)
            .quality(36)
            .geometry(TestBackboneGeometry::CustomAtoms(holo_atoms))
            .cofactors(
                vec![
                    CofactorCode::from_ascii_const(b"MG"),
                    CofactorCode::from_ascii_const(b"GDP"),
                    CofactorCode::from_ascii_const(b"GOL"),
                ],
                vec![10, 11, 12, 13, 14, 15],
            )
            .build(),
    ];
    let svc = open_sto_p3d_vault_unwarmed(&single_chain_sto("P99999", wt_str), chains);

    let wt_fasta = format!(">WT\n{wt_str}");
    let mut q_wt = ConstructAuditQuery::new(&wt_fasta);
    q_wt.include_rescue = true;
    let rep_wt = svc.audit_construct(&q_wt).expect("WT holo");
    assert!(
        rep_wt
            .cofactors
            .iter()
            .any(|c| c.label == "GDP" && c.cofactor_class == CofactorClass::FoldingEssentialLigand)
    );
    assert!(!rep_wt.cofactors.iter().any(|c| c.label == "GOL"));
    let wt_d = rep_wt.all_diagnostics();
    assert_has_code(
        &wt_d,
        AuditIssueCode::CofactorBufferStabilityHint,
        "wt_holo",
    );
    assert_no_code_str(&wt_d, "APO_NO_COFACTOR_PASS", "wt_holo");
    assert_eq!(
        rep_wt.chains[0]
            .surface_audit
            .as_ref()
            .expect("surf")
            .protected_interface_residues_count,
        0
    );

    let rep_p = audit_fasta(&svc, &format!(">PSEUDO\n{pseudo_str}"));
    assert!(rep_p.cofactors.is_empty());
    let pd = rep_p.all_diagnostics();
    assert_has_code_sev(
        &pd,
        AuditSkippedCode::CofactorCheckSkipped,
        Sev::Skipped,
        "pseudo",
    );
    assert_no_code_str(&pd, "APO_NO_COFACTOR_PASS", "pseudo");
}

#[test]
fn pr3_cofactor_pocket_mask_protects_pross_without_inflating_interface_count_and_singleton_neff_skips()
 {
    let seq = parse_res("ALVWFILVWYALVWFILVWYALVWFILVWY");
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (clade, hoisted) = crate::rescue::build_single_sequence_clade_and_hoisted(&seq);
    let mut pocket_mask = vec![false; seq.len()];
    pocket_mask[5] = true;
    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        residue_map: None,
        clade_profile: &clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: Some(FrameMaskRef::new(&pocket_mask)),
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
    });
    assert!(priors[5].is_protected_site && !priors[4].is_protected_site);

    let wt = &KRAS_188[..60];
    let pt_str = mutate_ascii(wt, &[(11, b'D')]);
    let svc = open_sto_vault(&single_chain_sto("SINGLETON_1", wt));
    let pt_fasta = format!(">SINGLE_MUT\n{pt_str}");
    let mut q = ConstructAuditQuery::new(&pt_fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("singleton");
    assert!(rep.chains[0].construct_fitness.is_none());
    let rep_diags = rep.all_diagnostics();
    let ep_skip =
        find_code(&rep_diags, AuditSkippedCode::EpistasisFitnessSkipped).expect("ep skip");
    assert_eq!(ep_skip.severity, Sev::Skipped);
    assert!(ep_skip.message.contains("<= 1.5"));

    let mut fes_chain = rep.chains[0].clone();
    fes_chain.cofactors = vec![
        CofactorAnnotationDto::new(
            "SF4".to_owned(),
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        ),
        CofactorAnnotationDto::new(
            "UPG".to_owned(),
            CofactorClass::ReversibleCatalyticSubstrate,
            CofactorProvenance::PdbHolo,
            true,
        ),
    ];
    let mut out_diags = DiagnosticSink::new();
    let cofs = crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&[
        summary_from_test_chain(&fes_chain),
    ]);
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &cofs,
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
        &mut out_diags,
    );
    let flat_out = flatten_check_emissions(
        &out_diags.into_emissions(),
        std::slice::from_ref(&fes_chain),
    );
    assert_has_code_sev(
        &flat_out,
        AuditIssueCode::FeSClusterO2LabileWarn,
        Sev::Warning,
        "sf4",
    );
    assert_has_code_sev(
        &flat_out,
        AuditIssueCode::CofactorSubstrateNote,
        Sev::Info,
        "upg",
    );
}

#[test]
fn pr3_cys_scrubbed_respects_cofactor_pocket_mask_and_short_low_plddt_preserves_1d_span() {
    let seq = parse_res("AAAAACAAAAACAAAAACAAAAACAAAAAA");
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(6),
                hse_up: 1,
                coord_8a: 5,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(12),
                hse_up: 1,
                coord_8a: 5,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        ..default_surface_audit()
    };
    let (clade, aligned_cols) = make_unconserved_cys_clade(&seq);
    let mut pocket_mask = vec![false; seq.len()];
    pocket_mask[5] = true;
    let panel = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::new(&pocket_mask),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &CropDecision::NotNeeded,
        protected_cys: VariantProtectedCys::NONE,
    });
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed");
    assert_eq!(
        cys_var
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["C12S".to_owned()]
    );
    assert_eq!(surf.protected_interface_residues_count, 0);

    let seq100 = parse_res(&"A".repeat(100));
    let mut plddt = vec![90u8; 100];
    plddt[20..30].fill(35);
    plddt[75..100].fill(35);
    let mut p3d_ctx = build_synthetic_precomputed_3d(
        &seq100,
        synthesize_compact_globular_backbone(&seq100),
        None,
    );
    p3d_ctx.resolved_3d.ensemble.state0.quality_q = plddt;
    let proj = AtomConstructProjection::build(&p3d_ctx, &seq100);
    let mut crop100 = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq100));
    let mut span_1d = topo_span(TopologySpanKind::LowComplexityIdr, 1, 55, 0.7);
    span_1d.provenance = Some(pvault_core::biophysics::DisorderSpanProvenance::Fallback1d);
    crop100.topology_spans = vec![span_1d];
    let (crop100, confirmed) =
        run_4layer_confirmed_3d_idr_for_test(&seq100, &crop100, p3d_ctx, &proj);
    assert_eq!(confirmed, vec![cspan(76, 100)]);
    let idr_spans: Vec<ConstructSpan1> = crop100
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        .map(|s| s.span)
        .collect();
    assert_eq!(idr_spans, vec![cspan(76, 100)]);
}

#[test]
fn pr4_experimental_pdb_verified_terminal_seqres_overhang_promotes_to_confirmed_3d_while_excluding_tags()
 {
    let tail = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP";
    let core_seq = &KRAS_188[..140];
    let modeled_atoms = compact_bundle_atoms(&parse_res(core_seq));
    let full_construct = format!("MHHHHHH{tail}{core_seq}{tail}");
    let sto = single_chain_sto("4OBE_A", &format!("{tail}{core_seq}{tail}"));

    let tmp = tempfile::tempdir().expect("tmp verified");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    let pv_path = tmp.path().join("test.pvault");
    vw.finish(&pv_path).expect("pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    let p3d_path = tmp.path().join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    let prepared = StructureVaultWriter::prepare_chain_input(make_experimental_pdb_chain(
        core_seq,
        modeled_atoms.clone(),
        Vec::new(),
    ))
    .expect("prep")
    .with_seqres_metrics(250, 55);
    pw.add_prepared_chain(prepared).expect("add");
    pw.finish(&p3d_path).expect("p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d"),
    );
    let svc_ver = VaultService::new(reader).with_structure_vault(p3d);

    let rep_ver = audit_fasta(&svc_ver, &format!(">PDB_SEQRES\n{full_construct}"));
    let warns: Vec<_> = rep_ver
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code == AuditIssueCode::LongDisorderedSegment && d.severity == Sev::Warning)
        .collect();
    assert!(!warns.is_empty());
    assert!(
        warns
            .iter()
            .all(|d| d.span.is_none_or(|s| s.start().get() >= 8))
    );

    let svc_trunc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![make_experimental_pdb_chain(
            core_seq,
            modeled_atoms,
            Vec::new(),
        )],
    );
    let rep_trunc = audit_fasta(&svc_trunc, &format!(">PDB_TRUNC\n{full_construct}"));
    assert!(!has_code_sev(
        &rep_trunc.all_diagnostics(),
        AuditIssueCode::LongDisorderedSegment,
        Sev::Warning
    ));
}

fn build_curated_sp_test_vault(
    dir: &Path,
    entries: &[(&str, &str, &[Residue], bool)],
) -> Arc<VaultReader<LocalMmapStorage>> {
    use pvault_core::types::{EntropyBin, RawSeqBiophys};
    use pvault_storage::writer::{CuratedSignalPeptideMode, IngestCluster, IngestMember};

    let pv_path = dir.join("sprot_curated.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic)
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    for (idx, &(acc, desc, residues, has_sp)) in entries.iter().enumerate() {
        let mut member = IngestMember::centroid(
            acc.to_owned(),
            desc.to_owned(),
            TaxId::new(9606),
            u16::try_from(residues.len()).expect("len"),
        );
        member.pre_biophys = Some(RawSeqBiophys::from_polypeptide_with_sp_override(
            PolypeptideSlice::full_length(residues),
            SignalPeptideOverride::Curated {
                has_signal_peptide: has_sp,
                cleavage_end: None,
            },
        ));
        let fam = format!("Curated{idx}");
        vw.add_cluster(IngestCluster {
            family_accession: fam.clone(),
            family_id_name: fam,
            col_entropy_bins: vec![EntropyBin::from_u2(0); residues.len()],
            centroid: residues.to_vec(),
            members: vec![member],
        })
        .expect("add curated");
    }
    vw.finish(&pv_path).expect("finish");
    Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"))
}

#[test]
fn phase3b_curated_swissprot_sp_vault_does_not_override_1d_hmm_or_create_mutant_cliff() {
    // INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2: curated Swiss-Prot SP flags must NEVER silently flip,
    // boost (+9), or suppress (-9) de novo 1D HMM SP predictions on exact matches, and exact WT
    // vs. mature-core 1-distant-mutant sequences must produce identical SP verdicts.
    let seq_non_sp = format!("MEEDKTSPGQ{}", &KRAS_188[10..150]);
    let res_non_sp = parse_res(&seq_non_sp);
    assert!(
        !compute_soluble_core_crop(PolypeptideSlice::full_length(&res_non_sp))
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide)
    );
    let seq_with_sp = format!("MKKLLVLALLLLVSAQAEDEQ{}", &KRAS_188[21..150]);
    let res_with_sp = parse_res(&seq_with_sp);
    let expected_sp_pos = compute_soluble_core_crop(PolypeptideSlice::full_length(&res_with_sp))
        .signal_peptide_cleavage_pos
        .expect("de novo 1D HMM detects SP");

    let tmp = tempfile::tempdir().expect("curated tmp");
    let reader = build_curated_sp_test_vault(
        tmp.path(),
        &[
            // Deliberately invert curated flags relative to de novo 1D HMM
            ("P99901", "Curated SP pos on non-SP", &res_non_sp, true),
            ("P99902", "Curated SP neg on SP", &res_with_sp, false),
        ],
    );
    assert!(reader.has_curated_signal_peptide());
    let svc = VaultService::new(reader);

    // 1. Exact match with curated `has_sp=true` MUST NOT flip de novo SP-negative sequence to SP+
    let rep_a = audit_fasta(&svc, &format!(">A\n{seq_non_sp}"));
    let ch_a = &rep_a.chains[0];
    assert!(!ch_a.has_signal_peptide);
    assert_eq!(ch_a.signal_peptide_cleavage_pos, None);
    assert_no_code(
        &rep_a.all_diagnostics(),
        AuditIssueCode::SignalPeptideInCytosolic,
        "non_sp_exact",
    );

    // 2. Exact match with curated `has_sp=false` MUST NOT suppress de novo SP-positive sequence
    let rep_b = audit_fasta(&svc, &format!(">B\n{seq_with_sp}"));
    let ch_b = &rep_b.chains[0];
    assert!(ch_b.has_signal_peptide);
    assert_eq!(ch_b.signal_peptide_cleavage_pos, Some(expected_sp_pos));
    assert_has_code(
        &rep_b.all_diagnostics(),
        AuditIssueCode::SignalPeptideInCytosolic,
        "sp_exact",
    );

    // 3. Mature-core 1-distant mutant (pos1 = 91, well past 70-aa N-term window) MUST match exact WT
    let mut mut_non_sp = seq_non_sp.as_bytes().to_vec();
    mut_non_sp[90] = if mut_non_sp[90] == b'V' { b'I' } else { b'V' };
    let rep_a_mut = audit_fasta(
        &svc,
        &format!(
            ">A_MUT\n{}",
            std::str::from_utf8(&mut_non_sp).expect("utf8")
        ),
    );
    assert_eq!(
        rep_a_mut.chains[0].has_signal_peptide,
        ch_a.has_signal_peptide
    );
    assert_eq!(
        rep_a_mut.chains[0].signal_peptide_cleavage_pos,
        ch_a.signal_peptide_cleavage_pos
    );

    let mut mut_with_sp = seq_with_sp.as_bytes().to_vec();
    mut_with_sp[90] = if mut_with_sp[90] == b'V' { b'I' } else { b'V' };
    let rep_b_mut = audit_fasta(
        &svc,
        &format!(
            ">B_MUT\n{}",
            std::str::from_utf8(&mut_with_sp).expect("utf8")
        ),
    );
    assert_eq!(
        rep_b_mut.chains[0].has_signal_peptide,
        ch_b.has_signal_peptide
    );
    assert_eq!(
        rep_b_mut.chains[0].signal_peptide_cleavage_pos,
        ch_b.signal_peptide_cleavage_pos
    );
}

#[test]
fn phase3b_reviewed_reference_fallback_pdom_never_clamps_predicted_sp() {
    // INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2: exact-sequence `reviewed_ref_hint.domains` fallback
    // carries `PdomSpanOrigin::ReviewedExactReferenceFallback` and must NEVER feed
    // `evaluate_chain_predicted_sp_clamp`, guaranteeing 0.0000 SP flip rate between exact WT and
    // mature-core 1-distant mutants even when a reviewed-vault Pfam domain starts inside `1..=15`.
    use crate::linkers_orthologs::{PdomSpanOrigin, PreDomakPdomResult};
    use pvault_core::types::{EntropyBin, VaultEntityKind};
    use pvault_storage::writer::{IngestCluster, IngestMember};

    let seq_with_sp = format!("MKKLLVLALLLLVSAQAEDEQ{}", &KRAS_188[21..150]);
    let res_with_sp = parse_res(&seq_with_sp);
    let len_u16 = u16::try_from(res_with_sp.len()).expect("len");
    let raw_sp = compute_soluble_core_crop(PolypeptideSlice::full_length(&res_with_sp))
        .signal_peptide_cleavage_pos
        .expect("de novo SP");

    let tmp = tempfile::tempdir().expect("tmp");
    // Unreviewed primary vault has NO `.pdom` match (accession `UR_NOVEL_1`)
    let primary_path = tmp.path().join("primary_unrev.pvault");
    let mut pw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    pw.add_cluster(IngestCluster {
        family_accession: "UR_NOVEL".to_owned(),
        family_id_name: "Novel".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; res_with_sp.len()],
        centroid: res_with_sp.clone(),
        members: vec![IngestMember::centroid(
            "UR_NOVEL_1".to_owned(),
            "Unreviewed".to_owned(),
            None,
            len_u16,
        )],
    })
    .expect("cluster");
    pw.finish(&primary_path).expect("finish");

    // Reviewed reference vault has exact match `P88888` WITH a domain vault entry `P88888/5-120`
    // (which WOULD retract the SP if allowed to enter `evaluate_chain_predicted_sp_clamp`!)
    let sprot_reader = build_curated_sp_test_vault(
        tmp.path(),
        &[("P88888", "Reviewed ref", &res_with_sp, false)],
    );
    let dom_path = tmp.path().join("pfam_ref.pvault");
    let mut dw = VaultWriter::new(TopologyMode::Monolithic);
    let dom_len = u16::try_from(120 - 5 + 1).expect("dom len");
    dw.add_cluster(IngestCluster {
        family_accession: "PF00001".to_owned(),
        family_id_name: "EarlyDomain".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; usize::from(dom_len)],
        centroid: res_with_sp[4..120].to_vec(),
        members: vec![IngestMember::centroid(
            "P88888/5-120".to_owned(),
            "EarlyDomain".to_owned(),
            None,
            dom_len,
        )],
    })
    .expect("dom cluster");
    dw.finish(&dom_path).expect("dom finish");
    let dom_reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&dom_path).expect("mmap dom")).expect("open dom"),
    );

    assert_eq!(
        PreDomakPdomResult::default().origin,
        PdomSpanOrigin::HomologyProjected
    );

    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&primary_path).expect("mmap")).expect("open"),
    ))
    .with_reviewed_reference_vault(sprot_reader)
    .with_domain_vaults(vec![dom_reader]);

    let rep_wt = audit_fasta(&svc, &format!(">WT\n{seq_with_sp}"));
    let mut mut_bytes = seq_with_sp.as_bytes().to_vec();
    mut_bytes[90] = if mut_bytes[90] == b'V' { b'I' } else { b'V' };
    let rep_mut = audit_fasta(
        &svc,
        &format!(">MUT\n{}", std::str::from_utf8(&mut_bytes).expect("utf8")),
    );
    assert!(
        rep_wt.chains[0].has_signal_peptide,
        "ReviewedExactReferenceFallback .pdom span must not retract de novo SP on exact WT"
    );
    assert_eq!(rep_wt.chains[0].signal_peptide_cleavage_pos, Some(raw_sp));
    assert_eq!(
        rep_wt.chains[0].has_signal_peptide,
        rep_mut.chains[0].has_signal_peptide
    );
    assert_eq!(
        rep_wt.chains[0].signal_peptide_cleavage_pos,
        rep_mut.chains[0].signal_peptide_cleavage_pos
    );
}

#[test]
fn req1_confirmed_3d_precedence_micro_gap_bridging_and_mixed_union_info() {
    use pvault_core::biophysics::DisorderSpanProvenance;

    let seq = parse_res(&"A".repeat(100));
    let mut plddt = vec![92u8; 100];
    plddt[0..28].fill(35);
    plddt[28..31].fill(55);
    plddt[31..60].fill(35);
    let mut p3d_ctx =
        build_synthetic_precomputed_3d(&seq, synthesize_compact_globular_backbone(&seq), None);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q = plddt;
    let proj = AtomConstructProjection::build(&p3d_ctx, &seq);
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let mk_idr = |s: u16, e: u16, peak: f32, prov: DisorderSpanProvenance| {
        let mut t = topo_span(TopologySpanKind::LowComplexityIdr, s, e, peak);
        t.provenance = Some(prov);
        t
    };
    crop.topology_spans = vec![mk_idr(1, 65, 1.52, DisorderSpanProvenance::Fallback1d)];
    let (crop, confirmed) = run_4layer_confirmed_3d_idr_for_test(&seq, &crop, p3d_ctx, &proj);
    assert_eq!(
        (confirmed, crop.max_idr_span_len()),
        (vec![cspan(1, 60)], 60)
    );
    assert!(
        crop.topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::LowComplexityIdr
                && s.span == cspan(1, 60)
                && s.provenance == Some(DisorderSpanProvenance::Confirmed3d))
    );
    assert!(
        !crop
            .topology_spans
            .iter()
            .any(|s| s.provenance == Some(DisorderSpanProvenance::Fallback1d)
                && s.span.overlaps(cspan(1, 60)))
    );

    // Mixed union >= 50 aa with < 50 aa Confirmed3d emits Info, never Pass or Warning.
    let seq120 = parse_res(&"A".repeat(120));
    for (spans, exp_len) in [
        (
            vec![
                mk_idr(10, 44, 1.0, DisorderSpanProvenance::Confirmed3d),
                mk_idr(45, 69, 1.0, DisorderSpanProvenance::Fallback1d),
            ],
            60usize,
        ),
        (
            vec![
                mk_idr(10, 39, 1.0, DisorderSpanProvenance::Confirmed3d),
                mk_idr(40, 59, 1.0, DisorderSpanProvenance::Fallback1d),
                mk_idr(60, 89, 1.0, DisorderSpanProvenance::Confirmed3d),
            ],
            80,
        ),
    ] {
        let mut c = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq120));
        c.topology_spans = spans;
        let mut ch = make_minimal_chain_dto(&seq120);
        ch.longest_idr = c.max_idr_span_len();
        assert_eq!(usize::from(ch.longest_idr), exp_len);
        ch.soluble_core_crop = Some(c);
        let diags = build_test_chain_diagnostics(&ch, Intent::Cytosolic, false, &[], &[]);
        assert_has_code_sev(
            &diags,
            AuditIssueCode::LongDisorderedSegment,
            Sev::Info,
            "mixed_union",
        );
        assert_no_code(
            &diags,
            AuditPassCode::GlobularOrderAndHydropathyPass,
            "mixed_union",
        );
    }
}

#[test]
fn req2_terminal_15aa_ssot_afdb_and_pdb_seqres_and_soluble_core_crop_available() {
    use pvault_core::biophysics::DisorderSpanProvenance;

    let seq = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(5));
    let atoms = synthesize_compact_globular_backbone(&seq);
    let mut plddt = vec![92u8; 100];
    plddt[82..100].fill(35);
    plddt[30..48].fill(35);
    let mut afdb_ctx = build_synthetic_precomputed_3d(&seq, atoms.clone(), None);
    afdb_ctx.resolved_3d.ensemble.state0.quality_q = plddt;
    let afdb_proj = AtomConstructProjection::build(&afdb_ctx, &seq);
    let afdb_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let (afdb_crop, afdb_confirmed) =
        run_4layer_confirmed_3d_idr_for_test(&seq, &afdb_crop, afdb_ctx, &afdb_proj);
    assert_eq!(afdb_confirmed, vec![cspan(83, 100)]);
    assert!(
        afdb_crop
            .topology_spans
            .iter()
            .any(|s| s.span == cspan(83, 100)
                && s.provenance == Some(DisorderSpanProvenance::Confirmed3d))
    );

    let mut pdb_ctx = build_synthetic_precomputed_3d(&seq[..82], atoms[..82].to_vec(), None);
    let r = &mut pdb_ctx.resolved_3d;
    (
        r.structure_source,
        r.mean_plddt,
        r.mean_b_factor,
        r.seqres_c_tail,
    ) = (Some(StructureSource::WwPdb), None, Some(20.0), 18);
    r.ensemble.state0.quality_q = vec![40u8; 82];
    let pdb_proj = AtomConstructProjection::build(&pdb_ctx, &seq);
    let pdb_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let (_, pdb_confirmed) =
        run_4layer_confirmed_3d_idr_for_test(&seq, &pdb_crop, pdb_ctx, &pdb_proj);
    assert_eq!(pdb_confirmed, vec![cspan(83, 100)]);

    let mut ch = make_minimal_chain_dto(&seq);
    let c = ch.soluble_core_crop.as_mut().expect("crop");
    (
        c.crop_applied,
        c.recommended_span,
        c.trimmed_c_term_residues,
    ) = (true, Some(cspan(1, 82)), 18);
    let raw_diags = build_test_chain_diagnostics(&ch, Intent::Cytosolic, false, &[], &[]);
    let avail =
        find_code(&raw_diags, AuditIssueCode::SolubleCoreCropAvailable).expect("crop avail");
    assert_eq!(
        (
            avail.severity,
            avail.action_kind.as_deref(),
            avail.action_payload.as_deref()
        ),
        (Sev::Info, Some("crop_core"), Some("1:82"))
    );
}

#[test]
fn req3_small_molecule_ligand_routing_motif1d_provenance_and_pocket_mask() {
    use CofactorClass as Cls;
    use CofactorProvenance as Prov;
    let mk = |l: &str, c, p, v| CofactorAnnotationDto::new(l.to_owned(), c, p, v);
    let seq = parse_res(&"A".repeat(60));
    let collect = |lists: &[Vec<CofactorAnnotationDto>]| {
        let summaries: Vec<_> = lists
            .iter()
            .map(|cofs| {
                let mut ch = make_minimal_chain_dto(&seq);
                ch.cofactors.clone_from(cofs);
                summary_from_test_chain(&ch)
            })
            .collect();
        let mut diags = DiagnosticSink::new();
        let cofs =
            crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&summaries);
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
            &cofs,
            pvault_core::biophysics::EffectiveExpressionHost::EColi,
            &mut diags,
        );
        (cofs, flatten_check_emissions(&diags.into_emissions(), &[]))
    };

    let (otsa_cofs, otsa_d) = collect(&[vec![
        mk(
            "UDP",
            Cls::ReversibleCatalyticSubstrate,
            Prov::PdbHolo,
            true,
        ),
        mk(
            "VDO",
            Cls::SmallMoleculeLigandOrInhibitor,
            Prov::PdbHolo,
            true,
        ),
    ]]);
    assert!(
        otsa_cofs
            .iter()
            .any(|c| c.label == "VDO" && c.cofactor_class == Cls::SmallMoleculeLigandOrInhibitor)
    );
    let sub = find_code(&otsa_d, AuditIssueCode::CofactorSubstrateNote).expect("UDP note");
    assert!(sub.message.contains("UDP") && !sub.message.contains("VDO"));

    // INV-AUDIT-RETIRE-LIGAND-NOTE-2: unclassified small-molecule ligands stay in `cofactors[]`
    // (preserving 3D pocket protection) without emitting an issue or false COFACTOR_CHECK_SKIPPED.
    let (inh_cofs, inh_d) = collect(&[vec![mk(
        "STI",
        Cls::SmallMoleculeLigandOrInhibitor,
        Prov::PdbHolo,
        true,
    )]]);
    assert!(
        inh_cofs
            .iter()
            .any(|c| c.label == "STI" && c.cofactor_class == Cls::SmallMoleculeLigandOrInhibitor)
    );
    assert!(
        inh_d.is_empty(),
        "Small-molecule-only ligand must emit zero issues and zero false skipped: {inh_d:?}"
    );

    let (_, leak_d) = collect(&[
        vec![mk(
            "GATA / FCS-Like C4 Zinc Finger",
            Cls::ProstheticMetalOrRedox,
            Prov::Motif1d,
            false,
        )],
        vec![mk(
            "ATP",
            Cls::ReversibleCatalyticSubstrate,
            Prov::PdbHolo,
            true,
        )],
    ]);
    assert!(
        find_code(&leak_d, AuditIssueCode::CofactorSupplementationHint)
            .expect("hint")
            .message
            .contains("candidate(s) detected")
    );

    let (ec_cofs, ec_d) = collect(&[vec![mk(
        "EC 2.7.11.1",
        Cls::SmallMoleculeLigandOrInhibitor,
        Prov::Motif1d,
        false,
    )]]);
    assert_eq!(ec_cofs.len(), 1);
    assert!(ec_d.is_empty());
}

#[test]
fn req3_small_molecule_inhibitor_populates_pocket_mask_and_rescues_mg() {
    let mut seq40 = parse_res(&"A".repeat(40));
    (seq40[5], seq40[6]) = (Residue::D, Residue::E);
    let mut atoms: Vec<BackboneResidueAtoms> = (0..40)
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    atoms[6].cb = [atoms[5].cb[0] + 4.0, 0.0, 0.0];
    let mut p3d = build_synthetic_precomputed_3d(&seq40, atoms, None);
    p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"VDO"),
        CofactorCode::from_ascii_const(b"MG"),
    ];
    p3d.resolved_3d.cofactor_contact_positions = vec![5, 6];
    let res = validate_holo_chain_cofactors(&p3d, &seq40, false);
    assert!(
        res.verified_cofactors.iter().any(|c| c.as_str() == "VDO")
            && res.verified_cofactors.iter().any(|c| c.as_str() == "MG")
    );
    assert!(
        res.cofactor_pocket_mask.as_bool_slice()[5] && res.cofactor_pocket_mask.as_bool_slice()[6]
    );
}

#[test]
fn edge_case_4_trimmed_terminal_disulfide_masks_only_cropped_cys_in_wt_cropped_core() {
    use pvault_core::biophysics::evaluate_isoelectric_buffer_audit_with_masked_cys;

    let raw_seq = parse_res("MCAAACAAGGGGGGGGGGGGMKELQACGRCGAVWSTHLDPCKKCGYVQNAERLKTGDFIY");
    assert_eq!(raw_seq.len(), 60);
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&raw_seq));
    (
        crop.crop_applied,
        crop.recommended_span,
        crop.trimmed_n_term_residues,
    ) = (true, Some(cspan(21, 60)), 20);
    assert_eq!(
        evaluate_isoelectric_buffer_audit_with_masked_cys(&raw_seq[20..60], 4)
            .non_titratable_cys_masked,
        4
    );
    assert_eq!(
        evaluate_isoelectric_buffer_audit_with_masked_cys(&raw_seq[20..60], 6)
            .non_titratable_cys_masked,
        4
    );

    let mut raw_seq2 = raw_seq;
    (raw_seq2[21], raw_seq2[22]) = (Residue::C, Residue::C);
    let cropped_buf2 = evaluate_isoelectric_buffer_audit_with_masked_cys(&raw_seq2[20..60], 4);
    let over_buf2 = evaluate_isoelectric_buffer_audit_with_masked_cys(&raw_seq2[20..60], 6);
    assert_ne!(
        cropped_buf2.active_pi.to_bits(),
        over_buf2.active_pi.to_bits()
    );

    let crop_dec =
        crate::crop_3d::resolve_intent_crop_decision(&crop, Intent::Cytosolic, None, None);
    let panel = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &raw_seq2,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: None,
        construct_rescue: None,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: false,
        raw_non_titratable_cys_masked: 6,
        cropped_non_titratable_cys_masked: 4,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_dec,
        protected_cys: VariantProtectedCys::NONE,
    });
    let wt_crop = panel
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core");
    assert_eq!(
        wt_crop.isoelectric_point.to_bits(),
        cropped_buf2.active_pi.to_bits()
    );
    assert_eq!(
        wt_crop.net_charge_ph74.to_bits(),
        cropped_buf2.net_charge_ph74.to_bits()
    );
}

#[test]
fn eb_pfam_cofactor_table_dedup_totality_and_active_ccd_parity() {
    use crate::chain_eval::holo_propagate::{
        CanonicalCofactorGroup as G, annotation_from_verified_3d_code,
        canonical_cofactor_chemical_group, upsert_cofactor_annotation_canonical,
    };

    for e in pvault_core::types::PFAM_OBLIGATE_COFACTOR_FAMILIES {
        if !e.label.contains('/') {
            assert!(
                canonical_cofactor_chemical_group(e.label, e.cofactor_class).is_some(),
                "{}",
                e.accession
            );
        }
    }
    let pairs: &[(&str, &str, G)] = &[
        ("HEM", "Heme (b-type)", G::Heme),
        ("HEC", "Heme c", G::Heme),
        ("SRM", "Siroheme (SRM)", G::Heme),
        ("SF4", "4Fe-4S cluster", G::IronSulfur),
        ("FES", "2Fe-2S cluster", G::IronSulfur),
        ("F3S", "3Fe-4S cluster", G::IronSulfur),
        ("ZN", "Zn2+", G::Zinc),
        ("FE", "Fe2+", G::Iron),
        ("FE2", "Fe2+", G::Iron),
        ("CU", "Cu2+", G::Copper),
        ("CO", "Co2+ (Cobalt)", G::Cobalt),
        ("FAD", "FAD", G::Flavin),
        ("FMN", "FMN", G::Flavin),
        ("PLP", "PLP (Pyridoxal 5'-phosphate)", G::Plp),
        ("TPP", "TPP (Thiamine pyrophosphate)", G::Thiamine),
        ("BTN", "Biotin (BTN)", G::Biotin),
        ("B12", "Cobalamin (B12)", G::Cobalamin),
        ("MGD", "Molybdopterin", G::Molybdopterin),
        ("MCD", "Molybdopterin", G::Molybdopterin),
        ("MCN", "Molybdopterin", G::Molybdopterin),
        ("PQQ", "PQQ", G::Pqq),
        ("H4B", "Tetrahydrobiopterin", G::Tetrahydrobiopterin),
        ("THB", "Tetrahydrobiopterin", G::Tetrahydrobiopterin),
        ("PNS", "Phosphopantetheine", G::Phosphopantetheine),
    ];
    for &(ccd, eb_label, grp) in pairs {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox),
            "{ccd}"
        );
        assert_eq!(
            canonical_cofactor_chemical_group(ccd, CofactorClass::ProstheticMetalOrRedox),
            Some(grp)
        );
        assert_eq!(
            canonical_cofactor_chemical_group(eb_label, CofactorClass::ProstheticMetalOrRedox),
            Some(grp)
        );
        let mut cofs = vec![CofactorAnnotationDto::new(
            eb_label.to_owned(),
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::Motif1d,
            false,
        )];
        upsert_cofactor_annotation_canonical(
            &mut cofs,
            annotation_from_verified_3d_code(code).expect("holo"),
        );
        assert_eq!(
            (cofs.len(), cofs[0].label.as_str(), cofs[0].provenance),
            (1, ccd, CofactorProvenance::PdbHolo)
        );
    }
}

#[test]
fn cmm3_stage1_gsh_redox_buffer_guard_and_occupancy_fail_safe() {
    use crate::chain_eval::holo_propagate::{
        AccessionHoloConsensusCache, GshExperimentalOccupancy as Occ, GshRedoxGuard,
        SecretoryRedoxContext as Redox,
    };

    let mut seq = parse_res(&"A".repeat(40));
    (seq[9], seq[10], seq[11]) = (Residue::E, Residue::C, Residue::K);
    let mut atoms: Vec<BackboneResidueAtoms> = (0..40)
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    (atoms[10].cb, atoms[11].cb) = (
        [atoms[9].cb[0] + 4.0, 0.0, 0.0],
        [atoms[9].cb[0] + 5.0, 2.0, 0.0],
    );
    let mut p3d_ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
    p3d_ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    p3d_ctx.resolved_3d.bound_cofactors = vec![CofactorCode::from_ascii_const(b"GSH")];
    p3d_ctx.resolved_3d.cofactor_contact_positions = vec![9, 10, 11];

    for (redox_ctx, occupancy, expect_kept) in [
        (Redox::OxidizingSecretory, Occ::SparseObserved, false),
        (Redox::ReducingIntracellular, Occ::SparseObserved, true),
        (
            Redox::OxidizingSecretory,
            Occ::UnverifiableOrRecurrent,
            true,
        ),
    ] {
        let res = validate_holo_chain_cofactors_with_gsh_guard(
            &p3d_ctx,
            &seq,
            false,
            GshRedoxGuard {
                redox_ctx,
                occupancy,
            },
        );
        assert_eq!(
            res.verified_cofactors.iter().any(|c| c.as_str() == "GSH"),
            expect_kept
        );
    }

    // Occupancy classification & fail-safe join miss
    let seq_str: String = seq.iter().map(|r| char::from(r.to_ascii_upper())).collect();
    let tmp = tempfile::tempdir().expect("gsh occ tmp");
    let p3d_path = tmp.path().join("gsh_occ.p3d");
    let mut pw = StructureVaultWriter::new();
    for (acc, sec) in [
        ("1KCG_C", "Q9BZM4"),
        ("2REC_A", "P88888"),
        ("2REC_B", "P88888"),
        ("3REC_A", "P88888"),
        ("4REC_A", "P88888"),
    ] {
        let mut ch = make_experimental_pdb_chain(&seq_str, p3d_ctx.atoms0.clone(), Vec::new());
        (ch.accession, ch.secondary_accession) = (acc.to_owned(), Some(sec.to_owned()));
        ch.bound_cofactors = vec![CofactorCode::from_ascii_const(b"GSH")];
        ch.cofactor_contact_positions = vec![9, 10, 11];
        pw.add_chain(ch).expect("add");
    }
    pw.finish(&p3d_path).expect("finish");
    let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap"))
        .expect("open");
    let span = CanonicalDomainSpan { start: 0, len: 40 };
    for (acc, exp) in [
        ("Q9BZM4", Occ::SparseObserved),
        ("P88888", Occ::UnverifiableOrRecurrent),
        ("UNINDEXED_ACC", Occ::UnverifiableOrRecurrent),
    ] {
        p3d_ctx.resolved_3d.secondary_accession = Some(acc.to_owned());
        assert_eq!(
            AccessionHoloConsensusCache::new(Some(&p3d_ctx), None)
                .classify_gsh_occupancy_for_span(&p3d, span),
            exp
        );
    }
}

#[test]
fn cmm3_stage1_gsh_guard_cassette_invariance_and_predicted_sp() {
    // Uses a genuine de novo Sec/SPI leader so GSH secretory-redox filtering and N-tag
    // cassette invariance are verified without curated SP overrides.
    let cargo_str = format!(
        "MKKLLVLALLLLVSAQAEDEQ{}ECKA{}",
        &KRAS_188[21..40],
        &KRAS_188[44..100]
    );
    let cargo_res = parse_res(&cargo_str);
    assert!(
        compute_soluble_core_crop(PolypeptideSlice::full_length(&cargo_res))
            .signal_peptide_cleavage_pos
            .is_some()
    );
    let cys0 = cargo_str.find("ECKA").expect("ECKA") + 1;
    let atoms = synthesize_compact_globular_backbone(&cargo_res);

    let tmp = tempfile::tempdir().expect("cmm3 e2e tmp");
    let reader = build_curated_sp_test_vault(
        tmp.path(),
        &[("Q9TEST", "Secreted SP GSH", &cargo_res, true)],
    );
    let p3d_path = tmp.path().join("cmm3.p3d");
    let mut pw = StructureVaultWriter::new();
    let mut ch = make_experimental_pdb_chain(&cargo_str, atoms, Vec::new());
    (ch.accession, ch.secondary_accession) = ("1KCG_C".to_owned(), Some("Q9TEST".to_owned()));
    ch.bound_cofactors = vec![CofactorCode::from_ascii_const(b"GSH")];
    ch.cofactor_contact_positions = vec![
        u16::try_from(cys0 - 1).expect("p"),
        u16::try_from(cys0).expect("p"),
        u16::try_from(cys0 + 1).expect("p"),
    ];
    pw.add_chain(ch).expect("add");
    pw.finish(&p3d_path).expect("finish");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap"))
            .expect("open"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);

    for fasta in [
        format!(">Q9TEST\n{cargo_str}"),
        format!(">Q9TEST_TAG\nMHHHHHHSSGENLYFQG{cargo_str}"),
    ] {
        assert!(
            !audit_fasta(&svc, &fasta)
                .cofactors
                .iter()
                .any(|c| c.label == "GSH")
        );
    }
}

#[test]
fn rw3_feo_excluded_and_cytochrome_bd_hdd_axial_glu_accepted() {
    assert!(!crate::is_o2_labile_fes_hint("FEO"));
    for code in ["SF4", "F3S", "FES", "CLF"] {
        assert!(crate::is_o2_labile_fes_hint(code));
    }
    let mut heme_seq = vec![Residue::A; 40];
    (heme_seq[10], heme_seq[12], heme_seq[14], heme_seq[16]) =
        (Residue::E, Residue::Q, Residue::V, Residue::I);
    let mut p3d = build_synthetic_precomputed_3d(&heme_seq, compact_bundle_atoms(&heme_seq), None);
    p3d.resolved_3d.bound_cofactors = vec![CofactorCode::from_ascii_const(b"HDD")];
    p3d.resolved_3d.cofactor_contact_positions = vec![10, 12, 14, 16];
    assert!(
        validate_holo_chain_cofactors(&p3d, &heme_seq, false)
            .verified_cofactors
            .iter()
            .any(|c| c.as_str() == "HDD")
    );
}

#[test]
fn rw3_3cys_4fe4s_recovery_cys_masking_and_4cys_strictness() {
    use pvault_core::types::LIGAND_FLAG_COORD_VALENCE_VERIFIED;

    let mut tpl_seq = parse_res(&KRAS_188[..60]);
    for r in &mut tpl_seq {
        if *r == Residue::C {
            *r = Residue::A;
        }
    }
    for i in [10, 20, 30, 35] {
        tpl_seq[i] = Residue::C;
    }
    let mut atoms = compact_bundle_atoms(&tpl_seq);
    for (idx, cb) in [
        (10, [0.0, 0.0, 0.0]),
        (20, [12.5, 0.0, 0.0]),
        (30, [6.2, 11.2, 0.0]),
        (35, [6.2, 4.0, 9.0]),
    ] {
        atoms[idx] = place_atom_with_cb(cb);
    }
    let tpl_str: String = tpl_seq
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    let q_str = mutate_ascii(&tpl_str, &[(35, b'S')]);
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID AconTest\nACON_TPL {tpl_str}\n//\n");

    let run_sf4 = |cys_donors: u8| {
        let mut ch = make_experimental_pdb_chain(&tpl_str, atoms.clone(), Vec::new());
        (ch.accession, ch.secondary_accession) = ("2B3X_A".to_owned(), Some("ACON_TPL".to_owned()));
        let lig = mk_lig_contact(
            b"SF4",
            (cys_donors, cys_donors, 0),
            23,
            LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            vec![10, 20, 30, 35],
        );
        let svc = build_service_with_pv3dcof2(&sto, vec![(ch, vec![lig])]);
        audit_fasta(&svc, &format!(">Q_SF4\n{q_str}"))
    };
    let rep_3 = run_sf4(3);
    assert!(
        rep_3
            .cofactors
            .iter()
            .any(|c| c.label == "SF4" && c.verified_3d)
    );
    assert!(rep_3.has_issue_code(AuditIssueCode::FeSClusterO2LabileWarn));
    assert!(!run_sf4(4).cofactors.iter().any(|c| c.label == "SF4"));
}

// --- Domain Biology Rules (Ig Class, TM Burial, Flavoprotein CxxxxC, Antibody Gate) & Surface/Patch Rescue ---

const DROMEDARY_EXTRA_CDR1_CYS_VHH: &str = "QVQLQESGGGSVQAGGSLRLSCAASGYTYSCYCMGWFRQAPGKEREGVAAIYTDGSTYYADSVKGRFTISQDNAKNTVYLQMNSLKPEDTAMYYCAAGYGCYDYWGQGTQVTVSS";

fn build_pem_like_full_igg4_heavy() -> Vec<Residue> {
    parse_res(&format!(
        "{TRASTUZUMAB_VH}ASTKGPSVFPLAPCSRSTSESTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTKTYTCNVDHKPSNTKVDKRVESKYGPPCPPCPAPEFLG{}",
        "GPSVFLFPPKPKDTLMISRTPEVTCVVVDVSQEDPEVQFNWYVDGVEVHNAKTKPREEQFNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKGLPSSIEKTISKAK".repeat(2)
    ))
}

fn run_surface_diag_fixture(
    chain: &ChainViabilityDto,
    intent: Intent,
    biology: ChainBiologyClass,
    surface_cys_eval: &SurfaceCysEval,
) -> Vec<TestDiagnosticItem> {
    TestDiagFixtureSpec::new(chain)
        .intent(intent)
        .biology(biology)
        .post_sp_cys(chain.cys_count)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(RescueTrackOutcome::NotRequested)
        .serp(RescueTrackOutcome::NotRequested)
        .surface_cys(surface_cys_eval.clone())
        .domain_completeness(DomainCompleteness::default())
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

#[test]
fn pr4_req1_ig_biology_class_adt_precedence_and_positive_classes() {
    assert_eq!(core::mem::size_of::<IgBiologyClass>(), 1);
    assert_eq!(core::mem::size_of::<Option<IgBiologyClass>>(), 1);
    assert_eq!(core::mem::size_of::<ChainCopyStoichiometry>(), 1);
    assert_eq!(core::mem::size_of::<Option<ChainCopyStoichiometry>>(), 1);
    assert_eq!(core::mem::size_of::<PdomFamilySummary>(), 3);

    let cls = |pdom: PdomFamilySummary, res: &[Residue]| {
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: pdom,
            domains: &[],
            matched_motifs: &[],
            residues: res,
            annotation_cues: &[],
        })
    };
    let (v1, v1c1) = (
        PdomFamilySummary::from_ig_counts(true, false, 1, 0),
        PdomFamilySummary::from_ig_counts(true, false, 1, 1),
    );
    assert_eq!(cls(v1, &parse_res(CAMELID_VHH)), IgBiologyClass::Vhh);
    assert_eq!(
        cls(
            PdomFamilySummary::default(),
            &parse_res(DROMEDARY_EXTRA_CDR1_CYS_VHH)
        ),
        IgBiologyClass::Vhh
    );
    assert_eq!(
        cls(
            PdomFamilySummary::default(),
            &parse_res(&format!("{TRASTUZUMAB_VH}GGGGSGGGGSGGGGS{TRASTUZUMAB_VL}"))
        ),
        IgBiologyClass::ScFv
    );
    let fab_h = parse_res(&format!(
        "{TRASTUZUMAB_VH}ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKV"
    ));
    let fab_l = parse_res(&format!(
        "{TRASTUZUMAB_VL}RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC"
    ));
    assert_eq!(cls(v1c1, &fab_h), IgBiologyClass::FabHeavy);
    assert_eq!(cls(v1c1, &fab_l), IgBiologyClass::FabLight);
    assert_eq!(
        cls(
            PdomFamilySummary::default(),
            &build_pem_like_full_igg4_heavy()
        ),
        IgBiologyClass::FullIgHeavy
    );
}

#[test]
fn pr4_req1_ig_biology_class_negative_controls_tandem_vhh_bounds_and_cropped_slice() {
    let tandem_vhh = parse_res(&format!("{CAMELID_VHH}GGGGSGGGGS{CAMELID_VHH}"));
    let vhh_enz = parse_res(&format!(
        "{CAMELID_VHH}{}",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3)
    ));
    for res in [&tandem_vhh, &vhh_enz] {
        assert_eq!(
            classify_ig_biology_class(&IgClassifyInput {
                pdom_summary: PdomFamilySummary::default(),
                domains: &[],
                matched_motifs: &[],
                residues: res,
                annotation_cues: &[]
            }),
            IgBiologyClass::OtherIgDomain
        );
    }

    let rtk_seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(16));
    let mut rtk_sum = PdomFamilySummary::default();
    for fam in ["PF00047", "PF00047", "PF00047", "PF07714"] {
        rtk_sum.record_family_name(fam);
    }
    assert!(rtk_sum.has_ig_domain() && rtk_sum.has_non_ig_domain());
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: rtk_sum,
            domains: &[
                mk_domain("PF00047", 40, 120),
                mk_domain("PF00047", 140, 220),
                mk_domain("PF00047", 240, 320),
                mk_domain("PF07714", 380, 620)
            ],
            matched_motifs: &[],
            residues: &rtk_seq,
            annotation_cues: &[Some("Fibroblast growth factor receptor 1")],
        }),
        IgBiologyClass::OtherIgDomain
    );

    let generic = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    assert_eq!(
        classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: PdomFamilySummary::default(),
            domains: &[],
            matched_motifs: &[],
            residues: &generic,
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

    let full_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ChainBiologyClass::default()
    };
    let norm = crate::chain_eval::SequenceComplexityClass::Normal;
    assert_eq!(
        full_bio.for_cropped_slice(0, cspan(20, 448), norm).ig_class,
        IgBiologyClass::FullIgHeavy
    );
    assert_eq!(
        full_bio.for_cropped_slice(0, cspan(1, 120), norm).ig_class,
        IgBiologyClass::OtherIgDomain
    );

    // .pdom tandem VHH and < 70 aa short peptide bounds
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

#[test]
fn pr4_req1_full_ig_heavy_h1l1_hinge_stoichiometry_vs_genuine_free_cys_and_h2l2() {
    let full_igg4 = build_pem_like_full_igg4_heavy();
    let idx = full_igg4
        .windows(4)
        .position(|w| w == [Residue::C, Residue::P, Residue::P, Residue::C])
        .expect("CPPC");
    let (hinge_c1, hinge_c2) = (
        cpos(u16::try_from(idx + 1).expect("p1")),
        cpos(u16::try_from(idx + 4).expect("p2")),
    );
    let free = |pos| ExposedFreeCysDto {
        residue_1based: pos,
        hse_up: 4,
        coord_8a: 5,
    };
    let eval = |exposed: Vec<ExposedFreeCysDto>, stoich: ChainCopyStoichiometry| {
        let mut chain = make_minimal_chain_dto(&full_igg4);
        let surf = ChainSurfaceAuditDto {
            max_sap_8a: 0.2,
            folded_surface_residues_count: 350,
            disulfide_pairs: vec![DisulfideCysPairDto {
                res_i_1based: cpos(22),
                res_j_1based: cpos(96),
                cb_distance_a: 3.8,
                ca_distance_a: 5.5,
            }],
            disulfide_pairs_total_count: 1,
            exposed_free_cysteines_total_count: u16::try_from(exposed.len()).expect("len"),
            exposed_free_cysteines: exposed,
            template_accession: Some("5DK3_B".to_owned()),
            template_source: Some(StructureSource::WwPdb),
            template_coverage_pct: Some(95),
            ..default_surface_audit()
        };
        chain.surface_audit = Some(surf.clone());
        let bio = ChainBiologyClass {
            ig_class: IgBiologyClass::FullIgHeavy,
            ..ChainBiologyClass::default()
        };
        let sc = SurfaceCysEval::from_surface_audit_with_context(
            Some(&surf),
            &SurfaceCysEvalContext {
                intent: Intent::Secreted,
                cofactors: &[],
                interchain_disulfide_coverage: InterchainDisulfideCoverage::CoComplexEvaluated,
                ig_class: IgBiologyClass::FullIgHeavy,
                copy_stoichiometry: stoich,
                expressed_residues: &full_igg4,
                putative_lowres_conserved_disulfides: &[],
                active_slice_span: None,
                monomeric_exposed_cys_1based: &[],
                low_plddt_exposed_cys_1based: &[],
                ig_constant_spans: &[],
                unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
                truncated_native_disulfide_cys_1based: &[],
            },
        );
        run_surface_diag_fixture(&chain, Intent::Secreted, bio, &sc)
    };

    let d_h1l1 = eval(
        vec![free(hinge_c1), free(hinge_c2)],
        ChainCopyStoichiometry::SingleCopy,
    );
    let rem = find_code(&d_h1l1, AuditIssueCode::ExposedFreeCysteine3d)
        .expect("h1l1")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(rem.contains("H2L2") && rem.contains("rather than mutating native hinge cysteines"));

    let d_mix = eval(
        vec![free(cpos(50)), free(hinge_c1), free(hinge_c2)],
        ChainCopyStoichiometry::SingleCopy,
    );
    let rem_m = find_code(&d_mix, AuditIssueCode::ExposedFreeCysteine3d)
        .expect("mixed")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(rem_m.contains("H2L2") && rem_m.contains("Cys50") && rem_m.contains("Ser/Ala"));

    assert_no_code(
        &eval(Vec::new(), ChainCopyStoichiometry::MultiCopy),
        AuditIssueCode::ExposedFreeCysteine3d,
        "h2l2",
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
    let (p, tm) = ("DEKRQSTNGHDEKRQSTNGHDEKRQSTNGH", "AALAVALAVALAVALAVALA");
    format!("{p}{p}{tm}{p}{p}{p}{tm}{p}{p}DEKRQSTNGH")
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
    assert_eq!(
        (
            core::mem::size_of::<Tm3dRefutationOutcome>(),
            core::mem::size_of::<Option<Tm3dRefutationOutcome>>()
        ),
        (1, 1)
    );
    let seq = parse_res(&build_two_tm_soluble_buried_str());
    let poly = PolypeptideSlice::full_length(&seq);
    let raw_tms: Vec<_> = compute_soluble_core_crop(poly)
        .topology_spans
        .into_iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    assert_eq!(raw_tms.len(), 2);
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
    let empty_slabs = crate::chain_eval::spine::DualTrackMembraneSlabs3d::default();
    let run = |atoms: &[BackboneResidueAtoms], sp: SignalPeptideOverride| {
        let (crop, out) = build_spine_crop_with_3d_tm_guard(
            poly,
            &[],
            (atoms, &[]),
            &proj,
            (&empty_slabs, None),
            sp,
        );
        (
            out,
            crop.topology_spans
                .iter()
                .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
                .count(),
        )
    };

    let mut buried = vec![make_atom(200.0, 200.0, 200.0); seq.len()];
    place_buried_tm_core(&mut buried, s0, e0, 0.0, 0);
    place_buried_tm_core(&mut buried, s1, e1, 80.0, 90);
    assert_eq!(
        run(&buried, SignalPeptideOverride::curated_flag(false)),
        (Tm3dRefutationOutcome::All, 0)
    );

    let mut partial = vec![make_atom(300.0, 300.0, 300.0); seq.len()];
    place_buried_tm_core(&mut partial, s0, e0, 0.0, 0);
    for (k, slot) in partial[s1..e1].iter_mut().enumerate() {
        *slot = make_atom(120.0, 0.0, (k as f32) * 1.5);
    }
    assert_eq!(
        run(&partial, SignalPeptideOverride::curated_flag(false)),
        (Tm3dRefutationOutcome::Partial, 1)
    );

    let mut bundle = vec![make_atom(300.0, 300.0, 300.0); seq.len()];
    for (k, slot) in bundle[s0..e0].iter_mut().enumerate() {
        *slot = make_atom(0.0, 0.0, (k as f32) * 1.5);
    }
    for (k, slot) in bundle[s1..e1].iter_mut().enumerate() {
        *slot = make_atom(8.0, 0.0, (k as f32) * 1.5);
    }
    assert_eq!(
        run(&bundle, SignalPeptideOverride::curated_flag(false)),
        (Tm3dRefutationOutcome::None, 2)
    );
    assert_eq!(
        run(&buried, SignalPeptideOverride::curated_with_end(true, 20)).0,
        Tm3dRefutationOutcome::None
    );
}

#[test]
fn pr4_req2_per_span_homolog_refutation_clears_two_tm_soluble_and_preserves_gpcr() {
    let query_str = build_two_tm_soluble_buried_str();
    let mut orth_b = query_str.clone().into_bytes();
    for pos in [65usize, 68, 71, 74, 185, 188, 191, 194] {
        orth_b[pos] = b'D';
    }
    let orth_str = String::from_utf8(orth_b).expect("ascii");
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID HTT_SOLUBLE_CLUSTER\nP42858_HUMAN {query_str}\n");
    for idx in 1..=4 {
        let _ = writeln!(
            sto,
            "ORTH{idx}_FISH {}",
            mutate_ascii(&orth_str, &[(5 + idx, b'E')])
        );
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);
    let rep = audit_with_intent(&svc, &query_str, Intent::Cytosolic);
    assert_eq!(rep.chains[0].tm_helices, 0);
    assert_no_issue(&rep, AuditIssueCode::TmInCytosolic, "2tm_refuted");

    let mut gpcr = String::from("MGQPGNITSAFLLAPNR");
    for idx in 0..7 {
        gpcr.push_str("LLIVLAIVFGNVLVITAIAVLL");
        gpcr.push_str(if idx % 2 == 0 {
            "KKRRFKTVKRRKAAEEGG"
        } else {
            "DDESEGQDTAAEEGGQSD"
        });
    }
    let mut gpcr_sto = String::from("# STOCKHOLM 1.0\n#=GF ID GPCR_7TM_CLUSTER\n");
    for (idx, &aa) in b"QNEKD".iter().enumerate() {
        let _ = writeln!(
            gpcr_sto,
            "GPCR{idx}_HUM {}",
            mutate_ascii(&gpcr, &[(2, aa)])
        );
    }
    gpcr_sto.push_str("//\n");
    let grep = audit_with_intent(&open_sto_vault(&gpcr_sto), &gpcr, Intent::Cytosolic);
    assert!(grep.chains[0].tm_helices >= 5);
    assert_has_issue(&grep, AuditIssueCode::TmInCytosolic, "gpcr_7tm");
}

fn eval_cytosolic_surface_cys_diags(
    seq: &[Residue],
    surf: &ChainSurfaceAuditDto,
    cofs: &[CofactorAnnotationDto],
) -> Vec<TestDiagnosticItem> {
    let mut ch = make_minimal_chain_dto(seq);
    ch.surface_audit = Some(surf.clone());
    let sc = SurfaceCysEval::from_surface_audit_with_context(
        Some(surf),
        &SurfaceCysEvalContext {
            intent: Intent::Cytosolic,
            cofactors: cofs,
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            truncated_native_disulfide_cys_1based: &[],
        },
    );
    run_surface_diag_fixture(&ch, Intent::Cytosolic, ChainBiologyClass::default(), &sc)
}

#[test]
fn pr4_req3_disulfide_class_adt_flavoprotein_cxxxxc_exemption_and_controls() {
    assert_eq!(
        (
            core::mem::size_of::<DisulfideClass>(),
            core::mem::size_of::<Option<DisulfideClass>>()
        ),
        (1, 1)
    );
    assert_eq!(
        (
            core::mem::size_of::<DisulfideRedoxContext>(),
            core::mem::size_of::<Option<DisulfideRedoxContext>>()
        ),
        (1, 1)
    );
    assert_eq!(classify_disulfide_pair(59, 64), DisulfideClass::Structural);
    for (a, b, exp) in [
        (59u16, 64u16, DisulfideClass::CatalyticFlavoproteinCxxxxC),
        (64, 59, DisulfideClass::CatalyticFlavoproteinCxxxxC),
        (
            u16::MAX - 5,
            u16::MAX,
            DisulfideClass::CatalyticFlavoproteinCxxxxC,
        ),
        (32, 35, DisulfideClass::CatalyticVicinalCxxC),
    ] {
        assert_eq!(
            classify_disulfide_pair_with_context(
                a,
                b,
                DisulfideRedoxContext::FlavoproteinOxidoreductase
            ),
            exp
        );
    }

    let gr_seq = parse_res(&format!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKALGGTCVNVGCVPKK{}",
        "DEKRQSTNGH".repeat(6)
    ));
    assert_eq!((gr_seq[58], gr_seq[63]), (Residue::C, Residue::C));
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
        template_accession: Some("3DK9_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(98),
        ..default_surface_audit()
    };
    let mk_cof = |l: &str, cls| CofactorAnnotationDto {
        binding_span: Some(cspan(30, 90)),
        chain_ids: vec![1],
        ..CofactorAnnotationDto::new(l.to_owned(), cls, CofactorProvenance::PdbHolo, true)
    };
    let fad = mk_cof("FAD", CofactorClass::ProstheticMetalOrRedox);
    let nad = mk_cof("NAP", CofactorClass::ReversibleCatalyticSubstrate);

    let d_fad = eval_cytosolic_surface_cys_diags(&gr_seq, &gr_surf, std::slice::from_ref(&fad));
    assert_no_code(&d_fad, AuditIssueCode::DisulfideInCytosolic, "gr_fad");
    assert!(
        d_fad
            .iter()
            .any(|d| d.code == AuditPassCode::Surface3dAndCysPass)
    );
    assert_no_code(
        &eval_cytosolic_surface_cys_diags(&gr_seq, &gr_surf, std::slice::from_ref(&nad)),
        AuditIssueCode::DisulfideInCytosolic,
        "gr_nap",
    );

    let mut mixed_surf = gr_surf.clone();
    mixed_surf.disulfide_pairs.push(DisulfideCysPairDto {
        res_i_1based: cpos(10),
        res_j_1based: cpos(110),
        cb_distance_a: 3.9,
        ca_distance_a: 5.7,
    });
    mixed_surf.disulfide_pairs_total_count = 2;
    let d_mix = eval_cytosolic_surface_cys_diags(&gr_seq, &mixed_surf, std::slice::from_ref(&fad));
    let ss_msg = &find_code(&d_mix, AuditIssueCode::DisulfideInCytosolic)
        .expect("mixed_ss")
        .message;
    assert!(ss_msg.contains("Cys10-Cys110") && !ss_msg.contains("Cys59-Cys64"));

    let plain = parse_res(&format!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAAAAACAAAACAAAA{}",
        "DEKRQSTNGH".repeat(6)
    ));
    for cofs in [&[][..], std::slice::from_ref(&nad)] {
        assert_has_code(
            &eval_cytosolic_surface_cys_diags(&plain, &gr_surf, cofs),
            AuditIssueCode::DisulfideInCytosolic,
            "plain",
        );
    }
}

#[test]
fn pr4_req4_exclude_crystallographic_buffer_sugars_and_preserve_nucleotides() {
    assert!(is_crystallographic_buffer_sugar(
        CofactorCode::from_ascii_const(b"FRU")
    ));
    assert!(is_crystallographic_buffer_sugar(
        CofactorCode::from_ascii_const(b"TRE")
    ));
    for keep in ["ATP", "GTP", "GDP", "NAD", "FAD", "HEM", "ZN", "G6P", "UDP"] {
        assert!(!is_crystallographic_buffer_sugar(
            CofactorCode::from_ascii_trimmed(keep).expect("code")
        ));
    }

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
        holo_fc.verified_cofactors.is_empty()
            && holo_fc
                .cofactor_pocket_mask
                .as_bool_slice()
                .iter()
                .all(|&b| !b)
    );

    let mut enz_p3d = build_synthetic_precomputed_3d(&fc_seq, fc_atoms, None);
    enz_p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"ATP"),
        CofactorCode::from_ascii_const(b"FAD"),
        CofactorCode::from_ascii_const(b"NAD"),
    ];
    enz_p3d.resolved_3d.cofactor_contact_positions = vec![20, 21, 22, 23, 24];
    assert_eq!(
        validate_holo_chain_cofactors(&enz_p3d, &fc_seq, false)
            .verified_cofactors
            .len(),
        3
    );
}

#[test]
fn pr4_req4_pure_antibody_substrate_gate_ssot_and_chimera_negative_controls() {
    let mk_a = |l: &str, cls, s, e| CofactorAnnotationDto {
        binding_span: Some(cspan(s, e)),
        chain_ids: vec![1],
        ..CofactorAnnotationDto::new(l.to_owned(), cls, CofactorProvenance::PdbHolo, true)
    };
    let atp_ann = mk_a("ATP", CofactorClass::ReversibleCatalyticSubstrate, 10, 40);
    let drug_ann = mk_a("VDO", CofactorClass::SmallMoleculeLigandOrInhibitor, 50, 80);
    let ab_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ChainBiologyClass::default()
    };
    let pure_ig = PdomFamilySummary::from_ig_counts(true, false, 1, 3);

    let mut cofs_ab = vec![atp_ann.clone()];
    let mut model_ab = ChainStructuralModel {
        verified_3d_cofactors: vec![CofactorCode::from_ascii_const(b"ATP")],
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 20]),
        ..ChainStructuralModel::default()
    };
    assert!(apply_pure_antibody_substrate_gate(
        ab_bio,
        0,
        pure_ig,
        &mut cofs_ab,
        &mut model_ab
    ));
    assert!(
        cofs_ab.is_empty()
            && model_ab.verified_3d_cofactors.is_empty()
            && model_ab
                .cofactor_pocket_mask
                .as_bool_slice()
                .iter()
                .all(|&b| !b)
    );

    let mut cofs_drug = vec![atp_ann.clone(), drug_ann];
    let mut model_drug = ChainStructuralModel {
        verified_3d_cofactors: vec![
            CofactorCode::from_ascii_const(b"ATP"),
            CofactorCode::from_ascii_const(b"VDO"),
        ],
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 20]),
        ..ChainStructuralModel::default()
    };
    assert!(!apply_pure_antibody_substrate_gate(
        ab_bio,
        0,
        pure_ig,
        &mut cofs_drug,
        &mut model_drug
    ));
    assert_eq!((cofs_drug.len(), cofs_drug[0].label.as_str()), (1, "VDO"));
    assert!(
        model_drug
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .any(|&b| b)
    );

    let mut cofs_rtk = vec![atp_ann];
    let mut model_rtk = ChainStructuralModel::default();
    let rtk_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::OtherIgDomain,
        ..ChainBiologyClass::default()
    };
    let mut chim_sum = PdomFamilySummary::default();
    chim_sum.record_family_name("PF07686");
    chim_sum.record_family_name("PF07714");
    assert!(!apply_pure_antibody_substrate_gate(
        rtk_bio,
        0,
        chim_sum,
        &mut cofs_rtk,
        &mut model_rtk
    ));
    assert!(!apply_pure_antibody_substrate_gate(
        ab_bio,
        0,
        chim_sum,
        &mut cofs_rtk,
        &mut model_rtk
    ));
    assert_eq!(cofs_rtk.len(), 1);
}

// --- MSA Conservation Monotonicity, SG Disulfide Guard, VHH FR2 & Surface Patch Protection ---

fn make_col(
    col_idx: u16,
    non_gap_count: u32,
    occupancy: f32,
    p_c: f32,
    p_h: f32,
) -> ColumnConservationStats {
    let mut aa_frequencies = [0.0f32; 20];
    aa_frequencies[Residue::C.as_usize()] = p_c;
    aa_frequencies[Residue::H.as_usize()] = p_h;
    aa_frequencies[Residue::A.as_usize()] = (1.0 - p_c - p_h).max(0.0);
    ColumnConservationStats {
        col_idx: CentroidCol0::new(col_idx).expect("col"),
        dominant_residue: if p_c >= p_h { Residue::C } else { Residue::H },
        non_gap_count,
        occupancy,
        shannon_entropy_bits: 0.0,
        smoothed_entropy_bits: 0.0,
        info_content_bits: 4.0,
        top_residues: [LogoResidueCount {
            residue: Residue::A,
            count: 0,
        }; 4],
        aa_frequencies,
        dms_delta_e: [0.0; 20],
    }
}

#[test]
fn test_msa_cys_his_conservation_monotonicity_and_sg_disulfide_guard() {
    let seq = [Residue::C, Residue::C, Residue::H, Residue::A];
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::identity(4);
    let aligned: Vec<Option<CentroidCol0>> = (0..4).map(CentroidCol0::new).collect();
    let run = |neff: f32, cols: Vec<ColumnConservationStats>| {
        let profile = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            matched_seq_count: 200,
            total_cluster_seqs: 200,
            neff,
            neff_per_sqrt_len: neff * 0.5,
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues: seq.to_vec(),
            columns: cols,
        };
        project_msa_cys_his_freq_to_atoms(
            MsaAtomConservationCtx {
                clade_profile: &profile,
                aligned_query_cols: &aligned,
            },
            &proj,
            &seq,
            4,
        )
        .expect("freqs")
    };

    for (ng, occ) in [
        (4u32, 0.02f32),
        (5, 0.025),
        (10, 0.45),
        (20, 0.55),
        (60, 0.60),
    ] {
        let freqs = run(
            30.0,
            vec![
                make_col(0, ng, occ, 1.0, 0.0),
                make_col(1, ng, occ, 1.0, 0.0),
                make_col(2, ng, occ, 0.0, 1.0),
                make_col(3, 100, 0.9, 0.0, 0.0),
            ],
        );
        let cons = pvault_3d::hse::MsaMetalLigandConservation {
            neff: 30.0,
            cys_his_freq_per_atom: &freqs,
        };
        assert!(
            cons.accepts_geometry3d_ligand(0)
                && cons.accepts_geometry3d_ligand(1)
                && cons.accepts_geometry3d_ligand(2)
        );
        if occ < 0.50 {
            assert!(freqs[0].is_nan());
        } else {
            assert!((freqs[0] - 1.0).abs() < 1e-6);
        }
    }
    let freqs_u = run(
        40.0,
        vec![
            make_col(0, 160, 0.80, 0.20, 0.05),
            make_col(1, 160, 0.80, 0.95, 0.0),
            make_col(2, 160, 0.80, 0.0, 0.95),
            make_col(3, 160, 0.80, 0.0, 0.0),
        ],
    );
    let cons_u = pvault_3d::hse::MsaMetalLigandConservation {
        neff: 40.0,
        cys_his_freq_per_atom: &freqs_u,
    };
    assert!(
        !cons_u.accepts_geometry3d_ligand(0)
            && cons_u.accepts_geometry3d_ligand(1)
            && cons_u.accepts_geometry3d_ligand(2)
    );

    let mut sg_mask = vec![false; 20];
    for i in [2, 5, 10, 14] {
        sg_mask[i] = true;
    }
    assert!(any_atom_is_covalent_sg_disulfide(&[2, 5, 16, 19], &sg_mask));
    assert!(!any_atom_is_covalent_sg_disulfide(
        &[16, 17, 18, 19],
        &sg_mask
    ));
}

#[test]
fn protect_camelid_vhh_fr2_hallmark_priors_requires_imgt_triad() {
    let mk_priors = |res: &[Residue]| -> Vec<pvault_3d::ResidueEvolutionaryPrior> {
        res.iter()
            .enumerate()
            .map(|(i, &r)| pvault_3d::ResidueEvolutionaryPrior {
                construct_pos: ConstructPos1::try_from_usize(i + 1),
                wt_residue: r,
                shannon_entropy_bits: 1.5,
                ..pvault_3d::ResidueEvolutionaryPrior::default()
            })
            .collect()
    };
    let vhh = parse_res(CAMELID_VHH);
    let mut priors = mk_priors(&vhh);
    protect_camelid_vhh_fr2_hallmark_priors(&vhh, &mut priors);
    let w = 35usize;
    assert_eq!(vhh[w], Residue::W);
    assert!(
        [w + 1, w + 8, w + 9, w + 11]
            .iter()
            .all(|&i| priors[i].is_protected_site)
            && !priors[w + 7].is_protected_site
    );

    let human = parse_res(TRASTUZUMAB_VH);
    let mut hpriors = mk_priors(&human);
    protect_camelid_vhh_fr2_hallmark_priors(&human, &mut hpriors);
    assert!(hpriors.iter().all(|p| !p.is_protected_site));

    // Bare non-Ig 22-aa snippet containing stray FR2 12-mer must not falsely protect sites
    let stray = parse_res("AASGFWFRQAPGKEREFVAAIS");
    let mut spriors = mk_priors(&stray);
    protect_camelid_vhh_fr2_hallmark_priors(&stray, &mut spriors);
    assert!(spriors.iter().all(|p| !p.is_protected_site));
}

#[test]
fn protect_camelid_vhh_fr2_hallmark_priors_and_conserved_surface_patch_protection() {
    // RM-156 conserved 3D surface patch protects PROSS on deep clade (Neff=50)
    let pi = core::f32::consts::PI;
    let seq = parse_res("LKEKQAGA");
    let mut atoms = synthesize_ideal_backbone(
        &seq,
        &vec![(-120.0 * pi / 180.0, 120.0 * pi / 180.0, pi); seq.len()],
    );
    for (idx, ca) in [
        [0.0_f32, 0.0, 0.0],
        [3.8, 0.0, 0.0],
        [0.0, 3.8, 0.0],
        [3.8, 3.8, 0.0],
    ]
    .into_iter()
    .enumerate()
    {
        let a = &mut atoms[idx];
        let d = [ca[0] - a.ca[0], ca[1] - a.ca[1], ca[2] - a.ca[2]];
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            (pt[0], pt[1], pt[2]) = (pt[0] + d[0], pt[1] + d[1], pt[2] + d[2]);
        }
    }
    let hotspots: Vec<ResidueSpatialHotspot> = (0..seq.len())
        .map(|i| ResidueSpatialHotspot {
            residue_idx: u16::try_from(i).expect("idx"),
            hse_up: 4,
            hse_down: 4,
            coord_8a: 3,
            coord_10a: 4,
            shannon_entropy_bits: 1.5,
            contact_entropy_8a: 1.5,
            quadrant: pvault_3d::HotspotQuadrant::SurfaceMutable,
            sap_8a: if i == 0 { 1.15 } else { 0.20 },
            cys_redox_state: None,
        })
        .collect();
    let mut p_priors: Vec<pvault_3d::ResidueEvolutionaryPrior> = seq
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let (mut lo, mut fp) = ([-1.0; 20], [0u8; 20]);
            (lo[Residue::E.as_usize()], fp[Residue::E.as_usize()]) = (1.2, 25);
            pvault_3d::ResidueEvolutionaryPrior {
                construct_pos: ConstructPos1::try_from_usize(i + 1),
                wt_residue: r,
                aa_log2_odds: lo,
                aa_freq_pct: fp,
                shannon_entropy_bits: 1.5,
                occupancy: 0.95,
                is_protected_site: false,
                has_msa_coverage: true,
                t_jet: pvault_core::epistasis::OptionalUnitQ8::from_unit_f32(if i < 4 {
                    0.90
                } else {
                    0.15
                }),
            }
        })
        .collect();
    let before = pvault_3d::propose_pross_surface_rescue(&hotspots, &p_priors);
    assert_eq!((before.len(), before[0].position_1based.get()), (1, 1));
    assert!(
        pvault_3d::mark_conserved_surface_patch_protected_priors(
            &atoms,
            &hotspots,
            &mut p_priors,
            50.0,
            64
        ) >= 3
    );
    assert!(
        p_priors[0].is_protected_site
            && pvault_3d::propose_pross_surface_rescue(&hotspots, &p_priors).is_empty()
    );
}

// --- W2B Policy Hygiene (RW-1/RW-4/RW-8/RW-11, Rule 32, Buffer pH, Orthologs & N-Glyc) ---

fn make_igg_hc_with_hinge_and_c1() -> (Vec<Residue>, ConstructSpan1, ConstructPos1, ConstructPos1) {
    let pat = [Residue::D, Residue::K, Residue::S, Residue::G, Residue::E];
    let mut seq: Vec<Residue> = (0..320).map(|i| pat[i % 5]).collect();
    (seq[49], seq[219]) = (Residue::C, Residue::C);
    seq[225..230].copy_from_slice(&[Residue::C, Residue::P, Residue::P, Residue::C, Residue::P]);
    (seq, cspan(120, 212), cpos(220), cpos(226))
}

fn mk_exposed(pos: ConstructPos1) -> ExposedFreeCysDto {
    ExposedFreeCysDto {
        residue_1based: pos,
        hse_up: 3,
        coord_8a: 4,
    }
}

fn make_cys_scrubbed_variant(
    wt_seq: &[Residue],
    mut_pos: ConstructPos1,
) -> SynthesizedConstructVariantDto {
    let mut mut_seq = wt_seq.to_vec();
    mut_seq[mut_pos.to_0based().as_usize()] = Residue::S;
    let end = u16::try_from(wt_seq.len()).expect("len u16");
    SynthesizedConstructVariantDto {
        variant_id: crate::dto::SynthesizedVariantKind::CysScrubbed,
        label: "cys_scrubbed".to_owned(),
        rationale: "test".to_owned(),
        crop_span: cspan(1, end),
        mature_span: Some(cspan(1, end)),
        mutations_applied: vec![VariantMutationDto {
            expressed_pos: mut_pos,
            wt: Residue::C,
            alt: Residue::S,
        }],
        mutation_count: 1,
        predicted_delta_sap_8a: 0.0,
        mw_da: 35_000.0,
        monoisotopic_mw_da: None,
        delta_mw_da: None,
        isoelectric_point: 7.0,
        net_charge_ph74: -2.0,
        gravy: -0.5,
        delta_gravy: 0.0,
        remaining_exposed_free_cys: 2,
        sequence: Some(mut_seq.iter().map(|r| r.to_char()).collect()),
    }
}

fn w2b_diag_spec(chain: &ChainViabilityDto, intent: Intent) -> TestDiagFixtureSpec<'_> {
    TestDiagFixtureSpec::new(chain)
        .vault_name(Some("sprot2503"))
        .intent(intent)
        .biology(ChainBiologyClass::default())
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(RescueTrackOutcome::NotRequested)
        .serp(RescueTrackOutcome::NotRequested)
        .surface_cys(SurfaceCysEval::Skipped)
        .domain_completeness(DomainCompleteness::Complete)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
}

#[test]
fn w2b_inv1_rw1_monomeric_hinge_and_low_plddt_truncation_guards() {
    let (seq, c1_span, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let hinge_c229 = cpos(229);
    let full_ig_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ChainBiologyClass::default()
    };

    // 1. Multicopy hinge + Ig C1 + unmodeled guard -> Info without Ser/Ala
    let surf_prot = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            mk_exposed(ch1_cys220),
            mk_exposed(hinge_c226),
            mk_exposed(hinge_c229),
        ],
        exposed_free_cysteines_total_count: 3,
        buried_free_cysteines_count: 1,
        template_source: Some(StructureSource::AlphaFold3),
        ..default_surface_audit()
    };
    let eval_prot = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_prot),
        &SurfaceCysEvalContext {
            intent: Intent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            ig_class: IgBiologyClass::FullIgHeavy,
            copy_stoichiometry: ChainCopyStoichiometry::MultiCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[ch1_cys220, hinge_c226, hinge_c229],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[c1_span],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop,
            truncated_native_disulfide_cys_1based: &[],
        },
    );
    let mut ch = make_minimal_chain_dto(&seq);
    ch.surface_audit = Some(surf_prot);
    let diags = w2b_diag_spec(&ch, Intent::Secreted)
        .biology(full_ig_bio)
        .surface_cys(eval_prot)
        .post_sp_cys(5)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit();
    for code in [
        AuditIssueCode::ExposedFreeCysteine3d,
        AuditIssueCode::OddCysteineCountSecreted,
    ] {
        let d = find_code(&diags, code).expect("emitted");
        assert_eq!(d.severity, Sev::Info);
        assert!(!d.remediation.as_deref().unwrap_or("").contains("Ser/Ala"));
    }

    // 2. Low-pLDDT + 16-entry truncation fail-closed -> Info without Ser/Ala
    let preview_16: Vec<ExposedFreeCysDto> =
        (1u16..=16).map(|k| mk_exposed(cpos(k * 10))).collect();
    let preview_pos: Vec<ConstructPos1> = preview_16.iter().map(|c| c.residue_1based).collect();
    let surf_tr = ChainSurfaceAuditDto {
        exposed_free_cysteines: preview_16,
        exposed_free_cysteines_total_count: 18,
        template_source: Some(StructureSource::AlphaFold3),
        ..default_surface_audit()
    };
    let eval_tr = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_tr),
        &SurfaceCysEvalContext {
            intent: Intent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &preview_pos,
            low_plddt_exposed_cys_1based: &preview_pos,
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            truncated_native_disulfide_cys_1based: &[],
        },
    );
    ch.surface_audit = Some(surf_tr);
    let d_tr = w2b_diag_spec(&ch, Intent::Secreted)
        .surface_cys(eval_tr)
        .post_sp_cys(18)
        .emit();
    let tr = find_code(&d_tr, AuditIssueCode::ExposedFreeCysteine3d).expect("trunc");
    assert_eq!(tr.severity, Sev::Info);
    assert!(!tr.remediation.as_deref().unwrap_or("").contains("Ser/Ala"));
}

#[test]
fn w2b_inv1_rw1_mixed_protected_and_genuine_free_cys_scrubbed_parity() {
    let (seq, c1_span, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let (hinge_c229, free_c50) = (cpos(229), cpos(50));
    let full_ig_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ChainBiologyClass::default()
    };

    let surf_mix = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            mk_exposed(free_c50),
            mk_exposed(ch1_cys220),
            mk_exposed(hinge_c226),
        ],
        exposed_free_cysteines_total_count: 3,
        ..default_surface_audit()
    };
    let eval_mix = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_mix),
        &SurfaceCysEvalContext {
            intent: Intent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            ig_class: IgBiologyClass::FullIgHeavy,
            copy_stoichiometry: ChainCopyStoichiometry::MultiCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[ch1_cys220, hinge_c226],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[c1_span],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            truncated_native_disulfide_cys_1based: &[],
        },
    );
    let SurfaceCysEval::Audited {
        protected_monomeric_secreted_cys,
        ..
    } = &eval_mix
    else {
        panic!("Audited");
    };
    assert!(
        protected_monomeric_secreted_cys
            .iter()
            .any(|p| p.pos == ch1_cys220
                && p.reason == MonomericSecretedCysGuardReason::IgConstantOrHingeMonomeric)
    );
    let mut ch = make_minimal_chain_dto(&seq);
    ch.surface_audit = Some(surf_mix.clone());
    let d_mix = w2b_diag_spec(&ch, Intent::Secreted)
        .biology(full_ig_bio)
        .surface_cys(eval_mix)
        .post_sp_cys(3)
        .stoichiometry(ComplexStoichiometryKind::Heteromer)
        .emit();
    let md = find_code(&d_mix, AuditIssueCode::ExposedFreeCysteine3d).expect("mixed");
    assert_eq!(md.severity, Sev::Warning);
    let rem = md.remediation.as_deref().unwrap_or("");
    assert!(rem.contains("Cys50") && rem.contains("Ser/Ala") && rem.contains("Cys220"));

    let (prof, aligned_cols) = make_clade_profile(seq.len(), 25.0, &[], 20);
    let crop = empty_crop_dto();
    let vars = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: Intent::Secreted,
        soluble_core_crop: &crop,
        crop_decision: &CropDecision::NotNeeded,
        surface_audit: Some(&surf_mix),
        construct_rescue: None,
        clade_profile: Some(&prof),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        protected_cys: VariantProtectedCys {
            ig_class: IgBiologyClass::FullIgHeavy,
            putative_lowres_conserved_disulfides: &[],
            monomeric_secreted_protected_cys: &[ch1_cys220, hinge_c226, hinge_c229],
        },
    });
    let mutated: Vec<ConstructPos1> = vars
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("scrub")
        .mutations_applied
        .iter()
        .map(|m| m.expressed_pos)
        .collect();
    assert_eq!(mutated, vec![free_c50]);
}

fn report_has_rule32(chains: Vec<ChainViabilityDto>, issues: Vec<AuditIssueDto>) -> bool {
    let rep = ConstructAuditReportDto {
        intent: Intent::Secreted,
        chains,
        issues,
        ..ConstructAuditReportDto::default()
    };
    check_report_coherence(&rep)
        .iter()
        .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys)
}

#[test]
fn w2b_inv1_rw1_coherence_rule32_multicopy_and_h1l1() {
    let (mut seq, c1_span, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let ch1_eng_c180 = cpos(180);
    seq[179] = Residue::C;
    let mut lc = make_minimal_chain_dto(&seq[..120]);
    lc.chain_id = 2;

    // 1. Multicopy AF3 with PF07654 mutating ch1_cys220 -> Rule 32 catches
    let mut bad = make_minimal_chain_dto(&seq);
    bad.domains = vec![mk_domain(
        "PF07654.22 (C1-set)",
        c1_span.start_1based(),
        c1_span.end_1based(),
    )];
    bad.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::AlphaFold3),
        ..default_surface_audit()
    });
    bad.recommended_variants = vec![make_cys_scrubbed_variant(&seq, ch1_cys220)];
    assert!(report_has_rule32(vec![bad.clone(), bad], Vec::new()));

    // 2. H1L1 co-complex WwPdb: CH1 verified C180 allowed, hinge C226 rejected
    let mut h1 = make_minimal_chain_dto(&seq);
    h1.domains = vec![mk_domain(
        "PF07654.22 (C1-set)",
        c1_span.start_1based(),
        c1_span.end_1based(),
    )];
    h1.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::WwPdb),
        ..default_surface_audit()
    });
    h1.recommended_variants = vec![make_cys_scrubbed_variant(&seq, ch1_eng_c180)];
    let mut hinge_iss = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::ExposedFreeCysteine3d,
        "Verified exposed free Cys180; protected IgG hinge [Cys226, Cys229].".to_owned(),
    );
    hinge_iss.remediation =
        Some("Mutate verified Cys180 -> Ser/Ala; do not mutate hinge [Cys226, Cys229].".to_owned());
    assert!(!report_has_rule32(
        vec![h1.clone(), lc.clone()],
        vec![hinge_iss.clone()]
    ));
    h1.recommended_variants = vec![make_cys_scrubbed_variant(&seq, hinge_c226)];
    assert!(report_has_rule32(vec![h1, lc], vec![hinge_iss]));
}

#[test]
fn w2b_inv1_rw1_coherence_rule32_composite_h2l2() {
    let (mut seq, c1_span, _, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let (ch1_eng_c180, fc_c260) = (cpos(180), cpos(260));
    (seq[179], seq[259]) = (Residue::C, Residue::C);
    let mut lc = make_minimal_chain_dto(&seq[..120]);
    lc.chain_id = 2;

    let mut comp = make_minimal_chain_dto(&seq);
    comp.domains = vec![
        mk_domain(
            "PF07654.22 (C1-set)",
            c1_span.start_1based(),
            c1_span.end_1based(),
        ),
        mk_domain("PF07654.22 (C1-set)", 240, 310),
    ];
    comp.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::AlphaFold3),
        projected_domains: vec![
            ProjectedDomainTemplateDto {
                query_span: cspan(1, 222),
                template_accession: "1N8Z_B".to_owned(),
                template_source: Some(StructureSource::WwPdb),
                identity_pct: 99,
                mapped_residues: 222,
            },
            ProjectedDomainTemplateDto {
                query_span: cspan(230, 320),
                template_accession: "AF-P01857-F1".to_owned(),
                template_source: Some(StructureSource::AlphaFold3),
                identity_pct: 98,
                mapped_residues: 91,
            },
        ],
        ..default_surface_audit()
    });
    let mut comp_iss = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::ExposedFreeCysteine3d,
        "Verified exposed free Cys180; protected monomeric [Cys260].".to_owned(),
    );
    comp_iss.remediation = Some(
        "Mutate verified Cys180 -> Ser/Ala; do not mutate protected monomeric [Cys260].".to_owned(),
    );
    comp.recommended_variants = vec![make_cys_scrubbed_variant(&seq, ch1_eng_c180)];
    assert!(!report_has_rule32(
        vec![comp.clone(), lc.clone()],
        vec![comp_iss]
    ));
    for bad_pos in [fc_c260, hinge_c226] {
        let mut cb = comp.clone();
        cb.recommended_variants = vec![make_cys_scrubbed_variant(&seq, bad_pos)];
        assert!(report_has_rule32(vec![cb, lc.clone()], Vec::new()));
    }
}

#[test]
fn w2b_inv2_rw4_type1_cterm_tm_secreted_monotone_and_membrane_nonregression() {
    let mut prev_p = 0.0_f32;
    for (kr_n, kr_c) in [(3usize, 2usize), (2, 2), (2, 3), (2, 4), (2, 7)] {
        let mut seq = vec![Residue::A; 200];
        seq[155..177].fill(Residue::L);
        for i in 0..kr_n {
            seq[154 - i] = Residue::K;
        }
        for i in 0..kr_c {
            seq[177 + i] = Residue::R;
        }
        let spans = vec![topo_span(
            TopologySpanKind::TransmembraneHelix,
            156,
            177,
            2.8,
        )];
        let base_fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[TmHelixEvidenceInput {
                hessa_dg_kcal: -2.8,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                domain_context: TmHelixDomainContext::None,
                insertion_context: TmInsertionContext::Standalone,
            }],
            loops: &[
                LoopEvidenceInput {
                    flanking_kr_count: u16::try_from(kr_n).expect("n"),
                    flanking_window_len: 15,
                },
                LoopEvidenceInput {
                    flanking_kr_count: u16::try_from(kr_c).expect("c"),
                    flanking_window_len: 15,
                },
            ],
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let base_topo = match base_fusion.loops[0].tier {
            BayesianDecisionTier::ConfidentPositive => {
                MembraneNTermTopology::LumenalOrPeriplasmicOutside
            }
            BayesianDecisionTier::ConfidentNegative => MembraneNTermTopology::CytosolicInside,
            BayesianDecisionTier::AmbiguousAbstain => MembraneNTermTopology::Indeterminate,
        };
        let apply = |intent| {
            apply_secreted_type1_cterm_tm_orientation(
                &Type1SecretedOrientationInput {
                    intent,
                    resolved_sp: ResolvedSignalPeptide::Absent,
                    cargo_residues: &seq,
                    cargo_sp_end0: 0,
                    topology_spans: &spans,
                    rescued_tm_spans: &[],
                },
                base_fusion.loops.clone(),
                base_topo,
            )
        };
        let (sec_loops, sec_topo) = apply(Intent::Secreted);
        if kr_c < kr_n {
            assert_eq!(sec_topo, base_topo);
            assert!((sec_loops[0].p_lumenal - base_fusion.loops[0].p_lumenal).abs() < 1e-6);
            continue;
        }
        let p = sec_loops[0].p_lumenal;
        assert!((p - 1.0_f32 / (1.0_f32 + (-sec_loops[0].log_odds).exp())).abs() < 1e-5);
        assert!(
            !sec_loops[0]
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::TailAnchoredPrior)
        );
        assert!(
            p >= prev_p - 1e-6 && sec_topo == MembraneNTermTopology::LumenalOrPeriplasmicOutside
        );
        prev_p = p;
        let (mem_loops, mem_topo) = apply(Intent::Membrane);
        assert_eq!(mem_topo, base_topo);
        assert!((mem_loops[0].p_lumenal - base_fusion.loops[0].p_lumenal).abs() < 1e-6);
    }
}

#[test]
fn w2b_inv3_rw8_ultraconserved_violation_parent_hint_suppression() {
    let chain = make_minimal_chain_dto(&parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ));
    let clade = CladeEvalOutcome::Audited {
        violations: vec![ConstructColumnViolationDto {
            query_pos_1based: Some(cpos(12)),
            centroid_col_1based: CentroidCol1::new(12).expect("c1"),
            conserved_residue: Residue::G,
            actual_residue: Some(Residue::W),
            defect_kind: ConstructDefectKind::Substituted,
            shannon_entropy_bits: 0.05,
            clade_occupancy: 0.99,
            in_cofactor_contact: false,
            severity_tier: ViolationSeverityTier::UltraconservedError,
            domain_attribution: None,
        }],
        aligned_cols: 60,
        aligned_span: Some(cspan(1, 60)),
        unaudited_segments: Vec::new(),
        cluster_homologs: 50,
        aligned_homologs: 50,
        neff: 30.0,
        aligned_pct_id: 92.0,
    };
    let run = |has_parent: bool, fitness: FitnessEvalOutcome| {
        let diags = w2b_diag_spec(&chain, Intent::Cytosolic)
            .clade(clade.clone())
            .fitness(fitness)
            .has_explicit_parent(has_parent)
            .emit();
        find_code(&diags, AuditIssueCode::UltraconservedViolation)
            .and_then(|d| d.remediation.clone())
            .expect("uv")
    };
    assert!(run(false, FitnessEvalOutcome::NotApplicable).contains("explicit reference parent"));
    assert!(!run(true, FitnessEvalOutcome::NotApplicable).contains("explicit reference parent"));
    let anchored = FitnessEvalOutcome::AbstainedLowIdentity {
        aligned_pct_id: 25.0,
        reference: ReferenceAnchor::ExplicitParent {
            label: "WT".to_owned(),
        },
    };
    assert!(!run(false, anchored).contains("explicit reference parent"));
}

#[test]
fn w2b_inv5_ph74_buffer_demotion_symmetry_and_nan_fail_closed() {
    let seq = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let eval_buf = |active_pi: f32, z: f32, stoich: ComplexStoichiometryKind| {
        let mut ch = make_minimal_chain_dto(&seq);
        ch.buffer_audit = Some(IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi,
            net_charge_ph74: z,
            charge_curve_ph55_95: Some([z; 17]),
            recommended_acidic_buffer: Some("MES pH 6.0"),
            recommended_acidic_charge: Some(3.2),
            ..IsoelectricBufferAuditDto::default()
        });
        let diags = w2b_diag_spec(&ch, Intent::Cytosolic)
            .stoichiometry(stoich)
            .emit();
        find_code(&diags, AuditIssueCode::IsoelectricCrashPh74)
            .expect("crash")
            .clone()
    };
    for (pi, z, stoich, exp_sev, check_mes) in [
        (
            7.10_f32,
            0.40,
            ComplexStoichiometryKind::Monomer,
            Sev::Warning,
            true,
        ),
        (
            7.70,
            0.40,
            ComplexStoichiometryKind::Monomer,
            Sev::Warning,
            true,
        ),
        (
            7.05,
            0.40,
            ComplexStoichiometryKind::Monomer,
            Sev::Info,
            true,
        ),
        (
            7.75,
            0.40,
            ComplexStoichiometryKind::Monomer,
            Sev::Info,
            true,
        ),
        (
            7.40,
            1.10,
            ComplexStoichiometryKind::Monomer,
            Sev::Warning,
            true,
        ),
        (
            7.40,
            0.10,
            ComplexStoichiometryKind::Heteromer,
            Sev::Info,
            false,
        ),
        (
            f32::NAN,
            0.0,
            ComplexStoichiometryKind::Monomer,
            Sev::Warning,
            false,
        ),
    ] {
        let d = eval_buf(pi, z, stoich);
        assert_eq!(d.severity, exp_sev, "pi={pi}, z={z}");
        if check_mes {
            assert!(d.remediation.as_deref().is_some_and(|r| r.contains("MES")));
        }
    }
}

#[test]
fn w2b_inv7_secreted_nglyc_fab_v_domain_warning_vs_membrane_and_pd1_info() {
    let fab_res = parse_res(concat!(
        "EVQLNESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
        "LQMNSLRAEDTAVYYCSRWGGDGFYANDTWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVS",
        "WNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCP"
    ));
    let c1_span = cspan(121, 215);
    let part_fab = partition_chain_motifs(
        &[],
        &ContextualMotifContext {
            pdom_ig_spans: &[c1_span],
            pdom_c1_set_spans: &[c1_span],
            ig_class: IgBiologyClass::FullIgHeavy,
            ..default_motif_ctx(PolypeptideSlice::full_length(&fab_res), Intent::Secreted)
        },
    );
    assert!(
        part_fab
            .nglyc_sites
            .iter()
            .any(|s| s.span.start_1based() == 5 && s.role == NglycSiteRole::IgFabVariableDomain)
    );
    assert!(
        part_fab
            .nglyc_sites
            .iter()
            .any(|s| (101..120).contains(&s.span.start_1based())
                && s.role == NglycSiteRole::IgFabVariableDomain)
    );
    assert!(
        part_fab
            .nglyc_sites
            .iter()
            .filter(|s| s.span.start_1based() >= 121)
            .all(|s| s.role == NglycSiteRole::Standard)
    );

    let mut ch = make_minimal_chain_dto(&fab_res);
    let ig_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FullIgHeavy,
        ..ChainBiologyClass::default()
    };
    let d_sec = w2b_diag_spec(&ch, Intent::Secreted)
        .biology(ig_bio)
        .nglyc_sites(part_fab.nglyc_sites.clone())
        .emit();
    assert_has_code_sev(
        &d_sec,
        AuditIssueCode::SecretedNGlycosylation,
        Sev::Warning,
        "fab_sec",
    );
    ch.tm_helices = 1;
    let d_mem = w2b_diag_spec(&ch, Intent::Membrane)
        .biology(ig_bio)
        .nglyc_sites(part_fab.nglyc_sites)
        .emit();
    assert_has_code_sev(
        &d_mem,
        AuditIssueCode::SecretedNGlycosylation,
        Sev::Info,
        "bcr_mem",
    );

    // Non-antibody PD-1 V-set stays Info PTM inventory
    let pd1 = parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSNATDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALV",
    );
    let part_pd1 = partition_chain_motifs(
        &[],
        &ContextualMotifContext {
            pdom_ig_spans: &[cspan(1, 88)],
            pdom_v_set_spans: &[cspan(1, 88)],
            ig_class: IgBiologyClass::OtherIgDomain,
            ..default_motif_ctx(PolypeptideSlice::full_length(&pd1), Intent::Secreted)
        },
    );
    assert!(
        !part_pd1.nglyc_sites.is_empty()
            && part_pd1
                .nglyc_sites
                .iter()
                .all(|s| s.role == NglycSiteRole::Standard)
    );
    let d_pd1 = w2b_diag_spec(&make_minimal_chain_dto(&pd1), Intent::Secreted)
        .biology(ChainBiologyClass {
            ig_class: IgBiologyClass::OtherIgDomain,
            ..ChainBiologyClass::default()
        })
        .nglyc_sites(part_pd1.nglyc_sites)
        .emit();
    assert_has_code_sev(
        &d_pd1,
        AuditIssueCode::SecretedNGlycosylation,
        Sev::Info,
        "pd1_sec",
    );
}

#[test]
fn w2b_inv8_rw11_orphan_unverified_novel_fold_visibility_vs_short_peptide() {
    let ch = make_minimal_chain_dto(&parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ));
    let d_orph = w2b_diag_spec(&ch, Intent::Cytosolic).emit();
    let orph = find_code(&d_orph, AuditIssueCode::OrphanUnverifiedNovelFold).expect("orphan");
    assert_eq!(
        (orph.severity, orph.category),
        (Sev::Info, ConstructDiagnosticCategory::StructuralNovelty)
    );
    assert!(orph.remediation.is_some());

    for (kind, clade) in [
        (
            EvaluatedChainKind::ShortPeptide1d,
            CladeEvalOutcome::NoCluster,
        ),
        (
            EvaluatedChainKind::FullProtein,
            CladeEvalOutcome::EmptyWhereFilter,
        ),
    ] {
        let d = w2b_diag_spec(&ch, Intent::Cytosolic)
            .chain_kind(kind)
            .clade(clade)
            .emit();
        assert_no_code(&d, AuditIssueCode::OrphanUnverifiedNovelFold, "suppressed");
    }
}

// --- Wave 2 PR4: Templates, Low-Res Conserved Disulfides & Hygiene ---

fn stub_chain_cys(header: &str, seq: &[Residue]) -> ChainViabilityDto {
    let mut ch = default_stub_chain(header, seq.len());
    ch.cys_count = u16::try_from(seq.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(0);
    ch
}

fn make_sprot_report(
    chain: ChainViabilityDto,
    issues: Vec<AuditIssueDto>,
    host: ExpressionHost,
) -> ConstructAuditReportDto {
    let mut rep = make_minimal_report(vec![chain]);
    rep.vault = Some("sprot2503".to_owned());
    rep.status = ConstructPreFlightStatus::Warning;
    rep.novelty_status = ConstructNoveltyStatus::NovelMonomer;
    rep.host = host;
    rep.issues = issues;
    crate::fasta_input::recompute_normalized_report_counts_and_sort(&mut rep);
    rep
}

fn make_clade_profile(
    len: usize,
    neff: f32,
    conserved_cys_indices: &[usize],
    non_gap_count: u32,
) -> (CladeConservationProfile, Vec<Option<CentroidCol0>>) {
    let mut columns = Vec::with_capacity(len);
    let mut aligned = Vec::with_capacity(len);
    for i in 0..len {
        let mut aa_frequencies = [0.0f32; 20];
        let (dom, entropy) = if conserved_cys_indices.contains(&i) {
            (
                aa_frequencies[Residue::C.as_usize()],
                aa_frequencies[Residue::S.as_usize()],
            ) = (0.98, 0.02);
            (Residue::C, 0.14)
        } else {
            for r in [Residue::A, Residue::S, Residue::G, Residue::D] {
                aa_frequencies[r.as_usize()] = 0.25;
            }
            (Residue::A, 2.0)
        };
        let col = CentroidCol0::new(u16::try_from(i).expect("col")).expect("valid col");
        columns.push(ColumnConservationStats {
            col_idx: col,
            dominant_residue: dom,
            non_gap_count,
            occupancy: 0.95,
            shannon_entropy_bits: entropy,
            smoothed_entropy_bits: entropy,
            info_content_bits: 4.32 - entropy,
            top_residues: [LogoResidueCount {
                residue: dom,
                count: non_gap_count,
            }; 4],
            aa_frequencies,
            dms_delta_e: [0.0; 20],
        });
        aligned.push(Some(col));
    }
    let centroid_residues = columns.iter().map(|c| c.dominant_residue).collect();
    (
        CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            matched_seq_count: non_gap_count,
            total_cluster_seqs: non_gap_count,
            neff,
            neff_per_sqrt_len: neff / (len.max(1) as f32).sqrt(),
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues,
            columns,
        },
        aligned,
    )
}

fn make_two_cys_p3d(
    len: usize,
    cys_i: usize,
    cys_j: usize,
    ca_dist_a: f32,
    resolution_angstroms: Option<f32>,
    template_residues: &[Residue],
) -> PrecomputedCluster3d {
    let pi = core::f32::consts::PI;
    let mut atoms = synthesize_ideal_backbone(
        template_residues,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); len],
    );
    (
        atoms[cys_i].ca,
        atoms[cys_i].n,
        atoms[cys_i].c,
        atoms[cys_i].cb,
    ) = (
        [0.0, 0.0, 0.0],
        [-1.45, 0.0, 0.0],
        [0.5, 1.4, 0.0],
        [1.0, 0.0, 0.0],
    );
    (
        atoms[cys_j].ca,
        atoms[cys_j].n,
        atoms[cys_j].c,
        atoms[cys_j].cb,
    ) = (
        [ca_dist_a, 0.0, 0.0],
        [ca_dist_a + 1.45, 0.0, 0.0],
        [ca_dist_a - 0.5, 1.4, 0.0],
        [ca_dist_a - 1.0, 0.0, 0.0],
    );
    let mut pre = build_synthetic_precomputed_3d(template_residues, atoms, None);
    pre.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
        chain_id: P3dChainId::new(1).expect("cid"),
    };
    pre.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    pre.resolved_3d.states_3di = None;
    pre.resolved_3d.mean_plddt = None;
    pre.resolved_3d.resolution_angstroms = resolution_angstroms;
    pre.resolved_3d.primary_accession = Some("7CZQ_K".to_owned());
    pre.resolved_3d.secondary_accession = None;
    pre
}

fn make_per_res_spots(
    len: usize,
    exposed_cys: &[usize],
    buried_cys: &[usize],
) -> Vec<ResidueSpatialHotspot> {
    (0..len)
        .map(|i| ResidueSpatialHotspot {
            residue_idx: u16::try_from(i).expect("res idx"),
            hse_up: if exposed_cys.contains(&i) { 4 } else { 18 },
            hse_down: 10,
            coord_8a: 6,
            coord_10a: 10,
            shannon_entropy_bits: 1.5,
            contact_entropy_8a: 1.5,
            sap_8a: 0.2,
            cys_redox_state: if exposed_cys.contains(&i) {
                Some(CysRedoxState::ExposedFreeThiol)
            } else if buried_cys.contains(&i) {
                Some(CysRedoxState::BuriedFreeThiol)
            } else {
                None
            },
            quadrant: pvault_3d::HotspotQuadrant::BuriedCore,
        })
        .collect()
}

#[test]
fn wave2_pr4_req1_unified_resolver_sp_policy_dedup_and_multimer_rank0_short_circuit() {
    use crate::multimer::{ClassPdbRepRank, has_all_class_distinct_rank0_stem};

    let short = parse_res("MKVLLLLLLLLLLAAA");
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: None
        }
        .resolve_sp_mature_cut(&short),
        None
    );
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: Some(5)
        }
        .resolve_sp_mature_cut(&short),
        None
    );

    let sp_fab = parse_res(
        "METDTLLLWVLLLWVPGSTGDIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSG",
    );
    assert_eq!(
        SeqHashProbePolicy::RawAndSpMature {
            sp_cleavage_override: Some(20)
        }
        .resolve_sp_mature_cut(&sp_fab),
        Some(20)
    );
    assert_eq!(
        SeqHashProbePolicy::RawOnly.resolve_sp_mature_cut(&sp_fab),
        None
    );

    let chains = vec![
        RawP3dChainEntry {
            seq_hash64: 0xCAFE_BABE,
            first_conf_id: 0,
            span_start: 0,
            span_len: 214
        };
        6
    ];
    let mut buf = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 2);
    for id in [5, 2, 4] {
        buf.push(P3dChainId::new(id).expect("cid"));
    }
    assert_eq!(buf.finalize(1), vec![P3dChainId::new(2).expect("cid2")]);

    let mk_rank = |cluster_rank: u16, chain_id: u32| ClassPdbRepRank {
        cluster_rank,
        inv_in_assembly1: core::cmp::Reverse(true),
        inv_span_len: core::cmp::Reverse(214),
        resolution_nulls_last: 180,
        chain_id,
    };
    let stem = *b"1N8Z";
    let (cid_a, cid_b, cid_c) = (
        P3dChainId::new(10).expect("a"),
        P3dChainId::new(11).expect("b"),
        P3dChainId::new(12).expect("c"),
    );
    let cls0 = BTreeMap::from([(stem, (mk_rank(0, 10), cid_a))]);
    let cls1 = BTreeMap::from([(stem, (mk_rank(0, 11), cid_b))]);
    let cls1_same = BTreeMap::from([(stem, (mk_rank(0, 10), cid_a))]);
    let cls1_hom = BTreeMap::from([(stem, (mk_rank(1, 11), cid_b))]);
    let cls2_empty: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
    let cls2 = BTreeMap::from([(stem, (mk_rank(0, 12), cid_c))]);

    assert!(has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1.clone()
    ]));
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1_same
    ]));
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1_hom
    ]));
    assert!(!has_all_class_distinct_rank0_stem(&[
        cls0.clone(),
        cls1.clone(),
        cls2_empty
    ]));
    assert!(has_all_class_distinct_rank0_stem(&[cls0, cls1, cls2]));
}

#[test]
fn wave2_pr4_req2_lowres_conserved_disulfide_detection_and_gates() {
    let (len, cys_i, cys_j) = (110usize, 22usize, 87usize);
    let mut seq = vec![Residue::A; len];
    (seq[cys_i], seq[cys_j]) = (Residue::C, Residue::C);
    let (topo_mask, iface_mask) = (vec![false; len], vec![false; len]);
    let per_res = make_per_res_spots(len, &[cys_i, cys_j], &[]);

    let lowres_p3d = make_two_cys_p3d(len, cys_i, cys_j, 7.0, Some(3.0), &seq);
    let proj = AtomConstructProjection::build(&lowres_p3d, &seq);
    let (deep_prof, aligned_cols) = make_clade_profile(len, 25.0, &[cys_i, cys_j], 20);
    let deep_msa = Some(MsaAtomConservationCtx {
        clade_profile: &deep_prof,
        aligned_query_cols: &aligned_cols,
    });
    let mut base_in = PutativeLowResDisulfideInput {
        p3d_ctx: &lowres_p3d,
        local_residues: &seq,
        proj: &proj,
        per_res: &per_res,
        atom_topo_mask: &topo_mask,
        atom_interface_mask: &iface_mask,
        disulfide_register_untrusted_mask: None,
        msa_conservation: deep_msa,
        labeled_domains: &[],
        residue_map: None,
        intent: Intent::Secreted,
        has_signal_peptide: true,
    };

    // 1. Positive (low-res + deep clade) and 2. Positive via Ig-fold PF07686 without MSA
    let pairs = detect_putative_lowres_conserved_disulfides(&base_in);
    assert_eq!(pairs.len(), 1);
    assert_eq!(
        (pairs[0].res_i_1based, pairs[0].res_j_1based),
        (cpos(23), cpos(88))
    );
    assert!(pairs[0].res_i_exposed && pairs[0].res_j_exposed);

    let ig_dom = vec![LabeledDomainSpan {
        span: cspan(1, 108),
        family_name: Some("PF07686 (V-set)".to_owned()),
        canonical_len_bounds: None,
    }];
    (base_in.msa_conservation, base_in.labeled_domains) = (None, &ig_dom);
    assert_eq!(
        detect_putative_lowres_conserved_disulfides(&base_in).len(),
        1
    );

    // 3. Negative: high-res 1.8 A crystal abstains
    let hires_p3d = make_two_cys_p3d(len, cys_i, cys_j, 7.0, Some(1.8), &seq);
    let hires_proj = AtomConstructProjection::build(&hires_p3d, &seq);
    (base_in.p3d_ctx, base_in.proj, base_in.msa_conservation) = (&hires_p3d, &hires_proj, deep_msa);
    assert!(detect_putative_lowres_conserved_disulfides(&base_in).is_empty());

    // 4. Negative: shallow clade (Neff=1.5) abstains
    let (shallow_prof, shallow_cols) = make_clade_profile(len, 1.5, &[cys_i, cys_j], 5);
    (base_in.p3d_ctx, base_in.proj, base_in.labeled_domains) = (&lowres_p3d, &proj, &[]);
    base_in.msa_conservation = Some(MsaAtomConservationCtx {
        clade_profile: &shallow_prof,
        aligned_query_cols: &shallow_cols,
    });
    assert!(detect_putative_lowres_conserved_disulfides(&base_in).is_empty());

    // 5. Negative: untrusted register mask excludes pair
    let mut untrusted = vec![false; len];
    untrusted[cys_i] = true;
    (
        base_in.disulfide_register_untrusted_mask,
        base_in.msa_conservation,
        base_in.labeled_domains,
    ) = (Some(untrusted.as_slice()), deep_msa, &ig_dom);
    assert!(detect_putative_lowres_conserved_disulfides(&base_in).is_empty());
}

#[test]
fn wave2_pr4_req2_lowres_conserved_disulfide_rebase_diags_and_truncation() {
    let mut seq = vec![Residue::A; 110];
    (seq[22], seq[87]) = (Residue::C, Residue::C);
    let pairs = vec![PutativeConservedDisulfidePair {
        res_i_1based: cpos(23),
        res_j_1based: cpos(88),
        ca_dist_a: 7.0,
        cb_dist_a: 5.5,
        res_i_exposed: true,
        res_j_exposed: true,
    }];

    // ChainStructuralModel rebase (+50) + diagnostics + honest covalent wire + parity
    let mut model = ChainStructuralModel {
        putative_lowres_conserved_disulfides: pairs.clone(),
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(50, seq.len() + 50);
    assert_eq!(
        (
            model.putative_lowres_conserved_disulfides[0].res_i_1based,
            model.putative_lowres_conserved_disulfides[0].res_j_1based
        ),
        (cpos(73), cpos(138))
    );

    let mk_eval = |surf: &ChainSurfaceAuditDto, put: &[PutativeConservedDisulfidePair]| {
        SurfaceCysEval::from_surface_audit_with_context(
            Some(surf),
            &SurfaceCysEvalContext {
                intent: Intent::Secreted,
                cofactors: &[],
                interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
                ig_class: IgBiologyClass::None,
                copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
                expressed_residues: &seq,
                putative_lowres_conserved_disulfides: put,
                active_slice_span: None,
                monomeric_exposed_cys_1based: &[],
                low_plddt_exposed_cys_1based: &[],
                ig_constant_spans: &[],
                unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
                truncated_native_disulfide_cys_1based: &[],
            },
        )
    };
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![mk_exposed(cpos(23)), mk_exposed(cpos(88))],
        exposed_free_cysteines_total_count: 2,
        ..ChainSurfaceAuditDto::default()
    };
    let mut chain = stub_chain_cys("NOVEL_FAB_LOWRES", &seq);
    chain.surface_audit = Some(surf.clone());
    let diags = w2b_diag_spec(&chain, Intent::Secreted)
        .post_sp_cys(2)
        .surface_cys(mk_eval(&surf, &pairs))
        .emit();
    assert_no_code(
        &diags,
        AuditIssueCode::ExposedFreeCysteine3d,
        "putative_suppresses",
    );
    assert_no_code(
        &diags,
        AuditIssueCode::OddCysteineCountSecreted,
        "parity_conserved",
    );
    let put_diag =
        find_code(&diags, AuditIssueCode::PutativeConservedDisulfideLowres).expect("putative info");
    assert_eq!(put_diag.severity, Sev::Info);
    assert!(
        put_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("rather than mutating to Ser/Ala"))
    );
    assert!(
        chain
            .surface_audit
            .as_ref()
            .expect("surf")
            .disulfide_pairs
            .is_empty()
    );
}

#[test]
fn wave2_pr4_req2_lowres_conserved_disulfide_dto_truncation_safety() {
    let seq = vec![Residue::A; 110];
    let preview_16: Vec<_> = (1u16..=16).map(|p| mk_exposed(cpos(p * 5))).collect();
    let pairs_8: Vec<_> = (0u16..8)
        .map(|k| PutativeConservedDisulfidePair {
            res_i_1based: cpos((2 * k + 1) * 5),
            res_j_1based: cpos((2 * k + 2) * 5),
            ca_dist_a: 6.9,
            cb_dist_a: 5.5,
            res_i_exposed: true,
            res_j_exposed: true,
        })
        .collect();
    let trunc_surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: preview_16,
        exposed_free_cysteines_total_count: 17,
        ..ChainSurfaceAuditDto::default()
    };
    let mut trunc_chain = stub_chain_cys("CYS_RICH_17", &seq);
    trunc_chain.surface_audit = Some(trunc_surf.clone());
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&trunc_surf),
        &SurfaceCysEvalContext {
            intent: Intent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &pairs_8,
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            truncated_native_disulfide_cys_1based: &[],
        },
    );
    let trunc_diags = w2b_diag_spec(&trunc_chain, Intent::Secreted)
        .post_sp_cys(17)
        .surface_cys(eval)
        .emit();
    let trunc_warn =
        find_code(&trunc_diags, AuditIssueCode::ExposedFreeCysteine3d).expect("17th cys warns");
    assert!(trunc_warn.span.is_none() && !trunc_warn.message.contains("[ (+"));
}

#[test]
fn wave2_pr4_req3a_igg1_h1l1_cys_scrubbed_excludes_hinge_and_rule32_catches_violation() {
    let pat = [Residue::D, Residue::K, Residue::S, Residue::G, Residue::E];
    let mut hc: Vec<Residue> = (0..450).map(|i| pat[i % 5]).collect();
    hc[49] = Residue::C;
    hc[225..229].copy_from_slice(&[Residue::C, Residue::P, Residue::P, Residue::C]);

    let (prof, aligned_cols) = make_clade_profile(450, 25.0, &[], 20);
    let crop = empty_crop_dto();
    let synth = |_header: &str, surf: &ChainSurfaceAuditDto| {
        synthesize_variant_panel(&VariantSynthesisContext {
            raw_residues: &hc,
            raw_termini: SequenceTermini::BOTH_INTACT,
            intent: Intent::Secreted,
            soluble_core_crop: &crop,
            crop_decision: &CropDecision::NotNeeded,
            surface_audit: Some(surf),
            construct_rescue: None,
            clade_profile: Some(&prof),
            aligned_query_cols: Some(&aligned_cols),
            quaternary_interface_mask: FrameMaskRef::empty(),
            cofactor_pocket_mask: FrameMaskRef::empty(),
            include_mutagenic_rescue: true,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            authoritative_baseline_verdict: None,
            cleaved_mature_span: None,
            protected_cys: VariantProtectedCys {
                ig_class: IgBiologyClass::FullIgHeavy,
                putative_lowres_conserved_disulfides: &[],
                monomeric_secreted_protected_cys: &[],
            },
        })
    };

    let mut surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![mk_exposed(cpos(226)), mk_exposed(cpos(229))],
        exposed_free_cysteines_total_count: 2,
        ..ChainSurfaceAuditDto::default()
    };
    assert!(
        !synth("IGG1_HC_H1L1", &surf)
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed")
    );

    surf.exposed_free_cysteines.insert(0, mk_exposed(cpos(50)));
    surf.exposed_free_cysteines_total_count = 3;
    let panel_mixed = synth("IGG1_HC_H1L1_MIXED", &surf);
    let scrubbed = panel_mixed
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("scrub Cys50");
    assert_eq!(
        (
            scrubbed.mutations_applied.len(),
            scrubbed.mutations_applied[0].expressed_pos
        ),
        (1, cpos(50))
    );

    // Coherence Rule 32 catches cys_scrubbed mutating protected native hinge Cys226
    let mut bad_chain = stub_chain_cys("IGG1_HC_BAD", &hc);
    bad_chain
        .recommended_variants
        .push(make_cys_scrubbed_variant(&hc, cpos(226)));
    let hinge_issue = AuditIssueDto {
        severity: AuditIssueSeverity::Warning,
        category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
        chain_id: Some(1),
        chain_ids: Vec::new(),
        span: Some(cspan(226, 226)),
        code: AuditIssueCode::ExposedFreeCysteine3d,
        message: "2 unpaired solvent-exposed IgG heavy-chain core-hinge C-x(2)-C cysteine(s) detected in single-copy stoichiometry [Cys226, Cys229].".to_owned(),
        remediation: Some("Submit full native IgG H2L2 stoichiometry (2x heavy chain + 2x light chain) to audit physiological HC-HC hinge disulfide pairing rather than mutating native hinge cysteines to Ser/Ala.".to_owned()),
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    };
    let bad_report = make_sprot_report(bad_chain, vec![hinge_issue], ExpressionHost::Mammalian);
    assert!(
        check_report_coherence(&bad_report)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys)
    );
}

#[test]
fn wave2_pr4_req3b_missing_initiator_met_n_degron_reconciliation_and_coherence_rule33() {
    let tail = &CANONICAL_MBP[2..];
    for expr_host in [
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Yeast,
    ] {
        let host = expr_host.resolve_effective(Intent::Cytosolic);
        for first_ch in [
            'R', 'K', 'H', 'L', 'F', 'W', 'Y', 'I', 'D', 'E', 'N', 'Q', 'C', 'P', 'G',
        ] {
            let seq = parse_res(&format!("{first_ch}{tail}"));
            let mut chain = stub_chain_cys(&format!("MATURE_{first_ch}"), &seq);
            chain.cleavage_profile = Some(evaluate_cleavage_and_mature_profile(
                PolypeptideSlice::full_length(&seq),
                Intent::Cytosolic,
            ));
            let diags = w2b_diag_spec(&chain, Intent::Cytosolic)
                .host(expr_host)
                .domain_completeness(DomainCompleteness::NotApplicable)
                .emit();
            let met_diag =
                find_code(&diags, AuditIssueCode::MissingInitiatorMet).expect("missing_met");
            let rem = met_diag.remediation.as_deref().unwrap_or("");
            if first_ch != 'G' || !host.is_ecoli() {
                assert!(
                    !rem.to_ascii_lowercase().contains("sumo"),
                    "{host:?} '{first_ch}': {rem}"
                );
            }
            let issues = diags
                .into_iter()
                .filter_map(|d| {
                    let TestDiagCode::Issue(code) = d.code else {
                        return None;
                    };
                    let severity = match d.severity {
                        Sev::Error => AuditIssueSeverity::Error,
                        Sev::Warning => AuditIssueSeverity::Warning,
                        Sev::Info => AuditIssueSeverity::Info,
                        Sev::Pass | Sev::Skipped => return None,
                    };
                    Some(AuditIssueDto {
                        severity,
                        category: d.category,
                        chain_id: d.chain_id,
                        chain_ids: d.chain_ids,
                        span: d.span,
                        code,
                        message: d.message,
                        remediation: d.remediation,
                        action_kind: d.action_kind,
                        action_payload: d.action_payload,
                        posterior_probability: d.posterior_probability,
                        evidence_terms: d.evidence_terms,
                    })
                })
                .collect();
            let rep = make_sprot_report(chain, issues, expr_host);
            assert_coherent(&rep, &format!("{host:?}_{first_ch}"));
        }
    }
}

#[test]
fn wave2_pr4_req3c_noncanonical_hrv3c_levlfq_ap_cassette_and_builtin_fusion() {
    let cargo = "DEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLKSEKTAYIAKQRQISFVKSHFSRQLEERLGL";
    let seq_ap = parse_res(&format!("MGSSHHHHHHSSGLEVLFQAP{cargo}"));
    let cp_ap = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&seq_ap),
        Intent::Cytosolic,
    );
    assert!(cp_ap.cleavage_pos.is_none() && cp_ap.blocked_protease_sites.len() == 1);
    assert_eq!(cp_ap.blocked_protease_sites[0].p1_prime, Residue::A);

    let mut chain_ap = stub_chain_cys("HIS_3C_AP", &seq_ap);
    chain_ap.cleavage_profile = Some(cp_ap);
    let flat_diags = TestDiagFixtureSpec::new(&chain_ap)
        .intent(Intent::Cytosolic)
        .emit();
    let blk = find_code(&flat_diags, AuditIssueCode::BlockedProteaseCleavageSite)
        .expect("blocked_protease");
    assert_eq!(blk.severity, Sev::Warning);
    assert!(blk.message.contains("Cordingley et al., 1990"));
    assert!(
        blk.remediation
            .as_deref()
            .is_some_and(|r| r.contains("LEVLFQ|GP"))
    );

    let gst_ap = parse_res(&format!("{CANONICAL_GST}LEVLFQAP{cargo}"));
    let cp_gst_ap = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&gst_ap),
        Intent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert_eq!(
        (
            cp_gst_ap.blocked_protease_sites.len(),
            cp_gst_ap.blocked_protease_sites[0].p1_prime
        ),
        (1, Residue::A)
    );

    let gst_gp = parse_res(&format!("{CANONICAL_GST}LEVLFQGP{cargo}"));
    let cp_gst_gp = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&gst_gp),
        Intent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert!(cp_gst_gp.blocked_protease_sites.is_empty());
    let _ = CleavageMatureProfileDto::default();
}

// --- Wave 2B: Cross-PDB Holo Consensus, BIOMT Assembly Ranking & Disulfide Classification ---

struct TestP3dEntry {
    chain: P3dChainInput,
    asm: Option<(RawChainAssemblyMeta, Option<usize>)>,
}

fn plain_exp_entry(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    span_start: u16,
    res: f32,
) -> TestP3dEntry {
    let mut sp = TestP3dChainSpec::new(acc, seq).resolution(res).quality(32);
    if let Some(s) = sec {
        sp = sp.secondary(s);
    }
    if span_start > 0 {
        sp = sp.span(span_start, u16::try_from(seq.len()).expect("len"));
    }
    TestP3dEntry {
        chain: sp.build(),
        asm: None,
    }
}

fn holo_exp_entry(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    span_start: u16,
    res: f32,
    code: &[u8],
    contacts: &[u16],
) -> TestP3dEntry {
    let mut sp = TestP3dChainSpec::new(acc, seq)
        .resolution(res)
        .quality(32)
        .cofactors(
            vec![CofactorCode::from_ascii_const(code)],
            contacts.to_vec(),
        );
    if let Some(s) = sec {
        sp = sp.secondary(s);
    }
    if span_start > 0 {
        sp = sp.span(span_start, u16::try_from(seq.len()).expect("len"));
    }
    TestP3dEntry {
        chain: sp.build(),
        asm: None,
    }
}

fn asm_exp_entry(
    acc: &str,
    seq: &str,
    res: f32,
    offset: [f32; 3],
    meta: RawChainAssemblyMeta,
    local_eid: Option<usize>,
) -> TestP3dEntry {
    let mut sp = TestP3dChainSpec::new(acc, seq).resolution(res).quality(32);
    if offset != [0.0, 0.0, 0.0] {
        let atoms = shift_atoms(
            &synthesize_compact_globular_backbone(&parse_res(seq)),
            offset,
        );
        sp = sp.geometry(TestBackboneGeometry::CustomAtoms(atoms));
    }
    TestP3dEntry {
        chain: sp.build(),
        asm: Some((meta, local_eid)),
    }
}

fn build_compact_zn_entry(acc: &str, sec: Option<&str>, seq: &str, res: f32) -> TestP3dEntry {
    let residues = parse_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    for (idx, ca) in [
        (5, [1.5, 0.0, 0.0]),
        (7, [-1.5, 0.0, 0.0]),
        (9, [0.0, 1.5, 0.0]),
        (11, [0.0, -1.5, 0.0]),
    ] {
        atoms[idx] = BackboneResidueAtoms {
            n: [ca[0] - 0.5, ca[1], ca[2]],
            ca,
            c: [ca[0] + 0.5, ca[1], ca[2]],
            o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
            cb: [ca[0], ca[1] + 0.6, ca[2]],
        };
    }
    let mut sp = TestP3dChainSpec::new(acc, seq)
        .resolution(res)
        .quality(36)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .cofactors(
            vec![CofactorCode::from_ascii_const(b"ZN")],
            vec![5, 7, 9, 11],
        );
    if let Some(s) = sec {
        sp = sp.secondary(s);
    }
    TestP3dEntry {
        chain: sp.build(),
        asm: None,
    }
}

fn build_service_with_entries(
    sto: &str,
    entries: &[Vec<RawAssemblyOp>],
    chains: Vec<TestP3dEntry>,
) -> TestVaultHandle {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_path = tmp.path().join("w2b.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));

    let p3d_path = tmp.path().join("w2b.p3d");
    let mut pw = StructureVaultWriter::new();
    let entry_ids: Vec<u32> = entries
        .iter()
        .map(|ops| pw.register_assembly_entry(ops).expect("register"))
        .collect();
    for item in chains {
        if let Some((meta, local_eid)) = item.asm {
            let eid = local_eid.map_or(P3D_NO_ASSEMBLY_ENTRY, |idx| entry_ids[idx]);
            let prep = StructureVaultWriter::prepare_chain_input(item.chain)
                .expect("prep")
                .with_assembly_entry(meta, eid);
            pw.add_prepared_chain(prep).expect("add prepared");
        } else {
            pw.add_chain(item.chain).expect("add chain");
        }
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d open"),
    );
    TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d),
    }
}

fn mutate_n_positions(seq: &str, count: usize) -> String {
    let mut bytes = seq.as_bytes().to_vec();
    let step = (bytes.len() / count.max(1)).max(1);
    for k in 0..count {
        let pos = (k * step + 3) % bytes.len();
        bytes[pos] = if bytes[pos] == b'A' { b'G' } else { b'A' };
    }
    String::from_utf8(bytes).expect("ascii")
}

#[test]
fn holo_consensus_monotonicity_span_coverage_and_chemical_group_pooling_unit() {
    let grp = ConsensusCofactorKey::Group;
    let [hem, hec, atp, ags, zn, mg, sf4, sti] = [
        b"HEM".as_slice(),
        b"HEC",
        b"ATP",
        b"AGS",
        b"ZN",
        b"MG",
        b"SF4",
        b"STI",
    ]
    .map(CofactorCode::from_ascii_const);
    for (code, expected) in [
        (hem, Some(grp(CanonicalCofactorGroup::Heme))),
        (hec, Some(grp(CanonicalCofactorGroup::Heme))),
        (atp, Some(grp(CanonicalCofactorGroup::AdenineNucleotide))),
        (ags, Some(grp(CanonicalCofactorGroup::AdenineNucleotide))),
        (zn, Some(grp(CanonicalCofactorGroup::Zinc))),
        (mg, Some(grp(CanonicalCofactorGroup::Magnesium))),
        (sf4, None),
        (sti, None),
    ] {
        assert_eq!(ConsensusCofactorKey::from_code(code), expected);
    }

    let mut decisions = vec![
        (grp(CanonicalCofactorGroup::Heme), false),
        (grp(CanonicalCofactorGroup::AdenineNucleotide), true),
        (grp(CanonicalCofactorGroup::Zinc), false),
        (grp(CanonicalCofactorGroup::Magnesium), true),
    ];
    decisions.sort_unstable_by_key(|&(k, _)| k);
    let active_100 = SpanHoloConsensus::KeyDecisions(decisions);
    assert!(!active_100.admits_code(hem) && !active_100.admits_code(hec));
    assert!(active_100.admits_code(atp) && active_100.admits_code(ags));
    assert!(!active_100.admits_code(zn) && active_100.admits_code(mg));
    assert!(active_100.admits_code(sf4) && active_100.admits_code(sti));
    assert!(
        SpanHoloConsensus::Inactive.admits_code(hem)
            && SpanHoloConsensus::Inactive.admits_code(atp)
            && SpanHoloConsensus::Inactive.admits_code(zn)
    );

    let sparse_9 = SpanHoloConsensus::KeyDecisions(vec![(grp(CanonicalCofactorGroup::Heme), true)]);
    assert!(sparse_9.admits_code(hem));

    let full = CanonicalDomainSpan { start: 0, len: 800 };
    let catalytic = CanonicalDomainSpan {
        start: 500,
        len: 250,
    };
    let nterm_dom = CanonicalDomainSpan { start: 0, len: 200 };
    let epitope = CanonicalDomainSpan {
        start: 100,
        len: 20,
    };
    let mature_albu = CanonicalDomainSpan {
        start: 24,
        len: 585,
    };
    let pre_albu = CanonicalDomainSpan { start: 0, len: 609 };
    assert!(full.covers_queried_span(catalytic) && mature_albu.covers_queried_span(pre_albu));
    assert!(
        !nterm_dom.covers_queried_span(full)
            && !epitope.covers_queried_span(full)
            && !nterm_dom.covers_queried_span(catalytic)
    );
}

#[test]
fn holo_consensus_demotes_rare_additives_and_carrier_heme() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LyscFam\nP00698 {seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlbuFam\nP02768 {seq}\n//\n"
    );
    let mut p3d = vec![holo_exp_entry(
        "8AAZ_A",
        Some("P00698"),
        seq,
        0,
        1.10,
        b"ATP",
        &[5, 6, 7, 8],
    )];
    p3d.extend(
        (1..12u32).map(|i| plain_exp_entry(&format!("1L{i:02}_A"), Some("P00698"), seq, 0, 1.80)),
    );
    for (acc, res) in [("1N5U_A", 1.20), ("1O9X_A", 1.30)] {
        p3d.push(holo_exp_entry(
            acc,
            Some("P02768"),
            seq,
            0,
            res,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    p3d.extend(
        (1..20u32).map(|i| plain_exp_entry(&format!("2A{i:02}_A"), Some("P02768"), seq, 0, 2.00)),
    );
    let h = build_service_with_entries(&sto, &[], p3d);
    let rep_lysc = audit_fasta(&h.service, &format!(">P00698\n{seq}\n"));
    assert!(!rep_lysc.cofactors.iter().any(|c| c.label == "ATP"));
    assert_has_code_str(
        &rep_lysc.all_diagnostics(),
        "COFACTOR_CHECK_SKIPPED",
        "lysc_demoted",
    );
    assert!(
        !audit_fasta(&h.service, &format!(">P02768\n{seq}\n"))
            .cofactors
            .iter()
            .any(|c| c.label == "HEM")
    );
    assert!(
        !audit_fasta(&h.service, &format!(">2A01_A\n{seq}\n"))
            .cofactors
            .iter()
            .any(|c| c.label == "HEM")
    );
}

#[test]
fn holo_consensus_preserves_sparse_and_pooled_groups() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_p450 = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let seq_kin = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYM";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SparseFam\nP02144 {seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID P450Fam\nP11712 {seq_p450}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID KinFam\nP99200 {seq_kin}\n//\n"
    );
    let mut p3d = vec![
        holo_exp_entry(
            "3RGK_A",
            Some("P02144"),
            seq,
            0,
            1.30,
            b"HEM",
            &[16, 17, 18],
        ),
        holo_exp_entry(
            "5W0C_A",
            Some("P11712"),
            seq_p450,
            0,
            1.40,
            b"HEM",
            &[22, 23, 24],
        ),
        holo_exp_entry(
            "5W0D_A",
            Some("P11712"),
            seq_p450,
            0,
            1.50,
            b"HEC",
            &[22, 23, 24],
        ),
    ];
    p3d.extend(
        (1..9u32).map(|i| plain_exp_entry(&format!("3M{i:02}_A"), Some("P02144"), seq, 0, 2.00)),
    );
    p3d.extend(
        (1..14u32)
            .map(|i| plain_exp_entry(&format!("5C{i:02}_A"), Some("P11712"), seq_p450, 0, 2.10)),
    );
    for (acc, code, res) in [
        ("6K01_A", b"ATP".as_slice(), 1.35),
        ("6K02_A", b"ADP", 1.50),
        ("6K03_A", b"ANP", 1.55),
    ] {
        p3d.push(holo_exp_entry(
            acc,
            Some("P99200"),
            seq_kin,
            0,
            res,
            code,
            &[10, 11, 12, 13],
        ));
    }
    p3d.extend(
        (4..16u32)
            .map(|i| plain_exp_entry(&format!("6K{i:02}_A"), Some("P99200"), seq_kin, 0, 2.00)),
    );
    let h = build_service_with_entries(&sto, &[], p3d);
    for (acc, s, expected) in [
        ("P02144", seq, "HEM"),
        ("P11712", seq_p450, "HEM"),
        ("P99200", seq_kin, "ATP"),
    ] {
        let rep = audit_fasta(&h.service, &format!(">{acc}\n{s}\n"));
        assert!(
            rep.cofactors.iter().any(|c| c.label == expected),
            "{acc} keeps {expected}: {:?}",
            rep.cofactors
        );
    }
}

#[test]
fn holo_consensus_asymmetric_span_scoping_and_soa_prefilter_anti_starvation() {
    let dom_n = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQT";
    let link = "GGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS";
    let dom_c = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNT";
    let full = format!("{dom_n}{link}{dom_c}");
    let seq_starve = "MKTAYCKCAHCHSFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MultiDomCat\nP88001 {dom_c}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FullLenHolo\nP88002 {full}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID StarveFam\nP99100 {seq_starve}\n//\n"
    );

    let mut p3d: Vec<TestP3dEntry> = (0..20u32)
        .map(|i| plain_exp_entry(&format!("7N{i:02}_A"), Some("P88001"), dom_n, 0, 1.60))
        .collect();
    for i in 0..5u32 {
        let (acc, res) = (format!("7C{i:02}_A"), if i == 0 { 1.30 } else { 1.90 });
        p3d.push(if i < 4 {
            holo_exp_entry(
                &acc,
                Some("P88001"),
                dom_c,
                140,
                res,
                b"ATP",
                &[10, 11, 12, 13],
            )
        } else {
            plain_exp_entry(&acc, Some("P88001"), dom_c, 140, res)
        });
    }
    for (acc, res) in [("8F01_A", 1.40), ("8F02_A", 1.50)] {
        p3d.push(holo_exp_entry(
            acc,
            Some("P88002"),
            &full,
            0,
            res,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    p3d.extend((0..12u32).map(|i| {
        plain_exp_entry(
            &format!("8P{i:02}_A"),
            Some("P88002"),
            &full[10..30],
            10,
            1.20,
        )
    }));
    p3d.extend(
        (0..10u32).map(|i| plain_exp_entry(&format!("8D{i:02}_A"), Some("P88002"), dom_n, 0, 1.30)),
    );

    // Anti-starvation: AFDB + 9 high-res rare HEM (9/100) + 90 apo + #10 lower-res SF4
    p3d.push(TestP3dEntry {
        chain: TestP3dChainSpec::afdb("AF-P99100-F1", seq_starve)
            .secondary("P99100")
            .quality(92)
            .build(),
        asm: None,
    });
    for i in 0..9u32 {
        p3d.push(holo_exp_entry(
            &format!("9H{i:02}_A"),
            Some("P99100"),
            seq_starve,
            0,
            1.10 + (i as f32) * 0.01,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    p3d.extend(
        (0..90u32)
            .map(|i| plain_exp_entry(&format!("9A{i:02}_A"), Some("P99100"), seq_starve, 0, 2.60)),
    );
    let mut sf4_entry = build_compact_zn_entry("9Z99_A", Some("P99100"), seq_starve, 2.40);
    sf4_entry.chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"SF4")];
    p3d.push(sf4_entry);

    let h = build_service_with_entries(&sto, &[], p3d);
    assert!(
        audit_fasta(&h.service, &format!(">P88001\n{dom_c}\n"))
            .cofactors
            .iter()
            .any(|c| c.label == "ATP")
    );
    assert!(
        audit_fasta(&h.service, &format!(">P88002\n{full}\n"))
            .cofactors
            .iter()
            .any(|c| c.label == "HEM")
    );
    let rep_s = audit_fasta(&h.service, &format!(">AF-P99100-F1\n{seq_starve}\n"));
    assert!(
        !rep_s.cofactors.iter().any(|c| c.label == "HEM")
            && rep_s.cofactors.iter().any(|c| c.label == "SF4")
    );
}

#[test]
fn equal_id_biomt_and_4asu_assemblies_rank_by_resolution_not_asu_count() {
    // INV-W3C-SHARED-PDB-RANK-2: `direct_asu_mapped_chains` is retired; biological-assembly BIOMT
    // tetramers compete strictly on coverage, TM-score, and crystallographic resolution (with
    // missing/NMR resolution = 0.0 -> u16::MAX losing to finite X-ray resolution).
    let biomt_only = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let kabsch_biomt = biomt_only | ASM_OP_ASU_IDENTICAL;

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TtrFam\nTTR_WT {seq_a}\n//\n");
    let meta = asm_meta(4, 4);
    let entries = vec![
        vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(0, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(0, "A#2", [0.0, 5.5, 0.0], biomt_only),
            make_biomt_op(0, "B#2", [5.5, 5.5, 0.0], kabsch_biomt),
        ],
        vec![
            make_biomt_op(1, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(1, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(1, "C", [0.0, 5.5, 0.0], kabsch_biomt),
            make_biomt_op(1, "A#2", [5.5, 5.5, 0.0], biomt_only),
        ],
        vec![
            make_biomt_op(2, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(2, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(2, "C", [0.0, 5.5, 0.0], kabsch_biomt),
            make_biomt_op(2, "D", [5.5, 5.5, 0.0], kabsch_biomt),
        ],
    ];
    let chains = vec![
        asm_exp_entry("1KAB_A", seq_a, 1.50, [0.0, 0.0, 0.0], meta, Some(0)),
        asm_exp_entry("2TR3_A", seq_a, 2.40, [0.0, 0.0, 0.0], meta, Some(1)),
        asm_exp_entry("3ASU_A", seq_a, 0.0, [0.0, 0.0, 0.0], meta, Some(2)),
    ];
    let h = build_service_with_entries(&sto, &entries, chains);
    let rep = audit_fasta(
        &h.service,
        &format!(">T1\n{seq_a}\n>T2\n{seq_a}\n>T3\n{seq_a}\n>T4\n{seq_a}\n"),
    );
    let ids: Vec<&str> = rep
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    // 1KAB (1.50 A BIOMT) > 2TR3 (2.40 A) > 3ASU (0.0 A / NMR, despite 4 ASU chains)
    assert_eq!(ids, vec!["1KAB", "2TR3", "3ASU"]);
}

#[test]
fn biomt_tetramer_outranks_lower_id_4asu_ortholog_with_and_without_asm_meta_flag() {
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let (seq_a_87, seq_b_87) = (mutate_n_positions(seq_a, 9), mutate_n_positions(seq_b, 9));
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HbAlpha\nHBA_WT {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID HbBeta\nHBB_WT {seq_b}\n//\n"
    );
    let bf = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let meta_4asu = asm_meta(2, 4);

    for has_meta_flag in [true, false] {
        let meta_biomt = if has_meta_flag {
            meta_4asu
        } else {
            RawChainAssemblyMeta::EMPTY
        };
        let entries = vec![
            vec![
                make_biomt_op(0, "A", [0.0, 0.0, 0.0], bf),
                make_biomt_op(0, "A#2", [0.0, 5.5, 0.0], bf),
                make_biomt_op(1, "B", [0.0, 0.0, 0.0], bf),
                make_biomt_op(1, "B#2", [0.0, 5.5, 0.0], bf),
            ],
            vec![
                make_biomt_op(2, "A", [0.0, 0.0, 0.0], bf),
                make_biomt_op(3, "C", [0.0, 0.0, 0.0], bf),
                make_biomt_op(4, "B", [0.0, 0.0, 0.0], bf),
                make_biomt_op(5, "D", [0.0, 0.0, 0.0], bf),
            ],
        ];
        let chains = vec![
            asm_exp_entry("1BZM_A", seq_a, 1.60, [0.0, 0.0, 0.0], meta_biomt, Some(0)),
            asm_exp_entry("1BZM_B", seq_b, 1.60, [5.5, 0.0, 0.0], meta_biomt, Some(0)),
            asm_exp_entry(
                "4YUZ_A",
                &seq_a_87,
                2.40,
                [0.0, 0.0, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_C",
                &seq_a_87,
                2.40,
                [0.0, 5.5, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_B",
                &seq_b_87,
                2.40,
                [5.5, 0.0, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_D",
                &seq_b_87,
                2.40,
                [5.5, 5.5, 0.0],
                meta_4asu,
                Some(1),
            ),
        ];
        let h = build_service_with_entries(&sto, &entries, chains);
        for fasta in [
            format!(">A1\n{seq_a}\n>A2\n{seq_a}\n>B1\n{seq_b}\n>B2\n{seq_b}\n"),
            format!(">B2\n{seq_b}\n>A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n"),
        ] {
            let rep = audit_fasta(&h.service, &fasta);
            assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
            let top = rep.shared_pdb_assemblies.first().expect("top");
            assert_eq!(
                (top.pdb_id.as_str(), top.subunit_mappings.len()),
                ("1BZM", 4)
            );
        }
    }
}

#[test]
fn truncated_4byte_labels_and_duplicate_se3_biomt_ops() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID DedupFam\nDDP_WT {seq}\n//\n");
    let bf = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let q4 = format!(">Q1\n{seq}\n>Q2\n{seq}\n>Q3\n{seq}\n>Q4\n{seq}\n");
    let q2 = format!(">Q1\n{seq}\n>Q2\n{seq}\n");

    // 1. 4-byte truncated labels with distinct SE(3) ops stay distinct
    let h1 = build_service_with_entries(
        &sto,
        &[vec![
            make_biomt_op(0, "AAA", [0.0, 0.0, 0.0], bf),
            make_biomt_op(0, "AAA#2", [5.5, 0.0, 0.0], bf),
            make_biomt_op(0, "AAA#3", [0.0, 5.5, 0.0], bf),
            make_biomt_op(0, "AAA#4", [5.5, 5.5, 0.0], bf),
        ]],
        vec![asm_exp_entry(
            "4LBL_AAA",
            seq,
            1.60,
            [0.0, 0.0, 0.0],
            asm_meta(4, 4),
            Some(0),
        )],
    );
    let rep1 = audit_fasta(&h1.service, &q4);
    assert_eq!(
        (
            rep1.novelty_status,
            rep1.shared_pdb_assemblies[0].subunit_mappings.len()
        ),
        (ConstructNoveltyStatus::AlreadySolved, 4)
    );

    // 2. Duplicate identical SE(3) ops (-0.0 vs +0.0) collapse before materialization
    let h2 = build_service_with_entries(
        &sto,
        &[vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], bf),
            make_biomt_op(0, "A#2", [-0.0, 0.0, -0.0], bf),
        ]],
        vec![asm_exp_entry(
            "1DUP_A",
            seq,
            1.60,
            [0.0, 0.0, 0.0],
            asm_meta(1, 1),
            Some(0),
        )],
    );
    let rep2 = audit_fasta(&h2.service, &q2);
    assert!(
        rep2.novelty_status == ConstructNoveltyStatus::NovelComplex
            && rep2.shared_pdb_assemblies.is_empty()
    );
}

#[test]
fn disconnected_biomt_mates_and_asu_chains_pruned() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID DedupFam\nDDP_WT {seq}\n//\n");
    let bf = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let q4 = format!(">Q1\n{seq}\n>Q2\n{seq}\n>Q3\n{seq}\n>Q4\n{seq}\n");
    let q2 = format!(">Q1\n{seq}\n>Q2\n{seq}\n");

    // 1. Disconnected BIOMT mates (150 A away) pruned with and without HAS_ASSEMBLY1_META
    for has_meta in [true, false] {
        let meta = if has_meta {
            asm_meta(4, 4)
        } else {
            RawChainAssemblyMeta::EMPTY
        };
        let h3 = build_service_with_entries(
            &sto,
            &[vec![
                make_biomt_op(0, "A", [0.0, 0.0, 0.0], bf),
                make_biomt_op(1, "B", [0.0, 0.0, 0.0], bf),
                make_biomt_op(0, "A#2", [150.0, 0.0, 0.0], bf),
                make_biomt_op(1, "B#2", [150.0, 0.0, 0.0], bf),
            ]],
            vec![
                asm_exp_entry("2DIS_A", seq, 1.60, [0.0, 0.0, 0.0], meta, Some(0)),
                asm_exp_entry("2DIS_B", seq, 1.60, [5.5, 0.0, 0.0], meta, Some(0)),
            ],
        );
        let rep3 = audit_fasta(&h3.service, &q4);
        assert_eq!(
            (
                rep3.novelty_status,
                rep3.shared_pdb_assemblies[0].subunit_mappings.len()
            ),
            (ConstructNoveltyStatus::HomologComplexKnown, 2)
        );
    }

    // 2. Disconnected identity-BIOMT stored ASU chains (150 A apart) pruned
    let h4 = build_service_with_entries(
        &sto,
        &[vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], bf),
            make_biomt_op(1, "B", [0.0, 0.0, 0.0], bf),
        ]],
        vec![
            asm_exp_entry(
                "3DIS_A",
                seq,
                1.60,
                [0.0, 0.0, 0.0],
                asm_meta(2, 2),
                Some(0),
            ),
            asm_exp_entry(
                "3DIS_B",
                seq,
                1.60,
                [150.0, 0.0, 0.0],
                asm_meta(2, 2),
                Some(0),
            ),
        ],
    );
    let rep4 = audit_fasta(&h4.service, &q2);
    assert!(
        rep4.novelty_status == ConstructNoveltyStatus::NovelComplex
            && rep4.shared_pdb_assemblies.is_empty()
    );
}

#[test]
fn unannotated_legacy_pdb_per_chain_eids_collapse_to_single_entry_below_ten() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID LegacyConsensusFam\nP9LEG0 {seq}\n//\n");
    let lf = ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK;

    let mut e1a = holo_exp_entry(
        "1LEG_A",
        Some("P9LEG0"),
        seq,
        0,
        1.50,
        b"HEM",
        &[17, 18, 19, 20],
    );
    e1a.asm = Some((RawChainAssemblyMeta::EMPTY, Some(0)));
    let mut e1b = asm_exp_entry(
        "1LEG_B",
        seq,
        1.90,
        [10.0, 0.0, 0.0],
        RawChainAssemblyMeta::EMPTY,
        Some(1),
    );
    e1b.chain.secondary_accession = Some("P9LEG0".to_owned());
    let mut e2a = asm_exp_entry(
        "2LEG_A",
        seq,
        1.90,
        [0.0, 0.0, 0.0],
        RawChainAssemblyMeta::EMPTY,
        Some(2),
    );
    e2a.chain.secondary_accession = Some("P9LEG0".to_owned());
    let mut e2b = asm_exp_entry(
        "2LEG_B",
        seq,
        1.90,
        [10.0, 0.0, 0.0],
        RawChainAssemblyMeta::EMPTY,
        None,
    );
    e2b.chain.secondary_accession = Some("P9LEG0".to_owned());

    let mut chains = vec![e1a, e1b, e2a, e2b];
    chains.extend(
        (3..=9u32).map(|i| plain_exp_entry(&format!("{i}LEG_A"), Some("P9LEG0"), seq, 0, 2.00)),
    );
    let h = build_service_with_entries(
        &sto,
        &[
            vec![make_biomt_op(0, "C", [5.5, 0.0, 0.0], lf)],
            vec![make_biomt_op(1, "D", [5.5, 0.0, 0.0], lf)],
            vec![make_biomt_op(2, "C", [5.5, 0.0, 0.0], lf)],
        ],
        chains,
    );
    let rep = audit_fasta(&h.service, &format!(">LEG\n{seq}\n"));
    assert!(
        rep.cofactors.iter().any(|c| c.label == "HEM"),
        "9 entries keep HEM: {:?}",
        rep.cofactors
    );
}

#[test]
fn pv3dcof2_monoatomic_metal_consensus_valence_and_coassisted_overlap_guard() {
    use crate::chain_eval::holo_propagate::AccessionHoloConsensusCache;
    use pvault_core::types::LIGAND_FLAG_COORD_VALENCE_VERIFIED;

    let seq = "MKTAYCHCHAHCHSFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEV";
    let tmp = tempfile::tempdir().expect("tmp");
    let path = tmp.path().join("metal_cons.p3d");
    let mut pw = StructureVaultWriter::new();
    let mk = |acc: &str, sec: &str| build_compact_zn_entry(acc, Some(sec), seq, 1.80).chain;

    pw.add_chain_with_ligand_contacts(
        mk("1ZV0_A", "P9M001"),
        vec![mk_lig_contact(
            b"ZN",
            (4, 2, 2),
            22,
            LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            vec![5, 7, 9, 11],
        )],
    )
    .expect("valid zn");
    for i in 1..=5u32 {
        pw.add_chain_with_ligand_contacts(
            mk(&format!("1ZS{i}_A"), "P9M001"),
            vec![mk_lig_contact(b"ZN", (2, 0, 1), 25, 0, vec![5, 7, 9, 11])],
        )
        .expect("salt zn");
    }
    for i in 0..6u32 {
        pw.add_chain(plain_exp_entry(&format!("1ZA{i}_A"), Some("P9M001"), seq, 0, 1.9).chain)
            .expect("apo");
    }
    pw.add_chain_with_ligand_contacts(
        mk("2MG0_A", "P9M002"),
        vec![
            mk_lig_contact(b"ATP", (8, 0, 2), 27, 0, vec![5, 7, 9]),
            mk_lig_contact(b"MG", (1, 0, 1), 21, 0, vec![5, 7]),
        ],
    )
    .expect("co-mg");
    for i in 1..=9u32 {
        pw.add_chain_with_ligand_contacts(
            mk(&format!("2MD{i}_A"), "P9M002"),
            vec![
                mk_lig_contact(b"ATP", (8, 0, 2), 27, 0, vec![40, 41, 42]),
                mk_lig_contact(b"MG", (1, 0, 1), 21, 0, vec![5, 7]),
            ],
        )
        .expect("disjoint mg");
    }
    pw.finish(&path).expect("finish");
    let p3d =
        StructureVaultReader::open(LocalP3dMmapStorage::open(&path).expect("mmap")).expect("open");

    let span = CanonicalDomainSpan {
        start: 0,
        len: u16::try_from(seq.len()).expect("len"),
    };
    let (zn, mg) = (
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"MG"),
    );
    let res = parse_res(seq);
    let mut dummy =
        build_synthetic_precomputed_3d(&res, synthesize_compact_globular_backbone(&res), None);

    dummy.resolved_3d.secondary_accession = Some("P9M001".to_owned());
    let mut c1 = AccessionHoloConsensusCache::new(Some(&dummy), None);
    assert_eq!(c1.count_group_occupancy_for_span(&p3d, span, zn), (1, 12));
    assert!(
        !c1.build_span_consensus_for_codes(&p3d, span, &[zn])
            .admits_code(zn)
    );

    dummy.resolved_3d.secondary_accession = Some("P9M002".to_owned());
    let mut c2 = AccessionHoloConsensusCache::new(Some(&dummy), None);
    assert_eq!(c2.count_group_occupancy_for_span(&p3d, span, mg), (1, 10));
    assert!(
        c2.build_span_consensus_for_codes(&p3d, span, &[mg])
            .admits_code(mg)
    );
}

#[test]
fn classify_disulfide_pair_vicinal_vs_structural_and_symmetry() {
    for (i, j) in [(32, 35), (35, 32), (1, 4), (u16::MAX - 3, u16::MAX)] {
        assert_eq!(
            classify_disulfide_pair(i, j),
            DisulfideClass::CatalyticVicinalCxxC
        );
    }
    for (i, j) in [
        (0, 0),
        (10, 10),
        (10, 11),
        (10, 12),
        (10, 14),
        (1, 100),
        (u16::MIN, u16::MAX),
    ] {
        assert_eq!(classify_disulfide_pair(i, j), DisulfideClass::Structural);
        assert_eq!(classify_disulfide_pair(j, i), DisulfideClass::Structural);
    }
}

#[test]
fn audit_ki01_membrane_intent_retires_cys_scrubbed_while_preserving_wt_cropped_core() {
    let mut seq = vec![Residue::A; 40];
    seq[15] = Residue::C;
    seq[22] = Residue::C;
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(16),
                hse_up: 1,
                coord_8a: 1,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(23),
                hse_up: 2,
                coord_8a: 1,
            },
        ],
        ..default_surface_audit()
    };
    let (clade, aligned_cols) = make_unconserved_cys_clade(&seq);
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    crop.crop_applied = true;
    crop.recommended_span = ConstructSpan1::from_raw_1based(5, 35);
    let decision = crate::chain_eval::CropDecision::Recommended {
        span: ConstructSpan1::from_raw_1based(5, 35).expect("span"),
        reason: crate::chain_eval::CropReason::DisorderedOverhang,
        preserve_native_sp_in_variant: false,
        emit_variant: true,
    };

    // Even when a direct caller passes `include_mutagenic_rescue = true` under `Membrane` intent,
    // `cys_scrubbed` is strictly suppressed while `wt_cropped_core` is preserved.
    let mem_panel = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: Intent::Membrane,
        soluble_core_crop: &crop,
        crop_decision: &decision,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        protected_cys: VariantProtectedCys::NONE,
    });
    assert!(
        mem_panel.iter().any(|v| v.variant_id == "wt_cropped_core"),
        "wt_cropped_core must remain preserved under Membrane intent"
    );
    assert!(
        !mem_panel.iter().any(|v| v.variant_id == "cys_scrubbed"),
        "AUDIT-KI-01: Membrane intent must emit zero cys_scrubbed mutations"
    );

    // Control: the identical fixture under Cytosolic intent still synthesizes `cys_scrubbed`.
    let cyto_panel = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: Intent::Cytosolic,
        soluble_core_crop: &crop,
        crop_decision: &decision,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        protected_cys: VariantProtectedCys::NONE,
    });
    assert!(
        cyto_panel.iter().any(|v| v.variant_id == "cys_scrubbed"),
        "Cytosolic control must still emit cys_scrubbed"
    );
}

fn emit_truncated_cys_diag_for_test(
    seq: &[Residue],
    exposed: &[ConstructPos1],
    truncated_ss: &[ConstructPos1],
    monomeric_exposed: &[ConstructPos1],
    low_plddt: &[ConstructPos1],
) -> TestDiagnosticItem {
    let surf = ChainSurfaceAuditDto {
        template_accession: Some("1LZ1_A".to_owned()),
        exposed_free_cysteines: exposed.iter().copied().map(mk_exposed).collect(),
        exposed_free_cysteines_total_count: u16::try_from(exposed.len()).expect("u16"),
        ..default_surface_audit()
    };
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf),
        &SurfaceCysEvalContext {
            intent: Intent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: monomeric_exposed,
            low_plddt_exposed_cys_1based: low_plddt,
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            truncated_native_disulfide_cys_1based: truncated_ss,
        },
    );
    let mut ch = make_minimal_chain_dto(seq);
    ch.surface_audit = Some(surf);
    let diags = w2b_diag_spec(&ch, Intent::Secreted)
        .surface_cys(eval)
        .emit();
    find_code(&diags, AuditIssueCode::ExposedFreeCysteine3d)
        .expect("EXPOSED_FREE_CYSTEINE_3D emitted")
        .clone()
}

fn build_synthetic_intact_disulfide_p3d(
    full_seq: &[Residue],
    cys_a: usize,
    cys_b: usize,
    free_cys: usize,
) -> Arc<pvault_query::service::discovery::PrecomputedCluster3d> {
    let mut atoms: Vec<BackboneResidueAtoms> = (0..full_seq.len())
        .map(|i| place_atom_with_cb([(i as f32) * 4.5, 0.0, 25.0]))
        .collect();
    let a_atom = place_atom_with_cb([12.0, 0.0, 0.0]);
    let rot180_x = |p: [f32; 3]| [p[0], 3.5 - p[1], -p[2]];
    let b_atom = BackboneResidueAtoms {
        n: rot180_x(a_atom.n),
        ca: rot180_x(a_atom.ca),
        c: rot180_x(a_atom.c),
        o: rot180_x(a_atom.o),
        cb: rot180_x(a_atom.cb),
    };
    atoms[cys_a] = a_atom;
    atoms[cys_b] = b_atom;
    atoms[free_cys] = place_atom_with_cb([180.0, 20.0, 0.0]);

    let mut best_chis = (0.0f32, 0.0f32);
    let mut best_d2 = f32::INFINITY;
    for a in 0..36 {
        let ca = -core::f32::consts::PI + (a as f32) * (core::f32::consts::TAU / 36.0);
        let Some(sg_a) = pvault_3d::sidechain::reconstruct_cys_sg(&atoms[cys_a], ca) else {
            continue;
        };
        for b in 0..36 {
            let cb = -core::f32::consts::PI + (b as f32) * (core::f32::consts::TAU / 36.0);
            let Some(sg_b) = pvault_3d::sidechain::reconstruct_cys_sg(&atoms[cys_b], cb) else {
                continue;
            };
            let d2 = (sg_a[0] - sg_b[0]).powi(2)
                + (sg_a[1] - sg_b[1]).powi(2)
                + (sg_a[2] - sg_b[2]).powi(2);
            if (d2 - 2.03f32 * 2.03).abs() < (best_d2 - 2.03f32 * 2.03).abs() {
                best_d2 = d2;
                best_chis = (ca, cb);
            }
        }
    }
    assert!(
        (1.40..=2.55).contains(&best_d2.sqrt()),
        "synthetic Cys-Cys SG distance must be covalent disulfide, got {:.2} A",
        best_d2.sqrt()
    );
    let mut chis = vec![[f32::NAN; 4]; full_seq.len()];
    chis[cys_a][0] = best_chis.0;
    chis[cys_b][0] = best_chis.1;
    chis[free_cys][0] = -core::f32::consts::FRAC_PI_3;

    let mut intact_p3d = build_synthetic_precomputed_3d(full_seq, atoms.clone(), None);
    let mut frame_with_chi =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(full_seq, &atoms, Some(&chis))
            .expect("valid cartesian frame with authentic chi1");
    frame_with_chi.quality_q = vec![88u8; full_seq.len()];
    intact_p3d.resolved_3d.ensemble.state0 = frame_with_chi;
    intact_p3d.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    intact_p3d.resolved_3d.primary_accession = Some("1LZ1_A".to_owned());
    Arc::new(intact_p3d)
}

#[test]
fn issue_2_4_truncated_lysozyme_persists_intact_disulfide_mask_projects_and_rebases() {
    use crate::chain_eval::PrecomputedChainSpine;
    use crate::surface_and_rescue::PrecomputedChainSpineCore;
    use pvault_core::biophysics::CleavageEvalOptions;

    // Non-repetitive 80-aa lysozyme-like secreted sequence:
    // - Covalent intrachain disulfide Cys10 (idx 9) <-> Cys74 (idx 73) (SG–SG ~2.03 Å)
    // - Genuine non-disulfide exposed free Cys35 (idx 34) far from all other Cys
    const BASE_80: &str =
        "KVFERAELAATLKRLGMDGYRGISLANWMALAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWANDGKTPGAVNAAHLS";
    let mut full_seq = parse_res(BASE_80);
    assert_eq!(full_seq.len(), 80);
    full_seq[9] = Residue::C;
    full_seq[34] = Residue::C;
    full_seq[73] = Residue::C;
    let intact_p3d = build_synthetic_intact_disulfide_p3d(&full_seq, 9, 73, 34);

    let trunc_seq = full_seq[..60].to_vec();
    let trunc_poly = PolypeptideSlice::full_length(&trunc_seq);
    let spine_core = PrecomputedChainSpineCore::build(trunc_poly, Some(intact_p3d.as_ref()));
    assert!(
        spine_core.intact_sg_disulfide_cys_mask.get(9) == Some(&true)
            && spine_core.intact_sg_disulfide_cys_mask.get(73) == Some(&true)
            && spine_core.intact_sg_disulfide_cys_mask.get(34) == Some(&false),
        "Persisted Step-2 intact_sg_disulfide_cys_mask must mark Cys10-Cys74 only"
    );

    let proj = spine_core.projection.clone().expect("truncated projection");
    let mut spine = PrecomputedChainSpine::empty_short_circuit(trunc_seq.len());
    spine.pre_resolved_3d = Some(Arc::clone(&intact_p3d));
    spine.core = spine_core;

    let full_str: String = full_seq.iter().map(|r| r.to_char()).collect();
    let h = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID Lyz\nLYZ_INTACT/1-{} {full_str}\n//\n",
        full_str.len()
    ));
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        trunc_poly,
        Intent::Secreted,
        CleavageEvalOptions::default(),
    );
    let crop = compute_soluble_core_crop(trunc_poly);
    let admitted = vec![crate::structural_model::AdmittedDomainTemplate {
        topology: crate::structural_model::DomainTopologySpan::Contiguous(cspan(1, 60)),
        residue_map: crate::structural_model::DomainResidueMap::identity(60),
        p3d: Arc::clone(&intact_p3d),
        afdb_disorder_track: None,
        proj,
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: true,
    }];
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let mut unified = AuditSvc(&h.service).evaluate_chain_domains_surface_and_rescue(
        admitted,
        &crate::surface_and_rescue::UnifiedDomain3dEvalInput {
            construct_slice: trunc_poly,
            intent: Intent::Secreted,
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
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask: FrameMask::from_vec(vec![true; trunc_seq.len()]),
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::StandardOnly,
        },
        &mut mpnn_cache,
    );
    assert_eq!(
        unified
            .structural_model
            .truncated_native_disulfide_cys_1based,
        vec![cpos(10)],
        "Only severed native disulfide Cys10 (not genuine free Cys35) must be projected"
    );

    unified.structural_model.rebase_construct_positions(20, 100);
    assert_eq!(
        unified
            .structural_model
            .truncated_native_disulfide_cys_1based,
        vec![cpos(30)]
    );
}

#[test]
fn issue_2_4_truncated_native_disulfide_remediation_cys_scrubbed_and_severity_monotonicity() {
    let mut trunc_seq = vec![Residue::A; 60];
    trunc_seq[9] = Residue::C;
    trunc_seq[34] = Residue::C;
    trunc_seq[49] = Residue::C;

    // 1. Severed-only (Cys10) under Secreted intent -> Warning + restore-partner guidance.
    let d_sev = emit_truncated_cys_diag_for_test(&trunc_seq, &[cpos(10)], &[cpos(10)], &[], &[]);
    assert_eq!(d_sev.severity, Sev::Warning);
    let rem_sev = d_sev.remediation.as_deref().unwrap_or("");
    assert!(
        rem_sev.contains("Extend the construct")
            && rem_sev.contains("native disulfide partner")
            && !rem_sev.contains("Mutate exposed unpaired free Cys to Ser/Ala"),
        "Severed native disulfide remediation must advise restoring partner: {rem_sev}"
    );

    // 2. Mixed severed (Cys10) + genuine free (Cys35) -> protects Cys10, targets ONLY Cys35.
    let d_mix =
        emit_truncated_cys_diag_for_test(&trunc_seq, &[cpos(10), cpos(35)], &[cpos(10)], &[], &[]);
    assert_eq!(d_mix.severity, Sev::Warning);
    let rem_mix = d_mix.remediation.as_deref().unwrap_or("");
    assert!(
        rem_mix.contains("Cys10")
            && rem_mix.contains("restore the excised native disulfide partner")
            && rem_mix.contains("Cys35"),
        "Mixed remediation must protect Cys10 and target only Cys35: {rem_mix}"
    );

    // 3. `variants.rs` cys_scrubbed excludes Cys10 while still scrubbing unconserved Cys35.
    let surf_mixed = ChainSurfaceAuditDto {
        template_accession: Some("1LZ1_A".to_owned()),
        exposed_free_cysteines: vec![mk_exposed(cpos(10)), mk_exposed(cpos(35))],
        exposed_free_cysteines_total_count: 2,
        ..default_surface_audit()
    };
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&trunc_seq));
    let (clade, aligned_cols) = make_unconserved_cys_clade(&trunc_seq);
    let panel = synthesize_variant_panel(&VariantSynthesisContext {
        raw_residues: &trunc_seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: Intent::Secreted,
        soluble_core_crop: &crop,
        crop_decision: &crate::chain_eval::CropDecision::NotNeeded,
        surface_audit: Some(&surf_mixed),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        protected_cys: VariantProtectedCys {
            ig_class: IgBiologyClass::None,
            putative_lowres_conserved_disulfides: &[],
            monomeric_secreted_protected_cys: &[cpos(10)],
        },
    });
    let scrub = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("genuine Cys35 must still synthesize cys_scrubbed");
    assert_eq!(
        scrub
            .mutations_applied
            .iter()
            .map(|m| m.expressed_pos)
            .collect::<Vec<_>>(),
        vec![cpos(35)],
        "cys_scrubbed must exclude severed native disulfide Cys10 and mutate only Cys35"
    );

    // 4. Protected-only severity monotonicity: TruncatedNativeDisulfidePartner (Cys10) +
    //    LowPlddtLoopMonomeric (Cys50) with zero non-protected Cys retains Warning under Secreted.
    let d_mono = emit_truncated_cys_diag_for_test(
        &trunc_seq,
        &[cpos(10), cpos(50)],
        &[cpos(10)],
        &[cpos(10), cpos(50)],
        &[cpos(50)],
    );
    assert_eq!(
        d_mono.severity,
        Sev::Warning,
        "Co-occurring low-pLDDT Cys must NOT downgrade severed native disulfide Warning to Info"
    );
    assert!(
        d_mono
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("restore the excised native disulfide partner")
    );

    // 5. Control: genuine non-disulfide free Cys only still gets standard Secreted remediation.
    let d_ctrl = emit_truncated_cys_diag_for_test(&trunc_seq, &[cpos(35)], &[], &[], &[]);
    assert!(
        d_ctrl
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Mutate exposed unpaired free Cys to Ser/Ala")
    );
}
