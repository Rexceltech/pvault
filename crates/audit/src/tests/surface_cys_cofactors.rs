//! Domain 4: 3D Surface, HSE/SAP, Disulfides, Secreted-Monomer Cys (RW-1) & Cofactors/Metals (RW-3/RW-7) Tests.

use super::super::*;
use super::fixtures::{
    CAMELID_VHH, CANONICAL_GST, CANONICAL_MBP, KRAS_188, LigandContactSpec, TRASTUZUMAB_VH,
    TRASTUZUMAB_VL, TestBackboneGeometry, TestDiagFixtureSpec, TestP3dChainSpec,
    TestP3dChainSpecExt, TestVaultHandle, assert_coherent, assert_has_code, assert_has_conflict,
    assert_no_code, assert_no_code_str, assert_no_conflict, audit_fasta, audit_with_intent,
    build_polymorphic_audit_test_service, build_service_in_dir, build_synthetic_precomputed_3d,
    build_test_chain_diagnostics, build_test_chain_diagnostics_with_motifs,
    build_wave6_p3d_vault_chain, classify_disulfide_pair, cpos, cspan, dag1_human_residues,
    default_motif_ctx, default_stub_chain, default_surface_audit, find_code,
    make_assembly_meta as asm_meta, make_biomt_op, make_lig_contact, make_minimal_chain_dto,
    make_minimal_report, make_pdb_hit, mk_pfam_domain_span as mk_domain, mutate_ascii,
    open_sto_p3d_vault_unwarmed, open_sto_vault, parse_res, place_atom_with_cb,
    scan_and_partition_chain_motifs, shift_atoms, summary_from_test_chain,
    synthesize_compact_core_with_extended_tails, synthesize_compact_globular_backbone,
    validate_holo_chain_cofactors, write_p3d_vault_with_ligands, write_stockholm_pvault,
};
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::holo_propagate::is_crystallographic_buffer_sugar;
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, ContextualMotifContext, EvaluatedChainKind,
    FitnessEvalOutcome, IgBiologyClass, InterchainDisulfideCoverage, SurfaceCysEval,
    SurfaceCysEvalContext, apply_pure_antibody_substrate_gate, partition_chain_motifs,
};
use crate::linkers_orthologs::{IgClassifyInput, PdomFamilySummary, classify_ig_biology_class};
use crate::projection::AtomConstructProjection;
use crate::structural_model::ChainStructuralModel;
use crate::surface_and_rescue::{
    MsaAtomConservationCtx, Tm3dRefutationOutcome, any_atom_is_covalent_sg_disulfide,
    build_spine_crop_with_3d_tm_guard, project_msa_cys_his_freq_to_atoms,
};
use pvault_3d::DisulfideCysPairDto;
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun, synthesize_ideal_backbone};
use pvault_core::biophysics::{
    BayesianDecisionTier, CleavageEvalOptions, ConstructCompartmentIntent as Intent,
    ConstructDiagnosticCategory, DecisionCostProfile, EvidenceTermKind, ExpressionHost,
    LoopEvidenceInput, SignalPeptideOverride, TailAnchoredPrior, Tm3dSlabEvidence,
    TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext, TmTopologyFusionInput,
    TopologySpanKind, compute_soluble_core_crop, evaluate_cleavage_and_mature_profile,
    evaluate_cleavage_and_mature_profile_with_options, evaluate_isoelectric_buffer_audit,
    fuse_tm_helix_and_loop_sidedness,
};
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CanonicalSpan0,
    CentroidCol0, ClusterId, CofactorCode, ConstructPos1, FrameMask, LogoResidueCount,
    ModelAtomSpan1, P3D_NO_ASSEMBLY_ENTRY, P3dChainId, PolypeptideSlice, Pos1, RawAssemblyOp,
    RawChainAssemblyMeta, RawP3dChainEntry, Residue, SequenceTermini, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::reader::{
    CladeConservationProfile, ClusterSelector, ColumnConservationStats, FoldabilityTier,
    VaultReader,
};
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::template_resolver::{
    SeqHashProbePolicy, UniqueSeqCandidateBuffer,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dSourceFilter, P3dStructuralSearchHitDto,
    StructureVaultReader, StructureVaultWriter,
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
    assert_coherent(&rep, "rw5_unvetted_raw");
}

#[test]
fn rw2_pocket_deletion_preserves_vetted_cofactor() {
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
    // 1. Deleting a non-coordinating flanking residue (idx 12) leaves all 4 His donors intact -> ZN stays vetted.
    let fasta_flank = format!(">DEL_FLANK13\n{}{}", &base[..12], &base[13..]);
    let mut q_flank = ConstructAuditQuery::new(&fasta_flank);
    q_flank.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_flank = svc.audit_construct(&q_flank).expect("audit flank del");
    assert!(
        !rep_flank.chains[0].cofactors.is_empty(),
        "All 4 coordinating His intact after flanking deletion must keep ZN vetted"
    );
    assert_coherent(&rep_flank, "rw2_pocket_flank_del");

    // 2. Deleting a coordinating His donor (His15 -> 3/4 donors on tetrahedral ZN site) fires
    //    EXCISED_METAL_OR_CATALYTIC_SITE and enforces strict mutual exclusion against ZN hints
    //    (`INV-W14A-PFAM-EXP-REFUTE-3`, zero self-contradiction).
    let fasta = format!(">DEL_H15\n{}{}", &base[..14], &base[15..]);
    let mut q = ConstructAuditQuery::new(&fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("audit pocket del");

    assert!(
        rep.conflicts
            .iter()
            .any(|c| c.code == AuditConflictCode::ExcisedMetalOrCatalyticSite),
        "Deleting 1/4 tetrahedral ZN His donors must emit EXCISED_METAL_OR_CATALYTIC_SITE"
    );
    assert!(
        rep.chains[0].cofactors.is_empty(),
        "Excised ZN must be stripped so COFACTOR_SUPPLEMENTATION_HINT never contradicts EXCISED_METAL_OR_CATALYTIC_SITE"
    );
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
    spine.direct_fes_cys_construct_indices = vec![10, 13];
    let (mut ss, mut collected) = (Vec::new(), Vec::new());
    super::super::surface_and_rescue::collect_spine_disulfide_and_redox_cys(
        &spine,
        true,
        &[],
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
    // CRIT-4 (`INV-COF2-DIRECT-METAL-1`): porphyrin/heme metal masking strictly requires
    // central-metal direct coordination contacts (`direct_metal_contact_positions`);
    // attach axial Fe contacts at 10 & 13 while keeping 14 as a macrocycle-only edge contact.
    let mut hem_contact = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"HEM"),
        donor_atom_count: 2,
        cys_donors: 2,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 23,
        flags: 0,
        contact_positions: vec![10, 13, 14],
    });
    hem_contact.direct_metal_contact_positions = vec![10, 13];
    p3d.resolved_3d.ligand_contacts = vec![hem_contact];

    let build_core = |p: &PrecomputedCluster3d| {
        let holo = validate_holo_chain_cofactors(p, &seq, false);
        let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice: PolypeptideSlice::full_length(&seq),
            pre_resolved_3d: Some(p),
            afdb_disorder_track: None,
            sp_override: SignalPeptideOverride::Predicted,
            direct_fes_cys_construct_indices: &[],
            vetted_primary_metal_atom_contacts: holo.vetted_primary_metal_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        (holo, core)
    };

    let (holo, core) = build_core(&p3d);
    assert!(
        holo.direct_primary_verified_cofactors
            .contains(&CofactorCode::from_ascii_const(b"HEM"))
    );
    assert!(!holo.vetted_primary_metal_atom_contacts.as_ref().is_empty());
    assert_eq!(
        holo.vetted_primary_metal_atom_contacts
            .as_ref()
            .porphyrin_direct_metal_slice(),
        &[10, 13],
        "macrocycle-only edge contact 14 must NOT leak into porphyrin direct-metal mask"
    );
    assert!(
        core.motif_metal_ligand_mask[10] || core.motif_metal_ligand_mask[13],
        "HEM masks axial Cys"
    );
    assert!(
        !core.motif_metal_ligand_mask[14],
        "HEM macrocycle-only contact 14 stays unmasked under CRIT-4"
    );

    p3d.resolved_3d.bound_cofactors = vec![CofactorCode::from_ascii_const(b"ATP")];
    p3d.resolved_3d.ligand_contacts = vec![make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"ATP"),
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 30,
        flags: 0,
        contact_positions: vec![10, 13, 14],
    })];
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
    assert!(dms_locked.top_single_mutants.is_empty());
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
    assert_eq!(zn.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert!(zn.in_primary_template);
    assert_eq!(zn.donor_count, Some(3));
    let b22 = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "B22")
        .expect("SmallMoleculeOrInhibitor B22 must surface transparently in unified cofactors[]");
    assert_eq!(b22.tier, CofactorEvidenceTier::SmallMoleculeOrInhibitor);
    assert!(b22.in_primary_template);
    assert!(b22.verified_3d);
    assert_eq!(zn.binding_span, Some(cspan(21, 31)));

    let salt_ligs = vec![mk_lig_contact(b"ZN", (2, 0, 1), 24, 0, vec![20, 24, 30])];
    let svc_salt = build_service_with_pv3dcof2(&sto, vec![(chain, salt_ligs)]);
    let rep_salt = audit_fasta(&svc_salt, &format!(">ABL1_SALT\n{seq}"));
    let salt_zn = rep_salt.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "ZN")
        .expect(
            "Unvetted crystal-salt ZN must surface transparently as LowOccupancyOrUnvettedMetal",
        );
    assert_eq!(
        salt_zn.tier,
        CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
    );
    assert_eq!(salt_zn.donor_count, Some(2));
    assert!(
        !rep_salt.has_observation_code(AuditObservationCode::CofactorSupplementationHint),
        "LowOccupancyOrUnvettedMetal salt ZN must never emit COFACTOR_SUPPLEMENTATION_HINT"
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
    let crop = compute_soluble_core_crop(poly);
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
    dto.cluster_neff = Some(64.0);
    dto.homolog_count = 120;
    dto.evidence_coverage =
        EvidenceCoverageDto::from_input(crate::dto::ChainEvidenceCoverageInput {
            homolog_count: 120,
            neff: Some(64.0),
            domain_count: dto.domains.len(),
            template_coverage_pct: None,
            template_target_coverage_pct: None,
            structure_3d_constraint: crate::dto::Structure3dCoverageConstraint::Unconstrained,
        });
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
    (dto, dag1_motifs.liability_motifs)
}

fn build_test_dag1_chain_dto(dag1: &[Residue]) -> ChainViabilityDto {
    build_test_dag1_chain_dto_with_motifs(dag1).0
}

#[test]
fn wave1_dag1_human_factual_diagnostics() {
    let dag1 = dag1_human_residues();
    let (dag1_dto, dag1_motifs) = build_test_dag1_chain_dto_with_motifs(&dag1);
    let diags =
        build_test_chain_diagnostics_with_motifs(&dag1_dto, Intent::Cytosolic, &dag1_motifs);
    for code in [
        TestDiagCode::Conflict(AuditConflictCode::TmInCytosolic),
        TestDiagCode::Observation(AuditObservationCode::NativeAutoproteolyticMotif),
        TestDiagCode::Conflict(AuditConflictCode::DisulfideInCytosolic),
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
fn wave2_dag1_human_3d_compartment_isolation() {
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
}

#[test]
fn wave2_bidirectional_projection_partial_template() {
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
fn wave15a_tier1_isoelectric_buffer_audit_is_strictly_reduced() {
    let c4 = parse_res("MKAVCGKCGAHGAYGKGHAYGVAGCGKCGAHGAYGKA");
    let reduced = evaluate_isoelectric_buffer_audit(&c4).expect("c4 canonical");
    assert!(reduced.active_pi.is_finite());
    let curve = reduced.charge_curve_ph55_95.expect("curve");
    // Monotonically decreasing net charge from pH 5.5 to pH 9.5 with all 4 Cys titratable.
    assert!(
        curve[0] > curve[16],
        "titration curve must decrease with pH"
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
    assert!(
        !rep0
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditConflictCode::SignalPeptideInCytosolic
                || d.message.contains("uncleaved hydrophobic signal peptide"))
    );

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

    let mut q_raw1 = ConstructAuditQuery::new(anchored_motif_dom);
    q_raw1.intent = Intent::Secreted;
    q_raw1.host = Some(ExpressionHost::Mammalian);
    let rep_raw1 = svc.audit_construct(&q_raw1).expect("raw1");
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
        assert_no_code(
            &rep.all_diagnostics(),
            AuditSkippedCode::Surface3dSkipped,
            label,
        );
    }
}

#[test]
fn rca1a_surface_3d_coverage_floor() {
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
    let diags = build_test_chain_diagnostics(&low_cov_dto, Intent::Cytosolic);
    assert_has_code(&diags, AuditSkippedCode::Surface3dSkipped, "low_cov");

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
    q_tiny.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_tiny = tiny_svc.audit_construct(&q_tiny).expect("tiny audit");
    assert!(rep_tiny.chains[0].surface_audit.is_none());
    let td = rep_tiny.all_diagnostics();
    assert_has_code(&td, AuditSkippedCode::Surface3dSkipped, "tiny");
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

#[test]
fn wave3_metal_serde_crop_recount() {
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
}

#[test]
fn wave3_contextual_motifs_sea_ploop_nglyc_inventory() {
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
    for (intent, expected_nglyc) in [(Intent::Cytosolic, 0usize), (Intent::Secreted, 2usize)] {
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
        assert_eq!(m.nglyc_sequon_spans.len(), expected_nglyc);
    }

    let flz1_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&flz1));
    let flz1_cyto = scan_and_partition_chain_motifs(
        &flz1,
        Intent::Cytosolic,
        false,
        0,
        &flz1_crop.topology_spans,
        None,
    );
    assert!(flz1_cyto.nglyc_sequon_spans.is_empty());
    let flz1_sec = scan_and_partition_chain_motifs(
        &flz1,
        Intent::Secreted,
        false,
        0,
        &flz1_crop.topology_spans,
        None,
    );
    assert_eq!(flz1_sec.nglyc_sequon_spans.len(), 3);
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
fn wave5_info_tier_rollup_cofactor_hint() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    let div = mutate_ascii(&seqs[0], &[(0, b'M'), (19, b'A')]);
    let rep = audit_fasta(
        &svc,
        &format!(">unanchored_ortholog [COFACTOR=Zn(2+)]\n{div}"),
    );
    assert_eq!(rep.detected_conflicts, 0);
    assert!(rep.observation_count >= 1);
    assert_has_code(
        &rep.all_diagnostics(),
        AuditObservationCode::CofactorSupplementationHint,
        "cofactor hint",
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
        tm_score: Some(0.82),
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
        &mut mono_sink,
    );
    assert_has_code(
        &flatten_check_emissions(&mono_sink.into_emissions(), &[]),
        AuditObservationCode::ParalogousSubunitCompetition,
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
    assert_has_code(
        &div_rep.all_diagnostics(),
        AuditSkippedCode::EpistasisFitnessSkipped,
        "div_ortholog",
    );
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
fn batch5b_structured_liability_motif_protease_span() {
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
            AuditConflictCode::EndogenousProteaseCleavageSite,
            "furin",
        );
    }
    let seleno = ">seleno_chain\nMDEKTAYIAKQRQISFVKSHFSUQRLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    assert_has_code(
        &audit_fasta(&svc, seleno).all_diagnostics(),
        AuditConflictCode::SelenocysteineUgaStopRisk,
        "seleno",
    );
    assert_no_code(
        &audit_fasta(&svc, furin_ok).all_diagnostics(),
        AuditConflictCode::SelenocysteineUgaStopRisk,
        "no_seleno",
    );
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
    let run =
        |s: &VaultService<LocalMmapStorage>, hdr: &str, bytes: &[u8], cid: Option<ClusterId>| {
            let fasta = format!(">{hdr}\n{}", std::str::from_utf8(bytes).expect("ascii"));
            let mut q = ConstructAuditQuery::new(&fasta);
            q.include_epistasis = true;
            q.cluster_selector = cid.map(ClusterSelector::ById);
            s.audit_construct(&q).expect(hdr)
        };

    let mut wt_var = base.clone();
    (wt_var[0], wt_var[1]) = (b'V', b'L');
    assert!(
        run(&svc, "wt_var", &wt_var, None).chains[0]
            .construct_fitness
            .is_none()
    );

    let mut imp = base;
    imp[11] = b'D';
    // Wave 15A (`INV-W15A-EXPLICIT-ANCHOR-VEP-2`): unanchored abstains; explicit cluster_id scores!
    assert!(
        run(&svc, "imp_w12d_unanchored", &imp, None).chains[0]
            .construct_fitness
            .is_none()
    );
    let rep_imp = run(&svc, "imp_w12d", &imp, Some(ClusterId::ZERO));
    assert_eq!(
        rep_imp.chains[0]
            .construct_fitness
            .as_ref()
            .expect("fit")
            .effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );

    let (_tmp_x, svc_x, mut imp_x) = build_deep_clade_w12_test_service(b'X');
    imp_x[11] = b'D';
    let rep_x = run(&svc_x, "imp_w12d_x", &imp_x, Some(ClusterId::ZERO));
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

pub(super) fn compact_bundle_atoms(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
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
    let q_wt = ConstructAuditQuery::new(&wt_fasta);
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
        AuditObservationCode::CofactorBufferStabilityHint,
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
    assert!(
        !rep_p
            .cofactors
            .iter()
            .any(|c| c.tier.is_biological_cofactor()),
        "pseudoenzyme must have zero biological cofactors, got: {:?}",
        rep_p.cofactors
    );
    let pd = rep_p.all_diagnostics();
    // A1 (`INV-W9B-1`): mutated catalytic metal site fires EXCISED_METAL_OR_CATALYTIC_SITE and
    // suppresses contradictory COFACTOR_CHECK_SKIPPED.
    assert_has_code(
        &pd,
        AuditConflictCode::ExcisedMetalOrCatalyticSite,
        "pseudo",
    );
    assert_no_code(&pd, AuditSkippedCode::CofactorCheckSkipped, "pseudo");
    assert_no_code_str(&pd, "APO_NO_COFACTOR_PASS", "pseudo");
}

#[test]
fn pr3_singleton_neff_skips_and_fes_substrate_diags() {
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
    assert_eq!(ep_skip.kind, super::TestFindingKind::Skipped);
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
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&cofs, &[], &mut out_diags);
    let flat_out = flatten_check_emissions(
        &out_diags.into_emissions(),
        std::slice::from_ref(&fes_chain),
    );
    assert_has_code(
        &flat_out,
        AuditObservationCode::FeSClusterO2LabileWarn,
        "sf4",
    );
    assert_has_code(
        &flat_out,
        AuditObservationCode::CofactorSubstrateNote,
        "upg",
    );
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
        AuditConflictCode::SignalPeptideInCytosolic,
        "non_sp_exact",
    );

    // 2. Exact match with curated `has_sp=false` MUST NOT suppress de novo SP-positive sequence
    let rep_b = audit_fasta(&svc, &format!(">B\n{seq_with_sp}"));
    let ch_b = &rep_b.chains[0];
    assert!(ch_b.has_signal_peptide);
    assert_eq!(ch_b.signal_peptide_cleavage_pos, Some(expected_sp_pos));
    assert_has_code(
        &rep_b.all_diagnostics(),
        AuditConflictCode::SignalPeptideInCytosolic,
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
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(&cofs, &[], &mut diags);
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
    let sub = find_code(&otsa_d, AuditObservationCode::CofactorSubstrateNote).expect("UDP note");
    assert!(sub.message.contains("UDP") && !sub.message.contains("VDO"));

    // INV-C6: small-molecule-only ligand surfaces transparently in `cofactors[]` with zero
    // supplementation/substrate observations while honestly emitting COFACTOR_CHECK_SKIPPED
    // because no biological cofactor was evaluated.
    let (inh_cofs, inh_d) = collect(&[vec![mk(
        "STI",
        Cls::SmallMoleculeLigandOrInhibitor,
        Prov::PdbHolo,
        true,
    )]]);
    assert!(inh_cofs.iter().any(|c| {
        c.label == "STI"
            && c.cofactor_class == Cls::SmallMoleculeLigandOrInhibitor
            && c.tier == CofactorEvidenceTier::SmallMoleculeOrInhibitor
    }));
    assert_eq!(
        inh_d.len(),
        1,
        "Small-molecule-only ligand must emit zero conflict/observation hints and only honest COFACTOR_CHECK_SKIPPED: {inh_d:?}"
    );
    assert_has_code(&inh_d, AuditSkippedCode::CofactorCheckSkipped, "sti");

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
        find_code(&leak_d, AuditObservationCode::CofactorSupplementationHint)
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
fn req3_small_molecule_inhibitor_populates_pocket_mask_without_coassisting_salt_mg() {
    let mut seq40 = parse_res(&"A".repeat(40));
    (seq40[5], seq40[6]) = (Residue::D, Residue::E);
    let mut atoms: Vec<BackboneResidueAtoms> = (0..40)
        .map(|i| place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0]))
        .collect();
    atoms[6].cb = [atoms[5].cb[0] + 4.0, 0.0, 0.0];
    let mut p3d = build_synthetic_precomputed_3d(&seq40, atoms.clone(), None);
    p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"VDO"),
        CofactorCode::from_ascii_const(b"MG"),
    ];
    p3d.resolved_3d.cofactor_contact_positions = vec![5, 6];
    let res = validate_holo_chain_cofactors(&p3d, &seq40, false);
    // Wave 9 Q3 (`INV-W9-COF-NO-DRUGS`): SmallMoleculeLigandOrInhibitor (`VDO`) is dropped at the
    // source (zero drug ligands in `verified_cofactors`, zero salt `MG` co-assist).
    assert!(
        res.verified_cofactors.is_empty(),
        "SmallMoleculeLigandOrInhibitor VDO must be dropped at source and never co-assist 2-donor MG: {:?}",
        res.verified_cofactors
    );
    // Conversely, a genuine nucleotide cofactor (`ATP`) DOES co-assist `MG` in the same pocket.
    let mut p3d_atp = build_synthetic_precomputed_3d(&seq40, atoms, None);
    p3d_atp.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"ATP"),
        CofactorCode::from_ascii_const(b"MG"),
    ];
    p3d_atp.resolved_3d.cofactor_contact_positions = vec![5, 6];
    let res_atp = validate_holo_chain_cofactors(&p3d_atp, &seq40, false);
    assert!(
        res_atp
            .verified_cofactors
            .iter()
            .any(|c| c.as_str() == "ATP")
            && res_atp
                .verified_cofactors
                .iter()
                .any(|c| c.as_str() == "MG"),
        "Physiological ATP must still co-assist catalytic MG: {:?}",
        res_atp.verified_cofactors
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
fn cmm3_stage1_gsh_redox_buffer_guard_direct_template() {
    use crate::chain_eval::holo_propagate::{
        SecretoryRedoxContext as Redox, validate_direct_template_cofactors,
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

    for (redox_ctx, expect_kept) in [
        (Redox::OxidizingSecretory, false),
        (Redox::ReducingIntracellular, true),
    ] {
        let res = validate_direct_template_cofactors(&p3d_ctx, None, &seq, redox_ctx, false);
        assert_eq!(
            res.verified_cofactors.iter().any(|c| c.as_str() == "GSH"),
            expect_kept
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
        let rep = audit_fasta(&svc, &fasta);
        assert!(
            !rep.cofactors
                .iter()
                .any(|c| c.label == "GSH" && c.tier.is_biological_cofactor()),
            "Secreted SP GSH must not be admitted as biological cofactor: {:?}",
            rep.cofactors
        );
        assert!(!rep.has_observation_code(AuditObservationCode::CofactorSubstrateNote));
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
    assert!(rep_3.has_observation_code(AuditObservationCode::FeSClusterO2LabileWarn));
    let rep_4 = run_sf4(4);
    assert!(
        !rep_4
            .cofactors
            .iter()
            .any(|c| c.label == "SF4" && c.tier.is_biological_cofactor()),
        "4-Cys SF4 with mutated Cys35 must not be admitted as biological cofactor: {:?}",
        rep_4.cofactors
    );
    assert!(!rep_4.has_observation_code(AuditObservationCode::FeSClusterO2LabileWarn));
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
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(surface_cys_eval.clone())
        .emit()
}

#[test]
fn pr4_req1_ig_biology_class_adt_precedence_and_positive_classes() {
    assert_eq!(core::mem::size_of::<IgBiologyClass>(), 1);
    assert_eq!(core::mem::size_of::<Option<IgBiologyClass>>(), 1);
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
    assert_no_conflict(&rep, AuditConflictCode::TmInCytosolic, "2tm_refuted");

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
    assert_has_conflict(&grep, AuditConflictCode::TmInCytosolic, "gpcr_7tm");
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
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            sidechain_guard: crate::structural_model::SidechainGuardState::AllTrusted,
            excised_disulfide_partners: &[],
            ambiguous_cryoem_disulfide_cys_count: 0,
            authoritative_exposed_free_cysteines: &[],
            authoritative_exposed_free_cysteines_total_count: 0,
            redox_scope: &crate::cys_partition::RedoxCxxcScope::resolve(&[], cofs, &[], seq),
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
    assert_no_code(&d_fad, AuditConflictCode::DisulfideInCytosolic, "gr_fad");
    assert_no_code(&d_fad, AuditSkippedCode::Surface3dSkipped, "gr_fad");
    assert_no_code(
        &eval_cytosolic_surface_cys_diags(&gr_seq, &gr_surf, std::slice::from_ref(&nad)),
        AuditConflictCode::DisulfideInCytosolic,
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
    let ss_msg = &find_code(&d_mix, AuditConflictCode::DisulfideInCytosolic)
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
            AuditConflictCode::DisulfideInCytosolic,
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
    // INV-C4: stripping ATP leaves only SmallMoleculeOrInhibitor VDO (not vetted holo), so
    // `apply_pure_antibody_substrate_gate` retains VDO transparently while clearing the pocket mask.
    assert!(apply_pure_antibody_substrate_gate(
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
            .all(|&b| !b)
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
    #[expect(clippy::cast_precision_loss, reason = "test non_gap_count fits in f32")]
    let neff_col = non_gap_count as f32;
    ColumnConservationStats {
        col_idx: CentroidCol0::new(col_idx).expect("col"),
        dominant_residue: if p_c >= p_h { Residue::C } else { Residue::H },
        non_gap_count,
        neff_col,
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

// --- W2B Policy Hygiene (RW-4, N-Glyc Inventory & Orphan Visibility) ---

fn w2b_diag_spec(chain: &ChainViabilityDto, intent: Intent) -> TestDiagFixtureSpec<'_> {
    TestDiagFixtureSpec::new(chain)
        .vault_name(Some("sprot2503"))
        .intent(intent)
        .biology(ChainBiologyClass::default())
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
}

#[test]
fn w2b_inv2_rw4_type4_cterm_tm_sequence_intrinsic_invariance_and_tail_anchor_abstention() {
    // INV-W1-PVTOPO-TM-AUTHORITY-3 & INV-W1-BAYES-CALIB-SCOPE-4:
    // Sequence-intrinsic C-terminal TM orientation is computed strictly from sequence/3D evidence
    // (never injecting user `ConstructCompartmentIntent::Secreted` as a synthetic 0.76 SP prior),
    // and TypeIvTailAnchor honestly abstains calibrated Chow tiering while preserving heuristic verdict.
    for (kr_n, kr_c) in [(3usize, 2usize), (2, 2), (2, 3), (2, 4), (2, 7)] {
        let fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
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
        assert_eq!(
            fusion.loops[0].calibrated,
            pvault_core::biophysics::CalibratedPosterior::Abstained
        );
        assert_eq!(fusion.loops[0].tier, BayesianDecisionTier::AmbiguousAbstain);
        assert!(
            fusion.loops[0]
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::TailAnchoredPrior)
        );
    }
}

#[test]
fn w2b_inv7_factual_nglyc_sequon_inventory() {
    let fab_res = parse_res(concat!(
        "EVQLNESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
        "LQMNSLRAEDTAVYYCSRWGGDGFYANDTWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVS",
        "WNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCP"
    ));
    let part_fab = partition_chain_motifs(
        &[],
        &default_motif_ctx(PolypeptideSlice::full_length(&fab_res), Intent::Secreted),
    );
    assert!(
        part_fab
            .nglyc_sequon_spans
            .iter()
            .any(|s| s.start_1based() == 5)
    );
    assert!(
        part_fab
            .nglyc_sequon_spans
            .iter()
            .any(|s| (101..120).contains(&s.start_1based()))
    );

    let pd1 = parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSNATDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALV",
    );
    let part_pd1 = partition_chain_motifs(
        &[],
        &default_motif_ctx(PolypeptideSlice::full_length(&pd1), Intent::Secreted),
    );
    assert!(!part_pd1.nglyc_sequon_spans.is_empty());
}

#[test]
fn w2b_inv8_rw11_orphan_unverified_novel_fold_visibility_vs_short_peptide() {
    let ch = make_minimal_chain_dto(&parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ));
    let d_orph = w2b_diag_spec(&ch, Intent::Cytosolic).emit();
    let orph = find_code(&d_orph, AuditObservationCode::OrphanUnverifiedNovelFold).expect("orphan");
    assert_eq!(
        (orph.kind, orph.category),
        (
            super::TestFindingKind::Observation,
            ConstructDiagnosticCategory::StructuralNovelty
        )
    );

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
        assert_no_code(
            &d,
            AuditObservationCode::OrphanUnverifiedNovelFold,
            "suppressed",
        );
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
    conflicts: Vec<AuditConflictDto>,
    observations: Vec<AuditObservationDto>,
    host: ExpressionHost,
) -> ConstructAuditReportDto {
    let mut rep = make_minimal_report(vec![chain]);
    rep.vault = Some("sprot2503".to_owned());
    rep.novelty_status = ConstructNoveltyStatus::NovelMonomer;
    rep.host = Some(host);
    rep.conflicts = conflicts;
    rep.observations = observations;
    crate::fasta_input::recompute_normalized_report_counts_and_sort(&mut rep);
    rep
}

#[test]
fn wave2_pr4_req1_unified_resolver_sp_policy_dedup_and_multimer_rank0_short_circuit() {
    use crate::multimer::{ClassPdbRepRank, has_all_class_distinct_rank0_stem};

    let short = parse_res("MKVLLLLLLLLLLAAA");
    assert_eq!(
        SeqHashProbePolicy::raw_and_sp_mature(None).resolve_sp_mature_cut(&short),
        None
    );
    assert_eq!(
        SeqHashProbePolicy::raw_and_sp_mature(Some(5)).resolve_sp_mature_cut(&short),
        None
    );

    let sp_fab = parse_res(
        "METDTLLLWVLLLWVPGSTGDIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSG",
    );
    assert_eq!(
        SeqHashProbePolicy::raw_and_sp_mature(Some(20)).resolve_sp_mature_cut(&sp_fab),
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
fn wave2_pr4_req3b_missing_initiator_met_reconciliation() {
    let tail = &CANONICAL_MBP[2..];
    for expr_host in [
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Yeast,
    ] {
        let host = expr_host.into_effective();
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
                .emit();
            let met_diag =
                find_code(&diags, AuditObservationCode::MissingInitiatorMet).expect("missing_met");
            assert!(
                !met_diag.message.is_empty(),
                "{host:?} '{first_ch}' must report missing initiator Met"
            );
            let mut conflicts = Vec::new();
            let mut observations = Vec::new();
            for d in diags {
                match d.code {
                    TestDiagCode::Conflict(code) => conflicts.push(AuditConflictDto {
                        category: d.category,
                        chain_id: d.chain_id,
                        chain_ids: d.chain_ids,
                        spans: d.spans,
                        code,
                        message: d.message,
                        action_kind: d.action_kind,
                        action_payload: d.action_payload,
                        posterior_probability: d.posterior_probability,
                        evidence_terms: d.evidence_terms,
                    }),
                    TestDiagCode::Observation(code) => observations.push(AuditObservationDto {
                        category: d.category,
                        chain_id: d.chain_id,
                        chain_ids: d.chain_ids,
                        spans: d.spans,
                        code,
                        message: d.message,
                        action_kind: d.action_kind,
                        action_payload: d.action_payload,
                        posterior_probability: d.posterior_probability,
                        evidence_terms: d.evidence_terms,
                    }),
                    TestDiagCode::Skipped(_) => {}
                }
            }
            let rep = make_sprot_report(chain, conflicts, observations, expr_host);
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
    let blk = find_code(&flat_diags, AuditConflictCode::BlockedProteaseCleavageSite)
        .expect("blocked_protease");
    assert_eq!(blk.kind, super::TestFindingKind::Conflict);
    assert!(blk.message.contains("Cordingley et al., 1990"));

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
}

// --- Wave 2B: Cross-PDB Holo Consensus, BIOMT Assembly Ranking & Disulfide Classification ---

pub(super) struct TestP3dEntry {
    pub(super) chain: P3dChainInput,
    pub(super) asm: Option<(RawChainAssemblyMeta, Option<usize>)>,
}

pub(super) fn plain_exp_entry(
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

pub(super) fn holo_exp_entry(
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

pub(super) fn build_service_with_entries(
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
fn direct_template_holo_reader_reads_primary_template_without_cross_homolog_propagation() {
    // Gap 2.4: direct-template prosthetic metal/cofactor reader strictly reads the resolved
    // primary template without cross-homolog propagation or consensus-cache overrides.
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DirectHoloFam\nP00698 {seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DirectApoFam\nP02768 {seq}\n//\n"
    );
    let p3d = vec![
        // Primary template for P00698 has direct HEM cofactor at high resolution.
        holo_exp_entry(
            "1N5U_A",
            Some("P00698"),
            seq,
            0,
            1.20,
            b"HEM",
            &[16, 17, 18],
        ),
        plain_exp_entry("1L01_A", Some("P00698"), seq, 0, 1.80),
        // Primary template for P02768 is AFDB (apo), while a sibling PDB has SF4 — direct-template
        // mode must NOT propagate SF4 across entries onto an explicitly pinned apo AFDB model.
        TestP3dEntry {
            chain: TestP3dChainSpec::afdb("AF-P02768-F1", seq)
                .secondary("P02768")
                .quality(92)
                .build(),
            asm: None,
        },
        holo_exp_entry(
            "2H01_A",
            Some("P02768"),
            seq,
            0,
            2.40,
            b"SF4",
            &[16, 17, 18],
        ),
    ];
    let h = build_service_with_entries(&sto, &[], p3d);
    let rep_holo = audit_fasta(&h.service, &format!(">P00698\n{seq}\n"));
    assert!(
        rep_holo.cofactors.iter().any(|c| c.label == "HEM"),
        "direct primary-template HEM must be preserved: {:?}",
        rep_holo.cofactors
    );
    let rep_afdb = audit_fasta(&h.service, &format!(">AF-P02768-F1\n{seq}\n"));
    assert!(
        !rep_afdb.cofactors.iter().any(|c| c.label == "SF4"),
        "apo primary template must not cross-propagate SF4 from sibling entries: {:?}",
        rep_afdb.cofactors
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
    // P02144: sparse (< 4 PDBs: 1/3) preserves HEM via chain-local validation.
    p3d.extend(
        (1..3u32).map(|i| plain_exp_entry(&format!("3M{i:02}_A"), Some("P02144"), seq, 0, 2.00)),
    );
    // P11712: chemical-family pooled HEM+HEC (2/6 = 33% >= 25%) preserves HEM.
    p3d.extend(
        (1..5u32)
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
    // Gap 2.4: direct-template mode does not cross-propagate ligands from sibling PDBs onto an
    // explicitly pinned apo AFDB primary template.
    assert!(
        !rep_s.cofactors.iter().any(|c| c.label == "HEM"),
        "apo AFDB primary must not inherit sibling HEM: {:?}",
        rep_s.cofactors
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
    // 1LEG_A/B + 2LEG_A/B + 3LEG_A = 3 distinct PDB entries (< 4 sparse floor -> keeps HEM).
    chains.push(plain_exp_entry("3LEG_A", Some("P9LEG0"), seq, 0, 2.00));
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
        "3 collapsed PDB entries (< 4 sparse floor) keep HEM: {:?}",
        rep.cofactors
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
fn wave1_resolved_disulfide_state_gt16_overflow_and_compartment_redox_ssot() {
    use crate::chain_eval::outcomes::ResolvedDisulfideState;
    use pvault_3d::DisulfideCysPairDto;

    // 18 proven 3D structural disulfides, capped at 16 wire entries + 2 overflow.
    let pairs: Vec<DisulfideCysPairDto> = (0..16u16)
        .map(|k| DisulfideCysPairDto {
            res_i_1based: cpos(1 + k * 6),
            res_j_1based: cpos(6 + k * 6),
            ca_distance_a: 5.5,
            cb_distance_a: 3.7,
        })
        .collect();
    let _seq_res: Vec<Residue> = (0..120)
        .map(|i| if i % 3 == 0 { Residue::C } else { Residue::A })
        .collect();
    let surf = ChainSurfaceAuditDto {
        disulfide_pairs: pairs,
        disulfide_pairs_total_count: 18,
        interchain_disulfide_cysteines_count: 2,
        ..default_surface_audit()
    };

    // Structural disulfide geometry preserves all 18 intrachain + 2 interchain counts (zero >16 truncation).
    let state = ResolvedDisulfideState::from_surface(Some(&surf));
    assert_eq!(state.disulfide_pairs_total_count, 18);
    assert_eq!(state.raw_interchain_disulfide_cys_count, 2);
    // oxidizing_3d_disulfides = 18 intrachain (incl. 2 overflow) + 2 interchain = 20.
    assert_eq!(state.oxidizing_3d_disulfides, Some(20));
    assert_eq!(
        ResolvedDisulfideState::oxidizing_3d_disulfides_from_surface(Some(&surf)),
        Some(20)
    );
    let (struct_cnt, _) = state.classify_structural_pairs(
        &surf,
        &crate::cys_partition::RedoxCxxcScope::chain_wide(
            crate::cys_partition::RedoxCxxcPolicy::NonRedoxFold,
        ),
    );
    assert_eq!(struct_cnt, 18);

    // SURFACE_3D_SKIPPED: strictly 0 structural pairs and None oxidizing_3d_disulfides.
    let no3d_state = ResolvedDisulfideState::from_surface(None);
    assert_eq!(no3d_state.disulfide_pairs_total_count, 0);
    assert_eq!(no3d_state.oxidizing_3d_disulfides, None);
}

#[test]
fn wave15a_exposed_free_cys_is_factual_geometry_only_and_mpnn_length_skip_emits() {
    use crate::chain_eval::{AuditSuiteRequest, OneDDiagnosticsContext};
    use crate::diagnostics::{
        AuditSkippedCode, AuditedSlice, TopoAuditSkipState, VepAuditSkipState,
        emit_slice_diagnostics,
    };
    use crate::fasta_input::RawToExpressedCoordMap;
    use crate::tests::fixtures::derive_test_biology_class;
    use pvault_3d::ExposedFreeCysDto;
    use pvault_core::biophysics::ConstructCompartmentIntent;

    let seq = parse_res(&format!("M{}C{}", "A".repeat(40), "V".repeat(40)));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![ExposedFreeCysDto {
            residue_1based: cpos(42),
            hse_up: 4,
            coord_8a: 5,
        }],
        exposed_free_cysteines_total_count: 1,
        folded_surface_residues_count: 82,
        ..default_surface_audit()
    });

    // Wave 15A (`INV-W15A-REDUCED-TIER1-PHYSICS-1`): `EXPOSED_FREE_CYSTEINE_3D` is retired;
    // factual exposed Cys geometry stays on `surface_audit` without emitting warning observations.
    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
    ] {
        let diags = build_test_chain_diagnostics(&chain, intent);
        assert!(
            !diags
                .iter()
                .any(|d| d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D"),
            "EXPOSED_FREE_CYSTEINE_3D must never emit ({intent:?})"
        );
    }

    // Verify Mpnn3dAuditSkipState::ExceedsResidueLimit emits MPNN_3D_LENGTH_LIMIT_SKIPPED.
    let coord_map = RawToExpressedCoordMap::identity(chain.seq_len);
    let surface_cys = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let emissions = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_depth: VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        mature_charge_input: None,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
        suite: AuditSuiteRequest::default(),
        biology: derive_test_biology_class(&chain),
        one_d_ctx: OneDDiagnosticsContext::default(),
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        surface_cys_eval: &surface_cys,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        severed_pfam_domain_label: None,
        membrane_zero_tm_policy: crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        vep_skip: VepAuditSkipState::ExceedsResidueLimit,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        has_resolved_3d_template: true,
        effective_vep_len: 2527,
        vep_model_label: None,
        nmr_afdb_idp_summary: None,
        c_term_kdel_motif: None,
        excised_active_sites: &[],
    })
    .into_emissions();
    let flat = flatten_check_emissions(&emissions, std::slice::from_ref(&chain));
    let skip = flat
        .iter()
        .find(|d| d.code == TestDiagCode::Skipped(AuditSkippedCode::VepLengthLimitSkipped))
        .expect("VEP_LENGTH_LIMIT_SKIPPED must be emitted");
    assert!(
        skip.message.contains("2527") && skip.message.contains("2048"),
        "MPNN length skip reason should cite actual template length and 2048 cap: {}",
        skip.message
    );
}

#[test]
fn wave5a_req7a_excised_disulfide_partner_warning_and_rebase() {
    use crate::chain_eval::{AuditSuiteRequest, OneDDiagnosticsContext};
    use crate::diagnostics::{
        AuditedSlice, TopoAuditSkipState, VepAuditSkipState, emit_slice_diagnostics,
    };
    use crate::fasta_input::RawToExpressedCoordMap;
    use crate::structural_model::{ChainStructuralModel, ExcisedDisulfidePartnerEntry};
    use crate::tests::fixtures::derive_test_biology_class;

    let mut model = ChainStructuralModel {
        excised_disulfide_partners: vec![ExcisedDisulfidePartnerEntry {
            construct_cys_1based: cpos(24),
            construct_partner_pos1: None,
            template_partner_atom_1based: 127,
            template_accession: "2VB1_A".to_owned(),
            cause: pvault_3d::BrokenDisulfideCause::ExcisedByTruncation,
            mutant_residue: None,
        }],
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(20, 200);
    assert_eq!(
        model.excised_disulfide_partners[0].construct_cys_1based,
        cpos(44),
        "rebase_construct_positions must shift construct_cys_1based by +offset0"
    );
    assert_eq!(
        model.excised_disulfide_partners[0].template_partner_atom_1based,
        127
    );

    let seq = parse_res(&format!("M{}C{}", "A".repeat(40), "V".repeat(40)));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        folded_surface_residues_count: 82,
        ..default_surface_audit()
    });
    let coord_map = RawToExpressedCoordMap::identity(chain.seq_len);
    let emit_with_excised = |excised: &[ExcisedDisulfidePartnerEntry]| {
        let mut surface_cys =
            SurfaceCysEval::from_surface_audit(chain.surface_audit.as_ref(), Intent::Secreted, &[]);
        if let SurfaceCysEval::Audited {
            excised_disulfide_partners,
            ..
        } = &mut surface_cys
        {
            *excised_disulfide_partners = excised.to_vec();
        }
        let emissions = emit_slice_diagnostics(&AuditedSlice {
            chain: &chain,
            vault_depth: VaultDepthClass::CuratedReference,
            chain_kind: EvaluatedChainKind::FullProtein,
            policy: AuditPolicyContext::for_intent(Intent::Secreted),
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
            mature_charge_input: None,
            disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
            suite: AuditSuiteRequest::default(),
            biology: derive_test_biology_class(&chain),
            one_d_ctx: OneDDiagnosticsContext::default(),
            tm_spans: &[],
            liability_motifs: &[],
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            coord_map: &coord_map,
            parent_domain_slice_span: None,
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            clade_outcome: &CladeEvalOutcome::NoCluster,
            fitness_outcome: &FitnessEvalOutcome::NotApplicable,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            severed_pfam_domain_label: None,
            membrane_zero_tm_policy:
                crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
            vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
            topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
            pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
            has_resolved_3d_template: true,
            effective_vep_len: 82,
            vep_model_label: None,
            nmr_afdb_idp_summary: None,
            c_term_kdel_motif: None,
            excised_active_sites: &[],
        })
        .into_emissions();
        flatten_check_emissions(&emissions, std::slice::from_ref(&chain))
    };

    let with_excised = emit_with_excised(&model.excised_disulfide_partners);
    assert_has_code(
        &with_excised,
        AuditConflictCode::ExcisedDisulfidePartner,
        "excised_ss",
    );

    let without_excised = emit_with_excised(&[]);
    assert_no_code(
        &without_excised,
        AuditConflictCode::ExcisedDisulfidePartner,
        "intact_ctrl",
    );
}

#[test]
fn wave5a_req7b_non_sec_spi_bacterial_leader_skipped_and_controls() {
    use crate::diagnostics::AuditSkippedCode;

    let lpp_seq = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let tora_seq = concat!(
        "MNNNDLFQASRRRFLAQLGGLTVAGMLGPSLLTPRRATAAQAATDAVISKEGILTGSGAAKLSKAVDQLNA",
        "KVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK"
    );
    let ompa_cargo =
        "MKKTAIAIAVALAGFATVAQACSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let cyto_seq = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LPP_FAM\n#=GS P69776 DE Lpp TaxID=562 [SUBCELL=cell_outer_membrane]\nP69776 {lpp_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID TORA_FAM\n#=GS P33225 DE TorA TaxID=562 [SUBCELL=periplasm]\nP33225 {tora_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID OMPA_FAM\n#=GS OMPA01 DE OmpA TaxID=562 [SUBCELL=periplasm]\nOMPA01 {ompa_cargo}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID CYTO_FAM\n#=GS CYTO01 DE Cyto TaxID=562 [SUBCELL=cytoplasm]\nCYTO01 {cyto_seq}\n//\n"
    );
    let mut b = super::fixtures::TestVaultBuilder::new()
        .stockholm(sto)
        .with_minimal_tax()
        .p3d_chains(vec![
            TestP3dChainSpec::new("1EQ7_A", &lpp_seq[20..])
                .secondary("P69776")
                .resolution(1.90)
                .build(),
            TestP3dChainSpec::new("1TMO_A", &tora_seq[48..])
                .secondary("P33225")
                .resolution(1.90)
                .build(),
            TestP3dChainSpec::new("1QJP_A", &ompa_cargo[21..])
                .secondary("OMPA01")
                .resolution(1.90)
                .build(),
            TestP3dChainSpec::new("1CYT_A", &cyto_seq[20..])
                .secondary("CYTO01")
                .resolution(1.90)
                .build(),
        ]);
    b.prewarm_p3d_join = false;
    let svc = b.build();

    for (label, seq_str, cid) in [("lpp", lpp_seq, 0u32), ("tora", tora_seq, 1u32)] {
        let mut q = ConstructAuditQuery::new(seq_str);
        q.intent = Intent::Secreted;
        q.host = Some(ExpressionHost::EColi);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(cid).expect("cid")));
        let rep = svc.audit_construct(&q).expect(label);
        assert_has_code(
            &rep.all_diagnostics(),
            AuditSkippedCode::NonSecSpiLeaderSkipped,
            label,
        );
    }

    // Negative controls: (1) cytosolic-only hint with unmodeled N-term, (2) mature Lpp with no
    // unmodeled N-term, and (3) canonical Sec/SPI OmpA.
    let mut q_cyto = ConstructAuditQuery::new(cyto_seq);
    q_cyto.intent = Intent::Secreted;
    q_cyto.host = Some(ExpressionHost::EColi);
    q_cyto.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(3).expect("c3")));
    assert_no_code(
        &svc.audit_construct(&q_cyto)
            .expect("cyto_hint")
            .all_diagnostics(),
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "cyto_hint",
    );

    let mut q_mature = ConstructAuditQuery::new(&lpp_seq[20..]);
    q_mature.intent = Intent::Secreted;
    q_mature.host = Some(ExpressionHost::EColi);
    q_mature.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    assert_no_code(
        &svc.audit_construct(&q_mature)
            .expect("lpp_mature")
            .all_diagnostics(),
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "lpp_mature",
    );

    let mut q_ompa = ConstructAuditQuery::new(ompa_cargo);
    q_ompa.intent = Intent::Secreted;
    q_ompa.host = Some(ExpressionHost::EColi);
    q_ompa.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(2).expect("c2")));
    let rep_ompa = svc.audit_construct(&q_ompa).expect("ompa");
    assert!(rep_ompa.chains[0].signal_peptide_cleavage_pos.is_some());
    assert_no_code(
        &rep_ompa.all_diagnostics(),
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "ompa_sec_spi",
    );
}

#[test]
fn rca7_project_surface_audit_preserves_chdeym_metal_donors_and_counts_only_cys() {
    use pvault_core::types::{ConstructPos0, ConstructPos1, ModelAtom, ModelAtomPos1, Pos0};

    // Mn-SOD2-like H/H/D/H quartet plus E, Y, M, C donors and a non-donor A mutation at pos 9.
    let construct = parse_res("HHDEYMCCAAAAAAAAAAAA");
    let raw_positions = [1u16, 2, 3, 4, 5, 6, 7, 8, 9, 3]
        .into_iter()
        .map(|p| ModelAtomPos1::new(p).expect("atom pos"))
        .collect::<Vec<_>>();
    let raw_summary = pvault_3d::SpatialConservationSummaryDto {
        metal_coordinated_residues: raw_positions,
        ..pvault_3d::SpatialConservationSummaryDto::empty()
    };

    // 1. Identity projection
    let id_proj =
        crate::projection::AtomConstructProjection::<pvault_core::types::Construct>::identity(
            construct.len(),
        );
    let surf_id = id_proj.project_surface_summary(raw_summary.clone(), &construct);
    let expected: Vec<ConstructPos1> = [1u16, 2, 3, 4, 5, 6, 7, 8].into_iter().map(cpos).collect();
    assert_eq!(
        surf_id.metal_coordinated_residues, expected,
        "identity projection must preserve all C/H/D/E/Y/M metal donors and drop non-donor A"
    );
    assert_eq!(
        surf_id.metal_coordinated_cysteines_count, 2,
        "metal_coordinated_cysteines_count must strictly count Residue::C only"
    );

    // 2. Non-identity projection (shifted by +2 in construct coordinates)
    let shifted_construct = parse_res("GGHHDEYMCCAAAAAAAAAA");
    let mut atom_to_construct: Vec<Option<ConstructPos0>> = vec![None; construct.len()];
    let mut construct_to_atom: Vec<Option<Pos0<ModelAtom>>> = vec![None; shifted_construct.len()];
    for i in 0..(construct.len() - 2) {
        atom_to_construct[i] = ConstructPos0::try_from_usize(i + 2);
        construct_to_atom[i + 2] = Pos0::<ModelAtom>::try_from_usize(i);
    }
    let shifted_proj = crate::projection::AtomConstructProjection {
        construct_to_atom,
        atom_to_construct,
        is_identity: false,
        template_gap_runs: Vec::new(),
    };
    let surf_shifted = shifted_proj.project_surface_summary(raw_summary, &shifted_construct);
    let expected_shifted: Vec<ConstructPos1> =
        [3u16, 4, 5, 6, 7, 8, 9, 10].into_iter().map(cpos).collect();
    assert_eq!(
        surf_shifted.metal_coordinated_residues, expected_shifted,
        "mapped projection must preserve shifted C/H/D/E/Y/M metal donors and drop non-donor A"
    );
    assert_eq!(
        surf_shifted.metal_coordinated_cysteines_count, 2,
        "mapped projection must strictly count Residue::C only"
    );
}

#[test]
fn rca3_cofactor_audit_state_variants_and_niche_sizes() {
    use crate::diagnostics::multimer::{
        ChainCofactorAuditState, ChainCofactorEvidenceInput, CofactorTemplateAuthority,
        ObservedCofactorSurfaceState, emit_complex_cofactor_diagnostics,
    };
    use crate::structural_model::{
        ExpPdbCoverageAuthority, PocketOccupancyAuthority, TemplateHoloOverlapOutcome,
    };

    assert_eq!(core::mem::size_of::<CofactorTemplateAuthority>(), 1);
    assert_eq!(core::mem::size_of::<Option<CofactorTemplateAuthority>>(), 1);
    assert_eq!(core::mem::size_of::<ChainCofactorAuditState>(), 1);
    assert_eq!(core::mem::size_of::<Option<ChainCofactorAuditState>>(), 1);

    let partial_exp_auth =
        CofactorTemplateAuthority::from_authority_and_template(ExpPdbCoverageAuthority::None, true);
    assert_eq!(
        partial_exp_auth,
        CofactorTemplateAuthority::ExperimentalNonApoOrLowRes
    );
    let partial_state = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: ObservedCofactorSurfaceState::None,
        has_excised_active_sites: false,
        has_ligand_contact_disruptions: false,
        holo_overlap: TemplateHoloOverlapOutcome::None,
        template_authority: partial_exp_auth,
        pocket_occupancy: PocketOccupancyAuthority::ApoUnoccupied,
    });
    assert_eq!(
        partial_state,
        ChainCofactorAuditState::ExperimentalNonApoOrLowRes
    );
    assert!(!partial_state.has_experimental_apo_authority());
    let partial_reason = partial_state.skipped_reason().expect("skipped reason");
    assert!(
        partial_reason.contains("Experimental PDB template")
            && !partial_reason.contains("AFDB/predicted"),
        "experimental non-apo/low-res PDB must never claim AFDB/predicted: {partial_reason}"
    );

    let pred_auth = CofactorTemplateAuthority::from_authority_and_template(
        ExpPdbCoverageAuthority::None,
        false,
    );
    assert_eq!(pred_auth, CofactorTemplateAuthority::PredictedOrNo3d);
    let pred_state = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: ObservedCofactorSurfaceState::None,
        has_excised_active_sites: false,
        has_ligand_contact_disruptions: false,
        holo_overlap: TemplateHoloOverlapOutcome::None,
        template_authority: pred_auth,
        pocket_occupancy: PocketOccupancyAuthority::ApoUnoccupied,
    });
    assert_eq!(pred_state, ChainCofactorAuditState::PredictedOrNo3d);
    assert!(
        pred_state
            .skipped_reason()
            .expect("predicted reason")
            .contains("AFDB/predicted or no 3D structure")
    );

    // B1 negative control (INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1): experimental crystal with
    // surfaced `pdb_holo` small-molecule inhibitor (e.g., B22/CAP) or unvetted metal (CU/MG)
    // alongside high-res apo sibling authority MUST classify as
    // `ExperimentalHoloUnvettedOrInhibitorOnly` (never `"apo crystal template"`), with
    // `has_experimental_apo_authority() == true` so ledger maps `cofactors_and_metals` to `Partial`.
    let holo_unvetted = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: ObservedCofactorSurfaceState::UnvettedOrInhibitorPdbHoloOnly,
        has_excised_active_sites: false,
        has_ligand_contact_disruptions: false,
        holo_overlap: TemplateHoloOverlapOutcome::None,
        template_authority: CofactorTemplateAuthority::ExperimentalHighResApo,
        pocket_occupancy: PocketOccupancyAuthority::InhibitorOccupied,
    });
    assert_eq!(
        holo_unvetted,
        ChainCofactorAuditState::ExperimentalHoloUnvettedOrInhibitorOnly
    );
    assert!(holo_unvetted.has_experimental_apo_authority());
    let holo_reason = holo_unvetted.skipped_reason().expect("holo skipped reason");
    assert!(
        !holo_reason.to_ascii_lowercase().contains("apo"),
        "ExperimentalHoloUnvettedOrInhibitorOnly must never claim 'apo': {holo_reason}"
    );
    assert!(
        holo_reason.contains("Experimental holo crystal template"),
        "expected factual holo skip message, got: {holo_reason}"
    );

    let mut sink = crate::diagnostics::DiagnosticSink::new();
    emit_complex_cofactor_diagnostics(&[], &[], &mut sink);
    let emits = sink.into_emissions();
    assert_eq!(emits.len(), 1);
    assert!(
        emits[0]
            .as_skipped()
            .expect("skipped")
            .reason
            .contains("AFDB/predicted or no 3D structure")
    );
}

#[test]
fn rca3_cofactor_skipped_wording_experimental_pdb_vs_predicted_end_to_end() {
    use super::fixtures::{CANONICAL_EGFP, TestVaultBuilder};
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, TaxId};

    let seq = CANONICAL_EGFP;
    let residues = parse_res(seq);
    let mk_chain = |acc: &str, src: StructureSource, res_a: f32, frag_len: usize| {
        let sub_res = residues[..frag_len].to_vec();
        let atoms = compact_bundle_atoms(&sub_res);
        let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&sub_res, &atoms, None)
            .expect("frame");
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        pvault_storage::p3d::P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some("P42212".to_owned()),
            description: acc.to_owned(),
            tax_id: TaxId::new(9606),
            residues: sub_res,
            span: CanonicalSpan0::from_raw(0, u16::try_from(frag_len).expect("len")).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(res_a),
            source: src,
            col0_quality_q: 15,
            col1_worst_quality_q: 15,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    };

    for (label, p3d_opt, expect_exp_non_apo) in [
        (
            "nmr_pdb",
            Some(mk_chain("2KQP_A", StructureSource::WwPdb, 0.0, seq.len())),
            true,
        ),
        (
            "low_res_pdb",
            Some(mk_chain("7LOW_A", StructureSource::WwPdb, 3.80, seq.len())),
            true,
        ),
        (
            "partial_cov_exp_pdb",
            Some(mk_chain("7PRT_A", StructureSource::WwPdb, 1.80, 100)),
            true,
        ),
        (
            "afdb_predicted",
            Some(mk_chain(
                "AF-P42212-F1",
                StructureSource::AfdbSwissProt,
                0.0,
                seq.len(),
            )),
            false,
        ),
        ("no_3d", None, false),
    ] {
        let mut builder = TestVaultBuilder::new().deep_cluster("GFP_FAM", "P42212", seq, &[]);
        if let Some(ch) = p3d_opt {
            builder = builder.p3d_chains([ch]);
        }
        let svc = builder.build();
        let rep = audit_fasta(&svc, &format!(">{label}\n{seq}\n"));
        assert_coherent(&rep, label);
        let skip = rep
            .skipped
            .iter()
            .find(|s| s.code == AuditSkippedCode::CofactorCheckSkipped)
            .unwrap_or_else(|| panic!("{label}: expected COFACTOR_CHECK_SKIPPED"));
        if expect_exp_non_apo {
            assert!(
                skip.reason.contains("Experimental PDB template")
                    && !skip.reason.contains("AFDB/predicted"),
                "{label}: experimental PDB must not falsely claim AFDB/predicted: {}",
                skip.reason
            );
        } else {
            assert!(
                skip.reason.contains("AFDB/predicted or no 3D structure"),
                "{label}: predicted/no-3D must retain AFDB/no-3D wording: {}",
                skip.reason
            );
        }
    }
}
