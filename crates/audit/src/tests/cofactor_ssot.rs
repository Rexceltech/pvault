//! End-to-end regression suite for Seam 2: Cofactor SSOT & Locked-Site Enforcement
//! (`RW-1`, `RW-2`, `RW-5`, `RW-17`, `COH-COF-REDOX-3`, `COH-DMS-LOCK-4`, `COH-COF-CONTACT-5`).

use super::super::coherence::check_report_coherence;
use super::super::*;
use super::fixtures::{build_wave6_p3d_vault_chain, synthesize_compact_core_with_extended_tails};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, ConstructPos1, Residue, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn build_service(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("seam2.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("seam2.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

fn build_clustered_holo_p3d_chain(
    accession: &str,
    seq_str: &str,
    cofactors: Vec<CofactorCode>,
    contact_positions: Vec<u16>,
    clustered_sites: &[(usize, [f32; 3])],
) -> P3dChainInput {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_3d::state3di::extract_3di_sequence;

    let res: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let mut atoms0 = synthesize_compact_core_with_extended_tails(&res, 0, res.len());
    for &(idx, [x, y, z]) in clustered_sites {
        let b = &mut atoms0[idx];
        b.n = [x - 1.4, y, z];
        b.ca = [x, y, z];
        b.c = [x + 1.4, y, z];
        b.o = [x + 1.4, y + 1.2, z];
    }
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&res, &atoms0, None).expect("frame0");
    frame0.quality_q = vec![88u8; res.len()];
    let states_3di = extract_3di_sequence(&atoms0);
    let len_u16 = u16::try_from(res.len()).expect("len u16");
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(9606),
        residues: res,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: None,
        source: StructureSource::WwPdb,
        col0_quality_q: 88,
        col1_worst_quality_q: 88,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: contact_positions,
    }
}

#[test]
fn rw5_unvetted_raw_p3d_contacts_never_leak_and_remote_unanchored_caps_at_info() {
    // 60-aa synthetic family with 6 sequences (Neff < 10) + template carrying crystallization
    // artifact EDO with raw `cofactor_contact_positions` rejected by `holo_propagate`.
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID RemoteFam\n#=GF AC PF99201.1\n");
    for idx in 0..6usize {
        let _ = writeln!(sto, "REM_{idx:02}/1-60 {base}");
    }
    sto.push_str("//\n");

    let (_, mut chain) = build_wave6_p3d_vault_chain("REM_00", base, 1..=60, (0, 60));
    chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"EDO")];
    chain.cofactor_contact_positions = vec![10, 11, 12, 13, 14, 15];

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), &sto, vec![chain]);

    let mut q_bytes = base.as_bytes().to_vec();
    q_bytes[10] = b'W';
    q_bytes[11] = b'W';
    q_bytes[12] = b'W';
    q_bytes.drain(25..28);
    let query_seq = String::from_utf8(q_bytes).expect("utf8");
    let fasta = format!(">DENOVO_3HB\n{query_seq}");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit rw5");

    assert!(rep.chains[0].cofactors.is_empty());
    assert!(
        rep.chains[0]
            .violations
            .iter()
            .all(|v| !v.in_cofactor_contact),
        "INV-COF-SSOT-1: unvetted EDO raw contacts must never mark in_cofactor_contact=true: {:?}",
        rep.chains[0].violations
    );
    assert!(
        !rep.issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::UltraconservedViolation),
        "INV-COF-SSOT-UNANCHORED-2: remote unanchored query must never emit ULTRACONSERVED_VIOLATION Error: {:?}",
        rep.issues
    );
    assert!(
        !rep.issues.iter().any(|d| {
            d.code == AuditDiagnosticCode::ConservedColumnViolation
                && d.severity == AuditIssueSeverity::Warning
        }),
        "Shallow Neff<10 remote unanchored clade must cap at Info, not Warning: {:?}",
        rep.issues
    );
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn rw2_pocket_deletion_preserves_in_cofactor_contact_via_vetted_primary_atom_contacts() {
    use pvault_core::types::CentroidCol0;
    use pvault_query::reader::ViolationSeverityTier;

    // 60-aa domain with a 4-ligand tetrahedral ZN coordination sphere (His at 10, 14, 26, 30) on
    // primary_3d so deleting H14 leaves 3 intact query donors (`>= 3`), keeping ZN vetted under
    // apo donor-shell geometry while proving `VettedPrimaryAtomContacts` preserves `in_cofactor_contact=true`
    // for the deleted direct-primary pocket residue!
    let mut base_bytes = *b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    base_bytes[10] = b'H';
    base_bytes[14] = b'H';
    base_bytes[26] = b'H';
    base_bytes[30] = b'H';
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
        // Keep ZND_00 (row 0, centroid & 3D template) identical to `base` with H14, while
        // introducing 6/40 D14 variants on rows 34..40 so col 14 has moderate entropy
        // (`0.58 < H_smooth <= 1.20`, `occ = 1.00`): only `in_cofactor_contact == true` can
        // escalate a single-col deletion of col 14 to `UltraconservedError`!
        if (34..40).contains(&row) {
            s[14] = b'D';
        }
        let seq_str = std::str::from_utf8(&s).expect("ascii");
        let _ = writeln!(sto, "ZND_{row:02}/1-60 {seq_str}");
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

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), &sto, vec![chain]);

    let del_seq = format!("{}{}", &base[..14], &base[15..]);
    let fasta = format!(">DEL_H15\n{del_seq}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("audit pocket del");

    assert!(
        !rep.chains[0].cofactors.is_empty(),
        "4-His ZN pocket with 1 deleted His retains 3 query donors and must remain vetted"
    );
    let col14_1b = CentroidCol0::new(14).expect("c14").to_1based();
    let v = rep.chains[0]
        .violations
        .iter()
        .find(|v| v.centroid_col_1based == col14_1b)
        .expect("deleted conserved pocket residue col 14 must be emitted in violations[]");
    assert!(
        v.in_cofactor_contact,
        "Deleted direct-primary pocket residue must retain in_cofactor_contact=true via VettedPrimaryAtomContacts: {v:?}"
    );
    assert_eq!(v.severity_tier, ViolationSeverityTier::UltraconservedError);
    assert!(check_report_coherence(&rep).is_empty());
}

fn make_redox_motif_ctx<'a>(
    poly: pvault_core::types::PolypeptideSlice<'a>,
    occ: &'a [ConstructPos1],
) -> super::super::chain_eval::ContextualMotifContext<'a> {
    use pvault_core::biophysics::MembraneNTermTopology;
    super::super::chain_eval::ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: occ,
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    }
}

#[test]
fn rw17_post_3d_redox_reconciliation_disulfide_over_16_metal_bifurcated_and_secondary_free() {
    use super::super::chain_eval::{PrecomputedChainSpine, partition_chain_motifs};
    use pvault_core::types::{ConstructSpan1, PolypeptideSlice};

    // Separate two CxxC motifs by > 45 aa (1-based 11..=14 and 61..=64) so they are NOT matched
    // as a 1D 4-Cys zinc knuckle by `extract_curated_structural_metal_clusters`.
    let mut seq = vec![Residue::A; 80];
    seq[10] = Residue::C;
    seq[13] = Residue::C;
    seq[60] = Residue::C;
    seq[63] = Residue::C;
    let poly = PolypeptideSlice::full_length(&seq);

    let occupied_first = [
        ConstructPos1::new(11).expect("11"),
        ConstructPos1::new(14).expect("14"),
    ];
    let catalog_hits = pvault_query::prosite::scan_sequence_motifs(poly, None, false);

    // 1. First CxxC [11..=14] 3D-occupied -> free secondary CxxC [61..=64] surfaces cleanly!
    let out_first =
        partition_chain_motifs(&catalog_hits, &make_redox_motif_ctx(poly, &occupied_first));
    let dithiol_hits: Vec<_> = out_first
        .liability_motifs
        .iter()
        .filter(|m| m.is_free_dithiol_cx2c())
        .collect();
    assert_eq!(dithiol_hits.len(), 1);
    assert_eq!(
        dithiol_hits[0].span,
        ConstructSpan1::from_raw_1based(61, 64),
        "When first CxxC [11..=14] is 3D-occupied, free secondary CxxC [61..=64] must surface"
    );

    // 2. Both CxxC motifs 3D-occupied -> zero `@free_dithiol_cx2c` emitted!
    let occupied_both = [
        ConstructPos1::new(11).expect("11"),
        ConstructPos1::new(14).expect("14"),
        ConstructPos1::new(61).expect("61"),
        ConstructPos1::new(64).expect("64"),
    ];
    let out_both =
        partition_chain_motifs(&catalog_hits, &make_redox_motif_ctx(poly, &occupied_both));
    assert!(
        !out_both
            .liability_motifs
            .iter()
            .any(super::super::chain_eval::StructuredLiabilityMotif::is_free_dithiol_cx2c),
        "All 3D redox-occupied CxxC motifs must be suppressed: {:?}",
        out_both.liability_motifs
    );

    // 3. Single endpoint occupied -> CxxC [11..=14] still surfaces!
    let occupied_half = [ConstructPos1::new(11).expect("11")];
    let out_half =
        partition_chain_motifs(&catalog_hits, &make_redox_motif_ctx(poly, &occupied_half));
    assert!(
        out_half
            .liability_motifs
            .iter()
            .any(|m| m.is_free_dithiol_cx2c() && m.span == ConstructSpan1::from_raw_1based(11, 14)),
        "Single-Cys-occupied CxxC must remain surfaced"
    );

    // 4. Spine propagated metal Cys flows into `collect_spine_disulfide_and_redox_cys`.
    let mut spine = PrecomputedChainSpine::empty_short_circuit(80);
    spine.propagated_metal_cys_construct_indices = vec![10, 13];
    let mut ss = Vec::new();
    let mut collected = Vec::new();
    super::super::surface_and_rescue::collect_spine_disulfide_and_redox_cys(
        &spine,
        true,
        &mut ss,
        &mut collected,
    );
    collected.sort_unstable();
    collected.dedup();
    assert_eq!(collected, occupied_first);
}

#[test]
fn direct_primary_heme_and_mn_retain_metal_masking_and_inhibitor_stays_isolated() {
    use super::super::chain_eval::holo_propagate::validate_holo_chain_cofactors;
    use super::super::surface_and_rescue::{PrecomputedChainSpineCore, SpineCoreBuildSpec};
    use pvault_core::biophysics::SignalPeptideOverride;
    use pvault_core::types::PolypeptideSlice;

    let mut seq = vec![Residue::A; 45];
    seq[10] = Residue::C;
    seq[13] = Residue::C;
    seq[14] = Residue::H;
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

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto =
        format!("# STOCKHOLM 1.0\n#=GF ID HemFam\n#=GF AC PF99203.1\nHEM_01/1-45 {seq_str}\n//\n");
    let svc = build_service(tmp.path(), &sto, vec![hem_chain]);
    let mut p3d = svc
        .resolve_precomputed_cluster_3d(ClusterId::ZERO)
        .expect("resolved hem p3d");

    let holo = validate_holo_chain_cofactors(&p3d, &seq, false);
    assert!(
        holo.direct_primary_verified_cofactors
            .contains(&CofactorCode::from_ascii_const(b"HEM")),
        "Direct-primary HEM must populate direct_primary_verified_cofactors"
    );
    assert!(!holo.vetted_primary_atom_contacts.as_ref().is_empty());

    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: PolypeptideSlice::full_length(&seq),
        pre_resolved_3d: Some(&p3d),
        afdb_disorder_track: None,
        sp_override: SignalPeptideOverride::Predicted,
        curated_stored_tm_helices: None,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: holo.vetted_construct_contacts.as_ref(),
        vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
        direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
    });
    assert!(
        core.motif_metal_ligand_mask[10] || core.motif_metal_ligand_mask[13],
        "Direct-primary HEM must retain metal ligand masking on coordinating Cys under INV-COF-SSOT-1"
    );

    // Direct organic ATP ligand must never leak inhibitor contacts into metal-coordinated Cys mask.
    p3d.resolved_3d.bound_cofactors = vec![CofactorCode::from_ascii_const(b"ATP")];
    let holo_atp = validate_holo_chain_cofactors(&p3d, &seq, false);
    let core_atp = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: PolypeptideSlice::full_length(&seq),
        pre_resolved_3d: Some(&p3d),
        afdb_disorder_track: None,
        sp_override: SignalPeptideOverride::Predicted,
        curated_stored_tm_helices: None,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: holo_atp.vetted_construct_contacts.as_ref(),
        vetted_primary_atom_contacts: holo_atp.vetted_primary_atom_contacts.as_ref(),
        direct_primary_verified_cofactors: &holo_atp.direct_primary_verified_cofactors,
    });
    assert!(
        !core_atp.motif_metal_ligand_mask[10] && !core_atp.motif_metal_ligand_mask[13],
        "Organic ATP ligand must never leak inhibitor contacts into metal-coordinated Cys mask"
    );
}

#[test]
fn rw1_end_to_end_audit_dms_excludes_locked_columns_and_passes_coherence() {
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let base_bytes = base.as_bytes();
    let alt_aas = *b"VLISTNQKREDF";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DmsLockFam\n#=GF AC PF99204.1\n");
    for row in 0..32usize {
        let mut s = base_bytes.to_vec();
        for col in 10..20usize {
            s[col] = alt_aas[(row + col) % alt_aas.len()];
        }
        let seq_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "DMS_{row:02}/1-40 {seq_str}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), &sto, Vec::new());

    let fasta = format!(">WT_DMS\n{base}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(6, 15);
    let rep = svc.audit_construct(&q).expect("audit dms");
    let dms = rep.dms_window.as_ref().expect("dms_window");
    assert_eq!(dms.locked_columns_count, 5);
    assert_eq!(dms.mutable_columns_count, 5);
    assert!(!dms.top_single_mutants.is_empty());
    assert!(
        dms.top_single_mutants
            .iter()
            .all(|m| !m.ultraconserved && m.construct_pos.is_some_and(|p| p.get() >= 11)),
        "INV-DMS-MUTABLE-ONLY-5: locked columns 6..=10 must never appear in top_single_mutants: {:?}",
        dms.top_single_mutants
    );
    assert!(check_report_coherence(&rep).is_empty());

    let fasta_locked = format!(">WT_DMS_LOCKED\n{base}");
    let mut q_locked = ConstructAuditQuery::new(&fasta_locked);
    q_locked.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(1, 5);
    let rep_locked = svc.audit_construct(&q_locked).expect("audit dms locked");
    let dms_locked = rep_locked.dms_window.as_ref().expect("dms locked");
    assert_eq!(dms_locked.locked_columns_count, 5);
    assert_eq!(dms_locked.mutable_columns_count, 0);
    assert!(dms_locked.top_single_mutants.is_empty());
    assert!(dms_locked.top_double_mutants.is_empty());
    assert!(check_report_coherence(&rep_locked).is_empty());
}

fn build_service_with_pv3dcof2(
    dir: &std::path::Path,
    sto: &str,
    chains: Vec<(
        P3dChainInput,
        Vec<pvault_core::types::P3dLigandContactInput>,
    )>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("cof2.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    let p3d_path = dir.join("cof2.p3d");
    let mut pw = StructureVaultWriter::new();
    for (ch, ligs) in chains {
        if ligs.is_empty() {
            pw.add_chain(ch).expect("add chain");
        } else {
            pw.add_chain_with_ligand_contacts(ch, ligs)
                .expect("add pv3dcof2 chain");
        }
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn pv3dcof2_cah2_separates_zn_and_b22_binding_spans_and_rejects_abl1_crystal_salt_zn() {
    use pvault_core::types::{
        ConstructSpan1, LIGAND_FLAG_COORD_VALENCE_VERIFIED, P3dLigandContactInput,
        RawLigandChemistryDesc,
    };

    // 60-aa chain with 3 catalytic His at 20, 24, 30 and an adjacent inhibitor B22 at 4, 22, 32
    // placed within < 4 A of the ZN site so flat-contact spatial clustering would merge them.
    let mut base_bytes = *b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    base_bytes[20] = b'H';
    base_bytes[24] = b'H';
    base_bytes[30] = b'H';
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
        P3dLigandContactInput {
            code: CofactorCode::from_ascii_const(b"B22"),
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 4,
                cys_donors: 0,
                his_asp_glu_donors: 1,
                min_dist_tenth_a: 25,
                flags: 0,
                reserved: 0,
            },
            contact_positions: vec![4, 22, 32],
        },
        P3dLigandContactInput {
            code: CofactorCode::from_ascii_const(b"ZN"),
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 3,
                cys_donors: 0,
                his_asp_glu_donors: 3,
                min_dist_tenth_a: 20,
                flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
                reserved: 0,
            },
            contact_positions: vec![20, 24, 30],
        },
    ];
    let tmp = tempfile::tempdir().expect("tmp cah2");
    let svc = build_service_with_pv3dcof2(tmp.path(), &sto, vec![(chain.clone(), ligs)]);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">CAH2\n{seq}")))
        .expect("audit cah2");
    let zn = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "ZN")
        .expect("ZN present");
    let b22 = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "B22")
        .expect("B22 present");
    assert_eq!(zn.binding_span, ConstructSpan1::from_raw_1based(21, 31));
    assert_eq!(b22.binding_span, ConstructSpan1::from_raw_1based(5, 33));
    assert_ne!(zn.binding_span, b22.binding_span);

    // Same 3D backbone coordinates, but ABL1-like low-valence crystal-salt ZN (`don=2, hde=1`) ->
    // MUST be rejected by PV3DCOF2 heavy-atom metal valence gate (`INV-W2A-CRYSTAL-SALT-METAL-3`).
    let salt_ligs = vec![P3dLigandContactInput {
        code: CofactorCode::from_ascii_const(b"ZN"),
        chemistry: RawLigandChemistryDesc {
            donor_atom_count: 2,
            cys_donors: 0,
            his_asp_glu_donors: 1,
            min_dist_tenth_a: 24,
            flags: 0,
            reserved: 0,
        },
        contact_positions: vec![20, 24, 30],
    }];
    let tmp_salt = tempfile::tempdir().expect("tmp salt");
    let svc_salt = build_service_with_pv3dcof2(tmp_salt.path(), &sto, vec![(chain, salt_ligs)]);
    let rep_salt = svc_salt
        .audit_construct(&ConstructAuditQuery::new(&format!(">ABL1_SALT\n{seq}")))
        .expect("audit salt");
    assert!(
        !rep_salt.chains[0].cofactors.iter().any(|c| c.label == "ZN"),
        "Crystal-salt ZN (don=2, hde=1) must be rejected: {:?}",
        rep_salt.chains[0].cofactors
    );
}

#[test]
fn pv3dcof2_excised_domain_slice_rejects_out_of_slice_ligand_and_domain_map_no_underflow() {
    use crate::structural_model::DomainResidueMap;
    use pvault_core::types::{P3dLigandContactInput, RawLigandChemistryDesc};

    // 1. Regression for DomainResidueMap::construct0_to_local eager subtraction underflow when
    //    q0 < seg.construct_start0 (discovered on blind P25516 multi-domain uniref30 audit).
    let map = DomainResidueMap::contiguous(20, 60);
    assert_eq!(map.construct0_to_local(5), None);
    assert_eq!(map.construct0_to_local(19), None);
    assert_eq!(map.construct0_to_local(20), Some(0));
    assert_eq!(map.construct0_to_local(59), Some(39));
    assert_eq!(map.construct0_to_local(60), None);

    // 2. Excised C-terminal domain (aa 61..=120) must NOT inherit N-terminal ATP bound at [10,12,14]
    //    when PV3DCOF2 slice rebasing clips all non-empty contacts to empty.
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
    let ligs = vec![P3dLigandContactInput {
        code: CofactorCode::from_ascii_const(b"ATP"),
        chemistry: RawLigandChemistryDesc {
            donor_atom_count: 8,
            cys_donors: 0,
            his_asp_glu_donors: 2,
            min_dist_tenth_a: 26,
            flags: 0,
            reserved: 0,
        },
        contact_positions: vec![10, 12, 14],
    }];
    let tmp = tempfile::tempdir().expect("tmp excised");
    let svc = build_service_with_pv3dcof2(tmp.path(), &sto, vec![(chain, ligs)]);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">EXCISED_C\n{c_dom}")))
        .expect("audit excised C");
    assert!(
        !rep.cofactors.iter().any(|c| c.label == "ATP"),
        "Excised C-terminal domain must not leak N-terminal ATP contacts: {:?}",
        rep.cofactors
    );
}
