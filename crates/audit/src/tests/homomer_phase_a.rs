use super::super::*;
use super::fixtures::{build_wave6_p3d_vault_chain, synthesize_compact_globular_backbone};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus,
};
use pvault_core::types::{
    CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
};
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::sync::Arc;

fn tangent_surface_dock_shift(
    atoms: &[BackboneResidueAtoms],
    target_idx: usize,
    gap_a: f32,
) -> [f32; 3] {
    #[expect(clippy::cast_precision_loss, reason = "test chain len <= 100")]
    let inv_n = 1.0 / (atoms.len() as f32);
    let mut c = [0.0_f32; 3];
    for a in atoms {
        c[0] += a.ca[0] * inv_n;
        c[1] += a.ca[1] * inv_n;
        c[2] += a.ca[2] * inv_n;
    }
    let t = atoms[target_idx].ca;
    let d = [t[0] - c[0], t[1] - c[1], t[2] - c[2]];
    let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
    let out = [d[0] / norm, d[1] / norm, d[2] / norm];
    let mut min_proj = f32::INFINITY;
    let mut min_idx = 0usize;
    for (i, a) in atoms.iter().enumerate() {
        let proj = a.ca[0] * out[0] + a.ca[1] * out[1] + a.ca[2] * out[2];
        if proj < min_proj {
            min_proj = proj;
            min_idx = i;
        }
    }
    let b_ref = atoms[min_idx].ca;
    [
        t[0] + gap_a * out[0] - b_ref[0],
        t[1] + gap_a * out[1] - b_ref[1],
        t[2] + gap_a * out[2] - b_ref[2],
    ]
}

fn shift_atoms(atoms: &[BackboneResidueAtoms], delta: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let shift = |p: [f32; 3]| [p[0] + delta[0], p[1] + delta[1], p[2] + delta[2]];
    atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: shift(a.n),
            ca: shift(a.ca),
            c: shift(a.c),
            o: shift(a.o),
            cb: shift(a.cb),
        })
        .collect()
}

fn build_wwpdb_chain_with_offset(
    accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    span_start: u16,
    offset: [f32; 3],
) -> P3dChainInput {
    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let atoms0 = shift_atoms(&synthesize_compact_globular_backbone(&residues), offset);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None).expect("frame0");
    frame0.quality_q = vec![36u8; residues.len()];
    let states_3di = extract_3di_sequence(&atoms0);
    let span_len = u16::try_from(residues.len()).expect("span_len");
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary_accession.map(str::to_owned),
        description: accession.to_owned(),
        tax_id: TaxId::new(562),
        residues,
        span: CanonicalSpan0::from_raw(span_start, span_len).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.9),
        source: StructureSource::WwPdb,
        col0_quality_q: 36,
        col1_worst_quality_q: 36,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_vault_and_p3d_service(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("phase_a.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("structures.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

#[test]
fn phase_a_disordered_homodimer_sibling_expansion_and_interface_sap_masking() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Amphipathic hydrophobic surface patch (WFIVWF) — 0 TM helices (so not topology-excluded),
    // yet strong SAP-8Å >= 0.85 on the unmasked monomer and buried by the 1GZ5_A/B interface (offset 5.5 Å).
    // 1GZ5_A has 72 aa, 1GZ5_B has 71 aa (1-aa N-terminal crystallographic disorder trim -> different SeqHash64!).
    let seq_full = "MKTAYIAKQRQISFVKSHFSRQLEERLGLWFIVWFKLSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_trimmed = &seq_full[1..];
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomDimerFam\n#=GS P10001 DE TaxID=562\nP10001 {seq_full}\n//\n"
    );
    let svc = build_vault_and_p3d_service(
        tmp.path(),
        &sto,
        vec![
            build_wwpdb_chain_with_offset("1GZ5_A", None, seq_full, 0, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset("1GZ5_B", None, seq_trimmed, 1, [0.0, 5.5, 0.0]),
        ],
    );

    let mono_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">H1\n{seq_full}\n")))
        .expect("monomer audit");
    let mono_surf = mono_rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("monomer surface_audit");
    assert_eq!(mono_surf.protected_interface_residues_count, 0);
    assert!(
        mono_surf.max_sap_8a >= 0.85,
        "Unmasked monomer must expose hydrophobic SAP peak, got max_sap_8a={}",
        mono_surf.max_sap_8a
    );
    assert!(
        !mono_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "SURFACE_HYDROPHOBIC_PATCH_SAP")
    );

    let dimer_fasta = format!(">H1\n{seq_full}\n>H2\n{seq_full}\n");
    let dimer_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&dimer_fasta))
        .expect("homodimer audit");
    assert_eq!(
        dimer_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved,
        "Disordered 1-aa trimmed homodimer 1GZ5_A/B must resolve as AlreadySolved"
    );
    let asm = dimer_rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1GZ5")
        .expect("1GZ5 shared assembly");
    assert_eq!(asm.subunit_mappings.len(), 2);
    assert_ne!(
        asm.subunit_mappings[0].pdb_chain,
        asm.subunit_mappings[1].pdb_chain
    );
    let dimer_surf = dimer_rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("dimer surface_audit");
    assert!(
        dimer_surf.protected_interface_residues_count >= 10,
        "Solved homodimer must mask >= 10 interface residues, got {}",
        dimer_surf.protected_interface_residues_count
    );
    assert!(
        dimer_surf.max_sap_8a < mono_surf.max_sap_8a,
        "Buried homodimer hydrophobic interface must reduce max_sap_8a: dimer={} vs mono={}",
        dimer_surf.max_sap_8a,
        mono_surf.max_sap_8a
    );
    assert!(
        !dimer_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "SURFACE_HYDROPHOBIC_PATCH_SAP")
    );
}

#[test]
fn phase_a_crystal_packing_kiss_and_strict_monomer_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIIIIIVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID CryFam\nP20001 {seq}\n//\n");

    // 1. Crystal-packing kiss: chain B shifted far away (200 Å) except 2 residues touching? Even simpler:
    //    shift along the helix axis by 102 Å so only ~3 C_alpha pairs at the tips are <= 8.0 Å (< 10 pairs).
    let chain_a = build_wwpdb_chain_with_offset("1CRY_A", None, seq, 0, [0.0, 0.0, 0.0]);
    let chain_b = build_wwpdb_chain_with_offset("1CRY_B", None, seq, 0, [104.0, 0.0, 0.0]);
    let svc_cry = build_vault_and_p3d_service(tmp.path(), &sto, vec![chain_a, chain_b]);
    let fasta = format!(">H1\n{seq}\n>H2\n{seq}\n");
    let rep_cry = svc_cry
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("crystal kiss audit");
    assert_eq!(
        rep_cry.novelty_status,
        ConstructNoveltyStatus::NovelComplex,
        "Crystal-packing kiss (< 10 C_alpha pairs within 8.0 Å) must be rejected as NovelComplex"
    );
    assert!(rep_cry.shared_pdb_assemblies.is_empty());
    assert_eq!(
        rep_cry.chains[0]
            .surface_audit
            .as_ref()
            .map_or(0, |s| s.protected_interface_residues_count),
        0,
        "Rejected crystal-packing stem must produce 0 masked interface residues"
    );

    // 2. Strict monomer PDB (1MON_A only) on alpha_2 -> NovelComplex
    let tmp_mon = tempfile::tempdir().expect("tempdir");
    let svc_mon = build_vault_and_p3d_service(
        tmp_mon.path(),
        &sto,
        vec![build_wwpdb_chain_with_offset(
            "1MON_A",
            None,
            seq,
            0,
            [0.0, 0.0, 0.0],
        )],
    );
    let rep_mon = svc_mon
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("strict monomer audit");
    assert_eq!(rep_mon.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep_mon.shared_pdb_assemblies.is_empty());
}

#[test]
fn phase_a_alpha2_beta2_bridged_tetramer_pairing_and_cleaved_polyprotein_separation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let alpha = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let beta = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFM";
    // Single-copy bacterial species S1 (TaxID=562) has 1 alpha + 1 beta (NOT 2 of each!).
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID AlphaFam\n#=GS WP_000100001.1 DE TaxID=562\nWP_000100001.1 {alpha}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID BetaFam\n#=GS WP_000100002.1 DE TaxID=562\nWP_000100002.1 {beta}\n//\n"
    );
    // Bridged A-C-D-B topology: A at y=0, C at y=5.5, D at y=11.0, B at y=16.5 (A and B do NOT touch directly,
    // yet A-C, C-D, D-B all have >= 10 contacts <= 8.0 Å -> single connected tetramer!).
    let svc = build_vault_and_p3d_service(
        tmp.path(),
        &sto,
        vec![
            build_wwpdb_chain_with_offset("1TET_A", Some("P00001"), alpha, 0, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset(
                "1TET_B",
                Some("P00001"),
                &alpha[1..],
                1,
                [0.0, 16.5, 0.0],
            ),
            build_wwpdb_chain_with_offset("1TET_C", Some("P00002"), beta, 0, [0.0, 5.5, 0.0]),
            build_wwpdb_chain_with_offset(
                "1TET_D",
                Some("P00002"),
                &beta[..beta.len() - 1],
                0,
                [0.0, 11.0, 0.0],
            ),
            // Cleaved polyprotein negative control: two completely unrelated chains sharing UniProt P0DTD1!
            build_wwpdb_chain_with_offset("1COV_A", Some("P0DTD1"), alpha, 10, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset("1COV_B", Some("P0DTD1"), beta, 500, [0.0, 5.5, 0.0]),
        ],
    );

    let fasta = format!(">A1\n{alpha}\n>A2\n{alpha}\n>B1\n{beta}\n>B2\n{beta}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("alpha_2 beta_2 audit");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let tet = rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1TET")
        .expect("1TET assembly");
    assert_eq!(tet.subunit_mappings.len(), 4);
    let mapped_chains: std::collections::BTreeSet<&str> = tet
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped_chains.len(), 4);

    // Cleaved polyprotein 1COV_A/B must map at most 1 alpha + 1 beta (2 chains), never false-merging into 1 entity!
    if let Some(cov) = rep
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1COV")
    {
        assert_eq!(cov.subunit_mappings.len(), 2);
    }

    // Requirement 2: single-copy species S1 (1 alpha + 1 beta) MUST be counted!
    assert_eq!(rep.paired_species_count, 1);
    assert_eq!(rep.operon_pair_count, 1);
    let pair_diag = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "MULTIMER_SPECIES_PAIRING")
        .expect("MULTIMER_SPECIES_PAIRING");
    assert!(
        pair_diag
            .message
            .contains("2 unique subunit families (4 total chains"),
        "Expected mixed-stoichiometry family/chain counts in prose, got: {}",
        pair_diag.message
    );

    // Producer parity across UnpairedAndPaired AND PairedOnly modes (INV-4)
    for mode in [
        ColabFoldSearchMode::UnpairedAndPaired,
        ColabFoldSearchMode::PairedOnly,
    ] {
        let cf = svc
            .synthesize_colabfold_with_viability(
                &fasta,
                mode,
                NonZeroU32::new(64).expect("64"),
                ParalogPairingStrategy::BestIdentity,
            )
            .expect("colabfold alpha_2 beta_2");
        assert_eq!(
            cf.viability.paired_species_count, 1,
            "mode {mode:?} must report deduplicated paired_species_count == 1"
        );
        assert_eq!(
            cf.viability.operon_pair_count, 1,
            "mode {mode:?} must report deduplicated operon_pair_count == 1"
        );
    }

    // Requirement 3: identical_to_chain_id pointers on alpha_2 beta_2 (#1: None, #2: Some(1), #3: None, #4: Some(3))
    assert_eq!(rep.chains[0].identical_to_chain_id, None);
    assert_eq!(rep.chains[1].identical_to_chain_id, Some(1));
    assert_eq!(rep.chains[2].identical_to_chain_id, None);
    assert_eq!(rep.chains[3].identical_to_chain_id, Some(3));
}

#[test]
fn phase_a_alpha6_homomer_partial_template_mask_propagation_coevolution_skip_and_status_rollup() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Acidic/basic pI ~7.4-ish or Cys-containing sequence under Secreted intent -> Warning on Chain #1
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIIIIIVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    // Include 2 paralogs in the same species TaxID=562 to verify pure homomer NEVER pairs paralogs!
    let paralog = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIIIIIIAAAAVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Hom6Fam\n\
         #=GS WP_000200001.1 DE TaxID=562\nWP_000200001.1 {seq}\n\
         #=GS WP_000200002.1 DE TaxID=562\nWP_000200002.1 {paralog}\n//\n"
    );
    let svc = build_vault_and_p3d_service(
        tmp.path(),
        &sto,
        vec![
            build_wwpdb_chain_with_offset("1DIM_A", None, seq, 0, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset("1DIM_B", None, &seq[1..], 1, [0.0, 5.5, 0.0]),
        ],
    );

    let mut fasta_6 = String::new();
    for k in 1..=6 {
        use std::fmt::Write as _;
        let _ = writeln!(fasta_6, ">H{k}\n{seq}");
    }
    let mut q = ConstructAuditQuery::new(&fasta_6);
    q.intent = ConstructCompartmentIntent::Secreted; // triggers Warning (no signal peptide under Secreted intent)
    let rep = svc.audit_construct(&q).expect("alpha_6 audit");

    // 1A: 2-chain dimer template on alpha_6 -> HomologComplexKnown (2/6 mapped) + mask propagated to #3..#6
    assert_eq!(
        rep.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(rep.shared_pdb_assemblies[0].subunit_mappings.len(), 2);
    for (idx, ch) in rep.chains.iter().enumerate() {
        let surf = ch.surface_audit.as_ref().expect("surface_audit");
        assert!(
            surf.protected_interface_residues_count >= 10,
            "Chain #{} must inherit propagated dimer interface mask, got {}",
            idx + 1,
            surf.protected_interface_residues_count
        );
    }
    assert!(
        !rep.diagnostics
            .iter()
            .any(|d| d.code == "SURFACE_HYDROPHOBIC_PATCH_SAP")
    );

    // Requirement 2: pure homomer skips pairing completely and emits HOMOMER_COEVOLUTION_SKIPPED
    assert_eq!(rep.paired_species_count, 0);
    assert_eq!(rep.operon_pair_count, 0);
    assert!(!rep.compartment_conflict);
    let skip_diag = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "HOMOMER_COEVOLUTION_SKIPPED")
        .expect("HOMOMER_COEVOLUTION_SKIPPED");
    assert_eq!(skip_diag.severity, ConstructDiagnosticSeverity::Skipped);
    assert_eq!(
        skip_diag.category,
        ConstructDiagnosticCategory::MultimerCoEvolution
    );
    assert_eq!(skip_diag.chain_id, None);
    assert!(rep.post_crop_diagnostics.is_empty());

    // Requirement 3: O(U) diagnostic deduplication + identical_to_chain_id + Warning status preserved on #2..#6
    assert_eq!(rep.chains[0].identical_to_chain_id, None);
    assert_eq!(rep.chains[0].status, ConstructPreFlightStatus::Warning);
    for ch in &rep.chains[1..] {
        assert_eq!(ch.identical_to_chain_id, Some(1));
        assert!(
            ch.backup_orthologs.is_empty(),
            "Duplicate Chain #{} must omit redundant backup_orthologs (UI falls back to canonical rep)",
            ch.chain_id
        );
        assert_eq!(
            ch.status,
            ConstructPreFlightStatus::Warning,
            "Duplicate Chain #{} must inherit Warning status from Chain #1",
            ch.chain_id
        );
        let non_dup_diags: Vec<_> = rep
            .diagnostics
            .iter()
            .filter(|d| d.chain_id == Some(ch.chain_id) && d.code != "DUPLICATE_CHAIN_SEQUENCE")
            .collect();
        assert!(
            non_dup_diags.is_empty(),
            "Symmetric duplicate Chain #{} must emit zero cloned monomer diagnostics, got: {non_dup_diags:?}",
            ch.chain_id
        );
    }
    let dup_diags: Vec<_> = rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "DUPLICATE_CHAIN_SEQUENCE")
        .collect();
    assert_eq!(dup_diags.len(), 5);
    assert!(
        dup_diags[0].message.contains("inherited from Chain #1"),
        "DUPLICATE_CHAIN_SEQUENCE must note monomer diagnostic inheritance: {}",
        dup_diags[0].message
    );
}

#[test]
fn phase_a_distinct_paralogs_same_cluster_remain_uncollapsed_and_emit_competition() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let beta1 = "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQVPVLPLQRPDEI";
    let beta2 = "MGNVNAREEANSNNASAVEDEDAEISAREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQAAVLPLQRPDEL";
    let alpha = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFMHPHIIR";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID BetaFam\n\
         #=GS WP_000300001.1 DE TaxID=3702\nWP_000300001.1 {beta1}\n\
         #=GS WP_000300002.1 DE TaxID=3702\nWP_000300002.1 {beta2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlphaFam\n\
         #=GS WP_000300003.1 DE TaxID=3702\nWP_000300003.1 {alpha}\n//\n"
    );
    // 8BIK has disordered copies 8BIK_E (full) and 8BIK_F (1-aa trimmed) of the same beta entity,
    // plus 8BIK_A (alpha). Distinct paralogs beta1 + beta2 MUST still collide on the merged beta entity!
    let svc = build_vault_and_p3d_service(
        tmp.path(),
        &sto,
        vec![
            build_wwpdb_chain_with_offset("8BIK_E", Some("Q9SYG4"), beta1, 0, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset(
                "8BIK_F",
                Some("Q9SYG4"),
                &beta1[1..],
                1,
                [0.0, 5.5, 0.0],
            ),
            build_wwpdb_chain_with_offset("8BIK_A", Some("Q38997"), alpha, 0, [0.0, 11.0, 0.0]),
        ],
    );

    let fasta_pair = format!(">KINB2\n{beta1}\n>KINB3\n{beta2}\n");
    let rep_pair = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_pair))
        .expect("paralog pair audit");
    // Distinct sequences sharing one cluster must NOT be collapsed into a pure homomer
    assert!(
        !rep_pair
            .diagnostics
            .iter()
            .any(|d| d.code == "HOMOMER_COEVOLUTION_SKIPPED")
    );
    assert_eq!(rep_pair.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_pair.chains[1].identical_to_chain_id, None);
    assert_eq!(
        rep_pair.paired_species_count, 1,
        "Distinct paralogs sharing a cluster must still pair across TaxID=3702"
    );

    let fasta_tri = format!(">KINB2\n{beta1}\n>KINB3\n{beta2}\n>KIN10\n{alpha}\n");
    let rep_tri = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_tri))
        .expect("paralog tri audit");
    assert!(
        rep_tri
            .diagnostics
            .iter()
            .any(|d| d.code == "PARALOGOUS_SUBUNIT_COMPETITION"),
        "Disordered same-entity copies must still trigger PARALOGOUS_SUBUNIT_COMPETITION for distinct paralogs"
    );
}

fn build_phase_a_asymmetric_test_report(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    parsed: TolerantParsedChains,
) -> ConstructAuditReportDto {
    let mut query = ConstructAuditQuery::new(fasta);
    query.intent = ConstructCompartmentIntent::Cytosolic;
    let primary_clusters = crate::AuditSvc(svc)
        .search_audit_chain_clusters(
            &parsed.chains,
            &[],
            None,
            None,
            query.pass_mode,
            query.candidate_seqs,
        )
        .expect("clusters");
    let partition =
        crate::sibling_assembly::SubunitEquivalencePartition::from_parsed_chains(&parsed.chains);
    let empty_hits = pvault_query::service::colabfold::ChainStructuralHitCsr::default();
    let mut spines = crate::AuditSvc(svc).precompute_chain_spines(
        &crate::chain_eval::AssemblyInterfaceMaskInput {
            parsed_chains: &parsed.chains,
            cargo_chains: &parsed.chains,
            cargo_offsets_in_eval: &[],
            cassette_strip_kinds: &[],
            shared_pdb_assemblies: &[],
            resolved_assembly_chains: &std::collections::BTreeMap::new(),
            partition: &partition,
            per_chain_hits: &empty_hits,
            template_catalog: None,
        },
        &primary_clusters.clusters,
        &primary_clusters.exact_member_anchors,
        None,
        &[],
    );
    spines[1].quaternary_interface_mask[14] = true;
    spines[2].quaternary_interface_mask[14] = true;

    let (mut chains, mut diagnostics, mut post_crop_diagnostics, mut primary_hoisted) =
        (Vec::new(), Vec::new(), Vec::new(), None);
    let core_in = crate::AuditCoreInput {
        parsed_chains: &parsed.chains,
        eval_chains: &parsed.chains,
        cargo_chains: &parsed.chains,
        cargo_offsets_in_eval: &[],
        cassette_strip_kinds: &[],
        builtin_fusions: &[],
        chain_modes: &[],
        primary_clusters: &primary_clusters.clusters,
        exact_member_anchors: &primary_clusters.exact_member_anchors,
        primary_bundles: &[],
        per_chain_hits: &empty_hits,
        paired_msa: None,
        precomputed_paired: None,
        query: &query,
        explicit_cid: None,
        seeded_unique_member_sid: None,
    };
    let mut diag_out = crate::ReportDiagnosticOutputs {
        diagnostics: &mut diagnostics,
        post_crop_diagnostics: &mut post_crop_diagnostics,
    };
    crate::AuditSvc(svc).evaluate_all_audit_chains(
        &core_in,
        &crate::AuditChainsEvalContext {
            partition: &partition,
            chain_spines: &spines,
            paired_tax_ids: &[],
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Homomer,
        },
        &mut chains,
        &mut diag_out,
        &mut primary_hoisted,
    );
    diagnostics.extend(parsed.diagnostics);
    let mut report = ConstructAuditReportDto {
        diagnostics,
        post_crop_diagnostics,
        chains,
        ..ConstructAuditReportDto::default()
    };
    crate::fasta_input::recompute_report_counts_and_sort(&mut report);
    report
}

#[test]
fn phase_a_asymmetric_identical_chains_category_diff_memoization_and_input_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Exposed free Cys at pos 15 (1-based) on a clean helix; Chain #1 unmasked,
    // Chain #2 and Chain #3 have Cys15 masked in asymmetric interface,
    // AND Chain #1 has a dirty InputValidation character ('7') triggering NON_IUPAC_CHARACTERS_STRIPPED.
    let seq_clean = "MKTAYIAKQRQISFCKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_dirty = "MKTAYIAKQRQISFCKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS7";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID AsymFam\nASYM1 {seq_clean}\n//\n");
    let len = u16::try_from(seq_clean.len()).expect("len");
    let p3d_chain =
        build_wave6_p3d_vault_chain("ASYM1", seq_clean, 1..=seq_clean.len(), (0, len)).1;
    let svc = build_vault_and_p3d_service(tmp.path(), &sto, vec![p3d_chain]);

    let fasta = format!(">C1\n{seq_dirty}\n>C2\n{seq_clean}\n>C3\n{seq_clean}\n");
    let parsed = parse_audit_chains_tolerant(&fasta);
    assert_eq!(parsed.chains.len(), 3);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.chain_id == Some(1) && d.code == "NON_IUPAC_CHARACTERS_STRIPPED")
    );

    let report = build_phase_a_asymmetric_test_report(&svc, &fasta, parsed);

    assert_eq!(report.chains[0].identical_to_chain_id, None);
    assert_eq!(report.chains[1].identical_to_chain_id, Some(1));
    assert_eq!(report.chains[2].identical_to_chain_id, Some(1));
    assert!(report.chains[1].backup_orthologs.is_empty());
    assert!(report.chains[2].backup_orthologs.is_empty());
    // Chain #1 has InputValidation Warning (NON_IUPAC_CHARACTERS_STRIPPED), which MUST NOT contaminate #2 or #3!
    assert_eq!(report.chains[0].status, ConstructPreFlightStatus::Warning);
    assert_eq!(report.chains[1].status, ConstructPreFlightStatus::Pass);
    assert_eq!(report.chains[2].status, ConstructPreFlightStatus::Pass);
    // Chain #2 and memoized Chain #3 emit ONLY SurfaceAndDisulfide (differing category), zero 1D/buffer/epistasis dupes!
    for cid in [2u32, 3u32] {
        assert_asymmetric_surface_only(&report, cid);
    }
}

fn assert_asymmetric_surface_only(report: &ConstructAuditReportDto, cid: u32) {
    let non_input: Vec<_> = report
        .diagnostics
        .iter()
        .filter(|d| {
            d.chain_id == Some(cid) && d.category != ConstructDiagnosticCategory::InputValidation
        })
        .collect();
    assert!(
        !non_input.is_empty(),
        "Asymmetric Chain #{cid} must emit SurfaceAndDisulfide"
    );
    assert!(
        non_input
            .iter()
            .all(|d| d.category == ConstructDiagnosticCategory::SurfaceAndDisulfide),
        "Asymmetric Chain #{cid} must suppress invariant categories, got: {non_input:?}"
    );
}

fn wave1c_homomer_test_chain(chain_id: u32, header: &str) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len: 120,
        ..super::fixtures::make_minimal_chain_dto(&[Residue::A; 120])
    }
}

fn wave1c_homomer_test_ctx() -> crate::ChainEquivContext {
    crate::ChainEquivContext {
        rep_idx: 0,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        forced_cid: None,
        seeded_sid: None,
        exact_anchor: None,
        top_cid: None,
    }
}

#[test]
fn wave1c_homomer_asymmetric_post_crop_pass_retained() {
    use crate::diagnostics::ChainTwoSliceDiagnostics;
    use crate::{ChainEvalLoopState, ReportDiagnosticOutputs};

    let ch1 = wave1c_homomer_test_chain(1, "SUB_A");
    let ch2 = wave1c_homomer_test_chain(2, "SUB_B");
    let ctx = wave1c_homomer_test_ctx();
    let mk_diag =
        |ch: &ChainViabilityDto, sev: ConstructDiagnosticSeverity, code: &str, msg: &str| {
            ConstructDiagnosticItemDto::for_chain(
                ch,
                sev,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                code,
                msg.to_owned(),
            )
        };

    // Rep #1 raw Pass -> cropped Warning; Duplicate #2 (asymmetric 3D conformer) raw Pass -> cropped Pass.
    // Pre-dedup asymmetric comparison must retain #2's post-crop Pass row.
    let mut state = ChainEvalLoopState::with_capacity(2);
    let mut chains = Vec::new();
    let mut raw = Vec::new();
    let mut post = Vec::new();
    let mut out = ReportDiagnosticOutputs {
        diagnostics: &mut raw,
        post_crop_diagnostics: &mut post,
    };
    state.record_evaluated_chain(
        0,
        ctx,
        ch1.clone(),
        ChainTwoSliceDiagnostics {
            raw: vec![mk_diag(
                &ch1,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Raw pass",
            )],
            full_post_crop: vec![mk_diag(
                &ch1,
                ConstructDiagnosticSeverity::Warning,
                "EXPOSED_FREE_CYSTEINE_3D",
                "Core Cys exposed on rep",
            )],
        },
        &mut chains,
        &mut out,
    );
    state.record_evaluated_chain(
        1,
        ctx,
        ch2.clone(),
        ChainTwoSliceDiagnostics {
            raw: vec![mk_diag(
                &ch2,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Raw pass",
            )],
            full_post_crop: vec![mk_diag(
                &ch2,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Core Cys buried on conformer B",
            )],
        },
        &mut chains,
        &mut out,
    );
    assert!(
        post.iter().any(|d| {
            d.chain_id == Some(2)
                && d.code == "SURFACE_3D_AND_CYS_PASS"
                && d.severity == ConstructDiagnosticSeverity::Pass
        }),
        "Asymmetric Chain #2 cropped Pass must NOT be erased before homomer comparison: {post:?}"
    );
}

#[test]
fn wave1c_homomer_asymmetric_duplicate_emits_rep_resolution_anchor() {
    use crate::diagnostics::ChainTwoSliceDiagnostics;
    use crate::{ChainEvalLoopState, ReportDiagnosticOutputs};

    let ch1 = wave1c_homomer_test_chain(1, "SUB_A");
    let ch2 = wave1c_homomer_test_chain(2, "SUB_B");
    let ctx = wave1c_homomer_test_ctx();
    let mk_diag =
        |ch: &ChainViabilityDto, sev: ConstructDiagnosticSeverity, code: &str, msg: &str| {
            ConstructDiagnosticItemDto::for_chain(
                ch,
                sev,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                code,
                msg.to_owned(),
            )
        };

    // Rep #1 is all-Pass in both raw and cropped (0 deduped post-crop rows);
    // Duplicate #2 has an asymmetric raw Warning that resolves on crop to match Rep #1.
    // Asymmetric duplicate resolution anchor must emit Rep #1's canonical Pass anchor.
    let mut state = ChainEvalLoopState::with_capacity(2);
    let mut chains = Vec::new();
    let mut raw = Vec::new();
    let mut post = Vec::new();
    let mut out = ReportDiagnosticOutputs {
        diagnostics: &mut raw,
        post_crop_diagnostics: &mut post,
    };
    state.record_evaluated_chain(
        0,
        ctx,
        ch1.clone(),
        ChainTwoSliceDiagnostics {
            raw: vec![mk_diag(
                &ch1,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Raw pass",
            )],
            full_post_crop: vec![mk_diag(
                &ch1,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Cropped pass",
            )],
        },
        &mut chains,
        &mut out,
    );
    assert!(
        out.post_crop_diagnostics.is_empty(),
        "All-Pass rep starts with 0 deduped post-crop rows"
    );
    state.record_evaluated_chain(
        1,
        ctx,
        ch2.clone(),
        ChainTwoSliceDiagnostics {
            raw: vec![mk_diag(
                &ch2,
                ConstructDiagnosticSeverity::Warning,
                "EXPOSED_FREE_CYSTEINE_3D",
                "Asymmetric tail Cys exposed on conformer B",
            )],
            full_post_crop: vec![mk_diag(
                &ch2,
                ConstructDiagnosticSeverity::Pass,
                "SURFACE_3D_AND_CYS_PASS",
                "Cropped pass",
            )],
        },
        &mut chains,
        &mut out,
    );
    assert_eq!(post.len(), 1);
    assert_eq!(post[0].chain_id, Some(1));
    assert_eq!(post[0].code, "SURFACE_3D_AND_CYS_PASS");
}

#[test]
fn phase_a_giant_chain_monotone_7mer_identity_handles_missing_loop_and_rejects_78pct_paralog() {
    use crate::sibling_assembly::sequences_share_homologous_entity;
    use pvault_core::search::align_dp::AlignerScratch;

    const ALPHABET: [Residue; 20] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
    ];

    // Deterministic high-complexity 2500-aa sequence (> MAX_SIBLING_DP_LEN = 2048)
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut seq_a = Vec::with_capacity(2500);
    for _ in 0..2500 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = usize::try_from((state >> 32) % 20).expect("mod 20");
        seq_a.push(ALPHABET[idx]);
    }

    // 1. Positive case: internal 150-aa missing disordered loop splitting two monotone blocks on
    //    different diagonals (0 and -150), plus ~2% point substitutions.
    let mut seq_missing_loop = Vec::with_capacity(2350);
    seq_missing_loop.extend_from_slice(&seq_a[..1150]);
    seq_missing_loop.extend_from_slice(&seq_a[1300..]);
    for pos in (20..seq_missing_loop.len()).step_by(50) {
        let alt = ALPHABET[(seq_missing_loop[pos].as_usize() + 1) % 20];
        seq_missing_loop[pos] = alt;
    }

    let mut scratch = AlignerScratch::default();
    assert!(
        sequences_share_homologous_entity(&seq_a, &seq_missing_loop, &mut scratch),
        "Giant 2500-aa homomer with 150-aa missing internal loop must be admitted"
    );
    assert!(
        sequences_share_homologous_entity(&seq_missing_loop, &seq_a, &mut scratch),
        "Giant homomer admission must be permutation-invariant"
    );

    // 1b. Boundary micro-overlap regression: 100%-identical 2500-aa homomer with a 50-aa missing
    //     disordered loop whose flanks share identical residues (`seq[1200] == seq[1250]` and
    //     `seq[1199] == seq[1249]`) so greedy exact-match extension overlaps by >= 2 aa at the indel.
    let mut seq_overlap_full = seq_a.clone();
    seq_overlap_full[1199] = Residue::G;
    seq_overlap_full[1200] = Residue::S;
    seq_overlap_full[1249] = Residue::G;
    seq_overlap_full[1250] = Residue::S;
    let mut seq_overlap_del = Vec::with_capacity(2450);
    seq_overlap_del.extend_from_slice(&seq_overlap_full[..1200]);
    seq_overlap_del.extend_from_slice(&seq_overlap_full[1250..]);
    assert!(
        sequences_share_homologous_entity(&seq_overlap_full, &seq_overlap_del, &mut scratch),
        "Giant 100%-identical homomer with identical indel-flank residues must clip micro-overlap and admit"
    );
    assert!(
        sequences_share_homologous_entity(&seq_overlap_del, &seq_overlap_full, &mut scratch),
        "Indel-flank micro-overlap clipping must be permutation-invariant"
    );

    // 2. Negative case: 77.8% identity paralog (7 identical + 2 substituted repeating) MUST be rejected!
    let mut seq_paralog_78 = seq_a.clone();
    for idx in 0..seq_paralog_78.len() {
        if idx % 9 == 7 || idx % 9 == 8 {
            seq_paralog_78[idx] = ALPHABET[(seq_paralog_78[idx].as_usize() + 3) % 20];
        }
    }
    assert!(
        !sequences_share_homologous_entity(&seq_a, &seq_paralog_78, &mut scratch),
        "Giant 2500-aa paralog with 77.8% true identity (7M/2X repeating) must be rejected"
    );
    assert!(
        !sequences_share_homologous_entity(&seq_paralog_78, &seq_a, &mut scratch),
        "Giant 77.8% paralog rejection must be permutation-invariant"
    );

    // 3. Negative case: repeat-rich 2500-aa sequence with 75% identity (6M/2X on tandem 16-aa repeats)
    let mut repeat_a = Vec::with_capacity(2500);
    for i in 0..2500 {
        repeat_a.push(ALPHABET[(i * 7 + (i / 16)) % 20]);
    }
    let mut repeat_b = repeat_a.clone();
    for i in 0..repeat_b.len() {
        if i % 8 >= 6 {
            repeat_b[i] = ALPHABET[(repeat_b[i].as_usize() + 5) % 20];
        }
    }
    assert!(
        !sequences_share_homologous_entity(&repeat_a, &repeat_b, &mut scratch),
        "Repeat-rich 2500-aa paralog with 75% identity must be rejected without diagonal OR inflation"
    );
}

fn eval_test_spines(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
) -> (
    Vec<Option<String>>,
    Vec<Vec<bool>>,
    Vec<crate::chain_eval::PrecomputedChainSpine>,
) {
    let parsed = parse_audit_chains_tolerant(fasta);
    let primary_clusters = crate::AuditSvc(svc)
        .search_audit_chain_clusters(
            &parsed.chains,
            &[],
            None,
            None,
            pvault_core::search::HomologSearchPassMode::TwoPassAdaptive,
            None,
        )
        .expect("clusters");
    let partition =
        crate::sibling_assembly::SubunitEquivalencePartition::from_parsed_chains(&parsed.chains);
    let empty_hits = pvault_query::service::colabfold::ChainStructuralHitCsr::default();
    let spines = crate::AuditSvc(svc).precompute_chain_spines(
        &crate::chain_eval::AssemblyInterfaceMaskInput {
            parsed_chains: &parsed.chains,
            cargo_chains: &parsed.chains,
            cargo_offsets_in_eval: &[],
            cassette_strip_kinds: &[],
            shared_pdb_assemblies: &[],
            resolved_assembly_chains: &std::collections::BTreeMap::new(),
            partition: &partition,
            per_chain_hits: &empty_hits,
            template_catalog: None,
        },
        &primary_clusters.clusters,
        &primary_clusters.exact_member_anchors,
        None,
        &[],
    );
    let accs = spines
        .iter()
        .map(|sp| {
            sp.pre_resolved_3d
                .as_ref()
                .and_then(|p| p.resolved_3d.primary_accession.clone())
        })
        .collect();
    let masks = spines
        .iter()
        .map(|sp| sp.quaternary_interface_mask.clone())
        .collect();
    (accs, masks, spines)
}

#[test]
fn phase_a_identical_mutated_chains_with_explicit_p3d_headers_resolve_distinct_chains() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wt_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    // Point-mutated construct (`BySeqHash` misses `1ABC_A`/`1ABC_B`, forcing header-pinned resolution)
    let mut_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRAGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID HeaderPinFam\nH_PIN {wt_seq}\n//\n");
    let svc = build_vault_and_p3d_service(
        tmp.path(),
        &sto,
        vec![
            build_wwpdb_chain_with_offset("1ABC_A", None, wt_seq, 0, [0.0, 0.0, 0.0]),
            build_wwpdb_chain_with_offset("1ABC_B", None, wt_seq, 0, [0.0, 5.5, 0.0]),
        ],
    );

    // Case 1: both chains explicitly header-pinned to distinct chains
    let (accs_ab, masks_ab, _) =
        eval_test_spines(&svc, &format!(">1ABC_A\n{mut_seq}\n>1ABC_B\n{mut_seq}\n"));
    assert_eq!(
        accs_ab,
        vec![Some("1ABC_A".to_string()), Some("1ABC_B".to_string())],
        "Explicit >1ABC_A / >1ABC_B headers must resolve distinct templates"
    );
    assert!(
        masks_ab[0].iter().any(|&b| b) && masks_ab[1].iter().any(|&b| b),
        "Distinct resolved 1ABC_A and 1ABC_B spines must trigger pairwise inter-chain interface masking"
    );

    // Case 2 & 3: permutation invariance between [>H1, >1ABC_B] and [>1ABC_B, >H1]
    let (accs_hb, masks_hb, _) =
        eval_test_spines(&svc, &format!(">H1\n{mut_seq}\n>1ABC_B\n{mut_seq}\n"));
    let (accs_bh, masks_bh, _) =
        eval_test_spines(&svc, &format!(">1ABC_B\n{mut_seq}\n>H1\n{mut_seq}\n"));
    assert_eq!(
        accs_hb,
        vec![Some("1ABC_A".to_string()), Some("1ABC_B".to_string())],
        "[>H1, >1ABC_B]: H1 resolves cluster template 1ABC_A; 1ABC_B resolves header-pinned 1ABC_B"
    );
    assert_eq!(
        accs_bh,
        vec![Some("1ABC_B".to_string()), Some("1ABC_A".to_string())],
        "[>1ABC_B, >H1]: H1 must NOT clone header-pinned 1ABC_B; it must resolve cluster template 1ABC_A"
    );
    assert!(
        masks_hb[0].iter().any(|&b| b) && masks_hb[1].iter().any(|&b| b),
        "[>H1, >1ABC_B] must mask pairwise inter-chain interface"
    );
    assert_eq!(
        masks_bh[0], masks_hb[1],
        "1ABC_B interface mask must be identical regardless of chain input order"
    );
    assert_eq!(
        masks_bh[1], masks_hb[0],
        "H1 interface mask must be identical regardless of chain input order"
    );

    // Case 4: [>1ABC_B, >H1, >H2] reuses unpinned H1 spine for H2 in O(1) without cloning 1ABC_B
    let (accs_bhh, masks_bhh, spines_bhh) = eval_test_spines(
        &svc,
        &format!(">1ABC_B\n{mut_seq}\n>H1\n{mut_seq}\n>H2\n{mut_seq}\n"),
    );
    assert_eq!(
        accs_bhh,
        vec![
            Some("1ABC_B".to_string()),
            Some("1ABC_A".to_string()),
            Some("1ABC_A".to_string()),
        ],
        "[>1ABC_B, >H1, >H2] must resolve 1ABC_B for #1 and cluster template 1ABC_A for #2 and #3"
    );
    assert!(
        std::sync::Arc::ptr_eq(
            spines_bhh[1].pre_resolved_3d.as_ref().expect("H1 3D"),
            spines_bhh[2].pre_resolved_3d.as_ref().expect("H2 3D"),
        ),
        "Subsequent unpinned sibling H2 must reuse H1's Arc<PrecomputedCluster3d> in O(1)"
    );
    assert_eq!(
        masks_bhh[1], masks_bhh[2],
        "Unpinned siblings H1 and H2 must receive identical interface masks against 1ABC_B"
    );
}

fn build_vault_and_p3d_service_with_shared_entries(
    dir: &std::path::Path,
    sto: &str,
    entries: &[Vec<pvault_core::types::RawAssemblyOp>],
    p3d_chains: Vec<(
        P3dChainInput,
        pvault_core::types::RawChainAssemblyMeta,
        Option<usize>,
    )>,
) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("p3d_v4_asm.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_path = dir.join("structures_v4.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    let entry_ids: Vec<u32> = entries
        .iter()
        .map(|ops| {
            p3d_writer
                .register_assembly_entry(ops)
                .expect("register assembly entry")
        })
        .collect();
    for (ch, meta, local_eid) in p3d_chains {
        let eid = local_eid.map_or(pvault_core::types::P3D_NO_ASSEMBLY_ENTRY, |idx| {
            entry_ids[idx]
        });
        let prep = StructureVaultWriter::prepare_chain_input(ch)
            .expect("prepare p3d chain")
            .with_assembly_entry(meta, eid);
        p3d_writer
            .add_prepared_chain(prep)
            .expect("add p3d chain with assembly entry");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d v4");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

fn make_sourced_biomt_op(
    source_ordinal: u32,
    label: &str,
    delta: [f32; 3],
) -> pvault_core::types::RawAssemblyOp {
    use pvault_core::types::{ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, RawAssemblyOp};

    RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: delta,
        source_chain_id: source_ordinal,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label(label),
        flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
        assembly_id: 1,
        reserved: [0; 6],
    }
}

#[test]
fn p3d_v4_biomt_only_homodimer_resolves_already_solved_and_masks_interface() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID BiomtHomodimerFam\nBIOMT_REP {seq}\n//\n");
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    // Only chain 2BIO_A exists on disk; shared PV3DASM2 entry stores (A, I) and (A#2, +5.5y).
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
        ]],
        vec![(
            build_wwpdb_chain_with_offset("2BIO_A", None, seq, 0, [0.0, 0.0, 0.0]),
            meta,
            Some(0),
        )],
    );

    let fasta = format!(">Subunit1\n{seq}\n>Subunit2\n{seq}\n");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");

    assert_eq!(report.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top = report
        .shared_pdb_assemblies
        .first()
        .expect("BIOMT homodimer assembly");
    assert_eq!(top.pdb_id, "2BIO");
    assert_eq!(top.subunit_mappings.len(), 2);
    assert_eq!(top.subunit_mappings[0].pdb_chain, "A");
    assert_eq!(top.subunit_mappings[1].pdb_chain, "A#2");
    assert_eq!(report.chains[1].identical_to_chain_id, Some(1));
    assert!(
        report.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface0")
            .protected_interface_residues_count
            > 0,
        "BIOMT virtual SE(3) mate must mask homomeric interface residues on Chain 1"
    );
    assert!(
        report.chains[1]
            .surface_audit
            .as_ref()
            .expect("surface1")
            .protected_interface_residues_count
            > 0,
        "BIOMT virtual SE(3) mate must mask homomeric interface residues on Chain 2"
    );
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.code == "HOMOMER_COEVOLUTION_SKIPPED")
    );
}

#[test]
fn p3d_v4_crystal_packing_monomer_rejected_by_authoritative_assembly1() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_trimmed = &seq[..seq.len() - 1];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID CrystalPackMonoFam\nMONO_REP {seq}\n//\n");
    let meta_in = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 1,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let meta_out = RawChainAssemblyMeta {
        assembly1_homomer_copies: 0,
        assembly1_total_chains: 1,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
        reserved: [0; 3],
    };
    // Both 3MON_A and 3MON_B sit 5.5 Å apart in the ASU (>10 CA contacts),
    // but authoritative Assembly 1 lists ONLY 3MON_A (crystal-packing monomer, no assembly entry).
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[],
        vec![
            (
                build_wwpdb_chain_with_offset("3MON_A", None, seq, 0, [0.0, 0.0, 0.0]),
                meta_in,
                None,
            ),
            (
                build_wwpdb_chain_with_offset("3MON_B", None, seq_trimmed, 0, [0.0, 5.5, 0.0]),
                meta_out,
                None,
            ),
        ],
    );

    let fasta = format!(">Copy1\n{seq}\n>Copy2\n{seq}\n");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");

    assert_eq!(
        report.novelty_status,
        ConstructNoveltyStatus::NovelComplex,
        "Authoritative Assembly 1 monomer must reject crystal-packing ASU copy 3MON_B"
    );
    assert!(report.shared_pdb_assemblies.is_empty());
    assert_eq!(
        report.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface0")
            .protected_interface_residues_count,
        0,
        "Crystal-packing ASU contacts must not mask monomer surface residues"
    );
}

#[test]
fn p3d_v4_biomt_alpha2_beta2_heterotetramer_maps_all_four_subunits() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID AlphaFam\nALP_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID BetaFam\nBET_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
            make_sourced_biomt_op(1, "B", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#2", [0.0, 5.5, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("4HET_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("4HET_B", None, seq_b, 0, [5.5, 0.0, 0.0]),
                meta,
                Some(0),
            ),
        ],
    );

    let fasta = format!(">A1\n{seq_a}\n>A2\n{seq_a}\n>B1\n{seq_b}\n>B2\n{seq_b}\n");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");

    assert_eq!(report.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top = report
        .shared_pdb_assemblies
        .first()
        .expect("4HET heterotetramer");
    assert_eq!(top.pdb_id, "4HET");
    assert_eq!(top.subunit_mappings.len(), 4);
    let mapped_chains: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped_chains, vec!["A", "A#2", "B", "B#2"]);
    assert_eq!(report.chains[1].identical_to_chain_id, Some(1));
    assert_eq!(report.chains[2].identical_to_chain_id, None);
    assert_eq!(report.chains[3].identical_to_chain_id, Some(3));
    for (idx, ch) in report.chains.iter().enumerate() {
        assert!(
            ch.surface_audit
                .as_ref()
                .expect("surface")
                .protected_interface_residues_count
                > 0,
            "All 4 subunits of BIOMT alpha2-beta2 must receive interface masking (chain #{})",
            idx + 1
        );
    }
}

fn run_monomer_assembly_meta_audit(
    pdb_acc: &str,
    header: &str,
    copies: u16,
    total: u16,
    ops: Vec<pvault_core::types::RawAssemblyOp>,
) -> ConstructAuditReportDto {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID NativeOligoFam\nOLIGO_REP {seq}\n//\n");
    let (entries, eid) = if ops.is_empty() {
        (Vec::new(), None)
    } else {
        (vec![ops], Some(0))
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &entries,
        vec![(
            build_wwpdb_chain_with_offset(pdb_acc, None, seq, 0, [0.0, 0.0, 0.0]),
            RawChainAssemblyMeta {
                assembly1_homomer_copies: copies,
                assembly1_total_chains: total,
                flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
                reserved: [0; 3],
            },
            eid,
        )],
    );
    svc.audit_construct(&ConstructAuditQuery::new(&format!(">{header}\n{seq}\n")))
        .expect("mono audit")
}

#[test]
fn p3d_v4_monomer_audit_emits_pdb_native_homooligomer_info_without_masking_surface() {
    // Case 1: Pure biological homodimer (copies = 2, total = 2)
    let rep_homo = run_monomer_assembly_meta_audit(
        "2BIO_A",
        "Mono1",
        2,
        2,
        vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
        ],
    );
    assert_eq!(
        rep_homo.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let info_diag = rep_homo
        .diagnostics
        .iter()
        .find(|d| d.code == "PDB_NATIVE_HOMOOLIGOMER_INFO")
        .expect("monomer audit must emit PDB_NATIVE_HOMOOLIGOMER_INFO for native homodimer");
    assert_eq!(info_diag.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(info_diag.chain_id, Some(1));
    assert!(info_diag.message.contains("biological homodimer"));
    assert_eq!(
        rep_homo.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface")
            .protected_interface_residues_count,
        0,
        "Monomer audit must NOT silently mask monomer surface patches"
    );

    // Case 2: Hetero-oligomer with 2 copies of this subunit (copies = 2, total = 4)
    let rep_het = run_monomer_assembly_meta_audit("4HET_A", "MonoHet", 2, 4, Vec::new());
    let het_diag = rep_het
        .diagnostics
        .iter()
        .find(|d| d.code == "PDB_NATIVE_HOMOOLIGOMER_INFO")
        .expect("hetero-oligomer with 2 copies should emit PDB_NATIVE_HOMOOLIGOMER_INFO");
    assert!(
        het_diag
            .message
            .contains("2 copies of this subunit within a 4-chain biological assembly"),
        "Must not falsely call alpha2-beta2 a pure homodimer: {}",
        het_diag.message
    );

    // Case 3: True monomer (copies = 1, total = 1) -> must NOT emit PDB_NATIVE_HOMOOLIGOMER_INFO
    let rep_mono = run_monomer_assembly_meta_audit("1MON_A", "TrueMono", 1, 1, Vec::new());
    assert!(
        !rep_mono
            .diagnostics
            .iter()
            .any(|d| d.code == "PDB_NATIVE_HOMOOLIGOMER_INFO"),
        "True biological monomer must not emit PDB_NATIVE_HOMOOLIGOMER_INFO"
    );
}

#[test]
fn p3d_v4_heterodimer_cross_entity_ops_rejected_for_homodimer() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HetA\nHA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID HetB\nHB_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    // Shared PV3DASM2 entry storing both A (ord 0, I) and B (ord 1, I) once.
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B", [0.0, 0.0, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("1HET_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("1HET_B", None, seq_b, 0, [0.0, 5.5, 0.0]),
                meta,
                Some(0),
            ),
        ],
    );

    // Novel homodimer [A1, A2] must NOT absorb cross-entity partner 1HET_B!
    let hom_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A1\n{seq_a}\n>A2\n{seq_a}\n"
        )))
        .expect("homodimer audit");
    assert_eq!(
        hom_rep.novelty_status,
        ConstructNoveltyStatus::NovelComplex,
        "Novel homodimer must NOT falsely match experimental heterodimer 1HET via cross-entity ops"
    );
    assert!(hom_rep.shared_pdb_assemblies.is_empty());
    assert_eq!(
        hom_rep.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface0")
            .protected_interface_residues_count,
        0
    );

    // True heterodimer [A, B] MUST still resolve as AlreadySolved with ["A", "B"].
    let het_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A\n{seq_a}\n>B\n{seq_b}\n"
        )))
        .expect("heterodimer audit");
    assert_eq!(
        het_rep.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let top = het_rep.shared_pdb_assemblies.first().expect("1HET");
    assert_eq!(top.pdb_id, "1HET");
    let mapped: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped, vec!["A", "B"]);
}

#[test]
fn p3d_v4_real_global_asm1_alpha2_beta2_rejects_alpha4_homotetramer() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GAlp\nGA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID GBet\nGB_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
            make_sourced_biomt_op(1, "B", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#2", [0.0, 5.5, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("4HET_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("4HET_B", None, seq_b, 0, [5.5, 0.0, 0.0]),
                meta,
                Some(0),
            ),
        ],
    );

    // True alpha2-beta2 maps cleanly to ["A", "A#2", "B", "B#2"].
    let ab_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A1\n{seq_a}\n>A2\n{seq_a}\n>B1\n{seq_b}\n>B2\n{seq_b}\n"
        )))
        .expect("a2b2 audit");
    assert_eq!(ab_rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top_ab = ab_rep.shared_pdb_assemblies.first().expect("4HET");
    let mapped_ab: Vec<&str> = top_ab
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped_ab, vec!["A", "A#2", "B", "B#2"]);

    // Novel alpha4 homotetramer must ONLY map 2/4 chains (A, A#2) -> HomologComplexKnown, NOT AlreadySolved!
    let a4_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A1\n{seq_a}\n>A2\n{seq_a}\n>A3\n{seq_a}\n>A4\n{seq_a}\n"
        )))
        .expect("a4 audit");
    assert_eq!(
        a4_rep.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown,
        "alpha4 query against alpha2-beta2 must not absorb beta ops to claim 4/4 AlreadySolved"
    );
    let top_a4 = a4_rep.shared_pdb_assemblies.first().expect("4HET partial");
    assert_eq!(top_a4.subunit_mappings.len(), 2);
}

#[test]
fn p3d_v4_domain_swapped_multiconformer_homodimer_no_phantom_duplicates() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = &seq[..seq.len() - 1];
    let res_a: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let atoms_a = synthesize_compact_globular_backbone(&res_a);
    let half_shift = [
        atoms_a[40].ca[0] - atoms_a[0].ca[0],
        atoms_a[40].ca[1] - atoms_a[0].ca[1],
        atoms_a[40].ca[2] - atoms_a[0].ca[2] + 5.0,
    ];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID SwapFam\nSWP_1 {seq}\n//\n");
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B", [0.0, 0.0, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("1SWP_A", None, seq, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("1SWP_B", None, seq_b, 0, half_shift),
                meta,
                Some(0),
            ),
        ],
    );

    let rep4 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">C1\n{seq}\n>C2\n{seq}\n>C3\n{seq}\n>C4\n{seq}\n"
        )))
        .expect("4-mer audit");
    assert_eq!(
        rep4.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown,
        "2-chain multi-conformer homodimer must not fabricate phantom duplicates to satisfy a 4-mer"
    );
    let top = rep4.shared_pdb_assemblies.first().expect("1SWP");
    assert_eq!(top.subunit_mappings.len(), 2);
    let mapped: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped, vec!["A", "B"]);
    let masked = rep4.chains[0]
        .surface_audit
        .as_ref()
        .expect("surface")
        .protected_interface_residues_count;
    assert!(
        masked > 0 && usize::from(masked) < seq.len(),
        "Expected partial real dimer interface (0 < masked < {}), got {masked}",
        seq.len()
    );
}

#[test]
fn p3d_v4_multiconformer_biomt_homodimer_uses_single_anchor_frame_not_crystal_contact() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSWFIVWFKVKALPDAQFEVVHS";
    let seq_b = &seq[..seq.len() - 1];
    let res_a: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let atoms_a = synthesize_compact_globular_backbone(&res_a);
    let asu_crystal_shift = tangent_surface_dock_shift(&atoms_a, 5, 4.8);
    let bio_target_shift = tangent_surface_dock_shift(&atoms_a, 50, 4.8);
    let t2_delta = [
        bio_target_shift[0] - asu_crystal_shift[0],
        bio_target_shift[1] - asu_crystal_shift[1],
        bio_target_shift[2] - asu_crystal_shift[2],
    ];

    let sto = format!("# STOCKHOLM 1.0\n#=GF ID SymBioFam\nSYM_1 {seq}\n//\n");
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#2", t2_delta),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("1SYM_A", None, seq, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("1SYM_B", None, seq_b, 0, asu_crystal_shift),
                meta,
                Some(0),
            ),
        ],
    );

    let rep4 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Q1\n{seq}\n>Q2\n{seq}\n>Q3\n{seq}\n>Q4\n{seq}\n"
        )))
        .expect("4-mer audit");
    assert_eq!(
        rep4.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown,
        "2-chain multi-conformer BIOMT dimer must not mix anchor frames into 4 chains"
    );
    let top4 = rep4.shared_pdb_assemblies.first().expect("1SYM");
    let mapped4: Vec<&str> = top4
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped4, vec!["A", "B#2"]);

    let rep2 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Q1\n{seq}\n>Q2\n{seq}\n"
        )))
        .expect("2-mer audit");
    assert_eq!(rep2.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top2 = rep2.shared_pdb_assemblies.first().expect("1SYM 2-mer");
    let mapped2: Vec<&str> = top2
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped2, vec!["A", "B#2"]);
    let mono_sap = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">Q1\n{seq}\n")))
        .expect("1-mer audit")
        .chains[0]
        .surface_audit
        .as_ref()
        .expect("mono surface")
        .max_sap_8a;
    let surf2 = rep2.chains[0].surface_audit.as_ref().expect("surface2");
    assert!(surf2.protected_interface_residues_count >= 10);
    assert!(surf2.max_sap_8a < mono_sap);
    assert!(usize::from(surf2.protected_interface_residues_count) < 45);
}

#[test]
fn p3d_v4_symmetry_mate_heterodimer_projects_biological_t2_not_asu_crystal_contact() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSWFIVWFKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let res_a: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let atoms_a = synthesize_compact_globular_backbone(&res_a);
    let asu_crystal_shift = tangent_surface_dock_shift(&atoms_a, 5, 4.8);
    let bio_target_shift = tangent_surface_dock_shift(&atoms_a, 50, 4.8);
    let t2_delta = [
        bio_target_shift[0] - asu_crystal_shift[0],
        bio_target_shift[1] - asu_crystal_shift[1],
        bio_target_shift[2] - asu_crystal_shift[2],
    ];

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SymHetA\nSHA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID SymHetB\nSHB_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#2", t2_delta),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("5SYM_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("5SYM_B", None, seq_b, 0, asu_crystal_shift),
                meta,
                Some(0),
            ),
        ],
    );

    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ChainA\n{seq_a}\n>ChainB\n{seq_b}\n"
        )))
        .expect("sym heterodimer audit");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top = rep.shared_pdb_assemblies.first().expect("5SYM");
    let mapped: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped, vec!["A", "B#2"]);
    let mono_a = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">ChainA\n{seq_a}\n")))
        .expect("mono A audit");
    let mono_a_sap = mono_a.chains[0]
        .surface_audit
        .as_ref()
        .expect("mono A surf")
        .max_sap_8a;
    let surf_a = rep.chains[0].surface_audit.as_ref().expect("surf A");
    assert!(
        surf_a.max_sap_8a < mono_a_sap,
        "Biological T_2(B) contact must mask A's C-terminal WFIVWF patch: hetero max_sap_8a={} vs mono={}",
        surf_a.max_sap_8a,
        mono_a_sap
    );
    assert!(
        usize::from(surf_a.protected_interface_residues_count) < 45,
        "Pairwise masking must use biological T_2(B) only, not ASU crystal contact (got {})",
        surf_a.protected_interface_residues_count
    );
}

#[test]
fn p3d_v4_symmetry_mate_alpha2_beta2_single_stem_frame_stays_connected() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SymTetA\nSTA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID SymTetB\nSTB_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0]),
            make_sourced_biomt_op(0, "A#2", [0.0, 5.5, 0.0]),
            make_sourced_biomt_op(1, "B#2", [-74.5, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#3", [-74.5, 5.5, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("6SYM_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("6SYM_B", None, seq_b, 0, [80.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
        ],
    );

    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">A1\n{seq_a}\n>A2\n{seq_a}\n>B1\n{seq_b}\n>B2\n{seq_b}\n"
        )))
        .expect("sym a2b2 audit");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top = rep.shared_pdb_assemblies.first().expect("6SYM");
    let mapped: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped, vec!["A", "A#2", "B#2", "B#3"]);
    for (idx, ch) in rep.chains.iter().enumerate() {
        assert!(
            ch.surface_audit
                .as_ref()
                .expect("surface")
                .protected_interface_residues_count
                > 0,
            "All 4 chains of symmetry-mate alpha2-beta2 must be interface-masked (chain #{})",
            idx + 1
        );
    }
}

#[test]
fn p3d_v4_all_non_identity_biomt_heterodimer_world_frame_parity() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID NidA\nNA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID NidB\nNB_1 {seq_b}\n//\n"
    );
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    // Raw ASU A at (0,0,0), B at (80,0,0) (0 ASU contacts!).
    // Both chains have non-identity BIOMT ops placing them in contact at (100,0,0) and (100,5.5,0).
    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_sourced_biomt_op(0, "A#1", [100.0, 0.0, 0.0]),
            make_sourced_biomt_op(1, "B#1", [20.0, 5.5, 0.0]),
        ]],
        vec![
            (
                build_wwpdb_chain_with_offset("7NID_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("7NID_B", None, seq_b, 0, [80.0, 0.0, 0.0]),
                meta,
                Some(0),
            ),
        ],
    );

    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ChainA\n{seq_a}\n>ChainB\n{seq_b}\n"
        )))
        .expect("all-non-identity heterodimer audit");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let top = rep.shared_pdb_assemblies.first().expect("7NID");
    let mapped: Vec<&str> = top
        .subunit_mappings
        .iter()
        .map(|m| m.pdb_chain.as_str())
        .collect();
    assert_eq!(mapped, vec!["A#1", "B#1"]);
    assert!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .expect("surf0")
            .protected_interface_residues_count
            > 0
    );
    assert!(
        rep.chains[1]
            .surface_audit
            .as_ref()
            .expect("surf1")
            .protected_interface_residues_count
            > 0
    );
}

#[test]
fn p3d_v4_asymmetric_multicopy_pairwise_interface_permutation_invariance() {
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID PrmA\nPA_1 {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID PrmB\nPB_1 {seq_b}\n//\n"
    );
    let meta_a = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 13,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let meta_b = RawChainAssemblyMeta {
        assembly1_homomer_copies: 12,
        assembly1_total_chains: 13,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    // Asymmetric 1 × 12 complex: B copies #1..#11 sit far away (>= 200 Å); copy #12 contacts A!
    let mut ops = vec![make_sourced_biomt_op(0, "A", [0.0, 0.0, 0.0])];
    for k in 1..=11u16 {
        ops.push(make_sourced_biomt_op(
            1,
            &format!("B#{k}"),
            [f32::from(k) * 100.0 + 100.0, 0.0, 0.0],
        ));
    }
    ops.push(make_sourced_biomt_op(1, "B#12", [-80.0, 5.5, 0.0]));

    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[ops],
        vec![
            (
                build_wwpdb_chain_with_offset("8PRM_A", None, seq_a, 0, [0.0, 0.0, 0.0]),
                meta_a,
                Some(0),
            ),
            (
                build_wwpdb_chain_with_offset("8PRM_B", None, seq_b, 0, [80.0, 0.0, 0.0]),
                meta_b,
                Some(0),
            ),
        ],
    );

    let rep_ab = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ChainA\n{seq_a}\n>ChainB\n{seq_b}\n"
        )))
        .expect("audit [A, B]");
    let rep_ba = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ChainB\n{seq_b}\n>ChainA\n{seq_a}\n"
        )))
        .expect("audit [B, A]");

    let mask_a_from_ab = rep_ab.chains[0]
        .surface_audit
        .as_ref()
        .expect("a_ab")
        .protected_interface_residues_count;
    let mask_b_from_ab = rep_ab.chains[1]
        .surface_audit
        .as_ref()
        .expect("b_ab")
        .protected_interface_residues_count;
    let mask_b_from_ba = rep_ba.chains[0]
        .surface_audit
        .as_ref()
        .expect("b_ba")
        .protected_interface_residues_count;
    let mask_a_from_ba = rep_ba.chains[1]
        .surface_audit
        .as_ref()
        .expect("a_ba")
        .protected_interface_residues_count;
    assert!(mask_a_from_ab > 0 && mask_b_from_ab > 0);
    assert_eq!(
        mask_a_from_ab, mask_a_from_ba,
        "Chain A interface mask must be invariant under [A, B] vs [B, A] FASTA order"
    );
    assert_eq!(
        mask_b_from_ab, mask_b_from_ba,
        "Chain B interface mask must be invariant under [A, B] vs [B, A] FASTA order"
    );
}

#[test]
fn sibling_match_context_memoizes_symmetrically_and_preserves_disjoint_span_rejection() {
    use crate::sibling_assembly::{SiblingMatchContext, chains_belong_to_same_polymer_entity};
    use pvault_core::types::RawChainAssemblyMeta;

    let tmp = tempfile::tempdir().expect("tempdir");
    // Base sequence (72 aa), a disordered sibling (1-aa N-trim, 71 aa -> same entity),
    // and a cleaved polyprotein copy with disjoint canonical span_start sharing the same sec_acc.
    let seq_full = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_trim = &seq_full[1..];
    let seq_other = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID SibMemo\nSM_1 {seq_full}\n//\n");
    let meta = RawChainAssemblyMeta::default();

    let svc = build_vault_and_p3d_service_with_shared_entries(
        tmp.path(),
        &sto,
        &[],
        vec![
            (
                build_wwpdb_chain_with_offset("9MEM_A", Some("P99999"), seq_full, 1, [0.0; 3]),
                meta,
                None,
            ),
            (
                build_wwpdb_chain_with_offset(
                    "9MEM_B",
                    Some("P99999"),
                    seq_trim,
                    2,
                    [10.0, 0.0, 0.0],
                ),
                meta,
                None,
            ),
            (
                // Same sequence as 9MEM_B, same secondary_accession, but disjoint span_start=200!
                build_wwpdb_chain_with_offset(
                    "9MEM_C",
                    Some("P99999"),
                    seq_trim,
                    200,
                    [20.0, 0.0, 0.0],
                ),
                meta,
                None,
            ),
            (
                build_wwpdb_chain_with_offset(
                    "9MEM_D",
                    Some("Q88888"),
                    seq_other,
                    1,
                    [30.0, 0.0, 0.0],
                ),
                meta,
                None,
            ),
        ],
    );
    let p3d = svc.structure_vault().expect("p3d attached");
    let cid_a = p3d
        .resolve_primary_chain_id_for_selector("9MEM_A")
        .expect("9MEM_A");
    let cid_b = p3d
        .resolve_primary_chain_id_for_selector("9MEM_B")
        .expect("9MEM_B");
    let cid_c = p3d
        .resolve_primary_chain_id_for_selector("9MEM_C")
        .expect("9MEM_C");
    let cid_d = p3d
        .resolve_primary_chain_id_for_selector("9MEM_D")
        .expect("9MEM_D");

    let mut ctx = SiblingMatchContext::default();
    // Overlapping disordered sibling matches symmetrically and populates memo
    assert!(chains_belong_to_same_polymer_entity(
        p3d, cid_a, cid_b, &mut ctx
    ));
    assert!(chains_belong_to_same_polymer_entity(
        p3d, cid_b, cid_a, &mut ctx
    ));
    // Cleaved polyprotein with disjoint canonical span MUST STILL BE REJECTED despite identical
    // sequence hash to cid_b (proving pre-memo disjoint-span guard executes before memo lookup!)
    assert!(!chains_belong_to_same_polymer_entity(
        p3d, cid_a, cid_c, &mut ctx
    ));
    assert!(!chains_belong_to_same_polymer_entity(
        p3d, cid_c, cid_a, &mut ctx
    ));
    // Non-homologous chain rejected symmetrically (both cold and memo-hit)
    assert!(!chains_belong_to_same_polymer_entity(
        p3d, cid_a, cid_d, &mut ctx
    ));
    assert!(!chains_belong_to_same_polymer_entity(
        p3d, cid_d, cid_a, &mut ctx
    ));
}
