use super::super::chain_eval::PrecomputedChainSpine;
use super::super::surface_and_rescue::{
    PrecomputedChainSpineCore, build_single_sequence_clade_and_hoisted,
};
use super::super::*;
use super::fixtures::build_synthetic_precomputed_3d;
use crate::crop_3d::{FourLayerCropInput, resolve_4layer_3d_soluble_core_crop};
use crate::linkers_orthologs::{
    BackupOrthologCandidate, compare_backup_ortholog_candidates, is_non_improving_backup_ortholog,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, ProtectedCoreAnchor, SolubleCoreCropDto,
    TopologySpanDto, TopologySpanKind,
};
use pvault_core::types::{
    CentroidCol0, ConstructSpan1, PolypeptideSlice, Residue, SeqId, SequenceTermini, TopologyMode,
    VaultEntityKind,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

fn bio_stub(tm_helices: u8, cys_count: u16, gravy: f32) -> BiophysicsSummaryDto {
    BiophysicsSummaryDto {
        tm_helices,
        cys_count,
        gravy,
        ..BiophysicsSummaryDto::default()
    }
}

fn cand_stub(
    raw_sid: u32,
    pct_id_to_query: Option<u8>,
    pct_id_to_centroid: u8,
    in_paired_species: bool,
    len_diff: u32,
    bio: BiophysicsSummaryDto,
) -> BackupOrthologCandidate {
    BackupOrthologCandidate {
        sid: SeqId::new(raw_sid).expect("valid sid"),
        pct_id_to_centroid,
        pct_id_to_query,
        in_paired_species,
        len_diff,
        bio,
        sequence: String::new(),
    }
}

#[test]
fn strict_backup_ortholog_improvement_filter_boundary_matrix() {
    // 1. Already-soluble 0-Cys WT (-0.37 GRAVY) rejects worse/unchanged/sub-0.05 candidates
    let soluble_wt = bio_stub(0, 0, -0.37);
    assert!(is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, -0.27)
    ));
    assert!(is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, -0.24)
    ));
    assert!(is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, -0.20)
    ));
    assert!(is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, -0.41)
    ));
    assert!(!is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, -0.42)
    ));

    // 2. Cys reduction accepted when GRAVY within +0.05, rejected on > +0.05 GRAVY regression
    let cys_wt = bio_stub(0, 2, -0.50);
    assert!(!is_non_improving_backup_ortholog(
        &cys_wt,
        &bio_stub(0, 1, -0.46)
    ));
    assert!(is_non_improving_backup_ortholog(
        &cys_wt,
        &bio_stub(0, 0, -0.44)
    ));
    // Cys regression always rejected even with huge GRAVY drop
    assert!(is_non_improving_backup_ortholog(
        &cys_wt,
        &bio_stub(0, 3, -0.95)
    ));

    // 3. TM elimination accepted up to GRAVY <= 0.15 without regression; rejected above 0.15 or if cand still has TM
    let tm_wt = bio_stub(1, 2, 0.20);
    assert!(!is_non_improving_backup_ortholog(
        &tm_wt,
        &bio_stub(0, 2, 0.15)
    ));
    assert!(is_non_improving_backup_ortholog(
        &tm_wt,
        &bio_stub(0, 2, 0.16)
    ));
    assert!(is_non_improving_backup_ortholog(
        &tm_wt,
        &bio_stub(1, 0, -0.50)
    ));

    // 4. Non-finite GRAVY always rejected
    assert!(is_non_improving_backup_ortholog(
        &soluble_wt,
        &bio_stub(0, 0, f32::NAN)
    ));
    assert!(is_non_improving_backup_ortholog(
        &bio_stub(0, 2, f32::INFINITY),
        &bio_stub(0, 0, -0.50)
    ));
}

#[test]
fn query_centric_ortholog_ranking_respects_cys_gravy_step_active_query_id_and_paired_species() {
    // KINB2-like: (-0.70, 0 Cys) outranks (-0.65, 2 Cys) even with lower centroid identity
    let kinb2_best = cand_stub(1, Some(82), 68, false, 2, bio_stub(0, 0, -0.70));
    let kinb2_worse = cand_stub(2, Some(88), 100, false, 0, bio_stub(0, 2, -0.65));
    assert!(
        compare_backup_ortholog_candidates(-0.60, &kinb2_best, &kinb2_worse).is_lt(),
        "0-Cys -0.70 GRAVY ortholog must outrank 2-Cys -0.65 GRAVY ortholog"
    );

    // OTSA-like: (-0.37, 1 Cys) outranks (-0.35, 3 Cys)
    let otsa_best = cand_stub(3, Some(86), 74, false, 0, bio_stub(0, 1, -0.37));
    let otsa_worse = cand_stub(4, Some(91), 98, false, 0, bio_stub(0, 3, -0.35));
    assert!(
        compare_backup_ortholog_candidates(-0.37, &otsa_best, &otsa_worse).is_lt(),
        "1-Cys ortholog must outrank 3-Cys ortholog"
    );

    // Active pct_id_to_query: close 95% ortholog (-0.41) outranks both a 60% ortholog with sub-0.10 GRAVY
    // jitter (-0.44) AND a twilight-zone 31% homolog with much lower GRAVY (-0.75)
    let close_95 = cand_stub(5, Some(95), 70, false, 0, bio_stub(0, 0, -0.41));
    let medium_60 = cand_stub(6, Some(60), 99, false, 0, bio_stub(0, 0, -0.44));
    let distant_31 = cand_stub(7, Some(31), 50, false, 0, bio_stub(0, 0, -0.75));
    assert!(
        compare_backup_ortholog_candidates(-0.36, &close_95, &medium_60).is_lt(),
        "95% query-id ortholog must outrank 60% ortholog within the same 0.10 GRAVY improvement step"
    );
    assert!(
        compare_backup_ortholog_candidates(-0.36, &close_95, &distant_31).is_lt(),
        "Rost >= 50% conserved ortholog must outrank distant 31% twilight-zone homolog"
    );

    // Heteromer paired-species boost takes priority over non-paired ortholog
    let paired = cand_stub(8, Some(78), 70, true, 1, bio_stub(0, 1, -0.42));
    let unpaired = cand_stub(9, Some(95), 100, false, 0, bio_stub(0, 0, -0.75));
    assert!(
        compare_backup_ortholog_candidates(-0.36, &paired, &unpaired).is_lt(),
        "Co-evolving paired-species ortholog must outrank non-paired ortholog on heteromers"
    );
}

#[test]
fn vault_ortholog_pipeline_rejects_non_improving_wt_scores_indel_query_id_and_suppresses_empty_diag()
 {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Soluble 0-Cys query (~-0.37 GRAVY) where centroid is MORE hydrophobic -> all rejected!
    let wt_soluble = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let worse_cand = "MKTAYIAKQRQISFVKSHFSRQLEERLGLILVLAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto_empty = format!(
        "# STOCKHOLM 1.0\n#=GF ID SolFam\n\
         #=GS SOL_CENT DE Centroid TaxID=562\n\
         #=GS SOL_WT DE WildType TaxID=562\n\
         SOL_CENT {worse_cand}\n\
         SOL_WT   {wt_soluble}\n//\n"
    );
    let empty_vault = tmp.path().join("empty_orth.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_empty.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w.add_cluster(c)
    })
    .expect("sto");
    w.finish(&empty_vault).expect("finish");
    let svc_empty = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&empty_vault).expect("mmap")).expect("reader"),
    ));
    let rep_empty = svc_empty
        .audit_construct(&ConstructAuditQuery::new(&format!(">WT\n{wt_soluble}\n")))
        .expect("audit");
    assert!(
        rep_empty.chains[0].backup_orthologs.is_empty(),
        "Worse-GRAVY centroid must be rejected; got {:?}",
        rep_empty.chains[0].backup_orthologs
    );
    assert!(
        !rep_empty
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE"),
        "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE must be suppressed when backup_orthologs is empty"
    );

    // Indel-shifted improving ortholog (2-aa N-term insertion + 2 Cys -> Ser mutations) on a
    // construct carrying an active pH 7.4 isoelectric precipitation liability (warranting rescue
    // under INV-S3A-ORTHOLOG-GATE-6). Query != centroid; centroid still has 2 Cys (non-improving
    // -> rejected!), indel ortholog has 0 Cys -> #1!
    let wt_cys = "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHS";
    let cent_worse = "MKTAYICKQRQISFVKSHFSRQLEERLGLILVLAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHS";
    let indel_better_core = wt_cys.replace('C', "S");
    let sto_indel = format!(
        "# STOCKHOLM 1.0\n#=GF ID IndelFam\n\
         #=GS CENT_WORSE DE Centroid TaxID=562\n\
         #=GS ORTH_INDEL DE IndelOrth TaxID=99287\n\
         CENT_WORSE ..{cent_worse}\n\
         ORTH_INDEL mg{indel_better_core}\n//\n"
    );
    let indel_vault = tmp.path().join("indel_orth.pvault");
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_indel.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w2.add_cluster(c)
    })
    .expect("sto");
    w2.finish(&indel_vault).expect("finish");
    let svc_indel = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&indel_vault).expect("mmap")).expect("reader"),
    ));
    let indel_fasta = format!(">WT_CYS\n{wt_cys}\n");
    let mut q_indel = ConstructAuditQuery::new(&indel_fasta);
    q_indel.include_rescue = true;
    let rep_indel = svc_indel.audit_construct(&q_indel).expect("audit");
    assert_eq!(rep_indel.chains[0].backup_orthologs.len(), 1);
    let top = &rep_indel.chains[0].backup_orthologs[0];
    assert_eq!(top.accession, "ORTH_INDEL");
    assert_eq!(top.cys_count, 0);
    let qid = top.pct_id_to_query.expect("pct_id_to_query populated");
    assert!(
        qid >= 95,
        "Indel-shifted ortholog must get alignment-based pct_id_to_query >= 95%, got {qid}%"
    );
    let rescue_diag = rep_indel
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE")
        .expect("SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE");
    assert!(
        rescue_diag.message.contains(&format!("{qid}% query id")),
        "Monomer rescue message should show query id: {}",
        rescue_diag.message
    );
    assert!(
        !rescue_diag.message.contains("heteromer"),
        "Monomer rescue message must not emit heteromer caution: {}",
        rescue_diag.message
    );
}

fn build_strain_normalized_heteromer_service(
    dir: &std::path::Path,
    chain_a: &str,
    chain_b: &str,
) -> VaultService<LocalMmapStorage> {
    let nodes = "1\t|\t1\t|\tno rank\t|\n\
                 2\t|\t1\t|\tsuperkingdom\t|\n\
                 562\t|\t2\t|\tspecies\t|\n\
                 83333\t|\t562\t|\tstrain\t|\n\
                 9606\t|\t1\t|\tspecies\t|\n\
                 10090\t|\t1\t|\tspecies\t|\n";
    let names = "1\t|\troot\t|\t\t|\tscientific name\t|\n\
                 2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
                 562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
                 83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
                 9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
                 10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n";
    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("write nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("write names.dmp");
    let tax_path = dir.join("tax.pvtax");
    let src = TaxonomyInputSource::detect(&taxdump).expect("detect taxdump");
    TaxPvtaxBuilder::build_to_file(&src, &tax_path, "2026_03").expect("build pvtax");

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID HeteroA\n");
    sto.push_str("#=GS A_CENT DE Centroid TaxID=10090\n");
    for k in 1..=26 {
        use std::fmt::Write as _;
        let _ = writeln!(sto, "#=GS A_UNPAIRED_{k:02} DE Unpaired TaxID=9606");
    }
    sto.push_str("#=GS A_STRAIN_PAIRED DE EcoliK12 TaxID=83333\n");
    let mut a_unpaired_base: Vec<u8> = chain_a.replace('C', "S").into_bytes();
    let _ = writeln_sto(&mut sto, "A_CENT", chain_a);
    for k in 1..=26 {
        let mut s = a_unpaired_base.clone();
        let pos = 10 + (k % 20);
        s[pos] = b'D';
        s[pos + 1] = b'E';
        let acc = format!("A_UNPAIRED_{k:02}");
        let _ = writeln_sto(&mut sto, &acc, std::str::from_utf8(&s).expect("utf8"));
    }
    a_unpaired_base[6] = b'C';
    let _ = writeln_sto(
        &mut sto,
        "A_STRAIN_PAIRED",
        std::str::from_utf8(&a_unpaired_base).expect("utf8"),
    );
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID HeteroB\n");
    sto.push_str("#=GS B_ECOLI DE Ecoli TaxID=562\n");
    let _ = writeln_sto(&mut sto, "B_ECOLI", chain_b);
    sto.push_str("//\n");

    let vault_path = dir.join("hetero.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        writer.add_cluster(c)
    })
    .expect("sto");
    writer.finish(&vault_path).expect("finish");

    let tax_view = Arc::new(
        TaxPvtaxView::open(
            &tax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("open pvtax"),
    );
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap"))
        .expect("r")
        .with_taxonomy(tax_view);
    VaultService::new(Arc::new(reader))
}

#[test]
fn heteromer_strain_normalized_paired_species_boost_and_interface_caution() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Chain A (2 Cys + pH 7.4 precipitation liability) has 26 non-paired 0-Cys super-hydrophilic
    // decoys (TaxID=9606) PLUS 1 strain-level (TaxID=83333 -> species 562) 1-Cys improving
    // ortholog at slot #28 (past 24 decode cap!). Chain B has a member in species 562 ONLY ->
    // paired_tax_ids = [562]!
    let chain_a = "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHS";
    let chain_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFM";
    let svc = build_strain_normalized_heteromer_service(tmp.path(), chain_a, chain_b);

    let fasta = format!(">A\n{chain_a}\n>B\n{chain_b}\n");
    let mut q_het = ConstructAuditQuery::new(&fasta);
    q_het.include_rescue = true;
    let rep = svc.audit_construct(&q_het).expect("heteromer audit");
    assert_eq!(rep.paired_species_count, 1);
    let top_a = rep.chains[0]
        .backup_orthologs
        .first()
        .expect("Chain A top backup ortholog");
    assert_eq!(
        top_a.accession, "A_STRAIN_PAIRED",
        "Strain TaxID=83333 normalized to species 562 must beat 26 unpaired 0-Cys decoys and bypass the 24-decode cap"
    );
    let diag_a = rep
        .all_diagnostics()
        .into_iter()
        .find(|d| d.chain_id == Some(1) && d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE")
        .expect("Chain A rescue diagnostic");
    assert!(
        diag_a.message.contains("co-evolving paired-species taxon")
            && diag_a.message.contains("heteromer interface"),
        "Paired heteromer rescue diagnostic must mention co-evolving taxon and interface caution: {}",
        diag_a.message
    );
    assert!(
        diag_a
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("co-swapped") || r.contains("interface")),
        "Paired heteromer remediation must carry interface caution: {:?}",
        diag_a.remediation
    );

    // Pure homomer (A + A) must NOT emit heteromer caution!
    let hom_fasta = format!(">A1\n{chain_a}\n>A2\n{chain_a}\n");
    let mut q_hom = ConstructAuditQuery::new(&hom_fasta);
    q_hom.include_rescue = true;
    let hom_rep = svc.audit_construct(&q_hom).expect("homomer audit");
    let hom_diag = hom_rep
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE")
        .expect("Homomer rescue diagnostic");
    assert!(
        !hom_diag.message.contains("heteromer"),
        "Pure homomer must not emit heteromer interface caution: {}",
        hom_diag.message
    );
}

fn writeln_sto(buf: &mut String, acc: &str, seq: &str) -> std::fmt::Result {
    use std::fmt::Write as _;
    writeln!(buf, "{acc} {seq}")
}

fn build_disordered_overhang_crop_fixture(
    seq_len: usize,
    folded_start_1b: usize,
    folded_end_1b: usize,
) -> (Vec<Residue>, SolubleCoreCropDto, PrecomputedChainSpine) {
    let pattern = b"AEKQSRNDTG";
    let residues: Vec<Residue> = (0..seq_len)
        .map(|i| Residue::from_ascii(pattern[i % pattern.len()]).expect("aa"))
        .collect();
    let atoms0 = super::fixtures::synthesize_compact_globular_backbone(&residues);
    let mut p3d = build_synthetic_precomputed_3d(&residues, atoms0, None);
    let mut q = vec![35u8; seq_len];
    for slot in &mut q[(folded_start_1b - 1)..folded_end_1b] {
        *slot = 92;
    }
    p3d.resolved_3d.ensemble.state0.quality_q = q;
    let poly = PolypeptideSlice::full_length(&residues);
    let core = PrecomputedChainSpineCore::build(poly, Some(&p3d));
    let spine = PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d: Some(Arc::new(p3d)),
        core,
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(seq_len),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(seq_len),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(seq_len),
        cofactor_pocket_mask: pvault_core::types::FrameMask::falses(seq_len),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: Vec::new(),
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    };
    let base_crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(
            1,
            u16::try_from(seq_len).expect("len fits u16"),
        ),
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    (residues, base_crop, spine)
}

#[test]
fn partial_trim_stop_reason_transparency_for_non_3d_anchors_and_clean_core_trims() {
    let seq_len = 160usize;
    let (residues, base_crop, clean_spine) =
        build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    let slice = PolypeptideSlice::full_length(&residues);
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        slice,
        ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::CleavageEvalOptions::default(),
    );

    // 1. Clean trim directly to 3D folded core (aa 60..=110) -> NO "; halted before" noise
    let clean_out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &clean_spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(clean_out.crop.crop_applied);
    assert_eq!(clean_out.crop.rationale.len(), 2);
    for line in &clean_out.crop.rationale {
        assert!(
            !line.contains("halted before"),
            "Clean folded-core trim must stay concise without stop-reason suffix: {line}"
        );
    }

    // 2. N-term halted by conserved MSA island (aa 30..=34) ahead of 3D core (aa 60)
    let (mut clade, _) = build_single_sequence_clade_and_hoisted(&residues);
    clade.neff = 60.0;
    for (idx, col) in clade.columns.iter_mut().enumerate() {
        if (29..34).contains(&idx) {
            col.occupancy = 0.85;
            col.shannon_entropy_bits = 0.80;
        } else {
            col.occupancy = 0.05;
            col.shannon_entropy_bits = 4.20;
        }
    }
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq_len).map(CentroidCol0::try_from_usize).collect();
    let msa_out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &clean_spine,
        admitted_domains: &[],
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        msa_out.crop.rationale[0].contains("; halted before conserved MSA island (aa 30..=34)"),
        "Expected conserved MSA island stop-reason on N-term, got: {:?}",
        msa_out.crop.rationale
    );
    assert!(
        !msa_out.crop.rationale[1].contains("halted before"),
        "Unaffected C-term clean trim must remain uncluttered: {:?}",
        msa_out.crop.rationale
    );
}

#[test]
fn partial_trim_stop_reason_transparency_for_interface_cofactor_coiled_coil_and_core_anchors() {
    let seq_len = 160usize;
    let (residues, base_crop, _) = build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    let slice = PolypeptideSlice::full_length(&residues);
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        slice,
        ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::CleavageEvalOptions::default(),
    );

    // 3. N-term halted by single-residue interchain interface anchor (aa 32) & C-term halted by cofactor pocket (aa 130 -> ±2 = 128..=132)
    let (_, _, mut iface_spine) = build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    iface_spine.quaternary_interface_mask.as_bool_mut_slice()[31] = true; // aa 32
    iface_spine.cofactor_pocket_mask.as_bool_mut_slice()[129] = true; // aa 130 (±2 -> 128..=132)
    let iface_out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &iface_spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        iface_out.crop.rationale[0].contains("; halted before interchain interface anchor (aa 32)"),
        "Expected single-residue interface anchor stop-reason, got: {:?}",
        iface_out.crop.rationale
    );
    assert!(
        iface_out.crop.rationale[1]
            .contains("; halted before cofactor pocket anchor (aa 128..=132)"),
        "Expected cofactor pocket anchor stop-reason on C-term, got: {:?}",
        iface_out.crop.rationale
    );

    // 4. N-term halted by coiled-coil anchor (aa 30..=42) & C-term halted by corroborated 3D metal/disulfide anchor (aa 126..=132)
    let mut cc_crop = base_crop;
    cc_crop.topology_spans.push(TopologySpanDto {
        kind: TopologySpanKind::CoiledCoil,
        span: ConstructSpan1::from_raw_1based(30, 42).expect("span"),
        peak_score: 0.9,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    });
    let (_, _, mut core_spine) = build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    core_spine
        .core
        .anchors
        .push(ProtectedCoreAnchor::metal_cluster(
            126,
            132,
            u16::try_from(seq_len).expect("u16"),
        ));
    let cc_out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: slice,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: cc_crop,
        pre_abstention_reason: None,
        spine: &core_spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        cc_out.crop.rationale[0].contains("; halted before coiled-coil anchor (aa 30..=42)"),
        "Expected coiled-coil stop-reason, got: {:?}",
        cc_out.crop.rationale
    );
    assert!(
        cc_out.crop.rationale[1]
            .contains("; halted before corroborated 3D metal/disulfide anchor (aa 126..=132)"),
        "Expected corroborated core stop-reason, got: {:?}",
        cc_out.crop.rationale
    );
}
