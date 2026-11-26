use super::super::*;
use super::fixtures::*;
use pvault_core::types::{CanonicalSpan0, ModelAtomSpan1, Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

fn find_antiparallel_helix_hairpin_turn() -> [(f32, f32, f32); 3] {
    use pvault_3d::nerf::{dist_sq, synthesize_ideal_backbone};

    let pi = std::f32::consts::PI;
    let probe_res: Vec<Residue> = "M"
        .chars()
        .chain(std::iter::repeat_n('A', 52))
        .filter_map(|c| Residue::from_ascii(c as u8))
        .collect();
    let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
    let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
    let mut best_turn = [base; 3];
    let mut best_contacts = 0usize;

    for &phi1 in &grid {
        for &psi1 in &grid {
            for &phi2 in &grid {
                for &psi2 in &grid {
                    let mut angles = vec![base; probe_res.len()];
                    angles[25] = (phi1.to_radians(), psi1.to_radians(), pi);
                    angles[26] = (phi2.to_radians(), psi2.to_radians(), pi);
                    angles[27] = (phi1.to_radians(), (-psi2).to_radians(), pi);
                    let cand = synthesize_ideal_backbone(&probe_res, &angles);
                    let mut min_d2 = f32::INFINITY;
                    let mut contacts = 0usize;
                    for i in 2..24 {
                        for j in 29..51 {
                            let d2 = dist_sq(cand[i].ca, cand[j].ca);
                            min_d2 = min_d2.min(d2);
                            if d2 <= 64.0 {
                                contacts += 1;
                            }
                        }
                    }
                    if min_d2 >= 14.0 && contacts > best_contacts {
                        best_contacts = contacts;
                        best_turn = [angles[25], angles[26], angles[27]];
                        if best_contacts >= 28 {
                            return best_turn;
                        }
                    }
                }
            }
        }
    }
    assert!(
        best_contacts >= 12,
        "Expected compact antiparallel alpha-hairpin with >= 12 inter-helix <= 8A contacts, got {best_contacts}"
    );
    best_turn
}

fn build_multiglobule_p3d_chain(
    accession: &str,
    num_globules: usize,
    experimental_wwpdb: bool,
) -> (String, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let pi = std::f32::consts::PI;
    let turn = find_antiparallel_helix_hairpin_turn();
    let helix = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);

    // Each globule = two tandem 53-aa antiparallel alpha-hairpins connected by a 4-aa loop = 110 aa (> 80 aa min globule)
    let globule_motif = "AEKLAEKLQRAEKLAEKLQRAEKLA";
    let mut seq_str = String::from("M");
    let mut angles: Vec<(f32, f32, f32)> = Vec::new();
    for g in 0..num_globules {
        if g > 0 {
            seq_str.push_str("GSAGSTGS");
            angles.extend(std::iter::repeat_n(ext, 8));
        }
        // Hairpin 1 (25 + 3 + 25 = 53) + short turn (3) + Hairpin 2 (25 + 3 + 25 = 53) = 109 aa (110 on g==0 with M1)
        if g == 0 {
            angles.push(helix);
        }
        for hp in 0..2 {
            if hp > 0 {
                seq_str.push_str("GSA");
                angles.extend_from_slice(&turn);
            }
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
            seq_str.push_str("GSA");
            angles.extend_from_slice(&turn);
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
        }
    }
    let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    assert_eq!(residues.len(), angles.len());
    let atoms0 = synthesize_ideal_backbone(&residues, &angles);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None).expect("frame0");
    let q_byte = if experimental_wwpdb { 36u8 } else { 90u8 };
    frame0.quality_q = vec![q_byte; residues.len()];
    let states_3di = extract_3di_sequence(&atoms0);
    let span_len = u16::try_from(residues.len()).expect("u16 len");
    let input = pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(3702),
        residues,
        span: CanonicalSpan0::from_raw(0, span_len).expect("span"),
        resolution: experimental_wwpdb
            .then(|| pvault_core::types::ExperimentalResolution::from_angstroms(1.8))
            .flatten(),
        source: if experimental_wwpdb {
            StructureSource::WwPdb
        } else {
            StructureSource::AfdbSwissProt
        },
        col0_quality_q: q_byte,
        col1_worst_quality_q: q_byte,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    (seq_str, input)
}

fn build_domak_wave6_service(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    String,
    String,
    String,
    String,
) {
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let (seq_2_af, p3d_2_af) = build_multiglobule_p3d_chain("DOM2AF", 2, false);
    let (seq_2_exp, p3d_2_exp) = build_multiglobule_p3d_chain("1EXP_A", 2, true);
    let (seq_3_af, p3d_3_af) = build_multiglobule_p3d_chain("DOM3AF", 3, false);
    let single_rod_seq = format!("M{}", "AEKLAEKLQR".repeat(24));

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Dom2Af\nDOM2AF {seq_2_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom2Exp\n1EXP_A {seq_2_exp}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom3Af\nDOM3AF {seq_3_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID SingleRod\nROD241 {single_rod_seq}\n//\n"
    );
    let vault_path = dir.join("domak_wave6.pvault");
    let p3d_path = dir.join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(p3d_2_af).expect("add 2-globule AF");
    p3d_writer
        .add_chain(p3d_2_exp)
        .expect("add 2-globule WwPdb");
    p3d_writer.add_chain(p3d_3_af).expect("add 3-globule AF");
    let rod_len = u16::try_from(single_rod_seq.len()).expect("rod len");
    p3d_writer
        .add_chain(
            build_wave6_p3d_vault_chain(
                "ROD241",
                &single_rod_seq,
                1..=single_rod_seq.len(),
                (0, rod_len),
            )
            .1,
        )
        .expect("add rod");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    (
        VaultService::new(reader).with_structure_vault(p3d_reader),
        seq_2_af,
        seq_2_exp,
        seq_3_af,
        single_rod_seq,
    )
}

#[test]
fn wave6_domak_2_and_3_globule_segmentation_and_unannotated_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, seq_2_af, seq_2_exp, seq_3_af, single_rod_seq) =
        build_domak_wave6_service(tmp.path());

    // 1. 2-globule PredictedPlddt segmentation
    let rep_2af = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">DOM2AF\n{seq_2_af}")))
        .expect("2-globule AF audit");
    assert_eq!(
        rep_2af.chains[0].inter_domain_linkers.len(),
        1,
        "Expected 1 inter-domain linker on 2-globule PredictedPlddt chain, got {:?}",
        rep_2af.chains[0].inter_domain_linkers
    );
    let lnk_2af = &rep_2af.chains[0].inter_domain_linkers[0];
    assert!(
        lnk_2af.span.start_1based() <= 114 && lnk_2af.span.end_1based() >= 115,
        "2-globule linker must bracket the 111..=118 inter-globule connector, got {lnk_2af:?}"
    );

    // 2. 2-globule ExperimentalHalfBFactor segmentation
    let rep_2exp = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">1EXP_A\n{seq_2_exp}")))
        .expect("2-globule WwPdb audit");
    assert_eq!(
        rep_2exp.chains[0].inter_domain_linkers.len(),
        1,
        "Expected 1 inter-domain linker on 2-globule ExperimentalHalfBFactor chain"
    );

    // 3. 3-globule contiguous-plateau segmentation: cuts must bracket BOTH linkers and NEVER bisect the middle globule!
    let rep_3af = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">DOM3AF\n{seq_3_af}")))
        .expect("3-globule AF audit");
    assert_eq!(
        rep_3af.chains[0].inter_domain_linkers.len(),
        2,
        "Expected 2 inter-domain linkers on 3-globule chain, got {:?}",
        rep_3af.chains[0].inter_domain_linkers
    );
    let l0 = &rep_3af.chains[0].inter_domain_linkers[0];
    let l1 = &rep_3af.chains[0].inter_domain_linkers[1];
    assert!(
        l0.span.end_1based() < 135 && l1.span.start_1based() > 205,
        "3-globule DOMAK linkers must bracket Linker 1 (~111..118) and Linker 2 (~228..235) without landing inside middle globule (135..205): l0={l0:?}, l1={l1:?}"
    );

    // 4. Unsegmented single-helix rod abstains honestly ("Domain boundaries unannotated — abstaining", never "Single-domain construct")
    let rep_rod = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ROD241\n{single_rod_seq}"
        )))
        .expect("single rod audit");
    assert!(rep_rod.chains[0].inter_domain_linkers.is_empty());
    let skip_diag = rep_rod
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("INTER_DOMAIN_LINKER_SKIPPED");
    assert!(
        skip_diag
            .message
            .contains("Domain boundaries unannotated — abstaining"),
        "Expected honest abstention prose, got: {}",
        skip_diag.message
    );
    assert!(!skip_diag.message.contains("Single-domain construct"));

    // 5. Unconditional synthetic GGGGS linker scan without .pdom
    let synth_seq = "MKTAYIAKQRQISFVKSHFSRQLEERGGGGSGGGGSGGGGSALPDAQFEVVHSLAKWKRQTLGQH";
    let rep_synth = svc
        .audit_construct(&ConstructAuditQuery::new(synth_seq))
        .expect("synthetic GGGGS audit");
    assert!(
        !rep_synth.chains[0].inter_domain_linkers.is_empty(),
        "Synthetic GGGGS linker must be detected unconditionally without .pdom"
    );
}

fn build_novelty_wave6_service(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
) {
    use pvault_core::types::{StructureSource, TaxId};
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let hom_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR";
    let beta1_seq =
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQVPVLPLQRPDEI";
    let beta2_seq =
        "MGNVNAREEANSNNASAVEDEDAEISAREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQAAVLPLQRPDEL";
    let alpha_seq =
        "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFMHPHIIR";

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomFam\nHOM1 {hom_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID BetaFam\nBETA1 {beta1_seq}\nBETA2 {beta2_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlphaFam\nALPHA1 {alpha_seq}\n//\n"
    );
    let vault_path = dir.join("novelty_wave6.pvault");
    let p3d_path = dir.join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mk_wwpdb = |acc: &str, s: &str| {
        let len = u16::try_from(s.len()).expect("len");
        let mut inp = build_wave6_p3d_vault_chain(acc, s, 1..=s.len(), (0, len)).1;
        inp.source = StructureSource::WwPdb;
        inp.resolution = pvault_core::types::ExperimentalResolution::from_angstroms(2.0);
        inp.tax_id = TaxId::new(3702);
        inp
    };
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(mk_wwpdb("1HOM_A", hom_seq))
        .expect("1HOM_A");
    p3d_writer
        .add_chain(mk_wwpdb("1HOM_B", hom_seq))
        .expect("1HOM_B");
    p3d_writer
        .add_chain(mk_wwpdb("8BIK_E", beta1_seq))
        .expect("8BIK_E");
    p3d_writer
        .add_chain(mk_wwpdb("8BIK_A", alpha_seq))
        .expect("8BIK_A");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    (
        VaultService::new(reader).with_structure_vault(p3d_reader),
        hom_seq,
        beta1_seq,
        beta2_seq,
        alpha_seq,
    )
}

fn assert_homodimer_preserves_copy_multiplicity(
    svc: &VaultService<LocalMmapStorage>,
    hom_seq: &str,
) {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let hom_fasta = format!(">H1\n{hom_seq}\n>H2\n{hom_seq}\n");
    let rep_hom = svc
        .audit_construct(&ConstructAuditQuery::new(&hom_fasta))
        .expect("homodimer audit");
    assert_eq!(
        rep_hom.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let hom_asm = rep_hom
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1HOM")
        .expect("1HOM assembly");
    assert_eq!(hom_asm.subunit_mappings.len(), 2);
    assert_eq!(hom_asm.subunit_mappings[0].query_chain_id, 1);
    assert_eq!(hom_asm.subunit_mappings[1].query_chain_id, 2);
    assert_ne!(
        hom_asm.subunit_mappings[0].pdb_chain,
        hom_asm.subunit_mappings[1].pdb_chain
    );
    assert!(
        !rep_hom
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "PARALOGOUS_SUBUNIT_COMPETITION"),
        "Solved homodimer must NEVER emit PARALOGOUS_SUBUNIT_COMPETITION"
    );

    let cf_hom = svc
        .synthesize_colabfold_with_viability(
            &hom_fasta,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold homodimer");
    assert_eq!(
        cf_hom.viability.novelty_status,
        ConstructNoveltyStatus::AlreadySolved,
        "synthesize_colabfold must expand sibling 1HOM_B via BySeqHash even after pdb70.m8 template dedup"
    );
}

#[test]
fn wave6_p3d_seqhash64_homodimer_vs_heteroparalog_permutation_invariance() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hom_seq, beta1_seq, beta2_seq, alpha_seq) = build_novelty_wave6_service(tmp.path());
    assert_homodimer_preserves_copy_multiplicity(&svc, hom_seq);

    // B. Heteroparalog (BETA1 + BETA2 + ALPHA1) vs swapped (BETA2 + BETA1 + ALPHA1): permutation-invariant + competition diagnostic!
    let fasta_fwd = format!(">KINB2\n{beta1_seq}\n>KINB3\n{beta2_seq}\n>KIN10\n{alpha_seq}\n");
    let fasta_rev = format!(">KINB3\n{beta2_seq}\n>KINB2\n{beta1_seq}\n>KIN10\n{alpha_seq}\n");

    let rep_fwd = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_fwd))
        .expect("fwd heteroparalog");
    let rep_rev = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_rev))
        .expect("rev heteroparalog");

    let asm_fwd = rep_fwd
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("8BIK fwd");
    let asm_rev = rep_rev
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("8BIK rev");
    assert_eq!(asm_fwd.subunit_mappings.len(), 2);
    assert_eq!(asm_rev.subunit_mappings.len(), 2);
    assert_eq!(asm_fwd.max_pct_id_1d, asm_rev.max_pct_id_1d);
    // Higher-identity KINB2 wins 8BIK_E regardless of input FASTA row order (chain_id 1 in fwd, chain_id 2 in rev)!
    assert!(
        asm_fwd
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 1 && m.pdb_chain == "E")
    );
    assert!(
        asm_rev
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 2 && m.pdb_chain == "E")
    );
    let comp_fwd: Vec<_> = rep_fwd
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code.as_str() == "PARALOGOUS_SUBUNIT_COMPETITION")
        .collect();
    assert_eq!(comp_fwd.len(), 1);
    assert!(comp_fwd[0].message.contains("Chain #1"));
    assert!(comp_fwd[0].message.contains("Chain #2"));

    let cf_fwd = svc
        .synthesize_colabfold_with_viability(
            &fasta_fwd,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold heteroparalog");
    let cf_viab = &cf_fwd.viability;
    assert!(
        cf_viab
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "PARALOGOUS_SUBUNIT_COMPETITION")
    );
}

#[test]
fn wave6_uniprot_header_lookup_sv_glued_suffix_ox_species_credit_and_uniref_prose() {
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let seq_c = "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS";
    // Stored cluster accessions use UniRef100_<ACC> WITHOUT TaxID on UniRef100_Q9ZV48 (tax_id = 0),
    // proving query header OX=3702 credits TaxId(3702) on exact/near-exact UniProt sp|ACC|ENTRY matches!
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\nUniRef100_Q9ZV48 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GS UniRef100_Q38997 DE TaxID=3702\nUniRef100_Q38997 {seq_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n#=GS UniRef100_P99999 DE TaxID=9606\nUniRef100_P99999 {seq_c}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("uniref30_2601.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. Glued `SV=1_cytosolic component` header suffix sanitization + UniProt `sp|ACC|ENTRY` lookup + OX=3702 species credit
    let fasta_pair = format!(
        ">sp|Q9ZV48|TPS11_ARATH Trehalose synthase OX=3702 GN=TPS11 PE=1 SV=1_cytosolic component\n{seq_a}\n\
         >sp|Q38997|KIN10_ARATH SnRK1 alpha1 OX=3702 GN=KIN10 PE=1 SV=2_catalytic subunit\n{seq_b}\n"
    );
    let mut q_pair = ConstructAuditQuery::new(&fasta_pair);
    q_pair.vault_name = Some("uniref30_2601.pvault");
    let rep_pair = svc.audit_construct(&q_pair).expect("2-chain OX=3702 pair");
    assert_eq!(
        rep_pair.chains[0].matched_accession.as_deref(),
        Some("UniRef100_Q9ZV48")
    );
    assert_eq!(rep_pair.paired_species_count, 1);
    assert!(
        !rep_pair
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES")
    );

    // 2. Add mismatched 3rd chain (`OX=562` vs `TaxID=9606`, <95% identity mutated) so 3-chain intersection is 0 on `uniref30_2601.pvault`
    let mut seq_c_mut = seq_c.as_bytes().to_vec();
    seq_c_mut[0..6].copy_from_slice(b"MWWWWW");
    let fasta_3 = format!(
        "{fasta_pair}>sp|P00001|UNPAIRED_ECOLI Unpaired OX=562 SV=1_extra_note\n{}\n",
        std::str::from_utf8(&seq_c_mut).expect("utf8")
    );
    let mut q_3 = ConstructAuditQuery::new(&fasta_3);
    q_3.vault_name = Some("uniref30_2601.pvault");
    let rep_3 = svc.audit_construct(&q_3).expect("3-chain zero paired");
    assert_eq!(rep_3.paired_species_count, 0);
    let zero_diag = rep_3
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES")
        .expect("MULTIMER_ZERO_PAIRED_SPECIES");
    let rem = zero_diag.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("e.g., UniRef30"),
        "UniRef30 vault remediation must never tell user to switch to UniRef30, got: {rem}"
    );
    assert!(
        rem.contains("uniref30_2601") && !rem.contains(".pvault"),
        "Vault label in remediation must be sanitized without '.pvault' extension, got: {rem}"
    );
}

#[test]
fn schematic_template_mutations_and_domain_bounds_gate() {
    let wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAP"; // 35 aa
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF99001.1\nP99999_HUMAN/1-35 {wt}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("schematic_muts.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("stockholm ingest");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. Two localized substitutions (>= 90% identity, <= 8 mutations) -> exact callouts
    let mut mut_bytes = wt.as_bytes().to_vec();
    let orig1 = char::from(mut_bytes[4]);
    let orig2 = char::from(mut_bytes[12]);
    let alt1 = if orig1 == 'A' { 'G' } else { 'A' };
    let alt2 = if orig2 == 'A' { 'G' } else { 'A' };
    mut_bytes[4] = alt1 as u8;
    mut_bytes[12] = alt2 as u8;
    let mut_seq = String::from_utf8(mut_bytes).expect("valid ascii");
    let fasta = format!(">P99999_HUMAN mut\n{mut_seq}");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit mut construct");
    // RW-11 (`INV-PR3-RW11-TEMPLATE-MUTATIONS-9`): centroid-only vault without an experimental 3D
    // PDB template must emit empty `template_mutations` rather than diffing arbitrary centroids.
    assert!(
        rep.chains[0].template_mutations.is_empty(),
        "Centroid-only vault must abstain from template_mutations: {:?}",
        rep.chains[0].template_mutations
    );

    let wt_res: Vec<Residue> = wt.bytes().filter_map(Residue::from_ascii).collect();
    let mut_res: Vec<Residue> = mut_seq.bytes().filter_map(Residue::from_ascii).collect();
    let muts = crate::linkers_orthologs::evaluate_template_mutations_against_reference(
        &mut_res,
        crate::linkers_orthologs::TemplateMutationReference::ExperimentalPdbTemplate(&wt_res),
    );
    assert_eq!(muts.len(), 2);
    assert_eq!(muts[0].pos_1based, cpos(5));
    assert_eq!(muts[0].ref_residue, orig1);
    assert_eq!(muts[0].alt_residue, alt1);
    assert_eq!(muts[0].hgvs_short, format!("{orig1}5{alt1}"));
    assert_eq!(muts[1].pos_1based, cpos(13));
    assert_eq!(muts[1].hgvs_short, format!("{orig2}13{alt2}"));

    // 2. > 8 substitutions -> abstains cleanly (empty Vec)
    let mut many_bytes = wt.as_bytes().to_vec();
    for b in many_bytes.iter_mut().take(9) {
        *b = if *b == b'A' { b'G' } else { b'A' };
    }
    let many_res: Vec<Residue> = many_bytes
        .iter()
        .copied()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(
        crate::linkers_orthologs::evaluate_template_mutations_against_reference(
            &many_res,
            crate::linkers_orthologs::TemplateMutationReference::ExplicitParent(&wt_res),
        )
        .is_empty(),
        "More than 8 substitutions must abstain cleanly"
    );

    // 3. Domain normalization clamps, sorts, and drops overlapping spans
    let norm = crate::linkers_orthologs::normalize_non_overlapping_labeled_domains(
        vec![[25, 40], [0, 20], [15, 30], [50, 999]]
            .into_iter()
            .map(|span| crate::linkers_orthologs::LabeledDomainSpan {
                span,
                family_name: None,
            })
            .collect(),
        60,
    );
    let spans: Vec<[u16; 2]> = norm.into_iter().map(|d| d.span).collect();
    assert_eq!(spans, vec![[1, 20], [25, 40], [50, 60]]);
}

#[test]
fn batch4_multimer_already_solved_requires_all_subunits() {
    // 1. Multimer AlreadySolved gate must check ALL subunits, not max_pct_id_1d / max_cov_query
    let mk_hit =
        |chain_id: u32, acc: &str, pct_id_1d: u8, cov_query: u8| P3dStructuralSearchHitDto {
            chain_id,
            accession: acc.to_owned(),
            secondary_accession: Some(acc.to_owned()),
            description: "Test chain".to_owned(),
            tax_id: None,
            span_len: 100,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(2.0),
            source: "wwpdb".to_owned(),
            license: String::new(),
            alignment_score: 500,
            bit_score: 200.0,
            e_value: 1e-40,
            pct_id_1d,
            pct_id_3di: pct_id_1d,
            cov_query,
            cov_target: cov_query,
            query_span: cspan(1, 100),
            target_span: ModelAtomSpan1::from_raw_1based(1, 100).expect("1..=100"),
            aln_len: 100,
            matches_1d: u16::from(pct_id_1d),
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: "100M".to_owned(),
            tm_score: 0.85,
            superposed_rmsd_angstroms: Some(1.5),
            lddt: Some(0.85),
            fold_similarity_class: "same_fold".to_owned(),
        };

    let chains = vec![
        ParsedFastaChain {
            chain_id: 1,
            header: "Q1".to_owned(),
            raw_header: "Q1".to_owned(),
            residues: "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK"
                .bytes()
                .filter_map(Residue::from_ascii)
                .collect(),
            termini: pvault_core::types::SequenceTermini::default(),
        },
        ParsedFastaChain {
            chain_id: 2,
            header: "Q2".to_owned(),
            raw_header: "Q2".to_owned(),
            residues: "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPK"
                .bytes()
                .filter_map(Residue::from_ascii)
                .collect(),
            termini: pvault_core::types::SequenceTermini::default(),
        },
    ];
    let mut csr_chimeric =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_chimeric.push_chain_hits(vec![mk_hit(1, "1XYZ_A", 95, 95)]);
    csr_chimeric.push_chain_hits(vec![mk_hit(2, "1XYZ_B", 25, 30)]);
    let eval_chimeric = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &chains,
        &csr_chimeric,
        None,
    );
    assert_eq!(
        eval_chimeric.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown,
        "1XYZ with 95%/95% on Chain 1 but 25%/30% on Chain 2 must NOT be AlreadySolved"
    );

    // Adding 2XYZ (88%/88% on Chain 1, 85%/85% on Chain 2) must outrank 1XYZ and report AlreadySolved
    let mut csr_both =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_both.push_chain_hits(vec![
        mk_hit(1, "1XYZ_A", 95, 95),
        mk_hit(3, "2XYZ_A", 88, 88),
    ]);
    csr_both.push_chain_hits(vec![
        mk_hit(2, "1XYZ_B", 25, 30),
        mk_hit(4, "2XYZ_B", 85, 85),
    ]);
    let eval_both =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &csr_both, None);
    assert_eq!(
        eval_both.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    assert_eq!(eval_both.shared_pdb_assemblies[0].pdb_id, "2XYZ");
}

#[test]
fn batch4_operon_proximity_ignores_raw_seq_id() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    // Adjacent SeqIds (0 and 1) with distant RefSeq serials must NOT inflate operon_pair_count
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Fam1\n#=GS WP_012345678.1 DE TaxID=562\nWP_012345678.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Fam2\n#=GS WP_099999999.1 DE TaxID=562\nWP_099999999.1 {seq_b}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("operon_seqid.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);
    let fasta = format!(">Q1\n{seq_a}\n>Q2\n{seq_b}\n");
    let audit_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");
    assert_eq!(audit_rep.paired_species_count, 1);
    assert_eq!(
        audit_rep.operon_pair_count, 0,
        "audit_construct must not count distant RefSeq serials with adjacent SeqIds as operon-proximal"
    );
    let cf_rep = svc
        .synthesize_colabfold_with_viability(
            &fasta,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(16).expect("16"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold");
    assert_eq!(cf_rep.viability.paired_species_count, 1);
    assert_eq!(
        cf_rep.viability.operon_pair_count, 0,
        "synthesize_colabfold must not count distant RefSeq serials with adjacent SeqIds as operon-proximal"
    );
}
