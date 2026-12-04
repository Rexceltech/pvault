use super::{
    DEFAULT_MMCIF_REVISION_DATE, ExportAtomScope, ExportBFactorMode, ExportFormat,
    ExportProvenanceInfo, ExportSequenceMode, ExportTempFactorTrack, MmcifChainSliceSpec,
    MmcifTemplateExportSpec, MmcifTemplateMetadata, PdbExportSpec, StructureExportSpec,
    decode_hybrid36_i32, encode_hybrid36_i32_4, encode_hybrid36_u32_5, format_mmcif_template,
    format_mmcif_template_with_metadata, format_multichain_mmcif_template,
    format_multichain_mmcif_template_with_metadata, format_pdb_with_provenance,
    format_structure_export,
};
use crate::nerf::{AnchoredTorsionFrame, ChiMask, QuantizedAngle, synthesize_ideal_backbone};
use crate::pdb_ingest::{parse_mmcif_bytes, parse_pdb_bytes};
use crate::sidechain::{
    ca_placed_heavy_atom, dunbrack_modal_chis, reconstruct_residue_heavy_atoms,
    reconstruct_residue_heavy_backbone,
};
use pvault_core::types::{ExperimentalResolution, Residue};

fn sample_frame(seq: &[Residue]) -> AnchoredTorsionFrame {
    let angles: Vec<(f32, f32, f32)> = vec![(-1.05, -0.78, std::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(seq, &angles);
    AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("valid backbone frame")
}

#[test]
fn format_multichain_mmcif_emits_distinct_chains_and_continuous_serials() {
    let res_a = [Residue::M, Residue::A, Residue::G];
    let res_b = [Residue::V, Residue::L];
    let frame_a = sample_frame(&res_a);
    let frame_b = sample_frame(&res_b);
    let plddt_a = [95u8, 84, 71];
    let bfac_b = [0u8, 41];

    let cif = format_multichain_mmcif_template(
        "1abc",
        &[
            MmcifChainSliceSpec {
                chain_id: "A",
                accession: "1ABC_A",
                description: "Quaternary complex chain A",
                residues: &res_a,
                frame: &frame_a,
                span_start_1based: 1,
                temp_factors: ExportTempFactorTrack::PredictedPlddt {
                    per_residue: &plddt_a,
                    fallback_mean: Some(83),
                },
                active_ranges: &[],
            },
            MmcifChainSliceSpec {
                chain_id: "B",
                accession: "1ABC_B",
                description: "Quaternary complex chain B",
                residues: &res_b,
                frame: &frame_b,
                span_start_1based: 10,
                temp_factors: ExportTempFactorTrack::ExperimentalHalfBFactor {
                    per_residue: &bfac_b,
                    fallback_mean_ang_sq: Some(20.5),
                },
                active_ranges: &[],
            },
        ],
    )
    .expect("multichain mmCIF formatting succeeds");

    assert!(cif.contains("data_1abc\n"));
    assert!(cif.contains("1 1 MET n\n1 2 ALA n\n1 3 GLY n\n2 1 VAL n\n2 2 LEU n\n"));
    assert!(cif.contains("ATOM 1 N N . MET A 1 1 ?"));
    assert!(cif.contains("95.00 1 MET A N 1"));
    assert!(cif.contains("84.00 2 ALA A N 1"));
    assert!(cif.contains("71.00 3 GLY A N 1"));
    assert!(cif.contains("ATOM 15 N N . VAL B 2 1 ?"));
    assert!(cif.contains("0.00 10 VAL B N 1"));
    assert!(cif.contains("20.50 11 LEU B N 1"));
}

#[test]
fn format_multichain_mmcif_preserves_full_polymer_seq_and_coalesces_active_ranges() {
    let mut seq = Vec::with_capacity(200);
    let mut plddt = Vec::with_capacity(200);
    for idx in 0..200usize {
        seq.push(Residue::ALL[idx % 20]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bounded modulo 90 fits in u8"
        )]
        plddt.push(10 + ((idx % 90) as u8));
    }
    let frame = sample_frame(&seq);
    // Short 2-residue hit (10..=11 -> 0-based 9..11) + overlapping hits (50..=75 and 60..=120 -> 0-based 49..120)
    let active_ranges = [49..75, 9..11, 59..120];
    let cif = format_multichain_mmcif_template(
        "4xyz",
        &[MmcifChainSliceSpec {
            chain_id: "A",
            accession: "4XYZ_A",
            description: "Full polymer with disjoint and overlapping active slices",
            residues: &seq,
            frame: &frame,
            span_start_1based: 20,
            temp_factors: ExportTempFactorTrack::PredictedPlddt {
                per_residue: &plddt,
                fallback_mean: Some(80),
            },
            active_ranges: &active_ranges,
        }],
    )
    .expect("full-polymer active-range mmCIF formatting succeeds");

    let poly_rows: Vec<&str> = cif
        .lines()
        .skip_while(|l| *l != "_entity_poly_seq.hetero")
        .skip(1)
        .take_while(|l| *l != "#")
        .collect();
    assert_eq!(
        poly_rows.len(),
        200,
        "_entity_poly_seq must emit all 200 polymer residues"
    );
    assert!(poly_rows[0].starts_with("1 1 ") && poly_rows[0].ends_with(" n"));
    assert!(poly_rows[199].starts_with("1 200 ") && poly_rows[199].ends_with(" n"));

    let mut ca_label_seqs = Vec::new();
    let mut ca_auth_seqs = Vec::new();
    for line in cif.lines().filter(|l| l.starts_with("ATOM ")) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols[3] == "CA" {
            let label_seq: usize = cols[8].parse().expect("label_seq_id");
            let b_iso: f32 = cols[14].parse().expect("B_iso");
            let auth_seq: usize = cols[15].parse().expect("auth_seq_id");
            let idx0 = label_seq - 1;
            assert!(
                (b_iso - f32::from(plddt[idx0])).abs() < 1e-3,
                "B-factor at idx0={idx0} must read full-chain track ({} vs {b_iso})",
                plddt[idx0]
            );
            ca_label_seqs.push(label_seq);
            ca_auth_seqs.push(auth_seq);
        }
    }

    let mut expected_labels: Vec<usize> = (10..=11).chain(50..=120).collect();
    let expected_auths: Vec<usize> = expected_labels.iter().map(|&l| 19 + l).collect();
    assert_eq!(ca_label_seqs, expected_labels);
    assert_eq!(ca_auth_seqs, expected_auths);
    expected_labels.clear();
}

#[test]
fn all_20_amino_acid_pdb_export_roundtrips_chi_dihedrals_through_pdb_ingest() {
    let mut seq = Residue::ALL[..20].to_vec();
    seq.push(Residue::U);
    let mut frame = sample_frame(&seq);
    frame.chi_slab.clear();
    for (idx, &res) in seq.iter().enumerate() {
        let mask = ChiMask::for_residue(res);
        let expected_count = mask.count();
        frame.torsions[idx].packed_meta = frame.torsions[idx].packed_meta.with_chi_mask(mask);
        let modal = dunbrack_modal_chis(res);
        for &rad in modal.iter().take(expected_count) {
            frame.chi_slab.push(QuantizedAngle::from_radians(rad));
        }
    }

    let pdb = format_pdb_with_provenance(&PdbExportSpec {
        accession: "ALL20AA",
        description: "All 20 canonical heavy sidechains plus SEC",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        provenance: None,
    })
    .expect("format all-atom PDB");
    assert!(
        !pdb.contains(" SC "),
        "legacy SC pseudo-beads must never appear"
    );

    let parsed = parse_pdb_bytes(pdb.as_bytes(), Some("all20.pdb")).expect("reparse PDB");
    assert_eq!(parsed.len(), 1);
    let reparsed_frame = parsed[0].models[0]
        .to_anchored_torsion_frame()
        .expect("reparsed torsion frame");

    for (idx, &res) in seq.iter().enumerate() {
        let orig = frame.chi_angles(idx);
        let recov = reparsed_frame.chi_angles(idx);
        assert_eq!(
            orig.len(),
            recov.len(),
            "chi angle count mismatch for {res:?} at idx {idx}"
        );
        // All 20 canonical residues + SEC (`Residue::U`, 1 chi dihedral) roundtrip every `chi_1..chi_k`.
        for (chi_k, (a, b)) in orig.iter().zip(recov.iter()).enumerate() {
            let mut diff_deg = (a.to_radians() - b.to_radians()).to_degrees().abs();
            if diff_deg > 180.0 {
                diff_deg = (diff_deg - 360.0).abs();
            }
            assert!(
                diff_deg < 0.08,
                "chi_{} roundtrip drift for {res:?}: {diff_deg:.4} deg",
                chi_k + 1
            );
        }
    }
}

#[test]
fn format_structure_export_supports_scopes_threading_and_provenance() {
    let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
    let frame = sample_frame(&seq);
    let atoms = frame.reconstruct_full(&seq).expect("backbone");
    let entropies = [0.25_f32, 1.40, 2.15, 0.80];

    // Threading W onto native Gly(0), skipping gap at Phe(2) -> emits 3 residues (TRP, VAL, LYS)
    let out_cif = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::AllAtom,
        b_factor_mode: ExportBFactorMode::ShannonEntropy,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 1,
        end_1based: 4,
        include_provenance: true,
        accession: "AF-P04637-F1",
        title: "Threaded 'construct' export",
        chain_id: "B",
        coordinate_source: "p3d",
        domain_start_1based: 10,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: Some(&frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: Some(&entropies),
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: Some(b"WV-K"),
        target_label: Some("Construct_v1"),
        provenance: Some(ExportProvenanceInfo {
            source_name: "AlphaFold DB",
            release_version: "v4",
            source_url: "https://alphafold.ebi.ac.uk",
            license_spdx: "CC-BY-4.0",
            attribution: "EMBL-EBI",
            citation: "Jumper et al. 2021",
            merkle_root_sha256: Some("deadbeef"),
            biological_digest: None,
        }),
    });

    assert_eq!(out_cif.emitted_residue_count, 3);
    // TRP (14) + VAL (7) + LYS (9) = 30 heavy atoms
    assert_eq!(out_cif.emitted_atom_count, 30);
    assert!(
        out_cif
            .content
            .contains("1 1 TRP n\n1 2 VAL n\n1 3 LYS n\n")
    );
    assert!(out_cif.content.contains("ATOM 14 C CH2 . TRP B 1 1 ?"));
    assert!(
        out_cif
            .content
            .contains("_pvault_construct.threaded_target 'Construct_v1'")
    );
    assert!(
        out_cif
            .content
            .contains("_pvault_provenance.license_spdx 'CC-BY-4.0'")
    );
    assert!(!out_cif.content.contains(" SC "));

    // Verify CA trace PDB mode emits exactly 1 atom per residue
    let out_pdb = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Pdb,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::Lddt,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 2,
        end_1based: 4,
        include_provenance: true,
        accession: "1TUP_A",
        title: "CA slice",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: Some(&[0.95, 0.88, 0.72, 0.91]),
        global_lddt: Some(0.865),
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    assert_eq!(out_pdb.emitted_residue_count, 3);
    assert_eq!(out_pdb.emitted_atom_count, 3);
    assert!(out_pdb.content.contains("88.00"));
    assert!(out_pdb.content.contains("72.00"));
    assert!(out_pdb.content.contains("91.00"));
}

#[test]
fn test_format_multichain_mmcif_template_rejects_empty_chains_or_ranges() {
    assert!(format_multichain_mmcif_template("1abc", &[]).is_err());

    let seq = [Residue::A, Residue::C, Residue::D, Residue::E];
    let frame = sample_frame(&seq);

    let empty_r = 2..2;
    let oob_r = 10..20;
    for bad_ranges in [
        core::slice::from_ref(&empty_r),
        core::slice::from_ref(&oob_r),
    ] {
        let spec = MmcifChainSliceSpec {
            chain_id: "A",
            accession: "1ABC_A",
            description: "test",
            residues: &seq,
            frame: &frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::Unannotated,
            active_ranges: bad_ranges,
        };
        assert!(format_multichain_mmcif_template("1abc", &[spec]).is_err());
    }

    let mut empty_frame = frame.clone();
    empty_frame.torsions.clear();
    let empty_seq_spec = MmcifChainSliceSpec {
        chain_id: "A",
        accession: "1ABC_A",
        description: "empty",
        residues: &[],
        frame: &empty_frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        active_ranges: &[],
    };
    assert!(format_multichain_mmcif_template("1abc", &[empty_seq_spec]).is_err());
}

#[test]
fn hybrid36_pdb_numbering_bijection_and_reingest_roundtrip() {
    let w4_vectors: &[(i32, &[u8; 4])] = &[
        (-999, b"-999"),
        (0, b"   0"),
        (9_999, b"9999"),
        (10_000, b"A000"),
        (10_010, b"A00A"),
        (65_535, b"B6UN"),
        (1_223_055, b"ZZZZ"),
        (1_223_056, b"a000"),
        (2_436_111, b"zzzz"),
    ];
    for &(num, expected) in w4_vectors {
        let enc = encode_hybrid36_i32_4(num);
        assert_eq!(&enc, expected, "width-4 Hybrid-36 mismatch for {num}");
        assert_eq!(
            decode_hybrid36_i32(&enc),
            Some(num),
            "width-4 Hybrid-36 decode roundtrip failed for {num}"
        );
    }
    assert_eq!(&encode_hybrid36_i32_4(-1_500), b"-999");
    assert_eq!(&encode_hybrid36_i32_4(2_500_000), b"zzzz");

    let w5_vectors: &[(u32, &[u8; 5])] = &[
        (1, b"    1"),
        (99_999, b"99999"),
        (100_000, b"A0000"),
        (43_770_015, b"ZZZZZ"),
        (43_770_016, b"a0000"),
        (87_440_031, b"zzzzz"),
    ];
    for &(num, expected) in w5_vectors {
        let enc = encode_hybrid36_u32_5(num);
        assert_eq!(&enc, expected, "width-5 Hybrid-36 mismatch for {num}");
        assert_eq!(
            decode_hybrid36_i32(&enc),
            i32::try_from(num).ok(),
            "width-5 Hybrid-36 decode roundtrip failed for {num}"
        );
    }
    assert_eq!(&encode_hybrid36_u32_5(87_440_032), b"zzzzz");

    // Verify PDB export at resSeq >= 10,000 preserves <= 80-col lines and re-ingests losslessly
    let seq = [Residue::M, Residue::K, Residue::V, Residue::L];
    let frame = sample_frame(&seq);
    let pdb = format_pdb_with_provenance(&PdbExportSpec {
        accession: "TITIN_SEG",
        description: "Titin high residue span",
        residues: &seq,
        frame: &frame,
        span_start_1based: 10_005,
        temp_factors: ExportTempFactorTrack::Unannotated,
        provenance: None,
    })
    .expect("format Hybrid-36 PDB");
    for line in pdb.lines() {
        assert!(
            line.len() <= 80,
            "PDB line exceeded 80 columns ({}): {line}",
            line.len()
        );
    }
    assert!(pdb.contains("A005"), "expected Hybrid-36 resSeq A005");
    assert!(pdb.contains("A008"), "expected Hybrid-36 resSeq A008");

    let reparsed = parse_pdb_bytes(pdb.as_bytes(), Some("titin.pdb")).expect("reparse PDB");
    assert_eq!(reparsed.len(), 1);
    assert_eq!(reparsed[0].models[0].residues.len(), 4);
}

#[test]
fn threaded_construct_overhang_sliced_polymer_parity_and_break_annotations() {
    let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
    let frame = sample_frame(&seq);
    let atoms = frame.reconstruct_full(&seq).expect("backbone");
    let lddt = [0.95_f32, 0.88, 0.72, 0.91];

    // (a) Shorter target_aligned_ascii ("WV" on 4-aa template) skips trailing overhang (F, K)
    let overhang_cif = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::HeavyBackbone,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 1,
        end_1based: 4,
        include_provenance: false,
        accession: "OVH_TEST",
        title: "Overhang skip",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: Some(b"WV"),
        target_label: Some("ShortTarget"),
        provenance: None,
    });
    assert_eq!(overhang_cif.emitted_residue_count, 2);
    assert!(overhang_cif.content.contains("1 1 TRP n\n1 2 VAL n\n"));
    assert!(!overhang_cif.content.contains("PHE"));
    assert!(!overhang_cif.content.contains("LYS"));

    // (b) Sliced Native export (2..=4) retains full 4-aa _entity_poly_seq and label_seq_id = 2, 3, 4
    let sliced_native_cif = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::Lddt,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 2,
        end_1based: 4,
        include_provenance: true,
        accession: "NAT_SLICE",
        title: "Native sliced export",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 21,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: Some(&lddt),
        global_lddt: Some(0.865),
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    assert_eq!(sliced_native_cif.emitted_residue_count, 3);
    assert!(
        sliced_native_cif
            .content
            .contains("1 1 GLY n\n1 2 VAL n\n1 3 PHE n\n1 4 LYS n\n")
    );
    assert!(
        sliced_native_cif
            .content
            .contains("ATOM 1 C CA . VAL A 1 2 ?")
    );
    assert!(
        sliced_native_cif
            .content
            .contains("ATOM 3 C CA . LYS A 1 4 ?")
    );
    assert!(sliced_native_cif.content.contains("1 1 A 2 VAL 1 88.00\n"));
    assert!(sliced_native_cif.content.contains("3 1 A 4 LYS 1 91.00\n"));
}

#[test]
fn threaded_construct_sliced_polymer_parity_and_break_annotations() {
    let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
    let frame = sample_frame(&seq);
    let atoms = frame.reconstruct_full(&seq).expect("backbone");
    let lddt = [0.95_f32, 0.88, 0.72, 0.91];

    // Sliced ThreadedConstruct (2..=4 on "WV-K") retains full 3-aa construct _entity_poly_seq
    // (1 TRP, 2 VAL, 3 LYS), emits label_seq_id = 2 (VAL) and 3 (LYS), and annotates the
    // unclosed spatial gap across deleted PHE(idx0=2)!
    let sliced_threaded_cif = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::Lddt,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 2,
        end_1based: 4,
        include_provenance: true,
        accession: "THR_SLICE",
        title: "Threaded sliced export",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 10,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: Some(&lddt),
        global_lddt: Some(0.865),
        target_aligned_ascii: Some(b"WV-K"),
        target_label: Some("Construct_Gap"),
        provenance: None,
    });
    assert_eq!(sliced_threaded_cif.emitted_residue_count, 2);
    assert!(
        sliced_threaded_cif
            .content
            .contains("1 1 TRP n\n1 2 VAL n\n1 3 LYS n\n")
    );
    assert!(
        sliced_threaded_cif
            .content
            .contains("ATOM 1 C CA . VAL A 1 2 ?")
    );
    assert!(
        sliced_threaded_cif
            .content
            .contains("ATOM 2 C CA . LYS A 1 3 ?")
    );
    assert!(
        sliced_threaded_cif
            .content
            .contains("1 1 A 2 VAL 1 88.00\n")
    );
    assert!(
        sliced_threaded_cif
            .content
            .contains("2 1 A 3 LYS 1 91.00\n")
    );
    assert!(
        sliced_threaded_cif
            .content
            .contains("_pvault_construct.unclosed_backbone_breaks 'VAL11->LYS13:")
    );

    let sliced_threaded_pdb = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Pdb,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 2,
        end_1based: 4,
        include_provenance: true,
        accession: "THR_SLICE",
        title: "Threaded sliced PDB",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 10,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: Some(b"WV-K"),
        target_label: Some("Construct_Gap"),
        provenance: None,
    });
    assert!(sliced_threaded_pdb.content.contains("REMARK 465"));
    assert!(
        sliced_threaded_pdb
            .content
            .contains("REMARK 300 UNCLOSED_BACKBONE_BREAKS: 1")
    );
}

#[test]
fn test_export_advances_resseq_across_polymer_gap_runs_and_empty_threaded_target() {
    use crate::nerf::synthesize_ideal_backbone;
    use pvault_core::types::PolymerGapRun;
    use std::f32::consts::PI;

    let seq = vec![Residue::A; 10];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    for at in &mut atoms[6..] {
        for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
            pt[0] += 18.0;
        }
    }
    let gaps = [PolymerGapRun {
        atom_idx: 6,
        missing_residues: 12,
    }];
    let frame =
        AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms, None, &gaps).expect("frame");

    let pdb_prov = format_pdb_with_provenance(&PdbExportSpec {
        accession: "GAP_EXP",
        description: "Gap export test",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        provenance: None,
    })
    .expect("format_pdb");
    assert!(pdb_prov.contains("ALA A   6 "));
    assert!(pdb_prov.contains("ALA A  19 "));
    assert!(!pdb_prov.contains("ALA A   7 "));

    let native_cif = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 1,
        end_1based: 10,
        include_provenance: false,
        accession: "GAP_EXP",
        title: "Gap mmCIF",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: Some(&frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    assert!(native_cif.content.contains("1 6 ALA n\n1 19 ALA n\n"));
    assert!(native_cif.content.contains("ALA A 1 19 ?"));

    // [MEDIUM-8]: empty target_aligned_ascii = Some(b"") in ThreadedConstruct must emit 0 residues
    let empty_threaded = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Pdb,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 1,
        end_1based: 10,
        include_provenance: false,
        accession: "EMPTY_THR",
        title: "Empty target",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: Some(&frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: Some(b""),
        target_label: Some("Empty"),
        provenance: None,
    });
    assert_eq!(empty_threaded.emitted_residue_count, 0);
    assert_eq!(empty_threaded.emitted_atom_count, 0);
}

fn export_spec_for_parity<'a>(
    format: ExportFormat,
    atom_scope: ExportAtomScope,
    sequence_mode: ExportSequenceMode,
    native_residues: &'a [Residue],
    backbone_atoms: &'a [crate::nerf::BackboneResidueAtoms],
    chi_frame: Option<&'a AnchoredTorsionFrame>,
    target_aligned_ascii: Option<&'a [u8]>,
) -> StructureExportSpec<'a> {
    StructureExportSpec {
        format,
        atom_scope,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode,
        start_1based: 1,
        end_1based: native_residues.len(),
        include_provenance: false,
        accession: "FASTPATH_TEST",
        title: "Fastpath parity",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 5,
        native_residues,
        backbone_atoms,
        chi_frame,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii,
        target_label: Some("T1"),
        provenance: None,
    }
}

#[test]
fn catrace_and_heavy_backbone_atoms_match_full_reconstruction_bit_identically() {
    let native = [
        Residue::G,
        Residue::P,
        Residue::W,
        Residue::A,
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::O,
        Residue::X,
        Residue::K,
    ];
    let frame = sample_frame(&native);
    let mut atoms = frame.reconstruct_full(&native).expect("backbone");
    // Collapse native Gly(0) CB onto CA so threading a non-Gly exercises resolve_non_gly_cb.
    atoms[0].cb = atoms[0].ca;

    let mut chi_buf = [0.0_f32; 4];
    for (idx0, &active_res) in native.iter().enumerate() {
        let col_u16 = u16::try_from(idx0).expect("u16");
        let q_slice = frame.chi_angles(idx0);
        let cnt = q_slice.len().min(4);
        for (dst, q) in chi_buf.iter_mut().zip(q_slice.iter().take(cnt)) {
            *dst = q.to_radians();
        }
        let chis_opt = (cnt > 0).then_some(&chi_buf[..cnt]);
        let full = reconstruct_residue_heavy_atoms(active_res, col_u16, &atoms[idx0], chis_opt);
        let full_slice = full.atom_slice();

        let ca_fast = ca_placed_heavy_atom(col_u16, atoms[idx0].ca);
        assert_eq!(ca_fast, full_slice[1], "CaTrace mismatch at {idx0}");

        let hb_fast = reconstruct_residue_heavy_backbone(active_res, col_u16, &atoms[idx0]);
        let expected_cap = if active_res == Residue::G { 4 } else { 5 };
        assert_eq!(
            hb_fast.atom_slice(),
            &full_slice[..full_slice.len().min(expected_cap)],
            "HeavyBackbone mismatch at {idx0} ({active_res:?})"
        );
    }
}

fn export_atom_tail(fmt: ExportFormat, line: &str) -> &str {
    match fmt {
        ExportFormat::Pdb => &line[12..],
        ExportFormat::Mmcif => line
            .split_once(' ')
            .and_then(|(_, rest)| rest.split_once(' '))
            .map_or(line, |(_, tail)| tail),
    }
}

fn export_is_ca_line(fmt: ExportFormat, line: &str) -> bool {
    match fmt {
        ExportFormat::Pdb => &line[12..16] == " CA ",
        ExportFormat::Mmcif => line.split_whitespace().nth(3) == Some("CA"),
    }
}

fn export_is_hb_line(fmt: ExportFormat, line: &str) -> bool {
    match fmt {
        ExportFormat::Pdb => {
            matches!(&line[12..16], " N  " | " CA " | " C  " | " O  " | " CB ")
        }
        ExportFormat::Mmcif => line
            .split_whitespace()
            .nth(3)
            .is_some_and(|a| matches!(a, "N" | "CA" | "C" | "O" | "CB")),
    }
}

#[test]
fn gapped_pdb_and_mmcif_exports_match_across_scopes_and_threading() {
    let native = [
        Residue::G,
        Residue::P,
        Residue::W,
        Residue::A,
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::O,
        Residue::X,
        Residue::K,
    ];
    let mut frame = sample_frame(&native);
    // Inject an internal polymer gap so polymer_offset_0based(idx0) != idx0 is verified on all scopes.
    frame.gap_runs.push(pvault_core::types::PolymerGapRun {
        atom_idx: 3,
        missing_residues: 9,
    });
    let mut atoms = frame.reconstruct_full(&native).expect("backbone");
    atoms[0].cb = atoms[0].ca;
    let target = b"WPGA-ZXOKR";

    for fmt in [ExportFormat::Pdb, ExportFormat::Mmcif] {
        for seq_mode in [
            ExportSequenceMode::Native,
            ExportSequenceMode::ThreadedConstruct,
        ] {
            let ca_out = format_structure_export(&export_spec_for_parity(
                fmt,
                ExportAtomScope::CaTrace,
                seq_mode,
                &native,
                &atoms,
                Some(&frame),
                Some(target),
            ));
            let hb_out = format_structure_export(&export_spec_for_parity(
                fmt,
                ExportAtomScope::HeavyBackbone,
                seq_mode,
                &native,
                &atoms,
                Some(&frame),
                Some(target),
            ));
            let all_out = format_structure_export(&export_spec_for_parity(
                fmt,
                ExportAtomScope::AllAtom,
                seq_mode,
                &native,
                &atoms,
                Some(&frame),
                Some(target),
            ));

            assert_eq!(ca_out.emitted_residue_count, all_out.emitted_residue_count);
            assert_eq!(hb_out.emitted_residue_count, all_out.emitted_residue_count);

            let ca_tails: Vec<&str> = ca_out
                .content
                .lines()
                .filter(|l| l.starts_with("ATOM") && export_is_ca_line(fmt, l))
                .map(|l| export_atom_tail(fmt, l))
                .collect();
            let all_ca_tails: Vec<&str> = all_out
                .content
                .lines()
                .filter(|l| l.starts_with("ATOM") && export_is_ca_line(fmt, l))
                .map(|l| export_atom_tail(fmt, l))
                .collect();
            assert_eq!(ca_tails, all_ca_tails);

            let hb_tails: Vec<&str> = hb_out
                .content
                .lines()
                .filter(|l| l.starts_with("ATOM"))
                .map(|l| export_atom_tail(fmt, l))
                .collect();
            let all_hb_tails: Vec<&str> = all_out
                .content
                .lines()
                .filter(|l| l.starts_with("ATOM") && export_is_hb_line(fmt, l))
                .map(|l| export_atom_tail(fmt, l))
                .collect();
            assert_eq!(hb_tails, all_hb_tails);
        }
    }
}

#[test]
fn export_filters_default_unmodeled_chi_sentinel_to_dunbrack_modal_rotamers() {
    let seq = [Residue::K, Residue::R, Residue::E, Residue::Q];
    let angles = [(-1.05, -0.78, std::f32::consts::PI); 4];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    // `from_cartesian(..., None)` fills `chi_slab` with `DEFAULT_UNMODELED_CHI_Q` (+60 deg)
    let sentinel_frame =
        AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("sentinel frame");
    let recon_atoms = sentinel_frame.reconstruct_full(&seq).expect("reconstruct");

    let exported_with_sentinel = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Pdb,
        atom_scope: ExportAtomScope::AllAtom,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 1,
        end_1based: seq.len(),
        include_provenance: false,
        accession: "SENTINEL_TEST",
        title: "Sentinel fallback test",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &recon_atoms,
        chi_frame: Some(&sentinel_frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    let exported_modal = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Pdb,
        atom_scope: ExportAtomScope::AllAtom,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 1,
        end_1based: seq.len(),
        include_provenance: false,
        accession: "SENTINEL_TEST",
        title: "Sentinel fallback test",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &recon_atoms,
        chi_frame: None,
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    assert_eq!(
        exported_with_sentinel.content, exported_modal.content,
        "format_structure_export must fall back to Dunbrack modal rotamers for DEFAULT_UNMODELED_CHI_Q"
    );

    // Also verify `format_pdb_with_provenance` produces identical coordinates to modal fallback
    let prov_pdb = format_pdb_with_provenance(&PdbExportSpec {
        accession: "SENTINEL_TEST",
        description: "Sentinel provenance test",
        residues: &seq,
        frame: &sentinel_frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        provenance: None,
    })
    .expect("format_pdb_with_provenance");
    let prov_atoms: Vec<&str> = prov_pdb
        .lines()
        .filter(|l| l.starts_with("ATOM  "))
        .map(|l| &l[12..54])
        .collect();
    let modal_atoms: Vec<&str> = exported_modal
        .content
        .lines()
        .filter(|l| l.starts_with("ATOM  "))
        .map(|l| &l[12..54])
        .collect();
    assert_eq!(
        prov_atoms, modal_atoms,
        "format_pdb_with_provenance must match Dunbrack modal fallback for DEFAULT_UNMODELED_CHI_Q"
    );
}

/// Minimal STAR / `PDBx` mmCIF tokenizer simulating `Bio.PDB.MMCIF2Dict` (scalars, `loop_` tables,
/// single-quoted strings, and `;...;` multiline text fields) for `AlphaFold2` `mmcif_parsing.py`
/// compliance verification.
fn parse_mmcif_dict_for_test(cif: &str) -> std::collections::HashMap<String, Vec<String>> {
    use std::collections::HashMap;

    let mut tokens: Vec<String> = Vec::new();
    let lines: Vec<&str> = cif.lines().collect();
    let mut line_idx = 0usize;
    while line_idx < lines.len() {
        let line = lines[line_idx];
        if let Some(rest) = line.strip_prefix(';') {
            let mut block = String::from(rest);
            line_idx += 1;
            while line_idx < lines.len() {
                if lines[line_idx].starts_with(';') {
                    break;
                }
                block.push('\n');
                block.push_str(lines[line_idx]);
                line_idx += 1;
            }
            tokens.push(block);
            line_idx += 1;
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] == b'#' {
                break;
            }
            if bytes[i] == b'\'' || bytes[i] == b'"' {
                let quote = bytes[i];
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                tokens.push(line[start..i].to_owned());
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                tokens.push(line[start..i].to_owned());
            }
        }
        line_idx += 1;
    }

    let mut dict: HashMap<String, Vec<String>> = HashMap::new();
    let mut pos = 0usize;
    while pos < tokens.len() {
        let tok = &tokens[pos];
        if tok.starts_with("data_") {
            pos += 1;
        } else if tok == "loop_" {
            pos += 1;
            let mut cols = Vec::new();
            while pos < tokens.len() && tokens[pos].starts_with('_') {
                cols.push(tokens[pos].clone());
                dict.entry(tokens[pos].clone()).or_default();
                pos += 1;
            }
            assert!(!cols.is_empty(), "empty loop_ header in mmCIF");
            let mut row_count = 0usize;
            while pos < tokens.len()
                && tokens[pos] != "loop_"
                && !tokens[pos].starts_with('_')
                && !tokens[pos].starts_with("data_")
            {
                for col in &cols {
                    assert!(pos < tokens.len(), "truncated loop_ row for {col}");
                    dict.entry(col.clone())
                        .or_default()
                        .push(tokens[pos].clone());
                    pos += 1;
                }
                row_count += 1;
            }
            assert!(row_count > 0, "empty loop_ body for {cols:?}");
        } else if tok.starts_with('_') {
            let key = tok.clone();
            assert!(pos + 1 < tokens.len(), "missing value for scalar tag {key}");
            dict.entry(key).or_default().push(tokens[pos + 1].clone());
            pos += 2;
        } else {
            panic!("unexpected stray mmCIF token: {tok}");
        }
    }
    dict
}

fn verify_af2_header_and_chem_comp<'a>(
    dict: &'a std::collections::HashMap<String, Vec<String>>,
    expected_date: &str,
    expected_resolution: Option<&str>,
) -> std::collections::HashMap<&'a str, &'a str> {
    assert_eq!(
        dict.get("_pdbx_audit_revision_history.ordinal"),
        Some(&vec!["1".to_owned()])
    );
    let rev_dates = dict
        .get("_pdbx_audit_revision_history.revision_date")
        .expect("_pdbx_audit_revision_history.revision_date required by AF2");
    assert_eq!(rev_dates, &vec![expected_date.to_owned()]);
    let res_vals = dict
        .get("_refine.ls_d_res_high")
        .expect("_refine.ls_d_res_high required");
    assert_eq!(
        res_vals,
        &vec![expected_resolution.unwrap_or("?").to_owned()]
    );

    let cc_ids = dict.get("_chem_comp.id").expect("_chem_comp.id required");
    let cc_types = dict
        .get("_chem_comp.type")
        .expect("_chem_comp.type required");
    assert_eq!(cc_ids.len(), cc_types.len());
    let mut chem_comps = std::collections::HashMap::new();
    for (id, ty) in cc_ids.iter().zip(cc_types.iter()) {
        assert!(
            chem_comps.insert(id.as_str(), ty.as_str()).is_none(),
            "duplicate _chem_comp.id '{id}'"
        );
        let expected_ty = if id == "GLY" {
            "peptide linking"
        } else {
            "L-peptide linking"
        };
        assert_eq!(ty, expected_ty);
    }
    chem_comps
}

struct Af2EntityMaps<'a> {
    asym_to_entity: std::collections::HashMap<&'a str, &'a str>,
    poly_lookup: std::collections::HashMap<(&'a str, &'a str), &'a str>,
}

fn verify_af2_entities_and_poly_seq<'a>(
    dict: &'a std::collections::HashMap<String, Vec<String>>,
    chem_comps: &std::collections::HashMap<&str, &str>,
    expected_chains: &[(&str, &str)],
) -> Af2EntityMaps<'a> {
    let entity_ids = dict.get("_entity.id").expect("_entity.id required");
    let entity_types = dict.get("_entity.type").expect("_entity.type required");
    assert_eq!(entity_ids.len(), expected_chains.len());
    assert!(entity_types.iter().all(|t| t == "polymer"));

    let ep_eids = dict
        .get("_entity_poly.entity_id")
        .expect("_entity_poly.entity_id");
    let ep_types = dict.get("_entity_poly.type").expect("_entity_poly.type");
    let ep_strands = dict
        .get("_entity_poly.pdbx_strand_id")
        .expect("_entity_poly.pdbx_strand_id");
    let ep_seqs = dict
        .get("_entity_poly.pdbx_seq_one_letter_code_can")
        .expect("_entity_poly.pdbx_seq_one_letter_code_can");
    assert_eq!(ep_eids.len(), expected_chains.len());
    for (idx, &(exp_cid, exp_seq)) in expected_chains.iter().enumerate() {
        assert_eq!(ep_eids[idx], (idx + 1).to_string());
        assert_eq!(ep_types[idx], "polypeptide(L)");
        assert_eq!(ep_strands[idx], exp_cid);
        let unwrapped: String = ep_seqs[idx].chars().filter(|&c| c != '\n').collect();
        assert_eq!(unwrapped, exp_seq);
    }

    let asym_ids = dict.get("_struct_asym.id").expect("_struct_asym.id");
    let asym_eids = dict
        .get("_struct_asym.entity_id")
        .expect("_struct_asym.entity_id");
    assert_eq!(asym_ids.len(), expected_chains.len());
    let mut asym_to_entity = std::collections::HashMap::new();
    for (idx, &(exp_cid, _)) in expected_chains.iter().enumerate() {
        assert_eq!(asym_ids[idx], exp_cid);
        assert_eq!(asym_eids[idx], (idx + 1).to_string());
        assert!(
            asym_to_entity
                .insert(asym_ids[idx].as_str(), asym_eids[idx].as_str())
                .is_none()
        );
    }

    let eps_eids = dict
        .get("_entity_poly_seq.entity_id")
        .expect("_entity_poly_seq.entity_id");
    let eps_nums = dict
        .get("_entity_poly_seq.num")
        .expect("_entity_poly_seq.num");
    let eps_mons = dict
        .get("_entity_poly_seq.mon_id")
        .expect("_entity_poly_seq.mon_id");
    let eps_hets = dict
        .get("_entity_poly_seq.hetero")
        .expect("_entity_poly_seq.hetero");
    assert!(eps_hets.iter().all(|h| h == "n"));

    let mut poly_lookup = std::collections::HashMap::new();
    let mut seen_mons = std::collections::HashSet::new();
    for i in 0..eps_eids.len() {
        let mon = eps_mons[i].as_str();
        let cc_type = chem_comps
            .get(mon)
            .unwrap_or_else(|| panic!("AF2 KeyError: mon_id '{mon}' missing from _chem_comp"));
        assert!(cc_type.contains("peptide"));
        seen_mons.insert(mon);
        poly_lookup.insert((eps_eids[i].as_str(), eps_nums[i].as_str()), mon);
    }
    assert_eq!(seen_mons.len(), chem_comps.len());
    Af2EntityMaps {
        asym_to_entity,
        poly_lookup,
    }
}

/// Validates every invariant required by `AlphaFold2` / `ColabFold`
/// `alphafold/data/mmcif_parsing.py` (`_get_header`, `_get_protein_chains`, `_struct_asym`,
/// `_entity`, `_entity_poly`, `_entity_poly_seq`, and `_atom_site` bijection).
fn assert_af2_mmcif_parsing_compliance(
    cif: &str,
    expected_date: &str,
    expected_resolution: Option<&str>,
    expected_chains: &[(&str, &str)],
) {
    let dict = parse_mmcif_dict_for_test(cif);
    let chem_comps = verify_af2_header_and_chem_comp(&dict, expected_date, expected_resolution);
    let maps = verify_af2_entities_and_poly_seq(&dict, &chem_comps, expected_chains);
    let asym_to_entity = maps.asym_to_entity;
    let poly_lookup = maps.poly_lookup;

    let atom_label_asym = dict
        .get("_atom_site.label_asym_id")
        .expect("_atom_site.label_asym_id");
    let atom_auth_asym = dict
        .get("_atom_site.auth_asym_id")
        .expect("_atom_site.auth_asym_id");
    let atom_entity = dict
        .get("_atom_site.label_entity_id")
        .expect("_atom_site.label_entity_id");
    let atom_label_seq = dict
        .get("_atom_site.label_seq_id")
        .expect("_atom_site.label_seq_id");
    let atom_label_comp = dict
        .get("_atom_site.label_comp_id")
        .expect("_atom_site.label_comp_id");
    let atom_auth_comp = dict
        .get("_atom_site.auth_comp_id")
        .expect("_atom_site.auth_comp_id");
    let atom_ins = dict
        .get("_atom_site.pdbx_PDB_ins_code")
        .expect("_atom_site.pdbx_PDB_ins_code");
    let atom_model = dict
        .get("_atom_site.pdbx_PDB_model_num")
        .expect("_atom_site.pdbx_PDB_model_num");
    assert!(!atom_label_asym.is_empty());
    for i in 0..atom_label_asym.len() {
        assert_eq!(atom_label_asym[i], atom_auth_asym[i]);
        assert_eq!(
            asym_to_entity.get(atom_label_asym[i].as_str()).copied(),
            Some(atom_entity[i].as_str())
        );
        assert_eq!(
            poly_lookup
                .get(&(atom_entity[i].as_str(), atom_label_seq[i].as_str()))
                .copied(),
            Some(atom_label_comp[i].as_str())
        );
        assert_eq!(atom_label_comp[i], atom_auth_comp[i]);
        assert_eq!(atom_ins[i], "?");
        assert_eq!(atom_model[i], "1");
    }
}

#[test]
fn af2_mmcif_compliance_single_chain_resolution_and_long_wrap() {
    let seq_single = [Residue::M, Residue::Q, Residue::I, Residue::F, Residue::V];
    let frame_single = sample_frame(&seq_single);
    let cif_res = format_mmcif_template_with_metadata(
        &MmcifTemplateExportSpec {
            template_id: "1ubq",
            chain_id: "A",
            accession: "1UBQ_A",
            description: "Ubiquitin 'crystal' structure\nline2",
            residues: &seq_single,
            frame: &frame_single,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::Unannotated,
        },
        MmcifTemplateMetadata {
            resolution: ExperimentalResolution::from_hundredths(180),
            revision_date: Some("2024-02-29"),
        },
    )
    .expect("single-chain AF2 mmCIF");
    assert_af2_mmcif_parsing_compliance(&cif_res, "2024-02-29", Some("1.80"), &[("A", "MQIFV")]);

    let parsed_single = parse_mmcif_bytes(cif_res.as_bytes(), Some("1ubq.cif"))
        .expect("pvault parse_mmcif_bytes roundtrip");
    assert_eq!(parsed_single.len(), 1);
    assert_eq!(
        parsed_single[0].resolution,
        ExperimentalResolution::from_hundredths(180)
    );
    assert_eq!(parsed_single[0].models[0].residues, seq_single);

    // Long chain (> 80 aa -> 165 aa) exercises 80-col `;...;` multiline wrapping + round-trip
    let long_seq: Vec<Residue> = (0..165).map(|i| Residue::ALL[i % 20]).collect();
    let long_expected_1letter: String = long_seq.iter().map(|r| r.to_char()).collect();
    let long_frame = sample_frame(&long_seq);
    let cif_long = format_mmcif_template(&MmcifTemplateExportSpec {
        template_id: "3lng",
        chain_id: "A",
        accession: "3LNG_A",
        description: "Long chain multiline wrap test",
        residues: &long_seq,
        frame: &long_frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
    })
    .expect("long chain mmCIF");
    assert!(
        cif_long.contains("\n;"),
        ">80 aa sequence must wrap in STAR ;...; multiline block"
    );
    assert_af2_mmcif_parsing_compliance(
        &cif_long,
        DEFAULT_MMCIF_REVISION_DATE,
        None,
        &[("A", &long_expected_1letter)],
    );
    let parsed_long = parse_mmcif_bytes(cif_long.as_bytes(), Some("3lng.cif"))
        .expect("round-trip long multiline mmCIF");
    assert_eq!(parsed_long.len(), 1);
    assert_eq!(parsed_long[0].full_chain_len, 165);
    assert_eq!(parsed_long[0].models[0].residues.len(), 165);
}

#[test]
fn af2_mmcif_compliance_multichain_nonstandard_residues_and_date_fallbacks() {
    let seq_a = [
        Residue::G,
        Residue::A,
        Residue::X,
        Residue::U,
        Residue::O,
        Residue::B,
        Residue::Z,
        Residue::J,
    ];
    let seq_b = [Residue::M, Residue::K, Residue::G, Residue::W];
    let frame_a = sample_frame(&seq_a);
    let frame_b = sample_frame(&seq_b);

    for bad_date in [
        None,
        Some(""),
        Some("2023-02-29"),
        Some("2024-13-01"),
        Some("1899-12-31"),
        Some("2024-01-01; DROP"),
    ] {
        let cif_multi = format_multichain_mmcif_template_with_metadata(
            "2xyz",
            &[
                MmcifChainSliceSpec {
                    chain_id: "A",
                    accession: "2XYZ_A",
                    description: "Non-standard residue polymer",
                    residues: &seq_a,
                    frame: &frame_a,
                    span_start_1based: 1,
                    temp_factors: ExportTempFactorTrack::Unannotated,
                    active_ranges: &[],
                },
                MmcifChainSliceSpec {
                    chain_id: "b",
                    accession: "2XYZ_b",
                    description: "Lowercase chain b",
                    residues: &seq_b,
                    frame: &frame_b,
                    span_start_1based: 5,
                    temp_factors: ExportTempFactorTrack::Unannotated,
                    active_ranges: &[],
                },
            ],
            MmcifTemplateMetadata {
                resolution: None,
                revision_date: bad_date,
            },
        )
        .expect("multi-chain AF2 mmCIF");
        assert_af2_mmcif_parsing_compliance(
            &cif_multi,
            DEFAULT_MMCIF_REVISION_DATE,
            None,
            &[("A", "GAXUOBZJ"), ("b", "MKGW")],
        );
    }
}

#[test]
fn format_multichain_mmcif_rejects_duplicate_sanitized_chain_ids() {
    let seq = [Residue::A, Residue::C, Residue::D];
    let frame = sample_frame(&seq);
    let spec_1 = MmcifChainSliceSpec {
        chain_id: "A",
        accession: "1DUP_A",
        description: "First A",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        active_ranges: &[],
    };
    let spec_2 = MmcifChainSliceSpec {
        chain_id: " A! ", // sanitizes to "A" -> collides with spec_1
        accession: "1DUP_A2",
        description: "Duplicate A",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
        active_ranges: &[],
    };
    let err = format_multichain_mmcif_template("1dup", &[spec_1, spec_2])
        .expect_err("duplicate sanitized chain_id must fail closed");
    assert!(
        err.to_string()
            .contains("Duplicate sanitized mmCIF chain_id")
    );
}

#[test]
fn format_structure_export_mmcif_emits_af2_tables_and_handles_empty_threaded_construct() {
    let seq = [Residue::M, Residue::G, Residue::W, Residue::X];
    let frame = sample_frame(&seq);
    let atoms = frame.reconstruct_full(&seq).expect("backbone");

    let out = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::HeavyBackbone,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::Native,
        start_1based: 1,
        end_1based: seq.len(),
        include_provenance: false,
        accession: "1TST_A",
        title: "AF2 unified export check",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: Some(&frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: None,
        target_label: None,
        provenance: None,
    });
    assert_af2_mmcif_parsing_compliance(
        &out.content,
        DEFAULT_MMCIF_REVISION_DATE,
        None,
        &[("A", "MGWX")],
    );

    // Empty threaded mmCIF must omit empty _chem_comp loop_ and emit `?` for canonical sequence
    let empty_thr = format_structure_export(&StructureExportSpec {
        format: ExportFormat::Mmcif,
        atom_scope: ExportAtomScope::CaTrace,
        b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
        sequence_mode: ExportSequenceMode::ThreadedConstruct,
        start_1based: 1,
        end_1based: seq.len(),
        include_provenance: false,
        accession: "EMPTY_CIF",
        title: "Empty threaded mmCIF",
        chain_id: "A",
        coordinate_source: "p3d",
        domain_start_1based: 1,
        native_residues: &seq,
        backbone_atoms: &atoms,
        chi_frame: Some(&frame),
        temp_factors: ExportTempFactorTrack::Unannotated,
        shannon_entropies: None,
        per_residue_lddt: None,
        global_lddt: None,
        target_aligned_ascii: Some(b"----"),
        target_label: None,
        provenance: None,
    });
    assert_eq!(empty_thr.emitted_residue_count, 0);
    assert!(!empty_thr.content.contains("_chem_comp.id"));
    assert!(empty_thr.content.contains("1 'polypeptide(L)' A ?\n"));
}

#[test]
fn format_mmcif_template_roundtrips_all_20_canonical_and_sec_modeled_sidechains() {
    let mut seq = Residue::ALL[..20].to_vec();
    seq.push(Residue::U);
    let deg = core::f32::consts::PI / 180.0;
    let angles = vec![(-62.0 * deg, 145.0 * deg, core::f32::consts::PI); seq.len()];
    let bb = synthesize_ideal_backbone(&seq, &angles);

    // Distinct non-modal authentic chi dihedrals (including +60.0 deg gauche+ on Cys/SEC and Pro Cg-exo).
    let mut chis_per_res = Vec::with_capacity(seq.len());
    for &res in &seq {
        let chis = match res {
            Residue::P => [-25.4 * deg, 34.4 * deg, f32::NAN, f32::NAN],
            Residue::C | Residue::U => [60.0 * deg, f32::NAN, f32::NAN, f32::NAN],
            _ => [65.0 * deg, -85.0 * deg, 115.0 * deg, -135.0 * deg],
        };
        chis_per_res.push(chis);
    }
    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &bb, Some(&chis_per_res))
        .expect("modeled frame");

    let cif = format_mmcif_template(&MmcifTemplateExportSpec {
        template_id: "9all",
        chain_id: "A",
        accession: "9ALL_A",
        description: "All 20 canonical + SEC modeled sidechain template",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
    })
    .expect("format modeled mmCIF template");

    let expected_1letter: String = seq.iter().map(|r| r.to_char()).collect();
    assert_af2_mmcif_parsing_compliance(
        &cif,
        DEFAULT_MMCIF_REVISION_DATE,
        None,
        &[("A", &expected_1letter)],
    );
    assert!(
        cif.contains(" SE SE . SEC A 1 21 ?"),
        "SEC residue must emit SE heavy atom with element SE"
    );

    // Verify exact heavy-atom count across all 20 canonical AAs (167) + SEC (6) = 173 atoms.
    let atom_rows: Vec<&str> = cif.lines().filter(|l| l.starts_with("ATOM ")).collect();
    assert_eq!(
        atom_rows.len(),
        173,
        "expected 173 total modeled heavy atoms"
    );

    // Roundtrip through pdb_ingest::parse_mmcif_bytes and assert < 0.08 deg chi fidelity.
    let parsed = parse_mmcif_bytes(cif.as_bytes(), Some("9all.cif")).expect("reparse mmCIF");
    assert_eq!(parsed.len(), 1);
    let reparsed = parsed[0].models[0]
        .to_anchored_torsion_frame()
        .expect("reparsed frame");
    for (idx, &res) in seq.iter().enumerate() {
        let orig = frame.chi_angles(idx);
        let recov = reparsed.chi_angles(idx);
        assert_eq!(orig.len(), recov.len(), "chi count mismatch for {res:?}");
        for (chi_k, (a, b)) in orig.iter().zip(recov.iter()).enumerate() {
            assert!(
                b.is_modeled(),
                "expected modeled chi_{} after roundtrip for {res:?}",
                chi_k + 1
            );
            let mut diff_deg = (a.to_radians() - b.to_radians()).to_degrees().abs();
            if diff_deg > 180.0 {
                diff_deg = (diff_deg - 360.0).abs();
            }
            assert!(
                diff_deg < 0.15,
                "mmCIF template chi_{} roundtrip drift for {res:?}: {diff_deg:.4} deg",
                chi_k + 1
            );
        }
    }
}

fn collect_mmcif_atom_names_by_residue(cif: &str, len: usize) -> Vec<Vec<&str>> {
    let mut atoms_by_res: Vec<Vec<&str>> = vec![Vec::new(); len];
    for line in cif.lines().filter(|l| l.starts_with("ATOM ")) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        let label_seq: usize = cols[8].parse().expect("label_seq_id");
        atoms_by_res[label_seq - 1].push(cols[3]);
    }
    atoms_by_res
}

const PARTIAL_PREFIX_EXPORT_CASES: &[(Residue, [f32; 4], &[&str], usize)] = &[
    (Residue::K, [f32::NAN; 4], &["N", "CA", "C", "O", "CB"], 0),
    (
        Residue::K,
        [60.0, f32::NAN, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG"],
        1,
    ),
    (
        Residue::K,
        [60.0, -90.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG", "CD"],
        2,
    ),
    (
        Residue::K,
        [60.0, -90.0, 120.0, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG", "CD", "CE"],
        3,
    ),
    (
        Residue::R,
        [60.0, -90.0, 120.0, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG", "CD", "NE"],
        3,
    ),
    (
        Residue::W,
        [60.0, f32::NAN, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG"],
        1,
    ),
    (
        Residue::I,
        [60.0, f32::NAN, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG1", "CG2"],
        1,
    ),
    (
        Residue::P,
        [60.0, 60.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG"],
        1,
    ),
    (
        Residue::Q,
        [60.0, -90.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG", "CD"],
        2,
    ),
    (
        Residue::M,
        [60.0, -90.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB", "CG", "SD"],
        2,
    ),
    (
        Residue::B,
        [60.0, -90.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB"],
        0,
    ),
    (
        Residue::Z,
        [60.0, -90.0, 120.0, f32::NAN],
        &["N", "CA", "C", "O", "CB"],
        0,
    ),
    (
        Residue::X,
        [60.0, -90.0, f32::NAN, f32::NAN],
        &["N", "CA", "C", "O", "CB"],
        0,
    ),
];

#[test]
fn format_mmcif_template_partial_prefix_and_unmodeled_never_hallucinate_sidechains() {
    let deg = core::f32::consts::PI / 180.0;
    let seq: Vec<Residue> = PARTIAL_PREFIX_EXPORT_CASES.iter().map(|c| c.0).collect();
    let chis: Vec<[f32; 4]> = PARTIAL_PREFIX_EXPORT_CASES
        .iter()
        .map(|c| c.1.map(|d| d * deg))
        .collect();
    let angles = vec![(-62.0 * deg, 145.0 * deg, core::f32::consts::PI); seq.len()];
    let bb = synthesize_ideal_backbone(&seq, &angles);
    let frame =
        AnchoredTorsionFrame::from_cartesian(&seq, &bb, Some(&chis)).expect("partial frame");

    let cif = format_mmcif_template(&MmcifTemplateExportSpec {
        template_id: "9prt",
        chain_id: "A",
        accession: "9PRT_A",
        description: "Partial prefix truncation without Dunbrack fallback",
        residues: &seq,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::Unannotated,
    })
    .expect("format partial mmCIF template");

    let expected_seq_str: String = seq.iter().map(|r| r.to_char()).collect();
    assert_af2_mmcif_parsing_compliance(
        &cif,
        DEFAULT_MMCIF_REVISION_DATE,
        None,
        &[("A", &expected_seq_str)],
    );

    let atoms_by_res = collect_mmcif_atom_names_by_residue(&cif, seq.len());
    let parsed =
        parse_mmcif_bytes(cif.as_bytes(), Some("9prt.cif")).expect("reparse partial mmCIF");
    let reparsed = parsed[0].models[0]
        .to_anchored_torsion_frame()
        .expect("reparsed partial frame");
    for (idx, &(res, _, exp_atoms, exp_k)) in PARTIAL_PREFIX_EXPORT_CASES.iter().enumerate() {
        assert_eq!(
            atoms_by_res[idx].as_slice(),
            exp_atoms,
            "atom mismatch at idx0={idx} ({res:?})"
        );
        let recov = reparsed.chi_angles(idx);
        let modeled = recov.iter().take_while(|q| q.is_modeled()).count();
        assert_eq!(
            modeled, exp_k,
            "reparsed chi prefix mismatch at idx0={idx} ({res:?})"
        );
        assert!(
            recov[exp_k..].iter().all(|q| q.is_unmodeled()),
            "unexpected hallucinated trailing chi at idx0={idx} ({res:?})"
        );
    }
}
