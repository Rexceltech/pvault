use super::ascii::parse_f32_fast_bytes;
use super::entity_meta::ExtractedStructureMeta;
use super::*;
use crate::nerf::{
    AnchoredTorsionFrame, BOND_ANGLE_C_N_CA, BOND_ANGLE_CA_C_N, BOND_ANGLE_CA_C_O,
    BOND_ANGLE_N_C_CA_CB, BOND_ANGLE_N_CA_C, BOND_LEN_C_N, BOND_LEN_C_O, BOND_LEN_CA_C,
    BOND_LEN_CA_CB, BOND_LEN_N_CA, BackboneResidueAtoms, DIHEDRAL_N_C_CA_CB, NerfBondGeometry,
    PolymerGapRun, compute_backbone_rmsd, nerf_place_atom, nerf_place_atom_with_sincos,
};
use pvault_core::types::{CofactorCode, Residue, StructureSource, TaxId};
use std::f32::consts::PI;

#[test]
fn test_real_bond_angle_flexing_achieves_sub_0_10_angstrom_rmsd() {
    // Synthesize a realistic 90-residue chain where interior covalent bond angles
    // flex by ±3.5 degrees around Engh & Huber ideals (simulating real PDB/AlphaFold geometry)
    let seq: Vec<Residue> = (0..90)
        .map(|i| match i % 5 {
            0 => Residue::M,
            1 => Residue::A,
            2 => Residue::K,
            3 => Residue::G,
            _ => Residue::V,
        })
        .collect();

    let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
    let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
    let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();

    let mut orig_atoms = Vec::with_capacity(seq.len());
    let mut curr_n = [12.4f32, -5.2, 8.1];
    let mut curr_ca = [12.4 + BOND_LEN_N_CA, -5.2, 8.1];
    let angle0 = BOND_ANGLE_N_CA_C + (2.8 * PI / 180.0);
    let geom0 = NerfBondGeometry::from_bond(BOND_LEN_CA_C, angle0);
    let mut curr_c = [
        curr_ca[0] + geom0.d_x,
        curr_ca[1] + geom0.r_perp,
        curr_ca[2],
    ];

    for r in 0..seq.len() {
        let psi = -45.0 * PI / 180.0 + ((r as f32) * 0.17).sin() * 0.4;
        let omega = PI - ((r as f32) * 0.31).cos() * (2.0 * PI / 180.0);
        let next_phi = -62.0 * PI / 180.0 + ((r as f32) * 0.23).cos() * 0.35;

        let (sin_psi, cos_psi) = psi.sin_cos();
        let o_pos =
            nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi);
        let cb_pos = if seq[r] == Residue::G {
            curr_ca
        } else {
            nerf_place_atom_with_sincos(curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos)
        };
        orig_atoms.push(BackboneResidueAtoms {
            n: curr_n,
            ca: curr_ca,
            c: curr_c,
            o: o_pos,
            cb: cb_pos,
        });

        if r + 1 < seq.len() {
            // Perturb interior bond angles by up to ±3.5 degrees
            let flex_c = ((r as f32) * 0.7).sin() * (3.2 * PI / 180.0);
            let flex_n = ((r as f32) * 1.1).cos() * (2.9 * PI / 180.0);
            let flex_ca = ((r as f32) * 0.5).sin() * (3.5 * PI / 180.0);

            let next_n = nerf_place_atom(
                curr_n,
                curr_ca,
                curr_c,
                BOND_LEN_C_N,
                BOND_ANGLE_CA_C_N + flex_c,
                psi,
            );
            let next_ca = nerf_place_atom(
                curr_ca,
                curr_c,
                next_n,
                BOND_LEN_N_CA,
                BOND_ANGLE_C_N_CA + flex_n,
                omega,
            );
            let next_c = nerf_place_atom(
                curr_c,
                next_n,
                next_ca,
                BOND_LEN_CA_C,
                BOND_ANGLE_N_CA_C + flex_ca,
                next_phi,
            );
            curr_n = next_n;
            curr_ca = next_ca;
            curr_c = next_c;
        }
    }

    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &orig_atoms, None).unwrap();
    let bytes = frame.to_bytes();
    let decoded = AnchoredTorsionFrame::from_bytes(&bytes).unwrap();
    let recon = decoded.reconstruct_full(&seq).unwrap();
    let rmsd = compute_backbone_rmsd(&orig_atoms, &recon);
    assert!(
        rmsd < 0.10,
        "Expected backbone RMSD < 0.10 Å with bond-angle residuals, got {rmsd:.4} Å"
    );

    // Also verify domain slicing (`slice_domain`) preserves < 0.10 Å RMSD
    let (dom_seq, dom_frame) = decoded.slice_domain(&seq, 18..73).unwrap();
    let dom_recon = dom_frame.reconstruct_full(&dom_seq).unwrap();
    let dom_rmsd = compute_backbone_rmsd(&orig_atoms[18..73], &dom_recon);
    assert!(
        dom_rmsd < 0.10,
        "Expected domain slice RMSD < 0.10 Å, got {dom_rmsd:.4} Å"
    );
}

#[test]
fn test_mmcif_and_pdb_roundtrip_with_provenance() {
    let sample_cif = br#"data_AF-P0A6F5-F1
_entry.id AF-P0A6F5-F1
_database_2.database_id AlphaFoldDB
_entity.pdbx_description "Chaperonin GroEL"
_ma_qa_metric_global.metric_value 93.4
_ma_target_ref_db_details.db_accession P0A6F5
_ma_target_ref_db_details.db_code CH60_ECOLI
_ma_target_ref_db_details.gene_name groL
_ma_target_ref_db_details.ncbi_taxonomy_id 83333
_ma_target_ref_db_details.organism_scientific "Escherichia coli (strain K12)"
_ma_target_ref_db_details.seq_db_align_begin 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 46.33 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 46.33 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 46.33 1
ATOM 4 C CB . MET A 1 ? 21.366 14.696 -5.820 46.33 1
ATOM 5 O O . MET A 1 ? 21.558 12.694 -3.620 46.33 1
ATOM 6 N N . ALA A 2 ? 19.671 13.715 -2.955 56.21 1
ATOM 7 C CA . ALA A 2 ? 19.060 12.506 -2.402 56.21 1
ATOM 8 C C . ALA A 2 ? 18.405 11.716 -3.546 56.21 1
ATOM 9 C CB . ALA A 2 ? 18.058 12.905 -1.310 56.21 1
ATOM 10 O O . ALA A 2 ? 17.460 12.200 -4.171 56.21 1
ATOM 11 N N . SER A 3 ? 18.923 10.532 -3.860 66.77 1
ATOM 12 C CA . SER A 3 ? 18.248 9.584 -4.743 66.77 1
ATOM 13 C C . SER A 3 ? 17.212 8.818 -3.922 66.77 1
ATOM 14 C CB . SER A 3 ? 19.255 8.643 -5.420 66.77 1
ATOM 15 O O . SER A 3 ? 17.549 8.067 -3.012 66.77 1
"#;
    let chains = parse_structure_bytes(sample_cif, Some("AF-P0A6F5-F1-model_v4.cif")).unwrap();
    assert_eq!(chains.len(), 1);
    let c = &chains[0];
    assert_eq!(c.primary_accession, "P0A6F5");
    assert_eq!(c.secondary_entry_code.as_deref(), Some("CH60_ECOLI"));
    assert_eq!(c.fragment_id, Some(AlphaFoldFragmentId::CANONICAL_F1));
    assert_eq!(c.tax_id.map(TaxId::get), Some(83333));
    assert_eq!(c.source, StructureSource::AfdbSwissProt);
    assert_eq!(c.models.len(), 1);
    assert_eq!(
        c.models[0].residues,
        vec![Residue::M, Residue::A, Residue::S]
    );
    let (frame, q) = c.models[0]
        .to_anchored_torsion_frame_for_source(c.source)
        .unwrap();
    // Global override is 93.4 -> 93, while per-residue CA pLDDTs [46.33, 56.21, 66.77] are preserved!
    assert_eq!(q.quality_q, vec![46, 56, 67]);
    assert_eq!(q.col0_mean_q, 56);
    assert_eq!(q.col1_worst_q, 46);
    let pdb_text = format_pdb_with_provenance(&PdbExportSpec {
        accession: &c.primary_accession,
        description: &c.description,
        residues: &c.models[0].residues,
        frame: &frame,
        span_start_1based: 1,
        temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
            &frame,
            false,
            Some(q.col0_mean_q),
            None,
        ),
        provenance: None,
    })
    .unwrap();
    assert!(pdb_text.contains("REMARK 800"));
    assert!(pdb_text.contains(" 46.00 "));
    assert!(pdb_text.contains(" 56.00 "));
    assert!(pdb_text.contains(" 67.00 "));

    let reparsed = parse_pdb_bytes(pdb_text.as_bytes(), Some("P0A6F5.pdb")).unwrap();
    assert_eq!(reparsed.len(), 1);
    assert_eq!(reparsed[0].models[0].residues, c.models[0].residues);
    let rmsd = compute_backbone_rmsd(&c.models[0].atoms, &reparsed[0].models[0].atoms);
    assert!(
        rmsd < 0.08,
        "Expected PDB export roundtrip RMSD < 0.08 Å, got {rmsd:.4} Å"
    );
}

#[test]
fn test_parse_f32_fast_bytes_bit_exact_with_std() {
    let samples = [
        "0",
        "0.0",
        "-0.0",
        "+0.0",
        "0.00",
        "-0.00",
        "0.000",
        "-0.000",
        "1.0",
        "-1.0",
        "22.686",
        "-3.772",
        "46.33",
        "-46.33",
        "100.00",
        "9999.99",
        "-9999.99",
        "0.001",
        "-0.009",
        "007.250",
        "-000.125",
        "999.999",
        "-999.999",
        "1234.567",
        "-1234.567",
        "9999.999",
        "-9999.999",
        "12.34567",
        "1234567",
        "12345678.9",
        "0.0000001",
        "1.23e-4",
        "-5.67E2",
        "  42.125  ",
    ];
    for s in samples {
        let expected: f32 = s.trim().parse().unwrap();
        let actual = parse_f32_fast_bytes(s.as_bytes()).unwrap();
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "bit mismatch for {s:?}: got {actual} ({:#010x}), expected {expected} ({:#010x})",
            actual.to_bits(),
            expected.to_bits()
        );
    }
    assert!(parse_f32_fast_bytes(b"").is_none());
    assert!(parse_f32_fast_bytes(b"   ").is_none());
    assert!(parse_f32_fast_bytes(b".").is_none());
    assert!(parse_f32_fast_bytes(b"-.").is_none());
    assert!(parse_f32_fast_bytes(b"abc").is_none());
    assert!(parse_f32_fast_bytes(b"12.3a5").is_none());
    assert!(parse_f32_fast_bytes(b"12.3a").is_none());
    assert!(parse_f32_fast_bytes(b"1a.234").is_none());
}

#[test]
fn test_parse_mmcif_bytes_rejects_invalid_utf8_in_header_and_garbage() {
    assert!(parse_mmcif_bytes(&[0xff, 0xfe, 0xfd], None).is_err());
    assert!(parse_mmcif_bytes(b"data_\xff\n", None).is_err());
    assert!(parse_mmcif_bytes(b"_entry.id \xff\n", None).is_err());
}

#[test]
fn test_zero_alloc_atom_and_residue_byte_helpers() {
    assert_eq!(
        BackboneAtomSlot::from_atom_name_bytes(b"N"),
        Some(BackboneAtomSlot::N)
    );
    assert_eq!(
        BackboneAtomSlot::from_atom_name_bytes(b"CA"),
        Some(BackboneAtomSlot::Ca)
    );
    assert_eq!(
        BackboneAtomSlot::from_atom_name_bytes(b" CA "),
        Some(BackboneAtomSlot::Ca)
    );
    assert_eq!(
        BackboneAtomSlot::from_atom_name_bytes(b"CB"),
        Some(BackboneAtomSlot::Cb)
    );
    assert_eq!(
        BackboneAtomSlot::from_atom_name_bytes(b"OXT"),
        Some(BackboneAtomSlot::O)
    );
    assert_eq!(BackboneAtomSlot::from_atom_name_bytes(b"CG1"), None);
    assert_eq!(BackboneAtomSlot::from_atom_name_bytes(b"HA"), None);

    assert_eq!(parse_three_letter_residue_bytes(b"ALA"), Some(Residue::A));
    assert_eq!(parse_three_letter_residue_bytes(b"mse"), Some(Residue::M));
    assert_eq!(parse_three_letter_residue_bytes(b"SEC"), Some(Residue::U));
    assert_eq!(parse_three_letter_residue_bytes(b"PYL"), Some(Residue::O));
    assert_eq!(parse_three_letter_residue_bytes(b"HOH"), None);
    assert_eq!(parse_three_letter_residue_bytes(b"DA"), None);
}

#[test]
fn test_wwpdb_canonical_4char_primary_and_sifts_secondary_option_2c() {
    // Single-chain wwPDB entry with SIFTS db_accession (`P00720`) and db_code (`LYS_BPT4`):
    // Option 2C requires primary_accession = "2LZM_A" and secondary_entry_code = Some("P00720").
    let meta = ExtractedStructureMeta {
        entry_id: "2LZM".to_owned(),
        db_accession: "P00720".to_owned(),
        db_code: "LYS_BPT4".to_owned(),
        ..ExtractedStructureMeta::default()
    };
    let (prim_1, sec_1, frag_1, src_1) =
        meta.resolve_identifiers(Some("2lzm.cif.gz"), "A", 1, None);
    assert_eq!(prim_1, "2LZM_A");
    assert_eq!(sec_1.as_deref(), Some("P00720"));
    assert!(frag_1.is_none());
    assert_eq!(src_1, StructureSource::WwPdb);

    // Single-chain wwPDB entry with non-A chain label (`11SY` chain `H`)
    let meta_11sy = ExtractedStructureMeta {
        entry_id: "11SY".to_owned(),
        db_accession: "P00818".to_owned(),
        db_code: "ACYP2_HUMAN".to_owned(),
        ..ExtractedStructureMeta::default()
    };
    let (prim_h, sec_h, _, _) = meta_11sy.resolve_identifiers(Some("11sy.cif.gz"), "H", 1, None);
    assert_eq!(prim_h, "11SY_H");
    assert_eq!(sec_h.as_deref(), Some("P00818"));

    // Multi-chain wwPDB entry (`150L`, 4 chains) with per-chain SIFTS accession
    let meta_150l = ExtractedStructureMeta {
        entry_id: "150L".to_owned(),
        db_accession: "P00720".to_owned(),
        db_code: "LYS_BPT4".to_owned(),
        ..ExtractedStructureMeta::default()
    };
    let (prim_m, sec_m, _, _) =
        meta_150l.resolve_identifiers(Some("150l.cif.gz"), "B", 4, Some("P00720"));
    assert_eq!(prim_m, "150L_B");
    assert_eq!(sec_m.as_deref(), Some("P00720"));
}

#[test]
fn test_hetatm_cofactor_contact_extraction_and_solvent_filtering() {
    // Residue 1 (CYS) has SG at (20.0, 14.0, -4.0); ZN is 2.3 Å away at (20.0, 14.0, -1.7).
    // Residue 3 (SER) has CA at (18.248, 9.584, -4.743); ATP O1G is 3.0 Å away at (18.248, 9.584, -1.743).
    // HOH and SO4 within 2.5 Å must be ignored as crystallographic solvent/buffer.
    let sample_cif = br"data_1ZNF
_entry.id 1ZNF
_struct_ref.pdbx_db_accession P00720
_struct_ref.db_code LYS_BPT4
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . CYS A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . CYS A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 C CB . CYS A 1 ? 21.366 14.696 -5.820 20.00 1
ATOM 5 O O . CYS A 1 ? 21.558 12.694 -3.620 20.00 1
ATOM 6 S SG . CYS A 1 ? 20.000 14.000 -7.000 20.00 1
ATOM 7 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 8 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 9 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 10 C CB . ALA A 2 ? 18.058 12.905 -1.310 20.00 1
ATOM 11 O O . ALA A 2 ? 17.460 12.200 -4.171 20.00 1
ATOM 12 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 13 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 14 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 15 C CB . SER A 3 ? 19.255 8.643 -5.420 20.00 1
ATOM 16 O O . SER A 3 ? 17.549 8.067 -3.012 20.00 1
ATOM 17 N N . CYS A 4 ? 17.800 15.000 -8.500 20.00 1
ATOM 18 C CA . CYS A 4 ? 17.000 14.500 -9.600 20.00 1
ATOM 19 C C . CYS A 4 ? 16.000 15.500 -10.200 20.00 1
ATOM 20 S SG . CYS A 4 ? 18.000 14.000 -9.200 20.00 1
ATOM 21 N N . HIS A 5 ? 22.000 15.500 -8.500 20.00 1
ATOM 22 C CA . HIS A 5 ? 23.000 15.000 -9.600 20.00 1
ATOM 23 C C . HIS A 5 ? 24.000 16.000 -10.200 20.00 1
ATOM 24 N NE2 . HIS A 5 ? 22.000 14.000 -9.200 20.00 1
HETATM 25 ZN ZN . ZN A 101 ? 20.000 14.000 -9.200 25.00 1
HETATM 26 O O1G . ATP A 102 ? 19.255 8.643 -8.000 25.00 1
HETATM 27 O O . HOH A 201 ? 21.336 14.934 -2.298 30.00 1
HETATM 28 S S . SO4 A 202 ? 19.060 12.506 -0.402 30.00 1
";
    let chains = parse_structure_bytes(sample_cif, Some("1znf.cif")).unwrap();
    assert_eq!(chains.len(), 1);
    let c = &chains[0];
    assert_eq!(c.primary_accession, "1ZNF_A");
    assert_eq!(c.secondary_entry_code.as_deref(), Some("P00720"));
    assert_eq!(
        c.bound_cofactors,
        vec![
            CofactorCode::from_ascii_trimmed("ATP").unwrap(),
            CofactorCode::from_ascii_trimmed("ZN").unwrap(),
        ]
    );
    // CYS 1 / CYS 4 / HIS 5 coordinate ZN within 2.2 Å; SER 3 contacts ATP within 3.0 Å
    assert_eq!(c.cofactor_contact_positions, vec![0, 2, 3, 4]);
}

#[test]
fn test_inline_structure_query_detection_and_encoding() {
    let sample_pdb = "HEADER    HYDROLASE                               01-JAN-26   1TST\n\
ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 88.00           N\n\
ATOM      2  CA  MET A   1      11.458  10.000  10.000  1.00 88.00           C\n\
ATOM      3  C   MET A   1      12.009  11.420  10.000  1.00 88.00           C\n\
ATOM      4  O   MET A   1      11.251  12.390  10.000  1.00 88.00           O\n\
ATOM      5  N   ALA A   2      13.330  11.540  10.000  1.00 90.00           N\n\
ATOM      6  CA  ALA A   2      13.980  12.840  10.000  1.00 90.00           C\n\
ATOM      7  C   ALA A   2      15.490  12.710  10.000  1.00 90.00           C\n\
ATOM      8  O   ALA A   2      16.050  11.620  10.000  1.00 90.00           O\n\
ATOM      9  N   SER A   3      16.140  13.870  10.000  1.00 92.00           N\n\
ATOM     10  CA  SER A   3      17.590  13.910  10.000  1.00 92.00           C\n\
ATOM     11  C   SER A   3      18.140  15.330  10.000  1.00 92.00           C\n\
ATOM     12  O   SER A   3      17.380  16.300  10.000  1.00 92.00           O\n\
END\n";
    assert!(looks_like_inline_structure_text(sample_pdb));
    assert!(!looks_like_inline_structure_text("MKTIIALSYIFCLVFA"));
    assert!(!looks_like_inline_structure_text("P0A6F5"));
    assert!(!looks_like_inline_structure_text("/tmp/query.pdb"));

    let encoded = encode_inline_structure_query(sample_pdb).unwrap();
    assert_eq!(encoded.residues.len(), 3);
    assert_eq!(encoded.states_3di.len(), 3);
    assert_eq!(encoded.frame.len(), 3);
}

const MULTI_ENTITY_1HHB_MMCIF: &[u8] = br"data_1HHB
_entry.id 1HHB
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer 'HEMOGLOBIN SUBUNIT ALPHA'
2 polymer 'HEMOGLOBIN SUBUNIT BETA'
3 non-polymer 'PROTOPORPHYRIN IX CONTAINING FE'
#
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code
_entity_poly.pdbx_strand_id
1 'polypeptide(L)'
;MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG
KKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTP
;
A,C
2 'polypeptide(L)'
;VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKV
;
B,D
#
loop_
_entity_src_nat.entity_id
_entity_src_nat.pdbx_ncbi_taxonomy_id
_entity_src_nat.pdbx_organism_scientific
_entity_src_nat.gene_src_gene
1 9606 'Homo sapiens' HBA1
2 9598 'Pan troglodytes' HBB
#
loop_
_struct_ref.id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
_struct_ref.entity_id
1 UNP HBA_HUMAN P69905 1
2 UNP HBB_PANTR P68871 2
3 PDB 1HHB 1HHB 3
#
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_PDB_id_code
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.pdbx_db_accession
1 1 1HHB A 1 14 P69905
2 2 1HHB B 1 42 P68871
3 3 1HHB A 1 999 1HHB
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 10.000 10.000 10.000 20.00 1
ATOM 2 C CA . MET A 1 ? 11.458 10.000 10.000 20.00 1
ATOM 3 C C . MET A 1 ? 12.009 11.420 10.000 20.00 1
ATOM 4 O O . MET A 1 ? 11.251 12.390 10.000 20.00 1
ATOM 5 N N . VAL A 2 ? 13.330 11.540 10.000 20.00 1
ATOM 6 C CA . VAL A 2 ? 13.980 12.840 10.000 20.00 1
ATOM 7 C C . VAL A 2 ? 15.490 12.710 10.000 20.00 1
ATOM 8 O O . VAL A 2 ? 16.050 11.620 10.000 20.00 1
ATOM 9 N N . VAL B 1 ? 20.000 10.000 10.000 22.00 1
ATOM 10 C CA . VAL B 1 ? 21.458 10.000 10.000 22.00 1
ATOM 11 C C . VAL B 1 ? 22.009 11.420 10.000 22.00 1
ATOM 12 O O . VAL B 1 ? 21.251 12.390 10.000 22.00 1
ATOM 13 N N . HIS B 2 ? 23.330 11.540 10.000 22.00 1
ATOM 14 C CA . HIS B 2 ? 23.980 12.840 10.000 22.00 1
ATOM 15 C C . HIS B 2 ? 25.490 12.710 10.000 22.00 1
ATOM 16 O O . HIS B 2 ? 26.050 11.620 10.000 22.00 1
";

#[test]
fn test_mmcif_multi_entity_loop_metadata_extraction() {
    let chains = parse_structure_bytes(MULTI_ENTITY_1HHB_MMCIF, Some("1hhb.cif")).unwrap();
    assert_eq!(chains.len(), 2);

    let chain_a = &chains[0];
    assert_eq!(chain_a.primary_accession, "1HHB_A");
    assert_eq!(chain_a.secondary_entry_code.as_deref(), Some("P69905"));
    assert_eq!(chain_a.tax_id, TaxId::new(9606));
    assert_eq!(chain_a.models[0].span_start_1based, 14);
    assert!(chain_a.description.contains("HEMOGLOBIN SUBUNIT ALPHA"));
    assert!(chain_a.description.contains("GN=HBA1"));
    assert!(chain_a.description.contains("[OS=Homo sapiens]"));

    let chain_b = &chains[1];
    assert_eq!(chain_b.primary_accession, "1HHB_B");
    assert_eq!(chain_b.secondary_entry_code.as_deref(), Some("P68871"));
    assert_eq!(chain_b.tax_id, TaxId::new(9598));
    assert_eq!(chain_b.models[0].span_start_1based, 42);
    assert!(chain_b.description.contains("HEMOGLOBIN SUBUNIT BETA"));
    assert!(chain_b.description.contains("GN=HBB"));
    assert!(chain_b.description.contains("[OS=Pan troglodytes]"));
}

#[test]
fn test_pdb_dbref_and_mmcif_omitted_n_tail_and_his6_tag_span_start() {
    // 1. PDB with 80-col DBREF (blank insertBegin/insertEnd!) and omitted N-tail 1..=24:
    //    modeled ATOMs start at resSeq = 25, jumps across missing loop 27..=39 to resSeq = 40.
    let pdb_omitted_tail = concat!(
        "HEADER    TEST                                    01-JAN-26   1GAP\n",
        "DBREF  1GAP A    1   120  UNP    P12345   TEST_HUMAN       1    120\n",
        "ATOM      1  N   ALA A  25      10.000  10.000  10.000  1.00 20.00           N\n",
        "ATOM      2  CA  ALA A  25      11.458  10.000  10.000  1.00 20.00           C\n",
        "ATOM      3  C   ALA A  25      12.009  11.420  10.000  1.00 20.00           C\n",
        "ATOM      4  O   ALA A  25      11.251  12.390  10.000  1.00 20.00           O\n",
        "ATOM      5  N   VAL A  26      13.330  11.540  10.000  1.00 20.00           N\n",
        "ATOM      6  CA  VAL A  26      13.980  12.840  10.000  1.00 20.00           C\n",
        "ATOM      7  C   VAL A  26      15.490  12.710  10.000  1.00 20.00           C\n",
        "ATOM      8  O   VAL A  26      16.050  11.620  10.000  1.00 20.00           O\n",
        "ATOM      9  N   GLY A  40      33.500  12.710  10.000  1.00 25.00           N\n",
        "ATOM     10  CA  GLY A  40      34.958  12.710  10.000  1.00 25.00           C\n",
        "ATOM     11  C   GLY A  40      35.509  14.130  10.000  1.00 25.00           C\n",
        "ATOM     12  O   GLY A  40      34.751  15.100  10.000  1.00 25.00           O\n",
        "END\n",
    );
    let parsed_pdb = parse_pdb_bytes(pdb_omitted_tail.as_bytes(), Some("1gap.pdb")).unwrap();
    assert_eq!(parsed_pdb.len(), 1);
    let m_pdb = &parsed_pdb[0].models[0];
    assert_eq!(
        parsed_pdb[0].secondary_entry_code.as_deref(),
        Some("P12345")
    );
    assert_eq!(m_pdb.span_start_1based, 25);
    assert!(m_pdb.has_explicit_db_align);
    assert_eq!(
        m_pdb.gap_runs,
        vec![PolymerGapRun {
            atom_idx: 2,
            missing_residues: 13
        }]
    );

    // 2. PDB with N-terminal His-tag (-1 -> 1 zero-skipping peptide bond) and DBREF starting at 1:
    //    span_start_1based clamps cleanly to 1, and -1 -> 1 produces zero false gap_runs.
    let pdb_tag = concat!(
        "HEADER    TAGGED                                  01-JAN-26   1TAG\n",
        "DBREF  1TAG A    1   100  UNP    P12345   TEST_HUMAN       1    100\n",
        "ATOM      1  N   HIS A  -1      10.000  10.000  10.000  1.00 20.00           N\n",
        "ATOM      2  CA  HIS A  -1      11.458  10.000  10.000  1.00 20.00           C\n",
        "ATOM      3  C   HIS A  -1      12.009  11.420  10.000  1.00 20.00           C\n",
        "ATOM      4  O   HIS A  -1      11.251  12.390  10.000  1.00 20.00           O\n",
        "ATOM      5  N   MET A   1      13.330  11.540  10.000  1.00 20.00           N\n",
        "ATOM      6  CA  MET A   1      13.980  12.840  10.000  1.00 20.00           C\n",
        "ATOM      7  C   MET A   1      15.490  12.710  10.000  1.00 20.00           C\n",
        "ATOM      8  O   MET A   1      16.050  11.620  10.000  1.00 20.00           O\n",
        "END\n",
    );
    let parsed_tag = parse_pdb_bytes(pdb_tag.as_bytes(), Some("1tag.pdb")).unwrap();
    assert_eq!(parsed_tag[0].models[0].span_start_1based, 1);
    assert!(parsed_tag[0].models[0].gap_runs.is_empty());

    // 3. mmCIF with _struct_ref_seq (seq_align_beg=1, seq_db_align_begin=1) and omitted N-tail 1..=24
    let cif_omitted_tail = br"data_1GAP
_entry.id 1GAP
loop_
_struct_ref.id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
_struct_ref.entity_id
1 UNP TEST_HUMAN P12345 1
#
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.pdbx_auth_seq_align_beg
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.pdbx_db_accession
1 1 A 1 1 1 P12345
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 25 25 ? 10.000 10.000 10.000 20.00 1
ATOM 2 C CA . ALA A 25 25 ? 11.458 10.000 10.000 20.00 1
ATOM 3 C C . ALA A 25 25 ? 12.009 11.420 10.000 20.00 1
ATOM 4 O O . ALA A 25 25 ? 11.251 12.390 10.000 20.00 1
ATOM 5 N N . VAL A 26 26 ? 13.330 11.540 10.000 20.00 1
ATOM 6 C CA . VAL A 26 26 ? 13.980 12.840 10.000 20.00 1
ATOM 7 C C . VAL A 26 26 ? 15.490 12.710 10.000 20.00 1
ATOM 8 O O . VAL A 26 26 ? 16.050 11.620 10.000 20.00 1
";
    let parsed_cif = parse_mmcif_bytes(cif_omitted_tail, Some("1gap.cif")).unwrap();
    assert_eq!(parsed_cif[0].models[0].span_start_1based, 25);
    assert!(parsed_cif[0].models[0].gap_runs.is_empty());
}

#[test]
fn test_nonadjacent_coalescing_altloc_locking_and_mmcif_dot_label_seq_fallback() {
    // Tests:
    // - Residue 10: 'B' appears BEFORE 'A' on CA/C while N is shared blank ' ' -> upgrades to 'A'
    //   (CA B-factor = 15.0, not 77.0) while preserving shared N!
    // - Residue 11: 'B'-only + conflicting 'C' -> locks strictly to 'B' (CA B-factor = 28.0) and ignores 'C'!
    // - Residue 12: non-adjacent ATOM rows (N/CA before residue 11's O, C/O after) coalesce into residue 12!
    // - label_seq_id is '.' on all rows -> falls back cleanly to auth_seq_id (10, 11, 12) without colliding on 0!
    let cif_weird = br"data_1ALT
_entry.id 1ALT
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A . 10 ? 10.000 10.000 10.000 12.00 1
ATOM 2 C CA B MET A . 10 ? 99.000 99.000 99.000 77.00 1
ATOM 3 C C B MET A . 10 ? 98.000 98.000 98.000 77.00 1
ATOM 4 C CA A MET A . 10 ? 11.458 10.000 10.000 15.00 1
ATOM 5 C C A MET A . 10 ? 12.009 11.420 10.000 15.00 1
ATOM 6 O O . MET A . 10 ? 11.251 12.390 10.000 15.00 1
ATOM 7 N N B ALA A . 11 ? 13.330 11.540 10.000 28.00 1
ATOM 8 C CA B ALA A . 11 ? 13.980 12.840 10.000 28.00 1
ATOM 9 C CA C ALA A . 11 ? 88.000 88.000 88.000 91.00 1
ATOM 10 C C B ALA A . 11 ? 15.490 12.710 10.000 28.00 1
ATOM 11 N N . SER A . 12 ? 16.140 13.870 10.000 33.00 1
ATOM 12 C CA . SER A . 12 ? 17.590 13.910 10.000 33.00 1
ATOM 13 O O B ALA A . 11 ? 16.050 11.620 10.000 28.00 1
ATOM 14 C C . SER A . 12 ? 18.140 15.330 10.000 33.00 1
ATOM 15 O O . SER A . 12 ? 17.380 16.300 10.000 33.00 1
";
    let chains = parse_mmcif_bytes(cif_weird, Some("1alt.cif")).unwrap();
    assert_eq!(chains.len(), 1);
    let m = &chains[0].models[0];
    assert_eq!(m.residues, vec![Residue::M, Residue::A, Residue::S]);
    assert_eq!(m.seq_origin, SeqIdOrigin::AuthorResSeq);
    assert_eq!(m.span_start_1based, 10);
    assert!(m.gap_runs.is_empty());
    assert!((m.atoms[0].ca[0] - 11.458).abs() < 1e-3);
    assert!((m.raw_b_factors[0] - 15.0).abs() < 1e-3);
    assert!((m.atoms[1].ca[0] - 13.980).abs() < 1e-3);
    assert!((m.raw_b_factors[1] - 28.0).abs() < 1e-3);
    assert!((m.atoms[2].ca[0] - 17.590).abs() < 1e-3);
    assert!((m.raw_b_factors[2] - 33.0).abs() < 1e-3);
}

#[test]
fn test_full_chain_len_mmcif_multiline_semicolon_and_pdb_seqres() {
    let three_res_atoms = "ATOM 1 N N . MET A 1 1 ? 10.000 10.000 10.000 20.00 1\nATOM 2 C CA . MET A 1 1 ? 11.458 10.000 10.000 20.00 1\nATOM 3 C C . MET A 1 1 ? 12.009 11.420 10.000 20.00 1\nATOM 4 O O . MET A 1 1 ? 11.251 12.390 10.000 20.00 1\nATOM 5 N N . ALA A 2 2 ? 13.330 11.540 10.000 20.00 1\nATOM 6 C CA . ALA A 2 2 ? 13.980 12.840 10.000 20.00 1\nATOM 7 C C . ALA A 2 2 ? 15.490 12.710 10.000 20.00 1\nATOM 8 O O . ALA A 2 2 ? 16.050 11.620 10.000 20.00 1\nATOM 9 N N . SER A 3 3 ? 16.140 13.870 10.000 20.00 1\nATOM 10 C CA . SER A 3 3 ? 17.590 13.910 10.000 20.00 1\nATOM 11 C C . SER A 3 3 ? 18.140 15.330 10.000 20.00 1\nATOM 12 O O . SER A 3 3 ? 17.380 16.300 10.000 20.00 1\n";
    // 1. Single-entity mmCIF with > 320 aa multi-line `;...;` _entity_poly.pdbx_seq_one_letter_code_can
    let poly_seq_340 = format!(
        "{}\n{}\n{}",
        "A".repeat(120),
        "C".repeat(120),
        "D".repeat(100)
    );
    let cif_single = format!(
        "data_1BIG\n_entry.id 1BIG\n_entity_poly.pdbx_seq_one_letter_code_can\n;{poly_seq_340}\n;\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n{three_res_atoms}"
    );
    let parsed_single = parse_mmcif_bytes(cif_single.as_bytes(), Some("1big.cif")).unwrap();
    assert_eq!(parsed_single.len(), 1);
    assert_eq!(parsed_single[0].full_chain_len, 340);

    // 2. Multi-entity loop_ _entity_poly with (MSE) monomer and > 300 aa semicolon field
    let loop_seq_310 = format!("(MSE){}\n{}", "G".repeat(160), "K".repeat(149));
    let cif_loop = format!(
        "data_2ENT\n_entry.id 2ENT\nloop_\n_entity_poly.entity_id\n_entity_poly.pdbx_strand_id\n_entity_poly.pdbx_seq_one_letter_code\n1 A\n;{loop_seq_310}\n;\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n{three_res_atoms}"
    );
    let parsed_loop = parse_mmcif_bytes(cif_loop.as_bytes(), Some("2ent.cif")).unwrap();
    assert_eq!(parsed_loop[0].full_chain_len, 310);

    // 3. Legacy PDB SEQRES numRes parsing
    let pdb_seqres = b"HEADER    TEST                                    01-JAN-25   1SQR\nSEQRES   1 A  185  MET ALA VAL LEU GLY SER THR LYS ARG ASP GLU ASN GLN\nATOM      1  N   MET A  10      10.000  10.000  10.000  1.00 20.00           N\nATOM      2  CA  MET A  10      11.458  10.000  10.000  1.00 20.00           C\nATOM      3  C   MET A  10      12.009  11.420  10.000  1.00 20.00           C\nATOM      4  O   MET A  10      11.251  12.390  10.000  1.00 20.00           O\nATOM      5  N   ALA A  11      13.330  11.540  10.000  1.00 20.00           N\nATOM      6  CA  ALA A  11      13.980  12.840  10.000  1.00 20.00           C\nATOM      7  C   ALA A  11      15.490  12.710  10.000  1.00 20.00           C\nATOM      8  O   ALA A  11      16.050  11.620  10.000  1.00 20.00           O\nATOM      9  N   SER A  12      16.140  13.870  10.000  1.00 20.00           N\nATOM     10  CA  SER A  12      17.590  13.910  10.000  1.00 20.00           C\nATOM     11  C   SER A  12      18.140  15.330  10.000  1.00 20.00           C\nATOM     12  O   SER A  12      17.380  16.300  10.000  1.00 20.00           O\nEND\n";
    let parsed_pdb = parse_pdb_bytes(pdb_seqres, Some("1sqr.pdb")).unwrap();
    assert_eq!(parsed_pdb.len(), 1);
    assert_eq!(parsed_pdb[0].full_chain_len, 185);
}

#[test]
fn test_mmcif_trailing_asym_model_no_coalescence_and_hetatm_aa_separation() {
    // Real wwPDB column order: auth_asym_id (col 15) and pdbx_PDB_model_num (col 16) appear AFTER
    // auth_seq_id (col 14) and Cartn_z (col 11):
    // - Chain A ends with HETATM SEP (label_seq_id = 2), followed by free non-polymer HETATM CYS
    //   (label_seq_id = ., auth_asym_id = A, auth_seq_id = 200) which must NOT enter Chain A.
    // - Chain B starts with SEP (label_seq_id = 2) and interleaves Model 1 & Model 2 for SEP 2 and
    //   ALA 3 -> chains & NMR models sharing comp_id+seq_id must NEVER coalesce!
    let cif = br"data_1COAT
_entry.id 1COAT
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   1  N N  . CYS A 1 ? 10.000 10.000 10.000 20.00 1 CYS A 1
ATOM   2  C CA . CYS A 1 ? 11.458 10.000 10.000 20.00 1 CYS A 1
ATOM   3  C C  . CYS A 1 ? 12.009 11.420 10.000 20.00 1 CYS A 1
ATOM   4  O O  . CYS A 1 ? 11.251 12.390 10.000 20.00 1 CYS A 1
HETATM 5  N N  . SEP A 2 ? 13.330 11.540 10.000 20.00 2 SEP A 1
HETATM 6  C CA . SEP A 2 ? 13.980 12.840 10.000 20.00 2 SEP A 1
HETATM 7  C C  . SEP A 2 ? 15.490 12.710 10.000 20.00 2 SEP A 1
HETATM 8  O O  . SEP A 2 ? 16.050 11.620 10.000 20.00 2 SEP A 1
HETATM 9  P P  . SEP A 2 ? 12.500 14.000 10.000 20.00 2 SEP A 1
HETATM 10 N N  . CYS C . ? 50.000 50.000 50.000 25.00 200 CYS A 1
HETATM 11 C CA . CYS C . ? 51.458 50.000 50.000 25.00 200 CYS A 1
HETATM 12 C C  . CYS C . ? 52.009 51.420 50.000 25.00 200 CYS A 1
HETATM 13 O O  . CYS C . ? 51.251 52.390 50.000 25.00 200 CYS A 1
ATOM   14 N N  . SEP B 2 ? 30.000 10.000 10.000 20.00 2 SEP B 1
ATOM   15 C CA . SEP B 2 ? 31.458 10.000 10.000 20.00 2 SEP B 1
ATOM   16 C C  . SEP B 2 ? 32.009 11.420 10.000 20.00 2 SEP B 1
ATOM   17 O O  . SEP B 2 ? 31.251 12.390 10.000 20.00 2 SEP B 1
ATOM   18 N N  . SEP B 2 ? 90.000 90.000 90.000 20.00 2 SEP B 2
ATOM   19 C CA . SEP B 2 ? 91.458 90.000 90.000 20.00 2 SEP B 2
ATOM   20 C C  . SEP B 2 ? 92.009 91.420 90.000 20.00 2 SEP B 2
ATOM   21 O O  . SEP B 2 ? 91.251 92.390 90.000 20.00 2 SEP B 2
ATOM   22 N N  . ALA B 3 ? 33.330 11.540 10.000 20.00 3 ALA B 1
ATOM   23 C CA . ALA B 3 ? 33.980 12.840 10.000 20.00 3 ALA B 1
ATOM   24 C C  . ALA B 3 ? 35.490 12.710 10.000 20.00 3 ALA B 1
ATOM   25 O O  . ALA B 3 ? 36.050 11.620 10.000 20.00 3 ALA B 1
ATOM   26 N N  . ALA B 3 ? 93.330 91.540 90.000 20.00 3 ALA B 2
ATOM   27 C CA . ALA B 3 ? 93.980 92.840 90.000 20.00 3 ALA B 2
ATOM   28 C C  . ALA B 3 ? 95.490 92.710 90.000 20.00 3 ALA B 2
ATOM   29 O O  . ALA B 3 ? 96.050 91.620 90.000 20.00 3 ALA B 2
";
    let chains = parse_mmcif_bytes(cif, Some("1coat.cif")).unwrap();
    assert_eq!(chains.len(), 2, "Must parse Chain A and Chain B separately");
    let chain_a = &chains[0];
    assert_eq!(chain_a.primary_accession, "1COAT_A");
    assert_eq!(chain_a.models.len(), 1);
    // Only CYS(1) + modified polymer SEP(2) -> NOT free HETATM CYS(200)!
    assert_eq!(chain_a.models[0].residues, vec![Residue::C, Residue::S]);

    let chain_b = &chains[1];
    assert_eq!(chain_b.primary_accession, "1COAT_B");
    assert_eq!(
        chain_b.models.len(),
        2,
        "Model 1 and Model 2 of Chain B sharing comp_id+seq_id must not coalesce"
    );
    assert_eq!(chain_b.models[0].residues, vec![Residue::S, Residue::A]);
    assert_eq!(chain_b.models[1].residues, vec![Residue::S, Residue::A]);
    assert!((chain_b.models[0].atoms[0].ca[0] - 31.458).abs() < 1e-3);
    assert!((chain_b.models[1].atoms[0].ca[0] - 91.458).abs() < 1e-3);
}

#[test]
fn test_mmcif_assembly1_nonloop_star_wrap_label_asym_and_crystal_monomer() {
    // Non-loop KV _pdbx_struct_oper_list + next-line wrapped quoted/unquoted _pdbx_struct_assembly_gen,
    // label_asym_id ("LA") != auth_asym_id ("X"), plus non-polymer "Z","W" in asym_id_list and
    // crystal-packing ASU chain "LB"/"Y" excluded from Assembly 1.
    let cif = br"data_1MON
_entry.id 1MON
_pdbx_struct_oper_list.id 1
_pdbx_struct_oper_list.matrix[1][1] 1.0
_pdbx_struct_oper_list.matrix[1][2] 0.0
_pdbx_struct_oper_list.matrix[1][3] 0.0
_pdbx_struct_oper_list.matrix[2][1] 0.0
_pdbx_struct_oper_list.matrix[2][2] 1.0
_pdbx_struct_oper_list.matrix[2][3] 0.0
_pdbx_struct_oper_list.matrix[3][1] 0.0
_pdbx_struct_oper_list.matrix[3][2] 0.0
_pdbx_struct_oper_list.matrix[3][3] 1.0
_pdbx_struct_oper_list.vector[1] 0.0
_pdbx_struct_oper_list.vector[2] 0.0
_pdbx_struct_oper_list.vector[3] 0.0
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression
1
_pdbx_struct_assembly_gen.asym_id_list
'LA,Z,W'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA LA 1 1 ? 0.0 0.0 0.0 15.0 X 1
ATOM 2 C CA . ALA LA 1 1 ? 1.45 0.0 0.0 15.0 X 1
ATOM 3 C C . ALA LA 1 1 ? 2.0 1.4 0.0 15.0 X 1
ATOM 4 N N . GLY LA 1 2 ? 3.3 1.5 0.0 15.0 X 1
ATOM 5 C CA . GLY LA 1 2 ? 4.0 2.8 0.0 15.0 X 1
ATOM 6 C C . GLY LA 1 2 ? 5.5 2.7 0.0 15.0 X 1
ATOM 7 N N . ALA LB 1 1 ? 20.0 0.0 0.0 15.0 Y 1
ATOM 8 C CA . ALA LB 1 1 ? 21.45 0.0 0.0 15.0 Y 1
ATOM 9 C C . ALA LB 1 1 ? 22.0 1.4 0.0 15.0 Y 1
ATOM 10 N N . GLY LB 1 2 ? 23.3 1.5 0.0 15.0 Y 1
ATOM 11 C CA . GLY LB 1 2 ? 24.0 2.8 0.0 15.0 Y 1
ATOM 12 C C . GLY LB 1 2 ? 25.5 2.7 0.0 15.0 Y 1
";
    let chains = parse_mmcif_bytes(cif, Some("1mon.cif")).unwrap();
    assert_eq!(chains.len(), 2);
    let cx = &chains[0];
    let cy = &chains[1];
    assert_eq!(cx.chain_label, "X");
    assert_eq!(cx.assembly1.label_asym_ids, vec!["LA".to_owned()]);
    assert!(cx.assembly1.has_assembly1_meta);
    assert!(cx.assembly1.in_assembly1);
    assert_eq!(cx.assembly1.assembly1_homomer_copies, 1);
    assert_eq!(cx.assembly1.assembly1_total_chains, 1);
    assert_eq!(cx.assembly1.assembly1_biomt_ops.len(), 1);

    assert_eq!(cy.chain_label, "Y");
    assert!(cy.assembly1.has_assembly1_meta);
    assert!(!cy.assembly1.in_assembly1);
    assert_eq!(cy.assembly1.assembly1_homomer_copies, 0);
    assert_eq!(cy.assembly1.assembly1_total_chains, 1);
}

#[test]
fn test_mmcif_assembly1_entity_homodimer_with_missing_density_and_zero_poly_guard() {
    // Same polymer entity_id=1 across A (3 res) and B (2 res, missing C-term residue),
    // multi-row assembly_id=1, plus a reflection operator "99" that must be rejected at parse time.
    let cif = br"data_1DIM
_entry.id 1DIM
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 1 0 0 0 0 1 0 0 0 0 1 0
99 -1 0 0 0 0 1 0 0 0 0 1 0
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 1 A
1 1 B
1 99 A
2 1 A
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.45 0.0 0.0 15.0 A 1
ATOM 3 C C . ALA A 1 1 ? 2.0 1.4 0.0 15.0 A 1
ATOM 4 N N . GLY A 1 2 ? 3.3 1.5 0.0 15.0 A 1
ATOM 5 C CA . GLY A 1 2 ? 4.0 2.8 0.0 15.0 A 1
ATOM 6 C C . GLY A 1 2 ? 5.5 2.7 0.0 15.0 A 1
ATOM 7 N N . SER A 1 3 ? 6.5 3.7 0.0 15.0 A 1
ATOM 8 C CA . SER A 1 3 ? 7.9 3.9 0.0 15.0 A 1
ATOM 9 C C . SER A 1 3 ? 8.5 5.2 0.0 15.0 A 1
ATOM 10 N N . ALA B 1 1 ? 20.0 0.0 0.0 15.0 B 1
ATOM 11 C CA . ALA B 1 1 ? 21.45 0.0 0.0 15.0 B 1
ATOM 12 C C . ALA B 1 1 ? 22.0 1.4 0.0 15.0 B 1
ATOM 13 N N . GLY B 1 2 ? 23.3 1.5 0.0 15.0 B 1
ATOM 14 C CA . GLY B 1 2 ? 24.0 2.8 0.0 15.0 B 1
ATOM 15 C C . GLY B 1 2 ? 25.5 2.7 0.0 15.0 B 1
";
    let chains = parse_mmcif_bytes(cif, Some("1dim.cif")).unwrap();
    assert_eq!(chains.len(), 2);
    assert_eq!(chains[0].models[0].residues.len(), 3);
    assert_eq!(chains[1].models[0].residues.len(), 2);
    assert!(chains[0].assembly1.has_assembly1_meta);
    assert!(chains[0].assembly1.in_assembly1);
    assert_eq!(chains[0].assembly1.assembly1_homomer_copies, 2);
    assert_eq!(chains[0].assembly1.assembly1_total_chains, 2);
    assert_eq!(chains[0].assembly1.assembly1_biomt_ops.len(), 1);
    assert_eq!(chains[1].assembly1.assembly1_homomer_copies, 2);
    assert_eq!(chains[1].assembly1.assembly1_total_chains, 2);
}

#[test]
fn test_mmcif_assembly1_zero_polypeptide_degrades_to_absent() {
    // Zero-polypeptide Assembly 1 (only references non-existent/nucleic-acid asym "Z") -> degrades to has_assembly1_meta = false
    let zero_poly_cif = br"data_1NUC
_entry.id 1NUC
_pdbx_struct_oper_list.id 1
_pdbx_struct_oper_list.matrix[1][1] 1
_pdbx_struct_oper_list.matrix[1][2] 0
_pdbx_struct_oper_list.matrix[1][3] 0
_pdbx_struct_oper_list.matrix[2][1] 0
_pdbx_struct_oper_list.matrix[2][2] 1
_pdbx_struct_oper_list.matrix[2][3] 0
_pdbx_struct_oper_list.matrix[3][1] 0
_pdbx_struct_oper_list.matrix[3][2] 0
_pdbx_struct_oper_list.matrix[3][3] 1
_pdbx_struct_oper_list.vector[1] 0
_pdbx_struct_oper_list.vector[2] 0
_pdbx_struct_oper_list.vector[3] 0
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1
_pdbx_struct_assembly_gen.asym_id_list Z
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . ALA A 1 ? 1.45 0.0 0.0 15.0 A 1
ATOM 3 C C . ALA A 1 ? 2.0 1.4 0.0 15.0 A 1
ATOM 4 N N . GLY A 2 ? 3.3 1.5 0.0 15.0 A 1
ATOM 5 C CA . GLY A 2 ? 4.0 2.8 0.0 15.0 A 1
ATOM 6 C C . GLY A 2 ? 5.5 2.7 0.0 15.0 A 1
";
    let nuc_chains = parse_mmcif_bytes(zero_poly_cif, Some("1nuc.cif")).unwrap();
    assert_eq!(nuc_chains.len(), 1);
    assert!(!nuc_chains[0].assembly1.has_assembly1_meta);
    assert_eq!(nuc_chains[0].assembly1.assembly1_total_chains, 0);
}

#[test]
fn test_metal_coordination_valence_28a_and_biolip2_filter() {
    // 1. Tetrahedral ZN (3 Cys SG within 2.3 A) KEPT; surface ZN (1 Asp OD1 within 2.3 A) REJECTED;
    //    catalytic MG (1 Asp OD1 + 2 ATP O within 2.2 A) KEPT; surface CA (2 Asp OD within 2.3 A, no co-ligand) REJECTED;
    //    artifact NAG/IMD stripped while 2ME/ATP kept!
    let cif = br"data_1VAL
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 0.0 0.0 0.0 10.0 A 1
ATOM 2 C CA . CYS A 1 ? 1.4 0.0 0.0 10.0 A 1
ATOM 3 C C . CYS A 1 ? 2.0 1.4 0.0 10.0 A 1
ATOM 4 S SG . CYS A 1 ? 2.0 0.0 0.0 10.0 A 1
ATOM 5 N N . CYS A 2 ? 3.3 1.5 0.0 10.0 A 1
ATOM 6 C CA . CYS A 2 ? 4.0 2.8 0.0 10.0 A 1
ATOM 7 C C . CYS A 2 ? 5.5 2.7 0.0 10.0 A 1
ATOM 8 S SG . CYS A 2 ? 0.0 2.0 0.0 10.0 A 1
ATOM 9 N N . CYS A 3 ? 6.5 2.7 0.0 10.0 A 1
ATOM 10 C CA . CYS A 3 ? 7.5 3.7 0.0 10.0 A 1
ATOM 11 C C . CYS A 3 ? 8.9 3.7 0.0 10.0 A 1
ATOM 12 S SG . CYS A 3 ? 0.0 0.0 2.0 10.0 A 1
ATOM 13 N N . ASP A 4 ? 20.0 0.0 0.0 10.0 A 1
ATOM 14 C CA . ASP A 4 ? 21.4 0.0 0.0 10.0 A 1
ATOM 15 C C . ASP A 4 ? 22.0 1.4 0.0 10.0 A 1
ATOM 16 O OD1 . ASP A 4 ? 20.0 2.0 0.0 10.0 A 1
ATOM 17 N N . ASP A 5 ? 40.0 0.0 0.0 10.0 A 1
ATOM 18 C CA . ASP A 5 ? 41.4 0.0 0.0 10.0 A 1
ATOM 19 C C . ASP A 5 ? 42.0 1.4 0.0 10.0 A 1
ATOM 20 O OD1 . ASP A 5 ? 40.0 2.0 0.0 10.0 A 1
ATOM 21 O OD2 . ASP A 5 ? 42.0 2.0 0.0 10.0 A 1
ATOM 22 N N . ASP A 6 ? 60.0 0.0 0.0 10.0 A 1
ATOM 23 C CA . ASP A 6 ? 61.4 0.0 0.0 10.0 A 1
ATOM 24 C C . ASP A 6 ? 62.0 1.4 0.0 10.0 A 1
ATOM 25 O OD1 . ASP A 6 ? 60.0 2.0 0.0 10.0 A 1
HETATM 26 ZN ZN . ZN B 101 ? 0.0 0.0 0.0 10.0 B 1
HETATM 27 ZN ZN . ZN B 102 ? 60.0 4.0 0.0 10.0 B 1
HETATM 28 MG MG . MG B 103 ? 20.0 4.0 0.0 10.0 B 1
HETATM 29 O O1G . ATP B 104 ? 20.0 6.0 0.0 10.0 B 1
HETATM 30 O O2B . ATP B 104 ? 22.0 4.0 0.0 10.0 B 1
HETATM 31 CA CA . CA B 105 ? 41.0 3.5 0.0 10.0 B 1
HETATM 32 C C1 . NAG B 106 ? 2.0 0.5 0.0 10.0 B 1
HETATM 33 N N1 . IMD B 107 ? 2.0 0.5 0.0 10.0 B 1
HETATM 34 S S1 . 2ME B 108 ? 2.0 0.5 0.0 10.0 B 1
";
    let chains = parse_mmcif_bytes(cif, Some("1val.cif")).expect("parse");
    assert_eq!(chains.len(), 1);
    let codes: Vec<&str> = chains[0]
        .bound_cofactors
        .iter()
        .map(pvault_core::types::CofactorCode::as_str)
        .collect();
    assert!(
        codes.contains(&"ZN"),
        "3-Cys tetrahedral ZN must be kept: {codes:?}"
    );
    assert!(
        codes.contains(&"MG"),
        "ATP-coordinated catalytic MG must be kept: {codes:?}"
    );
    assert!(codes.contains(&"ATP"), "ATP must be kept: {codes:?}");
    assert!(codes.contains(&"2ME"), "2ME must be preserved: {codes:?}");
    assert!(
        !codes.contains(&"CA"),
        "2-contact surface crystal CA without co-ligand must be rejected: {codes:?}"
    );
    assert!(
        !codes.contains(&"NAG"),
        "BioLiP2 artifact NAG must be stripped: {codes:?}"
    );
    assert!(
        !codes.contains(&"IMD"),
        "BioLiP2 artifact IMD must be stripped: {codes:?}"
    );
    assert!(
        !chains[0].cofactor_contact_positions.contains(&5),
        "Residue 6 (idx 5) touching only 1-contact surface ZN 102 must NOT be marked as cofactor contact: {:?}",
        chains[0].cofactor_contact_positions
    );
    assert!(
        !chains[0].cofactor_contact_positions.contains(&4),
        "Residue 5 (idx 4) touching only surface CA 105 must NOT be marked as cofactor contact: {:?}",
        chains[0].cofactor_contact_positions
    );
}

#[test]
fn test_entry_wide_interchain_zn_interface_and_afdb_v6_isoforms_and_seqres() {
    // 1. Entry-wide Model-1 inter-chain interface ZN: 2 Cys on chain A + 2 His on chain B within 2.3 A -> KEPT!
    let inter_cif = br"data_1INT
_entity_poly.entity_id 1
_entity_poly.pdbx_strand_id A,B
_entity_poly.pdbx_seq_one_letter_code_can AAAAAAAAAAAAAAAAAAAACCCCCCCCCCCCCCCCCCCCCCCCCCCCCC
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 21 ? 0.0 0.0 0.0 10.0 A 1
ATOM 2 C CA . CYS A 21 ? 1.4 0.0 0.0 10.0 A 1
ATOM 3 C C . CYS A 21 ? 2.0 1.4 0.0 10.0 A 1
ATOM 4 S SG . CYS A 21 ? 2.0 0.0 0.0 10.0 A 1
ATOM 5 N N . CYS A 22 ? 3.3 1.5 0.0 10.0 A 1
ATOM 6 C CA . CYS A 22 ? 4.0 2.8 0.0 10.0 A 1
ATOM 7 C C . CYS A 22 ? 5.5 2.7 0.0 10.0 A 1
ATOM 8 S SG . CYS A 22 ? -2.0 0.0 0.0 10.0 A 1
ATOM 9 N N . HIS B 21 ? 0.0 5.0 0.0 10.0 B 1
ATOM 10 C CA . HIS B 21 ? 1.4 5.0 0.0 10.0 B 1
ATOM 11 C C . HIS B 21 ? 2.0 6.4 0.0 10.0 B 1
ATOM 12 N NE2 . HIS B 21 ? 0.0 2.0 0.0 10.0 B 1
ATOM 13 N N . HIS B 22 ? 3.3 6.5 0.0 10.0 B 1
ATOM 14 C CA . HIS B 22 ? 4.0 7.8 0.0 10.0 B 1
ATOM 15 C C . HIS B 22 ? 5.5 7.7 0.0 10.0 B 1
ATOM 16 N NE2 . HIS B 22 ? 0.0 -2.0 0.0 10.0 B 1
HETATM 17 ZN ZN . ZN C 201 ? 0.0 0.0 0.0 10.0 C 1
";
    let chains = parse_mmcif_bytes(inter_cif, Some("1int.cif")).expect("parse");
    assert_eq!(chains.len(), 2);
    assert!(
        chains[0].bound_cofactors.iter().any(|c| c.as_str() == "ZN"),
        "Inter-chain ZN (2 Cys A + 2 His B) must pass entry-wide valence on chain A"
    );
    assert!(
        chains[1].bound_cofactors.iter().any(|c| c.as_str() == "ZN"),
        "Inter-chain ZN (2 Cys A + 2 His B) must pass entry-wide valence on chain B"
    );
    // mmCIF seqres_n_lead = label_seq_id(21) - 1 = 20, full_chain_len = 50
    assert_eq!(chains[0].full_chain_len, 50);
    assert_eq!(chains[0].seqres_n_lead, 20);
}

#[test]
fn test_afdb_v6_isoforms_and_legacy_pdb_seqres() {
    // 1. AFDB v6 reviewed isoform parsing & non-collision with bare canonical P08644
    assert_eq!(
        parse_alphafold_identifier("AF-P08644-2-F1-model_v6.cif.gz"),
        Some(("P08644-2", AlphaFoldFragmentId::CANONICAL_F1))
    );
    assert_eq!(
        parse_alphafold_identifier("AF-P08644-2-F2-model_v6.cif.gz"),
        Some(("P08644-2", AlphaFoldFragmentId::new(2).unwrap()))
    );
    for bad in [
        "AF-P08644--F1-model_v6",
        "AF-P08644-0-F1-model_v6",
        "AF-P08644-abc-F1-model_v6",
        "AF-P08644-2-3-F1-model_v6",
        "AF--2-F1-model_v6",
    ] {
        assert_eq!(
            parse_alphafold_identifier(bad),
            None,
            "malformed AFDB isoform '{bad}' must be rejected"
        );
    }
    let afdb_iso_cif = br"data_AF-P08644-2-F1
_struct_ref.db_name UNP
_struct_ref.db_code TEST_HUMAN
_struct_ref.pdbx_db_accession P08644
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 95.0 A 1
ATOM 2 C CA . ALA A 1 ? 1.4 0.0 0.0 95.0 A 1
ATOM 3 C C . ALA A 1 ? 2.0 1.4 0.0 95.0 A 1
ATOM 4 N N . GLY A 2 ? 3.3 1.5 0.0 95.0 A 1
ATOM 5 C CA . GLY A 2 ? 4.0 2.8 0.0 95.0 A 1
ATOM 6 C C . GLY A 2 ? 5.5 2.7 0.0 95.0 A 1
";
    let iso_chains = parse_mmcif_bytes(afdb_iso_cif, Some("AF-P08644-2-F1-model_v6.cif.gz"))
        .expect("parse isoform");
    assert_eq!(iso_chains[0].primary_accession, "P08644-2");
    assert_eq!(
        iso_chains[0].secondary_entry_code, None,
        "Isoform entry must NOT claim canonical TEST_HUMAN / P08644 secondary code"
    );

    // 3. Legacy .pdb SEQRES unique prefix match -> seqres_n_lead = 3; absent SEQRES -> fail closed to 0
    let pdb_with_seqres = concat!(
        "SEQRES   1 A    8  GLY SER HIS MET ALA CYS ASP GLU\n",
        "ATOM      1  N   MET A 104       0.000   0.000   0.000  1.00 20.00           N\n",
        "ATOM      2  CA  MET A 104       1.450   0.000   0.000  1.00 20.00           C\n",
        "ATOM      3  C   MET A 104       2.000   1.400   0.000  1.00 20.00           C\n",
        "ATOM      4  N   ALA A 105       3.300   1.500   0.000  1.00 20.00           N\n",
        "ATOM      5  CA  ALA A 105       4.000   2.800   0.000  1.00 20.00           C\n",
        "ATOM      6  C   ALA A 105       5.500   2.700   0.000  1.00 20.00           C\n",
        "ATOM      7  N   CYS A 106       6.500   2.700   0.000  1.00 20.00           N\n",
        "ATOM      8  CA  CYS A 106       7.500   3.700   0.000  1.00 20.00           C\n",
        "ATOM      9  C   CYS A 106       8.900   3.700   0.000  1.00 20.00           C\n",
    );
    let pdb_chains = parse_pdb_bytes(pdb_with_seqres.as_bytes(), Some("1seq.pdb")).expect("pdb");
    assert_eq!(pdb_chains[0].full_chain_len, 8);
    assert_eq!(pdb_chains[0].seqres_full_len, 8);
    assert_eq!(pdb_chains[0].seqres_n_lead, 3);

    let pdb_no_seqres = pdb_with_seqres.split_once('\n').unwrap().1;
    let pdb_no_sr_chains =
        parse_pdb_bytes(pdb_no_seqres.as_bytes(), Some("1nos.pdb")).expect("pdb");
    assert_eq!(pdb_no_sr_chains[0].full_chain_len, 0);
    assert_eq!(pdb_no_sr_chains[0].seqres_full_len, 0);
    assert_eq!(pdb_no_sr_chains[0].seqres_n_lead, 0);

    // 4. Ambiguous repeating-prefix legacy .pdb SEQRES must fail closed atomically to (0, 0)
    //    so downstream readers never hallucinate seqres_c_tail from full_chain_len - 0 - modeled_len.
    let pdb_ambig_seqres =
        format!("SEQRES   1 A    8  GLY MET ALA CYS MET ALA CYS GLU\n{pdb_no_seqres}");
    let pdb_ambig_chains =
        parse_pdb_bytes(pdb_ambig_seqres.as_bytes(), Some("1amb.pdb")).expect("pdb ambig");
    assert_eq!(pdb_ambig_chains[0].full_chain_len, 8);
    assert_eq!(pdb_ambig_chains[0].seqres_full_len, 0);
    assert_eq!(pdb_ambig_chains[0].seqres_n_lead, 0);
}

#[test]
fn test_mmcif_multi_entity_looped_src_gene_isolation() {
    // Multi-polymer-entity complex with looped `_entity_src_gen`: Entity 1 has gene `TP53`,
    // Entity 2 has `?` (no gene annotation). Entity 1's `GN=TP53` must NEVER bleed onto Chain B.
    let multi_loop_cif = br#"data_9TST
_entry.id 9TST
loop_
_entity.id
_entity.pdbx_description
1 "Cellular tumor antigen p53"
2 "Partner peptide without gene"
3 "ZINC ION"
loop_
_entity_poly.entity_id
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 A MAG
2 B ALA
loop_
_entity_src_gen.entity_id
_entity_src_gen.pdbx_gene_src_ncbi_taxonomy_id
_entity_src_gen.pdbx_gene_src_scientific_name
_entity_src_gen.pdbx_gene_src_gene
1 9606 "Homo sapiens" TP53
2 9606 "Homo sapiens" ?
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 20.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 20.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 20.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 20.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 20.0 A 1
ATOM 7 N N . ALA B 2 1 ? 10.0 0.0 0.0 20.0 B 1
ATOM 8 C CA . ALA B 2 1 ? 11.4 0.0 0.0 20.0 B 1
ATOM 9 C C . ALA B 2 1 ? 12.0 1.4 0.0 20.0 B 1
ATOM 10 N N . LEU B 2 2 ? 13.3 1.5 0.0 20.0 B 1
ATOM 11 C CA . LEU B 2 2 ? 14.0 2.8 0.0 20.0 B 1
ATOM 12 C C . LEU B 2 2 ? 15.5 2.7 0.0 20.0 B 1
"#;
    let chains = parse_mmcif_bytes(multi_loop_cif, Some("9tst.cif")).expect("multi loop");
    let chain_a = chains
        .iter()
        .find(|c| c.primary_accession == "9TST_A")
        .expect("chain A");
    let chain_b = chains
        .iter()
        .find(|c| c.primary_accession == "9TST_B")
        .expect("chain B");
    assert!(
        chain_a.description.contains("GN=TP53"),
        "Entity 1 must retain GN=TP53: {}",
        chain_a.description
    );
    assert!(
        !chain_b.description.contains("GN="),
        "Entity 2 must NOT inherit Entity 1's GN=TP53: {}",
        chain_b.description
    );
}

#[test]
fn test_mmcif_multi_entity_scalar_src_nat_gene_isolation() {
    // Multi-polymer-entity complex with scalar `_entity_src_nat` bound to `entity_id = 1`:
    // Entity 1 receives `GN=NAT1`, Entity 2 must NOT inherit `GN=NAT1`.
    let multi_scalar_cif = br#"data_9SCL
_entry.id 9SCL
loop_
_entity.id
_entity.pdbx_description
1 "Natural enzyme"
2 "Unannotated partner"
loop_
_entity_poly.entity_id
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 A MA
2 B AL
_entity_src_nat.entity_id 1
_entity_src_nat.pdbx_ncbi_taxonomy_id 9606
_entity_src_nat.pdbx_organism_scientific "Homo sapiens"
_entity_src_nat.gene_src_gene NAT1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 20.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 20.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 20.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 20.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 20.0 A 1
ATOM 7 N N . ALA B 2 1 ? 10.0 0.0 0.0 20.0 B 1
ATOM 8 C CA . ALA B 2 1 ? 11.4 0.0 0.0 20.0 B 1
ATOM 9 C C . ALA B 2 1 ? 12.0 1.4 0.0 20.0 B 1
ATOM 10 N N . LEU B 2 2 ? 13.3 1.5 0.0 20.0 B 1
ATOM 11 C CA . LEU B 2 2 ? 14.0 2.8 0.0 20.0 B 1
ATOM 12 C C . LEU B 2 2 ? 15.5 2.7 0.0 20.0 B 1
"#;
    let sc_chains = parse_mmcif_bytes(multi_scalar_cif, Some("9scl.cif")).expect("multi scalar");
    let sc_a = sc_chains
        .iter()
        .find(|c| c.primary_accession == "9SCL_A")
        .expect("chain A");
    let sc_b = sc_chains
        .iter()
        .find(|c| c.primary_accession == "9SCL_B")
        .expect("chain B");
    assert!(sc_a.description.contains("GN=NAT1"));
    assert!(!sc_b.description.contains("GN="));
}

#[test]
fn test_mmcif_monomeric_single_polymer_with_ligands_retains_entry_gene_fallback() {
    // Monomeric single-polymer-entity PDB with ligand + water non-polymer entities (3 total
    // `_entity` rows, 1 polymer entity) MUST retain entry-level gene fallback.
    let mono_with_ligands_cif = br#"data_9MNO
_entry.id 9MNO
loop_
_entity.id
_entity.pdbx_description
1 "Monomeric kinase"
2 "ZINC ION"
3 "water"
loop_
_entity_poly.entity_id
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 A MA
_entity_src_gen.pdbx_gene_src_gene MONO1
_entity_src_gen.pdbx_gene_src_ncbi_taxonomy_id 9606
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 20.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 20.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 20.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 20.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 20.0 A 1
"#;
    let mono_chains =
        parse_mmcif_bytes(mono_with_ligands_cif, Some("9mno.cif")).expect("mono with ligands");
    assert_eq!(mono_chains.len(), 1);
    assert!(
        mono_chains[0].description.contains("GN=MONO1"),
        "Monomeric PDB with ligand/water entities must retain GN=MONO1: {}",
        mono_chains[0].description
    );
}

#[test]
fn d3_3_multi_entity_mmcif_loop_dbref_isolation() {
    // Multi-entity mmCIF loop_ (1N8Z-like: Fab Light A + Fab Heavy B unmapped; Antigen C -> P04626 span 23)
    let fab_antigen_loop_cif = br#"data_9FAB
_entry.id 9FAB
loop_
_entity.id
_entity.pdbx_description
1 "Antibody light chain"
2 "Antibody heavy chain"
3 "Receptor tyrosine-protein kinase erbB-2"
loop_
_entity_poly.entity_id
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 A MA
2 B ML
3 C MV
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
1 1 PDB 9FAB 9FAB
2 2 PDB 9FAB 9FAB
3 3 UNP ERBB2_HUMAN P04626
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.db_align_beg
1 1 A 1 1
2 2 B 1 1
3 3 C 1 23
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 20.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 20.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 20.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 20.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 20.0 A 1
ATOM 7 N N . MET B 2 1 ? 10.0 0.0 0.0 20.0 B 1
ATOM 8 C CA . MET B 2 1 ? 11.4 0.0 0.0 20.0 B 1
ATOM 9 C C . MET B 2 1 ? 12.0 1.4 0.0 20.0 B 1
ATOM 10 N N . LEU B 2 2 ? 13.3 1.5 0.0 20.0 B 1
ATOM 11 C CA . LEU B 2 2 ? 14.0 2.8 0.0 20.0 B 1
ATOM 12 C C . LEU B 2 2 ? 15.5 2.7 0.0 20.0 B 1
ATOM 13 N N . MET C 3 1 ? 20.0 0.0 0.0 20.0 C 1
ATOM 14 C CA . MET C 3 1 ? 21.4 0.0 0.0 20.0 C 1
ATOM 15 C C . MET C 3 1 ? 22.0 1.4 0.0 20.0 C 1
ATOM 16 N N . VAL C 3 2 ? 23.3 1.5 0.0 20.0 C 1
ATOM 17 C CA . VAL C 3 2 ? 24.0 2.8 0.0 20.0 C 1
ATOM 18 C C . VAL C 3 2 ? 25.5 2.7 0.0 20.0 C 1
"#;
    let chains = parse_mmcif_bytes(fab_antigen_loop_cif, Some("9fab.cif")).expect("parse 9fab");
    let ch_a = chains
        .iter()
        .find(|c| c.primary_accession == "9FAB_A")
        .expect("A");
    let ch_b = chains
        .iter()
        .find(|c| c.primary_accession == "9FAB_B")
        .expect("B");
    let ch_c = chains
        .iter()
        .find(|c| c.primary_accession == "9FAB_C")
        .expect("C");
    assert_eq!(ch_c.secondary_entry_code.as_deref(), Some("P04626"));
    assert_eq!(ch_c.models[0].span_start_1based, 23);
    assert!(ch_c.models[0].has_explicit_db_align);
    assert!(
        ch_a.secondary_entry_code.is_none(),
        "Unmapped Fab Light A must NOT inherit antigen P04626: {:?}",
        ch_a.secondary_entry_code
    );
    assert!(
        ch_b.secondary_entry_code.is_none(),
        "Unmapped Fab Heavy B must NOT inherit antigen P04626: {:?}",
        ch_b.secondary_entry_code
    );
    assert_ne!(ch_a.models[0].span_start_1based, 23);
    assert_ne!(ch_b.models[0].span_start_1based, 23);
}

#[test]
fn d3_3_multi_entity_mmcif_scalar_and_pdb_dbref_isolation() {
    // 1. Multi-entity mmCIF with single-row scalar _struct_ref / _struct_ref_seq mapped ONLY to entity 2 / chain B
    let scalar_sref_cif = br#"data_9SSR
_entry.id 9SSR
loop_
_entity.id
_entity.pdbx_description
1 "Engineered nanobody"
2 "Human target antigen"
loop_
_entity_poly.entity_id
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 A MA
2 B MV
_struct_ref.id 1
_struct_ref.entity_id 2
_struct_ref.db_name UNP
_struct_ref.db_code ERBB2_HUMAN
_struct_ref.pdbx_db_accession P04626
_struct_ref_seq.ref_id 1
_struct_ref_seq.pdbx_strand_id B
_struct_ref_seq.seq_align_beg 1
_struct_ref_seq.db_align_beg 23
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 20.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 20.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 20.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 20.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 20.0 A 1
ATOM 7 N N . MET B 2 1 ? 10.0 0.0 0.0 20.0 B 1
ATOM 8 C CA . MET B 2 1 ? 11.4 0.0 0.0 20.0 B 1
ATOM 9 C C . MET B 2 1 ? 12.0 1.4 0.0 20.0 B 1
ATOM 10 N N . VAL B 2 2 ? 13.3 1.5 0.0 20.0 B 1
ATOM 11 C CA . VAL B 2 2 ? 14.0 2.8 0.0 20.0 B 1
ATOM 12 C C . VAL B 2 2 ? 15.5 2.7 0.0 20.0 B 1
"#;
    let s_chains = parse_mmcif_bytes(scalar_sref_cif, Some("9ssr.cif")).expect("parse 9ssr");
    let s_a = s_chains
        .iter()
        .find(|c| c.primary_accession == "9SSR_A")
        .expect("A");
    let s_b = s_chains
        .iter()
        .find(|c| c.primary_accession == "9SSR_B")
        .expect("B");
    assert_eq!(s_b.secondary_entry_code.as_deref(), Some("P04626"));
    assert_eq!(s_b.models[0].span_start_1based, 23);
    assert!(
        s_a.secondary_entry_code.is_none(),
        "Scalar _struct_ref on entity 2 must NOT contaminate unmapped entity 1 chain A: {:?}",
        s_a.secondary_entry_code
    );
}

#[test]
fn d3_3_multi_entity_legacy_pdb_dbref_isolation() {
    // Legacy PDB multi-chain DBREF isolation (only chain C mapped to UNP P04626)
    let pdb_multi = concat!(
        "HEADER    IMMUNE SYSTEM                           01-JAN-26   9PBF              \n",
        "DBREF  9PBF C    1     2  UNP    P04626   ERBB2_HUMAN     23     24             \n",
        "ATOM      1  N   MET A   1       0.000   0.000   0.000  1.00 20.00           N  \n",
        "ATOM      2  CA  MET A   1       1.400   0.000   0.000  1.00 20.00           C  \n",
        "ATOM      3  C   MET A   1       2.000   1.400   0.000  1.00 20.00           C  \n",
        "ATOM      4  N   ALA A   2       3.300   1.500   0.000  1.00 20.00           N  \n",
        "ATOM      5  CA  ALA A   2       4.000   2.800   0.000  1.00 20.00           C  \n",
        "ATOM      6  C   ALA A   2       5.500   2.700   0.000  1.00 20.00           C  \n",
        "TER                                                                             \n",
        "ATOM      7  N   MET C   1      20.000   0.000   0.000  1.00 20.00           N  \n",
        "ATOM      8  CA  MET C   1      21.400   0.000   0.000  1.00 20.00           C  \n",
        "ATOM      9  C   MET C   1      22.000   1.400   0.000  1.00 20.00           C  \n",
        "ATOM     10  N   VAL C   2      23.300   1.500   0.000  1.00 20.00           N  \n",
        "ATOM     11  CA  VAL C   2      24.000   2.800   0.000  1.00 20.00           C  \n",
        "ATOM     12  C   VAL C   2      25.500   2.700   0.000  1.00 20.00           C  \n",
        "END                                                                             \n",
    );
    let p_chains = parse_pdb_bytes(pdb_multi.as_bytes(), Some("pdb9pbf.ent")).expect("parse 9pbf");
    let p_a = p_chains
        .iter()
        .find(|c| c.primary_accession == "9PBF_A")
        .expect("A");
    let p_c = p_chains
        .iter()
        .find(|c| c.primary_accession == "9PBF_C")
        .expect("C");
    assert_eq!(p_c.secondary_entry_code.as_deref(), Some("P04626"));
    assert_eq!(p_c.models[0].span_start_1based, 23);
    assert!(
        p_a.secondary_entry_code.is_none(),
        "Legacy PDB chain A without DBREF must NOT inherit chain C's P04626: {:?}",
        p_a.secondary_entry_code
    );
}

#[test]
fn d3_3_single_entity_afdb_fragment_preserves_scalar_ref_align() {
    // Single-entity AlphaFoldDB/ModelCIF fragment (AF-Q8WZ42-F2) carrying scalar `_struct_ref.*`
    // (`db_name = UNP`) alongside `_ma_target_ref_db_details.seq_db_align_begin = 201` without
    // `_struct_ref_seq.pdbx_strand_id` MUST preserve canonical `span_start_1based == 201`.
    let afdb_frag_cif = br"data_AF-Q8WZ42-F2-model_v4
_entry.id AF-Q8WZ42-F2-model_v4
_struct_ref.id 1
_struct_ref.entity_id 1
_struct_ref.db_name UNP
_struct_ref.db_code TITIN_HUMAN
_struct_ref.pdbx_db_accession Q8WZ42
_ma_target_ref_db_details.db_name UNP
_ma_target_ref_db_details.db_code TITIN_HUMAN
_ma_target_ref_db_details.db_accession Q8WZ42
_ma_target_ref_db_details.seq_db_align_begin 201
_ma_target_ref_db_details.seq_db_align_end 202
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 1 ? 0.0 0.0 0.0 92.0 A 1
ATOM 2 C CA . MET A 1 1 ? 1.4 0.0 0.0 92.0 A 1
ATOM 3 C C . MET A 1 1 ? 2.0 1.4 0.0 92.0 A 1
ATOM 4 N N . ALA A 1 2 ? 3.3 1.5 0.0 92.0 A 1
ATOM 5 C CA . ALA A 1 2 ? 4.0 2.8 0.0 92.0 A 1
ATOM 6 C C . ALA A 1 2 ? 5.5 2.7 0.0 92.0 A 1
";
    let chains = parse_mmcif_bytes(afdb_frag_cif, Some("AF-Q8WZ42-F2-model_v4.cif"))
        .expect("parse AFDB fragment");
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0].primary_accession, "Q8WZ42-F2");
    assert_eq!(
        chains[0].models[0].span_start_1based, 201,
        "Single-entity AFDB fragment with scalar _struct_ref (UNP) must preserve _ma_target_ref_db_details.seq_db_align_begin"
    );
    assert!(chains[0].models[0].has_explicit_db_align);
}

#[test]
fn wave1b_pdb_and_mmcif_ingest_exclude_polymer_terminal_caps_nh2_ace_nme_for() {
    // mmCIF with NH2, ACE, NME, FOR terminal caps right next to backbone atoms + true ZN ligand.
    let cif = br"data_1CAP
_entry.id 1CAP
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 10.000 10.000 10.000 20.00 1
ATOM 2 C CA . CYS A 1 ? 11.458 10.000 10.000 20.00 1
ATOM 3 C C . CYS A 1 ? 12.009 11.420 10.000 20.00 1
ATOM 4 S SG . CYS A 1 ? 11.500 10.000 11.800 20.00 1
ATOM 5 N N . CYS A 2 ? 13.330 11.540 10.000 20.00 1
ATOM 6 C CA . CYS A 2 ? 13.980 12.840 10.000 20.00 1
ATOM 7 C C . CYS A 2 ? 15.490 12.710 10.000 20.00 1
ATOM 8 S SG . CYS A 2 ? 12.500 11.000 14.000 20.00 1
ATOM 9 N N . HIS A 3 ? 16.000 13.500 11.000 20.00 1
ATOM 10 C CA . HIS A 3 ? 16.500 14.500 12.000 20.00 1
ATOM 11 C C . HIS A 3 ? 17.500 15.500 12.000 20.00 1
ATOM 12 N NE2 . HIS A 3 ? 11.500 11.500 14.800 20.00 1
HETATM 13 N N . NH2 A 101 ? 15.800 12.710 10.000 25.00 1
HETATM 14 C CH3 . ACE A 102 ? 9.500 10.000 10.000 25.00 1
HETATM 15 N N . NME A 103 ? 16.000 12.710 10.500 25.00 1
HETATM 16 C C . FOR A 104 ? 9.800 10.500 10.000 25.00 1
HETATM 17 ZN ZN . ZN A 105 ? 11.500 10.000 14.000 25.00 1
";
    let cif_chains = parse_structure_bytes(cif, Some("1cap.cif")).expect("parse mmCIF");
    assert_eq!(cif_chains.len(), 1);
    assert_eq!(
        cif_chains[0].bound_cofactors,
        vec![CofactorCode::from_ascii_trimmed("ZN").expect("ZN")],
        "mmCIF ingest must exclude NH2/ACE/NME/FOR terminal caps while preserving ZN"
    );

    // PDB with NH2, ACE, NME, FOR terminal caps + true HEM ligand.
    let pdb = "\
HEADER    HYDROLASE                               01-JAN-26   1CAP
ATOM      1  N   CYS A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  CYS A   1      11.458  10.000  10.000  1.00 20.00           C
ATOM      3  C   CYS A   1      12.009  11.420  10.000  1.00 20.00           C
ATOM      4  N   ALA A   2      13.330  11.540  10.000  1.00 20.00           N
ATOM      5  CA  ALA A   2      13.980  12.840  10.000  1.00 20.00           C
ATOM      6  C   ALA A   2      15.490  12.710  10.000  1.00 20.00           C
HETATM    7  N   NH2 A 101      15.800  12.710  10.000  1.00 25.00           N
HETATM    8  CH3 ACE A 102       9.500  10.000  10.000  1.00 25.00           C
HETATM    9  N   NME A 103      16.000  12.710  10.500  1.00 25.00           N
HETATM   10  C   FOR A 104       9.800  10.500  10.000  1.00 25.00           C
HETATM   11 FE   HEM A 105      12.000  10.000  12.200  1.00 25.00          FE
END
";
    let pdb_chains = parse_structure_bytes(pdb.as_bytes(), Some("1cap.pdb")).expect("parse PDB");
    assert_eq!(pdb_chains.len(), 1);
    assert_eq!(
        pdb_chains[0].bound_cofactors,
        vec![CofactorCode::from_ascii_trimmed("HEM").expect("HEM")],
        "PDB ingest must exclude NH2/ACE/NME/FOR terminal caps while preserving HEM"
    );
}

#[test]
fn test_cofactor_prefilter_captures_extended_arg_nh2_and_tyr_oh_metal() {
    // Extended Arg NH2 at d(CA, HEM) = 11.5 Å and d(NH2, HEM) = 3.2 Å (previously dropped by 8.5/9.5 Å prefilter)
    let pdb_arg = "\
HEADER    COFACTOR REACH                          01-JAN-26   1ARG
ATOM      1  N   ARG A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ARG A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ARG A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  NH2 ARG A   1       9.758   0.000   0.000  1.00 20.00           N
ATOM      5  N   ALA A   2       3.330   1.540   0.000  1.00 20.00           N
ATOM      6  CA  ALA A   2       3.980   2.840   0.000  1.00 20.00           C
ATOM      7  C   ALA A   2       5.490   2.710   0.000  1.00 20.00           C
TER
HETATM    8  FE  HEM A 201      12.958   0.000   0.000  1.00 25.00          FE
END
";
    let chains = parse_pdb_bytes(pdb_arg.as_bytes(), Some("1arg.pdb")).expect("parse 1arg");
    assert_eq!(chains.len(), 1);
    assert_eq!(
        chains[0].bound_cofactors,
        vec![CofactorCode::from_ascii_trimmed("HEM").expect("HEM")]
    );
    assert_eq!(chains[0].cofactor_contact_positions, vec![0]);

    // Extended Tyr OH at d(CA, ZN) = 10.1 Å and d(OH, ZN) = 2.4 Å + 2 other protein ligands
    let pdb_zn = "\
HEADER    METAL REACH                             01-JAN-26   1ZNR
ATOM      1  N   TYR A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  TYR A   1       1.000   0.000   0.000  1.00 20.00           C
ATOM      3  C   TYR A   1       1.500   1.400   0.000  1.00 20.00           C
ATOM      4  OH  TYR A   1       8.700   0.000   0.000  1.00 20.00           O
ATOM      5  N   HIS A   2       8.000   3.000   0.000  1.00 20.00           N
ATOM      6  CA  HIS A   2       9.000   3.000   0.000  1.00 20.00           C
ATOM      7  C   HIS A   2      10.000   4.000   0.000  1.00 20.00           C
ATOM      8  NE2 HIS A   2      11.100   2.100   0.000  1.00 20.00           N
ATOM      9  N   CYS A   3      12.000  -3.000   0.000  1.00 20.00           N
ATOM     10  CA  CYS A   3      12.000  -2.000   0.000  1.00 20.00           C
ATOM     11  C   CYS A   3      13.000  -2.000   0.000  1.00 20.00           C
ATOM     12  SG  CYS A   3      11.100  -2.200   0.000  1.00 20.00           S
TER
HETATM   13 ZN    ZN A 301      11.100   0.000   0.000  1.00 25.00          ZN
END
";
    let zn_chains = parse_pdb_bytes(pdb_zn.as_bytes(), Some("1znr.pdb")).expect("parse 1znr");
    assert_eq!(zn_chains.len(), 1);
    assert_eq!(
        zn_chains[0].bound_cofactors,
        vec![CofactorCode::from_ascii_trimmed("ZN").expect("ZN")],
        "Tyr OH at d(CA, ZN) = 10.1 Å must count as 3rd ZN coordination donor"
    );
}

fn minimal_af_cif_with_qa_header(entry_id: &str, qa_header: &str) -> String {
    format!(
        "data_{entry_id}\n{qa_header}\n\
loop_\n\
_atom_site.group_PDB\n\
_atom_site.label_atom_id\n\
_atom_site.label_comp_id\n\
_atom_site.auth_asym_id\n\
_atom_site.label_seq_id\n\
_atom_site.Cartn_x\n\
_atom_site.Cartn_y\n\
_atom_site.Cartn_z\n\
_atom_site.B_iso_or_equiv\n\
ATOM N ALA A 1 0.0 0.0 0.0 0.0\n\
ATOM CA ALA A 1 1.458 0.0 0.0 0.0\n\
ATOM C ALA A 1 2.009 1.420 0.0 0.0\n\
ATOM N GLY A 2 3.330 1.540 0.0 0.0\n\
ATOM CA GLY A 2 3.980 2.840 0.0 0.0\n\
ATOM C GLY A 2 5.490 2.710 0.0 0.0\n"
    )
}

#[test]
fn test_fractional_plddt_and_ma_qa_metric_filtering_single_source() {
    // 1. ESMFold / Boltz fractional [0.0, 1.0] per-residue pLDDT scales cleanly to 0..=100
    let q_frac = quantize_chain_quality(&[0.85, 0.92, 0.78], None, false);
    assert_eq!(q_frac.quality_q, vec![85, 92, 78]);
    assert_eq!(q_frac.col0_mean_q, 85);
    assert_eq!(q_frac.col1_worst_q, 78);

    // Experimental chain with B <= 1.0 must NOT rescale by 100
    let q_exp = quantize_chain_quality(&[0.5, 1.0], None, true);
    assert_eq!(q_exp.quality_q, vec![1, 2]);

    // 2. ModelCIF `_ma_qa_metric_global` BEFORE `_ma_qa_metric`: ignores pTM (metric 1) and
    //    QMEANDisCo (metric 2), selects pLDDT (metric 3) and scales [0, 1] -> [0, 100] once.
    let cif_multi_qa = minimal_af_cif_with_qa_header(
        "AF-P12345-F1",
        "loop_\n_ma_qa_metric_global.metric_id\n_ma_qa_metric_global.model_id\n_ma_qa_metric_global.metric_value\n\
1 1 0.77\n2 1 0.65\n3 1 0.89\n#\n\
loop_\n_ma_qa_metric.id\n_ma_qa_metric.name\n_ma_qa_metric.type\n\
1 pTM pTM\n2 QMEANDisCo QMEANDisCo\n3 pLDDT pLDDT\n#",
    );
    let chains =
        parse_mmcif_bytes(cif_multi_qa.as_bytes(), Some("AF-P12345-F1.cif")).expect("parse");
    assert_eq!(chains.len(), 1);
    let gp = chains[0].models[0]
        .global_plddt_override
        .expect("pLDDT metric must be selected");
    assert!((gp - 89.0).abs() < 1e-4, "expected 89.0, got {gp}");
    let q = chains[0].models[0].quantize_quality(chains[0].source);
    assert_eq!(q.col0_mean_q, 89);

    // 3. Monotonicity check: fractional global pLDDT = 0.01 scales ONCE to 1.0 (NOT double-scaled to 100.0)
    let cif_low = minimal_af_cif_with_qa_header(
        "AF-P99999-F1",
        "_ma_qa_metric.id 1\n_ma_qa_metric.name pLDDT\n\
_ma_qa_metric_global.metric_id 1\n_ma_qa_metric_global.metric_value 0.01",
    );
    let low_chains =
        parse_mmcif_bytes(cif_low.as_bytes(), Some("AF-P99999-F1.cif")).expect("parse low");
    let low_q = low_chains[0].models[0].quantize_quality(low_chains[0].source);
    assert_eq!(
        low_q.col0_mean_q, 1,
        "0.01 fractional global pLDDT must scale once to 1, never double-scale to 100"
    );

    // 4. File with ONLY pTM (no pLDDT metric in `_ma_qa_metric`) must leave global_plddt = None
    let cif_ptm_only = minimal_af_cif_with_qa_header(
        "AF-P88888-F1",
        "_ma_qa_metric.id 1\n_ma_qa_metric.name pTM\n\
_ma_qa_metric_global.metric_id 1\n_ma_qa_metric_global.metric_value 0.82",
    );
    let ptm_chains =
        parse_mmcif_bytes(cif_ptm_only.as_bytes(), Some("AF-P88888-F1.cif")).expect("parse ptm");
    assert!(
        ptm_chains[0].models[0].global_plddt_override.is_none(),
        "pTM-only _ma_qa_metric_global must not populate global_plddt"
    );
}

#[test]
fn test_pdb_ter_free_aa_hetatm_dbref12_remark350_and_author_intact_peptide_guard() {
    let pdb = "\
HEADER    ANTIBODY DIMER                          01-JAN-26   1TST
REMARK 350 BIOMOLECULE: 1
REMARK 350 APPLY THE FOLLOWING TO CHAINS: A
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
REMARK 350   BIOMT1   2 -1.000000  0.000000  0.000000       20.00000
REMARK 350   BIOMT2   2  0.000000 -1.000000  0.000000        0.00000
REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000        0.00000
DBREF1 1TST A  100  106  UNP                   TEST_HUMAN
DBREF2 1TST A     A0A024RBG1                        50          56
ATOM      1  N   ALA A 100      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A 100      11.458  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A 100      12.009  11.420  10.000  1.00 20.00           C
HETATM    4  N   MSE A 105      13.330  11.540  10.000  1.00 20.00           N
HETATM    5  CA  MSE A 105      13.980  12.840  10.000  1.00 20.00           C
HETATM    6  C   MSE A 105      15.490  12.710  10.000  1.00 20.00           C
ATOM      7  N   VAL A 115      35.000  12.710  10.000  1.00 20.00           N
ATOM      8  CA  VAL A 115      36.458  12.710  10.000  1.00 20.00           C
ATOM      9  C   VAL A 115      37.009  14.130  10.000  1.00 20.00           C
TER      10      VAL A 115
HETATM   11  N   GLY A 501      14.000  14.000  14.000  1.00 30.00           N
HETATM   12  CA  GLY A 501      15.400  14.000  14.000  1.00 30.00           C
HETATM   13  C   GLY A 501      16.000  15.400  14.000  1.00 30.00           C
END
";
    let chains = parse_pdb_bytes(pdb.as_bytes(), Some("1tst.pdb")).expect("parse 1tst");
    assert_eq!(chains.len(), 1);
    let ch = &chains[0];
    // DBREF1/DBREF2 resolved long accession + span_start_1based = 50
    assert_eq!(ch.secondary_entry_code.as_deref(), Some("A0A024RBG1"));
    assert_eq!(ch.models[0].span_start_1based, 50);
    assert!(ch.models[0].has_explicit_db_align);
    // Pre-TER MSE stays in polymer; post-TER free GLY ligand is NOT appended to polymer chain!
    assert_eq!(
        ch.models[0].residues,
        vec![Residue::A, Residue::M, Residue::V]
    );
    // AuthorResSeq intact peptide bond (100 -> 105 with d(C, N) = 1.33 Å) produces NO gap run;
    // physically broken 105 -> 115 (d(C, N) = 19.5 Å) DOES emit a gap run (missing = 9).
    assert_eq!(
        ch.models[0].gap_runs,
        vec![PolymerGapRun {
            atom_idx: 2,
            missing_residues: 9
        }]
    );
    // REMARK 350 BIOMOLECULE 1 dimer resolved into assembly1
    assert!(ch.assembly1.has_assembly1_meta);
    assert!(ch.assembly1.in_assembly1);
    assert_eq!(ch.assembly1.assembly1_homomer_copies, 2);
    assert_eq!(ch.assembly1.assembly1_total_chains, 2);
}

#[test]
fn test_altloc_microheterogeneity_occupancy_total_order_and_permutations() {
    // 1. All 6 permutations of {A@0.30 (ALA, B=42), B@0.00 (SER, B=30), C@0.70 (VAL, B=18)}
    //    must converge identically to C (VAL, B=18.0) in both .pdb and .cif!
    let confs = [
        ('A', "ALA", "0.30", "42.00"),
        ('B', "SER", "0.00", "30.00"),
        ('C', "VAL", "0.70", "18.00"),
    ];
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for p in perms {
        let mut pdb =
            String::from("HEADER    ALT TEST                                01-JAN-26   1ALT\n");
        let mut cif = String::from(
            "data_1ALT\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n",
        );
        for &ci in &p {
            use std::fmt::Write as _;
            let (alt, res3, occ, bf) = confs[ci];
            let _ = write!(
                pdb,
                "ATOM      1  N  {alt}{res3} A   1      10.000  10.000  10.000  {occ} {bf}           N\n\
                 ATOM      2  CA {alt}{res3} A   1      11.458  10.000  10.000  {occ} {bf}           C\n\
                 ATOM      3  C  {alt}{res3} A   1      12.009  11.420  10.000  {occ} {bf}           C\n"
            );
            let _ = write!(
                cif,
                "ATOM N {alt} {res3} A 1 10.000 10.000 10.000 {occ} {bf}\n\
                 ATOM CA {alt} {res3} A 1 11.458 10.000 10.000 {occ} {bf}\n\
                 ATOM C {alt} {res3} A 1 12.009 11.420 10.000 {occ} {bf}\n"
            );
        }
        pdb.push_str(
            "ATOM      4  N   GLY A   2      13.330  11.540  10.000  1.00 20.00           N\n\
             ATOM      5  CA  GLY A   2      13.980  12.840  10.000  1.00 20.00           C\n\
             ATOM      6  C   GLY A   2      15.490  12.710  10.000  1.00 20.00           C\nEND\n",
        );
        cif.push_str(
            "ATOM N . GLY A 2 13.330 11.540 10.000 1.00 20.00\n\
             ATOM CA . GLY A 2 13.980 12.840 10.000 1.00 20.00\n\
             ATOM C . GLY A 2 15.490 12.710 10.000 1.00 20.00\n",
        );
        let pdb_c = parse_pdb_bytes(pdb.as_bytes(), Some("1alt.pdb")).expect("pdb");
        let cif_c = parse_mmcif_bytes(cif.as_bytes(), Some("1alt.cif")).expect("cif");
        assert_eq!(pdb_c[0].models[0].residues, vec![Residue::V, Residue::G]);
        assert_eq!(cif_c[0].models[0].residues, vec![Residue::V, Residue::G]);
        assert!((pdb_c[0].models[0].raw_b_factors[0] - 18.0).abs() < 1e-4);
        assert!((cif_c[0].models[0].raw_b_factors[0] - 18.0).abs() < 1e-4);
    }

    // 2. Microheterogeneity B (SER, 0.50) seen before A (ALA, 0.50) upgrades residue to ALA;
    //    equal-occupancy C (VAL, 0.50) seen before B (SER, 0.50) picks B (SER);
    //    zero-occupancy ghost A (ALA, 0.00) loses to full-occupancy B (LEU, 1.00).
    let cif_ties = b"\
data_1TIE
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM N B SER A 1 0.0 0.0 0.0 0.50 25.0
ATOM CA B SER A 1 1.458 0.0 0.0 0.50 25.0
ATOM C B SER A 1 2.009 1.420 0.0 0.50 25.0
ATOM N A ALA A 1 0.0 0.0 0.0 0.50 15.0
ATOM CA A ALA A 1 1.458 0.0 0.0 0.50 15.0
ATOM C A ALA A 1 2.009 1.420 0.0 0.50 15.0
ATOM N C VAL A 2 3.330 1.540 0.0 0.50 28.0
ATOM CA C VAL A 2 3.980 2.840 0.0 0.50 28.0
ATOM C C VAL A 2 5.490 2.710 0.0 0.50 28.0
ATOM N B SER A 2 3.330 1.540 0.0 0.50 19.0
ATOM CA B SER A 2 3.980 2.840 0.0 0.50 19.0
ATOM C B SER A 2 5.490 2.710 0.0 0.50 19.0
ATOM N A ALA A 3 6.800 2.800 0.0 0.00 99.0
ATOM CA A ALA A 3 7.500 4.000 0.0 0.00 99.0
ATOM C A ALA A 3 9.000 4.000 0.0 0.00 99.0
ATOM N B LEU A 3 6.800 2.800 0.0 1.00 12.0
ATOM CA B LEU A 3 7.500 4.000 0.0 1.00 12.0
ATOM C B LEU A 3 9.000 4.000 0.0 1.00 12.0
";
    let ties = parse_mmcif_bytes(cif_ties, Some("1tie.cif")).expect("parse 1tie");
    assert_eq!(
        ties[0].models[0].residues,
        vec![Residue::A, Residue::S, Residue::L]
    );
    assert!((ties[0].models[0].raw_b_factors[0] - 15.0).abs() < 1e-4);
    assert!((ties[0].models[0].raw_b_factors[1] - 19.0).abs() < 1e-4);
    assert!((ties[0].models[0].raw_b_factors[2] - 12.0).abs() < 1e-4);
}

#[test]
fn test_chimeric_multi_segment_struct_ref_seq_unanchoring_and_collinear_permutation() {
    // 1. Single-entity 2RH1_A-style GPCR-T4L fusion chimera (P07550 + P00720 + P07550):
    //    must classify as ChimericMultiRef -> span_start_1based == 0, has_explicit_db_align == true
    //    (must NOT fall back to entry-level meta.ref_align = 29!).
    let cif_chimera = b"\
data_2RH1
_entry.id 2RH1
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
1 1 UNP ADRB2_HUMAN P07550
2 1 UNP ENLYS_BPT4 P00720
#
loop_
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_align_end
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.seq_db_align_end
_struct_ref_seq.pdbx_db_accession
1 A 1 200 29 228 P07550
2 A 201 361 2 162 P00720
1 A 362 473 263 374 P07550
#
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N ALA A 1 0.0 0.0 0.0
ATOM CA ALA A 1 1.458 0.0 0.0
ATOM C ALA A 1 2.009 1.420 0.0
ATOM N GLY A 2 3.330 1.540 0.0
ATOM CA GLY A 2 3.980 2.840 0.0
ATOM C GLY A 2 5.490 2.710 0.0
";
    let chim = parse_mmcif_bytes(cif_chimera, Some("2rh1.cif")).expect("parse 2rh1");
    assert_eq!(chim.len(), 1);
    assert_eq!(
        chim[0].models[0].span_start_1based, 0,
        "Chimeric ADRB2-T4L chain must be explicitly unanchored (span_start_1based == 0)"
    );
    assert!(
        chim[0].models[0].has_explicit_db_align,
        "Chimeric chain must set has_explicit_db_align = true so SIFTS does not overwrite with 29"
    );

    // 2. Out-of-order collinear single-UniProt segments + non-UniProt PDB cloning tag:
    //    must remain SingleMonotonicRef with span_start_1based == 29!
    let cif_collinear = b"\
data_1COL
_entry.id 1COL
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
1 1 UNP ADRB2_HUMAN P07550
2 1 PDB 1COL 1COL
#
loop_
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_align_end
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.seq_db_align_end
_struct_ref_seq.pdbx_db_accession
2 A 1 5 1 5 1COL
1 A 56 105 79 128 P07550
1 A 6 55 29 78 P07550
#
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N ALA A 6 0.0 0.0 0.0
ATOM CA ALA A 6 1.458 0.0 0.0
ATOM C ALA A 6 2.009 1.420 0.0
ATOM N GLY A 7 3.330 1.540 0.0
ATOM CA GLY A 7 3.980 2.840 0.0
ATOM C GLY A 7 5.490 2.710 0.0
";
    let col = parse_mmcif_bytes(cif_collinear, Some("1col.cif")).expect("parse 1col");
    assert_eq!(col[0].models[0].span_start_1based, 29);
    assert!(col[0].models[0].has_explicit_db_align);
    assert_eq!(col[0].secondary_entry_code.as_deref(), Some("P07550"));
}

#[test]
fn test_struct_ref_seq_before_struct_ref_table_order_invariance() {
    // Table-order invariance (`INV-S1B-7`): `_struct_ref_seq` BEFORE `_struct_ref` with
    // leading non-UniProt cloning-tag row (`2 A 1 5 1 5 1COL`) must match `_struct_ref`-first
    // bit-for-bit without latching `ce.ref_id = "2"` or dropping `P07550` / `ADRB2_HUMAN`.
    let cif_ref_first = b"\
data_1COL
_entry.id 1COL
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
1 1 UNP ADRB2_HUMAN P07550
2 1 PDB 1COL 1COL
#
loop_
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_align_end
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.seq_db_align_end
_struct_ref_seq.pdbx_db_accession
2 A 1 5 1 5 1COL
1 A 56 105 79 128 P07550
1 A 6 55 29 78 P07550
#
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N ALA A 6 0.0 0.0 0.0
ATOM CA ALA A 6 1.458 0.0 0.0
ATOM C ALA A 6 2.009 1.420 0.0
ATOM N GLY A 7 3.330 1.540 0.0
ATOM CA GLY A 7 3.980 2.840 0.0
ATOM C GLY A 7 5.490 2.710 0.0
";
    let cif_ref_seq_first = b"\
data_1COL
_entry.id 1COL
loop_
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_align_end
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.seq_db_align_end
_struct_ref_seq.pdbx_db_accession
2 A 1 5 1 5 1COL
1 A 56 105 79 128 P07550
1 A 6 55 29 78 P07550
#
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
1 1 UNP ADRB2_HUMAN P07550
2 1 PDB 1COL 1COL
#
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N ALA A 6 0.0 0.0 0.0
ATOM CA ALA A 6 1.458 0.0 0.0
ATOM C ALA A 6 2.009 1.420 0.0
ATOM N GLY A 7 3.330 1.540 0.0
ATOM CA GLY A 7 3.980 2.840 0.0
ATOM C GLY A 7 5.490 2.710 0.0
";
    let col = parse_mmcif_bytes(cif_ref_first, Some("1col.cif")).expect("parse ref first");
    let col_rev =
        parse_mmcif_bytes(cif_ref_seq_first, Some("1col.cif")).expect("parse ref_seq first");
    assert_eq!(col_rev[0].models[0].span_start_1based, 29);
    assert!(col_rev[0].models[0].has_explicit_db_align);
    assert_eq!(col_rev[0].secondary_entry_code.as_deref(), Some("P07550"));
    assert_eq!(
        col_rev[0].secondary_entry_code, col[0].secondary_entry_code,
        "_struct_ref_seq before _struct_ref must preserve UniProt accession P07550"
    );
    assert_eq!(
        col_rev[0].description, col[0].description,
        "_struct_ref_seq before _struct_ref must match description bit-for-bit"
    );
}

fn build_sec_test_mmcif(
    seq: &[Residue],
    atoms: &[crate::nerf::BackboneResidueAtoms],
    se_pos: [f32; 3],
) -> String {
    let mut cif = String::from(
        "data_9SEC\n_entry.id 9SEC\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let mut atom_id = 1u32;
    for (i, (&res, bb)) in seq.iter().zip(atoms.iter()).enumerate() {
        let comp = match res {
            Residue::G => "GLY",
            Residue::U => "SEC",
            _ => "ALA",
        };
        let group = if res == Residue::U { "HETATM" } else { "ATOM" };
        let seq_id = i + 1;
        for (sym, name, p) in [
            ("N", "N", bb.n),
            ("C", "CA", bb.ca),
            ("C", "C", bb.c),
            ("O", "O", bb.o),
        ] {
            use core::fmt::Write as _;
            let _ = writeln!(
                cif,
                "{group} {atom_id} {sym} {name} . {comp} A 1 {seq_id} ? {:.4} {:.4} {:.4} 18.0 A 1",
                p[0], p[1], p[2]
            );
            atom_id += 1;
        }
        if res != Residue::G {
            use core::fmt::Write as _;
            let _ = writeln!(
                cif,
                "{group} {atom_id} C CB . {comp} A 1 {seq_id} ? {:.4} {:.4} {:.4} 18.0 A 1",
                bb.cb[0], bb.cb[1], bb.cb[2]
            );
            atom_id += 1;
        }
        if res == Residue::U {
            use core::fmt::Write as _;
            let _ = writeln!(
                cif,
                "HETATM {atom_id} SE SE . SEC A 1 {seq_id} ? {:.4} {:.4} {:.4} 18.0 A 1",
                se_pos[0], se_pos[1], se_pos[2]
            );
            atom_id += 1;
        }
    }
    cif
}

#[test]
fn selenocysteine_sec_chimask_1_ingest_nerf_and_sidechain_roundtrip() {
    use crate::nerf::{AnchoredTorsionFrame, ChiMask, dihedral_angle, synthesize_ideal_backbone};
    use crate::sidechain::reconstruct_residue_heavy_atoms;

    // 1. Verify ChiMask::for_residue(Residue::U) == 1 (chi1 CB-SE only, zero wasted chi2 byte)
    assert_eq!(ChiMask::for_residue(Residue::U).count(), 1);
    assert_eq!(ChiMask::for_residue(Residue::U).0, 0b0001);

    // 2. Synthesize a 5-residue peptide with SEC (Residue::U) at index 2 and exact chi1 = -65.0 deg
    let seq = [Residue::A, Residue::G, Residue::U, Residue::A, Residue::G];
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let target_chi1_rad = -65.0f32.to_radians();
    let sec_ref =
        reconstruct_residue_heavy_atoms(Residue::U, 2, &atoms[2], Some(&[target_chi1_rad]));
    let se_atom = sec_ref
        .atoms
        .iter()
        .find(|a| a.cif_name == "SE")
        .expect("SEC heavy reconstruction must emit SE atom");
    let true_chi1_rad = dihedral_angle(atoms[2].n, atoms[2].ca, atoms[2].cb, se_atom.pos);
    let cif = build_sec_test_mmcif(&seq, &atoms, se_atom.pos);

    let parsed = parse_mmcif_bytes(cif.as_bytes(), Some("9sec.cif")).expect("parse 9SEC");
    assert_eq!(parsed.len(), 1);
    let model = &parsed[0].models[0];
    assert_eq!(model.residues, seq);
    let sidechains = &model.chi_radians_per_res;
    assert!(sidechains[2][0].is_finite(), "SEC chi1 must be finite");
    assert!(
        sidechains[2][1].is_nan(),
        "SEC unused chi2 slot must be explicit NaN (unmodeled, not extracted)"
    );

    let frame =
        AnchoredTorsionFrame::from_cartesian(&model.residues, &model.atoms, Some(sidechains))
            .expect("encode SEC frame");
    // Only SEC has chis in [A, G, U, A, G] -> chi_slab MUST be exactly 1 byte!
    assert_eq!(
        frame.chi_slab.len(),
        1,
        "SEC must persist strictly 1 chi byte in .p3d v5 (zero wasted chi2 byte)"
    );

    let chis_q = frame.chi_angles(2);
    assert_eq!(chis_q.len(), 1);
    let mut err_deg = (chis_q[0].to_radians() - true_chi1_rad).to_degrees().abs();
    if err_deg > 180.0 {
        err_deg = 360.0 - err_deg;
    }
    assert!(
        err_deg < 1.5,
        "SEC quantized chi1 round-trip error {err_deg:.3} deg must be within 8-bit quantization tolerance"
    );

    // Exact unquantized sidechain reconstruction round-trip must be < 0.05 deg
    let exact_rec =
        reconstruct_residue_heavy_atoms(Residue::U, 2, &model.atoms[2], Some(&[sidechains[2][0]]));
    let rec_se = exact_rec
        .atoms
        .iter()
        .find(|a| a.cif_name == "SE")
        .expect("reconstructed SE");
    let rec_chi1 = dihedral_angle(
        model.atoms[2].n,
        model.atoms[2].ca,
        model.atoms[2].cb,
        rec_se.pos,
    );
    let mut exact_err_deg = (rec_chi1 - true_chi1_rad).to_degrees().abs();
    if exact_err_deg > 180.0 {
        exact_err_deg = 360.0 - exact_err_deg;
    }
    assert!(
        exact_err_deg < 0.05,
        "SEC unquantized NeRF sidechain round-trip error {exact_err_deg:.4} deg must be < 0.05 deg"
    );
}

#[test]
fn legacy_pdb_dbref_chimeric_multi_segment_projection() {
    use crate::nerf::synthesize_ideal_backbone;
    use pvault_core::types::REF_SEG_FLAG_PRIMARY_ACC;

    let seq = [Residue::A; 9];
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let auth_resseqs = [29i32, 30, 31, 1002, 1003, 1004, 263, 264, 265];

    let mut pdb = String::from(
        "HEADER    CHIMERIC RECEPTOR                       01-JAN-26   9CHM\n\
DBREF  9CHM A   29    31  UNP    P07550   ADRB2_HUMAN     29     31\n\
DBREF  9CHM A 1002  1004  UNP    P00720   LYS_BPT4         2      4\n\
DBREF  9CHM A  263   265  UNP    P07550   ADRB2_HUMAN    263    265\n",
    );
    let mut serial = 1u32;
    for (bb, &resseq) in atoms.iter().zip(auth_resseqs.iter()) {
        for (name, elem, p) in [
            (" N  ", "N", bb.n),
            (" CA ", "C", bb.ca),
            (" C  ", "C", bb.c),
            (" O  ", "O", bb.o),
        ] {
            use core::fmt::Write as _;
            let _ = writeln!(
                pdb,
                "ATOM  {serial:5} {name} ALA A{resseq:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00          {elem:>2}",
                p[0], p[1], p[2]
            );
            serial += 1;
        }
    }
    pdb.push_str("END\n");

    let chains = parse_pdb_bytes(pdb.as_bytes(), Some("9chm.pdb")).expect("parse 9CHM");
    assert_eq!(chains.len(), 1);
    let ch = &chains[0];
    assert_eq!(ch.secondary_entry_code.as_deref(), Some("P07550"));
    let segs = &ch.ref_segments;
    assert_eq!(
        segs.len(),
        3,
        "expected 3 bijective chimeric DBREF segments"
    );
    assert_eq!(segs[0].ref_accession_str(), "P07550");
    assert_eq!((segs[0].chain_atom_start, segs[0].chain_atom_end), (0, 3));
    assert_eq!((segs[0].ref_start_1based, segs[0].ref_end_1based), (29, 31));
    assert_ne!(segs[0].flags & REF_SEG_FLAG_PRIMARY_ACC, 0);

    assert_eq!(segs[1].ref_accession_str(), "P00720");
    assert_eq!((segs[1].chain_atom_start, segs[1].chain_atom_end), (3, 6));
    assert_eq!((segs[1].ref_start_1based, segs[1].ref_end_1based), (2, 4));
    assert_eq!(segs[1].flags & REF_SEG_FLAG_PRIMARY_ACC, 0);

    assert_eq!(segs[2].ref_accession_str(), "P07550");
    assert_eq!((segs[2].chain_atom_start, segs[2].chain_atom_end), (6, 9));
    assert_eq!(
        (segs[2].ref_start_1based, segs[2].ref_end_1based),
        (263, 265)
    );
    assert_ne!(segs[2].flags & REF_SEG_FLAG_PRIMARY_ACC, 0);
}

#[test]
fn test_pv3dcof2_cah2_zn_b22_separate_spans_and_class_gated_flags() {
    // CAH2-like chain:
    // - Residues 1..3 (indices 0,1,2): 3 HIS residues coordinating ZN (101) at (0,0,0), with
    //   HIS 1 NE2 at 1.98 Å (proving dative <=2.0 Å Zn-N bond does NOT set COVALENT_LINK!).
    // - Residues 4..6 (indices 3,4,5): pocket around small-molecule B22 (102) at (30,0,0) (>4.5 Å
    //   from ZN), including HIS 4 NE2, ASP 5 OD1, and GLU 6 OE1 within <=4.0 Å of B22
    //   (proving B22 does NOT get COORD_VALENCE_VERIFIED despite >=3 donors & >=2 HIS/ASP/GLU!).
    let cif = br"data_1CAH
_entry.id 1CAH
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . HIS A 1 ? 5.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . HIS A 1 ? 6.0 0.0 0.0 15.0 A 1
ATOM 3 C C . HIS A 1 ? 6.5 1.4 0.0 15.0 A 1
ATOM 4 N NE2 . HIS A 1 ? 1.98 0.0 0.0 15.0 A 1
ATOM 5 N N . HIS A 2 ? 0.0 5.0 0.0 15.0 A 1
ATOM 6 C CA . HIS A 2 ? 0.0 6.0 0.0 15.0 A 1
ATOM 7 C C . HIS A 2 ? 1.4 6.5 0.0 15.0 A 1
ATOM 8 N NE2 . HIS A 2 ? 0.0 2.10 0.0 15.0 A 1
ATOM 9 N N . HIS A 3 ? 0.0 0.0 5.0 15.0 A 1
ATOM 10 C CA . HIS A 3 ? 0.0 0.0 6.0 15.0 A 1
ATOM 11 C C . HIS A 3 ? 1.4 0.0 6.5 15.0 A 1
ATOM 12 N NE2 . HIS A 3 ? 0.0 0.0 2.15 15.0 A 1
ATOM 13 N N . HIS A 4 ? 35.0 0.0 0.0 15.0 A 1
ATOM 14 C CA . HIS A 4 ? 36.0 0.0 0.0 15.0 A 1
ATOM 15 C C . HIS A 4 ? 36.5 1.4 0.0 15.0 A 1
ATOM 16 N NE2 . HIS A 4 ? 33.1 0.0 0.0 15.0 A 1
ATOM 17 N N . ASP A 5 ? 30.0 5.0 0.0 15.0 A 1
ATOM 18 C CA . ASP A 5 ? 30.0 6.0 0.0 15.0 A 1
ATOM 19 C C . ASP A 5 ? 31.4 6.5 0.0 15.0 A 1
ATOM 20 O OD1 . ASP A 5 ? 30.0 3.2 0.0 15.0 A 1
ATOM 21 N N . GLU A 6 ? 30.0 0.0 5.0 15.0 A 1
ATOM 22 C CA . GLU A 6 ? 30.0 0.0 6.0 15.0 A 1
ATOM 23 C C . GLU A 6 ? 31.4 0.0 6.5 15.0 A 1
ATOM 24 O OE1 . GLU A 6 ? 30.0 0.0 3.3 15.0 A 1
HETATM 25 ZN ZN . ZN B 101 ? 0.0 0.0 0.0 12.0 B 1
HETATM 26 C C1 . B22 B 102 ? 30.0 0.0 0.0 18.0 B 1
HETATM 27 N N1 . B22 B 102 ? 30.5 0.5 0.5 18.0 B 1
";
    let chains = parse_mmcif_bytes(cif, Some("1cah.cif")).expect("parse CAH2");
    assert_eq!(chains.len(), 1);
    let ch = &chains[0];
    assert_eq!(ch.ligand_contacts.len(), 2);

    let b22 = ch
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "B22")
        .expect("B22 entry");
    let zn = ch
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "ZN")
        .expect("ZN entry");

    assert_eq!(zn.contact_positions, vec![0, 1, 2]);
    assert_eq!(b22.contact_positions, vec![3, 4, 5]);
    assert_eq!(zn.chemistry.donor_atom_count, 3);
    assert_eq!(zn.chemistry.cys_donors, 0);
    assert_eq!(zn.chemistry.his_asp_glu_donors, 3);
    assert_eq!(zn.chemistry.min_dist_tenth_a, 20);
    assert!(zn.chemistry.is_coord_valence_verified());
    assert!(
        !zn.chemistry.is_covalent_link(),
        "dative 1.98 Å Zn-His bond must never trigger organic COVALENT_LINK"
    );
    assert!(!zn.chemistry.is_interchain_bridge());

    assert_eq!(b22.chemistry.donor_atom_count, 3);
    assert_eq!(b22.chemistry.his_asp_glu_donors, 3);
    assert!(
        !b22.chemistry.is_coord_valence_verified(),
        "4.0 Å organic ligand must never receive metal COORD_VALENCE_VERIFIED"
    );
    assert!(!b22.chemistry.is_covalent_link());
}

#[test]
fn test_pv3dcof2_abl1_interchain_surface_zn() {
    // ABL1-like 1-donor inter-chain crystal-packing ZN: 1 HIS on Chain A + 2 HIS on Chain B
    // passes entry-wide INV-COFACTOR-VALENCE-28A; Chain A must record donor_atom_count == 1,
    // !COORD_VALENCE_VERIFIED, and INTERCHAIN_BRIDGE.
    let abl1_cif = br"data_1ABL
_entry.id 1ABL
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . HIS A 1 ? 5.0 0.0 0.0 20.0 A 1
ATOM 2 C CA . HIS A 1 ? 6.0 0.0 0.0 20.0 A 1
ATOM 3 C C . HIS A 1 ? 6.5 1.4 0.0 20.0 A 1
ATOM 4 N NE2 . HIS A 1 ? 2.1 0.0 0.0 20.0 A 1
ATOM 5 N N . ALA A 2 ? 10.0 0.0 0.0 20.0 A 1
ATOM 6 C CA . ALA A 2 ? 11.4 0.0 0.0 20.0 A 1
ATOM 7 C C . ALA A 2 ? 12.0 1.4 0.0 20.0 A 1
ATOM 8 N N . HIS B 1 ? 0.0 5.0 0.0 20.0 B 1
ATOM 9 C CA . HIS B 1 ? 0.0 6.0 0.0 20.0 B 1
ATOM 10 C C . HIS B 1 ? 1.4 6.5 0.0 20.0 B 1
ATOM 11 N NE2 . HIS B 1 ? 0.0 2.1 0.0 20.0 B 1
ATOM 12 N N . HIS B 2 ? 0.0 0.0 5.0 20.0 B 1
ATOM 13 C CA . HIS B 2 ? 0.0 0.0 6.0 20.0 B 1
ATOM 14 C C . HIS B 2 ? 1.4 0.0 6.5 20.0 B 1
ATOM 15 N NE2 . HIS B 2 ? 0.0 0.0 2.1 20.0 B 1
HETATM 16 ZN ZN . ZN C 101 ? 0.0 0.0 0.0 25.0 C 1
";
    let abl_chains = parse_mmcif_bytes(abl1_cif, Some("1abl.cif")).expect("parse ABL1");
    let ch_a = abl_chains
        .iter()
        .find(|c| c.chain_label == "A")
        .expect("chain A");
    assert_eq!(ch_a.ligand_contacts.len(), 1);
    let zn_a = &ch_a.ligand_contacts[0];
    assert_eq!(zn_a.code.as_str(), "ZN");
    assert_eq!(zn_a.chemistry.donor_atom_count, 1);
    assert_eq!(zn_a.chemistry.his_asp_glu_donors, 1);
    assert!(!zn_a.chemistry.is_coord_valence_verified());
    assert!(!zn_a.chemistry.is_qualifying_biological_metal());
    assert!(zn_a.chemistry.is_interchain_bridge());
    assert_eq!(zn_a.contact_positions, vec![0]);
}

#[test]
fn test_pv3dcof2_adh1_multisite_permutation_invariance() {
    // ADH1-like multi-site ZN chain:
    // - Structural 4-Cys ZN (101) at (0,0,0): residues 0..4
    // - Catalytic 3-His ZN (102) at (40,0,0): residues 4..7
    // - Surface 1-His interchain crystal-salt ZN (103) at (80,0,0): residue 7 on Chain A + 2 HIS on Chain B
    // Must preserve BOTH structural + catalytic contacts ([0,1,2,3,4,5,6]), exclude salt (7),
    // and report uninflated 4-Cys winning-site chemistry regardless of HETATM row order.
    let header_and_atoms = "\
data_1ADH
_entry.id 1ADH
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 5.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . CYS A 1 ? 6.0 0.0 0.0 15.0 A 1
ATOM 3 C C . CYS A 1 ? 6.5 1.4 0.0 15.0 A 1
ATOM 4 S SG . CYS A 1 ? 2.3 0.0 0.0 15.0 A 1
ATOM 5 N N . CYS A 2 ? -5.0 0.0 0.0 15.0 A 1
ATOM 6 C CA . CYS A 2 ? -6.0 0.0 0.0 15.0 A 1
ATOM 7 C C . CYS A 2 ? -6.5 1.4 0.0 15.0 A 1
ATOM 8 S SG . CYS A 2 ? -2.3 0.0 0.0 15.0 A 1
ATOM 9 N N . CYS A 3 ? 0.0 5.0 0.0 15.0 A 1
ATOM 10 C CA . CYS A 3 ? 0.0 6.0 0.0 15.0 A 1
ATOM 11 C C . CYS A 3 ? 1.4 6.5 0.0 15.0 A 1
ATOM 12 S SG . CYS A 3 ? 0.0 2.3 0.0 15.0 A 1
ATOM 13 N N . CYS A 4 ? 0.0 0.0 5.0 15.0 A 1
ATOM 14 C CA . CYS A 4 ? 0.0 0.0 6.0 15.0 A 1
ATOM 15 C C . CYS A 4 ? 1.4 0.0 6.5 15.0 A 1
ATOM 16 S SG . CYS A 4 ? 0.0 0.0 2.3 15.0 A 1
ATOM 17 N N . HIS A 5 ? 45.0 0.0 0.0 15.0 A 1
ATOM 18 C CA . HIS A 5 ? 46.0 0.0 0.0 15.0 A 1
ATOM 19 C C . HIS A 5 ? 46.5 1.4 0.0 15.0 A 1
ATOM 20 N NE2 . HIS A 5 ? 42.1 0.0 0.0 15.0 A 1
ATOM 21 N N . HIS A 6 ? 40.0 5.0 0.0 15.0 A 1
ATOM 22 C CA . HIS A 6 ? 40.0 6.0 0.0 15.0 A 1
ATOM 23 C C . HIS A 6 ? 41.4 6.5 0.0 15.0 A 1
ATOM 24 N NE2 . HIS A 6 ? 40.0 2.1 0.0 15.0 A 1
ATOM 25 N N . HIS A 7 ? 40.0 0.0 5.0 15.0 A 1
ATOM 26 C CA . HIS A 7 ? 40.0 0.0 6.0 15.0 A 1
ATOM 27 C C . HIS A 7 ? 41.4 0.0 6.5 15.0 A 1
ATOM 28 N NE2 . HIS A 7 ? 40.0 0.0 2.1 15.0 A 1
ATOM 29 N N . HIS A 8 ? 85.0 0.0 0.0 15.0 A 1
ATOM 30 C CA . HIS A 8 ? 86.0 0.0 0.0 15.0 A 1
ATOM 31 C C . HIS A 8 ? 86.5 1.4 0.0 15.0 A 1
ATOM 32 N NE2 . HIS A 8 ? 82.1 0.0 0.0 15.0 A 1
ATOM 33 N N . HIS B 1 ? 80.0 5.0 0.0 15.0 B 1
ATOM 34 C CA . HIS B 1 ? 80.0 6.0 0.0 15.0 B 1
ATOM 35 C C . HIS B 1 ? 81.4 6.5 0.0 15.0 B 1
ATOM 36 N NE2 . HIS B 1 ? 80.0 2.1 0.0 15.0 B 1
ATOM 37 N N . HIS B 2 ? 80.0 0.0 5.0 15.0 B 1
ATOM 38 C CA . HIS B 2 ? 80.0 0.0 6.0 15.0 B 1
ATOM 39 C C . HIS B 2 ? 81.4 0.0 6.5 15.0 B 1
ATOM 40 N NE2 . HIS B 2 ? 80.0 0.0 2.1 15.0 B 1
";
    let het_fwd = "\
HETATM 41 ZN ZN . ZN C 101 ? 0.0 0.0 0.0 12.0 C 1
HETATM 42 ZN ZN . ZN C 102 ? 40.0 0.0 0.0 12.0 C 1
HETATM 43 ZN ZN . ZN C 103 ? 80.0 0.0 0.0 25.0 C 1
";
    let het_rev = "\
HETATM 43 ZN ZN . ZN C 103 ? 80.0 0.0 0.0 25.0 C 1
HETATM 42 ZN ZN . ZN C 102 ? 40.0 0.0 0.0 12.0 C 1
HETATM 41 ZN ZN . ZN C 101 ? 0.0 0.0 0.0 12.0 C 1
";
    for het_block in [het_fwd, het_rev] {
        let full = format!("{header_and_atoms}{het_block}");
        let chains = parse_mmcif_bytes(full.as_bytes(), Some("1adh.cif")).expect("parse ADH1");
        let ch_a = chains
            .iter()
            .find(|c| c.chain_label == "A")
            .expect("chain A");
        assert_eq!(ch_a.ligand_contacts.len(), 1);
        let zn = &ch_a.ligand_contacts[0];
        assert_eq!(zn.code.as_str(), "ZN");
        assert_eq!(zn.chemistry.donor_atom_count, 4);
        assert_eq!(zn.chemistry.cys_donors, 4);
        assert_eq!(zn.chemistry.his_asp_glu_donors, 0);
        assert!(zn.chemistry.is_coord_valence_verified());
        assert!(!zn.chemistry.is_interchain_bridge());
        assert_eq!(
            zn.contact_positions,
            vec![0, 1, 2, 3, 4, 5, 6],
            "Both authentic ZN pockets must be preserved while excluding 1-donor salt residue 7"
        );
    }
}

const PV3DCOF2_KINASE_MG_BASE_ATOMS: &str = "\
data_1KIN
_entry.id 1KIN
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ASP A 1 ? 5.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . ASP A 1 ? 6.0 0.0 0.0 15.0 A 1
ATOM 3 C C . ASP A 1 ? 6.5 1.4 0.0 15.0 A 1
ATOM 4 O OD1 . ASP A 1 ? 2.1 0.0 0.0 15.0 A 1
ATOM 5 N N . SER A 2 ? 0.0 5.0 0.0 15.0 A 1
ATOM 6 C CA . SER A 2 ? 0.0 6.0 0.0 15.0 A 1
ATOM 7 C C . SER A 2 ? 1.4 6.5 0.0 15.0 A 1
ATOM 8 O OG . SER A 2 ? 0.0 2.1 0.0 15.0 A 1
ATOM 9 N N . ASP A 3 ? 30.0 0.0 0.0 15.0 A 1
ATOM 10 C CA . ASP A 3 ? 31.0 0.0 0.0 15.0 A 1
ATOM 11 C C . ASP A 3 ? 31.5 1.4 0.0 15.0 A 1
ATOM 12 O OD1 . ASP A 3 ? 27.1 0.0 0.0 15.0 A 1
ATOM 13 N N . GLU A 4 ? 25.0 5.0 0.0 15.0 A 1
ATOM 14 C CA . GLU A 4 ? 25.0 6.0 0.0 15.0 A 1
ATOM 15 C C . GLU A 4 ? 26.4 6.5 0.0 15.0 A 1
ATOM 16 O OE1 . GLU A 4 ? 25.0 2.1 0.0 15.0 A 1
ATOM 17 N N . HIS A 5 ? 65.0 0.0 0.0 15.0 A 1
ATOM 18 C CA . HIS A 5 ? 66.0 0.0 0.0 15.0 A 1
ATOM 19 C C . HIS A 5 ? 66.5 1.4 0.0 15.0 A 1
ATOM 20 N NE2 . HIS A 5 ? 62.1 0.0 0.0 15.0 A 1
ATOM 21 N N . ASP A 6 ? 60.0 5.0 0.0 15.0 A 1
ATOM 22 C CA . ASP A 6 ? 60.0 6.0 0.0 15.0 A 1
ATOM 23 C C . ASP A 6 ? 61.4 6.5 0.0 15.0 A 1
ATOM 24 O OD1 . ASP A 6 ? 60.0 2.1 0.0 15.0 A 1
ATOM 25 N N . GLU B 1 ? 60.0 0.0 5.0 15.0 B 1
ATOM 26 C CA . GLU B 1 ? 60.0 0.0 6.0 15.0 B 1
ATOM 27 C C . GLU B 1 ? 61.4 0.0 6.5 15.0 B 1
ATOM 28 O OE1 . GLU B 1 ? 60.0 0.0 2.1 15.0 B 1
ATOM 29 N N . ALA B 2 ? 60.0 0.0 10.0 15.0 B 1
ATOM 30 C CA . ALA B 2 ? 61.4 0.0 10.0 15.0 B 1
ATOM 31 C C . ALA B 2 ? 62.0 1.4 10.0 15.0 B 1
";

#[test]
fn test_pv3dcof2_two_metal_mg_q_tier_monotonicity() {
    let base_atoms = PV3DCOF2_KINASE_MG_BASE_ATOMS;
    let het_q_vs_bridge_a = "\
HETATM 32 MG MG . MG C 101 ? 0.0 0.0 0.0 15.0 C 1
HETATM 33 O O1G . ATP C 201 ? 0.0 0.0 -2.1 15.0 C 1
HETATM 34 MG MG . MG C 103 ? 60.0 0.0 0.0 15.0 C 1
";
    let het_q_vs_bridge_b = "\
HETATM 34 MG MG . MG C 103 ? 60.0 0.0 0.0 15.0 C 1
HETATM 33 O O1G . ATP C 201 ? 0.0 0.0 -2.1 15.0 C 1
HETATM 32 MG MG . MG C 101 ? 0.0 0.0 0.0 15.0 C 1
";
    for het in [het_q_vs_bridge_a, het_q_vs_bridge_b] {
        let cif = format!("{base_atoms}{het}");
        let chains =
            parse_mmcif_bytes(cif.as_bytes(), Some("1kin.cif")).expect("parse Q vs bridge");
        let ch_a = chains
            .iter()
            .find(|c| c.chain_label == "A")
            .expect("chain A");
        let mg = ch_a
            .ligand_contacts
            .iter()
            .find(|l| l.code.as_str() == "MG")
            .expect("MG");
        assert!(mg.chemistry.is_qualifying_biological_metal());
        assert!(!mg.chemistry.is_interchain_bridge());
        assert_eq!(mg.chemistry.donor_atom_count, 2);
        assert_eq!(mg.chemistry.his_asp_glu_donors, 1);
        assert_eq!(mg.contact_positions, vec![0, 1]);
    }

    let het_two_mg = "\
HETATM 32 MG MG . MG C 101 ? 0.0 0.0 0.0 15.0 C 1
HETATM 33 O O1G . ATP C 201 ? 0.0 0.0 -2.1 15.0 C 1
HETATM 34 MG MG . MG C 102 ? 25.0 0.0 0.0 15.0 C 1
HETATM 35 O O2G . ATP C 202 ? 25.0 0.0 -2.1 15.0 C 1
HETATM 36 MG MG . MG C 103 ? 60.0 0.0 0.0 15.0 C 1
";
    let cif_two = format!("{base_atoms}{het_two_mg}");
    let chains_two = parse_mmcif_bytes(cif_two.as_bytes(), Some("1kin2.cif")).expect("parse 2MG");
    let ch_a2 = chains_two
        .iter()
        .find(|c| c.chain_label == "A")
        .expect("chain A");
    let mg2 = ch_a2
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "MG")
        .expect("MG");
    assert_eq!(mg2.chemistry.donor_atom_count, 2);
    assert!(!mg2.chemistry.is_coord_valence_verified());
    assert!(mg2.chemistry.is_qualifying_biological_metal());
    assert_eq!(mg2.contact_positions, vec![0, 1, 2, 3]);
}

#[test]
fn test_pv3dcof2_organic_multi_instance_ranking() {
    // Buried intra-chain ATP pocket (4 contacts, Lys/Ser/backbone) must outrank
    // an inter-chain crystal-contact ATP touching 2 Glu + 1 His at 3.5 Å.
    let org_cif = br"data_1ATP
_entry.id 1ATP
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . LYS A 1 ? 3.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . LYS A 1 ? 4.0 0.0 0.0 15.0 A 1
ATOM 3 C C . LYS A 1 ? 4.5 1.4 0.0 15.0 A 1
ATOM 4 N NZ . LYS A 1 ? 2.8 0.0 0.0 15.0 A 1
ATOM 5 N N . SER A 2 ? 0.0 3.0 0.0 15.0 A 1
ATOM 6 C CA . SER A 2 ? 0.0 4.0 0.0 15.0 A 1
ATOM 7 C C . SER A 2 ? 1.4 4.5 0.0 15.0 A 1
ATOM 8 O OG . SER A 2 ? 0.0 2.9 0.0 15.0 A 1
ATOM 9 N N . GLY A 3 ? 0.0 0.0 3.0 15.0 A 1
ATOM 10 C CA . GLY A 3 ? 0.0 0.0 4.0 15.0 A 1
ATOM 11 C C . GLY A 3 ? 1.4 0.0 4.5 15.0 A 1
ATOM 12 N N . ALA A 4 ? -3.0 0.0 0.0 15.0 A 1
ATOM 13 C CA . ALA A 4 ? -4.0 0.0 0.0 15.0 A 1
ATOM 14 C C . ALA A 4 ? -4.5 1.4 0.0 15.0 A 1
ATOM 15 N N . GLU A 5 ? 55.0 0.0 0.0 15.0 A 1
ATOM 16 C CA . GLU A 5 ? 56.0 0.0 0.0 15.0 A 1
ATOM 17 C C . GLU A 5 ? 56.5 1.4 0.0 15.0 A 1
ATOM 18 O OE1 . GLU A 5 ? 53.5 0.0 0.0 15.0 A 1
ATOM 19 N N . GLU A 6 ? 50.0 5.0 0.0 15.0 A 1
ATOM 20 C CA . GLU A 6 ? 50.0 6.0 0.0 15.0 A 1
ATOM 21 C C . GLU A 6 ? 51.4 6.5 0.0 15.0 A 1
ATOM 22 O OE1 . GLU A 6 ? 50.0 3.5 0.0 15.0 A 1
ATOM 23 N N . HIS A 7 ? 50.0 0.0 5.0 15.0 A 1
ATOM 24 C CA . HIS A 7 ? 50.0 0.0 6.0 15.0 A 1
ATOM 25 C C . HIS A 7 ? 51.4 0.0 6.5 15.0 A 1
ATOM 26 N NE2 . HIS A 7 ? 50.0 0.0 3.5 15.0 A 1
ATOM 27 N N . ALA B 1 ? 50.0 0.0 -3.0 15.0 B 1
ATOM 28 C CA . ALA B 1 ? 50.0 0.0 -4.0 15.0 B 1
ATOM 29 C C . ALA B 1 ? 51.4 0.0 -4.5 15.0 B 1
ATOM 30 N N . ALA B 2 ? 50.0 0.0 -8.0 15.0 B 1
ATOM 31 C CA . ALA B 2 ? 51.4 0.0 -8.0 15.0 B 1
ATOM 32 C C . ALA B 2 ? 52.0 1.4 -8.0 15.0 B 1
HETATM 33 C C1 . ATP C 101 ? 0.0 0.0 0.0 15.0 C 1
HETATM 34 C C1 . ATP C 102 ? 50.0 0.0 0.0 25.0 C 1
";
    let org_chains = parse_mmcif_bytes(org_cif, Some("1atp.cif")).expect("parse 1ATP");
    let ch_a = org_chains
        .iter()
        .find(|c| c.chain_label == "A")
        .expect("chain A");
    let atp = ch_a
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "ATP")
        .expect("ATP");
    assert!(!atp.chemistry.is_interchain_bridge());
    assert!(atp.chemistry.has_backbone_donor());
    assert_eq!(atp.contact_positions, vec![0, 1, 2, 3]);
}

#[test]
fn test_pv3dcof2_aconitase_sf4_3cys_no_double_count_and_covalent_hec_pdb_parity() {
    // 1. Aconitase-like 3-Cys [4Fe-4S] (SF4) with all 8 cluster atoms (4 FE + 4 S):
    //    3 CYS SG atoms coordinate 3 FE corners within 2.3 Å; even if one SG sits within 2.8 Å
    //    of multiple cluster atoms, each protein donor atom MUST be counted at most once!
    let sf4_cif = br"data_1ACO
_entry.id 1ACO
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 6.0 1.0 1.0 15.0 A 1
ATOM 2 C CA . CYS A 1 ? 7.0 1.0 1.0 15.0 A 1
ATOM 3 C C . CYS A 1 ? 7.5 2.4 1.0 15.0 A 1
ATOM 4 S SG . CYS A 1 ? 3.3 1.0 1.0 15.0 A 1
ATOM 5 N N . CYS A 2 ? -6.0 -1.0 1.0 15.0 A 1
ATOM 6 C CA . CYS A 2 ? -7.0 -1.0 1.0 15.0 A 1
ATOM 7 C C . CYS A 2 ? -7.5 0.4 1.0 15.0 A 1
ATOM 8 S SG . CYS A 2 ? -3.3 -1.0 1.0 15.0 A 1
ATOM 9 N N . CYS A 3 ? 1.0 -6.0 -1.0 15.0 A 1
ATOM 10 C CA . CYS A 3 ? 1.0 -7.0 -1.0 15.0 A 1
ATOM 11 C C . CYS A 3 ? 2.4 -7.5 -1.0 15.0 A 1
ATOM 12 S SG . CYS A 3 ? 1.0 -3.3 -1.0 15.0 A 1
HETATM 13 FE FE1 . SF4 B 101 ? 1.0 1.0 1.0 12.0 B 1
HETATM 14 FE FE2 . SF4 B 101 ? -1.0 -1.0 1.0 12.0 B 1
HETATM 15 FE FE3 . SF4 B 101 ? 1.0 -1.0 -1.0 12.0 B 1
HETATM 16 FE FE4 . SF4 B 101 ? -1.0 1.0 -1.0 12.0 B 1
HETATM 17 S S1 . SF4 B 101 ? 1.1 1.1 -1.1 12.0 B 1
HETATM 18 S S2 . SF4 B 101 ? -1.1 1.1 1.1 12.0 B 1
HETATM 19 S S3 . SF4 B 101 ? 1.1 -1.1 1.1 12.0 B 1
HETATM 20 S S4 . SF4 B 101 ? -1.1 -1.1 -1.1 12.0 B 1
";
    let chains = parse_mmcif_bytes(sf4_cif, Some("1aco.cif")).expect("parse 1ACO");
    assert_eq!(chains.len(), 1);
    let sf4 = chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "SF4")
        .expect("SF4");
    assert_eq!(sf4.contact_positions, vec![0, 1, 2]);
    assert_eq!(sf4.chemistry.donor_atom_count, 3);
    assert_eq!(sf4.chemistry.cys_donors, 3);
    assert_eq!(sf4.chemistry.his_asp_glu_donors, 0);
    assert!(sf4.chemistry.is_coord_valence_verified());
    assert!(!sf4.chemistry.is_covalent_link());

    // 2. Legacy PDB parity: covalent heme HEC thioether (CYS SG -> HEC CAB at 1.81 Å) + backbone O donor
    let pdb_hec = "\
HEADER    CYTOCHROME C                            01-JAN-26   1CYC
ATOM      1  N   CYS A   1       5.000   0.000   0.000  1.00 15.00           N
ATOM      2  CA  CYS A   1       6.000   0.000   0.000  1.00 15.00           C
ATOM      3  C   CYS A   1       6.500   1.400   0.000  1.00 15.00           C
ATOM      4  O   CYS A   1       3.200   0.000   0.000  1.00 15.00           O
ATOM      5  SG  CYS A   1       1.810   0.000   0.000  1.00 15.00           S
ATOM      6  N   ALA A   2      12.000   0.000   0.000  1.00 15.00           N
ATOM      7  CA  ALA A   2      13.400   0.000   0.000  1.00 15.00           C
ATOM      8  C   ALA A   2      14.000   1.400   0.000  1.00 15.00           C
TER
HETATM    9  CAB HEC A 201       0.000   0.000   0.000  1.00 15.00           C
END
";
    let hec_chains = parse_pdb_bytes(pdb_hec.as_bytes(), Some("1cyc.pdb")).expect("parse 1CYC");
    assert_eq!(hec_chains.len(), 1);
    let hec = hec_chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "HEC")
        .expect("HEC");
    assert_eq!(hec.contact_positions, vec![0]);
    assert_eq!(hec.chemistry.cys_donors, 1);
    assert_eq!(hec.chemistry.donor_atom_count, 2); // SG (1.81 Å) + modeled backbone O (3.20 Å <= 4.0 Å)
    assert_eq!(hec.chemistry.min_dist_tenth_a, 18);
    assert!(hec.chemistry.has_backbone_donor());
    assert!(hec.chemistry.is_covalent_link());
    assert!(!hec.chemistry.is_coord_valence_verified());
}

#[test]
fn test_mmcif_polymer_ptm_exclusion_via_entity_poly_and_chem_comp() {
    // Verifies Requirement 0A:
    // - Polymer PTMs: CR2 (GFP chromophore, polymer entity 1 + L-PEPTIDE LINKING),
    //   DHA (dehydroalanine, PEPTIDE LINKING even with missing entity_id),
    //   M3L (polymer entity 1 + valid label_seq_id even without _chem_comp row),
    //   and polymer SEP (known backbone-mapped -> enters polymer chain as Residue::S, NOT hetatm_atoms)
    //   are all excluded from ligand_contacts.
    // - Genuine NON-POLYMER ligands/cofactors: ZN, HEM, HEC, ATP, B22 are all retained.
    let cif = br"data_1PTM
_entry.id 1PTM
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
1 'polypeptide(L)' A
loop_
_chem_comp.id
_chem_comp.type
HIS 'L-peptide linking'
CYS 'L-peptide linking'
CR2 'L-PEPTIDE LINKING'
DHA 'peptide linking'
SEP 'L-peptide linking'
ZN  NON-POLYMER
HEM NON-POLYMER
HEC NON-POLYMER
ATP NON-POLYMER
B22 NON-POLYMER
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . HIS A 1 1 ? 5.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . HIS A 1 1 ? 6.0 0.0 0.0 15.0 A 1
ATOM 3 C C . HIS A 1 1 ? 6.5 1.4 0.0 15.0 A 1
ATOM 4 N NE2 . HIS A 1 1 ? 2.0 0.0 0.0 15.0 A 1
ATOM 5 N N . HIS A 1 2 ? 0.0 5.0 0.0 15.0 A 1
ATOM 6 C CA . HIS A 1 2 ? 0.0 6.0 0.0 15.0 A 1
ATOM 7 C C . HIS A 1 2 ? 1.4 6.5 0.0 15.0 A 1
ATOM 8 N NE2 . HIS A 1 2 ? 0.0 2.0 0.0 15.0 A 1
ATOM 9 N N . CYS A 1 3 ? 0.0 0.0 5.0 15.0 A 1
ATOM 10 C CA . CYS A 1 3 ? 0.0 0.0 6.0 15.0 A 1
ATOM 11 C C . CYS A 1 3 ? 1.4 0.0 6.5 15.0 A 1
ATOM 12 S SG . CYS A 1 3 ? 0.0 0.0 2.1 15.0 A 1
HETATM 13 N N . SEP A 1 4 ? 20.0 0.0 0.0 15.0 A 1
HETATM 14 C CA . SEP A 1 4 ? 21.0 0.0 0.0 15.0 A 1
HETATM 15 C C . SEP A 1 4 ? 21.5 1.4 0.0 15.0 A 1
HETATM 16 O OG . SEP A 1 4 ? 20.0 2.0 0.0 15.0 A 1
HETATM 17 C C1 . CR2 A 1 5 ? 2.0 0.0 0.0 15.0 A 1
HETATM 18 N N2 . CR2 A 1 5 ? 2.5 0.5 0.0 15.0 A 1
HETATM 19 C CA . DHA A . . ? 2.0 0.5 0.0 15.0 A 1
HETATM 20 C CB . DHA A . . ? 2.5 1.0 0.0 15.0 A 1
HETATM 21 N NZ . M3L A 1 6 ? 2.0 0.0 0.5 15.0 A 1
HETATM 22 C CM1 . M3L A 1 6 ? 2.5 0.0 1.0 15.0 A 1
HETATM 23 ZN ZN . ZN B 2 . ? 0.0 0.0 0.0 12.0 A 1
HETATM 24 FE FE . HEM C 3 . ? 2.2 0.2 0.2 14.0 A 1
HETATM 25 C CAB . HEC D 4 . ? 0.0 0.0 3.8 14.0 A 1
HETATM 26 P PA . ATP E 5 . ? 20.0 3.0 0.0 16.0 A 1
HETATM 27 C C1 . B22 F 6 . ? 20.5 3.2 0.0 16.0 A 1
";
    let chains = parse_mmcif_bytes(cif, Some("1ptm.cif")).expect("parse 1PTM");
    assert_eq!(chains.len(), 1);
    let ch = &chains[0];

    // SEP entered the polymer chain as Residue::S (4 polymer residues total: HIS, HIS, CYS, SEP->S).
    assert_eq!(
        ch.models[0].residues,
        vec![Residue::H, Residue::H, Residue::C, Residue::S]
    );

    let codes: Vec<&str> = ch.ligand_contacts.iter().map(|l| l.code.as_str()).collect();
    for forbidden in ["CR2", "DHA", "M3L", "SEP"] {
        assert!(
            !codes.contains(&forbidden),
            "polymer-linked PTM {forbidden} must be excluded from ligand_contacts; got {codes:?}"
        );
    }
    for required in ["ZN", "HEM", "HEC", "ATP", "B22"] {
        assert!(
            codes.contains(&required),
            "genuine non-polymer ligand/cofactor {required} must be retained; got {codes:?}"
        );
    }
}

#[test]
fn test_mmcif_polymer_ptm_exclusion_scalar_entity_poly_late_col_and_trailing_chem_comp() {
    // Verifies:
    // - Scalar (non-loop) `_entity_poly.entity_id 1`
    // - `_atom_site.label_entity_id` placed AFTER `pdbx_PDB_model_num` (late column order)
    // - Trailing `_chem_comp` loop appearing AFTER `_atom_site` (compaction pass)
    // - `PEPTIDE-LIKE` non-polymer inhibitor (B22) is NOT excluded while `DNA linking` / `RNA linking` /
    //   `D-peptide linking` and polymer-entity PTMs (`CR2`) ARE excluded.
    let cif = br"data_1LAT
_entry.id 1LAT
_entity_poly.entity_id 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
_atom_site.label_entity_id
ATOM 1 N N . HIS A 1 ? 5.0 0.0 0.0 15.0 A 1 1
ATOM 2 C CA . HIS A 1 ? 6.0 0.0 0.0 15.0 A 1 1
ATOM 3 C C . HIS A 1 ? 6.5 1.4 0.0 15.0 A 1 1
ATOM 4 N NE2 . HIS A 1 ? 2.0 0.0 0.0 15.0 A 1 1
ATOM 5 N N . HIS A 2 ? 0.0 5.0 0.0 15.0 A 1 1
ATOM 6 C CA . HIS A 2 ? 0.0 6.0 0.0 15.0 A 1 1
ATOM 7 C C . HIS A 2 ? 1.4 6.5 0.0 15.0 A 1 1
ATOM 8 N NE2 . HIS A 2 ? 0.0 2.0 0.0 15.0 A 1 1
ATOM 9 N N . CYS A 3 ? 0.0 0.0 5.0 15.0 A 1 1
ATOM 10 C CA . CYS A 3 ? 0.0 0.0 6.0 15.0 A 1 1
ATOM 11 C C . CYS A 3 ? 1.4 0.0 6.5 15.0 A 1 1
ATOM 12 S SG . CYS A 3 ? 0.0 0.0 2.1 15.0 A 1 1
HETATM 13 C C1 . CR2 A 4 ? 2.5 0.0 0.0 15.0 A 1 1
HETATM 14 C C1 . XDP B . ? 2.5 0.5 0.0 15.0 A 1 2
HETATM 15 P P . PSU C . ? 2.5 1.0 0.0 15.0 A 1 3
HETATM 16 C C1 . B22 D . ? 2.8 0.0 0.0 15.0 A 1 4
HETATM 17 P PA . ATP E . ? 3.0 0.0 0.0 15.0 A 1 5
loop_
_chem_comp.id
_chem_comp.type
XDP 'D-peptide linking'
PSU 'RNA linking'
B22 'PEPTIDE-LIKE'
ATP NON-POLYMER
";
    let chains = parse_mmcif_bytes(cif, Some("1lat.cif")).expect("parse 1LAT");
    assert_eq!(chains.len(), 1);
    let codes: Vec<&str> = chains[0]
        .ligand_contacts
        .iter()
        .map(|l| l.code.as_str())
        .collect();
    assert!(
        !codes.contains(&"CR2"),
        "CR2 excluded via scalar entity_poly + late label_entity_id"
    );
    assert!(
        !codes.contains(&"XDP"),
        "XDP excluded via trailing _chem_comp D-peptide linking"
    );
    assert!(
        !codes.contains(&"PSU"),
        "PSU excluded via trailing _chem_comp RNA linking"
    );
    assert!(codes.contains(&"B22"), "PEPTIDE-LIKE B22 must be retained");
    assert!(codes.contains(&"ATP"), "NON-POLYMER ATP must be retained");
}

const MINIMAL_MMCIF_ATOMS_2RES: &str = "\
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 15.0 A 1
ATOM 2 C CA . ALA A 1 ? 1.45 0.0 0.0 15.0 A 1
ATOM 3 C C . ALA A 1 ? 2.0 1.4 0.0 15.0 A 1
ATOM 4 N N . GLY A 2 ? 3.3 1.5 0.0 15.0 A 1
ATOM 5 C CA . GLY A 2 ? 4.0 2.8 0.0 15.0 A 1
ATOM 6 C C . GLY A 2 ? 5.5 2.7 0.0 15.0 A 1
";

#[test]
fn mmcif_release_date_extracts_earliest_revision_and_enforces_tier_precedence() {
    use pvault_core::types::StructureReleaseDate;

    // 1. wwPDB loop_ with out-of-order rows, '?' missing cell, and earlier deposition date
    let wwpdb_loop = format!(
        "data_1LZM\n\
         _entry.id 1LZM\n\
         _pdbx_database_status.recvd_initial_deposition_date 1989-01-10\n\
         loop_\n\
         _pdbx_audit_revision_history.ordinal\n\
         _pdbx_audit_revision_history.data_content_type\n\
         _pdbx_audit_revision_history.revision_date\n\
         3 'Structure model' 2023-07-12\n\
         2 'Structure model' ?\n\
         1 'Structure model' 1996-03-08\n\
         4 'Structure model' 2008-03-03\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let chains = parse_mmcif_bytes(wwpdb_loop.as_bytes(), Some("1lzm.cif")).expect("wwpdb loop");
    assert_eq!(
        chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("1996-03-08")
    );

    // 2. AFDB v6 loop_ _pdbx_audit_revision_history
    let afdb_loop = format!(
        "data_AF-P0A6F5-F1\n\
         _entry.id AF-P0A6F5-F1\n\
         loop_\n\
         _pdbx_audit_revision_history.ordinal\n\
         _pdbx_audit_revision_history.revision_date\n\
         1 2022-06-01\n\
         2 2025-09-15\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let af_chains =
        parse_mmcif_bytes(afdb_loop.as_bytes(), Some("AF-P0A6F5-F1-model_v6.cif")).expect("afdb");
    assert_eq!(
        af_chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("2022-06-01")
    );

    // 3. Single-row key-value _pdbx_audit_revision_history.revision_date
    let single_kv = format!(
        "data_8XYZ\n\
         _entry.id 8XYZ\n\
         _pdbx_database_status.recvd_initial_deposition_date 2023-01-05\n\
         _pdbx_audit_revision_history.ordinal 1\n\
         _pdbx_audit_revision_history.revision_date '2024-02-29'\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let kv_chains = parse_mmcif_bytes(single_kv.as_bytes(), Some("8xyz.cif")).expect("kv");
    assert_eq!(
        kv_chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("2024-02-29")
    );

    // 4. Legacy _database_PDB_rev: authentic release `date` strictly wins over earlier `date_original` (deposition)
    let legacy_rev = format!(
        "data_1OLD\n\
         _entry.id 1OLD\n\
         loop_\n\
         _database_PDB_rev.num\n\
         _database_PDB_rev.date\n\
         _database_PDB_rev.date_original\n\
         2 2003-04-01 1990-04-30\n\
         1 1991-10-15 1990-04-30\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let leg_chains = parse_mmcif_bytes(legacy_rev.as_bytes(), Some("1old.cif")).expect("legacy");
    assert_eq!(
        leg_chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("1991-10-15"),
        "_database_PDB_rev.date (public release) must strictly beat earlier date_original (deposition)"
    );

    // 5. Fallback to _database_PDB_rev.date_original when _database_PDB_rev.date is '?'
    let orig_fallback = format!(
        "data_1DEP\n\
         _entry.id 1DEP\n\
         _database_PDB_rev.date ?\n\
         _database_PDB_rev.date_original 1990-04-30\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let dep_chains =
        parse_mmcif_bytes(orig_fallback.as_bytes(), Some("1dep.cif")).expect("dep fallback");
    assert_eq!(
        dep_chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("1990-04-30")
    );

    // 6. Fallback to _pdbx_database_status.recvd_initial_deposition_date when both higher tiers absent
    let status_fallback = format!(
        "data_1STA\n\
         _entry.id 1STA\n\
         _pdbx_database_status.recvd_initial_deposition_date 2021-11-03\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let sta_chains =
        parse_mmcif_bytes(status_fallback.as_bytes(), Some("1sta.cif")).expect("status fallback");
    assert_eq!(
        sta_chains[0].release_date,
        StructureReleaseDate::parse_iso_ymd("2021-11-03")
    );
}

#[test]
fn pdb_release_date_extracts_revdat1_with_header_fallback_and_non_ascii_safety() {
    use pvault_core::types::StructureReleaseDate;

    let atoms = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 15.00           N
ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 15.00           C
ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 15.00           C
ATOM      4  N   GLY A   2       3.300   1.500   0.000  1.00 15.00           N
ATOM      5  CA  GLY A   2       4.000   2.800   0.000  1.00 15.00           C
ATOM      6  C   GLY A   2       5.500   2.700   0.000  1.00 15.00           C
";

    // REVDAT 1 strictly beats earlier HEADER deposition date, and ignores REVDAT 2
    let pdb_revdat = format!(
        "HEADER    HYDROLASE                               30-APR-90   1UBQ\n\
         REVDAT   2   24-FEB-09 1UBQ    1       VERSN\n\
         REVDAT   1   08-MAR-96 1UBQ    0\n\
         {atoms}"
    );
    let c1 = parse_pdb_bytes(pdb_revdat.as_bytes(), Some("1ubq.pdb")).expect("pdb revdat");
    assert_eq!(
        c1[0].release_date,
        StructureReleaseDate::parse_iso_ymd("1996-03-08")
    );

    // Fallback to HEADER deposition date when no REVDAT 1 is present
    let pdb_header = format!(
        "HEADER    HYDROLASE                               15-OCT-91   1HDR\n\
         REVDAT   2   24-FEB-09 1HDR    1       VERSN\n\
         {atoms}"
    );
    let c2 = parse_pdb_bytes(pdb_header.as_bytes(), Some("1hdr.pdb")).expect("pdb header");
    assert_eq!(
        c2[0].release_date,
        StructureReleaseDate::parse_iso_ymd("1991-10-15")
    );

    // Non-ASCII HEADER / REVDAT lines never panic
    let pdb_non_ascii = format!(
        "HEADER    β-LACTAMASE                             08-MAR-96   1UTF\n\
         REVDAT   1   αβγ-96    1UTF    0\n\
         {atoms}"
    );
    let c3 = parse_pdb_bytes(pdb_non_ascii.as_bytes(), Some("1utf.pdb")).expect("non-ascii");
    assert_eq!(c3[0].release_date, None);
}

#[test]
fn lane_f_afdb_mmcif_and_pdb_trembl_vs_swissprot_classification() {
    use pvault_core::types::StructureSource;

    // 1. Swiss-Prot AFDB mmCIF (`AF-P0A6F5-F1`, `CH60_ECOLI`) -> AfdbSwissProt
    let sp_cif = format!(
        "data_AF-P0A6F5-F1\n\
         _entry.id AF-P0A6F5-F1\n\
         _database_2.database_id AlphaFoldDB\n\
         _struct_ref.db_name UNP\n\
         _struct_ref.pdbx_db_accession P0A6F5\n\
         _struct_ref.db_code CH60_ECOLI\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let sp_chains =
        parse_mmcif_bytes(sp_cif.as_bytes(), Some("AF-P0A6F5-F1-model_v4.cif")).expect("sp cif");
    assert_eq!(sp_chains[0].source, StructureSource::AfdbSwissProt);

    // 2. 10-char TrEMBL AFDB mmCIF (`AF-A0A1H8T0G2-F1`) -> AfdbProteome (NOT AfdbSwissProt!)
    let tr10_cif = format!(
        "data_AF-A0A1H8T0G2-F1\n\
         _entry.id AF-A0A1H8T0G2-F1\n\
         _database_2.database_id AlphaFoldDB\n\
         _struct_ref.db_name UNP\n\
         _struct_ref.pdbx_db_accession A0A1H8T0G2\n\
         _struct_ref.db_code A0A1H8T0G2_9CAUD\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let tr10_chains = parse_mmcif_bytes(tr10_cif.as_bytes(), Some("AF-A0A1H8T0G2-F1-model_v4.cif"))
        .expect("tr10 cif");
    assert_eq!(tr10_chains[0].source, StructureSource::AfdbProteome);

    // 3. 6-char TrEMBL AFDB mmCIF (`AF-Q12345-F1`, `db_code = Q12345_9CAUD`) -> AfdbProteome
    let tr6_cif = format!(
        "data_AF-Q12345-F1\n\
         _entry.id AF-Q12345-F1\n\
         _database_2.database_id AlphaFoldDB\n\
         _struct_ref.db_name UNP\n\
         _struct_ref.pdbx_db_accession Q12345\n\
         _struct_ref.db_code Q12345_9CAUD\n\
         {MINIMAL_MMCIF_ATOMS_2RES}"
    );
    let tr6_chains =
        parse_mmcif_bytes(tr6_cif.as_bytes(), Some("AF-Q12345-F1-model_v4.cif")).expect("tr6 cif");
    assert_eq!(tr6_chains[0].source, StructureSource::AfdbProteome);
}

#[test]
fn rm190_mmcif_struct_conn_intra_inter_homodimer_and_unmodeled() {
    use pvault_core::types::RawDisulfidePair;

    // mmCIF loop_ _struct_conn with:
    // - Intra-chain pair on chain A (label_seq 1 & 3, same symmetry 1_555)
    // - Inter-chain heterodimer pair A:2 <-> B:1 (different asym_id)
    // - Inter-chain homodimer symmetry-mate pair A:4 (1_555) <-> A:4 (2_555)
    // - Unmodeled same-chain partner A:5 <-> A:99 (same chain + same symmetry -> NOT inter-chain!)
    // - Non-Cys row A:6 (ALA) <-> A:1 -> ignored
    // - Non-disulf covale row -> ignored
    let cif = "\
data_9SSB
_entry.id 9SSB
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.pdbx_ptnr1_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.pdbx_ptnr2_PDB_ins_code
_struct_conn.ptnr2_symmetry
disulf1 DISULF A X 1 10 ? 1_555 A X 3 12 ? 1_555
disulf2 disulf A X 2 11 ? 1_555 B Y 1 20 ? 1_555
disulf3 disulf A X 4 13 ? 1_555 A X 4 13 ? 2_555
disulf4 disulf A X 5 14 ? 1_555 A X 99 108 ? 1_555
disulf5 disulf A X 6 15 ? 1_555 A X 1 10 ? 1_555
covale1 covale A X 1 10 ? 1_555 A X 2 11 ? 1_555
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 10 ? 0.0 0.0 0.0 15.0 X 1
ATOM 2 C CA . CYS A 1 10 ? 1.45 0.0 0.0 15.0 X 1
ATOM 3 C C . CYS A 1 10 ? 2.0 1.4 0.0 15.0 X 1
ATOM 4 N N . CYS A 2 11 ? 3.3 1.5 0.0 15.0 X 1
ATOM 5 C CA . CYS A 2 11 ? 4.0 2.8 0.0 15.0 X 1
ATOM 6 C C . CYS A 2 11 ? 5.5 2.7 0.0 15.0 X 1
ATOM 7 N N . CYS A 3 12 ? 6.8 2.8 0.0 15.0 X 1
ATOM 8 C CA . CYS A 3 12 ? 7.5 4.1 0.0 15.0 X 1
ATOM 9 C C . CYS A 3 12 ? 9.0 4.0 0.0 15.0 X 1
ATOM 10 N N . CYS A 4 13 ? 10.3 4.1 0.0 15.0 X 1
ATOM 11 C CA . CYS A 4 13 ? 11.0 5.4 0.0 15.0 X 1
ATOM 12 C C . CYS A 4 13 ? 12.5 5.3 0.0 15.0 X 1
ATOM 13 N N . CYS A 5 14 ? 13.8 5.4 0.0 15.0 X 1
ATOM 14 C CA . CYS A 5 14 ? 14.5 6.7 0.0 15.0 X 1
ATOM 15 C C . CYS A 5 14 ? 16.0 6.6 0.0 15.0 X 1
ATOM 16 N N . ALA A 6 15 ? 17.3 6.7 0.0 15.0 X 1
ATOM 17 C CA . ALA A 6 15 ? 18.0 8.0 0.0 15.0 X 1
ATOM 18 C C . ALA A 6 15 ? 19.5 7.9 0.0 15.0 X 1
ATOM 19 N N . CYS B 1 20 ? 30.0 0.0 0.0 15.0 Y 1
ATOM 20 C CA . CYS B 1 20 ? 31.45 0.0 0.0 15.0 Y 1
ATOM 21 C C . CYS B 1 20 ? 32.0 1.4 0.0 15.0 Y 1
ATOM 22 N N . ALA B 2 21 ? 33.3 1.5 0.0 15.0 Y 1
ATOM 23 C CA . ALA B 2 21 ? 34.0 2.8 0.0 15.0 Y 1
ATOM 24 C C . ALA B 2 21 ? 35.5 2.7 0.0 15.0 Y 1
";
    let chains = parse_mmcif_bytes(cif.as_bytes(), Some("9ssb.cif")).expect("parse 9SSB");
    assert_eq!(chains.len(), 2);
    assert_eq!(
        chains[0].disulfide_pairs,
        vec![RawDisulfidePair::try_new(0, 2).expect("pair")]
    );
    assert_eq!(
        chains[0].interchain_disulfide_positions,
        vec![1, 3],
        "Chain X must record heterodimer Cys idx 1 and symmetry-mate homodimer Cys idx 3, NOT unmodeled same-chain Cys idx 4"
    );
    assert!(chains[1].disulfide_pairs.is_empty());
    assert_eq!(chains[1].interchain_disulfide_positions, vec![0]);
}

#[test]
fn rm190_mmcif_scalar_kv_and_pdb_ssbond_disulfides() {
    use pvault_core::types::RawDisulfidePair;

    // 1. Single-row scalar KV _struct_conn.* with auth_seq_id fallback (label_seq_id = ?)
    let kv_cif = "\
data_9SKV
_entry.id 9SKV
_struct_conn.id disulf1
_struct_conn.conn_type_id disulf
_struct_conn.ptnr1_auth_asym_id A
_struct_conn.ptnr1_auth_seq_id 10
_struct_conn.pdbx_ptnr1_PDB_ins_code A
_struct_conn.ptnr2_auth_asym_id A
_struct_conn.ptnr2_auth_seq_id 11
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N CYS A 1 10 A 0.0 0.0 0.0 A 1
ATOM 2 C CA CYS A 1 10 A 1.45 0.0 0.0 A 1
ATOM 3 C C CYS A 1 10 A 2.0 1.4 0.0 A 1
ATOM 4 N N CYS A 2 11 ? 3.3 1.5 0.0 A 1
ATOM 5 C CA CYS A 2 11 ? 4.0 2.8 0.0 A 1
ATOM 6 C C CYS A 2 11 ? 5.5 2.7 0.0 A 1
";
    let kv_chains = parse_mmcif_bytes(kv_cif.as_bytes(), Some("9skv.cif")).expect("parse 9SKV");
    assert_eq!(
        kv_chains[0].disulfide_pairs,
        vec![RawDisulfidePair::try_new(0, 1).expect("pair")]
    );

    // 2. Legacy PDB SSBOND (short line without symmetry + homodimer 2555 symmetry line + ins_code)
    let pdb = "\
SSBOND   1 CYS A   10A   CYS A   12
SSBOND   2 CYS A   13    CYS A   13                          1555   2555  2.03
ATOM      1  N   CYS A  10A      0.000   0.000   0.000  1.00 15.00           N
ATOM      2  CA  CYS A  10A      1.450   0.000   0.000  1.00 15.00           C
ATOM      3  C   CYS A  10A      2.000   1.400   0.000  1.00 15.00           C
ATOM      4  N   CYS A  12       3.300   1.500   0.000  1.00 15.00           N
ATOM      5  CA  CYS A  12       4.000   2.800   0.000  1.00 15.00           C
ATOM      6  C   CYS A  12       5.500   2.700   0.000  1.00 15.00           C
ATOM      7  N   CYS A  13       6.800   2.800   0.000  1.00 15.00           N
ATOM      8  CA  CYS A  13       7.500   4.100   0.000  1.00 15.00           C
ATOM      9  C   CYS A  13       9.000   4.000   0.000  1.00 15.00           C
";
    let pdb_chains = parse_pdb_bytes(pdb.as_bytes(), Some("9ssb.pdb")).expect("parse PDB SSBOND");
    assert_eq!(
        pdb_chains[0].disulfide_pairs,
        vec![RawDisulfidePair::try_new(0, 1).expect("pair")]
    );
    assert_eq!(pdb_chains[0].interchain_disulfide_positions, vec![2]);
}

#[test]
fn crit4_ingest_direct_metal_positions_for_hbb_hec_and_legacy_pdb_element_absent_hem() {
    // 1. Legacy element-absent PDB Hemoglobin beta model:
    //    - His92 (idx 0): NE2 at 2.10 Å from HEM FE -> IN direct_metal_contact_positions
    //    - Cys93 (idx 1): SG at 3.60 Å from HEM vinyl CAB (and 6.20 Å from FE) -> IN contact_positions,
    //      NOT in direct_metal_contact_positions!
    //    - HEM carbon CA (atom name " CA ", element cols 77-78 omitted!) placed 2.40 Å from Cys93 SG
    //      must NOT be misclassified as a Calcium metal center!
    let pdb_hbb = "\
ATOM      1  N   HIS A  92       0.000   4.000   0.000  1.00 15.00
ATOM      2  CA  HIS A  92       0.000   3.000   0.000  1.00 15.00
ATOM      3  C   HIS A  92       1.200   3.000   0.000  1.00 15.00
ATOM      4  NE2 HIS A  92       0.000   2.100   0.000  1.00 15.00
ATOM      5  N   CYS A  93       6.200   3.500   0.000  1.00 15.00
ATOM      6  CA  CYS A  93       6.200   2.500   0.000  1.00 15.00
ATOM      7  C   CYS A  93       7.400   2.500   0.000  1.00 15.00
ATOM      8  SG  CYS A  93       6.200   0.000   0.000  1.00 15.00
TER
HETATM    9 FE   HEM A 200       0.000   0.000   0.000  1.00 15.00
HETATM   10  CAB HEM A 200       2.600   0.000   0.000  1.00 15.00
HETATM   11  CA  HEM A 200       3.800   0.000   0.000  1.00 15.00
END
";
    let hbb_chains = parse_pdb_bytes(pdb_hbb.as_bytes(), Some("1hbb.pdb")).expect("parse HBB");
    let hem = hbb_chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "HEM")
        .expect("HEM ligand");
    assert_eq!(hem.contact_positions, vec![0, 1]);
    assert_eq!(
        hem.direct_metal_contact_positions,
        vec![0],
        "His92 (2.1 Å to unnumbered FE) must be direct-metal; Cys93 (3.6 Å to CAB, 2.4 Å to ring carbon CA, 6.2 Å to FE) must NOT!"
    );

    // 2. Cytochrome c (HEC) covalent CXXCH thioether: Cys14 SG at 1.81 Å from CAB (6.0 Å from FE)
    //    MUST enter direct_metal_contact_positions alongside axial His18 (2.10 Å from FE)!
    let pdb_cytc = "\
ATOM      1  N   CYS A  14       6.000   3.500   0.000  1.00 15.00           N
ATOM      2  CA  CYS A  14       6.000   2.500   0.000  1.00 15.00           C
ATOM      3  C   CYS A  14       7.200   2.500   0.000  1.00 15.00           C
ATOM      4  SG  CYS A  14       6.000   0.000   0.000  1.00 15.00           S
ATOM      5  N   HIS A  18       0.000   4.000   0.000  1.00 15.00           N
ATOM      6  CA  HIS A  18       0.000   3.000   0.000  1.00 15.00           C
ATOM      7  C   HIS A  18       1.200   3.000   0.000  1.00 15.00           C
ATOM      8  NE2 HIS A  18       0.000   2.100   0.000  1.00 15.00           N
TER
HETATM    9 FE   HEC A 200       0.000   0.000   0.000  1.00 15.00          FE
HETATM   10  CAB HEC A 200       4.190   0.000   0.000  1.00 15.00           C
END
";
    let cyt_chains = parse_pdb_bytes(pdb_cytc.as_bytes(), Some("1hrc.pdb")).expect("parse Cyt c");
    let hec = cyt_chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "HEC")
        .expect("HEC ligand");
    assert_eq!(hec.contact_positions, vec![0, 1]);
    assert_eq!(
        hec.direct_metal_contact_positions,
        vec![0, 1],
        "Covalent HEC thioether Cys14 (1.81 Å SG-CAB) AND axial His18 (2.10 Å NE2-FE) must both enter direct_metal_contact_positions"
    );
}

#[test]
fn test_track_b_kcx_rubisco_mmcif_and_pdb_extended_reach_and_altloc() {
    // Rubisco-like MG site: KCX201 (CA at 11.5 Å > old 10.5 Å coarse cutoff, OQ1 at 2.15 Å from MG),
    // ASP203 (OD1 at 2.10 Å), GLU204 (OE1 at 2.15 Å), plus transition-state analog CAP.
    // Includes altLoc 'B' on KCX OQ1 to exercise INV-S1B-7 lockstep acidic-mask compaction.
    let cif = br"data_8RUC
_entry.id 8RUC
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
1 'polypeptide(L)' A
loop_
_chem_comp.id
_chem_comp.type
KCX 'L-peptide linking'
ASP 'L-peptide linking'
GLU 'L-peptide linking'
MG  NON-POLYMER
CAP NON-POLYMER
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
HETATM 1 N N . KCX A 1 201 ? 12.0 0.0 0.0 12.0 A 1
HETATM 2 C CA . KCX A 1 201 ? 11.5 0.0 0.0 12.0 A 1
HETATM 3 C C . KCX A 1 201 ? 11.0 1.4 0.0 12.0 A 1
HETATM 4 N NZ . KCX A 1 201 ? 4.0 0.0 0.0 12.0 A 1
HETATM 5 O OQ1 B KCX A 1 201 ? 8.0 8.0 8.0 12.0 A 1
HETATM 6 O OQ1 A KCX A 1 201 ? 2.15 0.0 0.0 12.0 A 1
ATOM   7 N N . ASP A 1 203 ? 0.0 5.5 0.0 12.0 A 1
ATOM   8 C CA . ASP A 1 203 ? 0.0 4.5 0.0 12.0 A 1
ATOM   9 C C . ASP A 1 203 ? 1.4 4.5 0.0 12.0 A 1
ATOM  10 O OD1 . ASP A 1 203 ? 0.0 2.10 0.0 12.0 A 1
ATOM  11 N N . GLU A 1 204 ? 0.0 0.0 5.5 12.0 A 1
ATOM  12 C CA . GLU A 1 204 ? 0.0 0.0 4.5 12.0 A 1
ATOM  13 C C . GLU A 1 204 ? 1.4 0.0 4.5 12.0 A 1
ATOM  14 O OE1 . GLU A 1 204 ? 0.0 0.0 2.15 12.0 A 1
HETATM 15 MG MG . MG B 2 . ? 0.0 0.0 0.0 10.0 A 1
HETATM 16 O O1 . CAP C 3 . ? -2.2 0.0 0.0 11.0 A 1
";
    let cif_chains = parse_mmcif_bytes(cif, Some("8ruc.cif")).expect("parse KCX mmCIF");
    assert_eq!(
        cif_chains[0].models[0].residues,
        vec![Residue::K, Residue::D, Residue::E]
    );
    let mg_cif = cif_chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "MG")
        .expect("MG in mmCIF");
    assert_eq!(mg_cif.contact_positions, vec![0, 1, 2]);
    assert_eq!(mg_cif.direct_metal_contact_positions, vec![0, 1, 2]);
    assert_eq!(mg_cif.chemistry.his_asp_glu_donors, 3);
    assert!(mg_cif.chemistry.donor_atom_count >= 3);

    // Identical geometry in legacy PDB format (altLoc 'A' preferred over 'B').
    let pdb = "\
HETATM    1  N   KCX A 201      12.000   0.000   0.000  1.00 12.00           N
HETATM    2  CA  KCX A 201      11.500   0.000   0.000  1.00 12.00           C
HETATM    3  C   KCX A 201      11.000   1.400   0.000  1.00 12.00           C
HETATM    4  NZ  KCX A 201       4.000   0.000   0.000  1.00 12.00           N
HETATM    5  OQ1BKCX A 201       8.000   8.000   8.000  1.00 12.00           O
HETATM    6  OQ1AKCX A 201       2.150   0.000   0.000  1.00 12.00           O
ATOM      7  N   ASP A 203       0.000   5.500   0.000  1.00 12.00           N
ATOM      8  CA  ASP A 203       0.000   4.500   0.000  1.00 12.00           C
ATOM      9  C   ASP A 203       1.400   4.500   0.000  1.00 12.00           C
ATOM     10  OD1 ASP A 203       0.000   2.100   0.000  1.00 12.00           O
ATOM     11  N   GLU A 204       0.000   0.000   5.500  1.00 12.00           N
ATOM     12  CA  GLU A 204       0.000   0.000   4.500  1.00 12.00           C
ATOM     13  C   GLU A 204       1.400   0.000   4.500  1.00 12.00           C
ATOM     14  OE1 GLU A 204       0.000   0.000   2.150  1.00 12.00           O
TER
HETATM   15 MG    MG A 500       0.000   0.000   0.000  1.00 10.00          MG
HETATM   16  O1  CAP A 501      -2.200   0.000   0.000  1.00 11.00           O
END
";
    let pdb_chains = parse_pdb_bytes(pdb.as_bytes(), Some("8ruc.pdb")).expect("parse KCX PDB");
    assert_eq!(
        pdb_chains[0].models[0].residues,
        vec![Residue::K, Residue::D, Residue::E]
    );
    let mg_pdb = pdb_chains[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "MG")
        .expect("MG in PDB");
    assert_eq!(mg_pdb.direct_metal_contact_positions, vec![0, 1, 2]);
    assert_eq!(mg_pdb.chemistry.his_asp_glu_donors, 3);
    assert!(mg_pdb.chemistry.donor_atom_count >= 3);
}

#[test]
fn test_track_b_modified_ptm_mutual_exclusion_and_polyatomic_gating() {
    // 1. SEP + TPO + PTR -> each increments his_asp_glu_donors on monoatomic MG;
    //    HYP (mapped to P) & FME (mapped to M) -> 0 his_asp_glu_donors;
    //    CGU (mapped to E) -> strictly 1 (zero double-counting);
    //    CSO / CSD (mapped to C) -> strictly cys_donors (0 his_asp_glu_donors);
    //    SEC (mapped to U) -> strictly cys_donors on ZN/SF4.
    let pdb_mg = "\
HETATM    1  N   SEP A   1       5.500   0.000   0.000  1.00 12.00           N
HETATM    2  CA  SEP A   1       4.500   0.000   0.000  1.00 12.00           C
HETATM    3  C   SEP A   1       4.500   1.400   0.000  1.00 12.00           C
HETATM    4  O1P SEP A   1       2.100   0.000   0.000  1.00 12.00           O
HETATM    5  N   CGU A   2       0.000   5.500   0.000  1.00 12.00           N
HETATM    6  CA  CGU A   2       0.000   4.500   0.000  1.00 12.00           C
HETATM    7  C   CGU A   2       1.400   4.500   0.000  1.00 12.00           C
HETATM    8  OE1 CGU A   2       0.000   2.100   0.000  1.00 12.00           O
HETATM    9  N   HYP A   3       0.000   0.000   5.500  1.00 12.00           N
HETATM   10  CA  HYP A   3       0.000   0.000   4.500  1.00 12.00           C
HETATM   11  C   HYP A   3       1.400   0.000   4.500  1.00 12.00           C
HETATM   12  OD1 HYP A   3       0.000   0.000   2.100  1.00 12.00           O
HETATM   13  N   CSO A   4      -5.500   0.000   0.000  1.00 12.00           N
HETATM   14  CA  CSO A   4      -4.500   0.000   0.000  1.00 12.00           C
HETATM   15  C   CSO A   4      -4.500   1.400   0.000  1.00 12.00           C
HETATM   16  SG  CSO A   4      -2.300   0.000   0.000  1.00 12.00           S
HETATM   17  OD  CSO A   4      -2.100   0.200   0.000  1.00 12.00           O
TER
HETATM   18 MG    MG A 500       0.000   0.000   0.000  1.00 10.00          MG
END
";
    let chains_mg = parse_pdb_bytes(pdb_mg.as_bytes(), Some("ptm_mg.pdb")).expect("parse PTM MG");
    let mg = chains_mg[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "MG")
        .expect("MG");
    // SEP (+1) + CGU (+1, no double count) = 2; HYP (+0) and CSO (+0 to his_asp_glu, +1 to cys).
    assert_eq!(mg.chemistry.his_asp_glu_donors, 2);
    assert_eq!(mg.chemistry.cys_donors, 1);

    // 2. Polyatomic SF4 cluster with 2 CYS + 1 SEC + 1 SEP contacting non-metal S1:
    //    SEC increments cys_donors (total 3), while SEP must NOT increment his_asp_glu_donors on SF4!
    let pdb_sf4 = "\
ATOM      1  N   CYS A   1       5.500   0.000   0.000  1.00 12.00           N
ATOM      2  CA  CYS A   1       4.500   0.000   0.000  1.00 12.00           C
ATOM      3  C   CYS A   1       4.500   1.400   0.000  1.00 12.00           C
ATOM      4  SG  CYS A   1       2.250   0.000   0.000  1.00 12.00           S
ATOM      5  N   CYS A   2       0.000   5.500   0.000  1.00 12.00           N
ATOM      6  CA  CYS A   2       0.000   4.500   0.000  1.00 12.00           C
ATOM      7  C   CYS A   2       1.400   4.500   0.000  1.00 12.00           C
ATOM      8  SG  CYS A   2       0.000   2.250   0.000  1.00 12.00           S
HETATM    9  N   SEC A   3       0.000   0.000   5.500  1.00 12.00           N
HETATM   10  CA  SEC A   3       0.000   0.000   4.500  1.00 12.00           C
HETATM   11  C   SEC A   3       1.400   0.000   4.500  1.00 12.00           C
HETATM   12 SE   SEC A   3       0.000   0.000   2.350  1.00 12.00          SE
HETATM   13  N   SEP A   4      -5.500   0.000   0.000  1.00 12.00           N
HETATM   14  CA  SEP A   4      -4.500   0.000   0.000  1.00 12.00           C
HETATM   15  C   SEP A   4      -4.500   1.400   0.000  1.00 12.00           C
HETATM   16  O1P SEP A   4      -2.200   0.000   0.000  1.00 12.00           O
TER
HETATM   17 FE1  SF4 A 500       0.000   0.000   0.000  1.00 10.00          FE
HETATM   18 S1   SF4 A 500      -1.500   0.000   0.000  1.00 10.00           S
END
";
    let chains_sf4 =
        parse_pdb_bytes(pdb_sf4.as_bytes(), Some("sec_sf4.pdb")).expect("parse SEC SF4");
    assert_eq!(
        chains_sf4[0].models[0].residues,
        vec![Residue::C, Residue::C, Residue::U, Residue::S]
    );
    let sf4 = chains_sf4[0]
        .ligand_contacts
        .iter()
        .find(|l| l.code.as_str() == "SF4")
        .expect("SF4");
    assert_eq!(sf4.chemistry.cys_donors, 3);
    assert_eq!(
        sf4.chemistry.his_asp_glu_donors, 0,
        "Polyatomic SF4 must never promote modified acidic SEP into his_asp_glu_donors"
    );
}
