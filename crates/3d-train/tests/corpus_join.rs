//! Integration tests for `pvault_3d_train` cross-vault correspondence joining.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_3d_train::join_p3d_with_pfam_vaults;
use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
use pvault_storage::p3d::format::P3dChainInput;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::p3d::writer::StructureVaultWriter;

#[test]
fn test_rm120_train_3di_corpus_join_modality_gate_and_priority_ranking() {
    let dir = tempfile::tempdir().unwrap();
    let seq_bytes = b"MKTIIALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRS";
    let residues: Vec<pvault_core::types::Residue> = seq_bytes
        .iter()
        .filter_map(|&b| pvault_core::types::Residue::from_ascii(b))
        .collect();
    let pfam_path = dir.path().join("pfam_mini.pvault");
    let mut v_writer =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    v_writer
        .add_cluster(pvault_storage::writer::IngestCluster {
            family_accession: "PF00001.1".to_owned(),
            family_id_name: "7tm_1".to_owned(),
            centroid: residues.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![pvault_storage::writer::IngestMember::centroid(
                "P99999/1-40".to_owned(),
                "Test domain".to_owned(),
                TaxId::new(9606),
                40,
            )],
        })
        .unwrap();
    v_writer.finish(&pfam_path).unwrap();

    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
    let span = CanonicalSpan0::from_raw(0, 40).unwrap();
    let p3d_path = dir.path().join("train_mini.p3d");
    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, src, res_a, c0, c1) in [
        ("AF-LOW", StructureSource::AfdbSwissProt, None, 55u8, 45u8),
        ("AF-HIGH", StructureSource::AfdbSwissProt, None, 92, 85),
        ("1LOW_A", StructureSource::WwPdb, Some(4.2f32), 95, 120),
        ("1XRY_A", StructureSource::WwPdb, Some(1.8f32), 36, 48),
    ] {
        p3d_writer
            .add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: Some("P99999".to_owned()),
                description: acc.to_owned(),
                tax_id: TaxId::new(9606),
                span,
                resolution: res_a
                    .and_then(pvault_core::types::ExperimentalResolution::from_angstroms),
                source: src,
                col0_quality_q: c0,
                col1_worst_quality_q: c1,
                residues: residues.clone(),
                states_3di: states_3di.clone(),
                state0_frame: frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .unwrap();
    }
    p3d_writer.finish(&p3d_path).unwrap();

    let p3d_reader = StructureVaultReader::open_path(&p3d_path).unwrap();
    let pfam_reader = pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&pfam_path).unwrap(),
    )
    .unwrap();
    let joined = join_p3d_with_pfam_vaults(&p3d_reader, &[pfam_reader], 70);
    let doms = joined.get("PF00001").expect("PF00001 joined");
    // Dedup by (vault_idx, seq_id) retains the highest-priority chain (1XRY_A at 1.8A, ahead of AF-HIGH, while 1LOW_A 4.2A & AF-LOW 55 are gated out!)
    assert_eq!(doms.len(), 1);
    let winner = p3d_reader.load_chain(doms[0].p3d_chain_id).unwrap();
    assert_eq!(winner.accession, "1XRY_A");
}
