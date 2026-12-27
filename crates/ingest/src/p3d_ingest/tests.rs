use super::archive_decompress::{RawArchiveEntry, decompress_gzip_into};
use super::chain_assembly::decode_structure_entry;
use super::merge::is_conformation_dir_strictly_monotonic;
use super::*;
use flate2::Compression;
use flate2::write::GzEncoder;
use flate2::{Crc, Decompress};
use pvault_core::types::{
    OwnedInputLineageTopology, P3dChainId, P3dSectionKind, SeqId, StructureSource, TaxId,
};
use pvault_storage::format::p3d_companion_quartet_paths;
use pvault_storage::p3d::reader::StructureVaultReader;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[test]
fn test_decompress_gzip_into_single_and_multi_member_and_truncated() {
    let mut decomp = Decompress::new(false);
    let mut out = Vec::new();

    // 1. Single-member high-compression ratio (> 8x) payload
    let raw_a = vec![b'A'; 200_000];
    let mut enc_a = GzEncoder::new(Vec::new(), Compression::fast());
    enc_a.write_all(&raw_a).unwrap();
    let gz_a = enc_a.finish().unwrap();

    let len_a = decompress_gzip_into(&mut decomp, &gz_a, &mut out, "single.cif.gz").unwrap();
    assert_eq!(&out[..len_a], &raw_a[..]);

    // 2. Concatenated multi-member gzip stream
    let raw_b = b"data_TEST\n_entry.id TEST\n";
    let mut enc_b = GzEncoder::new(Vec::new(), Compression::fast());
    enc_b.write_all(raw_b).unwrap();
    let gz_b = enc_b.finish().unwrap();

    let mut multi_gz = gz_a.clone();
    multi_gz.extend_from_slice(&gz_b);
    let len_multi = decompress_gzip_into(&mut decomp, &multi_gz, &mut out, "multi.cif.gz").unwrap();
    assert_eq!(len_multi, raw_a.len() + raw_b.len());
    assert_eq!(&out[..raw_a.len()], &raw_a[..]);
    assert_eq!(&out[raw_a.len()..len_multi], &raw_b[..]);

    // 3. Truncated gzip stream fails deterministically without hanging
    let truncated = &gz_a[..gz_a.len() / 2];
    assert!(decompress_gzip_into(&mut decomp, truncated, &mut out, "trunc.cif.gz").is_err());

    // 4. Single corrupted byte in stored DEFLATE payload with matching ISIZE fails closed with CRC32 mismatch
    let raw_stored = b"data_CRC_TEST\n_entry.id 1TST\n";
    let mut crc_stored = Crc::new();
    crc_stored.update(raw_stored);
    let len_u16 = u16::try_from(raw_stored.len()).unwrap();
    let nlen_u16 = !len_u16;
    let mut gz_stored = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03];
    gz_stored.push(0x01); // BFINAL=1, BTYPE=00 (stored uncompressed block)
    gz_stored.extend_from_slice(&len_u16.to_le_bytes());
    gz_stored.extend_from_slice(&nlen_u16.to_le_bytes());
    gz_stored.extend_from_slice(raw_stored);
    gz_stored.extend_from_slice(&crc_stored.sum().to_le_bytes());
    let isize_u32 = u32::try_from(raw_stored.len()).unwrap();
    gz_stored.extend_from_slice(&isize_u32.to_le_bytes());

    // Baseline stored block succeeds
    let ok_len =
        decompress_gzip_into(&mut decomp, &gz_stored, &mut out, "stored_ok.cif.gz").unwrap();
    assert_eq!(&out[..ok_len], raw_stored);

    // Corrupt 1 literal payload byte (ISIZE still matches!)
    let mut gz_bad_payload = gz_stored.clone();
    gz_bad_payload[15] ^= 0x01;
    let err_payload =
        decompress_gzip_into(&mut decomp, &gz_bad_payload, &mut out, "bad_pay.cif.gz").unwrap_err();
    assert!(
        err_payload.to_string().contains("CRC32 mismatch"),
        "Expected CRC32 mismatch error, got: {err_payload}"
    );

    // Corrupt 1 byte in stored CRC32 trailer (ISIZE still matches!)
    let mut gz_bad_crc = gz_stored;
    let crc_offset = gz_bad_crc.len() - 8;
    gz_bad_crc[crc_offset] ^= 0x01;
    let err_crc =
        decompress_gzip_into(&mut decomp, &gz_bad_crc, &mut out, "bad_crc.cif.gz").unwrap_err();
    assert!(
        err_crc.to_string().contains("CRC32 mismatch"),
        "Expected CRC32 mismatch error, got: {err_crc}"
    );
}

#[test]
fn test_decode_structure_entry_deduplicates_homooligomer_chains() {
    let multi_chain_cif = br"data_1TST
_entry.id 1TST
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 10 N N . MET B 1 ? 32.686 15.247 -3.772 20.00 1
ATOM 11 C CA . MET B 1 ? 31.336 14.934 -4.298 20.00 1
ATOM 12 C C . MET B 1 ? 30.839 13.681 -3.599 20.00 1
ATOM 13 N N . ALA B 2 ? 29.671 13.715 -2.955 20.00 1
ATOM 14 C CA . ALA B 2 ? 29.060 12.506 -2.402 20.00 1
ATOM 15 C C . ALA B 2 ? 28.405 11.716 -3.546 20.00 1
ATOM 16 N N . SER B 3 ? 28.923 10.532 -3.860 20.00 1
ATOM 17 C CA . SER B 3 ? 28.248 9.584 -4.743 20.00 1
ATOM 18 C C . SER B 3 ? 27.212 8.818 -3.922 20.00 1
ATOM 19 N N . MET C 1 ? 42.686 15.247 -3.772 20.00 1
ATOM 20 C CA . MET C 1 ? 41.336 14.934 -4.298 20.00 1
ATOM 21 C C . MET C 1 ? 40.839 13.681 -3.599 20.00 1
ATOM 22 N N . ALA C 2 ? 39.671 13.715 -2.955 20.00 1
ATOM 23 C CA . ALA C 2 ? 39.060 12.506 -2.402 20.00 1
ATOM 24 C C . ALA C 2 ? 38.405 11.716 -3.546 20.00 1
ATOM 25 N N . VAL C 3 ? 38.923 10.532 -3.860 20.00 1
ATOM 26 C CA . VAL C 3 ? 38.248 9.584 -4.743 20.00 1
ATOM 27 C C . VAL C 3 ? 37.212 8.818 -3.922 20.00 1
";
    let entry = RawArchiveEntry {
        name: "1tst.cif".to_owned(),
        payload: multi_chain_cif.to_vec(),
    };
    // Without chain_filter: identical chain B (MAS) is deduplicated; distinct chain C (MAV) is kept
    let decoded =
        decode_structure_entry(&entry, false, Some(StructureSource::WwPdb), None, None).unwrap();
    assert_eq!(decoded.chains.len(), 2);
    assert_eq!(decoded.chains[0].0.common.accession, "1TST_A");
    assert_eq!(decoded.chains[1].0.common.accession, "1TST_C");

    // With explicit chain_filter = Some('B'): chain B is explicitly selected
    let decoded_b =
        decode_structure_entry(&entry, false, Some(StructureSource::WwPdb), None, Some('B'))
            .unwrap();
    assert_eq!(decoded_b.chains.len(), 1);
    assert_eq!(decoded_b.chains[0].0.common.accession, "1TST_B");
}

#[test]
fn test_merge_p3d_vaults_single_input_preserves_multi_source_topology_and_persists_stats() {
    let dir = tempfile::tempdir().unwrap();
    let cif_a = dir.path().join("1tst.cif");
    let cif_b = dir.path().join("2tst.cif");
    let payload_a = br"data_1TST
_entry.id 1TST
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
";
    let payload_b = br"data_2TST
_entry.id 2TST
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . VAL A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . VAL A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . VAL A 3 ? 17.212 8.818 -3.922 20.00 1
";
    fs::write(&cif_a, payload_a).unwrap();
    fs::write(&cif_b, payload_b).unwrap();

    let shard_a = dir.path().join("shard_a.p3d");
    let shard_b = dir.path().join("shard_b.p3d");
    let opts = P3dIngestOptions::default();
    ingest_3d_paths(&[cif_a], &shard_a, &opts).unwrap();
    ingest_3d_paths(&[cif_b], &shard_b, &opts).unwrap();

    let merged_v1 = dir.path().join("merged_v1.p3d");
    let r1 = merge_p3d_vaults(&[shard_a, shard_b], &merged_v1, &opts).unwrap();
    assert!(matches!(
        r1.provenance.topology,
        Some(OwnedInputLineageTopology::StructureShards { file_count, .. }) if file_count.get() == 2
    ));

    let merged_v2 = dir.path().join("merged_v2.p3d");
    let r2 = merge_p3d_vaults(&[merged_v1], &merged_v2, &opts).unwrap();
    assert_eq!(r2.provenance.topology, r1.provenance.topology);
    assert_eq!(
        r2.provenance.merkle_root_sha256,
        r1.provenance.merkle_root_sha256
    );

    let reader = StructureVaultReader::open_path(&merged_v2).unwrap();
    assert!(reader.index_view().soa_3d().column_stats().is_some());
    let p1d = reader.companion_p1d();
    assert!(
        p1d.index_view()
            .soa_biophys()
            .is_some_and(|s| s.column_stats().is_some())
    );
    let meta = p1d.metadata();
    assert_ne!(meta.bucket_trigram_bloom(0), u64::MAX);
}

#[test]
fn test_sifts_tsv_enrichment_on_merge_3d() {
    let dir = tempfile::tempdir().unwrap();
    let cif_path = dir.path().join("1tst.cif");
    let payload = br"data_1TST
_entry.id 1TST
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
";
    fs::write(&cif_path, payload).unwrap();

    let base_p3d = dir.path().join("base.p3d");
    ingest_3d_paths(&[cif_path], &base_p3d, &P3dIngestOptions::default()).unwrap();

    let sifts_unp = dir.path().join("pdb_chain_uniprot.tsv");
    fs::write(
        &sifts_unp,
        "# 2026/01/01\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n1tst\tA\tP69905\t1\t3\t1\t3\t25\t27\n",
    )
    .unwrap();
    let sifts_tax = dir.path().join("pdb_chain_taxonomy.tsv");
    fs::write(
        &sifts_tax,
        "PDB\tCHAIN\tTAX_ID\tSCIENTIFIC_NAME\n1tst\tA\t9606\tHomo sapiens\n",
    )
    .unwrap();

    let enriched_p3d = dir.path().join("enriched.p3d");
    let merge_opts = P3dIngestOptions {
        sifts_uniprot_tsv: Some(sifts_unp),
        sifts_taxonomy_tsv: Some(sifts_tax),
        ..P3dIngestOptions::default()
    };
    merge_p3d_vaults(&[base_p3d], &enriched_p3d, &merge_opts).unwrap();

    let reader = StructureVaultReader::open_path(&enriched_p3d).unwrap();
    let cid = P3dChainId::new(0).unwrap();
    assert_eq!(reader.secondary_accession(cid), Some("P69905"));
    let sid = SeqId::new(0).unwrap();
    assert_eq!(reader.metadata().seq_tax_id(sid), TaxId::new(9606));
    let (_, desc) = reader.metadata().get_header(sid).unwrap();
    assert!(desc.contains("[OS=Homo sapiens]"));
    let entry = &reader.index_view().chains()[0];
    assert_eq!(entry.span_start, 24);
}

fn write_multi_and_single_model_test_cifs(dir: &Path) -> (PathBuf, PathBuf) {
    let multi_model_cif = dir.join("1mcf.cif");
    let single_model_cif = dir.join("2scf.cif");
    let payload_multi = br"data_1MCF
_entry.id 1MCF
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 10 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 2
ATOM 11 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 2
ATOM 12 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 2
ATOM 13 N N . ALA A 2 ? 19.800 13.850 -2.800 20.00 2
ATOM 14 C CA . ALA A 2 ? 19.250 12.650 -2.250 20.00 2
ATOM 15 C C . ALA A 2 ? 18.550 11.850 -3.400 20.00 2
ATOM 16 N N . SER A 3 ? 19.100 10.700 -3.700 20.00 2
ATOM 17 C CA . SER A 3 ? 18.450 9.750 -4.550 20.00 2
ATOM 18 C C . SER A 3 ? 17.400 9.000 -3.750 20.00 2
";
    let payload_single = br"data_2SCF
_entry.id 2SCF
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
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . VAL A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . VAL A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . VAL A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . LEU A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . LEU A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . LEU A 3 ? 17.212 8.818 -3.922 20.00 1
";
    fs::write(&multi_model_cif, payload_multi).unwrap();
    fs::write(&single_model_cif, payload_single).unwrap();
    (multi_model_cif, single_model_cif)
}

#[test]
fn test_merge_p3d_vaults_zero_redecode_multi_conf_and_direct_pack_splice() {
    let dir = tempfile::tempdir().unwrap();
    let (multi_model_cif, single_model_cif) = write_multi_and_single_model_test_cifs(dir.path());

    let shard_a = dir.path().join("shard_a.p3d");
    let shard_b = dir.path().join("shard_b.p3d");
    let opts = P3dIngestOptions::default();
    ingest_3d_paths(&[multi_model_cif], &shard_a, &opts).unwrap();
    ingest_3d_paths(&[single_model_cif], &shard_b, &opts).unwrap();

    // Pass 1: Merge two shards (including multi-conformation chain) into merged1.p3d
    let merged1 = dir.path().join("merged1.p3d");
    let rep1 = merge_p3d_vaults(&[shard_a, shard_b], &merged1, &opts).unwrap();
    assert_eq!(rep1.num_chains, 2);
    assert_eq!(rep1.num_conformations, 3);

    let reader1 = StructureVaultReader::open_path(&merged1).unwrap();
    reader1.verify_checksums().unwrap();
    let view1 = reader1.index_view();
    let conf_desc1 = view1.header().descriptor(P3dSectionKind::ConformationArena);
    assert!(is_conformation_dir_strictly_monotonic(
        view1.confs(),
        conf_desc1.byte_len
    ));

    // Pass 2: Single-vault merge on already-monotonic merged1.p3d exercises direct_pack_splice
    let merged2 = dir.path().join("merged2.p3d");
    let rep2 = merge_p3d_vaults(std::slice::from_ref(&merged1), &merged2, &opts).unwrap();
    assert_eq!(rep2.num_chains, 2);
    assert_eq!(rep2.num_conformations, 3);

    let reader2 = StructureVaultReader::open_path(&merged2).unwrap();
    reader2.verify_checksums().unwrap();
    let view2 = reader2.index_view();
    let conf_desc2 = view2.header().descriptor(P3dSectionKind::ConformationArena);
    assert_eq!(conf_desc2.byte_len, conf_desc1.byte_len);
    assert_eq!(conf_desc2.crc32c, conf_desc1.crc32c);

    for raw_cid in 0..2u32 {
        let cid = P3dChainId::new(raw_cid).unwrap();
        let c1 = reader1.load_chain(cid).unwrap();
        let c2 = reader2.load_chain(cid).unwrap();
        assert_eq!(c1.accession, c2.accession);
        assert_eq!(c1.residues, c2.residues);
        assert_eq!(c1.ensemble.state0.to_bytes(), c2.ensemble.state0.to_bytes());
        assert_eq!(
            c1.ensemble.variant_deltas.len(),
            c2.ensemble.variant_deltas.len()
        );
    }
}

#[test]
fn test_scan_directory_structure_files_walks_nested_shards_dedups_and_flags_zero_byte() {
    let dir = tempfile::tempdir().unwrap();
    let empty_root = dir.path().join("empty_wwpdb");
    fs::create_dir_all(&empty_root).unwrap();
    let empty_scan = scan_directory_structure_files(&empty_root).unwrap();
    assert!(empty_scan.files.is_empty());
    assert_eq!(empty_scan.total_bytes, 0);

    let wwpdb = dir.path().join("wwpdb_mmcif");
    let shard_ab = wwpdb.join("ab");
    let shard_cd = wwpdb.join("cd");
    let hidden_dir = wwpdb.join(".staging");
    fs::create_dir_all(&shard_ab).unwrap();
    fs::create_dir_all(&shard_cd).unwrap();
    fs::create_dir_all(&hidden_dir).unwrap();

    let (cif_a, cif_b) = write_multi_and_single_model_test_cifs(dir.path());
    let bytes_a = fs::read(&cif_a).unwrap();
    let bytes_b = fs::read(&cif_b).unwrap();

    fs::write(shard_ab.join("1abc.cif"), &bytes_a).unwrap();
    fs::write(shard_ab.join("1abc.pdb"), b"HEADER    DUPLICATE PDB\n").unwrap();
    fs::write(shard_cd.join("2cde.cif"), &bytes_b).unwrap();
    fs::write(hidden_dir.join("9hid.cif"), &bytes_a).unwrap();

    let scan = scan_directory_structure_files(&wwpdb).unwrap();
    assert_eq!(
        scan.files,
        vec![shard_ab.join("1abc.cif"), shard_cd.join("2cde.cif")]
    );
    assert_eq!(scan.deduplicated_pdb_entries, 1);
    assert_eq!(scan.total_bytes, (bytes_a.len() + bytes_b.len()) as u64);
    assert!(scan.zero_byte_files.is_empty());

    // End-to-end directory ingestion over nested 2-level shard subdirectories succeeds
    let out_p3d = dir.path().join("nested_wwpdb.p3d");
    let rep = ingest_3d_paths(
        std::slice::from_ref(&wwpdb),
        &out_p3d,
        &P3dIngestOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.num_chains, 2);
    assert_eq!(rep.deduplicated_pdb_entries, 1);

    // Zero-byte stub inside a nested shard is flagged by scan and rejected by ingest
    let zero_stub = shard_cd.join("3zer.cif.gz");
    fs::write(&zero_stub, b"").unwrap();
    let scan_with_stub = scan_directory_structure_files(&wwpdb).unwrap();
    assert_eq!(scan_with_stub.zero_byte_files, vec![zero_stub]);
    let err = ingest_3d_paths(
        &[wwpdb],
        &dir.path().join("should_fail.p3d"),
        &P3dIngestOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("0 bytes"));
}

#[test]
fn test_merge_p3d_vaults_tolerates_stale_p1d_section6_schema_and_rebuilds_strict_output() {
    let dir = tempfile::tempdir().unwrap();
    let (cif_a, cif_b) = write_multi_and_single_model_test_cifs(dir.path());
    let stale_p3d = dir.path().join("stale_structures.p3d");
    let opts = P3dIngestOptions::default();
    ingest_3d_paths(&[cif_a, cif_b], &stale_p3d, &opts).unwrap();

    pvault_storage::format::simulate_stale_p3d_p1d_section6(&stale_p3d).unwrap();

    // Strict open_path rejects the stale Section 6 byte length
    let strict_err = StructureVaultReader::open_path(&stale_p3d)
        .err()
        .expect("strict StructureVaultReader::open_path must reject stale Section 6");
    assert!(
        strict_err
            .to_string()
            .contains("Section 6 (SoaBiophysIndex) byte length"),
        "unexpected strict error: {strict_err:#}"
    );

    // Zero-redecode merge-3d succeeds via open_path_for_merge and writes a fresh strict Section 6
    let upgraded_p3d = dir.path().join("upgraded_structures.p3d");
    let rep = merge_p3d_vaults(std::slice::from_ref(&stale_p3d), &upgraded_p3d, &opts).unwrap();
    assert_eq!(rep.num_chains, 2);
    assert_eq!(rep.num_conformations, 3);

    let expected_quartet_bytes: u64 = p3d_companion_quartet_paths(&stale_p3d)
        .iter()
        .map(|p| fs::metadata(p).unwrap().len())
        .sum();
    assert_eq!(rep.input_bytes, expected_quartet_bytes);

    let upgraded_reader = StructureVaultReader::open_path(&upgraded_p3d).unwrap();
    upgraded_reader.verify_checksums().unwrap();
    upgraded_reader.companion_p1d().verify_checksums().unwrap();
    assert!(
        upgraded_reader
            .companion_p1d()
            .index_view()
            .soa_biophys()
            .is_some_and(|s| s.column_stats().is_some())
    );
}

const TEST_CIF_ATOM_HEADER: &str = "loop_\n\
_atom_site.group_PDB\n\
_atom_site.id\n\
_atom_site.type_symbol\n\
_atom_site.label_atom_id\n\
_atom_site.label_alt_id\n\
_atom_site.label_comp_id\n\
_atom_site.label_asym_id\n\
_atom_site.label_seq_id\n\
_atom_site.pdbx_PDB_ins_code\n\
_atom_site.Cartn_x\n\
_atom_site.Cartn_y\n\
_atom_site.Cartn_z\n\
_atom_site.B_iso_or_equiv\n\
_atom_site.pdbx_PDB_model_num\n";

fn write_rm120_modality_test_inputs(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let xray_cif = dir.join("1xry.cif");
    let nmr_cif = dir.join("2nmr.cif");
    let afdb_cif = dir.join("AF-P12345-F1-model_v4.cif");
    fs::write(
        &xray_cif,
        format!(
            "data_1XRY\n_entry.id 1XRY\n_refine.ls_d_res_high 1.75\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . LYS A 1 ? 22.686 15.247 -3.772 18.00 1\n\
ATOM 2 C CA . LYS A 1 ? 21.336 14.934 -4.298 18.00 1\n\
ATOM 3 C C . LYS A 1 ? 20.839 13.681 -3.599 18.00 1\n\
ATOM 4 C CB . LYS A 1 ? 20.410 16.120 -4.110 19.00 1\n\
ATOM 5 C CG . LYS A 1 ? 19.020 15.840 -4.650 20.00 1\n\
ATOM 6 C CD . LYS A 1 ? 18.110 17.050 -4.490 21.00 1\n\
ATOM 7 C CE . LYS A 1 ? 16.720 16.760 -5.030 22.00 1\n\
ATOM 8 N NZ . LYS A 1 ? 15.840 17.950 -4.880 24.00 1\n\
ATOM 9 N N . ALA A 2 ? 19.671 13.715 -2.955 22.00 1\n\
ATOM 10 C CA . ALA A 2 ? 19.060 12.506 -2.402 22.00 1\n\
ATOM 11 C C . ALA A 2 ? 18.405 11.716 -3.546 22.00 1\n\
ATOM 12 N N . SER A 3 ? 18.923 10.532 -3.860 30.00 1\n\
ATOM 13 C CA . SER A 3 ? 18.248 9.584 -4.743 30.00 1\n\
ATOM 14 C C . SER A 3 ? 17.212 8.818 -3.922 30.00 1\n"
        ),
    )
    .unwrap();
    fs::write(
        &nmr_cif,
        format!(
            "data_2NMR\n_entry.id 2NMR\n_exptl.method 'SOLUTION NMR'\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 0.00 1\n\
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 0.00 1\n\
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 0.00 1\n\
ATOM 4 N N . VAL A 2 ? 19.671 13.715 -2.955 0.00 1\n\
ATOM 5 C CA . VAL A 2 ? 19.060 12.506 -2.402 0.00 1\n\
ATOM 6 C C . VAL A 2 ? 18.405 11.716 -3.546 0.00 1\n\
ATOM 7 N N . GLY A 3 ? 18.923 10.532 -3.860 0.00 1\n\
ATOM 8 C CA . GLY A 3 ? 18.248 9.584 -4.743 0.00 1\n\
ATOM 9 C C . GLY A 3 ? 17.212 8.818 -3.922 0.00 1\n"
        ),
    )
    .unwrap();
    fs::write(
        &afdb_cif,
        format!(
            "data_AF_P12345_F1\n_entry.id AF-P12345-F1\n_ma_qa_metric_global.metric_value 73.3\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . LYS A 1 ? 22.686 15.247 -3.772 92.00 1\n\
ATOM 2 C CA . LYS A 1 ? 21.336 14.934 -4.298 92.00 1\n\
ATOM 3 C C . LYS A 1 ? 20.839 13.681 -3.599 92.00 1\n\
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 90.00 1\n\
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 90.00 1\n\
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 90.00 1\n\
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 38.00 1\n\
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 38.00 1\n\
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 38.00 1\n"
        ),
    )
    .unwrap();
    (xray_cif, nmr_cif, afdb_cif)
}

#[test]
fn test_rm120_end_to_end_ingest_chi_slab_nmr_elision_filtering_slice_and_export() {
    let dir = tempfile::tempdir().unwrap();
    let (xray_cif, nmr_cif, afdb_cif) = write_rm120_modality_test_inputs(dir.path());
    let p3d_path = dir.path().join("rm120_e2e.p3d");
    let rep = ingest_3d_paths(
        &[xray_cif, nmr_cif, afdb_cif],
        &p3d_path,
        &P3dIngestOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.num_chains, 3);

    let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
    let xray = reader.resolve_and_load_chain_by_selector("1XRY_A").unwrap();
    assert_eq!(xray.mean_plddt, None);
    assert_eq!(xray.mean_b_factor, Some(23.5));
    assert_eq!(xray.per_residue_b_factor(), Some(vec![18.0, 22.0, 30.0]));
    assert_eq!(xray.ensemble.state0.chi_slab.len(), 5);
    assert!(xray.ensemble.state0.chi_slab[..4].iter().all(|q| q.0 != 0));

    let nmr = reader.resolve_and_load_chain_by_selector("2NMR_A").unwrap();
    assert_eq!(nmr.mean_plddt, None);
    assert_eq!(nmr.mean_b_factor, None);
    assert!(nmr.ensemble.state0.quality_q.is_empty());
    assert_eq!(nmr.per_residue_b_factor(), None);

    let mut afdb = reader.resolve_and_load_chain_by_selector("P12345").unwrap();
    assert_eq!(afdb.mean_plddt, Some(73));
    assert_eq!(afdb.mean_b_factor, None);
    assert_eq!(afdb.per_residue_plddt(), Some(vec![92, 90, 38]));
    assert!(afdb.slice_to_range(0..2));
    assert_eq!(afdb.mean_plddt, Some(91));
    assert_eq!(afdb.col1_worst_quality_q, 90);

    let xray_pdb = reader.export_chain_pdb("1XRY_A", 0).unwrap();
    assert!(xray_pdb.contains(" 18.00 ") && xray_pdb.contains(" 30.00 "));
    let nmr_pdb = reader.export_chain_pdb("2NMR_A", 0).unwrap();
    assert!(nmr_pdb.contains("  0.00 "));

    // Search filtering: min_plddt = Some(0) is no-op; > 0 is predicted-only; max_b_factor is experimental-only
    assert_eq!(reader.search_chains("", Some(0), 10).len(), 3);
    let pred_70 = reader.search_chains("", Some(70), 10);
    assert_eq!(pred_70.len(), 1);
    assert_eq!(pred_70[0].accession, "P12345");
    let exp_b25 = reader.search_chains_filtered("", None, Some(25.0), 10);
    assert_eq!(exp_b25.len(), 1);
    assert_eq!(exp_b25[0].accession, "1XRY_A");
    assert!(
        reader.chain_priority_key(xray.chain_id, Some(3))
            < reader.chain_priority_key(afdb.chain_id, Some(3))
    );
}

fn synthetic_backbone_cif_atoms(
    residues: &[&str],
    label_asym: &str,
    auth_asym: &str,
    entity_id: &str,
    serial_start: &mut usize,
    xform: impl Fn([f64; 3]) -> [f64; 3],
) -> String {
    use std::fmt::Write as _;
    let base: [([f64; 3], [f64; 3], [f64; 3]); 4] = [
        ([0.0, 0.0, 0.0], [1.458, 0.0, 0.0], [2.009, 1.420, 0.0]),
        (
            [3.330, 1.540, 0.0],
            [3.980, 2.840, 0.0],
            [5.490, 2.710, 0.0],
        ),
        (
            [6.120, 3.850, 0.2],
            [7.570, 3.890, 0.3],
            [8.150, 5.280, 0.5],
        ),
        (
            [9.450, 5.420, 0.7],
            [10.120, 6.700, 0.9],
            [11.610, 6.550, 1.1],
        ),
    ];
    let mut out = String::new();
    for (r_idx, &comp) in residues.iter().enumerate() {
        let (n0, ca0, c0) = base[r_idx % base.len()];
        let shift = (r_idx / base.len()) as f64 * 12.0;
        let pts = [
            ("N", "N", [n0[0] + shift, n0[1], n0[2]]),
            ("C", "CA", [ca0[0] + shift, ca0[1], ca0[2]]),
            ("C", "C", [c0[0] + shift, c0[1], c0[2]]),
        ];
        for (elem, atom, p0) in pts {
            let p = xform(p0);
            *serial_start += 1;
            let _ = writeln!(
                out,
                "ATOM {} {elem} {atom} . {comp} {label_asym} {entity_id} {} ? {:.4} {:.4} {:.4} 20.0 {auth_asym} 1",
                *serial_start,
                r_idx + 1,
                p[0],
                p[1],
                p[2]
            );
        }
    }
    out
}

const MMCIF_ATOM_SITE_HDR: &str = "loop_\n\
_atom_site.group_PDB\n\
_atom_site.id\n\
_atom_site.type_symbol\n\
_atom_site.label_atom_id\n\
_atom_site.label_alt_id\n\
_atom_site.label_comp_id\n\
_atom_site.label_asym_id\n\
_atom_site.label_entity_id\n\
_atom_site.label_seq_id\n\
_atom_site.pdbx_PDB_ins_code\n\
_atom_site.Cartn_x\n\
_atom_site.Cartn_y\n\
_atom_site.Cartn_z\n\
_atom_site.B_iso_or_equiv\n\
_atom_site.auth_asym_id\n\
_atom_site.pdbx_PDB_model_num\n";

const MMCIF_OPER_LIST_HDR: &str = "loop_\n\
_pdbx_struct_oper_list.id\n\
_pdbx_struct_oper_list.matrix[1][1]\n\
_pdbx_struct_oper_list.matrix[1][2]\n\
_pdbx_struct_oper_list.matrix[1][3]\n\
_pdbx_struct_oper_list.vector[1]\n\
_pdbx_struct_oper_list.matrix[2][1]\n\
_pdbx_struct_oper_list.matrix[2][2]\n\
_pdbx_struct_oper_list.matrix[2][3]\n\
_pdbx_struct_oper_list.vector[2]\n\
_pdbx_struct_oper_list.matrix[3][1]\n\
_pdbx_struct_oper_list.matrix[3][2]\n\
_pdbx_struct_oper_list.matrix[3][3]\n\
_pdbx_struct_oper_list.vector[3]\n";

const MMCIF_ASM_GEN_HDR: &str = "loop_\n\
_pdbx_struct_assembly_gen.assembly_id\n\
_pdbx_struct_assembly_gen.oper_expression\n\
_pdbx_struct_assembly_gen.asym_id_list\n";

fn max_ca_diff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(p, q)| {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let dz = p[2] - q[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .fold(0.0f32, f32::max)
}

fn load_ca_coords(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
) -> Vec<[f32; 3]> {
    let loaded = reader.load_chain(cid).expect("load_chain");
    loaded
        .ensemble
        .state0
        .reconstruct_full(&loaded.residues)
        .expect("reconstruct")
        .into_iter()
        .map(|bb| bb.ca)
        .collect()
}

fn resolve_cid(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    selector: &str,
) -> P3dChainId {
    reader
        .resolve_and_load_chain_by_selector(selector)
        .expect("resolve selector")
        .chain_id
}

fn write_synthetic_assembly_shards_part1(shard1_dir: &Path) {
    let seq_asu = ["ALA", "GLY", "SER", "VAL"];
    let seq_bio = ["LEU", "ILE", "PRO", "THR"];
    let seq_mon = ["ASP", "GLU", "LYS", "ARG"];
    let seq_swp = ["PHE", "TYR", "TRP", "HIS"];

    let mut s = 0usize;
    let asu_a = synthetic_backbone_cif_atoms(&seq_asu, "A", "A", "1", &mut s, |p| p);
    let asu_b = synthetic_backbone_cif_atoms(&seq_asu, "B", "B", "1", &mut s, |p| {
        [-p[0] + 20.0, -p[1], p[2]]
    });
    fs::write(
        shard1_dir.join("1asu.cif"),
        format!(
            "data_1ASU\n_entry.id 1ASU\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A,B\n{MMCIF_ATOM_SITE_HDR}{asu_a}{asu_b}"
        ),
    )
    .unwrap();

    s = 0;
    let bio_a = synthetic_backbone_cif_atoms(&seq_bio, "A", "A", "1", &mut s, |p| p);
    fs::write(
        shard1_dir.join("1bio.cif"),
        format!(
            "data_1BIO\n_entry.id 1BIO\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n2 -1 0 0 30 0 -1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 (1,2) A\n{MMCIF_ATOM_SITE_HDR}{bio_a}"
        ),
    )
    .unwrap();

    s = 0;
    let mon_a = synthetic_backbone_cif_atoms(&seq_mon, "A", "A", "1", &mut s, |p| p);
    let mon_b = synthetic_backbone_cif_atoms(&seq_mon, "B", "B", "1", &mut s, |p| {
        [p[0] + 25.0, p[1], p[2]]
    });
    fs::write(
        shard1_dir.join("1mon.cif"),
        format!(
            "data_1MON\n_entry.id 1MON\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A\n{MMCIF_ATOM_SITE_HDR}{mon_a}{mon_b}"
        ),
    )
    .unwrap();

    s = 0;
    let swp_a = synthetic_backbone_cif_atoms(&seq_swp, "A", "A", "1", &mut s, |p| p);
    let swp_b = synthetic_backbone_cif_atoms(&seq_swp, "B", "B", "1", &mut s, |p| {
        if p[0] > 7.0 {
            [p[0] + 20.0, p[1] + 15.0, p[2] - 12.0]
        } else {
            [p[0] + 20.0, p[1], p[2]]
        }
    });
    fs::write(
        shard1_dir.join("1swp.cif"),
        format!(
            "data_1SWP\n_entry.id 1SWP\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A,B\n{MMCIF_ATOM_SITE_HDR}{swp_a}{swp_b}"
        ),
    )
    .unwrap();
}

fn write_synthetic_assembly_shards_part2(shard1_dir: &Path, shard2_dir: &Path) {
    let seq_tet = ["ASN", "GLN", "CYS", "MET"];
    let seq_cmp = ["ALA", "LEU", "ASP", "PHE"];
    let seq_pf = ["GLY", "ILE", "GLU", "TYR"];
    let seq_s2 = ["SER", "PRO", "LYS", "TRP"];

    let mut s = 0usize;
    let tet_a = synthetic_backbone_cif_atoms(&seq_tet, "A", "A", "1", &mut s, |p| p);
    fs::write(
        shard1_dir.join("1tet.cif"),
        format!(
            "data_1TET\n_entry.id 1TET\n{MMCIF_OPER_LIST_HDR}\
1 1 0 0 0 0 1 0 0 0 0 1 0\n\
2 -1 0 0 0 0 -1 0 0 0 0 1 0\n\
3 1 0 0 0 0 1 0 0 0 0 1 0\n\
4 1 0 0 0 0 1 0 0 0 0 1 40\n\
{MMCIF_ASM_GEN_HDR}1 (1,2)(3,4) A\n{MMCIF_ATOM_SITE_HDR}{tet_a}"
        ),
    )
    .unwrap();

    s = 0;
    let cmp_a = synthetic_backbone_cif_atoms(&seq_cmp, "A", "A", "1", &mut s, |p| p);
    let cmp_b = synthetic_backbone_cif_atoms(&seq_cmp, "B", "B", "1", &mut s, |p| {
        [p[0] + 15.0, p[1], p[2]]
    });
    fs::write(
        shard1_dir.join("1cmp.cif"),
        format!(
            "data_1CMP\n_entry.id 1CMP\n{MMCIF_OPER_LIST_HDR}\
1 1 0 0 0 0 1 0 0 0 0 1 0\n\
2 1 0 0 0 0 1 0 25 0 0 1 0\n\
{MMCIF_ASM_GEN_HDR}1 1 A\n1 (1,2) B\n{MMCIF_ATOM_SITE_HDR}{cmp_a}{cmp_b}"
        ),
    )
    .unwrap();

    s = 0;
    let pf_a = synthetic_backbone_cif_atoms(&seq_pf, "A", "A", "1", &mut s, |p| p);
    fs::write(
        shard1_dir.join("1pfr.cif"),
        format!(
            "data_1PFR\n_entry.id 1PFR\n{MMCIF_OPER_LIST_HDR}\
P 1 0 0 500 0 1 0 0 0 0 1 0\n\
1 1 0 0 0 0 1 0 0 0 0 1 0\n\
2 -1 0 0 20 0 -1 0 0 0 0 1 0\n\
{MMCIF_ASM_GEN_HDR}1 (P)(1,2) A\n{MMCIF_ATOM_SITE_HDR}{pf_a}"
        ),
    )
    .unwrap();

    s = 0;
    let s2_a = synthetic_backbone_cif_atoms(&seq_s2, "A", "A", "1", &mut s, |p| p);
    fs::write(
        shard2_dir.join("2shd.cif"),
        format!("data_2SHD\n_entry.id 2SHD\n{MMCIF_ATOM_SITE_HDR}{s2_a}"),
    )
    .unwrap();
}

fn verify_merged_homomer_and_swapped_entries(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) {
    use pvault_core::types::{
        ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, apply_se3_transform_coords,
    };

    let cid_asu = resolve_cid(reader, "1ASU_A");
    assert!(reader.resolve_and_load_chain_by_selector("1ASU_B").is_err());
    let meta_asu = reader.chain_assembly_meta(cid_asu).unwrap();
    assert!(meta_asu.has_assembly1_meta() && meta_asu.in_assembly1());
    assert_eq!(meta_asu.assembly1_homomer_copies, 2);
    assert_eq!(meta_asu.assembly1_total_chains, 2);
    let ops_asu = reader.assembly_ops_for_chain(cid_asu);
    assert_eq!(ops_asu.len(), 2);
    assert_eq!(ops_asu[0].source_chain_id, cid_asu.get());
    assert_eq!(ops_asu[1].source_chain_id, cid_asu.get());
    assert_ne!(
        ops_asu[1].flags & (ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL),
        0
    );
    let ca_asu = load_ca_coords(reader, cid_asu);
    let mut mate_asu = Vec::new();
    apply_se3_transform_coords(&ca_asu, &ops_asu[1], &mut mate_asu);
    let expected_asu_b: Vec<[f32; 3]> =
        ca_asu.iter().map(|p| [-p[0] + 20.0, -p[1], p[2]]).collect();
    assert!(max_ca_diff(&mate_asu, &expected_asu_b) < 0.05);

    let cid_bio = resolve_cid(reader, "1BIO_A");
    let meta_bio = reader.chain_assembly_meta(cid_bio).unwrap();
    assert_eq!(meta_bio.assembly1_homomer_copies, 2);
    assert_eq!(meta_bio.assembly1_total_chains, 2);
    let ops_bio = reader.assembly_ops_for_chain(cid_bio);
    assert_eq!(ops_bio.len(), 2);
    let ca_bio = load_ca_coords(reader, cid_bio);
    let mut mate_bio = Vec::new();
    apply_se3_transform_coords(&ca_bio, &ops_bio[1], &mut mate_bio);
    let expected_bio2: Vec<[f32; 3]> = ca_bio.iter().map(|p| [-p[0] + 30.0, -p[1], p[2]]).collect();
    assert!(max_ca_diff(&mate_bio, &expected_bio2) < 0.05);

    let cid_mon = resolve_cid(reader, "1MON_A");
    let meta_mon = reader.chain_assembly_meta(cid_mon).unwrap();
    assert!(meta_mon.has_assembly1_meta() && meta_mon.in_assembly1());
    assert_eq!(meta_mon.assembly1_homomer_copies, 1);
    assert_eq!(meta_mon.assembly1_total_chains, 1);
    assert_eq!(reader.assembly_entry_id(cid_mon), None);
    assert!(reader.assembly_ops_for_chain(cid_mon).is_empty());

    let cid_swp_a = resolve_cid(reader, "1SWP_A");
    let cid_swp_b = resolve_cid(reader, "1SWP_B");
    assert_ne!(cid_swp_a, cid_swp_b);
    let eid_swp_a = reader.assembly_entry_id(cid_swp_a).expect("1SWP_A entry");
    let eid_swp_b = reader.assembly_entry_id(cid_swp_b).expect("1SWP_B entry");
    assert_eq!(
        eid_swp_a, eid_swp_b,
        "1SWP_A and 1SWP_B must share a single PV3DASM2 entry"
    );
    let ops_swp = reader.assembly_ops_for_entry(eid_swp_a);
    assert_eq!(ops_swp.len(), 2);
    assert_eq!(reader.assembly_ops_for_chain(cid_swp_a), ops_swp);
    assert_eq!(reader.assembly_ops_for_chain(cid_swp_b), ops_swp);
    let src_ids: Vec<u32> = ops_swp.iter().map(|o| o.source_chain_id).collect();
    assert!(src_ids.contains(&cid_swp_a.get()));
    assert!(src_ids.contains(&cid_swp_b.get()));
}

fn verify_merged_tetramer_and_world_frame_entries(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) {
    use pvault_core::types::apply_se3_transform_coords;

    let cid_tet = resolve_cid(reader, "1TET_A");
    let meta_tet = reader.chain_assembly_meta(cid_tet).unwrap();
    assert_eq!(meta_tet.assembly1_homomer_copies, 4);
    assert_eq!(meta_tet.assembly1_total_chains, 4);
    let ops_tet = reader.assembly_ops_for_chain(cid_tet);
    assert_eq!(ops_tet.len(), 4);
    let ca_tet = load_ca_coords(reader, cid_tet);
    let mut mate_tet = Vec::new();
    let expected_2x4: Vec<[f32; 3]> = ca_tet.iter().map(|p| [-p[0], -p[1], p[2] + 40.0]).collect();
    assert!(
        ops_tet.iter().any(|op| {
            apply_se3_transform_coords(&ca_tet, op, &mut mate_tet);
            max_ca_diff(&mate_tet, &expected_2x4) < 0.05
        }),
        "Expected composed T_2 ∘ T_4 mate in 1TET"
    );

    let cid_cmp = resolve_cid(reader, "1CMP_A");
    let meta_cmp = reader.chain_assembly_meta(cid_cmp).unwrap();
    assert_eq!(meta_cmp.assembly1_homomer_copies, 3);
    assert_eq!(meta_cmp.assembly1_total_chains, 3);
    let ops_cmp = reader.assembly_ops_for_chain(cid_cmp);
    assert_eq!(ops_cmp.len(), 3);
    let ca_cmp = load_ca_coords(reader, cid_cmp);
    let mut mate_cmp = Vec::new();
    let expected_b2: Vec<[f32; 3]> = ca_cmp
        .iter()
        .map(|p| [p[0] + 15.0, p[1] + 25.0, p[2]])
        .collect();
    assert!(
        ops_cmp.iter().any(|op| {
            apply_se3_transform_coords(&ca_cmp, op, &mut mate_cmp);
            max_ca_diff(&mate_cmp, &expected_b2) < 0.05
        }),
        "Expected composed T_bio ∘ T_kabsch mate on 1CMP_A"
    );

    // All-non-identity BIOMT entry (P = +500 A on X): both instances stored in canonical Assembly 1
    // world frame with inst_0 (P ∘ 1) anchored at index 0 (`d_lb = 0, centroid_dist = 0`).
    let cid_pfr = resolve_cid(reader, "1PFR_A");
    let ops_pfr = reader.assembly_ops_for_chain(cid_pfr);
    assert_eq!(ops_pfr.len(), 2);
    let ca_pfr = load_ca_coords(reader, cid_pfr);
    let mut world_pfr0 = Vec::new();
    let mut world_pfr1 = Vec::new();
    apply_se3_transform_coords(&ca_pfr, &ops_pfr[0], &mut world_pfr0);
    apply_se3_transform_coords(&ca_pfr, &ops_pfr[1], &mut world_pfr1);
    let expected_pfr0: Vec<[f32; 3]> = ca_pfr.iter().map(|p| [p[0] + 500.0, p[1], p[2]]).collect();
    let expected_pfr1: Vec<[f32; 3]> = ca_pfr
        .iter()
        .map(|p| [-p[0] + 520.0, -p[1], p[2]])
        .collect();
    assert!(
        max_ca_diff(&world_pfr0, &expected_pfr0) < 0.05,
        "All-non-identity BIOMT anchor inst_0 must sort at index 0 in world space"
    );
    assert!(max_ca_diff(&world_pfr1, &expected_pfr1) < 0.05);
}

#[test]
fn test_p3d_v4_e2e_assemblies_and_merge3d_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let shard1_dir = dir.path().join("shard1");
    let shard2_dir = dir.path().join("shard2");
    fs::create_dir_all(&shard1_dir).unwrap();
    fs::create_dir_all(&shard2_dir).unwrap();
    write_synthetic_assembly_shards_part1(&shard1_dir);
    write_synthetic_assembly_shards_part2(&shard1_dir, &shard2_dir);

    let shard1_p3d = dir.path().join("shard1.p3d");
    let shard2_p3d = dir.path().join("shard2.p3d");
    let merged_p3d = dir.path().join("merged.p3d");
    ingest_3d_path(&shard1_dir, &shard1_p3d, &P3dIngestOptions::default()).unwrap();
    ingest_3d_path(&shard2_dir, &shard2_p3d, &P3dIngestOptions::default()).unwrap();
    merge_p3d_vaults(
        &[shard1_p3d, shard2_p3d],
        &merged_p3d,
        &P3dIngestOptions::default(),
    )
    .unwrap();

    let reader = StructureVaultReader::open_path(&merged_p3d).unwrap();
    assert!(reader.index_view().soa_3d().has_assembly_sub_arena());
    // Exactly 6 multimeric entries (1ASU, 1BIO, 1SWP shared across A+B, 1TET, 1CMP, 1PFR);
    // 1MON (monomer) and 2SHD (unannotated monomer) emit 0 entries (`INV-ASM-ENTRY-5`).
    assert_eq!(reader.assembly_entry_count(), 6);
    verify_merged_homomer_and_swapped_entries(&reader);
    verify_merged_tetramer_and_world_frame_entries(&reader);
}

#[test]
fn test_p3d_v4_shift_invariance_and_chain_filter_stoichiometry() {
    let seq = ["ALA", "GLY", "SER", "VAL"];
    let mut s = 0usize;
    let a0 = synthetic_backbone_cif_atoms(&seq, "A", "A", "1", &mut s, |p| p);
    let b0 =
        synthetic_backbone_cif_atoms(&seq, "B", "B", "1", &mut s, |p| [p[0] + 18.0, p[1], p[2]]);
    let cif_origin = format!(
        "data_1ORI\n_entry.id 1ORI\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A,B\n{MMCIF_ATOM_SITE_HDR}{a0}{b0}"
    );
    s = 0;
    let a1 = synthetic_backbone_cif_atoms(&seq, "A", "A", "1", &mut s, |p| {
        [p[0] + 1000.0, p[1] + 1000.0, p[2] + 1000.0]
    });
    let b1 = synthetic_backbone_cif_atoms(&seq, "B", "B", "1", &mut s, |p| {
        [p[0] + 1018.0, p[1] + 1000.0, p[2] + 1000.0]
    });
    let cif_shifted = format!(
        "data_1SHF\n_entry.id 1SHF\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A,B\n{MMCIF_ATOM_SITE_HDR}{a1}{b1}"
    );
    let dec_ori = decode_structure_entry(
        &RawArchiveEntry {
            name: "1ori.cif".to_owned(),
            payload: cif_origin.as_bytes().to_vec(),
        },
        false,
        None,
        None,
        None,
    )
    .unwrap();
    let dec_shf = decode_structure_entry(
        &RawArchiveEntry {
            name: "1shf.cif".to_owned(),
            payload: cif_shifted.as_bytes().to_vec(),
        },
        false,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(dec_ori.entry_assemblies.len(), 1);
    assert_eq!(dec_ori.entry_assemblies[0].len(), 2);
    assert_eq!(dec_shf.entry_assemblies.len(), 1);
    assert_eq!(dec_shf.entry_assemblies[0].len(), 2);
    assert!(
        (dec_shf.entry_assemblies[0][1].trans[0] - 18.0).abs() < 0.05,
        "Shifted +1000 A homodimer must recover exact 18 A translation alongside anchor identity"
    );

    let dec_filt = decode_structure_entry(
        &RawArchiveEntry {
            name: "1ori.cif".to_owned(),
            payload: cif_origin.as_bytes().to_vec(),
        },
        false,
        None,
        None,
        Some('A'),
    )
    .unwrap();
    assert_eq!(dec_filt.chains.len(), 1);
    assert_eq!(
        dec_filt.chains[0]
            .0
            .common
            .assembly_meta
            .assembly1_homomer_copies,
        2
    );
    assert_eq!(
        dec_filt.chains[0]
            .0
            .common
            .assembly_meta
            .assembly1_total_chains,
        2
    );
}

#[test]
fn test_p3d_v4_proximity_truncation_and_unannotated_cap() {
    use pvault_core::types::MAX_ASSEMBLY1_OPS_PER_ENTRY;
    use std::fmt::Write as _;

    let seq = ["ALA", "GLY", "SER", "VAL"];
    let mut s = 0usize;
    let a0 = synthetic_backbone_cif_atoms(&seq, "A", "A", "1", &mut s, |p| p);

    // 80-chain complex fits untruncated under MAX_ASSEMBLY1_OPS_PER_ENTRY = 128
    let mut opers_80 = String::from(MMCIF_OPER_LIST_HDR);
    let _ = writeln!(opers_80, "1 1 0 0 0 0 1 0 0 0 0 1 0");
    for k in 2..=79u32 {
        let _ = writeln!(opers_80, "{k} 1 0 0 {} 0 1 0 0 0 0 1 0", k * 20);
    }
    let _ = writeln!(opers_80, "80 1 0 0 5 0 1 0 0 0 0 1 0");
    let cif_80 = format!(
        "data_1BIG\n_entry.id 1BIG\n{opers_80}{MMCIF_ASM_GEN_HDR}1 (1-80) A\n{MMCIF_ATOM_SITE_HDR}{a0}"
    );
    let dec_80 = decode_structure_entry(
        &RawArchiveEntry {
            name: "1big.cif".to_owned(),
            payload: cif_80.as_bytes().to_vec(),
        },
        false,
        None,
        None,
        None,
    )
    .unwrap();
    let c80 = &dec_80.chains[0].0.common;
    assert_eq!(c80.assembly_meta.assembly1_homomer_copies, 80);
    assert_eq!(c80.assembly_meta.assembly1_total_chains, 80);
    assert!(!c80.assembly_meta.ops_truncated());
    assert_eq!(dec_80.entry_assemblies.len(), 1);
    assert_eq!(dec_80.entry_assemblies[0].len(), 80);
    assert!(dec_80.entry_assemblies[0][0].trans[0].abs() < 1e-3);
    assert!((dec_80.entry_assemblies[0][1].trans[0] - 5.0).abs() < 1e-3);

    // 140-chain capsid exceeds 128 -> truncates proximity-first with op 140 (+5 A) at index 1
    let mut opers_140 = String::from(MMCIF_OPER_LIST_HDR);
    let _ = writeln!(opers_140, "1 1 0 0 0 0 1 0 0 0 0 1 0");
    for k in 2..=139u32 {
        let _ = writeln!(opers_140, "{k} 1 0 0 {} 0 1 0 0 0 0 1 0", k * 20);
    }
    let _ = writeln!(opers_140, "140 1 0 0 5 0 1 0 0 0 0 1 0");
    let cif_140 = format!(
        "data_1CAP\n_entry.id 1CAP\n{opers_140}{MMCIF_ASM_GEN_HDR}1 (1-140) A\n{MMCIF_ATOM_SITE_HDR}{a0}"
    );
    let dec_140 = decode_structure_entry(
        &RawArchiveEntry {
            name: "1cap.cif".to_owned(),
            payload: cif_140.as_bytes().to_vec(),
        },
        false,
        None,
        None,
        None,
    )
    .unwrap();
    let c140 = &dec_140.chains[0].0.common;
    assert_eq!(c140.assembly_meta.assembly1_homomer_copies, 140);
    assert_eq!(c140.assembly_meta.assembly1_total_chains, 140);
    assert!(c140.assembly_meta.ops_truncated());
    assert_eq!(dec_140.entry_assemblies.len(), 1);
    assert_eq!(
        dec_140.entry_assemblies[0].len(),
        MAX_ASSEMBLY1_OPS_PER_ENTRY
    );
    assert!(dec_140.entry_assemblies[0][0].trans[0].abs() < 1e-3);
    assert!((dec_140.entry_assemblies[0][1].trans[0] - 5.0).abs() < 1e-3);
}

#[test]
fn test_p3d_v4_unannotated_asu_proximity_cap() {
    use pvault_core::types::MAX_ASSEMBLY1_OPS_PER_ENTRY;

    let dir = tempfile::tempdir().unwrap();
    let seq = ["ALA", "GLY", "SER", "VAL"];
    let mut s = 0usize;
    // Unannotated entry with 135 identical ASU chains (last chain closest at +6 A) -> capped at 128
    let mut unann_atoms = String::new();
    unann_atoms.push_str(&synthetic_backbone_cif_atoms(
        &seq,
        "C0",
        "C0",
        "1",
        &mut s,
        |p| p,
    ));
    for k in 1..134usize {
        let lbl = format!("C{k}");
        let shift = (k as f64) * 30.0 + 100.0;
        unann_atoms.push_str(&synthetic_backbone_cif_atoms(
            &seq,
            &lbl,
            &lbl,
            "1",
            &mut s,
            |p| [p[0] + shift, p[1], p[2]],
        ));
    }
    unann_atoms.push_str(&synthetic_backbone_cif_atoms(
        &seq,
        "C134",
        "C134",
        "1",
        &mut s,
        |p| [p[0] + 6.0, p[1], p[2]],
    ));
    let unann_path = dir.path().join("1una.cif");
    fs::write(
        &unann_path,
        format!("data_1UNA\n_entry.id 1UNA\n{MMCIF_ATOM_SITE_HDR}{unann_atoms}"),
    )
    .unwrap();
    let unann_p3d = dir.path().join("unann.p3d");
    ingest_3d_path(&unann_path, &unann_p3d, &P3dIngestOptions::default()).unwrap();
    let unann_reader = StructureVaultReader::open_path(&unann_p3d).unwrap();
    let cid_una = P3dChainId::new(0).unwrap();
    assert!(
        unann_reader
            .chain_assembly_meta(cid_una)
            .unwrap()
            .ops_truncated()
    );
    let una_ops = unann_reader.assembly_ops_for_chain(cid_una);
    assert_eq!(una_ops.len(), MAX_ASSEMBLY1_OPS_PER_ENTRY);
    assert!((una_ops[0].trans[0] - 6.0).abs() < 0.05);
}

#[test]
fn test_p3d_v4_zero_pack_and_p1d_growth_for_dedup_homodimer() {
    let dir = tempfile::tempdir().unwrap();
    let seq = ["ALA", "GLY", "SER", "VAL"];
    let mut s = 0usize;
    let a0 = synthetic_backbone_cif_atoms(&seq, "A", "A", "1", &mut s, |p| p);
    let b0 =
        synthetic_backbone_cif_atoms(&seq, "B", "B", "1", &mut s, |p| [p[0] + 18.0, p[1], p[2]]);

    // Zero byte growth in .p3d.pack and .p3d.p1d for identical-ASU homodimer vs monomer
    let mono_cif = dir.path().join("mono_only.cif");
    let dimer_cif = dir.path().join("dimer_dedup.cif");
    fs::write(
        &mono_cif,
        format!("data_1TST\n_entry.id 1TST\n{MMCIF_ATOM_SITE_HDR}{a0}"),
    )
    .unwrap();
    fs::write(
        &dimer_cif,
        format!(
            "data_1TST\n_entry.id 1TST\n{MMCIF_OPER_LIST_HDR}1 1 0 0 0 0 1 0 0 0 0 1 0\n{MMCIF_ASM_GEN_HDR}1 1 A,B\n{MMCIF_ATOM_SITE_HDR}{a0}{b0}"
        ),
    )
    .unwrap();
    let mono_p3d = dir.path().join("mono.p3d");
    let dimer_p3d = dir.path().join("dimer.p3d");
    ingest_3d_path(&mono_cif, &mono_p3d, &P3dIngestOptions::default()).unwrap();
    ingest_3d_path(&dimer_cif, &dimer_p3d, &P3dIngestOptions::default()).unwrap();
    let mono_q = p3d_companion_quartet_paths(&mono_p3d);
    let dimer_q = p3d_companion_quartet_paths(&dimer_p3d);
    assert_eq!(
        fs::metadata(&mono_q[1]).unwrap().len(),
        fs::metadata(&dimer_q[1]).unwrap().len(),
        "PV3DASM2 must add 0 B to .p3d.pack"
    );
    assert_eq!(
        fs::metadata(&mono_q[2]).unwrap().len(),
        fs::metadata(&dimer_q[2]).unwrap().len(),
        "PV3DASM2 must add 0 B to .p3d.p1d"
    );
}

#[test]
fn test_merge_3d_preserves_seqres_metrics_across_sifts_rebased_span() {
    use core::fmt::Write as _;

    let dir = tempfile::tempdir().unwrap();
    // 25-aa modeled helix inside a 70-aa crystallized construct (20 N-lead + 25 modeled + 25 C-tail)
    let seqres_70 = "A".repeat(70);
    let seq25 = ["ALA"; 25];
    let mut s = 0usize;
    let mut atoms = String::new();
    for (idx, res) in seq25.iter().enumerate() {
        // Model residues 21..=45 in label_seq_id (20 N-lead, 25 C-tail)
        let label_seq = idx + 21;
        let x = (idx as f32) * 3.8;
        s += 1;
        let _ = writeln!(
            atoms,
            "ATOM {s} N N . {res} A 1 {label_seq} ? {:.3} 0.000 0.000 20.00 A 1",
            x - 1.2
        );
        s += 1;
        let _ = writeln!(
            atoms,
            "ATOM {s} C CA . {res} A 1 {label_seq} ? {x:.3} 0.500 0.000 20.00 A 1"
        );
        s += 1;
        let _ = writeln!(
            atoms,
            "ATOM {s} C C . {res} A 1 {label_seq} ? {:.3} 0.000 0.000 20.00 A 1",
            x + 1.2
        );
    }
    let cif = format!(
        "data_1SQR\n_entry.id 1SQR\n_refine.ls_d_res_high 1.9\n\
         _entity_poly.entity_id 1\n_entity_poly.pdbx_strand_id A\n\
         _entity_poly.pdbx_seq_one_letter_code_can {seqres_70}\n\
         {MMCIF_ATOM_SITE_HDR}{atoms}"
    );
    let cif_path = dir.path().join("1sqr.cif");
    fs::write(&cif_path, cif).unwrap();

    // SIFTS maps PDB chain A (1..70) to UniProt P55555 residues 101..170 (span.start rebased!)
    let sifts_path = dir.path().join("sifts.tsv");
    fs::write(
        &sifts_path,
        "# header\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n1sqr\tA\tP55555\t1\t70\t1\t70\t101\t170\n",
    )
    .unwrap();

    let shard_p3d = dir.path().join("shard.p3d");
    ingest_3d_path(
        &cif_path,
        &shard_p3d,
        &P3dIngestOptions {
            sifts_uniprot_tsv: Some(sifts_path),
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();

    let reader1 = StructureVaultReader::open_path(&shard_p3d).unwrap();
    let c1 = reader1
        .resolve_and_load_chain_by_selector("1SQR_A")
        .unwrap();
    assert_eq!(c1.seqres_full_len, 70);
    assert_eq!(c1.seqres_n_lead, 20);
    assert_eq!(c1.seqres_c_tail, 25);
    assert!(c1.span.start().get() >= 100);

    // Zero-redecode merge-3d must preserve SEQRES metrics verbatim despite SIFTS-rebased span!
    let merged_p3d = dir.path().join("merged.p3d");
    merge_p3d_vaults(&[shard_p3d], &merged_p3d, &P3dIngestOptions::default()).unwrap();
    let reader2 = StructureVaultReader::open_path(&merged_p3d).unwrap();
    let c2 = reader2
        .resolve_and_load_chain_by_selector("1SQR_A")
        .unwrap();
    assert_eq!(c2.seqres_full_len, 70);
    assert_eq!(c2.seqres_n_lead, 20);
    assert_eq!(c2.seqres_c_tail, 25);
}

#[test]
fn test_p3d_p1d_emits_pvovf1_for_saturated_chain() {
    use std::fmt::Write as _;

    let dir = tempfile::tempdir().unwrap();
    let mut atoms = String::new();
    let mut atom_id = 1usize;
    for res_seq in 1..=270u16 {
        let x = f32::from(res_seq) * 3.8;
        let _ = writeln!(
            atoms,
            "ATOM {atom_id} N  N . CYS A 1 {res_seq} ? {x:.3} 0.000 0.000 1.00 90.00 1"
        );
        atom_id += 1;
        let _ = writeln!(
            atoms,
            "ATOM {atom_id} C CA . CYS A 1 {res_seq} ? {:.3} 1.000 0.000 1.00 90.00 1",
            x + 0.5
        );
        atom_id += 1;
        let _ = writeln!(
            atoms,
            "ATOM {atom_id} C  C . CYS A 1 {res_seq} ? {:.3} 0.000 1.000 1.00 90.00 1",
            x + 1.2
        );
        atom_id += 1;
    }
    let cif = format!("data_1OVF\n_entry.id 1OVF\n{MMCIF_ATOM_SITE_HDR}{atoms}");
    let cif_path = dir.path().join("1ovf.cif");
    fs::write(&cif_path, cif).unwrap();

    let p3d_path = dir.path().join("ovf.p3d");
    ingest_3d_path(&cif_path, &p3d_path, &P3dIngestOptions::default()).unwrap();
    let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
    let ovf = reader
        .companion_p1d()
        .index_view()
        .soa_biophys()
        .expect("p1d soa")
        .overflow()
        .expect("p1d PVOVF1");
    assert_eq!(ovf.lookup_cys(0), Some(270));
}

fn synthesize_backbone_from_angles(
    seq: &[pvault_core::types::Residue],
    angles: &[(f32, f32, f32)],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    use core::f32::consts::PI;
    use pvault_3d::nerf::BackboneResidueAtoms;

    let deg = PI / 180.0;
    let mut atoms: Vec<BackboneResidueAtoms> = Vec::with_capacity(seq.len());
    let mut n = [0.0f32, 0.0, 0.0];
    let mut ca = [1.458f32, 0.0, 0.0];
    let theta_c = 111.2 * deg;
    let mut c = [ca[0] - 1.525 * theta_c.cos(), 1.525 * theta_c.sin(), 0.0];
    let place = |a: [f32; 3], b: [f32; 3], d: [f32; 3], len: f32, ang: f32, dih: f32| {
        let bc = [d[0] - b[0], d[1] - b[1], d[2] - b[2]];
        let bc_l = (bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]).sqrt();
        let bc_u = [bc[0] / bc_l, bc[1] / bc_l, bc[2] / bc_l];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let nv = [
            ab[1] * bc_u[2] - ab[2] * bc_u[1],
            ab[2] * bc_u[0] - ab[0] * bc_u[2],
            ab[0] * bc_u[1] - ab[1] * bc_u[0],
        ];
        let n_l = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2])
            .sqrt()
            .max(1e-6);
        let n_u = [nv[0] / n_l, nv[1] / n_l, nv[2] / n_l];
        let m_u = [
            n_u[1] * bc_u[2] - n_u[2] * bc_u[1],
            n_u[2] * bc_u[0] - n_u[0] * bc_u[2],
            n_u[0] * bc_u[1] - n_u[1] * bc_u[0],
        ];
        let d2 = [
            -len * ang.cos(),
            len * ang.sin() * dih.cos(),
            len * ang.sin() * dih.sin(),
        ];
        [
            d[0] + bc_u[0] * d2[0] + m_u[0] * d2[1] + n_u[0] * d2[2],
            d[1] + bc_u[1] * d2[0] + m_u[1] * d2[1] + n_u[1] * d2[2],
            d[2] + bc_u[2] * d2[0] + m_u[2] * d2[1] + n_u[2] * d2[2],
        ]
    };
    for (i, &(phi, psi, omega)) in angles.iter().enumerate() {
        if i > 0 {
            let prev_psi = angles[i - 1].1;
            n = place(
                atoms[i - 1].n,
                atoms[i - 1].ca,
                atoms[i - 1].c,
                1.329,
                116.2 * deg,
                prev_psi,
            );
            ca = place(
                atoms[i - 1].ca,
                atoms[i - 1].c,
                n,
                1.458,
                121.7 * deg,
                omega,
            );
            c = place(atoms[i - 1].c, n, ca, 1.525, 111.2 * deg, phi);
        }
        let o = place(n, ca, c, 1.231, 120.8 * deg, psi + PI);
        let cb = place(n, c, ca, 1.53, 110.5 * deg, 122.5 * deg);
        atoms.push(BackboneResidueAtoms { n, ca, c, o, cb });
    }
    atoms
}

#[test]
fn test_merge_3d_upgrades_dihedral_ss_to_kabsch_sander_dssp_and_refreshes_stats() {
    use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, Residue, SecondaryStructure, Structure3dColumnId, StructureSource,
    };
    use pvault_storage::p3d::{
        P3dChainInput, StructureVaultWriter, quantize_secondary_structure_pcts,
    };

    let dir = tempfile::tempdir().unwrap();
    let deg = core::f32::consts::PI / 180.0;
    let seq = vec![Residue::A; 20];

    // Chain 0: ideal alpha-helix whose stored dihedral tags are deliberately poisoned to 100% Loop.
    let helix_atoms = synthesize_backbone_from_angles(
        &seq,
        &vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); 20],
    );
    let mut helix_frame = AnchoredTorsionFrame::from_cartesian(&seq, &helix_atoms, None).unwrap();
    for t in &mut helix_frame.torsions {
        t.packed_meta = t
            .packed_meta
            .with_secondary_structure(SecondaryStructure::Loop);
    }
    let exp_helix_dssp = compute_dssp_secondary_structure_with_gaps(
        &helix_frame.reconstruct_full(&seq).unwrap(),
        Some(&seq),
        &helix_frame.gap_runs,
    );
    let (exp_h_q, _, _) =
        quantize_secondary_structure_pcts(exp_helix_dssp.secondary_structure_pcts());
    assert!(
        exp_h_q >= 150,
        "ideal alpha-helix must have >=75% DSSP helix, got {exp_h_q}"
    );

    // Chain 1: isolated extended strand with NO H-bond partner (dihedral=100% Sheet, DSSP=0% Sheet).
    let strand_atoms = synthesize_backbone_from_angles(
        &seq,
        &vec![(-135.0 * deg, 135.0 * deg, core::f32::consts::PI); 20],
    );
    let mut strand_frame = AnchoredTorsionFrame::from_cartesian(&seq, &strand_atoms, None).unwrap();
    for t in &mut strand_frame.torsions {
        t.packed_meta = t
            .packed_meta
            .with_secondary_structure(SecondaryStructure::Sheet);
    }

    let legacy_p3d = dir.path().join("legacy_dihedral.p3d");
    let mut w = StructureVaultWriter::new();
    for (acc, desc, atoms, frame) in [
        ("1HLX_A", "Helix", &helix_atoms, helix_frame),
        ("1STR_A", "Isolated Strand", &strand_atoms, strand_frame),
    ] {
        w.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: desc.to_owned(),
            tax_id: None,
            residues: seq.clone(),
            span: CanonicalSpan0::from_raw(0, 20).unwrap(),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 0,
            col1_worst_quality_q: 0,
            states_3di: extract_3di_sequence(atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .unwrap();
    }
    w.finish(&legacy_p3d).unwrap();

    // Confirm legacy fixture starts with poisoned dihedral values (helix=0, strand sheet=200).
    let before = StructureVaultReader::open_path(&legacy_p3d).unwrap();
    let b_view = before.index_view();
    let b_soa = b_view.soa_3d();
    assert_eq!(b_soa.helix_pct_q(0), 0);
    assert_eq!(b_soa.sheet_pct_q(1), 200);

    // Zero-redecode merge-3d upgrades persisted Section 4 helix_pct_q/sheet_pct_q & CDF stats!
    let upgraded_p3d = dir.path().join("upgraded_dssp.p3d");
    merge_p3d_vaults(&[legacy_p3d], &upgraded_p3d, &P3dIngestOptions::default()).unwrap();
    let after = StructureVaultReader::open_path(&upgraded_p3d).unwrap();
    let a_view = after.index_view();
    let a_soa = a_view.soa_3d();
    assert_eq!(a_soa.helix_pct_q(0), exp_h_q);
    assert_eq!(a_soa.sheet_pct_q(1), 0);
    let stats = a_soa.column_stats().expect("refreshed RawP3dColumnStats");
    assert_eq!(
        stats.u8_col_cdf[Structure3dColumnId::HelixPct as usize].range_count(exp_h_q, exp_h_q),
        1
    );
    assert_eq!(
        stats.u8_col_cdf[Structure3dColumnId::SheetPct as usize].range_count(0, 0),
        2
    );
}

struct Stale3DiFixture {
    p3d_path: std::path::PathBuf,
    poisoned_3di: Vec<pvault_core::types::State3Di>,
    expected_3di: Vec<pvault_core::types::State3Di>,
    expected_dssp: (u8, u8, u8),
    gaps: Vec<pvault_core::types::PolymerGapRun>,
    zn: pvault_core::types::CofactorCode,
}

fn build_stale_3di_multi_conf_fixture(dir: &std::path::Path) -> Stale3DiFixture {
    use pvault_3d::conf_delta::ConformationDelta;
    use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, PolymerGapRun, Residue, State3Di, StructureSource,
    };
    use pvault_storage::p3d::format::{P3dChainInput, P3dVariantInput};
    use pvault_storage::p3d::writer::{StructureVaultWriter, quantize_secondary_structure_pcts};

    let seq: Vec<Residue> = (0..36usize)
        .map(|i| Residue::ALL[(i * 5 + 1) % 20])
        .collect();
    let angles_0: Vec<(f32, f32, f32)> = (0..36)
        .map(|i| {
            if i < 18 {
                (-1.05, -0.78, core::f32::consts::PI)
            } else {
                (-2.15, 2.25, core::f32::consts::PI)
            }
        })
        .collect();
    let mut angles_1 = angles_0.clone();
    angles_1[10] = (-1.15, -0.65, core::f32::consts::PI);

    let atoms_0 = synthesize_ideal_backbone(&seq, &angles_0);
    let atoms_1 = synthesize_ideal_backbone(&seq, &angles_1);
    let gaps = vec![PolymerGapRun {
        atom_idx: 18,
        missing_residues: 5,
    }];
    let frame_0 = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms_0, None, &gaps)
        .expect("frame_0");
    let frame_1 = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms_1, None, &gaps)
        .expect("frame_1");
    let delta = ConformationDelta::extract(&frame_0, &frame_1, 0).expect("delta");
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");

    let reconstructed = frame_0.reconstruct_full(&seq).expect("reconstruct");
    let expected_3di = extract_3di_sequence_with_gaps(&reconstructed, &frame_0.gap_runs);
    let expected_dssp = quantize_secondary_structure_pcts(
        compute_dssp_secondary_structure_with_gaps(&reconstructed, Some(&seq), &frame_0.gap_runs)
            .secondary_structure_pcts(),
    );
    let poisoned_3di = vec![State3Di::S19; seq.len()];
    assert_ne!(poisoned_3di, expected_3di);

    let p3d_path = dir.join("stale_3di.p3d");
    let mut w = StructureVaultWriter::new().with_spool_dir(dir);
    w.add_chain(P3dChainInput {
        accession: "1REC_A".to_owned(),
        secondary_accession: Some("P12345".to_owned()),
        description: "Multi-conf gapped cofactor chain".to_owned(),
        tax_id: None,
        residues: seq,
        span: CanonicalSpan0::from_raw(0, 36).unwrap(),
        resolution: None,
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 30,
        states_3di: poisoned_3di.clone(),
        state0_frame: frame_0,
        variants: vec![P3dVariantInput {
            delta,
            condition_dict_id: 1,
            source: StructureSource::WwPdb,
            mean_quality_q: 22,
        }],
        bound_cofactors: vec![zn],
        cofactor_contact_positions: vec![4, 12],
    })
    .unwrap();
    w.finish(&p3d_path).unwrap();

    Stale3DiFixture {
        p3d_path,
        poisoned_3di,
        expected_3di,
        expected_dssp,
        gaps,
        zn,
    }
}

#[test]
fn test_merge_p3d_vaults_recompute_3di_refreshes_arena_and_syncmer_index_preserving_ensemble() {
    use pvault_core::search::extract_open_syncmers_3di;
    use pvault_core::types::P3dChainId;

    let dir = tempfile::tempdir().unwrap();
    let fx = build_stale_3di_multi_conf_fixture(dir.path());

    // 1. Default merge (recompute_3di: false) preserves stored poisoned 3Di tokens verbatim
    let preserved_p3d = dir.path().join("preserved_3di.p3d");
    merge_p3d_vaults(
        std::slice::from_ref(&fx.p3d_path),
        &preserved_p3d,
        &P3dIngestOptions::default(),
    )
    .unwrap();
    let pres_reader = StructureVaultReader::open_path(&preserved_p3d).unwrap();
    let cid0 = P3dChainId::new(0).unwrap();
    assert_eq!(pres_reader.unpack_chain_3di(cid0).unwrap(), fx.poisoned_3di);

    // 2. merge-3d --recompute-3di refreshes Section 3 State3DiArena & Section 6 Syncmer3DiIndex
    //    while preserving multi-conformation variants, gap_runs, cofactors, and DSSP pcts
    let refreshed_p3d = dir.path().join("refreshed_3di.p3d");
    merge_p3d_vaults(
        &[fx.p3d_path],
        &refreshed_p3d,
        &P3dIngestOptions {
            recompute_3di: true,
            ..P3dIngestOptions::default()
        },
    )
    .unwrap();
    let ref_reader = StructureVaultReader::open_path(&refreshed_p3d).unwrap();
    assert_eq!(ref_reader.unpack_chain_3di(cid0).unwrap(), fx.expected_3di);

    let syncmer_view = ref_reader
        .syncmer_3di_index()
        .expect("rebuilt Section 6 Syncmer3DiIndex");
    let mut expected_buckets = Vec::new();
    extract_open_syncmers_3di(&fx.expected_3di, &mut expected_buckets);
    assert!(!expected_buckets.is_empty());
    for bucket in expected_buckets {
        assert!(
            !syncmer_view.bucket_words(bucket).is_empty(),
            "rebuilt Syncmer3DiIndex missing refreshed bucket {bucket:?}"
        );
    }

    let resolved = ref_reader.load_chain(cid0).unwrap();
    assert_eq!(resolved.ensemble.variant_deltas.len(), 1);
    assert_eq!(resolved.ensemble.state0.gap_runs, fx.gaps);
    assert_eq!(resolved.bound_cofactors, vec![fx.zn]);
    assert_eq!(resolved.cofactor_contact_positions, vec![4, 12]);
    let soa = ref_reader.index_view().soa_3d();
    assert_eq!(
        (soa.helix_pct_q(0), soa.sheet_pct_q(0), soa.coil_pct_q(0)),
        fx.expected_dssp
    );
}

#[test]
fn test_merge_p3d_vaults_recompute_3di_fails_loudly_on_corrupt_state0() {
    let dir = tempfile::tempdir().unwrap();
    let fx = build_stale_3di_multi_conf_fixture(dir.path());

    // Corrupt bytes inside the encoded State 0 NeRF frame payload in .p3d.pack
    let pack_path = dir.path().join("stale_3di.p3d.pack");
    let mut pack_bytes = fs::read(&pack_path).unwrap();
    let len = pack_bytes.len();
    for b in &mut pack_bytes[len.saturating_sub(32)..] {
        *b ^= 0xFF;
    }
    fs::write(&pack_path, pack_bytes).unwrap();

    let failed_out = dir.path().join("should_fail.p3d");
    let err = merge_p3d_vaults(
        &[fx.p3d_path],
        &failed_out,
        &P3dIngestOptions {
            recompute_3di: true,
            ..P3dIngestOptions::default()
        },
    )
    .expect_err("corrupt State 0 frame must fail loudly under --recompute-3di");
    assert!(
        err.to_string().contains("recompute-3di")
            || err.to_string().contains("State 0")
            || err.to_string().contains("frame")
            || err.to_string().contains("CRC")
            || err.to_string().contains("corrupt"),
        "unexpected error context: {err}"
    );
}

const PV3DCOF2_MERGE_CAH2_CIF: &str = "\
data_1CAH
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
ATOM 4 N NE2 . HIS A 1 ? 2.05 0.0 0.0 15.0 A 1
ATOM 5 N N . HIS A 2 ? 0.0 5.0 0.0 15.0 A 1
ATOM 6 C CA . HIS A 2 ? 0.0 6.0 0.0 15.0 A 1
ATOM 7 C C . HIS A 2 ? 1.4 6.5 0.0 15.0 A 1
ATOM 8 N NE2 . HIS A 2 ? 0.0 2.10 0.0 15.0 A 1
ATOM 9 N N . HIS A 3 ? 0.0 0.0 5.0 15.0 A 1
ATOM 10 C CA . HIS A 3 ? 0.0 0.0 6.0 15.0 A 1
ATOM 11 C C . HIS A 3 ? 1.4 0.0 6.5 15.0 A 1
ATOM 12 N NE2 . HIS A 3 ? 0.0 0.0 2.15 15.0 A 1
ATOM 13 N N . ASP A 4 ? 35.0 0.0 0.0 15.0 A 1
ATOM 14 C CA . ASP A 4 ? 36.0 0.0 0.0 15.0 A 1
ATOM 15 C C . ASP A 4 ? 36.5 1.4 0.0 15.0 A 1
ATOM 16 O OD1 . ASP A 4 ? 33.1 0.0 0.0 15.0 A 1
ATOM 17 N N . GLU A 5 ? 30.0 5.0 0.0 15.0 A 1
ATOM 18 C CA . GLU A 5 ? 30.0 6.0 0.0 15.0 A 1
ATOM 19 C C . GLU A 5 ? 31.4 6.5 0.0 15.0 A 1
ATOM 20 O OE1 . GLU A 5 ? 30.0 3.2 0.0 15.0 A 1
HETATM 21 ZN ZN . ZN B 101 ? 0.0 0.0 0.0 12.0 B 1
HETATM 22 C C1 . B22 B 102 ? 30.0 0.0 0.0 18.0 B 1
";

const PV3DCOF2_MERGE_SF4_CIF: &str = "\
data_1ACO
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
";

const PV3DCOF2_MERGE_APO_CIF: &str = "\
data_1APO
_entry.id 1APO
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
ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 90.0 A 1
ATOM 2 C CA . ALA A 1 ? 1.4 0.0 0.0 90.0 A 1
ATOM 3 C C . ALA A 1 ? 2.0 1.4 0.0 90.0 A 1
ATOM 4 N N . GLY A 2 ? 3.3 1.5 0.0 90.0 A 1
ATOM 5 C CA . GLY A 2 ? 4.0 2.8 0.0 90.0 A 1
ATOM 6 C C . GLY A 2 ? 5.5 2.7 0.0 90.0 A 1
";

#[test]
fn test_mmcif_ingest_and_merge_3d_lossless_pv3dcof2_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let shard1_dir = dir.path().join("shard1");
    let shard2_dir = dir.path().join("shard2");
    fs::create_dir_all(&shard1_dir).unwrap();
    fs::create_dir_all(&shard2_dir).unwrap();

    fs::write(shard1_dir.join("1cah.cif"), PV3DCOF2_MERGE_CAH2_CIF).unwrap();
    fs::write(shard1_dir.join("1aco.cif"), PV3DCOF2_MERGE_SF4_CIF).unwrap();
    fs::write(shard2_dir.join("1apo.cif"), PV3DCOF2_MERGE_APO_CIF).unwrap();

    let shard1_p3d = dir.path().join("shard1.p3d");
    let shard2_p3d = dir.path().join("shard2.p3d");
    ingest_3d_path(&shard1_dir, &shard1_p3d, &P3dIngestOptions::default()).unwrap();
    ingest_3d_path(&shard2_dir, &shard2_p3d, &P3dIngestOptions::default()).unwrap();

    for (name, recompute_3di) in [
        ("merged_zero_redecode.p3d", false),
        ("merged_reencode.p3d", true),
    ] {
        let out_p3d = dir.path().join(name);
        merge_p3d_vaults(
            &[shard1_p3d.clone(), shard2_p3d.clone()],
            &out_p3d,
            &P3dIngestOptions {
                recompute_3di,
                ..P3dIngestOptions::default()
            },
        )
        .unwrap();

        let reader = StructureVaultReader::open_path(&out_p3d).unwrap();
        let cah_cid = reader
            .resolve_primary_chain_id_for_selector("1CAH_A")
            .expect("1CAH_A");
        let cah_entries = reader.chain_ligand_entries(cah_cid);
        assert_eq!(cah_entries.len(), 2, "failed for {name}");
        assert_eq!(cah_entries[0].code.as_str(), "B22");
        assert_eq!(cah_entries[0].contact_positions, &[3, 4]);
        assert!(!cah_entries[0].chemistry.is_coord_valence_verified());
        assert_eq!(cah_entries[1].code.as_str(), "ZN");
        assert_eq!(cah_entries[1].contact_positions, &[0, 1, 2]);
        assert_eq!(cah_entries[1].chemistry.his_asp_glu_donors, 3);
        assert_eq!(cah_entries[1].chemistry.donor_atom_count, 3);
        assert!(cah_entries[1].chemistry.is_coord_valence_verified());

        let aco_cid = reader
            .resolve_primary_chain_id_for_selector("1ACO_A")
            .expect("1ACO_A");
        let aco_entries = reader.chain_ligand_entries(aco_cid);
        assert_eq!(aco_entries.len(), 1, "failed for {name}");
        assert_eq!(aco_entries[0].code.as_str(), "SF4");
        assert_eq!(aco_entries[0].contact_positions, &[0, 1, 2]);
        assert_eq!(aco_entries[0].chemistry.cys_donors, 3);
        assert_eq!(aco_entries[0].chemistry.donor_atom_count, 3);
        assert!(aco_entries[0].chemistry.is_coord_valence_verified());

        let apo_cid = reader
            .resolve_primary_chain_id_for_selector("1APO_A")
            .expect("1APO_A");
        assert!(reader.chain_ligand_entries(apo_cid).is_empty());
    }
}

fn write_synthetic_nmr_and_afdb_shards(
    dir: &std::path::Path,
    nmr_date: pvault_core::types::StructureReleaseDate,
) -> (std::path::PathBuf, std::path::PathBuf) {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_core::types::{CanonicalSpan0, Residue};
    use pvault_storage::p3d::{P3dChainInput, P3dVariantInput, StructureVaultWriter};

    // Shard 2: multi-conformation chain so merge exercises prepare_multi_conf_merged_chain
    let shard2 = dir.join("nmr.p3d");
    let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles0 = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); seq.len()];
    let mut angles1 = angles0.clone();
    angles1[3].0 += 0.35;
    let atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles0);
    let atoms1 = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles1);
    let frame0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms0, None).unwrap();
    let frame1 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms1, None).unwrap();
    let delta = pvault_3d::conf_delta::ConformationDelta::extract(&frame0, &frame1, 0).unwrap();
    let mut w2 = StructureVaultWriter::new();
    w2.add_chain_with_release_date(
        P3dChainInput {
            accession: "2NMR_A".to_owned(),
            secondary_accession: None,
            description: "NMR ensemble".to_owned(),
            tax_id: None,
            residues: seq.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap()).unwrap(),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 0,
            col1_worst_quality_q: 0,
            states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms0),
            state0_frame: frame0,
            variants: vec![P3dVariantInput {
                delta,
                condition_dict_id: 1,
                source: StructureSource::WwPdb,
                mean_quality_q: 0,
            }],
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        Some(nmr_date),
    )
    .unwrap();
    w2.finish(&shard2).unwrap();

    // Shard 3: undated AFDB chain
    let shard3 = dir.join("afdb.p3d");
    let mut w3 = StructureVaultWriter::new();
    let seq_af: Vec<Residue> = b"MKTIIALSYIFCLVFADYK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles_af = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); seq_af.len()];
    let atoms_af = pvault_3d::nerf::synthesize_ideal_backbone(&seq_af, &angles_af);
    w3.add_chain(P3dChainInput {
        accession: "P99999".to_owned(),
        secondary_accession: None,
        description: "Undated AFDB".to_owned(),
        tax_id: None,
        residues: seq_af.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq_af.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 80,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms_af),
        state0_frame: AnchoredTorsionFrame::from_cartesian(&seq_af, &atoms_af, None).unwrap(),
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .unwrap();
    w3.finish(&shard3).unwrap();

    (shard2, shard3)
}

#[test]
fn test_p3d_ingest_and_merge_preserve_release_dates_across_single_and_multi_conf_shards() {
    use pvault_core::types::StructureReleaseDate;

    let dir = tempfile::tempdir().unwrap();
    let in_dir = dir.path().join("raw_structs");
    std::fs::create_dir_all(&in_dir).unwrap();

    // Shard 1: raw mmCIF + PDB ingested via ingest_3d_path
    let cif_body = "\
data_1LZM
_entry.id 1LZM
_refine.ls_d_res_high 1.70
loop_
_pdbx_audit_revision_history.ordinal
_pdbx_audit_revision_history.revision_date
2 2011-07-13
1 1996-03-08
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
ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 18.0 A 1
ATOM 2 C CA . ALA A 1 ? 1.45 0.0 0.0 18.0 A 1
ATOM 3 C C . ALA A 1 ? 2.0 1.4 0.0 18.0 A 1
ATOM 4 N N . GLY A 2 ? 3.3 1.5 0.0 18.0 A 1
ATOM 5 C CA . GLY A 2 ? 4.0 2.8 0.0 18.0 A 1
ATOM 6 C C . GLY A 2 ? 5.5 2.7 0.0 18.0 A 1
ATOM 7 N N . VAL A 3 ? 6.1 4.0 0.0 18.0 A 1
ATOM 8 C CA . VAL A 3 ? 7.5 4.2 0.0 18.0 A 1
ATOM 9 C C . VAL A 3 ? 8.0 5.6 0.0 18.0 A 1
";
    let pdb_body = "\
HEADER    HYDROLASE                               15-OCT-91   1HDR
REVDAT   1   24-FEB-09 1HDR    0
ATOM      1  N   MET A   1       0.000   0.000   0.000  1.00 12.00           N
ATOM      2  CA  MET A   1       1.450   0.000   0.000  1.00 12.00           C
ATOM      3  C   MET A   1       2.000   1.400   0.000  1.00 12.00           C
ATOM      4  N   LYS A   2       3.300   1.500   0.000  1.00 12.00           N
ATOM      5  CA  LYS A   2       4.000   2.800   0.000  1.00 12.00           C
ATOM      6  C   LYS A   2       5.500   2.700   0.000  1.00 12.00           C
ATOM      7  N   LEU A   3       6.100   4.000   0.000  1.00 12.00           N
ATOM      8  CA  LEU A   3       7.500   4.200   0.000  1.00 12.00           C
ATOM      9  C   LEU A   3       8.000   5.600   0.000  1.00 12.00           C
";
    std::fs::write(in_dir.join("1lzm.cif"), cif_body).unwrap();
    std::fs::write(in_dir.join("1hdr.pdb"), pdb_body).unwrap();

    let shard1 = dir.path().join("wwpdb.p3d");
    ingest_3d_path(&in_dir, &shard1, &P3dIngestOptions::default()).unwrap();

    let nmr_date = StructureReleaseDate::parse_iso_ymd("2020-05-13").unwrap();
    let (shard2, shard3) = write_synthetic_nmr_and_afdb_shards(dir.path(), nmr_date);

    let merged = dir.path().join("merged_dates.p3d");
    merge_p3d_vaults(
        &[shard1, shard2, shard3],
        &merged,
        &P3dIngestOptions::default(),
    )
    .unwrap();

    let reader = StructureVaultReader::open_path(&merged).unwrap();
    let lzm_cid = reader
        .resolve_primary_chain_id_for_selector("1LZM_A")
        .expect("1LZM_A");
    let hdr_cid = reader
        .resolve_primary_chain_id_for_selector("1HDR_A")
        .expect("1HDR_A");
    let nmr_cid = reader
        .resolve_primary_chain_id_for_selector("2NMR_A")
        .expect("2NMR_A");
    let af_cid = reader
        .resolve_primary_chain_id_for_selector("P99999")
        .expect("P99999");

    let expected_lzm = StructureReleaseDate::parse_iso_ymd("1996-03-08");
    let expected_hdr = StructureReleaseDate::parse_iso_ymd("2009-02-24");
    assert_eq!(
        reader.load_chain(lzm_cid).unwrap().release_date,
        expected_lzm
    );
    assert_eq!(
        reader.load_chain(hdr_cid).unwrap().release_date,
        expected_hdr
    );
    assert_eq!(
        reader.load_chain(nmr_cid).unwrap().release_date,
        Some(nmr_date)
    );
    assert_eq!(reader.load_chain(af_cid).unwrap().release_date, None);

    let summary = reader.index_view().soa_3d().summarize_release_dates();
    assert_eq!(summary.populated_chains, 3);
    assert_eq!(summary.total_chains, 4);
    assert_eq!(summary.min_date, expected_lzm);
    assert_eq!(summary.max_date, Some(nmr_date));
}

#[test]
fn test_p3d_v7_ingest_and_merge_recompute_3di_preserves_pv3dssb1_and_direct_metal_cof2() {
    use pvault_core::types::{CofactorCode, RawDisulfidePair};
    use pvault_storage::p3d::StructureVaultReader;

    let dir = tempfile::tempdir().unwrap();
    let in_dir = dir.path().join("in_v7");
    std::fs::create_dir_all(&in_dir).unwrap();

    // mmCIF with:
    // - 1 intra-chain disulfide (CYS 1 <-> CYS 3) + 1 symmetry-mate inter-chain disulfide (CYS 4)
    // - HEM cofactor: HIS 2 NE2 at 2.10 Å from FE (direct metal), CYS 5 SG at 3.50 Å from vinyl C (macrocycle only, > 5.5 Å from FE)
    let cif_body = "\
data_9V7M
_entry.id 9V7M
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_symmetry
ss1 disulf A A 1 1_555 A A 3 1_555
ss2 disulf A A 4 1_555 A A 4 2_555
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N CYS A 1 1 0.0 0.0 0.0 A 1
ATOM 2 C CA CYS A 1 1 1.45 0.0 0.0 A 1
ATOM 3 C C CYS A 1 1 2.0 1.4 0.0 A 1
ATOM 4 N N HIS A 2 2 3.3 1.5 0.0 A 1
ATOM 5 C CA HIS A 2 2 4.0 2.8 0.0 A 1
ATOM 6 C C HIS A 2 2 5.5 2.7 0.0 A 1
ATOM 7 N NE2 HIS A 2 2 4.0 5.0 0.0 A 1
ATOM 8 N N CYS A 3 3 6.8 2.8 0.0 A 1
ATOM 9 C CA CYS A 3 3 7.5 4.1 0.0 A 1
ATOM 10 C C CYS A 3 3 9.0 4.0 0.0 A 1
ATOM 11 N N CYS A 4 4 10.3 4.1 0.0 A 1
ATOM 12 C CA CYS A 4 4 11.0 5.4 0.0 A 1
ATOM 13 C C CYS A 4 4 12.5 5.3 0.0 A 1
ATOM 14 N N CYS A 5 5 13.8 5.4 0.0 A 1
ATOM 15 C CA CYS A 5 5 14.5 6.7 0.0 A 1
ATOM 16 C C CYS A 5 5 16.0 6.6 0.0 A 1
ATOM 17 S SG CYS A 5 5 11.0 7.1 0.0 A 1
HETATM 18 FE FE HEM B . 201 4.0 7.1 0.0 A 1
HETATM 19 C CAB HEM B . 201 7.6 7.1 0.0 A 1
";
    std::fs::write(in_dir.join("9v7m.cif"), cif_body).unwrap();

    let shard = dir.path().join("v7_shard.p3d");
    ingest_3d_path(&in_dir, &shard, &P3dIngestOptions::default()).unwrap();

    let merged = dir.path().join("v7_merged_re3di.p3d");
    let merge_opts = P3dIngestOptions {
        recompute_3di: true,
        ..P3dIngestOptions::default()
    };
    merge_p3d_vaults(&[shard], &merged, &merge_opts).unwrap();

    let reader = StructureVaultReader::open_path(&merged).unwrap();
    assert!(reader.has_disulfide_sub_arena());
    let cid = reader
        .resolve_primary_chain_id_for_selector("9V7M_A")
        .expect("9V7M_A present");
    assert_eq!(
        reader.chain_intra_disulfide_pairs(cid),
        &[RawDisulfidePair { res_i: 0, res_j: 2 }]
    );
    assert_eq!(reader.chain_interchain_disulfide_positions(cid), &[3]);

    let hem = CofactorCode::from_ascii_trimmed("HEM").unwrap();
    let entries = reader.chain_ligand_entries(cid);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].code, hem);
    assert!(entries[0].contact_positions.contains(&1));
    assert!(entries[0].contact_positions.contains(&4));
    assert_eq!(entries[0].direct_metal_contact_positions, &[1]);
}
