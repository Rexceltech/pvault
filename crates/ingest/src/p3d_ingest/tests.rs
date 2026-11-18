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
