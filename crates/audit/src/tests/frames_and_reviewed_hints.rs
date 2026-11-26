//! Evicted unit tests for `chain_eval::frames` reviewed reference hints (Boy Scout eviction).

use crate::ExactMemberMatchFrame;
use crate::dto::ConstructDomainSource;
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{
    ConstructPos1, DatasetProvenance, PolypeptideSlice, ProvenancePreset, RawSeqBiophys, Residue,
    TopologyMode, VaultEntityKind,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

/// Canonical 110-aa human preproinsulin (`P01308`, SP `1..=24`, mature `25..=110`).
const INS_HUMAN_110: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAA",
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect()
}

fn build_unreviewed_primary_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID UniRef30Fam\nUniRef100_UNK {INS_HUMAN_110}\n//\n");
    let path = dir.join("uniref30_2601.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
        DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2026_01"),
    );
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("sto");
    w.finish(&path).expect("finish primary");
    Arc::new(VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"))
}

fn build_curated_sprot_reference_vault(
    dir: &std::path::Path,
) -> (
    Arc<VaultReader<LocalMmapStorage>>,
    Vec<Residue>,
    Vec<Residue>,
) {
    let centroid_res = parse_res(INS_HUMAN_110);
    let mut member_res = centroid_res.clone();
    member_res[50] = Residue::A;
    let member_str: String = member_res.iter().map(|r| r.to_char()).collect();
    let (mut cent_bio, cent_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&centroid_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    let (mut mem_bio, mem_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&member_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    cent_bio.topology_q = pvault_core::types::pack_topology_q(1, 0, true);
    mem_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, true);

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID SP_INS\n",
            "#=GF AC SP00001\n",
            "#=GS sp|P01308|INS_HUMAN DE Insulin OS=Homo sapiens [SUBCELL=Secreted]\n",
            "#=GS sp|P01309|INS_VAR DE Insulin variant OS=Homo sapiens [SUBCELL=Secreted]\n",
            "sp|P01308|INS_HUMAN {cent}\n",
            "sp|P01309|INS_VAR {mem}\n",
            "//\n"
        ),
        cent = INS_HUMAN_110,
        mem = member_str
    );
    let path = dir.join("sprot2503.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        c.members[0].pre_biophys = Some(cent_bio);
        c.members[0].pre_biophys_overflow = cent_ovf;
        c.members[1].pre_biophys = Some(mem_bio);
        c.members[1].pre_biophys_overflow = mem_ovf;
        w.add_cluster(c)
    })
    .expect("parse curated stockholm");
    w.finish(&path).expect("finish sprot");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"));
    assert!(reader.has_curated_signal_peptide());
    (reader, centroid_res, member_res)
}

fn build_companion_pdom_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let dom1 = &INS_HUMAN_110[24..108];
    let dom2 = "ACDEFGHIKLMNPQRSTVWYACDEFG";
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID Insulin\n",
            "#=GF AC PF00049.1\n",
            "P01308.1/25-108 {dom1}\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID IsoformTail\n",
            "#=GF AC PF99999.1\n",
            "P01308.1/115-140 {dom2}\n",
            "//\n"
        ),
        dom1 = dom1,
        dom2 = dom2
    );
    let path = dir.join("pfam_a.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::PfamA,
            "37.0",
        ));
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("sto");
    w.finish(&path).expect("finish pdom");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"));
    assert!(reader.domain_sidecar().is_some());
    reader
}

#[test]
fn test_reviewed_reference_hint_full_length_and_non_centroid() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let primary = build_unreviewed_primary_vault(tmp.path());
    let (sprot, centroid_res, member_res) = build_curated_sprot_reference_vault(tmp.path());
    let pfam = build_companion_pdom_vault(tmp.path());

    let standalone = VaultService::new(Arc::clone(&primary)).with_domain_vault(Arc::clone(&pfam));
    assert!(
        crate::AuditSvc(&standalone)
            .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
            .is_none()
    );

    let bridged = standalone.with_reviewed_reference_vault(Arc::clone(&sprot));
    let audit = crate::AuditSvc(&bridged);

    let full_hint = audit
        .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
        .expect("full-length centroid hint");
    assert_eq!(full_hint.matched_accession, "sp|P01308|INS_HUMAN");
    assert_eq!(
        full_hint.match_frame,
        ExactMemberMatchFrame::FullLengthVerbatim
    );
    assert_eq!(full_hint.cargo_offset0, 0);
    assert!(matches!(
        full_hint.cargo_sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: Some(_)
        }
    ));
    assert_eq!(full_hint.eval_sp_override, full_hint.cargo_sp_override);
    let native_sp = full_hint
        .curated_sp_cleavage_pos
        .expect("curated SP cleavage pos")
        .get();
    assert!((15..=48).contains(&native_sp));
    assert_eq!(full_hint.curated_stored_tm, Some(1));
    assert!(
        full_hint
            .compartment_hints
            .iter()
            .any(|h| h.eq_ignore_ascii_case("Secreted"))
    );
    assert_eq!(
        full_hint.domains.len(),
        1,
        "out-of-bounds isoform span dropped"
    );
    assert_eq!(full_hint.domains[0].span.start_1based(), 25);
    assert_eq!(full_hint.domains[0].span.end_1based(), 108);
    assert_eq!(full_hint.domains[0].source, ConstructDomainSource::PfamPdom);
    assert_eq!(full_hint.domains[0].label, "PF00049");

    let member_hint = audit
        .lookup_reviewed_reference_hint(&member_res, &member_res)
        .expect("non-centroid member hint");
    assert_eq!(member_hint.matched_accession, "sp|P01309|INS_VAR");
    assert_eq!(member_hint.curated_stored_tm, Some(0));
    assert!(member_hint.curated_sp_cleavage_pos.is_some());
}

#[test]
fn test_reviewed_reference_hint_tagged_rebasing_and_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let primary = build_unreviewed_primary_vault(tmp.path());
    let (sprot, centroid_res, _member_res) = build_curated_sprot_reference_vault(tmp.path());
    let pfam = build_companion_pdom_vault(tmp.path());
    let bridged = VaultService::new(primary)
        .with_domain_vault(pfam)
        .with_reviewed_reference_vault(sprot);
    let audit = crate::AuditSvc(&bridged);
    let native_sp = audit
        .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
        .and_then(|h| h.curated_sp_cleavage_pos)
        .expect("native SP")
        .get();

    let n_tag = parse_res("MGSSHHHHHHSSG");
    let tag_len = u16::try_from(n_tag.len()).expect("tag len");
    let mut n_tagged = n_tag;
    n_tagged.extend_from_slice(&centroid_res);
    let n_hint = audit
        .lookup_reviewed_reference_hint(&n_tagged, &centroid_res)
        .expect("N-tagged cargo fallback hint");
    assert_eq!(
        n_hint.match_frame,
        ExactMemberMatchFrame::NTermCassetteShifted
    );
    assert_eq!(n_hint.cargo_offset0, tag_len);
    assert_eq!(
        n_hint.curated_sp_cleavage_pos.map(ConstructPos1::get),
        Some(native_sp + tag_len)
    );
    assert_eq!(n_hint.eval_sp_override, SignalPeptideOverride::Predicted);
    assert_eq!(n_hint.curated_stored_tm, None);
    assert_eq!(n_hint.domains.len(), 1);
    assert_eq!(n_hint.domains[0].span.start_1based(), 25 + tag_len);
    assert_eq!(n_hint.domains[0].span.end_1based(), 108 + tag_len);

    let c_tag = parse_res("GSGSGSGSGSGSGSGSGSGSGSGSGSGSGS");
    let mut c_tagged = centroid_res.clone();
    c_tagged.extend_from_slice(&c_tag);
    let c_hint = audit
        .lookup_reviewed_reference_hint(&c_tagged, &centroid_res)
        .expect("C-tagged cargo fallback hint");
    assert_eq!(
        c_hint.match_frame,
        ExactMemberMatchFrame::CTermCassetteStripped
    );
    assert_eq!(c_hint.cargo_offset0, 0);
    assert_eq!(c_hint.curated_stored_tm, Some(1));
    assert_eq!(
        c_hint.domains.len(),
        1,
        "native 1..=110 bound must drop isoform 115..=140 even though query len is 140"
    );
    assert_eq!(c_hint.domains[0].span.end_1based(), 108);

    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &unrelated)
            .is_none()
    );
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &centroid_res)
            .is_none()
    );
}

#[test]
fn test_reviewed_reference_hint_shifted_non_sp_cargo_preserves_exogenous_leader() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut no_sp_bio = RawSeqBiophys::from_polypeptide_with_sp_override(
        PolypeptideSlice::full_length(&unrelated),
        SignalPeptideOverride::curated_flag(false),
    );
    no_sp_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, false);
    let no_sp_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID SP_CYTO\n",
        "sp|P00918|CAH2_HUMAN ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );
    let no_sp_path = tmp.path().join("sprot_nosp.pvault");
    let mut w_nosp = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    parse_stockholm_stream(Cursor::new(no_sp_sto.as_bytes()), |mut c| {
        c.members[0].pre_biophys = Some(no_sp_bio);
        w_nosp.add_cluster(c)
    })
    .expect("parse no-sp stockholm");
    w_nosp.finish(&no_sp_path).expect("finish no-sp sprot");
    let no_sp_reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&no_sp_path).expect("mmap")).expect("open no-sp"),
    );
    let bridged_nosp = VaultService::new(build_unreviewed_primary_vault(tmp.path()))
        .with_reviewed_reference_vault(no_sp_reader);
    let mut igk_tagged = parse_res("METDTLLLWVLLLWVPGSTGDHHHHHHENLYFQG");
    igk_tagged.extend_from_slice(&unrelated);
    let shifted_nosp_hint = crate::AuditSvc(&bridged_nosp)
        .lookup_reviewed_reference_hint(&igk_tagged, &unrelated)
        .expect("shifted non-SP cargo hint");
    assert_eq!(
        shifted_nosp_hint.cargo_sp_override,
        SignalPeptideOverride::curated_flag(false)
    );
    assert_eq!(
        shifted_nosp_hint.eval_sp_override,
        SignalPeptideOverride::Predicted,
        "NTermCassetteShifted must keep eval_sp_override = Predicted for exogenous leaders"
    );
}
