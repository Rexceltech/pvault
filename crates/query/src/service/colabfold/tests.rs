use super::super::VaultService;
use super::template_resolver::UniqueSeqCandidateBuffer;
use super::templates::{
    ColabFoldTemplateBundleState, PendingMmcifChainSlice, ProjectedQuery3DiSeed,
    coalesce_pending_cif_slices, template_hit_composite_score,
};
use super::*;
use crate::colabfold::{ColabFoldSearchMode, ColabFoldTemplateMode};
use crate::reader::StructureVaultSearchExt;
use crate::reader::search_3di::StructureVaultProjectedSearchExt;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_core::types::{P3dChainId, RawP3dChainEntry, Residue, StructureSource};
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dSourceFilter, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::HashSet;
use std::num::NonZeroU32;

#[test]
fn unique_seq_candidate_buffer_prioritizes_distinct_sequence_hashes() {
    let chains = [
        RawP3dChainEntry {
            seq_hash64: 0xAA11,
            first_conf_id: 0,
            span_start: 0,
            span_len: 100,
        },
        RawP3dChainEntry {
            seq_hash64: 0xAA11,
            first_conf_id: 1,
            span_start: 0,
            span_len: 100,
        },
        RawP3dChainEntry {
            seq_hash64: 0xBB22,
            first_conf_id: 2,
            span_start: 0,
            span_len: 100,
        },
        RawP3dChainEntry {
            seq_hash64: 0xCC33,
            first_conf_id: 3,
            span_start: 0,
            span_len: 95,
        },
    ];

    let mut buf = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 4);
    for raw_cid in [0u32, 1, 2, 3] {
        buf.push(P3dChainId::new(raw_cid).unwrap());
    }
    // When capped at 3: chains 0 (0xAA11), 2 (0xBB22), and 3 (0xCC33) are chosen ahead of duplicate chain 1
    let top3: Vec<u32> = buf.finalize(3).into_iter().map(P3dChainId::get).collect();
    assert_eq!(top3, vec![0, 2, 3]);

    // When capped at 4: duplicate chain 1 backfills the 4th slot after all distinct sequences
    let mut buf4 = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 4);
    for raw_cid in [0u32, 1, 2, 3] {
        buf4.push(P3dChainId::new(raw_cid).unwrap());
    }
    let top4: Vec<u32> = buf4.finalize(4).into_iter().map(P3dChainId::get).collect();
    assert_eq!(top4, vec![0, 2, 3, 1]);
}

#[test]
fn p3d_source_filter_accepts_only_experimental_when_configured() {
    use pvault_core::types::StructureSource;
    assert!(StructureSource::WwPdb.is_experimental());
    assert!(!StructureSource::AfdbSwissProt.is_experimental());
    assert!(!StructureSource::AfdbProteome.is_experimental());
    assert!(!StructureSource::EsmFold.is_experimental());
    assert!(!StructureSource::Custom.is_experimental());

    assert!(P3dSourceFilter::ExperimentalOnly.accepts(Some(StructureSource::WwPdb)));
    assert!(!P3dSourceFilter::ExperimentalOnly.accepts(Some(StructureSource::AfdbSwissProt)));
    assert!(P3dSourceFilter::AllSources.accepts(Some(StructureSource::AfdbSwissProt)));
}

#[test]
fn normalize_colabfold_template_id_strips_pdb_chain_suffix() {
    assert_eq!(normalize_colabfold_template_id("1APS_A", 7), "1aps");
    assert_eq!(normalize_colabfold_template_id("2LZM:B", 7), "2lzm");
    assert_eq!(normalize_colabfold_template_id("P0A6F5", 7), "p0a6f5");
    assert_eq!(normalize_colabfold_template_id("___", 42), "p3d42");
}

#[test]
fn split_colabfold_template_and_chain_extracts_pdb_chain_suffix() {
    assert_eq!(
        split_colabfold_template_and_chain("1GLA_B", 7),
        ("1gla".to_owned(), "B".to_owned())
    );
    assert_eq!(
        split_colabfold_template_and_chain("2LZM:c", 7),
        ("2lzm".to_owned(), "c".to_owned())
    );
    assert_eq!(
        split_colabfold_template_and_chain("7ABC_a", 7),
        ("7abc".to_owned(), "a".to_owned())
    );
    assert_eq!(
        split_colabfold_template_and_chain("9XYZ_A1b2", 7),
        ("9xyz".to_owned(), "A1b2".to_owned())
    );
    assert_eq!(
        split_colabfold_template_and_chain("P0A6F5", 7),
        ("p0a6f5".to_owned(), "A".to_owned())
    );
    assert_eq!(
        split_colabfold_template_and_chain("AF-P0A6F5-F1", 7),
        ("afp0a6f5f1".to_owned(), "A".to_owned())
    );
}

#[test]
fn boost_shared_quaternary_template_hits_promotes_shared_pdb_complex() {
    let make_hit = |chain_id: u32, acc: &str, bit_score: f32| P3dStructuralSearchHitDto {
        chain_id,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: 50,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(1.9),
        source: "WwPdb".to_owned(),
        license: "CC0".to_owned(),
        alignment_score: 100,
        bit_score,
        e_value: 1e-20,
        pct_id_1d: 80,
        pct_id_3di: 80,
        cov_query: 95,
        cov_target: 95,
        query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 50).expect("span"),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, 50).expect("span"),
        aln_len: 50,
        matches_1d: 40,
        mismatches_1d: 10,
        gap_opens: 0,
        cigar: "50M".to_owned(),
        tm_score: Some(0.85),
        tm_score_query: Some(0.85),
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.9),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    };

    let mut per_chain = ChainStructuralHitCsr::with_chain_capacity(2);
    per_chain.push_chain_hits(vec![
        make_hit(1, "9ZZZ_A", 200.0), // monomeric hit with slightly higher raw bit_score
        make_hit(2, "1GLA_A", 180.0), // shared complex chain A
    ]);
    per_chain.push_chain_hits(vec![
        make_hit(3, "8YYY_A", 200.0), // monomeric hit with slightly higher raw bit_score
        make_hit(4, "1GLA_B", 180.0), // shared complex chain B
    ]);

    boost_shared_quaternary_template_hits(&mut per_chain);
    assert_eq!(per_chain.hits_for_chain(0)[0].accession, "1GLA_A");
    assert_eq!(per_chain.hits_for_chain(1)[0].accession, "1GLA_B");
}

#[test]
fn template_hit_composite_score_rewards_modality_specific_quality() {
    let base_exp = P3dStructuralSearchHitDto {
        chain_id: 1,
        accession: "1GLA_A".to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: 100,
        mean_plddt: None,
        mean_b_factor: Some(22.0),
        resolution_angstroms: Some(1.8),
        source: "pdb100".to_owned(),
        license: "CC0-1.0".to_owned(),
        alignment_score: 200,
        bit_score: 180.0,
        e_value: 1e-30,
        pct_id_1d: 85,
        pct_id_3di: 85,
        cov_query: 90,
        cov_target: 90,
        query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100).expect("span"),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, 100).expect("span"),
        aln_len: 100,
        matches_1d: 85,
        mismatches_1d: 15,
        gap_opens: 0,
        cigar: "100M".to_owned(),
        tm_score: Some(0.90),
        tm_score_query: Some(0.90),
        superposed_rmsd_angstroms: Some(1.1),
        lddt: Some(0.92),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    };
    let mut low_res_exp = base_exp.clone();
    low_res_exp.resolution_angstroms = Some(3.4);
    assert!(template_hit_composite_score(&base_exp) > template_hit_composite_score(&low_res_exp));

    let mut pred_high = low_res_exp.clone();
    pred_high.source = "afdb_swissprot".to_owned();
    pred_high.resolution_angstroms = None;
    pred_high.mean_b_factor = None;
    pred_high.mean_plddt = Some(88);
    let mut pred_low = pred_high.clone();
    pred_low.mean_plddt = Some(55);
    assert!(template_hit_composite_score(&pred_high) > template_hit_composite_score(&pred_low));

    // Non-finite tm_score / lddt must fail closed to the same baseline floor as None.
    let mut none_3d = base_exp.clone();
    none_3d.tm_score = None;
    none_3d.lddt = None;
    let baseline_none = template_hit_composite_score(&none_3d);

    let mut inf_tm = none_3d.clone();
    inf_tm.tm_score = Some(f32::INFINITY);
    let mut nan_tm = none_3d.clone();
    nan_tm.tm_score = Some(f32::NAN);
    let mut inf_lddt = none_3d.clone();
    inf_lddt.lddt = Some(f32::INFINITY);

    for corrupt in [&inf_tm, &nan_tm, &inf_lddt] {
        let score = template_hit_composite_score(corrupt);
        assert!(score.is_finite());
        assert!(
            (score - baseline_none).abs() < 1e-6,
            "non-finite 3D metric must fail closed to None baseline ({baseline_none}), got {score}"
        );
        assert!(template_hit_composite_score(&base_exp) > score);
    }
}

#[test]
fn coalesce_pending_cif_slices_merges_distinct_chains_into_single_cif() {
    use pvault_core::types::{ExperimentalResolution, StructureReleaseDate};

    let residues = vec![Residue::A; 6];
    let angles = vec![(-1.0f32, -0.7f32, std::f32::consts::PI); 6];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");
    frame.quality_q = vec![36, 40, 44, 48, 52, 56];

    let slices = vec![
        PendingMmcifChainSlice {
            template_id: "1gla".to_owned(),
            pdb_chain_id: "A".to_owned(),
            chain_id: P3dChainId::new(0).expect("valid"),
            accession: "1GLA_A".to_owned(),
            description: "IIA-Glc".to_owned(),
            residues: residues.clone(),
            frame: frame.clone(),
            span_start_1based: 1,
            is_experimental: true,
            mean_plddt: None,
            mean_b_factor: Some(23.0),
            resolution: ExperimentalResolution::from_hundredths(220),
            release_date: StructureReleaseDate::parse_iso_ymd("1997-04-15"),
            active_ranges: std::iter::once(0..6).collect(),
        },
        PendingMmcifChainSlice {
            template_id: "1gla".to_owned(),
            pdb_chain_id: "B".to_owned(),
            chain_id: P3dChainId::new(1).expect("valid"),
            accession: "1GLA_B".to_owned(),
            description: "HPr".to_owned(),
            residues: residues.clone(),
            frame: frame.clone(),
            span_start_1based: 1,
            is_experimental: true,
            mean_plddt: None,
            mean_b_factor: Some(23.0),
            resolution: ExperimentalResolution::from_hundredths(195),
            release_date: StructureReleaseDate::parse_iso_ymd("1996-03-08"),
            active_ranges: std::iter::once(0..6).collect(),
        },
        PendingMmcifChainSlice {
            template_id: "2unk".to_owned(),
            pdb_chain_id: "A".to_owned(),
            chain_id: P3dChainId::new(2).expect("valid"),
            accession: "2UNK_A".to_owned(),
            description: "Undated".to_owned(),
            residues,
            frame,
            span_start_1based: 1,
            is_experimental: false,
            mean_plddt: Some(90),
            mean_b_factor: None,
            resolution: None,
            release_date: None,
            active_ranges: std::iter::once(0..6).collect(),
        },
    ];

    let cifs = coalesce_pending_cif_slices(&slices);
    assert_eq!(cifs.len(), 2);
    assert_eq!(cifs[0].filename, "1gla.cif");
    let cif_text = String::from_utf8_lossy(&cifs[0].bytes);
    assert!(cif_text.contains(" A 1 1 ? "));
    assert!(cif_text.contains(" B 2 1 ? "));
    assert!(
        cif_text.contains("_pdbx_audit_revision_history.revision_date 1996-03-08\n"),
        "include_cif=true must emit earliest authentic release date, got:\n{cif_text}"
    );
    assert!(!cif_text.contains("1970-01-01"));
    assert!(
        cif_text.contains("_refine.ls_d_res_high 1.95\n"),
        "include_cif=true must emit best resolution, got:\n{cif_text}"
    );

    assert_eq!(cifs[1].filename, "2unk.cif");
    let unk_text = String::from_utf8_lossy(&cifs[1].bytes);
    assert!(unk_text.contains("_pdbx_audit_revision_history.revision_date 1970-01-01\n"));
    assert!(unk_text.contains("_refine.ls_d_res_high ?\n"));
}

fn build_colabfold_test_p3d(dir: &std::path::Path) -> StructureVaultReader<LocalP3dMmapStorage> {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};
    use pvault_storage::p3d::format::P3dChainInput;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let make_chain = |acc: &str, len: usize, span_start: u16| -> P3dChainInput {
        let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .cycle()
            .take(len)
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.05f32, -0.78f32, std::f32::consts::PI); len];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
        P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Template {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(span_start, u16::try_from(len).expect("u16"))
                .expect("span"),
            resolution: pvault_core::types::ExperimentalResolution::from_hundredths(180),
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 44,
            residues,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    };

    let p3d_path = dir.join("cf_templates.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
    // cid 0: 1ABC_A (200 aa, canonical span_start = 19 -> auth_seq_id starts at 20)
    writer.add_chain(make_chain("1ABC_A", 200, 19)).expect("c0");
    // cid 1: conflicting duplicate subject 1ABC:A (different chain_id, 150 aa)
    writer.add_chain(make_chain("1ABC:A", 150, 0)).expect("c1");
    // cid 2..=6: 1ABC_B + 4 other distinct templates to fill per-chain CIF quota
    writer.add_chain(make_chain("1ABC_B", 120, 0)).expect("c_b");
    for stem in ["2DEF_A", "3GHI_A", "4JKL_A", "5MNO_A"] {
        writer.add_chain(make_chain(stem, 80, 0)).expect("other");
    }
    writer.finish(&p3d_path).expect("finish p3d");
    StructureVaultReader::open_path(&p3d_path).expect("open p3d")
}

fn make_cf_test_hit(
    chain_id: u32,
    acc: &str,
    q_start: u16,
    q_end: u16,
    t_start: u16,
    t_end: u16,
) -> P3dStructuralSearchHitDto {
    let len = t_end.saturating_sub(t_start).saturating_add(1);
    P3dStructuralSearchHitDto {
        chain_id,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: 200,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(1.8),
        source: "WwPdb".to_owned(),
        license: "CC0".to_owned(),
        alignment_score: 200,
        bit_score: 180.0,
        e_value: 1e-30,
        pct_id_1d: 85,
        pct_id_3di: 85,
        cov_query: 60,
        cov_target: 60,
        query_span: pvault_core::types::ConstructSpan1::from_raw_1based(q_start, q_end)
            .expect("query span"),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(t_start, t_end)
            .expect("target span"),
        aln_len: u32::from(len),
        matches_1d: (len * 85) / 100,
        mismatches_1d: len.saturating_sub((len * 85) / 100),
        gap_opens: 0,
        cigar: format!("{len}M"),
        tm_score: Some(0.85),
        tm_score_query: Some(0.85),
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.9),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    }
}

#[test]
fn emit_p3d_templates_aligns_m8_and_cif_full_polymer_and_subject_bijection() {
    type VaultSvc = VaultService<pvault_storage::backend::LocalMmapStorage>;

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d = build_colabfold_test_p3d(dir.path());
    let cid_of = |acc: &str| p3d.metadata().lookup_accession(acc).expect("cid").get();
    let cid_primary = cid_of("1ABC_A");
    let cid_conflict = cid_of("1ABC:A");
    // Hits on query:
    // 1. 1ABC_A (cid_primary, 200 aa, span_start=19) partial slice 50..=120
    // 2. 1ABC:A (cid_conflict) conflicting chain_id on same subject -> MUST be skipped in both .m8 and .cif!
    // 3. 2DEF_A, 3GHI_A, 4JKL_A (fill remaining 3 CIF slots -> 4 distinct templates admitted)
    // 4. 5MNO_A (5th distinct template -> .m8 only, no .cif)
    // 5. 1ABC_A (cid_primary) short 2-aa hit 10..=11 AND tail hit 150..=175 AFTER quota reached -> MUST still union into 1abc.cif!
    let hits = vec![
        make_cf_test_hit(cid_primary, "1ABC_A", 50, 120, 50, 120),
        make_cf_test_hit(cid_conflict, "1ABC:A", 1, 70, 1, 70),
        make_cf_test_hit(cid_of("2DEF_A"), "2DEF_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("3GHI_A"), "3GHI_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("4JKL_A"), "4JKL_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("5MNO_A"), "5MNO_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_primary, "1ABC_A", 10, 11, 10, 11),
        make_cf_test_hit(cid_primary, "1ABC_A", 150, 175, 150, 175),
    ];

    let mut m8_only = Vec::new();
    let mut st_only = ColabFoldTemplateBundleState::default();
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "101",
        &hits,
        ColabFoldTemplateMode::M8Only,
        &mut m8_only,
        &mut st_only,
    ));

    let mut m8_cif = Vec::new();
    let mut st_cif = ColabFoldTemplateBundleState::default();
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "101",
        &hits,
        ColabFoldTemplateMode::M8AndCif,
        &mut m8_cif,
        &mut st_cif,
    ));
    assert_eq!(
        m8_only, m8_cif,
        "pdb70.m8 must match identically across modes"
    );

    let m8_lines: Vec<&str> = std::str::from_utf8(&m8_cif)
        .expect("utf8")
        .lines()
        .collect();
    // 7 valid hits emitted (conflicting cid=1 on 1abc_A skipped!)
    assert_eq!(m8_lines.len(), 7);
    assert!(!m8_lines.iter().any(|l| l.contains("\t1\t70\t1\t70\t")));

    let cifs = coalesce_pending_cif_slices(&st_cif.pending_cif_slices);
    let cif_names: Vec<&str> = cifs.iter().map(|c| c.filename.as_str()).collect();
    assert_eq!(
        cif_names,
        vec!["1abc.cif", "2def.cif", "3ghi.cif", "4jkl.cif"]
    );

    let cif_1abc = std::str::from_utf8(&cifs[0].bytes).expect("utf8");
    assert!(
        cif_1abc.contains("1 200 TYR n\n"),
        "full 1..=200 _entity_poly_seq required"
    );
    // Check 2-residue segment 10..=11 (auth 29..=30), main segment 50..=120 (auth 69..=139), tail 150..=175 (auth 169..=194)
    assert!(cif_1abc.contains(" A 1 10 ? ") && cif_1abc.contains(" 29 LEU A CA 1\n"));
    assert!(cif_1abc.contains(" A 1 11 ? ") && cif_1abc.contains(" 30 MET A CA 1\n"));
    assert!(!cif_1abc.contains(" A 1 12 ? "));
    assert!(cif_1abc.contains(" A 1 50 ? ") && cif_1abc.contains(" 69 LEU A CA 1\n"));
    assert!(cif_1abc.contains(" A 1 120 ? ") && cif_1abc.contains(" 139 TYR A CA 1\n"));
    assert!(cif_1abc.contains(" A 1 150 ? ") && cif_1abc.contains(" 169 LEU A CA 1\n"));
    assert!(cif_1abc.contains(" A 1 175 ? ") && cif_1abc.contains(" 194 ARG A CA 1\n"));
}

#[test]
fn emit_p3d_templates_multimer_replays_deferred_rank5_hits_order_independently() {
    type VaultSvc = VaultService<pvault_storage::backend::LocalMmapStorage>;

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d = build_colabfold_test_p3d(dir.path());
    let cid_of = |acc: &str| p3d.metadata().lookup_accession(acc).expect("cid").get();
    let cid_1abc_a = cid_of("1ABC_A");
    let cid_1abc_b = cid_of("1ABC_B");

    // Query chain 101 fills all 4 CIF slots first, then emits Rank-5 & Rank-6 .m8 rows on 1ABC_A & 1ABC_B.
    let chain101_hits = vec![
        make_cf_test_hit(cid_of("2DEF_A"), "2DEF_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("3GHI_A"), "3GHI_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("4JKL_A"), "4JKL_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_of("5MNO_A"), "5MNO_A", 1, 60, 1, 60),
        make_cf_test_hit(cid_1abc_a, "1ABC_A", 50, 120, 50, 120),
        make_cf_test_hit(cid_1abc_b, "1ABC_B", 80, 110, 80, 110),
    ];
    // Query chain 102 admits 1abc at Rank 1 via 1ABC_B (1..=40) and 1ABC_A (10..=25).
    let chain102_hits = vec![
        make_cf_test_hit(cid_1abc_b, "1ABC_B", 1, 40, 1, 40),
        make_cf_test_hit(cid_1abc_a, "1ABC_A", 10, 25, 10, 25),
    ];

    // Order A: Chain 101 (deferred Rank-5/6 on 1abc) -> Chain 102 (admits 1abc at Rank 1)
    let mut m8_ab = Vec::new();
    let mut st_ab = ColabFoldTemplateBundleState::default();
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "101",
        &chain101_hits,
        ColabFoldTemplateMode::M8AndCif,
        &mut m8_ab,
        &mut st_ab,
    ));
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "102",
        &chain102_hits,
        ColabFoldTemplateMode::M8AndCif,
        &mut m8_ab,
        &mut st_ab,
    ));
    let cifs_ab = coalesce_pending_cif_slices(&st_ab.pending_cif_slices);
    let cif_1abc_ab = &cifs_ab
        .iter()
        .find(|c| c.filename == "1abc.cif")
        .expect("1abc.cif present")
        .bytes;

    // Order B: Chain 102 (admits 1abc first) -> Chain 101 (hits 1abc after 4 other templates)
    let mut m8_ba = Vec::new();
    let mut st_ba = ColabFoldTemplateBundleState::default();
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "102",
        &chain102_hits,
        ColabFoldTemplateMode::M8AndCif,
        &mut m8_ba,
        &mut st_ba,
    ));
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "101",
        &chain101_hits,
        ColabFoldTemplateMode::M8AndCif,
        &mut m8_ba,
        &mut st_ba,
    ));
    let cifs_ba = coalesce_pending_cif_slices(&st_ba.pending_cif_slices);
    let cif_1abc_ba = &cifs_ba
        .iter()
        .find(|c| c.filename == "1abc.cif")
        .expect("1abc.cif present")
        .bytes;

    assert_eq!(
        cif_1abc_ab, cif_1abc_ba,
        "1abc.cif must be byte-identical independent of query chain evaluation order"
    );
    let text = std::str::from_utf8(cif_1abc_ab).expect("utf8");
    // Verify Chain 101's deferred Rank-5/6 segments (1ABC_A 50..=120 auth 69..=139, 1ABC_B 80..=110) AND Chain 102's segments are all present!
    assert!(text.contains(" A 1 10 ? ") && text.contains(" 29 LEU A CA 1\n"));
    assert!(text.contains(" A 1 50 ? ") && text.contains(" 69 LEU A CA 1\n"));
    assert!(text.contains(" A 1 120 ? ") && text.contains(" 139 TYR A CA 1\n"));
    assert!(text.contains(" B 2 1 ? ") && text.contains(" 1 ALA B CA 1\n"));
    assert!(text.contains(" B 2 80 ? ") && text.contains(" 80 TYR B CA 1\n"));
}

fn build_1aps_test_chain_input(
    acc: &str,
    res: Vec<Residue>,
    phi_psi: (f32, f32),
    src: StructureSource,
) -> pvault_storage::p3d::format::P3dChainInput {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};

    let len = res.len();
    let angles = vec![(phi_psi.0, phi_psi.1, std::f32::consts::PI); len];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&res, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
    pvault_storage::p3d::format::P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: acc.to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, u16::try_from(len).expect("u16")).expect("span"),
        resolution: pvault_core::types::ExperimentalResolution::from_hundredths(170),
        source: src,
        col0_quality_q: 35,
        col1_worst_quality_q: 40,
        residues: res,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn projected_query_3di_seed_1aps_rejects_equal_length_decoy_and_emits_exact_m8() {
    use pvault_core::types::State3Di;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let dir = tempfile::tempdir().expect("tempdir");
    let core_97 = "SYEIKNVADGYADIKGVNTFDVVWGKVRGPAYFKLQPGDTVTVEADKIGPEAYQKLIKDGKVTFEVKPGSKFTIEAKDGPAAYKKLVKDGKVTFEVK";
    let q_98: Vec<Residue> = format!("M{core_97}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let decoy_98 = vec![Residue::W; 98];
    let mut crystal_97: Vec<Residue> = core_97.bytes().filter_map(Residue::from_ascii).collect();
    for idx in [10, 20, 30] {
        crystal_97[idx] = Residue::H;
    }

    let p3d_path = dir.path().join("seed_1aps.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    writer
        .add_chain(build_1aps_test_chain_input(
            "DECOY_98",
            decoy_98,
            (-1.1, -0.7),
            StructureSource::WwPdb,
        ))
        .expect("decoy");
    writer
        .add_chain(build_1aps_test_chain_input(
            "1APS_A",
            crystal_97,
            (-2.1, 2.3),
            StructureSource::WwPdb,
        ))
        .expect("1aps");
    writer.finish(&p3d_path).expect("finish");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open");

    let cid_decoy = p3d.resolve_matching_chain_ids_for_accession("DECOY_98", 1)[0];
    let cid_1aps = p3d.resolve_matching_chain_ids_for_accession("1APS_A", 1)[0];
    assert!(ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_decoy]).is_none());

    let seed_ab = ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_decoy, cid_1aps])
        .expect("1aps selected");
    let seed_ba = ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_1aps, cid_decoy])
        .expect("1aps selected");
    assert_eq!(seed_ab, seed_ba);
    assert_eq!(seed_ab.as_slice().len(), 98);
    assert_eq!(seed_ab.as_slice()[0], State3Di::Unknown);

    let hits = p3d.evaluate_direct_template_candidates_with_3di(
        &q_98,
        Some(seed_ab.as_slice()),
        &[cid_1aps],
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(
        (
            hits[0].query_span.start_1based(),
            hits[0].query_span.end_1based(),
            hits[0].target_span.start_1based(),
            hits[0].target_span.end_1based(),
            hits[0].aln_len,
            hits[0].matches_1d,
            hits[0].mismatches_1d,
            hits[0].gap_opens,
            hits[0].cigar.as_str(),
        ),
        (2, 98, 1, 97, 97, 94, 3, 0, "97M")
    );

    let mut m8_buf = Vec::new();
    let mut st = ColabFoldTemplateBundleState::default();
    assert!(
        VaultService::<pvault_storage::backend::LocalMmapStorage>::emit_p3d_templates_for_chain(
            &p3d,
            "101",
            &hits,
            ColabFoldTemplateMode::M8Only,
            &mut m8_buf,
            &mut st,
        )
    );
    let cols: Vec<&str> = std::str::from_utf8(&m8_buf)
        .expect("utf8")
        .trim()
        .split('\t')
        .collect();
    assert_eq!(
        [
            cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8],
            cols[9], cols[12]
        ],
        [
            "101", "1aps_A", "0.969", "97", "3", "0", "2", "98", "1", "97", "97M"
        ]
    );
}

fn parse_test_ustar_gz(tar_gz: &[u8]) -> Vec<(String, Vec<u8>)> {
    use flate2::read::GzDecoder;
    use std::io::Read;

    let mut dec = GzDecoder::new(tar_gz);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw).expect("gunzip");
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 512 <= raw.len() {
        let hdr = &raw[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = std::str::from_utf8(&hdr[..name_end]).unwrap().to_owned();
        let size_str = std::str::from_utf8(&hdr[124..135]).unwrap().trim();
        let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
        let data_start = pos + 512;
        let data = raw[data_start..data_start + size].to_vec();
        entries.push((name, data));
        pos = data_start + size.div_ceil(512) * 512;
    }
    entries
}

fn build_overhanging_multimer_test_service(
    dir: &std::path::Path,
) -> anyhow::Result<VaultService<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let vault_path = dir.join("cf_sim.pvault");
    let p3d = build_colabfold_test_p3d(dir);
    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF30001.1\n",
        "#=GS P10001/1-36 OS Homo sapiens (OX=9606)\n",
        "#=GS P20001/1-36 OS Escherichia coli (OX=562)\n",
        "P00001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKLDDD\n",
        "P10001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKVDDD\n",
        "P20001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKADDD\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF30002.1\n",
        "#=GS P10002/1-36 OS Homo sapiens (OX=9606)\n",
        "#=GS P20002/1-36 OS Escherichia coli (OX=562)\n",
        "Q00001/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWYEEE\n",
        "P10002/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWMEEE\n",
        "P20002/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWNEEE\n//\n",
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    Ok(VaultService::new(reader).with_structure_vault(Arc::new(p3d)))
}

fn assert_a3m_has_no_lowercase_overhangs(a3m_bytes: &[u8]) {
    assert!(!a3m_bytes.contains(&0));
    let text = std::str::from_utf8(a3m_bytes).expect("utf8");
    for line in text.lines() {
        if !line.starts_with('>') && !line.starts_with('#') {
            assert!(
                !line.bytes().any(|b| b.is_ascii_lowercase()),
                "Unaligned flanking overhangs must be clipped: {line}"
            );
        }
    }
}

#[test]
fn colabfold_tarball_batch_py_simulation_paired_only_and_zero_nul_in_standalone_bundles()
-> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let svc = build_overhanging_multimer_test_service(dir.path())?;
    let cap = NonZeroU32::new(100).unwrap();

    assert!(
        svc.synthesize_colabfold(
            ">101\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
            ColabFoldSearchMode::PairedOnly,
            cap,
            ParalogPairingStrategy::BestIdentity,
        )
        .is_err()
    );

    let colliding_q =
        ">102\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n>chainB\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    let pair_only = svc.synthesize_colabfold(
        colliding_q,
        ColabFoldSearchMode::PairedOnly,
        cap,
        ParalogPairingStrategy::BestIdentity,
    )?;
    assert!(pair_only.uniref_a3m.is_empty() && pair_only.pdb70_m8.is_empty());
    assert!(pair_only.template_cifs.is_empty());
    assert_a3m_has_no_lowercase_overhangs(pair_only.pair_a3m.as_ref().expect("pair_a3m"));
    let pair_tar_files: Vec<String> = parse_test_ustar_gz(&pair_only.tarball_gz)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(pair_tar_files, vec!["pair.a3m", "pair.sh"]);

    let full_bundle = svc.synthesize_colabfold(
        colliding_q,
        ColabFoldSearchMode::UnpairedAndPaired,
        cap,
        ParalogPairingStrategy::BestIdentity,
    )?;
    assert_a3m_has_no_lowercase_overhangs(&full_bundle.uniref_a3m);
    assert_a3m_has_no_lowercase_overhangs(full_bundle.pair_a3m.as_ref().expect("pair_a3m"));

    let tar_map: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&full_bundle.tarball_gz)
            .into_iter()
            .collect();
    for key in ["uniref.a3m", "pair.a3m"] {
        let raw = tar_map.get(key).expect("present");
        assert_eq!(raw.last(), Some(&0u8));
        let sections: Vec<&[u8]> = raw[..raw.len() - 1].split(|&b| b == 0).collect();
        assert_eq!(sections.len(), 2);
        assert!(
            std::str::from_utf8(sections[0])?.starts_with(">101\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n")
        );
        assert!(
            std::str::from_utf8(sections[1])?.starts_with(">102\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n")
        );
        if key == "pair.a3m" {
            for sec in &sections {
                let text = std::str::from_utf8(sec)?;
                let mut hdrs = text.lines().filter(|l| l.starts_with('>'));
                let query_hdr = hdrs.next().expect("query header");
                assert!(
                    !query_hdr.contains("OX="),
                    "query header must not carry OX=: {query_hdr}"
                );
                let paired_hdrs: Vec<&str> = hdrs.collect();
                assert!(
                    !paired_hdrs.is_empty(),
                    "expected paired rows in tar pair.a3m"
                );
                for h in paired_hdrs {
                    if h == ">dummy" {
                        assert!(!h.contains("OX="));
                    } else {
                        assert!(
                            h.contains(" OX="),
                            "real paired tar pair.a3m header must carry UniProtKB OX=<tax_id>: {h}"
                        );
                    }
                }
            }
        }
    }
    let m8_qids: HashSet<&str> = std::str::from_utf8(tar_map.get("pdb70.m8").expect("m8"))?
        .lines()
        .filter_map(|l| l.split('\t').next())
        .collect();
    assert!(m8_qids.is_subset(&HashSet::from(["101", "102"])));
    Ok(())
}

#[test]
fn test_spoofed_header_accession_rejected_while_homologous_header_admitted() {
    use super::template_resolver::UniqueSeqCandidateBuffer;
    use super::templates::extend_verified_header_accession_candidates;
    use pvault_core::types::StructureSource;
    use pvault_storage::p3d::{P3dSourceFilter, StructureVaultReader, StructureVaultWriter};

    let q_98_str = concat!(
        "MSTAQSLKSVDYEVFGRVQGVCFRMYTEDEARKIGVVGWVKNTSKGTVTGQVQGPEDKVN",
        "SMKSWLSKVGSPSSRIDRTNFSNEKTISKLEYSNFSIR"
    );
    let decoy_98_str = concat!(
        "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
        "YYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYY"
    );
    let q_98: Vec<Residue> = q_98_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let crystal_97: Vec<Residue> = q_98[1..].to_vec();
    let decoy_98: Vec<Residue> = decoy_98_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("spoof_header.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    writer
        .add_chain(build_1aps_test_chain_input(
            "P61626",
            decoy_98,
            (-1.1, -0.7),
            StructureSource::WwPdb,
        ))
        .expect("decoy");
    writer
        .add_chain(build_1aps_test_chain_input(
            "1APS_A",
            crystal_97,
            (-2.1, 2.3),
            StructureSource::WwPdb,
        ))
        .expect("1aps");
    writer.finish(&p3d_path).expect("finish");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open");
    let p3d_view = p3d.index_view();
    let soa = p3d_view.soa_3d();

    // 1. Spoofed FASTA header `P61626` carrying `q_98` sequence MUST be rejected!
    let mut spoof_buf = UniqueSeqCandidateBuffer::new(
        p3d_view.chains(),
        Some(&soa),
        P3dSourceFilter::AllSources,
        8,
    );
    extend_verified_header_accession_candidates(
        &p3d,
        &q_98,
        8,
        p3d.resolve_matching_chain_ids_for_accession("P61626", 1),
        &mut spoof_buf,
    );
    assert!(
        spoof_buf.finalize(8).is_empty(),
        "Spoofed header accession P61626 must not admit unrelated decoy chain"
    );

    // 2. Homologous FASTA header `1APS_A` carrying `q_98` sequence MUST still be admitted!
    let mut legit_buf = UniqueSeqCandidateBuffer::new(
        p3d_view.chains(),
        Some(&soa),
        P3dSourceFilter::AllSources,
        8,
    );
    extend_verified_header_accession_candidates(
        &p3d,
        &q_98,
        8,
        p3d.resolve_matching_chain_ids_for_accession("1APS_A", 1),
        &mut legit_buf,
    );
    let admitted = legit_buf.finalize(8);
    assert_eq!(admitted.len(), 1);
    assert_eq!(
        admitted[0],
        p3d.resolve_matching_chain_ids_for_accession("1APS_A", 1)[0]
    );
}

#[test]
fn passes_template_hit_gate_enforces_kabsch_tm_lddt_multidomain_peptide_and_unverified_rules() {
    let mut base = make_cf_test_hit(1, "1GGR_A", 1, 80, 1, 80);
    base.span_len = 85;
    base.aln_len = 80;
    base.cov_query = 94;
    base.cov_target = 94;
    base.bit_score = 48.0;
    base.e_value = 1e-6;

    // 1. Kabsch-verified <20% id false fold (1GGR vs dUTPase collision) -> REJECTED.
    let mut false_fold = base.clone();
    false_fold.pct_id_1d = 12;
    false_fold.pct_id_3di = 30;
    false_fold.tm_score = Some(0.22);
    false_fold.lddt = Some(0.28);
    false_fold.superposed_rmsd_angstroms = Some(7.8);
    assert!(
        !passes_template_hit_gate(&false_fold),
        "Kabsch-verified <20% id false fold (TM=0.22, lDDT=0.28, RMSD=7.8) must be rejected"
    );

    // 2. Kabsch-verified <20% id true remote fold (TM >= 0.45) -> ADMITTED.
    let mut remote_true = false_fold.clone();
    remote_true.tm_score = Some(0.52);
    remote_true.superposed_rmsd_angstroms = Some(2.4);
    assert!(
        passes_template_hit_gate(&remote_true),
        "Kabsch-verified <20% id true remote fold (TM=0.52) must be admitted"
    );

    // 3. Kabsch-verified larger multi-domain target (L_target=300 > L_query=100, TM_T=0.31, lDDT=0.85, RMSD=1.2) -> ADMITTED.
    let mut larger_multidomain = base.clone();
    larger_multidomain.span_len = 300;
    larger_multidomain.aln_len = 100;
    larger_multidomain.cov_query = 100;
    larger_multidomain.cov_target = 33;
    larger_multidomain.pct_id_1d = 18;
    larger_multidomain.tm_score = Some(0.31);
    larger_multidomain.lddt = Some(0.85);
    larger_multidomain.superposed_rmsd_angstroms = Some(1.2);
    assert!(
        passes_template_hit_gate(&larger_multidomain),
        "True domain inside larger 300-aa multi-domain target (lDDT=0.85, RMSD=1.2) must be admitted"
    );

    // 4. Multi-domain x multi-domain shared rigid domain (L_q=250, L_t=250, aln=100, TM_T=0.27, lDDT=0.25):
    //    admitted at RMSD=1.5A (TM_aligned = 0.675 >= 0.45), rejected at RMSD=7.8A.
    let mut md_x_md = base.clone();
    md_x_md.span_len = 250;
    md_x_md.aln_len = 100;
    md_x_md.cov_query = 40;
    md_x_md.cov_target = 40;
    md_x_md.pct_id_1d = 32;
    md_x_md.bit_score = 60.0;
    md_x_md.tm_score = Some(0.27);
    md_x_md.lddt = Some(0.25);
    md_x_md.superposed_rmsd_angstroms = Some(1.5);
    assert!(
        passes_template_hit_gate(&md_x_md),
        "Multi-domain x multi-domain rigid shared domain (RMSD=1.5A, TM_aligned=0.675) must be admitted"
    );
    let mut md_x_md_bad = md_x_md.clone();
    md_x_md_bad.superposed_rmsd_angstroms = Some(7.8);
    assert!(
        !passes_template_hit_gate(&md_x_md_bad),
        "Multi-domain x multi-domain non-superposing hit (RMSD=7.8A) must be rejected"
    );

    // 5. Short 18-aa high-identity peptide exemption (TM=0.15, RMSD=1.2A, 88% id, 100% cov) -> ADMITTED.
    let mut peptide = base.clone();
    peptide.span_len = 18;
    peptide.aln_len = 18;
    peptide.cov_query = 100;
    peptide.cov_target = 100;
    peptide.pct_id_1d = 88;
    peptide.bit_score = 32.0;
    peptide.tm_score = Some(0.15);
    peptide.lddt = Some(0.40);
    peptide.superposed_rmsd_angstroms = Some(1.2);
    assert!(
        passes_template_hit_gate(&peptide),
        "Short 18-aa high-identity peptide must survive 3D fold gate"
    );

    // 6. Unverified (<15% id, superposed_rmsd_angstroms = None) MUST be rejected even when cov_target >= 70.
    let mut unverified_backdoor = base;
    unverified_backdoor.span_len = 60;
    unverified_backdoor.aln_len = 50;
    unverified_backdoor.cov_query = 40;
    unverified_backdoor.cov_target = 83;
    unverified_backdoor.pct_id_1d = 12;
    unverified_backdoor.pct_id_3di = 22;
    unverified_backdoor.bit_score = 45.0;
    unverified_backdoor.e_value = 1e-2;
    unverified_backdoor.tm_score = None;
    unverified_backdoor.superposed_rmsd_angstroms = None;
    unverified_backdoor.lddt = None;
    unverified_backdoor.fold_similarity_class = None;
    assert!(
        !passes_template_hit_gate(&unverified_backdoor),
        "Unverified <15% id hit must not bypass gate via meets_local_domain cov_target>=70"
    );
}

#[test]
fn template_hit_gate_indel_invariant_q_len_est_and_monotonic_short_query_bounds() {
    use super::templates::estimate_template_query_len;

    // 1. Indel-invariant `q_len_est` on 65-aa `2M13_A` gapped collision (`aln_len=61`, `matches=10`,
    //    `mismatches=38`, `cov_query=73` -> ungapped pairs = 48 -> `q_len_est = 66 < 80`).
    let mut gapped_2m13 = make_cf_test_hit(1, "8IEJ_A", 1, 48, 1, 61);
    gapped_2m13.span_len = 65;
    gapped_2m13.aln_len = 61;
    gapped_2m13.matches_1d = 10;
    gapped_2m13.mismatches_1d = 38;
    gapped_2m13.cov_query = 73;
    gapped_2m13.cov_target = 73;
    gapped_2m13.pct_id_1d = 21;
    gapped_2m13.pct_id_3di = 36;
    gapped_2m13.bit_score = 42.0;
    gapped_2m13.e_value = 1e-5;
    gapped_2m13.tm_score = Some(0.42);
    gapped_2m13.lddt = Some(0.48);
    gapped_2m13.superposed_rmsd_angstroms = Some(3.9);
    assert_eq!(estimate_template_query_len(&gapped_2m13), 66);
    assert!(
        !passes_template_hit_gate(&gapped_2m13),
        "Short 65-aa gapped 21%-ID false fold (TM=0.42) must be rejected once q_len_est is indel-invariant"
    );

    // 2. `2EHB_D` rank-10 regression (`pct_id_1d = 5% < 10%`, larger target `lddt = 0.52`, `TM = 0.34`).
    let mut ehb_fp = make_cf_test_hit(2, "2LAF_A", 1, 90, 1, 90);
    ehb_fp.span_len = 280;
    ehb_fp.aln_len = 90;
    ehb_fp.matches_1d = 5;
    ehb_fp.mismatches_1d = 85;
    ehb_fp.cov_query = 90;
    ehb_fp.cov_target = 32;
    ehb_fp.pct_id_1d = 5;
    ehb_fp.pct_id_3di = 32;
    ehb_fp.bit_score = 48.0;
    ehb_fp.e_value = 1e-5;
    ehb_fp.tm_score = Some(0.34);
    ehb_fp.lddt = Some(0.52);
    ehb_fp.superposed_rmsd_angstroms = Some(3.8);
    assert!(
        !passes_template_hit_gate(&ehb_fp),
        "<10% 1D identity hit must require TM >= 0.50 unconditionally without larger-target lDDT bypass"
    );

    // 3. Monotonicity across verified-3D gate (`q_len_est` 79 -> 80 and `pct_id_1d` ascending)
    //    for BOTH same-length and larger-target wwPDB chains.
    for span_len in [65u16, 250u16] {
        for &tm in &[0.30f32, 0.36, 0.44, 0.46, 0.51] {
            for &lddt in &[0.40f32, 0.48, 0.52, 0.58] {
                for &rmsd in &[3.2f32, 3.8, 4.3, 4.8, 5.5] {
                    let eval_verified = |q_len: u16, pct_id: u8| {
                        let mut h = make_cf_test_hit(3, "1TST_A", 1, q_len, 1, q_len);
                        h.span_len = span_len;
                        h.aln_len = u32::from(q_len);
                        h.matches_1d = (q_len * u16::from(pct_id)) / 100;
                        h.mismatches_1d = q_len.saturating_sub(h.matches_1d);
                        h.cov_query = 100;
                        h.cov_target = u8::try_from(
                            (usize::from(q_len) * 100 / usize::from(span_len.max(1))).min(100),
                        )
                        .unwrap_or(100);
                        h.pct_id_1d = pct_id;
                        h.pct_id_3di = 35;
                        h.bit_score = 60.0;
                        h.e_value = 1e-6;
                        h.tm_score = Some(tm);
                        h.lddt = Some(lddt);
                        h.superposed_rmsd_angstroms = Some(rmsd);
                        passes_template_hit_gate(&h)
                    };
                    let id_grid = [5u8, 9, 10, 15, 19, 20, 22, 24, 25, 30];
                    for &pct_id in &id_grid {
                        let admit_79 = eval_verified(79, pct_id);
                        let admit_80 = eval_verified(80, pct_id);
                        assert!(
                            !admit_79 || admit_80,
                            "verified gate must be monotone across q_len 79->80 (span={span_len}, id={pct_id}, tm={tm}, lddt={lddt}, rmsd={rmsd})"
                        );
                    }
                    for q_len in [65u16, 79, 80, 120] {
                        for pair in id_grid.windows(2) {
                            let a_lo = eval_verified(q_len, pair[0]);
                            let a_hi = eval_verified(q_len, pair[1]);
                            assert!(
                                !a_lo || a_hi,
                                "verified gate must be monotone across pct_id {}->{} (q_len={q_len}, span={span_len}, tm={tm}, lddt={lddt}, rmsd={rmsd})",
                                pair[0],
                                pair[1]
                            );
                        }
                    }
                }
            }
        }
    }

    // 4. Unverified-gate monotonicity (`admit(79) => admit(80)`) & fail-closed non-finite/negative E-values.
}

#[test]
fn template_hit_gate_unverified_monotonicity_and_invalid_evalue_fail_closed() {
    for &aln_len in &[39u32, 40, 47, 48, 50, 60] {
        for &pct_id in &[8u8, 10, 14, 15, 24, 25] {
            for &pct_3di in &[30u8, 35, 40] {
                for &ev in &[1e-7f64, 1e-4, 1e-2] {
                    let eval_unverified = |q_len: u16| {
                        let mut h = make_cf_test_hit(4, "1UNV_A", 1, q_len, 1, q_len);
                        let pairs = u16::try_from(aln_len).unwrap_or(q_len).min(q_len);
                        h.span_len = q_len;
                        h.aln_len = aln_len;
                        h.matches_1d = (pairs * u16::from(pct_id)) / 100;
                        h.mismatches_1d = pairs.saturating_sub(h.matches_1d);
                        h.cov_query =
                            u8::try_from((usize::from(pairs) * 100 / usize::from(q_len)).min(100))
                                .unwrap_or(100);
                        h.cov_target = h.cov_query;
                        h.pct_id_1d = pct_id;
                        h.pct_id_3di = pct_3di;
                        h.bit_score = 60.0;
                        h.e_value = ev;
                        h.superposed_rmsd_angstroms = None;
                        h.lddt = None;
                        passes_template_hit_gate(&h)
                    };
                    let a79 = eval_unverified(79);
                    let a80 = eval_unverified(80);
                    assert!(
                        !a79 || a80,
                        "unverified gate must be monotone across q_len 79->80 (aln={aln_len}, id={pct_id}, 3di={pct_3di}, ev={ev})"
                    );
                }
            }
        }
    }

    for bad_ev in [f64::NEG_INFINITY, f64::NAN, -1.0] {
        let mut h = make_cf_test_hit(5, "1BAD_A", 1, 70, 1, 70);
        h.span_len = 70;
        h.aln_len = 60;
        h.matches_1d = 8;
        h.mismatches_1d = 52;
        h.cov_query = 85;
        h.cov_target = 85;
        h.pct_id_1d = 12;
        h.pct_id_3di = 50;
        h.bit_score = 60.0;
        h.e_value = bad_ev;
        h.superposed_rmsd_angstroms = None;
        h.lddt = None;
        assert!(
            !passes_template_hit_gate(&h),
            "unverified gate must fail closed on invalid e_value={bad_ev}"
        );
    }
}

#[test]
fn projected_query_3di_seed_compacted_atoms_verify_kabsch_and_exclude_unmodeled_none() {
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let dir = tempfile::tempdir().expect("tempdir");
    let core_97 = "SYEIKNVADGYADIKGVNTFDVVWGKVRGPAYFKLQPGDTVTVEADKIGPEAYQKLIKDGKVTFEVKPGSKFTIEAKDGPAAYKKLVKDGKVTFEVK";
    // Query has an unmodeled leading Met at index 0 -> query_to_dense[0] == None, 97 modeled residues.
    let q_98: Vec<Residue> = format!("M{core_97}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let crystal_97: Vec<Residue> = core_97.bytes().filter_map(Residue::from_ascii).collect();
    let mut decoy_res = crystal_97.clone();
    for i in (0..decoy_res.len()).step_by(2) {
        decoy_res[i] = Residue::W;
    }

    let p3d_path = dir.path().join("compacted_kabsch.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    // Same fold (beta-sheet phi/psi) as seed
    writer
        .add_chain(build_1aps_test_chain_input(
            "1APS_A",
            crystal_97,
            (-2.1, 2.3),
            StructureSource::WwPdb,
        ))
        .expect("1aps");
    // Orthogonal fold (alpha-helix phi/psi) decoy
    writer
        .add_chain(build_1aps_test_chain_input(
            "9DEC_A",
            decoy_res,
            (-1.05, -0.78),
            StructureSource::WwPdb,
        ))
        .expect("decoy");
    writer.finish(&p3d_path).expect("finish");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open");

    let cid_1aps = p3d.resolve_matching_chain_ids_for_accession("1APS_A", 1)[0];
    let cid_decoy = p3d.resolve_matching_chain_ids_for_accession("9DEC_A", 1)[0];
    let seed =
        ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_1aps]).expect("1aps seed selected");
    let compacted = seed
        .projected_atoms()
        .expect("compacted projected atoms populated once");
    assert_eq!(compacted.query_to_dense.len(), 98);
    assert!(compacted.query_to_dense[0].is_none());
    assert_eq!(compacted.dense_atoms.len(), 97);

    let hits = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
        &q_98,
        Some(seed.as_slice()),
        Some(compacted),
        &[cid_1aps, cid_decoy],
    );
    let self_hit = hits
        .iter()
        .find(|h| h.chain_id == cid_1aps.get())
        .expect("1APS_A hit");
    assert!(
        self_hit.superposed_rmsd_angstroms.is_some_and(|r| r < 0.05),
        "Kabsch RMSD on exact seed fold must be ~0A, got {:?}",
        self_hit.superposed_rmsd_angstroms
    );
    assert!(
        self_hit.tm_score.is_some_and(|tm| tm >= 0.99) && self_hit.lddt.is_some_and(|l| l >= 0.99),
        "Compacted lDDT must exclude None residue 0 and score >= 0.99 (got tm={:?}, lddt={:?})",
        self_hit.tm_score,
        self_hit.lddt
    );
}

fn verify_local_cigar_bijection(cigar: &str, q_start: u16, q_end: u16, t_start: u16, t_end: u16) {
    assert!(!cigar.is_empty(), "CIGAR must be non-empty");
    let mut q_consumed = 0u32;
    let mut t_consumed = 0u32;
    let mut num = 0u32;
    for b in cigar.bytes() {
        if b.is_ascii_digit() {
            num = num * 10 + u32::from(b - b'0');
        } else {
            assert!(num > 0, "Zero-length CIGAR op in {cigar}");
            match b {
                b'M' => {
                    q_consumed += num;
                    t_consumed += num;
                }
                b'I' => q_consumed += num,
                b'D' => t_consumed += num,
                other => panic!("Unexpected CIGAR op {} in {cigar}", char::from(other)),
            }
            num = 0;
        }
    }
    assert_eq!(num, 0, "Trailing digits in CIGAR {cigar}");
    assert_eq!(q_consumed, u32::from(q_end - q_start + 1));
    assert_eq!(t_consumed, u32::from(t_end - t_start + 1));
}

fn rm146_conservative_alt(r: Residue) -> Residue {
    match r {
        Residue::M => Residue::L,
        Residue::K => Residue::R,
        Residue::V | Residue::L => Residue::I,
        Residue::I => Residue::V,
        Residue::F | Residue::H => Residue::Y,
        Residue::A | Residue::T => Residue::S,
        Residue::D => Residue::E,
        Residue::E => Residue::D,
        Residue::Q => Residue::N,
        Residue::N => Residue::Q,
        Residue::R => Residue::K,
        Residue::Y | Residue::W => Residue::F,
        Residue::S => Residue::T,
        Residue::P => Residue::G,
        _ => Residue::A,
    }
}

fn build_rm146_query_remote_and_pssm() -> (
    Vec<Residue>,
    Vec<Residue>,
    pvault_core::search::QueryPssmProfile,
) {
    use pvault_core::search::{PssmSeedCentroid, QueryPssmProfile, align_query_to_centroid};

    let query_str = concat!(
        "MKVLIFAGDEQNRHYWSTCPMKVLIFAGDEQNRHYWSTCPKIVLFAWDEQNRHYASTCPMKVLI",
        "FAGDEQNRHYWSTCPKVLIFAGDEQNRHYWST"
    );
    let query: Vec<Residue> = query_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    assert_eq!(query.len(), 96);

    let mut remote_homolog = query.clone();
    for (idx, slot) in remote_homolog.iter_mut().enumerate() {
        if idx % 3 != 0 {
            *slot = rm146_conservative_alt(*slot);
        }
    }
    let exact_id = query
        .iter()
        .zip(&remote_homolog)
        .filter(|(a, b)| a == b)
        .count();
    assert!((30..=40).contains(&(exact_id * 100 / query.len())));

    let seed_seqs: Vec<Vec<Residue>> = (0..12usize)
        .map(|s| {
            query
                .iter()
                .enumerate()
                .map(|(idx, &r)| {
                    if (idx + s) % 2 == 0 {
                        remote_homolog[idx]
                    } else {
                        r
                    }
                })
                .collect()
        })
        .collect();
    let seed_alns: Vec<_> = seed_seqs
        .iter()
        .map(|s| align_query_to_centroid(&query, s))
        .collect();
    let seeds: Vec<PssmSeedCentroid<'_>> = seed_seqs
        .iter()
        .zip(&seed_alns)
        .map(|(s, a)| PssmSeedCentroid {
            residues: s,
            query_to_centroid: &a.query_to_centroid,
            pct_id_aligned: a.pct_id_aligned,
            member_count: 32,
        })
        .collect();
    let pssm = QueryPssmProfile::from_seed_centroids(&query, &seeds);
    (query, remote_homolog, pssm)
}

#[test]
fn rm146_pssm_p1d_rescues_remote_pdb_template_mode2_and_enforces_experimental_dedup() {
    use crate::reader::pssm_p1d_templates::{
        PssmP1dSearchConfig, PssmP1dTemplateSearchSpec, passes_pssm_sequence_only_template_gate,
    };
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let (query, remote_homolog, pssm) = build_rm146_query_remote_and_pssm();
    let homopolymer_decoy = vec![Residue::A; 96];
    let unrelated_decoy: Vec<Residue> = (0..96).map(|i| Residue::ALL[(i * 13 + 7) % 20]).collect();

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("rm146_mode2.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, seq, angles, src) in [
        (
            "2REM_A",
            remote_homolog.clone(),
            (-2.1, 2.3),
            StructureSource::WwPdb,
        ),
        (
            "2REM_B",
            remote_homolog,
            (-2.1, 2.3),
            StructureSource::WwPdb,
        ),
        (
            "P99999",
            query.clone(),
            (-2.1, 2.3),
            StructureSource::AfdbSwissProt,
        ),
        (
            "9HMP_A",
            homopolymer_decoy,
            (-1.05, -0.78),
            StructureSource::WwPdb,
        ),
        (
            "9DEC_A",
            unrelated_decoy,
            (-1.05, -0.78),
            StructureSource::WwPdb,
        ),
    ] {
        writer
            .add_chain(build_1aps_test_chain_input(acc, seq, angles, src))
            .expect(acc);
    }
    writer.finish(&p3d_path).expect("finish mode2 p3d");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open mode2 p3d");

    let spec = PssmP1dTemplateSearchSpec {
        query_residues: &query,
        query_pssm: &pssm,
        extra_stage0_cids: &[],
        source_filter: P3dSourceFilter::ExperimentalOnly,
        config: PssmP1dSearchConfig::DEFAULT,
    };
    let pssm_cands = p3d.search_pssm_p1d_template_candidates(&spec);
    assert_eq!(pssm_cands.len(), 1);
    let cid_afdb = p3d.resolve_matching_chain_ids_for_accession("P99999", 1)[0];
    assert_ne!(pssm_cands[0].chain_id, cid_afdb);

    let mode2_hits = p3d.materialize_pssm_template_hits(&pssm_cands, None);
    assert_eq!(mode2_hits.len(), 1);
    let m2_hit = &mode2_hits[0];
    assert!(m2_hit.accession.starts_with("2REM"));
    assert!(passes_pssm_sequence_only_template_gate(m2_hit));
    assert!(m2_hit.superposed_rmsd_angstroms.is_none());
    verify_local_cigar_bijection(
        &m2_hit.cigar,
        m2_hit.query_span.start_1based(),
        m2_hit.query_span.end_1based(),
        m2_hit.target_span.start_1based(),
        m2_hit.target_span.end_1based(),
    );
}

#[test]
fn rm146_pssm_p1d_mode1_kabsch_verifies_same_fold_rejects_wrong_fold_and_guards_edges() {
    use crate::reader::pssm_p1d_templates::{PssmP1dSearchConfig, PssmP1dTemplateSearchSpec};
    use pvault_core::search::QueryPssmProfile;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let (query, remote_homolog, pssm) = build_rm146_query_remote_and_pssm();
    let mut wrong_fold_seq = remote_homolog.clone();
    wrong_fold_seq[0] = Residue::W;

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("rm146_mode1.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, seq, angles) in [
        ("1SED_A", query.clone(), (-2.1, 2.3)),
        ("2REM_A", remote_homolog, (-2.1, 2.3)),
        ("9WRG_A", wrong_fold_seq, (-1.05, -0.78)),
    ] {
        writer
            .add_chain(build_1aps_test_chain_input(
                acc,
                seq,
                angles,
                StructureSource::WwPdb,
            ))
            .expect(acc);
    }
    writer.finish(&p3d_path).expect("finish mode1 p3d");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open mode1 p3d");

    let spec = PssmP1dTemplateSearchSpec {
        query_residues: &query,
        query_pssm: &pssm,
        extra_stage0_cids: &[],
        source_filter: P3dSourceFilter::ExperimentalOnly,
        config: PssmP1dSearchConfig::DEFAULT,
    };
    let cid_seed = p3d.resolve_matching_chain_ids_for_accession("1SED_A", 1)[0];
    let seed = ProjectedQuery3DiSeed::select_best(&p3d, &query, [cid_seed]).expect("seed");
    let m1_cands = p3d.search_pssm_p1d_template_candidates(&spec);
    let m1_hits = p3d.materialize_pssm_template_hits(&m1_cands, seed.projected_atoms());
    assert!(m1_hits.iter().any(|h| h.accession == "2REM_A"
        && h.superposed_rmsd_angstroms.is_some_and(|r| r < 0.5)
        && h.tm_score.is_some_and(|tm| tm >= 0.90)));
    assert!(!m1_hits.iter().any(|h| h.accession == "9WRG_A"));

    let short_pssm = QueryPssmProfile::from_query_blosum62_prior(&query[..4]);
    let short_spec = PssmP1dTemplateSearchSpec {
        query_residues: &query[..4],
        query_pssm: &short_pssm,
        ..spec
    };
    assert!(
        p3d.search_pssm_p1d_template_candidates(&short_spec)
            .is_empty()
    );

    let mismatch_spec = PssmP1dTemplateSearchSpec {
        query_residues: &query[..50],
        ..spec
    };
    assert!(
        p3d.search_pssm_p1d_template_candidates(&mismatch_spec)
            .is_empty()
    );

    let nan_e_spec = PssmP1dTemplateSearchSpec {
        config: PssmP1dSearchConfig {
            e_value_ceiling: f64::NAN,
            ..PssmP1dSearchConfig::DEFAULT
        },
        ..spec
    };
    assert!(
        p3d.search_pssm_p1d_template_candidates(&nan_e_spec)
            .is_empty()
    );
    assert_eq!(
        PssmP1dSearchConfig::for_chain_mode(false).chains_per_protein_cap,
        1
    );
    assert_eq!(
        PssmP1dSearchConfig::for_chain_mode(true).chains_per_protein_cap,
        3
    );
}

fn make_rm146_dedup_hit(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    acc: &str,
    pct_id: u8,
    score: i32,
) -> P3dStructuralSearchHitDto {
    use pvault_core::types::{Construct, ModelAtom, Span1};

    let cid = p3d.resolve_matching_chain_ids_for_accession(acc, 1)[0];
    P3dStructuralSearchHitDto {
        chain_id: cid.get(),
        accession: acc.to_owned(),
        secondary_accession: Some(format!("P{score}")),
        description: String::new(),
        tax_id: None,
        span_len: 96,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(2.0),
        source: "WwPdb".to_owned(),
        license: "CC0".to_owned(),
        alignment_score: score,
        bit_score: 80.0,
        e_value: 1e-10,
        pct_id_1d: pct_id,
        pct_id_3di: 50,
        cov_query: 100,
        cov_target: 100,
        query_span: Span1::<Construct>::from_raw_1based(1, 96).expect("qspan"),
        target_span: Span1::<ModelAtom>::from_raw_1based(1, 96).expect("tspan"),
        aln_len: 96,
        matches_1d: u16::from(pct_id),
        mismatches_1d: u16::from(96u8.saturating_sub(pct_id)),
        gap_opens: 0,
        cigar: "96M".to_owned(),
        tm_score: Some(0.90),
        tm_score_query: Some(0.90),
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.90),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    }
}

#[test]
fn rm146_query_time_pdb70_dedup_prioritizes_diverse_siblings_and_preserves_multimers() {
    use super::templates::TemplateDedupPolicy;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let base_seq: Vec<Residue> = concat!(
        "MKVLIFAGDEQNRHYWSTCPMKVLIFAGDEQNRHYWSTCPKIVLFAWDEQNRHYASTCPMKVLI",
        "FAGDEQNRHYWSTCPKVLIFAGDEQNRHYWST"
    )
    .bytes()
    .map(|b| Residue::from_ascii(b).expect("aa"))
    .collect();
    let mut ortholog_85 = base_seq.clone();
    for i in (0..ortholog_85.len()).step_by(7) {
        ortholog_85[i] = Residue::ALL[(ortholog_85[i].as_usize() + 3) % 20];
    }
    let mut remote_45 = base_seq.clone();
    for (i, slot) in remote_45.iter_mut().enumerate() {
        if i % 2 == 1 {
            *slot = Residue::ALL[(slot.as_usize() + 5) % 20];
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("rm146_pdb70_dedup.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, seq) in [
        ("1AAA_A", base_seq),
        ("2BBB_A", ortholog_85),
        ("3CCC_A", remote_45),
    ] {
        writer
            .add_chain(build_1aps_test_chain_input(
                acc,
                seq,
                (-2.1, 2.3),
                StructureSource::WwPdb,
            ))
            .expect(acc);
    }
    writer.finish(&p3d_path).expect("finish");
    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open");
    let view = p3d.index_view();

    let ranked = vec![
        make_rm146_dedup_hit(&p3d, "1AAA_A", 88, 300),
        make_rm146_dedup_hit(&p3d, "2BBB_A", 85, 290),
        make_rm146_dedup_hit(&p3d, "3CCC_A", 45, 200),
    ];

    let mono_top2 =
        VaultService::<pvault_storage::backend::LocalMmapStorage>::dedup_template_hits_by_sequence(
            Some(&p3d),
            view.chains(),
            ranked.clone(),
            TemplateDedupPolicy::for_colabfold_chain(2, false),
        );
    assert_eq!(
        mono_top2
            .iter()
            .map(|h| h.accession.as_str())
            .collect::<Vec<_>>(),
        vec!["1AAA_A", "3CCC_A"]
    );

    let mono_top3 =
        VaultService::<pvault_storage::backend::LocalMmapStorage>::dedup_template_hits_by_sequence(
            Some(&p3d),
            view.chains(),
            ranked.clone(),
            TemplateDedupPolicy::for_colabfold_chain(3, false),
        );
    assert_eq!(
        mono_top3
            .iter()
            .map(|h| h.accession.as_str())
            .collect::<Vec<_>>(),
        vec!["1AAA_A", "3CCC_A", "2BBB_A"]
    );

    let multi_top2 =
        VaultService::<pvault_storage::backend::LocalMmapStorage>::dedup_template_hits_by_sequence(
            Some(&p3d),
            view.chains(),
            ranked,
            TemplateDedupPolicy::for_colabfold_chain(2, true),
        );
    assert_eq!(
        multi_top2
            .iter()
            .map(|h| h.accession.as_str())
            .collect::<Vec<_>>(),
        vec!["1AAA_A", "2BBB_A"]
    );
}

fn make_cf_test_opts(
    mode: ColabFoldSearchMode,
    env_mode: crate::colabfold::ColabFoldEnvMode,
    template_mode: ColabFoldTemplateMode,
    filter_mode: crate::colabfold::ColabFoldFilterMode,
) -> ColabFoldSynthesisOptions {
    ColabFoldSynthesisOptions {
        mode,
        env_mode,
        template_mode,
        max_seqs: NonZeroU32::new(100).expect("100"),
        pairing_strategy: crate::colabfold::ParalogPairingStrategy::BestIdentity,
        pair_coverage: crate::colabfold::MultimerPairCoverage::default(),
        filter_mode,
        subsampling: super::MsaSubsamplingMode::default(),
        pass_mode: pvault_core::search::HomologSearchPassMode::default(),
        template_seed_policy: super::TemplateSeedPolicy::AllowProjected3DiSeed,
    }
}

#[test]
fn colabfold_env_stub_msa_sh_clean_pdb70_m8_and_integer_bit_score() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let dir = tempfile::tempdir()?;
    let vpath = dir.path().join("no_p3d.pvault");
    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF30001.1\n",
        "P00001/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF30002.1\n",
        "Q00001/1-30 MNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n",
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vpath)?;
    let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath)?)?);
    let svc_no_p3d = VaultService::new(std::sync::Arc::clone(&reader));
    let fasta = ">0\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n>1\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";

    // 1. mode=env with empty env_vaults emits NUL-framed query-only bfd.mgnify30.metaeuk30.smag30.a3m,
    //    msa.sh (never alis_2302.sh), and 0-byte pdb70.m8 (zero fake cluster_*_seq_* fallback).
    let opts = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedOnly,
        crate::colabfold::ColabFoldEnvMode::IncludeEnvDb,
        ColabFoldTemplateMode::M8Only,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let res = svc_no_p3d.synthesize_colabfold_with_options(fasta, opts)?;
    assert_eq!(
        res.env_db_status,
        crate::colabfold::ColabFoldEnvDbStatus::UnmountedDegraded
    );
    assert!(
        res.pdb70_m8.is_empty(),
        "absent-p3d pdb70.m8 must be empty (zero fake cluster_*_seq_* fallback)"
    );

    let tar_map: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&res.tarball_gz).into_iter().collect();
    let msa_sh = std::str::from_utf8(tar_map.get("msa.sh").expect("tarball must emit msa.sh"))?;
    assert!(
        msa_sh.contains(crate::colabfold::COLABFOLD_ENV_DB_UNMOUNTED_WARNING),
        "degraded mode=env msa.sh must document unmounted env_db: {msa_sh:?}"
    );
    assert!(
        !tar_map.contains_key("alis_2302.sh"),
        "alis_2302.sh must not be emitted"
    );
    assert_eq!(tar_map.get("pdb70.m8").map(Vec::len), Some(0));

    let env_raw = tar_map.get("bfd.mgnify30.metaeuk30.smag30.a3m").expect(
        "mode=env must emit bfd.mgnify30.metaeuk30.smag30.a3m even when env_vaults is empty",
    );
    assert_eq!(env_raw.last(), Some(&0u8));
    let env_sections: Vec<&[u8]> = env_raw[..env_raw.len() - 1].split(|&b| b == 0).collect();
    assert_eq!(env_sections.len(), 2);
    assert_eq!(
        std::str::from_utf8(env_sections[0])?,
        ">0\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n"
    );
    assert_eq!(
        std::str::from_utf8(env_sections[1])?,
        ">1\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
    );

    // 2. With .p3d attached: 0-hit query emits empty pdb70.m8; real .p3d hits emit rounded integer bit_score.
    let p3d = build_colabfold_test_p3d(dir.path());
    let svc_with_p3d = VaultService::new(reader).with_structure_vault(std::sync::Arc::new(p3d));
    let res_zero_hit = svc_with_p3d
        .synthesize_colabfold_with_options(">101\nWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n", opts)?;
    assert!(
        res_zero_hit.pdb70_m8.is_empty(),
        "0-hit .p3d query must emit empty pdb70.m8"
    );

    let q_p3d_str: String = "ACDEFGHIKLMNPQRSTVWY".repeat(4);
    let t_opts = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedOnly,
        crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
        ColabFoldTemplateMode::M8AndCif,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let res_p3d =
        svc_with_p3d.synthesize_colabfold_with_options(&format!(">101\n{q_p3d_str}\n"), t_opts)?;
    let m8_str = std::str::from_utf8(&res_p3d.pdb70_m8)?;
    assert!(!m8_str.is_empty(), "expected real .p3d template hits");
    for line in m8_str.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 13, "expected 13-col pdb70.m8 row: {line}");
        assert!(
            !cols[11].contains('.') && cols[11].parse::<i64>().is_ok(),
            "pdb70.m8 col 12 bit_score must be rounded integer bits, got {:?}",
            cols[11]
        );
    }
    Ok(())
}

#[test]
fn colabfold_env_db_status_and_msa_sh_transparency_note() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let dir = tempfile::tempdir()?;
    let vpath = dir.path().join("env_trans.pvault");
    let sto = "# STOCKHOLM 1.0\n#=GF ID FAM_ENV\nP00001/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n//\n";
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vpath)?;
    let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath)?)?);
    let fasta = ">0\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n";
    let warn = crate::colabfold::COLABFOLD_ENV_DB_UNMOUNTED_WARNING;

    let env_opts = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedOnly,
        crate::colabfold::ColabFoldEnvMode::IncludeEnvDb,
        ColabFoldTemplateMode::M8Only,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let primary_opts = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedOnly,
        crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
        ColabFoldTemplateMode::M8Only,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );

    let svc_unmounted = VaultService::new(std::sync::Arc::clone(&reader));
    let res_deg = svc_unmounted.synthesize_colabfold_with_options(fasta, env_opts)?;
    assert_eq!(
        res_deg.env_db_status,
        crate::colabfold::ColabFoldEnvDbStatus::UnmountedDegraded
    );
    let deg_tar: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&res_deg.tarball_gz)
            .into_iter()
            .collect();
    assert!(std::str::from_utf8(deg_tar.get("msa.sh").expect("msa.sh"))?.contains(warn));

    let res_primary = svc_unmounted.synthesize_colabfold_with_options(fasta, primary_opts)?;
    assert_eq!(
        res_primary.env_db_status,
        crate::colabfold::ColabFoldEnvDbStatus::NotRequested
    );
    let pri_tar: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&res_primary.tarball_gz)
            .into_iter()
            .collect();
    assert!(!std::str::from_utf8(pri_tar.get("msa.sh").expect("msa.sh"))?.contains(warn));

    let svc_mounted = VaultService::new(std::sync::Arc::clone(&reader)).with_env_vault(reader);
    let res_mnt = svc_mounted.synthesize_colabfold_with_options(fasta, env_opts)?;
    assert_eq!(
        res_mnt.env_db_status,
        crate::colabfold::ColabFoldEnvDbStatus::Mounted
    );
    let mnt_tar: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&res_mnt.tarball_gz)
            .into_iter()
            .collect();
    assert!(!std::str::from_utf8(mnt_tar.get("msa.sh").expect("msa.sh"))?.contains(warn));
    Ok(())
}

#[test]
fn colabfold_homotetramer_dedup_arc_sharing_and_nofilter_passthrough() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID HomoTet\n#=GF AC PF94001.1\n");
    for i in 0..10u32 {
        let _ = writeln!(sto, "#=GS H_{i:02} DE TaxID={}\nH_{i:02} {seq_a}", 500 + i);
    }
    sto.push_str("//\n");

    let dir = tempfile::tempdir()?;
    let vpath = dir.path().join("homotet.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vpath)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vpath)?)?;
    let svc = VaultService::new(std::sync::Arc::new(reader));

    // 1. Homotetramer A:A:A:A deduplicates primary bundles via Arc::ptr_eq and emits 4 NUL sections (>101..>104).
    let fasta_a4 = format!(">A1\n{seq_a}\n>A2\n{seq_a}\n>A3\n{seq_a}\n>A4\n{seq_a}\n");
    let opts_filt = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedAndPaired,
        crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
        ColabFoldTemplateMode::Disabled,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let (bundle_filt, ctx_filt) =
        svc.synthesize_colabfold_with_audit_context(&fasta_a4, opts_filt)?;
    assert_eq!(ctx_filt.primary_bundles.len(), 4);
    for idx in 1..4 {
        assert!(
            std::sync::Arc::ptr_eq(&ctx_filt.primary_bundles[0], &ctx_filt.primary_bundles[idx]),
            "Homotetramer primary_bundles[{idx}] must share Arc with chain 0"
        );
    }
    let tar_map: std::collections::HashMap<String, Vec<u8>> =
        parse_test_ustar_gz(&bundle_filt.tarball_gz)
            .into_iter()
            .collect();
    let uniref_raw = tar_map.get("uniref.a3m").expect("uniref.a3m");
    assert_eq!(uniref_raw.last(), Some(&0u8));
    let secs: Vec<&[u8]> = uniref_raw[..uniref_raw.len() - 1]
        .split(|&b| b == 0)
        .collect();
    assert_eq!(secs.len(), 4);
    for (idx, sec) in secs.iter().enumerate() {
        let s = std::str::from_utf8(sec)?;
        let expected_hdr = format!(">{}\n{seq_a}\n", 101 + idx);
        assert!(
            s.starts_with(&expected_hdr),
            "chain {idx} section header mismatch: {s}"
        );
    }

    // 2. NoFilter pass-through retains all 10 near-identical rows on both uniref.a3m and pair.a3m.
    let opts_nf = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedAndPaired,
        crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
        ColabFoldTemplateMode::Disabled,
        crate::colabfold::ColabFoldFilterMode::NoFilter,
    );
    let (bundle_nf, ctx_nf) = svc.synthesize_colabfold_with_audit_context(&fasta_a4, opts_nf)?;
    assert_eq!(ctx_nf.primary_bundles[0].member_slab.len(), 10);
    assert!(
        ctx_nf.primary_bundles[0].member_slab.len() > ctx_filt.primary_bundles[0].member_slab.len()
    );
    let paired_nf = ctx_nf.paired_msa.as_ref().expect("paired_msa");
    assert_eq!(paired_nf.slab.len(), 10);
    assert!(bundle_nf.pair_a3m.as_ref().is_some_and(|p| !p.is_empty()));
    Ok(())
}

fn build_case_and_afdb_p3d_chain(
    acc: &str,
    src: StructureSource,
    salt: usize,
) -> pvault_storage::p3d::format::P3dChainInput {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};

    let len = 40;
    let mut residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .skip(salt)
        .take(len)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    if let Some(last) = residues.last_mut() {
        *last = if salt.is_multiple_of(2) {
            Residue::A
        } else {
            Residue::W
        };
    }
    let angles = vec![(-1.05f32, -0.78f32, std::f32::consts::PI); len];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    pvault_storage::p3d::format::P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: format!("Chain {acc}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 40).expect("span"),
        resolution: src
            .is_experimental()
            .then(|| pvault_core::types::ExperimentalResolution::from_hundredths(180))
            .flatten(),
        source: src,
        col0_quality_q: 40,
        col1_worst_quality_q: 44,
        residues,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn emit_p3d_templates_preserves_lowercase_chain_roundtrip_and_filters_non_pdb_stems_in_m8_only() {
    use super::template_resolver::{PdbTemplateId, export_p3d_templates_tar_gz};
    use pvault_storage::p3d::writer::StructureVaultWriter;

    type VaultSvc = VaultService<pvault_storage::backend::LocalMmapStorage>;

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("case_and_afdb.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, src, salt) in [
        ("1RIB_A", StructureSource::WwPdb, 0),
        ("1RIB_a", StructureSource::WwPdb, 3),
        ("AF-P04637-F1", StructureSource::AfdbSwissProt, 5),
        ("P0A6F5", StructureSource::AfdbSwissProt, 7),
        ("___", StructureSource::WwPdb, 9),
    ] {
        writer
            .add_chain(build_case_and_afdb_p3d_chain(acc, src, salt))
            .expect(acc);
    }
    writer.finish(&p3d_path).expect("finish");

    let p3d = StructureVaultReader::open_path(&p3d_path).expect("open p3d");
    let cid_of = |acc: &str| p3d.metadata().lookup_accession(acc).expect(acc).get();

    let mut afdb_hit = make_cf_test_hit(cid_of("AF-P04637-F1"), "AF-P04637-F1", 1, 40, 1, 40);
    afdb_hit.source = "AfdbSwissProt".to_owned();
    let mut uniprot_hit = make_cf_test_hit(cid_of("P0A6F5"), "P0A6F5", 1, 40, 1, 40);
    uniprot_hit.source = "AfdbSwissProt".to_owned();
    let hits = vec![
        make_cf_test_hit(cid_of("1RIB_A"), "1RIB_A", 1, 40, 1, 40),
        make_cf_test_hit(cid_of("1RIB_a"), "1RIB_a", 1, 40, 1, 40),
        afdb_hit,
        uniprot_hit,
        make_cf_test_hit(cid_of("___"), "___", 1, 40, 1, 40),
    ];

    let mut m8_only = Vec::new();
    let mut st_only = ColabFoldTemplateBundleState::default();
    assert!(VaultSvc::emit_p3d_templates_for_chain(
        &p3d,
        "101",
        &hits,
        ColabFoldTemplateMode::M8Only,
        &mut m8_only,
        &mut st_only,
    ));
    let m8_str = std::str::from_utf8(&m8_only).expect("utf8");
    let targets: Vec<&str> = m8_str
        .lines()
        .map(|l| l.split('\t').nth(1).expect("target col"))
        .collect();
    assert_eq!(
        targets,
        vec!["1rib_A", "1rib_a"],
        "M8Only must preserve chain case (1rib_A vs 1rib_a) and filter AFDB/unmapped stems"
    );

    // Every emitted M8Only target must round-trip cleanly into PdbTemplateId & export_p3d_templates_tar_gz
    let parsed_ids: Vec<PdbTemplateId> = targets
        .iter()
        .map(|t| PdbTemplateId::parse_wire_id(t).expect("wire-valid PdbTemplateId"))
        .collect();
    assert_eq!(parsed_ids[0].chain_id(), Some("A"));
    assert_eq!(parsed_ids[1].chain_id(), Some("a"));

    let exported = export_p3d_templates_tar_gz(&p3d, &parsed_ids).expect("export templates");
    assert_eq!(exported.requested_count, 2);
    assert_eq!(exported.matched_count, 2);
    assert!(exported.missing_ids.is_empty());
    let tar_entries = parse_test_ustar_gz(&exported.tarball_gz);
    assert_eq!(tar_entries.len(), 5);
    assert_eq!(tar_entries[0].0, "1rib.cif");
    let cif_text = std::str::from_utf8(&tar_entries[0].1).expect("cif utf8");
    assert!(cif_text.contains(" A "), "expected chain A in 1rib.cif");
    assert!(cif_text.contains(" a "), "expected chain a in 1rib.cif");
    assert!(tar_entries.iter().any(|(n, _)| n == "pdb70_hhm.ffindex"));
    assert!(tar_entries.iter().any(|(n, _)| n == "pdb70_a3m.ffindex"));
    assert!(
        !tar_entries
            .iter()
            .any(|(n, _)| n.starts_with("pdb70_cs219.")),
        "pdb70_cs219.ff* must be omitted so stock colabfold.py can create its own symlink cleanly"
    );
}

fn build_blind_seed_test_service(
    dir: &std::path::Path,
    query_res: &[Residue],
    sib_res: &[Residue],
) -> anyhow::Result<VaultService<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, TaxId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::format::P3dChainInput;
    use pvault_storage::p3d::writer::StructureVaultWriter;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;

    let vpath = dir.join("empty_primary.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    writer.finish(&vpath)?;

    let len = query_res.len();
    let len_u16 = u16::try_from(len)?;
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let phase = f32::from(u8::try_from(i % 6).unwrap_or(0));
            (
                -1.10 - 0.15 * phase,
                -0.75 + 0.35 * phase,
                std::f32::consts::PI,
            )
        })
        .collect();
    let atoms_q = synthesize_ideal_backbone(query_res, &angles);
    let states_3di_q = extract_3di_sequence(&atoms_q);
    let frame_q = AnchoredTorsionFrame::from_cartesian(query_res, &atoms_q, None).expect("q");
    let frame_sib = AnchoredTorsionFrame::from_cartesian(sib_res, &atoms_q, None).expect("sib");

    let p3d_path = dir.join("blind_seed_test.p3d");
    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir);
    for (acc, res, frame) in [
        ("1QRY_A", query_res.to_vec(), frame_q),
        ("1SIB_A", sib_res.to_vec(), frame_sib),
    ] {
        p3d_writer.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_hundredths(180),
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 44,
            residues: res,
            states_3di: states_3di_q.clone(),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    p3d_writer.finish(&p3d_path)?;

    let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath)?)?);
    let p3d = std::sync::Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    Ok(VaultService::new(reader).with_structure_vault(p3d))
}

#[test]
fn template_seed_policy_sequence_only_blind_suppresses_3di_seed_and_seqhash_promotion()
-> anyhow::Result<()> {
    use super::TemplateSeedPolicy;
    use super::templates::{ChainTemplateSearchSpec, ColabFoldTemplateSearchSeed};

    assert_eq!(core::mem::size_of::<TemplateSeedPolicy>(), 1);
    assert_eq!(core::mem::size_of::<Option<TemplateSeedPolicy>>(), 1);
    assert_eq!(
        TemplateSeedPolicy::default(),
        TemplateSeedPolicy::AllowProjected3DiSeed
    );

    // Strictly disjoint 10-AA alphabets (`0%` exact identity at every shift) sharing the exact same 3D fold.
    let query_bytes = b"ACDEFGHIKLADECFHIGKLACDEFGHIKLADECFHIGKLACDEFGHI";
    let sib_bytes = b"MNPQRSTVWYMNPRQSVTWYMNPQRSTVWYMNPRQSVTWYMNPQRSTV";
    assert!(query_bytes.iter().all(|q| !sib_bytes.contains(q)));
    let query_res: Vec<Residue> = query_bytes
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let sib_res: Vec<Residue> = sib_bytes
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();

    let dir = tempfile::tempdir()?;
    let svc = build_blind_seed_test_service(dir.path(), &query_res, &sib_res)?;
    let p3d_ref = svc.structure_vault().expect("attached p3d");

    let spec_projected = ChainTemplateSearchSpec {
        p3d: p3d_ref,
        q_id: "101",
        query_residues: &query_res,
        msa_bundle: None,
        is_multimer: false,
        seed_policy: TemplateSeedPolicy::AllowProjected3DiSeed,
    };
    let spec_blind = ChainTemplateSearchSpec {
        seed_policy: TemplateSeedPolicy::SequenceOnlyBlind,
        ..spec_projected
    };

    assert!(
        matches!(
            svc.resolve_query_3di_seed(&spec_projected, &[]),
            ColabFoldTemplateSearchSeed::StructuralProfile(_)
        ),
        "AllowProjected3DiSeed must seed StructuralProfile from exact-match crystal in structures.p3d"
    );
    assert!(
        matches!(
            svc.resolve_query_3di_seed(&spec_blind, &[]),
            ColabFoldTemplateSearchSeed::SequenceOnly
        ),
        "SequenceOnlyBlind must bypass BySeqHash/accession/MSA seeding and return SequenceOnly"
    );

    let hits_projected = svc.resolve_p3d_template_hits_for_chain(&spec_projected);
    assert!(
        hits_projected.iter().any(|h| h.tm_score.is_some()),
        "AllowProjected3DiSeed must compute 3D Kabsch TM-score via projected seed"
    );
    assert!(
        hits_projected.iter().any(|h| h.accession == "1SIB_A"),
        "AllowProjected3DiSeed should retrieve 3Di-identical sibling 1SIB_A via query crystal 3Di"
    );

    let hits_blind = svc.resolve_p3d_template_hits_for_chain(&spec_blind);
    assert!(
        hits_blind
            .iter()
            .all(|h| h.tm_score.is_none() && h.superposed_rmsd_angstroms.is_none()),
        "SequenceOnlyBlind must suppress both resolve_query_3di_seed and prepare_structural_query BySeqHash crystal promotion (zero 3D superposition scores): {hits_blind:?}"
    );
    assert!(
        !hits_blind.iter().any(|h| h.accession == "1SIB_A"),
        "SequenceOnlyBlind must not retrieve 0%-1D-identity structural sibling 1SIB_A via leaked crystal 3Di"
    );
    Ok(())
}

#[test]
fn a7_database_size_template_bit_score_gate_scopes_strictly_to_unverified_sequence_only() {
    use super::templates::{min_template_hit_bit_score_with_db, passes_template_hit_gate_with_db};

    let db_num_seqs = 1_320_000u64;
    let mut unverified_noise = make_cf_test_hit(1, "1NOI_A", 1, 100, 1, 100);
    unverified_noise.span_len = 100;
    unverified_noise.aln_len = 100;
    unverified_noise.cov_query = 100;
    unverified_noise.cov_target = 100;
    unverified_noise.pct_id_1d = 25;
    unverified_noise.bit_score = 32.0; // passes pairwise (26.6 bits) but fails DB-wide (~40.3 bits)
    unverified_noise.e_value = 5e-3;
    unverified_noise.tm_score = None;
    unverified_noise.superposed_rmsd_angstroms = None;
    unverified_noise.lddt = None;

    let db_floor = min_template_hit_bit_score_with_db(&unverified_noise, db_num_seqs);
    assert!(
        db_floor > 39.0 && db_floor < 42.0,
        "Expected 100x100 on 1.32M corpus floor ~40.3 bits, got {db_floor}"
    );
    assert!(
        !passes_template_hit_gate_with_db(&unverified_noise, db_num_seqs),
        "A7: 32-bit unverified SequenceOnly hit must be rejected at N_seqs = 1.32M"
    );

    // True statistically significant unverified SequenceOnly hit (bit_score = 45.0, e_value = 1e-4) survives!
    let mut unverified_sig = unverified_noise.clone();
    unverified_sig.bit_score = 45.0;
    unverified_sig.e_value = 1e-4;
    assert!(
        passes_template_hit_gate_with_db(&unverified_sig, db_num_seqs),
        "A7: Significant 45-bit SequenceOnly hit must survive DB-wide gate"
    );

    // Kabsch-verified 3D Mode-1 hit (TM=0.62, RMSD=2.1, bit_score=32.0) is PRESERVED!
    let mut verified_3d = unverified_noise.clone();
    verified_3d.tm_score = Some(0.62);
    verified_3d.superposed_rmsd_angstroms = Some(2.1);
    assert!(
        passes_template_hit_gate_with_db(&verified_3d, db_num_seqs),
        "A7: Kabsch-verified 3D Mode-1 hit must remain preserved"
    );

    // Solved short high-identity peptide (18 aa, 88% id, bit_score=32.0) is PRESERVED even unverified!
    let mut short_pep = unverified_noise;
    short_pep.span_len = 18;
    short_pep.aln_len = 18;
    short_pep.matches_1d = 16;
    short_pep.mismatches_1d = 2;
    short_pep.cov_query = 100;
    short_pep.cov_target = 100;
    short_pep.pct_id_1d = 88;
    short_pep.bit_score = 32.0;
    short_pep.e_value = 0.05;
    assert!(
        passes_template_hit_gate_with_db(&short_pep, db_num_seqs),
        "A7: Short high-identity solved peptide must remain preserved"
    );
}

fn build_rm198_multidom_ssot_vault(
    d1: &str,
    d2: &str,
    seq_b: &str,
) -> anyhow::Result<(
    tempfile::TempDir,
    pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let mut sto = String::new();
    for i in 0..6u32 {
        let mut dom1 = d1.as_bytes().to_vec();
        dom1[29 - (i as usize)] = b'A';
        let dom1_str = String::from_utf8(dom1)?;
        let _ = write!(
            sto,
            "# STOCKHOLM 1.0\n#=GF AC PF9800{i}.1\n#=GF ID Dom1Fam{i}\n"
        );
        // 2 members per D1 cluster (6 D1 clusters vs 1 D2 cluster): cluster-unit progressive
        // water-filling (`INV-SEARCH-CLUSTER-DIFF-7`) preserves the uncovered D2 domain under
        // `max_clusters = 4` without requiring inflated `member_count = 600` fixtures.
        for m in 0..2u32 {
            let _ = write!(
                sto,
                "#=GS D1_{i}_{m}/1-30 DE TaxID={tax}\nD1_{i}_{m}/1-30 {dom1_str}\n",
                tax = 1000 + i
            );
        }
        sto.push_str("//\n");
    }
    let d2_sub = &d2[..26];
    let _ = write!(
        sto,
        "# STOCKHOLM 1.0\n#=GF AC PF98099.1\n#=GF ID Dom2Fam\n\
         #=GS D2_7777/1-26 DE TaxID=7777\nD2_7777/1-26 {d2_sub}\n//\n\
         # STOCKHOLM 1.0\n#=GF AC PF98100.1\n#=GF ID PartnerBFam\n\
         #=GS B_7777/1-30 DE TaxID=7777\nB_7777/1-30 {seq_b}\n//\n"
    );

    let dir = tempfile::tempdir()?;
    let vpath = dir.path().join("multidom_ssot.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vpath)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vpath)?)?;
    Ok((dir, reader))
}

#[test]
fn rm198_standalone_paired_only_uses_select_column_balanced_clusters_ssot() -> anyhow::Result<()> {
    use crate::colabfold::{
        ChainQuery, PairedMsaQuery, PairedMsaSynthesisOptions, ParalogPairingStrategy,
        VaultColabFoldExt,
    };
    use crate::reader::MsaHeaderFormat;
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::Percentage;
    use std::num::{NonZeroU16, NonZeroU32};

    let d1 = "MKVLWALLVTGACDEFGHIKMNPQRSTVWY";
    let d2 = "YVWTSRQPNMKIHGFEDCAGTVLLAWLVKM";
    let seq_a = format!("{d1}{d2}");
    let seq_b = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let (_dir, reader) = build_rm198_multidom_ssot_vault(d1, d2, seq_b)?;

    let res_a: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let res_b: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
    let chains = [
        ChainQuery {
            chain_id: 0,
            header: "101",
            residues: &res_a,
        },
        ChainQuery {
            chain_id: 1,
            header: "102",
            residues: &res_b,
        },
    ];
    let pair_query = PairedMsaQuery {
        chains: &chains,
        min_centroid_pct_id: Percentage::new(20).unwrap(),
        max_clusters_per_chain: NonZeroU16::new(4).unwrap(),
        max_paired_rows: NonZeroU32::new(64).unwrap(),
        strategy: ParalogPairingStrategy::BestIdentity,
        header_format: MsaHeaderFormat::Accession,
        pass_mode: HomologSearchPassMode::SinglePassFast,
    };
    let paired = reader
        .synthesize_paired_msa_with_options(&pair_query, PairedMsaSynthesisOptions::default())?;
    assert!(
        !paired.slab.is_empty(),
        "Unified select_column_balanced_clusters SSOT must retain D2 (TaxID=7777) under max_clusters=4"
    );

    let svc = VaultService::new(std::sync::Arc::new(reader));
    let fasta = format!(">101\n{seq_a}\n>102\n{seq_b}\n");
    let (_, ctx_pair) = svc.synthesize_colabfold_with_audit_context(
        &fasta,
        make_cf_test_opts(
            ColabFoldSearchMode::PairedOnly,
            crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
            ColabFoldTemplateMode::Disabled,
            crate::colabfold::ColabFoldFilterMode::Filtered,
        ),
    )?;
    let (_, ctx_msa) = svc.synthesize_colabfold_with_audit_context(
        &fasta,
        make_cf_test_opts(
            ColabFoldSearchMode::UnpairedOnly,
            crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
            ColabFoldTemplateMode::Disabled,
            crate::colabfold::ColabFoldFilterMode::Filtered,
        ),
    )?;
    assert_eq!(
        ctx_pair.primary_clusters.hits_for_chain(0),
        ctx_msa.primary_clusters.hits_for_chain(0),
    );
    assert_eq!(
        ctx_pair.primary_clusters.hits_for_chain(1),
        ctx_msa.primary_clusters.hits_for_chain(1),
    );
    Ok(())
}

fn build_rm198_p3d_chain(
    acc: &str,
    seq_str: &str,
    src: StructureSource,
) -> pvault_storage::p3d::format::P3dChainInput {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};

    let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let len = residues.len();
    let angles = vec![(-1.05f32, -0.78f32, std::f32::consts::PI); len];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    pvault_storage::p3d::format::P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: format!("Chain {acc}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, u16::try_from(len).expect("len")).expect("span"),
        resolution: src
            .is_experimental()
            .then(|| pvault_core::types::ExperimentalResolution::from_hundredths(190))
            .flatten(),
        source: src,
        col0_quality_q: 40,
        col1_worst_quality_q: 44,
        residues,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_rm198_cache_fixture_service(
    seq_a: &str,
    seq_b: &str,
    seq_c: &str,
) -> anyhow::Result<(
    tempfile::TempDir,
    VaultService<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::reader::StructureVaultReader;
    use pvault_storage::p3d::writer::StructureVaultWriter;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let primary_sto = format!(
        "# STOCKHOLM 1.0\n#=GF AC PF99001.1\n#=GF ID FamA\n\
         #=GS A_9606/1-40 DE TaxID=9606\nA_9606/1-40 {seq_a}\n\
         #=GS A_562/1-40 DE TaxID=562\nA_562/1-40  MKVLWALLVTGACDEFGHIKMNPQRSTVWYACDEFGHIKR\n//\n\
         # STOCKHOLM 1.0\n#=GF AC PF99002.1\n#=GF ID FamB\n\
         #=GS B_9606/1-40 DE TaxID=9606\nB_9606/1-40 {seq_b}\n\
         #=GS B_562/1-40 DE TaxID=562\nB_562/1-40  MNPQRSTVWYACDEFGHIKLMKVLWALLVTGACDEFGHIR\n//\n\
         # STOCKHOLM 1.0\n#=GF AC PF99003.1\n#=GF ID FamC\n\
         #=GS C_9606/1-40 DE TaxID=9606\nC_9606/1-40 {seq_c}\n//\n"
    );
    let env_sto = format!(
        "# STOCKHOLM 1.0\n#=GF AC ENV99001.1\n#=GF ID EnvA\n\
         #=GS ENVA_1/1-40 DE MetaA\nENVA_1/1-40 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF AC ENV99002.1\n#=GF ID EnvB\n\
         #=GS ENVB_1/1-40 DE MetaB\nENVB_1/1-40 {seq_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF AC ENV99003.1\n#=GF ID EnvC\n\
         #=GS ENVC_1/1-40 DE MetaC\nENVC_1/1-40 {seq_c}\n//\n"
    );

    let dir = tempfile::tempdir()?;
    let p_path = dir.path().join("primary.pvault");
    let e_path = dir.path().join("env.pvault");
    let p3d_path = dir.path().join("structs.p3d");

    let mut pw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(primary_sto.as_bytes()), |c| pw.add_cluster(c))?;
    pw.finish(&p_path)?;

    let mut ew = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(env_sto.as_bytes()), |c| ew.add_cluster(c))?;
    ew.finish(&e_path)?;

    let mut sw = StructureVaultWriter::new().with_spool_dir(dir.path());
    for (acc, seq) in [
        ("9ABB_A", seq_a),
        ("9ABB_B", seq_b),
        ("9ACC_A", seq_a),
        ("9ACC_C", seq_c),
    ] {
        sw.add_chain(build_rm198_p3d_chain(acc, seq, StructureSource::WwPdb))?;
    }
    sw.finish(&p3d_path)?;

    let svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &p_path,
    )?)?))
    .with_env_vault(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &e_path,
    )?)?))
    .with_structure_vault(Arc::new(StructureVaultReader::open_path(&p3d_path)?));
    Ok((dir, svc))
}

fn assert_bundle_parity(warm: &ColabFoldArchiveBundle, cold: &ColabFoldArchiveBundle) {
    assert_eq!(warm.uniref_a3m, cold.uniref_a3m);
    assert_eq!(warm.env_a3m, cold.env_a3m);
    assert_eq!(warm.pair_a3m, cold.pair_a3m);
    assert_eq!(warm.pdb70_m8, cold.pdb70_m8);
    assert_eq!(warm.template_cifs, cold.template_cifs);
    assert_eq!(
        parse_test_ustar_gz(&warm.tarball_gz),
        parse_test_ustar_gz(&cold.tarball_gz),
    );
}

#[test]
fn rm198_two_layer_cache_pair_msa_multibinder_quaternary_and_isolation() -> anyhow::Result<()> {
    use super::{ChainCachePolicy, ColabFoldChainCache, ColabFoldChainCacheConfig};
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    let seq_a = "MKVLWALLVTGACDEFGHIKMNPQRSTVWYACDEFGHIKL";
    let seq_b = "MNPQRSTVWYACDEFGHIKLMKVLWALLVTGACDEFGHIK";
    let seq_c = "YVWTSRQPNMKIHGFEDCAGQWERTTYYUIOPLKJHGFDS";
    let (_dir, cold_svc) = build_rm198_cache_fixture_service(seq_a, seq_b, seq_c)?;

    let clock = Arc::new(AtomicU64::new(10_000));
    let cache = Arc::new(ColabFoldChainCache::with_manual_clock(
        ColabFoldChainCacheConfig {
            max_bytes: NonZeroUsize::new(32 * 1024 * 1024).unwrap(),
            max_entries: NonZeroUsize::new(256).unwrap(),
            ttl: Duration::from_secs(180),
        },
        Arc::clone(&clock),
    ));
    let svc_a = cold_svc
        .clone()
        .with_colabfold_chain_cache(Arc::clone(&cache))
        .with_colabfold_chain_cache_scope([0x11u8; 32], ChainCachePolicy::Enabled);
    let svc_b = cold_svc
        .clone()
        .with_colabfold_chain_cache(Arc::clone(&cache))
        .with_colabfold_chain_cache_scope([0x22u8; 32], ChainCachePolicy::Enabled);
    let svc_bypass = cold_svc
        .clone()
        .with_colabfold_chain_cache(Arc::clone(&cache))
        .with_colabfold_chain_cache_scope([0x11u8; 32], ChainCachePolicy::Bypass);

    let opts_pair = make_cf_test_opts(
        ColabFoldSearchMode::PairedOnly,
        crate::colabfold::ColabFoldEnvMode::PrimaryOnly,
        ColabFoldTemplateMode::Disabled,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let opts_msa = make_cf_test_opts(
        ColabFoldSearchMode::UnpairedOnly,
        crate::colabfold::ColabFoldEnvMode::IncludeEnvDb,
        ColabFoldTemplateMode::M8AndCif,
        crate::colabfold::ColabFoldFilterMode::Filtered,
    );
    let fasta_ab_pair = format!(">101\n{seq_a}\n>102\n{seq_b}\n");
    let fasta_ab_msa = format!(">receptor_A\n{seq_a}\n>binder_B\n{seq_b}\n");
    let fasta_ca_msa = format!(">binder_C\n{seq_c}\n>receptor_A_again\n{seq_a}\n");

    let cold_pair_ab = cold_svc.synthesize_colabfold_with_options(&fasta_ab_pair, opts_pair)?;
    let cold_msa_ab = cold_svc.synthesize_colabfold_with_options(&fasta_ab_msa, opts_msa)?;
    let cold_msa_ca = cold_svc.synthesize_colabfold_with_options(&fasta_ca_msa, opts_msa)?;

    // 1. /ticket/pair -> /ticket/msa hits Layer 1 across env/template/header differences
    let warm_pair_ab = svc_a.synthesize_colabfold_with_options(&fasta_ab_pair, opts_pair)?;
    assert_bundle_parity(&warm_pair_ab, &cold_pair_ab);
    assert_eq!(cache.summary_snapshot().layer1_misses, 2);

    let warm_msa_ab = svc_a.synthesize_colabfold_with_options(&fasta_ab_msa, opts_msa)?;
    assert_eq!(cache.summary_snapshot().layer1_hits, 2);
    assert_bundle_parity(&warm_msa_ab, &cold_msa_ab);

    // 2. Reverse direction: /ticket/pair right after /ticket/msa hits Layer 1
    let warm_pair_ab_2 = svc_a.synthesize_colabfold_with_options(&fasta_ab_pair, opts_pair)?;
    assert_bundle_parity(&warm_pair_ab_2, &cold_pair_ab);
    assert_eq!(cache.summary_snapshot().layer1_hits, 4);

    // 3. Multi-binder C+A after A+B: chain A hits Layer 2 Primary + Env + Templates; quaternary
    //    template boosting & headers stay 100% bit-identical to cold C+A
    let warm_msa_ca = svc_a.synthesize_colabfold_with_options(&fasta_ca_msa, opts_msa)?;
    let snap_ac = cache.summary_snapshot();
    assert_eq!(snap_ac.layer2_primary_hits, 1);
    assert_eq!(snap_ac.layer2_env_hits, 1);
    assert_eq!(snap_ac.layer2_template_hits, 1);
    assert_bundle_parity(&warm_msa_ca, &cold_msa_ca);

    // 4. Bypass neither reads nor writes
    let before_bypass = cache.summary_snapshot();
    let bypass_msa = svc_bypass.synthesize_colabfold_with_options(&fasta_ab_msa, opts_msa)?;
    assert_bundle_parity(&bypass_msa, &cold_msa_ab);
    assert_eq!(cache.summary_snapshot(), before_bypass);

    // 5. Tenant B sees 0 hits from Tenant A
    let before_b = cache.summary_snapshot();
    let _ = svc_b.synthesize_colabfold_with_options(&fasta_ab_msa, opts_msa)?;
    let after_b = cache.summary_snapshot();
    assert_eq!(after_b.layer1_hits, before_b.layer1_hits);
    assert_eq!(after_b.layer2_primary_hits, before_b.layer2_primary_hits);
    assert_eq!(after_b.layer2_env_hits, before_b.layer2_env_hits);
    assert_eq!(after_b.layer2_template_hits, before_b.layer2_template_hits);

    // 6. Manual clock TTL expiry invalidates all cached entries
    clock.store(10_000 + 180_000, Ordering::Release);
    let before_exp = cache.summary_snapshot();
    let post_exp = svc_a.synthesize_colabfold_with_options(&fasta_ab_msa, opts_msa)?;
    let after_exp = cache.summary_snapshot();
    assert!(after_exp.expirations > before_exp.expirations);
    assert_eq!(
        after_exp.layer2_primary_hits,
        before_exp.layer2_primary_hits
    );
    assert_bundle_parity(&post_exp, &cold_msa_ab);
    Ok(())
}

fn push_test_paired_qc_row(
    slab: &mut crate::colabfold::PairedMsaSlab,
    tax: u32,
    sa: &[u8],
    sb: &[u8],
) {
    use pvault_core::types::{Percentage, SeqId, TaxId};

    let seq_start = slab.buf.len();
    slab.buf.extend_from_slice(sa);
    let end_a = u32::try_from(slab.buf.len() - seq_start).expect("end_a");
    slab.buf.extend_from_slice(sb);
    let end_b = u32::try_from(slab.buf.len() - seq_start).expect("end_b");
    let seq_len = slab.buf.len() - seq_start;
    let hdr_start = slab.buf.len();
    slab.buf.extend_from_slice(b"hA\thB");
    let hdr_len = slab.buf.len() - hdr_start;
    slab.row_chain_seq_ends.extend_from_slice(&[end_a, end_b]);
    slab.member_seq_ids
        .extend_from_slice(&[SeqId::new(tax), SeqId::new(tax + 100)]);
    slab.push_checked_span(crate::colabfold::PairedRowSpanInput {
        tax_id: TaxId::new(tax).expect("tax"),
        mean_pct_id: Percentage::new(90).expect("90"),
        present_chains: 2,
        present_chain_mask: 0b11,
        header_start: hdr_start,
        header_len: hdr_len,
        seq_start,
        seq_len,
    })
    .expect("push");
}

#[test]
fn test_msa_qc_summary_exact_percentiles_x_masked_and_non_poisoning_unique() {
    use super::orchestrate::compute_msa_qc_summary;
    use crate::colabfold::{ChainQuery, ColabFoldChainPlan, PairedMsaSlab, SynthesizedPairedMsa};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::{Residue, SeqId};

    let qa = vec![Residue::A; 20];
    let qb = vec![Residue::G; 20];
    let chains = [
        ChainQuery {
            chain_id: 101,
            header: "101",
            residues: &qa,
        },
        ChainQuery {
            chain_id: 102,
            header: "102",
            residues: &qb,
        },
    ];
    let plan = ColabFoldChainPlan::from_chain_queries(&chains);

    let mut u0 = A3mChunkSlab::default();
    u0.push_row_slices(SeqId::new(1), b"r100", b"AAAAAAAAAAAAAAAAAAAA")
        .expect("r100");
    u0.push_row_slices(SeqId::new(2), b"r80x", b"AAAAAAAAAAAAAAAAXXXX")
        .expect("r80x");
    u0.push_row_slices(SeqId::new(3), b"r50x", b"AAAAAAAAAAX---------")
        .expect("r50x");
    u0.push_row_slices(SeqId::new(4), b"r30", b"AAAAAA--------------")
        .expect("r30");
    let u0_slab = crate::reader::ExportedA3mSlab::from_single_chunk(u0);

    let bundle0 = std::sync::Arc::new(crate::colabfold::SynthesizedMsaBundle {
        cardinality_header: "#20\t1".to_owned(),
        query_header: "101".to_owned(),
        query_ascii: b"AAAAAAAAAAAAAAAAAAAA".to_vec(),
        member_slab: u0_slab,
        matched_clusters: Vec::new(),
        total_candidate_seqs: 4,
        query_pssm: None,
    });

    let mut p_slab = PairedMsaSlab::with_num_chains(2);
    push_test_paired_qc_row(
        &mut p_slab,
        10,
        b"VAAAAAAAAAAAAAAAAAAA",
        b"WGGGGGGGGGGGGGGGGGGG",
    );
    push_test_paired_qc_row(
        &mut p_slab,
        11,
        b"VAAAAAAAAAAAAAAAAAAA",
        b"YGGGGGGGGGGGGGGGGGGG",
    );
    push_test_paired_qc_row(
        &mut p_slab,
        12,
        b"CAAAAAAAAAAAAAAAAAAA",
        b"YGGGGGGG------------",
    );

    let paired = SynthesizedPairedMsa {
        cardinality_header: "#20,20\t1,1".to_owned(),
        chain_query_rows: vec![
            (
                ">101".to_owned(),
                b"AAAAAAAAAAAAAAAAAAAA--------------------".to_vec(),
            ),
            (
                ">102".to_owned(),
                b"--------------------GGGGGGGGGGGGGGGGGGGG".to_vec(),
            ),
        ],
        chain_unpadded_queries: vec![
            b"AAAAAAAAAAAAAAAAAAAA".to_vec(),
            b"GGGGGGGGGGGGGGGGGGGG".to_vec(),
        ],
        disjoint_query_ids: vec![101, 102],
        chain_unique_seq_indices: vec![0, 1],
        slab: p_slab,
    };

    let qc = compute_msa_qc_summary(&[bundle0], &plan, Some(&paired));
    assert_eq!(qc.unpaired_row_counts, vec![4]);
    assert_eq!(qc.unpaired_cov_p10, vec![30]);
    assert_eq!(qc.unpaired_cov_p50, vec![50]);
    assert_eq!(qc.paired_row_count, 3);
    assert_eq!(
        qc.paired_unique_per_chain_count, 2,
        "Non-poisoning per-chain unique count must credit Row 0 and Row 2"
    );
    assert_eq!(qc.paired_cov_p50, 100);
    assert_eq!(qc.paired_cov_p10, 40);
    assert_eq!(qc.low_cov_count, 2);
    assert_eq!(qc.x_masked_count, 2);
}

#[test]
fn template_m8_emits_up_to_300_valid_hits_while_capping_cifs_at_4_and_decoupling_3di() {
    use super::templates::{
        AdmittedPdb70Csr, TEMPLATE_3DI_FALLBACK_LIMIT, TEMPLATE_3DI_FALLBACK_MIN_DISTINCT_PROTEINS,
        TemplateDedupPolicy,
    };
    use super::{MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN, MAX_COLABFOLD_M8_HITS_PER_CHAIN};
    use pvault_core::types::Residue;

    assert_eq!(MAX_COLABFOLD_M8_HITS_PER_CHAIN, 300);
    assert_eq!(MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN, 4);
    assert_eq!(TEMPLATE_3DI_FALLBACK_MIN_DISTINCT_PROTEINS, 50);
    assert_eq!(TEMPLATE_3DI_FALLBACK_LIMIT, 64);

    // 1. Verify AdmittedPdb70Csr intrusive 8,000-bucket 3-mer inverted index matches the exact
    // two-pointer reference (`is_redundant_pdb70_member`) bit-for-bit across 320 sequences
    // (mix of diverse chains, near-clones >= 75% ID, and short < 15 aa edge cases).
    let mut csr = AdmittedPdb70Csr::with_capacity(MAX_COLABFOLD_M8_HITS_PER_CHAIN as usize);
    let mut ref_admitted: Vec<(Vec<Residue>, Vec<u16>)> = Vec::new();
    let mut scratch = pvault_core::search::AlignerScratch::default();

    let mut state = 0x5A17_9C2D_E3F1_4B81u64;
    let mut next_aa = || -> Residue {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Residue::ALL[((state >> 32) as usize) % 20]
    };

    let mut seqs: Vec<Vec<Residue>> = Vec::with_capacity(320);
    for i in 0..320usize {
        if i == 5 {
            // Short < 15 aa edge case (must never be flagged redundant).
            seqs.push((0..12).map(|_| next_aa()).collect());
        } else if i > 10 && i % 7 == 0 {
            // Near-clone (~90% ID) of an earlier diverse sequence.
            let mut clone = seqs[i - 8].clone();
            if clone.len() >= 20 {
                clone[3] = Residue::ALL[(clone[3].as_usize() + 1) % 20];
                clone[11] = Residue::ALL[(clone[11].as_usize() + 2) % 20];
            }
            seqs.push(clone);
        } else {
            seqs.push((0..80).map(|_| next_aa()).collect());
        }
    }

    for seq in &seqs {
        let kmers =
            VaultService::<pvault_storage::backend::LocalMmapStorage>::extract_sorted_exact_3mers(
                seq,
            );
        let got = csr.is_redundant(seq, &kmers, &mut scratch);
        let expected =
            VaultService::<pvault_storage::backend::LocalMmapStorage>::is_redundant_pdb70_member(
                seq,
                &kmers,
                &ref_admitted,
                &mut scratch,
            );
        assert_eq!(
            got, expected,
            "AdmittedPdb70Csr must be bit-identical to count_sorted_u16_overlap reference"
        );
        if !got {
            csr.push(seq, &kmers);
            ref_admitted.push((seq.clone(), kmers));
        }
    }
    assert!(
        ref_admitted.len() > 250,
        "expected > 250 non-redundant sequences admitted, got {}",
        ref_admitted.len()
    );

    // 2. Verify dedup_template_hits_by_sequence scales cleanly up to 300 distinct hits without duplicates.
    let candidates: Vec<P3dStructuralSearchHitDto> = (0..340u32)
        .map(|i| {
            let b0 = char::from(b'a' + ((i / 26) % 26) as u8);
            let b1 = char::from(b'a' + (i % 26) as u8);
            let acc = format!("1{b0}{b1}a_A");
            make_cf_test_hit(i, &acc, 1, 80, 1, 80)
        })
        .collect();
    let deduped =
        VaultService::<pvault_storage::backend::LocalMmapStorage>::dedup_template_hits_by_sequence(
            None,
            &[],
            candidates,
            TemplateDedupPolicy::for_colabfold_chain(
                MAX_COLABFOLD_M8_HITS_PER_CHAIN as usize,
                false,
            ),
        );
    assert_eq!(deduped.len(), 300);
    let uniq_ids: std::collections::HashSet<u32> = deduped.iter().map(|h| h.chain_id).collect();
    assert_eq!(uniq_ids.len(), 300);
}
