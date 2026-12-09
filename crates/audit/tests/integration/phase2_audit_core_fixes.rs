//! Phase 2 (`audit-core-fixes`) end-to-end integration tests:
//! - Bug 1.1: WT-first PDB template ranking (`2NWD_X` over `1HNL_A` + `GSH`) and candidate starvation
//!   (`IgK-TEM-1` `1ERM_A` over ultra-high-res mutants `1M40_A`..).
//! - Bug 1.2: `parent` + mismatched `cluster` precedence (audits `parent`, emits
//!   `CLUSTER_HOMOLOGY_MISMATCH`).
//! - Bug 1.3: Reduced `cleavage_profile.expressed_*` parity with `exact_mass.expressed` (with and
//!   without 3D templates).
//! - Bug 1.5 & Gap 2.9b: Unified `sequence=` vs `parent=` execution (`FullAdaptive` + MPNN 3D,
//!   `include_epistasis` strictly opt-in) + `His6-TEV-R` vs `His6-TEV-G` search invariance.
//! - Gap 2.9a: 5' UTR uORF DNA ingress (no false `INTERNAL_STOP_CODON`) vs genuine premature stop.

use crate::common::{
    ExperimentalP3dChainSpec, TestBackboneGeometry, TestP3dChainSpec, TestP3dChainSpecExt,
    assert_coherent, build_deep_stockholm_cluster, build_deep_stockholm_cluster_cys_preserved,
    build_sto_p3d_service, build_sto_vault_service, make_experimental_chain_from_atoms,
    make_experimental_p3d_chain, mutate_ascii, parse_res, place_atom_with_cb,
};
use pvault_3d::mpnn::{
    MPNN_VOCAB_SIZE, MpnnConfig, MpnnModelKind, canonical_tensor_lengths_for_kind,
    serialize_mpnn_weights,
};
use pvault_audit::{AuditConflictCode, AuditObservationCode, ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::{AaComposition, ConstructCompartmentIntent, ExpressionHost};
use pvault_core::dna::{
    DnaCodonHost, DnaInputMode, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
};
use pvault_core::epistasis::FitnessSource;
use pvault_core::types::{ClusterId, CofactorCode, Residue};
use pvault_query::service::{
    MEMBRANE_MPNN_WEIGHTS_FILENAME, MpnnModelSet, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
    PROTEIN_MPNN_WEIGHTS_FILENAME, SOLUBLE_MPNN_WEIGHTS_FILENAME,
};
use pvault_storage::reader::ClusterSelector;
use std::sync::Arc;

const LYSOZYME_WT: &str = concat!(
    "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQIN",
    "SRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRD",
    "VRQYVQGCGV"
);

const TEM1_MATURE_WT: &str = concat!(
    "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVD",
    "AGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGP",
    "KELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPAAMATTLRKLLTGELLTLASRQ",
    "QLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTG",
    "SQATMDERNRQIAEIGASLIKHW"
);

const CAH2_WT_120: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRIL",
    "NNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHL"
);

const P53_DISTINCT_100: &str = concat!(
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
    "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQ"
);

fn write_tiny_mpnn_bundle(dir: &std::path::Path) {
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 2,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    for (fname, kind, seed) in [
        (
            PROTEIN_MPNN_WEIGHTS_FILENAME,
            MpnnModelKind::ProteinMpnn,
            11u64,
        ),
        (
            PROTEIN_MPNN_002_WEIGHTS_FILENAME,
            MpnnModelKind::ProteinMpnn,
            73,
        ),
        (
            SOLUBLE_MPNN_WEIGHTS_FILENAME,
            MpnnModelKind::SolubleMpnn,
            29,
        ),
        (
            MEMBRANE_MPNN_WEIGHTS_FILENAME,
            MpnnModelKind::MembraneMpnn,
            91,
        ),
    ] {
        let lens = canonical_tensor_lengths_for_kind(cfg, kind);
        let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|_| {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        (((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.2
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf = serialize_mpnn_weights(cfg, kind, &refs, "MIT (test)").expect("serialize mpnn");
        std::fs::write(dir.join(fname), buf.as_bytes()).expect("write pvmpnn");
    }
}

#[test]
fn bug1_1_wt_2nwd_beats_mutant_1hnl_gsh_and_igk_tem1_escapes_mutant_starvation() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Part A: P61626 lysozyme `2NWD_X` (100% WT, 1.04 A, apo) MUST beat `1HNL_A` (99% C77A
    // mutant, 1.80 A, reversible substrate `GSH`) even when `1HNL_A` is registered first.
    let dir_a = tmp.path().join("lysozyme");
    std::fs::create_dir_all(&dir_a).expect("mkdir");
    let sto_a = build_deep_stockholm_cluster_cys_preserved("LYZ_FAM", "P61626", LYSOZYME_WT, &[]);
    let hnl_mut_seq = mutate_ascii(LYSOZYME_WT, &[(76, b'A')]);
    let gsh = CofactorCode::from_ascii_const(b"GSH");
    let p3d_a = vec![
        TestP3dChainSpec::new("1HNL_A", &hnl_mut_seq)
            .secondary("P61626")
            .resolution(1.80)
            .geometry(TestBackboneGeometry::CylindricalGlobular)
            .cofactors(vec![gsh], vec![70, 72, 74, 76])
            .build(),
        make_experimental_p3d_chain("2NWD_X", Some("P61626"), LYSOZYME_WT, 1.04),
    ];
    let svc_a = build_sto_p3d_service(&dir_a, &sto_a, p3d_a);
    let rep_a = svc_a
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">P61626\n{LYSOZYME_WT}\n"
        )))
        .expect("lysozyme audit");
    assert_coherent("lysozyme_wt_vs_1hnl", &rep_a);
    assert_eq!(
        rep_a.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("2NWD_X"),
        "100% WT 2NWD_X must outrank 99% C77A mutant 1HNL_A carrying reversible substrate GSH"
    );

    // Part B: IgK-TEM-1 (cleaved SP leaving 1-aa `D` neo-N-term scar) vs 12 ultra-high-res
    // point mutants (`0.85..0.96 A`) registered ahead of `1ERM_A` (100% WT, 1.70 A).
    let dir_b = tmp.path().join("igk_tem1");
    std::fs::create_dir_all(&dir_b).expect("mkdir");
    let sto_b = build_deep_stockholm_cluster("TEM1_FAM", "P62593", TEM1_MATURE_WT, &[]);
    let mut p3d_b = Vec::new();
    for i in 0..12usize {
        let mut_pos = 15 + i * 10;
        let alt = if TEM1_MATURE_WT.as_bytes()[mut_pos] == b'T' {
            b'V'
        } else {
            b'T'
        };
        let mut_seq = mutate_ascii(TEM1_MATURE_WT, &[(mut_pos, alt)]);
        p3d_b.push(make_experimental_p3d_chain(
            &format!("1M{:02}_A", 40 + i),
            Some("P62593"),
            &mut_seq,
            0.85 + (i as f32) * 0.01,
        ));
    }
    p3d_b.push(make_experimental_p3d_chain(
        "1ERM_A",
        Some("P62593"),
        TEM1_MATURE_WT,
        1.70,
    ));
    let svc_b = build_sto_p3d_service(&dir_b, &sto_b, p3d_b);
    let igk_tem1 = format!("METDTLLLWVLLLWVPGSTGD{TEM1_MATURE_WT}");
    let igk_fasta = format!(">IgK_TEM1\n{igk_tem1}\n");
    let mut q_b = ConstructAuditQuery::new(&igk_fasta);
    q_b.intent = ConstructCompartmentIntent::Secreted;
    q_b.host = Some(ExpressionHost::Mammalian);
    let rep_b = svc_b.audit_construct(&q_b).expect("IgK-TEM-1 audit");
    assert_coherent("igk_tem1_starvation", &rep_b);
    assert_eq!(
        rep_b.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("1ERM_A"),
        "100% WT 1ERM_A must escape mutant starvation and win over 12 ultra-high-res mutants"
    );
}

#[test]
fn bug1_1_mutant_cys_template_abstains_partner_free_thiol_and_bug1_3_expressed_reduced_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Secreted protein with Cys at 0-based 10 and 25, audited both without 3D and with a mutant
    // template (`A10` replacing WT `C10`, mirroring `1HNL_A` `A95`):
    // - Partner Cys25 must NOT be flagged in `exposed_free_cysteines`;
    // - `expressed_mw_da` matches `exact_mass.expressed.average_da` within `<= 0.01 Da` in both;
    // - `mature_a280_molar` retains oxidized disulfide accounting (abstaining from Proven3d 0-SS).
    let mut wt_bytes =
        b"ADEGKLNQRSTVWYADEGKLNQRSTVWYADEGKLNQRSTVWYADEGKLNQRSTVWYADEGKLNQRSTVWY".to_vec();
    wt_bytes[10] = b'C';
    wt_bytes[25] = b'C';
    let wt_mature = String::from_utf8(wt_bytes).expect("utf8");
    let full_secreted = format!("MKKTAIAIAVALAGFATVAQA{wt_mature}");
    let mut mut_tpl = wt_mature.clone();
    mut_tpl.replace_range(10..11, "A");

    let mut atoms: Vec<_> = (0..mut_tpl.len())
        .map(|i| place_atom_with_cb([(i as f32) * 14.0, 0.0, 0.0]))
        .collect();
    atoms[25] = place_atom_with_cb([atoms[10].cb[0] + 3.9, 0.0, 0.0]);

    let sto = build_deep_stockholm_cluster_cys_preserved("SS_FAM", "P77777", &wt_mature, &[10, 25]);
    let dir_1d = tmp.path().join("no3d");
    std::fs::create_dir_all(&dir_1d).expect("mkdir");
    let svc_1d = build_sto_vault_service(&dir_1d, "ss_1d", &sto);
    let sec_fasta = format!(">SecretedSS\n{full_secreted}\n");
    let mut q = ConstructAuditQuery::new(&sec_fasta);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep_1d = svc_1d.audit_construct(&q).expect("1D audit");
    assert_coherent("bug1_3_no3d", &rep_1d);
    let cp_1d = rep_1d.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile 1d");
    let em_1d = rep_1d.chains[0].exact_mass.as_ref().expect("exact_mass 1d");
    assert!(
        (f64::from(cp_1d.expressed_mw_da.expect("expressed_mw_da")) - em_1d.expressed.average_da)
            .abs()
            <= 0.01,
        "1D expressed_mw_da ({:?}) must match exact_mass.expressed ({})",
        cp_1d.expressed_mw_da,
        em_1d.expressed.average_da
    );

    let dir_3d = tmp.path().join("mut3d");
    std::fs::create_dir_all(&dir_3d).expect("mkdir");
    let p3d_mut = vec![make_experimental_chain_from_atoms(
        ExperimentalP3dChainSpec {
            accession: "9MUT_A",
            secondary_accession: Some("P77777"),
            seq: &mut_tpl,
            atoms: &atoms,
            resolution_a: 1.50,
            cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        },
    )];
    let svc_3d = build_sto_p3d_service(&dir_3d, &sto, p3d_mut);
    let rep_3d = svc_3d.audit_construct(&q).expect("3D mutant audit");
    assert_coherent("bug1_1_mut3d", &rep_3d);
    let cp_3d = rep_3d.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile 3d");
    let em_3d = rep_3d.chains[0].exact_mass.as_ref().expect("exact_mass 3d");
    assert!(
        (f64::from(cp_3d.expressed_mw_da.expect("expressed_mw_da")) - em_3d.expressed.average_da)
            .abs()
            <= 0.01,
        "3D expressed_mw_da ({:?}) must match exact_mass.expressed ({})",
        cp_3d.expressed_mw_da,
        em_3d.expressed.average_da
    );
    let sa = rep_3d.chains[0]
        .surface_audit
        .as_ref()
        .expect("surface_audit");
    assert!(
        sa.exposed_free_cysteines.is_empty(),
        "Mutant template A10 must abstain partner Cys25 from exposed_free_cysteines: {:?}",
        sa.exposed_free_cysteines
    );
    let mat_res = parse_res(&wt_mature);
    // INV-1: Whenever a 3D template (`surface_audit`) is present, `cleavage_profile.mature_*` and
    // `exact_mass.mature_oxidized` consume the exact same authoritative 3D disulfide count (never
    // falling back to DefaultByIntent `floor(total_cys / 2)` even when `has_untrusted_disulfide_register`).
    let expected_3d_a280 = AaComposition::from_residues(&mat_res)
        .extinction_coeff_280_with_disulfides(sa.disulfide_pairs_total_count);
    assert_eq!(
        cp_3d.mature_a280_molar, expected_3d_a280,
        "3D mature_a280_molar must use the exact same authoritative 3D disulfide count as exact_mass.mature_oxidized"
    );
    if let Some(mat_ox) = em_3d.mature_oxidized.as_ref() {
        assert!(
            (f64::from(cp_3d.mature_mw_da.expect("mature_mw_da")) - mat_ox.average_da).abs()
                <= 0.01,
            "3D mature_mw_da ({:?}) must match exact_mass.mature_oxidized ({})",
            cp_3d.mature_mw_da,
            mat_ox.average_da
        );
    }
}

#[test]
fn bug1_2_parent_plus_mismatched_cluster_audits_parent_and_emits_mismatch() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_120, &[]),
        build_deep_stockholm_cluster("P53_FAM", "P04637", P53_DISTINCT_100, &[]),
    );
    let svc = build_sto_vault_service(tmp.path(), "parent_cluster", &sto);
    // Cluster 0 = CAH2_FAM (P00918, 120 aa); Cluster 1 = P53_FAM (P04637, 100 aa).
    let mut q = ConstructAuditQuery::new("");
    q.parent = Some("P00918");
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(1).expect("cid 1")));
    let rep = svc
        .audit_construct(&q)
        .expect("parent + mismatched cluster");
    assert_coherent("bug1_2_parent_cluster", &rep);
    assert_eq!(
        rep.chains[0].seq_len,
        CAH2_WT_120.len(),
        "Must audit P00918 parent sequence (len {}), NOT cluster centroid P04637 (len {})",
        CAH2_WT_120.len(),
        P53_DISTINCT_100.len()
    );
    assert!(
        rep.observations
            .iter()
            .any(|i| i.code == AuditObservationCode::ClusterHomologyMismatch),
        "Must emit CLUSTER_HOMOLOGY_MISMATCH when pinned cluster disagrees with parent: {:?}",
        rep.observations
    );
}

fn build_diverse_high_neff_stockholm(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
) -> String {
    use std::fmt::Write as _;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{centroid_acc} {centroid_seq}\n");
    let bytes = centroid_seq.as_bytes();
    for row in 0..36usize {
        let mut s = bytes.to_vec();
        // Mutate ~35% of columns per homolog so pairwise identity is < 80% -> Neff >= 25.
        for (pos, b) in s.iter_mut().enumerate() {
            let h = ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(19);
            if h.is_multiple_of(3) {
                *b = alphabet[usize::try_from((h >> 8) % 20).unwrap_or(0)];
            }
        }
        let seq_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "DIV_{row:02} {seq_str}");
    }
    sto.push_str("//\n");
    sto
}

#[test]
fn bug1_5_sequence_and_parent_unified_pipeline_and_gap2_9b_tev_p1_prime_invariance() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_diverse_high_neff_stockholm("CAH2_FAM", "P42212", CAH2_WT_120);
    let p3d = vec![make_experimental_p3d_chain(
        "1GFL_A",
        Some("P42212"),
        CAH2_WT_120,
        1.50,
    )];
    write_tiny_mpnn_bundle(tmp.path());
    let mpnn =
        Arc::new(MpnnModelSet::discover_from_dir_strict(tmp.path()).expect("discover tiny mpnn"));
    let svc = build_sto_p3d_service(tmp.path(), &sto, p3d).with_mpnn_models(mpnn);

    // 1. Bug 1.5: bare `sequence=` vs `parent="P42212"` must produce identical cluster, homologs,
    //    Neff, primary_template, fitness_source (`MsaPlusMpnn3d`), and `epistasis == None`.
    let rep_seq = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">WT\n{CAH2_WT_120}\n")))
        .expect("sequence audit");
    let mut q_par = ConstructAuditQuery::new("");
    q_par.parent = Some("P42212");
    let rep_parent = svc.audit_construct(&q_par).expect("parent audit");
    assert_coherent("bug1_5_seq", &rep_seq);
    assert_coherent("bug1_5_parent", &rep_parent);
    let (c_seq, c_par) = (&rep_seq.chains[0], &rep_parent.chains[0]);
    assert_eq!(c_seq.cluster_id, c_par.cluster_id);
    assert_eq!(c_seq.homolog_count, c_par.homolog_count);
    assert_eq!(c_seq.neff, c_par.neff);
    let tpl_seq = c_seq
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    let tpl_par = c_par
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    assert_eq!(tpl_seq, tpl_par);
    assert_eq!(tpl_seq, Some("1GFL_A"));
    assert_eq!(
        c_seq
            .construct_fitness
            .as_ref()
            .and_then(|f| f.fitness_source),
        Some(FitnessSource::MsaPlusMpnn3d)
    );
    assert_eq!(
        c_par
            .construct_fitness
            .as_ref()
            .and_then(|f| f.fitness_source),
        Some(FitnessSource::MsaPlusMpnn3d)
    );
    assert!(c_seq.epistasis.is_none() && c_par.epistasis.is_none());

    // Opt-in `include_epistasis = true` enables Potts DCA epistasis.
    let wt_fasta = format!(">WT\n{CAH2_WT_120}\n");
    let mut q_epi = ConstructAuditQuery::new(&wt_fasta);
    q_epi.include_epistasis = true;
    let rep_epi = svc.audit_construct(&q_epi).expect("opt-in epistasis");
    assert!(rep_epi.chains[0].epistasis.is_some());

    // 2. Gap 2.9b: `His6-TEV-R-<cargo>` vs `His6-TEV-G-<cargo>` must resolve identical anchor,
    //    cluster, and primary 3D template while preserving `R` at start of `mature_span`.
    let cargo_no_m = &CAH2_WT_120[1..];
    let tev_g = format!("MGSSHHHHHHENLYFQG{cargo_no_m}");
    let tev_r = format!("MGSSHHHHHHENLYFQR{cargo_no_m}");
    let rep_g = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">TEV_G\n{tev_g}\n")))
        .expect("TEV-G audit");
    let rep_r = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">TEV_R\n{tev_r}\n")))
        .expect("TEV-R audit");
    assert_eq!(rep_r.chains[0].cluster_id, rep_g.chains[0].cluster_id);
    assert_eq!(
        rep_r.chains[0].matched_accession,
        rep_g.chains[0].matched_accession
    );
    assert_eq!(
        rep_r.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        rep_g.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref())
    );
    let span_r = rep_r.chains[0]
        .cleavage_profile
        .as_ref()
        .and_then(|c| c.mature_span)
        .expect("TEV-R mature_span");
    // `MGSSHHHHHHENLYFQ` is 16 aa, so `R` is 1-based position 17.
    assert_eq!(span_r.start_1based(), 17);
}

#[test]
fn gap2_9a_dna_five_prime_utr_uorf_no_internal_stop_vs_premature_nonsense_stop() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_120, &[]);
    let svc = build_sto_vault_service(tmp.path(), "dna_uorf", &sto);

    let res: Vec<Residue> = parse_res(CAH2_WT_120);
    let main_cds = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &res,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("optimize cds")
    .optimized_dna
    .expect("cds string");

    // Case 1: Cross-frame `+1` 5' UTR uORF + 19 bp spacer -> main CDS in frame `+2`.
    let cross_frame_utr = format!(">uORF_CrossFrame\nATGGCTCTGATCTAAACGTAAGGAGATATAC{main_cds}\n");
    let mut q_cross = ConstructAuditQuery::new(&cross_frame_utr);
    q_cross.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_cross = svc.audit_construct(&q_cross).expect("cross-frame uORF");
    assert!(
        !rep_cross
            .conflicts
            .iter()
            .any(|i| i.code == AuditConflictCode::InternalStopCodon),
        "Cross-frame 5' UTR uORF must NOT emit INTERNAL_STOP_CODON: {:?}",
        rep_cross.conflicts
    );

    // Case 2: In-frame 5' UTR uORF + 21 bp UTR with Kozak before main ATG.
    let in_frame_utr = format!(">uORF_InFrame\nATGCCCGCTTAATTTCCCGGGAAAGCCACC{main_cds}\n");
    let mut q_in = ConstructAuditQuery::new(&in_frame_utr);
    q_in.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_in = svc.audit_construct(&q_in).expect("in-frame uORF");
    assert!(
        !rep_in
            .conflicts
            .iter()
            .any(|i| i.code == AuditConflictCode::InternalStopCodon),
        "In-frame 5' UTR uORF with Kozak before main CDS must NOT emit INTERNAL_STOP_CODON: {:?}",
        rep_in.conflicts
    );

    // Case 3: Genuine premature nonsense stop at codon 10 inside CDS -> MUST emit INTERNAL_STOP_CODON.
    let mut nonsense = main_cds.clone();
    nonsense.replace_range(30..33, "TAA");
    let nonsense_fasta = format!(">PrematureNonsense\n{nonsense}\n");
    let mut q_stop = ConstructAuditQuery::new(&nonsense_fasta);
    q_stop.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_stop = svc.audit_construct(&q_stop).expect("premature stop");
    assert!(
        rep_stop
            .conflicts
            .iter()
            .any(|i| i.code == AuditConflictCode::InternalStopCodon),
        "Genuine premature nonsense stop MUST emit INTERNAL_STOP_CODON: {:?}",
        rep_stop.conflicts
    );
}
