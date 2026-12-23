//! Wave 15A Scope Reduction & Contract Hardening Unit & Property Tests
//! (`INV-W15A-REDUCED-TIER1-PHYSICS-1`, `INV-W15A-EXPLICIT-ANCHOR-VEP-2`,
//! `INV-W15A-EXACT-100-SOLVED-3`, `INV-W15A-SURFACE-MCP-BUDGET-4`).

use crate::chain_eval::outcomes::{
    CladeAlignmentStats, CladeEvalOutcome, FitnessEvalOutcome, ShallowCladeReason,
};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use crate::dto::ConstructNoveltyStatus;
use crate::solved_tier::{MonomerFullCoverageTier, SolvedTemplateTier, TemplateCoverageMetrics};
use crate::tests::fixtures::{
    TestP3dChainSpec, TestP3dChainSpecExt, assert_coherent, build_service_in_dir, cspan,
    make_deep_cluster_sto, make_pdb_hit, mutate_ascii, open_sto_p3d_vault_unwarmed, open_sto_vault,
    parse_res, place_atom_with_cb,
};
use crate::{ConstructAuditQuery, ConstructAuditReportDto, VaultAuditExt};
use proptest::prelude::*;
use pvault_core::biophysics::{
    AaComposition, ConstructCompartmentIntent, evaluate_isoelectric_buffer_audit,
};
use pvault_core::types::{ClusterId, Residue, StructureSource};
use pvault_query::reader::ClusterSelector;
use pvault_storage::p3d::P3dStructuralSearchHitDto;

fn w15a_diverse_seq(len: usize, seed: usize) -> String {
    const NON_CYS_ALPH: &[u8; 19] = b"ADEFGHIKLMNPQRSTVWY";
    let mut state = (seed as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        if idx == 0 {
            out.push(b'M');
            continue;
        }
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(NON_CYS_ALPH[usize::try_from((state >> 33) % 19).unwrap_or(0)]);
    }
    String::from_utf8(out).expect("ascii")
}

fn w15a_deep_sto(fam: &str, acc: &str, wt: &str) -> String {
    make_deep_cluster_sto(fam, acc, wt, &[])
}

fn synthesize_two_disulfide_backbone(
    residues: &[Residue],
    cys_pairs: &[(usize, usize)],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let mut atoms = crate::tests::fixtures::synthesize_compact_globular_backbone(residues);
    for (k, &(i, j)) in cys_pairs.iter().enumerate() {
        let base_x = 12.0 + (k as f32) * 14.0;
        atoms[i] = place_atom_with_cb([base_x, 8.0, 8.0]);
        atoms[j] = place_atom_with_cb([base_x + 3.8, 8.0, 8.0]);
    }
    atoms
}

#[test]
fn wave15a_req1_reduced_tier1_physics_parity_across_pdb_afdb_no3d_and_intents() {
    // Construct with 2 structural disulfides (`OmpA`/`CD40L`/`1N5U`-like): Tier-1 exact_mass,
    // mature_a280_molar, mature_mw_da, and buffer_audit MUST be bit-identical strictly reduced
    // sequence physics across PDB, AFDB, and no-3D AND across Secreted / Membrane / Cytosolic,
    // while `surface_audit` retains factual 3D disulfides and `DISULFIDE_IN_CYTOSOLIC` still fires.
    let mut bytes = w15a_diverse_seq(96, 151).into_bytes();
    bytes[0] = b'M';
    for &idx in &[14usize, 34, 54, 74] {
        bytes[idx] = b'C';
    }
    let wt_seq = String::from_utf8(bytes).expect("ascii");
    let wt_res = parse_res(&wt_seq);
    let sto = w15a_deep_sto("SS_PARITY_FAM", "P99151", &wt_seq);
    let atoms = synthesize_two_disulfide_backbone(&wt_res, &[(14, 34), (54, 74)]);

    let pdb_chain = TestP3dChainSpec::new("1N5U_A", &wt_seq)
        .secondary("P99151")
        .source(StructureSource::WwPdb)
        .resolution(1.90)
        .geometry(crate::tests::fixtures::TestBackboneGeometry::CustomAtoms(
            atoms.clone(),
        ))
        .build();
    let afdb_chain = TestP3dChainSpec::new("AF-P99151-F1", &wt_seq)
        .secondary("P99151")
        .source(StructureSource::AfdbSwissProt)
        .no_resolution()
        .quality(94)
        .geometry(crate::tests::fixtures::TestBackboneGeometry::CustomAtoms(
            atoms,
        ))
        .build();

    let svc_pdb = open_sto_p3d_vault_unwarmed(&sto, vec![pdb_chain]);
    let svc_afdb = open_sto_p3d_vault_unwarmed(&sto, vec![afdb_chain]);
    let svc_no3d = open_sto_vault(&sto);

    let expected_reduced_a280 =
        AaComposition::from_residues(&wt_res).extinction_coeff_280_reduced();
    let expected_reduced_buf =
        evaluate_isoelectric_buffer_audit(&wt_res).expect("canonical wt buffer_audit");

    let run_audit =
        |svc: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
         intent: ConstructCompartmentIntent|
         -> ConstructAuditReportDto {
            let mut q = ConstructAuditQuery::new(&wt_seq);
            q.intent = intent;
            svc.audit_construct(&q).expect("audit")
        };

    for (label, svc) in [
        ("pdb", &svc_pdb.service),
        ("afdb", &svc_afdb.service),
        ("no3d", &svc_no3d.service),
    ] {
        for intent in [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let rep = run_audit(svc, intent);
            assert_coherent(&rep, &format!("{label}_{intent:?}"));
            let ch = &rep.chains[0];
            let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
            let buf = ch.buffer_audit.as_ref().expect("buffer_audit");
            let em = ch.exact_mass.as_ref().expect("exact_mass");

            assert_eq!(
                cp.mature_a280_molar, expected_reduced_a280,
                "{label}/{intent:?}"
            );
            assert_eq!(
                buf.active_pi.to_bits(),
                expected_reduced_buf.active_pi.to_bits(),
                "{label}/{intent:?} active_pi must match reduced Bjellqvist"
            );
            assert_eq!(
                buf.net_charge_ph74.to_bits(),
                expected_reduced_buf.net_charge_ph74.to_bits(),
                "{label}/{intent:?} net_charge_ph74 must match reduced Bjellqvist"
            );
            assert!(
                (f64::from(cp.mature_mw_da.expect("mw")) - em.expressed.average_da).abs() < 0.02,
                "{label}/{intent:?} mature_mw_da must match reduced expressed exact_mass"
            );
            let wire_em = serde_json::to_value(em).expect("serialize exact_mass");
            assert!(wire_em.get("mature_oxidized").is_none());
            assert!(wire_em.get("disulfide_bonds").is_none());
            assert!(wire_em.get("interchain_disulfide_mass_note").is_none());
            let wire_buf = serde_json::to_value(buf).expect("serialize buffer_audit");
            assert!(wire_buf.get("non_titratable_cys_masked").is_none());
            let wire_cp = serde_json::to_value(cp).expect("serialize cleavage_profile");
            assert!(wire_cp.get("mature_a280_molar_reduced").is_none());
            assert!(
                !rep.observations
                    .iter()
                    .any(|o| o.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D"),
                "EXPOSED_FREE_CYSTEINE_3D must never emit"
            );
        }
    }

    // Factual 3D disulfide geometry + DISULFIDE_IN_CYTOSOLIC remain intact on experimental PDB.
    let rep_pdb_cyto = run_audit(&svc_pdb.service, ConstructCompartmentIntent::Cytosolic);
    let surf = rep_pdb_cyto.chains[0]
        .surface_audit
        .as_ref()
        .expect("surface_audit");
    assert_eq!(surf.disulfide_pairs_total_count, 2);
    assert!(rep_pdb_cyto.has_conflict_code(AuditConflictCode::DisulfideInCytosolic));
}

#[test]
fn wave15a_req2_unanchored_p53_like_mutant_abstains_cleanly_while_explicit_parent_and_cluster_score()
 {
    let wt_str = w15a_diverse_seq(100, 152);
    let sto = w15a_deep_sto("TP53_LIKE", "P04637", &wt_str);
    let svc = open_sto_vault(&sto);

    let mutant_str = mutate_ascii(&wt_str, &[(20, b'H'), (45, b'C'), (70, b'W')]);
    let mut_fasta = format!(">P53_TRIPLE_MUT\n{mutant_str}\n");

    // 1. Unanchored single-sequence mutant unconditionally abstains with neutral message.
    let mut q_un = ConstructAuditQuery::new(&mut_fasta);
    q_un.include_epistasis = true;
    let rep_un = svc.service.audit_construct(&q_un).expect("unanchored");
    assert_coherent(&rep_un, "wave15a_unanchored_p53");
    assert!(rep_un.chains[0].construct_fitness.is_none());
    let skip = rep_un
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("EPISTASIS_FITNESS_SKIPPED");
    assert!(
        skip.reason.contains("explicit reference parent")
            && skip.reason.contains("cluster_id")
            && !skip
                .reason
                .contains("without confirmed active-site or buried-core defect"),
        "unexpected unanchored skip message: {}",
        skip.reason
    );

    // 2. Even exact WT single sequence without parent/cluster_id abstains cleanly.
    let rep_wt_un = svc
        .service
        .audit_construct(&ConstructAuditQuery::new(&wt_str))
        .expect("unanchored wt");
    assert!(rep_wt_un.chains[0].construct_fitness.is_none());
    assert!(rep_wt_un.has_skipped_code(AuditSkippedCode::EpistasisFitnessSkipped));

    // 3. Explicit `parent` scores cleanly.
    let mut q_parent = ConstructAuditQuery::new(&mut_fasta);
    q_parent.parent = Some("P04637");
    q_parent.include_epistasis = true;
    let rep_parent = svc.service.audit_construct(&q_parent).expect("parent");
    assert_coherent(&rep_parent, "wave15a_parent_p53");
    let fit_p = rep_parent.chains[0]
        .construct_fitness
        .as_ref()
        .expect("parent-anchored fitness");
    assert_eq!(fit_p.mutated_positions, 3);

    // 4. Explicit `cluster_id` scores cleanly.
    let mut q_cluster = ConstructAuditQuery::new(&mut_fasta);
    q_cluster.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_cluster.include_epistasis = true;
    let rep_cluster = svc.service.audit_construct(&q_cluster).expect("cluster");
    assert_coherent(&rep_cluster, "wave15a_cluster_p53");
    assert!(rep_cluster.chains[0].construct_fitness.is_some());

    // 5. Shallow clade precedence: `AbstainedUnanchored` takes strict precedence over `AbstainedShallowClade`.
    let shallow = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 100,
            aligned_pct_id: 95.0,
            cluster_homologs: 2,
            aligned_homologs: 2,
            aligned_neff: 1.2,
        },
        &[],
    );
    assert!(matches!(
        shallow,
        CladeEvalOutcome::ShallowClade {
            reason: ShallowCladeReason::SingletonOrLowNeff,
            ..
        }
    ));
    assert_eq!(
        shallow.reconcile_msa_fitness(FitnessEvalOutcome::AbstainedUnanchored),
        FitnessEvalOutcome::AbstainedUnanchored
    );
}

#[test]
fn wave15a_req3_exact_100_already_solved_blocks_mutants_gaps_and_ambiguous_x_while_keeping_tagged_wt()
 {
    let wt_str = w15a_diverse_seq(120, 153);
    let sto = w15a_deep_sto("CA2_LIKE", "P00918", &wt_str);
    let p3d_wt = TestP3dChainSpec::new("2FOU_A", &wt_str)
        .secondary("P00918")
        .source(StructureSource::WwPdb)
        .resolution(1.70)
        .build();
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service_in_dir(tmp.path(), &sto, vec![p3d_wt], false);

    // 1. Exact WT -> AlreadySolved
    let rep_wt = svc
        .audit_construct(&ConstructAuditQuery::new(&wt_str))
        .expect("wt");
    assert_eq!(rep_wt.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(rep_wt.has_observation_code(AuditObservationCode::PdbAlreadySolved));

    // 2. Tagged WT (`His6-TEV-CA2`) matching cargo at exact 100% -> AlreadySolved
    let tagged_wt = format!("MGSSHHHHHHSSGENLYFQG{wt_str}");
    let rep_tagged = svc
        .audit_construct(&ConstructAuditQuery::new(&tagged_wt))
        .expect("tagged wt");
    assert_eq!(
        rep_tagged.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // 3. Single substitution mutant (119/120 = 99.17%) -> HomologTemplateKnown (never AlreadySolved)
    let single_mut = mutate_ascii(&wt_str, &[(60, b'A')]);
    let rep_mut = svc
        .audit_construct(&ConstructAuditQuery::new(&single_mut))
        .expect("single mut");
    assert_eq!(
        rep_mut.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    assert!(!rep_mut.has_observation_code(AuditObservationCode::PdbAlreadySolved));

    // 4. Internal 3-aa deletion (`CA2 del50-52`) -> HomologTemplateKnown
    let del_seq = format!("{}{}", &wt_str[..50], &wt_str[53..]);
    let rep_del = svc
        .audit_construct(&ConstructAuditQuery::new(&del_seq))
        .expect("internal del");
    assert_eq!(
        rep_del.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );

    // 5. Query carrying ambiguous `X` residue (including terminal-clipped `X`) -> HomologTemplateKnown
    let x_interior = mutate_ascii(&wt_str, &[(55, b'X')]);
    let rep_x_int = svc
        .audit_construct(&ConstructAuditQuery::new(&x_interior))
        .expect("interior X");
    assert_eq!(
        rep_x_int.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    let x_terminal = format!("X{wt_str}");
    let rep_x_term = svc
        .audit_construct(&ConstructAuditQuery::new(&x_terminal))
        .expect("terminal X");
    assert_eq!(
        rep_x_term.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    assert!(!rep_x_term.has_observation_code(AuditObservationCode::PdbAlreadySolved));
}

proptest! {
    #[test]
    fn prop_wave15a_single_substitution_or_gap_never_rounds_to_100_already_solved(
        aln_len in 20u32..=2000u32,
        mismatches in 1u16..=5u16,
        gap_opens in 0u16..=3u16,
    ) {
        let mis = u32::from(mismatches).min(aln_len - 1);
        let matches = aln_len - mis;
        let hit = P3dStructuralSearchHitDto {
            pct_id_1d: 100, // even if an upstream caller rounded 99.7% -> 100
            cov_query: 100,
            cov_target: 100,
            aln_len,
            matches_1d: u16::try_from(matches).unwrap_or(u16::MAX),
            mismatches_1d: u16::try_from(mis).unwrap_or(u16::MAX),
            gap_opens,
            query_span: cspan(1, u16::try_from(aln_len).unwrap_or(u16::MAX)),
            ..make_pdb_hit(1, "2FOU_A", u16::try_from(aln_len).unwrap_or(u16::MAX))
        };
        let metrics = TemplateCoverageMetrics::from_p3d_hit(&hit);
        prop_assert!(metrics.pct_id_1d <= 99, "aln_len={aln_len} mis={mis} gaps={gap_opens} -> {}", metrics.pct_id_1d);
        prop_assert_eq!(
            SolvedTemplateTier::classify_experimental(metrics),
            SolvedTemplateTier::HomologTemplateKnown
        );
        if metrics.pct_id_1d >= 95 {
            prop_assert_eq!(
                MonomerFullCoverageTier::classify_experimental(metrics),
                MonomerFullCoverageTier::HighIdFullCoverage95
            );
        }
    }
}
