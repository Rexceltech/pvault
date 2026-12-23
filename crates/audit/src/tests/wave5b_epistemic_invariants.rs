//! Wave 5b Epistemic Honesty, Data-Delivery Pivot & 4 Schema Hygiene Papercut Invariant Tests.

use super::fixtures::{TestDiagFixtureSpec, cspan, make_minimal_chain_dto, open_sto_vault};
use crate::dto::normalize_finding_spans;
use crate::{
    AuditConflictCode, AuditDetailLevel, AuditObservationCode, AuditSkippedCode,
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditQuery, DomainCoverageTier,
    EvidenceCoverageDto, HomologyCoverageTier, MAX_FINDING_SPANS, Structure3dCoverageTier,
    VaultAuditExt, project_report_for_detail,
};
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use pvault_query::reader::ClusterSelector;
use std::collections::BTreeSet;

#[test]
fn wave5b_code_enums_are_one_byte_pairwise_disjoint_and_total() {
    assert_eq!(core::mem::size_of::<AuditConflictCode>(), 1);
    assert_eq!(core::mem::size_of::<Option<AuditConflictCode>>(), 1);
    assert_eq!(core::mem::size_of::<AuditObservationCode>(), 1);
    assert_eq!(core::mem::size_of::<Option<AuditObservationCode>>(), 1);
    assert_eq!(core::mem::size_of::<AuditSkippedCode>(), 1);
    assert_eq!(core::mem::size_of::<Option<AuditSkippedCode>>(), 1);
    assert_eq!(core::mem::size_of::<HomologyCoverageTier>(), 1);
    assert_eq!(core::mem::size_of::<Option<HomologyCoverageTier>>(), 1);
    assert_eq!(core::mem::size_of::<DomainCoverageTier>(), 1);
    assert_eq!(core::mem::size_of::<Option<DomainCoverageTier>>(), 1);
    assert_eq!(core::mem::size_of::<Structure3dCoverageTier>(), 1);
    assert_eq!(core::mem::size_of::<Option<Structure3dCoverageTier>>(), 1);

    assert_eq!(AuditConflictCode::ALL.len(), 29);
    assert_eq!(AuditObservationCode::ALL.len(), 44);
    assert_eq!(AuditSkippedCode::ALL.len(), 20);
    assert_eq!(core::mem::size_of::<crate::dto::CofactorEvidenceTier>(), 1);
    assert_eq!(
        core::mem::size_of::<Option<crate::dto::CofactorEvidenceTier>>(),
        1
    );

    let mut seen = BTreeSet::new();
    for code in AuditConflictCode::ALL {
        assert!(
            seen.insert(code.as_str()),
            "duplicate conflict code {}",
            code.as_str()
        );
    }
    for code in AuditObservationCode::ALL {
        assert!(
            seen.insert(code.as_str()),
            "overlap/duplicate observation code {}",
            code.as_str()
        );
    }
    for code in AuditSkippedCode::ALL {
        assert!(
            seen.insert(code.as_str()),
            "overlap/duplicate skipped code {}",
            code.as_str()
        );
    }
    assert_eq!(seen.len(), 93);
}

#[test]
fn wave5b_evidence_coverage_boundaries_and_heteromer_rollup() {
    // HomologyCoverageTier boundaries
    assert_eq!(
        HomologyCoverageTier::from_stats(0, Some(120.0)),
        HomologyCoverageTier::None
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(50, None),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(50, Some(29.99)),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(50, Some(f32::NAN)),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(50, Some(f32::INFINITY)),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(50, Some(30.0)),
        HomologyCoverageTier::Deep
    );

    // DomainCoverageTier boundaries (`RCA-10a`: None < Partial < Mapped)
    assert_eq!(
        DomainCoverageTier::from_has_domains(false),
        DomainCoverageTier::None
    );
    assert_eq!(
        DomainCoverageTier::from_has_domains(true),
        DomainCoverageTier::Mapped
    );
    assert_domain_coverage_tier_rollup_algebraic_laws();

    assert_structure_3d_coverage_boundaries();

    // Rollup: empty -> None, heteromer -> componentwise minimum (commutative)
    assert_eq!(
        EvidenceCoverageDto::rollup_min(core::iter::empty()),
        EvidenceCoverageDto::default()
    );
    let deep_full = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Deep,
        domains: DomainCoverageTier::Mapped,
        structure_3d: Structure3dCoverageTier::Full,
    };
    let shallow_partial = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Shallow,
        domains: DomainCoverageTier::Mapped,
        structure_3d: Structure3dCoverageTier::Partial,
    };
    let expected = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Shallow,
        domains: DomainCoverageTier::Mapped,
        structure_3d: Structure3dCoverageTier::Partial,
    };
    assert_eq!(
        EvidenceCoverageDto::rollup_min([deep_full, shallow_partial]),
        expected
    );
    assert_eq!(
        EvidenceCoverageDto::rollup_min([shallow_partial, deep_full]),
        expected
    );
}

fn assert_domain_coverage_tier_rollup_algebraic_laws() {
    assert!(DomainCoverageTier::None < DomainCoverageTier::Partial);
    assert!(DomainCoverageTier::Partial < DomainCoverageTier::Mapped);

    let all_tiers = [
        DomainCoverageTier::None,
        DomainCoverageTier::Partial,
        DomainCoverageTier::Mapped,
    ];
    for &a in &all_tiers {
        assert_eq!(DomainCoverageTier::rollup(a, a), a, "idempotent {a:?}");
        let mono = EvidenceCoverageDto {
            homology: HomologyCoverageTier::Deep,
            domains: a,
            structure_3d: Structure3dCoverageTier::Full,
        };
        assert_eq!(EvidenceCoverageDto::rollup_min([mono]).domains, a);
        for &b in &all_tiers {
            assert_eq!(
                DomainCoverageTier::rollup(a, b),
                DomainCoverageTier::rollup(b, a),
                "commutative ({a:?}, {b:?})"
            );
            for &c in &all_tiers {
                assert_eq!(
                    DomainCoverageTier::rollup(DomainCoverageTier::rollup(a, b), c),
                    DomainCoverageTier::rollup(a, DomainCoverageTier::rollup(b, c)),
                    "associative ({a:?}, {b:?}, {c:?})"
                );
            }
        }
    }
    assert_eq!(
        DomainCoverageTier::rollup(DomainCoverageTier::None, DomainCoverageTier::None),
        DomainCoverageTier::None
    );
    assert_eq!(
        DomainCoverageTier::rollup(DomainCoverageTier::Mapped, DomainCoverageTier::Mapped),
        DomainCoverageTier::Mapped
    );
    for (a, b) in [
        (DomainCoverageTier::Mapped, DomainCoverageTier::None),
        (DomainCoverageTier::None, DomainCoverageTier::Mapped),
        (DomainCoverageTier::Partial, DomainCoverageTier::None),
        (DomainCoverageTier::None, DomainCoverageTier::Partial),
        (DomainCoverageTier::Partial, DomainCoverageTier::Mapped),
        (DomainCoverageTier::Mapped, DomainCoverageTier::Partial),
        (DomainCoverageTier::Partial, DomainCoverageTier::Partial),
    ] {
        assert_eq!(
            DomainCoverageTier::rollup(a, b),
            DomainCoverageTier::Partial,
            "mixed ({a:?}, {b:?}) -> Partial"
        );
    }
    let insulin_b = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Deep,
        domains: DomainCoverageTier::Mapped,
        structure_3d: Structure3dCoverageTier::Full,
    };
    let insulin_a = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Deep,
        domains: DomainCoverageTier::None,
        structure_3d: Structure3dCoverageTier::Full,
    };
    assert_eq!(
        EvidenceCoverageDto::rollup_min([insulin_b, insulin_a]).domains,
        DomainCoverageTier::Partial
    );
    assert_eq!(
        EvidenceCoverageDto::rollup_min([insulin_a, insulin_b]).domains,
        DomainCoverageTier::Partial
    );
}

fn assert_structure_3d_coverage_boundaries() {
    use crate::dto::Structure3dCoverageConstraint as C;
    for (q, t, constraint, expected) in [
        (None, None, C::Unconstrained, Structure3dCoverageTier::None),
        (
            Some(0),
            Some(100),
            C::Unconstrained,
            Structure3dCoverageTier::None,
        ),
        (
            Some(1),
            Some(100),
            C::Unconstrained,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(19),
            Some(100),
            C::Unconstrained,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(79),
            Some(100),
            C::Unconstrained,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(96),
            Some(36),
            C::Unconstrained,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(100),
            Some(100),
            C::SevereTruncation,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(100),
            Some(100),
            C::MultidomainComposite,
            Structure3dCoverageTier::Partial,
        ),
        (
            Some(80),
            Some(80),
            C::Unconstrained,
            Structure3dCoverageTier::Full,
        ),
        (
            Some(100),
            Some(100),
            C::Unconstrained,
            Structure3dCoverageTier::Full,
        ),
    ] {
        assert_eq!(
            Structure3dCoverageTier::from_bidirectional_coverage_pct(q, t, constraint),
            expected
        );
    }
}

#[test]
fn wave5b_unrelated_explicit_pin_never_fabricates_homology_coverage() {
    // INV-W5B-ALIGNED-CLADE-COVERAGE-8: pinning an unrelated deep cluster must keep
    // homolog_count == 0 and evidence_coverage.homology == None.
    let fam_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DeepFam\n#=GF AC PF99001.1\n");
    for i in 0..40usize {
        use std::fmt::Write as _;
        let mut s = fam_seq.as_bytes().to_vec();
        let slen = s.len();
        s[i % slen] = b"ACDEFGHIKLMNPQRSTVWY"[(i * 7) % 20];
        let _ = writeln!(
            sto,
            "S{i:02}/1-{} {}",
            s.len(),
            String::from_utf8(s).expect("utf8")
        );
    }
    sto.push_str("//\n");
    let vh = open_sto_vault(&sto);

    let unrelated = "MWCHYNFQPK".repeat(14);
    let mut q = ConstructAuditQuery::new(&unrelated);
    q.cluster_selector = Some(ClusterSelector::ById(
        pvault_core::types::ClusterId::new(0).expect("cid"),
    ));
    let rep = vh.service.audit_construct(&q).expect("audit unrelated pin");
    assert_eq!(rep.chains[0].homolog_count, 0);
    assert_eq!(
        rep.chains[0].evidence_coverage.homology,
        HomologyCoverageTier::None
    );
    assert_eq!(rep.evidence_coverage.homology, HomologyCoverageTier::None);
    assert!(
        rep.observations
            .iter()
            .any(|o| o.code == AuditObservationCode::ClusterHomologyMismatch),
        "expected CLUSTER_HOMOLOGY_MISMATCH observation"
    );

    // Wire JSON must contain zero retired keys (status, issues, checks, remediation, net_charge_ph74 on chain)
    let wire = serde_json::to_value(&rep).expect("serialize report");
    for retired in [
        "status",
        "issues",
        "checks",
        "error_count",
        "warning_count",
        "info_count",
        "pass_count",
    ] {
        assert!(wire.get(retired).is_none(), "retired top key '{retired}'");
    }
    let ch0 = &wire["chains"][0];
    assert!(ch0.get("status").is_none());
    assert!(ch0.get("net_charge_ph74").is_none());
    assert!(ch0["buffer_audit"]["net_charge_ph74"].is_number());

    // Summary projection preserves evidence_coverage verbatim
    let mut sum = rep.clone();
    project_report_for_detail(&mut sum, AuditDetailLevel::Summary, false);
    assert_eq!(sum.evidence_coverage, rep.evidence_coverage);
    assert_eq!(
        sum.chains[0].evidence_coverage,
        rep.chains[0].evidence_coverage
    );
}

#[test]
fn wave5b_multi_site_spans_sorted_deduped_and_bounded() {
    // 1. normalize_finding_spans sorts, deduplicates, and caps at MAX_FINDING_SPANS (64)
    let mut raw = Vec::new();
    for pos in (1u16..=80).rev() {
        raw.push(cspan(pos, pos));
        raw.push(cspan(pos, pos));
    }
    let norm = normalize_finding_spans(raw);
    assert_eq!(norm.len(), MAX_FINDING_SPANS);
    assert_eq!(norm[0], cspan(1, 1));
    assert_eq!(norm[MAX_FINDING_SPANS - 1], cspan(64, 64));

    // 2. Multi-TM cytosolic construct emits ALL TM spans on TM_IN_CYTOSOLIC
    let res: Vec<_> = "G"
        .repeat(120)
        .bytes()
        .filter_map(pvault_core::types::Residue::from_ascii)
        .collect();
    let mut ch = make_minimal_chain_dto(&res);
    ch.tm_helices = 2;
    let mut spec = TestDiagFixtureSpec::new(&ch).intent(ConstructCompartmentIntent::Cytosolic);
    spec.tm_spans = vec![cspan(20, 42), cspan(70, 92)];
    let emissions = spec.emit_raw();
    let tm_conflict = emissions
        .iter()
        .filter_map(|e| e.as_conflict())
        .find(|c| c.code == AuditConflictCode::TmInCytosolic)
        .expect("TM_IN_CYTOSOLIC conflict");
    assert_eq!(tm_conflict.spans, vec![cspan(20, 42), cspan(70, 92)]);

    // 3. Multiple exposed free Cys + multiple structural disulfides emit ALL spans
    let mut ch3d = ChainViabilityDto::new_stub(
        1,
        None,
        "multi_cys".to_owned(),
        120,
        EvidenceCoverageDto {
            homology: HomologyCoverageTier::Deep,
            domains: DomainCoverageTier::Mapped,
            structure_3d: Structure3dCoverageTier::Full,
        },
    );
    ch3d.cys_count = 6;
    ch3d.surface_audit = Some(ChainSurfaceAuditDto {
        folded_surface_residues_count: 100,
        disulfide_pairs: vec![
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(10).expect("pos"),
                res_j_1based: ConstructPos1::new(40).expect("pos"),
                cb_distance_a: 3.8,
                ca_distance_a: 5.4,
            },
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(60).expect("pos"),
                res_j_1based: ConstructPos1::new(90).expect("pos"),
                cb_distance_a: 3.9,
                ca_distance_a: 5.5,
            },
        ],
        disulfide_pairs_total_count: 2,
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: ConstructPos1::new(25).expect("pos"),
                hse_up: 3,
                coord_8a: 4,
            },
            ExposedFreeCysDto {
                residue_1based: ConstructPos1::new(85).expect("pos"),
                hse_up: 2,
                coord_8a: 5,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        template_coverage_pct: Some(100),
        ..ChainSurfaceAuditDto::default()
    });
    let em3d = TestDiagFixtureSpec::new(&ch3d)
        .intent(ConstructCompartmentIntent::Cytosolic)
        .emit_raw();
    let ss_c = em3d
        .iter()
        .filter_map(|e| e.as_conflict())
        .find(|c| c.code == AuditConflictCode::DisulfideInCytosolic)
        .expect("DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(ss_c.spans, vec![cspan(10, 40), cspan(60, 90)]);
}

#[test]
fn wave5b_ambiguous_x_chain_abstains_mw_da_and_exact_mass() {
    let sto =
        "# STOCKHOLM 1.0\n#=GF ID Dummy\n#=GF AC PF99002.1\nA1/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let vh = open_sto_vault(sto);
    let seq_with_x = "MKTAYIAKQRQIXSFVKSHFSRQLEERLGLIEVQAPIL";
    let q = ConstructAuditQuery::new(seq_with_x);
    let rep = vh.service.audit_construct(&q).expect("audit X seq");
    let ch = &rep.chains[0];
    let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
    assert!(cp.expressed_mw_da.is_none());
    assert!(cp.mature_mw_da.is_none());
    assert!(cp.expressed_pi.is_none());
    assert!(cp.expressed_charge_ph74.is_none());
    assert!(cp.mature_pi.is_none());
    assert!(cp.mature_charge_ph74.is_none());
    assert!(ch.buffer_audit.is_none());
    assert!(ch.exact_mass.is_none());
    assert!(
        rep.skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::BufferCheckSkipped),
        "X-containing chain must emit BUFFER_CHECK_SKIPPED"
    );
    assert!(
        !rep.observations
            .iter()
            .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
        "X-containing chain must never emit ISOELECTRIC_CRASH_PH74"
    );
    let amb = rep
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::AmbiguousResidueDetected)
        .expect("AMBIGUOUS_RESIDUE_DETECTED");
    assert_eq!(
        amb.spans,
        vec![ConstructSpan1::from_raw_1based(13, 13).expect("span")]
    );
}
