//! Wave 9 `.p3d`-Backed Property-Based Verification Suites (`INV-W9-LEDGER-DERIVED-1` through
//! `INV-W9-DNA-FINALIZER-10`).
//!
//! Covers all 4 mandatory Wave 9 property suites:
//! 1. **Truncation & Stub Monotonicity Sweep + Standalone Sibling Domain Non-FP**:
//!    N-terminal truncation sweep `k in 12..=195` on a folded globular metalloenzyme template
//!    (3-His `ZN` active site via `PV3DCOF2`), plus a 2-domain crystal control verifying auditing
//!    the non-metal sibling domain emits zero false `EXCISED_METAL_OR_CATALYTIC_SITE`.
//! 2. **Tandem Repeat `k = 2..=5` Composite 3D Conservation + Mixed-Resolution `abstained_low_res_mask`**:
//!    Sweeps `k = 2..=5` tandem repeats of a folded disulfide-bearing domain and verifies
//!    `projected_domains.len() == k`, `disulfide_pairs_total_count == 2 * k`, and exact 7-bucket
//!    cysteine conservation, plus mixed-resolution `Cysteine3dPartition` disjoint accounting.
//! 3. **3D Multimer Independence & Template-Ranking Determinism**:
//!    Sweeps chain permutations (`[A, B]` vs `[B, A]`) of unrelated soluble monomers with no shared
//!    co-complex and verifies chain B's `primary_template` / `surface_audit.template_accession` is
//!    invariant to co-submitting A (fixing `p53` vs `Lysozyme:p53`).
//! 4. **Adversarial Alphabet, `host: None`, `emit_dna`, & Cross-Tool `lookup` vs `evaluate` SP Parity**:
//!    Sweeps non-canonical alphabet inputs, `host` (`None | Some(...)`), `emit_dna`, and verifies
//!    `AbortedAmbiguousInput` skipped bijection, `host: None` abstention, and live `lookup` vs
//!    `evaluate_construct` SP parity on `Predicted` rows.

use crate::audit_ledger::{AuditCheckStatus, AuditScope};
use crate::cys_partition::{Cysteine3dPartition, Cysteine3dPartitionInput};
use crate::dto::{
    ConstructAuditQuery, ConstructNoveltyStatus, DnaEmitMode, Structure3dCoverageTier,
};
use crate::tests::fixtures::assert_coherent;
use crate::{AuditConflictCode, AuditSkippedCode, VaultAuditExt};
use proptest::prelude::*;
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost};
use pvault_core::types::{
    CofactorCode, ConstructPos1, ConstructSpan1, P3dLigandContactInput, Residue,
};
use pvault_query::reader::LookupQuery;
use pvault_query::service::{LookupEnrichment, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_test_utils::{
    GlobularLobeLayout, LigandContactSpec, TestBackboneGeometry, TestP3dChainSpec,
    build_dense_globular_lobe, fill_compact_globular_span, make_lig_contact, parse_res,
    place_atom_with_cb, synthesize_compact_globular_backbone, write_p3d_vault_with_ligands,
    write_stockholm_pvault,
};
use std::sync::OnceLock;

struct Wave9FixtureHandle {
    _tmp: tempfile::TempDir,
    service: VaultService<LocalMmapStorage>,
}

/// Deterministic 200-aa globular metalloenzyme sequence (diverse AA composition, 0 Cys,
/// catalytic `ZN` His triad at 0-based `93`, `95`, `118` -> 1-based `94`, `96`, `119`).
const ZN_ENZYME_200: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVV",
    "DVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTP"
);

/// Independent 110-aa globular sibling domain (0 Cys, distinct sequence & fold from `ZN_ENZYME_200`).
const SIBLING_DOMAIN_110: &str = concat!(
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "ADEFGHIKLMNPQRSTVWYADEFGHIKLMNPQRS"
);

/// 110-aa folded monomer containing 2 intrachain disulfide pairs (4 Cys: 12-40, 58-92) for tandem repeats.
const REPEAT_DOMAIN_110: &str = concat!(
    "MKVFGRALAAAMKRHGLDNYRGYSLGNWVAAAKFESNFNTQATNRNTDGSTDYGILQINSRWWNDGRTPGSRNLNIPSAL",
    "LSSDITASVNAKKIVSDGNGMNAWVAWRNR"
);

fn repeat_domain_seq_with_4_cys() -> String {
    let mut bytes = REPEAT_DOMAIN_110.as_bytes().to_vec();
    for idx in [11usize, 39, 57, 91] {
        bytes[idx] = b'C';
    }
    String::from_utf8(bytes).expect("ascii")
}

/// Generates a compact globular 3D backbone (packed 4x4 serpentine lobe via `place_atom_with_cb`)
/// shifted by `origin` so DOMAK treats it as a single well-packed globular domain through `NeRF` v2.
fn make_compact_globular_atoms(len: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    build_dense_globular_lobe(len, origin, GlobularLobeLayout::SerpentineGrid4x4)
}

/// Generates a compact globular backbone where each specified `(i, j)` pair has exact disulfide
/// geometry (`Cβ-Cβ = 3.8 Å`, valid local backbone frame via `place_atom_with_cb`).
#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic disulfide pair indices <= 8 fit f32 exactly"
)]
fn make_disulfide_globular_atoms(
    len: usize,
    pairs: &[(usize, usize)],
) -> Vec<BackboneResidueAtoms> {
    let mut atoms = make_compact_globular_atoms(len, [0.0, 0.0, 0.0]);
    for (p_idx, &(i, j)) in pairs.iter().enumerate() {
        let x0 = 200.0 + (p_idx as f32) * 30.0;
        atoms[i] = place_atom_with_cb([x0, 0.0, 0.0]);
        atoms[j] = place_atom_with_cb([x0 + 3.8, 0.0, 0.0]);
    }
    atoms
}

fn zn_truncation_fixture() -> &'static Wave9FixtureHandle {
    static FIX: OnceLock<Wave9FixtureHandle> = OnceLock::new();
    FIX.get_or_init(|| {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID ZN_ENZYME\n#=GF AC PF99901.1\nZN_WT/1-200 {ZN_ENZYME_200}\n//\n"
        );
        let reader = write_stockholm_pvault(tmp.path(), "zn_trunc", &sto).expect("pvault");

        let zn_atoms = synthesize_compact_globular_backbone(&parse_res(ZN_ENZYME_200));
        let zn_chain = TestP3dChainSpec::new("4QK3_A", ZN_ENZYME_200)
            .secondary("4QK3_A")
            .resolution(1.5)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(zn_atoms))
            .cofactors(vec![CofactorCode::from_ascii_const(b"ZN")], vec![105, 106, 109])
            .try_build()
            .expect("zn_chain");
        let zn_lig: Vec<P3dLigandContactInput> = vec![make_lig_contact(LigandContactSpec {
            code: CofactorCode::from_ascii_const(b"ZN"),
            donor_atom_count: 3,
            cys_donors: 0,
            his_asp_glu_donors: 3,
            min_dist_tenth_a: 21,
            flags: 0,
            contact_positions: vec![105, 106, 109],
        })];

        // 2-domain template: Domain A (`1..=110` with ZN at 105/106/109) + 15-aa extended linker
        // (~51 Å real NeRF-exact separation) + Domain B (`126..=235`, no metal).
        let dom_a_seq = &ZN_ENZYME_200[..110];
        let linker_15 = "GGGGSGGGGSGGGGS";
        let full_two_dom = format!("{dom_a_seq}{linker_15}{SIBLING_DOMAIN_110}");
        let ext = (
            -135.0_f32.to_radians(),
            135.0_f32.to_radians(),
            std::f32::consts::PI,
        );
        let mut two_angles = vec![ext; full_two_dom.len()];
        fill_compact_globular_span(&mut two_angles, 0, dom_a_seq.len());
        let dom_b_start = dom_a_seq.len() + linker_15.len();
        fill_compact_globular_span(&mut two_angles, dom_b_start, full_two_dom.len());
        let two_atoms = synthesize_ideal_backbone(&parse_res(&full_two_dom), &two_angles);
        let two_dom_chain = TestP3dChainSpec::new("7TWO_A", &full_two_dom)
            .secondary("7TWO_A")
            .resolution(1.7)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(two_atoms))
            .cofactors(vec![CofactorCode::from_ascii_const(b"ZN")], vec![105, 106, 109])
            .try_build()
            .expect("two_dom_chain");
        let two_dom_lig: Vec<P3dLigandContactInput> = vec![make_lig_contact(LigandContactSpec {
            code: CofactorCode::from_ascii_const(b"ZN"),
            donor_atom_count: 3,
            cys_donors: 0,
            his_asp_glu_donors: 3,
            min_dist_tenth_a: 21,
            flags: 0,
            contact_positions: vec![105, 106, 109],
        })];

        let p3d = write_p3d_vault_with_ligands(
            tmp.path(),
            "zn_trunc",
            vec![(zn_chain, zn_lig), (two_dom_chain, two_dom_lig)],
        )
        .expect("p3d");
        Wave9FixtureHandle {
            _tmp: tmp,
            service: VaultService::new(reader).with_structure_vault(p3d),
        }
    })
}

fn tandem_repeat_fixture() -> &'static Wave9FixtureHandle {
    static FIX: OnceLock<Wave9FixtureHandle> = OnceLock::new();
    FIX.get_or_init(|| {
        let tmp = tempfile::tempdir().expect("tempdir");
        let rep_seq = repeat_domain_seq_with_4_cys();
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID REP_DOM\n#=GF AC PF99902.1\nREP_WT/1-110 {rep_seq}\n//\n"
        );
        let reader = write_stockholm_pvault(tmp.path(), "rep", &sto).expect("pvault");
        let atoms = make_disulfide_globular_atoms(rep_seq.len(), &[(11, 39), (57, 91)]);
        let chain = TestP3dChainSpec::new("2REP_A", &rep_seq)
            .secondary("2REP_A")
            .resolution(1.4)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(atoms))
            .try_build()
            .expect("rep_chain");
        let p3d = write_p3d_vault_with_ligands(tmp.path(), "rep", vec![(chain, Vec::new())])
            .expect("p3d");
        Wave9FixtureHandle {
            _tmp: tmp,
            service: VaultService::new(reader).with_structure_vault(p3d),
        }
    })
}

fn multimer_independence_fixture() -> &'static Wave9FixtureHandle {
    static FIX: OnceLock<Wave9FixtureHandle> = OnceLock::new();
    FIX.get_or_init(|| {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FAM_A\n#=GF AC PF99903.1\nA_WT/1-200 {ZN_ENZYME_200}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FAM_B\n#=GF AC PF99904.1\nB_WT/1-110 {SIBLING_DOMAIN_110}\n//\n"
        );
        let reader = write_stockholm_pvault(tmp.path(), "indep", &sto).expect("pvault");
        let atoms_a = make_compact_globular_atoms(ZN_ENZYME_200.len(), [0.0, 0.0, 0.0]);
        let atoms_b = make_compact_globular_atoms(SIBLING_DOMAIN_110.len(), [0.0, 0.0, 0.0]);
        let ch_a = TestP3dChainSpec::new("1AAA_A", ZN_ENZYME_200)
            .secondary("1AAA_A")
            .resolution(1.6)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(atoms_a))
            .try_build()
            .expect("ch_a");
        let ch_b = TestP3dChainSpec::new("2BBB_A", SIBLING_DOMAIN_110)
            .secondary("2BBB_A")
            .resolution(1.5)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(atoms_b))
            .try_build()
            .expect("ch_b");
        let p3d = write_p3d_vault_with_ligands(
            tmp.path(),
            "indep",
            vec![(ch_a, Vec::new()), (ch_b, Vec::new())],
        )
        .expect("p3d");
        Wave9FixtureHandle {
            _tmp: tmp,
            service: VaultService::new(reader).with_structure_vault(p3d),
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Suite 1: Truncation & stub monotonicity (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-CMM-1`).
    #[test]
    fn prop_wave9_suite1_truncation_stub_monotonicity(k in 12usize..=195) {
        let fix = zn_truncation_fixture();
        let prefix = &ZN_ENZYME_200[..k];
        let fasta = format!(">trunc_{k}\n{prefix}\n");
        let rep = fix
            .service
            .audit_construct(&ConstructAuditQuery::new(&fasta))
            .expect("truncation audit");
        assert_coherent(&rep, &format!("trunc_{k}"));

        // Bidirectional coverage bar: k <= 140 (<= 70% target cov of 200 aa) can NEVER be
        // `AlreadySolved` or `structure_3d: Full`.
        if k <= 140 {
            prop_assert_ne!(
                rep.novelty_status,
                ConstructNoveltyStatus::AlreadySolved,
                "k={}/200 must not classify as AlreadySolved",
                k
            );
            prop_assert_ne!(
                rep.chains[0].evidence_coverage.structure_3d,
                Structure3dCoverageTier::Full,
                "k={}/200 must not classify as structure_3d=Full",
                k
            );
        }
        // When k >= 20 and k < 94 (all 3 catalytic ZN His donors 94/96/119 excised):
        // EXCISED_METAL_OR_CATALYTIC_SITE MUST fire!
        if (20..94).contains(&k) {
            prop_assert!(
                rep.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite),
                "k={} excised all 3 ZN His donors without EXCISED_METAL_OR_CATALYTIC_SITE: {:?}",
                k,
                rep.conflicts
            );
        }
    }

    /// Suite 2: Tandem repeat `k = 2..=5` composite 3D conservation (`INV-W9-CYS-DISJOINT-5`).
    #[test]
    fn prop_wave9_suite2_tandem_repeat_composite_conservation(k in 2usize..=5) {
        let fix = tandem_repeat_fixture();
        let unit = repeat_domain_seq_with_4_cys();
        let seq = vec![unit.as_str(); k].join("GGGGS");
        let fasta = format!(">repeat_{k}x\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        let rep = fix.service.audit_construct(&q).expect("repeat audit");
        assert_coherent(&rep, &format!("repeat_{k}x"));

        let surf = rep.chains[0]
            .surface_audit
            .as_ref()
            .expect("repeat surface_audit");
        prop_assert_eq!(
            surf.projected_domains.len(),
            k,
            "k={} tandem repeats must project k distinct domains: {:?}",
            k,
            surf.projected_domains
        );
        prop_assert_eq!(
            usize::from(surf.disulfide_pairs_total_count),
            2 * k,
            "k={} tandem repeats must conserve all 2*k intrachain disulfides",
            k
        );
        prop_assert_eq!(usize::from(surf.mature_cys_count), 4 * k);
        prop_assert_eq!(surf.unmodeled_mature_cys_count, 0);
    }

    /// Suite 3: 3D multimer independence & permutation invariance (`INV-W9-SPINE-ACYCLIC-6`).
    #[test]
    fn prop_wave9_suite3_multimer_independence(swap in any::<bool>()) {
        let fix = multimer_independence_fixture();
        let solo_b = fix
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">B\n{SIBLING_DOMAIN_110}\n")))
            .expect("solo B");
        assert_coherent(&solo_b, "solo_b");

        let pair_fa = if swap {
            format!(">B\n{SIBLING_DOMAIN_110}\n>A\n{ZN_ENZYME_200}\n")
        } else {
            format!(">A\n{ZN_ENZYME_200}\n>B\n{SIBLING_DOMAIN_110}\n")
        };
        let pair_rep = fix
            .service
            .audit_construct(&ConstructAuditQuery::new(&pair_fa))
            .expect("pair audit");
        assert_coherent(&pair_rep, "pair_ab");

        let b_idx = usize::from(!swap);
        prop_assert_eq!(
            &pair_rep.chains[b_idx].primary_template,
            &solo_b.chains[0].primary_template,
            "Co-submitting unrelated chain A must never change chain B primary_template"
        );
        prop_assert_eq!(
            pair_rep.chains[b_idx]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            solo_b.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
        );
    }

    /// Suite 4: Adversarial alphabet, `host: None`, and `emit_dna` abstention (`INV-W9-HOST-EXPLICIT-3`).
    #[test]
    fn prop_wave9_suite4_adversarial_host_and_emit_dna(
        host_idx in 0usize..5,
        emit_dna in any::<bool>(),
        use_ambiguous in any::<bool>(),
    ) {
        let fix = multimer_independence_fixture();
        let hosts: [Option<ExpressionHost>; 5] = [
            None,
            Some(ExpressionHost::EColi),
            Some(ExpressionHost::Mammalian),
            Some(ExpressionHost::Insect),
            Some(ExpressionHost::Yeast),
        ];
        let host = hosts[host_idx];
        let seq = if use_ambiguous {
            "MAWYGCKDRHEUOXBZJ"
        } else {
            SIBLING_DOMAIN_110
        };
        let mut q = ConstructAuditQuery::new(seq);
        q.host = host;
        q.emit_dna = DnaEmitMode::from_bool(emit_dna);
        let rep = fix.service.audit_construct(&q).expect("adversarial audit");
        assert_coherent(&rep, "suite4");

        if host.is_none() {
            prop_assert!(rep.has_skipped_code(AuditSkippedCode::HostCompatibilitySkipped));
            if emit_dna && !use_ambiguous {
                prop_assert!(rep.has_skipped_code(AuditSkippedCode::DnaOptimizationSkipped));
                let opt = rep
                    .dna
                    .as_ref()
                    .and_then(|d| d.chains.first())
                    .and_then(|c| c.optimization.as_ref());
                prop_assert!(opt.is_none(), "emit_dna=true with host=None must abstain cleanly");
            }
        }
        if use_ambiguous && rep.audit_scope == AuditScope::AbortedAmbiguousInput {
            prop_assert!(rep.skipped_count >= 5);
        }
    }
}

#[test]
fn wave9_suite1_standalone_sibling_domain_emits_zero_false_excised_metal_conflict() {
    let fix = zn_truncation_fixture();
    let fasta = format!(">SiblingDomB\n{SIBLING_DOMAIN_110}\n");
    let rep = fix
        .service
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("sibling domain audit");
    assert_coherent(&rep, "standalone_sibling");
    assert!(
        !rep.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite),
        "Auditing standalone non-metal sibling domain of a 2-domain crystal must NOT fire EXCISED_METAL_OR_CATALYTIC_SITE: {:?}",
        rep.conflicts
    );
}

#[test]
fn wave9_suite2_mixed_resolution_abstained_low_res_cys_partition_exact_conservation() {
    let mut seq = vec![Residue::A; 35];
    for p in [4usize, 9, 14, 19, 24, 29] {
        seq[p] = Residue::C;
    }
    let mut modeled = vec![true; 35];
    modeled[4] = false; // pos 5 unmodeled
    let mut abstained = vec![false; 35];
    abstained[24] = true; // pos 25 low-res abstained

    let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &seq,
        mature_span: ConstructSpan1::from_raw_1based(1, 35).expect("span"),
        modeled_mask: &modeled,
        abstained_low_res_mask: &abstained,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &[false; 35],
        raw_disulfide_pairs: &[DisulfideCysPairDto {
            res_i_1based: ConstructPos1::new(10).expect("p"),
            res_j_1based: ConstructPos1::new(15).expect("p"),
            cb_distance_a: 3.8,
            ca_distance_a: 5.4,
        }],
        ambiguous_cryoem_disulfide_pairs: &[],
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[ExposedFreeCysDto {
            residue_1based: ConstructPos1::new(20).expect("p"),
            hse_up: 3,
            coord_8a: 6,
        }],
        redox_scope: &crate::cys_partition::RedoxCxxcScope::chain_wide(
            crate::cys_partition::RedoxCxxcPolicy::NonRedoxFold,
        ),
    });
    assert_eq!(part.mature_cys_count, 6);
    assert_eq!(part.unmodeled_mature_cys_count, 1);
    assert_eq!(part.disulfide_pairs_total_count, 1);
    assert_eq!(part.exposed_free_cysteines_total_count, 1);
    assert_eq!(part.abstained_free_cysteines_count, 1);
    assert_eq!(part.buried_free_cysteines_count, 1);
    assert_eq!(part.metal_coordinated_cysteines_count, 0);
    assert_eq!(part.interchain_disulfide_cysteines_count, 0);
    assert_eq!(
        part.disulfide_pairs_total_count * 2
            + part.interchain_disulfide_cysteines_count
            + part.metal_coordinated_cysteines_count
            + part.exposed_free_cysteines_total_count
            + part.buried_free_cysteines_count
            + part.abstained_free_cysteines_count
            + part.unmodeled_mature_cys_count,
        part.mature_cys_count
    );
}

#[test]
fn wave9_suite4_lookup_vs_evaluate_live_sp_parity_on_predicted_vault() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sp_seq = concat!(
        "MKALIVLGLVLLSVTVQGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW",
        "WCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
    );
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LYSC_PRED\n#=GF AC PF99905.1\nPRED_LYSC/1-{} {sp_seq}\n//\n",
        sp_seq.len()
    );
    let reader = write_stockholm_pvault(tmp.path(), "pred_sp", &sto).expect("pvault");
    let svc = VaultService::new(reader);

    let rows = svc
        .lookup(
            LookupQuery::ExactAccession("PRED_LYSC"),
            LookupEnrichment::ExactBiophysics,
        )
        .expect("lookup");
    assert_eq!(rows.len(), 1);
    let evaluated = svc
        .audit_construct(&ConstructAuditQuery::new(sp_seq))
        .expect("evaluate");
    assert_coherent(&evaluated, "lookup_vs_eval_sp");
    assert_eq!(
        rows[0].biophysics.has_signal_peptide, evaluated.chains[0].has_signal_peptide,
        "lookup_accession and evaluate_construct must agree on predicted Sec/SPI signal peptide"
    );
    assert_eq!(
        evaluated.audit_checks.leader_and_host,
        if evaluated.has_conflict_code(AuditConflictCode::SignalPeptideInCytosolic) {
            AuditCheckStatus::Conflict
        } else {
            AuditCheckStatus::NotEvaluated
        }
    );
}

#[test]
fn wave9_r1_mixed_multimer_short_circuited_chain_downgrades_all_downstream_modalities() {
    let fix = multimer_independence_fixture();
    let fasta = format!(">ValidChain\n{SIBLING_DOMAIN_110}\n>AbortedChain\nMAWYGCKDRHEUOXBZJ\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.host = Some(ExpressionHost::EColi);
    let rep = fix.service.audit_construct(&q).expect("mixed multimer");
    assert_coherent(&rep, "mixed_multimer_short_circuit");
    assert_eq!(rep.audit_scope, AuditScope::MultimerConstructFull);
    for modality in [
        crate::audit_ledger::AuditCheckModality::LeaderAndHost,
        crate::audit_ledger::AuditCheckModality::CleavageAndProteases,
        crate::audit_ledger::AuditCheckModality::TopologyAndFold,
        crate::audit_ledger::AuditCheckModality::DisulfidesAndSurface3d,
        crate::audit_ledger::AuditCheckModality::CofactorsAndMetals,
        crate::audit_ledger::AuditCheckModality::BufferAndPi,
        crate::audit_ledger::AuditCheckModality::MutationalFitness,
        crate::audit_ledger::AuditCheckModality::QuaternaryAndAssembly,
    ] {
        let status = rep
            .audit_checks
            .get(modality)
            .expect("multimer ledger modality present");
        assert!(
            matches!(
                status,
                AuditCheckStatus::Partial
                    | AuditCheckStatus::NotEvaluated
                    | AuditCheckStatus::Conflict
            ),
            "mixed multimer with short-circuited chain must downgrade {modality:?} (got {status:?})"
        );
    }
    assert_eq!(
        rep.audit_checks.quaternary_and_assembly,
        Some(AuditCheckStatus::NotEvaluated),
        "valid chain + aborted chain (<2 valid 1D chains) must mark quaternary_and_assembly as NotEvaluated"
    );
    assert_eq!(
        rep.audit_checks.leader_and_host,
        AuditCheckStatus::Partial,
        "valid chain + aborted chain under explicit host must mark leader_and_host as Partial"
    );
}
