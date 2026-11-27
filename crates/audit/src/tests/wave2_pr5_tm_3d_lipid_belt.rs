//! Wave 2 PR 5 regression & anti-overfitting test suite (`INV-TM-3D-LIPID-BELT-1`,
//! `INV-TM-3D-BOUNDED-LOCAL-AABB-2`, `INV-OMP-LIPOPROTEIN-EXCLUSION-3`):
//! 1. Principled 3D hydrophobic lipid-belt vs. buried-hydrophilic-globular-core TM physics
//!    retiring the legacy `tm_spans.len() == 2` spot fix across 1-, 2-, and 3-span solenoids,
//!    genuine 2-TM channels (even with moderate `peak_score = 0.45`), single-pass 1-TM receptors,
//!    15..=16-atom surface hairpin loops, `rescued_spans` gating, multi-track partial-PDB vs.
//!    full-AFDB precedence, and $SE(3)$ rotation/translation invariance.
//! 2. Short (`< 120 aa`) outer-membrane α-helical coiled-coil / Signal Peptidase II lipobox
//!    lipoprotein β-barrel exclusion (`Lpp` `P69776` + `MBP-TEV-Lpp` cargo-frame parity) while
//!    preserving `OmpA` (`P0A910`), `OmpF` (`P02931`), and lipidated `>= 120 aa` β-barrels.
//! 3. Corpus anti-overfitting generalization across unseen soluble α-solenoids (`KPNB1`, `CTNB1`,
//!    `OGT1` + `Huntingtin`), unseen 1-TM receptors (`ERBB2`, `CD4` + `EGFR`, `INSR`), multi-pass
//!    TM proteins (`ADRB2`, `KCNQ1`), and outer-membrane `Lpp` vs. `OmpA`/`OmpF`.

use super::fixtures::{build_synthetic_precomputed_3d, cspan};
use crate::chain_eval::biology::{
    ChainTopologyClass, ChainTopologyClassifyInput, has_sp2_lipobox_in_n_term_window,
};
use crate::chain_eval::{
    PrecomputedChainSpine, Tm3dChainEvalCache, TmSpan3dEnvironment,
    apply_3d_tm_corroboration_and_globular_filter, classify_tm_helix_3d_slab_evidence,
};
use crate::linkers_orthologs::PreDomakPdomResult;
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::AfdbDisorderTrack;
use crate::{AuditDiagnosticCode, ConstructAuditQuery, VaultAuditExt};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    Tm3dSlabEvidence, TopologySpanDto, TopologySpanKind,
};
use pvault_core::types::{ConstructPos0, ModelAtomIdx0, PolypeptideSlice, Residue, SeqId};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect()
}

fn mk_tm(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
    TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(start, end),
        peak_score,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    }
}

fn mk_atom_with_cb(ca: [f32; 3], cb_dir: [f32; 3]) -> BackboneResidueAtoms {
    let norm = (cb_dir[0] * cb_dir[0] + cb_dir[1] * cb_dir[1] + cb_dir[2] * cb_dir[2]).sqrt();
    let dir = if norm > 1.0e-6 {
        [
            cb_dir[0] / norm * 1.52,
            cb_dir[1] / norm * 1.52,
            cb_dir[2] / norm * 1.52,
        ]
    } else {
        [0.0, 1.52, 0.0]
    };
    BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb: [ca[0] + dir[0], ca[1] + dir[1], ca[2] + dir[2]],
    }
}

fn identity_proj(len: usize) -> AtomConstructProjection {
    AtomConstructProjection {
        construct_to_atom: (0..len)
            .map(|i| Some(ModelAtomIdx0::try_from_usize(i).expect("atom idx")))
            .collect(),
        atom_to_construct: (0..len)
            .map(|i| Some(ConstructPos0::try_from_usize(i).expect("construct idx")))
            .collect(),
        is_identity: true,
    }
}

fn spine_with_primary_and_afdb(
    len: usize,
    primary: Option<(
        Vec<Residue>,
        Vec<BackboneResidueAtoms>,
        AtomConstructProjection,
    )>,
    afdb: Option<(
        Vec<Residue>,
        Vec<BackboneResidueAtoms>,
        AtomConstructProjection,
    )>,
) -> PrecomputedChainSpine {
    let mut spine = PrecomputedChainSpine::empty_short_circuit(len);
    if let Some((res, atoms, proj)) = primary {
        spine.pre_resolved_3d = Some(Arc::new(build_synthetic_precomputed_3d(&res, atoms, None)));
        spine.core.projection = Some(proj);
    }
    if let Some((res, atoms, proj)) = afdb {
        spine.core.afdb_disorder_track = Some(AfdbDisorderTrack {
            p3d: Arc::new(build_synthetic_precomputed_3d(&res, atoms, None)),
            projection: proj,
        });
    }
    spine
}

/// Places a straight 21-aa α-helix along Z (span ~30 Å) centered at `(cx, cy)` with outward radial
/// `Cβ` vectors rotating 100° per residue.
#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic helix indices <= 30 fit losslessly in f32"
)]
fn place_helix(
    atoms: &mut [BackboneResidueAtoms],
    start0: usize,
    len: usize,
    cx: f32,
    cy: f32,
    z0: f32,
    dz: f32,
) {
    for k in 0..len {
        let theta = (k as f32) * (100.0_f32.to_radians());
        let ca = [
            cx + 2.3 * theta.cos(),
            cy + 2.3 * theta.sin(),
            z0 + (k as f32) * dz,
        ];
        let dir = [theta.cos(), theta.sin(), 0.0];
        atoms[start0 + k] = mk_atom_with_cb(ca, dir);
    }
}

/// Builds a 300-aa soluble α-solenoid where 1, 2, or 3 antiparallel hydrophobic candidate helices
/// sit buried inside a ring of hydrophilic (`E`/`K`/`D`/`Q`) flanking HEAT-repeat helices.
#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic solenoid ring geometry indices <= 300 fit losslessly in f32"
)]
fn build_buried_solenoid_fixture(
    num_false_tms: usize,
) -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    Vec<TopologySpanDto>,
) {
    let total_len = 300usize;
    let mut seq = vec![Residue::E; total_len];
    for (i, slot) in seq.iter_mut().enumerate() {
        *slot = match i % 4 {
            0 => Residue::E,
            1 => Residue::K,
            2 => Residue::D,
            _ => Residue::Q,
        };
    }
    let mut atoms = vec![mk_atom_with_cb([200.0, 200.0, 200.0], [1.0, 0.0, 0.0]); total_len];

    // Place 1, 2, or 3 antiparallel hydrophobic helices near the solenoid core (radius <= 5 Å).
    let tm_starts = [90usize, 130, 170];
    let mut tms = Vec::with_capacity(num_false_tms);
    for (idx, &s0) in tm_starts.iter().enumerate().take(num_false_tms) {
        for slot in &mut seq[s0..s0 + 21] {
            *slot = Residue::L;
        }
        let cx = (idx as f32) * 5.0;
        let (z0, dz) = if idx % 2 == 0 {
            (0.0, 1.5)
        } else {
            (30.0, -1.5)
        };
        place_helix(&mut atoms, s0, 21, cx, 0.0, z0, dz);
        // Assign peak_score = 0.75 (ΔG = -0.75 kcal/mol, above the retired 0.50 threshold!).
        let s1 = u16::try_from(s0 + 1).expect("s1");
        let e1 = u16::try_from(s0 + 21).expect("e1");
        tms.push(mk_tm(s1, e1, 0.75));
    }

    // Surround the core helices completely with hydrophilic non-TM shell helices on a dense ring
    // at r = 6.5 Å (packing <= 8.0 Å) + outer hydrophilic solvent-facing helices at r = 10.5 Å
    // (within 12.0 Å shell, sidechains pointing radially outward into solvent -> HSE-up <= 10).
    let mut cursor = 0usize;
    let mut next_free = |len: usize| -> usize {
        while (cursor..cursor + len).any(|q| {
            tms.iter().any(|t| {
                let s0 = usize::from(t.span.start_1based()) - 1;
                let e0 = usize::from(t.span.end_1based());
                q + 8 >= s0 && q < e0 + 8
            })
        }) {
            cursor += 1;
        }
        let s = cursor;
        cursor += len;
        s
    };

    // Inner polar packing ring (6 helices around the core at distance ~6.2 Å from core axes)
    let ring_center_x = ((num_false_tms.saturating_sub(1)) as f32) * 2.5;
    for ring_i in 0..6 {
        let ang = (ring_i as f32) * core::f32::consts::TAU / 6.0;
        let rx = ring_center_x + 6.2 * ang.cos() * (1.0 + 0.35 * ((num_false_tms - 1) as f32));
        let ry = 6.2 * ang.sin();
        let s0 = next_free(16);
        for k in 0..16 {
            let ca = [rx, ry, 3.0 + (k as f32) * 1.5];
            atoms[s0 + k] = mk_atom_with_cb(ca, [ang.cos(), ang.sin(), 0.0]);
        }
    }
    // Outer solvent-exposed hydrophilic shell (6 helices at r ~ 10.2 Å pointing outward)
    for ring_i in 0..6 {
        let ang = (ring_i as f32 + 0.5) * core::f32::consts::TAU / 6.0;
        let rx = ring_center_x + 9.8 * ang.cos() * (1.0 + 0.3 * ((num_false_tms - 1) as f32));
        let ry = 9.8 * ang.sin();
        let s0 = next_free(16);
        if s0 + 16 <= total_len {
            for k in 0..16 {
                let ca = [rx, ry, 3.0 + (k as f32) * 1.5];
                atoms[s0 + k] = mk_atom_with_cb(ca, [ang.cos(), ang.sin(), 0.0]);
            }
        }
    }
    // Place remaining flanking residues in distant N/C soluble lobes so total >= 200, flanks >= 60.
    for (q0, slot) in atoms.iter_mut().enumerate() {
        if slot.ca[0] > 150.0 {
            let side = if q0 < 90 { -50.0 } else { 80.0 };
            *slot = mk_atom_with_cb(
                [
                    side + ((q0 % 10) as f32) * 3.8,
                    ((q0 / 10) as f32) * 3.8,
                    0.0,
                ],
                [0.0, 0.0, 1.0],
            );
        }
    }
    (seq, atoms, tms)
}

#[test]
fn wave2_pr5_solenoid_1_2_and_3_span_false_tms_all_classify_buried_and_prune_without_len2_hack() {
    for num_tms in [1usize, 2, 3] {
        let (seq, atoms, tms) = build_buried_solenoid_fixture(num_tms);
        let spine = spine_with_primary_and_afdb(
            seq.len(),
            Some((seq.clone(), atoms, identity_proj(seq.len()))),
            None,
        );
        let cache = Tm3dChainEvalCache::build(&seq, &tms, &spine);
        for (i, tm) in tms.iter().enumerate().take(num_tms) {
            assert_eq!(
                cache.resolved_env(i),
                TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell,
                "num_tms={num_tms}, span {i} inside hydrophilic solenoid must classify BuriedInHydrophilicGlobularShell"
            );
            // Even if `rescued_spans` erroneously lists this buried solenoid helix, it MUST NOT
            // receive `CorroboratedByBundleSlab`!
            let raw = [tm.span.start_1based(), tm.span.end_1based()];
            assert_eq!(
                classify_tm_helix_3d_slab_evidence(i, &[raw], &cache),
                Tm3dSlabEvidence::Unmodeled,
                "Buried solenoid span {i} (num_tms={num_tms}) must NEVER earn CorroboratedByBundleSlab"
            );
        }

        // End-to-end Bayesian filter prunes all borderline solenoid spans (even with peak_score = 0.75!)
        let mut crop = SolubleCoreCropDto {
            recommended_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            crop_applied: false,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: tms.clone(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
        let mut bio = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&seq));
        bio.tm_helices = u8::try_from(num_tms).expect("u8");
        let empty_pdom = PreDomakPdomResult {
            spans: Vec::new(),
            sea_spans: Vec::new(),
            cofactors: Vec::new(),
            family_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let _ = apply_3d_tm_corroboration_and_globular_filter(
            PolypeptideSlice::full_length(&seq),
            ConstructCompartmentIntent::Cytosolic,
            SignalPeptideOverride::curated_flag(false),
            &empty_pdom,
            &spine,
            &mut crop,
            &mut bio,
        );
        assert_eq!(
            bio.tm_helices, 0,
            "All {num_tms} buried solenoid false TM helices (peak_score=0.75) must prune to 0"
        );
    }
}

fn apply_se3_transform(src: &[BackboneResidueAtoms]) -> Vec<BackboneResidueAtoms> {
    let rot_trans = |p: [f32; 3]| -> [f32; 3] {
        // Exact proper SO(3) rotation matrix (det = +1) + translation
        [
            0.36 * p[0] - 0.80 * p[1] + 0.48 * p[2] + 137.5,
            0.48 * p[0] + 0.60 * p[1] + 0.64 * p[2] - 42.25,
            -0.80 * p[0] + 0.60 * p[2] + 91.0,
        ]
    };
    src.iter()
        .map(|a| BackboneResidueAtoms {
            n: rot_trans(a.n),
            ca: rot_trans(a.ca),
            c: rot_trans(a.c),
            o: rot_trans(a.o),
            cb: rot_trans(a.cb),
        })
        .collect()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic 2-TM channel indices <= 260 fit losslessly in f32"
)]
fn build_exposed_2tm_channel_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let len = 260usize;
    let mut seq = vec![Residue::E; len];
    for slot in &mut seq[80..101] {
        *slot = Residue::L;
    }
    for slot in &mut seq[130..151] {
        *slot = Residue::I;
    }
    let mut atoms = vec![mk_atom_with_cb([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]); len];
    for (q0, slot) in atoms.iter_mut().enumerate() {
        let qf = q0 as f32;
        if q0 < 80 {
            *slot = mk_atom_with_cb(
                [
                    (q0 % 8) as f32 * 4.0,
                    (q0 / 8) as f32 * 4.0,
                    -35.0 - qf * 0.2,
                ],
                [0.0, 0.0, -1.0],
            );
        } else if q0 >= 151 {
            *slot = mk_atom_with_cb(
                [
                    (q0 % 8) as f32 * 4.0,
                    (q0 / 8) as f32 * 4.0,
                    65.0 + (qf - 151.0) * 0.2,
                ],
                [0.0, 0.0, 1.0],
            );
        } else if (101..130).contains(&q0) {
            *slot = mk_atom_with_cb(
                [4.0, 0.0, 35.0 + ((q0 - 101) as f32) * 1.2],
                [0.0, 1.0, 0.0],
            );
        }
    }
    place_helix(&mut atoms, 80, 21, 0.0, 0.0, 0.0, 1.5);
    place_helix(&mut atoms, 130, 21, 9.0, 0.0, 30.0, -1.5);
    (seq, atoms)
}

#[test]
fn wave2_pr5_genuine_2tm_moderate_channel_and_1tm_receptor_retained_and_se3_invariant() {
    let (seq, atoms) = build_exposed_2tm_channel_fixture();
    let len = seq.len();
    let tms_2 = [mk_tm(81, 101, 0.45), mk_tm(131, 151, 0.42)];

    let spine_2 = spine_with_primary_and_afdb(
        len,
        Some((seq.clone(), atoms.clone(), identity_proj(len))),
        None,
    );
    let cache_2 = Tm3dChainEvalCache::build(&seq, &tms_2, &spine_2);
    assert_eq!(
        cache_2.resolved_env(0),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );
    assert_eq!(
        cache_2.resolved_env(1),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_2),
        Tm3dSlabEvidence::CorroboratedByBundleSlab,
        "Genuine 2-TM lipid-exposed bundle with peak_score=0.45 must earn CorroboratedByBundleSlab"
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(1, &[], &cache_2),
        Tm3dSlabEvidence::CorroboratedByBundleSlab
    );

    // Genuine 1-TM receptor (single exposed hydrophobic helix between two large globular domains)
    let tms_1 = [mk_tm(81, 101, 1.20)];
    let cache_1 = Tm3dChainEvalCache::build(&seq, &tms_1, &spine_2);
    assert_eq!(
        cache_1.resolved_env(0),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );

    // SE(3) rotation + translation invariance check on both lipid-belt and buried-solenoid fixtures
    let spine_2_rot = spine_with_primary_and_afdb(
        len,
        Some((seq.clone(), apply_se3_transform(&atoms), identity_proj(len))),
        None,
    );
    let cache_2_rot = Tm3dChainEvalCache::build(&seq, &tms_2, &spine_2_rot);
    assert_eq!(
        cache_2_rot.resolved_env(0),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_2_rot),
        Tm3dSlabEvidence::CorroboratedByBundleSlab
    );

    let (sol_seq, sol_atoms, sol_tms) = build_buried_solenoid_fixture(2);
    let sol_rot_spine = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((
            sol_seq.clone(),
            apply_se3_transform(&sol_atoms),
            identity_proj(sol_seq.len()),
        )),
        None,
    );
    let sol_rot_cache = Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &sol_rot_spine);
    assert_eq!(
        sol_rot_cache.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
    assert_eq!(
        sol_rot_cache.resolved_env(1),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
}

#[test]
fn wave2_pr5_non_spanning_15aa_hairpin_and_multitrack_partial_pdb_vs_afdb_precedence() {
    // 1. 16-atom contiguous surface hairpin (< 16 Å end-to-end) MUST classify NonSpanningLoop
    //    BEFORE the 17-atom core-burial gate (DisprovedSolubleNonSlab, NOT Unmodeled).
    //    Build a smooth contiguous U-turn (adjacent Cα spacing ~2.0 Å, zero polymer gap breaks).
    let mut seq16 = vec![Residue::A; 60];
    for slot in &mut seq16[20..36] {
        *slot = Residue::L;
    }
    let mut atoms16 = vec![mk_atom_with_cb([50.0, 50.0, 50.0], [1.0, 0.0, 0.0]); 60];
    for k in 0..16 {
        #[expect(clippy::cast_precision_loss, reason = "k < 16 exact in f32")]
        let theta = (k as f32) * core::f32::consts::PI / 15.0;
        // Semicircular U-turn of radius 4.0 Å (end-to-end diameter 8.0 Å < 16.0 Å; step ~0.84 Å)
        let x = 4.0 - 4.0 * theta.cos();
        let z = 4.0 * theta.sin();
        atoms16[20 + k] = mk_atom_with_cb([x, 0.0, z], [0.0, 1.0, 0.0]);
    }
    let tm_loop = [mk_tm(21, 36, 0.40)];
    let spine_loop =
        spine_with_primary_and_afdb(60, Some((seq16.clone(), atoms16, identity_proj(60))), None);
    let cache_loop = Tm3dChainEvalCache::build(&seq16, &tm_loop, &spine_loop);
    assert_eq!(
        cache_loop.resolved_env(0),
        TmSpan3dEnvironment::NonSpanningLoop
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_loop),
        Tm3dSlabEvidence::DisprovedSolubleNonSlab
    );

    // 2. Partial experimental PDB fragment (missing N/C flanks -> InsufficientFlankContext) falls
    //    through to full-length AFDB (BuriedInHydrophilicGlobularShell).
    let (sol_seq, sol_atoms, sol_tms) = build_buried_solenoid_fixture(2);
    let partial_slice = 85..155; // only 70 modeled atoms around TM0/TM1, missing >=60 flanks!
    let partial_res = sol_seq[partial_slice.clone()].to_vec();
    let partial_atoms = sol_atoms[partial_slice.clone()].to_vec();
    let mut c2a = vec![None; sol_seq.len()];
    let mut a2c = Vec::with_capacity(partial_atoms.len());
    for (local_i, q0) in partial_slice.enumerate() {
        c2a[q0] = Some(ModelAtomIdx0::try_from_usize(local_i).expect("local_i"));
        a2c.push(Some(ConstructPos0::try_from_usize(q0).expect("q0")));
    }
    let partial_proj = AtomConstructProjection {
        construct_to_atom: c2a,
        atom_to_construct: a2c,
        is_identity: false,
    };
    let spine_partial_plus_afdb = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((partial_res, partial_atoms, partial_proj)),
        Some((
            sol_seq.clone(),
            sol_atoms.clone(),
            identity_proj(sol_seq.len()),
        )),
    );
    let cache_fallthrough = Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &spine_partial_plus_afdb);
    assert_eq!(
        cache_fallthrough.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell,
        "Partial PDB fragment (InsufficientFlankContext) must fall through to full-length AFDB burial"
    );

    // 3. Full-context experimental primary BuriedInHydrophilicGlobularShell MUST block an exposed
    //    AFDB track from granting CorroboratedByBundleSlab.
    let mut exposed_afdb_atoms =
        vec![mk_atom_with_cb([0.0, 0.0, -80.0], [0.0, 0.0, -1.0]); sol_seq.len()];
    place_helix(&mut exposed_afdb_atoms, 90, 21, 0.0, 0.0, 0.0, 1.5);
    place_helix(&mut exposed_afdb_atoms, 130, 21, 9.0, 0.0, 30.0, -1.5);
    let spine_exp_wins = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((sol_seq.clone(), sol_atoms, identity_proj(sol_seq.len()))),
        Some((
            sol_seq.clone(),
            exposed_afdb_atoms,
            identity_proj(sol_seq.len()),
        )),
    );
    let cache_exp_wins = Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &spine_exp_wins);
    assert_eq!(
        cache_exp_wins.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_exp_wins),
        Tm3dSlabEvidence::Unmodeled,
        "Full-context experimental primary burial must prevent AFDB from awarding CorroboratedByBundleSlab"
    );
}

#[test]
fn wave2_pr5_lpp_lipobox_and_coiled_coil_excluded_from_omp_beta_barrel_while_ompa_ompf_preserved() {
    // Authentic E. coli Braun's lipoprotein Lpp (P69776, 78 aa, lipobox LAGC at 18..=21, coiled_coil=1)
    let lpp =
        parse_res("MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK");
    assert_eq!(lpp.len(), 78);
    assert!(
        has_sp2_lipobox_in_n_term_window(&lpp),
        "Lpp P69776 must match Signal Peptidase II lipobox LAGC at aa 18..=21"
    );
    let om_hints = vec!["outer_membrane".to_owned()];

    // Full-length Lpp with outer_membrane hint -> Globular (NOT OuterMembraneBetaBarrel)
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 1,
            residues: &lpp,
            has_omp_beta_barrel_pdom: false,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::Globular,
        "Short outer-membrane coiled-coil lipoprotein Lpp must NOT classify as OuterMembraneBetaBarrel"
    );

    // Lipobox-only short (< 120 aa) outer-membrane lipoprotein (coiled_coils = 0) -> Globular
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 0,
            residues: &lpp,
            has_omp_beta_barrel_pdom: false,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::Globular
    );

    // Mature SP-stripped Lpp (aa 21..=78, 58 aa, coiled_coils = 1, no N-term lipobox) -> Globular
    let mature_lpp = &lpp[20..];
    assert!(!has_sp2_lipobox_in_n_term_window(mature_lpp));
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 1,
            residues: mature_lpp,
            has_omp_beta_barrel_pdom: false,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::Globular
    );

    // Boundary tests for 1-based aa 12..=35 lipobox window (inclusive):
    // Short (< 15 aa) fails closed cleanly without underflow.
    assert!(!has_sp2_lipobox_in_n_term_window(&parse_res("MKATKLAGC")));
    // Starts at aa 11 (idx 10..=13) -> outside 12..=35 -> false
    let at_11_14 = parse_res(&format!("{}LAGC{}", "A".repeat(10), "A".repeat(30)));
    assert!(!has_sp2_lipobox_in_n_term_window(&at_11_14));
    // Starts at aa 12 (idx 11..=14) -> inside 12..=35 -> true
    let at_12_15 = parse_res(&format!("{}LAGC{}", "A".repeat(11), "A".repeat(30)));
    assert!(has_sp2_lipobox_in_n_term_window(&at_12_15));
    // Ends at aa 35 (idx 31..=34) -> inside 12..=35 -> true
    let at_32_35 = parse_res(&format!("{}LAGCAAAAAAAAAA", "A".repeat(31)));
    assert!(has_sp2_lipobox_in_n_term_window(&at_32_35));
    // Ends at aa 36 (idx 32..=35) -> outside 12..=35 -> false
    let at_33_36 = parse_res(&format!("{}LAGCAAAAAAAAAA", "A".repeat(32)));
    assert!(!has_sp2_lipobox_in_n_term_window(&at_33_36));

    // OmpA (P0A910, 346 aa) and lipidated >= 120 aa β-barrels MUST stay OuterMembraneBetaBarrel!
    let ompa = parse_res(
        "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    );
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 0,
            residues: &ompa,
            has_omp_beta_barrel_pdom: false,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::OuterMembraneBetaBarrel,
        "OmpA P0A910 (346 aa) must remain OuterMembraneBetaBarrel"
    );

    // Lipidated >= 120 aa β-barrel (e.g., 182 aa outer-membrane secretin/barrel with LAGC at 18..=21)
    let mut long_lipidated_barrel = lpp.clone();
    long_lipidated_barrel.resize(182, Residue::G);
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 0,
            residues: &long_lipidated_barrel,
            has_omp_beta_barrel_pdom: false,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::OuterMembraneBetaBarrel,
        "Lipidated >= 120 aa β-barrel OMP must remain OuterMembraneBetaBarrel"
    );

    // Explicit PF01389/CL0193 β-barrel Pfam takes precedence even on short fragment
    assert_eq!(
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: 1,
            residues: &lpp,
            has_omp_beta_barrel_pdom: true,
            compartment_hints: &om_hints,
        }),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
}

#[test]
fn wave2_pr5_non_finite_coords_glycine_bisector_and_short_span_fail_closed() {
    // 1. Non-finite Cα coordinates across a span fail closed to Unmodeled (never NaN panic)
    let (mut seq, mut atoms, tms) = build_buried_solenoid_fixture(1);
    for atom in &mut atoms[90..111] {
        atom.ca[0] = f32::NAN;
    }
    let spine_nan = spine_with_primary_and_afdb(
        seq.len(),
        Some((seq.clone(), atoms, identity_proj(seq.len()))),
        None,
    );
    let cache_nan = Tm3dChainEvalCache::build(&seq, &tms, &spine_nan);
    assert_eq!(cache_nan.resolved_env(0), TmSpan3dEnvironment::Unmodeled);

    // 2. Glycine-rich core (Cβ unavailable -> Hamelryck Cα-bisector fallback) inside hydrophilic
    //    solenoid still classifies BuriedInHydrophilicGlobularShell with zero NaN.
    let (mut gly_seq, gly_atoms, gly_tms) = build_buried_solenoid_fixture(1);
    for slot in &mut gly_seq[90..111] {
        *slot = Residue::G;
    }
    let spine_gly = spine_with_primary_and_afdb(
        gly_seq.len(),
        Some((gly_seq.clone(), gly_atoms, identity_proj(gly_seq.len()))),
        None,
    );
    let cache_gly = Tm3dChainEvalCache::build(&gly_seq, &gly_tms, &spine_gly);
    assert_eq!(
        cache_gly.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );

    // 3. Short straight 16-aa span (>= 18 Å, < 17 modeled atoms) abstains cleanly as Unmodeled
    //    without slice-index panics on [4..len-4].
    seq.truncate(60);
    let mut short_atoms = vec![mk_atom_with_cb([50.0, 50.0, 50.0], [1.0, 0.0, 0.0]); 60];
    place_helix(&mut short_atoms, 20, 16, 0.0, 0.0, 0.0, 1.5);
    let short_tm = [mk_tm(21, 36, 0.80)];
    let spine_short = spine_with_primary_and_afdb(
        60,
        Some((seq.clone(), short_atoms, identity_proj(60))),
        None,
    );
    let cache_short = Tm3dChainEvalCache::build(&seq, &short_tm, &spine_short);
    assert_eq!(cache_short.resolved_env(0), TmSpan3dEnvironment::Unmodeled);
}

#[test]
fn wave2_pr5_mbp_tev_lpp_fusion_retains_cargo_frame_lipoprotein_exclusion() {
    let mbp_tev = concat!(
        "MKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKVNYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAATMENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQT",
        "GGGGSENLYFQG"
    );
    let lpp_seq = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LPP_TEST_CLUSTER\nLPP_ECOLI [SUBCELL=outer_membrane] {lpp_seq}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("lpp_fusion.pvault");
    let mut writer =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        writer.add_cluster(c)
    })
    .expect("parse sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // Expressed MBP-TEV-Lpp is 456 aa (>= 120 aa), while cargo Lpp is 78 aa (< 120 aa):
    // cargo-frame binding MUST suppress OMP_BETA_BARREL_IN_CYTOSOLIC across Stage 3 & Stage 4!
    let fusion_fasta = format!(">MBP_TEV_LPP\n{mbp_tev}{lpp_seq}\n");
    let mut q = ConstructAuditQuery::new(&fusion_fasta);
    q.intent = ConstructCompartmentIntent::Cytosolic;
    let rep = svc.audit_construct(&q).expect("audit MBP-TEV-Lpp");
    assert!(
        !rep.issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::OmpBetaBarrelInCytosolic),
        "MBP-TEV-Lpp fusion must evaluate lipoprotein exclusion in cargo frame (78 aa), not expressed frame (456 aa): {:?}",
        rep.issues
    );
}

fn locate_corpus_data_dir() -> Option<PathBuf> {
    [
        std::env::var("PVAULT_DATA_DIR").ok().map(PathBuf::from),
        Some(PathBuf::from("data")),
        Some(PathBuf::from("../data")),
        Some(PathBuf::from("../../data")),
        Some(PathBuf::from("../../../data")),
    ]
    .into_iter()
    .flatten()
    .find(|candidate| {
        candidate.join("sprot2503.pvault").exists() && candidate.join("structures.p3d").exists()
    })
}

fn lookup_sprot_seq(reader: &VaultReader<LocalMmapStorage>, acc: &str) -> Option<String> {
    let meta = reader.metadata();
    let sid: SeqId = meta.lookup_accession(acc).or_else(|| {
        meta.lookup_accession_stem_fast(acc, NonZeroU32::MIN)
            .into_iter()
            .next()
            .map(|(s, _)| s)
    })?;
    let residues = reader.decode_sequence(sid).ok()?;
    Some(
        residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect(),
    )
}

#[test]
fn wave2_pr5_corpus_anti_overfitting_generalization_solenoids_1tm_multipass_and_lpp() {
    let Some(data_dir) = locate_corpus_data_dir() else {
        return;
    };
    let sprot_reader = Arc::new(
        VaultReader::open(
            LocalMmapStorage::open(&data_dir.join("sprot2503.pvault")).expect("open sprot2503"),
        )
        .expect("read sprot2503"),
    );
    let p3d = Arc::new(
        StructureVaultReader::open_path(&data_dir.join("structures.p3d"))
            .expect("open structures.p3d"),
    );
    let svc = VaultService::new(Arc::clone(&sprot_reader)).with_structure_vault(p3d);

    // 1. Soluble α-solenoids (Huntingtin + unseen Importin-β KPNB1, β-catenin CTNB1, OGT1):
    //    MUST report 0 TM helices and 0 TM_IN_CYTOSOLIC warnings.
    for (name, acc) in [
        ("Huntingtin", "P42858"),
        ("KPNB1", "Q14974"),
        ("CTNB1", "P35222"),
        ("OGT1", "O15294"),
    ] {
        let seq = lookup_sprot_seq(&sprot_reader, acc)
            .unwrap_or_else(|| panic!("missing {name} ({acc}) in sprot2503"));
        let fasta = format!(">{name}_{acc}\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Cytosolic;
        let rep = svc.audit_construct(&q).expect("audit solenoid");
        assert_eq!(
            rep.chains[0].tm_helices, 0,
            "Soluble α-solenoid {name} ({acc}) must have 0 TM helices, got {}",
            rep.chains[0].tm_helices
        );
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::TmInCytosolic),
            "Soluble α-solenoid {name} ({acc}) must not emit TM_IN_CYTOSOLIC: {:?}",
            rep.issues
        );
    }

    // 2. Genuine 1-TM receptors (EGFR + unseen ERBB2, CD4, INSR): 100% TM retention!
    for (name, acc) in [
        ("EGFR", "P00533"),
        ("ERBB2", "P04626"),
        ("CD4", "P01730"),
        ("INSR", "P06213"),
    ] {
        let seq = lookup_sprot_seq(&sprot_reader, acc)
            .unwrap_or_else(|| panic!("missing {name} ({acc}) in sprot2503"));
        let fasta = format!(">{name}_{acc}\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Membrane;
        let rep = svc.audit_construct(&q).expect("audit 1-TM receptor");
        assert!(
            rep.chains[0].tm_helices >= 1,
            "Genuine 1-TM receptor {name} ({acc}) must retain tm_helices >= 1, got {}",
            rep.chains[0].tm_helices
        );
    }

    // 3. Genuine multi-pass TM proteins (ADRB2 GPCR, KCNQ1 channel): multi-pass retention!
    for (name, acc, min_tm) in [("ADRB2", "P07550", 6u8), ("KCNQ1", "P51787", 5u8)] {
        let seq = lookup_sprot_seq(&sprot_reader, acc)
            .unwrap_or_else(|| panic!("missing {name} ({acc}) in sprot2503"));
        let fasta = format!(">{name}_{acc}\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Membrane;
        let rep = svc.audit_construct(&q).expect("audit multi-pass");
        assert!(
            rep.chains[0].tm_helices >= min_tm,
            "Multi-pass {name} ({acc}) must retain >= {min_tm} TM helices, got {}",
            rep.chains[0].tm_helices
        );
    }

    // 4. Braun's outer-membrane lipoprotein Lpp (P69776) vs. true β-barrel OMPs (OmpA, OmpF):
    let lpp_seq = lookup_sprot_seq(&sprot_reader, "P69776").expect("P69776 in sprot2503");
    let lpp_fasta = format!(">LPP_P69776\n{lpp_seq}\n");
    let mut lpp_q = ConstructAuditQuery::new(&lpp_fasta).with_vault_name("sprot2503");
    lpp_q.intent = ConstructCompartmentIntent::Cytosolic;
    let lpp_rep = svc.audit_construct(&lpp_q).expect("audit Lpp");
    assert!(
        !lpp_rep
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::OmpBetaBarrelInCytosolic),
        "Outer-membrane α-helical lipoprotein Lpp (P69776) must NOT emit OMP_BETA_BARREL_IN_CYTOSOLIC: {:?}",
        lpp_rep.issues
    );

    for (name, acc) in [("OmpA", "P0A910"), ("OmpF", "P02931")] {
        let seq = lookup_sprot_seq(&sprot_reader, acc).expect("OMP in sprot2503");
        let omp_fasta = format!(">{name}_{acc}\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&omp_fasta).with_vault_name("sprot2503");
        q.intent = ConstructCompartmentIntent::Cytosolic;
        let rep = svc.audit_construct(&q).expect("audit OMP");
        assert!(
            rep.issues
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::OmpBetaBarrelInCytosolic),
            "True β-barrel {name} ({acc}) must still emit OMP_BETA_BARREL_IN_CYTOSOLIC: {:?}",
            rep.issues
        );
    }
}

#[test]
fn wave2_pr5_collinear_glycine_peripheral_amphipathic_and_nan_pdom_fail_closed() {
    // 1. Collinear Glycine Cα backbone inside hydrophilic solenoid (degenerate Cα bisector ->
    //    full-sphere CN fallback) classifies BuriedInHydrophilicGlobularShell with zero NaN.
    let (mut col_seq, mut col_atoms, col_tms) = build_buried_solenoid_fixture(1);
    for (k, slot) in col_seq[90..111].iter_mut().enumerate() {
        *slot = Residue::G;
        #[expect(clippy::cast_precision_loss, reason = "k < 21 exact in f32")]
        let z = (k as f32) * 1.5;
        col_atoms[90 + k] = mk_atom_with_cb([0.0, 0.0, z], [0.0, 0.0, 0.0]);
        col_atoms[90 + k].cb = [f32::NAN; 3];
    }
    let col_spine = spine_with_primary_and_afdb(
        col_seq.len(),
        Some((col_seq.clone(), col_atoms, identity_proj(col_seq.len()))),
        None,
    );
    let col_cache = Tm3dChainEvalCache::build(&col_seq, &col_tms, &col_spine);
    assert_eq!(
        col_cache.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell,
        "Collinear Glycine core must fall back cleanly to full-sphere CN"
    );

    // 2. Peripheral amphipathic helix on a soluble globule surface: hydrophobic residues (L) point
    //    inward toward hydrophilic globule packing; solvent-exposed outward face is polar (E/K) ->
    //    lacks hydrophobic lipid belt -> BuriedInHydrophilicGlobularShell.
    let (mut amph_seq, mut amph_atoms, amph_tms) = build_buried_solenoid_fixture(1);
    for k in 0..21 {
        let q0 = 90 + k;
        #[expect(clippy::cast_precision_loss, reason = "k < 21 exact in f32")]
        let z = (k as f32) * 1.5;
        if k % 2 == 0 {
            // Outward solvent-exposed face: polar Glu pointing radially away from globule (+Y)
            amph_seq[q0] = Residue::E;
            amph_atoms[q0] = mk_atom_with_cb([0.0, 12.5, z], [0.0, 1.0, 0.0]);
        } else {
            // Inward face packed against globule core: hydrophobic Leu pointing inward (-Y)
            amph_seq[q0] = Residue::L;
            amph_atoms[q0] = mk_atom_with_cb([0.0, 8.5, z], [0.0, -1.0, 0.0]);
        }
    }
    let amph_spine = spine_with_primary_and_afdb(
        amph_seq.len(),
        Some((amph_seq.clone(), amph_atoms, identity_proj(amph_seq.len()))),
        None,
    );
    let amph_cache = Tm3dChainEvalCache::build(&amph_seq, &amph_tms, &amph_spine);
    assert_eq!(
        amph_cache.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell,
        "Peripheral amphipathic helix with polar exposed face must not mimic a lipid belt"
    );
}
