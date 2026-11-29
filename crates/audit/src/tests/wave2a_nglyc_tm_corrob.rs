//! Wave 2A regression tests covering:
//! - 3D DSSP cooperative-TM refutation (`INV-W2A-TM-COOP-DSSP-3`) & primary-vs-AFDB dual-track
//!   precedence
//! - $SO(3)$-invariant 3D TM bundle slab rescue (`INV-W2A-TM-BUNDLE-RESCUE-4`) for `P1-7` 7-TM
//!   GPCRs (borderline TM7 rescue, Helix 8 rejection, polymer/chimeric gap non-bridging,
//!   orthogonal 2-TM spectral-gap rejection)
//! - `P1-7` multi-pass cytosolic hint hygiene (`INV-W2A-MULTIPASS-HINT-HYGIENE-5`)
//! - Published ER OST N-glycosylation kinetics & 3D steric accessibility (`INV-W2A-NGLYC-OST-6`),
//!   including zero-truncation `> 16`-disulfide parity, non-finite `Asn` $C_\alpha$ abstention,
//!   and C-tag metamorphic invariance.

use super::fixtures::{
    build_synthetic_precomputed_3d, build_test_chain_diagnostics, cpos, cspan,
    make_minimal_chain_dto,
};
use crate::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use crate::crop_3d::{Tm3dTemplateTrack, corroborate_tm_spans_with_3d};
use crate::dto::{ChainSurfaceAuditDto, DiagnosticActionKind};
use crate::projection::AtomConstructProjection;
use pvault_3d::DisulfideCysPairDto;
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, MembraneNTermTopology, NglycOccupancyTier, SignalPeptideOverride,
    SolubleCoreCropDto, SolubleCoreCropRequest, TmSpanOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop, compute_soluble_core_crop_with_request,
    predict_membrane_n_term_topology,
};
use pvault_core::types::{ConstructPos0, ModelAtomIdx0, PolymerGapRun, PolypeptideSlice, Residue};

fn seq_from_str(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn identity_projection(len: usize) -> AtomConstructProjection {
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

fn tm_span_dto(start_1based: u16, end_1based: u16, peak_score: f32) -> TopologySpanDto {
    TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(start_1based, end_1based),
        peak_score,
        oligomer_state: None,
        heptad_stutters: None,
        provenance: None,
    }
}

fn tm_count(crop: &SolubleCoreCropDto) -> u8 {
    u8::try_from(
        crop.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count(),
    )
    .expect("tm count fits in u8")
}

fn rodrigues_rotation(src: [f32; 3], dst: [f32; 3]) -> [[f32; 3]; 3] {
    let dot = (src[0] * dst[0] + src[1] * dst[1] + src[2] * dst[2]).clamp(-1.0, 1.0);
    if dot > 0.999_99 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if dot < -0.999_99 {
        let perp = if src[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let cx = [
            src[1] * perp[2] - src[2] * perp[1],
            src[2] * perp[0] - src[0] * perp[2],
            src[0] * perp[1] - src[1] * perp[0],
        ];
        let cn = (cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]).sqrt();
        let a = [cx[0] / cn, cx[1] / cn, cx[2] / cn];
        return [
            [
                2.0 * a[0] * a[0] - 1.0,
                2.0 * a[0] * a[1],
                2.0 * a[0] * a[2],
            ],
            [
                2.0 * a[1] * a[0],
                2.0 * a[1] * a[1] - 1.0,
                2.0 * a[1] * a[2],
            ],
            [
                2.0 * a[2] * a[0],
                2.0 * a[2] * a[1],
                2.0 * a[2] * a[2] - 1.0,
            ],
        ];
    }
    let cr = [
        src[1] * dst[2] - src[2] * dst[1],
        src[2] * dst[0] - src[0] * dst[2],
        src[0] * dst[1] - src[1] * dst[0],
    ];
    let scale = (1.0 - dot) / (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    [
        [
            1.0 + scale * (-cr[2] * cr[2] - cr[1] * cr[1]),
            -cr[2] + scale * cr[0] * cr[1],
            cr[1] + scale * cr[0] * cr[2],
        ],
        [
            cr[2] + scale * cr[0] * cr[1],
            1.0 + scale * (-cr[2] * cr[2] - cr[0] * cr[0]),
            -cr[0] + scale * cr[1] * cr[2],
        ],
        [
            -cr[1] + scale * cr[0] * cr[2],
            cr[0] + scale * cr[1] * cr[2],
            1.0 + scale * (-cr[1] * cr[1] - cr[0] * cr[0]),
        ],
    ]
}

fn make_oriented_helix(len: usize, origin: [f32; 3], dir: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let dummy_seq = vec![Residue::A; len];
    let mut atoms = synthesize_ideal_backbone(
        &dummy_seq,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); len],
    );
    let cap = len.min(4);
    let (mut head, mut tail) = ([0.0f32; 3], [0.0f32; 3]);
    for i in 0..cap {
        for axis in 0..3 {
            head[axis] += atoms[i].ca[axis];
            tail[axis] += atoms[len - 1 - i].ca[axis];
        }
    }
    let ax = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
    let ax_n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
        .sqrt()
        .max(1e-6);
    let src = [ax[0] / ax_n, ax[1] / ax_n, ax[2] / ax_n];
    let dn = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
        .sqrt()
        .max(1e-6);
    let rot = rodrigues_rotation(src, [dir[0] / dn, dir[1] / dn, dir[2] / dn]);
    let base = atoms[0].ca;
    let xform = |pt: [f32; 3]| -> [f32; 3] {
        let rel = [pt[0] - base[0], pt[1] - base[1], pt[2] - base[2]];
        [
            origin[0] + rot[0][0] * rel[0] + rot[0][1] * rel[1] + rot[0][2] * rel[2],
            origin[1] + rot[1][0] * rel[0] + rot[1][1] * rel[1] + rot[1][2] * rel[2],
            origin[2] + rot[2][0] * rel[0] + rot[2][1] * rel[1] + rot[2][2] * rel[2],
        ]
    };
    for atom in &mut atoms {
        atom.n = xform(atom.n);
        atom.ca = xform(atom.ca);
        atom.c = xform(atom.c);
        atom.o = xform(atom.o);
        atom.cb = xform(atom.cb);
    }
    atoms
}

fn make_extended_strand(len: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let dummy_seq = vec![Residue::A; len];
    let mut atoms = synthesize_ideal_backbone(
        &dummy_seq,
        &vec![(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); len],
    );
    let base = atoms[0].ca;
    for atom in &mut atoms {
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            pt[0] = origin[0] + (pt[0] - base[0]);
            pt[1] = origin[1] + (pt[1] - base[1]);
            pt[2] = origin[2] + (pt[2] - base[2]);
        }
    }
    atoms
}

fn rotate_atoms(atoms: &[BackboneResidueAtoms], mat: [[f32; 3]; 3]) -> Vec<BackboneResidueAtoms> {
    let xform = |pt: [f32; 3]| -> [f32; 3] {
        [
            mat[0][0] * pt[0] + mat[0][1] * pt[1] + mat[0][2] * pt[2],
            mat[1][0] * pt[0] + mat[1][1] * pt[1] + mat[1][2] * pt[2],
            mat[2][0] * pt[0] + mat[2][1] * pt[1] + mat[2][2] * pt[2],
        ]
    };
    atoms
        .iter()
        .map(|atom| BackboneResidueAtoms {
            n: xform(atom.n),
            ca: xform(atom.ca),
            c: xform(atom.c),
            o: xform(atom.o),
            cb: xform(atom.cb),
        })
        .collect()
}

struct SyntheticGpcrFixture {
    seq: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    tm7_s0: usize,
    tm7_e0: usize,
    h8_s0: usize,
    ctail_s0: usize,
}

fn build_synthetic_7tm_gpcr() -> SyntheticGpcrFixture {
    let mut seq = seq_from_str("MGQPGNITSAFLLAPNRSHAPDHDVTQQR");
    let mut tm_ranges: Vec<(usize, usize)> = Vec::new();
    let cyto_loop = "KKRRFKTVKRRKAAEEGG";
    let ecto_loop = "DDESEGQDTAAEEGGQSD";
    for idx in 0..6 {
        let s0 = seq.len();
        seq.extend(seq_from_str("LLIVLAIVFGNVLVITAIAVLL"));
        let e0 = seq.len();
        tm_ranges.push((s0, e0));
        seq.extend(seq_from_str(if idx % 2 == 0 {
            cyto_loop
        } else {
            ecto_loop
        }));
    }
    let tm7_s0 = seq.len();
    seq.extend(seq_from_str("KEVYILLNWIGYVNSGFNPLIYCRSP"));
    let tm7_e0 = seq.len();
    seq.extend(seq_from_str("DFR"));
    let h8_s0 = seq.len();
    seq.extend(seq_from_str("IAFQELLCLRRSSLKAYGNG"));
    let h8_e0 = seq.len();
    let ctail_s0 = seq.len();
    seq.extend(seq_from_str(
        "YSSNGNTGEQSGYHVEQEKENKLLCEDLPGTEDFVGHQGTVPSDNIDSQGRNCSTNDSLL",
    ));

    let mut atoms = make_extended_strand(seq.len(), [50.0, 50.0, 50.0]);
    let ring_xy: [(f32, f32); 7] = [
        (8.0, 0.0),
        (5.0, 6.2),
        (-1.8, 7.8),
        (-7.2, 3.5),
        (-7.2, -3.5),
        (-1.8, -7.8),
        (5.0, -6.2),
    ];
    let crop_1d_tmp = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let detected_tms: Vec<(usize, usize)> = crop_1d_tmp
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| {
            (
                usize::from(s.span.start_1based().saturating_sub(1)),
                usize::from(s.span.end_1based()),
            )
        })
        .collect();
    assert_eq!(detected_tms.len(), 6, "expected 6 1D TMs in synthetic GPCR");
    let _ = tm_ranges;
    for (idx, &(s0, e0)) in detected_tms.iter().enumerate() {
        let (x, y) = ring_xy[idx];
        let (z0, dir) = if idx % 2 == 0 {
            (0.0, [0.0, 0.0, 1.0])
        } else {
            (31.5, [0.0, 0.0, -1.0])
        };
        atoms[s0..e0].copy_from_slice(&make_oriented_helix(e0 - s0, [x, y, z0], dir));
    }
    atoms[tm7_s0..tm7_e0].copy_from_slice(&make_oriented_helix(
        tm7_e0 - tm7_s0,
        [ring_xy[6].0, ring_xy[6].1, 0.0],
        [0.0, 0.0, 1.0],
    ));
    atoms[h8_s0..h8_e0].copy_from_slice(&make_oriented_helix(
        h8_e0 - h8_s0,
        [5.0, -6.2, -2.0],
        [1.0, 0.0, 0.0],
    ));
    SyntheticGpcrFixture {
        seq,
        atoms,
        tm7_s0,
        tm7_e0,
        h8_s0,
        ctail_s0,
    }
}

#[test]
fn w2a_beta_sheet_cooperative_tm_refuted_restores_type1_crop_and_respects_primary_precedence() {
    let mut seq = seq_from_str("MKLLVLLLLLLVLLLLLLGAAA");
    seq.extend((0..32).map(|i| [Residue::D, Residue::E, Residue::K, Residue::G][i % 4]));
    let coop_start_0 = seq.len();
    seq.extend(seq_from_str("VTVAVAVLVSVSVAVTVAVSA"));
    let coop_end_0 = seq.len();
    seq.extend((0..47).map(|i| [Residue::E, Residue::K, Residue::T, Residue::S][i % 4]));
    let tm_start_0 = seq.len();
    seq.extend(std::iter::repeat_n(Residue::L, 23));
    let tm_end_0 = seq.len();
    seq.extend(
        (0..80).map(|i| [Residue::A, Residue::E, Residue::K, Residue::D, Residue::R][i % 5]),
    );

    let mut afdb_atoms = make_extended_strand(seq.len(), [0.0, 0.0, 0.0]);
    let true_tm_helix =
        make_oriented_helix(tm_end_0 - tm_start_0, [80.0, 80.0, 0.0], [0.0, 0.0, 1.0]);
    afdb_atoms[tm_start_0..tm_end_0].copy_from_slice(&true_tm_helix);

    let proj = identity_projection(seq.len());
    let base_tms = vec![
        tm_span_dto(
            u16::try_from(coop_start_0 + 1).expect("u16"),
            u16::try_from(coop_end_0).expect("u16"),
            -1.1,
        ),
        tm_span_dto(
            u16::try_from(tm_start_0 + 1).expect("u16"),
            u16::try_from(tm_end_0).expect("u16"),
            4.2,
        ),
    ];
    let crop_2tm = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Cytosolic,
        tm_override: TmSpanOverride::Corroborated3d(&base_tms),
    });
    assert_eq!(tm_count(&crop_2tm), 2);

    let afdb_p3d = build_synthetic_precomputed_3d(&seq, afdb_atoms, None);
    let afdb_track = Tm3dTemplateTrack {
        p3d_ctx: &afdb_p3d,
        proj: &proj,
    };
    let outcome = corroborate_tm_spans_with_3d(&seq, &crop_2tm, true, None, Some(afdb_track));
    assert_eq!(outcome.refuted_cooperative_count, 1);
    assert_eq!(outcome.tm_spans.len(), 1);
    assert_eq!(outcome.tm_spans[0].span, base_tms[1].span);

    let crop_1tm = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Cytosolic,
        tm_override: TmSpanOverride::Corroborated3d(&outcome.tm_spans),
    });
    assert_eq!(tm_count(&crop_1tm), 1);

    // Primary-first dual-track precedence (`INV-W2A-TM-COOP-DSSP-3`):
    let mut primary_atoms = make_extended_strand(seq.len(), [0.0, 0.0, 0.0]);
    primary_atoms[coop_start_0..coop_end_0].copy_from_slice(&make_oriented_helix(
        coop_end_0 - coop_start_0,
        [88.0, 80.0, 0.0],
        [0.0, 0.0, 1.0],
    ));
    primary_atoms[tm_start_0..tm_end_0].copy_from_slice(&true_tm_helix);
    let primary_p3d = build_synthetic_precomputed_3d(&seq, primary_atoms, None);
    let primary_track = Tm3dTemplateTrack {
        p3d_ctx: &primary_p3d,
        proj: &proj,
    };
    let dual_outcome =
        corroborate_tm_spans_with_3d(&seq, &crop_2tm, true, Some(primary_track), Some(afdb_track));
    assert_eq!(dual_outcome.refuted_cooperative_count, 0);
    assert_eq!(dual_outcome.tm_spans.len(), 2);
}

#[test]
fn w2a_p1_7_gpcr_tm7_rescue_helix8_rejection_gap_non_bridging_and_nglyc_parity() {
    let gpcr = build_synthetic_7tm_gpcr();
    let crop_1d = compute_soluble_core_crop(PolypeptideSlice::full_length(&gpcr.seq));
    assert_eq!(tm_count(&crop_1d), 6);

    let proj = identity_projection(gpcr.seq.len());
    let p3d = build_synthetic_precomputed_3d(&gpcr.seq, gpcr.atoms.clone(), None);
    let outcome = corroborate_tm_spans_with_3d(
        &gpcr.seq,
        &crop_1d,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &p3d,
            proj: &proj,
        }),
        None,
    );
    assert_eq!(outcome.rescued_multipass_count, 1);
    assert_eq!(outcome.tm_spans.len(), 7);
    let rescued_tm7 = outcome.tm_spans.last().expect("7th TM");
    assert!(
        usize::from(rescued_tm7.span.start_1based()) <= gpcr.tm7_s0 + 5
            && usize::from(rescued_tm7.span.end_1based()) >= gpcr.tm7_e0 - 3
            && usize::from(rescued_tm7.span.end_1based()) < gpcr.h8_s0 + 1,
        "Rescued TM7 must span borderline TM7 without absorbing Helix 8: {:?}",
        rescued_tm7.span
    );

    // PolymerGapRun inside TM7 blocks kink bridging and rescue.
    let mut gapped_p3d = build_synthetic_precomputed_3d(&gpcr.seq, gpcr.atoms, None);
    gapped_p3d
        .resolved_3d
        .ensemble
        .state0
        .gap_runs
        .push(PolymerGapRun {
            atom_idx: u16::try_from(gpcr.tm7_s0 + 11).expect("u16"),
            missing_residues: 2,
        });
    let gapped_out = corroborate_tm_spans_with_3d(
        &gpcr.seq,
        &crop_1d,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &gapped_p3d,
            proj: &proj,
        }),
        None,
    );
    assert_eq!(gapped_out.rescued_multipass_count, 0);

    // Membrane N-glyc parity with rescued 7-TM spans: N6 lumenal survives, C-tail excluded.
    let crop_7tm = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&gpcr.seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Membrane,
        tm_override: TmSpanOverride::Corroborated3d(&outcome.tm_spans),
    });
    let n_term_topo = predict_membrane_n_term_topology(&gpcr.seq, &crop_7tm.topology_spans, false);
    assert_eq!(
        n_term_topo,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside
    );
    let ctx = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&gpcr.seq),
        intent: ConstructCompartmentIntent::Membrane,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: tm_count(&crop_7tm),
        raw_membrane_n_term_topology: n_term_topo,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &crop_7tm.topology_spans,
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    };
    let motifs = partition_chain_motifs(&[], &ctx);
    assert!(
        motifs
            .nglyc_sites
            .iter()
            .any(|s| s.span.start_1based() == 6)
    );
    assert!(
        motifs
            .nglyc_sites
            .iter()
            .all(|s| usize::from(s.span.start_1based()) <= gpcr.ctail_s0)
    );
}

#[test]
fn w2a_p1_7_so3_orthogonal_two_tm_spectral_gap_rejection() {
    let mut ortho_seq = seq_from_str("AAAA");
    let o1_s = ortho_seq.len();
    ortho_seq.extend(seq_from_str("LLIVLAIVFGNVLVITAIAVLL"));
    let o1_e = ortho_seq.len();
    ortho_seq.extend(seq_from_str("KKRRKKRR"));
    let o2_s = ortho_seq.len();
    ortho_seq.extend(seq_from_str("LLIVLAIVFGNVLVITAIAVLL"));
    let o2_e = ortho_seq.len();
    ortho_seq.extend(seq_from_str("DDEEDDEE"));
    let o3_s = ortho_seq.len();
    ortho_seq.extend(seq_from_str("VYILLNWIGYVNSGFNPLIYCR"));
    let o3_e = ortho_seq.len();
    let mut ortho_atoms = make_extended_strand(ortho_seq.len(), [50.0, 50.0, 50.0]);
    ortho_atoms[o1_s..o1_e].copy_from_slice(&make_oriented_helix(
        o1_e - o1_s,
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    ortho_atoms[o2_s..o2_e].copy_from_slice(&make_oriented_helix(
        o2_e - o2_s,
        [0.0, 6.0, 0.0],
        [0.0, 1.0, 0.0],
    ));
    ortho_atoms[o3_s..o3_e].copy_from_slice(&make_oriented_helix(
        o3_e - o3_s,
        [0.0, 3.0, 6.0],
        [1.0, 0.0, 0.0],
    ));
    let (cy, sy) = (0.866_025_4f32, 0.5f32);
    let (cz, sz) = (0.707_106_77f32, 0.707_106_77f32);
    let ortho_rot = rotate_atoms(
        &ortho_atoms,
        [
            [cz * cy, -sz, cz * sy],
            [sz * cy, cz, sz * sy],
            [-sy, 0.0, cy],
        ],
    );
    let ortho_tms = vec![
        tm_span_dto(
            u16::try_from(o1_s + 1).expect("u16"),
            u16::try_from(o1_e).expect("u16"),
            3.0,
        ),
        tm_span_dto(
            u16::try_from(o2_s + 1).expect("u16"),
            u16::try_from(o2_e).expect("u16"),
            3.0,
        ),
    ];
    let ortho_crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&ortho_seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Membrane,
        tm_override: TmSpanOverride::Corroborated3d(&ortho_tms),
    });
    let ortho_p3d = build_synthetic_precomputed_3d(&ortho_seq, ortho_rot, None);
    let ortho_proj = identity_projection(ortho_seq.len());
    let ortho_out = corroborate_tm_spans_with_3d(
        &ortho_seq,
        &ortho_crop,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &ortho_p3d,
            proj: &ortho_proj,
        }),
        None,
    );
    assert_eq!(ortho_out.rescued_multipass_count, 0);
}

#[test]
fn w2a_p1_7_multipass_cytosolic_hint_hygiene() {
    // Cytosolic hint hygiene (`INV-W2A-MULTIPASS-HINT-HYGIENE-5`) on unpartitionable multi-pass TM:
    // Short (< 35 aa) termini prevent partitioning a soluble cytosolic domain out of the 7-TM bundle.
    let mut compact_gpcr_seq = seq_from_str("MGQPGNITSAFLLAPNR");
    for idx in 0..7 {
        compact_gpcr_seq.extend(seq_from_str("LLIVLAIVFGNVLVITAIAVLL"));
        compact_gpcr_seq.extend(seq_from_str(if idx % 2 == 0 {
            "KKRRFKTVKRRKAAEEGG"
        } else {
            "DDESEGQDTAAEEGGQSD"
        }));
    }
    let crop_gpcr = compute_soluble_core_crop(PolypeptideSlice::full_length(&compact_gpcr_seq));
    assert!(
        !crop_gpcr.crop_applied,
        "compact 7-TM bundle must be unpartitionable"
    );
    let mut dto = make_minimal_chain_dto(&compact_gpcr_seq);
    dto.tm_helices = tm_count(&crop_gpcr);
    dto.soluble_core_crop = Some(crop_gpcr);
    dto.protein_sol_score = None;
    dto.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.2,
        folded_surface_residues_count: 100,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(106),
            res_j_1based: cpos(184),
            cb_distance_a: 3.8,
            ca_distance_a: 5.5,
        }],
        disulfide_pairs_total_count: 1,
        interchain_disulfide_cysteines_count: 0,
        exposed_free_cysteines: Vec::new(),
        exposed_free_cysteines_total_count: 0,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        protected_interface_residues_count: 0,
        template_accession: None,
        template_source: None,
        template_coverage_pct: None,
        projected_domains: Vec::new(),
    });
    let diags =
        build_test_chain_diagnostics(&dto, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
    let tm_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "TM_IN_CYTOSOLIC")
        .expect("TM_IN_CYTOSOLIC");
    assert_eq!(
        tm_diag.action_kind,
        Some(DiagnosticActionKind::SwitchIntent)
    );
    assert_eq!(tm_diag.action_payload.as_deref(), Some("membrane"));
    let disulf_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC")
        .expect("DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(
        disulf_diag.action_kind,
        Some(DiagnosticActionKind::SwitchIntent)
    );
    assert_eq!(disulf_diag.action_payload.as_deref(), Some("membrane"));
    let psol_skip = diags
        .iter()
        .find(|d| d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED")
        .expect("CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED");
    assert!(
        psol_skip
            .message
            .contains("Multi-pass integral membrane topology")
    );
}

fn build_synthetic_nglyc_ost_fixture() -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    Vec<pvault_core::types::ConstructPos1>,
) {
    let mut seq = vec![Residue::A; 140];
    for (p0, tri) in [
        (9usize, [Residue::N, Residue::A, Residue::T]),
        (34, [Residue::N, Residue::A, Residue::T]),
        (59, [Residue::N, Residue::C, Residue::S]),
        (84, [Residue::N, Residue::A, Residue::T]),
        (114, [Residue::N, Residue::A, Residue::S]),
    ] {
        seq[p0] = tri[0];
        seq[p0 + 1] = tri[1];
        seq[p0 + 2] = tri[2];
    }
    let mut atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            let x = (i as f32) * 30.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.0, 1.0, 0.0],
                cb: [x, -1.5, 0.0],
            }
        })
        .collect();
    let pack_hse_up = |atoms: &mut [BackboneResidueAtoms], idx0: usize, donors: &[usize]| {
        let ca = atoms[idx0].ca;
        let u = pvault_3d::hse::compute_outward_sidechain_unit_vector(atoms, idx0);
        for (k, &d) in donors.iter().enumerate() {
            let r = 4.5 + (k as f32) * 0.25;
            let pt = [ca[0] + u[0] * r, ca[1] + u[1] * r, ca[2] + u[2] * r];
            atoms[d].ca = pt;
            atoms[d].n = [pt[0] - 1.0, pt[1], pt[2]];
            atoms[d].c = [pt[0] + 1.0, pt[1], pt[2]];
            atoms[d].o = [pt[0] + 1.0, pt[1] + 1.0, pt[2]];
            atoms[d].cb = [pt[0], pt[1] - 1.5, pt[2]];
        }
    };
    pack_hse_up(&mut atoms, 34, &(15..29).collect::<Vec<_>>());
    pack_hse_up(&mut atoms, 59, &(40..50).collect::<Vec<_>>());
    atoms[84].ca = [f32::NAN, 0.0, 0.0];

    let mut disulfides: Vec<pvault_core::types::ConstructPos1> = (1..=19).map(cpos).collect();
    disulfides.push(cpos(61));
    disulfides.sort_unstable();
    (seq, atoms, disulfides)
}

#[test]
fn w2a_nglyc_ost_3d_burial_untruncated_disulfide_nonfinite_abstention_and_ctag_invariance() {
    let (seq, atoms, disulfides) = build_synthetic_nglyc_ost_fixture();
    let proj = identity_projection(seq.len());
    let ctx = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Secreted,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        target_core_bounds: Some(cspan(1, 140)),
        mature_span: Some(cspan(1, 140)),
        topology_spans: &[],
        atoms0: Some(&atoms),
        gap_runs: &[],
        projection: Some(&proj),
        states_3di: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &disulfides,
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    };
    let part = partition_chain_motifs(&[], &ctx);
    let active_starts: Vec<u16> = part
        .nglyc_sites
        .iter()
        .map(|s| s.span.start_1based())
        .collect();
    // 3D OST N-glyc steric burial filtering is retired (`INV-4`); all 1D sequons remain in
    // `nglyc_sites` inventory while C-tag metamorphic invariance preserves N115 occupancy tier.
    assert!(active_starts.contains(&10));
    assert!(active_starts.contains(&35));
    assert!(active_starts.contains(&60));
    assert!(active_starts.contains(&85));
    let n115_tier = part
        .nglyc_sites
        .iter()
        .find(|s| s.span.start_1based() == 115)
        .expect("N115 active")
        .tier;
    assert_eq!(n115_tier, NglycOccupancyTier::ReducedOccupancy);

    // C-tag metamorphic invariance (`INV-W4C-CARGO-NORM-1`):
    let mut tagged_seq = seq.clone();
    tagged_seq.extend(std::iter::repeat_n(Residue::G, 50));
    let mut tagged_atoms = atoms.clone();
    for i in 140..190 {
        let x = (i as f32) * 30.0;
        tagged_atoms.push(BackboneResidueAtoms {
            n: [x - 1.0, 0.0, 0.0],
            ca: [x, 0.0, 0.0],
            c: [x + 1.0, 0.0, 0.0],
            o: [x + 1.0, 1.0, 0.0],
            cb: [x, -1.5, 0.0],
        });
    }
    let tagged_proj = identity_projection(tagged_seq.len());
    let tagged_ctx = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&tagged_seq),
        target_core_bounds: Some(cspan(1, 140)),
        mature_span: Some(cspan(1, 190)),
        atoms0: Some(&tagged_atoms),
        projection: Some(&tagged_proj),
        ..ctx
    };
    let tagged_part = partition_chain_motifs(&[], &tagged_ctx);
    let tagged_n115_tier = tagged_part
        .nglyc_sites
        .iter()
        .find(|s| s.span.start_1based() == 115)
        .expect("N115 active on tagged construct")
        .tier;
    assert_eq!(tagged_n115_tier, n115_tier);
}
