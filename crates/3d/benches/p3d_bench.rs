#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Criterion benchmark harness uses synthetic sizes and expect on deterministic fixtures"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_3d::metrics::{LddtInclusionRadius, compute_ca_lddt_normalized};
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, QuantizedResidueTorsion, dist_sq,
    synthesize_ideal_backbone,
};
use pvault_3d::picking::{SpatialContactRadius, find_spatial_contacts_angstroms};
use pvault_3d::ribbon::{
    RibbonColorMode, build_cartoon_ribbon_mesh_with_target,
    recolor_ribbon_mesh_with_target_in_place,
};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{CentroidPos, Residue, SecondaryStructure};
use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Duration;

struct SyntheticChainFixture {
    seq: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    frame: AnchoredTorsionFrame,
    ss: Vec<SecondaryStructure>,
    violated_cols: Vec<CentroidPos>,
    target_ascii: Vec<u8>,
}

impl SyntheticChainFixture {
    fn build(len: usize) -> Self {
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                let phi = -1.05 + (i as f32 * 0.01).sin() * 0.15;
                let psi = -0.78 + (i as f32 * 0.01).cos() * 0.15;
                (phi, psi, std::f32::consts::PI)
            })
            .collect();
        let ideal_atoms = synthesize_ideal_backbone(&seq, &angles);
        let frame =
            AnchoredTorsionFrame::from_cartesian(&seq, &ideal_atoms, None).expect("from_cartesian");
        let atoms = frame.reconstruct_full(&seq).expect("reconstruct_full");
        let ss: Vec<SecondaryStructure> = frame
            .torsions
            .iter()
            .map(QuantizedResidueTorsion::secondary_structure)
            .collect();
        let violated_cols = vec![
            CentroidPos(45),
            CentroidPos(175.min(u16::try_from(len.saturating_sub(1)).unwrap_or(0))),
            CentroidPos(248.min(u16::try_from(len.saturating_sub(1)).unwrap_or(0))),
        ];
        let target_ascii: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
        Self {
            seq,
            atoms,
            frame,
            ss,
            violated_cols,
            target_ascii,
        }
    }
}

fn fixture_250aa() -> &'static SyntheticChainFixture {
    static FIXTURE_250: OnceLock<SyntheticChainFixture> = OnceLock::new();
    FIXTURE_250.get_or_init(|| SyntheticChainFixture::build(250))
}

fn fixture_393aa() -> &'static SyntheticChainFixture {
    static FIXTURE_393: OnceLock<SyntheticChainFixture> = OnceLock::new();
    FIXTURE_393.get_or_init(|| SyntheticChainFixture::build(393))
}

fn bench_p3d(c: &mut Criterion) {
    // Preserve exact historical flat benchmark ID `nerf_reconstruct_250aa`
    c.bench_function("nerf_reconstruct_250aa", |b| {
        let fx = fixture_250aa();
        b.iter(|| {
            let atoms = fx
                .frame
                .reconstruct_full(black_box(&fx.seq))
                .expect("reconstruct_full 250aa");
            black_box(atoms.len())
        });
    });

    let mut group = c.benchmark_group("p3d_micro");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(4));
    group.sample_size(200);
    group.throughput(Throughput::Elements(393));

    group.bench_function("nerf_reconstruct_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let atoms = fx
                .frame
                .reconstruct_full(black_box(&fx.seq))
                .expect("reconstruct_full 393aa");
            black_box(atoms.len())
        });
    });

    group.bench_function("nerf_local_pair_distance_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let seg1 = fx
                .frame
                .reconstruct_segment(black_box(&fx.seq), 45..46)
                .expect("seg1");
            let seg2 = fx
                .frame
                .reconstruct_segment(black_box(&fx.seq), 280..281)
                .expect("seg2");
            let d = dist_sq(seg1[0].ca, seg2[0].ca).sqrt();
            black_box(d)
        });
    });

    group.bench_function("nerf_from_cartesian_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let frame = AnchoredTorsionFrame::from_cartesian(
                black_box(&fx.seq),
                black_box(&fx.atoms),
                None,
            )
            .expect("from_cartesian 393aa");
            black_box(frame.len())
        });
    });

    group.bench_function("lddt_ca_normalized_393aa", |b| {
        let fx = fixture_393aa();
        let aligned_pairs: Vec<(u16, u16)> = (0..380u16).map(|i| (i, i)).collect();
        b.iter(|| {
            let rep = compute_ca_lddt_normalized(
                black_box(&fx.atoms),
                black_box(&fx.atoms),
                black_box(&aligned_pairs),
                LddtInclusionRadius::default(),
            );
            black_box(rep.global_lddt)
        });
    });

    group.throughput(Throughput::Elements(194));
    group.bench_function("nerf_slice_domain_194aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let (dom_seq, dom_frame) = fx
                .frame
                .slice_domain(black_box(&fx.seq), 94..288)
                .expect("slice_domain 194aa");
            black_box((dom_seq.len(), dom_frame.len()))
        });
    });

    group.throughput(Throughput::Elements(393));
    group.bench_function("extract_3di_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let s3di = extract_3di_sequence(black_box(&fx.atoms));
            black_box(s3di.len())
        });
    });

    group.bench_function("spatial_contacts_5a_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let hits = find_spatial_contacts_angstroms(
                black_box(&fx.atoms),
                black_box(CentroidPos(175)),
                black_box(SpatialContactRadius::DEFAULT_5A),
            );
            black_box(hits.len())
        });
    });

    group.bench_function("build_ribbon_mesh_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let mesh = build_cartoon_ribbon_mesh_with_target(
                black_box(&fx.seq),
                black_box(&fx.atoms),
                black_box(&fx.ss),
                None,
                black_box(&fx.violated_cols),
                Some(black_box(&fx.target_ascii)),
            );
            black_box(mesh.vertices.len())
        });
    });

    group.bench_function("recolor_ribbon_mesh_393aa", |b| {
        let fx = fixture_393aa();
        let mut mesh = build_cartoon_ribbon_mesh_with_target(
            &fx.seq,
            &fx.atoms,
            &fx.ss,
            None,
            &fx.violated_cols,
            Some(&fx.target_ascii),
        );
        b.iter(|| {
            recolor_ribbon_mesh_with_target_in_place(
                black_box(&mut mesh),
                black_box(&fx.seq),
                fx.seq.len(),
                black_box(RibbonColorMode::TargetSequenceMatch),
                None,
                black_box(&fx.violated_cols),
                Some(black_box(&fx.target_ascii)),
            );
            black_box(mesh.vertices[0].flags)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_p3d);
criterion_main!(benches);
