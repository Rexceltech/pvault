#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Criterion benchmark harness uses synthetic sizes and expect on deterministic fixtures"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_3d::constellation::ConstellationSpec;
use pvault_3d::export::{
    ExportAtomScope, ExportBFactorMode, ExportFormat, ExportSequenceMode, ExportTempFactorTrack,
    PdbExportSpec, StructureExportSpec, format_pdb_with_provenance, format_structure_export,
};
use pvault_3d::hse::{
    PerResidue3dQuality, ResidueEvolutionaryPrior, compute_spatial_conservation_hse_and_sap,
    detect_serp_crystallization_patches, propose_pross_surface_rescue,
};
use pvault_3d::membrane_slab::{MembraneSlabInput, detect_membrane_slab};
use pvault_3d::metrics::{LddtInclusionRadius, compute_ca_lddt_normalized};
use pvault_3d::mpnn::format::canonical_tensor_lengths;
use pvault_3d::mpnn::{
    AlignedWeightsBuf, MPNN_VOCAB_SIZE, MpnnBackboneInput, MpnnConfig, MpnnModelKind, MpnnScratch,
    MpnnSequenceInput, forward_causal, score_single_mutants_tied_ddg,
    score_single_mutants_tied_ddg_ensemble, score_single_mutants_tied_ddg_target_only,
    serialize_mpnn_weights, unconditional_probs,
};
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, QuantizedResidueTorsion, dist_sq,
    synthesize_ideal_backbone,
};
use pvault_3d::pdb_ingest::encode_inline_structure_query;
use pvault_3d::picking::{SpatialContactRadius, find_spatial_contacts_angstroms};
use pvault_3d::ribbon::{
    RibbonColorMode, RibbonMeshSpec, StructureRepMode, build_cartoon_ribbon_mesh_with_target,
    build_ribbon_mesh, recolor_ribbon_mesh_with_target_in_place, resolve_residue_color_with_mode,
};
use pvault_3d::sidechain::reconstruct_chain_heavy_atoms;
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{ModelAtomIdx0, Residue, SecondaryStructure};
use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Duration;

struct SyntheticChainFixture {
    seq: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    frame: AnchoredTorsionFrame,
    ss: Vec<SecondaryStructure>,
    violated_atoms: Vec<ModelAtomIdx0>,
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
        let max_idx = u16::try_from(len.saturating_sub(1)).unwrap_or(0);
        let violated_atoms = vec![
            ModelAtomIdx0::new(45.min(max_idx)).expect("valid atom idx"),
            ModelAtomIdx0::new(175.min(max_idx)).expect("valid atom idx"),
            ModelAtomIdx0::new(248.min(max_idx)).expect("valid atom idx"),
        ];
        let target_ascii: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
        Self {
            seq,
            atoms,
            frame,
            ss,
            violated_atoms,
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

fn fixture_200aa() -> &'static SyntheticChainFixture {
    static FIXTURE_200: OnceLock<SyntheticChainFixture> = OnceLock::new();
    FIXTURE_200.get_or_init(|| SyntheticChainFixture::build(200))
}

fn fixture_mpnn_128_48_weights() -> &'static AlignedWeightsBuf {
    static WEIGHTS: OnceLock<AlignedWeightsBuf> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let cfg = MpnnConfig {
            hidden_dim: 128,
            pos_emb_dim: 16,
            num_enc_layers: 3,
            num_dec_layers: 3,
            k_neighbors: 48,
            num_rbf: 16,
            max_rel_pos: 32,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = canonical_tensor_lengths(cfg);
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(t, &n)| {
                (0..n)
                    .map(|i| (((t * 13 + i * 7) % 31) as f32 - 15.0) * 0.005)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        serialize_mpnn_weights(
            cfg,
            MpnnModelKind::ProteinMpnn,
            &refs,
            "Synthetic benchmark ProteinMPNN weights (d=128, k=48, 3+3).",
        )
        .expect("serialize benchmark MPNN weights")
    })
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
        let target_atom = ModelAtomIdx0::new(175).expect("valid atom idx");
        b.iter(|| {
            let hits = find_spatial_contacts_angstroms(
                black_box(&fx.atoms),
                black_box(target_atom),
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
                black_box(&fx.violated_atoms),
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
            &fx.violated_atoms,
            Some(&fx.target_ascii),
        );
        b.iter(|| {
            recolor_ribbon_mesh_with_target_in_place(
                black_box(&mut mesh),
                black_box(&fx.seq),
                fx.seq.len(),
                black_box(RibbonColorMode::TargetSequenceMatch),
                None,
                black_box(&fx.violated_atoms),
                Some(black_box(&fx.target_ascii)),
            );
            black_box(mesh.vertices[0].flags)
        });
    });

    group.bench_function("reconstruct_chain_heavy_atoms_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let chain = reconstruct_chain_heavy_atoms(
                black_box(&fx.seq),
                black_box(&fx.atoms),
                Some(black_box(&fx.frame)),
            );
            black_box((chain.atoms.len(), chain.bonds.len()))
        });
    });

    for (bench_name, rep_mode) in [
        ("build_stick_mesh_393aa", StructureRepMode::Stick),
        ("build_sphere_mesh_393aa", StructureRepMode::Sphere),
        (
            "build_gaussian_surface_mesh_393aa",
            StructureRepMode::Surface,
        ),
    ] {
        group.bench_function(bench_name, |b| {
            let fx = fixture_393aa();
            b.iter(|| {
                let spec = RibbonMeshSpec::new(
                    black_box(&fx.seq),
                    black_box(&fx.atoms),
                    black_box(&fx.ss),
                )
                .with_rep_mode(rep_mode)
                .with_spatial_pooling_3d(true)
                .with_chi_frame(black_box(&fx.frame))
                .with_color_mode(RibbonColorMode::HydrophobicityKd)
                .with_violated_atoms(black_box(&fx.violated_atoms))
                .with_target_aligned_ascii(black_box(&fx.target_ascii));
                let mesh = build_ribbon_mesh(&spec);
                black_box((mesh.vertices.len(), mesh.opaque_index_count))
            });
        });
    }

    group.throughput(Throughput::Elements(300));
    group.bench_function("inline_pdb_encode_3di_300aa", |b| {
        let fx300 = SyntheticChainFixture::build(300);
        let pdb_text = format_pdb_with_provenance(&PdbExportSpec {
            accession: "BENCH_300AA",
            description: "Synthetic 300aa PDB benchmark fixture",
            residues: &fx300.seq,
            frame: &fx300.frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::PredictedPlddt {
                per_residue: &[],
                fallback_mean: Some(92),
            },
            provenance: None,
        })
        .expect("format_pdb");
        b.iter(|| {
            let encoded = encode_inline_structure_query(black_box(&pdb_text)).expect("encode");
            black_box(encoded.states_3di.len())
        });
    });

    group.bench_function("constellation_triad_eval_393aa", |b| {
        let fx = fixture_393aa();
        let spec = ConstellationSpec::parse("S-H:2.5..12.0, H-D:2.5..12.0").expect("parse");
        b.iter(|| {
            let s1 = spec.matches_stage1_residues(black_box(&fx.seq), 0);
            let s2 = s1 && spec.matches_stage2_atoms(black_box(&fx.seq), black_box(&fx.atoms), 0);
            black_box(s2)
        });
    });

    group.bench_function("constellation_triad_eval_frame_393aa", |b| {
        let fx = fixture_393aa();
        let spec = ConstellationSpec::parse("16S-27H:2.5..12.0, 27H-43D:2.5..12.0").expect("parse");
        b.iter(|| {
            let s1 = spec.matches_stage1_residues(black_box(&fx.seq), 0);
            let s2 = s1
                && spec
                    .matches_stage2_frame(black_box(&fx.seq), black_box(&fx.frame), 0, 0)
                    .expect("matches_stage2_frame");
            black_box(s2)
        });
    });

    group.throughput(Throughput::Elements(393));
    group.bench_function("hse_sap_serp_393aa", |b| {
        let fx = fixture_393aa();
        let priors: Vec<ResidueEvolutionaryPrior> = fx
            .seq
            .iter()
            .enumerate()
            .map(|(i, &wt)| ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
                wt_residue: wt,
                aa_log2_odds: [1.2; 20],
                aa_freq_pct: [15; 20],
                shannon_entropy_bits: 1.5,
                occupancy: 0.95,
                is_protected_site: false,
                has_msa_coverage: true,
                t_jet: pvault_core::epistasis::OptionalUnitQ8::NONE,
            })
            .collect();
        b.iter(|| {
            let (hotspots, _) = compute_spatial_conservation_hse_and_sap(
                black_box(&fx.atoms),
                Some(black_box(&fx.seq)),
                None,
            );
            let pross = propose_pross_surface_rescue(black_box(&hotspots), black_box(&priors));
            let serp = detect_serp_crystallization_patches(
                black_box(&fx.atoms),
                black_box(&hotspots),
                black_box(&priors),
                PerResidue3dQuality::Unannotated,
            );
            black_box((pross.len(), serp.len()))
        });
    });

    group.bench_function("membrane_slab_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let res = detect_membrane_slab(&MembraneSlabInput::new(
                black_box(&fx.atoms),
                black_box(&fx.seq),
                &[],
                PerResidue3dQuality::Unannotated,
            ));
            black_box((res.class, res.spans.len(), res.slab_energy))
        });
    });

    group.bench_function("export_pdb_catrace_393aa", |b| {
        let fx = fixture_393aa();
        let spec = StructureExportSpec {
            format: ExportFormat::Pdb,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::Native,
            start_1based: 1,
            end_1based: fx.seq.len(),
            include_provenance: false,
            accession: "BENCH_393AA",
            title: "CaTrace export benchmark",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &fx.seq,
            backbone_atoms: &fx.atoms,
            chi_frame: Some(&fx.frame),
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: None,
            target_label: None,
            provenance: None,
        };
        b.iter(|| {
            let out = format_structure_export(black_box(&spec));
            black_box(out.content.len())
        });
    });

    group.bench_function("export_pdb_heavy_backbone_393aa", |b| {
        let fx = fixture_393aa();
        let spec = StructureExportSpec {
            format: ExportFormat::Pdb,
            atom_scope: ExportAtomScope::HeavyBackbone,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::Native,
            start_1based: 1,
            end_1based: fx.seq.len(),
            include_provenance: false,
            accession: "BENCH_393AA",
            title: "HeavyBackbone export benchmark",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &fx.seq,
            backbone_atoms: &fx.atoms,
            chi_frame: Some(&fx.frame),
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: None,
            target_label: None,
            provenance: None,
        };
        b.iter(|| {
            let out = format_structure_export(black_box(&spec));
            black_box(out.content.len())
        });
    });

    group.bench_function("resolve_residue_color_loop_393aa", |b| {
        let fx = fixture_393aa();
        b.iter(|| {
            let mut sum = 0.0_f32;
            for r in 0..fx.seq.len() {
                let c = resolve_residue_color_with_mode(
                    black_box(r),
                    black_box(fx.seq.len()),
                    black_box(fx.ss[r]),
                    black_box(RibbonColorMode::SecondaryStructure),
                    None,
                    false,
                );
                sum += c[0];
            }
            black_box(sum)
        });
    });

    group.finish();

    let mut mpnn_group = c.benchmark_group("mpnn_200aa");
    mpnn_group.warm_up_time(Duration::from_secs(1));
    mpnn_group.measurement_time(Duration::from_secs(6));
    mpnn_group.sample_size(20);
    mpnn_group.throughput(Throughput::Elements(200));

    mpnn_group.bench_function("mpnn_unconditional_200aa", |b| {
        let fx = fixture_200aa();
        let wbuf = fixture_mpnn_128_48_weights();
        let weights = wbuf.as_view().expect("mpnn view");
        let bb = MpnnBackboneInput::single_chain(&fx.atoms);
        let mut scratch = MpnnScratch::new();
        b.iter(|| {
            let out = unconditional_probs(black_box(&weights), black_box(&bb), &mut scratch)
                .expect("unconditional");
            black_box(out.log_probs[0][0])
        });
    });

    mpnn_group.bench_function("mpnn_causal_200aa", |b| {
        let fx = fixture_200aa();
        let wbuf = fixture_mpnn_128_48_weights();
        let weights = wbuf.as_view().expect("mpnn view");
        let bb = MpnnBackboneInput::single_chain(&fx.atoms);
        let seq_in = MpnnSequenceInput::new(bb, &fx.seq);
        let order: Vec<usize> = (0..fx.seq.len()).collect();
        let mut scratch = MpnnScratch::new();
        b.iter(|| {
            let out = forward_causal(
                black_box(&weights),
                black_box(&seq_in),
                black_box(&order),
                &mut scratch,
            )
            .expect("causal");
            black_box(out.sequence_nll)
        });
    });

    mpnn_group.bench_function("mpnn_tied_ddg_200aa", |b| {
        let fx = fixture_200aa();
        let wbuf = fixture_mpnn_128_48_weights();
        let weights = wbuf.as_view().expect("mpnn view");
        let bb = MpnnBackboneInput::single_chain(&fx.atoms);
        let seq_in = MpnnSequenceInput::new(bb, &fx.seq);
        let mut scratch = MpnnScratch::new();
        b.iter(|| {
            let out = score_single_mutants_tied_ddg(
                black_box(&weights),
                black_box(&seq_in),
                &mut scratch,
            )
            .expect("tied_ddg");
            black_box(out.ddg_log_odds[0][0])
        });
    });

    mpnn_group.bench_function("mpnn_tied_ddg_ensemble_2ckpt_200aa", |b| {
        let fx = fixture_200aa();
        let wbuf = fixture_mpnn_128_48_weights();
        let w1 = wbuf.as_view().expect("mpnn view 1");
        let w2 = wbuf.as_view().expect("mpnn view 2");
        let bb = MpnnBackboneInput::single_chain(&fx.atoms);
        let seq_in = MpnnSequenceInput::new(bb, &fx.seq);
        let mut scratch = MpnnScratch::new();
        b.iter(|| {
            let out = score_single_mutants_tied_ddg_ensemble(
                black_box(&[&w1, &w2]),
                black_box(&seq_in),
                &mut scratch,
            )
            .expect("tied_ddg_ensemble");
            black_box(out.ddg_log_odds[0][0])
        });
    });

    mpnn_group.bench_function("mpnn_tied_ddg_multichain_200aa_plus_120aa_ctx", |b| {
        let fx = fixture_200aa();
        let wbuf = fixture_mpnn_128_48_weights();
        let weights = wbuf.as_view().expect("mpnn view");
        let target_len = fx.atoms.len();
        let partner_len = 120usize;
        let mut atoms = fx.atoms.clone();
        for a in fx.atoms.iter().take(partner_len) {
            atoms.push(pvault_3d::nerf::BackboneResidueAtoms {
                n: [a.n[0], a.n[1] + 6.5, a.n[2]],
                ca: [a.ca[0], a.ca[1] + 6.5, a.ca[2]],
                c: [a.c[0], a.c[1] + 6.5, a.c[2]],
                o: [a.o[0], a.o[1] + 6.5, a.o[2]],
                cb: [a.cb[0], a.cb[1] + 6.5, a.cb[2]],
            });
        }
        let mut seq = fx.seq.clone();
        seq.extend_from_slice(&fx.seq[..partner_len]);
        let mut chain_ids = vec![0u16; target_len];
        chain_ids.resize(target_len + partner_len, 1u16);
        let bb = MpnnBackboneInput::single_chain(&atoms).with_chain_ids(&chain_ids);
        let seq_in = MpnnSequenceInput::new(bb, &seq);
        let mut scratch = MpnnScratch::new();
        b.iter(|| {
            let out = score_single_mutants_tied_ddg_target_only(
                black_box(&weights),
                black_box(&seq_in),
                target_len,
                &mut scratch,
            )
            .expect("multichain tied_ddg");
            black_box(out.ddg_log_odds[0][0])
        });
    });

    mpnn_group.finish();
}

criterion_group!(benches, bench_p3d);
criterion_main!(benches);
