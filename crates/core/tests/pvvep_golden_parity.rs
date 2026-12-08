//! Env-gated golden numerical parity (`max |Δ| < 1e-4` across all 3 regimes on full `h_i`,
//! `J_ij`, `indel_logits`, `single_delta_e`, `multi_delta_e`) and `L = 256` pure-Rust CPU
//! latency benchmark against an exported `PVVEP01` model file.
//!
//! Run in release mode with:
//! `PVAULT_PVVEP_MODEL=/path/to/model.pvvep PVAULT_PVVEP_PARITY_DIR=/path/to/ref cargo test --release -p pvault-core --test pvvep_golden_parity -- --ignored --nocapture`

#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "Integration parity & benchmark test assertions"
)]

use pvault_core::biophysics::pvvep::{
    AlignedPvvepBuf, Pvvep02EvoCladeExtra, Pvvep02FusionConfig, Pvvep02FusionMode,
    Pvvep02PartnerInput, Pvvep02Scratch, Pvvep02Struct3dExtra, Pvvep02TowerOutput,
    Pvvep02WeightsView, PvvepAnyWeightsProof, PvvepApcMiCsr, PvvepModalityRegime,
    PvvepPhyloMsaInput, PvvepProteinInput, PvvepScratch, PvvepStruct3dInput,
    PvvepStructureModality, PvvepWeightsView, compute_pvvep02_tower_rms_scale, f32_to_f16_bits,
    fuse_pvvep02_towers, fuse_pvvep02_towers_with_gemme, infer_pvvep, run_pvvep02_evo_forward,
    run_pvvep02_struct3d_forward, score_multi_mutant_delta_e, score_pvvep02_multi_mutant,
    score_pvvep02_single_mutant, score_pvvep02_tower_single_delta_e, score_single_mutant_delta_e,
    validate_pvvep_any_bytes, validate_pvvep_bytes, validate_pvvep02_bytes,
};
use std::path::Path;
use std::time::Instant;

fn read_bin_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read f32 bin");
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn read_bin_u32(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).expect("read u32 bin");
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn read_bin_i32(path: &Path) -> Vec<i32> {
    let bytes = std::fs::read(path).expect("read i32 bin");
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    chunks.iter().map(|c| i32::from_le_bytes(*c)).collect()
}

fn read_bin_u16(path: &Path) -> Vec<u16> {
    let bytes = std::fs::read(path).expect("read u16 bin");
    let (chunks, rem) = bytes.as_chunks::<2>();
    assert!(rem.is_empty());
    chunks.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

fn read_bin_i16(path: &Path) -> Vec<i16> {
    let bytes = std::fs::read(path).expect("read i16 bin");
    let (chunks, rem) = bytes.as_chunks::<2>();
    assert!(rem.is_empty());
    chunks.iter().map(|c| i16::from_le_bytes(*c)).collect()
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    let mut best = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value detected");
        best = best.max((x - y).abs());
    }
    best
}

fn run_l256_latency_bench(view: &PvvepWeightsView<'_>) {
    let l = 256usize;
    let mut coords = vec![0.0_f32; l * 12];
    for i in 0..l {
        let t = i as f32 * 0.55;
        let base = i * 12;
        coords[base] = t.cos() * 2.3;
        coords[base + 1] = t.sin() * 2.3;
        coords[base + 2] = i as f32 * 1.5;
        coords[base + 3] = t.cos() * 2.3 + 1.45;
        coords[base + 4] = t.sin() * 2.3;
        coords[base + 5] = i as f32 * 1.5 + 0.1;
        coords[base + 6] = t.cos() * 2.3 + 2.1;
        coords[base + 7] = t.sin() * 2.3 + 1.2;
        coords[base + 8] = i as f32 * 1.5 + 0.7;
        coords[base + 9] = t.cos() * 2.3 + 2.1;
        coords[base + 10] = t.sin() * 2.3 + 2.4;
        coords[base + 11] = i as f32 * 1.5 + 0.7;
    }
    let coord_mask = vec![true; l];
    let dssp_3di_u8 = vec![(1u8) | (5u8 << 2); l];
    let hse = vec![0.5_f32; l * 2];
    let plddt = vec![88.0_f32; l];
    let mut shell0 = vec![0u8; l * 20];
    for i in 0..l {
        shell0[i * 20 + (i % 20)] = 255;
    }
    let scalars = vec![0.4_f32; l * 4];
    let has_msa_col = vec![true; l];
    let wt_aa: Vec<u8> = (0..l).map(|i| u8::try_from(i % 20).unwrap_or(0)).collect();

    let mut scratch = PvvepScratch::new();
    for (name, regime) in [
        ("DUAL_3D_MSA", PvvepModalityRegime::Dual3dMsa),
        ("STRUCT_3D_ONLY", PvvepModalityRegime::Struct3dOnly),
        ("MSA_ONLY", PvvepModalityRegime::MsaOnly),
    ] {
        let input = PvvepProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: regime.uses_3d().then_some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coords,
                coord_mask: &coord_mask,
                dssp_3di_u8: Some(&dssp_3di_u8),
                hse_up_down: Some(&hse),
                plddt: Some(&plddt),
                modality: PvvepStructureModality::AlphaFold,
                resolution_hundredths: 0,
            }),
            phylo_msa: regime.uses_msa().then_some(PvvepPhyloMsaInput {
                shell_profiles_u8: [Some(&shell0), Some(&shell0), None],
                shell_log1p_neff: [4.2, 3.1, 0.0],
                tier_neff: 95.0,
                tier_scalars: Some(&scalars),
                has_msa_col: &has_msa_col,
                apc_mi: None,
            }),
            regime_override: Some(regime),
        };
        // Warmup 2 runs
        for _ in 0..2 {
            let out = infer_pvvep(view, &input, &mut scratch).expect("warmup");
            let _ = score_single_mutant_delta_e(&out, &wt_aa);
        }
        let mut times_ms = Vec::with_capacity(11);
        for _ in 0..11 {
            let t0 = Instant::now();
            let out = infer_pvvep(view, &input, &mut scratch).expect("bench");
            let _ = score_single_mutant_delta_e(&out, &wt_aa);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(f64::total_cmp);
        println!(
            "BENCH L=256 {name}: median={:.2} ms, min={:.2} ms, p95={:.2} ms",
            times_ms[5], times_ms[0], times_ms[10]
        );
    }
}

#[test]
#[ignore = "Requires PVAULT_PVVEP_MODEL and PVAULT_PVVEP_PARITY_DIR environment variables"]
fn pvvep01_real_model_three_regime_golden_parity_and_l256_bench() {
    let model_path = std::env::var("PVAULT_PVVEP_MODEL")
        .expect("set PVAULT_PVVEP_MODEL to exported .pvvep path");
    let ref_dir_str = std::env::var("PVAULT_PVVEP_PARITY_DIR")
        .expect("set PVAULT_PVVEP_PARITY_DIR to parity reference dir");
    let ref_dir = Path::new(&ref_dir_str);

    let raw_model = std::fs::read(&model_path).expect("read .pvvep");
    let aligned = AlignedPvvepBuf::from_slice(&raw_model);
    let proof = validate_pvvep_bytes(aligned.as_bytes()).expect("validate real .pvvep");
    let t_view = Instant::now();
    let view =
        PvvepWeightsView::from_validated_bytes(aligned.as_bytes(), proof).expect("zero-copy view");
    let view_ns = t_view.elapsed().as_nanos();
    println!(
        "Validated real PVVEP01: members={} d={} layers={} k={} view_construct={} ns",
        view.num_members(),
        view.config().hidden_dim,
        view.config().num_layers,
        view.config().k_neighbors,
        view_ns
    );

    let meta_str = std::fs::read_to_string(ref_dir.join("meta.json")).expect("read meta.json");
    let meta: serde_json::Value = serde_json::from_str(&meta_str).expect("parse meta.json");
    let l = meta["seq_len"].as_u64().expect("seq_len") as usize;
    let modality_u8 = meta["modality"].as_u64().expect("modality") as u8;
    let modality = match modality_u8 {
        1 => PvvepStructureModality::Experimental,
        2 => PvvepStructureModality::AlphaFold,
        _ => PvvepStructureModality::None,
    };
    let resolution_hundredths = meta["resolution_hundredths"].as_u64().expect("res") as u16;
    let tier_neff = meta["tier_neff"].as_f64().expect("tier_neff") as f32;
    let shell_log1p_neff = [
        meta["shell_log1p_neff"][0].as_f64().expect("s0") as f32,
        meta["shell_log1p_neff"][1].as_f64().expect("s1") as f32,
        meta["shell_log1p_neff"][2].as_f64().expect("s2") as f32,
    ];
    let shell_present = [
        meta["shell_present"][0].as_bool().expect("p0"),
        meta["shell_present"][1].as_bool().expect("p1"),
        meta["shell_present"][2].as_bool().expect("p2"),
    ];

    let aa_u8 = std::fs::read(ref_dir.join("aa_u8.bin")).expect("aa_u8");
    let coord_n_ca_c_o = read_bin_f32(&ref_dir.join("coord_n_ca_c_o.bin"));
    let coord_mask: Vec<bool> = std::fs::read(ref_dir.join("coord_mask_u8.bin"))
        .expect("coord_mask")
        .into_iter()
        .map(|b| b != 0)
        .collect();
    let coord_qual = read_bin_f32(&ref_dir.join("coord_qual_f32.bin"));
    let dssp_3di_u8 = std::fs::read(ref_dir.join("dssp_3di_u8.bin")).expect("dssp_3di_u8");
    let hse_up_down = read_bin_f32(&ref_dir.join("hse_up_down_f32.bin"));
    let has_msa_col: Vec<bool> = std::fs::read(ref_dir.join("has_msa_col_u8.bin"))
        .expect("has_msa_col")
        .into_iter()
        .map(|b| b != 0)
        .collect();
    let shells: [Option<Vec<u8>>; 3] = core::array::from_fn(|s| {
        shell_present[s]
            .then(|| std::fs::read(ref_dir.join(format!("shell_{s}_u8.bin"))).expect("shell"))
    });
    let tier_scalars = read_bin_f32(&ref_dir.join("tier_scalars_f32.bin"));
    let apc_row_offsets = read_bin_u32(&ref_dir.join("apc_row_offsets_u32.bin"));
    let apc_edge_dst = read_bin_u16(&ref_dir.join("apc_edge_dst_u16.bin"));
    let apc_edge_val = read_bin_f32(&ref_dir.join("apc_edge_val_f32.bin"));

    let mut scratch = PvvepScratch::new();
    let tol = 1.0e-4_f32;

    for (r_name, regime) in [
        ("DUAL_3D_MSA", PvvepModalityRegime::Dual3dMsa),
        ("STRUCT_3D_ONLY", PvvepModalityRegime::Struct3dOnly),
        ("MSA_ONLY", PvvepModalityRegime::MsaOnly),
    ] {
        let input = PvvepProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coord_n_ca_c_o,
                coord_mask: &coord_mask,
                dssp_3di_u8: Some(&dssp_3di_u8),
                hse_up_down: Some(&hse_up_down),
                plddt: (modality == PvvepStructureModality::AlphaFold)
                    .then_some(coord_qual.as_slice()),
                modality,
                resolution_hundredths,
            }),
            phylo_msa: Some(PvvepPhyloMsaInput {
                shell_profiles_u8: [
                    shells[0].as_deref(),
                    shells[1].as_deref(),
                    shells[2].as_deref(),
                ],
                shell_log1p_neff,
                tier_neff,
                tier_scalars: Some(&tier_scalars),
                has_msa_col: &has_msa_col,
                apc_mi: Some(PvvepApcMiCsr {
                    row_offsets: &apc_row_offsets,
                    edge_dst: &apc_edge_dst,
                    edge_val: &apc_edge_val,
                    base_offset: 0,
                    is_window_local: false,
                }),
            }),
            regime_override: Some(regime),
        };

        let out = infer_pvvep(&view, &input, &mut scratch).expect("infer_pvvep");
        let single_de = score_single_mutant_delta_e(&out, &aa_u8);

        // Verify bit-exact dual-graph parity against Python `build_dual_graph_numpy`
        let ref_nbr = read_bin_i32(&ref_dir.join(format!("{r_name}_nbr_idx.bin")));
        let ref_mask =
            std::fs::read(ref_dir.join(format!("{r_name}_edge_mask.bin"))).expect("mask");
        let ref_rev = read_bin_i16(&ref_dir.join(format!("{r_name}_rev_edge_slot.bin")));
        let rust_nbr: Vec<i32> = out.graph.nbr_idx.iter().map(|&x| x.cast_signed()).collect();
        let rust_mask: Vec<u8> = out.graph.edge_mask.iter().map(|&m| u8::from(m)).collect();
        let k = out.k_neighbors;
        assert_eq!(rust_mask, ref_mask, "{r_name}: edge_mask graph mismatch");

        let ref_h = read_bin_f32(&ref_dir.join(format!("{r_name}_h_i.bin")));
        let ref_j = read_bin_f32(&ref_dir.join(format!("{r_name}_J_ij.bin")));
        let ref_ind = read_bin_f32(&ref_dir.join(format!("{r_name}_indel.bin")));
        let ref_sde = read_bin_f32(&ref_dir.join(format!("{r_name}_single_de.bin")));

        // Verify exact neighbor-set equality per residue & slot-aligned J_ij(i, j) parity
        // (exact (a-b)^2 Euclidean distance may differ by 1 ULP on nearly equidistant ties vs
        // NumPy's ||a||^2 + ||b||^2 - 2 a·b expansion, swapping two adjacent slots in the same set).
        let mut slot_swaps = 0usize;
        let mut dj = 0.0_f32;
        for i in 0..l {
            let row_base = i * k;
            let mut rust_set: Vec<i32> = (0..k)
                .filter(|&s| rust_mask[row_base + s] != 0)
                .map(|s| rust_nbr[row_base + s])
                .collect();
            let mut ref_set: Vec<i32> = (0..k)
                .filter(|&s| ref_mask[row_base + s] != 0)
                .map(|s| ref_nbr[row_base + s])
                .collect();
            rust_set.sort_unstable();
            ref_set.sort_unstable();
            assert_eq!(rust_set, ref_set, "{r_name}: row {i} neighbor set mismatch");

            for s in 0..k {
                let g_e = row_base + s;
                if rust_mask[g_e] == 0 {
                    assert!(
                        out.j_ij[g_e * 400..(g_e + 1) * 400]
                            .iter()
                            .all(|&v| v == 0.0_f32)
                    );
                    continue;
                }
                let j_dst = rust_nbr[g_e];
                let ref_s = (0..k)
                    .find(|&rs| ref_mask[row_base + rs] != 0 && ref_nbr[row_base + rs] == j_dst)
                    .expect("destination present in ref row");
                if ref_s == s {
                    assert_eq!(
                        out.graph.rev_edge_slot[g_e] >= 0,
                        ref_rev[g_e] >= 0,
                        "{r_name}: reciprocal flag mismatch at ({i}, {s})"
                    );
                } else {
                    slot_swaps += 1;
                }
                let ref_e = row_base + ref_s;
                dj = dj.max(max_abs_diff_f32(
                    &out.j_ij[g_e * 400..(g_e + 1) * 400],
                    &ref_j[ref_e * 400..(ref_e + 1) * 400],
                ));
            }
        }

        let rust_h: Vec<f32> = out.h_i.iter().flat_map(|r| r.iter().copied()).collect();
        let rust_ind: Vec<f32> = out
            .indel_logits
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rust_sde: Vec<f32> = single_de.iter().flat_map(|r| r.iter().copied()).collect();

        let dh = max_abs_diff_f32(&rust_h, &ref_h);
        let dind = max_abs_diff_f32(&rust_ind, &ref_ind);
        let dsde = max_abs_diff_f32(&rust_sde, &ref_sde);

        let rmeta = &meta["regimes"][r_name];
        let muts: Vec<(usize, u8)> = rmeta["multi_mutations"]
            .as_array()
            .expect("multi_mutations")
            .iter()
            .map(|pair| {
                (
                    pair[0].as_u64().expect("p") as usize,
                    pair[1].as_u64().expect("a") as u8,
                )
            })
            .collect();
        let rust_mde = score_multi_mutant_delta_e(&out, &aa_u8, &single_de, &muts);
        let np_mde = rmeta["numpy_multi_delta_e"].as_f64().expect("np_mde");
        let gold_mde = rmeta["golden_multi_delta_e"].as_f64().expect("gold_mde");
        let dmde_np = (rust_mde - np_mde).abs();
        let dmde_gold = (rust_mde - gold_mde).abs();

        // Also check golden JSON first-3 slices directly
        let mut dh_gold = 0.0_f64;
        for q in 0..3 {
            for a in 0..20 {
                let gv = rmeta["golden_h_i_first3"][q][a].as_f64().expect("gh");
                dh_gold = dh_gold.max((f64::from(out.h_i[q][a]) - gv).abs());
            }
        }

        println!(
            "PARITY {r_name}: slot_swaps={slot_swaps} max|Δh|={dh:.3e} (gold3={dh_gold:.3e}) max|ΔJ|={dj:.3e} max|Δindel|={dind:.3e} max|ΔdE1|={dsde:.3e} |ΔdEM_np|={dmde_np:.3e} |ΔdEM_gold|={dmde_gold:.3e}"
        );
        assert!(dh < tol, "{r_name}: h_i max|Δ|={dh} >= {tol}");
        assert!(dj < tol, "{r_name}: J_ij max|Δ|={dj} >= {tol}");
        assert!(dind < tol, "{r_name}: indel max|Δ|={dind} >= {tol}");
        assert!(dsde < tol, "{r_name}: single_de max|Δ|={dsde} >= {tol}");
        assert!(dmde_np < f64::from(tol), "{r_name}: multi_de_np={dmde_np}");
        assert!(
            dmde_gold < f64::from(tol),
            "{r_name}: multi_de_gold={dmde_gold}"
        );
    }

    run_l256_latency_bench(&view);
}

fn run_pvvep02_l256_latency_bench(view: &Pvvep02WeightsView<'_>) {
    let l = 256usize;
    let mut coords = vec![0.0_f32; l * 12];
    for i in 0..l {
        let t = i as f32 * 0.55;
        let base = i * 12;
        coords[base] = t.cos() * 2.3;
        coords[base + 1] = t.sin() * 2.3;
        coords[base + 2] = i as f32 * 1.5;
        coords[base + 3] = t.cos() * 2.3 + 1.45;
        coords[base + 4] = t.sin() * 2.3;
        coords[base + 5] = i as f32 * 1.5 + 0.1;
        coords[base + 6] = t.cos() * 2.3 + 2.1;
        coords[base + 7] = t.sin() * 2.3 + 1.2;
        coords[base + 8] = i as f32 * 1.5 + 0.7;
        coords[base + 9] = t.cos() * 2.3 + 2.1;
        coords[base + 10] = t.sin() * 2.3 + 2.4;
        coords[base + 11] = i as f32 * 1.5 + 0.7;
    }
    let coord_mask = vec![true; l];
    let dssp_3di_u8 = vec![(1u8) | (5u8 << 2); l];
    let hse = vec![0.5_f32; l * 2];
    let plddt = vec![88.0_f32; l];
    let mut shell0 = vec![0u8; l * 20];
    for i in 0..l {
        shell0[i * 20 + (i % 20)] = 255;
    }
    let scalars = vec![0.4_f32; l * 4];
    let has_msa_col = vec![true; l];
    let wt_aa: Vec<u8> = (0..l).map(|i| u8::try_from(i % 20).unwrap_or(0)).collect();

    let input = PvvepProteinInput {
        seq_len: l,
        crop_start: 0,
        orig_len: l,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &coord_mask,
            dssp_3di_u8: Some(&dssp_3di_u8),
            hse_up_down: Some(&hse),
            plddt: Some(&plddt),
            modality: PvvepStructureModality::AlphaFold,
            resolution_hundredths: 0,
        }),
        phylo_msa: Some(PvvepPhyloMsaInput {
            shell_profiles_u8: [Some(&shell0), None, None],
            shell_log1p_neff: [4.2, 0.0, 0.0],
            tier_neff: 64.0,
            tier_scalars: Some(&scalars),
            has_msa_col: &has_msa_col,
            apc_mi: None,
        }),
        regime_override: None,
    };

    let mut scratch = Pvvep02Scratch::new();
    // Warmup
    let _ = run_pvvep02_struct3d_forward(view, &input, None, &mut scratch).expect("s3d warmup");
    let _ = run_pvvep02_evo_forward(view, &input, None, &mut scratch).expect("evo warmup");

    let iters = 3usize;
    let t_s3d = Instant::now();
    for _ in 0..iters {
        let out = run_pvvep02_struct3d_forward(view, &input, None, &mut scratch).expect("s3d");
        let _ = score_pvvep02_tower_single_delta_e(&out, &wt_aa);
    }
    let s3d_ms = t_s3d.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let t_evo = Instant::now();
    for _ in 0..iters {
        let out = run_pvvep02_evo_forward(view, &input, None, &mut scratch).expect("evo");
        let _ = score_pvvep02_tower_single_delta_e(&out, &wt_aa);
    }
    let evo_ms = t_evo.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    println!(
        "BENCH PVVEP02 L=256 (s3d_k={}, evo_k={}): Struct3d={s3d_ms:.2} ms, Evo={evo_ms:.2} ms, Dual={:.2} ms",
        view.config().num_members_3d(),
        view.config().num_members_evo(),
        s3d_ms + evo_ms
    );
}

fn compare_tower_j_ij_by_nbr(
    label: &str,
    out: &Pvvep02TowerOutput,
    ref_nbr: &[i32],
    ref_mask: &[bool],
    ref_rev: &[i16],
    ref_j: &[f32],
) -> (f32, usize) {
    let seq_len = out.seq_len;
    let k = out.k_neighbors;
    let mut dj = 0.0_f32;
    let mut slot_swaps = 0usize;
    for i in 0..seq_len {
        let row_base = i * k;
        for s in 0..k {
            let g_e = row_base + s;
            let r_m = out.graph.edge_mask[g_e];
            assert_eq!(
                r_m, ref_mask[g_e],
                "{label}: edge_mask mismatch at ({i}, {s})"
            );
            if !r_m {
                continue;
            }
            let r_nbr = out.graph.nbr_idx[g_e].cast_signed();
            let ref_s = if ref_nbr[g_e] == r_nbr {
                s
            } else {
                (0..k)
                    .find(|&t| ref_mask[row_base + t] && ref_nbr[row_base + t] == r_nbr)
                    .unwrap_or_else(|| {
                        panic!("{label}: neighbor {r_nbr} at ({i},{s}) not found in ref row")
                    })
            };
            if ref_s != s {
                slot_swaps += 1;
            }
            let r_recip = out.graph.rev_edge_slot[g_e] >= 0;
            let ref_recip = ref_rev[row_base + ref_s] >= 0;
            assert_eq!(r_recip, ref_recip, "{label}: recip mismatch at ({i}, {s})");
            let ref_e = row_base + ref_s;
            dj = dj.max(max_abs_diff_f32(
                &out.j_ij[g_e * 400..(g_e + 1) * 400],
                &ref_j[ref_e * 400..(ref_e + 1) * 400],
            ));
        }
    }
    (dj, slot_swaps)
}

#[test]
#[ignore = "Requires PVAULT_PVVEP02_MODEL and PVAULT_PVVEP02_PARITY_DIR env vars"]
fn pvvep02_real_model_golden_parity_and_l256_bench() {
    let model_path =
        std::env::var("PVAULT_PVVEP02_MODEL").expect("set PVAULT_PVVEP02_MODEL env var");
    let parity_dir_str =
        std::env::var("PVAULT_PVVEP02_PARITY_DIR").expect("set PVAULT_PVVEP02_PARITY_DIR env var");
    let parity_dir = Path::new(&parity_dir_str);

    let raw_bytes = std::fs::read(&model_path).expect("read PVVEP02 model file");
    let aligned = AlignedPvvepBuf::from_slice(&raw_bytes);

    let t_val = Instant::now();
    let proof = validate_pvvep02_bytes(aligned.as_bytes()).expect("PVVEP02 validates");
    let val_ms = t_val.elapsed().as_secs_f64() * 1000.0;
    assert!(matches!(
        validate_pvvep_any_bytes(aligned.as_bytes()).expect("any validates PVVEP02"),
        PvvepAnyWeightsProof::V2(_)
    ));

    let t_view = Instant::now();
    let view = Pvvep02WeightsView::from_validated_bytes(aligned.as_bytes(), proof)
        .expect("O(1) PVVEP02 view succeeds");
    let view_us = t_view.elapsed().as_secs_f64() * 1_000_000.0;
    println!(
        "VALIDATED PVVEP02 {}: {} B (s3d_k={}, evo_k={}, flags={:#x}) in {val_ms:.2} ms; O(1) view in {view_us:.2} µs",
        model_path,
        raw_bytes.len(),
        view.num_members_3d(),
        view.num_members_evo(),
        view.config().flags,
    );

    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(parity_dir.join("manifest.json")).expect("read manifest.json"),
    )
    .expect("parse manifest.json");
    let cases = manifest["cases"].as_array().expect("manifest.cases");
    let mut scratch = Pvvep02Scratch::new();
    let tol = 1.0e-4_f32;

    for case in cases {
        let case_name = case["case_dir"].as_str().expect("case_dir");
        let cdir = parity_dir.join(case_name);
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cdir.join("meta.json")).expect("read meta.json"),
        )
        .expect("parse meta.json");

        let seq_len = meta["seq_len"].as_u64().expect("seq_len") as usize;
        let partner_len = meta["partner_len"].as_u64().expect("partner_len") as usize;
        let modality =
            PvvepStructureModality::from_u8(meta["modality"].as_u64().expect("mod") as u8)
                .expect("valid modality");
        let resolution_hundredths = meta["resolution_hundredths"].as_u64().expect("res") as u16;
        let tier_neff = meta["tier_neff"].as_f64().expect("tier_neff") as f32;
        let shell_log1p_arr = meta["shell_log1p_neff"].as_array().expect("shell_log1p");
        let shell_log1p_neff = [
            shell_log1p_arr[0].as_f64().expect("s0") as f32,
            shell_log1p_arr[1].as_f64().expect("s1") as f32,
            shell_log1p_arr[2].as_f64().expect("s2") as f32,
        ];

        let aa_u8 = std::fs::read(cdir.join("aa_u8.bin")).expect("aa_u8");
        let coords = read_bin_f32(&cdir.join("coord_n_ca_c_o.bin"));
        let cmask: Vec<bool> = std::fs::read(cdir.join("coord_mask_u8.bin"))
            .expect("cmask")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let dssp_3di = std::fs::read(cdir.join("dssp_3di_u8.bin")).expect("dssp_3di");
        let hse = read_bin_f32(&cdir.join("hse_up_down_f32.bin"));
        let coord_qual = read_bin_f32(&cdir.join("coord_qual_f32.bin"));
        let cofactor_mask = read_bin_u16(&cdir.join("cofactor_class_mask_u16.bin"));
        let cofactor_geom_f16: Vec<u16> = read_bin_f32(&cdir.join("cofactor_geom_f32.bin"))
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let closure_3d_f16: Vec<u16> = read_bin_f32(&cdir.join("closure_3d_f32.bin"))
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let indel_ss_class = std::fs::read(cdir.join("indel_ss_class_u8.bin")).expect("indel_ss");
        let partner_coords = if partner_len > 0 {
            read_bin_f32(&cdir.join("partner_coord_n_ca_c_o.bin"))
        } else {
            Vec::new()
        };
        let partner_meta = if partner_len > 0 {
            read_bin_u32(&cdir.join("partner_meta_u32.bin"))
        } else {
            Vec::new()
        };
        let partner_cmask_u8 = vec![1u8; partner_len];

        let shell0 = cdir
            .join("shell_0_u8.bin")
            .exists()
            .then(|| std::fs::read(cdir.join("shell_0_u8.bin")).expect("shell0"));
        let shell1 = cdir
            .join("shell_1_u8.bin")
            .exists()
            .then(|| std::fs::read(cdir.join("shell_1_u8.bin")).expect("shell1"));
        let shell2 = cdir
            .join("shell_2_u8.bin")
            .exists()
            .then(|| std::fs::read(cdir.join("shell_2_u8.bin")).expect("shell2"));
        let tier_scalars = read_bin_f32(&cdir.join("tier_scalars_f32.bin"));
        let has_msa_col: Vec<bool> = std::fs::read(cdir.join("has_msa_col_u8.bin"))
            .expect("has_msa_col")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let clade_jump = std::fs::read(cdir.join("evo_clade_jump_u8.bin")).expect("clade_jump");
        let clade_depth = std::fs::read(cdir.join("evo_clade_depth_u8.bin")).expect("clade_depth");
        let gemme_epi_f16 = cdir
            .join("evo_gemme_epi_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("evo_gemme_epi_f16.bin")));
        let gemme_ind_f16 = cdir
            .join("evo_gemme_ind_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("evo_gemme_ind_f16.bin")));
        let apc_row_offsets = read_bin_u32(&cdir.join("apc_row_offsets_u32.bin"));
        let apc_edge_dst = read_bin_u16(&cdir.join("apc_edge_dst_u16.bin"));
        let apc_edge_val = read_bin_f32(&cdir.join("apc_edge_val_f32.bin"));

        let input = PvvepProteinInput {
            seq_len,
            crop_start: 0,
            orig_len: seq_len,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coords,
                coord_mask: &cmask,
                dssp_3di_u8: Some(&dssp_3di),
                hse_up_down: Some(&hse),
                plddt: Some(&coord_qual),
                modality,
                resolution_hundredths,
            }),
            phylo_msa: Some(PvvepPhyloMsaInput {
                shell_profiles_u8: [shell0.as_deref(), shell1.as_deref(), shell2.as_deref()],
                shell_log1p_neff,
                tier_neff,
                tier_scalars: Some(&tier_scalars),
                has_msa_col: &has_msa_col,
                apc_mi: Some(PvvepApcMiCsr {
                    row_offsets: &apc_row_offsets,
                    base_offset: 0,
                    edge_dst: &apc_edge_dst,
                    edge_val: &apc_edge_val,
                    is_window_local: false,
                }),
            }),
            regime_override: None,
        };
        let s3d_extra = Pvvep02Struct3dExtra {
            cofactor_class_mask_u16: Some(&cofactor_mask),
            cofactor_geom_f16: Some(&cofactor_geom_f16),
            closure_3d_f16: Some(&closure_3d_f16),
            indel_ss_class_u8: Some(&indel_ss_class),
            partners: (partner_len > 0).then_some(Pvvep02PartnerInput {
                coords_n_ca_c_o_f32: &partner_coords,
                coord_mask_u8: &partner_cmask_u8,
                partner_meta_u32: &partner_meta,
            }),
        };
        let evo_extra = Pvvep02EvoCladeExtra {
            evo_clade_jump_u8: Some(&clade_jump),
            evo_clade_depth_u8: Some(&clade_depth),
            gemme_epi_wtfree_f16: gemme_epi_f16.as_deref(),
            gemme_ind_wtfree_f16: gemme_ind_f16.as_deref(),
            prod_gemme_delta_e: None,
        };

        // 1. Struct3dTowerV2 exact parity
        let s3d_out = run_pvvep02_struct3d_forward(&view, &input, Some(&s3d_extra), &mut scratch)
            .expect("s3d forward");
        let s3d_de = score_pvvep02_tower_single_delta_e(&s3d_out, &aa_u8);
        let s3d_sigma = compute_pvvep02_tower_rms_scale(
            &s3d_out,
            &aa_u8,
            view.config().fusion.rms_eps,
            view.config().fusion.rms_min_scale,
            None,
        );

        let ref_s3d_h = read_bin_f32(&cdir.join("s3d_h_i_f32.bin"));
        let ref_s3d_j = read_bin_f32(&cdir.join("s3d_J_ij_f32.bin"));
        let ref_s3d_hmm = read_bin_f32(&cdir.join("s3d_indel_hmm_f32.bin"));
        let ref_s3d_ins = read_bin_f32(&cdir.join("s3d_ins_aa_f32.bin"));
        let ref_s3d_de = read_bin_f32(&cdir.join("s3d_single_de_f32.bin"));
        let ref_s3d_nbr_all = read_bin_i32(&cdir.join("s3d_nbr_idx_i32.bin"));
        let ref_s3d_em_all: Vec<bool> = std::fs::read(cdir.join("s3d_edge_mask_u8.bin"))
            .expect("s3d_em")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let ref_s3d_rev_all = read_bin_i16(&cdir.join("s3d_rev_edge_slot_i16.bin"));
        let k_q = s3d_out.k_neighbors;
        let k_tot = view.config().struct3d.expect("s3d cfg").total_k_neighbors();
        let mut ref_s3d_nbr_q = Vec::with_capacity(seq_len * k_q);
        let mut ref_s3d_em_q = Vec::with_capacity(seq_len * k_q);
        let mut ref_s3d_rev_q = Vec::with_capacity(seq_len * k_q);
        for i in 0..seq_len {
            ref_s3d_nbr_q.extend_from_slice(&ref_s3d_nbr_all[i * k_tot..i * k_tot + k_q]);
            ref_s3d_em_q.extend_from_slice(&ref_s3d_em_all[i * k_tot..i * k_tot + k_q]);
            ref_s3d_rev_q.extend_from_slice(&ref_s3d_rev_all[i * k_tot..i * k_tot + k_q]);
        }
        let rust_s3d_h: Vec<f32> = s3d_out.h_i.iter().flat_map(|r| r.iter().copied()).collect();
        let rust_s3d_hmm: Vec<f32> = s3d_out
            .indel_hmm_logits
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rust_s3d_ins: Vec<f32> = s3d_out
            .ins_aa_logits
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rust_s3d_de: Vec<f32> = s3d_de.iter().flat_map(|r| r.iter().copied()).collect();

        let dh3 = max_abs_diff_f32(&rust_s3d_h, &ref_s3d_h);
        let (dj3, swaps3) = compare_tower_j_ij_by_nbr(
            &format!("{case_name}:s3d"),
            &s3d_out,
            &ref_s3d_nbr_q,
            &ref_s3d_em_q,
            &ref_s3d_rev_q,
            &ref_s3d_j,
        );
        let dhmm3 = max_abs_diff_f32(&rust_s3d_hmm, &ref_s3d_hmm);
        let dins3 = max_abs_diff_f32(&rust_s3d_ins, &ref_s3d_ins);
        let dde3 = max_abs_diff_f32(&rust_s3d_de, &ref_s3d_de);
        let dsig3 = (s3d_sigma - meta["sigma_3d_pt"].as_f64().expect("sig3") as f32).abs();

        // 2. EvoTowerV2 exact parity
        let evo_out = run_pvvep02_evo_forward(&view, &input, Some(&evo_extra), &mut scratch)
            .expect("evo forward");
        let evo_de = score_pvvep02_tower_single_delta_e(&evo_out, &aa_u8);
        let evo_sigma = compute_pvvep02_tower_rms_scale(
            &evo_out,
            &aa_u8,
            view.config().fusion.rms_eps,
            view.config().fusion.rms_min_scale,
            None,
        );

        let ref_evo_h = read_bin_f32(&cdir.join("evo_h_i_f32.bin"));
        let ref_evo_j = read_bin_f32(&cdir.join("evo_J_ij_f32.bin"));
        let ref_evo_hmm = read_bin_f32(&cdir.join("evo_indel_hmm_f32.bin"));
        let ref_evo_ins = read_bin_f32(&cdir.join("evo_ins_aa_f32.bin"));
        let ref_evo_de = read_bin_f32(&cdir.join("evo_single_de_f32.bin"));
        let ref_evo_nbr = read_bin_i32(&cdir.join("evo_nbr_idx_i32.bin"));
        let ref_evo_em: Vec<bool> = std::fs::read(cdir.join("evo_edge_mask_u8.bin"))
            .expect("evo_em")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let ref_evo_rev = read_bin_i16(&cdir.join("evo_rev_edge_slot_i16.bin"));

        let rust_evo_h: Vec<f32> = evo_out.h_i.iter().flat_map(|r| r.iter().copied()).collect();
        let rust_evo_hmm: Vec<f32> = evo_out
            .indel_hmm_logits
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rust_evo_ins: Vec<f32> = evo_out
            .ins_aa_logits
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rust_evo_de: Vec<f32> = evo_de.iter().flat_map(|r| r.iter().copied()).collect();

        let dhe = max_abs_diff_f32(&rust_evo_h, &ref_evo_h);
        let (dje, swapse) = compare_tower_j_ij_by_nbr(
            &format!("{case_name}:evo"),
            &evo_out,
            &ref_evo_nbr,
            &ref_evo_em,
            &ref_evo_rev,
            &ref_evo_j,
        );
        let dhmme = max_abs_diff_f32(&rust_evo_hmm, &ref_evo_hmm);
        let dinse = max_abs_diff_f32(&rust_evo_ins, &ref_evo_ins);
        let ddee = max_abs_diff_f32(&rust_evo_de, &ref_evo_de);
        let dsige = (evo_sigma - meta["sigma_evo_pt"].as_f64().expect("sige") as f32).abs();

        // 3. PerResidueConvex + Global (+ optional v2.1 C3dGatedAdditive) Late Fusion & Double Mutants exact parity
        let convex_cfg = Pvvep02FusionConfig {
            fusion_mode: Pvvep02FusionMode::PerResidueConvex,
            ..view.config().fusion
        };
        let fused_convex = fuse_pvvep02_towers(
            Some(s3d_out.clone()),
            Some(evo_out.clone()),
            &aa_u8,
            &input,
            convex_cfg,
        )
        .expect("convex fusion");
        let ref_alpha = read_bin_f32(&cdir.join("fusion_alpha_3d_f32.bin"));
        let ref_beta = read_bin_f32(&cdir.join("fusion_beta_evo_f32.bin"));
        let dalpha = max_abs_diff_f32(&fused_convex.alpha_3d, &ref_alpha);
        let dbeta = max_abs_diff_f32(&fused_convex.beta_evo, &ref_beta);
        let convex_de = score_pvvep02_single_mutant(&fused_convex, &aa_u8);
        let rust_convex_de: Vec<f32> = convex_de.iter().flat_map(|r| r.iter().copied()).collect();
        let ref_convex_de = read_bin_f32(&cdir.join("fused_convex_single_de_f32.bin"));
        let dconv = max_abs_diff_f32(&rust_convex_de, &ref_convex_de);

        let global_cfg = Pvvep02FusionConfig {
            fusion_mode: Pvvep02FusionMode::Global,
            ..view.config().fusion
        };
        let fused_global = fuse_pvvep02_towers(
            Some(s3d_out.clone()),
            Some(evo_out.clone()),
            &aa_u8,
            &input,
            global_cfg,
        )
        .expect("global fusion");
        let global_de = score_pvvep02_single_mutant(&fused_global, &aa_u8);
        let rust_global_de: Vec<f32> = global_de.iter().flat_map(|r| r.iter().copied()).collect();
        let ref_global_de = read_bin_f32(&cdir.join("fused_global_single_de_f32.bin"));
        let dglob = max_abs_diff_f32(&rust_global_de, &ref_global_de);

        let mut dm2_glob = 0.0_f64;
        for dm in meta["double_mutants"].as_array().expect("double_mutants") {
            let muts: Vec<(usize, u8)> = dm["mutations"]
                .as_array()
                .expect("muts")
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_u64().expect("p") as usize,
                        pair[1].as_u64().expect("a") as u8,
                    )
                })
                .collect();
            let got_g = score_pvvep02_multi_mutant(&fused_global, &aa_u8, &global_de, &muts);
            let ref_g = dm["fused_global_delta_e"].as_f64().expect("ref_g");
            dm2_glob = dm2_glob.max((got_g - ref_g).abs());
        }

        let mut dc3d_summary = String::new();
        if cdir.join("fused_c3d_single_de_f32.bin").exists() {
            let c3d_cfg = Pvvep02FusionConfig {
                fusion_mode: Pvvep02FusionMode::C3dGatedAdditive,
                fusion_cons_lambda: 0.0,
                ..view.config().fusion
            };
            let fused_c3d = fuse_pvvep02_towers(
                Some(s3d_out.clone()),
                Some(evo_out.clone()),
                &aa_u8,
                &input,
                c3d_cfg,
            )
            .expect("c3d_gated_additive fusion");
            let ref_c3d_alpha = read_bin_f32(&cdir.join("fused_c3d_alpha_3d_f32.bin"));
            let ref_c3d_beta = read_bin_f32(&cdir.join("fused_c3d_beta_evo_f32.bin"));
            let ref_c3d_de = read_bin_f32(&cdir.join("fused_c3d_single_de_f32.bin"));
            let c3d_de = score_pvvep02_single_mutant(&fused_c3d, &aa_u8);
            let rust_c3d_de: Vec<f32> = c3d_de.iter().flat_map(|r| r.iter().copied()).collect();
            let da_c3d = max_abs_diff_f32(&fused_c3d.alpha_3d, &ref_c3d_alpha);
            let db_c3d = max_abs_diff_f32(&fused_c3d.beta_evo, &ref_c3d_beta);
            let dde_c3d = max_abs_diff_f32(&rust_c3d_de, &ref_c3d_de);
            let dsig3_c3d = (fused_c3d.sigma_3d.expect("c3d sig3")
                - meta["sigma_3d_c3d_pt"].as_f64().expect("sig3_c3d") as f32)
                .abs();
            let dsige_c3d = (fused_c3d.sigma_evo.expect("c3d sige")
                - meta["sigma_evo_c3d_pt"].as_f64().expect("sige_c3d") as f32)
                .abs();
            let mut dm2_c3d = 0.0_f64;
            for dm in meta["double_mutants"].as_array().expect("double_mutants") {
                if let Some(ref_c) = dm["fused_c3d_delta_e"].as_f64() {
                    let muts: Vec<(usize, u8)> = dm["mutations"]
                        .as_array()
                        .expect("muts")
                        .iter()
                        .map(|pair| {
                            (
                                pair[0].as_u64().expect("p") as usize,
                                pair[1].as_u64().expect("a") as u8,
                            )
                        })
                        .collect();
                    let got_c = score_pvvep02_multi_mutant(&fused_c3d, &aa_u8, &c3d_de, &muts);
                    dm2_c3d = dm2_c3d.max((got_c - ref_c).abs());
                }
            }
            dc3d_summary = format!(
                " | C3D_ADD(Δσ3={dsig3_c3d:.3e} Δσe={dsige_c3d:.3e} Δα={da_c3d:.3e} Δβ={db_c3d:.3e} ΔdE1={dde_c3d:.3e} Δm2={dm2_c3d:.3e})"
            );
            assert!(dsig3_c3d < tol, "{case_name}: c3d sigma_3d {dsig3_c3d}");
            assert!(dsige_c3d < tol, "{case_name}: c3d sigma_evo {dsige_c3d}");
            assert!(da_c3d < tol, "{case_name}: c3d alpha {da_c3d}");
            assert!(db_c3d < tol, "{case_name}: c3d beta {db_c3d}");
            assert!(dde_c3d < tol, "{case_name}: c3d single_de {dde_c3d}");
            assert!(
                dm2_c3d < f64::from(tol),
                "{case_name}: c3d double_mutant {dm2_c3d}"
            );
        }
        if cdir.join("fused_c3d_cons_single_de_f32.bin").exists() {
            let cons_lam = meta["fusion_cons_lambda"].as_f64().unwrap_or(0.5) as f32;
            let c3d_cons_cfg = Pvvep02FusionConfig {
                fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
                fusion_cons_lambda: cons_lam,
                fusion_gemme_alpha: 0.0,
                ..view.config().fusion
            };
            let fused_cons = fuse_pvvep02_towers(
                Some(s3d_out.clone()),
                Some(evo_out.clone()),
                &aa_u8,
                &input,
                c3d_cons_cfg,
            )
            .expect("c3d_gated_additive_cons fusion");
            let ref_alpha = read_bin_f32(&cdir.join("fused_c3d_cons_alpha_3d_f32.bin"));
            let ref_beta = read_bin_f32(&cdir.join("fused_c3d_cons_beta_evo_f32.bin"));
            let ref_de = read_bin_f32(&cdir.join("fused_c3d_cons_single_de_f32.bin"));
            let cons_de = score_pvvep02_single_mutant(&fused_cons, &aa_u8);
            let rust_cons_de: Vec<f32> = cons_de.iter().flat_map(|r| r.iter().copied()).collect();
            let da = max_abs_diff_f32(&fused_cons.alpha_3d, &ref_alpha);
            let db = max_abs_diff_f32(&fused_cons.beta_evo, &ref_beta);
            let dde = max_abs_diff_f32(&rust_cons_de, &ref_de);
            assert!(da < tol, "{case_name}: c3d_cons alpha {da}");
            assert!(db < tol, "{case_name}: c3d_cons beta {db}");
            assert!(dde < tol, "{case_name}: c3d_cons single_de {dde}");
        }
        if cdir.join("prod_gemme_delta_e_f32.bin").exists() {
            let prod_gemme = read_bin_f32(&cdir.join("prod_gemme_delta_e_f32.bin"));
            let alpha = meta["fusion_gemme_alpha"]
                .as_f64()
                .unwrap_or(f64::from(view.config().fusion.fusion_gemme_alpha))
                as f32;
            let cons_lam = meta["fusion_cons_lambda"]
                .as_f64()
                .unwrap_or(f64::from(view.config().fusion.fusion_cons_lambda))
                as f32;
            let gemme_cfg = Pvvep02FusionConfig {
                fusion_mode: Pvvep02FusionMode::C3dGatedAdditiveCons,
                fusion_cons_lambda: cons_lam,
                fusion_gemme_alpha: alpha,
                ..view.config().fusion
            };

            let fused_dual_g = fuse_pvvep02_towers_with_gemme(
                Some(s3d_out),
                Some(evo_out.clone()),
                &aa_u8,
                &input,
                gemme_cfg,
                Some(&prod_gemme),
            )
            .expect("v3.1 dual gemme fusion");
            let dual_g_de = score_pvvep02_single_mutant(&fused_dual_g, &aa_u8);
            let rust_dual_g_de: Vec<f32> =
                dual_g_de.iter().flat_map(|r| r.iter().copied()).collect();
            let ref_dual_g_de = read_bin_f32(&cdir.join("fused_v31_dual_single_de_f32.bin"));
            let dde_dual_g = max_abs_diff_f32(&rust_dual_g_de, &ref_dual_g_de);
            let blend_dual = fused_dual_g.gemme_blend.as_ref().expect("dual gemme blend");
            let dsig_g = (blend_dual.sigma_gemme
                - meta["sigma_gemme_ref"].as_f64().expect("sigma_gemme_ref") as f32)
                .abs();
            let dsig_eff = (blend_dual.sigma_evo_eff
                - meta["sigma_evo_eff_ref"]
                    .as_f64()
                    .expect("sigma_evo_eff_ref") as f32)
                .abs();

            let fused_msa_g = fuse_pvvep02_towers_with_gemme(
                None,
                Some(evo_out),
                &aa_u8,
                &input,
                gemme_cfg,
                Some(&prod_gemme),
            )
            .expect("v3.1 msa_only gemme fusion");
            let msa_g_de = score_pvvep02_single_mutant(&fused_msa_g, &aa_u8);
            let rust_msa_g_de: Vec<f32> = msa_g_de.iter().flat_map(|r| r.iter().copied()).collect();
            let ref_msa_g_de = read_bin_f32(&cdir.join("fused_v31_msa_only_single_de_f32.bin"));
            let dde_msa_g = max_abs_diff_f32(&rust_msa_g_de, &ref_msa_g_de);

            let mut dm_dual_g = 0.0_f64;
            let mut dm_msa_g = 0.0_f64;
            for dm in meta["double_mutants"].as_array().expect("double_mutants") {
                let muts: Vec<(usize, u8)> = dm["mutations"]
                    .as_array()
                    .expect("muts")
                    .iter()
                    .map(|pair| {
                        (
                            pair[0].as_u64().expect("p") as usize,
                            pair[1].as_u64().expect("a") as u8,
                        )
                    })
                    .collect();
                if let Some(ref_d) = dm["fused_v31_dual_delta_e"].as_f64() {
                    let got_d =
                        score_pvvep02_multi_mutant(&fused_dual_g, &aa_u8, &dual_g_de, &muts);
                    dm_dual_g = dm_dual_g.max((got_d - ref_d).abs());
                }
                if let Some(ref_m) = dm["fused_v31_msa_only_delta_e"].as_f64() {
                    let got_m = score_pvvep02_multi_mutant(&fused_msa_g, &aa_u8, &msa_g_de, &muts);
                    dm_msa_g = dm_msa_g.max((got_m - ref_m).abs());
                }
            }

            println!(
                "PARITY PVVEP02 v3.1 GEMME {case_name} (alpha={alpha:.2}): Δσ_g={dsig_g:.3e} Δσ_eff={dsig_eff:.3e} ΔdE1_dual={dde_dual_g:.3e} ΔdE1_msa={dde_msa_g:.3e} Δm_dual={dm_dual_g:.3e} Δm_msa={dm_msa_g:.3e}"
            );
            assert!(dsig_g < tol, "{case_name}: v3.1 sigma_gemme {dsig_g}");
            assert!(dsig_eff < tol, "{case_name}: v3.1 sigma_evo_eff {dsig_eff}");
            assert!(
                dde_dual_g < tol,
                "{case_name}: v3.1 dual single_de {dde_dual_g}"
            );
            assert!(
                dde_msa_g < tol,
                "{case_name}: v3.1 msa_only single_de {dde_msa_g}"
            );
            assert!(
                dm_dual_g < f64::from(tol),
                "{case_name}: v3.1 dual multi_mutant {dm_dual_g}"
            );
            assert!(
                dm_msa_g < f64::from(tol),
                "{case_name}: v3.1 msa_only multi_mutant {dm_msa_g}"
            );
        }

        println!(
            "PARITY PVVEP02 {case_name}: S3D(swaps={swaps3} Δh={dh3:.3e} ΔJ={dj3:.3e} Δhmm={dhmm3:.3e} Δins={dins3:.3e} ΔdE1={dde3:.3e} Δσ={dsig3:.3e}) | EVO(swaps={swapse} Δh={dhe:.3e} ΔJ={dje:.3e} Δhmm={dhmme:.3e} Δins={dinse:.3e} ΔdE1={ddee:.3e} Δσ={dsige:.3e}) | FUSE(Δα={dalpha:.3e} Δβ={dbeta:.3e} Δconv={dconv:.3e} Δglob={dglob:.3e} Δm2_glob={dm2_glob:.3e}){dc3d_summary}"
        );

        assert!(dh3 < tol, "{case_name}: s3d h_i {dh3}");
        assert!(dj3 < tol, "{case_name}: s3d J_ij {dj3}");
        assert!(dhmm3 < tol, "{case_name}: s3d indel_hmm {dhmm3}");
        assert!(dins3 < tol, "{case_name}: s3d ins_aa {dins3}");
        assert!(dde3 < tol, "{case_name}: s3d single_de {dde3}");
        assert!(dsig3 < tol, "{case_name}: s3d sigma {dsig3}");
        assert!(dhe < tol, "{case_name}: evo h_i {dhe}");
        assert!(dje < tol, "{case_name}: evo J_ij {dje}");
        assert!(dhmme < tol, "{case_name}: evo indel_hmm {dhmme}");
        assert!(dinse < tol, "{case_name}: evo ins_aa {dinse}");
        assert!(ddee < tol, "{case_name}: evo single_de {ddee}");
        assert!(dsige < tol, "{case_name}: evo sigma {dsige}");
        assert!(dalpha < tol, "{case_name}: alpha {dalpha}");
        assert!(dbeta < tol, "{case_name}: beta {dbeta}");
        assert!(dconv < tol, "{case_name}: convex single_de {dconv}");
        assert!(dglob < tol, "{case_name}: global single_de {dglob}");
        assert!(
            dm2_glob < f64::from(tol),
            "{case_name}: global double_mutant {dm2_glob}"
        );
    }

    run_pvvep02_l256_latency_bench(&view);
}
