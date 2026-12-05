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
    AlignedPvvepBuf, PvvepApcMiCsr, PvvepModalityRegime, PvvepPhyloMsaInput, PvvepProteinInput,
    PvvepScratch, PvvepStruct3dInput, PvvepStructureModality, PvvepWeightsView, infer_pvvep,
    score_multi_mutant_delta_e, score_single_mutant_delta_e, validate_pvvep_bytes,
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
