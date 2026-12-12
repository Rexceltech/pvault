//! Env-gated golden numerical parity (`max |Δ| < 1e-4` for `PVVEP01`; `max |Δ| < 5e-5` for
//! `PVVEP07` Arm A & Arm B across `Struct3dTowerV3`, `EvoTowerV4` + Global Rank-8 Hopfield,
//! hierarchical 3-pillar late fusion, multi-mutant epistasis, and `S2` thermodynamic indels) plus
//! `L = 256` pure-Rust CPU latency benchmarks.
//!
//! Run `PVVEP01` parity in release mode with:
//! `PVAULT_PVVEP_MODEL=/path/to/model.pvvep PVAULT_PVVEP_PARITY_DIR=/path/to/ref cargo test --release -p pvault-core --test pvvep_golden_parity pvvep01 -- --ignored --nocapture`
//!
//! Run `PVVEP07` parity (Arm A or Arm B) in release mode with:
//! `PVAULT_PVVEP07_MODEL=/path/to/model_v5.pvvep PVAULT_PVVEP07_PARITY_DIR=/path/to/ref_v5 cargo test --release -p pvault-core --test pvvep_golden_parity pvvep07 -- --ignored --nocapture`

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
    AlignedPvvepBuf, NUM_PHYLO_SHELLS_V4, PVVEP07_HEADER_BYTES, Pvvep07DefaultIndelMode,
    Pvvep07EvoMsaInput, Pvvep07GaussDcaCsr, Pvvep07PartnerInput, Pvvep07ProteinInput,
    Pvvep07Scratch, Pvvep07Struct3dExtra, Pvvep07TowerOutput, Pvvep07WeightsView,
    PvvepAnyWeightsProof, PvvepApcMiCsr, PvvepError, PvvepModalityRegime, PvvepPhyloMsaInput,
    PvvepProteinInput, PvvepScratch, PvvepStruct3dInput, PvvepStructureModality, PvvepWeightsView,
    compute_pvvep07_header_crc32c, compute_pvvep07_tower_rms_scale, fuse_pvvep07_towers,
    infer_pvvep, run_pvvep07_evo_forward, run_pvvep07_struct3d_forward, score_multi_mutant_delta_e,
    score_pvvep07_indel_edit, score_pvvep07_indel_edit_with_mode, score_pvvep07_multi_mutant,
    score_pvvep07_single_mutant, score_pvvep07_tower_single_delta_e, score_single_mutant_delta_e,
    validate_pvvep_any_bytes, validate_pvvep_bytes, validate_pvvep07_bytes,
};
use pvault_core::epistasis::GaussDcaPairRecord;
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

fn read_bin_gauss_dca_pairs(path: &Path) -> Vec<GaussDcaPairRecord> {
    if !path.exists() {
        return Vec::new();
    }
    let bytes = std::fs::read(path).expect("read gauss_dca_pairs bin");
    if bytes.is_empty() {
        return Vec::new();
    }
    let rec_size = core::mem::size_of::<GaussDcaPairRecord>();
    assert_eq!(
        bytes.len() % rec_size,
        0,
        "gauss_dca_pairs byte size must be a multiple of {rec_size}"
    );
    let n = bytes.len() / rec_size;
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let chunk = &bytes[idx * rec_size..(idx + 1) * rec_size];
        let src = u16::from_le_bytes([chunk[0], chunk[1]]);
        let dst = u16::from_le_bytes([chunk[2], chunk[3]]);
        let scale_f16 = u16::from_le_bytes([chunk[4], chunk[5]]);
        let pad = u16::from_le_bytes([chunk[6], chunk[7]]);
        let mut j_i8 = [0i8; 400];
        for (dst_slot, &b) in j_i8.iter_mut().zip(chunk[8..408].iter()) {
            *dst_slot = b.cast_signed();
        }
        out.push(GaussDcaPairRecord {
            src,
            dst,
            scale_f16,
            pad,
            j_i8,
        });
    }
    out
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

fn compare_v5_tower_graph_and_j(
    label: &str,
    out: &Pvvep07TowerOutput,
    ref_nbr: &[i32],
    ref_mask: &[u8],
    ref_j: &[f32],
) -> (usize, f32) {
    let l = out.seq_len;
    let k = out.k_neighbors;
    let rust_nbr: Vec<i32> = out.graph.nbr_idx.iter().map(|&x| x.cast_signed()).collect();
    let rust_mask: Vec<u8> = out.graph.edge_mask.iter().map(|&m| u8::from(m)).collect();
    assert_eq!(rust_mask, ref_mask, "{label}: edge_mask mismatch");

    let mut swaps = 0usize;
    let mut dj = 0.0_f32;
    for i in 0..l {
        let row_base = i * k;
        let mut rset: Vec<i32> = (0..k)
            .filter(|&s| rust_mask[row_base + s] != 0)
            .map(|s| rust_nbr[row_base + s])
            .collect();
        let mut gset: Vec<i32> = (0..k)
            .filter(|&s| ref_mask[row_base + s] != 0)
            .map(|s| ref_nbr[row_base + s])
            .collect();
        rset.sort_unstable();
        gset.sort_unstable();
        assert_eq!(rset, gset, "{label}: row {i} neighbor set mismatch");
        for s in 0..k {
            let ge = row_base + s;
            if rust_mask[ge] == 0 {
                continue;
            }
            let dst = rust_nbr[ge];
            let rs = (0..k)
                .find(|&slot| ref_mask[row_base + slot] != 0 && ref_nbr[row_base + slot] == dst)
                .expect("dst in ref row");
            if rs != s {
                swaps += 1;
            }
            let re = row_base + rs;
            dj = dj.max(max_abs_diff_f32(
                &out.j_ij[ge * 400..(ge + 1) * 400],
                &ref_j[re * 400..(re + 1) * 400],
            ));
        }
    }
    (swaps, dj)
}

fn run_pvvep07_l256_latency_bench(view: &Pvvep07WeightsView<'_>) {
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

    let input = Pvvep07ProteinInput {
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
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell0), None, Some(&shell0), None, None],
            shell_log1p_neff: [4.2, 0.0, 3.5, 0.0, 0.0],
            tier_neff: 96.0,
            tier_scalars: Some(&scalars),
            has_msa_col: &has_msa_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: None,
    };

    let mut scratch = Pvvep07Scratch::new();
    for _ in 0..2 {
        let s3 = view
            .config()
            .has_struct3d()
            .then(|| run_pvvep07_struct3d_forward(view, &input, &mut scratch).expect("s3d warmup"));
        let ev = view.config().has_evo().then(|| {
            run_pvvep07_evo_forward(view, &input, Some(&wt_aa), &mut scratch).expect("evo warmup")
        });
        let f = fuse_pvvep07_towers(s3, ev, &wt_aa, &input, view.config().fusion).expect("fuse");
        let _ = score_pvvep07_single_mutant(&f);
    }
    let mut times_ms = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        let s3 = view
            .config()
            .has_struct3d()
            .then(|| run_pvvep07_struct3d_forward(view, &input, &mut scratch).expect("s3d bench"));
        let ev = view.config().has_evo().then(|| {
            run_pvvep07_evo_forward(view, &input, Some(&wt_aa), &mut scratch).expect("evo bench")
        });
        let f = fuse_pvvep07_towers(s3, ev, &wt_aa, &input, view.config().fusion).expect("fuse");
        let _ = score_pvvep07_single_mutant(&f);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(f64::total_cmp);
    println!(
        "BENCH PVVEP07 L=256 (arm_b={}): median={:.2} ms, min={:.2} ms, p95={:.2} ms",
        view.config().flags.evo_use_gauss_dca_skip(),
        times_ms[4],
        times_ms[0],
        times_ms[8]
    );
}

fn assert_pvvep07_reserved_bytes_fail_closed(raw_model: &[u8]) {
    // 1. Every reserved tail byte in [360..512) must fail closed even with recomputed header CRC.
    for byte_off in [360usize, 400, 464, PVVEP07_HEADER_BYTES - 1] {
        let mut patched = raw_model.to_vec();
        patched[byte_off] ^= 0x01;
        let hc = compute_pvvep07_header_crc32c(&patched[..PVVEP07_HEADER_BYTES]);
        patched[68..72].copy_from_slice(&hc.to_le_bytes());
        let buf = AlignedPvvepBuf::from_slice(&patched);
        assert!(
            matches!(
                validate_pvvep07_bytes(buf.as_bytes()),
                Err(PvvepError::NonZeroReservedBytes)
            ),
            "expected NonZeroReservedBytes for reserved offset {byte_off}"
        );
    }
    // 2. Non-zero evo_reserved_f32 [288..292) must also fail closed with recomputed header CRC.
    let mut patched_f32 = raw_model.to_vec();
    patched_f32[288..292].copy_from_slice(&1.0_f32.to_le_bytes());
    let hc = compute_pvvep07_header_crc32c(&patched_f32[..PVVEP07_HEADER_BYTES]);
    patched_f32[68..72].copy_from_slice(&hc.to_le_bytes());
    let buf_f32 = AlignedPvvepBuf::from_slice(&patched_f32);
    assert!(
        matches!(
            validate_pvvep07_bytes(buf_f32.as_bytes()),
            Err(PvvepError::NonZeroReservedBytes)
        ),
        "expected NonZeroReservedBytes for non-zero evo_reserved_f32 [288..292)"
    );
}

#[test]
#[ignore = "Requires PVAULT_PVVEP07_MODEL and PVAULT_PVVEP07_PARITY_DIR environment variables"]
fn pvvep07_real_model_golden_parity_and_l256_bench() {
    let model_path = std::env::var("PVAULT_PVVEP07_MODEL")
        .expect("set PVAULT_PVVEP07_MODEL to exported PVVEP07 .pvvep path");
    let ref_dir_str = std::env::var("PVAULT_PVVEP07_PARITY_DIR")
        .expect("set PVAULT_PVVEP07_PARITY_DIR to PVVEP07 parity reference dir");
    let ref_dir = Path::new(&ref_dir_str);

    let raw_model = std::fs::read(&model_path).expect("read PVVEP07 .pvvep");
    assert_pvvep07_reserved_bytes_fail_closed(&raw_model);
    let aligned = AlignedPvvepBuf::from_slice(&raw_model);
    let proof = validate_pvvep07_bytes(aligned.as_bytes()).expect("validate PVVEP07");
    assert!(matches!(
        validate_pvvep_any_bytes(aligned.as_bytes()).expect("unified V7"),
        PvvepAnyWeightsProof::V7(_)
    ));
    let view = Pvvep07WeightsView::from_validated_bytes(aligned.as_bytes(), proof)
        .expect("zero-copy PVVEP07 view");
    let cfg = view.config();
    println!(
        "Validated real PVVEP07: bytes={} s3d_members={} evo_members={} evo_edge_in={} evo_r={} arm_b={} hopfield_rank={} gamma0={}",
        raw_model.len(),
        view.num_members_3d(),
        view.num_members_evo(),
        cfg.evo.as_ref().map_or(0, |e| e.edge_in_dim),
        cfg.evo
            .as_ref()
            .map_or(0, |e| usize::from(e.j_low_rank.get())),
        cfg.flags.evo_use_gauss_dca_skip(),
        cfg.evo
            .as_ref()
            .map_or(0, |e| usize::from(e.hopfield_rank.get())),
        cfg.fusion.boltz_wt_gamma0,
    );

    let meta_str = std::fs::read_to_string(ref_dir.join("meta.json")).expect("read meta.json");
    let meta: serde_json::Value = serde_json::from_str(&meta_str).expect("parse meta.json");
    let cases = meta["cases"].as_array().expect("meta.cases array");
    let tol = 1.0e-5_f32;
    let mut scratch = Pvvep07Scratch::new();

    for case in cases {
        let case_name = case["name"].as_str().expect("case.name");
        let cdir = ref_dir.join(case_name);
        let l = case["seq_len"].as_u64().expect("seq_len") as usize;
        let modality = match case["modality"].as_u64().expect("modality") as u8 {
            1 => PvvepStructureModality::Experimental,
            2 => PvvepStructureModality::AlphaFold,
            _ => PvvepStructureModality::None,
        };
        let resolution_hundredths = case["resolution_hundredths"].as_u64().expect("res") as u16;
        let tier_neff = case["tier_neff"].as_f64().expect("tier_neff") as f32;
        let has_gauss_dca = case["has_gauss_dca"].as_bool().unwrap_or(false);
        let shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|s| {
            case["shell_log1p_neff"][s].as_f64().expect("shell_neff") as f32
        });
        let shell_present: [bool; NUM_PHYLO_SHELLS_V4] =
            core::array::from_fn(|s| case["shell_present"][s].as_bool().expect("shell_present"));

        let aa_u8 = std::fs::read(cdir.join("aa_u8.bin")).expect("aa_u8");
        let wt_ascii: Vec<u8> = aa_u8
            .iter()
            .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)])
            .collect();
        let coord_n_ca_c_o = read_bin_f32(&cdir.join("coord_n_ca_c_o.bin"));
        let coord_mask: Vec<bool> = std::fs::read(cdir.join("coord_mask_u8.bin"))
            .expect("coord_mask")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let coord_qual = read_bin_f32(&cdir.join("coord_qual_f32.bin"));
        let dssp_3di_u8 = std::fs::read(cdir.join("dssp_3di_u8.bin")).expect("dssp_3di_u8");
        let hse_up_down = read_bin_f32(&cdir.join("hse_up_down_f32.bin"));
        let cofactor_mask = read_bin_u16(&cdir.join("cofactor_class_mask_u16.bin"));
        let cofactor_geom = read_bin_u16(&cdir.join("cofactor_geom_f16.bin"));
        let closure_3d = read_bin_u16(&cdir.join("closure_3d_f16.bin"));
        let indel_ss = std::fs::read(cdir.join("indel_ss_class_u8.bin")).expect("indel_ss");
        let gnm_dynamics_f16 = cdir
            .join("gnm_dynamics_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("gnm_dynamics_f16.bin")));
        let phys_ddg_f16 = cdir
            .join("phys_ddg_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("phys_ddg_f16.bin")));
        let partner_coords = read_bin_f32(&cdir.join("partner_coords.bin"));
        let partner_cmask = std::fs::read(cdir.join("partner_cmask.bin")).expect("partner_cmask");
        let partner_meta = read_bin_u32(&cdir.join("partner_meta.bin"));

        let has_msa_col: Vec<bool> = std::fs::read(cdir.join("has_msa_col_u8.bin"))
            .expect("has_msa_col")
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let shells: [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|s| {
            shell_present[s]
                .then(|| std::fs::read(cdir.join(format!("shell_{s}_u8.bin"))).expect("shell"))
        });
        let tier_scalars = read_bin_f32(&cdir.join("tier_scalars_f32.bin"));
        let tkf91_f16 = cdir
            .join("tkf91_indel_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("tkf91_indel_f16.bin")));
        let clade_jump = std::fs::read(cdir.join("evo_clade_jump_u8.bin")).expect("clade_jump");
        let clade_depth = std::fs::read(cdir.join("evo_clade_depth_u8.bin")).expect("clade_depth");
        let b4_f16 = cdir
            .join("boltz_loo_b4_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("boltz_loo_b4_f16.bin")));
        let b16_f16 = cdir
            .join("boltz_loo_b16_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("boltz_loo_b16_f16.bin")));
        let eind_f16 = cdir
            .join("e_ind_wtfree_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("e_ind_wtfree_f16.bin")));
        let prod_gemme_delta_e: Option<Vec<[f32; 20]>> =
            cdir.join("prod_gemme_delta_e.bin").exists().then(|| {
                let flat = read_bin_f32(&cdir.join("prod_gemme_delta_e.bin"));
                assert_eq!(flat.len(), l * 20);
                flat.as_chunks::<20>().0.to_vec()
            });
        let apc_row_offsets = read_bin_u32(&cdir.join("apc_row_offsets_u32.bin"));
        let apc_edge_dst = read_bin_u16(&cdir.join("apc_edge_dst_u16.bin"));
        let apc_edge_val = read_bin_f32(&cdir.join("apc_edge_val_f32.bin"));
        let dca_row_offsets = cdir
            .join("gauss_dca_row_offsets_u32.bin")
            .exists()
            .then(|| read_bin_u32(&cdir.join("gauss_dca_row_offsets_u32.bin")));
        let dca_edge_dst = cdir
            .join("gauss_dca_edge_dst_u16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("gauss_dca_edge_dst_u16.bin")));
        let dca_edge_frob = cdir
            .join("gauss_dca_edge_frob_f16.bin")
            .exists()
            .then(|| read_bin_u16(&cdir.join("gauss_dca_edge_frob_f16.bin")));
        let dca_j_pairs = read_bin_gauss_dca_pairs(&cdir.join("gauss_dca_j_pairs.bin"));

        let input = Pvvep07ProteinInput {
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
            struct_3d_extra: Some(Pvvep07Struct3dExtra {
                cofactor_class_mask_u16: Some(&cofactor_mask),
                cofactor_geom_f16: Some(&cofactor_geom),
                closure_3d_f16: Some(&closure_3d),
                indel_ss_class_u8: Some(&indel_ss),
                partners: (!partner_meta.is_empty()).then_some(Pvvep07PartnerInput {
                    coords_n_ca_c_o_f32: &partner_coords,
                    coord_mask_u8: &partner_cmask,
                    partner_meta_u32: &partner_meta,
                }),
                gnm_dynamics_f16: gnm_dynamics_f16.as_deref(),
                phys_ddg_f16: phys_ddg_f16.as_deref(),
            }),
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: [
                    shells[0].as_deref(),
                    shells[1].as_deref(),
                    shells[2].as_deref(),
                    shells[3].as_deref(),
                    shells[4].as_deref(),
                ],
                shell_log1p_neff,
                tier_neff,
                tier_scalars: Some(&tier_scalars),
                has_msa_col: &has_msa_col,
                tkf91_indel_f16: tkf91_f16.as_deref(),
                evo_clade_jump_u8: Some(&clade_jump),
                evo_clade_depth_u8: Some(&clade_depth),
                boltz_loo_b4_f16: b4_f16.as_deref(),
                boltz_loo_b16_f16: b16_f16.as_deref(),
                e_ind_wtfree_f16: eind_f16.as_deref(),
                apc_mi: (!apc_row_offsets.is_empty()).then_some(PvvepApcMiCsr {
                    row_offsets: &apc_row_offsets,
                    base_offset: 0,
                    edge_dst: &apc_edge_dst,
                    edge_val: &apc_edge_val,
                    is_window_local: true,
                }),
                gauss_dca: match (
                    has_gauss_dca,
                    dca_row_offsets.as_deref(),
                    dca_edge_dst.as_deref(),
                    dca_edge_frob.as_deref(),
                ) {
                    (true, Some(ro), Some(dst), Some(fr)) if !ro.is_empty() => {
                        Some(Pvvep07GaussDcaCsr {
                            row_offsets: ro,
                            base_offset: 0,
                            edge_dst: dst,
                            edge_frob_f16: fr,
                            is_window_local: true,
                        })
                    }
                    _ => None,
                },
                gauss_dca_j_pairs: (!dca_j_pairs.is_empty()).then_some(dca_j_pairs.as_slice()),
                has_gauss_dca,
                prod_gemme_delta_e: prod_gemme_delta_e.as_deref(),
            }),
            regime_override: None,
        };

        // 1. Struct3dTowerV3 parity
        let s3d_out = run_pvvep07_struct3d_forward(&view, &input, &mut scratch).expect("s3d");
        let s3d_sde = score_pvvep07_tower_single_delta_e(&s3d_out, &aa_u8);
        let sigma_3d = compute_pvvep07_tower_rms_scale(
            &s3d_out,
            &aa_u8,
            cfg.fusion.rms_eps,
            cfg.fusion.rms_min_scale,
            None,
        );
        let (swaps3, dj3) = compare_v5_tower_graph_and_j(
            &format!("{case_name}/s3d"),
            &s3d_out,
            &read_bin_i32(&cdir.join("s3d_nbr_idx.bin")),
            &std::fs::read(cdir.join("s3d_edge_mask.bin")).expect("s3d_mask"),
            &read_bin_f32(&cdir.join("s3d_J_ij.bin")),
        );
        let dh3 = max_abs_diff_f32(
            &s3d_out
                .h_i
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("s3d_h_i.bin")),
        );
        let dhmm3 = max_abs_diff_f32(
            &s3d_out
                .indel_hmm_logits
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("s3d_indel_hmm.bin")),
        );
        let dins3 = max_abs_diff_f32(
            &s3d_out
                .ins_aa_logits
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("s3d_ins_aa.bin")),
        );
        let dde3 = max_abs_diff_f32(
            &s3d_sde
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("s3d_single_de.bin")),
        );
        let dsig3 =
            (f64::from(sigma_3d) - case["s3d_sigma"].as_f64().expect("s3d_sigma")).abs() as f32;

        // 2. EvoTowerV4 parity (including Hopfield W & gamma_eff)
        let evo_out =
            run_pvvep07_evo_forward(&view, &input, Some(&aa_u8), &mut scratch).expect("evo");
        let evo_sde = score_pvvep07_tower_single_delta_e(&evo_out, &aa_u8);
        let sigma_evo = compute_pvvep07_tower_rms_scale(
            &evo_out,
            &aa_u8,
            cfg.fusion.rms_eps,
            cfg.fusion.rms_min_scale,
            None,
        );
        let (swapse, dje) = compare_v5_tower_graph_and_j(
            &format!("{case_name}/evo"),
            &evo_out,
            &read_bin_i32(&cdir.join("evo_nbr_idx.bin")),
            &std::fs::read(cdir.join("evo_edge_mask.bin")).expect("evo_mask"),
            &read_bin_f32(&cdir.join("evo_J_ij.bin")),
        );
        let dhe = max_abs_diff_f32(
            &evo_out
                .h_i
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("evo_h_i.bin")),
        );
        let dhmme = max_abs_diff_f32(
            &evo_out
                .indel_hmm_logits
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("evo_indel_hmm.bin")),
        );
        let dinse = max_abs_diff_f32(
            &evo_out
                .ins_aa_logits
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("evo_ins_aa.bin")),
        );
        let hop = evo_out.hopfield.as_ref().expect("evo hopfield");
        let dhop_w = max_abs_diff_f32(&hop.w, &read_bin_f32(&cdir.join("evo_hopfield_w.bin")));
        let dhop_g = max_abs_diff_f32(
            &hop.gamma_eff,
            &read_bin_f32(&cdir.join("evo_hopfield_gamma_eff.bin")),
        );
        let ddee = max_abs_diff_f32(
            &evo_sde
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("evo_single_de.bin")),
        );
        let dsige =
            (f64::from(sigma_evo) - case["evo_sigma"].as_f64().expect("evo_sigma")).abs() as f32;

        // 3. Hierarchical 3-pillar late fusion (Vault Dual + Standalone 3D-only / MSA-only)
        let fused_3d_only =
            fuse_pvvep07_towers(Some(s3d_out.clone()), None, &aa_u8, &input, cfg.fusion)
                .expect("fuse 3d_only");
        let fused_msa_only =
            fuse_pvvep07_towers(None, Some(evo_out.clone()), &aa_u8, &input, cfg.fusion)
                .expect("fuse msa_only");
        let fused = fuse_pvvep07_towers(Some(s3d_out), Some(evo_out), &aa_u8, &input, cfg.fusion)
            .expect("fuse");
        let fused_sde = score_pvvep07_single_mutant(&fused);
        let dfuse_sde = max_abs_diff_f32(
            &fused_sde
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            &read_bin_f32(&cdir.join("fused_single_de.bin")),
        );
        let dw3 = max_abs_diff_f32(&fused.alpha_3d, &read_bin_f32(&cdir.join("fused_w3d.bin")));
        let dwe = max_abs_diff_f32(&fused.beta_evo, &read_bin_f32(&cdir.join("fused_wevo.bin")));

        // Multi-mutant parity (including Hopfield cross-terms)
        let muts: Vec<(usize, u8)> = case["multi_mutations"]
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
        let rust_mde = score_pvvep07_multi_mutant(&fused, &aa_u8, &muts);
        let ref_mde = case["fused_multi_de"].as_f64().expect("fused_multi_de");
        let dmde = (rust_mde - ref_mde).abs();

        // Also verify optional PyTorch direct golden single_de if exported
        let dpt_sde = if cdir.join("pt_fused_single_de.bin").exists() {
            max_abs_diff_f32(
                &fused_sde
                    .iter()
                    .flat_map(|r| r.iter().copied())
                    .collect::<Vec<_>>(),
                &read_bin_f32(&cdir.join("pt_fused_single_de.bin")),
            )
        } else {
            0.0_f32
        };

        // Assert tower & fusion tensor parity BEFORE indel/multi assertions so any tower mismatch
        // surfaces immediately with exact diagnostics.
        assert!(dh3 < tol, "{case_name}: s3d h_i {dh3} (sw={swaps3})");
        assert!(dj3 < tol, "{case_name}: s3d J_ij {dj3}");
        assert!(dhmm3 < tol, "{case_name}: s3d indel_hmm {dhmm3}");
        assert!(dins3 < tol, "{case_name}: s3d ins_aa {dins3}");
        assert!(dde3 < tol, "{case_name}: s3d single_de {dde3}");
        assert!(dsig3 < tol, "{case_name}: s3d sigma {dsig3}");
        assert!(dhe < tol, "{case_name}: evo h_i {dhe} (sw={swapse})");
        assert!(dje < tol, "{case_name}: evo J_ij {dje}");
        assert!(dhop_w < tol, "{case_name}: evo hopfield_w {dhop_w}");
        assert!(dhop_g < tol, "{case_name}: evo hopfield_gamma {dhop_g}");
        assert!(dhmme < tol, "{case_name}: evo indel_hmm {dhmme}");
        assert!(dinse < tol, "{case_name}: evo ins_aa {dinse}");
        assert!(ddee < tol, "{case_name}: evo single_de {ddee}");
        assert!(dsige < tol, "{case_name}: evo sigma {dsige}");
        assert!(dw3 < tol, "{case_name}: fused w_3d {dw3}");
        assert!(dwe < tol, "{case_name}: fused w_evo {dwe}");
        assert!(dfuse_sde < tol, "{case_name}: fused single_de {dfuse_sde}");
        assert!(dpt_sde < tol, "{case_name}: pt fused single_de {dpt_sde}");

        // 4. S2 / UnifiedMdi Thermodynamic Indels parity across all edit classes
        let mut max_indel_err = 0.0_f64;
        for ic in case["indel_cases"].as_array().expect("indel_cases") {
            let iname = ic["name"].as_str().expect("iname");
            let mut_seq = ic["mut_seq"].as_str().expect("mut_seq");
            let ref_score = ic["score"].as_f64().expect("indel score");
            let rust_score =
                score_pvvep07_indel_edit(&fused, &aa_u8, &wt_ascii, mut_seq.as_bytes());
            let err = (rust_score - ref_score).abs();
            max_indel_err = max_indel_err.max(err);
            assert!(
                err < f64::from(tol),
                "{case_name} indel '{iname}': rust={rust_score:.6} ref={ref_score:.6} |Δ|={err:.3e} >= {tol}"
            );
        }
        let mut max_umdi_err = 0.0_f64;
        if let Some(umdi_cases) = case
            .get("unified_mdi_indel_cases")
            .and_then(|v| v.as_array())
        {
            for ic in umdi_cases {
                let iname = ic["name"].as_str().expect("iname");
                let mut_seq = ic["mut_seq"].as_str().expect("mut_seq");
                let ref_score = ic["score"].as_f64().expect("unified_mdi score");
                let rust_score = score_pvvep07_indel_edit_with_mode(
                    &fused,
                    &aa_u8,
                    &wt_ascii,
                    mut_seq.as_bytes(),
                    Pvvep07DefaultIndelMode::UnifiedMdi,
                );
                let err = (rust_score - ref_score).abs();
                max_umdi_err = max_umdi_err.max(err);
                assert!(
                    err < f64::from(tol),
                    "{case_name} UnifiedMdi indel '{iname}': rust={rust_score:.6} ref={ref_score:.6} |Δ|={err:.3e} >= {tol}"
                );
            }
        }

        // Optional D2..D5+ multi-mutant suite (with Wave 1 pillar_{3d,evo}_nn_scale)
        let mut max_multi_suite_err = dmde;
        if let Some(mcases) = case.get("multi_mutant_cases").and_then(|v| v.as_array()) {
            for mc in mcases {
                let mname = mc["name"].as_str().expect("mname");
                let regime = mc["regime"].as_str().unwrap_or("dual");
                let m_list: Vec<(usize, u8)> = mc["mutations"]
                    .as_array()
                    .expect("mutations")
                    .iter()
                    .map(|pair| {
                        (
                            pair[0].as_u64().expect("p") as usize,
                            pair[1].as_u64().expect("a") as u8,
                        )
                    })
                    .collect();
                let ref_val = mc["score"].as_f64().expect("multi score");
                let target_fused = match regime {
                    "3d_only" => &fused_3d_only,
                    "msa_only" => &fused_msa_only,
                    _ => &fused,
                };
                let rust_val = score_pvvep07_multi_mutant(target_fused, &aa_u8, &m_list);
                let err = (rust_val - ref_val).abs();
                max_multi_suite_err = max_multi_suite_err.max(err);
                assert!(
                    err < f64::from(tol),
                    "{case_name} multi '{mname}' ({regime}): rust={rust_val:.6} ref={ref_val:.6} |Δ|={err:.3e} >= {tol}"
                );
            }
        }

        // Optional Standalone 3D-only / MSA-only UnifiedMdi indel cases
        let mut max_standalone_indel_err = 0.0_f64;
        for (key, target_fused) in [
            ("standalone_3d_unified_mdi_cases", &fused_3d_only),
            ("standalone_msa_unified_mdi_cases", &fused_msa_only),
        ] {
            if let Some(scases) = case.get(key).and_then(|v| v.as_array()) {
                for ic in scases {
                    let iname = ic["name"].as_str().expect("iname");
                    let mut_seq = ic["mut_seq"].as_str().expect("mut_seq");
                    let ref_score = ic["score"].as_f64().expect("standalone score");
                    let rust_score = score_pvvep07_indel_edit_with_mode(
                        target_fused,
                        &aa_u8,
                        &wt_ascii,
                        mut_seq.as_bytes(),
                        Pvvep07DefaultIndelMode::UnifiedMdi,
                    );
                    let err = (rust_score - ref_score).abs();
                    max_standalone_indel_err = max_standalone_indel_err.max(err);
                    assert!(
                        err < f64::from(tol),
                        "{case_name} {key} '{iname}': rust={rust_score:.6} ref={ref_score:.6} |Δ|={err:.3e} >= {tol}"
                    );
                }
            }
        }

        println!(
            "PARITY PVVEP07 {case_name}: S3D(sw={swaps3} Δh={dh3:.2e} ΔJ={dj3:.2e} Δhmm={dhmm3:.2e} Δins={dins3:.2e} ΔdE1={dde3:.2e} Δσ={dsig3:.2e}) | EVO(sw={swapse} Δh={dhe:.2e} ΔJ={dje:.2e} ΔW={dhop_w:.2e} Δγ={dhop_g:.2e} Δhmm={dhmme:.2e} Δins={dinse:.2e} ΔdE1={ddee:.2e} Δσ={dsige:.2e}) | FUSE(Δw3={dw3:.2e} Δwe={dwe:.2e} ΔdE1={dfuse_sde:.2e} Δpt={dpt_sde:.2e} ΔdEM={max_multi_suite_err:.2e} ΔS2={max_indel_err:.2e} ΔUMDI={max_umdi_err:.2e} ΔStandaloneIndel={max_standalone_indel_err:.2e})"
        );

        assert!(
            max_multi_suite_err < f64::from(tol),
            "{case_name}: fused multi_de {max_multi_suite_err}"
        );
    }

    if std::env::var("PVAULT_PVVEP07_SKIP_BENCH").is_err() {
        run_pvvep07_l256_latency_bench(&view);
    }
}
