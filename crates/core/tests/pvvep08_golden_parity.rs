//! Env-gated cross-language golden numerical parity (`max |Δ| < 1e-5`) between PyTorch/NumPy
//! `PVVEP08` (`Struct3dTowerV4`, `EvoTowerV6` `4L d=160 238D` with/without BLOSUM62 PCA-4 edges,
//! native `hopfield_rank=0` and `hopfield_rank=8`, 2-pass Convex `LoP` `D3-eq` / `D4-div-k1`, and
//! 6-site `sqrt(w_i w_j)` `UnifiedMdi` indels) and pure-Rust `pvault-core`, plus real-shard
//! 1-batch CPU train->export->Rust smoke verification.

#![expect(clippy::expect_used, reason = "Integration test assertions")]

use pvault_core::biophysics::pvvep::{
    AlignedPvvepBuf, NUM_PHYLO_SHELLS_V4, Pvvep07EvoMsaInput, Pvvep07GaussDcaCsr,
    Pvvep07PartnerInput, Pvvep07ProteinInput, Pvvep07Scratch, Pvvep07Struct3dExtra,
    Pvvep07TowerOutput, Pvvep08WeightsView, PvvepAnyWeightsProof, PvvepApcMiCsr,
    PvvepStruct3dInput, PvvepStructureModality, infer_pvvep08, run_pvvep08_evo_forward,
    run_pvvep08_struct3d_forward, score_pvvep08_indel_edit_span_unified_mdi_nats,
    validate_pvvep_any_bytes,
};
use pvault_core::epistasis::{GaussDcaPairRecord, POTTS_BLOCK_LEN};
use serde_json::Value;
use std::path::Path;

const AA_ASCII: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

fn load_aligned_bytes(path: &Path) -> AlignedPvvepBuf {
    let raw = std::fs::read(path).expect("read pvvep08 binary");
    AlignedPvvepBuf::from_slice(&raw)
}

fn json_f32_vec(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("f32 array")
        .iter()
        .map(|x| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "JSON f64 -> f32 parity fixture"
            )]
            let val = x.as_f64().expect("f64") as f32;
            val
        })
        .collect()
}

fn json_opt_f32_vec(v: &Value) -> Option<Vec<f32>> {
    (!v.is_null()).then(|| json_f32_vec(v))
}

fn json_u8_vec(v: &Value) -> Vec<u8> {
    v.as_array()
        .expect("u8 array")
        .iter()
        .map(|x| u8::try_from(x.as_u64().expect("u64")).expect("u8 range"))
        .collect()
}

fn json_opt_u8_vec(v: &Value) -> Option<Vec<u8>> {
    (!v.is_null()).then(|| json_u8_vec(v))
}

fn json_u16_vec(v: &Value) -> Vec<u16> {
    v.as_array()
        .expect("u16 array")
        .iter()
        .map(|x| u16::try_from(x.as_u64().expect("u64")).expect("u16 range"))
        .collect()
}

fn json_opt_u16_vec(v: &Value) -> Option<Vec<u16>> {
    (!v.is_null()).then(|| json_u16_vec(v))
}

fn json_u32_vec(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("u32 array")
        .iter()
        .map(|x| u32::try_from(x.as_u64().expect("u64")).expect("u32 range"))
        .collect()
}

fn json_bool_vec(v: &Value) -> Vec<bool> {
    v.as_array()
        .expect("bool array")
        .iter()
        .map(|x| x.as_bool().expect("bool"))
        .collect()
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn max_abs_diff_f64_vs_f32(a: &[f64], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - f64::from(y)).abs())
        .fold(0.0_f64, f64::max)
}

struct OwnedParityInputs {
    seq_len: usize,
    wt_aa: Vec<u8>,
    coords_flat: Vec<f32>,
    coord_mask: Vec<bool>,
    dssp_3di: Option<Vec<u8>>,
    hse_flat: Option<Vec<f32>>,
    plddt: Vec<f32>,
    modality: PvvepStructureModality,
    resolution_hundredths: u16,
    partner_coords_flat: Vec<f32>,
    partner_cmask_u8: Vec<u8>,
    partner_meta: Vec<u32>,
    cofactor_mask: Option<Vec<u16>>,
    cofactor_geom: Option<Vec<u16>>,
    closure_3d: Option<Vec<u16>>,
    indel_ss_class: Option<Vec<u8>>,
    gnm_dynamics: Option<Vec<u16>>,
    shells: Vec<Option<Vec<u8>>>,
    shell_log1p: [f32; NUM_PHYLO_SHELLS_V4],
    tier_neff: f32,
    tier_scalars: Option<Vec<f32>>,
    has_msa_col: Vec<bool>,
    tkf91_f16: Option<Vec<u16>>,
    clade_jump_u8: Option<Vec<u8>>,
    clade_depth_u8: Option<Vec<u8>>,
    boltz_b4_f16: Option<Vec<u16>>,
    boltz_b16_f16: Option<Vec<u16>>,
    e_ind_wtfree_f16: Option<Vec<u16>>,
    apc_row_offsets: Vec<u32>,
    apc_col_indices: Vec<u16>,
    apc_vals: Vec<f32>,
    gdca_row_offsets: Vec<u32>,
    gdca_col_indices: Vec<u16>,
    gdca_frob_f16: Vec<u16>,
    has_gauss_dca: bool,
    gdca_pairs: Vec<GaussDcaPairRecord>,
}

impl OwnedParityInputs {
    fn from_json(v: &Value) -> Self {
        let wt_aa = json_u8_vec(&v["wt_aa"]);
        let seq_len = wt_aa.len();
        let shells: Vec<Option<Vec<u8>>> = v["shell_profiles_u8"]
            .as_array()
            .expect("shells")
            .iter()
            .map(json_opt_u8_vec)
            .collect();
        let sh_vec = json_f32_vec(&v["shell_log1p_neff"]);
        let shell_log1p: [f32; NUM_PHYLO_SHELLS_V4] = sh_vec.try_into().expect("5 shells");
        let modality = match v["modality"].as_u64().expect("modality") {
            1 => PvvepStructureModality::Experimental,
            2 => PvvepStructureModality::AlphaFold,
            _ => PvvepStructureModality::None,
        };
        let gdca_pairs: Vec<GaussDcaPairRecord> = v["gdca_j_pairs"]
            .as_array()
            .expect("gdca_j_pairs")
            .iter()
            .map(|p| {
                let src = u16::try_from(p["src"].as_u64().expect("src")).expect("u16");
                let dst = u16::try_from(p["dst"].as_u64().expect("dst")).expect("u16");
                let scale_f16 =
                    u16::try_from(p["scale_f16"].as_u64().expect("scale_f16")).expect("u16");
                let j_vec: Vec<i8> = p["j_i8"]
                    .as_array()
                    .expect("j_i8")
                    .iter()
                    .map(|x| i8::try_from(x.as_i64().expect("i64")).expect("i8"))
                    .collect();
                let j_i8: [i8; POTTS_BLOCK_LEN] = j_vec.try_into().expect("400 i8");
                GaussDcaPairRecord {
                    src,
                    dst,
                    scale_f16,
                    pad: 0,
                    j_i8,
                }
            })
            .collect();
        #[expect(clippy::cast_possible_truncation, reason = "JSON f64 -> f32")]
        let tier_neff = v["tier_neff"].as_f64().expect("tier_neff") as f32;
        let partner_cmask_u8: Vec<u8> = json_bool_vec(&v["partner_cmask"])
            .into_iter()
            .map(u8::from)
            .collect();
        Self {
            seq_len,
            wt_aa,
            coords_flat: json_f32_vec(&v["coord_n_ca_c_o"]),
            coord_mask: json_bool_vec(&v["coord_mask"]),
            dssp_3di: json_opt_u8_vec(&v["dssp_3di_u8"]),
            hse_flat: json_opt_f32_vec(&v["hse_up_down"]),
            plddt: json_f32_vec(&v["plddt"]),
            modality,
            resolution_hundredths: u16::try_from(v["resolution_hundredths"].as_u64().unwrap_or(0))
                .expect("u16"),
            partner_coords_flat: json_f32_vec(&v["partner_coords"]),
            partner_cmask_u8,
            partner_meta: json_u32_vec(&v["partner_meta"]),
            cofactor_mask: json_opt_u16_vec(&v["cofactor_class_mask_u16"]),
            cofactor_geom: json_opt_u16_vec(&v["cofactor_geom_f16"]),
            closure_3d: json_opt_u16_vec(&v["closure_3d_f16"]),
            indel_ss_class: json_opt_u8_vec(&v["indel_ss_class_u8"]),
            gnm_dynamics: json_opt_u16_vec(&v["gnm_dynamics_f16"]),
            shells,
            shell_log1p,
            tier_neff,
            tier_scalars: json_opt_f32_vec(&v["tier_scalars"]),
            has_msa_col: json_bool_vec(&v["has_msa_col"]),
            tkf91_f16: json_opt_u16_vec(&v["tkf91_indel_f16"]),
            clade_jump_u8: json_opt_u8_vec(&v["evo_clade_jump_u8"]),
            clade_depth_u8: json_opt_u8_vec(&v["evo_clade_depth_u8"]),
            boltz_b4_f16: json_opt_u16_vec(&v["boltz_loo_b4_f16"]),
            boltz_b16_f16: json_opt_u16_vec(&v["boltz_loo_b16_f16"]),
            e_ind_wtfree_f16: json_opt_u16_vec(&v["evo_gemme_ind_f16"]),
            apc_row_offsets: json_u32_vec(&v["apc_row_offsets"]),
            apc_col_indices: json_u16_vec(&v["apc_col_indices"]),
            apc_vals: json_f32_vec(&v["apc_vals"]),
            gdca_row_offsets: json_u32_vec(&v["gdca_row_offsets"]),
            gdca_col_indices: json_u16_vec(&v["gdca_col_indices"]),
            gdca_frob_f16: json_u16_vec(&v["gdca_frob_f16"]),
            has_gauss_dca: v["has_gauss_dca"].as_bool().unwrap_or(false),
            gdca_pairs,
        }
    }

    fn as_input<'a>(
        &'a self,
        apc: &'a PvvepApcMiCsr<'a>,
        gdca: &'a Pvvep07GaussDcaCsr<'a>,
    ) -> Pvvep07ProteinInput<'a> {
        let shell_refs: [Option<&[u8]>; NUM_PHYLO_SHELLS_V4] =
            core::array::from_fn(|i| self.shells[i].as_deref());
        let partners = (!self.partner_meta.is_empty()).then_some(Pvvep07PartnerInput {
            coords_n_ca_c_o_f32: &self.partner_coords_flat,
            coord_mask_u8: &self.partner_cmask_u8,
            partner_meta_u32: &self.partner_meta,
        });
        let extra = Pvvep07Struct3dExtra {
            cofactor_class_mask_u16: self.cofactor_mask.as_deref(),
            cofactor_geom_f16: self.cofactor_geom.as_deref(),
            closure_3d_f16: self.closure_3d.as_deref(),
            indel_ss_class_u8: self.indel_ss_class.as_deref(),
            gnm_dynamics_f16: self.gnm_dynamics.as_deref(),
            phys_ddg_f16: None,
            partners,
        };
        Pvvep07ProteinInput {
            seq_len: self.seq_len,
            crop_start: 0,
            orig_len: self.seq_len,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &self.coords_flat,
                coord_mask: &self.coord_mask,
                dssp_3di_u8: self.dssp_3di.as_deref(),
                hse_up_down: self.hse_flat.as_deref(),
                plddt: Some(&self.plddt),
                modality: self.modality,
                resolution_hundredths: self.resolution_hundredths,
            }),
            struct_3d_extra: Some(extra),
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: shell_refs,
                shell_log1p_neff: self.shell_log1p,
                tier_neff: self.tier_neff,
                tier_scalars: self.tier_scalars.as_deref(),
                has_msa_col: &self.has_msa_col,
                tkf91_indel_f16: self.tkf91_f16.as_deref(),
                evo_clade_jump_u8: self.clade_jump_u8.as_deref(),
                evo_clade_depth_u8: self.clade_depth_u8.as_deref(),
                boltz_loo_b4_f16: self.boltz_b4_f16.as_deref(),
                boltz_loo_b16_f16: self.boltz_b16_f16.as_deref(),
                e_ind_wtfree_f16: self.e_ind_wtfree_f16.as_deref(),
                apc_mi: Some(*apc),
                gauss_dca: Some(*gdca),
                gauss_dca_j_pairs: Some(&self.gdca_pairs),
                has_gauss_dca: self.has_gauss_dca,
                prod_gemme_delta_e: None,
            }),
            regime_override: None,
        }
    }
}

fn compare_tower_graph_and_j(
    label: &str,
    out: &Pvvep07TowerOutput,
    ref_nbr: &[u32],
    ref_mask: &[u8],
    ref_j: &[f32],
) -> (usize, f32) {
    let l = out.seq_len;
    let k = out.k_neighbors;
    let rust_mask: Vec<u8> = out.graph.edge_mask.iter().map(|&m| u8::from(m)).collect();
    assert_eq!(rust_mask, ref_mask, "{label}: edge_mask mismatch");

    let mut swaps = 0usize;
    let mut dj = 0.0_f32;
    for i in 0..l {
        let row_base = i * k;
        let mut rset: Vec<u32> = (0..k)
            .filter(|&s| rust_mask[row_base + s] != 0)
            .map(|s| out.graph.nbr_idx[row_base + s])
            .collect();
        let mut gset: Vec<u32> = (0..k)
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
            let dst = out.graph.nbr_idx[ge];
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

fn verify_case_towers(
    name: &str,
    view: &Pvvep08WeightsView<'_>,
    input: &Pvvep07ProteinInput<'_>,
    ref_v: &Value,
    tol: f32,
    scratch: &mut Pvvep07Scratch,
) -> (usize, usize) {
    let s3d = run_pvvep08_struct3d_forward(view, input, scratch).expect("s3d");
    let dh3 = max_abs_diff_f32(s3d.h_i.as_flattened(), &json_f32_vec(&ref_v["s3d_h_i"]));
    let (swaps3, dj3) = compare_tower_graph_and_j(
        &format!("{name}/s3d"),
        &s3d,
        &json_u32_vec(&ref_v["s3d_nbr_idx"]),
        &json_u8_vec(&ref_v["s3d_edge_mask"]),
        &json_f32_vec(&ref_v["s3d_j_ij"]),
    );
    let dhmm3 = max_abs_diff_f32(
        s3d.indel_hmm_logits.as_flattened(),
        &json_f32_vec(&ref_v["s3d_indel_hmm"]),
    );
    let dins3 = max_abs_diff_f32(
        s3d.ins_aa_logits.as_flattened(),
        &json_f32_vec(&ref_v["s3d_ins_aa"]),
    );

    let evo = run_pvvep08_evo_forward(view, input, scratch).expect("evo");
    let dhe = max_abs_diff_f32(evo.h_i.as_flattened(), &json_f32_vec(&ref_v["evo_h_i"]));
    let (swapse, dje) = compare_tower_graph_and_j(
        &format!("{name}/evo"),
        &evo,
        &json_u32_vec(&ref_v["evo_nbr_idx"]),
        &json_u8_vec(&ref_v["evo_edge_mask"]),
        &json_f32_vec(&ref_v["evo_j_ij"]),
    );
    let (dw, dg) = if ref_v["evo_hopfield_w"].is_null() {
        assert!(
            evo.hopfield.is_none(),
            "{name}: expected evo.hopfield == None for hopfield_rank == 0"
        );
        (0.0_f32, 0.0_f32)
    } else {
        let hop = evo.hopfield.as_ref().expect("evo hopfield");
        (
            max_abs_diff_f32(&hop.w, &json_f32_vec(&ref_v["evo_hopfield_w"])),
            max_abs_diff_f32(
                &hop.gamma_eff,
                &json_f32_vec(&ref_v["evo_hopfield_gamma_eff"]),
            ),
        )
    };
    let dhmme = max_abs_diff_f32(
        evo.indel_hmm_logits.as_flattened(),
        &json_f32_vec(&ref_v["evo_indel_hmm"]),
    );
    let dinse = max_abs_diff_f32(
        evo.ins_aa_logits.as_flattened(),
        &json_f32_vec(&ref_v["evo_ins_aa"]),
    );

    println!(
        "PARITY PVVEP08 {name} TOWERS: S3D(sw={swaps3} Δh={dh3:.2e} ΔJ={dj3:.2e} Δhmm={dhmm3:.2e} Δins={dins3:.2e}) | EVO(sw={swapse} Δh={dhe:.2e} ΔJ={dje:.2e} ΔW={dw:.2e} Δγ={dg:.2e} Δhmm={dhmme:.2e} Δins={dinse:.2e})"
    );
    for (label, err) in [
        ("s3d.h_i", dh3),
        ("s3d.j_ij", dj3),
        ("s3d.indel_hmm", dhmm3),
        ("s3d.ins_aa", dins3),
        ("evo.h_i", dhe),
        ("evo.j_ij", dje),
        ("evo.hopfield_w", dw),
        ("evo.hopfield_gamma_eff", dg),
        ("evo.indel_hmm", dhmme),
        ("evo.ins_aa", dinse),
    ] {
        assert!(err < tol, "{name} {label}: |Δ|={err:.3e} >= {tol:.3e}");
    }
    (swaps3, swapse)
}

fn verify_case_fusion(
    name: &str,
    view: &Pvvep08WeightsView<'_>,
    input: &Pvvep07ProteinInput<'_>,
    wt_aa: &[u8],
    ref_v: &Value,
    tol: f32,
    scratch: &mut Pvvep07Scratch,
) {
    let fused = infer_pvvep08(view, input, wt_aa, scratch).expect("infer_pvvep08");
    assert!(
        fused.alpha_3d.iter().any(|&v| v > 0.0),
        "{name}: expected non-zero alpha_3d in dual-tower parity case"
    );
    assert!(
        fused.beta_evo.iter().any(|&v| v > 0.0),
        "{name}: expected non-zero beta_evo in dual-tower parity case"
    );
    let da3 = max_abs_diff_f32(&fused.alpha_3d, &json_f32_vec(&ref_v["alpha_3d"]));
    let dbe = max_abs_diff_f32(&fused.beta_evo, &json_f32_vec(&ref_v["beta_evo"]));
    let dsde = max_abs_diff_f64_vs_f32(
        fused.fused_single_de_nats().as_flattened(),
        &json_f32_vec(&ref_v["fused_single_de_nats"]),
    );

    let mut max_mm_err = 0.0_f64;
    for mc in ref_v["multi_cases"].as_array().expect("multi_cases") {
        let muts: Vec<(usize, u8)> = mc["mutations"]
            .as_array()
            .expect("muts")
            .iter()
            .map(|p| {
                (
                    usize::try_from(p[0].as_u64().expect("pos")).expect("usize"),
                    u8::try_from(p[1].as_u64().expect("aa")).expect("u8"),
                )
            })
            .collect();
        let got = fused.score_multi_mutant_nats(wt_aa, &muts);
        let exp = mc["score"].as_f64().expect("score");
        max_mm_err = max_mm_err.max((got - exp).abs());
    }

    let mut max_indel_err = 0.0_f64;
    for ic in ref_v["indel_cases"].as_array().expect("indel_cases") {
        let ds = usize::try_from(ic["del_start"].as_u64().expect("ds")).expect("usize");
        let de = usize::try_from(ic["del_end"].as_u64().expect("de")).expect("usize");
        let ins_ascii: Vec<u8> = json_u8_vec(&ic["ins_aa"])
            .into_iter()
            .map(|aa| AA_ASCII[usize::from(aa)])
            .collect();
        let got =
            score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, wt_aa, (ds, de), &ins_ascii);
        let exp = ic["score"].as_f64().expect("score");
        max_indel_err = max_indel_err.max((got - exp).abs());
    }

    println!(
        "PARITY PVVEP08 {name} FUSE: Δα={da3:.2e} Δβ={dbe:.2e} ΔdE1={dsde:.2e} ΔdEM={max_mm_err:.2e} ΔIndel={max_indel_err:.2e}"
    );
    assert!(
        da3 < tol,
        "{name} fuse.alpha_3d: |Δ|={da3:.3e} >= {tol:.3e}"
    );
    assert!(
        dbe < tol,
        "{name} fuse.beta_evo: |Δ|={dbe:.3e} >= {tol:.3e}"
    );
    assert!(
        dsde < f64::from(tol),
        "{name} fuse.single_de: |Δ|={dsde:.3e} >= {tol:.3e}"
    );
    assert!(
        max_mm_err < f64::from(tol),
        "{name} multi_mutant: |Δ|={max_mm_err:.3e} >= {tol:.3e}"
    );
    assert!(
        max_indel_err < f64::from(tol),
        "{name} indel_unified_mdi: |Δ|={max_indel_err:.3e} >= {tol:.3e}"
    );
}

fn verify_case(case: &Value, tol: f32) {
    let name = case["name"].as_str().expect("case name");
    let bin_path = Path::new(case["bin_path"].as_str().expect("bin_path"));
    let buf = load_aligned_bytes(bin_path);
    let proof = validate_pvvep_any_bytes(buf.as_bytes()).expect("validate_pvvep_any_bytes");
    assert!(
        matches!(proof, PvvepAnyWeightsProof::V8(_)),
        "{name}: expected PvvepAnyWeightsProof::V8"
    );
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("Pvvep08WeightsView");

    let owned = OwnedParityInputs::from_json(&case["inputs"]);
    let apc = PvvepApcMiCsr {
        row_offsets: &owned.apc_row_offsets,
        base_offset: 0,
        edge_dst: &owned.apc_col_indices,
        edge_val: &owned.apc_vals,
        is_window_local: true,
    };
    let gdca = Pvvep07GaussDcaCsr {
        row_offsets: &owned.gdca_row_offsets,
        base_offset: 0,
        edge_dst: &owned.gdca_col_indices,
        edge_frob_f16: &owned.gdca_frob_f16,
        is_window_local: true,
    };
    let input = owned.as_input(&apc, &gdca);
    let mut scratch = Pvvep07Scratch::new();
    let _ = verify_case_towers(name, &view, &input, &case["ref"], tol, &mut scratch);
    verify_case_fusion(
        name,
        &view,
        &input,
        &owned.wt_aa,
        &case["ref"],
        tol,
        &mut scratch,
    );
}

#[test]
#[ignore = "Requires PVAULT_PVVEP08_PARITY_JSON generated by Python parity harness"]
fn pvvep08_cross_language_rust_pytorch_numpy_parity() {
    let json_path = std::env::var("PVAULT_PVVEP08_PARITY_JSON")
        .expect("set PVAULT_PVVEP08_PARITY_JSON to run cross-language parity");
    let text = std::fs::read_to_string(&json_path).expect("read parity json");
    let root: Value = serde_json::from_str(&text).expect("parse parity json");
    #[expect(clippy::cast_possible_truncation, reason = "tol f64 -> f32")]
    let tol = root["tol"].as_f64().unwrap_or(1e-5) as f32;
    for case in root["cases"].as_array().expect("cases") {
        verify_case(case, tol);
    }
}

#[test]
#[ignore = "Requires PVAULT_PVVEP08_SMOKE_BIN from 1-batch CPU train->export smoke run"]
fn pvvep08_real_shard_smoke_binary_load_and_score() {
    let bin_path = std::env::var("PVAULT_PVVEP08_SMOKE_BIN")
        .expect("set PVAULT_PVVEP08_SMOKE_BIN to run smoke binary check");
    let buf = load_aligned_bytes(Path::new(&bin_path));
    let proof = validate_pvvep_any_bytes(buf.as_bytes()).expect("validate smoke PVVEP08");
    assert!(matches!(proof, PvvepAnyWeightsProof::V8(_)));
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("Pvvep08WeightsView");
    let cfg = view.config();
    let s3d_cfg = cfg.struct3d.expect("smoke s3d cfg");
    let evo_cfg = cfg.evo.expect("smoke evo cfg");
    assert_eq!(evo_cfg.hidden_dim, 160);
    assert_eq!(evo_cfg.num_layers, 4);
    assert_eq!(evo_cfg.node_in_dim, 238);
    assert!(evo_cfg.use_blosum_pca4_edge);
    assert_eq!(evo_cfg.edge_in_dim, 91);

    let seq_len = 32usize;
    let mut coords_flat = vec![0.0_f32; seq_len * 12];
    for i in 0..seq_len {
        #[expect(clippy::cast_precision_loss, reason = "i < 32")]
        let t = i as f32 * 1.1;
        let x = 2.3 * t.cos();
        let y = 2.3 * t.sin();
        let z = 1.5 * t;
        let row = &mut coords_flat[i * 12..(i + 1) * 12];
        row[0..3].copy_from_slice(&[x - 0.5, y - 0.3, z - 0.2]);
        row[3..6].copy_from_slice(&[x, y, z]);
        row[6..9].copy_from_slice(&[x + 0.6, y + 0.4, z + 0.3]);
        row[9..12].copy_from_slice(&[x + 0.8, y + 0.7, z + 0.5]);
    }
    let coord_mask = vec![true; seq_len];
    let plddt = vec![85.0_f32; seq_len];
    let shell = vec![12u8; seq_len * 20];
    let has_msa = vec![true; seq_len];
    let tier_scalars = vec![0.4_f32; seq_len * 4];
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from(i % 20).expect("mod 20"))
        .collect();
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords_flat,
            coord_mask: &coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: Some(&plddt),
            modality: PvvepStructureModality::AlphaFold,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [Some(&shell); NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [2.5, 3.0, 3.5, 4.0, 4.5],
            tier_neff: 180.0,
            tier_scalars: Some(&tier_scalars),
            has_msa_col: &has_msa,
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
    let fused = infer_pvvep08(&view, &input, &wt_aa, &mut scratch).expect("smoke infer_pvvep08");
    assert!(
        fused
            .fused_single_de_nats()
            .as_flattened()
            .iter()
            .all(|v| v.is_finite())
    );
    let mm = fused.score_multi_mutant_nats(&wt_aa, &[(4, 1), (10, 5)]);
    let del = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (6, 9), b"");
    let ins = score_pvvep08_indel_edit_span_unified_mdi_nats(&fused, &wt_aa, (12, 12), b"EG");
    assert!(mm.is_finite() && del.is_finite() && ins.is_finite());
    #[expect(clippy::cast_precision_loss, reason = "diagnostic MiB print")]
    let mib = buf.as_bytes().len() as f64 / (1024.0 * 1024.0);
    println!(
        "SMOKE PVVEP08 OK: bytes={} ({mib:.2} MiB) s3d={}L d={} evo={}L d={} pca4={} fusion_mode={:?} indel_phys_mode={:?} mm={mm:.4} del={del:.4} ins={ins:.4}",
        buf.as_bytes().len(),
        s3d_cfg.num_layers,
        s3d_cfg.hidden_dim,
        evo_cfg.num_layers,
        evo_cfg.hidden_dim,
        evo_cfg.use_blosum_pca4_edge,
        cfg.fusion.fusion_mode,
        cfg.fusion.indel_phys_mode,
    );
}
