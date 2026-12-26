//! Env-gated cross-language golden numerical parity (`max |Δ| < 1e-5`) between PyTorch/NumPy
//! `PVVEP08` (`Struct3dTowerV4`, `EvoTowerV6` `4L d=160 238D` with/without BLOSUM62 PCA-4 edges,
//! native `hopfield_rank=0` and `hopfield_rank=8`, 2-pass Convex `LoP` `D3-eq` / `D4-div-k1`, and
//! 6-site `sqrt(w_i w_j)` `UnifiedMdi` indels) and pure-Rust `pvault-core`, plus real-shard
//! 1-batch CPU train->export->Rust smoke verification.

#![expect(clippy::expect_used, reason = "Integration test assertions")]

use pvault_core::biophysics::pvvep::{
    AlignedPvvepBuf, HopfieldGlobalMode, IndelRegisterPolicy, NUM_PHYLO_SHELLS_V4,
    Pvvep07EvoMsaInput, Pvvep07GaussDcaCsr, Pvvep07PartnerInput, Pvvep07ProteinInput,
    Pvvep07Scratch, Pvvep07Struct3dExtra, Pvvep07TowerOutput, Pvvep08FusionMode,
    Pvvep08IndelPhysMode, Pvvep08WeightsView, PvvepApcMiCsr, PvvepStruct3dInput,
    PvvepStructureModality, PvvlEncodeOptions, PvvlEncodeSpec, PvvlLandscapeView, encode_pvvl01,
    fuse_pvvep08_towers, infer_pvvep08, run_pvvep08_evo_forward, run_pvvep08_struct3d_forward,
    score_pvvep08_indel_edit_span_unified_mdi_nats,
    score_pvvep08_sequence_edit_unified_mdi_nats_with_3d, validate_pvvep08_bytes,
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
    let _proof = validate_pvvep08_bytes(buf.as_bytes()).expect("validate_pvvep08_bytes");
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
    let _proof = validate_pvvep08_bytes(buf.as_bytes()).expect("validate smoke PVVEP08");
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

fn build_multiedit_golden_graph(
    seq_len: usize,
    k: usize,
) -> pvault_core::biophysics::pvvep::DualGraphTensors {
    let mut nbr_idx = vec![0u32; seq_len * k];
    let mut edge_mask = vec![false; seq_len * k];
    let mut rev_edge_slot = vec![-1i16; seq_len * k];
    for i in 0..seq_len {
        let base = i * k;
        if i > 0 {
            nbr_idx[base] = u32::try_from(i - 1).expect("u32");
            edge_mask[base] = true;
            rev_edge_slot[base] = 1;
        }
        if i + 1 < seq_len {
            nbr_idx[base + 1] = u32::try_from(i + 1).expect("u32");
            edge_mask[base + 1] = true;
            rev_edge_slot[base + 1] = 0;
        }
        if i < 30 {
            nbr_idx[base + 2] = u32::try_from(i + 30).expect("u32");
            edge_mask[base + 2] = true;
            rev_edge_slot[base + 2] = 2;
        } else if i < 60 {
            nbr_idx[base + 2] = u32::try_from(i - 30).expect("u32");
            edge_mask[base + 2] = true;
            rev_edge_slot[base + 2] = 2;
        }
        if i < 15 || (30..45).contains(&i) {
            nbr_idx[base + 3] = u32::try_from(i + 15).expect("u32");
            edge_mask[base + 3] = true;
            rev_edge_slot[base + 3] = 3;
        } else if i < 60 {
            nbr_idx[base + 3] = u32::try_from(i - 15).expect("u32");
            edge_mask[base + 3] = true;
            rev_edge_slot[base + 3] = 3;
        }
    }
    pvault_core::biophysics::pvvep::DualGraphTensors {
        seq_len,
        k_neighbors: k,
        nbr_idx,
        edge_mask,
        has_3d_edge: vec![false; seq_len * k],
        rev_edge_slot,
        apc_mi_val: vec![0.0_f32; seq_len * k],
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Synthetic golden test indices <= 72 and modulo residues < 23 fit exact in f32"
)]
fn build_multiedit_golden_towers(
    seq_len: usize,
    wt_aa: &[u8],
) -> (Pvvep07TowerOutput, Pvvep07TowerOutput) {
    let (k, rank) = (4usize, 2usize);
    let graph = build_multiedit_golden_graph(seq_len, k);

    let (mut h3, mut he) = (vec![[0.0_f32; 20]; seq_len], vec![[0.0_f32; 20]; seq_len]);
    let (mut hmm3, mut hmme) = (vec![[0.0_f32; 4]; seq_len], vec![[0.0_f32; 4]; seq_len]);
    let (mut ins3, mut inse) = (vec![[0.0_f32; 20]; seq_len], vec![[0.0_f32; 20]; seq_len]);
    for i in 0..seq_len {
        for a in 0..20 {
            h3[i][a] = ((i * 17 + a * 31) % 23) as f32 * 0.05 - 0.55;
            he[i][a] = ((i * 13 + a * 29 + 7) % 19) as f32 * 0.06 - 0.54;
            ins3[i][a] = ((i * 11 + a * 7) % 17) as f32 * 0.04 - 0.32;
            inse[i][a] = ((i * 5 + a * 13 + 3) % 17) as f32 * 0.04 - 0.30;
        }
        h3[i][usize::from(wt_aa[i])] += 1.4_f32;
        he[i][usize::from(wt_aa[i])] += 1.6_f32;
        hmm3[i] = [
            -3.2 + 0.01 * (i % 7) as f32,
            -0.6,
            -3.5 + 0.01 * (i % 5) as f32,
            -0.8,
        ];
        hmme[i] = [
            -3.0 + 0.01 * (i % 5) as f32,
            -0.5,
            -3.3 + 0.01 * (i % 7) as f32,
            -0.7,
        ];
    }

    let (mut j3, mut je) = (
        vec![0.0_f32; seq_len * k * 400],
        vec![0.0_f32; seq_len * k * 400],
    );
    for i in 0..seq_len {
        for s in 0..k {
            let e = i * k + s;
            if !graph.edge_mask[e] {
                continue;
            }
            let j = graph.nbr_idx[e] as usize;
            for a in 0..20 {
                for b in 0..20 {
                    let (p1, a1, p2, a2) = if i < j { (i, a, j, b) } else { (j, b, i, a) };
                    j3[e * 400 + a * 20 + b] =
                        (((p1 * 13 + p2 * 7 + a1 * 5 + a2 * 3) % 19) as f32 - 9.0) * 0.025;
                    je[e * 400 + a * 20 + b] =
                        (((p1 * 11 + p2 * 17 + a1 * 3 + a2 * 7 + 5) % 19) as f32 - 9.0) * 0.03;
                }
            }
        }
    }

    let mut hop_w = vec![0.0_f32; seq_len * 20 * rank];
    for i in 0..seq_len {
        for a in 0..20 {
            let base = (i * 20 + a) * rank;
            hop_w[base] = (((i * 7 + a * 11) % 13) as f32 - 6.0) * 0.04;
            hop_w[base + 1] = (((i * 5 + a * 17 + 3) % 11) as f32 - 5.0) * 0.04;
        }
    }
    let s3d = Pvvep07TowerOutput {
        seq_len,
        k_neighbors: k,
        graph: graph.clone(),
        h_i: h3,
        j_ij: j3,
        hopfield: None,
        indel_hmm_logits: hmm3,
        ins_aa_logits: ins3,
    };
    let evo = Pvvep07TowerOutput {
        seq_len,
        k_neighbors: k,
        graph,
        h_i: he,
        j_ij: je,
        hopfield: Some(HopfieldGlobalMode {
            seq_len,
            rank,
            w: hop_w,
            gamma_eff: vec![0.25_f32, -0.15_f32],
        }),
        indel_hmm_logits: hmme,
        ins_aa_logits: inse,
    };
    (s3d, evo)
}

fn build_multiedit_golden_cases(wt_str: &str) -> [(&'static str, String, f64, f64); 6] {
    let alt_ch = |ch: u8| if ch == b'W' { 'A' } else { 'W' };
    let wb = wt_str.as_bytes();
    [
        (
            "a",
            format!("{}G{}", &wt_str[1..21], &wt_str[21..]),
            -7.396_688_358_968,
            -6.086_066_702_219,
        ),
        (
            "a22",
            format!("{}G{}", &wt_str[1..22], &wt_str[22..]),
            -7.460_284_608_803,
            -6.683_787_185_866,
        ),
        (
            "b",
            format!(
                "{}{}{}{}",
                &wt_str[..5],
                alt_ch(wb[5]),
                &wt_str[6..35],
                &wt_str[38..]
            ),
            -9.514_750_500_800,
            -8.992_388_205_033,
        ),
        (
            "c",
            format!(
                "{}{}{}AG{}",
                &wt_str[..5],
                alt_ch(wb[5]),
                &wt_str[6..35],
                &wt_str[35..]
            ),
            -6.091_596_160_447,
            -5.169_360_995_654,
        ),
        (
            "d",
            format!(
                "{}{}{}{}{}",
                &wt_str[..5],
                alt_ch(wb[5]),
                &wt_str[6..10],
                &wt_str[13..40],
                &wt_str[43..]
            ),
            -17.904_553_897_753,
            -16.579_399_031_017,
        ),
        (
            "e",
            format!(
                "{}{}{}{}{}{}KW{}",
                &wt_str[..12],
                alt_ch(wb[12]),
                &wt_str[13..18],
                alt_ch(wb[18]),
                &wt_str[19..24],
                &wt_str[26..36],
                &wt_str[36..]
            ),
            -13.856_293_600_694,
            -12.569_826_976_058,
        ),
    ]
}

fn make_multiedit_golden_input<'a>(
    seq_len: usize,
    coords: &'a [f32],
    all_t: &'a [bool],
    ts: &'a [f32],
) -> Pvvep07ProteinInput<'a> {
    Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(PvvepStruct3dInput {
            coord_n_ca_c_o: coords,
            coord_mask: all_t,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 0,
        }),
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: [None; NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [2.0, 2.5, 3.0, 3.5, 4.0],
            tier_neff: 200.0,
            tier_scalars: Some(ts),
            has_msa_col: all_t,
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
    }
}

#[test]
fn pvvep08_multiedit_gotoh_rust_python_golden_parity() {
    let seq_len = 72usize;
    let wt_aa: Vec<u8> = (0..seq_len)
        .map(|i| u8::try_from((i * 7 + (i / 5) * 3 + 13) % 20).expect("mod 20"))
        .collect();
    let wt_str: String = wt_aa
        .iter()
        .map(|&a| AA_ASCII[usize::from(a)] as char)
        .collect();
    assert_eq!(wt_str.as_bytes()[0], b'Q');

    let (s3d, evo) = build_multiedit_golden_towers(seq_len, &wt_aa);
    let coords = vec![0.0_f32; seq_len * 12];
    let all_t = vec![true; seq_len];
    let ts: Vec<f32> = (0..seq_len)
        .flat_map(|_| [0.8_f32, 0.2, 0.05, 0.0])
        .collect();
    let input = make_multiedit_golden_input(seq_len, &coords, &all_t, &ts);
    let cases = build_multiedit_golden_cases(&wt_str);

    for (hw, use_r8) in [(0u8, false), (8u8, true)] {
        let fusion_cfg = pvault_core::biophysics::pvvep::Pvvep08FusionConfig {
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
            indel_reg_policy: IndelRegisterPolicy::BoltzmannMarginalized {
                half_window: hw,
                beta: 1.0,
            },
            rms_eps: 1e-5,
            rms_min_scale: 0.25,
            fusion_indel_phys3d_alpha: 0.0,
            s3d_potts_temp: 1.25,
            evo_potts_temp: 0.90,
            ..pvault_core::biophysics::pvvep::Pvvep08FusionConfig::default()
        };
        let fused = fuse_pvvep08_towers(
            Some(s3d.clone()),
            Some(evo.clone()),
            &wt_aa,
            &input,
            fusion_cfg,
        )
        .expect("fuse");
        let pvvl_buf = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(seq_len).expect("u32"),
                functional_lock_mask: None,
                gnm_dynamics: None,
            },
            PvvlEncodeOptions::default(),
        )
        .expect("encode pvvl01");
        let pvvl = PvvlLandscapeView::validate_and_view(pvvl_buf.as_bytes()).expect("view pvvl01");

        for &(label, ref mseq, exp_r0, exp_r8) in &cases {
            let exp = if use_r8 { exp_r8 } else { exp_r0 };
            let got = score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(
                &fused,
                &wt_aa,
                mseq.as_bytes(),
                None,
            );
            assert!(
                (got - exp).abs() < 1e-6,
                "Rust<->Python golden mismatch on {label} (R={hw}): got={got:.12}, exp={exp:.12}"
            );
            let got_pvvl = pvvl
                .score_sequence_edit_nats(mseq.as_bytes())
                .expect("pvvl");
            assert!(
                (got_pvvl - got).abs() < 1e-5,
                "PVVL01<->live mismatch on {label} (R={hw}): pvvl={got_pvvl:.8}, live={got:.8}"
            );
        }

        if !use_r8 {
            let sub5_aa = if wt_aa[5] == 18 { 0u8 } else { 18u8 };
            let got_d = score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(
                &fused,
                &wt_aa,
                cases[4].1.as_bytes(),
                None,
            );
            let brute_d = brute_force_multidel_sub_nats(
                &fused,
                &wt_aa,
                &[(5, sub5_aa)],
                &[(10, 13), (40, 43)],
            );
            assert!(
                (got_d - brute_d).abs() < 1e-11,
                "R=0 Potts algebra mismatch: got={got_d:.12}, brute={brute_d:.12}"
            );
        }
    }
}

fn brute_force_tower_hopfield_delta(
    hop: &HopfieldGlobalMode,
    sw: &[f64],
    wt_aa: &[u8],
    mut_aa: &[u8],
    is_del: &[bool],
) -> f64 {
    let l = sw.len();
    let r = hop.rank;
    let mut delta_hop = 0.0_f64;
    for m in 0..r {
        let g = f64::from(hop.gamma_eff[m]);
        let (mut s_wt, mut q_wt, mut s_surv, mut q_surv) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..l {
            if sw[i] == 0.0 {
                continue;
            }
            let wv = f64::from(hop.w[(i * 20 + usize::from(wt_aa[i])) * r + m]);
            s_wt += sw[i] * wv;
            q_wt += sw[i] * sw[i] * wv * wv;
            if !is_del[i] {
                let av = f64::from(hop.w[(i * 20 + usize::from(mut_aa[i])) * r + m]);
                s_surv += sw[i] * av;
                q_surv += sw[i] * sw[i] * av * av;
            }
        }
        delta_hop += 0.5_f64 * g * ((s_surv * s_surv - q_surv) - (s_wt * s_wt - q_wt));
    }
    delta_hop
}

fn brute_force_tower_cond_row(
    tower: &Pvvep07TowerOutput,
    weights: &[f32],
    wt_aa: &[u8],
    pos: usize,
) -> [f64; 20] {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let w_i = f64::from(weights[pos]);
    if !w_i.is_finite() || w_i <= 0.0 {
        return [0.0_f64; 20];
    }
    let sw_i = w_i.sqrt();
    let mut row: [f64; 20] = core::array::from_fn(|a| w_i * f64::from(tower.h_i[pos][a]));
    let row_e = pos * k;
    for s in 0..k {
        if !tower.graph.edge_mask[row_e + s] {
            continue;
        }
        let j = tower.graph.nbr_idx[row_e + s] as usize;
        if j == pos || j >= l {
            continue;
        }
        let w_j = f64::from(weights[j]);
        if !w_j.is_finite() || w_j <= 0.0 {
            continue;
        }
        let w_ij = sw_i * w_j.sqrt();
        let wj = usize::from(wt_aa[j]);
        let base = (row_e + s) * 400;
        for (a, slot) in row.iter_mut().enumerate() {
            *slot += w_ij * f64::from(tower.j_ij[base + a * 20 + wj]);
        }
    }
    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        for m in 0..r {
            let g = f64::from(hop.gamma_eff[m]);
            let mut sum_other = 0.0_f64;
            for j in 0..l {
                if j == pos {
                    continue;
                }
                let w_j = f64::from(weights[j]);
                if w_j.is_finite() && w_j > 0.0 {
                    sum_other +=
                        w_j.sqrt() * f64::from(hop.w[(j * 20 + usize::from(wt_aa[j])) * r + m]);
                }
            }
            for (a, slot) in row.iter_mut().enumerate() {
                *slot += g * sw_i * f64::from(hop.w[(pos * 20 + a) * r + m]) * sum_other;
            }
        }
    }
    row
}

fn brute_force_tower_multidel_sub_nats(
    tower: &Pvvep07TowerOutput,
    weights: &[f32],
    temp: f32,
    wt_aa: &[u8],
    mut_aa: &[u8],
    is_del: &[bool],
    dels: &[(usize, usize)],
) -> f64 {
    use pvault_core::biophysics::pvvep::{IndelTransitionSimplex, sanitize_potts_temp};

    let l = tower.seq_len;
    let inv_t = 1.0_f64 / sanitize_potts_temp(temp);
    let k = tower.k_neighbors;
    let sw: Vec<f64> = weights
        .iter()
        .map(|&w| {
            let wf = f64::from(w);
            if wf.is_finite() && wf > 0.0 {
                wf.sqrt()
            } else {
                0.0
            }
        })
        .collect();

    let mut trans = 0.0_f64;
    for &(ds, de) in dels {
        for i in ds..de {
            let w_i = f64::from(weights[i]);
            if w_i.is_finite() && w_i > 0.0 {
                let s = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[i]);
                trans += w_i
                    * if i == ds {
                        s.del_open_log_odds()
                    } else {
                        s.del_extend_log_odds()
                    };
            }
        }
        if de < l {
            let w_e = f64::from(weights[de]);
            if w_e.is_finite() && w_e > 0.0 {
                let s = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[de]);
                trans += w_e * s.del_close_log_odds();
            }
        }
    }

    let mut delta_h = 0.0_f64;
    for i in 0..l {
        let w_i = f64::from(weights[i]);
        if !w_i.is_finite() || w_i <= 0.0 {
            continue;
        }
        let wi = usize::from(wt_aa[i]);
        if is_del[i] {
            delta_h -= w_i * f64::from(tower.h_i[i][wi]);
        } else {
            let ai = usize::from(mut_aa[i]);
            if ai != wi {
                delta_h += w_i * (f64::from(tower.h_i[i][ai]) - f64::from(tower.h_i[i][wi]));
            }
        }
    }

    let mut delta_j = 0.0_f64;
    for i in 0..l {
        if sw[i] == 0.0 {
            continue;
        }
        let (wi, ai) = (usize::from(wt_aa[i]), usize::from(mut_aa[i]));
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            if j == i || sw[j] == 0.0 {
                continue;
            }
            let (wj, aj) = (usize::from(wt_aa[j]), usize::from(mut_aa[j]));
            let w_ij = sw[i] * sw[j];
            let base = (row_e + s) * 400;
            if is_del[i] {
                delta_j -= w_ij * f64::from(tower.j_ij[base + wi * 20 + wj]);
                if is_del[j] {
                    delta_j += 0.5_f64 * w_ij * f64::from(tower.j_ij[base + wi * 20 + wj]);
                }
            } else if !is_del[j] {
                delta_j += 0.5_f64
                    * w_ij
                    * (f64::from(tower.j_ij[base + ai * 20 + aj])
                        - f64::from(tower.j_ij[base + wi * 20 + wj]));
            }
        }
    }

    let delta_hop = tower.hopfield.as_ref().map_or(0.0_f64, |hop| {
        brute_force_tower_hopfield_delta(hop, &sw, wt_aa, mut_aa, is_del)
    });
    trans + (delta_h + delta_j + delta_hop) * inv_t
}

/// Independent brute-force `R = 0` Potts Hamiltonian evaluator for arbitrary surviving `subs` +
/// disjoint `dels` to verify zero double-counting in `M×M - M×D + D×D` with exact fused Durbin
/// uniform-background deletion log-odds (`LSE_a(c_i(a)) - ln 20 - c_i(wt_i)`).
fn brute_force_multidel_sub_nats(
    fused: &pvault_core::biophysics::pvvep::Pvvep08FusedOutput,
    wt_aa: &[u8],
    subs: &[(usize, u8)],
    dels: &[(usize, usize)],
) -> f64 {
    use pvault_core::biophysics::pvvep::sanitize_potts_temp;

    let l = fused.seq_len;
    let mut is_del = vec![false; l];
    for &(ds, de) in dels {
        for flag in &mut is_del[ds..de] {
            *flag = true;
        }
    }
    let mut mut_aa = wt_aa.to_vec();
    for &(pos, alt) in subs {
        mut_aa[pos] = alt;
    }

    let mut total = 0.0_f64;
    if let Some(s3d) = &fused.struct3d {
        total += brute_force_tower_multidel_sub_nats(
            s3d,
            &fused.alpha_3d,
            fused.s3d_potts_temp,
            wt_aa,
            &mut_aa,
            &is_del,
            dels,
        );
    }
    if let Some(evo) = &fused.evo {
        total += brute_force_tower_multidel_sub_nats(
            evo,
            &fused.beta_evo,
            fused.evo_potts_temp,
            wt_aa,
            &mut_aa,
            &is_del,
            dels,
        );
    }
    let t3 = sanitize_potts_temp(fused.s3d_potts_temp);
    let te = sanitize_potts_temp(fused.evo_potts_temp);
    for &(ds, de) in dels {
        for i in ds..de {
            let mut row = [0.0_f64; 20];
            if let Some(s3d) = &fused.struct3d
                && fused.alpha_3d[i] > 0.0
            {
                let r3 = brute_force_tower_cond_row(s3d, &fused.alpha_3d, wt_aa, i);
                for a in 0..20 {
                    row[a] += r3[a] / t3;
                }
            }
            if let Some(evo) = &fused.evo
                && fused.beta_evo[i] > 0.0
            {
                let re = brute_force_tower_cond_row(evo, &fused.beta_evo, wt_aa, i);
                for a in 0..20 {
                    row[a] += re[a] / te;
                }
            }
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
            total += lse - (20.0_f64).ln();
        }
    }
    total
}
