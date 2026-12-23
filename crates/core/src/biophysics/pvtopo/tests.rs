//! Unit, Corruption, 18-ch `biophys_1d`, Brute-Force 23-State Semi-Markov CRF & Golden Parity
//! Tests for `PVTOPO04` (`pvault_core::biophysics::pvtopo::tests`).

use super::*;
use crate::sha256::Sha256Hasher;
use crate::types::Residue;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
const S_CANON: usize = PVTOPO_NUM_CRF_STATES;

fn tiny_buf(num_members: u8) -> AlignedPvTopoBuf {
    build_synthetic_pvtopo04_buf(num_members, 32, 2, &[1, 2], [0.95, 0.92, 0.88, 0.85])
        .expect("build synthetic PVTOPO04")
}

fn recompute_payload_and_header_checksums(buf: &mut AlignedPvTopoBuf) {
    let payload = &buf.as_bytes()[PVTOPO_HEADER_BYTES..];
    let pay_crc = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let pay_sha = sha.finalize_raw();
    let bytes = buf.as_bytes_mut();
    bytes[56..60].copy_from_slice(&pay_crc.to_le_bytes());
    bytes[64..96].copy_from_slice(&pay_sha);
    let hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
}

fn recompute_header_crc_only(buf: &mut AlignedPvTopoBuf) {
    let bytes = buf.as_bytes_mut();
    let hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
}

#[test]
fn header_fail_closed_on_magic_flags_dtype_and_reserved() {
    let valid = tiny_buf(2);
    let proof = valid.validate().expect("valid PVTOPO04 buffer validates");
    let view = PvTopoWeightsView::from_validated_bytes(valid.as_bytes(), proof)
        .expect("O(1) borrow from validated proof");
    assert_eq!(view.num_members(), 2);
    assert_eq!(view.config().channels, 32);
    assert_eq!(view.config().num_blocks, 2);
    assert_eq!(view.config().min_tm_duration_aa, 15);
    assert_eq!(view.config().global_ctx_block_mask, 0x02);
    assert!(
        view.member(0)
            .expect("m0")
            .block(0)
            .expect("b0")
            .global_ctx
            .is_none()
    );
    assert!(
        view.member(0)
            .expect("m0")
            .block(1)
            .expect("b1")
            .global_ctx
            .is_some()
    );

    assert!(matches!(
        validate_pvtopo_bytes(&valid.as_bytes()[..64]),
        Err(PvTopoError::BufferTooShort { .. })
    ));

    let mut padded = vec![0u8; valid.as_bytes().len() + 64];
    padded[1..=valid.as_bytes().len()].copy_from_slice(valid.as_bytes());
    let unaligned = &padded[1..=valid.as_bytes().len()];
    if !(unaligned.as_ptr() as usize).is_multiple_of(PVTOPO_ALIGN) {
        assert!(matches!(
            validate_pvtopo_bytes(unaligned),
            Err(PvTopoError::UnalignedBuffer { .. })
        ));
    }

    // Reject legacy PVTOPO01 magic fail-closed.
    let mut legacy_magic = valid.clone();
    legacy_magic.as_bytes_mut()[0..8].copy_from_slice(b"PVTOPO01");
    assert!(matches!(
        legacy_magic.validate(),
        Err(PvTopoError::InvalidMagic(m)) if &m == b"PVTOPO01"
    ));

    let mut flip_hdr = valid.clone();
    flip_hdr.as_bytes_mut()[200] ^= 1;
    assert!(matches!(
        flip_hdr.validate(),
        Err(PvTopoError::HeaderCrcMismatch { .. })
    ));

    let mut bad_flags = valid.clone();
    bad_flags.as_bytes_mut()[200..204].copy_from_slice(&0x0Fu32.to_le_bytes());
    recompute_header_crc_only(&mut bad_flags);
    assert!(matches!(
        bad_flags.validate(),
        Err(PvTopoError::UnsupportedFlags(0x0F))
    ));

    let mut bad_dtype = valid.clone();
    bad_dtype.as_bytes_mut()[234] = 1;
    recompute_header_crc_only(&mut bad_dtype);
    assert!(matches!(
        bad_dtype.validate(),
        Err(PvTopoError::UnsupportedWeightDtype(1))
    ));

    let mut bad_res = valid.clone();
    bad_res.as_bytes_mut()[240] = 0xAA;
    recompute_header_crc_only(&mut bad_res);
    assert!(matches!(
        bad_res.validate(),
        Err(PvTopoError::NonZeroReservedBytes)
    ));

    let mut bad_arch = valid;
    bad_arch.as_bytes_mut()[12..16].copy_from_slice(&1u32.to_le_bytes());
    recompute_header_crc_only(&mut bad_arch);
    assert!(matches!(
        bad_arch.validate(),
        Err(PvTopoError::UnsupportedArchId(1))
    ));
}

#[test]
fn payload_fail_closed_on_crc_nan_and_padding() {
    let valid = tiny_buf(2);

    let mut flip_pay = valid.clone();
    flip_pay.as_bytes_mut()[PVTOPO_HEADER_BYTES + 12] ^= 1;
    assert!(matches!(
        flip_pay.validate(),
        Err(PvTopoError::PayloadCrcMismatch { .. })
    ));

    let mut nan_pay = valid.clone();
    nan_pay.as_bytes_mut()[PVTOPO_HEADER_BYTES..PVTOPO_HEADER_BYTES + 4]
        .copy_from_slice(&f32::NAN.to_le_bytes());
    recompute_payload_and_header_checksums(&mut nan_pay);
    assert!(matches!(
        nan_pay.validate(),
        Err(PvTopoError::NonFiniteWeight {
            member_idx: 0,
            tensor_idx: 0,
            elem_idx: 0
        })
    ));

    let mut bad_pad = valid;
    let end_len = bad_pad.as_bytes().len();
    // Last tensor is crf.transitions (23*23*4 = 2116 B, padded to 2176 B -> last 60 bytes are tail padding).
    bad_pad.as_bytes_mut()[end_len - 1] = 0xFF;
    recompute_payload_and_header_checksums(&mut bad_pad);
    assert!(matches!(
        bad_pad.validate(),
        Err(PvTopoError::NonZeroTailPadding { .. })
    ));
}

#[test]
fn biophys_1d_matches_exact_formulas_and_bounds() {
    // Sequence containing:
    // - N-term Tat motif: SRRFL (pos 0..5)
    // - Lipobox: LAGC (pos 6..10 -> +1 Cys at 9)
    // - AxA SPase-I motif: AFA + A (pos 11..15 -> P3=11(A), P1=13(A), P1'=14(A))
    // - Hydrophobic L19 core (pos 16..35)
    // - C-term aromatic beta signal: YxWxF (pos 36..41)
    let seq_str = "SRRFLKLAGCGAFAALLLLLLLLLLLLLLLLLLLLAYAWAF";
    let aa: Vec<u8> = seq_str
        .bytes()
        .map(|b| {
            let idx = Residue::from_ascii(b).map_or(20, Residue::as_usize);
            u8::try_from(idx.min(20)).expect("<= 20 fits u8")
        })
        .collect();
    let feats = compute_biophys_1d_features(&aa);
    assert_eq!(feats.len(), aa.len() * BIOPHYS_1D_CHANNELS);

    let (rows, rem) = feats.as_chunks::<BIOPHYS_1D_CHANNELS>();
    assert!(rem.is_empty());
    for (i, row) in rows.iter().enumerate() {
        for (ch, &v) in row.iter().enumerate() {
            assert!(v.is_finite(), "non-finite at pos {i} ch {ch}");
            assert!(
                (-1.0001..=1.0001).contains(&v),
                "out of [-1, 1] at pos {i} ch {ch}: {v}"
            );
        }
    }

    // Hydrophobic L19 core center (pos 25) has strongly positive tanh(-dG_kcal / 5.0) and KD ~ 3.8/4.5
    let core = &feats[25 * BIOPHYS_1D_CHANNELS..(25 + 1) * BIOPHYS_1D_CHANNELS];
    assert!(
        core[0] > 0.7,
        "expected favorable Hessa dG > 0.7, got {}",
        core[0]
    );
    assert!((core[1] - (3.8_f32 / 4.5_f32)).abs() < 1e-5);
    assert!((core[2] - (3.8_f32 / 4.5_f32)).abs() < 1e-5);

    // AxA exact at pos 13 (p3=11='A', p1=13='A', p1p=14='A')
    assert_eq!(feats[13 * BIOPHYS_1D_CHANNELS + 13], 1.0);
    assert!(feats[13 * BIOPHYS_1D_CHANNELS + 14] > 0.5);

    // Lipobox LAGC: pos 6,7,8 = 0.5, pos 9 (Cys) = 1.0
    assert_eq!(feats[6 * BIOPHYS_1D_CHANNELS + 15], 0.5);
    assert_eq!(feats[7 * BIOPHYS_1D_CHANNELS + 15], 0.5);
    assert_eq!(feats[8 * BIOPHYS_1D_CHANNELS + 15], 0.5);
    assert_eq!(feats[9 * BIOPHYS_1D_CHANNELS + 15], 1.0);

    // Tat SRRFL: pos 0..5 = 1.0; single-R must be 0.0
    for pos in 0..5 {
        assert_eq!(feats[pos * BIOPHYS_1D_CHANNELS + 16], 1.0);
    }
    let single_r: Vec<u8> = "SRFLK"
        .bytes()
        .map(|b| u8::try_from(Residue::from_ascii(b).expect("valid aa").as_usize()).expect("aa u8"))
        .collect();
    let single_r_f = compute_biophys_1d_features(&single_r);
    for pos in 0..single_r.len() {
        assert_eq!(single_r_f[pos * BIOPHYS_1D_CHANNELS + 16], 0.0);
    }

    // C-term beta signal strictly active on last 15 aa (26..41), strictly 0.0 before
    let tail_start = aa.len() - 15;
    for pos in 0..tail_start {
        assert_eq!(feats[pos * BIOPHYS_1D_CHANNELS + 17], 0.0);
    }
    let sig = feats[(aa.len() - 1) * BIOPHYS_1D_CHANNELS + 17];
    assert!(
        sig > 0.5,
        "expected C-term alternating aromatic beta signal > 0.5, got {sig}"
    );
}

#[test]
fn feature_builder_encodes_79ch_tax6_and_continuous_neff() {
    let seq = [Residue::M, Residue::A, Residue::L, Residue::V, Residue::K];
    let msa_prof = vec![0.1_f32; seq.len() * PVTOPO_MSA_CHANNELS];
    let has_msa = [true, false, true, true, false];
    let s3d_prof = vec![0.25_f32; seq.len() * PVTOPO_STRUCT_3D_CHANNELS];
    let has_3d = [true, true, false, true, true];

    let inp = PvTopoInput::from_residues(&seq)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa_prof,
            has_msa_col: &has_msa,
            n_eff: 7.0, // log2(1 + 7) / 6.0 = 3.0 / 6.0 = 0.5
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d_prof,
            has_3d_col: &has_3d,
        })
        .with_lineage_tax6(LineageTax6::EukPlastid)
        .with_adversarial_mask_nterm_3d_aa(1);

    let mut dst = Vec::new();
    let len = build_features_into(&inp, ModalityRegime::Seq1dMsa3d, &mut dst).expect("build 79ch");
    assert_eq!(len, seq.len());
    assert_eq!(dst.len(), seq.len() * PVTOPO_FEATURE_DIM);

    // Channel 43 = continuous neff_to_confidence(7.0) == 0.5 where has_msa[t], else 0.0
    assert!((dst[43] - 0.5).abs() < 1e-6);
    assert_eq!(dst[PVTOPO_FEATURE_DIM + 43], 0.0);
    assert!((dst[2 * PVTOPO_FEATURE_DIM + 43] - 0.5).abs() < 1e-6);

    // Adversarial N-term 3D mask zeroes pos 0 3D channels [44..50]
    for &val in &dst[44..50] {
        assert_eq!(val, 0.0);
    }
    assert_eq!(dst[PVTOPO_FEATURE_DIM + 49], 1.0);

    // LineageTax6::EukPlastid = index 2 => channel 50 + 2 = 52
    for t in 0..seq.len() {
        for k in 0..6 {
            let expected = if k == 2 { 1.0 } else { 0.0 };
            assert_eq!(dst[t * PVTOPO_FEATURE_DIM + 50 + k], expected);
        }
    }
}

struct BruteForceCrfCtx<'a> {
    emissions: &'a [[f32; S_LATENT]],
    potentials: CrfPotentials<'a>,
    grammar: &'a PvTopoGrammar,
    min_d: usize,
}

fn brute_force_dfs(
    ctx: &BruteForceCrfCtx<'_>,
    pos: usize,
    cur: &mut [usize],
    out: &mut Vec<(Vec<usize>, f64)>,
) {
    let seq_len = ctx.emissions.len();
    if pos == seq_len {
        let last = cur[seq_len - 1];
        if !ctx.grammar.end_allowed(last) {
            return;
        }
        if ctx.min_d >= 2 {
            let mut i = 0;
            while i < seq_len {
                if cur[i] == 4 || cur[i] == 5 {
                    let s = cur[i];
                    let start = i;
                    while i < seq_len && cur[i] == s {
                        i += 1;
                    }
                    if (i - start) < ctx.min_d {
                        return;
                    }
                } else {
                    i += 1;
                }
            }
        }
        let mut sc = f64::from(ctx.potentials.start[cur[0]]) + f64::from(ctx.emissions[0][cur[0]]);
        for t in 1..seq_len {
            sc += f64::from(ctx.potentials.transitions[cur[t - 1]][cur[t]])
                + f64::from(ctx.emissions[t][cur[t]]);
        }
        sc += f64::from(ctx.potentials.end[last]);
        out.push((cur.to_vec(), sc));
        return;
    }
    for s in 0..S_LATENT {
        let ok = if pos == 0 {
            ctx.grammar.start_allowed(s)
        } else {
            ctx.grammar.trans_allowed(cur[pos - 1], s)
        };
        if ok {
            cur[pos] = s;
            brute_force_dfs(ctx, pos + 1, cur, out);
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Test oracle converts finite f64 partition sums/probabilities to f32 for parity comparison"
)]
const fn f64_to_f32_test(v: f64) -> f32 {
    v as f32
}

fn brute_force_23state_crf(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    temperature: f32,
    min_tm_duration_aa: usize,
) -> (Vec<LatentCrfState>, f32, Vec<[f32; S_CANON]>, [f32; 8]) {
    let seq_len = emissions.len();
    let mut cur = vec![0usize; seq_len];
    let mut legal_paths: Vec<(Vec<usize>, f64)> = Vec::new();
    let ctx = BruteForceCrfCtx {
        emissions,
        potentials,
        grammar,
        min_d: min_tm_duration_aa,
    };
    brute_force_dfs(&ctx, 0, &mut cur, &mut legal_paths);
    assert!(!legal_paths.is_empty());

    let (best_raw, _) = legal_paths
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least one legal path");
    let best_path: Vec<LatentCrfState> = best_raw
        .iter()
        .map(|&s| LatentCrfState::from_u8(u8::try_from(s).expect("state < 23")).expect("valid"))
        .collect();

    let inv_t = 1.0_f64 / f64::from(temperature);
    let max_sc = legal_paths
        .iter()
        .map(|(_, s)| s * inv_t)
        .fold(f64::NEG_INFINITY, f64::max);
    let z_sum: f64 = legal_paths
        .iter()
        .map(|(_, s)| (s * inv_t - max_sc).exp())
        .sum();
    let log_z = f64_to_f32_test(max_sc + z_sum.ln());

    let mut marg = vec![[0.0_f64; S_CANON]; seq_len];
    let mut cls_w = [0.0_f64; 8];
    for (p, sc) in &legal_paths {
        let w = (sc * inv_t - max_sc).exp() / z_sum;
        let canon: Vec<CrfState> = p.iter().map(|&s| LATENT23_TO_CANON13[s]).collect();
        for (t, &cs) in canon.iter().enumerate() {
            marg[t][cs.index()] += w;
        }
        let dummy = [0.0_f32; 8];
        let meta = decode_path_metadata(&canon, &dummy);
        cls_w[meta.primary_class as usize] += w;
    }

    let marg_f32: Vec<[f32; S_CANON]> = marg
        .into_iter()
        .map(|row| std::array::from_fn(|i| f64_to_f32_test(row[i])))
        .collect();
    let cls_f32: [f32; 8] = std::array::from_fn(|i| f64_to_f32_test(cls_w[i]));
    (best_path, log_z, marg_f32, cls_f32)
}

#[test]
fn latent23_crf_matches_brute_force_for_d1_and_semimarkov_d3() {
    let grammar = PvTopoGrammar::CANONICAL;
    assert!(grammar.is_canonical_subgraph());

    let mut start = [0.0_f32; S_LATENT];
    let mut end = [0.0_f32; S_LATENT];
    let mut trans = [[0.0_f32; S_LATENT]; S_LATENT];
    for i in 0..S_LATENT {
        start[i] = ((i as f32) * 0.13 - 1.1).sin() * 0.4;
        end[i] = ((i as f32) * 0.19 + 0.5).cos() * 0.35;
        for (j, cell) in trans[i].iter_mut().enumerate() {
            *cell = (((i * 7 + j * 13) % 19) as f32 - 9.0) * 0.06;
        }
    }
    let emissions: Vec<[f32; S_LATENT]> = (0..5)
        .map(|t| std::array::from_fn(|s| (((t * 17 + s * 5) % 23) as f32 - 11.0) * 0.15))
        .collect();
    let potentials = CrfPotentials {
        start: &start,
        end: &end,
        transitions: &trans,
    };

    for d_min in [1usize, 3usize] {
        let temp = 1.25_f32;
        let lattice = CrfLattice::with_min_tm_duration(potentials, &grammar, d_min);
        let mut scratch = CrfScratch::default();
        let got_path = crf_viterbi_decode_lattice(&emissions, &lattice, &mut scratch).expect("vit");
        let (got_marg, got_lz) =
            crf_forward_backward_lattice(&emissions, &lattice, temp, &mut scratch).expect("fb");
        let got_cls = crf_class_posteriors(&emissions, &lattice, temp).expect("cls");
        let (cls_lz, cls_v) = crf_class_log_partitions(&emissions, &lattice, temp).expect("cls_lz");

        let (ref_path, ref_lz, ref_marg, ref_cls) =
            brute_force_23state_crf(&emissions, potentials, &grammar, temp, d_min);

        assert_eq!(got_path, ref_path, "Viterbi mismatch for D={d_min}");
        assert!(
            (got_lz - ref_lz).abs() < 1e-4,
            "log_z mismatch for D={d_min}: got {got_lz}, ref {ref_lz}"
        );

        // Exact 8-class partition identity: LSE(log Z_c) == log Z_all
        let valid_lzs: Vec<f64> = (0..8)
            .filter(|&c| cls_v[c])
            .map(|c| f64::from(cls_lz[c]))
            .collect();
        let max_c = valid_lzs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse_c = max_c
            + valid_lzs
                .iter()
                .map(|&v| (v - max_c).exp())
                .sum::<f64>()
                .ln();
        assert!(
            (f64_to_f32_test(lse_c) - got_lz).abs() < 1e-4,
            "LSE(log Z_c)={lse_c} != log_z={got_lz} for D={d_min}"
        );

        for t in 0..emissions.len() {
            let sum: f32 = got_marg[t].iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "marginal simplex sum {sum} != 1.0"
            );
            for s in 0..S_CANON {
                assert!(
                    (got_marg[t][s] - ref_marg[t][s]).abs() < 1e-4,
                    "marginal[{t}][{s}] mismatch for D={d_min}: got {}, ref {}",
                    got_marg[t][s],
                    ref_marg[t][s]
                );
            }
        }
        for c in 0..8 {
            assert!(
                (got_cls[c] - ref_cls[c]).abs() < 1e-4,
                "class_post[{c}] mismatch for D={d_min}: got {}, ref {}",
                got_cls[c],
                ref_cls[c]
            );
        }
    }
}

#[test]
fn inference_edge_cases_determinism_and_scratch_reuse() {
    let buf1 = tiny_buf(1);
    let buf5 = tiny_buf(5);
    let view1 = buf1.as_view().expect("view1");
    let view5 = buf5.as_view().expect("view5");
    let mut scratch = PvTopoScratch::new();

    // Empty sequence fails closed
    assert_eq!(
        infer_pvtopo(&view1, &PvTopoInput::from_residues(&[]), &mut scratch).unwrap_err(),
        PvTopoError::EmptySequence
    );

    // L=1 and L=256 work cleanly
    let seq1 = [Residue::M];
    let p1 = infer_pvtopo(&view1, &PvTopoInput::from_residues(&seq1), &mut scratch).expect("L=1");
    assert_eq!(p1.state_path.len(), 1);
    assert_eq!(p1.latent_state_path.len(), 1);
    assert_eq!(p1.emissions.len(), 1);

    let seq256: Vec<Residue> = (0..256).map(|i| Residue::ALL[i % 20]).collect();
    let inp256 = PvTopoInput::from_residues(&seq256).with_lineage_tax6(LineageTax6::BacGramPos);
    let run_a = infer_pvtopo(&view5, &inp256, &mut scratch).expect("run_a");
    let mut fresh = PvTopoScratch::new();
    let run_b = infer_pvtopo(&view5, &inp256, &mut fresh).expect("run_b");
    assert_eq!(run_a.state_path, run_b.state_path);
    assert_eq!(run_a.latent_state_path, run_b.latent_state_path);
    assert_eq!(run_a.emissions, run_b.emissions);
    assert!((run_a.log_z - run_b.log_z).abs() < 1e-6);

    // Shrink after long sequence preserves determinism on shorter chain
    scratch.shrink_if_oversized(64);
    let seq24 = &seq256[..24];
    let after =
        infer_pvtopo(&view1, &PvTopoInput::from_residues(seq24), &mut scratch).expect("s24");
    let mut fresh2 = PvTopoScratch::new();
    let fresh_r =
        infer_pvtopo(&view1, &PvTopoInput::from_residues(seq24), &mut fresh2).expect("f24");
    assert_eq!(after.state_path, fresh_r.state_path);
    assert_eq!(after.emissions, fresh_r.emissions);
}

#[derive(Debug, Deserialize)]
struct GoldenRefV4 {
    temperature: f32,
    log_z: f32,
    predicted_class: u8,
    class_confidence: Option<f32>,
    #[serde(default)]
    class_posteriors: Vec<f32>,
    #[serde(default)]
    viterbi_path: Vec<u8>,
    #[serde(default)]
    viterbi_path_latent23: Vec<u8>,
    emissions: Vec<Vec<f32>>,
    state_posteriors: Vec<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct GoldenCaseV4 {
    case_id: String,
    seq_len: usize,
    regime_index: usize,
    #[serde(default)]
    lineage_tax6: Option<u8>,
    #[serde(default)]
    coarse_tax: u8,
    #[serde(default)]
    n_eff: Option<f32>,
    #[serde(default)]
    adversarial_mask_nterm_3d_aa: usize,
    aa_u8: Vec<u8>,
    msa_profile_f32: Vec<Vec<f32>>,
    has_msa_col: Vec<f32>,
    struct_3d_f32: Vec<Vec<f32>>,
    has_3d_col: Vec<f32>,
    #[serde(default)]
    fold0_ref: Option<GoldenRefV4>,
    #[serde(default)]
    ensemble_5fold_ref: Option<GoldenRefV4>,
}

#[derive(Debug, Deserialize)]
struct GoldenFixtureV4 {
    #[serde(default)]
    fold0_pvtopo: Option<String>,
    #[serde(default)]
    ensemble_5fold_pvtopo: Option<String>,
    cases: Vec<GoldenCaseV4>,
}

fn locate_pvtopo04_golden() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PVAULT_PVTOPO04_GOLDEN_JSON") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        for rel in [
            "data/topo-train-runs/v4-phase-d-5fold/pvtopo04_golden_parity.json",
            "data/topo-train-runs/v4-phase-d-5fold/_smoke_k1/pvtopo04_smoke_golden_parity.json",
        ] {
            let cand = anc.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

#[derive(Default)]
struct GoldenParityMaxErrs {
    emit: f32,
    logz: f32,
    post: f32,
    cls: f32,
}

fn verify_one_pvtopo04_golden_case(
    label: &str,
    view: &PvTopoWeightsView<'_>,
    case: &GoldenCaseV4,
    gold: &GoldenRefV4,
    scratch: &mut PvTopoScratch,
    errs: &mut GoldenParityMaxErrs,
) {
    let msa_flat: Vec<f32> = case
        .msa_profile_f32
        .iter()
        .flat_map(|r| r.iter().copied())
        .collect();
    let has_msa: Vec<bool> = case.has_msa_col.iter().map(|&v| v > 0.5).collect();
    let s3d_flat: Vec<f32> = case
        .struct_3d_f32
        .iter()
        .flat_map(|r| r.iter().copied())
        .collect();
    let has_3d: Vec<bool> = case.has_3d_col.iter().map(|&v| v > 0.5).collect();
    let regime = ModalityRegime::from_index(case.regime_index).expect("regime");
    let tax6 = case
        .lineage_tax6
        .and_then(LineageTax6::from_u8)
        .unwrap_or_else(|| {
            LineageTax6::from_coarse_taxonomy(
                CoarseTaxonomy::from_u8(case.coarse_tax).unwrap_or(CoarseTaxonomy::Unknown),
            )
        });

    let inp = PvTopoInput::from_aa_u8(&case.aa_u8)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa_flat,
            has_msa_col: &has_msa,
            n_eff: case.n_eff.unwrap_or(1.0),
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d_flat,
            has_3d_col: &has_3d,
        })
        .with_lineage_tax6(tax6)
        .with_regime_override(regime)
        .with_adversarial_mask_nterm_3d_aa(case.adversarial_mask_nterm_3d_aa);

    let pred = infer_pvtopo(view, &inp, scratch).expect("pvtopo04 golden infer");
    assert!((pred.temperature - gold.temperature).abs() < 1e-6);
    assert_eq!(pred.primary_class as u8, gold.predicted_class);
    if !gold.viterbi_path.is_empty() {
        let got_canon: Vec<u8> = pred.state_path.iter().map(|&s| s as u8).collect();
        assert_eq!(
            got_canon, gold.viterbi_path,
            "{label} {} canon",
            case.case_id
        );
    }
    if !gold.viterbi_path_latent23.is_empty() {
        let got_lat: Vec<u8> = pred.latent_state_path.iter().map(|&s| s as u8).collect();
        assert_eq!(
            got_lat, gold.viterbi_path_latent23,
            "{label} {} latent23",
            case.case_id
        );
    }
    if let Some(gc) = gold.class_confidence {
        assert!((pred.class_confidence - gc).abs() < 1e-4);
    }
    for (c, &ref_p) in gold.class_posteriors.iter().enumerate().take(8) {
        let err = (pred.class_posteriors[c] - ref_p).abs();
        errs.cls = errs.cls.max(err);
        assert!(err < 1e-4, "{label} {} cls[{c}] err {err}", case.case_id);
    }
    let lz_err = (pred.log_z - gold.log_z).abs();
    errs.logz = errs.logz.max(lz_err);
    assert!(lz_err < 1e-4, "{label} {} log_z err {lz_err}", case.case_id);
    for t in 0..case.seq_len {
        for s in 0..S_LATENT {
            let err = (pred.emissions[t][s] - gold.emissions[t][s]).abs();
            errs.emit = errs.emit.max(err);
            assert!(err < 1e-4, "{label} {} emit[{t}][{s}]={err}", case.case_id);
        }
        for s in 0..S_CANON {
            let err = (pred.state_posteriors[t][s] - gold.state_posteriors[t][s]).abs();
            errs.post = errs.post.max(err);
            assert!(err < 1e-4, "{label} {} post[{t}][{s}]={err}", case.case_id);
        }
    }
}

fn verify_pvtopo04_golden_cases(
    label: &str,
    view: &PvTopoWeightsView<'_>,
    cases: &[GoldenCaseV4],
    pick: fn(&GoldenCaseV4) -> Option<&GoldenRefV4>,
) {
    let mut scratch = PvTopoScratch::new();
    let mut errs = GoldenParityMaxErrs::default();
    for case in cases {
        if let Some(gold) = pick(case) {
            verify_one_pvtopo04_golden_case(label, view, case, gold, &mut scratch, &mut errs);
        }
    }
    eprintln!(
        "[PVTOPO04 golden parity {label}] max|d_emit|={:.2e} max|d_logz|={:.2e} max|d_post13|={:.2e} max|d_cls8|={:.2e}",
        errs.emit, errs.logz, errs.post, errs.cls
    );
}

#[test]
fn pvtopo04_golden_parity_when_fixture_present() {
    let Some(json_path) = locate_pvtopo04_golden() else {
        return;
    };
    let dir = json_path.parent().expect("parent");
    let raw = std::fs::read_to_string(&json_path).expect("read golden json");
    let fixture: GoldenFixtureV4 = serde_json::from_str(&raw).expect("parse golden json");
    if let Some(ref f1) = fixture.fold0_pvtopo {
        let p = dir.join(f1);
        if p.is_file() {
            let buf = AlignedPvTopoBuf::from_slice(&std::fs::read(&p).expect("read fold0"));
            let view = buf.as_view().expect("view fold0");
            verify_pvtopo04_golden_cases("fold0", &view, &fixture.cases, |c| c.fold0_ref.as_ref());
        }
    }
    if let Some(ref f5) = fixture.ensemble_5fold_pvtopo {
        let p = dir.join(f5);
        if p.is_file() {
            let buf = AlignedPvTopoBuf::from_slice(&std::fs::read(&p).expect("read ens5"));
            let view = buf.as_view().expect("view ens5");
            verify_pvtopo04_golden_cases("ensemble_5fold", &view, &fixture.cases, |c| {
                c.ensemble_5fold_ref.as_ref()
            });
        }
    }
}
