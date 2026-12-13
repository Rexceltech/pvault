//! Unit, Corruption, Brute-Force CRF & `PyTorch` Golden Parity Tests for `PVTOPO01`
//! (`pvault_core::biophysics::pvtopo::tests`).

use super::*;
use crate::types::Residue;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const S: usize = PVTOPO_NUM_CRF_STATES;

fn tiny_buf(num_members: u8) -> AlignedPvTopoBuf {
    build_synthetic_a1_pvtopo_buf(num_members, 16, 2, &[1, 2], [0.95, 0.92, 0.88, 0.85])
        .expect("build synthetic PVTOPO01")
}

#[test]
fn header_and_payload_fail_closed_on_every_corruption_class() {
    let valid = tiny_buf(2);
    let proof = valid.validate().expect("valid buffer validates");
    let view = PvTopoWeightsView::from_validated_bytes(valid.as_bytes(), proof)
        .expect("O(1) borrow from validated proof");
    assert_eq!(view.num_members(), 2);
    assert_eq!(view.config().channels, 16);
    assert_eq!(view.config().num_blocks, 2);

    // 1. Short buffer
    assert!(matches!(
        validate_pvtopo_bytes(&valid.as_bytes()[..64]),
        Err(PvTopoError::BufferTooShort { .. })
    ));

    // 2. Unaligned pointer (offset +1 from 64B-aligned start)
    let mut padded = vec![0u8; valid.as_bytes().len() + 64];
    let unaligned_off = 1usize;
    padded[unaligned_off..unaligned_off + valid.as_bytes().len()].copy_from_slice(valid.as_bytes());
    let unaligned = &padded[unaligned_off..unaligned_off + valid.as_bytes().len()];
    if !(unaligned.as_ptr() as usize).is_multiple_of(PVTOPO_ALIGN) {
        assert!(matches!(
            validate_pvtopo_bytes(unaligned),
            Err(PvTopoError::UnalignedBuffer { .. })
        ));
    }

    // 3. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic.as_bytes_mut()[0] = b'X';
    assert!(matches!(
        bad_magic.validate(),
        Err(PvTopoError::InvalidMagic(_))
    ));

    // 4. Single-bit flip in header (trips header_crc32c)
    let mut flip_hdr = valid.clone();
    flip_hdr.as_bytes_mut()[156] ^= 1;
    assert!(matches!(
        flip_hdr.validate(),
        Err(PvTopoError::HeaderCrcMismatch { .. })
    ));

    // 5. Valid header_crc32c but non-zero flags
    let mut bad_flags = valid.clone();
    bad_flags.as_bytes_mut()[156] = 1;
    let new_crc = compute_header_crc32c(&bad_flags.as_bytes()[..PVTOPO_HEADER_BYTES]);
    bad_flags.as_bytes_mut()[60..64].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        bad_flags.validate(),
        Err(PvTopoError::UnsupportedFlags(1))
    ));

    // 6. Valid header_crc32c but non-zero reserved byte
    let mut bad_res = valid.clone();
    bad_res.as_bytes_mut()[200] = 0xAA;
    let new_crc = compute_header_crc32c(&bad_res.as_bytes()[..PVTOPO_HEADER_BYTES]);
    bad_res.as_bytes_mut()[60..64].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        bad_res.validate(),
        Err(PvTopoError::NonZeroReservedBytes)
    ));

    // 7. Single-bit flip in payload (trips payload_crc32c)
    let mut flip_pay = valid.clone();
    flip_pay.as_bytes_mut()[PVTOPO_HEADER_BYTES + 12] ^= 1;
    assert!(matches!(
        flip_pay.validate(),
        Err(PvTopoError::PayloadCrcMismatch { .. })
    ));

    // 8. Non-finite weight with recomputed CRCs & SHA-256 (must still fail closed!)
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

    // 9. Non-zero 64B tail padding on crf.transitions (last tensor of member 0, last byte is pad)
    let mut pad_pay = valid.clone();
    let stride = view.config().member_stride_bytes;
    pad_pay.as_bytes_mut()[PVTOPO_HEADER_BYTES + stride - 1] = 0x55;
    recompute_payload_and_header_checksums(&mut pad_pay);
    assert!(matches!(
        pad_pay.validate(),
        Err(PvTopoError::NonZeroTailPadding { member_idx: 0, .. })
    ));

    // 10. Proof mismatch when passing a different buffer's proof
    let other = tiny_buf(1);
    assert!(matches!(
        PvTopoWeightsView::from_validated_bytes(other.as_bytes(), proof),
        Err(PvTopoError::ProofMismatch(_))
    ));
}

fn recompute_payload_and_header_checksums(buf: &mut AlignedPvTopoBuf) {
    let bytes = buf.as_bytes_mut();
    let payload_crc = crc32c::crc32c(&bytes[PVTOPO_HEADER_BYTES..]);
    let mut sha = crate::sha256::Sha256Hasher::new();
    sha.update(&bytes[PVTOPO_HEADER_BYTES..]);
    let digest = sha.finalize_raw();
    bytes[56..60].copy_from_slice(&payload_crc.to_le_bytes());
    bytes[64..96].copy_from_slice(&digest);
    let hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
}

fn brute_force_crf_reference(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    temp: f32,
) -> (Vec<usize>, f64, Vec<[f64; S]>) {
    let seq_len = emissions.len();
    let total = S.pow(u32::try_from(seq_len).expect("small L"));
    let mut best_score = f64::NEG_INFINITY;
    let mut best_path = Vec::new();
    let mut scaled_scores = Vec::new();
    let mut legal_paths = Vec::new();
    let mut cur = vec![0usize; seq_len];

    for mut code in 0..total {
        for slot in cur.iter_mut().rev() {
            *slot = code % S;
            code /= S;
        }
        if !grammar.start_allowed(cur[0]) || !grammar.end_allowed(cur[seq_len - 1]) {
            continue;
        }
        if (1..seq_len).any(|t| !grammar.trans_allowed(cur[t - 1], cur[t])) {
            continue;
        }
        let mut sc = f64::from(potentials.start[cur[0]]) + f64::from(emissions[0][cur[0]]);
        for t in 1..seq_len {
            sc += f64::from(potentials.transitions[cur[t - 1]][cur[t]])
                + f64::from(emissions[t][cur[t]]);
        }
        sc += f64::from(potentials.end[cur[seq_len - 1]]);
        if sc > best_score {
            best_score = sc;
            best_path.clone_from(&cur);
        }
        scaled_scores.push(sc / f64::from(temp));
        legal_paths.push(cur.clone());
    }

    let max_sc = scaled_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let z_sum: f64 = scaled_scores.iter().map(|&v| (v - max_sc).exp()).sum();
    let ref_log_z = max_sc + z_sum.ln();
    let mut ref_post = vec![[0.0_f64; S]; seq_len];
    for (p, &sc) in legal_paths.iter().zip(&scaled_scores) {
        let prob = (sc - ref_log_z).exp();
        for (t, &st) in p.iter().enumerate() {
            ref_post[t][st] += prob;
        }
    }
    (best_path, ref_log_z, ref_post)
}

#[test]
fn crf_viterbi_and_forward_backward_match_brute_force_oracle() {
    let grammar = PvTopoGrammar::CANONICAL;
    let mut start_s = [0.0_f32; S];
    let mut end_s = [0.0_f32; S];
    let mut trans_s = [[0.0_f32; S]; S];
    for (u, row) in trans_s.iter_mut().enumerate() {
        if grammar.start_allowed(u) {
            start_s[u] = ((u as f32) * 0.13 - 0.7).sin();
        }
        if grammar.end_allowed(u) {
            end_s[u] = ((u as f32) * 0.19 - 0.3).cos();
        }
        for (v, dst) in row.iter_mut().enumerate() {
            if grammar.trans_allowed(u, v) {
                *dst = (((u * 5 + v * 3) as f32) * 0.21).sin() * 0.6;
            }
        }
    }
    let potentials = CrfPotentials {
        start: &start_s,
        end: &end_s,
        transitions: &trans_s,
    };

    for seq_len in [4usize, 5usize] {
        let mut emissions = vec![[0.0_f32; S]; seq_len];
        for (t, row) in emissions.iter_mut().enumerate() {
            for (s, val) in row.iter_mut().enumerate() {
                *val = (((t * 11 + s * 7) as f32) * 0.31).cos() * 0.9;
            }
        }
        let temp = 0.86_f32;
        let (best_path, ref_log_z, ref_post) =
            brute_force_crf_reference(&emissions, potentials, &grammar, temp);

        let mut crf_scratch = CrfScratch::default();
        let got_path = crf_viterbi_decode(&emissions, potentials, &grammar, &mut crf_scratch)
            .expect("viterbi");
        let (got_post, got_log_z) =
            crf_forward_backward(&emissions, potentials, &grammar, temp, &mut crf_scratch)
                .expect("fb");

        let got_idx: Vec<usize> = got_path.iter().map(|s| s.index()).collect();
        assert_eq!(got_idx, best_path, "Viterbi mismatch for L={seq_len}");
        assert!(
            (f64::from(got_log_z) - ref_log_z).abs() < 1e-4,
            "log_z mismatch for L={seq_len}: got {got_log_z}, ref {ref_log_z}"
        );
        for t in 0..seq_len {
            for s in 0..S {
                let err = (f64::from(got_post[t][s]) - ref_post[t][s]).abs();
                assert!(
                    err < 1e-5,
                    "posterior mismatch at L={seq_len} t={t} s={s}: got {}, ref {}",
                    got_post[t][s],
                    ref_post[t][s]
                );
            }
        }
    }

    let sample_emit = [[0.0_f32; S]; 2];
    let mut crf_scratch = CrfScratch::default();
    for bad_t in [
        0.0_f32,
        -1.0_f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(matches!(
            crf_forward_backward(&sample_emit, potentials, &grammar, bad_t, &mut crf_scratch),
            Err(PvTopoError::InvalidTemperature { regime_idx: 0, .. })
        ));
    }
}

#[test]
fn edge_cases_length_1_4096_dirty_scratch_and_illegal_transitions() {
    let buf1 = tiny_buf(1);
    let buf5 = tiny_buf(5);
    let view1 = buf1.as_view().expect("view1");
    let view5 = buf5.as_view().expect("view5");
    let mut scratch = PvTopoScratch::new();

    // Empty sequence fails closed
    let empty_in = PvTopoInput::from_residues(&[]);
    assert!(matches!(
        infer_pvtopo(&view1, &empty_in, &mut scratch),
        Err(PvTopoError::EmptySequence)
    ));

    // L = 1
    let seq1 = [Residue::M];
    let p1 = infer_pvtopo(&view1, &PvTopoInput::from_residues(&seq1), &mut scratch).expect("L=1");
    assert_eq!(p1.state_path.len(), 1);
    assert!(view1.grammar().start_allowed(p1.state_path[0].index()));
    assert!(view1.grammar().end_allowed(p1.state_path[0].index()));
    assert!(p1.log_z.is_finite());

    // L = 4096 linear scaling + zero illegal or chimeric alpha/beta transitions
    let seq4096: Vec<Residue> = (0..4_096).map(|i| Residue::ALL[i % 20]).collect();
    let p4096 =
        infer_pvtopo(&view1, &PvTopoInput::from_residues(&seq4096), &mut scratch).expect("L=4096");
    assert_eq!(p4096.state_path.len(), 4_096);
    assert_legal_non_chimeric_path(&p4096.state_path, &view1.grammar());
    assert!(p4096.log_z.is_finite());

    // Dirty scratch reuse determinism + K=5 ensemble
    let seq32: Vec<Residue> = (0..32).map(|i| Residue::ALL[(i * 3) % 20]).collect();
    let inp32 = PvTopoInput::from_residues(&seq32).with_coarse_tax(CoarseTaxonomy::Euk);
    let run_a = infer_pvtopo(&view5, &inp32, &mut scratch).expect("run_a");
    let mut fresh_scratch = PvTopoScratch::new();
    let run_b = infer_pvtopo(&view5, &inp32, &mut fresh_scratch).expect("run_b");
    assert_eq!(run_a.state_path, run_b.state_path);
    assert_eq!(run_a.log_z.to_bits(), run_b.log_z.to_bits());
    assert_eq!(run_a.emissions, run_b.emissions);
    assert_legal_non_chimeric_path(&run_a.state_path, &view5.grammar());

    // Pinned regime_override with adversarial_mask_nterm_3d_aa preserves Seq1dMsa3d even when L <= 30
    let seq20: Vec<Residue> = (0..20).map(|i| Residue::ALL[i]).collect();
    let msa_prof = vec![0.05_f32; 20 * PVTOPO_MSA_CHANNELS];
    let has_msa = vec![true; 20];
    let s3d = vec![0.2_f32; 20 * PVTOPO_STRUCT_3D_CHANNELS];
    let has_3d = vec![true; 20];
    let pinned = PvTopoInput::from_residues(&seq20)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa_prof,
            has_msa_col: &has_msa,
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d,
            has_3d_col: &has_3d,
        })
        .with_regime_override(ModalityRegime::Seq1dMsa3d)
        .with_adversarial_mask_nterm_3d_aa(30);
    let pred_pinned = infer_pvtopo(&view1, &pinned, &mut scratch).expect("pinned");
    assert_eq!(pred_pinned.regime, ModalityRegime::Seq1dMsa3d);
    assert!(
        (pred_pinned.temperature - view1.temperatures_f32()[ModalityRegime::Seq1dMsa3d.index()])
            .abs()
            < 1e-7
    );

    // Non-finite feature rejected fail-closed
    let mut bad_msa = msa_prof;
    bad_msa[3] = f32::INFINITY;
    let bad_in = PvTopoInput::from_residues(&seq20).with_msa(PvTopoMsaInput {
        profile_f32: &bad_msa,
        has_msa_col: &has_msa,
    });
    assert!(matches!(
        infer_pvtopo(&view1, &bad_in, &mut scratch),
        Err(PvTopoError::NonFiniteFeature {
            modality: "msa.profile_f32",
            index: 3
        })
    ));
}

fn assert_legal_non_chimeric_path(path: &[CrfState], grammar: &PvTopoGrammar) {
    assert!(!path.is_empty());
    assert!(grammar.start_allowed(path[0].index()));
    assert!(grammar.end_allowed(path[path.len() - 1].index()));
    for w in path.windows(2) {
        assert!(
            grammar.trans_allowed(w[0].index(), w[1].index()),
            "illegal transition {:?} -> {:?}",
            w[0],
            w[1]
        );
    }
    let has_alpha = path.iter().any(|s| s.alpha_tm_orientation().is_some());
    let has_beta = path.iter().any(|s| s.beta_omp_orientation().is_some());
    assert!(
        !(has_alpha && has_beta),
        "chimeric alpha+beta path detected"
    );
}

#[derive(Deserialize)]
struct GoldenFixture {
    fold0_pvtopo: String,
    ensemble_5fold_pvtopo: String,
    cases: Vec<GoldenCase>,
}

#[derive(Deserialize)]
struct GoldenCase {
    case_id: String,
    regime_index: usize,
    seq_len: usize,
    coarse_tax: u8,
    adversarial_mask_nterm_3d_aa: usize,
    aa_u8: Vec<u8>,
    msa_profile_f32: Vec<Vec<f32>>,
    has_msa_col: Vec<f32>,
    struct_3d_f32: Vec<Vec<f32>>,
    has_3d_col: Vec<f32>,
    fold0_ref: GoldenRef,
    ensemble_5fold_ref: GoldenRef,
}

#[derive(Deserialize)]
struct GoldenRef {
    temperature: f32,
    emissions: Vec<Vec<f32>>,
    viterbi_path: Vec<u8>,
    log_z: f32,
    state_posteriors: Vec<Vec<f32>>,
    predicted_class: u8,
    #[serde(default)]
    class_confidence: Option<f32>,
}

fn locate_golden_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("PVAULT_PVTOPO_TEST_DIR") {
        let p = PathBuf::from(dir);
        if p.join("pvtopo01_golden_parity.json").is_file() {
            return Some(p);
        }
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        let cand = anc.join("data/topo-train-runs/stage3");
        if cand.join("pvtopo01_golden_parity.json").is_file() {
            return Some(cand);
        }
    }
    None
}

fn verify_model_against_golden(
    label: &str,
    view: &PvTopoWeightsView<'_>,
    cases: &[GoldenCase],
    pick_ref: fn(&GoldenCase) -> &GoldenRef,
) {
    let mut scratch = PvTopoScratch::new();
    let mut max_emit_err = 0.0_f32;
    let mut max_logz_err = 0.0_f32;
    let mut max_post_err = 0.0_f32;
    let mut max_conf_err = 0.0_f32;

    for case in cases {
        let msa_flat: Vec<f32> = case
            .msa_profile_f32
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let has_msa: Vec<bool> = case.has_msa_col.iter().map(|&v| v > 0.5).collect();
        let s3d_flat: Vec<f32> = case
            .struct_3d_f32
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let has_3d: Vec<bool> = case.has_3d_col.iter().map(|&v| v > 0.5).collect();
        let regime = ModalityRegime::from_index(case.regime_index).expect("valid regime_index");
        let coarse_tax = CoarseTaxonomy::from_u8(case.coarse_tax).expect("valid coarse_tax");

        let inp = PvTopoInput::from_aa_u8(&case.aa_u8)
            .with_msa(PvTopoMsaInput {
                profile_f32: &msa_flat,
                has_msa_col: &has_msa,
            })
            .with_struct_3d(PvTopo3dInput {
                features_f32: &s3d_flat,
                has_3d_col: &has_3d,
            })
            .with_coarse_tax(coarse_tax)
            .with_regime_override(regime)
            .with_adversarial_mask_nterm_3d_aa(case.adversarial_mask_nterm_3d_aa);

        let pred = infer_pvtopo(view, &inp, &mut scratch).expect("golden inference");
        let gold = pick_ref(case);

        assert_eq!(pred.state_path.len(), case.seq_len);
        assert!(
            (pred.temperature - gold.temperature).abs() < 1e-6,
            "{label} {} temperature mismatch",
            case.case_id
        );
        let got_path_u8: Vec<u8> = pred.state_path.iter().map(|&s| s as u8).collect();
        assert_eq!(
            got_path_u8, gold.viterbi_path,
            "{label} {} Viterbi path mismatch",
            case.case_id
        );
        assert_eq!(
            pred.primary_class as u8, gold.predicted_class,
            "{label} {} predicted_class mismatch",
            case.case_id
        );
        if let Some(gold_conf) = gold.class_confidence {
            let conf_err = (pred.class_confidence - gold_conf).abs();
            max_conf_err = max_conf_err.max(conf_err);
            assert!(
                conf_err < 1e-4,
                "{label} {} class_confidence err {conf_err} >= 1e-4 (got {}, ref {gold_conf})",
                case.case_id,
                pred.class_confidence
            );
        }

        let lz_err = (pred.log_z - gold.log_z).abs();
        max_logz_err = max_logz_err.max(lz_err);
        assert!(
            lz_err < 1e-4,
            "{label} {} log_z err {lz_err} >= 1e-4 (got {}, ref {})",
            case.case_id,
            pred.log_z,
            gold.log_z
        );

        for t in 0..case.seq_len {
            for s in 0..S {
                let e_err = (pred.emissions[t][s] - gold.emissions[t][s]).abs();
                let p_err = (pred.state_posteriors[t][s] - gold.state_posteriors[t][s]).abs();
                max_emit_err = max_emit_err.max(e_err);
                max_post_err = max_post_err.max(p_err);
                assert!(
                    e_err < 1e-4,
                    "{label} {} emit[{t}][{s}] err {e_err} >= 1e-4",
                    case.case_id
                );
                assert!(
                    p_err < 1e-4,
                    "{label} {} post[{t}][{s}] err {p_err} >= 1e-4",
                    case.case_id
                );
            }
        }
    }

    eprintln!(
        "[PVTOPO01 GOLDEN PARITY PASS] {label}: cases={}/{}, max |Δ emissions|={max_emit_err:.3e}, max |Δ log_z|={max_logz_err:.3e}, max |Δ posteriors|={max_post_err:.3e}, max |Δ class_conf|={max_conf_err:.3e}",
        cases.len(),
        cases.len()
    );
}

#[test]
fn pytorch_golden_parity_fold0_and_5fold_when_artifacts_present() {
    let Some(dir) = locate_golden_dir() else {
        eprintln!(
            "[PVTOPO01] Skipping real-artifact golden parity test (set PVAULT_PVTOPO_TEST_DIR or mount stage3 artifacts)"
        );
        return;
    };
    let json_text =
        std::fs::read_to_string(dir.join("pvtopo01_golden_parity.json")).expect("read golden json");
    let fixture: GoldenFixture = serde_json::from_str(&json_text).expect("parse golden json");
    assert_eq!(fixture.cases.len(), 8);

    let fold0_raw = std::fs::read(dir.join(&fixture.fold0_pvtopo)).expect("read fold0 pvtopo");
    let fold0_buf = AlignedPvTopoBuf::from_slice(&fold0_raw);
    let fold0_view = fold0_buf.as_view().expect("validate fold0 pvtopo");
    assert_eq!(fold0_view.num_members(), 1);
    verify_model_against_golden("fold0 (K=1)", &fold0_view, &fixture.cases, |c| &c.fold0_ref);

    let ens_raw =
        std::fs::read(dir.join(&fixture.ensemble_5fold_pvtopo)).expect("read 5fold pvtopo");
    let ens_buf = AlignedPvTopoBuf::from_slice(&ens_raw);
    let ens_view = ens_buf.as_view().expect("validate 5fold pvtopo");
    assert_eq!(ens_view.num_members(), 5);
    verify_model_against_golden("5fold (K=5)", &ens_view, &fixture.cases, |c| {
        &c.ensemble_5fold_ref
    });
}

#[test]
fn pvtopo_scratch_shrink_if_oversized_preserves_determinism() {
    let dilations = [1u16, 2, 4, 8, 16, 32];
    let temps = [1.0_f32; 4];
    let buf = build_synthetic_a1_pvtopo_buf(1, 32, 2, &dilations, temps).expect("synthetic");
    let view = buf.as_view().expect("view");

    let long_seq: Vec<Residue> = (0u32..1_200)
        .map(|i| Residue::from_u8((i % 20) as u8).unwrap_or(Residue::A))
        .collect();
    let short_seq: Vec<Residue> = (0u32..64)
        .map(|i| Residue::from_u8((i % 20) as u8).unwrap_or(Residue::A))
        .collect();

    let mut scratch = PvTopoScratch::new();
    let _long_pred =
        infer_pvtopo(&view, &PvTopoInput::from_residues(&long_seq), &mut scratch).expect("long");
    scratch.shrink_if_oversized(256);

    let after_shrink =
        infer_pvtopo(&view, &PvTopoInput::from_residues(&short_seq), &mut scratch).expect("after");
    let mut fresh = PvTopoScratch::new();
    let from_fresh =
        infer_pvtopo(&view, &PvTopoInput::from_residues(&short_seq), &mut fresh).expect("fresh");
    assert_eq!(after_shrink.state_path, from_fresh.state_path);
    assert_eq!(after_shrink.emissions, from_fresh.emissions);
    assert_eq!(after_shrink.state_posteriors, from_fresh.state_posteriors);
    assert!((after_shrink.class_confidence - from_fresh.class_confidence).abs() < 1e-6);
}

#[test]
fn v1_and_v2_header_min_tm_duration_validation_fails_closed() {
    // Valid v1: byte 160 == 0 -> runtime min_tm_duration_aa == 1
    let v1 = tiny_buf(1);
    let v1_view = v1.as_view().expect("v1 valid");
    assert_eq!(v1_view.config().format_version, PVTOPO_VERSION_V1);
    assert_eq!(v1_view.config().min_tm_duration_aa, 1);

    // Corrupted v1: byte 160 != 0 -> InvalidMinTmDuration
    let mut bad_v1 = v1.clone();
    bad_v1.as_bytes_mut()[160] = 10;
    let crc = compute_header_crc32c(&bad_v1.as_bytes()[..PVTOPO_HEADER_BYTES]);
    bad_v1.as_bytes_mut()[60..64].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        bad_v1.validate(),
        Err(PvTopoError::InvalidMinTmDuration {
            version: 1,
            value: 10
        })
    ));

    // Valid v2: min_tm_duration_aa = 10
    let v2 = build_synthetic_a1_pvtopo_buf_v2(
        2,
        16,
        2,
        &[1, 2],
        [0.95, 0.92, 0.88, 0.85],
        PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    )
    .expect("build synthetic v2");
    let v2_view = v2.as_view().expect("v2 valid");
    assert_eq!(v2_view.config().format_version, PVTOPO_VERSION_V2);
    assert_eq!(v2_view.config().min_tm_duration_aa, 10);

    // Invalid v2: min_tm_duration_aa = 0 or 33 -> InvalidMinTmDuration
    for bad_d in [0u8, PVTOPO_MAX_MIN_TM_DURATION_AA + 1] {
        let mut bad_v2 = v2.clone();
        bad_v2.as_bytes_mut()[160] = bad_d;
        let crc = compute_header_crc32c(&bad_v2.as_bytes()[..PVTOPO_HEADER_BYTES]);
        bad_v2.as_bytes_mut()[60..64].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            bad_v2.validate(),
            Err(PvTopoError::InvalidMinTmDuration {
                version: 2,
                value
            }) if value == bad_d
        ));
    }

    // Invalid v2: reserved[95] (byte 161) non-zero -> NonZeroReservedBytes
    let mut bad_res = v2.clone();
    bad_res.as_bytes_mut()[161] = 1;
    let crc = compute_header_crc32c(&bad_res.as_bytes()[..PVTOPO_HEADER_BYTES]);
    bad_res.as_bytes_mut()[60..64].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        bad_res.validate(),
        Err(PvTopoError::NonZeroReservedBytes)
    ));
}

fn path_has_valid_alpha_tm_duration(path: &[usize], min_d: usize) -> bool {
    let mut i = 0usize;
    while i < path.len() {
        let st = path[i];
        if st == CrfState::AlphaTmInToOut.index() || st == CrfState::AlphaTmOutToIn.index() {
            let start = i;
            while i < path.len() && path[i] == st {
                i += 1;
            }
            if i - start < min_d {
                return false;
            }
        } else {
            i += 1;
        }
    }
    true
}

fn classify_path_idx(path: &[usize]) -> usize {
    if path.iter().any(|&s| s == 11 || s == 12) {
        return TopoProteinClass::BetaOmp as usize;
    }
    if path.iter().any(|&s| s == 9 || s == 10) {
        return TopoProteinClass::AlphaTm as usize;
    }
    match path.first().copied() {
        Some(4) => TopoProteinClass::SecSpi as usize,
        Some(5) => TopoProteinClass::SecSpii as usize,
        Some(6) => TopoProteinClass::Tat as usize,
        Some(7) => TopoProteinClass::Mtp as usize,
        Some(8) => TopoProteinClass::Ctp as usize,
        _ => TopoProteinClass::Globular as usize,
    }
}

fn brute_force_crf_reference_with_duration(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    min_d: usize,
    temp: f32,
) -> (Vec<usize>, f64, Vec<[f64; S]>, [f64; 8]) {
    let seq_len = emissions.len();
    let total = S.pow(u32::try_from(seq_len).expect("small L"));
    let mut best_score = f64::NEG_INFINITY;
    let mut best_path = Vec::new();
    let mut scaled_scores = Vec::new();
    let mut legal_paths = Vec::new();
    let mut cur = vec![0usize; seq_len];

    for mut code in 0..total {
        for slot in cur.iter_mut().rev() {
            *slot = code % S;
            code /= S;
        }
        if !grammar.start_allowed(cur[0]) || !grammar.end_allowed(cur[seq_len - 1]) {
            continue;
        }
        if (1..seq_len).any(|t| !grammar.trans_allowed(cur[t - 1], cur[t])) {
            continue;
        }
        if !path_has_valid_alpha_tm_duration(&cur, min_d) {
            continue;
        }
        let mut sc = f64::from(potentials.start[cur[0]]) + f64::from(emissions[0][cur[0]]);
        for t in 1..seq_len {
            sc += f64::from(potentials.transitions[cur[t - 1]][cur[t]])
                + f64::from(emissions[t][cur[t]]);
        }
        sc += f64::from(potentials.end[cur[seq_len - 1]]);
        if sc > best_score {
            best_score = sc;
            best_path.clone_from(&cur);
        }
        scaled_scores.push(sc / f64::from(temp));
        legal_paths.push(cur.clone());
    }

    let max_sc = scaled_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let z_sum: f64 = scaled_scores.iter().map(|&v| (v - max_sc).exp()).sum();
    let ref_log_z = max_sc + z_sum.ln();
    let mut ref_post = vec![[0.0_f64; S]; seq_len];
    let mut ref_cls = [0.0_f64; 8];
    for (p, &sc) in legal_paths.iter().zip(&scaled_scores) {
        let prob = (sc - ref_log_z).exp();
        ref_cls[classify_path_idx(p)] += prob;
        for (t, &st) in p.iter().enumerate() {
            ref_post[t][st] += prob;
        }
    }
    (best_path, ref_log_z, ref_post, ref_cls)
}

#[test]
fn semi_markov_crf_and_class_posteriors_match_bruteforce_for_d2_and_d3() {
    let grammar = PvTopoGrammar::CANONICAL;
    let mut start_s = [0.0_f32; S];
    let mut end_s = [0.0_f32; S];
    let mut trans_s = [[0.0_f32; S]; S];
    for (u, row) in trans_s.iter_mut().enumerate() {
        if grammar.start_allowed(u) {
            start_s[u] = ((u as f32) * 0.17 - 0.5).sin();
        }
        if grammar.end_allowed(u) {
            end_s[u] = ((u as f32) * 0.23 - 0.2).cos();
        }
        for (v, dst) in row.iter_mut().enumerate() {
            if grammar.trans_allowed(u, v) {
                *dst = (((u * 7 + v * 5) as f32) * 0.19).sin() * 0.55;
            }
        }
    }
    let potentials = CrfPotentials {
        start: &start_s,
        end: &end_s,
        transitions: &trans_s,
    };
    let mut scratch = CrfScratch::default();

    for min_d in [1usize, 2usize, 3usize] {
        let seq_len = 5usize;
        let mut emissions = vec![[0.0_f32; S]; seq_len];
        for (t, row) in emissions.iter_mut().enumerate() {
            for (s, val) in row.iter_mut().enumerate() {
                *val = (((t * 13 + s * 9 + min_d * 3) as f32) * 0.29).cos() * 0.85;
            }
        }
        let temp = 0.91_f32;
        let (ref_path, ref_lz, ref_post, ref_cls) =
            brute_force_crf_reference_with_duration(&emissions, potentials, &grammar, min_d, temp);

        let lattice = CrfLattice::with_min_tm_duration(potentials, &grammar, min_d);
        let got_path = crf_viterbi_decode_lattice(&emissions, &lattice, &mut scratch).expect("vit");
        let (got_post, got_lz) =
            crf_forward_backward_lattice(&emissions, &lattice, temp, &mut scratch).expect("fb");
        let got_cls = crf_class_posteriors(&emissions, &lattice, temp).expect("cls");
        let (cls_lz, cls_v) = crf_class_log_partitions(&emissions, &lattice, temp).expect("cls_lz");

        let got_idx: Vec<usize> = got_path.iter().map(|s| s.index()).collect();
        assert_eq!(got_idx, ref_path, "Viterbi mismatch for D={min_d}");
        assert!(
            (f64::from(got_lz) - ref_lz).abs() < 1e-4,
            "log_z mismatch for D={min_d}: got={got_lz}, ref={ref_lz}"
        );
        for t in 0..seq_len {
            let row_sum: f32 = got_post[t].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-5);
            for s in 0..S {
                let err = (f64::from(got_post[t][s]) - ref_post[t][s]).abs();
                assert!(
                    err < 1e-5,
                    "posterior mismatch D={min_d} t={t} s={s}: got={}, ref={}",
                    got_post[t][s],
                    ref_post[t][s]
                );
            }
        }
        let cls_sum: f32 = got_cls.iter().sum();
        assert!((cls_sum - 1.0).abs() < 1e-5, "class posterior sum != 1");
        for c in 0..8 {
            let err = (f64::from(got_cls[c]) - ref_cls[c]).abs();
            assert!(
                err < 1e-5,
                "class posterior mismatch D={min_d} c={c}: got={}, ref={}",
                got_cls[c],
                ref_cls[c]
            );
        }
        // Verify exact partition identity LSE(log Z_c) == log Z_all.
        let max_clz = cls_lz
            .iter()
            .zip(cls_v.iter())
            .filter(|&(_, &v)| v)
            .map(|(&z, _)| f64::from(z))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = cls_lz
            .iter()
            .zip(cls_v.iter())
            .filter(|&(_, &v)| v)
            .map(|(&z, _)| (f64::from(z) - max_clz).exp())
            .sum();
        let lse_cls = max_clz + sum_exp.ln();
        assert!(
            (lse_cls - f64::from(got_lz)).abs() < 1e-4,
            "LSE(log_z_class)={lse_cls} != log_z_all={got_lz}"
        );
    }
}

#[test]
fn semi_markov_d10_blocks_short_tm_spikes_and_preserves_partition_identity() {
    let grammar = PvTopoGrammar::CANONICAL;
    let start_s = [0.0_f32; S];
    let end_s = [0.0_f32; S];
    let mut trans_s = [[0.0_f32; S]; S];
    for (u, row) in trans_s.iter_mut().enumerate() {
        for (v, dst) in row.iter_mut().enumerate() {
            if grammar.trans_allowed(u, v) {
                *dst = if u == v { 0.25 } else { -0.25 };
            }
        }
    }
    let potentials = CrfPotentials {
        start: &start_s,
        end: &end_s,
        transitions: &trans_s,
    };
    let lattice = CrfLattice::with_min_tm_duration(potentials, &grammar, 10);
    let mut scratch = CrfScratch::default();

    // 1. Adversarial 1-aa, 5-aa, and 9-aa massive +50.0 TM spikes MUST NEVER emit a <10-aa helix.
    for spike_len in [1usize, 5usize, 9usize] {
        let mut emit = vec![[-10.0_f32; S]; 60];
        for row in &mut emit[..20] {
            row[CrfState::Outside.index()] = 4.0;
            row[CrfState::Inside.index()] = 1.0;
        }
        for row in &mut emit[20..20 + spike_len] {
            row[CrfState::AlphaTmOutToIn.index()] = 50.0;
            row[CrfState::Inside.index()] = 0.0;
            row[CrfState::Outside.index()] = 0.0;
        }
        for row in &mut emit[20 + spike_len..] {
            row[CrfState::Inside.index()] = 4.0;
            row[CrfState::Outside.index()] = 1.0;
        }
        let path = crf_viterbi_decode_lattice(&emit, &lattice, &mut scratch).expect("vit");
        let meta = decode_path_metadata(
            &path,
            &crf_class_posteriors(&emit, &lattice, 1.0).expect("cls"),
        );
        for span in &meta.alpha_tm_spans {
            let span_len = usize::from(span.end_1based - span.start_1based + 1);
            assert!(
                span_len >= 10,
                "D=10 violated for spike_len={spike_len}: decoded span len {span_len}"
            );
        }
    }

    // 2. A true 10-aa spike decodes cleanly as an exact >= 10-aa TM helix.
    let mut emit10 = vec![[-10.0_f32; S]; 60];
    for row in &mut emit10[..20] {
        row[CrfState::Outside.index()] = 4.0;
    }
    for row in &mut emit10[20..30] {
        row[CrfState::AlphaTmOutToIn.index()] = 20.0;
    }
    for row in &mut emit10[30..] {
        row[CrfState::Inside.index()] = 4.0;
    }
    let path10 = crf_viterbi_decode_lattice(&emit10, &lattice, &mut scratch).expect("vit10");
    let cls10 = crf_class_posteriors(&emit10, &lattice, 1.0).expect("cls10");
    let meta10 = decode_path_metadata(&path10, &cls10);
    assert_eq!(meta10.primary_class, TopoProteinClass::AlphaTm);
    assert_eq!(meta10.alpha_tm_spans.len(), 1);
    assert!(meta10.alpha_tm_spans[0].end_1based - meta10.alpha_tm_spans[0].start_1based + 1 >= 10);
    assert!(meta10.class_confidence > 0.99);

    // 3. Short sequences L < D (including L = 1) have P(AlphaTm) == 0.0 and valid simplex sum == 1.0.
    for short_len in [1usize, 5usize, 9usize] {
        let emit_s = vec![[0.1_f32; S]; short_len];
        let cls = crf_class_posteriors(&emit_s, &lattice, 1.0).expect("short cls");
        assert_eq!(cls[TopoProteinClass::AlphaTm as usize], 0.0);
        let sum: f32 = cls.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "short L={short_len} sum={sum}");
    }

    // 4. Non-canonical custom grammar fails closed in crf_class_posteriors.
    let mut bad_cross = PvTopoGrammar::CANONICAL;
    bad_cross.next_state_masks[9] |= 1 << 11; // illegal AlphaTm -> BetaOmp cross edge
    let bad_lat = CrfLattice::with_min_tm_duration(potentials, &bad_cross, 10);
    assert!(matches!(
        crf_class_posteriors(&emit10, &bad_lat, 1.0),
        Err(PvTopoError::InvalidGrammarMask(_))
    ));

    let mut bad_end = PvTopoGrammar::CANONICAL;
    bad_end.legal_end_mask |= 1 << 4; // illegal SecSpi end state
    let bad_end_lat = CrfLattice::with_min_tm_duration(potentials, &bad_end, 10);
    assert!(matches!(
        crf_class_posteriors(&emit10, &bad_end_lat, 1.0),
        Err(PvTopoError::InvalidGrammarMask(_))
    ));
}
