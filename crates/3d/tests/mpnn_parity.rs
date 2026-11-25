//! Offline & Real-Checkpoint `PyTorch` Parity, Zero-Leakage, $SE(3)$ Invariance & Edge-Case Tests
//! for `pvault_3d::mpnn`.

#![expect(
    clippy::expect_used,
    reason = "Integration test assertions use expect on deterministic fixtures"
)]

use pvault_3d::mpnn::{
    AlignedWeightsBuf, MPNN_VOCAB_SIZE, MpnnBackboneInput, MpnnConfig, MpnnFormatError,
    MpnnInputError, MpnnModelKind, MpnnScratch, MpnnSequenceInput, RawMpnnHeader,
    canonical_tied_decoding_order, crc32c_castagnoli, encode_backbone_with_scratch, forward_causal,
    forward_causal_from_encoded, score_sequence_causal_multi_order, score_single_mutants_tied_ddg,
    score_single_mutants_tied_ddg_from_encoded, serialize_mpnn_weights, unconditional_probs,
};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun, synthesize_ideal_backbone};
use pvault_core::types::Residue;
use std::path::{Path, PathBuf};

const TINY_WEIGHTS_BYTES: &[u8] = include_bytes!("fixtures/mpnn_tiny_8_6.pvmpnn");
const GOLDEN_LOGITS_BYTES: &[u8] = include_bytes!("fixtures/mpnn_golden_logits.bin");

struct GoldenModelExpectation {
    model_tag: u32,
    uncond_lp: Vec<[f32; MPNN_VOCAB_SIZE]>,
    causal_lp: Vec<[f32; MPNN_VOCAB_SIZE]>,
    tied_lp: Vec<[f32; MPNN_VOCAB_SIZE]>,
}

struct GoldenCase {
    case_id: u16,
    atoms: Vec<BackboneResidueAtoms>,
    residues: Vec<Residue>,
    chain_ids: Vec<u16>,
    gap_runs: Vec<PolymerGapRun>,
    causal_order: Vec<usize>,
    checked_positions: Vec<usize>,
    expectations: Vec<GoldenModelExpectation>,
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        out
    }

    fn read_u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().expect("u16"))
    }

    fn read_u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().expect("u32"))
    }

    fn read_f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().expect("f32"))
    }

    fn read_lp_table(&mut self, rows: usize) -> Vec<[f32; MPNN_VOCAB_SIZE]> {
        let mut out = Vec::with_capacity(rows);
        for _ in 0..rows {
            let mut row = [0.0_f32; MPNN_VOCAB_SIZE];
            for slot in &mut row {
                *slot = self.read_f32();
            }
            out.push(row);
        }
        out
    }
}

fn parse_golden_cases() -> Vec<GoldenCase> {
    let mut r = BinReader::new(GOLDEN_LOGITS_BYTES);
    assert_eq!(r.take(8), b"PVMPGLD1");
    let num_cases = r.read_u32() as usize;
    let mut cases = Vec::with_capacity(num_cases);
    for _ in 0..num_cases {
        let case_id = r.read_u16();
        let len = usize::from(r.read_u16());
        let n_gaps = usize::from(r.read_u16());
        let n_chk = usize::from(r.read_u16());
        let n_models = usize::from(r.read_u16());
        let _pad = r.read_u16();

        let mut atoms = Vec::with_capacity(len);
        for _ in 0..len {
            let n = [r.read_f32(), r.read_f32(), r.read_f32()];
            let ca = [r.read_f32(), r.read_f32(), r.read_f32()];
            let c = [r.read_f32(), r.read_f32(), r.read_f32()];
            let o = [r.read_f32(), r.read_f32(), r.read_f32()];
            atoms.push(BackboneResidueAtoms {
                n,
                ca,
                c,
                o,
                cb: [0.0; 3],
            });
        }
        let seq_bytes = r.take(len);
        let residues: Vec<Residue> = seq_bytes
            .iter()
            .map(|&code| {
                if code < 20 {
                    Residue::from_u8(code).expect("canonical residue")
                } else {
                    Residue::X
                }
            })
            .collect();
        let chain_ids: Vec<u16> = (0..len).map(|_| r.read_u16()).collect();
        let gap_runs: Vec<PolymerGapRun> = (0..n_gaps)
            .map(|_| PolymerGapRun {
                atom_idx: r.read_u16(),
                missing_residues: r.read_u16(),
            })
            .collect();
        let causal_order: Vec<usize> = (0..len).map(|_| usize::from(r.read_u16())).collect();
        let checked_positions: Vec<usize> = (0..n_chk).map(|_| usize::from(r.read_u16())).collect();

        let mut expectations = Vec::with_capacity(n_models);
        for _ in 0..n_models {
            let model_tag = r.read_u32();
            let uncond_lp = r.read_lp_table(n_chk);
            let causal_lp = r.read_lp_table(n_chk);
            let tied_lp = r.read_lp_table(n_chk);
            expectations.push(GoldenModelExpectation {
                model_tag,
                uncond_lp,
                causal_lp,
                tied_lp,
            });
        }
        cases.push(GoldenCase {
            case_id,
            atoms,
            residues,
            chain_ids,
            gap_runs,
            causal_order,
            checked_positions,
            expectations,
        });
    }
    assert_eq!(r.pos, GOLDEN_LOGITS_BYTES.len());
    cases
}

fn max_abs_diff_checked(
    actual: &[[f32; MPNN_VOCAB_SIZE]],
    checked_positions: &[usize],
    expected: &[[f32; MPNN_VOCAB_SIZE]],
) -> f32 {
    let mut max_err = 0.0_f32;
    for (&pos, exp_row) in checked_positions.iter().zip(expected) {
        let act_row = &actual[pos];
        for (a, e) in act_row.iter().zip(exp_row) {
            let err = (a - e).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

fn resolve_optional_mpnn_weight(filename: &str) -> Option<PathBuf> {
    let candidates = [
        Path::new("/build/data/mpnn").join(filename),
        Path::new("data/mpnn").join(filename),
        Path::new("../data/mpnn").join(filename),
        Path::new("../../data/mpnn").join(filename),
        Path::new("../../../data/mpnn").join(filename),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn offline_tiny_synthetic_pytorch_parity_all_modes() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("valid tiny PVMPNN01");
    let cases = parse_golden_cases();
    let mut scratch = MpnnScratch::new();

    for case in cases.iter().filter(|c| c.case_id <= 1) {
        let bb = MpnnBackboneInput::single_chain(&case.atoms)
            .with_chain_ids(&case.chain_ids)
            .with_gap_runs(&case.gap_runs);
        let seq_in = MpnnSequenceInput::new(bb, &case.residues);

        let uncond = unconditional_probs(&weights, &bb, &mut scratch).expect("unconditional");
        let causal =
            forward_causal(&weights, &seq_in, &case.causal_order, &mut scratch).expect("causal");
        let tied = score_single_mutants_tied_ddg(&weights, &seq_in, &mut scratch).expect("tied");

        let exp = &case.expectations[0];
        let err_u =
            max_abs_diff_checked(&uncond.log_probs, &case.checked_positions, &exp.uncond_lp);
        let err_c =
            max_abs_diff_checked(&causal.log_probs, &case.checked_positions, &exp.causal_lp);
        let err_t = max_abs_diff_checked(&tied.log_probs, &case.checked_positions, &exp.tied_lp);
        assert!(
            err_u < 1e-4,
            "tiny case {} unconditional max |dlogit| = {err_u}",
            case.case_id
        );
        assert!(
            err_c < 1e-4,
            "tiny case {} causal max |dlogit| = {err_c}",
            case.case_id
        );
        assert!(
            err_t < 1e-4,
            "tiny case {} tied_ddg max |dlogit| = {err_t}",
            case.case_id
        );
    }
}

#[test]
fn real_mit_proteinmpnn_and_solublempnn_pytorch_parity_when_weights_present() {
    let cases = parse_golden_cases();
    let mut scratch = MpnnScratch::new();

    for (tag, filename, expected_kind) in [
        (
            1u32,
            "proteinmpnn_v48_020.pvmpnn",
            MpnnModelKind::ProteinMpnn,
        ),
        (
            2u32,
            "solublempnn_v48_020.pvmpnn",
            MpnnModelKind::SolubleMpnn,
        ),
    ] {
        let Some(path) = resolve_optional_mpnn_weight(filename) else {
            eprintln!(
                "[mpnn_parity] Optional weights {filename} not present; skipping real parity test."
            );
            continue;
        };
        let raw = std::fs::read(&path).expect("read pvmpnn");
        let aligned = AlignedWeightsBuf::from_slice(&raw);
        let weights = aligned.as_view().expect("valid real PVMPNN01");
        assert_eq!(weights.model_kind(), expected_kind);
        assert!(weights.attribution().contains("MIT License"));

        let mut worst_u = 0.0_f32;
        let mut worst_c = 0.0_f32;
        let mut worst_t = 0.0_f32;
        for case in cases.iter().filter(|c| c.case_id >= 2) {
            let exp = case
                .expectations
                .iter()
                .find(|e| e.model_tag == tag)
                .expect("model expectation");
            let bb = MpnnBackboneInput::single_chain(&case.atoms)
                .with_chain_ids(&case.chain_ids)
                .with_gap_runs(&case.gap_runs);
            let seq_in = MpnnSequenceInput::new(bb, &case.residues);

            let uncond = unconditional_probs(&weights, &bb, &mut scratch).expect("unconditional");
            let causal = forward_causal(&weights, &seq_in, &case.causal_order, &mut scratch)
                .expect("causal");
            let tied =
                score_single_mutants_tied_ddg(&weights, &seq_in, &mut scratch).expect("tied");

            let eu =
                max_abs_diff_checked(&uncond.log_probs, &case.checked_positions, &exp.uncond_lp);
            let ec =
                max_abs_diff_checked(&causal.log_probs, &case.checked_positions, &exp.causal_lp);
            let et = max_abs_diff_checked(&tied.log_probs, &case.checked_positions, &exp.tied_lp);
            worst_u = worst_u.max(eu);
            worst_c = worst_c.max(ec);
            worst_t = worst_t.max(et);
            assert!(
                eu < 1e-4,
                "{filename} case {} unconditional max |dlogit| = {eu}",
                case.case_id
            );
            assert!(
                ec < 1e-4,
                "{filename} case {} causal max |dlogit| = {ec}",
                case.case_id
            );
            assert!(
                et < 1e-4,
                "{filename} case {} tied_ddg max |dlogit| = {et}",
                case.case_id
            );
        }
        eprintln!(
            "[mpnn_parity] {filename}: max |dlogit| unconditional={worst_u:.2e}, causal={worst_c:.2e}, tied_ddg={worst_t:.2e}"
        );
    }
}

#[test]
fn tied_ddg_has_literal_zero_self_leakage_and_matches_causal_last() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("tiny view");
    let cases = parse_golden_cases();
    let case = &cases[1]; // L = 12, dec_layers = 2
    let mut scratch = MpnnScratch::new();

    let bb = MpnnBackboneInput::single_chain(&case.atoms)
        .with_chain_ids(&case.chain_ids)
        .with_gap_runs(&case.gap_runs);
    let encoded = encode_backbone_with_scratch(&weights, &bb, &mut scratch).expect("encode");
    let base = score_single_mutants_tied_ddg_from_encoded(
        &weights,
        &encoded,
        &case.residues,
        &mut scratch,
    )
    .expect("tied base");

    // 1. Mutating residues[pos] MUST leave log_probs[pos] bitwise unchanged (0.0 self-leakage!).
    for pos in [0usize, 3, 6, 11] {
        let mut mutated = case.residues.clone();
        mutated[pos] = Residue::ALL[(usize::from(case.residues[pos].as_u8()) + 5) % 20];
        let after =
            score_single_mutants_tied_ddg_from_encoded(&weights, &encoded, &mutated, &mut scratch)
                .expect("tied mut");
        for a in 0..MPNN_VOCAB_SIZE {
            assert_eq!(
                base.log_probs[pos][a].to_bits(),
                after.log_probs[pos][a].to_bits(),
                "self-leakage detected at pos={pos}, aa={a}"
            );
        }
    }

    // 2. Direct parity against forward_causal with canonical_tied_decoding_order(L, pos).
    for pos in 0..case.residues.len() {
        let order = canonical_tied_decoding_order(case.residues.len(), pos);
        let causal =
            forward_causal_from_encoded(&weights, &encoded, &case.residues, &order, &mut scratch)
                .expect("causal");
        for a in 0..MPNN_VOCAB_SIZE {
            let diff = (base.log_probs[pos][a] - causal.log_probs[pos][a]).abs();
            assert!(
                diff < 1e-5,
                "tied vs causal-last mismatch at pos={pos}, aa={a}: {diff}"
            );
        }
    }

    // 3. Also test num_dec_layers == 1 specialization directly against causal-last!
    let cfg_1_1 = MpnnConfig {
        hidden_dim: 8,
        pos_emb_dim: 4,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 6,
        num_rbf: 2,
        max_rel_pos: 4,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let lens = pvault_3d::mpnn::format::canonical_tensor_lengths(cfg_1_1);
    let owned: Vec<Vec<f32>> = lens
        .iter()
        .enumerate()
        .map(|(t, &n)| {
            (0..n)
                .map(|k| (((t * 17 + k * 31) % 29) as f32 - 14.0) * 0.03)
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let buf_1_1 = serialize_mpnn_weights(
        cfg_1_1,
        MpnnModelKind::ProteinMpnn,
        &refs,
        "MIT License (1+1 synthetic parity)",
    )
    .expect("serialize 1+1");
    let w_1_1 = buf_1_1.as_view().expect("view 1+1");
    let enc_1_1 = encode_backbone_with_scratch(&w_1_1, &bb, &mut scratch).expect("enc 1+1");
    let tied_1_1 =
        score_single_mutants_tied_ddg_from_encoded(&w_1_1, &enc_1_1, &case.residues, &mut scratch)
            .expect("tied 1+1");
    for pos in 0..case.residues.len() {
        let order = canonical_tied_decoding_order(case.residues.len(), pos);
        let c = forward_causal_from_encoded(&w_1_1, &enc_1_1, &case.residues, &order, &mut scratch)
            .expect("causal 1+1");
        for a in 0..MPNN_VOCAB_SIZE {
            assert!((tied_1_1.log_probs[pos][a] - c.log_probs[pos][a]).abs() < 1e-5);
        }
    }
}

#[test]
fn se3_rigid_rotation_and_translation_invariance_all_modes() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("tiny view");
    let cases = parse_golden_cases();
    let case = &cases[1];

    // Proper right-handed rotation matrix R (det = +1) + large translation T.
    let rot = [
        [0.36_f32, -0.48, 0.80],
        [0.80_f32, 0.60, 0.00],
        [-0.48_f32, 0.64, 0.60],
    ];
    let trans = [127.5_f32, -83.25, 41.75];
    let xform = |p: [f32; 3]| -> [f32; 3] {
        [
            rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + trans[0],
            rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + trans[1],
            rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + trans[2],
        ]
    };
    let rotated: Vec<BackboneResidueAtoms> = case
        .atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: xform(a.n),
            ca: xform(a.ca),
            c: xform(a.c),
            o: xform(a.o),
            cb: xform(a.cb),
        })
        .collect();

    let bb0 = MpnnBackboneInput::single_chain(&case.atoms)
        .with_chain_ids(&case.chain_ids)
        .with_gap_runs(&case.gap_runs);
    let bb1 = MpnnBackboneInput::single_chain(&rotated)
        .with_chain_ids(&case.chain_ids)
        .with_gap_runs(&case.gap_runs);
    let mut scratch = MpnnScratch::new();

    let u0 = unconditional_probs(&weights, &bb0, &mut scratch).expect("u0");
    let u1 = unconditional_probs(&weights, &bb1, &mut scratch).expect("u1");
    let c0 = forward_causal(
        &weights,
        &MpnnSequenceInput::new(bb0, &case.residues),
        &case.causal_order,
        &mut scratch,
    )
    .expect("c0");
    let c1 = forward_causal(
        &weights,
        &MpnnSequenceInput::new(bb1, &case.residues),
        &case.causal_order,
        &mut scratch,
    )
    .expect("c1");
    let t0 = score_single_mutants_tied_ddg(
        &weights,
        &MpnnSequenceInput::new(bb0, &case.residues),
        &mut scratch,
    )
    .expect("t0");
    let t1 = score_single_mutants_tied_ddg(
        &weights,
        &MpnnSequenceInput::new(bb1, &case.residues),
        &mut scratch,
    )
    .expect("t1");

    let all_idx: Vec<usize> = (0..case.residues.len()).collect();
    assert!(max_abs_diff_checked(&u0.log_probs, &all_idx, &u1.log_probs) < 1e-4);
    assert!(max_abs_diff_checked(&c0.log_probs, &all_idx, &c1.log_probs) < 1e-4);
    assert!(max_abs_diff_checked(&t0.log_probs, &all_idx, &t1.log_probs) < 1e-4);
}

#[test]
fn multi_order_mixture_normalization_and_edge_cases() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("tiny view");
    let mut scratch = MpnnScratch::new();

    // 1. Multi-order mixture normalization & bitwise determinism.
    let cases = parse_golden_cases();
    let case = &cases[0];
    let bb = MpnnBackboneInput::single_chain(&case.atoms);
    let seq_in = MpnnSequenceInput::new(bb, &case.residues);
    let m1 = score_sequence_causal_multi_order(&weights, &seq_in, 5, 42, &mut scratch).expect("m1");
    let m2 = score_sequence_causal_multi_order(&weights, &seq_in, 5, 42, &mut scratch).expect("m2");
    assert_eq!(m1.sequence_nll.to_bits(), m2.sequence_nll.to_bits());
    for (r1, r2) in m1.log_probs.iter().zip(&m2.log_probs) {
        let prob_sum: f32 = r1.iter().map(|v| v.exp()).sum();
        assert!(
            (prob_sum - 1.0).abs() < 1e-5,
            "mixture prob sum = {prob_sum}"
        );
        for (a, b) in r1.iter().zip(r2) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // 2. L == 1 single-residue edge case & collinear atoms.
    let single_atom = [BackboneResidueAtoms {
        n: [0.0, 0.0, 0.0],
        ca: [1.5, 0.0, 0.0],
        c: [3.0, 0.0, 0.0], // collinear with N-Ca!
        o: [3.5, 1.0, 0.0],
        cb: [0.0; 3],
    }];
    let single_bb = MpnnBackboneInput::single_chain(&single_atom);
    let single_seq = [Residue::A];
    let single_in = MpnnSequenceInput::new(single_bb, &single_seq);
    let u_one = unconditional_probs(&weights, &single_bb, &mut scratch).expect("L=1 uncond");
    let c_one = forward_causal(&weights, &single_in, &[0], &mut scratch).expect("L=1 causal");
    let t_one =
        score_single_mutants_tied_ddg(&weights, &single_in, &mut scratch).expect("L=1 tied");
    for a in 0..MPNN_VOCAB_SIZE {
        assert!(u_one.log_probs[0][a].is_finite());
        assert!((u_one.log_probs[0][a] - c_one.log_probs[0][a]).abs() < 1e-5);
        assert!((u_one.log_probs[0][a] - t_one.log_probs[0][a]).abs() < 1e-5);
    }

    // 3. Fail-closed degenerate inputs.
    assert_eq!(
        unconditional_probs(
            &weights,
            &MpnnBackboneInput::single_chain(&[]),
            &mut scratch
        )
        .unwrap_err(),
        MpnnInputError::EmptyBackbone
    );
    let mut nan_atoms = single_atom;
    nan_atoms[0].ca[1] = f32::NAN;
    assert_eq!(
        unconditional_probs(
            &weights,
            &MpnnBackboneInput::single_chain(&nan_atoms),
            &mut scratch
        )
        .unwrap_err(),
        MpnnInputError::NonFiniteCoordinate { residue_idx: 0 }
    );
    assert_eq!(
        forward_causal(&weights, &seq_in, &[0, 0, 1, 2, 3], &mut scratch).unwrap_err(),
        MpnnInputError::InvalidDecodingOrder
    );
    assert_eq!(
        score_sequence_causal_multi_order(&weights, &seq_in, 0, 1, &mut scratch).unwrap_err(),
        MpnnInputError::InvalidOrderCount
    );
}

#[test]
fn fail_closed_pvmpnn01_format_and_non_canonical_residues() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("tiny view");
    let mut scratch = MpnnScratch::new();

    // Fail-closed PVMPNN01 header checks (ThermoDdgHead, oversized max_rel_pos, slab overlap).
    let mut thermo = weights_buf.clone();
    let mut hdr: RawMpnnHeader = *bytemuck::from_bytes(&thermo.as_bytes()[..64]);
    hdr.model_kind = MpnnModelKind::ThermoDdgHead as u8;
    hdr.header_crc32c = hdr.compute_header_crc32c();
    thermo.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    assert_eq!(
        thermo.as_view().unwrap_err(),
        MpnnFormatError::UnsupportedModelKindForBackbone(MpnnModelKind::ThermoDdgHead)
    );

    let mut big_rel = weights_buf.clone();
    let mut hdr2: RawMpnnHeader = *bytemuck::from_bytes(&big_rel.as_bytes()[..64]);
    hdr2.max_rel_pos = 2000;
    hdr2.header_crc32c = hdr2.compute_header_crc32c();
    big_rel.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr2));
    assert_eq!(
        big_rel.as_view().unwrap_err(),
        MpnnFormatError::InvalidDimensions
    );

    // Overlapping attribution_offset (re-signed header CRC) must fail InvalidAttribution!
    let mut bad_attr = weights_buf.clone();
    let mut hdr3: RawMpnnHeader = *bytemuck::from_bytes(&bad_attr.as_bytes()[..64]);
    hdr3.attribution_offset = 64;
    hdr3.header_crc32c = hdr3.compute_header_crc32c();
    bad_attr.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr3));
    assert_eq!(
        bad_attr.as_view().unwrap_err(),
        MpnnFormatError::InvalidAttribution
    );

    // Non-zero tail padding byte (with recomputed payload & header CRC) must fail NonZeroReservedBytes!
    let mut bad_tail = weights_buf.clone();
    let last_idx = bad_tail.as_bytes().len() - 1;
    bad_tail.as_bytes_mut()[last_idx] = 0xAA;
    let new_pcrc = crc32c_castagnoli(&bad_tail.as_bytes()[64..]);
    let mut hdr4: RawMpnnHeader = *bytemuck::from_bytes(&bad_tail.as_bytes()[..64]);
    hdr4.crc32c = new_pcrc;
    hdr4.header_crc32c = hdr4.compute_header_crc32c();
    bad_tail.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr4));
    assert_eq!(
        bad_tail.as_view().unwrap_err(),
        MpnnFormatError::NonZeroReservedBytes
    );

    // Verify non-canonical residues (B, Z, J, U, O, X) map cleanly and produce finite log-odds.
    let non_canon = [
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::U,
        Residue::O,
        Residue::X,
    ];
    let angles = [(-1.05_f32, -0.78, core::f32::consts::PI); 6];
    let nc_atoms = synthesize_ideal_backbone(&non_canon, &angles);
    let nc_out = score_single_mutants_tied_ddg(
        &weights,
        &MpnnSequenceInput::new(MpnnBackboneInput::single_chain(&nc_atoms), &non_canon),
        &mut scratch,
    )
    .expect("non-canonical");
    assert!(nc_out.wt_tokens.iter().all(|&t| t == 20));
    assert!(nc_out.ddg_log_odds.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn fail_closed_legacy_v1_and_k_eff_mismatch() {
    let weights_buf = AlignedWeightsBuf::from_slice(TINY_WEIGHTS_BYTES);
    let weights = weights_buf.as_view().expect("tiny view");
    let mut scratch = MpnnScratch::new();

    // Legacy v1 header version (re-signed CRC) must fail closed with UnsupportedVersion(1).
    let mut legacy_v1 = weights_buf.clone();
    let mut hdr5: RawMpnnHeader = *bytemuck::from_bytes(&legacy_v1.as_bytes()[..64]);
    hdr5.version = 1;
    hdr5.header_crc32c = hdr5.compute_header_crc32c();
    legacy_v1.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr5));
    assert_eq!(
        legacy_v1.as_view().unwrap_err(),
        MpnnFormatError::UnsupportedVersion(1)
    );

    // Cross-k_neighbors encoded backbone mismatch (k=6 encoded vs k=4 weights, same hidden_dim=8)
    // must fail closed rather than silently evaluating against the wrong k-NN graph.
    let cases = parse_golden_cases();
    let c1 = &cases[1]; // L = 12
    let bb12 = MpnnBackboneInput::single_chain(&c1.atoms);
    let enc_k6 = encode_backbone_with_scratch(&weights, &bb12, &mut scratch).expect("encode k=6");
    assert_eq!(enc_k6.len(), 12);
    assert_eq!(enc_k6.k_eff(), 6);
    assert_eq!(enc_k6.hidden_dim(), 8);
    let cfg_k4 = MpnnConfig {
        hidden_dim: 8,
        pos_emb_dim: 4,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let lens_k4 = pvault_3d::mpnn::format::canonical_tensor_lengths(cfg_k4);
    let zeros_k4: Vec<Vec<f32>> = lens_k4.iter().map(|&n| vec![0.0_f32; n]).collect();
    let refs_k4: Vec<&[f32]> = zeros_k4.iter().map(Vec::as_slice).collect();
    let buf_k4 = serialize_mpnn_weights(
        cfg_k4,
        MpnnModelKind::ProteinMpnn,
        &refs_k4,
        "MIT License (k=4 mismatch test)",
    )
    .expect("serialize k=4");
    let w_k4 = buf_k4.as_view().expect("view k=4");
    assert_eq!(
        score_single_mutants_tied_ddg_from_encoded(&w_k4, &enc_k6, &c1.residues, &mut scratch)
            .unwrap_err(),
        MpnnInputError::LengthMismatch {
            field: "k_eff",
            expected: 4,
            actual: 6,
        }
    );
}
