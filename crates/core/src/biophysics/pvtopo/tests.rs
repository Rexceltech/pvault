//! Unit, Corruption, 23-ch `biophys_1d`, 3-ch PSSM Profile, Brute-Force 23/18-State Semi-Markov
//! CRF, Decoupled `Loc10MemAssocHead` & Non-Vacuous `< 1e-4` Golden Parity Tests for `PVTOPO05`
//! (`pvault_core::biophysics::pvtopo::tests`).

use super::*;
use crate::sha256::Sha256Hasher;
use crate::types::Residue;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
const S_STATE18: usize = PVTOPO_NUM_STATE18_STATES;
const S_CANON: usize = PVTOPO_NUM_CRF_STATES;
const S_CS: usize = PVTOPO_NUM_CS_STATES;
const LOC10_N: usize = PVTOPO_NUM_LOC_CLASSES;
const MEM4_N: usize = PVTOPO_NUM_MEM_ASSOC;

fn tiny_buf(num_members: u8) -> AlignedPvTopoBuf {
    build_synthetic_pvtopo05_buf(num_members, 32, 2, &[1, 2], [0.95, 0.92, 0.88, 0.85])
        .expect("build synthetic PVTOPO05")
}

fn recompute_payload_and_header_checksums(buf: &mut AlignedPvTopoBuf) {
    let payload = &buf.as_bytes()[PVTOPO_HEADER_BYTES..];
    let pay_crc = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let pay_sha = sha.finalize_raw();
    let bytes = buf.as_bytes_mut();
    bytes[40..44].copy_from_slice(&pay_crc.to_le_bytes());
    bytes[48..80].copy_from_slice(&pay_sha);
    let hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    bytes[PVTOPO_HEADER_CRC_OFFSET..PVTOPO_HEADER_CRC_END].copy_from_slice(&hdr_crc.to_le_bytes());
}

fn recompute_header_crc_only(buf: &mut AlignedPvTopoBuf) {
    let bytes = buf.as_bytes_mut();
    let hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    bytes[PVTOPO_HEADER_CRC_OFFSET..PVTOPO_HEADER_CRC_END].copy_from_slice(&hdr_crc.to_le_bytes());
}

fn ascii_to_aa_u8(seq: &str) -> Vec<u8> {
    seq.bytes()
        .map(|b| {
            let idx = Residue::from_ascii(b).map_or(20, Residue::as_usize);
            u8::try_from(idx.min(20)).expect("<= 20 fits u8")
        })
        .collect()
}

#[test]
fn header_fail_closed_on_magic_flags_dtype_arch_temps_and_reserved() {
    let valid = tiny_buf(2);
    let proof = valid.validate().expect("valid PVTOPO05 buffer validates");
    let view = PvTopoWeightsView::from_validated_bytes(valid.as_bytes(), proof)
        .expect("O(1) borrow from validated proof");
    assert_eq!(view.num_members(), 2);
    assert_eq!(view.config().channels, 32);
    assert_eq!(view.config().num_blocks, 2);
    assert_eq!(view.config().min_tm_duration_aa, 15);
    assert_eq!(view.config().global_ctx_block_mask, 0x02);
    assert_eq!(
        view.config().loc_head_bottleneck,
        usize::from(PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK)
    );
    assert!(view.member(0).expect("m0").gru.is_none());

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

    // Reject legacy PVTOPO01 and PVTOPO04 magic fail-closed.
    for legacy in [b"PVTOPO01", b"PVTOPO04"] {
        let mut bad_magic = valid.clone();
        bad_magic.as_bytes_mut()[0..8].copy_from_slice(legacy);
        assert!(matches!(
            bad_magic.validate(),
            Err(PvTopoError::InvalidMagic(m)) if &m == legacy
        ));
    }

    // Header CRC bit-flip
    let mut flip_hdr = valid.clone();
    flip_hdr.as_bytes_mut()[424] ^= 1;
    assert!(matches!(
        flip_hdr.validate(),
        Err(PvTopoError::HeaderCrcMismatch { .. })
    ));

    // Missing canonical flag bit and unknown high flag bit
    for bad_flag in [0x001Fu32, PVTOPO_V5_VALID_FLAGS_MASK | (1 << 11)] {
        let mut bad = valid.clone();
        bad.as_bytes_mut()[424..428].copy_from_slice(&bad_flag.to_le_bytes());
        recompute_header_crc_only(&mut bad);
        assert!(matches!(
            bad.validate(),
            Err(PvTopoError::UnsupportedFlags(f)) if f == bad_flag
        ));
    }

    // Reject unsupported weight_dtype (int8 = 1)
    let mut bad_dtype = valid.clone();
    bad_dtype.as_bytes_mut()[463] = 1;
    recompute_header_crc_only(&mut bad_dtype);
    assert!(matches!(
        bad_dtype.validate(),
        Err(PvTopoError::UnsupportedWeightDtype(1))
    ));

    // Reject non-zero reserved[48]
    let mut bad_res = valid.clone();
    bad_res.as_bytes_mut()[470] = 0xAA;
    recompute_header_crc_only(&mut bad_res);
    assert!(matches!(
        bad_res.validate(),
        Err(PvTopoError::NonZeroReservedBytes)
    ));

    // Reject legacy arch_id=2 and A1V2Loc10 with bigru_hidden != 0
    let mut bad_arch = valid.clone();
    bad_arch.as_bytes_mut()[12..16].copy_from_slice(&2u32.to_le_bytes());
    recompute_header_crc_only(&mut bad_arch);
    assert!(matches!(
        bad_arch.validate(),
        Err(PvTopoError::UnsupportedArchId(2))
    ));

    let mut bad_bigru = valid.clone();
    bad_bigru.as_bytes_mut()[448..450].copy_from_slice(&16u16.to_le_bytes());
    recompute_header_crc_only(&mut bad_bigru);
    assert!(matches!(
        bad_bigru.validate(),
        Err(PvTopoError::InvalidDimensions(_))
    ));

    // Reject out-of-range / NaN temperatures across all 3 tables (offsets 80, 96, 256)
    for (offset, bad_val, expected_table) in [
        (80usize, 0.25_f32, TemperatureTableKind::Crf),
        (96 + 4 * 17, 4.5_f32, TemperatureTableKind::Loc10),
        (256 + 4 * 9, f32::NAN, TemperatureTableKind::MemAssoc4),
    ] {
        let mut bad_t = valid.clone();
        bad_t.as_bytes_mut()[offset..offset + 4].copy_from_slice(&bad_val.to_le_bytes());
        recompute_header_crc_only(&mut bad_t);
        assert!(matches!(
            bad_t.validate(),
            Err(PvTopoError::InvalidTemperature { table, .. }) if table == expected_table
        ));
    }

    // Reject loc_head_bottleneck == 0
    let mut bad_lbn = valid;
    bad_lbn.as_bytes_mut()[462] = 0;
    recompute_header_crc_only(&mut bad_lbn);
    assert!(matches!(
        bad_lbn.validate(),
        Err(PvTopoError::InvalidDimensions(_))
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
    // Last tensor is loc_head.mem_fc2.bias ([4] f32 = 16 B padded to 64 B -> last 48 B tail pad).
    bad_pad.as_bytes_mut()[end_len - 1] = 0xFF;
    recompute_payload_and_header_checksums(&mut bad_pad);
    assert!(matches!(
        bad_pad.validate(),
        Err(PvTopoError::NonZeroTailPadding { .. })
    ));
}

#[test]
fn biophys_1d_23ch_matches_exact_formulas_motifs_and_bounds() {
    // Sequence containing v4 motifs + v5 trafficking motifs:
    // - Tat SRRFL (0..5), Lipobox LAGC (6..10), AxA AFA+A (11..15), L19 core (16..35), C-term beta YAWAF
    let seq_str = "SRRFLKLAGCGAFAALLLLLLLLLLLLLLLLLLLLAYAWAF";
    let aa = ascii_to_aa_u8(seq_str);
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
    let core = &rows[25];
    assert!(core[0] > 0.7);
    assert!((core[1] - (3.8_f32 / 4.5_f32)).abs() < 1e-5);
    assert_eq!(rows[13][13], 1.0);
    assert_eq!(rows[9][15], 1.0);
    assert_eq!(rows[0][16], 1.0);

    // Ch 18: ER retention [KH]DEL$ = 1.0 and KXKXX$ = 0.75
    let er_kdel = compute_biophys_1d_features(&ascii_to_aa_u8("MAAAAAKDEL"));
    let (er_rows, _) = er_kdel.as_chunks::<BIOPHYS_1D_CHANNELS>();
    assert_eq!(er_rows[5][18], 0.0);
    for row in &er_rows[6..10] {
        assert_eq!(row[18], 1.0);
    }
    let er_kxk = compute_biophys_1d_features(&ascii_to_aa_u8("MAAAAKAKAA"));
    let (kxk_rows, _) = er_kxk.as_chunks::<BIOPHYS_1D_CHANNELS>();
    assert_eq!(kxk_rows[4][18], 0.0);
    for row in &kxk_rows[5..10] {
        assert_eq!(row[18], 0.75);
    }

    // Ch 19: PTS1 (SKL$ = 1.0) + N-term PTS2 (RLxxxxxHL = 0.75)
    let pts_aa = ascii_to_aa_u8("MRLAAAAAHLAAAAAAAAASKL");
    let pts_f = compute_biophys_1d_features(&pts_aa);
    let (pts_rows, _) = pts_f.as_chunks::<BIOPHYS_1D_CHANNELS>();
    for row in &pts_rows[1..10] {
        assert_eq!(row[19], 0.75);
    }
    for row in &pts_rows[pts_aa.len() - 3..] {
        assert_eq!(row[19], 1.0);
    }

    // Ch 20: Monopartite cNLS (+1.0) & CRM1 NES (-0.75)
    let nls_nes_aa = ascii_to_aa_u8("MAKKRKAAALAALAAALALAA");
    let nn_f = compute_biophys_1d_features(&nls_nes_aa);
    let (nn_rows, _) = nn_f.as_chunks::<BIOPHYS_1D_CHANNELS>();
    for row in &nn_rows[2..6] {
        assert_eq!(row[20], 1.0);
    }
    assert_eq!(nn_rows[9][20], -0.75);

    // Ch 21: GPI-anchor omega-site + hydrophobic C-tail (L >= 20)
    let gpi_aa = ascii_to_aa_u8("MAAAAGASAAALLLLLLLLLLLLLLL");
    let gpi_f = compute_biophys_1d_features(&gpi_aa);
    let (gpi_rows, _) = gpi_f.as_chunks::<BIOPHYS_1D_CHANNELS>();
    assert!(
        gpi_rows[5][21] > 0.9,
        "omega site G-A-S should score near 1.0"
    );
    assert!(
        (gpi_rows[gpi_aa.len() - 1][21] - 0.5).abs() < 1e-5,
        "hydrophobic poly-L tail should score 0.5 * 1.0"
    );

    // Ch 22: SPase-I +1 Proline blocker
    let pro_f = compute_biophys_1d_features(&ascii_to_aa_u8("MAPA"));
    let (pro_rows, _) = pro_f.as_chunks::<BIOPHYS_1D_CHANNELS>();
    assert_eq!(pro_rows[0][22], 0.0);
    assert_eq!(pro_rows[1][22], 1.0);
    assert_eq!(pro_rows[2][22], 0.0);
    assert_eq!(pro_rows[3][22], 0.0);
}

#[test]
fn pssm_profile_3ch_gating_parity_balance_and_conservation_cliff() {
    let n = 24usize;
    let mut msa = vec![0.0_f32; n * PVTOPO_MSA_CHANNELS];
    let mut has_msa = vec![true; n];

    // 1. Constant hydrophobicity profile (pure Leucine) with asymmetric missing columns:
    //    parity-balanced beta-moment MUST be exact 0.0 everywhere!
    for j in 0..n {
        msa[j * PVTOPO_MSA_CHANNELS + 9] = 1.0; // L = index 9
        msa[j * PVTOPO_MSA_CHANNELS + 20] = 0.05; // gap_frac
        msa[j * PVTOPO_MSA_CHANNELS + 21] = if j < 12 { 0.2 } else { 0.8 }; // entropy cliff at 12
    }
    has_msa[4] = false;
    has_msa[6] = false;

    let pssm = compute_pssm_profile_features(&msa, &has_msa);
    let (rows, _) = pssm.as_chunks::<PSSM_PROFILE_CHANNELS>();
    for (i, row) in rows.iter().enumerate() {
        assert!(
            row[1].abs() < 1e-12,
            "constant hydrophobicity with missing cols must yield ~0.0 beta-moment at {i}, got {}",
            row[1]
        );
    }
    // Center of poly-L window (i = 12, valid, >= 10 valid cols) has strongly positive PSSM-Hessa
    assert!(rows[12][0] > 0.7);
    // Invalid column (i = 4) must emit exact 0.0 for Hessa & beta-moment
    assert_eq!(rows[4][0], 0.0);
    // Conservation cliff at i = 12: mean_right(0.8) - mean_left(0.2) == +0.6
    assert!((rows[12][2] - 0.6).abs() < 1e-5);
    // Near N-term (i = 2): n_left = 2 < 4 -> exact 0.0
    assert_eq!(rows[2][2], 0.0);

    // 2. Alternating hydrophobic (I=7, H=1.38) / hydrophilic (R=14, H=-2.53) -> strong beta-moment
    let mut alt_msa = vec![0.0_f32; n * PVTOPO_MSA_CHANNELS];
    let alt_has = vec![true; n];
    for j in 0..n {
        let aa_col = if (j & 1) == 0 { 7 } else { 14 };
        alt_msa[j * PVTOPO_MSA_CHANNELS + aa_col] = 1.0;
        alt_msa[j * PVTOPO_MSA_CHANNELS + 21] = 0.5;
    }
    let alt_pssm = compute_pssm_profile_features(&alt_msa, &alt_has);
    let (alt_rows, _) = alt_pssm.as_chunks::<PSSM_PROFILE_CHANNELS>();
    // |1.38 - (-2.53)| / 3.0 = 3.91 / 3.0 -> clamped to 1.0
    assert!((alt_rows[10][1] - 1.0).abs() < 1e-5);
}

#[test]
fn feature_builder_encodes_87ch_pssm_tax6_and_continuous_neff() {
    let seq: Vec<Residue> = (0..20).map(|i| Residue::ALL[i % 20]).collect();
    let mut msa_prof = vec![0.0_f32; seq.len() * PVTOPO_MSA_CHANNELS];
    for j in 0..seq.len() {
        msa_prof[j * PVTOPO_MSA_CHANNELS + 9] = 1.0; // Leucine
        msa_prof[j * PVTOPO_MSA_CHANNELS + 21] = if j < 10 { 0.1 } else { 0.9 };
    }
    let has_msa = vec![true; seq.len()];
    let s3d_prof = vec![0.25_f32; seq.len() * PVTOPO_STRUCT_3D_CHANNELS];
    let has_3d = vec![true; seq.len()];

    let inp = PvTopoInput::from_residues(&seq)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa_prof,
            has_msa_col: &has_msa,
            n_eff: 7.0, // log2(1 + 7) / 6.0 = 0.5
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d_prof,
            has_3d_col: &has_3d,
        })
        .with_lineage_tax6(LineageTax6::EukPlastid)
        .with_adversarial_mask_nterm_3d_aa(1);

    let mut dst = Vec::new();
    let len = build_features_into(&inp, ModalityRegime::Seq1dMsa3d, &mut dst).expect("build 87ch");
    assert_eq!(len, seq.len());
    assert_eq!(dst.len(), seq.len() * PVTOPO_FEATURE_DIM);

    // Ch 43 = continuous neff_to_confidence(7.0) == 0.5
    assert!((dst[43] - 0.5).abs() < 1e-6);
    // Ch 44..47 = PSSM features populated (pos 10 has cliff +0.8 & positive Hessa dG)
    assert!(dst[10 * PVTOPO_FEATURE_DIM + 44] > 0.7);
    assert!((dst[10 * PVTOPO_FEATURE_DIM + 46] - 0.8).abs() < 1e-5);
    // Ch 47..53 = 3D (pos 0 masked by adversarial guard, pos 1 has_3d = 1.0 at ch 52)
    for &val in &dst[47..53] {
        assert_eq!(val, 0.0);
    }
    assert_eq!(dst[PVTOPO_FEATURE_DIM + 52], 1.0);
    // Ch 53..59 = LineageTax6::EukPlastid (index 2 => ch 55)
    for t in 0..seq.len() {
        for k in 0..6 {
            let expected = if k == 2 { 1.0 } else { 0.0 };
            assert_eq!(dst[t * PVTOPO_FEATURE_DIM + 53 + k], expected);
        }
    }

    // Zero n_eff must gate off PSSM channels (strictly matching export_pvtopo.py)
    let inp_zero_neff = PvTopoInput::from_residues(&seq).with_msa(PvTopoMsaInput {
        profile_f32: &msa_prof,
        has_msa_col: &has_msa,
        n_eff: 0.0,
    });
    let mut dst_z = Vec::new();
    build_features_into(&inp_zero_neff, ModalityRegime::Seq1dMsa, &mut dst_z).expect("zero neff");
    for t in 0..seq.len() {
        for ch in 44..47 {
            assert_eq!(dst_z[t * PVTOPO_FEATURE_DIM + ch], 0.0);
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
) -> (Vec<LatentCrfState>, f32, Vec<[f32; S_STATE18]>, [f32; 8]) {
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

    let mut marg18 = vec![[0.0_f64; S_STATE18]; seq_len];
    let mut cls_w = [0.0_f64; 8];
    for (p, sc) in &legal_paths {
        let w = (sc * inv_t - max_sc).exp() / z_sum;
        let canon: Vec<CrfState> = p.iter().map(|&s| LATENT23_TO_CANON13[s]).collect();
        for (t, &l23) in p.iter().enumerate() {
            marg18[t][LATENT23_TO_STATE18[l23].index()] += w;
        }
        let dummy = [0.0_f32; 8];
        let meta = decode_path_metadata(&canon, &dummy);
        cls_w[meta.primary_class as usize] += w;
    }

    let marg18_f32: Vec<[f32; S_STATE18]> = marg18
        .into_iter()
        .map(|row| std::array::from_fn(|i| f64_to_f32_test(row[i])))
        .collect();
    let cls_f32: [f32; 8] = std::array::from_fn(|i| f64_to_f32_test(cls_w[i]));
    (best_path, log_z, marg18_f32, cls_f32)
}

#[test]
fn latent23_and_state18_crf_match_brute_force_for_d1_and_d3() {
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
        let (got_marg18, got_lz) =
            crf_forward_backward_state18_lattice(&emissions, &lattice, temp, &mut scratch)
                .expect("fb18");
        let got_cls = crf_class_posteriors(&emissions, &lattice, temp).expect("cls");
        let (cls_lz, cls_v) = crf_class_log_partitions(&emissions, &lattice, temp).expect("cls_lz");

        let (ref_path, ref_lz, ref_marg18, ref_cls) =
            brute_force_23state_crf(&emissions, potentials, &grammar, temp, d_min);

        assert_eq!(got_path, ref_path, "Viterbi mismatch for D={d_min}");
        assert!((got_lz - ref_lz).abs() < 1e-4);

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
        assert!((f64_to_f32_test(lse_c) - got_lz).abs() < 1e-4);

        let (c13, cs5) = collapse_state18_marginals_to_canon13(&got_marg18);
        for t in 0..emissions.len() {
            let sum18: f32 = got_marg18[t].iter().sum();
            let sum13: f32 = c13[t].iter().sum();
            assert!((sum18 - 1.0).abs() < 1e-4);
            assert!((sum13 - 1.0).abs() < 1e-4);
            // Exact Body + CS -> Canon13 conservation
            assert!(
                (c13[t][CrfState::SecSpi.index()]
                    - (got_marg18[t][State18::SecSpiBody.index()] + cs5[t][0]))
                    .abs()
                    < 1e-6
            );
            for s in 0..S_STATE18 {
                assert!(
                    (got_marg18[t][s] - ref_marg18[t][s]).abs() < 1e-4,
                    "marg18[{t}][{s}] mismatch for D={d_min}"
                );
            }
        }
        for c in 0..8 {
            assert!((got_cls[c] - ref_cls[c]).abs() < 1e-4);
        }
        let (p13, p18) =
            crf_posterior_viterbi_state18(&got_marg18, d_min, &mut scratch).expect("pv18");
        assert_eq!(p13, collapse_state18_path_to_canon13(&p18));
    }
}

#[test]
fn loc10_tax_mask_bigru_global_ctx_and_scratch_reuse() {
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

    // L=1 edge case: W_eff = 1
    let seq1 = [Residue::M];
    let p1 = infer_pvtopo(&view1, &PvTopoInput::from_residues(&seq1), &mut scratch).expect("L=1");
    assert_eq!(p1.state_path.len(), 1);
    assert_eq!(p1.state18_path.len(), 1);
    assert_eq!(p1.cs_posteriors.len(), 1);
    for (c, span) in p1.loc10.motif_spans.iter().enumerate() {
        if p1.loc10.probs[c] >= PVTOPO_LOC_MOTIF_THRESHOLD {
            let sp = span.expect("emitted span for L=1");
            assert_eq!((sp.start_1based, sp.end_1based), (1, 1));
            assert!((sp.attention_mass - 1.0).abs() < 1e-4);
        } else {
            assert!(span.is_none());
        }
    }

    // Taxonomy zero-masking across EukNonPlastid (Plastid=0) & BacGramNeg (7 organelles=0)
    let seq64: Vec<Residue> = (0..64).map(|i| Residue::ALL[i % 20]).collect();
    let euk_p = infer_pvtopo(
        &view5,
        &PvTopoInput::from_residues(&seq64).with_lineage_tax6(LineageTax6::EukNonPlastid),
        &mut scratch,
    )
    .expect("euk");
    assert_eq!(euk_p.loc10.prob(SubcellularCompartment::Plastid), 0.0);
    assert!(
        euk_p
            .loc10
            .motif_span(SubcellularCompartment::Plastid)
            .is_none()
    );

    let bac_p = infer_pvtopo(
        &view5,
        &PvTopoInput::from_residues(&seq64).with_lineage_tax6(LineageTax6::BacGramNeg),
        &mut scratch,
    )
    .expect("bac");
    for comp in [
        SubcellularCompartment::Nucleus,
        SubcellularCompartment::Mitochondrion,
        SubcellularCompartment::Plastid,
        SubcellularCompartment::Er,
        SubcellularCompartment::Golgi,
        SubcellularCompartment::LysosomeVacuole,
        SubcellularCompartment::Peroxisome,
    ] {
        assert_eq!(bac_p.loc10.prob(comp), 0.0);
        assert!(bac_p.loc10.motif_span(comp).is_none());
    }
    let _top2 = bac_p.loc10.top_compartments(0.0, 2);
    let (_prim_kind, prim_p) = bac_p.mem_assoc4.primary();
    assert!((0.0..=1.0).contains(&prim_p));

    // Optional A1V2BiGruLoc10 + PVTOPO_FLAG_LOC10_GLOBAL_CTX synthetic round-trip
    let mut bigru_spec = SyntheticPvTopo05Spec::canonical(2, 32, 2, &[1, 2], [1.0; 4]);
    bigru_spec.bigru_hidden = 16;
    bigru_spec.use_loc_global_ctx = true;
    let bigru_buf = build_synthetic_pvtopo05_from_spec(&bigru_spec).expect("build BiGRU+gctx");
    let bigru_view = bigru_buf.as_view().expect("view BiGRU");
    assert_eq!(bigru_view.config().arch_id, PvTopoArchId::A1V2BiGruLoc10);
    assert!(bigru_view.config().use_loc_global_ctx());
    let bg_pred = infer_pvtopo(
        &bigru_view,
        &PvTopoInput::from_residues(&seq64).with_lineage_tax6(LineageTax6::EukPlastid),
        &mut scratch,
    )
    .expect("BiGRU infer");
    assert_eq!(bg_pred.state_path.len(), 64);

    // Scratch reuse + shrink_if_oversized determinism
    let seq256: Vec<Residue> = (0..256).map(|i| Residue::ALL[i % 20]).collect();
    let inp256 = PvTopoInput::from_residues(&seq256).with_lineage_tax6(LineageTax6::BacGramPos);
    let run_a = infer_pvtopo(&view5, &inp256, &mut scratch).expect("run_a");
    let mut fresh = PvTopoScratch::new();
    let run_b = infer_pvtopo(&view5, &inp256, &mut fresh).expect("run_b");
    assert_eq!(run_a.state_path, run_b.state_path);
    assert_eq!(run_a.state18_path, run_b.state18_path);
    assert_eq!(run_a.emissions, run_b.emissions);
    assert_eq!(run_a.loc10, run_b.loc10);
    assert_eq!(run_a.mem_assoc4, run_b.mem_assoc4);

    scratch.shrink_if_oversized(64);
    let seq24 = &seq256[..24];
    let after =
        infer_pvtopo(&view1, &PvTopoInput::from_residues(seq24), &mut scratch).expect("s24");
    let mut fresh2 = PvTopoScratch::new();
    let fresh_r =
        infer_pvtopo(&view1, &PvTopoInput::from_residues(seq24), &mut fresh2).expect("f24");
    assert_eq!(after.state18_path, fresh_r.state18_path);
    assert_eq!(after.loc10, fresh_r.loc10);
}

#[derive(Debug, Deserialize)]
struct GoldenRefV5 {
    temperature: f32,
    log_z: f32,
    predicted_class: u8,
    class_confidence: f32,
    class_posteriors: Vec<f32>,
    viterbi_path: Vec<u8>,
    viterbi_path_state18: Vec<u8>,
    #[serde(default)]
    viterbi_path_latent23: Vec<u8>,
    emissions: Vec<Vec<f32>>,
    state_posteriors: Vec<Vec<f32>>,
    cs_posteriors: Vec<Vec<f32>>,
    loc10_probs: Vec<f32>,
    mem_assoc4_probs: Vec<f32>,
    motif_spans: Vec<Option<[u32; 2]>>,
}

#[derive(Debug, Deserialize)]
struct GoldenCaseV5 {
    case_id: String,
    seq_len: usize,
    regime_index: usize,
    lineage_tax6: u8,
    n_eff: f32,
    #[serde(default)]
    adversarial_mask_nterm_3d_aa: usize,
    aa_u8: Vec<u8>,
    msa_profile_f32: Vec<Vec<f32>>,
    has_msa_col: Vec<f32>,
    struct_3d_f32: Vec<Vec<f32>>,
    has_3d_col: Vec<f32>,
    fold0_ref: GoldenRefV5,
    ensemble_5fold_ref: GoldenRefV5,
}

#[derive(Debug, Deserialize)]
struct GoldenFixtureV5 {
    format: String,
    fold0_pvtopo: String,
    ensemble_5fold_pvtopo: String,
    cases: Vec<GoldenCaseV5>,
}

/// Resolves the PVTOPO05 golden parity JSON cleanly without hardcoded host/container paths:
/// 1. If `PVAULT_PVTOPO05_GOLDEN_JSON` is set (non-empty), fails closed if missing.
/// 2. Else walks `CARGO_MANIFEST_DIR` ancestors for `data/topo-train-runs/v5-phase-d-5fold/pvtopo05_golden_parity.json`.
/// 3. Returns `None` ONLY when env var is unset AND no ancestor fixture exists (clean OSS CI).
fn locate_pvtopo05_golden() -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("PVAULT_PVTOPO05_GOLDEN_JSON")
        && !raw.is_empty()
    {
        let pb = PathBuf::from(raw);
        assert!(
            pb.is_file(),
            "PVAULT_PVTOPO05_GOLDEN_JSON='{}' does not exist (fail-closed parity gate)",
            pb.display()
        );
        return Some(pb);
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        let cand = anc.join("data/topo-train-runs/v5-phase-d-5fold/pvtopo05_golden_parity.json");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[derive(Default)]
struct GoldenParityMaxErrs {
    emit: f32,
    logz: f32,
    post13: f32,
    cs5: f32,
    cls8: f32,
    loc10: f32,
    mem4: f32,
}

fn assert_golden_per_residue_tensors(
    label: &str,
    case: &GoldenCaseV5,
    pred: &PvTopoPrediction,
    gold: &GoldenRefV5,
    errs: &mut GoldenParityMaxErrs,
) {
    for t in 0..case.seq_len {
        for s in 0..S_LATENT {
            let err = (pred.emissions[t][s] - gold.emissions[t][s]).abs();
            errs.emit = errs.emit.max(err);
            assert!(err < 1e-4, "{label} {} emit[{t}][{s}]={err}", case.case_id);
        }
        for s in 0..S_CANON {
            let err = (pred.state_posteriors[t][s] - gold.state_posteriors[t][s]).abs();
            errs.post13 = errs.post13.max(err);
            assert!(
                err < 1e-4,
                "{label} {} post13[{t}][{s}]={err}",
                case.case_id
            );
        }
        for s in 0..S_CS {
            let err = (pred.cs_posteriors[t][s] - gold.cs_posteriors[t][s]).abs();
            errs.cs5 = errs.cs5.max(err);
            assert!(err < 1e-4, "{label} {} cs5[{t}][{s}]={err}", case.case_id);
        }
    }
}

fn verify_one_pvtopo05_golden_case(
    label: &str,
    view: &PvTopoWeightsView<'_>,
    case: &GoldenCaseV5,
    gold: &GoldenRefV5,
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
    let tax6 = LineageTax6::from_u8(case.lineage_tax6).expect("tax6");

    let inp = PvTopoInput::from_aa_u8(&case.aa_u8)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa_flat,
            has_msa_col: &has_msa,
            n_eff: case.n_eff,
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d_flat,
            has_3d_col: &has_3d,
        })
        .with_lineage_tax6(tax6)
        .with_regime_override(regime)
        .with_adversarial_mask_nterm_3d_aa(case.adversarial_mask_nterm_3d_aa);

    let pred = infer_pvtopo(view, &inp, scratch).expect("pvtopo05 golden infer");
    assert!((pred.temperature - gold.temperature).abs() < 1e-6);
    assert_eq!(pred.primary_class as u8, gold.predicted_class);
    assert!((pred.class_confidence - gold.class_confidence).abs() < 1e-4);

    let got_canon: Vec<u8> = pred.state_path.iter().map(|&s| s as u8).collect();
    assert_eq!(
        got_canon, gold.viterbi_path,
        "{label} {} canon13",
        case.case_id
    );
    let got_s18: Vec<u8> = pred.state18_path.iter().map(|&s| s as u8).collect();
    assert_eq!(
        got_s18, gold.viterbi_path_state18,
        "{label} {} state18",
        case.case_id
    );
    if !gold.viterbi_path_latent23.is_empty() {
        let got_lat: Vec<u8> = pred.latent_state_path.iter().map(|&s| s as u8).collect();
        assert_eq!(
            got_lat, gold.viterbi_path_latent23,
            "{label} {} latent23",
            case.case_id
        );
    }

    let got_spans: Vec<Option<[u32; 2]>> = pred
        .loc10
        .motif_spans
        .iter()
        .map(|opt| opt.map(|sp| [sp.start_1based, sp.end_1based]))
        .collect();
    assert_eq!(
        got_spans, gold.motif_spans,
        "{label} {} motif_spans",
        case.case_id
    );

    for (c, &ref_p) in gold.class_posteriors.iter().enumerate().take(8) {
        let err = (pred.class_posteriors[c] - ref_p).abs();
        errs.cls8 = errs.cls8.max(err);
        assert!(err < 1e-4, "{label} {} cls[{c}] err {err}", case.case_id);
    }
    for (c, &ref_p) in gold.loc10_probs.iter().enumerate().take(LOC10_N) {
        let err = (pred.loc10.probs[c] - ref_p).abs();
        errs.loc10 = errs.loc10.max(err);
        assert!(err < 1e-4, "{label} {} loc10[{c}] err {err}", case.case_id);
    }
    for (m, &ref_p) in gold.mem_assoc4_probs.iter().enumerate().take(MEM4_N) {
        let err = (pred.mem_assoc4.probs[m] - ref_p).abs();
        errs.mem4 = errs.mem4.max(err);
        assert!(err < 1e-4, "{label} {} mem4[{m}] err {err}", case.case_id);
    }
    let lz_err = (pred.log_z - gold.log_z).abs();
    errs.logz = errs.logz.max(lz_err);
    assert!(lz_err < 1e-4, "{label} {} log_z err {lz_err}", case.case_id);
    assert_golden_per_residue_tensors(label, case, &pred, gold, errs);
}

fn verify_pvtopo05_golden_cases(
    label: &str,
    view: &PvTopoWeightsView<'_>,
    cases: &[GoldenCaseV5],
    pick: fn(&GoldenCaseV5) -> &GoldenRefV5,
) {
    assert_eq!(cases.len(), 8, "expected 8 golden parity cases");
    let mut scratch = PvTopoScratch::new();
    let mut errs = GoldenParityMaxErrs::default();
    for case in cases {
        verify_one_pvtopo05_golden_case(label, view, case, pick(case), &mut scratch, &mut errs);
    }
    eprintln!(
        "[PVTOPO05 golden parity {label}] cases=8/8 exact_viterbi=8/8 exact_state18=8/8 exact_motif_spans=8/8 \
         max|d_emit|={:.3e} max|d_logz|={:.3e} max|d_post13|={:.3e} max|d_cs5|={:.3e} \
         max|d_cls8|={:.3e} max|d_loc10|={:.3e} max|d_mem4|={:.3e}",
        errs.emit, errs.logz, errs.post13, errs.cs5, errs.cls8, errs.loc10, errs.mem4
    );
}

#[test]
fn pvtopo05_golden_parity_when_fixture_present() {
    let Some(json_path) = locate_pvtopo05_golden() else {
        return;
    };
    let dir = json_path.parent().expect("parent");
    let raw = std::fs::read_to_string(&json_path).expect("read golden json");
    let fixture: GoldenFixtureV5 = serde_json::from_str(&raw).expect("parse golden json");
    assert_eq!(fixture.format, "PVTOPO05_GOLDEN_PARITY_V1");

    let fold0_path = dir.join(&fixture.fold0_pvtopo);
    assert!(
        fold0_path.is_file(),
        "missing companion fold0 binary '{}'",
        fold0_path.display()
    );
    let fold0_buf = AlignedPvTopoBuf::from_slice(&std::fs::read(&fold0_path).expect("read fold0"));
    let fold0_view = fold0_buf.as_view().expect("view fold0");
    verify_pvtopo05_golden_cases("fold0", &fold0_view, &fixture.cases, |c| &c.fold0_ref);

    let ens5_path = dir.join(&fixture.ensemble_5fold_pvtopo);
    assert!(
        ens5_path.is_file(),
        "missing companion ensemble_5fold binary '{}'",
        ens5_path.display()
    );
    let ens5_bytes = std::fs::read(&ens5_path).expect("read ens5");
    let ens5_buf = AlignedPvTopoBuf::from_slice(&ens5_bytes);
    let ens5_view = ens5_buf.as_view().expect("view ens5");
    verify_pvtopo05_golden_cases("ensemble_5fold", &ens5_view, &fixture.cases, |c| {
        &c.ensemble_5fold_ref
    });

    // Also verify staged data/models/pvtopo05_5fold.pvtopo when present alongside data/topo-train-runs/.
    if let Some(data_dir) = dir.parent().and_then(Path::parent) {
        let models_ens5 = data_dir.join("models/pvtopo05_5fold.pvtopo");
        if models_ens5.is_file() {
            let staged_bytes =
                std::fs::read(&models_ens5).expect("read staged models/pvtopo05_5fold.pvtopo");
            assert_eq!(
                staged_bytes, ens5_bytes,
                "staged models/pvtopo05_5fold.pvtopo differs from run artifact"
            );
        }
    }
}
