//! Hardware-accelerated FIPS 180-4 SHA-256 block compression (`SHA-NI` / `ARMv8 SHA2` / scalar).

// ============================================================================
// Hardware-Accelerated FIPS 180-4 SHA-256 Block Compression
// ============================================================================

/// FIPS 180-4 SHA-256 round constants `K[0..64]`.
pub const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Portable `const` scalar FIPS 180-4 64-byte block compression reference.
#[inline]
pub const fn sha256_compress_block_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut sched = [0u32; 64];
    let mut idx = 0usize;
    while idx < 16 {
        let base = idx * 4;
        sched[idx] = u32::from_be_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
        idx += 1;
    }
    while idx < 64 {
        let prev15 = sched[idx - 15];
        let prev2 = sched[idx - 2];
        let sig0 = prev15.rotate_right(7) ^ prev15.rotate_right(18) ^ (prev15 >> 3);
        let sig1 = prev2.rotate_right(17) ^ prev2.rotate_right(19) ^ (prev2 >> 10);
        sched[idx] = sched[idx - 16]
            .wrapping_add(sig0)
            .wrapping_add(sched[idx - 7])
            .wrapping_add(sig1);
        idx += 1;
    }

    let mut reg = *state;
    let mut round = 0usize;
    while round < 64 {
        let s1 = reg[4].rotate_right(6) ^ reg[4].rotate_right(11) ^ reg[4].rotate_right(25);
        let ch = (reg[4] & reg[5]) ^ ((!reg[4]) & reg[6]);
        let temp1 = reg[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[round])
            .wrapping_add(sched[round]);
        let s0 = reg[0].rotate_right(2) ^ reg[0].rotate_right(13) ^ reg[0].rotate_right(22);
        let maj = (reg[0] & reg[1]) ^ (reg[0] & reg[2]) ^ (reg[1] & reg[2]);
        let temp2 = s0.wrapping_add(maj);

        reg[7] = reg[6];
        reg[6] = reg[5];
        reg[5] = reg[4];
        reg[4] = reg[3].wrapping_add(temp1);
        reg[3] = reg[2];
        reg[2] = reg[1];
        reg[1] = reg[0];
        reg[0] = temp1.wrapping_add(temp2);
        round += 1;
    }

    let mut lane = 0usize;
    while lane < 8 {
        state[lane] = state[lane].wrapping_add(reg[lane]);
        lane += 1;
    }
}

/// Compresses `blocks.len() / 64` consecutive 64-byte blocks into `state` using runtime CPU
/// feature dispatch (`x86_64` `SHA-NI` + `SSE4.1`, `aarch64` / AWS Graviton `sha2`, or scalar fallback).
#[inline]
pub fn sha256_compress_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    let full_len = blocks.len() & !63;
    if full_len == 0 {
        return;
    }
    let blocks = &blocks[..full_len];

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: Runtime feature detection just confirmed `sha` and `sse4.1` (which implies
            // `ssse3` and `sse2`) are supported by the CPU. `blocks.len()` is a non-zero multiple of 64.
            unsafe {
                sha256_compress_blocks_x86_shani(state, blocks);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: Runtime feature detection just confirmed ARMv8 `sha2` (and baseline `neon`)
            // are supported by the CPU. `blocks.len()` is a non-zero multiple of 64.
            unsafe {
                sha256_compress_blocks_aarch64_sha2(state, blocks);
            }
            return;
        }
    }

    sha256_compress_blocks_scalar(state, blocks);
}

/// Scalar multi-block helper over a byte slice whose length is a multiple of 64.
#[inline]
pub fn sha256_compress_blocks_scalar(state: &mut [u32; 8], blocks: &[u8]) {
    let mut offset = 0usize;
    while offset + 64 <= blocks.len() {
        let mut block = [0u8; 64];
        block.copy_from_slice(&blocks[offset..offset + 64]);
        sha256_compress_block_scalar(state, &block);
        offset += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3,sse2")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary byte alignment"
)]
pub(super) unsafe fn sha256_compress_blocks_x86_shani(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_blend_epi16, _mm_loadu_si128, _mm_set_epi64x,
        _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32, _mm_shuffle_epi8,
        _mm_shuffle_epi32, _mm_storeu_si128,
    };

    let bswap_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);

    // Load initial state: state[0..4] = [A, B, C, D], state[4..8] = [E, F, G, H]
    // SAFETY: `state` is a valid `&mut [u32; 8]` (`32` initialized bytes = two 16-byte `__m128i` vectors).
    let (s0, s1) = unsafe {
        let ptr = state.as_ptr().cast::<__m128i>();
        (_mm_loadu_si128(ptr), _mm_loadu_si128(ptr.add(1)))
    };
    let tmp = _mm_shuffle_epi32(s0, 0xB1); // [B, A, D, C]
    let efgh = _mm_shuffle_epi32(s1, 0x1B); // [H, G, F, E]
    let mut abef = _mm_alignr_epi8(tmp, efgh, 8); // [F, E, B, A]
    let mut cdgh = _mm_blend_epi16(efgh, tmp, 0xF0); // [H, G, D, C]

    let k_base = SHA256_K.as_ptr().cast::<__m128i>();
    let mut offset = 0usize;

    macro_rules! rounds4 {
        ($abef:ident, $cdgh:ident, $msg:ident, $k_idx:expr) => {{
            // SAFETY: `$k_idx` is in `0..16`, so `k_base.add($k_idx)` reads 16 bytes inside `SHA256_K` (`64 * 4 = 256` bytes).
            let k_vec = unsafe { _mm_loadu_si128(k_base.add($k_idx)) };
            let mut wk = _mm_add_epi32($msg, k_vec);
            $cdgh = _mm_sha256rnds2_epu32($cdgh, $abef, wk);
            wk = _mm_shuffle_epi32(wk, 0x0E);
            $abef = _mm_sha256rnds2_epu32($abef, $cdgh, wk);
        }};
    }

    macro_rules! schedule4 {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $abef:ident, $cdgh:ident, $k_idx:expr) => {{
            rounds4!($abef, $cdgh, $m0, $k_idx);
            $m0 = _mm_sha256msg1_epu32($m0, $m1);
            let t = _mm_alignr_epi8($m3, $m2, 4);
            $m0 = _mm_add_epi32($m0, t);
            $m0 = _mm_sha256msg2_epu32($m0, $m3);
        }};
    }

    while offset + 64 <= blocks.len() {
        let abef_save = abef;
        let cdgh_save = cdgh;

        // SAFETY: `offset + 64 <= blocks.len()` guarantees 64 readable bytes (`4 * 16` bytes) at `blk_ptr`.
        let (mut m0, mut m1, mut m2, mut m3) = unsafe {
            let blk_ptr = blocks.as_ptr().add(offset).cast::<__m128i>();
            (
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(1)), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(2)), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(3)), bswap_mask),
            )
        };

        schedule4!(m0, m1, m2, m3, abef, cdgh, 0);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 1);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 2);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 3);
        schedule4!(m0, m1, m2, m3, abef, cdgh, 4);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 5);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 6);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 7);
        schedule4!(m0, m1, m2, m3, abef, cdgh, 8);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 9);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 10);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 11);

        rounds4!(abef, cdgh, m0, 12);
        rounds4!(abef, cdgh, m1, 13);
        rounds4!(abef, cdgh, m2, 14);
        rounds4!(abef, cdgh, m3, 15);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
        offset += 64;
    }

    // Unpack [F, E, B, A] and [H, G, D, C] back into [A, B, C, D] and [E, F, G, H]
    let t0 = _mm_shuffle_epi32(abef, 0x1B); // [A, B, E, F]
    let t1 = _mm_shuffle_epi32(cdgh, 0xB1); // [G, H, C, D]
    let out0 = _mm_blend_epi16(t0, t1, 0xF0); // [A, B, C, D]
    let out1 = _mm_alignr_epi8(t1, t0, 8); // [E, F, G, H]

    // SAFETY: `state` is a valid `&mut [u32; 8]` (`32` writable bytes = two 16-byte `__m128i` vectors).
    unsafe {
        let ptr = state.as_mut_ptr().cast::<__m128i>();
        _mm_storeu_si128(ptr, out0);
        _mm_storeu_si128(ptr.add(1), out1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[expect(
    clippy::too_many_lines,
    reason = "Unrolled 64-round ARMv8 Cryptography Extension sha2 pipeline keeps message schedule in NEON registers"
)]
pub(super) unsafe fn sha256_compress_blocks_aarch64_sha2(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::aarch64::{
        vaddq_u32, vld1q_u8, vld1q_u32, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    // SAFETY: `state` has 8 initialized `u32` elements (`32` bytes).
    let (mut abcd, mut efgh) =
        unsafe { (vld1q_u32(state.as_ptr()), vld1q_u32(state.as_ptr().add(4))) };
    let k_ptr = SHA256_K.as_ptr();
    let mut offset = 0usize;

    macro_rules! arm_rounds4 {
        ($abcd:ident, $efgh:ident, $msg:ident, $k_idx:expr) => {{
            // SAFETY: `$k_idx * 4 + 4 <= 64`, so reading 4 `u32`s from `SHA256_K` is strictly in-bounds.
            let k_vec = unsafe { vld1q_u32(k_ptr.add($k_idx * 4)) };
            let wk = vaddq_u32($msg, k_vec);
            let prev_abcd = $abcd;
            $abcd = vsha256hq_u32($abcd, $efgh, wk);
            $efgh = vsha256h2q_u32($efgh, prev_abcd, wk);
        }};
    }

    macro_rules! arm_schedule4 {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $abcd:ident, $efgh:ident, $k_idx:expr) => {{
            arm_rounds4!($abcd, $efgh, $m0, $k_idx);
            $m0 = vsha256su0q_u32($m0, $m1);
            $m0 = vsha256su1q_u32($m0, $m2, $m3);
        }};
    }

    while offset + 64 <= blocks.len() {
        let abcd_save = abcd;
        let efgh_save = efgh;

        // SAFETY: `offset + 64 <= blocks.len()` guarantees 64 readable bytes at `blocks.as_ptr().add(offset)`.
        let (mut m0, mut m1, mut m2, mut m3) = unsafe {
            let p = blocks.as_ptr().add(offset);
            (
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48)))),
            )
        };

        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 0);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 1);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 2);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 3);
        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 4);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 5);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 6);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 7);
        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 8);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 9);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 10);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 11);

        arm_rounds4!(abcd, efgh, m0, 12);
        arm_rounds4!(abcd, efgh, m1, 13);
        arm_rounds4!(abcd, efgh, m2, 14);
        arm_rounds4!(abcd, efgh, m3, 15);

        abcd = vaddq_u32(abcd, abcd_save);
        efgh = vaddq_u32(efgh, efgh_save);
        offset += 64;
    }

    // SAFETY: `state` has 8 writable `u32` elements (`32` bytes).
    unsafe {
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}
