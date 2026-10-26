//! Bit-Parallel PROSITE Motif Scanner (`pvault_core::search::prosite`).

use crate::biophysics::AaComposition;
use crate::packed::{unpack_3di_at, unpack_residue_at};
use crate::search::syncmer::{SyncmerBucketId, extract_strict_open_syncmers_residues};
use crate::simd::{decode_8_residues_swar, decode_8_state3di_swar};
use crate::types::{CentroidPos, Residue, State3Di};
use core::num::NonZeroU16;

const LANE_LSB_5BIT: u64 = 0x0000_0008_4210_8421;
const LANE_MSB_5BIT: u64 = 0x0000_0084_2108_4210;

#[inline]
const fn packed_8x_5bit_all_below_26(w: u64) -> bool {
    ((w & (w << 1) & ((w << 2) | (w << 3))) & LANE_MSB_5BIT) == 0
}

#[inline]
const fn packed_8x_5bit_has_lane_eq(w: u64, code: u8) -> bool {
    let x = w ^ (code as u64).wrapping_mul(LANE_LSB_5BIT);
    (x.wrapping_sub(LANE_LSB_5BIT) & !x & LANE_MSB_5BIT) != 0
}

/// Compile-time lower bounds on sequence length and canonical amino acid class counts implied by
/// mandatory non-wildcard repetitions in a [`PrositePattern`] (`INV-OPT-DOMAIN-BOUNDS`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MotifCompositionBounds {
    pub min_len: u16,
    pub min_cys: u16,
    pub min_his: u16,
    pub min_pro: u16,
    pub min_gly: u16,
    pub min_trp_tyr: u16,
    pub min_aromatic: u16,
    pub min_acidic: u16,
    pub min_basic: u16,
}

impl MotifCompositionBounds {
    /// Returns `true` if `comp` satisfies all mandatory residue-count lower bounds of this motif.
    #[inline]
    #[must_use]
    pub fn is_satisfied_by(&self, comp: &AaComposition) -> bool {
        if comp.total_len() < u32::from(self.min_len) {
            return false;
        }
        let counts = comp.canonical_counts();
        if counts[Residue::C.as_usize()] < self.min_cys
            || counts[Residue::H.as_usize()] < self.min_his
            || counts[Residue::P.as_usize()] < self.min_pro
            || counts[Residue::G.as_usize()] < self.min_gly
        {
            return false;
        }
        let trp_tyr = counts[Residue::W.as_usize()].saturating_add(counts[Residue::Y.as_usize()]);
        if trp_tyr < self.min_trp_tyr {
            return false;
        }
        let aromatic = trp_tyr.saturating_add(counts[Residue::F.as_usize()]);
        if aromatic < self.min_aromatic {
            return false;
        }
        let acidic = counts[Residue::D.as_usize()].saturating_add(counts[Residue::E.as_usize()]);
        if acidic < self.min_acidic {
            return false;
        }
        let basic = counts[Residue::K.as_usize()]
            .saturating_add(counts[Residue::R.as_usize()])
            .saturating_add(counts[Residue::H.as_usize()]);
        basic >= self.min_basic
    }
}

/// 1-based inclusive motif match coordinate span (`4 bytes`, `size_of::<Option<MotifSpan>>() == 4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MotifSpan {
    pub start_pos: NonZeroU16,
    pub end_pos: NonZeroU16,
}

const _: () = assert!(core::mem::size_of::<MotifSpan>() == 4);
const _: () = assert!(core::mem::size_of::<Option<MotifSpan>>() == 4);

/// Compiled bit-parallel Shift-Or (Baeza-Yates) pattern matcher for PROSITE motifs up to 64 positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrositePattern {
    /// For each residue `0..26`, bit `j` is `0` if position `j` matches that residue, else `1`.
    char_masks: [u64; Residue::COUNT],
    /// Bit `j` is `1` if after matching position `j`, the next state can also epsilon-advance
    /// across optional positions (for variable-length wildcards like `x(2,4)`).
    optional_pos_mask: u64,
    /// Lowest bit of each contiguous `1`-run in `optional_pos_mask` (`opt & !(opt << 1)`),
    /// ensuring at most one carry is injected per optional run during two's-complement carry propagation.
    opt_entry_mask: u64,
    /// Minimum possible match length in residues (`1..=len`).
    min_len: usize,
    /// Pattern length in state bits (`1..=64`).
    len: usize,
    /// Match acceptance bitmask `1u64 << (len - 1)`.
    accept_bit: u64,
    /// Present when position `0` of the pattern matches only a single fixed 5-bit code (`0..26`),
    /// enabling SWAR 5-bit lane and byte-level anchor skipping while `state == !0u64`.
    first_fixed_code: Option<u8>,
    /// Mandatory length and canonical residue class count lower bounds implied by this pattern.
    composition_bounds: MotifCompositionBounds,
    /// Strictly context-free (`t = 2`) 7-mer Open Syncmer buckets extracted from contiguous
    /// fixed literal sub-blocks of length `>= 7`.
    strict_syncmer_anchors: Vec<SyncmerBucketId>,
}

impl PrositePattern {
    /// Compiles a PROSITE motif string (e.g., `"[LIVM]-x(2)-G-{P}-[ST]"` or `"C-x(2,4)-C"`)
    /// into a `PrositePattern`.
    pub fn compile(pattern: &str) -> anyhow::Result<Self> {
        let mut char_masks = [!0u64; Residue::COUNT];
        let mut optional_pos_mask = 0u64;
        let mut pos = 0usize;
        let mut min_len = 0usize;
        let mut first_fixed_code: Option<u8> = None;
        let mut composition_bounds = MotifCompositionBounds::default();
        let mut cur_literal_run: Vec<Residue> = Vec::new();
        let mut strict_syncmer_anchors: Vec<SyncmerBucketId> = Vec::new();
        let mut run_syncmers: Vec<SyncmerBucketId> = Vec::new();

        let trimmed = pattern.trim().trim_matches('-');
        if trimmed.is_empty() {
            anyhow::bail!("Empty PROSITE pattern");
        }

        for token in trimmed.split('-') {
            if token.is_empty() {
                continue;
            }
            let (base, min_rep, max_rep) = parse_token_repetition(token)?;
            if min_rep == 0 || max_rep < min_rep {
                anyhow::bail!("Invalid repetition range ({min_rep}, {max_rep}) in token '{token}'");
            }
            if pos + max_rep > 64 {
                anyhow::bail!("PROSITE pattern exceeds 64-bit Shift-Or state capacity");
            }

            let allowed = parse_residue_class(base)?;
            let mut single_res: Option<Residue> = None;
            let mut allowed_count = 0usize;
            for (aa_idx, &is_ok) in allowed.iter().enumerate() {
                if is_ok {
                    allowed_count += 1;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "aa_idx is in 0..Residue::COUNT (26), which fits in u8"
                    )]
                    if let Some(r) = Residue::from_u8(aa_idx as u8) {
                        single_res = Some(r);
                    }
                }
            }

            if pos == 0
                && allowed_count == 1
                && let Some(fixed_r) = single_res
            {
                first_fixed_code = Some(fixed_r.as_u8());
            }
            accumulate_token_composition_bounds(&mut composition_bounds, &allowed, min_rep);

            if allowed_count == 1
                && min_rep == max_rep
                && let Some(fixed_r) = single_res
            {
                cur_literal_run.extend(core::iter::repeat_n(fixed_r, max_rep));
            } else {
                if cur_literal_run.len() >= 7 {
                    extract_strict_open_syncmers_residues(&cur_literal_run, &mut run_syncmers);
                    strict_syncmer_anchors.extend_from_slice(&run_syncmers);
                }
                cur_literal_run.clear();
            }

            for r in 0..max_rep {
                let bit = 1u64 << (pos + r);
                for (aa_idx, &is_ok) in allowed.iter().enumerate() {
                    if is_ok {
                        char_masks[aa_idx] &= !bit;
                    }
                }
                if r >= min_rep {
                    optional_pos_mask |= bit;
                }
            }
            pos += max_rep;
            min_len += min_rep;
        }

        if cur_literal_run.len() >= 7 {
            extract_strict_open_syncmers_residues(&cur_literal_run, &mut run_syncmers);
            strict_syncmer_anchors.extend_from_slice(&run_syncmers);
        }
        strict_syncmer_anchors.sort_unstable();
        strict_syncmer_anchors.dedup();

        if pos == 0 {
            anyhow::bail!("PROSITE pattern compiled to 0 positions");
        }
        let eff_min_len = min_len.max(1);
        composition_bounds.min_len = u16::try_from(eff_min_len).unwrap_or(u16::MAX);

        Ok(Self {
            char_masks,
            optional_pos_mask,
            opt_entry_mask: optional_pos_mask & !(optional_pos_mask << 1),
            min_len: eff_min_len,
            len: pos,
            accept_bit: 1u64 << (pos - 1),
            first_fixed_code,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    /// Compiles a 3Di structural motif pattern over the 20-state `State3Di` alphabet (`A..=T` plus `x`/`X` wildcard,
    /// `[...]` inclusion brackets, `{...}` exclusion braces, and `(n)` / `(n,m)` bounded quantifiers)
    /// into a bit-parallel Shift-Or `PrositePattern`.
    pub fn compile_3di(pattern: &str) -> anyhow::Result<Self> {
        let mut char_masks = [!0u64; Residue::COUNT];
        let mut optional_pos_mask = 0u64;
        let mut pos = 0usize;
        let mut min_len = 0usize;
        let mut first_fixed_code: Option<u8> = None;

        let trimmed = pattern.trim().trim_matches('-');
        if trimmed.is_empty() {
            anyhow::bail!("Empty 3Di motif pattern");
        }

        for token in trimmed.split('-') {
            if token.is_empty() {
                continue;
            }
            let (base, min_rep, max_rep) = parse_token_repetition(token)?;
            if min_rep == 0 || max_rep < min_rep {
                anyhow::bail!(
                    "Invalid repetition range ({min_rep}, {max_rep}) in 3Di token '{token}'"
                );
            }
            if pos + max_rep > 64 {
                anyhow::bail!("3Di motif pattern exceeds 64-bit Shift-Or state capacity");
            }

            let allowed = parse_3di_class(base)?;
            if pos == 0 {
                let mut single_code: Option<u8> = None;
                let mut count = 0usize;
                for (st_idx, &is_ok) in allowed.iter().enumerate() {
                    if is_ok {
                        count += 1;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "st_idx is in 0..State3Di::COUNT (20), which fits in u8"
                        )]
                        {
                            single_code = Some(st_idx as u8);
                        }
                    }
                }
                if count == 1 {
                    first_fixed_code = single_code;
                }
            }
            for r in 0..max_rep {
                let bit = 1u64 << (pos + r);
                for (st_idx, &is_ok) in allowed.iter().enumerate() {
                    if is_ok {
                        char_masks[st_idx] &= !bit;
                    }
                }
                if r >= min_rep {
                    optional_pos_mask |= bit;
                }
            }
            pos += max_rep;
            min_len += min_rep;
        }

        if pos == 0 {
            anyhow::bail!("3Di motif pattern compiled to 0 positions");
        }
        let eff_min_len = min_len.max(1);

        Ok(Self {
            char_masks,
            optional_pos_mask,
            opt_entry_mask: optional_pos_mask & !(optional_pos_mask << 1),
            min_len: eff_min_len,
            len: pos,
            accept_bit: 1u64 << (pos - 1),
            first_fixed_code,
            composition_bounds: MotifCompositionBounds {
                min_len: u16::try_from(eff_min_len).unwrap_or(u16::MAX),
                ..MotifCompositionBounds::default()
            },
            strict_syncmer_anchors: Vec::new(),
        })
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn min_len(&self) -> usize {
        self.min_len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the compile-time [`MotifCompositionBounds`] for this pattern.
    #[inline]
    #[must_use]
    pub const fn composition_bounds(&self) -> &MotifCompositionBounds {
        &self.composition_bounds
    }

    /// Returns the sorted, deduplicated strictly context-free (`t = 2`) Open Syncmer buckets
    /// extracted from fixed literal runs of length `>= 7` in this pattern.
    #[inline]
    #[must_use]
    pub fn strict_syncmer_anchors(&self) -> &[SyncmerBucketId] {
        &self.strict_syncmer_anchors
    }

    #[inline]
    fn step_state_with_entry(&self, mut state: u64, res: Residue, allow_new_start: bool) -> u64 {
        let shifted = if allow_new_start {
            state << 1
        } else {
            (state << 1) | 1
        };
        state = shifted | self.char_masks[res.as_usize()];
        let opt = self.optional_pos_mask;
        if opt != 0 {
            let newly_entered = ((!state) << 1) & self.opt_entry_mask;
            let can_skip = (opt.wrapping_add(newly_entered) ^ opt) & opt;
            state &= !can_skip;
        }
        state
    }

    #[inline]
    fn step_state(&self, state: u64, res: Residue) -> u64 {
        self.step_state_with_entry(state, res, true)
    }

    #[inline]
    fn step_state_3di(&self, mut state: u64, st: State3Di) -> u64 {
        state = (state << 1) | self.char_masks[st.as_usize()];
        let opt = self.optional_pos_mask;
        if opt != 0 {
            let newly_entered = ((!state) << 1) & self.opt_entry_mask;
            let can_skip = (opt.wrapping_add(newly_entered) ^ opt) & opt;
            state &= !can_skip;
        }
        state
    }

    /// Scans an unpacked `&[Residue]` slice in $O(L)$ branchless bitwise operations, returning
    /// the 0-based ending position of the first match (or `None`).
    #[inline]
    #[must_use]
    pub fn find_first(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.min_len {
            return None;
        }
        let mut state = !0u64;
        let mut i = 0usize;
        if self.optional_pos_mask != 0
            && let Some(first_code) = self.first_fixed_code
        {
            while i < seq.len() {
                if state == !0u64 {
                    if i + self.min_len > seq.len() {
                        return None;
                    }
                    let rel = seq[i..].iter().position(|r| r.as_u8() == first_code)?;
                    i += rel;
                    if i + self.min_len > seq.len() {
                        return None;
                    }
                }
                state = self.step_state(state, seq[i]);
                if (state & self.accept_bit) == 0 {
                    return Some(i);
                }
                i += 1;
            }
            return None;
        }
        while i < seq.len() {
            state = self.step_state(state, seq[i]);
            if (state & self.accept_bit) == 0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Scans an unpacked `&[Residue]` slice in $O(L)$ bitwise operations and returns all
    /// 1-based inclusive [`MotifSpan`] intervals matching the compiled PROSITE pattern.
    #[must_use]
    pub fn find_all_spans(&self, seq: &[Residue]) -> Vec<MotifSpan> {
        let mut spans = Vec::new();
        let mut state = !0u64;
        for (end_idx, &res) in seq.iter().enumerate() {
            state = self.step_state(state, res);
            if (state & self.accept_bit) == 0 {
                let start_idx = if self.min_len == self.len {
                    end_idx.saturating_add(1).saturating_sub(self.len)
                } else {
                    let max_cand = self.len.min(end_idx + 1);
                    let mut resolved_start = end_idx.saturating_add(1).saturating_sub(self.min_len);
                    for cand_len in (self.min_len..=max_cand).rev() {
                        let cand_start = end_idx + 1 - cand_len;
                        let mut sub_state = !0u64;
                        for (offset, &r) in seq[cand_start..=end_idx].iter().enumerate() {
                            sub_state = self.step_state_with_entry(sub_state, r, offset == 0);
                        }
                        if (sub_state & self.accept_bit) == 0 {
                            resolved_start = cand_start;
                            break;
                        }
                    }
                    resolved_start
                };
                if let (Some(start_pos), Some(end_pos)) = (
                    u16::try_from(start_idx.saturating_add(1))
                        .ok()
                        .and_then(NonZeroU16::new),
                    u16::try_from(end_idx.saturating_add(1))
                        .ok()
                        .and_then(NonZeroU16::new),
                ) {
                    spans.push(MotifSpan { start_pos, end_pos });
                }
            }
        }
        spans
    }

    /// Returns `true` if `seq` matches the compiled PROSITE motif anywhere.
    #[inline]
    #[must_use]
    pub fn is_match(&self, seq: &[Residue]) -> bool {
        self.find_first(seq).is_some()
    }

    /// Scans a 5-bit packed centroid buffer directly without allocating a `Vec<Residue>`.
    ///
    /// Uses an unrolled 8-residue (`40-bit` = `5-byte` stride) SWAR Shift-Or inner loop that
    /// accumulates active match states in `hit_acc` and branches only once per 8 residues.
    #[inline]
    #[must_use]
    pub fn is_match_packed(&self, packed: &[u8], len: u16) -> bool {
        let len_usize = usize::from(len);
        if len_usize < self.min_len {
            return false;
        }
        let mut state = !0u64;
        let accept = self.accept_bit;
        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        if self.optional_pos_mask == 0 {
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64
                    && let Some(first_code) = self.first_fixed_code
                    && !packed_8x_5bit_has_lane_eq(w, first_code)
                    && packed_8x_5bit_all_below_26(w)
                {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = (state << 1) | self.char_masks[res.as_usize()];
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len_usize {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < usize::from(len: u16) guarantees idx fits in u16"
                )]
                let pos = idx as u16;
                let Some(res) = unpack_residue_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = (state << 1) | self.char_masks[res.as_usize()];
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        } else {
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64
                    && let Some(first_code) = self.first_fixed_code
                    && !packed_8x_5bit_has_lane_eq(w, first_code)
                    && packed_8x_5bit_all_below_26(w)
                {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = self.step_state(state, res);
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len_usize {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < usize::from(len: u16) guarantees idx fits in u16"
                )]
                let pos = idx as u16;
                let Some(res) = unpack_residue_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = self.step_state(state, res);
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        }
        false
    }

    /// Returns `true` if unpacked `states` matches the compiled 3Di structural motif anywhere.
    #[inline]
    #[must_use]
    pub fn is_match_3di(&self, states: &[State3Di]) -> bool {
        if states.len() < self.min_len {
            return false;
        }
        let mut state = !0u64;
        for &st in states {
            state = self.step_state_3di(state, st);
            if (state & self.accept_bit) == 0 {
                return true;
            }
        }
        false
    }

    /// Scans a 5-bit packed `State3Di` buffer directly without allocating a `Vec<State3Di>`.
    ///
    /// Uses an unrolled 8-state (`40-bit` = `5-byte` stride) SWAR Shift-Or inner loop that
    /// accumulates active match states in `hit_acc` and branches only once per 8 residues.
    #[inline]
    #[must_use]
    pub fn is_match_packed_3di(&self, packed: &[u8], len: usize) -> bool {
        if len < self.min_len {
            return false;
        }
        let mut state = !0u64;
        let accept = self.accept_bit;
        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        if self.optional_pos_mask == 0 {
            while idx + 8 <= len && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if let Some(block) = decode_8_state3di_swar(w) {
                    let mut hit_acc = !0u64;
                    for st in block {
                        state = (state << 1) | self.char_masks[st.as_usize()];
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len {
                let Ok(pos) = u16::try_from(idx) else {
                    return false;
                };
                let Some(st) = unpack_3di_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = (state << 1) | self.char_masks[st.as_usize()];
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        } else {
            while idx + 8 <= len && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if let Some(block) = decode_8_state3di_swar(w) {
                    let mut hit_acc = !0u64;
                    for st in block {
                        state = self.step_state_3di(state, st);
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len {
                let Ok(pos) = u16::try_from(idx) else {
                    return false;
                };
                let Some(st) = unpack_3di_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = self.step_state_3di(state, st);
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        }
        false
    }
}

fn accumulate_token_composition_bounds(
    bounds: &mut MotifCompositionBounds,
    allowed: &[bool; Residue::COUNT],
    min_rep: usize,
) {
    let rep = u16::try_from(min_rep).unwrap_or(u16::MAX);
    let mut any_allowed = false;
    let mut only_cys = true;
    let mut only_his = true;
    let mut only_pro = true;
    let mut only_gly = true;
    let mut only_trp_tyr = true;
    let mut only_aromatic = true;
    let mut only_acidic = true;
    let mut only_basic = true;

    for (idx, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        any_allowed = true;
        if idx != Residue::C.as_usize() {
            only_cys = false;
        }
        if idx != Residue::H.as_usize() {
            only_his = false;
        }
        if idx != Residue::P.as_usize() {
            only_pro = false;
        }
        if idx != Residue::G.as_usize() {
            only_gly = false;
        }
        if idx != Residue::W.as_usize() && idx != Residue::Y.as_usize() {
            only_trp_tyr = false;
        }
        if idx != Residue::F.as_usize()
            && idx != Residue::W.as_usize()
            && idx != Residue::Y.as_usize()
        {
            only_aromatic = false;
        }
        if idx != Residue::D.as_usize() && idx != Residue::E.as_usize() {
            only_acidic = false;
        }
        if idx != Residue::K.as_usize()
            && idx != Residue::R.as_usize()
            && idx != Residue::H.as_usize()
        {
            only_basic = false;
        }
    }
    if !any_allowed {
        return;
    }
    if only_cys {
        bounds.min_cys = bounds.min_cys.saturating_add(rep);
    }
    if only_his {
        bounds.min_his = bounds.min_his.saturating_add(rep);
    }
    if only_pro {
        bounds.min_pro = bounds.min_pro.saturating_add(rep);
    }
    if only_gly {
        bounds.min_gly = bounds.min_gly.saturating_add(rep);
    }
    if only_trp_tyr {
        bounds.min_trp_tyr = bounds.min_trp_tyr.saturating_add(rep);
    }
    if only_aromatic {
        bounds.min_aromatic = bounds.min_aromatic.saturating_add(rep);
    }
    if only_acidic {
        bounds.min_acidic = bounds.min_acidic.saturating_add(rep);
    }
    if only_basic {
        bounds.min_basic = bounds.min_basic.saturating_add(rep);
    }
}

fn parse_token_repetition(token: &str) -> anyhow::Result<(&str, usize, usize)> {
    if let Some(open) = token.find('(') {
        if !token.ends_with(')') {
            anyhow::bail!("Malformed repetition in token '{token}'");
        }
        let base = &token[..open];
        let inner = &token[open + 1..token.len() - 1];
        if let Some((a, b)) = inner.split_once(',') {
            let min_rep: usize = a.trim().parse()?;
            let max_rep: usize = b.trim().parse()?;
            Ok((base, min_rep, max_rep))
        } else {
            let rep: usize = inner.trim().parse()?;
            Ok((base, rep, rep))
        }
    } else {
        Ok((token, 1, 1))
    }
}

fn parse_residue_class(base: &str) -> anyhow::Result<[bool; Residue::COUNT]> {
    if base.eq_ignore_ascii_case("x") {
        return Ok([true; Residue::COUNT]);
    }
    if base.starts_with('[') && base.ends_with(']') {
        let mut mask = [false; Residue::COUNT];
        for b in base[1..base.len() - 1].bytes() {
            let r = Residue::from_ascii(b).ok_or_else(|| {
                anyhow::anyhow!("Invalid residue '{}' in PROSITE bracket", b as char)
            })?;
            mask[r.as_usize()] = true;
        }
        return Ok(mask);
    }
    if base.starts_with('{') && base.ends_with('}') {
        let mut mask = [true; Residue::COUNT];
        for b in base[1..base.len() - 1].bytes() {
            let r = Residue::from_ascii(b).ok_or_else(|| {
                anyhow::anyhow!("Invalid residue '{}' in PROSITE negation", b as char)
            })?;
            mask[r.as_usize()] = false;
        }
        return Ok(mask);
    }
    if base.len() == 1 {
        let r = Residue::from_ascii(base.as_bytes()[0])
            .ok_or_else(|| anyhow::anyhow!("Invalid single residue '{base}' in PROSITE pattern"))?;
        let mut mask = [false; Residue::COUNT];
        mask[r.as_usize()] = true;
        return Ok(mask);
    }
    anyhow::bail!("Unrecognized PROSITE token '{base}'");
}

#[inline]
const fn parse_3di_symbol(b: u8) -> Option<usize> {
    let upper = b.to_ascii_uppercase();
    if upper >= b'A' && upper <= b'T' {
        Some((upper - b'A') as usize)
    } else {
        None
    }
}

fn parse_3di_class(base: &str) -> anyhow::Result<[bool; State3Di::COUNT]> {
    if base.eq_ignore_ascii_case("x") {
        return Ok([true; State3Di::COUNT]);
    }
    if base.starts_with('[') && base.ends_with(']') {
        let inner = &base[1..base.len() - 1];
        if inner.is_empty() {
            anyhow::bail!("Empty 3Di bracket '[]' in motif_3di pattern");
        }
        let mut mask = [false; State3Di::COUNT];
        for b in inner.bytes() {
            let idx = parse_3di_symbol(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{}' in bracket (expected A..=T)",
                    b as char
                )
            })?;
            mask[idx] = true;
        }
        return Ok(mask);
    }
    if base.starts_with('{') && base.ends_with('}') {
        let inner = &base[1..base.len() - 1];
        if inner.is_empty() {
            anyhow::bail!("Empty 3Di negation '{{}}' in motif_3di pattern");
        }
        let mut mask = [true; State3Di::COUNT];
        for b in inner.bytes() {
            let idx = parse_3di_symbol(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{}' in negation (expected A..=T)",
                    b as char
                )
            })?;
            mask[idx] = false;
        }
        return Ok(mask);
    }
    if base.len() == 1 {
        let b = base.as_bytes()[0];
        let idx = parse_3di_symbol(b).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid single 3Di state '{base}' in motif_3di pattern (expected A..=T or x)"
            )
        })?;
        let mut mask = [false; State3Di::COUNT];
        mask[idx] = true;
        return Ok(mask);
    }
    anyhow::bail!("Unrecognized 3Di motif token '{base}'");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack_3di_5bit;

    #[test]
    fn test_compile_and_match_packed_3di() {
        let pat = PrositePattern::compile_3di("A-[BD]-x(2,4)-{P}-T").expect("valid 3Di pattern");
        // Build a 14-state 3Di sequence (> 8 states to exercise 8-state SWAR + scalar tail):
        // S2(C), S2(C), S0(A), S3(D), S5(F), S6(G), S7(H), S1(B), S19(T), S0(A), S0(A), S0(A), S0(A), S0(A)
        let states = [
            State3Di::S2,
            State3Di::S2,
            State3Di::S0,  // A
            State3Di::S3,  // D (matches [BD])
            State3Di::S5,  // x1
            State3Di::S6,  // x2
            State3Di::S7,  // x3
            State3Di::S1,  // B (matches {P}, since P is S15)
            State3Di::S19, // T
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
        ];
        let packed = pack_3di_5bit(&states);
        assert!(pat.is_match_3di(&states));
        assert!(pat.is_match_packed_3di(&packed, states.len()));

        // Replace S1(B) at index 7 with S15(P), which violates {P}
        let mut bad_states = states;
        bad_states[7] = State3Di::S15;
        let bad_packed = pack_3di_5bit(&bad_states);
        assert!(!pat.is_match_3di(&bad_states));
        assert!(!pat.is_match_packed_3di(&bad_packed, bad_states.len()));

        // Verify invalid 3Di characters (U..=Z) are rejected at compile time
        for invalid in ["U-A-B", "A-[UV]-C", "A-{W}-D", "A-Y-B", "A-Z-B"] {
            assert!(
                PrositePattern::compile_3di(invalid).is_err(),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn test_wide_variable_gap_carry_propagation_and_swar_anchor_skip() {
        use crate::packed::pack_residues_5bit;

        // Wide gap x(2,6) requires skipping up to 4 optional slots in a single step (`opt_entry_mask` carry propagation)
        let pat = PrositePattern::compile("C-x(2,6)-H-x(3,5)-C").expect("valid pattern");
        let bounds = pat.composition_bounds();
        assert_eq!(bounds.min_len, 8);
        assert_eq!(bounds.min_cys, 2);
        assert_eq!(bounds.min_his, 1);

        // Test all valid gap combinations (gap1 in 2..=6, gap2 in 3..=5) with a 24-residue A prefix
        // so the 8-residue SWAR anchor-skip fast path is exercised before the first 'C'.
        for gap1 in 0..=8 {
            for gap2 in 0..=7 {
                let mut seq_str = String::from("AAAAAAAAAAAAAAAAAAAAAAAA");
                seq_str.push('C');
                for _ in 0..gap1 {
                    seq_str.push('A');
                }
                seq_str.push('H');
                for _ in 0..gap2 {
                    seq_str.push('A');
                }
                seq_str.push('C');
                seq_str.push_str("AAAAAAAAAA");

                let residues: Vec<Residue> =
                    seq_str.bytes().filter_map(Residue::from_ascii).collect();
                let packed = pack_residues_5bit(&residues);
                let expected = (2..=6).contains(&gap1) && (3..=5).contains(&gap2);
                assert_eq!(
                    pat.is_match(&residues),
                    expected,
                    "is_match failed for gap1={gap1}, gap2={gap2}"
                );
                assert_eq!(
                    pat.is_match_packed(&packed, u16::try_from(residues.len()).unwrap()),
                    expected,
                    "is_match_packed failed for gap1={gap1}, gap2={gap2}"
                );
                assert_eq!(
                    pat.find_first(&residues).is_some(),
                    expected,
                    "find_first failed for gap1={gap1}, gap2={gap2}"
                );
            }
        }
    }
}
