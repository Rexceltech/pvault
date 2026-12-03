//! Unidirectional 64-state Shift-Or (Baeza-Yates) bit-parallel automaton.

use super::{ParsedMotifToken, Residue, SmallClassCodes, State3Di};

/// Maximum number of unanchored branches packed into a single 64-bit [`MultiBranchShiftOr`] word
/// (used both for [`super::PrositePattern`] alternations up to `MAX_MOTIF_BRANCHES = 8` and for
/// catalog anchorless/liability batch words up to 16 short motifs per `u64` word).
pub(super) const MAX_PACKED_SHIFT_OR_BRANCHES: usize = 16;

/// Unidirectional 64-state Shift-Or (Baeza-Yates) automaton with two-stage two's-complement carry
/// propagation supporting arbitrary bounded `[0..=m]` and `[n..=m]` quantifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ShiftOrAutomaton {
    pub(super) char_masks: [u64; Residue::COUNT],
    pub(super) start_entry_mask: u64,
    pub(super) opt_mask_0: u64,
    pub(super) opt_entry_0: u64,
    pub(super) opt_mask_1: u64,
    pub(super) opt_entry_1: u64,
    pub(super) min_len: usize,
    pub(super) len: usize,
    pub(super) accept_bit: u64,
}

impl ShiftOrAutomaton {
    pub(super) fn from_tokens(tokens: &[ParsedMotifToken]) -> anyhow::Result<Self> {
        let mut char_masks = [!0u64; Residue::COUNT];
        let mut start_entry_mask = 1u64;
        let mut prefix_all_optional = true;
        let mut opt_mask_0 = 0u64;
        let mut opt_entry_0 = 0u64;
        let mut opt_mask_1 = 0u64;
        let mut opt_entry_1 = 0u64;
        let mut pos = 0usize;
        let mut min_len = 0usize;

        for token in tokens {
            let tok_min = token.quantifier.min_usize();
            let tok_max = token.quantifier.max_usize();
            if tok_max == 0 || tok_max < tok_min {
                anyhow::bail!("Invalid repetition range ({tok_min}, {tok_max}) in motif pattern");
            }
            if pos + tok_max > 64 {
                anyhow::bail!("Motif pattern exceeds 64-bit Shift-Or state capacity");
            }

            for r in 0..tok_max {
                let bit = 1u64 << (pos + r);
                for (aa_idx, &is_ok) in token.allowed.iter().enumerate() {
                    if is_ok {
                        char_masks[aa_idx] &= !bit;
                    }
                }
            }

            if prefix_all_optional {
                if tok_min == 0 {
                    for r in 0..tok_max {
                        if pos + r + 1 < 64 {
                            start_entry_mask |= 1u64 << (pos + r + 1);
                        }
                    }
                } else {
                    prefix_all_optional = false;
                }
            }

            let opt_start = pos + tok_min;
            if tok_max > tok_min && opt_start > 0 {
                let mut run_mask = 0u64;
                for bit_idx in opt_start..(pos + tok_max) {
                    run_mask |= 1u64 << bit_idx;
                }
                let entry_bit = 1u64 << opt_start;
                if (opt_mask_0 & (entry_bit >> 1)) == 0 {
                    opt_mask_0 |= run_mask;
                    opt_entry_0 |= entry_bit;
                } else {
                    opt_mask_1 |= run_mask;
                    opt_entry_1 |= entry_bit;
                }
            }

            pos += tok_max;
            min_len += tok_min;
        }

        if pos == 0 {
            anyhow::bail!("Motif pattern compiled to 0 positions");
        }
        if min_len == 0 {
            anyhow::bail!("Motif pattern must have at least 1 mandatory residue position");
        }

        Ok(Self {
            char_masks,
            start_entry_mask,
            opt_mask_0,
            opt_entry_0,
            opt_mask_1,
            opt_entry_1,
            min_len,
            len: pos,
            accept_bit: 1u64 << (pos - 1),
        })
    }

    #[inline]
    pub(super) fn step_with_entry(
        &self,
        mut state: u64,
        sym_idx: usize,
        allow_new_start: bool,
    ) -> u64 {
        let shifted = if allow_new_start {
            (state << 1) & !self.start_entry_mask
        } else {
            (state << 1) | 1
        };
        state = shifted | self.char_masks[sym_idx];
        let opt0 = self.opt_mask_0;
        if opt0 != 0 {
            let opt1 = self.opt_mask_1;
            loop {
                let prev = state;
                let newly_entered = ((!state) << 1) & self.opt_entry_0;
                let can_skip = (opt0.wrapping_add(newly_entered) ^ opt0) & opt0;
                state &= !can_skip;
                if opt1 != 0 {
                    let newly_entered_1 = ((!state) << 1) & self.opt_entry_1;
                    let can_skip_1 = (opt1.wrapping_add(newly_entered_1) ^ opt1) & opt1;
                    state &= !can_skip_1;
                }
                if opt1 == 0 || state == prev {
                    break;
                }
            }
        }
        state
    }

    #[inline]
    pub(super) fn step(&self, state: u64, res: Residue) -> u64 {
        self.step_with_entry(state, res.as_usize(), true)
    }

    /// Resolves the longest valid match start index in `seq` for a match ending at `end_idx`
    /// in a single $O(\text{max\_len})$ backward pass (`INV-MOTIF-BIDIR-SPAN-4`).
    #[inline]
    pub(super) fn resolve_longest_start(&self, seq: &[Residue], end_idx: usize) -> usize {
        if self.min_len == self.len {
            return end_idx.saturating_add(1).saturating_sub(self.len);
        }
        let max_cand = self.len.min(end_idx + 1);
        let mut resolved_start = end_idx.saturating_add(1).saturating_sub(self.min_len);
        let mut rev_state = !0u64;
        for offset in 0..max_cand {
            let cur_idx = end_idx - offset;
            rev_state = self.step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
            if (rev_state & self.accept_bit) == 0 {
                resolved_start = cur_idx;
            }
            if rev_state == !0u64 {
                break;
            }
        }
        resolved_start
    }

    /// Resolves the longest valid match start index in `states` for a 3Di match ending at `end_idx`.
    #[inline]
    pub(super) fn resolve_longest_start_3di(&self, states: &[State3Di], end_idx: usize) -> usize {
        if self.min_len == self.len {
            return end_idx.saturating_add(1).saturating_sub(self.len);
        }
        let max_cand = self.len.min(end_idx + 1);
        let mut resolved_start = end_idx.saturating_add(1).saturating_sub(self.min_len);
        let mut rev_state = !0u64;
        for offset in 0..max_cand {
            let cur_idx = end_idx - offset;
            rev_state = self.step_with_entry(rev_state, states[cur_idx].as_usize(), offset == 0);
            if (rev_state & self.accept_bit) == 0 {
                resolved_start = cur_idx;
            }
            if rev_state == !0u64 {
                break;
            }
        }
        resolved_start
    }
}

/// Guard-bit-isolated multi-branch 64-bit Shift-Or automaton packing $2..=16$ unanchored
/// [`ShiftOrAutomaton`] instances into a single `u64` register (`INV-MOTIF-MULTIBRANCH-GUARD-1`).
///
/// Adjacent branches are separated by 1 dedicated guard bit `g_b` where `char_masks[sym]` has
/// bit `g_b = 1` across all 26 residue codes and `start_entry_mask`, `opt_mask_{0,1}`,
/// `opt_entry_{0,1}`, and `accept_mask` have bit `g_b = 0`, preventing both left-shift and
/// two's-complement optional carry propagation from bleeding across branch boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MultiBranchShiftOr {
    pub(super) char_masks: [u64; Residue::COUNT],
    pub(super) start_entry_mask: u64,
    pub(super) opt_mask_0: u64,
    pub(super) opt_entry_0: u64,
    pub(super) opt_mask_1: u64,
    pub(super) opt_entry_1: u64,
    pub(super) accept_mask: u64,
    pub(super) branch_accept_bits: [u64; MAX_PACKED_SHIFT_OR_BRANCHES],
    pub(super) branch_count: u8,
    pub(super) min_len: usize,
    pub(super) first_small_class: Option<SmallClassCodes>,
}

impl MultiBranchShiftOr {
    /// Packs `automata` (`2..=MAX_PACKED_SHIFT_OR_BRANCHES`) into one `u64` word with 1 guard bit
    /// between adjacent branches, returning `None` if total bits exceed 64 or `automata.len() < 2`.
    #[must_use]
    pub(super) fn try_from_automata(automata: &[&ShiftOrAutomaton]) -> Option<Self> {
        let count = automata.len();
        if !(2..=MAX_PACKED_SHIFT_OR_BRANCHES).contains(&count) {
            return None;
        }
        let mut total_bits = 0usize;
        let mut min_len = usize::MAX;
        for (idx, a) in automata.iter().enumerate() {
            if idx > 0 {
                total_bits += 1; // 1 guard bit separating branch idx - 1 and branch idx
            }
            if a.len == 0 || total_bits + a.len > 64 {
                return None;
            }
            total_bits += a.len;
            min_len = min_len.min(a.min_len);
        }

        let mut char_masks = [!0u64; Residue::COUNT];
        let mut start_entry_mask = 0u64;
        let mut opt_mask_0 = 0u64;
        let mut opt_entry_0 = 0u64;
        let mut opt_mask_1 = 0u64;
        let mut opt_entry_1 = 0u64;
        let mut accept_mask = 0u64;
        let mut branch_accept_bits = [0u64; MAX_PACKED_SHIFT_OR_BRANCHES];
        let mut all_rigid_no_opt_prefix = true;
        let mut first_union = [false; Residue::COUNT];

        let mut offset = 0usize;
        for (idx, a) in automata.iter().enumerate() {
            if idx > 0 {
                offset += 1; // guard bit remains `1` in char_masks and `0` in all control masks
            }
            let lane_mask = if a.len == 64 {
                !0u64
            } else {
                ((1u64 << a.len) - 1) << offset
            };
            for aa in 0..Residue::COUNT {
                let shifted = (a.char_masks[aa] << offset) & lane_mask;
                char_masks[aa] = (char_masks[aa] & !lane_mask) | shifted;
                if (a.char_masks[aa] & a.start_entry_mask) != a.start_entry_mask {
                    first_union[aa] = true;
                }
            }
            start_entry_mask |= (a.start_entry_mask << offset) & lane_mask;
            opt_mask_0 |= (a.opt_mask_0 << offset) & lane_mask;
            opt_entry_0 |= (a.opt_entry_0 << offset) & lane_mask;
            opt_mask_1 |= (a.opt_mask_1 << offset) & lane_mask;
            opt_entry_1 |= (a.opt_entry_1 << offset) & lane_mask;
            let acc = a.accept_bit << offset;
            accept_mask |= acc;
            branch_accept_bits[idx] = acc;
            if a.opt_mask_0 != 0 || a.start_entry_mask != 1 {
                all_rigid_no_opt_prefix = false;
            }
            offset += a.len;
        }

        let first_small_class = if all_rigid_no_opt_prefix {
            // Only enable 8-lane SWAR idle-word skipping when the union of branch start codes
            // has cardinality <= 2 (skip rate >= 43%); at 3..=4 distinct codes, >70-83% of
            // 8-residue packed words trigger anyway, causing branch mispredictions vs. the
            // branchless packed-word loop.
            SmallClassCodes::from_allowed(&first_union).filter(|sc| sc.len <= 2)
        } else {
            None
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "count is checked <= MAX_PACKED_SHIFT_OR_BRANCHES (16), which fits in u8"
        )]
        let branch_count = count as u8;

        Some(Self {
            char_masks,
            start_entry_mask,
            opt_mask_0,
            opt_entry_0,
            opt_mask_1,
            opt_entry_1,
            accept_mask,
            branch_accept_bits,
            branch_count,
            min_len,
            first_small_class,
        })
    }

    #[inline]
    #[must_use]
    pub(super) fn step(&self, mut state: u64, sym_idx: usize) -> u64 {
        let shifted = (state << 1) & !self.start_entry_mask;
        state = shifted | self.char_masks[sym_idx];
        let opt0 = self.opt_mask_0;
        if opt0 != 0 {
            let opt1 = self.opt_mask_1;
            loop {
                let prev = state;
                let newly_entered = ((!state) << 1) & self.opt_entry_0;
                let can_skip = (opt0.wrapping_add(newly_entered) ^ opt0) & opt0;
                state &= !can_skip;
                if opt1 != 0 {
                    let newly_entered_1 = ((!state) << 1) & self.opt_entry_1;
                    let can_skip_1 = (opt1.wrapping_add(newly_entered_1) ^ opt1) & opt1;
                    state &= !can_skip_1;
                }
                if opt1 == 0 || state == prev {
                    break;
                }
            }
        }
        state
    }

    /// Scans `seq` in a single pass and returns the 0-based ending index of the first match across
    /// all packed branches.
    #[inline]
    #[must_use]
    pub(super) fn find_first(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.min_len {
            return None;
        }
        let mut state = !0u64;
        let accept = self.accept_mask;
        if self.opt_mask_0 == 0 {
            let masks = &self.char_masks;
            let clear_entry = !self.start_entry_mask;
            let mut base = 0usize;
            while base + 8 <= seq.len() {
                let chunk = &seq[base..base + 8];
                let s0 = ((state << 1) & clear_entry) | masks[chunk[0].as_usize()];
                let s1 = ((s0 << 1) & clear_entry) | masks[chunk[1].as_usize()];
                let s2 = ((s1 << 1) & clear_entry) | masks[chunk[2].as_usize()];
                let s3 = ((s2 << 1) & clear_entry) | masks[chunk[3].as_usize()];
                let s4 = ((s3 << 1) & clear_entry) | masks[chunk[4].as_usize()];
                let s5 = ((s4 << 1) & clear_entry) | masks[chunk[5].as_usize()];
                let s6 = ((s5 << 1) & clear_entry) | masks[chunk[6].as_usize()];
                let s7 = ((s6 << 1) & clear_entry) | masks[chunk[7].as_usize()];
                let hit_acc = s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7;
                if (hit_acc & accept) != accept {
                    for (rel, &s) in [s0, s1, s2, s3, s4, s5, s6, s7].iter().enumerate() {
                        if (s & accept) != accept {
                            return Some(base + rel);
                        }
                    }
                }
                state = s7;
                base += 8;
            }
            for (rel, &res) in seq[base..].iter().enumerate() {
                state = ((state << 1) & clear_entry) | masks[res.as_usize()];
                if (state & accept) != accept {
                    return Some(base + rel);
                }
            }
            return None;
        }
        for (i, &res) in seq.iter().enumerate() {
            state = self.step(state, res.as_usize());
            if (state & accept) != accept {
                return Some(i);
            }
        }
        None
    }

    /// Scans `seq` in a single pass and returns a `u16` bitmask where bit `b` is `1` iff packed
    /// branch `b` matched at least once anywhere in `seq`.
    #[inline]
    #[must_use]
    pub(super) fn matched_branch_mask(&self, seq: &[Residue]) -> u16 {
        if seq.len() < self.min_len {
            return 0;
        }
        let mut state = !0u64;
        let accept = self.accept_mask;
        let mut fired_accept_bits = 0u64;
        if self.opt_mask_0 == 0 {
            let masks = &self.char_masks;
            let clear_entry = !self.start_entry_mask;
            let mut base = 0usize;
            while base + 8 <= seq.len() {
                let chunk = &seq[base..base + 8];
                let s0 = ((state << 1) & clear_entry) | masks[chunk[0].as_usize()];
                let s1 = ((s0 << 1) & clear_entry) | masks[chunk[1].as_usize()];
                let s2 = ((s1 << 1) & clear_entry) | masks[chunk[2].as_usize()];
                let s3 = ((s2 << 1) & clear_entry) | masks[chunk[3].as_usize()];
                let s4 = ((s3 << 1) & clear_entry) | masks[chunk[4].as_usize()];
                let s5 = ((s4 << 1) & clear_entry) | masks[chunk[5].as_usize()];
                let s6 = ((s5 << 1) & clear_entry) | masks[chunk[6].as_usize()];
                let s7 = ((s6 << 1) & clear_entry) | masks[chunk[7].as_usize()];
                let hit_acc = s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7;
                fired_accept_bits |= (!hit_acc) & accept;
                state = s7;
                base += 8;
            }
            for &res in &seq[base..] {
                state = ((state << 1) & clear_entry) | masks[res.as_usize()];
                fired_accept_bits |= (!state) & accept;
            }
        } else {
            for &res in seq {
                state = self.step(state, res.as_usize());
                fired_accept_bits |= (!state) & accept;
            }
        }
        if fired_accept_bits == 0 {
            return 0;
        }
        let mut out = 0u16;
        for (b, &accept_bits) in self
            .branch_accept_bits
            .iter()
            .enumerate()
            .take(usize::from(self.branch_count))
        {
            if (fired_accept_bits & accept_bits) != 0 {
                out |= 1u16 << b;
            }
        }
        out
    }
}
