//! Unidirectional 64-state Shift-Or (Baeza-Yates) bit-parallel automaton.

use super::{ParsedMotifToken, Residue, State3Di};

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
