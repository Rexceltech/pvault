//! Compiled `PrositeBranch` & `PrositePattern` evaluation across packed 5-bit & 3Di streams.

use super::{
    BranchElectrostaticBounds, MASK_60BIT_12LANES, MAX_MOTIF_BRANCHES, MAX_TERMINAL_WINDOW_LEN,
    MIN_TERMINAL_WINDOW_LEN, MemberPos0, ModelAtomIdx0, MotifAlphabetMode, MotifCompositionBounds,
    MotifElectrostaticBounds, MotifSpan, MotifSyntaxDialect, MultiBranchShiftOr, MurphyGroup,
    NonZeroU16, ParsedMotifToken, RESIDUE_BG_FREQ_PP10K, Residue, ShiftOrAutomaton,
    SmallClassCodes, State3Di, Structural3DiGroup, SyncmerBucketId, TeddyAnchorMasks,
    TeddyAnchorPair, TerminalAnchorSpec, TerminalMetricKind, TerminusKind,
    branch_terminal_lower_bounds, compute_branch_composition_bounds,
    compute_branch_electrostatic_bounds, decode_8_residues_swar, decode_8_state3di_swar,
    detect_motif_dialect, expand_motif_alternations, extract_strict_open_syncmers_3di_groups,
    extract_strict_open_syncmers_murphy_groups, find_teddy_pair_candidates,
    find_teddy_pair_in_residues, packed_5bit_byte_len, packed_8x_5bit_all_below_26,
    packed_8x_5bit_has_lane_eq, packed_8x_5bit_has_pair_eq, packed_8x_5bit_lane_eq_mask,
    packed_8x_5bit_pair_eq_mask, packed_12x_5bit_has_lane_eq, packed_12x_5bit_has_pair_eq,
    packed_12x_5bit_lane_eq_mask, packed_12x_5bit_pair_eq_mask, parse_3di_branch_tokens,
    parse_sequence_branch_tokens, unpack_3di_at, unpack_5bit_to_u8, unpack_packed_window_fixed64,
    unpack_residue_at,
};

/// Maximum disjunctive Open Syncmer bucket probes permitted per motif branch
/// (`INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`).
pub const MAX_DISJUNCTIVE_SYNCMER_PROBES: usize = 16;

const MAX_DISJUNCTIVE_WINDOW_LEN: usize = 14;
const MAX_DISJUNCTIVE_CARTESIAN: usize = 256;

const ALL_MURPHY_GROUPS: [MurphyGroup; 8] = [
    MurphyGroup::Aliphatic,
    MurphyGroup::Small,
    MurphyGroup::Polar,
    MurphyGroup::Aromatic,
    MurphyGroup::AcidicAmide,
    MurphyGroup::Basic,
    MurphyGroup::Cysteine,
    MurphyGroup::Proline,
];

const ALL_3DI_GROUPS: [Structural3DiGroup; 8] = [
    Structural3DiGroup::ExtBackward,
    Structural3DiGroup::ExtMidBack,
    Structural3DiGroup::ExtMidFwd,
    Structural3DiGroup::ExtForward,
    Structural3DiGroup::HelixBackward,
    Structural3DiGroup::HelixMidBack,
    Structural3DiGroup::HelixMidFwd,
    Structural3DiGroup::HelixForward,
];

/// Compile-time Section 5 Open Syncmer anchor strategy for a single [`PrositeBranch`]
/// (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`, `INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BranchSyncmerPlan {
    /// No sound context-free Open Syncmer plan exists; fall back to streaming centroid scan.
    None,
    /// Tier 1A conjunctive anchors (`AND`): every matching sequence must emit **all** buckets.
    /// Invariant: non-empty, sorted, deduplicated.
    Conjunctive(Vec<SyncmerBucketId>),
    /// Tier 1B disjunctive hitting-set (`OR`): every matching sequence must emit **at least one**
    /// bucket (`1 <= len <= MAX_DISJUNCTIVE_SYNCMER_PROBES`).
    /// Invariant: non-empty, sorted, deduplicated.
    Disjunctive(Vec<SyncmerBucketId>),
}

impl BranchSyncmerPlan {
    #[inline]
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    #[must_use]
    pub fn conjunctive_anchors(&self) -> &[SyncmerBucketId] {
        match self {
            Self::Conjunctive(v) => v.as_slice(),
            Self::None | Self::Disjunctive(_) => &[],
        }
    }

    #[inline]
    #[must_use]
    pub fn disjunctive_anchors(&self) -> &[SyncmerBucketId] {
        match self {
            Self::Disjunctive(v) => v.as_slice(),
            Self::None | Self::Conjunctive(_) => &[],
        }
    }
}

/// Single compiled branch of a [`PrositePattern`] with forward/reverse Shift-Or automata,
/// terminal anchor specification, electrostatic bounds, and optional 2-position SIMD Teddy prefilter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrositeBranch {
    pub(super) fwd: ShiftOrAutomaton,
    pub(super) rev: ShiftOrAutomaton,
    pub(super) tokens: Vec<ParsedMotifToken>,
    pub(super) anchors: TerminalAnchorSpec,
    pub(super) teddy_anchor: Option<TeddyAnchorPair>,
    pub(super) first_fixed_code: Option<u8>,
    pub(super) first_small_class: Option<SmallClassCodes>,
    pub(super) first_entry_mask32: u32,
    pub(super) rev_first_entry_mask32: u32,
    pub(super) composition_bounds: MotifCompositionBounds,
    pub(super) electrostatic_bounds: BranchElectrostaticBounds,
    pub(super) syncmer_plan: BranchSyncmerPlan,
}

impl PrositeBranch {
    #[inline]
    #[must_use]
    pub const fn min_len(&self) -> usize {
        self.fwd.min_len
    }

    #[inline]
    #[must_use]
    pub const fn has_teddy_anchor(&self) -> bool {
        self.teddy_anchor.is_some()
    }

    #[inline]
    #[must_use]
    pub const fn anchors(&self) -> TerminalAnchorSpec {
        self.anchors
    }

    #[inline]
    #[must_use]
    pub const fn syncmer_plan(&self) -> &BranchSyncmerPlan {
        &self.syncmer_plan
    }

    #[inline]
    #[must_use]
    pub fn strict_syncmer_anchors(&self) -> &[SyncmerBucketId] {
        self.syncmer_plan.conjunctive_anchors()
    }

    fn unique_murphy_group(allowed: &[bool; Residue::COUNT]) -> Option<MurphyGroup> {
        let mut found: Option<MurphyGroup> = None;
        for (code, &ok) in allowed.iter().enumerate() {
            if !ok {
                continue;
            }
            let r = Residue::from_u8(u8::try_from(code).ok()?)?;
            // `Rolling2MerWindow::push` resets on `Residue::X`, so any token admitting
            // `Residue::X` cannot belong to a guaranteed contiguous 1D syncmer run.
            if r == Residue::X {
                return None;
            }
            let g = MurphyGroup::from_residue(r);
            match found {
                None => found = Some(g),
                Some(prev) if prev != g => return None,
                Some(_) => {}
            }
        }
        found
    }

    fn unique_3di_group(allowed: &[bool; Residue::COUNT]) -> Option<Structural3DiGroup> {
        let mut found: Option<Structural3DiGroup> = None;
        for (code, &ok) in allowed.iter().enumerate() {
            if !ok {
                continue;
            }
            let st = State3Di::from_u8(u8::try_from(code).ok()?)?;
            // `Rolling3Di2MerWindow::push` resets on `State3Di::Unknown`, so any token admitting
            // `Unknown` cannot belong to a guaranteed contiguous 3Di syncmer run.
            if st == State3Di::Unknown {
                return None;
            }
            let g = Structural3DiGroup::from_state3di(st);
            match found {
                None => found = Some(g),
                Some(prev) if prev != g => return None,
                Some(_) => {}
            }
        }
        found
    }

    fn group_mask_1d(allowed: &[bool; Residue::COUNT]) -> u8 {
        let mut mask = 0u8;
        for (code, &ok) in allowed.iter().enumerate() {
            if !ok {
                continue;
            }
            let Some(r) = u8::try_from(code).ok().and_then(Residue::from_u8) else {
                return 0;
            };
            if r == Residue::X {
                return 0;
            }
            mask |= 1u8 << (MurphyGroup::from_residue(r) as u8);
        }
        mask
    }

    fn group_mask_3di(allowed: &[bool; Residue::COUNT]) -> u8 {
        let mut mask = 0u8;
        for (code, &ok) in allowed.iter().enumerate() {
            if !ok {
                continue;
            }
            let Some(st) = u8::try_from(code).ok().and_then(State3Di::from_u8) else {
                return 0;
            };
            if st == State3Di::Unknown {
                return 0;
            }
            mask |= 1u8 << (Structural3DiGroup::from_state3di(st) as u8);
        }
        mask
    }

    fn collect_group_mask_runs(
        tokens: &[ParsedMotifToken],
        mask_fn: fn(&[bool; Residue::COUNT]) -> u8,
    ) -> Vec<Vec<u8>> {
        // Same guaranteed-suffix loop invariant as `collect_strict_syncmers_from_group_runs`.
        let mut runs: Vec<Vec<u8>> = Vec::new();
        let mut cur: Vec<u8> = Vec::new();
        for token in tokens {
            let tok_min = token.quantifier.min_usize();
            let tok_max = token.quantifier.max_usize();
            let m = mask_fn(&token.allowed);
            if m != 0 {
                if tok_min == tok_max {
                    cur.extend(core::iter::repeat_n(m, tok_max));
                } else {
                    cur.extend(core::iter::repeat_n(m, tok_min));
                    if cur.len() >= 7 {
                        runs.push(cur.clone());
                    }
                    cur.clear();
                    cur.extend(core::iter::repeat_n(m, tok_min));
                }
            } else {
                if cur.len() >= 7 {
                    runs.push(core::mem::take(&mut cur));
                }
                cur.clear();
            }
        }
        if cur.len() >= 7 {
            runs.push(cur);
        }
        runs
    }

    fn enumerate_window_syncmers<G: Copy>(
        sub: &[u8],
        all_groups: [G; 8],
        extract_run: fn(&[G], &mut Vec<SyncmerBucketId>),
        exp_rows: &mut Vec<([SyncmerBucketId; 8], u8)>,
        all_buckets: &mut Vec<SyncmerBucketId>,
        scratch_syncs: &mut Vec<SyncmerBucketId>,
    ) -> bool {
        let w_len = sub.len();
        let mut choices = [[0u8; 8]; MAX_DISJUNCTIVE_WINDOW_LEN];
        let mut counts = [0u8; MAX_DISJUNCTIVE_WINDOW_LEN];
        for (pos, &mask) in sub.iter().enumerate() {
            let mut m = mask;
            let mut c = 0usize;
            while m != 0 {
                let bit = u8::try_from(m.trailing_zeros()).unwrap_or(0);
                choices[pos][c] = bit;
                c += 1;
                m &= m - 1;
            }
            if c == 0 {
                return false;
            }
            counts[pos] = u8::try_from(c).unwrap_or(8);
        }

        exp_rows.clear();
        all_buckets.clear();
        let mut odom = [0u8; MAX_DISJUNCTIVE_WINDOW_LEN];
        let mut seq_buf = [all_groups[0]; MAX_DISJUNCTIVE_WINDOW_LEN];
        loop {
            for pos in 0..w_len {
                let g_idx = usize::from(choices[pos][usize::from(odom[pos])]);
                seq_buf[pos] = all_groups[g_idx];
            }
            extract_run(&seq_buf[..w_len], scratch_syncs);
            if scratch_syncs.is_empty() {
                return false;
            }
            let mut row = [SyncmerBucketId::ZERO; 8];
            let r_len = scratch_syncs.len().min(8);
            row[..r_len].copy_from_slice(&scratch_syncs[..r_len]);
            exp_rows.push((row, u8::try_from(r_len).unwrap_or(8)));
            all_buckets.extend_from_slice(&scratch_syncs[..r_len]);

            let mut carry = w_len;
            while carry > 0 {
                carry -= 1;
                odom[carry] += 1;
                if odom[carry] < counts[carry] {
                    break;
                }
                odom[carry] = 0;
                if carry == 0 {
                    all_buckets.sort_unstable();
                    all_buckets.dedup();
                    return true;
                }
            }
        }
    }

    fn greedy_hitting_set(
        exp_rows: &[([SyncmerBucketId; 8], u8)],
        all_buckets: &[SyncmerBucketId],
        max_probes: usize,
    ) -> Option<Vec<SyncmerBucketId>> {
        let n_exp = exp_rows.len();
        if n_exp == 0 || n_exp > MAX_DISJUNCTIVE_CARTESIAN || max_probes == 0 {
            return None;
        }
        let mut covered = [false; MAX_DISJUNCTIVE_CARTESIAN];
        let mut uncovered = n_exp;
        let mut picked = Vec::with_capacity(max_probes.min(8));

        while uncovered > 0 {
            if picked.len() >= max_probes {
                return None;
            }
            let mut best_bucket = SyncmerBucketId::ZERO;
            let mut best_gain = 0usize;
            for &cand in all_buckets {
                let mut gain = 0usize;
                for (e_idx, (row, r_len)) in exp_rows.iter().enumerate() {
                    if !covered[e_idx] && row[..usize::from(*r_len)].contains(&cand) {
                        gain += 1;
                    }
                }
                if gain > best_gain {
                    best_gain = gain;
                    best_bucket = cand;
                    if gain == uncovered {
                        break;
                    }
                }
            }
            if best_gain == 0 {
                return None;
            }
            picked.push(best_bucket);
            for (e_idx, (row, r_len)) in exp_rows.iter().enumerate() {
                if !covered[e_idx] && row[..usize::from(*r_len)].contains(&best_bucket) {
                    covered[e_idx] = true;
                    uncovered -= 1;
                }
            }
        }
        picked.sort_unstable();
        picked.dedup();
        Some(picked)
    }

    fn collect_disjunctive_syncmer_hitting_set<G: Copy>(
        tokens: &[ParsedMotifToken],
        mask_fn: fn(&[bool; Residue::COUNT]) -> u8,
        all_groups: [G; 8],
        extract_run: fn(&[G], &mut Vec<SyncmerBucketId>),
    ) -> BranchSyncmerPlan {
        let runs = Self::collect_group_mask_runs(tokens, mask_fn);
        if runs.is_empty() {
            return BranchSyncmerPlan::None;
        }
        let mut exp_rows: Vec<([SyncmerBucketId; 8], u8)> = Vec::new();
        let mut all_buckets: Vec<SyncmerBucketId> = Vec::new();
        let mut scratch_syncs: Vec<SyncmerBucketId> = Vec::new();
        let mut best_plan: Option<Vec<SyncmerBucketId>> = None;

        for run in &runs {
            let n = run.len();
            for i in 0..=n.saturating_sub(7) {
                let mut prod = 1usize;
                let max_j = n.min(i + MAX_DISJUNCTIVE_WINDOW_LEN);
                for j in i..max_j {
                    prod = prod.saturating_mul(run[j].count_ones() as usize);
                    if prod > MAX_DISJUNCTIVE_CARTESIAN {
                        break;
                    }
                    let w_len = j - i + 1;
                    if w_len < 7 || prod <= 1 {
                        continue;
                    }
                    let probe_limit = best_plan
                        .as_ref()
                        .map_or(MAX_DISJUNCTIVE_SYNCMER_PROBES, |bp| {
                            bp.len().saturating_sub(1)
                        });
                    if probe_limit == 0 {
                        break;
                    }
                    if Self::enumerate_window_syncmers(
                        &run[i..=j],
                        all_groups,
                        extract_run,
                        &mut exp_rows,
                        &mut all_buckets,
                        &mut scratch_syncs,
                    ) && let Some(picked) =
                        Self::greedy_hitting_set(&exp_rows, &all_buckets, probe_limit)
                    {
                        let len = picked.len();
                        best_plan = Some(picked);
                        if len == 1 {
                            return BranchSyncmerPlan::Conjunctive(best_plan.unwrap_or_default());
                        }
                    }
                }
            }
        }

        match best_plan {
            None => BranchSyncmerPlan::None,
            Some(v) if v.len() == 1 => BranchSyncmerPlan::Conjunctive(v),
            Some(v) => BranchSyncmerPlan::Disjunctive(v),
        }
    }

    fn collect_strict_syncmers_from_group_runs<G: Copy>(
        tokens: &[ParsedMotifToken],
        map_group: fn(&[bool; Residue::COUNT]) -> Option<G>,
        extract_run: fn(&[G], &mut Vec<SyncmerBucketId>),
    ) -> Vec<SyncmerBucketId> {
        // Loop invariant (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`): before processing `tokens[i]`,
        // `cur_run` is a guaranteed contiguous suffix of every valid match of `tokens[0..i]`.
        let mut strict_syncmer_anchors: Vec<SyncmerBucketId> = Vec::new();
        let mut run_syncmers: Vec<SyncmerBucketId> = Vec::new();
        let mut cur_run: Vec<G> = Vec::new();

        for token in tokens {
            let tok_min = token.quantifier.min_usize();
            let tok_max = token.quantifier.max_usize();
            if let Some(g) = map_group(&token.allowed) {
                if tok_min == tok_max {
                    cur_run.extend(core::iter::repeat_n(g, tok_max));
                } else {
                    // Variable-length single-group token: every match has >= `tok_min` copies of
                    // `g` immediately following `cur_run`, and ends with >= `tok_min` copies of `g`.
                    cur_run.extend(core::iter::repeat_n(g, tok_min));
                    if cur_run.len() >= 7 {
                        extract_run(&cur_run, &mut run_syncmers);
                        strict_syncmer_anchors.extend_from_slice(&run_syncmers);
                    }
                    cur_run.clear();
                    cur_run.extend(core::iter::repeat_n(g, tok_min));
                }
            } else {
                if cur_run.len() >= 7 {
                    extract_run(&cur_run, &mut run_syncmers);
                    strict_syncmer_anchors.extend_from_slice(&run_syncmers);
                }
                cur_run.clear();
            }
        }
        if cur_run.len() >= 7 {
            extract_run(&cur_run, &mut run_syncmers);
            strict_syncmer_anchors.extend_from_slice(&run_syncmers);
        }
        strict_syncmer_anchors.sort_unstable();
        strict_syncmer_anchors.dedup();
        strict_syncmer_anchors
    }

    pub(super) fn extract_branch_syncmer_plan(
        tokens: &[ParsedMotifToken],
        is_3di: bool,
    ) -> BranchSyncmerPlan {
        let conjunctive = if is_3di {
            Self::collect_strict_syncmers_from_group_runs(
                tokens,
                Self::unique_3di_group,
                extract_strict_open_syncmers_3di_groups,
            )
        } else {
            Self::collect_strict_syncmers_from_group_runs(
                tokens,
                Self::unique_murphy_group,
                extract_strict_open_syncmers_murphy_groups,
            )
        };
        if !conjunctive.is_empty() {
            return BranchSyncmerPlan::Conjunctive(conjunctive);
        }
        if is_3di {
            Self::collect_disjunctive_syncmer_hitting_set(
                tokens,
                Self::group_mask_3di,
                ALL_3DI_GROUPS,
                extract_strict_open_syncmers_3di_groups,
            )
        } else {
            Self::collect_disjunctive_syncmer_hitting_set(
                tokens,
                Self::group_mask_1d,
                ALL_MURPHY_GROUPS,
                extract_strict_open_syncmers_murphy_groups,
            )
        }
    }

    pub(super) fn from_tokens(
        tokens: &[ParsedMotifToken],
        anchors: TerminalAnchorSpec,
        is_3di: bool,
    ) -> anyhow::Result<Self> {
        let fwd = ShiftOrAutomaton::from_tokens(tokens)?;
        let rev_tokens: Vec<ParsedMotifToken> = tokens.iter().rev().copied().collect();
        let rev = ShiftOrAutomaton::from_tokens(&rev_tokens)?;

        let mut first_fixed_code: Option<u8> = None;
        let mut first_small_class: Option<SmallClassCodes> = None;
        if let Some(token) = tokens.first()
            && token.quantifier.min_usize() >= 1
        {
            let (allowed_count, single_code) = count_allowed(&token.allowed);
            if allowed_count == 1 {
                first_fixed_code = single_code;
            } else if allowed_count <= 4 {
                first_small_class = SmallClassCodes::from_allowed(&token.allowed);
            }
        }
        let syncmer_plan = Self::extract_branch_syncmer_plan(tokens, is_3di);

        let (composition_bounds, electrostatic_bounds) = if is_3di {
            (
                MotifCompositionBounds {
                    min_len: u16::try_from(fwd.min_len).unwrap_or(u16::MAX),
                    ..MotifCompositionBounds::default()
                },
                BranchElectrostaticBounds::default(),
            )
        } else {
            (
                compute_branch_composition_bounds(tokens, anchors, fwd.min_len, fwd.len),
                compute_branch_electrostatic_bounds(tokens, anchors),
            )
        };

        let mut first_entry_mask32 = 0u32;
        let mut rev_first_entry_mask32 = 0u32;
        for r in 0..Residue::COUNT {
            if (fwd.char_masks[r] & fwd.start_entry_mask) != fwd.start_entry_mask {
                first_entry_mask32 |= 1u32 << r;
            }
            if (rev.char_masks[r] & rev.start_entry_mask) != rev.start_entry_mask {
                rev_first_entry_mask32 |= 1u32 << r;
            }
        }

        let teddy_anchor = if anchors == TerminalAnchorSpec::Unanchored {
            select_teddy_anchor_pair(tokens, fwd.min_len, fwd.len)
        } else {
            None
        };

        Ok(Self {
            fwd,
            rev,
            tokens: tokens.to_vec(),
            anchors,
            teddy_anchor,
            first_fixed_code,
            first_small_class,
            first_entry_mask32,
            rev_first_entry_mask32,
            composition_bounds,
            electrostatic_bounds,
            syncmer_plan,
        })
    }

    #[inline]
    pub(super) fn find_first_unanchored_shift_or(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.fwd.min_len {
            return None;
        }
        let mut state = !0u64;
        if self.fwd.opt_mask_0 == 0 && self.fwd.start_entry_mask == 1 {
            let masks = &self.fwd.char_masks;
            let accept = self.fwd.accept_bit;
            let mut base = 0usize;
            while base + 8 <= seq.len() {
                let chunk = &seq[base..base + 8];
                let s0 = (state << 1) | masks[chunk[0].as_usize()];
                let s1 = (s0 << 1) | masks[chunk[1].as_usize()];
                let s2 = (s1 << 1) | masks[chunk[2].as_usize()];
                let s3 = (s2 << 1) | masks[chunk[3].as_usize()];
                let s4 = (s3 << 1) | masks[chunk[4].as_usize()];
                let s5 = (s4 << 1) | masks[chunk[5].as_usize()];
                let s6 = (s5 << 1) | masks[chunk[6].as_usize()];
                let s7 = (s6 << 1) | masks[chunk[7].as_usize()];
                let hit_acc = s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7;
                if (hit_acc & accept) == 0 {
                    for (rel, &s) in [s0, s1, s2, s3, s4, s5, s6, s7].iter().enumerate() {
                        if (s & accept) == 0 {
                            return Some(base + rel);
                        }
                    }
                }
                state = s7;
                base += 8;
            }
            for (rel, &res) in seq[base..].iter().enumerate() {
                state = (state << 1) | masks[res.as_usize()];
                if (state & accept) == 0 {
                    return Some(base + rel);
                }
            }
            return None;
        }
        for (i, &res) in seq.iter().enumerate() {
            state = self.fwd.step(state, res);
            if (state & self.fwd.accept_bit) == 0 {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    pub(super) fn find_first(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.fwd.min_len {
            return None;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                let win_len = seq.len().min(self.fwd.len);
                let mut state = !0u64;
                for (idx, &res) in seq[..win_len].iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if (state & self.fwd.accept_bit) == 0 {
                        return Some(idx);
                    }
                    if state == !0u64 {
                        return None;
                    }
                }
                None
            }
            TerminalAnchorSpec::CTerminal => {
                let max_len = seq.len().min(self.rev.len);
                let last_idx = seq.len() - 1;
                let mut rev_state = !0u64;
                for offset in 0..max_len {
                    let cur_idx = last_idx - offset;
                    rev_state =
                        self.rev
                            .step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
                    if (rev_state & self.rev.accept_bit) == 0 {
                        return Some(last_idx);
                    }
                    if rev_state == !0u64 {
                        return None;
                    }
                }
                None
            }
            TerminalAnchorSpec::BothTermini => {
                if seq.len() > self.fwd.len {
                    return None;
                }
                let mut state = !0u64;
                for (idx, &res) in seq.iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if state == !0u64 {
                        return None;
                    }
                }
                ((state & self.fwd.accept_bit) == 0).then_some(seq.len() - 1)
            }
            TerminalAnchorSpec::Unanchored => {
                if let Some(anchor) = &self.teddy_anchor {
                    let min_pre = usize::from(anchor.lead_min_prefix);
                    let max_pre = usize::from(anchor.lead_max_prefix);
                    let min_suf = usize::from(anchor.trail_min_suffix);
                    let max_suf = usize::from(anchor.trail_max_suffix);
                    let delta = usize::from(anchor.masks.delta);
                    let search_end = seq.len().saturating_sub(min_suf);
                    let mut cur = min_pre;
                    let mut scanned_until = 0usize;
                    while cur + delta < search_end {
                        let rel =
                            find_teddy_pair_in_residues(&seq[cur..search_end], &anchor.masks)?;
                        let p = cur + rel;
                        if anchor.exact_pair_only {
                            return Some(p + delta);
                        }
                        let win_start = p
                            .saturating_sub(max_pre)
                            .max(scanned_until.saturating_sub(self.fwd.len.saturating_sub(1)));
                        let win_end = (p + delta + 1 + max_suf).min(seq.len());
                        if win_end > scanned_until {
                            if let Some(rel_end) =
                                self.find_first_unanchored_shift_or(&seq[win_start..win_end])
                            {
                                return Some(win_start + rel_end);
                            }
                            scanned_until = win_end;
                        }
                        cur = p + 1;
                    }
                    None
                } else {
                    self.find_first_unanchored_shift_or(seq)
                }
            }
        }
    }

    pub(super) fn append_spans(&self, seq: &[Residue], spans: &mut Vec<MotifSpan>) {
        if seq.len() < self.fwd.min_len {
            return;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                let win_len = seq.len().min(self.fwd.len);
                let mut state = !0u64;
                let mut best_end: Option<usize> = None;
                for (end_idx, &res) in seq[..win_len].iter().enumerate() {
                    state = self
                        .fwd
                        .step_with_entry(state, res.as_usize(), end_idx == 0);
                    if (state & self.fwd.accept_bit) == 0 {
                        best_end = Some(end_idx);
                    }
                    if state == !0u64 {
                        break;
                    }
                }
                if let Some(end_idx) = best_end {
                    push_span_1based(spans, 0, end_idx);
                }
            }
            TerminalAnchorSpec::CTerminal => {
                let max_len = seq.len().min(self.rev.len);
                let last_idx = seq.len() - 1;
                let mut rev_state = !0u64;
                let mut best_start: Option<usize> = None;
                for offset in 0..max_len {
                    let cur_idx = last_idx - offset;
                    rev_state =
                        self.rev
                            .step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
                    if (rev_state & self.rev.accept_bit) == 0 {
                        best_start = Some(cur_idx);
                    }
                    if rev_state == !0u64 {
                        break;
                    }
                }
                if let Some(start_idx) = best_start {
                    push_span_1based(spans, start_idx, last_idx);
                }
            }
            TerminalAnchorSpec::BothTermini => {
                if seq.len() > self.fwd.len {
                    return;
                }
                let mut state = !0u64;
                for (idx, &res) in seq.iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if state == !0u64 {
                        return;
                    }
                }
                if (state & self.fwd.accept_bit) == 0 {
                    push_span_1based(spans, 0, seq.len() - 1);
                }
            }
            TerminalAnchorSpec::Unanchored => self.append_unanchored_spans(seq, spans),
        }
    }

    pub(super) fn append_unanchored_spans(&self, seq: &[Residue], spans: &mut Vec<MotifSpan>) {
        if let Some(anchor) = &self.teddy_anchor {
            let min_pre = usize::from(anchor.lead_min_prefix);
            let max_pre = usize::from(anchor.lead_max_prefix);
            let min_suf = usize::from(anchor.trail_min_suffix);
            let max_suf = usize::from(anchor.trail_max_suffix);
            let delta = usize::from(anchor.masks.delta);
            let search_end = seq.len().saturating_sub(min_suf);
            let mut cur = min_pre;
            let mut scanned_until = 0usize;
            while cur + delta < search_end {
                let Some(rel) = find_teddy_pair_in_residues(&seq[cur..search_end], &anchor.masks)
                else {
                    break;
                };
                let p = cur + rel;
                if anchor.exact_pair_only {
                    push_span_1based(spans, p, p + delta);
                    cur = p + 1;
                    continue;
                }
                let win_start = p.saturating_sub(max_pre);
                let win_end = (p + delta + 1 + max_suf).min(seq.len());
                if win_end > scanned_until {
                    let mut state = !0u64;
                    for (rel_idx, &res) in seq[win_start..win_end].iter().enumerate() {
                        let end_idx = win_start + rel_idx;
                        state = self.fwd.step(state, res);
                        if end_idx >= scanned_until && (state & self.fwd.accept_bit) == 0 {
                            let start_idx = self.rev.resolve_longest_start(seq, end_idx);
                            push_span_1based(spans, start_idx, end_idx);
                        }
                    }
                    scanned_until = win_end;
                }
                cur = p + 1;
            }
        } else {
            let mut state = !0u64;
            for (end_idx, &res) in seq.iter().enumerate() {
                state = self.fwd.step(state, res);
                if (state & self.fwd.accept_bit) == 0 {
                    let start_idx = self.rev.resolve_longest_start(seq, end_idx);
                    push_span_1based(spans, start_idx, end_idx);
                }
            }
        }
    }

    #[inline]
    pub(super) fn is_match_packed_subwindow(
        &self,
        packed: &[u8],
        start_off: usize,
        len_usize: usize,
    ) -> bool {
        let slice_len = len_usize.saturating_sub(start_off);
        if slice_len < self.fwd.min_len || packed.len() < packed_5bit_byte_len(len_usize) {
            return false;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                if !self.passes_packed_nterm_gate(packed, start_off) {
                    return false;
                }
                let win_len = slice_len.min(self.fwd.len);
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, start_off, win_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..win_len]).is_some()
            }
            TerminalAnchorSpec::CTerminal => {
                if !self.passes_packed_cterm_gate(packed, len_usize) {
                    return false;
                }
                let win_len = slice_len.min(self.rev.len);
                let win_start = len_usize - win_len;
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, win_start, win_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..win_len]).is_some()
            }
            TerminalAnchorSpec::BothTermini => {
                if slice_len > self.fwd.len || !self.passes_packed_nterm_gate(packed, start_off) {
                    return false;
                }
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, start_off, slice_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..slice_len]).is_some()
            }
            TerminalAnchorSpec::Unanchored => {
                if let Some(anchor) = &self.teddy_anchor {
                    let target = PackedAnchorTarget {
                        packed,
                        start_off,
                        len_usize,
                        anchor,
                    };
                    if anchor.masks.delta > 0
                        && let (Some(l_code), Some(t_code)) = (
                            anchor.masks.lead_single_code,
                            anchor.masks.trail_single_code,
                        )
                    {
                        return self.is_match_packed_dual_anchor(target, l_code, t_code);
                    }
                    if anchor.masks.delta == 0
                        && (anchor.masks.lead_single_code.is_some()
                            || anchor.masks.trail_single_code.is_some())
                    {
                        return self.is_match_packed_single_anchor(target);
                    }
                    return self.is_match_packed_teddy_simd(target);
                }
                self.is_match_packed_swar(packed, start_off, len_usize)
            }
        }
    }

    #[inline]
    fn passes_packed_nterm_gate(&self, packed: &[u8], start_off: usize) -> bool {
        let code0 = if start_off == 0 {
            packed[0] & 0x1F
        } else {
            let Some(pos) = MemberPos0::try_from_usize(start_off) else {
                return false;
            };
            let Some(r) = unpack_residue_at(packed, pos) else {
                return false;
            };
            r.as_u8()
        };
        if (self.first_entry_mask32 & (1u32 << code0)) == 0 {
            return false;
        }
        if self.fwd.opt_mask_0 == 0 && self.fwd.min_len >= 2 && start_off == 0 && packed.len() >= 2
        {
            let code1 =
                (((u16::from(packed[0]) | (u16::from(packed[1]) << 8)) >> 5) & 0x1F) as usize;
            if code1 >= Residue::COUNT {
                return false;
            }
            let s0 = (!self.fwd.start_entry_mask) | self.fwd.char_masks[usize::from(code0)];
            let s1 = ((s0 << 1) | 1) | self.fwd.char_masks[code1];
            if s1 == !0u64 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn passes_packed_cterm_gate(&self, packed: &[u8], len_usize: usize) -> bool {
        let Some(last_pos) = MemberPos0::try_from_usize(len_usize - 1) else {
            return false;
        };
        let Some(r_last) = unpack_residue_at(packed, last_pos) else {
            return false;
        };
        if (self.rev_first_entry_mask32 & (1u32 << r_last.as_u8())) == 0 {
            return false;
        }
        if self.rev.opt_mask_0 == 0
            && self.rev.min_len >= 2
            && let Some(prev_pos) = last_pos.get().checked_sub(1).and_then(MemberPos0::new)
        {
            let Some(r_prev) = unpack_residue_at(packed, prev_pos) else {
                return false;
            };
            let s0 = (!self.rev.start_entry_mask) | self.rev.char_masks[r_last.as_usize()];
            let s1 = ((s0 << 1) | 1) | self.rev.char_masks[r_prev.as_usize()];
            if s1 == !0u64 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn verify_unpacked_u8_window(&self, win: &[u8], exact_pair_only: bool) -> bool {
        if win.iter().any(|&c| usize::from(c) >= Residue::COUNT) {
            return false;
        }
        if exact_pair_only {
            return true;
        }
        let mut state = !0u64;
        for &c in win {
            let Some(res) = Residue::from_u8(c) else {
                return false;
            };
            state = self.fwd.step(state, res);
            if (state & self.fwd.accept_bit) == 0 {
                return true;
            }
        }
        false
    }

    /// Cross-ISA SIMD 5-bit packed unpack + Teddy pair-prefilter (`INV-MOTIF-SIMD-PACKED-5BIT-TEDDY-9`).
    ///
    /// Unpacks 256-residue (`160`-byte) chunks onto a warm L1 stack buffer via [`unpack_5bit_to_u8`],
    /// scans with [`find_teddy_pair_candidates`] (AVX2 / SSSE3 / ARM64 NEON / WASM `simd128`), and
    /// verifies candidate windows directly in-place without re-unpacking.
    pub(super) fn is_match_packed_teddy_simd(&self, target: PackedAnchorTarget<'_>) -> bool {
        const CHUNK_RES: usize = 256;
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_pre = usize::from(anchor.lead_min_prefix);
        let min_suf = usize::from(anchor.trail_min_suffix);
        let max_pre = usize::from(anchor.lead_max_prefix);
        let max_suf = usize::from(anchor.trail_max_suffix);

        let p_start = start_off + min_pre;
        let p_end = len_usize.saturating_sub(delta + min_suf);
        if p_start >= p_end {
            return false;
        }
        let unpack_end = p_end + delta;
        let mut chunk_base = p_start & !7;
        let overlap = (delta + 7) & !7;
        let step = CHUNK_RES.saturating_sub(overlap).max(8);
        let mut cur_p = p_start;
        let mut chunk = [0u8; CHUNK_RES];

        while chunk_base < unpack_end && cur_p < p_end {
            let chunk_len = (unpack_end - chunk_base).min(CHUNK_RES);
            let byte_off = (chunk_base >> 3) * 5;
            if !unpack_5bit_to_u8(&packed[byte_off..], &mut chunk[..chunk_len]) {
                return false;
            }
            let chunk_end_p = (chunk_base + chunk_len).saturating_sub(delta).min(p_end);
            while cur_p < chunk_end_p {
                let rel_start = cur_p - chunk_base;
                let scan_end = (chunk_end_p - chunk_base) + delta;
                let Some(rel_hit) =
                    find_teddy_pair_candidates(&chunk[rel_start..scan_end], &anchor.masks)
                else {
                    cur_p = chunk_end_p;
                    break;
                };
                let lead_pos = cur_p + rel_hit;
                let win_start = lead_pos.saturating_sub(max_pre).max(start_off);
                let win_end = (lead_pos + delta + 1 + max_suf).min(len_usize);
                let matched = if win_start >= chunk_base && win_end <= chunk_base + chunk_len {
                    self.verify_unpacked_u8_window(
                        &chunk[win_start - chunk_base..win_end - chunk_base],
                        anchor.exact_pair_only,
                    )
                } else {
                    self.verify_packed_candidate_window(target, lead_pos)
                };
                if matched {
                    return true;
                }
                cur_p = lead_pos + 1;
            }
            if chunk_base + chunk_len >= unpack_end {
                break;
            }
            chunk_base += step;
            if cur_p < chunk_base {
                cur_p = chunk_base;
            }
        }
        false
    }

    #[inline]
    pub(super) fn is_match_packed_single_anchor(&self, target: PackedAnchorTarget<'_>) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        if anchor.masks.delta > 0
            && let (Some(l_code), Some(t_code)) = (
                anchor.masks.lead_single_code,
                anchor.masks.trail_single_code,
            )
        {
            return self.is_match_packed_dual_anchor(target, l_code, t_code);
        }

        let (scan_lead, scan_code, partner_mask32) = match (
            anchor.masks.lead_single_code,
            anchor.masks.trail_single_code,
        ) {
            (Some(l_code), _) => (true, l_code, anchor.masks.trail_mask32),
            (None, Some(t_code)) => (false, t_code, anchor.masks.lead_mask32),
            (None, None) => return self.is_match_packed_swar(packed, start_off, len_usize),
        };

        let mut idx = 0usize;
        let mut byte_idx = 0usize;
        while idx + 24 <= len_usize && byte_idx + 15 <= packed.len() {
            let w0 = read_u64_le_at(packed, byte_idx) & MASK_60BIT_12LANES;
            let w1 = (read_u64_le_at(packed, byte_idx + 7) >> 4) & MASK_60BIT_12LANES;
            if packed_12x_5bit_has_lane_eq(w0, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_12x_5bit_lane_eq_mask(w0, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            if packed_12x_5bit_has_lane_eq(w1, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_12x_5bit_lane_eq_mask(w1, scan_code),
                    idx + 12,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
            let b = &packed[byte_idx..byte_idx + 5];
            let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
            if packed_8x_5bit_has_lane_eq(w, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_8x_5bit_lane_eq_mask(w, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        if idx < len_usize {
            let w_tail = load_partial_5bit_word(&packed[byte_idx..], len_usize - idx);
            if packed_8x_5bit_has_lane_eq(w_tail, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_8x_5bit_lane_eq_mask(w_tail, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(super) fn verify_single_anchor_lane_mask(
        &self,
        target: PackedAnchorTarget<'_>,
        mut m: u64,
        idx: usize,
        scan_lead: bool,
        partner_mask32: u32,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_lead = start_off + usize::from(anchor.lead_min_prefix);
        let min_suf = usize::from(anchor.trail_min_suffix);
        while m != 0 {
            let lane = (m.trailing_zeros() as usize) / 5;
            m &= m - 1;
            let hit_pos = idx + lane;
            let Some(lead_pos) = (if scan_lead {
                Some(hit_pos)
            } else {
                hit_pos.checked_sub(delta)
            }) else {
                continue;
            };
            if lead_pos < min_lead || lead_pos + delta + min_suf >= len_usize {
                continue;
            }
            if delta == 0 {
                if self.verify_packed_candidate_window(target, lead_pos) {
                    return true;
                }
                continue;
            }
            let partner_pos = if scan_lead {
                lead_pos + delta
            } else {
                lead_pos
            };
            let Some(partner_res) =
                MemberPos0::try_from_usize(partner_pos).and_then(|p| unpack_residue_at(packed, p))
            else {
                return false;
            };
            if (partner_mask32 & (1u32 << partner_res.as_u8())) != 0
                && self.verify_packed_candidate_window(target, lead_pos)
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(super) fn is_match_packed_dual_anchor(
        &self,
        target: PackedAnchorTarget<'_>,
        l_code: u8,
        t_code: u8,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            len_usize,
            anchor,
            ..
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let delta_byte = (delta * 5) >> 3;
        let delta_bit = (delta * 5) & 7;
        let min_suf = usize::from(anchor.trail_min_suffix);
        let tail_limit = len_usize.saturating_sub(delta + min_suf);

        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        while idx + 24 + delta <= len_usize && byte_idx + delta_byte + 16 <= packed.len() {
            let lead128 = read_u128_le_at(packed, byte_idx);
            let trail128 = read_u128_le_at(packed, byte_idx + delta_byte) >> delta_bit;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Explicitly extracting low 60 bits of u128 into u64 via MASK_60BIT_12LANES"
            )]
            let (w_lead0, w_lead1, w_trail0, w_trail1) = (
                (lead128 as u64) & MASK_60BIT_12LANES,
                ((lead128 >> 60) as u64) & MASK_60BIT_12LANES,
                (trail128 as u64) & MASK_60BIT_12LANES,
                ((trail128 >> 60) as u64) & MASK_60BIT_12LANES,
            );
            if packed_12x_5bit_has_pair_eq(w_lead0, l_code, w_trail0, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_12x_5bit_pair_eq_mask(w_lead0, l_code, w_trail0, t_code),
                    idx,
                    tail_limit,
                )
            {
                return true;
            }
            if packed_12x_5bit_has_pair_eq(w_lead1, l_code, w_trail1, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_12x_5bit_pair_eq_mask(w_lead1, l_code, w_trail1, t_code),
                    idx + 12,
                    tail_limit,
                )
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize
            && idx + delta + 8 <= len_usize
            && byte_idx + delta_byte + 6 <= packed.len()
        {
            let lb = &packed[byte_idx..byte_idx + 5];
            let w_lead = u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0]);
            let tb = &packed[byte_idx + delta_byte..byte_idx + delta_byte + 6];
            let w_trail = (u64::from_le_bytes([tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], 0, 0])
                >> delta_bit)
                & 0x0000_00FF_FFFF_FFFF;

            if packed_8x_5bit_has_pair_eq(w_lead, l_code, w_trail, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_8x_5bit_pair_eq_mask(w_lead, l_code, w_trail, t_code),
                    idx,
                    tail_limit,
                )
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        self.is_match_packed_dual_anchor_tail(target, l_code, t_code, idx, byte_idx, tail_limit)
    }

    #[inline]
    pub(super) fn verify_dual_anchor_swar_word(
        &self,
        target: PackedAnchorTarget<'_>,
        mut m: u64,
        idx: usize,
        tail_limit: usize,
    ) -> bool {
        let min_lead = target.start_off + usize::from(target.anchor.lead_min_prefix);
        while m != 0 {
            let lane = (m.trailing_zeros() as usize) / 5;
            m &= m - 1;
            let lead_pos = idx + lane;
            if lead_pos >= min_lead
                && lead_pos < tail_limit
                && self.verify_packed_candidate_window(target, lead_pos)
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(super) fn is_match_packed_dual_anchor_tail(
        &self,
        target: PackedAnchorTarget<'_>,
        l_code: u8,
        t_code: u8,
        mut idx: usize,
        mut byte_idx: usize,
        tail_limit: usize,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_lead = start_off + usize::from(anchor.lead_min_prefix);
        while idx < tail_limit && byte_idx < packed.len() {
            let w = if idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let lb = &packed[byte_idx..byte_idx + 5];
                u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0])
            } else {
                load_partial_5bit_word(&packed[byte_idx..], tail_limit - idx)
            };
            if packed_8x_5bit_has_lane_eq(w, l_code) {
                let mut m = packed_8x_5bit_lane_eq_mask(w, l_code);
                while m != 0 {
                    let lane = (m.trailing_zeros() as usize) / 5;
                    m &= m - 1;
                    let lead_pos = idx + lane;
                    if lead_pos >= min_lead && lead_pos < tail_limit {
                        let Some(r_trail) = MemberPos0::try_from_usize(lead_pos + delta)
                            .and_then(|p| unpack_residue_at(packed, p))
                        else {
                            return false;
                        };
                        if r_trail.as_u8() == t_code
                            && self.verify_packed_candidate_window(target, lead_pos)
                        {
                            return true;
                        }
                    }
                }
            }
            idx += 8;
            byte_idx += 5;
        }
        false
    }

    #[inline]
    pub(super) fn verify_packed_candidate_window(
        &self,
        target: PackedAnchorTarget<'_>,
        lead_pos: usize,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let max_pre = usize::from(anchor.lead_max_prefix);
        let max_suf = usize::from(anchor.trail_max_suffix);
        let win_start = lead_pos.saturating_sub(max_pre).max(start_off);
        let win_end = (lead_pos + delta + 1 + max_suf).min(len_usize);
        let win_len = win_end - win_start;
        let mut buf = [Residue::A; 64];
        if !unpack_packed_window(packed, win_start, win_len, &mut buf) {
            return false;
        }
        if anchor.exact_pair_only {
            true
        } else {
            self.find_first_unanchored_shift_or(&buf[..win_len])
                .is_some()
        }
    }

    #[inline]
    pub(super) fn can_skip_idle_swar_word(&self, w: u64) -> bool {
        if let Some(first_code) = self.first_fixed_code {
            !packed_8x_5bit_has_lane_eq(w, first_code) && packed_8x_5bit_all_below_26(w)
        } else if let Some(first_class) = self.first_small_class {
            !first_class.has_lane8_eq(w) && packed_8x_5bit_all_below_26(w)
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn scan_packed_scalar_range(
        &self,
        packed: &[u8],
        idx: &mut usize,
        limit: usize,
        state: &mut u64,
    ) -> PackedScalarScanOutcome {
        let accept = self.fwd.accept_bit;
        let mut s = *state;
        let mut cur = *idx;
        while cur < limit {
            let Some(res) =
                MemberPos0::try_from_usize(cur).and_then(|p| unpack_residue_at(packed, p))
            else {
                *idx = cur;
                *state = s;
                return PackedScalarScanOutcome::InvalidPacked;
            };
            s = self.fwd.step(s, res);
            cur += 1;
            if (s & accept) == 0 {
                *idx = cur;
                *state = s;
                return PackedScalarScanOutcome::Matched;
            }
        }
        *idx = cur;
        *state = s;
        PackedScalarScanOutcome::Exhausted
    }

    #[inline]
    pub(super) fn is_match_packed_swar(
        &self,
        packed: &[u8],
        start_off: usize,
        len_usize: usize,
    ) -> bool {
        let mut state = !0u64;
        let accept = self.fwd.accept_bit;
        let mut idx = start_off;
        let mut byte_idx = (start_off >> 3) * 5;

        if (start_off & 7) != 0 {
            let first_aligned = ((start_off & !7) + 8).min(len_usize);
            match self.scan_packed_scalar_range(packed, &mut idx, first_aligned, &mut state) {
                PackedScalarScanOutcome::Matched => return true,
                PackedScalarScanOutcome::InvalidPacked => return false,
                PackedScalarScanOutcome::Exhausted => {}
            }
            if idx == len_usize {
                return false;
            }
            byte_idx = (idx >> 3) * 5;
        }

        if self.fwd.opt_mask_0 == 0 && self.fwd.start_entry_mask == 1 {
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64 && self.can_skip_idle_swar_word(w) {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = (state << 1) | self.fwd.char_masks[res.as_usize()];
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
        } else {
            let entry_mask32 = self.first_entry_mask32;
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64 && self.can_skip_idle_swar_word(w) {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        if state == !0u64 && (entry_mask32 & (1u32 << res.as_u8())) == 0 {
                            continue;
                        }
                        state = self.fwd.step(state, res);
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
        }
        matches!(
            self.scan_packed_scalar_range(packed, &mut idx, len_usize, &mut state),
            PackedScalarScanOutcome::Matched
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PackedScalarScanOutcome {
    Matched,
    Exhausted,
    InvalidPacked,
}

impl MultiBranchShiftOr {
    #[inline]
    fn scan_packed_scalar_range(
        &self,
        packed: &[u8],
        idx: &mut usize,
        limit: usize,
        state: &mut u64,
    ) -> PackedScalarScanOutcome {
        let accept = self.accept_mask;
        let mut s = *state;
        let mut cur = *idx;
        while cur < limit {
            let Some(res) =
                MemberPos0::try_from_usize(cur).and_then(|p| unpack_residue_at(packed, p))
            else {
                *idx = cur;
                *state = s;
                return PackedScalarScanOutcome::InvalidPacked;
            };
            s = self.step(s, res.as_usize());
            cur += 1;
            if (s & accept) != accept {
                *idx = cur;
                *state = s;
                return PackedScalarScanOutcome::Matched;
            }
        }
        *idx = cur;
        *state = s;
        PackedScalarScanOutcome::Exhausted
    }

    #[inline]
    pub(super) fn is_match_packed_subwindow(
        &self,
        packed: &[u8],
        start_off: usize,
        len_usize: usize,
    ) -> bool {
        let slice_len = len_usize.saturating_sub(start_off);
        if slice_len < self.min_len || packed.len() < packed_5bit_byte_len(len_usize) {
            return false;
        }
        let mut state = !0u64;
        let accept = self.accept_mask;
        let mut idx = start_off;
        let mut byte_idx = (start_off >> 3) * 5;

        if (start_off & 7) != 0 {
            let first_aligned = ((start_off & !7) + 8).min(len_usize);
            match self.scan_packed_scalar_range(packed, &mut idx, first_aligned, &mut state) {
                PackedScalarScanOutcome::Matched => return true,
                PackedScalarScanOutcome::InvalidPacked => return false,
                PackedScalarScanOutcome::Exhausted => {}
            }
            if idx == len_usize {
                return false;
            }
            byte_idx = (idx >> 3) * 5;
        }

        if self.opt_mask_0 == 0 {
            let clear_entry = !self.start_entry_mask;
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64
                    && let Some(first_class) = self.first_small_class
                    && !first_class.has_lane8_eq(w)
                    && packed_8x_5bit_all_below_26(w)
                {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = ((state << 1) & clear_entry) | self.char_masks[res.as_usize()];
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) != accept {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
        } else {
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = self.step(state, res.as_usize());
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) != accept {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
        }
        matches!(
            self.scan_packed_scalar_range(packed, &mut idx, len_usize, &mut state),
            PackedScalarScanOutcome::Matched
        )
    }
}

/// Compiled bit-parallel Shift-Or (Baeza-Yates) and SIMD Teddy pattern matcher supporting both
/// PROSITE (`C-x(2,4)-C`) and ELM/SLiM (`[RK].[^P][ST]P`, `^M.{0,1}[ST]`, `KDEL$`) motifs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrositePattern {
    pub(super) branches: Vec<PrositeBranch>,
    pub(super) multi_branch: Option<MultiBranchShiftOr>,
    pub(super) dialect: MotifSyntaxDialect,
    pub(super) anchors: TerminalAnchorSpec,
    pub(super) min_len: usize,
    pub(super) max_len: usize,
    pub(super) composition_bounds: MotifCompositionBounds,
    pub(super) strict_syncmer_anchors: Vec<SyncmerBucketId>,
}

impl PrositePattern {
    /// Compiles a PROSITE, ELM (`SLiM`), or `@<named_motif>` string into a [`PrositePattern`].
    pub fn compile(pattern: &str) -> anyhow::Result<Self> {
        let raw_trimmed = pattern.trim();
        if raw_trimmed.is_empty() {
            anyhow::bail!("Empty motif pattern");
        }
        let trimmed = if raw_trimmed.starts_with('@') {
            let resolved = super::catalog::resolve_named_motif(raw_trimmed)?;
            if resolved.category.is_3di() {
                anyhow::bail!(
                    "Named motif '@{}' is a 3Di structural motif (use 'motif_3di = \"@{}\"' instead of 'motif')",
                    resolved.handle_id,
                    resolved.handle_id
                );
            }
            resolved.pattern
        } else {
            raw_trimmed
        };
        let dialect = detect_motif_dialect(trimmed);
        let branch_strings = expand_motif_alternations(trimmed, MotifAlphabetMode::AminoAcid1D)?;
        if branch_strings.is_empty() {
            anyhow::bail!("Motif pattern compiled to 0 branches");
        }
        if branch_strings.len() > MAX_MOTIF_BRANCHES {
            anyhow::bail!(
                "Motif pattern expands to {} branches (maximum supported is {MAX_MOTIF_BRANCHES})",
                branch_strings.len()
            );
        }

        let mut branches = Vec::with_capacity(branch_strings.len());
        for b_str in &branch_strings {
            let (tokens, b_anchors) = parse_sequence_branch_tokens(b_str)?;
            branches.push(PrositeBranch::from_tokens(&tokens, b_anchors, false)?);
        }

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut anchors = branches[0].anchors;
        let mut composition_bounds = branches[0].composition_bounds;
        let mut strict_syncmer_anchors = branches[0].strict_syncmer_anchors().to_vec();

        for b in &branches {
            min_len = min_len.min(b.fwd.min_len);
            max_len = max_len.max(b.fwd.len);
            if b.anchors != anchors {
                anchors = anchors.merge(b.anchors);
            }
            composition_bounds = composition_bounds.min_with(b.composition_bounds);
            let b_strict = b.strict_syncmer_anchors();
            strict_syncmer_anchors.retain(|id| b_strict.binary_search(id).is_ok());
        }

        let multi_branch = if branches.len() >= 2 && anchors == TerminalAnchorSpec::Unanchored {
            let automata: Vec<&ShiftOrAutomaton> = branches.iter().map(|b| &b.fwd).collect();
            MultiBranchShiftOr::try_from_automata(&automata)
        } else {
            None
        };

        Ok(Self {
            branches,
            multi_branch,
            dialect,
            anchors,
            min_len,
            max_len,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    /// Compiles a 3Di structural motif pattern over the canonical Foldseek 20-state `State3Di` alphabet
    /// (`ACDEFGHIKLMNPQRSTVWY` strictly, zero 1D IUPAC expansion; `B, J, O, U, Z` rejected, plus
    /// `x`/`X`/`.` wildcards, `[...]` / `[^...]` / `{...}` classes, `(n)` / `(n,m)` / `{n}` / `{n,m}`
    /// / `?` bounded quantifiers, `|` alternations, quantified parenthesized groups, or `@3di_*`
    /// named motifs) into a bit-parallel Shift-Or `PrositePattern`
    /// (`INV-3DI-MOTIF-ALPHABET-AND-BRANCH-PARITY-1`).
    pub fn compile_3di(pattern: &str) -> anyhow::Result<Self> {
        let raw_trimmed = pattern.trim();
        if raw_trimmed.is_empty() {
            anyhow::bail!("Empty 3Di motif pattern");
        }
        let resolved_str = if raw_trimmed.starts_with('@') {
            let resolved = super::catalog::resolve_named_motif(raw_trimmed)?;
            if !resolved.category.is_3di() {
                anyhow::bail!(
                    "Named motif '@{}' is a 1D amino acid motif (use 'motif = \"@{}\"' instead of 'motif_3di')",
                    resolved.handle_id,
                    resolved.handle_id
                );
            }
            resolved.pattern
        } else {
            raw_trimmed
        };
        let branch_strings =
            expand_motif_alternations(resolved_str, MotifAlphabetMode::Structural3Di)?;
        if branch_strings.is_empty() {
            anyhow::bail!("3Di motif pattern compiled to 0 branches");
        }
        if branch_strings.len() > MAX_MOTIF_BRANCHES {
            anyhow::bail!(
                "3Di motif pattern expands to {} branches (maximum supported is {MAX_MOTIF_BRANCHES})",
                branch_strings.len()
            );
        }

        let mut branches = Vec::with_capacity(branch_strings.len());
        for b_str in &branch_strings {
            let tokens = parse_3di_branch_tokens(b_str)?;
            branches.push(PrositeBranch::from_tokens(
                &tokens,
                TerminalAnchorSpec::Unanchored,
                true,
            )?);
        }

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut composition_bounds = branches[0].composition_bounds;
        let mut strict_syncmer_anchors = branches[0].strict_syncmer_anchors().to_vec();
        for b in &branches {
            min_len = min_len.min(b.fwd.min_len);
            max_len = max_len.max(b.fwd.len);
            composition_bounds = composition_bounds.min_with(b.composition_bounds);
            let b_strict = b.strict_syncmer_anchors();
            strict_syncmer_anchors.retain(|id| b_strict.binary_search(id).is_ok());
        }

        Ok(Self {
            branches,
            multi_branch: None,
            dialect: MotifSyntaxDialect::Structural3Di,
            anchors: TerminalAnchorSpec::Unanchored,
            min_len,
            max_len,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    /// Returns `true` iff every branch has either a Tier 1A conjunctive or Tier 1B disjunctive
    /// Section 5 Open Syncmer anchor plan.
    #[inline]
    #[must_use]
    pub fn has_all_branches_syncmer_plan(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|b| !b.syncmer_plan.is_none())
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.max_len
    }

    #[inline]
    #[must_use]
    pub const fn min_len(&self) -> usize {
        self.min_len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.max_len == 0
    }

    #[inline]
    #[must_use]
    pub const fn dialect(&self) -> MotifSyntaxDialect {
        self.dialect
    }

    #[inline]
    #[must_use]
    pub const fn anchors(&self) -> TerminalAnchorSpec {
        self.anchors
    }

    /// Returns `true` iff every alternation branch in this pattern is N-terminally anchored (`<` / `^`).
    #[inline]
    #[must_use]
    pub fn is_n_anchored(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|b| b.anchors.is_n_anchored())
    }

    /// Returns `true` iff every alternation branch in this pattern is C-terminally anchored (`>` / `$`).
    #[inline]
    #[must_use]
    pub fn is_c_anchored(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|b| b.anchors.is_c_anchored())
    }

    /// Returns `(requires_intact_n, requires_intact_c)` across all alternation branches (`INV-TERMINUS-PREDICATE-GUARD-1`).
    ///
    /// A component is `true` iff **every** branch of this pattern requires that biological terminus to match,
    /// allowing `Section 6` terminus bit-planes to prune non-intact sequences with zero false negatives.
    #[inline]
    #[must_use]
    pub fn required_termini_for_any_branch(&self) -> (bool, bool) {
        (self.is_n_anchored(), self.is_c_anchored())
    }

    /// Returns `true` iff **any** alternation branch carries an N- or C-terminal anchor (`<`/`^` or `>`/`$`).
    #[inline]
    #[must_use]
    pub const fn has_any_terminal_anchor(&self) -> bool {
        self.anchors.is_anchored()
    }

    #[inline]
    #[must_use]
    pub fn branches(&self) -> &[PrositeBranch] {
        &self.branches
    }

    /// Returns `true` iff this pattern packed its `>= 2` unanchored branches into a single 64-bit
    /// guard-bit-isolated [`MultiBranchShiftOr`] word (`INV-MOTIF-MULTIBRANCH-GUARD-1`).
    #[inline]
    #[must_use]
    pub const fn has_multi_branch_packed_shift_or(&self) -> bool {
        self.multi_branch.is_some()
    }

    /// Computes exact quantized whole-protein electrostatic (`NetChargePh74` & `IsoelectricPoint`)
    /// lower bounds (when an upper length ceiling `max_len` or `BothTermini` length bound is known)
    /// and `BothTermini` upper bounds across `self.branches` (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
    #[must_use]
    pub fn electrostatic_bounds_for_max_len(
        &self,
        max_len: Option<u16>,
    ) -> MotifElectrostaticBounds {
        if self.dialect == MotifSyntaxDialect::Structural3Di || self.branches.is_empty() {
            return MotifElectrostaticBounds::default();
        }
        let eff_max_len = match (self.composition_bounds.max_len, max_len) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let mut min_charge_q: Option<i8> = None;
        let mut min_pi_q: Option<u8> = None;
        if let Some(max_l) = eff_max_len {
            for b in &self.branches {
                if let Some((q_c, q_p)) = b.electrostatic_bounds.lower_bounds_for_max_len(max_l) {
                    min_charge_q = Some(min_charge_q.map_or(q_c, |cur| cur.min(q_c)));
                    min_pi_q = Some(min_pi_q.map_or(q_p, |cur| cur.min(q_p)));
                }
            }
        }
        let mut max_charge_q: Option<i8> = None;
        let mut max_pi_q: Option<u8> = None;
        let mut all_feasible_have_upper = true;
        let mut any_feasible = false;
        for b in &self.branches {
            if let Some(max_l) = eff_max_len
                && b.fwd.min_len > usize::from(max_l)
            {
                continue;
            }
            any_feasible = true;
            if let (Some(hi_c), Some(hi_p)) = (
                b.electrostatic_bounds.both_termini_max_charge_q,
                b.electrostatic_bounds.both_termini_max_pi_q,
            ) {
                max_charge_q = Some(max_charge_q.map_or(hi_c, |cur| cur.max(hi_c)));
                max_pi_q = Some(max_pi_q.map_or(hi_p, |cur| cur.max(hi_p)));
            } else {
                all_feasible_have_upper = false;
                break;
            }
        }
        if !any_feasible || !all_feasible_have_upper {
            max_charge_q = None;
            max_pi_q = None;
        }
        MotifElectrostaticBounds {
            min_charge_q,
            max_charge_q,
            min_pi_q,
            max_pi_q,
        }
    }

    /// Returns the compile-time [`MotifCompositionBounds`] for this pattern.
    #[inline]
    #[must_use]
    pub const fn composition_bounds(&self) -> &MotifCompositionBounds {
        &self.composition_bounds
    }

    /// Returns the sorted, deduplicated strictly context-free (`t = 2`) Open Syncmer buckets
    /// extracted from fixed literal runs of length `>= 7` mandatory across all branches.
    #[inline]
    #[must_use]
    pub fn strict_syncmer_anchors(&self) -> &[SyncmerBucketId] {
        &self.strict_syncmer_anchors
    }

    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound tuples
    /// `(terminus, metric, window_len, min_value)` implied by an N-anchored (`<...` / `^...`)
    /// or C-anchored (`...>` / `...$`) amino acid motif at its natural clamped window length
    /// $W = \text{max\_len.clamp}(8, 64)$ (`INV-TERMINAL-SOA-SOUNDNESS`).
    #[must_use]
    pub fn synthesized_terminal_bounds(&self) -> Vec<(TerminusKind, TerminalMetricKind, u8, f32)> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to [MIN_TERMINAL_WINDOW_LEN, MAX_TERMINAL_WINDOW_LEN] (8..=64) which fits in u8"
        )]
        let w = self.max_len.clamp(
            usize::from(MIN_TERMINAL_WINDOW_LEN),
            usize::from(MAX_TERMINAL_WINDOW_LEN),
        ) as u8;
        self.synthesized_terminal_bounds_for_window(w)
    }

    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound tuples
    /// `(terminus, metric, window_len, min_value)` for a specific `window_len` (`8..=64`)
    /// implied by this anchored motif (`INV-TERMINAL-SOA-SOUNDNESS`).
    #[must_use]
    pub fn synthesized_terminal_bounds_for_window(
        &self,
        window_len: u8,
    ) -> Vec<(TerminusKind, TerminalMetricKind, u8, f32)> {
        if self.dialect == MotifSyntaxDialect::Structural3Di
            || !self.anchors.is_anchored()
            || self.branches.is_empty()
            || !(MIN_TERMINAL_WINDOW_LEN..=MAX_TERMINAL_WINDOW_LEN).contains(&window_len)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
            let mut min_gravy = f32::INFINITY;
            let mut min_charge = f32::INFINITY;
            let mut all_anchored = true;
            for b in &self.branches {
                if let Some((bg, bc)) = branch_terminal_lower_bounds(b, terminus, window_len) {
                    min_gravy = min_gravy.min(bg);
                    min_charge = min_charge.min(bc);
                } else {
                    all_anchored = false;
                    break;
                }
            }
            if !all_anchored {
                continue;
            }
            if min_gravy.is_finite() && min_gravy > -4.45 {
                out.push((
                    terminus,
                    TerminalMetricKind::Gravy,
                    window_len,
                    min_gravy - 1e-4,
                ));
            }
            let trivial_charge_floor = -(f32::from(window_len)) + 0.05;
            if min_charge.is_finite() && min_charge > trivial_charge_floor {
                out.push((
                    terminus,
                    TerminalMetricKind::NetChargePh74,
                    window_len,
                    min_charge - 1e-4,
                ));
            }
        }
        out
    }

    /// Scans a [`crate::types::PolypeptideSlice`] and returns the 0-based ending position of the
    /// first match, skipping any anchored branch whose required biological terminus is not intact
    /// (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[inline]
    #[must_use]
    pub fn find_first(&self, slice: crate::types::PolypeptideSlice<'_>) -> Option<usize> {
        let seq = slice.residues();
        let termini = slice.termini();
        if seq.len() < self.min_len {
            return None;
        }
        if let Some(multi) = &self.multi_branch {
            return multi.find_first(seq);
        }
        if self.branches.len() == 1 {
            let b = &self.branches[0];
            return b
                .anchors
                .is_satisfied_by(termini)
                .then(|| b.find_first(seq))
                .flatten();
        }
        self.branches
            .iter()
            .filter(|b| b.anchors.is_satisfied_by(termini))
            .filter_map(|b| b.find_first(seq))
            .min()
    }

    /// Returns the first 0-based half-open match interval `Some((start_0based, end_exclusive))`
    /// on `seq` when the pattern is unanchored (`TerminalAnchorSpec::Unanchored`), without heap allocation.
    #[inline]
    #[must_use]
    pub fn find_first_unanchored_span_0based(&self, seq: &[Residue]) -> Option<(usize, usize)> {
        if self.anchors.is_anchored() || seq.len() < self.min_len {
            return None;
        }
        for b in &self.branches {
            if !b.anchors.is_anchored()
                && let Some(end_idx) = b.find_first(seq)
            {
                let start_idx = b.rev.resolve_longest_start(seq, end_idx);
                return Some((start_idx, end_idx + 1));
            }
        }
        None
    }

    /// Scans a [`crate::types::PolypeptideSlice`] and returns all 1-based inclusive [`MotifSpan`]
    /// intervals matching the compiled PROSITE or ELM pattern (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`,
    /// `INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[must_use]
    pub fn find_all_spans(&self, slice: crate::types::PolypeptideSlice<'_>) -> Vec<MotifSpan> {
        let seq = slice.residues();
        let termini = slice.termini();
        let mut spans = Vec::new();
        if seq.len() < self.min_len {
            return spans;
        }
        if let Some(multi) = &self.multi_branch {
            let hit_mask = multi.matched_branch_mask(seq);
            if hit_mask == 0 {
                return spans;
            }
            for (idx, branch) in self.branches.iter().enumerate() {
                if ((hit_mask >> idx) & 1) != 0 {
                    branch.append_spans(seq, &mut spans);
                }
            }
        } else {
            for branch in &self.branches {
                if branch.anchors.is_satisfied_by(termini) {
                    branch.append_spans(seq, &mut spans);
                }
            }
        }
        if spans.len() > 1 {
            // For overlapping variable-length matches sharing the same `start_pos`, keep the longest (`max end_pos`).
            spans.sort_unstable_by_key(|s| (s.start_pos, core::cmp::Reverse(s.end_pos)));
            spans.dedup_by_key(|s| s.start_pos);
            if self.branches.len() > 1 && spans.len() > 1 {
                spans.sort_unstable_by_key(|s| (s.end_pos, s.start_pos));
                spans.dedup_by_key(|s| s.end_pos);
            }
            spans.sort_unstable_by_key(|s| (s.start_pos, s.end_pos));
        }
        spans
    }

    /// Scans an unpacked `&[Residue]` slice and returns all distinct 1-based inclusive
    /// `(start_pos, end_pos)` [`MotifSpan`] intervals without collapsing variable-spacer
    /// matches that share the same `start_pos` (`INV-METAL-MOTIF-STOICH-VALENCE-1`).
    #[must_use]
    pub(crate) fn find_all_distinct_spans(&self, seq: &[Residue]) -> Vec<MotifSpan> {
        let mut spans = Vec::new();
        if seq.len() < self.min_len {
            return spans;
        }
        for branch in &self.branches {
            branch.append_spans(seq, &mut spans);
        }
        if spans.len() > 1 {
            spans.sort_unstable_by_key(|s| (s.start_pos, s.end_pos));
            spans.dedup();
        }
        spans
    }

    /// Returns `true` if `slice` matches the compiled PROSITE or ELM motif under its biological
    /// terminus provenance (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[inline]
    #[must_use]
    pub fn is_match(&self, slice: crate::types::PolypeptideSlice<'_>) -> bool {
        let seq = slice.residues();
        let termini = slice.termini();
        if seq.len() < self.min_len {
            return false;
        }
        if let Some(multi) = &self.multi_branch {
            return multi.find_first(seq).is_some();
        }
        self.branches
            .iter()
            .any(|b| b.anchors.is_satisfied_by(termini) && b.find_first(seq).is_some())
    }

    /// Scans a 5-bit packed centroid buffer directly assuming `SequenceTermini::BOTH_INTACT`.
    #[inline]
    #[must_use]
    pub fn is_match_packed(&self, packed: &[u8], len: u16) -> bool {
        self.is_match_packed_subwindow(packed, 0, len)
    }

    /// Terminus-aware 5-bit packed scan (`INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[inline]
    #[must_use]
    pub fn is_match_packed_with_termini(
        &self,
        packed: &[u8],
        len: u16,
        termini: crate::types::SequenceTermini,
    ) -> bool {
        self.is_match_packed_subwindow_with_termini(packed, 0, len, termini)
    }

    /// Scans a 0-based sub-window `[start_0based .. start_0based + slice_len)` inside a 5-bit
    /// packed residue buffer directly assuming `SequenceTermini::BOTH_INTACT` for the sub-window.
    #[inline]
    #[must_use]
    pub fn is_match_packed_subwindow(
        &self,
        packed: &[u8],
        start_0based: u16,
        slice_len: u16,
    ) -> bool {
        self.is_match_packed_subwindow_with_termini(
            packed,
            start_0based,
            slice_len,
            crate::types::SequenceTermini::BOTH_INTACT,
        )
    }

    /// Terminus-aware 5-bit packed sub-window scan (`INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[inline]
    #[must_use]
    pub fn is_match_packed_subwindow_with_termini(
        &self,
        packed: &[u8],
        start_0based: u16,
        slice_len: u16,
        termini: crate::types::SequenceTermini,
    ) -> bool {
        let len_usize = usize::from(slice_len);
        if len_usize < self.min_len {
            return false;
        }
        let start_usize = usize::from(start_0based);
        let Some(end_usize) = start_usize.checked_add(len_usize) else {
            return false;
        };
        if end_usize > usize::from(u16::MAX) || packed.len() < packed_5bit_byte_len(end_usize) {
            return false;
        }
        let block_start = start_usize & !7;
        let byte_start = (block_start >> 3) * 5;
        let rem = start_usize & 7;
        let aligned_packed = &packed[byte_start..];
        let aligned_end = rem + len_usize;
        if let Some(multi) = &self.multi_branch {
            return multi.is_match_packed_subwindow(aligned_packed, rem, aligned_end);
        }
        self.branches.iter().any(|b| {
            b.anchors.is_satisfied_by(termini)
                && b.is_match_packed_subwindow(aligned_packed, rem, aligned_end)
        })
    }

    /// Returns `true` if unpacked `states` matches the compiled 3Di structural motif anywhere.
    #[inline]
    #[must_use]
    pub fn is_match_3di(&self, states: &[State3Di]) -> bool {
        if states.len() < self.min_len {
            return false;
        }
        for branch in &self.branches {
            if states.len() < branch.fwd.min_len {
                continue;
            }
            let mut state = !0u64;
            for &st in states {
                state = branch.fwd.step_with_entry(state, st.as_usize(), true);
                if (state & branch.fwd.accept_bit) == 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Scans an unpacked `&[State3Di]` slice and returns all 1-based inclusive [`MotifSpan`]
    /// intervals matching the compiled 3Di structural motif across all branches.
    #[must_use]
    pub fn find_all_spans_3di(&self, states: &[State3Di]) -> Vec<MotifSpan> {
        let mut spans = Vec::new();
        if states.len() < self.min_len {
            return spans;
        }
        for branch in &self.branches {
            if states.len() < branch.fwd.min_len {
                continue;
            }
            let mut state = !0u64;
            for (end_idx, &st) in states.iter().enumerate() {
                state = branch.fwd.step_with_entry(state, st.as_usize(), true);
                if (state & branch.fwd.accept_bit) == 0 {
                    let start_idx = branch.rev.resolve_longest_start_3di(states, end_idx);
                    push_span_1based(&mut spans, start_idx, end_idx);
                }
            }
        }
        if self.branches.len() > 1 {
            spans.sort_unstable_by_key(|sp| (sp.start_pos, sp.end_pos));
            spans.dedup();
        }
        spans
    }

    /// Scans a 5-bit packed `State3Di` buffer directly without allocating a `Vec<State3Di>`
    /// across all compiled 3Di alternation branches (`INV-3DI-MOTIF-ALPHABET-AND-BRANCH-PARITY-1`).
    #[inline]
    #[must_use]
    pub fn is_match_packed_3di(&self, packed: &[u8], len: usize) -> bool {
        if len < self.min_len {
            return false;
        }
        self.branches.iter().any(|branch| {
            len >= branch.fwd.min_len && branch_is_match_packed_3di(branch, packed, len)
        })
    }

    /// Marks 0-based positions in `mask` (`len >= residues.len()`) within a matched 1-based inclusive
    /// span `[start_pos..=end_pos]` (`<= 64` residues) that align to any token whose canonical 20-AA
    /// allowed set has cardinality `1..=max_canon_allowed` (`INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`).
    pub fn mark_constrained_match_positions(
        &self,
        residues: &[Residue],
        start_pos: u16,
        end_pos: u16,
        max_canon_allowed: usize,
        mask: &mut [bool],
    ) {
        let _ = self.mark_token_range_match_positions(
            residues,
            start_pos,
            end_pos,
            0..64,
            max_canon_allowed,
            mask,
        );
    }

    /// Marks 0-based positions in `mask` (`len >= residues.len()`) within a candidate 1-based inclusive
    /// span `[start_pos..=end_pos]` (`<= 63` residues) that align in a valid full-pattern parse to any
    /// single-residue token (`canon_count == 1`) whose token index lies inside `token_range`, returning
    /// `true` iff `[start_pos..=end_pos]` is a valid parse of at least one branch.
    pub fn mark_exact_token_range_match_positions(
        &self,
        residues: &[Residue],
        start_pos: u16,
        end_pos: u16,
        token_range: core::ops::Range<usize>,
        mask: &mut [bool],
    ) -> bool {
        self.mark_token_range_match_positions(residues, start_pos, end_pos, token_range, 1, mask)
    }

    fn mark_token_range_match_positions(
        &self,
        residues: &[Residue],
        start_pos: u16,
        end_pos: u16,
        token_range: core::ops::Range<usize>,
        max_canon_allowed: usize,
        mask: &mut [bool],
    ) -> bool {
        let Some(s0) = start_pos.checked_sub(1).map(usize::from) else {
            return false;
        };
        let e0 = usize::from(end_pos);
        if s0 >= e0 || e0 > residues.len() || e0 > mask.len() {
            return false;
        }
        let sub = &residues[s0..e0];
        if sub.len() > 63 {
            return false;
        }
        let mut any_matched = false;
        for branch in &self.branches {
            if branch.mark_constrained_slice_positions(
                sub,
                &token_range,
                max_canon_allowed,
                &mut mask[s0..e0],
            ) {
                any_matched = true;
            }
        }
        any_matched
    }
}

impl PrositeBranch {
    fn mark_constrained_slice_positions(
        &self,
        sub: &[Residue],
        token_range: &core::ops::Range<usize>,
        max_canon_allowed: usize,
        sub_mask: &mut [bool],
    ) -> bool {
        let m = sub.len();
        let ntok = self.tokens.len();
        if m == 0 || m > 63 || ntok == 0 || ntok > 64 {
            return false;
        }
        let mut tok_match_masks = [0u64; 64];
        let mut fwd_reach = [0u64; 65];
        fwd_reach[0] = 1u64;

        for (t, tok) in self.tokens.iter().enumerate() {
            let mut mm = 0u64;
            for (p, &res) in sub.iter().enumerate() {
                if tok.allowed[res.as_usize()] {
                    mm |= 1u64 << p;
                }
            }
            tok_match_masks[t] = mm;
            let cur = fwd_reach[t];
            if cur == 0 {
                return false;
            }
            let min_r = tok.quantifier.min_usize();
            let max_r = tok.quantifier.max_usize();
            let mut next = 0u64;
            for pos in 0..=m {
                if ((cur >> pos) & 1) == 0 {
                    continue;
                }
                for rep in 0..=max_r {
                    if rep >= min_r {
                        next |= 1u64 << (pos + rep);
                    }
                    if rep < max_r && pos + rep < m && ((mm >> (pos + rep)) & 1) != 0 {
                        continue;
                    }
                    break;
                }
            }
            fwd_reach[t + 1] = next;
        }

        if ((fwd_reach[ntok] >> m) & 1) == 0 {
            return false;
        }

        let mut bwd_reach = 1u64 << m;
        for t in (0..ntok).rev() {
            let tok = &self.tokens[t];
            let mm = tok_match_masks[t];
            let cur_fwd = fwd_reach[t];
            let min_r = tok.quantifier.min_usize();
            let max_r = tok.quantifier.max_usize();
            let canon_count = tok.allowed[..20].iter().filter(|&&b| b).count();
            let is_constrained =
                token_range.contains(&t) && (1..=max_canon_allowed).contains(&canon_count);
            let mut prev_bwd = 0u64;

            for pos in 0..=m {
                if ((cur_fwd >> pos) & 1) == 0 {
                    continue;
                }
                for rep in 0..=max_r {
                    let end_p = pos + rep;
                    if rep >= min_r && ((bwd_reach >> end_p) & 1) != 0 {
                        prev_bwd |= 1u64 << pos;
                        if is_constrained {
                            for slot in &mut sub_mask[pos..end_p] {
                                *slot = true;
                            }
                        }
                    }
                    if rep < max_r && end_p < m && ((mm >> end_p) & 1) != 0 {
                        continue;
                    }
                    break;
                }
            }
            bwd_reach = prev_bwd;
        }
        true
    }
}

#[inline]
pub(super) fn push_span_1based(spans: &mut Vec<MotifSpan>, start_idx: usize, end_idx: usize) {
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

#[derive(Copy, Clone)]
pub(super) struct PackedAnchorTarget<'a> {
    pub(super) packed: &'a [u8],
    pub(super) start_off: usize,
    pub(super) len_usize: usize,
    pub(super) anchor: &'a TeddyAnchorPair,
}

#[inline]
pub(super) fn read_u64_le_at(bytes: &[u8], offset: usize) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buf)
}

#[inline]
pub(super) fn read_u128_le_at(bytes: &[u8], offset: usize) -> u128 {
    let mut buf = [0u8; 16];
    buf.copy_from_slice(&bytes[offset..offset + 16]);
    u128::from_le_bytes(buf)
}

/// Loads `rem_lanes` (`1..=7`) 5-bit lanes from `tail_bytes` into a 40-bit SWAR word, filling unused
/// upper lanes with `0x1F` (`31`) so they never match any valid residue discriminant (`0..26`).
#[inline]
pub(super) fn load_partial_5bit_word(tail_bytes: &[u8], rem_lanes: usize) -> u64 {
    let mut b = [0xFFu8; 8];
    let n = tail_bytes.len().min(5);
    b[..n].copy_from_slice(&tail_bytes[..n]);
    let raw = u64::from_le_bytes(b);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rem_lanes.min(7) * 5 <= 35, which fits in u32"
    )]
    let valid_bits = (rem_lanes.min(7) * 5) as u32;
    let valid_mask = (1u64 << valid_bits) - 1;
    ((raw & valid_mask) | (!valid_mask)) & 0x0000_00FF_FFFF_FFFF
}

#[inline]
#[must_use]
pub fn unpack_packed_window(
    packed: &[u8],
    win_start: usize,
    win_len: usize,
    out: &mut [Residue; 64],
) -> bool {
    unpack_packed_window_fixed64(packed, win_start, win_len, out)
}

#[inline]
pub(super) fn count_allowed(allowed: &[bool; Residue::COUNT]) -> (usize, Option<u8>) {
    let mut count = 0usize;
    let mut single_code = None;
    for (idx, &ok) in allowed.iter().enumerate() {
        if ok {
            count += 1;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < Residue::COUNT (26), which fits in u8"
            )]
            {
                single_code = Some(idx as u8);
            }
        }
    }
    (count, if count == 1 { single_code } else { None })
}

#[inline]
pub(super) fn is_wildcard_class(allowed: &[bool; Residue::COUNT]) -> bool {
    allowed.iter().all(|&ok| ok)
}

#[inline]
pub(super) fn class_bg_prob_pp10k(allowed: &[bool; Residue::COUNT]) -> u32 {
    if is_wildcard_class(allowed) {
        return 10_000;
    }
    let mut sum = 0u32;
    for i in 0..Residue::COUNT {
        if allowed[i] {
            sum += RESIDUE_BG_FREQ_PP10K[i];
        }
    }
    sum.clamp(1, 10_000)
}

#[derive(Copy, Clone)]
pub(super) struct RigidAnchorPos {
    pub(super) allowed: [bool; Residue::COUNT],
    pub(super) prob_pp10k: u32,
    pub(super) seg_id: usize,
    pub(super) seg_offset: usize,
    pub(super) min_prefix: usize,
    pub(super) max_prefix: usize,
    pub(super) min_suffix: usize,
    pub(super) max_suffix: usize,
}

pub(super) fn collect_rigid_anchor_positions(
    tokens: &[ParsedMotifToken],
    total_min_len: usize,
    total_max_len: usize,
) -> (Vec<RigidAnchorPos>, usize) {
    let mut positions: Vec<RigidAnchorPos> = Vec::with_capacity(total_min_len);
    let mut seg_id = 0usize;
    let mut seg_offset = 0usize;
    let mut min_pre = 0usize;
    let mut max_pre = 0usize;
    let mut non_wildcard_count = 0usize;

    for tok in tokens {
        let tok_min = tok.quantifier.min_usize();
        let tok_max = tok.quantifier.max_usize();
        let prob = class_bg_prob_pp10k(&tok.allowed);
        let is_wc = is_wildcard_class(&tok.allowed);
        for r in 0..tok_min {
            if !is_wc {
                non_wildcard_count += 1;
            }
            let min_suf = total_min_len.saturating_sub(min_pre + r + 1);
            let max_suf = total_max_len.saturating_sub(max_pre + r + 1);
            positions.push(RigidAnchorPos {
                allowed: tok.allowed,
                prob_pp10k: prob,
                seg_id,
                seg_offset: seg_offset + r,
                min_prefix: min_pre + r,
                max_prefix: max_pre + r,
                min_suffix: min_suf,
                max_suffix: max_suf,
            });
        }
        min_pre += tok_min;
        max_pre += tok_max;
        if tok_min == tok_max {
            seg_offset += tok_min;
        } else {
            seg_id += 1;
            seg_offset = 0;
        }
    }
    (positions, non_wildcard_count)
}

/// Selects the lowest-probability fixed-offset mandatory residue pair `(lead, trail)` inside any
/// rigid sub-segment of `tokens` (`INV-MOTIF-TEDDY-SIMD-3`).
pub(super) fn select_teddy_anchor_pair(
    tokens: &[ParsedMotifToken],
    total_min_len: usize,
    total_max_len: usize,
) -> Option<TeddyAnchorPair> {
    let (positions, non_wildcard_count) =
        collect_rigid_anchor_positions(tokens, total_min_len, total_max_len);

    // Search for the best 2-position anchor pair (a, b) in the same rigid segment:
    let mut best_pair: Option<(u64, usize, usize)> = None;
    for i in 0..positions.len() {
        let pa = &positions[i];
        if pa.prob_pp10k >= 10_000 {
            continue;
        }
        for (j, pb) in positions.iter().enumerate().skip(i + 1) {
            if pb.seg_id != pa.seg_id || pb.prob_pp10k >= 10_000 {
                continue;
            }
            let delta = pb.seg_offset - pa.seg_offset;
            if delta > 31 {
                continue;
            }
            let mut score = u64::from(pa.prob_pp10k) * u64::from(pb.prob_pp10k);
            // Favor pairs where one or both anchors are single fixed residues or small classes (<= 4) for 5-bit SWAR skipping:
            let a_count = count_allowed(&pa.allowed).0;
            let b_count = count_allowed(&pb.allowed).0;
            if a_count == 1 && b_count == 1 {
                score /= 4;
            } else if (a_count == 1 && b_count <= 4) || (b_count == 1 && a_count <= 4) {
                score /= 3;
            } else if a_count == 1 || b_count == 1 {
                score /= 2;
            } else if a_count <= 4 && b_count <= 4 {
                score = (score * 2) / 3;
            }
            if best_pair.is_none_or(|(best_s, _, _)| score < best_s) {
                best_pair = Some((score, i, j));
            }
        }
    }

    if let Some((_, i, j)) = best_pair {
        let pa = &positions[i];
        let pb = &positions[j];
        let delta = pb.seg_offset - pa.seg_offset;
        let (Ok(d_u8), Ok(min_p), Ok(max_p), Ok(min_s), Ok(max_s)) = (
            u8::try_from(delta),
            u8::try_from(pa.min_prefix),
            u8::try_from(pa.max_prefix),
            u8::try_from(pb.min_suffix),
            u8::try_from(pb.max_suffix),
        ) else {
            return None;
        };
        let exact_pair_only = total_min_len == total_max_len
            && non_wildcard_count == 2
            && pa.min_prefix == 0
            && pb.min_suffix == 0;
        let pair_prob_pp100m = u64::from(pa.prob_pp10k) * u64::from(pb.prob_pp10k);
        if !exact_pair_only && pair_prob_pp100m * (total_max_len.max(1) as u64) > 25_000_000 {
            return None;
        }
        return Some(TeddyAnchorPair {
            masks: TeddyAnchorMasks::new(&pa.allowed, &pb.allowed, d_u8),
            lead_min_prefix: min_p,
            lead_max_prefix: max_p,
            trail_min_suffix: min_s,
            trail_max_suffix: max_s,
            exact_pair_only,
        });
    }

    // Fallback: best single-position mandatory non-wildcard anchor (delta = 0)
    let best_single = positions
        .iter()
        .filter(|p| p.prob_pp10k < 9_000)
        .min_by_key(|p| {
            let mut s = p.prob_pp10k;
            if count_allowed(&p.allowed).0 == 1 {
                s /= 2;
            }
            s
        })?;
    let exact_single_only = total_min_len == 1 && total_max_len == 1 && non_wildcard_count == 1;
    if !exact_single_only
        && u64::from(best_single.prob_pp10k) * (total_max_len.max(1) as u64) > 2_500
    {
        return None;
    }
    let (Ok(min_p), Ok(max_p), Ok(min_s), Ok(max_s)) = (
        u8::try_from(best_single.min_prefix),
        u8::try_from(best_single.max_prefix),
        u8::try_from(best_single.min_suffix),
        u8::try_from(best_single.max_suffix),
    ) else {
        return None;
    };
    Some(TeddyAnchorPair {
        masks: TeddyAnchorMasks::new(&best_single.allowed, &best_single.allowed, 0),
        lead_min_prefix: min_p,
        lead_max_prefix: max_p,
        trail_min_suffix: min_s,
        trail_max_suffix: max_s,
        exact_pair_only: exact_single_only,
    })
}

#[inline]
fn branch_is_match_packed_3di(branch: &PrositeBranch, packed: &[u8], len: usize) -> bool {
    if branch.fwd.opt_mask_0 == 0 && branch.fwd.start_entry_mask == 1 {
        branch_is_match_packed_3di_fixed(branch, packed, len)
    } else {
        branch_is_match_packed_3di_opt(branch, packed, len)
    }
}

#[inline]
fn branch_is_match_packed_3di_fixed(branch: &PrositeBranch, packed: &[u8], len: usize) -> bool {
    let mut state = !0u64;
    let accept = branch.fwd.accept_bit;
    let mut idx = 0usize;
    let mut byte_idx = 0usize;
    while idx + 8 <= len && byte_idx + 5 <= packed.len() {
        let b = &packed[byte_idx..byte_idx + 5];
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        if state == !0u64
            && let Some(first_code) = branch.first_fixed_code
            && !packed_8x_5bit_has_lane_eq(w, first_code)
            && decode_8_state3di_swar(w).is_some()
        {
            idx += 8;
            byte_idx += 5;
            continue;
        }
        let Some(block) = decode_8_state3di_swar(w) else {
            break;
        };
        let mut hit_acc = !0u64;
        for st in block {
            state = (state << 1) | branch.fwd.char_masks[st.as_usize()];
            hit_acc &= state;
        }
        if (hit_acc & accept) == 0 {
            return true;
        }
        idx += 8;
        byte_idx += 5;
    }
    while idx < len {
        let Some(st) = ModelAtomIdx0::try_from_usize(idx).and_then(|p| unpack_3di_at(packed, p))
        else {
            return false;
        };
        state = (state << 1) | branch.fwd.char_masks[st.as_usize()];
        if (state & accept) == 0 {
            return true;
        }
        idx += 1;
    }
    false
}

#[inline]
fn branch_is_match_packed_3di_opt(branch: &PrositeBranch, packed: &[u8], len: usize) -> bool {
    let mut state = !0u64;
    let accept = branch.fwd.accept_bit;
    let mut idx = 0usize;
    let mut byte_idx = 0usize;
    while idx + 8 <= len && byte_idx + 5 <= packed.len() {
        let b = &packed[byte_idx..byte_idx + 5];
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        if state == !0u64
            && let Some(first_code) = branch.first_fixed_code
            && !packed_8x_5bit_has_lane_eq(w, first_code)
            && decode_8_state3di_swar(w).is_some()
        {
            idx += 8;
            byte_idx += 5;
            continue;
        }
        let Some(block) = decode_8_state3di_swar(w) else {
            break;
        };
        let mut hit_acc = !0u64;
        for st in block {
            state = branch.fwd.step_with_entry(state, st.as_usize(), true);
            hit_acc &= state;
        }
        if (hit_acc & accept) == 0 {
            return true;
        }
        idx += 8;
        byte_idx += 5;
    }
    while idx < len {
        let Some(st) = ModelAtomIdx0::try_from_usize(idx).and_then(|p| unpack_3di_at(packed, p))
        else {
            return false;
        };
        state = branch.fwd.step_with_entry(state, st.as_usize(), true);
        if (state & accept) == 0 {
            return true;
        }
        idx += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::PrositePattern;
    use crate::packed::{pack_3di_5bit, pack_residues_5bit};
    use crate::types::{PolypeptideSlice, Residue, State3Di};

    #[test]
    fn swar_single_pass_head_matches_scalar_oracle_across_offsets_and_boundaries() {
        let seq_bytes = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV";
        let seq: Vec<Residue> = seq_bytes
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();
        let packed = pack_residues_5bit(&seq);

        // Include patterns that exercise unanchored SWAR (no Teddy anchor) as well as optional/variable gaps,
        // specifically testing matches starting inside 0..8 and ending inside the first SWAR word >= 8.
        let patterns = [
            "[ASTG]-x(4)-[LIVM]-x(4)-[DEKR]",
            "[MK]-x(0,2)-[TA]-x(1,2)-Y-I-A-K",
            "[VLIA]-[VLIA]-[ST]-[DE]",
            "Q-x(1,3)-P-I-L-S",
        ];

        for pat_str in patterns {
            let pat = PrositePattern::compile(pat_str).expect("compile");
            for start in 0..16usize {
                for len in 1..=(seq.len() - start).min(28) {
                    let oracle = pat.is_match(crate::types::PolypeptideSlice::full_length(
                        &seq[start..start + len],
                    ));
                    let swar_sub = pat.is_match_packed_subwindow(
                        &packed,
                        u16::try_from(start).expect("u16"),
                        u16::try_from(len).expect("u16"),
                    );
                    assert_eq!(
                        swar_sub, oracle,
                        "mismatch for pattern {pat_str} at start={start}, len={len}"
                    );
                    for b in &pat.branches {
                        if b.teddy_anchor.is_none()
                            && matches!(b.anchors, super::TerminalAnchorSpec::Unanchored)
                            && len >= b.fwd.min_len
                        {
                            let block_start = start & !7;
                            let byte_start = (block_start >> 3) * 5;
                            let rem = start & 7;
                            let direct_swar =
                                b.is_match_packed_swar(&packed[byte_start..], rem, rem + len);
                            assert_eq!(
                                direct_swar,
                                b.find_first(&seq[start..start + len]).is_some(),
                                "direct SWAR mismatch for pattern {pat_str} start={start} len={len}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn parse_aa(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    }

    fn parse_3di(s: &str) -> Vec<State3Di> {
        s.bytes()
            .map(|b| {
                State3Di::from_ascii(b)
                    .unwrap_or_else(|| panic!("expected canonical Foldseek 3Di state, got {b}"))
            })
            .collect()
    }

    #[test]
    fn quantified_groups_trailing_dot_and_utf8_diagnostics() {
        let ck2 = PrositePattern::compile("(CK){2}").expect("(CK){2}");
        assert!(ck2.is_match(PolypeptideSlice::full_length(&parse_aa("ACKCKA"))));
        assert!(!ck2.is_match(PolypeptideSlice::full_length(&parse_aa("ACKA"))));

        let alt2 = PrositePattern::compile("(DE|KR){2}").expect("(DE|KR){2}");
        assert_eq!(alt2.branches().len(), 4);
        for ok in ["DEDE", "DEKR", "KRDE", "KRKR"] {
            assert!(
                alt2.is_match(PolypeptideSlice::full_length(&parse_aa(ok))),
                "expected match for {ok}"
            );
        }
        assert!(!alt2.is_match(PolypeptideSlice::full_length(&parse_aa("DEDK"))));

        let opt = PrositePattern::compile("A(DE)?F").expect("A(DE)?F");
        assert!(opt.is_match(PolypeptideSlice::full_length(&parse_aa("AF"))));
        assert!(opt.is_match(PolypeptideSlice::full_length(&parse_aa("ADEF"))));
        assert!(!opt.is_match(PolypeptideSlice::full_length(&parse_aa("ADF"))));

        // Standalone optional group matching 0 residues must fail.
        assert!(PrositePattern::compile("(DE)?").is_err());
        // Combinatorial explosion must fail cleanly against MAX_MOTIF_BRANCHES.
        assert!(PrositePattern::compile("(DE|KR|ST|NQ){5}").is_err());
        // Unbounded quantifiers on groups must fail.
        assert!(PrositePattern::compile("(CK)*").is_err());
        assert!(PrositePattern::compile("(CK)+").is_err());

        // Single-residue class alternation collapses to 1 branch even with quantifier.
        let st = PrositePattern::compile("(S|T){2,3}").expect("(S|T){2,3}");
        assert_eq!(st.branches().len(), 1);
        assert!(st.is_match(PolypeptideSlice::full_length(&parse_aa("ST"))));
        assert!(!st.is_match(PolypeptideSlice::full_length(&parse_aa("AS"))));

        // Trailing `.` wildcard vs prosite.dat terminator.
        let dot_wild = PrositePattern::compile("C-x-.").expect("C-x-.");
        assert_eq!(dot_wild.min_len(), 3);
        assert_eq!(dot_wild.len(), 3);
        assert!(!dot_wild.is_match(PolypeptideSlice::full_length(&parse_aa("CA"))));
        assert!(dot_wild.is_match(PolypeptideSlice::full_length(&parse_aa("CAG"))));

        let spaced_dot = PrositePattern::compile("C-x - .").expect("C-x - .");
        assert_eq!(spaced_dot.min_len(), 3);

        let prosite_dat_term = PrositePattern::compile("N-{P}-[ST]-{P}.").expect("prosite.dat");
        assert_eq!(prosite_dat_term.min_len(), 4);
        assert_eq!(prosite_dat_term.len(), 4);

        // Multi-byte UTF-8 invalid char reports Unicode scalar cleanly without panicking.
        let err = PrositePattern::compile("C-é-C").unwrap_err().to_string();
        assert!(err.contains('é'), "expected Unicode char in error: {err}");
    }

    #[test]
    fn motif_3di_alphabet_isolation_multi_branch_and_syntax() {
        // Canonical Foldseek 20-state alphabet (`ACDEFGHIKLMNPQRSTVWY`) accepts V/W/Y cleanly and
        // rejects non-Foldseek symbols (`B, J, O, U, Z`) with actionable diagnostics.
        let vwy_pat = PrositePattern::compile_3di("[VWY]").expect("[VWY]");
        for ok in ["V", "W", "Y"] {
            assert!(vwy_pat.is_match_3di(&parse_3di(ok)));
        }
        assert!(!vwy_pat.is_match_3di(&parse_3di("A")));
        assert!(!vwy_pat.is_match_3di(&parse_3di("X")));

        let not_d = PrositePattern::compile_3di("[^D]").expect("[^D]");
        assert!(not_d.is_match_3di(&parse_3di("C")));
        assert!(!not_d.is_match_3di(&parse_3di("D")));
        assert!(!not_d.is_match_3di(&parse_3di("X")));

        // Unhyphenated, spaced, {n,m}, ., |, quantified groups all compile & match across all branches.
        let multi = PrositePattern::compile_3di("DDD|(PQ){2}|A - . - [^DE]{2}").expect("multi 3di");
        assert!(multi.branches().len() >= 3);
        for hit in ["ADDDY", "APQPQY", "AYCVWY"] {
            let states = parse_3di(hit);
            let packed = pack_3di_5bit(&states);
            assert!(multi.is_match_3di(&states), "unpacked miss for {hit}");
            assert!(
                multi.is_match_packed_3di(&packed, states.len()),
                "packed miss for {hit}"
            );
            assert!(
                !multi.find_all_spans_3di(&states).is_empty(),
                "spans miss for {hit}"
            );
        }
        let miss = parse_3di("CCCCCCCCCC");
        assert!(!multi.is_match_3di(&miss));
        assert!(!multi.is_match_packed_3di(&pack_3di_5bit(&miss), miss.len()));
        assert!(multi.find_all_spans_3di(&miss).is_empty());

        // Reject double-hyphen, non-Foldseek letters (B, J, O, U, Z), X inside classes, and terminal anchors.
        assert!(PrositePattern::compile_3di("D--P").is_err());
        for bad in [
            "B-A-C", "J-A-C", "O-A-C", "U-V-W", "Z-A-C", "[B]", "[J]", "[^O]", "{U}", "{Z}", "[X]",
            "[^X]", "{X}",
        ] {
            let err = PrositePattern::compile_3di(bad)
                .expect_err(&format!("expected '{bad}' to be rejected"))
                .to_string();
            assert!(
                err.contains("ACDEFGHIKLMNPQRSTVWY"),
                "expected actionable Foldseek alphabet error for '{bad}', got: {err}"
            );
        }
        assert!(PrositePattern::compile_3di("^DDD").is_err());
        assert!(PrositePattern::compile_3di("DDD$").is_err());
        assert!(PrositePattern::compile_3di("<D-P").is_err());
    }

    #[test]
    fn prosite_and_3di_adjacent_nested_groups_leading_opt_and_comp_bounds() {
        // 1. Adjacent parenthesized groups (1D & 3Di)
        let adj1 = PrositePattern::compile("(S|T)(D|E)").expect("(S|T)(D|E)");
        for ok in ["SD", "SE", "TD", "TE"] {
            assert!(adj1.is_match(PolypeptideSlice::full_length(&parse_aa(ok))));
        }
        assert!(!adj1.is_match(PolypeptideSlice::full_length(&parse_aa("AD"))));
        let adj_multi = PrositePattern::compile("(SA|TB)(DC|ED)").expect("(SA|TB)(DC|ED)");
        assert_eq!(adj_multi.branches().len(), 4);
        for ok in ["SADC", "SAED", "TBDC", "TBED"] {
            assert!(adj_multi.is_match(PolypeptideSlice::full_length(&parse_aa(ok))));
        }
        let adj2 = PrositePattern::compile("(CK)(DE)").expect("(CK)(DE)");
        assert!(adj2.is_match(PolypeptideSlice::full_length(&parse_aa("ACKDEA"))));

        let adj3 = PrositePattern::compile_3di("(D|L)(P|T)").expect("3Di (D|L)(P|T)");
        for ok in ["DP", "DT", "LP", "LT"] {
            let st = parse_3di(ok);
            assert!(adj3.is_match_3di(&st));
            assert!(adj3.is_match_packed_3di(&pack_3di_5bit(&st), st.len()));
        }
        let miss_adj3 = parse_3di("AA");
        assert!(!adj3.is_match_3di(&miss_adj3));
        assert!(!adj3.is_match_packed_3di(&pack_3di_5bit(&miss_adj3), miss_adj3.len()));

        // 2. Quantified outer group enclosing inner PROSITE (n) quantifier
        let nested_1d = PrositePattern::compile("(C-x(2)-C){2}").expect("(C-x(2)-C){2}");
        assert!(nested_1d.is_match(PolypeptideSlice::full_length(&parse_aa("CAACCAAC"))));
        assert!(!nested_1d.is_match(PolypeptideSlice::full_length(&parse_aa("CAACAAA"))));

        let nested_3di = PrositePattern::compile_3di("(D-x(2)-P){2}").expect("(D-x(2)-P){2}");
        let hit_n3 = parse_3di("DAAPDAAP");
        assert!(nested_3di.is_match_3di(&hit_n3));
        assert!(nested_3di.is_match_packed_3di(&pack_3di_5bit(&hit_n3), hit_n3.len()));

        // 3. Hyphenated optional 3Di groups must not synthesize illegal '--'
        for raw in ["A-(DP)?-F", "A - (DP)? - F", "(DP)?-F", "A-(DP)?"] {
            let pat = PrositePattern::compile_3di(raw).expect(raw);
            let s_short = parse_3di("AF");
            let s_long = parse_3di("ADPF");
            assert!(pat.is_match_3di(&s_short), "short miss on {raw}");
            assert!(pat.is_match_3di(&s_long), "long miss on {raw}");
            assert!(pat.is_match_packed_3di(&pack_3di_5bit(&s_short), s_short.len()));
            assert!(pat.is_match_packed_3di(&pack_3di_5bit(&s_long), s_long.len()));
        }

        // 4. Leading-optional 3Di motifs packed-vs-unpacked parity
        for raw in ["D?PP", "D{0,2}PP", "[DL]?PP"] {
            let pat = PrositePattern::compile_3di(raw).expect(raw);
            for sample in ["PP", "DPP", "DDPP", "LPP", "CC", "DP"] {
                let st = parse_3di(sample);
                let unpacked = pat.is_match_3di(&st);
                let packed = pat.is_match_packed_3di(&pack_3di_5bit(&st), st.len());
                assert_eq!(
                    unpacked, packed,
                    "packed vs unpacked mismatch for '{raw}' on '{sample}'"
                );
            }
            let pp = parse_3di("PP");
            assert!(pat.is_match_packed_3di(&pack_3di_5bit(&pp), pp.len()));
        }

        // 5. Multi-branch 3Di composition_bounds.min_len folded across all branches
        let multi_len = PrositePattern::compile_3di("DDDDDD|PP").expect("DDDDDD|PP");
        assert_eq!(multi_len.min_len(), 2);
        assert_eq!(multi_len.composition_bounds().min_len, 2);
    }

    #[test]
    fn wave2_lane2a_crit_08_09_10_11_curated_motifs() {
        use crate::prosite::{ExcisedFunctionalMotifId, MotifCategory, resolve_named_motif};

        // CRIT-08: Peroxisome PTS2 matches canonical N-terminal eukaryotic targets within 1..=35
        // (including Met1-initiated chains) and rejects internal (>35) or cropped N-termini.
        let pts2 = PrositePattern::compile("@peroxisome_pts2").expect("@peroxisome_pts2");
        assert_eq!(
            resolve_named_motif("peroxisome_pts2")
                .expect("peroxisome_pts2")
                .pattern,
            ExcisedFunctionalMotifId::PeroxisomePts2.pattern()
        );
        // Human ACAA1 (P09110): PTS2 RLQVVLGHL at 1-based pos 3..=11
        let p09110 = parse_aa("MQRLQVVLGHLRGPADSGWMPQAAPCLSGAPQASAADVVVVHGRRTAICRAGRGGFKDTT");
        // Human PHYH (O14832): PTS2 RLQIVLGHL at 1-based pos 9..=17
        let o14832 = parse_aa("MEQLRAAARLQIVLGHLGRPSAGAVVAHPTSGTISSASFHPQQFQYTLDNNVLTLEQR");
        // Yeast POT1 (Q05493): PTS2 RLQSIKDHL at 1-based pos 4..=12
        let q05493 = parse_aa("MSQRLQSIKDHLVESAMGKGESKRKNSLLEKRPEDVVIVAANRSAIGKGFKGAFKDVN");
        for seq in [&p09110, &o14832, &q05493] {
            assert!(pts2.is_match(PolypeptideSlice::full_length(seq)));
            assert!(
                !pts2.is_match(PolypeptideSlice::cropped(seq)),
                "cropped N-terminus must not match N-terminal PTS2"
            );
        }
        // Internal PTS2 past position 35 must NOT match
        let internal_pts2 = parse_aa(&format!("{}RLQVVLGHLAAAA", "A".repeat(30)));
        assert!(!pts2.is_match(PolypeptideSlice::full_length(&internal_pts2)));
        let non_pts2 = parse_aa("MAAAAAAALLLLLLLGGGGGGGEEEEEEEKKKKKKK");
        assert!(!pts2.is_match(PolypeptideSlice::full_length(&non_pts2)));

        // CRIT-09: Kinase APE activation-loop motif matches canonical Ser/Thr & Tyr kinases
        let kinase_ape = PrositePattern::compile("@kinase_ape").expect("@kinase_ape");
        let kinase_positives = [
            ("P17612_PKA", "VKGRTWTLCGTPEYLAPEIILSKGYNKAVDWWAL"),
            ("P24941_CDK2", "GVRTYTHEVVTLWYRAPEILLGCKYYSTAVDIWS"),
            ("P28482_ERK2", "HTGFLTEYVATRWYRAPEIMLNSKGYTKSIDIWS"),
            ("P12931_SRC", "EDNEYTARQGAKFPIKWTAPEAALYGRFTIKSDV"),
            ("P00533_EGFR", "EKEYHAEGGKVPIKWMALESILHRIYTHQSDVWS"),
            (
                "Q9UQM7_CAMK2A",
                "KGAILTTMLATRNFSGGKSGGNKKNDGVKESTPGTPEYLAPE",
            ),
            ("Q38997_KIN10", "GSCGSPNYAAPEVISGKLYAGPEVDVWSCGVILY"),
        ];
        // CDK2 (`VTLWYRAPE`), ERK2 (`ATRWYRAPE`), PKA (`GTPEYLAPE`), CAMK2A (`GTPEYLAPE`),
        // KIN10 (`GSPNYAAPE`), Src (`PIKWTAPE`), and EGFR (`PIKWMALE`) all match canonical APE branches.
        for (name, seq_s) in kinase_positives {
            let seq = parse_aa(seq_s);
            assert!(
                kinase_ape.is_match(PolypeptideSlice::full_length(&seq)),
                "CRIT-09 miss on {name}"
            );
        }
        // Non-kinase controls must not match
        for neg in [
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG", // Ubiquitin
            "MKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNL", // Lysozyme
            "MKKYTCTVCGYIYNPEDGDPDNGVNPGTDFKDIPDDWVCPLCGVGKDQFEEVEE", // Rubredoxin P00268
        ] {
            assert!(
                !kinase_ape.is_match(PolypeptideSlice::full_length(&parse_aa(neg))),
                "CRIT-09 false positive on negative control"
            );
        }

        // CRIT-10: Rubredoxin Fe-C4 matches canonical rubredoxins (x(28,30)) and rejects x(11,12)
        let rubredoxin = PrositePattern::compile("@rubredoxin_fe_c4").expect("@rubredoxin_fe_c4");
        let rub_positives = [
            (
                "P00268_CLOPA",
                "MKKYTCTVCGYIYNPEDGDPDNGVNPGTDFKDIPDDWVCPLCGVGKDQFEEVEE",
            ),
            (
                "P24297_PYRFU",
                "AKWVCKICGYIYDEDAGDPDNGISPGTKFEELPDDWVCPICGAPKSEFEKLED",
            ),
            (
                "P00269_DESVH",
                "MKKYVCTVCGYEYDPAEGDPDNGVKPGTSFDDLPADWVCPVCGAPKSEFEAA",
            ),
        ];
        for (name, seq_s) in rub_positives {
            let seq = parse_aa(seq_s);
            let spans = rubredoxin.find_all_spans(PolypeptideSlice::full_length(&seq));
            assert_eq!(spans.len(), 1, "CRIT-10 miss on {name}");
            let s = usize::from(spans[0].start_pos.get()) - 1;
            let e = usize::from(spans[0].end_pos.get()) - 1;
            // Verify Cys1, Cys2, Cys3, Cys4 sit at exact expected knuckle offsets (s, s+3, e-3, e)
            assert_eq!(seq[s], Residue::C);
            assert_eq!(seq[s + 3], Residue::C);
            assert_eq!(seq[e - 3], Residue::C);
            assert_eq!(seq[e], Residue::C);
        }
        let old_short_spacer = parse_aa("AAACGGCGAAAAAAAAAAAACPACAAA");
        assert!(!rubredoxin.is_match(PolypeptideSlice::full_length(&old_short_spacer)));

        // CRIT-11: All 6 curated @3di_* motifs compile under Foldseek alphabet & match target states
        for id in [
            "3di_helix_core",
            "3di_beta_strand",
            "3di_helix_turn_helix",
            "3di_beta_hairpin",
            "3di_rossmann_bab",
            "3di_coiled_coil_long",
        ] {
            let entry = resolve_named_motif(id).expect("curated 3di motif");
            assert_eq!(entry.category, MotifCategory::Structural3Di);
            let pat = PrositePattern::compile_3di(&format!("@{id}")).expect(id);
            assert!(pat.min_len() >= 5);
        }
        let helix_pat = PrositePattern::compile_3di("@3di_helix_core").expect("@3di_helix_core");
        assert!(helix_pat.is_match_3di(&parse_3di("AAANQVNQVNQVAAA")));
        assert!(!helix_pat.is_match_3di(&parse_3di("AAACEFLCEFLCAAA")));
        let hairpin_pat =
            PrositePattern::compile_3di("@3di_beta_hairpin").expect("@3di_beta_hairpin");
        assert!(hairpin_pat.is_match_3di(&parse_3di("AAACEFLKKKCEFLAAA")));
    }

    #[test]
    fn wave2_lane2a_catalog_moderates_nits_and_terminal_bounds() {
        use crate::biophysics::{TerminalMetricKind, TerminusKind};
        use crate::prosite::{ExcisedFunctionalMotifId, resolve_named_motif};

        // M3: myristoylation_n_gly rejects K at pos 3 (PS00008 `{EDRKHPFYW}`)
        let myr = PrositePattern::compile("@myristoylation_n_gly").expect("@myristoylation_n_gly");
        assert_eq!(
            resolve_named_motif("myristoylation_n_gly")
                .expect("myr")
                .pattern,
            ExcisedFunctionalMotifId::MyristoylationNGly.pattern()
        );
        assert!(myr.is_match(PolypeptideSlice::full_length(&parse_aa("MGAAASTAAA"))));
        assert!(!myr.is_match(PolypeptideSlice::full_length(&parse_aa("MGKAASTAAA"))));

        // M4: hd_phosphodiesterase matches canonical PS00126 (PDE4B / PDE5A)
        let hd = PrositePattern::compile("@hd_phosphodiesterase").expect("@hd_phosphodiesterase");
        assert_eq!(
            resolve_named_motif("hd_phosphodiesterase")
                .expect("hd")
                .secondary_id,
            Some("PS00126")
        );
        // PDE4B catalytic core: HDVDHPGVSNQFL
        assert!(hd.is_match(PolypeptideSlice::full_length(&parse_aa(
            "AAAHDVDHPGVSNQFLAAA"
        ))));
        assert!(!hd.is_match(PolypeptideSlice::full_length(&parse_aa("AAAHDLGAKAAA"))));

        // M5: sh3_pxxp covers both Class I (`[RKY]-x(2)-P-x(2)-P`) and Class II (`P-x(2)-P-x-[KR]`)
        let sh3 = PrositePattern::compile("@sh3_pxxp").expect("@sh3_pxxp");
        assert!(sh3.is_match(PolypeptideSlice::full_length(&parse_aa("AAARPLPPLPAAA"))));
        assert!(sh3.is_match(PolypeptideSlice::full_length(&parse_aa("AAAPPLPPRAAA"))));
        assert!(!sh3.is_match(PolypeptideSlice::full_length(&parse_aa("AAAAPPLPPAAAA"))));

        // Catalog Nits: n_term_pyro_gln, er_dilysine_kkxx, nls_monopartite, heme_c_cxxch
        let pyro = resolve_named_motif("n_term_pyro_gln").expect("n_term_pyro_gln");
        assert!(pyro.description.contains("-17.03 Da"));
        let kkxx = PrositePattern::compile("@er_dilysine_kkxx").expect("@er_dilysine_kkxx");
        assert_eq!(
            resolve_named_motif("er_dilysine_kkxx")
                .expect("kkxx")
                .pattern,
            ExcisedFunctionalMotifId::ErDilysineKkxx.pattern()
        );
        assert!(kkxx.is_match(PolypeptideSlice::full_length(&parse_aa("AAAAKKAA"))));
        assert!(kkxx.is_match(PolypeptideSlice::full_length(&parse_aa("AAAAKAKAA"))));
        let nls = PrositePattern::compile("@nls_monopartite").expect("@nls_monopartite");
        assert_eq!(
            resolve_named_motif("nls_monopartite").expect("nls").pattern,
            ExcisedFunctionalMotifId::NlsMonopartite.pattern()
        );
        assert!(nls.is_match(PolypeptideSlice::full_length(&parse_aa("AAAKKRKAAA"))));
        assert!(nls.is_match(PolypeptideSlice::full_length(&parse_aa("AAAKRVKAAA"))));
        let heme = resolve_named_motif("heme_c_cxxch").expect("heme_c_cxxch");
        assert_eq!(heme.secondary_id, None);
        assert!(heme.description.contains("PS00190"));
        assert!(heme.description.contains("PS51007"));

        // INV-3: branch_terminal_lower_bounds soundness on `[IX]` (non-canonical-admitting token)
        let ix_pat = PrositePattern::compile("<[IX](8)").expect("<[IX](8)");
        let bounds = ix_pat.synthesized_terminal_bounds_for_window(8);
        let all_x = parse_aa("XXXXXXXX");
        let actual = crate::biophysics::eval_terminal_biophysics_residues(
            &all_x,
            TerminusKind::NTerm,
            8,
            crate::types::SequenceTermini::BOTH_INTACT,
        );
        assert!(ix_pat.is_match(PolypeptideSlice::full_length(&all_x)));
        for (term, metric, win, min_val) in bounds {
            if term == TerminusKind::NTerm && metric == TerminalMetricKind::Gravy && win == 8 {
                assert!(
                    min_val <= actual.gravy,
                    "INV-3 violated: lower bound {min_val} > actual GRAVY {}",
                    actual.gravy
                );
            }
        }
    }
}
