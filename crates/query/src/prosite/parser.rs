//! PROSITE and ELM (`SLiM`) regex dialect parser and biophysical lower-bound compiler.

use super::{
    KYTE_DOOLITTLE_TENTHS, MAX_MOTIF_BRANCHES, MotifCompositionBounds, MotifQuantifier,
    MotifSyntaxDialect, ParsedMotifToken, PrositeBranch, PrositePattern, Q74_ASP, Q74_C_TERM,
    Q74_N_TERM, Residue, State3Di, TerminalAnchorSpec, TerminusKind, residue_charge_ph74,
};

pub(super) fn detect_motif_dialect(pattern: &str) -> MotifSyntaxDialect {
    let bytes = pattern.as_bytes();
    if bytes.starts_with(b"^")
        || bytes.ends_with(b"$")
        || pattern.contains("[^")
        || pattern.contains('.')
        || pattern.contains('?')
        || pattern.contains('|')
    {
        return MotifSyntaxDialect::ElmRegex;
    }
    if !pattern.contains('-')
        && pattern.len() > 1
        && !pattern.starts_with('[')
        && !pattern.starts_with('{')
    {
        return MotifSyntaxDialect::ElmRegex;
    }
    MotifSyntaxDialect::Prosite
}

/// Expands top-level and parenthesized `(A|B)` alternations into at most [`MAX_MOTIF_BRANCHES`]
/// concrete branch strings, collapsing single-residue alternations like `(S|T)` into `[ST]`.
pub(super) fn expand_motif_alternations(pattern: &str) -> anyhow::Result<Vec<String>> {
    let trimmed = pattern.trim();
    let normalized = if trimmed.contains('-') && trimmed.ends_with('.') && !trimmed.ends_with("..")
    {
        trimmed[..trimmed.len() - 1].trim_end()
    } else {
        trimmed
    };
    validate_balanced_delimiters(normalized)?;
    let mut queue = vec![normalized.to_string()];
    let mut completed = Vec::new();

    while let Some(cur) = queue.pop() {
        if let Some(parts) = split_top_level_pipe(&cur) {
            for part in parts.into_iter().rev() {
                let p = part.trim();
                if p.is_empty() {
                    anyhow::bail!("Empty alternation branch in motif pattern '{pattern}'");
                }
                queue.push(p.to_string());
            }
            if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                anyhow::bail!(
                    "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                );
            }
            continue;
        }

        if let Some((open_idx, close_idx)) = find_innermost_elm_group(&cur) {
            let prefix = &cur[..open_idx];
            let suffix = &cur[close_idx + 1..];
            let raw_inner = &cur[open_idx + 1..close_idx];
            let inner = raw_inner.strip_prefix("?:").unwrap_or(raw_inner);
            if inner.is_empty() {
                anyhow::bail!("Empty parentheses '()' in motif pattern '{pattern}'");
            }
            if let Some(parts) = split_top_level_pipe(inner) {
                if parts
                    .iter()
                    .all(|p| p.len() == 1 && Residue::from_ascii(p.as_bytes()[0]).is_some())
                {
                    let bracket: String = parts.into_iter().collect();
                    queue.push(format!("{prefix}[{bracket}]{suffix}"));
                } else {
                    for part in parts.into_iter().rev() {
                        if part.is_empty() {
                            anyhow::bail!("Empty alternation branch in motif pattern '{pattern}'");
                        }
                        queue.push(format!("{prefix}{part}{suffix}"));
                    }
                    if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                        anyhow::bail!(
                            "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                        );
                    }
                }
            } else {
                queue.push(format!("{prefix}{inner}{suffix}"));
            }
        } else if let Some((b1, b2)) = split_terminal_bracket_anchor(&cur) {
            queue.push(b2);
            queue.push(b1);
            if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                anyhow::bail!(
                    "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                );
            }
        } else {
            completed.push(cur);
            if completed.len() > MAX_MOTIF_BRANCHES {
                anyhow::bail!(
                    "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                );
            }
        }
    }

    Ok(completed)
}

/// Expands PROSITE C-terminal bracketed anchors like `F-[IVFY]-G-[LM]-M-[G>]` (`PS00267`) or
/// N-terminal bracketed anchors like `[<M]-G-...` into two concrete branches (`...-G` and `...>`).
fn split_terminal_bracket_anchor(s: &str) -> Option<(String, String)> {
    let trimmed = s.trim();
    if trimmed.ends_with(']')
        && let Some(open_idx) = trimmed.rfind('[')
    {
        let inner = &trimmed[open_idx + 1..trimmed.len() - 1];
        if !inner.starts_with('^') && inner.contains('>') {
            let residues: String = inner.chars().filter(|&c| c != '>').collect();
            let prefix = trimmed[..open_idx].trim_end_matches('-');
            if !residues.is_empty() && !prefix.is_empty() {
                return Some((format!("{prefix}-[{residues}]"), format!("{prefix}>")));
            }
        }
    }
    if trimmed.starts_with('[')
        && let Some(close_idx) = trimmed.find(']')
    {
        let inner = &trimmed[1..close_idx];
        if !inner.starts_with('^') && inner.contains('<') {
            let residues: String = inner.chars().filter(|&c| c != '<').collect();
            let suffix = trimmed[close_idx + 1..].trim_start_matches('-');
            if !residues.is_empty() && !suffix.is_empty() {
                return Some((format!("[{residues}]-{suffix}"), format!("<{suffix}")));
            }
        }
    }
    None
}

pub(super) fn validate_balanced_delimiters(pattern: &str) -> anyhow::Result<()> {
    let mut paren_depth = 0i32;
    let mut in_bracket = false;
    let mut in_brace = false;
    for b in pattern.bytes() {
        match b {
            b'[' if !in_brace => {
                if in_bracket {
                    anyhow::bail!("Nested '[' in motif pattern '{pattern}'");
                }
                in_bracket = true;
            }
            b']' if !in_brace => {
                if !in_bracket {
                    anyhow::bail!("Unmatched ']' in motif pattern '{pattern}'");
                }
                in_bracket = false;
            }
            b'{' if !in_bracket => {
                if in_brace {
                    anyhow::bail!("Nested '{{' in motif pattern '{pattern}'");
                }
                in_brace = true;
            }
            b'}' if !in_bracket => {
                if !in_brace {
                    anyhow::bail!("Unmatched '}}' in motif pattern '{pattern}'");
                }
                in_brace = false;
            }
            b'(' if !in_bracket && !in_brace => paren_depth += 1,
            b')' if !in_bracket && !in_brace => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    anyhow::bail!("Unmatched ')' in motif pattern '{pattern}'");
                }
            }
            _ => {}
        }
    }
    if in_bracket || in_brace || paren_depth != 0 {
        anyhow::bail!("Unclosed delimiter in motif pattern '{pattern}'");
    }
    Ok(())
}

pub(super) fn split_top_level_pipe(s: &str) -> Option<Vec<&str>> {
    let mut paren_depth = 0usize;
    let mut in_bracket = false;
    let mut in_brace = false;
    let mut parts = Vec::new();
    let mut last = 0usize;

    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' if !in_brace => in_bracket = true,
            b']' if !in_brace => in_bracket = false,
            b'{' if !in_bracket => in_brace = true,
            b'}' if !in_bracket => in_brace = false,
            b'(' if !in_bracket && !in_brace => paren_depth += 1,
            b')' if !in_bracket && !in_brace => paren_depth = paren_depth.saturating_sub(1),
            b'|' if !in_bracket && !in_brace && paren_depth == 0 => {
                parts.push(&s[last..idx]);
                last = idx + 1;
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        None
    } else {
        parts.push(&s[last..]);
        Some(parts)
    }
}

/// Finds an innermost `(...)` group that is NOT a PROSITE numeric repetition `(n)` or `(n,m)`.
pub(super) fn find_innermost_elm_group(s: &str) -> Option<(usize, usize)> {
    let mut in_bracket = false;
    let mut in_brace = false;
    let mut last_open: Option<usize> = None;

    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' if !in_brace => in_bracket = true,
            b']' if !in_brace => in_bracket = false,
            b'{' if !in_bracket => in_brace = true,
            b'}' if !in_bracket => in_brace = false,
            b'(' if !in_bracket && !in_brace => last_open = Some(idx),
            b')' if !in_bracket && !in_brace => {
                if let Some(open_idx) = last_open.take() {
                    let inner = &s[open_idx + 1..idx];
                    let is_prosite_rep = open_idx > 0
                        && !inner.is_empty()
                        && inner
                            .bytes()
                            .all(|c| c.is_ascii_digit() || c == b',' || c.is_ascii_whitespace());
                    if !is_prosite_rep {
                        return Some((open_idx, idx));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Tokenizes a single PROSITE or ELM branch string into `(Vec<ParsedMotifToken>, TerminalAnchorSpec)`.
pub(super) fn parse_sequence_branch_tokens(
    branch_str: &str,
) -> anyhow::Result<(Vec<ParsedMotifToken>, TerminalAnchorSpec)> {
    let mut s = branch_str.trim().trim_matches('-');
    let mut n_term = false;
    let mut c_term = false;

    while s.starts_with('^') || s.starts_with('<') {
        n_term = true;
        s = s[1..].trim_start_matches('-');
    }
    while s.ends_with('$') || s.ends_with('>') {
        c_term = true;
        s = s[..s.len() - 1].trim_end_matches('-');
    }
    if s.is_empty() {
        anyhow::bail!("Empty motif branch '{branch_str}'");
    }

    let anchors = match (n_term, c_term) {
        (false, false) => TerminalAnchorSpec::Unanchored,
        (true, false) => TerminalAnchorSpec::NTerminal,
        (false, true) => TerminalAnchorSpec::CTerminal,
        (true, true) => TerminalAnchorSpec::BothTermini,
    };

    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        if bytes[i] == b'-' || bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let (allowed, next_i) = parse_next_motif_atom(s, i)?;
        let (quantifier, after_q) = parse_optional_quantifier(s, next_i)?;
        tokens.push(ParsedMotifToken {
            allowed,
            quantifier,
        });
        i = after_q;
    }

    if tokens.is_empty() {
        anyhow::bail!("Motif branch '{branch_str}' compiled to 0 tokens");
    }
    Ok((tokens, anchors))
}

#[inline]
fn apply_motif_class_byte(mask: &mut [bool; Residue::COUNT], b: u8, allow: bool) -> bool {
    let Some(r) = Residue::from_ascii(b) else {
        return false;
    };
    mask[r.as_usize()] = allow;
    match r {
        // In PROSITE character classes `[...]` / `{...}`, `B` (Asx) matches `D` and `N`,
        // and `Z` (Glx) matches `E` and `Q`.
        Residue::B => {
            mask[Residue::D.as_usize()] = allow;
            mask[Residue::N.as_usize()] = allow;
        }
        Residue::Z => {
            mask[Residue::E.as_usize()] = allow;
            mask[Residue::Q.as_usize()] = allow;
        }
        _ => {}
    }
    true
}

pub(super) fn parse_next_motif_atom(
    s: &str,
    start: usize,
) -> anyhow::Result<([bool; Residue::COUNT], usize)> {
    let bytes = s.as_bytes();
    match bytes[start] {
        b'[' => {
            let rel_close = s[start + 1..]
                .find(']')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '[' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            if inner.is_empty() {
                anyhow::bail!("Empty character class '[]' in motif '{s}'");
            }
            if let Some(negated) = inner.strip_prefix('^') {
                if negated.is_empty() {
                    anyhow::bail!("Empty negated character class '[^]' in motif '{s}'");
                }
                let mut mask = [true; Residue::COUNT];
                for b in negated.bytes() {
                    if !apply_motif_class_byte(&mut mask, b, false) {
                        anyhow::bail!(
                            "Invalid residue '{}' in negated bracket '[^...]'",
                            b as char
                        );
                    }
                }
                Ok((mask, close_idx + 1))
            } else {
                let mut mask = [false; Residue::COUNT];
                for b in inner.bytes() {
                    if !apply_motif_class_byte(&mut mask, b, true) {
                        anyhow::bail!("Invalid residue '{}' in bracket '[...]'", b as char);
                    }
                }
                Ok((mask, close_idx + 1))
            }
        }
        b'{' => {
            let rel_close = s[start + 1..]
                .find('}')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            if inner.is_empty() {
                anyhow::bail!("Empty PROSITE negation '{{}}' in motif '{s}'");
            }
            let mut mask = [true; Residue::COUNT];
            for b in inner.bytes() {
                if !apply_motif_class_byte(&mut mask, b, false) {
                    anyhow::bail!(
                        "Invalid residue '{}' in PROSITE negation '{{...}}'",
                        b as char
                    );
                }
            }
            Ok((mask, close_idx + 1))
        }
        b'.' | b'x' | b'X' => Ok(([true; Residue::COUNT], start + 1)),
        b'^' | b'$' | b'<' | b'>' => {
            anyhow::bail!(
                "Mid-pattern terminal anchor '{}' in motif '{s}'",
                bytes[start] as char
            )
        }
        b'*' | b'+' | b'?' | b'(' | b')' | b'}' | b']' => {
            anyhow::bail!(
                "Unexpected quantifier or delimiter '{}' without preceding atom in motif '{s}'",
                bytes[start] as char
            )
        }
        b => {
            let r = Residue::from_ascii(b).ok_or_else(|| {
                anyhow::anyhow!("Invalid residue '{}' in motif pattern '{s}'", b as char)
            })?;
            let mut mask = [false; Residue::COUNT];
            mask[r.as_usize()] = true;
            Ok((mask, start + 1))
        }
    }
}

pub(super) fn parse_optional_quantifier(
    s: &str,
    start: usize,
) -> anyhow::Result<(MotifQuantifier, usize)> {
    let bytes = s.as_bytes();
    if start >= bytes.len() {
        return Ok((MotifQuantifier::EXACT_ONE, start));
    }
    match bytes[start] {
        b'?' => Ok((MotifQuantifier::OPTIONAL_ONE, start + 1)),
        b'*' | b'+' => anyhow::bail!(
            "Unbounded quantifier '{}' in motif pattern '{s}'; use bounded {{min,max}}",
            bytes[start] as char
        ),
        b'(' => {
            let rel_close = s[start + 1..]
                .find(')')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '(' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            let q = parse_quantifier_range(inner, s)?;
            Ok((q, close_idx + 1))
        }
        b'{' => {
            let rel_close = s[start + 1..]
                .find('}')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = s[start + 1..close_idx].trim();
            // Distinguish ELM numeric quantifier `{n,m}` from an adjacent PROSITE negation `{P}`:
            if inner
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_digit() || c == b',')
            {
                let q = parse_quantifier_range(inner, s)?;
                Ok((q, close_idx + 1))
            } else {
                Ok((MotifQuantifier::EXACT_ONE, start))
            }
        }
        _ => Ok((MotifQuantifier::EXACT_ONE, start)),
    }
}

pub(super) fn parse_quantifier_range(
    inner: &str,
    full_pattern: &str,
) -> anyhow::Result<MotifQuantifier> {
    if let Some((a, b)) = inner.split_once(',') {
        let a_trim = a.trim();
        let b_trim = b.trim();
        if a_trim.is_empty() || b_trim.is_empty() {
            anyhow::bail!(
                "Unbounded or malformed quantifier '{{{inner}}}' in motif '{full_pattern}'"
            );
        }
        let min_rep: usize = a_trim.parse()?;
        let max_rep: usize = b_trim.parse()?;
        MotifQuantifier::new(min_rep, max_rep)
    } else {
        let rep: usize = inner.trim().parse()?;
        MotifQuantifier::new(rep, rep)
    }
}

pub(super) fn compute_branch_composition_bounds(
    tokens: &[ParsedMotifToken],
    anchors: TerminalAnchorSpec,
    min_len: usize,
    max_len: usize,
) -> MotifCompositionBounds {
    let mut bounds = MotifCompositionBounds {
        min_len: u16::try_from(min_len).unwrap_or(u16::MAX),
        max_len: (anchors == TerminalAnchorSpec::BothTermini)
            .then(|| u16::try_from(max_len).unwrap_or(u16::MAX)),
        ..MotifCompositionBounds::default()
    };

    let mut canon_mandatory_positions = 0usize;
    let mut common_canon_mask = 0u32;
    let mut run_min_kd: Vec<(i16, i16)> = Vec::with_capacity(max_len);

    for token in tokens {
        let tok_min = token.quantifier.min_usize();
        let tok_max = token.quantifier.max_usize();
        accumulate_token_composition_bounds(&mut bounds, &token.allowed, tok_min);

        let is_canon_only = token.allowed[20..Residue::COUNT].iter().all(|&ok| !ok);
        if tok_min > 0 && is_canon_only {
            let mut tok_mask = 0u32;
            for (idx, &ok) in token.allowed[..20].iter().enumerate() {
                if ok {
                    tok_mask |= 1u32 << idx;
                }
            }
            if tok_mask != 0 {
                if canon_mandatory_positions == 0 {
                    common_canon_mask = tok_mask;
                } else {
                    common_canon_mask &= tok_mask;
                }
                canon_mandatory_positions += tok_min;
            }
        }

        if tok_min == tok_max
            && is_canon_only
            && let Some(kd_pair) = min_canonical_kd_tenths_pair(&token.allowed)
        {
            run_min_kd.extend(core::iter::repeat_n(kd_pair, tok_max));
        } else {
            update_hydro19_lower_bound_from_run(&run_min_kd, &mut bounds);
            run_min_kd.clear();
        }
    }
    update_hydro19_lower_bound_from_run(&run_min_kd, &mut bounds);

    if canon_mandatory_positions >= 2 && common_canon_mask == 0 {
        bounds.min_distinct_canon_classes = 2;
    } else if canon_mandatory_positions >= 1 {
        bounds.min_distinct_canon_classes = 1;
    }

    bounds
}

#[inline]
pub(super) fn token_min_kd_and_charge(allowed: &[bool; Residue::COUNT]) -> (i16, f32) {
    let mut min_kd = i16::MAX;
    let mut min_q74 = f32::INFINITY;
    for (idx, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        if idx < 20 {
            min_kd = min_kd.min(KYTE_DOOLITTLE_TENTHS[idx]);
            min_q74 = min_q74.min(residue_charge_ph74(Residue::ALL[idx], false, false));
        } else {
            min_kd = min_kd.min(0);
            min_q74 = min_q74.min(0.0);
        }
    }
    if min_kd == i16::MAX {
        (-45, Q74_ASP)
    } else {
        (min_kd, min_q74)
    }
}

pub(super) fn branch_terminal_lower_bounds(
    branch: &PrositeBranch,
    terminus: TerminusKind,
    window_len: u8,
) -> Option<(f32, f32)> {
    let anchored = match terminus {
        TerminusKind::NTerm => matches!(
            branch.anchors,
            TerminalAnchorSpec::NTerminal | TerminalAnchorSpec::BothTermini
        ),
        TerminusKind::CTerm => matches!(
            branch.anchors,
            TerminalAnchorSpec::CTerminal | TerminalAnchorSpec::BothTermini
        ),
    };
    if !anchored {
        return None;
    }
    let w_usize = usize::from(window_len);
    let w_eff_min = w_usize.min(branch.fwd.min_len.max(1));
    let w_eff_max = if branch.anchors == TerminalAnchorSpec::BothTermini {
        w_usize.min(branch.fwd.len)
    } else {
        w_usize
    };
    if w_eff_min > w_eff_max || w_eff_min == 0 {
        return None;
    }

    let mut min_gravy = f32::INFINITY;
    let mut min_charge = f32::INFINITY;

    for w_eff in w_eff_min..=w_eff_max {
        let mut max_offset = 0usize;
        let mut mandatory_in_win = 0usize;
        let mut kd_sum_tenths = 0i32;
        let mut sc_charge_sum = 0.0_f32;

        let mut accumulate = |tok: &ParsedMotifToken| {
            let (tok_kd, tok_q74) = token_min_kd_and_charge(&tok.allowed);
            for r in 0..tok.quantifier.min_usize() {
                if max_offset + r < w_eff {
                    mandatory_in_win += 1;
                    kd_sum_tenths += i32::from(tok_kd);
                    sc_charge_sum += tok_q74;
                }
            }
            max_offset = max_offset.saturating_add(tok.quantifier.max_usize());
        };

        match terminus {
            TerminusKind::NTerm => {
                for tok in &branch.tokens {
                    accumulate(tok);
                }
            }
            TerminusKind::CTerm => {
                for tok in branch.tokens.iter().rev() {
                    accumulate(tok);
                }
            }
        }

        let unconstrained = w_eff.saturating_sub(mandatory_in_win);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::cast_precision_loss,
            reason = "w_eff and unconstrained are <= 64, so casts to i32 and f32 are exact"
        )]
        let (worst_gravy, unc_f32) = {
            let worst_kd = kd_sum_tenths - 45 * (unconstrained as i32);
            (
                (worst_kd as f32) / ((w_eff * 10) as f32),
                unconstrained as f32,
            )
        };
        let term_backbone_q = match terminus {
            TerminusKind::NTerm => {
                let can_include_c_term = w_eff < w_usize || branch.fwd.min_len <= w_usize;
                Q74_N_TERM + if can_include_c_term { Q74_C_TERM } else { 0.0 }
            }
            TerminusKind::CTerm => {
                let must_include_n_term = w_eff < w_usize
                    || (branch.anchors == TerminalAnchorSpec::BothTermini
                        && branch.fwd.len <= w_usize);
                Q74_C_TERM + if must_include_n_term { Q74_N_TERM } else { 0.0 }
            }
        };
        let worst_charge = term_backbone_q + sc_charge_sum + unc_f32 * Q74_ASP;
        min_gravy = min_gravy.min(worst_gravy);
        min_charge = min_charge.min(worst_charge);
    }

    (min_gravy.is_finite() && min_charge.is_finite()).then_some((min_gravy, min_charge))
}

#[inline]
pub(super) fn min_canonical_kd_tenths_pair(allowed: &[bool; Residue::COUNT]) -> Option<(i16, i16)> {
    let mut min_kd: Option<i16> = None;
    let mut min_kd_no_wy: Option<i16> = None;
    for (idx, &ok) in allowed[..20].iter().enumerate() {
        if ok {
            let kd = KYTE_DOOLITTLE_TENTHS[idx];
            min_kd = Some(min_kd.map_or(kd, |cur| cur.min(kd)));
            if idx != Residue::W.as_usize() && idx != Residue::Y.as_usize() {
                min_kd_no_wy = Some(min_kd_no_wy.map_or(kd, |cur| cur.min(kd)));
            }
        }
    }
    let kd_all = min_kd?;
    Some((kd_all, min_kd_no_wy.unwrap_or(kd_all)))
}

pub(super) fn update_hydro19_lower_bound_from_run(
    run_min_kd: &[(i16, i16)],
    bounds: &mut MotifCompositionBounds,
) {
    for s in 0..run_min_kd.len() {
        let mut win_sum = 0i16;
        let mut win_sum_no_wy = 0i16;
        let mut max_drop = 0i16;
        let max_k = 19usize.min(run_min_kd.len() - s);
        for k in 1..=max_k {
            let (kd_all, kd_no_wy) = run_min_kd[s + k - 1];
            win_sum = win_sum.saturating_add(kd_all);
            win_sum_no_wy = win_sum_no_wy.saturating_add(kd_no_wy);
            let drop = kd_no_wy.saturating_sub(kd_all).max(0);
            if drop > max_drop {
                max_drop = drop;
            }
            let pad_arg = 45i16.saturating_mul(i16::try_from(19 - k).unwrap_or(0));
            let worst_case_19 = win_sum.saturating_sub(pad_arg);
            if worst_case_19 > bounds.min_max_hydro_19_tenths {
                bounds.min_max_hydro_19_tenths = worst_case_19;
            }
            let worst_case_no_wy_19 = win_sum_no_wy.saturating_sub(pad_arg);
            if worst_case_no_wy_19 > bounds.min_max_hydro_19_no_wy_tenths
                || (worst_case_no_wy_19 == bounds.min_max_hydro_19_no_wy_tenths
                    && max_drop < bounds.max_wy_hydro_drop_tenths)
            {
                bounds.min_max_hydro_19_no_wy_tenths = worst_case_no_wy_19;
                bounds.max_wy_hydro_drop_tenths = max_drop;
            }
        }
    }
}

pub(super) fn accumulate_token_composition_bounds(
    bounds: &mut MotifCompositionBounds,
    allowed: &[bool; Residue::COUNT],
    min_rep: usize,
) {
    if min_rep == 0 {
        return;
    }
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
    let mut only_charged_dekr = true;
    let mut only_aliphatic = true;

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
        if idx != Residue::D.as_usize()
            && idx != Residue::E.as_usize()
            && idx != Residue::K.as_usize()
            && idx != Residue::R.as_usize()
        {
            only_charged_dekr = false;
        }
        if idx != Residue::A.as_usize()
            && idx != Residue::V.as_usize()
            && idx != Residue::I.as_usize()
            && idx != Residue::L.as_usize()
        {
            only_aliphatic = false;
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
    if only_charged_dekr {
        bounds.min_charged_dekr = bounds.min_charged_dekr.saturating_add(rep);
    }
    if only_aliphatic {
        bounds.min_aliphatic = bounds.min_aliphatic.saturating_add(rep);
    }
}

pub(super) fn parse_token_repetition(token: &str) -> anyhow::Result<(&str, MotifQuantifier)> {
    if let Some(open) = token.find('(') {
        if !token.ends_with(')') {
            anyhow::bail!("Malformed repetition in token '{token}'");
        }
        let base = &token[..open];
        let inner = &token[open + 1..token.len() - 1];
        let q = parse_quantifier_range(inner, token)?;
        Ok((base, q))
    } else {
        Ok((token, MotifQuantifier::EXACT_ONE))
    }
}

#[inline]
pub(super) const fn parse_3di_symbol(b: u8) -> Option<usize> {
    let upper = b.to_ascii_uppercase();
    if upper >= b'A' && upper <= b'T' {
        Some((upper - b'A') as usize)
    } else {
        None
    }
}

pub(super) fn parse_3di_class(base: &str) -> anyhow::Result<[bool; State3Di::COUNT]> {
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

impl PrositePattern {
    /// Evaluates this compiled [`PrositePattern`] directly over a 5-bit packed `.p3d` residue slice
    /// without unpacking into a `Vec<Residue>`.
    #[inline]
    #[must_use]
    pub fn matches_p3d_residue_slice(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
    ) -> bool {
        match slice {
            pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                self.is_match_packed(packed_5bit, len)
            }
            pvault_storage::p3d::P3dResidueSlice::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            } => {
                let end_0based = u32::from(start_0based).saturating_add(u32::from(slice_len));
                if slice_len == 0 || end_0based > u32::from(chain_len) {
                    return false;
                }
                self.is_match_packed_subwindow(packed_5bit, start_0based, slice_len)
            }
        }
    }
}
