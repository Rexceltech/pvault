//! PROSITE and ELM (`SLiM`) regex dialect parser and biophysical lower-bound compiler.

use super::{
    AaComposition, BranchElectrostaticBounds, KYTE_DOOLITTLE_TENTHS, MAX_MOTIF_BRANCHES,
    MotifCompositionBounds, MotifQuantifier, MotifSyntaxDialect, MotifTopologyImplication,
    ParsedMotifToken, PrositeBranch, Q74_ASP, Q74_C_TERM_MIN, Q74_N_TERM_MIN,
    RESIDUE_MASS_TENTHS_CEIL, RESIDUE_MASS_TENTHS_FLOOR, Residue, State3Di, TerminalAnchorSpec,
    TerminusKind, quantize_hydropathy_i8, quantize_net_charge_ph74_i8, quantize_pi_q_with_total,
    residue_charge_ph74,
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

/// Alphabet mode separating 1D amino-acid IUPAC/PROSITE semantics from concrete Foldseek 20-state `3Di` (`ACDEFGHIKLMNPQRSTVWY`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum MotifAlphabetMode {
    /// Standard 1D amino-acid alphabet (`Residue::from_ascii`, IUPAC `B/Z/J` class expansion).
    AminoAcid1D = 1,
    /// Concrete Foldseek 20-state 3Di alphabet (`ACDEFGHIKLMNPQRSTVWY` strictly, zero 1D IUPAC expansion).
    Structural3Di = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MotifAlphabetMode>>() == 1);

#[inline]
fn first_char_lossy(s: &str) -> char {
    s.chars().next().unwrap_or('\u{FFFD}')
}

#[inline]
fn is_single_symbol_for_mode(s: &str, mode: MotifAlphabetMode) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 1 {
        return false;
    }
    match mode {
        MotifAlphabetMode::AminoAcid1D => Residue::from_ascii(bytes[0]).is_some(),
        MotifAlphabetMode::Structural3Di => parse_3di_symbol(bytes[0]).is_some(),
    }
}

/// Strips a trailing `ExPASy` `prosite.dat` terminator `.` ONLY when it is attached to a pure
/// hyphenated PROSITE token (never when `.` is a residue wildcard such as `C-x-.`, `C-x - .`,
/// `C-x..`, or part of an ELM regex pattern).
fn strip_prosite_dat_terminator(trimmed: &str) -> &str {
    let Some(before_dot) = trimmed.strip_suffix('.') else {
        return trimmed;
    };
    let before_trim = before_dot.trim_end();
    let is_elm_syntax = before_trim.contains('^')
        || before_trim.contains('$')
        || before_trim.contains("[^")
        || before_trim.contains('?')
        || before_trim.contains('|')
        || before_trim.contains('.');
    if before_trim.contains('-') && !before_trim.ends_with('-') && !is_elm_syntax {
        before_trim
    } else {
        trimmed
    }
}

/// Parses an optional quantifier immediately following a closing `)` of a parenthesized motif group.
/// Returns `(quantifier, remaining_suffix_after_quantifier)`.
fn parse_group_suffix_quantifier<'a>(
    suffix: &'a str,
    full_pattern: &str,
) -> anyhow::Result<(MotifQuantifier, &'a str)> {
    let bytes = suffix.as_bytes();
    let Some(&first) = bytes.first() else {
        return Ok((MotifQuantifier::EXACT_ONE, suffix));
    };
    match first {
        b'?' => Ok((MotifQuantifier::OPTIONAL_ONE, &suffix[1..])),
        b'*' | b'+' => anyhow::bail!(
            "Unbounded quantifier '{}' on parenthesized group in motif pattern '{full_pattern}'; use bounded {{min,max}}",
            first as char
        ),
        b'(' => {
            let rel_close = suffix[1..].find(')').ok_or_else(|| {
                anyhow::anyhow!("Unclosed '(' quantifier in motif '{full_pattern}'")
            })?;
            let inner = suffix[1..=rel_close].trim();
            // Distinguish PROSITE `(n)` / `(n,m)` quantifier from an adjacent parenthesized group
            // such as `(S|T)(D|E)` or `(CK)(DE)`:
            if !inner.is_empty()
                && !inner.contains('(')
                && inner
                    .bytes()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit() || c == b',')
            {
                let q = parse_quantifier_range(inner, full_pattern)?;
                Ok((q, &suffix[2 + rel_close..]))
            } else {
                Ok((MotifQuantifier::EXACT_ONE, suffix))
            }
        }
        b'{' => {
            let rel_close = suffix[1..].find('}').ok_or_else(|| {
                anyhow::anyhow!("Unclosed '{{' quantifier in motif '{full_pattern}'")
            })?;
            let inner = suffix[1..=rel_close].trim();
            // Distinguish `{n}` / `{n,m}` quantifier from adjacent PROSITE negation `{P}`:
            if inner
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_digit() || c == b',')
            {
                let q = parse_quantifier_range(inner, full_pattern)?;
                Ok((q, &suffix[2 + rel_close..]))
            } else {
                Ok((MotifQuantifier::EXACT_ONE, suffix))
            }
        }
        _ => Ok((MotifQuantifier::EXACT_ONE, suffix)),
    }
}

/// Computes the exact number of concrete branches generated by repeating `num_alts` alternatives
/// `min_rep..=max_rep` times, returning `None` on overflow or if it exceeds `budget`.
fn checked_group_expansion_count(
    num_alts: usize,
    min_rep: usize,
    max_rep: usize,
    budget: usize,
) -> Option<usize> {
    let mut total = 0usize;
    for r in min_rep..=max_rep {
        let mut ways = 1usize;
        for _ in 0..r {
            ways = ways.checked_mul(num_alts)?;
            if ways > budget {
                return None;
            }
        }
        total = total.checked_add(ways)?;
        if total > budget {
            return None;
        }
    }
    Some(total)
}

struct GroupExpansionSpec<'a> {
    prefix: &'a str,
    alts: &'a [&'a str],
    quantifier: MotifQuantifier,
    after_q: &'a str,
    full_pattern: &'a str,
}

/// Expands a quantified parenthesized group `(a1|a2|...){min,max}` into `queue` in reverse DFS order.
fn expand_quantified_group(
    spec: &GroupExpansionSpec<'_>,
    queue: &mut Vec<String>,
    completed_len: usize,
) -> anyhow::Result<()> {
    let min_rep = spec.quantifier.min_usize();
    let max_rep = spec.quantifier.max_usize();
    let remaining_budget = MAX_MOTIF_BRANCHES.saturating_sub(queue.len() + completed_len);
    let Some(total_new) =
        checked_group_expansion_count(spec.alts.len(), min_rep, max_rep, remaining_budget)
    else {
        anyhow::bail!(
            "Motif pattern '{}' exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches",
            spec.full_pattern
        );
    };

    let mut generated = Vec::with_capacity(total_new);
    for rep in min_rep..=max_rep {
        if rep == 0 {
            let prefix_trim = spec.prefix.trim_end();
            let after_trim = spec.after_q.trim_start();
            let combined = if prefix_trim.is_empty() {
                after_trim
                    .strip_prefix('-')
                    .unwrap_or(after_trim)
                    .to_owned()
            } else if after_trim.is_empty() {
                prefix_trim
                    .strip_suffix('-')
                    .unwrap_or(prefix_trim)
                    .to_owned()
            } else if prefix_trim.ends_with('-') && after_trim.starts_with('-') {
                format!("{prefix_trim}{}", &after_trim[1..])
            } else {
                format!("{}{}", spec.prefix, spec.after_q)
            };
            if combined.trim().trim_matches('-').is_empty() {
                anyhow::bail!(
                    "Optional group in motif pattern '{}' can match an empty 0-residue sequence",
                    spec.full_pattern
                );
            }
            generated.push(combined);
            continue;
        }
        let mut combos = vec![String::new()];
        for _ in 0..rep {
            let mut next_combos = Vec::with_capacity(combos.len() * spec.alts.len());
            for base in &combos {
                for &alt in spec.alts {
                    let mut s = String::with_capacity(base.len() + alt.len());
                    s.push_str(base);
                    s.push_str(alt);
                    next_combos.push(s);
                }
            }
            combos = next_combos;
        }
        for combo in combos {
            generated.push(format!("{}{combo}{}", spec.prefix, spec.after_q));
        }
    }
    for branch in generated.into_iter().rev() {
        queue.push(branch);
    }
    Ok(())
}

/// Expands top-level and parenthesized `(A|B)` alternations (including quantified groups such as
/// `(CK){2}`, `(DE)?`, and `(DE|KR){2}`) into at most [`MAX_MOTIF_BRANCHES`] concrete branch
/// strings, collapsing single-symbol alternations like `(S|T)` into `[ST]`.
pub(super) fn expand_motif_alternations(
    pattern: &str,
    mode: MotifAlphabetMode,
) -> anyhow::Result<Vec<String>> {
    let trimmed = pattern.trim();
    let normalized = match mode {
        MotifAlphabetMode::AminoAcid1D => strip_prosite_dat_terminator(trimmed),
        MotifAlphabetMode::Structural3Di => trimmed,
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
            let (group_q, after_q) = parse_group_suffix_quantifier(suffix, pattern)?;
            let alts = split_top_level_pipe(inner).unwrap_or_else(|| vec![inner]);
            if alts.iter().any(|p| p.is_empty()) {
                anyhow::bail!("Empty alternation branch in motif pattern '{pattern}'");
            }
            if alts.iter().all(|p| is_single_symbol_for_mode(p, mode)) {
                // Single-symbol class `(S|T)` or `(S|T){2,3}` collapses directly to `[ST]...` (1 branch).
                let bracket: String = alts.into_iter().collect();
                let raw_q_slice = &suffix[..suffix.len() - after_q.len()];
                queue.push(format!("{prefix}[{bracket}]{raw_q_slice}{after_q}"));
            } else if group_q == MotifQuantifier::EXACT_ONE {
                for part in alts.into_iter().rev() {
                    queue.push(format!("{prefix}{part}{after_q}"));
                }
                if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                    anyhow::bail!(
                        "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                    );
                }
            } else {
                expand_quantified_group(
                    &GroupExpansionSpec {
                        prefix,
                        alts: &alts,
                        quantifier: group_q,
                        after_q,
                        full_pattern: pattern,
                    },
                    &mut queue,
                    completed.len(),
                )?;
            }
        } else if mode == MotifAlphabetMode::AminoAcid1D
            && let Some((b1, b2)) = split_terminal_bracket_anchor(&cur)
        {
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
    let mut open_stack: Vec<usize> = Vec::new();

    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' if !in_brace => in_bracket = true,
            b']' if !in_brace => in_bracket = false,
            b'{' if !in_bracket => in_brace = true,
            b'}' if !in_bracket => in_brace = false,
            b'(' if !in_bracket && !in_brace => open_stack.push(idx),
            b')' if !in_bracket && !in_brace => {
                if let Some(open_idx) = open_stack.pop() {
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
        // `Z` (Glx) matches `E` and `Q`, and `J` (Xle) matches `I` and `L`.
        Residue::B => {
            mask[Residue::D.as_usize()] = allow;
            mask[Residue::N.as_usize()] = allow;
        }
        Residue::Z => {
            mask[Residue::E.as_usize()] = allow;
            mask[Residue::Q.as_usize()] = allow;
        }
        Residue::J => {
            mask[Residue::I.as_usize()] = allow;
            mask[Residue::L.as_usize()] = allow;
        }
        _ => {}
    }
    true
}

#[inline]
fn finalize_negated_residue_mask(mask: &mut [bool; Residue::COUNT]) {
    // Unknown `X` may represent a forbidden residue and must never match a negated class `{...}` or `[^...]`.
    mask[Residue::X.as_usize()] = false;
    // Ambiguous codes `B = D|N`, `Z = E|Q`, `J = I|L` must be excluded if either constituent is excluded.
    if !mask[Residue::D.as_usize()] || !mask[Residue::N.as_usize()] {
        mask[Residue::B.as_usize()] = false;
    }
    if !mask[Residue::E.as_usize()] || !mask[Residue::Q.as_usize()] {
        mask[Residue::Z.as_usize()] = false;
    }
    if !mask[Residue::I.as_usize()] || !mask[Residue::L.as_usize()] {
        mask[Residue::J.as_usize()] = false;
    }
}

fn parse_bracket_class(s: &str, start: usize) -> anyhow::Result<([bool; Residue::COUNT], usize)> {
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
        for ch in negated.chars() {
            let ok = u8::try_from(ch).is_ok_and(|b| apply_motif_class_byte(&mut mask, b, false));
            if !ok {
                anyhow::bail!("Invalid residue '{ch}' in negated bracket '[^...]'");
            }
        }
        finalize_negated_residue_mask(&mut mask);
        Ok((mask, close_idx + 1))
    } else {
        let mut mask = [false; Residue::COUNT];
        for ch in inner.chars() {
            let ok = u8::try_from(ch).is_ok_and(|b| apply_motif_class_byte(&mut mask, b, true));
            if !ok {
                anyhow::bail!("Invalid residue '{ch}' in bracket '[...]'");
            }
        }
        Ok((mask, close_idx + 1))
    }
}

fn parse_brace_class(s: &str, start: usize) -> anyhow::Result<([bool; Residue::COUNT], usize)> {
    let rel_close = s[start + 1..]
        .find('}')
        .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in motif '{s}'"))?;
    let close_idx = start + 1 + rel_close;
    let inner = &s[start + 1..close_idx];
    if inner.is_empty() {
        anyhow::bail!("Empty PROSITE negation '{{}}' in motif '{s}'");
    }
    let mut mask = [true; Residue::COUNT];
    for ch in inner.chars() {
        let ok = u8::try_from(ch).is_ok_and(|b| apply_motif_class_byte(&mut mask, b, false));
        if !ok {
            anyhow::bail!("Invalid residue '{ch}' in PROSITE negation '{{...}}'");
        }
    }
    finalize_negated_residue_mask(&mut mask);
    Ok((mask, close_idx + 1))
}

pub(super) fn parse_next_motif_atom(
    s: &str,
    start: usize,
) -> anyhow::Result<([bool; Residue::COUNT], usize)> {
    let bytes = s.as_bytes();
    match bytes[start] {
        b'[' => parse_bracket_class(s, start),
        b'{' => parse_brace_class(s, start),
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
            let Some(r) = Residue::from_ascii(b) else {
                anyhow::bail!(
                    "Invalid residue '{}' in motif pattern '{s}'",
                    first_char_lossy(&s[start..])
                );
            };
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

#[inline]
fn is_canonical_only_class(allowed: &[bool; Residue::COUNT]) -> bool {
    allowed[20..Residue::COUNT].iter().all(|&ok| !ok)
}

#[inline]
fn token_residue_mass_tenths_minmax(allowed: &[bool; Residue::COUNT]) -> (u32, u32) {
    let mut min_m = u32::MAX;
    let mut max_m = 0u32;
    for (idx, &ok) in allowed.iter().enumerate() {
        if ok {
            min_m = min_m.min(RESIDUE_MASS_TENTHS_FLOOR[idx]);
            max_m = max_m.max(RESIDUE_MASS_TENTHS_CEIL[idx]);
        }
    }
    if min_m == u32::MAX {
        (0, 0)
    } else {
        (min_m, max_m)
    }
}

#[inline]
fn push_bridged_canonical_kd(
    tok: &ParsedMotifToken,
    tok_min: usize,
    tok_max: usize,
    out: &mut Vec<(i16, i16)>,
) {
    if is_canonical_only_class(&tok.allowed)
        && let Some(kd_pair) = min_canonical_kd_tenths_pair(&tok.allowed)
    {
        out.extend(core::iter::repeat_n(kd_pair, tok_min));
        out.extend(core::iter::repeat_n((-45, -45), tok_max - tok_min));
    } else {
        out.extend(core::iter::repeat_n((-45, -45), tok_max));
    }
}

#[inline]
fn token_allowed_mask26(allowed: &[bool; Residue::COUNT]) -> u32 {
    let mut mask = 0u32;
    for (idx, &ok) in allowed.iter().enumerate() {
        if ok {
            mask |= 1u32 << idx;
        }
    }
    mask
}

/// Exact position-dependent sound upper bound on Hessa et al. (2007) `L = 19` $\Delta G_{\text{app}}$
/// over a 19-position window of residue-class masks (`None` = variable-quantifier barrier).
/// Returns `true` strictly when EVERY concrete residue instantiation matching `win` is mathematically
/// guaranteed to achieve $\Delta G_{\text{app}}(L=19) \le 0.00\text{ kcal/mol}$ (`0` false negatives).
fn window19_guarantees_hessa_tm(win: &[Option<u32>]) -> bool {
    use crate::biophysics::composition::{
        HESSA_C0, HESSA_COS_100, HESSA_DG_MCAL, HESSA_LEN_CORR_MCAL, HESSA_SIN_100,
        HESSA_TM_INIT_THRESHOLD_MCAL, HESSA_TM_MIN_LEN,
    };
    let mut sum_dg = 0i32;
    let mut sum_sin_lo = 0.0f32;
    let mut sum_sin_hi = 0.0f32;
    let mut sum_cos_lo = 0.0f32;
    let mut sum_cos_hi = 0.0f32;

    for (k, &slot) in win.iter().enumerate().take(HESSA_TM_MIN_LEN) {
        let Some(mask) = slot else {
            return false;
        };
        if mask == 0 {
            return false;
        }
        let lut_k = &HESSA_DG_MCAL[0][k];
        let x_dg = i32::from(lut_k[25]);
        let mut dg_lo = i32::MAX;
        let mut dg_hi = i32::MIN;
        let mut m = mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            // Non-canonical residues (`idx >= 20`, including `U` and `J`) do not contribute to
            // canonical-only Hessa Shannon entropy applicability gating and used `X` (`lut_k[25]`)
            // in legacy on-disk `.pvault` files; bound `dg_hi` conservatively by `max(lut_k[idx], x_dg)`
            // to preserve zero-FN pruning across both live chains and legacy vaults.
            let raw = i32::from(lut_k[idx]);
            let v_hi = if idx >= 20 { raw.max(x_dg) } else { raw };
            dg_lo = dg_lo.min(raw);
            dg_hi = dg_hi.max(v_hi);
        }
        sum_dg += dg_hi;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Hessa per-residue dg in [-500..=1900] is exact in IEEE-754 f32"
        )]
        let (f_lo, f_hi) = (dg_lo as f32, dg_hi as f32);
        let s = HESSA_SIN_100[k];
        let c = HESSA_COS_100[k];
        let (s1, s2) = (f_lo * s, f_hi * s);
        sum_sin_lo += s1.min(s2);
        sum_sin_hi += s1.max(s2);
        let (c1, c2) = (f_lo * c, f_hi * c);
        sum_cos_lo += c1.min(c2);
        sum_cos_hi += c1.max(c2);
    }

    let max_sin = sum_sin_lo.abs().max(sum_sin_hi.abs());
    let max_cos = sum_cos_lo.abs().max(sum_cos_hi.abs());
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Hessa hydrophobic moment upper bound is <= 10_000 mcal and fits in i32"
    )]
    let mu_upper = (HESSA_C0 * (max_sin * max_sin + max_cos * max_cos).sqrt()).ceil() as i32;
    sum_dg + mu_upper + HESSA_LEN_CORR_MCAL[0] <= HESSA_TM_INIT_THRESHOLD_MCAL
}

#[inline]
fn has_guaranteed_hessa_tm_window(slots: &[Option<u32>]) -> bool {
    use crate::biophysics::composition::HESSA_TM_MIN_LEN;
    if slots.len() < HESSA_TM_MIN_LEN {
        return false;
    }
    slots
        .windows(HESSA_TM_MIN_LEN)
        .any(window19_guarantees_hessa_tm)
}

fn push_hessa_mandatory_run(
    tok: &ParsedMotifToken,
    tok_min: usize,
    tok_max: usize,
    out: &mut Vec<Option<u32>>,
) {
    let mask = Some(token_allowed_mask26(&tok.allowed));
    if tok_max == tok_min {
        out.extend(core::iter::repeat_n(mask, tok_min));
    } else {
        // Variable quantifier breaks cross-token adjacency unless tok_min itself spans >= 19.
        out.push(None);
        out.extend(core::iter::repeat_n(mask, tok_min));
        out.push(None);
    }
}

fn compute_branch_topology_implication(
    tokens: &[ParsedMotifToken],
    min_len: usize,
) -> MotifTopologyImplication {
    use crate::biophysics::{HESSA_TM_MIN_LEN, SP_SCAN_WINDOW};
    if min_len < HESSA_TM_MIN_LEN {
        return MotifTopologyImplication::None;
    }
    let mut full_slots: Vec<Option<u32>> = Vec::with_capacity(min_len);
    for tok in tokens {
        push_hessa_mandatory_run(
            tok,
            tok.quantifier.min_usize(),
            tok.quantifier.max_usize(),
            &mut full_slots,
        );
    }
    if !has_guaranteed_hessa_tm_window(&full_slots) {
        return MotifTopologyImplication::None;
    }
    if min_len < SP_SCAN_WINDOW + HESSA_TM_MIN_LEN {
        return MotifTopologyImplication::SignalPeptideOrTm;
    }
    // Skip >= SP_SCAN_WINDOW (48) mandatory positions before certifying MatureTm (beyond any
    // predicted von Heijne SP end <= 48; curated Swiss-Prot vaults further downgrade MatureTm
    // to SignalPeptideOrTm in conjunction/bands_and_bounds/motif_and_facet_search).
    let mut post_sp_slots: Vec<Option<u32>> = Vec::with_capacity(min_len);
    let mut skipped_min = 0usize;
    let mut post_sp_min_len = 0usize;
    for tok in tokens {
        let tok_min = tok.quantifier.min_usize();
        let tok_max = tok.quantifier.max_usize();
        if skipped_min >= SP_SCAN_WINDOW {
            push_hessa_mandatory_run(tok, tok_min, tok_max, &mut post_sp_slots);
            post_sp_min_len += tok_min;
        } else if skipped_min + tok_min <= SP_SCAN_WINDOW {
            skipped_min += tok_min;
        } else {
            let rem_min = (skipped_min + tok_min) - SP_SCAN_WINDOW;
            let rem_max = rem_min + (tok_max - tok_min);
            skipped_min = SP_SCAN_WINDOW;
            push_hessa_mandatory_run(tok, rem_min, rem_max, &mut post_sp_slots);
            post_sp_min_len += rem_min;
        }
    }
    if post_sp_min_len >= HESSA_TM_MIN_LEN && has_guaranteed_hessa_tm_window(&post_sp_slots) {
        MotifTopologyImplication::MatureTm
    } else {
        MotifTopologyImplication::SignalPeptideOrTm
    }
}

/// Exact $O(T \log T)$ sorted-prefix linear-fractional maximization of Kyte-Doolittle `GRAVY`
/// over a canonical-only `BothTermini` branch (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
fn compute_both_termini_max_gravy_q(tokens: &[ParsedMotifToken]) -> Option<i8> {
    let mut items: Vec<(i16, usize, usize)> = Vec::with_capacity(tokens.len());
    let mut sum_tenths = 0i64;
    let mut total_len = 0i64;
    for tok in tokens {
        let mut max_kd = i16::MIN;
        for (idx, &ok) in tok.allowed[..20].iter().enumerate() {
            if ok {
                max_kd = max_kd.max(KYTE_DOOLITTLE_TENTHS[idx]);
            }
        }
        if max_kd == i16::MIN {
            return None;
        }
        let tmin = tok.quantifier.min_usize();
        let tmax = tok.quantifier.max_usize();
        #[expect(
            clippy::cast_possible_wrap,
            reason = "tmin <= 64 fits in i64 without wrap"
        )]
        let tmin_i64 = tmin as i64;
        sum_tenths += tmin_i64 * i64::from(max_kd);
        total_len += tmin_i64;
        if tmax > tmin {
            items.push((max_kd, tmin, tmax));
        }
    }
    if total_len <= 0 {
        return None;
    }
    items.sort_unstable_by_key(|a| core::cmp::Reverse(a.0));
    for (kd, tmin, tmax) in items {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "tmax - tmin <= 64 fits in i64 without wrap"
        )]
        let extra = (tmax - tmin) as i64;
        if i64::from(kd) * total_len > sum_tenths {
            sum_tenths += extra * i64::from(kd);
            total_len += extra;
        } else {
            break;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "|sum_tenths| <= 64 * 45 = 2,880 and total_len * 10 <= 640 are exact in f32"
    )]
    let max_gravy = (sum_tenths as f32) / ((total_len * 10) as f32);
    Some(quantize_hydropathy_i8((max_gravy + 1e-5).min(4.5)))
}

#[inline]
fn accumulate_both_termini_max_counts(
    bounds: &mut MotifCompositionBounds,
    allowed: &[bool; Residue::COUNT],
    tok_max: u16,
) {
    let add_if = |slot: &mut Option<u16>, cond: bool| {
        if cond {
            *slot = Some(slot.unwrap_or(0).saturating_add(tok_max));
        }
    };
    add_if(&mut bounds.max_cys, allowed[Residue::C.as_usize()]);
    add_if(&mut bounds.max_pro, allowed[Residue::P.as_usize()]);
    add_if(
        &mut bounds.max_trp_tyr,
        allowed[Residue::W.as_usize()] || allowed[Residue::Y.as_usize()],
    );
    add_if(
        &mut bounds.max_aromatic,
        allowed[Residue::F.as_usize()]
            || allowed[Residue::W.as_usize()]
            || allowed[Residue::Y.as_usize()],
    );
    add_if(
        &mut bounds.max_acidic,
        allowed[Residue::D.as_usize()] || allowed[Residue::E.as_usize()],
    );
    add_if(
        &mut bounds.max_basic,
        allowed[Residue::K.as_usize()]
            || allowed[Residue::R.as_usize()]
            || allowed[Residue::H.as_usize()],
    );
    add_if(
        &mut bounds.max_charged_dekr,
        allowed[Residue::D.as_usize()]
            || allowed[Residue::E.as_usize()]
            || allowed[Residue::K.as_usize()]
            || allowed[Residue::R.as_usize()],
    );
    add_if(
        &mut bounds.max_aliphatic,
        allowed[Residue::A.as_usize()]
            || allowed[Residue::V.as_usize()]
            || allowed[Residue::I.as_usize()]
            || allowed[Residue::L.as_usize()],
    );
}

#[inline]
fn token_charge_rank_minmax(allowed: &[bool; Residue::COUNT]) -> (usize, usize) {
    // Strict pH-invariant Bjellqvist ordering across all pH in [0, 14]:
    // 0: D (4.05) < 1: E (4.45) < 2: U (5.20) < 3: C (9.00) < 4: Y (10.00) < 5: Neutral (0) < 6: H (5.98) < 7: K (10.00) < 8: R (12.00)
    // Keeping `allowed[20..Residue::COUNT]` (including `U`) in `has_neutral` guarantees that
    // `max_rank >= 5` when `U` is allowed, preserving zero-reingest soundness on legacy `.pvault`
    // rows where `U` was precomputed as neutral while `min_rank` captures negative `U` (pKa 5.20).
    let has_neutral = allowed[20..Residue::COUNT].iter().any(|&ok| ok)
        || [
            Residue::A,
            Residue::F,
            Residue::G,
            Residue::I,
            Residue::L,
            Residue::M,
            Residue::N,
            Residue::P,
            Residue::Q,
            Residue::S,
            Residue::T,
            Residue::V,
            Residue::W,
        ]
        .iter()
        .any(|&r| allowed[r.as_usize()]);
    let flags = [
        allowed[Residue::D.as_usize()],
        allowed[Residue::E.as_usize()],
        allowed[Residue::U.as_usize()],
        allowed[Residue::C.as_usize()],
        allowed[Residue::Y.as_usize()],
        has_neutral,
        allowed[Residue::H.as_usize()],
        allowed[Residue::K.as_usize()],
        allowed[Residue::R.as_usize()],
    ];
    let min_rank = flags.iter().position(|&ok| ok).unwrap_or(0);
    let max_rank = flags.iter().rposition(|&ok| ok).unwrap_or(8);
    (min_rank, max_rank)
}

/// Computes per-branch pH-invariant Bjellqvist electrostatic extremum counts and exact `BothTermini`
/// quantized upper bounds (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
pub(super) fn compute_branch_electrostatic_bounds(
    tokens: &[ParsedMotifToken],
    anchors: TerminalAnchorSpec,
) -> BranchElectrostaticBounds {
    let mut min_charge_base = [0u8; 9];
    let is_both_termini = anchors == TerminalAnchorSpec::BothTermini;
    let mut hi_counts = [0u16; 20];
    let mut hi_sec_count = 0u16;
    let mut hi_tot = 0u32;

    for tok in tokens {
        let (min_rank, max_rank) = token_charge_rank_minmax(&tok.allowed);
        min_charge_base[min_rank] =
            min_charge_base[min_rank].saturating_add(tok.quantifier.min_rep);
        if is_both_termini {
            let add_rep = if max_rank >= 6 {
                u16::from(tok.quantifier.max_rep)
            } else {
                u16::from(tok.quantifier.min_rep)
            };
            if max_rank == 2 {
                hi_sec_count = hi_sec_count.saturating_add(add_rep);
            } else {
                let target_res = match max_rank {
                    0 => Residue::D,
                    1 => Residue::E,
                    3 => Residue::C,
                    4 => Residue::Y,
                    6 => Residue::H,
                    7 => Residue::K,
                    8 => Residue::R,
                    _ => Residue::A,
                };
                hi_counts[target_res.as_usize()] =
                    hi_counts[target_res.as_usize()].saturating_add(add_rep);
            }
            hi_tot = hi_tot.saturating_add(u32::from(add_rep));
        }
    }

    let (both_termini_max_charge_q, both_termini_max_pi_q) = if is_both_termini && hi_tot > 0 {
        // Attach conservative maximum-charge termini (Pro N-term pKa=8.36, Glu C-term pKa=4.75)
        // so `Q_hi(pH) >= Q(s; pH)` pointwise across all pH in [0, 14] (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
        let hi_comp = AaComposition::from_raw_parts_with_sec(hi_counts, hi_sec_count, 0)
            .with_termini(Some(Residue::P), Some(Residue::E));
        (
            Some(quantize_net_charge_ph74_i8(&hi_comp, hi_tot)),
            Some(quantize_pi_q_with_total(&hi_comp, hi_tot)),
        )
    } else {
        (None, None)
    };

    BranchElectrostaticBounds {
        min_charge_base,
        both_termini_max_charge_q,
        both_termini_max_pi_q,
    }
}

pub(super) fn compute_branch_composition_bounds(
    tokens: &[ParsedMotifToken],
    anchors: TerminalAnchorSpec,
    min_len: usize,
    max_len: usize,
) -> MotifCompositionBounds {
    let is_both_termini = anchors == TerminalAnchorSpec::BothTermini;
    let mut bounds = MotifCompositionBounds {
        min_len: u16::try_from(min_len).unwrap_or(u16::MAX),
        max_len: is_both_termini.then(|| u16::try_from(max_len).unwrap_or(u16::MAX)),
        all_tokens_canonical_only: true,
        max_cys: is_both_termini.then_some(0),
        max_pro: is_both_termini.then_some(0),
        max_trp_tyr: is_both_termini.then_some(0),
        max_aromatic: is_both_termini.then_some(0),
        max_acidic: is_both_termini.then_some(0),
        max_basic: is_both_termini.then_some(0),
        max_charged_dekr: is_both_termini.then_some(0),
        max_aliphatic: is_both_termini.then_some(0),
        max_residue_mass_tenths_da: is_both_termini.then_some(0),
        ..MotifCompositionBounds::default()
    };

    let mut canon_mandatory_positions = 0usize;
    let mut common_canon_mask = 0u32;
    let mut bridged_kd: Vec<(i16, i16)> = Vec::with_capacity(max_len);

    for token in tokens {
        let tok_min = token.quantifier.min_usize();
        let tok_max = token.quantifier.max_usize();
        let is_canon_only = is_canonical_only_class(&token.allowed);
        if !is_canon_only {
            bounds.all_tokens_canonical_only = false;
        }
        accumulate_token_composition_bounds(&mut bounds, &token.allowed, tok_min);

        let (min_m, max_m) = token_residue_mass_tenths_minmax(&token.allowed);
        bounds.min_residue_mass_tenths_da = bounds
            .min_residue_mass_tenths_da
            .saturating_add(u32::from(token.quantifier.min_rep).saturating_mul(min_m));
        if is_both_termini {
            let max_rep_u16 = u16::from(token.quantifier.max_rep);
            accumulate_both_termini_max_counts(&mut bounds, &token.allowed, max_rep_u16);
            if let Some(ref mut hi_m) = bounds.max_residue_mass_tenths_da {
                *hi_m =
                    hi_m.saturating_add(u32::from(token.quantifier.max_rep).saturating_mul(max_m));
            }
        }

        if tok_min > 0 && is_canon_only {
            bounds.min_canon_len = bounds
                .min_canon_len
                .saturating_add(u16::from(token.quantifier.min_rep));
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

        push_bridged_canonical_kd(token, tok_min, tok_max, &mut bridged_kd);
    }

    update_hydro19_lower_bound_from_run(&bridged_kd, &mut bounds);
    bounds.topology_implication = compute_branch_topology_implication(tokens, min_len);
    if is_both_termini && bounds.all_tokens_canonical_only {
        bounds.both_termini_max_gravy_q = compute_both_termini_max_gravy_q(tokens);
    }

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
            min_q74 = min_q74.min(residue_charge_ph74(Residue::ALL[idx], false, false));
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
        let mut mandatory_canon_in_win = 0usize;
        let mut kd_sum_tenths = 0i32;
        let mut sc_charge_sum = 0.0_f32;

        let mut accumulate = |tok: &ParsedMotifToken| {
            let (tok_kd, tok_q74) = token_min_kd_and_charge(&tok.allowed);
            let is_canon_only = is_canonical_only_class(&tok.allowed);
            for r in 0..tok.quantifier.min_usize() {
                if max_offset + r < w_eff {
                    mandatory_in_win += 1;
                    sc_charge_sum += tok_q74;
                    if is_canon_only {
                        mandatory_canon_in_win += 1;
                        kd_sum_tenths += i32::from(tok_kd);
                    }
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

        // INV-3: Terminal GRAVY divides by `canon_count` (excluding B/Z/J/U/O/X). Because
        // `(S_m - 45*k) / (c_m + k)` is monotonically non-increasing in `k >= 0` for all
        // `S_m >= -45 * c_m` (and `0.0 >= -4.5` when `canon_count == 0`), treating every slot
        // outside canonical-only mandatory tokens as worst-case `-45` (`Arg`) yields a provably
        // sound zero-FN lower bound.
        let unconstrained_gravy = w_eff.saturating_sub(mandatory_canon_in_win);
        let unconstrained_charge = w_eff.saturating_sub(mandatory_in_win);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::cast_precision_loss,
            reason = "w_eff and unconstrained counts are <= 64, so casts to i32 and f32 are exact"
        )]
        let (worst_gravy, unc_f32) = {
            let worst_kd = kd_sum_tenths - 45 * (unconstrained_gravy as i32);
            (
                (worst_kd as f32) / ((w_eff * 10) as f32),
                unconstrained_charge as f32,
            )
        };
        let term_backbone_q = match terminus {
            TerminusKind::NTerm => {
                let can_include_c_term = w_eff < w_usize || branch.fwd.min_len <= w_usize;
                Q74_N_TERM_MIN
                    + if can_include_c_term {
                        Q74_C_TERM_MIN
                    } else {
                        0.0
                    }
            }
            TerminusKind::CTerm => {
                let must_include_n_term = w_eff < w_usize
                    || (branch.anchors == TerminalAnchorSpec::BothTermini
                        && branch.fwd.len <= w_usize);
                Q74_C_TERM_MIN
                    + if must_include_n_term {
                        Q74_N_TERM_MIN
                    } else {
                        0.0
                    }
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
    let mut allowed_bits = 0u32;
    for (idx, &ok) in allowed.iter().enumerate() {
        if ok {
            allowed_bits |= 1u32 << idx;
        }
    }
    if allowed_bits == 0 {
        return;
    }
    let rep = u16::try_from(min_rep).unwrap_or(u16::MAX);
    let bit = |r: Residue| 1u32 << r.as_u8();
    let is_subset = |class_mask: u32| (allowed_bits & !class_mask) == 0;

    let cys_m = bit(Residue::C);
    let his_m = bit(Residue::H);
    let pro_m = bit(Residue::P);
    let gly_m = bit(Residue::G);
    let wy_m = bit(Residue::W) | bit(Residue::Y);
    let arom_m = wy_m | bit(Residue::F);
    let acid_m = bit(Residue::D) | bit(Residue::E);
    let kr_m = bit(Residue::K) | bit(Residue::R);
    let basic_m = kr_m | his_m;
    let dekr_m = acid_m | kr_m;
    let aliph_m = bit(Residue::A) | bit(Residue::V) | bit(Residue::I) | bit(Residue::L);

    if is_subset(cys_m) {
        bounds.min_cys = bounds.min_cys.saturating_add(rep);
    }
    if is_subset(his_m) {
        bounds.min_his = bounds.min_his.saturating_add(rep);
    }
    if is_subset(pro_m) {
        bounds.min_pro = bounds.min_pro.saturating_add(rep);
    }
    if is_subset(gly_m) {
        bounds.min_gly = bounds.min_gly.saturating_add(rep);
    }
    if is_subset(wy_m) {
        bounds.min_trp_tyr = bounds.min_trp_tyr.saturating_add(rep);
    }
    if is_subset(arom_m) {
        bounds.min_aromatic = bounds.min_aromatic.saturating_add(rep);
    }
    if is_subset(acid_m) {
        bounds.min_acidic = bounds.min_acidic.saturating_add(rep);
    }
    if is_subset(basic_m) {
        bounds.min_basic = bounds.min_basic.saturating_add(rep);
    }
    if is_subset(kr_m) {
        bounds.min_lys_arg = bounds.min_lys_arg.saturating_add(rep);
    }
    if is_subset(dekr_m) {
        bounds.min_charged_dekr = bounds.min_charged_dekr.saturating_add(rep);
    }
    if is_subset(aliph_m) {
        bounds.min_aliphatic = bounds.min_aliphatic.saturating_add(rep);
    }
}

#[inline]
pub(super) const fn parse_3di_symbol(b: u8) -> Option<usize> {
    match State3Di::from_ascii(b) {
        Some(State3Di::Unknown) | None => None,
        Some(st) => Some(st.as_usize()),
    }
}

fn parse_3di_bracket_class(
    s: &str,
    start: usize,
) -> anyhow::Result<([bool; State3Di::COUNT], usize)> {
    let rel_close = s[start + 1..]
        .find(']')
        .ok_or_else(|| anyhow::anyhow!("Unclosed '[' in 3Di motif '{s}'"))?;
    let close_idx = start + 1 + rel_close;
    let inner = &s[start + 1..close_idx];
    if inner.is_empty() {
        anyhow::bail!("Empty 3Di bracket '[]' in motif_3di pattern '{s}'");
    }
    if let Some(negated) = inner.strip_prefix('^') {
        if negated.is_empty() {
            anyhow::bail!("Empty negated 3Di bracket '[^]' in motif_3di pattern '{s}'");
        }
        let mut mask = [true; State3Di::COUNT];
        mask[State3Di::Unknown.as_usize()] = false;
        for ch in negated.chars() {
            let idx = u8::try_from(ch)
                .ok()
                .and_then(parse_3di_symbol)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Invalid 3Di state '{ch}' in negated bracket '[^...]' (expected Foldseek 20-state 3Di alphabet ACDEFGHIKLMNPQRSTVWY; B, J, O, U, Z are invalid)"
                    )
                })?;
            mask[idx] = false;
        }
        Ok((mask, close_idx + 1))
    } else {
        let mut mask = [false; State3Di::COUNT];
        for ch in inner.chars() {
            let idx = u8::try_from(ch)
                .ok()
                .and_then(parse_3di_symbol)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Invalid 3Di state '{ch}' in bracket '[...]' (expected Foldseek 20-state 3Di alphabet ACDEFGHIKLMNPQRSTVWY; B, J, O, U, Z are invalid)"
                    )
                })?;
            mask[idx] = true;
        }
        Ok((mask, close_idx + 1))
    }
}

fn parse_3di_brace_class(
    s: &str,
    start: usize,
) -> anyhow::Result<([bool; State3Di::COUNT], usize)> {
    let rel_close = s[start + 1..]
        .find('}')
        .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in 3Di motif '{s}'"))?;
    let close_idx = start + 1 + rel_close;
    let inner = &s[start + 1..close_idx];
    if inner.is_empty() {
        anyhow::bail!("Empty 3Di negation '{{}}' in motif_3di pattern '{s}'");
    }
    let mut mask = [true; State3Di::COUNT];
    mask[State3Di::Unknown.as_usize()] = false;
    for ch in inner.chars() {
        let idx = u8::try_from(ch)
            .ok()
            .and_then(parse_3di_symbol)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{ch}' in negation '{{...}}' (expected Foldseek 20-state 3Di alphabet ACDEFGHIKLMNPQRSTVWY; B, J, O, U, Z are invalid)"
                )
            })?;
        mask[idx] = false;
    }
    Ok((mask, close_idx + 1))
}

fn parse_next_3di_atom(s: &str, start: usize) -> anyhow::Result<([bool; State3Di::COUNT], usize)> {
    let bytes = s.as_bytes();
    match bytes[start] {
        b'[' => parse_3di_bracket_class(s, start),
        b'{' => parse_3di_brace_class(s, start),
        b'.' | b'x' | b'X' => Ok(([true; State3Di::COUNT], start + 1)),
        b'^' | b'$' | b'<' | b'>' => anyhow::bail!(
            "Terminal anchor '{}' is not supported in 3Di structural motif '{s}'",
            bytes[start] as char
        ),
        b'*' | b'+' | b'?' | b'(' | b')' | b'}' | b']' => anyhow::bail!(
            "Unexpected quantifier or delimiter '{}' without preceding atom in 3Di motif '{s}'",
            bytes[start] as char
        ),
        b => {
            let idx = parse_3di_symbol(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{}' in motif_3di pattern '{s}' (expected Foldseek 20-state 3Di alphabet ACDEFGHIKLMNPQRSTVWY, x, or .; B, J, O, U, Z are invalid)",
                    first_char_lossy(&s[start..])
                )
            })?;
            let mut mask = [false; State3Di::COUNT];
            mask[idx] = true;
            Ok((mask, start + 1))
        }
    }
}

/// Tokenizes a single Foldseek 20-state `3Di` branch string (`ACDEFGHIKLMNPQRSTVWY` strictly,
/// zero 1D IUPAC ambiguity expansion) into `Vec<ParsedMotifToken>`. Supports unhyphenated (`DDD`),
/// spaced (`D - P`), `{n,m}` / `(n,m)` / `?` quantifiers, `[...]` / `[^...]` / `{...}` classes,
/// and `.` / `x` wildcards while rejecting consecutive hyphens (`D--P`), non-Foldseek letters
/// (`B, J, O, U, Z`), and terminal anchors.
pub(super) fn parse_3di_branch_tokens(branch_str: &str) -> anyhow::Result<Vec<ParsedMotifToken>> {
    let s = branch_str.trim();
    if s.is_empty() {
        anyhow::bail!("Empty 3Di motif pattern");
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    let mut saw_hyphen = false;

    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'-' {
            if saw_hyphen {
                anyhow::bail!(
                    "Invalid consecutive hyphens '--' in 3Di motif pattern '{branch_str}'"
                );
            }
            saw_hyphen = true;
            i += 1;
            continue;
        }
        saw_hyphen = false;
        let (allowed_3di, next_i) = parse_next_3di_atom(s, i)?;
        let (quantifier, after_q) = parse_optional_quantifier(s, next_i)?;
        let mut allowed = [false; Residue::COUNT];
        allowed[..State3Di::COUNT].copy_from_slice(&allowed_3di);
        tokens.push(ParsedMotifToken {
            allowed,
            quantifier,
        });
        i = after_q;
    }

    if tokens.is_empty() {
        anyhow::bail!("3Di motif branch '{branch_str}' compiled to 0 tokens");
    }
    Ok(tokens)
}
