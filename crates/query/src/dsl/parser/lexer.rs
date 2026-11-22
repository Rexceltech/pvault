//! Bounded Single-Pass Lexer (`pvault_query::dsl::parser::lexer`).

use std::borrow::Cow;

use crate::dsl::ast::{CompOp, MAX_WHERE_LEN};

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Token<'a> {
    Ident(&'a str),
    Quoted(Cow<'a, str>),
    Handle(&'a str),
    Number(&'a str),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    Bang,
    DotDot,
    DotDotEq,
    Minus,
    Plus,
    Op(CompOp),
    TildeEq,
    NotTildeEq,
    CaretEq,
    NotCaretEq,
}

#[derive(Clone, Debug)]
pub(super) struct SpannedToken<'a> {
    pub(super) tok: Token<'a>,
    pub(super) offset: usize,
}

pub(super) fn tokenize(input: &str) -> anyhow::Result<Vec<SpannedToken<'_>>> {
    if input.len() > MAX_WHERE_LEN {
        anyhow::bail!(
            "WHERE expression length ({} bytes) exceeds maximum allowed ({} bytes)",
            input.len(),
            MAX_WHERE_LEN
        );
    }

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut out = Vec::new();

    while pos < len {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if starts_line_comment_at(bytes, pos) {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        if starts_block_comment(bytes, pos) {
            let start = pos;
            pos += 2;
            let mut closed = false;
            while pos + 1 < len {
                if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    pos += 2;
                    closed = true;
                    break;
                }
                pos += 1;
            }
            if !closed {
                anyhow::bail!("Unterminated block comment '/*' starting at byte offset {start}");
            }
            continue;
        }
        let start = pos;
        if let Some((tok, step)) = lex_operator_or_punct(&bytes[pos..]) {
            out.push(SpannedToken { tok, offset: start });
            pos += step;
            continue;
        }
        let tok = match b {
            b'@' => lex_handle(input, bytes, start, &mut pos)?,
            b'\'' | b'"' => lex_quoted(input, bytes, start, &mut pos)?,
            b'-' | b'+' | b'0'..=b'9' => lex_number_or_ident(input, bytes, start, &mut pos),
            _ if b.is_ascii_alphabetic() || b == b'_' || b == b'*' => {
                lex_ident(input, bytes, start, &mut pos)
            }
            _ => {
                let ch = input[start..].chars().next().unwrap_or('\u{FFFD}');
                anyhow::bail!("Unexpected character '{ch}' at byte offset {start}");
            }
        };
        out.push(SpannedToken { tok, offset: start });
    }

    Ok(out)
}

#[inline]
fn lex_operator_or_punct(rem: &[u8]) -> Option<(Token<'static>, usize)> {
    match rem {
        [b'(', ..] => Some((Token::LParen, 1)),
        [b')', ..] => Some((Token::RParen, 1)),
        [b'[', ..] => Some((Token::LBracket, 1)),
        [b']', ..] => Some((Token::RBracket, 1)),
        [b',', ..] => Some((Token::Comma, 1)),
        [b';', ..] => Some((Token::Semicolon, 1)),
        [b'.', b'.', b'=', ..] => Some((Token::DotDotEq, 3)),
        [b'.', b'.', ..] => Some((Token::DotDot, 2)),
        [b'=', b'=', ..] => Some((Token::Op(CompOp::Eq), 2)),
        [b'=', ..] => Some((Token::Op(CompOp::Eq), 1)),
        [b'!', b'~', b'=', ..] => Some((Token::NotTildeEq, 3)),
        [b'!', b'^', b'=', ..] => Some((Token::NotCaretEq, 3)),
        [b'!', b'=', ..] | [b'<', b'>', ..] => Some((Token::Op(CompOp::Ne), 2)),
        [b'!', ..] => Some((Token::Bang, 1)),
        [b'<', b'=', ..] => Some((Token::Op(CompOp::Le), 2)),
        [b'<', ..] => Some((Token::Op(CompOp::Lt), 1)),
        [b'>', b'=', ..] => Some((Token::Op(CompOp::Ge), 2)),
        [b'>', ..] => Some((Token::Op(CompOp::Gt), 1)),
        [b'~', b'=', ..] => Some((Token::TildeEq, 2)),
        [b'^', b'=', ..] => Some((Token::CaretEq, 2)),
        _ => None,
    }
}

#[inline]
fn lex_handle<'a>(
    input: &'a str,
    bytes: &[u8],
    start: usize,
    pos: &mut usize,
) -> anyhow::Result<Token<'a>> {
    let len = bytes.len();
    *pos += 1;
    let h_start = *pos;
    while *pos < len
        && (bytes[*pos].is_ascii_alphanumeric() || matches!(bytes[*pos], b'_' | b'-' | b':'))
    {
        *pos += 1;
    }
    if *pos == h_start {
        anyhow::bail!(
            "Empty handle reference '@' at byte offset {start} (expected e.g. '@h_0001' or '@preset:cytosolic_cys_free')"
        );
    }
    Ok(Token::Handle(&input[h_start..*pos]))
}

#[inline]
fn lex_quoted<'a>(
    input: &'a str,
    bytes: &[u8],
    start: usize,
    pos: &mut usize,
) -> anyhow::Result<Token<'a>> {
    let len = bytes.len();
    let quote = bytes[start];
    *pos += 1;
    let str_start = *pos;
    let mut owned: Option<String> = None;
    let mut seg_start = str_start;

    while *pos < len {
        let b = bytes[*pos];
        if b == b'\\' && *pos + 1 < len {
            let next_b = bytes[*pos + 1];
            if matches!(next_b, b'\\' | b'\'' | b'"') {
                let buf = owned.get_or_insert_with(|| String::with_capacity(len - str_start));
                buf.push_str(&input[seg_start..*pos]);
                buf.push(next_b as char);
                *pos += 2;
                seg_start = *pos;
                continue;
            }
        }
        if b == quote {
            // SQL-style doubled quote escape (`''` inside `'...'` or `""` inside `"..."`)
            if *pos + 1 < len && bytes[*pos + 1] == quote {
                let buf = owned.get_or_insert_with(|| String::with_capacity(len - str_start));
                buf.push_str(&input[seg_start..*pos]);
                buf.push(quote as char);
                *pos += 2;
                seg_start = *pos;
                continue;
            }
            let content = match owned {
                Some(mut buf) => {
                    buf.push_str(&input[seg_start..*pos]);
                    Cow::Owned(buf)
                }
                None => Cow::Borrowed(&input[str_start..*pos]),
            };
            *pos += 1;
            return Ok(Token::Quoted(content));
        }
        *pos += 1;
    }

    anyhow::bail!("Unterminated string literal starting at byte offset {start}");
}

#[inline]
fn lex_number_or_ident<'a>(
    input: &'a str,
    bytes: &[u8],
    start: usize,
    pos: &mut usize,
) -> Token<'a> {
    let len = bytes.len();
    let b = bytes[start];
    if (b == b'-' || b == b'+') && (*pos + 1 >= len || !bytes[*pos + 1].is_ascii_digit()) {
        *pos += 1;
        return if b == b'-' { Token::Minus } else { Token::Plus };
    }
    *pos += 1;
    while *pos < len && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    // Check for decimal fraction (not followed by another '.' which is a range `..`)
    let mut had_dot = false;
    if *pos + 1 < len
        && bytes[*pos] == b'.'
        && bytes[*pos + 1] != b'.'
        && (bytes[*pos + 1].is_ascii_digit() || matches!(bytes[*pos + 1], b'*' | b'-'))
    {
        had_dot = true;
        *pos += 1;
        while *pos < len && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }

    // Check for scientific notation exponent (`1e5`, `1e-2`, `-1.5E+3`, `+1e-2`) when NOT
    // followed by an identifier/accession/glob continuation (so `1e23_A`, `1e2-like`, `1e23.1`,
    // `1e5*` stay `Token::Ident`), while terminating cleanly before `..`/`..=`, `/*`, or `--`.
    if let Some(exp_end) = try_scan_scientific_exponent(bytes, *pos) {
        if b == b'-' || b == b'+' || !is_scientific_ident_continuation(bytes, exp_end) {
            *pos = exp_end;
            return Token::Number(&input[start..*pos]);
        }
        *pos = exp_end;
        scan_number_ident_tail(bytes, pos);
        return Token::Ident(&input[start..*pos]);
    }

    // If immediately followed by alphabetic/underscore (e.g. `9606_HUMAN` or `3di` or `1e23_A`),
    // or a second single '.' / '*' / '-' in an EC number (e.g. `2.4.1.15`, `2.4.1.-`, `2.4.*`),
    // treat as identifier if it didn't start with a sign, stopping strictly before `/*` or `--` comments.
    let is_ec_or_ident_tail = *pos < len
        && !starts_block_comment(bytes, *pos)
        && !starts_inline_line_comment(bytes, *pos)
        && (bytes[*pos].is_ascii_alphabetic()
            || matches!(bytes[*pos], b'_' | b'/' | b'*')
            || (had_dot
                && (bytes[*pos] == b'-'
                    || (bytes[*pos] == b'.' && (*pos + 1 >= len || bytes[*pos + 1] != b'.')))));
    if b != b'-' && b != b'+' && is_ec_or_ident_tail {
        scan_number_ident_tail(bytes, pos);
        Token::Ident(&input[start..*pos])
    } else {
        Token::Number(&input[start..*pos])
    }
}

/// Returns `true` when an unsigned scientific-notation candidate (ending at `exp_end`) continues
/// immediately into an unquoted identifier, accession, or glob (e.g. `1e2-like`, `1e23.1`, `1e5*`),
/// while preserving `..`/`..=` range operators and `/*` / `--` inline comments.
#[inline]
fn is_scientific_ident_continuation(bytes: &[u8], exp_end: usize) -> bool {
    let len = bytes.len();
    if exp_end >= len
        || starts_block_comment(bytes, exp_end)
        || starts_inline_line_comment(bytes, exp_end)
    {
        return false;
    }
    let next = bytes[exp_end];
    next.is_ascii_alphabetic()
        || matches!(next, b'_' | b'/' | b'*' | b'-' | b'%')
        || (next == b'.' && (exp_end + 1 >= len || bytes[exp_end + 1] != b'.'))
}

#[inline]
fn scan_number_ident_tail(bytes: &[u8], pos: &mut usize) {
    let len = bytes.len();
    while *pos < len
        && (bytes[*pos].is_ascii_alphanumeric()
            || matches!(bytes[*pos], b'_' | b'-' | b'.' | b'/' | b'%' | b'*'))
    {
        if bytes[*pos] == b'.' && *pos + 1 < len && bytes[*pos + 1] == b'.' {
            break;
        }
        if starts_block_comment(bytes, *pos) || starts_inline_line_comment(bytes, *pos) {
            break;
        }
        *pos += 1;
    }
}

#[inline]
fn starts_block_comment(bytes: &[u8], pos: usize) -> bool {
    pos + 1 < bytes.len() && bytes[pos] == b'/' && bytes[pos + 1] == b'*'
}

/// Returns `true` when `bytes[pos..]` begins an inline `--` comment immediately following a token
/// (`--` at EOF or followed by any non-digit byte, preserving unspaced `ABS(charge--5.0)`).
#[inline]
fn starts_inline_line_comment(bytes: &[u8], pos: usize) -> bool {
    pos + 1 < bytes.len()
        && bytes[pos] == b'-'
        && bytes[pos + 1] == b'-'
        && (pos + 2 >= bytes.len() || !bytes[pos + 2].is_ascii_digit())
}

/// Returns `true` when `bytes[pos..]` begins a SQL `--` line comment at token start:
/// always recognized after start-of-input or ASCII whitespace (including `--123`), and after a
/// non-whitespace token whenever followed by EOF or a non-digit byte (preserving `ABS(charge--5.0)`).
#[inline]
fn starts_line_comment_at(bytes: &[u8], pos: usize) -> bool {
    if pos + 1 >= bytes.len() || bytes[pos] != b'-' || bytes[pos + 1] != b'-' {
        return false;
    }
    pos == 0
        || bytes[pos - 1].is_ascii_whitespace()
        || pos + 2 >= bytes.len()
        || !bytes[pos + 2].is_ascii_digit()
}

#[inline]
fn try_scan_scientific_exponent(bytes: &[u8], pos: usize) -> Option<usize> {
    let len = bytes.len();
    if pos >= len || !matches!(bytes[pos], b'e' | b'E') {
        return None;
    }
    let mut cur = pos + 1;
    if cur < len && matches!(bytes[cur], b'+' | b'-') {
        cur += 1;
    }
    let digits_start = cur;
    while cur < len && bytes[cur].is_ascii_digit() {
        cur += 1;
    }
    (cur > digits_start).then_some(cur)
}

#[inline]
fn lex_ident<'a>(input: &'a str, bytes: &[u8], start: usize, pos: &mut usize) -> Token<'a> {
    let len = bytes.len();
    *pos += 1;
    while *pos < len
        && (bytes[*pos].is_ascii_alphanumeric()
            || matches!(
                bytes[*pos],
                b'_' | b'-' | b'.' | b'/' | b'%' | b'~' | b'{' | b'}' | b'*'
            ))
    {
        if bytes[*pos] == b'.' && *pos + 1 < len && bytes[*pos + 1] == b'.' {
            break;
        }
        if bytes[*pos] == b'~' && *pos + 1 < len && bytes[*pos + 1] == b'=' {
            break;
        }
        if starts_block_comment(bytes, *pos) || starts_inline_line_comment(bytes, *pos) {
            break;
        }
        if bytes[*pos] == b'-'
            && *pos + 1 < len
            && (bytes[*pos + 1].is_ascii_digit()
                || bytes[*pos + 1].is_ascii_whitespace()
                || matches!(bytes[*pos + 1], b'-' | b'+'))
            && crate::dsl::ast::CanonicalFilterField::parse_str(&input[start..*pos]).is_some()
        {
            break;
        }
        *pos += 1;
    }
    Token::Ident(&input[start..*pos])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexer_brackets_wildcards_and_scientific_disambiguation() {
        let bracket_toks: Vec<Token<'_>> = tokenize("[a, b]")
            .unwrap()
            .into_iter()
            .map(|t| t.tok)
            .collect();
        assert_eq!(
            bracket_toks,
            vec![
                Token::LBracket,
                Token::Ident("a"),
                Token::Comma,
                Token::Ident("b"),
                Token::RBracket,
            ]
        );

        let wild_toks: Vec<Token<'_>> = tokenize("*KINASE *TP53* TP* * */*note*/ *KINASE--note")
            .unwrap()
            .into_iter()
            .map(|t| t.tok)
            .collect();
        assert_eq!(
            wild_toks,
            vec![
                Token::Ident("*KINASE"),
                Token::Ident("*TP53*"),
                Token::Ident("TP*"),
                Token::Ident("*"),
                Token::Ident("*"),
                Token::Ident("*KINASE"),
            ]
        );

        let sci_toks: Vec<Token<'_>> =
            tokenize("1e2-like 1e+2-like 1e23.1 1e5* 1e23 1.5e-3 1e5..1e6 1e2..=1e3 1e5--note")
                .unwrap()
                .into_iter()
                .map(|t| t.tok)
                .collect();
        assert_eq!(
            sci_toks,
            vec![
                Token::Ident("1e2-like"),
                Token::Ident("1e+2-like"),
                Token::Ident("1e23.1"),
                Token::Ident("1e5*"),
                Token::Number("1e23"),
                Token::Number("1.5e-3"),
                Token::Number("1e5"),
                Token::DotDot,
                Token::Number("1e6"),
                Token::Number("1e2"),
                Token::DotDotEq,
                Token::Number("1e3"),
                Token::Number("1e5"),
            ]
        );
    }
}
