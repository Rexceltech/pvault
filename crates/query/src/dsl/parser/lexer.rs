//! Bounded Single-Pass Lexer (`pvault_query::dsl::parser::lexer`).

use crate::dsl::ast::{CompOp, MAX_WHERE_LEN};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Token<'a> {
    Ident(&'a str),
    Quoted(&'a str),
    Handle(&'a str),
    Number(&'a str),
    LParen,
    RParen,
    Comma,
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

#[derive(Clone, Copy, Debug)]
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
            _ => anyhow::bail!(
                "Unexpected character '{}' at byte offset {start}",
                char::from(b)
            ),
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
        [b',', ..] => Some((Token::Comma, 1)),
        [b'.', b'.', b'=', ..] => Some((Token::DotDotEq, 3)),
        [b'.', b'.', ..] => Some((Token::DotDot, 2)),
        [b'=', b'=', ..] => Some((Token::Op(CompOp::Eq), 2)),
        [b'=', ..] => Some((Token::Op(CompOp::Eq), 1)),
        [b'!', b'~', b'=', ..] => Some((Token::NotTildeEq, 3)),
        [b'!', b'^', b'=', ..] => Some((Token::NotCaretEq, 3)),
        [b'!', b'=', ..] | [b'<', b'>', ..] => Some((Token::Op(CompOp::Ne), 2)),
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
    while *pos < len && bytes[*pos] != quote {
        *pos += 1;
    }
    if *pos >= len {
        anyhow::bail!("Unterminated string literal starting at byte offset {start}");
    }
    let content = &input[str_start..*pos];
    *pos += 1;
    Ok(Token::Quoted(content))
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
    // If immediately followed by alphabetic/underscore (e.g. `9606_HUMAN` or `3di` or `PF00001`),
    // or a second single '.' / '*' / '-' in an EC number (e.g. `2.4.1.15`, `2.4.1.-`, `2.4.*`),
    // treat as identifier if it didn't start with a sign.
    let is_ec_or_ident_tail = *pos < len
        && (bytes[*pos].is_ascii_alphabetic()
            || matches!(bytes[*pos], b'_' | b'/' | b'*')
            || (had_dot
                && (bytes[*pos] == b'-'
                    || (bytes[*pos] == b'.' && (*pos + 1 >= len || bytes[*pos + 1] != b'.')))));
    if b != b'-' && b != b'+' && is_ec_or_ident_tail {
        while *pos < len
            && (bytes[*pos].is_ascii_alphanumeric()
                || matches!(bytes[*pos], b'_' | b'-' | b'.' | b'/' | b'%' | b'*'))
        {
            if bytes[*pos] == b'.' && *pos + 1 < len && bytes[*pos + 1] == b'.' {
                break;
            }
            *pos += 1;
        }
        Token::Ident(&input[start..*pos])
    } else {
        Token::Number(&input[start..*pos])
    }
}

#[inline]
fn lex_ident<'a>(input: &'a str, bytes: &[u8], start: usize, pos: &mut usize) -> Token<'a> {
    let len = bytes.len();
    let b = bytes[start];
    *pos += 1;
    if b != b'*' {
        while *pos < len
            && (bytes[*pos].is_ascii_alphanumeric()
                || matches!(bytes[*pos], b'_' | b'-' | b'/' | b'%' | b'~' | b'{' | b'}'))
        {
            if bytes[*pos] == b'.' && *pos + 1 < len && bytes[*pos + 1] == b'.' {
                break;
            }
            if bytes[*pos] == b'~' && *pos + 1 < len && bytes[*pos + 1] == b'=' {
                break;
            }
            if bytes[*pos] == b'-'
                && *pos + 1 < len
                && bytes[*pos + 1].is_ascii_digit()
                && crate::dsl::ast::CanonicalFilterField::parse_str(&input[start..*pos]).is_some()
            {
                break;
            }
            *pos += 1;
        }
    }
    Token::Ident(&input[start..*pos])
}
