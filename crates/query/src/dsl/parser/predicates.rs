//! Predicate Productions & Scalar Value Parsers (`pvault_query::dsl::parser::predicates`).

use crate::prosite::PrositePattern;
use pvault_core::biophysics::{
    DEFAULT_TERMINAL_WINDOW_LEN, MAX_TERMINAL_WINDOW_LEN, MIN_TERMINAL_WINDOW_LEN,
    TerminalMetricKind, TerminusKind,
};
use pvault_core::types::{
    ClusterId, CofactorCode, LicenseKind, Percentage, PfamTier, SeqId, StructureSource,
    SubcellularLocation, TaxId,
};

use super::Parser;
use super::lexer::{SpannedToken, Token};
use crate::dsl::ast::{
    AbsPredicate, AbsTarget, ArchPattern, BoolPredicate, BoundKind, CanonicalFilterField, CompOp,
    ExactLiteral, FieldPredicate, FilterExpr, FloatDomainSpec, NumericPredicate, PredicatePolarity,
    RangeBound, StringMatchPredicate, TerminalWindowPredicate,
};

#[inline]
fn is_valid_bare_bool_follow_keyword(kw: &str) -> bool {
    kw.eq_ignore_ascii_case("AND")
        || kw.eq_ignore_ascii_case("OR")
        || kw.eq_ignore_ascii_case("GROUP")
        || kw.eq_ignore_ascii_case("ORDER")
        || kw.eq_ignore_ascii_case("LIMIT")
        || kw.eq_ignore_ascii_case("OFFSET")
        || kw.eq_ignore_ascii_case("PRECISION")
        || kw.eq_ignore_ascii_case("SELECT")
}

#[inline]
fn token_scalar_str<'a>(tok: &'a Token<'a>) -> Option<&'a str> {
    match tok {
        Token::Number(s) | Token::Ident(s) => Some(s),
        Token::Quoted(q) => Some(q.as_str()),
        _ => None,
    }
}

#[inline]
fn is_strict_unsigned_digits(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit())
}

#[inline]
fn is_reserved_dsl_keyword(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("AND")
        || raw.eq_ignore_ascii_case("OR")
        || raw.eq_ignore_ascii_case("NOT")
        || raw.eq_ignore_ascii_case("WHERE")
        || raw.eq_ignore_ascii_case("LIMIT")
        || raw.eq_ignore_ascii_case("OFFSET")
        || raw.eq_ignore_ascii_case("ORDER")
        || raw.eq_ignore_ascii_case("GROUP")
        || raw.eq_ignore_ascii_case("SELECT")
        || raw.eq_ignore_ascii_case("PRECISION")
        || raw.eq_ignore_ascii_case("UNION")
        || raw.eq_ignore_ascii_case("BY")
        || raw.eq_ignore_ascii_case("AS")
        || raw.eq_ignore_ascii_case("FROM")
        || raw.eq_ignore_ascii_case("IN")
        || raw.eq_ignore_ascii_case("BETWEEN")
        || raw.eq_ignore_ascii_case("LIKE")
        || raw.eq_ignore_ascii_case("ILIKE")
        || raw.eq_ignore_ascii_case("CONTAINS")
        || raw.eq_ignore_ascii_case("STARTS_WITH")
        || raw.eq_ignore_ascii_case("ENDS_WITH")
}

#[inline]
fn reject_unquoted_reserved_keyword(
    field_name: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<()> {
    if is_reserved_dsl_keyword(raw) {
        anyhow::bail!(
            "Unquoted DSL keyword '{raw}' cannot be used as a bare string value for field '{field_name}' at byte offset {offset}; quote it explicitly (e.g. {field_name} = '{raw}') if a literal match was intended"
        );
    }
    Ok(())
}

impl<'a> Parser<'a> {
    pub(super) fn next_value_looks_numeric_only(&self) -> bool {
        let mut look = self.idx;
        if let Some(SpannedToken {
            tok: Token::Ident(s),
            ..
        }) = self.tokens.get(look)
            && s.eq_ignore_ascii_case("NOT")
        {
            look += 1;
        }
        match self.tokens.get(look).map(|t| &t.tok) {
            Some(Token::Number(_)) => matches!(
                self.tokens.get(look + 1).map(|t| &t.tok),
                Some(Token::DotDot | Token::DotDotEq)
            ),
            Some(Token::Op(_)) => matches!(
                self.tokens.get(look + 1).map(|t| &t.tok),
                Some(Token::Number(_))
            ),
            Some(Token::Ident(s)) if s.eq_ignore_ascii_case("BETWEEN") => matches!(
                self.tokens.get(look + 1).map(|t| &t.tok),
                Some(Token::Number(_))
            ),
            Some(Token::Ident(s)) if s.eq_ignore_ascii_case("IN") => {
                match self.tokens.get(look + 1).map(|t| &t.tok) {
                    Some(Token::Number(_) | Token::LBracket) => true,
                    Some(Token::LParen) => {
                        let is_num_interval = matches!(
                            self.tokens.get(look + 2).map(|t| &t.tok),
                            Some(Token::Number(_))
                        ) && matches!(
                            self.tokens.get(look + 3).map(|t| &t.tok),
                            Some(Token::DotDot | Token::DotDotEq)
                        );
                        is_num_interval || self.in_list_all_number_tokens(look + 2)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn in_list_all_number_tokens(&self, start: usize) -> bool {
        let mut pos = start;
        loop {
            let Some(item) = self.tokens.get(pos) else {
                return false;
            };
            if !matches!(item.tok, Token::Number(_)) {
                return false;
            }
            pos += 1;
            match self.tokens.get(pos).map(|t| &t.tok) {
                Some(Token::Comma) => pos += 1,
                Some(Token::RParen) => return true,
                _ => return false,
            }
        }
    }

    pub(super) fn parse_bool_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<BoolPredicate> {
        match self.peek() {
            Some(SpannedToken {
                tok: Token::Op(op @ (CompOp::Eq | CompOp::Ne)),
                offset,
            }) => {
                let op = *op;
                let offset = *offset;
                self.next();
                let val_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected boolean value (true/false/1/0) for '{field_name}' after operator at byte offset {offset}"
                    )
                })?;
                let raw_bool = match &val_sp.tok {
                    Token::Ident(s) => parse_bool_literal(s, field_name, val_sp.offset)?,
                    Token::Quoted(q) => parse_bool_literal(q.as_str(), field_name, val_sp.offset)?,
                    Token::Number("1") => true,
                    Token::Number("0") => false,
                    _ => anyhow::bail!(
                        "Invalid boolean value {:?} for '{field_name}' at byte offset {} (expected true or false)",
                        val_sp.tok,
                        val_sp.offset
                    ),
                };
                Ok(if op == CompOp::Eq {
                    BoolPredicate::eq(raw_bool)
                } else {
                    BoolPredicate::ne(raw_bool)
                })
            }
            Some(SpannedToken {
                tok: Token::Op(other_op),
                offset,
            }) => anyhow::bail!(
                "Boolean field '{field_name}' only supports '=' or '!=' (found '{}' at byte offset {offset})",
                other_op.as_str()
            ),
            // Bare boolean shorthand: `has_3d` -> `has_3d = true`, strictly gated on valid
            // expression/statement boundary tokens so bogus operators (`IN`, `~=`, `NOT`, etc.)
            // fail with a clear field-level error.
            None
            | Some(SpannedToken {
                tok: Token::RParen | Token::Semicolon,
                ..
            }) => Ok(BoolPredicate::eq(true)),
            Some(SpannedToken {
                tok: Token::Ident(kw),
                ..
            }) if is_valid_bare_bool_follow_keyword(kw) => Ok(BoolPredicate::eq(true)),
            Some(SpannedToken { tok, offset }) => anyhow::bail!(
                "Boolean field '{field_name}' only supports '=' or '!=' (or bare shorthand), found {tok:?} at byte offset {offset}"
            ),
        }
    }

    fn parse_dotdot_range<T, F>(
        &mut self,
        field_name: &str,
        lo_sp: &'a SpannedToken<'a>,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let Some(lo_str) = token_scalar_str(&lo_sp.tok) else {
            anyhow::bail!(
                "Expected numeric range start for '{field_name}' at byte offset {}",
                lo_sp.offset
            );
        };
        let min = parse_val(field_name, lo_str, lo_sp.offset)?;
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::DotDot | Token::DotDotEq,
                ..
            })
        ) {
            anyhow::bail!(
                "Expected '..' or '..=' in range predicate for '{field_name}' after byte offset {}",
                lo_sp.offset
            );
        }
        let hi_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected range end after '..' for '{field_name}' at byte offset {}",
                lo_sp.offset
            )
        })?;
        let Some(hi_str) = token_scalar_str(&hi_sp.tok) else {
            anyhow::bail!(
                "Expected numeric range end for '{field_name}' at byte offset {}",
                hi_sp.offset
            );
        };
        let max = parse_val(field_name, hi_str, hi_sp.offset)?;
        if min > max {
            anyhow::bail!(
                "Invalid range for '{field_name}' at byte offset {}: min > max",
                lo_sp.offset
            );
        }
        Ok(NumericPredicate::between(min, max, polarity))
    }

    fn parse_comma_separated_in_list<F>(
        &mut self,
        field_name: &str,
        in_off: usize,
        mut push_item: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(&str, &'a SpannedToken<'a>) -> anyhow::Result<()>,
    {
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::LParen,
                ..
            })
        ) {
            anyhow::bail!("Expected '(' after 'IN' for '{field_name}' at byte offset {in_off}");
        }
        loop {
            let item_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Unclosed 'IN (...)' list for '{field_name}' starting at byte offset {in_off}"
                )
            })?;
            self.bump_nodes(1, item_sp.offset)?;
            push_item(field_name, item_sp)?;
            match self.peek() {
                Some(SpannedToken {
                    tok: Token::Comma, ..
                }) => {
                    self.next();
                }
                Some(SpannedToken {
                    tok: Token::RParen, ..
                }) => {
                    self.next();
                    break;
                }
                Some(other) => anyhow::bail!(
                    "Expected ',' or ')' in '{field_name} IN (...)' at byte offset {}, found {:?}",
                    other.offset,
                    other.tok
                ),
                None => anyhow::bail!(
                    "Unclosed 'IN (...)' list for '{field_name}' starting at byte offset {in_off}"
                ),
            }
        }
        Ok(())
    }

    fn parse_numeric_in_set<T, F>(
        &mut self,
        field_name: &str,
        in_off: usize,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let mut values = Vec::new();
        self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
            let Some(val_str) = token_scalar_str(&item_sp.tok) else {
                anyhow::bail!(
                    "Expected numeric value in '{fname} IN (...)' at byte offset {}",
                    item_sp.offset
                );
            };
            values.push(parse_val(fname, val_str, item_sp.offset)?);
            Ok(())
        })?;
        Ok(NumericPredicate::in_set(values, polarity))
    }

    fn parse_numeric_between<T, F>(
        &mut self,
        field_name: &str,
        bet_off: usize,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let lo_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected lower bound after 'BETWEEN' for '{field_name}' at byte offset {bet_off}"
            )
        })?;
        let Some(lo_str) = token_scalar_str(&lo_sp.tok) else {
            anyhow::bail!(
                "Expected numeric lower bound for '{field_name}' at byte offset {}",
                lo_sp.offset
            );
        };
        let min = parse_val(field_name, lo_str, lo_sp.offset)?;
        if self.consume_ident_eq("AND").is_none() {
            anyhow::bail!(
                "Expected 'AND' in '{field_name} BETWEEN <min> AND <max>' after byte offset {}",
                lo_sp.offset
            );
        }
        let hi_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected upper bound in 'BETWEEN' for '{field_name}' after byte offset {}",
                lo_sp.offset
            )
        })?;
        let Some(hi_str) = token_scalar_str(&hi_sp.tok) else {
            anyhow::bail!(
                "Expected numeric upper bound for '{field_name}' at byte offset {}",
                hi_sp.offset
            );
        };
        let max = parse_val(field_name, hi_str, hi_sp.offset)?;
        if min > max {
            anyhow::bail!(
                "Invalid BETWEEN range for '{field_name}' at byte offset {}: min > max",
                lo_sp.offset
            );
        }
        Ok(NumericPredicate::between(min, max, polarity))
    }

    fn consume_bracketed_interval_separator(
        &mut self,
        field_name: &str,
        open_off: usize,
    ) -> anyhow::Result<()> {
        match self.next() {
            Some(SpannedToken {
                tok: Token::DotDot, ..
            }) => Ok(()),
            Some(SpannedToken {
                tok: Token::DotDotEq,
                offset,
            }) => anyhow::bail!(
                "Bracketed interval for '{field_name}' at byte offset {offset} must use '..' (not '..='); use ']' for an inclusive upper bound (e.g. '{field_name} IN [lo..hi]' or '{field_name} IN (lo..hi]')"
            ),
            Some(SpannedToken {
                tok: Token::Comma,
                offset,
            }) => anyhow::bail!(
                "Expected '..' in bracketed interval for '{field_name}' at byte offset {offset}, found Comma (for value lists use parentheses: '{field_name} IN (v1, v2)')"
            ),
            Some(other) => anyhow::bail!(
                "Expected '..' in bracketed interval for '{field_name}' at byte offset {}, found {:?}",
                other.offset,
                other.tok
            ),
            None => anyhow::bail!(
                "Unclosed interval for '{field_name}' starting at byte offset {open_off} (expected '..' and upper bound)"
            ),
        }
    }

    fn consume_bracketed_interval_close(
        &mut self,
        field_name: &str,
        open_off: usize,
    ) -> anyhow::Result<BoundKind> {
        match self.next() {
            Some(SpannedToken {
                tok: Token::RParen, ..
            }) => Ok(BoundKind::Excluded),
            Some(SpannedToken {
                tok: Token::RBracket,
                ..
            }) => Ok(BoundKind::Included),
            Some(other) => anyhow::bail!(
                "Expected closing ')' or ']' in bracketed interval for '{field_name}' at byte offset {}, found {:?}",
                other.offset,
                other.tok
            ),
            None => anyhow::bail!(
                "Unclosed interval for '{field_name}' starting at byte offset {open_off} (expected ')' or ']')"
            ),
        }
    }

    fn validate_interval_bounds<T: PartialOrd>(
        field_name: &str,
        lo_off: usize,
        lo: &RangeBound<T>,
        hi: &RangeBound<T>,
    ) -> anyhow::Result<()> {
        match lo.value.partial_cmp(&hi.value) {
            Some(std::cmp::Ordering::Less) => Ok(()),
            Some(std::cmp::Ordering::Equal) => {
                if lo.kind == BoundKind::Excluded || hi.kind == BoundKind::Excluded {
                    anyhow::bail!(
                        "Empty degenerate interval for '{field_name}' at byte offset {lo_off}: equal endpoints require closed brackets '[x..x]' (use '=' instead of open/half-open '(x..x)', '(x..x]', or '[x..x)')"
                    );
                }
                Ok(())
            }
            Some(std::cmp::Ordering::Greater) | None => anyhow::bail!(
                "Invalid interval for '{field_name}' at byte offset {lo_off}: lower bound exceeds upper bound"
            ),
        }
    }

    fn parse_bracketed_interval<T, F>(
        &mut self,
        field_name: &str,
        lo_kind: BoundKind,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let open_off = self
            .next()
            .ok_or_else(|| {
                anyhow::anyhow!("Expected '(' or '[' to start interval for '{field_name}'")
            })?
            .offset;

        let lo_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected lower bound in interval for '{field_name}' starting at byte offset {open_off}"
            )
        })?;
        let Some(lo_str) = token_scalar_str(&lo_sp.tok) else {
            anyhow::bail!(
                "Expected numeric lower bound in interval for '{field_name}' at byte offset {}, found {:?}",
                lo_sp.offset,
                lo_sp.tok
            );
        };
        let min = parse_val(field_name, lo_str, lo_sp.offset)?;

        self.consume_bracketed_interval_separator(field_name, open_off)?;

        let hi_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected upper bound after '..' in interval for '{field_name}' starting at byte offset {open_off}"
            )
        })?;
        let Some(hi_str) = token_scalar_str(&hi_sp.tok) else {
            anyhow::bail!(
                "Expected numeric upper bound in interval for '{field_name}' at byte offset {}, found {:?}",
                hi_sp.offset,
                hi_sp.tok
            );
        };
        let max = parse_val(field_name, hi_str, hi_sp.offset)?;
        let hi_kind = self.consume_bracketed_interval_close(field_name, open_off)?;

        let lo = RangeBound {
            value: min,
            kind: lo_kind,
        };
        let hi = RangeBound {
            value: max,
            kind: hi_kind,
        };
        Self::validate_interval_bounds(field_name, lo_sp.offset, &lo, &hi)?;
        Ok(NumericPredicate::interval(lo, hi, polarity))
    }

    fn parse_numeric_in_clause<T, F>(
        &mut self,
        field_name: &str,
        in_off: usize,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        match self.peek().map(|t| &t.tok) {
            Some(Token::LBracket) => {
                return self.parse_bracketed_interval(
                    field_name,
                    BoundKind::Included,
                    polarity,
                    parse_val,
                );
            }
            Some(Token::LParen) => {
                if matches!(
                    self.tokens.get(self.idx + 2).map(|t| &t.tok),
                    Some(Token::DotDot | Token::DotDotEq)
                ) {
                    return self.parse_bracketed_interval(
                        field_name,
                        BoundKind::Excluded,
                        polarity,
                        parse_val,
                    );
                }
                return self.parse_numeric_in_set(field_name, in_off, polarity, parse_val);
            }
            _ => {}
        }
        let lo_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected range start after 'IN' for '{field_name}' at byte offset {in_off}"
            )
        })?;
        self.parse_dotdot_range(field_name, lo_sp, polarity, parse_val)
    }

    pub(super) fn parse_numeric_predicate<T, F>(
        &mut self,
        field_name: &str,
        parse_val: F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            return self.parse_numeric_in_clause(field_name, in_off, polarity, &parse_val);
        }

        if let Some(bet_off) = self.consume_ident_eq("BETWEEN") {
            return self.parse_numeric_between(field_name, bet_off, polarity, &parse_val);
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' or 'BETWEEN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected comparison operator (=, !=, <, <=, >, >=, .., IN, BETWEEN) after field '{field_name}'"
            )
        })?;
        if matches!(op_sp.tok, Token::Number(_) | Token::Ident(_))
            && matches!(
                self.peek().map(|t| &t.tok),
                Some(Token::DotDot | Token::DotDotEq)
            )
        {
            return self.parse_dotdot_range(field_name, op_sp, polarity, &parse_val);
        }
        let Token::Op(op) = op_sp.tok else {
            anyhow::bail!(
                "Expected comparison operator (=, !=, <, <=, >, >=, IN, BETWEEN) for numeric field '{field_name}' at byte offset {}, found {:?}",
                op_sp.offset,
                op_sp.tok
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected numeric value after '{}' for field '{field_name}' at byte offset {}",
                op.as_str(),
                op_sp.offset
            )
        })?;
        if matches!(op, CompOp::Eq | CompOp::Ne)
            && matches!(
                self.peek().map(|t| &t.tok),
                Some(Token::DotDot | Token::DotDotEq)
            )
        {
            let range_pol = if op == CompOp::Eq {
                PredicatePolarity::Positive
            } else {
                PredicatePolarity::Negated
            };
            return self.parse_dotdot_range(field_name, val_sp, range_pol, &parse_val);
        }
        if matches!(op, CompOp::Eq | CompOp::Ne) && matches!(val_sp.tok, Token::LParen) {
            let hint_op = if op == CompOp::Eq { "IN" } else { "NOT IN" };
            anyhow::bail!(
                "Tuple equality shorthand '{field_name} {} (...)' is not supported at byte offset {}; use '{field_name} {hint_op} (...)' instead",
                op.as_str(),
                op_sp.offset
            );
        }
        let Some(val_str) = token_scalar_str(&val_sp.tok) else {
            anyhow::bail!(
                "Expected numeric value for field '{field_name}' at byte offset {}, found {:?}",
                val_sp.offset,
                val_sp.tok
            );
        };
        let val = parse_val(field_name, val_str, val_sp.offset)?;
        Ok(NumericPredicate::compare(op, val))
    }

    fn parse_string_in_set_expr<W>(
        &mut self,
        field: CanonicalFilterField,
        field_name: &str,
        in_off: usize,
        default_eq_is_contains: bool,
        polarity: PredicatePolarity,
        wrap: W,
    ) -> anyhow::Result<FilterExpr>
    where
        W: Fn(StringMatchPredicate) -> FieldPredicate,
    {
        let mut exact_lits: Vec<ExactLiteral> = Vec::new();
        let mut other_preds: Vec<StringMatchPredicate> = Vec::new();
        self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
            let raw = extract_string_token(fname, item_sp)?;
            let classified = classify_eq_string_literal(
                field,
                fname,
                raw,
                default_eq_is_contains,
                PredicatePolarity::Positive,
            )?;
            match classified {
                StringMatchPredicate::Exact { pattern, .. } => {
                    let lit_opt = if field == CanonicalFilterField::Ec {
                        ExactLiteral::try_new_ec(pattern)
                    } else {
                        ExactLiteral::try_new(pattern)
                    };
                    let Some(lit) = lit_opt else {
                        anyhow::bail!(
                            "Internal wildcard classification error in '{fname} IN (...)' at byte offset {}",
                            item_sp.offset
                        );
                    };
                    exact_lits.push(lit);
                }
                other => other_preds.push(other),
            }
            Ok(())
        })?;

        let mut branches: Vec<StringMatchPredicate> =
            Vec::with_capacity(usize::from(!exact_lits.is_empty()) + other_preds.len());
        match exact_lits.len() {
            0 => {}
            1 => {
                if let Some(only) = exact_lits.pop() {
                    branches.push(StringMatchPredicate::Exact {
                        pattern: only.into_inner(),
                        polarity: PredicatePolarity::Positive,
                    });
                }
            }
            _ => {
                branches.push(StringMatchPredicate::InSet {
                    values: exact_lits,
                    polarity: PredicatePolarity::Positive,
                });
            }
        }
        branches.extend(other_preds);

        if branches.len() == 1
            && let Some(only) = branches.pop()
        {
            let pred = match polarity {
                PredicatePolarity::Positive => only,
                PredicatePolarity::Negated => only.invert(),
            };
            return Ok(FilterExpr::Pred(wrap(pred)));
        }

        let pos_or = FilterExpr::Or(
            branches
                .into_iter()
                .map(|sp| FilterExpr::Pred(wrap(sp)))
                .collect(),
        );
        Ok(match polarity {
            PredicatePolarity::Positive => pos_or,
            PredicatePolarity::Negated => FilterExpr::Not(Box::new(pos_or)),
        })
    }

    fn next_string_arg(&mut self, after_kw: &str, field_name: &str) -> anyhow::Result<String> {
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected string value after '{after_kw}' for '{field_name}'")
        })?;
        extract_string_token(field_name, val_sp)
    }

    pub(super) fn parse_string_predicate_expr<W>(
        &mut self,
        field: CanonicalFilterField,
        field_name: &str,
        default_eq_is_contains: bool,
        wrap: W,
    ) -> anyhow::Result<FilterExpr>
    where
        W: Fn(StringMatchPredicate) -> FieldPredicate,
    {
        let polarity = if self.consume_ident_eq("NOT").is_some() {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };

        if let Some(in_off) = self.consume_ident_eq("IN") {
            return self.parse_string_in_set_expr(
                field,
                field_name,
                in_off,
                default_eq_is_contains,
                polarity,
                wrap,
            );
        }
        if self.consume_ident_eq("CONTAINS").is_some() {
            let needle = self.next_string_arg("CONTAINS", field_name)?;
            return Ok(FilterExpr::Pred(wrap(StringMatchPredicate::Contains {
                needle,
                polarity,
            })));
        }
        if self.consume_ident_eq("STARTS_WITH").is_some() {
            let prefix = self.next_string_arg("STARTS_WITH", field_name)?;
            return Ok(FilterExpr::Pred(wrap(StringMatchPredicate::Prefix {
                prefix,
                polarity,
            })));
        }
        if self.consume_ident_eq("ENDS_WITH").is_some() {
            let suffix = self.next_string_arg("ENDS_WITH", field_name)?;
            return Ok(FilterExpr::Pred(wrap(StringMatchPredicate::Suffix {
                suffix,
                polarity,
            })));
        }
        if self.consume_ident_eq("LIKE").is_some() || self.consume_ident_eq("ILIKE").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected string value after 'LIKE' for '{field_name}'")
            })?;
            let sp = parse_like_pattern_token(field_name, val_sp, polarity)?;
            return Ok(FilterExpr::Pred(wrap(sp)));
        }
        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!(
                "Expected 'IN', 'LIKE', 'ILIKE', 'CONTAINS', 'STARTS_WITH', or 'ENDS_WITH' after 'NOT' for field '{field_name}'"
            );
        }

        self.parse_string_symbol_op_expr(field, field_name, default_eq_is_contains, wrap)
    }

    fn parse_string_symbol_op_expr<W>(
        &mut self,
        field: CanonicalFilterField,
        field_name: &str,
        default_eq_is_contains: bool,
        wrap: W,
    ) -> anyhow::Result<FilterExpr>
    where
        W: Fn(StringMatchPredicate) -> FieldPredicate,
    {
        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected operator (=, !=, ~=, ^=, IN, LIKE) after '{field_name}'")
        })?;
        match op_sp.tok {
            Token::TildeEq | Token::NotTildeEq => {
                let pol = if matches!(op_sp.tok, Token::TildeEq) {
                    PredicatePolarity::Positive
                } else {
                    PredicatePolarity::Negated
                };
                let needle = self.next_string_arg("~=", field_name)?;
                Ok(FilterExpr::Pred(wrap(StringMatchPredicate::Contains {
                    needle,
                    polarity: pol,
                })))
            }
            Token::CaretEq | Token::NotCaretEq => {
                let pol = if matches!(op_sp.tok, Token::CaretEq) {
                    PredicatePolarity::Positive
                } else {
                    PredicatePolarity::Negated
                };
                let prefix = self.next_string_arg("^=", field_name)?;
                Ok(FilterExpr::Pred(wrap(StringMatchPredicate::Prefix {
                    prefix,
                    polarity: pol,
                })))
            }
            Token::Op(op @ (CompOp::Eq | CompOp::Ne)) => {
                let pol = if op == CompOp::Eq {
                    PredicatePolarity::Positive
                } else {
                    PredicatePolarity::Negated
                };
                if self
                    .peek()
                    .is_some_and(|sp| matches!(sp.tok, Token::LParen))
                {
                    let hint_op = if op == CompOp::Eq { "IN" } else { "NOT IN" };
                    anyhow::bail!(
                        "Tuple equality shorthand '{field_name} {} (...)' is not supported at byte offset {}; use '{field_name} {hint_op} (...)' instead",
                        op.as_str(),
                        op_sp.offset
                    );
                }
                let s = self.next_string_arg(op.as_str(), field_name)?;
                let sp =
                    classify_eq_string_literal(field, field_name, s, default_eq_is_contains, pol)?;
                Ok(FilterExpr::Pred(wrap(sp)))
            }
            _ => anyhow::bail!(
                "Invalid operator {:?} for string field '{field_name}' at byte offset {} (expected =, !=, ~=, ^=, IN, LIKE)",
                op_sp.tok,
                op_sp.offset
            ),
        }
    }

    pub(super) fn parse_structure_source_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }
        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut sources = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                for src in parse_structure_source_set(&raw, item_sp.offset)? {
                    if !sources.contains(&src) {
                        sources.push(src);
                    }
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::StructureSource { sources, polarity });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self
            .next()
            .ok_or_else(|| anyhow::anyhow!("Expected '=', '!=', or 'IN' after '{field_name}'"))?;
        let Token::Op(op @ (CompOp::Eq | CompOp::Ne)) = op_sp.tok else {
            anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected structure source value after '{}' for '{field_name}'",
                op.as_str()
            )
        })?;
        let raw = extract_string_token(field_name, val_sp)?;
        let sources = parse_structure_source_set(&raw, val_sp.offset)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        Ok(FieldPredicate::StructureSource {
            sources,
            polarity: pol,
        })
    }

    pub(super) fn parse_structure_license_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }
        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut licenses = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                for lic in parse_structure_license_set(&raw, item_sp.offset)? {
                    if !licenses.contains(&lic) {
                        licenses.push(lic);
                    }
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::StructureLicense { licenses, polarity });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self
            .next()
            .ok_or_else(|| anyhow::anyhow!("Expected '=', '!=', or 'IN' after '{field_name}'"))?;
        let Token::Op(op @ (CompOp::Eq | CompOp::Ne)) = op_sp.tok else {
            anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected license value after '{}' for '{field_name}'",
                op.as_str()
            )
        })?;
        let raw = extract_string_token(field_name, val_sp)?;
        let licenses = parse_structure_license_set(&raw, val_sp.offset)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        Ok(FieldPredicate::StructureLicense {
            licenses,
            polarity: pol,
        })
    }

    pub(super) fn parse_structure_cofactor_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }
        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut cofactors = Vec::new();
            let mut wildcard_any = false;
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                if raw.trim() == "*" {
                    wildcard_any = true;
                    return Ok(());
                }
                let code = parse_cofactor_code_str(&raw, item_sp.offset)?;
                if !cofactors.contains(&code) {
                    cofactors.push(code);
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::StructureCofactor {
                cofactors,
                wildcard_any,
                polarity,
            });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self
            .next()
            .ok_or_else(|| anyhow::anyhow!("Expected '=', '!=', or 'IN' after '{field_name}'"))?;
        let Token::Op(op @ (CompOp::Eq | CompOp::Ne)) = op_sp.tok else {
            anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected cofactor/ligand CCD code after '{}' for '{field_name}'",
                op.as_str()
            )
        })?;
        let raw = extract_string_token(field_name, val_sp)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        if raw.trim() == "*" {
            return Ok(FieldPredicate::StructureCofactor {
                cofactors: Vec::new(),
                wildcard_any: true,
                polarity: pol,
            });
        }
        let code = parse_cofactor_code_str(&raw, val_sp.offset)?;
        Ok(FieldPredicate::StructureCofactor {
            cofactors: vec![code],
            wildcard_any: false,
            polarity: pol,
        })
    }

    pub(super) fn parse_pfam_tier_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut tiers = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                let tier = parse_pfam_tier_str(&raw, item_sp.offset)?;
                if !tiers.contains(&tier) {
                    tiers.push(tier);
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::Tier { tiers, polarity });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self
            .next()
            .ok_or_else(|| anyhow::anyhow!("Expected '=', '!=', or 'IN' after '{field_name}'"))?;
        let Token::Op(op @ (CompOp::Eq | CompOp::Ne)) = op_sp.tok else {
            anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected Pfam tier value ('seed' or 'full') after '{}' for '{field_name}'",
                op.as_str()
            )
        })?;
        let raw = extract_string_token(field_name, val_sp)?;
        let tier = parse_pfam_tier_str(&raw, val_sp.offset)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        Ok(FieldPredicate::Tier {
            tiers: vec![tier],
            polarity: pol,
        })
    }

    pub(super) fn parse_location_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut locations = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                let loc = parse_subcellular_location_str(&raw, item_sp.offset)?;
                if !locations.contains(&loc) {
                    locations.push(loc);
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::Location {
                locations,
                polarity,
            });
        }

        if self.consume_ident_eq("CONTAINS").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected subcellular location value after 'CONTAINS' for '{field_name}'"
                )
            })?;
            let raw = extract_string_token(field_name, val_sp)?;
            let loc = parse_subcellular_location_str(&raw, val_sp.offset)?;
            return Ok(FieldPredicate::Location {
                locations: vec![loc],
                polarity,
            });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' or 'CONTAINS' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected '=', '!=', '~=', or 'IN' after '{field_name}'")
        })?;
        let pol = match op_sp.tok {
            Token::Op(CompOp::Eq) | Token::TildeEq => PredicatePolarity::Positive,
            Token::Op(CompOp::Ne) | Token::NotTildeEq => PredicatePolarity::Negated,
            Token::Ident(kw) if kw.eq_ignore_ascii_case("CONTAINS") => PredicatePolarity::Positive,
            _ => anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', '~=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            ),
        };
        if self
            .peek()
            .is_some_and(|sp| matches!(sp.tok, Token::LParen))
        {
            let hint_op = if pol.is_positive() { "IN" } else { "NOT IN" };
            anyhow::bail!(
                "Tuple equality shorthand for '{field_name}' at byte offset {} is not supported; use '{field_name} {hint_op} (...)' instead",
                op_sp.offset
            );
        }
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected subcellular location value after operator for '{field_name}'")
        })?;
        let raw = extract_string_token(field_name, val_sp)?;
        let loc = parse_subcellular_location_str(&raw, val_sp.offset)?;
        Ok(FieldPredicate::Location {
            locations: vec![loc],
            polarity: pol,
        })
    }

    pub(super) fn parse_domain_arch_expr(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FilterExpr> {
        let mut negated = false;
        if self.consume_ident_eq("NOT").is_some() {
            negated = true;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let polarity = if negated {
                PredicatePolarity::Negated
            } else {
                PredicatePolarity::Positive
            };
            let mut exprs = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                let pat = ArchPattern::parse(&raw, polarity).map_err(|e| {
                    anyhow::anyhow!(
                        "Invalid domain architecture pattern '{raw}' in '{field_name} IN (...)' at byte offset {}: {e}",
                        item_sp.offset
                    )
                })?;
                exprs.push(FilterExpr::Pred(FieldPredicate::DomainArch(pat)));
                Ok(())
            })?;
            return Ok(match exprs.len() {
                0 => FilterExpr::Empty,
                1 => exprs.pop().unwrap_or(FilterExpr::Empty),
                _ if negated => FilterExpr::And(exprs),
                _ => FilterExpr::Or(exprs),
            });
        }

        if self.consume_ident_eq("CONTAINS").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected domain architecture pattern after 'CONTAINS' for '{field_name}'"
                )
            })?;
            return Self::finish_domain_arch_pred(field_name, val_sp, negated);
        }

        if negated {
            let err_off = self.peek().map_or(0, |t| t.offset);
            anyhow::bail!(
                "Invalid syntax '{field_name} NOT ...' at byte offset {err_off}; use '{field_name} != ...', '{field_name} !~= ...', '{field_name} NOT IN (...)', '{field_name} NOT CONTAINS ...', or 'NOT ({field_name} = ...)'"
            );
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected operator (=, !=, ~=, !~=, IN, CONTAINS) after domain architecture field '{field_name}'"
            )
        })?;

        let (val_sp, is_neg) = match op_sp.tok {
            Token::TildeEq | Token::Op(CompOp::Eq) => (
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected domain architecture pattern after operator for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?,
                false,
            ),
            Token::NotTildeEq | Token::Op(CompOp::Ne) => (
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected domain architecture pattern after negated operator for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?,
                true,
            ),
            _ => anyhow::bail!(
                "Invalid operator {:?} for domain architecture field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, IN, or CONTAINS)",
                op_sp.tok,
                op_sp.offset
            ),
        };

        Self::finish_domain_arch_pred(field_name, val_sp, is_neg)
    }

    fn finish_domain_arch_pred(
        field_name: &str,
        val_sp: &SpannedToken<'_>,
        negated: bool,
    ) -> anyhow::Result<FilterExpr> {
        let raw = extract_string_token(field_name, val_sp)?;
        let polarity = if negated {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };
        let pattern = ArchPattern::parse(&raw, polarity).map_err(|e| {
            anyhow::anyhow!(
                "Invalid domain architecture pattern '{raw}' for field '{field_name}' at byte offset {}: {e}",
                val_sp.offset
            )
        })?;
        Ok(FilterExpr::Pred(FieldPredicate::DomainArch(pattern)))
    }

    pub(super) fn parse_clade_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut selectors = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let sel = parse_validated_clade_selector(fname, item_sp)?;
                if !selectors.contains(&sel) {
                    selectors.push(sel);
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::Clade {
                selectors,
                polarity,
            });
        }

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
        }

        let op_sp = self
            .next()
            .ok_or_else(|| anyhow::anyhow!("Expected '=', '!=', or 'IN' after '{field_name}'"))?;
        let Token::Op(op @ (CompOp::Eq | CompOp::Ne)) = op_sp.tok else {
            anyhow::bail!(
                "Field '{field_name}' only supports '=', '!=', or 'IN (...)' at byte offset {}",
                op_sp.offset
            );
        };
        let val_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected clade name or TaxId after '{}' for '{field_name}'",
                op.as_str()
            )
        })?;
        let sel = parse_validated_clade_selector(field_name, val_sp)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        Ok(FieldPredicate::Clade {
            selectors: vec![sel],
            polarity: pol,
        })
    }

    pub(super) fn parse_motif_predicate(
        &mut self,
        field_name: &str,
        is_3di: bool,
    ) -> anyhow::Result<FieldPredicate> {
        let negated = self.consume_ident_eq("NOT").is_some();
        let (val_sp, is_neg) = if let Some(c_off) = self.consume_ident_eq("CONTAINS") {
            let v = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected PROSITE pattern string after 'CONTAINS' for '{field_name}' at byte offset {c_off}"
                )
            })?;
            (v, negated)
        } else if negated {
            let err_off = self.peek().map_or(0, |t| t.offset);
            anyhow::bail!(
                "Invalid syntax '{field_name} NOT ...' at byte offset {err_off}; use '{field_name} != ...', '{field_name} !~= ...', '{field_name} NOT CONTAINS ...', or 'NOT ({field_name} = ...)'"
            );
        } else {
            let op_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected operator (=, !=, ~=, !~=, CONTAINS) after motif field '{field_name}'"
                )
            })?;
            match op_sp.tok {
                Token::TildeEq | Token::Op(CompOp::Eq) => (
                    self.next().ok_or_else(|| {
                        anyhow::anyhow!(
                            "Expected PROSITE pattern string after operator for '{field_name}' at byte offset {}",
                            op_sp.offset
                        )
                    })?,
                    false,
                ),
                Token::NotTildeEq | Token::Op(CompOp::Ne) => (
                    self.next().ok_or_else(|| {
                        anyhow::anyhow!(
                            "Expected PROSITE pattern string after negated operator for '{field_name}' at byte offset {}",
                            op_sp.offset
                        )
                    })?,
                    true,
                ),
                _ => anyhow::bail!(
                    "Invalid operator {:?} for motif field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, or CONTAINS)",
                    op_sp.tok,
                    op_sp.offset
                ),
            }
        };

        if matches!(
            self.peek().map(|t| &t.tok),
            Some(Token::DotDot | Token::DotDotEq)
        ) {
            anyhow::bail!(
                "Range operator '..' is not supported for motif field '{field_name}' at byte offset {}",
                val_sp.offset
            );
        }

        let raw = Self::extract_motif_pattern_literal(val_sp, field_name)?;

        let polarity = if is_neg {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };

        if is_3di {
            let pattern = PrositePattern::compile_3di(&raw).map_err(|e| {
                anyhow::anyhow!(
                    "Invalid 3Di motif pattern '{raw}' for field '{field_name}' at byte offset {}: {e}",
                    val_sp.offset
                )
            })?;
            Ok(FieldPredicate::Structure3diMotif {
                pattern: Box::new(pattern),
                raw,
                polarity,
            })
        } else {
            let pattern = PrositePattern::compile(&raw).map_err(|e| {
                anyhow::anyhow!(
                    "Invalid PROSITE pattern '{raw}' for field '{field_name}' at byte offset {}: {e}",
                    val_sp.offset
                )
            })?;
            Ok(FieldPredicate::PrositeMotif {
                pattern: Box::new(pattern),
                raw,
                polarity,
            })
        }
    }

    fn extract_motif_pattern_literal(
        val_sp: &SpannedToken<'_>,
        field_name: &str,
    ) -> anyhow::Result<String> {
        match &val_sp.tok {
            Token::Quoted(q) => {
                let trimmed = q.as_str().trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "Empty motif pattern for field '{field_name}' at byte offset {}",
                        val_sp.offset
                    );
                }
                Ok(trimmed.to_owned())
            }
            Token::Ident(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "Empty motif pattern for field '{field_name}' at byte offset {}",
                        val_sp.offset
                    );
                }
                reject_unquoted_reserved_keyword(field_name, trimmed, val_sp.offset)?;
                Ok(trimmed.to_owned())
            }
            Token::Handle(h) => {
                let trimmed = h.trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "Empty motif handle '@' for field '{field_name}' at byte offset {}",
                        val_sp.offset
                    );
                }
                Ok(format!("@{trimmed}"))
            }
            _ => anyhow::bail!(
                "Expected string or pattern literal for motif field '{field_name}' at byte offset {}, found {:?}",
                val_sp.offset,
                val_sp.tok
            ),
        }
    }

    fn parse_terminal_window_arg(&mut self, field_name: &str, lp_off: usize) -> anyhow::Result<u8> {
        let win_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected integer window length ({MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN}) inside '{field_name}(...)' at byte offset {lp_off}"
            )
        })?;
        let Token::Number(win_str) = win_sp.tok else {
            anyhow::bail!(
                "Expected integer window length ({MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN}) inside '{field_name}(...)' at byte offset {}, found {:?}",
                win_sp.offset,
                win_sp.tok
            );
        };
        if !is_strict_unsigned_digits(win_str) {
            anyhow::bail!(
                "Invalid window length '{win_str}' for '{field_name}' at byte offset {} (expected unsigned integer in {MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN} without sign prefix)",
                win_sp.offset
            );
        }
        let w = win_str.parse::<u8>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid window length '{win_str}' for '{field_name}' at byte offset {} (expected integer in {MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN})",
                win_sp.offset
            )
        })?;
        if !(MIN_TERMINAL_WINDOW_LEN..=MAX_TERMINAL_WINDOW_LEN).contains(&w) {
            anyhow::bail!(
                "Terminal window length {w} out of range for '{field_name}' at byte offset {} (expected {MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN} residues)",
                win_sp.offset
            );
        }
        match self.next() {
            Some(SpannedToken {
                tok: Token::RParen, ..
            }) => Ok(w),
            Some(other) => anyhow::bail!(
                "Expected closing ')' after '{field_name}({w}' at byte offset {}, found {:?}",
                other.offset,
                other.tok
            ),
            None => anyhow::bail!(
                "Unclosed '(' for '{field_name}({w}' starting at byte offset {lp_off}"
            ),
        }
    }

    pub(super) fn parse_terminal_biophysics_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_name: &str,
        terminus: TerminusKind,
        metric: TerminalMetricKind,
    ) -> anyhow::Result<FieldPredicate> {
        let window_len = if let Some(SpannedToken {
            tok: Token::LParen,
            offset: lp_off,
        }) = self.peek()
        {
            let lp_off = *lp_off;
            self.next();
            self.parse_terminal_window_arg(field_name, lp_off)?
        } else {
            DEFAULT_TERMINAL_WINDOW_LEN
        };

        let domain = field.capabilities().float_domain;
        let polarized = self
            .parse_numeric_predicate(field_name, |f, r, off| parse_field_f32(domain, f, r, off))?;
        Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate::from_polarized(terminus, metric, window_len, polarized),
        ))
    }

    pub(super) fn parse_constellation_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let negated = self.consume_ident_eq("NOT").is_some();
        let (val_sp, is_neg) = if let Some(c_off) = self.consume_ident_eq("CONTAINS") {
            let v = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected 3D constellation string after 'CONTAINS' for '{field_name}' at byte offset {c_off}"
                )
            })?;
            (v, negated)
        } else if negated {
            let err_off = self.peek().map_or(0, |t| t.offset);
            anyhow::bail!(
                "Invalid syntax '{field_name} NOT ...' at byte offset {err_off}; use '{field_name} != ...', '{field_name} !~= ...', '{field_name} NOT CONTAINS ...', or 'NOT ({field_name} = ...)'"
            );
        } else {
            let op_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected operator (=, !=, ~=, !~=, CONTAINS) after 3D constellation field '{field_name}'"
                )
            })?;
            match op_sp.tok {
                Token::TildeEq | Token::Op(CompOp::Eq) => (
                    self.next().ok_or_else(|| {
                        anyhow::anyhow!(
                            "Expected 3D constellation string after operator for '{field_name}' at byte offset {}",
                            op_sp.offset
                        )
                    })?,
                    false,
                ),
                Token::NotTildeEq | Token::Op(CompOp::Ne) => (
                    self.next().ok_or_else(|| {
                        anyhow::anyhow!(
                            "Expected 3D constellation string after negated operator for '{field_name}' at byte offset {}",
                            op_sp.offset
                        )
                    })?,
                    true,
                ),
                _ => anyhow::bail!(
                    "Invalid operator {:?} for 3D constellation field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, or CONTAINS)",
                    op_sp.tok,
                    op_sp.offset
                ),
            }
        };

        let raw = extract_string_token(field_name, val_sp)?;
        let polarity = if is_neg {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };
        let spec = pvault_3d::ConstellationSpec::parse(&raw).map_err(|e| {
            anyhow::anyhow!(
                "Invalid 3D constellation '{raw}' for field '{field_name}' at byte offset {}: {e}",
                val_sp.offset
            )
        })?;
        Ok(FieldPredicate::StructureConstellation {
            spec: Box::new(spec),
            raw,
            polarity,
        })
    }

    pub(super) fn parse_abs_predicate(&mut self, abs_offset: usize) -> anyhow::Result<FilterExpr> {
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::LParen,
                ..
            })
        ) {
            anyhow::bail!(
                "Expected '(' after 'ABS' at byte offset {abs_offset} (syntax: ABS(<field> - <target>) <= <tol>)"
            );
        }
        let field_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected numeric field name inside 'ABS(...)' starting at byte offset {abs_offset}"
            )
        })?;
        let Token::Ident(field_raw) = field_sp.tok else {
            anyhow::bail!(
                "Expected numeric field name inside 'ABS(...)' at byte offset {}, found {:?}",
                field_sp.offset,
                field_sp.tok
            );
        };
        let (subject, field_raw, target) =
            self.parse_abs_inner_subject(field_raw, field_sp.offset, abs_offset)?;
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::RParen,
                ..
            })
        ) {
            anyhow::bail!(
                "Expected closing ')' in 'ABS({field_raw} - {target})' starting at byte offset {abs_offset}"
            );
        }
        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected comparison operator (<=, <, =, >=, >, !=) after 'ABS({field_raw} - {target})'"
            )
        })?;
        let Token::Op(op) = op_sp.tok else {
            anyhow::bail!(
                "Expected comparison operator (<=, <, =, >=, >, !=) after 'ABS(...)' at byte offset {}, found {:?}",
                op_sp.offset,
                op_sp.tok
            );
        };
        let tol_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected numeric tolerance after '{}' for 'ABS({field_raw} - {target})' at byte offset {}",
                op.as_str(),
                op_sp.offset
            )
        })?;
        let Some(tol_str) = token_scalar_str(&tol_sp.tok) else {
            anyhow::bail!(
                "Expected numeric tolerance for 'ABS({field_raw} - {target})' at byte offset {}, found {:?}",
                tol_sp.offset,
                tol_sp.tok
            );
        };
        let tol = parse_f64(field_raw, tol_str, tol_sp.offset)?;
        let bounds_overflow = crate::dsl::optimizer::abs::abs_value_overflows_f32(target)
            || crate::dsl::optimizer::abs::abs_value_overflows_f32(tol)
            || (tol >= 0.0
                && (crate::dsl::optimizer::abs::abs_sum_overflows_f32(target, -tol)
                    || crate::dsl::optimizer::abs::abs_sum_overflows_f32(target, tol)));
        if bounds_overflow {
            anyhow::bail!(
                "Numeric overflow in 'ABS({field_raw} - {target}) {} {tol}' at byte offset {} (bounds exceed finite f32 range)",
                op.as_str(),
                tol_sp.offset
            );
        }
        Ok(FilterExpr::Abs(Box::new(AbsPredicate {
            subject,
            target,
            tol,
            op,
        })))
    }

    fn build_abs_target_for_field(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &str,
        allow_explicit_window: bool,
    ) -> anyhow::Result<AbsTarget> {
        let term_spec = match field {
            CanonicalFilterField::NTermGravy => {
                Some((TerminusKind::NTerm, TerminalMetricKind::Gravy))
            }
            CanonicalFilterField::CTermGravy => {
                Some((TerminusKind::CTerm, TerminalMetricKind::Gravy))
            }
            CanonicalFilterField::NTermCharge => {
                Some((TerminusKind::NTerm, TerminalMetricKind::NetChargePh74))
            }
            CanonicalFilterField::CTermCharge => {
                Some((TerminusKind::CTerm, TerminalMetricKind::NetChargePh74))
            }
            _ => None,
        };
        if let Some((terminus, metric)) = term_spec {
            let win_raw = if allow_explicit_window
                && matches!(
                    self.peek(),
                    Some(SpannedToken {
                        tok: Token::LParen,
                        ..
                    })
                ) {
                let lp_off = self.next().map_or(0, |t| t.offset);
                self.parse_terminal_window_arg(field_raw, lp_off)?
            } else {
                DEFAULT_TERMINAL_WINDOW_LEN
            };
            let window_len = core::num::NonZeroU8::new(win_raw).ok_or_else(|| {
                anyhow::anyhow!("Terminal window length for '{field_raw}' must be >= 1")
            })?;
            Ok(AbsTarget::Terminal {
                terminus,
                metric,
                window_len,
            })
        } else {
            Ok(AbsTarget::Scalar(field))
        }
    }

    fn parse_abs_inner_subject(
        &mut self,
        raw_ident: &'a str,
        field_offset: usize,
        abs_offset: usize,
    ) -> anyhow::Result<(AbsTarget, &'a str, f64)> {
        if let Some(field) = CanonicalFilterField::parse_str(raw_ident) {
            self.validate_field_in_scope(field, raw_ident, field_offset)?;
            if !field.supports_abs() {
                anyhow::bail!(
                    "Field '{raw_ident}' at byte offset {field_offset} does not support numeric ABS(<field> - <target>) window predicates"
                );
            }
            let subject = self.build_abs_target_for_field(field, raw_ident, true)?;
            let target = self.parse_abs_target_value(raw_ident, abs_offset)?;
            return Ok((subject, raw_ident, target));
        }

        // Unspaced `ABS(<field>-<target>)`, `ABS(<field>--<target>)`, `ABS(<field>- <target>)`,
        // or `ABS(<field>-<mantissa>e+<exp>)` split strictly inside `ABS(...)` so bare hyphenated
        // identifiers (`gene = pro-1`, `FROM cov-2`) remain purely lexical.
        if let Some((prefix, rest)) = raw_ident.split_once('-')
            && let Some(field) = CanonicalFilterField::parse_str(prefix)
        {
            self.validate_field_in_scope(field, prefix, field_offset)?;
            if !field.supports_abs() {
                anyhow::bail!(
                    "Field '{prefix}' at byte offset {field_offset} does not support numeric ABS(<field> - <target>) window predicates"
                );
            }
            let subject = self.build_abs_target_for_field(field, prefix, false)?;
            let rest_offset = field_offset + prefix.len() + 1;
            let target = if rest.is_empty() {
                let num_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected numeric target after '-' inside 'ABS({prefix} - ...)' at byte offset {rest_offset}"
                    )
                })?;
                let (Token::Number(s) | Token::Ident(s)) = num_sp.tok else {
                    anyhow::bail!(
                        "Expected numeric target after '-' inside 'ABS({prefix} - ...)' at byte offset {}, found {:?}",
                        num_sp.offset,
                        num_sp.tok
                    );
                };
                parse_f64(prefix, s, num_sp.offset)?
            } else if rest.ends_with(['e', 'E'])
                && let Some(SpannedToken {
                    tok: Token::Number(exp),
                    ..
                }) = self.peek()
                && exp.starts_with('+')
            {
                let exp_str = *exp;
                self.next();
                let joined = format!("{rest}{exp_str}");
                parse_f64(prefix, &joined, rest_offset)?
            } else {
                parse_f64(prefix, rest, rest_offset)?
            };
            return Ok((subject, prefix, target));
        }

        Err(super::unknown_field_error(raw_ident, field_offset))
    }

    fn parse_abs_target_value(
        &mut self,
        field_raw: &str,
        abs_offset: usize,
    ) -> anyhow::Result<f64> {
        if matches!(
            self.peek(),
            Some(SpannedToken {
                tok: Token::RParen,
                ..
            })
        ) {
            // Single-argument shorthand `ABS(<field>) <op> <d>` == `ABS(<field> - 0) <op> <d>`.
            return Ok(0.0);
        }
        let sign_or_num = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected '- <target>' or ')' after '{field_raw}' inside 'ABS(...)' starting at byte offset {abs_offset}"
            )
        })?;
        match sign_or_num.tok {
            Token::Minus => {
                let num_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected numeric target after '-' inside 'ABS({field_raw} - ...)' at byte offset {}",
                        sign_or_num.offset
                    )
                })?;
                let (Token::Number(s) | Token::Ident(s)) = num_sp.tok else {
                    anyhow::bail!(
                        "Expected numeric target after '-' inside 'ABS({field_raw} - ...)' at byte offset {}, found {:?}",
                        num_sp.offset,
                        num_sp.tok
                    );
                };
                parse_f64(field_raw, s, num_sp.offset)
            }
            Token::Plus => {
                let num_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected numeric target after '+' inside 'ABS({field_raw} + ...)' at byte offset {}",
                        sign_or_num.offset
                    )
                })?;
                let (Token::Number(s) | Token::Ident(s)) = num_sp.tok else {
                    anyhow::bail!(
                        "Expected numeric target after '+' inside 'ABS({field_raw} + ...)' at byte offset {}, found {:?}",
                        num_sp.offset,
                        num_sp.tok
                    );
                };
                Ok(-parse_f64(field_raw, s, num_sp.offset)?)
            }
            Token::Number(s) if s.starts_with('-') || s.starts_with('+') => {
                // `ABS(pI -7.4)` or `ABS(pI-7.4)` where `-7.4` was lexed as a signed number
                Ok(-parse_f64(field_raw, s, sign_or_num.offset)?)
            }
            _ => anyhow::bail!(
                "Expected '-' followed by target number inside 'ABS({field_raw} - <target>)' at byte offset {}, found {:?}",
                sign_or_num.offset,
                sign_or_num.tok
            ),
        }
    }
}

fn parse_bool_literal(s: &str, field_name: &str, offset: usize) -> anyhow::Result<bool> {
    if s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") || s == "1" {
        Ok(true)
    } else if s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("no") || s == "0" {
        Ok(false)
    } else {
        anyhow::bail!(
            "Invalid boolean value '{s}' for '{field_name}' at byte offset {offset} (expected true or false)"
        );
    }
}

fn parse_validated_clade_selector(
    field_name: &str,
    sp: &SpannedToken<'_>,
) -> anyhow::Result<pvault_storage::taxonomy::CladeSelector> {
    let raw = extract_string_token(field_name, sp)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "Empty clade value for field '{field_name}' at byte offset {} (expected a positive NCBI TaxId >= 1 or clade scientific name)",
            sp.offset
        );
    }
    let unsigned_digits = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    let looks_numeric_literal =
        !unsigned_digits.is_empty() && unsigned_digits.bytes().all(|b| b.is_ascii_digit());
    if matches!(sp.tok, Token::Number(_)) || looks_numeric_literal {
        let tax_id = parse_tax_id(field_name, trimmed, sp.offset)?;
        if tax_id.get() == 0 {
            anyhow::bail!(
                "Invalid clade TaxId '0' for field '{field_name}' at byte offset {} (expected a positive NCBI TaxId >= 1 or clade scientific name)",
                sp.offset
            );
        }
        return Ok(pvault_storage::taxonomy::CladeSelector::ByTaxId(tax_id));
    }
    Ok(pvault_storage::taxonomy::CladeSelector::parse(trimmed))
}

fn extract_string_token(field_name: &str, sp: &SpannedToken<'_>) -> anyhow::Result<String> {
    if matches!(sp.tok, Token::LParen) {
        anyhow::bail!(
            "Parenthesized tuple shorthand `= (...)` / `!= (...)` is not supported for field '{field_name}' at byte offset {}; use `IN (...)` or `NOT IN (...)`",
            sp.offset
        );
    }
    match &sp.tok {
        Token::Quoted(q) => {
            if q.as_str().is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            Ok(q.as_str().to_owned())
        }
        Token::Ident(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            reject_unquoted_reserved_keyword(field_name, trimmed, sp.offset)?;
            Ok(trimmed.to_owned())
        }
        Token::Number(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            Ok(trimmed.to_owned())
        }
        _ => anyhow::bail!(
            "Expected string or identifier value for field '{field_name}' at byte offset {}, found {:?}",
            sp.offset,
            sp.tok
        ),
    }
}

fn parse_like_pattern_token(
    field_name: &str,
    sp: &SpannedToken<'_>,
    polarity: PredicatePolarity,
) -> anyhow::Result<StringMatchPredicate> {
    if matches!(sp.tok, Token::LParen) {
        anyhow::bail!(
            "Parenthesized tuple shorthand `= (...)` / `!= (...)` is not supported for field '{field_name}' at byte offset {}; use `IN (...)` or `NOT IN (...)`",
            sp.offset
        );
    }
    match &sp.tok {
        Token::Quoted(q) => {
            if q.as_str().is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            classify_like_pattern_escaped(field_name, q.raw_inner, Some(q.quote), polarity)
        }
        Token::Ident(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            reject_unquoted_reserved_keyword(field_name, trimmed, sp.offset)?;
            classify_like_pattern_escaped(field_name, trimmed, None, polarity)
        }
        Token::Number(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                anyhow::bail!(
                    "Empty string literal for field '{field_name}' at byte offset {}",
                    sp.offset
                );
            }
            classify_like_pattern_escaped(field_name, trimmed, None, polarity)
        }
        _ => anyhow::bail!(
            "Expected string or identifier value for field '{field_name}' at byte offset {}, found {:?}",
            sp.offset,
            sp.tok
        ),
    }
}

fn classify_like_pattern_escaped(
    field_name: &str,
    raw_pat: &str,
    quote: Option<u8>,
    polarity: PredicatePolarity,
) -> anyhow::Result<StringMatchPredicate> {
    let mut starts_wild = false;
    let mut pending_wild = false;
    let mut core = String::with_capacity(raw_pat.len());
    let mut chars = raw_pat.chars().peekable();
    let quote_char = quote.map(char::from);

    while let Some(ch) = chars.next() {
        let maybe_lit = if Some(ch) == quote_char && chars.peek() == Some(&ch) {
            let _ = chars.next();
            Some(ch)
        } else if ch == '\\' {
            match chars.peek().copied() {
                Some(next @ ('%' | '*' | '\\')) => {
                    let _ = chars.next();
                    Some(next)
                }
                Some(next) if Some(next) == quote_char => {
                    let _ = chars.next();
                    Some(next)
                }
                _ => Some('\\'),
            }
        } else if matches!(ch, '%' | '*') {
            None
        } else {
            Some(ch)
        };

        if let Some(lit) = maybe_lit {
            if pending_wild {
                anyhow::bail!(
                    "Internal mid-string wildcard in '{raw_pat}' for field '{field_name}' is not supported; use leading/trailing '%' wildcards or combine predicates with AND"
                );
            }
            core.push(lit);
        } else if core.is_empty() {
            starts_wild = true;
        } else {
            pending_wild = true;
        }
    }

    if core.is_empty() {
        return Ok(StringMatchPredicate::AnyNonEmpty { polarity });
    }
    let ends_wild = pending_wild;
    let pred = match (starts_wild, ends_wild) {
        (true, true) => StringMatchPredicate::Contains {
            needle: core,
            polarity,
        },
        (true, false) => StringMatchPredicate::Suffix {
            suffix: core,
            polarity,
        },
        (false, true) => StringMatchPredicate::Prefix {
            prefix: core,
            polarity,
        },
        (false, false) => StringMatchPredicate::Exact {
            pattern: core,
            polarity,
        },
    };
    Ok(pred)
}

fn classify_like_pattern(
    field_name: &str,
    raw_pat: &str,
    polarity: PredicatePolarity,
) -> anyhow::Result<StringMatchPredicate> {
    let starts_wild = raw_pat.starts_with(['%', '*']);
    let ends_wild = raw_pat.ends_with(['%', '*']);
    let core = raw_pat.trim_matches(['%', '*']);
    if core.is_empty() {
        return Ok(StringMatchPredicate::AnyNonEmpty { polarity });
    }
    if core.contains(['%', '*']) {
        anyhow::bail!(
            "Internal mid-string wildcard in '{raw_pat}' for field '{field_name}' is not supported; use leading/trailing '%' wildcards or combine predicates with AND"
        );
    }
    let pred = match (starts_wild, ends_wild) {
        (true, true) => StringMatchPredicate::Contains {
            needle: core.to_owned(),
            polarity,
        },
        (true, false) => StringMatchPredicate::Suffix {
            suffix: core.to_owned(),
            polarity,
        },
        (false, true) => StringMatchPredicate::Prefix {
            prefix: core.to_owned(),
            polarity,
        },
        (false, false) => StringMatchPredicate::Exact {
            pattern: core.to_owned(),
            polarity,
        },
    };
    Ok(pred)
}

fn classify_eq_string_literal(
    field: CanonicalFilterField,
    field_name: &str,
    s: String,
    default_eq_is_contains: bool,
    polarity: PredicatePolarity,
) -> anyhow::Result<StringMatchPredicate> {
    if field == CanonicalFilterField::Ec {
        if s.trim_matches(['*', '%']).is_empty() {
            return Ok(StringMatchPredicate::AnyNonEmpty { polarity });
        }
        if s.contains('*') && !s.contains('%') {
            if crate::dsl::ast::fields::is_valid_trailing_ec_wildcard_str(&s) {
                return Ok(StringMatchPredicate::Exact {
                    pattern: s,
                    polarity,
                });
            }
            anyhow::bail!(
                "Invalid EC wildcard '{s}' for field '{field_name}': only trailing '.*' hierarchy wildcards (e.g. '2.*.*', '2.4.*') are supported; trailing '.-' (e.g. '2.4.1.-') matches literal UniProt partial EC codes"
            );
        }
        if s.contains('%') {
            return classify_like_pattern(field_name, &s, polarity);
        }
        return Ok(StringMatchPredicate::Exact {
            pattern: s,
            polarity,
        });
    }

    if s.contains('%') || s.contains('*') {
        return classify_like_pattern(field_name, &s.replace('*', "%"), polarity);
    }
    let pred = if default_eq_is_contains {
        StringMatchPredicate::Contains {
            needle: s,
            polarity,
        }
    } else {
        StringMatchPredicate::Exact {
            pattern: s,
            polarity,
        }
    };
    Ok(pred)
}

fn parse_structure_source_set(raw: &str, offset: usize) -> anyhow::Result<Vec<StructureSource>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pdb" | "pdb100" | "wwpdb" | "experimental" | "xray" | "cryoem" | "nmr" => {
            Ok(vec![StructureSource::WwPdb])
        }
        "afdb_swissprot" | "swissprot" | "afdb-swissprot" => {
            Ok(vec![StructureSource::AfdbSwissProt])
        }
        "afdb_proteome" | "proteome" | "afdb_ecoli" | "ecoli" | "afdb-proteome" => {
            Ok(vec![StructureSource::AfdbProteome])
        }
        "esmatlas" | "esmfold" | "esm" => Ok(vec![StructureSource::EsmFold]),
        "boltz" | "boltz2" | "openfold" | "boltz_openfold" => {
            Ok(vec![StructureSource::BoltzOpenFold])
        }
        "af3" | "alphafold3" | "alphafold_3" => Ok(vec![StructureSource::AlphaFold3]),
        "custom" => Ok(vec![StructureSource::Custom]),
        // Umbrella sets:
        "afdb" | "af2" | "alphafold" => Ok(vec![
            StructureSource::AfdbSwissProt,
            StructureSource::AfdbProteome,
        ]),
        "predicted" => Ok(vec![
            StructureSource::AfdbSwissProt,
            StructureSource::AfdbProteome,
            StructureSource::EsmFold,
            StructureSource::BoltzOpenFold,
            StructureSource::AlphaFold3,
        ]),
        _ => anyhow::bail!(
            "Unknown structure source '{raw}' at byte offset {offset} (expected 'pdb100'/'pdb', 'afdb_swissprot', 'afdb_proteome', 'esmfold'/'esmatlas', 'boltz', 'alphafold3'/'af3', 'custom', or umbrella 'experimental'/'afdb'/'predicted')"
        ),
    }
}

fn parse_structure_license_set(raw: &str, offset: usize) -> anyhow::Result<Vec<LicenseKind>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cc0" | "cc0-1.0" | "public_domain" | "public-domain" => {
            Ok(vec![LicenseKind::Cc0PublicDomain])
        }
        "cc-by" | "cc-by-4.0" | "cc_by_4" | "cc_by" | "attribution" => {
            Ok(vec![LicenseKind::CcBy4Attribution])
        }
        "permissive" | "mit" | "apache" | "apache-2.0" | "bsd" => {
            Ok(vec![LicenseKind::PermissiveOpenSource])
        }
        "cc-by-sa" | "cc-by-sa-4.0" | "cc_by_sa_4" | "cc_by_sa" | "sharealike" | "share-alike" => {
            Ok(vec![LicenseKind::CcBySa4ShareAlike])
        }
        "proprietary" | "customer" | "private" | "internal" => {
            Ok(vec![LicenseKind::ProprietaryCustomer])
        }
        "non_commercial" | "non-commercial" | "nc" | "academic" | "af3_nc" => {
            Ok(vec![LicenseKind::NonCommercialRestricted])
        }
        // Umbrella sets:
        "commercial_ok" | "commercial" | "commercial-ok" => Ok(vec![
            LicenseKind::Cc0PublicDomain,
            LicenseKind::CcBy4Attribution,
            LicenseKind::PermissiveOpenSource,
            LicenseKind::CcBySa4ShareAlike,
        ]),
        _ => anyhow::bail!(
            "Unknown license '{raw}' at byte offset {offset} (expected 'cc0-1.0'/'cc0', 'cc-by-4.0'/'cc-by', 'permissive'/'apache-2.0', 'cc-by-sa-4.0'/'cc-by-sa', 'proprietary', 'non_commercial'/'nc', or umbrella 'commercial_ok')"
        ),
    }
}

fn parse_cofactor_code_str(raw: &str, offset: usize) -> anyhow::Result<CofactorCode> {
    if CofactorCode::from_ascii_trimmed(raw).is_none() {
        anyhow::bail!(
            "Invalid cofactor/ligand CCD code '{raw}' at byte offset {offset} (expected 1..=8 ASCII alphanumeric chars such as 'ZN', 'MG', 'ATP', 'HEM')"
        );
    }
    let Some(code) = CofactorCode::from_hetatm_comp_id(raw) else {
        anyhow::bail!(
            "CCD code '{raw}' at byte offset {offset} is an excluded solvent/crystallographic buffer artifact ('HOH', 'SO4', 'GOL', etc.)"
        );
    };
    Ok(code)
}

fn parse_pfam_tier_str(raw: &str, offset: usize) -> anyhow::Result<PfamTier> {
    PfamTier::from_str_ignore_ascii_case(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown Pfam tier '{raw}' at byte offset {offset} (expected 'seed' or 'full')"
        )
    })
}

fn parse_subcellular_location_str(raw: &str, offset: usize) -> anyhow::Result<SubcellularLocation> {
    SubcellularLocation::from_str_ignore_ascii_case(raw).ok_or_else(|| {
        let valid = SubcellularLocation::ALL
            .iter()
            .map(|l| l.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::anyhow!(
            "Unknown subcellular location '{raw}' at byte offset {offset} (supported locations: {valid})"
        )
    })
}

pub(super) fn parse_u32(field: &str, raw: &str, offset: usize) -> anyhow::Result<u32> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid unsigned integer '{raw}' for field '{field}' at byte offset {offset}"
        );
    }
    raw.parse::<u32>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid unsigned integer '{raw}' for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_u16(field: &str, raw: &str, offset: usize) -> anyhow::Result<u16> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid 16-bit integer '{raw}' (0..=65535) for field '{field}' at byte offset {offset}"
        );
    }
    raw.parse::<u16>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid 16-bit integer '{raw}' (0..=65535) for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_u8(field: &str, raw: &str, offset: usize) -> anyhow::Result<u8> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid 8-bit integer '{raw}' (0..=255) for field '{field}' at byte offset {offset}"
        );
    }
    raw.parse::<u8>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid 8-bit integer '{raw}' (0..=255) for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_pe_u8(field: &str, raw: &str, offset: usize) -> anyhow::Result<u8> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid protein existence level '{raw}' (expected 0..=5) for field '{field}' at byte offset {offset}"
        );
    }
    let n = raw.parse::<u8>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid protein existence level '{raw}' (expected 0..=5) for field '{field}' at byte offset {offset}"
        )
    })?;
    if n > 5 {
        anyhow::bail!(
            "Protein existence level '{raw}' out of range (expected 0..=5) for field '{field}' at byte offset {offset}"
        );
    }
    Ok(n)
}

pub(super) fn parse_tax_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<TaxId> {
    let n = parse_u32(field, raw, offset)?;
    TaxId::new(n).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid TaxId '{raw}' for field '{field}' at byte offset {offset} (must be > 0)"
        )
    })
}

pub(super) fn parse_cluster_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<ClusterId> {
    let stripped = raw.strip_prefix("cluster_").unwrap_or(raw);
    let n = parse_u32(field, stripped, offset)?;
    ClusterId::new(n).ok_or_else(|| {
        anyhow::anyhow!("Invalid ClusterId '{raw}' for field '{field}' at byte offset {offset}")
    })
}

pub(super) fn parse_seq_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<SeqId> {
    let stripped = raw.strip_prefix("seq_").unwrap_or(raw);
    let n = parse_u32(field, stripped, offset)?;
    SeqId::new(n).ok_or_else(|| {
        anyhow::anyhow!("Invalid SeqId '{raw}' for field '{field}' at byte offset {offset}")
    })
}

pub(super) fn parse_percentage(
    field: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<Percentage> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid integer percentage '{raw}' (expected 0..=100) for field '{field}' at byte offset {offset}"
        );
    }
    let n: u8 = raw.parse::<u8>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid integer percentage '{raw}' (expected 0..=100) for field '{field}' at byte offset {offset}"
        )
    })?;
    Percentage::new(n).ok_or_else(|| {
        anyhow::anyhow!(
            "Percentage '{raw}' out of range (0..=100) for field '{field}' at byte offset {offset}"
        )
    })
}

fn parse_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v: f32 = raw.parse::<f32>().map_err(|_| {
        anyhow::anyhow!("Invalid numeric value '{raw}' for field '{field}' at byte offset {offset}")
    })?;
    if !v.is_finite() {
        anyhow::bail!(
            "Non-finite numeric value '{raw}' for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

fn parse_f64(field: &str, raw: &str, offset: usize) -> anyhow::Result<f64> {
    let v: f64 = raw.parse::<f64>().map_err(|_| {
        anyhow::anyhow!("Invalid numeric value '{raw}' for field '{field}' at byte offset {offset}")
    })?;
    if !v.is_finite() {
        anyhow::bail!(
            "Non-finite numeric value '{raw}' for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

/// Parses and validates a finite `f32` literal strictly against the canonical
/// [`FloatDomainSpec`] on [`crate::dsl::ast::FieldCapabilities::float_domain`] (`INV-SPOT-1`).
pub(super) fn parse_field_f32(
    domain: FloatDomainSpec,
    field: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<f32> {
    if !matches!(
        domain,
        FloatDomainSpec::NotFloat | FloatDomainSpec::Unbounded
    ) && raw.starts_with('+')
    {
        anyhow::bail!(
            "Invalid unsigned value '{raw}' for field '{field}' at byte offset {offset} (leading '+' is not allowed)"
        );
    }
    match domain {
        FloatDomainSpec::NotFloat => anyhow::bail!(
            "Internal parser domain error: field '{field}' at byte offset {offset} does not accept floating-point literals"
        ),
        FloatDomainSpec::Unbounded => parse_f32(field, raw, offset),
        FloatDomainSpec::NonNegative => {
            let v = parse_f32(field, raw, offset)?;
            if !domain.contains(v) {
                anyhow::bail!(
                    "Value '{raw}' must be >= 0.0 for field '{field}' at byte offset {offset}"
                );
            }
            Ok(v)
        }
        FloatDomainSpec::Positive => {
            let v = parse_f32(field, raw, offset)?;
            if !domain.contains(v) {
                anyhow::bail!(
                    "Value '{raw}' must be > 0.0 for field '{field}' at byte offset {offset}"
                );
            }
            Ok(v)
        }
        FloatDomainSpec::UnitFraction => {
            let v = parse_f32(field, raw, offset)?;
            if !domain.contains(v) {
                anyhow::bail!(
                    "Fraction value '{raw}' out of bounds (expected 0.0..=1.0) for field '{field}' at byte offset {offset}"
                );
            }
            Ok(v)
        }
        FloatDomainSpec::Percentage => {
            let v = parse_f32(field, raw, offset)?;
            if !domain.contains(v) {
                anyhow::bail!(
                    "Percentage value '{raw}' out of bounds (expected 0.0..=100.0) for field '{field}' at byte offset {offset}"
                );
            }
            Ok(v)
        }
        FloatDomainSpec::ExperimentalBFactor => {
            let v = parse_f32(field, raw, offset)?;
            if !domain.contains(v) {
                anyhow::bail!(
                    "Experimental B-factor value '{raw}' out of bounds (expected 0.5..=127.5 Å²) for field '{field}' at byte offset {offset}"
                );
            }
            Ok(v)
        }
    }
}

pub(super) fn parse_conformations_f32(
    field: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<f32> {
    if !is_strict_unsigned_digits(raw) {
        anyhow::bail!(
            "Invalid conformation count '{raw}' for field '{field}' at byte offset {offset} (expected non-negative integer 0..=65535 without sign prefix)"
        );
    }
    let n = raw.parse::<u16>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid conformation count '{raw}' for field '{field}' at byte offset {offset} (expected non-negative integer 0..=65535)"
        )
    })?;
    Ok(f32::from(n))
}
