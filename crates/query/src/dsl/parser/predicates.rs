//! Predicate Productions & Scalar Value Parsers (`pvault_query::dsl::parser::predicates`).

use crate::prosite::PrositePattern;
use pvault_core::biophysics::{
    BiophysicsMetric, DEFAULT_TERMINAL_WINDOW_LEN, MAX_TERMINAL_WINDOW_LEN,
    MIN_TERMINAL_WINDOW_LEN, TerminalMetricKind, TerminusKind,
};
use pvault_core::types::{
    ClusterId, CofactorCode, LicenseKind, Percentage, PfamTier, SeqId, StructureSource,
    SubcellularLocation, TaxId,
};

use super::lexer::{SpannedToken, Token};
use super::{FilterScope, Parser};
use crate::dsl::ast::{
    ArchPattern, BoolPredicate, BoundKind, CanonicalFilterField, CompOp, ConformationFilter,
    ExactLiteral, FieldPredicate, FilterExpr, NumericPredicate, Polarized,
    PositiveNumericPredicate, PredicatePolarity, RangeBound, StringMatchPredicate,
    Structure3dMetric, TerminalWindowPredicate,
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
        Token::Quoted(s) => Some(s.as_ref()),
        _ => None,
    }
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
            Some(Token::Op(_)) => matches!(
                self.tokens.get(look + 1).map(|t| &t.tok),
                Some(Token::Number(_))
            ),
            Some(Token::Ident(s))
                if s.eq_ignore_ascii_case("IN") || s.eq_ignore_ascii_case("BETWEEN") =>
            {
                let after = self.tokens.get(look + 1).map(|t| &t.tok);
                match after {
                    Some(Token::Number(_)) => true,
                    Some(Token::LParen) => matches!(
                        self.tokens.get(look + 2).map(|t| &t.tok),
                        Some(Token::Number(_))
                    ),
                    _ => false,
                }
            }
            _ => false,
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
                    Token::Quoted(s) => parse_bool_literal(s.as_ref(), field_name, val_sp.offset)?,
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
            if matches!(
                self.peek(),
                Some(SpannedToken {
                    tok: Token::LParen,
                    ..
                })
            ) {
                return self.parse_numeric_in_set(field_name, in_off, polarity, &parse_val);
            }
            let lo_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected range start after 'IN' for '{field_name}' at byte offset {in_off}"
                )
            })?;
            return self.parse_dotdot_range(field_name, lo_sp, polarity, &parse_val);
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
            let raw_pat = self.next_string_arg("LIKE", field_name)?;
            let sp = classify_like_pattern(field_name, &raw_pat, polarity)?;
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
                "Expected Pfam tier value ('seed', 'rp15', or 'rp35') after '{}' for '{field_name}'",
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
            Token::Quoted(s) => {
                let trimmed = s.trim();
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

    pub(super) fn parse_terminal_biophysics_predicate(
        &mut self,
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
            let win_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected integer window length ({MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN}) inside '{field_name}(...)' at byte offset {lp_off}"
                )
            })?;
            let Some(win_str) = token_scalar_str(&win_sp.tok) else {
                anyhow::bail!(
                    "Expected integer window length ({MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN}) inside '{field_name}(...)' at byte offset {}, found {:?}",
                    win_sp.offset,
                    win_sp.tok
                );
            };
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
                }) => {}
                Some(other) => anyhow::bail!(
                    "Expected closing ')' after '{field_name}({w}' at byte offset {}, found {:?}",
                    other.offset,
                    other.tok
                ),
                None => anyhow::bail!(
                    "Unclosed '(' for '{field_name}({w}' starting at byte offset {lp_off}"
                ),
            }
            w
        } else {
            DEFAULT_TERMINAL_WINDOW_LEN
        };

        let polarized = self.parse_numeric_predicate(field_name, parse_f32)?;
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
        let Some(field) = CanonicalFilterField::parse_str(field_raw) else {
            return Err(super::unknown_field_error(field_raw, field_sp.offset));
        };
        self.validate_field_in_scope(field, field_raw, field_sp.offset)?;
        let term_win = self.parse_optional_abs_terminal_window(field, field_raw)?;
        let target = self.parse_abs_target_value(field_raw, abs_offset)?;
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
        let bounds_overflow = tol >= 0.0
            && (single_rounded_sum_f32(target, -tol).is_none()
                || single_rounded_sum_f32(target, tol).is_none());
        if bounds_overflow {
            anyhow::bail!(
                "Numeric overflow in 'ABS({field_raw} - {target}) {} {tol}' at byte offset {} (bounds exceed finite f32 range)",
                op.as_str(),
                tol_sp.offset
            );
        }
        build_abs_filter_expr(&AbsQuerySpec {
            field,
            field_raw,
            offset: field_sp.offset,
            target,
            tol,
            op,
            window_len: term_win,
            scope: self.scope,
        })
    }

    fn parse_optional_abs_terminal_window(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &str,
    ) -> anyhow::Result<u8> {
        let is_term = matches!(
            field,
            CanonicalFilterField::NTermGravy
                | CanonicalFilterField::CTermGravy
                | CanonicalFilterField::NTermCharge
                | CanonicalFilterField::CTermCharge
        );
        if !is_term
            || !matches!(
                self.peek(),
                Some(SpannedToken {
                    tok: Token::LParen,
                    ..
                })
            )
        {
            return Ok(DEFAULT_TERMINAL_WINDOW_LEN);
        }
        let lp_off = self.next().map_or(0, |t| t.offset);
        let win_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected window length inside '{field_raw}(...)' at byte offset {lp_off}"
            )
        })?;
        let (Token::Number(win_str) | Token::Ident(win_str)) = win_sp.tok else {
            anyhow::bail!(
                "Expected integer window length inside '{field_raw}(...)' at byte offset {}",
                win_sp.offset
            );
        };
        let w = win_str.parse::<u8>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid window length '{win_str}' for '{field_raw}' at byte offset {}",
                win_sp.offset
            )
        })?;
        if !(MIN_TERMINAL_WINDOW_LEN..=MAX_TERMINAL_WINDOW_LEN).contains(&w) {
            anyhow::bail!(
                "Terminal window length {w} out of range for '{field_raw}' at byte offset {} (expected {MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN})",
                win_sp.offset
            );
        }
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::RParen,
                ..
            })
        ) {
            anyhow::bail!("Expected ')' after '{field_raw}({w}' starting at byte offset {lp_off}");
        }
        Ok(w)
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

struct AbsQuerySpec<'a> {
    field: CanonicalFilterField,
    field_raw: &'a str,
    offset: usize,
    target: f64,
    tol: f64,
    op: CompOp,
    window_len: u8,
    scope: FilterScope,
}

#[derive(Copy, Clone, Debug, PartialEq)]
struct AbsFloatDomain {
    lo: Option<RangeBound<f32>>,
    hi: Option<RangeBound<f32>>,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OuterArmVerdict {
    Empty = 0,
    Bounded = 1,
    Tautology = 2,
}

impl AbsFloatDomain {
    const UNBOUNDED: Self = Self { lo: None, hi: None };

    #[inline]
    const fn closed(lo: f32, hi: f32) -> Self {
        Self {
            lo: Some(RangeBound::included(lo)),
            hi: Some(RangeBound::included(hi)),
        }
    }

    #[inline]
    const fn closed_lo(lo: f32) -> Self {
        Self {
            lo: Some(RangeBound::included(lo)),
            hi: None,
        }
    }

    #[inline]
    const fn open_lo(lo: f32) -> Self {
        Self {
            lo: Some(RangeBound::excluded(lo)),
            hi: None,
        }
    }

    #[inline]
    fn contains(self, v: f32) -> bool {
        let lo_ok = match self.lo {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v >= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v > value,
        };
        let hi_ok = match self.hi {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v <= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v < value,
        };
        lo_ok && hi_ok
    }

    #[inline]
    fn intersect_lo(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dlo) = self.lo else {
            return bound;
        };
        if bound.value < dlo.value {
            dlo
        } else if bound.value.total_cmp(&dlo.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dlo.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dlo.value,
                kind,
            }
        } else {
            bound
        }
    }

    #[inline]
    fn intersect_hi(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dhi) = self.hi else {
            return bound;
        };
        if bound.value > dhi.value {
            dhi
        } else if bound.value.total_cmp(&dhi.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dhi.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dhi.value,
                kind,
            }
        } else {
            bound
        }
    }

    /// Classifies an outer left comparison (`x < lo` if `strict`, else `x <= lo`) against both
    /// domain bounds (`INV-SPOT-1`).
    #[inline]
    fn classify_left_arm(self, lo: f32, strict: bool) -> OuterArmVerdict {
        if let Some(dlo) = self.lo
            && (lo < dlo.value
                || (lo.total_cmp(&dlo.value).is_eq()
                    && (strict || dlo.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Empty;
        }
        if let Some(dhi) = self.hi
            && (lo > dhi.value
                || (lo.total_cmp(&dhi.value).is_eq()
                    && (!strict || dhi.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Tautology;
        }
        OuterArmVerdict::Bounded
    }

    /// Classifies an outer right comparison (`x > hi` if `strict`, else `x >= hi`) against both
    /// domain bounds (`INV-SPOT-1`).
    #[inline]
    fn classify_right_arm(self, hi: f32, strict: bool) -> OuterArmVerdict {
        if let Some(dhi) = self.hi
            && (hi > dhi.value
                || (hi.total_cmp(&dhi.value).is_eq()
                    && (strict || dhi.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Empty;
        }
        if let Some(dlo) = self.lo
            && (hi < dlo.value
                || (hi.total_cmp(&dlo.value).is_eq()
                    && (!strict || dlo.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Tautology;
        }
        OuterArmVerdict::Bounded
    }
}

fn abs_float_domain(field: CanonicalFilterField) -> AbsFloatDomain {
    use CanonicalFilterField as F;
    match field {
        F::Plddt
        | F::MinPlddt
        | F::HelixPct
        | F::SheetPct
        | F::CoilPct
        | F::CysPct
        | F::AromaticPct
        | F::ProPct
        | F::ConservedPct => AbsFloatDomain::closed(0.0, 100.0),
        F::Fcr => AbsFloatDomain::closed(0.0, 1.0),
        F::BFactor | F::MaxBFactor => AbsFloatDomain::closed(0.5, 127.5),
        F::Resolution => AbsFloatDomain::open_lo(0.0),
        F::HingeResidues | F::HingeRmsd => AbsFloatDomain::closed_lo(0.0),
        _ => AbsFloatDomain::UNBOUNDED,
    }
}

fn abs_biophysics_1d_spec(field: CanonicalFilterField) -> Option<BiophysicsMetric> {
    use BiophysicsMetric as Bm;
    use CanonicalFilterField as F;
    Some(match field {
        F::Pi => Bm::IsoelectricPoint,
        F::Charge => Bm::NetChargePh74,
        F::Gravy => Bm::Gravy,
        F::Cys => Bm::CysCount,
        F::CysPct => Bm::CysPct,
        F::AromaticPct => Bm::AromaticPct,
        F::TrpTyr => Bm::TrpTyrCount,
        F::SeqEntropy => Bm::ShannonEntropyBits,
        F::Mw => Bm::MolecularWeightDa,
        F::AliphaticIndex => Bm::AliphaticIndex,
        F::Pro => Bm::ProCount,
        F::ProPct => Bm::ProPct,
        F::A280 => Bm::Uv280Extinction,
        F::Fcr => Bm::FractionChargedResidues,
        F::MaxHydro19 => Bm::MaxHydropathyWindow19,
        _ => return None,
    })
}

fn abs_structure_3d_spec(field: CanonicalFilterField) -> Option<Structure3dMetric> {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    Some(match field {
        F::Plddt => Sm::Plddt,
        F::MinPlddt => Sm::MinPlddt,
        F::BFactor => Sm::BFactor,
        F::MaxBFactor => Sm::MaxBFactor,
        F::Resolution => Sm::Resolution,
        F::HelixPct => Sm::HelixPct,
        F::SheetPct => Sm::SheetPct,
        F::CoilPct => Sm::CoilPct,
        F::HingeResidues => Sm::HingeResidues,
        F::HingeRmsd => Sm::HingeRmsd,
        _ => return None,
    })
}

/// Returns the scope-, modality-, DSSP-, and orphan-preserving tautology expression for `field`
/// (`INV-DSL-POSITIVE-ATOMIC-1`, `INV-P3D-HINGE-NULL-PARITY-7`, `INV-P3D-PROTEIN-AUTHORITY-6`).
fn abs_tautology_expr(field: CanonicalFilterField, scope: FilterScope) -> FilterExpr {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    match field {
        F::Plddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Plddt,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::MinPlddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MinPlddt,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::BFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::BFactor,
            pred: NumericPredicate::between(0.5, 127.5, PredicatePolarity::Positive),
        }),
        F::MaxBFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MaxBFactor,
            pred: NumericPredicate::between(0.5, 127.5, PredicatePolarity::Positive),
        }),
        F::Resolution => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Resolution,
            pred: NumericPredicate::compare(CompOp::Ge, 0.01),
        }),
        F::HingeResidues | F::HingeRmsd => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Conformations,
            pred: NumericPredicate::compare(CompOp::Ge, 2.0),
        }),
        F::HelixPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::HelixPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::SheetPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::SheetPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::CoilPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::CoilPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::Conformations => {
            if scope == FilterScope::Chain {
                FilterExpr::All
            } else {
                FilterExpr::Pred(FieldPredicate::Has3d(Polarized::positive(
                    ConformationFilter::With3dEnsemble,
                )))
            }
        }
        F::ConservedPct => FilterExpr::Pred(FieldPredicate::ConservedPct(
            NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        )),
        F::NTermGravy | F::NTermCharge => {
            FilterExpr::Pred(FieldPredicate::HasIntactNTerm(BoolPredicate::eq(true)))
        }
        F::CTermGravy | F::CTermCharge => {
            FilterExpr::Pred(FieldPredicate::HasIntactCTerm(BoolPredicate::eq(true)))
        }
        F::Pe => FilterExpr::Pred(FieldPredicate::Pe(NumericPredicate::between(
            0,
            5,
            PredicatePolarity::Positive,
        ))),
        _ => {
            if scope == FilterScope::Protein {
                // Full-length 1D fields are NULL on DomainSlice-only chains: emit a positive
                // full-length presence predicate preserved by `OptimizerUniverseScope::ProteinScope`.
                FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::compare(
                    CompOp::Ge,
                    0,
                )))
            } else {
                FilterExpr::All
            }
        }
    }
}

/// Error-free Knuth `TwoSum` (`s + err == a + b` exact in real arithmetic for all finite `f64`).
#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline]
fn normalize_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Computes the exact single-rounded nearest-even `f32` of the real sum `a + b` using Knuth
/// `TwoSum` to eliminate `f64 -> f32` double-rounding at exact `f32` midpoints, returning `None`
/// if the rounded value overflows finite `f32` (`INV-DSL-F32-EXACT-ORDER-4`).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "explicitly testing and returning None if the f64 sum overflows finite f32 range"
)]
fn single_rounded_sum_f32(a: f64, b: f64) -> Option<f32> {
    let (s, err) = two_sum_f64(a, b);
    if !s.is_finite() {
        return None;
    }
    let f = s as f32;
    if !f.is_finite() {
        return None;
    }
    let rounded = if err == 0.0 {
        f
    } else {
        let adj = if err > 0.0 {
            f.next_up()
        } else {
            f.next_down()
        };
        if adj.is_finite()
            && (f64::from(f) - s)
                .abs()
                .total_cmp(&(f64::from(adj) - s).abs())
                .is_eq()
        {
            adj
        } else {
            f
        }
    };
    rounded.is_finite().then(|| normalize_zero_f32(rounded))
}

/// Lowers `ABS(<f32_field> - c) <op> d` using `f64`-parsed single-rounded nearest-`f32` endpoints
/// intersected with the field's physical/parser domain (`INV-DSL-F32-EXACT-ORDER-4`,
/// `INV-DSL-POSITIVE-ATOMIC-1`).
fn lower_abs_float_expr<W>(spec: &AbsQuerySpec<'_>, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let domain = abs_float_domain(spec.field);
    let taut = || abs_tautology_expr(spec.field, spec.scope);
    let c = spec.target;
    let d = spec.tol;
    if d < 0.0 {
        return match spec.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt => taut(),
            CompOp::Ne => FilterExpr::All,
        };
    }

    let (lo, hi) = if d == 0.0 {
        let c32 = single_rounded_sum_f32(c, 0.0).unwrap_or(0.0);
        (c32, c32)
    } else {
        let lo = single_rounded_sum_f32(c, -d).unwrap_or(f32::MIN);
        let hi = single_rounded_sum_f32(c, d).unwrap_or(f32::MAX);
        (lo, hi)
    };

    match spec.op {
        CompOp::Le | CompOp::Lt => {
            lower_abs_float_inner(lo, hi, matches!(spec.op, CompOp::Lt), domain, taut, wrap)
        }
        CompOp::Ge | CompOp::Gt => {
            if d == 0.0 && spec.op == CompOp::Ge {
                return taut();
            }
            lower_abs_float_outer(lo, hi, matches!(spec.op, CompOp::Gt), domain, taut, wrap)
        }
        CompOp::Eq => lower_abs_float_eq(lo, hi, domain, wrap),
        CompOp::Ne => match lower_abs_float_eq(lo, hi, domain, wrap) {
            FilterExpr::Empty => FilterExpr::All,
            eq_expr => FilterExpr::Not(Box::new(eq_expr)),
        },
    }
}

fn lower_abs_float_inner<Taut, W>(
    lo: f32,
    hi: f32,
    strict: bool,
    domain: AbsFloatDomain,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if strict && lo >= hi {
        return FilterExpr::Empty;
    }
    let raw_lo = if strict {
        RangeBound::excluded(lo)
    } else {
        RangeBound::included(lo)
    };
    let raw_hi = if strict {
        RangeBound::excluded(hi)
    } else {
        RangeBound::included(hi)
    };
    let eff_lo = domain.intersect_lo(raw_lo);
    let eff_hi = domain.intersect_hi(raw_hi);

    if eff_lo.value > eff_hi.value
        || (eff_lo.value.total_cmp(&eff_hi.value).is_eq()
            && (eff_lo.kind == BoundKind::Excluded || eff_hi.kind == BoundKind::Excluded))
    {
        return FilterExpr::Empty;
    }

    if domain.lo == Some(eff_lo) && domain.hi == Some(eff_hi) {
        return taut();
    }

    if domain.lo.is_some_and(|dlo| {
        dlo.kind == BoundKind::Excluded
            && eff_lo.value.total_cmp(&dlo.value).is_eq()
            && eff_lo.kind == dlo.kind
    }) {
        let hi_op = if eff_hi.kind == BoundKind::Excluded {
            CompOp::Lt
        } else {
            CompOp::Le
        };
        return FilterExpr::Pred(wrap(NumericPredicate::compare(hi_op, eff_hi.value)));
    }

    if eff_lo.value.total_cmp(&eff_hi.value).is_eq() {
        return FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, eff_lo.value)));
    }

    FilterExpr::Pred(wrap(NumericPredicate::interval(
        eff_lo,
        eff_hi,
        PredicatePolarity::Positive,
    )))
}

fn lower_abs_float_outer<Taut, W>(
    lo: f32,
    hi: f32,
    strict: bool,
    domain: AbsFloatDomain,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let left_v = domain.classify_left_arm(lo, strict);
    let right_v = domain.classify_right_arm(hi, strict);
    if left_v == OuterArmVerdict::Tautology
        || right_v == OuterArmVerdict::Tautology
        || (!strict
            && lo >= hi
            && left_v == OuterArmVerdict::Bounded
            && right_v == OuterArmVerdict::Bounded)
    {
        return taut();
    }
    let left_op = if strict { CompOp::Lt } else { CompOp::Le };
    let right_op = if strict { CompOp::Gt } else { CompOp::Ge };
    match (left_v, right_v) {
        (OuterArmVerdict::Empty, OuterArmVerdict::Empty) => FilterExpr::Empty,
        (OuterArmVerdict::Bounded, OuterArmVerdict::Empty) => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(left_op, lo)))
        }
        (OuterArmVerdict::Empty, OuterArmVerdict::Bounded) => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(right_op, hi)))
        }
        (OuterArmVerdict::Bounded, OuterArmVerdict::Bounded) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(left_op, lo))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(right_op, hi))),
        ]),
        _ => taut(),
    }
}

fn lower_abs_float_eq<W>(lo: f32, hi: f32, domain: AbsFloatDomain, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let lo_ok = domain.contains(lo);
    let hi_ok = domain.contains(hi);
    match (lo_ok, hi_ok) {
        (false, false) => FilterExpr::Empty,
        (true, false) => FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo))),
        (false, true) => FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, hi))),
        (true, true) if lo == hi => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo)))
        }
        (true, true) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, hi))),
        ]),
    }
}

fn build_abs_filter_expr(spec: &AbsQuerySpec<'_>) -> anyhow::Result<FilterExpr> {
    use CanonicalFilterField as F;
    use TerminalMetricKind as Tmk;
    use TerminusKind as Tk;

    if let Some(metric) = abs_biophysics_1d_spec(spec.field) {
        return Ok(lower_abs_float_expr(spec, |pred| {
            FieldPredicate::Biophysics1d { metric, pred }
        }));
    }
    if let Some(metric) = abs_structure_3d_spec(spec.field) {
        return Ok(lower_abs_float_expr(spec, |pred| {
            FieldPredicate::Structure3d { metric, pred }
        }));
    }
    let win = spec.window_len;
    match spec.field {
        F::ConservedPct => Ok(lower_abs_float_expr(spec, FieldPredicate::ConservedPct)),
        F::NTermGravy => Ok(lower_abs_float_expr(spec, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::NTerm,
                Tmk::Gravy,
                win,
                polarized,
            ))
        })),
        F::CTermGravy => Ok(lower_abs_float_expr(spec, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::CTerm,
                Tmk::Gravy,
                win,
                polarized,
            ))
        })),
        F::NTermCharge => Ok(lower_abs_float_expr(spec, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::NTerm,
                Tmk::NetChargePh74,
                win,
                polarized,
            ))
        })),
        F::CTermCharge => Ok(lower_abs_float_expr(spec, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::CTerm,
                Tmk::NetChargePh74,
                win,
                polarized,
            ))
        })),
        _ => build_abs_integer_filter_expr(spec),
    }
}

#[inline]
fn f64_to_i64_saturating(v: f64) -> i64 {
    if v <= -9_000_000_000_000_000.0 {
        i64::MIN / 2
    } else if v >= 9_000_000_000_000_000.0 {
        i64::MAX / 2
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "v is bounded to [-9e15, 9e15], exact integer range inside i64"
        )]
        {
            v as i64
        }
    }
}

#[inline]
fn exact_int_in_domain(v: f64, dom_lo: i64, dom_hi: i64) -> Option<u32> {
    if v.fract() != 0.0 || v < 0.0 || v > f64::from(u32::MAX) {
        return None;
    }
    let k = f64_to_i64_saturating(v);
    if (dom_lo..=dom_hi).contains(&k) {
        u32::try_from(k).ok()
    } else {
        None
    }
}

#[inline]
fn two_sum_floor_i64(a: f64, b: f64) -> i64 {
    let (s, err) = two_sum_f64(a, b);
    let mut k = f64_to_i64_saturating(s.floor());
    if s.fract() == 0.0 && err < 0.0 {
        k = k.saturating_sub(1);
    }
    k
}

#[inline]
fn two_sum_ceil_i64(a: f64, b: f64) -> i64 {
    let (s, err) = two_sum_f64(a, b);
    let mut k = f64_to_i64_saturating(s.ceil());
    if s.fract() == 0.0 && err > 0.0 {
        k = k.saturating_add(1);
    }
    k
}

#[inline]
fn two_sum_exact_int_in_domain(a: f64, b: f64, dom_lo: i64, dom_hi: i64) -> Option<u32> {
    let (s, err) = two_sum_f64(a, b);
    if err != 0.0 {
        return None;
    }
    exact_int_in_domain(s, dom_lo, dom_hi)
}

struct AbsIntBounds {
    c: f64,
    d: f64,
    dom_lo: i64,
    dom_hi: i64,
}

fn lower_abs_int_expr<W>(spec: &AbsQuerySpec<'_>, dom_lo: i64, dom_hi: i64, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let taut = || abs_tautology_expr(spec.field, spec.scope);
    let c = spec.target;
    let d = spec.tol;
    if d < 0.0 {
        return match spec.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt => taut(),
            CompOp::Ne => FilterExpr::All,
        };
    }
    let b = AbsIntBounds {
        c,
        d,
        dom_lo,
        dom_hi,
    };
    match spec.op {
        CompOp::Le | CompOp::Lt => lower_abs_int_inner(&b, spec.op, wrap),
        CompOp::Ge | CompOp::Gt => lower_abs_int_outer(&b, spec.op, taut, wrap),
        CompOp::Eq => lower_abs_int_eq(&b, wrap),
        CompOp::Ne => match lower_abs_int_eq(&b, wrap) {
            FilterExpr::Empty => FilterExpr::All,
            eq_expr => FilterExpr::Not(Box::new(eq_expr)),
        },
    }
}

fn lower_abs_int_inner<W>(b: &AbsIntBounds, op: CompOp, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let (k_lo, k_hi) = match op {
        CompOp::Le => (two_sum_ceil_i64(b.c, -b.d), two_sum_floor_i64(b.c, b.d)),
        CompOp::Lt => {
            if b.d == 0.0 {
                return FilterExpr::Empty;
            }
            (
                two_sum_floor_i64(b.c, -b.d).saturating_add(1),
                two_sum_ceil_i64(b.c, b.d).saturating_sub(1),
            )
        }
        _ => return FilterExpr::Empty,
    };
    if k_lo > k_hi || k_hi < b.dom_lo || k_lo > b.dom_hi {
        FilterExpr::Empty
    } else {
        FilterExpr::Pred(wrap(NumericPredicate::between(
            u32::try_from(k_lo.max(b.dom_lo)).unwrap_or(0),
            u32::try_from(k_hi.min(b.dom_hi)).unwrap_or(u32::MAX),
            PredicatePolarity::Positive,
        )))
    }
}

/// Lowers integer `ABS(k - c) >= d` and `ABS(k - c) > d` strictly into positive order comparisons
/// (never emitting `PredicatePolarity::Negated`, `INV-DSL-F32-EXACT-ORDER-4`).
fn lower_abs_int_outer<Taut, W>(b: &AbsIntBounds, op: CompOp, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let (left, right) = match op {
        CompOp::Ge => {
            if b.d == 0.0 {
                return taut();
            }
            (two_sum_floor_i64(b.c, -b.d), two_sum_ceil_i64(b.c, b.d))
        }
        CompOp::Gt => (
            two_sum_ceil_i64(b.c, -b.d).saturating_sub(1),
            two_sum_floor_i64(b.c, b.d).saturating_add(1),
        ),
        _ => return taut(),
    };
    if left.saturating_add(1) >= right || left >= b.dom_hi || right <= b.dom_lo {
        return taut();
    }
    let left_ok = left >= b.dom_lo;
    let right_ok = right <= b.dom_hi;
    match (left_ok, right_ok) {
        (false, false) => FilterExpr::Empty,
        (true, false) => FilterExpr::Pred(wrap(NumericPredicate::compare(
            CompOp::Le,
            u32::try_from(left).unwrap_or(u32::MAX),
        ))),
        (false, true) => FilterExpr::Pred(wrap(NumericPredicate::compare(
            CompOp::Ge,
            u32::try_from(right).unwrap_or(0),
        ))),
        (true, true) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(
                CompOp::Le,
                u32::try_from(left).unwrap_or(u32::MAX),
            ))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(
                CompOp::Ge,
                u32::try_from(right).unwrap_or(0),
            ))),
        ]),
    }
}

fn lower_abs_int_eq<W>(b: &AbsIntBounds, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return match exact_int_in_domain(b.c, b.dom_lo, b.dom_hi) {
            Some(k) => FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k))),
            None => FilterExpr::Empty,
        };
    }
    match (
        two_sum_exact_int_in_domain(b.c, -b.d, b.dom_lo, b.dom_hi),
        two_sum_exact_int_in_domain(b.c, b.d, b.dom_lo, b.dom_hi),
    ) {
        (None, None) => FilterExpr::Empty,
        (Some(k), None) | (None, Some(k)) => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k)))
        }
        (Some(k1), Some(k2)) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k1))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k2))),
        ]),
    }
}

fn map_u32_pred<T, F>(pred: NumericPredicate<u32>, f: F) -> NumericPredicate<T>
where
    T: Copy,
    F: Fn(u32) -> T,
{
    let inner = match pred.pred {
        PositiveNumericPredicate::Compare { op, val } => {
            PositiveNumericPredicate::Compare { op, val: f(val) }
        }
        PositiveNumericPredicate::Interval { lo, hi } => PositiveNumericPredicate::Interval {
            lo: RangeBound {
                value: f(lo.value),
                kind: lo.kind,
            },
            hi: RangeBound {
                value: f(hi.value),
                kind: hi.kind,
            },
        },
        PositiveNumericPredicate::InSet { values } => PositiveNumericPredicate::InSet {
            values: values.into_iter().map(f).collect(),
        },
    };
    NumericPredicate::new(inner, pred.polarity)
}

fn build_abs_integer_filter_expr(spec: &AbsQuerySpec<'_>) -> anyhow::Result<FilterExpr> {
    use CanonicalFilterField as F;

    let to_u16 = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
    let to_u8 = |v: u32| u8::try_from(v).unwrap_or(u8::MAX);
    let to_pct = |v: u32| {
        Percentage::new(u8::try_from(v).unwrap_or(100).min(100)).unwrap_or(Percentage::FULL)
    };

    let expr = match spec.field {
        F::Len => lower_abs_int_expr(spec, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::SeqLen(map_u32_pred(p, to_u16))
        }),
        F::CentroidLen => lower_abs_int_expr(spec, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::CentroidLen(map_u32_pred(p, to_u16))
        }),
        F::LongestIdr => lower_abs_int_expr(spec, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::LongestIdr(map_u32_pred(p, to_u16))
        }),
        F::ClusterSize => {
            lower_abs_int_expr(spec, 0, i64::from(u32::MAX), FieldPredicate::ClusterSize)
        }
        F::ChainCount => {
            lower_abs_int_expr(spec, 0, i64::from(u32::MAX), FieldPredicate::ChainCount)
        }
        F::TmHelices => lower_abs_int_expr(spec, 0, i64::from(u8::MAX), |p| {
            FieldPredicate::TmHelices(map_u32_pred(p, to_u8))
        }),
        F::CoiledCoils => lower_abs_int_expr(spec, 0, i64::from(u8::MAX), |p| {
            FieldPredicate::CoiledCoils(map_u32_pred(p, to_u8))
        }),
        F::Pe => lower_abs_int_expr(spec, 0, 5, |p| {
            FieldPredicate::Pe(map_u32_pred(p, |v| u8::try_from(v).unwrap_or(5).min(5)))
        }),
        F::PctId => lower_abs_int_expr(spec, 0, 100, |p| {
            FieldPredicate::PctId(map_u32_pred(p, to_pct))
        }),
        F::Cov => lower_abs_int_expr(spec, 0, 100, |p| {
            FieldPredicate::Cov(map_u32_pred(p, to_pct))
        }),
        F::Conformations => lower_abs_int_expr(spec, 1, i64::from(u16::MAX), |p| {
            FieldPredicate::Structure3d {
                metric: Structure3dMetric::Conformations,
                pred: map_u32_pred(p, |v| f32::from(to_u16(v))),
            }
        }),
        _ => anyhow::bail!(
            "Field '{}' at byte offset {} does not support numeric ABS(<field> - <target>) window predicates",
            spec.field_raw,
            spec.offset
        ),
    };
    Ok(expr)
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
    if matches!(sp.tok, Token::Number(_)) || trimmed.parse::<i64>().is_ok() {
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
    let Some(s) = token_scalar_str(&sp.tok) else {
        anyhow::bail!(
            "Expected string or identifier value for field '{field_name}' at byte offset {}, found {:?}",
            sp.offset,
            sp.tok
        );
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "Empty string literal for field '{field_name}' at byte offset {}",
            sp.offset
        );
    }
    Ok(trimmed.to_owned())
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
        "pdb" | "pdb100" | "wwpdb" => Ok(vec![StructureSource::WwPdb]),
        "afdb_swissprot" | "swissprot" | "afdb-swissprot" => {
            Ok(vec![StructureSource::AfdbSwissProt])
        }
        "afdb_proteome" | "proteome" | "afdb_ecoli" | "ecoli" | "afdb-proteome" => {
            Ok(vec![StructureSource::AfdbProteome])
        }
        "scope40" | "scope" | "scop" => Ok(vec![StructureSource::Scope40]),
        "esmatlas" | "esmfold" | "esm" => Ok(vec![StructureSource::EsmFold]),
        "boltz" | "boltz2" | "openfold" | "boltz_openfold" => {
            Ok(vec![StructureSource::BoltzOpenFold])
        }
        "af3" | "alphafold3" | "alphafold_3" => Ok(vec![StructureSource::AlphaFold3]),
        "custom" => Ok(vec![StructureSource::Custom]),
        // Umbrella sets:
        "experimental" | "xray" | "cryoem" | "nmr" => {
            Ok(vec![StructureSource::WwPdb, StructureSource::Scope40])
        }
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
            "Unknown structure source '{raw}' at byte offset {offset} (expected 'pdb100'/'pdb', 'afdb_swissprot', 'afdb_proteome', 'scope40', 'esmfold'/'esmatlas', 'boltz', 'alphafold3'/'af3', 'custom', or umbrella 'experimental'/'afdb'/'predicted')"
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
            "Unknown Pfam tier '{raw}' at byte offset {offset} (expected 'seed', 'rp15', or 'rp35')"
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
    raw.parse::<u32>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid unsigned integer '{raw}' for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_u16(field: &str, raw: &str, offset: usize) -> anyhow::Result<u16> {
    raw.parse::<u16>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid 16-bit integer '{raw}' (0..=65535) for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_u8(field: &str, raw: &str, offset: usize) -> anyhow::Result<u8> {
    raw.parse::<u8>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid 8-bit integer '{raw}' (0..=255) for field '{field}' at byte offset {offset}"
        )
    })
}

pub(super) fn parse_pe_u8(field: &str, raw: &str, offset: usize) -> anyhow::Result<u8> {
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

pub(super) fn parse_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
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

pub(super) fn parse_pct_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if !(0.0..=100.0).contains(&v) {
        anyhow::bail!(
            "Percentage value '{raw}' out of bounds (expected 0.0..=100.0) for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

pub(super) fn parse_bfactor_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if !(0.5..=127.5).contains(&v) {
        anyhow::bail!(
            "Experimental B-factor value '{raw}' out of bounds (expected 0.5..=127.5 Å²) for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

pub(super) fn parse_positive_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if v <= 0.0 {
        anyhow::bail!("Value '{raw}' must be > 0.0 for field '{field}' at byte offset {offset}");
    }
    Ok(v)
}

pub(super) fn parse_non_negative_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if v < 0.0 {
        anyhow::bail!("Value '{raw}' must be >= 0.0 for field '{field}' at byte offset {offset}");
    }
    Ok(v)
}

pub(super) fn parse_unit_fraction_f32(
    field: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if !(0.0..=1.0).contains(&v) {
        anyhow::bail!(
            "Fraction value '{raw}' out of bounds (expected 0.0..=1.0) for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

pub(super) fn parse_conformations_f32(
    field: &str,
    raw: &str,
    offset: usize,
) -> anyhow::Result<f32> {
    let n = raw.parse::<u16>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid conformation count '{raw}' for field '{field}' at byte offset {offset} (expected non-negative integer 0..=65535)"
        )
    })?;
    Ok(f32::from(n))
}
