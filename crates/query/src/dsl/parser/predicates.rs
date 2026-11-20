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
    ArchPattern, CanonicalFilterField, CompOp, ConformationFilter, FieldPredicate, FilterExpr,
    NumericPredicate, PredicatePolarity, StringMatchPredicate, Structure3dMetric,
    TerminalWindowPredicate,
};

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

    pub(super) fn parse_bool_predicate(&mut self, field_name: &str) -> anyhow::Result<bool> {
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
                    raw_bool
                } else {
                    !raw_bool
                })
            }
            Some(SpannedToken {
                tok: Token::Op(other_op),
                offset,
            }) => anyhow::bail!(
                "Boolean field '{field_name}' only supports '=' or '!=' (found '{}' at byte offset {offset})",
                other_op.as_str()
            ),
            // Bare boolean shorthand: `has_3d` -> `has_3d = true`
            _ => Ok(true),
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
        Ok(NumericPredicate::Between { min, max, polarity })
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
        Ok(NumericPredicate::InSet { values, polarity })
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
        Ok(NumericPredicate::Between { min, max, polarity })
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
        let Some(val_str) = token_scalar_str(&val_sp.tok) else {
            anyhow::bail!(
                "Expected numeric value for field '{field_name}' at byte offset {}, found {:?}",
                val_sp.offset,
                val_sp.tok
            );
        };
        let val = parse_val(field_name, val_str, val_sp.offset)?;
        Ok(NumericPredicate::Compare { op, val })
    }

    fn parse_string_in_set(
        &mut self,
        field_name: &str,
        in_off: usize,
        polarity: PredicatePolarity,
    ) -> anyhow::Result<StringMatchPredicate> {
        let mut values = Vec::new();
        self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
            values.push(extract_string_token(fname, item_sp)?);
            Ok(())
        })?;
        Ok(StringMatchPredicate::InSet { values, polarity })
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
        W: FnOnce(StringMatchPredicate) -> FieldPredicate,
    {
        let polarity = if self.consume_ident_eq("NOT").is_some() {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let sp = self.parse_string_in_set(field_name, in_off, polarity)?;
            return Ok(FilterExpr::Pred(wrap(sp)));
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
                    let sp = self.parse_string_in_set(field_name, op_sp.offset, pol)?;
                    return Ok(FilterExpr::Pred(wrap(sp)));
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
            let mut locations = Vec::new();
            self.parse_comma_separated_in_list(field_name, op_sp.offset, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                let loc = parse_subcellular_location_str(&raw, item_sp.offset)?;
                if !locations.contains(&loc) {
                    locations.push(loc);
                }
                Ok(())
            })?;
            return Ok(FieldPredicate::Location {
                locations,
                polarity: pol,
            });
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

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected operator (=, !=, ~=, !~=, IN, CONTAINS, NOT) after domain architecture field '{field_name}'"
            )
        })?;

        let val_sp = match op_sp.tok {
            Token::Ident(kw) if kw.eq_ignore_ascii_case("CONTAINS") => {
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected domain architecture pattern after 'CONTAINS' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::TildeEq | Token::Op(CompOp::Eq) => self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected domain architecture pattern after operator for '{field_name}' at byte offset {}",
                    op_sp.offset
                )
            })?,
            Token::NotTildeEq | Token::Op(CompOp::Ne) => {
                if negated {
                    anyhow::bail!(
                        "Double negation ('NOT !=' / 'NOT !~=') is not allowed for field '{field_name}' at byte offset {}",
                        op_sp.offset
                    );
                }
                negated = true;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected domain architecture pattern after negated operator for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for domain architecture field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, CONTAINS, or NOT)",
                op_sp.tok,
                op_sp.offset
            ),
        };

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
        let mut negated = false;
        if self.consume_ident_eq("NOT").is_some() {
            negated = true;
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected operator (=, !=, ~=, !~=, CONTAINS, NOT) after motif field '{field_name}'"
            )
        })?;

        let val_sp = match op_sp.tok {
            Token::Ident(kw) if kw.eq_ignore_ascii_case("CONTAINS") => {
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected PROSITE pattern string after 'CONTAINS' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::TildeEq | Token::Op(CompOp::Eq) => self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected PROSITE pattern string after operator for '{field_name}' at byte offset {}",
                    op_sp.offset
                )
            })?,
            Token::NotTildeEq | Token::Op(CompOp::Ne) => {
                if negated {
                    anyhow::bail!(
                        "Double negation ('NOT !=' / 'NOT !~=') is not allowed for field '{field_name}' at byte offset {}",
                        op_sp.offset
                    );
                }
                negated = true;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected PROSITE pattern string after negated operator for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) | Token::Handle(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for motif field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, CONTAINS, or NOT)",
                op_sp.tok,
                op_sp.offset
            ),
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

        let polarity = if negated {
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

        let bounds = self.parse_numeric_predicate(field_name, parse_f32)?;
        Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate {
                terminus,
                metric,
                window_len,
                bounds,
            },
        ))
    }

    pub(super) fn parse_constellation_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut negated = false;
        if self.consume_ident_eq("NOT").is_some() {
            negated = true;
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected operator (=, !=, ~=, !~=, CONTAINS, NOT) after 3D constellation field '{field_name}'"
            )
        })?;

        let val_sp = match op_sp.tok {
            Token::Ident(kw) if kw.eq_ignore_ascii_case("CONTAINS") => {
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected 3D constellation string after 'CONTAINS' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::TildeEq | Token::Op(CompOp::Eq) => self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected 3D constellation string after operator for '{field_name}' at byte offset {}",
                    op_sp.offset
                )
            })?,
            Token::NotTildeEq | Token::Op(CompOp::Ne) => {
                if negated {
                    anyhow::bail!(
                        "Double negation ('NOT !=' / 'NOT !~=') is not allowed for field '{field_name}' at byte offset {}",
                        op_sp.offset
                    );
                }
                negated = true;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected 3D constellation string after negated operator for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for 3D constellation field '{field_name}' at byte offset {} (expected =, !=, ~=, !~=, CONTAINS, or NOT)",
                op_sp.tok,
                op_sp.offset
            ),
        };

        let raw = extract_string_token(field_name, val_sp)?;
        let polarity = if negated {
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
        let tol = parse_f32(field_raw, tol_str, tol_sp.offset)?;
        if tol >= 0.0 && (!(target - tol).is_finite() || !(target + tol).is_finite()) {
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
    ) -> anyhow::Result<f32> {
        let sign_or_num = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected '- <target>' after '{field_raw}' inside 'ABS(...)' starting at byte offset {abs_offset}"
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
                parse_f32(field_raw, s, num_sp.offset)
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
                Ok(-parse_f32(field_raw, s, num_sp.offset)?)
            }
            Token::Number(s) if s.starts_with('-') || s.starts_with('+') => {
                // `ABS(pI -7.4)` or `ABS(pI-7.4)` where `-7.4` was lexed as a signed number
                Ok(-parse_f32(field_raw, s, sign_or_num.offset)?)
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
    target: f32,
    tol: f32,
    op: CompOp,
    window_len: u8,
    scope: FilterScope,
}

fn abs_biophysics_1d_spec(field: CanonicalFilterField) -> Option<(BiophysicsMetric, f32, f32)> {
    use BiophysicsMetric as Bm;
    use CanonicalFilterField as F;
    Some(match field {
        F::Pi => (Bm::IsoelectricPoint, 0.0, 14.0),
        F::Charge => (Bm::NetChargePh74, f32::NEG_INFINITY, f32::INFINITY),
        F::Gravy => (Bm::Gravy, f32::NEG_INFINITY, f32::INFINITY),
        F::Cys => (Bm::CysCount, 0.0, f32::INFINITY),
        F::CysPct => (Bm::CysPct, 0.0, 100.0),
        F::AromaticPct => (Bm::AromaticPct, 0.0, 100.0),
        F::TrpTyr => (Bm::TrpTyrCount, 0.0, f32::INFINITY),
        F::SeqEntropy => (Bm::ShannonEntropyBits, 0.0, f32::INFINITY),
        F::Mw => (Bm::MolecularWeightDa, 0.0, f32::INFINITY),
        F::AliphaticIndex => (Bm::AliphaticIndex, 0.0, f32::INFINITY),
        F::Pro => (Bm::ProCount, 0.0, f32::INFINITY),
        F::ProPct => (Bm::ProPct, 0.0, 100.0),
        F::A280 => (Bm::Uv280Extinction, 0.0, f32::INFINITY),
        F::Fcr => (Bm::FractionChargedResidues, 0.0, 1.0),
        F::MaxHydro19 => (Bm::MaxHydropathyWindow19, f32::NEG_INFINITY, f32::INFINITY),
        _ => return None,
    })
}

fn abs_structure_3d_spec(field: CanonicalFilterField) -> Option<(Structure3dMetric, f32, f32)> {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    Some(match field {
        F::Plddt => (Sm::Plddt, 0.0, 100.0),
        F::MinPlddt => (Sm::MinPlddt, 0.0, 100.0),
        F::BFactor => (Sm::BFactor, 0.5, 127.5),
        F::MaxBFactor => (Sm::MaxBFactor, 0.5, 127.5),
        F::Resolution => (Sm::Resolution, 0.01, f32::INFINITY),
        F::Conformations => (Sm::Conformations, 0.0, f32::INFINITY),
        F::HelixPct => (Sm::HelixPct, 0.0, 100.0),
        F::SheetPct => (Sm::SheetPct, 0.0, 100.0),
        F::CoilPct => (Sm::CoilPct, 0.0, 100.0),
        F::HingeResidues => (Sm::HingeResidues, 0.0, f32::INFINITY),
        F::HingeRmsd => (Sm::HingeRmsd, 0.0, f32::INFINITY),
        _ => return None,
    })
}

/// Returns the scope- and modality-preserving tautology expression for `field` (`INV-DSL-ABS-EXACT-1`).
fn abs_tautology_expr(field: CanonicalFilterField, scope: FilterScope) -> FilterExpr {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    match field {
        F::Plddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Plddt,
            pred: NumericPredicate::Between {
                min: 0.0,
                max: 100.0,
                polarity: PredicatePolarity::Positive,
            },
        }),
        F::MinPlddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MinPlddt,
            pred: NumericPredicate::Between {
                min: 0.0,
                max: 100.0,
                polarity: PredicatePolarity::Positive,
            },
        }),
        F::BFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::BFactor,
            pred: NumericPredicate::Between {
                min: 0.5,
                max: 127.5,
                polarity: PredicatePolarity::Positive,
            },
        }),
        F::MaxBFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MaxBFactor,
            pred: NumericPredicate::Between {
                min: 0.5,
                max: 127.5,
                polarity: PredicatePolarity::Positive,
            },
        }),
        F::Resolution => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Resolution,
            pred: NumericPredicate::Compare {
                op: CompOp::Ge,
                val: 0.01,
            },
        }),
        F::Conformations
        | F::HelixPct
        | F::SheetPct
        | F::CoilPct
        | F::HingeResidues
        | F::HingeRmsd => {
            if scope == FilterScope::Chain {
                FilterExpr::All
            } else {
                FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
            }
        }
        F::NTermGravy | F::NTermCharge => FilterExpr::Pred(FieldPredicate::HasIntactNTerm(true)),
        F::CTermGravy | F::CTermCharge => FilterExpr::Pred(FieldPredicate::HasIntactCTerm(true)),
        F::Pe => FilterExpr::Pred(FieldPredicate::Pe(NumericPredicate::Between {
            min: 0,
            max: 5,
            polarity: PredicatePolarity::Positive,
        })),
        _ => FilterExpr::All,
    }
}

struct AbsFloatBounds {
    c: f32,
    d: f32,
    lo: f32,
    hi: f32,
    dom_lo: f32,
    dom_hi: f32,
}

fn lower_abs_float_expr<W>(spec: &AbsQuerySpec<'_>, dom_lo: f32, dom_hi: f32, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let taut = || abs_tautology_expr(spec.field, spec.scope);
    let c = spec.target;
    let d = spec.tol;
    if d < 0.0 {
        return match spec.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt | CompOp::Ne => taut(),
        };
    }
    let bounds = AbsFloatBounds {
        c,
        d,
        lo: c - d,
        hi: c + d,
        dom_lo,
        dom_hi,
    };
    match spec.op {
        CompOp::Le => {
            if bounds.hi < dom_lo || bounds.lo > dom_hi {
                FilterExpr::Empty
            } else {
                FilterExpr::Pred(wrap(NumericPredicate::Between {
                    min: bounds.lo.max(dom_lo),
                    max: bounds.hi.min(dom_hi),
                    polarity: PredicatePolarity::Positive,
                }))
            }
        }
        CompOp::Lt => lower_abs_float_lt(&bounds, taut, wrap),
        CompOp::Ge => lower_abs_float_ge(&bounds, taut, wrap),
        CompOp::Gt => lower_abs_float_gt(&bounds, taut, wrap),
        CompOp::Eq => lower_abs_float_eq(&bounds, wrap),
        CompOp::Ne => lower_abs_float_ne(&bounds, taut, wrap),
    }
}

fn lower_abs_float_gt<Taut, W>(b: &AbsFloatBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if b.hi < b.dom_lo || b.lo > b.dom_hi {
        taut()
    } else if b.lo <= b.dom_lo && b.hi >= b.dom_hi {
        FilterExpr::Empty
    } else if b.lo > b.dom_lo && b.hi >= b.dom_hi {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Lt,
            val: b.lo,
        }))
    } else if b.lo <= b.dom_lo && b.hi < b.dom_hi {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Gt,
            val: b.hi,
        }))
    } else {
        FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Lt,
                val: b.lo,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Gt,
                val: b.hi,
            })),
        ])
    }
}

fn lower_abs_float_lt<Taut, W>(b: &AbsFloatBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if b.d == 0.0 || b.hi <= b.dom_lo || b.lo >= b.dom_hi {
        FilterExpr::Empty
    } else if b.lo < b.dom_lo && b.hi > b.dom_hi {
        taut()
    } else if b.lo < b.dom_lo {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Lt,
            val: b.hi,
        }))
    } else if b.hi > b.dom_hi {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Gt,
            val: b.lo,
        }))
    } else {
        FilterExpr::And(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Gt,
                val: b.lo,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Lt,
                val: b.hi,
            })),
        ])
    }
}

fn lower_abs_float_ge<Taut, W>(b: &AbsFloatBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if b.d == 0.0 || b.lo >= b.dom_hi || b.hi <= b.dom_lo {
        taut()
    } else if b.lo < b.dom_lo && b.hi > b.dom_hi {
        FilterExpr::Empty
    } else if b.lo >= b.dom_lo && b.hi > b.dom_hi {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Le,
            val: b.lo,
        }))
    } else if b.lo < b.dom_lo && b.hi <= b.dom_hi {
        FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Ge,
            val: b.hi,
        }))
    } else {
        FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Le,
                val: b.lo,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ge,
                val: b.hi,
            })),
        ])
    }
}

fn lower_abs_float_eq<W>(b: &AbsFloatBounds, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return if (b.dom_lo..=b.dom_hi).contains(&b.c) {
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: b.c,
            }))
        } else {
            FilterExpr::Empty
        };
    }
    let lo_ok = (b.dom_lo..=b.dom_hi).contains(&b.lo);
    let hi_ok = (b.dom_lo..=b.dom_hi).contains(&b.hi);
    match (lo_ok, hi_ok) {
        (false, false) => FilterExpr::Empty,
        (true, false) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Eq,
            val: b.lo,
        })),
        (false, true) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Eq,
            val: b.hi,
        })),
        (true, true) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: b.lo,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: b.hi,
            })),
        ]),
    }
}

fn scope_with_taut(taut_expr: FilterExpr, mut preds: Vec<FilterExpr>) -> FilterExpr {
    if !matches!(taut_expr, FilterExpr::All) {
        preds.insert(0, taut_expr);
    }
    if preds.len() == 1 {
        preds.pop().unwrap_or(FilterExpr::All)
    } else {
        FilterExpr::And(preds)
    }
}

fn lower_abs_float_ne<Taut, W>(b: &AbsFloatBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let taut_expr = taut();
    if b.d == 0.0 {
        return if (b.dom_lo..=b.dom_hi).contains(&b.c) {
            scope_with_taut(
                taut_expr,
                vec![FilterExpr::Pred(wrap(NumericPredicate::Compare {
                    op: CompOp::Ne,
                    val: b.c,
                }))],
            )
        } else {
            taut_expr
        };
    }
    let lo_ok = (b.dom_lo..=b.dom_hi).contains(&b.lo);
    let hi_ok = (b.dom_lo..=b.dom_hi).contains(&b.hi);
    match (lo_ok, hi_ok) {
        (false, false) => taut_expr,
        (true, false) => scope_with_taut(
            taut_expr,
            vec![FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ne,
                val: b.lo,
            }))],
        ),
        (false, true) => scope_with_taut(
            taut_expr,
            vec![FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ne,
                val: b.hi,
            }))],
        ),
        (true, true) => scope_with_taut(
            taut_expr,
            vec![
                FilterExpr::Pred(wrap(NumericPredicate::Compare {
                    op: CompOp::Ne,
                    val: b.lo,
                })),
                FilterExpr::Pred(wrap(NumericPredicate::Compare {
                    op: CompOp::Ne,
                    val: b.hi,
                })),
            ],
        ),
    }
}

fn build_abs_filter_expr(spec: &AbsQuerySpec<'_>) -> anyhow::Result<FilterExpr> {
    use CanonicalFilterField as F;
    use TerminalMetricKind as Tmk;
    use TerminusKind as Tk;

    if let Some((metric, dom_lo, dom_hi)) = abs_biophysics_1d_spec(spec.field) {
        return Ok(lower_abs_float_expr(spec, dom_lo, dom_hi, |pred| {
            FieldPredicate::Biophysics1d { metric, pred }
        }));
    }
    if let Some((metric, dom_lo, dom_hi)) = abs_structure_3d_spec(spec.field) {
        return Ok(lower_abs_float_expr(spec, dom_lo, dom_hi, |pred| {
            FieldPredicate::Structure3d { metric, pred }
        }));
    }
    let win = spec.window_len;
    match spec.field {
        F::ConservedPct => Ok(lower_abs_float_expr(
            spec,
            0.0,
            100.0,
            FieldPredicate::ConservedPct,
        )),
        F::NTermGravy => Ok(lower_abs_float_expr(
            spec,
            f32::NEG_INFINITY,
            f32::INFINITY,
            |bounds| {
                FieldPredicate::TerminalBiophysics(TerminalWindowPredicate {
                    terminus: Tk::NTerm,
                    metric: Tmk::Gravy,
                    window_len: win,
                    bounds,
                })
            },
        )),
        F::CTermGravy => Ok(lower_abs_float_expr(
            spec,
            f32::NEG_INFINITY,
            f32::INFINITY,
            |bounds| {
                FieldPredicate::TerminalBiophysics(TerminalWindowPredicate {
                    terminus: Tk::CTerm,
                    metric: Tmk::Gravy,
                    window_len: win,
                    bounds,
                })
            },
        )),
        F::NTermCharge => Ok(lower_abs_float_expr(
            spec,
            f32::NEG_INFINITY,
            f32::INFINITY,
            |bounds| {
                FieldPredicate::TerminalBiophysics(TerminalWindowPredicate {
                    terminus: Tk::NTerm,
                    metric: Tmk::NetChargePh74,
                    window_len: win,
                    bounds,
                })
            },
        )),
        F::CTermCharge => Ok(lower_abs_float_expr(
            spec,
            f32::NEG_INFINITY,
            f32::INFINITY,
            |bounds| {
                FieldPredicate::TerminalBiophysics(TerminalWindowPredicate {
                    terminus: Tk::CTerm,
                    metric: Tmk::NetChargePh74,
                    window_len: win,
                    bounds,
                })
            },
        )),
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

struct AbsIntBounds {
    c: f64,
    d: f64,
    lo: f64,
    hi: f64,
    dom_lo: i64,
    dom_hi: i64,
}

fn lower_abs_int_expr<W>(spec: &AbsQuerySpec<'_>, dom_lo: i64, dom_hi: i64, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let taut = || abs_tautology_expr(spec.field, spec.scope);
    let c = f64::from(spec.target);
    let d = f64::from(spec.tol);
    if d < 0.0 {
        return match spec.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt | CompOp::Ne => taut(),
        };
    }
    let b = AbsIntBounds {
        c,
        d,
        lo: c - d,
        hi: c + d,
        dom_lo,
        dom_hi,
    };
    match spec.op {
        CompOp::Le | CompOp::Lt | CompOp::Gt => lower_abs_int_range(&b, spec.op, taut, wrap),
        CompOp::Ge => lower_abs_int_ge(&b, taut, wrap),
        CompOp::Eq => lower_abs_int_eq(&b, wrap),
        CompOp::Ne => lower_abs_int_ne(&b, taut, wrap),
    }
}

fn lower_abs_int_range<Taut, W>(b: &AbsIntBounds, op: CompOp, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    match op {
        CompOp::Le => {
            let k_lo = f64_to_i64_saturating(b.lo.ceil());
            let k_hi = f64_to_i64_saturating(b.hi.floor());
            if k_lo > k_hi || k_hi < b.dom_lo || k_lo > b.dom_hi {
                FilterExpr::Empty
            } else {
                FilterExpr::Pred(wrap(NumericPredicate::Between {
                    min: u32::try_from(k_lo.max(b.dom_lo)).unwrap_or(0),
                    max: u32::try_from(k_hi.min(b.dom_hi)).unwrap_or(u32::MAX),
                    polarity: PredicatePolarity::Positive,
                }))
            }
        }
        CompOp::Lt => {
            if b.d == 0.0 {
                return FilterExpr::Empty;
            }
            // Strict open interval (lo, hi): integers k satisfy floor(lo) + 1 <= k <= ceil(hi) - 1.
            let k_lo = f64_to_i64_saturating(b.lo.floor()).saturating_add(1);
            let k_hi = f64_to_i64_saturating(b.hi.ceil()).saturating_sub(1);
            if k_lo > k_hi || k_hi < b.dom_lo || k_lo > b.dom_hi {
                FilterExpr::Empty
            } else {
                FilterExpr::Pred(wrap(NumericPredicate::Between {
                    min: u32::try_from(k_lo.max(b.dom_lo)).unwrap_or(0),
                    max: u32::try_from(k_hi.min(b.dom_hi)).unwrap_or(u32::MAX),
                    polarity: PredicatePolarity::Positive,
                }))
            }
        }
        CompOp::Gt => {
            let f_lo = f64_to_i64_saturating(b.lo.ceil());
            let f_hi = f64_to_i64_saturating(b.hi.floor());
            if f_lo > f_hi || f_hi < b.dom_lo || f_lo > b.dom_hi {
                taut()
            } else if f_lo <= b.dom_lo && f_hi >= b.dom_hi {
                FilterExpr::Empty
            } else {
                FilterExpr::Pred(wrap(NumericPredicate::Between {
                    min: u32::try_from(f_lo.max(b.dom_lo)).unwrap_or(0),
                    max: u32::try_from(f_hi.min(b.dom_hi)).unwrap_or(u32::MAX),
                    polarity: PredicatePolarity::Negated,
                }))
            }
        }
        _ => taut(),
    }
}

fn lower_abs_int_ge<Taut, W>(b: &AbsIntBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return taut();
    }
    let left = f64_to_i64_saturating(b.lo.floor());
    let right = f64_to_i64_saturating(b.hi.ceil());
    if left.saturating_add(1) >= right || left >= b.dom_hi || right <= b.dom_lo {
        return taut();
    }
    let left_ok = left >= b.dom_lo;
    let right_ok = right <= b.dom_hi;
    match (left_ok, right_ok) {
        (false, false) => FilterExpr::Empty,
        (true, false) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Le,
            val: u32::try_from(left).unwrap_or(u32::MAX),
        })),
        (false, true) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Ge,
            val: u32::try_from(right).unwrap_or(0),
        })),
        (true, true) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Le,
                val: u32::try_from(left).unwrap_or(u32::MAX),
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ge,
                val: u32::try_from(right).unwrap_or(0),
            })),
        ]),
    }
}

fn lower_abs_int_eq<W>(b: &AbsIntBounds, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return match exact_int_in_domain(b.c, b.dom_lo, b.dom_hi) {
            Some(k) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: k,
            })),
            None => FilterExpr::Empty,
        };
    }
    match (
        exact_int_in_domain(b.lo, b.dom_lo, b.dom_hi),
        exact_int_in_domain(b.hi, b.dom_lo, b.dom_hi),
    ) {
        (None, None) => FilterExpr::Empty,
        (Some(k), None) | (None, Some(k)) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Eq,
            val: k,
        })),
        (Some(k1), Some(k2)) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: k1,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Eq,
                val: k2,
            })),
        ]),
    }
}

fn lower_abs_int_ne<Taut, W>(b: &AbsIntBounds, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return match exact_int_in_domain(b.c, b.dom_lo, b.dom_hi) {
            Some(k) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ne,
                val: k,
            })),
            None => taut(),
        };
    }
    match (
        exact_int_in_domain(b.lo, b.dom_lo, b.dom_hi),
        exact_int_in_domain(b.hi, b.dom_lo, b.dom_hi),
    ) {
        (None, None) => taut(),
        (Some(k), None) | (None, Some(k)) => FilterExpr::Pred(wrap(NumericPredicate::Compare {
            op: CompOp::Ne,
            val: k,
        })),
        (Some(k1), Some(k2)) => FilterExpr::And(vec![
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ne,
                val: k1,
            })),
            FilterExpr::Pred(wrap(NumericPredicate::Compare {
                op: CompOp::Ne,
                val: k2,
            })),
        ]),
    }
}

fn map_u32_pred<T, F>(pred: NumericPredicate<u32>, f: F) -> NumericPredicate<T>
where
    T: Copy,
    F: Fn(u32) -> T,
{
    match pred {
        NumericPredicate::Compare { op, val } => NumericPredicate::Compare { op, val: f(val) },
        NumericPredicate::Between { min, max, polarity } => NumericPredicate::Between {
            min: f(min),
            max: f(max),
            polarity,
        },
        NumericPredicate::InSet { values, polarity } => NumericPredicate::InSet {
            values: values.into_iter().map(f).collect(),
            polarity,
        },
    }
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

fn is_valid_trailing_ec_wildcard(raw: &str) -> bool {
    let trimmed = raw.trim();
    let clean = if trimmed.len() >= 3 && trimmed.as_bytes()[..2].eq_ignore_ascii_case(b"ec") {
        let rest = trimmed[2..].trim_start();
        rest.strip_prefix(':')
            .or_else(|| rest.strip_prefix('='))
            .unwrap_or(rest)
            .trim_start()
    } else {
        trimmed
    };
    let mut cur = clean;
    let mut stripped = false;
    while let Some(stem) = cur.strip_suffix(".*").or_else(|| cur.strip_suffix(".-")) {
        cur = stem;
        stripped = true;
    }
    stripped && !cur.is_empty() && !cur.contains('*') && !cur.contains('%')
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
            if is_valid_trailing_ec_wildcard(&s) {
                return Ok(StringMatchPredicate::Exact {
                    pattern: s,
                    polarity,
                });
            }
            anyhow::bail!(
                "Invalid EC wildcard '{s}' for field '{field_name}': only trailing '.*' / '.-' hierarchy wildcards (e.g. '2.*.*', '2.4.*') are supported"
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
