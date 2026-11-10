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

use super::Parser;
use super::lexer::{SpannedToken, Token};
use crate::dsl::ast::{
    ArchPattern, CanonicalFilterField, CompOp, FieldPredicate, NumericPredicate, PredicatePolarity,
    StringMatchPredicate, Structure3dMetric, TerminalWindowPredicate,
};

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
                self.next();
                let val_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected boolean value (true/false/1/0) for '{field_name}' after operator at byte offset {offset}"
                    )
                })?;
                let raw_bool = match val_sp.tok {
                    Token::Ident(s) | Token::Quoted(s) => {
                        if s.eq_ignore_ascii_case("true")
                            || s.eq_ignore_ascii_case("yes")
                            || s == "1"
                        {
                            true
                        } else if s.eq_ignore_ascii_case("false")
                            || s.eq_ignore_ascii_case("no")
                            || s == "0"
                        {
                            false
                        } else {
                            anyhow::bail!(
                                "Invalid boolean value '{s}' for '{field_name}' at byte offset {} (expected true or false)",
                                val_sp.offset
                            );
                        }
                    }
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
        lo_sp: SpannedToken<'a>,
        polarity: PredicatePolarity,
        parse_val: &F,
    ) -> anyhow::Result<NumericPredicate<T>>
    where
        T: PartialOrd + Copy,
        F: Fn(&str, &str, usize) -> anyhow::Result<T>,
    {
        let (Token::Number(lo_str) | Token::Ident(lo_str) | Token::Quoted(lo_str)) = lo_sp.tok
        else {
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
        let (Token::Number(hi_str) | Token::Ident(hi_str) | Token::Quoted(hi_str)) = hi_sp.tok
        else {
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
        F: FnMut(&str, SpannedToken<'a>) -> anyhow::Result<()>,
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
            let (Token::Number(val_str) | Token::Ident(val_str) | Token::Quoted(val_str)) =
                item_sp.tok
            else {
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
        let (Token::Number(lo_str) | Token::Ident(lo_str)) = lo_sp.tok else {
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
        let (Token::Number(hi_str) | Token::Ident(hi_str)) = hi_sp.tok else {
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
                self.peek().map(|t| t.tok),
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
                self.peek().map(|t| t.tok),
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
        let (Token::Number(val_str) | Token::Ident(val_str) | Token::Quoted(val_str)) = val_sp.tok
        else {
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

    pub(super) fn parse_string_predicate(
        &mut self,
        field_name: &str,
        default_eq_is_contains: bool,
    ) -> anyhow::Result<StringMatchPredicate> {
        let polarity = if self.consume_ident_eq("NOT").is_some() {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };

        if let Some(in_off) = self.consume_ident_eq("IN") {
            return self.parse_string_in_set(field_name, in_off, polarity);
        }
        if self.consume_ident_eq("CONTAINS").is_some() {
            let needle = self.next_string_arg("CONTAINS", field_name)?;
            return Ok(StringMatchPredicate::Contains { needle, polarity });
        }
        if self.consume_ident_eq("STARTS_WITH").is_some() {
            let prefix = self.next_string_arg("STARTS_WITH", field_name)?;
            return Ok(StringMatchPredicate::Prefix { prefix, polarity });
        }
        if self.consume_ident_eq("LIKE").is_some() || self.consume_ident_eq("ILIKE").is_some() {
            let raw_pat = self.next_string_arg("LIKE", field_name)?;
            return Ok(classify_like_pattern(&raw_pat, polarity));
        }
        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!(
                "Expected 'IN', 'LIKE', 'CONTAINS', or 'STARTS_WITH' after 'NOT' for field '{field_name}'"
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
                Ok(StringMatchPredicate::Contains {
                    needle,
                    polarity: pol,
                })
            }
            Token::CaretEq | Token::NotCaretEq => {
                let pol = if matches!(op_sp.tok, Token::CaretEq) {
                    PredicatePolarity::Positive
                } else {
                    PredicatePolarity::Negated
                };
                let prefix = self.next_string_arg("^=", field_name)?;
                Ok(StringMatchPredicate::Prefix {
                    prefix,
                    polarity: pol,
                })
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
                    return self.parse_string_in_set(field_name, op_sp.offset, pol);
                }
                let s = self.next_string_arg(op.as_str(), field_name)?;
                if s.contains('%') || s.contains('*') {
                    return Ok(classify_like_pattern(&s.replace('*', "%"), pol));
                }
                if default_eq_is_contains {
                    Ok(StringMatchPredicate::Contains {
                        needle: s,
                        polarity: pol,
                    })
                } else {
                    Ok(StringMatchPredicate::Exact {
                        pattern: s,
                        polarity: pol,
                    })
                }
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

        if matches!(polarity, PredicatePolarity::Negated) {
            anyhow::bail!("Expected 'IN' after 'NOT' for field '{field_name}'");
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

    pub(super) fn parse_domain_arch_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut negated = false;
        if self.consume_ident_eq("NOT").is_some() {
            negated = true;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            let mut patterns = Vec::new();
            self.parse_comma_separated_in_list(field_name, in_off, |fname, item_sp| {
                let raw = extract_string_token(fname, item_sp)?;
                patterns.push(raw);
                Ok(())
            })?;
            let joined = patterns.join("|");
            let polarity = if negated {
                PredicatePolarity::Negated
            } else {
                PredicatePolarity::Positive
            };
            let pattern = ArchPattern::parse(&joined, polarity).map_err(|e| {
                anyhow::anyhow!(
                    "Invalid domain architecture pattern '{joined}' in '{field_name} IN (...)' at byte offset {in_off}: {e}"
                )
            })?;
            return Ok(FieldPredicate::DomainArch(pattern));
        }

        let op_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected operator (=, !=, ~=, IN, CONTAINS, NOT) after domain architecture field '{field_name}'"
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
            Token::Op(CompOp::Ne) => {
                negated = !negated;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected domain architecture pattern after '!=' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for domain architecture field '{field_name}' at byte offset {} (expected =, !=, ~=, CONTAINS, or NOT)",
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
        Ok(FieldPredicate::DomainArch(pattern))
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
                let raw = extract_string_token(fname, item_sp)?;
                let sel = pvault_storage::taxonomy::CladeSelector::parse(&raw);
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
        let raw = extract_string_token(field_name, val_sp)?;
        let sel = pvault_storage::taxonomy::CladeSelector::parse(&raw);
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
                "Expected operator (=, !=, ~=, CONTAINS, NOT) after motif field '{field_name}'"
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
            Token::Op(CompOp::Ne) => {
                negated = !negated;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected PROSITE pattern string after '!=' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) | Token::Handle(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for motif field '{field_name}' at byte offset {} (expected =, !=, ~=, CONTAINS, or NOT)",
                op_sp.tok,
                op_sp.offset
            ),
        };

        if matches!(
            self.peek().map(|t| t.tok),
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
        val_sp: SpannedToken<'_>,
        field_name: &str,
    ) -> anyhow::Result<String> {
        match val_sp.tok {
            Token::Quoted(s) | Token::Ident(s) => {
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
            self.next();
            let win_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected integer window length ({MIN_TERMINAL_WINDOW_LEN}..={MAX_TERMINAL_WINDOW_LEN}) inside '{field_name}(...)' at byte offset {lp_off}"
                )
            })?;
            let (Token::Number(win_str) | Token::Ident(win_str)) = win_sp.tok else {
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
                "Expected operator (=, !=, ~=, CONTAINS, NOT) after 3D constellation field '{field_name}'"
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
            Token::Op(CompOp::Ne) => {
                negated = !negated;
                self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected 3D constellation string after '!=' for '{field_name}' at byte offset {}",
                        op_sp.offset
                    )
                })?
            }
            Token::Quoted(_) | Token::Ident(_) if negated => op_sp,
            _ => anyhow::bail!(
                "Invalid operator {:?} for 3D constellation field '{field_name}' at byte offset {} (expected =, !=, ~=, CONTAINS, or NOT)",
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

    pub(super) fn parse_abs_predicate(
        &mut self,
        abs_offset: usize,
    ) -> anyhow::Result<FieldPredicate> {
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
                "Expected non-negative numeric tolerance after '{}' for 'ABS({field_raw} - {target})' at byte offset {}",
                op.as_str(),
                op_sp.offset
            )
        })?;
        let (Token::Number(tol_str) | Token::Ident(tol_str)) = tol_sp.tok else {
            anyhow::bail!(
                "Expected non-negative numeric tolerance for 'ABS({field_raw} - {target})' at byte offset {}, found {:?}",
                tol_sp.offset,
                tol_sp.tok
            );
        };
        let tol = parse_non_negative_f32(field_raw, tol_str, tol_sp.offset)?;
        let polarity = match op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => PredicatePolarity::Positive,
            CompOp::Ge | CompOp::Gt | CompOp::Ne => PredicatePolarity::Negated,
        };
        build_abs_field_predicate(&AbsWindowSpec {
            field,
            field_raw,
            offset: field_sp.offset,
            raw_min: target - tol,
            raw_max: target + tol,
            polarity,
            window_len: term_win,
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

struct AbsWindowSpec<'a> {
    field: CanonicalFilterField,
    field_raw: &'a str,
    offset: usize,
    raw_min: f32,
    raw_max: f32,
    polarity: PredicatePolarity,
    window_len: u8,
}

fn abs_biophysics_1d_spec(field: CanonicalFilterField) -> Option<(BiophysicsMetric, f32, f32)> {
    use BiophysicsMetric as Bm;
    use CanonicalFilterField as F;
    Some(match field {
        F::Pi => (Bm::IsoelectricPoint, f32::NEG_INFINITY, f32::INFINITY),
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

fn build_abs_field_predicate(spec: &AbsWindowSpec<'_>) -> anyhow::Result<FieldPredicate> {
    use CanonicalFilterField as F;
    use TerminalMetricKind as Tmk;
    use TerminusKind as Tk;

    if let Some((metric, lo, hi)) = abs_biophysics_1d_spec(spec.field) {
        return Ok(FieldPredicate::Biophysics1d {
            metric,
            pred: NumericPredicate::Between {
                min: spec.raw_min.clamp(lo, hi),
                max: spec.raw_max.clamp(lo, hi),
                polarity: spec.polarity,
            },
        });
    }
    if let Some((metric, lo, hi)) = abs_structure_3d_spec(spec.field) {
        return Ok(FieldPredicate::Structure3d {
            metric,
            pred: NumericPredicate::Between {
                min: spec.raw_min.clamp(lo, hi),
                max: spec.raw_max.clamp(lo, hi),
                polarity: spec.polarity,
            },
        });
    }
    let f32_between = NumericPredicate::Between {
        min: spec.raw_min,
        max: spec.raw_max,
        polarity: spec.polarity,
    };
    match spec.field {
        F::ConservedPct => Ok(FieldPredicate::ConservedPct(NumericPredicate::Between {
            min: spec.raw_min.clamp(0.0, 100.0),
            max: spec.raw_max.clamp(0.0, 100.0),
            polarity: spec.polarity,
        })),
        F::NTermGravy => Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate {
                terminus: Tk::NTerm,
                metric: Tmk::Gravy,
                window_len: spec.window_len,
                bounds: f32_between,
            },
        )),
        F::CTermGravy => Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate {
                terminus: Tk::CTerm,
                metric: Tmk::Gravy,
                window_len: spec.window_len,
                bounds: f32_between,
            },
        )),
        F::NTermCharge => Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate {
                terminus: Tk::NTerm,
                metric: Tmk::NetChargePh74,
                window_len: spec.window_len,
                bounds: f32_between,
            },
        )),
        F::CTermCharge => Ok(FieldPredicate::TerminalBiophysics(
            TerminalWindowPredicate {
                terminus: Tk::CTerm,
                metric: Tmk::NetChargePh74,
                window_len: spec.window_len,
                bounds: f32_between,
            },
        )),
        _ => build_abs_integer_field_predicate(spec),
    }
}

fn build_abs_integer_field_predicate(spec: &AbsWindowSpec<'_>) -> anyhow::Result<FieldPredicate> {
    use CanonicalFilterField as F;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Bounds are clamped to finite non-negative integer ranges before casting"
    )]
    let (lo_u32, hi_u32) = (
        spec.raw_min.ceil().clamp(0.0, 4_294_967_040.0) as u32,
        spec.raw_max.floor().clamp(0.0, 4_294_967_040.0) as u32,
    );
    if lo_u32 > hi_u32 {
        anyhow::bail!(
            "Empty integer target window [{}, {}] for field '{}' at byte offset {}",
            spec.raw_min,
            spec.raw_max,
            spec.field_raw,
            spec.offset
        );
    }
    let polarity = spec.polarity;
    let u16_bounds = || NumericPredicate::Between {
        min: u16::try_from(lo_u32).unwrap_or(u16::MAX),
        max: u16::try_from(hi_u32).unwrap_or(u16::MAX),
        polarity,
    };
    let u8_bounds = || NumericPredicate::Between {
        min: u8::try_from(lo_u32).unwrap_or(u8::MAX),
        max: u8::try_from(hi_u32).unwrap_or(u8::MAX),
        polarity,
    };
    match spec.field {
        F::Len => Ok(FieldPredicate::SeqLen(u16_bounds())),
        F::CentroidLen => Ok(FieldPredicate::CentroidLen(u16_bounds())),
        F::LongestIdr => Ok(FieldPredicate::LongestIdr(u16_bounds())),
        F::ClusterSize => Ok(FieldPredicate::ClusterSize(NumericPredicate::Between {
            min: lo_u32,
            max: hi_u32,
            polarity,
        })),
        F::TmHelices => Ok(FieldPredicate::TmHelices(u8_bounds())),
        F::CoiledCoils => Ok(FieldPredicate::CoiledCoils(u8_bounds())),
        F::Pe => Ok(FieldPredicate::Pe(NumericPredicate::Between {
            min: u8::try_from(lo_u32).unwrap_or(5).min(5),
            max: u8::try_from(hi_u32).unwrap_or(5).min(5),
            polarity,
        })),
        F::PctId => Ok(FieldPredicate::PctId(NumericPredicate::Between {
            min: Percentage::new(u8::try_from(lo_u32).unwrap_or(100).min(100))
                .unwrap_or(Percentage::ZERO),
            max: Percentage::new(u8::try_from(hi_u32).unwrap_or(100).min(100))
                .unwrap_or(Percentage::FULL),
            polarity,
        })),
        F::Cov => Ok(FieldPredicate::Cov(NumericPredicate::Between {
            min: Percentage::new(u8::try_from(lo_u32).unwrap_or(100).min(100))
                .unwrap_or(Percentage::ZERO),
            max: Percentage::new(u8::try_from(hi_u32).unwrap_or(100).min(100))
                .unwrap_or(Percentage::FULL),
            polarity,
        })),
        _ => anyhow::bail!(
            "Field '{}' at byte offset {} does not support numeric ABS(<field> - <target>) window predicates",
            spec.field_raw,
            spec.offset
        ),
    }
}

fn extract_string_token(field_name: &str, sp: SpannedToken<'_>) -> anyhow::Result<String> {
    match sp.tok {
        Token::Quoted(s) | Token::Ident(s) | Token::Number(s) => {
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

fn classify_like_pattern(raw_pat: &str, polarity: PredicatePolarity) -> StringMatchPredicate {
    let starts_pct = raw_pat.starts_with('%');
    let ends_pct = raw_pat.ends_with('%');
    let core = raw_pat.trim_matches('%');
    if starts_pct {
        StringMatchPredicate::Contains {
            needle: core.to_owned(),
            polarity,
        }
    } else if ends_pct {
        StringMatchPredicate::Prefix {
            prefix: core.to_owned(),
            polarity,
        }
    } else {
        StringMatchPredicate::Contains {
            needle: core.to_owned(),
            polarity,
        }
    }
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
