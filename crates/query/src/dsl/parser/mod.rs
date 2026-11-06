//! Bounded Single-Pass Lexer & Recursive-Descent Parser for the 4-Tier Filter Mini-DSL (`pvault_query::dsl::parser`).
//!
//! Enforces `INV-DSL-BOUNDED`:
//! - Maximum input length: [`MAX_WHERE_LEN`] (`8,192` bytes)
//! - Maximum recursion depth: [`MAX_EXPR_DEPTH`] (`32`)
//! - Maximum total AST nodes/elements: [`MAX_EXPR_NODES`] (`256`)

mod lexer;
mod predicates;

use lexer::{SpannedToken, Token, tokenize};
use predicates::{
    parse_cluster_id, parse_f32, parse_non_negative_f32, parse_pct_f32, parse_pe_u8,
    parse_percentage, parse_positive_f32, parse_seq_id, parse_tax_id, parse_u16, parse_u32,
};
use pvault_core::biophysics::{BiophysicsMetric, TerminalMetricKind, TerminusKind};

use super::ast::{
    CanonicalFilterField, FieldPredicate, FilterExpr, MAX_EXPR_DEPTH, MAX_EXPR_NODES,
    Structure3dMetric,
};
use crate::service::ConformationFilter;

struct Parser<'a> {
    tokens: &'a [SpannedToken<'a>],
    idx: usize,
    node_count: usize,
}

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [SpannedToken<'a>]) -> Self {
        Self {
            tokens,
            idx: 0,
            node_count: 0,
        }
    }

    fn bump_nodes(&mut self, count: usize, offset: usize) -> anyhow::Result<()> {
        self.node_count = self.node_count.saturating_add(count);
        if self.node_count > MAX_EXPR_NODES {
            anyhow::bail!(
                "WHERE expression exceeds maximum complexity ({} AST nodes/items > {}) near byte offset {offset}",
                self.node_count,
                MAX_EXPR_NODES
            );
        }
        Ok(())
    }

    #[inline]
    fn peek(&self) -> Option<SpannedToken<'a>> {
        self.tokens.get(self.idx).copied()
    }

    #[inline]
    fn next(&mut self) -> Option<SpannedToken<'a>> {
        let tok = self.peek()?;
        self.idx += 1;
        Some(tok)
    }

    fn peek_ident_eq(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(SpannedToken { tok: Token::Ident(s), .. }) if s.eq_ignore_ascii_case(kw))
    }

    fn consume_ident_eq(&mut self, kw: &str) -> Option<usize> {
        if self.peek_ident_eq(kw) {
            let sp = self.next()?;
            Some(sp.offset)
        } else {
            None
        }
    }

    fn parse_expr(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        if depth > MAX_EXPR_DEPTH {
            let off = self.peek().map_or(0, |t| t.offset);
            anyhow::bail!(
                "WHERE expression nesting depth exceeds maximum allowed ({MAX_EXPR_DEPTH}) at byte offset {off}"
            );
        }
        self.parse_or(depth)
    }

    fn parse_or(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        let first = self.parse_and(depth)?;
        let mut items = vec![first];
        while let Some(off) = self.consume_ident_eq("OR") {
            self.bump_nodes(1, off)?;
            let rhs = self.parse_and(depth)?;
            items.push(rhs);
        }
        if items.len() == 1 {
            Ok(items.pop().unwrap_or(FilterExpr::All))
        } else {
            Ok(FilterExpr::Or(items))
        }
    }

    fn parse_and(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        let first = self.parse_unary(depth)?;
        let mut items = vec![first];
        while let Some(off) = self.consume_ident_eq("AND") {
            self.bump_nodes(1, off)?;
            let rhs = self.parse_unary(depth)?;
            items.push(rhs);
        }
        if items.len() == 1 {
            Ok(items.pop().unwrap_or(FilterExpr::All))
        } else {
            Ok(FilterExpr::And(items))
        }
    }

    fn parse_unary(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        if let Some(off) = self.consume_ident_eq("NOT") {
            self.bump_nodes(1, off)?;
            let inner = self.parse_unary(depth + 1)?;
            return Ok(FilterExpr::Not(Box::new(inner)));
        }
        self.parse_primary(depth)
    }

    fn parse_primary(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        let Some(sp) = self.peek() else {
            anyhow::bail!("Unexpected end of WHERE expression (expected predicate or '(')");
        };
        match sp.tok {
            Token::LParen => {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                let inner = self.parse_expr(depth + 1)?;
                match self.next() {
                    Some(SpannedToken {
                        tok: Token::RParen, ..
                    }) => Ok(inner),
                    Some(other) => anyhow::bail!(
                        "Expected closing ')' at byte offset {}, found {:?}",
                        other.offset,
                        other.tok
                    ),
                    None => anyhow::bail!("Unclosed '(' starting at byte offset {}", sp.offset),
                }
            }
            Token::Handle(h) => {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                Ok(FilterExpr::Handle(h.to_owned()))
            }
            Token::Ident(ident)
                if ident.eq_ignore_ascii_case("clusters_of")
                    || ident.eq_ignore_ascii_case("cluster_of") =>
            {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                if !matches!(
                    self.next(),
                    Some(SpannedToken {
                        tok: Token::LParen,
                        ..
                    })
                ) {
                    anyhow::bail!("Expected '(' after '{ident}' at byte offset {}", sp.offset);
                }
                let inner = self.parse_expr(depth + 1)?;
                if !matches!(
                    self.next(),
                    Some(SpannedToken {
                        tok: Token::RParen,
                        ..
                    })
                ) {
                    anyhow::bail!(
                        "Expected closing ')' for '{ident}(...)' starting at byte offset {}",
                        sp.offset
                    );
                }
                Ok(FilterExpr::ClustersOf(Box::new(inner)))
            }
            Token::Ident(ident)
                if (ident.eq_ignore_ascii_case("all")
                    || ident == "*"
                    || ident.eq_ignore_ascii_case("true"))
                    && !matches!(
                        self.tokens.get(self.idx + 1).map(|t| &t.tok),
                        Some(Token::Op(_) | Token::TildeEq | Token::CaretEq)
                    ) =>
            {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                Ok(FilterExpr::All)
            }
            Token::Ident(field_raw) => {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                let pred = self.parse_field_predicate(field_raw, sp.offset)?;
                Ok(FilterExpr::Pred(pred))
            }
            _ => anyhow::bail!(
                "Unexpected token {:?} at byte offset {} (expected field name, '@handle', 'clusters_of(...)', or '(')",
                sp.tok,
                sp.offset
            ),
        }
    }

    fn parse_field_predicate(
        &mut self,
        field_raw: &'a str,
        field_offset: usize,
    ) -> anyhow::Result<FieldPredicate> {
        let Some(field) = CanonicalFilterField::parse_str(field_raw) else {
            let supported = CanonicalFilterField::ALL
                .iter()
                .map(|f| f.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "Unknown filter field '{field_raw}' at byte offset {field_offset}. Supported fields: {supported}"
            );
        };
        match field {
            CanonicalFilterField::TaxId
            | CanonicalFilterField::FamilyId
            | CanonicalFilterField::ClusterId
            | CanonicalFilterField::SeqId
            | CanonicalFilterField::Pe
            | CanonicalFilterField::ClusterSize
            | CanonicalFilterField::CentroidLen
            | CanonicalFilterField::ConservedPct
            | CanonicalFilterField::Len
            | CanonicalFilterField::PctId
            | CanonicalFilterField::Cov => {
                self.parse_discrete_numeric_field_predicate(field, field_raw)
            }
            CanonicalFilterField::Species
            | CanonicalFilterField::Accession
            | CanonicalFilterField::Gene
            | CanonicalFilterField::Description => {
                self.parse_string_field_predicate(field, field_raw)
            }
            CanonicalFilterField::Clade => self.parse_clade_predicate(field_raw),
            CanonicalFilterField::Family => self.parse_family_field_predicate(field_raw),
            CanonicalFilterField::Reviewed => Ok(FieldPredicate::Reviewed(
                self.parse_bool_predicate(field_raw)?,
            )),
            CanonicalFilterField::Has3d => Ok(FieldPredicate::Has3d(
                ConformationFilter::from_bool(self.parse_bool_predicate(field_raw)?),
            )),
            CanonicalFilterField::IsCentroid => Ok(FieldPredicate::IsCentroid(
                self.parse_bool_predicate(field_raw)?,
            )),
            CanonicalFilterField::Tier => self.parse_pfam_tier_predicate(field_raw),
            CanonicalFilterField::Arch => self.parse_domain_arch_predicate(field_raw),
            CanonicalFilterField::Motif => self.parse_motif_predicate(field_raw, false),
            CanonicalFilterField::Pi
            | CanonicalFilterField::Charge
            | CanonicalFilterField::Gravy
            | CanonicalFilterField::Cys
            | CanonicalFilterField::CysPct
            | CanonicalFilterField::AromaticPct
            | CanonicalFilterField::TrpTyr
            | CanonicalFilterField::SeqEntropy
            | CanonicalFilterField::Mw
            | CanonicalFilterField::AliphaticIndex
            | CanonicalFilterField::Pro
            | CanonicalFilterField::A280
            | CanonicalFilterField::Fcr
            | CanonicalFilterField::MaxHydro19 => {
                self.parse_biophys_field_predicate(field, field_raw)
            }
            CanonicalFilterField::NTermGravy
            | CanonicalFilterField::CTermGravy
            | CanonicalFilterField::NTermCharge
            | CanonicalFilterField::CTermCharge => {
                self.parse_terminal_window_field_predicate(field, field_raw)
            }
            CanonicalFilterField::Source => self.parse_structure_source_predicate(field_raw),
            CanonicalFilterField::License => self.parse_structure_license_predicate(field_raw),
            CanonicalFilterField::Cofactor => self.parse_structure_cofactor_predicate(field_raw),
            CanonicalFilterField::Motif3di => self.parse_motif_predicate(field_raw, true),
            CanonicalFilterField::Triad => self.parse_constellation_predicate(field_raw),
            CanonicalFilterField::Plddt
            | CanonicalFilterField::MinPlddt
            | CanonicalFilterField::Resolution
            | CanonicalFilterField::Conformations
            | CanonicalFilterField::HelixPct
            | CanonicalFilterField::SheetPct
            | CanonicalFilterField::CoilPct
            | CanonicalFilterField::HingeResidues
            | CanonicalFilterField::HingeRmsd => {
                self.parse_structure_3d_field_predicate(field, field_raw)
            }
        }
    }

    fn parse_discrete_numeric_field_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        match field {
            CanonicalFilterField::TaxId => Ok(FieldPredicate::TaxId(
                self.parse_numeric_predicate(field_raw, parse_tax_id)?,
            )),
            CanonicalFilterField::FamilyId => Ok(FieldPredicate::FamilyId(
                self.parse_numeric_predicate(field_raw, parse_u32)?,
            )),
            CanonicalFilterField::ClusterId => Ok(FieldPredicate::ClusterId(
                self.parse_numeric_predicate(field_raw, parse_cluster_id)?,
            )),
            CanonicalFilterField::SeqId => Ok(FieldPredicate::SeqId(
                self.parse_numeric_predicate(field_raw, parse_seq_id)?,
            )),
            CanonicalFilterField::Pe => Ok(FieldPredicate::Pe(
                self.parse_numeric_predicate(field_raw, parse_pe_u8)?,
            )),
            CanonicalFilterField::ClusterSize => Ok(FieldPredicate::ClusterSize(
                self.parse_numeric_predicate(field_raw, parse_u32)?,
            )),
            CanonicalFilterField::CentroidLen => Ok(FieldPredicate::CentroidLen(
                self.parse_numeric_predicate(field_raw, parse_u16)?,
            )),
            CanonicalFilterField::ConservedPct => Ok(FieldPredicate::ConservedPct(
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            )),
            CanonicalFilterField::Len => Ok(FieldPredicate::SeqLen(
                self.parse_numeric_predicate(field_raw, parse_u16)?,
            )),
            CanonicalFilterField::PctId => Ok(FieldPredicate::PctId(
                self.parse_numeric_predicate(field_raw, parse_percentage)?,
            )),
            _ => Ok(FieldPredicate::Cov(
                self.parse_numeric_predicate(field_raw, parse_percentage)?,
            )),
        }
    }

    fn parse_string_field_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        match field {
            CanonicalFilterField::Species => Ok(FieldPredicate::Species(
                self.parse_string_predicate(field_raw, true)?,
            )),
            CanonicalFilterField::Accession => Ok(FieldPredicate::Accession(
                self.parse_string_predicate(field_raw, false)?,
            )),
            CanonicalFilterField::Gene => Ok(FieldPredicate::Gene(
                self.parse_string_predicate(field_raw, false)?,
            )),
            _ => Ok(FieldPredicate::Description(
                self.parse_string_predicate(field_raw, false)?,
            )),
        }
    }

    fn parse_family_field_predicate(
        &mut self,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        if self.next_value_looks_numeric_only() {
            let np = self.parse_numeric_predicate(field_raw, parse_u32)?;
            Ok(FieldPredicate::FamilyId(np))
        } else {
            let sp = self.parse_string_predicate(field_raw, false)?;
            Ok(FieldPredicate::FamilyName(sp))
        }
    }

    fn parse_biophys_field_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        let (metric, is_pct) = match field {
            CanonicalFilterField::Pi => (BiophysicsMetric::IsoelectricPoint, false),
            CanonicalFilterField::Charge => (BiophysicsMetric::NetChargePh74, false),
            CanonicalFilterField::Gravy => (BiophysicsMetric::Gravy, false),
            CanonicalFilterField::Cys => (BiophysicsMetric::CysCount, false),
            CanonicalFilterField::CysPct => (BiophysicsMetric::CysPct, true),
            CanonicalFilterField::AromaticPct => (BiophysicsMetric::AromaticPct, true),
            CanonicalFilterField::TrpTyr => (BiophysicsMetric::TrpTyrCount, false),
            CanonicalFilterField::SeqEntropy => (BiophysicsMetric::ShannonEntropyBits, false),
            CanonicalFilterField::Mw => (BiophysicsMetric::MolecularWeightDa, false),
            CanonicalFilterField::AliphaticIndex => (BiophysicsMetric::AliphaticIndex, false),
            CanonicalFilterField::Pro => (BiophysicsMetric::ProCount, false),
            CanonicalFilterField::A280 => (BiophysicsMetric::Uv280Extinction, false),
            CanonicalFilterField::Fcr => (BiophysicsMetric::FractionChargedResidues, false),
            _ => (BiophysicsMetric::MaxHydropathyWindow19, false),
        };
        let parser_fn = if is_pct { parse_pct_f32 } else { parse_f32 };
        let pred = self.parse_numeric_predicate(field_raw, parser_fn)?;
        Ok(FieldPredicate::Biophysics1d { metric, pred })
    }

    fn parse_terminal_window_field_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        let (terminus, metric) = match field {
            CanonicalFilterField::NTermGravy => (TerminusKind::NTerm, TerminalMetricKind::Gravy),
            CanonicalFilterField::CTermGravy => (TerminusKind::CTerm, TerminalMetricKind::Gravy),
            CanonicalFilterField::NTermCharge => {
                (TerminusKind::NTerm, TerminalMetricKind::NetChargePh74)
            }
            _ => (TerminusKind::CTerm, TerminalMetricKind::NetChargePh74),
        };
        self.parse_terminal_biophysics_predicate(field_raw, terminus, metric)
    }

    fn parse_structure_3d_field_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<FieldPredicate> {
        let (metric, pred) = match field {
            CanonicalFilterField::Plddt => (
                Structure3dMetric::Plddt,
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            ),
            CanonicalFilterField::MinPlddt => (
                Structure3dMetric::MinPlddt,
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            ),
            CanonicalFilterField::Resolution => (
                Structure3dMetric::Resolution,
                self.parse_numeric_predicate(field_raw, parse_positive_f32)?,
            ),
            CanonicalFilterField::Conformations => (
                Structure3dMetric::Conformations,
                self.parse_numeric_predicate(field_raw, parse_f32)?,
            ),
            CanonicalFilterField::HelixPct => (
                Structure3dMetric::HelixPct,
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            ),
            CanonicalFilterField::SheetPct => (
                Structure3dMetric::SheetPct,
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            ),
            CanonicalFilterField::CoilPct => (
                Structure3dMetric::CoilPct,
                self.parse_numeric_predicate(field_raw, parse_pct_f32)?,
            ),
            CanonicalFilterField::HingeResidues => (
                Structure3dMetric::HingeResidues,
                self.parse_numeric_predicate(field_raw, parse_non_negative_f32)?,
            ),
            _ => (
                Structure3dMetric::HingeRmsd,
                self.parse_numeric_predicate(field_raw, parse_non_negative_f32)?,
            ),
        };
        Ok(FieldPredicate::Structure3d { metric, pred })
    }
}

impl FilterExpr {
    /// Parses a SQL-style `WHERE` string into a validated [`FilterExpr`] AST.
    ///
    /// Empty or whitespace-only strings return `Ok(FilterExpr::All)`.
    pub fn parse(where_clause: &str) -> anyhow::Result<Self> {
        let trimmed = where_clause.trim();
        if trimmed.is_empty() {
            return Ok(Self::All);
        }
        let tokens = tokenize(trimmed)?;
        if tokens.is_empty() {
            return Ok(Self::All);
        }
        let mut parser = Parser::new(&tokens);
        let expr = parser.parse_expr(0)?;
        if let Some(leftover) = parser.peek() {
            anyhow::bail!(
                "Unexpected trailing token {:?} at byte offset {} (missing AND/OR operator?)",
                leftover.tok,
                leftover.offset
            );
        }
        Ok(expr)
    }

    /// Parses an optional `WHERE` string (`None` or empty -> `Ok(FilterExpr::All)`).
    pub fn parse_opt(where_clause: Option<&str>) -> anyhow::Result<Self> {
        match where_clause {
            Some(s) => Self::parse(s),
            None => Ok(Self::All),
        }
    }
}
