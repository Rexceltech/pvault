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
    parse_percentage, parse_positive_f32, parse_seq_id, parse_tax_id, parse_u8, parse_u16,
    parse_u32,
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
                if h.len() >= 7 && h[..7].eq_ignore_ascii_case("preset:") {
                    return self.expand_preset_handle(&h[7..], sp.offset, depth);
                }
                Ok(FilterExpr::Handle(h.to_owned()))
            }
            Token::Ident(ident) if ident.eq_ignore_ascii_case("abs") => {
                self.next();
                self.bump_nodes(1, sp.offset)?;
                let pred = self.parse_abs_predicate(sp.offset)?;
                Ok(FilterExpr::Pred(pred))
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

    fn expand_preset_handle(
        &mut self,
        preset_id: &str,
        offset: usize,
        depth: usize,
    ) -> anyhow::Result<FilterExpr> {
        let preset = super::presets::resolve_query_preset(preset_id)
            .map_err(|e| anyhow::anyhow!("{e} at byte offset {offset}"))?;
        let preset_tokens = tokenize(preset.where_expr)?;
        let mut sub_parser = Parser {
            tokens: &preset_tokens,
            idx: 0,
            node_count: self.node_count,
        };
        let expr = sub_parser.parse_expr(depth + 1)?;
        if let Some(rem) = sub_parser.peek() {
            anyhow::bail!(
                "Unexpected trailing token {:?} in preset '@preset:{}' at byte offset {}",
                rem.tok,
                preset.id,
                rem.offset
            );
        }
        self.node_count = sub_parser.node_count;
        Ok(expr)
    }

    fn parse_field_predicate(
        &mut self,
        raw: &'a str,
        field_offset: usize,
    ) -> anyhow::Result<FieldPredicate> {
        use BiophysicsMetric as Bm;
        use CanonicalFilterField as F;
        use Structure3dMetric as Sm;
        use TerminalMetricKind as Tmk;
        use TerminusKind as Tk;

        let Some(field) = F::parse_str(raw) else {
            return Err(unknown_field_error(raw, field_offset));
        };
        match field {
            F::TaxId => self.parse_num(raw, parse_tax_id, FieldPredicate::TaxId),
            F::Clade => self.parse_clade_predicate(raw),
            F::Species => self.parse_str(raw, true, FieldPredicate::Species),
            F::FamilyId => self.parse_num(raw, parse_u32, FieldPredicate::FamilyId),
            F::Family => self.parse_family_field_predicate(raw),
            F::ClusterId => self.parse_num(raw, parse_cluster_id, FieldPredicate::ClusterId),
            F::SeqId => self.parse_num(raw, parse_seq_id, FieldPredicate::SeqId),
            F::Accession => self.parse_str(raw, false, FieldPredicate::Accession),
            F::Gene => self.parse_str(raw, false, FieldPredicate::Gene),
            F::Ec => self.parse_str(raw, false, FieldPredicate::Ec),
            F::Location => self.parse_location_predicate(raw),
            F::Description => self.parse_str(raw, false, FieldPredicate::Description),
            F::Pe => self.parse_num(raw, parse_pe_u8, FieldPredicate::Pe),
            F::Reviewed => self.parse_bool(raw, FieldPredicate::Reviewed),
            F::Has3d => self.parse_has_3d_field(raw),
            F::Tier => self.parse_pfam_tier_predicate(raw),
            F::Arch => self.parse_domain_arch_predicate(raw),
            F::ClusterSize => self.parse_num(raw, parse_u32, FieldPredicate::ClusterSize),
            F::CentroidLen => self.parse_num(raw, parse_u16, FieldPredicate::CentroidLen),
            F::ConservedPct => self.parse_num(raw, parse_pct_f32, FieldPredicate::ConservedPct),
            F::Len => self.parse_num(raw, parse_u16, FieldPredicate::SeqLen),
            F::PctId => self.parse_num(raw, parse_percentage, FieldPredicate::PctId),
            F::Cov => self.parse_num(raw, parse_percentage, FieldPredicate::Cov),
            F::IsCentroid => self.parse_bool(raw, FieldPredicate::IsCentroid),
            F::Pi => self.parse_bio(raw, Bm::IsoelectricPoint, false),
            F::Charge => self.parse_bio(raw, Bm::NetChargePh74, false),
            F::Gravy => self.parse_bio(raw, Bm::Gravy, false),
            F::Cys => self.parse_bio(raw, Bm::CysCount, false),
            F::CysPct => self.parse_bio(raw, Bm::CysPct, true),
            F::AromaticPct => self.parse_bio(raw, Bm::AromaticPct, true),
            F::TrpTyr => self.parse_bio(raw, Bm::TrpTyrCount, false),
            F::SeqEntropy => self.parse_bio(raw, Bm::ShannonEntropyBits, false),
            F::Mw => self.parse_bio(raw, Bm::MolecularWeightDa, false),
            F::AliphaticIndex => self.parse_bio(raw, Bm::AliphaticIndex, false),
            F::Pro => self.parse_bio(raw, Bm::ProCount, false),
            F::ProPct => self.parse_bio(raw, Bm::ProPct, true),
            F::A280 => self.parse_bio(raw, Bm::Uv280Extinction, false),
            F::Fcr => self.parse_bio(raw, Bm::FractionChargedResidues, false),
            F::MaxHydro19 => self.parse_bio(raw, Bm::MaxHydropathyWindow19, false),
            F::TmHelices => self.parse_num(raw, parse_u8, FieldPredicate::TmHelices),
            F::HasSignalPeptide => self.parse_bool(raw, FieldPredicate::HasSignalPeptide),
            F::CoiledCoils => self.parse_num(raw, parse_u8, FieldPredicate::CoiledCoils),
            F::LongestIdr => self.parse_num(raw, parse_u16, FieldPredicate::LongestIdr),
            F::HasIntactNTerm => self.parse_bool(raw, FieldPredicate::HasIntactNTerm),
            F::HasIntactCTerm => self.parse_bool(raw, FieldPredicate::HasIntactCTerm),
            F::Motif => self.parse_motif_predicate(raw, false),
            F::NTermGravy => self.parse_term(raw, Tk::NTerm, Tmk::Gravy),
            F::CTermGravy => self.parse_term(raw, Tk::CTerm, Tmk::Gravy),
            F::NTermCharge => self.parse_term(raw, Tk::NTerm, Tmk::NetChargePh74),
            F::CTermCharge => self.parse_term(raw, Tk::CTerm, Tmk::NetChargePh74),
            F::Plddt => self.parse_s3d(raw, Sm::Plddt, parse_pct_f32),
            F::MinPlddt => self.parse_s3d(raw, Sm::MinPlddt, parse_pct_f32),
            F::BFactor => self.parse_s3d(raw, Sm::BFactor, predicates::parse_bfactor_f32),
            F::MaxBFactor => self.parse_s3d(raw, Sm::MaxBFactor, predicates::parse_bfactor_f32),
            F::Resolution => self.parse_s3d(raw, Sm::Resolution, parse_positive_f32),
            F::Source => self.parse_structure_source_predicate(raw),
            F::License => self.parse_structure_license_predicate(raw),
            F::Cofactor => self.parse_structure_cofactor_predicate(raw),
            F::Conformations => self.parse_s3d(raw, Sm::Conformations, parse_f32),
            F::HelixPct => self.parse_s3d(raw, Sm::HelixPct, parse_pct_f32),
            F::SheetPct => self.parse_s3d(raw, Sm::SheetPct, parse_pct_f32),
            F::CoilPct => self.parse_s3d(raw, Sm::CoilPct, parse_pct_f32),
            F::Motif3di => self.parse_motif_predicate(raw, true),
            F::HingeResidues => self.parse_s3d(raw, Sm::HingeResidues, parse_non_negative_f32),
            F::HingeRmsd => self.parse_s3d(raw, Sm::HingeRmsd, parse_non_negative_f32),
            F::Triad => self.parse_constellation_predicate(raw),
        }
    }

    fn parse_num<T, P, W>(
        &mut self,
        field_raw: &'a str,
        parse_fn: P,
        wrap: W,
    ) -> anyhow::Result<FieldPredicate>
    where
        T: PartialOrd + Copy,
        P: Fn(&str, &str, usize) -> anyhow::Result<T> + Copy,
        W: FnOnce(super::ast::NumericPredicate<T>) -> FieldPredicate,
    {
        Ok(wrap(self.parse_numeric_predicate(field_raw, parse_fn)?))
    }

    fn parse_str<W>(
        &mut self,
        field_raw: &'a str,
        default_contains: bool,
        wrap: W,
    ) -> anyhow::Result<FieldPredicate>
    where
        W: FnOnce(super::ast::StringMatchPredicate) -> FieldPredicate,
    {
        Ok(wrap(
            self.parse_string_predicate(field_raw, default_contains)?,
        ))
    }

    fn parse_bool<W>(&mut self, field_raw: &'a str, wrap: W) -> anyhow::Result<FieldPredicate>
    where
        W: FnOnce(bool) -> FieldPredicate,
    {
        Ok(wrap(self.parse_bool_predicate(field_raw)?))
    }

    fn parse_has_3d_field(&mut self, field_raw: &'a str) -> anyhow::Result<FieldPredicate> {
        let b = self.parse_bool_predicate(field_raw)?;
        Ok(FieldPredicate::Has3d(ConformationFilter::from_bool(b)))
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

    fn parse_bio(
        &mut self,
        field_raw: &'a str,
        metric: BiophysicsMetric,
        is_pct: bool,
    ) -> anyhow::Result<FieldPredicate> {
        let parser_fn = if is_pct { parse_pct_f32 } else { parse_f32 };
        let pred = self.parse_numeric_predicate(field_raw, parser_fn)?;
        Ok(FieldPredicate::Biophysics1d { metric, pred })
    }

    fn parse_term(
        &mut self,
        field_raw: &'a str,
        terminus: TerminusKind,
        metric: TerminalMetricKind,
    ) -> anyhow::Result<FieldPredicate> {
        self.parse_terminal_biophysics_predicate(field_raw, terminus, metric)
    }

    fn parse_s3d<P>(
        &mut self,
        field_raw: &'a str,
        metric: Structure3dMetric,
        parse_fn: P,
    ) -> anyhow::Result<FieldPredicate>
    where
        P: Fn(&str, &str, usize) -> anyhow::Result<f32> + Copy,
    {
        let pred = self.parse_numeric_predicate(field_raw, parse_fn)?;
        Ok(FieldPredicate::Structure3d { metric, pred })
    }
}

fn unknown_field_error(field_raw: &str, field_offset: usize) -> anyhow::Error {
    let supported = CanonicalFilterField::ALL
        .iter()
        .map(|f| f.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    anyhow::anyhow!(
        "Unknown filter field '{field_raw}' at byte offset {field_offset}. Supported fields: {supported}"
    )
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
