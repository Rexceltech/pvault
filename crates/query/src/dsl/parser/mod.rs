//! Bounded Single-Pass Lexer, Recursive-Descent `WHERE` Parser & `QueryStatement` Frontend
//! (`pvault_query::dsl::parser`).
//!
//! Enforces `INV-DSL-BOUNDED`:
//! - Maximum input length: [`MAX_WHERE_LEN`] (`8,192` bytes)
//! - Maximum recursion depth: [`MAX_EXPR_DEPTH`] (`32`)
//! - Maximum total AST nodes/elements: [`MAX_EXPR_NODES`] (`256`)

mod lexer;
mod predicates;
pub mod query_stmt;

pub use query_stmt::{
    QueryFromTarget, QueryGroupBy, QueryOrderBy, QuerySelectSpec, QueryStatement, SelectColumn,
};

use lexer::{SpannedToken, Token, tokenize};
use predicates::{
    parse_cluster_id, parse_conformations_f32, parse_field_f32, parse_pe_u8, parse_percentage,
    parse_seq_id, parse_tax_id, parse_u8, parse_u16, parse_u32,
};
use pvault_core::biophysics::{TerminalMetricKind, TerminusKind};

use super::ast::{
    BoolPredicate, CanonicalFilterField, ConformationFilter, FieldPredicate, FilterExpr,
    HandleName, MAX_EXPR_DEPTH, MAX_EXPR_NODES, Polarized, Structure3dMetric,
};

/// Closed parser scope state enforcing `INV-DSL-SCOPE-STATIC-1` across `chain(...)` / `protein(...)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum FilterScope {
    Root = 1,
    Chain = 2,
    Protein = 3,
}

const _: () = assert!(core::mem::size_of::<Option<FilterScope>>() == 1);

struct Parser<'a> {
    tokens: &'a [SpannedToken<'a>],
    idx: usize,
    node_count: usize,
    scope: FilterScope,
}

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [SpannedToken<'a>]) -> Self {
        Self {
            tokens,
            idx: 0,
            node_count: 0,
            scope: FilterScope::Root,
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
    fn peek(&self) -> Option<&'a SpannedToken<'a>> {
        self.tokens.get(self.idx)
    }

    #[inline]
    fn next(&mut self) -> Option<&'a SpannedToken<'a>> {
        let tok = self.tokens.get(self.idx)?;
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

    fn check_depth(&self, depth: usize) -> anyhow::Result<()> {
        if depth > MAX_EXPR_DEPTH {
            let off = self.peek().map_or(0, |t| t.offset);
            anyhow::bail!(
                "WHERE expression nesting depth exceeds maximum allowed ({MAX_EXPR_DEPTH}) at byte offset {off}"
            );
        }
        Ok(())
    }

    fn validate_field_in_scope(
        &self,
        field: CanonicalFilterField,
        raw: &str,
        offset: usize,
    ) -> anyhow::Result<()> {
        if self.scope == FilterScope::Chain && !field.is_chain_scope_allowed() {
            anyhow::bail!(
                "Field '{raw}' at byte offset {offset} is a vault/cluster/curation field and is not allowed inside 'chain(...)'; move it outside 'chain(...)' or wrap it in a protein-level predicate"
            );
        }
        Ok(())
    }

    fn parse_expr(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        self.check_depth(depth)?;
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
        self.check_depth(depth)?;
        if let Some(off) = self.consume_ident_eq("NOT") {
            self.bump_nodes(1, off)?;
            let inner = self.parse_unary(depth + 1)?;
            return Ok(FilterExpr::Not(Box::new(inner)));
        }
        if let Some(SpannedToken {
            tok: Token::Bang,
            offset,
        }) = self.peek()
        {
            let off = *offset;
            self.next();
            self.bump_nodes(1, off)?;
            let inner = self.parse_unary(depth + 1)?;
            return Ok(FilterExpr::Not(Box::new(inner)));
        }
        self.parse_primary(depth)
    }

    fn parse_scoped_subquery(
        &mut self,
        ident: &str,
        start_offset: usize,
        depth: usize,
        inner_scope: FilterScope,
    ) -> anyhow::Result<FilterExpr> {
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::LParen,
                ..
            })
        ) {
            anyhow::bail!("Expected '(' after '{ident}' at byte offset {start_offset}");
        }
        let prev_scope = self.scope;
        self.scope = inner_scope;
        let inner_res = self.parse_expr(depth + 1);
        self.scope = prev_scope;
        let inner = inner_res?;
        if !matches!(
            self.next(),
            Some(SpannedToken {
                tok: Token::RParen,
                ..
            })
        ) {
            anyhow::bail!(
                "Expected closing ')' for '{ident}(...)' starting at byte offset {start_offset}"
            );
        }
        Ok(inner)
    }

    fn parse_primary_ident(
        &mut self,
        ident: &'a str,
        sp_offset: usize,
        depth: usize,
    ) -> anyhow::Result<FilterExpr> {
        if ident.eq_ignore_ascii_case("abs") {
            self.next();
            self.bump_nodes(1, sp_offset)?;
            return self.parse_abs_predicate(sp_offset);
        }
        if ident.eq_ignore_ascii_case("clusters_of") || ident.eq_ignore_ascii_case("cluster_of") {
            if self.scope == FilterScope::Chain {
                anyhow::bail!(
                    "'{ident}(...)' at byte offset {sp_offset} is not allowed inside 'chain(...)'"
                );
            }
            self.next();
            self.bump_nodes(1, sp_offset)?;
            let inner = self.parse_scoped_subquery(ident, sp_offset, depth, self.scope)?;
            return Ok(FilterExpr::ClustersOf(Box::new(inner)));
        }
        if ident.eq_ignore_ascii_case("chain") {
            if self.scope == FilterScope::Chain {
                anyhow::bail!(
                    "Nested 'chain(...)' inside 'chain(...)' is not allowed at byte offset {sp_offset}"
                );
            }
            self.next();
            self.bump_nodes(1, sp_offset)?;
            let inner = self.parse_scoped_subquery(ident, sp_offset, depth, FilterScope::Chain)?;
            return Ok(FilterExpr::Chain(Box::new(inner)));
        }
        if ident.eq_ignore_ascii_case("protein") {
            if self.scope == FilterScope::Protein {
                anyhow::bail!(
                    "Nested 'protein(...)' inside 'protein(...)' is not allowed at byte offset {sp_offset}"
                );
            }
            if self.scope == FilterScope::Chain {
                anyhow::bail!(
                    "'protein(...)' is not allowed inside 'chain(...)' at byte offset {sp_offset}"
                );
            }
            self.next();
            self.bump_nodes(1, sp_offset)?;
            let inner =
                self.parse_scoped_subquery(ident, sp_offset, depth, FilterScope::Protein)?;
            return Ok(FilterExpr::Protein(Box::new(inner)));
        }
        if (ident.eq_ignore_ascii_case("all") || ident == "*" || ident.eq_ignore_ascii_case("true"))
            && !self.next_is_comparison_op()
        {
            self.next();
            self.bump_nodes(1, sp_offset)?;
            return Ok(FilterExpr::All);
        }
        if ident.eq_ignore_ascii_case("false") && !self.next_is_comparison_op() {
            self.next();
            self.bump_nodes(1, sp_offset)?;
            return Ok(FilterExpr::Empty);
        }
        self.next();
        self.bump_nodes(1, sp_offset)?;
        self.parse_field_expr(ident, sp_offset)
    }

    fn parse_primary(&mut self, depth: usize) -> anyhow::Result<FilterExpr> {
        let Some(sp) = self.peek() else {
            anyhow::bail!("Unexpected end of WHERE expression (expected predicate or '(')");
        };
        let sp_offset = sp.offset;
        match &sp.tok {
            Token::LParen => {
                self.next();
                self.bump_nodes(1, sp_offset)?;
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
                    None => anyhow::bail!("Unclosed '(' starting at byte offset {sp_offset}"),
                }
            }
            Token::Handle(h) => {
                let h = *h;
                self.next();
                self.bump_nodes(1, sp_offset)?;
                if h.as_bytes()
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case(b"preset:"))
                {
                    return self.expand_preset_handle(&h[7..], sp_offset, depth);
                }
                if self.scope == FilterScope::Chain {
                    anyhow::bail!(
                        "Session handle '@{h}' at byte offset {sp_offset} is not allowed inside 'chain(...)'"
                    );
                }
                let handle = HandleName::new(h).map_err(|e| {
                    anyhow::anyhow!("Invalid session handle '@{h}' at byte offset {sp_offset}: {e}")
                })?;
                Ok(FilterExpr::Handle(handle))
            }
            Token::Ident(ident) => self.parse_primary_ident(ident, sp_offset, depth),
            _ => anyhow::bail!(
                "Unexpected token {:?} at byte offset {sp_offset} (expected field name, '@handle', 'clusters_of(...)', 'chain(...)', 'protein(...)', or '(')",
                sp.tok
            ),
        }
    }

    fn next_is_comparison_op(&self) -> bool {
        matches!(
            self.tokens.get(self.idx + 1).map(|t| &t.tok),
            Some(
                Token::Op(_)
                    | Token::TildeEq
                    | Token::NotTildeEq
                    | Token::CaretEq
                    | Token::NotCaretEq
            )
        )
    }

    fn expand_preset_handle(
        &mut self,
        preset_id: &str,
        offset: usize,
        depth: usize,
    ) -> anyhow::Result<FilterExpr> {
        let preset = super::presets::resolve_query_preset(preset_id)
            .map_err(|e| anyhow::anyhow!("{e} at byte offset {offset}"))?;
        let preset_tokens = tokenize(preset.where_expr).map_err(|e| {
            anyhow::anyhow!(
                "Failed to expand preset '@preset:{}' at byte offset {offset}: {e}",
                preset.id
            )
        })?;
        let mut sub_parser = Parser {
            tokens: &preset_tokens,
            idx: 0,
            node_count: self.node_count,
            scope: self.scope,
        };
        let expr = sub_parser.parse_expr(depth + 1).map_err(|e| {
            anyhow::anyhow!(
                "Failed to expand preset '@preset:{}' at byte offset {offset}: {e}",
                preset.id
            )
        })?;
        if let Some(rem) = sub_parser.peek() {
            anyhow::bail!(
                "Unexpected trailing token {:?} in preset '@preset:{}' at byte offset {offset} (preset offset {})",
                rem.tok,
                preset.id,
                rem.offset
            );
        }
        self.node_count = sub_parser.node_count;
        Ok(expr)
    }

    fn parse_field_expr(
        &mut self,
        raw: &'a str,
        field_offset: usize,
    ) -> anyhow::Result<FilterExpr> {
        use CanonicalFilterField as F;
        use Structure3dMetric as Sm;

        let Some(field) = F::parse_str(raw) else {
            return Err(unknown_field_error(raw, field_offset));
        };
        self.validate_field_in_scope(field, raw, field_offset)?;

        if let Some(metric) = field.biophysics_metric() {
            let pred = self.parse_float_predicate(field, raw)?;
            return Ok(FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric,
                pred,
            }));
        }
        if field == F::Conformations {
            let pred = self.parse_s3d(raw, Sm::Conformations, parse_conformations_f32)?;
            return Ok(FilterExpr::Pred(pred));
        }
        if let Some(metric) = field.structure_3d_metric() {
            let pred = self.parse_s3d_float(field, raw, metric)?;
            return Ok(FilterExpr::Pred(pred));
        }

        self.parse_non_metric_field_expr(field, raw)
    }

    fn parse_non_metric_field_expr(
        &mut self,
        field: CanonicalFilterField,
        raw: &'a str,
    ) -> anyhow::Result<FilterExpr> {
        use CanonicalFilterField as F;
        use TerminalMetricKind as Tmk;
        use TerminusKind as Tk;

        let pred = match field {
            F::TaxId => self.parse_num(raw, parse_tax_id, FieldPredicate::TaxId)?,
            F::Clade => self.parse_clade_predicate(raw)?,
            F::Species => {
                return self.parse_str_expr(field, raw, false, FieldPredicate::Species);
            }
            F::FamilyId => self.parse_num(raw, parse_u32, FieldPredicate::FamilyId)?,
            F::Family => return self.parse_family_field_expr(raw),
            F::ClusterId => self.parse_num(raw, parse_cluster_id, FieldPredicate::ClusterId)?,
            F::SeqId => self.parse_num(raw, parse_seq_id, FieldPredicate::SeqId)?,
            F::Accession => {
                return self.parse_str_expr(field, raw, false, FieldPredicate::Accession);
            }
            F::Gene => return self.parse_str_expr(field, raw, false, FieldPredicate::Gene),
            F::Ec => return self.parse_str_expr(field, raw, false, FieldPredicate::Ec),
            F::Location => self.parse_location_predicate(raw)?,
            F::Description => {
                return self.parse_str_expr(field, raw, false, FieldPredicate::Description);
            }
            F::Pe => self.parse_num(raw, parse_pe_u8, FieldPredicate::Pe)?,
            F::Reviewed => self.parse_bool(raw, FieldPredicate::Reviewed)?,
            F::Has3d => self.parse_has_3d_field(raw)?,
            F::ChainCount => self.parse_num(raw, parse_u32, FieldPredicate::ChainCount)?,
            F::Tier => self.parse_pfam_tier_predicate(raw)?,
            F::Arch => return self.parse_domain_arch_expr(raw),
            F::ClusterSize => self.parse_num(raw, parse_u32, FieldPredicate::ClusterSize)?,
            F::CentroidLen => self.parse_num(raw, parse_u16, FieldPredicate::CentroidLen)?,
            F::ConservedPct => {
                FieldPredicate::ConservedPct(self.parse_float_predicate(field, raw)?)
            }
            F::Len => self.parse_num(raw, parse_u16, FieldPredicate::SeqLen)?,
            F::PctId => self.parse_num(raw, parse_percentage, FieldPredicate::PctId)?,
            F::Cov => self.parse_num(raw, parse_percentage, FieldPredicate::Cov)?,
            F::IsCentroid => self.parse_bool(raw, FieldPredicate::IsCentroid)?,
            F::TmHelices => self.parse_num(raw, parse_u8, FieldPredicate::TmHelices)?,
            F::HasSignalPeptide => self.parse_bool(raw, FieldPredicate::HasSignalPeptide)?,
            F::CoiledCoils => self.parse_num(raw, parse_u8, FieldPredicate::CoiledCoils)?,
            F::LongestIdr => self.parse_num(raw, parse_u16, FieldPredicate::LongestIdr)?,
            F::HasIntactNTerm => self.parse_bool(raw, FieldPredicate::HasIntactNTerm)?,
            F::HasIntactCTerm => self.parse_bool(raw, FieldPredicate::HasIntactCTerm)?,
            F::Motif => self.parse_motif_predicate(raw, false)?,
            F::NTermGravy => self.parse_term(field, raw, Tk::NTerm, Tmk::Gravy)?,
            F::CTermGravy => self.parse_term(field, raw, Tk::CTerm, Tmk::Gravy)?,
            F::NTermCharge => self.parse_term(field, raw, Tk::NTerm, Tmk::NetChargePh74)?,
            F::CTermCharge => self.parse_term(field, raw, Tk::CTerm, Tmk::NetChargePh74)?,
            F::Source => self.parse_structure_source_predicate(raw)?,
            F::License => self.parse_structure_license_predicate(raw)?,
            F::Cofactor => self.parse_structure_cofactor_predicate(raw)?,
            F::Motif3di => self.parse_motif_predicate(raw, true)?,
            F::Triad => self.parse_constellation_predicate(raw)?,
            F::Pi
            | F::Charge
            | F::Gravy
            | F::Cys
            | F::CysPct
            | F::AromaticPct
            | F::TrpTyr
            | F::SeqEntropy
            | F::Mw
            | F::AliphaticIndex
            | F::Pro
            | F::ProPct
            | F::A280
            | F::Fcr
            | F::MaxHydro19
            | F::Plddt
            | F::MinPlddt
            | F::BFactor
            | F::MaxBFactor
            | F::Resolution
            | F::Conformations
            | F::HelixPct
            | F::SheetPct
            | F::CoilPct
            | F::HingeResidues
            | F::HingeRmsd => {
                unreachable!("handled above via biophysics_metric/structure_3d_metric")
            }
        };
        Ok(FilterExpr::Pred(pred))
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

    fn parse_str_expr<W>(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
        default_contains: bool,
        wrap: W,
    ) -> anyhow::Result<FilterExpr>
    where
        W: Fn(super::ast::StringMatchPredicate) -> FieldPredicate,
    {
        self.parse_string_predicate_expr(field, field_raw, default_contains, wrap)
    }

    fn parse_bool<W>(&mut self, field_raw: &'a str, wrap: W) -> anyhow::Result<FieldPredicate>
    where
        W: FnOnce(BoolPredicate) -> FieldPredicate,
    {
        Ok(wrap(self.parse_bool_predicate(field_raw)?))
    }

    fn parse_has_3d_field(&mut self, field_raw: &'a str) -> anyhow::Result<FieldPredicate> {
        let bp = self.parse_bool_predicate(field_raw)?;
        Ok(FieldPredicate::Has3d(
            Polarized::<ConformationFilter>::from_bool_predicate(bp),
        ))
    }

    fn parse_family_field_expr(&mut self, field_raw: &'a str) -> anyhow::Result<FilterExpr> {
        if self.next_value_looks_numeric_only() {
            let np = self.parse_numeric_predicate(field_raw, parse_u32)?;
            Ok(FilterExpr::Pred(FieldPredicate::FamilyId(np)))
        } else {
            self.parse_string_predicate_expr(
                CanonicalFilterField::Family,
                field_raw,
                false,
                FieldPredicate::FamilyName,
            )
        }
    }

    fn parse_float_predicate(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
    ) -> anyhow::Result<super::ast::NumericPredicate<f32>> {
        let domain = field.capabilities().float_domain;
        self.parse_numeric_predicate(field_raw, |f, r, off| parse_field_f32(domain, f, r, off))
    }

    fn parse_term(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
        terminus: TerminusKind,
        metric: TerminalMetricKind,
    ) -> anyhow::Result<FieldPredicate> {
        self.parse_terminal_biophysics_predicate(field, field_raw, terminus, metric)
    }

    fn parse_s3d_float(
        &mut self,
        field: CanonicalFilterField,
        field_raw: &'a str,
        metric: Structure3dMetric,
    ) -> anyhow::Result<FieldPredicate> {
        let pred = self.parse_float_predicate(field, field_raw)?;
        Ok(FieldPredicate::Structure3d { metric, pred })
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

pub(in crate::dsl::parser) fn parse_expr_from_cursor(
    tokens: &[SpannedToken<'_>],
    idx: &mut usize,
) -> anyhow::Result<FilterExpr> {
    let mut parser = Parser {
        tokens,
        idx: *idx,
        node_count: 0,
        scope: FilterScope::Root,
    };
    let expr = parser.parse_expr(0)?;
    *idx = parser.idx;
    Ok(expr)
}

fn parse_token_slice(tokens: &[SpannedToken<'_>]) -> anyhow::Result<FilterExpr> {
    if tokens.is_empty() {
        return Ok(FilterExpr::All);
    }
    let mut parser = Parser::new(tokens);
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
        parse_token_slice(&tokens)
    }

    /// Parses an optional `WHERE` string (`None` or empty -> `Ok(FilterExpr::All)`).
    pub fn parse_opt(where_clause: Option<&str>) -> anyhow::Result<Self> {
        match where_clause {
            Some(s) => Self::parse(s),
            None => Ok(Self::All),
        }
    }
}
