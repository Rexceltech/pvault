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
use pvault_core::biophysics::BiophysicsMetric;

use super::ast::{FieldPredicate, FilterExpr, MAX_EXPR_DEPTH, MAX_EXPR_NODES, Structure3dMetric};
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
        let field_lower = field_raw.to_ascii_lowercase();
        match field_lower.as_str() {
            // Tier 0
            "tax_id" | "taxid" | "taxon" => {
                let np = self.parse_numeric_predicate(field_raw, parse_tax_id)?;
                Ok(FieldPredicate::TaxId(np))
            }
            "clade" | "clade_id" | "lineage" => self.parse_clade_predicate(field_raw),
            "species" | "organism" => {
                let sp = self.parse_string_predicate(field_raw, true)?;
                Ok(FieldPredicate::Species(sp))
            }
            "family_id" => {
                let np = self.parse_numeric_predicate(field_raw, parse_u32)?;
                Ok(FieldPredicate::FamilyId(np))
            }
            "family" | "pfam" => {
                if self.next_value_looks_numeric_only() {
                    let np = self.parse_numeric_predicate(field_raw, parse_u32)?;
                    Ok(FieldPredicate::FamilyId(np))
                } else {
                    let sp = self.parse_string_predicate(field_raw, false)?;
                    Ok(FieldPredicate::FamilyName(sp))
                }
            }
            "cluster_id" | "cluster" => {
                let np = self.parse_numeric_predicate(field_raw, parse_cluster_id)?;
                Ok(FieldPredicate::ClusterId(np))
            }
            "seq_id" | "seq" => {
                let np = self.parse_numeric_predicate(field_raw, parse_seq_id)?;
                Ok(FieldPredicate::SeqId(np))
            }
            "accession" | "acc" | "id" => {
                let sp = self.parse_string_predicate(field_raw, false)?;
                Ok(FieldPredicate::Accession(sp))
            }
            "gene" | "gene_name" | "gn" => {
                let sp = self.parse_string_predicate(field_raw, false)?;
                Ok(FieldPredicate::Gene(sp))
            }
            "pe" | "protein_existence" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pe_u8)?;
                Ok(FieldPredicate::Pe(np))
            }
            "reviewed" | "swissprot" | "is_reviewed" => {
                let b = self.parse_bool_predicate(field_raw)?;
                Ok(FieldPredicate::Reviewed(b))
            }
            "has_3d" | "has3d" => {
                let b = self.parse_bool_predicate(field_raw)?;
                Ok(FieldPredicate::Has3d(ConformationFilter::from_bool(b)))
            }
            "tier" | "pfam_tier" => self.parse_pfam_tier_predicate(field_raw),

            // Tier 1
            "cluster_size" | "member_count" | "members" => {
                let np = self.parse_numeric_predicate(field_raw, parse_u32)?;
                Ok(FieldPredicate::ClusterSize(np))
            }
            "centroid_len" => {
                let np = self.parse_numeric_predicate(field_raw, parse_u16)?;
                Ok(FieldPredicate::CentroidLen(np))
            }
            "conserved_pct" | "conservation_pct" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::ConservedPct(np))
            }

            // Tier 2
            "len" | "seq_len" | "length" => {
                let np = self.parse_numeric_predicate(field_raw, parse_u16)?;
                Ok(FieldPredicate::SeqLen(np))
            }
            "pct_id" | "pct_id_to_centroid" | "identity" => {
                let np = self.parse_numeric_predicate(field_raw, parse_percentage)?;
                Ok(FieldPredicate::PctId(np))
            }
            "cov" | "cov_to_centroid" | "coverage" => {
                let np = self.parse_numeric_predicate(field_raw, parse_percentage)?;
                Ok(FieldPredicate::Cov(np))
            }
            "is_centroid" | "centroid" => {
                let b = self.parse_bool_predicate(field_raw)?;
                Ok(FieldPredicate::IsCentroid(b))
            }

            // Tier 3B (.p3d 3D Structure) & Tier 3A (1D Biophysics & PROSITE Motifs)
            _ => self.parse_tier3b_field_predicate(&field_lower, field_raw, field_offset),
        }
    }

    fn parse_tier3b_field_predicate(
        &mut self,
        field_lower: &str,
        field_raw: &'a str,
        field_offset: usize,
    ) -> anyhow::Result<FieldPredicate> {
        match field_lower {
            "source" | "structure_source" => self.parse_structure_source_predicate(field_raw),
            "license" | "license_3d" | "structure_license" => {
                self.parse_structure_license_predicate(field_raw)
            }
            "plddt" | "mean_plddt" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::Plddt,
                    pred: np,
                })
            }
            "min_plddt" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::MinPlddt,
                    pred: np,
                })
            }
            "resolution" | "res" => {
                let np = self.parse_numeric_predicate(field_raw, parse_positive_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::Resolution,
                    pred: np,
                })
            }
            "conformations" | "conf_count" | "num_conformations" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::Conformations,
                    pred: np,
                })
            }
            "helix_pct" | "helix" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HelixPct,
                    pred: np,
                })
            }
            "sheet_pct" | "sheet" | "strand_pct" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::SheetPct,
                    pred: np,
                })
            }
            "coil_pct" | "coil" | "loop_pct" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::CoilPct,
                    pred: np,
                })
            }
            "hinge_residues" | "hinge_count" => {
                let np = self.parse_numeric_predicate(field_raw, parse_non_negative_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeResidues,
                    pred: np,
                })
            }
            "hinge_rmsd" | "conf_rmsd" => {
                let np = self.parse_numeric_predicate(field_raw, parse_non_negative_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeRmsd,
                    pred: np,
                })
            }
            "motif_3di" | "3di" | "state_3di" | "struct_motif" => {
                self.parse_motif_predicate(field_raw, true)
            }
            _ => self.parse_tier3a_field_predicate(field_lower, field_raw, field_offset),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "maps all 14 biophysics metric aliases plus motif predicates"
    )]
    fn parse_tier3a_field_predicate(
        &mut self,
        field_lower: &str,
        field_raw: &'a str,
        field_offset: usize,
    ) -> anyhow::Result<FieldPredicate> {
        match field_lower {
            "motif" | "prosite" | "pattern" | "elm" | "slim" => {
                self.parse_motif_predicate(field_raw, false)
            }
            "pi" | "isoelectric_point" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::IsoelectricPoint,
                    pred: np,
                })
            }
            "charge" | "net_charge" | "charge_ph74" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::NetChargePh74,
                    pred: np,
                })
            }
            "gravy" | "hydropathy" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::Gravy,
                    pred: np,
                })
            }
            "cys" | "cysteines" | "cys_count" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::CysCount,
                    pred: np,
                })
            }
            "cys_pct" | "cysteine_pct" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::CysPct,
                    pred: np,
                })
            }
            "aromatic_pct" | "aromaticity" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::AromaticPct,
                    pred: np,
                })
            }
            "trp_tyr" | "wy_count" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::TrpTyrCount,
                    pred: np,
                })
            }
            "seq_entropy" | "entropy" | "composition_entropy" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::ShannonEntropyBits,
                    pred: np,
                })
            }
            "mw" | "mol_weight" | "da" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::MolecularWeightDa,
                    pred: np,
                })
            }
            "aliphatic_index" | "aliphatic" | "ai" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::AliphaticIndex,
                    pred: np,
                })
            }
            "pro" | "prolines" | "pro_count" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::ProCount,
                    pred: np,
                })
            }
            "a280" | "uv280" | "ext_coeff_280" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::Uv280Extinction,
                    pred: np,
                })
            }
            "fcr" | "charged_fraction" | "charged_pct" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::FractionChargedResidues,
                    pred: np,
                })
            }
            "max_hydro_19" | "tm_hydropathy" | "max_hydro" | "hydro_window_19" => {
                let np = self.parse_numeric_predicate(field_raw, parse_f32)?;
                Ok(FieldPredicate::Biophysics1d {
                    metric: BiophysicsMetric::MaxHydropathyWindow19,
                    pred: np,
                })
            }
            _ => anyhow::bail!(
                "Unknown filter field '{field_raw}' at byte offset {field_offset}. Supported fields: tax_id, clade, clade_id, species, family, tier, cluster_id, seq_id, accession, gene, pe, reviewed, has_3d, cluster_size, centroid_len, conserved_pct, len, pct_id, cov, is_centroid, motif, mw, aliphatic_index, pi, charge, gravy, cys, cys_pct, pro, aromatic_pct, trp_tyr, a280, fcr, max_hydro_19, seq_entropy, plddt, min_plddt, resolution, source, license, conformations, motif_3di, hinge_residues, hinge_rmsd, helix_pct, sheet_pct, coil_pct"
            ),
        }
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
