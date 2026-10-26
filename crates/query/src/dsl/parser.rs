//! Bounded Single-Pass Lexer & Recursive-Descent Parser for the 4-Tier Filter Mini-DSL (`pvault_query::dsl::parser`).
//!
//! Enforces `INV-DSL-BOUNDED`:
//! - Maximum input length: [`MAX_WHERE_LEN`] (`8,192` bytes)
//! - Maximum recursion depth: [`MAX_EXPR_DEPTH`] (`32`)
//! - Maximum total AST nodes/elements: [`MAX_EXPR_NODES`] (`256`)
#![expect(
    clippy::too_many_lines,
    clippy::manual_let_else,
    reason = "Single-pass tokenizer and 26-field recursive-descent dispatcher are most readable when cohesive"
)]

use pvault_core::biophysics::BiophysicsMetric;
use pvault_core::search::PrositePattern;
use pvault_core::types::{ClusterId, Percentage, SeqId, StructureSource, TaxId};

use super::ast::{
    CompOp, FieldPredicate, FilterExpr, MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_WHERE_LEN,
    NumericPredicate, PredicatePolarity, StringMatchPredicate, Structure3dMetric,
};
use crate::service::ConformationFilter;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token<'a> {
    Ident(&'a str),
    Quoted(&'a str),
    Handle(&'a str),
    Number(&'a str),
    LParen,
    RParen,
    Comma,
    DotDot,
    DotDotEq,
    Op(CompOp),
    TildeEq,
    CaretEq,
}

#[derive(Clone, Copy, Debug)]
struct SpannedToken<'a> {
    tok: Token<'a>,
    offset: usize,
}

fn tokenize(input: &str) -> anyhow::Result<Vec<SpannedToken<'_>>> {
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
        match b {
            b'(' => {
                out.push(SpannedToken {
                    tok: Token::LParen,
                    offset: start,
                });
                pos += 1;
            }
            b')' => {
                out.push(SpannedToken {
                    tok: Token::RParen,
                    offset: start,
                });
                pos += 1;
            }
            b',' => {
                out.push(SpannedToken {
                    tok: Token::Comma,
                    offset: start,
                });
                pos += 1;
            }
            b'.' if pos + 1 < len && bytes[pos + 1] == b'.' => {
                if pos + 2 < len && bytes[pos + 2] == b'=' {
                    out.push(SpannedToken {
                        tok: Token::DotDotEq,
                        offset: start,
                    });
                    pos += 3;
                } else {
                    out.push(SpannedToken {
                        tok: Token::DotDot,
                        offset: start,
                    });
                    pos += 2;
                }
            }
            b'=' => {
                if pos + 1 < len && bytes[pos + 1] == b'=' {
                    pos += 2;
                } else {
                    pos += 1;
                }
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Eq),
                    offset: start,
                });
            }
            b'!' if pos + 1 < len && bytes[pos + 1] == b'=' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Ne),
                    offset: start,
                });
                pos += 2;
            }
            b'<' if pos + 1 < len && bytes[pos + 1] == b'>' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Ne),
                    offset: start,
                });
                pos += 2;
            }
            b'<' if pos + 1 < len && bytes[pos + 1] == b'=' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Le),
                    offset: start,
                });
                pos += 2;
            }
            b'<' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Lt),
                    offset: start,
                });
                pos += 1;
            }
            b'>' if pos + 1 < len && bytes[pos + 1] == b'=' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Ge),
                    offset: start,
                });
                pos += 2;
            }
            b'>' => {
                out.push(SpannedToken {
                    tok: Token::Op(CompOp::Gt),
                    offset: start,
                });
                pos += 1;
            }
            b'~' if pos + 1 < len && bytes[pos + 1] == b'=' => {
                out.push(SpannedToken {
                    tok: Token::TildeEq,
                    offset: start,
                });
                pos += 2;
            }
            b'^' if pos + 1 < len && bytes[pos + 1] == b'=' => {
                out.push(SpannedToken {
                    tok: Token::CaretEq,
                    offset: start,
                });
                pos += 2;
            }
            b'@' => {
                pos += 1;
                let h_start = pos;
                while pos < len
                    && (bytes[pos].is_ascii_alphanumeric()
                        || bytes[pos] == b'_'
                        || bytes[pos] == b'-')
                {
                    pos += 1;
                }
                if pos == h_start {
                    anyhow::bail!(
                        "Empty handle reference '@' at byte offset {start} (expected e.g. '@h_0001')"
                    );
                }
                out.push(SpannedToken {
                    tok: Token::Handle(&input[h_start..pos]),
                    offset: start,
                });
            }
            b'\'' | b'"' => {
                let quote = b;
                pos += 1;
                let str_start = pos;
                while pos < len && bytes[pos] != quote {
                    pos += 1;
                }
                if pos >= len {
                    anyhow::bail!("Unterminated string literal starting at byte offset {start}");
                }
                let content = &input[str_start..pos];
                pos += 1;
                out.push(SpannedToken {
                    tok: Token::Quoted(content),
                    offset: start,
                });
            }
            b'-' | b'+' | b'0'..=b'9' => {
                if (b == b'-' || b == b'+') && (pos + 1 >= len || !bytes[pos + 1].is_ascii_digit())
                {
                    anyhow::bail!(
                        "Unexpected character '{}' at byte offset {start}",
                        char::from(b)
                    );
                }
                pos += 1;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                // Check for decimal fraction (not followed by another '.' which is a range `..`)
                if pos + 1 < len
                    && bytes[pos] == b'.'
                    && bytes[pos + 1] != b'.'
                    && bytes[pos + 1].is_ascii_digit()
                {
                    pos += 1;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                }
                // If immediately followed by alphabetic/underscore (e.g. `9606_HUMAN` or `3di` or `PF00001`),
                // treat as identifier if it didn't start with a sign.
                if b != b'-'
                    && b != b'+'
                    && pos < len
                    && (bytes[pos].is_ascii_alphabetic()
                        || bytes[pos] == b'_'
                        || bytes[pos] == b'/')
                {
                    while pos < len
                        && (bytes[pos].is_ascii_alphanumeric()
                            || matches!(bytes[pos], b'_' | b'-' | b'.' | b'/' | b'%'))
                    {
                        pos += 1;
                    }
                    out.push(SpannedToken {
                        tok: Token::Ident(&input[start..pos]),
                        offset: start,
                    });
                } else {
                    out.push(SpannedToken {
                        tok: Token::Number(&input[start..pos]),
                        offset: start,
                    });
                }
            }
            _ if b.is_ascii_alphabetic() || b == b'_' || b == b'*' => {
                pos += 1;
                if b != b'*' {
                    while pos < len
                        && (bytes[pos].is_ascii_alphanumeric()
                            || matches!(bytes[pos], b'_' | b'-' | b'/' | b'%'))
                    {
                        // Stop before `..` range token
                        if bytes[pos] == b'.' && pos + 1 < len && bytes[pos + 1] == b'.' {
                            break;
                        }
                        pos += 1;
                    }
                }
                out.push(SpannedToken {
                    tok: Token::Ident(&input[start..pos]),
                    offset: start,
                });
            }
            _ => {
                anyhow::bail!(
                    "Unexpected character '{}' at byte offset {start}",
                    char::from(b)
                );
            }
        }
    }

    Ok(out)
}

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
                match self.next() {
                    Some(SpannedToken {
                        tok: Token::LParen, ..
                    }) => {}
                    _ => anyhow::bail!("Expected '(' after '{ident}' at byte offset {}", sp.offset),
                }
                let inner = self.parse_expr(depth + 1)?;
                match self.next() {
                    Some(SpannedToken {
                        tok: Token::RParen, ..
                    }) => Ok(FilterExpr::ClustersOf(Box::new(inner))),
                    _ => anyhow::bail!(
                        "Expected closing ')' for '{ident}(...)' starting at byte offset {}",
                        sp.offset
                    ),
                }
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
            "has_3d" | "has3d" => {
                let b = self.parse_bool_predicate(field_raw)?;
                Ok(FieldPredicate::Has3d(ConformationFilter::from_bool(b)))
            }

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

            // Tier 3B (.p3d 3D Structure)
            "source" | "structure_source" => self.parse_structure_source_predicate(field_raw),
            "plddt" | "mean_plddt" => {
                let np = self.parse_numeric_predicate(field_raw, parse_pct_f32)?;
                Ok(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::Plddt,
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

            // Tier 3A (1D Biophysics & PROSITE Sequence Motifs)
            "motif" | "prosite" | "pattern" => self.parse_motif_predicate(field_raw, false),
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
            _ => anyhow::bail!(
                "Unknown filter field '{field_raw}' at byte offset {field_offset}. Supported fields: tax_id, species, family, cluster_id, seq_id, accession, has_3d, cluster_size, centroid_len, conserved_pct, len, pct_id, cov, is_centroid, motif, mw, aliphatic_index, pi, charge, gravy, cys, cys_pct, aromatic_pct, trp_tyr, seq_entropy, plddt, resolution, source, conformations, motif_3di, hinge_residues, hinge_rmsd, helix_pct, sheet_pct, coil_pct"
            ),
        }
    }

    fn next_value_looks_numeric_only(&self) -> bool {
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

    fn parse_bool_predicate(&mut self, field_name: &str) -> anyhow::Result<bool> {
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
        let lo_str = match lo_sp.tok {
            Token::Number(s) | Token::Ident(s) | Token::Quoted(s) => s,
            _ => anyhow::bail!(
                "Expected numeric range start for '{field_name}' at byte offset {}",
                lo_sp.offset
            ),
        };
        let min = parse_val(field_name, lo_str, lo_sp.offset)?;
        match self.next() {
            Some(SpannedToken {
                tok: Token::DotDot | Token::DotDotEq,
                ..
            }) => {}
            _ => anyhow::bail!(
                "Expected '..' or '..=' in range predicate for '{field_name}' after byte offset {}",
                lo_sp.offset
            ),
        }
        let hi_sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected range end after '..' for '{field_name}' at byte offset {}",
                lo_sp.offset
            )
        })?;
        let hi_str = match hi_sp.tok {
            Token::Number(s) | Token::Ident(s) | Token::Quoted(s) => s,
            _ => anyhow::bail!(
                "Expected numeric range end for '{field_name}' at byte offset {}",
                hi_sp.offset
            ),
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

    fn parse_numeric_predicate<T, F>(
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
                self.next();
                let mut values = Vec::new();
                loop {
                    let item_sp = self.next().ok_or_else(|| {
                        anyhow::anyhow!(
                            "Unclosed 'IN (...)' list for '{field_name}' starting at byte offset {in_off}"
                        )
                    })?;
                    let val_str = match item_sp.tok {
                        Token::Number(s) | Token::Ident(s) | Token::Quoted(s) => s,
                        _ => anyhow::bail!(
                            "Expected numeric value in '{field_name} IN (...)' at byte offset {}",
                            item_sp.offset
                        ),
                    };
                    self.bump_nodes(1, item_sp.offset)?;
                    values.push(parse_val(field_name, val_str, item_sp.offset)?);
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
                return Ok(NumericPredicate::InSet { values, polarity });
            }

            let lo_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected range start after 'IN' for '{field_name}' at byte offset {in_off}"
                )
            })?;
            return self.parse_dotdot_range(field_name, lo_sp, polarity, &parse_val);
        }

        if let Some(bet_off) = self.consume_ident_eq("BETWEEN") {
            let lo_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected lower bound after 'BETWEEN' for '{field_name}' at byte offset {bet_off}"
                )
            })?;
            let lo_str = match lo_sp.tok {
                Token::Number(s) | Token::Ident(s) => s,
                _ => anyhow::bail!(
                    "Expected numeric lower bound for '{field_name}' at byte offset {}",
                    lo_sp.offset
                ),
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
            let hi_str = match hi_sp.tok {
                Token::Number(s) | Token::Ident(s) => s,
                _ => anyhow::bail!(
                    "Expected numeric upper bound for '{field_name}' at byte offset {}",
                    hi_sp.offset
                ),
            };
            let max = parse_val(field_name, hi_str, hi_sp.offset)?;
            if min > max {
                anyhow::bail!(
                    "Invalid BETWEEN range for '{field_name}' at byte offset {}: min > max",
                    lo_sp.offset
                );
            }
            return Ok(NumericPredicate::Between { min, max, polarity });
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
        let val_str = match val_sp.tok {
            Token::Number(s) | Token::Ident(s) | Token::Quoted(s) => s,
            _ => anyhow::bail!(
                "Expected numeric value for field '{field_name}' at byte offset {}, found {:?}",
                val_sp.offset,
                val_sp.tok
            ),
        };
        let val = parse_val(field_name, val_str, val_sp.offset)?;
        Ok(NumericPredicate::Compare { op, val })
    }

    fn parse_string_predicate(
        &mut self,
        field_name: &str,
        default_eq_is_contains: bool,
    ) -> anyhow::Result<StringMatchPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }

        if let Some(in_off) = self.consume_ident_eq("IN") {
            match self.next() {
                Some(SpannedToken {
                    tok: Token::LParen, ..
                }) => {}
                _ => anyhow::bail!(
                    "Expected '(' after 'IN' for string field '{field_name}' at byte offset {in_off}"
                ),
            }
            let mut values = Vec::new();
            loop {
                let item_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unclosed 'IN (...)' list for '{field_name}' starting at byte offset {in_off}"
                    )
                })?;
                let s = extract_string_token(field_name, item_sp)?;
                self.bump_nodes(1, item_sp.offset)?;
                values.push(s);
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
            return Ok(StringMatchPredicate::InSet { values, polarity });
        }

        if self.consume_ident_eq("CONTAINS").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected string value after 'CONTAINS' for '{field_name}'")
            })?;
            let needle = extract_string_token(field_name, val_sp)?;
            return Ok(StringMatchPredicate::Contains { needle, polarity });
        }

        if self.consume_ident_eq("STARTS_WITH").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected string value after 'STARTS_WITH' for '{field_name}'")
            })?;
            let prefix = extract_string_token(field_name, val_sp)?;
            return Ok(StringMatchPredicate::Prefix { prefix, polarity });
        }

        if self.consume_ident_eq("LIKE").is_some() || self.consume_ident_eq("ILIKE").is_some() {
            let val_sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected pattern after 'LIKE' for '{field_name}'")
            })?;
            let raw_pat = extract_string_token(field_name, val_sp)?;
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
            Token::TildeEq => {
                let val_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!("Expected string value after '~=' for '{field_name}'")
                })?;
                let needle = extract_string_token(field_name, val_sp)?;
                Ok(StringMatchPredicate::Contains {
                    needle,
                    polarity: PredicatePolarity::Positive,
                })
            }
            Token::CaretEq => {
                let val_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!("Expected string value after '^=' for '{field_name}'")
                })?;
                let prefix = extract_string_token(field_name, val_sp)?;
                Ok(StringMatchPredicate::Prefix {
                    prefix,
                    polarity: PredicatePolarity::Positive,
                })
            }
            Token::Op(op @ (CompOp::Eq | CompOp::Ne)) => {
                let val_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Expected string value after '{}' for '{field_name}'",
                        op.as_str()
                    )
                })?;
                let s = extract_string_token(field_name, val_sp)?;
                let pol = if op == CompOp::Eq {
                    PredicatePolarity::Positive
                } else {
                    PredicatePolarity::Negated
                };
                if s.contains('%') || s.contains('*') {
                    let norm = s.replace('*', "%");
                    return Ok(classify_like_pattern(&norm, pol));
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

    fn parse_structure_source_predicate(
        &mut self,
        field_name: &str,
    ) -> anyhow::Result<FieldPredicate> {
        let mut polarity = PredicatePolarity::Positive;
        if self.consume_ident_eq("NOT").is_some() {
            polarity = PredicatePolarity::Negated;
        }
        if let Some(in_off) = self.consume_ident_eq("IN") {
            match self.next() {
                Some(SpannedToken {
                    tok: Token::LParen, ..
                }) => {}
                _ => anyhow::bail!(
                    "Expected '(' after 'IN' for '{field_name}' at byte offset {in_off}"
                ),
            }
            let mut sources = Vec::new();
            loop {
                let item_sp = self.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unclosed 'IN (...)' list for '{field_name}' starting at byte offset {in_off}"
                    )
                })?;
                let raw = extract_string_token(field_name, item_sp)?;
                self.bump_nodes(1, item_sp.offset)?;
                let src = parse_structure_source_str(&raw, item_sp.offset)?;
                if !sources.contains(&src) {
                    sources.push(src);
                }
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
        let src = parse_structure_source_str(&raw, val_sp.offset)?;
        let pol = if op == CompOp::Eq {
            PredicatePolarity::Positive
        } else {
            PredicatePolarity::Negated
        };
        Ok(FieldPredicate::StructureSource {
            sources: vec![src],
            polarity: pol,
        })
    }

    fn parse_motif_predicate(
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
            Token::Quoted(_) | Token::Ident(_) if negated => op_sp,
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

        let raw = match val_sp.tok {
            Token::Quoted(s) | Token::Ident(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "Empty motif pattern for field '{field_name}' at byte offset {}",
                        val_sp.offset
                    );
                }
                trimmed.to_owned()
            }
            _ => anyhow::bail!(
                "Expected string or pattern literal for motif field '{field_name}' at byte offset {}, found {:?}",
                val_sp.offset,
                val_sp.tok
            ),
        };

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
                pattern,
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
                pattern,
                raw,
                polarity,
            })
        }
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

fn parse_structure_source_str(raw: &str, offset: usize) -> anyhow::Result<StructureSource> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pdb" | "experimental" | "xray" | "cryoem" | "nmr" => Ok(StructureSource::Experimental),
        "afdb" | "af2" | "af3" | "alphafold" | "boltz2" | "boltz" => {
            Ok(StructureSource::Af3OrBoltz2)
        }
        "esmatlas" | "esmfold" | "esm" => Ok(StructureSource::EsmFold),
        _ => anyhow::bail!(
            "Unknown structure source '{raw}' at byte offset {offset} (expected 'pdb', 'afdb'/'af3'/'boltz2', or 'esmatlas'/'esmfold')"
        ),
    }
}

fn parse_u32(field: &str, raw: &str, offset: usize) -> anyhow::Result<u32> {
    raw.parse::<u32>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid unsigned integer '{raw}' for field '{field}' at byte offset {offset}"
        )
    })
}

fn parse_u16(field: &str, raw: &str, offset: usize) -> anyhow::Result<u16> {
    raw.parse::<u16>().map_err(|_| {
        anyhow::anyhow!(
            "Invalid 16-bit integer '{raw}' (0..=65535) for field '{field}' at byte offset {offset}"
        )
    })
}

fn parse_tax_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<TaxId> {
    let n = parse_u32(field, raw, offset)?;
    TaxId::new(n).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid TaxId '{raw}' for field '{field}' at byte offset {offset} (must be > 0)"
        )
    })
}

fn parse_cluster_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<ClusterId> {
    let stripped = raw.strip_prefix("cluster_").unwrap_or(raw);
    let n = parse_u32(field, stripped, offset)?;
    ClusterId::new(n).ok_or_else(|| {
        anyhow::anyhow!("Invalid ClusterId '{raw}' for field '{field}' at byte offset {offset}")
    })
}

fn parse_seq_id(field: &str, raw: &str, offset: usize) -> anyhow::Result<SeqId> {
    let stripped = raw.strip_prefix("seq_").unwrap_or(raw);
    let n = parse_u32(field, stripped, offset)?;
    SeqId::new(n).ok_or_else(|| {
        anyhow::anyhow!("Invalid SeqId '{raw}' for field '{field}' at byte offset {offset}")
    })
}

fn parse_percentage(field: &str, raw: &str, offset: usize) -> anyhow::Result<Percentage> {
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

fn parse_pct_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if !(0.0..=100.0).contains(&v) {
        anyhow::bail!(
            "Percentage value '{raw}' out of bounds (expected 0.0..=100.0) for field '{field}' at byte offset {offset}"
        );
    }
    Ok(v)
}

fn parse_positive_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if v <= 0.0 {
        anyhow::bail!("Value '{raw}' must be > 0.0 for field '{field}' at byte offset {offset}");
    }
    Ok(v)
}

fn parse_non_negative_f32(field: &str, raw: &str, offset: usize) -> anyhow::Result<f32> {
    let v = parse_f32(field, raw, offset)?;
    if v < 0.0 {
        anyhow::bail!("Value '{raw}' must be >= 0.0 for field '{field}' at byte offset {offset}");
    }
    Ok(v)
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
