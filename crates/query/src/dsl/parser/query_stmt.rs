//! Declarative `QueryStatement` Frontend Grammar (`FROM ... [UNION ...] [WHERE ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [SELECT ...]`).

use crate::dsl::ast::{
    CanonicalFilterField, FilterBiophysicsMode, FilterDescriptionPolicy, FilterExpr,
    FilterRecordProjection, FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS,
};

use super::lexer::{SpannedToken, Token, tokenize};
use super::parse_token_slice;

/// Target universe of a [`QueryStatement`] `FROM` clause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryFromTarget {
    /// `.p3d` structural chain universe (`FROM structures` or `FROM p3d`).
    Structures,
    /// One or more `.pvault` sequence vaults (`FROM sprot`, `FROM sprot UNION pfam_a`, `FROM all`).
    Vaults(Vec<String>),
}

/// Column selection specification of a [`QueryStatement`] `SELECT` clause.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum QuerySelectSpec {
    /// Wildcard or omitted `SELECT`: return standard full record projection.
    #[default]
    All,
    /// Explicit validated column projection list (`SELECT accession, len, gravy`).
    Columns(Vec<String>),
}

/// Parsed declarative query statement lowered cleanly to [`FilterExpr`], [`FilterSortChain`],
/// pagination bounds, and [`FilterRecordProjection`].
#[derive(Clone, Debug, PartialEq)]
pub struct QueryStatement {
    pub from: QueryFromTarget,
    pub where_expr: FilterExpr,
    pub order_by: Option<FilterSortChain>,
    pub limit: Option<u16>,
    pub offset: Option<u64>,
    pub select: QuerySelectSpec,
    pub projection: FilterRecordProjection,
}

impl QueryStatement {
    /// Parses a declarative query statement:
    /// `FROM <target> [UNION <target> ...] [WHERE <filter_expr>] [ORDER BY <sort_chain>] [LIMIT <u16>] [OFFSET <u64>] [SELECT <field_list>]`
    /// (also accepting leading `SELECT <field_list> FROM ...` and optional trailing `;`).
    pub fn parse(input: &str) -> anyhow::Result<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty query statement (expected 'FROM <target> ...')");
        }
        let tokens = tokenize(trimmed)?;
        let mut cursor = StmtCursor::new(&tokens);

        let mut select_opt: Option<QuerySelectSpec> = None;
        if cursor.consume_kw("SELECT").is_some() {
            select_opt = Some(cursor.parse_select_clause()?);
        }

        let Some(from_off) = cursor.consume_kw("FROM") else {
            let found = cursor
                .peek()
                .map_or_else(|| "end of input".to_owned(), |t| format!("{:?}", t.tok));
            anyhow::bail!("Expected 'FROM <target>' clause in query statement, found {found}");
        };
        let from = cursor.parse_from_clause(from_off)?;

        let mut where_opt: Option<FilterExpr> = None;
        let mut order_opt: Option<FilterSortChain> = None;
        let mut limit_opt: Option<u16> = None;
        let mut offset_opt: Option<u64> = None;

        while let Some(sp) = cursor.peek() {
            if matches!(sp.tok, Token::Semicolon) {
                cursor.next();
                if let Some(rem) = cursor.peek() {
                    anyhow::bail!(
                        "Unexpected trailing token {:?} after ';' at byte offset {}",
                        rem.tok,
                        rem.offset
                    );
                }
                break;
            }
            if cursor.consume_kw("WHERE").is_some() {
                if where_opt.is_some() {
                    anyhow::bail!("Duplicate 'WHERE' clause at byte offset {}", sp.offset);
                }
                where_opt = Some(cursor.parse_where_clause()?);
            } else if cursor.consume_kw("ORDER").is_some() {
                if order_opt.is_some() {
                    anyhow::bail!("Duplicate 'ORDER BY' clause at byte offset {}", sp.offset);
                }
                if cursor.consume_kw("BY").is_none() {
                    anyhow::bail!("Expected 'BY' after 'ORDER' at byte offset {}", sp.offset);
                }
                order_opt = Some(cursor.parse_order_by_clause(sp.offset)?);
            } else if cursor.consume_kw("LIMIT").is_some() {
                if limit_opt.is_some() {
                    anyhow::bail!("Duplicate 'LIMIT' clause at byte offset {}", sp.offset);
                }
                limit_opt = Some(cursor.parse_limit_clause(sp.offset)?);
            } else if cursor.consume_kw("OFFSET").is_some() {
                if offset_opt.is_some() {
                    anyhow::bail!("Duplicate 'OFFSET' clause at byte offset {}", sp.offset);
                }
                offset_opt = Some(cursor.parse_offset_clause(sp.offset)?);
            } else if cursor.consume_kw("SELECT").is_some() {
                if select_opt.is_some() {
                    anyhow::bail!("Duplicate 'SELECT' clause at byte offset {}", sp.offset);
                }
                select_opt = Some(cursor.parse_select_clause()?);
            } else {
                anyhow::bail!(
                    "Unexpected token {:?} at byte offset {} in query statement (expected WHERE, ORDER BY, LIMIT, OFFSET, or SELECT)",
                    sp.tok,
                    sp.offset
                );
            }
        }

        let select = select_opt.unwrap_or(QuerySelectSpec::All);
        let projection = lower_select_to_projection(&select);
        Ok(Self {
            from,
            where_expr: where_opt.unwrap_or(FilterExpr::All),
            order_by: order_opt,
            limit: limit_opt,
            offset: offset_opt,
            select,
            projection,
        })
    }
}

struct StmtCursor<'a> {
    tokens: &'a [SpannedToken<'a>],
    idx: usize,
}

impl<'a> StmtCursor<'a> {
    const fn new(tokens: &'a [SpannedToken<'a>]) -> Self {
        Self { tokens, idx: 0 }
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

    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(SpannedToken { tok: Token::Ident(s), .. }) if s.eq_ignore_ascii_case(kw))
    }

    fn consume_kw(&mut self, kw: &str) -> Option<usize> {
        if self.peek_kw(kw) {
            self.next().map(|t| t.offset)
        } else {
            None
        }
    }

    fn is_clause_boundary_at(&self, idx: usize) -> bool {
        let Some(sp) = self.tokens.get(idx) else {
            return true;
        };
        match &sp.tok {
            Token::Semicolon => true,
            Token::Ident(s)
                if s.eq_ignore_ascii_case("FROM")
                    || s.eq_ignore_ascii_case("WHERE")
                    || s.eq_ignore_ascii_case("LIMIT")
                    || s.eq_ignore_ascii_case("OFFSET")
                    || s.eq_ignore_ascii_case("SELECT") =>
            {
                true
            }
            Token::Ident(s) if s.eq_ignore_ascii_case("ORDER") => matches!(
                self.tokens.get(idx + 1).map(|t| &t.tok),
                Some(Token::Ident(by)) if by.eq_ignore_ascii_case("BY")
            ),
            _ => false,
        }
    }

    fn parse_target_name(&mut self, ctx_offset: usize) -> anyhow::Result<String> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected vault or 'structures' target after byte offset {ctx_offset}")
        })?;
        let raw = match &sp.tok {
            Token::Ident(s) => *s,
            Token::Quoted(s) => s.as_ref(),
            other => anyhow::bail!(
                "Expected vault or 'structures' target name at byte offset {}, found {other:?}",
                sp.offset
            ),
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!(
                "Empty target name in FROM clause at byte offset {}",
                sp.offset
            );
        }
        Ok(trimmed.to_owned())
    }

    fn parse_from_clause(&mut self, from_off: usize) -> anyhow::Result<QueryFromTarget> {
        let first = self.parse_target_name(from_off)?;
        let is_structures = is_structures_target(&first);
        let mut targets = vec![first];

        loop {
            if let Some(SpannedToken {
                tok: Token::Comma,
                offset,
            }) = self.peek()
            {
                anyhow::bail!(
                    "Comma-separated FROM joins (',') at byte offset {offset} are not supported; use 'FROM a UNION b' to combine vaults, 'chain(...)' to join .p3d structures, or 'clusters_of(...)' for cluster-level joins"
                );
            }
            let Some(union_off) = self.consume_kw("UNION") else {
                break;
            };
            let next_target = self.parse_target_name(union_off)?;
            let next_is_structures = is_structures_target(&next_target);
            if is_structures != next_is_structures {
                anyhow::bail!(
                    "Cannot UNION '.p3d' structures with '.pvault' targets at byte offset {union_off}; query 'FROM structures WHERE protein(...)' or 'FROM <vault> WHERE chain(...)'"
                );
            }
            if !targets
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&next_target))
            {
                targets.push(next_target);
            }
        }

        if is_structures {
            Ok(QueryFromTarget::Structures)
        } else {
            Ok(QueryFromTarget::Vaults(targets))
        }
    }

    fn parse_where_clause(&mut self) -> anyhow::Result<FilterExpr> {
        let start = self.idx;
        let mut paren_depth = 0usize;
        while self.idx < self.tokens.len() {
            match &self.tokens[self.idx].tok {
                Token::LParen => paren_depth += 1,
                Token::RParen => paren_depth = paren_depth.saturating_sub(1),
                _ if paren_depth == 0 && self.is_clause_boundary_at(self.idx) => break,
                _ => {}
            }
            self.idx += 1;
        }
        let slice = &self.tokens[start..self.idx];
        if slice.is_empty() {
            anyhow::bail!("Empty 'WHERE' clause in query statement");
        }
        parse_token_slice(slice)
    }

    fn parse_order_by_clause(&mut self, order_off: usize) -> anyhow::Result<FilterSortChain> {
        let mut keys = Vec::with_capacity(MAX_SORT_CHAIN_KEYS);
        loop {
            if keys.len() >= MAX_SORT_CHAIN_KEYS {
                anyhow::bail!(
                    "ORDER BY clause exceeds maximum of {MAX_SORT_CHAIN_KEYS} sort keys near byte offset {order_off}"
                );
            }
            let sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected sort key after 'ORDER BY' at byte offset {order_off}")
            })?;
            let Token::Ident(field_tok) = sp.tok else {
                anyhow::bail!(
                    "Expected sort column identifier in ORDER BY at byte offset {}, found {:?}",
                    sp.offset,
                    sp.tok
                );
            };
            let dir_opt = if self.consume_kw("ASC").is_some() {
                Some("asc")
            } else if self.consume_kw("DESC").is_some() {
                Some("desc")
            } else {
                None
            };
            let order = resolve_order_by_key(field_tok, dir_opt, sp.offset)?;
            if keys
                .iter()
                .any(|k: &FilterSortOrder| k.metric_family_id() == order.metric_family_id())
            {
                anyhow::bail!(
                    "Duplicate sort metric family '{}' in ORDER BY at byte offset {}",
                    order.as_str(),
                    sp.offset
                );
            }
            keys.push(order);

            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        let wire: String = keys
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join(",");
        FilterSortChain::parse_str(&wire)
            .ok_or_else(|| anyhow::anyhow!("Failed to assemble ORDER BY sort chain '{wire}'"))
    }

    fn parse_limit_clause(&mut self, limit_off: usize) -> anyhow::Result<u16> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected non-negative integer after 'LIMIT' at byte offset {limit_off}"
            )
        })?;
        let Token::Number(raw) = sp.tok else {
            anyhow::bail!(
                "Expected unsigned integer for LIMIT at byte offset {}, found {:?}",
                sp.offset,
                sp.tok
            );
        };
        raw.parse::<u16>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid LIMIT value '{raw}' at byte offset {} (expected integer 0..=65535)",
                sp.offset
            )
        })
    }

    fn parse_offset_clause(&mut self, offset_off: usize) -> anyhow::Result<u64> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected non-negative integer after 'OFFSET' at byte offset {offset_off}"
            )
        })?;
        let Token::Number(raw) = sp.tok else {
            anyhow::bail!(
                "Expected unsigned integer for OFFSET at byte offset {}, found {:?}",
                sp.offset,
                sp.tok
            );
        };
        raw.parse::<u64>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid OFFSET value '{raw}' at byte offset {} (expected non-negative 64-bit integer)",
                sp.offset
            )
        })
    }

    fn parse_select_clause(&mut self) -> anyhow::Result<QuerySelectSpec> {
        if let Some(SpannedToken {
            tok: Token::Ident("*"),
            ..
        }) = self.peek()
        {
            self.next();
            return Ok(QuerySelectSpec::All);
        }
        let mut cols = Vec::new();
        loop {
            let sp = self
                .next()
                .ok_or_else(|| anyhow::anyhow!("Expected column name or '*' in SELECT clause"))?;
            let Token::Ident(raw) = sp.tok else {
                anyhow::bail!(
                    "Expected column identifier in SELECT clause at byte offset {}, found {:?}",
                    sp.offset,
                    sp.tok
                );
            };
            let norm = raw.trim().to_ascii_lowercase();
            if !is_valid_select_column(&norm) {
                anyhow::bail!(
                    "Unknown SELECT projection column '{raw}' at byte offset {} (expected canonical WHERE field name or DTO column such as 'accession', 'description', 'len', 'gravy', 'plddt', 'vault', 'canonical_span', 'sequence')",
                    sp.offset
                );
            }
            if !cols.contains(&norm) {
                cols.push(norm);
            }
            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        if cols.is_empty() {
            anyhow::bail!("Empty SELECT column list");
        }
        Ok(QuerySelectSpec::Columns(cols))
    }
}

#[inline]
fn is_structures_target(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("structures")
        || raw.eq_ignore_ascii_case("p3d")
        || raw.eq_ignore_ascii_case("structures.p3d")
}

fn resolve_order_by_key(
    field_tok: &str,
    dir_opt: Option<&str>,
    offset: usize,
) -> anyhow::Result<FilterSortOrder> {
    if let Some(dir) = dir_opt {
        let combined = format!("{}_{dir}", field_tok.to_ascii_lowercase());
        return FilterSortOrder::parse_str(&combined).ok_or_else(|| {
            anyhow::anyhow!(
                "Unsupported ORDER BY sort key '{field_tok} {}' at byte offset {offset}",
                dir.to_ascii_uppercase()
            )
        });
    }
    if let Some(order) = FilterSortOrder::parse_str(field_tok) {
        return Ok(order);
    }
    let lower = field_tok.to_ascii_lowercase();
    if let Some(order) = FilterSortOrder::parse_str(&format!("{lower}_asc"))
        .or_else(|| FilterSortOrder::parse_str(&format!("{lower}_desc")))
    {
        return Ok(order);
    }
    anyhow::bail!("Unknown ORDER BY sort key '{field_tok}' at byte offset {offset}")
}

fn is_valid_select_column(col: &str) -> bool {
    CanonicalFilterField::parse_str(col).is_some()
        || matches!(
            col,
            "vault"
                | "canonical_span"
                | "chain_id"
                | "protein_id"
                | "sequence"
                | "seq"
                | "header"
                | "biophysics"
        )
}

fn lower_select_to_projection(select: &QuerySelectSpec) -> FilterRecordProjection {
    match select {
        QuerySelectSpec::All => FilterRecordProjection::FULL,
        QuerySelectSpec::Columns(cols) => {
            let needs_desc = cols.iter().any(|c| c == "description" || c == "header");
            let needs_exact_bio = cols.iter().any(|c| c == "sequence" || c == "seq");
            FilterRecordProjection::new(
                if needs_desc {
                    FilterDescriptionPolicy::IncludeDescription
                } else {
                    FilterDescriptionPolicy::SkipDescription
                },
                if needs_exact_bio {
                    FilterBiophysicsMode::ExactResidueDecode
                } else {
                    FilterBiophysicsMode::SoaQuantizedFast
                },
            )
        }
    }
}
