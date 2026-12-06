//! Opt-in JSON Schema 2020-12 (`schemars`) implementations for `pvault-core` domain primitives,
//! niche-optimized coordinates, spans, identifiers, and custom-serialized ADTs
//! (`INV-SCHEMA-IDL-1`, `INV-SCHEMA-CANONICAL-DTO-7`).
//!
//! Compiled strictly behind `#[cfg(feature = "schema")]` so default production binaries
//! (`pvault` CLI and embedded MCP transports) incur zero `schemars` bloat.

use crate::epistasis::{DmsWindowTarget, EpistasisColIndex};
use crate::types::{
    BiologicalContentDigest, ClusterId, CofactorCode, ConfId, ConstructSpan1, FamilyId,
    MutagenesisSpanInput, P3dChainId, Percentage, Pos0, Pos1, Residue, SeqId, Sha256Digest,
    ShardId, Span0, Span1, StructureSource, TaxId,
};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use std::borrow::Cow;

impl<S> JsonSchema for Pos0<S> {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("Pos0")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::types::Pos0")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        // `Pos0<S>` wraps `NonMaxU16` (`Pos0::MAX_RAW == 65_534`; `65_535` is the niche sentinel).
        json_schema!({
            "type": "integer",
            "minimum": 0,
            "maximum": 65_534
        })
    }
}

impl<S> JsonSchema for Pos1<S> {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("Pos1")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::types::Pos1")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "integer",
            "minimum": 1,
            "maximum": 65_535
        })
    }
}

impl<S> JsonSchema for Span1<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("Span1Dto")
    }

    fn schema_id() -> Cow<'static, str> {
        // Frame-erased canonical ID so `Span1<Canonical>`, `Span1<Construct>`, `Span1<Member>`,
        // and `Span1<CentroidCol>` collapse to a single `$defs/Span1Dto` entry.
        Cow::Borrowed("pvault_core::types::Span1Dto")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "object",
            "required": ["start", "end"],
            "properties": {
                "start": { "type": "integer", "minimum": 1, "maximum": 65_535 },
                "end": { "type": "integer", "minimum": 1, "maximum": 65_535 }
            }
        })
    }
}

impl<S> JsonSchema for Span0<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("Span0Dto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::types::Span0Dto")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "object",
            "required": ["start", "len"],
            "properties": {
                "start": { "type": "integer", "minimum": 0, "maximum": 65_534 },
                "len": { "type": "integer", "minimum": 1, "maximum": 65_535 }
            }
        })
    }
}

impl JsonSchema for MutagenesisSpanInput {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("MutagenesisSpanInput")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::types::MutagenesisSpanInput")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let span_schema = generator.subschema_for::<ConstructSpan1>();
        json_schema!({
            "oneOf": [
                span_schema,
                {
                    "type": "array",
                    "items": { "type": "integer", "minimum": 1, "maximum": 65_535 },
                    "minItems": 2,
                    "maxItems": 2
                }
            ]
        })
    }
}

macro_rules! impl_inline_uint_schema {
    ($ty:ty, $name:literal, $min:expr, $max:expr) => {
        impl JsonSchema for $ty {
            fn inline_schema() -> bool {
                true
            }

            fn schema_name() -> Cow<'static, str> {
                Cow::Borrowed($name)
            }

            fn schema_id() -> Cow<'static, str> {
                Cow::Borrowed(concat!("pvault_core::", $name))
            }

            fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
                json_schema!({
                    "type": "integer",
                    "minimum": $min,
                    "maximum": $max
                })
            }
        }
    };
}

impl_inline_uint_schema!(SeqId, "SeqId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(ClusterId, "ClusterId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(ConfId, "ConfId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(P3dChainId, "P3dChainId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(TaxId, "TaxId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(FamilyId, "FamilyId", 0u64, 4_294_967_294u64);
impl_inline_uint_schema!(ShardId, "ShardId", 0u64, 65_534u64);
impl_inline_uint_schema!(Percentage, "Percentage", 0u64, 100u64);
impl_inline_uint_schema!(EpistasisColIndex, "EpistasisColIndex", 0u64, 65_535u64);

macro_rules! impl_inline_string_schema {
    ($ty:ty, $name:literal) => {
        impl JsonSchema for $ty {
            fn inline_schema() -> bool {
                true
            }

            fn schema_name() -> Cow<'static, str> {
                Cow::Borrowed($name)
            }

            fn schema_id() -> Cow<'static, str> {
                Cow::Borrowed(concat!("pvault_core::", $name))
            }

            fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
                json_schema!({ "type": "string" })
            }
        }
    };
}

impl_inline_string_schema!(Sha256Digest, "Sha256Digest");
impl_inline_string_schema!(BiologicalContentDigest, "BiologicalContentDigest");
impl_inline_string_schema!(CofactorCode, "CofactorCode");
impl_inline_string_schema!(Residue, "Residue");

impl JsonSchema for StructureSource {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("StructureSource")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::types::StructureSource")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        let tokens: Vec<&'static str> = Self::ALL.iter().map(|s| s.as_str()).collect();
        json_schema!({
            "type": "string",
            "enum": tokens
        })
    }
}

impl JsonSchema for DmsWindowTarget {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("DmsWindowTarget")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::epistasis::DmsWindowTarget")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let span_schema = generator.subschema_for::<ConstructSpan1>();
        json_schema!({
            "type": "object",
            "required": ["coordinate_frame", "span"],
            "properties": {
                "coordinate_frame": {
                    "type": "string",
                    "enum": ["construct", "centroid"]
                },
                "span": span_schema
            }
        })
    }
}

impl<S> JsonSchema for crate::prosite::MatchedCatalogMotifDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("MatchedCatalogMotifDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_core::prosite::MatchedCatalogMotifDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let category = generator.subschema_for::<crate::prosite::MotifCategory>();
        let source = generator.subschema_for::<crate::prosite::MotifCatalogSource>();
        let span1 = generator.subschema_for::<ConstructSpan1>();
        json_schema!({
            "type": "object",
            "required": [
                "handle",
                "id",
                "name",
                "pattern",
                "category",
                "category_label",
                "source",
                "description",
                "is_3di",
                "high_frequency",
                "spans"
            ],
            "properties": {
                "handle": { "type": "string" },
                "id": { "type": "string" },
                "secondary_id": { "type": ["string", "null"] },
                "name": { "type": "string" },
                "pattern": { "type": "string" },
                "category": category,
                "category_label": { "type": "string" },
                "source": source,
                "description": { "type": "string" },
                "is_3di": { "type": "boolean" },
                "high_frequency": { "type": "boolean" },
                "spans": { "type": "array", "items": span1 }
            }
        })
    }
}
