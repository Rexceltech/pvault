//! Frame-erased opt-in JSON Schema 2020-12 (`schemars`) implementations for `pvault-3d`
//! phantom-generic DTOs (`INV-SCHEMA-IDL-1`).
//!
//! Each generic DTO (`SpatialConservationSummaryDto<S>`, `ConstellationConstraintMatchDto<S>`,
//! `DisulfideCysPairDto<S>`, `ExposedFreeCysDto<S>`, `ProssRescueMutationDto<S>`,
//! `SerpPatchDto<S>`, `HotspotResidueDto<S>`) emits an identical wire JSON representation
//! regardless of its zero-sized coordinate-frame marker `S`, so its `schema_name()` and
//! `schema_id()` intentionally erase `S` to prevent duplicate `*_for_Canonical` / `*_for_Construct`
//! definitions across `OpenAPI`, TypeScript, and Python outputs.

use crate::constellation::ConstellationConstraintMatchDto;
use crate::hse::{
    DisulfideCysPairDto, ExposedFreeCysDto, HotspotQuadrantCounts, HotspotResidueDto,
    ProssRescueMutationDto, SerpPatchDto, SpatialConservationSummaryDto, SpatialConservationTier,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use std::borrow::Cow;

impl<S> JsonSchema for ConstellationConstraintMatchDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("ConstellationConstraintMatchDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::ConstellationConstraintMatchDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let pos1 = generator.subschema_for::<ConstructPos1>();
        json_schema!({
            "type": "object",
            "required": ["pos_a_1based", "res_a", "pos_b_1based", "res_b", "atom_anchor", "distance_angstroms"],
            "properties": {
                "pos_a_1based": pos1,
                "res_a": { "type": "string" },
                "pos_b_1based": pos1,
                "res_b": { "type": "string" },
                "atom_anchor": { "type": "string" },
                "distance_angstroms": { "type": "number" }
            }
        })
    }
}

impl<S> JsonSchema for DisulfideCysPairDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("DisulfideCysPairDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::DisulfideCysPairDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let pos1 = generator.subschema_for::<ConstructPos1>();
        json_schema!({
            "type": "object",
            "required": ["res_i_1based", "res_j_1based", "cb_distance_a", "ca_distance_a"],
            "properties": {
                "res_i_1based": pos1,
                "res_j_1based": pos1,
                "cb_distance_a": { "type": "number" },
                "ca_distance_a": { "type": "number" }
            }
        })
    }
}

impl<S> JsonSchema for ExposedFreeCysDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("ExposedFreeCysDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::ExposedFreeCysDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let pos1 = generator.subschema_for::<ConstructPos1>();
        json_schema!({
            "type": "object",
            "required": ["residue_1based", "hse_up", "coord_8a"],
            "properties": {
                "residue_1based": pos1,
                "hse_up": { "type": "integer", "minimum": 0, "maximum": 255 },
                "coord_8a": { "type": "integer", "minimum": 0, "maximum": 255 }
            }
        })
    }
}

impl<S> JsonSchema for ProssRescueMutationDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("ProssRescueMutationDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::ProssRescueMutationDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let pos1 = generator.subschema_for::<ConstructPos1>();
        json_schema!({
            "type": "object",
            "required": [
                "position_1based",
                "wt_aa",
                "target_aa",
                "wt_sap_8a",
                "predicted_delta_sap_8a"
            ],
            "properties": {
                "position_1based": pos1,
                "wt_aa": { "type": "string" },
                "target_aa": { "type": "string" },
                "wt_sap_8a": { "type": "number" },
                "predicted_delta_sap_8a": { "type": "number" },
                "pssm_log2_odds": { "type": ["number", "null"] },
                "homolog_freq_pct": { "type": ["integer", "null"], "minimum": 0, "maximum": 255 },
                "shannon_entropy_bits": { "type": ["number", "null"] },
                "mpnn_ddg_log_odds": { "type": ["number", "null"] }
            }
        })
    }
}

impl<S> JsonSchema for SerpPatchDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("SerpPatchDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::SerpPatchDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let span1 = generator.subschema_for::<ConstructSpan1>();
        json_schema!({
            "type": "object",
            "required": [
                "span",
                "motif",
                "mean_hse_up",
                "mean_sap_8a",
                "mean_shannon_entropy_bits",
                "trevino_solubility_guarded",
                "suggested_substitutions"
            ],
            "properties": {
                "span": span1,
                "motif": { "type": "string" },
                "mean_hse_up": { "type": "number" },
                "mean_sap_8a": { "type": "number" },
                "mean_shannon_entropy_bits": { "type": "number" },
                "trevino_solubility_guarded": { "type": "boolean" },
                "suggested_substitutions": { "type": "array", "items": { "type": "string" } }
            }
        })
    }
}

impl<S> JsonSchema for HotspotResidueDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("HotspotResidueDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::HotspotResidueDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let pos1 = generator.subschema_for::<ConstructPos1>();
        json_schema!({
            "type": "object",
            "required": [
                "residue_num",
                "hse_up",
                "coord_8a",
                "shannon_entropy_bits",
                "contact_entropy_8a"
            ],
            "properties": {
                "residue_num": pos1,
                "hse_up": { "type": "integer", "minimum": 0, "maximum": 255 },
                "coord_8a": { "type": "integer", "minimum": 0, "maximum": 255 },
                "shannon_entropy_bits": { "type": "number" },
                "contact_entropy_8a": { "type": "number" }
            }
        })
    }
}

impl<S> JsonSchema for SpatialConservationSummaryDto<S> {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("SpatialConservationSummaryDto")
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Borrowed("pvault_3d::SpatialConservationSummaryDto")
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let tier = generator.subschema_for::<SpatialConservationTier>();
        let quadrants = generator.subschema_for::<HotspotQuadrantCounts>();
        let hotspot = generator.subschema_for::<HotspotResidueDto>();
        let disulfide = generator.subschema_for::<DisulfideCysPairDto>();
        let exposed = generator.subschema_for::<ExposedFreeCysDto>();
        json_schema!({
            "type": "object",
            "required": [
                "spatial_tier",
                "mean_coord_8a",
                "mean_hse_up",
                "quadrant_counts",
                "top_surface_hotspots",
                "max_sap_8a"
            ],
            "properties": {
                "morans_i_8a": { "type": ["number", "null"] },
                "spatial_tier": tier,
                "mean_coord_8a": { "type": "number" },
                "mean_hse_up": { "type": "number" },
                "quadrant_counts": quadrants,
                "top_surface_hotspots": { "type": "array", "items": hotspot },
                "max_sap_8a": { "type": "number" },
                "folded_surface_residues_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "disulfide_pairs": { "type": "array", "items": disulfide },
                "disulfide_pairs_total_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "interchain_disulfide_cysteines_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "exposed_free_cysteines": { "type": "array", "items": exposed },
                "exposed_free_cysteines_total_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "buried_free_cysteines_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "metal_coordinated_cysteines_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "protected_interface_residues_count": { "type": "integer", "minimum": 0, "maximum": 65_535 },
                "structure_accession": { "type": ["string", "null"] }
            }
        })
    }
}
