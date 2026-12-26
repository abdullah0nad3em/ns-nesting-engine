//! Standalone Rust WebAssembly crate (`ns-nesting-wasm`) for Nadeem Sons — CNC Laser ERP.
//!
//! Exports:
//! - `NestSession`: Stateful cooperative time-sliced nesting optimizer kept in WASM linear memory
//!   (`new(request_json)`, `step(slice_ms)`, `get_best()`).
//! - `verify_layout_json`: Independent post-placement fixed-point geometry verifier.

#![forbid(unsafe_code)]

pub mod grid;
pub mod kernel;
pub mod lshape;
pub mod nfp;
pub mod optimizer;
pub mod types;

use std::collections::{BTreeMap, HashMap};
use wasm_bindgen::prelude::*;

use crate::kernel::{
    build_poly_from_mm, mm_to_units, normalize_poly_to_origin, rotate_poly_normalized,
    translate_poly, verify_sheet_layout,
};
use crate::optimizer::OptimizerEngine;
use crate::types::{
    CleanOffcutMm, NestPlacementV1, NestRequestV1, NestVerificationV1, PlacedPolyI, PolyI,
    SCHEMA_VERSION_V1,
};

// ============================================================================
// STATEFUL COOPERATIVE WASM NESTING SESSION
// ============================================================================

/// Stateful cooperative nesting session held in WASM linear memory.
///
/// Lifecycle from a Web Worker:
/// 1. `const session = new NestSession(JSON.stringify(requestV1));`
///    Parses `NestRequestV1`, builds internal integer polygons, executes fast Stage 1
///    baselines immediately, and caches NFP geometry + verified `best_response`.
/// 2. `const snapshotJson = session.step(40);`
///    Cooperatively runs Stage 2 Simulated Annealing & Ruin-and-Recreate for up to `slice_ms`,
///    returning serialized `NestResponseV1` JSON (`done: true` once budget expires or exact
///    single-sheet optimal grid is reached).
/// 3. `const bestJson = session.get_best();`
///    Returns the latest verified `NestResponseV1` JSON at any time.
#[wasm_bindgen]
pub struct NestSession {
    engine: OptimizerEngine,
}

#[wasm_bindgen]
impl NestSession {
    /// Creates a new `NestSession`, runs Stage 1 deterministic baselines immediately,
    /// and returns clean `JsValue` errors (never panics on invalid user input).
    #[wasm_bindgen(constructor)]
    pub fn new(request_json: &str) -> Result<NestSession, JsValue> {
        let request: NestRequestV1 = serde_json::from_str(request_json)
            .map_err(|e| JsValue::from_str(&format!("invalid_request_json: {e}")))?;
        let engine = OptimizerEngine::new(request).map_err(|e| JsValue::from_str(&e))?;
        Ok(NestSession { engine })
    }

    /// Runs iterative Stage 2 optimization cooperatively for up to `slice_ms` milliseconds,
    /// updates `best_response` and `iterations`, and returns serialized `NestResponseV1` JSON.
    #[wasm_bindgen]
    pub fn step(&mut self, slice_ms: f64) -> String {
        let safe_slice = if slice_ms.is_finite() && slice_ms > 0.0 {
            slice_ms
        } else {
            16.0
        };
        let resp = self.engine.step_for_ms(safe_slice);
        serde_json::to_string(&resp)
            .unwrap_or_else(|e| format!("{{\"error\":\"serialize_failed:{}\"}}", e))
    }

    /// Returns the current independently verified best `NestResponseV1` serialized as JSON.
    #[wasm_bindgen]
    pub fn get_best(&self) -> String {
        self.engine.best_response_json()
    }
}

// ============================================================================
// STANDALONE INDEPENDENT GEOMETRY VERIFIER EXPORT
// ============================================================================

/// Verifies a JSON-serialized placement list against a frozen `NestRequestV1` contract payload.
#[wasm_bindgen]
pub fn verify_layout_json(request_json: &str, placements_json: &str) -> String {
    match verify_layout_impl(request_json, placements_json) {
        Ok(report) => serde_json::to_string(&report)
            .unwrap_or_else(|e| format!("{{\"error\":\"serialize_failed:{}\"}}", e)),
        Err(msg) => serde_json::json!({ "error": msg }).to_string(),
    }
}

fn verify_layout_impl(
    request_json: &str,
    placements_json: &str,
) -> Result<NestVerificationV1, String> {
    let request: NestRequestV1 =
        serde_json::from_str(request_json).map_err(|e| format!("invalid_request_json: {e}"))?;
    if request.schema_version != SCHEMA_VERSION_V1 {
        return Err(format!(
            "unsupported_schema_version: {}",
            request.schema_version
        ));
    }

    let placements: Vec<NestPlacementV1> = serde_json::from_str(placements_json)
        .map_err(|e| format!("invalid_placements_json: {e}"))?;

    let sheet_poly = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
    if sheet_poly.outer.len() < 3 {
        return Err("invalid_sheet_polygon".to_string());
    }

    let margin_units = mm_to_units(request.margin_mm.max(0.0));
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));

    let mut parts_by_id: HashMap<&str, PolyI> = HashMap::with_capacity(request.parts.len());
    for part in &request.parts {
        let poly = normalize_poly_to_origin(&build_poly_from_mm(&part.outer_mm, &part.holes_mm));
        parts_by_id.insert(part.id.as_str(), poly);
    }

    let mut by_sheet: BTreeMap<u32, Vec<PlacedPolyI>> = BTreeMap::new();
    for pl in &placements {
        let base_poly = parts_by_id
            .get(pl.part_id.as_str())
            .ok_or_else(|| format!("unknown_part_id: {}", pl.part_id))?;
        let rotated = rotate_poly_normalized(base_poly, pl.rotation_deg);
        let placed_poly = translate_poly(&rotated, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm));

        by_sheet.entry(pl.sheet_index).or_default().push(PlacedPolyI {
            part_id: pl.part_id.clone(),
            poly: placed_poly,
            parent_piece_id: pl.parent_piece_id.clone(),
        });
    }

    if by_sheet.is_empty() {
        return Ok(verify_sheet_layout(
            &sheet_poly,
            &[],
            margin_units,
            kerf_units,
        ));
    }

    let mut total_overlaps: u32 = 0;
    let mut total_oob: u32 = 0;
    let mut global_min_gap: Option<f64> = None;
    let mut best_offcut: Option<CleanOffcutMm> = None;
    let mut best_offcut_area: f64 = -1.0;

    for placed_on_sheet in by_sheet.values() {
        let rep = verify_sheet_layout(&sheet_poly, placed_on_sheet, margin_units, kerf_units);
        total_overlaps += rep.overlap_count;
        total_oob += rep.out_of_bounds_count;
        if let Some(gap) = rep.min_gap_mm {
            global_min_gap = Some(match global_min_gap {
                Some(prev) => prev.min(gap),
                None => gap,
            });
        }
        if let Some(offcut) = rep.largest_clean_offcut_mm {
            let area = offcut.width_mm * offcut.height_mm;
            if area > best_offcut_area {
                best_offcut_area = area;
                best_offcut = Some(offcut);
            }
        }
    }

    Ok(NestVerificationV1 {
        overlap_count: total_overlaps,
        out_of_bounds_count: total_oob,
        min_gap_mm: global_min_gap,
        largest_clean_offcut_mm: best_offcut,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NestResponseV1;

    #[test]
    fn verify_layout_json_roundtrip_matches_contract_v1() {
        let req_json = r#"{
            "schemaVersion": 1,
            "coordScale": 1000,
            "sheetPolygonMm": [[0,0],[140,0],[140,2450],[0,2450]],
            "marginMm": 0,
            "kerfMm": 0,
            "seed": 1001,
            "timeBudgetMs": 1000,
            "enableHoleNesting": false,
            "enablePairClustering": false,
            "enableCommonLine": true,
            "parts": [{
                "id": "strip_16x490",
                "label": "Strip 16x490",
                "outerMm": [[0,0],[16,0],[16,490],[0,490]],
                "holesMm": [],
                "qty": 2,
                "rotationMode": "free_90",
                "priority": "normal"
            }],
            "lockedPlacements": []
        }"#;

        let placements_json = r#"[
            {"partId":"strip_16x490","instanceIndex":0,"sheetIndex":0,"xMm":0,"yMm":0,"rotationDeg":0},
            {"partId":"strip_16x490","instanceIndex":1,"sheetIndex":0,"xMm":0,"yMm":490,"rotationDeg":0}
        ]"#;

        let out = verify_layout_json(req_json, placements_json);
        let parsed: NestVerificationV1 = serde_json::from_str(&out).expect("valid verification json");
        assert_eq!(parsed.overlap_count, 0);
        assert_eq!(parsed.out_of_bounds_count, 0);
        assert_eq!(parsed.min_gap_mm, Some(0.0));
    }

    #[test]
    fn optimizer_engine_json_contract_roundtrip_matches_v1() {
        let req_json = r#"{
            "schemaVersion": 1,
            "coordScale": 1000,
            "sheetPolygonMm": [[0,0],[140,0],[140,2450],[0,2450]],
            "marginMm": 0,
            "kerfMm": 0,
            "seed": 42,
            "timeBudgetMs": 500,
            "enableHoleNesting": false,
            "enablePairClustering": false,
            "enableCommonLine": true,
            "parts": [{
                "id": "strip_16x490",
                "label": "Strip 16x490",
                "outerMm": [[0,0],[16,0],[16,490],[0,490]],
                "holesMm": [],
                "qty": 40,
                "rotationMode": "free_90",
                "priority": "normal"
            }],
            "lockedPlacements": []
        }"#;

        let req: NestRequestV1 = serde_json::from_str(req_json).expect("valid request");
        let engine = OptimizerEngine::new(req).expect("engine init");
        let out_json = engine.best_response_json();
        let parsed: NestResponseV1 = serde_json::from_str(&out_json).expect("valid response json");

        assert_eq!(parsed.schema_version, SCHEMA_VERSION_V1);
        assert!(parsed.done);
        assert_eq!(parsed.sheets_count, 1);
        assert_eq!(parsed.placements.len(), 40);
        assert_eq!(parsed.verification.overlap_count, 0);
        assert_eq!(parsed.verification.out_of_bounds_count, 0);
    }
}
