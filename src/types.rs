//! Frozen v1 JSON-serializable wire contract and internal fixed-point integer geometry types.
//!
//! Field names and semantics match `src/workers/nesting/nestingContract.ts` 1:1.

use serde::{Deserialize, Serialize};

/// Frozen wire contract schema version.
pub const SCHEMA_VERSION_V1: u32 = 1;

/// Fixed-point coordinate scale: `1 unit = 0.001 mm` (1 micron).
pub const COORD_SCALE: i64 = 1_000;

/// Allowed part rotation mode matching `NestRotationModeV1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RotationMode {
    #[default]
    #[serde(rename = "free_90")]
    Free90,
    #[serde(rename = "grain_180")]
    Grain180,
    #[serde(rename = "fixed_0")]
    Fixed0,
    #[serde(rename = "fine_15")]
    Fine15,
}

/// Part packing priority matching `NestPartPriorityV1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PartPriority {
    #[serde(rename = "high")]
    High,
    #[default]
    #[serde(rename = "normal")]
    Normal,
    #[serde(rename = "filler")]
    Filler,
}

/// Engine implementation identifier matching `NestEngineKindV1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EngineKind {
    #[serde(rename = "ts")]
    Ts,
    #[default]
    #[serde(rename = "wasm")]
    Wasm,
}

/// Single unique part type input matching `NestPartInputV1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestPartInputV1 {
    pub id: String,
    pub label: String,
    pub outer_mm: Vec<[f64; 2]>,
    #[serde(default)]
    pub holes_mm: Vec<Vec<[f64; 2]>>,
    pub qty: u32,
    #[serde(default)]
    pub rotation_mode: RotationMode,
    #[serde(default)]
    pub priority: PartPriority,
}

/// Single placed part instance matching `NestPlacementV1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestPlacementV1 {
    pub part_id: String,
    pub instance_index: u32,
    pub sheet_index: u32,
    pub x_mm: f64,
    pub y_mm: f64,
    pub rotation_deg: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_piece_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locked: Option<bool>,
}

/// Axis-aligned clean reusable offcut box in mm matching `NestOffcutBoxV1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanOffcutMm {
    pub x_mm: f64,
    pub y_mm: f64,
    pub width_mm: f64,
    pub height_mm: f64,
}

/// Independent post-placement geometry audit matching `NestVerificationV1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestVerificationV1 {
    pub overlap_count: u32,
    pub out_of_bounds_count: u32,
    pub min_gap_mm: Option<f64>,
    pub largest_clean_offcut_mm: Option<CleanOffcutMm>,
}

/// Versioned nesting request payload matching `NestRequestV1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestRequestV1 {
    pub schema_version: u32,
    pub coord_scale: i64,
    pub sheet_polygon_mm: Vec<[f64; 2]>,
    pub margin_mm: f64,
    pub kerf_mm: f64,
    pub seed: u64,
    pub time_budget_ms: u64,
    pub enable_hole_nesting: bool,
    pub enable_pair_clustering: bool,
    pub enable_common_line: bool,
    pub parts: Vec<NestPartInputV1>,
    #[serde(default)]
    pub locked_placements: Vec<NestPlacementV1>,
}

/// Streaming progress snapshot matching `NestProgressV1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestProgressV1 {
    pub schema_version: u32,
    pub engine: EngineKind,
    pub done: bool,
    pub iterations: u64,
    pub elapsed_ms: u64,
    pub sheets_count: u32,
    pub yield_pct: f64,
    pub used_length_mm: f64,
    pub sheets_freed: u32,
    pub placements: Vec<NestPlacementV1>,
    pub verification: NestVerificationV1,
}

/// Final completed response payload matching `NestResponseV1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestResponseV1 {
    pub schema_version: u32,
    pub engine: EngineKind,
    pub done: bool,
    pub iterations: u64,
    pub elapsed_ms: u64,
    pub sheets_count: u32,
    pub yield_pct: f64,
    pub used_length_mm: f64,
    pub sheets_freed: u32,
    pub placements: Vec<NestPlacementV1>,
    pub verification: NestVerificationV1,
}

// ============================================================================
// INTERNAL FIXED-POINT INTEGER GEOMETRY TYPES (1 UNIT = 0.001 MM)
// ============================================================================

/// 2D integer point in fixed-point micron units (`1 unit = 0.001 mm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PointI {
    pub x: i64,
    pub y: i64,
}

impl PointI {
    #[inline]
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
}

/// Integer axis-aligned bounding box in fixed-point units (`1 unit = 0.001 mm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BBoxI {
    pub min_x: i64,
    pub min_y: i64,
    pub max_x: i64,
    pub max_y: i64,
}

impl BBoxI {
    pub const EMPTY: Self = Self {
        min_x: i64::MAX,
        min_y: i64::MAX,
        max_x: i64::MIN,
        max_y: i64::MIN,
    };

    #[inline]
    pub const fn new(min_x: i64, min_y: i64, max_x: i64, max_y: i64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.min_x <= self.max_x && self.min_y <= self.max_y
    }

    #[inline]
    pub const fn width(&self) -> i64 {
        if self.max_x >= self.min_x {
            self.max_x - self.min_x
        } else {
            0
        }
    }

    #[inline]
    pub const fn height(&self) -> i64 {
        if self.max_y >= self.min_y {
            self.max_y - self.min_y
        } else {
            0
        }
    }

    /// Exact area in `units²` using `i128` to prevent overflow on large `5×10 ft` sheets.
    #[inline]
    pub const fn area_i128(&self) -> i128 {
        (self.width() as i128) * (self.height() as i128)
    }

    /// Returns true if `self` and `other` overlap or violate `kerf_units` clearance
    /// under single-kerf semantics with `tol_units` tolerance (`1 unit = 0.001 mm`).
    #[inline]
    pub const fn overlaps_with_kerf(&self, other: &Self, kerf_units: i64, tol_units: i64) -> bool {
        let req = kerf_units - tol_units;
        let sep_x = (self.max_x as i128) + (req as i128) <= (other.min_x as i128)
            || (other.max_x as i128) + (req as i128) <= (self.min_x as i128);
        if sep_x {
            return false;
        }
        let sep_y = (self.max_y as i128) + (req as i128) <= (other.min_y as i128)
            || (other.max_y as i128) + (req as i128) <= (self.min_y as i128);
        !sep_y
    }
}

/// Closed integer polygon with strictly CCW outer ring and strictly CW inner holes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyI {
    /// Outer boundary vertices in CCW order (unclosed: last vertex connects to index 0).
    pub outer: Vec<PointI>,
    /// Internal cutout hole rings in CW order.
    pub holes: Vec<Vec<PointI>>,
    /// Tight integer AABB of `outer`.
    pub bbox: BBoxI,
    /// Twice the signed area of `outer` in `units²` (`>= 0` for CCW).
    pub signed_area2_outer: i128,
    /// Twice the net area (`outer - sum(holes)`) in `units²`.
    pub net_area2: i128,
}

/// A placed polygon on a sheet ready for independent verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedPolyI {
    pub part_id: String,
    pub poly: PolyI,
    pub parent_piece_id: Option<String>,
}

/// Deterministic multi-sheet output produced by individual solver engines
/// (`grid`, `lshape`, `nfp`) before metaheuristic optimization or JSON serialization.
#[derive(Debug, Clone, PartialEq)]
pub struct SolverLayout {
    pub placements: Vec<NestPlacementV1>,
    pub sheets_count: u32,
    pub used_length_mm: f64,
    pub yield_pct: f64,
    pub unplaced_count: u32,
    pub strategy: String,
}

