//! Exact Grid / Strip-Array, 2-Zone Guillotine, and MaxRects (`BSSF`, `BAF`, `BottomLeft`)
//! deterministic rectangular packing engine for `ns-nesting-wasm`.
//!
//! Single-kerf contract:
//! - Usable dimensions: `W = sheet_w - 2 * margin`, `H = sheet_h - 2 * margin`.
//! - Pitch between adjacent parts: `part_w + kerf`, `part_h + kerf` (zero double-inflation).
//! - Strictly supports `margin = 0` and `kerf = 0` common-line cutting with `1`-unit (`0.001 mm`)
//!   fixed-point epsilon tolerance so exact multiples like `5 × 490 = 2450.000 mm` fit cleanly.

use std::collections::HashMap;

use crate::kernel::{
    allowed_angles_deg, build_poly_from_mm, compute_mabr_angle_deg, compute_rectangularity,
    is_axis_aligned_rect, is_placement_inside_sheet, mm_to_units, normalize_deg,
    normalize_poly_to_origin, rotate_poly_normalized, round_mm_3, translate_poly, units_to_mm,
    VERIFY_EPS_UNITS,
};
use crate::types::{
    BBoxI, NestPartInputV1, NestPlacementV1, NestRequestV1, PartPriority, PolyI, RotationMode,
    SolverLayout,
};

/// Minimum rectangularity (`outer_area / bbox_area`) to qualify for Exact Grid / Strip-Array.
pub const RECTANGULARITY_THRESHOLD: f64 = 0.90;

/// MaxRects placement scoring heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxRectsHeuristic {
    /// Best Short Side Fit: minimizes `min(leftover_w, leftover_h)`.
    BestShortSideFit,
    /// Best Area Fit: minimizes `free_rect_area - part_area`.
    BestAreaFit,
    /// Bottom-Left: minimizes primary coordinate along sheet long axis, then cross axis.
    BottomLeft,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartSortOrder {
    AreaDesc,
    MaxSideDesc,
    WidthDesc,
    HeightDesc,
}

/// Reusable single-kerf MaxRects bin for a single sheet or rectangular zone.
///
/// Obstacles are expanded by `kerf_units` on all 4 sides when splitting free rectangles, while
/// parts are placed using their exact uninflated `(w, h)` dimensions. Therefore any two adjacent
/// parts are separated by **exactly `1 × kerf_units`**, and parts along the sheet perimeter sit
/// at **exact `margin_units`** without kerf double-inflation.
#[derive(Debug, Clone)]
pub struct MaxRectsBin {
    pub usable_bounds: BBoxI,
    pub kerf_units: i64,
    pub free_rects: Vec<BBoxI>,
}

impl MaxRectsBin {
    pub fn new(usable_bounds: BBoxI, kerf_units: i64) -> Self {
        let free_rects = if usable_bounds.is_valid()
            && usable_bounds.width() > 0
            && usable_bounds.height() > 0
        {
            vec![usable_bounds]
        } else {
            Vec::new()
        };
        Self {
            usable_bounds,
            kerf_units: kerf_units.max(0),
            free_rects,
        }
    }

    /// Subtracts an occupied part's bounding box (plus exact single-kerf exclusion halo)
    /// from all overlapping free rectangles and prunes dominated sub-rectangles.
    pub fn insert_obstacle(&mut self, occupied: BBoxI) {
        if !occupied.is_valid() || self.free_rects.is_empty() {
            return;
        }
        let k = self.kerf_units;
        let obs = BBoxI::new(
            (occupied.min_x - k).max(self.usable_bounds.min_x),
            (occupied.min_y - k).max(self.usable_bounds.min_y),
            (occupied.max_x + k).min(self.usable_bounds.max_x),
            (occupied.max_y + k).min(self.usable_bounds.max_y),
        );
        if obs.min_x >= obs.max_x || obs.min_y >= obs.max_y {
            return;
        }

        let mut next_free: Vec<BBoxI> = Vec::with_capacity(self.free_rects.len() + 4);
        for &r in &self.free_rects {
            if obs.max_x <= r.min_x
                || obs.min_x >= r.max_x
                || obs.max_y <= r.min_y
                || obs.min_y >= r.max_y
            {
                next_free.push(r);
                continue;
            }
            if obs.min_x > r.min_x {
                next_free.push(BBoxI::new(r.min_x, r.min_y, obs.min_x, r.max_y));
            }
            if obs.max_x < r.max_x {
                next_free.push(BBoxI::new(obs.max_x, r.min_y, r.max_x, r.max_y));
            }
            if obs.min_y > r.min_y {
                next_free.push(BBoxI::new(r.min_x, r.min_y, r.max_x, obs.min_y));
            }
            if obs.max_y < r.max_y {
                next_free.push(BBoxI::new(r.min_x, obs.max_y, r.max_x, r.max_y));
            }
        }

        // Remove degenerate or contained (dominated) free rectangles
        let mut pruned: Vec<BBoxI> = Vec::with_capacity(next_free.len());
        let n = next_free.len();
        for i in 0..n {
            let a = next_free[i];
            if a.width() <= 0 || a.height() <= 0 {
                continue;
            }
            let mut dominated = false;
            for (j, &b) in next_free.iter().enumerate() {
                if i == j {
                    continue;
                }
                if a.min_x >= b.min_x
                    && a.max_x <= b.max_x
                    && a.min_y >= b.min_y
                    && a.max_y <= b.max_y
                {
                    if a != b || j < i {
                        dominated = true;
                        break;
                    }
                }
            }
            if !dominated {
                pruned.push(a);
            }
        }

        // Cap free-rect list deterministically by area descending on extreme fragmentation
        if pruned.len() > 256 {
            pruned.sort_unstable_by(|a, b| {
                b.area_i128()
                    .cmp(&a.area_i128())
                    .then_with(|| a.min_y.cmp(&b.min_y))
                    .then_with(|| a.min_x.cmp(&b.min_x))
            });
            pruned.truncate(256);
        }

        self.free_rects = pruned;
    }

    /// Finds the best bottom-left coordinate `(x, y)` and lexicographic score for placing
    /// a rectangle of exact uninflated dimensions `(w, h)` inside any current free rectangle.
    pub fn find_best_slot(
        &self,
        w: i64,
        h: i64,
        heuristic: MaxRectsHeuristic,
        long_axis_vertical: bool,
    ) -> Option<(i64, i64, (i128, i128, i64, i64))> {
        if w <= 0 || h <= 0 {
            return None;
        }
        let eps = VERIFY_EPS_UNITS;
        let mut best: Option<(i64, i64, (i128, i128, i64, i64))> = None;

        for &r in &self.free_rects {
            if w > r.width() + eps || h > r.height() + eps {
                continue;
            }
            let x = r.min_x.min(self.usable_bounds.max_x - w).max(self.usable_bounds.min_x);
            let y = r.min_y.min(self.usable_bounds.max_y - h).max(self.usable_bounds.min_y);
            if x + w > self.usable_bounds.max_x + eps || y + h > self.usable_bounds.max_y + eps {
                continue;
            }

            let rem_w = (r.width() - w).max(0) as i128;
            let rem_h = (r.height() - h).max(0) as i128;
            let (primary_coord, secondary_coord) = if long_axis_vertical {
                (y, x)
            } else {
                (x, y)
            };

            let score = match heuristic {
                MaxRectsHeuristic::BestShortSideFit => {
                    let short_side = rem_w.min(rem_h);
                    let long_side = rem_w.max(rem_h);
                    (short_side, long_side, primary_coord, secondary_coord)
                }
                MaxRectsHeuristic::BestAreaFit => {
                    let area_fit = r.area_i128() - (w as i128) * (h as i128);
                    let short_side = rem_w.min(rem_h);
                    (area_fit, short_side, primary_coord, secondary_coord)
                }
                MaxRectsHeuristic::BottomLeft => {
                    let end_primary = if long_axis_vertical {
                        (y + h) as i128
                    } else {
                        (x + w) as i128
                    };
                    (end_primary, secondary_coord as i128, primary_coord, secondary_coord)
                }
            };

            match best {
                None => best = Some((x, y, score)),
                Some((_, _, best_score)) if score < best_score => {
                    best = Some((x, y, score));
                }
                _ => {}
            }
        }

        best
    }

    /// Commits a placed rectangle `(x, y, w, h)` to the bin.
    pub fn place_rect(&mut self, x: i64, y: i64, w: i64, h: i64) {
        self.insert_obstacle(BBoxI::new(x, y, x + w, y + h));
    }
}

// ============================================================================
// EXACT MATHEMATICAL GRID & 2-ZONE GUILLOTINE STRIP-ARRAY SOLVER
// ============================================================================

/// Computes the exact integer number of parts of length `part_span` that fit along
/// `usable_span` with single-kerf separation `kerf_units` and `1`-unit epsilon tolerance.
#[inline]
pub fn exact_strip_count(usable_span: i64, part_span: i64, kerf_units: i64) -> usize {
    let eps = VERIFY_EPS_UNITS;
    if part_span <= 0 || usable_span + eps < part_span {
        return 0;
    }
    let pitch = (part_span as i128) + (kerf_units.max(0) as i128);
    if pitch <= 0 {
        return 0;
    }
    let raw = (((usable_span as i128) + (kerf_units.max(0) as i128) + (eps as i128)) / pitch)
        .max(0) as usize;
    if raw == 0 {
        return 0;
    }
    let needed = (raw as i128) * (part_span as i128)
        + ((raw - 1) as i128) * (kerf_units.max(0) as i128);
    if needed <= (usable_span as i128) + (eps as i128) {
        raw
    } else {
        raw.saturating_sub(1)
    }
}

#[derive(Debug, Clone)]
struct GridZonePlan {
    /// Total pieces that fit on one full sheet with this 1-zone or 2-zone plan.
    per_sheet_capacity: usize,
    /// Primary zone rotation (degrees).
    rot_a_deg: f64,
    pw_a: i64,
    ph_a: i64,
    cols_a: usize,
    rows_a: usize,
    /// Optional 2nd guillotine zone (rotated 90° in right or top leftover strip).
    zone_b: Option<GridZoneB>,
    /// True if filling primary zone along X-first (row-by-row) reduces long-axis span on partial sheets.
    fill_x_first: bool,
    /// Strategy label for diagnostics.
    label: String,
}

#[derive(Debug, Clone)]
struct GridZoneB {
    rot_b_deg: f64,
    pw_b: i64,
    ph_b: i64,
    origin_x: i64,
    origin_y: i64,
    cols_b: usize,
    rows_b: usize,
}

impl GridZonePlan {
    /// Generates exact integer slot coordinates `(x, y, rot_deg, w, h)` for a single sheet,
    /// ordered to minimize consumed primary length on partial sheets.
    fn generate_sheet_slots(
        &self,
        usable_bounds: BBoxI,
        kerf_units: i64,
        limit: usize,
    ) -> Vec<(i64, i64, f64, i64, i64)> {
        let mut slots = Vec::with_capacity(self.per_sheet_capacity.min(limit));
        let pitch_ax = self.pw_a + kerf_units;
        let pitch_ay = self.ph_a + kerf_units;

        // Primary Zone A
        if self.fill_x_first {
            'zone_a_rows: for r in 0..self.rows_a {
                let y = (usable_bounds.min_y + (r as i64) * pitch_ay)
                    .min(usable_bounds.max_y - self.ph_a)
                    .max(usable_bounds.min_y);
                for c in 0..self.cols_a {
                    if slots.len() >= limit {
                        break 'zone_a_rows;
                    }
                    let x = (usable_bounds.min_x + (c as i64) * pitch_ax)
                        .min(usable_bounds.max_x - self.pw_a)
                        .max(usable_bounds.min_x);
                    slots.push((x, y, self.rot_a_deg, self.pw_a, self.ph_a));
                }
            }
        } else {
            'zone_a_cols: for c in 0..self.cols_a {
                let x = (usable_bounds.min_x + (c as i64) * pitch_ax)
                    .min(usable_bounds.max_x - self.pw_a)
                    .max(usable_bounds.min_x);
                for r in 0..self.rows_a {
                    if slots.len() >= limit {
                        break 'zone_a_cols;
                    }
                    let y = (usable_bounds.min_y + (r as i64) * pitch_ay)
                        .min(usable_bounds.max_y - self.ph_a)
                        .max(usable_bounds.min_y);
                    slots.push((x, y, self.rot_a_deg, self.pw_a, self.ph_a));
                }
            }
        }

        // Secondary Guillotine Zone B (if any)
        if let Some(zb) = &self.zone_b {
            let pitch_bx = zb.pw_b + kerf_units;
            let pitch_by = zb.ph_b + kerf_units;
            if self.fill_x_first {
                'zone_b_rows: for r in 0..zb.rows_b {
                    let y = (zb.origin_y + (r as i64) * pitch_by)
                        .min(usable_bounds.max_y - zb.ph_b)
                        .max(zb.origin_y);
                    for c in 0..zb.cols_b {
                        if slots.len() >= limit {
                            break 'zone_b_rows;
                        }
                        let x = (zb.origin_x + (c as i64) * pitch_bx)
                            .min(usable_bounds.max_x - zb.pw_b)
                            .max(zb.origin_x);
                        slots.push((x, y, zb.rot_b_deg, zb.pw_b, zb.ph_b));
                    }
                }
            } else {
                'zone_b_cols: for c in 0..zb.cols_b {
                    let x = (zb.origin_x + (c as i64) * pitch_bx)
                        .min(usable_bounds.max_x - zb.pw_b)
                        .max(zb.origin_x);
                    for r in 0..zb.rows_b {
                        if slots.len() >= limit {
                            break 'zone_b_cols;
                        }
                        let y = (zb.origin_y + (r as i64) * pitch_by)
                            .min(usable_bounds.max_y - zb.ph_b)
                            .max(zb.origin_y);
                        slots.push((x, y, zb.rot_b_deg, zb.pw_b, zb.ph_b));
                    }
                }
            }
        }

        slots
    }
}

/// Evaluates whether the request is eligible for the Exact Grid & 2-Zone Guillotine solver:
/// - Rectangular sheet with no locked placements
/// - All active parts (`qty > 0`) are rectangular (`rectangularity >= 0.90` after MABR snapping)
///   and share uniform dimensions `(w, h)` within `2` units (`0.002 mm`).
pub fn solve_exact_grid(request: &NestRequestV1) -> Option<SolverLayout> {
    if !request.locked_placements.is_empty() {
        return None;
    }

    let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
    if !is_axis_aligned_rect(&sheet) {
        return None;
    }

    let margin_units = mm_to_units(request.margin_mm.max(0.0));
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));
    let usable_bounds = BBoxI::new(
        sheet.bbox.min_x + margin_units,
        sheet.bbox.min_y + margin_units,
        sheet.bbox.max_x - margin_units,
        sheet.bbox.max_y - margin_units,
    );
    if usable_bounds.width() <= 0 || usable_bounds.height() <= 0 {
        return None;
    }

    let active_parts: Vec<&NestPartInputV1> =
        request.parts.iter().filter(|p| p.qty > 0).collect();
    if active_parts.is_empty() {
        return Some(SolverLayout {
            placements: Vec::new(),
            sheets_count: 0,
            used_length_mm: 0.0,
            yield_pct: 0.0,
            unplaced_count: 0,
            strategy: "exact_grid_empty".to_string(),
        });
    }

    // Check rectangularity & uniform dimensions across all active parts
    let mut reference_dims: Option<(i64, i64)> = None;
    let mut part_align_angles: Vec<(String, u32, f64, RotationMode, i128)> =
        Vec::with_capacity(active_parts.len());

    let mut total_qty: usize = 0;
    let mut total_parts_area2: i128 = 0;

    for part in &active_parts {
        let base_poly = normalize_poly_to_origin(&build_poly_from_mm(&part.outer_mm, &part.holes_mm));
        if base_poly.outer.len() < 3 || !base_poly.bbox.is_valid() {
            return None;
        }
        let mabr_deg = compute_mabr_angle_deg(&base_poly.outer);
        let snap_deg = match part.rotation_mode {
            RotationMode::Fixed0 | RotationMode::Grain180 => 0.0,
            RotationMode::Free90 | RotationMode::Fine15 => mabr_deg,
        };
        let aligned = if snap_deg.abs() > 1e-6 {
            rotate_poly_normalized(&base_poly, snap_deg)
        } else {
            base_poly.clone()
        };

        if compute_rectangularity(&aligned) < RECTANGULARITY_THRESHOLD {
            return None;
        }

        let w = aligned.bbox.width();
        let h = aligned.bbox.height();
        let (min_d, max_d) = if w <= h { (w, h) } else { (h, w) };

        if let Some((ref_min, ref_max)) = reference_dims {
            if (min_d - ref_min).abs() > 2 || (max_d - ref_max).abs() > 2 {
                return None;
            }
        } else {
            reference_dims = Some((min_d, max_d));
        }

        total_qty += part.qty as usize;
        total_parts_area2 += aligned.net_area2 * (part.qty as i128);
        part_align_angles.push((
            part.id.clone(),
            part.qty,
            normalize_deg(snap_deg),
            part.rotation_mode,
            aligned.net_area2,
        ));
    }

    // Use the first active part as the canonical template for grid geometry
    let first_part = active_parts[0];
    let first_base =
        normalize_poly_to_origin(&build_poly_from_mm(&first_part.outer_mm, &first_part.holes_mm));
    let base_snap = part_align_angles[0].2;
    let aligned_0 = if base_snap.abs() > 1e-6 {
        rotate_poly_normalized(&first_base, base_snap)
    } else {
        first_base.clone()
    };
    let w0 = aligned_0.bbox.width();
    let h0 = aligned_0.bbox.height();

    // Check if ALL active parts permit 90° rotation
    let allow_90 = active_parts.iter().all(|p| {
        matches!(
            p.rotation_mode,
            RotationMode::Free90 | RotationMode::Fine15
        )
    });

    let long_axis_vertical = sheet.bbox.height() >= sheet.bbox.width();
    let usable_w = usable_bounds.width();
    let usable_h = usable_bounds.height();

    let mut orientations: Vec<(f64, i64, i64, Option<(f64, i64, i64)>)> = Vec::new();
    let rot0 = normalize_deg(base_snap);
    let rot90 = normalize_deg(base_snap + 90.0);

    if allow_90 {
        orientations.push((rot0, w0, h0, Some((rot90, h0, w0))));
        if w0 != h0 {
            orientations.push((rot90, h0, w0, Some((rot0, w0, h0))));
        }
    } else {
        orientations.push((rot0, w0, h0, None));
    }

    // Enumerate candidate 1-zone and 2-zone guillotine plans (testing both X-first and Y-first fills)
    let mut candidate_plans: Vec<GridZonePlan> = Vec::new();

    for &(rot_a, pw_a, ph_a, opt_b) in &orientations {
        let max_cols = exact_strip_count(usable_w, pw_a, kerf_units);
        let max_rows = exact_strip_count(usable_h, ph_a, kerf_units);
        let pure_cap = max_cols * max_rows;

        if pure_cap > 0 {
            for &fill_x_first in &[long_axis_vertical, !long_axis_vertical] {
                candidate_plans.push(GridZonePlan {
                    per_sheet_capacity: pure_cap,
                    rot_a_deg: rot_a,
                    pw_a,
                    ph_a,
                    cols_a: max_cols,
                    rows_a: max_rows,
                    zone_b: None,
                    fill_x_first,
                    label: format!("exact_grid_{}x{}_rot{}", max_cols, max_rows, rot_a as i64),
                });
            }
        }

        // 2-Zone Guillotine mixes (only when 90° rotation is allowed and w != h)
        if let Some((rot_b, pw_b, ph_b)) = opt_b {
            if pw_a != ph_a {
                // 2a. Right leftover strip: Zone A uses c1 columns, Zone B uses remaining width
                let c_step = (max_cols / 64).max(1);
                let mut c_candidates: Vec<usize> = (1..=max_cols).step_by(c_step).collect();
                if max_cols > 0 && !c_candidates.contains(&max_cols) {
                    c_candidates.push(max_cols);
                }
                if max_cols > 1 && !c_candidates.contains(&(max_cols - 1)) {
                    c_candidates.push(max_cols - 1);
                }

                for c1 in c_candidates {
                    let used_w_a = (c1 as i64) * (pw_a + kerf_units);
                    let x_split = usable_bounds.min_x + used_w_a;
                    let rem_w = usable_bounds.max_x - x_split;
                    let c2 = exact_strip_count(rem_w, pw_b, kerf_units);
                    let r2 = exact_strip_count(usable_h, ph_b, kerf_units);
                    let cap = c1 * max_rows + c2 * r2;
                    if c2 * r2 > 0 && cap > pure_cap {
                        candidate_plans.push(GridZonePlan {
                            per_sheet_capacity: cap,
                            rot_a_deg: rot_a,
                            pw_a,
                            ph_a,
                            cols_a: c1,
                            rows_a: max_rows,
                            zone_b: Some(GridZoneB {
                                rot_b_deg: rot_b,
                                pw_b,
                                ph_b,
                                origin_x: x_split,
                                origin_y: usable_bounds.min_y,
                                cols_b: c2,
                                rows_b: r2,
                            }),
                            fill_x_first: long_axis_vertical,
                            label: format!(
                                "exact_grid_2zone_right_{}x{}+{}x{}",
                                c1, max_rows, c2, r2
                            ),
                        });
                    }
                }

                // 2b. Top leftover strip: Zone A uses r1 rows, Zone B uses remaining height
                let r_step = (max_rows / 64).max(1);
                let mut r_candidates: Vec<usize> = (1..=max_rows).step_by(r_step).collect();
                if max_rows > 0 && !r_candidates.contains(&max_rows) {
                    r_candidates.push(max_rows);
                }
                if max_rows > 1 && !r_candidates.contains(&(max_rows - 1)) {
                    r_candidates.push(max_rows - 1);
                }

                for r1 in r_candidates {
                    let used_h_a = (r1 as i64) * (ph_a + kerf_units);
                    let y_split = usable_bounds.min_y + used_h_a;
                    let rem_h = usable_bounds.max_y - y_split;
                    let c2 = exact_strip_count(usable_w, pw_b, kerf_units);
                    let r2 = exact_strip_count(rem_h, ph_b, kerf_units);
                    let cap = max_cols * r1 + c2 * r2;
                    if c2 * r2 > 0 && cap > pure_cap {
                        candidate_plans.push(GridZonePlan {
                            per_sheet_capacity: cap,
                            rot_a_deg: rot_a,
                            pw_a,
                            ph_a,
                            cols_a: max_cols,
                            rows_a: r1,
                            zone_b: Some(GridZoneB {
                                rot_b_deg: rot_b,
                                pw_b,
                                ph_b,
                                origin_x: usable_bounds.min_x,
                                origin_y: y_split,
                                cols_b: c2,
                                rows_b: r2,
                            }),
                            fill_x_first: long_axis_vertical,
                            label: format!(
                                "exact_grid_2zone_top_{}x{}+{}x{}",
                                max_cols, r1, c2, r2
                            ),
                        });
                    }
                }
            }
        }
    }

    if candidate_plans.is_empty() {
        return None;
    }

    // Score every candidate plan by (sheets_count asc, total_used_length asc, last_sheet_used_length asc)
    let mut best_layout: Option<(u32, i64, i64, SolverLayout)> = None;

    // Expand deterministic worklist of (part_id, instance_index, rot_offset)
    let mut instances: Vec<(String, u32)> = Vec::with_capacity(total_qty);
    for (part_id, qty, _, _, _) in &part_align_angles {
        for idx in 0..*qty {
            instances.push((part_id.clone(), idx));
        }
    }

    let sheet_area2 = sheet.signed_area2_outer.max(1);

    for plan in &candidate_plans {
        if plan.per_sheet_capacity == 0 {
            continue;
        }
        let mut placements: Vec<NestPlacementV1> = Vec::with_capacity(total_qty);
        let mut cursor = 0usize;
        let mut sheet_idx: u32 = 0;
        let mut total_used_len_units: i64 = 0;
        let mut last_sheet_used_units: i64 = 0;

        while cursor < total_qty {
            let remaining = total_qty - cursor;
            let take = remaining.min(plan.per_sheet_capacity);
            let slots = plan.generate_sheet_slots(usable_bounds, kerf_units, take);
            if slots.is_empty() {
                break;
            }

            let mut max_primary_on_sheet: i64 = 0;
            for (x, y, rot_deg, pw, ph) in slots {
                let (ref part_id, inst_idx) = instances[cursor];
                cursor += 1;

                let primary_end = if long_axis_vertical {
                    (y + ph) - sheet.bbox.min_y
                } else {
                    (x + pw) - sheet.bbox.min_x
                };
                if primary_end > max_primary_on_sheet {
                    max_primary_on_sheet = primary_end;
                }

                placements.push(NestPlacementV1 {
                    part_id: part_id.clone(),
                    instance_index: inst_idx,
                    sheet_index: sheet_idx,
                    x_mm: round_mm_3(units_to_mm(x)),
                    y_mm: round_mm_3(units_to_mm(y)),
                    rotation_deg: round_mm_3(rot_deg),
                    parent_piece_id: None,
                    locked: None,
                });
            }

            total_used_len_units += max_primary_on_sheet;
            last_sheet_used_units = max_primary_on_sheet;
            sheet_idx += 1;
        }

        let sheets_count = sheet_idx;
        let unplaced_count = (total_qty - cursor) as u32;
        if unplaced_count > 0 {
            continue;
        }

        let total_sheet_area2 = sheet_area2 * (sheets_count.max(1) as i128);
        let yield_pct = round_mm_3(((total_parts_area2 as f64) / (total_sheet_area2 as f64)) * 100.0);
        let used_length_mm = round_mm_3(units_to_mm(last_sheet_used_units));

        let layout = SolverLayout {
            placements,
            sheets_count,
            used_length_mm,
            yield_pct,
            unplaced_count: 0,
            strategy: plan.label.clone(),
        };

        let is_better = match &best_layout {
            None => true,
            Some((b_sheets, b_tot_len, b_last_len, _)) => {
                (sheets_count, total_used_len_units, last_sheet_used_units)
                    < (*b_sheets, *b_tot_len, *b_last_len)
            }
        };
        if is_better {
            best_layout = Some((
                sheets_count,
                total_used_len_units,
                last_sheet_used_units,
                layout,
            ));
        }
    }

    best_layout.map(|(_, _, _, layout)| layout)
}

// ============================================================================
// MAXRECTS (`BSSF`, `BAF`, `BottomLeft`) MIXED PACKER & SHEET-EXHAUSTION NET
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedPart {
    part_id: String,
    priority_rank: u8,
    base_area2: i128,
    max_side: i64,
    base_w: i64,
    base_h: i64,
    /// Allowed `(rotation_deg, rotated_poly)` variants deduplicated by bbox dims for MaxRects.
    orientations: Vec<(f64, PolyI)>,
}

#[derive(Debug, Clone)]
struct PartWorkItem {
    part_idx: usize,
    instance_index: u32,
}

fn priority_rank(priority: PartPriority) -> u8 {
    match priority {
        PartPriority::High => 0,
        PartPriority::Normal => 1,
        PartPriority::Filler => 2,
    }
}

fn prepare_parts_for_max_rects(parts: &[NestPartInputV1]) -> Vec<PreparedPart> {
    let mut prepared = Vec::with_capacity(parts.len());

    for part in parts {
        let base = normalize_poly_to_origin(&build_poly_from_mm(&part.outer_mm, &part.holes_mm));
        let angles = allowed_angles_deg(part.rotation_mode);
        let mut orientations: Vec<(f64, PolyI)> = Vec::with_capacity(angles.len());

        // For MaxRects we only need orientations that yield distinct bounding-box aspect ratios
        // (while always keeping 0° and 90° when permitted so rectangles align cleanly).
        for deg in angles {
            let rot_poly = rotate_poly_normalized(&base, deg as f64);
            let rw = rot_poly.bbox.width();
            let rh = rot_poly.bbox.height();
            if rw <= 0 || rh <= 0 {
                continue;
            }
            let duplicate_box = orientations
                .iter()
                .any(|(_, p)| p.bbox.width() == rw && p.bbox.height() == rh);
            if !duplicate_box {
                orientations.push((deg as f64, rot_poly));
            }
        }
        if orientations.is_empty() && base.bbox.is_valid() {
            orientations.push((0.0, base.clone()));
        }

        prepared.push(PreparedPart {
            part_id: part.id.clone(),
            priority_rank: priority_rank(part.priority),
            base_area2: base.net_area2,
            max_side: base.bbox.width().max(base.bbox.height()),
            base_w: base.bbox.width(),
            base_h: base.bbox.height(),
            orientations,
        });
    }

    prepared
}

fn run_single_max_rects_pass(
    sheet: &PolyI,
    prepared: &[PreparedPart],
    request: &NestRequestV1,
    heuristic: MaxRectsHeuristic,
    sort_order: PartSortOrder,
) -> SolverLayout {
    let margin_units = mm_to_units(request.margin_mm.max(0.0));
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));
    let rect_sheet = is_axis_aligned_rect(sheet);
    let long_axis_vertical = sheet.bbox.height() >= sheet.bbox.width();

    let usable_bounds = BBoxI::new(
        sheet.bbox.min_x + margin_units,
        sheet.bbox.min_y + margin_units,
        sheet.bbox.max_x - margin_units,
        sheet.bbox.max_y - margin_units,
    );

    // Map part_id -> prepared index for locked placements
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(prepared.len());
    for (idx, p) in prepared.iter().enumerate() {
        id_to_idx.insert(p.part_id.as_str(), idx);
    }

    // Track locked placements by (part_id, instance_index) so we don't duplicate them
    let mut locked_keys: HashMap<(String, u32), bool> = HashMap::new();
    let mut locked_by_sheet: HashMap<u32, Vec<&NestPlacementV1>> = HashMap::new();
    let mut max_locked_sheet: Option<u32> = None;

    for lp in &request.locked_placements {
        locked_keys.insert((lp.part_id.clone(), lp.instance_index), true);
        locked_by_sheet.entry(lp.sheet_index).or_default().push(lp);
        max_locked_sheet = Some(match max_locked_sheet {
            Some(prev) => prev.max(lp.sheet_index),
            None => lp.sheet_index,
        });
    }

    // Build remaining work items
    let mut remaining: Vec<PartWorkItem> = Vec::new();
    for (part_idx, part) in request.parts.iter().enumerate() {
        for inst_idx in 0..part.qty {
            if locked_keys.contains_key(&(part.id.clone(), inst_idx)) {
                continue;
            }
            remaining.push(PartWorkItem {
                part_idx,
                instance_index: inst_idx,
            });
        }
    }

    // Deterministic sort respecting PartPriority first, then chosen geometric sort key
    remaining.sort_by(|a, b| {
        let pa = &prepared[a.part_idx];
        let pb = &prepared[b.part_idx];
        pa.priority_rank
            .cmp(&pb.priority_rank)
            .then_with(|| match sort_order {
                PartSortOrder::AreaDesc => pb.base_area2.cmp(&pa.base_area2),
                PartSortOrder::MaxSideDesc => pb.max_side.cmp(&pa.max_side),
                PartSortOrder::WidthDesc => pb.base_w.cmp(&pa.base_w),
                PartSortOrder::HeightDesc => pb.base_h.cmp(&pa.base_h),
            })
            .then_with(|| pb.base_area2.cmp(&pa.base_area2))
            .then_with(|| a.part_idx.cmp(&b.part_idx))
            .then_with(|| a.instance_index.cmp(&b.instance_index))
    });

    let mut placements: Vec<NestPlacementV1> = Vec::with_capacity(
        remaining.len() + request.locked_placements.len(),
    );
    let mut placed_area2: i128 = 0;
    let mut sheet_idx: u32 = 0;
    let mut last_sheet_used_units: i64 = 0;

    // Sheet-exhaustion loop: never open sheet_idx + 1 while ANY remaining item fits on sheet_idx
    loop {
        let has_locked_on_sheet = locked_by_sheet.contains_key(&sheet_idx);
        if remaining.is_empty() && max_locked_sheet.map_or(true, |ms| sheet_idx > ms) {
            break;
        }

        let mut bin = MaxRectsBin::new(usable_bounds, kerf_units);
        let mut sheet_max_primary: i64 = 0;
        let mut placed_on_this_sheet: usize = 0;

        // Pre-seed any locked placements on this sheet
        if let Some(locked_list) = locked_by_sheet.get(&sheet_idx) {
            for lp in locked_list {
                if let Some(&p_idx) = id_to_idx.get(lp.part_id.as_str()) {
                    let base = &prepared[p_idx].orientations[0].1;
                    let rot_poly = rotate_poly_normalized(base, lp.rotation_deg);
                    let lx = mm_to_units(lp.x_mm);
                    let ly = mm_to_units(lp.y_mm);
                    let bw = rot_poly.bbox.width();
                    let bh = rot_poly.bbox.height();
                    bin.place_rect(lx, ly, bw, bh);
                    placed_area2 += prepared[p_idx].base_area2;
                    let end_p = if long_axis_vertical {
                        (ly + bh) - sheet.bbox.min_y
                    } else {
                        (lx + bw) - sheet.bbox.min_x
                    };
                    if end_p > sheet_max_primary {
                        sheet_max_primary = end_p;
                    }
                    placements.push((*lp).clone());
                    placed_on_this_sheet += 1;
                }
            }
        }

        // Exhaust the current sheet completely by scanning remaining items until no item fits
        let mut i = 0usize;
        while i < remaining.len() {
            let item = &remaining[i];
            let p = &prepared[item.part_idx];

            let mut best_choice: Option<(i64, i64, f64, i64, i64, (i128, i128, i64, i64))> = None;
            for (rot_deg, rot_poly) in &p.orientations {
                let rw = rot_poly.bbox.width();
                let rh = rot_poly.bbox.height();
                if let Some((x, y, score)) =
                    bin.find_best_slot(rw, rh, heuristic, long_axis_vertical)
                {
                    if !rect_sheet {
                        let translated = translate_poly(rot_poly, x, y);
                        if !is_placement_inside_sheet(
                            &translated,
                            sheet,
                            margin_units,
                            VERIFY_EPS_UNITS,
                        ) {
                            continue;
                        }
                    }
                    match best_choice {
                        None => best_choice = Some((x, y, *rot_deg, rw, rh, score)),
                        Some((_, _, _, _, _, b_score)) if score < b_score => {
                            best_choice = Some((x, y, *rot_deg, rw, rh, score));
                        }
                        _ => {}
                    }
                }
            }

            if let Some((x, y, rot_deg, rw, rh, _)) = best_choice {
                bin.place_rect(x, y, rw, rh);
                placed_area2 += p.base_area2;
                let end_p = if long_axis_vertical {
                    (y + rh) - sheet.bbox.min_y
                } else {
                    (x + rw) - sheet.bbox.min_x
                };
                if end_p > sheet_max_primary {
                    sheet_max_primary = end_p;
                }
                placements.push(NestPlacementV1 {
                    part_id: p.part_id.clone(),
                    instance_index: item.instance_index,
                    sheet_index: sheet_idx,
                    x_mm: round_mm_3(units_to_mm(x)),
                    y_mm: round_mm_3(units_to_mm(y)),
                    rotation_deg: round_mm_3(rot_deg),
                    parent_piece_id: None,
                    locked: None,
                });
                remaining.remove(i);
                placed_on_this_sheet += 1;
            } else {
                // Skip oversized item on this sheet, continue scanning smaller items to exhaust pockets
                i += 1;
            }
        }

        if placed_on_this_sheet == 0 && !has_locked_on_sheet {
            // None of the remaining parts can ever fit on an empty sheet — stop cleanly
            break;
        }

        last_sheet_used_units = sheet_max_primary;
        sheet_idx += 1;

        // Safety cap against pathological inputs
        if sheet_idx > 2000 {
            break;
        }
    }

    let sheets_count = sheet_idx;
    let total_sheet_area2 = sheet.signed_area2_outer.max(1) * (sheets_count.max(1) as i128);
    let yield_pct = if sheets_count > 0 {
        round_mm_3(((placed_area2 as f64) / (total_sheet_area2 as f64)) * 100.0)
    } else {
        0.0
    };

    let h_name = match heuristic {
        MaxRectsHeuristic::BestShortSideFit => "bssf",
        MaxRectsHeuristic::BestAreaFit => "baf",
        MaxRectsHeuristic::BottomLeft => "bl",
    };
    let s_name = match sort_order {
        PartSortOrder::AreaDesc => "area",
        PartSortOrder::MaxSideDesc => "maxside",
        PartSortOrder::WidthDesc => "width",
        PartSortOrder::HeightDesc => "height",
    };

    SolverLayout {
        placements,
        sheets_count,
        used_length_mm: round_mm_3(units_to_mm(last_sheet_used_units)),
        yield_pct,
        unplaced_count: remaining.len() as u32,
        strategy: format!("maxrects_{}_{}", h_name, s_name),
    }
}

/// Runs MaxRects (`BSSF`, `BAF`, `BottomLeft`) across deterministic part orderings
/// with guaranteed sheet-exhaustion and selects the best valid layout.
pub fn solve_max_rects(request: &NestRequestV1) -> SolverLayout {
    let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
    if sheet.outer.len() < 3 {
        return SolverLayout {
            placements: Vec::new(),
            sheets_count: 0,
            used_length_mm: 0.0,
            yield_pct: 0.0,
            unplaced_count: request.parts.iter().map(|p| p.qty).sum(),
            strategy: "maxrects_invalid_sheet".to_string(),
        };
    }

    let prepared = prepare_parts_for_max_rects(&request.parts);
    let heuristics = [
        MaxRectsHeuristic::BestShortSideFit,
        MaxRectsHeuristic::BestAreaFit,
        MaxRectsHeuristic::BottomLeft,
    ];
    let orders = [
        PartSortOrder::AreaDesc,
        PartSortOrder::MaxSideDesc,
        PartSortOrder::WidthDesc,
        PartSortOrder::HeightDesc,
    ];

    let mut best: Option<SolverLayout> = None;

    for &h in &heuristics {
        for &order in &orders {
            let cand = run_single_max_rects_pass(&sheet, &prepared, request, h, order);
            let is_better = match &best {
                None => true,
                Some(b) => compare_solver_layouts(&cand, b).is_lt(),
            };
            if is_better {
                best = Some(cand);
            }
        }
    }

    best.unwrap_or_else(|| SolverLayout {
        placements: Vec::new(),
        sheets_count: 0,
        used_length_mm: 0.0,
        yield_pct: 0.0,
        unplaced_count: request.parts.iter().map(|p| p.qty).sum(),
        strategy: "maxrects_empty".to_string(),
    })
}

/// Compares two `SolverLayout`s lexicographically:
/// 1. Fewest unplaced parts
/// 2. Fewest sheets
/// 3. Shortest used length on last sheet
/// 4. Highest overall yield %
pub fn compare_solver_layouts(a: &SolverLayout, b: &SolverLayout) -> std::cmp::Ordering {
    a.unplaced_count
        .cmp(&b.unplaced_count)
        .then_with(|| a.sheets_count.cmp(&b.sheets_count))
        .then_with(|| {
            mm_to_units(a.used_length_mm).cmp(&mm_to_units(b.used_length_mm))
        })
        .then_with(|| {
            b.yield_pct
                .partial_cmp(&a.yield_pct)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

/// Convenience entry point that evaluates Exact Grid / 2-Zone Guillotine (when eligible)
/// alongside MaxRects (`BSSF`, `BAF`, `BottomLeft`) and returns the strictly superior layout.
pub fn solve_grid_or_max_rects(request: &NestRequestV1) -> SolverLayout {
    let mr = solve_max_rects(request);
    if let Some(grid) = solve_exact_grid(request) {
        if compare_solver_layouts(&grid, &mr).is_le() {
            return grid;
        }
    }
    mr
}

// ============================================================================
// UNIT TESTS — EXACT STRIP BENCHMARKS & MAXRECTS SHEET EXHAUSTION
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::verify_sheet_layout;
    use crate::types::{PlacedPolyI, SCHEMA_VERSION_V1, COORD_SCALE};
    use std::collections::BTreeMap;

    fn make_strip_request(margin_mm: f64, kerf_mm: f64, qty: u32) -> NestRequestV1 {
        NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [140.0, 0.0], [140.0, 2450.0], [0.0, 2450.0]],
            margin_mm,
            kerf_mm,
            seed: 42,
            time_budget_ms: 1000,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: kerf_mm == 0.0,
            parts: vec![NestPartInputV1 {
                id: "strip_16x490".to_string(),
                label: "Strip 16x490".to_string(),
                outer_mm: vec![[0.0, 0.0], [16.0, 0.0], [16.0, 490.0], [0.0, 490.0]],
                holes_mm: Vec::new(),
                qty,
                rotation_mode: RotationMode::Free90,
                priority: PartPriority::Normal,
            }],
            locked_placements: Vec::new(),
        }
    }

    fn verify_all_sheets(request: &NestRequestV1, layout: &SolverLayout) -> Vec<usize> {
        let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
        let margin = mm_to_units(request.margin_mm.max(0.0));
        let kerf = mm_to_units(request.kerf_mm.max(0.0));

        let mut bases: HashMap<&str, PolyI> = HashMap::new();
        for p in &request.parts {
            bases.insert(
                p.id.as_str(),
                normalize_poly_to_origin(&build_poly_from_mm(&p.outer_mm, &p.holes_mm)),
            );
        }

        let mut by_sheet: BTreeMap<u32, Vec<PlacedPolyI>> = BTreeMap::new();
        for pl in &layout.placements {
            let base = bases.get(pl.part_id.as_str()).expect("part exists");
            let rot = rotate_poly_normalized(base, pl.rotation_deg);
            let poly = translate_poly(&rot, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm));
            by_sheet.entry(pl.sheet_index).or_default().push(PlacedPolyI {
                part_id: pl.part_id.clone(),
                poly,
                parent_piece_id: pl.parent_piece_id.clone(),
            });
        }

        let mut per_sheet_counts = Vec::new();
        for placed in by_sheet.values() {
            let rep = verify_sheet_layout(&sheet, placed, margin, kerf);
            assert_eq!(rep.overlap_count, 0, "Zero overlaps required");
            assert_eq!(rep.out_of_bounds_count, 0, "Zero out-of-bounds required");
            per_sheet_counts.push(placed.len());
        }
        per_sheet_counts
    }

    #[test]
    fn strip_16x490_x40_margin0_kerf0_fits_1_sheet_8x5() {
        let req = make_strip_request(0.0, 0.0, 40);
        let res = solve_exact_grid(&req).expect("eligible for exact grid");
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 1);
        assert_eq!(res.placements.len(), 40);
        assert!(res.strategy.contains("8x5"), "Expected 8x5 grid, got {}", res.strategy);
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![40]);
    }

    #[test]
    fn strip_16x490_x40_margin0_kerf1_5_fits_2_sheets_32_plus_8() {
        let req = make_strip_request(0.0, 1.5, 40);
        let res = solve_exact_grid(&req).expect("eligible for exact grid");
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 2);
        assert_eq!(res.placements.len(), 40);
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![32, 8]);
    }

    #[test]
    fn strip_16x490_x40_margin0_kerf3_fits_2_sheets_28_plus_12() {
        let req = make_strip_request(0.0, 3.0, 40);
        let res = solve_exact_grid(&req).expect("eligible for exact grid");
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 2);
        assert_eq!(res.placements.len(), 40);
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![28, 12]);
    }

    #[test]
    fn strip_16x490_x40_margin10_kerf3_fits_2_sheets_24_plus_16() {
        let req = make_strip_request(10.0, 3.0, 40);
        let res = solve_exact_grid(&req).expect("eligible for exact grid");
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 2);
        assert_eq!(res.placements.len(), 40);
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![24, 16]);
    }

    #[test]
    fn two_zone_guillotine_beats_pure_grid_when_leftover_strip_fits_rotated_parts() {
        // 300 x 200 mm sheet with 100 x 200? Better: 100 x 150 mm part on 250 x 250 mm sheet (margin 0, kerf 0):
        // Pure 0 deg (100x150): 2 cols x 1 row = 2 pcs. Leftover top strip is 250 x 100 -> fits 1 rotated 150x100 = 3 pcs!
        // Pure 90 deg (150x100): 1 col x 2 rows = 2 pcs. Leftover right strip is 100 x 250 -> fits 1 rotated 100x150 = 3 pcs!
        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [250.0, 0.0], [250.0, 250.0], [0.0, 250.0]],
            margin_mm: 0.0,
            kerf_mm: 0.0,
            seed: 7,
            time_budget_ms: 1000,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: true,
            parts: vec![NestPartInputV1 {
                id: "plate_100x150".to_string(),
                label: "Plate 100x150".to_string(),
                outer_mm: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 150.0], [0.0, 150.0]],
                holes_mm: Vec::new(),
                qty: 3,
                rotation_mode: RotationMode::Free90,
                priority: PartPriority::Normal,
            }],
            locked_placements: Vec::new(),
        };

        let res = solve_exact_grid(&req).expect("2-zone guillotine solves");
        assert_eq!(res.sheets_count, 1, "All 3 plates must fit on 1 sheet via 2-zone mix");
        assert_eq!(res.placements.len(), 3);
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![3]);
    }

    #[test]
    fn max_rects_mixed_batch_exhausts_sheet_with_zero_overlaps() {
        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0]],
            margin_mm: 5.0,
            kerf_mm: 2.0,
            seed: 9,
            time_budget_ms: 1000,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: false,
            parts: vec![
                NestPartInputV1 {
                    id: "big_240x240".to_string(),
                    label: "Big".to_string(),
                    outer_mm: vec![[0.0, 0.0], [240.0, 0.0], [240.0, 240.0], [0.0, 240.0]],
                    holes_mm: Vec::new(),
                    qty: 2,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::High,
                },
                NestPartInputV1 {
                    id: "small_100x80".to_string(),
                    label: "Small".to_string(),
                    outer_mm: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]],
                    holes_mm: Vec::new(),
                    qty: 10,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::Filler,
                },
            ],
            locked_placements: Vec::new(),
        };

        let res = solve_max_rects(&req);
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 1, "All 12 mixed parts fit on 1 sheet");
        let counts = verify_all_sheets(&req, &res);
        assert_eq!(counts, vec![12]);
    }
}
