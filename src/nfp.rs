//! Cached Integer No-Fit Polygon (NFP) / Inner-Fit Polygon (IFP) true-shape nesting engine,
//! Complementary `0° + 180°` Pair Clusterer, and Hole-in-Part Packer for `ns-nesting-wasm`.
//!
//! Guarantees:
//! - Exact `i128` Minkowski sum rotating calipers for convex pieces + ear-clipping convex
//!   decomposition for non-convex shapes.
//! - Cache keyed by `(part_a_id, rot_a_deg, part_b_id, rot_b_deg)` so repeated identical parts
//!   reuse NFP geometry across placements and sheets.
//! - Zero-cost short-circuit (`0 ms`) for Hole-in-Part when no parts contain internal holes.
//! - Strict `RotationMode` compliance (`Free90`, `Grain180`, `Fixed0`, `Fine15`) and exact
//!   single-kerf clearance (`kerf = 0` common-line supported cleanly).
//! - Same-sheet conservative `MaxRects` safety net so a new sheet is never opened prematurely.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::grid::{MaxRectsBin, MaxRectsHeuristic};
use crate::kernel::{
    allowed_angles_deg, build_poly, build_poly_from_mm, can_place_top_level, centroid,
    classify_point_in_ring, compute_bbox, compute_rectangularity, convex_hull,
    is_axis_aligned_rect, is_ring_inside_ring, mm_to_units, normalize_poly_to_origin, orient2d,
    polygons_clear_with_kerf, prune_collinear, rotate_poly_normalized, round_mm_3, signed_area2,
    translate_poly, units_to_mm, PointLocation, VERIFY_EPS_UNITS,
};
use crate::types::{
    BBoxI, NestPartInputV1, NestPlacementV1, NestRequestV1, PartPriority, PlacedPolyI, PointI,
    PolyI, RotationMode, SolverLayout,
};

// ============================================================================
// 1. EXACT CONVEX DECOMPOSITION & i128 MINKOWSKI SUM NFP ENGINE
// ============================================================================

/// Returns true iff CCW ring `ring` is convex (all consecutive turns >= 0).
fn is_convex_ccw(ring: &[PointI]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let c = ring[(i + 2) % n];
        if orient2d(a, b, c) < 0 {
            return false;
        }
    }
    true
}

/// Exact `i128` full-circle polar angle comparator for non-zero 2D edge vectors in `[0, 2π)`.
#[inline]
fn edge_angle_cmp(ea: PointI, eb: PointI) -> Ordering {
    let ha = ea.y < 0 || (ea.y == 0 && ea.x < 0);
    let hb = eb.y < 0 || (eb.y == 0 && eb.x < 0);
    if ha != hb {
        return ha.cmp(&hb);
    }
    let cross = (ea.x as i128) * (eb.y as i128) - (ea.y as i128) * (eb.x as i128);
    if cross > 0 {
        Ordering::Less
    } else if cross < 0 {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Rotates a CCW convex ring so index 0 is the lowest-Y (tie-break lowest-X) vertex.
fn reorder_bottom_left_first(ring: &[PointI]) -> Vec<PointI> {
    if ring.is_empty() {
        return Vec::new();
    }
    let mut best_idx = 0usize;
    for (i, &p) in ring.iter().enumerate().skip(1) {
        let b = ring[best_idx];
        if p.y < b.y || (p.y == b.y && p.x < b.x) {
            best_idx = i;
        }
    }
    let mut out = Vec::with_capacity(ring.len());
    out.extend_from_slice(&ring[best_idx..]);
    out.extend_from_slice(&ring[..best_idx]);
    out
}

/// Exact `i128` Minkowski sum `A ⊕ B` of two CCW convex polygons via rotating calipers.
pub fn minkowski_sum_convex(a_ccw: &[PointI], b_ccw: &[PointI]) -> Vec<PointI> {
    if a_ccw.len() < 3 || b_ccw.len() < 3 {
        return Vec::new();
    }
    let a = reorder_bottom_left_first(a_ccw);
    let b = reorder_bottom_left_first(b_ccw);
    let na = a.len();
    let nb = b.len();

    let mut out: Vec<PointI> = Vec::with_capacity(na + nb);
    let mut i = 0usize;
    let mut j = 0usize;

    while i < na || j < nb {
        let pa = a[i % na];
        let pb = b[j % nb];
        out.push(PointI::new(pa.x + pb.x, pa.y + pb.y));

        if i < na && j < nb {
            let ea = PointI::new(a[(i + 1) % na].x - pa.x, a[(i + 1) % na].y - pa.y);
            let eb = PointI::new(b[(j + 1) % nb].x - pb.x, b[(j + 1) % nb].y - pb.y);
            match edge_angle_cmp(ea, eb) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
            }
        } else if i < na {
            i += 1;
        } else {
            j += 1;
        }
    }

    prune_collinear(&out, 0)
}

/// Constructs a CCW regular octagon of apothem `kerf_units` for exact convex kerf inflation.
/// Returns empty when `kerf_units <= 0` so `0 mm` common-line NFP has zero inflation.
fn kerf_octagon(kerf_units: i64) -> Vec<PointI> {
    if kerf_units <= 0 {
        return Vec::new();
    }
    let k = kerf_units;
    // tan(pi/8) = sqrt(2) - 1 ~= 0.4142135623730951
    let t = ((k as f64) * 0.414_213_562_373_095_1).ceil() as i64;
    let t = t.max(1).min(k);
    vec![
        PointI::new(k, -t),
        PointI::new(k, t),
        PointI::new(t, k),
        PointI::new(-t, k),
        PointI::new(-k, t),
        PointI::new(-k, -t),
        PointI::new(-t, -k),
        PointI::new(t, -k),
    ]
}

/// Decomposes a simple CCW polygon into convex CCW pieces via ear-clipping + greedy merging.
/// Falls back cleanly to the convex hull on degenerate self-touching inputs or >24 pieces.
pub fn decompose_to_convex(ring_ccw: &[PointI]) -> Vec<Vec<PointI>> {
    let cleaned = prune_collinear(ring_ccw, 0);
    if cleaned.len() < 3 {
        return Vec::new();
    }
    if is_convex_ccw(&cleaned) {
        return vec![cleaned];
    }
    // Cap complexity for curved shapes with many vertices so NFP stays fast in WASM
    if cleaned.len() > 36 {
        let hull = convex_hull(&cleaned);
        return if hull.len() >= 3 { vec![hull] } else { Vec::new() };
    }

    // Ear-clipping triangulation
    let mut rem = cleaned.clone();
    let mut pieces: Vec<Vec<PointI>> = Vec::with_capacity(rem.len().saturating_sub(2));
    let mut guard = rem.len() * rem.len() + 16;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut ear_found = false;

        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];

            if orient2d(prev, curr, next) <= 0 {
                continue;
            }

            // Ensure no other vertex lies inside or on triangle (prev, curr, next)
            let tri = [prev, curr, next];
            let mut has_inside = false;
            for (k, &pt) in rem.iter().enumerate() {
                if k == (i + m - 1) % m || k == i || k == (i + 1) % m {
                    continue;
                }
                if classify_point_in_ring(pt, &tri) != PointLocation::Outside {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                pieces.push(vec![prev, curr, next]);
                rem.remove(i);
                ear_found = true;
                break;
            }
        }

        if !ear_found {
            let hull = convex_hull(&cleaned);
            return if hull.len() >= 3 { vec![hull] } else { Vec::new() };
        }
    }

    if rem.len() == 3 && signed_area2(&rem) > 0 {
        pieces.push(rem);
    }

    if pieces.is_empty() || pieces.len() > 24 {
        let hull = convex_hull(&cleaned);
        return if hull.len() >= 3 { vec![hull] } else { Vec::new() };
    }

    // Greedy Hertel-Mehlhorn convex merge of adjacent pieces sharing an opposite edge
    let mut merged = pieces;
    let mut did_merge = true;
    while did_merge && merged.len() > 1 {
        did_merge = false;
        'pair_search: for i in 0..merged.len() {
            for j in (i + 1)..merged.len() {
                if let Some(combined) = try_merge_convex_pieces(&merged[i], &merged[j]) {
                    merged[i] = combined;
                    merged.remove(j);
                    did_merge = true;
                    break 'pair_search;
                }
            }
        }
    }

    merged
}

/// Attempts to merge two CCW convex polygons sharing an opposite directed edge `(u->v)` / `(v->u)`
/// into a single CCW convex polygon.
fn try_merge_convex_pieces(a: &[PointI], b: &[PointI]) -> Option<Vec<PointI>> {
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let a1 = a[i];
        let a2 = a[(i + 1) % na];
        for j in 0..nb {
            let b1 = b[j];
            let b2 = b[(j + 1) % nb];
            if a1 == b2 && a2 == b1 {
                // Stitch a[0..=i], b[(j+2)..]..b[..j], a[(i+1)..]
                let mut combined = Vec::with_capacity(na + nb - 2);
                for k in 0..=i {
                    combined.push(a[k]);
                }
                for step in 2..nb {
                    combined.push(b[(j + step) % nb]);
                }
                for k in (i + 1)..na {
                    combined.push(a[k]);
                }
                let pruned = prune_collinear(&combined, 0);
                if pruned.len() >= 3 && is_convex_ccw(&pruned) {
                    return Some(pruned);
                }
            }
        }
    }
    None
}

/// Reflects a CCW polygon through the origin `(-p.x, -p.y)` (preserving CCW winding).
fn reflect_ring_origin(ring_ccw: &[PointI]) -> Vec<PointI> {
    ring_ccw
        .iter()
        .map(|p| PointI::new(-p.x, -p.y))
        .collect()
}

/// Computes the exact (or convex-decomposed union) No-Fit Polygon `NFP(A, B)` with
/// single-kerf inflation `kerf_units`, where both `A` and `B` are normalized to `(0, 0)`.
/// Placing `B` at any vertex on the boundary of the resulting `Vec<PolyI>` (translated by `A`'s
/// placed origin) yields an exact candidate contact position around `A`.
pub fn compute_nfp_components(poly_a: &PolyI, poly_b: &PolyI, kerf_units: i64) -> Vec<PolyI> {
    let parts_a = decompose_to_convex(&poly_a.outer);
    let parts_b = decompose_to_convex(&poly_b.outer);
    if parts_a.is_empty() || parts_b.is_empty() {
        return Vec::new();
    }

    let kerf_oct = kerf_octagon(kerf_units);
    let mut components = Vec::with_capacity(parts_a.len() * parts_b.len());

    for ca in &parts_a {
        for cb in &parts_b {
            let neg_cb = reflect_ring_origin(cb);
            let mut sum = minkowski_sum_convex(ca, &neg_cb);
            if !kerf_oct.is_empty() && sum.len() >= 3 {
                sum = minkowski_sum_convex(&sum, &kerf_oct);
            }
            if sum.len() >= 3 {
                components.push(build_poly(&sum, &[]));
            }
        }
    }

    components
}

// ============================================================================
// 2. CACHED CONTOUR PAIR NFP STORE
// ============================================================================

/// Cache for `(part_a_id, rot_a_deg, part_b_id, rot_b_deg) -> Vec<PolyI>` NFP components.
#[derive(Debug, Clone)]
pub struct NfpCache {
    kerf_units: i64,
    entries: HashMap<(String, u16, String, u16), Vec<PolyI>>,
    hits: u64,
    misses: u64,
}

impl NfpCache {
    pub fn new(kerf_units: i64) -> Self {
        Self {
            kerf_units: kerf_units.max(0),
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Returns cached NFP components for `(part_a_id, rot_a_deg, part_b_id, rot_b_deg)`,
    /// computing and caching them on first access.
    pub fn get_or_compute(
        &mut self,
        part_a_id: &str,
        rot_a_deg: u16,
        poly_a_norm: &PolyI,
        part_b_id: &str,
        rot_b_deg: u16,
        poly_b_norm: &PolyI,
    ) -> &[PolyI] {
        let key = (
            part_a_id.to_string(),
            rot_a_deg % 360,
            part_b_id.to_string(),
            rot_b_deg % 360,
        );
        if self.entries.contains_key(&key) {
            self.hits += 1;
            return self.entries.get(&key).map(|v| v.as_slice()).unwrap_or(&[]);
        }
        self.misses += 1;
        let comps = compute_nfp_components(poly_a_norm, poly_b_norm, self.kerf_units);
        self.entries.insert(key.clone(), comps);
        self.entries.get(&key).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ============================================================================
// 3. INNER-FIT POLYGON (IFP) & EVENT-DRIVEN CANDIDATE GENERATOR
// ============================================================================

/// Metadata for a top-level polygon already placed on the current sheet, used for
/// cached NFP lookup and event-driven edge candidate generation.
#[derive(Debug, Clone)]
pub struct SheetPlacedRef {
    pub part_id: String,
    pub rot_deg: u16,
    pub origin_x: i64,
    pub origin_y: i64,
    pub poly_norm: PolyI,
    pub placed_poly: PlacedPolyI,
}

/// Computes Inner-Fit Polygon (IFP) corner/step anchor positions for placing `cand_norm`
/// inside `sheet` respecting `margin_units` (and optional `zone_clamp` box for L-shape zones).
pub fn generate_ifp_anchors(
    sheet: &PolyI,
    cand_norm: &PolyI,
    margin_units: i64,
    zone_clamp: Option<BBoxI>,
) -> Vec<PointI> {
    let mut anchors = Vec::with_capacity(16);
    if !sheet.bbox.is_valid() || !cand_norm.bbox.is_valid() {
        return anchors;
    }

    let cw = cand_norm.bbox.width();
    let ch = cand_norm.bbox.height();

    let bounds = match zone_clamp {
        Some(z) => BBoxI::new(
            z.min_x.max(sheet.bbox.min_x + margin_units),
            z.min_y.max(sheet.bbox.min_y + margin_units),
            z.max_x.min(sheet.bbox.max_x - margin_units),
            z.max_y.min(sheet.bbox.max_y - margin_units),
        ),
        None => BBoxI::new(
            sheet.bbox.min_x + margin_units,
            sheet.bbox.min_y + margin_units,
            sheet.bbox.max_x - margin_units,
            sheet.bbox.max_y - margin_units,
        ),
    };

    if bounds.width() + VERIFY_EPS_UNITS < cw || bounds.height() + VERIFY_EPS_UNITS < ch {
        return anchors;
    }

    let min_x = bounds.min_x;
    let min_y = bounds.min_y;
    let max_x = (bounds.max_x - cw).max(min_x);
    let max_y = (bounds.max_y - ch).max(min_y);

    // 4 IFP corners of the usable region
    anchors.push(PointI::new(min_x, min_y));
    anchors.push(PointI::new(max_x, min_y));
    anchors.push(PointI::new(min_x, max_y));
    anchors.push(PointI::new(max_x, max_y));

    // For non-rectangular / stepped sheets, also include concave step corners & shifted edges
    if !is_axis_aligned_rect(sheet) {
        let mut xs: Vec<i64> = Vec::with_capacity(sheet.outer.len() * 2 + 2);
        let mut ys: Vec<i64> = Vec::with_capacity(sheet.outer.len() * 2 + 2);
        xs.push(min_x);
        xs.push(max_x);
        ys.push(min_y);
        ys.push(max_y);

        for p in &sheet.outer {
            xs.push(p.x + margin_units);
            xs.push(p.x - margin_units - cw);
            ys.push(p.y + margin_units);
            ys.push(p.y - margin_units - ch);
        }
        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();

        for &x in &xs {
            if x < min_x - VERIFY_EPS_UNITS || x > max_x + VERIFY_EPS_UNITS {
                continue;
            }
            for &y in &ys {
                if y < min_y - VERIFY_EPS_UNITS || y > max_y + VERIFY_EPS_UNITS {
                    continue;
                }
                anchors.push(PointI::new(x.clamp(min_x, max_x), y.clamp(min_y, max_y)));
            }
        }
    }

    anchors
}

/// Generates candidate origins for placing `(cand_id, cand_rot, cand_norm)` on a sheet:
/// 1. IFP corners & non-rectangular step anchors
/// 2. Cached NFP vertices & edge projections against every already-placed top-level part
/// 3. Fast event-driven edge coordinates (`margin`, `existing.max_x + kerf`, `existing.min_x`,
///    `existing.max_y + kerf`, `existing.min_y`)
pub fn generate_nfp_candidates(
    sheet: &PolyI,
    placed_refs: &[SheetPlacedRef],
    cand_id: &str,
    cand_rot: u16,
    cand_norm: &PolyI,
    margin_units: i64,
    kerf_units: i64,
    zone_clamp: Option<BBoxI>,
    cache: &mut NfpCache,
) -> Vec<PointI> {
    let cw = cand_norm.bbox.width();
    let ch = cand_norm.bbox.height();
    let usable = match zone_clamp {
        Some(z) => BBoxI::new(
            z.min_x.max(sheet.bbox.min_x + margin_units),
            z.min_y.max(sheet.bbox.min_y + margin_units),
            z.max_x.min(sheet.bbox.max_x - margin_units),
            z.max_y.min(sheet.bbox.max_y - margin_units),
        ),
        None => BBoxI::new(
            sheet.bbox.min_x + margin_units,
            sheet.bbox.min_y + margin_units,
            sheet.bbox.max_x - margin_units,
            sheet.bbox.max_y - margin_units,
        ),
    };
    if usable.width() + VERIFY_EPS_UNITS < cw || usable.height() + VERIFY_EPS_UNITS < ch {
        return Vec::new();
    }

    let min_x = usable.min_x;
    let min_y = usable.min_y;
    let max_x = (usable.max_x - cw).max(min_x);
    let max_y = (usable.max_y - ch).max(min_y);

    let mut seen: HashSet<(i64, i64)> = HashSet::with_capacity(128);
    let mut out: Vec<PointI> = Vec::with_capacity(128);

    let mut push_cand = |x: i64, y: i64| {
        if x < min_x - VERIFY_EPS_UNITS
            || x > max_x + VERIFY_EPS_UNITS
            || y < min_y - VERIFY_EPS_UNITS
            || y > max_y + VERIFY_EPS_UNITS
        {
            return;
        }
        let cx = x.clamp(min_x, max_x);
        let cy = y.clamp(min_y, max_y);
        if seen.insert((cx, cy)) {
            out.push(PointI::new(cx, cy));
        }
    };

    // 1. IFP anchors
    for p in generate_ifp_anchors(sheet, cand_norm, margin_units, zone_clamp) {
        push_cand(p.x, p.y);
    }

    // 2. Event-driven edge lines from placed items + sheet boundaries
    let mut x_events: Vec<i64> = Vec::with_capacity(placed_refs.len() * 3 + 4);
    let mut y_events: Vec<i64> = Vec::with_capacity(placed_refs.len() * 3 + 4);
    x_events.push(min_x);
    x_events.push(max_x);
    y_events.push(min_y);
    y_events.push(max_y);

    for pref in placed_refs {
        if pref.placed_poly.parent_piece_id.is_some() {
            continue;
        }
        let pb = pref.placed_poly.poly.bbox;

        // Cached NFP vertices & edge midpoints shifted by placed part origin
        let nfp_comps = cache.get_or_compute(
            &pref.part_id,
            pref.rot_deg,
            &pref.poly_norm,
            cand_id,
            cand_rot,
            cand_norm,
        );
        for comp in nfp_comps {
            let n = comp.outer.len();
            for i in 0..n {
                let v = comp.outer[i];
                let vx = pref.origin_x + v.x;
                let vy = pref.origin_y + v.y;
                push_cand(vx, vy);

                // Project onto sheet base edges (y = min_y, x = min_x) when edge crosses them
                let v_next = comp.outer[(i + 1) % n];
                let nx = pref.origin_x + v_next.x;
                let ny = pref.origin_y + v_next.y;
                if (vy <= min_y && ny >= min_y) || (ny <= min_y && vy >= min_y) {
                    if ny != vy {
                        let t = (min_y - vy) as f64 / (ny - vy) as f64;
                        let ix = (vx as f64 + t * (nx - vx) as f64).round() as i64;
                        push_cand(ix, min_y);
                    }
                }
                if (vx <= min_x && nx >= min_x) || (nx <= min_x && vx >= min_x) {
                    if nx != vx {
                        let t = (min_x - vx) as f64 / (nx - vx) as f64;
                        let iy = (vy as f64 + t * (ny - vy) as f64).round() as i64;
                        push_cand(min_x, iy);
                    }
                }
            }
        }

        // Exact event-driven edge coordinates
        let xr = pb.max_x + kerf_units;
        let xl = pb.min_x;
        let xl_left = pb.min_x - cw - kerf_units;
        let yt = pb.max_y + kerf_units;
        let yb = pb.min_y;
        let yb_below = pb.min_y - ch - kerf_units;

        // Immediate adjacent touches around this placed part
        push_cand(xr, yb);
        push_cand(xr, min_y);
        push_cand(xl, yt);
        push_cand(min_x, yt);
        push_cand(xl_left, yb);
        push_cand(xl, yb_below);

        x_events.push(xr);
        x_events.push(xl);
        x_events.push(xl_left);
        y_events.push(yt);
        y_events.push(yb);
        y_events.push(yb_below);
    }

    // Cross-product of compact event lines (capped cleanly to stay sub-millisecond on large sheets)
    x_events.sort_unstable();
    x_events.dedup();
    y_events.sort_unstable();
    y_events.dedup();

    let x_valid: Vec<i64> = x_events
        .into_iter()
        .filter(|&x| x >= min_x - VERIFY_EPS_UNITS && x <= max_x + VERIFY_EPS_UNITS)
        .collect();
    let y_valid: Vec<i64> = y_events
        .into_iter()
        .filter(|&y| y >= min_y - VERIFY_EPS_UNITS && y <= max_y + VERIFY_EPS_UNITS)
        .collect();

    let x_step = (x_valid.len() / 24).max(1);
    let y_step = (y_valid.len() / 24).max(1);
    for &x in x_valid.iter().step_by(x_step) {
        for &y in y_valid.iter().step_by(y_step) {
            push_cand(x, y);
        }
    }

    out
}

/// Evaluates all cached NFP + event-driven candidates (plus same-sheet conservative `MaxRects`
/// fallback if needed) to find the optimal valid `(x, y, poly)` position for placing a single
/// part on the current sheet.
///
/// `score_fn` maps `(x, y, cand_bbox)` to a lexicographic `(i64, i64, i64)` score (smaller is better).
#[allow(clippy::too_many_arguments)]
pub fn find_best_nfp_position<F>(
    sheet: &PolyI,
    placed_refs: &[SheetPlacedRef],
    placed_polys: &[PlacedPolyI],
    cand_id: &str,
    cand_rot: u16,
    cand_norm: &PolyI,
    margin_units: i64,
    kerf_units: i64,
    zone_clamp: Option<BBoxI>,
    cache: &mut NfpCache,
    score_fn: F,
) -> Option<(i64, i64, PolyI, (i64, i64, i64))>
where
    F: Fn(i64, i64, BBoxI) -> (i64, i64, i64),
{
    let candidates = generate_nfp_candidates(
        sheet,
        placed_refs,
        cand_id,
        cand_rot,
        cand_norm,
        margin_units,
        kerf_units,
        zone_clamp,
        cache,
    );

    let mut best: Option<(i64, i64, PolyI, (i64, i64, i64))> = None;

    for pt in candidates {
        let cand_bbox = BBoxI::new(
            pt.x,
            pt.y,
            pt.x + cand_norm.bbox.width(),
            pt.y + cand_norm.bbox.height(),
        );
        if let Some(z) = zone_clamp {
            if cand_bbox.min_x < z.min_x - VERIFY_EPS_UNITS
                || cand_bbox.max_x > z.max_x + VERIFY_EPS_UNITS
                || cand_bbox.min_y < z.min_y - VERIFY_EPS_UNITS
                || cand_bbox.max_y > z.max_y + VERIFY_EPS_UNITS
            {
                continue;
            }
        }
        let sc = score_fn(pt.x, pt.y, cand_bbox);
        if let Some((_, _, _, best_sc)) = &best {
            if sc >= *best_sc {
                continue;
            }
        }

        let translated = translate_poly(cand_norm, pt.x, pt.y);
        if can_place_top_level(&translated, sheet, placed_polys, margin_units, kerf_units) {
            best = Some((pt.x, pt.y, translated, sc));
        }
    }

    if best.is_some() {
        return best;
    }

    // Same-sheet conservative MaxRects fallback (never open a new sheet while open pocket exists!)
    let fallback_bounds = match zone_clamp {
        Some(z) => BBoxI::new(
            z.min_x.max(sheet.bbox.min_x + margin_units),
            z.min_y.max(sheet.bbox.min_y + margin_units),
            z.max_x.min(sheet.bbox.max_x - margin_units),
            z.max_y.min(sheet.bbox.max_y - margin_units),
        ),
        None => BBoxI::new(
            sheet.bbox.min_x + margin_units,
            sheet.bbox.min_y + margin_units,
            sheet.bbox.max_x - margin_units,
            sheet.bbox.max_y - margin_units,
        ),
    };
    if fallback_bounds.width() + VERIFY_EPS_UNITS >= cand_norm.bbox.width()
        && fallback_bounds.height() + VERIFY_EPS_UNITS >= cand_norm.bbox.height()
    {
        let mut mr_bin = MaxRectsBin::new(fallback_bounds, kerf_units);
        for p in placed_polys {
            if p.parent_piece_id.is_none() {
                mr_bin.insert_obstacle(p.poly.bbox);
            }
        }
        let long_axis_vertical = sheet.bbox.height() >= sheet.bbox.width();
        for heuristic in [
            MaxRectsHeuristic::BottomLeft,
            MaxRectsHeuristic::BestShortSideFit,
            MaxRectsHeuristic::BestAreaFit,
        ] {
            if let Some((fx, fy, _)) = mr_bin.find_best_slot(
                cand_norm.bbox.width(),
                cand_norm.bbox.height(),
                heuristic,
                long_axis_vertical,
            ) {
                let translated = translate_poly(cand_norm, fx, fy);
                if can_place_top_level(&translated, sheet, placed_polys, margin_units, kerf_units) {
                    let sc = score_fn(fx, fy, translated.bbox);
                    return Some((fx, fy, translated, sc));
                }
            }
        }
    }

    None
}

// ============================================================================
// 4. COMPLEMENTARY PAIR CLUSTERER (0° + 180° HEAD-TO-TAIL INTERLOCKING)
// ============================================================================

/// Pre-coupled head-to-tail complementary pair (`0° + 180°`) for tapered/curved parts.
#[derive(Debug, Clone)]
pub struct ComplementaryPair {
    pub part_id: String,
    pub rot_a_deg: u16,
    pub rot_b_deg: u16,
    /// Relative origin of member A inside the normalized pair bbox.
    pub offset_a: PointI,
    /// Relative origin of member B inside the normalized pair bbox.
    pub offset_b: PointI,
    /// Member A already positioned at `offset_a`.
    pub poly_a_in_pair: PolyI,
    /// Member B already positioned at `offset_b`.
    pub poly_b_in_pair: PolyI,
    /// Combined bounding box normalized to `(0, 0)`.
    pub combined_bbox: BBoxI,
    /// Convex hull of `poly_a_in_pair ∪ poly_b_in_pair` for fast NFP broadphase.
    pub combined_hull: PolyI,
    /// Fractional bounding-box area saved relative to 2 independent placements (`> 0.04`).
    pub efficiency_gain: f64,
}

impl ComplementaryPair {
    /// Returns a rotated version of this complementary pair (`0°`, `90°`, `180°`, or `270°`
    /// permitted by `rotation_mode`), preserving exact single-kerf spacing between members.
    pub fn rotated_cluster(&self, cluster_rot_deg: u16) -> Option<ComplementaryPair> {
        let cr = cluster_rot_deg % 360;
        if cr == 0 {
            return Some(self.clone());
        }
        // Rotate member A and member B around the pair origin together, then normalize to (0, 0)
        let rot_a_raw = crate::kernel::rotate_ring_around_origin(&self.poly_a_in_pair.outer, cr as f64);
        let rot_b_raw = crate::kernel::rotate_ring_around_origin(&self.poly_b_in_pair.outer, cr as f64);
        let mut all_pts = Vec::with_capacity(rot_a_raw.len() + rot_b_raw.len());
        all_pts.extend_from_slice(&rot_a_raw);
        all_pts.extend_from_slice(&rot_b_raw);
        let union_box = compute_bbox(&all_pts);
        if !union_box.is_valid() {
            return None;
        }
        let sx = -union_box.min_x;
        let sy = -union_box.min_y;

        let shift_ring = |ring: &[PointI]| -> Vec<PointI> {
            ring.iter().map(|p| PointI::new(p.x + sx, p.y + sy)).collect()
        };

        let holes_a: Vec<Vec<PointI>> = self
            .poly_a_in_pair
            .holes
            .iter()
            .map(|h| shift_ring(&crate::kernel::rotate_ring_around_origin(h, cr as f64)))
            .collect();
        let holes_b: Vec<Vec<PointI>> = self
            .poly_b_in_pair
            .holes
            .iter()
            .map(|h| shift_ring(&crate::kernel::rotate_ring_around_origin(h, cr as f64)))
            .collect();

        let poly_a_in_pair = build_poly(&shift_ring(&rot_a_raw), &holes_a);
        let poly_b_in_pair = build_poly(&shift_ring(&rot_b_raw), &holes_b);
        let offset_a = PointI::new(poly_a_in_pair.bbox.min_x, poly_a_in_pair.bbox.min_y);
        let offset_b = PointI::new(poly_b_in_pair.bbox.min_x, poly_b_in_pair.bbox.min_y);

        let mut hull_pts = Vec::with_capacity(poly_a_in_pair.outer.len() + poly_b_in_pair.outer.len());
        hull_pts.extend_from_slice(&poly_a_in_pair.outer);
        hull_pts.extend_from_slice(&poly_b_in_pair.outer);
        let combined_hull = build_poly(&convex_hull(&hull_pts), &[]);
        let combined_bbox = combined_hull.bbox;

        Some(ComplementaryPair {
            part_id: self.part_id.clone(),
            rot_a_deg: (self.rot_a_deg + cr) % 360,
            rot_b_deg: (self.rot_b_deg + cr) % 360,
            offset_a,
            offset_b,
            poly_a_in_pair,
            poly_b_in_pair,
            combined_bbox,
            combined_hull,
            efficiency_gain: self.efficiency_gain,
        })
    }
}

/// Tests a head-to-tail `0° + 180°` complementary pair for `part` using cached NFP contact
/// offsets. Keeps the pair ONLY when combined bounding efficiency beats two single placements
/// by at least `4%` (ideal for triangles, trapezoids, gussets, curved brackets, and wedges).
pub fn build_complementary_pair(
    part: &NestPartInputV1,
    kerf_units: i64,
    cache: &mut NfpCache,
) -> Option<ComplementaryPair> {
    if part.qty < 2 || matches!(part.rotation_mode, RotationMode::Fixed0) {
        return None;
    }

    let base = normalize_poly_to_origin(&build_poly_from_mm(&part.outer_mm, &part.holes_mm));
    if base.outer.len() < 3 || !base.bbox.is_valid() {
        return None;
    }
    // Nearly pure rectangles cannot gain efficiency from 0°+180° nesting
    if compute_rectangularity(&base) >= 0.94 {
        return None;
    }

    let poly_0 = base;
    let poly_180 = rotate_poly_normalized(&poly_0, 180.0);
    let single_bbox_area = poly_0.bbox.area_i128();
    if single_bbox_area <= 0 {
        return None;
    }

    let nfp_comps = cache.get_or_compute(&part.id, 0, &poly_0, &part.id, 180, &poly_180);
    let mut cand_offsets: Vec<PointI> = Vec::with_capacity(64);
    for comp in nfp_comps {
        let n = comp.outer.len();
        for i in 0..n {
            let a = comp.outer[i];
            let b = comp.outer[(i + 1) % n];
            cand_offsets.push(a);
            cand_offsets.push(PointI::new((a.x + b.x) / 2, (a.y + b.y) / 2));
        }
    }

    let mut best: Option<(i128, i64, PointI)> = None;
    for off in cand_offsets {
        let shifted_b = translate_poly(&poly_180, off.x, off.y);
        if !polygons_clear_with_kerf(&poly_0, &shifted_b, kerf_units, VERIFY_EPS_UNITS) {
            continue;
        }
        let u_min_x = poly_0.bbox.min_x.min(shifted_b.bbox.min_x);
        let u_min_y = poly_0.bbox.min_y.min(shifted_b.bbox.min_y);
        let u_max_x = poly_0.bbox.max_x.max(shifted_b.bbox.max_x);
        let u_max_y = poly_0.bbox.max_y.max(shifted_b.bbox.max_y);
        let ub = BBoxI::new(u_min_x, u_min_y, u_max_x, u_max_y);
        let area = ub.area_i128();
        let perim = ub.width() + ub.height();
        match best {
            None => best = Some((area, perim, off)),
            Some((ba, bp, _)) if (area, perim) < (ba, bp) => best = Some((area, perim, off)),
            _ => {}
        }
    }

    let (pair_area, _, best_off) = best?;
    let two_singles = 2 * single_bbox_area;
    // Keep pair strictly if combined bounding efficiency beats single placements (>= 4% saving)
    if pair_area * 100 >= two_singles * 96 {
        return None;
    }

    let shifted_b = translate_poly(&poly_180, best_off.x, best_off.y);
    let min_x = poly_0.bbox.min_x.min(shifted_b.bbox.min_x);
    let min_y = poly_0.bbox.min_y.min(shifted_b.bbox.min_y);

    let poly_a_in_pair = translate_poly(&poly_0, -min_x, -min_y);
    let poly_b_in_pair = translate_poly(&shifted_b, -min_x, -min_y);
    let offset_a = PointI::new(poly_a_in_pair.bbox.min_x, poly_a_in_pair.bbox.min_y);
    let offset_b = PointI::new(poly_b_in_pair.bbox.min_x, poly_b_in_pair.bbox.min_y);

    let mut hull_pts = Vec::with_capacity(poly_a_in_pair.outer.len() + poly_b_in_pair.outer.len());
    hull_pts.extend_from_slice(&poly_a_in_pair.outer);
    hull_pts.extend_from_slice(&poly_b_in_pair.outer);
    let combined_hull = build_poly(&convex_hull(&hull_pts), &[]);
    let combined_bbox = combined_hull.bbox;

    let efficiency_gain = 1.0 - (pair_area as f64) / (two_singles as f64);

    Some(ComplementaryPair {
        part_id: part.id.clone(),
        rot_a_deg: 0,
        rot_b_deg: 180,
        offset_a,
        offset_b,
        poly_a_in_pair,
        poly_b_in_pair,
        combined_bbox,
        combined_hull,
        efficiency_gain,
    })
}

// ============================================================================
// 5. HOLE-IN-PART PACKER (ZERO-COST SHORT-CIRCUIT WHEN NO HOLES EXIST)
// ============================================================================

/// Lightweight candidate descriptor passed into the Hole-in-Part packer.
#[derive(Debug, Clone)]
pub struct HolePackItem {
    pub part_idx: usize,
    pub instance_index: u32,
    pub priority_rank: u8,
    pub area2: i128,
}

/// Prepared part orientations shared across NFP and Hole-in-Part packing.
#[derive(Debug, Clone)]
pub struct NfpPartCatalogEntry {
    pub part_id: String,
    pub priority_rank: u8,
    pub rotation_mode: RotationMode,
    pub base_poly: PolyI,
    pub has_holes: bool,
    pub orientations: Vec<(u16, PolyI)>,
}

pub fn build_nfp_part_catalog(parts: &[NestPartInputV1]) -> Vec<NfpPartCatalogEntry> {
    let mut catalog = Vec::with_capacity(parts.len());
    for part in parts {
        let base_poly =
            normalize_poly_to_origin(&build_poly_from_mm(&part.outer_mm, &part.holes_mm));
        let angles = allowed_angles_deg(part.rotation_mode);
        let mut orientations: Vec<(u16, PolyI)> = Vec::with_capacity(angles.len());
        for deg in angles {
            let rot = rotate_poly_normalized(&base_poly, deg as f64);
            if rot.outer.len() >= 3 && rot.bbox.width() > 0 && rot.bbox.height() > 0 {
                orientations.push((deg, rot));
            }
        }
        if orientations.is_empty() && base_poly.outer.len() >= 3 {
            orientations.push((0, base_poly.clone()));
        }

        let priority_rank = match part.priority {
            PartPriority::High => 0,
            PartPriority::Normal => 1,
            PartPriority::Filler => 2,
        };

        catalog.push(NfpPartCatalogEntry {
            part_id: part.id.clone(),
            priority_rank,
            rotation_mode: part.rotation_mode,
            has_holes: !base_poly.holes.is_empty(),
            base_poly,
            orientations,
        });
    }
    catalog
}

/// Packs compatible unplaced smaller parts inside internal cutout holes of already-placed
/// host parts on `sheet_index`, respecting `kerf_units` clearance against both the hole
/// boundary and sibling child parts inside the same hole.
///
/// Short-circuits immediately (`0 ms`) if `enable_hole_nesting == false` or no placed host
/// on this sheet contains any internal hole.
///
/// Every placed child is tagged with `parent_piece_id: Some(host.part_id.clone())` so downstream
/// CNC toolpaths cut inner child profiles before cutting the host's internal cutout.
pub fn pack_parts_into_host_holes(
    enable_hole_nesting: bool,
    sheet_index: u32,
    kerf_units: i64,
    catalog: &[NfpPartCatalogEntry],
    placed_polys: &mut Vec<PlacedPolyI>,
    placements_out: &mut Vec<NestPlacementV1>,
    remaining: &mut Vec<HolePackItem>,
    cache: &mut NfpCache,
) -> usize {
    // Immediate 0 ms short-circuit when disabled, empty, or zero holes exist on this sheet
    if !enable_hole_nesting || remaining.is_empty() {
        return 0;
    }
    let host_indices: Vec<usize> = placed_polys
        .iter()
        .enumerate()
        .filter(|(_, p)| p.parent_piece_id.is_none() && !p.poly.holes.is_empty())
        .map(|(idx, _)| idx)
        .collect();
    if host_indices.is_empty() {
        return 0;
    }

    let kerf = kerf_units.max(0);
    let eps = VERIFY_EPS_UNITS;
    let mut total_nested = 0usize;

    for host_idx in host_indices {
        if remaining.is_empty() {
            break;
        }
        let host_part_id = placed_polys[host_idx].part_id.clone();
        let host_holes = placed_polys[host_idx].poly.holes.clone();

        for hole_ring in &host_holes {
            if remaining.is_empty() {
                break;
            }
            let hole_bbox = compute_bbox(hole_ring);
            let hole_area2 = signed_area2(hole_ring).abs();
            let inner_min_x = hole_bbox.min_x + kerf;
            let inner_min_y = hole_bbox.min_y + kerf;
            let inner_max_x = hole_bbox.max_x - kerf;
            let inner_max_y = hole_bbox.max_y - kerf;
            let inner_w = inner_max_x - inner_min_x;
            let inner_h = inner_max_y - inner_min_y;
            if inner_w <= 0 || inner_h <= 0 || hole_area2 <= 0 {
                continue;
            }
            let hole_center = centroid(hole_ring);

            // Track children already nested inside THIS specific hole
            let mut children_in_hole: Vec<(String, u16, i64, i64, PolyI, PolyI)> = Vec::new();

            let mut item_idx = 0usize;
            while item_idx < remaining.len() {
                let part_idx = remaining[item_idx].part_idx;
                let instance_index = remaining[item_idx].instance_index;
                let entry = &catalog[part_idx];

                // Quick area & bounding rejection
                if entry.base_poly.signed_area2_outer >= hole_area2 {
                    item_idx += 1;
                    continue;
                }

                let mut best_fit: Option<(i64, i64, u16, PolyI, PolyI, (i64, i64))> = None;

                for (rot_deg, rot_poly) in &entry.orientations {
                    let pw = rot_poly.bbox.width();
                    let ph = rot_poly.bbox.height();
                    if pw > inner_w + eps || ph > inner_h + eps {
                        continue;
                    }

                    let max_cx = (inner_max_x - pw).max(inner_min_x);
                    let max_cy = (inner_max_y - ph).max(inner_min_y);

                    let mut cand_pts: Vec<PointI> = Vec::with_capacity(48);

                    // 1. Concentric centroid anchor (ideal for rings/washers)
                    let center_x = (hole_center.x - pw / 2).clamp(inner_min_x, max_cx);
                    let center_y = (hole_center.y - ph / 2).clamp(inner_min_y, max_cy);
                    cand_pts.push(PointI::new(center_x, center_y));

                    // 2. Event-driven & cached NFP anchors against siblings already in this hole
                    for (sib_id, sib_rot, sib_ox, sib_oy, sib_norm, sib_placed) in &children_in_hole
                    {
                        let sb = sib_placed.bbox;
                        cand_pts.push(PointI::new(sb.max_x + kerf, sb.min_y));
                        cand_pts.push(PointI::new(sb.min_x, sb.max_y + kerf));
                        cand_pts.push(PointI::new(sb.min_x - pw - kerf, sb.min_y));
                        cand_pts.push(PointI::new(sb.min_x, sb.min_y - ph - kerf));

                        let nfp_comps = cache.get_or_compute(
                            sib_id,
                            *sib_rot,
                            sib_norm,
                            &entry.part_id,
                            *rot_deg,
                            rot_poly,
                        );
                        for comp in nfp_comps {
                            for v in &comp.outer {
                                cand_pts.push(PointI::new(sib_ox + v.x, sib_oy + v.y));
                            }
                        }
                    }

                    // 3. Compact grid sweep across the inward-offset hole interior to pack multiple parts
                    let grid_steps = 8i64;
                    let span_x = (max_cx - inner_min_x).max(0);
                    let span_y = (max_cy - inner_min_y).max(0);
                    for gy in 0..=grid_steps {
                        let cy = inner_min_y + (span_y * gy) / grid_steps;
                        for gx in 0..=grid_steps {
                            let cx = inner_min_x + (span_x * gx) / grid_steps;
                            cand_pts.push(PointI::new(cx, cy));
                        }
                    }

                    for pt in cand_pts {
                        if pt.x < inner_min_x - eps
                            || pt.x > max_cx + eps
                            || pt.y < inner_min_y - eps
                            || pt.y > max_cy + eps
                        {
                            continue;
                        }
                        let cx = pt.x.clamp(inner_min_x, max_cx);
                        let cy = pt.y.clamp(inner_min_y, max_cy);

                        // Prefer bottom-left packing inside the hole so multiple washers tile cleanly
                        let score = (cy, cx);
                        if let Some((_, _, _, _, _, b_score)) = &best_fit {
                            if score >= *b_score {
                                continue;
                            }
                        }

                        let cand_poly = translate_poly(rot_poly, cx, cy);
                        let (inside_ok, _) =
                            is_ring_inside_ring(&cand_poly.outer, hole_ring, kerf, eps);
                        if !inside_ok {
                            continue;
                        }

                        let mut clear_sibs = true;
                        for (_, _, _, _, _, sib_placed) in &children_in_hole {
                            if !polygons_clear_with_kerf(&cand_poly, sib_placed, kerf, eps) {
                                clear_sibs = false;
                                break;
                            }
                        }
                        if clear_sibs {
                            best_fit = Some((
                                cx,
                                cy,
                                *rot_deg,
                                rot_poly.clone(),
                                cand_poly,
                                score,
                            ));
                        }
                    }
                }

                if let Some((cx, cy, rot_deg, rot_norm, placed_poly, _)) = best_fit {
                    children_in_hole.push((
                        entry.part_id.clone(),
                        rot_deg,
                        cx,
                        cy,
                        rot_norm,
                        placed_poly.clone(),
                    ));
                    placed_polys.push(PlacedPolyI {
                        part_id: entry.part_id.clone(),
                        poly: placed_poly,
                        parent_piece_id: Some(host_part_id.clone()),
                    });
                    placements_out.push(NestPlacementV1 {
                        part_id: entry.part_id.clone(),
                        instance_index,
                        sheet_index,
                        x_mm: round_mm_3(units_to_mm(cx)),
                        y_mm: round_mm_3(units_to_mm(cy)),
                        rotation_deg: round_mm_3(rot_deg as f64),
                        parent_piece_id: Some(host_part_id.clone()),
                        locked: None,
                    });
                    remaining.remove(item_idx);
                    total_nested += 1;
                } else {
                    item_idx += 1;
                }
            }
        }
    }

    total_nested
}

// ============================================================================
// 6. FULL MULTI-SHEET TRUE-SHAPE NFP SOLVER
// ============================================================================

/// Solves a full multi-sheet nesting request using cached NFP/IFP placements,
/// optional `0° + 180°` complementary pair clustering, optional Hole-in-Part packing,
/// and a same-sheet conservative `MaxRects` fallback safety net.
pub fn solve_nfp(request: &NestRequestV1) -> SolverLayout {
    let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
    if sheet.outer.len() < 3 {
        return SolverLayout {
            placements: Vec::new(),
            sheets_count: 0,
            used_length_mm: 0.0,
            yield_pct: 0.0,
            unplaced_count: request.parts.iter().map(|p| p.qty).sum(),
            strategy: "nfp_invalid_sheet".to_string(),
        };
    }

    let margin_units = mm_to_units(request.margin_mm.max(0.0));
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));
    let long_axis_vertical = sheet.bbox.height() >= sheet.bbox.width();
    let catalog = build_nfp_part_catalog(&request.parts);
    let mut cache = NfpCache::new(kerf_units);

    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(catalog.len());
    for (idx, c) in catalog.iter().enumerate() {
        id_to_idx.insert(c.part_id.as_str(), idx);
    }

    // Track locked placements
    let mut locked_keys: HashSet<(String, u32)> = HashSet::new();
    let mut locked_by_sheet: HashMap<u32, Vec<&NestPlacementV1>> = HashMap::new();
    let mut max_locked_sheet: Option<u32> = None;
    for lp in &request.locked_placements {
        locked_keys.insert((lp.part_id.clone(), lp.instance_index));
        locked_by_sheet.entry(lp.sheet_index).or_default().push(lp);
        max_locked_sheet = Some(match max_locked_sheet {
            Some(prev) => prev.max(lp.sheet_index),
            None => lp.sheet_index,
        });
    }

    // Pre-compute complementary 0°+180° pairs when enabled
    let mut pair_templates: HashMap<usize, ComplementaryPair> = HashMap::new();
    if request.enable_pair_clustering {
        for (idx, part) in request.parts.iter().enumerate() {
            if let Some(pair) = build_complementary_pair(part, kerf_units, &mut cache) {
                pair_templates.insert(idx, pair);
            }
        }
    }

    // Expand unlocked remaining work items sorted by Priority -> Area Desc -> MaxDim Desc
    let mut remaining: Vec<HolePackItem> = Vec::new();
    for (part_idx, part) in request.parts.iter().enumerate() {
        let entry = &catalog[part_idx];
        for inst_idx in 0..part.qty {
            if locked_keys.contains(&(part.id.clone(), inst_idx)) {
                continue;
            }
            remaining.push(HolePackItem {
                part_idx,
                instance_index: inst_idx,
                priority_rank: entry.priority_rank,
                area2: entry.base_poly.signed_area2_outer,
            });
        }
    }

    remaining.sort_by(|a, b| {
        a.priority_rank
            .cmp(&b.priority_rank)
            .then_with(|| b.area2.cmp(&a.area2))
            .then_with(|| a.part_idx.cmp(&b.part_idx))
            .then_with(|| a.instance_index.cmp(&b.instance_index))
    });

    let mut placements: Vec<NestPlacementV1> =
        Vec::with_capacity(remaining.len() + request.locked_placements.len());
    let mut placed_net_area2: i128 = 0;
    let mut sheet_idx: u32 = 0;
    let mut last_sheet_used_units: i64 = 0;

    loop {
        let has_locked = locked_by_sheet.contains_key(&sheet_idx);
        if remaining.is_empty() && max_locked_sheet.map_or(true, |ms| sheet_idx > ms) {
            break;
        }

        let mut placed_polys: Vec<PlacedPolyI> = Vec::new();
        let mut placed_refs: Vec<SheetPlacedRef> = Vec::new();
        let mut placed_on_sheet = 0usize;

        // Seed locked placements on this sheet
        if let Some(locked_list) = locked_by_sheet.get(&sheet_idx) {
            for lp in locked_list {
                if let Some(&p_idx) = id_to_idx.get(lp.part_id.as_str()) {
                    let rot_deg = (lp.rotation_deg.round().rem_euclid(360.0)) as u16;
                    let rot_norm = rotate_poly_normalized(&catalog[p_idx].base_poly, lp.rotation_deg);
                    let lx = mm_to_units(lp.x_mm);
                    let ly = mm_to_units(lp.y_mm);
                    let poly = translate_poly(&rot_norm, lx, ly);
                    let pp = PlacedPolyI {
                        part_id: lp.part_id.clone(),
                        poly,
                        parent_piece_id: lp.parent_piece_id.clone(),
                    };
                    if lp.parent_piece_id.is_none() {
                        placed_refs.push(SheetPlacedRef {
                            part_id: lp.part_id.clone(),
                            rot_deg,
                            origin_x: lx,
                            origin_y: ly,
                            poly_norm: rot_norm,
                            placed_poly: pp.clone(),
                        });
                    }
                    placed_polys.push(pp);
                    placed_net_area2 += catalog[p_idx].base_poly.net_area2;
                    placements.push((*lp).clone());
                    placed_on_sheet += 1;
                }
            }
        }

        let score_bl = |x: i64, y: i64, bbox: BBoxI| -> (i64, i64, i64) {
            if long_axis_vertical {
                (bbox.max_y, y, x)
            } else {
                (bbox.max_x, x, y)
            }
        };

        // Pass 1: Place top-level parts (using complementary pairs when available & beneficial)
        let mut idx = 0usize;
        while idx < remaining.len() {
            let p_idx = remaining[idx].part_idx;
            let entry = &catalog[p_idx];

            // Try complementary pair if enabled and at least 2 instances of this SKU remain
            let second_pos = if pair_templates.contains_key(&p_idx) {
                remaining
                    .iter()
                    .enumerate()
                    .skip(idx + 1)
                    .find(|(_, it)| it.part_idx == p_idx)
                    .map(|(pos, _)| pos)
            } else {
                None
            };

            if let (Some(pair_base), Some(pos2)) = (pair_templates.get(&p_idx), second_pos) {
                let cluster_rots: &[u16] = match entry.rotation_mode {
                    RotationMode::Free90 | RotationMode::Fine15 => &[0, 90],
                    RotationMode::Grain180 | RotationMode::Fixed0 => &[0],
                };
                let mut best_pair: Option<(i64, i64, ComplementaryPair, (i64, i64, i64))> = None;

                for &cr in cluster_rots {
                    if let Some(cluster) = pair_base.rotated_cluster(cr) {
                        let pair_id = format!("{}__pair", entry.part_id);
                        let cands = generate_nfp_candidates(
                            &sheet,
                            &placed_refs,
                            &pair_id,
                            cr,
                            &cluster.combined_hull,
                            margin_units,
                            kerf_units,
                            None,
                            &mut cache,
                        );
                        for pt in cands {
                            let cbox = BBoxI::new(
                                pt.x,
                                pt.y,
                                pt.x + cluster.combined_bbox.width(),
                                pt.y + cluster.combined_bbox.height(),
                            );
                            let sc = score_bl(pt.x, pt.y, cbox);
                            if let Some((_, _, _, b_sc)) = &best_pair {
                                if sc >= *b_sc {
                                    continue;
                                }
                            }
                            let pa = translate_poly(&cluster.poly_a_in_pair, pt.x, pt.y);
                            let pb = translate_poly(&cluster.poly_b_in_pair, pt.x, pt.y);
                            if can_place_top_level(&pa, &sheet, &placed_polys, margin_units, kerf_units)
                                && can_place_top_level(&pb, &sheet, &placed_polys, margin_units, kerf_units)
                            {
                                best_pair = Some((pt.x, pt.y, cluster.clone(), sc));
                            }
                        }
                    }
                }

                if let Some((px, py, cluster, _)) = best_pair {
                    let inst2 = remaining.remove(pos2);
                    let inst1 = remaining.remove(idx);

                    let ax = px + cluster.offset_a.x;
                    let ay = py + cluster.offset_a.y;
                    let bx = px + cluster.offset_b.x;
                    let by = py + cluster.offset_b.y;

                    let poly_a = translate_poly(&cluster.poly_a_in_pair, px, py);
                    let poly_b = translate_poly(&cluster.poly_b_in_pair, px, py);
                    let norm_a = rotate_poly_normalized(&entry.base_poly, cluster.rot_a_deg as f64);
                    let norm_b = rotate_poly_normalized(&entry.base_poly, cluster.rot_b_deg as f64);

                    let ppa = PlacedPolyI {
                        part_id: entry.part_id.clone(),
                        poly: poly_a,
                        parent_piece_id: None,
                    };
                    let ppb = PlacedPolyI {
                        part_id: entry.part_id.clone(),
                        poly: poly_b,
                        parent_piece_id: None,
                    };

                    placed_refs.push(SheetPlacedRef {
                        part_id: entry.part_id.clone(),
                        rot_deg: cluster.rot_a_deg,
                        origin_x: ax,
                        origin_y: ay,
                        poly_norm: norm_a,
                        placed_poly: ppa.clone(),
                    });
                    placed_refs.push(SheetPlacedRef {
                        part_id: entry.part_id.clone(),
                        rot_deg: cluster.rot_b_deg,
                        origin_x: bx,
                        origin_y: by,
                        poly_norm: norm_b,
                        placed_poly: ppb.clone(),
                    });
                    placed_polys.push(ppa);
                    placed_polys.push(ppb);

                    placements.push(NestPlacementV1 {
                        part_id: entry.part_id.clone(),
                        instance_index: inst1.instance_index,
                        sheet_index: sheet_idx,
                        x_mm: round_mm_3(units_to_mm(ax)),
                        y_mm: round_mm_3(units_to_mm(ay)),
                        rotation_deg: round_mm_3(cluster.rot_a_deg as f64),
                        parent_piece_id: None,
                        locked: None,
                    });
                    placements.push(NestPlacementV1 {
                        part_id: entry.part_id.clone(),
                        instance_index: inst2.instance_index,
                        sheet_index: sheet_idx,
                        x_mm: round_mm_3(units_to_mm(bx)),
                        y_mm: round_mm_3(units_to_mm(by)),
                        rotation_deg: round_mm_3(cluster.rot_b_deg as f64),
                        parent_piece_id: None,
                        locked: None,
                    });
                    placed_net_area2 += 2 * entry.base_poly.net_area2;
                    placed_on_sheet += 2;
                    continue;
                }
            }

            // Single-part NFP placement across all allowed orientations of RotationMode
            let mut best_single: Option<(i64, i64, u16, PolyI, PolyI, (i64, i64, i64))> = None;
            for (rot_deg, rot_poly) in &entry.orientations {
                if let Some((x, y, poly, sc)) = find_best_nfp_position(
                    &sheet,
                    &placed_refs,
                    &placed_polys,
                    &entry.part_id,
                    *rot_deg,
                    rot_poly,
                    margin_units,
                    kerf_units,
                    None,
                    &mut cache,
                    score_bl,
                ) {
                    let better = match &best_single {
                        None => true,
                        Some((_, _, _, _, _, b_sc)) => sc < *b_sc,
                    };
                    if better {
                        best_single = Some((x, y, *rot_deg, rot_poly.clone(), poly, sc));
                    }
                }
            }

            if let Some((x, y, rot_deg, rot_norm, placed_poly, _)) = best_single {
                let item = remaining.remove(idx);
                let pp = PlacedPolyI {
                    part_id: entry.part_id.clone(),
                    poly: placed_poly,
                    parent_piece_id: None,
                };
                placed_refs.push(SheetPlacedRef {
                    part_id: entry.part_id.clone(),
                    rot_deg,
                    origin_x: x,
                    origin_y: y,
                    poly_norm: rot_norm,
                    placed_poly: pp.clone(),
                });
                placed_polys.push(pp);
                placements.push(NestPlacementV1 {
                    part_id: entry.part_id.clone(),
                    instance_index: item.instance_index,
                    sheet_index: sheet_idx,
                    x_mm: round_mm_3(units_to_mm(x)),
                    y_mm: round_mm_3(units_to_mm(y)),
                    rotation_deg: round_mm_3(rot_deg as f64),
                    parent_piece_id: None,
                    locked: None,
                });
                placed_net_area2 += entry.base_poly.net_area2;
                placed_on_sheet += 1;

                // Immediately attempt Hole-in-Part packing if this newly placed host has holes
                // so small washers are tucked inside the cutout BEFORE consuming external sheet area!
                if request.enable_hole_nesting && entry.has_holes && !remaining.is_empty() {
                    let before_len = placements.len();
                    let nested_cnt = pack_parts_into_host_holes(
                        true,
                        sheet_idx,
                        kerf_units,
                        &catalog,
                        &mut placed_polys,
                        &mut placements,
                        &mut remaining,
                        &mut cache,
                    );
                    if nested_cnt > 0 {
                        for pl in &placements[before_len..] {
                            if let Some(&ci) = id_to_idx.get(pl.part_id.as_str()) {
                                placed_net_area2 += catalog[ci].base_poly.net_area2;
                            }
                        }
                        placed_on_sheet += nested_cnt;
                        idx = 0;
                    }
                }
            } else {
                idx += 1;
            }
        }

        // Pass 2: Final Hole-in-Part sweep on this sheet (zero-cost if no holes exist)
        if request.enable_hole_nesting && !remaining.is_empty() {
            let before_len = placements.len();
            let nested_cnt = pack_parts_into_host_holes(
                true,
                sheet_idx,
                kerf_units,
                &catalog,
                &mut placed_polys,
                &mut placements,
                &mut remaining,
                &mut cache,
            );
            if nested_cnt > 0 {
                for pl in &placements[before_len..] {
                    if let Some(&ci) = id_to_idx.get(pl.part_id.as_str()) {
                        placed_net_area2 += catalog[ci].base_poly.net_area2;
                    }
                }
                placed_on_sheet += nested_cnt;
            }
        }

        if placed_on_sheet == 0 && !has_locked {
            break;
        }

        let mut sheet_max_primary = 0i64;
        for pp in &placed_polys {
            if pp.parent_piece_id.is_some() {
                continue;
            }
            let end_p = if long_axis_vertical {
                pp.poly.bbox.max_y - sheet.bbox.min_y
            } else {
                pp.poly.bbox.max_x - sheet.bbox.min_x
            };
            if end_p > sheet_max_primary {
                sheet_max_primary = end_p;
            }
        }

        last_sheet_used_units = sheet_max_primary;
        sheet_idx += 1;
        if sheet_idx > 2000 {
            break;
        }
    }

    let sheets_count = sheet_idx;
    let total_sheet_area2 = sheet.signed_area2_outer.max(1) * (sheets_count.max(1) as i128);
    let yield_pct = if sheets_count > 0 {
        round_mm_3(((placed_net_area2 as f64) / (total_sheet_area2 as f64)) * 100.0)
    } else {
        0.0
    };

    SolverLayout {
        placements,
        sheets_count,
        used_length_mm: round_mm_3(units_to_mm(last_sheet_used_units)),
        yield_pct,
        unplaced_count: remaining.len() as u32,
        strategy: format!("nfp_cached_hits{}", cache.hits()),
    }
}

// ============================================================================
// UNIT TESTS — CACHED NFP, COMPLEMENTARY PAIRS & HOLE-IN-PART RING + WASHERS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::verify_sheet_layout;
    use crate::types::{COORD_SCALE, SCHEMA_VERSION_V1};
    use std::collections::BTreeMap;

    fn make_circle_mm(cx: f64, cy: f64, radius: f64, segs: usize, ccw: bool) -> Vec<[f64; 2]> {
        let mut pts = Vec::with_capacity(segs);
        for i in 0..segs {
            let t = (i as f64 / segs as f64) * std::f64::consts::TAU;
            let a = if ccw { t } else { -t };
            pts.push([cx + a.cos() * radius, cy + a.sin() * radius]);
        }
        pts
    }

    #[test]
    fn hole_in_part_ring_300od_200id_nests_40mm_washers_with_parent_id_and_zero_overlaps() {
        let ring_outer = make_circle_mm(150.0, 150.0, 150.0, 32, true);
        let ring_hole = make_circle_mm(150.0, 150.0, 100.0, 32, false);
        let washer_outer = make_circle_mm(20.0, 20.0, 20.0, 24, true);

        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            // Compact sheet barely wider than the 300mm ring + margins so washers MUST nest inside the ring hole!
            sheet_polygon_mm: vec![[0.0, 0.0], [340.0, 0.0], [340.0, 340.0], [0.0, 340.0]],
            margin_mm: 10.0,
            kerf_mm: 2.0,
            seed: 101,
            time_budget_ms: 2000,
            enable_hole_nesting: true,
            enable_pair_clustering: false,
            enable_common_line: false,
            parts: vec![
                NestPartInputV1 {
                    id: "ring_300_200".to_string(),
                    label: "Ring 300 OD / 200 ID".to_string(),
                    outer_mm: ring_outer,
                    holes_mm: vec![ring_hole],
                    qty: 1,
                    rotation_mode: RotationMode::Fixed0,
                    priority: PartPriority::High,
                },
                NestPartInputV1 {
                    id: "washer_40".to_string(),
                    label: "Washer 40mm".to_string(),
                    outer_mm: washer_outer,
                    holes_mm: Vec::new(),
                    qty: 6,
                    rotation_mode: RotationMode::Fixed0,
                    priority: PartPriority::Normal,
                },
            ],
            locked_placements: Vec::new(),
        };

        let res = solve_nfp(&req);
        assert_eq!(res.unplaced_count, 0, "Ring + all 6 washers must place");
        assert_eq!(
            res.sheets_count, 1,
            "All 6 washers must fit inside the 200mm ring cutout on 1 sheet"
        );

        let nested_washers: Vec<&NestPlacementV1> = res
            .placements
            .iter()
            .filter(|p| p.part_id == "washer_40" && p.parent_piece_id.as_deref() == Some("ring_300_200"))
            .collect();
        assert!(
            nested_washers.len() >= 4,
            "Expected multiple washers nested inside ring_300_200 hole, got {}",
            nested_washers.len()
        );

        // Run independent post-placement geometry verifier across all sheets
        let sheet = build_poly_from_mm(&req.sheet_polygon_mm, &[]);
        let mut bases: HashMap<&str, PolyI> = HashMap::new();
        for p in &req.parts {
            bases.insert(
                p.id.as_str(),
                normalize_poly_to_origin(&build_poly_from_mm(&p.outer_mm, &p.holes_mm)),
            );
        }
        let mut by_sheet: BTreeMap<u32, Vec<PlacedPolyI>> = BTreeMap::new();
        for pl in &res.placements {
            let rot = rotate_poly_normalized(bases.get(pl.part_id.as_str()).unwrap(), pl.rotation_deg);
            let poly = translate_poly(&rot, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm));
            by_sheet.entry(pl.sheet_index).or_default().push(PlacedPolyI {
                part_id: pl.part_id.clone(),
                poly,
                parent_piece_id: pl.parent_piece_id.clone(),
            });
        }
        for placed in by_sheet.values() {
            let rep = verify_sheet_layout(&sheet, placed, mm_to_units(10.0), mm_to_units(2.0));
            assert_eq!(rep.overlap_count, 0, "Zero overlaps required in hole-in-part layout");
            assert_eq!(rep.out_of_bounds_count, 0, "Zero OOB required");
        }
    }

    #[test]
    fn complementary_pair_clusterer_interlocks_right_triangles_and_reuses_nfp_cache() {
        let tri_part = NestPartInputV1 {
            id: "gusset_tri".to_string(),
            label: "Gusset Triangle 100x200".to_string(),
            outer_mm: vec![[0.0, 0.0], [100.0, 0.0], [0.0, 200.0]],
            holes_mm: Vec::new(),
            qty: 4,
            rotation_mode: RotationMode::Grain180,
            priority: PartPriority::Normal,
        };

        let mut cache = NfpCache::new(mm_to_units(2.0));
        let pair = build_complementary_pair(&tri_part, mm_to_units(2.0), &mut cache)
            .expect("Right triangle must form a complementary 0+180 pair");
        assert!(
            pair.efficiency_gain > 0.30,
            "Head-to-tail triangles should save >30% bbox area, saved {:.2}%",
            pair.efficiency_gain * 100.0
        );

        // Verify NFP cache records hits on repeated lookups
        let base = normalize_poly_to_origin(&build_poly_from_mm(&tri_part.outer_mm, &[]));
        let rot180 = rotate_poly_normalized(&base, 180.0);
        let hits_before = cache.hits();
        let _ = cache.get_or_compute(&tri_part.id, 0, &base, &tri_part.id, 180, &rot180);
        assert_eq!(cache.hits(), hits_before + 1);
    }

    #[test]
    fn non_convex_l_part_decomposes_cleanly_and_respects_rotation_mode() {
        let l_outer = vec![
            [0.0, 0.0],
            [120.0, 0.0],
            [120.0, 40.0],
            [40.0, 40.0],
            [40.0, 120.0],
            [0.0, 120.0],
        ];
        let poly = normalize_poly_to_origin(&build_poly_from_mm(&l_outer, &[]));
        let pieces = decompose_to_convex(&poly.outer);
        assert!(pieces.len() >= 2, "Concave L-part must decompose into >=2 convex pieces");

        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [400.0, 0.0], [400.0, 400.0], [0.0, 400.0]],
            margin_mm: 5.0,
            kerf_mm: 2.0,
            seed: 55,
            time_budget_ms: 1500,
            enable_hole_nesting: false,
            enable_pair_clustering: true,
            enable_common_line: false,
            parts: vec![NestPartInputV1 {
                id: "l_bracket".to_string(),
                label: "L Bracket".to_string(),
                outer_mm: l_outer,
                holes_mm: Vec::new(),
                qty: 4,
                rotation_mode: RotationMode::Grain180,
                priority: PartPriority::Normal,
            }],
            locked_placements: Vec::new(),
        };

        let res = solve_nfp(&req);
        assert_eq!(res.unplaced_count, 0);
        assert_eq!(res.sheets_count, 1);
        for pl in &res.placements {
            assert!(
                pl.rotation_deg == 0.0 || pl.rotation_deg == 180.0,
                "Grain180 violated: got {} deg",
                pl.rotation_deg
            );
        }

        let sheet = build_poly_from_mm(&req.sheet_polygon_mm, &[]);
        let placed: Vec<PlacedPolyI> = res
            .placements
            .iter()
            .map(|pl| {
                let r = rotate_poly_normalized(&poly, pl.rotation_deg);
                PlacedPolyI {
                    part_id: pl.part_id.clone(),
                    poly: translate_poly(&r, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm)),
                    parent_piece_id: None,
                }
            })
            .collect();
        let rep = verify_sheet_layout(&sheet, &placed, mm_to_units(5.0), mm_to_units(2.0));
        assert_eq!(rep.overlap_count, 0);
        assert_eq!(rep.out_of_bounds_count, 0);
    }
}
