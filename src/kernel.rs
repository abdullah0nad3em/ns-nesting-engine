//! Fixed-point integer 2D geometry kernel, MABR detector, independent geometry verifier,
//! and deterministic `Xorshift64` PRNG for `ns-nesting-wasm`.
//!
//! Precision contract: `COORD_SCALE = 1000` (`1 unit = 0.001 mm`).
//! All cross products and signed areas use `i128` to avoid overflow on large sheets
//! (e.g. `5×10 ft` = `3048 mm` -> `3,048,000` units, `area2 ~ 9.3e12`).

use crate::types::{
    BBoxI, CleanOffcutMm, NestVerificationV1, PlacedPolyI, PointI, PolyI, RotationMode,
    COORD_SCALE,
};

/// Fixed-point verification tolerance (`1 unit = 0.001 mm`).
pub const VERIFY_EPS_UNITS: i64 = 1;

/// Minimum clean reusable offcut dimension (`50 mm` = `50,000` units).
const MIN_OFFCUT_DIM_UNITS: i64 = 50 * COORD_SCALE;

// ============================================================================
// 1. DETERMINISTIC UNIT CONVERSIONS
// ============================================================================

/// Converts millimeters (`f64`) to fixed-point integer units (`1 unit = 0.001 mm`)
/// with deterministic rounding. Non-finite inputs clamp safely to `0`.
#[inline]
pub fn mm_to_units(mm: f64) -> i64 {
    if !mm.is_finite() {
        return 0;
    }
    (mm * (COORD_SCALE as f64)).round() as i64
}

/// Converts fixed-point integer units (`1 unit = 0.001 mm`) back to millimeters (`f64`).
#[inline]
pub fn units_to_mm(units: i64) -> f64 {
    (units as f64) / (COORD_SCALE as f64)
}

/// Converts `2 × area` in `units²` (`i128`) into exact `mm²` (`f64`).
#[inline]
pub fn area2_to_mm2(area2: i128) -> f64 {
    let scale_sq = (COORD_SCALE as f64) * (COORD_SCALE as f64);
    (area2.unsigned_abs() as f64) / (2.0 * scale_sq)
}

#[inline]
pub fn round_mm_3(val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    let r = (val * 1000.0).round() / 1000.0;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

/// Converts raw `[x_mm, y_mm]` coordinate pairs into integer `PointI` vertices.
pub fn pairs_mm_to_points(pairs: &[[f64; 2]]) -> Vec<PointI> {
    let mut out = Vec::with_capacity(pairs.len());
    for p in pairs {
        out.push(PointI::new(mm_to_units(p[0]), mm_to_units(p[1])));
    }
    out
}

// ============================================================================
// 2. EXACT i128 SIGNED AREA, WINDING, CENTROID, BBOX & COLLINEAR PRUNING
// ============================================================================

/// Exact 2D orientation predicate `(b - a) × (c - a)` in `i128`.
/// Positive => CCW left turn; Negative => CW right turn; Zero => collinear.
#[inline]
pub fn orient2d(a: PointI, b: PointI, c: PointI) -> i128 {
    let abx = (b.x as i128) - (a.x as i128);
    let aby = (b.y as i128) - (a.y as i128);
    let acx = (c.x as i128) - (a.x as i128);
    let acy = (c.y as i128) - (a.y as i128);
    abx * acy - aby * acx
}

/// Computes twice the signed shoelace area of a closed ring in `units²` using `i128`.
/// Positive => CCW; Negative => CW.
pub fn signed_area2(ring: &[PointI]) -> i128 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut sum: i128 = 0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += (a.x as i128) * (b.y as i128) - (b.x as i128) * (a.y as i128);
    }
    sum
}

/// Computes the exact tight integer `BBoxI` of a vertex ring.
pub fn compute_bbox(ring: &[PointI]) -> BBoxI {
    if ring.is_empty() {
        return BBoxI::EMPTY;
    }
    let mut min_x = i64::MAX;
    let mut min_y = i64::MAX;
    let mut max_x = i64::MIN;
    let mut max_y = i64::MIN;
    for p in ring {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }
    BBoxI::new(min_x, min_y, max_x, max_y)
}

/// O(1) AABB broadphase overlap test with single-kerf margin (`kerf_units`)
/// and fixed-point tolerance (`tol_units`).
#[inline]
pub fn aabb_overlaps_with_kerf(a: BBoxI, b: BBoxI, kerf_units: i64, tol_units: i64) -> bool {
    a.overlaps_with_kerf(&b, kerf_units, tol_units)
}

/// Prunes consecutive duplicate vertices and near-collinear intermediate vertices
/// whose perpendicular deviation from the chord `(prev -> next)` is `<= eps_units`.
pub fn prune_collinear(ring: &[PointI], eps_units: i64) -> Vec<PointI> {
    if ring.len() < 3 {
        return ring.to_vec();
    }

    // 1. Strip consecutive duplicates (including closing vertex == first vertex)
    let mut pts: Vec<PointI> = Vec::with_capacity(ring.len());
    for &p in ring {
        if pts.last().copied() != Some(p) {
            pts.push(p);
        }
    }
    while pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    if pts.len() < 3 {
        return pts;
    }

    let eps = eps_units.max(0) as i128;
    let eps_sq = eps * eps;

    // 2. Iteratively prune collinear / near-collinear vertices along monotone chords
    loop {
        let n = pts.len();
        if n <= 3 {
            break;
        }
        let mut next_pts: Vec<PointI> = Vec::with_capacity(n);
        let mut removed_any = false;

        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];

            let vx = (next.x as i128) - (prev.x as i128);
            let vy = (next.y as i128) - (prev.y as i128);
            let len_sq = vx * vx + vy * vy;

            if len_sq == 0 {
                removed_any = true;
                continue;
            }

            // Ensure curr actually lies between prev and next (avoid pruning 180-deg spikes)
            let d1x = (curr.x as i128) - (prev.x as i128);
            let d1y = (curr.y as i128) - (prev.y as i128);
            let d2x = (next.x as i128) - (curr.x as i128);
            let d2y = (next.y as i128) - (curr.y as i128);
            let dot_monotone = d1x * d2x + d1y * d2y;

            if dot_monotone >= 0 {
                let cross = (d1x * vy - d1y * vx).abs();
                // Exact check: (cross / len)^2 <= eps^2  <=>  cross^2 <= eps^2 * len^2
                let is_collinear = if eps == 0 {
                    cross == 0
                } else {
                    match cross.checked_mul(cross) {
                        Some(cross_sq) => match eps_sq.checked_mul(len_sq) {
                            Some(rhs) => cross_sq <= rhs,
                            None => (cross as f64) * (cross as f64) <= (eps_sq as f64) * (len_sq as f64),
                        },
                        None => (cross as f64) * (cross as f64) <= (eps_sq as f64) * (len_sq as f64),
                    }
                };
                if is_collinear {
                    removed_any = true;
                    continue;
                }
            }

            next_pts.push(curr);
        }

        if !removed_any || next_pts.len() < 3 {
            break;
        }
        pts = next_pts;
    }

    pts
}

/// Normalizes a closed polygon ring: prunes collinear points and enforces
/// CCW (`want_ccw = true`) or CW (`want_ccw = false`) winding.
pub fn normalize_winding(ring: &[PointI], want_ccw: bool) -> Vec<PointI> {
    let mut cleaned = prune_collinear(ring, 0);
    if cleaned.len() < 3 {
        return cleaned;
    }
    let area2 = signed_area2(&cleaned);
    if (want_ccw && area2 < 0) || (!want_ccw && area2 > 0) {
        cleaned.reverse();
    }
    cleaned
}

/// Computes the exact area centroid of a closed polygon ring using `i128` arithmetic.
/// Falls back to vertex average if the ring is degenerate (`area2 == 0`).
pub fn centroid(ring: &[PointI]) -> PointI {
    let n = ring.len();
    if n == 0 {
        return PointI::default();
    }
    let mut area2: i128 = 0;
    let mut cx_acc: i128 = 0;
    let mut cy_acc: i128 = 0;

    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let cross = (a.x as i128) * (b.y as i128) - (b.x as i128) * (a.y as i128);
        area2 += cross;
        cx_acc += ((a.x as i128) + (b.x as i128)) * cross;
        cy_acc += ((a.y as i128) + (b.y as i128)) * cross;
    }

    if area2 != 0 {
        let denom = 3 * area2;
        return PointI::new((cx_acc / denom) as i64, (cy_acc / denom) as i64);
    }

    let mut sx: i128 = 0;
    let mut sy: i128 = 0;
    for p in ring {
        sx += p.x as i128;
        sy += p.y as i128;
    }
    PointI::new((sx / (n as i128)) as i64, (sy / (n as i128)) as i64)
}

/// Builds a normalized `PolyI` (strictly CCW outer ring, strictly CW inner holes)
/// with exact `i128` signed/net areas and tight `BBoxI`.
pub fn build_poly(outer_raw: &[PointI], holes_raw: &[Vec<PointI>]) -> PolyI {
    let outer = normalize_winding(outer_raw, true);
    let signed_area2_outer = signed_area2(&outer).abs();
    let bbox = compute_bbox(&outer);

    let mut holes = Vec::with_capacity(holes_raw.len());
    let mut holes_area2: i128 = 0;
    for h in holes_raw {
        let norm_h = normalize_winding(h, false);
        if norm_h.len() >= 3 {
            let ha2 = signed_area2(&norm_h).abs();
            if ha2 > 0 {
                holes_area2 += ha2;
                holes.push(norm_h);
            }
        }
    }

    let net_area2 = (signed_area2_outer - holes_area2).max(0);
    PolyI {
        outer,
        holes,
        bbox,
        signed_area2_outer,
        net_area2,
    }
}

/// Builds a normalized `PolyI` directly from millimeter coordinate arrays.
pub fn build_poly_from_mm(outer_mm: &[[f64; 2]], holes_mm: &[Vec<[f64; 2]>]) -> PolyI {
    let outer = pairs_mm_to_points(outer_mm);
    let holes: Vec<Vec<PointI>> = holes_mm.iter().map(|h| pairs_mm_to_points(h)).collect();
    build_poly(&outer, &holes)
}

/// Translates a `PolyI` by `(dx, dy)` fixed-point units without re-computing area/winding.
pub fn translate_poly(poly: &PolyI, dx: i64, dy: i64) -> PolyI {
    let outer = poly
        .outer
        .iter()
        .map(|p| PointI::new(p.x + dx, p.y + dy))
        .collect();
    let holes = poly
        .holes
        .iter()
        .map(|h| h.iter().map(|p| PointI::new(p.x + dx, p.y + dy)).collect())
        .collect();
    let bbox = if poly.bbox.is_valid() {
        BBoxI::new(
            poly.bbox.min_x + dx,
            poly.bbox.min_y + dy,
            poly.bbox.max_x + dx,
            poly.bbox.max_y + dy,
        )
    } else {
        BBoxI::EMPTY
    };
    PolyI {
        outer,
        holes,
        bbox,
        signed_area2_outer: poly.signed_area2_outer,
        net_area2: poly.net_area2,
    }
}

/// Translates a `PolyI` so its bounding box bottom-left sits at `(0, 0)`.
pub fn normalize_poly_to_origin(poly: &PolyI) -> PolyI {
    if !poly.bbox.is_valid() {
        return poly.clone();
    }
    translate_poly(poly, -poly.bbox.min_x, -poly.bbox.min_y)
}

// ============================================================================
// 3. EXACT POINT-IN-POLYGON (WITH HOLES) & SEGMENT DISTANCE / INTERSECTION
// ============================================================================

/// Exact classification of a point relative to a simple closed ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointLocation {
    Inside,
    OnBoundary,
    Outside,
}

/// Exact `i128` test for whether `p` lies on closed segment `ab`.
#[inline]
pub fn point_on_segment(p: PointI, a: PointI, b: PointI) -> bool {
    if p.x < a.x.min(b.x) || p.x > a.x.max(b.x) || p.y < a.y.min(b.y) || p.y > a.y.max(b.y) {
        return false;
    }
    orient2d(a, b, p) == 0
}

/// Exact `i128` ray-casting point-in-ring classifier (zero floating-point drift).
pub fn classify_point_in_ring(p: PointI, ring: &[PointI]) -> PointLocation {
    let n = ring.len();
    if n < 3 {
        return PointLocation::Outside;
    }

    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];

        if point_on_segment(p, a, b) {
            return PointLocation::OnBoundary;
        }

        // Half-open vertical interval check: straddles horizontal ray y = p.y
        let a_above = a.y > p.y;
        let b_above = b.y > p.y;
        if a_above != b_above {
            // Exact comparison of ray intersection x > p.x using i128 cross product
            let dy = (b.y as i128) - (a.y as i128);
            let lhs = ((p.x as i128) - (a.x as i128)) * dy;
            let rhs = ((b.x as i128) - (a.x as i128)) * ((p.y as i128) - (a.y as i128));
            let crosses_right = if dy > 0 { lhs < rhs } else { lhs > rhs };
            if crosses_right {
                inside = !inside;
            }
        }
    }

    if inside {
        PointLocation::Inside
    } else {
        PointLocation::Outside
    }
}

/// Returns true if `p` lies inside or on the boundary of `poly.outer`
/// AND is NOT strictly inside any internal cutout hole of `poly`.
pub fn point_in_poly_with_holes(p: PointI, poly: &PolyI) -> bool {
    if !poly.bbox.is_valid()
        || p.x < poly.bbox.min_x
        || p.x > poly.bbox.max_x
        || p.y < poly.bbox.min_y
        || p.y > poly.bbox.max_y
    {
        return false;
    }
    if classify_point_in_ring(p, &poly.outer) == PointLocation::Outside {
        return false;
    }
    for hole in &poly.holes {
        if classify_point_in_ring(p, hole) == PointLocation::Inside {
            return false;
        }
    }
    true
}

/// Exact `i128` test for whether open segments `ab` and `cd` cross strictly in their interiors.
#[inline]
pub fn segments_strictly_cross(a: PointI, b: PointI, c: PointI, d: PointI) -> bool {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return false;
    }
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))
}

/// Exact `i128` test for whether closed segments `ab` and `cd` intersect (including endpoints/collinear overlap).
#[inline]
pub fn segments_intersect_inclusive(a: PointI, b: PointI, c: PointI, d: PointI) -> bool {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return false;
    }
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);

    if ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)) {
        return true;
    }
    if o1 == 0 && point_on_segment(c, a, b) {
        return true;
    }
    if o2 == 0 && point_on_segment(d, a, b) {
        return true;
    }
    if o3 == 0 && point_on_segment(a, c, d) {
        return true;
    }
    if o4 == 0 && point_on_segment(b, c, d) {
        return true;
    }
    false
}

/// Minimum squared Euclidean distance from `p` to closed segment `ab` in `units²` (`f64`).
#[inline]
pub fn point_to_segment_dist_sq(p: PointI, a: PointI, b: PointI) -> f64 {
    let abx = (b.x - a.x) as f64;
    let aby = (b.y - a.y) as f64;
    let apx = (p.x - a.x) as f64;
    let apy = (p.y - a.y) as f64;
    let ab_len_sq = abx * abx + aby * aby;
    if ab_len_sq <= 0.0 {
        return apx * apx + apy * apy;
    }
    let t = ((apx * abx + apy * aby) / ab_len_sq).clamp(0.0, 1.0);
    let cx = abx * t - apx;
    let cy = aby * t - apy;
    cx * cx + cy * cy
}

/// Exact-first segment-to-segment minimum squared distance in `units²`.
/// Runs exact `i128` intersection test first (`0.0` if touching/crossing), then `f64` fallback.
#[inline]
pub fn segment_to_segment_dist_sq(a: PointI, b: PointI, c: PointI, d: PointI) -> f64 {
    if segments_intersect_inclusive(a, b, c, d) {
        return 0.0;
    }
    let d1 = point_to_segment_dist_sq(a, c, d);
    let d2 = point_to_segment_dist_sq(b, c, d);
    let d3 = point_to_segment_dist_sq(c, a, b);
    let d4 = point_to_segment_dist_sq(d, a, b);
    d1.min(d2).min(d3.min(d4))
}

/// Minimum boundary-to-boundary Euclidean distance between two closed rings in `units` (`f64`).
pub fn ring_boundary_min_dist(ring_a: &[PointI], ring_b: &[PointI]) -> f64 {
    let na = ring_a.len();
    let nb = ring_b.len();
    if na < 2 || nb < 2 {
        return f64::INFINITY;
    }
    let mut best_sq = f64::INFINITY;
    for i in 0..na {
        let a1 = ring_a[i];
        let a2 = ring_a[(i + 1) % na];
        for j in 0..nb {
            let b1 = ring_b[j];
            let b2 = ring_b[(j + 1) % nb];
            let d_sq = segment_to_segment_dist_sq(a1, a2, b1, b2);
            if d_sq == 0.0 {
                return 0.0;
            }
            if d_sq < best_sq {
                best_sq = d_sq;
            }
        }
    }
    best_sq.sqrt()
}

// ============================================================================
// 4. POLYGON ROTATION (ZERO-DRIFT ORTHOGONAL + GENERAL ANGLE) & MABR
// ============================================================================

/// Normalizes an angle in degrees to `[0.0, 360.0)`.
#[inline]
pub fn normalize_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut m = deg % 360.0;
    if m < 0.0 {
        m += 360.0;
    }
    if (360.0 - m).abs() < 1e-9 {
        0.0
    } else {
        m
    }
}

/// Rotates a slice of integer points CCW around the origin `(0, 0)`.
/// `0°`, `90°`, `180°`, and `270°` use exact integer coordinate swaps with ZERO trig drift.
pub fn rotate_ring_around_origin(ring: &[PointI], deg: f64) -> Vec<PointI> {
    let norm = normalize_deg(deg);
    let mut out = Vec::with_capacity(ring.len());

    if (norm - 0.0).abs() < 1e-6 {
        out.extend_from_slice(ring);
        return out;
    }
    if (norm - 90.0).abs() < 1e-6 {
        for p in ring {
            out.push(PointI::new(-p.y, p.x));
        }
        return out;
    }
    if (norm - 180.0).abs() < 1e-6 {
        for p in ring {
            out.push(PointI::new(-p.x, -p.y));
        }
        return out;
    }
    if (norm - 270.0).abs() < 1e-6 {
        for p in ring {
            out.push(PointI::new(p.y, -p.x));
        }
        return out;
    }

    let rad = norm.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    for p in ring {
        let fx = p.x as f64;
        let fy = p.y as f64;
        let rx = (fx * cos_a - fy * sin_a).round() as i64;
        let ry = (fx * sin_a + fy * cos_a).round() as i64;
        out.push(PointI::new(rx, ry));
    }
    out
}

/// Rotates a `PolyI` CCW by `deg` degrees (using exact integer swaps for `0/90/180/270°`)
/// and normalizes its rotated bounding box bottom-left to `(0, 0)`.
pub fn rotate_poly_normalized(poly: &PolyI, deg: f64) -> PolyI {
    let rot_outer = rotate_ring_around_origin(&poly.outer, deg);
    let bbox = compute_bbox(&rot_outer);
    if !bbox.is_valid() {
        return build_poly(&[], &[]);
    }
    let dx = -bbox.min_x;
    let dy = -bbox.min_y;

    let shifted_outer: Vec<PointI> = rot_outer
        .into_iter()
        .map(|p| PointI::new(p.x + dx, p.y + dy))
        .collect();
    let shifted_holes: Vec<Vec<PointI>> = poly
        .holes
        .iter()
        .map(|h| {
            rotate_ring_around_origin(h, deg)
                .into_iter()
                .map(|p| PointI::new(p.x + dx, p.y + dy))
                .collect()
        })
        .collect();

    build_poly(&shifted_outer, &shifted_holes)
}

/// Computes the CCW convex hull of an integer point set via Andrew's monotone chain (`i128`).
pub fn convex_hull(points: &[PointI]) -> Vec<PointI> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_unstable_by(|a, b| a.x.cmp(&b.x).then_with(|| a.y.cmp(&b.y)));
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let mut lower: Vec<PointI> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && orient2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<PointI> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && orient2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Detects the Minimum-Area Bounding Rectangle (MABR) alignment angle in degrees.
/// Returning `angle_deg` means rotating the polygon CCW by `angle_deg` aligns its
/// minimum-area bounding box to the sheet X/Y axes.
/// Near-axis orientations (`<= 0.05°` from `0°` or `90°`) snap cleanly to exact `0.0`.
pub fn compute_mabr_angle_deg(ring: &[PointI]) -> f64 {
    let hull = convex_hull(ring);
    let m = hull.len();
    if m < 3 {
        return 0.0;
    }

    let mut best_area = f64::INFINITY;
    let mut best_align_deg = 0.0_f64;

    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let ex = (b.x - a.x) as f64;
        let ey = (b.y - a.y) as f64;
        let len = ex.hypot(ey);
        if len <= 1e-6 {
            continue;
        }
        let ux = ex / len;
        let uy = ey / len;

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        for p in &hull {
            let px = p.x as f64;
            let py = p.y as f64;
            let proj_u = px * ux + py * uy;
            let proj_v = -px * uy + py * ux;
            if proj_u < min_u {
                min_u = proj_u;
            }
            if proj_u > max_u {
                max_u = proj_u;
            }
            if proj_v < min_v {
                min_v = proj_v;
            }
            if proj_v > max_v {
                max_v = proj_v;
            }
        }

        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_area - 1e-3 {
            best_area = area;
            // Edge angle is atan2(ey, ex); rotating CCW by -edge_deg aligns edge to +X axis
            let edge_deg = ey.atan2(ex).to_degrees();
            let mut align = (-edge_deg) % 90.0;
            if align < 0.0 {
                align += 90.0;
            }
            best_align_deg = align;
        }
    }

    if best_align_deg <= 0.05 || (90.0 - best_align_deg).abs() <= 0.05 {
        return 0.0;
    }
    round_mm_3(best_align_deg)
}

// ============================================================================
// 5. INDEPENDENT POST-PLACEMENT GEOMETRY VERIFIER
// ============================================================================

/// Returns true if `poly` is an exact axis-aligned rectangle with no internal holes.
pub fn is_axis_aligned_rect(poly: &PolyI) -> bool {
    if !poly.holes.is_empty() || poly.outer.len() != 4 || !poly.bbox.is_valid() {
        return false;
    }
    for p in &poly.outer {
        let on_x = p.x == poly.bbox.min_x || p.x == poly.bbox.max_x;
        let on_y = p.y == poly.bbox.min_y || p.y == poly.bbox.max_y;
        if !on_x || !on_y {
            return false;
        }
    }
    true
}

/// Returns the discrete CCW rotation angles (in degrees) permitted by `mode`.
pub fn allowed_angles_deg(mode: RotationMode) -> Vec<u16> {
    match mode {
        RotationMode::Fixed0 => vec![0],
        RotationMode::Grain180 => vec![0, 180],
        RotationMode::Free90 => vec![0, 90, 180, 270],
        RotationMode::Fine15 => (0..24).map(|k| (k as u16) * 15).collect(),
    }
}

/// Computes rectangularity `outer_area / bbox_area` in `[0.0, 1.0]`.
pub fn compute_rectangularity(poly: &PolyI) -> f64 {
    if !poly.bbox.is_valid() || poly.signed_area2_outer <= 0 {
        return 0.0;
    }
    let bbox_area = poly.bbox.area_i128();
    if bbox_area <= 0 {
        return 0.0;
    }
    let ratio = (poly.signed_area2_outer as f64) / (2.0 * (bbox_area as f64));
    ratio.clamp(0.0, 1.0)
}

/// Exact single-kerf clearance test between two top-level sibling polygons.
/// Returns `true` iff `a` and `b` do not strictly overlap and maintain at least
/// `kerf_units - eps_units` boundary separation (`kerf_units == 0` allows exact touch).
pub fn polygons_clear_with_kerf(
    a: &PolyI,
    b: &PolyI,
    kerf_units: i64,
    eps_units: i64,
) -> bool {
    let kerf = kerf_units.max(0);
    if !aabb_overlaps_with_kerf(a.bbox, b.bbox, kerf, eps_units) {
        return true;
    }
    if rings_strictly_overlap(&a.outer, &b.outer) {
        return false;
    }
    if kerf > 0 {
        let required = (kerf - eps_units).max(0) as f64;
        let dist = ring_boundary_min_dist(&a.outer, &b.outer);
        if dist + 1e-6 < required {
            return false;
        }
    }
    true
}

/// Exact top-level placement feasibility test against sheet boundaries (`margin_units`)
/// and all existing top-level placed polygons (`kerf_units` single-kerf semantics).
pub fn can_place_top_level(
    cand: &PolyI,
    sheet: &PolyI,
    placed: &[PlacedPolyI],
    margin_units: i64,
    kerf_units: i64,
) -> bool {
    if !is_placement_inside_sheet(cand, sheet, margin_units, VERIFY_EPS_UNITS) {
        return false;
    }
    for other in placed {
        if other.parent_piece_id.is_some() {
            continue;
        }
        if !polygons_clear_with_kerf(cand, &other.poly, kerf_units, VERIFY_EPS_UNITS) {
            return false;
        }
    }
    true
}

/// Checks if two simple rings strictly overlap in their interiors (shared boundary touch
/// without interior penetration returns `false` so exact `0 mm` common-line cutting is valid).
pub fn rings_strictly_overlap(a: &[PointI], b: &[PointI]) -> bool {
    let na = a.len();
    let nb = b.len();
    if na < 3 || nb < 3 {
        return false;
    }

    // 1. Any strict interior edge crossing implies interior overlap
    for i in 0..na {
        let a1 = a[i];
        let a2 = a[(i + 1) % na];
        for j in 0..nb {
            let b1 = b[j];
            let b2 = b[(j + 1) % nb];
            if segments_strictly_cross(a1, a2, b1, b2) {
                return true;
            }
        }
    }

    // 2. Any vertex strictly inside the other ring implies interior overlap
    for &p in a {
        if classify_point_in_ring(p, b) == PointLocation::Inside {
            return true;
        }
    }
    for &p in b {
        if classify_point_in_ring(p, a) == PointLocation::Inside {
            return true;
        }
    }

    // 3. Any edge midpoint strictly inside the other ring (catches overlapping collinear chords)
    for i in 0..na {
        let p1 = a[i];
        let p2 = a[(i + 1) % na];
        let mid = PointI::new((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
        if classify_point_in_ring(mid, b) == PointLocation::Inside {
            return true;
        }
    }
    for j in 0..nb {
        let p1 = b[j];
        let p2 = b[(j + 1) % nb];
        let mid = PointI::new((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
        if classify_point_in_ring(mid, a) == PointLocation::Inside {
            return true;
        }
    }

    // 4. Coincident identical polygons: centroid lies strictly inside the other ring
    let ca = centroid(a);
    if classify_point_in_ring(ca, a) == PointLocation::Inside
        && classify_point_in_ring(ca, b) == PointLocation::Inside
    {
        return true;
    }
    let cb = centroid(b);
    if classify_point_in_ring(cb, b) == PointLocation::Inside
        && classify_point_in_ring(cb, a) == PointLocation::Inside
    {
        return true;
    }

    false
}

/// Checks whether `inner_ring` is contained completely inside `container_ring`
/// (allowing boundary contact when `min_clearance_units == 0`).
pub fn is_ring_inside_ring(
    inner_ring: &[PointI],
    container_ring: &[PointI],
    min_clearance_units: i64,
    eps_units: i64,
) -> (bool, f64) {
    let ni = inner_ring.len();
    let nc = container_ring.len();
    if ni < 3 || nc < 3 {
        return (false, 0.0);
    }

    // All vertices and edge midpoints must lie inside or on the container ring
    for i in 0..ni {
        let p1 = inner_ring[i];
        if classify_point_in_ring(p1, container_ring) == PointLocation::Outside {
            return (false, 0.0);
        }
        let p2 = inner_ring[(i + 1) % ni];
        let mid = PointI::new((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
        if classify_point_in_ring(mid, container_ring) == PointLocation::Outside {
            return (false, 0.0);
        }
    }

    // No edge of inner_ring may strictly cross the container boundary
    for i in 0..ni {
        let a1 = inner_ring[i];
        let a2 = inner_ring[(i + 1) % ni];
        for j in 0..nc {
            let b1 = container_ring[j];
            let b2 = container_ring[(j + 1) % nc];
            if segments_strictly_cross(a1, a2, b1, b2) {
                return (false, 0.0);
            }
        }
    }

    let dist = ring_boundary_min_dist(inner_ring, container_ring);
    let required = (min_clearance_units - eps_units).max(0) as f64;
    (dist + 1e-6 >= required, dist)
}

/// Checks if placed polygon `part` lies validly inside `sheet` respecting `margin_units`.
pub fn is_placement_inside_sheet(
    part: &PolyI,
    sheet: &PolyI,
    margin_units: i64,
    eps_units: i64,
) -> bool {
    if part.outer.len() < 3 || !part.bbox.is_valid() || !sheet.bbox.is_valid() {
        return false;
    }

    // Fast exact check for rectangular sheets (supports margin = 0 strictly)
    if is_axis_aligned_rect(sheet) {
        let min_x = sheet.bbox.min_x + margin_units - eps_units;
        let max_x = sheet.bbox.max_x - margin_units + eps_units;
        let min_y = sheet.bbox.min_y + margin_units - eps_units;
        let max_y = sheet.bbox.max_y - margin_units + eps_units;
        return part.bbox.min_x >= min_x
            && part.bbox.max_x <= max_x
            && part.bbox.min_y >= min_y
            && part.bbox.max_y <= max_y;
    }

    // General polygon / L-shape / holed sheet check
    if part.bbox.min_x < sheet.bbox.min_x - eps_units
        || part.bbox.max_x > sheet.bbox.max_x + eps_units
        || part.bbox.min_y < sheet.bbox.min_y - eps_units
        || part.bbox.max_y > sheet.bbox.max_y + eps_units
    {
        return false;
    }

    let (inside_outer, _) =
        is_ring_inside_ring(&part.outer, &sheet.outer, margin_units, eps_units);
    if !inside_outer {
        return false;
    }

    // Must not intrude into or violate margin around internal forbidden sheet holes
    let required_margin = (margin_units - eps_units).max(0) as f64;
    for hole in &sheet.holes {
        if rings_strictly_overlap(&part.outer, hole) {
            return false;
        }
        if margin_units > 0 {
            let d = ring_boundary_min_dist(&part.outer, hole);
            if d + 1e-6 < required_margin {
                return false;
            }
        }
    }

    true
}

/// Checks if `child` is legitimately nested inside any internal cutout hole of `host`,
/// returning `Some((valid_kerf, clearance_units))` if `child`'s centroid sits inside a host hole.
pub fn evaluate_hole_in_part_relation(
    host: &PolyI,
    child: &PolyI,
    kerf_units: i64,
    eps_units: i64,
) -> Option<(bool, f64)> {
    if host.holes.is_empty() || child.outer.len() < 3 {
        return None;
    }
    let c = centroid(&child.outer);
    for hole in &host.holes {
        if classify_point_in_ring(c, hole) == PointLocation::Inside {
            let (ok, dist) = is_ring_inside_ring(&child.outer, hole, kerf_units, eps_units);
            return Some((ok, dist));
        }
    }
    None
}

/// Computes the largest clean axis-aligned reusable offcut rectangle inside the usable sheet
/// area (excluding kerf-buffered top-level placed parts' bounding boxes).
pub fn find_largest_clean_offcut(
    sheet: &PolyI,
    placed: &[PlacedPolyI],
    margin_units: i64,
    kerf_units: i64,
) -> Option<CleanOffcutMm> {
    if !sheet.bbox.is_valid() {
        return None;
    }

    let usable_min_x = sheet.bbox.min_x + margin_units;
    let usable_min_y = sheet.bbox.min_y + margin_units;
    let usable_max_x = sheet.bbox.max_x - margin_units;
    let usable_max_y = sheet.bbox.max_y - margin_units;
    if usable_max_x - usable_min_x < MIN_OFFCUT_DIM_UNITS
        || usable_max_y - usable_min_y < MIN_OFFCUT_DIM_UNITS
    {
        return None;
    }

    // Start with the usable bounding rectangle and subtract placed parts via maximal-free-rect splitting
    let mut free_rects: Vec<BBoxI> = vec![BBoxI::new(
        usable_min_x,
        usable_min_y,
        usable_max_x,
        usable_max_y,
    )];

    for p in placed {
        // Parts nested inside another part's hole do not subtract from the outer sheet offcut
        if p.parent_piece_id.is_some() || !p.poly.bbox.is_valid() {
            continue;
        }
        let obs = BBoxI::new(
            (p.poly.bbox.min_x - kerf_units).max(usable_min_x),
            (p.poly.bbox.min_y - kerf_units).max(usable_min_y),
            (p.poly.bbox.max_x + kerf_units).min(usable_max_x),
            (p.poly.bbox.max_y + kerf_units).min(usable_max_y),
        );
        if obs.min_x >= obs.max_x || obs.min_y >= obs.max_y {
            continue;
        }

        let mut next_free: Vec<BBoxI> = Vec::with_capacity(free_rects.len() + 4);
        for r in &free_rects {
            // Disjoint?
            if obs.max_x <= r.min_x
                || obs.min_x >= r.max_x
                || obs.max_y <= r.min_y
                || obs.min_y >= r.max_y
            {
                next_free.push(*r);
                continue;
            }
            // Split into up to 4 maximal surrounding rectangles
            if obs.min_x > r.min_x {
                let left = BBoxI::new(r.min_x, r.min_y, obs.min_x, r.max_y);
                if left.width() >= MIN_OFFCUT_DIM_UNITS && left.height() >= MIN_OFFCUT_DIM_UNITS {
                    next_free.push(left);
                }
            }
            if obs.max_x < r.max_x {
                let right = BBoxI::new(obs.max_x, r.min_y, r.max_x, r.max_y);
                if right.width() >= MIN_OFFCUT_DIM_UNITS && right.height() >= MIN_OFFCUT_DIM_UNITS {
                    next_free.push(right);
                }
            }
            if obs.min_y > r.min_y {
                let bottom = BBoxI::new(r.min_x, r.min_y, r.max_x, obs.min_y);
                if bottom.width() >= MIN_OFFCUT_DIM_UNITS
                    && bottom.height() >= MIN_OFFCUT_DIM_UNITS
                {
                    next_free.push(bottom);
                }
            }
            if obs.max_y < r.max_y {
                let top = BBoxI::new(r.min_x, obs.max_y, r.max_x, r.max_y);
                if top.width() >= MIN_OFFCUT_DIM_UNITS && top.height() >= MIN_OFFCUT_DIM_UNITS {
                    next_free.push(top);
                }
            }
        }

        // Prune dominated rectangles (contained inside another free rect) & cap work
        next_free.sort_unstable_by(|a, b| b.area_i128().cmp(&a.area_i128()));
        let mut pruned: Vec<BBoxI> = Vec::with_capacity(next_free.len().min(64));
        'outer: for cand in next_free {
            for kept in &pruned {
                if cand.min_x >= kept.min_x
                    && cand.max_x <= kept.max_x
                    && cand.min_y >= kept.min_y
                    && cand.max_y <= kept.max_y
                {
                    continue 'outer;
                }
            }
            pruned.push(cand);
            if pruned.len() >= 64 {
                break;
            }
        }
        free_rects = pruned;
        if free_rects.is_empty() {
            return None;
        }
    }

    let rect_sheet = is_axis_aligned_rect(sheet);
    for cand in free_rects {
        if cand.width() < MIN_OFFCUT_DIM_UNITS || cand.height() < MIN_OFFCUT_DIM_UNITS {
            continue;
        }
        if !rect_sheet {
            let cand_poly = build_poly(
                &[
                    PointI::new(cand.min_x, cand.min_y),
                    PointI::new(cand.max_x, cand.min_y),
                    PointI::new(cand.max_x, cand.max_y),
                    PointI::new(cand.min_x, cand.max_y),
                ],
                &[],
            );
            if !is_placement_inside_sheet(&cand_poly, sheet, margin_units, VERIFY_EPS_UNITS) {
                continue;
            }
        }
        return Some(CleanOffcutMm {
            x_mm: round_mm_3(units_to_mm(cand.min_x)),
            y_mm: round_mm_3(units_to_mm(cand.min_y)),
            width_mm: round_mm_3(units_to_mm(cand.width())),
            height_mm: round_mm_3(units_to_mm(cand.height())),
        });
    }

    None
}

/// Independent Post-Placement Geometry Verifier.
///
/// Audits every placed polygon on a single sheet under exact single-kerf semantics:
/// - `clearance >= kerf_units - 1` unit tolerance (`0.001 mm`), never double-inflated.
/// - Strictly allows `margin_units == 0` and `kerf_units == 0` (common-line cutting).
/// - Supports rectangular sheets, L-shaped/concave offcuts, and Hole-in-Part nesting.
pub fn verify_sheet_layout(
    sheet: &PolyI,
    placed: &[PlacedPolyI],
    margin_units: i64,
    kerf_units: i64,
) -> NestVerificationV1 {
    let margin = margin_units.max(0);
    let kerf = kerf_units.max(0);
    let eps = VERIFY_EPS_UNITS;

    let mut out_of_bounds_count: u32 = 0;
    let mut overlap_count: u32 = 0;
    let mut min_gap_units = f64::INFINITY;

    // 1. Boundary & edge-margin verification for every placed polygon
    for item in placed {
        if !is_placement_inside_sheet(&item.poly, sheet, margin, eps) {
            out_of_bounds_count += 1;
        }
    }

    // 2. Pairwise overlap & exact single-kerf clearance verification
    let required_kerf = (kerf - eps).max(0) as f64;
    let n = placed.len();
    for i in 0..n {
        let a = &placed[i].poly;
        for j in (i + 1)..n {
            let b = &placed[j].poly;

            // Check Hole-in-Part legitimacy before sibling collision test
            if let Some((hole_ok, hole_gap)) =
                evaluate_hole_in_part_relation(a, b, kerf, eps)
                    .or_else(|| evaluate_hole_in_part_relation(b, a, kerf, eps))
            {
                if hole_gap < min_gap_units {
                    min_gap_units = hole_gap;
                }
                if !hole_ok {
                    overlap_count += 1;
                }
                continue;
            }

            // Compute AABB lower-bound distance to skip distant pairs safely while still tracking exact min_gap
            let dx_box = (a.bbox.min_x - b.bbox.max_x).max(b.bbox.min_x - a.bbox.max_x).max(0) as f64;
            let dy_box = (a.bbox.min_y - b.bbox.max_y).max(b.bbox.min_y - a.bbox.max_y).max(0) as f64;
            let aabb_dist = dx_box.hypot(dy_box);

            if !aabb_overlaps_with_kerf(a.bbox, b.bbox, kerf, eps) && aabb_dist >= min_gap_units {
                continue;
            }

            if rings_strictly_overlap(&a.outer, &b.outer) {
                overlap_count += 1;
                min_gap_units = 0.0;
                continue;
            }

            let dist = ring_boundary_min_dist(&a.outer, &b.outer);
            if dist < min_gap_units {
                min_gap_units = dist;
            }
            if kerf > 0 && dist + 1e-6 < required_kerf {
                overlap_count += 1;
            }
        }
    }

    let min_gap_mm = if n >= 2 && min_gap_units.is_finite() {
        Some(round_mm_3(min_gap_units.max(0.0) / (COORD_SCALE as f64)))
    } else {
        None
    };

    let largest_clean_offcut_mm = find_largest_clean_offcut(sheet, placed, margin, kerf);

    NestVerificationV1 {
        overlap_count,
        out_of_bounds_count,
        min_gap_mm,
        largest_clean_offcut_mm,
    }
}

// ============================================================================
// 6. DETERMINISTIC SEEDED PRNG (XORSHIFT64 — ZERO EXTERNAL DEPENDENCIES)
// ============================================================================

/// Fast deterministic `Xorshift64` PRNG for reproducible WASM & native test runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    /// Default non-zero fallback seed if `0` is supplied.
    const DEFAULT_NONZERO_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline]
    pub const fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            Self::DEFAULT_NONZERO_SEED
        } else {
            seed
        };
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    /// Returns a deterministic uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for exact IEEE-754 double mantissa uniformity
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

// ============================================================================
// 7. PHASE 1 UNIT TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rect_poly_mm(x: f64, y: f64, w: f64, h: f64) -> PolyI {
        build_poly_from_mm(&[[x, y], [x + w, y], [x + w, y + h], [x, y + h]], &[])
    }

    fn make_circle_mm(cx: f64, cy: f64, radius: f64, segs: usize, ccw: bool) -> Vec<[f64; 2]> {
        let mut out = Vec::with_capacity(segs);
        for i in 0..segs {
            let t = (i as f64 / segs as f64) * std::f64::consts::TAU;
            let a = if ccw { t } else { -t };
            out.push([cx + a.cos() * radius, cy + a.sin() * radius]);
        }
        out
    }

    #[test]
    fn strip_16x490_i128_area_and_winding_normalization() {
        // Supply strip intentionally CW with an extra collinear midpoint vertex
        let cw_strip = vec![
            PointI::new(0, 0),
            PointI::new(0, 245_000),
            PointI::new(0, 490_000),
            PointI::new(16_000, 490_000),
            PointI::new(16_000, 0),
        ];
        assert!(signed_area2(&cw_strip) < 0, "Raw input must be CW");

        let poly = build_poly(&cw_strip, &[]);
        assert_eq!(poly.outer.len(), 4, "Collinear midpoint must be pruned");
        assert!(signed_area2(&poly.outer) > 0, "Normalized outer ring must be CCW");
        assert_eq!(
            poly.signed_area2_outer,
            2 * 16_000_i128 * 490_000_i128,
            "Exact i128 2*area = 15,680,000,000 units^2"
        );
        assert!((area2_to_mm2(poly.net_area2) - 7_840.0).abs() < 1e-6);

        // Confirm large 5x10 ft sheet (3048 x 1524 mm) never overflows i128
        let big_sheet = make_rect_poly_mm(0.0, 0.0, 3048.0, 1524.0);
        assert_eq!(
            big_sheet.signed_area2_outer,
            2 * 3_048_000_i128 * 1_524_000_i128
        );
        assert!((area2_to_mm2(big_sheet.net_area2) - (3048.0 * 1524.0)).abs() < 1e-3);
    }

    #[test]
    fn exact_orthogonal_rotations_zero_drift() {
        // Asymmetric L-shape in exact integer micron coordinates
        let l_part = build_poly(
            &[
                PointI::new(0, 0),
                PointI::new(16_000, 0),
                PointI::new(16_000, 490_000),
                PointI::new(6_000, 490_000),
                PointI::new(6_000, 100_000),
                PointI::new(0, 100_000),
            ],
            &[],
        );

        let r0 = rotate_poly_normalized(&l_part, 0.0);
        assert_eq!(r0.bbox, BBoxI::new(0, 0, 16_000, 490_000));
        assert_eq!(r0.outer, l_part.outer);

        let r90 = rotate_poly_normalized(&l_part, 90.0);
        assert_eq!(r90.bbox, BBoxI::new(0, 0, 490_000, 16_000));
        assert_eq!(r90.signed_area2_outer, l_part.signed_area2_outer);

        let r180 = rotate_poly_normalized(&l_part, 180.0);
        assert_eq!(r180.bbox, BBoxI::new(0, 0, 16_000, 490_000));
        assert_eq!(r180.signed_area2_outer, l_part.signed_area2_outer);

        let r270 = rotate_poly_normalized(&l_part, 270.0);
        assert_eq!(r270.bbox, BBoxI::new(0, 0, 490_000, 16_000));
        assert_eq!(r270.signed_area2_outer, l_part.signed_area2_outer);

        // Rotating 90 deg four times returns exact original vertices with zero drift
        let r360 = rotate_poly_normalized(
            &rotate_poly_normalized(&rotate_poly_normalized(&r90, 90.0), 90.0),
            90.0,
        );
        assert_eq!(r360.bbox, l_part.bbox);
        for p in &l_part.outer {
            assert!(r360.outer.contains(p));
        }
    }

    #[test]
    fn verifier_catches_half_mm_overlap() {
        let sheet = make_rect_poly_mm(0.0, 0.0, 140.0, 2450.0);
        let p1 = PlacedPolyI {
            part_id: "strip".to_string(),
            poly: make_rect_poly_mm(0.0, 0.0, 16.0, 490.0),
            parent_piece_id: None,
        };
        // Deliberate 0.5 mm overlap along Y (starts at 489.5 mm instead of 490.0 mm)
        let p2 = PlacedPolyI {
            part_id: "strip".to_string(),
            poly: make_rect_poly_mm(0.0, 489.5, 16.0, 490.0),
            parent_piece_id: None,
        };

        let rep = verify_sheet_layout(&sheet, &[p1, p2], 0, 0);
        assert_eq!(rep.overlap_count, 1);
        assert_eq!(rep.out_of_bounds_count, 0);
        assert_eq!(rep.min_gap_mm, Some(0.0));
    }

    #[test]
    fn verifier_accepts_exact_zero_mm_common_line_grid_5x490_eq_2450() {
        let sheet = make_rect_poly_mm(0.0, 0.0, 140.0, 2450.0);
        let mut placed = Vec::with_capacity(40);
        // Full 8x5 = 40 strips touching at exact 0.000 mm (5 * 490 = 2450.000 mm)
        for col in 0..8 {
            for row in 0..5 {
                placed.push(PlacedPolyI {
                    part_id: "strip_16x490".to_string(),
                    poly: make_rect_poly_mm((col as f64) * 16.0, (row as f64) * 490.0, 16.0, 490.0),
                    parent_piece_id: None,
                });
            }
        }

        let rep = verify_sheet_layout(&sheet, &placed, 0, 0);
        assert_eq!(rep.overlap_count, 0);
        assert_eq!(rep.out_of_bounds_count, 0);
        assert_eq!(rep.min_gap_mm, Some(0.0));
    }

    #[test]
    fn verifier_accepts_3mm_kerf_and_rejects_2_5mm_gap() {
        let sheet = make_rect_poly_mm(0.0, 0.0, 140.0, 2450.0);
        let p1 = PlacedPolyI {
            part_id: "strip".to_string(),
            poly: make_rect_poly_mm(10.0, 10.0, 16.0, 490.0),
            parent_piece_id: None,
        };

        // Exact 3.0 mm gap -> ACCEPTED under kerf = 3.0 mm
        let p_ok = PlacedPolyI {
            part_id: "strip".to_string(),
            poly: make_rect_poly_mm(10.0, 503.0, 16.0, 490.0),
            parent_piece_id: None,
        };
        let rep_ok = verify_sheet_layout(&sheet, &[p1.clone(), p_ok], mm_to_units(10.0), mm_to_units(3.0));
        assert_eq!(rep_ok.overlap_count, 0);
        assert_eq!(rep_ok.out_of_bounds_count, 0);
        assert_eq!(rep_ok.min_gap_mm, Some(3.0));

        // 2.5 mm gap -> REJECTED under kerf = 3.0 mm
        let p_bad = PlacedPolyI {
            part_id: "strip".to_string(),
            poly: make_rect_poly_mm(10.0, 502.5, 16.0, 490.0),
            parent_piece_id: None,
        };
        let rep_bad = verify_sheet_layout(&sheet, &[p1, p_bad], mm_to_units(10.0), mm_to_units(3.0));
        assert_eq!(rep_bad.overlap_count, 1);
        assert_eq!(rep_bad.out_of_bounds_count, 0);
        assert_eq!(rep_bad.min_gap_mm, Some(2.5));
    }

    #[test]
    fn verifier_supports_hole_in_part_and_clean_offcut_and_mabr_and_prng() {
        // 300mm OD / 200mm ID ring + 40mm washer centered inside the ring cutout
        let sheet = make_rect_poly_mm(0.0, 0.0, 1000.0, 500.0);
        let ring = build_poly_from_mm(
            &make_circle_mm(200.0, 200.0, 150.0, 32, true),
            &[make_circle_mm(200.0, 200.0, 100.0, 32, false)],
        );
        let washer = build_poly_from_mm(&make_circle_mm(200.0, 200.0, 20.0, 20, true), &[]);

        let rep = verify_sheet_layout(
            &sheet,
            &[
                PlacedPolyI {
                    part_id: "ring".to_string(),
                    poly: ring,
                    parent_piece_id: None,
                },
                PlacedPolyI {
                    part_id: "washer".to_string(),
                    poly: washer,
                    parent_piece_id: Some("ring".to_string()),
                },
            ],
            mm_to_units(10.0),
            mm_to_units(3.0),
        );
        assert_eq!(rep.overlap_count, 0);
        assert_eq!(rep.out_of_bounds_count, 0);
        assert!(rep.largest_clean_offcut_mm.is_some());

        // MABR snaps straight strip to exact 0.0 deg
        let straight_strip = make_rect_poly_mm(0.0, 0.0, 16.0, 490.0);
        assert_eq!(compute_mabr_angle_deg(&straight_strip.outer), 0.0);

        // Xorshift64 determinism
        let mut r1 = Xorshift64::new(1001);
        let mut r2 = Xorshift64::new(1001);
        for _ in 0..16 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
    }
}
