//! Wide-Zone-First L-Shape, T-Shape & Stepped Remnant Router for `ns-nesting-wasm`.
//!
//! Algorithm:
//! 1. Detect non-rectangular sheets and determine primary long axis (`Vertical` vs `Horizontal`).
//! 2. Slice the sheet polygon at concave step vertices into cross-sectional width bands,
//!    ranking the **widest band as Zone 1 (Fill First)** and narrower legs as Zone 2+
//!    (supports wide-bottom, wide-top, wide-left, and wide-right L-shapes symmetrically).
//! 3. Pack bulky / wide / curved parts (and pre-coupled `0°+180°` complementary pairs) across
//!    **Zone 1's full width first**, then pack slim/narrow gap fillers inside Zone 1 BEFORE
//!    allowing any part to cross the shoulder into Zone 2+.
//! 4. Score strictly by:
//!    1) Fewest sheets (`sheets_count`, with fewest unplaced first)
//!    2) Shortest primary consumed length along long axis (`max_y` / `max_x`)
//!    3) Highest Zone 1 fill density
//!    4) Largest single continuous clean offcut
//!    5) Highest overall yield %

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::kernel::{
    build_poly_from_mm, can_place_top_level, centroid, find_largest_clean_offcut,
    is_axis_aligned_rect, mm_to_units, rotate_poly_normalized, round_mm_3, translate_poly,
    units_to_mm, VERIFY_EPS_UNITS,
};
use crate::nfp::{
    build_complementary_pair, build_nfp_part_catalog, find_best_nfp_position,
    generate_nfp_candidates, pack_parts_into_host_holes, ComplementaryPair, HolePackItem, NfpCache,
    NfpPartCatalogEntry, SheetPlacedRef,
};
use crate::types::{
    BBoxI, NestPlacementV1, NestRequestV1, PlacedPolyI, PolyI, RotationMode, SolverLayout,
};

/// Sheet primary long axis along which consumed length is minimized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LongAxis {
    Vertical,
    Horizontal,
}

/// Cross-sectional rectangular band sliced between consecutive step vertices along `LongAxis`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetZoneBand {
    /// `0` = Zone 1 (widest cross-section, Fill First); `1+` = narrower legs.
    pub zone_rank: usize,
    pub bounds: BBoxI,
    /// Width perpendicular to `LongAxis`.
    pub cross_width: i64,
    /// Span along `LongAxis`.
    pub along_length: i64,
    pub area_i128: i128,
}

/// Structural analysis of a stepped / L-shape / T-shape remnant sheet.
#[derive(Debug, Clone)]
pub struct SteppedSheetAnalysis {
    pub is_stepped: bool,
    pub long_axis: LongAxis,
    /// Ranked width bands (`zones[0]` is always Zone 1 — widest band).
    pub zones: Vec<SheetZoneBand>,
    /// True when Zone 1 sits near the high end of `long_axis` (wide-top or wide-right L-shape).
    pub pack_from_high_end: bool,
}

/// Exact horizontal (`long_axis == Vertical`) or vertical (`long_axis == Horizontal`) scanline
/// intervals inside `sheet.outer` at `s_mid`.
fn scanline_cross_intervals(sheet: &PolyI, long_axis: LongAxis, s_mid: i64) -> Vec<(i64, i64)> {
    let ring = &sheet.outer;
    let n = ring.len();
    if n < 3 {
        return Vec::new();
    }

    let mut xs: Vec<i64> = Vec::with_capacity(8);
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let (sa, ca, sb, cb) = match long_axis {
            LongAxis::Vertical => (a.y, a.x, b.y, b.x),
            LongAxis::Horizontal => (a.x, a.y, b.x, b.y),
        };
        if (sa <= s_mid && sb > s_mid) || (sb <= s_mid && sa > s_mid) {
            let ds = (sb - sa) as f64;
            let t = (s_mid - sa) as f64 / ds;
            let cross_val = (ca as f64 + t * (cb - ca) as f64).round() as i64;
            xs.push(cross_val);
        }
    }

    xs.sort_unstable();
    let mut intervals = Vec::with_capacity(xs.len() / 2);
    let mut i = 0usize;
    while i + 1 < xs.len() {
        let c0 = xs[i];
        let c1 = xs[i + 1];
        if c1 - c0 > 1_000 {
            intervals.push((c0, c1));
        }
        i += 2;
    }
    intervals
}

/// Detects non-rectangular / L-shape / notched remnants and slices the polygon at every
/// step coordinate along the primary long axis into ranked width bands (`Zone 1 = Widest`).
pub fn analyze_stepped_sheet(sheet: &PolyI) -> SteppedSheetAnalysis {
    let long_axis = if sheet.bbox.height() >= sheet.bbox.width() {
        LongAxis::Vertical
    } else {
        LongAxis::Horizontal
    };

    if is_axis_aligned_rect(sheet) || sheet.outer.len() < 5 {
        let b = sheet.bbox;
        let (cross_w, along_l) = match long_axis {
            LongAxis::Vertical => (b.width(), b.height()),
            LongAxis::Horizontal => (b.height(), b.width()),
        };
        return SteppedSheetAnalysis {
            is_stepped: false,
            long_axis,
            zones: vec![SheetZoneBand {
                zone_rank: 0,
                bounds: b,
                cross_width: cross_w,
                along_length: along_l,
                area_i128: b.area_i128(),
            }],
            pack_from_high_end: false,
        };
    }

    // Collect unique split coordinates along the primary long axis
    let mut splits: Vec<i64> = sheet
        .outer
        .iter()
        .map(|p| match long_axis {
            LongAxis::Vertical => p.y,
            LongAxis::Horizontal => p.x,
        })
        .collect();
    splits.sort_unstable();
    splits.dedup();

    // Slice into elementary rectangular bands
    let mut raw_bands: Vec<(i64, i64, i64, i64)> = Vec::new(); // (s0, s1, c0, c1)
    for w in splits.windows(2) {
        let s0 = w[0];
        let s1 = w[1];
        if s1 - s0 <= 1_000 {
            continue;
        }
        let s_mid = s0 + (s1 - s0) / 2;
        for (c0, c1) in scanline_cross_intervals(sheet, long_axis, s_mid) {
            // Merge with previous band if contiguous along s and identical cross-section (<= 5 units)
            if let Some(last) = raw_bands.last_mut() {
                if (last.1 - s0).abs() <= 5
                    && (last.2 - c0).abs() <= 5
                    && (last.3 - c1).abs() <= 5
                {
                    last.1 = s1;
                    continue;
                }
            }
            raw_bands.push((s0, s1, c0, c1));
        }
    }

    if raw_bands.is_empty() {
        let b = sheet.bbox;
        let (cross_w, along_l) = match long_axis {
            LongAxis::Vertical => (b.width(), b.height()),
            LongAxis::Horizontal => (b.height(), b.width()),
        };
        return SteppedSheetAnalysis {
            is_stepped: false,
            long_axis,
            zones: vec![SheetZoneBand {
                zone_rank: 0,
                bounds: b,
                cross_width: cross_w,
                along_length: along_l,
                area_i128: b.area_i128(),
            }],
            pack_from_high_end: false,
        };
    }

    let mut zones: Vec<SheetZoneBand> = raw_bands
        .into_iter()
        .map(|(s0, s1, c0, c1)| {
            let bounds = match long_axis {
                LongAxis::Vertical => BBoxI::new(c0, s0, c1, s1),
                LongAxis::Horizontal => BBoxI::new(s0, c0, s1, c1),
            };
            SheetZoneBand {
                zone_rank: 0,
                bounds,
                cross_width: c1 - c0,
                along_length: s1 - s0,
                area_i128: bounds.area_i128(),
            }
        })
        .collect();

    // Rank strictly by cross-sectional width descending (Zone 1 = Widest band), then area desc
    zones.sort_by(|a, b| {
        b.cross_width
            .cmp(&a.cross_width)
            .then_with(|| b.area_i128.cmp(&a.area_i128))
            .then_with(|| a.bounds.min_y.cmp(&b.bounds.min_y))
            .then_with(|| a.bounds.min_x.cmp(&b.bounds.min_x))
    });
    for (rank, z) in zones.iter_mut().enumerate() {
        z.zone_rank = rank;
    }

    // Determine whether Zone 1 sits near the high end of long_axis (wide-top / wide-right)
    let z1 = &zones[0].bounds;
    let (z1_mid, s_min, s_max) = match long_axis {
        LongAxis::Vertical => (
            (z1.min_y + z1.max_y) / 2,
            sheet.bbox.min_y,
            sheet.bbox.max_y,
        ),
        LongAxis::Horizontal => (
            (z1.min_x + z1.max_x) / 2,
            sheet.bbox.min_x,
            sheet.bbox.max_x,
        ),
    };
    let dist_to_low = (z1_mid - s_min).abs();
    let dist_to_high = (s_max - z1_mid).abs();
    let pack_from_high_end = dist_to_high < dist_to_low;

    let is_stepped = zones.len() >= 2;
    SteppedSheetAnalysis {
        is_stepped,
        long_axis,
        zones,
        pack_from_high_end,
    }
}

/// Returns `true` when `sheet` is a non-rectangular stepped remnant (L-shape, T-shape, notch).
pub fn is_stepped_remnant(sheet: &PolyI) -> bool {
    analyze_stepped_sheet(sheet).is_stepped
}

// ============================================================================
// 5-TIER STRICT LEXICOGRAPHIC SCORING FOR L-SHAPE & STEPPED REMNANTS
// ============================================================================

/// Strict 5-tier score for L-shape / stepped remnant layouts:
/// 1. Fewest sheets (`unplaced_count`, then `sheets_count`)
/// 2. Shortest primary consumed length along long axis (`last_sheet_consumed_units`, then `total_consumed_units`)
/// 3. Highest Zone 1 fill density (`zone1_fill_ppm` — parts-per-million of Zone 1 area)
/// 4. Largest single continuous clean offcut (`largest_offcut_area_mm2`)
/// 5. Highest overall yield % (`yield_pct`)
#[derive(Debug, Clone, PartialEq)]
pub struct LShapeScore {
    pub unplaced_count: u32,
    pub sheets_count: u32,
    pub last_sheet_consumed_units: i64,
    pub total_consumed_units: i64,
    pub zone1_fill_ppm: i64,
    pub largest_offcut_area_mm2: f64,
    pub yield_pct: f64,
}

impl LShapeScore {
    /// Returns `Ordering::Less` if `self` is strictly better than `other`.
    pub fn cmp_better(&self, other: &Self) -> Ordering {
        self.unplaced_count
            .cmp(&other.unplaced_count)
            .then_with(|| self.sheets_count.cmp(&other.sheets_count))
            .then_with(|| {
                self.last_sheet_consumed_units
                    .cmp(&other.last_sheet_consumed_units)
            })
            .then_with(|| self.total_consumed_units.cmp(&other.total_consumed_units))
            .then_with(|| other.zone1_fill_ppm.cmp(&self.zone1_fill_ppm))
            .then_with(|| {
                other
                    .largest_offcut_area_mm2
                    .partial_cmp(&self.largest_offcut_area_mm2)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                other
                    .yield_pct
                    .partial_cmp(&self.yield_pct)
                    .unwrap_or(Ordering::Equal)
            })
    }
}

/// Computes the exact Zone 1 fill density (in `[0.0, 1.0]`) for a single sheet's placed polygons.
pub fn compute_zone1_fill_ratio(zone1_bounds: BBoxI, placed_on_sheet: &[PlacedPolyI]) -> f64 {
    let z1_area = zone1_bounds.area_i128();
    if z1_area <= 0 {
        return 0.0;
    }
    let mut filled_area2: i128 = 0;
    for pp in placed_on_sheet {
        if pp.parent_piece_id.is_some() {
            continue;
        }
        let c = centroid(&pp.poly.outer);
        if c.x >= zone1_bounds.min_x
            && c.x <= zone1_bounds.max_x
            && c.y >= zone1_bounds.min_y
            && c.y <= zone1_bounds.max_y
        {
            filled_area2 += pp.poly.signed_area2_outer;
        }
    }
    ((filled_area2 as f64) / (2.0 * (z1_area as f64))).clamp(0.0, 1.0)
}

/// Computes primary consumed length along `analysis.long_axis` from Zone 1's base edge.
fn compute_sheet_consumed_length(
    sheet: &PolyI,
    analysis: &SteppedSheetAnalysis,
    placed_on_sheet: &[PlacedPolyI],
) -> i64 {
    let mut max_span: i64 = 0;
    for pp in placed_on_sheet {
        if pp.parent_piece_id.is_some() {
            continue;
        }
        let span = match (analysis.long_axis, analysis.pack_from_high_end) {
            (LongAxis::Vertical, false) => pp.poly.bbox.max_y - sheet.bbox.min_y,
            (LongAxis::Vertical, true) => sheet.bbox.max_y - pp.poly.bbox.min_y,
            (LongAxis::Horizontal, false) => pp.poly.bbox.max_x - sheet.bbox.min_x,
            (LongAxis::Horizontal, true) => sheet.bbox.max_x - pp.poly.bbox.min_x,
        };
        if span > max_span {
            max_span = span;
        }
    }
    max_span.max(0)
}

// ============================================================================
// WIDE-ZONE-FIRST MULTI-PASS SOLVER
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LShapeOrderVariant {
    /// Bulky & wide parts first (especially parts too wide for Zone 2), then slim fillers in Zone 1.
    WideBulkyFirst,
    /// Largest area parts first across Zone 1, then slim fillers in Zone 1.
    AreaDescZone1,
    /// Cross-section width descending (strictly fills full width of Zone 1 first).
    CrossWidthFirst,
}

fn directional_score(
    analysis: &SteppedSheetAnalysis,
    x: i64,
    y: i64,
    bbox: BBoxI,
) -> (i64, i64, i64) {
    match (analysis.long_axis, analysis.pack_from_high_end) {
        // Wide-bottom: minimize max_y, then y, then x (packs full width at bottom first)
        (LongAxis::Vertical, false) => (bbox.max_y, y, x),
        // Wide-top: maximize min_y (i.e. minimize -min_y), then -max_y, then x
        (LongAxis::Vertical, true) => (-bbox.min_y, -bbox.max_y, x),
        // Wide-left: minimize max_x, then x, then y
        (LongAxis::Horizontal, false) => (bbox.max_x, x, y),
        // Wide-right: maximize min_x (minimize -min_x), then -max_x, then y
        (LongAxis::Horizontal, true) => (-bbox.min_x, -bbox.max_x, y),
    }
}

fn build_sorted_worklist(
    request: &NestRequestV1,
    catalog: &[NfpPartCatalogEntry],
    locked_keys: &HashSet<(String, u32)>,
    narrow_leg_width: i64,
    variant: LShapeOrderVariant,
) -> Vec<HolePackItem> {
    let mut items: Vec<HolePackItem> = Vec::new();
    for (part_idx, part) in request.parts.iter().enumerate() {
        let entry = &catalog[part_idx];
        for inst_idx in 0..part.qty {
            if locked_keys.contains(&(part.id.clone(), inst_idx)) {
                continue;
            }
            items.push(HolePackItem {
                part_idx,
                instance_index: inst_idx,
                priority_rank: entry.priority_rank,
                area2: entry.base_poly.signed_area2_outer,
            });
        }
    }

    items.sort_by(|a, b| {
        let ea = &catalog[a.part_idx];
        let eb = &catalog[b.part_idx];
        let min_a = ea.base_poly.bbox.width().min(ea.base_poly.bbox.height());
        let min_b = eb.base_poly.bbox.width().min(eb.base_poly.bbox.height());
        let max_a = ea.base_poly.bbox.width().max(ea.base_poly.bbox.height());
        let max_b = eb.base_poly.bbox.width().max(eb.base_poly.bbox.height());

        // Parts too wide for the narrow Zone 2 leg MUST pack into Zone 1 first
        let needs_wide_a = min_a > narrow_leg_width;
        let needs_wide_b = min_b > narrow_leg_width;

        a.priority_rank
            .cmp(&b.priority_rank)
            .then_with(|| needs_wide_b.cmp(&needs_wide_a))
            .then_with(|| match variant {
                LShapeOrderVariant::WideBulkyFirst => min_b
                    .cmp(&min_a)
                    .then_with(|| b.area2.cmp(&a.area2))
                    .then_with(|| max_b.cmp(&max_a)),
                LShapeOrderVariant::AreaDescZone1 => b
                    .area2
                    .cmp(&a.area2)
                    .then_with(|| min_b.cmp(&min_a)),
                LShapeOrderVariant::CrossWidthFirst => max_b
                    .cmp(&max_a)
                    .then_with(|| min_b.cmp(&min_a))
                    .then_with(|| b.area2.cmp(&a.area2)),
            })
            .then_with(|| a.part_idx.cmp(&b.part_idx))
            .then_with(|| a.instance_index.cmp(&b.instance_index))
    });

    items
}

#[allow(clippy::too_many_arguments)]
fn try_place_items_on_sheet_pass(
    sheet: &PolyI,
    analysis: &SteppedSheetAnalysis,
    catalog: &[NfpPartCatalogEntry],
    pair_templates: &HashMap<usize, ComplementaryPair>,
    sheet_idx: u32,
    margin_units: i64,
    kerf_units: i64,
    zone_clamp: Option<BBoxI>,
    remaining: &mut Vec<HolePackItem>,
    placed_refs: &mut Vec<SheetPlacedRef>,
    placed_polys: &mut Vec<PlacedPolyI>,
    placements: &mut Vec<NestPlacementV1>,
    placed_net_area2: &mut i128,
    cache: &mut NfpCache,
) -> usize {
    let mut placed_count = 0usize;
    let mut idx = 0usize;

    while idx < remaining.len() {
        let p_idx = remaining[idx].part_idx;
        let entry = &catalog[p_idx];

        // 1. Try pre-coupled complementary pair (0° + 180°) when available & >=2 remain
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
                        sheet,
                        placed_refs,
                        &pair_id,
                        cr,
                        &cluster.combined_hull,
                        margin_units,
                        kerf_units,
                        zone_clamp,
                        cache,
                    );
                    for pt in cands {
                        let cbox = BBoxI::new(
                            pt.x,
                            pt.y,
                            pt.x + cluster.combined_bbox.width(),
                            pt.y + cluster.combined_bbox.height(),
                        );
                        if let Some(z) = zone_clamp {
                            if cbox.min_x < z.min_x - VERIFY_EPS_UNITS
                                || cbox.max_x > z.max_x + VERIFY_EPS_UNITS
                                || cbox.min_y < z.min_y - VERIFY_EPS_UNITS
                                || cbox.max_y > z.max_y + VERIFY_EPS_UNITS
                            {
                                continue;
                            }
                        }
                        let sc = directional_score(analysis, pt.x, pt.y, cbox);
                        if let Some((_, _, _, b_sc)) = &best_pair {
                            if sc >= *b_sc {
                                continue;
                            }
                        }
                        let pa = translate_poly(&cluster.poly_a_in_pair, pt.x, pt.y);
                        let pb = translate_poly(&cluster.poly_b_in_pair, pt.x, pt.y);
                        if can_place_top_level(&pa, sheet, placed_polys, margin_units, kerf_units)
                            && can_place_top_level(&pb, sheet, placed_polys, margin_units, kerf_units)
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
                *placed_net_area2 += 2 * entry.base_poly.net_area2;
                placed_count += 2;
                continue;
            }
        }

        // 2. Single-part placement across all allowed orientations of RotationMode
        let mut best_single: Option<(i64, i64, u16, PolyI, PolyI, (i64, i64, i64))> = None;
        for (rot_deg, rot_poly) in &entry.orientations {
            if let Some((x, y, poly, sc)) = find_best_nfp_position(
                sheet,
                placed_refs,
                placed_polys,
                &entry.part_id,
                *rot_deg,
                rot_poly,
                margin_units,
                kerf_units,
                zone_clamp,
                cache,
                |cx, cy, cb| directional_score(analysis, cx, cy, cb),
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
            *placed_net_area2 += entry.base_poly.net_area2;
            placed_count += 1;
        } else {
            idx += 1;
        }
    }

    placed_count
}

fn run_lshape_variant(
    sheet: &PolyI,
    analysis: &SteppedSheetAnalysis,
    catalog: &[NfpPartCatalogEntry],
    pair_templates: &HashMap<usize, ComplementaryPair>,
    request: &NestRequestV1,
    variant: LShapeOrderVariant,
    cache: &mut NfpCache,
) -> (SolverLayout, LShapeScore) {
    let margin_units = mm_to_units(request.margin_mm.max(0.0));
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));

    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(catalog.len());
    for (idx, c) in catalog.iter().enumerate() {
        id_to_idx.insert(c.part_id.as_str(), idx);
    }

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

    let zone1_bounds = analysis.zones[0].bounds;
    let narrow_leg_width = if analysis.zones.len() >= 2 {
        (analysis.zones[1].cross_width - 2 * margin_units).max(0)
    } else {
        (analysis.zones[0].cross_width - 2 * margin_units).max(0)
    };

    let mut remaining =
        build_sorted_worklist(request, catalog, &locked_keys, narrow_leg_width, variant);

    let mut placements: Vec<NestPlacementV1> =
        Vec::with_capacity(remaining.len() + request.locked_placements.len());
    let mut placed_net_area2: i128 = 0;
    let mut sheet_idx: u32 = 0;

    let mut total_consumed_units: i64 = 0;
    let mut last_sheet_consumed_units: i64 = 0;
    let mut zone1_ratio_sum: f64 = 0.0;
    let mut best_offcut_area_mm2: f64 = 0.0;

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
                    let rot_norm =
                        rotate_poly_normalized(&catalog[p_idx].base_poly, lp.rotation_deg);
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

        // PASS 1 (Wide-Zone-First): Strictly pack Zone 1 across its full width first
        // (both bulky/wide parts & pairs, followed automatically by slim gap-filler parts
        // in the same Zone 1 pass BEFORE any part crosses the shoulder into Zone 2+!)
        if analysis.is_stepped && !remaining.is_empty() {
            placed_on_sheet += try_place_items_on_sheet_pass(
                sheet,
                analysis,
                catalog,
                pair_templates,
                sheet_idx,
                margin_units,
                kerf_units,
                Some(zone1_bounds),
                &mut remaining,
                &mut placed_refs,
                &mut placed_polys,
                &mut placements,
                &mut placed_net_area2,
                cache,
            );
        }

        // PASS 2 (Shoulder & Zone 2+ Leg Fill): Now lift the Zone 1 clamp so remaining parts
        // can cross the shoulder and pack into Zone 2+ legs while minimizing primary consumed length.
        if !remaining.is_empty() {
            placed_on_sheet += try_place_items_on_sheet_pass(
                sheet,
                analysis,
                catalog,
                pair_templates,
                sheet_idx,
                margin_units,
                kerf_units,
                None,
                &mut remaining,
                &mut placed_refs,
                &mut placed_polys,
                &mut placements,
                &mut placed_net_area2,
                cache,
            );
        }

        // PASS 3 (Hole-in-Part Packing): Zero-cost if no parts on this sheet contain holes
        if request.enable_hole_nesting && !remaining.is_empty() {
            let before_len = placements.len();
            let nested = pack_parts_into_host_holes(
                true,
                sheet_idx,
                kerf_units,
                catalog,
                &mut placed_polys,
                &mut placements,
                &mut remaining,
                cache,
            );
            if nested > 0 {
                for pl in &placements[before_len..] {
                    if let Some(&ci) = id_to_idx.get(pl.part_id.as_str()) {
                        placed_net_area2 += catalog[ci].base_poly.net_area2;
                    }
                }
                placed_on_sheet += nested;
            }
        }

        if placed_on_sheet == 0 && !has_locked {
            break;
        }

        let sheet_consumed = compute_sheet_consumed_length(sheet, analysis, &placed_polys);
        total_consumed_units += sheet_consumed;
        last_sheet_consumed_units = sheet_consumed;

        zone1_ratio_sum += compute_zone1_fill_ratio(zone1_bounds, &placed_polys);

        if let Some(offcut) =
            find_largest_clean_offcut(sheet, &placed_polys, margin_units, kerf_units)
        {
            let area = offcut.width_mm * offcut.height_mm;
            if area > best_offcut_area_mm2 {
                best_offcut_area_mm2 = area;
            }
        }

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
    let avg_zone1_ratio = if sheets_count > 0 {
        zone1_ratio_sum / (sheets_count as f64)
    } else {
        0.0
    };

    let v_name = match variant {
        LShapeOrderVariant::WideBulkyFirst => "wide_bulky",
        LShapeOrderVariant::AreaDescZone1 => "area_zone1",
        LShapeOrderVariant::CrossWidthFirst => "cross_width",
    };

    let layout = SolverLayout {
        placements,
        sheets_count,
        used_length_mm: round_mm_3(units_to_mm(last_sheet_consumed_units)),
        yield_pct,
        unplaced_count: remaining.len() as u32,
        strategy: format!("lshape_wide_zone_first_{}", v_name),
    };

    let score = LShapeScore {
        unplaced_count: layout.unplaced_count,
        sheets_count,
        last_sheet_consumed_units,
        total_consumed_units,
        zone1_fill_ppm: (avg_zone1_ratio * 1_000_000.0).round() as i64,
        largest_offcut_area_mm2: best_offcut_area_mm2,
        yield_pct,
    };

    (layout, score)
}

/// Runs the Wide-Zone-First L-Shape / Stepped Remnant Router across deterministic zone-filling
/// orderings and selects the strictly superior layout under the 5-tier `LShapeScore`.
pub fn solve_lshape(request: &NestRequestV1) -> (SolverLayout, LShapeScore) {
    let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
    if sheet.outer.len() < 3 {
        let unplaced: u32 = request.parts.iter().map(|p| p.qty).sum();
        return (
            SolverLayout {
                placements: Vec::new(),
                sheets_count: 0,
                used_length_mm: 0.0,
                yield_pct: 0.0,
                unplaced_count: unplaced,
                strategy: "lshape_invalid_sheet".to_string(),
            },
            LShapeScore {
                unplaced_count: unplaced,
                sheets_count: 0,
                last_sheet_consumed_units: 0,
                total_consumed_units: 0,
                zone1_fill_ppm: 0,
                largest_offcut_area_mm2: 0.0,
                yield_pct: 0.0,
            },
        );
    }

    let analysis = analyze_stepped_sheet(&sheet);
    let kerf_units = mm_to_units(request.kerf_mm.max(0.0));
    let catalog = build_nfp_part_catalog(&request.parts);
    let mut cache = NfpCache::new(kerf_units);

    let mut pair_templates: HashMap<usize, ComplementaryPair> = HashMap::new();
    if request.enable_pair_clustering {
        for (idx, part) in request.parts.iter().enumerate() {
            if let Some(pair) = build_complementary_pair(part, kerf_units, &mut cache) {
                pair_templates.insert(idx, pair);
            }
        }
    }

    let variants = [
        LShapeOrderVariant::WideBulkyFirst,
        LShapeOrderVariant::AreaDescZone1,
        LShapeOrderVariant::CrossWidthFirst,
    ];

    let mut best: Option<(SolverLayout, LShapeScore)> = None;
    for &variant in &variants {
        let cand = run_lshape_variant(
            &sheet,
            &analysis,
            &catalog,
            &pair_templates,
            request,
            variant,
            &mut cache,
        );
        let is_better = match &best {
            None => true,
            Some((_, b_score)) => cand.1.cmp_better(b_score).is_lt(),
        };
        if is_better {
            best = Some(cand);
        }
    }

    best.expect("at least one L-shape variant evaluated")
}

// ============================================================================
// UNIT TESTS — 625×2438 MM L-SHAPE WIDE-ZONE-FIRST & MULTI-ORIENTATION REMNANTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{normalize_poly_to_origin, verify_sheet_layout};
    use crate::types::{NestPartInputV1, PartPriority, COORD_SCALE, SCHEMA_VERSION_V1};
    use std::collections::BTreeMap;

    fn verify_layout_zero_violations(request: &NestRequestV1, layout: &SolverLayout) {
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
            let rot = rotate_poly_normalized(bases.get(pl.part_id.as_str()).unwrap(), pl.rotation_deg);
            let poly = translate_poly(&rot, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm));
            by_sheet.entry(pl.sheet_index).or_default().push(PlacedPolyI {
                part_id: pl.part_id.clone(),
                poly,
                parent_piece_id: pl.parent_piece_id.clone(),
            });
        }

        for placed in by_sheet.values() {
            let rep = verify_sheet_layout(&sheet, placed, margin, kerf);
            assert_eq!(rep.overlap_count, 0, "Zero overlaps required on L-shape");
            assert_eq!(rep.out_of_bounds_count, 0, "Zero OOB required on L-shape");
        }
    }

    #[test]
    fn lshape_625x2438_fills_wide_base_pocket_heavily_before_climbing_narrow_leg() {
        // 625 x 2438 mm L-shape sheet:
        //   Zone 1 (Wide Bottom): x in [0, 625], y in [0, 900]  (width = 625 mm)
        //   Zone 2 (Narrow Leg):  x in [0, 300], y in [900, 2438] (width = 300 mm)
        let lshape_625x2438 = vec![
            [0.0, 0.0],
            [625.0, 0.0],
            [625.0, 900.0],
            [300.0, 900.0],
            [300.0, 2438.0],
            [0.0, 2438.0],
        ];

        let sheet_poly = build_poly_from_mm(&lshape_625x2438, &[]);
        let analysis = analyze_stepped_sheet(&sheet_poly);
        assert!(analysis.is_stepped, "625x2438 L-shape must be detected as stepped");
        assert_eq!(analysis.long_axis, LongAxis::Vertical);
        assert!(!analysis.pack_from_high_end, "Wide bottom packs from low Y");
        assert_eq!(analysis.zones.len(), 2);
        assert_eq!(analysis.zones[0].cross_width, mm_to_units(625.0));
        assert_eq!(analysis.zones[1].cross_width, mm_to_units(300.0));

        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: lshape_625x2438,
            margin_mm: 5.0,
            kerf_mm: 2.0,
            seed: 77,
            time_budget_ms: 2000,
            enable_hole_nesting: false,
            enable_pair_clustering: true,
            enable_common_line: false,
            parts: vec![
                // Wide plates that fit across Zone 1's 625mm width (2 side-by-side in Zone 1, impossible side-by-side in 300mm leg)
                NestPartInputV1 {
                    id: "wide_plate_290x260".to_string(),
                    label: "Wide Plate 290x260".to_string(),
                    outer_mm: vec![[0.0, 0.0], [290.0, 0.0], [290.0, 260.0], [0.0, 260.0]],
                    holes_mm: Vec::new(),
                    qty: 6,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::High,
                },
                // Slim gap fillers that should top off Zone 1 pockets first before climbing into narrow leg
                NestPartInputV1 {
                    id: "slim_bar_80x180".to_string(),
                    label: "Slim Bar 80x180".to_string(),
                    outer_mm: vec![[0.0, 0.0], [80.0, 0.0], [80.0, 180.0], [0.0, 180.0]],
                    holes_mm: Vec::new(),
                    qty: 6,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::Filler,
                },
            ],
            locked_placements: Vec::new(),
        };

        let (layout, score) = solve_lshape(&req);
        assert_eq!(layout.unplaced_count, 0, "All 12 parts must place");
        assert_eq!(layout.sheets_count, 1, "All 12 parts must fit on 1 L-shape sheet");
        verify_layout_zero_violations(&req, &layout);

        // Assert Zone 1 wide-base pocket (y <= 900) fills heavily before climbing into narrow leg
        let zone1_fill = (score.zone1_fill_ppm as f64) / 1_000_000.0;
        assert!(
            zone1_fill >= 0.70,
            "Expected Zone 1 wide-base pocket fill >= 70%, got {:.1}%",
            zone1_fill * 100.0
        );

        let wide_in_zone1 = layout
            .placements
            .iter()
            .filter(|p| p.part_id == "wide_plate_290x260" && p.y_mm < 900.0)
            .count();
        assert_eq!(
            wide_in_zone1, 6,
            "All 6 wide plates must pack inside the 625x900 wide-base pocket first"
        );
    }

    #[test]
    fn lshape_wide_top_and_wide_right_identify_zone1_symmetrically() {
        // Wide-top L-shape: narrow bottom leg [0,300]x[0,1200], wide top pocket [0,625]x[1200,2000]
        let wide_top = vec![
            [0.0, 0.0],
            [300.0, 0.0],
            [300.0, 1200.0],
            [625.0, 1200.0],
            [625.0, 2000.0],
            [0.0, 2000.0],
        ];
        let a_top = analyze_stepped_sheet(&build_poly_from_mm(&wide_top, &[]));
        assert!(a_top.is_stepped);
        assert_eq!(a_top.long_axis, LongAxis::Vertical);
        assert!(a_top.pack_from_high_end, "Wide-top L-shape must anchor Zone 1 at high Y");
        assert_eq!(a_top.zones[0].cross_width, mm_to_units(625.0));

        // Wide-right horizontal L-shape: narrow left [0,1200]x[0,300], wide right [1200,2000]x[0,625]
        let wide_right = vec![
            [0.0, 0.0],
            [2000.0, 0.0],
            [2000.0, 625.0],
            [1200.0, 625.0],
            [1200.0, 300.0],
            [0.0, 300.0],
        ];
        let a_right = analyze_stepped_sheet(&build_poly_from_mm(&wide_right, &[]));
        assert!(a_right.is_stepped);
        assert_eq!(a_right.long_axis, LongAxis::Horizontal);
        assert!(a_right.pack_from_high_end, "Wide-right L-shape must anchor Zone 1 at high X");
        assert_eq!(a_right.zones[0].cross_width, mm_to_units(625.0));
    }
}
