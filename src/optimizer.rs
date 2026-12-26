//! Two-stage cooperative time-sliced metaheuristic nesting optimizer for `ns-nesting-wasm`.
//!
//! Stage 1 (Immediate Deterministic Baseline):
//! - Evaluates Exact Grid / 2-Zone Guillotine (`grid.rs`), MaxRects (`BSSF`/`BAF`/`BL`),
//!   Wide-Zone-First L-Shape router (`lshape.rs`), and 4 ordered NFP Bottom-Left-Fill passes
//!   (Largest Area, Widest/Bulkiest, Longest Edge, Shape-Grouped) with Hole-in-Part nesting.
//! - Applies 2D Sliding Gravity Compaction (biased strongly toward Zone 1's base wall on L-shapes).
//! - Independently verifies every candidate (`overlap_count == 0 && out_of_bounds_count == 0`).
//!
//! Stage 2 (Cooperative Time-Sliced Search via `step_for_ms`):
//! - Simulated Annealing over unlocked part permutations and allowed rotation angles
//!   (strictly preserving Manual Mode `locked_placements`).
//! - Dedicated Ruin & Recreate ("Eliminate Last Sheet") pass whenever `sheets_count >= 2`
//!   and the sparsest unlocked sheet holds `<= 40%` area or `<= 8` parts.
//! - Deterministic `Xorshift64` PRNG seeded by `request.seed`.
//! - Zero `std::time::Instant` usage (uses `js_sys::Date::now()` on `wasm32-unknown-unknown`,
//!   and injectable clock support for deterministic desktop `cargo test`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::grid::{solve_exact_grid, solve_max_rects};
use crate::kernel::{
    build_poly_from_mm, can_place_top_level, is_axis_aligned_rect, mm_to_units,
    rotate_poly_normalized, round_mm_3, translate_poly, units_to_mm, verify_sheet_layout,
    Xorshift64,
};
use crate::lshape::{
    analyze_stepped_sheet, compute_zone1_fill_ratio, solve_lshape, LongAxis, SteppedSheetAnalysis,
};
use crate::nfp::{
    build_complementary_pair, build_nfp_part_catalog, find_best_nfp_position,
    generate_nfp_candidates, pack_parts_into_host_holes, ComplementaryPair, HolePackItem, NfpCache,
    NfpPartCatalogEntry, SheetPlacedRef,
};
use crate::types::{
    BBoxI, CleanOffcutMm, EngineKind, NestPlacementV1, NestRequestV1, NestResponseV1,
    NestVerificationV1, PlacedPolyI, PolyI, RotationMode, SolverLayout, SCHEMA_VERSION_V1,
};

/// Cross-platform monotonic-friendly millisecond clock without `std::time::Instant`
/// (which panics on `wasm32-unknown-unknown`).
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn platform_now_ms() -> f64 {
    js_sys::Date::now()
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn platform_now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

/// Ordered gene representing a single unlocked part instance in the SA genome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OrderGene {
    part_idx: usize,
    instance_index: u32,
    /// Optional preferred index into `catalog[part_idx].orientations` (`None` = evaluate all allowed).
    preferred_rot_idx: Option<usize>,
}

/// Verified multi-sheet scoring tuple for comparing optimizer candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateMetrics {
    pub unplaced_count: u32,
    pub sheets_count: u32,
    pub last_sheet_consumed_units: i64,
    pub total_consumed_units: i64,
    pub zone1_fill_ppm: i64,
    pub largest_offcut_area_mm2: f64,
    pub yield_pct: f64,
    pub verification: NestVerificationV1,
}

impl CandidateMetrics {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.verification.overlap_count == 0 && self.verification.out_of_bounds_count == 0
    }

    /// Returns `Ordering::Less` if `self` is strictly better than `other`.
    pub fn cmp_better(&self, other: &Self, prefer_zone1: bool) -> Ordering {
        // Valid zero-violation layouts strictly beat any invalid layout
        other
            .is_valid()
            .cmp(&self.is_valid())
            .then_with(|| self.unplaced_count.cmp(&other.unplaced_count))
            .then_with(|| self.sheets_count.cmp(&other.sheets_count))
            .then_with(|| {
                self.last_sheet_consumed_units
                    .cmp(&other.last_sheet_consumed_units)
            })
            .then_with(|| self.total_consumed_units.cmp(&other.total_consumed_units))
            .then_with(|| {
                if prefer_zone1 {
                    other.zone1_fill_ppm.cmp(&self.zone1_fill_ppm)
                } else {
                    Ordering::Equal
                }
            })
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

    /// Scalar energy for Simulated Annealing acceptance probability (lower is better).
    fn sa_energy(&self, sheet_span_units: i64) -> f64 {
        let span = (sheet_span_units.max(1)) as f64;
        (self.unplaced_count as f64) * 1_000.0
            + (self.sheets_count as f64) * 100.0
            + ((self.last_sheet_consumed_units as f64) / span) * 15.0
            + ((self.total_consumed_units as f64) / span) * 2.0
            - (self.yield_pct * 0.15)
            - ((self.zone1_fill_ppm as f64) / 1_000_000.0) * 3.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaselineOrderKind {
    AreaDesc,
    WidestBulkiestFirst,
    LongestEdgeFirst,
    ShapeGrouped,
}

/// Stateful cooperative nesting optimizer kept alive inside WASM linear memory
/// across `NestSession::step(slice_ms)` calls.
pub struct OptimizerEngine {
    request: NestRequestV1,
    sheet: PolyI,
    analysis: SteppedSheetAnalysis,
    margin_units: i64,
    kerf_units: i64,
    catalog: Vec<NfpPartCatalogEntry>,
    id_to_idx: HashMap<String, usize>,
    pair_templates: HashMap<usize, ComplementaryPair>,
    locked_keys: HashSet<(String, u32)>,
    locked_by_sheet: HashMap<u32, Vec<NestPlacementV1>>,
    max_locked_sheet: Option<u32>,
    total_expected_parts: usize,
    cache: NfpCache,
    rng: Xorshift64,

    // Search state
    baseline_sheets_count: u32,
    best_placements: Vec<NestPlacementV1>,
    best_metrics: CandidateMetrics,
    current_genome: Vec<OrderGene>,
    current_metrics: CandidateMetrics,
    temperature: f64,
    iterations: u64,
    elapsed_ms: f64,
    done: bool,
}

impl OptimizerEngine {
    /// Parses/validates a `NestRequestV1`, builds internal integer geometry & caches,
    /// and immediately executes Stage 1 (deterministic baselines + 2D gravity compaction).
    pub fn new(request: NestRequestV1) -> Result<Self, String> {
        if request.schema_version != SCHEMA_VERSION_V1 {
            return Err(format!(
                "unsupported_schema_version: {}",
                request.schema_version
            ));
        }
        if !request.margin_mm.is_finite() || request.margin_mm < 0.0 {
            return Err("invalid_margin_mm".to_string());
        }
        if !request.kerf_mm.is_finite() || request.kerf_mm < 0.0 {
            return Err("invalid_kerf_mm".to_string());
        }

        let sheet = build_poly_from_mm(&request.sheet_polygon_mm, &[]);
        if sheet.outer.len() < 3 || sheet.signed_area2_outer <= 0 {
            return Err("invalid_sheet_polygon".to_string());
        }

        let margin_units = mm_to_units(request.margin_mm.max(0.0));
        let kerf_units = mm_to_units(request.kerf_mm.max(0.0));
        let analysis = analyze_stepped_sheet(&sheet);
        let catalog = build_nfp_part_catalog(&request.parts);

        let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(catalog.len());
        for (idx, c) in catalog.iter().enumerate() {
            id_to_idx.insert(c.part_id.clone(), idx);
        }

        let mut locked_keys: HashSet<(String, u32)> = HashSet::new();
        let mut locked_by_sheet: HashMap<u32, Vec<NestPlacementV1>> = HashMap::new();
        let mut max_locked_sheet: Option<u32> = None;
        for lp in &request.locked_placements {
            if !id_to_idx.contains_key(&lp.part_id) {
                return Err(format!("unknown_locked_part_id: {}", lp.part_id));
            }
            locked_keys.insert((lp.part_id.clone(), lp.instance_index));
            let mut pinned = lp.clone();
            pinned.locked = Some(true);
            locked_by_sheet
                .entry(lp.sheet_index)
                .or_default()
                .push(pinned);
            max_locked_sheet = Some(match max_locked_sheet {
                Some(prev) => prev.max(lp.sheet_index),
                None => lp.sheet_index,
            });
        }

        let total_expected_parts: usize = request.parts.iter().map(|p| p.qty as usize).sum();
        let mut cache = NfpCache::new(kerf_units);
        let mut pair_templates: HashMap<usize, ComplementaryPair> = HashMap::new();
        if request.enable_pair_clustering {
            for (idx, part) in request.parts.iter().enumerate() {
                if let Some(pair) = build_complementary_pair(part, kerf_units, &mut cache) {
                    pair_templates.insert(idx, pair);
                }
            }
        }

        let initial_genome = Self::build_ordered_genome(
            &request,
            &catalog,
            &locked_keys,
            BaselineOrderKind::AreaDesc,
        );
        let empty_metrics = CandidateMetrics {
            unplaced_count: total_expected_parts as u32,
            sheets_count: 0,
            last_sheet_consumed_units: 0,
            total_consumed_units: 0,
            zone1_fill_ppm: 0,
            largest_offcut_area_mm2: 0.0,
            yield_pct: 0.0,
            verification: NestVerificationV1 {
                overlap_count: 0,
                out_of_bounds_count: 0,
                min_gap_mm: None,
                largest_clean_offcut_mm: None,
            },
        };

        let mut engine = Self {
            rng: Xorshift64::new(request.seed),
            request,
            sheet,
            analysis,
            margin_units,
            kerf_units,
            catalog,
            id_to_idx,
            pair_templates,
            locked_keys,
            locked_by_sheet,
            max_locked_sheet,
            total_expected_parts,
            cache,
            baseline_sheets_count: 0,
            best_placements: Vec::new(),
            best_metrics: empty_metrics.clone(),
            current_genome: initial_genome,
            current_metrics: empty_metrics,
            temperature: 8.0,
            iterations: 0,
            elapsed_ms: 0.0,
            done: false,
        };

        engine.run_stage1_baselines();
        Ok(engine)
    }

    /// Stage 1: Immediate deterministic multi-engine baseline + 2D Sliding Gravity Compaction.
    fn run_stage1_baselines(&mut self) {
        let mut best_cand: Option<(Vec<NestPlacementV1>, CandidateMetrics, bool)> = None;
        let prefer_zone1 = self.analysis.is_stepped;

        let mut consider = |placements: Vec<NestPlacementV1>,
                            is_exact_grid: bool,
                            engine_ref: &Self,
                            best_slot: &mut Option<(Vec<NestPlacementV1>, CandidateMetrics, bool)>| {
            let (norm_pl, metrics) = engine_ref.evaluate_and_verify(&placements);
            if !metrics.is_valid() {
                return;
            }
            let take = match best_slot {
                None => true,
                Some((_, b_met, _)) => metrics.cmp_better(b_met, prefer_zone1).is_lt(),
            };
            if take {
                *best_slot = Some((norm_pl, metrics, is_exact_grid));
            }
        };

        // 1. Exact Grid / 2-Zone Guillotine (rectangular uniform batches)
        let mut exact_grid_single_sheet_optimal = false;
        if let Some(grid_layout) = solve_exact_grid(&self.request) {
            let active_skus = self.request.parts.iter().filter(|p| p.qty > 0).count();
            let is_single_opt =
                grid_layout.sheets_count <= 1 && grid_layout.unplaced_count == 0 && active_skus <= 1;
            consider(grid_layout.placements, is_single_opt, self, &mut best_cand);
        }

        // 2. MaxRects (BSSF / BAF / BottomLeft) on rectangular sheets
        if is_axis_aligned_rect(&self.sheet) {
            let mr_layout = solve_max_rects(&self.request);
            consider(mr_layout.placements, false, self, &mut best_cand);
        }

        // 3. Wide-Zone-First L-Shape / Stepped Remnant Router
        if self.analysis.is_stepped {
            let (lshape_layout, _) = solve_lshape(&self.request);
            consider(lshape_layout.placements, false, self, &mut best_cand);
        }

        // 4. Ordered NFP Bottom-Left-Fill passes (Area, Bulkiest, Longest Edge, Shape-Grouped) + Hole Packer
        let order_kinds = [
            BaselineOrderKind::AreaDesc,
            BaselineOrderKind::WidestBulkiestFirst,
            BaselineOrderKind::LongestEdgeFirst,
            BaselineOrderKind::ShapeGrouped,
        ];
        let mut best_genome = self.current_genome.clone();
        let mut best_genome_metrics: Option<CandidateMetrics> = None;

        for &kind in &order_kinds {
            let genome = Self::build_ordered_genome(
                &self.request,
                &self.catalog,
                &self.locked_keys,
                kind,
            );
            let layout = self.pack_from_genome(&genome);
            let (norm_pl, metrics) = self.evaluate_and_verify(&layout.placements);
            if metrics.is_valid() {
                let better_genome = match &best_genome_metrics {
                    None => true,
                    Some(bm) => metrics.cmp_better(bm, prefer_zone1).is_lt(),
                };
                if better_genome {
                    best_genome = genome;
                    best_genome_metrics = Some(metrics.clone());
                }

                let take = match &best_cand {
                    None => true,
                    Some((_, b_met, _)) => metrics.cmp_better(b_met, prefer_zone1).is_lt(),
                };
                if take {
                    best_cand = Some((norm_pl, metrics, false));
                }
            }
        }

        if let Some((pl, met, was_exact_opt)) = best_cand {
            exact_grid_single_sheet_optimal = was_exact_opt;

            // Apply 2D Sliding Gravity Compaction (biased toward Zone 1 base wall on L-shapes)
            let compacted = self.compact_layout_2d(&pl);
            let (comp_norm, comp_met) = self.evaluate_and_verify(&compacted);
            if comp_met.is_valid() && comp_met.cmp_better(&met, prefer_zone1).is_le() {
                self.best_placements = comp_norm;
                self.best_metrics = comp_met;
            } else {
                self.best_placements = pl;
                self.best_metrics = met;
            }
        } else {
            // Fallback to verifying empty/locked-only layout
            let (norm_pl, met) = self.evaluate_and_verify(&self.request.locked_placements);
            self.best_placements = norm_pl;
            self.best_metrics = met;
        }

        self.baseline_sheets_count = self.best_metrics.sheets_count;
        self.current_genome = best_genome;
        self.current_metrics = best_genome_metrics.unwrap_or_else(|| self.best_metrics.clone());
        self.iterations = 1;

        // Done immediately if nothing unlocked to optimize, time budget is 0, or exact single-sheet grid optimal
        if self.current_genome.is_empty()
            || self.request.time_budget_ms == 0
            || exact_grid_single_sheet_optimal
        {
            self.done = true;
        }
    }

    /// Runs Stage 2 iterative search cooperatively for up to `slice_ms` using the platform clock.
    pub fn step_for_ms(&mut self, slice_ms: f64) -> NestResponseV1 {
        self.step_for_ms_with_clock(slice_ms, platform_now_ms)
    }

    /// Runs Stage 2 iterative search cooperatively for up to `slice_ms` using an injectable clock
    /// (`now_ms_fn`) for deterministic desktop testing.
    pub fn step_for_ms_with_clock<F>(&mut self, slice_ms: f64, mut now_ms_fn: F) -> NestResponseV1
    where
        F: FnMut() -> f64,
    {
        if self.done {
            return self.build_response();
        }

        let budget_ms = self.request.time_budget_ms as f64;
        let remaining_budget = (budget_ms - self.elapsed_ms).max(0.0);
        if remaining_budget <= 0.0 {
            self.done = true;
            return self.build_response();
        }

        let effective_slice = slice_ms.max(1.0).min(remaining_budget);
        let t_start = now_ms_fn();
        let sheet_span = self
            .sheet
            .bbox
            .width()
            .max(self.sheet.bbox.height())
            .max(1);
        let prefer_zone1 = self.analysis.is_stepped;

        // Cap iterations per slice so even a constant synthetic clock terminates cleanly
        let max_iters_per_slice: u32 = 48;
        let mut slice_iters: u32 = 0;

        loop {
            // Every 3rd iteration (when >=2 sheets and a sparse sheet exists), run Ruin & Recreate
            let ran_ruin = if self.iterations % 3 == 0 && self.best_metrics.sheets_count >= 2 {
                self.try_ruin_and_recreate_eliminate_last_sheet()
            } else {
                false
            };

            if !ran_ruin {
                // Simulated Annealing mutation over unlocked genome order + allowed rotations
                let mutated = self.mutate_genome(&self.current_genome);
                let layout = self.pack_from_genome(&mutated);
                let (mut norm_pl, mut metrics) = self.evaluate_and_verify(&layout.placements);

                if metrics.is_valid() {
                    // Compact promising candidates (same or fewer sheets than best)
                    if metrics.sheets_count <= self.best_metrics.sheets_count {
                        let compacted = self.compact_layout_2d(&norm_pl);
                        let (comp_pl, comp_met) = self.evaluate_and_verify(&compacted);
                        if comp_met.is_valid() && comp_met.cmp_better(&metrics, prefer_zone1).is_le()
                        {
                            norm_pl = comp_pl;
                            metrics = comp_met;
                        }
                    }

                    if metrics.cmp_better(&self.best_metrics, prefer_zone1).is_lt() {
                        self.best_placements = norm_pl;
                        self.best_metrics = metrics.clone();
                        self.current_genome = mutated;
                        self.current_metrics = metrics;
                    } else {
                        let e_curr = self.current_metrics.sa_energy(sheet_span);
                        let e_cand = metrics.sa_energy(sheet_span);
                        let delta = e_cand - e_curr;
                        let accept = delta <= 0.0
                            || self.rng.next_f64() < (-delta / self.temperature.max(0.05)).exp();
                        if accept {
                            self.current_genome = mutated;
                            self.current_metrics = metrics;
                        }
                    }
                }
                self.temperature = (self.temperature * 0.985).max(0.05);
            }

            self.iterations += 1;
            slice_iters += 1;

            let now = now_ms_fn();
            let slice_elapsed = (now - t_start).max(0.0);
            if slice_elapsed >= effective_slice || slice_iters >= max_iters_per_slice {
                // If synthetic clock didn't advance, account for at least 1ms per slice step
                let credited = if slice_elapsed > 0.0 {
                    slice_elapsed
                } else {
                    effective_slice
                };
                self.elapsed_ms += credited;
                break;
            }
        }

        if self.elapsed_ms >= budget_ms {
            self.done = true;
        }

        self.build_response()
    }

    /// Returns the current verified `NestResponseV1` snapshot.
    pub fn build_response(&self) -> NestResponseV1 {
        let sheets_freed = self
            .baseline_sheets_count
            .saturating_sub(self.best_metrics.sheets_count);
        NestResponseV1 {
            schema_version: SCHEMA_VERSION_V1,
            engine: EngineKind::Wasm,
            done: self.done,
            iterations: self.iterations,
            elapsed_ms: self.elapsed_ms.round().max(0.0) as u64,
            sheets_count: self.best_metrics.sheets_count,
            yield_pct: self.best_metrics.yield_pct,
            used_length_mm: round_mm_3(units_to_mm(self.best_metrics.last_sheet_consumed_units)),
            sheets_freed,
            placements: self.best_placements.clone(),
            verification: self.best_metrics.verification,
        }
    }

    /// Serializes the current verified `NestResponseV1` into JSON.
    pub fn best_response_json(&self) -> String {
        let resp = self.build_response();
        serde_json::to_string(&resp)
            .unwrap_or_else(|e| format!("{{\"error\":\"serialize_failed:{}\"}}", e))
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    // ========================================================================
    // RUIN & RECREATE ("ELIMINATE LAST SHEET") PASS
    // ========================================================================

    /// Whenever `sheets_count >= 2` and the least-filled unlocked sheet holds `<= 40%` area
    /// (or `<= 8` parts), ejects those parts plus ~20% neighboring unlocked parts from fuller
    /// sheets and attempts verified re-insertion into sheets `0..N-1` to eliminate a full plate.
    fn try_ruin_and_recreate_eliminate_last_sheet(&mut self) -> bool {
        let num_sheets = self.best_metrics.sheets_count;
        if num_sheets < 2 || self.best_placements.is_empty() {
            return false;
        }

        let mut by_sheet: BTreeMap<u32, Vec<NestPlacementV1>> = BTreeMap::new();
        for pl in &self.best_placements {
            by_sheet.entry(pl.sheet_index).or_default().push(pl.clone());
        }

        // Identify the sparsest sheet that contains ZERO locked placements (so it can be eliminated)
        let sheet_area2 = self.sheet.signed_area2_outer.max(1) as f64;
        let mut sparsest: Option<(u32, f64, usize)> = None;

        for (&s_idx, pls) in &by_sheet {
            let has_locked = pls.iter().any(|p| p.locked == Some(true))
                || self.locked_by_sheet.contains_key(&s_idx);
            if has_locked {
                continue;
            }
            let mut area2: i128 = 0;
            for pl in pls {
                if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                    area2 += self.catalog[p_idx].base_poly.net_area2;
                }
            }
            let fill_ratio = (area2 as f64) / sheet_area2;
            let count = pls.len();
            let better_sparse = match sparsest {
                None => true,
                Some((_, best_ratio, best_cnt)) => {
                    fill_ratio < best_ratio || ((fill_ratio - best_ratio).abs() < 1e-6 && count < best_cnt)
                }
            };
            if better_sparse {
                sparsest = Some((s_idx, fill_ratio, count));
            }
        }

        let (sparse_sheet_idx, sparse_fill_ratio, sparse_count) = match sparsest {
            Some(v) => v,
            None => return false,
        };

        // Eligibility trigger: <= 40% area OR <= 8 parts on sparsest sheet
        if sparse_fill_ratio > 0.40 && sparse_count > 8 {
            return false;
        }

        // 1. Eject ALL parts from the sparsest sheet + ~20% neighbor unlocked parts on fuller sheets
        let mut ejected: Vec<HolePackItem> = Vec::new();
        let mut kept_sheets: Vec<(u32, Vec<NestPlacementV1>)> = Vec::new();

        for (s_idx, mut pls) in by_sheet {
            if s_idx == sparse_sheet_idx {
                for pl in pls {
                    if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                        ejected.push(HolePackItem {
                            part_idx: p_idx,
                            instance_index: pl.instance_index,
                            priority_rank: self.catalog[p_idx].priority_rank,
                            area2: self.catalog[p_idx].base_poly.signed_area2_outer,
                        });
                    }
                }
                continue;
            }

            // Pick ~20% unlocked top-level neighbors from this fuller sheet (biased toward exposed end)
            let unlocked_indices: Vec<usize> = pls
                .iter()
                .enumerate()
                .filter(|(_, p)| p.locked != Some(true) && p.parent_piece_id.is_none())
                .map(|(i, _)| i)
                .collect();

            let eject_target = ((unlocked_indices.len() as f64) * 0.20).ceil() as usize;
            let eject_target = eject_target.min(unlocked_indices.len()).min(6);

            let mut to_remove_set: HashSet<usize> = HashSet::new();
            if eject_target > 0 {
                // Sort unlocked parts on this sheet by highest primary coordinate (most exposed) + slight jitter
                let mut ranked: Vec<(i64, usize)> = unlocked_indices
                    .into_iter()
                    .map(|i| {
                        let p = &pls[i];
                        let primary = match (self.analysis.long_axis, self.analysis.pack_from_high_end)
                        {
                            (LongAxis::Vertical, false) => mm_to_units(p.y_mm),
                            (LongAxis::Vertical, true) => -mm_to_units(p.y_mm),
                            (LongAxis::Horizontal, false) => mm_to_units(p.x_mm),
                            (LongAxis::Horizontal, true) => -mm_to_units(p.x_mm),
                        };
                        let jitter = (self.rng.next_u64() % 40_000) as i64;
                        (primary + jitter, i)
                    })
                    .collect();
                ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                for &(_, rem_i) in ranked.iter().take(eject_target) {
                    to_remove_set.insert(rem_i);
                }
            }

            // If we eject a host part that had hole-nested children, eject those children too so they repack cleanly
            let ejected_host_ids: HashSet<String> = to_remove_set
                .iter()
                .map(|&i| pls[i].part_id.clone())
                .collect();
            for (i, p) in pls.iter().enumerate() {
                if p.locked != Some(true) {
                    if let Some(ref pid) = p.parent_piece_id {
                        if ejected_host_ids.contains(pid) {
                            to_remove_set.insert(i);
                        }
                    }
                }
            }

            let mut kept_on_sheet = Vec::with_capacity(pls.len().saturating_sub(to_remove_set.len()));
            for (i, pl) in pls.drain(..).enumerate() {
                if to_remove_set.contains(&i) {
                    if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                        ejected.push(HolePackItem {
                            part_idx: p_idx,
                            instance_index: pl.instance_index,
                            priority_rank: self.catalog[p_idx].priority_rank,
                            area2: self.catalog[p_idx].base_poly.signed_area2_outer,
                        });
                    }
                } else {
                    kept_on_sheet.push(pl);
                }
            }
            kept_sheets.push((s_idx, kept_on_sheet));
        }

        if ejected.is_empty() || kept_sheets.is_empty() {
            return false;
        }

        // 2. Re-sort ejected parts by bulkiness/area descending (with deterministic tie-break jitter)
        let flip_sort = self.rng.next_usize(2) == 1;
        ejected.sort_by(|a, b| {
            let ea = &self.catalog[a.part_idx];
            let eb = &self.catalog[b.part_idx];
            let bulk_a = ea.base_poly.bbox.width().min(ea.base_poly.bbox.height());
            let bulk_b = eb.base_poly.bbox.width().min(eb.base_poly.bbox.height());
            if flip_sort {
                bulk_b.cmp(&bulk_a).then_with(|| b.area2.cmp(&a.area2))
            } else {
                b.area2.cmp(&a.area2).then_with(|| bulk_b.cmp(&bulk_a))
            }
        });

        // 3. Attempt re-insertion strictly into the N-1 surviving sheets (re-indexed 0..N-1)
        let mut rebuilt_placements: Vec<NestPlacementV1> =
            Vec::with_capacity(self.best_placements.len());
        let mut remaining = ejected.clone();

        for (new_sheet_idx_usize, (_, kept_pls)) in kept_sheets.into_iter().enumerate() {
            let new_sheet_idx = new_sheet_idx_usize as u32;
            let mut placed_polys: Vec<PlacedPolyI> = Vec::with_capacity(kept_pls.len() + remaining.len());
            let mut placed_refs: Vec<SheetPlacedRef> = Vec::with_capacity(kept_pls.len() + remaining.len());
            let mut sheet_placements: Vec<NestPlacementV1> = Vec::with_capacity(kept_pls.len() + remaining.len());

            for mut pl in kept_pls {
                pl.sheet_index = new_sheet_idx;
                if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                    let rot_deg = (pl.rotation_deg.round().rem_euclid(360.0)) as u16;
                    let rot_norm =
                        rotate_poly_normalized(&self.catalog[p_idx].base_poly, pl.rotation_deg);
                    let lx = mm_to_units(pl.x_mm);
                    let ly = mm_to_units(pl.y_mm);
                    let poly = translate_poly(&rot_norm, lx, ly);
                    let pp = PlacedPolyI {
                        part_id: pl.part_id.clone(),
                        poly,
                        parent_piece_id: pl.parent_piece_id.clone(),
                    };
                    if pl.parent_piece_id.is_none() {
                        placed_refs.push(SheetPlacedRef {
                            part_id: pl.part_id.clone(),
                            rot_deg,
                            origin_x: lx,
                            origin_y: ly,
                            poly_norm: rot_norm,
                            placed_poly: pp.clone(),
                        });
                    }
                    placed_polys.push(pp);
                    sheet_placements.push(pl);
                }
            }

            // First try Hole-in-Part packing into any existing host cutouts on this surviving sheet
            if self.request.enable_hole_nesting && !remaining.is_empty() {
                let _ = pack_parts_into_host_holes(
                    true,
                    new_sheet_idx,
                    self.kerf_units,
                    &self.catalog,
                    &mut placed_polys,
                    &mut sheet_placements,
                    &mut remaining,
                    &mut self.cache,
                );
            }

            // Next try complementary pairs + single NFP re-insertion into open pockets of this sheet
            self.reinsert_items_into_sheet(
                new_sheet_idx,
                &mut remaining,
                &mut placed_refs,
                &mut placed_polys,
                &mut sheet_placements,
            );

            // Final Hole-in-Part sweep in case a newly inserted part brought new holes
            if self.request.enable_hole_nesting && !remaining.is_empty() {
                let _ = pack_parts_into_host_holes(
                    true,
                    new_sheet_idx,
                    self.kerf_units,
                    &self.catalog,
                    &mut placed_polys,
                    &mut sheet_placements,
                    &mut remaining,
                    &mut self.cache,
                );
            }

            rebuilt_placements.extend(sheet_placements);
        }

        // Did all ejected parts fit into N-1 sheets?!
        if remaining.is_empty() {
            let compacted = self.compact_layout_2d(&rebuilt_placements);
            let (cand_pl, cand_met) = self.evaluate_and_verify(&compacted);
            let (final_pl, final_met) = if cand_met.is_valid() {
                (cand_pl, cand_met)
            } else {
                self.evaluate_and_verify(&rebuilt_placements)
            };

            if final_met.is_valid()
                && final_met
                    .cmp_better(&self.best_metrics, self.analysis.is_stepped)
                    .is_lt()
            {
                self.best_placements = final_pl;
                self.best_metrics = final_met;
                return true;
            }
        }

        // Secondary Ruin & Recreate move: promote ejected sparse-sheet parts to the FRONT of the genome
        // and re-pack cleanly from scratch across sheets so they pack into Sheet 0's prime pockets!
        let ejected_set: HashSet<(usize, u32)> = ejected
            .iter()
            .map(|it| (it.part_idx, it.instance_index))
            .collect();
        let mut promoted_genome: Vec<OrderGene> = Vec::with_capacity(self.current_genome.len());
        for it in &ejected {
            let rot_count = self.catalog[it.part_idx].orientations.len();
            let pref = if rot_count > 1 {
                Some(self.rng.next_usize(rot_count))
            } else {
                None
            };
            promoted_genome.push(OrderGene {
                part_idx: it.part_idx,
                instance_index: it.instance_index,
                preferred_rot_idx: pref,
            });
        }
        for g in &self.current_genome {
            if !ejected_set.contains(&(g.part_idx, g.instance_index)) {
                promoted_genome.push(*g);
            }
        }

        let repacked = self.pack_from_genome(&promoted_genome);
        let compacted = self.compact_layout_2d(&repacked.placements);
        let (cand_pl, cand_met) = self.evaluate_and_verify(&compacted);
        let (final_pl, final_met) = if cand_met.is_valid() {
            (cand_pl, cand_met)
        } else {
            self.evaluate_and_verify(&repacked.placements)
        };

        if final_met.is_valid()
            && final_met
                .cmp_better(&self.best_metrics, self.analysis.is_stepped)
                .is_lt()
        {
            self.best_placements = final_pl;
            self.best_metrics = final_met.clone();
            self.current_genome = promoted_genome;
            self.current_metrics = final_met;
            return true;
        }

        true
    }

    fn reinsert_items_into_sheet(
        &mut self,
        sheet_idx: u32,
        remaining: &mut Vec<HolePackItem>,
        placed_refs: &mut Vec<SheetPlacedRef>,
        placed_polys: &mut Vec<PlacedPolyI>,
        sheet_placements: &mut Vec<NestPlacementV1>,
    ) {
        let mut idx = 0usize;
        while idx < remaining.len() {
            let p_idx = remaining[idx].part_idx;
            let entry = &self.catalog[p_idx];

            // Try complementary pair first when enabled & >=2 of this SKU are in `remaining`
            let second_pos = if self.pair_templates.contains_key(&p_idx) {
                remaining
                    .iter()
                    .enumerate()
                    .skip(idx + 1)
                    .find(|(_, it)| it.part_idx == p_idx)
                    .map(|(pos, _)| pos)
            } else {
                None
            };

            if let (Some(pair_base), Some(pos2)) = (self.pair_templates.get(&p_idx), second_pos) {
                let cluster_rots: &[u16] = match entry.rotation_mode {
                    RotationMode::Free90 | RotationMode::Fine15 => &[0, 90],
                    RotationMode::Grain180 | RotationMode::Fixed0 => &[0],
                };
                let mut best_pair: Option<(i64, i64, ComplementaryPair, (i64, i64, i64))> = None;

                for &cr in cluster_rots {
                    if let Some(cluster) = pair_base.rotated_cluster(cr) {
                        let pair_id = format!("{}__pair", entry.part_id);
                        let cands = generate_nfp_candidates(
                            &self.sheet,
                            placed_refs,
                            &pair_id,
                            cr,
                            &cluster.combined_hull,
                            self.margin_units,
                            self.kerf_units,
                            None,
                            &mut self.cache,
                        );
                        for pt in cands {
                            let cbox = BBoxI::new(
                                pt.x,
                                pt.y,
                                pt.x + cluster.combined_bbox.width(),
                                pt.y + cluster.combined_bbox.height(),
                            );
                            let sc = self.directional_score(pt.x, pt.y, cbox);
                            if let Some((_, _, _, b_sc)) = &best_pair {
                                if sc >= *b_sc {
                                    continue;
                                }
                            }
                            let pa = translate_poly(&cluster.poly_a_in_pair, pt.x, pt.y);
                            let pb = translate_poly(&cluster.poly_b_in_pair, pt.x, pt.y);
                            if can_place_top_level(
                                &pa,
                                &self.sheet,
                                placed_polys,
                                self.margin_units,
                                self.kerf_units,
                            ) && can_place_top_level(
                                &pb,
                                &self.sheet,
                                placed_polys,
                                self.margin_units,
                                self.kerf_units,
                            ) {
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

                    sheet_placements.push(NestPlacementV1 {
                        part_id: entry.part_id.clone(),
                        instance_index: inst1.instance_index,
                        sheet_index: sheet_idx,
                        x_mm: round_mm_3(units_to_mm(ax)),
                        y_mm: round_mm_3(units_to_mm(ay)),
                        rotation_deg: round_mm_3(cluster.rot_a_deg as f64),
                        parent_piece_id: None,
                        locked: None,
                    });
                    sheet_placements.push(NestPlacementV1 {
                        part_id: entry.part_id.clone(),
                        instance_index: inst2.instance_index,
                        sheet_index: sheet_idx,
                        x_mm: round_mm_3(units_to_mm(bx)),
                        y_mm: round_mm_3(units_to_mm(by)),
                        rotation_deg: round_mm_3(cluster.rot_b_deg as f64),
                        parent_piece_id: None,
                        locked: None,
                    });
                    continue;
                }
            }

            // Single-part NFP placement across all allowed orientations
            let mut best_single: Option<(i64, i64, u16, PolyI, PolyI, (i64, i64, i64))> = None;
            let analysis_clone = self.analysis.clone();
            for (rot_deg, rot_poly) in &entry.orientations {
                if let Some((x, y, poly, sc)) = find_best_nfp_position(
                    &self.sheet,
                    placed_refs,
                    placed_polys,
                    &entry.part_id,
                    *rot_deg,
                    rot_poly,
                    self.margin_units,
                    self.kerf_units,
                    None,
                    &mut self.cache,
                    |cx, cy, cb| directional_score_for(&analysis_clone, cx, cy, cb),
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
                sheet_placements.push(NestPlacementV1 {
                    part_id: entry.part_id.clone(),
                    instance_index: item.instance_index,
                    sheet_index: sheet_idx,
                    x_mm: round_mm_3(units_to_mm(x)),
                    y_mm: round_mm_3(units_to_mm(y)),
                    rotation_deg: round_mm_3(rot_deg as f64),
                    parent_piece_id: None,
                    locked: None,
                });
            } else {
                idx += 1;
            }
        }
    }

    // ========================================================================
    // 2D SLIDING GRAVITY COMPACTION (BIASED TOWARD ZONE 1 BASE WALL ON L-SHAPES)
    // ========================================================================

    /// Slides unlocked top-level parts along primary gravity axis (toward Zone 1's base wall
    /// on L-shapes / bottom-left on rectangular sheets) and secondary cross axis using exact
    /// binary search over `can_place_top_level`. Host parts carry their hole-nested children
    /// rigidly so parent-child clearance is strictly preserved.
    pub fn compact_layout_2d(&self, placements: &[NestPlacementV1]) -> Vec<NestPlacementV1> {
        if placements.is_empty() {
            return Vec::new();
        }

        let mut by_sheet: BTreeMap<u32, Vec<NestPlacementV1>> = BTreeMap::new();
        for pl in placements {
            by_sheet.entry(pl.sheet_index).or_default().push(pl.clone());
        }

        // Slide directions: primary gravity toward Zone 1 base wall, then cross wall, then primary again
        let (p_dx, p_dy, s_dx, s_dy): (i64, i64, i64, i64) =
            match (self.analysis.long_axis, self.analysis.pack_from_high_end) {
                (LongAxis::Vertical, false) => (0, -1, -1, 0),
                (LongAxis::Vertical, true) => (0, 1, -1, 0),
                (LongAxis::Horizontal, false) => (-1, 0, 0, -1),
                (LongAxis::Horizontal, true) => (1, 0, 0, -1),
            };
        let slide_dirs = [(p_dx, p_dy), (s_dx, s_dy), (p_dx, p_dy)];

        let mut out_all: Vec<NestPlacementV1> = Vec::with_capacity(placements.len());

        for (_sheet_idx, mut pls) in by_sheet {
            let n = pls.len();
            let mut polys: Vec<PolyI> = Vec::with_capacity(n);
            let mut origins: Vec<(i64, i64)> = Vec::with_capacity(n);
            let mut valid_sheet = true;

            for pl in &pls {
                if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                    let rot = rotate_poly_normalized(&self.catalog[p_idx].base_poly, pl.rotation_deg);
                    let ox = mm_to_units(pl.x_mm);
                    let oy = mm_to_units(pl.y_mm);
                    origins.push((ox, oy));
                    polys.push(translate_poly(&rot, ox, oy));
                } else {
                    valid_sheet = false;
                    break;
                }
            }
            if !valid_sheet {
                out_all.extend(pls);
                continue;
            }

            // Link each hole-nested child placement to its specific enclosing host index on this sheet
            let mut host_children: HashMap<usize, Vec<usize>> = HashMap::new();
            for c_idx in 0..n {
                if let Some(ref parent_id) = pls[c_idx].parent_piece_id {
                    let child_center = crate::kernel::centroid(&polys[c_idx].outer);
                    for h_idx in 0..n {
                        if h_idx != c_idx
                            && pls[h_idx].parent_piece_id.is_none()
                            && &pls[h_idx].part_id == parent_id
                            && !polys[h_idx].holes.is_empty()
                        {
                            let inside_host = polys[h_idx].holes.iter().any(|h| {
                                crate::kernel::classify_point_in_ring(child_center, h)
                                    == crate::kernel::PointLocation::Inside
                            });
                            if inside_host {
                                host_children.entry(h_idx).or_default().push(c_idx);
                                break;
                            }
                        }
                    }
                }
            }

            for &(dir_x, dir_y) in &slide_dirs {
                // Sort unlocked top-level parts closest-to-target-wall first so gaps cascade cleanly
                let mut order: Vec<usize> = (0..n)
                    .filter(|&i| pls[i].locked != Some(true) && pls[i].parent_piece_id.is_none())
                    .collect();

                order.sort_by_key(|&i| {
                    let b = polys[i].bbox;
                    if dir_y < 0 {
                        b.min_y
                    } else if dir_y > 0 {
                        -b.max_y
                    } else if dir_x < 0 {
                        b.min_x
                    } else {
                        -b.max_x
                    }
                });

                for i in order {
                    let b = polys[i].bbox;
                    let max_dist = if dir_x < 0 {
                        (b.min_x - (self.sheet.bbox.min_x + self.margin_units)).max(0)
                    } else if dir_x > 0 {
                        ((self.sheet.bbox.max_x - self.margin_units) - b.max_x).max(0)
                    } else if dir_y < 0 {
                        (b.min_y - (self.sheet.bbox.min_y + self.margin_units)).max(0)
                    } else {
                        ((self.sheet.bbox.max_y - self.margin_units) - b.max_y).max(0)
                    };

                    if max_dist <= 10 {
                        continue;
                    }

                    // Build list of other top-level placed polygons on this sheet
                    let mut others: Vec<PlacedPolyI> = Vec::with_capacity(n);
                    for j in 0..n {
                        if j != i && pls[j].parent_piece_id.is_none() {
                            others.push(PlacedPolyI {
                                part_id: pls[j].part_id.clone(),
                                poly: polys[j].clone(),
                                parent_piece_id: None,
                            });
                        }
                    }

                    // Cap slide distance against any blocking neighbor directly in the slide corridor
                    // so binary search stays monotonic along the contiguous free corridor!
                    let mut corridor_hi = max_dist;
                    for other in &others {
                        let ob = other.poly.bbox;
                        if dir_x != 0 {
                            let y_overlap =
                                ob.max_y + self.kerf_units > b.min_y && ob.min_y < b.max_y + self.kerf_units;
                            if !y_overlap {
                                continue;
                            }
                            if dir_x < 0 && ob.max_x <= b.min_x {
                                // Allow full polygon interlocking past bbox if non-rectangular,
                                // only hard-cap at other's min_x so we never jump completely past other
                                let d_limit = (b.min_x - ob.min_x).max(0);
                                if d_limit < corridor_hi {
                                    corridor_hi = d_limit;
                                }
                            } else if dir_x > 0 && ob.min_x >= b.max_x {
                                let d_limit = (ob.max_x - b.max_x).max(0);
                                if d_limit < corridor_hi {
                                    corridor_hi = d_limit;
                                }
                            }
                        } else {
                            let x_overlap =
                                ob.max_x + self.kerf_units > b.min_x && ob.min_x < b.max_x + self.kerf_units;
                            if !x_overlap {
                                continue;
                            }
                            if dir_y < 0 && ob.max_y <= b.min_y {
                                let d_limit = (b.min_y - ob.min_y).max(0);
                                if d_limit < corridor_hi {
                                    corridor_hi = d_limit;
                                }
                            } else if dir_y > 0 && ob.min_y >= b.max_y {
                                let d_limit = (ob.max_y - b.max_y).max(0);
                                if d_limit < corridor_hi {
                                    corridor_hi = d_limit;
                                }
                            }
                        }
                    }

                    if corridor_hi <= 10 {
                        continue;
                    }

                    // Quick probe: can we slide by at least 10 units (0.01 mm)?
                    let probe = translate_poly(&polys[i], dir_x * 10, dir_y * 10);
                    if !can_place_top_level(
                        &probe,
                        &self.sheet,
                        &others,
                        self.margin_units,
                        self.kerf_units,
                    ) {
                        continue;
                    }

                    let mut lo = 10i64;
                    let mut hi = corridor_hi;
                    let mut best_d = 10i64;

                    while lo <= hi {
                        let mid = lo + (hi - lo) / 2;
                        let cand = translate_poly(&polys[i], dir_x * mid, dir_y * mid);
                        if can_place_top_level(
                            &cand,
                            &self.sheet,
                            &others,
                            self.margin_units,
                            self.kerf_units,
                        ) {
                            best_d = mid;
                            lo = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }

                    if best_d >= 10 {
                        let dx = dir_x * best_d;
                        let dy = dir_y * best_d;
                        polys[i] = translate_poly(&polys[i], dx, dy);
                        origins[i].0 += dx;
                        origins[i].1 += dy;
                        pls[i].x_mm = round_mm_3(units_to_mm(origins[i].0));
                        pls[i].y_mm = round_mm_3(units_to_mm(origins[i].1));

                        // Rigidly carry any hole-nested child placements inside this host
                        if let Some(children) = host_children.get(&i) {
                            for &c_idx in children {
                                polys[c_idx] = translate_poly(&polys[c_idx], dx, dy);
                                origins[c_idx].0 += dx;
                                origins[c_idx].1 += dy;
                                pls[c_idx].x_mm = round_mm_3(units_to_mm(origins[c_idx].0));
                                pls[c_idx].y_mm = round_mm_3(units_to_mm(origins[c_idx].1));
                            }
                        }
                    }
                }
            }

            out_all.extend(pls);
        }

        out_all
    }

    // ========================================================================
    // GENOME BUILDERS, MUTATORS, ORDERED PACKER & INDEPENDENT VERIFIER
    // ========================================================================

    fn build_ordered_genome(
        request: &NestRequestV1,
        catalog: &[NfpPartCatalogEntry],
        locked_keys: &HashSet<(String, u32)>,
        kind: BaselineOrderKind,
    ) -> Vec<OrderGene> {
        let mut items: Vec<OrderGene> = Vec::new();
        for (part_idx, part) in request.parts.iter().enumerate() {
            for inst_idx in 0..part.qty {
                if locked_keys.contains(&(part.id.clone(), inst_idx)) {
                    continue;
                }
                items.push(OrderGene {
                    part_idx,
                    instance_index: inst_idx,
                    preferred_rot_idx: None,
                });
            }
        }

        // Precompute group total area for ShapeGrouped ordering
        let mut group_area: Vec<i128> = vec![0; catalog.len()];
        for g in &items {
            group_area[g.part_idx] += catalog[g.part_idx].base_poly.signed_area2_outer;
        }

        items.sort_by(|a, b| {
            let ea = &catalog[a.part_idx];
            let eb = &catalog[b.part_idx];
            let area_a = ea.base_poly.signed_area2_outer;
            let area_b = eb.base_poly.signed_area2_outer;
            let min_a = ea.base_poly.bbox.width().min(ea.base_poly.bbox.height());
            let min_b = eb.base_poly.bbox.width().min(eb.base_poly.bbox.height());
            let max_a = ea.base_poly.bbox.width().max(ea.base_poly.bbox.height());
            let max_b = eb.base_poly.bbox.width().max(eb.base_poly.bbox.height());

            ea.priority_rank
                .cmp(&eb.priority_rank)
                .then_with(|| match kind {
                    BaselineOrderKind::AreaDesc => area_b.cmp(&area_a),
                    BaselineOrderKind::WidestBulkiestFirst => {
                        min_b.cmp(&min_a).then_with(|| area_b.cmp(&area_a))
                    }
                    BaselineOrderKind::LongestEdgeFirst => {
                        max_b.cmp(&max_a).then_with(|| area_b.cmp(&area_a))
                    }
                    BaselineOrderKind::ShapeGrouped => group_area[b.part_idx]
                        .cmp(&group_area[a.part_idx])
                        .then_with(|| a.part_idx.cmp(&b.part_idx)),
                })
                .then_with(|| a.part_idx.cmp(&b.part_idx))
                .then_with(|| a.instance_index.cmp(&b.instance_index))
        });

        items
    }

    fn mutate_genome(&mut self, base: &[OrderGene]) -> Vec<OrderGene> {
        let mut next = base.to_vec();
        let n = next.len();
        if n == 0 {
            return next;
        }

        let move_type = self.rng.next_usize(4);
        match move_type {
            // 0: Swap two items (respecting priority order softly by preferring same-priority swaps)
            0 if n >= 2 => {
                let i = self.rng.next_usize(n);
                let mut j = self.rng.next_usize(n);
                if i == j {
                    j = (i + 1) % n;
                }
                next.swap(i, j);
            }
            // 1: Relocate a single item to another index
            1 if n >= 2 => {
                let from = self.rng.next_usize(n);
                let to = self.rng.next_usize(n);
                if from != to {
                    let gene = next.remove(from);
                    next.insert(to, gene);
                }
            }
            // 2: Mutate preferred allowed rotation for an item or a whole SKU
            2 => {
                let idx = self.rng.next_usize(n);
                let p_idx = next[idx].part_idx;
                let rot_len = self.catalog[p_idx].orientations.len();
                if rot_len > 1 {
                    let new_pref = if self.rng.next_usize(4) == 0 {
                        None
                    } else {
                        Some(self.rng.next_usize(rot_len))
                    };
                    if self.rng.next_usize(2) == 0 {
                        next[idx].preferred_rot_idx = new_pref;
                    } else {
                        for g in &mut next {
                            if g.part_idx == p_idx {
                                g.preferred_rot_idx = new_pref;
                            }
                        }
                    }
                } else if n >= 2 {
                    let j = (idx + 1) % n;
                    next.swap(idx, j);
                }
            }
            // 3: 2-opt short window reversal
            _ if n >= 3 => {
                let a = self.rng.next_usize(n);
                let span = 2 + self.rng.next_usize((n - a).min(6));
                let b = (a + span).min(n);
                if b > a + 1 {
                    next[a..b].reverse();
                }
            }
            _ => {}
        }

        next
    }

    fn directional_score(&self, x: i64, y: i64, bbox: BBoxI) -> (i64, i64, i64) {
        directional_score_for(&self.analysis, x, y, bbox)
    }

    /// Packs a full multi-sheet layout deterministically following `genome` order & preferred
    /// rotations, using Zone-1-first clamping on stepped sheets, complementary pairs, and Hole-in-Part.
    fn pack_from_genome(&mut self, genome: &[OrderGene]) -> SolverLayout {
        let mut remaining: Vec<OrderGene> = genome.to_vec();
        let mut placements: Vec<NestPlacementV1> =
            Vec::with_capacity(remaining.len() + self.request.locked_placements.len());
        let mut placed_net_area2: i128 = 0;
        let mut sheet_idx: u32 = 0;
        let mut last_sheet_consumed_units: i64 = 0;

        let zone1_opt = if self.analysis.is_stepped {
            Some(self.analysis.zones[0].bounds)
        } else {
            None
        };

        loop {
            let has_locked = self.locked_by_sheet.contains_key(&sheet_idx);
            if remaining.is_empty() && self.max_locked_sheet.map_or(true, |ms| sheet_idx > ms) {
                break;
            }

            let mut placed_polys: Vec<PlacedPolyI> = Vec::new();
            let mut placed_refs: Vec<SheetPlacedRef> = Vec::new();
            let mut placed_on_sheet = 0usize;

            // Seed locked placements on this sheet
            if let Some(locked_list) = self.locked_by_sheet.get(&sheet_idx) {
                for lp in locked_list {
                    if let Some(&p_idx) = self.id_to_idx.get(&lp.part_id) {
                        let rot_deg = (lp.rotation_deg.round().rem_euclid(360.0)) as u16;
                        let rot_norm =
                            rotate_poly_normalized(&self.catalog[p_idx].base_poly, lp.rotation_deg);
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
                        placed_net_area2 += self.catalog[p_idx].base_poly.net_area2;
                        placements.push(lp.clone());
                        placed_on_sheet += 1;
                    }
                }
            }

            // Pass A (Zone 1 clamp on L-shapes) -> Pass B (Full sheet)
            let clamps: [Option<BBoxI>; 2] = if let Some(z1) = zone1_opt {
                [Some(z1), None]
            } else {
                [None, None]
            };
            let pass_count = if zone1_opt.is_some() { 2 } else { 1 };

            for pass_i in 0..pass_count {
                let clamp = clamps[pass_i];
                let mut idx = 0usize;
                while idx < remaining.len() {
                    let gene = remaining[idx];
                    let p_idx = gene.part_idx;
                    let entry = &self.catalog[p_idx];
                    let analysis_clone = self.analysis.clone();

                    // Choose candidate rotations: preferred rotation first (if set), else all allowed
                    let mut best_single: Option<(i64, i64, u16, PolyI, PolyI, (i64, i64, i64))> =
                        None;

                    if let Some(pref_idx) = gene.preferred_rot_idx {
                        if let Some((rot_deg, rot_poly)) = entry.orientations.get(pref_idx) {
                            if let Some((x, y, poly, sc)) = find_best_nfp_position(
                                &self.sheet,
                                &placed_refs,
                                &placed_polys,
                                &entry.part_id,
                                *rot_deg,
                                rot_poly,
                                self.margin_units,
                                self.kerf_units,
                                clamp,
                                &mut self.cache,
                                |cx, cy, cb| directional_score_for(&analysis_clone, cx, cy, cb),
                            ) {
                                best_single =
                                    Some((x, y, *rot_deg, rot_poly.clone(), poly, sc));
                            }
                        }
                    }

                    // Fall back to testing all allowed orientations if preferred didn't fit
                    if best_single.is_none() {
                        for (rot_deg, rot_poly) in &entry.orientations {
                            if let Some((x, y, poly, sc)) = find_best_nfp_position(
                                &self.sheet,
                                &placed_refs,
                                &placed_polys,
                                &entry.part_id,
                                *rot_deg,
                                rot_poly,
                                self.margin_units,
                                self.kerf_units,
                                clamp,
                                &mut self.cache,
                                |cx, cy, cb| directional_score_for(&analysis_clone, cx, cy, cb),
                            ) {
                                let better = match &best_single {
                                    None => true,
                                    Some((_, _, _, _, _, b_sc)) => sc < *b_sc,
                                };
                                if better {
                                    best_single =
                                        Some((x, y, *rot_deg, rot_poly.clone(), poly, sc));
                                }
                            }
                        }
                    }

                    if let Some((x, y, rot_deg, rot_norm, placed_poly, _)) = best_single {
                        remaining.remove(idx);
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
                            instance_index: gene.instance_index,
                            sheet_index: sheet_idx,
                            x_mm: round_mm_3(units_to_mm(x)),
                            y_mm: round_mm_3(units_to_mm(y)),
                            rotation_deg: round_mm_3(rot_deg as f64),
                            parent_piece_id: None,
                            locked: None,
                        });
                        placed_net_area2 += entry.base_poly.net_area2;
                        placed_on_sheet += 1;

                        // Pack into newly placed host's cutouts immediately when holes exist
                        if self.request.enable_hole_nesting && entry.has_holes && !remaining.is_empty()
                        {
                            let mut hole_items: Vec<HolePackItem> = remaining
                                .iter()
                                .map(|g| HolePackItem {
                                    part_idx: g.part_idx,
                                    instance_index: g.instance_index,
                                    priority_rank: self.catalog[g.part_idx].priority_rank,
                                    area2: self.catalog[g.part_idx].base_poly.signed_area2_outer,
                                })
                                .collect();
                            let before_len = placements.len();
                            let nested = pack_parts_into_host_holes(
                                true,
                                sheet_idx,
                                self.kerf_units,
                                &self.catalog,
                                &mut placed_polys,
                                &mut placements,
                                &mut hole_items,
                                &mut self.cache,
                            );
                            if nested > 0 {
                                let still_rem: HashSet<(usize, u32)> = hole_items
                                    .iter()
                                    .map(|h| (h.part_idx, h.instance_index))
                                    .collect();
                                remaining
                                    .retain(|g| still_rem.contains(&(g.part_idx, g.instance_index)));
                                for pl in &placements[before_len..] {
                                    if let Some(&ci) = self.id_to_idx.get(&pl.part_id) {
                                        placed_net_area2 += self.catalog[ci].base_poly.net_area2;
                                    }
                                }
                                placed_on_sheet += nested;
                                idx = 0;
                            }
                        }
                    } else {
                        idx += 1;
                    }
                }
            }

            if placed_on_sheet == 0 && !has_locked {
                break;
            }

            last_sheet_consumed_units = self.compute_sheet_consumed(&placed_polys);
            sheet_idx += 1;
            if sheet_idx > 2000 {
                break;
            }
        }

        let sheets_count = sheet_idx;
        let total_sheet_area2 = self.sheet.signed_area2_outer.max(1) * (sheets_count.max(1) as i128);
        let yield_pct = if sheets_count > 0 {
            round_mm_3(((placed_net_area2 as f64) / (total_sheet_area2 as f64)) * 100.0)
        } else {
            0.0
        };

        SolverLayout {
            placements,
            sheets_count,
            used_length_mm: round_mm_3(units_to_mm(last_sheet_consumed_units)),
            yield_pct,
            unplaced_count: remaining.len() as u32,
            strategy: "optimizer_genome_nfp".to_string(),
        }
    }

    /// Re-indexes sheets contiguously (`0..sheets_count`) and runs the independent
    /// post-placement geometry verifier (`verify_sheet_layout`) across every sheet.
    fn evaluate_and_verify(
        &self,
        raw_placements: &[NestPlacementV1],
    ) -> (Vec<NestPlacementV1>, CandidateMetrics) {
        let mut by_sheet_raw: BTreeMap<u32, Vec<NestPlacementV1>> = BTreeMap::new();
        for pl in raw_placements {
            by_sheet_raw
                .entry(pl.sheet_index)
                .or_default()
                .push(pl.clone());
        }

        // Preserve locked sheet indices if locked placements exist; otherwise compact sheet indices to 0..N
        let preserve_indices = !self.request.locked_placements.is_empty();
        let mut normalized: Vec<NestPlacementV1> = Vec::with_capacity(raw_placements.len());
        let mut by_sheet_polys: BTreeMap<u32, Vec<PlacedPolyI>> = BTreeMap::new();
        let mut total_net_area2: i128 = 0;

        for (seq_idx, (orig_sheet, pls)) in by_sheet_raw.into_iter().enumerate() {
            let target_sheet = if preserve_indices {
                orig_sheet
            } else {
                seq_idx as u32
            };
            for mut pl in pls {
                pl.sheet_index = target_sheet;
                if let Some(&p_idx) = self.id_to_idx.get(&pl.part_id) {
                    let rot = rotate_poly_normalized(&self.catalog[p_idx].base_poly, pl.rotation_deg);
                    let poly = translate_poly(&rot, mm_to_units(pl.x_mm), mm_to_units(pl.y_mm));
                    total_net_area2 += self.catalog[p_idx].base_poly.net_area2;
                    by_sheet_polys
                        .entry(target_sheet)
                        .or_default()
                        .push(PlacedPolyI {
                            part_id: pl.part_id.clone(),
                            poly,
                            parent_piece_id: pl.parent_piece_id.clone(),
                        });
                    normalized.push(pl);
                }
            }
        }

        let sheets_count = by_sheet_polys.len() as u32;
        let unplaced_count = self
            .total_expected_parts
            .saturating_sub(normalized.len()) as u32;

        if by_sheet_polys.is_empty() {
            let empty_ver = verify_sheet_layout(
                &self.sheet,
                &[],
                self.margin_units,
                self.kerf_units,
            );
            return (
                normalized,
                CandidateMetrics {
                    unplaced_count,
                    sheets_count: 0,
                    last_sheet_consumed_units: 0,
                    total_consumed_units: 0,
                    zone1_fill_ppm: 0,
                    largest_offcut_area_mm2: empty_ver
                        .largest_clean_offcut_mm
                        .map_or(0.0, |o| o.width_mm * o.height_mm),
                    yield_pct: 0.0,
                    verification: empty_ver,
                },
            );
        }

        let mut total_overlaps: u32 = 0;
        let mut total_oob: u32 = 0;
        let mut global_min_gap: Option<f64> = None;
        let mut best_offcut: Option<CleanOffcutMm> = None;
        let mut best_offcut_area: f64 = 0.0;
        let mut total_consumed_units: i64 = 0;
        let mut last_sheet_consumed_units: i64 = 0;
        let mut zone1_ratio_sum: f64 = 0.0;

        let zone1_bounds = self.analysis.zones[0].bounds;

        for placed_on_sheet in by_sheet_polys.values() {
            let rep = verify_sheet_layout(
                &self.sheet,
                placed_on_sheet,
                self.margin_units,
                self.kerf_units,
            );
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

            let consumed = self.compute_sheet_consumed(placed_on_sheet);
            total_consumed_units += consumed;
            last_sheet_consumed_units = consumed;
            zone1_ratio_sum += compute_zone1_fill_ratio(zone1_bounds, placed_on_sheet);
        }

        let total_sheet_area2 =
            self.sheet.signed_area2_outer.max(1) * (sheets_count.max(1) as i128);
        let yield_pct =
            round_mm_3(((total_net_area2 as f64) / (total_sheet_area2 as f64)) * 100.0);
        let avg_zone1 = zone1_ratio_sum / (sheets_count.max(1) as f64);

        let verification = NestVerificationV1 {
            overlap_count: total_overlaps,
            out_of_bounds_count: total_oob,
            min_gap_mm: global_min_gap,
            largest_clean_offcut_mm: best_offcut,
        };

        (
            normalized,
            CandidateMetrics {
                unplaced_count,
                sheets_count,
                last_sheet_consumed_units,
                total_consumed_units,
                zone1_fill_ppm: (avg_zone1 * 1_000_000.0).round() as i64,
                largest_offcut_area_mm2: best_offcut_area,
                yield_pct,
                verification,
            },
        )
    }

    fn compute_sheet_consumed(&self, placed_on_sheet: &[PlacedPolyI]) -> i64 {
        let mut max_span: i64 = 0;
        for pp in placed_on_sheet {
            if pp.parent_piece_id.is_some() {
                continue;
            }
            let span = match (self.analysis.long_axis, self.analysis.pack_from_high_end) {
                (LongAxis::Vertical, false) => pp.poly.bbox.max_y - self.sheet.bbox.min_y,
                (LongAxis::Vertical, true) => self.sheet.bbox.max_y - pp.poly.bbox.min_y,
                (LongAxis::Horizontal, false) => pp.poly.bbox.max_x - self.sheet.bbox.min_x,
                (LongAxis::Horizontal, true) => self.sheet.bbox.max_x - pp.poly.bbox.min_x,
            };
            if span > max_span {
                max_span = span;
            }
        }
        max_span.max(0)
    }
}

#[inline]
fn directional_score_for(
    analysis: &SteppedSheetAnalysis,
    x: i64,
    y: i64,
    bbox: BBoxI,
) -> (i64, i64, i64) {
    match (analysis.long_axis, analysis.pack_from_high_end) {
        (LongAxis::Vertical, false) => (bbox.max_y, y, x),
        (LongAxis::Vertical, true) => (-bbox.min_y, -bbox.max_y, x),
        (LongAxis::Horizontal, false) => (bbox.max_x, x, y),
        (LongAxis::Horizontal, true) => (-bbox.min_x, -bbox.max_x, y),
    }
}

// ============================================================================
// UNIT TESTS — STAGE 1/2 OPTIMIZER, LOCKED PARTS, COMPACTION & RUIN & RECREATE
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NestPartInputV1, PartPriority, COORD_SCALE};

    #[test]
    fn stage1_exact_grid_16x490_x40_finishes_optimal_on_1_sheet() {
        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [140.0, 0.0], [140.0, 2450.0], [0.0, 2450.0]],
            margin_mm: 0.0,
            kerf_mm: 0.0,
            seed: 1001,
            time_budget_ms: 2000,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: true,
            parts: vec![NestPartInputV1 {
                id: "strip_16x490".to_string(),
                label: "Strip 16x490".to_string(),
                outer_mm: vec![[0.0, 0.0], [16.0, 0.0], [16.0, 490.0], [0.0, 490.0]],
                holes_mm: Vec::new(),
                qty: 40,
                rotation_mode: RotationMode::Free90,
                priority: PartPriority::Normal,
            }],
            locked_placements: Vec::new(),
        };

        let engine = OptimizerEngine::new(req).expect("valid request");
        assert!(engine.is_done(), "Exact single-sheet optimal grid should finish immediately");
        let resp = engine.build_response();
        assert_eq!(resp.sheets_count, 1);
        assert_eq!(resp.placements.len(), 40);
        assert_eq!(resp.verification.overlap_count, 0);
        assert_eq!(resp.verification.out_of_bounds_count, 0);
    }

    #[test]
    fn stage2_respects_locked_placements_and_completes_time_budget_deterministically() {
        let pinned = NestPlacementV1 {
            part_id: "plate_a".to_string(),
            instance_index: 0,
            sheet_index: 0,
            x_mm: 150.0,
            y_mm: 150.0,
            rotation_deg: 0.0,
            parent_piece_id: None,
            locked: Some(true),
        };

        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0]],
            margin_mm: 5.0,
            kerf_mm: 2.0,
            seed: 2026,
            time_budget_ms: 30,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: false,
            parts: vec![
                NestPartInputV1 {
                    id: "plate_a".to_string(),
                    label: "Plate A".to_string(),
                    outer_mm: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]],
                    holes_mm: Vec::new(),
                    qty: 4,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::High,
                },
                NestPartInputV1 {
                    id: "plate_b".to_string(),
                    label: "Plate B".to_string(),
                    outer_mm: vec![[0.0, 0.0], [120.0, 0.0], [120.0, 60.0], [0.0, 60.0]],
                    holes_mm: Vec::new(),
                    qty: 5,
                    rotation_mode: RotationMode::Free90,
                    priority: PartPriority::Normal,
                },
            ],
            locked_placements: vec![pinned.clone()],
        };

        let mut engine = OptimizerEngine::new(req).expect("valid request");
        let mut fake_ms = 0.0_f64;
        let mut resp = engine.build_response();
        while !resp.done {
            resp = engine.step_for_ms_with_clock(10.0, || {
                fake_ms += 4.0;
                fake_ms
            });
        }

        assert!(resp.done);
        assert!(resp.iterations >= 2);
        assert_eq!(resp.placements.len(), 9);
        assert_eq!(resp.verification.overlap_count, 0);
        assert_eq!(resp.verification.out_of_bounds_count, 0);

        // Confirm locked placement remained frozen at exact (150, 150) on sheet 0
        let found_locked = resp
            .placements
            .iter()
            .find(|p| p.part_id == "plate_a" && p.instance_index == 0)
            .expect("locked placement present");
        assert_eq!(found_locked.sheet_index, 0);
        assert!((found_locked.x_mm - 150.0).abs() < 1e-3);
        assert!((found_locked.y_mm - 150.0).abs() < 1e-3);
        assert_eq!(found_locked.locked, Some(true));
    }

    #[test]
    fn compaction_2d_slides_floating_part_cleanly_to_margin_wall() {
        let req = NestRequestV1 {
            schema_version: SCHEMA_VERSION_V1,
            coord_scale: COORD_SCALE,
            sheet_polygon_mm: vec![[0.0, 0.0], [400.0, 0.0], [400.0, 400.0], [0.0, 400.0]],
            margin_mm: 10.0,
            kerf_mm: 2.0,
            seed: 7,
            time_budget_ms: 0,
            enable_hole_nesting: false,
            enable_pair_clustering: false,
            enable_common_line: false,
            parts: vec![NestPartInputV1 {
                id: "sq".to_string(),
                label: "Square 80x80".to_string(),
                outer_mm: vec![[0.0, 0.0], [80.0, 0.0], [80.0, 80.0], [0.0, 80.0]],
                holes_mm: Vec::new(),
                qty: 1,
                rotation_mode: RotationMode::Fixed0,
                priority: PartPriority::Normal,
            }],
            locked_placements: Vec::new(),
        };

        let engine = OptimizerEngine::new(req).expect("valid");
        let floating = vec![NestPlacementV1 {
            part_id: "sq".to_string(),
            instance_index: 0,
            sheet_index: 0,
            x_mm: 200.0,
            y_mm: 250.0,
            rotation_deg: 0.0,
            parent_piece_id: None,
            locked: None,
        }];
        let compacted = engine.compact_layout_2d(&floating);
        assert_eq!(compacted.len(), 1);
        assert!(
            (compacted[0].x_mm - 10.0).abs() <= 0.05 && (compacted[0].y_mm - 10.0).abs() <= 0.05,
            "Expected floating square to compact to (10, 10), got ({}, {})",
            compacted[0].x_mm,
            compacted[0].y_mm
        );
    }
}
