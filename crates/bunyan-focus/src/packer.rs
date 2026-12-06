//! Multiple-Choice Knapsack Problem (`MCKP`) 4-tier context packer.
//!
//! Each candidate [`FocusFrame`] offers four ordered detail tiers:
//!
//! - `Tier0Micro`: title, status, progress percentage, and ready count.
//! - `Tier1Summary`: `Tier0Micro` + summary + top ready step or active blocker.
//! - `Tier2Plan`: `Tier1Summary` + step checklist + invariant constraints.
//! - `Tier3Deep`: `Tier2Plan` + recent verbatim turn excerpts.
//!
//! Packing selects at most one tier per frame under token budget `B` to maximize
//! ACT-R-weighted utility while enforcing floor guarantees for the active focus
//! top, pinned frames, and suspended stack frames.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::activation::ActivationBreakdown;
use crate::dag::FrameProgress;
use crate::frame::{
    FocusError, FocusFrame, FocusStatus, FocusStep, FrameId, NodeRef, StepId, estimate_tokens,
};

/// Ordered detail granularity offered per [`FocusFrame`] during packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetailTier {
    /// Minimal index breadcrumb (`title`, status, progress %, ready count).
    Tier0Micro = 0,
    /// Summary + immediate next actionable step or blocker.
    Tier1Summary = 1,
    /// Full plan step statuses + invariant constraints.
    Tier2Plan = 2,
    /// Full plan + recent verbatim turns attached to this frame.
    Tier3Deep = 3,
}

impl DetailTier {
    /// All four tiers in ascending cost/detail order.
    pub const ALL: [Self; 4] = [
        Self::Tier0Micro,
        Self::Tier1Summary,
        Self::Tier2Plan,
        Self::Tier3Deep,
    ];

    /// Zero-based index `[0..=3]`.
    pub const fn as_index(self) -> usize {
        self as usize
    }

    /// Parses a canonical tier label (`tier0`, `tier1`, `tier2`, `tier3` or snake names).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "tier0" | "tier0_micro" | "micro" => Some(Self::Tier0Micro),
            "1" | "tier1" | "tier1_summary" | "summary" => Some(Self::Tier1Summary),
            "2" | "tier2" | "tier2_plan" | "plan" => Some(Self::Tier2Plan),
            "3" | "tier3" | "tier3_deep" | "deep" => Some(Self::Tier3Deep),
            _ => None,
        }
    }
}

/// Configuration for the MCKP 4-tier context packer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackerConfig {
    /// Minimum guaranteed tier for the active top-of-stack frame (default `Tier1Summary`).
    pub active_min_tier: DetailTier,
    /// Minimum guaranteed tier for `pinned = true` frames (default `Tier1Summary`).
    pub pinned_min_tier: DetailTier,
    /// Minimum guaranteed tier for suspended frames deeper in the stack (default `Some(Tier0Micro)`).
    pub suspended_stack_min_tier: Option<DetailTier>,
    /// Concave diminishing-returns gain across `[Tier0, Tier1, Tier2, Tier3]`.
    pub tier_gains: [f64; 4],
    /// Utility multiplier applied to the active top-of-stack frame (default `1.5`).
    pub active_utility_multiplier: f64,
    /// Utility multiplier applied to `Completed` frames when included (default `0.35`).
    pub completed_utility_multiplier: f64,
    /// Whether non-pinned `Completed` frames enter the MCKP candidate pool (default `false`).
    pub include_completed: bool,
    /// Maximum DP capacity buckets before scaling granularity (`4096` -> exact 1-token DP up to `4096`).
    pub max_dp_states: usize,
}

impl Default for PackerConfig {
    fn default() -> Self {
        Self {
            active_min_tier: DetailTier::Tier1Summary,
            pinned_min_tier: DetailTier::Tier1Summary,
            suspended_stack_min_tier: Some(DetailTier::Tier0Micro),
            tier_gains: [0.35, 0.70, 0.90, 1.00],
            active_utility_multiplier: 1.5,
            completed_utility_multiplier: 0.35,
            include_completed: false,
            max_dp_states: 4_096,
        }
    }
}

impl PackerConfig {
    /// Validates packer parameters.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidConfig`] when tier gains are invalid or `max_dp_states == 0`.
    pub fn validate(&self) -> Result<(), FocusError> {
        for (idx, g) in self.tier_gains.iter().enumerate() {
            if !g.is_finite() || *g <= 0.0 {
                return Err(FocusError::InvalidConfig(format!(
                    "packer.tier_gains[{idx}] must be finite and > 0.0"
                )));
            }
            if idx > 0 && *g < self.tier_gains[idx - 1] {
                return Err(FocusError::InvalidConfig(
                    "packer.tier_gains must be non-decreasing across tiers".to_owned(),
                ));
            }
        }
        if self.max_dp_states == 0 {
            return Err(FocusError::InvalidConfig(
                "packer.max_dp_states must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// One rendered tier candidate belonging to a [`FocusFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierOption {
    /// Detail tier level.
    pub tier: DetailTier,
    /// Deterministic token estimate for `rendered`.
    pub tokens: usize,
    /// ACT-R-weighted utility if this tier is chosen.
    pub utility: f64,
    /// Pre-rendered prompt block.
    pub rendered: String,
}

/// Chosen tier entry for a frame inside [`PackedContext`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackedFrameSelection {
    /// Selected frame identifier.
    pub frame_id: FrameId,
    /// Selected detail tier.
    pub tier: DetailTier,
    /// Token count of `rendered`.
    pub tokens: usize,
    /// Utility contributed by this selection.
    pub utility: f64,
    /// True when at least a floor tier was reserved by active/pinned/stack policy.
    pub floor_guaranteed: bool,
    /// Rendered context snippet for this frame.
    pub rendered: String,
}

/// Optimal MCKP context packing output under `budget_tokens`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackedContext {
    /// Caller token ceiling `B`.
    pub budget_tokens: usize,
    /// Total tokens consumed across all `selections` (`<= budget_tokens`).
    pub used_tokens: usize,
    /// Total utility achieved across selected frame tiers.
    pub total_utility: f64,
    /// Selected frame tiers ordered by focus role and utility.
    pub selections: Vec<PackedFrameSelection>,
    /// Candidate frames excluded because budget could not accommodate even `Tier0Micro`.
    pub omitted_frames: Vec<FrameId>,
    /// Combined ready-to-inject prompt string assembled from `selections`.
    pub rendered_prompt: String,
}

/// Inputs bundled for [`pack_frames`].
pub(crate) struct PackInput<'a> {
    pub frames: &'a BTreeMap<FrameId, FocusFrame>,
    pub steps: &'a BTreeMap<StepId, FocusStep>,
    pub stack: &'a [FrameId],
    pub activations: &'a BTreeMap<FrameId, ActivationBreakdown>,
    pub progress: &'a BTreeMap<FrameId, FrameProgress>,
    pub blocked_steps: &'a BTreeMap<StepId, Vec<NodeRef>>,
    pub ready_steps: &'a [StepId],
    pub cfg: &'a PackerConfig,
}

struct FrameCandidate {
    frame_id: FrameId,
    role_rank: u8,
    stack_recency: usize,
    base_salience: f64,
    desired_floor: Option<DetailTier>,
    tiers: [TierOption; 4],
}

/// Solves 4-tier floor-constrained MCKP over active/suspended focus frames.
pub(crate) fn pack_frames(input: &PackInput<'_>, budget_tokens: usize) -> PackedContext {
    let candidates = collect_candidates(input);
    if budget_tokens == 0 || candidates.is_empty() {
        return PackedContext {
            budget_tokens,
            used_tokens: 0,
            total_utility: 0.0,
            selections: Vec::new(),
            omitted_frames: candidates.into_iter().map(|c| c.frame_id).collect(),
            rendered_prompt: String::new(),
        };
    }

    let (assigned_floors, floor_used) = reserve_floors(&candidates, budget_tokens);
    let b_rem = budget_tokens.saturating_sub(floor_used);
    let chosen = solve_residual_mckp(
        &candidates,
        &assigned_floors,
        b_rem,
        input.cfg.max_dp_states,
    );
    assemble_packed_context(candidates, &assigned_floors, &chosen, budget_tokens)
}

fn collect_candidates(input: &PackInput<'_>) -> Vec<FrameCandidate> {
    let top_id = input.stack.last();
    let stack_set: BTreeSet<&FrameId> = input.stack.iter().collect();
    let stack_recency: BTreeMap<&FrameId, usize> = input
        .stack
        .iter()
        .enumerate()
        .map(|(idx, fid)| (fid, idx))
        .collect();

    let mut steps_by_frame: BTreeMap<&FrameId, Vec<&FocusStep>> = BTreeMap::new();
    for step in input.steps.values() {
        steps_by_frame.entry(&step.frame_id).or_default().push(step);
    }
    for list in steps_by_frame.values_mut() {
        list.sort_by(|a, b| a.id.cmp(&b.id));
    }

    let mut candidates = Vec::new();
    for frame in input.frames.values() {
        if frame.status == FocusStatus::Archived {
            continue;
        }
        if frame.status == FocusStatus::Completed && !input.cfg.include_completed && !frame.pinned {
            continue;
        }

        let is_top = top_id == Some(&frame.id);
        let on_stack = stack_set.contains(&frame.id);
        let role_rank = if is_top {
            0
        } else if frame.pinned {
            1
        } else if on_stack {
            2
        } else {
            3
        };
        let desired_floor = if is_top {
            Some(input.cfg.active_min_tier)
        } else if frame.pinned {
            Some(input.cfg.pinned_min_tier)
        } else if on_stack {
            input.cfg.suspended_stack_min_tier
        } else {
            None
        };

        let act_norm = input
            .activations
            .get(&frame.id)
            .map_or(0.5, |a| a.normalized);
        let mult = if is_top {
            input.cfg.active_utility_multiplier
        } else if frame.status == FocusStatus::Completed {
            input.cfg.completed_utility_multiplier
        } else {
            1.0
        };
        let base_salience = (0.5 + act_norm) * frame.priority.max(0.05) * mult;

        let fsteps = steps_by_frame.get(&frame.id).map_or(&[][..], Vec::as_slice);
        let fprog = input.progress.get(&frame.id);
        let tiers = build_tiers_for_frame(
            frame,
            fsteps,
            fprog,
            input.ready_steps,
            input.blocked_steps,
            base_salience,
            &input.cfg.tier_gains,
        );

        candidates.push(FrameCandidate {
            frame_id: frame.id.clone(),
            role_rank,
            stack_recency: stack_recency.get(&frame.id).copied().unwrap_or(0),
            base_salience,
            desired_floor,
            tiers,
        });
    }
    candidates
}

fn reserve_floors(
    candidates: &[FrameCandidate],
    budget_tokens: usize,
) -> (Vec<Option<DetailTier>>, usize) {
    let mut floor_order: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| c.desired_floor.map(|_| idx))
        .collect();
    floor_order.sort_by(|&a, &b| {
        let ca = &candidates[a];
        let cb = &candidates[b];
        ca.role_rank
            .cmp(&cb.role_rank)
            .then_with(|| cb.stack_recency.cmp(&ca.stack_recency))
            .then_with(|| {
                cb.base_salience
                    .partial_cmp(&ca.base_salience)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| ca.frame_id.cmp(&cb.frame_id))
    });

    let mut assigned_floors: Vec<Option<DetailTier>> = vec![None; candidates.len()];
    let mut floor_used = 0_usize;
    for idx in floor_order {
        let Some(target_floor) = candidates[idx].desired_floor else {
            continue;
        };
        let remaining = budget_tokens.saturating_sub(floor_used);
        for tier_idx in (0..=target_floor.as_index()).rev() {
            let cost = candidates[idx].tiers[tier_idx].tokens;
            if cost <= remaining {
                assigned_floors[idx] = Some(DetailTier::ALL[tier_idx]);
                floor_used += cost;
                break;
            }
        }
    }
    (assigned_floors, floor_used)
}

fn solve_residual_mckp(
    candidates: &[FrameCandidate],
    assigned_floors: &[Option<DetailTier>],
    b_rem: usize,
    max_dp_states: usize,
) -> Vec<Option<usize>> {
    let granularity = b_rem.div_ceil(max_dp_states.max(1)).max(1);
    let cap = b_rem / granularity;
    let n = candidates.len();

    let mut dp = vec![f64::NEG_INFINITY; cap + 1];
    dp[0] = 0.0;
    let mut choices: Vec<Vec<Option<usize>>> = vec![vec![None; cap + 1]; n];

    for (i, cand) in candidates.iter().enumerate() {
        let floor_opt = assigned_floors[i];
        let base_cost = floor_opt.map_or(0, |t| cand.tiers[t.as_index()].tokens);
        let base_util = floor_opt.map_or(0.0, |t| cand.tiers[t.as_index()].utility);

        let mut next_dp = dp.clone();
        for (b, prev_u) in dp.iter().enumerate() {
            if prev_u.is_finite() {
                next_dp[b] = *prev_u;
                choices[i][b] = floor_opt.map(DetailTier::as_index);
            }
        }

        let start_tier = floor_opt.map_or(0, |t| t.as_index() + 1);
        for (t_idx, tier_opt) in cand.tiers.iter().enumerate().skip(start_tier) {
            let delta_cost = tier_opt.tokens.saturating_sub(base_cost);
            let delta_util = tier_opt.utility - base_util;
            let w = delta_cost.div_ceil(granularity);
            if w > cap {
                continue;
            }
            for b in w..=cap {
                let prev = dp[b - w];
                if !prev.is_finite() {
                    continue;
                }
                let candidate_u = prev + delta_util;
                if candidate_u > next_dp[b] + 1e-12 {
                    next_dp[b] = candidate_u;
                    choices[i][b] = Some(t_idx);
                }
            }
        }
        dp = next_dp;
    }

    let mut best_b = 0_usize;
    let mut best_u = dp[0];
    for (b, &u) in dp.iter().enumerate() {
        if u > best_u + 1e-12 {
            best_u = u;
            best_b = b;
        }
    }

    let mut chosen: Vec<Option<usize>> = vec![None; n];
    let mut cur_b = best_b;
    for i in (0..n).rev() {
        let pick = choices[i][cur_b];
        chosen[i] = pick;
        let floor_opt = assigned_floors[i];
        let base_cost = floor_opt.map_or(0, |t| candidates[i].tiers[t.as_index()].tokens);
        if let Some(t_idx) = pick {
            let delta_cost = candidates[i].tiers[t_idx].tokens.saturating_sub(base_cost);
            let w = delta_cost.div_ceil(granularity);
            cur_b = cur_b.saturating_sub(w);
        }
    }
    chosen
}

fn assemble_packed_context(
    candidates: Vec<FrameCandidate>,
    assigned_floors: &[Option<DetailTier>],
    chosen: &[Option<usize>],
    budget_tokens: usize,
) -> PackedContext {
    let mut selections: Vec<(u8, PackedFrameSelection)> = Vec::new();
    let mut omitted_frames = Vec::new();
    let mut used_tokens = 0_usize;
    let mut total_utility = 0.0_f64;

    for (i, cand) in candidates.into_iter().enumerate() {
        if let Some(t_idx) = chosen[i] {
            let opt = &cand.tiers[t_idx];
            used_tokens += opt.tokens;
            total_utility += opt.utility;
            selections.push((
                cand.role_rank,
                PackedFrameSelection {
                    frame_id: cand.frame_id,
                    tier: opt.tier,
                    tokens: opt.tokens,
                    utility: opt.utility,
                    floor_guaranteed: assigned_floors[i].is_some(),
                    rendered: opt.rendered.clone(),
                },
            ));
        } else {
            omitted_frames.push(cand.frame_id);
        }
    }

    selections.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| {
                b.1.utility
                    .partial_cmp(&a.1.utility)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.1.frame_id.cmp(&b.1.frame_id))
    });

    let ordered_selections: Vec<PackedFrameSelection> =
        selections.into_iter().map(|(_, s)| s).collect();
    let rendered_prompt = ordered_selections
        .iter()
        .map(|s| s.rendered.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    PackedContext {
        budget_tokens,
        used_tokens,
        total_utility,
        selections: ordered_selections,
        omitted_frames,
        rendered_prompt,
    }
}

fn build_tiers_for_frame(
    frame: &FocusFrame,
    steps: &[&FocusStep],
    progress: Option<&FrameProgress>,
    ready_order: &[StepId],
    blocked: &BTreeMap<StepId, Vec<NodeRef>>,
    base_salience: f64,
    tier_gains: &[f64; 4],
) -> [TierOption; 4] {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pct = progress.map_or(0, |p| (p.progress * 100.0).round() as usize);
    let ready_n = progress.map_or(0, |p| p.ready_step_count);

    let t0_text = format!(
        "[{}] {} ({}, {}%, ready={})",
        frame.id, frame.title, frame.status, pct, ready_n
    );

    let next_hint = pick_next_step_line(frame, steps, ready_order, blocked);
    let t1_text = if frame.summary.trim().is_empty() {
        format!("{t0_text}\n  Next: {next_hint}")
    } else {
        format!(
            "{t0_text}\n  Summary: {}\n  Next: {next_hint}",
            frame.summary.trim()
        )
    };

    let plan_lines = if steps.is_empty() {
        "  Steps: none".to_owned()
    } else {
        let joined = steps
            .iter()
            .map(|s| format!("[{}] {}", s.status, s.title))
            .collect::<Vec<_>>()
            .join("; ");
        format!("  Steps: {joined}")
    };
    let constraint_line = if frame.constraints.is_empty() {
        String::new()
    } else {
        format!("\n  Constraints: {}", frame.constraints.join("; "))
    };
    let t2_text = format!("{t1_text}\n{plan_lines}{constraint_line}");

    let turns_line = if frame.recent_turns.is_empty() {
        "  Recent turns: none".to_owned()
    } else {
        let start = frame.recent_turns.len().saturating_sub(3);
        let joined = frame.recent_turns[start..]
            .iter()
            .map(|t| format!("{}: {}", t.id, t.text))
            .collect::<Vec<_>>()
            .join(" | ");
        format!("  Recent turns: {joined}")
    };
    let t3_text = format!("{t2_text}\n{turns_line}");

    let texts = [t0_text, t1_text, t2_text, t3_text];
    let mut prev_tokens = 0_usize;

    let mut out: Vec<TierOption> = Vec::with_capacity(4);
    for (idx, text) in texts.into_iter().enumerate() {
        let tok = estimate_tokens(&text).max(prev_tokens);
        prev_tokens = tok;
        out.push(TierOption {
            tier: DetailTier::ALL[idx],
            tokens: tok,
            utility: base_salience * tier_gains[idx],
            rendered: text,
        });
    }

    out.try_into().expect("exactly 4 tiers")
}

fn pick_next_step_line(
    frame: &FocusFrame,
    steps: &[&FocusStep],
    ready_order: &[StepId],
    blocked: &BTreeMap<StepId, Vec<NodeRef>>,
) -> String {
    for sid in ready_order {
        if let Some(step) = steps.iter().find(|s| &s.id == sid) {
            return format!("{} ({})", step.title, step.id);
        }
    }
    for step in steps {
        if let Some(blockers) = blocked.get(&step.id) {
            let names = blockers
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            return format!("{} blocked by [{names}]", step.title);
        }
    }
    if frame.status == FocusStatus::Completed {
        "completed".to_owned()
    } else {
        "no pending steps".to_owned()
    }
}
