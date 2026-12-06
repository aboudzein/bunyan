//! Grosz & Sidner Discourse Focus Stack + Sticky-CRP 3-Way Turn Router.
//!
//! Combines:
//! 1. **Grosz & Sidner (1986) Focus Stack:** `push`, `pop`, `suspend`, and
//!    `resume` transitions preserving interrupted threads underneath urgent ones.
//! 2. **Sticky Chinese Restaurant Process (`Sticky-CRP`):** adds stickiness
//!    `kappa` to the active focus top and `stack_return_bonus` to suspended stack
//!    frames to stop single-turn topic thrashing while still permitting genuine
//!    switches when evidence is strong.
//! 3. **Calibrated 3-Way Gate (`Attach | CreateCandidate | Abstain`):**
//!    prevents silent misrouting under margin ambiguity and prevents single-turn
//!    tangents from polluting the focus stack via a [`CandidateFrame`] promotion gate.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::frame::{
    CandidateFrame, CandidateId, FocusError, FocusFrame, FocusStatus, FrameId, ScopeId, Timestamp,
    TurnId, TurnRecord, extract_title_keywords,
};
use crate::ports::{
    CandidateSignal, CandidateSignalExtractor, FrameTurnScore, TurnScorer, cosine_similarity,
};

/// Configuration for the Grosz & Sidner focus stack and Sticky-CRP 3-way router.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterConfig {
    /// Stickiness prior `kappa` favoring the current top-of-stack frame (default `2.0`).
    pub stickiness_kappa: f64,
    /// Additional prior mass for suspended frames currently on the focus stack (default `0.5`).
    pub stack_return_bonus: f64,
    /// CRP concentration parameter `alpha` governing new-topic prior (default `1.5`).
    pub concentration_alpha: f64,
    /// Multiplier applied to `alpha` when an explicit switch cue appears (default `2.0`).
    pub switch_cue_alpha_mult: f64,
    /// Softmax likelihood sharpness `lambda` scaling affinity differences (default `8.0`).
    pub likelihood_sharpness: f64,
    /// Baseline affinity `s0` assigned to the hypothetical new-topic cluster (default `0.36`).
    pub novelty_baseline: f64,
    /// Likelihood multiplier penalizing `Completed` frames against reopening (default `0.25`).
    pub completed_frame_penalty: f64,
    /// Top-`M` affinity frames evaluated alongside active stack top so `P(new)` stays
    /// invariant as workspace frame counts grow (default `5`).
    pub shortlist_size: usize,
    /// Minimum posterior probability required to auto-attach to an existing frame (default `0.58`).
    pub attach_threshold: f64,
    /// Minimum new-topic posterior probability required to create/reinforce a candidate (default `0.52`).
    pub new_topic_threshold: f64,
    /// Minimum posterior lead (`best_p - second_p`) required for auto-attach (default `0.15`).
    pub min_margin: f64,
    /// Reinforcements required before a [`CandidateFrame`] promotes to a full [`FocusFrame`] (default `2`).
    pub promotion_threshold: usize,
    /// Minimum keyword Jaccard / embedding cosine similarity to reinforce an existing candidate (default `0.28`).
    pub candidate_match_threshold: f64,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            stickiness_kappa: 2.5,
            stack_return_bonus: 0.5,
            concentration_alpha: 1.5,
            switch_cue_alpha_mult: 2.0,
            likelihood_sharpness: 8.0,
            novelty_baseline: 0.36,
            completed_frame_penalty: 0.25,
            shortlist_size: 5,
            attach_threshold: 0.58,
            new_topic_threshold: 0.52,
            min_margin: 0.15,
            promotion_threshold: 2,
            candidate_match_threshold: 0.28,
        }
    }
}

impl RouterConfig {
    /// Validates router thresholds and Sticky-CRP hyperparameters.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidConfig`] when any threshold or parameter is invalid.
    pub fn validate(&self) -> Result<(), FocusError> {
        if !self.stickiness_kappa.is_finite() || self.stickiness_kappa < 0.0 {
            return Err(FocusError::InvalidConfig(
                "router.stickiness_kappa must be >= 0.0".to_owned(),
            ));
        }
        if !self.concentration_alpha.is_finite() || self.concentration_alpha <= 0.0 {
            return Err(FocusError::InvalidConfig(
                "router.concentration_alpha must be > 0.0".to_owned(),
            ));
        }
        if !self.likelihood_sharpness.is_finite() || self.likelihood_sharpness <= 0.0 {
            return Err(FocusError::InvalidConfig(
                "router.likelihood_sharpness must be > 0.0".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.attach_threshold)
            || !(0.0..=1.0).contains(&self.new_topic_threshold)
            || !(0.0..=1.0).contains(&self.min_margin)
        {
            return Err(FocusError::InvalidConfig(
                "router thresholds must lie in [0.0, 1.0]".to_owned(),
            ));
        }
        if self.shortlist_size == 0 {
            return Err(FocusError::InvalidConfig(
                "router.shortlist_size must be >= 1".to_owned(),
            ));
        }
        if self.promotion_threshold == 0 {
            return Err(FocusError::InvalidConfig(
                "router.promotion_threshold must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Top competing frame surfaced when the 3-way router chooses [`RouteDecision::Abstain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbstainCandidate {
    /// Candidate frame identifier.
    pub frame_id: FrameId,
    /// Sticky-CRP posterior probability for this candidate.
    pub posterior: f64,
    /// Raw scorer affinity in `[0.0, 1.0]`.
    pub affinity: f64,
}

/// Outcome of the Sticky-CRP 3-way routing gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RouteDecision {
    /// Turn matched an existing frame decisively (`posterior >= attach_threshold` and clear margin).
    Attach {
        /// Target frame receiving this turn.
        frame_id: FrameId,
        /// Posterior probability of `frame_id`.
        posterior: f64,
        /// True when attaching shifted the active focus stack top to `frame_id`.
        switched_focus: bool,
    },
    /// Turn introduced or reinforced a provisional off-topic [`CandidateFrame`].
    CreateCandidate {
        /// Provisional candidate identifier.
        candidate_id: CandidateId,
        /// Posterior mass assigned to the new-topic cluster.
        posterior_new: f64,
        /// Cumulative reinforcement turns (`1` when newly created).
        reinforcements: usize,
        /// Populated when `reinforcements >= promotion_threshold` promotes it to a full [`FocusFrame`].
        promoted_frame_id: Option<FrameId>,
    },
    /// Turn fell inside the ambiguity zone; caller/user should disambiguate before mutating focus.
    Abstain {
        /// Ranked competing existing frames.
        candidates: Vec<AbstainCandidate>,
        /// New-topic posterior probability.
        posterior_new: f64,
        /// Concise diagnostic explanation.
        reason: String,
    },
}

/// Full telemetry receipt emitted for every routed turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteReceipt {
    /// Routed turn identifier.
    pub turn_id: TurnId,
    /// Gate decision (`Attach`, `CreateCandidate`, or `Abstain`).
    pub decision: RouteDecision,
    /// Normalized posterior distribution over shortlisted existing frames.
    pub frame_posteriors: BTreeMap<FrameId, f64>,
    /// Normalized posterior probability of spawning a new topic.
    pub posterior_new: f64,
    /// Raw scorer outputs across eligible frames.
    pub scores: Vec<FrameTurnScore>,
    /// Extracted candidate signals (`suggested_title`, cues, keywords).
    pub signal: CandidateSignal,
    /// Focus stack state immediately after applying this decision.
    pub stack_after: Vec<FrameId>,
}

/// Pushes `frame_id` onto the top of the focus stack, suspending the previous top.
///
/// If `frame_id` already exists deeper in the stack it is promoted cleanly to the top
/// without creating duplicate stack entries.
///
/// # Errors
/// Returns [`FocusError::FrameNotFound`] if `frame_id` is unknown or
/// [`FocusError::InvalidInput`] if `frame_id` is archived.
pub fn push_focus(
    frames: &mut BTreeMap<FrameId, FocusFrame>,
    stack: &mut Vec<FrameId>,
    frame_id: &FrameId,
    now: Timestamp,
) -> Result<Option<FrameId>, FocusError> {
    if !frames.contains_key(frame_id) {
        return Err(FocusError::FrameNotFound(frame_id.clone()));
    }
    if frames[frame_id].status == FocusStatus::Archived {
        return Err(FocusError::InvalidInput(format!(
            "cannot push archived frame {frame_id}"
        )));
    }

    let previous_top = stack.last().cloned();
    if previous_top.as_ref() == Some(frame_id) {
        if let Some(frame) = frames.get_mut(frame_id) {
            frame.status = FocusStatus::Active;
            frame.updated_at = now;
        }
        return Ok(None);
    }

    if let Some(prev_id) = &previous_top
        && let Some(prev) = frames.get_mut(prev_id)
        && prev.status == FocusStatus::Active
    {
        prev.status = FocusStatus::Suspended;
        prev.updated_at = now;
    }

    stack.retain(|id| id != frame_id);
    stack.push(frame_id.clone());
    if let Some(frame) = frames.get_mut(frame_id) {
        frame.status = FocusStatus::Active;
        frame.updated_at = now;
    }
    Ok(previous_top)
}

/// Pops the top frame off the focus stack, assigning `target_status` (`Completed`,
/// `Suspended`, or `Archived`), and automatically resumes the underlying top frame.
///
/// # Errors
/// Returns [`FocusError::InvalidInput`] if the focus stack is empty or `target_status`
/// is [`FocusStatus::Active`].
pub fn pop_focus(
    frames: &mut BTreeMap<FrameId, FocusFrame>,
    stack: &mut Vec<FrameId>,
    target_status: FocusStatus,
    now: Timestamp,
) -> Result<(FrameId, Option<FrameId>), FocusError> {
    if target_status == FocusStatus::Active {
        return Err(FocusError::InvalidInput(
            "popped frame cannot keep Active status".to_owned(),
        ));
    }
    let popped_id = stack.pop().ok_or_else(|| {
        FocusError::InvalidInput("cannot pop from an empty focus stack".to_owned())
    })?;
    if let Some(popped) = frames.get_mut(&popped_id) {
        popped.status = target_status;
        popped.updated_at = now;
    }

    let mut resumed_id = None;
    while let Some(next_id) = stack.last().cloned() {
        if let Some(next_frame) = frames.get_mut(&next_id)
            && next_frame.status != FocusStatus::Archived
            && next_frame.status != FocusStatus::Completed
        {
            next_frame.status = FocusStatus::Active;
            next_frame.updated_at = now;
            resumed_id = Some(next_id);
            break;
        }
        stack.pop();
    }

    Ok((popped_id, resumed_id))
}

/// Suspends `frame_id`; if it was active at the top of the stack, pops it and
/// resumes the underlying frame.
///
/// # Errors
/// Returns [`FocusError::FrameNotFound`] or [`FocusError::InvalidInput`] if archived.
pub fn suspend_frame(
    frames: &mut BTreeMap<FrameId, FocusFrame>,
    stack: &mut Vec<FrameId>,
    frame_id: &FrameId,
    now: Timestamp,
) -> Result<Option<FrameId>, FocusError> {
    let status = frames
        .get(frame_id)
        .map(|f| f.status)
        .ok_or_else(|| FocusError::FrameNotFound(frame_id.clone()))?;
    if status == FocusStatus::Archived {
        return Err(FocusError::InvalidInput(format!(
            "cannot suspend archived frame {frame_id}"
        )));
    }
    if stack.last() == Some(frame_id) {
        let (_, resumed) = pop_focus(frames, stack, FocusStatus::Suspended, now)?;
        return Ok(resumed);
    }
    if let Some(frame) = frames.get_mut(frame_id) {
        frame.status = FocusStatus::Suspended;
        frame.updated_at = now;
    }
    Ok(None)
}

/// Resumes `frame_id` by promoting it to the top of the focus stack.
///
/// # Errors
/// Returns [`FocusError::FrameNotFound`] or [`FocusError::InvalidInput`] if archived.
pub fn resume_frame(
    frames: &mut BTreeMap<FrameId, FocusFrame>,
    stack: &mut Vec<FrameId>,
    frame_id: &FrameId,
    now: Timestamp,
) -> Result<Option<FrameId>, FocusError> {
    push_focus(frames, stack, frame_id, now)
}

pub(crate) struct RoutingContext<'a> {
    pub scope: &'a ScopeId,
    pub cfg: &'a RouterConfig,
    pub frames: &'a BTreeMap<FrameId, FocusFrame>,
    pub stack: &'a [FrameId],
    pub candidates: &'a BTreeMap<CandidateId, CandidateFrame>,
    pub turn_seq: u64,
}

#[derive(Debug, Clone)]
pub(crate) enum GateAction {
    Attach {
        frame_id: FrameId,
        posterior: f64,
    },
    ReinforceCandidate {
        candidate_id: CandidateId,
        posterior_new: f64,
        will_promote: bool,
    },
    SpawnCandidate {
        candidate_id: CandidateId,
        posterior_new: f64,
        will_promote: bool,
    },
    Abstain {
        candidates: Vec<AbstainCandidate>,
        posterior_new: f64,
        reason: String,
    },
}

pub(crate) struct PosteriorResult {
    pub frame_posteriors: BTreeMap<FrameId, f64>,
    pub posterior_new: f64,
    pub scores: Vec<FrameTurnScore>,
    pub signal: CandidateSignal,
    pub action: GateAction,
}

pub(crate) fn evaluate_turn_routing(
    ctx: &RoutingContext<'_>,
    turn: &TurnRecord,
    scorer: &dyn TurnScorer,
    extractor: &dyn CandidateSignalExtractor,
) -> PosteriorResult {
    let signal = extractor.extract(turn);
    let eligible_frames: Vec<&FocusFrame> = ctx
        .frames
        .values()
        .filter(|f| f.status != FocusStatus::Archived)
        .collect();

    let turn_scores = scorer.score_turn(turn, &eligible_frames, turn.timestamp);
    let shortlist = build_shortlist(&eligible_frames, &turn_scores, ctx.stack, ctx.cfg);
    let new_hint = scorer.new_topic_hint(turn, &eligible_frames);

    let ComputedPosteriors {
        frame_posteriors,
        ranked_posteriors,
        posterior_new,
    } = compute_posteriors(ctx, &shortlist, &signal, new_hint);

    let action = apply_three_way_gate(
        ctx,
        turn,
        &signal,
        &ranked_posteriors,
        posterior_new,
        shortlist.is_empty(),
        new_hint.is_some(),
    );

    PosteriorResult {
        frame_posteriors,
        posterior_new,
        scores: turn_scores,
        signal,
        action,
    }
}

struct ComputedPosteriors {
    frame_posteriors: BTreeMap<FrameId, f64>,
    ranked_posteriors: Vec<(FrameId, f64, f64)>,
    posterior_new: f64,
}

fn build_shortlist<'a>(
    eligible_frames: &[&'a FocusFrame],
    turn_scores: &[FrameTurnScore],
    stack: &[FrameId],
    cfg: &RouterConfig,
) -> Vec<(&'a FocusFrame, f64)> {
    let score_map: BTreeMap<FrameId, &FrameTurnScore> = turn_scores
        .iter()
        .map(|s| (s.frame_id.clone(), s))
        .collect();
    let current_top = stack.last();

    let mut ranked: Vec<(&FocusFrame, f64)> = eligible_frames
        .iter()
        .filter_map(|&f| {
            let aff = score_map.get(&f.id).map_or(0.0, |s| s.affinity);
            if f.status == FocusStatus::Completed && aff < 0.45 {
                None
            } else {
                Some((f, aff))
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.id.cmp(&b.0.id))
    });

    let mut shortlist = Vec::new();
    let mut seen: BTreeSet<FrameId> = BTreeSet::new();
    if let Some(top_id) = current_top
        && let Some((f, aff)) = ranked.iter().find(|(f, _)| &f.id == top_id)
    {
        shortlist.push((*f, *aff));
        seen.insert(f.id.clone());
    }
    for (f, aff) in ranked {
        if shortlist.len() >= cfg.shortlist_size + usize::from(current_top.is_some()) {
            break;
        }
        if seen.insert(f.id.clone()) {
            shortlist.push((f, aff));
        }
    }
    shortlist
}

fn compute_posteriors(
    ctx: &RoutingContext<'_>,
    shortlist: &[(&FocusFrame, f64)],
    signal: &CandidateSignal,
    new_hint: Option<f64>,
) -> ComputedPosteriors {
    let current_top = ctx.stack.last();
    let stack_set: BTreeSet<&FrameId> = ctx.stack.iter().collect();
    let max_affinity = shortlist.iter().map(|(_, a)| *a).fold(0.0_f64, f64::max);

    let mut unnorm: Vec<(FrameId, f64, f64)> = Vec::with_capacity(shortlist.len());
    for &(frame, aff) in shortlist {
        #[expect(clippy::cast_precision_loss)]
        let turn_count = frame.recent_turns.len() as f64;
        let mass = 1.0 + (1.0 + turn_count).ln();
        let stickiness = if current_top == Some(&frame.id) {
            ctx.cfg.stickiness_kappa
        } else if stack_set.contains(&frame.id) {
            ctx.cfg.stack_return_bonus
        } else {
            0.0
        };
        let prior = (mass + stickiness).max(1e-6);
        let completed_mult = if frame.status == FocusStatus::Completed {
            ctx.cfg.completed_frame_penalty
        } else {
            1.0
        };
        let likelihood = (ctx.cfg.likelihood_sharpness * aff).exp() * completed_mult;
        unnorm.push((frame.id.clone(), prior * likelihood, aff));
    }

    let mut alpha = ctx.cfg.concentration_alpha;
    if signal.explicit_switch_cue {
        alpha *= ctx.cfg.switch_cue_alpha_mult;
    }
    let vague_low_signal = signal.content_token_count < 2
        && !signal.explicit_switch_cue
        && !shortlist.is_empty()
        && max_affinity < 0.15
        && new_hint.is_none();
    if vague_low_signal {
        alpha *= 0.25;
    }

    let s0 = match new_hint {
        Some(hint) => (0.35 * ctx.cfg.novelty_baseline + 0.65 * hint).clamp(0.05, 0.95),
        None => ctx.cfg.novelty_baseline.clamp(0.05, 0.95),
    };
    let unnorm_new = alpha * (ctx.cfg.likelihood_sharpness * s0).exp();

    let denom = (unnorm.iter().map(|(_, u, _)| *u).sum::<f64>() + unnorm_new).max(1e-12);
    let mut frame_posteriors = BTreeMap::new();
    let mut ranked_posteriors = Vec::with_capacity(unnorm.len());
    for (fid, u, aff) in unnorm {
        let p = (u / denom).clamp(0.0, 1.0);
        frame_posteriors.insert(fid.clone(), p);
        ranked_posteriors.push((fid, p, aff));
    }
    ranked_posteriors.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let posterior_new = (unnorm_new / denom).clamp(0.0, 1.0);
    ComputedPosteriors {
        frame_posteriors,
        ranked_posteriors,
        posterior_new,
    }
}

fn apply_three_way_gate(
    ctx: &RoutingContext<'_>,
    turn: &TurnRecord,
    signal: &CandidateSignal,
    ranked: &[(FrameId, f64, f64)],
    posterior_new: f64,
    no_active_frames: bool,
    has_classifier_hint: bool,
) -> GateAction {
    let high_overlap_tie = ranked.len() >= 2
        && ranked[0].2 >= 0.48
        && ranked[1].2 >= 0.48
        && (ranked[0].2 - ranked[1].2).abs() <= 0.06;

    if !high_overlap_tie && let Some((best_id, best_p, _)) = ranked.first() {
        let second_p = ranked.get(1).map_or(0.0, |(_, p, _)| *p);
        let margin = *best_p - second_p;
        if *best_p >= ctx.cfg.attach_threshold
            && (margin >= ctx.cfg.min_margin || ranked.len() == 1)
            && *best_p >= posterior_new
        {
            return GateAction::Attach {
                frame_id: best_id.clone(),
                posterior: *best_p,
            };
        }
    }

    let best_existing_p = ranked.first().map_or(0.0, |(_, p, _)| *p);
    let can_spawn_candidate = signal.content_token_count >= 2
        || signal.explicit_switch_cue
        || no_active_frames
        || has_classifier_hint;

    if posterior_new >= ctx.cfg.new_topic_threshold
        && posterior_new > best_existing_p
        && can_spawn_candidate
    {
        if let Some(cand_id) = match_existing_candidate(ctx, turn, signal) {
            let next_reinf = ctx.candidates[&cand_id].reinforcements + 1;
            return GateAction::ReinforceCandidate {
                candidate_id: cand_id,
                posterior_new,
                will_promote: next_reinf >= ctx.cfg.promotion_threshold,
            };
        }
        let cand_id = CandidateId::new(format!("cand-{}-{}", ctx.scope, ctx.turn_seq + 1));
        return GateAction::SpawnCandidate {
            candidate_id: cand_id,
            posterior_new,
            will_promote: ctx.cfg.promotion_threshold <= 1,
        };
    }

    let candidates = ranked
        .iter()
        .take(3)
        .map(|(frame_id, posterior, affinity)| AbstainCandidate {
            frame_id: frame_id.clone(),
            posterior: *posterior,
            affinity: *affinity,
        })
        .collect();

    let reason = if high_overlap_tie {
        "competing frames matched turn content equally".to_owned()
    } else if ranked.len() >= 2
        && ranked[0].1 < ctx.cfg.attach_threshold
        && posterior_new < ctx.cfg.new_topic_threshold
    {
        "competing frame posteriors within ambiguity margin".to_owned()
    } else if !can_spawn_candidate {
        "insufficient turn signal to attach or open a new topic".to_owned()
    } else {
        "best posterior below attach and new-topic thresholds".to_owned()
    };

    GateAction::Abstain {
        candidates,
        posterior_new,
        reason,
    }
}

fn match_existing_candidate(
    ctx: &RoutingContext<'_>,
    turn: &TurnRecord,
    signal: &CandidateSignal,
) -> Option<CandidateId> {
    let mut best: Option<(CandidateId, f64)> = None;
    for cand in ctx.candidates.values() {
        let kw_sim = jaccard_keywords(&cand.keywords, &signal.keywords);
        let emb_sim = match (cand.embedding.as_deref(), turn.embedding.as_deref()) {
            (Some(a), Some(b)) => cosine_similarity(a, b).map(|c| c.clamp(0.0, 1.0)),
            _ => None,
        };
        let sim = match emb_sim {
            Some(e) => (0.7 * e + 0.3 * kw_sim).max(kw_sim),
            None => kw_sim,
        };
        if sim >= ctx.cfg.candidate_match_threshold && best.as_ref().is_none_or(|(_, s)| sim > *s) {
            best = Some((cand.id.clone(), sim));
        }
    }
    best.map(|(id, _)| id)
}

fn normalize_candidate_kw(tok: &str) -> &str {
    if tok.len() > 4 && tok.ends_with('s') {
        &tok[..tok.len() - 1]
    } else {
        tok
    }
}

fn jaccard_keywords(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    let sa: BTreeSet<&str> = a.iter().map(|t| normalize_candidate_kw(t)).collect();
    let sb: BTreeSet<&str> = b.iter().map(|t| normalize_candidate_kw(t)).collect();
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    if union == 0 {
        0.0
    } else {
        #[expect(clippy::cast_precision_loss)]
        {
            (inter as f64) / (union as f64)
        }
    }
}

/// Promotes `candidate` into a full [`FocusFrame`] ready to be pushed onto the focus stack.
pub(crate) fn materialize_candidate_frame(
    candidate: &CandidateFrame,
    frame_id: FrameId,
    now: Timestamp,
) -> FocusFrame {
    let mut keywords = candidate.keywords.clone();
    keywords.extend(extract_title_keywords(&candidate.provisional_title));
    let mut access_times: Vec<Timestamp> = candidate
        .evidence_turns
        .iter()
        .map(|t| t.timestamp)
        .collect();
    if access_times.is_empty() {
        access_times.push(now);
    }
    let summary = candidate
        .evidence_turns
        .last()
        .map(|t| t.text.clone())
        .unwrap_or_default();

    FocusFrame {
        id: frame_id,
        scope: candidate.scope.clone(),
        title: candidate.provisional_title.clone(),
        summary,
        status: FocusStatus::Suspended,
        priority: 1.0,
        pinned: false,
        keywords,
        constraints: Vec::new(),
        embedding: candidate.embedding.clone(),
        recent_turns: candidate.evidence_turns.clone(),
        access_times,
        created_at: candidate.created_at,
        updated_at: now,
    }
}
