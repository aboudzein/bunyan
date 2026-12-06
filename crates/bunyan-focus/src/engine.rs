//! End-to-end [`FocusEngine`] state machine and hexagonal [`FocusStore`] port.
//!
//! Coordinates the Grosz & Sidner discourse focus stack, Sticky-CRP 3-way turn
//! routing, provisional candidate promotion, ACT-R cognitive activation, dual
//! `Precedence` / `Dominance` DAG scheduling + progress rollup, MCKP 4-tier
//! context packing, and lossless [`FocusSnapshot`] persistence.

use std::collections::BTreeMap;

use crate::activation::{ActivationBreakdown, compute_activations, record_access};
use crate::dag::{
    FrameProgress, compute_blocked_steps, compute_progress_rollup, ready_steps, topological_order,
    validate_new_edge,
};
use crate::frame::{
    CandidateFrame, CandidateId, EdgeKind, FocusConfig, FocusEdge, FocusError, FocusEvent,
    FocusFrame, FocusSnapshot, FocusStatus, FocusStep, FrameId, NodeRef, ScopeId, StepId,
    StepStatus, Timestamp, TurnRecord,
};
use crate::packer::{PackInput, PackedContext, pack_frames};
use crate::ports::{
    CandidateSignalExtractor, HeuristicCandidateExtractor, LexicalTurnScorer, TurnScorer,
};
use crate::router::{
    GateAction, RouteDecision, RouteReceipt, RoutingContext, evaluate_turn_routing,
    materialize_candidate_frame, pop_focus, push_focus, resume_frame, suspend_frame,
};

/// Hexagonal persistence port for saving and restoring scoped [`FocusSnapshot`]s.
pub trait FocusStore {
    /// Persists the complete state snapshot for its scope.
    ///
    /// # Errors
    /// Returns [`FocusError::Storage`] on backend failure.
    fn save_snapshot(&mut self, snapshot: &FocusSnapshot) -> Result<(), FocusError>;

    /// Loads the saved snapshot for `scope`, if any.
    ///
    /// # Errors
    /// Returns [`FocusError::Storage`] on backend or deserialization failure.
    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<FocusSnapshot>, FocusError>;

    /// Lists all persisted scope identifiers in deterministic sorted order.
    ///
    /// # Errors
    /// Returns [`FocusError::Storage`] on backend failure.
    fn list_scopes(&self) -> Result<Vec<ScopeId>, FocusError>;

    /// Removes any saved snapshot for `scope`.
    ///
    /// # Errors
    /// Returns [`FocusError::Storage`] on backend failure.
    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), FocusError>;
}

/// Pure zero-I/O in-memory [`FocusStore`] keyed by [`ScopeId`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryFocusStore {
    snapshots: BTreeMap<ScopeId, FocusSnapshot>,
}

impl InMemoryFocusStore {
    /// Creates an empty in-memory focus store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl FocusStore for InMemoryFocusStore {
    fn save_snapshot(&mut self, snapshot: &FocusSnapshot) -> Result<(), FocusError> {
        self.snapshots
            .insert(snapshot.scope.clone(), snapshot.clone());
        Ok(())
    }

    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<FocusSnapshot>, FocusError> {
        Ok(self.snapshots.get(scope).cloned())
    }

    fn list_scopes(&self) -> Result<Vec<ScopeId>, FocusError> {
        Ok(self.snapshots.keys().cloned().collect())
    }

    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), FocusError> {
        self.snapshots.remove(scope);
        Ok(())
    }
}

/// Stateful, pure zero-I/O focus and task working-memory engine for one [`ScopeId`].
#[derive(Debug, Clone, PartialEq)]
pub struct FocusEngine {
    scope: ScopeId,
    config: FocusConfig,
    frames: BTreeMap<FrameId, FocusFrame>,
    steps: BTreeMap<StepId, FocusStep>,
    edges: Vec<FocusEdge>,
    stack: Vec<FrameId>,
    candidates: BTreeMap<CandidateId, CandidateFrame>,
    events: Vec<FocusEvent>,
    last_active_at: Option<Timestamp>,
    turn_seq: u64,
}

impl FocusEngine {
    /// Creates a new empty [`FocusEngine`] with default configuration for `scope`.
    pub fn new(scope: impl Into<ScopeId>) -> Self {
        Self {
            scope: scope.into(),
            config: FocusConfig::default(),
            frames: BTreeMap::new(),
            steps: BTreeMap::new(),
            edges: Vec::new(),
            stack: Vec::new(),
            candidates: BTreeMap::new(),
            events: Vec::new(),
            last_active_at: None,
            turn_seq: 0,
        }
    }

    /// Creates a new [`FocusEngine`] after validating `config`.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidConfig`] when any threshold or hyperparameter is out of bounds.
    pub fn with_config(scope: impl Into<ScopeId>, config: FocusConfig) -> Result<Self, FocusError> {
        config.activation.validate()?;
        config.router.validate()?;
        config.packer.validate()?;
        if config.max_recent_turns_per_frame == 0 {
            return Err(FocusError::InvalidConfig(
                "max_recent_turns_per_frame must be >= 1".to_owned(),
            ));
        }
        let mut engine = Self::new(scope);
        engine.config = config;
        Ok(engine)
    }

    /// Exports a serializable, lossless snapshot of this scope's complete state.
    pub fn export_snapshot(&self) -> FocusSnapshot {
        FocusSnapshot {
            schema_version: FocusSnapshot::SCHEMA_VERSION,
            scope: self.scope.clone(),
            config: self.config.clone(),
            frames: self.frames.values().cloned().collect(),
            steps: self.steps.values().cloned().collect(),
            edges: self.edges.clone(),
            stack: self.stack.clone(),
            candidates: self.candidates.values().cloned().collect(),
            events: self.events.clone(),
            last_active_at: self.last_active_at,
            turn_seq: self.turn_seq,
        }
    }

    /// Restores and validates a [`FocusEngine`] from a previously exported [`FocusSnapshot`].
    ///
    /// # Errors
    /// Returns [`FocusError`] if config validation fails, references are broken, or any
    /// DAG cycle is present.
    pub fn from_snapshot(snapshot: FocusSnapshot) -> Result<Self, FocusError> {
        snapshot.config.activation.validate()?;
        snapshot.config.router.validate()?;
        snapshot.config.packer.validate()?;

        let mut frames = BTreeMap::new();
        for f in snapshot.frames {
            if f.scope != snapshot.scope {
                return Err(FocusError::InvalidInput(format!(
                    "frame {} belongs to scope {}, expected {}",
                    f.id, f.scope, snapshot.scope
                )));
            }
            if frames.insert(f.id.clone(), f).is_some() {
                return Err(FocusError::DuplicateId(
                    "duplicate frame id in snapshot".to_owned(),
                ));
            }
        }

        let mut steps = BTreeMap::new();
        for s in snapshot.steps {
            if !frames.contains_key(&s.frame_id) {
                return Err(FocusError::FrameNotFound(s.frame_id));
            }
            if steps.insert(s.id.clone(), s).is_some() {
                return Err(FocusError::DuplicateId(
                    "duplicate step id in snapshot".to_owned(),
                ));
            }
        }

        for fid in &snapshot.stack {
            if !frames.contains_key(fid) {
                return Err(FocusError::FrameNotFound(fid.clone()));
            }
        }

        let mut frame_nodes = std::collections::BTreeSet::new();
        for fid in frames.keys() {
            frame_nodes.insert(NodeRef::Frame(fid.clone()));
        }
        topological_order(&frame_nodes, &snapshot.edges, EdgeKind::Dominance)?;

        let mut all_nodes = frame_nodes;
        for sid in steps.keys() {
            all_nodes.insert(NodeRef::Step(sid.clone()));
        }
        topological_order(&all_nodes, &snapshot.edges, EdgeKind::Precedence)?;

        let mut candidates = BTreeMap::new();
        for c in snapshot.candidates {
            if candidates.insert(c.id.clone(), c).is_some() {
                return Err(FocusError::DuplicateId(
                    "duplicate candidate id in snapshot".to_owned(),
                ));
            }
        }

        Ok(Self {
            scope: snapshot.scope,
            config: snapshot.config,
            frames,
            steps,
            edges: snapshot.edges,
            stack: snapshot.stack,
            candidates,
            events: snapshot.events,
            last_active_at: snapshot.last_active_at,
            turn_seq: snapshot.turn_seq,
        })
    }

    /// Returns this engine's [`ScopeId`].
    pub fn scope(&self) -> &ScopeId {
        &self.scope
    }

    /// Returns the active [`FocusConfig`].
    pub fn config(&self) -> &FocusConfig {
        &self.config
    }

    /// Registers a new [`FocusFrame`], optionally pushing it onto the top of the focus stack.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidInput`] on scope mismatch or [`FocusError::DuplicateId`]
    /// if `frame.id` already exists.
    pub fn create_frame(
        &mut self,
        mut frame: FocusFrame,
        push_onto_stack: bool,
    ) -> Result<(), FocusError> {
        if frame.scope != self.scope {
            return Err(FocusError::InvalidInput(format!(
                "frame scope {} does not match engine scope {}",
                frame.scope, self.scope
            )));
        }
        if self.frames.contains_key(&frame.id) {
            return Err(FocusError::DuplicateId(frame.id.to_string()));
        }
        let id = frame.id.clone();
        let at = frame.created_at;
        if push_onto_stack && frame.status == FocusStatus::Archived {
            return Err(FocusError::InvalidInput(
                "cannot push an archived frame onto the focus stack".to_owned(),
            ));
        }
        if !push_onto_stack && frame.status == FocusStatus::Active {
            frame.status = FocusStatus::Suspended;
        }
        self.frames.insert(id.clone(), frame);
        self.bump_clock(at);
        self.push_event(FocusEvent::FrameCreated {
            frame_id: id.clone(),
            at,
        });

        if push_onto_stack {
            let suspended = push_focus(&mut self.frames, &mut self.stack, &id, at)?;
            self.push_event(FocusEvent::FramePushed {
                frame_id: id,
                suspended_frame_id: suspended,
                at,
            });
        }
        Ok(())
    }

    /// Returns a reference to a [`FocusFrame`] by ID.
    pub fn frame(&self, id: &FrameId) -> Option<&FocusFrame> {
        self.frames.get(id)
    }

    /// Iterates over all [`FocusFrame`]s in deterministic ID order.
    pub fn frames(&self) -> impl Iterator<Item = &FocusFrame> {
        self.frames.values()
    }

    /// Returns the currently active frame at the top of the focus stack, if any.
    pub fn active_frame(&self) -> Option<&FocusFrame> {
        self.stack.last().and_then(|id| self.frames.get(id))
    }

    /// Returns the ordered Grosz & Sidner focus stack (bottom `[0]` to top `[len - 1]`).
    pub fn focus_stack(&self) -> &[FrameId] {
        &self.stack
    }

    /// Pushes `frame_id` onto the top of the focus stack, suspending the previous top.
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] or [`FocusError::InvalidInput`] if archived.
    pub fn push_focus(
        &mut self,
        frame_id: &FrameId,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        let suspended = push_focus(&mut self.frames, &mut self.stack, frame_id, now)?;
        if let Some(frame) = self.frames.get_mut(frame_id) {
            record_access(
                &mut frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
        }
        self.bump_clock(now);
        self.push_event(FocusEvent::FramePushed {
            frame_id: frame_id.clone(),
            suspended_frame_id: suspended.clone(),
            at: now,
        });
        Ok(suspended)
    }

    /// Pops the top frame off the focus stack, assigning `target_status`, and
    /// automatically resumes the underlying stack frame.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidInput`] when stack is empty or `target_status == Active`.
    pub fn pop_focus(
        &mut self,
        target_status: FocusStatus,
        now: Timestamp,
    ) -> Result<(FrameId, Option<FrameId>), FocusError> {
        let (popped, resumed) = pop_focus(&mut self.frames, &mut self.stack, target_status, now)?;
        if let Some(res_id) = &resumed
            && let Some(res_frame) = self.frames.get_mut(res_id)
        {
            record_access(
                &mut res_frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
        }
        self.bump_clock(now);
        self.push_event(FocusEvent::FramePopped {
            frame_id: popped.clone(),
            new_status: target_status,
            resumed_frame_id: resumed.clone(),
            at: now,
        });
        Ok((popped, resumed))
    }

    /// Explicitly suspends `frame_id`, popping and resuming underneath if it was active.
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] or [`FocusError::InvalidInput`].
    pub fn suspend_frame(
        &mut self,
        frame_id: &FrameId,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        let resumed = suspend_frame(&mut self.frames, &mut self.stack, frame_id, now)?;
        if let Some(res_id) = &resumed
            && let Some(res_frame) = self.frames.get_mut(res_id)
        {
            record_access(
                &mut res_frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
        }
        self.bump_clock(now);
        self.push_event(FocusEvent::FrameSuspended {
            frame_id: frame_id.clone(),
            at: now,
        });
        Ok(resumed)
    }

    /// Resumes `frame_id` back onto the top of the focus stack.
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] or [`FocusError::InvalidInput`].
    pub fn resume_frame(
        &mut self,
        frame_id: &FrameId,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        let suspended = resume_frame(&mut self.frames, &mut self.stack, frame_id, now)?;
        if let Some(frame) = self.frames.get_mut(frame_id) {
            record_access(
                &mut frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
        }
        self.bump_clock(now);
        self.push_event(FocusEvent::FrameResumed {
            frame_id: frame_id.clone(),
            at: now,
        });
        Ok(suspended)
    }

    /// Marks `frame_id` as [`FocusStatus::Completed`]; if it sat at the top of the
    /// focus stack, resumes the next frame beneath it.
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] if `frame_id` is unknown.
    pub fn complete_frame(
        &mut self,
        frame_id: &FrameId,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        self.finish_frame(frame_id, FocusStatus::Completed, now)
    }

    /// Marks `frame_id` as [`FocusStatus::Archived`], removing it from the focus stack.
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] if `frame_id` is unknown.
    pub fn archive_frame(
        &mut self,
        frame_id: &FrameId,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        self.finish_frame(frame_id, FocusStatus::Archived, now)
    }

    fn finish_frame(
        &mut self,
        frame_id: &FrameId,
        target: FocusStatus,
        now: Timestamp,
    ) -> Result<Option<FrameId>, FocusError> {
        if !self.frames.contains_key(frame_id) {
            return Err(FocusError::FrameNotFound(frame_id.clone()));
        }
        let resumed = if self.stack.last() == Some(frame_id) {
            let (_, res) = pop_focus(&mut self.frames, &mut self.stack, target, now)?;
            if let Some(res_id) = &res
                && let Some(res_frame) = self.frames.get_mut(res_id)
            {
                record_access(
                    &mut res_frame.access_times,
                    now,
                    self.config.activation.max_history_depth,
                );
            }
            res
        } else {
            self.stack.retain(|id| id != frame_id);
            if let Some(frame) = self.frames.get_mut(frame_id) {
                frame.status = target;
                frame.updated_at = now;
            }
            None
        };
        self.bump_clock(now);
        match target {
            FocusStatus::Completed => self.push_event(FocusEvent::FrameCompleted {
                frame_id: frame_id.clone(),
                at: now,
            }),
            FocusStatus::Archived => self.push_event(FocusEvent::FrameArchived {
                frame_id: frame_id.clone(),
                at: now,
            }),
            FocusStatus::Active | FocusStatus::Suspended => {}
        }
        Ok(resumed)
    }

    /// Adds a [`FocusStep`] to an existing [`FocusFrame`].
    ///
    /// # Errors
    /// Returns [`FocusError::FrameNotFound`] or [`FocusError::DuplicateId`].
    pub fn add_step(&mut self, step: FocusStep) -> Result<(), FocusError> {
        if !self.frames.contains_key(&step.frame_id) {
            return Err(FocusError::FrameNotFound(step.frame_id));
        }
        if self.steps.contains_key(&step.id) {
            return Err(FocusError::DuplicateId(step.id.to_string()));
        }
        let frame_id = step.frame_id.clone();
        let step_id = step.id.clone();
        let at = step.updated_at;
        self.steps.insert(step_id.clone(), step);
        if let Some(frame) = self.frames.get_mut(&frame_id) {
            frame.updated_at = at;
        }
        self.bump_clock(at);
        self.push_event(FocusEvent::StepAdded {
            frame_id,
            step_id,
            at,
        });
        Ok(())
    }

    /// Updates a step's [`StepStatus`] and optional note, recording an ACT-R access
    /// on the owning frame.
    ///
    /// # Errors
    /// Returns [`FocusError::StepNotFound`] if `step_id` does not exist.
    pub fn update_step_status(
        &mut self,
        step_id: &StepId,
        status: StepStatus,
        notes: Option<String>,
        now: Timestamp,
    ) -> Result<(), FocusError> {
        let frame_id = {
            let step = self
                .steps
                .get_mut(step_id)
                .ok_or_else(|| FocusError::StepNotFound(step_id.clone()))?;
            step.status = status;
            if let Some(note_text) = notes {
                step.notes = Some(note_text);
            }
            step.updated_at = now;
            step.frame_id.clone()
        };
        if let Some(frame) = self.frames.get_mut(&frame_id) {
            frame.updated_at = now;
            record_access(
                &mut frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
        }
        self.bump_clock(now);
        self.push_event(FocusEvent::StepUpdated {
            step_id: step_id.clone(),
            status,
            at: now,
        });
        Ok(())
    }

    /// Returns a [`FocusStep`] by ID.
    pub fn step(&self, id: &StepId) -> Option<&FocusStep> {
        self.steps.get(id)
    }

    /// Iterates over all [`FocusStep`]s in deterministic ID order.
    pub fn steps(&self) -> impl Iterator<Item = &FocusStep> {
        self.steps.values()
    }

    /// Validates and inserts a `Precedence` or `Dominance` edge into the dual DAG.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidEdge`] or [`FocusError::CycleDetected`] without
    /// mutating engine state.
    pub fn add_edge(&mut self, edge: FocusEdge, now: Timestamp) -> Result<(), FocusError> {
        validate_new_edge(&self.edges, &edge, &self.frames, &self.steps)?;
        self.push_event(FocusEvent::EdgeAdded {
            from: edge.from.clone(),
            to: edge.to.clone(),
            kind: edge.kind,
            at: now,
        });
        self.edges.push(edge);
        self.bump_clock(now);
        Ok(())
    }

    /// Returns all `Precedence` and `Dominance` edges.
    pub fn edges(&self) -> &[FocusEdge] {
        &self.edges
    }

    /// Returns all actionable unblocked `Todo` / `Doing` steps ordered by precedence,
    /// focus stack priority, and step ID.
    pub fn ready_steps(&self) -> Vec<StepId> {
        ready_steps(&self.frames, &self.steps, &self.edges, &self.stack)
    }

    /// Returns every non-terminal blocked step mapped to its unsatisfied blocker nodes.
    pub fn blocked_steps(&self) -> BTreeMap<StepId, Vec<NodeRef>> {
        compute_blocked_steps(&self.frames, &self.steps, &self.edges)
    }

    /// Computes bottom-up weighted progress across all frames in the `Dominance` DAG.
    ///
    /// # Errors
    /// Returns [`FocusError::CycleDetected`] if the `Dominance` graph contains a cycle.
    pub fn progress_rollup(&self) -> Result<BTreeMap<FrameId, FrameProgress>, FocusError> {
        compute_progress_rollup(&self.frames, &self.steps, &self.edges)
    }

    /// Routes an incoming [`TurnRecord`] using default deterministic lexical + heuristic ports.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidInput`] on scope mismatch.
    pub fn route_turn(&mut self, turn: TurnRecord) -> Result<RouteReceipt, FocusError> {
        let scorer = LexicalTurnScorer::new();
        let extractor = HeuristicCandidateExtractor::new();
        self.route_turn_with(turn, &scorer, &extractor)
    }

    /// Routes an incoming [`TurnRecord`] using caller-supplied [`TurnScorer`] and
    /// [`CandidateSignalExtractor`] ports (supporting lexical, embeddings, or typed classifiers).
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidInput`] on scope mismatch.
    pub fn route_turn_with(
        &mut self,
        turn: TurnRecord,
        scorer: &dyn TurnScorer,
        extractor: &dyn CandidateSignalExtractor,
    ) -> Result<RouteReceipt, FocusError> {
        if turn.scope != self.scope {
            return Err(FocusError::InvalidInput(format!(
                "turn scope {} does not match engine scope {}",
                turn.scope, self.scope
            )));
        }

        let evaluation = {
            let ctx = RoutingContext {
                scope: &self.scope,
                cfg: &self.config.router,
                frames: &self.frames,
                stack: &self.stack,
                candidates: &self.candidates,
                turn_seq: self.turn_seq,
            };
            evaluate_turn_routing(&ctx, &turn, scorer, extractor)
        };

        self.turn_seq += 1;
        let now = turn.timestamp;
        self.bump_clock(now);

        let decision = match evaluation.action {
            GateAction::Attach {
                frame_id,
                posterior,
            } => self.apply_attach(frame_id, posterior, &turn, now)?,
            GateAction::ReinforceCandidate {
                candidate_id,
                posterior_new,
                will_promote,
            } => self.apply_reinforce_candidate(
                candidate_id,
                posterior_new,
                will_promote,
                &turn,
                &evaluation.signal.keywords,
                now,
            )?,
            GateAction::SpawnCandidate {
                candidate_id,
                posterior_new,
                will_promote,
            } => self.apply_spawn_candidate(
                candidate_id,
                posterior_new,
                will_promote,
                &turn,
                &evaluation.signal,
                now,
            )?,
            GateAction::Abstain {
                candidates,
                posterior_new,
                reason,
            } => {
                self.push_event(FocusEvent::TurnAbstained {
                    turn_id: turn.id.clone(),
                    reason: reason.clone(),
                    at: now,
                });
                RouteDecision::Abstain {
                    candidates,
                    posterior_new,
                    reason,
                }
            }
        };

        Ok(RouteReceipt {
            turn_id: turn.id,
            decision,
            frame_posteriors: evaluation.frame_posteriors,
            posterior_new: evaluation.posterior_new,
            scores: evaluation.scores,
            signal: evaluation.signal,
            stack_after: self.stack.clone(),
        })
    }

    fn apply_attach(
        &mut self,
        frame_id: FrameId,
        posterior: f64,
        turn: &TurnRecord,
        now: Timestamp,
    ) -> Result<RouteDecision, FocusError> {
        let switched_focus = self.stack.last() != Some(&frame_id);
        if let Some(frame) = self.frames.get_mut(&frame_id) {
            push_bounded_turn(
                &mut frame.recent_turns,
                turn.clone(),
                self.config.max_recent_turns_per_frame,
            );
            record_access(
                &mut frame.access_times,
                now,
                self.config.activation.max_history_depth,
            );
            frame.updated_at = now;
        }
        if switched_focus {
            let suspended = push_focus(&mut self.frames, &mut self.stack, &frame_id, now)?;
            self.push_event(FocusEvent::FramePushed {
                frame_id: frame_id.clone(),
                suspended_frame_id: suspended,
                at: now,
            });
        }
        self.push_event(FocusEvent::TurnAttached {
            turn_id: turn.id.clone(),
            frame_id: frame_id.clone(),
            posterior,
            at: now,
        });
        Ok(RouteDecision::Attach {
            frame_id,
            posterior,
            switched_focus,
        })
    }

    fn apply_reinforce_candidate(
        &mut self,
        candidate_id: CandidateId,
        posterior_new: f64,
        will_promote: bool,
        turn: &TurnRecord,
        keywords: &std::collections::BTreeSet<String>,
        now: Timestamp,
    ) -> Result<RouteDecision, FocusError> {
        let reinforcements = {
            let cand = self
                .candidates
                .get_mut(&candidate_id)
                .ok_or_else(|| FocusError::CandidateNotFound(candidate_id.clone()))?;
            cand.keywords.extend(keywords.iter().cloned());
            if let (Some(cur), Some(new_emb)) = (cand.embedding.as_mut(), turn.embedding.as_deref())
                && cur.len() == new_emb.len()
            {
                #[expect(clippy::cast_precision_loss)]
                let k = cand.reinforcements as f64;
                for (c, &x) in cur.iter_mut().zip(new_emb.iter()) {
                    *c = (*c * k + x) / (k + 1.0);
                }
            } else if cand.embedding.is_none() {
                cand.embedding.clone_from(&turn.embedding);
            }
            cand.evidence_turns.push(turn.clone());
            cand.reinforcements += 1;
            cand.last_seen_at = now;
            cand.reinforcements
        };

        self.push_event(FocusEvent::CandidateReinforced {
            candidate_id: candidate_id.clone(),
            turn_id: turn.id.clone(),
            reinforcements,
            at: now,
        });

        let promoted_frame_id = if will_promote {
            Some(self.promote_candidate(&candidate_id, None, true, now)?)
        } else {
            None
        };

        Ok(RouteDecision::CreateCandidate {
            candidate_id,
            posterior_new,
            reinforcements,
            promoted_frame_id,
        })
    }

    fn apply_spawn_candidate(
        &mut self,
        candidate_id: CandidateId,
        posterior_new: f64,
        will_promote: bool,
        turn: &TurnRecord,
        signal: &crate::ports::CandidateSignal,
        now: Timestamp,
    ) -> Result<RouteDecision, FocusError> {
        let candidate = CandidateFrame {
            id: candidate_id.clone(),
            scope: self.scope.clone(),
            provisional_title: signal.suggested_title.clone(),
            keywords: signal.keywords.clone(),
            embedding: turn.embedding.clone(),
            evidence_turns: vec![turn.clone()],
            reinforcements: 1,
            created_at: now,
            last_seen_at: now,
        };
        self.candidates.insert(candidate_id.clone(), candidate);
        self.push_event(FocusEvent::CandidateCreated {
            candidate_id: candidate_id.clone(),
            turn_id: turn.id.clone(),
            at: now,
        });

        let promoted_frame_id = if will_promote {
            Some(self.promote_candidate(&candidate_id, None, true, now)?)
        } else {
            None
        };

        Ok(RouteDecision::CreateCandidate {
            candidate_id,
            posterior_new,
            reinforcements: 1,
            promoted_frame_id,
        })
    }

    /// Lists all active unpromoted [`CandidateFrame`]s.
    pub fn candidates(&self) -> impl Iterator<Item = &CandidateFrame> {
        self.candidates.values()
    }

    /// Manually or automatically promotes a [`CandidateFrame`] into a full [`FocusFrame`].
    ///
    /// # Errors
    /// Returns [`FocusError::CandidateNotFound`] or [`FocusError::DuplicateId`].
    pub fn promote_candidate(
        &mut self,
        candidate_id: &CandidateId,
        frame_id: Option<FrameId>,
        push_onto_stack: bool,
        now: Timestamp,
    ) -> Result<FrameId, FocusError> {
        let candidate = self
            .candidates
            .remove(candidate_id)
            .ok_or_else(|| FocusError::CandidateNotFound(candidate_id.clone()))?;

        let target_id = frame_id.unwrap_or_else(|| FrameId::new(format!("frame-{}", candidate.id)));
        if self.frames.contains_key(&target_id) {
            self.candidates.insert(candidate_id.clone(), candidate);
            return Err(FocusError::DuplicateId(target_id.to_string()));
        }

        let mut frame = materialize_candidate_frame(&candidate, target_id.clone(), now);
        if frame.recent_turns.len() > self.config.max_recent_turns_per_frame {
            let excess = frame.recent_turns.len() - self.config.max_recent_turns_per_frame;
            frame.recent_turns.drain(..excess);
        }

        self.frames.insert(target_id.clone(), frame);
        self.push_event(FocusEvent::CandidatePromoted {
            candidate_id: candidate_id.clone(),
            frame_id: target_id.clone(),
            at: now,
        });

        if push_onto_stack {
            let suspended = push_focus(&mut self.frames, &mut self.stack, &target_id, now)?;
            self.push_event(FocusEvent::FramePushed {
                frame_id: target_id.clone(),
                suspended_frame_id: suspended,
                at: now,
            });
        }
        self.bump_clock(now);
        Ok(target_id)
    }

    /// Discards a provisional [`CandidateFrame`] without creating a [`FocusFrame`].
    ///
    /// # Errors
    /// Returns [`FocusError::CandidateNotFound`] if the candidate does not exist.
    pub fn dismiss_candidate(
        &mut self,
        candidate_id: &CandidateId,
    ) -> Result<CandidateFrame, FocusError> {
        self.candidates
            .remove(candidate_id)
            .ok_or_else(|| FocusError::CandidateNotFound(candidate_id.clone()))
    }

    /// Computes ACT-R base-level + spreading activations for all registered frames at `now`.
    pub fn activations(&self, now: Timestamp) -> BTreeMap<FrameId, ActivationBreakdown> {
        let frame_refs: Vec<&FocusFrame> = self.frames.values().collect();
        let step_owners: BTreeMap<StepId, FrameId> = self
            .steps
            .iter()
            .map(|(sid, s)| (sid.clone(), s.frame_id.clone()))
            .collect();
        compute_activations(
            &frame_refs,
            &self.edges,
            &step_owners,
            &self.stack,
            now,
            &self.config.activation,
        )
    }

    /// Packs the highest-utility 4-tier frame context within `budget_tokens` via MCKP.
    ///
    /// # Errors
    /// Returns [`FocusError::CycleDetected`] if the `Dominance` DAG contains a cycle.
    pub fn pack_context(
        &self,
        budget_tokens: usize,
        now: Timestamp,
    ) -> Result<PackedContext, FocusError> {
        let activations = self.activations(now);
        let progress = self.progress_rollup()?;
        let blocked = self.blocked_steps();
        let ready = self.ready_steps();

        let input = PackInput {
            frames: &self.frames,
            steps: &self.steps,
            stack: &self.stack,
            activations: &activations,
            progress: &progress,
            blocked_steps: &blocked,
            ready_steps: &ready,
            cfg: &self.config.packer,
        };
        Ok(pack_frames(&input, budget_tokens))
    }

    /// Packs context via [`FocusEngine::pack_context`] and appends a [`FocusEvent::ContextPacked`]
    /// audit record.
    ///
    /// # Errors
    /// Propagates any error from [`FocusEngine::pack_context`].
    pub fn pack_context_recorded(
        &mut self,
        budget_tokens: usize,
        now: Timestamp,
    ) -> Result<PackedContext, FocusError> {
        let packed = self.pack_context(budget_tokens, now)?;
        self.bump_clock(now);
        self.push_event(FocusEvent::ContextPacked {
            budget_tokens: packed.budget_tokens,
            used_tokens: packed.used_tokens,
            frame_count: packed.selections.len(),
            at: now,
        });
        Ok(packed)
    }

    /// Returns the bounded audit log of [`FocusEvent`]s.
    pub fn events(&self) -> &[FocusEvent] {
        &self.events
    }

    fn bump_clock(&mut self, ts: Timestamp) {
        if self.last_active_at.is_none_or(|prev| ts > prev) {
            self.last_active_at = Some(ts);
        }
    }

    fn push_event(&mut self, event: FocusEvent) {
        self.events.push(event);
        let max_ev = self.config.max_events.max(1);
        if self.events.len() > max_ev {
            let excess = self.events.len() - max_ev;
            self.events.drain(..excess);
        }
    }
}

fn push_bounded_turn(turns: &mut Vec<TurnRecord>, turn: TurnRecord, max_turns: usize) {
    turns.push(turn);
    if turns.len() > max_turns && max_turns > 0 {
        let excess = turns.len() - max_turns;
        turns.drain(..excess);
    }
}
