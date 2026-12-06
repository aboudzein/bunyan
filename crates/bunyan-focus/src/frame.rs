//! Core domain primitives for `bunyan-focus`.
//!
//! Defines strongly typed identifiers, deterministic UTC [`Timestamp`]s,
//! [`FocusFrame`]s, [`FocusStep`]s, dual-graph [`FocusEdge`]s, [`TurnRecord`]s,
//! [`CandidateFrame`]s, audit [`FocusEvent`]s, [`FocusSnapshot`]s, and
//! [`FocusError`].

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::activation::ActivationConfig;
use crate::packer::PackerConfig;
use crate::router::RouterConfig;

macro_rules! string_id {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            /// Wraps a raw string slice or owned string into this identifier.
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            /// Returns the underlying string slice.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::new(value)
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self::new(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_id!(
    ScopeId,
    "Multi-tenant scope identifier isolating focus trees, turn routers, and storage."
);
string_id!(
    FrameId,
    "Unique identifier for a [`FocusFrame`] representing an ongoing task or discourse thread."
);
string_id!(
    StepId,
    "Unique identifier for a [`FocusStep`] inside a [`FocusFrame`]."
);
string_id!(
    TurnId,
    "Unique identifier for an incoming conversation or event [`TurnRecord`]."
);
string_id!(
    CandidateId,
    "Unique identifier for a provisional [`CandidateFrame`] awaiting reinforcement."
);

/// Deterministic UTC Unix timestamp in whole seconds.
///
/// Using an explicit monotonic or caller-supplied clock keeps the core crate
/// strictly deterministic and free of `std::time::SystemTime` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Timestamp(i64);

impl Timestamp {
    /// Constructs a timestamp from Unix epoch seconds.
    pub const fn new(epoch_secs: i64) -> Self {
        Self(epoch_secs)
    }

    /// Constructs a UTC timestamp from calendar components using Howard Hinnant's
    /// civil-from-epoch algorithm (no external timezone database required).
    #[must_use]
    pub const fn from_ymd_hms(
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
    ) -> Self {
        let y = if month <= 2 { year - 1 } else { year } as i64;
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let m = month as i64;
        let d = day as i64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        let secs = days * 86_400 + (hour as i64) * 3_600 + (minute as i64) * 60 + (second as i64);
        Self(secs)
    }

    /// Returns the underlying Unix epoch seconds.
    pub const fn as_secs(self) -> i64 {
        self.0
    }

    /// Advances the timestamp by `secs` seconds.
    #[must_use]
    pub const fn plus_secs(self, secs: i64) -> Self {
        Self(self.0.saturating_add(secs))
    }

    /// Advances the timestamp by `mins` minutes.
    #[must_use]
    pub const fn plus_mins(self, mins: i64) -> Self {
        self.plus_secs(mins.saturating_mul(60))
    }

    /// Advances the timestamp by `hours` hours.
    #[must_use]
    pub const fn plus_hours(self, hours: i64) -> Self {
        self.plus_secs(hours.saturating_mul(3_600))
    }

    /// Returns elapsed seconds since `earlier`, clamped to `>= 0.0`.
    pub fn elapsed_secs(self, earlier: Self) -> f64 {
        let diff = self.0.saturating_sub(earlier.0).max(0);
        #[expect(clippy::cast_precision_loss)]
        {
            diff as f64
        }
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}s", self.0)
    }
}

/// Lifecycle state of a [`FocusFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusStatus {
    /// Currently at the top of the Grosz & Sidner discourse focus stack.
    Active,
    /// Paused on or off the focus stack; eligible to resume without losing context.
    Suspended,
    /// Finished work; excluded from active stack and ready-step scheduling.
    Completed,
    /// Retired from active working memory and excluded from context packing.
    Archived,
}

impl FocusStatus {
    /// Returns a lowercase canonical label for logs and SQLite storage.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Suspended => "suspended",
            Self::Completed => "completed",
            Self::Archived => "archived",
        }
    }
}

impl fmt::Display for FocusStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution state of a [`FocusStep`] within a [`FocusFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    /// Planned step not started yet.
    Todo,
    /// Step currently underway.
    Doing,
    /// Finished step contributing completed weight to rollup.
    Done,
    /// Explicitly marked blocked pending external or upstream resolution.
    Blocked,
    /// Intentionally omitted; excluded from total and completed rollup weights.
    Skipped,
}

impl StepStatus {
    /// Returns `true` when this step no longer blocks downstream work (`Done` or `Skipped`).
    pub const fn is_satisfied(self) -> bool {
        matches!(self, Self::Done | Self::Skipped)
    }

    /// Returns `true` when this step is finished (`Done` or `Skipped`).
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Skipped)
    }

    /// Returns a canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Todo => "todo",
            Self::Doing => "doing",
            Self::Done => "done",
            Self::Blocked => "blocked",
            Self::Skipped => "skipped",
        }
    }
}

impl fmt::Display for StepStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An actionable unit of work owned by a [`FocusFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusStep {
    /// Unique identifier for this step.
    pub id: StepId,
    /// Owning [`FocusFrame`] identifier.
    pub frame_id: FrameId,
    /// Short imperative description of the step.
    pub title: String,
    /// Current lifecycle state.
    pub status: StepStatus,
    /// Relative progress weight (strictly positive; default `1.0`).
    pub weight: f64,
    /// Optional status note or blocker explanation.
    pub notes: Option<String>,
    /// Last modification timestamp.
    pub updated_at: Timestamp,
}

impl FocusStep {
    /// Creates a new `Todo` step with default weight `1.0`.
    pub fn new(
        id: impl Into<StepId>,
        frame_id: impl Into<FrameId>,
        title: impl Into<String>,
        updated_at: Timestamp,
    ) -> Self {
        Self {
            id: id.into(),
            frame_id: frame_id.into(),
            title: title.into(),
            status: StepStatus::Todo,
            weight: 1.0,
            notes: None,
            updated_at,
        }
    }

    /// Sets the step's progress weight (clamped to `>= 0.01`).
    #[must_use]
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            1.0
        };
        self
    }

    /// Sets the initial [`StepStatus`].
    #[must_use]
    pub fn with_status(mut self, status: StepStatus) -> Self {
        self.status = status;
        self
    }

    /// Attaches an explanatory note.
    #[must_use]
    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = Some(notes.into());
        self
    }
}

/// Endpoint of a [`FocusEdge`] inside the dual task graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum NodeRef {
    /// References a [`FocusFrame`].
    Frame(FrameId),
    /// References a [`FocusStep`].
    Step(StepId),
}

impl fmt::Display for NodeRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frame(id) => write!(f, "frame:{id}"),
            Self::Step(id) => write!(f, "step:{id}"),
        }
    }
}

/// Semantic edge relation in the dual task graph (Grosz & Sidner 1986).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    /// `from` (blocking node) must finish before `to` (blocked node) becomes ready.
    Precedence,
    /// `from` (parent frame) decomposes into `to` (child frame) for rollup & spreading.
    Dominance,
}

impl fmt::Display for EdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Precedence => f.write_str("precedence"),
            Self::Dominance => f.write_str("dominance"),
        }
    }
}

/// Directed weighted link between two [`NodeRef`]s in either the `Precedence` or
/// `Dominance` DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusEdge {
    /// Source node (blocking node for `Precedence`, parent frame for `Dominance`).
    pub from: NodeRef,
    /// Target node (blocked node for `Precedence`, child frame for `Dominance`).
    pub to: NodeRef,
    /// Which DAG this edge belongs to.
    pub kind: EdgeKind,
    /// Positive associative/rollup weight (default `1.0`).
    pub weight: f64,
}

impl FocusEdge {
    /// Constructs a generic `Precedence` edge (`blocking -> blocked`).
    pub fn precedence(blocking: NodeRef, blocked: NodeRef) -> Self {
        Self {
            from: blocking,
            to: blocked,
            kind: EdgeKind::Precedence,
            weight: 1.0,
        }
    }

    /// Constructs a `Precedence` edge between two steps (`blocking -> blocked`).
    pub fn precedence_steps(blocking: impl Into<StepId>, blocked: impl Into<StepId>) -> Self {
        Self::precedence(
            NodeRef::Step(blocking.into()),
            NodeRef::Step(blocked.into()),
        )
    }

    /// Constructs a `Precedence` edge between two frames (`blocking -> blocked`).
    pub fn precedence_frames(blocking: impl Into<FrameId>, blocked: impl Into<FrameId>) -> Self {
        Self::precedence(
            NodeRef::Frame(blocking.into()),
            NodeRef::Frame(blocked.into()),
        )
    }

    /// Constructs a `Dominance` edge (`parent -> child`).
    pub fn dominance(parent: impl Into<FrameId>, child: impl Into<FrameId>) -> Self {
        Self {
            from: NodeRef::Frame(parent.into()),
            to: NodeRef::Frame(child.into()),
            kind: EdgeKind::Dominance,
            weight: 1.0,
        }
    }

    /// Overrides the edge weight (clamped to `>= 0.01`).
    #[must_use]
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            1.0
        };
        self
    }
}

/// Deterministic token estimator used across packing and turn records (`~1.33`
/// tokens per whitespace word, floor `4` for non-empty text).
pub fn estimate_tokens(text: &str) -> usize {
    let words = text.split_whitespace().count();
    if words == 0 {
        0
    } else {
        (words * 4).div_ceil(3).max(4)
    }
}

/// An incoming user turn, agent event, or status update routed against active frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnRecord {
    /// Unique identifier for this turn.
    pub id: TurnId,
    /// Multi-tenant scope identifier.
    pub scope: ScopeId,
    /// Natural-language content of the turn.
    pub text: String,
    /// UTC timestamp when the turn arrived.
    pub timestamp: Timestamp,
    /// Optional structured topic/channel tags supplied by the caller.
    pub tags: BTreeSet<String>,
    /// Optional caller-supplied embedding vector for semantic turn routing.
    pub embedding: Option<Vec<f64>>,
    /// Estimated token cost when rendered verbatim into context.
    pub token_estimate: usize,
}

impl TurnRecord {
    /// Creates a new [`TurnRecord`] with deterministic token estimation.
    pub fn new(
        id: impl Into<TurnId>,
        scope: impl Into<ScopeId>,
        text: impl Into<String>,
        timestamp: Timestamp,
    ) -> Self {
        let text = text.into();
        let token_estimate = estimate_tokens(&text);
        Self {
            id: id.into(),
            scope: scope.into(),
            text,
            timestamp,
            tags: BTreeSet::new(),
            embedding: None,
            token_estimate,
        }
    }

    /// Adds structured topic tags to the turn.
    #[must_use]
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags
            .extend(tags.into_iter().map(|t| t.into().to_ascii_lowercase()));
        self
    }

    /// Attaches a dense embedding vector for semantic similarity scoring.
    #[must_use]
    pub fn with_embedding(mut self, embedding: Vec<f64>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Overrides the default token estimate.
    #[must_use]
    pub fn with_tokens(mut self, token_estimate: usize) -> Self {
        self.token_estimate = token_estimate;
        self
    }
}

/// Discourse focus unit representing a task, sub-goal, or topic thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusFrame {
    /// Unique identifier for this frame.
    pub id: FrameId,
    /// Multi-tenant scope identifier.
    pub scope: ScopeId,
    /// Human-readable short title (e.g. `"Release v2"`).
    pub title: String,
    /// Concise summary of goal and current state.
    pub summary: String,
    /// Lifecycle state.
    pub status: FocusStatus,
    /// Relative importance multiplier (`> 0.0`, default `1.0`).
    pub priority: f64,
    /// When `true`, context packing preserves a floor tier even when suspended.
    pub pinned: bool,
    /// Canonical keywords used by lexical routing and candidate matching.
    pub keywords: BTreeSet<String>,
    /// Explicit invariants or requirements tied to this frame.
    pub constraints: Vec<String>,
    /// Optional centroid/title embedding vector.
    pub embedding: Option<Vec<f64>>,
    /// Bounded recent turn window attached to this frame.
    pub recent_turns: Vec<TurnRecord>,
    /// Rehearsal/touch timestamps for ACT-R base-level activation `B_i`.
    pub access_times: Vec<Timestamp>,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Most recent update timestamp.
    pub updated_at: Timestamp,
}

impl FocusFrame {
    /// Creates a new `Suspended` frame seeded with one initial ACT-R access at `created_at`.
    pub fn new(
        id: impl Into<FrameId>,
        scope: impl Into<ScopeId>,
        title: impl Into<String>,
        created_at: Timestamp,
    ) -> Self {
        let title = title.into();
        let keywords = extract_title_keywords(&title);
        Self {
            id: id.into(),
            scope: scope.into(),
            title,
            summary: String::new(),
            status: FocusStatus::Suspended,
            priority: 1.0,
            pinned: false,
            keywords,
            constraints: Vec::new(),
            embedding: None,
            recent_turns: Vec::new(),
            access_times: vec![created_at],
            created_at,
            updated_at: created_at,
        }
    }

    /// Sets the summary description.
    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = summary.into();
        self
    }

    /// Sets the relative priority multiplier (clamped to `>= 0.05`).
    #[must_use]
    pub fn with_priority(mut self, priority: f64) -> Self {
        self.priority = if priority.is_finite() && priority > 0.0 {
            priority
        } else {
            1.0
        };
        self
    }

    /// Marks whether this frame receives a minimum floor tier during packing.
    #[must_use]
    pub fn with_pinned(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    /// Adds explicit routing keywords.
    #[must_use]
    pub fn with_keywords<I, S>(mut self, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.keywords
            .extend(keywords.into_iter().map(|k| k.into().to_ascii_lowercase()));
        self
    }

    /// Adds an invariant or guardrail constraint string.
    #[must_use]
    pub fn with_constraints<I, S>(mut self, constraints: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.constraints
            .extend(constraints.into_iter().map(Into::into));
        self
    }

    /// Attaches a semantic embedding vector.
    #[must_use]
    pub fn with_embedding(mut self, embedding: Vec<f64>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Sets the initial lifecycle status.
    #[must_use]
    pub fn with_status(mut self, status: FocusStatus) -> Self {
        self.status = status;
        self
    }
}

/// Provisional candidate thread created from an off-topic turn before promotion.
///
/// Prevents one-off tangential remarks from polluting the focus stack until
/// recurring evidence reaches the promotion threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateFrame {
    /// Unique identifier for this candidate.
    pub id: CandidateId,
    /// Multi-tenant scope identifier.
    pub scope: ScopeId,
    /// Provisional title synthesized from the initiating turn.
    pub provisional_title: String,
    /// Lowercased keywords extracted from supporting turns.
    pub keywords: BTreeSet<String>,
    /// Optional running centroid embedding vector.
    pub embedding: Option<Vec<f64>>,
    /// Turns that initiated or reinforced this candidate.
    pub evidence_turns: Vec<TurnRecord>,
    /// Count of turns supporting this candidate (`1` on creation).
    pub reinforcements: usize,
    /// Timestamp when the candidate first appeared.
    pub created_at: Timestamp,
    /// Timestamp of the latest reinforcement.
    pub last_seen_at: Timestamp,
}

/// Timestamped audit event emitted by [`crate::engine::FocusEngine`] transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum FocusEvent {
    /// A new [`FocusFrame`] was registered.
    FrameCreated {
        /// Created frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A frame was pushed onto the top of the focus stack.
    FramePushed {
        /// Pushed frame ID.
        frame_id: FrameId,
        /// Previously active frame suspended beneath it, if any.
        suspended_frame_id: Option<FrameId>,
        /// Event timestamp.
        at: Timestamp,
    },
    /// The top frame was popped off the focus stack.
    FramePopped {
        /// Popped frame ID.
        frame_id: FrameId,
        /// New status assigned to the popped frame.
        new_status: FocusStatus,
        /// Frame automatically resumed underneath, if any.
        resumed_frame_id: Option<FrameId>,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A frame was explicitly suspended.
    FrameSuspended {
        /// Suspended frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A suspended frame was brought back to the top of the focus stack.
    FrameResumed {
        /// Resumed frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A frame was marked [`FocusStatus::Completed`].
    FrameCompleted {
        /// Completed frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A frame was marked [`FocusStatus::Archived`].
    FrameArchived {
        /// Archived frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A [`FocusStep`] was added to a frame.
    StepAdded {
        /// Owning frame ID.
        frame_id: FrameId,
        /// Added step ID.
        step_id: StepId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A [`FocusStep`] changed status.
    StepUpdated {
        /// Step ID.
        step_id: StepId,
        /// New status.
        status: StepStatus,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A directed [`FocusEdge`] was validated and added.
    EdgeAdded {
        /// Source node.
        from: NodeRef,
        /// Target node.
        to: NodeRef,
        /// Edge kind (`Precedence` or `Dominance`).
        kind: EdgeKind,
        /// Event timestamp.
        at: Timestamp,
    },
    /// An incoming turn attached cleanly to an existing frame.
    TurnAttached {
        /// Attached turn ID.
        turn_id: TurnId,
        /// Target frame ID.
        frame_id: FrameId,
        /// Sticky-CRP posterior probability.
        posterior: f64,
        /// Event timestamp.
        at: Timestamp,
    },
    /// An off-topic turn created a provisional candidate instead of mutating the stack.
    CandidateCreated {
        /// Candidate ID.
        candidate_id: CandidateId,
        /// Initiating turn ID.
        turn_id: TurnId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A recurring turn reinforced an existing candidate.
    CandidateReinforced {
        /// Candidate ID.
        candidate_id: CandidateId,
        /// Supporting turn ID.
        turn_id: TurnId,
        /// Updated reinforcement count.
        reinforcements: usize,
        /// Event timestamp.
        at: Timestamp,
    },
    /// A candidate met the promotion gate and materialized as a full [`FocusFrame`].
    CandidatePromoted {
        /// Promoted candidate ID.
        candidate_id: CandidateId,
        /// Newly created frame ID.
        frame_id: FrameId,
        /// Event timestamp.
        at: Timestamp,
    },
    /// The 3-way router abstained on an ambiguous turn.
    TurnAbstained {
        /// Turn ID.
        turn_id: TurnId,
        /// Human-readable ambiguity reason.
        reason: String,
        /// Event timestamp.
        at: Timestamp,
    },
    /// MCKP context packing selected tiers under a token budget.
    ContextPacked {
        /// Token budget ceiling.
        budget_tokens: usize,
        /// Actual tokens allocated.
        used_tokens: usize,
        /// Number of frames packed.
        frame_count: usize,
        /// Event timestamp.
        at: Timestamp,
    },
}

/// Top-level configuration for [`crate::engine::FocusEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusConfig {
    /// ACT-R base-level decay and spreading activation parameters.
    pub activation: ActivationConfig,
    /// Grosz & Sidner stack + Sticky-CRP 3-way routing parameters.
    pub router: RouterConfig,
    /// MCKP 4-tier context packing parameters.
    pub packer: PackerConfig,
    /// Maximum recent turns retained per [`FocusFrame`] (default `16`).
    pub max_recent_turns_per_frame: usize,
    /// Maximum audit events retained in [`FocusSnapshot`] (default `512`).
    pub max_events: usize,
}

impl Default for FocusConfig {
    fn default() -> Self {
        Self {
            activation: ActivationConfig::default(),
            router: RouterConfig::default(),
            packer: PackerConfig::default(),
            max_recent_turns_per_frame: 16,
            max_events: 512,
        }
    }
}

/// Serializable, deterministic snapshot of a scoped [`crate::engine::FocusEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusSnapshot {
    /// Snapshot schema version for forward-compatible persistence.
    pub schema_version: u32,
    /// Multi-tenant scope identifier.
    pub scope: ScopeId,
    /// Engine configuration captured alongside state.
    pub config: FocusConfig,
    /// All registered frames.
    pub frames: Vec<FocusFrame>,
    /// All registered steps across frames.
    pub steps: Vec<FocusStep>,
    /// Directed `Precedence` and `Dominance` edges.
    pub edges: Vec<FocusEdge>,
    /// Ordered focus stack from bottom `[0]` to currently active top `[len - 1]`.
    pub stack: Vec<FrameId>,
    /// Unpromoted provisional candidate threads.
    pub candidates: Vec<CandidateFrame>,
    /// Bounded audit event log.
    pub events: Vec<FocusEvent>,
    /// Last activity timestamp observed in this scope.
    pub last_active_at: Option<Timestamp>,
    /// Monotonic turn sequence counter for deterministic ID generation.
    pub turn_seq: u64,
}

impl FocusSnapshot {
    /// Current snapshot schema version.
    pub const SCHEMA_VERSION: u32 = 1;
}

/// Errors returned by `bunyan-focus` operations and storage ports.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FocusError {
    /// Referenced [`FocusFrame`] does not exist in this scope.
    #[error("focus frame not found: {0}")]
    FrameNotFound(FrameId),
    /// Referenced [`FocusStep`] does not exist in this scope.
    #[error("focus step not found: {0}")]
    StepNotFound(StepId),
    /// Referenced [`CandidateFrame`] does not exist in this scope.
    #[error("candidate frame not found: {0}")]
    CandidateNotFound(CandidateId),
    /// Duplicate identifier registered where uniqueness is required.
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),
    /// Adding an edge would introduce a cycle inside the `Precedence` or `Dominance` DAG.
    #[error("cycle detected in {kind} DAG: {path:?}")]
    CycleDetected {
        /// Which DAG rejected the edge.
        kind: EdgeKind,
        /// Nodes forming the cycle.
        path: Vec<NodeRef>,
    },
    /// Invalid edge structure (e.g. `Dominance` targeting a step, or missing endpoints).
    #[error("invalid DAG edge: {0}")]
    InvalidEdge(String),
    /// Invalid engine, activation, router, or packer configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// Invalid input or illegal lifecycle transition.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Persistence backend failure (`sqlite` or custom [`crate::engine::FocusStore`]).
    #[error("storage error: {0}")]
    Storage(String),
}

pub(crate) fn extract_title_keywords(title: &str) -> BTreeSet<String> {
    title
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|tok| {
            tok.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|tok| tok.len() >= 2 && !is_stopword(tok))
        .collect()
}

pub(crate) fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "by"
            | "for"
            | "from"
            | "has"
            | "have"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "of"
            | "on"
            | "or"
            | "our"
            | "that"
            | "the"
            | "their"
            | "then"
            | "this"
            | "to"
            | "was"
            | "we"
            | "with"
    )
}
