//! Hexagonal scoring and candidate-signal ports for `bunyan-focus`.
//!
//! Keeps the domain core strictly zero-I/O while supporting three distinct caller
//! modes behind [`TurnScorer`]:
//!
//! 1. **Built-in lexical mode ([`LexicalTurnScorer`]):** Okapi `BM25` + query
//!    token coverage + exponential recency decay.
//! 2. **Caller-supplied embeddings ([`EmbeddingTurnScorer`]):** Dense cosine
//!    similarity (and/or precomputed pair overrides) blended with lexical signal.
//! 3. **Typed classifier mode ([`ClassifierTurnScorer`]):** Adapter for
//!    structured multi-class outputs such as `TypeSafe` `Choice` / `Score`
//!    results (`frame_probs` + `new_topic_prob` + `confidence`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::frame::{FocusFrame, FrameId, Timestamp, TurnId, TurnRecord, is_stopword};

/// Per-frame relevance breakdown produced by a [`TurnScorer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameTurnScore {
    /// Candidate frame evaluated against the incoming turn.
    pub frame_id: FrameId,
    /// Combined affinity score in `[0.0, 1.0]` consumed by [`crate::router`].
    pub affinity: f64,
    /// Deterministic lexical `BM25` + coverage sub-score in `[0.0, 1.0]`.
    pub lexical: f64,
    /// Exponential recency decay factor in `[0.0, 1.0]`.
    pub recency: f64,
    /// Optional semantic similarity from embeddings or classifier in `[0.0, 1.0]`.
    pub semantic: Option<f64>,
}

/// Hexagonal port scoring an incoming [`TurnRecord`] against candidate [`FocusFrame`]s.
pub trait TurnScorer {
    /// Returns one [`FrameTurnScore`] per frame in `frames`.
    fn score_turn(
        &self,
        turn: &TurnRecord,
        frames: &[&FocusFrame],
        now: Timestamp,
    ) -> Vec<FrameTurnScore>;

    /// Optional `[0.0, 1.0]` signal indicating how strongly the turn introduces a
    /// brand-new topic (used by typed classifiers such as `ClassifierTurnScorer`).
    fn new_topic_hint(&self, _turn: &TurnRecord, _frames: &[&FocusFrame]) -> Option<f64> {
        None
    }
}

/// Mode 1: Pure zero-I/O deterministic `BM25` + coverage + recency turn scorer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexicalTurnScorer {
    /// Okapi `BM25` term-frequency saturation parameter `k1` (default `1.2`).
    pub bm25_k1: f64,
    /// Okapi `BM25` document-length normalization `b` (default `0.75`).
    pub bm25_b: f64,
    /// Recency decay timescale in seconds (default `3600.0`).
    pub recency_tau_secs: f64,
    /// Weight on lexical relevance when lexical match is non-zero (default `0.85`).
    pub lexical_weight: f64,
    /// Maximum affinity assigned solely by recency when lexical overlap is `0.0`
    /// so unrelated offshoots never hijack the active frame (default `0.04`).
    pub zero_overlap_recency_cap: f64,
}

impl Default for LexicalTurnScorer {
    fn default() -> Self {
        Self {
            bm25_k1: 1.2,
            bm25_b: 0.75,
            recency_tau_secs: 3_600.0,
            lexical_weight: 0.85,
            zero_overlap_recency_cap: 0.04,
        }
    }
}

impl LexicalTurnScorer {
    /// Creates a [`LexicalTurnScorer`] with calibrated Okapi `BM25` defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

impl TurnScorer for LexicalTurnScorer {
    fn score_turn(
        &self,
        turn: &TurnRecord,
        frames: &[&FocusFrame],
        now: Timestamp,
    ) -> Vec<FrameTurnScore> {
        if frames.is_empty() {
            return Vec::new();
        }

        let query_tokens = tokenize_turn(turn);
        let docs: Vec<BTreeMap<String, f64>> =
            frames.iter().map(|f| build_frame_term_freq(f)).collect();
        let doc_lens: Vec<f64> = docs.iter().map(|tf| tf.values().sum::<f64>()).collect();
        #[expect(clippy::cast_precision_loss)]
        let n_docs = frames.len() as f64;
        let avg_dl = (doc_lens.iter().sum::<f64>() / n_docs).max(1.0);

        let mut df: BTreeMap<String, usize> = BTreeMap::new();
        for q in query_tokens.iter().collect::<BTreeSet<_>>() {
            let count = docs.iter().filter(|tf| tf.contains_key(q.as_str())).count();
            df.insert(q.clone(), count);
        }

        let unique_query: BTreeSet<&str> = query_tokens.iter().map(String::as_str).collect();
        let tau = self.recency_tau_secs.max(1.0);

        frames
            .iter()
            .enumerate()
            .map(|(idx, frame)| {
                let tf = &docs[idx];
                let dl = doc_lens[idx];
                let mut bm25_sum = 0.0;
                let mut matched = 0_usize;

                for term in &unique_query {
                    let freq = tf.get(*term).copied().unwrap_or(0.0);
                    if freq > 0.0 {
                        matched += 1;
                        #[expect(clippy::cast_precision_loss)]
                        let df_t = df.get(*term).copied().unwrap_or(0) as f64;
                        let idf = ((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0).ln().max(0.1);
                        let denom =
                            freq + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avg_dl));
                        let numer = freq * (self.bm25_k1 + 1.0);
                        bm25_sum += idf * (numer / denom.max(1e-9));
                    }
                }

                let bm25_norm = if bm25_sum > 0.0 {
                    bm25_sum / (bm25_sum + 2.0)
                } else {
                    0.0
                };
                let coverage = if unique_query.is_empty() {
                    0.0
                } else {
                    #[expect(clippy::cast_precision_loss)]
                    {
                        (matched as f64) / (unique_query.len() as f64)
                    }
                };
                let lexical = (0.55 * bm25_norm + 0.45 * coverage).clamp(0.0, 1.0);
                let elapsed = now.elapsed_secs(frame.updated_at);
                let recency = (-elapsed / tau).exp().clamp(0.0, 1.0);

                let w = self.lexical_weight.clamp(0.0, 1.0);
                let affinity = (lexical * (w + (1.0 - w) * recency)
                    + (1.0 - lexical) * recency * self.zero_overlap_recency_cap)
                    .clamp(0.0, 1.0);

                FrameTurnScore {
                    frame_id: frame.id.clone(),
                    affinity,
                    lexical,
                    recency,
                    semantic: None,
                }
            })
            .collect()
    }
}

/// Mode 2: Caller-supplied dense embeddings and/or precomputed similarity map,
/// falling back cleanly to [`LexicalTurnScorer`] when embeddings are absent.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingTurnScorer {
    /// Lexical fallback scorer used whenever vectors are absent or blended.
    pub lexical: LexicalTurnScorer,
    /// Weight on semantic cosine similarity vs lexical+recency (`default = 0.75`).
    pub semantic_weight: f64,
    /// Optional explicit similarity overrides `(TurnId, FrameId) -> [0, 1]`.
    pub precomputed: BTreeMap<(TurnId, FrameId), f64>,
}

impl Default for EmbeddingTurnScorer {
    fn default() -> Self {
        Self {
            lexical: LexicalTurnScorer::default(),
            semantic_weight: 0.75,
            precomputed: BTreeMap::new(),
        }
    }
}

impl EmbeddingTurnScorer {
    /// Creates an [`EmbeddingTurnScorer`] with default `0.75` semantic weighting.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the semantic blend weight in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_semantic_weight(mut self, semantic_weight: f64) -> Self {
        self.semantic_weight = semantic_weight.clamp(0.0, 1.0);
        self
    }

    /// Registers a precomputed `[0.0, 1.0]` similarity score for a `(turn, frame)` pair.
    #[must_use]
    pub fn with_precomputed(
        mut self,
        turn_id: impl Into<TurnId>,
        frame_id: impl Into<FrameId>,
        score: f64,
    ) -> Self {
        self.precomputed
            .insert((turn_id.into(), frame_id.into()), score.clamp(0.0, 1.0));
        self
    }
}

impl TurnScorer for EmbeddingTurnScorer {
    fn score_turn(
        &self,
        turn: &TurnRecord,
        frames: &[&FocusFrame],
        now: Timestamp,
    ) -> Vec<FrameTurnScore> {
        let mut base = self.lexical.score_turn(turn, frames, now);
        let sw = self.semantic_weight.clamp(0.0, 1.0);

        for (score, frame) in base.iter_mut().zip(frames.iter()) {
            let sem = self
                .precomputed
                .get(&(turn.id.clone(), frame.id.clone()))
                .copied()
                .or_else(|| {
                    let t_emb = turn.embedding.as_deref()?;
                    let f_emb = frame.embedding.as_deref()?;
                    cosine_similarity(t_emb, f_emb).map(|c| c.clamp(0.0, 1.0))
                });

            if let Some(sem_val) = sem {
                score.semantic = Some(sem_val);
                score.affinity = (sw * sem_val + (1.0 - sw) * score.affinity).clamp(0.0, 1.0);
            }
        }
        base
    }
}

/// Structured probabilistic prediction compatible with typed classifier
/// outputs (e.g. `Choice` over existing frames plus `Score` confidence / new-topic prob).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierScore {
    /// Probability distribution across candidate existing frames.
    pub frame_probs: BTreeMap<FrameId, f64>,
    /// Classifier probability `[0.0, 1.0]` that the turn starts a new topic.
    pub new_topic_prob: f64,
    /// Classifier confidence `[0.0, 1.0]` weighting classifier vs lexical fallback.
    pub confidence: f64,
    /// Optional explanation string for audit inspection.
    pub rationale: Option<String>,
}

impl ClassifierScore {
    /// Constructs a normalized [`ClassifierScore`].
    pub fn new(frame_probs: BTreeMap<FrameId, f64>, new_topic_prob: f64, confidence: f64) -> Self {
        Self {
            frame_probs,
            new_topic_prob: new_topic_prob.clamp(0.0, 1.0),
            confidence: confidence.clamp(0.0, 1.0),
            rationale: None,
        }
    }

    /// Attaches an audit rationale string.
    #[must_use]
    pub fn with_rationale(mut self, rationale: impl Into<String>) -> Self {
        self.rationale = Some(rationale.into());
        self
    }
}

/// Hexagonal port for external or deterministic typed turn classifiers.
pub trait TurnClassifier {
    /// Returns a structured [`ClassifierScore`] for `turn`, or `None` to fall back
    /// purely to [`LexicalTurnScorer`].
    fn classify(&self, turn: &TurnRecord, frames: &[&FocusFrame]) -> Option<ClassifierScore>;
}

/// Deterministic in-memory [`TurnClassifier`] mapping [`TurnId`]s to caller-provided
/// [`ClassifierScore`] predictions.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct TableTurnClassifier {
    entries: BTreeMap<TurnId, ClassifierScore>,
}

impl TableTurnClassifier {
    /// Creates an empty lookup classifier.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a prediction for `turn_id`.
    #[must_use]
    pub fn with_entry(mut self, turn_id: impl Into<TurnId>, score: ClassifierScore) -> Self {
        self.entries.insert(turn_id.into(), score);
        self
    }
}

impl TurnClassifier for TableTurnClassifier {
    fn classify(&self, turn: &TurnRecord, _frames: &[&FocusFrame]) -> Option<ClassifierScore> {
        self.entries.get(&turn.id).cloned()
    }
}

/// Mode 3: Adapts any [`TurnClassifier`] into a [`TurnScorer`] blended with [`LexicalTurnScorer`].
#[derive(Debug, Clone)]
pub struct ClassifierTurnScorer<C> {
    /// Underlying typed classifier.
    pub classifier: C,
    /// Lexical baseline blended according to `1.0 - confidence`.
    pub lexical: LexicalTurnScorer,
}

impl<C: TurnClassifier> ClassifierTurnScorer<C> {
    /// Wraps `classifier` with default [`LexicalTurnScorer`] fallback.
    pub fn new(classifier: C) -> Self {
        Self {
            classifier,
            lexical: LexicalTurnScorer::default(),
        }
    }
}

impl<C: TurnClassifier> TurnScorer for ClassifierTurnScorer<C> {
    fn score_turn(
        &self,
        turn: &TurnRecord,
        frames: &[&FocusFrame],
        now: Timestamp,
    ) -> Vec<FrameTurnScore> {
        let mut scores = self.lexical.score_turn(turn, frames, now);
        if let Some(cls) = self.classifier.classify(turn, frames) {
            let conf = cls.confidence.clamp(0.0, 1.0);
            for (score, frame) in scores.iter_mut().zip(frames.iter()) {
                let p = cls
                    .frame_probs
                    .get(&frame.id)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                score.semantic = Some(p);
                score.affinity = (conf * p + (1.0 - conf) * score.affinity).clamp(0.0, 1.0);
            }
        }
        scores
    }

    fn new_topic_hint(&self, turn: &TurnRecord, frames: &[&FocusFrame]) -> Option<f64> {
        self.classifier
            .classify(turn, frames)
            .map(|cls| (cls.new_topic_prob * cls.confidence).clamp(0.0, 1.0))
    }
}

/// Signals extracted from an incoming turn to guide candidate creation & promotion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateSignal {
    /// Clean title synthesized if this turn becomes a [`crate::frame::CandidateFrame`].
    pub suggested_title: String,
    /// Normalized non-stopword tokens extracted from turn text and tags.
    pub keywords: BTreeSet<String>,
    /// True when explicit topic-switch phrasing was detected (e.g. `"by the way"`).
    pub explicit_switch_cue: bool,
    /// True when explicit topic-return phrasing was detected (e.g. `"back to"`).
    pub explicit_return_cue: bool,
    /// Number of distinct informative content tokens in the turn.
    pub content_token_count: usize,
}

/// Port extracting provisional topic cues and candidate metadata from turns.
pub trait CandidateSignalExtractor {
    /// Extracts a [`CandidateSignal`] from `turn`.
    fn extract(&self, turn: &TurnRecord) -> CandidateSignal;
}

/// Deterministic zero-I/O [`CandidateSignalExtractor`] using lexical cues and token counts.
#[derive(Debug, Default, Clone, Copy)]
pub struct HeuristicCandidateExtractor;

impl HeuristicCandidateExtractor {
    /// Creates a new [`HeuristicCandidateExtractor`].
    pub const fn new() -> Self {
        Self
    }
}

impl CandidateSignalExtractor for HeuristicCandidateExtractor {
    fn extract(&self, turn: &TurnRecord) -> CandidateSignal {
        let lower = turn.text.to_ascii_lowercase();
        let explicit_switch_cue = [
            "by the way",
            "switching to",
            "separate topic",
            "new topic",
            "side note",
            "unrelated",
            "off-topic",
        ]
        .iter()
        .any(|cue| lower.contains(cue));

        let explicit_return_cue = ["back to", "returning to", "resuming"]
            .iter()
            .any(|cue| lower.contains(cue));

        let mut tokens = tokenize(&turn.text);
        for tag in &turn.tags {
            tokens.extend(tokenize(tag));
        }
        let keywords: BTreeSet<String> = tokens.into_iter().collect();
        let content_token_count = keywords.len();

        let title_words: Vec<&str> = turn.text.split_whitespace().take(6).collect();
        let suggested_title = if title_words.is_empty() {
            format!("Thread {}", turn.id)
        } else {
            title_words.join(" ")
        };

        CandidateSignal {
            suggested_title,
            keywords,
            explicit_switch_cue,
            explicit_return_cue,
            content_token_count,
        }
    }
}

/// Computes cosine similarity in `[-1.0, 1.0]` for two equal-length non-zero slices.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        None
    } else {
        Some((dot / denom).clamp(-1.0, 1.0))
    }
}

/// Tokenizes text into normalized lowercase tokens (`len >= 2`), dropping stopwords.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|tok| {
            tok.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|tok| tok.len() >= 2 && !is_stopword(tok))
        .collect()
}

fn tokenize_turn(turn: &TurnRecord) -> Vec<String> {
    let mut out = tokenize(&turn.text);
    for tag in &turn.tags {
        out.extend(tokenize(tag));
    }
    out
}

fn build_frame_term_freq(frame: &FocusFrame) -> BTreeMap<String, f64> {
    let mut tf: BTreeMap<String, f64> = BTreeMap::new();
    for tok in tokenize(&frame.title) {
        *tf.entry(tok).or_insert(0.0) += 2.0;
    }
    for kw in &frame.keywords {
        for tok in tokenize(kw) {
            *tf.entry(tok).or_insert(0.0) += 2.0;
        }
    }
    for tok in tokenize(&frame.summary) {
        *tf.entry(tok).or_insert(0.0) += 1.0;
    }
    for constraint in &frame.constraints {
        for tok in tokenize(constraint) {
            *tf.entry(tok).or_insert(0.0) += 1.0;
        }
    }
    for turn in &frame.recent_turns {
        for tok in tokenize_turn(turn) {
            *tf.entry(tok).or_insert(0.0) += 0.6;
        }
    }
    tf
}
