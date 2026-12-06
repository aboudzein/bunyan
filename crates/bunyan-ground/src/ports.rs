//! Hexagonal extractor, pair-scoring, and predicate-matching ports plus
//! deterministic zero-I/O baseline implementations.
//!
//! Following Bunyan's hexagonal architecture, the core grounding engine never
//! embeds an LLM HTTP client or local neural weights. Callers plug in their
//! own extractors, embedding scorers, or schema retrievers behind three pure
//! traits, or run with [`DeterministicStubExtractor`], [`LexicalPairScorer`],
//! and [`LexicalPredicateMatcher`] for offline deterministic execution and
//! testing.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::mention::{
    EntityId, EntityType, ExternalKey, Mention, MentionId, Polarity, RawClaim, RawTemporalExpr,
    ScopeId, Timestamp,
};
use crate::predicate::AttributeSpec;

/// Summary profile of a candidate entity passed to [`PairScorer::score_pair`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateProfile {
    /// Canonical entity ID.
    pub entity_id: EntityId,
    /// Canonical display name.
    pub canonical_name: String,
    /// Entity kind.
    pub entity_type: EntityType,
    /// Known surface aliases accumulated across mentions.
    pub aliases: BTreeSet<String>,
    /// Deterministic external keys bound to this entity.
    pub external_keys: Vec<ExternalKey>,
    /// Known context neighbor node names.
    pub context_neighbors: BTreeSet<String>,
    /// Combined context prose snippets from attached mentions.
    pub context_text: String,
}

/// Output of [`PairScorer::score_pair`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairScore {
    /// Probability in `[0.0, 1.0]` that `mention` refers to the candidate entity.
    pub text_similarity: f64,
    /// Brief diagnostic rationale explaining what drove the score.
    pub rationale: String,
}

/// Output of [`PredicateMatcher::match_predicate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredicateMatch {
    /// Matched attribute index or canonical key name.
    pub attribute_key: String,
    /// Semantic similarity score in `[0.0, 1.0]` before domain/range adjustment.
    pub semantic_score: f64,
}

/// Port for extracting typed [`Mention`]s and [`RawClaim`]s from raw text.
pub trait MentionExtractor {
    /// Parses `text` inside `scope` at UTC `observed_at`.
    fn extract(
        &self,
        scope: &ScopeId,
        text: &str,
        observed_at: Timestamp,
        source_ref: &str,
    ) -> (Vec<Mention>, Vec<RawClaim>);
}

/// Port for scoring lexical/semantic match probability between a [`Mention`]
/// and an existing candidate entity.
pub trait PairScorer {
    /// Computes match probability in `[0.0, 1.0]`.
    fn score_pair(&self, mention: &Mention, candidate: &CandidateProfile) -> PairScore;
}

/// Port for matching an open-schema predicate + definition against the live
/// attribute registry during **EDC Stage 3 (Canonicalize)**.
pub trait PredicateMatcher {
    /// Returns the best matching attribute from `registry`, if any.
    fn match_predicate(
        &self,
        raw_predicate: &str,
        definition: &str,
        subject_type: &EntityType,
        registry: &[AttributeSpec],
    ) -> Option<PredicateMatch>;
}

/// Zero-I/O baseline [`PairScorer`] combining exact/normalized alias match,
/// token Jaccard, character trigram Dice, context overlap, and environment
/// collision safeguards.
#[derive(Debug, Clone, Default)]
pub struct LexicalPairScorer;

impl LexicalPairScorer {
    /// Creates a new [`LexicalPairScorer`].
    pub const fn new() -> Self {
        Self
    }
}

impl PairScorer for LexicalPairScorer {
    fn score_pair(&self, mention: &Mention, candidate: &CandidateProfile) -> PairScore {
        let m_norm = normalize_surface(&mention.surface);
        let c_norm = normalize_surface(&candidate.canonical_name);

        let exact_alias = m_norm == c_norm
            || candidate
                .aliases
                .iter()
                .any(|a| normalize_surface(a) == m_norm);

        let mut alias_tokens = tokenize(&candidate.canonical_name);
        for a in &candidate.aliases {
            alias_tokens.extend(tokenize(a));
        }
        let m_tokens = tokenize(&mention.surface);
        let tok_jacc = jaccard_sets(&m_tokens, &alias_tokens);
        let best_char = candidate
            .aliases
            .iter()
            .chain(std::iter::once(&candidate.canonical_name))
            .map(|a| trigram_dice(&mention.surface, a))
            .fold(0.0_f64, f64::max);

        let m_ctx = tokenize(&mention.context_text);
        let c_ctx = tokenize(&candidate.context_text);
        let ctx_jacc = jaccard_sets(&m_ctx, &c_ctx);

        let mut score = if exact_alias {
            0.92 + 0.08 * ctx_jacc
        } else {
            0.50 * tok_jacc + 0.35 * best_char + 0.15 * ctx_jacc
        };

        // Guard against classic lexical traps such as `checkout-prod` vs `checkout-demo`
        // or `sandbox endpoint` vs `production API`.
        let m_env = detect_env_bucket(&mention.surface, &mention.context_text);
        let c_env = detect_env_bucket(&candidate.canonical_name, &candidate.context_text);
        if let (Some(me), Some(ce)) = (m_env, c_env)
            && me != ce
        {
            score = score.min(0.12);
            return PairScore {
                text_similarity: score,
                rationale: format!("environment clash guard ({me} vs {ce}) capped lexical score"),
            };
        }

        if !mention.entity_type.is_compatible(candidate.entity_type) {
            score = 0.0;
        }

        PairScore {
            text_similarity: score.clamp(0.0, 1.0),
            rationale: if exact_alias {
                format!("exact normalized surface/alias match '{m_norm}'")
            } else {
                format!("lexical tok={tok_jacc:.2}, tri={best_char:.2}, ctx={ctx_jacc:.2}")
            },
        }
    }
}

/// Deterministic lookup-backed [`PairScorer`] for controlled benchmarks and tests.
///
/// Checks explicit `(mention_surface_or_id, candidate_name_or_id)` overrides first,
/// falling back to [`LexicalPairScorer`] for pairs without overrides.
#[derive(Debug, Clone, Default)]
pub struct DeterministicStubScorer {
    overrides: BTreeMap<(String, String), f64>,
    fallback: LexicalPairScorer,
}

impl DeterministicStubScorer {
    /// Creates an empty [`DeterministicStubScorer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a deterministic match probability override in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_override(
        mut self,
        mention_key: impl Into<String>,
        candidate_key: impl Into<String>,
        score: f64,
    ) -> Self {
        self.overrides.insert(
            (
                mention_key.into().trim().to_ascii_lowercase(),
                candidate_key.into().trim().to_ascii_lowercase(),
            ),
            score.clamp(0.0, 1.0),
        );
        self
    }
}

impl PairScorer for DeterministicStubScorer {
    fn score_pair(&self, mention: &Mention, candidate: &CandidateProfile) -> PairScore {
        let m_keys = [
            mention.id.as_str().to_ascii_lowercase(),
            mention.surface.trim().to_ascii_lowercase(),
        ];
        let mut c_keys = vec![
            candidate.entity_id.as_str().to_ascii_lowercase(),
            candidate.canonical_name.trim().to_ascii_lowercase(),
        ];
        c_keys.extend(
            candidate
                .aliases
                .iter()
                .map(|a| a.trim().to_ascii_lowercase()),
        );

        for mk in &m_keys {
            for ck in &c_keys {
                if let Some(&val) = self.overrides.get(&(mk.clone(), ck.clone())) {
                    return PairScore {
                        text_similarity: val,
                        rationale: format!("deterministic stub override ({mk}, {ck}) = {val:.3}"),
                    };
                }
            }
        }
        self.fallback.score_pair(mention, candidate)
    }
}

/// Zero-I/O rule-based [`MentionExtractor`] for simple single-sentence ingestion.
///
/// Recognizes explicit `kind:value` external keys (`github_repo:...`,
/// `deploy_env:...`, `k8s_uid:...`, `arn:...`), negation/speculation polarity
/// cues, and relative UTC temporal phrases without network calls.
#[derive(Debug, Clone, Default)]
pub struct DeterministicStubExtractor;

impl DeterministicStubExtractor {
    /// Creates a new [`DeterministicStubExtractor`].
    pub const fn new() -> Self {
        Self
    }
}

impl MentionExtractor for DeterministicStubExtractor {
    fn extract(
        &self,
        scope: &ScopeId,
        text: &str,
        observed_at: Timestamp,
        source_ref: &str,
    ) -> (Vec<Mention>, Vec<RawClaim>) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let lower = trimmed.to_ascii_lowercase();
        let polarity = detect_polarity(&lower);
        let temporal = detect_temporal_phrase(&lower);

        let mut keys = Vec::new();
        for tok in trimmed.split_whitespace() {
            let clean =
                tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ')' | '(' | '"' | '\''));
            for kind in ["github_repo", "deploy_env", "k8s_uid", "arn", "service_id"] {
                if let Some(val) = clean.strip_prefix(&format!("{kind}:"))
                    && !val.is_empty()
                {
                    keys.push(ExternalKey::exclusive(kind, val));
                }
            }
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let surface = tokens
            .first()
            .copied()
            .unwrap_or("unknown")
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != ':')
            .to_owned();
        let entity_type = infer_entity_type(&lower, &keys);
        let mention_id = MentionId::new(format!(
            "m-{}-{}",
            observed_at.as_secs(),
            stable_hash(trimmed)
        ));

        let mut mention = Mention::new(
            mention_id.clone(),
            scope.clone(),
            if surface.is_empty() {
                "entity".to_owned()
            } else {
                surface
            },
            entity_type,
            observed_at,
        )
        .with_context_text(trimmed)
        .with_source_ref(source_ref);
        for key in keys {
            mention = mention.with_external_key(key);
        }

        let mut claims = Vec::new();
        if let Some((pred, obj)) = extract_simple_predicate_object(&lower, &tokens) {
            let mut claim = RawClaim::new(
                format!("rc-{}-{}", observed_at.as_secs(), stable_hash(trimmed)),
                scope.clone(),
                mention_id,
                pred,
                obj,
                observed_at,
            )
            .with_polarity(polarity)
            .with_source_ref(source_ref);
            if let Some(expr) = temporal {
                claim = claim.with_temporal(expr);
            }
            claims.push(claim);
        }

        (vec![mention], claims)
    }
}

/// Zero-I/O [`PredicateMatcher`] aligning predicates and definitions against the
/// live [`AttributeSpec`] registry via normalized token and alias similarity.
#[derive(Debug, Clone, Default)]
pub struct LexicalPredicateMatcher;

impl LexicalPredicateMatcher {
    /// Creates a new [`LexicalPredicateMatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl PredicateMatcher for LexicalPredicateMatcher {
    fn match_predicate(
        &self,
        raw_predicate: &str,
        definition: &str,
        subject_type: &EntityType,
        registry: &[AttributeSpec],
    ) -> Option<PredicateMatch> {
        let pred_norm = normalize_surface(raw_predicate);
        let query_tokens = tokenize(&format!("{raw_predicate} {definition}"));

        let mut best: Option<PredicateMatch> = None;
        for spec in registry {
            let key_norm = normalize_surface(spec.key.as_str());
            let mut semantic = if pred_norm == key_norm
                || spec
                    .aliases
                    .iter()
                    .any(|a| normalize_surface(a) == pred_norm)
            {
                0.98
            } else {
                let mut spec_tokens = tokenize(spec.key.as_str());
                spec_tokens.extend(tokenize(&spec.description));
                for alias in &spec.aliases {
                    spec_tokens.extend(tokenize(alias));
                }
                let jacc = jaccard_sets(&query_tokens, &spec_tokens);
                let alias_dice = spec
                    .aliases
                    .iter()
                    .chain(std::iter::once(&spec.key.as_str().to_owned()))
                    .map(|a| trigram_dice(raw_predicate, a))
                    .fold(0.0_f64, f64::max);
                (0.65 * jacc + 0.35 * alias_dice).clamp(0.0, 0.95)
            };

            // Reward matching domain type slightly during candidate selection while
            // letting Stage 3 apply the exact 0.6 * sem + 0.4 * compat formula.
            if !spec.domain_types.is_empty()
                && !matches!(subject_type, EntityType::Unknown)
                && !spec.domain_types.contains(subject_type)
            {
                semantic *= 0.85;
            }

            let replace = best
                .as_ref()
                .is_none_or(|cur| semantic > cur.semantic_score);
            if replace && semantic > 0.0 {
                best = Some(PredicateMatch {
                    attribute_key: spec.key.as_str().to_owned(),
                    semantic_score: semantic,
                });
            }
        }

        best
    }
}

pub(crate) fn normalize_surface(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .replace(['_', '-', '/'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn tokenize(raw: &str) -> BTreeSet<String> {
    raw.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) fn jaccard_sets(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    if union == 0 {
        0.0
    } else {
        #[expect(clippy::cast_precision_loss)]
        {
            (inter as f64) / (union as f64)
        }
    }
}

fn trigrams(raw: &str) -> BTreeSet<String> {
    let clean: String = raw
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect();
    let chars: Vec<char> = clean.chars().collect();
    if chars.len() < 3 {
        let mut set = BTreeSet::new();
        if !clean.trim().is_empty() {
            set.insert(clean.trim().to_owned());
        }
        return set;
    }
    chars.windows(3).map(|w| w.iter().collect()).collect()
}

fn trigram_dice(a: &str, b: &str) -> f64 {
    let ta = trigrams(a);
    let tb = trigrams(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count();
    #[expect(clippy::cast_precision_loss)]
    {
        (2.0 * inter as f64) / ((ta.len() + tb.len()) as f64)
    }
}

fn detect_env_bucket(surface: &str, context: &str) -> Option<&'static str> {
    let tokens = tokenize(&format!("{surface} {context}"));
    let has_prod = tokens.contains("prod") || tokens.contains("production");
    let has_demo = tokens.contains("demo")
        || tokens.contains("sandbox")
        || tokens.contains("staging")
        || tokens.contains("dev")
        || tokens.contains("test");
    match (has_prod, has_demo) {
        (true, false) => Some("production"),
        (false, true) => Some("non_production"),
        _ => None,
    }
}

fn detect_polarity(lower: &str) -> Polarity {
    const SPECULATE_CUES: [&str; 6] = [
        "might ",
        "maybe ",
        "possibly ",
        "considering ",
        "could ",
        "rumor ",
    ];
    const RETRACT_CUES: [&str; 7] = [
        "not on ",
        "anymore",
        "dropped ",
        "stopped using ",
        "decommissioned ",
        "migrated off ",
        "removed ",
    ];
    if SPECULATE_CUES.iter().any(|c| lower.contains(c)) {
        return Polarity::Speculate;
    }
    if RETRACT_CUES.iter().any(|c| lower.contains(c)) {
        return Polarity::Retract;
    }
    Polarity::Assert
}

fn detect_temporal_phrase(lower: &str) -> Option<RawTemporalExpr> {
    for phrase in ["yesterday", "today", "tomorrow"] {
        if lower.contains(phrase) {
            return Some(RawTemporalExpr::relative(phrase));
        }
    }
    if let Some(idx) = lower.find("until ") {
        let rest = lower[idx..]
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        return Some(RawTemporalExpr::relative(rest));
    }
    if let Some(idx) = lower.find("last ") {
        let rest = lower[idx..]
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        return Some(RawTemporalExpr::relative(rest));
    }
    None
}

fn infer_entity_type(lower: &str, keys: &[ExternalKey]) -> EntityType {
    if keys.iter().any(|k| k.kind == "github_repo") {
        return EntityType::Repository;
    }
    if keys.iter().any(|k| k.kind == "deploy_env") {
        return EntityType::Environment;
    }
    if lower.contains("service") || lower.contains("api") || lower.contains("gateway") {
        return EntityType::Service;
    }
    if lower.contains("engineer") || lower.contains("developer") {
        return EntityType::Person;
    }
    EntityType::Unknown
}

fn extract_simple_predicate_object(lower: &str, tokens: &[&str]) -> Option<(String, String)> {
    const VERBS: [(&str, &str); 6] = [
        ("migrated off", "migrated off"),
        ("runs on", "runs on"),
        ("deployed on", "deployed on"),
        ("dropped", "dropped"),
        ("released", "released"),
        ("owns", "owns"),
    ];
    for (needle, pred) in VERBS {
        if let Some(pos) = lower.find(needle) {
            let after = lower[pos + needle.len()..].trim();
            let obj = after
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '-' && c != '_');
            if !obj.is_empty() {
                return Some((pred.to_owned(), obj.to_owned()));
            }
        }
    }
    if tokens.len() >= 3 {
        let last = tokens
            .last()
            .copied()
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '-' && c != '_');
        if !last.is_empty() {
            return Some((tokens[1].to_ascii_lowercase(), last.to_owned()));
        }
    }
    None
}

fn stable_hash(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
