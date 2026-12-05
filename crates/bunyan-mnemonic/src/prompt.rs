//! Elaborative interrogation ports and a deterministic offline engine.
//!
//! Spaced repetition tells us *when* to ask; cognitive science tells us *what*
//! to ask. Mere definition recall ("What does X stand for?") breeds shallow
//! verbal familiarity. **Elaborative interrogation** (Pressley et al., 1987;
//! Dunlosky et al., 2013) forces the learner to explain:
//!
//! - **Why** the mechanism works (`PromptStyle::WhyItWorks`),
//! - **How** it differs from a related neighbor (`PromptStyle::ContrastWithNeighbor`),
//! - **Where** its assumptions fail (`PromptStyle::WhereItBreaks`), or
//! - **How** it applies to a concrete failure scenario (`PromptStyle::ApplyToScenario`).
//!
//! This module defines clean hexagonal ports ([`ConceptDistiller`] and
//! [`RecallEvaluator`]) so callers can plug in an LLM, a rule-based grader, or
//! an interactive human UI without coupling `bunyan-mnemonic` to any network or
//! model SDK. It ships with [`DeterministicPromptEngine`], a zero-I/O reference
//! implementation used in unit tests and the 30-day walkthrough example.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::concept::{Concept, ConceptId, LinkKind, SourceRef};
use crate::fsrs::Rating;
use crate::graph::LocalNeighborhood;

/// Errors returned by distillation or recall-evaluation adapters.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PromptError {
    /// Caller supplied empty text where substantive content was required.
    #[error("input text cannot be empty")]
    EmptyInput,

    /// Adapter-specific failure (for example, malformed model output or timeout).
    #[error("prompt adapter failed: {0}")]
    Backend(String),
}

/// Raw reading excerpt or note submitted for atomic concept distillation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillRequest {
    /// Title or heading of the source material.
    pub source_title: String,
    /// Raw passage or explanation to distill into atomic concepts.
    pub raw_text: String,
    /// Opaque provenance reference pointing back to the original passage.
    pub source: SourceRef,
    /// Existing topic hints to carry onto distilled concepts.
    pub topic_hints: Vec<String>,
}

/// Suggested semantic connection emitted alongside a distilled concept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuggestedLink {
    /// Related concept title or slug suggested by the distiller.
    pub target_title: String,
    /// Proposed relationship type.
    pub kind: LinkKind,
    /// Short explanation for why the link holds.
    pub rationale: String,
}

/// Candidate atomic concept returned by a [`ConceptDistiller`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistilledConcept {
    /// Concise concept title.
    pub title: String,
    /// Core intuition explaining why the concept works.
    pub intuition: String,
    /// Optional crisp equation, invariant, or technical anchor.
    pub formal_anchor: Option<String>,
    /// Optional assumptions or edge cases where the idea breaks down.
    pub where_it_breaks: Option<String>,
    /// Topic tags.
    pub topics: Vec<String>,
    /// Provenance link back to the source passage.
    pub source: SourceRef,
    /// Proposed links to neighboring ideas.
    pub suggested_links: Vec<SuggestedLink>,
}

/// Pedagogical angle used to test deep comprehension rather than rote memorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PromptStyle {
    /// Ask *why* the mechanism works from first principles.
    WhyItWorks,
    /// Ask how the focal concept differs from a connected neighbor in the graph.
    ContrastWithNeighbor,
    /// Ask which assumption breaks the concept or makes it insufficient.
    WhereItBreaks,
    /// Ask the learner to diagnose or apply the concept in a concrete situation.
    ApplyToScenario,
}

impl fmt::Display for PromptStyle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::WhyItWorks => "why-it-works",
            Self::ContrastWithNeighbor => "contrast",
            Self::WhereItBreaks => "where-it-breaks",
            Self::ApplyToScenario => "apply",
        };
        f.write_str(label)
    }
}

/// Structured active-recall prompt grounded in one concept and its local neighborhood.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallPrompt {
    /// Target concept under review.
    pub concept_id: ConceptId,
    /// Elaborative interrogation angle selected for this review.
    pub style: PromptStyle,
    /// Question posed to the learner.
    pub question: String,
    /// Neighboring concepts woven into the question or evaluation context.
    pub context_concept_ids: Vec<ConceptId>,
    /// Key conceptual points a strong explanation should cover.
    pub rubric_points: Vec<String>,
}

/// Structured feedback and suggested FSRS grade produced after evaluating a response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallEvaluation {
    /// Recommended FSRS rating (`Again`, `Hard`, `Good`, or `Easy`).
    pub suggested_rating: Rating,
    /// Evaluator confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Rubric points clearly demonstrated in the learner's response.
    pub demonstrated_understanding: Vec<String>,
    /// Rubric points omitted, hand-waved, or contradicted.
    pub missing_or_confused: Vec<String>,
    /// Short constructive explanation tying back to the missed nuance.
    pub feedback: String,
}

/// Port for turning raw reading notes or excerpts into atomic [`DistilledConcept`] items.
pub trait ConceptDistiller {
    /// Distills a raw text passage into one or more atomic concepts.
    ///
    /// # Errors
    ///
    /// Returns [`PromptError`] if the input is empty or the underlying adapter fails.
    fn distill(&self, request: &DistillRequest) -> Result<Vec<DistilledConcept>, PromptError>;
}

/// Port for crafting elaborative recall prompts and grading a learner's free-text answer.
pub trait RecallEvaluator {
    /// Generates an elaborative prompt from the concept and its local graph neighborhood.
    ///
    /// # Errors
    ///
    /// Returns [`PromptError`] if prompt generation fails.
    fn generate_prompt(
        &self,
        neighborhood: &LocalNeighborhood<'_>,
        preferred_style: Option<PromptStyle>,
    ) -> Result<RecallPrompt, PromptError>;

    /// Evaluates a learner's answer against the concept and generated prompt rubric.
    ///
    /// # Errors
    ///
    /// Returns [`PromptError`] if evaluation fails.
    fn evaluate_response(
        &self,
        concept: &Concept,
        prompt: &RecallPrompt,
        learner_response: &str,
    ) -> Result<RecallEvaluation, PromptError>;
}

/// Pure, deterministic, offline reference implementation of [`ConceptDistiller`]
/// and [`RecallEvaluator`].
///
/// # Role
///
/// This implementation performs zero network or LLM calls. Instead, it uses
/// structured heuristics over a concept's `intuition`, `formal_anchor`,
/// `where_it_breaks`, and graph neighbors to produce readable elaborative prompts
/// and deterministic keyword-coverage evaluations. It is meant for offline tests,
/// deterministic simulations, and illustrating the port contract before plugging
/// in an external LLM adapter.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicPromptEngine;

impl ConceptDistiller for DeterministicPromptEngine {
    fn distill(&self, request: &DistillRequest) -> Result<Vec<DistilledConcept>, PromptError> {
        let trimmed = request.raw_text.trim();
        if trimmed.is_empty() {
            return Err(PromptError::EmptyInput);
        }

        let sentences: Vec<&str> = trimmed
            .split(['.', '!', '?'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        let intuition = (*sentences.first().unwrap_or(&trimmed)).to_owned();
        let where_it_breaks = sentences
            .iter()
            .find(|s| {
                let lower = s.to_ascii_lowercase();
                lower.contains("unless")
                    || lower.contains("break")
                    || lower.contains("fail")
                    || lower.contains("limit")
                    || lower.contains("without")
            })
            .map(|s| (*s).to_owned());

        Ok(vec![DistilledConcept {
            title: request.source_title.trim().to_owned(),
            intuition,
            formal_anchor: None,
            where_it_breaks,
            topics: request.topic_hints.clone(),
            source: request.source.clone(),
            suggested_links: Vec::new(),
        }])
    }
}

impl RecallEvaluator for DeterministicPromptEngine {
    fn generate_prompt(
        &self,
        neighborhood: &LocalNeighborhood<'_>,
        preferred_style: Option<PromptStyle>,
    ) -> Result<RecallPrompt, PromptError> {
        let center = neighborhood.center;
        let has_neighbor = !neighborhood.related.is_empty();
        let has_breaks = center.where_it_breaks.is_some();

        let style = match preferred_style {
            Some(PromptStyle::ContrastWithNeighbor) if has_neighbor => {
                PromptStyle::ContrastWithNeighbor
            }
            Some(PromptStyle::WhereItBreaks) if has_breaks => PromptStyle::WhereItBreaks,
            Some(s)
                if s != PromptStyle::ContrastWithNeighbor && s != PromptStyle::WhereItBreaks =>
            {
                s
            }
            _ if has_neighbor && has_breaks => PromptStyle::WhereItBreaks,
            _ if has_neighbor => PromptStyle::ContrastWithNeighbor,
            _ if has_breaks => PromptStyle::WhereItBreaks,
            _ => PromptStyle::WhyItWorks,
        };

        let mut context_ids = Vec::new();
        let mut rubric_points = vec![center.intuition.clone()];
        if let Some(anchor) = &center.formal_anchor {
            rubric_points.push(anchor.clone());
        }

        let question = match style {
            PromptStyle::WhyItWorks => format!(
                "From first principles, why does '{}' hold, and what invariant makes it work?",
                center.title
            ),
            PromptStyle::ContrastWithNeighbor => {
                let partner = neighborhood.related[0];
                context_ids.push(partner.id.clone());
                let relation_note = neighborhood
                    .links
                    .iter()
                    .find(|l| {
                        (l.from == center.id && l.to == partner.id)
                            || (l.to == center.id && l.from == partner.id)
                    })
                    .and_then(|l| l.rationale.as_deref())
                    .unwrap_or("they address distinct parts of the same design space");
                rubric_points.push(format!("Distinguish from {}", partner.title));
                format!(
                    "How does '{}' differ from '{}', and why ({})?",
                    center.title, partner.title, relation_note
                )
            }
            PromptStyle::WhereItBreaks => {
                if let Some(breaks) = &center.where_it_breaks {
                    rubric_points.push(breaks.clone());
                }
                format!(
                    "Explain the core idea behind '{}', and under what exact condition it breaks down.",
                    center.title
                )
            }
            PromptStyle::ApplyToScenario => format!(
                "Suppose a production system violates the assumptions of '{}'. Diagnose what fails and how to restore the invariant.",
                center.title
            ),
        };

        Ok(RecallPrompt {
            concept_id: center.id.clone(),
            style,
            question,
            context_concept_ids: context_ids,
            rubric_points,
        })
    }

    fn evaluate_response(
        &self,
        concept: &Concept,
        prompt: &RecallPrompt,
        learner_response: &str,
    ) -> Result<RecallEvaluation, PromptError> {
        let response_tokens = significant_tokens(learner_response);
        if response_tokens.is_empty() {
            return Ok(RecallEvaluation {
                suggested_rating: Rating::Again,
                confidence: 0.95,
                demonstrated_understanding: Vec::new(),
                missing_or_confused: prompt.rubric_points.clone(),
                feedback: format!(
                    "Blank or uninformative answer for '{}'. Core intuition: {}",
                    concept.title, concept.intuition
                ),
            });
        }

        let mut demonstrated = Vec::new();
        let mut missing = Vec::new();

        for point in &prompt.rubric_points {
            let point_tokens = significant_tokens(point);
            if point_tokens.is_empty() {
                continue;
            }
            let hits = point_tokens
                .iter()
                .filter(|tok| response_tokens.contains(*tok))
                .count();
            // Count a rubric point as covered if >= 30% of its non-stopword tokens appear.
            if hits * 10 >= point_tokens.len() * 3 {
                demonstrated.push(point.clone());
            } else {
                missing.push(point.clone());
            }
        }

        let total = demonstrated.len() + missing.len();
        #[expect(clippy::cast_precision_loss)]
        let coverage = if total == 0 {
            0.0
        } else {
            demonstrated.len() as f64 / total as f64
        };

        let suggested_rating = if coverage >= 0.99 && response_tokens.len() >= 8 {
            Rating::Easy
        } else if coverage >= 0.65 {
            Rating::Good
        } else if coverage >= 0.30 {
            Rating::Hard
        } else {
            Rating::Again
        };

        let feedback = if missing.is_empty() {
            format!(
                "Solid explanation of '{}': covered intuition and edge cases.",
                concept.title
            )
        } else {
            format!(
                "Partial recall on '{}'. Revisit: {}",
                concept.title,
                missing.join("; ")
            )
        };

        Ok(RecallEvaluation {
            suggested_rating,
            confidence: (0.55 + 0.4 * coverage).min(0.95),
            demonstrated_understanding: demonstrated,
            missing_or_confused: missing,
            feedback,
        })
    }
}

fn significant_tokens(text: &str) -> BTreeSet<String> {
    const STOPWORDS: &[&str] = &[
        "the", "and", "that", "this", "with", "from", "into", "when", "what", "which", "where",
        "does", "will", "have", "only", "both", "than", "then", "also", "because", "under",
        "between", "without", "across", "their", "there", "these", "those", "being", "about",
    ];

    text.split(|c: char| !c.is_ascii_alphanumeric())
        .map(str::to_ascii_lowercase)
        .filter(|w| w.len() >= 4 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}
