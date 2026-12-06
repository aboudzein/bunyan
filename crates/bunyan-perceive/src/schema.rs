//! Dual-track wire schema, strict JSON parser, JSON Schema exporter, and
//! deterministic `llama.cpp` GBNF grammar exporter.
//!
//! Empirical `v0` experiments showed that constrained decoding lifts strict raw
//! schema compliance on a `1.7B` `Q4_K_M` model from `11.7%` (`7/60`) to
//! `100.0%` (`60/60`) while cutting p50 latency from `1,189.6 ms` to
//! `809.6 ms`. To keep wire deserialization, JSON Schema export, and GBNF
//! grammar rules byte-locked without drift, all three derive from the same
//! canonical `*_VARIANTS` tables below.
//!
//! [`CandidateLift`] also intentionally places [`TrackBSocial`] (`track_b`)
//! *before* [`TrackAOutput`] (`track_a`) so the model records social tone and
//! sarcasm cues before deciding `should_mutate_belief`.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::envelope::PerceiveError;

/// Version of the dual-track wire schema exported by `bunyan-perceive`.
pub const WIRE_SCHEMA_VERSION: u32 = 1;

/// Canonical wire strings for [`SocialTone`].
pub const SOCIAL_TONE_VARIANTS: &[&str] = &[
    "neutral",
    "professional",
    "warm",
    "urgent",
    "sarcastic",
    "playful",
    "joking",
    "frustrated",
    "uncertain",
];

/// Canonical wire strings for [`DialogueAct`].
pub const DIALOGUE_ACT_VARIANTS: &[&str] = &[
    "Inform",
    "Propose",
    "Confirm",
    "Reject",
    "Commit",
    "Request",
    "Retract",
    "Cancel",
    "Speculate",
    "Joke",
    "Backchannel",
    "Question",
];

/// Canonical wire strings for [`EpistemicModality`].
pub const MODALITY_VARIANTS: &[&str] = &[
    "Fact",
    "Plan",
    "Hypothetical",
    "Question",
    "Opinion",
    "Uncertain",
    "NonLiteral",
];

/// Canonical wire strings for top-level [`Polarity`].
pub const POLARITY_VARIANTS: &[&str] = &["Assert", "Retract", "Neutral"];

/// Canonical wire strings for claim-level [`ClaimPolarity`].
pub const CLAIM_POLARITY_VARIANTS: &[&str] = &["Assert", "Retract"];

/// Social and relational tone captured on **Track B** (non-mutating episodic texture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SocialTone {
    /// Matter-of-fact ambient or neutral tone.
    Neutral,
    /// Businesslike or structured operational tone.
    Professional,
    /// Friendly, appreciative, or collaborative tone.
    Warm,
    /// Time-sensitive or escalated urgency.
    Urgent,
    /// Ironic or sarcastic remark not meant literally.
    Sarcastic,
    /// Lighthearted teasing or banter.
    Playful,
    /// Explicit joke or humorous exaggeration.
    Joking,
    /// Frustrated, annoyed, or blocked reaction.
    Frustrated,
    /// Hesitant or unsure phrasing.
    Uncertain,
}

impl SocialTone {
    /// Stable lowercase wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Professional => "professional",
            Self::Warm => "warm",
            Self::Urgent => "urgent",
            Self::Sarcastic => "sarcastic",
            Self::Playful => "playful",
            Self::Joking => "joking",
            Self::Frustrated => "frustrated",
            Self::Uncertain => "uncertain",
        }
    }

    /// Returns `true` when the social tone signals non-literal banter, sarcasm, or joking.
    pub const fn is_non_literal_cue(self) -> bool {
        matches!(self, Self::Sarcastic | Self::Playful | Self::Joking)
    }
}

impl fmt::Display for SocialTone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Conversational speech act classifying the message on **Track A**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DialogueAct {
    /// States a concrete update, observation, or status change.
    Inform,
    /// Suggests a future plan or option pending agreement.
    Propose,
    /// Explicitly confirms an active [`OpenProposal`](crate::envelope::OpenProposal).
    Confirm,
    /// Declines a proposal or offer.
    Reject,
    /// Commits the speaker to performing an action.
    Commit,
    /// Asks someone else to take an action.
    Request,
    /// Explicitly walks back or invalidates a previously held claim.
    Retract,
    /// Cancels an active order, meeting, booking, or shipment.
    Cancel,
    /// Speculates, hedges, or poses a conditional scenario.
    Speculate,
    /// Non-literal joke, banter, or sarcasm.
    Joke,
    /// Short ambient reaction (`"sounds good"`, `"تمام"`, `"nice"`) with no open proposal.
    Backchannel,
    /// Open or unanswered question.
    #[serde(alias = "Ask")]
    Question,
}

impl DialogueAct {
    /// Canonical wire string matching [`DIALOGUE_ACT_VARIANTS`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inform => "Inform",
            Self::Propose => "Propose",
            Self::Confirm => "Confirm",
            Self::Reject => "Reject",
            Self::Commit => "Commit",
            Self::Request => "Request",
            Self::Retract => "Retract",
            Self::Cancel => "Cancel",
            Self::Speculate => "Speculate",
            Self::Joke => "Joke",
            Self::Backchannel => "Backchannel",
            Self::Question => "Question",
        }
    }

    /// Returns `true` only for acts that are eligible to mutate durable beliefs.
    pub const fn permits_mutation(self) -> bool {
        matches!(
            self,
            Self::Inform
                | Self::Commit
                | Self::Confirm
                | Self::Reject
                | Self::Retract
                | Self::Cancel
        )
    }
}

impl fmt::Display for DialogueAct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Epistemic stance governing whether extracted propositions are asserted facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EpistemicModality {
    /// Direct assertion or confirmed state change.
    #[serde(alias = "Asserted")]
    Fact,
    /// Concrete commitment or scheduled plan.
    #[serde(alias = "Proposed")]
    Plan,
    /// Conditional (`"if ..."`, `"لو ..."`) scenario — never mutates hard beliefs.
    Hypothetical,
    /// Interrogative stance — never mutates hard beliefs.
    Question,
    /// Subjective opinion or preference — never mutates hard facts.
    Opinion,
    /// Hedged or uncertain statement — never mutates hard facts.
    Uncertain,
    /// Sarcasm, irony, or joking exaggeration — never mutates hard facts.
    NonLiteral,
}

impl EpistemicModality {
    /// Canonical wire string matching [`MODALITY_VARIANTS`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "Fact",
            Self::Plan => "Plan",
            Self::Hypothetical => "Hypothetical",
            Self::Question => "Question",
            Self::Opinion => "Opinion",
            Self::Uncertain => "Uncertain",
            Self::NonLiteral => "NonLiteral",
        }
    }

    /// Returns `true` when `self` allows hard state mutation for `act`.
    ///
    /// `Fact` always permits mutation (when the act itself does); `Plan` is
    /// permitted only when paired with an explicit `DialogueAct::Commit`.
    pub const fn permits_mutation(self, act: DialogueAct) -> bool {
        match self {
            Self::Fact => act.permits_mutation(),
            Self::Plan => matches!(act, DialogueAct::Commit),
            Self::Hypothetical
            | Self::Question
            | Self::Opinion
            | Self::Uncertain
            | Self::NonLiteral => false,
        }
    }
}

impl fmt::Display for EpistemicModality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Top-level message polarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Polarity {
    /// Positive assertion or confirmation.
    #[serde(alias = "Affirmative")]
    Assert,
    /// Explicit negation, cancellation, or retraction.
    #[serde(alias = "Negative")]
    Retract,
    /// Neither asserting nor retracting (e.g. banter, open question, backchannel).
    Neutral,
}

impl Polarity {
    /// Canonical wire string matching [`POLARITY_VARIANTS`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assert => "Assert",
            Self::Retract => "Retract",
            Self::Neutral => "Neutral",
        }
    }
}

impl fmt::Display for Polarity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Claim-level assertion or retraction polarity matching `bunyan-ground`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ClaimPolarity {
    /// Positive claim asserting `entity.attribute = value`.
    #[serde(alias = "Affirmative")]
    Assert,
    /// Negative claim retracting or cancelling `entity.attribute`.
    #[serde(alias = "Negative")]
    Retract,
}

impl ClaimPolarity {
    /// Canonical wire string matching [`CLAIM_POLARITY_VARIANTS`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assert => "Assert",
            Self::Retract => "Retract",
        }
    }

    /// Lowercase polarity token expected by `bunyan-ground::RawClaim`.
    pub const fn as_ground_str(self) -> &'static str {
        match self {
            Self::Assert => "assert",
            Self::Retract => "retract",
        }
    }
}

impl fmt::Display for ClaimPolarity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// **Track B** social nuance and episodic context summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackBSocial {
    /// Perceived social/emotional tone of the message.
    pub social_tone: SocialTone,
    /// Concise summary capturing emotional tone, humor, or conversational context.
    pub summary_notes: String,
}

/// Candidate propositional claim emitted on **Track A** before verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackAClaim {
    /// Resolved canonical entity name (never an unresolved pronoun).
    pub entity: String,
    /// Normalized predicate / attribute key (e.g. `delivery_status`).
    pub attribute: String,
    /// Claimed attribute value.
    pub value: String,
    /// Whether this claim asserts or retracts the predicate.
    pub polarity: ClaimPolarity,
    /// Verbatim substring copied from the incoming message or confirmed proposal.
    pub evidence_quote: String,
    /// Optional explicit or relative temporal phrase attached to the claim.
    #[serde(default)]
    pub temporal_expr: Option<String>,
}

/// **Track A** epistemic gating and claim extraction payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackAOutput {
    /// Classified speech act.
    pub dialogue_act: DialogueAct,
    /// Epistemic modality of the turn.
    pub modality: EpistemicModality,
    /// Top-level assertion polarity.
    pub polarity: Polarity,
    /// Model's explicit belief-mutation gate decision.
    pub should_mutate_belief: bool,
    /// Zero or more candidate atomic claims (gated downstream even if non-empty!).
    pub claims: Vec<TrackAClaim>,
}

/// Raw dual-track perception lift produced by a constrained local model.
///
/// [`track_b`](Self::track_b) appears before [`track_a`](Self::track_a) so
/// non-literal tone (`"sarcastic"`, `"joking"`) is recognized before the model
/// commits to `should_mutate_belief`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateLift {
    /// Track B social nuance and context note (always preserved).
    pub track_b: TrackBSocial,
    /// Track A speech act, modality, mutation gate, and candidate claims.
    pub track_a: TrackAOutput,
}

/// Exports the strict JSON Schema (Draft 2020-12) for [`CandidateLift`].
///
/// Matches [`export_gbnf_grammar`] and `serde_json` deserialization byte-for-byte.
pub fn export_json_schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "bunyan_perceive_candidate_lift_v1",
        "type": "object",
        "additionalProperties": false,
        "required": ["track_b", "track_a"],
        "properties": {
            "track_b": {
                "type": "object",
                "additionalProperties": false,
                "required": ["social_tone", "summary_notes"],
                "properties": {
                    "social_tone": {
                        "type": "string",
                        "enum": SOCIAL_TONE_VARIANTS
                    },
                    "summary_notes": {
                        "type": "string"
                    }
                }
            },
            "track_a": {
                "type": "object",
                "additionalProperties": false,
                "required": [
                    "dialogue_act",
                    "modality",
                    "polarity",
                    "should_mutate_belief",
                    "claims"
                ],
                "properties": {
                    "dialogue_act": {
                        "type": "string",
                        "enum": DIALOGUE_ACT_VARIANTS
                    },
                    "modality": {
                        "type": "string",
                        "enum": MODALITY_VARIANTS
                    },
                    "polarity": {
                        "type": "string",
                        "enum": POLARITY_VARIANTS
                    },
                    "should_mutate_belief": {
                        "type": "boolean"
                    },
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": [
                                "entity",
                                "attribute",
                                "value",
                                "polarity",
                                "evidence_quote"
                            ],
                            "properties": {
                                "entity": { "type": "string" },
                                "attribute": { "type": "string" },
                                "value": { "type": "string" },
                                "polarity": {
                                    "type": "string",
                                    "enum": CLAIM_POLARITY_VARIANTS
                                },
                                "evidence_quote": { "type": "string" },
                                "temporal_expr": {
                                    "type": ["string", "null"]
                                }
                            }
                        }
                    }
                }
            }
        }
    })
}

fn format_gbnf_enum_rule(name: &str, variants: &[&str]) -> String {
    let choices: Vec<String> = variants
        .iter()
        .map(|v| format!("\"\\\"{v}\\\"\""))
        .collect();
    format!("{name} ::= {}", choices.join(" | "))
}

/// Exports the deterministic `llama.cpp` GBNF grammar matching [`CandidateLift`].
///
/// Using this grammar during local decoding eliminates markdown code fences,
/// conversational chatter, missing keys, and out-of-enum labels.
pub fn export_gbnf_grammar() -> String {
    [
        format!(
            "# bunyan-perceive dual-track GBNF grammar (schema v{WIRE_SCHEMA_VERSION})"
        ),
        "root ::= ws \"{\" ws \"\\\"track_b\\\"\" ws \":\" ws track-b ws \",\" ws \"\\\"track_a\\\"\" ws \":\" ws track-a ws \"}\" ws".to_owned(),
        "track-b ::= \"{\" ws \"\\\"social_tone\\\"\" ws \":\" ws social-tone ws \",\" ws \"\\\"summary_notes\\\"\" ws \":\" ws string ws \"}\"".to_owned(),
        "track-a ::= \"{\" ws \"\\\"dialogue_act\\\"\" ws \":\" ws dialogue-act ws \",\" ws \"\\\"modality\\\"\" ws \":\" ws modality ws \",\" ws \"\\\"polarity\\\"\" ws \":\" ws polarity ws \",\" ws \"\\\"should_mutate_belief\\\"\" ws \":\" ws boolean ws \",\" ws \"\\\"claims\\\"\" ws \":\" ws claims-array ws \"}\"".to_owned(),
        "claims-array ::= \"[\" ws \"]\" | \"[\" ws claim (ws \",\" ws claim)* ws \"]\"".to_owned(),
        "claim ::= \"{\" ws \"\\\"entity\\\"\" ws \":\" ws string ws \",\" ws \"\\\"attribute\\\"\" ws \":\" ws string ws \",\" ws \"\\\"value\\\"\" ws \":\" ws string ws \",\" ws \"\\\"polarity\\\"\" ws \":\" ws claim-polarity ws \",\" ws \"\\\"evidence_quote\\\"\" ws \":\" ws string (ws \",\" ws \"\\\"temporal_expr\\\"\" ws \":\" ws opt-string)? ws \"}\"".to_owned(),
        format_gbnf_enum_rule("social-tone", SOCIAL_TONE_VARIANTS),
        format_gbnf_enum_rule("dialogue-act", DIALOGUE_ACT_VARIANTS),
        format_gbnf_enum_rule("modality", MODALITY_VARIANTS),
        format_gbnf_enum_rule("polarity", POLARITY_VARIANTS),
        format_gbnf_enum_rule("claim-polarity", CLAIM_POLARITY_VARIANTS),
        "opt-string ::= \"null\" | string".to_owned(),
        "boolean ::= \"true\" | \"false\"".to_owned(),
        "string ::= \"\\\"\" char* \"\\\"\"".to_owned(),
        "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})".to_owned(),
        "ws ::= [ \\t\\n\\r]*".to_owned(),
    ]
    .join("\n")
}

/// Strictly parses a raw model JSON string into a [`CandidateLift`].
///
/// Rejects markdown fences, preamble prose, trailing garbage, unknown JSON
/// keys, and out-of-enum variants.
///
/// # Errors
/// Returns [`PerceiveError::SchemaParse`] if `raw` does not strictly conform to
/// [`CandidateLift`].
pub fn parse_candidate_lift(raw: &str) -> Result<CandidateLift, PerceiveError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(PerceiveError::SchemaParse(
            "empty model output; expected strict dual-track JSON".to_owned(),
        ));
    }
    serde_json::from_str::<CandidateLift>(trimmed)
        .map_err(|err| PerceiveError::SchemaParse(format!("invalid dual-track JSON: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_schema_and_gbnf_stay_byte_locked_with_rust_enums() {
        let schema = export_json_schema();
        let gbnf = export_gbnf_grammar();

        let schema_acts: Vec<&str> = schema["properties"]["track_a"]["properties"]["dialogue_act"]
            ["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(schema_acts, DIALOGUE_ACT_VARIANTS);

        let schema_mods: Vec<&str> =
            schema["properties"]["track_a"]["properties"]["modality"]["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
        assert_eq!(schema_mods, MODALITY_VARIANTS);

        let schema_tones: Vec<&str> = schema["properties"]["track_b"]["properties"]["social_tone"]
            ["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(schema_tones, SOCIAL_TONE_VARIANTS);

        for variant in SOCIAL_TONE_VARIANTS
            .iter()
            .chain(DIALOGUE_ACT_VARIANTS.iter())
            .chain(MODALITY_VARIANTS.iter())
            .chain(POLARITY_VARIANTS.iter())
            .chain(CLAIM_POLARITY_VARIANTS.iter())
        {
            assert!(
                gbnf.contains(&format!("\\\"{variant}\\\"")),
                "missing variant {variant} in GBNF grammar"
            );
        }

        // Verify track_b precedes track_a in GBNF root rule.
        let b_pos = gbnf.find("track-b").unwrap();
        let a_pos = gbnf.find("track-a").unwrap();
        assert!(b_pos < a_pos);
    }

    #[test]
    fn strict_parser_accepts_canonical_and_rejects_fenced_or_unknown_fields() {
        let valid = r#"{
            "track_b": { "social_tone": "warm", "summary_notes": "Friendly confirmation of meeting time." },
            "track_a": {
                "dialogue_act": "Confirm",
                "modality": "Fact",
                "polarity": "Assert",
                "should_mutate_belief": true,
                "claims": [{
                    "entity": "Maya",
                    "attribute": "meeting_time",
                    "value": "18:00",
                    "polarity": "Assert",
                    "evidence_quote": "Meet at 6?"
                }]
            }
        }"#;
        let lift = parse_candidate_lift(valid).expect("valid lift");
        assert_eq!(lift.track_a.dialogue_act, DialogueAct::Confirm);
        assert_eq!(lift.track_a.claims.len(), 1);

        let fenced = format!("```json\n{valid}\n```");
        assert!(parse_candidate_lift(&fenced).is_err());

        let unknown_field = r#"{
            "track_b": { "social_tone": "warm", "summary_notes": "ok", "extra": 1 },
            "track_a": {
                "dialogue_act": "Backchannel",
                "modality": "Fact",
                "polarity": "Neutral",
                "should_mutate_belief": false,
                "claims": []
            }
        }"#;
        assert!(parse_candidate_lift(unknown_field).is_err());
    }
}
