//! Exact UTF-8 byte-span verifier and bilingual Arabic orthographic normalizer.
//!
//! Empirical `v0` runs showed that `94.67%` (`71/75`) of emitted quotes match
//! verbatim in the incoming message and `97.33%` (`73/75`) match across the full
//! envelope (including confirmed [`OpenProposal`](crate::envelope::OpenProposal)
//! texts), while the remaining `2.67%` (`2/75`) are fabricated paraphrases.
//!
//! [`verify_span`] anchors every accepted claim quote back to exact `(start_byte,
//! end_byte)` UTF-8 character boundaries in the source envelope, with optional
//! lossless back-mapping for Arabic orthographic variants (`أ/إ/آ/ٱ -> ا`,
//! `ة -> ه`, `ى -> ي`, tatweel and harakat stripping).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::envelope::{PerceptionEnvelope, ProposalId, TurnId};

/// Source location within a [`PerceptionEnvelope`] where an evidence quote matched.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpanSource {
    /// Matched directly inside [`PerceptionEnvelope::text`].
    IncomingMessage,
    /// Matched inside an active [`OpenProposal`](crate::envelope::OpenProposal).
    OpenProposal {
        /// Proposal identifier carrying the quoted text.
        proposal_id: ProposalId,
    },
    /// Matched inside [`PerceptionEnvelope::reply_to`].
    ReplyTo {
        /// Parent turn identifier carrying the quoted text.
        turn_id: TurnId,
    },
    /// Matched inside one of [`PerceptionEnvelope::recent_turns`].
    RecentTurn {
        /// Recent turn identifier carrying the quoted text.
        turn_id: TurnId,
    },
}

/// How an evidence quote matched the source UTF-8 text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanMatchMode {
    /// Exact byte-for-byte UTF-8 substring match.
    ExactUtf8,
    /// Matched after Arabic orthographic normalization (`أ/إ/آ -> ا`, `ة -> ه`, `ى -> ي`, stripping tatweel & diacritics) and mapped back to valid UTF-8 byte offsets.
    NormalizedArabic,
}

/// Verified UTF-8 byte span anchoring an extracted claim back to source text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedSpan {
    /// Envelope field where the substring matched.
    pub source: SpanSource,
    /// Inclusive UTF-8 start byte offset inside that source text.
    pub start_byte: usize,
    /// Exclusive UTF-8 end byte offset inside that source text.
    pub end_byte: usize,
    /// Exact verbatim slice `&source_text[start_byte..end_byte]`.
    pub matched_text: String,
    /// Whether the match was exact UTF-8 or normalized Arabic mapped back to original bytes.
    pub mode: SpanMatchMode,
}

/// Reason an evidence quote failed verbatim grounding verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpanMismatchReason {
    /// Quote was empty or whitespace-only.
    EmptyQuote,
    /// Quote was shorter than `min_quote_chars`.
    QuoteTooShort {
        /// Configured minimum Unicode scalar length.
        min_chars: usize,
        /// Observed trimmed quote length.
        actual_chars: usize,
    },
    /// Quote was not found in the incoming message (and envelope fallback was disabled).
    NotFoundInMessage,
    /// Quote was not found in the incoming message or any envelope context turn/proposal.
    NotFoundInEnvelope,
}

impl fmt::Display for SpanMismatchReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyQuote => f.write_str("evidence_quote is empty"),
            Self::QuoteTooShort {
                min_chars,
                actual_chars,
            } => write!(
                f,
                "evidence_quote length {actual_chars} is below minimum {min_chars} characters"
            ),
            Self::NotFoundInMessage => f.write_str("evidence_quote not found in incoming message"),
            Self::NotFoundInEnvelope => {
                f.write_str("evidence_quote not found in incoming message or envelope context")
            }
        }
    }
}

/// Structured mismatch record returned when an `evidence_quote` cannot be grounded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanMismatch {
    /// Raw quote string supplied by the model.
    pub quote: String,
    /// Diagnostic reason for failure.
    pub reason: SpanMismatchReason,
}

impl fmt::Display for SpanMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ('{}')", self.reason, self.quote)
    }
}

/// Verification rules controlling span length, envelope fallback, and Arabic normalization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanVerificationPolicy {
    /// Check `open_proposals`, `reply_to`, and `recent_turns` if not in `incoming_message`.
    pub allow_envelope_fallback: bool,
    /// Allow Arabic Alef/Teh-Marbuta/Alef-Maksura/tatweel/diacritic folding when exact UTF-8 lookup misses.
    pub allow_arabic_normalization: bool,
    /// Minimum trimmed Unicode scalar length required for an evidence quote (`default = 2`).
    pub min_quote_chars: usize,
}

impl Default for SpanVerificationPolicy {
    fn default() -> Self {
        Self {
            allow_envelope_fallback: true,
            allow_arabic_normalization: true,
            min_quote_chars: 2,
        }
    }
}

const fn is_arabic_ignorable(ch: char) -> bool {
    matches!(
        ch,
        '\u{0640}'              // Tatweel (kashida)
        | '\u{064B}'
            ..='\u{065F}' // Harakat & tanwin
        | '\u{0670}' // Superscript Alef
    )
}

const fn fold_char(ch: char) -> char {
    match ch {
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ة' => 'ه',
        'ى' => 'ي',
        _ => ch.to_ascii_lowercase(),
    }
}

/// Normalizes Arabic orthographic variants (`أ/إ/آ/ٱ -> ا`, `ة -> ه`, `ى -> ي`),
/// strips tatweel and harakat diacritics, lowercases ASCII, and collapses
/// whitespace while recording `(start_byte, end_byte)` in the original UTF-8 `&str`
/// for every emitted normalized character.
pub fn normalize_arabic_with_map(text: &str) -> (String, Vec<(usize, usize)>) {
    let mut norm = String::with_capacity(text.len());
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(text.len());
    let mut in_space = true; // Trim leading whitespace deterministically.

    for (start, ch) in text.char_indices() {
        let end = start + ch.len_utf8();
        if is_arabic_ignorable(ch) {
            // Attach trailing diacritic/tatweel bytes to the preceding base char span.
            if let Some(last) = spans.last_mut()
                && !in_space
            {
                last.1 = end;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !in_space {
                norm.push(' ');
                spans.push((start, end));
                in_space = true;
            } else if let Some(last) = spans.last_mut()
                && norm.ends_with(' ')
            {
                last.1 = end;
            }
            continue;
        }
        in_space = false;
        let folded = fold_char(ch);
        if folded.is_ascii() {
            norm.push(folded);
            spans.push((start, end));
        } else {
            for lc in folded.to_lowercase() {
                norm.push(lc);
                spans.push((start, end));
            }
        }
    }

    if norm.ends_with(' ') {
        norm.pop();
        spans.pop();
    }

    (norm, spans)
}

/// Returns normalized bilingual text (`أ/إ/آ -> ا`, `ة -> ه`, `ى -> ي`,
/// stripped tatweel/diacritics, collapsed whitespace).
pub fn normalize_arabic(text: &str) -> String {
    normalize_arabic_with_map(text).0
}

/// Verifies `quote` against `text`, returning exact UTF-8 `(start_byte, end_byte)`
/// offsets and [`SpanMatchMode`] when matched.
pub fn verify_quote_in_text(
    quote: &str,
    text: &str,
    allow_arabic_normalization: bool,
) -> Option<(usize, usize, SpanMatchMode)> {
    let trimmed = quote.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(start) = text.find(trimmed) {
        let end = start + trimmed.len();
        if text.is_char_boundary(start) && text.is_char_boundary(end) {
            return Some((start, end, SpanMatchMode::ExactUtf8));
        }
    }

    if !allow_arabic_normalization {
        return None;
    }

    let (norm_text, text_spans) = normalize_arabic_with_map(text);
    let norm_quote = normalize_arabic(trimmed);
    if norm_quote.is_empty() {
        return None;
    }

    let norm_byte_start = norm_text.find(&norm_quote)?;
    let norm_char_start = norm_text[..norm_byte_start].chars().count();
    let norm_char_len = norm_quote.chars().count();
    if norm_char_len == 0 || norm_char_start + norm_char_len > text_spans.len() {
        return None;
    }

    let orig_start = text_spans[norm_char_start].0;
    let orig_end = text_spans[norm_char_start + norm_char_len - 1].1;
    if orig_start < orig_end && text.is_char_boundary(orig_start) && text.is_char_boundary(orig_end)
    {
        Some((orig_start, orig_end, SpanMatchMode::NormalizedArabic))
    } else {
        None
    }
}

/// Verifies `quote` against `envelope` according to `policy`.
///
/// Checks `envelope.text` first; when `policy.allow_envelope_fallback` is
/// enabled, searches `open_proposals`, `reply_to`, and `recent_turns` in order.
///
/// # Errors
/// Returns [`SpanMismatch`] detailing why `quote` could not be grounded.
pub fn verify_span(
    quote: &str,
    envelope: &PerceptionEnvelope,
    policy: &SpanVerificationPolicy,
) -> Result<VerifiedSpan, SpanMismatch> {
    let trimmed = quote.trim();
    if trimmed.is_empty() {
        return Err(SpanMismatch {
            quote: quote.to_owned(),
            reason: SpanMismatchReason::EmptyQuote,
        });
    }

    let char_count = trimmed.chars().count();
    if char_count < policy.min_quote_chars {
        return Err(SpanMismatch {
            quote: quote.to_owned(),
            reason: SpanMismatchReason::QuoteTooShort {
                min_chars: policy.min_quote_chars,
                actual_chars: char_count,
            },
        });
    }

    if let Some((start_byte, end_byte, mode)) =
        verify_quote_in_text(trimmed, &envelope.text, policy.allow_arabic_normalization)
    {
        return Ok(VerifiedSpan {
            source: SpanSource::IncomingMessage,
            start_byte,
            end_byte,
            matched_text: envelope.text[start_byte..end_byte].to_owned(),
            mode,
        });
    }

    if !policy.allow_envelope_fallback {
        return Err(SpanMismatch {
            quote: quote.to_owned(),
            reason: SpanMismatchReason::NotFoundInMessage,
        });
    }

    for proposal in &envelope.open_proposals {
        if let Some((start_byte, end_byte, mode)) =
            verify_quote_in_text(trimmed, &proposal.text, policy.allow_arabic_normalization)
        {
            return Ok(VerifiedSpan {
                source: SpanSource::OpenProposal {
                    proposal_id: proposal.proposal_id.clone(),
                },
                start_byte,
                end_byte,
                matched_text: proposal.text[start_byte..end_byte].to_owned(),
                mode,
            });
        }
    }

    if let Some(reply) = &envelope.reply_to
        && let Some((start_byte, end_byte, mode)) =
            verify_quote_in_text(trimmed, &reply.text, policy.allow_arabic_normalization)
    {
        return Ok(VerifiedSpan {
            source: SpanSource::ReplyTo {
                turn_id: reply.turn_id.clone(),
            },
            start_byte,
            end_byte,
            matched_text: reply.text[start_byte..end_byte].to_owned(),
            mode,
        });
    }

    for turn in &envelope.recent_turns {
        if let Some((start_byte, end_byte, mode)) =
            verify_quote_in_text(trimmed, &turn.text, policy.allow_arabic_normalization)
        {
            return Ok(VerifiedSpan {
                source: SpanSource::RecentTurn {
                    turn_id: turn.turn_id.clone(),
                },
                start_byte,
                end_byte,
                matched_text: turn.text[start_byte..end_byte].to_owned(),
                mode,
            });
        }
    }

    Err(SpanMismatch {
        quote: quote.to_owned(),
        reason: SpanMismatchReason::NotFoundInEnvelope,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::{OpenProposal, SenderIdentity, Timestamp};

    fn sample_envelope(text: &str) -> PerceptionEnvelope {
        PerceptionEnvelope::new(
            "env-1",
            "workspace",
            "direct_message",
            SenderIdentity::new("u-tariq", "Tariq"),
            Timestamp::from_ymd_hms(2026, 12, 6, 15, 0, 0),
            text,
        )
    }

    #[test]
    fn exact_utf8_and_multibyte_offsets_slice_cleanly() {
        let msg = "🚢 الشحنة رقم 88 جاهزة — shipped via Harbor Logistics!";
        let env = sample_envelope(msg);
        let policy = SpanVerificationPolicy::default();

        let span = verify_span("الشحنة رقم 88", &env, &policy).expect("exact arabic match");
        assert_eq!(span.source, SpanSource::IncomingMessage);
        assert_eq!(span.mode, SpanMatchMode::ExactUtf8);
        assert_eq!(&msg[span.start_byte..span.end_byte], span.matched_text);
        assert_eq!(span.matched_text, "الشحنة رقم 88");
    }

    #[test]
    fn arabic_normalization_maps_back_to_valid_original_utf8_bytes() {
        let msg = "أَكَّدَت شركة الشّحنُ أنَّ الشُحْنَةَ المـُجَدْوَلَة جاهزة في مستودع الميناء";
        let env = sample_envelope(msg);
        let policy = SpanVerificationPolicy::default();

        let span = verify_span("اكدت شركه الشحن ان الشحنه المجدوله", &env, &policy)
            .expect("normalized arabic match");
        assert_eq!(span.mode, SpanMatchMode::NormalizedArabic);
        assert!(msg.is_char_boundary(span.start_byte));
        assert!(msg.is_char_boundary(span.end_byte));
        assert_eq!(&msg[span.start_byte..span.end_byte], span.matched_text);
        assert!(span.matched_text.starts_with("أَكَّدَت"));
    }

    #[test]
    fn open_proposal_fallback_and_fabricated_quote_rejection() {
        let env = sample_envelope("sounds good").with_open_proposal(OpenProposal::new(
            "prop-1",
            "Maya",
            "Meet at 6pm UTC to review Northstar quote?",
        ));
        let policy = SpanVerificationPolicy::default();

        let span = verify_span("Meet at 6pm UTC", &env, &policy).expect("proposal quote match");
        assert_eq!(
            span.source,
            SpanSource::OpenProposal {
                proposal_id: ProposalId::new("prop-1")
            }
        );

        let fabricated = verify_span("completely hallucinated paraphrase", &env, &policy);
        assert!(matches!(
            fabricated,
            Err(SpanMismatch {
                reason: SpanMismatchReason::NotFoundInEnvelope,
                ..
            })
        ));
    }
}
