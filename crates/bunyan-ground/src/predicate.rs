//! **`EDC` (`Extract -> Define -> Canonicalize`)** predicate alignment, live
//! attribute registry with cardinality lock, and epistemic polarity gating.
//!
//! Open information extraction yields hundreds of surface verbs (`"migrated off"`,
//! `"hosted on"`, `"runs in"`, `"shipped"`). Without canonicalization, `"runs on"`
//! and `"migrated off"` miss each other and never trigger downstream supersession
//! or retraction inside `bunyan-revision`.
//!
//! `bunyan-ground` implements the 3-stage `EDC` loop:
//! 1. **Extract:** Take `raw_predicate` from [`RawClaim`].
//! 2. **Define:** Build or read `predicate_definition` describing what the verb
//!    means in context.
//! 3. **Canonicalize:** Match against the scope's live [`AttributeRegistry`]
//!    using `S_pred = 0.6 * sem_score + 0.4 * domain_compat`. Matching entries
//!    inherit their locked [`Cardinality`]; genuinely novel attributes register
//!    deterministically in `snake_case` without changing existing schemas.
//!
//! Before emitting any [`GroundedClaim`](crate::handshake::GroundedClaim),
//! [`evaluate_polarity`] filters [`Polarity::Speculate`] out cleanly and turns
//! [`Polarity::Retract`] into [`ClaimAction::Retract`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::handshake::ClaimAction;
use crate::mention::{AttributeKey, Cardinality, EntityType, Polarity, RawClaim};
use crate::ports::{PredicateMatcher, normalize_surface};

/// Default acceptance cutoff on `S_pred` before creating a new attribute slot.
pub const DEFAULT_EDC_THRESHOLD: f64 = 0.65;

/// Error raised when mutating or matching against an [`AttributeRegistry`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PredicateError {
    /// Attempted to re-register an existing attribute with a conflicting [`Cardinality`].
    #[error(
        "cardinality lock violation on attribute '{key}': locked as {existing}, cannot change to {requested}"
    )]
    CardinalityConflict {
        /// Existing attribute key.
        key: AttributeKey,
        /// Locked cardinality already in the registry.
        existing: Cardinality,
        /// Conflicting requested cardinality.
        requested: Cardinality,
    },
}

/// Canonical schema specification stored inside [`AttributeRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttributeSpec {
    /// Canonical `snake_case` attribute key.
    pub key: AttributeKey,
    /// Human/model-readable definition used by EDC semantic matching.
    pub description: String,
    /// Known surface predicate phrasings mapped to this attribute.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Locked cardinality (`Functional` or `SetValued`).
    pub cardinality: Cardinality,
    /// Allowed subject [`EntityType`]s (empty means universal across all types).
    #[serde(default)]
    pub domain_types: Vec<EntityType>,
}

impl AttributeSpec {
    /// Creates a new [`AttributeSpec`].
    pub fn new(
        key: impl Into<AttributeKey>,
        description: impl Into<String>,
        cardinality: Cardinality,
    ) -> Self {
        Self {
            key: key.into(),
            description: description.into(),
            aliases: Vec::new(),
            cardinality,
            domain_types: Vec::new(),
        }
    }

    /// Adds surface aliases recognized during EDC matching.
    #[must_use]
    pub fn with_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.aliases = aliases.into_iter().map(Into::into).collect();
        self
    }

    /// Restricts valid subject entity types for domain compatibility checks.
    #[must_use]
    pub fn with_domain_types<I>(mut self, domain_types: I) -> Self
    where
        I: IntoIterator<Item = EntityType>,
    {
        self.domain_types = domain_types.into_iter().collect();
        self
    }
}

/// Scoped live attribute registry enforcing cardinality lock across ingestions.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AttributeRegistry {
    specs: BTreeMap<AttributeKey, AttributeSpec>,
}

impl AttributeRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry seeded with standard open-source engineering attributes.
    pub fn with_engineering_defaults() -> Self {
        let mut reg = Self::new();
        for spec in default_functional_specs()
            .into_iter()
            .chain(default_set_valued_specs())
        {
            let _ = reg.register(spec);
        }
        reg
    }

    /// Registers or updates an [`AttributeSpec`], enforcing strict cardinality lock.
    ///
    /// # Errors
    ///
    /// Returns [`PredicateError::CardinalityConflict`] if `spec.key` already exists
    /// in this scope with a different [`Cardinality`].
    pub fn register(&mut self, spec: AttributeSpec) -> Result<(), PredicateError> {
        if let Some(existing) = self.specs.get(&spec.key)
            && existing.cardinality != spec.cardinality
        {
            return Err(PredicateError::CardinalityConflict {
                key: spec.key,
                existing: existing.cardinality,
                requested: spec.cardinality,
            });
        }
        self.specs.insert(spec.key.clone(), spec);
        Ok(())
    }

    /// Looks up an [`AttributeSpec`] by key.
    pub fn get(&self, key: &AttributeKey) -> Option<&AttributeSpec> {
        self.specs.get(key)
    }

    /// Returns all registered specs sorted deterministically by key.
    pub fn list(&self) -> Vec<AttributeSpec> {
        self.specs.values().cloned().collect()
    }
}

/// Result of running the 3-stage `EDC` alignment pipeline on one [`RawClaim`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdcResult {
    /// Canonical attribute key selected or registered.
    pub attribute: AttributeKey,
    /// Locked cardinality of `attribute`.
    pub cardinality: Cardinality,
    /// Stage 2 context-aware predicate definition.
    pub definition: String,
    /// Combined EDC score `0.6 * semantic + 0.4 * domain_compat`.
    pub score: f64,
    /// `true` when matched against an existing registry entry; `false` when minted fresh.
    pub matched_existing: bool,
}

/// Maps epistemic [`Polarity`] into a downstream [`ClaimAction`] (returning
/// `None` for [`Polarity::Speculate`] so uncertain hypotheses never pollute
/// committed knowledge).
pub const fn evaluate_polarity(polarity: Polarity) -> Option<ClaimAction> {
    match polarity {
        Polarity::Assert => Some(ClaimAction::Assert),
        Polarity::Retract => Some(ClaimAction::Retract),
        Polarity::Speculate => None,
    }
}

/// Runs **Extract -> Define -> Canonicalize** (`EDC`) on `raw_claim` against
/// `registry` using `matcher`.
pub fn canonicalize_predicate(
    raw_claim: &RawClaim,
    subject_type: EntityType,
    registry: &mut AttributeRegistry,
    matcher: &dyn PredicateMatcher,
    threshold: f64,
) -> EdcResult {
    // Stage 1 (Extract) & Stage 2 (Define).
    let raw_pred = raw_claim.raw_predicate.trim();
    let definition = raw_claim
        .predicate_definition
        .clone()
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(|| {
            format!(
                "Relation '{raw_pred}' on subject type '{subject_type}' with value '{}'",
                raw_claim.object_value
            )
        });

    let specs = registry.list();
    if let Some(m) = matcher.match_predicate(raw_pred, &definition, &subject_type, &specs)
        && let Some(spec) = specs.iter().find(|s| s.key.as_str() == m.attribute_key)
    {
        let domain_compat = if spec.domain_types.is_empty()
            || matches!(subject_type, EntityType::Unknown)
            || spec.domain_types.contains(&subject_type)
        {
            1.0
        } else {
            0.0
        };
        let combined =
            (0.6 * m.semantic_score.clamp(0.0, 1.0) + 0.4 * domain_compat).clamp(0.0, 1.0);
        if combined >= threshold {
            return EdcResult {
                attribute: spec.key.clone(),
                cardinality: spec.cardinality,
                definition,
                score: combined,
                matched_existing: true,
            };
        }
    }

    // Novel predicate: mint deterministic snake_case AttributeKey and lock its
    // inferred cardinality inside the live registry.
    let snake = to_snake_case(raw_pred);
    let key = AttributeKey::new(if snake.is_empty() {
        "related_fact".to_owned()
    } else {
        snake
    });

    if let Some(existing) = registry.get(&key) {
        return EdcResult {
            attribute: existing.key.clone(),
            cardinality: existing.cardinality,
            definition,
            score: 1.0,
            matched_existing: true,
        };
    }

    let cardinality = infer_default_cardinality(key.as_str());
    let _ = registry.register(
        AttributeSpec::new(key.clone(), definition.clone(), cardinality)
            .with_aliases([raw_pred.to_owned()]),
    );

    EdcResult {
        attribute: key,
        cardinality,
        definition,
        score: 1.0,
        matched_existing: false,
    }
}

fn default_functional_specs() -> Vec<AttributeSpec> {
    vec![
        AttributeSpec::new(
            "cloud_provider",
            "Primary cloud infrastructure provider hosting or migrated off by a service",
            Cardinality::Functional,
        )
        .with_aliases([
            "runs on",
            "hosted on",
            "cloud",
            "migrated off",
            "dropped provider",
            "provider",
        ])
        .with_domain_types([
            EntityType::Service,
            EntityType::System,
            EntityType::Repository,
        ]),
        AttributeSpec::new(
            "latest_release",
            "Most recent shipped software version or tag",
            Cardinality::Functional,
        )
        .with_aliases(["released", "version", "current release", "shipped"])
        .with_domain_types([
            EntityType::Repository,
            EntityType::Service,
            EntityType::Artifact,
        ]),
        AttributeSpec::new(
            "primary_region",
            "Primary deployment geographic region",
            Cardinality::Functional,
        )
        .with_aliases(["region", "deployed in", "hosted region"])
        .with_domain_types([
            EntityType::Service,
            EntityType::Environment,
            EntityType::System,
        ]),
        AttributeSpec::new(
            "runtime_env",
            "Execution environment tier such as production, staging, or demo",
            Cardinality::Functional,
        )
        .with_aliases(["environment", "tier", "env", "runs in env"])
        .with_domain_types([EntityType::Service, EntityType::Environment]),
        AttributeSpec::new(
            "status",
            "Operational lifecycle state of a service or artifact",
            Cardinality::Functional,
        )
        .with_aliases(["state", "health", "lifecycle"])
        .with_domain_types([
            EntityType::Service,
            EntityType::Environment,
            EntityType::System,
            EntityType::Artifact,
        ]),
        AttributeSpec::new(
            "owner",
            "Single primary accountable engineer or team",
            Cardinality::Functional,
        )
        .with_aliases(["lead", "primary maintainer", "owned by"])
        .with_domain_types([
            EntityType::Service,
            EntityType::Repository,
            EntityType::System,
        ]),
    ]
}

fn default_set_valued_specs() -> Vec<AttributeSpec> {
    vec![
        AttributeSpec::new(
            "owners",
            "Set of engineers or maintainers responsible for a component",
            Cardinality::SetValued,
        )
        .with_aliases(["maintains", "maintainers", "team members", "stewards"])
        .with_domain_types([
            EntityType::Service,
            EntityType::Repository,
            EntityType::Person,
            EntityType::Organization,
        ]),
        AttributeSpec::new(
            "depends_on",
            "Upstream services, libraries, or stores required by an artifact",
            Cardinality::SetValued,
        )
        .with_aliases(["uses", "requires", "calls", "reads from"])
        .with_domain_types([
            EntityType::Service,
            EntityType::Repository,
            EntityType::System,
        ]),
        AttributeSpec::new(
            "supported_platforms",
            "Operating systems or architectures supported by a project",
            Cardinality::SetValued,
        )
        .with_aliases(["supports", "platforms", "targets"])
        .with_domain_types([
            EntityType::Repository,
            EntityType::Artifact,
            EntityType::Service,
        ]),
        AttributeSpec::new(
            "tags",
            "Descriptive labels and categorization markers",
            Cardinality::SetValued,
        )
        .with_aliases(["labeled", "tagged", "category"])
        .with_domain_types([]),
    ]
}

fn to_snake_case(raw: &str) -> String {
    normalize_surface(raw).replace(' ', "_")
}

fn infer_default_cardinality(key: &str) -> Cardinality {
    const SET_PREFIXES_OR_SUFFIXES: [&str; 6] = [
        "owners",
        "tags",
        "platforms",
        "depends_on",
        "maintainers",
        "dependencies",
    ];
    if SET_PREFIXES_OR_SUFFIXES.iter().any(|s| key.contains(s)) {
        Cardinality::SetValued
    } else {
        Cardinality::Functional
    }
}
