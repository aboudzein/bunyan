//! Dual-graph representation separating semantic context from mutable mention
//! clusters:
//!
//! 1. **[`ContextGraph`]:** Scoped undirected graph of typed entity/neighbor
//!    co-occurrence edges powering candidate blocking, neighborhood Jaccard,
//!    natural-log `Adamic-Adar` (`1 / ln(deg)`), and blended lexical + relational
//!    disambiguation (`alpha * text + (1 - alpha) * graph`).
//! 2. **[`AliasGraph`]:** Mention-level provenance graph storing signed edge
//!    weights, hard `Must-Link` / `Cannot-Link` constraints, and cluster
//!    assignments so bad merges can always be cleanly undone.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::mention::{EntityId, Mention, MentionId};
use crate::ports::normalize_surface;
use crate::store::EntityRecord;

/// Parameters controlling how [`ContextGraph`] combines lexical and relational
/// neighborhood signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphConfig {
    /// Blending weight `alpha` on `text_similarity` (`1 - alpha` on `graph_similarity`).
    pub alpha_text: f64,
    /// Relative weight on neighborhood Jaccard inside `graph_similarity`.
    pub jaccard_weight: f64,
    /// Relative weight on normalized `Adamic-Adar` inside `graph_similarity`.
    pub adamic_adar_weight: f64,
    /// Multiplicative penalty (`0.0..1.0`) subtracted when both sides have rich
    /// context neighborhoods that share **zero** common neighbors.
    pub disjoint_neighbor_penalty: f64,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            alpha_text: 0.55,
            jaccard_weight: 0.50,
            adamic_adar_weight: 0.50,
            disjoint_neighbor_penalty: 0.35,
        }
    }
}

/// Detailed relational + lexical similarity breakdown returned by
/// [`score_context_similarity`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphScoreBreakdown {
    /// Neighborhood Jaccard overlap `|A intersect B| / |A union B|`.
    pub jaccard: f64,
    /// Raw natural-log `Adamic-Adar` score `sum 1 / ln(deg(z))`.
    pub adamic_adar: f64,
    /// Monotonically squashed `1 - exp(-adamic_adar)` in `[0.0, 1.0)`.
    pub normalized_adamic_adar: f64,
    /// Combined relational score before blending with text.
    pub graph_similarity: f64,
    /// Raw lexical/embedding text similarity passed into blending.
    pub text_similarity: f64,
    /// Final blended similarity in `[0.0, 1.0]`.
    pub blended_score: f64,
    /// Context neighbors shared by both the mention and the candidate entity.
    pub shared_neighbors: Vec<String>,
}

/// Scoped undirected relational co-occurrence graph used for blocking and
/// collective entity disambiguation.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ContextGraph {
    adjacency: BTreeMap<String, BTreeMap<String, f64>>,
}

impl ContextGraph {
    /// Creates an empty [`ContextGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or strengthens an undirected weighted edge between normalized
    /// node identifiers `u` and `v`.
    pub fn add_edge(&mut self, u: &str, v: &str, weight: f64) {
        let nu = normalize_node_key(u);
        let nv = normalize_node_key(v);
        if nu.is_empty() || nv.is_empty() || nu == nv {
            return;
        }
        let w = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            1.0
        };
        let entry_u = self.adjacency.entry(nu.clone()).or_default();
        let cur_uv = entry_u.get(&nv).copied().unwrap_or(0.0);
        entry_u.insert(nv.clone(), cur_uv.max(w));

        let entry_v = self.adjacency.entry(nv).or_default();
        let cur_vu = entry_v.get(&nu).copied().unwrap_or(0.0);
        entry_v.insert(nu, cur_vu.max(w));
    }

    /// Returns the direct neighbor set of `node`.
    pub fn neighbors(&self, node: &str) -> BTreeSet<String> {
        let key = normalize_node_key(node);
        self.adjacency
            .get(&key)
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns the unweighted degree `deg(node)`.
    pub fn degree(&self, node: &str) -> usize {
        let key = normalize_node_key(node);
        self.adjacency.get(&key).map_or(0, BTreeMap::len)
    }

    /// Returns all nodes and adjacency lists deterministically.
    pub fn edges(&self) -> Vec<(String, String, f64)> {
        let mut out = Vec::new();
        for (u, nbrs) in &self.adjacency {
            for (v, &w) in nbrs {
                if u < v {
                    out.push((u.clone(), v.clone(), w));
                }
            }
        }
        out
    }

    /// Rewrites node references when two entities merge (`absorbed -> survivor`).
    pub fn redirect_entity_node(
        &mut self,
        absorbed_entity: &EntityId,
        surviving_entity: &EntityId,
    ) {
        let old_key = entity_node_key(absorbed_entity);
        let new_key = entity_node_key(surviving_entity);
        if let Some(nbrs) = self.adjacency.remove(&old_key) {
            for (nbr, w) in nbrs {
                if let Some(rev) = self.adjacency.get_mut(&nbr) {
                    rev.remove(&old_key);
                }
                self.add_edge(&new_key, &nbr, w);
            }
        }
    }
}

/// Canonical [`ContextGraph`] node key for an entity ID.
pub fn entity_node_key(entity_id: &EntityId) -> String {
    format!("entity:{}", entity_id.as_str().trim().to_ascii_lowercase())
}

/// Canonicalizes a context neighbor key consistently across writes and queries.
pub fn normalize_node_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

/// Computes exact neighborhood Jaccard overlap `|A intersect B| / |A union B|`.
pub fn neighborhood_jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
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

/// Computes natural-log `Adamic-Adar` similarity over shared neighbors `z`:
///
/// `sum_{z in A intersect B} 1 / ln(max(deg(z), 2))`
///
/// High-degree hub nodes contribute less weight than specific rare neighbors.
pub fn adamic_adar(graph: &ContextGraph, a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    let mut sum = 0.0;
    for shared in a.intersection(b) {
        let deg = graph.degree(shared).max(2);
        #[expect(clippy::cast_precision_loss)]
        {
            sum += 1.0 / (deg as f64).ln();
        }
    }
    sum
}

/// Monotonically maps non-negative `Adamic-Adar` scores into `[0.0, 1.0)` via `1 - exp(-aa)`.
pub fn normalize_adamic_adar(aa: f64) -> f64 {
    if aa <= 0.0 || !aa.is_finite() {
        0.0
    } else {
        (1.0 - (-aa).exp()).clamp(0.0, 1.0)
    }
}

/// Linearly blends lexical and graph similarity: `alpha * text + (1 - alpha) * graph`.
pub fn blend_score(text_sim: f64, graph_sim: f64, alpha: f64) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    (a * text_sim.clamp(0.0, 1.0) + (1.0 - a) * graph_sim.clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

/// Scores a candidate entity using neighborhood Jaccard, natural-log `Adamic-Adar`,
/// disjoint-context homonym penalties, and linear lexical/graph blending.
pub fn score_context_similarity(
    graph: &ContextGraph,
    mention_neighbors: &BTreeSet<String>,
    entity_neighbors: &BTreeSet<String>,
    text_similarity: f64,
    config: &GraphConfig,
) -> GraphScoreBreakdown {
    let shared_neighbors: Vec<String> = mention_neighbors
        .intersection(entity_neighbors)
        .cloned()
        .collect();
    let jacc = neighborhood_jaccard(mention_neighbors, entity_neighbors);
    let aa = adamic_adar(graph, mention_neighbors, entity_neighbors);
    let norm_aa = normalize_adamic_adar(aa);

    let w_sum = (config.jaccard_weight + config.adamic_adar_weight).max(1e-9);
    let graph_similarity = ((config.jaccard_weight * jacc + config.adamic_adar_weight * norm_aa)
        / w_sum)
        .clamp(0.0, 1.0);

    let mut blended = blend_score(text_similarity, graph_similarity, config.alpha_text);
    if !mention_neighbors.is_empty() && !entity_neighbors.is_empty() && shared_neighbors.is_empty()
    {
        blended *= (1.0 - config.disjoint_neighbor_penalty).clamp(0.0, 1.0);
    }

    GraphScoreBreakdown {
        jaccard: jacc,
        adamic_adar: aa,
        normalized_adamic_adar: norm_aa,
        graph_similarity,
        text_similarity: text_similarity.clamp(0.0, 1.0),
        blended_score: blended.clamp(0.0, 1.0),
        shared_neighbors,
    }
}

/// Generates candidate entities for `mention` using lexical blocking tokens,
/// external key kinds, and 1-hop context neighbors while skipping entities blocked
/// by hard `Cannot-Link` constraints or incompatible [`EntityType`](crate::mention::EntityType)s.
pub fn blocking_candidates(
    mention: &Mention,
    entities: &[EntityRecord],
    context_graph: &ContextGraph,
    blocked_entities: &BTreeSet<EntityId>,
) -> Vec<EntityId> {
    let m_norm = normalize_surface(&mention.surface);
    let m_tokens: BTreeSet<String> = m_norm.split_whitespace().map(str::to_owned).collect();
    let m_neighbors: BTreeSet<String> = mention
        .context_neighbors
        .iter()
        .map(|e| normalize_node_key(&e.neighbor))
        .collect();
    let m_key_kinds: BTreeSet<String> = mention
        .external_keys
        .iter()
        .map(crate::mention::ExternalKey::normalized_kind)
        .collect();

    let mut matched = Vec::new();
    let mut fallback = Vec::new();

    for entity in entities {
        if blocked_entities.contains(&entity.id)
            || !mention.entity_type.is_compatible(entity.entity_type)
        {
            continue;
        }
        fallback.push(entity.id.clone());

        let mut e_tokens = BTreeSet::new();
        for tok in normalize_surface(&entity.canonical_name).split_whitespace() {
            e_tokens.insert(tok.to_owned());
        }
        for alias in &entity.aliases {
            for tok in normalize_surface(alias).split_whitespace() {
                e_tokens.insert(tok.to_owned());
            }
        }
        let shares_surface = !m_tokens.is_disjoint(&e_tokens);

        let e_key_kinds: BTreeSet<String> = entity
            .external_keys
            .iter()
            .map(crate::mention::ExternalKey::normalized_kind)
            .collect();
        let shares_key_kind = !m_key_kinds.is_disjoint(&e_key_kinds);

        let e_neighbors = context_graph.neighbors(&entity_node_key(&entity.id));
        let shares_context = !m_neighbors.is_disjoint(&e_neighbors);

        if shares_surface || shares_key_kind || shares_context {
            matched.push(entity.id.clone());
        }
    }

    if matched.is_empty() && fallback.len() <= 32 {
        fallback
    } else {
        matched
    }
}

/// Provenance tag explaining why an [`AliasEdge`] exists between two mentions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSource {
    /// Deterministic Stage 0 match via [`ExternalKey`](crate::mention::ExternalKey).
    Stage0ExternalKey,
    /// Calibrated 3-way Bayes gate link decision.
    BayesGate,
    /// Explicit merge command.
    ManualMerge,
    /// Anchor partition edge created during mention or phrase split.
    SplitPartition,
}

/// Signed similarity edge stored inside [`AliasGraph`] for reversible
/// correlation clustering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AliasEdge {
    /// Lexicographically smaller mention ID.
    pub m1: MentionId,
    /// Lexicographically larger mention ID.
    pub m2: MentionId,
    /// Positive attraction (`w > 0`) or negative repulsion (`w < 0`).
    pub weight: f64,
    /// Source that created this edge.
    pub source: EdgeSource,
}

impl AliasEdge {
    /// Constructs a canonicalized undirected [`AliasEdge`] (`m1 <= m2`).
    pub fn new(m1: MentionId, m2: MentionId, weight: f64, source: EdgeSource) -> Self {
        let (a, b) = ordered_mention_pair(m1, m2);
        Self {
            m1: a,
            m2: b,
            weight,
            source,
        }
    }
}

/// Canonicalizes a mention pair `(a, b)` so `a <= b`.
pub fn ordered_mention_pair(a: MentionId, b: MentionId) -> (MentionId, MentionId) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Canonicalizes an entity pair `(a, b)` so `a <= b`.
pub fn ordered_entity_pair(a: EntityId, b: EntityId) -> (EntityId, EntityId) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Mention-level equivalence graph preserving raw mention provenance, signed
/// clustering edges, and permanent `Must-Link` / `Cannot-Link` constraints.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AliasGraph {
    /// All observed mentions in scope.
    pub mentions: BTreeMap<MentionId, Mention>,
    /// Current cluster assignment `MentionId -> EntityId`.
    pub assignments: BTreeMap<MentionId, EntityId>,
    /// Signed similarity/dissimilarity edges for correlation clustering.
    pub edges: Vec<AliasEdge>,
    /// Hard `Must-Link` mention pairs.
    pub must_links: BTreeSet<(MentionId, MentionId)>,
    /// Permanent `Cannot-Link` mention pairs.
    pub cannot_links: BTreeSet<(MentionId, MentionId)>,
    /// Permanent entity-level `Cannot-Link` walls preventing bad re-merges.
    pub entity_cannot_links: BTreeSet<(EntityId, EntityId)>,
}

impl AliasGraph {
    /// Creates an empty [`AliasGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates an undirected signed edge between `a` and `b`.
    pub fn upsert_edge(&mut self, a: MentionId, b: MentionId, weight: f64, source: EdgeSource) {
        if a == b || !weight.is_finite() {
            return;
        }
        let (m1, m2) = ordered_mention_pair(a, b);
        if let Some(existing) = self.edges.iter_mut().find(|e| e.m1 == m1 && e.m2 == m2) {
            existing.weight = weight;
            existing.source = source;
        } else {
            self.edges.push(AliasEdge {
                m1,
                m2,
                weight,
                source,
            });
        }
    }

    /// Adds a permanent `Cannot-Link` constraint between mentions `a` and `b`.
    pub fn add_cannot_link(&mut self, a: MentionId, b: MentionId) {
        if a != b {
            self.cannot_links.insert(ordered_mention_pair(a, b));
        }
    }

    /// Adds a hard `Must-Link` constraint between mentions `a` and `b`.
    pub fn add_must_link(&mut self, a: MentionId, b: MentionId) {
        if a != b {
            self.must_links.insert(ordered_mention_pair(a, b));
        }
    }

    /// Adds a permanent entity-level `Cannot-Link` wall between `e1` and `e2`.
    pub fn add_entity_cannot_link(&mut self, e1: EntityId, e2: EntityId) {
        if e1 != e2 {
            self.entity_cannot_links.insert(ordered_entity_pair(e1, e2));
        }
    }

    /// Checks whether `e1` and `e2` are separated by either an entity-level wall
    /// or any mention-level `Cannot-Link` constraint spanning both clusters.
    pub fn entities_cannot_link(&self, e1: &EntityId, e2: &EntityId) -> bool {
        if e1 == e2 {
            return false;
        }
        let pair = ordered_entity_pair(e1.clone(), e2.clone());
        if self.entity_cannot_links.contains(&pair) {
            return true;
        }
        self.cannot_links.iter().any(|(m1, m2)| {
            matches!(
                (self.assignments.get(m1), self.assignments.get(m2)),
                (Some(c1), Some(c2)) if (c1 == e1 && c2 == e2) || (c1 == e2 && c2 == e1)
            )
        })
    }

    /// Checks whether joining `mention` to `candidate` would violate any hard
    /// `Cannot-Link` constraint against mentions already in `candidate`.
    pub fn mention_cannot_link_entity(&self, mention: &MentionId, candidate: &EntityId) -> bool {
        self.cannot_links.iter().any(|(m1, m2)| {
            if m1 == mention {
                self.assignments.get(m2) == Some(candidate)
            } else if m2 == mention {
                self.assignments.get(m1) == Some(candidate)
            } else {
                false
            }
        })
    }

    /// Returns the direct edge weight between two mentions if present.
    pub fn edge_weight(&self, a: &MentionId, b: &MentionId) -> Option<f64> {
        let (m1, m2) = ordered_mention_pair(a.clone(), b.clone());
        self.edges
            .iter()
            .find(|e| e.m1 == m1 && e.m2 == m2)
            .map(|e| e.weight)
    }
}
