//! Zettelkasten concept graph queries and prerequisite-readiness checks.
//!
//! Spaced repetition without structure reduces understanding to disconnected
//! facts (isolated flashcards). In a Zettelkasten-inspired concept graph:
//!
//! - Concepts link to prerequisites (`Requires`), contrast partners
//!   (`ContrastsWith`), problems they address (`Solves`), containing wholes
//!   (`PartOf`), and generalizations (`Extends`).
//! - Before asking a learner to explain a higher-order concept (say *Transactional
//!   Outbox*), the scheduler can inspect whether its prerequisites (such as
//!   *Dual-Write Problem*) are currently retrievable—or need reinforcement first.
//! - Elaborative interrogation prompts can pull the local graph neighborhood so
//!   questions ask the learner to *connect* and *contrast* rather than merely
//!   recite isolated definitions.
//!
//! All traversals here are read-only, deterministic (`BTreeMap`/`BTreeSet`
//! indexed), and strictly cycle-safe.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::concept::{Concept, ConceptId, ConceptLink, LinkKind};

/// Direction of an incident link relative to a focal concept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    /// Edge originates at the focal concept (`focal --[kind]--> other`).
    Outgoing,
    /// Edge terminates at the focal concept (`other --[kind]--> focal`).
    Incoming,
}

/// One adjacent concept along with the link connecting it to the focal concept.
#[derive(Debug, Clone)]
pub struct Neighbor<'a> {
    /// Whether the link leaves or enters the focal concept.
    pub direction: Direction,
    /// The underlying directed edge.
    pub link: &'a ConceptLink,
    /// The neighbor concept record.
    pub concept: &'a Concept,
}

/// A prerequisite whose current recall probability sits below the readiness floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnreadyPrerequisite {
    /// Prerequisite concept ID.
    pub concept_id: ConceptId,
    /// Human title of the prerequisite concept.
    pub title: String,
    /// Current retrievability (`None` if never reviewed yet).
    pub retrievability: Option<f64>,
}

/// Summary of whether a concept's prerequisites are currently strong enough
/// to support deep recall on the dependent concept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrerequisiteReadiness {
    /// Total distinct transitive prerequisites reachable via [`LinkKind::Requires`].
    pub total: usize,
    /// Count of prerequisites whose retrievability meets `readiness_threshold`.
    pub ready: usize,
    /// Prerequisites that are still unreviewed or below `readiness_threshold`.
    pub unready: Vec<UnreadyPrerequisite>,
    /// `true` when `unready.is_empty()` (vacuously `true` if `total == 0`).
    pub is_ready: bool,
}

/// Bounded local subgraph around one concept, useful for building contrastive
/// or integrative recall prompts.
#[derive(Debug, Clone)]
pub struct LocalNeighborhood<'a> {
    /// Focal concept at the center of the neighborhood.
    pub center: &'a Concept,
    /// Neighboring concepts discovered within `max_hops` (excluding `center`).
    pub related: Vec<&'a Concept>,
    /// Edges connecting the concepts inside this local neighborhood.
    pub links: Vec<&'a ConceptLink>,
}

/// Read-only indexed view over a slice of concepts and links in one scope.
#[derive(Debug, Clone)]
pub struct ConceptGraph<'a> {
    concepts: BTreeMap<&'a ConceptId, &'a Concept>,
    outgoing: BTreeMap<&'a ConceptId, Vec<&'a ConceptLink>>,
    incoming: BTreeMap<&'a ConceptId, Vec<&'a ConceptLink>>,
}

impl<'a> ConceptGraph<'a> {
    /// Builds an indexed graph view from concept and link slices.
    ///
    /// Links whose endpoints do not exist in `concepts` are still stored in the
    /// raw adjacency lists, while graph traversals safely skip missing targets.
    pub fn new(concepts: &'a [Concept], links: &'a [ConceptLink]) -> Self {
        let mut concept_map = BTreeMap::new();
        for c in concepts {
            concept_map.insert(&c.id, c);
        }

        let mut outgoing: BTreeMap<&'a ConceptId, Vec<&'a ConceptLink>> = BTreeMap::new();
        let mut incoming: BTreeMap<&'a ConceptId, Vec<&'a ConceptLink>> = BTreeMap::new();
        for link in links {
            outgoing.entry(&link.from).or_default().push(link);
            incoming.entry(&link.to).or_default().push(link);
        }

        Self {
            concepts: concept_map,
            outgoing,
            incoming,
        }
    }

    /// Looks up a concept by ID.
    pub fn concept(&self, id: &ConceptId) -> Option<&'a Concept> {
        self.concepts.get(id).copied()
    }

    /// Returns all outgoing links from `id`.
    pub fn outgoing(&self, id: &ConceptId) -> &[&'a ConceptLink] {
        self.outgoing.get(id).map_or(&[], Vec::as_slice)
    }

    /// Returns all incoming links targeting `id`.
    pub fn incoming(&self, id: &ConceptId) -> &[&'a ConceptLink] {
        self.incoming.get(id).map_or(&[], Vec::as_slice)
    }

    /// Returns all one-hop neighbors of `id` (both outgoing and incoming) where
    /// the opposite concept is present in the graph.
    pub fn neighbors(&self, id: &ConceptId) -> Vec<Neighbor<'a>> {
        let mut out = Vec::new();
        for link in self.outgoing(id) {
            if let Some(concept) = self.concept(&link.to) {
                out.push(Neighbor {
                    direction: Direction::Outgoing,
                    link,
                    concept,
                });
            }
        }
        for link in self.incoming(id) {
            if let Some(concept) = self.concept(&link.from) {
                out.push(Neighbor {
                    direction: Direction::Incoming,
                    link,
                    concept,
                });
            }
        }
        out
    }

    /// Returns direct prerequisites of `id` (`id --Requires--> prereq`).
    pub fn direct_prerequisites(&self, id: &ConceptId) -> Vec<&'a Concept> {
        self.outgoing(id)
            .iter()
            .filter(|link| link.kind == LinkKind::Requires)
            .filter_map(|link| self.concept(&link.to))
            .collect()
    }

    /// Returns all transitive prerequisites of `id` via breadth-first traversal
    /// over [`LinkKind::Requires`] edges.
    ///
    /// Cycle-safe: even if the prerequisite graph contains a cycle (`A -> B -> A`),
    /// each visited node is recorded at most once and `id` itself is never returned
    /// as its own prerequisite.
    pub fn all_prerequisites(&self, id: &ConceptId) -> Vec<&'a Concept> {
        let mut visited: BTreeSet<&'a ConceptId> = BTreeSet::new();
        let mut queue: VecDeque<&'a ConceptId> = VecDeque::new();
        let mut result = Vec::new();

        for link in self.outgoing(id) {
            if link.kind == LinkKind::Requires
                && &link.to != id
                && let Some(concept) = self.concept(&link.to)
                && visited.insert(&concept.id)
            {
                queue.push_back(&concept.id);
                result.push(concept);
            }
        }

        while let Some(curr) = queue.pop_front() {
            for link in self.outgoing(curr) {
                if link.kind == LinkKind::Requires
                    && &link.to != id
                    && let Some(concept) = self.concept(&link.to)
                    && visited.insert(&concept.id)
                {
                    queue.push_back(&concept.id);
                    result.push(concept);
                }
            }
        }

        result
    }

    /// Returns `true` if the `Requires` subgraph contains at least one directed cycle.
    ///
    /// Knowledge graphs do occasionally accumulate circular dependencies as notes
    /// evolve; [`Self::all_prerequisites`] handles cycles safely, and this check lets
    /// authoring tools flag circular prerequisites for refactoring.
    pub fn has_prerequisite_cycle(&self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mark {
            Visiting,
            Done,
        }

        fn dfs<'a>(
            node: &'a ConceptId,
            graph: &ConceptGraph<'a>,
            marks: &mut BTreeMap<&'a ConceptId, Mark>,
        ) -> bool {
            marks.insert(node, Mark::Visiting);
            for link in graph.outgoing(node) {
                if link.kind != LinkKind::Requires || graph.concept(&link.to).is_none() {
                    continue;
                }
                match marks.get(&link.to).copied() {
                    Some(Mark::Visiting) => return true,
                    None if dfs(&link.to, graph, marks) => return true,
                    Some(Mark::Done) | None => {}
                }
            }
            marks.insert(node, Mark::Done);
            false
        }

        let mut marks: BTreeMap<&'a ConceptId, Mark> = BTreeMap::new();
        for id in self.concepts.keys().copied() {
            if !marks.contains_key(id) && dfs(id, self, &mut marks) {
                return true;
            }
        }
        false
    }

    /// Checks whether all transitive prerequisites of `id` meet `readiness_threshold`.
    ///
    /// Unreviewed prerequisites (`retrievability_of(id) == None`) are treated as
    /// unready because the learner has not yet demonstrated active recall of them.
    pub fn prerequisite_readiness(
        &self,
        id: &ConceptId,
        retrievability_of: impl Fn(&ConceptId) -> Option<f64>,
        readiness_threshold: f64,
    ) -> PrerequisiteReadiness {
        let prereqs = self.all_prerequisites(id);
        let total = prereqs.len();
        let mut ready = 0usize;
        let mut unready = Vec::new();

        for prereq in prereqs {
            let r = retrievability_of(&prereq.id);
            match r {
                Some(val) if val >= readiness_threshold => ready += 1,
                _ => unready.push(UnreadyPrerequisite {
                    concept_id: prereq.id.clone(),
                    title: prereq.title.clone(),
                    retrievability: r,
                }),
            }
        }

        PrerequisiteReadiness {
            total,
            ready,
            is_ready: unready.is_empty(),
            unready,
        }
    }

    /// Extracts an undirected `max_hops` Zettelkasten neighborhood centered on `center`.
    ///
    /// Returns `None` if `center` is absent from the graph.
    pub fn local_neighborhood(
        &self,
        center: &ConceptId,
        max_hops: usize,
    ) -> Option<LocalNeighborhood<'a>> {
        let center_concept = self.concept(center)?;

        let mut visited: BTreeSet<&'a ConceptId> = BTreeSet::new();
        visited.insert(&center_concept.id);

        let mut frontier: VecDeque<(&'a ConceptId, usize)> = VecDeque::new();
        frontier.push_back((&center_concept.id, 0));

        let mut related = Vec::new();

        while let Some((curr, depth)) = frontier.pop_front() {
            if depth >= max_hops {
                continue;
            }
            for neighbor in self.neighbors(curr) {
                if visited.insert(&neighbor.concept.id) {
                    related.push(neighbor.concept);
                    frontier.push_back((&neighbor.concept.id, depth + 1));
                }
            }
        }

        // Collect every link whose endpoints both lie inside the discovered neighborhood.
        let mut links = Vec::new();
        for id in &visited {
            for link in self.outgoing(id) {
                if visited.contains(&link.to) {
                    links.push(*link);
                }
            }
        }

        Some(LocalNeighborhood {
            center: center_concept,
            related,
            links,
        })
    }
}
