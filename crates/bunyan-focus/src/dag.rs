//! Dual DAG engine (`Precedence` + `Dominance`) for `bunyan-focus`.
//!
//! Manages two separate acyclic graphs:
//! - **`Precedence` DAG (`Blocking -> Blocked`):** enforces step and frame
//!   ordering constraints, rejects dependency cycles deterministically, and
//!   computes unblocked actionable [`FocusStep`]s.
//! - **`Dominance` DAG (`Parent -> Child`):** models hierarchical task
//!   decomposition, propagates parent-level blockers down to descendant steps,
//!   and rolls up weighted progress bottom-up from leaf steps to root goals.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::frame::{
    EdgeKind, FocusEdge, FocusError, FocusFrame, FocusStatus, FocusStep, FrameId, NodeRef, StepId,
    StepStatus,
};

/// Bottom-up progress and readiness telemetry for a single [`FocusFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameProgress {
    /// Target frame identifier.
    pub frame_id: FrameId,
    /// Weighted completion ratio in `[0.0, 1.0]`.
    pub progress: f64,
    /// Sum of completed step and weighted child progress.
    pub completed_weight: f64,
    /// Sum of non-skipped step and weighted child capacities.
    pub total_weight: f64,
    /// Number of unblocked `Todo` / `Doing` steps directly owned by this frame.
    pub ready_step_count: usize,
    /// Number of non-terminal steps on this frame blocked by precedence or status.
    pub blocked_step_count: usize,
    /// Count of non-archived descendant frames reachable under `Dominance`.
    pub descendant_count: usize,
}

/// Validates a candidate [`FocusEdge`] against endpoints, duplicates, and cycles.
///
/// # Errors
/// - [`FocusError::InvalidEdge`] if endpoints do not exist, are wrong node kinds
///   (`Dominance` requires frames), or the exact edge already exists.
/// - [`FocusError::CycleDetected`] if adding `new_edge` closes a cycle within `new_edge.kind`.
pub fn validate_new_edge(
    existing_edges: &[FocusEdge],
    new_edge: &FocusEdge,
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
) -> Result<(), FocusError> {
    if !new_edge.weight.is_finite() || new_edge.weight <= 0.0 {
        return Err(FocusError::InvalidEdge(
            "edge weight must be finite and > 0.0".to_owned(),
        ));
    }

    match new_edge.kind {
        EdgeKind::Dominance => {
            if !matches!(new_edge.from, NodeRef::Frame(_))
                || !matches!(new_edge.to, NodeRef::Frame(_))
            {
                return Err(FocusError::InvalidEdge(
                    "dominance edges may only connect Frame nodes".to_owned(),
                ));
            }
        }
        EdgeKind::Precedence => {}
    }

    ensure_node_exists(&new_edge.from, frames, steps)?;
    ensure_node_exists(&new_edge.to, frames, steps)?;

    if existing_edges
        .iter()
        .any(|e| e.kind == new_edge.kind && e.from == new_edge.from && e.to == new_edge.to)
    {
        return Err(FocusError::InvalidEdge(format!(
            "duplicate {} edge {} -> {}",
            new_edge.kind, new_edge.from, new_edge.to
        )));
    }

    if new_edge.from == new_edge.to {
        return Err(FocusError::CycleDetected {
            kind: new_edge.kind,
            path: vec![new_edge.from.clone(), new_edge.to.clone()],
        });
    }

    if let Some(subpath) =
        find_path_same_kind(existing_edges, new_edge.kind, &new_edge.to, &new_edge.from)
    {
        let mut path = Vec::with_capacity(subpath.len() + 1);
        path.push(new_edge.from.clone());
        path.extend(subpath);
        return Err(FocusError::CycleDetected {
            kind: new_edge.kind,
            path,
        });
    }

    Ok(())
}

/// Computes a deterministic Kahn topological sort over `nodes` restricted to `kind`.
///
/// # Errors
/// Returns [`FocusError::CycleDetected`] if existing edges of `kind` contain a cycle.
pub fn topological_order(
    nodes: &BTreeSet<NodeRef>,
    edges: &[FocusEdge],
    kind: EdgeKind,
) -> Result<Vec<NodeRef>, FocusError> {
    let mut indegree: BTreeMap<NodeRef, usize> = nodes.iter().map(|n| (n.clone(), 0)).collect();
    let mut adj: BTreeMap<NodeRef, Vec<NodeRef>> = BTreeMap::new();

    for edge in edges {
        if edge.kind != kind {
            continue;
        }
        if !nodes.contains(&edge.from) || !nodes.contains(&edge.to) {
            continue;
        }
        adj.entry(edge.from.clone())
            .or_default()
            .push(edge.to.clone());
        *indegree.entry(edge.to.clone()).or_insert(0) += 1;
    }

    for list in adj.values_mut() {
        list.sort();
        list.dedup();
    }

    let mut ready: BTreeSet<NodeRef> = indegree
        .iter()
        .filter(|&(_, deg)| *deg == 0)
        .map(|(node, _)| node.clone())
        .collect();
    let mut ordered = Vec::with_capacity(nodes.len());

    while let Some(curr) = ready.pop_first() {
        ordered.push(curr.clone());
        if let Some(nexts) = adj.get(&curr) {
            for next in nexts {
                if let Some(deg) = indegree.get_mut(next) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(next.clone());
                    }
                }
            }
        }
    }

    if ordered.len() != nodes.len() {
        let remaining: Vec<NodeRef> = nodes
            .iter()
            .filter(|n| indegree.get(*n).copied().unwrap_or(0) > 0)
            .cloned()
            .collect();
        return Err(FocusError::CycleDetected {
            kind,
            path: remaining,
        });
    }

    Ok(ordered)
}

/// Maps each blocked non-terminal step ID to its unsatisfied [`NodeRef`] blockers.
///
/// Includes direct step-level `Precedence` blockers as well as unsatisfied
/// `Precedence` blockers attached to any `Dominance` ancestor frame (including
/// the owning frame itself).
pub fn compute_blocked_steps(
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
    edges: &[FocusEdge],
) -> BTreeMap<StepId, Vec<NodeRef>> {
    let mut dom_parents: BTreeMap<FrameId, Vec<FrameId>> = BTreeMap::new();
    let mut prec_incoming: BTreeMap<NodeRef, Vec<NodeRef>> = BTreeMap::new();

    for edge in edges {
        match edge.kind {
            EdgeKind::Dominance => {
                if let (NodeRef::Frame(p), NodeRef::Frame(c)) = (&edge.from, &edge.to) {
                    dom_parents.entry(c.clone()).or_default().push(p.clone());
                }
            }
            EdgeKind::Precedence => {
                prec_incoming
                    .entry(edge.to.clone())
                    .or_default()
                    .push(edge.from.clone());
            }
        }
    }

    let mut blocked = BTreeMap::new();
    for step in steps.values() {
        if step.status.is_terminal() {
            continue;
        }
        let Some(owner) = frames.get(&step.frame_id) else {
            continue;
        };
        if matches!(owner.status, FocusStatus::Completed | FocusStatus::Archived) {
            continue;
        }

        let mut unsatisfied: BTreeSet<NodeRef> = BTreeSet::new();

        // Direct step blockers.
        if let Some(blockers) = prec_incoming.get(&NodeRef::Step(step.id.clone())) {
            for blocker in blockers {
                if !is_blocker_satisfied(blocker, frames, steps) {
                    unsatisfied.insert(blocker.clone());
                }
            }
        }

        // Owning frame + Dominance ancestor blockers.
        for ancestor in collect_ancestors(&step.frame_id, &dom_parents) {
            if let Some(blockers) = prec_incoming.get(&NodeRef::Frame(ancestor)) {
                for blocker in blockers {
                    if !is_blocker_satisfied(blocker, frames, steps) {
                        unsatisfied.insert(blocker.clone());
                    }
                }
            }
        }

        if !unsatisfied.is_empty() {
            blocked.insert(step.id.clone(), unsatisfied.into_iter().collect());
        }
    }

    blocked
}

/// Returns actionable `Todo` / `Doing` [`StepId`]s with zero unsatisfied blockers,
/// ordered deterministically by precedence topological rank, focus-stack priority,
/// and [`StepId`].
pub fn ready_steps(
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
    edges: &[FocusEdge],
    stack: &[FrameId],
) -> Vec<StepId> {
    let blocked = compute_blocked_steps(frames, steps, edges);
    let mut all_nodes: BTreeSet<NodeRef> = BTreeSet::new();
    for fid in frames.keys() {
        all_nodes.insert(NodeRef::Frame(fid.clone()));
    }
    for sid in steps.keys() {
        all_nodes.insert(NodeRef::Step(sid.clone()));
    }

    let topo_ranks: BTreeMap<NodeRef, usize> =
        topological_order(&all_nodes, edges, EdgeKind::Precedence)
            .unwrap_or_else(|_| all_nodes.into_iter().collect())
            .into_iter()
            .enumerate()
            .map(|(idx, node)| (node, idx))
            .collect();

    let top_frame = stack.last();
    let stack_pos: BTreeMap<&FrameId, usize> = stack
        .iter()
        .rev()
        .enumerate()
        .map(|(rev_idx, fid)| (fid, rev_idx))
        .collect();

    let mut ready: Vec<&FocusStep> = steps
        .values()
        .filter(|step| {
            matches!(step.status, StepStatus::Todo | StepStatus::Doing)
                && frames.get(&step.frame_id).is_some_and(|f| {
                    !matches!(f.status, FocusStatus::Completed | FocusStatus::Archived)
                })
                && !blocked.contains_key(&step.id)
        })
        .collect();

    ready.sort_by(|a, b| {
        let a_rank = topo_ranks
            .get(&NodeRef::Step(a.id.clone()))
            .copied()
            .unwrap_or(usize::MAX);
        let b_rank = topo_ranks
            .get(&NodeRef::Step(b.id.clone()))
            .copied()
            .unwrap_or(usize::MAX);
        let a_stack = if top_frame == Some(&a.frame_id) {
            0
        } else {
            stack_pos.get(&a.frame_id).map_or(usize::MAX, |p| p + 1)
        };
        let b_stack = if top_frame == Some(&b.frame_id) {
            0
        } else {
            stack_pos.get(&b.frame_id).map_or(usize::MAX, |p| p + 1)
        };

        let a_doing = usize::from(a.status != StepStatus::Doing);
        let b_doing = usize::from(b.status != StepStatus::Doing);

        a_stack
            .cmp(&b_stack)
            .then_with(|| a_doing.cmp(&b_doing))
            .then_with(|| a_rank.cmp(&b_rank))
            .then_with(|| a.id.cmp(&b.id))
    });

    ready.into_iter().map(|s| s.id.clone()).collect()
}

/// Computes bottom-up weighted progress across the `Dominance` DAG.
///
/// # Errors
/// Returns [`FocusError::CycleDetected`] if the `Dominance` graph contains a cycle.
pub fn compute_progress_rollup(
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
    edges: &[FocusEdge],
) -> Result<BTreeMap<FrameId, FrameProgress>, FocusError> {
    let frame_nodes: BTreeSet<NodeRef> =
        frames.keys().map(|id| NodeRef::Frame(id.clone())).collect();
    let topo = topological_order(&frame_nodes, edges, EdgeKind::Dominance)?;

    let blocked = compute_blocked_steps(frames, steps, edges);
    let mut own_steps: BTreeMap<&FrameId, Vec<&FocusStep>> = BTreeMap::new();
    for step in steps.values() {
        own_steps.entry(&step.frame_id).or_default().push(step);
    }

    let mut children: BTreeMap<FrameId, Vec<(FrameId, f64)>> = BTreeMap::new();
    for edge in edges {
        if edge.kind == EdgeKind::Dominance
            && let (NodeRef::Frame(p), NodeRef::Frame(c)) = (&edge.from, &edge.to)
            && frames.contains_key(p)
            && frames.contains_key(c)
        {
            children
                .entry(p.clone())
                .or_default()
                .push((c.clone(), edge.weight));
        }
    }

    let mut descendants_cache: BTreeMap<FrameId, BTreeSet<FrameId>> = BTreeMap::new();
    let mut result: BTreeMap<FrameId, FrameProgress> = BTreeMap::new();

    // Reverse topological order visits leaves before parents.
    for node in topo.into_iter().rev() {
        let NodeRef::Frame(fid) = node else {
            continue;
        };
        let frame = &frames[&fid];

        let mut own_total = 0.0;
        let mut own_done = 0.0;
        let mut ready_count = 0_usize;
        let mut blocked_count = 0_usize;

        if let Some(fsteps) = own_steps.get(&fid) {
            for s in fsteps {
                if s.status != StepStatus::Skipped {
                    own_total += s.weight;
                    if s.status == StepStatus::Done {
                        own_done += s.weight;
                    }
                }
                if !s.status.is_terminal()
                    && !matches!(frame.status, FocusStatus::Completed | FocusStatus::Archived)
                {
                    if s.status == StepStatus::Blocked || blocked.contains_key(&s.id) {
                        blocked_count += 1;
                    } else {
                        ready_count += 1;
                    }
                }
            }
        }

        let mut child_total = 0.0;
        let mut child_done = 0.0;
        let mut desc_set: BTreeSet<FrameId> = BTreeSet::new();

        if let Some(child_links) = children.get(&fid) {
            for (cid, edge_w) in child_links {
                let child_frame = &frames[cid];
                if child_frame.status == FocusStatus::Archived {
                    continue;
                }
                desc_set.insert(cid.clone());
                if let Some(sub) = descendants_cache.get(cid) {
                    desc_set.extend(sub.iter().cloned());
                }
                let child_prog = result.get(cid).map_or(0.0, |p| p.progress);
                let w = (*edge_w * child_frame.priority).max(0.01);
                child_total += w;
                child_done += w * child_prog;
            }
        }

        let total_weight = own_total + child_total;
        let completed_weight = own_done + child_done;
        let progress = if total_weight > 0.0 {
            (completed_weight / total_weight).clamp(0.0, 1.0)
        } else if frame.status == FocusStatus::Completed {
            1.0
        } else {
            0.0
        };

        let descendant_count = desc_set.len();
        descendants_cache.insert(fid.clone(), desc_set);
        result.insert(
            fid.clone(),
            FrameProgress {
                frame_id: fid,
                progress,
                completed_weight,
                total_weight,
                ready_step_count: ready_count,
                blocked_step_count: blocked_count,
                descendant_count,
            },
        );
    }

    Ok(result)
}

fn ensure_node_exists(
    node: &NodeRef,
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
) -> Result<(), FocusError> {
    match node {
        NodeRef::Frame(fid) if frames.contains_key(fid) => Ok(()),
        NodeRef::Frame(fid) => Err(FocusError::FrameNotFound(fid.clone())),
        NodeRef::Step(sid) if steps.contains_key(sid) => Ok(()),
        NodeRef::Step(sid) => Err(FocusError::StepNotFound(sid.clone())),
    }
}

fn find_path_same_kind(
    edges: &[FocusEdge],
    kind: EdgeKind,
    start: &NodeRef,
    goal: &NodeRef,
) -> Option<Vec<NodeRef>> {
    let mut adj: BTreeMap<&NodeRef, BTreeSet<&NodeRef>> = BTreeMap::new();
    for e in edges {
        if e.kind == kind {
            adj.entry(&e.from).or_default().insert(&e.to);
        }
    }

    let mut queue: VecDeque<&NodeRef> = VecDeque::new();
    let mut parent: BTreeMap<&NodeRef, Option<&NodeRef>> = BTreeMap::new();
    queue.push_back(start);
    parent.insert(start, None);

    while let Some(curr) = queue.pop_front() {
        if curr == goal {
            let mut path = Vec::new();
            let mut cur = Some(curr);
            while let Some(n) = cur {
                path.push(n.clone());
                cur = parent.get(n).copied().flatten();
            }
            path.reverse();
            return Some(path);
        }
        if let Some(nexts) = adj.get(curr) {
            for &next in nexts {
                if !parent.contains_key(next) {
                    parent.insert(next, Some(curr));
                    queue.push_back(next);
                }
            }
        }
    }
    None
}

fn collect_ancestors(
    frame_id: &FrameId,
    dom_parents: &BTreeMap<FrameId, Vec<FrameId>>,
) -> BTreeSet<FrameId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![frame_id.clone()];
    while let Some(curr) = stack.pop() {
        if visited.insert(curr.clone())
            && let Some(parents) = dom_parents.get(&curr)
        {
            for p in parents {
                if !visited.contains(p) {
                    stack.push(p.clone());
                }
            }
        }
    }
    visited
}

fn is_blocker_satisfied(
    blocker: &NodeRef,
    frames: &BTreeMap<FrameId, FocusFrame>,
    steps: &BTreeMap<StepId, FocusStep>,
) -> bool {
    match blocker {
        NodeRef::Step(sid) => steps.get(sid).is_some_and(|s| s.status.is_satisfied()),
        NodeRef::Frame(fid) => frames
            .get(fid)
            .is_some_and(|f| f.status == FocusStatus::Completed),
    }
}
