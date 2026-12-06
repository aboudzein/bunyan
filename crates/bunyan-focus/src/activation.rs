//! ACT-R cognitive activation engine (`base-level` decay + `spreading` activation).
//!
//! Models working-memory salience of each [`FocusFrame`] using Anderson & Lebiere
//! (1998) / Anderson et al. (2004):
//!
//! - **Base-level activation:** `B_i(t) = ln(sum_k max(t - t_{i,k}, t_min)^(-d))`
//! - **Spreading activation:** `A_i = B_i + sum_j W_j * S_{ji}` across
//!   `Dominance` and `Precedence` links from frames on the active focus stack,
//!   attenuated by the fan effect `S_{ji} = max(0, S_max - ln(fan_j))`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::frame::{
    EdgeKind, FocusEdge, FocusError, FocusFrame, FocusStatus, FrameId, NodeRef, StepId, Timestamp,
};

/// Tuning parameters for ACT-R base-level and spreading activation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationConfig {
    /// Power-law forgetting exponent `d` (classic ACT-R default `0.5`).
    pub decay: f64,
    /// Minimum age floor `t_min` in seconds avoiding singularity at `t == t_k` (default `1.0`).
    pub min_age_secs: f64,
    /// Maximum rehearsal timestamps retained per frame (default `64`).
    pub max_history_depth: usize,
    /// Total source attention budget `W` split across stack frames (default `1.0`).
    pub total_source_attention: f64,
    /// Maximum associative strength `S_max` before fan-effect attenuation (default `1.6`).
    pub max_associative_strength: f64,
    /// Spread weight applied across `Dominance` edges (default `1.0`).
    pub dominance_spread_weight: f64,
    /// Spread weight applied across `Precedence` edges (default `0.8`).
    pub precedence_spread_weight: f64,
    /// Softmax / logistic temperature scaling total activation `A_i` (default `1.0`).
    pub normalization_temperature: f64,
    /// Fallback `B_i` when a frame has zero recorded accesses (default `-6.0`).
    pub empty_history_floor: f64,
}

impl Default for ActivationConfig {
    fn default() -> Self {
        Self {
            decay: 0.5,
            min_age_secs: 1.0,
            max_history_depth: 64,
            total_source_attention: 1.0,
            max_associative_strength: 1.6,
            dominance_spread_weight: 1.0,
            precedence_spread_weight: 0.8,
            normalization_temperature: 1.0,
            empty_history_floor: -6.0,
        }
    }
}

impl ActivationConfig {
    /// Validates activation parameter bounds.
    ///
    /// # Errors
    /// Returns [`FocusError::InvalidConfig`] when any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FocusError> {
        if !self.decay.is_finite() || self.decay <= 0.0 || self.decay > 2.0 {
            return Err(FocusError::InvalidConfig(
                "activation.decay must be in (0.0, 2.0]".to_owned(),
            ));
        }
        if !self.min_age_secs.is_finite() || self.min_age_secs <= 0.0 {
            return Err(FocusError::InvalidConfig(
                "activation.min_age_secs must be > 0.0".to_owned(),
            ));
        }
        if self.max_history_depth == 0 {
            return Err(FocusError::InvalidConfig(
                "activation.max_history_depth must be >= 1".to_owned(),
            ));
        }
        if !self.total_source_attention.is_finite() || self.total_source_attention < 0.0 {
            return Err(FocusError::InvalidConfig(
                "activation.total_source_attention must be >= 0.0".to_owned(),
            ));
        }
        if !self.normalization_temperature.is_finite() || self.normalization_temperature <= 0.0 {
            return Err(FocusError::InvalidConfig(
                "activation.normalization_temperature must be > 0.0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Complete ACT-R activation telemetry for one [`FocusFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationBreakdown {
    /// Target frame identifier.
    pub frame_id: FrameId,
    /// Power-law rehearsal activation `B_i`.
    pub base_level: f64,
    /// Associative spread `sum_j W_j * S_{ji}` from focus stack sources.
    pub spreading: f64,
    /// Combined activation `A_i = B_i + spreading`.
    pub total: f64,
    /// Logistic normalization `1 / (1 + exp(-A_i / tau))` in `(0.0, 1.0)`.
    pub normalized: f64,
    /// Softmax share across evaluated frames summing to `1.0`.
    pub relative_share: f64,
    /// Number of retained rehearsal accesses contributing to `B_i`.
    pub rehearsal_count: usize,
}

/// Appends an access timestamp and truncates oldest history beyond `max_depth`.
pub fn record_access(history: &mut Vec<Timestamp>, ts: Timestamp, max_depth: usize) {
    history.push(ts);
    if history.len() > max_depth && max_depth > 0 {
        let excess = history.len() - max_depth;
        history.drain(..excess);
    }
}

/// Computes ACT-R base-level activation `B_i(t) = ln(sum_k max(t - t_k, t_min)^(-d))`.
pub fn base_level_activation(
    access_times: &[Timestamp],
    now: Timestamp,
    cfg: &ActivationConfig,
) -> f64 {
    if access_times.is_empty() {
        return cfg.empty_history_floor;
    }
    let start = access_times.len().saturating_sub(cfg.max_history_depth);
    let min_age = cfg.min_age_secs.max(1e-6);
    let mut sum = 0.0_f64;
    for &ts in &access_times[start..] {
        let age = now.elapsed_secs(ts).max(min_age);
        sum += age.powf(-cfg.decay);
    }
    if sum <= 0.0 {
        cfg.empty_history_floor
    } else {
        sum.ln()
    }
}

/// Computes ACT-R base-level + spreading activations across all provided frames.
pub fn compute_activations(
    frames: &[&FocusFrame],
    edges: &[FocusEdge],
    step_owners: &BTreeMap<StepId, FrameId>,
    stack: &[FrameId],
    now: Timestamp,
    cfg: &ActivationConfig,
) -> BTreeMap<FrameId, ActivationBreakdown> {
    if frames.is_empty() {
        return BTreeMap::new();
    }

    let frame_map: BTreeMap<&FrameId, &FocusFrame> = frames.iter().map(|f| (&f.id, *f)).collect();
    let source_weights = compute_source_weights(&frame_map, stack, cfg.total_source_attention);
    let neighbors = build_frame_adjacency(&frame_map, edges, step_owners, cfg);
    let spread_map = compute_spread_map(&source_weights, &neighbors, cfg.max_associative_strength);

    let tau = cfg.normalization_temperature.max(1e-6);
    let mut raw_entries: Vec<(FrameId, f64, f64, f64, usize)> = Vec::with_capacity(frames.len());
    let mut max_total = f64::NEG_INFINITY;

    for frame in frames {
        let b = base_level_activation(&frame.access_times, now, cfg);
        let s = spread_map.get(&frame.id).copied().unwrap_or(0.0);
        let a = b + s;
        if a > max_total {
            max_total = a;
        }
        raw_entries.push((
            frame.id.clone(),
            b,
            s,
            a,
            frame.access_times.len().min(cfg.max_history_depth),
        ));
    }

    let exp_sum: f64 = raw_entries
        .iter()
        .map(|(_, _, _, a, _)| ((a - max_total) / tau).exp())
        .sum::<f64>()
        .max(1e-12);

    let mut out = BTreeMap::new();
    for (id, b, s, a, count) in raw_entries {
        let normalized = 1.0 / (1.0 + (-a / tau).exp());
        let relative_share = ((a - max_total) / tau).exp() / exp_sum;
        out.insert(
            id.clone(),
            ActivationBreakdown {
                frame_id: id,
                base_level: b,
                spreading: s,
                total: a,
                normalized,
                relative_share,
                rehearsal_count: count,
            },
        );
    }
    out
}

fn compute_source_weights(
    frame_map: &BTreeMap<&FrameId, &FocusFrame>,
    stack: &[FrameId],
    total_attention: f64,
) -> BTreeMap<FrameId, f64> {
    let mut source_raw: Vec<(FrameId, f64)> = Vec::new();
    let top_id = stack.last();
    for id in stack {
        if let Some(frame) = frame_map.get(id)
            && frame.status != FocusStatus::Archived
        {
            let w = if top_id == Some(id) { 2.0 } else { 1.0 };
            source_raw.push((id.clone(), w));
        }
    }
    let raw_sum: f64 = source_raw.iter().map(|(_, w)| *w).sum();
    let mut weights: BTreeMap<FrameId, f64> = BTreeMap::new();
    if raw_sum > 0.0 {
        for (id, w) in source_raw {
            *weights.entry(id).or_insert(0.0) += total_attention * (w / raw_sum);
        }
    }
    weights
}

fn build_frame_adjacency(
    frame_map: &BTreeMap<&FrameId, &FocusFrame>,
    edges: &[FocusEdge],
    step_owners: &BTreeMap<StepId, FrameId>,
    cfg: &ActivationConfig,
) -> BTreeMap<FrameId, Vec<(FrameId, f64)>> {
    let mut neighbors: BTreeMap<FrameId, Vec<(FrameId, f64)>> = BTreeMap::new();
    for edge in edges {
        let Some(u) = resolve_node_frame(&edge.from, step_owners) else {
            continue;
        };
        let Some(v) = resolve_node_frame(&edge.to, step_owners) else {
            continue;
        };
        if u == v || !frame_map.contains_key(&u) || !frame_map.contains_key(&v) {
            continue;
        }
        let kind_weight = match edge.kind {
            EdgeKind::Dominance => cfg.dominance_spread_weight,
            EdgeKind::Precedence => cfg.precedence_spread_weight,
        };
        let eff_w = (kind_weight * edge.weight).max(0.0);
        if eff_w > 0.0 {
            neighbors
                .entry(u.clone())
                .or_default()
                .push((v.clone(), eff_w));
            neighbors.entry(v).or_default().push((u, eff_w));
        }
    }
    neighbors
}

fn compute_spread_map(
    source_weights: &BTreeMap<FrameId, f64>,
    neighbors: &BTreeMap<FrameId, Vec<(FrameId, f64)>>,
    max_associative_strength: f64,
) -> BTreeMap<FrameId, f64> {
    let mut spread_map: BTreeMap<FrameId, f64> = BTreeMap::new();
    for (src, w_j) in source_weights {
        let Some(links) = neighbors.get(src) else {
            continue;
        };
        let unique_targets: BTreeSet<&FrameId> = links.iter().map(|(t, _)| t).collect();
        #[expect(clippy::cast_precision_loss)]
        let fan = (unique_targets.len().max(1)) as f64;
        let s_base = (max_associative_strength - fan.ln()).max(0.0);
        if s_base <= 0.0 {
            continue;
        }
        for (dst, link_w) in links {
            *spread_map.entry(dst.clone()).or_insert(0.0) += w_j * s_base * link_w;
        }
    }
    spread_map
}

fn resolve_node_frame(node: &NodeRef, step_owners: &BTreeMap<StepId, FrameId>) -> Option<FrameId> {
    match node {
        NodeRef::Frame(fid) => Some(fid.clone()),
        NodeRef::Step(sid) => step_owners.get(sid).cloned(),
    }
}
