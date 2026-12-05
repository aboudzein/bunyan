//! **4-Layer Stability Stratification**, pure-Rust **SHA-256** canonical prefix
//! hashing, **KV-Cache TTL Trigger Policy**, and **Token-Cost Economics**.
//!
//! # Why Prefix Stability Beats Clever Mid-Prompt Edits
//!
//! Transformer prefix / KV caches only hit when the prompt prefix matches
//! **byte for byte** from token zero up to the first changed offset. Inserting
//! a timestamp, active task count, or diagnostic status block near the top of
//! the prompt invalidates every downstream token on every single turn, multiplying
//! effective token cost by $\alpha = r_{\text{write}} / r_{\text{read}} = 12.5\times$
//! under standard provider pricing (`1.25x` write vs. `0.10x` cached read).
//!
//! [`StratifiedPrompt`] isolates mutations strictly at the tail:
//!
//! ```text
//! [ Layer 0: Frozen     ]  Immutable rules, schemas, safety invariants
//! [ Layer 1: Warm       ]  Project constraints, accepted decisions, facts
//! [ Layer 2: Working    ]  Append-only conversation turns & masked stubs
//! [ Layer 3: WakePacket ]  Dynamic per-turn cue (changes here never bust 0..2)
//! ```
//!
//! # Cold-Reset vs. Warm-Resume Break-Even Inequality
//!
//! Resetting an inflated `T_curr` session into a fresh compacted checkpoint of
//! size `T_comp` pays a one-time cold cache write on `T_comp`, then saves
//! `(T_curr - T_comp) * r_read` on every subsequent turn. A reset strictly
//! beats a warm resume after:
//!
//! $$K^* = \frac{(\alpha - 1) \, T_{\text{comp}}}{T_{\text{curr}} - T_{\text{comp}}}, \qquad \alpha = \frac{r_{\text{write}}}{r_{\text{read}}}$$

use serde::{Deserialize, Serialize};

use crate::item::{CacheLayer, ContextItem};

/// Items partitioned strictly by [`CacheLayer`] and sorted deterministically
/// within each layer by `(turn_index, id)`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StratifiedPrompt {
    /// Layer 0: immutable instructions and schemas.
    pub frozen: Vec<ContextItem>,
    /// Layer 1: durable constraints, decisions, and facts.
    pub warm: Vec<ContextItem>,
    /// Layer 2: append-only turns, tool outputs, and compact masked stubs.
    pub working: Vec<ContextItem>,
    /// Layer 3: dynamic tail cue placed after all stable layers.
    pub wake_packet: Vec<ContextItem>,
}

impl StratifiedPrompt {
    /// Stratifies an arbitrary slice of items into canonical layer order.
    pub fn from_items(items: &[ContextItem]) -> Self {
        let mut out = Self::default();
        for item in items {
            match item.layer {
                CacheLayer::Frozen => out.frozen.push(item.clone()),
                CacheLayer::Warm => out.warm.push(item.clone()),
                CacheLayer::Working => out.working.push(item.clone()),
                CacheLayer::WakePacket => out.wake_packet.push(item.clone()),
            }
        }
        let by_turn_then_id = |a: &ContextItem, b: &ContextItem| {
            a.turn_index
                .cmp(&b.turn_index)
                .then_with(|| a.id.cmp(&b.id))
        };
        out.frozen.sort_by(by_turn_then_id);
        out.warm.sort_by(by_turn_then_id);
        out.working.sort_by(by_turn_then_id);
        out.wake_packet.sort_by(by_turn_then_id);
        out
    }

    /// Iterates across all items in canonical prefix order (`Frozen -> Warm -> Working -> WakePacket`).
    pub fn ordered_items(&self) -> impl Iterator<Item = &ContextItem> {
        self.frozen
            .iter()
            .chain(self.warm.iter())
            .chain(self.working.iter())
            .chain(self.wake_packet.iter())
    }

    /// Computes cumulative SHA-256 prefix fingerprints across all four layer boundaries.
    pub fn fingerprint(&self) -> PrefixFingerprint {
        let mut hasher = Sha256::new();

        feed_layer(&mut hasher, b"L0:frozen", &self.frozen);
        let frozen_hash = hasher.clone().finalize_hex();
        let frozen_tokens = sum_tokens(&self.frozen);

        feed_layer(&mut hasher, b"L1:warm", &self.warm);
        let frozen_warm_hash = hasher.clone().finalize_hex();
        let warm_tokens = sum_tokens(&self.warm);

        feed_layer(&mut hasher, b"L2:working", &self.working);
        let frozen_warm_working_hash = hasher.clone().finalize_hex();
        let working_tokens = sum_tokens(&self.working);

        feed_layer(&mut hasher, b"L3:wake_packet", &self.wake_packet);
        let full_hash = hasher.finalize_hex();
        let wake_tokens = sum_tokens(&self.wake_packet);

        let total_tokens = frozen_tokens
            .saturating_add(warm_tokens)
            .saturating_add(working_tokens)
            .saturating_add(wake_tokens);

        PrefixFingerprint {
            frozen_hash,
            frozen_warm_hash,
            frozen_warm_working_hash,
            full_hash,
            frozen_tokens,
            warm_tokens,
            working_tokens,
            wake_tokens,
            total_tokens,
        }
    }
}

/// Cumulative SHA-256 boundary hashes and token counts across all four layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixFingerprint {
    /// SHA-256 of canonical `Frozen` layer.
    pub frozen_hash: String,
    /// Cumulative SHA-256 of `Frozen || Warm`.
    pub frozen_warm_hash: String,
    /// Cumulative SHA-256 of `Frozen || Warm || Working`.
    pub frozen_warm_working_hash: String,
    /// Cumulative SHA-256 of all four layers including `WakePacket`.
    pub full_hash: String,
    /// Tokens inside `Frozen`.
    pub frozen_tokens: u32,
    /// Tokens inside `Warm`.
    pub warm_tokens: u32,
    /// Tokens inside `Working`.
    pub working_tokens: u32,
    /// Tokens inside `WakePacket`.
    pub wake_tokens: u32,
    /// Sum of tokens across all four layers.
    pub total_tokens: u32,
}

/// Computes how many prefix tokens hit cache between two consecutive
/// [`PrefixFingerprint`]s at layer granularity.
pub fn cached_prefix_tokens(prev: &PrefixFingerprint, curr: &PrefixFingerprint) -> u32 {
    if prev.full_hash == curr.full_hash {
        curr.total_tokens
    } else if prev.frozen_warm_working_hash == curr.frozen_warm_working_hash {
        curr.frozen_tokens
            .saturating_add(curr.warm_tokens)
            .saturating_add(curr.working_tokens)
    } else if prev.frozen_warm_hash == curr.frozen_warm_hash {
        curr.frozen_tokens.saturating_add(curr.warm_tokens)
    } else if prev.frozen_hash == curr.frozen_hash {
        curr.frozen_tokens
    } else {
        0
    }
}

/// Computes exact item-level common prefix tokens across two [`StratifiedPrompt`]s.
///
/// Useful when `Working` grows strictly by appending new turns, leaving all
/// earlier `Working` items cached on the provider prefix.
pub fn longest_common_prefix_tokens(prev: &StratifiedPrompt, curr: &StratifiedPrompt) -> u32 {
    let mut hit_tokens: u32 = 0;
    for (a, b) in prev.ordered_items().zip(curr.ordered_items()) {
        if a.layer == b.layer
            && a.id == b.id
            && a.kind == b.kind
            && a.epistemic == b.epistemic
            && a.turn_index == b.turn_index
            && a.content == b.content
        {
            hit_tokens = hit_tokens.saturating_add(b.tokens);
        } else {
            break;
        }
    }
    hit_tokens
}

/// Provider prompt caching pricing and TTL parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachePricing {
    /// Base uncached input price in USD per 1,000,000 tokens (default `$3.00`).
    pub input_cost_per_million: f64,
    /// Multiplier on uncached/cache-write tokens (default `1.25`, i.e., `$3.75/M`).
    pub cache_write_multiplier: f64,
    /// Multiplier on cached-prefix read tokens (default `0.10`, i.e., `$0.30/M`).
    pub cache_read_multiplier: f64,
    /// Provider KV-cache Time-To-Live in seconds (default `300` seconds = 5 minutes).
    pub cache_ttl_secs: u64,
}

impl Default for CachePricing {
    fn default() -> Self {
        Self {
            input_cost_per_million: 3.0,
            cache_write_multiplier: 1.25,
            cache_read_multiplier: 0.10,
            cache_ttl_secs: 300,
        }
    }
}

impl CachePricing {
    /// Cache-write rate in USD per single token.
    pub fn write_usd_per_token(&self) -> f64 {
        (self.input_cost_per_million * self.cache_write_multiplier) / 1_000_000.0
    }

    /// Cached-read rate in USD per single token.
    pub fn read_usd_per_token(&self) -> f64 {
        (self.input_cost_per_million * self.cache_read_multiplier) / 1_000_000.0
    }
}

/// Total read/write token volume and USD cost for a single caching strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheCostBreakdown {
    /// Human-readable strategy label.
    pub strategy_name: String,
    /// Aggregate tokens billed at the cached-read discount rate.
    pub cached_read_tokens: u64,
    /// Aggregate tokens billed at the cache-write / uncached rate.
    pub written_tokens: u64,
    /// Total USD cost across all simulated turns.
    pub total_cost_usd: f64,
}

/// Three-way comparison across `BrokenPrefix`, `StratifiedWarm`, and `ColdReset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheCostComparison {
    /// Mid-prompt edits breaking prefix cache on every single turn.
    pub broken_prefix: CacheCostBreakdown,
    /// Stratified `--resume` keeping prefix append-only (or cold-miss on Turn 1 if TTL expired).
    pub stratified_warm: CacheCostBreakdown,
    /// Fresh session started from a compacted checkpoint (`compact_tokens`).
    pub cold_reset: CacheCostBreakdown,
    /// Minimum remaining turns $K^*$ needed for a warm cold-reset to break even.
    pub break_even_turns: f64,
    /// Whether `idle_secs < cache_ttl_secs` held before Turn 1.
    pub cache_was_warm: bool,
    /// USD saved by choosing `ColdReset` over `StratifiedWarm` (`> 0` favors reset).
    pub reset_saves_vs_warm_usd: f64,
    /// USD saved by choosing `ColdReset` over `BrokenPrefix`.
    pub reset_saves_vs_broken_usd: f64,
}

/// Exact analytical break-even turn horizon $K^*$ for a warm cold-reset:
///
/// $$K^* = \frac{(\alpha - 1)\, T_{\text{comp}}}{T_{\text{curr}} - T_{\text{comp}}}, \qquad \alpha = \frac{r_{\text{write}}}{r_{\text{read}}}$$
///
/// Returns `f64::INFINITY` when `compact_tokens >= current_tokens` or
/// `cache_write_multiplier <= cache_read_multiplier`.
pub fn break_even_turns(current_tokens: u32, compact_tokens: u32, pricing: &CachePricing) -> f64 {
    if compact_tokens >= current_tokens {
        return f64::INFINITY;
    }
    let read_mult = pricing.cache_read_multiplier;
    if read_mult <= 0.0 || pricing.cache_write_multiplier <= read_mult {
        return f64::INFINITY;
    }
    let alpha = pricing.cache_write_multiplier / read_mult;
    ((alpha - 1.0) * f64::from(compact_tokens))
        / f64::from(current_tokens.saturating_sub(compact_tokens))
}

/// Exact multi-turn cost comparator across `BrokenPrefix`, `StratifiedWarm`,
/// and `ColdReset`.
///
/// For $K = \text{remaining\_turns}$, per-turn growth $d = \text{avg\_new\_tokens\_per\_turn}$,
/// and tail cue $w = \text{wake\_packet\_tokens}$:
/// - `BrokenPrefix`: invalidates cache every turn $j = 1 \dots K$, writing
///   $T_{\text{curr}} + j d + w$ per turn.
/// - `StratifiedWarm` (warm TTL): reads $T_{\text{curr}} + (j - 1)d$ and
///   writes $d + w$ on every turn $j = 1 \dots K$ (if TTL expired, Turn 1 pays
///   a full cold write on $T_{\text{curr}} + d + w$).
/// - `ColdReset`: writes $T_{\text{comp}} + d + w$ on Turn 1, then reads
///   $T_{\text{comp}} + (j - 1)d$ and writes $d + w$ across Turns $2 \dots K$.
pub fn compare_cache_strategies(
    current_tokens: u32,
    compact_tokens: u32,
    remaining_turns: u32,
    avg_new_tokens_per_turn: u32,
    wake_packet_tokens: u32,
    idle_secs: u64,
    pricing: &CachePricing,
) -> CacheCostComparison {
    let cache_was_warm = idle_secs < pricing.cache_ttl_secs;
    let k = u64::from(remaining_turns);
    let t_curr = u64::from(current_tokens);
    let t_cmp = u64::from(compact_tokens);
    let d = u64::from(avg_new_tokens_per_turn);
    let w = u64::from(wake_packet_tokens);

    let r_write = pricing.write_usd_per_token();
    let r_read = pricing.read_usd_per_token();

    let (broken_read, broken_write, warm_read, warm_write, reset_read, reset_write) = if k == 0 {
        (0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64)
    } else {
        let sum_j = k * (k + 1) / 2;
        let sum_j_minus_1 = k.saturating_sub(1) * k / 2;
        let new_per_turn = d + w;

        let b_write = k * (t_curr + w) + sum_j * d;
        let (s_read, s_write) = if cache_was_warm {
            (k * t_curr + sum_j_minus_1 * d, k * new_per_turn)
        } else {
            (
                (k - 1) * t_curr + sum_j_minus_1 * d,
                t_curr + k * new_per_turn,
            )
        };
        let c_read = (k - 1) * t_cmp + sum_j_minus_1 * d;
        let c_write = t_cmp + k * new_per_turn;

        (0, b_write, s_read, s_write, c_read, c_write)
    };

    let broken_cost = u64_to_f64(broken_write) * r_write;
    let warm_cost = u64_to_f64(warm_read) * r_read + u64_to_f64(warm_write) * r_write;
    let reset_cost = u64_to_f64(reset_read) * r_read + u64_to_f64(reset_write) * r_write;

    let broken_prefix = CacheCostBreakdown {
        strategy_name: "broken_prefix".to_owned(),
        cached_read_tokens: broken_read,
        written_tokens: broken_write,
        total_cost_usd: broken_cost,
    };
    let stratified_warm = CacheCostBreakdown {
        strategy_name: if cache_was_warm {
            "stratified_warm".to_owned()
        } else {
            "stratified_ttl_expired".to_owned()
        },
        cached_read_tokens: warm_read,
        written_tokens: warm_write,
        total_cost_usd: warm_cost,
    };
    let cold_reset = CacheCostBreakdown {
        strategy_name: "cold_reset_checkpoint".to_owned(),
        cached_read_tokens: reset_read,
        written_tokens: reset_write,
        total_cost_usd: reset_cost,
    };

    CacheCostComparison {
        broken_prefix,
        stratified_warm,
        cold_reset,
        break_even_turns: break_even_turns(current_tokens, compact_tokens, pricing),
        cache_was_warm,
        reset_saves_vs_warm_usd: warm_cost - reset_cost,
        reset_saves_vs_broken_usd: broken_cost - reset_cost,
    }
}

/// Threshold configuration for [`evaluate_trigger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerConfig {
    /// Context size above which a cold reset is triggered unconditionally to
    /// prevent Context Rot.
    pub hard_token_limit: u32,
    /// Minimum tokens reclaimed in place before proposing Stage A observation masking.
    pub mask_in_place_min_savings_tokens: u32,
    /// Minimum tokens backed by invalidated beliefs before triggering a cold reset.
    pub epistemic_shock_tokens: u32,
    /// Minimum fractional token savings `(T_curr - T_comp) / T_curr` required
    /// before taking advantage of an expired TTL for a free cold reset.
    pub min_cold_reset_savings_ratio: f64,
    /// Minimum relative USD margin required before breaking a warm cache purely
    /// for economic savings (`cold_reset < stratified_warm * (1 - margin)`).
    pub min_economic_gain_margin: f64,
}

impl Default for TriggerConfig {
    fn default() -> Self {
        Self {
            hard_token_limit: 96_000,
            mask_in_place_min_savings_tokens: 1_500,
            epistemic_shock_tokens: 1_000,
            min_cold_reset_savings_ratio: 0.25,
            min_economic_gain_margin: 0.05,
        }
    }
}

/// Runtime observations fed into [`evaluate_trigger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCacheMetrics {
    /// Current uncompacted prompt token count.
    pub current_tokens: u32,
    /// Projected compacted checkpoint token count.
    pub projected_compact_tokens: u32,
    /// Expected remaining turns in the session (`K`).
    pub remaining_turns: u32,
    /// Expected average new tokens appended per turn (`d`).
    pub avg_new_tokens_per_turn: u32,
    /// Dynamic tail wake packet tokens (`w`).
    pub wake_packet_tokens: u32,
    /// Seconds elapsed since the previous provider request.
    pub idle_secs: u64,
    /// Tokens inside aged `ToolOutput` items eligible for Stage A masking.
    pub maskable_tokens: u32,
    /// Tokens inside `Superseded`, `Retracted`, or `StaleDependent` items.
    pub epistemic_dirty_tokens: u32,
}

/// Recommended host action at a CLI/SDK session or tool boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerAction {
    /// Keep `--resume` running unmodified; prefix cache is healthy.
    ResumeWarm,
    /// Apply Stage A observation masking at an MCP/tool boundary without discarding history.
    MaskInPlace,
    /// Stop reusing `--resume`, compile a fresh structured checkpoint, and
    /// cold-start a clean session.
    ColdResetCheckpoint,
}

/// Diagnostic result returned by [`evaluate_trigger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerEvaluation {
    /// Recommended operational action.
    pub action: TriggerAction,
    /// Human-readable reasons explaining why `action` fired.
    pub reasons: Vec<String>,
    /// Whether the provider KV cache is currently warm (`idle_secs < cache_ttl_secs`).
    pub cache_warm: bool,
    /// Analytical warm break-even horizon $K^*$.
    pub break_even_turns: f64,
    /// Maskable `ToolOutput` tokens observed.
    pub maskable_tokens: u32,
    /// Epistemically invalidated tokens observed.
    pub epistemic_dirty_tokens: u32,
    /// Full 3-strategy USD cost comparison.
    pub cost_comparison: CacheCostComparison,
}

/// Evaluates whether the caller should resume warm, mask in place, or perform a
/// cold-reset checkpoint transition.
pub fn evaluate_trigger(
    metrics: &SessionCacheMetrics,
    pricing: &CachePricing,
    config: &TriggerConfig,
) -> TriggerEvaluation {
    let comparison = compare_cache_strategies(
        metrics.current_tokens,
        metrics.projected_compact_tokens,
        metrics.remaining_turns,
        metrics.avg_new_tokens_per_turn,
        metrics.wake_packet_tokens,
        metrics.idle_secs,
        pricing,
    );

    let savings_ratio = if metrics.current_tokens == 0 {
        0.0
    } else {
        f64::from(
            metrics
                .current_tokens
                .saturating_sub(metrics.projected_compact_tokens),
        ) / f64::from(metrics.current_tokens)
    };

    let mut reset_reasons = Vec::new();
    if !comparison.cache_was_warm && savings_ratio >= config.min_cold_reset_savings_ratio {
        reset_reasons.push(format!(
            "KV-cache TTL expired (idle {}s >= {}s) and compaction shrinks prompt by {:.1}%",
            metrics.idle_secs,
            pricing.cache_ttl_secs,
            savings_ratio * 100.0
        ));
    }
    if metrics.current_tokens >= config.hard_token_limit {
        reset_reasons.push(format!(
            "prompt size {} exceeds hard context-rot threshold {}",
            metrics.current_tokens, config.hard_token_limit
        ));
    }
    if metrics.epistemic_dirty_tokens >= config.epistemic_shock_tokens {
        reset_reasons.push(format!(
            "epistemic shock: {} invalidated tokens exceed threshold {}",
            metrics.epistemic_dirty_tokens, config.epistemic_shock_tokens
        ));
    }
    if comparison.cache_was_warm
        && metrics.projected_compact_tokens < metrics.current_tokens
        && f64::from(metrics.remaining_turns) > comparison.break_even_turns
        && comparison.cold_reset.total_cost_usd
            < comparison.stratified_warm.total_cost_usd * (1.0 - config.min_economic_gain_margin)
    {
        reset_reasons.push(format!(
            "warm cold-reset breaks even at {:.2} turns (< {} planned turns, saving ${:.4})",
            comparison.break_even_turns,
            metrics.remaining_turns,
            comparison.reset_saves_vs_warm_usd
        ));
    }

    let (action, reasons) = if !reset_reasons.is_empty() {
        (TriggerAction::ColdResetCheckpoint, reset_reasons)
    } else if metrics.maskable_tokens >= config.mask_in_place_min_savings_tokens {
        (
            TriggerAction::MaskInPlace,
            vec![format!(
                "{} maskable ToolOutput tokens >= threshold {}; reclaim via Stage A stubs",
                metrics.maskable_tokens, config.mask_in_place_min_savings_tokens
            )],
        )
    } else {
        (
            TriggerAction::ResumeWarm,
            vec![format!(
                "warm prefix healthy ({} tokens, K*={:.2}, {} remaining turns)",
                metrics.current_tokens, comparison.break_even_turns, metrics.remaining_turns
            )],
        )
    };

    TriggerEvaluation {
        action,
        reasons,
        cache_warm: comparison.cache_was_warm,
        break_even_turns: comparison.break_even_turns,
        maskable_tokens: metrics.maskable_tokens,
        epistemic_dirty_tokens: metrics.epistemic_dirty_tokens,
        cost_comparison: comparison,
    }
}

/// Computes the lowercase hex-encoded **FIPS 180-4 SHA-256** digest of `data`
/// in pure safe Rust with zero external cryptography dependencies.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

fn feed_layer(hasher: &mut Sha256, label: &[u8], items: &[ContextItem]) {
    hasher.update(label);
    feed_u32(hasher, u32::try_from(items.len()).unwrap_or(u32::MAX));
    for item in items {
        feed_bytes(hasher, item.id.as_str().as_bytes());
        feed_bytes(hasher, item.kind.as_str().as_bytes());
        feed_bytes(hasher, item.epistemic.kind_tag().as_bytes());
        feed_u32(hasher, item.turn_index);
        feed_u32(hasher, item.tokens);
        feed_bytes(hasher, item.content.as_bytes());
    }
}

fn feed_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    feed_u32(hasher, u32::try_from(bytes.len()).unwrap_or(u32::MAX));
    hasher.update(bytes);
}

fn feed_u32(hasher: &mut Sha256, value: u32) {
    hasher.update(&value.to_be_bytes());
}

fn sum_tokens(items: &[ContextItem]) -> u32 {
    items
        .iter()
        .fold(0_u32, |acc, item| acc.saturating_add(item.tokens))
}

fn u64_to_f64(value: u64) -> f64 {
    let hi = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(value & 0xFFFF_FFFF).unwrap_or(u32::MAX);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    const fn new() -> Self {
        Self {
            state: Self::INIT,
            buffer: [0; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, input: &[u8]) {
        self.total_len = self.total_len.saturating_add(input.len() as u64);
        let mut offset = 0;

        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&input[..take]);
            self.buffer_len += take;
            offset += take;
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }

        while offset + 64 <= input.len() {
            let mut block = [0_u8; 64];
            block.copy_from_slice(&input[offset..offset + 64]);
            self.compress(&block);
            offset += 64;
        }

        if offset < input.len() {
            let rem = input.len() - offset;
            self.buffer[..rem].copy_from_slice(&input[offset..]);
            self.buffer_len = rem;
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buffer_len > 56 {
            while self.buffer_len < 64 {
                self.buffer[self.buffer_len] = 0;
                self.buffer_len += 1;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }
        while self.buffer_len < 56 {
            self.buffer[self.buffer_len] = 0;
            self.buffer_len += 1;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buffer;
        self.compress(&final_block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut schedule = [0_u32; 64];
        for (idx, chunk) in block.chunks_exact(4).enumerate() {
            schedule[idx] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for idx in 16..64 {
            let s0 = schedule[idx - 15].rotate_right(7)
                ^ schedule[idx - 15].rotate_right(18)
                ^ (schedule[idx - 15] >> 3);
            let s1 = schedule[idx - 2].rotate_right(17)
                ^ schedule[idx - 2].rotate_right(19)
                ^ (schedule[idx - 2] >> 10);
            schedule[idx] = schedule[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[idx - 7])
                .wrapping_add(s1);
        }

        let [
            mut v0,
            mut v1,
            mut v2,
            mut v3,
            mut v4,
            mut v5,
            mut v6,
            mut v7,
        ] = self.state;
        for (round_k, word) in Self::K.iter().zip(schedule.iter()) {
            let sig1 = v4.rotate_right(6) ^ v4.rotate_right(11) ^ v4.rotate_right(25);
            let ch = (v4 & v5) ^ ((!v4) & v6);
            let temp1 = v7
                .wrapping_add(sig1)
                .wrapping_add(ch)
                .wrapping_add(*round_k)
                .wrapping_add(*word);
            let sig0 = v0.rotate_right(2) ^ v0.rotate_right(13) ^ v0.rotate_right(22);
            let maj = (v0 & v1) ^ (v0 & v2) ^ (v1 & v2);
            let temp2 = sig0.wrapping_add(maj);

            v7 = v6;
            v6 = v5;
            v5 = v4;
            v4 = v3.wrapping_add(temp1);
            v3 = v2;
            v2 = v1;
            v1 = v0;
            v0 = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(v0);
        self.state[1] = self.state[1].wrapping_add(v1);
        self.state[2] = self.state[2].wrapping_add(v2);
        self.state[3] = self.state[3].wrapping_add(v3);
        self.state[4] = self.state[4].wrapping_add(v4);
        self.state[5] = self.state[5].wrapping_add(v5);
        self.state[6] = self.state[6].wrapping_add(v6);
        self.state[7] = self.state[7].wrapping_add(v7);
    }
}
