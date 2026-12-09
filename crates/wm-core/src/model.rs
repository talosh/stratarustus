//! Qwen4 (`qwen4exp`) hyper-parameters from GGUF metadata, and a per-component byte census of one or more shards.

use crate::gguf::{GgufFile, TensorInfo, Value};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4Params {
    pub n_layer: u64,
    pub n_embd: u64,
    pub n_head: u64,
    pub n_head_kv: u64,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
    pub n_expert: u64,
    pub n_expert_used: u64,
    pub expert_ff: u64,
    pub shared_ff: u64,
    pub ssm_inner: u64,
    pub ssm_state: u64,
    pub ssm_groups: u64,
    pub ssm_dt_rank: u64,
    pub ssm_conv: u64,
    pub hc_count: u64,
    pub hc_low_rank: u64,
    pub full_attention_interval: u64,
    /// true = recurrent (GDN) layer, false = full (QSA) attention layer
    pub recurrent: Vec<bool>,
    pub ple_dim: u64,
    pub rms_eps: f64,
    pub rope_base: f64,
    pub context_length: u64,
}

impl Qwen4Params {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or("no general.architecture")?
            .to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| g.meta_u64(&k(s)).ok_or_else(|| format!("missing {}", k(s)));
        let f = |s: &str| {
            g.metadata
                .get(&k(s))
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("missing {}", k(s)))
        };
        let n_layer = u("block_count")?;
        let recurrent = match g.metadata.get(&k("attention.recurrent_layers")) {
            Some(Value::Array(v)) => v.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
            _ => {
                let every = u("full_attention_interval")?;
                (0..n_layer).map(|i| (i + 1) % every != 0).collect()
            }
        };
        Ok(Qwen4Params {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim_k: u("attention.key_length")?,
            head_dim_v: u("attention.value_length")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            expert_ff: u("expert_feed_forward_length")?,
            shared_ff: u("expert_shared_feed_forward_length")?,
            ssm_inner: u("ssm.inner_size")?,
            ssm_state: u("ssm.state_size")?,
            ssm_groups: u("ssm.group_count")?,
            ssm_dt_rank: u("ssm.time_step_rank")?,
            ssm_conv: u("ssm.conv_kernel")?,
            hc_count: u("hyper_connection.count")?,
            hc_low_rank: u("hyper_connection.low_rank")?,
            full_attention_interval: u("full_attention_interval")?,
            recurrent,
            ple_dim: u("embedding_length_per_layer_input").unwrap_or(0),
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            context_length: u("context_length")?,
        })
    }
}

/// Component class of a tensor, for byte accounting (docs/MODELS.md "bytes per decoded token").
pub fn component(name: &str) -> &'static str {
    let n = name;
    if n.contains("_exps") {
        "routed_experts"
    } else if n.contains("_shexp") {
        "shared_expert"
    } else if n.starts_with("output.") {
        "output_head"
    } else if n.starts_with("token_embd") {
        "token_embd"
    } else if n.starts_with("per_layer_token_embd") || n.contains("ple") {
        "ple"
    } else if n.contains("hc_") {
        "hyper_connection"
    } else if n.contains("ffn_gate_inp") {
        "router"
    } else if n.contains("ssm_") || n.contains("attn_qkv") || n.contains("attn_gate") {
        "gdn_ssm"
    } else if n.contains("attn_") || n.contains("indexer") {
        "attention"
    } else if n.contains("norm") {
        "norms"
    } else if n.starts_with("mtp") || n.contains("nextn") {
        "mtp"
    } else {
        "other"
    }
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct Census {
    /// component -> type -> (tensor count, bytes)
    pub by_component: BTreeMap<String, BTreeMap<String, (u64, u64)>>,
    pub total_bytes: u64,
    pub total_tensors: u64,
}

impl Census {
    pub fn add(&mut self, t: &TensorInfo) {
        let e = self
            .by_component
            .entry(component(&t.name).to_string())
            .or_default()
            .entry(t.type_name())
            .or_default();
        e.0 += 1;
        e.1 += t.size;
        self.total_bytes += t.size;
        self.total_tensors += 1;
    }
}
