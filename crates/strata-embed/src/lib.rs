//! strata-embed: a small-footprint GPU text embedder for llama-chat memory, built like the engine
//! (own CUDA kernels for sm_61, Q8_0 weights, x2 int8-plane activations, Westmere-only host code).
#[cfg(feature = "server")]
pub mod config;
pub mod cpu;
pub mod cpu_sse;
pub mod gpu;
pub mod model;
#[cfg(feature = "server")]
pub mod server;
pub mod service;
pub mod tokenizer;
mod unicode_tables;
