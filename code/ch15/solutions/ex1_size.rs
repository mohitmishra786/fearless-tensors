//! Exercise 1, solved. For each layer and each position there are two
//! rows, one with keys and one with values. A row has `head()` numbers
//! for each head with keys of its own. There are `kv_heads` of them,
//! and not `heads`.
//!
//! The model of chapter 16 needs 3,456 KiB, and Llama 2 with 7 billion
//! weights 4 GiB. If 32 heads share the keys of 4, it is an eighth.

use tensor::llama::Config;

/// The bytes of all caches of a model, one for each layer
pub fn cache_bytes(c: &Config) -> usize {
    2 * c.layers * c.positions * c.kv_heads * c.head() * 4
}
