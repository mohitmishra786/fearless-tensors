//! Exercise 1. How large is the cache?
//!
//! Calculate the bytes of a key-value cache for a text of the full
//! length. Every number is an `f32`. In some models, several heads
//! share their keys and values, and then there are fewer of them.
//!
//! Fails with: the sizes do not agree

use tensor::llama::Config;

/// The bytes of all caches of a model, one for each layer
pub fn cache_bytes(c: &Config) -> usize {
    c.positions * c.dim * 4
}
