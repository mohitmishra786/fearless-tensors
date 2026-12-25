#[cfg_attr(feature = "starter", path = "../exercises/ex1_size.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex1_size.rs")]
mod answer;

use answer::cache_bytes;
use ch15::SMALL;
use tensor::llama::Config;

#[test]
fn three_models() {
    let small = Config { layers: 6, ..SMALL };
    let large = Config {
        dim: 4096,
        layers: 32,
        heads: 32,
        kv_heads: 32,
        positions: 4096,
        ..SMALL
    };
    let shared = Config { kv_heads: 4, ..large };
    let sizes = [small, large, shared].map(|c| cache_bytes(&c));
    let expected = [3456 << 10, 4 << 30, 1 << 29];
    assert_eq!(sizes, expected, "the sizes do not agree");
}
