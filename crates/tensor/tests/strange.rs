//! Shapes and numbers that make no sense. A function may refuse them,
//! but it may not panic.
#![forbid(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use tensor::llama::{self, Config, Weights};
use tensor::model::{Rows, Text};
use tensor::transformer::{Cache, Matrix, heads, rotate};
use tensor::{
    Blocks, Cpu, Layout, Packed, Parallel, Pool, Quantized, Split,
    Tensor, View, matmul_packed, matmul_plain, matmul_rows, pack,
    update, zip_with,
};

const MAX: usize = usize::MAX;
const HUGE: usize = MAX / 8 + 1;

const SHAPES: [&[usize]; 9] = [
    &[],
    &[3],
    &[0, 0],
    &[0, 3],
    &[2, 3],
    &[3, 2],
    &[2, 2],
    &[1, 2, 3],
    &[2, 1, 1, 3],
];

// ANCHOR: calls
/// The names of all functions that have panicked
#[derive(Default)]
struct Calls(Vec<&'static str>);

impl Calls {
    /// A result and an error are both fine.
    fn call<T>(&mut self, name: &'static str, f: impl FnOnce() -> T) {
        let result = catch_unwind(AssertUnwindSafe(f));
        if result.is_err() && !self.0.contains(&name) {
            self.0.push(name);
        }
    }
}
// ANCHOR_END: calls

fn zeros(shape: &[usize]) -> Tensor<f32> {
    Tensor::zeros(shape).unwrap()
}

/// Under Miri, only a few of them
fn shapes() -> &'static [&'static [usize]] {
    if cfg!(miri) { &SHAPES[3..6] } else { &SHAPES }
}

// ANCHOR: products
fn products(calls: &mut Calls, pool: &Pool) {
    let cpu = Cpu::detect();
    let mut parallel = Parallel::new(pool).tuned(MAX, 0);
    for (a, b) in pairs() {
        for c in shapes() {
            let mut c = zeros(c);
            let (a, b) = (a.view(), b.view());
            calls.call("matmul_plain", || {
                matmul_plain(a, b, c.view_mut())
            });
            calls.call("matmul_rows", || {
                matmul_rows(a, b, c.view_mut())
            });
            calls.call("matmul_packed", || {
                matmul_packed(a, b, c.view_mut())
            });
            calls.call("Parallel::matmul", || {
                parallel.matmul(a, b, c.view_mut())
            });
            calls.call("zip_with", || {
                zip_with(a, b, c.view_mut(), |a, b| a + b)
            });
            calls.call("Matrix::times", || {
                a.times(cpu, b, c.view_mut())
            });
            calls.call("Split::times", || {
                let split = Split { matrix: a, pool, small: 0 };
                split.times(cpu, b, c.view_mut())
            });
            calls.call("QuantView::times", || {
                Quantized::new(a)?.view().times(cpu, b, c.view_mut())
            });
        }
    }
}
// ANCHOR_END: products

fn pairs() -> impl Iterator<Item = (Tensor<f32>, Tensor<f32>)> {
    let all = shapes().iter();
    all.flat_map(|a| shapes().iter().map(|b| (zeros(a), zeros(b))))
}

fn views(calls: &mut Calls) {
    let numbers = [0, 1, 2, 3, HUGE, MAX];
    let steps = [isize::MIN, -1, 0, 1, isize::MAX];
    for (mut x, b) in pairs() {
        calls.call("update", || {
            update(x.view_mut(), b.view(), |a, b| a + b)
        });
        calls.call("reshape", || x.view().reshape(b.shape()));
        calls.call("broadcast", || x.view().broadcast(b.shape()));
    }
    for shape in shapes() {
        let mut x = zeros(shape);
        for i in numbers {
            for j in numbers {
                calls.call("transpose", || x.view().transpose(i, j));
                calls.call("row", || x.view().row(&[i, j]).is_ok());
                calls.call("get", || x.view().get(&[i, j]).copied());
                calls.call("part", || x.view().part(i..j));
                calls.call("split_at", || {
                    x.view_mut().split_at(i, j).is_ok()
                });
                calls
                    .call("parts", || x.view_mut().parts(i, j).count());
                calls.call("rotate", || rotate(x.view_mut(), i, j));
                for step in steps {
                    calls.call("step", || x.view().step(0, i, j, step));
                    calls.call("with_strides", || {
                        Layout::with_strides(&[i, 3], &[step, 1], j)
                    });
                }
            }
            calls.call("heads", || heads(x.view(), i).is_ok());
        }
    }
}

// ANCHOR: large
/// One number, shown again and again. This needs no memory.
fn large(calls: &mut Calls, pool: &Pool) {
    let one = zeros(&[1, 1]);
    let show = |shape: &[usize]| one.view().broadcast(shape).unwrap();
    calls.call("pack", || {
        pack(show(&[HUGE, 1]), 1, &mut Vec::new()).is_err()
    });
    let blocks = Blocks { rows: MAX, depth: MAX, columns: MAX };
    let alone = Packed::with_blocks(blocks);
    let mut parallel = Parallel::with(pool, alone).tuned(1, 0);
    calls.call("Parallel::matmul, large", || {
        let (a, b) = (show(&[1, HUGE]), show(&[HUGE, 1]));
        parallel.matmul(a, b, zeros(&[1, 1]).view_mut())
    });
    let empty = Layout::contiguous(&[HUGE, 0]).unwrap();
    calls.call("Quantized::new", || {
        Quantized::new(View::new(&[], empty)?).map(|_| ())
    });
}
// ANCHOR_END: large

/// A small model from a file with nothing but zeros
fn small() -> (Config, Weights) {
    let mut file = Vec::new();
    for n in [4, 6, 1, 2, 1, 5, 3_i32] {
        file.extend(n.to_le_bytes());
    }
    if let Err(tensor::FileError::Length { needed, .. }) =
        llama::load(&file)
    {
        file.resize(needed, 0);
    }
    llama::load(&file).unwrap()
}

// ANCHOR: models
/// The sizes of a small model, and eight ways to get them wrong
fn configs(c: Config) -> [Config; 9] {
    [
        c,
        Config { heads: 0, ..c },
        Config { heads: 1, kv_heads: 2, ..c },
        Config { kv_heads: 0, ..c },
        Config { kv_heads: MAX, ..c },
        Config { dim: 0, ..c },
        Config { positions: MAX, ..c },
        Config { layers: 0, ..c },
        Config { layers: 2, ..c },
    ]
}
// ANCHOR_END: models

fn models(calls: &mut Calls) {
    let (good, weights) = small();
    let cpu = Cpu::detect();
    for c in configs(good) {
        calls.call("Config::head", || c.head());
        calls.call("Cache::new", || Cache::new(&c).is_ok());
        for shape in shapes() {
            let Ok(mut cache) = Cache::new(&good) else { return };
            calls.call("Layer::forward", || {
                let layer = weights.layer(0)?;
                layer.forward(cpu, &c, &mut cache, &mut zeros(shape))
            });
        }
        for tokens in [&[][..], &[1], &[99], &[1; 9]] {
            calls.call("Model::read", || {
                let model = weights.model(&c)?;
                let mut text = Text::new(&c)?;
                model.read(cpu, &mut text, tokens, &mut zeros(&[1, 5]))
            });
        }
    }
}

#[test]
fn nothing_panics() {
    let mut calls = Calls::default();
    let pool = Pool::new(2);
    products(&mut calls, &pool);
    views(&mut calls);
    large(&mut calls, &pool);
    models(&mut calls);
    assert!(calls.0.is_empty(), "panics in: {:?}", calls.0);
}

/// A text for a model with another number of layers has another number
/// of caches.
#[test]
fn a_text_for_another_model() {
    let (c, weights) = small();
    let model = weights.model(&c).unwrap();
    let mut text = Text::new(&Config { layers: 0, ..c }).unwrap();
    let mut scores = zeros(&[1, 5]);
    let result = model.read(Cpu::plain(), &mut text, &[1], &mut scores);
    assert!(result.is_err());
}
