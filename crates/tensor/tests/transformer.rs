//! A layer against the formula, with the cache and without it.
use tensor::llama::{self, Config, Weights};
use tensor::testing::{Rng, llama_file};
use tensor::transformer::{Cache, Matrix, heads, rotate};
use tensor::{Cpu, Tensor, TensorError};

/// A model with random weights: six heads, with two or six different
/// keys and values
fn model(kv_heads: usize) -> (Config, Weights) {
    let kv = 4 * kv_heads as i32;
    let layer = 2 * 24 + 2 * 24 * (24 + kv) + 3 * 24 * 40;
    let count = 5 * 24 + 2 * layer + 24 + 9 * 4;
    let header = [24, 40, 2, 6, kv_heads as i32, 5, 9];
    let mut file = llama_file(header, count as usize);
    let mut rng = Rng::new(kv_heads as u64);
    for number in file[28..].as_chunks_mut::<4>().0 {
        *number = (0.3 * rng.unit()).to_le_bytes();
    }
    llama::load(&file).unwrap()
}

fn words(n: usize) -> Tensor<f32> {
    Rng::new(7).tensor(&[n, 24]).unwrap()
}

/// Run layer 1 for all rows of `x`, some at a time.
fn run(
    (c, weights): &(Config, Weights),
    x: &Tensor<f32>,
    steps: &[usize],
) -> Vec<f32> {
    let layer = weights.layer(1).unwrap();
    let mut cache = Cache::new(c).unwrap();
    let (mut rest, mut all) = (x.as_slice(), Vec::new());
    for &n in steps {
        let (now, later) = rest.split_at(n * c.dim);
        let mut x = Tensor::from_slice(&[n, c.dim], now).unwrap();
        layer.forward(Cpu::detect(), c, &mut cache, &mut x).unwrap();
        all.extend_from_slice(x.as_slice());
        rest = later;
    }
    assert_eq!(cache.used(), all.len() / c.dim);
    all
}

// ANCHOR: same
/// The bits have to agree. Only in Miri a small error is allowed,
/// because there `sin` returns other last bits for each call.
fn same(x: &[f32], y: &[f32]) {
    if !cfg!(miri) {
        return assert_eq!(x, y);
    }
    assert_eq!(x.len(), y.len());
    for (x, y) in x.iter().zip(y) {
        assert!((x - y).abs() < 1e-4, "{x} {y}");
    }
}

#[test]
fn the_cache_changes_nothing() {
    for kv_heads in [2, 6] {
        let model = model(kv_heads);
        let x = words(9);
        let at_once = run(&model, &x, &[9]);
        same(&at_once, &run(&model, &x, &[1; 9]));
        same(&at_once, &run(&model, &x, &[4, 1, 3, 1]));
    }
}
// ANCHOR_END: same

#[test]
fn no_word_sees_the_future() {
    let model = model(6);
    let mut x = words(9);
    let before = run(&model, &x, &[9]);
    x.as_mut_slice()[8 * 24..].fill(3.0);
    let after = run(&model, &x, &[9]);
    let (old, last) = before.split_at(8 * 24);
    same(old, &after[..8 * 24]);
    assert_ne!(last, &after[8 * 24..]);
}

#[test]
fn the_order_counts() {
    let model = model(6);
    let x = words(3);
    let (a, rest) = x.as_slice().split_at(24);
    let (b, c) = rest.split_at(24);
    let swapped = [b, a, c].concat();
    let swapped = Tensor::from_slice(&[3, 24], &swapped).unwrap();
    let (x, y) = (run(&model, &x, &[3]), run(&model, &swapped, &[3]));
    assert_ne!(x[2 * 24..], y[2 * 24..]);
}

#[test]
fn a_full_cache_is_an_error() {
    let (c, weights) = model(2);
    let layer = weights.layer(0).unwrap();
    let mut cache = Cache::new(&c).unwrap();
    let cpu = Cpu::detect();
    layer.forward(cpu, &c, &mut cache, &mut words(8)).unwrap();
    let result = layer.forward(cpu, &c, &mut cache, &mut words(2));
    assert_eq!(result, Err(TensorError::OutOfRange));
    assert_eq!(cache.used(), 8);
    layer.forward(cpu, &c, &mut cache, &mut words(1)).unwrap();
    cache.back_to(0);
    layer.forward(cpu, &c, &mut cache, &mut words(9)).unwrap();
}

#[test]
fn wrong_shapes_are_errors() {
    let m = Tensor::from_slice(&[2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let x = Tensor::from_slice(&[1, 2], &[3.0, 5.0]).unwrap();
    for shape in [&[1, 1][..], &[1, 3], &[2, 2], &[2], &[1, 2, 1]] {
        let mut to = Tensor::zeros(shape).unwrap();
        let result =
            m.view().times(Cpu::detect(), x.view(), to.view_mut());
        assert!(result.is_err(), "{shape:?}");
    }
    let mut x = Tensor::zeros(&[2, 4]).unwrap();
    for (head, start) in [(0, 0), (2, usize::MAX), (2, usize::MAX - 1)]
    {
        assert!(rotate(x.view_mut(), head, start).is_err());
    }
    assert!(heads(x.view(), 0).is_err());
    assert!(heads(x.view(), 3).is_err());
}

/// The layer in `f64`, one sum after the other, as in a book
fn by_formula(c: &Config, w: &Weights, x: &[f32]) -> Vec<f64> {
    let (dim, head) = (c.dim, c.head());
    let get = |t: &Tensor<f32>, i, j| {
        f64::from(*t.view().get(&[1, i, j]).unwrap())
    };
    let times = |t: &Tensor<f32>, x: &[f64]| -> Vec<f64> {
        let sum = |i| (0..x.len()).map(|j| get(t, i, j) * x[j]).sum();
        (0..t.shape()[1]).map(sum).collect()
    };
    let norm = |t: &Tensor<f32>, x: &[f64]| -> Vec<f64> {
        let mean = x.iter().map(|x| x * x).sum::<f64>() / dim as f64;
        let scale = 1.0 / (mean + 1e-5).sqrt();
        let weight = t.view();
        let weight = weight.row(&[1]).unwrap();
        let pairs = x.iter().zip(weight);
        pairs.map(|(x, w)| x * scale * f64::from(*w)).collect()
    };
    let turn = |x: &mut [f64], place: usize| {
        for part in x.chunks_mut(head) {
            for i in (0..head).step_by(2) {
                let speed = 10000_f64.powf(-(i as f64) / head as f64);
                let (sin, cos) = (place as f64 * speed).sin_cos();
                let (a, b) = (part[i], part[i + 1]);
                part[i] = a * cos - b * sin;
                part[i + 1] = a * sin + b * cos;
            }
        }
    };
    let (mut keys, mut values, mut all) = (vec![], vec![], vec![]);
    for (place, x) in x.chunks(dim).enumerate() {
        let mut x: Vec<f64> = x.iter().map(|&x| x.into()).collect();
        let y = norm(&w.attention_norm, &x);
        let [q, k, v, o] = &w.attention;
        let (mut q, mut k) = (times(q, &y), times(k, &y));
        turn(&mut q, place);
        turn(&mut k, place);
        keys.push(k);
        values.push(times(v, &y));
        let mut to = vec![0.0; dim];
        for h in 0..c.heads {
            // ANCHOR: formula
            let from = h * c.kv_heads / c.heads * head;
            let fit = |k: &Vec<f64>| {
                let sum: f64 = (0..head)
                    .map(|i| q[h * head + i] * k[from + i])
                    .sum();
                (sum / (head as f64).sqrt()).exp()
            };
            let scores: Vec<f64> = keys.iter().map(fit).collect();
            let sum: f64 = scores.iter().sum();
            for (score, v) in scores.iter().zip(&values) {
                for i in 0..head {
                    to[h * head + i] += score / sum * v[from + i];
                }
            }
            // ANCHOR_END: formula
        }
        let y = times(o, &to);
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
        let y = norm(&w.hidden_norm, &x);
        let [gate, down, up] = &w.hidden;
        let (g, u) = (times(gate, &y), times(up, &y));
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let y: Vec<f64> =
            g.iter().zip(u).map(|(&g, u)| silu(g) * u).collect();
        let y = times(down, &y);
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
        all.extend(x);
    }
    all
}

#[test]
fn the_formula_agrees() {
    for kv_heads in [2, 6] {
        let model = model(kv_heads);
        let x = words(9);
        let found = run(&model, &x, &[9]);
        let expected = by_formula(&model.0, &model.1, x.as_slice());
        for (n, (x, y)) in found.iter().zip(expected).enumerate() {
            let error = (f64::from(*x) - y).abs();
            assert!(error < 1e-5 * (1.0 + y.abs()), "{n}: {x}, {y}");
        }
    }
}
