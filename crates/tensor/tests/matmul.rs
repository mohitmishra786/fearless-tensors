//! Every matrix product against its definition, on random shapes.

use tensor::testing::{Rng, check_matmul, check_shapes};
use tensor::{
    Blocks, Cpu, Packed, Parallel, Pool, Tensor, TensorError, View,
    ViewMut, matmul_packed, matmul_plain, matmul_rows,
};

type Product = fn(
    View<'_, f32>,
    View<'_, f32>,
    ViewMut<'_, f32>,
) -> Result<(), TensorError>;

const PRODUCTS: &[(&str, Product)] = &[
    ("plain", matmul_plain),
    ("rows", matmul_rows),
    ("packed", matmul_packed),
    ("small blocks", small_blocks),
    ("packed, plain kernel", packed_plain),
    ("parallel", parallel),
];

// ANCHOR: small_blocks
/// The same code with blocks so small that every test has several.
fn small_blocks(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let blocks = Blocks { rows: 5, depth: 3, columns: 9 };
    Packed::with_blocks(blocks).matmul(a, b, c)
}
// ANCHOR_END: small_blocks

/// The kernel of chapter 7, on every processor.
fn packed_plain(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    Packed::new().on(Cpu::plain()).matmul(a, b, c)
}

/// Three threads with tiny blocks, however small the product is
fn parallel(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let blocks = Blocks { rows: 5, depth: 3, columns: 9 };
    Parallel::with(&Pool::new(3), Packed::with_blocks(blocks))
        .tuned(2, 0)
        .matmul(a, b, c)
}

/// Tensors of twice the size, for views with gaps in both directions.
fn spread(rng: &mut Rng, rows: usize, columns: usize) -> Tensor<f32> {
    rng.tensor(&[2 * rows, 2 * columns]).unwrap()
}

fn every_second(v: View<'_, f32>) -> View<'_, f32> {
    let (rows, columns) = (v.shape()[0] / 2, v.shape()[1] / 2);
    v.step(0, 0, rows, 2).unwrap().step(1, 0, columns, 2).unwrap()
}

// ANCHOR: test_one
/// One product with rows next to each other, and one between gaps that
/// must not change.
fn test_one(
    product: Product,
    [m, k, n]: [usize; 3],
    rng: &mut Rng,
) -> Result<(), String> {
    let (a, b) = (spread(rng, m, k), spread(rng, k, n));
    let (a, b) = (every_second(a.view()), every_second(b.view()));
    let before = spread(rng, m, n);
    let mut after = before.clone();
    let c = after.view_mut();
    let c = c.step(0, 0, m, 2).unwrap().step(1, 0, n, 2).unwrap();
    product(a, b, c).map_err(|e| e.to_string())?;

    let (old, new) = (before.view(), after.view());
    check_matmul(a, b, every_second(old), every_second(new))
        .map_err(|wrong| wrong.to_string())?;
    for i in 0..2 * m {
        for j in 0..2 * n {
            let gap = i % 2 == 1 || j % 2 == 1;
            if gap && old[[i, j]] != new[[i, j]] {
                return Err(format!("wrote into a gap, [{i}, {j}]"));
            }
        }
    }
    Ok(())
}
// ANCHOR_END: test_one

/// The same without gaps, where fast versions take other paths.
fn test_dense(
    product: Product,
    [m, k, n]: [usize; 3],
    rng: &mut Rng,
) -> Result<(), String> {
    let a = rng.tensor(&[m, k]).unwrap();
    let b = rng.tensor(&[k, n]).unwrap();
    let before = rng.tensor(&[m, n]).unwrap();
    let mut after = before.clone();
    product(a.view(), b.view(), after.view_mut())
        .map_err(|e| e.to_string())?;
    check_matmul(a.view(), b.view(), before.view(), after.view())
        .map(|_| ())
        .map_err(|wrong| wrong.to_string())
}

fn turned(t: &Tensor<f32>) -> View<'_, f32> {
    t.view().transpose(0, 1).unwrap()
}

/// Columns without gaps, as after a transpose.
fn test_turned(
    product: Product,
    [m, k, n]: [usize; 3],
    rng: &mut Rng,
) -> Result<(), String> {
    let (a, b) =
        (rng.tensor(&[k, m]).unwrap(), rng.tensor(&[n, k]).unwrap());
    let before = rng.tensor(&[n, m]).unwrap();
    let mut after = before.clone();
    let c = after.view_mut().transpose(0, 1).unwrap();
    product(turned(&a), turned(&b), c).map_err(|e| e.to_string())?;
    check_matmul(
        turned(&a),
        turned(&b),
        turned(&before),
        turned(&after),
    )
    .map(|_| ())
    .map_err(|wrong| wrong.to_string())
}

// ANCHOR: random_shapes
#[test]
fn random_shapes() {
    let (trials, largest) = if cfg!(miri) { (6, 5) } else { (200, 24) };
    for (name, product) in PRODUCTS {
        println!("{name}");
        check_shapes(1, trials, largest, |shape, rng| {
            test_one(*product, shape, rng)?;
            test_dense(*product, shape, rng)?;
            test_turned(*product, shape, rng)
        });
    }
}
// ANCHOR_END: random_shapes

#[test]
fn shapes_that_do_not_fit() {
    let t = |shape: &[usize]| Tensor::<f32>::zeros(shape).unwrap();
    for (_, product) in PRODUCTS {
        for (a, b, c) in [
            (t(&[2, 3]), t(&[4, 5]), t(&[2, 5])),
            (t(&[2, 3]), t(&[3, 5]), t(&[3, 5])),
            (t(&[2, 3]), t(&[3, 5]), t(&[2, 4])),
            (t(&[2, 3]), t(&[3]), t(&[2, 1])),
        ] {
            let mut c = c;
            assert!(product(a.view(), b.view(), c.view_mut()).is_err());
        }
    }
}
