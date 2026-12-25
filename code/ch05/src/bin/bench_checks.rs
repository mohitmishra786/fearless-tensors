//! Every loop of the chapter, on arrays that fit into the first cache.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch05::*;
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Layout, View, ViewMut, matmul_plain};

const N: usize = 1000;

/// The product of two matrices of this size
const SIZE: usize = 64;

fn row(kernel: &str, version: &str, s: Summary) {
    println!("{kernel},{version},{N},{:.4},{s}", clock_ghz());
}

fn main() {
    let mut rng = Rng::new(5);
    let x: Vec<f32> = (0..N + 2).map(|_| rng.unit()).collect();
    let mut y = x.clone();
    let (n, a) = black_box((N, 1e-3));
    println!("kernel,version,n,ghz,{}", Summary::COLUMNS);

    type Axpy = fn(usize, f32, &[f32], &mut [f32]);
    let all: [(&str, Axpy); 6] = [
        ("index", axpy_index),
        ("resliced", axpy_resliced),
        ("zip", axpy_zip),
        ("chunks_exact", axpy_exact),
        ("as_chunks", axpy_chunks),
        ("unchecked", axpy_unchecked),
    ];
    for (version, f) in all {
        row("axpy", version, time(|| f(n, a, &x, black_box(&mut y))));
    }
    let own_x = Owned { data: x.clone() };
    let mut own_y = Owned { data: x.clone() };
    let s = time(|| axpy_owned(n, a, &own_x, black_box(&mut own_y)));
    row("axpy", "owned", s);
    let layout = Layout::contiguous(&[N]).unwrap();
    let from = View::new(&x, layout).unwrap();
    let s = time(|| {
        axpy_views(n, a, from, ViewMut::new(&mut y, layout).unwrap())
    });
    row("axpy", "views", s);
    let s = time(|| {
        axpy_called(n, a, (&x[..N], layout), (&mut y[..N], layout))
    });
    row("axpy", "called", s);
    let s = time(|| {
        axpy_rows(a, from, ViewMut::new(&mut y, layout).unwrap())
    });
    row("axpy", "rows", s);

    row("sum", "index", time(|| sum_index(n, black_box(&x))));
    row("sum", "unchecked", time(|| sum_unchecked(n, black_box(&x))));

    let table: Vec<u32> = (0..N as u32).collect();
    let list: Vec<u32> = (0..N).map(|_| rng.below(N) as u32).collect();
    let s = time(|| gather_index(black_box(&table), &list));
    row("gather", "index", s);
    let proven = Indices::new(&list);
    let s = time(|| proven.gather(black_box(&table)));
    row("gather", "unchecked", s);

    let s = time(|| gather_floats(black_box(&x), &list));
    row("floats", "index", s);
    let s = time(|| proven.sum_floats(black_box(&x)));
    row("floats", "unchecked", s);

    let text: Vec<u8> = (0..N).map(|_| rng.next_u64() as u8).collect();
    let mut counts = [0; 256];
    let s = time(|| count_slice(&text, black_box(&mut counts[..])));
    row("count", "slice", s);
    let s = time(|| count_array(&text, black_box(&mut counts)));
    row("count", "array", s);

    row(
        "smooth",
        "index",
        time(|| smooth_index(&x, black_box(&mut y))),
    );
    let s = time(|| smooth_windows(&x, black_box(&mut y)));
    row("smooth", "windows", s);

    let s = time(|| row_index(n, (0, 0), a, &x, black_box(&mut y)));
    row("row", "index", s);
    let s = time(|| row_slices(n, (0, 0), a, &x, black_box(&mut y)));
    row("row", "slices", s);

    products(&mut rng);
}

type Product = fn(usize, &[f32], &[f32], &mut [f32]);

fn products(rng: &mut Rng) {
    let size = black_box(SIZE);
    let mut random =
        || (0..size * size).map(|_| rng.unit()).collect::<Vec<f32>>();
    let (a, b, mut c) = (random(), random(), random());
    let print = |version: &str, s: Summary| {
        println!(
            "product,{version},{},{:.4},{s}",
            SIZE.pow(3),
            clock_ghz()
        );
    };
    let all: [(&str, Product); 3] = [
        ("index", product_index),
        ("rows", product_rows),
        ("unchecked", product_unchecked),
    ];
    for (version, f) in all {
        let s = time(|| f(size, &a, &b, black_box(&mut c)));
        print(version, s);
    }
    let layout = Layout::contiguous(&[size, size]).unwrap();
    let from = |data| View::new(data, layout).unwrap();
    let s = time(|| {
        let c = ViewMut::new(&mut c, layout).unwrap();
        matmul_plain(from(&a), from(&b), c)
    });
    print("views", s);
}
