# The code of the book

Every chapter is a Cargo package in `code/chNN`, and the library that grows
through the book is `crates/tensor`. You need `rustup`. It reads
`rust-toolchain.toml` and installs the compiler that the book uses.

```text
make ch05                  build the programs of chapter 5
make test-ch05             run the tests, in debug and release builds
make exercise CH=05 N=2    test your attempt at exercise 2
make solution CH=05 N=2    run the same test on the solution
make outputs-ch05          write the output that the text shows
make bench-ch05            measure on your machine
```

Without Make, the same commands are `cargo build --release -p ch05`,
`cargo test -p ch05` and `cargo test -p ch05 --features starter --test ex2`.

In a chapter's directory:

- `src/bin/` has the programs. Run one with
  `cargo run --release -p ch05 --bin NAME`.
- `exercises/` has the starter files. Each one compiles and fails its test.
- `solutions/` has the same files, solved and explained.
- `tests/` has the tests. `exN.rs` is the test of exercise N.
- `compile_fail/` has programs that the compiler refuses, if there are any.
- `capture.toml` lists the output that the text shows.

The output and the measurements are in `results/`. Messages of the compiler
and of Miri are broken into lines of at most 72 columns there.
