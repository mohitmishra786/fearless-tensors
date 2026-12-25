# Fearless Tensors: the code

The programs of the book *Fearless Tensors: Build a fast CPU tensor library
in Rust, from a slice to a language model*. They build a small library
without dependencies, step by step, until it runs a language model on an
ordinary processor. Each fast routine asks what safety costs, and where
`unsafe` is worth it.

This repository has the code only. The text of the book is not in it.

## Run the model

You need `git`, `make`, `curl`, Python 3 and [Rust](https://rustup.rs), on
Linux or macOS. `cargo` installs the version that `rust-toolchain.toml`
names.

```sh
git clone https://github.com/mohitmishra786/fearless-tensors.git
cd fearless-tensors
make ch17
```

This downloads a model of 61 MB, builds the library and writes a story.
`make chA` lets the same model write in your browser.

## The chapters

```sh
make ch05                    # build the programs of chapter 5
make test-ch05               # run its tests
make exercise CH=05 N=2      # test your attempt at exercise 2
make solution CH=05 N=2      # run the same test on the solution
make bench-ch05              # repeat the measurements of chapter 5
```

[`code/README.md`](code/README.md) says more about each chapter's folder.

## What is where

| Folder | Content |
|---|---|
| `crates/tensor` | the library, which needs only the standard library |
| `crates/capi` | the same library for programs in C, from chapter 17 |
| `crates/bench` | the timer, from chapter 4 on |
| `crates/compare` | the wrappers for other libraries, from chapter 11 on |
| `code/ch01` to `code/ch17` | programs, tests, exercises and solutions |
| `code/chA` to `code/chC` | the programs of the appendices: a browser, wider vectors, training |
| `fuzz` | the fuzzer for files, from chapter 14 |
| `results` | what the programs print, and the measurements with their machines |
| `tools` | scripts that the build, the checks and the measurements use |

`results/unsafe.md` lists every use of `unsafe` in the library.

## Mistakes

Please open an issue for a mistake in the code or in the book. Before a pull
request, run `make test`.

## Licence

MIT, for everything in this repository. See [LICENSE](LICENSE).
