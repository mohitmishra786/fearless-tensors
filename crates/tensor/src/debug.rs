//! `Debug` for the types whose content is too long to print. They show
//! their shape, and that there is more.
#![forbid(unsafe_code)]

use crate::llama::Weights;
use crate::model::{Model, Story, Text};
#[cfg(feature = "testing")]
use crate::testing::Rng;
use crate::tokenizer::Tokenizer;
use crate::transformer::{Cache, Layer};
use crate::{
    IterMut, Packed, Parallel, Pool, QuantView, Quantized, Split,
    Tensor, View, ViewMut,
};
use std::fmt::{Debug, Formatter, Result};

// ANCHOR: macro
/// `Debug` with a name and a few numbers
macro_rules! short {
    ($([$($g:tt)*] $type:ty, $name:literal,
       |$x:ident| { $($field:literal: $value:expr),* };)*) => {
        $(impl<$($g)*> Debug for $type {
            fn fmt(&self, f: &mut Formatter<'_>) -> Result {
                let $x = self;
                let _ = $x;
                f.debug_struct($name)
                    $(.field($field, &$value))*
                    .finish_non_exhaustive()
            }
        })*
    };
}

short! {
    [T] Tensor<T>, "Tensor", |x| { "shape": x.shape() };
    [T] View<'_, T>, "View", |x| { "layout": x.layout() };
    [T] ViewMut<'_, T>, "ViewMut", |x| { "layout": x.layout() };
// ANCHOR_END: macro
    [T] IterMut<'_, T>, "IterMut", |x| {};
    [] Quantized, "Quantized", |x| { "shape": x.shape() };
    [] QuantView<'_>, "QuantView", |x| {};
    [] Packed, "Packed", |x| {};
    [] Parallel, "Parallel", |x| {};
    [M] Split<'_, M>, "Split", |x| { "threads": x.pool.threads() };
    [] Pool, "Pool", |x| { "threads": x.threads() };
    [] Weights, "Weights", |x| {};
    [M] Layer<'_, M>, "Layer", |x| {};
    [] Cache, "Cache", |x| { "used": x.used() };
    [M] Model<'_, M>, "Model", |x| { "config": x.config() };
    [] Text, "Text", |x| { "used": x.used() };
    [M, F] Story<'_, '_, M, F>, "Story", |x| {};
    [] Tokenizer, "Tokenizer", |x| {};
}

#[cfg(feature = "testing")]
short! {
    [] Rng, "Rng", |x| {};
}
