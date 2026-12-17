//! Float math for `no_std` builds, where `core` has no `sqrt`, `ln`, `sin`, `round` and the like.
//!
//! In `std` builds this module is empty and the inherent methods are used; `no_std` builds call the host's C libm
//! (on wasm32, Rust's compiler-builtins provides these symbols).

// Call sites import these traits only without `std` (each `use crate::compat::...` is behind the same `cfg`), so
// the method names resolve to these shims exactly when the inherent methods do not exist.
#[cfg(not(feature = "std"))]
pub(crate) use libm_shim::{F32Ext, F64Ext};

// lib.rs denies `unsafe_code` crate-wide; the FFI calls below are the only unsafe code this module needs.
#[cfg(not(feature = "std"))]
mod libm_shim {
    #![allow(unsafe_code)]

    // Resolved at link time against the host's libm (nothing is defined in Rust). Signatures follow the C ABI:
    // `f32` is C `float`, `f64` is C `double`. `round` and `roundf` round half away from zero, as Rust's `round` does.
    unsafe extern "C" {
        fn sqrtf(x: f32) -> f32;
        fn floorf(x: f32) -> f32;
        fn logf(x: f32) -> f32;
        fn atanf(x: f32) -> f32;
        fn sinf(x: f32) -> f32;
        fn cosf(x: f32) -> f32;
        fn sin(x: f64) -> f64;
        fn cos(x: f64) -> f64;
        fn log(x: f64) -> f64;
        fn pow(x: f64, y: f64) -> f64;
        fn round(x: f64) -> f64;
        fn roundf(x: f32) -> f32;
        fn log10f(x: f32) -> f32;
        fn exp(x: f64) -> f64;
        fn ceil(x: f64) -> f64;
    }

    /// The libm-backed `f32` methods tinyasr uses. `ln` is the natural logarithm (`logf`); `log10` is base 10.
    /// `sin_cos` is two separate calls (`sinf`, `cosf`), since no combined symbol is declared above.
    pub(crate) trait F32Ext: Sized {
        fn log10(self) -> Self;
        fn sqrt(self) -> Self;
        fn floor(self) -> Self;
        fn round(self) -> Self;
        fn ln(self) -> Self;
        fn atan(self) -> Self;
        fn sin_cos(self) -> (f32, f32);
    }

    impl F32Ext for f32 {
        #[inline]
        fn log10(self) -> Self {
            unsafe { log10f(self) }
        }
        #[inline]
        fn sqrt(self) -> Self {
            unsafe { sqrtf(self) }
        }
        #[inline]
        fn floor(self) -> Self {
            unsafe { floorf(self) }
        }
        #[inline]
        fn round(self) -> Self {
            unsafe { roundf(self) }
        }
        #[inline]
        fn ln(self) -> Self {
            unsafe { logf(self) }
        }
        #[inline]
        fn atan(self) -> Self {
            unsafe { atanf(self) }
        }
        #[inline]
        fn sin_cos(self) -> (f32, f32) {
            unsafe { (sinf(self), cosf(self)) }
        }
    }

    /// The libm-backed `f64` methods tinyasr uses. `ln` is the natural logarithm (`log`), `powf` is `pow`.
    /// Most calls are table setup (lid, zapformer), but `round` also runs per call (text.rs, session.rs).
    pub(crate) trait F64Ext {
        fn sin(self) -> Self;
        fn cos(self) -> Self;
        fn ln(self) -> Self;
        fn powf(self, y: Self) -> Self;
        fn round(self) -> Self;
        fn exp(self) -> Self;
        fn ceil(self) -> Self;
    }

    impl F64Ext for f64 {
        fn sin(self) -> Self {
            unsafe { sin(self) }
        }
        fn cos(self) -> Self {
            unsafe { cos(self) }
        }
        fn ln(self) -> Self {
            unsafe { log(self) }
        }
        fn powf(self, y: Self) -> Self {
            unsafe { pow(self, y) }
        }
        fn round(self) -> Self {
            unsafe { round(self) }
        }
        fn exp(self) -> Self {
            unsafe { exp(self) }
        }
        fn ceil(self) -> Self {
            unsafe { ceil(self) }
        }
    }
}
