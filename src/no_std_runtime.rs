//! The lang items a `no_std` static/shared library has to carry.
//!
//! A Rust library normally leaves both to the final binary, but a C or C++ host cannot define Rust
//! lang items, so the build without `std` provides them itself. `std` builds don't have
//! this module. The allocator forwards to the C runtime the host already links; panics abort.
//!
//! The module is compiled only when the `std` feature is off, the target is not `wasm32`, and
//! the crate is not under `cargo test` (see `lib.rs`).

#![allow(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
    fn abort() -> !;
}

/// Forwards to the host C allocator. Only pointer alignment is assumed from `malloc`; stricter
/// alignments are over-allocated and aligned by hand, with the original
/// pointer stored in the word just below the returned address.
struct HostAlloc;

// Alignment that `malloc` is trusted to return without help. Layouts at or below it go straight to
// `malloc`/`free`; anything stricter takes the over-allocate-and-stash path in `alloc`.
const MALLOC_ALIGN: usize = core::mem::align_of::<usize>();

unsafe impl GlobalAlloc for HostAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= MALLOC_ALIGN {
            return unsafe { malloc(layout.size()) };
        }
        // Worst-case block: the size, up to `align - 1` bytes to reach an aligned address, and one
        // word for the stashed original pointer.
        let Some(padded) = layout.size().checked_add(layout.align() + core::mem::size_of::<usize>()) else {
            return core::ptr::null_mut();
        };
        let raw = unsafe { malloc(padded) };
        if raw.is_null() {
            return raw;
        }
        // Skip one word so the stash slot (just below `aligned`) is still inside the block. `align_offset`
        // is less than `align`, so the returned address plus `size` stays inside `padded` bytes.
        let reserved = unsafe { raw.add(core::mem::size_of::<*mut u8>()) };
        let aligned = unsafe { reserved.add(reserved.align_offset(layout.align())) };
        // SAFETY: `aligned` is at least one word above `raw` and inside the padded block.
        unsafe { (aligned as *mut *mut u8).sub(1).write(raw) };
        aligned
    }

    // `layout` must be the one the block was allocated with, so the same branch is taken here.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() <= MALLOC_ALIGN {
            unsafe { free(ptr) };
        } else {
            // SAFETY: alloc stored the original pointer just below the address it returned.
            unsafe { free((ptr as *mut *mut u8).sub(1).read()) };
        }
    }
}

/// Makes `HostAlloc` the allocator for every `alloc` collection in this static library.
#[global_allocator]
static ALLOCATOR: HostAlloc = HostAlloc;

/// Panic handler required by a `no_std` build. Aborts through the host's `abort()`.
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // No message: formatting would pull in core::fmt, which a no_std build tries to leave out.
    unsafe { abort() }
}

/// Personality routine that the `core` lang items need. It is never called, because panics abort
/// (`panic = "abort"` in the release profile, and the panic handler above in any case). Android's
/// precompiled `core`/`alloc` still reference this symbol, so it must exist.
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}
