//! WASM workers implement the parallel-for in place of tinylid's native thread pool.
use super::Handle;
use core::ffi::c_void;

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn parallel_for(n: usize, task: usize, ctx: *const c_void);
}

/// # Safety
/// `h` is a fresh handle from tinylid_load, not yet shared with another thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_web_set_threads(h: *mut Handle, threads: usize) {
    let Some(h) = (unsafe { h.as_mut() }) else { return };
    h.model.set_parallel_for(threads, |n, task| {
        // The host waits for all workers before returning, so the borrowed closure stays alive.
        let ctx = &task as *const &(dyn Fn(usize) + Sync);
        unsafe { parallel_for(n, 0, ctx.cast()) };
    });
}

/// # Safety
/// `ctx` and `i` belong to a still-running parallel_for, with each i in 0..n issued once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_web_task(_task: usize, ctx: *const c_void, i: usize) {
    // Unlike tinyasr's C API there is only one trampoline, so no task table index is needed.
    let task = unsafe { &*ctx.cast::<&(dyn Fn(usize) + Sync)>() };
    task(i);
}
