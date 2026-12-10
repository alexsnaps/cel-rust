//! What an evaluation within an allocation budget allocates at once, beyond
//! the values the budget counts: the room made up front for a list or a map.
//!
//! The test binary's allocator records the largest allocation each thread
//! makes, which no value the evaluation returns would show.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use cel::extensions::two_var_comprehensions;
use cel::{Context, Env, ExecutionError, ResolveResult, RuntimeOptions};

struct RecordingLargest;

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

fn record(size: usize) {
    // Not recorded while the thread is torn down.
    let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
}

unsafe impl GlobalAlloc for RecordingLargest {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: RecordingLargest = RecordingLargest;

/// Evaluates `src` within `max_allocated_bytes`, where `l` is a list of a
/// million ints: what it returns, and the largest allocation it made.
fn largest_allocation(src: &str, max_allocated_bytes: u64) -> (ResolveResult, usize) {
    let mut env = Env::stdlib();
    env.add_extension(two_var_comprehensions).unwrap();
    env.set_options(RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes));
    let env = Arc::new(env);
    let program = env.compile(src).unwrap();
    let mut ctx = Context::with_env(env);
    ctx.add_variable("l", (0..1_000_000).collect::<Vec<i64>>())
        .unwrap();
    LARGEST.set(0);
    let result = program.execute(&ctx);
    (result, LARGEST.get())
}

/// Checks that evaluating `src` within 1000 bytes fails, having allocated no
/// more than a small multiple of that at once: a map holds its entries in
/// more room than it counts them for.
fn assert_reserves_within_budget(src: &str) {
    let (result, largest) = largest_allocation(src, 1000);
    assert_eq!(
        result,
        Err(ExecutionError::AllocationBudgetExceeded { limit: 1000 })
    );
    assert!(largest < 4000, "{largest} bytes at once");
}

#[test]
fn a_comprehension_reserves_no_more_than_the_budget_has_left() {
    assert_reserves_within_budget("l.map(x, x)");
    assert_reserves_within_budget("l.transformMap(i, v, v)");
}

#[test]
fn a_literal_reserves_no_more_than_the_budget_has_left() {
    let elements = vec!["0"; 10_000].join(", ");
    assert_reserves_within_budget(&format!("[{elements}]"));
    let entries = (0..10_000)
        .map(|i| format!("{i}: 0"))
        .collect::<Vec<_>>()
        .join(", ");
    assert_reserves_within_budget(&format!("{{{entries}}}"));
}
