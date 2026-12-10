//! Per-evaluation runtime state: cooperative interruption, and iteration and
//! allocation budgets.
//!
//! Evaluation of a CEL expression is bounded by three independent mechanisms:
//!
//! - an [`Interrupt`] handle, set per evaluation on the [`Context`](crate::Context)
//!   with [`Context::set_interrupt`](crate::Context::set_interrupt), that the
//!   interpreter polls while iterating comprehensions (`all`, `exists`, `map`,
//!   `filter`, ...);
//! - an iteration budget, configured on the [`Env`](crate::Env) through
//!   [`RuntimeOptions`], that caps the total number of comprehension iterations
//!   performed by a single evaluation, nested comprehensions included;
//! - an allocation budget, configured the same way, that caps the bytes of
//!   the values a single evaluation creates.
//!
//! When one trips, evaluation aborts with
//! [`ExecutionError::Interrupted`](crate::ExecutionError::Interrupted),
//! [`ExecutionError::IterationBudgetExceeded`](crate::ExecutionError::IterationBudgetExceeded)
//! or [`ExecutionError::AllocationBudgetExceeded`].
//! Unlike ordinary CEL errors, these are never absorbed by `||`, `&&`, or
//! optional accessors: once tripped, the evaluation as a whole fails.
//!
//! They fail an evaluation that goes too far, but don't bound the memory of
//! the process: see [`RuntimeOptions::with_max_allocated_bytes`].
//!
//! # Compared with cel-go and cel-cpp
//!
//! The interrupt handle plays the part of the `context.Context` that cel-go's
//! `Program.ContextEval` takes; cel-cpp has no equivalent. The iteration
//! budget is cel-cpp's `comprehension_max_iterations`; cel-go has none, its
//! closest option being `cel.CostLimit`. Neither has an allocation budget.
//! Each item documents where it differs.

pub(crate) mod allocation;

use crate::ExecutionError;
use allocation::AllocationBudget;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// A cancellation signal consulted by the interpreter during evaluation.
///
/// Implement this for whatever drives cancellation in your application: a
/// flag flipped from another thread, a deadline, a runtime's cancellation
/// token. The interpreter polls it while iterating comprehensions, and custom
/// functions can poll it through
/// [`FunctionContext::is_interrupted`](crate::FunctionContext::is_interrupted).
///
/// Implementations are provided for [`AtomicBool`], [`Deadline`], and any
/// `Fn() -> bool + Send + Sync` closure.
///
/// # Example
/// ```
/// use cel::{Context, Deadline, Env};
/// use std::sync::Arc;
/// use std::time::Duration;
///
/// let env = Arc::new(Env::stdlib());
/// let program = env.compile("[1, 2, 3].all(x, x > 0)").unwrap();
/// let deadline = Deadline::after(Duration::from_millis(50));
/// let mut ctx = Context::with_env(env);
/// ctx.set_interrupt(&deadline);
/// assert_eq!(program.execute(&ctx), Ok(true.into()));
/// ```
///
/// # Compared with cel-go and cel-cpp
///
/// cel-go cancels an evaluation through the `context.Context` passed to
/// `Program.ContextEval`, but only checks it in programs built with
/// `cel.InterruptCheckFrequency(n)`, for some `n > 0`: by default, a cancelled
/// context goes unnoticed. Here, setting a handle is what turns polling on.
///
/// In cel-go, an interrupted comprehension evaluates to an ordinary error
/// value, which `||` and `&&` absorb like any other: with the context
/// cancelled, `list.all(x, x > 0) || true` is `true`. Here, an interruption
/// fails the whole evaluation with [`ExecutionError::Interrupted`]. cel-go's
/// error also carries the context's cause, as in `operation interrupted:
/// context canceled`, while [`ExecutionError::Interrupted`] doesn't say which
/// handle tripped.
///
/// cel-cpp has no way to cancel an evaluation.
pub trait Interrupt: Send + Sync {
    /// Returns `true` once evaluation should stop.
    fn is_interrupted(&self) -> bool;
}

impl Interrupt for AtomicBool {
    fn is_interrupted(&self) -> bool {
        self.load(Ordering::Relaxed)
    }
}

impl<F> Interrupt for F
where
    F: Fn() -> bool + Send + Sync,
{
    fn is_interrupted(&self) -> bool {
        self()
    }
}

/// An [`Interrupt`] that trips once a point in time has passed.
///
/// # Example
/// ```
/// use cel::Deadline;
/// use std::time::Duration;
///
/// let deadline = Deadline::after(Duration::from_secs(1));
/// ```
///
/// # Compared with cel-go and cel-cpp
///
/// This is cel-go's `context.WithDeadline`, or `context.WithTimeout`, passed
/// to `Program.ContextEval`, with the differences [`Interrupt`] lists. cel-cpp
/// has no equivalent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline(Instant);

impl Deadline {
    /// A deadline that trips at the given instant.
    pub fn at(instant: Instant) -> Self {
        Deadline(instant)
    }

    /// A deadline that trips once `timeout` has elapsed from now.
    ///
    /// Saturates at the far future if `Instant::now() + timeout` would overflow.
    pub fn after(timeout: Duration) -> Self {
        let now = Instant::now();
        Deadline(
            now.checked_add(timeout)
                .unwrap_or(now + Duration::from_secs(u32::MAX as u64)),
        )
    }

    /// The instant at which this deadline trips.
    pub fn instant(&self) -> Instant {
        self.0
    }
}

impl Interrupt for Deadline {
    fn is_interrupted(&self) -> bool {
        Instant::now() >= self.0
    }
}

/// Runtime policy shared by every evaluation performed under an [`Env`](crate::Env).
///
/// # Example
/// ```
/// use cel::{Context, Env, ExecutionError, RuntimeOptions};
/// use std::sync::Arc;
///
/// let mut env = Env::stdlib();
/// env.set_options(RuntimeOptions::default().with_max_iterations(5));
/// let env = Arc::new(env);
/// let ctx = Context::with_env(env.clone());
///
/// let program = env.compile("[1, 2, 3].all(x, x > 0)").unwrap();
/// assert_eq!(program.execute(&ctx), Ok(true.into()));
///
/// let program = env.compile("[1, 2, 3, 4, 5, 6].all(x, x > 0)").unwrap();
/// assert_eq!(
///     program.execute(&ctx),
///     Err(ExecutionError::IterationBudgetExceeded { limit: 5 })
/// );
/// ```
///
/// # Compared with cel-go and cel-cpp
///
/// The name and the iteration budget come from cel-cpp's `cel::RuntimeOptions`.
/// cel-go sets its equivalents per program, as `cel.ProgramOption`s, rather
/// than on the environment.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RuntimeOptions {
    max_iterations: u64,
    interrupt_check_frequency: u64,
    max_allocated_bytes: u64,
}

impl Default for RuntimeOptions {
    /// No iteration or allocation budget, and the interrupt handle polled on
    /// every iteration.
    fn default() -> Self {
        RuntimeOptions {
            max_iterations: 0,
            interrupt_check_frequency: 1,
            max_allocated_bytes: 0,
        }
    }
}

impl RuntimeOptions {
    /// Caps the total number of comprehension iterations a single evaluation may
    /// perform, across all comprehensions in the expression, nested ones included.
    ///
    /// Zero, the default, means unlimited.
    ///
    /// # Compared with cel-go and cel-cpp
    ///
    /// This is cel-cpp's `comprehension_max_iterations`. Both charge an
    /// iteration as each element is fetched, before the loop condition, so the
    /// element that ends a short-circuiting `all` or `exists` counts too. They
    /// differ in two ways:
    ///
    /// - cel-cpp defaults to a budget of 10 000, where the default here is none;
    /// - cel-cpp fails once the count reaches the limit, so a limit of `n`
    ///   allows `n - 1` iterations, where here it allows `n`.
    ///
    /// cel-go has no iteration budget. Its closest option, `cel.CostLimit`,
    /// charges every operation an evaluation performs, not only iterations, so
    /// its limits don't carry over.
    pub fn with_max_iterations(mut self, max_iterations: u64) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Polls the [`Interrupt`] handle every `frequency` comprehension iterations.
    ///
    /// The default is one, polling on every iteration. Zero is clamped to one:
    /// setting a frequency never disables interruption.
    ///
    /// # Compared with cel-go and cel-cpp
    ///
    /// This is cel-go's `cel.InterruptCheckFrequency`, except that there zero,
    /// the default, turns interruption off. Here, setting a handle is what turns
    /// polling on, so zero is clamped instead. cel-go also polls after each
    /// iteration's step, rather than before the iteration. In both, iterations
    /// are counted across all the comprehensions of an evaluation.
    ///
    /// cel-cpp has no interrupt to poll.
    pub fn with_interrupt_check_frequency(mut self, frequency: u64) -> Self {
        self.interrupt_check_frequency = frequency.max(1);
        self
    }

    /// Caps the bytes of the values a single evaluation creates, failing it
    /// with [`ExecutionError::AllocationBudgetExceeded`] once they would add
    /// up to more.
    ///
    /// Zero, the default, means unlimited.
    ///
    /// Every value counts, and none is given back: a value counts when it is
    /// created, even if it is dropped right after. So the budget bounds how
    /// much an evaluation can build, however it arranges its values: one large
    /// string, many smaller ones, or nested lists.
    ///
    /// A value counts as the bytes of its data: a `string` or `bytes` as its
    /// length, a `list`, `map` or struct as its elements, entries or fields
    /// plus the memory that holds each of them, an `optional` as its value,
    /// and anything else as nothing, values of the application's own types
    /// included. Copies count too: binding a list's element to a
    /// comprehension's variable copies it, as does putting a variable in a
    /// list.
    ///
    /// Where it can, evaluation checks before it allocates: `+` on strings,
    /// bytes and lists, and the strings extension's `replace`, `split` and
    /// `join`, which can make a result much larger than their arguments, fail
    /// without allocating. Other functions, the application's own included,
    /// count their result once they return it, even an argument passed back
    /// as it was given, but for those of this crate that only do that, as
    /// `dyn` does.
    ///
    /// The value an evaluation returns is copied once more, into a
    /// [`Value`](crate::Value), and that copy counts as well. The values the
    /// application provides, as variables or from a resolver, don't count, and
    /// neither does what functions allocate other than their result.
    ///
    /// # Not a limit on memory
    ///
    /// The budget counts values, not the memory the process uses, which can
    /// go past it:
    ///
    /// - the size counted for a value is an estimate, which leaves out what
    ///   the allocator adds and the spare capacity of a string or list built
    ///   in steps;
    /// - a function that can't tell the size of its result beforehand has
    ///   built it by the time it's counted, so the call that crosses the
    ///   budget still allocates its result;
    /// - the check before `+`, `replace`, `split` or `join` reads their
    ///   arguments, which a list or map of the application's own type may
    ///   hold differently once read again to build the result: what it then
    ///   holds beyond what was checked is only counted once the result is
    ///   built. On values of this crate's types, the check is exact;
    /// - what functions allocate while they run, other than their result,
    ///   isn't counted, nor is what the interpreter allocates for itself.
    ///
    /// So an evaluation can hold a small multiple of the budget, and more if
    /// the application's own functions allocate a lot. Where that matters, as
    /// when evaluating untrusted expressions, also run evaluations in a
    /// process of their own, with a memory limit set by the operating system,
    /// such as a cgroup or `setrlimit`: in Rust, an allocation that fails
    /// aborts the whole process, not only the evaluation. The budget fails
    /// most runaway evaluations cleanly, long before they reach that limit;
    /// the process limit catches the rest.
    ///
    /// # Example
    /// ```
    /// use cel::{Context, Env, ExecutionError, RuntimeOptions};
    /// use std::sync::Arc;
    ///
    /// let mut env = Env::stdlib();
    /// env.set_options(RuntimeOptions::default().with_max_allocated_bytes(1024));
    /// let env = Arc::new(env);
    /// let ctx = Context::with_env(env.clone());
    ///
    /// let program = env.compile("['abc'].map(s, s + s)").unwrap();
    /// assert!(program.execute(&ctx).is_ok());
    ///
    /// // Each `map` doubles the string: this would build a 15 GB string.
    /// let doubling = format!("['abcdefghijklmno']{}", ".map(s, s + s)".repeat(30));
    /// let program = env.compile(&doubling).unwrap();
    /// assert_eq!(
    ///     program.execute(&ctx),
    ///     Err(ExecutionError::AllocationBudgetExceeded { limit: 1024 })
    /// );
    /// ```
    ///
    /// # Compared with cel-go and cel-cpp
    ///
    /// Neither has an allocation budget. cel-go's `cel.CostLimit` bounds
    /// memory indirectly: it charges an evaluation's operations, those that
    /// copy data in proportion to their size, so the limit also caps the bytes
    /// they produce. It charges a call once it returns, though, so the
    /// allocation that crosses the limit still happens. cel-cpp has no limit
    /// on memory.
    pub fn with_max_allocated_bytes(mut self, max_allocated_bytes: u64) -> Self {
        self.max_allocated_bytes = max_allocated_bytes;
        self
    }

    /// The iteration budget, zero meaning unlimited.
    pub fn max_iterations(&self) -> u64 {
        self.max_iterations
    }

    /// The allocation budget in bytes, zero meaning unlimited.
    pub fn max_allocated_bytes(&self) -> u64 {
        self.max_allocated_bytes
    }

    /// How many comprehension iterations run between polls of the interrupt handle.
    pub fn interrupt_check_frequency(&self) -> u64 {
        self.interrupt_check_frequency
    }
}

const ABORT_NONE: u8 = 0;
const ABORT_BUDGET: u8 = 1;
const ABORT_INTERRUPTED: u8 = 2;
const ABORT_ALLOCATION: u8 = 3;

/// Per-evaluation state, created by the outermost evaluation entry point and
/// shared by every nested scope and re-entrant call underneath it.
///
/// This type is opaque: it is managed entirely by the interpreter and exposes
/// no public API. It is only nameable so that it may appear as a field of
/// [`Context::Child`](crate::Context::Child).
///
/// Counters are atomics rather than `Cell`s so that `Context` stays `Sync`: an
/// evaluation is single-threaded, but a function can run nested evaluations
/// concurrently, sharing the frame. Each counter is updated in one atomic
/// step, and guards nothing else, so relaxed ordering is sufficient.
pub struct Frame<'a> {
    interrupt: Option<&'a dyn Interrupt>,
    max_iterations: u64,
    check_frequency: u64,
    allocation: AllocationBudget,
    iterations: AtomicU64,
    polls: AtomicU64,
    abort: AtomicU8,
}

impl<'a> Frame<'a> {
    pub(crate) fn new(options: &RuntimeOptions, interrupt: Option<&'a dyn Interrupt>) -> Self {
        Frame {
            interrupt,
            max_iterations: options.max_iterations,
            check_frequency: options.interrupt_check_frequency.max(1),
            allocation: AllocationBudget::new(options.max_allocated_bytes),
            iterations: AtomicU64::new(0),
            polls: AtomicU64::new(0),
            abort: AtomicU8::new(ABORT_NONE),
        }
    }

    /// Whether this evaluation has an allocation budget to charge.
    #[inline]
    pub(crate) fn counts_allocations(&self) -> bool {
        self.allocation.limit > 0
    }

    /// Charges `bytes` to the allocation budget, failing once they're more
    /// than it has left.
    ///
    /// Once an abort has been recorded, every subsequent call fails immediately.
    pub(crate) fn charge(&self, bytes: u64) -> Result<(), ExecutionError> {
        if !self.counts_allocations() {
            return Ok(());
        }
        if let Some(err) = self.abort_error() {
            return Err(err);
        }
        if self.allocation.try_charge(bytes) {
            Ok(())
        } else {
            self.record(ABORT_ALLOCATION);
            Err(self.abort_error().expect("abort was just recorded"))
        }
    }

    /// Accounts for one comprehension iteration: enforces the budget and polls
    /// the interrupt handle at the configured frequency.
    ///
    /// Once an abort has been recorded, every subsequent call fails immediately.
    #[inline]
    pub(crate) fn tick(&self) -> Result<(), ExecutionError> {
        if let Some(err) = self.abort_error() {
            return Err(err);
        }
        let iterations = self.iterations.fetch_add(1, Ordering::Relaxed) + 1;
        if self.max_iterations > 0 && iterations > self.max_iterations {
            self.record(ABORT_BUDGET);
            return Err(self.abort_error().expect("abort was just recorded"));
        }
        if let Some(interrupt) = self.interrupt {
            let polls = self.polls.fetch_add(1, Ordering::Relaxed) + 1;
            if polls % self.check_frequency == 0 && interrupt.is_interrupted() {
                self.record(ABORT_INTERRUPTED);
                return Err(ExecutionError::Interrupted);
            }
        }
        Ok(())
    }

    /// Polls the interrupt handle directly, bypassing the frequency gate.
    ///
    /// Observing an interrupt is sticky: the evaluation will fail with
    /// [`ExecutionError::Interrupted`] even if the caller goes on to return a value.
    pub(crate) fn observe_interrupt(&self) -> bool {
        if self.abort.load(Ordering::Relaxed) == ABORT_INTERRUPTED {
            return true;
        }
        match self.interrupt {
            Some(interrupt) if interrupt.is_interrupted() => {
                self.record(ABORT_INTERRUPTED);
                true
            }
            _ => false,
        }
    }

    /// Replaces a result with the recorded abort, if any.
    ///
    /// This is the backstop guaranteeing an abort surfaces even if the error
    /// value was swallowed somewhere along the way.
    pub(crate) fn finish<T>(&self, result: Result<T, ExecutionError>) -> Result<T, ExecutionError> {
        match self.abort_error() {
            Some(err) => Err(err),
            None => result,
        }
    }

    /// Records an abort. An interrupt always wins over a budget overrun, since
    /// the embedder asked for it explicitly.
    fn record(&self, abort: u8) {
        if abort == ABORT_INTERRUPTED {
            self.abort.store(ABORT_INTERRUPTED, Ordering::Relaxed);
        } else {
            let _ = self.abort.compare_exchange(
                ABORT_NONE,
                abort,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    fn abort_error(&self) -> Option<ExecutionError> {
        match self.abort.load(Ordering::Relaxed) {
            ABORT_INTERRUPTED => Some(ExecutionError::Interrupted),
            ABORT_BUDGET => Some(ExecutionError::IterationBudgetExceeded {
                limit: self.max_iterations,
            }),
            ABORT_ALLOCATION => Some(ExecutionError::AllocationBudgetExceeded {
                limit: self.allocation.limit,
            }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::CelString;
    use crate::common::value::Val;
    use crate::{Context, Env, ExecutionError, FunctionContext, Program, ResolveResult, Value};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn budgeted(max_iterations: u64) -> Context<'static, 'static> {
        let mut env = Env::stdlib();
        env.set_options(RuntimeOptions::default().with_max_iterations(max_iterations));
        Context::with_env(Arc::new(env))
    }

    fn run(ctx: &Context, src: &str) -> ResolveResult {
        Program::compile(src).expect("must parse").execute(ctx)
    }

    fn run_optional(ctx: &Context, src: &str) -> ResolveResult {
        let expr = crate::parser::Parser::new()
            .enable_optional_syntax(true)
            .parse(src)
            .expect("must parse");
        ctx.resolve(&expr)
    }

    fn budget_exceeded(limit: u64) -> ResolveResult {
        Err(ExecutionError::IterationBudgetExceeded { limit })
    }

    #[test]
    fn budget_off_by_default() {
        let ctx = Context::default();
        assert_eq!(ctx.env().options().max_iterations(), 0);
        assert_eq!(ctx.env().options().interrupt_check_frequency(), 1);
        let list: Vec<i64> = (0..20_000).collect();
        let mut ctx = Context::default();
        ctx.add_variable("list", list).unwrap();
        assert_eq!(run(&ctx, "list.all(x, x >= 0)"), Ok(true.into()));
    }

    #[test]
    fn zero_frequency_clamps_to_one() {
        let options = RuntimeOptions::default().with_interrupt_check_frequency(0);
        assert_eq!(options.interrupt_check_frequency(), 1);
    }

    #[test]
    fn budget_trips_at_limit() {
        let ctx = budgeted(3);
        assert_eq!(run(&ctx, "[1, 2, 3].all(x, x > 0)"), Ok(true.into()));
        assert_eq!(run(&ctx, "[1, 2, 3, 4].all(x, x > 0)"), budget_exceeded(3));
    }

    #[test]
    fn budget_is_global_across_nested_comprehensions() {
        // 2 outer + 2 * 2 inner = 6 iterations
        let ctx = budgeted(6);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, [1, 2].all(y, y > 0))"),
            Ok(true.into())
        );
        let ctx = budgeted(5);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, [1, 2].all(y, y > 0))"),
            budget_exceeded(5)
        );
    }

    #[test]
    fn budget_is_global_across_sibling_comprehensions() {
        let ctx = budgeted(4);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) && [1, 2].all(x, x > 0)"),
            Ok(true.into())
        );
        let ctx = budgeted(3);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) && [1, 2].all(x, x > 0)"),
            budget_exceeded(3)
        );
    }

    #[test]
    fn budget_counts_map_and_filter() {
        let ctx = budgeted(3);
        for src in [
            "[1, 2, 3].map(x, x)",
            "[1, 2, 3].filter(x, x > 0)",
            "[1, 2, 3].map(x, x > 0, x)",
        ] {
            assert!(run(&ctx, src).is_ok(), "{src}");
        }
        for src in [
            "[1, 2, 3, 4].map(x, x)",
            "[1, 2, 3, 4].filter(x, x > 0)",
            "[1, 2, 3, 4].map(x, x > 0, x)",
        ] {
            assert_eq!(run(&ctx, src), budget_exceeded(3), "{src}");
        }
    }

    #[test]
    fn budget_counts_map_around_nested_comprehensions() {
        // 2 outer `map` + 2 * 2 inner `all` = 6 iterations
        let ctx = budgeted(6);
        assert!(run(&ctx, "[1, 2].map(x, [1, 2].all(y, y > 0))").is_ok());
        let ctx = budgeted(5);
        assert_eq!(
            run(&ctx, "[1, 2].map(x, [1, 2].all(y, y > 0))"),
            budget_exceeded(5)
        );
    }

    #[test]
    fn budget_stops_counting_once_all_or_exists_is_decided() {
        // The first element decides both: the loop ticks for the second, whose
        // `loop_cond` stops it, and never reaches the last two.
        let ctx = budgeted(2);
        assert_eq!(run(&ctx, "[1, 2, 3, 4].all(x, x < 0)"), Ok(false.into()));
        assert_eq!(run(&ctx, "[1, 2, 3, 4].exists(x, x > 0)"), Ok(true.into()));
    }

    #[test]
    fn budget_is_per_evaluation() {
        let ctx = budgeted(3);
        for _ in 0..5 {
            assert_eq!(run(&ctx, "[1, 2, 3].all(x, x > 0)"), Ok(true.into()));
        }
    }

    #[test]
    fn budget_is_not_absorbed_by_logical_or() {
        let ctx = budgeted(1);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) || true"),
            budget_exceeded(1)
        );
        assert_eq!(
            run(&ctx, "false || [1, 2].all(x, x > 0)"),
            budget_exceeded(1)
        );
    }

    #[test]
    fn budget_is_not_absorbed_by_logical_and() {
        let ctx = budgeted(1);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) && false"),
            budget_exceeded(1)
        );
        assert_eq!(
            run(&ctx, "true && [1, 2].all(x, x > 0)"),
            budget_exceeded(1)
        );
    }

    #[test]
    fn budget_is_not_absorbed_by_all_macro_predicate() {
        // `all` wraps its predicate in @not_strictly_false, which turns errors into `true`.
        let ctx = budgeted(2);
        assert_eq!(
            run(&ctx, "[1].all(x, [1, 2].all(y, y > 0))"),
            budget_exceeded(2)
        );
    }

    #[test]
    fn budget_is_not_absorbed_by_optional_accessors() {
        let ctx = budgeted(1);
        assert_eq!(
            run_optional(&ctx, "{'a': 1}[?'a'].orValue([1, 2].all(x, x > 0))"),
            budget_exceeded(1)
        );
        assert_eq!(
            run_optional(&ctx, "[[1, 2].all(x, x > 0)][?0].hasValue()"),
            budget_exceeded(1)
        );
        assert_eq!(
            run_optional(&ctx, "{'a': [1, 2].all(x, x > 0)}.?a.hasValue()"),
            budget_exceeded(1)
        );
    }

    #[test]
    fn budget_is_not_absorbed_by_ternary() {
        let ctx = budgeted(1);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) ? 1 : 2"),
            budget_exceeded(1)
        );
    }

    #[test]
    fn budget_is_shared_with_reentrant_function_calls() {
        fn reenter(ftx: &FunctionContext) -> ResolveResult {
            let program = Program::compile("[1, 2, 3].all(x, x > 0)").unwrap();
            program.execute(ftx.ptx)
        }
        let mut ctx = budgeted(4);
        ctx.add_function("reenter", reenter).unwrap();
        // 2 outer iterations, each re-entering for 3 more: 8 > 4.
        assert_eq!(run(&ctx, "[1, 2].all(x, reenter())"), budget_exceeded(4));
        // A single nested execute fits: 1 + 3 = 4.
        assert_eq!(run(&ctx, "[1].all(x, reenter())"), Ok(true.into()));
    }

    #[test]
    fn nested_execute_cannot_discard_the_abort() {
        fn swallow(ftx: &FunctionContext) -> ResolveResult {
            let program = Program::compile("[1, 2, 3].all(x, x > 0)").unwrap();
            let _ = program.execute(ftx.ptx);
            Ok(Value::Bool(true))
        }
        let mut ctx = budgeted(2);
        ctx.add_function("swallow", swallow).unwrap();
        assert_eq!(run(&ctx, "swallow()"), budget_exceeded(2));
    }

    #[test]
    fn context_resolve_is_budgeted() {
        let ctx = budgeted(1);
        let program = Program::compile("[1, 2].all(x, x > 0)").unwrap();
        assert_eq!(ctx.resolve(program.expression()), budget_exceeded(1));
    }

    #[test]
    fn atomic_bool_interrupts_from_another_thread() {
        let flag = AtomicBool::new(false);
        let list: Vec<i64> = (0..1_000_000).collect();
        let mut ctx = Context::default();
        ctx.add_variable("list", list).unwrap();
        ctx.set_interrupt(&flag);
        // Each iteration runs another `all` over 1000 elements, so a full run takes seconds.
        let program = Program::compile("list.all(x, list.exists(y, y > x + 1000))").unwrap();
        let result = std::thread::scope(|scope| {
            let flag = &flag;
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                flag.store(true, Ordering::Relaxed);
            });
            program.execute(&ctx)
        });
        assert_eq!(result, Err(ExecutionError::Interrupted));
    }

    #[test]
    fn deadline_interrupts() {
        let deadline = Deadline::after(Duration::from_millis(10));
        let list: Vec<i64> = (0..1_000_000).collect();
        let mut ctx = Context::default();
        ctx.add_variable("list", list).unwrap();
        ctx.set_interrupt(&deadline);
        let program = Program::compile("list.all(x, list.exists(y, y > x + 1000))").unwrap();
        assert_eq!(program.execute(&ctx), Err(ExecutionError::Interrupted));
    }

    #[test]
    fn closure_interrupts() {
        let interrupt = || true;
        let mut ctx = Context::default();
        ctx.set_interrupt(&interrupt);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0)"),
            Err(ExecutionError::Interrupted)
        );
        // No comprehension, nothing polled: the expression completes.
        assert_eq!(run(&ctx, "1 + 1"), Ok(2.into()));
    }

    #[test]
    fn interrupt_set_on_a_child_scope_is_honoured() {
        let interrupt = || true;
        let root = Context::default();
        let mut child = root.new_inner_scope();
        child.set_interrupt(&interrupt);
        assert_eq!(
            run(&child, "[1, 2].all(x, x > 0)"),
            Err(ExecutionError::Interrupted)
        );
    }

    #[test]
    fn interrupt_is_not_absorbed_by_logical_or() {
        let interrupt = || true;
        let mut ctx = Context::default();
        ctx.set_interrupt(&interrupt);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0) || true"),
            Err(ExecutionError::Interrupted)
        );
    }

    #[test]
    fn interrupt_stops_map_and_filter() {
        let interrupt = || true;
        let mut ctx = Context::default();
        ctx.set_interrupt(&interrupt);
        for src in [
            "[1, 2].map(x, x)",
            "[1, 2].filter(x, x > 0)",
            "[1, 2].map(x, x > 0, x)",
        ] {
            assert_eq!(run(&ctx, src), Err(ExecutionError::Interrupted), "{src}");
        }
    }

    #[test]
    fn interrupt_check_frequency_gates_polling() {
        let polls = AtomicU64::new(0);
        let interrupt = || {
            polls.fetch_add(1, Ordering::Relaxed);
            false
        };
        let mut env = Env::stdlib();
        env.set_options(RuntimeOptions::default().with_interrupt_check_frequency(10));
        let mut ctx = Context::with_env(Arc::new(env));
        ctx.set_interrupt(&interrupt);
        let list: Vec<i64> = (0..100).collect();
        ctx.add_variable("list", list).unwrap();
        assert_eq!(run(&ctx, "list.all(x, x >= 0)"), Ok(true.into()));
        assert_eq!(polls.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn function_observing_interrupt_is_sticky() {
        fn observe(ftx: &FunctionContext) -> ResolveResult {
            assert!(ftx.is_interrupted());
            Ok(Value::Bool(false))
        }
        let interrupt = || true;
        let mut ctx = Context::default();
        ctx.set_interrupt(&interrupt);
        ctx.add_function("observe", observe).unwrap();
        assert_eq!(run(&ctx, "observe()"), Err(ExecutionError::Interrupted));
    }

    #[test]
    fn fatal_function_error_is_not_absorbed_by_all_or_exists() {
        // Neither function polls the frame, so it never records the abort:
        // only the error carries it.
        fn interrupted(_: &FunctionContext) -> ResolveResult {
            Err(ExecutionError::Interrupted)
        }
        fn over_budget(_: &FunctionContext) -> ResolveResult {
            Err(ExecutionError::IterationBudgetExceeded { limit: 1 })
        }
        let mut ctx = Context::default();
        ctx.add_function("interrupted", interrupted).unwrap();
        ctx.add_function("overBudget", over_budget).unwrap();
        // The second element settles the result, which would absorb an
        // ordinary error from the first.
        assert_eq!(
            run(&ctx, "[0, 1].all(x, x == 0 ? interrupted() : false)"),
            Err(ExecutionError::Interrupted)
        );
        assert_eq!(
            run(&ctx, "[0, 1].exists(x, x == 0 ? interrupted() : true)"),
            Err(ExecutionError::Interrupted)
        );
        assert_eq!(
            run(&ctx, "[0, 1].all(x, x == 0 ? overBudget() : false)"),
            budget_exceeded(1)
        );
    }

    #[test]
    fn function_without_interrupt_is_not_interrupted() {
        fn observe(ftx: &FunctionContext) -> ResolveResult {
            Ok(Value::Bool(ftx.is_interrupted()))
        }
        let mut ctx = Context::default();
        ctx.add_function("observe", observe).unwrap();
        assert_eq!(run(&ctx, "observe()"), Ok(false.into()));
    }

    #[test]
    fn interrupt_wins_over_budget() {
        let interrupt = || true;
        let mut ctx = budgeted(1);
        ctx.set_interrupt(&interrupt);
        assert_eq!(
            run(&ctx, "[1, 2].all(x, x > 0)"),
            Err(ExecutionError::Interrupted)
        );
    }

    #[test]
    fn frame_records_first_budget_only() {
        let options = RuntimeOptions::default().with_max_iterations(1);
        let frame = Frame::new(&options, None);
        assert!(frame.tick().is_ok());
        assert_eq!(
            frame.tick(),
            Err(ExecutionError::IterationBudgetExceeded { limit: 1 })
        );
        // Sticky: still failing, and finish() overrides a value.
        assert_eq!(
            frame.tick(),
            Err(ExecutionError::IterationBudgetExceeded { limit: 1 })
        );
        assert_eq!(
            frame.finish(Ok(())),
            Err(ExecutionError::IterationBudgetExceeded { limit: 1 })
        );
    }

    #[test]
    fn context_stays_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Context>();
    }

    // Custom map fixtures shared by the value-size and evaluator tests.

    /// A map, as an application could define one, that makes its values as
    /// they're looked up: at each of its keys, `0`, `1`, …, another such map
    /// one level shallower, or a string of `leaf` bytes at the bottom. It
    /// counts its lookups.
    #[derive(Clone, Debug)]
    pub(super) struct Unfolding {
        depth: usize,
        keys: Arc<Vec<CelString<'static>>>,
        leaf: usize,
        pub(super) lookups: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Unfolding {
        pub(super) fn new(depth: usize, width: usize, leaf: usize) -> Self {
            let keys = (0..width).map(|key| CelString::from(key.to_string()));
            Unfolding {
                depth,
                keys: Arc::new(keys.collect()),
                leaf,
                lookups: Arc::default(),
            }
        }
    }

    struct UnfoldingKeys<'b>(std::slice::Iter<'b, CelString<'static>>);

    impl<'b, 'v> crate::common::traits::Iterator<'b, 'v> for UnfoldingKeys<'b> {
        fn next(&mut self) -> Option<&'b (dyn Val + 'v)> {
            self.0.next().map(|key| key as &dyn Val)
        }
    }

    impl crate::common::traits::Iterable for Unfolding {
        fn iter<'b, 'v>(&'b self) -> Box<dyn crate::common::traits::Iterator<'b, 'v> + 'b>
        where
            Self: 'v,
        {
            Box::new(UnfoldingKeys(self.keys.iter()))
        }
    }

    impl crate::common::traits::Indexer for Unfolding {
        fn get<'b, 'v>(
            &'b self,
            _: &dyn Val,
        ) -> Result<crate::common::value::CowVal<'b, 'v>, ExecutionError>
        where
            Self: 'v,
        {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            let value: Box<dyn Val> = match self.depth {
                0 => Box::new(CelString::from("x".repeat(self.leaf))),
                depth => Box::new(Unfolding {
                    depth: depth - 1,
                    ..self.clone()
                }),
            };
            Ok(crate::common::value::CowVal::Owned(value))
        }

        fn steal<'v>(self: Box<Self>, idx: &dyn Val) -> Result<Box<dyn Val + 'v>, ExecutionError>
        where
            Self: 'v,
        {
            self.get(idx).map(|value| value.into_owned())
        }
    }

    impl Val for Unfolding {
        fn get_type(&self) -> &crate::common::types::Type {
            &crate::common::types::MAP_TYPE
        }

        fn cel_type() -> &'static crate::common::types::Type {
            &crate::common::types::MAP_TYPE
        }

        fn as_iterable<'b, 'v>(&'b self) -> Option<&'b (dyn crate::common::traits::Iterable + 'v)>
        where
            Self: 'v,
        {
            Some(self)
        }

        fn as_indexer<'b, 'v>(&'b self) -> Option<&'b (dyn crate::common::traits::Indexer + 'v)>
        where
            Self: 'v,
        {
            Some(self)
        }

        fn clone_as_boxed<'v>(&self) -> Box<dyn Val + 'v>
        where
            Self: 'v,
        {
            Box::new(self.clone())
        }
    }

    /// A `map` that is not a `CelMap`, as an application would define one:
    /// reachable only through `Val`'s trait accessors. It counts how often its
    /// values are read.
    #[derive(Clone, Debug)]
    pub(super) struct OtherMap(
        Vec<(CelString<'static>, CelString<'static>)>,
        pub(super) Arc<std::sync::atomic::AtomicUsize>,
    );

    impl OtherMap {
        /// A map of `k` to 1000 bytes.
        pub(super) fn new() -> Self {
            let entry = (CelString::from("k"), CelString::from("x".repeat(1000)));
            OtherMap(vec![entry], Arc::default())
        }
    }

    struct OtherMapKeys<'b>(std::slice::Iter<'b, (CelString<'static>, CelString<'static>)>);

    impl<'b, 'v> crate::common::traits::Iterator<'b, 'v> for OtherMapKeys<'b> {
        fn next(&mut self) -> Option<&'b (dyn Val + 'v)> {
            self.0.next().map(|(key, _)| key as &dyn Val)
        }
    }

    impl crate::common::traits::Iterable for OtherMap {
        fn iter<'b, 'v>(&'b self) -> Box<dyn crate::common::traits::Iterator<'b, 'v> + 'b>
        where
            Self: 'v,
        {
            Box::new(OtherMapKeys(self.0.iter()))
        }
    }

    impl crate::common::traits::Indexer for OtherMap {
        fn get<'b, 'v>(
            &'b self,
            idx: &dyn Val,
        ) -> Result<crate::common::value::CowVal<'b, 'v>, ExecutionError>
        where
            Self: 'v,
        {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0
                .iter()
                .find(|(key, _)| key.equals(idx))
                .map(|(_, value)| crate::common::value::CowVal::Borrowed(value as &dyn Val))
                .ok_or_else(|| ExecutionError::NoSuchKey(Arc::new("key".to_owned())))
        }

        fn steal<'v>(self: Box<Self>, idx: &dyn Val) -> Result<Box<dyn Val + 'v>, ExecutionError>
        where
            Self: 'v,
        {
            self.get(idx).map(|value| value.into_owned())
        }
    }

    impl Val for OtherMap {
        fn get_type(&self) -> &crate::common::types::Type {
            &crate::common::types::MAP_TYPE
        }

        fn cel_type() -> &'static crate::common::types::Type {
            &crate::common::types::MAP_TYPE
        }

        fn as_iterable<'b, 'v>(&'b self) -> Option<&'b (dyn crate::common::traits::Iterable + 'v)>
        where
            Self: 'v,
        {
            Some(self)
        }

        fn as_indexer<'b, 'v>(&'b self) -> Option<&'b (dyn crate::common::traits::Indexer + 'v)>
        where
            Self: 'v,
        {
            Some(self)
        }

        fn clone_as_boxed<'v>(&self) -> Box<dyn Val + 'v>
        where
            Self: 'v,
        {
            Box::new(self.clone())
        }
    }

    mod allocation {
        //! Allocation accounting through evaluator entry points.

        use super::{run, run_optional, OtherMap, Unfolding};
        use crate::common::types::{CelMap, CelMapKey, CelOptional, CelString, CelStruct};
        use crate::common::value::Val;
        use crate::runtime::allocation::{LIST_SLOT, MAP_BUCKET, STRUCT_FIELD};
        use crate::{
            Context, Env, ExecutionError, FunctionContext, Program, ResolveResult, RuntimeOptions,
            Value,
        };
        use std::sync::atomic::Ordering;
        use std::sync::Arc;

        fn allocating(max_allocated_bytes: u64) -> Context<'static, 'static> {
            let mut env = Env::stdlib();
            env.add_extension(crate::extensions::strings).unwrap();
            env.set_options(
                RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
            );
            Context::with_env(Arc::new(env))
        }

        /// A context as [`allocating`]'s, where `s` is a string of 1000 bytes, and
        /// where expressions can make a `test.Box`, whose `s` is a string.
        fn allocating_fixture(max_allocated_bytes: u64) -> Context<'static, 'static> {
            let mut env = Env::stdlib();
            env.add_type(
                crate::StructDef::new("test.Box".to_owned())
                    .add_field("s".to_owned(), crate::common::types::STRING_TYPE),
            )
            .unwrap();
            env.set_options(
                RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
            );
            let mut ctx = Context::with_env(Arc::new(env));
            ctx.add_variable("s", "x".repeat(1000)).unwrap();
            ctx
        }

        fn allocation_exceeded(limit: u64) -> ResolveResult {
            Err(ExecutionError::AllocationBudgetExceeded { limit })
        }

        /// A string that doubles on each of `n` maps: 15 * 2^n bytes.
        fn doubling(n: usize) -> String {
            format!("['abcdefghijklmno']{}", ".map(s, s + s)".repeat(n))
        }

        /// A string 20 times longer on each of `n` replaces: 20^n bytes.
        fn replacing(n: usize) -> String {
            format!("'a'{}", ".replace('a', 'aaaaaaaaaaaaaaaaaaaa')".repeat(n))
        }

        #[test]
        fn allocation_budget_off_by_default() {
            let ctx = Context::default();
            assert_eq!(ctx.env().options().max_allocated_bytes(), 0);
            assert!(run(&ctx, &doubling(10)).is_ok());
        }

        #[test]
        fn allocation_budget_stops_doubling_strings() {
            let ctx = allocating(1 << 20);
            assert!(run(&ctx, &doubling(4)).is_ok());
            assert_eq!(run(&ctx, &doubling(40)), allocation_exceeded(1 << 20));
        }

        #[test]
        fn allocation_budget_fails_a_call_whose_result_wont_fit_before_it_runs() {
            use crate::common::decls::Signature;
            use crate::common::types::{INT_TYPE, STRING_TYPE};
            use crate::common::value::CowVal;
            use std::sync::atomic::AtomicUsize;

            static CALLS: AtomicUsize = AtomicUsize::new(0);
            fn hundred<'b, 'v>(_: Vec<CowVal<'b, 'v>>) -> Result<CowVal<'b, 'v>, ExecutionError> {
                CALLS.fetch_add(1, Ordering::Relaxed);
                Ok(CowVal::owned(CelString::from("x".repeat(100))))
            }
            let allocating = |max_allocated_bytes| {
                let mut env = Env::stdlib();
                let signature = Signature::new(vec![INT_TYPE]).returns(STRING_TYPE);
                env.add_overload("hundred", "hundred_int", signature, hundred)
                    .unwrap();
                env.set_result_size("hundred", "hundred_int", |_| Some(100));
                env.set_options(
                    RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
                );
                Context::with_env(Arc::new(env))
            };

            assert_eq!(run(&allocating(99), "hundred(1)"), allocation_exceeded(99));
            assert_eq!(CALLS.load(Ordering::Relaxed), 0);
            // The result is charged once returned, then copied to be returned.
            assert!(run(&allocating(200), "hundred(1)").is_ok());
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        }

        #[test]
        fn allocation_budget_stops_chained_replaces() {
            let ctx = allocating(1 << 20);
            assert!(run(&ctx, &replacing(3)).is_ok());
            // The fifth replace's result, 3.2 MB, doesn't fit, where the eighth's
            // would be 25.6 GB. That `replace` fails before it builds a result
            // that doesn't fit is up to its predicted size, tested with the
            // extension, and to the check made of it, tested above.
            assert_eq!(run(&ctx, &replacing(8)), allocation_exceeded(1 << 20));
        }

        #[test]
        fn allocation_budget_counts_a_value_a_borrowed_map_makes_as_it_is_looked_up() {
            let run = |max_allocated_bytes, src: &str| {
                let mut env = Env::stdlib().with_optional_support(true);
                env.add_extension(crate::extensions::two_var_comprehensions)
                    .unwrap();
                env.set_options(
                    RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
                );
                let env = Arc::new(env);
                let program = env.compile(src).unwrap();
                let mut ctx = Context::with_env(env);
                ctx.add_variable_as_val("m", Box::new(Unfolding::new(0, 1, 1000)));
                program.execute(&ctx)
            };
            // `m` makes the 1000 bytes at `0` as it's looked up, and the
            // comprehension copies the key as well.
            for (src, size, result) in [
                ("size(m['0'])", 1000, Value::from(1000)),
                ("size(m[?'0'].value())", 1000, Value::from(1000)),
                ("has(m.field)", 1000, Value::from(true)),
                ("m.all(k, v, size(v) == 1000)", 1001, Value::from(true)),
            ] {
                assert_eq!(run(size, src), Ok(result), "{src}");
                assert_eq!(run(size - 1, src), allocation_exceeded(size - 1), "{src}");
            }
        }

        #[test]
        fn allocation_budget_counts_what_structs_hold() {
            let mut held = CelStruct::new("test.Box".to_owned());
            held.add_field_value(
                "s".to_owned(),
                crate::common::value::CowVal::owned(CelString::from("x".repeat(1000))),
            );
            let src = "[b, b, b, b].size()";
            let mut ctx = allocating(1 << 20);
            ctx.add_variable("b", Value::Struct(Arc::new(held.clone())))
                .unwrap();
            assert_eq!(run(&ctx, src), Ok(4.into()));
            let mut ctx = allocating(3000);
            ctx.add_variable("b", Value::Struct(Arc::new(held)))
                .unwrap();
            assert_eq!(run(&ctx, src), allocation_exceeded(3000));
        }

        #[test]
        fn allocation_budget_counts_the_fields_a_struct_literal_copies() {
            let src = "[test.Box{s: s}, test.Box{s: s}, test.Box{s: s}].size()";
            assert_eq!(run(&allocating_fixture(1 << 20), src), Ok(3.into()));
            assert_eq!(
                run(&allocating_fixture(2500), src),
                allocation_exceeded(2500)
            );
        }

        /// What `test.Box{s: s + s}` counts: `s + s`, charged as it's made, then
        /// moved into the struct, which adds its field and its type's name.
        fn box_of_s_twice() -> u64 {
            let field = STRUCT_FIELD + size_of::<CelString>() as u64 + "s".len() as u64;
            2000 + field + "test.Box".len() as u64
        }

        #[test]
        fn allocation_budget_charges_a_struct_literal_for_what_it_holds_once() {
            // Testing for the field copies nothing.
            let src = "has(test.Box{s: s + s}.s)";
            let size = box_of_s_twice();
            assert_eq!(run(&allocating_fixture(size), src), Ok(true.into()));
            assert_eq!(
                run(&allocating_fixture(size - 1), src),
                allocation_exceeded(size - 1)
            );
        }

        #[test]
        fn allocation_budget_counts_a_field_copied_out_of_a_struct() {
            // The struct shares its fields: selecting one copies it, even out of a
            // struct no longer needed.
            let size = box_of_s_twice() + 2000;
            for src in [
                "size(test.Box{s: s + s}.s)",
                "size(test.Box{s: s + s}.?s.value())",
            ] {
                let run = run_optional;
                assert_eq!(
                    run(&allocating_fixture(size), src),
                    Ok(2000.into()),
                    "{src}"
                );
                assert_eq!(
                    run(&allocating_fixture(size - 1), src),
                    allocation_exceeded(size - 1),
                    "{src}"
                );
            }
        }

        #[test]
        fn allocation_budget_counts_fields_selected_on_an_optional() {
            // Each `o.f` copies `s` into an optional, as `o.?f` does.
            let src = "[optional.of({'f': s})].map(o, [o.f, o.f, o.f].size())[0]";
            assert_eq!(run(&allocating_fixture(1 << 20), src), Ok(3.into()));
            assert_eq!(
                run(&allocating_fixture(4500), src),
                allocation_exceeded(4500)
            );
        }

        #[test]
        fn allocation_budget_leaves_out_a_field_moved_into_an_optional() {
            // `.?f` takes `s + s` out of the map just made, rather than copying it.
            let src = "[{'f': s + s}.?f].size()";
            let entry = MAP_BUCKET + size_of::<CelString>() as u64 + "f".len() as u64;
            let element = LIST_SLOT + size_of::<CelOptional>() as u64;
            let size = 2000 + entry + element;
            assert_eq!(run_optional(&allocating_fixture(size), src), Ok(1.into()));
            assert_eq!(
                run_optional(&allocating_fixture(size - 1), src),
                allocation_exceeded(size - 1)
            );
        }

        #[test]
        fn allocation_budget_counts_a_key_copied_for_an_absent_entry() {
            // `s` is copied to be a key before its entry turns out to be absent.
            let src = "[{?s: optional.none()}, {?s: optional.none()}].size()";
            assert_eq!(
                run_optional(&allocating_fixture(1 << 20), src),
                Ok(2.into())
            );
            assert_eq!(
                run_optional(&allocating_fixture(1500), src),
                allocation_exceeded(1500)
            );
        }

        /// Runs `test` on the value `src` evaluates to, as it is before an
        /// evaluation returns it, within an allocation budget, where `l` is a list
        /// of 100 ints and `m` a map of 100 entries.
        fn evaluate_in_place(src: &str, test: impl FnOnce(&dyn Val)) {
            use crate::common::value::CowVal;
            let mut env = Env::stdlib().with_optional_support(true);
            env.add_extension(crate::extensions::two_var_comprehensions)
                .unwrap();
            env.set_options(RuntimeOptions::default().with_max_allocated_bytes(1 << 30));
            let program = env.compile(src).expect("must parse");
            let mut ctx = Context::with_env(Arc::new(env));
            ctx.add_variable("l", (0..100).collect::<Vec<i64>>())
                .unwrap();
            let entries = (0..100)
                .map(|i| (i, i))
                .collect::<std::collections::HashMap<i64, i64>>();
            ctx.add_variable("m", entries).unwrap();
            let framed = ctx.new_frame_scope();
            let value: CowVal = Value::resolve_val(program.expression(), &framed).unwrap();
            test(value.as_ref());
        }

        fn list_capacity(src: &str) -> usize {
            let mut capacity = 0;
            evaluate_in_place(src, |value| {
                capacity = value
                    .downcast_ref::<crate::common::types::CelList>()
                    .unwrap()
                    .capacity_for_test();
            });
            capacity
        }

        fn map_capacity(src: &str) -> usize {
            let mut capacity = 0;
            evaluate_in_place(src, |value| {
                capacity = value.downcast_ref::<CelMap>().unwrap().inner().capacity();
            });
            capacity
        }

        #[test]
        fn a_filtered_list_holds_no_room_for_what_it_left_out() {
            assert!(list_capacity("l.filter(x, x == 0)") < 100);
            assert_eq!(list_capacity("l.filter(x, false)"), 0);
            assert!(list_capacity("l.map(x, x)") >= 100);
        }

        #[test]
        fn a_filtered_map_holds_no_room_for_what_it_left_out() {
            assert_eq!(map_capacity("m.transformMap(k, v, false, v)"), 0);
            assert!(map_capacity("m.transformMap(k, v, v)") >= 100);
        }

        #[test]
        fn a_literal_holds_no_room_for_its_absent_optional_entries() {
            let absent = "?optional.none(), ".repeat(20);
            assert_eq!(list_capacity(&format!("[{absent} 1]")), 1);
            let absent = (0..20)
                .map(|i| format!("?{i}: optional.none(), "))
                .collect::<String>();
            assert!(map_capacity(&format!("{{{absent} 20: 1}}")) < 20);
        }

        #[test]
        fn allocation_budget_charges_once_a_value_functions_move_through() {
            // `'a' + 'b'` is charged as it's made: passed through `dyn`, put in an
            // optional and taken out again, it isn't copied.
            for src in [
                "size(dyn('a' + 'b'))",
                "size(dyn(dyn(dyn('a' + 'b'))))",
                "size(optional.of('a' + 'b').value())",
                "size(optional.of('a' + 'b').orValue(''))",
                "size(optional.none().or(optional.of('a' + 'b')).value())",
                "size(string('a' + 'b'))",
                "size(bytes(b'a' + b'b'))",
            ] {
                assert_eq!(run(&allocating(2), src), Ok(2.into()), "{src}");
            }
        }

        #[test]
        fn allocation_budget_counts_what_functions_copy_of_their_arguments() {
            // `optional.of` copies `s`, which it borrows.
            let src = "size(optional.of(s).value())";
            assert_eq!(run(&allocating_fixture(1000), src), Ok(1000.into()));
            assert_eq!(run(&allocating_fixture(999), src), allocation_exceeded(999));
        }

        /// A context within `max_allocated_bytes` with overloads, as an
        /// application would declare them: `fresh(s)`, which frees `s` and makes a
        /// string as large, `shared()`, an optional of 1000 bytes it shares, and
        /// `shared_map()`, an optional of `{'f': <1000 bytes>}` it shares.
        fn allocating_calls(max_allocated_bytes: u64) -> Context<'static, 'static> {
            use crate::common::decls::Signature;
            use crate::common::types::{CelOptional, DYN_TYPE, STRING_TYPE};
            use crate::common::value::CowVal;

            fn fresh<'b, 'v>(args: Vec<CowVal<'b, 'v>>) -> Result<CowVal<'b, 'v>, ExecutionError> {
                let len = args[0].downcast_ref::<CelString>().unwrap().len();
                drop(args);
                Ok(CowVal::owned(CelString::from("y".repeat(len))))
            }
            fn shared<'b, 'v>(_: Vec<CowVal<'b, 'v>>) -> Result<CowVal<'b, 'v>, ExecutionError> {
                let value: Arc<dyn Val + 'v> = Arc::new(CelString::from("x".repeat(1000)));
                Ok(CowVal::owned(CelOptional::from(Some(value))))
            }
            fn shared_map<'b, 'v>(
                _: Vec<CowVal<'b, 'v>>,
            ) -> Result<CowVal<'b, 'v>, ExecutionError> {
                let value: Box<dyn Val> = Box::new(CelString::from("x".repeat(1000)));
                let map = std::collections::HashMap::from([(CelMapKey::from("f"), value)]);
                let map: Arc<dyn Val + 'v> = Arc::new(CelMap::from(map));
                Ok(CowVal::owned(CelOptional::from(Some(map))))
            }
            let mut env = Env::stdlib().with_optional_support(true);
            let signature = Signature::new(vec![STRING_TYPE]).returns(STRING_TYPE);
            env.add_overload("fresh", "fresh_string", signature, fresh)
                .unwrap();
            let signature = Signature::new(vec![]).returns(DYN_TYPE);
            env.add_overload("shared", "shared", signature, shared)
                .unwrap();
            let signature = Signature::new(vec![]).returns(DYN_TYPE);
            env.add_overload("shared_map", "shared_map", signature, shared_map)
                .unwrap();
            env.set_options(
                RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
            );
            Context::with_env(Arc::new(env))
        }

        #[test]
        fn allocation_budget_counts_what_a_function_makes_in_place_of_its_argument() {
            // `fresh` frees `'a' + 'b'` before it makes a string as large, which
            // the allocator can then put where `'a' + 'b'` was.
            let src = "size(fresh('a' + 'b'))";
            assert_eq!(run(&allocating_calls(4), src), Ok(2.into()));
            assert_eq!(run(&allocating_calls(3), src), allocation_exceeded(3));
        }

        #[test]
        fn allocation_budget_counts_a_value_copied_out_of_an_optional_sharing_it() {
            let src = "size(shared().value())";
            assert_eq!(run(&allocating_calls(2000), src), Ok(1000.into()));
            assert_eq!(run(&allocating_calls(1999), src), allocation_exceeded(1999));
            // Though `'a' + 'b'`, which `orValue` could have returned, is moved.
            let src = "size(shared().orValue('a' + 'b'))";
            assert_eq!(run(&allocating_calls(2002), src), Ok(1000.into()));
            assert_eq!(run(&allocating_calls(2001), src), allocation_exceeded(2001));
        }

        #[test]
        fn allocation_budget_charges_once_an_optional_sharing_its_value_passed_through() {
            // Only taking the value out copies it.
            for src in [
                "dyn(shared()).hasValue()",
                "shared().or(optional.none()).hasValue()",
                "optional.none().or(shared()).hasValue()",
            ] {
                assert_eq!(run(&allocating_calls(1000), src), Ok(true.into()), "{src}");
            }
        }

        #[test]
        fn allocation_budget_counts_a_value_unwrapped_from_an_optional_sharing_it() {
            // Each takes the 1000 bytes `shared()` holds, or the map of them
            // `shared_map()` holds, out of the optional: a copy.
            for src in [
                "[?shared()].size()",
                "{?'a': shared()}.size()",
                "shared_map().f.value().size()",
                "shared_map()['f'].value().size()",
                "shared_map().?f.value().size()",
                "has(shared_map().f)",
            ] {
                assert!(
                    run_optional(&allocating_calls(1 << 20), src).is_ok(),
                    "{src}"
                );
                assert_eq!(
                    run_optional(&allocating_calls(1500), src),
                    allocation_exceeded(1500),
                    "{src}"
                );
            }
        }

        #[test]
        fn allocation_budget_counts_the_values_copied_from_any_map() {
            // `transformMapEntry` copies the entry of the map `m`: its key, and its
            // 1000-byte value, read once, so that the value charged is the value
            // copied.
            let src = "[1].transformMapEntry(i, v, m).size()";
            let env = |max_allocated_bytes| {
                let mut env = Env::stdlib();
                env.add_extension(crate::extensions::two_var_comprehensions)
                    .unwrap();
                env.set_options(
                    RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
                );
                Arc::new(env)
            };
            let run = |max_allocated_bytes| {
                let env = env(max_allocated_bytes);
                let program = env.compile(src).unwrap();
                let mut ctx = Context::with_env(env);
                let map = OtherMap::new();
                let reads = map.1.clone();
                ctx.add_variable_as_val("m", Box::new(map));
                (program.execute(&ctx), reads.load(Ordering::Relaxed))
            };
            assert_eq!(run(1 << 20), (Ok(1.into()), 1));
            assert_eq!(run(900), (allocation_exceeded(900), 1));
        }

        #[test]
        fn allocation_budget_counts_a_value_copied_out_of_any_map() {
            use crate::common::decls::Signature;
            use crate::common::types::DYN_TYPE;
            use crate::common::value::CowVal;

            fn other<'b, 'v>(_: Vec<CowVal<'b, 'v>>) -> Result<CowVal<'b, 'v>, ExecutionError> {
                Ok(CowVal::owned(OtherMap::new()))
            }
            let allocating = |max_allocated_bytes| {
                let mut env = Env::stdlib();
                let signature = Signature::new(vec![]).returns(DYN_TYPE);
                env.add_overload("other", "other", signature, other)
                    .unwrap();
                env.set_options(
                    RuntimeOptions::default().with_max_allocated_bytes(max_allocated_bytes),
                );
                Context::with_env(Arc::new(env))
            };
            // The map counts its entry, and the value is copied out of it.
            let entry = MAP_BUCKET + size_of::<CelString>() as u64 + 1000 + "k".len() as u64;
            let size = entry + 1000;
            for src in ["size(other().k)", "size(other()['k'])"] {
                assert_eq!(run(&allocating(size), src), Ok(1000.into()), "{src}");
                assert_eq!(
                    run(&allocating(size - 1), src),
                    allocation_exceeded(size - 1),
                    "{src}"
                );
            }
        }

        /// A `list`, as an application could define one, that doesn't hold the
        /// same each time it's iterated: a 1-byte string the first time, and a
        /// 1000-byte one after.
        #[derive(Clone, Debug)]
        struct Flipping {
            small: Vec<CelString<'static>>,
            big: Vec<CelString<'static>>,
            iterations: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl Flipping {
            fn new() -> Self {
                Flipping {
                    small: vec![CelString::from("x")],
                    big: vec![CelString::from("x".repeat(1000))],
                    iterations: Arc::default(),
                }
            }
        }

        struct FlippingItems<'b>(std::slice::Iter<'b, CelString<'static>>);

        impl<'b, 'v> crate::common::traits::Iterator<'b, 'v> for FlippingItems<'b> {
            fn next(&mut self) -> Option<&'b (dyn Val + 'v)> {
                self.0.next().map(|item| item as &dyn Val)
            }
        }

        impl crate::common::traits::Iterable for Flipping {
            fn iter<'b, 'v>(&'b self) -> Box<dyn crate::common::traits::Iterator<'b, 'v> + 'b>
            where
                Self: 'v,
            {
                let items = match self.iterations.fetch_add(1, Ordering::Relaxed) {
                    0 => &self.small,
                    _ => &self.big,
                };
                Box::new(FlippingItems(items.iter()))
            }
        }

        impl Val for Flipping {
            fn get_type(&self) -> &crate::common::types::Type {
                &crate::common::types::LIST_TYPE
            }

            fn cel_type() -> &'static crate::common::types::Type {
                &crate::common::types::LIST_TYPE
            }

            fn as_iterable<'b, 'v>(
                &'b self,
            ) -> Option<&'b (dyn crate::common::traits::Iterable + 'v)>
            where
                Self: 'v,
            {
                Some(self)
            }

            fn clone_as_boxed<'v>(&self) -> Box<dyn Val + 'v>
            where
                Self: 'v,
            {
                Box::new(self.clone())
            }
        }

        #[test]
        fn allocation_budget_counts_what_a_list_adds_as_it_is_copied() {
            // `+` is charged for the 1-byte string, and copies the 1000-byte one.
            let src = "([] + l).size()";
            let run = |max_allocated_bytes| {
                let mut ctx = allocating(max_allocated_bytes);
                ctx.add_variable_as_val("l", Box::new(Flipping::new()));
                run(&ctx, src)
            };
            assert_eq!(run(1 << 20), Ok(1.into()));
            assert_eq!(run(500), allocation_exceeded(500));
        }

        #[test]
        fn allocation_budget_counts_the_list_resolve_all_returns() {
            let exprs = vec![Program::compile("1").unwrap().expression().clone(); 10];
            let slots = 10 * size_of::<Value>() as u64;
            assert!(allocating(slots).resolve_all(&exprs).is_ok());
            assert_eq!(
                allocating(slots - 1).resolve_all(&exprs),
                allocation_exceeded(slots - 1)
            );
        }

        #[test]
        fn allocation_budget_counts_the_copies_of_a_variable() {
            // Each element is a copy of `s`, and a pointer to it: the list is
            // built, then copied to be returned.
            let src = "[s, s]";
            let size = 2 * 2 * (LIST_SLOT + size_of::<CelString>() as u64 + 1000);
            let mut ctx = allocating(size);
            ctx.add_variable("s", "x".repeat(1000)).unwrap();
            assert!(run(&ctx, src).is_ok());
            let mut ctx = allocating(size - 1);
            ctx.add_variable("s", "x".repeat(1000)).unwrap();
            assert_eq!(run(&ctx, src), allocation_exceeded(size - 1));
        }

        #[test]
        fn allocation_budget_leaves_out_the_values_provided() {
            let mut ctx = allocating(1);
            ctx.add_variable("s", "x".repeat(1000)).unwrap();
            assert_eq!(
                run(&ctx, "size(s) == 1000 && s.startsWith('x')"),
                Ok(true.into())
            );
        }

        #[test]
        fn allocation_budget_is_per_evaluation() {
            let size = 2 * 2 * (LIST_SLOT + size_of::<CelString>() as u64 + 1000);
            let mut ctx = allocating(size);
            ctx.add_variable("s", "x".repeat(1000)).unwrap();
            let program = Program::compile("[s, s]").unwrap();
            assert!(program.execute(&ctx).is_ok());
            assert!(program.execute(&ctx).is_ok());
        }

        #[test]
        fn allocation_budget_exceeded_is_not_absorbed() {
            let ctx = allocating(1 << 20);
            let big = doubling(40);
            for src in [
                format!("size({big}[0]) > 0 || true"),
                format!("size({big}[0]) > 0 && false"),
                format!("[1, 2].exists(x, size({big}[0]) > x)"),
            ] {
                assert_eq!(run(&ctx, &src), allocation_exceeded(1 << 20), "{src}");
            }
        }

        #[test]
        fn allocation_budget_counts_what_functions_return() {
            fn big(ftx: &FunctionContext) -> ResolveResult {
                let _ = ftx;
                Ok(Value::String(Arc::new("x".repeat(1000))))
            }
            let mut env = Env::stdlib();
            env.add_overload("huge", "huge", vec![], |_| {
                Ok(crate::common::value::CowVal::owned(CelString::from(
                    "x".repeat(1000),
                )))
            })
            .unwrap();
            env.set_options(RuntimeOptions::default().with_max_allocated_bytes(999));
            let mut ctx = Context::with_env(Arc::new(env));
            ctx.add_function("big", big).unwrap();
            assert_eq!(run(&ctx, "huge()"), allocation_exceeded(999));
            assert_eq!(run(&ctx, "big()"), allocation_exceeded(999));
        }
    }
}
