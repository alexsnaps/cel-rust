//! Evaluator operations that charge a frame when they copy or create values.

use super::{
    allocated_size, holds_data, list_element_overhead, map_entry_overhead, LIST_SLOT, MAP_BUCKET,
};
use crate::common::decls::{OverloadDecl, PassThrough};
use crate::common::traits::Indexer;
use crate::common::types::optional::{self, Unwrapped};
use crate::common::types::{CelMapKey, CelOptional, Kind, MutableList, MutableMap};
use crate::common::value::{BuiltinRef, CowVal, Val};
use crate::runtime::Frame;
use crate::ExecutionError;
use std::collections::BTreeMap;

impl Frame<'_> {
    /// Sizes a value up to the current budget, stopping once it exceeds it.
    fn size_of(&self, value: &dyn Val) -> u64 {
        self.allocation.additional_size(value, 0)
    }

    /// Charges the portion of a value that has not already been counted.
    fn charge_value_beyond(&self, value: &dyn Val, charged: u64) -> Result<(), ExecutionError> {
        self.charge(self.allocation.additional_size(value, charged))
    }
}

/// Calls `overload`, the one `args` resolve to, within the allocation budget
/// of the evaluation, if enabled: checked before the call when the
/// overload can tell the size of its result from `args`, and charged with the
/// result once it is returned.
#[inline]
pub(crate) fn call_overload<'e, 'v>(
    budget: Option<&Frame<'_>>,
    overload: &OverloadDecl,
    args: Vec<CowVal<'e, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    match budget {
        None => overload.op().call(args),
        Some(budget) => call_charged_overload(budget, overload, args),
    }
}

/// [`call_overload`], within `budget`.
#[inline(never)]
fn call_charged_overload<'e, 'v>(
    budget: &Frame<'_>,
    overload: &OverloadDecl,
    args: Vec<CowVal<'e, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    // A result the overload tells the size of is charged before it's built,
    // so that calls running at once can't each find room for theirs in the
    // same bytes, and what it holds beyond that once it's returned.
    let predicted = overload.result_size().and_then(|size| size(&args));
    if let Some(predicted) = predicted {
        budget.charge(predicted)?;
    }
    // An owned result of an overload passing an argument through is one it
    // was given, moved through, and charged when it was created, unless it
    // had to copy it.
    let moved_through = moves_through(overload.passes_through(), &args);
    let result = overload.op().call(args)?;
    if !moved_through {
        charge_new_beyond(budget, &result, predicted.unwrap_or(0))?;
    }
    Ok(result)
}

/// Whether an owned result of an overload passing `passes` of `args` through
/// is one of them, moved through: some are owned, moved into the call, and
/// none had to be copied to be returned.
fn moves_through(passes: PassThrough, args: &[CowVal<'_, '_>]) -> bool {
    let owned = |arg: &CowVal<'_, '_>| matches!(arg, CowVal::Owned(_));
    match passes {
        PassThrough::Nothing => false,
        PassThrough::Argument => args.iter().any(owned),
        // The value of a receiver sharing it is copied out of it.
        PassThrough::ReceiverValue => {
            let shares = |receiver: &CowVal<'_, '_>| {
                owned(receiver)
                    && receiver
                        .downcast_ref::<CelOptional>()
                        .is_some_and(CelOptional::shares_value)
            };
            args.iter().any(owned) && !args.first().is_some_and(shares)
        }
    }
}

// The helpers below cost a branch when there's no budget, the default: what
// charging takes is kept out of line, out of the interpreter's hot paths.

/// Reads an element and charges any owned value the indexer materializes.
#[inline]
pub(crate) fn lookup<'b, 'v>(
    indexer: &'b (dyn Indexer + 'v),
    key: &dyn Val,
    budget: Option<&Frame<'_>>,
) -> Result<CowVal<'b, 'v>, ExecutionError> {
    charge_created(budget, indexer.get(key)?)
}

/// [`optional::unwrap_optional`], charging `budget`, if any, with the copy that taking
/// the value out of an owned optional sharing it makes, before it's made. Such
/// an optional comes from the application, as a function's result or a
/// resolver's value, which isn't charged.
#[inline]
pub(crate) fn unwrap_optional<'b, 'v>(
    value: CowVal<'b, 'v>,
    budget: Option<&Frame<'_>>,
) -> Result<Unwrapped<'b, 'v>, ExecutionError> {
    if let (Some(budget), CowVal::Owned(owned)) = (budget, &value) {
        charge_shared_value(budget, owned.as_ref())?;
    }
    Ok(optional::unwrap_optional(value))
}

/// Charges `budget` with a copy of the value `value` holds, if it's an
/// optional sharing it.
#[inline(never)]
fn charge_shared_value(budget: &Frame<'_>, value: &dyn Val) -> Result<(), ExecutionError> {
    let shared = value
        .downcast_ref::<CelOptional>()
        .filter(|optional| optional.shares_value())
        .and_then(CelOptional::inner);
    match shared {
        Some(shared) => charge_value(budget, shared),
        None => Ok(()),
    }
}

#[inline]
pub(crate) fn list_capacity(budget: Option<&Frame<'_>>, count: usize) -> usize {
    room(budget, count, LIST_SLOT)
}

#[inline]
pub(crate) fn map_capacity(budget: Option<&Frame<'_>>, count: usize) -> usize {
    room(budget, count, MAP_BUCKET)
}

/// The room to make up front for `count` values of `each` bytes: as much as
/// `budget`, if any, has left.
#[inline]
fn room(budget: Option<&Frame<'_>>, count: usize, each: u64) -> usize {
    match budget {
        Some(frame) => frame.allocation.room_for(count, each),
        None => count,
    }
}

/// Charges an owned result produced by a function or indexer.
#[inline]
pub(crate) fn charge_created<'e, 'v>(
    budget: Option<&Frame<'_>>,
    value: CowVal<'e, 'v>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    if let (Some(budget), CowVal::Owned(created)) = (budget, &value) {
        charge_value(budget, created.as_ref())?;
    }
    Ok(value)
}

/// Adds two operands, reserving space before calling the adder.
#[inline]
pub(crate) fn add<'e, 'v>(
    budget: Option<&Frame<'_>>,
    lhs: &(dyn Val + 'v),
    rhs: &(dyn Val + 'v),
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    let charged = match budget {
        Some(budget) => charge_sum(budget, lhs, rhs)?,
        None => 0,
    };
    let sum = CowVal::Owned(
        lhs.as_adder()
            .ok_or_else(|| ExecutionError::unsupported_binary_operator("add", lhs, rhs))?
            .add(rhs)?
            .into_owned(),
    );
    if let Some(budget) = budget {
        reconcile_sum(budget, lhs, rhs, &sum, charged)?;
    }
    Ok(sum)
}

/// Charges `budget` with what `lhs + rhs` makes: a string, bytes or list as
/// large as both. Returns what it charged.
#[inline(never)]
fn charge_sum(budget: &Frame<'_>, lhs: &dyn Val, rhs: &dyn Val) -> Result<u64, ExecutionError> {
    if holds_data(lhs) {
        let sum = budget.size_of(lhs).saturating_add(budget.size_of(rhs));
        budget.charge(sum).map(|()| sum)
    } else {
        Ok(0)
    }
}

/// Charges `budget` with what `sum`, made of `lhs + rhs`, holds beyond the
/// `charged` bytes [`charge_sum`] charged before, if `lhs` or `rhs` is a list
/// of the application's own type: what it held as it was read to be charged
/// may not be what it held as it was read to be copied.
#[inline(never)]
fn reconcile_sum(
    budget: &Frame<'_>,
    lhs: &dyn Val,
    rhs: &dyn Val,
    sum: &CowVal<'_, '_>,
    charged: u64,
) -> Result<(), ExecutionError> {
    let custom = |value: &dyn Val| {
        value.get_type().kind() == Kind::List && matches!(value.as_builtin(), BuiltinRef::Other)
    };
    if custom(lhs) || custom(rhs) {
        charge_new_beyond(budget, sum, charged)
    } else {
        Ok(())
    }
}

/// Charges the portion of an owned result beyond the bytes reserved for it.
fn charge_new_beyond(
    budget: &Frame<'_>,
    value: &CowVal<'_, '_>,
    charged: u64,
) -> Result<(), ExecutionError> {
    match value {
        CowVal::Owned(created) if holds_data(created.as_ref()) => {
            budget.charge_value_beyond(created.as_ref(), charged)
        }
        _ => Ok(()),
    }
}

/// Charges a copy of `value` to `budget`, if any.
#[inline]
pub(crate) fn charge_copy(
    budget: Option<&Frame<'_>>,
    value: &dyn Val,
) -> Result<(), ExecutionError> {
    match budget {
        Some(budget) => charge_value(budget, value),
        None => Ok(()),
    }
}

/// Charges the data held by a newly created or copied value.
#[inline(never)]
fn charge_value(budget: &Frame<'_>, value: &dyn Val) -> Result<(), ExecutionError> {
    if holds_data(value) {
        budget.charge_value_beyond(value, 0)
    } else {
        Ok(())
    }
}

/// Charges `budget` with a copy of `element` put in a list, and the room for
/// it.
#[inline(never)]
fn charge_copied_element(budget: &Frame<'_>, element: &dyn Val) -> Result<(), ExecutionError> {
    budget.charge(list_element_overhead(element).saturating_add(budget.size_of(element)))
}

/// Charges `budget` with an entry copied into a map, and the room for it: a
/// copy of its key, and its value, a copy unless a map of the application's
/// own type made it as it was read, which is just as new.
#[inline(never)]
fn charge_copied_entry(
    budget: &Frame<'_>,
    key: &dyn Val,
    value: &dyn Val,
) -> Result<(), ExecutionError> {
    let copies = budget.size_of(key).saturating_add(budget.size_of(value));
    budget.charge(map_entry_overhead(value).saturating_add(copies))
}

/// Charges `budget` with holding `value` in a list or a map: `overhead`, and
/// a copy of `value` unless it was just created.
#[inline(never)]
fn charge_held(
    budget: &Frame<'_>,
    overhead: u64,
    value: &CowVal<'_, '_>,
) -> Result<(), ExecutionError> {
    let copy = match value {
        CowVal::Borrowed(borrowed) if holds_data(*borrowed) => budget.size_of(*borrowed),
        _ => 0,
    };
    budget.charge(overhead.saturating_add(copy))
}

/// `value`, owned: copied if it is borrowed, the copy charged to `budget`, if
/// any.
#[inline]
pub(crate) fn into_owned<'v>(
    budget: Option<&Frame<'_>>,
    value: CowVal<'_, 'v>,
) -> Result<Box<dyn Val + 'v>, ExecutionError> {
    if let (Some(budget), CowVal::Borrowed(borrowed)) = (budget, &value) {
        charge_value(budget, *borrowed)?;
    }
    Ok(value.into_owned())
}

/// Converts a literal key before the evaluator proceeds to its value.
#[inline]
pub(crate) fn map_key<'v>(
    budget: Option<&Frame<'_>>,
    key: CowVal<'_, 'v>,
) -> Result<CelMapKey<'v>, ExecutionError> {
    if let (Some(budget), CowVal::Borrowed(key)) = (budget, &key) {
        charge_value(budget, *key)?;
    }
    key.try_into()
}

#[inline]
pub(crate) fn list_element<'v>(
    budget: Option<&Frame<'_>>,
    value: CowVal<'_, 'v>,
) -> Result<Box<dyn Val + 'v>, ExecutionError> {
    if let Some(budget) = budget {
        charge_held(budget, list_element_overhead(value.as_ref()), &value)?;
    }
    Ok(value.into_owned())
}

#[inline]
pub(crate) fn map_value<'v>(
    budget: Option<&Frame<'_>>,
    value: CowVal<'_, 'v>,
) -> Result<Box<dyn Val + 'v>, ExecutionError> {
    if let Some(budget) = budget {
        charge_held(budget, map_entry_overhead(value.as_ref()), &value)?;
    }
    Ok(value.into_owned())
}

#[inline]
pub(crate) fn insert_entry<'v>(
    budget: Option<&Frame<'_>>,
    map: &mut MutableMap<'v>,
    key: CowVal<'_, 'v>,
    value: CowVal<'_, 'v>,
) -> Result<(), ExecutionError> {
    if let Some(budget) = budget {
        if let CowVal::Borrowed(key) = &key {
            charge_value(budget, *key)?;
        }
        charge_held(budget, map_entry_overhead(value.as_ref()), &value)?;
    }
    map.insert(key, value)
}

#[inline]
pub(crate) fn extend_list<'v>(
    budget: Option<&Frame<'_>>,
    list: &mut MutableList<'v>,
    items: &(dyn Val + 'v),
) -> Result<(), ExecutionError> {
    match budget {
        Some(budget) => list.extend_inspecting(items, |item| charge_copied_element(budget, item)),
        None => list.extend(items),
    }
}

#[inline]
pub(crate) fn extend_map<'v>(
    budget: Option<&Frame<'_>>,
    map: &mut MutableMap<'v>,
    entries: &(dyn Val + 'v),
) -> Result<(), ExecutionError> {
    match budget {
        Some(budget) => map.extend_inspecting(entries, |key, value| {
            charge_copied_entry(budget, key, value)
        }),
        None => map.extend(entries),
    }
}

#[inline]
pub(crate) fn new_struct<'e, 'v>(
    budget: Option<&Frame<'_>>,
    struct_type: &dyn crate::StructType,
    fields: BTreeMap<String, CowVal<'_, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    match budget {
        None => Ok(CowVal::Owned(struct_type.new_value(fields)?)),
        Some(budget) => new_charged_struct(budget, struct_type, fields),
    }
}

/// The value `struct_type` makes of `fields`, charged to `budget`: the copies
/// of the borrowed fields before they're made, and what else the value holds
/// once it is, the fields just created having been charged then, and moved
/// into it.
///
/// A struct type of the application's own makes values that count as nothing,
/// beyond the copies.
#[inline(never)]
fn new_charged_struct<'e, 'v>(
    budget: &Frame<'_>,
    struct_type: &dyn crate::StructType,
    fields: BTreeMap<String, CowVal<'_, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    let (mut created, mut copied) = (0u64, 0u64);
    for value in fields.values() {
        match value {
            CowVal::Owned(value) => {
                created = created.saturating_add(allocated_size(value.as_ref()))
            }
            CowVal::Borrowed(value) => copied = copied.saturating_add(budget.size_of(*value)),
        }
    }
    budget.charge(copied)?;
    let value = struct_type.new_value(fields)?;
    // What it holds beyond the fields, charged already, has to fit as well.
    let counted = created.saturating_add(copied);
    budget.charge_value_beyond(value.as_ref(), counted)?;
    Ok(CowVal::Owned(value))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_call_charges_the_result_it_tells_the_size_of_before_it_runs() {
        use super::call_overload;
        use crate::common::decls::Signature;
        use crate::common::types::{CelString, STRING_TYPE};
        use crate::common::value::CowVal;
        use crate::runtime::Frame;
        use crate::{Env, ExecutionError, RuntimeOptions};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static RELEASED: AtomicBool = AtomicBool::new(false);
        // The first call runs until it's released, the others return at once.
        fn big<'b, 'v>(_: Vec<CowVal<'b, 'v>>) -> Result<CowVal<'b, 'v>, ExecutionError> {
            if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
                while !RELEASED.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
            }
            Ok(CowVal::owned(CelString::from("x".repeat(600))))
        }
        let mut env = Env::stdlib();
        let signature = Signature::new(vec![]).returns(STRING_TYPE);
        env.add_overload("big", "big", signature, big).unwrap();
        env.set_result_size("big", "big", |_| Some(600));
        let overload = env.resolve_overload("big", false, &[]).unwrap();
        // Shared by evaluations running at once, as nested in a function.
        let options = RuntimeOptions::default().with_max_allocated_bytes(1000);
        let frame = Frame::new(&options, None);
        let call = || call_overload(Some(&frame), overload, vec![]).map(|_| ());

        std::thread::scope(|scope| {
            let first = scope.spawn(call);
            while CALLS.load(Ordering::SeqCst) == 0 {
                std::thread::yield_now();
            }
            // The first call hasn't returned, but its result's bytes are taken.
            let second = call();
            RELEASED.store(true, Ordering::SeqCst);
            let exceeded = Err(ExecutionError::AllocationBudgetExceeded { limit: 1000 });
            assert_eq!(second, exceeded);
            assert_eq!(CALLS.load(Ordering::SeqCst), 1);
            // Which aborts the evaluation, the first call's included.
            assert_eq!(first.join().unwrap(), exceeded);
        });
    }

    #[test]
    fn list_elements_and_map_values_charge_only_for_copies_and_storage() {
        use super::{list_element, map_value};
        use crate::common::types::CelString;
        use crate::common::value::CowVal;
        use crate::runtime::allocation::{list_element_overhead, map_entry_overhead};
        use crate::runtime::Frame;
        use crate::RuntimeOptions;

        let value = CelString::from("text");
        let storage = list_element_overhead(&value) + map_entry_overhead(&value);
        for borrowed in [false, true] {
            let copies = if borrowed { 2 * value.len() as u64 } else { 0 };
            let options = RuntimeOptions::default().with_max_allocated_bytes(storage + copies);
            let frame = Frame::new(&options, None);
            let element = || {
                if borrowed {
                    CowVal::Borrowed(&value)
                } else {
                    CowVal::owned(value.clone())
                }
            };
            list_element(Some(&frame), element()).unwrap();
            map_value(Some(&frame), element()).unwrap();
            assert!(frame.charge(1).is_err());
        }
    }
}
