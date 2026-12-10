//! Allocation accounting for CEL evaluation. The budget tracks bytes and
//! estimates the size of values. The operations below charge the frame when
//! an evaluator operation copies or creates a value.

mod operations;
pub(crate) use operations::{
    add, call_overload, charge_copy, charge_created, extend_list, extend_map, insert_entry,
    into_owned, list_capacity, list_element, lookup, map_capacity, map_key, map_value, new_struct,
    unwrap_optional,
};

use crate::common::types::{CelBytes, CelMap, CelMapKey, CelOptional, CelString, CelStruct, Kind};
use crate::common::value::{CowVal, Val};
use std::cell::OnceCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(super) struct AllocationBudget {
    pub(super) limit: u64,
    remaining: AtomicU64,
}

impl AllocationBudget {
    pub(super) fn new(limit: u64) -> Self {
        Self {
            limit,
            remaining: AtomicU64::new(limit),
        }
    }

    fn remaining(&self) -> u64 {
        self.remaining.load(Ordering::Relaxed)
    }

    /// Estimates the bytes beyond `charged`, stopping once the additional
    /// bytes exceed the remaining budget.
    fn additional_size(&self, value: &dyn Val, charged: u64) -> u64 {
        let limit = self.remaining().saturating_add(charged);
        allocated_size_within(value, limit).saturating_sub(charged)
    }

    /// Reserves the bytes in one atomic update across concurrent evaluations
    /// sharing a frame. A failed charge leaves the balance intact.
    pub(super) fn try_charge(&self, bytes: u64) -> bool {
        if self.limit == 0 {
            return true;
        }
        let mut remaining = self.remaining();
        while let Some(next) = remaining.checked_sub(bytes) {
            match self.remaining.compare_exchange_weak(
                remaining,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(current) => remaining = current,
            }
        }
        false
    }

    /// Caps an initial reservation at the number of elements that could fit.
    fn room_for(&self, count: usize, each: u64) -> usize {
        if self.limit == 0 {
            return count;
        }
        usize::try_from(self.remaining() / each.max(1)).map_or(count, |fits| count.min(fits))
    }
}

/// The slot a `list` holds each of its elements in: a `Box<dyn Val>`.
pub(crate) const LIST_SLOT: u64 = size_of::<Box<dyn Val>>() as u64;

/// The bucket a `map` holds each of its entries in: the key, and a
/// `Box<dyn Val>` to the value.
pub(super) const MAP_BUCKET: u64 = size_of::<(CelMapKey, Box<dyn Val>)>() as u64;

/// What holding `element` in a `list` counts against the allocation budget
/// on top of its own data: the list's slot for it, and the box it's put in.
fn list_element_overhead(element: &dyn Val) -> u64 {
    LIST_SLOT + size_of_val(element) as u64
}

/// What holding `value` in a `map` counts against the allocation budget on
/// top of its own and its key's data: the map's bucket for it, and the box
/// it's put in.
fn map_entry_overhead(value: &dyn Val) -> u64 {
    MAP_BUCKET + size_of_val(value) as u64
}

/// The entry a struct holds each of its fields in: the field's name, and an
/// `Arc<dyn Val>` to its value, whose allocation starts with two counts.
pub(super) const STRUCT_FIELD: u64 =
    (size_of::<(String, Arc<dyn Val>)>() + 2 * size_of::<usize>()) as u64;

/// Whether `value` is of a kind whose data counts against the allocation
/// budget: telling it costs nothing, where [`allocated_size`] walks a list, a
/// map or a struct.
fn holds_data(value: &dyn Val) -> bool {
    matches!(
        value.get_type().kind(),
        Kind::String | Kind::Bytes | Kind::List | Kind::Map | Kind::Struct | Kind::Opaque
    )
}

/// What `value` counts against the allocation budget: see
/// [`RuntimeOptions::with_max_allocated_bytes`](crate::RuntimeOptions::with_max_allocated_bytes).
pub(crate) fn allocated_size(value: &dyn Val) -> u64 {
    allocated_size_within(value, u64::MAX)
}

/// What's left to count of a container being walked: for each of what it
/// holds, what holding it counts, and the value held, if there's one to walk.
type Pending<'b, 'v> = Box<dyn Iterator<Item = (u64, Option<CowVal<'b, 'v>>)> + 'b>;

/// What `value` counts against the allocation budget, if no more than
/// `limit`: otherwise, a size past `limit`, where the walk stops.
///
/// What's left of each container the walk is in is kept on the heap, not the
/// stack, however deep the value. A value a map makes as it's looked up,
/// rather than holds, is walked before anything else is looked up: no more
/// than one is uncounted at a time.
fn allocated_size_within<'v>(value: &(dyn Val + 'v), limit: u64) -> u64 {
    // Declared before what's walked, which borrows what it keeps.
    let made = Made::default();
    let mut kept = &made;
    let mut pending = Vec::new();
    let mut size = enter(value, &mut pending);
    while size <= limit {
        let Some(elements) = pending.last_mut() else {
            break;
        };
        let Some((held, element)) = elements.next() else {
            pending.pop();
            continue;
        };
        size = size.saturating_add(held);
        if size > limit {
            break;
        }
        let element = match element {
            Some(CowVal::Borrowed(element)) => element,
            Some(CowVal::Owned(element)) => {
                let (element, next) = kept.keep(element);
                kept = next;
                element
            }
            None => continue,
        };
        size = size.saturating_add(enter(element, &mut pending));
    }
    size
}

/// The values maps make as they're looked up, kept for the walk that looks
/// them up, which borrows them: a list of cells set once each, so that one
/// can be added while the others are borrowed. What a walk keeps, it has
/// counted, but for the last value, which takes it past its limit.
#[derive(Default)]
struct Made<'v> {
    value: OnceCell<Box<dyn Val + 'v>>,
    next: OnceCell<Box<Made<'v>>>,
}

impl<'v> Made<'v> {
    /// Keeps `value` in this cell, the last, which holds none: `value`, and
    /// the cell to keep the next one in.
    fn keep(&self, value: Box<dyn Val + 'v>) -> (&(dyn Val + 'v), &Made<'v>) {
        let value = self.value.get_or_init(|| value);
        (value.as_ref(), self.next.get_or_init(Box::default))
    }
}

impl Drop for Made<'_> {
    /// Takes the cells apart one at a time, where dropping the list would
    /// recurse.
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(mut made) = next {
            next = made.next.take();
        }
    }
}

/// What `value` counts itself, its containers' elements left `pending`.
fn enter<'b, 'v>(value: &'b (dyn Val + 'v), pending: &mut Vec<Pending<'b, 'v>>) -> u64 {
    if let Some(string) = value.downcast_ref::<CelString>() {
        return string.len() as u64;
    }
    if let Some(bytes) = value.downcast_ref::<CelBytes>() {
        return bytes.len() as u64;
    }
    if let Some(map) = value.downcast_ref::<CelMap>() {
        pending.push(Box::new(map.inner().iter().map(|(key, value)| {
            let held = map_entry_overhead(value.as_ref()).saturating_add(key_size(key));
            (held, Some(CowVal::Borrowed(value.as_ref())))
        })));
        return 0;
    }
    if let Some(optional) = value.downcast_ref::<CelOptional>() {
        let inner = optional
            .inner()
            .map(|inner| (0, Some(CowVal::Borrowed(inner))));
        pending.push(Box::new(inner.into_iter()));
        return 0;
    }
    if let Some(strct) = value.downcast_ref::<CelStruct>() {
        pending.push(Box::new(strct.fields().map(|(name, value)| {
            let held = STRUCT_FIELD + size_of_val(value) as u64 + name.len() as u64;
            (held, Some(CowVal::Borrowed(value)))
        })));
        // Each struct also holds its type's name.
        return strct.name().len() as u64;
    }
    // Any other list, or any other map, read as copying it does: a map's
    // keys iterated, and each one's value looked up.
    let list = match value.get_type().kind() {
        Kind::List => true,
        Kind::Map => false,
        _ => return 0,
    };
    let Some(iterable) = value.as_iterable() else {
        return 0;
    };
    let mut elements = iterable.iter();
    let elements = std::iter::from_fn(move || elements.next());
    if list {
        pending.push(Box::new(elements.map(|element| {
            (
                list_element_overhead(element),
                Some(CowVal::Borrowed(element)),
            )
        })));
    } else {
        let indexer = value.as_indexer();
        pending.push(Box::new(elements.flat_map(move |key| {
            // A value that can't be read, can't be copied either.
            let value = indexer.and_then(|indexer| indexer.get(key).ok());
            let held = value
                .as_ref()
                .map_or(MAP_BUCKET, |value| map_entry_overhead(value.as_ref()));
            [(held, value), (0, Some(CowVal::Borrowed(key)))]
        })));
    }
    0
}

fn key_size(key: &CelMapKey<'_>) -> u64 {
    match key {
        CelMapKey::String(string) => string.len() as u64,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::tests::{OtherMap, Unfolding};

    #[test]
    fn charges_and_capacity_use_the_same_remaining_bytes() {
        let budget = AllocationBudget::new(10);
        assert_eq!(budget.room_for(100, 4), 2);
        assert!(budget.try_charge(6));
        assert!(!budget.try_charge(u64::MAX));
        assert_eq!(budget.room_for(100, 4), 1);
        assert!(budget.try_charge(4));
        assert!(!budget.try_charge(1));
        assert!(budget.try_charge(0));
    }

    #[test]
    fn additional_size_includes_precharged_bytes_in_the_walk_limit() {
        use crate::common::types::{CelInt, CelList};

        let elements = (0..3).map(|_| Box::new(CelInt::from(1)) as Box<dyn Val>);
        let list = CelList::from(elements.collect::<Vec<_>>());
        let slot = LIST_SLOT + size_of::<CelInt>() as u64;
        let budget = AllocationBudget::new(3 * slot);
        assert!(budget.try_charge(2 * slot));
        assert_eq!(budget.additional_size(&list, 2 * slot), slot);
        assert!(budget.try_charge(slot));
        assert_eq!(budget.additional_size(&list, 3 * slot), 0);
    }

    #[test]
    fn allocated_size_walks_a_value_of_any_depth_on_a_small_stack() {
        use crate::common::types::{CelInt, CelList};
        // A list in a list, 10 000 deep, as an application could provide.
        let mut deep: Box<dyn Val> = Box::new(CelString::from("x"));
        for _ in 0..10_000 {
            deep = Box::new(CelList::from(vec![deep]));
        }
        let size = std::thread::scope(|scope| {
            let walk = std::thread::Builder::new().stack_size(64 * 1024);
            let walk = walk.spawn_scoped(scope, || allocated_size(deep.as_ref()));
            walk.unwrap().join().unwrap()
        });
        let lists = 10_000 * LIST_SLOT + 9_999 * size_of::<CelList>() as u64;
        assert_eq!(size, lists + size_of::<CelString>() as u64 + 1);
        // Taken apart a level at a time, where dropping it would recurse.
        while deep.downcast_ref::<CelList>().is_some() {
            deep = deep
                .into_indexer()
                .unwrap()
                .steal(&CelInt::from(0))
                .unwrap();
        }
    }

    #[test]
    fn allocated_size_walks_values_maps_make_to_any_depth_on_a_small_stack() {
        let unfolding = Unfolding::new(10_000, 1, 1);
        let size = std::thread::scope(|scope| {
            let walk = std::thread::Builder::new().stack_size(64 * 1024);
            let walk = walk.spawn_scoped(scope, || allocated_size(&unfolding));
            walk.unwrap().join().unwrap()
        });
        // Each map's entry: the room for it, the box of its value, its key.
        let maps = 10_000 * (MAP_BUCKET + size_of::<Unfolding>() as u64 + 1);
        let bottom = MAP_BUCKET + size_of::<CelString>() as u64 + 1 + "x".len() as u64;
        assert_eq!(size, maps + bottom);
    }

    #[test]
    fn allocated_size_counts_each_value_a_map_makes_before_it_makes_another() {
        // Each of 1000 entries: the room for it, the box of its value, its
        // key, and its value, 1000 bytes made as it's looked up.
        let entry = |key: usize| {
            MAP_BUCKET + size_of::<CelString>() as u64 + key.to_string().len() as u64 + 1000
        };
        let wide = Unfolding::new(0, 1000, 1000);
        assert_eq!(allocated_size(&wide), (0..1000).map(entry).sum::<u64>());
        assert_eq!(wide.lookups.load(Ordering::Relaxed), 1000);
        // Past the limit with the 4th value: the 5th is never made.
        let wide = Unfolding::new(0, 1000, 1000);
        let limit = entry(0) + entry(1) + entry(2) + 500;
        assert!(allocated_size_within(&wide, limit) > limit);
        assert_eq!(wide.lookups.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn allocated_size_within_looks_up_no_further_than_its_limit() {
        let unfolding = Unfolding::new(10_000, 1, 1);
        // Past the limit at the first entry, before its value is walked.
        let limit = MAP_BUCKET;
        assert!(allocated_size_within(&unfolding, limit) > limit);
        assert_eq!(unfolding.lookups.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn allocated_size_within_stops_past_its_limit() {
        use crate::common::types::CelList;
        let strings =
            (0..1000).map(|_| -> Box<dyn Val> { Box::new(CelString::from("x".repeat(100))) });
        let list = CelList::from(strings.collect::<Vec<_>>());
        let size = allocated_size(&list);
        assert_eq!(allocated_size_within(&list, size), size);
        // Stopped at the first string past 1000 bytes.
        let partial = allocated_size_within(&list, 1000);
        assert!(partial > 1000, "{partial}");
        assert!(partial < 1200, "{partial}");
    }

    #[test]
    fn allocated_size_counts_each_element_in_a_box_of_its_own_size() {
        use crate::common::types::{CelInt, CelList};
        use std::collections::HashMap;

        let int = || Box::new(CelInt::from(1)) as Box<dyn Val>;
        let string = || Box::new(CelString::from("ab")) as Box<dyn Val>;
        let list = CelList::from(vec![int(), string(), Box::new(CelList::from(vec![int()]))]);
        let int_element = LIST_SLOT + size_of::<CelInt>() as u64;
        let string_element = LIST_SLOT + size_of::<CelString>() as u64 + 2;
        let list_element = LIST_SLOT + size_of::<CelList>() as u64 + int_element;
        assert_eq!(
            allocated_size(&list),
            int_element + string_element + list_element
        );

        let map = CelMap::from(HashMap::from([
            (CelMapKey::from("k"), int()),
            (CelMapKey::from(2i64), string()),
        ]));
        let int_entry = MAP_BUCKET + 1 + size_of::<CelInt>() as u64;
        let string_entry = MAP_BUCKET + size_of::<CelString>() as u64 + 2;
        assert_eq!(allocated_size(&map), int_entry + string_entry);
    }

    #[test]
    fn allocated_size_counts_the_values_of_any_map() {
        let map = OtherMap::new();
        let entry = MAP_BUCKET + size_of::<CelString>() as u64 + 1000 + "k".len() as u64;
        assert_eq!(allocated_size(&map), entry);
    }

    #[test]
    fn allocation_budget_loses_no_charge_to_concurrent_evaluations() {
        let budget = AllocationBudget::new(1_000_000);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..100_000 {
                        assert!(budget.try_charge(1));
                    }
                });
            }
        });
        assert!(budget.try_charge(200_000));
        assert!(!budget.try_charge(1));
    }
}
