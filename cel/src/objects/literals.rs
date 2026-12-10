//! Evaluation of CEL list, map, and struct literals.
//! Each collection loop is specialized for the unbudgeted path so its
//! elements can be evaluated without a budget check on each iteration.

use super::{BlockFrame, Key, Value};
use crate::common::ast::{EntryExpr, ListExpr, MapExpr, StructExpr};
use crate::common::types::map;
use crate::common::types::optional::Unwrapped;
use crate::common::types::{CelList, CelMap, CelMapKey};
use crate::common::value::{CowVal, Val};
use crate::runtime::{allocation, Frame};
use crate::{Context, ExecutionError};
use std::collections::HashMap;

#[inline]
pub(super) fn list_literal<'e, 'v>(
    expr: &'e ListExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    match ctx.allocation_budget() {
        None => build_list(expr, ctx, frame, None),
        Some(budget) => charged_list_literal(expr, ctx, frame, budget),
    }
}

/// The list `list_expr` makes, each element charged to `budget`, if any: held
/// behind a pointer, and copied unless it was just created.
#[inline(always)]
fn build_list<'e, 'v>(
    list_expr: &'e ListExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
    budget: Option<&Frame<'_>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    // Room for the elements that will be there, as far as the budget goes: an
    // optional one may not, and room left unused would be held, uncharged, as
    // long as the list is. The indices of a hand-built expression can repeat,
    // or be out of range.
    let required = list_expr
        .elements
        .len()
        .saturating_sub(list_expr.optional_indices.len());
    let capacity = allocation::list_capacity(budget, required);
    let mut list: Vec<Box<dyn Val + 'v>> = Vec::with_capacity(capacity);
    for (idx, element) in list_expr.elements.iter().enumerate() {
        let value = Value::resolve_in(element, ctx, frame)?;
        let value = if list_expr.optional_indices.contains(&idx) {
            match allocation::unwrap_optional(value, budget)? {
                Unwrapped::NotOptional(v) | Unwrapped::Some(v) => v,
                Unwrapped::None => continue,
            }
        } else {
            value
        };
        list.push(allocation::list_element(budget, value)?);
    }
    Ok(CowVal::owned(CelList::from(list)))
}

/// [`build_list`], charged to `budget`.
#[inline(never)]
fn charged_list_literal<'e, 'v>(
    list_expr: &'e ListExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
    budget: &Frame<'_>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    build_list(list_expr, ctx, frame, Some(budget))
}

#[inline]
pub(super) fn map_literal<'e, 'v>(
    expr: &'e MapExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    match ctx.allocation_budget() {
        None => build_map(expr, ctx, frame, None),
        Some(budget) => charged_map_literal(expr, ctx, frame, budget),
    }
}

/// The map `map_expr` makes, each entry charged to `budget`, if any: as a
/// list's elements, each key and each value is held behind a pointer, and
/// copied unless it was just created.
#[inline(always)]
fn build_map<'e, 'v>(
    map_expr: &'e MapExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
    budget: Option<&Frame<'_>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    let capacity = allocation::map_capacity(budget, map_expr.entries.len());
    let mut map: HashMap<CelMapKey<'v>, Box<dyn Val + 'v>> = HashMap::with_capacity(capacity);
    let mut absent = false;
    for entry in map_expr.entries.iter() {
        let (k, v, is_optional) = match &entry.expr {
            EntryExpr::StructField(_) => panic!("WAT?"),
            EntryExpr::MapEntry(e) => (&e.key, &e.value, e.optional),
        };
        let key = Value::resolve_in(k, ctx, frame)?;
        // A borrowed key is copied before the entry's value is known: charged
        // as it is, whether the entry is added or not.
        let key = allocation::map_key(budget, key)?;
        let value = Value::resolve_in(v, ctx, frame)?;

        // An optional entry holding no value adds nothing, not even its key.
        let value = if is_optional {
            match allocation::unwrap_optional(value, budget)? {
                Unwrapped::NotOptional(v) | Unwrapped::Some(v) => Some(v),
                Unwrapped::None => None,
            }
        } else {
            Some(value)
        };

        if let Some(value) = value {
            if ctx.env().error_on_duplicate_map_keys() && map::has_key(&map, &key) {
                return Err(ExecutionError::DuplicateKey(Key::from(key).into()));
            }
            map.insert(key, allocation::map_value(budget, value)?);
        } else {
            absent = true;
        }
    }
    // The room an absent entry was given would be held, uncharged, as long as
    // the map is.
    if absent {
        map.shrink_to_fit();
    }
    Ok(CowVal::owned(CelMap::from(map)))
}

/// [`build_map`], charged to `budget`.
#[inline(never)]
fn charged_map_literal<'e, 'v>(
    map_expr: &'e MapExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
    budget: &Frame<'_>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    build_map(map_expr, ctx, frame, Some(budget))
}

pub(super) fn struct_literal<'e, 'v>(
    strct: &'e StructExpr,
    ctx: &'e Context<'_, 'v>,
    frame: Option<&'e BlockFrame<'e, 'v>>,
) -> Result<CowVal<'e, 'v>, ExecutionError> {
    let name = strct.type_name.clone();
    let struct_type = ctx
        .find_struct(&name)
        .ok_or(ExecutionError::UnexpectedType {
            got: name.to_owned(),
            want: "known struct".to_owned(),
        })?;
    let mut fields = std::collections::BTreeMap::new();
    for entry in &strct.entries {
        match &entry.expr {
            EntryExpr::StructField(expr) => {
                let f = expr.field.clone();
                fields.insert(f, Value::resolve_in(&expr.value, ctx, frame)?);
            }
            EntryExpr::MapEntry(entry) => {
                return Err(ExecutionError::InternalError(format!(
                    "Expected struct_field_expr, got {entry:?}"
                )))
            }
        }
    }
    allocation::new_struct(ctx.allocation_budget(), struct_type, fields)
}
