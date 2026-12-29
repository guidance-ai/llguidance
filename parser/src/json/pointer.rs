use super::context::{Context, Draft, ResourceRef};
use crate::HashSet;
use anyhow::{anyhow, Result};
use serde_json::Value;
use std::ptr;

// Only subschemas can change the inherited draft. A field named "$schema"
// in instance data (e.g. a default) or a property map is just a field.
enum PointerLocation {
    Schema,
    SchemaCollection,
    Data,
}

impl PointerLocation {
    fn descend(self, draft: Draft, key: &str, value: &Value) -> Self {
        use PointerLocation::*;
        match self {
            Data => Data,
            SchemaCollection => Schema,
            Schema => match key {
                "allOf" | "anyOf" | "oneOf" | "definitions" | "properties"
                | "patternProperties" => SchemaCollection,
                "dependencies" if draft < Draft::Draft202012 => SchemaCollection,
                "items" if draft < Draft::Draft202012 && value.is_array() => SchemaCollection,
                "$defs" | "dependentSchemas" if draft >= Draft::Draft201909 => SchemaCollection,
                "prefixItems" if draft >= Draft::Draft202012 => SchemaCollection,
                "items" | "additionalProperties" | "not" => Schema,
                "additionalItems" if draft < Draft::Draft202012 => Schema,
                "contains" | "propertyNames" if draft >= Draft::Draft6 => Schema,
                "if" | "then" | "else" if draft >= Draft::Draft7 => Schema,
                "contentSchema" | "unevaluatedItems" | "unevaluatedProperties"
                    if draft >= Draft::Draft201909 =>
                {
                    Schema
                }
                _ => Data,
            },
        }
    }
}

impl Context<'_> {
    // A reference can turn a value under an otherwise unknown keyword into
    // a schema. Discover targets from the entry document, not just the current
    // resource, so a child can be referenced before its parent. Only called
    // when a pointer crosses a non-schema location.
    fn explicit_targets(&self) -> HashSet<*const Value> {
        use PointerLocation::*;
        let mut targets = HashSet::default();
        let mut seen = HashSet::default();
        let Some((ctx, root)) = self.index_resource(&self.pre_context.base_uri) else {
            return targets;
        };
        let mut pending = vec![(ctx, root, Schema)];
        while let Some((ctx, value, location)) = pending.pop() {
            if matches!(location, SchemaCollection) {
                if let Some(array) = value.as_array() {
                    pending.extend(array.iter().map(|v| (ctx.clone(), v, Schema)));
                } else if let Some(map) = value.as_object() {
                    pending.extend(map.values().map(|v| (ctx.clone(), v, Schema)));
                }
                continue;
            }
            let Some(map) = value.as_object() else {
                continue;
            };
            if !seen.insert(ptr::from_ref(value)) {
                continue;
            }
            let Ok(resource) = ctx.as_resource_ref(value) else {
                continue;
            };
            let Ok(ctx) = ctx.in_subresource(resource) else {
                continue;
            };
            if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                if let Some((next, target)) = ctx.index_resource(reference) {
                    targets.insert(ptr::from_ref(target));
                    pending.push((next, target, Schema));
                }
                if ctx.draft <= Draft::Draft7 {
                    continue;
                }
            }
            for (key, child) in map {
                // Definitions are evaluated only via a reference.
                if matches!(key.as_str(), "definitions" | "$defs") {
                    continue;
                }
                let position = Schema.descend(ctx.draft, key, child);
                if !matches!(position, Data) {
                    pending.push((ctx.clone(), child, position));
                }
            }
        }
        targets
    }

    pub(super) fn pointer_resource<'r>(
        &self,
        root: ResourceRef<'r>,
        pointer: &str,
        resolved: Option<ResourceRef<'r>>,
    ) -> Result<ResourceRef<'r>> {
        let mut extension = false;
        let mut content = root.contents();
        let mut draft = root.draft();
        let mut location = PointerLocation::Schema;
        let mut segments = pointer[1..].split('/').peekable();
        while let Some(segment) = segments.next() {
            content = if segment.contains('~') {
                content.pointer(&format!("/{segment}"))
            } else if content.is_array() {
                content.get(segment.parse::<usize>()?)
            } else {
                content.get(segment)
            }
            .ok_or_else(|| anyhow!("Reference segment '{segment}' not found in '#{pointer}'."))?;
            location = location.descend(draft, segment, content);
            if segments.peek().is_none() {
                location = PointerLocation::Schema;
            } else if matches!(location, PointerLocation::Data) && content.is_object() {
                // Entries refer only to the immutable document held by the context.
                let shared = self.shared.borrow();
                let targets = shared
                    .explicit_targets
                    .get_or_init(|| self.explicit_targets());
                if targets.contains(&ptr::from_ref(content)) {
                    location = PointerLocation::Schema;
                    extension = true;
                }
            }
            if matches!(location, PointerLocation::Schema) {
                draft = Self::draft_for(draft, content)?;
            }
        }
        // Let the registry decide for ordinary schema paths, anchors and IDs.
        if let Some(resolved) = resolved {
            if !extension || !ptr::eq(content, resolved.contents()) {
                return Ok(resolved);
            }
        }
        Ok(draft.create_resource_ref(content))
    }
}
