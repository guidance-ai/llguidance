use anyhow::Result;
use serde_json::Value;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use super::{
    super::{schema::SchemaBuilderOptions, shared_context::SharedContext, RetrieveWrapper},
    Draft, ResourceRef,
};

const DEFAULT_DRAFT: Draft = Draft::Draft202012;

fn draft_for(default: Draft, value: &Value) -> Result<Draft> {
    default.detect(value)
}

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

pub struct PreContext {
    draft: Draft,
    root_doc: Arc<Value>,
    pub base_uri: String,
}

#[derive(Clone)]
pub struct Context<'a> {
    pub draft: Draft,
    pub shared: Rc<RefCell<SharedContext>>,
    pub options: SchemaBuilderOptions,
    root_doc: Arc<Value>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl PreContext {
    pub fn new(contents: Value, _retriever: Option<RetrieveWrapper>) -> Result<Self> {
        let draft = draft_for(DEFAULT_DRAFT, &contents)?;
        let base_uri = "#/".to_string();

        Ok(PreContext {
            root_doc: Arc::new(contents),
            draft,
            base_uri,
        })
    }
}

impl<'a> Context<'a> {
    pub fn new(pre_context: &'a PreContext) -> Result<Self> {
        let ctx = Context {
            root_doc: Arc::clone(&pre_context.root_doc),
            draft: pre_context.draft,
            shared: Rc::new(RefCell::new(SharedContext::new())),
            options: SchemaBuilderOptions::default(),
            _marker: std::marker::PhantomData,
        };

        Ok(ctx)
    }

    pub fn in_subresource(&'a self, resource: ResourceRef) -> Result<Context<'a>> {
        Ok(Context {
            draft: resource.draft(),
            ..self.clone()
        })
    }

    pub fn as_resource_ref<'r>(&'a self, contents: &'r Value) -> Result<ResourceRef<'r>> {
        Ok(draft_for(self.draft, contents)?.create_resource_ref(contents))
    }

    pub fn normalize_ref(&self, reference: &str) -> Result<String> {
        Ok(reference.to_string())
    }

    pub fn lookup_resource(&'a self, reference: &str) -> Result<ResourceRef<'a>> {
        // Local pointers start at the document root, not in the referring draft.
        let mut content = self.root_doc.as_ref();
        let mut draft = draft_for(DEFAULT_DRAFT, content)?;
        if reference == "#" || reference == "#/" {
            return Ok(draft.create_resource_ref(content));
        }

        if !reference.starts_with("#/") {
            return Err(anyhow::anyhow!(
                "Only absolute $ref's (#/...) are supported without 'referencing' feature; ref '{}'",
                reference
            ));
        }
        let mut location = PointerLocation::Schema;
        let mut segments = reference[2..].split('/').peekable();
        while let Some(segment) = segments.next() {
            if content.is_array() {
                let index = segment.parse::<usize>()?;
                content = content
                    .get(index)
                    .ok_or_else(|| anyhow::anyhow!("Reference segment '{}' not found.", segment))?;
            } else if let Some(next) = content.get(segment) {
                content = next;
            } else {
                return Err(anyhow::anyhow!(
                    "Reference segment '{}' not found in '{}'.",
                    segment,
                    reference
                ));
            }
            location = location.descend(draft, segment, content);
            // The target itself is a schema even when reached via an extension.
            if matches!(location, PointerLocation::Schema) || segments.peek().is_none() {
                draft = draft_for(draft, content)?;
            }
        }

        Ok(draft.create_resource_ref(content))
    }
}
