use anyhow::Result;
use serde_json::Value;
use std::{cell::RefCell, rc::Rc};

use super::{
    super::{schema::SchemaBuilderOptions, shared_context::SharedContext, RetrieveWrapper},
    Draft, ResourceRef,
};

const DEFAULT_DRAFT: Draft = Draft::Draft202012;

pub struct PreContext {
    draft: Draft,
    root_doc: Value,
    pub base_uri: String,
}

#[derive(Clone)]
pub struct Context<'a> {
    pub draft: Draft,
    pub shared: Rc<RefCell<SharedContext>>,
    pub options: SchemaBuilderOptions,
    pub(in crate::json) pre_context: &'a PreContext,
}

impl PreContext {
    pub fn new(contents: Value, _retriever: Option<RetrieveWrapper>) -> Result<Self> {
        let draft = Context::draft_for(DEFAULT_DRAFT, &contents)?;
        let base_uri = "#/".to_string();

        Ok(PreContext {
            root_doc: contents,
            draft,
            base_uri,
        })
    }
}

impl<'a> Context<'a> {
    pub(in crate::json) fn draft_for(default: Draft, value: &Value) -> Result<Draft> {
        default.detect(value)
    }

    pub fn new(pre_context: &'a PreContext) -> Result<Self> {
        let ctx = Context {
            pre_context,
            draft: pre_context.draft,
            shared: Rc::new(RefCell::new(SharedContext::new())),
            options: SchemaBuilderOptions::default(),
        };

        Ok(ctx)
    }

    pub fn in_subresource(&self, resource: ResourceRef) -> Result<Context<'a>> {
        Ok(Context {
            draft: resource.draft(),
            ..self.clone()
        })
    }

    pub fn as_resource_ref<'r>(&'a self, contents: &'r Value) -> Result<ResourceRef<'r>> {
        Ok(Context::draft_for(self.draft, contents)?.create_resource_ref(contents))
    }

    pub fn normalize_ref(&self, reference: &str) -> Result<String> {
        Ok(reference.to_string())
    }

    pub(in crate::json) fn index_resource(&self, reference: &str) -> Option<(Self, &'a Value)> {
        let root = &self.pre_context.root_doc;
        let target = if reference == "#/" {
            root
        } else {
            root.pointer(reference.strip_prefix('#')?)?
        };
        Some((
            Self {
                draft: self.pre_context.draft,
                ..self.clone()
            },
            target,
        ))
    }

    pub fn lookup_resource(&'a self, reference: &str) -> Result<ResourceRef<'a>> {
        // Local pointers start at the document root, not in the referring draft.
        let content = &self.pre_context.root_doc;
        let draft = self.pre_context.draft;
        if reference == "#" || reference == "#/" {
            return Ok(draft.create_resource_ref(content));
        }

        if !reference.starts_with("#/") {
            return Err(anyhow::anyhow!(
                "Only absolute $ref's (#/...) are supported without 'referencing' feature; ref '{}'",
                reference
            ));
        }
        self.pointer_resource(draft.create_resource_ref(content), &reference[1..], None)
    }
}
