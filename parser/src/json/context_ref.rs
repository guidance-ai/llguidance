use anyhow::{bail, Result};
use referencing::{uri, Registry, Resolver};
use serde_json::Value;
use std::{cell::RefCell, rc::Rc};

use super::{schema::SchemaBuilderOptions, shared_context::SharedContext, RetrieveWrapper};

const DEFAULT_DRAFT: Draft = Draft::Draft202012;
const DEFAULT_ROOT_URI: &str = "json-schema:///";

pub use referencing::{Draft, ResourceRef};

pub struct PreContext {
    registry: Registry<'static>,
    draft: Draft,
    pub base_uri: String,
}

#[derive(Clone)]
pub struct Context<'a> {
    pub(super) pre_context: &'a PreContext,
    resolver: Resolver<'a>,
    pub draft: Draft,
    pub shared: Rc<RefCell<SharedContext>>,
    pub options: SchemaBuilderOptions,
}

impl PreContext {
    pub fn new(contents: Value, retriever: Option<RetrieveWrapper>) -> Result<Self> {
        let draft = Context::draft_for(DEFAULT_DRAFT, &contents)?;
        let base_uri = draft
            .create_resource_ref(&contents)
            .id()
            .unwrap_or(DEFAULT_ROOT_URI)
            .to_string();
        let resource = draft.create_resource(contents);

        let builder = Registry::new().draft(draft);
        let builder = match retriever {
            Some(retriever) => builder.retriever(retriever),
            None => builder,
        };
        let registry = builder.add(&base_uri, resource)?.prepare()?;

        Ok(PreContext {
            registry,
            draft,
            base_uri,
        })
    }
}

impl<'a> Context<'a> {
    pub(super) fn draft_for(default: Draft, value: &Value) -> Result<Draft> {
        match default.detect(value) {
            Draft::Unknown => bail!(
                "Unknown specification: {}",
                value["$schema"].as_str().unwrap_or_default()
            ),
            draft => Ok(draft),
        }
    }

    pub fn new(pre_context: &'a PreContext) -> Result<Self> {
        let resolver = pre_context
            .registry
            .resolver(uri::from_str(&pre_context.base_uri)?);
        let ctx = Context {
            pre_context,
            resolver,
            draft: pre_context.draft,
            shared: Rc::new(RefCell::new(SharedContext::new())),
            options: SchemaBuilderOptions::default(),
        };

        Ok(ctx)
    }

    pub fn in_subresource(&self, resource: ResourceRef) -> Result<Context<'a>> {
        let resolver = self.resolver.in_subresource(resource)?;
        Ok(Context {
            resolver,
            draft: resource.draft(),
            ..self.clone()
        })
    }

    pub fn as_resource_ref<'r>(&'a self, contents: &'r Value) -> Result<ResourceRef<'r>> {
        Ok(Context::draft_for(self.draft, contents)?.create_resource_ref(contents))
    }

    pub fn normalize_ref(&self, reference: &str) -> Result<String> {
        let base_uri = self.resolver.base_uri();
        Ok(self
            .resolver
            .resolve_uri(&base_uri.borrow(), reference)?
            .as_str()
            .to_owned())
    }

    pub(super) fn resolve_resource(
        &self,
        reference: &str,
        known: Option<&super::pointer::Targets>,
    ) -> Result<(Self, &'a Value)> {
        let (contents, mut resolver, draft) = self.resolver.lookup(reference)?.into_inner();
        let resolved = Self::draft_for(draft, contents)?.create_resource_ref(contents);
        let target = self.fragment_resource(reference, resolved, known)?;
        // The registry enters known resource IDs when resolving a pointer. An
        // extension targeted as a schema can introduce an ID it did not see.
        if target.id().is_some()
            && !resolver
                .lookup("#")
                .is_ok_and(|root| std::ptr::eq(root.contents(), contents))
        {
            resolver = resolver.in_subresource(target)?;
        }
        Ok((
            Self {
                resolver,
                draft: target.draft(),
                ..self.clone()
            },
            target.contents(),
        ))
    }

    fn fragment_resource(
        &self,
        reference: &str,
        resolved: ResourceRef<'a>,
        known: Option<&super::pointer::Targets>,
    ) -> Result<ResourceRef<'a>> {
        // A fragment can inherit a different draft from its enclosing resource.
        let Some((document, fragment)) = reference.split_once('#') else {
            return Ok(resolved);
        };
        let Some(pointer) =
            uri::EncodedString::new(fragment).and_then(|s| s.decode().to_string().ok())
        else {
            return Ok(resolved);
        };
        if !pointer.starts_with('/') || !pointer[1..].contains('/') {
            return Ok(resolved);
        }
        let (root, _, root_draft) = self.resolver.lookup(document)?.into_inner();
        self.pointer_resource(
            root_draft.create_resource_ref(root),
            &pointer,
            Some(resolved),
            known,
        )
    }
}

impl referencing::Retrieve for RetrieveWrapper {
    fn retrieve(
        &self,
        uri: &referencing::Uri<String>,
    ) -> std::result::Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        let value = self.0.retrieve(uri.as_str())?;
        Ok(value)
    }
}
