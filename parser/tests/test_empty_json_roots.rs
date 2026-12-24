//! Opt-in compilation of named JSON roots with compiler-proven empty languages.
use llguidance::{
    api::{ParserLimits, TopLevelGrammar},
    toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie},
    Matcher, ParserFactory, UnsatisfiableSchemaError,
};
use serde_json::{json, Value};
use std::sync::Arc;

fn catalog_error<T>(result: anyhow::Result<T>) -> anyhow::Error {
    match result {
        Ok(_) => panic!("catalog must reject this input instead of classifying it empty"),
        Err(error) => error,
    }
}

fn catalog_factory() -> ParserFactory {
    let mut pieces = (0..u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
    pieces.push(Vec::new());
    let eos = pieces.len() as u32;
    let mut eos_piece = vec![TokTrie::SPECIAL_TOKEN_MARKER];
    eos_piece.extend_from_slice(b"<eos>");
    pieces.push(eos_piece);
    let info = TokRxInfo {
        vocab_size: pieces.len() as u32,
        tok_eos: eos,
        tok_bos: None,
        tok_pad: None,
        tok_unk: None,
        tok_end_of_turn: None,
    };
    let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &pieces)));
    ParserFactory::new(&env, InferenceCapabilities::default(), &[]).unwrap()
}

fn parameter_catalog(schemas: &[Value]) -> TopLevelGrammar {
    use llguidance::api::GrammarWithLexer;
    let alternatives = (0..schemas.len())
        .map(|index| format!("\"selector_{index}:\" @parameter_{index}"))
        .collect::<Vec<_>>()
        .join(" | ");
    let mut grammars = vec![GrammarWithLexer::from_lark(format!(
        "start: {alternatives}"
    ))];
    grammars.extend(schemas.iter().enumerate().map(|(index, schema)| {
        let mut grammar = GrammarWithLexer::from_json_schema(schema.clone());
        grammar.name = Some(format!("parameter_{index}"));
        grammar
    }));
    TopLevelGrammar {
        grammars,
        max_tokens: None,
    }
}

fn catalog_accepts(factory: &ParserFactory, catalog: TopLevelGrammar, text: &str) -> bool {
    let (parser, _) = factory
        .create_parser_with_empty_json_roots(catalog)
        .unwrap();
    let mut matcher = Matcher::new(Ok(parser));
    let tokens = text.bytes().map(u32::from).collect::<Vec<_>>();
    matcher.try_consume_tokens(&tokens).unwrap() == tokens.len() && matcher.is_accepting().unwrap()
}

#[test]
fn named_json_catalog_preserves_false_roots_without_admitting_dummy_text() {
    use llguidance::api::GrammarRootStatus::{Compiled, NoInstances};
    let schemas = [
        json!(false),
        json!({"type":"object","additionalProperties":false,"minProperties":1}),
        json!({"const":{"city":"Paris"}}),
    ];
    let factory = catalog_factory();
    let default_error = catalog_error(factory.create_parser(parameter_catalog(&schemas)));
    assert!(default_error.is::<UnsatisfiableSchemaError>());
    let (_, status) = factory
        .create_parser_with_empty_json_roots(parameter_catalog(&schemas))
        .unwrap();
    assert_eq!(status, [Compiled, NoInstances, NoInstances, Compiled]);
    assert!(catalog_accepts(
        &factory,
        parameter_catalog(&schemas),
        "selector_2:{\"city\":\"Paris\"}"
    ));
    for suffix in ["", "null", "false", "{}", "[]", "\"dummy\"", " \n"] {
        for root in [0, 1] {
            assert!(!catalog_accepts(
                &factory,
                parameter_catalog(&schemas),
                &format!("selector_{root}:{suffix}")
            ));
        }
    }
    // Even an all-empty catalog can be compiled to named, genuinely empty
    // roots. A caller may decide not to instantiate a token parser for it.
    let (_, status) = parameter_catalog(&schemas[..2])
        .compile_with_empty_json_roots(None, ParserLimits::default())
        .unwrap();
    assert_eq!(status, [Compiled, NoInstances, NoInstances]);
}

#[test]
fn named_json_catalog_preserves_document_local_definitions_and_prefix_completion() {
    let schemas = [
        json!({"$id":"urn:parameters","$defs":{"T":{"const":1}},"$ref":"#/$defs/T"}),
        json!({"$id":"urn:parameters","$defs":{"T":{"const":"B"}},"$ref":"#/$defs/T"}),
    ];
    let factory = catalog_factory();
    for (text, expected) in [
        ("selector_0:1", true),
        ("selector_0:\"B\"", false),
        ("selector_1:\"B\"", true),
        ("selector_1:1", false),
        ("selector_1:\"", false),
    ] {
        assert_eq!(
            catalog_accepts(&factory, parameter_catalog(&schemas), text),
            expected,
            "{text}"
        );
    }
    let (parser, _) = factory
        .create_parser_with_empty_json_roots(parameter_catalog(&schemas))
        .unwrap();
    let mut matcher = Matcher::new(Ok(parser));
    let prefix = b"selector_1:\""
        .iter()
        .copied()
        .map(u32::from)
        .collect::<Vec<_>>();
    assert_eq!(matcher.try_consume_tokens(&prefix).unwrap(), prefix.len());
    assert!(!matcher.is_accepting().unwrap());
    let mut trial = matcher.deep_clone();
    let rejected = b"wrong\""
        .iter()
        .copied()
        .map(u32::from)
        .collect::<Vec<_>>();
    assert!(trial.try_consume_tokens(&rejected).unwrap() < rejected.len());
    let valid = b"B\"".iter().copied().map(u32::from).collect::<Vec<_>>();
    assert_eq!(matcher.try_consume_tokens(&valid).unwrap(), valid.len());
    assert!(matcher.is_accepting().unwrap());
}

#[test]
fn named_json_catalog_does_not_hide_invalid_policy_schema_or_resource_errors() {
    for schema in [
        json!({"type":"invalid-json-type"}),
        json!({"$ref":"#/$defs/missing"}),
        json!({"oneOf":[{"type":"number"},{"type":"integer"}]}),
        json!({"x-guidance":{"root_object_key_policy":{"min":2,"max":1}},"not":{}}),
        json!({"x-guidance":{"root_object_key_policy":{"min":1,"max":4}},"const":{"":1}}),
    ] {
        let error = catalog_error(
            parameter_catalog(&[schema])
                .compile_with_empty_json_roots(None, ParserLimits::default()),
        );
        assert!(!error.is::<UnsatisfiableSchemaError>(), "{error:#}");
    }
    let limits = ParserLimits {
        max_grammar_size: 0,
        ..Default::default()
    };
    let error = catalog_error(
        parameter_catalog(&[json!(false)]).compile_with_empty_json_roots(None, limits),
    );
    assert!(!error.is::<UnsatisfiableSchemaError>());
    assert!(format!("{error:#}").contains("grammar size"));
}

#[test]
fn named_json_catalog_uses_one_cumulative_symbol_budget_without_retry() {
    use llguidance::api::GrammarInit;
    let schema = json!({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"],"additionalProperties":false});
    let single = parameter_catalog(std::slice::from_ref(&schema));
    let pair = parameter_catalog(&[schema.clone(), schema]);
    let size = |grammar: TopLevelGrammar| match grammar
        .compile_with_empty_json_roots(None, ParserLimits::default())
        .unwrap()
        .0
    {
        GrammarInit::Internal(grammar, _) => grammar.num_symbols(),
        GrammarInit::Serialized(_) => panic!("catalog must return its already compiled graph"),
    };
    let one_size = size(single.clone());
    assert!(size(pair.clone()) > one_size);
    let limits = ParserLimits {
        max_grammar_size: one_size,
        ..Default::default()
    };
    assert!(single
        .compile_with_empty_json_roots(None, limits.clone())
        .is_ok());
    let error = catalog_error(pair.compile_with_empty_json_roots(None, limits));
    assert!(format!("{error:#}").contains("grammar size"));
}

#[test]
fn named_json_catalog_distinguishes_optional_false_definition_from_required_root() {
    use llguidance::api::GrammarRootStatus::{Compiled, NoInstances};
    let optional =
        json!({"type":"object","properties":{"x":{"$ref":"#/$defs/N"}},"$defs":{"N":false}});
    let mut required = optional.clone();
    required["required"] = json!(["x"]);
    let factory = catalog_factory();
    // The old API deliberately retains its original error contract. The opt-in
    // fixes definition ownership without disguising that old result as success.
    let original_error =
        catalog_error(factory.create_parser(TopLevelGrammar::from_json_schema(optional.clone())));
    assert!(original_error.is::<UnsatisfiableSchemaError>());
    let schemas = [optional, required];
    let (_, status) = factory
        .create_parser_with_empty_json_roots(parameter_catalog(&schemas))
        .unwrap();
    assert_eq!(status, [Compiled, Compiled, NoInstances]);
    for text in ["selector_0:{}", "selector_0:{\"other\":42}"] {
        assert!(catalog_accepts(&factory, parameter_catalog(&schemas), text));
    }
    for text in [
        "selector_0:{\"x\":1}",
        "selector_1:{}",
        "selector_1:{\"x\":null}",
    ] {
        assert!(!catalog_accepts(
            &factory,
            parameter_catalog(&schemas),
            text
        ));
    }
}

#[test]
fn named_json_catalog_recursive_definitions_require_a_finite_base() {
    use llguidance::api::GrammarRootStatus::{Compiled, NoInstances};
    let no_base = json!({"$defs":{"N":{"type":"array","minItems":1,"items":{"$ref":"#/$defs/N"}}},"$ref":"#/$defs/N"});
    let with_base = json!({"$defs":{"N":{"anyOf":[{"const":null},{"type":"array","minItems":1,"items":{"$ref":"#/$defs/N"}}]}},"$ref":"#/$defs/N"});
    let schemas = [no_base, with_base];
    let factory = catalog_factory();
    let (_, status) = factory
        .create_parser_with_empty_json_roots(parameter_catalog(&schemas))
        .unwrap();
    assert_eq!(status, [Compiled, NoInstances, Compiled]);
    for text in [
        "selector_1:null",
        "selector_1:[null]",
        "selector_1:[[null],null]",
    ] {
        assert!(catalog_accepts(&factory, parameter_catalog(&schemas), text));
    }
    for text in [
        "selector_0:null",
        "selector_0:[]",
        "selector_0:[null]",
        "selector_1:[]",
    ] {
        assert!(!catalog_accepts(
            &factory,
            parameter_catalog(&schemas),
            text
        ));
    }
}

#[test]
fn named_json_catalog_empty_roots_do_not_hide_later_errors_or_refund_spent_symbols() {
    use llguidance::api::GrammarInit;
    for schemas in [
        vec![json!(false), json!({"$ref":"#/$defs/missing"})],
        vec![json!(false), json!({"type":"invalid-json-type"})],
        vec![
            json!(false),
            json!({"x-guidance":{"root_object_key_policy":{"min":3,"max":1}},"const":1}),
        ],
    ] {
        let error = catalog_error(
            parameter_catalog(&schemas)
                .compile_with_empty_json_roots(None, ParserLimits::default()),
        );
        assert!(!error.is::<UnsatisfiableSchemaError>(), "{error:#}");
    }
    let size = |catalog: TopLevelGrammar| match catalog
        .compile_with_empty_json_roots(None, ParserLimits::default())
        .unwrap()
        .0
    {
        GrammarInit::Internal(grammar, _) => grammar.num_symbols(),
        GrammarInit::Serialized(_) => panic!("catalog must retain its compiled builder"),
    };
    let valid = parameter_catalog(&[json!({"const":7})]);
    let empty_then_valid = parameter_catalog(&[json!(false), json!({"const":7})]);
    let limit = size(valid.clone());
    assert!(size(empty_then_valid.clone()) > limit);
    let limits = ParserLimits {
        max_grammar_size: limit,
        ..Default::default()
    };
    assert!(valid
        .compile_with_empty_json_roots(None, limits.clone())
        .is_ok());
    let error = catalog_error(empty_then_valid.compile_with_empty_json_roots(None, limits));
    assert!(format!("{error:#}").contains("grammar size"));
}

#[test]
fn root_control_optional_false_reference_preserves_valid_empty_object() {
    use llguidance::api::GrammarRootStatus;
    let schemas = [
        json!({"type":"object","properties":{"x":{"$ref":"#/$defs/N"}},"additionalProperties":false,"$defs":{"N":false}}),
        json!({"type":"object","properties":{"x":{"$ref":"#/$defs/N"}},"required":["x"],"additionalProperties":false,"$defs":{"N":false}}),
        json!({"const":null}),
    ];
    let factory = catalog_factory();
    let (_, status) = factory
        .create_parser_with_empty_json_roots(parameter_catalog(&schemas))
        .unwrap();
    assert_eq!(
        status[1],
        GrammarRootStatus::Compiled,
        "an optional impossible property does not make its object impossible"
    );
    assert!(catalog_accepts(
        &factory,
        parameter_catalog(&schemas),
        "selector_0:{}"
    ));
    assert!(!catalog_accepts(
        &factory,
        parameter_catalog(&schemas),
        "selector_0:{\"x\":null}"
    ));
    assert!(!catalog_accepts(
        &factory,
        parameter_catalog(&schemas),
        "selector_1:{}"
    ));
    assert!(catalog_accepts(
        &factory,
        parameter_catalog(&schemas),
        "selector_2:null"
    ));
}

#[test]
fn root_control_an_empty_root_does_not_hide_a_later_invalid_schema() {
    for malformed in [
        json!({"type":"invalid-json-type"}),
        json!({"$ref":"#/$defs/missing"}),
    ] {
        let error = catalog_error(
            parameter_catalog(&[json!(false), malformed])
                .compile_with_empty_json_roots(None, ParserLimits::default()),
        );
        assert!(!error.is::<UnsatisfiableSchemaError>(), "{error:#}");
    }
}

#[test]
fn named_json_catalog_preserves_outer_token_limit_like_serialized_creation() {
    use llguidance::api::StopReason;
    let factory = catalog_factory();
    for limit in [0, 1, 2] {
        let mut catalog = parameter_catalog(&[json!({"const":42})]);
        catalog.max_tokens = Some(limit);
        let mut standard = factory.create_parser(catalog.clone()).unwrap();
        let (mut compiled, _) = factory
            .create_parser_with_empty_json_roots(catalog)
            .unwrap();
        standard.start_without_prompt();
        compiled.start_without_prompt();
        for &token in &b"selector_0:42"[..limit] {
            // Compare actual next-token masks before each accepted selection.
            assert_eq!(
                standard.compute_mask().unwrap(),
                compiled.compute_mask().unwrap()
            );
            assert_eq!(standard.consume_token(u32::from(token)).unwrap(), 0);
            assert_eq!(compiled.consume_token(u32::from(token)).unwrap(), 0);
        }
        let next = u32::from(b"selector_0:42"[limit]);
        let original_error = standard.consume_token(next).unwrap_err();
        let compiled_error = compiled.consume_token(next).unwrap_err();
        assert!(format!("{original_error:#}").contains("max_tokens_total"));
        assert!(format!("{compiled_error:#}").contains("max_tokens_total"));
        assert_eq!(standard.stop_reason(), StopReason::MaxTokensTotal);
        assert_eq!(compiled.stop_reason(), StopReason::MaxTokensTotal);
    }
}
