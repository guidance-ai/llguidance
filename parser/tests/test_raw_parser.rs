use lazy_static::lazy_static;
use llguidance::{
    api::{StopReason, TopLevelGrammar},
    earley::SlicedBiasComputer,
    toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokenizerEnv},
    Constraint, Matcher, ParserFactory, TokenParser,
};
use serde_json::{json, Value};
use std::sync::Arc;

lazy_static! {
    static ref PARSER_FACTORY_PHI: ParserFactory = {
        let env = llg_test_utils::get_tok_env();
        let mut fact = ParserFactory::new(
            env,
            InferenceCapabilities {
                ff_tokens: false,
                backtrack: false,
                conditional_ff_tokens: false,
                fork: false,
            },
            &SlicedBiasComputer::general_slices(),
        )
        .unwrap();
        fact.set_stderr_log_level(2);
        fact.set_buffer_log_level(0);
        fact
    };
}

lazy_static! {
    static ref PARSER_FACTORY: ParserFactory = {
        let env =
            toktrie_hf_downloader::tok_env_from_name("unsloth/Meta-Llama-3.1-8B-Instruct").unwrap();
        let mut fact = ParserFactory::new(
            &env,
            InferenceCapabilities {
                ff_tokens: false,
                backtrack: false,
                conditional_ff_tokens: false,
                fork: false,
            },
            &SlicedBiasComputer::general_slices(),
        )
        .unwrap();
        fact.set_stderr_log_level(2);
        fact.set_buffer_log_level(0);
        fact
    };
}

fn make_parser(lark: &str) -> TokenParser {
    let grm = TopLevelGrammar::from_lark(lark.to_string());
    let mut parser = PARSER_FACTORY.create_parser(grm).unwrap();
    parser.start_without_prompt();
    parser
}

fn consume(parser: &mut TokenParser, tok: u32) {
    let n = parser.consume_token(tok).unwrap();
    assert!(n == 0);
}

#[test]
fn test_ff_tokens() {
    let lark = r#"
        start: <[1111]> <[311]> ( <[366]> | "s" ) <[311]> <[1111]>
    "#;
    let grm = TopLevelGrammar::from_lark(lark.to_string());
    let mut parser = PARSER_FACTORY_PHI.create_parser(grm).unwrap();
    parser.start_without_prompt();

    let t = parser.compute_ff_tokens();
    assert_eq!(t, vec![1111, 311]);
    let n = parser.validate_tokens_raw(&t).unwrap();
    assert_eq!(n, 2);
    consume(&mut parser, 1111);
    consume(&mut parser, 311);

    let n = parser.validate_tokens_raw(&[366, 311, 1111]).unwrap();
    assert_eq!(n, 3);

    let n = parser.validate_tokens_raw(&[29879, 311, 1111]).unwrap();
    assert_eq!(n, 3);

    consume(&mut parser, 29879);

    let t = parser.compute_ff_tokens();
    assert_eq!(t, vec![311, 1111]);
    let n = parser.validate_tokens_raw(&t).unwrap();
    assert_eq!(n, 2);
}

fn get_tok_env() -> &'static TokEnv {
    PARSER_FACTORY.tok_env()
}

fn json_fwd_test(schema: Value, obj: Value) {
    let mut p = make_parser(&format!(
        "start: %json {}",
        serde_json::to_string(&schema).unwrap()
    ));

    let trie = get_tok_env().tok_trie();
    let tokens = get_tok_env().tokenize(serde_json::to_string(&obj).unwrap().as_str());
    println!("\n\ntokens: {}\n", trie.tokens_dbg(&tokens));

    for tok in tokens.iter() {
        let m = p.compute_mask().unwrap();
        assert!(m.is_allowed(*tok));
        consume(&mut p, *tok);
    }
}

#[test]
fn test_ff_json1() {
    json_fwd_test(
        json!({
            "type": "object",
            "properties": {
                "someLongPropertyName": {
                    "type": "string"
                }
            },
            "additionalProperties": false
        }),
        json!({
            "someLongPropertyName": "123"
        }),
    );
}

#[test]
fn test_ff_json2() {
    json_fwd_test(
        json!({
            "additionalProperties": false,
            "properties": {
              "path": {
                "pattern": "^/contributions",
                "type": "string"
              }
            },
            "required": ["path"],
            "type": "object"
        }
        ),
        json!({"path": "/contributions/foo"}),
    );
}

#[test]
fn test_ff_json3() {
    json_fwd_test(
        json!({
            "additionalProperties": false,
            "properties": {
              "location": { "type": "string" },
              "retries": { "type": "number" },
              "retrieveDate": { "type": "string" },
              "retryInterval": { "type": "number" }
            },
            "required": [ "location", "retrieveDate" ],
            "type": "object"
        }),
        json!({
            "location": "https://example.com/firmware.bin",
            "retrieveDate": "2022-01-01T12:00:00Z",
            "retryInterval": 300
        }),
    );
}

#[test]
fn test_ff_json4() {
    let schema = json!({
        "anyOf":[{
            "type": "object",
            "properties": {
                "foo": { "type": "number" }
            },
            // "required": ["foo"], -> with required it passes
            "additionalProperties": { "type": "string" },
        }, {
            "type": "object",
            "properties": {
                "bar": { "type": "number" }
            },
            "additionalProperties": false,
        }]
    });

    json_fwd_test(schema.clone(), json!({ "foo": 123, "baz": "hello" }));
    json_fwd_test(schema.clone(), json!({ "bar": 123 }));
}

#[test]
fn test_ff_early() {
    let lark = r#"
        start: lst
        lst: "," lst | ""
    "#;

    let mut parser = make_parser(lark);
    let tokens = get_tok_env().tokenize(",,,,,,,");

    for tok in tokens.iter() {
        parser.consume_token(*tok).unwrap();
    }
}

#[test]
fn test_err_state() {
    let lark = r#"
        start: /[a-z]*/
    "#;

    let tokens = get_tok_env().tokenize("fobarbazqu123");
    let mut t2 = vec![];
    for _ in 0..100 {
        t2.push(tokens[0]);
        t2.push(tokens[1]);
        t2.push(tokens[2]);
    }
    t2.extend_from_slice(&tokens);
    let mut matcher = Matcher::new(Ok(make_parser(lark)));

    for tok in t2.iter() {
        if let Err(e) = matcher.consume_token(*tok) {
            let e = e.to_string();
            println!("Error: {e}");
            assert!(e.contains("<state>"));
            assert!(e.contains("Tokens:"));
            return;
        }
    }
    unreachable!();
}

#[test]
fn test_trigger_lexer_error() {
    let lark = r#"
        start: /[a-z]*/
    "#;

    let tokens = get_tok_env().tokenize("fobarbazqu");
    let mut matcher = Matcher::new(Ok(make_parser(lark)));

    for tok in tokens.iter() {
        matcher.consume_token(*tok).unwrap();
    }

    if let Err(e) = matcher.test_trigger_lexer_error() {
        let e = e.to_string();
        println!("Error: {e}");
        assert!(e.contains("<state>"));
        assert!(e.contains("synthetic error"));
    } else {
        unreachable!();
    }

    // now all calls should return the same error
    if let Err(e) = matcher.consume_token(123) {
        let e = e.to_string();
        println!("Error: {e}");
        assert!(e.contains("<state>"));
        assert!(e.contains("synthetic error"));
    } else {
        unreachable!();
    }
}

#[test]
fn test_lexer_inv_crash() {
    let tokenv = get_tok_env();
    let t1 = tokenv.tokenize("#");
    let t2 = tokenv.tokenize("?");
    let tokens = tokenv.tokenize("a#");
    assert!(t1.len() == 1);
    assert!(t2.len() == 1);
    let grm = format!("start: /[a-z]+/ ( <[{}]> | <[{}]> )", t1[0], t2[0]);
    let parser = make_parser(&grm);
    let mut matcher = Matcher::new(Ok(parser));
    for t in tokens {
        matcher.consume_token(t).unwrap();
    }
}

#[test]
fn test_stop_when_try_consume_fails() {
    let lark = r#"
        start: "blah"* "stop"
    "#;

    let parser = make_parser(lark);
    let tokens = get_tok_env().tokenize("blahblahblahblahstopblah");
    let mut matcher = Matcher::new(Ok(parser));

    // When try_consume_tokens only consumes part of the tokens before hitting the end of the grammar,
    // the parser should end up in a stopped state.
    let consumed = matcher.try_consume_tokens(&tokens).unwrap();
    assert!(consumed < tokens.len());
    assert!(matcher.is_stopped());

    // Likewise, if we consume exactly the right number of tokens,
    // the parser should also end up in a stopped state.
    matcher.reset().unwrap();
    assert!(!matcher.is_stopped());
    matcher.try_consume_tokens(&tokens[..consumed]).unwrap();
    assert!(matcher.is_stopped());
}

#[test]
fn test_try_consume_after_stop() {
    let lark = r#"
        start: "blah"* "stop"
    "#;

    let parser = make_parser(lark);
    let tokens = get_tok_env().tokenize("blahblahblahblahstopblah");
    let mut matcher = Matcher::new(Ok(parser));

    for tok in tokens.iter() {
        let is_stopped = matcher.is_stopped();
        matcher.try_consume_tokens(&[*tok]).unwrap();
        if is_stopped {
            assert!(!matcher.is_error());
            return;
        }
    }
    unreachable!();
}

#[test]
/// Test that try_consume_tokens accepts a consistent number of tokens whether
/// 1. the EOS token is included in the input
/// 2. the EOS token is not included, but is consumed separately afterwards
///
/// Note that this test is not opinionated about whether the EOS token is accepted
/// in either case, just that the total number of tokens consumed is the same.
fn test_try_consume_eos_consistency() {
    let lark = r#"start: "a""#;
    let parser = make_parser(lark);
    let tokens = get_tok_env().tokenize("a");
    let eos = get_tok_env().eos_token();
    let tokens_with_eos = [tokens.as_slice(), &[eos]].concat();

    let mut matcher = Matcher::new(Ok(parser));
    let n_consumed_all = matcher.try_consume_tokens(&tokens_with_eos).unwrap();

    matcher.reset().unwrap();

    let n_consumed_no_eos = matcher.try_consume_tokens(&tokens).unwrap();
    assert!(n_consumed_no_eos <= n_consumed_all);
    let eos_consumed = matcher.try_consume_tokens(&[eos]).unwrap();
    assert!(eos_consumed <= 1);
    assert_eq!(n_consumed_no_eos + eos_consumed, n_consumed_all);
}

#[test]
fn test_multi_eos_mask_when_stopped() {
    // Build a byte-level tokenizer with two EOS tokens
    let base = ApproximateTokEnv::single_byte();
    let base_trie = base.tok_trie();
    let primary_eos = base_trie.eos_token();
    // Pick a special token as the second EOS
    let extra_eos = primary_eos - 1;
    let multi_trie = base_trie.clone().with_eos_tokens(&[primary_eos, extra_eos]);
    let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(multi_trie));

    let factory = ParserFactory::new(
        &tok_env,
        InferenceCapabilities::default(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();

    let grm = TopLevelGrammar::from_lark(r#"start: "a""#.to_string());
    let mut parser = factory.create_parser(grm).unwrap();
    parser.start_without_prompt();
    let mut matcher = Matcher::new(Ok(parser));

    // Consume "a" — grammar should accept
    let mask = matcher.compute_mask().unwrap();
    assert!(mask.is_allowed(b'a' as u32));
    matcher.consume_token(b'a' as u32).unwrap();

    // Parser stops after accepting the full input.
    // compute_mask_or_eos should include BOTH EOS tokens.
    let mask = matcher.compute_mask_or_eos().unwrap();
    assert!(
        mask.is_allowed(primary_eos),
        "primary EOS should be in stopped mask"
    );
    assert!(
        mask.is_allowed(extra_eos),
        "extra EOS should be in stopped mask"
    );
    assert!(matcher.is_stopped());
}

#[test]
fn test_multi_eos_validate_tokens() {
    let base = ApproximateTokEnv::single_byte();
    let base_trie = base.tok_trie();
    let primary_eos = base_trie.eos_token();
    let extra_eos = primary_eos - 1;
    let multi_trie = base_trie.clone().with_eos_tokens(&[primary_eos, extra_eos]);
    let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(multi_trie));

    let factory = ParserFactory::new(
        &tok_env,
        InferenceCapabilities::default(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();

    let grm = TopLevelGrammar::from_lark(r#"start: /[a-z]*/"#.to_string());
    let mut parser = factory.create_parser(grm).unwrap();
    parser.start_without_prompt();
    let mut matcher = Matcher::new(Ok(parser));

    matcher.consume_token(b'a' as u32).unwrap();
    assert!(
        !matcher.is_stopped(),
        "parser should still be running while lexeme bytes are pending"
    );

    assert_eq!(
        matcher.validate_tokens(&[primary_eos]).unwrap(),
        1,
        "primary EOS must be accepted by validate_tokens"
    );
    assert_eq!(
        matcher.validate_tokens(&[extra_eos]).unwrap(),
        1,
        "extra EOS must also be accepted by validate_tokens"
    );
}

fn make_byte_parser_factory() -> ParserFactory {
    let tok_env: TokEnv = Arc::new(ApproximateTokEnv::single_byte());
    let mut factory = ParserFactory::new(
        &tok_env,
        InferenceCapabilities::default(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();
    factory.quiet();
    factory
}

fn make_byte_matcher_with_max_tokens(mut grammar: TopLevelGrammar, max_tokens: usize) -> Matcher {
    grammar.max_tokens = Some(max_tokens);
    let factory = make_byte_parser_factory();
    Matcher::new(factory.create_parser(grammar))
}

fn make_issue_517_json_grammar() -> TopLevelGrammar {
    TopLevelGrammar::from_json_schema(json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"],
        "additionalProperties": false
    }))
}

#[test]
fn test_top_level_max_tokens_stops_and_rejects_validation_at_cap() {
    let prefix = [b'{' as u32, b'"' as u32, b'a' as u32];
    let next_quote = b'"' as u32;
    let eos = ApproximateTokEnv::single_byte().eos_token();

    let mut capped = make_byte_matcher_with_max_tokens(make_issue_517_json_grammar(), 3);
    for &tok in &prefix {
        capped.consume_token(tok).unwrap();
    }

    assert!(
        capped.is_stopped(),
        "matcher must stop once top-level max_tokens is exhausted"
    );
    assert_eq!(
        capped.stop_reason(),
        StopReason::MaxTokensTotal,
        "stop reason must report MaxTokensTotal"
    );
    assert!(
        !capped.is_error(),
        "exhausting top-level max_tokens must not enter error state"
    );
    assert!(
        !capped.is_accepting().unwrap(),
        "incomplete JSON object must not report accepting"
    );
    let mask = capped.compute_mask_or_eos().unwrap();
    assert!(
        !mask.is_allowed(next_quote),
        "mask must not allow grammar continuation token past cap"
    );
    assert!(
        mask.is_allowed(eos),
        "stopped mask must allow EOS token at cap"
    );
    assert!(
        capped.compute_ff_tokens().is_empty(),
        "fast-forward tokens must be empty at cap"
    );
    assert!(
        capped.compute_ff_bytes().is_empty(),
        "fast-forward bytes must be empty at cap"
    );
    assert_eq!(
        capped.deep_clone().validate_tokens(&[next_quote]).unwrap(),
        0,
        "validate_tokens must return 0 when cap is exhausted"
    );
    assert_eq!(
        capped
            .deep_clone()
            .try_consume_tokens(&[next_quote])
            .unwrap(),
        0,
        "try_consume_tokens must consume 0 tokens when cap is exhausted"
    );
    assert!(
        capped.consume_token(next_quote).is_err(),
        "consume_token must reject a token past cap"
    );

    let mut uncapped = make_byte_matcher_with_max_tokens(make_issue_517_json_grammar(), 8);
    for &tok in &prefix {
        uncapped.consume_token(tok).unwrap();
    }
    assert!(!uncapped.is_stopped());
    assert_eq!(
        uncapped
            .deep_clone()
            .validate_tokens(&[next_quote])
            .unwrap(),
        1
    );
    uncapped.consume_token(next_quote).unwrap();
    assert!(!uncapped.is_error());
}

#[test]
fn test_top_level_max_tokens_caps_multi_token_validation_and_ff_tokens() {
    let prefix = [b'{' as u32, b'"' as u32, b'a' as u32];
    let continuation = [b'"' as u32, b':' as u32, b'1' as u32];

    let mut matcher = make_byte_matcher_with_max_tokens(make_issue_517_json_grammar(), 4);
    matcher.consume_tokens(&prefix).unwrap();

    assert!(!matcher.is_stopped());
    assert_eq!(
        matcher.deep_clone().validate_tokens(&continuation).unwrap(),
        1,
        "validate_tokens must cap count at remaining top-level budget"
    );
    assert_eq!(
        matcher.compute_ff_tokens(),
        vec![b'"' as u32],
        "compute_ff_tokens must not exceed remaining top-level budget"
    );

    let mut try_copy = matcher.deep_clone();
    assert_eq!(
        try_copy.try_consume_tokens(&continuation).unwrap(),
        1,
        "try_consume_tokens must stop cleanly at top-level budget"
    );
    assert!(try_copy.is_stopped());
    assert_eq!(try_copy.stop_reason(), StopReason::MaxTokensTotal);
    assert!(!try_copy.is_error());

    let consumed_ff = matcher.consume_ff_tokens();
    assert_eq!(
        consumed_ff,
        vec![b'"' as u32],
        "consume_ff_tokens must consume only tokens within remaining budget"
    );
    assert!(matcher.is_stopped());
    assert_eq!(matcher.stop_reason(), StopReason::MaxTokensTotal);
    assert!(!matcher.is_error());
}

#[test]
fn test_top_level_max_tokens_zero_stops_immediately() {
    let eos = ApproximateTokEnv::single_byte().eos_token();

    let mut non_empty =
        make_byte_matcher_with_max_tokens(TopLevelGrammar::from_lark(r#"start: "abc""#.into()), 0);
    assert!(non_empty.is_stopped());
    assert_eq!(non_empty.stop_reason(), StopReason::MaxTokensTotal);
    assert!(!non_empty.is_error());
    assert_eq!(non_empty.validate_tokens(&[b'a' as u32]).unwrap(), 0);
    assert!(non_empty.compute_ff_tokens().is_empty());
    let mask = non_empty.compute_mask_or_eos().unwrap();
    assert!(!mask.is_allowed(b'a' as u32));
    assert!(mask.is_allowed(eos));

    let mut empty =
        make_byte_matcher_with_max_tokens(TopLevelGrammar::from_lark(r#"start: """#.into()), 0);
    assert!(empty.is_stopped());
    assert_eq!(empty.stop_reason(), StopReason::NoExtension);
    assert!(empty.is_accepting().unwrap());
}

#[test]
fn test_top_level_max_tokens_rollback_and_reset_restore_budget() {
    let prefix = [b'{' as u32, b'"' as u32, b'a' as u32];
    let four_tokens = [b'{' as u32, b'"' as u32, b'a' as u32, b'"' as u32];

    let mut matcher = make_byte_matcher_with_max_tokens(make_issue_517_json_grammar(), 3);
    matcher.consume_tokens(&prefix).unwrap();
    assert!(matcher.is_stopped());
    assert_eq!(matcher.stop_reason(), StopReason::MaxTokensTotal);

    matcher.rollback(1).unwrap();
    assert!(
        !matcher.is_stopped(),
        "rollback after MaxTokensTotal must resume matching"
    );
    assert_eq!(matcher.stop_reason(), StopReason::NotStopped);
    assert_eq!(
        matcher
            .validate_tokens(&[b'a' as u32, b'"' as u32])
            .unwrap(),
        1
    );
    matcher.consume_token(b'a' as u32).unwrap();
    assert!(matcher.is_stopped());
    assert_eq!(matcher.stop_reason(), StopReason::MaxTokensTotal);

    matcher.reset().unwrap();
    assert!(!matcher.is_stopped());
    assert_eq!(matcher.validate_tokens(&four_tokens).unwrap(), 3);
}

#[test]
fn test_top_level_max_tokens_exact_grammar_completion_prefers_no_extension() {
    let abc = [b'a' as u32, b'b' as u32, b'c' as u32];

    let mut exact =
        make_byte_matcher_with_max_tokens(TopLevelGrammar::from_lark(r#"start: "abc""#.into()), 3);
    exact.consume_tokens(&abc).unwrap();
    assert!(exact.is_stopped());
    assert_eq!(
        exact.stop_reason(),
        StopReason::NoExtension,
        "completed grammar on final token must report NoExtension"
    );
    assert!(exact.is_accepting().unwrap());
    assert!(!exact.is_error());

    let mut extensible = make_byte_matcher_with_max_tokens(
        TopLevelGrammar::from_lark(r#"start: /[a-z]+/"#.into()),
        3,
    );
    extensible.consume_tokens(&abc).unwrap();
    assert!(extensible.is_stopped());
    assert_eq!(
        extensible.stop_reason(),
        StopReason::MaxTokensTotal,
        "accepting extensible grammar at cap must report MaxTokensTotal"
    );
    assert!(extensible.is_accepting().unwrap());
    assert!(!extensible.is_error());
}

#[test]
fn test_top_level_max_tokens_constraint_stops_cleanly() {
    let factory = make_byte_parser_factory();
    let mut grammar = TopLevelGrammar::from_lark(r#"start: /[a-z]+/"#.into());
    grammar.max_tokens = Some(3);
    let parser = factory.create_parser(grammar).unwrap();
    let mut constraint = Constraint::new(parser);

    for tok in [b'a' as u32, b'b' as u32, b'c' as u32] {
        let step = constraint.compute_mask().unwrap();
        assert!(!step.is_stop());
        constraint.commit_token(Some(tok)).unwrap();
    }

    assert!(constraint.has_pending_stop());
    assert_eq!(constraint.parser.stop_reason(), StopReason::MaxTokensTotal);
    assert!(constraint.compute_mask().unwrap().is_stop());
}
